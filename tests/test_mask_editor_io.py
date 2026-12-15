"""Testy warstwy I/O edytora masek (scripts/mask_editor_io.py) na katalogu tymczasowym."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import mask_editor_io as mio  # noqa: E402

SHAPE_XYZ = (12, 10, 8)


def _make_roi(root: Path, split: str, patient: str, side: str, stone: bool) -> dict:
    (root / split).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(abs(hash((patient, side))) % 2**32)
    image = rng.integers(-100, 60, size=SHAPE_XYZ).astype(np.int16)
    mask = np.zeros(SHAPE_XYZ, np.uint8)
    mask[2:10, 2:8, 1:7] = mio.LABEL_KIDNEY
    voxels = 0
    if stone:
        mask[5:7, 4:6, 3:5] = mio.LABEL_STONE  # wewnatrz nerki
        image[5:7, 4:6, 3:5] = 600
        image[5, 4, 3] = 100  # jeden ciemny woksel w kamieniu
        voxels = int((mask == 1).sum())
    image_rel = f"{split}\\{patient}_{side}_img.npy"
    mask_rel = f"{split}\\{patient}_{side}_mask.npy"
    np.save(root / split / f"{patient}_{side}_img.npy", image)
    np.save(root / split / f"{patient}_{side}_mask.npy", mask)
    return {
        "split": split,
        "patient_id": patient,
        "side": side,
        "image_npy": image_rel,
        "mask_npy": mask_rel,
        "roi_shape": list(SHAPE_XYZ),
        "has_stone": stone,
        "stone_voxels_in_roi": voxels,
    }


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    rois = [
        _make_roi(tmp_path, "train", "p001", "L", stone=True),
        _make_roi(tmp_path, "train", "p001", "R", stone=False),
        _make_roi(tmp_path, "val", "p002", "L", stone=True),
    ]
    manifest = {"target_spacing_mm": [0.75, 0.75, 1.25], "roi_count": len(rois), "rois": rois}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return tmp_path


def _roi(root: Path, split="train", patient="p001", side="L") -> dict:
    return mio.find_roi(mio.load_manifest(root), split, patient, side)


# --------------------------------------------------------------------- osie


def test_axis_transpose_round_trip():
    array = np.arange(np.prod(SHAPE_XYZ), dtype=np.int16).reshape(SHAPE_XYZ)
    zyx = mio.xyz_to_zyx(array)
    assert zyx.shape == (SHAPE_XYZ[2], SHAPE_XYZ[1], SHAPE_XYZ[0])
    assert zyx[3, 2, 1] == array[1, 2, 3]
    assert zyx.flags["C_CONTIGUOUS"]
    back = mio.zyx_to_xyz(zyx)
    np.testing.assert_array_equal(back, array)
    assert back.dtype == array.dtype


def test_load_roi_for_editing_uses_zyx_layout(dataset):
    roi = _roi(dataset)
    loaded = mio.load_roi_for_editing(dataset, roi)
    mask_xyz = np.load(mio.mask_path(dataset, roi))
    assert loaded.image_zyx.shape == loaded.stone_zyx.shape == loaded.kidney_zyx.shape == SHAPE_XYZ[::-1]
    np.testing.assert_array_equal(mio.zyx_to_xyz(loaded.stone_zyx), (mask_xyz == 1).astype(np.uint8))
    assert not loaded.image_zyx.flags.writeable  # CT tylko do odczytu


# ------------------------------------------------------------ ochrona nerki


def test_merge_never_damages_kidney_and_erasing_stone_reveals_kidney(dataset):
    roi = _roi(dataset)
    loaded = mio.load_roi_for_editing(dataset, roi)
    stone = loaded.stone_zyx.copy()
    stone[:] = 0  # uzytkownik wymazal caly kamien
    stone[0, 0, 0] = 1  # i dorysowal kamien poza nerka

    final_xyz = mio.editor_stone_to_file_mask(stone, loaded.kidney_zyx, loaded.image_shape_xyz)
    original = np.load(mio.mask_path(dataset, roi))

    # Kazdy oryginalny woksel nerki pozostaje nerka (poza miejscami nowego kamienia).
    assert np.all(final_xyz[original == 2] == 2)
    # Wymazany kamien wewnatrz nerki odslania etykiete 2.
    assert np.all(final_xyz[original == 1] == 2)
    assert final_xyz[0, 0, 0] == 1
    assert set(np.unique(final_xyz)) <= {0, 1, 2}
    assert final_xyz.dtype == np.uint8


def test_erasing_stone_outside_kidney_gives_background():
    mask = np.zeros((6, 6, 6), np.uint8)
    mask[1:5, 1:5, 1:5] = 2
    mask[0, 0, 0] = 1  # falszywy kamien poza nerka
    kidney = mio.kidney_reference(mask)
    final = mio.merge_masks(np.zeros_like(mask), kidney)
    assert final[0, 0, 0] == 0
    assert np.all(final[mask == 2] == 2)


def test_validate_mask_rejects_bad_masks():
    good = np.zeros((3, 3, 3), np.uint8)
    mio.validate_mask(good, (3, 3, 3))
    with pytest.raises(mio.MaskValidationError):
        mio.validate_mask(good, (3, 3, 4))
    with pytest.raises(mio.MaskValidationError):
        mio.validate_mask(good.astype(np.int16), (3, 3, 3))
    bad = good.copy()
    bad[0, 0, 0] = 3
    with pytest.raises(mio.MaskValidationError):
        mio.validate_mask(bad, (3, 3, 3))


# -------------------------------------------- zapis, backup, manifest, log


def _edited_mask(dataset, roi, add_voxel=(0, 0, 0)) -> np.ndarray:
    loaded = mio.load_roi_for_editing(dataset, roi)
    stone = loaded.stone_zyx.copy()
    z, y, x = add_voxel
    stone[z, y, x] = 1
    return mio.editor_stone_to_file_mask(stone, loaded.kidney_zyx, loaded.image_shape_xyz)


def test_backup_created_only_once(dataset):
    roi = _roi(dataset)
    original = np.load(mio.mask_path(dataset, roi)).copy()
    image = mio.load_image_xyz(dataset, roi)
    state = mio.ReviewState(dataset)

    mio.save_edited_mask(dataset, roi, _edited_mask(dataset, roi, (0, 0, 0)), image, state)
    backup = mio.backup_path(dataset, roi)
    assert backup == dataset / "masks_backup_sdt" / "train" / "p001_L_mask.npy"
    assert backup.exists()
    np.testing.assert_array_equal(np.load(backup), original)

    # Drugi zapis - backup musi nadal zawierac oryginal SDT, a nie pierwsza edycje.
    mio.save_edited_mask(dataset, roi, _edited_mask(dataset, roi, (1, 1, 1)), image, state)
    np.testing.assert_array_equal(np.load(backup), original)
    assert mio.ensure_backup(dataset, roi) is False
    assert not list(backup.parent.glob("*.tmp"))


def test_save_updates_manifest_log_and_state(dataset):
    roi = _roi(dataset)
    image = mio.load_image_xyz(dataset, roi)
    state = mio.ReviewState(dataset)
    new_mask = np.load(mio.mask_path(dataset, roi))
    new_mask[new_mask == 1] = 2  # usuniecie kamienia
    before, after = mio.save_edited_mask(dataset, roi, new_mask, image, state, note="falszywy kamien")

    assert before["voxels"] == 8 and after["voxels"] == 0
    np.testing.assert_array_equal(np.load(mio.mask_path(dataset, roi)), new_mask)
    entry = _roi(dataset)
    assert entry["has_stone"] is False
    assert entry["stone_voxels_in_roi"] == 0
    # pozostale wpisy manifestu nietkniete
    assert _roi(dataset, "val", "p002", "L")["stone_voxels_in_roi"] == 8

    with open(dataset / "manual_edits_log.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0].keys()) == mio.LOG_COLUMNS
    assert rows[-1]["action"] == "edited"
    assert rows[-1]["voxels_before"] == "8" and rows[-1]["voxels_after"] == "0"
    assert float(rows[-1]["pct_hu_gt_130_before"]) == pytest.approx(87.5)
    assert rows[-1]["pct_hu_gt_130_after"] == ""
    assert rows[-1]["note"] == "falszywy kamien"

    reloaded = mio.ReviewState(dataset)
    assert reloaded.status("train/p001_L") == "edited"
    assert reloaded.note("train/p001_L") == "falszywy kamien"


def test_save_rejects_invalid_mask_without_touching_files(dataset):
    roi = _roi(dataset)
    image = mio.load_image_xyz(dataset, roi)
    original = np.load(mio.mask_path(dataset, roi)).copy()
    bad = original.copy()
    bad[0, 0, 0] = 7
    with pytest.raises(mio.MaskValidationError):
        mio.save_edited_mask(dataset, roi, bad, image)
    np.testing.assert_array_equal(np.load(mio.mask_path(dataset, roi)), original)
    assert not mio.backup_path(dataset, roi).exists()
    assert not (dataset / "manual_edits_log.csv").exists()


def test_revert_restores_original(dataset):
    roi = _roi(dataset)
    image = mio.load_image_xyz(dataset, roi)
    original = np.load(mio.mask_path(dataset, roi)).copy()
    state = mio.ReviewState(dataset)
    mio.save_edited_mask(dataset, roi, _edited_mask(dataset, roi, (0, 0, 0)), image, state)
    assert _roi(dataset)["stone_voxels_in_roi"] == 9

    before, after = mio.revert_to_original(dataset, roi, image, state)
    assert (before["voxels"], after["voxels"]) == (9, 8)
    np.testing.assert_array_equal(np.load(mio.mask_path(dataset, roi)), original)
    entry = _roi(dataset)
    assert entry["stone_voxels_in_roi"] == 8 and entry["has_stone"] is True
    assert mio.read_edit_log(dataset)[-1]["action"] == "reverted"
    assert mio.ReviewState(dataset).status("train/p001_L") == "pending"
    assert mio.backup_path(dataset, roi).exists()  # backup zostaje


def test_revert_without_backup_raises(dataset):
    roi = _roi(dataset)
    with pytest.raises(FileNotFoundError):
        mio.revert_to_original(dataset, roi, mio.load_image_xyz(dataset, roi))


def test_record_review_does_not_touch_mask(dataset):
    roi = _roi(dataset)
    path = mio.mask_path(dataset, roi)
    mtime = path.stat().st_mtime_ns
    state = mio.ReviewState(dataset)
    mio.record_review(dataset, roi, "flagged", state, note="sprawdzic z radiologiem")
    assert path.stat().st_mtime_ns == mtime
    assert not mio.backup_path(dataset, roi).exists()
    assert state.status("train/p001_L") == "flagged"
    row = mio.read_edit_log(dataset)[-1]
    assert row["action"] == "flagged" and row["voxels_before"] == row["voxels_after"] == "8"


# ----------------------------------------------------------- kolejka/summary


def test_queue_filters_and_suspicious_sort(dataset):
    manifest = mio.load_manifest(dataset)
    state = mio.ReviewState(dataset)
    train = mio.filter_rois(manifest["rois"], state, split="train")
    assert [r["side"] for r in train] == ["L", "R"]
    assert len(mio.filter_rois(manifest["rois"], state, split="all", stone_filter="only_stone")) == 2
    metrics = {mio.roi_key(r): m for r, m in mio.iter_metrics(dataset, manifest["rois"], state)}
    assert metrics["train/p001_L"]["pct_hu_gt_130"] == pytest.approx(87.5)
    metrics["val/p002_L"]["pct_hu_gt_130"] = 10.0
    ordered = mio.sort_rois(manifest["rois"], "suspicious", metrics)
    assert [mio.roi_key(r) for r in ordered] == ["val/p002_L", "train/p001_L", "train/p001_R"]


def test_summary_reports_progress(dataset):
    roi = _roi(dataset)
    image = mio.load_image_xyz(dataset, roi)
    mio.save_edited_mask(dataset, roi, _edited_mask(dataset, roi), image, mio.ReviewState(dataset))
    text = mio.summarize(dataset)
    assert "train" in text and "edytowane ROI: 1" in text and "8 -> 9" in text


def test_load_roi_notes_missing_and_present(tmp_path):
    assert mio.load_roi_notes(tmp_path) == {}
    payload = {"description": "x", "rois": {"unassigned/P_1_L": {"report": "opis", "suggestion": "s",
                                                                 "hints": [{"label": "#1", "z": 1, "y": 2, "x": 3}]}}}
    (tmp_path / mio.NOTES_FILENAME).write_text(json.dumps(payload), encoding="utf-8")
    notes = mio.load_roi_notes(tmp_path)
    assert notes["unassigned/P_1_L"]["hints"][0]["z"] == 1
    assert mio.roi_key({"split": "unassigned", "patient_id": "P_1", "side": "L"}) in notes
