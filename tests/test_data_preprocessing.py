import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.preprocessing import (  # noqa: E402
    HU_MAX,
    HU_MIN,
    NormStats,
    assert_no_patient_leakage,
    compute_symmetric_pad,
    get_split_records,
    load_manifest,
    load_or_compute_global_stats,
    normalize,
    preprocess_roi,
)


def _write_roi(root: Path, split: str, pid: str, side: str, image_xyz, mask_xyz) -> dict:
    (root / split).mkdir(parents=True, exist_ok=True)
    img_rel, msk_rel = f"{split}/{pid}_{side}_img.npy", f"{split}/{pid}_{side}_mask.npy"
    np.save(root / img_rel, image_xyz.astype(np.int16))
    np.save(root / msk_rel, mask_xyz.astype(np.uint8))
    return {
        "split": split, "patient_id": pid, "side": side,
        "image_npy": img_rel, "mask_npy": msk_rel,
        "roi_shape": list(image_xyz.shape),
        "has_stone": bool((mask_xyz == 1).any()),
        "stone_voxels_in_roi": int((mask_xyz == 1).sum()),
    }


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        self.image = rng.integers(-1000, 1500, size=(6, 5, 4))  # (X, Y, Z)
        self.mask = np.zeros((6, 5, 4), dtype=np.uint8)
        self.mask[1:4, 1:4, :] = 2
        self.mask[2, 2, 1] = 1  # stone voxel at X=2, Y=2, Z=1
        rois = [
            _write_roi(self.root, "train", "p0", "L", self.image, self.mask),
            _write_roi(self.root, "train", "p0", "R", self.image + 10, self.mask),
            _write_roi(self.root, "val", "p1", "L", self.image, self.mask),
        ]
        self.manifest = {"target_spacing_mm": [0.75, 0.75, 1.25], "rois": rois}
        self.manifest_path = self.root / "manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest))

    def tearDown(self):
        self.tmp.cleanup()

    def test_transpose_binarize_and_minmax(self):
        rec = get_split_records(self.manifest, "train")[0]
        roi = preprocess_roi(rec, self.root)
        self.assertEqual(roi.image.shape, (4, 5, 6))
        self.assertEqual(roi.mask.dtype, np.int64)
        self.assertEqual(set(np.unique(roi.mask)), {0, 1})
        self.assertEqual(roi.mask[1, 2, 2], 1)  # (Z, Y, X)
        self.assertEqual(int(roi.mask.sum()), 1)
        self.assertGreaterEqual(roi.image.min(), 0.0)
        self.assertLessEqual(roi.image.max(), 1.0)
        expected = (np.clip(self.image[3, 2, 1], HU_MIN, HU_MAX) + 200.0) / 1200.0
        self.assertAlmostEqual(float(roi.image[1, 2, 3]), expected, places=6)

    def test_padding_uses_air_then_clip_and_is_reversible(self):
        rec = get_split_records(self.manifest, "train")[0]
        roi = preprocess_roi(rec, self.root, min_shape=(7, 5, 9))
        self.assertEqual(roi.image.shape, (7, 5, 9))
        self.assertEqual(roi.pad_info.pad_width, ((1, 2), (0, 0), (1, 2)))
        self.assertEqual(roi.image[0, 0, 0], 0.0)  # -1024 HU -> clipped -> 0
        self.assertEqual(roi.mask[0].sum(), 0)
        ref = preprocess_roi(rec, self.root)
        np.testing.assert_array_equal(roi.pad_info.crop(roi.image), ref.image)
        np.testing.assert_array_equal(roi.pad_info.crop(roi.mask[None]), ref.mask[None])

    def test_pad_never_crops(self):
        info = compute_symmetric_pad((10, 10, 10), (4, 4, 4))
        self.assertFalse(info.is_padded)

    def test_zscore_stats_come_only_from_train_and_are_cached(self):
        cache = self.root / "stats.json"
        stats = load_or_compute_global_stats(self.manifest, self.root, cache)
        vals = np.concatenate([np.clip(self.image, HU_MIN, HU_MAX).ravel(),
                               np.clip(self.image + 10, HU_MIN, HU_MAX).ravel()]).astype(np.float64)
        self.assertAlmostEqual(stats.mean, vals.mean(), places=4)
        self.assertAlmostEqual(stats.std, vals.std(), places=4)
        cached = json.loads(cache.read_text())
        self.assertEqual(cached["split"], "train")
        self.assertEqual(cached["n_rois"], 2)
        # cache reused even if the val file changes
        np.save(self.root / "val/p1_L_img.npy", np.full((6, 5, 4), 999, np.int16))
        self.assertEqual(load_or_compute_global_stats(self.manifest, self.root, cache), stats)

    def test_zscore_requires_stats(self):
        rec = get_split_records(self.manifest, "val")[0]
        with self.assertRaises(ValueError):
            preprocess_roi(rec, self.root, norm_mode="zscore_global")
        out = normalize(np.array([100.0]), "zscore_global", NormStats(mean=100.0, std=2.0))
        self.assertEqual(float(out[0]), 0.0)

    def test_leakage_and_forbidden_paths_rejected(self):
        bad = self.manifest["rois"] + [dict(self.manifest["rois"][2], split="test", patient_id="p0")]
        with self.assertRaises(ValueError):
            assert_no_patient_leakage(bad)
        rec = dict(get_split_records(self.manifest, "train")[0], mask_npy="masks_backup_sdt/x.npy")
        with self.assertRaises(ValueError):
            preprocess_roi(rec, self.root)
        rec = dict(get_split_records(self.manifest, "train")[0], image_npy="val/p1_L_img.npy")
        with self.assertRaises(ValueError):
            preprocess_roi(rec, self.root)
        self.assertEqual(len(load_manifest(self.manifest_path)["rois"]), 3)


if __name__ == "__main__":
    unittest.main()
