"""Warstwa I/O edytora masek kamieni nerkowych (bez zaleznosci od Qt/napari).

Modul odpowiada za wszystko, co dotyka dysku lub musi byc w pelni testowalne:

* transpozycje osi ``(X, Y, Z) <-> (Z, Y, X)`` (pliki .npy sa zapisane jako
  ``(X, Y, Z)``, napari pracuje na ``(Z, Y, X)``),
* bezpieczne scalanie edytowanej maski kamienia z oryginalna nerka
  (etykieta ``2`` nigdy nie jest niszczona),
* atomowy zapis ``.npy`` / ``.json`` (plik tymczasowy + ``os.replace``),
* jednorazowy backup oryginalnej maski SDT w ``masks_backup_sdt/<split>/``,
* aktualizacje ``manifest.json`` (``has_stone``, ``stone_voxels_in_roi``),
* stan przegladu (``manual_review_state.json``) i log audytowy
  (``manual_edits_log.csv``),
* budowe kolejki przegladu (filtry + sortowanie) i podsumowanie postepu.

Obrazy CT (``*_img.npy``) sa wylacznie czytane - zaden kod w tym module ich
nie zapisuje.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Iterable, Iterator

import numpy as np
from scipy import ndimage

# --------------------------------------------------------------------------
# Stale
# --------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = REPO_ROOT / "datasets" / "chinese" / "preprocessed_roi_sdt"

SPACING_XYZ = (0.75, 0.75, 1.25)  # mm, kolejnosc osi w plikach .npy
SPACING_ZYX = tuple(reversed(SPACING_XYZ))  # (1.25, 0.75, 0.75) - kolejnosc w napari
VOXEL_VOLUME_MM3 = float(np.prod(SPACING_XYZ))

LABEL_BACKGROUND = 0
LABEL_STONE = 1
LABEL_KIDNEY = 2
ALLOWED_LABELS = frozenset({LABEL_BACKGROUND, LABEL_STONE, LABEL_KIDNEY})

DEFAULT_HU_THRESHOLD = 130.0

BACKUP_DIRNAME = "masks_backup_sdt"
STATE_FILENAME = "manual_review_state.json"
LOG_FILENAME = "manual_edits_log.csv"
MANIFEST_FILENAME = "manifest.json"
REPORT_FILENAME = "preprocessing_report.csv"
# Opcjonalne notatki do ROI (np. opis badania i podpowiedzi, gdzie szukac kamieni),
# generowane przez skrypty zbioru (Barlicki: tools/barlicki_roi_review.py).
NOTES_FILENAME = "roi_notes.json"
PROBLEMS_FILENAME = "review_problems.json"

STATUSES = ("pending", "edited", "approved", "flagged")
SPLITS = ("train", "val", "test", "unassigned")  # unassigned: Barlicki ROIs before the final split

LOG_COLUMNS = (
    "timestamp",
    "split",
    "patient_id",
    "side",
    "action",
    "voxels_before",
    "voxels_after",
    "mean_hu_before",
    "mean_hu_after",
    "pct_hu_gt_130_before",
    "pct_hu_gt_130_after",
    "note",
)


class MaskValidationError(ValueError):
    """Maska nie spelnia twardych warunkow wymaganych przed zapisem."""


# --------------------------------------------------------------------------
# Osie i scalanie masek
# --------------------------------------------------------------------------


def xyz_to_zyx(array: np.ndarray) -> np.ndarray:
    """``(X, Y, Z) -> (Z, Y, X)``; zwraca ciagla kopie (bezpieczna do edycji)."""
    if array.ndim != 3:
        raise ValueError(f"Oczekiwano tablicy 3D, otrzymano ndim={array.ndim}")
    return np.ascontiguousarray(np.transpose(array, (2, 1, 0)))


def zyx_to_xyz(array: np.ndarray) -> np.ndarray:
    """``(Z, Y, X) -> (X, Y, Z)``; zwraca ciagla kopie."""
    if array.ndim != 3:
        raise ValueError(f"Oczekiwano tablicy 3D, otrzymano ndim={array.ndim}")
    return np.ascontiguousarray(np.transpose(array, (2, 1, 0)))


def split_mask(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rozdziela maske wieloetykietowa na binarny kamien (uint8 0/1) i nerke (bool)."""
    stone = (mask == LABEL_STONE).astype(np.uint8)
    kidney = mask == LABEL_KIDNEY
    return stone, kidney


def kidney_reference(current_mask: np.ndarray, original_mask: np.ndarray | None = None) -> np.ndarray:
    """Zwraca maske nerki (bool), ktora zostanie odslonieta po wymazaniu kamienia.

    Baza to woksele ``== 2`` w aktualnej masce (i w oryginale SDT, jesli jest
    dostepny backup). Woksele kamienia lezace *wewnatrz* nerki (otoczone nia
    w 3D - ``binary_fill_holes``) tez sa traktowane jako nerka, dzieki czemu
    wymazanie kamienia w miazszu przywraca etykiete ``2``, a wymazanie
    falszywego kamienia poza nerka daje tlo ``0``.
    """
    kidney = current_mask == LABEL_KIDNEY
    stone_any = current_mask == LABEL_STONE
    if original_mask is not None:
        if original_mask.shape != current_mask.shape:
            raise ValueError("Ksztalt oryginalnej maski SDT rozni sie od aktualnej")
        kidney = kidney | (original_mask == LABEL_KIDNEY)
        stone_any = stone_any | (original_mask == LABEL_STONE)
    if stone_any.any() and kidney.any():
        enclosed = ndimage.binary_fill_holes(kidney) & stone_any
        kidney = kidney | enclosed
    return kidney


def merge_masks(stone: np.ndarray, kidney: np.ndarray) -> np.ndarray:
    """Scala edytowany kamien z oryginalna nerka (dowolna, ale ta sama kolejnosc osi).

    ``final = 1`` tam, gdzie kamien; w przeciwnym razie ``2`` tam, gdzie
    oryginalna nerka; w pozostalych miejscach ``0``.
    """
    if stone.shape != kidney.shape:
        raise MaskValidationError(f"Ksztalty kamienia {stone.shape} i nerki {kidney.shape} sa rozne")
    return np.where(stone == 1, LABEL_STONE, np.where(kidney, LABEL_KIDNEY, LABEL_BACKGROUND)).astype(np.uint8)


def validate_mask(mask: np.ndarray, expected_shape: tuple[int, ...]) -> None:
    """Twarde kontrole przed zapisem (nie znikaja przy ``python -O``)."""
    if tuple(mask.shape) != tuple(expected_shape):
        raise MaskValidationError(f"Ksztalt maski {mask.shape} != ksztalt obrazu {tuple(expected_shape)}")
    if mask.dtype != np.uint8:
        raise MaskValidationError(f"dtype maski to {mask.dtype}, wymagany uint8")
    labels = set(np.unique(mask).tolist())
    if not labels <= ALLOWED_LABELS:
        raise MaskValidationError(f"Niedozwolone etykiety w masce: {sorted(labels - ALLOWED_LABELS)}")


def editor_stone_to_file_mask(
    stone_zyx: np.ndarray, kidney_zyx: np.ndarray, image_shape_xyz: tuple[int, ...]
) -> np.ndarray:
    """Maska z edytora ``(Z, Y, X)`` -> zwalidowana maska pliku ``(X, Y, Z)``."""
    final_zyx = merge_masks(stone_zyx, kidney_zyx)
    final_xyz = zyx_to_xyz(final_zyx)
    validate_mask(final_xyz, image_shape_xyz)
    return final_xyz


# --------------------------------------------------------------------------
# Statystyki HU
# --------------------------------------------------------------------------


def stone_stats(image: np.ndarray, mask: np.ndarray, threshold: float = DEFAULT_HU_THRESHOLD) -> dict:
    """Statystyki kamienia (etykieta 1) - dziala dla dowolnej, wspolnej kolejnosci osi.

    ``mask`` moze byc maska wieloetykietowa albo binarna maska kamienia.
    """
    if image.shape != mask.shape:
        raise ValueError(f"Ksztalt obrazu {image.shape} != ksztalt maski {mask.shape}")
    values = np.asarray(image[mask == LABEL_STONE], dtype=np.float64)
    voxels = int(values.size)
    if voxels == 0:
        return {"voxels": 0, "volume_mm3": 0.0, "mean_hu": math.nan, "max_hu": math.nan, "pct_hu_gt_thr": math.nan}
    return {
        "voxels": voxels,
        "volume_mm3": voxels * VOXEL_VOLUME_MM3,
        "mean_hu": float(values.mean()),
        "max_hu": float(values.max()),
        "pct_hu_gt_thr": float(100.0 * np.count_nonzero(values > threshold) / voxels),
    }


# --------------------------------------------------------------------------
# Sciezki i ladowanie
# --------------------------------------------------------------------------


def _manifest_relpath(rel: str) -> Path:
    """Manifest zapisuje sciezki z ``\\`` - normalizujemy niezaleznie od systemu."""
    return Path(*PureWindowsPath(rel).parts)


def roi_key(roi: dict) -> str:
    return f"{roi['split']}/{roi['patient_id']}_{roi['side']}"


def image_path(root: Path, roi: dict) -> Path:
    return Path(root) / _manifest_relpath(roi["image_npy"])


def mask_path(root: Path, roi: dict) -> Path:
    return Path(root) / _manifest_relpath(roi["mask_npy"])


def backup_path(root: Path, roi: dict) -> Path:
    return Path(root) / BACKUP_DIRNAME / roi["split"] / mask_path(root, roi).name


def load_manifest(root: Path) -> dict:
    with open(Path(root) / MANIFEST_FILENAME, encoding="utf-8") as handle:
        return json.load(handle)


def load_roi_notes(root: Path) -> dict[str, dict]:
    """Notatki do ROI z ``roi_notes.json`` (klucz jak ``roi_key``); pusty slownik, gdy pliku brak.

    Format wpisu: ``{"report": str, "suggestion": str, "hints": [{"label", "z", "y", "x", "text"}]}``,
    wspolrzedne ``z, y, x`` w ukladzie edytora (os ``(Z, Y, X)``). Plik jest tylko czytany.
    """
    path = Path(root) / NOTES_FILENAME
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload.get("rois", payload)


def load_review_problems(root: Path) -> dict[str, dict]:
    """Problemy do przejrzenia z ``review_problems.json`` (klucz jak ``roi_key``); pusty slownik, gdy pliku brak.

    Format wpisu: ``{"priority": int | None, "items": [str], "known": [str]}``
    (Barlicki: ``tools/barlicki_patient_summary.py``). Plik jest tylko czytany.
    """
    path = Path(root) / PROBLEMS_FILENAME
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload.get("rois", payload)


def load_image_xyz(root: Path, roi: dict) -> np.ndarray:
    image = np.load(image_path(root, roi))
    image.setflags(write=False)  # CT jest tylko do odczytu
    return image


def load_mask_xyz(root: Path, roi: dict) -> np.ndarray:
    return np.load(mask_path(root, roi))


def load_backup_xyz(root: Path, roi: dict) -> np.ndarray | None:
    path = backup_path(root, roi)
    return np.load(path) if path.exists() else None


@dataclass
class LoadedRoi:
    """Dane ROI przygotowane dla edytora (osie ``(Z, Y, X)``)."""

    roi: dict
    image_shape_xyz: tuple[int, int, int]
    image_zyx: np.ndarray
    stone_zyx: np.ndarray  # uint8 0/1 - kopia do edycji
    stone_loaded_zyx: np.ndarray  # stan przy wczytaniu (do wykrywania zmian)
    kidney_zyx: np.ndarray  # bool - referencja nerki do scalania
    original_sdt_voxels: int  # liczba wokseli kamienia w oryginale SDT


def load_roi_for_editing(root: Path, roi: dict) -> LoadedRoi:
    image_xyz = load_image_xyz(root, roi)
    mask_xyz = load_mask_xyz(root, roi)
    if image_xyz.shape != mask_xyz.shape:
        raise MaskValidationError(f"{roi_key(roi)}: ksztalt obrazu {image_xyz.shape} != maski {mask_xyz.shape}")
    backup_xyz = load_backup_xyz(root, roi)
    kidney_xyz = kidney_reference(mask_xyz, backup_xyz)
    stone_xyz = (mask_xyz == LABEL_STONE).astype(np.uint8)
    original = backup_xyz if backup_xyz is not None else mask_xyz
    stone_zyx = xyz_to_zyx(stone_xyz)
    image_zyx = xyz_to_zyx(image_xyz)
    image_zyx.setflags(write=False)
    return LoadedRoi(
        roi=roi,
        image_shape_xyz=tuple(image_xyz.shape),
        image_zyx=image_zyx,
        stone_zyx=stone_zyx,
        stone_loaded_zyx=stone_zyx.copy(),
        kidney_zyx=xyz_to_zyx(kidney_xyz),
        original_sdt_voxels=int(np.count_nonzero(original == LABEL_STONE)),
    )


# --------------------------------------------------------------------------
# Zapisy atomowe
# --------------------------------------------------------------------------


def _replace_with_retry(src: str, dst: Path, attempts: int = 5) -> None:
    """``os.replace`` z kilkoma ponowieniami (Windows: antywirus/indeksator)."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.2 * (attempt + 1))


def _atomic_write(path: Path, writer, mode: str = "wb", **open_kwargs) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, mode, **open_kwargs) as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    _atomic_write(path, lambda handle: np.save(handle, array, allow_pickle=False))


def atomic_write_json(path: Path, payload) -> None:
    def write(handle):
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    _atomic_write(path, write, mode="w", encoding="utf-8", newline="\n")


def ensure_backup(root: Path, roi: dict) -> bool:
    """Kopiuje nietknieta maske SDT do backupu. Zwraca True, jesli kopia powstala teraz.

    Istniejacy backup NIGDY nie jest nadpisywany.
    """
    target = backup_path(root, roi)
    if target.exists():
        return False
    source = mask_path(root, roi)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        shutil.copy2(source, tmp)
        if target.exists():  # ochrona przed wyscigiem
            return False
        _replace_with_retry(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return True


# --------------------------------------------------------------------------
# Manifest, log, stan przegladu
# --------------------------------------------------------------------------


def find_roi(manifest: dict, split: str, patient_id: str, side: str) -> dict:
    for roi in manifest["rois"]:
        if roi["split"] == split and roi["patient_id"] == patient_id and roi["side"] == side:
            return roi
    raise KeyError(f"Brak ROI {split}/{patient_id}_{side} w manifest.json")


def update_manifest_entry(root: Path, roi: dict, stone_voxels: int) -> dict:
    """Atomowo aktualizuje ``has_stone`` i ``stone_voxels_in_roi`` jednego ROI."""
    manifest = load_manifest(root)
    entry = find_roi(manifest, roi["split"], roi["patient_id"], roi["side"])
    entry["stone_voxels_in_roi"] = int(stone_voxels)
    entry["has_stone"] = bool(stone_voxels > 0)
    atomic_write_json(Path(root) / MANIFEST_FILENAME, manifest)
    # Utrzymujemy spojnosc obiektu w pamieci (GUI trzyma referencje do wpisow).
    roi["stone_voxels_in_roi"] = entry["stone_voxels_in_roi"]
    roi["has_stone"] = entry["has_stone"]
    return entry


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4f}"
    return str(value)


def append_edit_log(
    root: Path,
    roi: dict,
    action: str,
    stats_before: dict,
    stats_after: dict,
    note: str = "",
    timestamp: str | None = None,
) -> dict:
    path = Path(root) / LOG_FILENAME
    row = {
        "timestamp": timestamp or datetime.now().isoformat(timespec="seconds"),
        "split": roi["split"],
        "patient_id": roi["patient_id"],
        "side": roi["side"],
        "action": action,
        "voxels_before": _fmt(stats_before.get("voxels")),
        "voxels_after": _fmt(stats_after.get("voxels")),
        "mean_hu_before": _fmt(stats_before.get("mean_hu")),
        "mean_hu_after": _fmt(stats_after.get("mean_hu")),
        "pct_hu_gt_130_before": _fmt(stats_before.get("pct_hu_gt_thr")),
        "pct_hu_gt_130_after": _fmt(stats_after.get("pct_hu_gt_thr")),
        "note": note or "",
    }
    is_new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())
    return row


def read_edit_log(root: Path) -> list[dict]:
    path = Path(root) / LOG_FILENAME
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class ReviewState:
    """Stan przegladu ROI zapisywany atomowo w ``manual_review_state.json``.

    Struktura::

        {"version": 1,
         "rois": {"train/wd0000_ps_L": {"status": "edited", "note": "...",
                                        "updated_at": "..."}},
         "metrics_cache": {"train/wd0000_ps_L": {"mtime_ns": ..., "size": ...,
                                                 "voxels": 3, "pct_hu_gt_130": 0.0,
                                                 "mean_hu": 93.6}}}
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self.path = self.root / STATE_FILENAME
        self.data = {"version": 1, "rois": {}, "metrics_cache": {}}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as handle:
                loaded = json.load(handle)
            self.data.update(loaded)
            self.data.setdefault("rois", {})
            self.data.setdefault("metrics_cache", {})

    def save(self) -> None:
        atomic_write_json(self.path, self.data)

    def entry(self, key: str) -> dict:
        return self.data["rois"].get(key, {})

    def status(self, key: str) -> str:
        return self.entry(key).get("status", "pending")

    def note(self, key: str) -> str:
        return self.entry(key).get("note", "")

    def set_status(self, key: str, status: str, note: str | None = None, save: bool = True) -> None:
        if status not in STATUSES:
            raise ValueError(f"Nieznany status: {status}")
        entry = self.data["rois"].setdefault(key, {})
        entry["status"] = status
        if note is not None:
            entry["note"] = note
        entry["updated_at"] = datetime.now().isoformat(timespec="seconds")
        if save:
            self.save()

    def counts(self, keys: Iterable[str]) -> dict:
        result = {status: 0 for status in STATUSES}
        for key in keys:
            result[self.status(key)] += 1
        return result


# --------------------------------------------------------------------------
# Operacje wysokiego poziomu (uzywane przez GUI)
# --------------------------------------------------------------------------


def save_edited_mask(
    root: Path,
    roi: dict,
    new_mask_xyz: np.ndarray,
    image_xyz: np.ndarray,
    state: ReviewState | None = None,
    action: str = "edited",
    note: str = "",
    threshold: float = DEFAULT_HU_THRESHOLD,
) -> tuple[dict, dict]:
    """Waliduje, robi backup (raz), zapisuje atomowo maske, manifest, log i stan.

    Zwraca ``(stats_before, stats_after)``.
    """
    validate_mask(new_mask_xyz, image_xyz.shape)
    current_xyz = load_mask_xyz(root, roi)
    stats_before = stone_stats(image_xyz, current_xyz, threshold)
    stats_after = stone_stats(image_xyz, new_mask_xyz, threshold)

    ensure_backup(root, roi)
    atomic_save_npy(mask_path(root, roi), new_mask_xyz)
    update_manifest_entry(root, roi, stats_after["voxels"])
    append_edit_log(root, roi, action, stats_before, stats_after, note)
    if state is not None:
        key = roi_key(roi)
        state.set_status(key, "edited", note=note or None, save=False)
        cache_metrics(state, root, roi, stats_after)
        state.save()
    return stats_before, stats_after


def revert_to_original(
    root: Path,
    roi: dict,
    image_xyz: np.ndarray,
    state: ReviewState | None = None,
    note: str = "",
    threshold: float = DEFAULT_HU_THRESHOLD,
) -> tuple[dict, dict]:
    """Przywraca maske z ``masks_backup_sdt`` i dopisuje wpis ``reverted``."""
    original_xyz = load_backup_xyz(root, roi)
    if original_xyz is None:
        raise FileNotFoundError(f"Brak backupu SDT dla {roi_key(roi)} - maska nie byla edytowana")
    validate_mask(original_xyz, image_xyz.shape)
    current_xyz = load_mask_xyz(root, roi)
    stats_before = stone_stats(image_xyz, current_xyz, threshold)
    stats_after = stone_stats(image_xyz, original_xyz, threshold)
    atomic_save_npy(mask_path(root, roi), original_xyz)
    update_manifest_entry(root, roi, stats_after["voxels"])
    append_edit_log(root, roi, "reverted", stats_before, stats_after, note)
    if state is not None:
        key = roi_key(roi)
        state.set_status(key, "pending", note=note or "", save=False)
        cache_metrics(state, root, roi, stats_after)
        state.save()
    return stats_before, stats_after


def record_review(
    root: Path,
    roi: dict,
    status: str,
    state: ReviewState,
    image_xyz: np.ndarray | None = None,
    note: str = "",
    threshold: float = DEFAULT_HU_THRESHOLD,
) -> None:
    """Zapisuje status ``approved``/``flagged`` (bez dotykania maski) + wpis w logu."""
    if image_xyz is None:
        image_xyz = load_image_xyz(root, roi)
    stats = stone_stats(image_xyz, load_mask_xyz(root, roi), threshold)
    state.set_status(roi_key(roi), status, note=note if note else None)
    append_edit_log(root, roi, status, stats, stats, note)


# --------------------------------------------------------------------------
# Metryki do sortowania kolejki (z cache w stanie przegladu)
# --------------------------------------------------------------------------


def _file_signature(path: Path) -> tuple[int, int]:
    st = path.stat()
    return st.st_mtime_ns, st.st_size


def cache_metrics(state: ReviewState, root: Path, roi: dict, stats: dict) -> None:
    mtime_ns, size = _file_signature(mask_path(root, roi))
    state.data["metrics_cache"][roi_key(roi)] = {
        "mtime_ns": mtime_ns,
        "size": size,
        "voxels": int(stats["voxels"]),
        "pct_hu_gt_130": None if math.isnan(stats["pct_hu_gt_thr"]) else stats["pct_hu_gt_thr"],
        "mean_hu": None if math.isnan(stats["mean_hu"]) else stats["mean_hu"],
    }


def compute_roi_metrics(root: Path, roi: dict, threshold: float = DEFAULT_HU_THRESHOLD) -> dict:
    """Liczy statystyki kamienia, czytajac obraz przez memmap (tylko woksele kamienia)."""
    mask = np.load(mask_path(root, roi))
    stone = mask == LABEL_STONE
    if not stone.any():
        return stone_stats(np.zeros(1, np.int16), np.zeros(1, np.uint8), threshold)
    image = np.load(image_path(root, roi), mmap_mode="r")
    try:
        values = np.asarray(image[stone], dtype=np.float64)
    finally:
        del image
    return {
        "voxels": int(values.size),
        "volume_mm3": values.size * VOXEL_VOLUME_MM3,
        "mean_hu": float(values.mean()),
        "max_hu": float(values.max()),
        "pct_hu_gt_thr": float(100.0 * np.count_nonzero(values > threshold) / values.size),
    }


def iter_metrics(
    root: Path, rois: list[dict], state: ReviewState, progress=None
) -> Iterator[tuple[dict, dict]]:
    """Zwraca ``(roi, metrics)``; liczy brakujace/nieaktualne wpisy cache."""
    todo = []
    for roi in rois:
        cached = state.data["metrics_cache"].get(roi_key(roi))
        if cached and (cached["mtime_ns"], cached["size"]) == _file_signature(mask_path(root, roi)):
            yield roi, cached
        else:
            todo.append(roi)
    iterator = progress(todo) if (progress and todo) else todo
    changed = False
    for roi in iterator:
        if not roi.get("has_stone") and int(roi.get("stone_voxels_in_roi", 0)) == 0:
            stats = {"voxels": 0, "pct_hu_gt_thr": math.nan, "mean_hu": math.nan}
        else:
            stats = compute_roi_metrics(root, roi)
        cache_metrics(state, root, roi, stats)
        changed = True
        yield roi, state.data["metrics_cache"][roi_key(roi)]
    if changed:
        state.save()


def load_report_pct(root: Path) -> dict[tuple[str, str], float]:
    """Fallback: ``stone_hu_gt_130_percent_resampled`` per (split, patient_id)."""
    path = Path(root) / REPORT_FILENAME
    result: dict[tuple[str, str], float] = {}
    if not path.exists():
        return result
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                value = float(row.get("stone_hu_gt_130_percent_resampled", "nan"))
            except ValueError:
                continue
            if not math.isnan(value):
                result[(row["split"], row["patient_id"])] = value
    return result


# --------------------------------------------------------------------------
# Kolejka przegladu
# --------------------------------------------------------------------------


def filter_rois(
    rois: list[dict],
    state: ReviewState,
    split: str = "train",
    status: str = "all",
    stone_filter: str = "all",
) -> list[dict]:
    result = []
    for roi in rois:
        if split != "all" and roi["split"] != split:
            continue
        if status != "all" and state.status(roi_key(roi)) != status:
            continue
        voxels = int(roi.get("stone_voxels_in_roi", 0))
        if stone_filter == "only_stone" and voxels == 0:
            continue
        if stone_filter == "only_empty" and voxels > 0:
            continue
        result.append(roi)
    return result


def sort_rois(rois: list[dict], sort: str, metrics: dict[str, dict] | None = None,
              problems: dict[str, dict] | None = None) -> list[dict]:
    """Sortuje kolejke.

    * ``suspicious``: najpierw ROI z kamieniem, rosnaco po % wokseli HU>130,
      potem rosnaco po liczbie wokseli; na koncu ROI bez kamienia.
    * ``smallest``: od najmniejszej niezerowej liczby wokseli; puste na koncu.
    * ``patient``: alfabetycznie po ``patient_id`` (+ strona, split).
    * ``problems``: najpierw ROI z ``review_problems.json`` wg priorytetu (1 -> 5,
      potem wpisy bez priorytetu), w obrebie priorytetu po pacjencie; reszta na koncu.
    """
    metrics = metrics or {}
    problems = problems or {}

    def voxels(roi):
        return int(roi.get("stone_voxels_in_roi", 0))

    def patient_key(roi):
        return (roi["patient_id"], roi["side"], roi["split"])

    if sort == "patient":
        return sorted(rois, key=patient_key)
    if sort == "problems":

        def problem_key(roi):
            entry = problems.get(roi_key(roi))
            if entry is None:
                return (2, 0, patient_key(roi))
            priority = entry.get("priority")
            return (0, priority, patient_key(roi)) if priority else (1, 0, patient_key(roi))

        return sorted(rois, key=problem_key)
    if sort == "smallest":
        return sorted(rois, key=lambda r: (voxels(r) == 0, voxels(r), patient_key(r)))
    if sort == "suspicious":

        def key(roi):
            if voxels(roi) == 0:
                return (1, 0.0, 0, patient_key(roi))
            pct = metrics.get(roi_key(roi), {}).get("pct_hu_gt_130")
            pct = 101.0 if pct is None or (isinstance(pct, float) and math.isnan(pct)) else float(pct)
            return (0, pct, voxels(roi), patient_key(roi))

        return sorted(rois, key=key)
    raise ValueError(f"Nieznane sortowanie: {sort}")


# --------------------------------------------------------------------------
# Podsumowanie (--summary)
# --------------------------------------------------------------------------


def summarize(root: Path, threshold: float = DEFAULT_HU_THRESHOLD) -> str:
    root = Path(root)
    manifest = load_manifest(root)
    state = ReviewState(root)
    lines = [f"Podsumowanie recznego przegladu masek: {root}", ""]
    header = f"{'split':<10} {'ROI':>5} {'pending':>8} {'approved':>9} {'edited':>7} {'flagged':>8} {'backupy':>8}"
    lines.append(header)
    lines.append("-" * len(header))
    per_split_changes = {}
    for split in SPLITS:
        rois = [r for r in manifest["rois"] if r["split"] == split]
        counts = state.counts(roi_key(r) for r in rois)
        edited = [r for r in rois if backup_path(root, r).exists()]
        per_split_changes[split] = edited
        lines.append(
            f"{split:<10} {len(rois):>5} {counts['pending']:>8} {counts['approved']:>9} "
            f"{counts['edited']:>7} {counts['flagged']:>8} {len(edited):>8}"
        )
    lines.append("")
    lines.append("Statystyki przed (oryginal SDT) vs po (aktualna maska) dla ROI z backupem:")
    any_changes = False
    for split, edited in per_split_changes.items():
        if not edited:
            continue
        any_changes = True
        before_vox, after_vox, before_pct, after_pct, before_hu, after_hu = [], [], [], [], [], []
        stone_before = stone_after = 0
        for roi in edited:
            image = load_image_xyz(root, roi)
            b = stone_stats(image, load_backup_xyz(root, roi), threshold)
            a = stone_stats(image, load_mask_xyz(root, roi), threshold)
            before_vox.append(b["voxels"])
            after_vox.append(a["voxels"])
            stone_before += b["voxels"] > 0
            stone_after += a["voxels"] > 0
            for src, dst_pct, dst_hu in ((b, before_pct, before_hu), (a, after_pct, after_hu)):
                if src["voxels"]:
                    dst_pct.append(src["pct_hu_gt_thr"])
                    dst_hu.append(src["mean_hu"])

        def mean(values):
            return float(np.mean(values)) if values else math.nan

        lines.append(f"  [{split}] edytowane ROI: {len(edited)}")
        lines.append(
            f"    suma wokseli kamienia: {sum(before_vox)} -> {sum(after_vox)} "
            f"({sum(before_vox) * VOXEL_VOLUME_MM3:.1f} -> {sum(after_vox) * VOXEL_VOLUME_MM3:.1f} mm^3)"
        )
        lines.append(f"    ROI z kamieniem: {stone_before} -> {stone_after}")
        lines.append(f"    sredni % wokseli > {threshold:g} HU: {mean(before_pct):.1f} -> {mean(after_pct):.1f}")
        lines.append(f"    sredni mean HU kamienia: {mean(before_hu):.1f} -> {mean(after_hu):.1f}")
    if not any_changes:
        lines.append("  (brak edytowanych masek)")
    log = read_edit_log(root)
    if log:
        actions: dict[str, int] = {}
        for row in log:
            actions[row["action"]] = actions.get(row["action"], 0) + 1
        lines.append("")
        lines.append("Wpisy w logu audytowym: " + ", ".join(f"{k}={v}" for k, v in sorted(actions.items())))
    return "\n".join(lines)
