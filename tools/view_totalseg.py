"""Viewer of TotalSegmentator results for ICZMP (step 2 of datasets/iczmp/PLAN.md).

    python tools/view_totalseg.py            # first patient from patients.json
    python tools/view_totalseg.py Pac10

Shows the RAS volume in three linked views (axial, coronal, sagittal) with the
TotalSegmentator mask, the kidney ROI boxes that step 3 will crop (kidney
bounding box + the margin used for the Chinese set, ~2 cm), and the stone
slices from patients.json as bands on the coronal and sagittal views:
red = stones_slices, orange = slice numbers from info.txt, grey = uncertain.

Click a view to move the cursor there. The mouse wheel moves the slice of the
view under the cursor, arrow keys move the axial slice, J/K jump to the
next/previous stone slice range. Images use radiological convention: patient
right on the left of the screen, anterior up in the axial view.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.widgets import RadioButtons

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "datasets" / "iczmp"

KIDNEY_LABELS = {"kidney_right": 2, "kidney_left": 3}
BLADDER_LABEL = 21
# Margin of preprocess_chinese_roi.py: (27, 27, 16) voxels at (0.75, 0.75, 1.25) mm.
ROI_MARGIN_MM = (27 * 0.75, 27 * 0.75, 16 * 1.25)
WINDOWS = {
    "soft 40/400": (40.0, 400.0),
    "stone 400/1200": (400.0, 1200.0),
    "bone 500/2000": (500.0, 2000.0),
}
OVERLAYS = ("kidneys", "kidneys + bladder", "all labels", "none")
COLORS = {2: (1.0, 0.2, 0.8), 3: (0.1, 0.9, 0.9), BLADDER_LABEL: (1.0, 0.85, 0.1)}
BAND_COLORS = {"stones_slices": "red", "stone": "orange", "uncertain": "grey"}


def stone_bands(record: dict[str, Any]) -> list[tuple[int, int, str]]:
    """(z_low, z_high, kind) for every annotated stone range of a patient."""
    bands = [(low, high, "stones_slices") for low, high in record.get("stone_slices_z", [])]
    for note in record.get("slice_notes", []):
        low, high = note["z_range"]
        bands.append((low, high, note["status"]))
    return sorted(bands)


def roi_boxes(mask: np.ndarray, spacing: tuple[float, float, float]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Kidney bounding boxes with the step-3 margin, as inclusive voxel ranges."""
    margin = np.ceil(np.asarray(ROI_MARGIN_MM) / np.asarray(spacing)).astype(int)
    boxes = {}
    for name, label in KIDNEY_LABELS.items():
        present = mask == label
        if not present.any():
            continue
        low, high = [], []
        for axis in range(3):
            other = tuple(a for a in range(3) if a != axis)
            hits = np.flatnonzero(present.any(axis=other))
            low.append(hits[0])
            high.append(hits[-1])
        start = np.maximum(np.array(low) - margin, 0)
        stop = np.minimum(np.array(high) + margin, np.array(mask.shape) - 1)
        boxes[name] = (start, stop)
    return boxes


def bands_outside_rois(bands, boxes) -> list[tuple[int, int, str]]:
    """Stone ranges that do not overlap the z range of any kidney ROI."""
    outside = []
    for low, high, kind in bands:
        if not any(low <= stop[2] and high >= start[2] for start, stop in boxes.values()):
            outside.append((low, high, kind))
    return outside


def overlay_rgba(labels: np.ndarray, mode: str, alpha: float = 0.45) -> np.ndarray:
    rgba = np.zeros(labels.shape + (4,), dtype=np.float32)
    if mode == "none":
        return rgba
    if mode == "all labels":
        rng = np.random.default_rng(0)
        lut = np.concatenate([np.zeros((1, 3)), rng.uniform(0.2, 1.0, (255, 3))])
        present = labels > 0
        rgba[..., :3] = lut[labels.astype(int)]
        rgba[..., 3] = present * alpha
        return rgba
    shown = dict(COLORS) if mode == "kidneys + bladder" else {k: COLORS[k] for k in KIDNEY_LABELS.values()}
    for label, color in shown.items():
        hit = labels == label
        rgba[hit, :3] = color
        rgba[hit, 3] = alpha
    return rgba


class TotalsegViewer:
    def __init__(self, source: Path, records: list[dict[str, Any]], summary: dict[str, Any], start: str):
        self.source = source
        self.records = {r["patient_id"]: r for r in records}
        self.summary = summary.get("patients", {})
        self.window = WINDOWS["soft 40/400"]
        self.overlay = OVERLAYS[0]

        self.fig = plt.figure(figsize=(15, 8.5))
        self.fig.canvas.manager.set_window_title("ICZMP TotalSegmentator viewer")
        self.ax_axial = self.fig.add_axes([0.01, 0.20, 0.30, 0.74])
        self.ax_coronal = self.fig.add_axes([0.32, 0.20, 0.25, 0.74])
        self.ax_sagittal = self.fig.add_axes([0.58, 0.20, 0.25, 0.74])
        self.views = (self.ax_axial, self.ax_coronal, self.ax_sagittal)
        for ax in self.views:
            ax.set_xticks([])
            ax.set_yticks([])
        self.info = self.fig.text(0.01, 0.02, "", fontsize=9, family="monospace", va="bottom")

        names = list(self.records)
        self.fig.text(0.85, 0.955, "patient", fontsize=9)
        self.patient_buttons = RadioButtons(
            self.fig.add_axes([0.85, 0.47, 0.06, 0.48]), names, active=names.index(start)
        )
        self.fig.text(0.92, 0.955, "overlay", fontsize=9)
        self.overlay_buttons = RadioButtons(self.fig.add_axes([0.92, 0.78, 0.075, 0.17]), OVERLAYS)
        self.fig.text(0.92, 0.735, "window", fontsize=9)
        self.window_buttons = RadioButtons(self.fig.add_axes([0.92, 0.6, 0.075, 0.13]), list(WINDOWS))
        for buttons in (self.patient_buttons, self.overlay_buttons, self.window_buttons):
            for label in buttons.labels:
                label.set_fontsize(8)
        self.patient_buttons.on_clicked(self.open)
        self.overlay_buttons.on_clicked(self.set_overlay)
        self.window_buttons.on_clicked(self.set_window)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.open(start)

    # --- data -----------------------------------------------------------------
    def open(self, patient_id: str) -> None:
        self.ax_axial.set_title(f"loading {patient_id}...")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        record = self.records[patient_id]
        image_path = self.source / "preprocessed_ras" / Path(record["image"].replace("\\", "/"))
        mask_path = self.source / "totalseg" / patient_id / f"{patient_id}_totalseg.nii.gz"
        image = nib.load(str(image_path))
        self.patient_id = patient_id
        self.image = np.asarray(image.dataobj, dtype=np.int16)
        self.spacing = tuple(float(v) for v in image.header.get_zooms()[:3])
        if mask_path.is_file():
            mask = nib.load(str(mask_path))
            if mask.shape != image.shape or not np.allclose(mask.affine, image.affine, atol=1e-4):
                raise ValueError(f"{patient_id}: mask geometry differs from image")
            self.mask = np.asarray(mask.dataobj, dtype=np.uint8)
        else:
            self.mask = np.zeros(self.image.shape, dtype=np.uint8)
        self.boxes = roi_boxes(self.mask, self.spacing)
        self.bands = stone_bands(record)
        kidney = np.isin(self.mask, list(KIDNEY_LABELS.values()))
        if kidney.any():
            self.cursor = [int(v) for v in np.argwhere(kidney).mean(axis=0)]
        else:
            self.cursor = [s // 2 for s in self.image.shape]
        self.draw_static()
        self.refresh()

    # --- drawing ----------------------------------------------------------------
    def slices(self):
        i, j, k = self.cursor
        flip = slice(None, None, -1)  # patient right on the left of the screen
        return (
            (self.image[flip, :, k].T, self.mask[flip, :, k].T),
            (self.image[flip, j, :].T, self.mask[flip, j, :].T),
            (self.image[i, :, :].T, self.mask[i, :, :].T),
        )

    def draw_static(self) -> None:
        sx, sy, sz = self.spacing
        aspects = (sy / sx, sz / sx, sz / sy)
        self.image_artists, self.mask_artists, self.cross = [], [], []
        for ax in self.views:
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
        for ax, (img, lab), aspect in zip(self.views, self.slices(), aspects):
            self.image_artists.append(ax.imshow(img, cmap="gray", origin="lower", aspect=aspect))
            self.mask_artists.append(ax.imshow(overlay_rgba(lab, self.overlay), origin="lower", aspect=aspect))
            self.cross.append((ax.axhline(0, color="yellow", lw=0.6, alpha=0.6),
                               ax.axvline(0, color="yellow", lw=0.6, alpha=0.6)))
        nx, ny, _ = self.image.shape
        for ax in (self.ax_coronal, self.ax_sagittal):
            for low, high, kind in self.bands:
                ax.axhspan(low - 0.5, high + 0.5, color=BAND_COLORS[kind], alpha=0.25, lw=0)
        self.ax_axial.text(0.01, 0.5, "R", color="yellow", transform=self.ax_axial.transAxes)
        self.ax_axial.text(0.97, 0.5, "L", color="yellow", transform=self.ax_axial.transAxes)
        self.ax_coronal.text(0.01, 0.5, "R", color="yellow", transform=self.ax_coronal.transAxes)
        self.ax_sagittal.text(0.01, 0.5, "P", color="yellow", transform=self.ax_sagittal.transAxes)
        self.ax_sagittal.text(0.96, 0.5, "A", color="yellow", transform=self.ax_sagittal.transAxes)
        self.box_patches = []
        for name, (start, stop) in self.boxes.items():
            color = COLORS[KIDNEY_LABELS[name]]
            x0, x1 = nx - 1 - stop[0], nx - 1 - start[0]  # flipped i axis
            self.box_patches.append((self.ax_axial, Rectangle((x0, start[1]), x1 - x0, stop[1] - start[1],
                                                              fill=False, ec=color, ls="--", lw=1), name, 2))
            self.box_patches.append((self.ax_coronal, Rectangle((x0, start[2]), x1 - x0, stop[2] - start[2],
                                                                fill=False, ec=color, ls="--", lw=1), name, 1))
            self.box_patches.append((self.ax_sagittal, Rectangle((start[1], start[2]), stop[1] - start[1],
                                                                 stop[2] - start[2], fill=False, ec=color,
                                                                 ls="--", lw=1), name, 0))
        for ax, patch, _, _ in self.box_patches:
            ax.add_patch(patch)
        self.update_info()

    def refresh(self) -> None:
        i, j, k = self.cursor
        nx = self.image.shape[0]
        level, width = self.window
        for img_artist, mask_artist, (img, lab) in zip(self.image_artists, self.mask_artists, self.slices()):
            img_artist.set_data(img)
            img_artist.set_clim(level - width / 2, level + width / 2)
            mask_artist.set_data(overlay_rgba(lab, self.overlay))
        positions = ((j, nx - 1 - i), (k, nx - 1 - i), (k, j))
        for (hline, vline), (y, x) in zip(self.cross, positions):
            hline.set_ydata([y, y])
            vline.set_xdata([x, x])
        # an ROI box is drawn only where the current slice cuts through it
        for ax, patch, name, axis in self.box_patches:
            start, stop = self.boxes[name]
            patch.set_visible(bool(start[axis] <= self.cursor[axis] <= stop[axis]))
        in_band = [kind for low, high, kind in self.bands if low <= k <= high]
        label = int(self.mask[i, j, k])
        self.ax_axial.set_title(
            f"{self.patient_id}  axial z={k}/{self.image.shape[2] - 1}"
            + (f"  [{', '.join(sorted(set(in_band)))}]" if in_band else ""),
            fontsize=10, color="red" if in_band else "black",
        )
        self.ax_coronal.set_title(f"coronal y={j}   HU={self.image[i, j, k]}  label={label}", fontsize=10)
        self.ax_sagittal.set_title(f"sagittal x={i}", fontsize=10)
        self.fig.canvas.draw_idle()

    def update_info(self) -> None:
        summary = self.summary.get(self.patient_id, {})
        volumes = summary.get("volumes_ml", {})
        record = self.records[self.patient_id]
        lines = [
            f"{self.patient_id}  shape {list(self.image.shape)}  spacing {tuple(round(s, 3) for s in self.spacing)} mm"
            + (f"   merged: {', '.join(record['merged_duplicates'])}" if record.get("merged_duplicates") else ""),
            "kidney R {:.1f} ml (magenta)   kidney L {:.1f} ml (cyan)   bladder {:.1f} ml".format(
                volumes.get("kidney_right", 0), volumes.get("kidney_left", 0), volumes.get("urinary_bladder", 0)),
            "warnings: " + ("; ".join(summary.get("warnings", [])) or "none"),
        ]
        for name, (start, stop) in self.boxes.items():
            lines.append(f"ROI {name}: z {start[2]}-{stop[2]}  (dashed box, margin ~2 cm)")
        if not self.boxes:
            lines.append("ROI: no kidney in mask")
        band_text = ", ".join(f"{a}-{b}" + ("?" if kind == "uncertain" else "") for a, b, kind in self.bands)
        lines.append(f"stone slices z: {band_text or '-'}")
        outside = bands_outside_rois(self.bands, self.boxes)
        if outside:
            lines.append("OUTSIDE kidney ROIs (z): " + ", ".join(f"{a}-{b}" for a, b, _ in outside))
        if record.get("pending_decision"):
            lines.append(f"pending: {record['pending_decision']}")
        self.info.set_text("\n".join(lines))

    # --- events -----------------------------------------------------------------
    def set_overlay(self, mode: str) -> None:
        self.overlay = mode
        self.refresh()

    def set_window(self, name: str) -> None:
        self.window = WINDOWS[name]
        self.refresh()

    def move(self, axis: int, delta: int) -> None:
        self.cursor[axis] = int(np.clip(self.cursor[axis] + delta, 0, self.image.shape[axis] - 1))
        self.refresh()

    def on_click(self, event) -> None:
        if event.inaxes not in self.views or event.xdata is None or event.button != 1:
            return
        nx, ny, nz = self.image.shape
        x, y = int(round(event.xdata)), int(round(event.ydata))
        if event.inaxes is self.ax_axial:
            self.cursor[0], self.cursor[1] = nx - 1 - x, y
        elif event.inaxes is self.ax_coronal:
            self.cursor[0], self.cursor[2] = nx - 1 - x, y
        else:
            self.cursor[1], self.cursor[2] = x, y
        self.cursor = [int(np.clip(c, 0, s - 1)) for c, s in zip(self.cursor, self.image.shape)]
        self.refresh()

    def on_scroll(self, event) -> None:
        axis = {self.ax_axial: 2, self.ax_coronal: 1, self.ax_sagittal: 0}.get(event.inaxes)
        if axis is not None:
            self.move(axis, 1 if event.button == "up" else -1)

    def on_key(self, event) -> None:
        moves = {"up": 1, "down": -1, "pageup": 10, "pagedown": -10}
        if event.key in moves:
            self.move(2, moves[event.key])
        elif event.key in ("j", "k") and self.bands:
            starts = sorted({low for low, _, _ in self.bands})
            k = self.cursor[2]
            if event.key == "j":
                target = next((s for s in starts if s > k), starts[0])
            else:
                target = next((s for s in reversed(starts) if s < k), starts[-1])
            self.cursor[2] = target
            self.refresh()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patient", nargs="?", help="Patient ID, e.g. Pac10 or 10 (default: first)")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()
    try:
        manifest = json.loads((args.source / "patients.json").read_text(encoding="utf-8"))
        records = manifest["splits"]["test"]
        summary_path = args.source / "totalseg" / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        ids = [r["patient_id"] for r in records]
        start = ids[0]
        if args.patient:
            start = args.patient if args.patient.lower().startswith("pac") else f"Pac{args.patient}"
            start = next((pid for pid in ids if pid.lower() == start.lower()), None)
            if start is None:
                raise ValueError(f"Patient not in patients.json: {args.patient}")
        viewer = TotalsegViewer(args.source, records, summary, start)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    plt.show()
    return 0 if viewer else 1


if __name__ == "__main__":
    sys.exit(main())
