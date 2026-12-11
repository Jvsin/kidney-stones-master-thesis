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

Manual ROI (when TotalSegmentator missed a kidney): choose the side in
"manual ROI", drag a rectangle around the kidney on the coronal view and
another on the axial view, then press "save ROI". The kidney extent is stored
in ``datasets/iczmp/roi_overrides.json`` (voxel indices of the RAS volume,
without margin) and replaces the TotalSegmentator kidney for that side; step 3
adds the same ~2 cm margin. Manual boxes are drawn with solid lines.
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
from matplotlib.widgets import Button, RadioButtons, RectangleSelector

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
OVERRIDES_FILENAME = "roi_overrides.json"
MANUAL_MODES = ("off", "kidney_right", "kidney_left")


def stone_bands(record: dict[str, Any]) -> list[tuple[int, int, str]]:
    """(z_low, z_high, kind) for every annotated stone range of a patient."""
    bands = [(low, high, "stones_slices") for low, high in record.get("stone_slices_z", [])]
    for note in record.get("slice_notes", []):
        low, high = note["z_range"]
        bands.append((low, high, note["status"]))
    return sorted(bands)


def kidney_extents(mask: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Inclusive voxel bounding box of each kidney label (no margin)."""
    extents = {}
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
        extents[name] = (np.array(low), np.array(high))
    return extents


def roi_boxes(
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    manual: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Kidney boxes with the step-3 margin, as inclusive voxel ranges.

    ``manual`` kidney extents replace the TotalSegmentator ones per side.
    """
    margin = np.ceil(np.asarray(ROI_MARGIN_MM) / np.asarray(spacing)).astype(int)
    extents = kidney_extents(mask)
    extents.update(manual or {})
    boxes = {}
    for name in KIDNEY_LABELS:
        if name not in extents:
            continue
        low, high = (np.asarray(v, dtype=int) for v in extents[name])
        start = np.maximum(low - margin, 0)
        stop = np.minimum(high + margin, np.array(mask.shape) - 1)
        boxes[name] = (start, stop)
    return boxes


def selection_to_extent(
    axial: tuple[float, float, float, float] | None,
    coronal: tuple[float, float, float, float] | None,
    shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Kidney extent from rectangles drawn on the axial and coronal views.

    Rectangles are matplotlib extents (xmin, xmax, ymin, ymax) in screen data
    coordinates; screen x is the flipped i axis (patient right on the left).
    The axial view gives i and j, the coronal view gives i and z; i is the
    union of both. Returns None until both rectangles exist.
    """
    if axial is None or coronal is None:
        return None
    nx = shape[0]

    def i_range(xmin, xmax):
        return nx - 1 - xmax, nx - 1 - xmin

    ai = i_range(axial[0], axial[1])
    ci = i_range(coronal[0], coronal[1])
    low = np.array([min(ai[0], ci[0]), axial[2], coronal[2]])
    high = np.array([max(ai[1], ci[1]), axial[3], coronal[3]])
    low = np.clip(np.floor(low), 0, np.array(shape) - 1).astype(int)
    high = np.clip(np.ceil(high), 0, np.array(shape) - 1).astype(int)
    return low, high


def load_overrides(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def manual_extents(overrides: dict[str, Any], patient_id: str, shape) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    result = {}
    for side, entry in overrides.get(patient_id, {}).items():
        if list(entry["shape"]) != list(shape):
            raise ValueError(f"{patient_id}/{side}: manual ROI was drawn on a volume of shape {entry['shape']}")
        result[side] = (np.array(entry["kidney_low"]), np.array(entry["kidney_high"]))
    return result


def save_override(path: Path, patient_id: str, side: str, extent, shape) -> None:
    overrides = load_overrides(path)
    low, high = extent
    overrides.setdefault(patient_id, {})[side] = {
        "kidney_low": [int(v) for v in low],
        "kidney_high": [int(v) for v in high],
        "shape": [int(v) for v in shape],
        "index_space": "RAS voxel indices of preprocessed_ras image, inclusive, without margin",
    }
    path.write_text(json.dumps(dict(sorted(overrides.items())), indent=2) + "\n", encoding="utf-8")


def delete_override(path: Path, patient_id: str, side: str) -> bool:
    overrides = load_overrides(path)
    if side not in overrides.get(patient_id, {}):
        return False
    del overrides[patient_id][side]
    if not overrides[patient_id]:
        del overrides[patient_id]
    path.write_text(json.dumps(overrides, indent=2) + "\n", encoding="utf-8")
    return True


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
    # Folders inside ``source``; subclasses for other datasets override them.
    RAS_DIRNAME = "preprocessed_ras"
    TOTALSEG_DIRNAME = "totalseg"
    OVERRIDES_RELPATH = OVERRIDES_FILENAME

    def __init__(self, source: Path, records: list[dict[str, Any]], summary: dict[str, Any], start: str):
        self.source = source
        self.records = {r["patient_id"]: r for r in records}
        self.summary = summary.get("patients", {})
        self.window = WINDOWS["soft 40/400"]
        self.overlay = OVERLAYS[0]
        self.overrides_path = source / self.OVERRIDES_RELPATH
        self.manual_side = "off"
        self.draft: dict[str, Any] = {"axial": None, "coronal": None}
        self.selectors: list[RectangleSelector] = []
        # J/K/L are used here; matplotlib binds k/l to log scale by default.
        for keymap in ("keymap.xscale", "keymap.yscale"):
            plt.rcParams[keymap] = [k for k in plt.rcParams[keymap] if k.lower() not in ("k", "l")]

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
        self.fig.text(0.92, 0.555, "manual ROI", fontsize=9)
        self.manual_buttons = RadioButtons(self.fig.add_axes([0.92, 0.42, 0.075, 0.13]), MANUAL_MODES)
        self.save_button = Button(self.fig.add_axes([0.92, 0.36, 0.075, 0.045]), "save ROI")
        self.delete_button = Button(self.fig.add_axes([0.92, 0.305, 0.075, 0.045]), "delete ROI")
        self.manual_status = self.fig.text(0.85, 0.27, "", fontsize=8, va="top", wrap=True)
        for buttons in (self.patient_buttons, self.overlay_buttons, self.window_buttons, self.manual_buttons):
            for label in buttons.labels:
                label.set_fontsize(8)
        self.patient_buttons.on_clicked(self.open)
        self.overlay_buttons.on_clicked(self.set_overlay)
        self.window_buttons.on_clicked(self.set_window)
        self.manual_buttons.on_clicked(self.set_manual_side)
        self.save_button.on_clicked(self.save_manual)
        self.delete_button.on_clicked(self.delete_manual)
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
        image_path = self.source / self.RAS_DIRNAME / Path(record["image"].replace("\\", "/"))
        mask_path = self.source / self.TOTALSEG_DIRNAME / patient_id / f"{patient_id}_totalseg.nii.gz"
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
        self.manual = manual_extents(load_overrides(self.overrides_path), patient_id, self.image.shape)
        self.boxes = roi_boxes(self.mask, self.spacing, self.manual)
        self.draft = {"axial": None, "coronal": None}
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
            style = "-" if name in self.manual else "--"
            x0, x1 = nx - 1 - stop[0], nx - 1 - start[0]  # flipped i axis
            self.box_patches.append((self.ax_axial, Rectangle((x0, start[1]), x1 - x0, stop[1] - start[1],
                                                              fill=False, ec=color, ls=style, lw=1.2), name, 2))
            self.box_patches.append((self.ax_coronal, Rectangle((x0, start[2]), x1 - x0, stop[2] - start[2],
                                                                fill=False, ec=color, ls=style, lw=1.2), name, 1))
            self.box_patches.append((self.ax_sagittal, Rectangle((start[1], start[2]), stop[1] - start[1],
                                                                 stop[2] - start[2], fill=False, ec=color,
                                                                 ls=style, lw=1.2), name, 0))
        for ax, patch, _, _ in self.box_patches:
            ax.add_patch(patch)
        self.build_selectors()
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
            kind = "MANUAL, solid box" if name in self.manual else "TotalSegmentator, dashed box"
            lines.append(f"ROI {name}: z {start[2]}-{stop[2]}  ({kind}, margin ~2 cm)")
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

    # --- manual ROI ---------------------------------------------------------------
    def build_selectors(self) -> None:
        """Rectangle selectors on the axial and coronal views (recreated after ax.clear)."""
        for selector in self.selectors:
            selector.set_active(False)
        self.selectors = []
        for ax, view in ((self.ax_axial, "axial"), (self.ax_coronal, "coronal")):
            selector = RectangleSelector(
                ax, lambda press, release, view=view: self.on_select(view),
                useblit=False, button=[1], minspanx=3, minspany=3, spancoords="data", interactive=True,
                props={"edgecolor": "yellow", "facecolor": "none", "linewidth": 1.5},
            )
            selector.set_active(self.manual_side != "off")
            selector.view = view
            self.selectors.append(selector)
        self.update_manual_status()

    def on_select(self, view: str) -> None:
        selector = next(s for s in self.selectors if s.view == view)
        self.draft[view] = tuple(float(v) for v in selector.extents)
        self.update_manual_status()

    def update_manual_status(self) -> None:
        if self.manual_side == "off":
            self.manual_status.set_text("manual ROI off")
        else:
            extent = selection_to_extent(self.draft["axial"], self.draft["coronal"], self.image.shape)
            todo = [v for v in ("coronal", "axial") if self.draft[v] is None]
            if extent is None:
                text = f"{self.manual_side}: draw a box on\n" + " and ".join(todo) + " view"
            else:
                low, high = extent
                text = (f"{self.manual_side}: ready\n"
                        f"i {low[0]}-{high[0]} j {low[1]}-{high[1]}\nz {low[2]}-{high[2]}\npress 'save ROI'")
            self.manual_status.set_text(text)
        self.fig.canvas.draw_idle()

    def set_manual_side(self, side: str) -> None:
        self.manual_side = side
        self.draft = {"axial": None, "coronal": None}
        for selector in self.selectors:
            selector.clear()
            selector.set_active(side != "off")
        self.update_manual_status()

    def save_manual(self, _event=None) -> None:
        if self.manual_side == "off":
            self.manual_status.set_text("choose a side first")
            self.fig.canvas.draw_idle()
            return
        extent = selection_to_extent(self.draft["axial"], self.draft["coronal"], self.image.shape)
        if extent is None:
            self.update_manual_status()
            return
        save_override(self.overrides_path, self.patient_id, self.manual_side, extent, self.image.shape)
        self.reload_rois(f"saved {self.manual_side}")

    def delete_manual(self, _event=None) -> None:
        if self.manual_side == "off":
            return
        removed = delete_override(self.overrides_path, self.patient_id, self.manual_side)
        self.reload_rois(f"deleted {self.manual_side}" if removed else f"no manual {self.manual_side}")

    def reload_rois(self, message: str) -> None:
        self.manual = manual_extents(load_overrides(self.overrides_path), self.patient_id, self.image.shape)
        self.boxes = roi_boxes(self.mask, self.spacing, self.manual)
        side = self.manual_side
        self.draw_static()
        self.manual_side = side
        self.set_manual_side(side)
        self.manual_status.set_text(message)
        self.refresh()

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
        if self.manual_side != "off" and event.inaxes in (self.ax_axial, self.ax_coronal):
            return  # left-drag draws the ROI rectangle; use the sagittal view or "off" to move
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
