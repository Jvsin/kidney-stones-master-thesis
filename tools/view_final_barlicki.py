"""Read-only viewer of the final Barlicki set (``06_zbior_koncowy``): CT + kidney + stone mask from the .npy files.

    python tools/view_final_barlicki.py                         # main, all splits
    python tools/view_final_barlicki.py 105L                    # jump to Kamica_nerkowa_105 L
    python tools/view_final_barlicki.py --scheme test_extra
    python tools/view_final_barlicki.py --split test --only stone
    python tools/view_final_barlicki.py --only weak             # only kidneys marked weak

Shows exactly what the models get: axial / coronal / sagittal views of the ROI
(0.75 x 0.75 x 1.25 mm; arrays are X, Y, Z, displayed with patient right on
screen left), kidney contour (green, label 2) and stone mask (red, label 1).
Nothing is ever written.

Keys: mouse wheel / up / down - axial slice, PageUp / PageDown - 10 slices,
n / p - next / previous ROI, j - next stone component, s - stones on/off,
k - kidney on/off, w - next CT window. Click on any view moves the cursor.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import TextBox
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing import barlicki_paths as paths  # noqa: E402

SCHEMES = ("main", "scanner_lightspeed", "test_extra")
WINDOWS = {"miękkie 400/40": (-160, 240), "kamienie 1500/400": (-350, 1150), "kość 2000/500": (-500, 1500)}
SPACING = (0.75, 0.75, 1.25)  # X, Y, Z mm


def patient_number(patient_id: str) -> int:
    return int(patient_id.rsplit("_", 1)[-1])


def select(rois: list[dict], split: str, only: str) -> list[dict]:
    out = [r for r in rois if split == "all" or r["split"] == split]
    if only == "stone":
        out = [r for r in out if r["has_stone"]]
    elif only == "empty":
        out = [r for r in out if not r["has_stone"]]
    elif only == "weak":
        out = [r for r in out if r.get("weak")]
    return sorted(out, key=lambda r: (patient_number(r["patient_id"]), r["side"]))


class FinalViewer:
    def __init__(self, root: Path, manifest: dict, rois: list[dict], start: int):
        self.root, self.manifest, self.rois = root, manifest, rois
        self.window = list(WINDOWS)[1]
        self.show_stone = self.show_kidney = True
        self.fig = plt.figure(figsize=(15, 8.5))
        self.fig.canvas.manager.set_window_title(f"Barlicki – zbiór końcowy ({root.name}) – tylko podgląd")
        self.ax_axial = self.fig.add_axes([0.01, 0.08, 0.40, 0.86])
        self.ax_coronal = self.fig.add_axes([0.42, 0.50, 0.27, 0.44])
        self.ax_sagittal = self.fig.add_axes([0.42, 0.04, 0.27, 0.44])
        self.ax_text = self.fig.add_axes([0.70, 0.10, 0.29, 0.86])
        self.ax_text.axis("off")
        self.box = TextBox(self.fig.add_axes([0.76, 0.03, 0.12, 0.04]), "Idź do (np. 105L) ", initial="")
        self.box.on_submit(self.goto)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.go(start)

    # ------------------------------------------------------------------ data
    def go(self, index: int) -> None:
        self.index = index % len(self.rois)
        r = self.rois[self.index]
        self.img = np.load(self.root / r["image_npy"], mmap_mode="r")
        self.mask = np.load(self.root / r["mask_npy"])
        labels, count = ndimage.label(self.mask == 1, structure=np.ones((3, 3, 3), bool))
        self.components = []
        if count:
            sizes = np.bincount(labels.ravel())[1:]
            for i in np.argsort(-sizes):
                idx = np.argwhere(labels == i + 1)
                self.components.append({"centre": tuple(int(v) for v in idx.mean(0).round()), "voxels": int(sizes[i]),
                                        "peak": int(np.asarray(self.img)[labels == i + 1].max())})
        self.comp_index = -1
        self.cursor = list(self.components[0]["centre"]) if self.components else [s // 2 for s in self.mask.shape]
        self.refresh()

    def goto(self, text: str) -> None:
        m = re.fullmatch(r"\s*(?:Kamica_nerkowa_)?(\d+)\s*_?([LRlr]?)\s*", text or "")
        if not m:
            return
        n, side = int(m.group(1)), m.group(2).upper()
        for i, r in enumerate(self.rois):
            if patient_number(r["patient_id"]) == n and (not side or r["side"] == side):
                self.go(i)
                return
        self.ax_text.set_title(f"Brak ROI {text} w tym wyborze", color="red", fontsize=9)
        self.fig.canvas.draw_idle()

    # --------------------------------------------------------------- drawing
    def show(self, ax, ct: np.ndarray, mask: np.ndarray, aspect: float, title: str, cross: tuple[float, float]) -> None:
        lo, hi = WINDOWS[self.window]
        ax.clear()
        ax.imshow(ct, cmap="gray", vmin=lo, vmax=hi, origin="lower", aspect=aspect, interpolation="nearest")
        if self.show_kidney and (mask == 2).any():
            ax.contour(np.isin(mask, (1, 2)).astype(float), levels=[0.5], colors="lime", linewidths=0.8)
        if self.show_stone and (mask == 1).any():
            ax.imshow(np.ma.masked_where(mask != 1, mask), cmap="autumn", alpha=0.55, origin="lower",
                      aspect=aspect, interpolation="nearest")
        ax.axhline(cross[1], color="cyan", lw=0.4, alpha=0.6)
        ax.axvline(cross[0], color="cyan", lw=0.4, alpha=0.6)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    def refresh(self) -> None:
        x, y, z = self.cursor
        img, mask = self.img, self.mask
        # axial: rows = Y (anterior up), cols = X flipped so patient right is on the left
        self.show(self.ax_axial, np.asarray(img[:, :, z]).T, mask[:, :, z].T, 1.0,
                  f"osiowy Z {z}/{img.shape[2] - 1}", (x, y))
        self.ax_axial.invert_xaxis()
        self.show(self.ax_coronal, np.asarray(img[:, y, :]).T, mask[:, y, :].T, SPACING[2] / SPACING[0],
                  f"czołowy Y {y}", (x, z))
        self.ax_coronal.invert_xaxis()
        self.show(self.ax_sagittal, np.asarray(img[x, :, :]).T, mask[x, :, :].T, SPACING[2] / SPACING[1],
                  f"strzałkowy X {x}", (y, z))
        self.ax_text.clear()
        self.ax_text.axis("off")
        self.ax_text.text(0, 1, self.info(), va="top", ha="left", family="monospace", fontsize=8.5,
                          transform=self.ax_text.transAxes, wrap=True)
        self.fig.canvas.draw_idle()

    def info(self) -> str:
        r = self.rois[self.index]
        hu = int(np.asarray(self.img)[tuple(self.cursor)])
        lines = [
            f"{r['patient_id']} {r['side']}   ({self.index + 1}/{len(self.rois)})",
            f"split: {r['split']}   schemat: {self.root.name}",
            f"tomograf: {r.get('scanner', '?')}, warstwa {r.get('slice_spacing_mm', '?')} mm",
            f"decyzja: {r.get('decision', '?')}" + ("   ** SŁABY **" if r.get("weak") else ""),
            f"kamień: {'TAK' if r['has_stone'] else 'nie'}   składowych: {r.get('stone_components', 0)}",
            f"wokseli kamienia: {r['stone_voxels_in_roi']}   największy: {r.get('largest_stone_mm3', 0):g} mm³",
            f"usunięte drobiny (≤3 wox): {r.get('removed_specks', 0)}",
            f"kształt XYZ: {tuple(r['roi_shape'])}",
            f"kursor X {self.cursor[0]} Y {self.cursor[1]} Z {self.cursor[2]}: {hu} HU",
            f"okno: {self.window}",
        ]
        if r.get("uncertain_report"):
            lines.append(f"niepewny opis: {r['uncertain_report']}")
        if r.get("stones_outside_kidney_rois"):
            lines.append(f"kamień poza ROI: {r['stones_outside_kidney_rois']}")
        if self.components:
            lines.append("")
            lines.append("Kamienie (j = następny):")
            for i, c in enumerate(self.components[:12], 1):
                mark = ">" if i - 1 == self.comp_index else " "
                cx, cy, cz = c["centre"]
                lines.append(f"{mark}{i:2}. Z {cz:3} Y {cy:3} X {cx:3}  {c['voxels']:5} wox  {c['peak']:5} HU")
            if len(self.components) > 12:
                lines.append(f"   … i {len(self.components) - 12} mniejszych")
        lines += ["", "n/p ROI · j kamień · s/k maska · w okno", "kółko/↑↓ przekrój · PgUp/PgDn ±10 · klik = kursor"]
        return "\n".join(lines)

    # ---------------------------------------------------------------- events
    def move_z(self, delta: int) -> None:
        self.cursor[2] = int(np.clip(self.cursor[2] + delta, 0, self.img.shape[2] - 1))
        self.refresh()

    def on_scroll(self, event) -> None:
        if event.inaxes in (self.ax_axial, self.ax_coronal, self.ax_sagittal):
            self.move_z(1 if event.button == "up" else -1)

    def on_click(self, event) -> None:
        if event.xdata is None or event.button != 1:
            return
        c, rr = int(round(event.xdata)), int(round(event.ydata))
        if event.inaxes is self.ax_axial:
            self.cursor[0], self.cursor[1] = c, rr
        elif event.inaxes is self.ax_coronal:
            self.cursor[0], self.cursor[2] = c, rr
        elif event.inaxes is self.ax_sagittal:
            self.cursor[1], self.cursor[2] = c, rr
        else:
            return
        self.cursor = [int(np.clip(v, 0, s - 1)) for v, s in zip(self.cursor, self.img.shape)]
        self.refresh()

    def on_key(self, event) -> None:
        if self.box.capturekeystrokes:
            return
        key = event.key
        if key in ("n", "right"):
            self.go(self.index + 1)
        elif key in ("p", "left"):
            self.go(self.index - 1)
        elif key == "up":
            self.move_z(1)
        elif key == "down":
            self.move_z(-1)
        elif key == "pageup":
            self.move_z(10)
        elif key == "pagedown":
            self.move_z(-10)
        elif key == "j" and self.components:
            self.comp_index = (self.comp_index + 1) % len(self.components)
            self.cursor = list(self.components[self.comp_index]["centre"])
            self.refresh()
        elif key == "s":
            self.show_stone = not self.show_stone
            self.refresh()
        elif key == "k":
            self.show_kidney = not self.show_kidney
            self.refresh()
        elif key == "w":
            names = list(WINDOWS)
            self.window = names[(names.index(self.window) + 1) % len(names)]
            self.refresh()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roi", nargs="?", help="np. 105, 105L, Kamica_nerkowa_105_R")
    parser.add_argument("--scheme", choices=SCHEMES, default="main")
    parser.add_argument("--split", choices=("all", "train", "val", "test"), default="all")
    parser.add_argument("--only", choices=("all", "stone", "empty", "weak"), default="all",
                        help="stone = z kamieniem, empty = bez kamienia, weak = słabe")
    parser.add_argument("--final", type=Path, default=paths.FINAL, help="folder 06_zbior_koncowy")
    args = parser.parse_args()
    root = args.final / args.scheme
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rois = select(manifest["rois"], args.split, args.only)
    if not rois:
        parser.error("Brak ROI dla tego wyboru")
    viewer = FinalViewer(root, manifest, rois, 0)
    if args.roi:
        viewer.goto(args.roi)
    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
