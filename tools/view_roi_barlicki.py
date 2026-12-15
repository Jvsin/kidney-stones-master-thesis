"""Viewer of the Barlicki kidney ROIs (``04_wycinanie_roi_nerek``) for manual review.

    python tools/view_roi_barlicki.py               # all ROIs, from the first one
    python tools/view_roi_barlicki.py 105           # Kamica_nerkowa_105 (first side)
    python tools/view_roi_barlicki.py 105L
    python tools/view_roi_barlicki.py --review      # only ROIs listed by tools/barlicki_roi_review.py, by priority

Window:
    axial / coronal / sagittal views of the ROI (0.75 x 0.75 x 1.25 mm,
    radiological convention: patient right on screen left), kidney mask
    contour (green) and stone candidates (red: voxels >= threshold HU in the
    kidney region, same rule as tools/barlicki_roi_review.py);
    coronal MIP of the ROI - stones and bones are bright; a click jumps there;
    text: candidates, review reasons, stone data from the RIS report.

Keys: mouse wheel / up / down - axial slice, PageUp / PageDown - 10 slices,
j - jump to the next candidate, n / p - next / previous ROI, c - candidates
on/off, k - kidney contour on/off. Click on any view moves the cursor.
"""

import argparse
import json
import re
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.widgets import Button, CheckButtons, RadioButtons, TextBox

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing import barlicki_paths as paths  # noqa: E402
from tools import barlicki_roi_review as review  # noqa: E402

WINDOWS = {
    "soft 40/400": (40.0, 400.0),
    "stone 400/1200": (400.0, 1200.0),
    "bone 500/2000": (500.0, 2000.0),
}
SX, SY, SZ = review.SPACING


def patient_number(patient_id: str) -> int:
    return int(patient_id.rsplit("_", 1)[-1])


class RoiViewer:
    def __init__(self, root: Path, rois: list[dict], start: int, reasons: dict[str, dict], table: pd.DataFrame):
        self.root = root
        self.rois = rois
        self.reasons = reasons
        self.table = table
        self.index = start
        self.window = WINDOWS["soft 40/400"]
        self.show_candidates = True
        self.show_kidney = True
        self.threshold = review.CANDIDATE_HU
        self.candidate_cycle = 0
        for keymap in ("keymap.pan", "keymap.back", "keymap.forward", "keymap.home"):
            plt.rcParams[keymap] = [k for k in plt.rcParams[keymap] if k not in ("p", "n", "c", "k", "j")]

        self.fig = plt.figure(figsize=(16, 9))
        self.fig.canvas.manager.set_window_title("Barlicki – ROI nerek")
        self.ax_axial = self.fig.add_axes([0.01, 0.30, 0.33, 0.64])
        self.ax_coronal = self.fig.add_axes([0.35, 0.30, 0.20, 0.64])
        self.ax_sagittal = self.fig.add_axes([0.56, 0.30, 0.20, 0.64])
        self.ax_mip = self.fig.add_axes([0.77, 0.52, 0.12, 0.42])
        self.views = (self.ax_axial, self.ax_coronal, self.ax_sagittal, self.ax_mip)
        self.text = self.fig.text(0.01, 0.01, "", fontsize=8, family="monospace", va="bottom")

        self.btn_prev = Button(self.fig.add_axes([0.905, 0.90, 0.04, 0.04]), "< prev")
        self.btn_next = Button(self.fig.add_axes([0.95, 0.90, 0.04, 0.04]), "next >")
        self.btn_prev.on_clicked(lambda _e: self.go(self.index - 1))
        self.btn_next.on_clicked(lambda _e: self.go(self.index + 1))
        self.goto_box = TextBox(self.fig.add_axes([0.93, 0.85, 0.06, 0.035]), "nr ", initial="")
        self.goto_box.on_submit(self.goto)
        self.position = self.fig.text(0.905, 0.82, "", fontsize=8)
        self.fig.text(0.905, 0.78, "okno HU", fontsize=8)
        self.window_buttons = RadioButtons(self.fig.add_axes([0.905, 0.66, 0.09, 0.11]), list(WINDOWS))
        self.window_buttons.on_clicked(self.set_window)
        self.checks = CheckButtons(self.fig.add_axes([0.905, 0.57, 0.09, 0.08]),
                                   ["kandydaci (c)", "kontur nerki (k)"], [True, True])
        self.checks.on_clicked(self.toggle)
        self.threshold_box = TextBox(self.fig.add_axes([0.95, 0.52, 0.04, 0.035]), "próg HU ",
                                     initial=f"{self.threshold:g}")
        self.threshold_box.on_submit(self.set_threshold)
        self.btn_jump = Button(self.fig.add_axes([0.905, 0.465, 0.085, 0.04]), "następny kandydat (j)")
        self.btn_jump.on_clicked(lambda _e: self.jump_candidate())
        for buttons in (self.window_buttons, self.checks):
            for label in buttons.labels:
                label.set_fontsize(8)

        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.go(start)

    # ---------- data ----------
    @property
    def roi(self) -> dict:
        return self.rois[self.index]

    @property
    def key(self) -> str:
        return f"{self.roi['patient_id']}_{self.roi['side']}"

    def go(self, index: int) -> None:
        self.index = index % len(self.rois)
        self.ax_axial.set_title(f"wczytywanie {self.key}...", fontsize=10)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        self.image = np.load(self.root / self.roi["image_npy"])
        self.mask = np.load(self.root / self.roi["mask_npy"])
        self.kidney = self.mask == review.LABEL_KIDNEY
        self.stone = self.mask == 1
        self.compute_candidates()
        kidney_voxels = np.argwhere(self.kidney)
        self.cursor = [int(v) for v in (kidney_voxels.mean(axis=0) if len(kidney_voxels) else
                                        np.array(self.image.shape) // 2)]
        if self.components:
            self.cursor = list(self.components[0]["centroid"])
        self.candidate_cycle = 0
        self.mip = np.clip(self.image, -200, 1500).max(axis=1)
        self.position.set_text(f"{self.index + 1} / {len(self.rois)}")
        self.text.set_text(self.info_text())
        self.refresh()

    def compute_candidates(self) -> None:
        self.labels, self.components = review.find_candidates(self.image, self.mask, threshold=self.threshold)

    def goto(self, text: str) -> None:
        match = re.fullmatch(r"\s*(?:Kamica_nerkowa_)?(\d+)\s*_?\s*([LRlr]?)\s*", text or "")
        if not match:
            return
        pid, side = f"Kamica_nerkowa_{match.group(1)}", match.group(2).upper()
        for i, roi in enumerate(self.rois):
            if roi["patient_id"] == pid and (not side or roi["side"] == side):
                self.go(i)
                return
        print(f"{pid}{'_' + side if side else ''}: brak na liście (inny tryb? bez --review)")

    # ---------- drawing ----------
    def planes(self, volume: np.ndarray):
        i, j, k = self.cursor
        return (volume[::-1, :, k].T, volume[::-1, j, :].T, volume[i, :, :].T)

    def refresh(self) -> None:
        level, width = self.window
        aspects = (SY / SX, SZ / SX, SZ / SY)
        titles = ("axial", "coronal", "sagittal")
        nx = self.image.shape[0]
        i, j, k = self.cursor
        for ax, img, kid, cand, stone, aspect, title in zip(
                self.views[:3], self.planes(self.image), self.planes(self.kidney), self.planes(self.labels > 0),
                self.planes(self.stone), aspects, titles):
            ax.clear()
            ax.imshow(img, cmap="gray", origin="lower", vmin=level - width / 2, vmax=level + width / 2,
                      aspect=aspect, interpolation="nearest")
            if self.show_kidney and kid.any():
                ax.contour(kid, levels=[0.5], colors="lime", linewidths=0.7)
            if self.show_candidates and cand.any():
                ax.imshow(np.ma.masked_where(~cand, cand), cmap="autumn", alpha=0.55, origin="lower",
                          aspect=aspect, interpolation="nearest")
            if stone.any():
                ax.contour(stone, levels=[0.5], colors="cyan", linewidths=0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title, fontsize=9)
        # cursor lines
        self.ax_axial.axvline(nx - 1 - i, color="yellow", lw=0.4)
        self.ax_axial.axhline(j, color="yellow", lw=0.4)
        self.ax_coronal.axvline(nx - 1 - i, color="yellow", lw=0.4)
        self.ax_coronal.axhline(k, color="yellow", lw=0.4)
        self.ax_sagittal.axvline(j, color="yellow", lw=0.4)
        self.ax_sagittal.axhline(k, color="yellow", lw=0.4)
        self.ax_axial.text(0.01, 0.5, "R", color="yellow", transform=self.ax_axial.transAxes, fontsize=8)
        self.ax_axial.text(0.97, 0.5, "L", color="yellow", transform=self.ax_axial.transAxes, fontsize=8)
        self.ax_sagittal.text(0.01, 0.5, "P", color="yellow", transform=self.ax_sagittal.transAxes, fontsize=8)
        self.ax_sagittal.text(0.96, 0.5, "A", color="yellow", transform=self.ax_sagittal.transAxes, fontsize=8)

        self.ax_mip.clear()
        self.ax_mip.imshow(self.mip[::-1].T, cmap="gray", origin="lower", vmin=0, vmax=800, aspect=SZ / SX)
        if self.show_kidney:
            self.ax_mip.contour(self.kidney.any(axis=1)[::-1].T, levels=[0.5], colors="lime", linewidths=0.5)
        for number, comp in enumerate(self.components[:15], start=1):
            cx, _, cz = comp["centroid"]
            self.ax_mip.text(nx - 1 - cx, cz, str(number), color="red", fontsize=7, ha="center", va="center")
        self.ax_mip.axhline(k, color="yellow", lw=0.5)
        self.ax_mip.set_xticks([])
        self.ax_mip.set_yticks([])
        self.ax_mip.set_title("MIP czołowy (klik = skok)", fontsize=8)

        reason = self.reasons.get(self.key, {})
        prio = reason.get("priority")
        prio_text = "" if prio is None or pd.isna(prio) else f"   DO PRZEJRZENIA (priorytet {int(prio)})"
        self.fig.suptitle(f"{self.key}   ROI {self.roi['roi_shape']}   slice z {k}/{self.image.shape[2] - 1}"
                          f"{prio_text}", fontsize=11, color="red" if prio_text else "black", y=0.985)
        self.fig.canvas.draw_idle()

    def info_text(self) -> str:
        roi = self.roi
        lines = []
        n = len(self.components)
        biggest = ", ".join(f"#{i} {c['volume_mm3']:g} mm³/{c['max_extent_mm']:g} mm/{c['peak_hu']} HU"
                            + (" [krawędź]" if c["touches_roi_border"] else "")
                            for i, c in enumerate(self.components[:4], start=1))
        lines.append(f"KANDYDACI (≥{self.threshold:g} HU, szczyt ≥{review.CANDIDATE_PEAK_HU:g} HU): {n}   {biggest}")
        lines.append(f"nerka: {roi.get('kidney_ml', '-')} ml ({roi.get('kidney_source')}), "
                     f"spacing źródła {roi.get('source_spacing_mm')}"
                     + (f", ROI ucięte: {','.join(roi['roi_clipped_axes'])}" if roi.get("roi_clipped_axes") else ""))
        reason = self.reasons.get(self.key, {}).get("reasons")
        if isinstance(reason, str) and reason:
            for part in reason.split(" | "):
                lines += textwrap.wrap("! " + part, 150, subsequent_indent="  ")
        r = self.table.loc[roi["patient_id"]] if roi["patient_id"] in self.table.index else None
        if r is not None:
            flags = [f for f in ("Lewa", "Prawa", "Obustronnie", "Mnogie", "Odlewowa") if r.get(f) == 1]
            size = r.get("Największy złóg mm")
            lines.append(f"OPIS: największy {'-' if pd.isna(size) else f'{size:g} mm'}, "
                         f"flagi Excela: {', '.join(flags) or '-'}, szac. liczba: {r.get('Szacowana liczba złogów (z opisu)')}")
            sentences = r.get("Zdania o złogach (z opisu)")
            if isinstance(sentences, str):
                for s in sentences.splitlines():
                    lines += textwrap.wrap("• " + s, 150, subsequent_indent="  ")
        if len(lines) > 13:
            lines = lines[:12] + ["  ... (pełny opis: python tools\\view_barlicki.py " +
                                  str(patient_number(roi["patient_id"])) + ")"]
        return "\n".join(lines)

    # ---------- controls ----------
    def set_window(self, label: str) -> None:
        self.window = WINDOWS[label]
        self.refresh()

    def toggle(self, label: str) -> None:
        if label.startswith("kandydaci"):
            self.show_candidates = not self.show_candidates
        else:
            self.show_kidney = not self.show_kidney
        self.refresh()

    def set_threshold(self, text: str) -> None:
        try:
            self.threshold = float(text.replace(",", "."))
        except ValueError:
            return
        self.compute_candidates()
        self.text.set_text(self.info_text())
        self.refresh()

    def jump_candidate(self) -> None:
        if not self.components:
            return
        self.candidate_cycle = (self.candidate_cycle + 1) % len(self.components)
        self.cursor = list(self.components[self.candidate_cycle]["centroid"])
        self.refresh()

    def move(self, axis: int, delta: int) -> None:
        self.cursor[axis] = int(np.clip(self.cursor[axis] + delta, 0, self.image.shape[axis] - 1))
        self.refresh()

    def on_scroll(self, event) -> None:
        axis = {self.ax_axial: 2, self.ax_mip: 2, self.ax_coronal: 1, self.ax_sagittal: 0}.get(event.inaxes)
        if axis is not None:
            self.move(axis, 1 if event.button == "up" else -1)

    def on_click(self, event) -> None:
        if event.inaxes not in self.views or event.xdata is None or event.button != 1:
            return
        nx = self.image.shape[0]
        x, y = int(round(event.xdata)), int(round(event.ydata))
        if event.inaxes is self.ax_axial:
            self.cursor[0], self.cursor[1] = nx - 1 - x, y
        elif event.inaxes in (self.ax_coronal, self.ax_mip):
            self.cursor[0], self.cursor[2] = nx - 1 - x, y
        else:
            self.cursor[1], self.cursor[2] = x, y
        self.cursor = [int(np.clip(c, 0, s - 1)) for c, s in zip(self.cursor, self.image.shape)]
        self.refresh()

    def on_key(self, event) -> None:
        if any(box.capturekeystrokes for box in (self.goto_box, self.threshold_box)):
            return
        moves = {"up": 1, "down": -1, "pageup": 10, "pagedown": -10}
        if event.key in moves:
            self.move(2, moves[event.key])
        elif event.key == "n":
            self.go(self.index + 1)
        elif event.key == "p":
            self.go(self.index - 1)
        elif event.key == "j":
            self.jump_candidate()
        elif event.key == "c":
            self.checks.set_active(0)
        elif event.key == "k":
            self.checks.set_active(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roi", nargs="?", help="np. 105, 105L, Kamica_nerkowa_105_R")
    parser.add_argument("--root", type=Path, default=paths.ROI,
                        help="folder z manifest.json ROI (domyślnie 04_wycinanie_roi_nerek)")
    parser.add_argument("--review", action="store_true",
                        help="tylko ROI z review_candidates.csv (tools/barlicki_roi_review.py), wg priorytetu")
    args = parser.parse_args()
    root = args.root
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rois = sorted(manifest["rois"], key=lambda e: (patient_number(e["patient_id"]), e["side"]))
    reasons = {}
    review_path = root / "review_candidates.csv"
    if review_path.is_file():
        df = pd.read_csv(review_path, sep=";", encoding="utf-8-sig")
        reasons = {r["roi"]: {"priority": r["priority"], "reasons": r["reasons"]} for _, r in df.iterrows()}
    elif args.review:
        parser.error(f"Brak {review_path} – uruchom najpierw python tools\\barlicki_roi_review.py")
    if args.review:
        listed = {k: v for k, v in reasons.items() if isinstance(v["reasons"], str) and v["reasons"]}
        rois = [e for e in rois if f"{e['patient_id']}_{e['side']}" in listed]
        rois.sort(key=lambda e: (listed[f"{e['patient_id']}_{e['side']}"]["priority"],
                                 patient_number(e["patient_id"]), e["side"]))
    if not rois:
        parser.error("Brak ROI do pokazania")
    table = review.load_table()
    viewer = RoiViewer(root, rois, 0, reasons, table)
    if args.roi:
        viewer.goto(args.roi)
    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
