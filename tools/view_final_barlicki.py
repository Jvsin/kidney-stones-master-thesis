"""Read-only viewer of the final Barlicki set (``06_zbior_koncowy``): CT + kidney + stone mask from the .npy files.

    python tools/view_final_barlicki.py                         # main, all splits
    python tools/view_final_barlicki.py 105L                    # jump to Kamica_nerkowa_105 L
    python tools/view_final_barlicki.py --scheme test_extra
    python tools/view_final_barlicki.py --split test --only stone
    python tools/view_final_barlicki.py --only weak             # only kidneys marked weak

Shows exactly what the models get: axial / coronal / sagittal views of the ROI
(0.75 x 0.75 x 1.25 mm; arrays are X, Y, Z, displayed with patient right on
screen left), kidney contour (green, label 2) and stone mask (red, label 1).
The side panel says which set / split the ROI is in, whether the mask has a
stone, what the RIS report says about this kidney and the validation decision
(read from ``05_maski_kamieni``). Nothing is ever written.

Keys: left / right - previous / next ROI, shift+left / shift+right - previous /
next patient, mouse wheel / up / down - axial slice, PageUp / PageDown - 10
slices, j - next stone, s - stone mask on/off, k - kidney contour on/off,
w - next CT window. Click on any view moves the cursor.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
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
SCHEME_TEXT = {
    "main": "schemat MAIN – podział 70 / 15 / 15 (stratyfikacja: wielkość kamienia × tomograf)",
    "scanner_lightspeed": "schemat SCANNER – trening na Revolution CT + Optima, test na LightSpeed VCT",
    "test_extra": "TEST_EXTRA – serie 5 mm, nigdy w treningu (osobna ewaluacja)",
}
SPLIT_TEXT = {"train": "TRENINGOWY", "val": "WALIDACYJNY", "test": "TESTOWY"}
SIDE_TEXT = {"L": "lewa", "R": "prawa"}
WINDOWS = {"miękkie 400/40": (-160, 240), "kamienie 1500/400": (-350, 1150), "kość 2000/500": (-500, 1500)}
SPACING = (0.75, 0.75, 1.25)  # X, Y, Z mm
OWN_KEYS = {"left", "right", "shift+left", "shift+right", "up", "down", "pageup", "pagedown",
            "j", "s", "k", "w", "n", "p", "home", "end"}
WRAP = 52


def free_keys() -> None:
    """Remove matplotlib's default shortcuts that collide with the viewer (left/right = back/forward, s = save ...)."""
    for name, keys in plt.rcParams.items():
        if name.startswith("keymap.") and isinstance(keys, list):
            plt.rcParams[name] = [k for k in keys if k not in OWN_KEYS]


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


def load_json(path: Path, key: str) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get(key, {})
    except (OSError, ValueError):
        return {}


def report_lines(suggestion: str) -> list[str]:
    """Report sentences about this kidney from the 05 notes (``**Opis ...`` header and its bullets)."""
    out, take = [], False
    for line in suggestion.splitlines():
        clean = line.replace("**", "").strip()
        if clean.startswith("Opis"):
            out.append(clean)
            take = True
        elif take and clean.startswith("•"):
            out.append(clean)
        elif take:
            take = False
    return out


class FinalViewer:
    def __init__(self, root: Path, manifest: dict, rois: list[dict], start: int,
                 decisions: dict | None = None, notes: dict | None = None):
        self.root, self.manifest, self.rois = root, manifest, rois
        self.decisions, self.notes = decisions or {}, notes or {}
        self.window = list(WINDOWS)[1]
        self.show_stone = self.show_kidney = True
        free_keys()
        self.fig = plt.figure(figsize=(16, 9))
        self.fig.canvas.manager.set_window_title(f"Barlicki – zbiór końcowy ({root.name}) – tylko podgląd")
        self.ax_head = self.fig.add_axes([0.01, 0.91, 0.68, 0.08])
        self.ax_axial = self.fig.add_axes([0.01, 0.06, 0.40, 0.84])
        self.ax_coronal = self.fig.add_axes([0.42, 0.49, 0.27, 0.41])
        self.ax_sagittal = self.fig.add_axes([0.42, 0.04, 0.27, 0.41])
        self.ax_text = self.fig.add_axes([0.70, 0.09, 0.29, 0.90])
        for ax in (self.ax_head, self.ax_text):
            ax.axis("off")
        self.box = TextBox(self.fig.add_axes([0.80, 0.025, 0.10, 0.04]), "Idź do (np. 105L) ", initial="")
        self.box.on_submit(self.goto)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.message = ""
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
        self.comp_index = 0 if self.components else -1
        self.cursor = list(self.components[0]["centre"]) if self.components else [s // 2 for s in self.mask.shape]
        self.message = ""
        self.refresh()

    def go_patient(self, step: int) -> None:
        patients = list(dict.fromkeys(r["patient_id"] for r in self.rois))
        target = patients[(patients.index(self.rois[self.index]["patient_id"]) + step) % len(patients)]
        self.go(next(i for i, r in enumerate(self.rois) if r["patient_id"] == target))

    def goto(self, text: str) -> None:
        m = re.fullmatch(r"\s*(?:Kamica_nerkowa_)?(\d+)\s*_?([LRlr]?)\s*", text or "")
        if not m:
            return
        n, side = int(m.group(1)), m.group(2).upper()
        for i, r in enumerate(self.rois):
            if patient_number(r["patient_id"]) == n and (not side or r["side"] == side):
                self.go(i)
                return
        self.message = f"Brak ROI {text.strip()} w tym wyborze (inny split/schemat albo nerka wykluczona)."
        self.refresh()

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
        on_slice = int((mask[:, :, z] == 1).sum())
        self.show(self.ax_axial, np.asarray(img[:, :, z]).T, mask[:, :, z].T, 1.0,
                  f"osiowy – przekrój Z {z} / {img.shape[2] - 1}"
                  + (f"   (kamień na tym przekroju: {on_slice} wox)" if on_slice else ""), (x, y))
        self.ax_axial.invert_xaxis()
        self.show(self.ax_coronal, np.asarray(img[:, y, :]).T, mask[:, y, :].T, SPACING[2] / SPACING[0],
                  f"czołowy – Y {y}", (x, z))
        self.ax_coronal.invert_xaxis()
        self.show(self.ax_sagittal, np.asarray(img[x, :, :]).T, mask[x, :, :].T, SPACING[2] / SPACING[1],
                  f"strzałkowy – X {x}", (y, z))
        self.draw_header()
        self.draw_panel()
        self.fig.canvas.draw_idle()

    def draw_header(self) -> None:
        r = self.rois[self.index]
        ax = self.ax_head
        ax.clear()
        ax.axis("off")
        split = r["split"] if self.root.name != "test_extra" else "test"
        ax.text(0, 0.95, f"BARLICKI – zbiór końcowy   ·   {SCHEME_TEXT.get(self.root.name, self.root.name)}",
                fontsize=10, va="top", transform=ax.transAxes)
        ax.text(0, 0.35, f"{r['patient_id'].replace('_', ' ')}  –  nerka {SIDE_TEXT[r['side']]} ({r['side']})",
                fontsize=15, fontweight="bold", va="center", transform=ax.transAxes)
        ax.text(0.62, 0.35, f"zbiór {SPLIT_TEXT.get(split, split.upper())}", fontsize=13, fontweight="bold",
                va="center", transform=ax.transAxes,
                bbox={"boxstyle": "round,pad=0.3", "fc": {"train": "#1565c0", "val": "#6a1b9a",
                                                          "test": "#e65100"}.get(split, "#455a64"), "ec": "none"},
                color="white")
        ax.text(1.0, 0.35, f"{self.index + 1} / {len(self.rois)}", fontsize=10, ha="right", va="center",
                transform=ax.transAxes)

    def status(self, r: dict) -> tuple[str, str, str]:
        """(headline, explanation, colour) – what the image should show."""
        n = len(self.components)
        if r["has_stone"] and r.get("weak"):
            return (f"KAMIEŃ – SŁABY ({n})",
                    "Złóg potwierdzony opisem, ale ledwo widoczny (mało wokseli, niski szczyt HU). "
                    "W ewaluacji raportować wyniki z tymi nerkami i bez nich.", "#f9a825")
        if r["has_stone"]:
            return (f"KAMIEŃ – {n} {'złóg' if n == 1 else 'złogi' if n < 5 else 'złogów'} (czerwone)",
                    "Maska zawiera kamień: model powinien go wykryć. Klawisz j przeskakuje między złogami.", "#c62828")
        if r.get("decision") == "TRENING (negatyw)" and r.get("decision_reason"):
            return ("BEZ KAMIENIA – trudny negatyw",
                    "Pusta maska kamienia po walidacji: jasne punkty w obrazie to nie złogi (np. naczynia, torbiele). "
                    "Model NIE powinien tu nic zaznaczyć.", "#2e7d32")
        return ("BEZ KAMIENIA",
                "Pusta maska kamienia – nerka bez złogu (negatyw). Model NIE powinien tu nic zaznaczyć.", "#2e7d32")

    def draw_panel(self) -> None:
        r = self.rois[self.index]
        key = f"unassigned/{r['patient_id']}_{r['side']}"
        decision = self.decisions.get(key, {})
        r = {**r, "decision_reason": decision.get("uzasadnienie", "")}
        headline, explain, colour = self.status(r)
        ax = self.ax_text
        ax.clear()
        ax.axis("off")
        ax.text(0, 1.0, headline, fontsize=13, fontweight="bold", color="white", va="top", transform=ax.transAxes,
                bbox={"boxstyle": "round,pad=0.4", "fc": colour, "ec": "none"})
        body = textwrap.wrap(explain, WRAP) + [""]
        hu = int(np.asarray(self.img)[tuple(self.cursor)])
        body += [
            f"Tomograf: {r.get('scanner', '?')}, warstwa {r.get('slice_spacing_mm', '?'):g} mm, filtr {r.get('kernel', '?')}",
            f"Maska: {r['stone_voxels_in_roi']} wokseli kamienia, największy {r.get('largest_stone_mm3', 0):g} mm³"
            if r["has_stone"] else "Maska: tylko nerka (etykieta 2), bez kamienia",
        ]
        if r.get("removed_specks"):
            body.append(f"Przy eksporcie usunięto drobin ≤ 3 wokseli: {r['removed_specks']}")
        if self.components:
            body.append("Złogi (j = następny):")
            for i, c in enumerate(self.components[:8]):
                mark = "▶" if i == self.comp_index else " "
                cx, cy, cz = c["centre"]
                body.append(f" {mark} {i + 1}. Z {cz:3} · {c['voxels']:5} wox · szczyt {c['peak']} HU")
            if len(self.components) > 8:
                body.append(f"   … i {len(self.components) - 8} mniejszych")
        opis = report_lines(self.notes.get(key, {}).get("suggestion", ""))
        if opis:
            body += ["", "Opis radiologa (ta nerka):"]
            for line in opis[:4]:
                body += textwrap.wrap(line, WRAP, subsequent_indent="   ")
        if decision:
            body += ["", f"Walidacja: {decision.get('decyzja', '')}"]
            if decision.get("notatka"):
                body += textwrap.wrap(f"Notatka z przeglądu: „{decision['notatka']}”", WRAP)
            if decision.get("uzasadnienie"):
                why = decision["uzasadnienie"]
                for prefix in ("Propozycja Claude, zaakceptowana 2026-12-14: ", "Twoja decyzja 2026-12-14: ",
                               "Twoja decyzja 2026-12-14. ", "Twoja decyzja; "):
                    why = why.replace(prefix, "")
                body += textwrap.wrap(f"Uzasadnienie: {why}", WRAP)
        if r.get("uncertain_report"):
            body += [""] + textwrap.wrap(f"Niepewny opis pacjenta: {r['uncertain_report']}", WRAP)
        if r.get("stones_outside_kidney_rois"):
            body += [""] + textwrap.wrap(f"Kamień poza ROI (niewidoczny tu): {r['stones_outside_kidney_rois']}", WRAP)
        body += ["", f"Kursor X {self.cursor[0]} Y {self.cursor[1]} Z {self.cursor[2]}: {hu} HU   ·   okno {self.window}"]
        if self.message:
            body += [""] + textwrap.wrap(self.message, WRAP)
        body += ["", "← / →  poprzednia / następna nerka", "Shift + ← / →  poprzedni / następny pacjent",
                 "↑ / ↓, kółko  przekrój · PgUp / PgDn  ±10", "j złóg · s maska · k nerka · w okno · klik = kursor"]
        ax.text(0, 0.93, "\n".join(body), fontsize=8.5, family="monospace", va="top", transform=ax.transAxes)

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
        if key in ("right", "n"):
            self.go(self.index + 1)
        elif key in ("left", "p"):
            self.go(self.index - 1)
        elif key == "shift+right":
            self.go_patient(1)
        elif key == "shift+left":
            self.go_patient(-1)
        elif key == "home":
            self.go(0)
        elif key == "end":
            self.go(len(self.rois) - 1)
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
    viewer = FinalViewer(root, manifest, rois, 0,
                         decisions=load_json(paths.VALIDATION_DECISIONS, "rois"),
                         notes=load_json(paths.STONE_MASKS / "roi_notes.json", "rois"))
    if args.roi:
        viewer.goto(args.roi)
    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
