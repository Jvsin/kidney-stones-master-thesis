"""Viewer for manual validation of the Barlicki patients (selected native series).

Reads ``datasets/barlicki/01_wybor_serii_natywnej/Kamica_nerkowa_N/dicom`` and the
table ``pacjenci.xlsx`` in the same folder (also accepted one level up), both
made by ``preprocessing/build_barlicki_selection.py``.

Examples:
    python tools/view_barlicki.py              # first patient
    python tools/view_barlicki.py 105          # Kamica_nerkowa_105
    python tools/view_barlicki.py --only-unvalidated

Window:
    left    axial slice (radiological convention: patient right on screen left),
            slice 0 = feet, as in the RAS volumes of the other datasets
    middle  coronal MIP of the whole volume (stones and bones are bright);
            the line marks the current slice, a click jumps to that height
    right   stone data from the Excel export, estimated stone count, report
            sentences about stones; "pełny opis" opens the whole report

Keys: wheel / up / down – slice, PageUp / PageDown – 10 slices, n / p – next /
previous patient, h – toggle HU highlight, 1 / 2 / 3 – mark OK / problem / ?.
Marks and notes are saved at once to ``walidacja.csv`` next to ``pacjenci.xlsx``.
"""

import argparse
import csv
import html
import os
import re
import sys
import textwrap
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider, TextBox

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "datasets" / "barlicki" / "01_wybor_serii_natywnej"  # preprocessing/barlicki_paths.py
WINDOWS = {
    "soft 40/400": (40.0, 400.0),
    "stone 400/1200": (400.0, 1200.0),
    "bone 500/2000": (500.0, 2000.0),
}
STATUSES = {"1": "OK", "2": "problem", "3": "?"}
STATUS_COLORS = {"OK": "green", "problem": "red", "?": "darkorange", "": "black"}
VALIDATION_FIELDS = ["Pacjent", "Status", "Notatka", "Zmieniono"]


def patient_number(name: str) -> int:
    return int(name.rsplit("_", 1)[-1])


def _read_slice(path: Path):
    """Decode one file; returns (z, InstanceNumber, HU int16, (row mm, col mm), thickness) or None."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = pydicom.dcmread(path, force=True)
    if "PixelData" not in ds:
        return None
    z = float(ds.ImagePositionPatient[2]) if "ImagePositionPatient" in ds else float(ds.InstanceNumber)
    slope, intercept = float(ds.get("RescaleSlope", 1)), float(ds.get("RescaleIntercept", 0))
    pixels = ds.pixel_array
    if slope == 1:
        hu = (pixels.astype(np.int32) + int(intercept)).clip(-32768, 32767).astype(np.int16)
    else:
        hu = (pixels.astype(np.float32) * slope + intercept).astype(np.int16)
    ps = ds.get("PixelSpacing", [1, 1])
    return (z, int(ds.get("InstanceNumber", 0) or 0), hu, (float(ps[0]), float(ps[1])),
            float(ds.get("SliceThickness", 1) or 1))


_POOL: ProcessPoolExecutor | None = None


def _pool() -> ProcessPoolExecutor:
    """One worker pool for the whole session: JPEG Lossless decoding holds the GIL."""
    global _POOL
    if _POOL is None:
        _POOL = ProcessPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2) - 1)))
    return _POOL


class Volume:
    """Selected series as an int16 HU volume, axis 0 = slices from feet to head."""

    def __init__(self, folder: Path):
        paths = [p for p in folder.iterdir() if p.is_file()]
        slices = [s for s in _pool().map(_read_slice, paths, chunksize=16) if s is not None]
        if not slices:
            raise ValueError(f"No DICOM images in {folder}")
        slices.sort(key=lambda s: s[0])
        self.z = np.array([s[0] for s in slices])
        self.instance = [s[1] for s in slices]
        self.data = np.stack([s[2] for s in slices])
        self.row_mm, self.col_mm = slices[0][3]
        self.dz = float(np.median(np.diff(self.z))) if len(self.z) > 1 else slices[0][4]
        # Coronal MIP over the anterior-posterior axis (image rows); soft tissue
        # is clipped so that stones and bones stand out.
        self.mip = np.clip(self.data, -200, 1500).max(axis=1)

    def __len__(self) -> int:
        return len(self.z)


class BarlickiViewer:
    def __init__(self, root: Path, table: pd.DataFrame, start: int, only_unvalidated: bool,
                 validation_path: Path):
        self.root = root
        self.table = table.set_index("Pacjent")
        self.validation_path = validation_path
        self.validation = self._read_validation()
        names = list(self.table.index)
        if only_unvalidated:
            names = [n for n in names if not self.validation.get(n, {}).get("Status")] or names
        start_name = table.iloc[start]["Pacjent"] if start < len(table) else None
        self.names = names
        self.index = names.index(start_name) if start_name in names else 0
        self.window = WINDOWS["soft 40/400"]
        self.highlight = False
        self.threshold = 300.0
        self.volume: Volume | None = None
        self.report_fig = None

        self.fig = plt.figure(figsize=(16, 9))
        self.fig.canvas.manager.set_window_title("Barlicki – walidacja pacjentów")
        self.ax = self.fig.add_axes([0.01, 0.09, 0.47, 0.84])
        self.ax_mip = self.fig.add_axes([0.49, 0.09, 0.16, 0.84])
        self.ax_text = self.fig.add_axes([0.665, 0.33, 0.33, 0.64])
        for ax in (self.ax, self.ax_mip, self.ax_text):
            ax.set_xticks([])
            ax.set_yticks([])
        self.ax_text.axis("off")
        self.image_artist = None
        self.overlay_artist = None
        self.mip_artist = None
        self.mip_line = None
        self.text_artist = self.ax_text.text(0, 1, "", va="top", ha="left", fontsize=8.2, family="monospace",
                                             transform=self.ax_text.transAxes)

        self.slider_ax = self.fig.add_axes([0.08, 0.035, 0.38, 0.025])
        self.slider = None

        self.fig.text(0.665, 0.295, "okno HU", fontsize=9)
        self.window_buttons = RadioButtons(self.fig.add_axes([0.665, 0.18, 0.1, 0.11]), list(WINDOWS))
        self.window_buttons.on_clicked(self.set_window)
        self.check = CheckButtons(self.fig.add_axes([0.665, 0.125, 0.1, 0.045]), ["podświetl HU >"], [False])
        self.check.on_clicked(lambda _label: self.toggle_highlight())
        self.threshold_box = TextBox(self.fig.add_axes([0.775, 0.13, 0.04, 0.035]), "", initial="300")
        self.threshold_box.on_submit(self.set_threshold)

        self.btn_prev = Button(self.fig.add_axes([0.665, 0.06, 0.05, 0.045]), "< poprz.")
        self.btn_next = Button(self.fig.add_axes([0.72, 0.06, 0.05, 0.045]), "nast. >")
        self.btn_prev.on_clicked(lambda _e: self.go(self.index - 1))
        self.btn_next.on_clicked(lambda _e: self.go(self.index + 1))
        self.goto_box = TextBox(self.fig.add_axes([0.80, 0.06, 0.04, 0.045]), "nr ", initial="")
        self.goto_box.on_submit(self.goto)
        self.btn_report = Button(self.fig.add_axes([0.85, 0.06, 0.07, 0.045]), "pełny opis")
        self.btn_report.on_clicked(lambda _e: self.show_report())

        self.fig.text(0.83, 0.295, "ocena (1/2/3)", fontsize=9)
        self.btn_ok = Button(self.fig.add_axes([0.83, 0.24, 0.05, 0.045]), "OK", color="#c6efce")
        self.btn_bad = Button(self.fig.add_axes([0.885, 0.24, 0.05, 0.045]), "problem", color="#ffc7ce")
        self.btn_unk = Button(self.fig.add_axes([0.94, 0.24, 0.05, 0.045]), "?", color="#ffeb9c")
        self.btn_ok.on_clicked(lambda _e: self.mark("OK"))
        self.btn_bad.on_clicked(lambda _e: self.mark("problem"))
        self.btn_unk.on_clicked(lambda _e: self.mark("?"))
        self.note_box = TextBox(self.fig.add_axes([0.865, 0.18, 0.125, 0.045]), "notatka ", initial="")
        self.note_box.on_submit(self.save_note)

        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.go(self.index)

    # ---------- data ----------
    def _read_validation(self) -> dict[str, dict]:
        if not self.validation_path.exists():
            return {}
        with self.validation_path.open(encoding="utf-8-sig", newline="") as f:
            return {r["Pacjent"]: r for r in csv.DictReader(f, delimiter=";")}

    def _write_validation(self) -> None:
        rows = sorted(self.validation.values(), key=lambda r: patient_number(r["Pacjent"]))
        with self.validation_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, VALIDATION_FIELDS, delimiter=";")
            writer.writeheader()
            writer.writerows(rows)

    @property
    def name(self) -> str:
        return self.names[self.index]

    @property
    def row(self) -> pd.Series:
        return self.table.loc[self.name]

    # ---------- navigation ----------
    def go(self, index: int) -> None:
        self.index = int(np.clip(index, 0, len(self.names) - 1))
        self.ax.set_title(f"wczytywanie {self.name}...", fontsize=10)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        self.volume = Volume(self.root / self.name / "dicom")
        self._build_slider()
        self._draw_mip()
        note = self.validation.get(self.name, {}).get("Notatka", "")
        self.note_box.eventson = False
        self.note_box.set_val(note)
        self.note_box.eventson = True
        self.text_artist.set_text(self.info_text())
        if self.report_fig is not None and plt.fignum_exists(self.report_fig.number):
            self.show_report()
        self.refresh()

    def goto(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        target = text if text.startswith("Kamica") else f"Kamica_nerkowa_{text}"
        if target in self.names:
            self.go(self.names.index(target))
        else:
            print(f"Brak pacjenta {target} na liście (pominięty albo odfiltrowany).")

    def _build_slider(self) -> None:
        self.slider_ax.clear()
        self.slider = Slider(self.slider_ax, "slice (0=stopy)", 0, len(self.volume) - 1,
                             valinit=len(self.volume) // 2, valstep=1)
        self.slider.on_changed(lambda _v: self.refresh())

    def step(self, delta: int) -> None:
        self.slider.set_val(int(np.clip(self.slider.val + delta, 0, len(self.volume) - 1)))

    # ---------- drawing ----------
    def _draw_mip(self) -> None:
        v = self.volume
        self.ax_mip.clear()
        self.ax_mip.set_xticks([])
        self.ax_mip.set_yticks([])
        self.mip_artist = self.ax_mip.imshow(v.mip, cmap="gray", origin="lower", vmin=100, vmax=1200,
                                             aspect=v.dz / v.col_mm)
        self.mip_line = self.ax_mip.axhline(0, color="yellow", lw=0.8)
        self.ax_mip.set_title("MIP koronalny\n(klik = skok)", fontsize=8)
        self.ax_mip.text(0.02, 0.5, "R", color="yellow", transform=self.ax_mip.transAxes, fontsize=8)
        self.ax_mip.text(0.93, 0.5, "L", color="yellow", transform=self.ax_mip.transAxes, fontsize=8)

    def refresh(self) -> None:
        v = self.volume
        i = int(self.slider.val)
        img = v.data[i]
        level, width = self.window
        if self.image_artist is None:
            self.image_artist = self.ax.imshow(img, cmap="gray", aspect=v.row_mm / v.col_mm)
            self.ax.text(0.01, 0.5, "R", color="yellow", transform=self.ax.transAxes, va="center")
            self.ax.text(0.975, 0.5, "L", color="yellow", transform=self.ax.transAxes, va="center")
        else:
            self.image_artist.set_data(img)
            self.image_artist.set_extent((-0.5, img.shape[1] - 0.5, img.shape[0] - 0.5, -0.5))
            self.ax.set_aspect(v.row_mm / v.col_mm)
        self.image_artist.set_clim(level - width / 2, level + width / 2)
        if self.overlay_artist is not None:
            self.overlay_artist.remove()
            self.overlay_artist = None
        if self.highlight:
            mask = np.ma.masked_where(img < self.threshold, np.ones_like(img, dtype=float))
            self.overlay_artist = self.ax.imshow(mask, cmap="autumn", alpha=0.45, vmin=0, vmax=1,
                                                 aspect=v.row_mm / v.col_mm, interpolation="nearest")
        self.mip_line.set_ydata([i, i])
        status = self.validation.get(self.name, {}).get("Status", "")
        r = self.row
        self.ax.set_title(
            f"{self.name}  ({self.index + 1}/{len(self.names)})   ocena: {status or '—'}\n"
            f"{r.get('Opis serii') if isinstance(r.get('Opis serii'), str) else '(bez nazwy)'}  "
            f"{r['Grubość warstwy mm']:g} mm  {r['Kernel']}   slice {i}/{len(v) - 1}  "
            f"InstanceNumber {v.instance[i]}  z {v.z[i]:.1f} mm",
            fontsize=10, color=STATUS_COLORS.get(status, "black"))
        self.fig.canvas.draw_idle()

    def info_text(self) -> str:
        r = self.row

        def val(key, fmt="{}"):
            x = r.get(key)
            return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else fmt.format(x)

        def flags(keys):
            on = [k for k in keys if r.get(k) == 1]
            return ", ".join(on) if on else "—"

        lines = [
            f"{self.name}   Lp. {val('Lp. (Excel)')}   lista: {val('Lista')}",
            f"{val('Data badania')}   {val('Płeć')}, {val('Wiek', '{:.0f}')} l.   kontrast w badaniu: "
            f"{val('Kontrast w badaniu (RIS)')}",
            f"{val('Producent')} {val('Model aparatu')}, {val('kVp')} kVp",
            f"piksel {val('PixelSpacing mm')} mm, odstęp warstw {val('Odstęp między warstwami mm')} mm",
        ]
        if isinstance(r.get("Uwagi do wyboru serii"), str):
            lines += textwrap.wrap("UWAGA: " + r["Uwagi do wyboru serii"], 70)
        lines += [
            "",
            "ZŁOGI (Excel)",
            f"  największy / najmniejszy: {val('Największy złóg mm')} / {val('Najmniejszy złóg mm')} mm",
            f"  przedział: {val('Przedział wielkości')}",
            f"  flagi: {flags(['Mnogie', 'Odlewowa', 'Lewa', 'Prawa', 'Obustronnie'])}",
            f"  gdzie: {flags(['Kielich', 'Miedniczka', 'Złóg w moczowodzie', 'Złóg w pęcherzu'])}",
            f"  zastój/wodonercze: {'tak' if r.get('Zastój / wodonercze') == 1 else 'nie'}",
            "",
            f"LICZBA ZŁOGÓW (szac. z opisu): {val('Szacowana liczba złogów (z opisu)')}",
            f"WYMIARY z opisu (mm): {val('Wymiary złogów z opisu (mm)')}",
            "",
            "ZDANIA O ZŁOGACH",
        ]
        sentences = r.get("Zdania o złogach (z opisu)")
        if isinstance(sentences, str):
            for s in sentences.splitlines():
                lines += textwrap.wrap("• " + s, 70, subsequent_indent="  ")
        else:
            lines.append("  (brak – zobacz pełny opis)")
        if len(lines) > 46:
            lines = lines[:45] + ["  ... (więcej w 'pełny opis')"]
        return "\n".join(lines)

    def show_report(self) -> None:
        text = self.row.get("Opis")
        text = html.unescape(text) if isinstance(text, str) else "(brak opisu)"
        wrapped = "\n".join(textwrap.fill(p, 110) if p.strip() else "" for p in text.splitlines())
        if self.report_fig is None or not plt.fignum_exists(self.report_fig.number):
            self.report_fig = plt.figure(figsize=(10, 9))
        self.report_fig.clf()
        self.report_fig.canvas.manager.set_window_title(f"Opis – {self.name}")
        ax = self.report_fig.add_axes([0.02, 0.02, 0.96, 0.96])
        ax.axis("off")
        ax.text(0, 1, wrapped, va="top", ha="left", fontsize=8.5, family="monospace", transform=ax.transAxes)
        ax.set_title(self.name, fontsize=10)
        self.report_fig.canvas.draw_idle()
        self.report_fig.show()

    # ---------- controls ----------
    def set_window(self, label: str) -> None:
        self.window = WINDOWS[label]
        self.refresh()

    def toggle_highlight(self) -> None:
        self.highlight = not self.highlight
        self.refresh()

    def set_threshold(self, text: str) -> None:
        try:
            self.threshold = float(text.replace(",", "."))
        except ValueError:
            return
        if self.highlight:
            self.refresh()

    def mark(self, status: str) -> None:
        entry = self.validation.setdefault(self.name, {"Pacjent": self.name, "Status": "", "Notatka": ""})
        entry["Status"] = status
        entry["Notatka"] = self.note_box.text
        entry["Zmieniono"] = datetime.now().isoformat(timespec="seconds")
        self._write_validation()
        print(f"{self.name}: {status} {entry['Notatka']}")
        self.refresh()

    def save_note(self, text: str) -> None:
        entry = self.validation.setdefault(self.name, {"Pacjent": self.name, "Status": "", "Notatka": ""})
        if entry.get("Notatka", "") == text:
            return
        entry["Notatka"] = text
        entry["Zmieniono"] = datetime.now().isoformat(timespec="seconds")
        self._write_validation()

    def on_scroll(self, event) -> None:
        if event.inaxes in (self.ax, self.ax_mip):
            self.step(1 if event.button == "up" else -1)

    def on_click(self, event) -> None:
        if event.inaxes is self.ax_mip and event.ydata is not None:
            self.slider.set_val(int(np.clip(round(event.ydata), 0, len(self.volume) - 1)))

    def on_key(self, event) -> None:
        if self.note_box.capturekeystrokes or self.goto_box.capturekeystrokes or \
                self.threshold_box.capturekeystrokes:
            return
        moves = {"up": 1, "down": -1, "pageup": 10, "pagedown": -10}
        if event.key in moves:
            self.step(moves[event.key])
        elif event.key == "n":
            self.go(self.index + 1)
        elif event.key == "p":
            self.go(self.index - 1)
        elif event.key == "h":
            self.check.set_active(0)
        elif event.key in STATUSES:
            self.mark(STATUSES[event.key])


def find_table(root: Path) -> Path:
    for path in (root / "pacjenci.xlsx", root.parent / "pacjenci.xlsx"):
        if path.exists():
            return path
    raise SystemExit(f"Nie znaleziono pacjenci.xlsx w {root} ani w {root.parent}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patient", nargs="?", help="numer pacjenta, np. 105, albo Kamica_nerkowa_105")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="folder 01_wybor_serii_natywnej")
    parser.add_argument("--only-unvalidated", action="store_true", help="tylko pacjenci bez oceny w walidacja.csv")
    args = parser.parse_args()
    table_path = find_table(args.root)
    table = pd.read_excel(table_path, sheet_name="Pacjenci")
    table = table.sort_values("Pacjent", key=lambda s: s.map(patient_number)).reset_index(drop=True)
    start = 0
    if args.patient:
        m = re.search(r"\d+", args.patient)
        name = f"Kamica_nerkowa_{m.group(0)}" if m else args.patient
        if name not in set(table["Pacjent"]):
            parser.error(f"Brak pacjenta {name} w {table_path}")
        start = int(table.index[table["Pacjent"] == name][0])
    viewer = BarlickiViewer(args.root, table, start, args.only_unvalidated, table_path.parent / "walidacja.csv")
    plt.show()
    return 0 if viewer else 1


if __name__ == "__main__":
    raise SystemExit(main())
