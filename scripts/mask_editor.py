"""Edytor masek 3D kamieni nerkowych (napari + qtpy) dla ``preprocessed_roi_sdt``.

Instalacja (w lokalnym ``.venv``)::

    .venv\\Scripts\\python -m pip install "napari[all]" qtpy

Uruchomienie::

    .venv\\Scripts\\python scripts/mask_editor.py --split train --sort suspicious
    .venv\\Scripts\\python scripts/mask_editor.py --split val --patient wd0123_ps --side L
    .venv\\Scripts\\python scripts/mask_editor.py --summary

Warstwy w napari (osie danych ``(Z, Y, X)``, ``scale=(1.25, 0.75, 0.75)`` mm):

* ``CT`` - obraz HU (tylko do odczytu, nigdy nie jest zapisywany),
* ``Kidney (read-only)`` - etykieta 2, niebieska, zablokowana,
* ``Stone (editable)`` - binarna maska kamienia 0/1, czerwona, aktywna (pedzel).

Przy zapisie: ``final = where(stone == 1, 1, where(kidney, 2, 0))`` i powrot do
``(X, Y, Z)``, dlatego wymazanie kamienia odslania oryginalna nerke.

Jesli w ``--root`` jest ``roi_notes.json`` (Barlicki: ``tools/barlicki_roi_review.py``),
panel "Opis i podpowiedzi" pokazuje pelny opis badania, podpowiedz, gdzie szukac
kamieni, i przyciski skoku do podpowiedzi; warstwa ``Podpowiedzi`` zaznacza je
numerami na obrazie (tylko do odczytu, nie trafia do maski).
Jesli jest ``review_problems.json`` (Barlicki: ``tools/barlicki_patient_summary.py``),
ROI z problemem dostaje baner z priorytetem i konkretna czynnoscia, a ``--sort problems``
ustawia je na poczatku kolejki (P1 -> P5).

Skroty klawiszowe
-----------------
Ctrl+S        zapisz maske (jesli zmieniona) -> status ``edited``
Ctrl+Enter    zapisz i nastepny (bez zmian: ``approved`` i nastepny)
Shift+A       OK bez zmian -> ``approved`` i nastepny
Shift+F       oznacz ``flagged`` (+ notatka)
N / P         nastepne / poprzednie ROI
J             skok do najwiekszego przekroju kamienia / kolejnego komponentu 3D
G             skok do nastepnej podpowiedzi z ``roi_notes.json`` (jesli plik jest w --root)
W             cykl presetow okna CT
K / M         pokaz/ukryj nerke / maske kamienia
Ctrl+Z        cofnij (rowniez progowanie i Smart Seed), Ctrl+Shift+Z - ponow
Shift+klik    Smart Seed Grow (gdy wlaczony checkbox "Smart Seed")

Domyslne skroty napari dla Labels nadal dzialaja: 1/E gumka, 2 pedzel,
4 wypelnianie, 6 przesuwanie/zoom, [ ] rozmiar pedzla.
(``P`` i ``M`` sa tu zajete przez nawigacje i mruganie maska.)
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mask_editor_io as mio  # noqa: E402

WINDOW_PRESETS = (
    ("Kamienie", -200, 1000),
    ("Tkanki miekkie", -135, 215),
    ("Kosc / wysoka gestosc", 100, 1500),
)
KIDNEY_RGBA = (0.20, 0.45, 1.00, 1.0)
STONE_RGBA = (1.00, 0.05, 0.05, 1.0)
TRANSPARENT = (0.0, 0.0, 0.0, 0.0)
SMART_SEED_RADIUS_MM = 12.0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=mio.DEFAULT_DATASET_DIR, help="katalog preprocessed_roi_sdt")
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="train")
    parser.add_argument("--status", choices=("all",) + mio.STATUSES, default="all")
    parser.add_argument("--stone", choices=("all", "only_stone", "only_empty"), default="all")
    parser.add_argument("--sort", choices=SORTS, default="suspicious")
    parser.add_argument("--patient", help="otworz od razu ROI tego pacjenta (np. wd0000_ps)")
    parser.add_argument("--side", choices=("L", "R"), help="strona dla --patient")
    parser.add_argument("--threshold", type=float, default=mio.DEFAULT_HU_THRESHOLD, help="prog HU (domyslnie 130)")
    parser.add_argument("--summary", action="store_true", help="wypisz podsumowanie przegladu bez GUI")
    return parser.parse_args(argv)


def console_progress(items):
    try:
        from tqdm import tqdm

        return tqdm(items, desc="Statystyki HU kamieni (cache)", unit="ROI")
    except ImportError:  # pragma: no cover
        return items


# --------------------------------------------------------------------------
# Pomocnicze funkcje obliczeniowe (bez Qt - latwe do testowania)
# --------------------------------------------------------------------------


def stone_components(stone_zyx: np.ndarray) -> list[dict]:
    """Komponenty 3D kamienia (26-spojnosc), malejaco po rozmiarze.

    Dla kazdego: przekroj Z o najwiekszym polu i srodek (y, x) na tym przekroju.
    """
    labels, count = ndimage.label(stone_zyx == 1, structure=np.ones((3, 3, 3), bool))
    if count == 0:
        return []
    result = []
    for index, bbox in enumerate(ndimage.find_objects(labels), start=1):
        component = labels[bbox] == index
        areas = component.sum(axis=(1, 2))
        z_local = int(np.argmax(areas))
        ys, xs = np.nonzero(component[z_local])
        result.append(
            {
                "voxels": int(component.sum()),
                "z": bbox[0].start + z_local,
                "y": bbox[1].start + float(ys.mean()),
                "x": bbox[2].start + float(xs.mean()),
            }
        )
    result.sort(key=lambda c: -c["voxels"])
    return result


def smart_seed_region(
    image_zyx: np.ndarray,
    seed_zyx: tuple[int, int, int],
    threshold: float,
    radius_mm: float = SMART_SEED_RADIUS_MM,
    spacing_zyx=mio.SPACING_ZYX,
    plane_axis: int | None = None,
) -> tuple[tuple[np.ndarray, ...], bool]:
    """Region growing od ``seed`` po wokselach ``HU >= threshold`` w kuli ``radius_mm``.

    ``plane_axis`` != None ogranicza wzrost do przekroju 2D prostopadlego do tej osi.
    Jesli sam seed jest ponizej progu, przesuwa go na najjasniejszy woksel w
    otoczeniu 5x5(x5). Zwraca ``(indeksy_globalne, dotyka_granicy_kuli)``.
    """
    shape = image_zyx.shape
    seed = np.asarray(seed_zyx, int)
    half = np.ceil(radius_mm / np.asarray(spacing_zyx)).astype(int)
    lo = np.maximum(seed - half, 0)
    hi = np.minimum(seed + half + 1, shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    sub = np.asarray(image_zyx[box])
    local_seed = seed - lo

    grids = np.ogrid[tuple(slice(0, s) for s in sub.shape)]
    dist2 = sum(((g - c) * sp) ** 2 for g, c, sp in zip(grids, local_seed, spacing_zyx))
    sphere = dist2 <= radius_mm**2
    candidate = (sub >= threshold) & sphere
    if plane_axis is not None:
        plane = np.zeros_like(candidate)
        index = [slice(None)] * 3
        index[plane_axis] = int(local_seed[plane_axis])
        plane[tuple(index)] = True
        candidate &= plane

    if not candidate[tuple(local_seed)]:
        neighbourhood = []
        for axis in range(3):
            reach = 0 if axis == plane_axis else 2
            neighbourhood.append(slice(max(local_seed[axis] - reach, 0), local_seed[axis] + reach + 1))
        neighbourhood = tuple(neighbourhood)
        local = np.where(candidate[neighbourhood], sub[neighbourhood], np.iinfo(np.int32).min)
        if local.max() == np.iinfo(np.int32).min:
            return tuple(np.empty(0, int) for _ in range(3)), False
        offset = np.unravel_index(int(np.argmax(local)), local.shape)
        local_seed = np.array([s.start + o for s, o in zip(neighbourhood, offset)])

    labels, _ = ndimage.label(candidate, structure=np.ones((3, 3, 3), bool))
    region = labels == labels[tuple(local_seed)]
    rim = sphere & ~ndimage.binary_erosion(sphere)
    touches_rim = bool((region & rim).any())
    indices = tuple(idx + int(offset) for idx, offset in zip(np.nonzero(region), lo))
    return indices, touches_rim


def _fmt_num(value, digits=1, suffix="") -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:.{digits}f}{suffix}"


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------


SORTS = ("suspicious", "smallest", "patient", "problems")


def note_to_html(text: str) -> str:
    """Tekst podpowiedzi (linie, ``**pogrubienie**``) -> prosty HTML dla QLabel."""
    import html
    import re

    lines = []
    for line in str(text or "").splitlines():
        escaped = html.escape(line)
        escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
        lines.append(escaped)
    return "<br>".join(lines)


def _points_border_kwargs_supported(viewer) -> bool:
    """napari >= 0.5 uzywa ``border_*`` zamiast ``edge_*`` w warstwie punktow."""
    import inspect

    return "border_color" in inspect.signature(viewer.add_points).parameters


def run_gui(args: argparse.Namespace) -> int:
    import napari
    from qtpy.QtCore import QEvent, QObject, Qt, QTimer
    from qtpy.QtGui import QKeySequence
    from qtpy.QtWidgets import (
        QAction,
        QCheckBox,
        QComboBox,
        QCompleter,
        QDoubleSpinBox,
        QFormLayout,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QInputDialog,
        QLabel,
        QMessageBox,
        QPushButton,
        QScrollArea,
        QShortcut,
        QSizePolicy,
        QTextBrowser,
        QVBoxLayout,
        QWidget,
    )

    def labels_colormap_kwargs(mapping: dict) -> dict:
        """Kolory etykiet zgodne z napari 0.5+ (DirectLabelColormap) i 0.4.19 (color=)."""
        try:
            from napari.utils.colormaps import DirectLabelColormap

            return {"colormap": DirectLabelColormap(color_dict={None: TRANSPARENT, 0: TRANSPARENT, **mapping})}
        except ImportError:  # napari < 0.5
            return {"color": {0: TRANSPARENT, **mapping}}

    class CloseGuard(QObject):
        def __init__(self, editor):
            super().__init__()
            self.editor = editor

        def eventFilter(self, obj, event):  # noqa: N802 (API Qt)
            if event.type() == QEvent.Type.Close and not self.editor.confirm_leave():
                event.ignore()
                return True
            return False

    class MaskEditor(QWidget):
        def __init__(self, viewer: napari.Viewer, args: argparse.Namespace):
            super().__init__()
            self.viewer = viewer
            self.root = Path(args.root)
            self.manifest = mio.load_manifest(self.root)
            self.rois = self.manifest["rois"]
            self.by_key = {mio.roi_key(r): r for r in self.rois}
            self.state = mio.ReviewState(self.root)
            self.notes = mio.load_roi_notes(self.root)
            self.problems = mio.load_review_problems(self.root)
            self.hint_index = -1
            self.metrics: dict[str, dict] = {}
            self.queue: list[dict] = []
            self.index = -1
            self.loaded: mio.LoadedRoi | None = None
            self.image_xyz = None
            self.preset_index = 0
            self.components: list[dict] | None = None
            self.component_index = -1
            self.voxels_at_load = 0
            self._shortcuts = []

            self._build_layers()
            self._build_panel(args)
            self._stats_timer = QTimer(self)
            self._stats_timer.setSingleShot(True)
            self._stats_timer.setInterval(150)
            self._stats_timer.timeout.connect(self.refresh_stats)
            self.stone_layer.events.paint.connect(self._on_stone_changed)
            self.stone_layer.events.data.connect(self._on_stone_changed)
            self.viewer.cursor.events.position.connect(self._on_cursor)
            self.viewer.mouse_drag_callbacks.append(self._on_mouse_press)
            self._install_shortcuts()

            self.rebuild_queue(keep_current=False)
            start_key = None
            if args.patient:
                matches = [
                    r for r in self.rois
                    if r["patient_id"] == args.patient and (args.side is None or r["side"] == args.side)
                ]
                if not matches:
                    raise SystemExit(f"Nie znaleziono ROI: {args.patient} {args.side or ''}")
                start_key = mio.roi_key(matches[0])
            if start_key:
                self.load_key(start_key)
            elif self.queue:
                self.load_index(0)
            else:
                self.message("Kolejka jest pusta dla wybranych filtrow.")

        # ------------------------------------------------------------ layers
        def _build_layers(self):
            empty3 = np.zeros((2, 2, 2), np.int16)
            self.ct_layer = self.viewer.add_image(
                empty3, name="CT", scale=mio.SPACING_ZYX, colormap="gray",
                contrast_limits=list(WINDOW_PRESETS[0][1:]),
            )
            self.kidney_layer = self.viewer.add_labels(
                np.zeros((2, 2, 2), np.uint8), name="Kidney (read-only)", scale=mio.SPACING_ZYX,
                opacity=0.18, **labels_colormap_kwargs({mio.LABEL_KIDNEY: KIDNEY_RGBA}),
            )
            self.kidney_layer.editable = False
            self.stone_layer = self.viewer.add_labels(
                np.zeros((2, 2, 2), np.uint8), name="Stone (editable)", scale=mio.SPACING_ZYX,
                opacity=0.60, **labels_colormap_kwargs({mio.LABEL_STONE: STONE_RGBA}),
            )
            self.stone_layer.brush_size = 3
            self.hint_layer = None
            if self.notes:
                self.hint_layer = self.viewer.add_points(
                    np.zeros((0, 3)), name="Podpowiedzi", scale=mio.SPACING_ZYX, size=14,
                    face_color="transparent", border_color="yellow", border_width=0.12,
                    out_of_slice_display=True, text={"string": "{label}", "color": "yellow", "size": 11,
                                                    "anchor": "upper_left"},
                    properties={"label": np.array([], dtype=str)},
                ) if _points_border_kwargs_supported(self.viewer) else self.viewer.add_points(
                    np.zeros((0, 3)), name="Podpowiedzi", scale=mio.SPACING_ZYX, size=14,
                    face_color="transparent", edge_color="yellow", edge_width=0.12,
                    out_of_slice_display=True, text={"string": "{label}", "color": "yellow", "size": 11,
                                                    "anchor": "upper_left"},
                    properties={"label": np.array([], dtype=str)},
                )
                self.hint_layer.editable = False
            self._activate_stone_layer()

        def _activate_stone_layer(self):
            self.viewer.layers.selection.active = self.stone_layer
            self.stone_layer.selected_label = 1
            self.stone_layer.mode = "pan_zoom" if self.cb_seed_checked() else "paint"

        def cb_seed_checked(self) -> bool:
            return bool(getattr(self, "cb_seed", None) and self.cb_seed.isChecked())

        # ------------------------------------------------------------- panel
        def _build_panel(self, args):
            outer = QVBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            # Tekst ma sie zawijac do szerokosci panelu zamiast przewijac w poziomie.
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            outer.addWidget(scroll)
            body = QWidget()
            scroll.setWidget(body)
            layout = QVBoxLayout(body)

            self.warning = QLabel("UWAGA: Edytujesz zbiór VAL/TEST — zachowaj ostrożność metodologiczną!")
            self.warning.setWordWrap(True)
            self.warning.setStyleSheet(
                "QLabel {background:#b00020; color:white; font-weight:bold; padding:6px; border-radius:4px;}"
            )
            self.warning.hide()
            layout.addWidget(self.warning)

            # Kolejka
            box = QGroupBox("Kolejka")
            form = QFormLayout(box)
            self.cmb_split = self._combo(("train", "val", "test", "all"), args.split)
            self.cmb_status = self._combo(("all",) + mio.STATUSES, args.status)
            self.cmb_stone = self._combo(("all", "only_stone", "only_empty"), args.stone)
            self.cmb_sort = self._combo(SORTS, args.sort)
            for label, combo in (("Split", self.cmb_split), ("Status", self.cmb_status),
                                 ("Kamień", self.cmb_stone), ("Sortowanie", self.cmb_sort)):
                form.addRow(label, combo)
                combo.currentTextChanged.connect(lambda *_: self.rebuild_queue(keep_current=True))
            self.cmb_search = QComboBox()
            self.cmb_search.setEditable(True)
            self.cmb_search.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            for roi in sorted(self.rois, key=lambda r: (r["patient_id"], r["side"])):
                problem = self.problems.get(mio.roi_key(roi))
                tag = "" if problem is None else f"  ⚠ P{problem.get('priority') or '?'}"
                self.cmb_search.addItem(f"{roi['patient_id']} {roi['side']}  ({roi['split']}){tag}", mio.roi_key(roi))
            completer = self.cmb_search.completer()
            completer.setFilterMode(Qt.MatchFlag.MatchContains)
            completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
            self.cmb_search.setCurrentIndex(-1)
            self.cmb_search.lineEdit().setPlaceholderText("Szukaj patient_id + strona…")
            self.cmb_search.activated.connect(self._on_search)
            form.addRow("Szukaj", self.cmb_search)
            self.lbl_progress = QLabel()
            self.lbl_progress.setStyleSheet("font-weight:bold;")
            form.addRow(self.lbl_progress)
            layout.addWidget(box)

            # Info + statystyki
            box = QGroupBox("Bieżące ROI")
            v = QVBoxLayout(box)
            self.lbl_info = QLabel()
            self.lbl_info.setWordWrap(True)
            self.lbl_info.setTextFormat(Qt.TextFormat.RichText)
            v.addWidget(self.lbl_info)
            self.lbl_problem = QLabel()
            self.lbl_problem.setWordWrap(True)
            self.lbl_problem.setTextFormat(Qt.TextFormat.RichText)
            self.lbl_problem.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.lbl_problem.setVisible(False)
            v.addWidget(self.lbl_problem)
            self.lbl_stats = QLabel()
            self.lbl_stats.setTextFormat(Qt.TextFormat.RichText)
            v.addWidget(self.lbl_stats)
            self.lbl_cursor = QLabel("HU pod kursorem: -")
            v.addWidget(self.lbl_cursor)
            layout.addWidget(box)

            # Opis badania i podpowiedzi (roi_notes.json)
            self.notes_box = QGroupBox("Opis i podpowiedzi (G = następna podpowiedź)")
            v = QVBoxLayout(self.notes_box)
            self.lbl_suggestion = QLabel()
            self.lbl_suggestion.setWordWrap(True)
            self.lbl_suggestion.setTextFormat(Qt.TextFormat.RichText)
            self.lbl_suggestion.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            v.addWidget(self.lbl_suggestion)
            self.hint_buttons = QWidget()
            self.hint_grid = QGridLayout(self.hint_buttons)
            self.hint_grid.setContentsMargins(0, 0, 0, 0)
            v.addWidget(self.hint_buttons)
            self.txt_report = QTextBrowser()
            self.txt_report.setMinimumHeight(220)
            v.addWidget(QLabel("<b>Pełny opis badania</b>"))
            v.addWidget(self.txt_report)
            layout.addWidget(self.notes_box)
            self.notes_box.setVisible(bool(self.notes))

            # Akcje
            box = QGroupBox("Akcje")
            grid = QGridLayout(box)
            buttons = [
                ("Zapisz (Ctrl+S)", self.action_save, 0, 0),
                ("Zapisz i następny (Ctrl+Enter)", self.action_save_next, 0, 1),
                ("OK bez zmian i następny (Shift+A)", self.action_approve_next, 1, 0),
                ("Oznacz do sprawdzenia / Flag (Shift+F)", self.action_flag, 1, 1),
                ("◀ Poprzedni (P)", self.action_prev, 2, 0),
                ("Następny (N) ▶", self.action_next, 2, 1),
                ("Cofnij (Ctrl+Z)", self.action_undo, 3, 0),
                ("Ponów (Ctrl+Shift+Z)", self.action_redo, 3, 1),
            ]
            for text, slot, row, col in buttons:
                grid.addWidget(self._button(text, slot), row, col)
            btn_revert = self._button("Cofnij do oryginału SDT (Revert)", self.action_revert)
            btn_revert.setStyleSheet("QPushButton {color:#ff8a80;}")
            grid.addWidget(btn_revert, 4, 0, 1, 2)
            layout.addWidget(box)

            # Widok
            box = QGroupBox("Widok")
            grid = QGridLayout(box)
            for i, (name, lo, hi) in enumerate(WINDOW_PRESETS):
                grid.addWidget(self._button(f"{name}\n[{lo}, {hi}]", lambda *_, i=i: self.set_preset(i)), 0, i)
            grid.addWidget(self._button("Cykl okna (W)", self.action_cycle_window), 1, 0)
            grid.addWidget(self._button("Nerka (K)", self.action_toggle_kidney), 1, 1)
            grid.addWidget(self._button("Maska (M)", self.action_toggle_stone), 1, 2)
            grid.addWidget(self._button("Skocz do kamienia / następny komponent (J)", self.action_jump), 2, 0, 1, 3)
            layout.addWidget(box)

            # Narzedzia HU
            box = QGroupBox("Narzędzia HU")
            form = QFormLayout(box)
            self.spin_thr = QDoubleSpinBox()
            self.spin_thr.setRange(-1000, 3000)
            self.spin_thr.setDecimals(0)
            self.spin_thr.setSingleStep(10)
            self.spin_thr.setSuffix(" HU")
            self.spin_thr.setValue(args.threshold)
            self.spin_thr.valueChanged.connect(lambda *_: self.refresh_stats())
            form.addRow("Próg HU", self.spin_thr)
            form.addRow(self._button("Oczyść bieżącą warstwę z HU < próg", self.action_clean_slice))
            form.addRow(self._button("Oczyść cały wolumen 3D z HU < próg", self.action_clean_volume))
            self.cb_seed = QCheckBox("Smart Seed (Shift + lewy klik)")
            self.cb_seed.toggled.connect(self._on_seed_toggled)
            form.addRow(self.cb_seed)
            row = QHBoxLayout()
            self.cb_seed_3d = QCheckBox("3D")
            self.cb_seed_3d.setChecked(True)
            self.spin_radius = QDoubleSpinBox()
            self.spin_radius.setRange(1, 50)
            self.spin_radius.setValue(SMART_SEED_RADIUS_MM)
            self.spin_radius.setSuffix(" mm")
            row.addWidget(self.cb_seed_3d)
            row.addWidget(QLabel("promień"))
            row.addWidget(self.spin_radius)
            form.addRow(row)
            layout.addWidget(box)

            self.lbl_message = QLabel()
            self.lbl_message.setWordWrap(True)
            self.lbl_message.setStyleSheet("color:#9ccc65;")
            layout.addWidget(self.lbl_message)

            help_label = QLabel(
                "<small>Pędzel: 2 · gumka: 1/E · wypełnij: 4 · pan/zoom: 6 · rozmiar pędzla: [ ]<br>"
                "Widok czołowy/strzałkowy: przycisk „roll dims” w lewym dolnym rogu napari.</small>"
            )
            help_label.setWordWrap(True)
            layout.addWidget(help_label)
            layout.addStretch(1)
            self.setMinimumWidth(440 if self.notes else 360)
            self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        def _combo(self, items, current):
            combo = QComboBox()
            combo.addItems(list(items))
            combo.setCurrentText(current)
            return combo

        def _button(self, text, slot):
            button = QPushButton(text)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # klawisze zostaja w canvasie
            button.clicked.connect(lambda *_: slot())
            return button

        # --------------------------------------------------------- shortcuts
        def _install_shortcuts(self):
            bindings = {
                "Ctrl+S": self.action_save,
                "Ctrl+Return": self.action_save_next,
                "Ctrl+Enter": self.action_save_next,
                "Shift+A": self.action_approve_next,
                "Shift+F": self.action_flag,
                "N": self.action_next,
                "P": self.action_prev,
                "J": self.action_jump,
                "G": self.action_next_hint,
                "W": self.action_cycle_window,
                "K": self.action_toggle_kidney,
                "M": self.action_toggle_stone,
                "Ctrl+Z": self.action_undo,
                "Ctrl+Shift+Z": self.action_redo,
            }
            window = self.viewer.window._qt_window
            ours = {QKeySequence(k).toString() for k in bindings}
            # Usuwamy kolidujace skroty menu napari (np. Ctrl+S = "Save selected layers"),
            # inaczej Qt uzna skrot za niejednoznaczny i nie wywola zadnego.
            for action in window.findChildren(QAction):
                kept = [s for s in action.shortcuts() if s.toString() not in ours]
                if len(kept) != len(action.shortcuts()):
                    action.setShortcuts(kept)
            for key, slot in bindings.items():
                shortcut = QShortcut(QKeySequence(key), window)
                shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
                shortcut.activated.connect(slot)
                self._shortcuts.append(shortcut)
            self._close_guard = CloseGuard(self)
            window.installEventFilter(self._close_guard)

        # ------------------------------------------------------------- queue
        def current_filters(self):
            return (self.cmb_split.currentText(), self.cmb_status.currentText(),
                    self.cmb_stone.currentText(), self.cmb_sort.currentText())

        def ensure_metrics(self, rois):
            missing = [r for r in rois if mio.roi_key(r) not in self.metrics]
            if not missing:
                return
            self.message(f"Liczenie statystyk HU dla {len(missing)} ROI (jednorazowo, cache)…")
            for roi, metrics in mio.iter_metrics(self.root, missing, self.state, progress=console_progress):
                self.metrics[mio.roi_key(roi)] = metrics

        def rebuild_queue(self, keep_current=True):
            split, status, stone, sort = self.current_filters()
            rois = mio.filter_rois(self.rois, self.state, split, status, stone)
            if sort == "suspicious":
                self.ensure_metrics([r for r in rois if int(r.get("stone_voxels_in_roi", 0)) > 0])
            self.queue = mio.sort_rois(rois, sort, self.metrics, self.problems)
            current = mio.roi_key(self.loaded.roi) if (keep_current and self.loaded) else None
            keys = [mio.roi_key(r) for r in self.queue]
            self.index = keys.index(current) if current in keys else -1
            self.refresh_progress()

        def _matches_status(self, roi) -> bool:
            wanted = self.cmb_status.currentText()
            return wanted == "all" or self.state.status(mio.roi_key(roi)) == wanted

        def refresh_progress(self):
            split, _, stone, _ = self.current_filters()
            scope = [mio.roi_key(r) for r in mio.filter_rois(self.rois, self.state, split, "all", stone)]
            counts = self.state.counts(scope)
            reviewed = len(scope) - counts["pending"]
            position = f"{self.index + 1} / {len(self.queue)}" if self.index >= 0 else f"poza kolejką / {len(self.queue)}"
            self.lbl_progress.setText(
                f"Przejrzane: {reviewed} / {len(scope)} | Zapisane zmiany: {counts['edited']}<br>"
                f"<span style='font-weight:normal'>approved {counts['approved']} · flagged {counts['flagged']}"
                f" · pending {counts['pending']} · kolejka: {position}</span>"
            )

        # ----------------------------------------------------------- loading
        def load_index(self, index: int):
            self.index = index
            self._load(self.queue[index])

        def load_key(self, key: str):
            keys = [mio.roi_key(r) for r in self.queue]
            if key in keys:
                self.load_index(keys.index(key))
            else:
                self.index = -1
                self._load(self.by_key[key])

        def _load(self, roi: dict):
            try:
                loaded = mio.load_roi_for_editing(self.root, roi)
            except Exception as exc:  # noqa: BLE001 - pokazujemy uzytkownikowi
                QMessageBox.critical(self, "Błąd wczytywania", f"{mio.roi_key(roi)}:\n{exc}")
                return
            self.loaded = loaded
            self.image_xyz = loaded.image_zyx.transpose(2, 1, 0)  # widok, bez kopii
            self.voxels_at_load = int(loaded.stone_loaded_zyx.sum())
            self.components = None
            self.component_index = -1

            ct = loaded.image_zyx
            self.ct_layer.data = ct
            self.ct_layer.contrast_limits_range = (
                float(min(ct.min(), -1024)), float(max(ct.max(), WINDOW_PRESETS[-1][2] + 500))
            )
            self.set_preset(self.preset_index)
            self.kidney_layer.data = loaded.kidney_zyx.astype(np.uint8) * mio.LABEL_KIDNEY
            self.kidney_layer.editable = False
            self.stone_layer.data = loaded.stone_zyx
            if hasattr(self.stone_layer, "_reset_history"):
                self.stone_layer._reset_history()
            self._activate_stone_layer()
            self.viewer.reset_view()
            components = stone_components(loaded.stone_zyx)
            self.components = components
            z = components[0]["z"] if components else ct.shape[0] // 2
            self.viewer.dims.set_current_step(0, z)

            self.warning.setVisible(roi["split"] in ("val", "test"))
            self.viewer.title = f"Mask editor — {roi['split']} / {roi['patient_id']} {roi['side']}"
            self.refresh_info()
            self.refresh_problem()
            self.refresh_notes()
            self.refresh_stats()
            self.refresh_progress()
            self.message(f"Wczytano {mio.roi_key(roi)} ({len(components)} komponent(ów) kamienia).")

        def refresh_info(self):
            if not self.loaded:
                return
            roi = self.loaded.roi
            key = mio.roi_key(roi)
            status = self.state.status(key)
            colors = {"pending": "#bdbdbd", "edited": "#ffb74d", "approved": "#81c784", "flagged": "#e57373"}
            note = self.state.note(key)
            backup = "tak" if mio.backup_path(self.root, roi).exists() else "nie"
            metrics = self.metrics.get(key, {})
            self.lbl_info.setText(
                f"<b>{roi['patient_id']} {roi['side']}</b> · split <b>{roi['split']}</b> · "
                f"status <b style='color:{colors[status]}'>{status}</b><br>"
                f"kształt XYZ {tuple(roi['roi_shape'])} · backup SDT: {backup}"
                + (f" · %HU&gt;130 (kolejka): {_fmt_num(metrics.get('pct_hu_gt_130'))}" if metrics else "")
                + (f"<br><i>Notatka: {note}</i>" if note else "")
            )

        def refresh_problem(self):
            entry = self.problems.get(mio.roi_key(self.loaded.roi)) if self.loaded else None
            if not entry:
                ok = bool(self.problems) and self.loaded is not None
                self.lbl_problem.setText("<span style='color:#81c784'>✔ brak problemów z listy przeglądu</span>")
                self.lbl_problem.setStyleSheet("")
                self.lbl_problem.setVisible(ok)
                return
            import html

            priority = entry.get("priority")
            color = {1: "#c62828", 2: "#ef6c00", 3: "#f9a825"}.get(priority, "#546e7a")
            title = (f"⚠ PROBLEM P{priority} – do przejrzenia" if priority else "ℹ UWAGA – znane ustalenia")
            parts = [f"<b>{title}</b>"]
            parts += [f"✔ {html.escape(text)}" for text in entry.get("known", [])]
            parts += [f"• {html.escape(text)}" for text in entry.get("items", [])]
            self.lbl_problem.setText("<br>".join(parts))
            self.lbl_problem.setStyleSheet(f"background:{color}; color:white; padding:6px; border-radius:4px;")
            self.lbl_problem.setVisible(True)

        # ------------------------------------------------------------- notes
        def current_note(self) -> dict:
            if not self.loaded:
                return {}
            return self.notes.get(mio.roi_key(self.loaded.roi), {})

        def refresh_notes(self):
            if not self.notes:
                return
            note = self.current_note()
            hints = note.get("hints", [])
            self.hint_index = -1
            self.lbl_suggestion.setText(note_to_html(note.get("suggestion", "")) or "<i>Brak notatki dla tego ROI.</i>")
            self.txt_report.setPlainText(note.get("report", ""))
            while self.hint_grid.count():
                item = self.hint_grid.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
            for i, hint in enumerate(hints):
                button = self._button(f"{hint['label']}: Z {hint['z']}  ({hint.get('text', '')})",
                                      lambda *_, i=i: self.goto_hint(i))
                button.setStyleSheet("QPushButton {text-align:left;}")
                self.hint_grid.addWidget(button, i, 0)
            if self.hint_layer is not None:
                coords = np.array([[h["z"], h["y"], h["x"]] for h in hints], dtype=float).reshape(-1, 3)
                self.hint_layer.data = coords
                self.hint_layer.properties = {"label": np.array([h["label"] for h in hints], dtype=str)}
                self.hint_layer.refresh_text() if hasattr(self.hint_layer, "refresh_text") else None
                self._activate_stone_layer()

        def goto_hint(self, index: int):
            hints = self.current_note().get("hints", [])
            if not hints:
                self.message("Brak podpowiedzi dla tego ROI.")
                return
            self.hint_index = index % len(hints)
            hint = hints[self.hint_index]
            self.viewer.dims.set_current_step(0, int(hint["z"]))
            self.viewer.camera.center = tuple(float(c) * s for c, s in
                                              zip((hint["z"], hint["y"], hint["x"]), mio.SPACING_ZYX))[1:]
            self.message(f"Podpowiedź {hint['label']}: z={hint['z']}, y={hint['y']}, x={hint['x']} · "
                         f"{hint.get('text', '')}")

        def action_next_hint(self):
            self.goto_hint(self.hint_index + 1)

        # ------------------------------------------------------------- stats
        def _on_stone_changed(self, *_):
            self.components = None
            self._stats_timer.start()

        def refresh_stats(self):
            if not self.loaded:
                return
            thr = self.spin_thr.value()
            stats = mio.stone_stats(self.loaded.image_zyx, self.stone_layer.data, thr)
            dirty = self.is_dirty()
            delta = stats["voxels"] - self.voxels_at_load
            self.lbl_stats.setText(
                "<table cellspacing=2>"
                f"<tr><td>Woksele (SDT oryg.)</td><td align=right>{self.loaded.original_sdt_voxels}</td></tr>"
                f"<tr><td>Woksele (przy wczytaniu)</td><td align=right>{self.voxels_at_load}</td></tr>"
                f"<tr><td><b>Woksele (teraz)</b></td><td align=right><b>{stats['voxels']}</b>"
                f" ({delta:+d})</td></tr>"
                f"<tr><td>Objętość</td><td align=right>{stats['volume_mm3']:.1f} mm³</td></tr>"
                f"<tr><td>mean / max HU</td><td align=right>{_fmt_num(stats['mean_hu'])} / "
                f"{_fmt_num(stats['max_hu'], 0)}</td></tr>"
                f"<tr><td>% wokseli &gt; {thr:g} HU</td><td align=right>{_fmt_num(stats['pct_hu_gt_thr'], 1, ' %')}"
                "</td></tr></table>"
                + ("<b style='color:#ffb74d'>● niezapisane zmiany</b>" if dirty else "<span style='color:#9e9e9e'>"
                   "○ brak niezapisanych zmian</span>")
            )

        def _on_cursor(self, *_):
            if not self.loaded:
                return
            data_pos = np.round(self.ct_layer.world_to_data(self.viewer.cursor.position)).astype(int)
            shape = self.loaded.image_zyx.shape
            if len(data_pos) == 3 and all(0 <= p < s for p, s in zip(data_pos, shape)):
                z, y, x = data_pos
                hu = int(self.loaded.image_zyx[z, y, x])
                label = int(self.stone_layer.data[z, y, x])
                self.lbl_cursor.setText(f"HU pod kursorem: <b>{hu}</b> · (z={z}, y={y}, x={x}) · kamień={label}")
            else:
                self.lbl_cursor.setText("HU pod kursorem: -")

        def is_dirty(self) -> bool:
            return bool(self.loaded) and not np.array_equal(self.stone_layer.data, self.loaded.stone_loaded_zyx)

        def message(self, text: str):
            self.lbl_message.setText(text)
            try:
                self.viewer.status = text
            except Exception:  # noqa: BLE001
                pass
            print(text)

        # ----------------------------------------------------------- actions
        def save_current(self, note: str = "") -> bool:
            """Zapisuje maske, jesli zmieniona. Zwraca False przy bledzie."""
            if not self.loaded:
                return False
            if not self.is_dirty():
                self.message("Brak zmian w masce — nic nie zapisano.")
                return True
            roi = self.loaded.roi
            try:
                final_xyz = mio.editor_stone_to_file_mask(
                    np.asarray(self.stone_layer.data, np.uint8), self.loaded.kidney_zyx, self.loaded.image_shape_xyz
                )
                before, after = mio.save_edited_mask(
                    self.root, roi, final_xyz, self.image_xyz, self.state, note=note, threshold=self.spin_thr.value()
                )
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, "Zapis przerwany", f"Maska NIE została zapisana:\n{exc}")
                return False
            self.loaded.stone_loaded_zyx = np.array(self.stone_layer.data, np.uint8, copy=True)
            self.voxels_at_load = after["voxels"]
            self.metrics[mio.roi_key(roi)] = self.state.data["metrics_cache"][mio.roi_key(roi)]
            self.message(f"Zapisano {mio.roi_key(roi)}: {before['voxels']} → {after['voxels']} wokseli kamienia.")
            self.refresh_info()
            self.refresh_stats()
            self.refresh_progress()
            return True

        def confirm_leave(self) -> bool:
            """Pyta o niezapisane zmiany. True = mozna opuscic biezace ROI."""
            if not self.is_dirty():
                return True
            answer = QMessageBox.question(
                self, "Niezapisane zmiany",
                f"Maska {mio.roi_key(self.loaded.roi)} została zmieniona. Zapisać zmiany?",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if answer == QMessageBox.StandardButton.Save:
                return self.save_current()
            return answer == QMessageBox.StandardButton.Discard

        def _step(self, direction: int):
            if not self.queue:
                self.message("Kolejka jest pusta.")
                return
            start = self.index if self.index >= 0 else (-1 if direction > 0 else len(self.queue))
            j = start + direction
            while 0 <= j < len(self.queue) and not self._matches_status(self.queue[j]):
                j += direction
            if not 0 <= j < len(self.queue):
                self.message("Koniec kolejki." if direction > 0 else "Początek kolejki.")
                return
            self.load_index(j)

        def action_next(self):
            if self.confirm_leave():
                self._step(+1)

        def action_prev(self):
            if self.confirm_leave():
                self._step(-1)

        def action_save(self):
            self.save_current()

        def action_save_next(self):
            if not self.loaded:
                return
            if self.is_dirty():
                if not self.save_current():
                    return
            elif self.state.status(mio.roi_key(self.loaded.roi)) == "pending":
                self._record("approved")
            self._step(+1)

        def _record(self, status: str, note: str = ""):
            mio.record_review(self.root, self.loaded.roi, status, self.state, self.image_xyz, note,
                              threshold=self.spin_thr.value())
            self.refresh_info()
            self.refresh_progress()

        def action_approve_next(self):
            if not self.loaded:
                return
            if self.is_dirty():
                answer = QMessageBox.question(
                    self, "Odrzucić zmiany?",
                    "Maska ma niezapisane zmiany. Odrzucić je i zatwierdzić plik bez zmian (approved)?",
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
                self.stone_layer.data = self.loaded.stone_loaded_zyx.copy()
            self._record("approved")
            self.message(f"{mio.roi_key(self.loaded.roi)}: approved (plik bez zmian).")
            self._step(+1)

        def action_flag(self):
            if not self.loaded:
                return
            key = mio.roi_key(self.loaded.roi)
            note, ok = QInputDialog.getText(self, "Flag", f"Notatka dla {key} (opcjonalna):",
                                            text=self.state.note(key))
            if not ok:
                return
            self._record("flagged", note.strip())
            extra = " Maska ma niezapisane zmiany (Ctrl+S, aby je zapisać)." if self.is_dirty() else ""
            self.message(f"{key}: flagged.{extra}")

        def action_revert(self):
            if not self.loaded:
                return
            roi = self.loaded.roi
            if not mio.backup_path(self.root, roi).exists():
                QMessageBox.information(self, "Revert", "Brak backupu SDT — maska nie była jeszcze edytowana.")
                return
            answer = QMessageBox.question(
                self, "Revert", f"Przywrócić oryginalną maskę SDT dla {mio.roi_key(roi)}?\n"
                "Bieżąca maska w pliku zostanie zastąpiona backupem.",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            try:
                before, after = mio.revert_to_original(self.root, roi, self.image_xyz, self.state,
                                                       threshold=self.spin_thr.value())
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, "Revert nieudany", str(exc))
                return
            self.metrics[mio.roi_key(roi)] = self.state.data["metrics_cache"][mio.roi_key(roi)]
            self._load(roi)
            self.message(f"Przywrócono oryginał SDT: {before['voxels']} → {after['voxels']} wokseli.")

        def action_undo(self):
            self.stone_layer.undo()

        def action_redo(self):
            self.stone_layer.redo()

        # ------------------------------------------------------------- view
        def set_preset(self, index: int):
            self.preset_index = index % len(WINDOW_PRESETS)
            name, lo, hi = WINDOW_PRESETS[self.preset_index]
            self.ct_layer.contrast_limits = [lo, hi]
            self.message(f"Okno CT: {name} [{lo}, {hi}] HU")

        def action_cycle_window(self):
            self.set_preset(self.preset_index + 1)

        def action_toggle_kidney(self):
            self.kidney_layer.visible = not self.kidney_layer.visible

        def action_toggle_stone(self):
            self.stone_layer.visible = not self.stone_layer.visible
            self._activate_stone_layer()

        def action_jump(self):
            if not self.loaded:
                return
            if self.components is None:
                self.components = stone_components(np.asarray(self.stone_layer.data))
                self.component_index = -1
            if not self.components:
                self.message("Brak kamienia w masce.")
                return
            self.component_index = (self.component_index + 1) % len(self.components)
            comp = self.components[self.component_index]
            point = (comp["z"], comp["y"], comp["x"])
            for axis in self.viewer.dims.not_displayed:
                self.viewer.dims.set_current_step(axis, int(round(point[axis])))
            self.viewer.camera.center = tuple(p * s for p, s in zip(point, mio.SPACING_ZYX))
            self.message(
                f"Komponent {self.component_index + 1}/{len(self.components)}: {comp['voxels']} wokseli, "
                f"największy przekrój z={comp['z']}"
            )

        # -------------------------------------------------------- HU tools
        def _current_plane(self) -> tuple[int, int]:
            if self.viewer.dims.ndisplay == 2 and self.viewer.dims.not_displayed:
                axis = self.viewer.dims.not_displayed[0]
            else:
                axis = 0
            return axis, int(self.viewer.dims.current_step[axis])

        def _apply(self, indices, value: int, description: str):
            if indices[0].size == 0:
                self.message(f"{description}: brak wokseli do zmiany.")
                return
            self.stone_layer.data_setitem(indices, value)  # zapisywane w historii undo napari
            self._activate_stone_layer()
            self.message(f"{description}: zmieniono {indices[0].size} wokseli (Ctrl+Z cofa).")

        def action_clean_slice(self):
            if not self.loaded:
                return
            thr = self.spin_thr.value()
            axis, idx = self._current_plane()
            sl = [slice(None)] * 3
            sl[axis] = idx
            sl = tuple(sl)
            remove = (np.asarray(self.stone_layer.data[sl]) == 1) & (self.loaded.image_zyx[sl] < thr)
            local = list(np.nonzero(remove))
            local.insert(axis, np.full(local[0].shape, idx, dtype=local[0].dtype))
            self._apply(tuple(local), 0, f"Czyszczenie przekroju (oś {axis}={idx}, HU<{thr:g})")

        def action_clean_volume(self):
            if not self.loaded:
                return
            thr = self.spin_thr.value()
            remove = (np.asarray(self.stone_layer.data) == 1) & (self.loaded.image_zyx < thr)
            self._apply(np.nonzero(remove), 0, f"Czyszczenie 3D (HU<{thr:g})")

        def _on_seed_toggled(self, checked: bool):
            self._activate_stone_layer()
            self.message("Smart Seed włączony: Shift + lewy klik na jasnym złogu (pędzel wyłączony)."
                         if checked else "Smart Seed wyłączony — pędzel aktywny.")

        def _on_mouse_press(self, viewer, event):
            if not (self.loaded and self.cb_seed.isChecked()):
                return
            if event.type != "mouse_press" or getattr(event, "button", 1) != 1 or "Shift" not in event.modifiers:
                return
            if viewer.dims.ndisplay != 2:
                self.message("Smart Seed działa w widoku 2D.")
                return
            seed = np.round(self.stone_layer.world_to_data(event.position)).astype(int)
            shape = self.loaded.image_zyx.shape
            if not all(0 <= s < n for s, n in zip(seed, shape)):
                return
            plane_axis = None if self.cb_seed_3d.isChecked() else self._current_plane()[0]
            thr = self.spin_thr.value()
            indices, truncated = smart_seed_region(
                self.loaded.image_zyx, tuple(seed), thr, self.spin_radius.value(), plane_axis=plane_axis
            )
            if indices[0].size == 0:
                self.message(f"Smart Seed: brak wokseli HU ≥ {thr:g} przy klikniętym punkcie.")
                return
            new = np.asarray(self.stone_layer.data[indices]) != 1
            indices = tuple(i[new] for i in indices)
            suffix = " (region ucięty na granicy promienia)" if truncated else ""
            self._apply(indices, 1, f"Smart Seed {'3D' if plane_axis is None else '2D'}{suffix}")

        # --------------------------------------------------------- search
        def _on_search(self, index: int):
            key = self.cmb_search.itemData(index)
            if key and (not self.loaded or key != mio.roi_key(self.loaded.roi)) and self.confirm_leave():
                self.load_key(key)

    viewer = napari.Viewer(title="Mask editor — kamienie nerkowe")
    editor = MaskEditor(viewer, args)
    viewer.window.add_dock_widget(editor, area="right", name="Mask editor")
    napari.run()
    return 0


def _safe_console() -> None:
    """Konsola Windows (cp1250) nie zna np. strzalek - nie pozwol, by print() wywalil GUI."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv=None) -> int:
    _safe_console()
    args = parse_args(argv)
    if args.summary:
        print(mio.summarize(args.root, args.threshold))
        return 0
    return run_gui(args)


if __name__ == "__main__":
    raise SystemExit(main())
