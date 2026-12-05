"""Simple viewer for the DICOM series of one ICZMP patient.

Examples:
    python tools/view_dicom_single.py              # starts with the first patient
    python tools/view_dicom_single.py Pac5
    python tools/view_dicom_single.py datasets/iczmp/Pac14 --series 4

The patient and series can also be switched in the window. Slice 0 is the
feet end (as in the RAS volumes); the title shows the original InstanceNumber
(DICOM viewer numbering) and marks slices that were copied to ``stones_slices``.
Images are drawn in radiological convention (patient right on screen left).
Mouse wheel / arrow keys change the slice, PageUp/PageDown move by 10.
"""

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pydicom
from matplotlib.widgets import RadioButtons, Slider

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.preprocess_iczmp_orientation import collect_series  # noqa: E402
from tools.view_dicom import WINDOWS, SeriesStack, load_stack  # noqa: E402

DEFAULT_ROOT = ROOT / "datasets" / "iczmp" / "original_dicoms"


def list_patients(root: Path) -> list[Path]:
    patients = [p for p in root.iterdir() if p.is_dir() and p.name.startswith("Pac") and p.name[3:].isdigit()]
    return sorted(patients, key=lambda p: int(p.name[3:]))


def resolve_patient(value: str | None, root: Path) -> Path:
    """Accept a folder path or a bare patient name such as ``Pac5`` or ``5``."""
    patients = list_patients(root) if root.is_dir() else []
    if value is None:
        if not patients:
            raise ValueError(f"No PacN folders in {root}")
        return patients[0]
    path = Path(value)
    if path.is_dir():
        return path
    name = value if value.lower().startswith("pac") else f"Pac{value}"
    for patient in patients:
        if patient.name.lower() == name.lower():
            return patient
    raise ValueError(f"Patient not found: {value} (looked in {root})")


def stone_indices(stack: SeriesStack, stones_dir: Path) -> set[int]:
    """Slice indices of ``stack`` that have a file in ``stones_slices``.

    Files are matched by z position, so files from another series of the same
    study (e.g. the 5 mm reconstruction) mark the nearest slice.
    """
    if not stones_dir.is_dir() or len(stack) == 0:
        return set()
    step = float(np.min(np.diff(stack.z))) if len(stack) > 1 else 1.0
    result = set()
    for path in stones_dir.rglob("*"):
        if not path.is_file():
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ds = pydicom.dcmread(path, stop_before_pixels=True)
        except (pydicom.errors.InvalidDicomError, OSError, EOFError):
            continue
        if "ImagePositionPatient" not in ds:
            continue
        z = float(ds.ImagePositionPatient[2])
        index = int(np.argmin(np.abs(stack.z - z)))
        if abs(stack.z[index] - z) <= step / 2 + 1e-3:
            result.add(index)
    return result


class PatientViewer:
    def __init__(self, patients: list[Path], start: Path, series_number: str | None):
        self.patients = patients
        self.cache: dict[tuple[str, str | None], tuple[SeriesStack, set[int]]] = {}
        self.window = WINDOWS["soft 40/400"]

        self.fig = plt.figure(figsize=(11, 8.5))
        self.fig.canvas.manager.set_window_title("ICZMP DICOM viewer")
        self.ax = self.fig.add_axes([0.03, 0.12, 0.72, 0.82])
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.text(0.01, 0.5, "R", color="yellow", transform=self.ax.transAxes, va="center")
        self.ax.text(0.975, 0.5, "L", color="yellow", transform=self.ax.transAxes, va="center")
        self.artist = None
        self.slider = None
        self.series_buttons = None
        self.series_ax = None

        names = [p.name for p in patients]
        self.fig.text(0.78, 0.955, "patient", fontsize=9)
        patient_ax = self.fig.add_axes([0.78, 0.42, 0.09, 0.53])
        self.patient_buttons = RadioButtons(patient_ax, names, active=names.index(start.name))
        for label in self.patient_buttons.labels:
            label.set_fontsize(8)
        self.patient_buttons.on_clicked(lambda name: self.open(self._patient(name), None))

        self.fig.text(0.885, 0.955, "window", fontsize=9)
        window_ax = self.fig.add_axes([0.885, 0.78, 0.11, 0.17])
        self.window_buttons = RadioButtons(window_ax, list(WINDOWS))
        for label in self.window_buttons.labels:
            label.set_fontsize(8)
        self.window_buttons.on_clicked(self.set_window)

        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.open(start, series_number)

    def _patient(self, name: str) -> Path:
        return next(p for p in self.patients if p.name == name)

    def _load(self, patient: Path, series_number: str | None) -> tuple[SeriesStack, set[int]]:
        key = (str(patient), series_number)
        if key not in self.cache:
            stack = load_stack(patient, series_number)
            self.cache[key] = (stack, stone_indices(stack, patient / "stones_slices"))
        return self.cache[key]

    def open(self, patient: Path, series_number: str | None) -> None:
        self.ax.set_title(f"loading {patient.name}...", fontsize=10)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        self.patient = patient
        self.stack, self.stones = self._load(patient, series_number)
        self._build_series_buttons()
        self._build_slider()
        image = self.stack.pixels(0)
        if self.artist is None:
            self.artist = self.ax.imshow(image, cmap="gray")
        else:
            self.artist.set_data(image)
            self.artist.set_extent((-0.5, image.shape[1] - 0.5, image.shape[0] - 0.5, -0.5))
        self.refresh()

    def _build_series_buttons(self) -> None:
        if self.series_ax is not None:
            self.series_ax.remove()
        series = sorted(collect_series(self.patient), key=lambda s: (s.folder, s.number))
        labels = [f"S#{s.number} {s.description[:24]} ({len(s.slices)})" for s in series]
        numbers = [s.number for s in series]
        active = numbers.index(self.stack.series.number)
        height = min(0.06 * len(labels), 0.3)
        self.series_ax = self.fig.add_axes([0.78, 0.38 - height, 0.21, height])
        self.series_ax.set_title("series", fontsize=9, loc="left")
        self.series_buttons = RadioButtons(self.series_ax, labels, active=active)
        for label in self.series_buttons.labels:
            label.set_fontsize(8)
        self.series_buttons.on_clicked(
            lambda label: self.open(self.patient, numbers[labels.index(label)])
        )

    def _build_slider(self) -> None:
        if self.slider is not None:
            self.slider.ax.remove()
        slider_ax = self.fig.add_axes([0.12, 0.05, 0.6, 0.03])
        self.slider = Slider(slider_ax, "slice (0=feet)", 0, len(self.stack) - 1, valinit=0, valstep=1)
        self.slider.on_changed(lambda _value: self.refresh())

    def refresh(self) -> None:
        index = int(self.slider.val)
        self.artist.set_data(self.stack.pixels(index))
        level, width = self.window
        self.artist.set_clim(level - width / 2, level + width / 2)
        info = self.stack.slices[index]
        series = self.stack.series
        stone = "   [stones_slices]" if index in self.stones else ""
        self.ax.set_title(
            f"{self.patient.name}   S#{series.number} {series.description}\n"
            f"slice {index}/{len(self.stack) - 1}   InstanceNumber {info.instance_number}   "
            f"z {self.stack.z[index]:.2f} mm{stone}",
            fontsize=10,
            color="red" if stone else "black",
        )
        self.fig.canvas.draw_idle()

    def set_window(self, label: str) -> None:
        self.window = WINDOWS[label]
        self.refresh()

    def step(self, delta: int) -> None:
        self.slider.set_val(int(np.clip(self.slider.val + delta, 0, len(self.stack) - 1)))

    def on_scroll(self, event) -> None:
        if event.inaxes is self.ax:
            self.step(1 if event.button == "up" else -1)

    def on_key(self, event) -> None:
        moves = {"up": 1, "down": -1, "pageup": 10, "pagedown": -10}
        if event.key in moves:
            self.step(moves[event.key])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patient", nargs="?", help="Patient folder or name, e.g. Pac5 (default: first patient)")
    parser.add_argument("--series", help="SeriesNumber to open (default: same rule as preprocessing)")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Folder with PacN patients")
    args = parser.parse_args()
    try:
        start = resolve_patient(args.patient, args.root)
        patients = list_patients(start.parent)
        if start not in patients:
            patients = [start]
        viewer = PatientViewer(patients, start, args.series)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    plt.show()
    return 0 if viewer else 1


if __name__ == "__main__":
    raise SystemExit(main())
