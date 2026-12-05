"""Side-by-side viewer for ICZMP DICOM series, to check whether two patients match.

Examples:
    python tools/view_dicom.py datasets/iczmp/Pac1 datasets/iczmp/Pac3
    python tools/view_dicom.py datasets/iczmp/Pac14 --series-a 4
    python tools/view_dicom.py datasets/iczmp/Pac9 datasets/iczmp/Pac14 --list

Slices are ordered foot to head (index 0 = feet), like the RAS volumes; the
panel title shows the original InstanceNumber (DICOM viewer numbering, head
to feet); slice 0 here equals RAS z = 0. Images are drawn in radiological convention (patient right on the
left of the screen), as the DICOM pixel matrix is stored.
"""

import argparse
import hashlib
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pydicom
from matplotlib.widgets import RadioButtons, Slider

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.preprocess_iczmp_orientation import (  # noqa: E402
    Series,
    collect_series,
    select_series,
)

WINDOWS = {
    "soft 40/400": (40.0, 400.0),
    "stone 400/1200": (400.0, 1200.0),
    "bone 500/2000": (500.0, 2000.0),
    "lung -600/1500": (-600.0, 1500.0),
}
HEADER_TAGS = (
    "PatientID",
    "PatientName",
    "PatientSex",
    "PatientAge",
    "PatientBirthDate",
    "StudyDate",
    "StudyTime",
    "AcquisitionTime",
    "InstitutionName",
    "Manufacturer",
    "ManufacturerModelName",
    "StationName",
    "SeriesNumber",
    "SeriesDescription",
    "ConvolutionKernel",
    "KVP",
    "XRayTubeCurrent",
    "SliceThickness",
    "PixelSpacing",
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "FrameOfReferenceUID",
)


class SeriesStack:
    """One DICOM series with slices ordered by position along the normal."""

    def __init__(self, patient_dir: Path, series: Series):
        self.patient = patient_dir.name
        self.series = series
        self.slices = series.sorted_slices()
        self.z = np.array([float(s.position[2]) for s in self.slices])

    def __len__(self) -> int:
        return len(self.slices)

    def label(self) -> str:
        return f"{self.patient} / {self.series.folder} / S#{self.series.number} {self.series.description}"

    def pixels(self, index: int) -> np.ndarray:
        return _read_hu(str(self.slices[index].path))

    def header(self, index: int = 0) -> pydicom.Dataset:
        return _read_header(str(self.slices[index].path))


@lru_cache(maxsize=256)
def _read_hu(path: str) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = pydicom.dcmread(path)
    slope = float(ds.get("RescaleSlope", 1.0))
    intercept = float(ds.get("RescaleIntercept", 0.0))
    return ds.pixel_array.astype(np.float32) * slope + intercept


@lru_cache(maxsize=8)
def _read_header(path: str) -> pydicom.Dataset:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydicom.dcmread(path, stop_before_pixels=True)


def load_stack(patient_dir: Path, series_number: str | None) -> SeriesStack:
    candidates = collect_series(patient_dir)
    if not candidates:
        raise ValueError(f"No axial CT series in {patient_dir}")
    if series_number is None:
        return SeriesStack(patient_dir, select_series(candidates))
    matches = [s for s in candidates if s.number == str(series_number)]
    if not matches:
        available = ", ".join(sorted(s.number for s in candidates))
        raise ValueError(f"{patient_dir.name}: no series {series_number}; available: {available}")
    return SeriesStack(patient_dir, matches[0])


def describe_series(patient_dir: Path) -> list[str]:
    lines = []
    for s in collect_series(patient_dir):
        z = s.offsets()
        lines.append(
            f"  S#{s.number:>4} {s.folder:<8} '{s.description}' slices={len(s.slices)} "
            f"step={s.step():.2f} mm missing={s.missing_slices()} z=[{z[0]:.1f}, {z[-1]:.1f}]"
        )
    return lines


def matching_index(target_z: float, z_values: np.ndarray) -> int:
    """Index of the slice nearest to ``target_z``."""
    return int(np.argmin(np.abs(z_values - target_z)))


def initial_offset(a: SeriesStack, b: SeriesStack) -> int:
    """Index offset that aligns B to A by z position at A's first slice."""
    return matching_index(float(a.z[0]), b.z)


def header_table(a: SeriesStack, b: SeriesStack | None) -> str:
    ha, hb = a.header(), b.header() if b else None
    rows = [f"{'tag':<22} {'A: ' + a.patient:<45} {'B: ' + b.patient if b else ''}"]
    for tag in HEADER_TAGS:
        va = str(ha.get(tag, "-"))
        vb = str(hb.get(tag, "-")) if hb else ""
        mark = "" if hb is None else ("  " if va == vb else "! ")
        rows.append(f"{mark}{tag:<20} {va[:44]:<45} {vb[:44]}")
    return "\n".join(rows)


def compare_stacks(a: SeriesStack, b: SeriesStack) -> dict[str, int]:
    """Hash every slice of both series and count slices with identical pixels."""

    def digest(stack: SeriesStack) -> dict[str, float]:
        result = {}
        for s in stack.slices:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result[hashlib.md5(pydicom.dcmread(s.path).PixelData).hexdigest()] = float(s.position[2])
        return result

    da, db = digest(a), digest(b)
    common = set(da) & set(db)
    same_z = sum(1 for h in common if abs(da[h] - db[h]) < 1e-3)
    return {
        "slices_a": len(a),
        "slices_b": len(b),
        "identical_pixels": len(common),
        "identical_pixels_same_z": same_z,
    }


def show_viewer(a: SeriesStack, b: SeriesStack | None) -> None:
    columns = 3 if b else 1
    fig, axes = plt.subplots(1, columns, figsize=(6 * columns, 7.2), squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.03, right=0.83, bottom=0.2, top=0.9, wspace=0.05)
    fig.canvas.manager.set_window_title("ICZMP DICOM viewer")

    state = {"window": WINDOWS["soft 40/400"], "sync": "z", "offset": initial_offset(a, b) if b else 0}

    def limits():
        level, width = state["window"]
        return level - width / 2, level + width / 2

    def b_index(index: int) -> int:
        if state["sync"] == "z":
            return matching_index(float(a.z[index]), b.z)
        return int(np.clip(index + state["offset"], 0, len(b) - 1))

    vmin, vmax = limits()
    artist_a = axes[0].imshow(a.pixels(0), cmap="gray", vmin=vmin, vmax=vmax)
    artists = [artist_a]
    if b:
        artists.append(axes[1].imshow(b.pixels(b_index(0)), cmap="gray", vmin=vmin, vmax=vmax))
        diff_artist = axes[2].imshow(np.zeros_like(a.pixels(0)), cmap="magma", vmin=0, vmax=200)
        fig.colorbar(diff_artist, ax=axes[2], fraction=0.046, pad=0.02, label="|A - B| HU")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.01, 0.5, "R", color="yellow", transform=ax.transAxes, va="center")
        ax.text(0.97, 0.5, "L", color="yellow", transform=ax.transAxes, va="center")
    fig.suptitle(f"A: {a.label()}" + (f"\nB: {b.label()}" if b else ""), fontsize=10)

    slider = Slider(
        fig.add_axes([0.1, 0.1, 0.7, 0.03]), "slice A (0=feet)", 0, len(a) - 1,
        valinit=0, valstep=1,
    )
    offset_slider = None
    if b:
        offset_slider = Slider(
            fig.add_axes([0.1, 0.05, 0.7, 0.03]), "B offset (index sync)",
            -len(b), len(b), valinit=state["offset"], valstep=1,
        )
    window_buttons = RadioButtons(fig.add_axes([0.875, 0.58, 0.12, 0.2]), list(WINDOWS))
    sync_buttons = None
    if b:
        sync_buttons = RadioButtons(fig.add_axes([0.875, 0.33, 0.12, 0.12]), ["z", "index"])
        fig.text(0.875, 0.47, "sync B by", fontsize=9)
    status = fig.text(0.03, 0.15, "", fontsize=9, family="monospace")

    def refresh(_event=None):
        index = int(slider.val)
        image_a = a.pixels(index)
        artist_a.set_data(image_a)
        sa = a.slices[index]
        axes[0].set_title(f"A  idx {index}/{len(a) - 1}  inst {sa.instance_number}  z {a.z[index]:.2f}", fontsize=9)
        text = ""
        if b:
            j = b_index(index)
            image_b = b.pixels(j)
            artists[1].set_data(image_b)
            sb = b.slices[j]
            axes[1].set_title(f"B  idx {j}/{len(b) - 1}  inst {sb.instance_number}  z {b.z[j]:.2f}", fontsize=9)
            if image_a.shape == image_b.shape:
                diff = np.abs(image_a - image_b)
                diff_artist.set_data(diff)
                identical = "YES" if not diff.any() else "no"
                text = (f"identical pixels: {identical}   max |A-B| = {diff.max():.0f} HU   "
                        f"mean |A-B| = {diff.mean():.1f} HU   dz = {a.z[index] - b.z[j]:+.2f} mm")
                axes[2].set_title("|A - B|", fontsize=9)
            else:
                diff_artist.set_data(np.zeros_like(image_a))
                text = f"different matrix size: {image_a.shape} vs {image_b.shape}"
        vmin, vmax = limits()
        for artist in artists:
            artist.set_clim(vmin, vmax)
        status.set_text(text)
        fig.canvas.draw_idle()

    def set_window(label):
        state["window"] = WINDOWS[label]
        refresh()

    def set_sync(label):
        state["sync"] = label
        refresh()

    def set_offset(value):
        state["offset"] = int(value)
        if state["sync"] == "index":
            refresh()

    def step(delta):
        slider.set_val(int(np.clip(slider.val + delta, 0, len(a) - 1)))

    def on_scroll(event):
        if event.inaxes in axes:
            step(1 if event.button == "up" else -1)

    def on_key(event):
        moves = {"up": 1, "down": -1, "pageup": 10, "pagedown": -10}
        if event.key in moves:
            step(moves[event.key])

    slider.on_changed(refresh)
    window_buttons.on_clicked(set_window)
    if b:
        offset_slider.on_changed(set_offset)
        sync_buttons.on_clicked(set_sync)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("key_press_event", on_key)
    refresh()
    plt.show()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patient_a", type=Path, help="Patient folder, e.g. datasets/iczmp/Pac1")
    parser.add_argument("patient_b", type=Path, nargs="?", help="Second patient folder to compare")
    parser.add_argument("--series-a", help="SeriesNumber for patient A (default: same rule as preprocessing)")
    parser.add_argument("--series-b", help="SeriesNumber for patient B")
    parser.add_argument("--list", action="store_true", help="List axial series and exit")
    parser.add_argument("--no-compare", action="store_true", help="Skip hashing all slices at start")
    args = parser.parse_args()

    try:
        folders = [p for p in (args.patient_a, args.patient_b) if p is not None]
        for folder in folders:
            if not folder.is_dir():
                raise ValueError(f"Folder does not exist: {folder}")
        if args.list:
            for folder in folders:
                print(folder.name)
                print("\n".join(describe_series(folder)))
            return 0
        a = load_stack(args.patient_a, args.series_a)
        b = load_stack(args.patient_b, args.series_b) if args.patient_b else None
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(header_table(a, b))
    if b and not args.no_compare:
        print("\nComparing pixel data of all slices...")
        result = compare_stacks(a, b)
        print(
            f"A: {result['slices_a']} slices, B: {result['slices_b']} slices, "
            f"identical pixel data: {result['identical_pixels']} "
            f"(at the same z: {result['identical_pixels_same_z']})"
        )
    show_viewer(a, b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
