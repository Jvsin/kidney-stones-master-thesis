"""Viewer of TotalSegmentator kidneys and planned kidney ROIs for the Barlicki set.

    python tools/view_totalseg_barlicki.py              # first patient with a mask
    python tools/view_totalseg_barlicki.py 31           # Kamica_nerkowa_31
    python tools/view_totalseg_barlicki.py --all        # also patients without a mask yet

Built on ``tools/view_totalseg.py`` (the ICZMP viewer): three linked views
(axial, coronal, sagittal) of ``02_konwersja_nifti_ras`` with the mask from
``03_segmentacja_nerek_totalseg`` and the ROI boxes that step 4 will crop (kidney + the margin of
the Chinese set, ~2 cm). Boxes follow the step-4 rule: the largest connected
part of each kidney label, kidneys of 15 ml or less get no ROI.

Below the views: kidney volumes, ROI ranges and the stone data from the RIS
report (side flags, largest stone, report sentences about stones), so a box can
be checked against where the report puts the stones.

Navigation: "< prev" / "next >" buttons, the "nr" box or keys n / p change the
patient. Click a view to move the cursor, mouse wheel moves the slice of the
view under the cursor, arrow keys / PageUp / PageDown move the axial slice.
Images use radiological convention (patient right on screen left).

Manual ROI (kidney missed or cut by TotalSegmentator): choose the side in
"manual ROI", drag a rectangle on the coronal and on the axial view, "save ROI".
Saved to ``03_segmentacja_nerek_totalseg/roi_overrides.json``; step 4 uses it instead of
the TotalSegmentator kidney for that side.
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.widgets import Button, TextBox
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing import barlicki_paths as paths  # noqa: E402
from tools import view_totalseg as base  # noqa: E402

DEFAULT_SOURCE = paths.DATASET
MIN_KIDNEY_ML = 15.0  # same as preprocess_iczmp_roi.py


def patient_number(patient_id: str) -> int:
    return int(patient_id.rsplit("_", 1)[-1])


def step4_extents(mask: np.ndarray, voxel_ml: float) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Bounding box of the largest connected part of each kidney; small kidneys dropped."""
    extents, volumes = {}, {}
    for name, label in base.KIDNEY_LABELS.items():
        present = mask == label
        if not present.any():
            continue
        coords = np.argwhere(present)
        lo, hi = coords.min(axis=0), coords.max(axis=0) + 1
        crop = present[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        labeled, count = ndimage.label(crop, structure=ndimage.generate_binary_structure(3, 1))
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        largest = labeled == int(np.argmax(sizes))
        volumes[name] = round(float(largest.sum()) * voxel_ml, 1)
        if volumes[name] <= MIN_KIDNEY_ML:
            continue
        part = np.argwhere(largest)
        extents[name] = (part.min(axis=0) + lo, part.max(axis=0) + lo)
    return extents, volumes


class BarlickiTotalsegViewer(base.TotalsegViewer):
    RAS_DIRNAME = paths.RAS.name
    TOTALSEG_DIRNAME = paths.TOTALSEG.name
    OVERRIDES_RELPATH = paths.ROI_OVERRIDES.relative_to(paths.DATASET).as_posix()

    def __init__(self, source: Path, records: list[dict[str, Any]], summary: dict[str, Any], start: str,
                 table: pd.DataFrame, splits: dict[str, str]):
        self.table = table
        self.splits = splits
        self.component_volumes: dict[str, float] = {}
        plt.rcParams["keymap.pan"] = [k for k in plt.rcParams["keymap.pan"] if k != "p"]
        self.extra = None
        super().__init__(source, records, summary, start)
        self.fig.canvas.manager.set_window_title("Barlicki – TotalSegmentator i ROI nerek")
        # A radio list does not fit 200 patients: replace it with prev / next and a number box.
        self.patient_buttons.ax.remove()
        self.names = list(self.records)
        self.btn_prev = Button(self.fig.add_axes([0.85, 0.90, 0.032, 0.04]), "< prev")
        self.btn_next = Button(self.fig.add_axes([0.884, 0.90, 0.032, 0.04]), "next >")
        self.btn_prev.on_clicked(lambda _e: self.step_patient(-1))
        self.btn_next.on_clicked(lambda _e: self.step_patient(1))
        self.goto_box = TextBox(self.fig.add_axes([0.865, 0.845, 0.05, 0.04]), "nr ", initial="")
        self.goto_box.on_submit(self.goto)
        self.position_text = self.fig.text(0.85, 0.815, "", fontsize=8)
        self.update_position()
        self.fig.canvas.draw_idle()

    # --- data ----------------------------------------------------------------
    def open(self, patient_id: str) -> None:
        super().open(patient_id)
        voxel_ml = float(np.prod(self.spacing)) / 1000.0
        extents, self.component_volumes = step4_extents(self.mask, voxel_ml)
        extents.update(self.manual)
        margin = np.ceil(np.asarray(base.ROI_MARGIN_MM) / np.asarray(self.spacing)).astype(int)
        self.boxes = {}
        for name in base.KIDNEY_LABELS:
            if name in extents:
                low, high = (np.asarray(v, dtype=int) for v in extents[name])
                self.boxes[name] = (np.maximum(low - margin, 0),
                                    np.minimum(high + margin, np.array(self.mask.shape) - 1))
        self.draw_static()
        self.refresh()
        if hasattr(self, "position_text"):
            self.update_position()

    def step_patient(self, delta: int) -> None:
        index = (self.names.index(self.patient_id) + delta) % len(self.names)
        self.open(self.names[index])

    def goto(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        pid = text if text.startswith("Kamica") else f"Kamica_nerkowa_{text}"
        if pid in self.records:
            self.open(pid)
        else:
            print(f"{pid}: brak na liście (bez maski TotalSegmentatora? użyj --all)")

    def update_position(self) -> None:
        self.position_text.set_text(f"{self.names.index(self.patient_id) + 1} / {len(self.names)}")

    # --- text ----------------------------------------------------------------
    def update_info(self) -> None:
        super().update_info()
        lines = self.info.get_text().splitlines()
        for name, ml in self.component_volumes.items():
            if ml <= MIN_KIDNEY_ML and name not in self.manual:
                lines.append(f"ROI {name}: none – largest part {ml} ml <= {MIN_KIDNEY_ML:g} ml (dropped in step 4)")
        lines = [ln for ln in lines if not ln.startswith("stone slices z")]
        lines.append(f"split (main, tymczasowy): {self.splits.get(self.patient_id, '-')}")
        self.info.set_text("\n".join(lines))

        if self.extra is None:
            self.extra = self.fig.text(0.40, 0.02, "", fontsize=8, family="monospace", va="bottom")
        r = self.table.loc[self.patient_id] if self.patient_id in self.table.index else None
        if r is None:
            self.extra.set_text("")
            return
        flags = [k for k in ("Lewa", "Prawa", "Obustronnie", "Kielich", "Miedniczka", "Odlewowa", "Mnogie")
                 if r.get(k) == 1]
        size = r.get("Największy złóg mm")
        out = [
            f"OPIS: największy złóg {'-' if pd.isna(size) else f'{size:g} mm'} ({r.get('Przedział wielkości')}), "
            f"flagi Excela: {', '.join(flags) or '-'}",
            f"szac. liczba złogów: {r.get('Szacowana liczba złogów (z opisu)')}   "
            f"wymiary: {r.get('Wymiary złogów z opisu (mm)') if isinstance(r.get('Wymiary złogów z opisu (mm)'), str) else '-'}",
        ]
        sentences = r.get("Zdania o złogach (z opisu)")
        if isinstance(sentences, str):
            for s in sentences.splitlines():
                out += textwrap.wrap("• " + s, 105, subsequent_indent="  ")
        if len(out) > 9:
            out = out[:8] + ["  ... (pełny opis: tools/view_barlicki.py)"]
        self.extra.set_text("\n".join(out))

    # --- keys ----------------------------------------------------------------
    def on_key(self, event) -> None:
        if getattr(self, "goto_box", None) is not None and self.goto_box.capturekeystrokes:
            return
        if event.key == "n":
            self.step_patient(1)
        elif event.key == "p":
            self.step_patient(-1)
        else:
            super().on_key(event)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patient", nargs="?", help="numer pacjenta, np. 31, albo Kamica_nerkowa_31")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--all", action="store_true", help="także pacjenci bez maski TotalSegmentatora")
    args = parser.parse_args()
    try:
        ras = args.source / paths.RAS.name
        totalseg = args.source / paths.TOTALSEG.name
        manifest = json.loads((ras / "manifest.json").read_text(encoding="utf-8"))
        summary_path = totalseg / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        records = sorted(manifest["patients"], key=lambda r: patient_number(r["patient_id"]))
        if not args.all:
            records = [r for r in records
                       if (totalseg / r["patient_id"] / f"{r['patient_id']}_totalseg.nii.gz").is_file()]
        if not records:
            raise ValueError("No patients with a TotalSegmentator mask (use --all)")
        ids = [r["patient_id"] for r in records]
        start = ids[0]
        if args.patient:
            start = args.patient if args.patient.startswith("Kamica") else f"Kamica_nerkowa_{args.patient}"
            if start not in ids:
                raise ValueError(f"{start}: not on the list (no TotalSegmentator mask? use --all)")
        table = pd.read_excel(args.source / paths.PATIENT_TABLE.relative_to(paths.DATASET),
                              sheet_name="Pacjenci").set_index("Pacjent")
        splits_path = args.source / paths.SPLITS.relative_to(paths.DATASET)
        splits = {}
        if splits_path.is_file():
            scheme = json.loads(splits_path.read_text(encoding="utf-8"))["schemes"]["main"]["splits"]
            splits = {p["patient_id"]: name for name, items in scheme.items() for p in items}
        viewer = BarlickiTotalsegViewer(args.source, records, summary, start, table, splits)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    plt.show()
    return 0 if viewer else 1


if __name__ == "__main__":
    sys.exit(main())
