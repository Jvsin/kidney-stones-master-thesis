import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unittest import mock  # noqa: E402

from preprocessing import preprocess_iczmp_orientation as module  # noqa: E402
from preprocessing.preprocess_iczmp_orientation import (  # noqa: E402
    build_volume,
    choose_series,
    collect_series,
    preprocess,
    select_series,
)

ROWS, COLUMNS = 4, 3


def write_slice(
    path: Path,
    series_uid: str,
    z: float,
    instance: int,
    value: int,
    series_number: int = 5,
    description: str = "Vol. Tk miekka FC08",
    orientation=(1, 0, 0, 0, 1, 0),
) -> None:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "CT"
    ds.SeriesInstanceUID = series_uid
    ds.SeriesNumber = series_number
    ds.SeriesDescription = description
    ds.InstanceNumber = instance
    ds.ImagePositionPatient = [-10.0, -20.0, z]
    ds.ImageOrientationPatient = list(orientation)
    ds.PixelSpacing = [0.5, 0.7]
    ds.SliceThickness = 1.0
    ds.PatientPosition = "FFS"
    ds.Rows, ds.Columns = ROWS, COLUMNS
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.RescaleSlope = 1
    ds.RescaleIntercept = -1024
    pixels = np.full((ROWS, COLUMNS), value, dtype=np.int16)
    pixels[0, 2] = value + 1  # marks row 0 / column 2 to check the transpose
    ds.PixelData = pixels.tobytes()
    ds.save_as(path, enforce_file_format=True)


def make_patient(root: Path, name: str, z_values, skip=(), stones=()) -> Path:
    """Instance numbers decrease with z, as in the ICZMP export (head first)."""
    patient = root / name
    dicom = patient / "DICOM"
    dicom.mkdir(parents=True)
    uid = generate_uid()
    n = len(z_values)
    for i, z in enumerate(z_values):
        instance = n - i
        if i in skip:
            continue
        write_slice(dicom / f"I{instance}", uid, z, instance, value=1024 + 10 * i)
    write_slice(dicom / "scout", generate_uid(), 0.0, 1, 0, series_number=1,
                orientation=(1, 0, 0, 0, 0, -1))
    if stones:
        (patient / "stones_slices").mkdir()
        for i in stones:
            src = dicom / f"I{n - i}"
            (patient / "stones_slices" / src.name).write_bytes(src.read_bytes())
    return patient


class PreprocessIczmpOrientationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_ignores_scout_and_orders_slices_foot_to_head(self):
        z_values = [100.0 + 0.8 * i for i in range(25)]
        patient = make_patient(self.root, "Pac1", z_values)
        series = collect_series(patient)
        self.assertEqual(len(series), 1)

        image, meta = build_volume(select_series(series))
        data = np.asanyarray(image.dataobj)

        self.assertEqual(nib.aff2axcodes(image.affine)[2], "S")
        self.assertEqual(image.shape, (COLUMNS, ROWS, 25))
        self.assertEqual(int(data[0, 0, 0]), 0)
        self.assertEqual(int(data[0, 0, -1]), 240)
        self.assertEqual(int(data[2, 0, 0]), 1)  # column 2 of row 0 -> i=2, j=0
        self.assertEqual(meta["instance_numbers"][0], 25)
        self.assertAlmostEqual(meta["slice_step_mm"], 0.8)

    def test_fills_missing_slice_by_interpolation(self):
        z_values = [0.0 + 1.0 * i for i in range(25)]
        patient = make_patient(self.root, "Pac1", z_values, skip=(10,))
        image, meta = build_volume(select_series(collect_series(patient)))
        data = np.asanyarray(image.dataobj)

        self.assertEqual(image.shape[2], 25)
        self.assertEqual(meta["interpolated_slices"], [10])
        self.assertIsNone(meta["instance_numbers"][10])
        self.assertEqual(int(data[0, 0, 10]), 100)

    def test_preprocess_writes_ras_and_maps_stones_and_duplicates(self):
        z_values = [50.0 + 1.25 * i for i in range(30)]
        make_patient(self.root, "Pac1", z_values, stones=(3, 4))
        make_patient(self.root, "Pac2", z_values)
        output = self.root / "preprocessed_ras"

        result = preprocess(self.root, output)

        patient = result["patients"][0]
        image = nib.load(output / patient["image"])
        self.assertEqual(nib.aff2axcodes(image.affine), ("R", "A", "S"))
        self.assertGreater(image.affine[2, 2], 0)
        self.assertEqual(patient["output_orientation"], ["R", "A", "S"])
        np.testing.assert_allclose(patient["spacing_mm"], [0.7, 0.5, 1.25])
        self.assertEqual(patient["z_index_to_instance_number"][0], 30)
        self.assertEqual(patient["z_index_to_instance_number"][-1], 1)
        self.assertEqual([s["z_index"] for s in patient["stone_slices"]], [3, 4])
        self.assertEqual(result["summary"]["same_acquisition"], [["Pac1", "Pac2"]])
        self.assertEqual(patient["series_selection"], "automatic")

        # Values along axis 2 must increase with world z (foot to head).
        data = np.asanyarray(image.dataobj)
        self.assertTrue(np.all(np.diff(data[1, 1, :].astype(int)) > 0))

    def test_series_override_picks_requested_series(self):
        patient = make_patient(self.root, "Pac1", [10.0 + i for i in range(25)])
        extra_uid = generate_uid()
        for i in range(25):
            write_slice(patient / "DICOM" / f"B{i}", extra_uid, 10.0 + i, 25 - i, 0,
                        series_number=6, description="Vol. Kosci FC30")
        candidates = collect_series(patient)
        automatic, reason = choose_series("Pac1", candidates)
        self.assertIsNone(reason)
        self.assertEqual(automatic.number, "5")  # soft kernel preferred over bone
        with mock.patch.dict(module.SERIES_OVERRIDES, {"Pac1": ("6", "test")}, clear=True):
            forced, reason = choose_series("Pac1", candidates)
        self.assertEqual((forced.number, reason), ("6", "test"))


if __name__ == "__main__":
    unittest.main()
