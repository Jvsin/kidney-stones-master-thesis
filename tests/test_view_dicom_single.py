import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.test_preprocess_iczmp_orientation import make_patient  # noqa: E402
from tools.view_dicom import load_stack  # noqa: E402
from tools.view_dicom_single import list_patients, resolve_patient, stone_indices  # noqa: E402


class ViewDicomSingleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_lists_patients_in_numeric_order(self):
        for name in ("Pac10", "Pac2", "Pac1", "preprocessed_ras"):
            (self.root / name).mkdir()
        self.assertEqual([p.name for p in list_patients(self.root)], ["Pac1", "Pac2", "Pac10"])

    def test_resolves_name_number_and_path(self):
        for name in ("Pac1", "Pac5"):
            (self.root / name).mkdir()
        self.assertEqual(resolve_patient("Pac5", self.root).name, "Pac5")
        self.assertEqual(resolve_patient("5", self.root).name, "Pac5")
        self.assertEqual(resolve_patient(None, self.root).name, "Pac1")
        self.assertEqual(resolve_patient(str(self.root / "Pac1"), self.root).name, "Pac1")
        with self.assertRaisesRegex(ValueError, "Patient not found"):
            resolve_patient("Pac9", self.root)

    def test_marks_stone_slices_in_foot_to_head_order(self):
        patient = make_patient(self.root, "Pac1", [10.0 + i for i in range(25)], stones=(3, 4))
        stack = load_stack(patient, None)
        self.assertEqual(stone_indices(stack, patient / "stones_slices"), {3, 4})
        self.assertEqual(stone_indices(stack, patient / "missing"), set())


if __name__ == "__main__":
    unittest.main()
