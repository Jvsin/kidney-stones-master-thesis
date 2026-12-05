import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.test_preprocess_iczmp_orientation import make_patient  # noqa: E402
from tools.view_dicom import (  # noqa: E402
    compare_stacks,
    header_table,
    initial_offset,
    load_stack,
    matching_index,
)


class ViewDicomTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_matching_index_picks_nearest_z(self):
        z = np.array([0.0, 1.0, 2.0, 3.0])
        self.assertEqual(matching_index(1.4, z), 1)
        self.assertEqual(matching_index(10.0, z), 3)

    def test_stack_is_ordered_foot_to_head(self):
        patient = make_patient(self.root, "Pac1", [10.0 + i for i in range(25)])
        stack = load_stack(patient, None)
        self.assertTrue(np.all(np.diff(stack.z) > 0))
        self.assertEqual(stack.slices[0].instance_number, 25)
        self.assertEqual(float(stack.pixels(0)[1, 1]), 0.0)

    def test_compare_identical_and_shifted_patients(self):
        z_values = [10.0 + i for i in range(25)]
        a = load_stack(make_patient(self.root, "Pac1", z_values), None)
        b = load_stack(make_patient(self.root, "Pac2", z_values), None)
        c = load_stack(make_patient(self.root, "Pac3", [z + 5 for z in z_values]), None)

        same = compare_stacks(a, b)
        self.assertEqual(same["identical_pixels"], 25)
        self.assertEqual(same["identical_pixels_same_z"], 25)

        shifted = compare_stacks(a, c)
        self.assertEqual(shifted["identical_pixels"], 25)
        self.assertEqual(shifted["identical_pixels_same_z"], 0)
        self.assertEqual(initial_offset(c, a), 5)

    def test_header_table_marks_differences(self):
        z_values = [10.0 + i for i in range(25)]
        a = load_stack(make_patient(self.root, "Pac1", z_values), None)
        b = load_stack(make_patient(self.root, "Pac2", z_values), None)
        table = header_table(a, b)
        self.assertIn("! SeriesInstanceUID", table)
        self.assertIn("  SeriesDescription", table)


if __name__ == "__main__":
    unittest.main()
