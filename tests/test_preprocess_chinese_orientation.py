import sys
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.preprocess_chinese_orientation import reorient_volume  # noqa: E402


class PreprocessChineseOrientationTests(unittest.TestCase):
    def test_reorients_lps_to_ras_without_reversing_z_indices(self):
        data = np.arange(24, dtype=np.int16).reshape((2, 3, 4))
        image = nib.Nifti1Image(data, np.diag([-1, -1, 1, 1]))

        result = reorient_volume(image)

        self.assertEqual(nib.aff2axcodes(result.affine), ("R", "A", "S"))
        expected = np.asanyarray(nib.as_closest_canonical(image).dataobj)
        np.testing.assert_array_equal(np.asanyarray(result.dataobj), expected)

    def test_rejects_non_3d_volume(self):
        image = nib.Nifti1Image(np.zeros((2, 3, 4, 5), dtype=np.int16), np.eye(4))
        with self.assertRaisesRegex(ValueError, "Expected a 3D volume"):
            reorient_volume(image)

    def test_ras_preserves_foot_to_head_z_order(self):
        data = np.arange(8, dtype=np.int16).reshape((1, 1, 8))
        image = nib.Nifti1Image(data, np.diag([1, 1, 2, 1]))

        result = reorient_volume(image)

        self.assertEqual(int(np.asanyarray(result.dataobj)[0, 0, 0]), 0)
        self.assertEqual(int(np.asanyarray(result.dataobj)[0, 0, -1]), 7)
        self.assertGreater(result.affine[2, 2], 0)


if __name__ == "__main__":
    unittest.main()
