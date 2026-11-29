import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.view_nifti_only_z import load_z_volume  # noqa: E402


class ViewNiftiOnlyZTests(unittest.TestCase):
    def test_loads_image_without_mask(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "image.nii.gz"
            nib.save(nib.Nifti1Image(np.zeros((3, 4, 5), dtype=np.int16), np.eye(4)), path)

            image, mask, labels, spacing, orientation = load_z_volume(path, None)

            self.assertEqual(image.shape, (3, 4, 5))
            self.assertIsNone(mask)
            self.assertEqual(labels, [])
            np.testing.assert_allclose(spacing, (1, 1, 1))
            self.assertEqual(orientation, ("R", "A", "S"))

    def test_rejects_image_mask_affine_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            image_path = directory / "image.nii.gz"
            mask_path = directory / "mask.nii.gz"
            nib.save(nib.Nifti1Image(np.zeros((2, 3, 4)), np.eye(4)), image_path)
            affine = np.eye(4)
            affine[0, 3] = 10
            nib.save(nib.Nifti1Image(np.zeros((2, 3, 4)), affine), mask_path)

            with self.assertRaisesRegex(ValueError, "affine"):
                load_z_volume(image_path, mask_path)


if __name__ == "__main__":
    unittest.main()
