import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.view_nifti import (  # noqa: E402
    extract_views,
    load_volumes,
    initial_window,
    resolve_debug_pair,
    resolve_pair,
)


class ViewNiftiTests(unittest.TestCase):
    def test_resolves_mask_to_image_pair(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            source_image = directory / "patient_image.nii.gz"
            source_mask = directory / "patient_mask.nii.gz"
            source_image.touch()
            source_mask.touch()

            mask = source_mask
            image, resolved_mask = resolve_pair(mask, None)
            self.assertEqual(image, source_image)
            self.assertEqual(resolved_mask, mask)

    def test_extract_views_uses_selected_label_only(self):
        image = np.arange(27).reshape((3, 3, 3))
        mask = np.zeros((3, 3, 3), dtype=np.uint8)
        mask[1, :, :] = 1
        mask[:, 2, :] = 2

        images, masks = extract_views(image, mask, (1, 1, 1), 2)

        self.assertTrue(np.all(masks[0][:, 2]))
        self.assertTrue(np.all(images[2] == image[:, :, 1].T))

    def test_initial_window_handles_constant_image(self):
        self.assertEqual(initial_window(np.ones((2, 2, 2))), (1.5, 1.0))

    def test_resolves_roi_debug_img_and_mask_names(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            image = directory / "patient_ps_L_img.nii.gz"
            mask = directory / "patient_ps_L_mask.nii.gz"
            image.touch()
            mask.touch()

            resolved_image, resolved_mask = resolve_debug_pair(
                directory, "patient_ps", "L"
            )

            self.assertEqual(resolved_image, image)
            self.assertEqual(resolved_mask, mask)


    def test_empty_mask_shows_image_only(self):
        import nibabel as nib

        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            image_path = directory / "roi_img.nii.gz"
            mask_path = directory / "roi_mask.nii.gz"
            nib.save(nib.Nifti1Image(np.arange(27, dtype=np.int16).reshape((3, 3, 3)), np.eye(4)), image_path)
            nib.save(nib.Nifti1Image(np.zeros((3, 3, 3), dtype=np.uint8), np.eye(4)), mask_path)
            _, mask, labels, _, _ = load_volumes(image_path, mask_path)
            self.assertEqual(labels, [])
            images, masks = extract_views(np.zeros((3, 3, 3)), mask, (1, 1, 1), None)
            self.assertFalse(any(view.any() for view in masks))
            self.assertEqual(len(images), 3)


if __name__ == "__main__":
    unittest.main()
