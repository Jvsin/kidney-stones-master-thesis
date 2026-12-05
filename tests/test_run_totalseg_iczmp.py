import json
import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.run_totalseg_iczmp import check_mask, load_tasks  # noqa: E402


class RunTotalsegIczmpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.source = Path(self.tmp.name)
        for pid in ("Pac2", "Pac3"):
            folder = self.source / "preprocessed_ras" / pid
            folder.mkdir(parents=True)
            (folder / f"{pid}_image.nii.gz").touch()
        manifest = {"splits": {"test": [
            {"patient_id": "Pac2", "image": "Pac2\\Pac2_image.nii.gz"},
            {"patient_id": "Pac3", "image": "Pac3\\Pac3_image.nii.gz"},
        ]}}
        (self.source / "patients.json").write_text(json.dumps(manifest))

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_tasks_uses_patient_list_and_output_layout(self):
        output = self.source / "totalseg"
        tasks = load_tasks(self.source, output, None)
        self.assertEqual([t["patient_id"] for t in tasks], ["Pac2", "Pac3"])
        self.assertEqual(tasks[0]["mask"], output / "Pac2" / "Pac2_totalseg.nii.gz")
        self.assertTrue(tasks[0]["image"].is_file())

        self.assertEqual([t["patient_id"] for t in load_tasks(self.source, output, ["Pac3"])], ["Pac3"])
        with self.assertRaisesRegex(ValueError, "Not in patients.json: Pac9"):
            load_tasks(self.source, output, ["Pac9"])

    def test_check_mask_reports_volumes_and_missing_kidney(self):
        affine = np.diag([1.0, 1.0, 1.0, 1.0])
        image_path = self.source / "image.nii.gz"
        mask_path = self.source / "mask.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros((40, 40, 40), np.int16), affine), image_path)
        mask = np.zeros((40, 40, 40), np.uint8)
        mask[:30, :30, :30] = 2  # 27 ml right kidney, left kidney missing
        nib.save(nib.Nifti1Image(mask, affine), mask_path)

        result = check_mask(image_path, mask_path)

        self.assertEqual(result["volumes_ml"]["kidney_right"], 27.0)
        self.assertIn("kidney_left missing", result["warnings"])

    def test_check_mask_rejects_other_geometry(self):
        image_path = self.source / "image.nii.gz"
        mask_path = self.source / "mask.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.int16), np.eye(4)), image_path)
        nib.save(nib.Nifti1Image(np.zeros((4, 4, 5), np.uint8), np.eye(4)), mask_path)
        with self.assertRaisesRegex(ValueError, "geometry"):
            check_mask(image_path, mask_path)


if __name__ == "__main__":
    unittest.main()
