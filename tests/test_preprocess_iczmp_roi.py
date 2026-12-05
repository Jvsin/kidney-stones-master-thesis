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

from preprocessing import preprocess_iczmp_roi as roi  # noqa: E402
from preprocessing.preprocess_chinese_roi import roi_records  # noqa: E402


class PreprocessIczmpRoiTests(unittest.TestCase):
    def test_crop_box_matches_chinese_roi_records(self):
        image = np.zeros((200, 200, 120), dtype=np.int16)
        coordinates = np.array([[60, 70, 40], [90, 110, 80]])
        record = roi_records(image, image, [coordinates])[0]
        start, stop = roi.crop_box(coordinates.min(axis=0), coordinates.max(axis=0), image.shape)
        np.testing.assert_array_equal(start, record["start"])
        self.assertEqual(tuple(stop - start), record["image"].shape)

    def test_source_z_maps_to_resampled_grid(self):
        source = np.diag([0.5, 0.5, 0.3, 1.0])
        target = np.diag([0.75, 0.75, 1.25, 1.0])
        self.assertAlmostEqual(roi.source_z_to_target(125, source, target), 30.0)

    def test_bands_in_roi_are_local_and_clipped(self):
        source = np.diag([1.0, 1.0, 1.0, 1.0])
        target = np.diag([1.0, 1.0, 2.0, 1.0])
        bands = [{"z": [20, 29], "source": "stones_slices"}, {"z": [200, 210], "source": "info_note_stone"}]
        result = roi.bands_in_roi(bands, start_z=8, depth=10, source_affine=source, target_affine=target)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["z_roi"], [1, 7])  # z 19.5-29.5 -> 9.75-14.75 -> local 1.75..6.75
        self.assertEqual(result[0]["z_source"], [20, 29])

    def test_manual_extent_to_target(self):
        source = np.diag([0.5, 0.5, 0.5, 1.0])
        target = np.diag([1.0, 1.0, 1.0, 1.0])
        low, high = roi.extent_to_target([10, 20, 30], [20, 40, 50], source, target, (100, 100, 100))
        np.testing.assert_array_equal(low, [5, 10, 15])
        np.testing.assert_array_equal(high, [10, 20, 25])

    def test_end_to_end_two_kidneys_and_small_kidney_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "iczmp"
            (source / "preprocessed_ras" / "Pac1").mkdir(parents=True)
            (source / "totalseg" / "Pac1").mkdir(parents=True)
            affine = np.diag([1.0, 1.0, 1.0, 1.0])
            image = np.full((120, 100, 120), -100, dtype=np.int16)
            seg = np.zeros(image.shape, dtype=np.uint8)
            seg[70:100, 30:60, 30:60] = 2   # kidney_right (high x = patient right), 27 ml
            seg[10:40, 30:60, 40:70] = 3    # kidney_left, 27 ml
            seg[50:52, 50:52, 50:52] = 21   # bladder, ignored
            nib.save(nib.Nifti1Image(image, affine), str(source / "preprocessed_ras" / "Pac1" / "Pac1_image.nii.gz"))
            nib.save(nib.Nifti1Image(seg, affine), str(source / "totalseg" / "Pac1" / "Pac1_totalseg.nii.gz"))
            small = seg.copy()
            small[10:40, 30:60, 40:70] = 0
            small[10:20, 30:40, 40:50] = 3  # 1 ml left kidney -> no ROI
            (source / "preprocessed_ras" / "Pac2").mkdir()
            (source / "totalseg" / "Pac2").mkdir()
            nib.save(nib.Nifti1Image(image, affine), str(source / "preprocessed_ras" / "Pac2" / "Pac2_image.nii.gz"))
            nib.save(nib.Nifti1Image(small, affine), str(source / "totalseg" / "Pac2" / "Pac2_totalseg.nii.gz"))
            patients = {"splits": {"test": [
                {"patient_id": "Pac1", "image": "Pac1\\Pac1_image.nii.gz",
                 "stone_slices_z": [[45, 50]], "slice_notes": []},
                {"patient_id": "Pac2", "image": "Pac2\\Pac2_image.nii.gz", "stone_slices_z": [],
                 "slice_notes": [{"z_range": [100, 110], "status": "stone"}]},
                {"patient_id": "Pac12", "image": "x", "stone_slices_z": [], "slice_notes": []},
            ]}}
            (source / "patients.json").write_text(json.dumps(patients), encoding="utf-8")
            output = source / "preprocessed_roi"

            manifest = roi.preprocess(source, output, workers=1)

            rois = {(r["patient_id"], r["side"]): r for r in manifest["rois"]}
            self.assertEqual(sorted(rois), [("Pac1", "L"), ("Pac1", "R"), ("Pac2", "R")])
            self.assertEqual([s["patient_id"] for s in manifest["skipped_patients"]], ["Pac12"])
            self.assertIn("KIDNEY_LEFT_BELOW", manifest["warnings"]["Pac2"][0])
            right = rois[("Pac1", "R")]
            mask = np.load(output / right["mask_npy"])
            img = np.load(output / right["image_npy"])
            self.assertEqual(img.dtype, np.int16)
            self.assertEqual(set(np.unique(mask).tolist()), {0, 2})
            self.assertFalse(right["has_stone"])
            self.assertEqual(right["annotated_stone_z"][0]["source"], "stones_slices")
            self.assertEqual(manifest["annotated_stones_outside_rois"]["Pac2"][0]["z"], [100, 110])
            self.assertTrue((output / "debug_nifti" / "Pac1_R_img.nii.gz").is_file())
            self.assertTrue((output / "preprocessing_report.csv").is_file())

            # --update: manual ROI for the too-small left kidney of Pac2, other patients untouched
            pac1_mask_before = np.load(output / rois[("Pac1", "R")]["mask_npy"])
            overrides = {"Pac2": {"kidney_left": {"kidney_low": [10, 30, 40], "kidney_high": [39, 59, 69],
                                                  "shape": list(image.shape)}}}
            (source / "roi_overrides.json").write_text(json.dumps(overrides), encoding="utf-8")
            updated = roi.preprocess(source, output, workers=1, patients=("Pac2",), update=True)

            rois = {(r["patient_id"], r["side"]): r for r in updated["rois"]}
            self.assertEqual(sorted(rois), [("Pac1", "L"), ("Pac1", "R"), ("Pac2", "L"), ("Pac2", "R")])
            self.assertEqual(rois[("Pac2", "L")]["kidney_source"], "manual")
            self.assertNotIn("Pac2", updated["warnings"])
            self.assertEqual([s["patient_id"] for s in updated["skipped_patients"]], ["Pac12"])
            np.testing.assert_array_equal(np.load(output / rois[("Pac1", "R")]["mask_npy"]), pac1_mask_before)
            report = (output / "preprocessing_report.csv").read_text(encoding="utf-8").splitlines()
            self.assertEqual([line.split(",")[1] for line in report[1:]], ["Pac1", "Pac2"])

            # a drawn stone protects the patient from being overwritten
            mask_path = output / rois[("Pac2", "R")]["mask_npy"]
            mask = np.load(mask_path)
            mask[mask.shape[0] // 2, mask.shape[1] // 2, mask.shape[2] // 2] = 1
            np.save(mask_path, mask)
            with self.assertRaisesRegex(ValueError, "already edited"):
                roi.preprocess(source, output, workers=1, patients=("Pac2",), update=True)
            with self.assertRaisesRegex(ValueError, "needs at least one"):
                roi.preprocess(source, output, workers=1, update=True)


if __name__ == "__main__":
    unittest.main()
