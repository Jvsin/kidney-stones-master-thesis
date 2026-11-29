import sys
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from preprocessing.preprocess_chinese_roi import (  # noqa: E402
    MARGIN_VOXELS,
    MIN_COMPONENT_VOLUME_MM3,
    TARGET_SPACING,
    crop_affine,
    identical_adjacent_stone_slices,
    resample_pair,
    roi_records,
    select_components,
    stone_hu_statistics,
)


class PreprocessChineseRoiTests(unittest.TestCase):
    def test_resampling_preserves_mask_labels_and_target_geometry(self):
        image = np.full((5, 6, 8), -600, dtype=np.int16)
        image[2:, 3:, 4:] = 400
        mask = np.zeros((5, 6, 8), dtype=np.uint8)
        mask[2:, 3:, 4:] = 1
        affine = np.diag([1.0, 1.0, 2.0, 1.0])

        image_nifti = nib.Nifti1Image(image, affine)
        mask_nifti = nib.Nifti1Image(mask, affine)
        result_image, result_mask, result_affine, fallbacks = resample_pair(
            image_nifti, mask_nifti
        )

        self.assertEqual(result_image.dtype, np.int16)
        self.assertEqual(result_mask.dtype, np.uint8)
        self.assertLessEqual(set(np.unique(result_mask)), {0, 1, 2})
        np.testing.assert_allclose(
            np.linalg.norm(result_affine[:3, :3], axis=0), TARGET_SPACING
        )
        self.assertEqual(result_image.shape, (7, 8, 13))
        self.assertEqual(fallbacks, 0)

    def test_components_are_filtered_by_physical_volume(self):
        mask = np.zeros((80, 80, 80), dtype=np.uint8)
        minimum_voxels = int(MIN_COMPONENT_VOLUME_MM3 // np.prod(TARGET_SPACING)) + 1
        side = 28
        mask[5 : 5 + side, 5 : 5 + side, 5 : 5 + side] = 2
        mask[50, 50, 50] = 1

        components = select_components(mask)

        self.assertEqual(len(components), 1)
        self.assertGreaterEqual(len(components[0]) * np.prod(TARGET_SPACING), MIN_COMPONENT_VOLUME_MM3)
        self.assertGreater(len(components[0]), minimum_voxels)

    def test_rois_are_named_by_x_and_clamped_to_bounds(self):
        image = np.zeros((60, 50, 40), dtype=np.int16)
        mask = np.zeros_like(image, dtype=np.uint8)
        left = np.argwhere(
            np.pad(np.ones((2, 2, 2), dtype=bool), ((2, 56), (2, 46), (2, 36)))
        )
        right = np.argwhere(
            np.pad(np.ones((2, 2, 2), dtype=bool), ((55, 3), (45, 3), (35, 3)))
        )
        records = roi_records(image, mask, [right, left])

        self.assertEqual([record["side"] for record in records], ["L", "R"])
        self.assertEqual(tuple(records[0]["start"]), (0, 0, 0))
        expected_right_shape = np.minimum(
            np.array([57, 47, 37]) + MARGIN_VOXELS,
            image.shape,
        ) - np.maximum(np.array([55, 45, 35]) - MARGIN_VOXELS, 0)
        self.assertEqual(records[1]["image"].shape, tuple(expected_right_shape))
        self.assertLessEqual(records[1]["image"].shape[0], image.shape[0])

    def test_crop_affine_translates_output_grid_origin(self):
        affine = np.diag([0.75, 0.75, 1.25, 1.0])
        affine[:3, 3] = (-10, -20, -30)
        cropped = crop_affine(affine, np.array([4, 5, 6]))

        np.testing.assert_allclose(cropped[:3, 3], (-7, -16.25, -22.5))

    def test_sdt_preserves_single_voxel_stone_through_fallback(self):
        image = nib.Nifti1Image(
            np.zeros((5, 5, 5), dtype=np.int16),
            np.diag([0.75, 0.75, 2.5, 1.0]),
        )
        mask_data = np.zeros((5, 5, 5), dtype=np.uint8)
        mask_data[2, 2, 2] = 1
        mask = nib.Nifti1Image(mask_data, image.affine)

        _, result_mask, _, fallbacks = resample_pair(image, mask, "sdt")

        self.assertGreater(int(np.count_nonzero(result_mask == 1)), 0)
        self.assertTrue(np.all(np.isin(result_mask, (0, 1, 2))))
        self.assertGreaterEqual(fallbacks, 0)

    def test_wd0002_resampling_alignment_metrics(self):
        root = Path(__file__).resolve().parents[1]
        dataset = root / "datasets" / "chinese" / "preprocessed_ras" / "train" / "wd0002_ps"
        if not dataset.exists():
            self.skipTest("Chinese dataset is not available")
        image = nib.load(str(dataset / "wd0002_ps_image.nii.gz"))
        mask = nib.load(str(dataset / "wd0002_ps_mask.nii.gz"))

        nearest_image, nearest_mask, affine, nearest_fallbacks = resample_pair(image, mask)
        soft_image, soft_mask, soft_affine, soft_fallbacks = resample_pair(
            image, mask, "soft-classwise"
        )
        sdt_image, sdt_mask, sdt_affine, sdt_fallbacks = resample_pair(image, mask, "sdt")
        original = stone_hu_statistics(
            np.asanyarray(image.dataobj), np.asanyarray(mask.dataobj)
        )
        nearest = stone_hu_statistics(nearest_image, nearest_mask)
        soft = stone_hu_statistics(soft_image, soft_mask)
        sdt = stone_hu_statistics(sdt_image, sdt_mask)

        np.testing.assert_allclose(affine, soft_affine)
        np.testing.assert_allclose(affine, sdt_affine)
        self.assertEqual(nearest_image.shape, nearest_mask.shape)
        self.assertEqual(soft_image.shape, soft_mask.shape)
        self.assertEqual(sdt_image.shape, sdt_mask.shape)
        self.assertGreater(original["stone_hu_gt_130_percent"], 80)
        self.assertGreater(
            soft["stone_hu_gt_130_percent"],
            nearest["stone_hu_gt_130_percent"],
        )
        records_by_mode = {}
        for mode, mode_image, mode_mask in (
            ("nearest", nearest_image, nearest_mask),
            ("soft-classwise", soft_image, soft_mask),
            ("sdt", sdt_image, sdt_mask),
        ):
            rois = roi_records(mode_image, mode_mask, select_components(mode_mask))
            stone_roi = max(
                (roi for roi in rois if np.any(roi["mask"] == 1)),
                key=lambda roi: np.count_nonzero(roi["mask"] == 1),
            )
            duplicate_count, duplicate_z = identical_adjacent_stone_slices(
                stone_roi["mask"]
            )
            stats = stone_hu_statistics(mode_image, mode_mask)
            records_by_mode[mode] = {
                "stone_voxels": int(np.count_nonzero(mode_mask == 1)),
                "mean_hu": stats["stone_mean_hu"],
                "pct_hu_gt_130": stats["stone_hu_gt_130_percent"],
                "identical_adjacent_stone_z_pairs": duplicate_count,
                "z40_equals_z41": bool(
                    stone_roi["mask"].shape[2] > 41
                    and np.any(stone_roi["mask"][:, :, 40] == 1)
                    and np.array_equal(
                        stone_roi["mask"][:, :, 40] == 1,
                        stone_roi["mask"][:, :, 41] == 1,
                    )
                ),
                "duplicate_z_starts": duplicate_z,
            }
            print(mode, records_by_mode[mode])

        self.assertEqual(
            set(records_by_mode), {"nearest", "soft-classwise", "sdt"}
        )
        self.assertTrue(np.all(np.isin(sdt_mask, (0, 1, 2))))
        self.assertEqual(nearest_fallbacks, 0)
        self.assertEqual(soft_fallbacks, 0)
        self.assertGreaterEqual(sdt_fallbacks, 0)
        self.assertLess(
            records_by_mode["sdt"]["identical_adjacent_stone_z_pairs"],
            records_by_mode["nearest"]["identical_adjacent_stone_z_pairs"],
        )
        self.assertFalse(records_by_mode["sdt"]["z40_equals_z41"])


if __name__ == "__main__":
    unittest.main()
