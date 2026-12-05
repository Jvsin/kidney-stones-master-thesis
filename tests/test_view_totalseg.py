import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tempfile  # noqa: E402

from tools.view_totalseg import (  # noqa: E402
    bands_outside_rois,
    delete_override,
    load_overrides,
    manual_extents,
    overlay_rgba,
    roi_boxes,
    save_override,
    selection_to_extent,
    stone_bands,
)


class ViewTotalsegTests(unittest.TestCase):
    def test_stone_bands_combine_slices_and_notes(self):
        record = {
            "stone_slices_z": [[10, 12]],
            "slice_notes": [{"z_range": [30, 35], "status": "uncertain"}, {"z_range": [5, 6], "status": "stone"}],
        }
        self.assertEqual(stone_bands(record), [(5, 6, "stone"), (10, 12, "stones_slices"), (30, 35, "uncertain")])

    def test_roi_box_adds_margin_in_mm_and_clips(self):
        mask = np.zeros((100, 100, 100), dtype=np.uint8)
        mask[40:50, 45:55, 3:10] = 2  # kidney_right
        boxes = roi_boxes(mask, (1.0, 1.0, 2.0))
        start, stop = boxes["kidney_right"]
        # margin: 20.25 mm -> 21 voxels in x/y, 20 mm / 2 mm -> 10 voxels in z
        np.testing.assert_array_equal(start, [19, 24, 0])
        np.testing.assert_array_equal(stop, [70, 75, 19])
        self.assertNotIn("kidney_left", boxes)

    def test_bands_outside_rois(self):
        boxes = {"kidney_right": (np.array([0, 0, 50]), np.array([9, 9, 80]))}
        bands = [(10, 20, "stone"), (70, 90, "stones_slices")]
        self.assertEqual(bands_outside_rois(bands, boxes), [(10, 20, "stone")])

    def test_overlay_shows_only_selected_labels(self):
        labels = np.array([[0, 2], [3, 21]])
        kidneys = overlay_rgba(labels, "kidneys")
        self.assertEqual(kidneys[1, 1, 3], 0)  # bladder hidden
        self.assertGreater(kidneys[0, 1, 3], 0)
        self.assertGreater(overlay_rgba(labels, "kidneys + bladder")[1, 1, 3], 0)
        self.assertFalse(overlay_rgba(labels, "none").any())

    def test_selection_to_extent_combines_axial_and_coronal(self):
        shape = (100, 80, 60)
        # screen x is flipped: x in [10, 20] -> i in [79, 89]
        axial = (10.0, 20.0, 30.0, 40.0)    # x, y -> i, j
        coronal = (12.0, 25.0, 5.0, 15.0)   # x, y -> i, z
        low, high = selection_to_extent(axial, coronal, shape)
        np.testing.assert_array_equal(low, [74, 30, 5])
        np.testing.assert_array_equal(high, [89, 40, 15])
        self.assertIsNone(selection_to_extent(axial, None, shape))

    def test_manual_extent_replaces_totalsegmentator_side(self):
        mask = np.zeros((100, 100, 100), dtype=np.uint8)
        mask[40:42, 40:42, 40:42] = 2  # tiny wrong right kidney
        mask[60:70, 60:70, 60:70] = 3
        manual = {"kidney_right": (np.array([10, 10, 30]), np.array([30, 30, 50]))}
        boxes = roi_boxes(mask, (1.0, 1.0, 1.0), manual)
        np.testing.assert_array_equal(boxes["kidney_right"][0], [0, 0, 10])  # margin 21 in x/y, 20 in z
        np.testing.assert_array_equal(boxes["kidney_right"][1], [51, 51, 70])
        np.testing.assert_array_equal(boxes["kidney_left"][0], [39, 39, 40])  # unchanged side

    def test_override_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "roi_overrides.json"
            extent = (np.array([1, 2, 3]), np.array([4, 5, 6]))
            save_override(path, "Pac12", "kidney_left", extent, (10, 10, 10))
            loaded = manual_extents(load_overrides(path), "Pac12", (10, 10, 10))
            np.testing.assert_array_equal(loaded["kidney_left"][1], [4, 5, 6])
            with self.assertRaisesRegex(ValueError, "shape"):
                manual_extents(load_overrides(path), "Pac12", (10, 10, 11))
            self.assertTrue(delete_override(path, "Pac12", "kidney_left"))
            self.assertEqual(load_overrides(path), {})
            self.assertFalse(delete_override(path, "Pac12", "kidney_left"))


if __name__ == "__main__":
    unittest.main()
