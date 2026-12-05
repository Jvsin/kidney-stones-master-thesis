import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.view_totalseg import bands_outside_rois, overlay_rgba, roi_boxes, stone_bands  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
