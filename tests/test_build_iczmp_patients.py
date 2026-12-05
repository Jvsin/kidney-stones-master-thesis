import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing import build_iczmp_patients as b  # noqa: E402


def ras_entry(pid, md5, stones=(), interpolated=(), depth=10):
    return {
        "patient_id": pid,
        "image": f"{pid}\\{pid}_image.nii.gz",
        "shape": [4, 4, depth],
        "spacing_mm": [1.0, 1.0, 1.0],
        "series_description": "Vol",
        "series_fingerprints": {"1": md5},
        "interpolated_slices": list(interpolated),
        "z_index_to_instance_number": [None if z in interpolated else depth - z for z in range(depth)],
        "stone_slices": [{"z_index": z} for z in stones],
    }


class BuildIczmpPatientsTests(unittest.TestCase):
    def test_to_ranges_and_bridging(self):
        self.assertEqual(b.to_ranges([7, 1, 2, 3]), [[1, 3], [7, 7]])
        self.assertEqual(b.bridge_interpolated([1, 3, 6], [2, 4]), [1, 2, 3, 6])

    def test_instance_range_maps_to_ras_z(self):
        z_to_instance = [5, 4, 3, 2, 1]  # instance numbers decrease towards the head
        self.assertEqual(b.instance_range_to_z((1, 2), z_to_instance), [3, 4])
        with self.assertRaisesRegex(ValueError, "not in volume"):
            b.instance_range_to_z((1, 9), z_to_instance)

    def test_note_numbering(self):
        z_to_instance = [5, 4, 3, 2, 1]
        self.assertEqual(b.note_to_z({"slices": (1, 2), "numbering": "instance"}, z_to_instance), [3, 4])
        self.assertEqual(b.note_to_z({"slices": (1, 2), "numbering": "z_from_feet"}, z_to_instance), [1, 2])
        with self.assertRaisesRegex(ValueError, "outside volume"):
            b.note_to_z({"slices": (3, 9), "numbering": "z_from_feet"}, z_to_instance)

    def test_build_merges_duplicates_and_excludes_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            (source / "preprocessed_ras").mkdir()
            manifest = {
                "patients": [
                    ras_entry("Pac1", "same", stones=(2, 3)),
                    ras_entry("Pac2", "same", stones=(3, 4)),
                    ras_entry("Pac3", "other", stones=(1, 3), interpolated=(2,)),
                ]
            }
            (source / "preprocessed_ras" / "manifest.json").write_text(json.dumps(manifest))
            (source / "original_dicoms" / "Pac1").mkdir(parents=True)
            (source / "original_dicoms" / "Pac1" / "info.txt").write_text("opis 1", encoding="utf-8")
            (source / "original_dicoms" / "Pac2").mkdir()
            (source / "original_dicoms" / "Pac2" / "info.txt").write_text("opis 2", encoding="utf-8")
            notes = {"Pac1": [{"slices": (6, 7), "status": "stone", "numbering": "instance"}],
                     "Pac3": [{"slices": (8, 9), "status": "stone", "numbering": "z_from_feet"}]}
            with mock.patch.object(b, "DUPLICATES", {"Pac1": "Pac2"}), \
                    mock.patch.object(b, "SLICE_NOTES", notes), \
                    mock.patch.object(b, "PENDING_DECISIONS", {}),                     mock.patch.object(b, "HARD_EXAMPLES", {"Pac3": "contrast"}):
                result, descriptions = b.build(source)

        patients = {p["patient_id"]: p for p in result["splits"]["test"]}
        self.assertEqual(sorted(patients), ["Pac2", "Pac3"])
        self.assertEqual(result["excluded_patients"][0]["duplicate_of"], "Pac2")
        self.assertEqual(patients["Pac2"]["stone_slices_z"], [[2, 4]])
        self.assertEqual(patients["Pac2"]["slice_notes"][0]["z_range"], [3, 4])
        self.assertEqual(patients["Pac3"]["stone_slices_z"], [[1, 3]])
        self.assertEqual(patients["Pac3"]["slice_notes"][0]["z_range"], [8, 9])
        self.assertEqual(patients["Pac3"]["stone_slices_z_interpolated_added"], 1)
        self.assertTrue(all(p["split"] == "test" for p in patients.values()))
        self.assertEqual(patients["Pac3"]["hard_example"], "contrast")
        self.assertNotIn("hard_example", patients["Pac2"])
        self.assertEqual(result["summary"]["test"]["hard_examples"], ["Pac3"])
        self.assertIn("opis 1", descriptions)
        self.assertIn("opis 2", descriptions)

    def test_build_requires_raw_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Raw patient folders not found"):
                b.build(Path(tmp))

    def test_build_rejects_non_identical_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            (source / "preprocessed_ras").mkdir()
            (source / "original_dicoms").mkdir()
            manifest = {"patients": [ras_entry("Pac1", "a"), ras_entry("Pac2", "b")]}
            (source / "preprocessed_ras" / "manifest.json").write_text(json.dumps(manifest))
            with mock.patch.object(b, "DUPLICATES", {"Pac1": "Pac2"}):
                with self.assertRaisesRegex(ValueError, "share no DICOM series"):
                    b.build(source)


if __name__ == "__main__":
    unittest.main()
