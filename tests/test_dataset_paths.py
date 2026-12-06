import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.dataset_paths import (  # noqa: E402
    portable_path,
    resolve_manifest_path,
    source_nifti_files,
)
from tools.split_chinese import discover_patients  # noqa: E402


class DatasetPathsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dataset = Path(self.temp.name)

    def touch(self, relative):
        path = self.dataset / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        return path

    def test_source_files_ignore_derived_directories(self):
        expected = [
            self.touch("part1/wd0000_ps_image.nii.gz"),
            self.touch("part1/wd0000_ps_mask.nii.gz"),
        ]
        self.touch("preprocessed_ras/train/wd0000_ps/wd0000_ps_image.nii.gz")
        self.touch("preprocessed_ras/train/wd0000_ps/wd0000_ps_mask.nii.gz")
        self.touch("preprocessed_roi/debug_nifti/wd0000_ps_L_img.nii.gz")

        self.assertEqual(source_nifti_files(self.dataset), sorted(expected))

    def test_discover_patients_works_next_to_preprocessed_data(self):
        self.touch("part1/wd0000_ps_image.nii.gz")
        self.touch("part1/wd0000_ps_mask.nii.gz")
        self.touch("preprocessed_ras/train/wd0000_ps/wd0000_ps_image.nii.gz")
        self.touch("preprocessed_ras/train/wd0000_ps/wd0000_ps_mask.nii.gz")
        self.touch("preprocessed_roi_sdt/debug_nifti/wd0000_ps_L_img.nii.gz")

        patients = discover_patients(self.dataset)

        self.assertEqual(
            patients,
            [
                {
                    "patient_id": "wd0000_ps",
                    "image": "part1/wd0000_ps_image.nii.gz",
                    "mask": "part1/wd0000_ps_mask.nii.gz",
                }
            ],
        )

    def test_portable_path_is_relative_posix(self):
        manifest_dir = self.dataset / "preprocessed_ras"
        manifest_dir.mkdir()
        self.assertEqual(portable_path(self.dataset, self.dataset), ".")
        self.assertEqual(portable_path(self.dataset, manifest_dir), "..")
        self.assertEqual(
            portable_path(self.dataset / "patient_splits.json", manifest_dir),
            "../patient_splits.json",
        )

    def test_resolve_accepts_relative_backslash_and_absolute_paths(self):
        base = self.dataset / "preprocessed_roi_sdt"
        self.assertEqual(
            resolve_manifest_path(base, "train/wd0000_ps_L_img.npy"),
            base / "train" / "wd0000_ps_L_img.npy",
        )
        self.assertEqual(
            resolve_manifest_path(base, "train\\wd0000_ps_L_img.npy"),
            base / "train" / "wd0000_ps_L_img.npy",
        )
        self.assertEqual(
            resolve_manifest_path(base, "../preprocessed_ras/manifest.json").resolve(),
            (self.dataset / "preprocessed_ras" / "manifest.json").resolve(),
        )
        absolute = (self.dataset / "x.json").resolve()
        self.assertEqual(resolve_manifest_path(base, str(absolute)), absolute)


if __name__ == "__main__":
    unittest.main()
