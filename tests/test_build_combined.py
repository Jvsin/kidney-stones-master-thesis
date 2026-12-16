"""Tests of tools/build_combined.py and the combined part of scripts/run_plan.py."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.build_combined import build  # noqa: E402


def _dataset(root: Path, rel: str, patients: dict[str, str]) -> str:
    """Minimal manifest with one ROI per patient; returns the manifest path relative to root."""
    base = root / rel
    rois = []
    for pid, split in patients.items():
        (base / split).mkdir(parents=True, exist_ok=True)
        for kind in ("img", "mask"):
            np.save(base / split / f"{pid}_L_{kind}.npy", np.zeros((4, 4, 4), np.int16))
        rois.append({"split": split, "patient_id": pid, "side": "L", "image_npy": f"{split}/{pid}_L_img.npy",
                     "mask_npy": f"{split}/{pid}_L_mask.npy", "roi_shape": [4, 4, 4], "has_stone": False,
                     "stone_voxels_in_roi": 0})
    (base / "manifest.json").write_text(json.dumps({"target_spacing_mm": [0.75, 0.75, 1.25], "rois": rois}))
    return f"{rel}/manifest.json"


class BuildCombinedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_union_of_splits_with_links(self):
        a = _dataset(self.root, "a", {"a1": "train", "a2": "val", "a3": "test"})
        b = _dataset(self.root, "b", {"b1": "train", "b2": "train", "b3": "test"})
        out = self.root / "combined"
        result = build(self.root, out, {"a": a, "b": b})
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual({s: v["patients"] for s, v in result["summary"].items()}, {"train": 3, "val": 1, "test": 2})
        self.assertEqual({r["source"] for r in manifest["rois"]}, {"a", "b"})
        for r in manifest["rois"]:  # every record points to <split>/<file> and the file is the same inode
            self.assertTrue(r["image_npy"].startswith(r["split"] + "/"))
            self.assertTrue(os.path.samefile(out / r["image_npy"], self.root / ("a" if r["source"] == "a" else "b")
                                             / r["image_npy"]))
        # idempotent + check mode
        self.assertEqual(build(self.root, out, {"a": a, "b": b})["actions"], {"exists": 6 * 2})
        self.assertEqual(build(self.root, out, {"a": a, "b": b}, check_only=True)["actions"], {"ok": 12})

    def test_patient_in_two_splits_is_rejected(self):
        a = _dataset(self.root, "a", {"p1": "train"})
        b = _dataset(self.root, "b", {"p1": "test"})  # same id, different split -> leakage guard
        with self.assertRaises(ValueError):
            build(self.root, self.root / "combined", {"a": a, "b": b})


class RunPlanCombinedTests(unittest.TestCase):
    def test_plan_order_and_evaluations(self):
        from scripts.run_plan import MANIFESTS, SOURCES, TEST_EXTRA, evaluations, other

        self.assertEqual(SOURCES, ("chinese", "barlicki", "combined"))  # combined at the end
        self.assertIsNone(other("combined"))
        pairs = evaluations("combined")
        self.assertEqual([split for _, split in pairs], ["test"] * 4)  # test data only
        self.assertEqual([m for m, _ in pairs], [MANIFESTS["combined"], MANIFESTS["chinese"], MANIFESTS["barlicki"],
                                                 TEST_EXTRA])


if __name__ == "__main__":
    unittest.main()
