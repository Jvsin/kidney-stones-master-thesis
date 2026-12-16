"""Tests of the Comet integration (src/training/comet_logger.py) - offline / with a fake REST API."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.comet_logger import flatten, sha256, verify_models  # noqa: E402

try:
    import comet_ml  # noqa: F401

    HAS_COMET = True
except ImportError:
    HAS_COMET = False


class _FakeExperiment:
    def __init__(self, assets):
        self.assets = assets

    def get_model_asset_list(self, name):
        return self.assets.get(name, [])


class _FakeApi:
    def __init__(self, assets):
        self.assets = assets

    def get_experiment_by_key(self, key):
        return _FakeExperiment(self.assets)


class CometHelpersTests(unittest.TestCase):
    def test_flatten(self):
        flat = flatten({"a": 1, "b": {"c": [1, 2], "d": {"e": "x"}}, "f": [[1, 2]]})
        self.assertEqual(flat, {"a": 1, "b/c": [1, 2], "b/d/e": "x", "f": "[[1, 2]]"})

    def test_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.bin"
            path.write_bytes(b"abc")
            self.assertEqual(sha256(path), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_verify_models(self):
        uploads = {"best": {"file": "best_model.pt", "local_size": 10}, "last": {"file": "last.pt", "local_size": 30}}
        ok = verify_models("k", uploads, lambda: _FakeApi({"best": [{"fileName": "best_model.pt", "fileSize": 10}],
                                                          "last": [{"fileName": "last.pt", "fileSize": 30}]}),
                           retries=1, wait_s=0)
        self.assertEqual(ok["status"], "verified")
        self.assertTrue(ok["models"]["last"]["verified"])
        bad = verify_models("k", uploads, lambda: _FakeApi({"best": [{"fileName": "best_model.pt", "fileSize": 9}]}),
                            retries=2, wait_s=0)
        self.assertEqual(bad["status"], "verification_failed")
        self.assertEqual(bad["missing_or_wrong_size"], ["best", "last"])

        def broken():
            raise RuntimeError("no internet")

        self.assertEqual(verify_models("k", uploads, broken, retries=1, wait_s=0)["status"], "verification_error")


@unittest.skipUnless(HAS_COMET, "comet_ml not installed")
class CometTrainingTests(unittest.TestCase):
    def test_offline_training_logs_and_resume_keeps_experiment(self):
        from tests.test_models_and_metrics import TrainerSmokeTests
        from src.training.trainer import Trainer, TrainConfig

        holder = TrainerSmokeTests("test_25d_overfit_mode")
        holder.setUp()
        try:
            cfg = TrainConfig(model="resunet3d", manifest=str(holder.manifest), out_dir=str(holder.out), run_name="c",
                              epochs=2, batch_size=2, samples_per_epoch=4, patch_size=[16, 16, 16], channels=[4, 8, 16],
                              num_workers=0, amp=False, val_every=1, comet=True, comet_offline=True)
            run = Path(Trainer(cfg).fit()["run_dir"])
            report = json.loads((run / "comet_upload.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "offline")
            self.assertEqual(report["models"]["best"]["file"], "best_model.pt")
            self.assertEqual(report["models"]["last"]["file"], "last.pt")
            self.assertEqual(report["models"]["last"]["sha256"], sha256(run / "checkpoints" / "last.pt"))
            self.assertTrue(list((run / "comet_offline").glob("*.zip")))
            key = json.loads((run / "comet_experiment.json").read_text(encoding="utf-8"))["experiment_key"]
            cfg.epochs, cfg.resume = 3, str(run / "checkpoints" / "last.pt")
            Trainer(cfg).fit()
            self.assertEqual(json.loads((run / "comet_experiment.json").read_text(encoding="utf-8"))["experiment_key"], key)
        finally:
            holder.tearDown()


if __name__ == "__main__":
    unittest.main()
