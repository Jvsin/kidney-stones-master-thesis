import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.preprocessing import PadInfo  # noqa: E402
from src.models import ResUNet3D, UNet3Plus25D  # noqa: E402
from src.training.inference import (  # noqa: E402
    predict_roi_25d_volume,
    predict_roi_3d_sliding_window,
    window_starts,
)
from src.training.losses import SegmentationLoss, SoftDiceLoss, consistency_kl_loss  # noqa: E402
from src.training.metrics import (  # noqa: E402
    VOXEL_VOLUME_MM3,
    aggregate_metrics,
    bootstrap_ci,
    compute_roi_metrics,
    size_category,
)


class PointwiseModel(nn.Module):
    """logits = [0, x_center] -> P(stone) = sigmoid(x) of the central channel, voxel-wise."""

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        c = x[:, :1] if x.shape[1] == 1 else x[:, 1:2]
        return torch.cat([torch.zeros_like(c), c + 0 * self.dummy], dim=1)


class ModelTests(unittest.TestCase):
    def test_resunet3d_shapes(self):
        model = ResUNet3D(channels=(4, 8, 16, 32, 48)).eval()
        with torch.no_grad():
            out = model(torch.randn(2, 1, 32, 32, 32))
        self.assertEqual(tuple(out.shape), (2, 2, 32, 32, 32))
        with self.assertRaises(ValueError):
            model(torch.randn(1, 1, 30, 32, 32))

    def test_resunet3d_default_width_and_residual_shortcut(self):
        model = ResUNet3D()
        self.assertEqual(model.channels, [24, 48, 96, 192, 320])
        self.assertEqual(len(model.encoders), 5)  # 4 levels + bottleneck
        self.assertIsInstance(model.encoders[1].shortcut[0], nn.Conv3d)
        self.assertEqual(model.encoders[1].shortcut[0].kernel_size, (1, 1, 1))

    def test_unet3plus_full_scale_and_non_square_input(self):
        model = UNet3Plus25D(base_channels=8, cat_channels=4).eval()
        self.assertEqual(model.filters, [8, 16, 32, 64, 128])
        self.assertEqual(model.up_channels, 20)
        self.assertEqual(len(model.branch_convs), 4 * 5)  # D4..D1, each from 5 scales
        with torch.no_grad():
            out = model(torch.randn(2, 3, 208, 192))
        self.assertEqual(tuple(out.shape), (2, 2, 208, 192))
        with self.assertRaises(ValueError):
            model(torch.randn(1, 3, 200, 192))

    def test_unet3plus_deep_supervision_and_batchnorm_variant(self):
        model = UNet3Plus25D(base_channels=8, cat_channels=4, norm="batch", act="relu", deep_supervision=True)
        outs = model.train()(torch.randn(2, 3, 32, 32))
        self.assertEqual(len(outs), 5)
        self.assertTrue(all(tuple(o.shape) == (2, 2, 32, 32) for o in outs))
        self.assertEqual(tuple(model.eval()(torch.randn(1, 3, 32, 32)).shape), (1, 2, 32, 32))


def _logits_from_probs(p):
    p = torch.as_tensor(p, dtype=torch.float32).clamp(1e-7, 1 - 1e-7)
    return torch.stack([torch.zeros_like(p), torch.log(p / (1 - p))])[None]  # (1, 2, N)


class LossTests(unittest.TestCase):
    def test_soft_dice_worked_example(self):
        # the 10-pixel example from the explanation: soft Dice = 5.2 / 7.3
        g = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 0, 0, 0]])
        logits = _logits_from_probs([0.0, 0.1, 0.2, 0.9, 0.8, 0.6, 0.3, 0.4, 0.0, 0.0])
        self.assertAlmostEqual(float(SoftDiceLoss()(logits, g)), 1 - 5.2 / 7.3, places=4)

    def test_dice_perfect_and_empty(self):
        g = torch.tensor([[0, 1, 1, 0]])
        self.assertLess(float(SoftDiceLoss()(_logits_from_probs([0, 1, 1, 0]), g)), 1e-5)
        # no stone and nothing predicted -> loss ~0 thanks to smoothing, not NaN
        empty = float(SoftDiceLoss()(_logits_from_probs([0, 0, 0, 0]), torch.zeros(1, 4, dtype=torch.long)))
        self.assertTrue(math.isfinite(empty) and empty < 0.5)

    def test_segmentation_loss_and_deep_supervision_list(self):
        loss_fn = SegmentationLoss()
        logits = torch.randn(2, 2, 8, 8, requires_grad=True)
        target = torch.randint(0, 2, (2, 8, 8))
        total, parts = loss_fn(logits, target)
        self.assertAlmostEqual(float(total.detach()), parts["ce"] + parts["dice"], places=5)
        total.backward()
        self.assertIsNotNone(logits.grad)
        total_ds, _ = loss_fn([logits, logits], target)
        self.assertAlmostEqual(float(total_ds.detach()), float(total.detach()), places=5)

    def test_consistency_kl(self):
        a = torch.randn(2, 2, 4, 4)
        self.assertAlmostEqual(float(consistency_kl_loss(a, a)), 0.0, places=6)
        b = torch.randn(2, 2, 4, 4)
        p, q = a.softmax(1), b.softmax(1)
        manual = (p * (p.log() - q.log())).sum(1).mean()
        self.assertAlmostEqual(float(consistency_kl_loss(a, b)), float(manual), places=5)
        self.assertGreater(float(consistency_kl_loss(a, b)), 0.0)


class InferenceTests(unittest.TestCase):
    def test_window_starts_cover_volume(self):
        for dim in (96, 97, 150, 263):
            starts = window_starts(dim, 96, 0.5)
            self.assertEqual(starts[0], 0)
            self.assertEqual(starts[-1], dim - 96)
            self.assertTrue(all(b - a <= 48 for a, b in zip(starts, starts[1:])))

    def test_3d_sliding_window_reconstructs_pointwise_prediction(self):
        rng = np.random.default_rng(0)
        orig = rng.normal(size=(10, 21, 27)).astype(np.float32)
        pad = PadInfo((10, 21, 27), ((3, 3), (0, 0), (2, 3)))  # dataset padding to (16, 21, 32)
        padded = np.pad(orig, pad.pad_width, constant_values=-5.0)
        prob = predict_roi_3d_sliding_window(
            PointwiseModel(), torch.from_numpy(padded)[None], patch_size=(16, 16, 16), overlap=0.5,
            amp=False, pad_info=pad,
        )
        self.assertEqual(prob.shape, orig.shape)
        np.testing.assert_allclose(prob, 1 / (1 + np.exp(-orig)), atol=1e-5)

    def test_3d_sliding_window_pads_volume_smaller_than_patch(self):
        vol = np.random.default_rng(1).normal(size=(8, 20, 20)).astype(np.float32)
        prob = predict_roi_3d_sliding_window(PointwiseModel(), vol, patch_size=(16, 16, 16), amp=False)
        np.testing.assert_allclose(prob, 1 / (1 + np.exp(-vol)), atol=1e-5)

    def test_25d_volume_prediction(self):
        orig = np.random.default_rng(2).normal(size=(7, 20, 30)).astype(np.float32)
        pad = PadInfo((7, 20, 30), ((0, 0), (6, 6), (1, 1)))
        padded = np.pad(orig, pad.pad_width)
        prob = predict_roi_25d_volume(PointwiseModel(), torch.from_numpy(padded), batch_size=3, amp=False,
                                      pad_info=pad)
        np.testing.assert_allclose(prob, 1 / (1 + np.exp(-orig)), atol=1e-5)


class MetricTests(unittest.TestCase):
    def test_voxel_and_object_metrics(self):
        gt = np.zeros((20, 20, 20), bool)
        gt[0:2, 0:5, 0:1] = True  # small stone: 10 voxels = 7.03 mm^3, missed
        gt[10:15, 10:20, 10:20] = True  # large stone: 500 voxels = 351.6 mm^3
        pred = np.zeros_like(gt)
        pred[10:15, 10:20, 10:15] = True  # half of the large stone: TP = 250
        pred[0:2, 18:20, 18:20] = True  # FP blob: 8 voxels
        r = compute_roi_metrics(pred, gt)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (250, 8, 260))
        self.assertAlmostEqual(r["dice"], 500 / (500 + 8 + 260))
        self.assertAlmostEqual(r["iou"], 250 / (250 + 8 + 260))
        self.assertAlmostEqual(r["precision"], 250 / 258)
        self.assertAlmostEqual(r["recall"], 250 / 510)
        self.assertEqual(r["size_category"], "large")
        self.assertAlmostEqual(r["largest_component_mm3"], 500 * VOXEL_VOLUME_MM3)
        self.assertEqual((r["n_gt_objects"], r["n_detected_objects"]), (2, 1))
        self.assertEqual((r["n_pred_objects"], r["n_fp_objects"]), (2, 1))
        self.assertEqual((r["gt_objects_small"], r["detected_objects_small"]), (1, 0))
        self.assertEqual((r["gt_objects_large"], r["detected_objects_large"]), (1, 1))

    def test_26_connectivity(self):
        # decision N1: voxels touching by a corner or an edge belong to ONE stone
        gt = np.zeros((5, 5, 5), bool)
        gt[0, 0, 0] = gt[1, 1, 1] = True  # corner contact
        gt[3, 3, 3] = gt[4, 4, 3] = True  # edge contact
        r = compute_roi_metrics(gt, gt)
        self.assertEqual(r["n_gt_objects"], 2)
        # a prediction that hits only the main part still detects the whole (diagonally joined) stone
        pred = np.zeros_like(gt)
        pred[1, 1, 1] = pred[4, 4, 3] = True
        r = compute_roi_metrics(pred, gt)
        self.assertEqual((r["n_detected_objects"], r["n_fp_objects"]), (2, 0))
        # separated by one empty voxel -> two objects
        far = np.zeros((5, 5, 5), bool)
        far[0, 0, 0] = far[2, 2, 2] = True
        self.assertEqual(compute_roi_metrics(far, far)["n_gt_objects"], 2)

    def test_size_category_boundaries(self):
        self.assertEqual(VOXEL_VOLUME_MM3, 0.703125)
        self.assertEqual(size_category(28.0), "small")
        self.assertEqual(size_category(28.01), "medium")
        self.assertEqual(size_category(315.0), "medium")
        self.assertEqual(size_category(315.01), "large")

    def test_healthy_rois_and_aggregation(self):
        shape = (8, 8, 8)
        gt_pos = np.zeros(shape, bool)
        gt_pos[2:4, 2:4, 2:4] = True
        healthy_clean = compute_roi_metrics(np.zeros(shape), np.zeros(shape))
        fp_pred = np.zeros(shape, bool)
        fp_pred[0, 0, 0] = fp_pred[7, 7, 7] = True
        healthy_fp = compute_roi_metrics(fp_pred, np.zeros(shape))
        perfect = compute_roi_metrics(gt_pos, gt_pos)
        missed = compute_roi_metrics(np.zeros(shape), gt_pos)
        self.assertTrue(math.isnan(healthy_clean["dice"]))
        self.assertEqual(missed["precision"], 0.0)
        s = aggregate_metrics([healthy_clean, healthy_fp, perfect, missed], ci=True, n_resamples=200)
        self.assertEqual((s["n_positive_rois"], s["n_healthy_rois"]), (2, 2))
        self.assertAlmostEqual(s["voxel_positive_mean"]["dice"]["mean"], 0.5)
        self.assertAlmostEqual(s["voxel_global"]["dice"]["value"], 16 / (16 + 2 + 8))
        self.assertEqual(s["objects"]["fp_on_healthy_rois"], 2)
        self.assertAlmostEqual(s["objects"]["healthy_roi_specificity"], 0.5)
        self.assertAlmostEqual(s["objects"]["object_recall"], 0.5)
        self.assertEqual(s["size_strata"]["small"]["n_rois"], 2)  # 8 voxels = 5.6 mm^3
        json.dumps(s, allow_nan=True)

    def test_cluster_bootstrap_keeps_patients_together(self):
        rng = np.random.default_rng(0)
        single = rng.random(30)
        # every patient has two identical kidneys: patient-level bootstrap must give exactly the CI of
        # one kidney per patient, while the plain ROI bootstrap pretends there are 60 independent cases
        doubled = np.repeat(single, 2)
        pids = np.repeat([f"p{i:02d}" for i in range(30)], 2)  # zero-padded: sorted order = input order
        ref = bootstrap_ci(single, n_resamples=500, seed=1)
        clustered = bootstrap_ci(doubled, n_resamples=500, seed=1, groups=pids)
        plain = bootstrap_ci(doubled, n_resamples=500, seed=1)
        self.assertAlmostEqual(clustered["ci_low"], ref["ci_low"])
        self.assertAlmostEqual(clustered["ci_high"], ref["ci_high"])
        self.assertEqual((clustered["n"], clustered["n_groups"]), (60, 30))
        self.assertLess(plain["ci_high"] - plain["ci_low"], clustered["ci_high"] - clustered["ci_low"])
        self.assertAlmostEqual(clustered["mean"], plain["mean"])

    def test_aggregate_uses_patient_bootstrap(self):
        gt = np.zeros((6, 6, 6), bool)
        gt[2:4, 2:4, 2:4] = True
        rows = []
        for i in range(6):
            pred = gt.copy()
            pred[2, 2, 2] = i % 2 == 0
            for side in ("L", "R"):
                rows.append({"patient_id": f"p{i}", "side": side, **compute_roi_metrics(pred, gt)})
        summary = aggregate_metrics(rows, ci=True, n_resamples=100)
        self.assertEqual((summary["bootstrap_unit"], summary["n_patients"]), ("patient", 6))
        self.assertEqual(summary["voxel_positive_mean"]["dice"]["n_groups"], 6)

    def test_bootstrap_ci(self):
        values = [0.2, 0.4, 0.6, 0.8, float("nan")]
        ci = bootstrap_ci(values, n_resamples=500, seed=42)
        self.assertEqual(ci["n"], 4)
        self.assertAlmostEqual(ci["mean"], 0.5)
        self.assertLessEqual(ci["ci_low"], 0.5)
        self.assertGreaterEqual(ci["ci_high"], 0.5)
        self.assertEqual(ci, bootstrap_ci(values, n_resamples=500, seed=42))


def _write_roi(root, split, pid, side, image_xyz, mask_xyz):
    (root / split).mkdir(parents=True, exist_ok=True)
    img_rel, msk_rel = f"{split}/{pid}_{side}_img.npy", f"{split}/{pid}_{side}_mask.npy"
    np.save(root / img_rel, image_xyz.astype(np.int16))
    np.save(root / msk_rel, mask_xyz.astype(np.uint8))
    return {"split": split, "patient_id": pid, "side": side, "image_npy": img_rel, "mask_npy": msk_rel,
            "roi_shape": list(image_xyz.shape), "has_stone": bool((mask_xyz == 1).any()),
            "stone_voxels_in_roi": int((mask_xyz == 1).sum())}


class TrainerSmokeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        rois = []
        for split, pids in (("train", ("p0", "p1")), ("val", ("p2",))):
            for pid in pids:
                img = rng.integers(-150, 100, size=(36, 34, 20))
                msk = np.full(img.shape, 2, np.uint8)
                msk[15:19, 14:18, 8:11] = 1
                img[msk == 1] = 900
                rois.append(_write_roi(root, split, pid, "L", img, msk))
                rois.append(_write_roi(root, split, pid, "R", rng.integers(-150, 100, size=(36, 34, 20)),
                                       np.zeros((36, 34, 20))))
        self.manifest = root / "manifest.json"
        self.manifest.write_text(json.dumps({"target_spacing_mm": [0.75, 0.75, 1.25], "rois": rois}))
        self.out = root / "runs"

    def tearDown(self):
        self.tmp.cleanup()

    def test_3d_training_checkpoints_and_evaluate_script(self):
        from scripts.evaluate import main as evaluate_main
        from src.training.trainer import Trainer, TrainConfig

        cfg = TrainConfig(model="resunet3d", manifest=str(self.manifest), out_dir=str(self.out), run_name="r3d",
                          epochs=2, batch_size=2, samples_per_epoch=4, patch_size=[16, 16, 16],
                          channels=[4, 8, 16], num_workers=0, amp=False, grad_accum_steps=2)
        result = Trainer(cfg).fit()
        run = Path(result["run_dir"])
        for name in ("config.json", "history.csv", "env.txt", "checkpoints/best_loss.pt", "checkpoints/best_dicef1.pt",
                     "checkpoints/last.pt"):
            self.assertTrue((run / name).exists(), name)
        self.assertEqual(len((run / "history.csv").read_text().strip().splitlines()), 3)
        self.assertIn("git_commit", (run / "env.txt").read_text(encoding="utf-8"))

        summary = evaluate_main(["--checkpoint", str(run / "checkpoints" / "best_loss.pt"), "--split", "val",
                                 "--n-resamples", "50"])
        self.assertEqual(summary["n_rois"], 2)
        from scripts.evaluate import dataset_tag
        out = run / "eval" / f"{dataset_tag(self.manifest)}_val_best_loss"
        self.assertEqual(summary["dataset"], summary["trained_on"])
        with self.assertRaises(SystemExit):  # 'all' on the training manifest would include train
            evaluate_main(["--checkpoint", str(run / "checkpoints" / "best_loss.pt"), "--split", "all", "--n-resamples", "10"])
        self.assertTrue((out / "summary.json").exists() and (out / "per_roi_metrics.csv").exists())
        self.assertIn("ci_low", json.loads((out / "summary.json").read_text())["voxel_positive_mean"]["dice"])
        self.assertIn("object_f1", summary["objects"])
        self.assertEqual(summary["checkpoint_kind"], "full")

    def test_25d_overfit_mode(self):
        from src.training.trainer import Trainer, TrainConfig

        cfg = TrainConfig(model="unet3plus25d", manifest=str(self.manifest), out_dir=str(self.out), run_name="o25",
                          epochs=3, batch_size=2, crop_size=[32, 32], base_channels=4, cat_channels=4,
                          num_workers=0, amp=False, overfit_batches=2, lr=1e-3)
        result = Trainer(cfg).fit()
        self.assertGreaterEqual(result["best_epoch"], 0)
        self.assertIn("overfit_dice", (Path(result["run_dir"]) / "history.csv").read_text())

    def test_dataset_tag_and_split_all(self):
        from scripts.evaluate import dataset_tag
        from src.data.preprocessing import get_split_records, load_manifest

        self.assertEqual(dataset_tag("datasets/chinese/preprocessed_roi_sdt/manifest.json"), "chinese")
        self.assertEqual(dataset_tag("datasets/barlicki/06_zbior_koncowy/main/manifest.json"), "barlicki-main")
        self.assertEqual(dataset_tag("datasets/barlicki/06_zbior_koncowy/test_extra/manifest.json"),
                         "barlicki-test_extra")
        manifest = load_manifest(self.manifest)
        self.assertEqual(len(get_split_records(manifest, "all")), len(manifest["rois"]))

    def test_two_best_checkpoints_and_early_stopping(self):
        import csv
        import torch
        from src.training.trainer import Trainer, TrainConfig, dice_f1

        cfg = TrainConfig(model="resunet3d", manifest=str(self.manifest), out_dir=str(self.out), run_name="two_best",
                          epochs=4, batch_size=2, samples_per_epoch=4, patch_size=[16, 16, 16], channels=[4, 8, 16],
                          num_workers=0, amp=False, val_every=1, early_stopping_patience=0)
        result = Trainer(cfg).fit()
        run = Path(result["run_dir"])
        rows = list(csv.DictReader((run / "history.csv").open()))
        losses = [float(r["val_loss"]) for r in rows]
        scores = [float(r["val_dice_f1"]) for r in rows]
        for r in rows:  # val_dice_f1 = (val_dice + object F1) / 2
            self.assertAlmostEqual(float(r["val_dice_f1"]), dice_f1(float(r["val_dice"]), float(r["val_object_f1"])))
        self.assertEqual(result["best"]["best_loss"]["epoch"], losses.index(min(losses)))
        self.assertEqual(result["best"]["best_dicef1"]["epoch"], scores.index(max(scores)))
        for name, epochs in (("best_loss", losses.index(min(losses))), ("best_dicef1", scores.index(max(scores)))):
            self.assertEqual(torch.load(run / "checkpoints" / f"{name}.pt", weights_only=True)["epoch"], epochs)
        self.assertAlmostEqual(dice_f1(float("nan"), 0.5), 0.25)

        # early stopping: only when NO criterion improves for `patience` validation rounds
        cfg2 = TrainConfig(model="resunet3d", manifest=str(self.manifest), out_dir=str(self.out), run_name="es",
                           epochs=30, batch_size=2, samples_per_epoch=2, patch_size=[16, 16, 16], channels=[4, 8, 16],
                           num_workers=0, amp=False, val_every=1, early_stopping_patience=2, lr=0.0,
                           scheduler="none")  # frozen weights
        rows2 = list(csv.DictReader((Path(Trainer(cfg2).fit()["run_dir"]) / "history.csv").open()))
        self.assertEqual(len(rows2), 3)  # frozen -> best at epoch 0, then 2 rounds without improvement -> stop

    def test_unregistered_variant_is_rejected(self):
        from src.training.trainer import get_variant

        with self.assertRaises(ValueError):
            get_variant("Z")


if __name__ == "__main__":
    unittest.main()
