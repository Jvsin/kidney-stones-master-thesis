"""Tests of the augmentation variants B, C, D (src/training/augmentations.py)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.augmentations import (  # noqa: E402
    BUCKET_OP_RANGES,
    BUCKET_OPS,
    GIN,
    N_BINS,
    BucketAugmenter,
    ClassicAugConfig,
    ClassicAugmenter,
    GinIpaAugmenter,
    GinIpaConfig,
    apply_bucket_ops,
    pseudo_correlation_map,
    simulate_thick_slices,
    spatial_transform,
)


def _gen(seed: int = 0) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def _batch_3d(b: int = 2, s: int = 24):
    images = torch.rand(b, 1, s, s, s) * 0.2
    masks = torch.zeros(b, s, s, s, dtype=torch.long)
    masks[:, 10:14, 10:14, 10:14] = 1
    images[masks.unsqueeze(1).bool()] = 0.9
    return images, masks


def _batch_25d(b: int = 3, s: int = 32):
    images = torch.rand(b, 3, s, s) * 0.2
    masks = torch.zeros(b, s, s, dtype=torch.long)
    masks[:, 12:16, 12:16] = 1
    images[:, :, 12:16, 12:16] = 0.9
    return images, masks


ALL_ON = ClassicAugConfig(p_flip=1, p_affine=1, p_elastic=1, p_brightness=1, p_contrast=1, p_gamma=1,
                          p_noise=1, p_blur=1, p_lowres=1)


class ClassicTests(unittest.TestCase):
    def test_shapes_dtypes_and_binary_mask(self):
        for images, masks in (_batch_3d(), _batch_25d()):
            out, out_mask = ClassicAugmenter(ALL_ON)(images, masks, _gen())
            self.assertEqual(out.shape, images.shape)
            self.assertEqual(out_mask.shape, masks.shape)
            self.assertEqual(out_mask.dtype, masks.dtype)
            self.assertTrue(set(out_mask.unique().tolist()) <= {0, 1})
            self.assertTrue(torch.isfinite(out).all())

    def test_all_off_is_identity(self):
        off = ClassicAugConfig(p_flip=0, p_affine=0, p_elastic=0, p_brightness=0, p_contrast=0, p_gamma=0,
                               p_noise=0, p_blur=0, p_lowres=0)
        images, masks = _batch_3d()
        out, out_mask = ClassicAugmenter(off)(images, masks, _gen())
        self.assertTrue(torch.equal(out, images) and torch.equal(out_mask, masks))

    def test_deterministic_for_seed(self):
        images, masks = _batch_25d()
        a = ClassicAugmenter(ALL_ON)(images, masks, _gen(3))
        b = ClassicAugmenter(ALL_ON)(images, masks, _gen(3))
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))

    def test_flip_is_exact(self):
        cfg = ClassicAugConfig(p_flip=1, p_affine=0, p_elastic=0, p_brightness=0, p_contrast=0, p_gamma=0,
                               p_noise=0, p_blur=0)
        images, masks = _batch_3d()
        out, out_mask = ClassicAugmenter(cfg)(images, masks, _gen())
        self.assertTrue(torch.equal(out, images.flip(-1)) and torch.equal(out_mask, masks.flip(-1)))

    def test_identity_transform_keeps_values(self):
        images, masks = _batch_3d()
        out, out_mask = spatial_transform(images, masks, torch.ones(2, dtype=torch.bool))
        self.assertTrue(torch.allclose(out, images, atol=1e-5))
        self.assertTrue(torch.equal(out_mask, masks))

    def test_tiny_stone_is_never_lost(self):
        images = torch.zeros(4, 1, 16, 16, 16)
        masks = torch.zeros(4, 16, 16, 16, dtype=torch.long)
        masks[:, 15, 15, 15] = 1  # 1 voxel in a corner - large zoom/rotation would remove it
        cfg = ClassicAugConfig(p_flip=0, p_affine=1, rotation_deg=45, scale=(1.8, 2.0), p_elastic=0)
        _, out_mask = ClassicAugmenter(cfg)(images, masks, _gen())
        self.assertTrue(out_mask.flatten(1).any(1).all())

    def test_thick_slices_25d_weights(self):
        x = torch.zeros(1, 3, 4, 4)
        x[:, 1] = 1.0
        out = simulate_thick_slices(x, torch.tensor([2.0]), torch.tensor([True]))
        self.assertAlmostEqual(float(out[0, 1, 0, 0]), 0.5, places=6)  # 1/f
        self.assertAlmostEqual(float(out[0, 0, 0, 0]), 0.25, places=6)  # (f-1)/(2f)


class GinIpaTests(unittest.TestCase):
    def test_gin_preserves_frobenius_norm_and_shape(self):
        for images, _ in (_batch_3d(), _batch_25d()):
            out = GIN()(images, _gen())
            self.assertEqual(out.shape, images.shape)
            flat = images.flatten(1)
            mean, std = flat.mean(1, keepdim=True), flat.std(1, keepdim=True)
            n_in = ((flat - mean) / std).norm(dim=1)  # GIN works on the standardised image
            n_out = ((out.flatten(1) - mean) / std).norm(dim=1)
            self.assertTrue(torch.allclose(n_in, n_out, rtol=1e-4))  # Art. 15 Eq. 4

    def test_gin_kernel1_is_not_degenerate_on_nonnegative_input(self):
        # Without per-sample centring a bias-free GIN maps x >= 0 to exactly +-x (regression test).
        x = torch.rand(32, 1, 8, 8, 8) * 0.3
        out = GIN(GinIpaConfig(kernel_sizes=(1,)))(x, _gen())
        a = x.flatten(1) - x.flatten(1).mean(1, keepdim=True)
        b = out.flatten(1) - out.flatten(1).mean(1, keepdim=True)
        corr = ((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))).abs()
        self.assertGreater(float((corr < 0.99).float().mean()), 0.1)

    def test_gin_same_network_for_all_slices_of_a_sample(self):
        images = torch.rand(2, 1, 16, 16).repeat(1, 3, 1, 1)  # 3 identical slices
        out = GIN()(images, _gen())
        self.assertTrue(torch.allclose(out[:, 0], out[:, 1]) and torch.allclose(out[:, 1], out[:, 2]))

    def test_pseudo_correlation_map_range_and_smoothness(self):
        b = pseudo_correlation_map(2, (64, 64), 0.25, _gen(), torch.device("cpu"))
        self.assertEqual(tuple(b.shape), (2, 1, 64, 64))
        self.assertGreaterEqual(float(b.min()), 0.0)
        self.assertLessEqual(float(b.max()), 1.0)
        self.assertLess(float((b[..., 1:] - b[..., :-1]).abs().max()), 0.1)  # low spatial frequency
        b3 = pseudo_correlation_map(1, (16, 24, 24), 0.25, _gen(), torch.device("cpu"))
        self.assertEqual(tuple(b3.shape), (1, 1, 16, 24, 24))

    def test_ipa_views_are_complementary(self):
        images, masks = _batch_25d()
        aug = GinIpaAugmenter(GinIpaConfig())
        v = aug.views(images, _gen())
        self.assertTrue(torch.allclose(v["t1"] + v["t2"], v["g1"] + v["g2"], atol=1e-5))  # Eq. 6 + swap
        (t1, t2), out_mask = aug(images, masks, _gen())
        self.assertEqual(t1.shape, images.shape)
        self.assertTrue(torch.equal(out_mask, masks))  # no geometry without B


class BucketTests(unittest.TestCase):
    def test_bucket_range_profiles(self):
        from src.training.augmentations import BUCKET_RANGE_PROFILES
        small, art8 = BUCKET_RANGE_PROFILES["small_objects"], BUCKET_RANGE_PROFILES["art8"]
        self.assertEqual(art8["gaussian_noise"], (0.1, 0.3))  # Art. 8 Tab. I
        changed = {k for k in art8 if small[k] != art8[k]}
        self.assertEqual(changed, {"gaussian_noise", "smoothing"})
        for name, mag in BucketAugmenter(10, 5, seed=3, ranges="art8").buckets[0]:
            rng = art8[name]
            self.assertTrue(rng is None or rng[0] - 1e-6 <= mag <= rng[1] + 1e-6)
        with self.assertRaises(ValueError):
            BucketAugmenter(ranges="nope")

    def test_sharpening_does_not_blur_small_stone(self):
        # RandGaussianSharpen (sigma1 0.5-1): a 3-voxel-wide stone stays the brightest structure (D14)
        images = torch.full((2, 1, 16, 16, 16), 0.2)
        masks = torch.zeros(2, 16, 16, 16, dtype=torch.long)
        masks[:, 7:10, 7:10, 7:10] = 1
        images[masks.unsqueeze(1).bool()] = 0.8
        out, _ = apply_bucket_ops(images, masks, [("sharpening", 30.0)], _gen())
        stone = masks.unsqueeze(1).bool()
        for i in range(2):
            self.assertGreater(float(out[i][stone[i]].mean() - out[i][~stone[i]].mean()), 0.5)

    def test_bucket_initialisation(self):
        aug = BucketAugmenter(10, 5, seed=1)
        self.assertEqual(len(aug.buckets), 10)
        for bucket in aug.buckets:
            names = [n for n, _ in bucket]
            self.assertEqual(len(set(names)), 5)
            for name, mag in bucket:
                rng = BUCKET_OP_RANGES[name]
                if rng is not None:
                    self.assertTrue(np.isclose(np.linspace(*rng, N_BINS), mag, atol=1e-5).any())

    def test_q_update_follows_algorithm_1(self):
        aug = BucketAugmenter(3, 2, seed=0)
        aug.current = 0
        self.assertEqual(aug.update(0.9)["reward"], 1)  # 0.9 < 1000
        self.assertEqual((aug.q, aug.current), ([1, 0, 0], 0))
        self.assertEqual(aug.update(0.95)["reward"], -1)  # worse -> next bucket
        self.assertEqual((aug.q, aug.current), ([0, 0, 0], 1))
        self.assertEqual(aug.update(0.95)["reward"], 0)  # unchanged -> stay, Q += 1
        self.assertEqual((aug.q, aug.current), ([0, 1, 0], 1))
        state = json.loads(json.dumps(aug.state_dict()))
        other = BucketAugmenter(3, 2, seed=5)
        other.load_state_dict(state)
        self.assertEqual((other.q, other.current, other.buckets), (aug.q, aug.current, aug.buckets))

    def test_every_operation_runs(self):
        for images, masks in (_batch_3d(), _batch_25d()):
            for name in BUCKET_OPS:
                rng = BUCKET_OP_RANGES[name]
                mag = 0.0 if rng is None else rng[1]
                out, out_mask = apply_bucket_ops(images, masks, [(name, mag)], _gen())
                self.assertEqual(out.shape, images.shape, name)
                self.assertTrue(torch.isfinite(out).all(), name)
                self.assertTrue(out_mask.flatten(1).any(1).all(), name)
            out, _ = apply_bucket_ops(images, masks, [("identity", 0.0)], _gen())
            self.assertTrue(torch.equal(out, images))


class TrainerVariantTests(unittest.TestCase):
    def test_variants_b_c_d_train(self):
        from tests.test_models_and_metrics import TrainerSmokeTests
        from src.training.trainer import Trainer, TrainConfig

        holder = TrainerSmokeTests("test_25d_overfit_mode")
        holder.setUp()
        try:
            for model, extra in (("resunet3d", dict(patch_size=[16, 16, 16], channels=[4, 8, 16], samples_per_epoch=4)),
                                 ("unet3plus25d", dict(crop_size=[32, 32], base_channels=4, cat_channels=4))):
                for variant in ("B", "C", "D"):
                    cfg = TrainConfig(model=model, variant=variant, manifest=str(holder.manifest),
                                      out_dir=str(holder.out), run_name=f"{model}_{variant}", epochs=2, batch_size=2, val_every=1,
                                      num_workers=0, amp=False, **extra)
                    result = Trainer(cfg).fit()
                    run = Path(result["run_dir"])
                    history = (run / "history.csv").read_text()
                    self.assertIn("val_loss", history)
                    config = json.loads((run / "config.json").read_text())
                    if variant == "C":
                        self.assertEqual(config["consistency_weight_used"], 10.0)
                    if variant == "D":
                        state = json.loads((run / "bucket_augment.json").read_text())
                        self.assertEqual(len(state["history"]), 2)
        finally:
            holder.tearDown()


if __name__ == "__main__":
    unittest.main()
