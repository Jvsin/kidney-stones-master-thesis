import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
except ImportError:  # main .venv has no torch
    torch = None


def _write_roi(root: Path, split: str, pid: str, side: str, image_xyz, mask_xyz) -> dict:
    (root / split).mkdir(parents=True, exist_ok=True)
    img_rel, msk_rel = f"{split}/{pid}_{side}_img.npy", f"{split}/{pid}_{side}_mask.npy"
    np.save(root / img_rel, image_xyz.astype(np.int16))
    np.save(root / msk_rel, mask_xyz.astype(np.uint8))
    return {
        "split": split, "patient_id": pid, "side": side,
        "image_npy": img_rel, "mask_npy": msk_rel, "roi_shape": list(image_xyz.shape),
        "has_stone": bool((mask_xyz == 1).any()), "stone_voxels_in_roi": int((mask_xyz == 1).sum()),
    }


@unittest.skipIf(torch is None, "torch not installed")
class DatasetTests(unittest.TestCase):
    def setUp(self):
        from src.data.preprocessing import PadInfo  # noqa: F401

        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        # positive ROI (X, Y, Z) = (40, 30, 20): smaller than the patch -> padding needed
        img = rng.integers(-300, 300, size=(40, 30, 20))
        msk = np.full((40, 30, 20), 2, np.uint8)
        msk[30:33, 5:7, 3:5] = 1  # stone near a corner, slices z=3,4
        img[msk == 1] = 900
        # large positive ROI: XY > crop -> cropping in 2.5D
        big_img = rng.integers(-300, 300, size=(60, 50, 12))
        big_msk = np.zeros((60, 50, 12), np.uint8)
        big_msk[55, 45, 6] = 1
        rois = [
            _write_roi(root, "train", "p0", "L", img, msk),
            _write_roi(root, "train", "p0", "R", rng.integers(-300, 300, size=(40, 30, 20)), np.zeros((40, 30, 20))),
            _write_roi(root, "train", "p2", "L", big_img, big_msk),
            _write_roi(root, "val", "p1", "L", img, msk),
        ]
        self.manifest = root / "manifest.json"
        self.manifest.write_text(json.dumps({"target_spacing_mm": [0.75, 0.75, 1.25], "rois": rois}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_3d_train_patch_shapes_and_stone_always_in_fg_patch(self):
        from src.data.dataset_3d import KidneyStone3DTrainDataset

        torch.manual_seed(0)
        ds = KidneyStone3DTrainDataset(self.manifest, patch_size=(16, 16, 16), samples_per_epoch=200,
                                       fg_prob=0.5, jitter=7)
        self.assertEqual(len(ds), 200)
        n_fg = 0
        for i in range(len(ds)):
            s = ds[i]
            self.assertEqual(tuple(s["image"].shape), (1, 16, 16, 16))
            self.assertEqual(s["image"].dtype, torch.float32)
            self.assertEqual(s["mask"].dtype, torch.int64)
            self.assertTrue(0.0 <= float(s["image"].min()) and float(s["image"].max()) <= 1.0)
            if s["fg_sampled"]:
                n_fg += 1
                self.assertTrue(s["patch_has_stone"])
        self.assertGreater(n_fg, 50)

    def test_3d_small_roi_is_padded_with_air(self):
        from src.data.dataset_3d import KidneyStone3DTrainDataset

        ds = KidneyStone3DTrainDataset(self.manifest, patch_size=(24, 32, 48), samples_per_epoch=5, fg_prob=0.0,
                                       jitter=8)
        s = ds[0]
        self.assertEqual(tuple(s["image"].shape), (1, 24, 32, 48))
        self.assertEqual(float(s["image"].min()), 0.0)  # -1024 HU padding -> 0

    def test_3d_eval_full_volume_and_crop_back(self):
        from src.data.dataset_3d import KidneyStone3DEvalDataset

        ds = KidneyStone3DEvalDataset(self.manifest, split="val", min_shape=(24, 32, 48))
        s = ds[0]
        self.assertEqual(tuple(s["image"].shape), (1, 24, 32, 48))
        self.assertEqual(s["orig_shape"], (20, 30, 40))
        cropped = s["pad_info"].crop(s["mask"])
        self.assertEqual(tuple(cropped.shape), (20, 30, 40))
        self.assertEqual(int(cropped.sum()), s["stone_voxels_in_roi"])

    def test_25d_indexing_resampling_and_shapes(self):
        from src.data.dataset_25d import KidneyStone25DTrainDataset

        ds = KidneyStone25DTrainDataset(self.manifest, crop_size=(32, 32), neg_to_pos_ratio=1.5, jitter=8)
        self.assertEqual(len(ds.positive_slices), 3)  # p0_L z=3,4 + p2_L z=6
        self.assertEqual(len(ds.negative_slices), 20 + 20 + 12 - 3)
        self.assertEqual(len(ds), 3 + round(1.5 * 3))
        first = list(ds.samples)
        ds.resample_epoch(1)
        self.assertEqual(sum(p for *_, p in ds.samples), 3)
        ds.resample_epoch(0)
        self.assertEqual(ds.samples, first)
        for i in range(len(ds)):
            s = ds[i]
            self.assertEqual(tuple(s["image"].shape), (3, 32, 32))
            self.assertEqual(tuple(s["mask"].shape), (32, 32))
            self.assertEqual(bool(s["mask"].any()), s["slice_has_stone"])  # crop keeps the stone

    def test_25d_slices_per_epoch_caps_epoch_and_keeps_ratio(self):
        from src.data.dataset_25d import KidneyStone25DTrainDataset

        ds = KidneyStone25DTrainDataset(self.manifest, crop_size=(32, 32), neg_to_pos_ratio=1.5, jitter=8,
                                        slices_per_epoch=5)
        self.assertEqual(len(ds), 2 + 3)  # round(5 / 2.5) = 2 of 3 positives + 1.5 x 2 negatives
        self.assertEqual(sum(p for *_, p in ds.samples), 2)
        first = list(ds.samples)
        draws = set()
        for seed in range(20):
            ds.resample_epoch(seed)
            self.assertEqual(len(ds), 5)
            draws.add(tuple((i, z) for i, z, p in ds.samples if p))
        self.assertGreater(len(draws), 1)  # positives rotate between epochs
        ds.resample_epoch(0)
        self.assertEqual(ds.samples, first)  # deterministic for a seed
        full = KidneyStone25DTrainDataset(self.manifest, crop_size=(32, 32), neg_to_pos_ratio=1.5, jitter=8,
                                          slices_per_epoch=None)
        self.assertEqual(sum(p for *_, p in full.samples), 3)  # None = all positives (old behaviour)

    def test_25d_slab_uses_neighbours_and_edge_replication(self):
        from src.data.dataset_25d import slab_indices, volume_to_slabs

        self.assertEqual(slab_indices(0, 5), [0, 0, 1])
        self.assertEqual(slab_indices(4, 5), [3, 4, 4])
        vol = torch.arange(5).float().view(5, 1, 1).expand(5, 2, 2)
        slabs = volume_to_slabs(vol)
        self.assertEqual(tuple(slabs.shape), (5, 3, 2, 2))
        self.assertEqual(slabs[2, :, 0, 0].tolist(), [1.0, 2.0, 3.0])

    def test_25d_eval_pads_to_multiple_of_divisor_without_cropping(self):
        from src.data.dataset_25d import KidneyStone25DEvalDataset

        ds = KidneyStone25DEvalDataset(self.manifest, split="train", min_xy=32, divisor=16)
        big = [ds[i] for i in range(len(ds)) if ds[i]["patient_id"] == "p2"][0]
        self.assertEqual(tuple(big["image"].shape), (12, 64, 64))  # Y=50 -> 64, X=60 -> 64
        self.assertEqual(int(big["pad_info"].crop(big["mask"]).sum()), 1)

    def test_no_augmentation_outside_train(self):
        from src.data.dataset_25d import KidneyStone25DTrainDataset
        from src.data.dataset_3d import KidneyStone3DTrainDataset

        with self.assertRaises(ValueError):
            KidneyStone3DTrainDataset(self.manifest, split="val", patch_size=16, jitter=4, transform=lambda s: s)
        with self.assertRaises(ValueError):
            KidneyStone25DTrainDataset(self.manifest, split="val", crop_size=(32, 32), jitter=4, transform=lambda s: s)

    def test_dataloader_with_workers(self):
        from src.data.dataset_3d import KidneyStone3DTrainDataset

        ds = KidneyStone3DTrainDataset(self.manifest, patch_size=16, jitter=4, samples_per_epoch=8)
        loader = torch.utils.data.DataLoader(ds, batch_size=4, num_workers=2)
        batch = next(iter(loader))
        self.assertEqual(tuple(batch["image"].shape), (4, 1, 16, 16, 16))


if __name__ == "__main__":
    unittest.main()
