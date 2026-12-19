"""Train the 3D Res U-Net or the 2.5D U-Net3+ with augmentation variant A, B, C or D
(see docs/augmentacje.md).

Examples::

    # sanity check: can the model memorise 2 fixed batches? (overfit_dice -> ~1)
    python scripts/train.py --model resunet3d --overfit-batches 2 --epochs 150
    python scripts/train.py --model unet3plus25d --overfit-batches 2 --epochs 150

    # full training
    python scripts/train.py --model resunet3d --epochs 300 --val-every 5
    python scripts/train.py --model unet3plus25d --epochs 100 --val-every 2

    # augmentation variants (B: classical, C: GIN + IPA, D: BucketAugment)
    python scripts/train.py --model resunet3d --variant B
    python scripts/train.py --model resunet3d --variant C              # = B + GIN/IPA, 10 * KL
    python scripts/train.py --model resunet3d --variant C --no-c-classic  # GIN/IPA only
    python scripts/train.py --model resunet3d --variant C --gin-kernels 1 3  # ablation: kernels {1, 3}
    python scripts/train.py --model resunet3d --variant D --val-every 5   # K = 5 epochs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if "--comet" in sys.argv:  # Comet wants to be imported before torch
    try:
        import comet_ml  # noqa: F401
    except ImportError:
        pass

from src.training.trainer import VARIANTS, Trainer, TrainConfig  # noqa: E402


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    d = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["resunet3d", "unet3plus25d"], default=d.model)
    p.add_argument("--variant", default=d.variant, help=f"registered: {sorted(VARIANTS)}")
    p.add_argument("--manifest", default=d.manifest)
    p.add_argument("--out-dir", default=d.out_dir)
    p.add_argument("--run-name", default=None)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--deterministic", action="store_true")
    # optimisation
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=None, help="default: 2 (3D) / 8 (2.5D), the same for all variants")
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--scheduler", choices=["cosine", "multistep", "plateau", "none"], default=d.scheduler)
    p.add_argument("--min-lr", type=float, default=d.min_lr)
    p.add_argument("--milestones", type=int, nargs="*", default=[])
    p.add_argument("--gamma", type=float, default=d.gamma)
    p.add_argument("--plateau-patience", type=int, default=d.plateau_patience)
    p.add_argument("--grad-accum-steps", type=int, default=d.grad_accum_steps)
    p.add_argument("--grad-clip", type=float, default=d.grad_clip)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--early-stopping-patience", type=int, default=d.early_stopping_patience,
                   help="validation rounds without improvement of val_loss AND val_dice_f1 (default 50 = 100 epochs); 0 = off")
    # data
    p.add_argument("--norm-mode", choices=["minmax", "zscore_global"], default=d.norm_mode)
    p.add_argument("--num-workers", type=int, default=d.num_workers)
    p.add_argument("--preload", action="store_true", help="load the train split into RAM (~3 GB)")
    p.add_argument("--patch-size", type=int, nargs=3, default=d.patch_size)
    p.add_argument("--samples-per-epoch", type=int, default=d.samples_per_epoch)
    p.add_argument("--fg-prob", type=float, default=d.fg_prob)
    p.add_argument("--crop-size", type=int, nargs=2, default=d.crop_size)
    p.add_argument("--neg-to-pos-ratio", type=float, default=d.neg_to_pos_ratio)
    p.add_argument("--slices-per-epoch", type=int, default=d.slices_per_epoch,
                   help="2.5D: slices drawn per epoch (default 4000 = 500 steps, as in 3D); 0 = all positive slices")
    p.add_argument("--jitter", type=int, default=None)
    # model
    p.add_argument("--channels", type=int, nargs="+", default=d.channels, help="3D Res U-Net widths")
    p.add_argument("--base-channels", type=int, default=d.base_channels)
    p.add_argument("--cat-channels", type=int, default=d.cat_channels)
    p.add_argument("--norm", choices=["instance", "batch"], default=d.norm)
    p.add_argument("--act", choices=["leakyrelu", "relu"], default=d.act)
    p.add_argument("--deep-supervision", action="store_true")
    # loss
    p.add_argument("--ce-weight", type=float, default=d.ce_weight)
    p.add_argument("--dice-weight", type=float, default=d.dice_weight)
    p.add_argument("--consistency-weight", type=float, default=None, help="default: variant (C: 10)")
    # augmentation
    p.add_argument("--aug-seed", type=int, default=None)
    p.add_argument("--lowres-prob", type=float, default=d.lowres_prob, help="B/C: thick-slice simulation")
    p.add_argument("--no-c-classic", dest="c_with_classic", action="store_false", help="C without B")
    p.add_argument("--gin-layers", type=int, default=d.gin_layers)
    p.add_argument("--gin-channels", type=int, default=d.gin_channels)
    p.add_argument("--gin-kernels", type=int, nargs="+", default=d.gin_kernels,
                   help="GIN kernel sizes drawn per layer (default 1; '1 3' = original setting, ablation)")
    p.add_argument("--no-ipa", dest="ipa", action="store_false", help="C: GIN only")
    p.add_argument("--ipa-spacing", type=float, default=d.ipa_spacing)
    p.add_argument("--bucket-count", type=int, default=d.bucket_count)
    p.add_argument("--bucket-ops", type=int, default=d.bucket_ops)
    p.add_argument("--bucket-intensity-scale", type=float, default=d.bucket_intensity_scale)
    p.add_argument("--bucket-ranges", choices=["small_objects", "art8"], default=d.bucket_ranges,
                   help="D: ranges softened for small objects (default) or literal Art. 8 Tab. I (ablation)")
    # validation / misc
    p.add_argument("--val-every", type=int, default=d.val_every)
    p.add_argument("--sw-overlap", type=float, default=d.sw_overlap)
    p.add_argument("--threshold", type=float, default=d.threshold)
    p.add_argument("--max-val-rois", type=int, default=None)
    p.add_argument("--overfit-batches", type=int, default=0, help="sanity check on N fixed batches")
    p.add_argument("--comet", action="store_true")
    p.add_argument("--comet-project", default=d.comet_project)
    p.add_argument("--comet-workspace", default=d.comet_workspace)
    p.add_argument("--comet-offline", action="store_true", help="Comet offline archive (upload later)")
    p.add_argument("--comet-tags", nargs="*", default=[])
    p.add_argument("--resume", default=None, help="path to last.pt")
    a = p.parse_args(argv)

    values = {k.replace("-", "_"): v for k, v in vars(a).items()}
    values["amp"] = not values.pop("no_amp")
    if values.get("slices_per_epoch") == 0:  # 0 on the command line = all positive slices
        values["slices_per_epoch"] = None
    return TrainConfig.from_dict(values)


def main(argv: list[str] | None = None) -> None:
    Trainer(parse_args(argv)).fit()


if __name__ == "__main__":
    main()
