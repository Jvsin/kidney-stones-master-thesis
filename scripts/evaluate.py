"""Evaluate a trained checkpoint on full ROIs in 3D -> ``summary.json`` + ``per_roi_metrics.csv``.

``summary.json`` contains global and positive-ROI voxel metrics with 95% bootstrap CIs
(Art. 7 Sec. 2.10; patients are resampled, both kidneys of a patient together), the small/medium/large breakdown (Art. 3 Table 3) and object-level
metrics. Use ``--split val`` during development; run ``--split test`` once, for the
final models only.

Example::

    python scripts/evaluate.py --checkpoint runs/resunet3d_varA_.../best.pt --split val
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import build_model  # noqa: E402
from src.training.inference import evaluate_model  # noqa: E402
from src.training.metrics import aggregate_metrics, to_jsonable  # noqa: E402
from src.training.trainer import TrainConfig, build_eval_dataset, model_kwargs  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--out-dir", default=None, help="default: <checkpoint dir>/eval_<split>_<ckpt name>")
    p.add_argument("--threshold", type=float, default=None, help="default: value from training config")
    p.add_argument("--sw-overlap", type=float, default=None)
    p.add_argument("--n-resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-rois", type=int, default=None, help="debug only")
    p.add_argument("--manifest", default=None, help="override the manifest path from the config")
    p.add_argument("--no-amp", action="store_true")
    a = p.parse_args(argv)

    ckpt_path = Path(a.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = TrainConfig.from_dict(ckpt["config"])
    if a.manifest:
        cfg.manifest = a.manifest
    threshold = a.threshold if a.threshold is not None else cfg.threshold
    overlap = a.sw_overlap if a.sw_overlap is not None else cfg.sw_overlap
    if a.split == "test":
        print("WARNING: evaluating on TEST - do this once, for the final models only.", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.model, **model_kwargs(cfg))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    dataset = build_eval_dataset(cfg, a.split)

    t0 = time.time()
    rows = evaluate_model(
        model, dataset, cfg.model, tuple(cfg.patch_size), overlap, threshold,
        amp=not a.no_amp, max_rois=a.max_rois, verbose=True,
    )
    summary = aggregate_metrics(rows, ci=True, n_resamples=a.n_resamples, seed=a.seed)
    summary = {
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": int(ckpt["epoch"]),
        "model": cfg.model,
        "variant": cfg.variant,
        "split": a.split,
        "threshold": threshold,
        "sw_overlap": overlap if cfg.model == "resunet3d" else None,
        "bootstrap": {"n_resamples": a.n_resamples, "seed": a.seed, "confidence": 0.95},
        "inference_time_s": round(time.time() - t0, 1),
        **summary,
    }

    out_dir = Path(a.out_dir) if a.out_dir else ckpt_path.parent / f"eval_{a.split}_{ckpt_path.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    with (out_dir / "per_roi_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    g, m, o = summary["voxel_global"], summary["voxel_positive_mean"], summary["objects"]
    print(f"\n{cfg.model} [{a.split}] {len(rows)} ROIs -> {out_dir}")
    print(f"  Dice (positive ROIs) {m['dice']['mean']:.4f} [{m['dice']['ci_low']:.4f}, {m['dice']['ci_high']:.4f}]")
    print(f"  Dice (global)        {g['dice']['value']:.4f} [{g['dice']['ci_low']:.4f}, {g['dice']['ci_high']:.4f}]")
    for cat, s in summary["size_strata"].items():
        print(f"  {cat:6s}: n_rois={s['n_rois']:3d} dice={s['dice']['mean']:.4f} "
              f"object_recall={s['object_recall']:.3f} ({s['n_detected_objects']}/{s['n_gt_objects']})")
    print(f"  object recall {o['object_recall']:.3f} | object precision {o['object_precision']:.3f} | "
          f"FP/ROI {o['fp_per_roi']:.2f} | healthy specificity {o['healthy_roi_specificity']:.3f}")
    return summary


if __name__ == "__main__":
    main()
