"""Evaluate a trained checkpoint on full ROIs in 3D -> ``summary.json`` + ``per_roi_metrics.csv``.

``summary.json`` contains global and positive-ROI voxel metrics with 95% bootstrap CIs
(Art. 7 Sec. 2.10; patients are resampled, both kidneys of a patient together), the small/medium/large breakdown (Art. 3 Table 3) and object-level
metrics. Use ``--split val`` during development; run ``--split test`` once, for the
final models only.

Results go to ``<run dir>/eval/<dataset>_<split>_<checkpoint>/`` (e.g. ``eval/chinese_test_best``)
for checkpoints in ``<run dir>/checkpoints/``. ``--comet`` adds the results to the run's Comet
experiment (metrics ``<dataset>_<split>_<checkpoint>_<metric>`` + both files as assets).

Example::

    python scripts/evaluate.py --checkpoint runs/plan3d/chinese_resunet3d_varA/checkpoints/best_loss.pt --split test
    python scripts/evaluate.py --checkpoint .../checkpoints/best_dicef1.pt --split test \
        --manifest datasets/barlicki/06_zbior_koncowy/main/manifest.json --comet
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

if "--comet" in sys.argv:  # Comet wants to be imported before torch
    try:
        import comet_ml  # noqa: F401
    except ImportError:
        pass

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import build_model  # noqa: E402
from src.training.inference import evaluate_model  # noqa: E402
from src.training.metrics import aggregate_metrics, to_jsonable  # noqa: E402
from src.training.trainer import (  # noqa: E402
    CHECKPOINT_DIR,
    TrainConfig,
    build_eval_dataset,
    model_kwargs,
)
from src.training.trainer import dataset_name as dataset_tag  # noqa: E402


def default_out_dir(ckpt_path: Path, tag: str, split: str) -> Path:
    name = f"{tag}_{split}_{ckpt_path.stem}"
    if ckpt_path.parent.name == CHECKPOINT_DIR:  # <run>/checkpoints/best_loss.pt -> <run>/eval/<name>
        return ckpt_path.parent.parent / "eval" / name
    return ckpt_path.parent / f"eval_{name}"


def comet_summary_metrics(summary: dict) -> dict[str, float]:
    """The main numbers of ``summary.json`` as flat Comet metrics."""
    out: dict[str, float] = {}
    for metric, entry in summary["voxel_positive_mean"].items():
        out[f"{metric}_pos_mean"] = entry["mean"]
        if "ci_low" in entry:
            out[f"{metric}_pos_ci_low"], out[f"{metric}_pos_ci_high"] = entry["ci_low"], entry["ci_high"]
    for metric, entry in summary["voxel_global"].items():
        out[f"{metric}_global"] = entry["value"]
    for key, value in summary["objects"].items():
        out[f"obj_{key}"] = value
    for cat, entry in summary["size_strata"].items():
        out[f"{cat}_dice"] = entry["dice"]["mean"]
        out[f"{cat}_object_recall"] = entry["object_recall"]
    out.update(n_rois=summary["n_rois"], n_positive_rois=summary["n_positive_rois"])
    return {k: v for k, v in out.items() if isinstance(v, (int, float)) and v == v}


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["val", "test", "all"], default="val",
                   help="'all' = every ROI of the manifest (whole external dataset; never the training set)")
    p.add_argument("--out-dir", default=None,
                   help="default: <run>/eval/<dataset>_<split>_<checkpoint>, e.g. eval/chinese_test_best")
    p.add_argument("--threshold", type=float, default=None, help="default: value from training config")
    p.add_argument("--sw-overlap", type=float, default=None)
    p.add_argument("--n-resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-rois", type=int, default=None, help="debug only")
    p.add_argument("--manifest", default=None, help="override the manifest path from the config")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--comet", action="store_true", help="log the results to the run's Comet experiment")
    a = p.parse_args(argv)

    ckpt_path = Path(a.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = TrainConfig.from_dict(ckpt["config"])
    train_manifest = cfg.manifest
    if a.manifest:
        cfg.manifest = a.manifest
    if a.split == "all" and Path(cfg.manifest).resolve() == Path(train_manifest).resolve():
        raise SystemExit("--split all on the training manifest would include the training set; use val/test")
    tag = dataset_tag(cfg.manifest)
    threshold = a.threshold if a.threshold is not None else cfg.threshold
    overlap = a.sw_overlap if a.sw_overlap is not None else cfg.sw_overlap
    if a.split in ("test", "all"):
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
        "checkpoint_kind": "weights_only" if ckpt.get("slim") else "full",
        "model": cfg.model,
        "variant": cfg.variant,
        "dataset": tag,
        "manifest": str(cfg.manifest),
        "trained_on": dataset_tag(train_manifest),
        "split": a.split,
        "threshold": threshold,
        "sw_overlap": overlap if cfg.model == "resunet3d" else None,
        "bootstrap": {"n_resamples": a.n_resamples, "seed": a.seed, "confidence": 0.95},
        "inference_time_s": round(time.time() - t0, 1),
        **summary,
    }

    out_dir = Path(a.out_dir) if a.out_dir else default_out_dir(ckpt_path, tag, a.split)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    with (out_dir / "per_roi_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if a.comet:
        from src.training.comet_logger import reopen

        run_dir = ckpt_path.parent.parent if ckpt_path.parent.name == CHECKPOINT_DIR else ckpt_path.parent
        logger = reopen(run_dir)
        if logger is not None and logger.active:
            prefix = f"{tag}_{a.split}_{ckpt_path.stem}"
            logger.log_metrics(comet_summary_metrics(summary), prefix=prefix)
            logger.log_others({f"{prefix}/checkpoint_epoch": summary["checkpoint_epoch"]})
            logger.log_asset(out_dir / "summary.json", file_name=f"eval/{prefix}/summary.json")
            logger.log_asset(out_dir / "per_roi_metrics.csv", file_name=f"eval/{prefix}/per_roi_metrics.csv")
            logger.end(verify=False, write_report=False)  # keep the training's comet_upload.json
            print(f"Comet: results logged as {prefix}_* ({logger.url or logger.key})")
        else:
            print("Comet: no (online) experiment for this run - results kept locally only")

    g, m, o = summary["voxel_global"], summary["voxel_positive_mean"], summary["objects"]
    print(f"\n{cfg.model} (trained on {dataset_tag(train_manifest)}) [{tag} / {a.split}] {len(rows)} ROIs -> {out_dir}")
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
