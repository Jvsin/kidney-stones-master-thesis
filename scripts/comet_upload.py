"""Re-upload and/or verify the models of finished runs in their Comet experiments.

Use it when ``comet_upload.json`` of a run does not say ``"status": "verified"`` (e.g. no internet
during training). Uploads (overwriting) ``best_loss``, ``best_dicef1`` and ``last`` =
``checkpoints/<name>.pt`` into the run's existing experiment, waits for the upload and verifies it
through the Comet REST API; the result is written to ``comet_upload.json``.

Examples::

    python scripts/comet_upload.py runs/plan3d/chinese_resunet3d_varA
    python scripts/comet_upload.py runs/plan3d/*                      # every run (Linux shell glob)
    python scripts/comet_upload.py --all runs/plan3d                  # every run of the plan
    python scripts/comet_upload.py --verify-only runs/plan3d/chinese_resunet3d_varA
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.comet_logger import EXPERIMENT_FILE, UPLOAD_REPORT, CometLogger, verify_models, sha256  # noqa: E402
from src.training.trainer import BEST_TRACKERS, CHECKPOINT_DIR  # noqa: E402

MODEL_NAMES = (*BEST_TRACKERS, "last")


def models_of(run_dir: Path) -> dict[str, Path]:
    ckpts = run_dir / CHECKPOINT_DIR
    return {name: ckpts / f"{name}.pt" for name in MODEL_NAMES if (ckpts / f"{name}.pt").exists()}


def process(run_dir: Path, verify_only: bool) -> str:
    info_path = run_dir / EXPERIMENT_FILE
    if not info_path.exists():
        return "no Comet experiment (trained without --comet)"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("offline"):
        return "offline run - upload runs/.../comet_offline/*.zip with `comet upload` first"
    models = models_of(run_dir)
    if verify_only:
        uploads = {n: {"file": p.name, "local_size": p.stat().st_size, "sha256": sha256(p)} for n, p in models.items()}
        report = {"experiment_key": info["experiment_key"], "url": info.get("url"), **verify_models(info["experiment_key"], uploads)}
        (run_dir / UPLOAD_REPORT).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report["status"]
    logger = CometLogger(run_dir, info.get("name", run_dir.name), [], info.get("workspace"), info.get("project"), mode="get")
    if not logger.active:
        return "could not open the experiment (API key? internet?)"
    for name, path in models.items():
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        meta = {"epoch": int(ckpt.get("epoch", -1)), "reuploaded": True}
        best = (ckpt.get("best") or {}).get(name)
        if best:
            meta.update(epoch=int(best["epoch"]), criterion=BEST_TRACKERS[name][0], value=best["value"])
        logger.log_model(name, path, meta)
    return logger.end()["status"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="run directories")
    p.add_argument("--all", default=None, help="plan directory: process every run in it")
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args(argv)
    runs = [Path(r) for r in a.runs]
    if a.all:
        runs += sorted(d for d in Path(a.all).iterdir() if (d / EXPERIMENT_FILE).exists())
    if not runs:
        p.error("give run directories or --all <plan dir>")
    failed = 0
    for run in runs:
        status = process(run, a.verify_only)
        print(f"{run.name}: {status}")
        failed += status != "verified"
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
