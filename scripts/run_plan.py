"""Run the training plan (docs/plan_nauki.md) - trainings one after another, resumable.

Default plan (decision 2026-12-16): **3D Res U-Net only**, 4 augmentation variants (A, B, C, D),
first on the Chinese dataset, then on Barlicki (``main``) = 8 trainings. Every training uses only
its own source dataset (train -> weights, val -> ``best.pt`` / early stopping). After a training,
``best.pt`` AND ``last.pt`` are evaluated on:

1. the TEST split of the source dataset (in-domain result),
2. the TEST split of the other dataset (external check),
3. Barlicki ``test_extra`` (5 mm slices).

Everything is logged to Comet (workspace ``jvsin``, project ``kidney-master-thesis``): training curves,
the ``best`` model (weights only, overwritten after every new best epoch), the ``last`` model (full,
after the training, verified through the Comet API -> ``comet_upload.json``) and all evaluation
results. The 2.5D model can be added with ``--models resunet3d unet3plus25d``.

Run directory layout (``runs/plan3d/<source>_<model>_var<V>/``)::

    checkpoints/best.pt, last.pt, best_model.pt    history.csv, config.json, env.txt
    eval/<dataset>_test_<best|last>/summary.json, per_roi_metrics.csv
    logs/train.log, logs/eval.log                    comet_experiment.json, comet_upload.json
    plan_done.json                                   (+ bucket_augment.json for variant D)

Resuming: a finished training writes ``plan_done.json``; an interrupted one continues from
``checkpoints/last.pt`` (same Comet experiment); finished evaluations (``summary.json``) are skipped.
After a crash / reboot simply run the same command again.

Examples::

    python scripts/run_plan.py --check-data           # data, GPU and Comet configuration check
    python scripts/run_plan.py --dry-run              # print the plan and the time estimate
    python scripts/run_plan.py                        # run everything
    python scripts/run_plan.py --sources chinese --variants A    # a single training (first test)
    python scripts/run_plan.py --summary-only         # results -> runs/plan3d/plan_results.csv
    python scripts/run_plan.py --eval-all-external    # option b (whole other dataset), after all trainings
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MANIFESTS = {
    "chinese": "datasets/chinese/preprocessed_roi_sdt/manifest.json",
    "barlicki": "datasets/barlicki/06_zbior_koncowy/main/manifest.json",
}
TEST_EXTRA = "datasets/barlicki/06_zbior_koncowy/test_extra/manifest.json"
SOURCES = ("chinese", "barlicki")  # order of the plan: Chinese first
MODELS = ("resunet3d", "unet3plus25d")
DEFAULT_MODELS = ("resunet3d",)  # first plan: 3D only
VARIANTS = ("A", "B", "C", "D")
CHECKPOINTS = ("best", "last")
PLAN_TAG = "plan3d"

# Worst-case hours for 200 epochs (RTX 5070 Laptop 8 GB, measured 2026-12-15/16); early stopping
# usually shortens it.
HOURS_200_EPOCHS = {
    ("chinese", "resunet3d"): {"A": 6, "B": 6, "C": 11, "D": 6},
    ("barlicki", "resunet3d"): {"A": 6, "B": 6, "C": 11, "D": 6},
    ("chinese", "unet3plus25d"): {"A": 24, "B": 24, "C": 46, "D": 24},
    ("barlicki", "unet3plus25d"): {"A": 9, "B": 9, "C": 17, "D": 9},
}


def other(source: str) -> str:
    return "barlicki" if source == "chinese" else "chinese"


def run_name(source: str, model: str, variant: str) -> str:
    return f"{source}_{model}_var{variant}"


def evaluations(source: str, split_external: str = "test") -> list[tuple[str, str]]:
    """(manifest, split) pairs evaluated after a training (for best and last)."""
    return [(MANIFESTS[source], "test"), (MANIFESTS[other(source)], split_external), (TEST_EXTRA, "test")]


def tag(manifest: str) -> str:
    from src.training.trainer import dataset_name

    return dataset_name(ROOT / manifest)


# ------------------------------------------------------------------ checks


def check_data(verbose: bool = True) -> bool:
    ok = True
    for name, rel in list(MANIFESTS.items()) + [("barlicki test_extra", TEST_EXTRA)]:
        path = ROOT / rel
        if not path.exists():
            print(f"[BRAK] {name}: {rel}")
            ok = False
            continue
        manifest = json.loads(path.read_text(encoding="utf-8"))
        missing = [r[k] for r in manifest["rois"] for k in ("image_npy", "mask_npy") if not (path.parent / r[k]).exists()]
        splits: dict[str, int] = {}
        for r in manifest["rois"]:
            splits[r["split"]] = splits.get(r["split"], 0) + 1
        if verbose:
            print(f"[{'OK ' if not missing else 'BRAK'}] {name}: {len(manifest['rois'])} ROI {splits}"
                  + (f", brakuje {len(missing)} plików, np. {missing[0]}" if missing else ""))
        ok &= not missing
    return ok


def check_gpu() -> bool:
    try:
        import torch
    except ImportError:
        print("[BRAK] torch nie jest zainstalowany")
        return False
    if not torch.cuda.is_available():
        print(f"[BRAK] CUDA niedostępna (torch {torch.__version__})")
        return False
    props = torch.cuda.get_device_properties(0)
    print(f"[OK ] GPU: {props.name}, {props.total_memory / 2**30:.1f} GB, torch {torch.__version__}")
    return True


def check_comet() -> bool:
    """comet_ml installed and an API key available (env COMET_API_KEY or .comet.config) - without sending anything."""
    try:
        import comet_ml  # noqa: F401
        from comet_ml.config import get_config
    except ImportError:
        print("[BRAK] comet_ml nie jest zainstalowany (requirements-train.txt)")
        return False
    os.chdir(ROOT)  # .comet.config is looked up in the working directory
    key = get_config("comet.api_key")
    if not key or "WKLEJ" in str(key):
        print("[BRAK] klucz API Comet: skopiuj comet.config.example -> .comet.config i wklej klucz "
              "(albo ustaw zmienną COMET_API_KEY)")
        return False
    print(f"[OK ] Comet: klucz API ustawiony (...{str(key)[-4:]}), workspace={get_config('comet.workspace')}, "
          f"project={get_config('comet.project_name')}")
    return True


# ------------------------------------------------------------------ running


def stream(cmd: list[str], log_path: Path) -> int:
    """Run a command, echo its output and append it to ``log_path``."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", env=env)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return proc.wait()


def comet_args(a: argparse.Namespace) -> list[str]:
    if a.no_comet:
        return []
    return ["--comet", "--comet-tags", PLAN_TAG] + (["--comet-offline"] if a.comet_offline else [])


def train(source: str, model: str, variant: str, a: argparse.Namespace) -> bool:
    name = run_name(source, model, variant)
    run_dir = Path(a.out_dir) / name
    if (run_dir / "plan_done.json").exists():
        print(f"--- {name}: trening już zakończony, pomijam")
        return True
    cmd = [sys.executable, "scripts/train.py", "--model", model, "--variant", variant,
           "--manifest", MANIFESTS[source], "--out-dir", a.out_dir, "--run-name", name,
           "--num-workers", str(a.num_workers), *comet_args(a)]
    last = run_dir / "checkpoints" / "last.pt"
    if last.exists():
        print(f"--- {name}: wznawiam z {last}")
        cmd += ["--resume", str(last)]
    elif run_dir.exists():
        stale = run_dir.with_name(f"{name}_przerwany_{time.strftime('%Y%m%d-%H%M%S')}")
        run_dir.rename(stale)
        print(f"--- {name}: niedokończony bieg bez last.pt przeniesiony do {stale.name}")
    if model == "unet3plus25d" and a.preload_25d:
        cmd.append("--preload")
    cmd += a.train_args
    print(f"\n=== TRENING {name} ({time.strftime('%Y-%m-%d %H:%M')})", flush=True)
    t0 = time.time()
    code = stream(cmd, run_dir / "logs" / "train.log")
    if code != 0:
        print(f"!!! {name}: trening zakończony błędem (kod {code}) - log: {run_dir / 'logs' / 'train.log'}")
        return False
    upload = run_dir / "comet_upload.json"
    status = json.loads(upload.read_text(encoding="utf-8")).get("status") if upload.exists() else "no_comet"
    (run_dir / "plan_done.json").write_text(json.dumps(
        {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "hours": round((time.time() - t0) / 3600, 2),
         "source": source, "model": model, "variant": variant, "comet_upload": status}, indent=2), encoding="utf-8")
    if not a.no_comet and status not in ("verified", "offline"):
        print(f"!!! {name}: modele w Comet NIEPOTWIERDZONE ({status}) - lokalne pliki są w {run_dir / 'checkpoints'}; "
              f"ponów: python scripts/comet_upload.py {run_dir}")
    return True


def evaluate(source: str, model: str, variant: str, a: argparse.Namespace, split_external: str = "test",
             only_external: bool = False) -> bool:
    name = run_name(source, model, variant)
    run_dir = Path(a.out_dir) / name
    ok = True
    pairs = evaluations(source, split_external)
    if only_external:
        pairs = [(MANIFESTS[other(source)], split_external)]
    for ckpt_name in CHECKPOINTS:
        ckpt = run_dir / "checkpoints" / f"{ckpt_name}.pt"
        if not ckpt.exists():
            print(f"!!! {name}: brak {ckpt}")
            ok = False
            continue
        for manifest, split in pairs:
            out = run_dir / "eval" / f"{tag(manifest)}_{split}_{ckpt_name}"
            if (out / "summary.json").exists():
                continue
            print(f"\n=== EWALUACJA {name} {ckpt.name} -> {tag(manifest)} / {split}", flush=True)
            cmd = [sys.executable, "scripts/evaluate.py", "--checkpoint", str(ckpt), "--manifest", manifest,
                   "--split", split, "--out-dir", str(out)] + ([] if a.no_comet or a.comet_offline else ["--comet"])
            ok &= stream(cmd, run_dir / "logs" / "eval.log") == 0
    return ok


# ------------------------------------------------------------------ summary


def _get(d: Any, *keys: str) -> Any:
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def collect(out_dir: Path) -> Path:
    rows = []
    for summary_path in sorted(out_dir.glob("*/eval/*/summary.json")):
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        dice = _get(s, "voxel_positive_mean", "dice") or {}
        run_dir = summary_path.parents[2]
        upload = run_dir / "comet_upload.json"
        rows.append({
            "run": run_dir.name,
            "trained_on": s.get("trained_on"), "model": s.get("model"), "variant": s.get("variant"),
            "eval_dataset": s.get("dataset"), "split": s.get("split"),
            "checkpoint": Path(s.get("checkpoint", "")).stem, "epoch": s.get("checkpoint_epoch"),
            "n_rois": s.get("n_rois"), "n_patients": s.get("n_patients"),
            "dice_pos_mean": dice.get("mean"), "dice_pos_ci_low": dice.get("ci_low"), "dice_pos_ci_high": dice.get("ci_high"),
            "dice_global": _get(s, "voxel_global", "dice", "value"),
            "recall_pos_mean": _get(s, "voxel_positive_mean", "recall", "mean"),
            "precision_pos_mean": _get(s, "voxel_positive_mean", "precision", "mean"),
            "object_recall": _get(s, "objects", "object_recall"),
            "object_recall_small": _get(s, "size_strata", "small", "object_recall"),
            "object_precision": _get(s, "objects", "object_precision"),
            "fp_per_healthy_roi": _get(s, "objects", "fp_per_healthy_roi"),
            "healthy_specificity": _get(s, "objects", "healthy_roi_specificity"),
            "comet_upload": json.loads(upload.read_text(encoding="utf-8")).get("status") if upload.exists() else None,
        })
    path = out_dir / "plan_results.csv"
    if rows:
        out_dir.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wyniki ({len(rows)} ewaluacji) -> {path}")
    else:
        print("Brak wyników do zebrania")
    return path


# ------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(DEFAULT_MODELS))
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--out-dir", default=f"runs/{PLAN_TAG}")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--preload-25d", action="store_true", help="2.5D: load the train split into RAM")
    p.add_argument("--no-comet", action="store_true", help="do not log to Comet")
    p.add_argument("--comet-offline", action="store_true", help="Comet offline archives (upload later)")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--check-data", action="store_true", help="only check data, GPU and Comet")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--eval-all-external", action="store_true",
                   help="option b: evaluate finished runs on the WHOLE other dataset (--split all)")
    p.add_argument("--train-args", nargs=argparse.REMAINDER, default=[],
                   help="extra arguments for scripts/train.py (must be last), e.g. --train-args --epochs 100")
    a = p.parse_args(argv)
    out_dir = Path(a.out_dir)
    plan = [(s, m, v) for m in a.models for s in a.sources for v in a.variants]

    if a.summary_only:
        collect(out_dir)
        return 0

    if a.dry_run:
        total = 0.0
        print(f"{'nr':>3}  {'bieg':30s} {'h (maks.)':>9}  ewaluacje (best.pt i last.pt)")
        for i, (s, m, v) in enumerate(plan, 1):
            h = HOURS_200_EPOCHS[(s, m)][v]
            total += h
            print(f"{i:>3}  {run_name(s, m, v):30s} {h:>9}  " + ", ".join(f"{tag(mf)}/{sp}" for mf, sp in evaluations(s)))
        print(f"Razem: {len(plan)} treningów, maks. ok. {total:.0f} h ({total / 24:.1f} doby); early stopping zwykle skraca")
        print(f"Comet: {'wyłączony' if a.no_comet else 'offline' if a.comet_offline else 'online'} "
              "(workspace jvsin, projekt kidney-master-thesis)")
        return 0

    data_ok, gpu_ok = check_data(), check_gpu()
    comet_ok = True if (a.no_comet or a.comet_offline) else check_comet()
    if a.check_data:
        return 0 if data_ok and gpu_ok and comet_ok else 1
    for ok, what in ((data_ok, "danych"), (gpu_ok, "GPU"), (comet_ok, "konfiguracji Comet (albo uruchom z --no-comet)")):
        if not ok:
            print(f"Brak {what} - przerwano.")
            return 1

    if a.eval_all_external:
        for s, m, v in plan:
            if (out_dir / run_name(s, m, v) / "plan_done.json").exists():
                evaluate(s, m, v, a, split_external="all", only_external=True)
        collect(out_dir)
        return 0

    failed = []
    t_start = time.time()
    for i, (s, m, v) in enumerate(plan, 1):
        print(f"\n######## {i}/{len(plan)}: {run_name(s, m, v)}  (od startu {(time.time() - t_start) / 3600:.1f} h)")
        if not train(s, m, v, a):
            failed.append(run_name(s, m, v))
            continue
        if not a.skip_eval and not evaluate(s, m, v, a):
            failed.append(run_name(s, m, v) + " (ewaluacja)")
        collect(out_dir)
    print(f"\nKoniec planu po {(time.time() - t_start) / 3600:.1f} h. Nieudane: {failed or 'brak'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
