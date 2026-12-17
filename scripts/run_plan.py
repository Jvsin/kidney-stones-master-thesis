"""Run the training plan (docs/plan_nauki.md) - trainings one after another, resumable.

Default plan (decisions 2026-12-16): **3D Res U-Net only**, 4 augmentation variants (A, B, C, D),
first on the Chinese dataset, then on Barlicki (``main``), then on the COMBINED dataset (Chinese +
Barlicki, ``tools/build_combined.py``: union of the original 70/15/15 splits) = 12 trainings. Every
training uses only its own source dataset (train -> weights, val -> best checkpoints / early stopping).
After a training, ``best_loss.pt`` (lowest val_loss), ``best_dicef1.pt`` (highest (val_dice + object F1)
/ 2) AND ``last.pt`` are evaluated on:

* Chinese / Barlicki models: (1) the TEST split of the source dataset (in-domain result), (2) the TEST
  split of the other dataset (external check), (3) Barlicki ``test_extra`` (5 mm slices);
* combined models (test data only): the combined TEST split and, separately, its two parts - Chinese
  test and Barlicki test (the same patients as above, so all 12 models are compared on identical
  patients) - and ``test_extra``.

Everything is logged to Comet (workspace ``jvsin``, project ``kidney-master-thesis``): training curves,
the ``best_loss`` and ``best_dicef1`` models (uploaded after every new best epoch, overwriting the previous
version), the ``last`` model (after the training; all verified through the Comet API by SHA-256 ->
``comet_upload.json``) and all evaluation results.

2.5D plan: ``--models unet3plus25d`` -> the same 12 trainings of the 2.5D U-Net3+ in ``runs/plan25d/``
(Comet tag ``plan25d``). Its runs never share a folder with the 3D plan, so both can run at the same
time on one GPU (``bash scripts/run_linux.sh --start --plan 25d``).

Run directory layout (``runs/plan3d/<source>_<model>_var<V>/``)::

    checkpoints/best_loss.pt, best_dicef1.pt, last.pt   history.csv, config.json, env.txt
    eval/<dataset>_test_<best_loss|best_dicef1|last>/summary.json, per_roi_metrics.csv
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
    "combined": "datasets/combined/manifest.json",  # built by tools/build_combined.py
}
TEST_EXTRA = "datasets/barlicki/06_zbior_koncowy/test_extra/manifest.json"
SOURCES = ("chinese", "barlicki", "combined")  # order of the plan: Chinese, Barlicki, combined at the end
MODELS = ("resunet3d", "unet3plus25d")
DEFAULT_MODELS = ("resunet3d",)  # first plan: 3D only
VARIANTS = ("A", "B", "C", "D")
CHECKPOINTS = ("best_loss", "best_dicef1", "last")  # two best criteria (P5) + the last epoch
PLAN_TAG = "plan3d"
PLAN_TAG_25D = "plan25d"  # --models unet3plus25d alone -> runs/plan25d, Comet tag plan25d

# Worst-case hours for 200 epochs (RTX 5070 Laptop 8 GB, measured 2026-12-15/16); early stopping
# usually shortens it. 2.5D: epoch of 4000 slices (D18) - measured 2026-12-17 on Chinese A: training
# 2.2 min / epoch + validation 2 min every 2 epochs; C ~2x training; combined: larger validation (126 ROI).
HOURS_200_EPOCHS = {
    ("chinese", "resunet3d"): {"A": 6, "B": 6, "C": 11, "D": 6},
    ("barlicki", "resunet3d"): {"A": 6, "B": 6, "C": 11, "D": 6},
    ("combined", "resunet3d"): {"A": 7, "B": 7, "C": 12, "D": 7},  # same epochs, larger validation (126 ROI)
    ("chinese", "unet3plus25d"): {"A": 11, "B": 11, "C": 18, "D": 11},
    ("barlicki", "unet3plus25d"): {"A": 9, "B": 9, "C": 16, "D": 9},
    ("combined", "unet3plus25d"): {"A": 13, "B": 13, "C": 20, "D": 13},
}


EVAL_HOURS_PER_RUN = 0.15  # 9 evaluations of the 3D model (measured ~9 min); combined: 12 (~0.25 h)


def eta_hours(plan: list[tuple[str, str, str]], start: int, done: list[tuple[float, float]]) -> tuple[float, float]:
    """Estimated hours left for ``plan[start:]``: table hours (200 epochs) scaled by the observed
    speed of the runs finished in this session (``done`` = [(actual h, table h), ...])."""
    ratio = sum(a for a, _ in done) / sum(t for _, t in done) if done and sum(t for _, t in done) else 1.0
    left = sum(HOURS_200_EPOCHS[(s, m)][v] * ratio + EVAL_HOURS_PER_RUN * (len(evaluations(s)) / 3)
               for s, m, v in plan[start:])
    return left, ratio


def fmt_hours(hours: float) -> str:
    return f"{hours:.1f} h" if hours < 48 else f"{hours:.0f} h ({hours / 24:.1f} doby)"


def other(source: str) -> str | None:
    """The external dataset of a single-dataset model (combined models have none)."""
    return {"chinese": "barlicki", "barlicki": "chinese"}.get(source)


def run_name(source: str, model: str, variant: str) -> str:
    return f"{source}_{model}_var{variant}"


def evaluations(source: str, split_external: str = "test") -> list[tuple[str, str]]:
    """(manifest, split) pairs evaluated after a training (for every checkpoint)."""
    if source == "combined":  # test data only: whole combined test + its Chinese / Barlicki parts + test_extra
        return [(MANIFESTS["combined"], "test"), (MANIFESTS["chinese"], "test"), (MANIFESTS["barlicki"], "test"),
                (TEST_EXTRA, "test")]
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
            hint = " – uruchom: python tools/build_combined.py" if name == "combined" else ""
            print(f"[BRAK] {name}: {rel}{hint}")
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
    """comet_ml installed, API key set (env COMET_API_KEY or .comet.config) AND accepted by the server, project
    reachable - checked BEFORE the plan starts, because the training machine runs unattended."""
    try:
        import comet_ml  # noqa: F401
        from comet_ml.config import get_config
    except ImportError:
        print("[BRAK] comet_ml nie jest zainstalowany (requirements-train.txt)")
        return False
    os.chdir(ROOT)  # .comet.config is looked up in the working directory
    key = get_config("comet.api_key")
    if not key or "WKLEJ" in str(key):
        hint = ""
        if (ROOT / ".comet.config").exists() and not (ROOT / ".comet.config").read_text(encoding="utf-8").lstrip().startswith("["):
            hint = " – w .comet.config brakuje pierwszej linii [comet]"
        print("[BRAK] klucz API Comet: skopiuj comet.config.example -> .comet.config i wklej klucz "
              f"(albo ustaw zmienną COMET_API_KEY){hint}")
        return False
    from src.training.comet_logger import DEFAULT_PROJECT, DEFAULT_WORKSPACE

    workspace = get_config("comet.workspace") or DEFAULT_WORKSPACE
    project = get_config("comet.project_name") or DEFAULT_PROJECT
    try:
        api = comet_ml.API()
        if workspace not in api.get_workspaces():
            print(f"[BRAK] Comet: klucz działa, ale nie ma dostępu do workspace '{workspace}'")
            return False
        exists = project in api.get_projects(workspace)
    except Exception as exc:  # noqa: BLE001 - network / invalid key
        print(f"[BRAK] Comet: nie można połączyć się z serwerem albo klucz jest błędny ({type(exc).__name__}: {exc})")
        return False
    print(f"[OK ] Comet: klucz przyjęty przez serwer (...{str(key)[-4:]}), workspace={workspace}, "
          f"project={project}{'' if exists else ' (zostanie utworzony)'}")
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
    return ["--comet", "--comet-tags", a.plan_tag, *a.comet_tags] + (["--comet-offline"] if a.comet_offline else [])


RUN_FILES = ("logs/train.log", "logs/eval.log", "env.txt", "results.csv", "plan_done.json", "comet_upload.json")


def upload_run_files(run_dir: Path, a: argparse.Namespace) -> None:
    """After the evaluations: logs, environment, upload report and the run's result table -> its Comet experiment."""
    if a.no_comet or a.comet_offline:
        return
    from src.training.comet_logger import reopen

    logger = reopen(run_dir)
    if logger is None or not logger.active:
        print(f"!!! {run_dir.name}: nie można otworzyć eksperymentu Comet - pliki zostają lokalnie")
        return
    for rel in RUN_FILES:
        logger.log_asset(run_dir / rel, file_name=rel)
    logger.end(verify=False, write_report=False)
    print(f"--- {run_dir.name}: logi i wyniki wysłane do Comet ({', '.join(r for r in RUN_FILES if (run_dir / r).exists())})")


def upload_summary(out_dir: Path, table: Path, a: argparse.Namespace) -> None:
    """Whole-plan result table -> one dedicated Comet experiment ``<plan>_summary`` (tag ``summary``)."""
    if a.no_comet or a.comet_offline or not table.exists():
        return
    from src.training.comet_logger import CometLogger

    logger = CometLogger(out_dir, f"{out_dir.name}_summary", [a.plan_tag, "summary", *a.comet_tags])
    if logger.active:
        logger.log_asset(table, file_name=table.name)
        logger.log_others({"n_evaluations": sum(1 for _ in table.open(encoding="utf-8")) - 1,
                           "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
        logger.end(verify=False, write_report=False)
        print(f"--- tabela zbiorcza {table.name} wysłana do Comet ({out_dir.name}_summary)")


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
    t0 = time.time()
    for attempt in range(a.retries + 1):
        if attempt:  # unattended machine: resume a crashed training automatically
            print(f"--- {name}: ponowna próba {attempt}/{a.retries} (wznowienie z last.pt) za 60 s", flush=True)
            time.sleep(60)
            if "--resume" not in cmd and last.exists():
                cmd += ["--resume", str(last)]
        print(f"\n=== TRENING {name} ({time.strftime('%Y-%m-%d %H:%M')})", flush=True)
        code = stream(cmd, run_dir / "logs" / "train.log")
        if code == 0:
            break
        print(f"!!! {name}: trening zakończony błędem (kod {code}) - log: {run_dir / 'logs' / 'train.log'}")
    else:
        return False
    upload = run_dir / "comet_upload.json"
    status = json.loads(upload.read_text(encoding="utf-8")).get("status") if upload.exists() else "no_comet"
    if not a.no_comet and status not in ("verified", "offline", "no_comet"):
        # unattended machine: one automatic re-upload + verification of best_loss.pt / best_dicef1.pt / last.pt
        print(f"--- {name}: weryfikacja modeli w Comet: {status} - ponawiam wysyłkę", flush=True)
        try:
            from scripts.comet_upload import process

            status = process(run_dir, verify_only=False)
        except Exception as exc:  # noqa: BLE001
            print(f"!!! {name}: ponowna wysyłka nie powiodła się ({type(exc).__name__}: {exc})")
        print(f"--- {name}: po ponownej wysyłce: {status}", flush=True)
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
        if other(source) is None:  # combined models have no external dataset
            return True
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
    """Result table of every evaluation -> ``<out_dir>/plan_results.csv`` and per run ``<run>/results.csv``."""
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
            "object_f1": _get(s, "objects", "object_f1"),
            "fp_per_healthy_roi": _get(s, "objects", "fp_per_healthy_roi"),
            "healthy_specificity": _get(s, "objects", "healthy_roi_specificity"),
            "comet_upload": json.loads(upload.read_text(encoding="utf-8")).get("status") if upload.exists() else None,
        })
    path = out_dir / "plan_results.csv"
    if rows:
        out_dir.mkdir(parents=True, exist_ok=True)
        tables = {path: rows}
        for run in {r["run"] for r in rows}:
            tables[out_dir / run / "results.csv"] = [r for r in rows if r["run"] == run]
        for table, table_rows in tables.items():
            with table.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(table_rows)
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
    p.add_argument("--plan-tag", default=None,
                   help="Comet tag + default folder name: plan3d, or plan25d when only unet3plus25d is trained")
    p.add_argument("--out-dir", default=None, help="default: runs/<plan tag>")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--retries", type=int, default=1,
                   help="automatic retries of a crashed training (resumed from last.pt; default 1)")
    p.add_argument("--preload-25d", action="store_true", help="2.5D: load the train split into RAM")
    p.add_argument("--no-comet", action="store_true", help="do not log to Comet")
    p.add_argument("--comet-tags", nargs="*", default=[], help="extra Comet tags (e.g. test), added to the plan tag")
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
    if a.plan_tag is None:  # 2.5D-only plan (run in parallel with the 3D one): own tag and folder
        a.plan_tag = PLAN_TAG_25D if a.models == ["unet3plus25d"] else PLAN_TAG
    if a.out_dir is None:
        a.out_dir = f"runs/{a.plan_tag}"
    out_dir = Path(a.out_dir)
    plan = [(s, m, v) for m in a.models for s in a.sources for v in a.variants]

    if a.summary_only:
        table = collect(out_dir)
        if not a.no_comet and not a.comet_offline and check_comet():
            upload_summary(out_dir, table, a)
        return 0


    if a.dry_run:
        total = 0.0
        print(f"{'nr':>3}  {'bieg':30s} {'h (maks.)':>9}  ewaluacje (best_loss, best_dicef1, last)")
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
        done = [run_name(s, m, v) for s, m, v in plan if (out_dir / run_name(s, m, v) / "plan_done.json").exists()]
        for s, m, v in plan:
            if run_name(s, m, v) in done:
                evaluate(s, m, v, a, split_external="all", only_external=True)
        table = collect(out_dir)
        for name in done:
            upload_run_files(out_dir / name, a)
        upload_summary(out_dir, table, a)
        return 0

    failed = []
    done: list[tuple[float, float]] = []  # (actual hours, table hours) of runs trained in this session
    t_start = time.time()
    for i, (s, m, v) in enumerate(plan, 1):
        left, ratio = eta_hours(plan, i - 1, done)
        speed = f", tempo {ratio:.2f}× tabeli" if done else " wg tabeli czasów, maks. 200 epok"
        print(f"\n######## {i}/{len(plan)}: {run_name(s, m, v)}  (od startu {fmt_hours((time.time() - t_start) / 3600)}, "
              f"do końca planu maks. ok. {fmt_hours(left)}{speed}; {time.strftime('%Y-%m-%d %H:%M')})", flush=True)
        t_run = time.time()
        already_done = (out_dir / run_name(s, m, v) / "plan_done.json").exists()
        if not train(s, m, v, a):
            failed.append(run_name(s, m, v))
            continue
        if not already_done:
            done.append(((time.time() - t_run) / 3600, HOURS_200_EPOCHS[(s, m)][v]))
        if not a.skip_eval and not evaluate(s, m, v, a):
            failed.append(run_name(s, m, v) + " (ewaluacja)")
        table = collect(out_dir)
        upload_run_files(out_dir / run_name(s, m, v), a)
        upload_summary(out_dir, table, a)
    print(f"\nKoniec planu po {(time.time() - t_start) / 3600:.1f} h. Nieudane: {failed or 'brak'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
