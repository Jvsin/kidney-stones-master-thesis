"""Training loop for both models (Variant A = baseline without augmentation).

* Optimiser: AdamW (Art. 8 Sec. III-D-1; Art. 3 Sec. 3.4 as given in the specification),
  default lr 1e-4 (Art. 8); scheduler: CosineAnnealingLR (default), MultiStepLR or
  ReduceLROnPlateau.
* Mixed precision (``torch.amp.autocast("cuda")`` + GradScaler), gradient accumulation,
  deterministic seeding (``seed=42``).
* Validation: full-ROI 3D inference on ``val`` after every ``val_every`` epochs; model
  selection by ``val_dice`` = mean Dice over val ROIs containing a stone (Dice of a
  healthy kidney is undefined, see ``metrics.py``). ``best.pt`` + ``last.pt``,
  ``history.csv``, ``config.json`` in the run directory.

Variants B/C/D plug in through ``VARIANTS`` (``register_variant``): a variant supplies
the training ``transform`` (applied by the train dataset - never to val/test) and an
optional consistency weight. For a consistency variant (Art. 15 Eq. 3), the transform
must add ``sample["image_view2"]`` - a second view voxel-aligned with ``sample["image"]``;
the trainer then adds ``consistency_weight * consistency_kl_loss(logits1, logits2)``.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset_25d import KidneyStone25DEvalDataset, KidneyStone25DTrainDataset
from src.data.dataset_3d import KidneyStone3DEvalDataset, KidneyStone3DTrainDataset
from src.data.preprocessing import DEFAULT_MANIFEST
from src.models import build_model
from src.training.inference import evaluate_model
from src.training.losses import SegmentationLoss, consistency_kl_loss
from src.training.metrics import aggregate_metrics

Transform = Callable[[dict[str, Any]], dict[str, Any]]


# --------------------------------------------------------------------------- config


@dataclass
class TrainConfig:
    # experiment
    model: str = "resunet3d"  # "resunet3d" | "unet3plus25d"
    variant: str = "A"
    manifest: str = str(DEFAULT_MANIFEST)
    out_dir: str = "runs"
    run_name: str | None = None
    seed: int = 42
    deterministic: bool = False  # True: deterministic cuDNN kernels (slower)
    # optimisation
    epochs: int = 200
    batch_size: int | None = None  # None -> 2 (3D) / 16 (2.5D)
    lr: float = 1e-4
    weight_decay: float = 1e-2
    scheduler: str = "cosine"  # "cosine" | "multistep" | "plateau" | "none"
    min_lr: float = 1e-6
    milestones: list[int] = field(default_factory=list)  # multistep; empty -> [epochs // 2]
    gamma: float = 0.1
    plateau_patience: int = 10
    grad_accum_steps: int = 1
    grad_clip: float = 0.0  # 0 = off
    amp: bool = True
    early_stopping_patience: int = 0  # in validation rounds; 0 = off
    # data
    norm_mode: str = "minmax"
    num_workers: int = 4
    preload: bool = False
    patch_size: list[int] = field(default_factory=lambda: [96, 96, 96])  # 3D
    samples_per_epoch: int = 1000  # 3D
    fg_prob: float = 0.65  # 3D
    crop_size: list[int] = field(default_factory=lambda: [192, 192])  # 2.5D
    neg_to_pos_ratio: float = 1.5  # 2.5D
    jitter: int | None = None  # None -> 32 (3D) / 24 (2.5D), capped to the patch
    # model
    channels: list[int] = field(default_factory=lambda: [24, 48, 96, 192, 320])  # 3D
    base_channels: int = 32  # 2.5D
    cat_channels: int = 32  # 2.5D
    norm: str = "instance"
    act: str = "leakyrelu"  # 2.5D only ("relu" as in the original U-Net3+)
    deep_supervision: bool = False  # 2.5D only
    # loss
    ce_weight: float = 1.0
    dice_weight: float = 1.0
    consistency_weight: float | None = None  # None -> variant default
    # validation
    val_every: int = 1
    sw_overlap: float = 0.5
    threshold: float = 0.5
    max_val_rois: int | None = None
    # misc
    overfit_batches: int = 0  # >0: sanity check, train on N fixed batches, no validation
    comet: bool = False
    comet_project: str | None = None
    resume: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    @property
    def is_3d(self) -> bool:
        return self.model == "resunet3d"

    def resolved_batch_size(self) -> int:
        return self.batch_size or (2 if self.is_3d else 16)


# --------------------------------------------------------------------------- variants


@dataclass(frozen=True)
class VariantSpec:
    name: str
    description: str
    build_transform: Callable[[TrainConfig], Transform | None] = lambda cfg: None
    consistency_weight: float = 0.0


VARIANTS: dict[str, VariantSpec] = {
    "A": VariantSpec("A", "baseline: no augmentation, Dice + CE"),
}


def register_variant(spec: VariantSpec) -> None:
    """Add Variant B/C/D (e.g. from a future ``src/training/augmentations.py``)."""
    VARIANTS[spec.name] = spec


def get_variant(name: str) -> VariantSpec:
    if name not in VARIANTS:
        raise ValueError(f"Variant {name!r} is not registered yet (available: {sorted(VARIANTS)})")
    return VARIANTS[name]


# --------------------------------------------------------------------------- helpers


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)


def _default_jitter(cfg: TrainConfig) -> int:
    sizes = cfg.patch_size if cfg.is_3d else cfg.crop_size
    limit = min(s - 1 - s // 2 for s in sizes)
    return min(cfg.jitter if cfg.jitter is not None else (32 if cfg.is_3d else 24), limit)


def model_kwargs(cfg: TrainConfig) -> dict[str, Any]:
    if cfg.is_3d:
        return {"channels": list(cfg.channels), "norm": cfg.norm}
    return {
        "base_channels": cfg.base_channels,
        "cat_channels": cfg.cat_channels,
        "norm": cfg.norm,
        "act": cfg.act,
        "deep_supervision": cfg.deep_supervision,
    }


def build_datasets(cfg: TrainConfig, transform: Transform | None, split_eval: str = "val"):
    if cfg.is_3d:
        train = KidneyStone3DTrainDataset(
            cfg.manifest, "train", tuple(cfg.patch_size), cfg.samples_per_epoch, cfg.fg_prob,
            _default_jitter(cfg), cfg.norm_mode, transform, seed=cfg.seed, preload=cfg.preload,
        )
        val = KidneyStone3DEvalDataset(cfg.manifest, split_eval, tuple(cfg.patch_size), cfg.norm_mode)
    else:
        train = KidneyStone25DTrainDataset(
            cfg.manifest, "train", tuple(cfg.crop_size), cfg.neg_to_pos_ratio,
            _default_jitter(cfg), cfg.norm_mode, transform, seed=cfg.seed, preload=cfg.preload,
        )
        val = build_eval_dataset(cfg, split_eval)
    return train, val


def build_eval_dataset(cfg: TrainConfig, split: str):
    if cfg.is_3d:
        return KidneyStone3DEvalDataset(cfg.manifest, split, tuple(cfg.patch_size), cfg.norm_mode)
    min_xy = int(math.ceil(max(cfg.crop_size) / 16) * 16)
    return KidneyStone25DEvalDataset(cfg.manifest, split, min_xy=min_xy, divisor=16, norm_mode=cfg.norm_mode)


def _main(out: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
    return out if isinstance(out, torch.Tensor) else out[0]


def hard_dice(logits: torch.Tensor, target: torch.Tensor) -> float:
    pred = logits.argmax(1).bool()
    gt = target.bool()
    inter = (pred & gt).sum().item()
    den = pred.sum().item() + gt.sum().item()
    return 2 * inter / den if den else 1.0


HISTORY_FIELDS = [
    "epoch", "lr", "train_loss", "train_ce", "train_dice_loss", "train_consistency",
    "val_dice", "val_dice_global", "val_recall", "val_precision", "val_object_recall",
    "val_fp_per_roi", "val_healthy_specificity", "overfit_dice", "val_time_s", "epoch_time_s",
]


# --------------------------------------------------------------------------- trainer


class Trainer:
    def __init__(self, cfg: TrainConfig) -> None:
        self.cfg = cfg
        self.variant = get_variant(cfg.variant)
        self.consistency_weight = (
            cfg.consistency_weight if cfg.consistency_weight is not None else self.variant.consistency_weight
        )
        seed_everything(cfg.seed, cfg.deterministic)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp = cfg.amp and self.device.type == "cuda"

        name = cfg.run_name or f"{cfg.model}_var{cfg.variant}_{time.strftime('%Y%m%d-%H%M%S')}"
        if cfg.overfit_batches and not cfg.run_name:
            name = f"overfit_{name}"
        # resuming without --run-name continues in the checkpoint's directory
        self.run_dir = Path(cfg.resume).parent if cfg.resume and not cfg.run_name else Path(cfg.out_dir) / name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        transform = self.variant.build_transform(cfg)
        self.train_ds, self.val_ds = build_datasets(cfg, transform)
        self.model: nn.Module = build_model(cfg.model, **model_kwargs(cfg)).to(self.device)
        self.loss_fn = SegmentationLoss(cfg.ce_weight, cfg.dice_weight)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scheduler = self._build_scheduler()
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp)
        self.start_epoch = 0
        self.best_metric = -math.inf
        self.best_epoch = -1
        self.comet = self._init_comet()
        if cfg.resume:
            self._load_checkpoint(Path(cfg.resume))
        (self.run_dir / "config.json").write_text(
            json.dumps({**asdict(cfg), "resolved_batch_size": cfg.resolved_batch_size(),
                        "resolved_jitter": _default_jitter(cfg), "device": str(self.device),
                        "variant_description": self.variant.description,
                        "consistency_weight_used": self.consistency_weight,
                        "n_parameters": sum(p.numel() for p in self.model.parameters())}, indent=2),
            encoding="utf-8",
        )

    # ------------------------------------------------------------------ setup
    def _build_scheduler(self):
        cfg = self.cfg
        if cfg.scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(1, cfg.epochs), eta_min=cfg.min_lr)
        if cfg.scheduler == "multistep":
            milestones = cfg.milestones or [max(1, cfg.epochs // 2)]
            return torch.optim.lr_scheduler.MultiStepLR(self.optimizer, milestones, gamma=cfg.gamma)
        if cfg.scheduler == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max", factor=cfg.gamma, patience=cfg.plateau_patience, min_lr=cfg.min_lr
            )
        if cfg.scheduler == "none":
            return None
        raise ValueError(f"Unknown scheduler {cfg.scheduler!r}")

    def _init_comet(self):
        if not self.cfg.comet:
            return None
        try:
            from comet_ml import Experiment  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise SystemExit("--comet requires `pip install comet_ml` (API key via COMET_API_KEY)") from exc
        exp = Experiment(project_name=self.cfg.comet_project)
        exp.set_name(self.run_dir.name)
        exp.log_parameters(asdict(self.cfg))
        return exp

    def _loader(self) -> DataLoader:
        g = torch.Generator()
        g.manual_seed(self.cfg.seed)
        workers = 0 if self.cfg.overfit_batches else self.cfg.num_workers
        return DataLoader(
            self.train_ds,
            batch_size=self.cfg.resolved_batch_size(),
            shuffle=not self.cfg.is_3d,  # 3D patches are sampled randomly anyway
            num_workers=workers,
            pin_memory=self.device.type == "cuda",
            drop_last=True,
            generator=g,
            # 2.5D: resample_epoch() mutates the dataset, workers must be re-created every epoch
            persistent_workers=workers > 0 and self.cfg.is_3d,
        )

    # ------------------------------------------------------------------ steps
    def _train_step(self, batch: dict[str, Any], step: int, n_steps: int) -> dict[str, float]:
        cfg = self.cfg
        images = batch["image"].to(self.device, non_blocking=True)
        masks = batch["mask"].to(self.device, non_blocking=True)
        with torch.autocast(self.device.type, enabled=self.amp):
            logits = self.model(images)
            loss, parts = self.loss_fn(logits, masks)
            consistency = 0.0
            if self.consistency_weight > 0:
                if "image_view2" not in batch:
                    raise KeyError("consistency_weight > 0 needs the variant transform to provide 'image_view2'")
                logits2 = self.model(batch["image_view2"].to(self.device, non_blocking=True))
                kl = consistency_kl_loss(_main(logits), _main(logits2))
                loss = loss + self.consistency_weight * kl
                consistency = float(kl.detach())
        self.scaler.scale(loss / cfg.grad_accum_steps).backward()
        if (step + 1) % cfg.grad_accum_steps == 0 or step + 1 == n_steps:
            if cfg.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
        return {"loss": float(loss.detach()), "ce": parts["ce"], "dice": parts["dice"], "consistency": consistency}

    def _run_epoch(self, batches) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        sums = {"loss": 0.0, "ce": 0.0, "dice": 0.0, "consistency": 0.0}
        n_steps = len(batches)
        for step, batch in enumerate(batches):
            out = self._train_step(batch, step, n_steps)
            if not math.isfinite(out["loss"]):
                raise FloatingPointError(f"Non-finite loss at step {step}: {out['loss']}")
            for k in sums:
                sums[k] += out[k]
        return {k: v / max(1, n_steps) for k, v in sums.items()}

    @torch.no_grad()
    def _overfit_dice(self, batches: list[dict[str, Any]]) -> float:
        self.model.eval()
        scores = []
        for batch in batches:
            with torch.autocast(self.device.type, enabled=self.amp):
                logits = _main(self.model(batch["image"].to(self.device)))
            scores.append(hard_dice(logits, batch["mask"].to(self.device)))
        self.model.train()
        return float(np.mean(scores))

    def validate(self) -> dict[str, Any]:
        rows = evaluate_model(
            self.model, self.val_ds, self.cfg.model, tuple(self.cfg.patch_size), self.cfg.sw_overlap,
            self.cfg.threshold, self.amp, self.cfg.max_val_rois,
        )
        return aggregate_metrics(rows, ci=False)

    # ------------------------------------------------------------------ checkpoints
    def _checkpoint(self, epoch: int) -> dict[str, Any]:
        return {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler": self.scaler.state_dict(),
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "config": asdict(self.cfg),
        }

    def _load_checkpoint(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        if self.scheduler is not None and ckpt.get("scheduler") is not None:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.start_epoch = int(ckpt["epoch"]) + 1
        self.best_metric = float(ckpt["best_metric"])
        self.best_epoch = int(ckpt["best_epoch"])
        print(f"Resumed from {path} at epoch {self.start_epoch}")

    def _log(self, row: dict[str, Any]) -> None:
        path = self.run_dir / "history.csv"
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=HISTORY_FIELDS)
            if new:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in HISTORY_FIELDS})
        if self.comet is not None:
            self.comet.log_metrics({k: v for k, v in row.items() if isinstance(v, (int, float))}, epoch=row["epoch"])

    # ------------------------------------------------------------------ main loop
    def fit(self) -> dict[str, Any]:
        cfg = self.cfg
        loader = self._loader()
        fixed: list[dict[str, Any]] | None = None
        if cfg.overfit_batches:
            if not cfg.is_3d:
                self.train_ds.resample_epoch(cfg.seed)
            it = iter(loader)
            fixed = [next(it) for _ in range(cfg.overfit_batches)]
        print(f"Run: {self.run_dir} | model={cfg.model} variant={cfg.variant} device={self.device} "
              f"amp={self.amp} batch={cfg.resolved_batch_size()} train_items={len(self.train_ds)} "
              f"val_rois={len(self.val_ds)}", flush=True)

        bad_rounds = 0
        for epoch in range(self.start_epoch, cfg.epochs):
            t0 = time.time()
            if fixed is None and not cfg.is_3d:
                self.train_ds.resample_epoch(cfg.seed + epoch)  # fresh negative slices every epoch
            train = self._run_epoch(fixed if fixed is not None else loader)
            row: dict[str, Any] = {
                "epoch": epoch, "lr": self.optimizer.param_groups[0]["lr"], "train_loss": train["loss"],
                "train_ce": train["ce"], "train_dice_loss": train["dice"], "train_consistency": train["consistency"],
            }
            metric = None
            if fixed is not None:
                metric = row["overfit_dice"] = self._overfit_dice(fixed)
            elif (epoch + 1) % cfg.val_every == 0 or epoch + 1 == cfg.epochs:
                t_val = time.time()
                s = self.validate()
                row["val_time_s"] = time.time() - t_val
                metric = s["voxel_positive_mean"]["dice"]["mean"]
                row.update(
                    val_dice=metric,
                    val_dice_global=s["voxel_global"]["dice"]["value"],
                    val_recall=s["voxel_positive_mean"]["recall"]["mean"],
                    val_precision=s["voxel_positive_mean"]["precision"]["mean"],
                    val_object_recall=s["objects"]["object_recall"],
                    val_fp_per_roi=s["objects"]["fp_per_roi"],
                    val_healthy_specificity=s["objects"]["healthy_roi_specificity"],
                )
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                if metric is not None:
                    self.scheduler.step(metric)
            elif self.scheduler is not None:
                self.scheduler.step()

            improved = metric is not None and metric > self.best_metric
            if improved:
                self.best_metric, self.best_epoch = metric, epoch
                bad_rounds = 0
            elif metric is not None:
                bad_rounds += 1
            row["epoch_time_s"] = time.time() - t0
            self._log(row)
            ckpt = self._checkpoint(epoch)
            torch.save(ckpt, self.run_dir / "last.pt")
            if improved:
                torch.save(ckpt, self.run_dir / "best.pt")

            msg = (f"epoch {epoch:4d} | loss {train['loss']:.4f} (ce {train['ce']:.4f}, dice {train['dice']:.4f}) "
                   f"| lr {row['lr']:.2e} | {row['epoch_time_s']:.0f}s")
            if metric is not None:
                label = "overfit_dice" if fixed is not None else "val_dice"
                msg += f" | {label} {metric:.4f}{' *' if improved else ''}"
            print(msg, flush=True)
            if cfg.early_stopping_patience and bad_rounds >= cfg.early_stopping_patience:
                print(f"Early stopping after {bad_rounds} validation rounds without improvement")
                break

        if self.comet is not None:
            self.comet.end()
        result = {"run_dir": str(self.run_dir), "best_metric": self.best_metric, "best_epoch": self.best_epoch}
        print(f"Done. best={self.best_metric:.4f} at epoch {self.best_epoch}. Checkpoints in {self.run_dir}")
        return result
