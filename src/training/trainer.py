"""Training loop for both models and the augmentation variants A-D.

* Optimiser: AdamW (Art. 8 Sec. III-D-1; Art. 3 Sec. 3.4 as given in the specification),
  default lr 1e-4 (Art. 8); scheduler: CosineAnnealingLR (default), MultiStepLR or
  ReduceLROnPlateau.
* Mixed precision (``torch.amp.autocast("cuda")`` + GradScaler), gradient accumulation,
  deterministic seeding (``seed=42``).
* Validation: full-ROI 3D inference on ``val`` after every ``val_every`` epochs; model
  selection: TWO best checkpoints from one training (decision P5, 2026-12-16) -
  ``best_loss.pt`` (lowest ``val_loss``, as in Art. 3) and ``best_dicef1.pt`` (highest
  ``val_dice_f1 = (val_dice + val_object_f1) / 2``: mean Dice over ROIs with a stone + object-level
  F1, sensitive to small stones and false alarms); early stopping only when NEITHER improves for
  ``early_stopping_patience`` validation rounds. Checkpoints in ``checkpoints/``,
  ``history.csv``, ``config.json`` in the run directory.

Augmentation variants (``VARIANTS``, ``src/training/augmentations.py``, ``docs/augmentacje.md``)
run on the GPU on the training batch only (never on val/test):

* ``A`` - no augmentation (baseline);
* ``B`` - classical random spatial + intensity augmentation;
* ``C`` - GIN + IPA (Art. 15), by default on top of B; two views per image and the loss of
  Art. 15 Eq. 3: ``Lseg(T1) + Lseg(T2) + consistency_weight * KL`` (``consistency_weight = 10``,
  Art. 15 Sec. III-D);
* ``D`` - BucketAugment (Art. 8): the bucket is switched after validation rounds based on
  the full-ROI validation loss (``val_loss``).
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
from src.training.comet_logger import CometLogger, sha256
from src.training.augmentations import (
    BucketAugmenter,
    ClassicAugConfig,
    ClassicAugmenter,
    GinIpaAugmenter,
    GinIpaConfig,
    describe,
)
from src.training.inference import evaluate_model, validation_loss
from src.training.losses import SegmentationLoss, consistency_kl_loss
from src.training.metrics import aggregate_metrics

Transform = Callable[[dict[str, Any]], dict[str, Any]]
Augmenter = Any  # ClassicAugmenter | GinIpaAugmenter | BucketAugmenter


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
    batch_size: int | None = None  # None -> 2 (3D) / 8 (2.5D), the same for all variants (D11)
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
    # validation rounds without improvement of ANY best-checkpoint criterion (BEST_TRACKERS) before
    # stopping; 50 x val_every 2 = 100 epochs -> only a really stalled training stops (D12); 0 = off
    early_stopping_patience: int = 50
    # data
    norm_mode: str = "minmax"
    num_workers: int = 4
    preload: bool = False
    patch_size: list[int] = field(default_factory=lambda: [96, 96, 96])  # 3D
    samples_per_epoch: int = 1000  # 3D
    fg_prob: float = 0.65  # 3D
    crop_size: list[int] = field(default_factory=lambda: [192, 192])  # 2.5D
    neg_to_pos_ratio: float = 1.5  # 2.5D
    slices_per_epoch: int | None = 4000  # 2.5D: 1600 positive + 2400 negative slices / epoch = 500 steps (D18); None = all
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
    consistency_weight: float | None = None  # None -> variant default (C: 10, Art. 15 Sec. III-D)
    # augmentation (variants B/C/D)
    aug_seed: int | None = None  # None -> seed
    lowres_prob: float = 0.0  # B/C: thick-slice simulation (own addition, off by default)
    c_with_classic: bool = True  # C = B + GIN/IPA (as in Art. 15 Sec. IV-A); False -> GIN/IPA only
    gin_layers: int = 4  # Art. 15 Tab. III
    gin_channels: int = 2  # Art. 15 Tab. III
    gin_kernels: list[int] = field(default_factory=lambda: [1])  # own choice; [1, 3] = original setting (ablation)
    ipa: bool = True  # False -> GIN only
    ipa_spacing: float = 0.25  # Art. 15 Sec. III-C-5
    bucket_count: int = 10  # Art. 8 Sec. III
    bucket_ops: int = 5  # Art. 8 Sec. III
    bucket_intensity_scale: float = 1.0  # multiplies additive intensity magnitudes of Art. 8 Tab. I
    bucket_ranges: str = "small_objects"  # "small_objects" (noise/smoothing softened) | "art8" (Tab. I)
    # validation
    val_every: int = 2  # also K of BucketAugment (variant D)
    sw_overlap: float = 0.5
    threshold: float = 0.5
    max_val_rois: int | None = None
    # misc
    overfit_batches: int = 0  # >0: sanity check, train on N fixed batches, no validation
    comet: bool = False
    comet_project: str = "kidney-master-thesis"
    comet_workspace: str = "jvsin"
    comet_offline: bool = False  # True: log to runs/<run>/comet_offline/*.zip, upload later (`comet upload`)
    comet_tags: list[str] = field(default_factory=list)
    resume: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    @property
    def is_3d(self) -> bool:
        return self.model == "resunet3d"

    def resolved_batch_size(self) -> int:
        """Default 2 (3D) / 8 (2.5D), the same for ALL variants so that A/B/C/D differ only in
        augmentation (same optimizer steps per epoch, same number of distinct images per step).
        2.5D uses 8 instead of 16 (Art. 2) because variant C doubles the forward batch (2 views)
        and 32 slabs of 3x192x192 exceed 8 GB VRAM; epoch time of A is unchanged (6.3 vs 6.2 min).
        Decision D11, docs/problemy_trening.md."""
        if self.batch_size:
            return self.batch_size
        return 2 if self.is_3d else 8


# --------------------------------------------------------------------------- variants


@dataclass(frozen=True)
class VariantSpec:
    """``build_augmenter`` returns a GPU batch augmenter (``None`` = no augmentation);
    ``build_transform`` is an optional per-sample CPU transform for the train dataset."""

    name: str
    description: str
    build_augmenter: Callable[[TrainConfig], Augmenter | None] = lambda cfg: None
    consistency_weight: float = 0.0
    build_transform: Callable[[TrainConfig], Transform | None] = lambda cfg: None


def _classic(cfg: TrainConfig) -> ClassicAugmenter:
    return ClassicAugmenter(ClassicAugConfig(p_lowres=cfg.lowres_prob))


def _gin_ipa(cfg: TrainConfig) -> GinIpaAugmenter:
    gin = GinIpaConfig(n_layers=cfg.gin_layers, hidden_channels=cfg.gin_channels,
                       kernel_sizes=tuple(int(k) for k in cfg.gin_kernels), ipa_spacing=cfg.ipa_spacing,
                       use_ipa=cfg.ipa)
    return GinIpaAugmenter(gin, _classic(cfg) if cfg.c_with_classic else None)


def _bucket(cfg: TrainConfig) -> BucketAugmenter:
    seed = cfg.aug_seed if cfg.aug_seed is not None else cfg.seed
    return BucketAugmenter(cfg.bucket_count, cfg.bucket_ops, seed=seed, intensity_scale=cfg.bucket_intensity_scale,
                           ranges=cfg.bucket_ranges)


VARIANTS: dict[str, VariantSpec] = {
    "A": VariantSpec("A", "baseline: no augmentation, Dice + CE"),
    "B": VariantSpec("B", "classical random spatial + intensity augmentation", _classic),
    "C": VariantSpec("C", "GIN + IPA (Art. 15), two views, Lseg(T1) + Lseg(T2) + 10 * KL", _gin_ipa, 10.0),
    "D": VariantSpec("D", "BucketAugment (Art. 8): 10 buckets x 5 ops, switched by validation loss", _bucket),
}


def register_variant(spec: VariantSpec) -> None:
    """Add a further variant (e.g. an ablation)."""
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
            slices_per_epoch=cfg.slices_per_epoch,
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


def split_views(out: torch.Tensor | list[torch.Tensor]) -> tuple[Any, Any]:
    """Split the output of a forward pass on ``cat([T1, T2])`` into the two views."""
    if isinstance(out, torch.Tensor):
        return tuple(out.chunk(2, dim=0))  # type: ignore[return-value]
    halves = [o.chunk(2, dim=0) for o in out]
    return [h[0] for h in halves], [h[1] for h in halves]


# best checkpoints: file stem -> (history column, higher is better) - decision P5, 2026-12-16
BEST_TRACKERS = {"best_loss": ("val_loss", False), "best_dicef1": ("val_dice_f1", True)}
OVERFIT_TRACKERS = {"best_overfit": ("overfit_dice", True)}  # sanity-check mode only

CHECKPOINT_DIR = "checkpoints"


def dataset_name(manifest: str | Path) -> str:
    """``chinese``, ``barlicki-main``, ``barlicki-test_extra``... (also used for eval folder names)."""
    path = Path(manifest).resolve()
    parts = path.parts
    if "datasets" in parts:
        rel = parts[parts.index("datasets") + 1: -1]
        if rel:
            return rel[0] + (f"-{rel[-1]}" if rel[-1] in ("main", "scanner_lightspeed", "test_extra") else "")
    return path.parent.name


def save_atomic(obj: Any, path: Path) -> None:
    """torch.save via a temporary file + os.replace: a kill / power loss during the save leaves the
    previous checkpoint intact instead of a truncated file (resume reads last.pt)."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fmt_duration(seconds: float) -> str:
    """``h:mm:ss`` (or ``m:ss`` under an hour)."""
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def dice_f1(val_dice: float | None, object_f1: float | None) -> float:
    """``(mean Dice over ROIs with a stone + object-level F1) / 2``; undefined parts count as 0."""
    parts = [v if v is not None and v == v else 0.0 for v in (val_dice, object_f1)]
    return 0.5 * (parts[0] + parts[1])


HISTORY_FIELDS = [
    "epoch", "lr", "train_loss", "train_ce", "train_dice_loss", "train_consistency",
    "val_loss", "val_dice_f1", "val_dice", "val_dice_global", "val_recall", "val_precision", "val_object_recall",
    "val_object_precision", "val_object_f1",
    "val_fp_per_roi", "val_healthy_specificity", "aug_bucket", "aug_reward", "overfit_dice",
    "val_time_s", "epoch_time_s",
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
        if cfg.resume and not cfg.run_name:  # continue in the checkpoint's run directory
            ckpt_dir = Path(cfg.resume).parent
            self.run_dir = ckpt_dir.parent if ckpt_dir.name == CHECKPOINT_DIR else ckpt_dir
        else:
            self.run_dir = Path(cfg.out_dir) / name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        transform = self.variant.build_transform(cfg)
        self.train_ds, self.val_ds = build_datasets(cfg, transform)
        self.augmenter = self.variant.build_augmenter(cfg)
        if self.consistency_weight > 0 and not getattr(self.augmenter, "dual_view", False):
            raise ValueError(f"consistency_weight > 0 needs a two-view variant (C), got {cfg.variant!r}")
        self.aug_gen = torch.Generator(device=self.device)
        self.aug_gen.manual_seed(cfg.aug_seed if cfg.aug_seed is not None else cfg.seed)
        self.model: nn.Module = build_model(cfg.model, **model_kwargs(cfg)).to(self.device)
        self.loss_fn = SegmentationLoss(cfg.ce_weight, cfg.dice_weight)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.trackers = OVERFIT_TRACKERS if cfg.overfit_batches else BEST_TRACKERS
        # "plateau" scheduler follows val_loss (overfit mode: overfit_dice)
        self.plateau_metric, self.maximize = ("overfit_dice", True) if cfg.overfit_batches else ("val_loss", False)
        self.scheduler = self._build_scheduler()
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp)
        self.start_epoch = 0
        self.best = {name: {"value": -math.inf if higher else math.inf, "epoch": -1}
                     for name, (_, higher) in self.trackers.items()}
        self.ckpt_dir = self.run_dir / CHECKPOINT_DIR
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        if cfg.resume:
            self._load_checkpoint(Path(cfg.resume))
        (self.run_dir / "config.json").write_text(
            json.dumps({**asdict(cfg), "resolved_batch_size": cfg.resolved_batch_size(),
                        "resolved_jitter": _default_jitter(cfg), "device": str(self.device),
                        "variant_description": self.variant.description,
                        "consistency_weight_used": self.consistency_weight,
                        "augmentation": describe(self.augmenter),
                        "n_parameters": sum(p.numel() for p in self.model.parameters())}, indent=2),
            encoding="utf-8",
        )
        env = self._environment()
        self.comet = self._init_comet(env)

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
                self.optimizer, mode="max" if self.maximize else "min", factor=cfg.gamma, patience=cfg.plateau_patience, min_lr=cfg.min_lr
            )
        if cfg.scheduler == "none":
            return None
        raise ValueError(f"Unknown scheduler {cfg.scheduler!r}")

    def _init_comet(self, env: dict[str, Any]) -> CometLogger | None:
        cfg = self.cfg
        if not cfg.comet:
            return None
        try:
            import comet_ml  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise SystemExit("--comet requires `pip install comet_ml` (requirements-train.txt)") from exc
        tags = [dataset_name(cfg.manifest), cfg.model, f"var{cfg.variant}", *cfg.comet_tags]
        logger = CometLogger(self.run_dir, self.run_dir.name, tags, cfg.comet_workspace, cfg.comet_project,
                             offline=cfg.comet_offline)
        if logger.active:
            logger.log_parameters({**asdict(cfg), "augmentation": describe(self.augmenter),
                                   "resolved_batch_size": cfg.resolved_batch_size(),
                                   "consistency_weight_used": self.consistency_weight})
            logger.log_others({**env, "trained_on": dataset_name(cfg.manifest), "run_dir": str(self.run_dir),
                               "n_train_items": len(self.train_ds), "n_val_rois": len(self.val_ds)})
            logger.log_asset(self.run_dir / "config.json")
            logger.log_asset(self.run_dir / "env.txt")
            print(f"Comet: {logger.url or logger.key}{' (offline)' if cfg.comet_offline else ''}", flush=True)
        return logger

    def _environment(self) -> dict[str, Any]:
        """Environment of the run (written to env.txt and Comet)."""
        import importlib.metadata as md
        import platform
        import socket
        import subprocess

        def git(*args: str) -> str:
            try:
                return subprocess.run(["git", *args], cwd=Path(__file__).resolve().parents[2], capture_output=True,
                                      text=True, timeout=10).stdout.strip()
            except Exception:  # noqa: BLE001
                return ""

        env = {
            "host": socket.gethostname(), "platform": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "n_parameters": sum(p.numel() for p in self.model.parameters()),
        }
        packages = sorted(f"{d.metadata['Name']}=={d.version}" for d in md.distributions() if d.metadata["Name"])
        lines = [f"{k}: {v}" for k, v in env.items()] + ["", "packages:"] + packages
        (self.run_dir / "env.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return env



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
        images = batch["image"].to(self.device, non_blocking=True).float()
        masks = batch["mask"].to(self.device, non_blocking=True)
        views = None
        if self.augmenter is not None:
            with torch.no_grad():
                out, masks = self.augmenter(images, masks, self.aug_gen)
            if getattr(self.augmenter, "dual_view", False):
                views = out
            else:
                images = out
        consistency = 0.0
        with torch.autocast(self.device.type, enabled=self.amp):
            if views is None:
                logits = self.model(images)
                loss, parts = self.loss_fn(logits, masks)
            else:
                # Art. 15 Eq. 3: Lseg(f(T1 x), y) + Lseg(f(T2 x), y) + lambda * KL(p1 || p2);
                # one forward pass on [T1; T2] (InstanceNorm: samples do not interact).
                logits1, logits2 = split_views(self.model(torch.cat(views, dim=0)))
                loss1, parts1 = self.loss_fn(logits1, masks)
                loss2, parts2 = self.loss_fn(logits2, masks)
                loss = loss1 + loss2
                parts = {k: (parts1[k] + parts2[k]) / 2.0 for k in parts1}  # logged per view
                if self.consistency_weight > 0:
                    kl = consistency_kl_loss(_main(logits1), _main(logits2))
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

    def _run_epoch(self, batches, epoch: int | None = None) -> dict[str, float]:
        """One pass over ``batches``; with ``epoch`` given, prints progress at 25 / 50 / 75 % of the steps."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        sums = {"loss": 0.0, "ce": 0.0, "dice": 0.0, "consistency": 0.0}
        n_steps = len(batches)
        marks = {max(1, round(n_steps * q)) for q in (0.25, 0.5, 0.75)} if epoch is not None and n_steps >= 8 else set()
        t0 = time.time()
        for step, batch in enumerate(batches):
            out = self._train_step(batch, step, n_steps)
            if not math.isfinite(out["loss"]):
                raise FloatingPointError(f"Non-finite loss at step {step}: {out['loss']}")
            for k in sums:
                sums[k] += out[k]
            if step + 1 in marks:
                elapsed = time.time() - t0
                left = elapsed / (step + 1) * (n_steps - step - 1)
                print(f"epoch {epoch:4d} [{step + 1:>{len(str(n_steps))}}/{n_steps}] loss {sums['loss'] / (step + 1):.4f} "
                      f"| {fmt_duration(elapsed)} elapsed, ~{fmt_duration(left)} left", flush=True)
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
            self.cfg.threshold, self.amp, self.cfg.max_val_rois, with_loss=True, progress="validation",
        )
        summary = aggregate_metrics(rows, ci=False)
        summary["val_loss"] = validation_loss(rows, self.cfg.ce_weight, self.cfg.dice_weight)["loss"]
        return summary

    # ------------------------------------------------------------------ checkpoints
    def _checkpoint(self, epoch: int) -> dict[str, Any]:
        return {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler": self.scaler.state_dict(),
            "best": {name: dict(entry) for name, entry in self.best.items()},
            "trackers": {name: list(spec) for name, spec in self.trackers.items()},
            "config": asdict(self.cfg),
            "augmenter": self.augmenter.state_dict() if hasattr(self.augmenter, "state_dict") else None,
        }

    def _load_checkpoint(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        if self.scheduler is not None and ckpt.get("scheduler") is not None:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.start_epoch = int(ckpt["epoch"]) + 1
        for name, entry in (ckpt.get("best") or {}).items():
            if name in self.best:
                self.best[name] = {"value": float(entry["value"]), "epoch": int(entry["epoch"])}
        if ckpt.get("augmenter") is not None and hasattr(self.augmenter, "load_state_dict"):
            self.augmenter.load_state_dict(ckpt["augmenter"])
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
            self.comet.log_metrics({k: v for k, v in row.items() if k != "epoch"}, epoch=row["epoch"])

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
        epoch = self.start_epoch - 1  # last finished epoch (also if the loop does not run)
        for epoch in range(self.start_epoch, cfg.epochs):
            t0 = time.time()
            if fixed is None and not cfg.is_3d:
                self.train_ds.resample_epoch(cfg.seed + epoch)  # fresh negative slices every epoch
            train = self._run_epoch(fixed if fixed is not None else loader, None if fixed is not None else epoch)
            row: dict[str, Any] = {
                "epoch": epoch, "lr": self.optimizer.param_groups[0]["lr"], "train_loss": train["loss"],
                "train_ce": train["ce"], "train_dice_loss": train["dice"], "train_consistency": train["consistency"],
            }
            if fixed is not None:
                row["overfit_dice"] = self._overfit_dice(fixed)
            elif (epoch + 1) % cfg.val_every == 0 or epoch + 1 == cfg.epochs:
                t_val = time.time()
                s = self.validate()
                row["val_time_s"] = time.time() - t_val
                val_dice = s["voxel_positive_mean"]["dice"]["mean"]
                object_f1 = s["objects"]["object_f1"]
                if hasattr(self.augmenter, "update"):  # Variant D: BucketAugment reward (Art. 8 Alg. 1)
                    step = self.augmenter.update(s["val_loss"], epoch)
                    row.update(aug_bucket=step["bucket"], aug_reward=step["reward"])
                    (self.run_dir / "bucket_augment.json").write_text(
                        json.dumps(self.augmenter.state_dict(), indent=2), encoding="utf-8")
                row.update(
                    val_loss=s["val_loss"],
                    val_dice_f1=dice_f1(val_dice, object_f1),
                    val_dice=val_dice,
                    val_dice_global=s["voxel_global"]["dice"]["value"],
                    val_recall=s["voxel_positive_mean"]["recall"]["mean"],
                    val_precision=s["voxel_positive_mean"]["precision"]["mean"],
                    val_object_recall=s["objects"]["object_recall"],
                    val_object_precision=s["objects"]["object_precision"],
                    val_object_f1=object_f1,
                    val_fp_per_roi=s["objects"]["fp_per_roi"],
                    val_healthy_specificity=s["objects"]["healthy_roi_specificity"],
                )
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                if row.get(self.plateau_metric) is not None:
                    self.scheduler.step(row[self.plateau_metric])
            elif self.scheduler is not None:
                self.scheduler.step()

            validated = any(row.get(column) is not None for column, _ in self.trackers.values())
            improved: list[str] = []
            for name, (column, higher) in self.trackers.items():
                value = row.get(column)
                if value is None or value != value:
                    continue
                if value > self.best[name]["value"] if higher else value < self.best[name]["value"]:
                    self.best[name] = {"value": float(value), "epoch": epoch}
                    improved.append(name)
            if improved:
                bad_rounds = 0
            elif validated:
                bad_rounds += 1
            row["epoch_time_s"] = time.time() - t0
            self._log(row)
            ckpt = self._checkpoint(epoch)
            save_atomic(ckpt, self.ckpt_dir / "last.pt")
            for name in improved:
                save_atomic(ckpt, self.ckpt_dir / f"{name}.pt")
                if self.comet is not None:  # new best -> upload right away, overwriting the previous version
                    column = self.trackers[name][0]
                    self.comet.log_model(name, self.ckpt_dir / f"{name}.pt", {
                        "epoch": epoch, "criterion": column, "value": self.best[name]["value"]})
                    self.comet.log_others({f"{name}_epoch": epoch, f"{name}_{column}": self.best[name]["value"]})

            msg = (f"epoch {epoch:4d} | loss {train['loss']:.4f} (ce {train['ce']:.4f}, dice {train['dice']:.4f}) "
                   f"| lr {row['lr']:.2e} | {row['epoch_time_s']:.0f}s")
            for name, (column, _) in self.trackers.items():
                if row.get(column) is not None:
                    msg += f" | {column} {row[column]:.4f}{' *' if name in improved else ''}"
            print(msg, flush=True)
            if cfg.early_stopping_patience and bad_rounds >= cfg.early_stopping_patience:
                print(f"Early stopping after {bad_rounds} validation rounds without improvement of "
                      f"{' or '.join(c for c, _ in self.trackers.values())}")
                break

        if self.comet is not None:
            # final upload: last.pt (full, resumable); best only if it differs from the last uploaded one
            # (e.g. after a resume) - re-sending the same file right after the epoch upload made Comet keep
            # two copies (concurrent uploads of one model name)
            for name, (column, _) in self.trackers.items():
                best_file = self.ckpt_dir / f"{name}.pt"
                if best_file.exists() and self.comet.uploads.get(name, {}).get("sha256") != sha256(best_file):
                    self.comet.log_model(name, best_file, {
                        "epoch": self.best[name]["epoch"], "criterion": column, "value": self.best[name]["value"]})
            self.comet.log_model("last", self.ckpt_dir / "last.pt", {"epoch": epoch, "final": True})
            self.comet.log_asset(self.run_dir / "history.csv")
            self.comet.log_asset(self.run_dir / "bucket_augment.json")  # variant D (no-op otherwise)
            report = self.comet.end()
            print(f"Comet: upload status = {report.get('status')} ({self.run_dir / 'comet_upload.json'})", flush=True)
        first = next(iter(self.best))
        result = {"run_dir": str(self.run_dir), "best": self.best,
                  "best_epoch": self.best[first]["epoch"], "best_metric": self.best[first]["value"]}
        summary = ", ".join(f"{name} ({self.trackers[name][0]}={entry['value']:.4f}, epoch {entry['epoch']})"
                            for name, entry in self.best.items())
        print(f"Done. {summary}. Checkpoints in {self.ckpt_dir}")
        return result
