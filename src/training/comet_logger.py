"""Comet (comet.com) logging for training and evaluation runs.

One training run = one Comet experiment (workspace ``jvsin``, project ``kidney-master-thesis``):

* name = run name (e.g. ``chinese_resunet3d_varA``), tags = training dataset, model, variant, plan;
* parameters = the whole ``TrainConfig`` + augmentation description; "other" = git commit, host,
  GPU, torch version, number of parameters;
* metrics after every epoch / validation (x axis = epoch): the columns of ``history.csv``;
* models (Comet "Models" tab, downloadable):
  - ``best_loss`` / ``best_dicef1``: the full ``checkpoints/<name>.pt`` (~135 MB for the 3D model),
    each uploaded after every new best epoch of its criterion and **overwriting** the previous one;
  - ``last``: the full ``checkpoints/last.pt`` (with optimizer state, resumable), uploaded when the
    training ends;
  every upload carries metadata (epoch, metric, size, SHA-256);
* after the run: Comet upload is awaited and verified through the REST API (file present with the
  local size) -> ``comet_upload.json`` in the run directory;
* evaluation results (``scripts/evaluate.py --comet``) go to the same experiment (metrics named
  ``<dataset>_<split>_<checkpoint>_<metric>`` + ``summary.json`` / ``per_roi_metrics.csv`` assets).

The API key is NEVER stored in the repository: ``COMET_API_KEY`` environment variable or the
git-ignored ``.comet.config`` in the repository root (template: ``comet.config.example``).

Comet must never break a training: every call is wrapped, failures become warnings and the local
files stay the source of truth (``scripts/comet_upload.py`` re-uploads / re-verifies later).
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
import warnings
from pathlib import Path
from typing import Any, Callable, Mapping

DEFAULT_WORKSPACE = "jvsin"
DEFAULT_PROJECT = "kidney-master-thesis"
EXPERIMENT_FILE = "comet_experiment.json"
UPLOAD_REPORT = "comet_upload.json"
OFFLINE_DIR = "comet_offline"
FLUSH_TIMEOUT_S = 900  # max wait for a previous model upload before sending a new version


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def flatten(data: Mapping[str, Any], prefix: str = "", sep: str = "/") -> dict[str, Any]:
    """Nested dict -> flat ``{"a/b": v}`` (lists of scalars kept as strings for Comet parameters)."""
    out: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}{sep}{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            out.update(flatten(value, name, sep))
        elif isinstance(value, (list, tuple)):
            out[name] = json.dumps(value) if any(isinstance(v, (list, tuple, Mapping)) for v in value) else list(value)
        else:
            out[name] = value
    return out


def _warn(action: str, exc: BaseException) -> None:
    warnings.warn(f"Comet: {action} failed ({type(exc).__name__}: {exc}) - training continues, local files are kept",
                  stacklevel=3)


class CometLogger:
    """Thin, failure-tolerant wrapper around a ``comet_ml`` experiment bound to one run directory."""

    def __init__(self, run_dir: Path, name: str, tags: list[str], workspace: str = DEFAULT_WORKSPACE,
                 project: str = DEFAULT_PROJECT, offline: bool = False, mode: str = "get_or_create") -> None:
        self.run_dir = Path(run_dir)
        self.offline = offline
        self.workspace = workspace = workspace or DEFAULT_WORKSPACE
        self.project = project = project or DEFAULT_PROJECT
        self.experiment: Any = None
        self.key: str | None = None
        self.url: str | None = None
        self.uploads: dict[str, dict[str, Any]] = {}
        info_path = self.run_dir / EXPERIMENT_FILE
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
        self.key = info.get("experiment_key") or uuid.uuid4().hex  # same key -> resumed run continues
        try:
            import comet_ml
            from comet_ml import ExperimentConfig

            config = ExperimentConfig(
                name=name, tags=tags, parse_args=False, auto_param_logging=False, auto_metric_logging=False,
                log_graph=False, log_code=False, display_summary_level=0,  # code: git commit in "other"
                offline_directory=str(self.run_dir / OFFLINE_DIR) if offline else None,
            )
            self.experiment = comet_ml.start(workspace=workspace, project_name=project, experiment_key=self.key,
                                             mode=mode, online=not offline, experiment_config=config)
            self.key = self.experiment.get_key()
            self.url = getattr(self.experiment, "url", None)
            if name:  # ExperimentConfig(name=...) is ignored when the process already had an experiment
                self.experiment.set_name(name)
            info_path.parent.mkdir(parents=True, exist_ok=True)
            info_path.write_text(json.dumps({"experiment_key": self.key, "url": self.url, "workspace": workspace,
                                             "project": project, "offline": offline, "name": name}, indent=2),
                                 encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 - Comet must never stop the training
            _warn("start", exc)
            self.experiment = None

    @property
    def active(self) -> bool:
        return self.experiment is not None

    def _call(self, action: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if self.experiment is None:
            return None
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            _warn(action, exc)
            return None

    # ------------------------------------------------------------------ logging
    def log_parameters(self, params: Mapping[str, Any]) -> None:
        if self.active:
            self._call("log_parameters", self.experiment.log_parameters, flatten(params))

    def log_others(self, others: Mapping[str, Any]) -> None:
        if self.active:
            self._call("log_others", self.experiment.log_others, dict(others))

    def log_metrics(self, metrics: Mapping[str, Any], epoch: int | None = None, prefix: str | None = None) -> None:
        if not self.active:
            return
        values = {k: float(v) for k, v in metrics.items()
                  if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v}  # drop NaN / None
        self._call("log_metrics", self.experiment.log_metrics, values, prefix=prefix, step=epoch, epoch=epoch)

    def log_asset(self, path: str | Path, file_name: str | None = None) -> None:
        if self.active and Path(path).exists():
            self._call("log_asset", self.experiment.log_asset, str(path), file_name=file_name, overwrite=True)

    # ------------------------------------------------------------------ models
    def log_model(self, model_name: str, path: str | Path, metadata: Mapping[str, Any] | None = None) -> None:
        """Upload (overwrite) one file as Comet model ``model_name``; remembers size and SHA-256 for verification."""
        path = Path(path)
        if not path.exists():
            return
        record = {"file": path.name, "local_path": str(path), "local_size": path.stat().st_size,
                  "sha256": sha256(path), "uploaded_at": time.strftime("%Y-%m-%d %H:%M:%S"), **(metadata or {})}
        if self.active and model_name in self.uploads:
            # wait until the previous upload of this model has reached the server: concurrent uploads of one
            # model name finish in arbitrary order and an OLDER file could win (seen in testing)
            self._call(f"flush before {model_name}", self.experiment.flush, timeout=FLUSH_TIMEOUT_S)
        self.uploads[model_name] = record
        if self.active:
            self._call(f"log_model({model_name})", self.experiment.log_model, model_name, str(path),
                       file_name=path.name, overwrite=True, metadata=record)

    # ------------------------------------------------------------------ finish
    def end(self, verify: bool = True, api_factory: Callable[[], Any] | None = None,
            retries: int = 6, wait_s: float = 10.0, write_report: bool = True) -> dict[str, Any]:
        """Flush uploads (``experiment.end``), verify models through the REST API, write ``comet_upload.json``."""
        report: dict[str, Any] = {"experiment_key": self.key, "url": self.url, "workspace": self.workspace,
                                  "project": self.project, "offline": self.offline, "models": dict(self.uploads)}
        if self.active:
            self._call("end", self.experiment.end)
        if not self.active:
            report["status"] = "not_started"
        elif self.offline:
            report["status"] = "offline"
            report["note"] = (f"Offline archive in {self.run_dir / OFFLINE_DIR}; upload it later with "
                              "`comet upload <file.zip>` and run scripts/comet_upload.py --verify-only")
        elif verify and self.uploads:
            report.update(verify_models(self.key, self.uploads, api_factory, retries, wait_s))
        else:
            report["status"] = "uploaded_not_verified"
        if write_report:
            (self.run_dir / UPLOAD_REPORT).write_text(json.dumps(report, indent=2), encoding="utf-8")
        self.experiment = None
        return report


def verify_models(experiment_key: str | None, uploads: Mapping[str, Mapping[str, Any]],
                  api_factory: Callable[[], Any] | None = None, retries: int = 6,
                  wait_s: float = 10.0) -> dict[str, Any]:
    """Check through the Comet REST API that every uploaded model is on the server with the CONTENT of the local
    file: the SHA-256 stored in the remote file's metadata must equal the local SHA-256 (all checkpoints have the
    same size, so a size check alone cannot tell an older version from the current one)."""
    result: dict[str, Any] = {"models": {name: dict(rec) for name, rec in uploads.items()}}
    try:
        if api_factory is None:
            import comet_ml

            api_factory = comet_ml.API
        experiment = api_factory().get_experiment_by_key(experiment_key)
        pending = set(uploads)
        for attempt in range(retries):
            for name in sorted(pending):
                assets = experiment.get_model_asset_list(name) or []
                remote = [a for a in assets if a.get("fileName") == uploads[name]["file"]]
                matches = []
                for asset in remote:
                    meta = asset.get("metadata") or {}
                    if isinstance(meta, str):
                        try:
                            meta = json.loads(meta)
                        except ValueError:
                            meta = {}
                    matches.append((int(asset.get("fileSize", -1)), meta.get("sha256"), meta.get("epoch")))
                ok = len(remote) == 1 and matches[0][0] == int(uploads[name]["local_size"]) \
                    and matches[0][1] == uploads[name].get("sha256")
                result["models"][name].update(
                    remote_files=len(remote), remote_size=matches[0][0] if matches else None,
                    remote_sha256=matches[0][1] if matches else None, remote_epoch=matches[0][2] if matches else None,
                    verified=ok)
                if ok:
                    pending.discard(name)
            if not pending:
                break
            if attempt + 1 < retries:
                time.sleep(wait_s)  # the server may still be processing the upload
        result["status"] = "verified" if not pending else "verification_failed"
        if pending:
            result["missing_or_wrong_size"] = sorted(pending)
    except Exception as exc:  # noqa: BLE001
        result["status"] = "verification_error"
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def reopen(run_dir: Path) -> CometLogger | None:
    """Re-open the run's existing experiment (e.g. for evaluation results); ``None`` if the run had no Comet."""
    info_path = Path(run_dir) / EXPERIMENT_FILE
    if not info_path.exists():
        return None
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("offline"):
        warnings.warn("Comet: the training ran offline - evaluation results are kept locally only", stacklevel=2)
        return None
    return CometLogger(Path(run_dir), info.get("name", Path(run_dir).name), [], info.get("workspace", DEFAULT_WORKSPACE),
                       info.get("project", DEFAULT_PROJECT), offline=False, mode="get")
