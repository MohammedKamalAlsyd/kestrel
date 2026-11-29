"""Lean DagsHub / MLflow experiment tracker and GitHub snapshot exporter for Kestrel.

Logs directly to DagsHub hosted MLflow (`https://dagshub.com/<owner>/<repo>.mlflow`) or any
`MLFLOW_TRACKING_URI` (no local server daemon or manual syncing needed). Checkpoint I/O and
Hugging Face Hub uploads are handled by `kestrel.utils.train.checkpoint`.
"""

from __future__ import annotations

import csv
import inspect
import json
import math
import os
import platform
import subprocess
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from kestrel.config.tracking import DEFAULT_EXPERIMENT_NAME, TrackingConfig
from kestrel.utils.train.checkpoint import (
    push_checkpoint_to_hub,
    unwrap_model,
)

MAX_MLFLOW_PARAM_LEN = 500


def configure_dagshub_tracking(dagshub_repo: str | None = None, token: str | None = None) -> str | None:
    """Wire DagsHub MLflow env credentials (`DAGSHUB_TOKEN`) and return the tracking URI.

    Returns `None` (falling back to offline SQLite) when no DagsHub auth token is available,
    preventing unauthenticated HTTP 403 errors on `/mlflow/experiments/create`.
    """
    repo = (dagshub_repo or os.environ.get("DAGSHUB_REPO") or "").strip()
    if not repo:
        owner = os.environ.get("DAGSHUB_REPO_OWNER", "").strip()
        name = os.environ.get("DAGSHUB_REPO_NAME", "").strip()
        if owner and name:
            repo = f"{owner}/{name}"

    auth_token = (
        token
        or os.environ.get("DAGSHUB_TOKEN")
        or os.environ.get("DAGSHUB_USER_TOKEN")
        or os.environ.get("MLFLOW_TRACKING_PASSWORD")
        or ""
    ).strip()
    if auth_token:
        os.environ["MLFLOW_TRACKING_PASSWORD"] = auth_token

    if not repo:
        return None
    if "/" not in repo:
        raise ValueError(f"Expected DagsHub repo in 'owner/repo' format, got '{repo}'")
    if not auth_token:
        warnings.warn(
            f"DagsHub repo '{repo}' is configured but DAGSHUB_TOKEN is missing; "
            "falling back to local offline SQLite MLflow tracking.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    owner, repo_name = (part.strip() for part in repo.split("/", 1))
    username = (os.environ.get("MLFLOW_TRACKING_USERNAME") or os.environ.get("DAGSHUB_USERNAME") or owner).strip()
    os.environ["MLFLOW_TRACKING_USERNAME"] = username
    return f"https://dagshub.com/{owner}/{repo_name}.mlflow"


def resolve_tracking_uri(
    tracking_uri: str | None = None,
    dagshub_repo: str | None = None,
    storage_dir: str | Path = "artifacts/mlflow",
) -> str:
    """Resolve MLflow URI: explicit `tracking_uri` -> DagsHub -> `MLFLOW_TRACKING_URI` -> offline SQLite."""
    dagshub_uri = configure_dagshub_tracking(dagshub_repo=dagshub_repo)
    uri = (tracking_uri or dagshub_uri or os.environ.get("MLFLOW_TRACKING_URI") or "").strip()
    if uri:
        return uri

    root = Path(storage_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(root / 'mlflow.db').as_posix()}"


def ensure_experiment(
    tracking_uri: str,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    artifact_location: str | None = None,
) -> str:
    """Create or retrieve the MLflow experiment on the active tracking server."""
    import mlflow
    from mlflow.exceptions import MlflowException

    mlflow.set_tracking_uri(tracking_uri)
    try:
        existing = mlflow.get_experiment_by_name(experiment_name)
        if existing is not None:
            return str(existing.experiment_id)
        return str(
            mlflow.create_experiment(
                name=experiment_name,
                artifact_location=artifact_location,
                tags={"project": "kestrel"},
            )
        )
    except MlflowException as exc:
        if any(code in str(exc) for code in ("403", "404")) and "dagshub.com" in tracking_uri:
            user = os.environ.get("MLFLOW_TRACKING_USERNAME", "<unset>")
            raise MlflowException(
                f"DagsHub returned HTTP 403/404 for '{tracking_uri}' (username='{user}'). "
                "Verify that: (1) the repo exists at that exact URL on dagshub.com, "
                "(2) DAGSHUB_USERNAME matches your DagsHub account, and (3) DAGSHUB_TOKEN is valid. "
                "Or set tracking.dagshub_repo=null to log locally to SQLite."
            ) from exc
        raise


def flatten_dict(data: dict[str, Any], prefix: str = "", sep: str = ".") -> dict[str, str]:
    """Flatten nested config dicts into MLflow-safe string params (<=500 chars each)."""
    flat: dict[str, str] = {}
    for key, val in data.items():
        full_key = f"{prefix}{sep}{key}" if prefix else str(key)
        if isinstance(val, dict):
            flat.update(flatten_dict(val, prefix=full_key, sep=sep))
        elif isinstance(val, (list, tuple)):
            flat[full_key] = json.dumps(val)[:MAX_MLFLOW_PARAM_LEN]
        elif val is None:
            flat[full_key] = "null"
        else:
            flat[full_key] = str(val)[:MAX_MLFLOW_PARAM_LEN]
    return flat


def _git_provenance() -> dict[str, str]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True).strip())
        return {"git_commit": sha, "git_branch": branch, "git_dirty": str(dirty).lower()}
    except Exception:
        return {}


def _hardware_tags() -> dict[str, str]:
    tags = {
        "os": platform.system(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()).lower(),
    }
    if torch.cuda.is_available():
        tags["gpu_name"] = torch.cuda.get_device_name(0)
        tags["gpu_count"] = str(torch.cuda.device_count())
    return tags


def _clean_run_name(name: str) -> str:
    cleaned = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name.strip())
    return cleaned.strip("_.") or "kestrel_run"


class KestrelMLflowTracker:
    """Context-managed DagsHub/MLflow logger with HF Hub cross-linking and GitHub snapshots."""

    def __init__(self, cfg: TrackingConfig) -> None:
        self.cfg = cfg
        self.enabled = cfg.enabled
        self.tracking_uri: str | None = None
        self.experiment_id: str | None = None
        self.run_id: str | None = None
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_name = _clean_run_name(cfg.run_name or f"{stamp}_{cfg.blueprint}_{cfg.track}")
        self._active_run: Any = None
        self._mlflow: Any = None
        self._history: list[dict[str, Any]] = []
        self._param_counts: dict[str, int] = {}
        self._git_info: dict[str, str] = {}
        self._hf_hub_info: dict[str, str] = {}
        self._existing_params: dict[str, str] = {}

    def __enter__(self) -> KestrelMLflowTracker:
        if not self.enabled:
            return self

        import mlflow

        self._mlflow = mlflow
        self.tracking_uri = resolve_tracking_uri(
            tracking_uri=self.cfg.tracking_uri,
            dagshub_repo=self.cfg.dagshub_repo,
            storage_dir=self.cfg.storage_dir,
        )
        artifact_loc = None
        if self.tracking_uri.startswith("sqlite:///"):
            art_dir = Path(self.cfg.storage_dir).resolve() / "artifacts"
            art_dir.mkdir(parents=True, exist_ok=True)
            artifact_loc = art_dir.as_uri()

        try:
            self.experiment_id = ensure_experiment(
                self.tracking_uri,
                experiment_name=self.cfg.experiment_name,
                artifact_location=artifact_loc,
            )
        except Exception as exc:
            if "dagshub.com" not in self.tracking_uri:
                raise
            warnings.warn(
                f"Remote DagsHub MLflow failed ({exc}); falling back to local SQLite so training can continue.",
                RuntimeWarning,
                stacklevel=2,
            )
            root = Path(self.cfg.storage_dir).resolve()
            root.mkdir(parents=True, exist_ok=True)
            self.tracking_uri = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
            art_dir = root / "artifacts"
            art_dir.mkdir(parents=True, exist_ok=True)
            self.experiment_id = ensure_experiment(
                self.tracking_uri,
                experiment_name=self.cfg.experiment_name,
                artifact_location=art_dir.as_uri(),
            )
        mlflow.set_experiment(self.cfg.experiment_name)

        self._git_info = _git_provenance()
        tags = {
            "project": "kestrel",
            "stage": self.cfg.stage,
            "track": self.cfg.track,
            "blueprint": self.cfg.blueprint,
            **_hardware_tags(),
            **self._git_info,
            **self.cfg.tags,
        }
        self._existing_params = {}
        if self.cfg.resume_run_id:
            try:
                self._active_run = mlflow.start_run(run_id=self.cfg.resume_run_id)
                self.run_id = str(self._active_run.info.run_id)
                if getattr(self._active_run.info, "run_name", None):
                    self.run_name = str(self._active_run.info.run_name)
                self._existing_params = dict(getattr(self._active_run.data, "params", {}) or {})
                mlflow.set_tags({**tags, "resumed": "true"})
                return self
            except Exception as exc:
                warnings.warn(
                    f"Could not resume MLflow run '{self.cfg.resume_run_id}' ({exc}); starting a new run.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        self._active_run = mlflow.start_run(run_name=self.run_name, tags=tags)
        self.run_id = str(self._active_run.info.run_id)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.enabled and self._mlflow is not None and self._active_run is not None:
            self._mlflow.end_run(status="FAILED" if exc_type is not None else "FINISHED")
            self._active_run = None

    def log_configs(self, model_config: dict[str, Any], train_config: dict[str, Any]) -> None:
        """Log flattened params and raw JSON config artifacts."""
        if not self.enabled or self._mlflow is None:
            return

        flat = {**flatten_dict(model_config, prefix="model"), **flatten_dict(train_config, prefix="train")}
        # MLflow forbids mutating already-logged params when resuming an existing run
        items = [(k, v) for k, v in flat.items() if k not in self._existing_params]
        for idx in range(0, len(items), 100):
            batch = dict(items[idx : idx + 100])
            self._mlflow.log_params(batch)
            self._existing_params.update(batch)

        with tempfile.TemporaryDirectory(prefix="kestrel_cfg_") as tmp:
            p = Path(tmp)
            (p / "model_config.json").write_text(json.dumps(model_config, indent=2, default=str) + "\n", encoding="utf-8")
            (p / "train_config.json").write_text(json.dumps(train_config, indent=2, default=str) + "\n", encoding="utf-8")
            self._mlflow.log_artifacts(str(p), artifact_path="configs")

    def log_model_summary(self, model: nn.Module) -> dict[str, int]:
        """Compute and log unique total and active parameter counts."""
        raw = unwrap_model(model)
        total = sum(p.numel() for p in set(raw.parameters()))
        active = int(raw.count_active_parameters()) if hasattr(raw, "count_active_parameters") else total
        self._param_counts = {"total": total, "active": active}
        if self.enabled and self._mlflow is not None:
            new_params = {
                f"params.{k}": str(v) for k, v in self._param_counts.items() if f"params.{k}" not in self._existing_params
            }
            if new_params:
                self._mlflow.log_params(new_params)
                self._existing_params.update(new_params)
        return dict(self._param_counts)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log finite scalar metrics to MLflow and buffer them for `history.csv`."""
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and math.isfinite(float(v))}
        if not clean:
            return
        self._history.append({"step": step if step is not None else -1, **clean})
        if self.enabled and self._mlflow is not None:
            self._mlflow.log_metrics(clean, step=step)

    def log_model(
        self,
        model: nn.Module,
        *,
        model_name: str = "kestrel_model",
        step: int = 0,
        extra_metadata: dict[str, Any] | None = None,
        hf_checkpoint_dir: str | Path | None = None,
    ) -> Any:
        """Optionally log PyTorch weights directly to MLflow (off by default when pushing to HF Hub)."""
        if not self.enabled or self._mlflow is None or not self.cfg.log_model_to_mlflow:
            return None

        import mlflow.pytorch

        raw = unwrap_model(model)
        was_training = raw.training
        first_param = next(raw.parameters(), None)
        orig_device = first_param.device if first_param is not None else torch.device("cpu")
        raw.eval()

        sig = inspect.signature(mlflow.pytorch.log_model)
        kwargs: dict[str, Any] = {
            "pip_requirements": [f"torch=={torch.__version__.split('+')[0]}", "transformers>=4.40"],
            ("name" if "name" in sig.parameters else "artifact_path"): model_name,
        }
        if "step" in sig.parameters:
            kwargs["step"] = step
        if "metadata" in sig.parameters and extra_metadata:
            kwargs["metadata"] = extra_metadata
        if self.cfg.registered_model_name:
            kwargs["registered_model_name"] = self.cfg.registered_model_name

        try:
            if orig_device.type != "cpu":
                raw.to("cpu")
            model_info = mlflow.pytorch.log_model(raw, **kwargs)
            if self.cfg.log_hf_checkpoint_artifact and hasattr(raw, "save_pretrained"):
                if hf_checkpoint_dir is not None and Path(hf_checkpoint_dir).is_dir():
                    self._mlflow.log_artifacts(str(hf_checkpoint_dir), artifact_path="hf_checkpoint")
                else:
                    with tempfile.TemporaryDirectory(prefix="kestrel_hf_") as tmp:
                        raw.save_pretrained(tmp)
                        self._mlflow.log_artifacts(tmp, artifact_path="hf_checkpoint")
        finally:
            if orig_device.type != "cpu":
                raw.to(orig_device)
            if was_training:
                raw.train()

        return model_info

    def publish_to_hub(
        self,
        model: nn.Module,
        *,
        model_config: dict[str, Any],
        train_config: dict[str, Any],
        final_metrics: dict[str, Any],
        hf_checkpoint_dir: str | Path | None = None,
    ) -> dict[str, str] | None:
        """Push checkpoint to Hugging Face Hub via `kestrel.utils.train.checkpoint` and tag MLflow run."""
        if not self.cfg.push_to_hub:
            return None

        repo_id = (self.cfg.hf_repo_id or model_config.get("hf_repo_id") or "").strip()
        if not repo_id:
            raise ValueError(
                "push_to_hub=True requires `tracking.hf_repo_id` or `\"hf_repo_id\"` in the model config JSON."
            )

        info = push_checkpoint_to_hub(
            model,
            repo_id=repo_id,
            model_config=model_config,
            run_metadata={
                "run_name": self.run_name,
                "mlflow_run_id": self.run_id,
                "mlflow_tracking_uri": self.tracking_uri,
                "stage": self.cfg.stage,
                "track": self.cfg.track,
                "blueprint": self.cfg.blueprint,
                "git": self._git_info,
                "parameters": self._param_counts,
                "metrics": final_metrics,
                "train_config": train_config,
            },
            hf_checkpoint_dir=hf_checkpoint_dir,
            revision=self.cfg.hf_revision,
            path_in_repo=self.cfg.hf_path_in_repo,
            private=self.cfg.hf_private,
            commit_message=f"Upload Kestrel checkpoint ({self.run_name})",
        )
        self._hf_hub_info = info
        if self.enabled and self._mlflow is not None:
            self._mlflow.set_tags({f"hf_hub.{k}": v for k, v in info.items() if v})
        return dict(info)

    def export_github_snapshot(
        self,
        model_config: dict[str, Any],
        train_config: dict[str, Any],
        final_metrics: dict[str, Any],
    ) -> Path | None:
        """Export lightweight JSON/CSV run summary to `experiments/runs/<run_name>/` (no weights)."""
        if not self.enabled or not self.cfg.export_github_snapshot:
            return None

        exp_root = Path(self.cfg.experiments_dir)
        run_dir = exp_root / "runs" / self.run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        (run_dir / "model_config.json").write_text(json.dumps(model_config, indent=2, default=str) + "\n", encoding="utf-8")
        (run_dir / "train_config.json").write_text(json.dumps(train_config, indent=2, default=str) + "\n", encoding="utf-8")
        (run_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "run_name": self.run_name,
                    "mlflow_run_id": self.run_id,
                    "mlflow_experiment": self.cfg.experiment_name,
                    "stage": self.cfg.stage,
                    "track": self.cfg.track,
                    "blueprint": self.cfg.blueprint,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "git": self._git_info,
                    "hf_hub": self._hf_hub_info or None,
                    "parameters": self._param_counts,
                    "metrics": final_metrics,
                },
                indent=2,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )

        if self._history:
            cols = list(dict.fromkeys(["step"] + [k for row in self._history for k in row if k != "step"]))
            with (run_dir / "history.csv").open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=cols)
                writer.writeheader()
                writer.writerows(self._history)

        self._update_runs_index(exp_root / "runs_index.csv", final_metrics)
        return run_dir

    def _update_runs_index(self, index_path: Path, final_metrics: dict[str, Any]) -> None:
        fields = [
            "timestamp_utc", "run_name", "mlflow_run_id", "stage", "track", "blueprint",
            "git_commit", "hf_repo_id", "hf_commit_sha", "total_params", "active_params",
            "tokens_seen", "final_train_loss", "best_val_loss", "best_val_ppl",
            "mean_tokens_per_sec", "gpu_hours",
        ]
        new_row = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "run_name": self.run_name,
            "mlflow_run_id": self.run_id or "",
            "stage": self.cfg.stage,
            "track": self.cfg.track,
            "blueprint": self.cfg.blueprint,
            "git_commit": self._git_info.get("git_commit", ""),
            "hf_repo_id": self._hf_hub_info.get("repo_id", ""),
            "hf_commit_sha": self._hf_hub_info.get("commit_sha", ""),
            "total_params": self._param_counts.get("total", ""),
            "active_params": self._param_counts.get("active", ""),
            **{k: final_metrics.get(k, "") for k in ("tokens_seen", "final_train_loss", "best_val_loss", "best_val_ppl", "mean_tokens_per_sec", "gpu_hours")},
        }

        rows: list[dict[str, Any]] = []
        if index_path.exists():
            with index_path.open("r", encoding="utf-8", newline="") as fh:
                rows = [r for r in csv.DictReader(fh) if not (self.run_id and r.get("mlflow_run_id") == self.run_id)]
        rows.append(new_row)

        index_path.parent.mkdir(parents=True, exist_ok=True)
        with index_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


def _resolve_remote_read_uri(tracking_uri: str | None = None, dagshub_repo: str | None = None) -> str | None:
    """Resolve an MLflow URI for reading remote runs (supports anonymous reads on public DagsHub repos)."""
    if tracking_uri and tracking_uri.strip():
        return tracking_uri.strip()
    configured = configure_dagshub_tracking(dagshub_repo=dagshub_repo)
    if configured:
        return configured
    repo = (dagshub_repo or os.environ.get("DAGSHUB_REPO") or "").strip()
    if "/" in repo:
        owner, repo_name = (part.strip() for part in repo.split("/", 1))
        return f"https://dagshub.com/{owner}/{repo_name}.mlflow"
    env_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    return env_uri or None


def _resolve_run_id(client: Any, experiment_id: str, run_ref: str) -> str:
    """Accept either an exact MLflow `run_id` or a run-name substring/prefix."""
    try:
        client.get_run(run_ref)
        return run_ref
    except Exception:
        pass
    runs = client.search_runs([experiment_id], order_by=["attributes.start_time DESC"])
    matches = [r for r in runs if run_ref in (r.info.run_name or "")]
    if len(matches) == 1:
        return str(matches[0].info.run_id)
    if len(matches) > 1:
        names = [f"{r.info.run_name} ({r.info.run_id})" for r in matches]
        raise ValueError(f"Ambiguous run reference '{run_ref}'; matches: {names}")
    raise ValueError(f"No MLflow run found matching '{run_ref}' in experiment '{experiment_id}'.")


def merge_mlflow_runs(
    tracking_uri: str,
    base_run: str,
    continuation_run: str,
    *,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    delete_continuation: bool = True,
    mark_finished: bool = True,
) -> dict[str, Any]:
    """Merge a continuation MLflow run into its base run (metrics + tags) and optionally delete the duplicate.

    `base_run` and `continuation_run` can each be an exact MLflow `run_id` or a unique run-name prefix
    (for example `"20261128_154942_"` and `"20261129_065342_"`).
    """
    from mlflow.entities import Metric, RunTag
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"Experiment '{experiment_name}' not found at '{tracking_uri}'.")

    base_id = _resolve_run_id(client, exp.experiment_id, base_run)
    cont_id = _resolve_run_id(client, exp.experiment_id, continuation_run)
    if base_id == cont_id:
        raise ValueError("base_run and continuation_run resolved to the same run_id.")

    cont = client.get_run(cont_id)
    metrics_to_log: list[Any] = []
    for key in sorted(cont.data.metrics.keys()):
        for pt in client.get_metric_history(cont_id, key):
            metrics_to_log.append(Metric(key=pt.key, value=pt.value, timestamp=pt.timestamp, step=pt.step))

    for i in range(0, len(metrics_to_log), 1000):
        client.log_batch(base_id, metrics=metrics_to_log[i : i + 1000])

    tags_to_copy = [
        RunTag(k, v)
        for k, v in cont.data.tags.items()
        if not k.startswith("mlflow.") and v is not None
    ]
    tags_to_copy.append(RunTag("merged_from_run_id", cont_id))
    for i in range(0, len(tags_to_copy), 100):
        client.log_batch(base_id, tags=tags_to_copy[i : i + 100])

    if mark_finished:
        client.set_terminated(base_id, status="FINISHED")
    if delete_continuation:
        client.delete_run(cont_id)

    return {
        "base_run_id": base_id,
        "continuation_run_id": cont_id,
        "metrics_copied": len(metrics_to_log),
        "tags_copied": len(tags_to_copy),
        "deleted_continuation": delete_continuation,
    }


DEFAULT_COMPARISON_METRICS: tuple[str, ...] = (
    "val/loss",
    "val/ppl",
    "val/loss_common",
    "val/loss_tail",
    "val/loss_early",
    "val/loss_late",
    "val/long_context_gain",
    "train/lm",
    "train/grad_norm",
    "capacity/erank",
    "capacity/erank_ratio",
    "capacity/moe_routing_entropy_norm",
    "plateau/alpha",
    "plateau/l_inf",
    "plateau/delta_per_2x_tokens",
    "plateau/proj_delta_next_2x",
    "perf/tokens_per_sec",
    "progress/tokens_seen",
    "progress/gpu_hours",
    "grad/step_cosine",
    "grad/update_ratio_muon",
    "grad/update_ratio_adamw",
    "moe/bias_std_mean",
)


def _backfill_run_history(rows: list[dict[str, Any]], *, tokens_per_step: float | None = None) -> list[dict[str, Any]]:
    """Repair cumulative `progress/gpu_hours` and backfill `plateau/*` fits across merged/resumed runs."""
    if not rows:
        return rows

    from kestrel.metrics.plateau import PlateauTracker

    # 1) Make `progress/gpu_hours` monotonically cumulative if a resumed run reset wall-clock to 0
    gpu_offset = 0.0
    prev_raw_gpu: float | None = None
    for row in rows:
        if "progress/gpu_hours" in row and row["progress/gpu_hours"] is not None:
            raw_g = float(row["progress/gpu_hours"])
            if prev_raw_gpu is not None and raw_g < prev_raw_gpu - 1e-6:
                gpu_offset += prev_raw_gpu
            prev_raw_gpu = raw_g
            row["progress/gpu_hours"] = raw_g + gpu_offset

    # 2) Replay full (tokens_seen, val/loss) trajectory through PlateauTracker to backfill missing fits
    tracker = PlateauTracker()
    for row in rows:
        if "val/loss" not in row or row["val/loss"] is None:
            continue
        step = int(row["step"])
        toks = row.get("progress/tokens_seen")
        if toks is None and tokens_per_step is not None and step > 0:
            toks = float(step) * tokens_per_step
        if toks is None or float(toks) <= 0:
            toks = float(max(step, 1)) * 131_072.0
        est = tracker.update(step, float(toks), float(row["val/loss"]))
        for k, v in est.items():
            # Always fill missing plateau metrics (e.g., step 500 after a step-400 resume)
            if k not in row or row[k] is None or not math.isfinite(float(row[k])):
                row[k] = float(v)
    return rows


def load_experiment_runs(
    *,
    tracking_uri: str | None = None,
    dagshub_repo: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    local_experiments_dir: str | Path = "experiments",
    metric_keys: tuple[str, ...] = DEFAULT_COMPARISON_METRICS,
    include_unfinished: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], str]:
    """Load run summaries and step-wise metric histories, checking remote DagsHub/MLflow FIRST.

    By default (`include_unfinished=False`), returns only `FINISHED` runs so crashed or stale
    `RUNNING`/`FAILED` runs do not clutter comparison tables or plots. Automatically repairs
    cumulative GPU-hours and backfills `plateau/*` power-law fits across resumed/merged runs.
    Falls back to local `experiments/runs/*/history.csv` when remote MLflow is unavailable or empty.
    Returns `(summary_rows, histories_by_run_name, source_label)`.
    """
    remote_uri = _resolve_remote_read_uri(tracking_uri=tracking_uri, dagshub_repo=dagshub_repo)
    if remote_uri:
        try:
            from mlflow.tracking import MlflowClient

            client = MlflowClient(tracking_uri=remote_uri)
            exp = client.get_experiment_by_name(experiment_name)
            if exp is not None:
                runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time ASC"])
                summary_rows: list[dict[str, Any]] = []
                histories: dict[str, list[dict[str, Any]]] = {}

                for run in runs:
                    status = str(run.info.status)
                    if not include_unfinished and status != "FINISHED":
                        continue
                    if not run.data.metrics:
                        continue

                    run_id = str(run.info.run_id)
                    run_name = str(run.info.run_name or run_id[:12])
                    by_step: dict[int, dict[str, Any]] = {}
                    for key in metric_keys:
                        if key not in run.data.metrics:
                            continue
                        for pt in client.get_metric_history(run_id, key):
                            row = by_step.setdefault(int(pt.step), {"step": int(pt.step)})
                            row[key] = float(pt.value)

                    ordered_rows = [by_step[s] for s in sorted(by_step)] if by_step else []
                    ordered_rows = _backfill_run_history(ordered_rows)
                    if ordered_rows:
                        histories[run_name] = ordered_rows

                    def _last(key: str) -> float | None:
                        for r in reversed(ordered_rows):
                            if key in r and r[key] is not None and math.isfinite(float(r[key])):
                                return float(r[key])
                        val = run.data.metrics.get(key)
                        return float(val) if val is not None else None

                    def _int_param(key: str) -> int | None:
                        raw_v = run.data.params.get(key)
                        try:
                            return int(float(raw_v)) if raw_v not in (None, "", "null") else None
                        except (TypeError, ValueError):
                            return None

                    val_pts = [r["val/loss"] for r in ordered_rows if "val/loss" in r]
                    tp_pts = [r["perf/tokens_per_sec"] for r in ordered_rows if "perf/tokens_per_sec" in r]
                    hidden_size = _int_param("model.hidden_size")
                    erank_val = _last("capacity/erank")
                    erank_ratio = _last("capacity/erank_ratio")
                    if erank_ratio is None and erank_val is not None and hidden_size:
                        erank_ratio = erank_val / float(hidden_size)

                    summary_rows.append(
                        {
                            "run_name": run_name,
                            "run_id": run_id,
                            "blueprint": run.data.tags.get("blueprint", ""),
                            "track": run.data.tags.get("track", ""),
                            "status": status,
                            "total_params": _int_param("params.total"),
                            "active_params": _int_param("params.active"),
                            "hidden_size": hidden_size,
                            "num_layers": _int_param("model.num_hidden_layers"),
                            "num_kv_heads": _int_param("model.num_key_value_heads"),
                            "head_dim": _int_param("model.head_dim"),
                            "best_val_loss": min(val_pts) if val_pts else _last("val/loss"),
                            "final_val_loss": _last("val/loss"),
                            "final_val_ppl": _last("val/ppl"),
                            "val_loss_common": _last("val/loss_common"),
                            "val_loss_tail": _last("val/loss_tail"),
                            "long_context_gain": _last("val/long_context_gain"),
                            "erank": erank_val,
                            "erank_ratio": erank_ratio,
                            "moe_entropy": _last("capacity/moe_routing_entropy_norm"),
                            "alpha": _last("plateau/alpha"),
                            "l_inf": _last("plateau/l_inf"),
                            "delta_per_2x": _last("plateau/delta_per_2x_tokens"),
                            "mean_tok_per_sec": (sum(tp_pts) / len(tp_pts)) if tp_pts else _last("perf/tokens_per_sec"),
                            "tok_per_sec": _last("perf/tokens_per_sec"),
                            "gpu_hours": _last("progress/gpu_hours"),
                            "tokens_seen": _last("progress/tokens_seen"),
                            "hf_repo_id": run.data.tags.get("hf_hub.repo_id", run.data.params.get("model.hf_repo_id", "")),
                        }
                    )

                if summary_rows or histories:
                    return summary_rows, histories, f"remote:{remote_uri}"
        except Exception as exc:
            warnings.warn(
                f"Remote MLflow query failed ({exc}); falling back to local '{local_experiments_dir}'.",
                RuntimeWarning,
                stacklevel=2,
            )

    # Local fallback: read `experiments/runs/*/history.csv` and `runs_index.csv`
    exp_root = Path(local_experiments_dir)
    summary_rows = []
    index_csv = exp_root / "runs_index.csv"
    if index_csv.is_file():
        with index_csv.open("r", encoding="utf-8", newline="") as fh:
            summary_rows = list(csv.DictReader(fh))

    histories = {}
    runs_root = exp_root / "runs"
    if runs_root.is_dir():
        for run_dir in sorted(runs_root.iterdir(), key=lambda p: p.stat().st_mtime):
            hist_file = run_dir / "history.csv"
            if hist_file.is_file():
                with hist_file.open("r", encoding="utf-8", newline="") as fh:
                    rows = []
                    for raw in csv.DictReader(fh):
                        parsed: dict[str, Any] = {}
                        for k, v in raw.items():
                            if v in ("", None):
                                continue
                            try:
                                parsed[k] = int(v) if k == "step" else float(v)
                            except ValueError:
                                parsed[k] = v
                        rows.append(parsed)
                    if rows:
                        histories[run_dir.name] = rows
    return summary_rows, histories, f"local:{exp_root}"
