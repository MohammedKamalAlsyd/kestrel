"""Checkpoint I/O and Hugging Face Hub export utilities.

Centralizes all model serialization logic in one place so `train.py` and `mlflow_tracker.py`
stay small and focused:
- `unwrap_model`: strips `torch.compile` and DDP/FSDP wrappers safely.
- `save_checkpoint` / `load_checkpoint`: HF `save_pretrained()` weights + optimizer/RNG resume state.
- `push_checkpoint_to_hub`: uploads checkpoints to per-model HF Hub repos.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from kestrel.utils.env.notebook import get_hf_token


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying `nn.Module`, stripping `torch.compile` and DDP/FSDP wrappers."""
    cur: nn.Module = model
    while True:
        if hasattr(cur, "_orig_mod") and isinstance(cur._orig_mod, nn.Module):
            cur = cur._orig_mod
        elif hasattr(cur, "module") and isinstance(cur.module, nn.Module):
            cur = cur.module
        else:
            return cur


def save_checkpoint(
    ckpt_dir: str | Path,
    model: nn.Module,
    optimizers: dict[str, torch.optim.Optimizer],
    scaler: torch.amp.GradScaler | None,
    *,
    step: int,
    tokens_seen: int,
    best_val_loss: float,
    model_config: dict[str, Any],
    train_config: dict[str, Any],
    mlflow_run_id: str | None = None,
    run_name: str | None = None,
) -> Path:
    """Save HF-format weights (if supported) plus full optimizer/training state for exact resume."""
    root = Path(ckpt_dir)
    root.mkdir(parents=True, exist_ok=True)
    raw = unwrap_model(model)

    hf_dir = root / "hf_checkpoint"
    if hasattr(raw, "save_pretrained"):
        raw.save_pretrained(str(hf_dir))
    else:
        torch.save(raw.state_dict(), root / "model.pt")

    torch.save(
        {
            "step": step,
            "tokens_seen": tokens_seen,
            "best_val_loss": best_val_loss,
            "mlflow_run_id": mlflow_run_id,
            "run_name": run_name,
            "optimizers": {k: opt.state_dict() for k, opt in optimizers.items()},
            "scaler": scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,
            "model_config": model_config,
            "train_config": train_config,
        },
        root / "training_state.pt",
    )
    return hf_dir if hf_dir.is_dir() else root


def read_checkpoint_metadata(ckpt_dir: str | Path) -> dict[str, Any]:
    """Read lightweight run/progress metadata from a checkpoint's `training_state.pt`."""
    state_file = Path(ckpt_dir) / "training_state.pt"
    if not state_file.is_file():
        return {}
    state = torch.load(state_file, map_location="cpu", weights_only=False)
    return {
        "step": int(state.get("step", 0)),
        "tokens_seen": int(state.get("tokens_seen", 0)),
        "best_val_loss": float(state.get("best_val_loss", float("inf"))),
        "mlflow_run_id": state.get("mlflow_run_id"),
        "run_name": state.get("run_name"),
    }


def load_checkpoint(
    ckpt_dir: str | Path,
    model: nn.Module,
    optimizers: dict[str, torch.optim.Optimizer],
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
) -> tuple[int, int, float]:
    """Restore model weights, optimizer states, scaler, and `(step, tokens_seen, best_val_loss)`."""
    root = Path(ckpt_dir)
    state_file = root / "training_state.pt"
    if not state_file.is_file():
        raise FileNotFoundError(f"Missing checkpoint state file: {state_file}")

    raw = unwrap_model(model)
    hf_dir = root / "hf_checkpoint"
    if hf_dir.is_dir() and hasattr(raw, "from_pretrained"):
        loaded = raw.__class__.from_pretrained(str(hf_dir))
        raw.load_state_dict(loaded.state_dict())
    elif (root / "model.pt").is_file():
        raw.load_state_dict(torch.load(root / "model.pt", map_location=device, weights_only=True))

    state = torch.load(state_file, map_location=device, weights_only=False)
    for key, opt in optimizers.items():
        if key in state.get("optimizers", {}):
            opt.load_state_dict(state["optimizers"][key])
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])

    return (
        int(state.get("step", 0)),
        int(state.get("tokens_seen", 0)),
        float(state.get("best_val_loss", float("inf"))),
    )


def _clean_tag(text: str) -> str:
    cleaned = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in text.strip())
    return cleaned.strip("_.")


def _matches_blueprint(run_dir_name: str, blueprint: str | None, track: str | None = None) -> bool:
    """Return True if a checkpoint run folder belongs to `(blueprint, track)`."""
    low = run_dir_name.lower()
    bp = _clean_tag(blueprint).lower() if blueprint else ""
    tr = _clean_tag(track).lower() if track else ""
    if bp and tr:
        return low.endswith(f"_{bp}_{tr}") or (bp in low and tr in low)
    if bp:
        return bp in low
    if tr:
        return tr in low
    return True


def _is_valid_checkpoint_dir(ckpt_dir: Path) -> bool:
    """Return True if `ckpt_dir` contains a complete `training_state.pt` and model weights."""
    if not (ckpt_dir / "training_state.pt").is_file():
        return False
    hf_dir = ckpt_dir / "hf_checkpoint"
    has_hf = any(
        (hf_dir / fname).is_file()
        for fname in ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin")
    )
    return has_hf or (ckpt_dir / "model.pt").is_file()


def _dir_size_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def find_latest_checkpoint(
    output_dir: str | Path,
    *,
    blueprint: str | None = None,
    track: str | None = None,
) -> Path | None:
    """Find the most recently completed checkpoint directory for `(blueprint, track)` under `output_dir`."""
    root = Path(output_dir)
    if not root.is_dir():
        return None

    candidates: list[tuple[float, Path]] = []
    for run_dir in root.iterdir():
        if not run_dir.is_dir() or not _matches_blueprint(run_dir.name, blueprint, track):
            continue
        for sub in run_dir.iterdir():
            if sub.is_dir() and _is_valid_checkpoint_dir(sub):
                candidates.append(((sub / "training_state.pt").stat().st_mtime, sub))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def prune_step_checkpoints(ckpt_root: str | Path, *, keep_last: int = 1) -> list[Path]:
    """Delete older `step_*` checkpoint directories inside `ckpt_root`, preserving `best/` and `keep_last` latest."""
    if keep_last <= 0:
        return []
    root = Path(ckpt_root)
    if not root.is_dir():
        return []

    step_dirs = sorted(
        p for p in root.iterdir() if p.is_dir() and p.name.startswith("step_") and _is_valid_checkpoint_dir(p)
    )
    removed: list[Path] = []
    for old in step_dirs[:-keep_last]:
        shutil.rmtree(old, ignore_errors=True)
        removed.append(old)
    return removed


def cleanup_blueprint_checkpoints(
    output_dir: str | Path,
    *,
    blueprint: str,
    track: str | None = None,
) -> tuple[int, int]:
    """Remove local checkpoint run directories for a published `(blueprint, track)`.

    Returns `(removed_dirs, bytes_freed)`. Never touches directories for other blueprints.
    """
    root = Path(output_dir)
    if not root.is_dir() or not blueprint:
        return 0, 0

    removed = 0
    freed = 0
    for run_dir in list(root.iterdir()):
        if run_dir.is_dir() and _matches_blueprint(run_dir.name, blueprint, track):
            freed += _dir_size_bytes(run_dir)
            shutil.rmtree(run_dir, ignore_errors=True)
            removed += 1
    return removed, freed


def push_checkpoint_to_hub(
    model: nn.Module,
    repo_id: str,
    *,
    model_config: dict[str, Any] | None = None,
    run_metadata: dict[str, Any] | None = None,
    hf_checkpoint_dir: str | Path | None = None,
    revision: str | None = None,
    path_in_repo: str | None = None,
    private: bool = False,
    commit_message: str = "Upload Kestrel checkpoint",
) -> dict[str, str]:
    """Export model weights in HF safetensors format and push them to Hugging Face Hub.

    Reads `HF_TOKEN` from environment variables or Kaggle Secrets via `get_hf_token()`.
    Returns a dict with `repo_id`, `repo_url`, `revision`, `commit_sha`, and `commit_url`.
    """
    from huggingface_hub import HfApi

    token = get_hf_token()
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True, token=token)

    if revision and revision != "main":
        api.create_branch(repo_id=repo_id, branch=revision, repo_type="model", exist_ok=True, token=token)

    raw = unwrap_model(model)
    with tempfile.TemporaryDirectory(prefix="kestrel_hub_") as tmp:
        upload_dir = Path(tmp)
        if hf_checkpoint_dir is not None and Path(hf_checkpoint_dir).is_dir():
            shutil.copytree(Path(hf_checkpoint_dir), upload_dir, dirs_exist_ok=True)
        elif hasattr(raw, "save_pretrained"):
            raw.save_pretrained(str(upload_dir))
        else:
            from safetensors.torch import save_file

            state_cpu = {k: v.detach().cpu().contiguous() for k, v in raw.state_dict().items()}
            save_file(state_cpu, str(upload_dir / "model.safetensors"))
            if model_config:
                (upload_dir / "config.json").write_text(
                    json.dumps(model_config, indent=2, default=str) + "\n", encoding="utf-8"
                )

        # Save lightweight training/MLflow provenance alongside weights
        if run_metadata:
            (upload_dir / "kestrel_run_metadata.json").write_text(
                json.dumps(run_metadata, indent=2, default=str) + "\n", encoding="utf-8"
            )

        commit_info = api.upload_folder(
            repo_id=repo_id,
            folder_path=str(upload_dir),
            path_in_repo=path_in_repo,
            revision=revision,
            commit_message=commit_message,
            repo_type="model",
            token=token,
        )

    return {
        "repo_id": repo_id,
        "repo_url": f"https://huggingface.co/{repo_id}",
        "revision": revision or "main",
        "commit_sha": str(getattr(commit_info, "oid", "") or ""),
        "commit_url": str(getattr(commit_info, "commit_url", "") or ""),
    }
