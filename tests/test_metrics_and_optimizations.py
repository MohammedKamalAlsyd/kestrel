"""Tests for `kestrel.metrics` (plateau, capacity, gradients, preflight) and training optimizations."""

from __future__ import annotations

import contextlib
from pathlib import Path

import pytest
import torch

from kestrel.config import TrainConfig
from kestrel.metrics import (
    GradientHealthMonitor,
    PlateauTracker,
    audit_layer_gradients,
    check_causal_and_doc_leakage,
    effective_rank,
    measure_model_capacity,
    run_preflight_check,
    stratified_token_losses,
)
from kestrel.models import BLUEPRINT_CONFIGS, KestrelModelBuilder
from kestrel.models.attention.gated_deltanet import (
    _DocIsolatedConv1dFn,
    _delta_rule_chunkwise,
    _delta_rule_recurrent,
)
from kestrel.train import compute_unified_loss, prefetch_batches
from kestrel.utils.train import build_optimizers

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_chunkwise_deltanet_matches_exact_recurrence() -> None:
    """Verify WY-representation chunkwise parallel GatedDeltaNet matches token-by-token recurrence."""
    torch.manual_seed(0)
    b, t, h, d = 2, 160, 4, 16
    q = torch.nn.functional.normalize(torch.randn(b, t, h, d), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(b, t, h, d), dim=-1)
    v = torch.randn(b, t, h, d)
    # Include low-alpha regime (`a_bias=-2.0`) to stress-test cross-doc segmented exp stability
    alpha = torch.sigmoid(torch.randn(b, t, h) - 2.0)
    beta = torch.sigmoid(torch.randn(b, t, h))
    docs = torch.cat(
        [
            torch.zeros(b, 55, dtype=torch.long),
            torch.ones(b, 60, dtype=torch.long),
            torch.full((b, 45), 2, dtype=torch.long),
        ],
        dim=1,
    )

    s0 = torch.zeros(b, h, d, d)
    out_rec, st_rec = _delta_rule_recurrent(q, k, v, alpha, beta, s0.clone(), document_ids=docs)
    for cs in (16, 64, 128):
        out_chk, st_chk = _delta_rule_chunkwise(q, k, v, alpha, beta, s0.clone(), document_ids=docs, chunk_size=cs)
        assert torch.isfinite(out_chk).all() and torch.isfinite(st_chk).all()
        assert torch.allclose(out_rec, out_chk, atol=1e-4, rtol=1e-4)
        assert torch.allclose(st_rec, st_chk, atol=1e-4, rtol=1e-4)

    # Verify custom doc-isolated depthwise conv1d forward/backward parity and exact 0.0 cross-doc grad
    x1 = torch.randn(2, 24, 32, requires_grad=True)
    w1 = torch.randn(24, 1, 4, requires_grad=True)
    b1 = torch.randn(24, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    b2 = b1.detach().clone().requires_grad_(True)
    d32 = torch.cat([torch.zeros(2, 14, dtype=torch.long), torch.ones(2, 18, dtype=torch.long)], dim=1)
    ws = w1.squeeze(1)
    ref = x1 * ws[:, -1].view(1, -1, 1)
    for lag in range(1, 4):
        same = (d32[:, lag:] == d32[:, :-lag]).to(x1.dtype).unsqueeze(1)
        ref = ref + torch.nn.functional.pad(x1[:, :, :-lag] * same, (lag, 0)) * ws[:, 3 - lag].view(1, -1, 1)
    ref = ref + b1.view(1, -1, 1)
    got = _DocIsolatedConv1dFn.apply(x2, w2, b2, d32)
    g = torch.randn_like(ref)
    (ref * g).sum().backward()
    (got * g).sum().backward()
    assert torch.allclose(ref, got, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(b1.grad, b2.grad, atol=1e-4, rtol=1e-4)


def test_chunked_loss_matches_full_logits_loss_and_grads() -> None:
    """Verify chunked lm_head + CE + z-loss produces identical loss and gradients to full logits."""
    torch.manual_seed(1)
    raw_cfg = {
        "vocab_size": 128,
        "max_position_embeddings": 64,
        "num_hidden_layers": 2,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "intermediate_size": 64,
    }
    m_full, _ = KestrelModelBuilder.build(raw_cfg)
    m_chunk, _ = KestrelModelBuilder.build(raw_cfg)
    m_chunk.load_state_dict(m_full.state_dict())

    x = torch.randint(0, 128, (2, 24))
    y = torch.randint(0, 128, (2, 24))
    docs = torch.zeros_like(x)

    loss_full, stats_full = compute_unified_loss(m_full, x, y, docs, TrainConfig(loss_chunk_size=0, z_loss_weight=1e-4))
    loss_chunk, stats_chunk = compute_unified_loss(m_chunk, x, y, docs, TrainConfig(loss_chunk_size=8, z_loss_weight=1e-4))

    assert torch.allclose(loss_full, loss_chunk, atol=1e-5)
    assert torch.allclose(stats_full["lm"], stats_chunk["lm"], atol=1e-5)
    assert torch.allclose(stats_full["z_loss"], stats_chunk["z_loss"], atol=1e-5)

    loss_full.backward()
    loss_chunk.backward()
    for (n1, p1), (_, p2) in zip(m_full.named_parameters(), m_chunk.named_parameters()):
        assert p1.grad is not None and p2.grad is not None, n1
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-3), f"grad mismatch in {n1}"


def test_plateau_tracker_power_law_and_capacity_metrics() -> None:
    tracker = PlateauTracker(plateau_delta_per_doubling=0.02)
    # Synthetic scaling curve L(D) = 2.0 + 50 * D^(-0.35)
    for step, tokens in enumerate([1e7, 2e7, 4e7, 8e7, 1.6e8, 3.2e8], start=1):
        val_loss = 2.0 + 50.0 * (tokens ** -0.35)
        res = tracker.update(step * 100, tokens, val_loss)
    assert "plateau/alpha" in res and "plateau/l_inf" in res
    assert 0.2 < res["plateau/alpha"] < 0.55
    assert 1.5 < res["plateau/l_inf"] < 2.3
    assert res["plateau/delta_per_2x_tokens"] > 0

    # Effective rank: isotropic random matrix has much higher eRank than rank-1 collapsed matrix
    full_rank = torch.randn(2, 64, 32)
    collapsed = torch.randn(2, 64, 1).expand(-1, -1, 32)
    er_full, ratio_full = effective_rank(full_rank)
    er_col, _ = effective_rank(collapsed)
    assert er_full > er_col * 5.0 and 0.0 < ratio_full <= 1.0

    # Stratified losses
    tok_losses = torch.ones(2, 128) * 3.0
    tok_losses[:, 100:] = 2.0
    labels = torch.cat([torch.full((2, 64), 50), torch.full((2, 64), 5000)], dim=1)
    strat = stratified_token_losses(tok_losses, labels, early_range=(16, 48), late_range=(96, 128))
    assert strat["val/loss_common"] > strat["val/loss_tail"]
    assert strat["val/long_context_gain"] > 0


@pytest.mark.parametrize("blueprint", ["dense", "hybrid_gdn", "moe16"])
def test_preflight_causal_doc_leakage_and_report(blueprint: str, tmp_path: Path) -> None:
    cfg_path = REPO_ROOT / BLUEPRINT_CONFIGS[blueprint]
    report = run_preflight_check(
        cfg_path,
        device="cpu",
        full_size=False,
        overfit_steps=12,
        output_dir=tmp_path,
    )
    assert report["causal_doc_leakage"]["passed"] is True, report["causal_doc_leakage"]
    assert report["causal_doc_leakage"]["cross_doc_grad_max"] == 0.0
    assert report["causal_doc_leakage"]["future_grad_max"] == 0.0
    assert Path(report["report_path"]).is_file()


def test_prefetch_batches_and_capacity_hooks() -> None:
    def _gen():
        for i in range(3):
            t = torch.full((2, 8), i)
            yield t, t, torch.zeros_like(t)

    items = list(prefetch_batches(_gen(), prefetch_size=2, pin_memory=False))
    assert len(items) == 3 and int(items[2][0][0, 0].item()) == 2

    model, _ = KestrelModelBuilder.build(
        {
            "vocab_size": 128,
            "num_hidden_layers": 2,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "ffn_type": "moe_swiglu",
            "num_routed_experts": 4,
            "num_experts_per_tok": 2,
            "expert_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
        }
    )
    x = torch.randint(0, 128, (2, 16))
    cap = measure_model_capacity(model, x, torch.zeros_like(x), contextlib.nullcontext)
    assert "capacity/erank" in cap and "capacity/moe_routing_entropy_norm" in cap

    opts = build_optimizers(model, TrainConfig(optimizer_type="adamw"))
    mon = GradientHealthMonitor(model, opts, straightness_window=2)
    for _ in range(2):
        loss, _ = compute_unified_loss(model, x, x, torch.zeros_like(x), TrainConfig(loss_chunk_size=8))
        loss.backward()
        audit = audit_layer_gradients(model)
        assert audit["nonfinite_param_count"] == 0
        mon.before_step()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        after = mon.after_step()
    assert "plateau/trajectory_straightness" in after


def test_mlflow_resume_merge_and_remote_first_loader(tmp_path: Path) -> None:
    """Verify MLflow run resume (no param conflict), run merging, and MLflow-first run loading."""
    from kestrel.config import TrackingConfig
    from kestrel.tracking import KestrelMLflowTracker, load_experiment_runs, merge_mlflow_runs

    db_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    # 1) Start a run, log step 100, then resume the SAME run_id with a changed param (must not raise)
    tcfg1 = TrackingConfig(
        tracking_uri=db_uri,
        experiment_name="kestrel_test",
        run_name="20261128_154942_Kestrel-350M-Hybrid-GDN-H1_track_b_hybrid",
        blueprint="Kestrel-350M-Hybrid-GDN-H1",
        track="track_b_hybrid",
        storage_dir=str(tmp_path / "mlflow"),
        export_github_snapshot=False,
    )
    with KestrelMLflowTracker(tcfg1) as tr1:
        tr1.log_configs({"vocab_size": 128}, {"resume_from": None})
        tr1.log_metrics({"val/loss": 5.5, "capacity/erank": 450.0}, step=100)
        run1_id = tr1.run_id
    assert run1_id is not None

    tcfg_resume = TrackingConfig(
        tracking_uri=db_uri,
        experiment_name="kestrel_test",
        resume_run_id=run1_id,
        blueprint="Kestrel-350M-Hybrid-GDN-H1",
        track="track_b_hybrid",
        storage_dir=str(tmp_path / "mlflow"),
        export_github_snapshot=False,
    )
    with KestrelMLflowTracker(tcfg_resume) as tr_res:
        assert tr_res.run_id == run1_id
        # Different resume_from value must be skipped safely instead of raising MlflowException
        tr_res.log_configs({"vocab_size": 128}, {"resume_from": "auto", "new_param": "ok"})
        tr_res.log_metrics({"val/loss": 4.8, "capacity/erank": 510.0}, step=200)

    # 2) Simulate a split continuation run and merge it into run1 by name prefix
    tcfg2 = TrackingConfig(
        tracking_uri=db_uri,
        experiment_name="kestrel_test",
        run_name="20261129_065342_Kestrel-350M-Hybrid-GDN-H1_track_b_hybrid",
        blueprint="Kestrel-350M-Hybrid-GDN-H1",
        track="track_b_hybrid",
        tags={"hf_hub.repo_id": "MohammedKamal23/kestrel-350m-hybrid-gdn"},
        storage_dir=str(tmp_path / "mlflow"),
        export_github_snapshot=False,
    )
    with KestrelMLflowTracker(tcfg2) as tr2:
        tr2.log_metrics({"val/loss": 4.1, "capacity/erank": 553.2, "plateau/alpha": 0.72}, step=500)

    merged = merge_mlflow_runs(
        db_uri,
        base_run="20261128_154942_",
        continuation_run="20261129_065342_",
        experiment_name="kestrel_test",
        delete_continuation=True,
    )
    assert merged["base_run_id"] == run1_id
    assert merged["metrics_copied"] == 3

    # 3) Load via MLflow-first loader (should return 1 unified run with steps 100, 200, 500)
    summary, histories, source = load_experiment_runs(
        tracking_uri=db_uri,
        experiment_name="kestrel_test",
        local_experiments_dir=tmp_path / "empty_local",
    )
    assert source.startswith("remote:")
    assert len(summary) == 1
    assert summary[0]["run_id"] == run1_id
    assert summary[0]["best_val_loss"] == pytest.approx(4.1)
    assert summary[0]["hf_repo_id"] == "MohammedKamal23/kestrel-350m-hybrid-gdn"
    steps = [r["step"] for r in histories[summary[0]["run_name"]]]
    assert steps == [100, 200, 500]

    # 4) Verify backfill restores missing step-500 plateau/alpha & monotonic gpu_hours after a step-400 resume
    from kestrel.tracking.mlflow_tracker import _backfill_run_history

    resumed_rows = [
        {"step": 100, "val/loss": 6.45, "progress/tokens_seen": 13.1e6, "progress/gpu_hours": 2.7},
        {"step": 200, "val/loss": 5.36, "progress/tokens_seen": 26.2e6, "progress/gpu_hours": 5.4},
        {"step": 300, "val/loss": 4.71, "progress/tokens_seen": 39.3e6, "progress/gpu_hours": 8.1},
        {"step": 400, "val/loss": 4.37, "progress/tokens_seen": 52.4e6, "progress/gpu_hours": 10.8, "plateau/alpha": 0.383},
        # Step 500 logged after resume -> gpu_hours reset to 2.7 and plateau/alpha missing!
        {"step": 500, "val/loss": 4.20, "progress/tokens_seen": 65.5e6, "progress/gpu_hours": 2.7},
    ]
    fixed = _backfill_run_history(resumed_rows)
    assert fixed[-1]["progress/gpu_hours"] == pytest.approx(13.5)
    assert "plateau/alpha" in fixed[-1] and fixed[-1]["plateau/alpha"] > 0.0
    assert "plateau/l_inf" in fixed[-1] and "plateau/delta_per_2x_tokens" in fixed[-1]
