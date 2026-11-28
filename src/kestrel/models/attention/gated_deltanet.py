"""Gated DeltaNet linear-time sequence mixer with sync-free batched WY chunkwise parallelization."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from kestrel.models.cache import KVCache
from kestrel.models.norms import RMSNorm

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdn  # type: ignore[import-not-found]
except ImportError:
    _fla_chunk_gdn = None


class _DocIsolatedConv1dFn(torch.autograd.Function):
    """Exact document-isolated causal depthwise Conv1d with minimal activation memory.

    Avoids saving per-lag padded intermediate tensors in autograd (~200 MB/layer savings
    at `B=2, T=2048, C=3072`) while guaranteeing exact `0.0` cross-document gradients.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        document_ids: torch.Tensor,
    ) -> torch.Tensor:
        k_size = weight.shape[-1]
        w = weight.squeeze(1).to(x.dtype)  # (C, K)
        out = x * w[:, -1].view(1, -1, 1)
        for lag in range(1, k_size):
            same = (document_ids[:, lag:] == document_ids[:, :-lag]).to(x.dtype).unsqueeze(1)
            term = x[:, :, :-lag] * same
            term.mul_(w[:, k_size - 1 - lag].view(1, -1, 1))
            out[:, :, lag:].add_(term)
        if bias is not None:
            out.add_(bias.to(x.dtype).view(1, -1, 1))
        ctx.save_for_backward(x, weight, document_ids)
        ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, None]:
        x, weight, document_ids = ctx.saved_tensors
        k_size = weight.shape[-1]
        w = weight.squeeze(1).to(grad_out.dtype)
        grad_x = grad_out * w[:, -1].view(1, -1, 1)

        grad_w_cols: list[torch.Tensor] = [torch.empty(0)] * k_size
        grad_w_cols[-1] = (grad_out * x).sum(dim=(0, 2), dtype=torch.float32)

        for lag in range(1, k_size):
            same = (document_ids[:, lag:] == document_ids[:, :-lag]).to(grad_out.dtype).unsqueeze(1)
            go_m = grad_out[:, :, lag:] * same
            grad_w_cols[k_size - 1 - lag] = (go_m * x[:, :, :-lag]).sum(dim=(0, 2), dtype=torch.float32)
            go_m.mul_(w[:, k_size - 1 - lag].view(1, -1, 1))
            grad_x[:, :, :-lag].add_(go_m)

        grad_w = torch.stack(grad_w_cols, dim=-1).unsqueeze(1).to(weight.dtype)
        grad_b = grad_out.sum(dim=(0, 2), dtype=torch.float32).to(weight.dtype) if ctx.has_bias else None
        return grad_x.to(x.dtype), grad_w, grad_b, None


def _delta_rule_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    document_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact token-by-token Gated DeltaNet recurrence (used for short decode steps)."""
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        q, k, v = q.float(), k.float(), v.float()
        alpha, beta, state = alpha.float(), beta.float(), state.float()
        bsz, seq_len, num_heads, _ = q.shape
        outputs: list[torch.Tensor] = []

        for t in range(seq_len):
            if document_ids is not None and t > 0:
                same_doc = (document_ids[:, t] == document_ids[:, t - 1]).float().view(bsz, 1, 1, 1)
                state = state * same_doc

            k_t = k[:, t]
            v_t = v[:, t]
            q_t = q[:, t]
            a_t = alpha[:, t].view(bsz, num_heads, 1, 1)
            b_t = beta[:, t].view(bsz, num_heads, 1)

            decayed_state = a_t * state
            v_pred = torch.einsum("bhij,bhj->bhi", decayed_state, k_t)
            u_t = b_t * (v_t - v_pred)
            state = decayed_state + torch.einsum("bhi,bhj->bhij", u_t, k_t)
            outputs.append(torch.einsum("bhij,bhj->bhi", state, q_t))

        return torch.stack(outputs, dim=1), state


def _delta_rule_chunkwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    *,
    document_ids: torch.Tensor | None = None,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sync-free fully-batched WY-representation chunkwise parallel Gated DeltaNet.

    Runs in FP32 (`autocast(enabled=False)`) to prevent FP16 log-decay/state overflow,
    computes all intra-chunk decays, triangular WY solves, and output projections in
    batched GPU kernels across all `N = ceil(T / C)` chunks simultaneously (zero `.item()`
    CPU-GPU syncs), and minimizes the sequential loop to only `N` lightweight state carries.
    """
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        q, k, v = q.float(), k.float(), v.float()
        alpha, beta, state = alpha.float(), beta.float(), state.float()

        bsz, seq_len, num_heads, head_dim = q.shape
        c_len = min(chunk_size, seq_len)
        pad_len = (c_len - (seq_len % c_len)) % c_len

        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, 0, 0, pad_len))
            alpha = F.pad(alpha, (0, 0, 0, pad_len), value=1.0)  # alpha=1, beta=0 preserves state exactly
            beta = F.pad(beta, (0, 0, 0, pad_len), value=0.0)
            if document_ids is not None:
                pad_docs = document_ids[:, -1:].expand(bsz, pad_len)
                document_ids = torch.cat((document_ids, pad_docs), dim=1)

        t_pad = seq_len + pad_len
        n_chunks = t_pad // c_len

        # Parallel chunk tensors: (B, H, N, C, D) and (B, H, N, C)
        qh = q.view(bsz, n_chunks, c_len, num_heads, head_dim).permute(0, 3, 1, 2, 4)
        kh = k.view(bsz, n_chunks, c_len, num_heads, head_dim).permute(0, 3, 1, 2, 4)
        vh = v.view(bsz, n_chunks, c_len, num_heads, head_dim).permute(0, 3, 1, 2, 4)
        ah = alpha.view(bsz, n_chunks, c_len, num_heads).permute(0, 3, 1, 2)
        bh = beta.view(bsz, n_chunks, c_len, num_heads).permute(0, 3, 1, 2)

        log_a = torch.log(ah.clamp(min=1e-6))  # (B, H, N, C), always <= 0
        causal = torch.tril(torch.ones(c_len, c_len, device=q.device, dtype=torch.bool))
        strict = torch.tril(torch.ones(c_len, c_len, device=q.device, dtype=torch.bool), diagonal=-1)

        if document_ids is not None:
            doc_chunks = document_ids.view(bsz, n_chunks, c_len)  # (B, N, C)
            same_pair = (doc_chunks.unsqueeze(-1) == doc_chunks.unsqueeze(-2)).unsqueeze(1)  # (B, 1, N, C, C)
            causal_m = causal & same_pair
            strict_m = strict & same_pair

            # Segmented cumulative sum per document: doc 0's alpha never enters doc 1's graph (exact 0.0 cross-doc grad)
            gamma = torch.matmul(causal_m.float(), log_a.unsqueeze(-1)).squeeze(-1)  # (B, H, N, C)

            prev_last = torch.cat((document_ids[:, :1], doc_chunks[:, :-1, -1]), dim=1)  # (B, N)
            from_prev = (doc_chunks == prev_last.unsqueeze(-1)).unsqueeze(1).unsqueeze(-1).float()  # (B, 1, N, C, 1)
            doc_end = doc_chunks[:, :, -1:]  # (B, N, 1)
            to_end_mask: torch.Tensor | None = (doc_chunks == doc_end).unsqueeze(1)  # (B, 1, N, C) bool
            to_end: torch.Tensor | float = to_end_mask.unsqueeze(-1).float()  # (B, 1, N, C, 1)
            survive_prev: torch.Tensor | float = (
                (doc_end.squeeze(-1) == prev_last).unsqueeze(1).unsqueeze(-1).unsqueeze(-1).float()
            )
        else:
            causal_m = causal
            strict_m = strict
            gamma = torch.cumsum(log_a, dim=-1)  # (B, H, N, C)
            from_prev = 1.0
            to_end_mask = None
            to_end = 1.0
            survive_prev = 1.0

        diff = gamma.unsqueeze(-1) - gamma.unsqueeze(-2)  # (B, H, N, C, C)

        # Masked intra-chunk decays (masked BEFORE exp so cross-doc/upper entries never produce inf*0=NaN)
        decay_tril = torch.exp(diff.masked_fill(~causal_m, -1e9)) * causal_m.float()
        decay_strict = torch.exp(diff.masked_fill(~strict_m, -1e9)) * strict_m.float()
        exp_gamma = torch.exp(gamma).unsqueeze(-1) * from_prev  # (B, H, N, C, 1)

        # Solve ALL (B * H * N) unit lower-triangular WY systems simultaneously in 1 batched GPU call
        kk = torch.matmul(kh, kh.transpose(-1, -2))  # (B, H, N, C, C)
        eye = torch.eye(c_len, device=q.device, dtype=q.dtype)
        lhs = eye + (bh.unsqueeze(-1) * decay_strict * kk)
        rhs = torch.cat((bh.unsqueeze(-1) * vh, (bh.unsqueeze(-1) * exp_gamma) * kh), dim=-1)  # (B, H, N, C, 2D)
        solved = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)
        u_all, w_all = solved.split(head_dim, dim=-1)  # each (B, H, N, C, D)

        # Parallel QK attention & state-carry scaling factors across all chunks
        qk_all = torch.matmul(qh, kh.transpose(-1, -2)) * decay_tril  # (B, H, N, C, C)
        q_scaled_all = exp_gamma * qh                                 # (B, H, N, C, D)
        gamma_end = gamma[:, :, :, -1:].unsqueeze(-1)                 # (B, H, N, 1, 1)
        k_exp_arg = gamma_end.squeeze(-1) - gamma                     # (B, H, N, C)
        if to_end_mask is not None:
            k_exp_arg = k_exp_arg.masked_fill(~to_end_mask, -1e9)
        k_scaled_all = torch.exp(k_exp_arg).unsqueeze(-1) * to_end * kh  # (B, H, N, C, D)
        state_decay_all = torch.exp(gamma_end) * survive_prev            # (B, H, N, 1, 1)

        # Minimal inter-chunk state carry (only N = T/128 = 16 iterations of 2 matmuls, zero CPU syncs)
        u_chunks = u_all.unbind(dim=2)
        w_chunks = w_all.unbind(dim=2)
        ks_chunks = k_scaled_all.unbind(dim=2)
        sd_chunks = state_decay_all.unbind(dim=2)

        states_list: list[torch.Tensor] = []
        u_eff_list: list[torch.Tensor] = []
        for c in range(n_chunks):
            states_list.append(state)
            u_eff = u_chunks[c] - torch.matmul(w_chunks[c], state.transpose(-1, -2))
            u_eff_list.append(u_eff)
            state = sd_chunks[c] * state + torch.matmul(u_eff.transpose(-1, -2), ks_chunks[c])

        # Hoisted parallel output projection across ALL N chunks simultaneously in 1 batched GPU call
        states_all = torch.stack(states_list, dim=2)  # (B, H, N, D, D)
        u_eff_all = torch.stack(u_eff_list, dim=2)    # (B, H, N, C, D)
        out_all = torch.matmul(q_scaled_all, states_all.transpose(-1, -2)) + torch.matmul(qk_all, u_eff_all)

        out = out_all.permute(0, 2, 3, 1, 4).reshape(bsz, t_pad, num_heads, head_dim)
        return out[:, :seq_len], state


class GatedDeltaNet(nn.Module):
    """Gated DeltaNet recurrence layer with sync-free batched WY chunking and optional `fla` Triton kernel."""

    def __init__(
        self,
        hidden_size: int,
        *,
        num_heads: int = 8,
        head_dim: int = 128,
        conv_kernel: int = 4,
        use_gate: bool = True,
        use_short_conv: bool = True,
        chunk_size: int = 128,
        rms_norm_eps: float = 1e-6,
        layer_idx: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.conv_kernel = conv_kernel
        self.use_gate = use_gate
        self.use_short_conv = use_short_conv
        self.chunk_size = chunk_size
        self.layer_idx = layer_idx

        self.q_proj = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.alpha_proj = nn.Linear(hidden_size, num_heads, bias=True)
        self.beta_proj = nn.Linear(hidden_size, num_heads, bias=True)

        if use_short_conv:
            self.conv1d = nn.Conv1d(
                3 * self.inner_dim,
                3 * self.inner_dim,
                kernel_size=conv_kernel,
                groups=3 * self.inner_dim,
                padding=0,
                bias=True,
            )
        else:
            self.conv1d = None

        self.g_proj = nn.Linear(hidden_size, self.inner_dim, bias=False) if use_gate else None
        self.o_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.o_proj = nn.Linear(self.inner_dim, hidden_size, bias=False)

    def _apply_short_conv(
        self,
        qkv: torch.Tensor,
        kv_cache: KVCache | None,
        document_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply causal depthwise Conv1d + SiLU on `qkv` `(B, T, 3*D)` with zero cross-doc leakage."""
        assert self.conv1d is not None
        x = qkv.transpose(1, 2)  # (B, C, T)
        k_size = self.conv_kernel

        if kv_cache is not None:
            rstate = kv_cache.get_recurrent_state(self.layer_idx)
            if rstate.conv_state is None:
                padded = F.pad(x, (k_size - 1, 0))
            else:
                padded = torch.cat((rstate.conv_state, x), dim=-1)
            rstate.conv_state = padded[:, :, -(k_size - 1) :].detach() if k_size > 1 else None
            return F.silu(self.conv1d(padded)).transpose(1, 2)

        if document_ids is not None and k_size > 1:
            conv_out = _DocIsolatedConv1dFn.apply(x, self.conv1d.weight, self.conv1d.bias, document_ids)
            return F.silu(conv_out).transpose(1, 2)

        return F.silu(self.conv1d(F.pad(x, (k_size - 1, 0)))).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        *,
        document_ids: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """Run gated delta-rule mixer over `x` of shape `(B, T, D)`."""
        bsz, seq_len, _ = x.shape

        qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
        if self.conv1d is not None:
            qkv = self._apply_short_conv(qkv, kv_cache, document_ids=document_ids)

        q, k, v = qkv.split(self.inner_dim, dim=-1)
        q = F.normalize(q.view(bsz, seq_len, self.num_heads, self.head_dim).float(), dim=-1)
        k = F.normalize(k.view(bsz, seq_len, self.num_heads, self.head_dim).float(), dim=-1)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).float()

        alpha = torch.sigmoid(self.alpha_proj(x).float())  # (B, T, H)
        beta = torch.sigmoid(self.beta_proj(x).float())    # (B, T, H)

        rstate = kv_cache.get_recurrent_state(self.layer_idx) if kv_cache is not None else None
        state = (
            rstate.ssm_state.float()
            if (rstate is not None and rstate.ssm_state is not None)
            else x.new_zeros(bsz, self.num_heads, self.head_dim, self.head_dim, dtype=torch.float32)
        )

        # Optional `flash-linear-attention` Triton fast path (CUDA training without doc_ids/cache)
        if _fla_chunk_gdn is not None and x.is_cuda and kv_cache is None and document_ids is None and seq_len >= 32:
            g_log = torch.log(alpha.clamp(min=1e-6))
            out_fp32, _ = _fla_chunk_gdn(q, k, v, g=g_log, beta=beta)
        elif seq_len >= 8:
            out_fp32, state = _delta_rule_chunkwise(
                q, k, v, alpha, beta, state, document_ids=document_ids, chunk_size=self.chunk_size
            )
        else:
            out_fp32, state = _delta_rule_recurrent(q, k, v, alpha, beta, state, document_ids=document_ids)

        if rstate is not None:
            rstate.ssm_state = state.detach()

        out = out_fp32.to(x.dtype)
        out = self.o_norm(out).reshape(bsz, seq_len, self.inner_dim)
        if self.g_proj is not None:
            out = out * F.silu(self.g_proj(x))
        return self.o_proj(out)
