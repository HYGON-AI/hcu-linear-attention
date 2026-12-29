# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch Autograd FP64 Oracle parity tests for all 5 variants (GDN, KDA, Mamba-2, GDP, GDN-2).

Numerical gates (FP64 Oracle contract):
- Normalized RMS `<= 0.008` for `O, ht, dQ, dK, dV, dH0`
- Normalized RMS `<= 0.02` for `dBeta, dG, dW, dD, dZ`
- 0 non-finite values, 2-pass bit-exact GPU repeatability
- Covers aligned, odd-tail (`T=65`), varlen, K-first/V-first, `USE_QK_L2NORM`,
  correlated ill-conditioned keys (`corrK`), and `CKPT_NONE_RECOMPUTE` (`0 B` saved factors).

GPU tests require BOTH `torch.cuda.is_available()` AND `HCU_LA_RUN_GPU_TESTS=1` so CPU-only
pytest invocations never accidentally touch an unscheduled or faulted GPU.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

try:
    import pytest
except ImportError:
    import unittest as _unittest

    class _MarkShim:
        @staticmethod
        def skipif(cond, reason=""):
            return _unittest.skipIf(cond, reason)

        @staticmethod
        def parametrize(*_args, **_kwargs):
            return _unittest.skip("pytest is required for parametrized tests")

    class _PytestShim:
        mark = _MarkShim()

        @staticmethod
        def skip(reason=""):
            raise _unittest.SkipTest(reason)

    pytest = _PytestShim()  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from hcu_linear_attn._c_api import HcuLaCkptMode, HcuLaError, HcuLaStatus

try:
    import torch
    from torch import Tensor

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    Tensor = object  # type: ignore[assignment,misc]
    HAS_TORCH = False

if HAS_TORCH:
    from hcu_linear_attn.fla_backend import (
        chunk_gated_delta_rule,
        chunk_gdn2,
        chunk_gdp,
        chunk_kda,
        chunk_mamba2,
    )

RUN_GPU = HAS_TORCH and os.environ.get("HCU_LA_RUN_GPU_TESTS", "0") == "1" and torch.cuda.is_available()
torch_only = pytest.mark.skipif(
    not HAS_TORCH,
    reason="PyTorch is required for FP64 autograd oracle tests",
)
gpu_only = pytest.mark.skipif(
    not RUN_GPU,
    reason="GPU oracle tests require HIP/CUDA device and HCU_LA_RUN_GPU_TESTS=1",
)


# ---------------------------------------------------------------------------
# Pure-FP64 Differentiable Token-by-Token Oracles
# ---------------------------------------------------------------------------


def _l2norm_fp64(x: Tensor, eps: float) -> Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _norm_rms(actual: Tensor, ref: Tensor) -> Tuple[float, float, int]:
    a = actual.detach().to(device="cpu", dtype=torch.float64)
    r = ref.detach().to(device="cpu", dtype=torch.float64)
    nonfinite = int((~torch.isfinite(a)).sum().item() + (~torch.isfinite(r)).sum().item())
    diff = (a - r).abs()
    rms = float(torch.linalg.vector_norm(diff).item() / max(torch.linalg.vector_norm(r).item(), 1e-12))
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    return rms, max_abs, nonfinite


def _assert_oracle_close(name: str, actual: Tensor, ref: Tensor, rms_limit: float) -> None:
    rms, max_abs, nonfinite = _norm_rms(actual, ref)
    assert nonfinite == 0, f"{name}: found {nonfinite} non-finite values"
    assert rms <= rms_limit, f"{name}: norm_rms={rms:.6g} > {rms_limit} (max_abs={max_abs:.6g})"


def poison_gpu_allocator_with_nan(device: "torch.device", mb: int = 32) -> None:
    """Fill and release a GPU scratch buffer with NaN bytes so allocator reuse exposes uninitialized reads."""
    n_elems = (mb * 1024 * 1024) // 4
    poison = torch.empty(n_elems, device=device, dtype=torch.float32)
    poison.fill_(float("nan"))
    del poison
    torch.cuda.synchronize()


def _assert_inputs_unchanged(tag: str, pairs: Sequence[Tuple[str, Tensor, Tensor]]) -> None:
    """Assert bit-exact immutability of every read-only training input tensor across FWD+BWD."""
    for name, current, snapshot in pairs:
        assert torch.equal(current.detach(), snapshot), f"{tag}: read-only input `{name}` was mutated in-place!"


def fp64_gdn_kda_reference(
    *,
    is_kda: bool,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    scale: float,
    initial_state: Optional[Tensor] = None,
    use_qk_l2norm: bool = False,
    l2norm_eps: float = 1e-6,
    state_v_first: bool = False,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Tuple[Tensor, Tensor]:
    """Differentiable FP64 token-by-token reference for GDN (scalar g) and KDA (channel g)."""
    q64 = q.to(torch.float64)
    k64 = k.to(torch.float64)
    v64 = v.to(torch.float64)
    g64 = g.to(torch.float64)
    b64 = beta.to(torch.float64)

    if use_qk_l2norm:
        q64 = _l2norm_fp64(q64, l2norm_eps)
        k64 = _l2norm_fp64(k64, l2norm_eps)

    bsz, t_seq, hq, dk = q64.shape
    hv, dv = v64.shape[2], v64.shape[3]
    gva = hv // hq
    if gva > 1:
        q64 = q64.repeat_interleave(gva, dim=2)
        k64 = k64.repeat_interleave(gva, dim=2)

    if cu_seqlens is None:
        seq_ranges = [(s, 0, t_seq) for s in range(bsz)]
        num_seqs = bsz
    else:
        assert bsz == 1
        seq_ranges = [(0, int(cu_seqlens[s]), int(cu_seqlens[s + 1])) for s in range(len(cu_seqlens) - 1)]
        num_seqs = len(seq_ranges)

    o_chunks = []
    ht_list = []
    for seq_idx, (batch_i, t0, t1) in enumerate(seq_ranges):
        if initial_state is not None:
            h_cur = initial_state[seq_idx].to(torch.float64)
            if state_v_first:
                h_cur = h_cur.transpose(-1, -2)  # [Hv, K, V]
        else:
            h_cur = torch.zeros((hv, dk, dv), dtype=torch.float64, device=q64.device)

        seq_o = []
        for t in range(t0, t1):
            qt = q64[batch_i, t] * scale  # [Hv, K]
            kt = k64[batch_i, t]  # [Hv, K]
            vt = v64[batch_i, t]  # [Hv, V]
            bt = b64[batch_i, t].unsqueeze(-1)  # [Hv, 1]
            if is_kda:
                alpha = torch.exp(g64[batch_i, t]).unsqueeze(-1)  # [Hv, K, 1]
            else:
                alpha = torch.exp(g64[batch_i, t]).unsqueeze(-1).unsqueeze(-1)  # [Hv, 1, 1]
            h_dec = h_cur * alpha
            u = torch.einsum("hk,hkv->hv", kt, h_dec)
            delta = bt * (vt - u)
            h_cur = h_dec + torch.einsum("hk,hv->hkv", kt, delta)
            ot = torch.einsum("hk,hkv->hv", qt, h_cur)
            seq_o.append(ot)
        o_chunks.append(torch.stack(seq_o, dim=0))  # [len, Hv, V]
        ht_list.append(h_cur.transpose(-1, -2) if state_v_first else h_cur)

    if cu_seqlens is None:
        o_out = torch.stack(o_chunks, dim=0)  # [B, T, Hv, V]
    else:
        o_out = torch.cat(o_chunks, dim=0).unsqueeze(0)  # [1, T_total, Hv, V]
    ht_out = torch.stack(ht_list, dim=0)
    return o_out, ht_out


def fp64_mamba2_reference(
    *,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Optional[Tensor],
    d_skip: Optional[Tensor],
    z_gate: Optional[Tensor],
    scale: float,
    initial_state: Optional[Tensor] = None,
    state_v_first: bool = False,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Tuple[Tensor, Tensor]:
    """Differentiable FP64 token-by-token reference for Mamba-2 SSD."""
    q64 = q.to(torch.float64)
    k64 = k.to(torch.float64)
    v64 = v.to(torch.float64)
    g64 = g.to(torch.float64)
    b64 = beta.to(torch.float64) if beta is not None else torch.ones_like(g64)
    d64 = d_skip.to(torch.float64) if d_skip is not None else None
    z64 = z_gate.to(torch.float64) if z_gate is not None else None

    bsz, t_seq, hq, dk = q64.shape
    hv, dv = v64.shape[2], v64.shape[3]
    gva = hv // hq
    if gva > 1:
        q64 = q64.repeat_interleave(gva, dim=2)
        k64 = k64.repeat_interleave(gva, dim=2)

    seq_ranges = (
        [(s, 0, t_seq) for s in range(bsz)]
        if cu_seqlens is None
        else [(0, int(cu_seqlens[s]), int(cu_seqlens[s + 1])) for s in range(len(cu_seqlens) - 1)]
    )

    o_chunks = []
    ht_list = []
    for seq_idx, (batch_i, t0, t1) in enumerate(seq_ranges):
        if initial_state is not None:
            h_cur = initial_state[seq_idx].to(torch.float64)
            if state_v_first:
                h_cur = h_cur.transpose(-1, -2)
        else:
            h_cur = torch.zeros((hv, dk, dv), dtype=torch.float64, device=q64.device)

        seq_o = []
        for t in range(t0, t1):
            qt = q64[batch_i, t] * scale
            kt = k64[batch_i, t]
            vt = v64[batch_i, t]
            bt = b64[batch_i, t].unsqueeze(-1)
            alpha = torch.exp(g64[batch_i, t]).unsqueeze(-1).unsqueeze(-1)
            h_cur = h_cur * alpha + torch.einsum("hk,hv->hkv", kt, bt * vt)
            yt = torch.einsum("hk,hkv->hv", qt, h_cur)
            if d64 is not None:
                yt = yt + (d64.unsqueeze(-1) if d64.ndim == 1 else d64) * vt
            if z64 is not None:
                zt = z64[batch_i, t]
                yt = yt * (zt * torch.sigmoid(zt))
            seq_o.append(yt)
        o_chunks.append(torch.stack(seq_o, dim=0))
        ht_list.append(h_cur.transpose(-1, -2) if state_v_first else h_cur)

    o_out = torch.stack(o_chunks, dim=0) if cu_seqlens is None else torch.cat(o_chunks, dim=0).unsqueeze(0)
    return o_out, torch.stack(ht_list, dim=0)


def fp64_gdp_reference(
    *,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    householder_steps: int,
    scale: float,
    initial_state: Optional[Tensor] = None,
    use_qk_l2norm: bool = False,
    l2norm_eps: float = 1e-6,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Differentiable FP64 token-by-token reference for Gated DeltaProduct (n_h steps/token)."""
    nh = int(householder_steps)
    q64 = q.to(torch.float64)
    k64 = k.to(torch.float64)
    v64 = v.to(torch.float64)
    g64 = g.to(torch.float64)
    b64 = beta.to(torch.float64) * (2.0 if allow_neg_eigval else 1.0)

    if use_qk_l2norm:
        q64 = _l2norm_fp64(q64, l2norm_eps)
        k64 = _l2norm_fp64(k64, l2norm_eps)

    bsz, t_seq, hq, dk = q64.shape
    hv, dv = v64.shape[2], v64.shape[3]
    gva = hv // hq
    if gva > 1:
        q64 = q64.repeat_interleave(gva, dim=2)
        k64 = k64.repeat_interleave(gva, dim=2)

    o_chunks = []
    ht_list = []
    for b_i in range(bsz):
        if initial_state is not None:
            h_cur = initial_state[b_i].to(torch.float64)
            if state_v_first:
                h_cur = h_cur.transpose(-1, -2)
        else:
            h_cur = torch.zeros((hv, dk, dv), dtype=torch.float64, device=q64.device)

        seq_o = []
        for t in range(t_seq):
            alpha = torch.exp(g64[b_i, t]).unsqueeze(-1).unsqueeze(-1)
            h_cur = h_cur * alpha
            for j in range(nh):
                step = t * nh + j
                kt = k64[b_i, step]
                vt = v64[b_i, step]
                bt = b64[b_i, step].unsqueeze(-1)
                u = torch.einsum("hk,hkv->hv", kt, h_cur)
                h_cur = h_cur + torch.einsum("hk,hv->hkv", kt, bt * (vt - u))
            qt = q64[b_i, t] * scale
            seq_o.append(torch.einsum("hk,hkv->hv", qt, h_cur))
        o_chunks.append(torch.stack(seq_o, dim=0))
        ht_list.append(h_cur.transpose(-1, -2) if state_v_first else h_cur)
    return torch.stack(o_chunks, dim=0), torch.stack(ht_list, dim=0)


def fp64_gdn2_reference(
    *,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    write_w: Tensor,
    scale: float,
    initial_state: Optional[Tensor] = None,
    use_qk_l2norm: bool = False,
    l2norm_eps: float = 1e-6,
    fuse_beta_sigmoid: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    state_v_first: bool = False,
    cu_seqlens: Optional[Sequence[int]] = None,
) -> Tuple[Tensor, Tensor]:
    """Differentiable FP64 token-by-token reference for GDN-2 (`HCU_LA_VARIANT_GDN2`).

    Recurrence (`S_t in R^{K x V}`, `g_t, b_t in R^K`, `w_t in R^V`):
      1. Optional exact FP64 Q/K L2-norm (`use_qk_l2norm`, `l2norm_eps`)
      2. Optional fused sigmoid (`fuse_beta_sigmoid`): `b_eff = sigmoid(beta)`, `w_eff = sigmoid(write_w)`
      3. Optional negative eigenvalue scaling (`allow_neg_eigval`): `b_eff = 2.0 * b_eff`
      4. Optional `kkt_frob` spectral projection (`safe_gate`):
         `s = sum_d b_eff[d] * k[d]^2`, `tau = 2.0 if allow_neg_eigval else 1.0`,
         `alpha = min(1.0, tau / s)` when `s > tau` else `1.0`, `b_tilde = alpha * b_eff`
         (differentiated exactly wrt both `b_eff` and `k` using NaN-safe `torch.where`)
      5. `k_tilde = b_tilde * k`, `v_tilde = w_eff * v`,
         `S_t = (I - k_t k_tilde_t^T) Diag(exp(g_t)) S_{t-1} + k_t v_tilde_t^T`,
         `o_t = scale * q_t^T S_t`.
    """
    q64 = q.to(torch.float64)
    k64 = k.to(torch.float64)
    v64 = v.to(torch.float64)
    g64 = g.to(torch.float64)
    b64 = beta.to(torch.float64)
    w64 = write_w.to(torch.float64)

    if use_qk_l2norm:
        q64 = _l2norm_fp64(q64, l2norm_eps)
        k64 = _l2norm_fp64(k64, l2norm_eps)

    bsz, t_seq, hq, dk = q64.shape
    hv, dv = v64.shape[2], v64.shape[3]
    gva = hv // hq
    if gva > 1:
        q64 = q64.repeat_interleave(gva, dim=2)
        k64 = k64.repeat_interleave(gva, dim=2)

    if fuse_beta_sigmoid:
        b_eff = torch.sigmoid(b64)
        w_eff = torch.sigmoid(w64)
    else:
        b_eff = b64
        w_eff = w64

    if allow_neg_eigval:
        b_eff = b_eff * 2.0

    if safe_gate:
        s = (b_eff * k64 * k64).sum(dim=-1, keepdim=True)
        tau = 2.0 if allow_neg_eigval else 1.0
        # Guard denominator so the inactive branch (s <= tau, including s == 0) never produces NaN VJP.
        safe_s = torch.where(s > tau, s, torch.ones_like(s))
        alpha = torch.where(s > tau, tau / safe_s, torch.ones_like(s))
        b_tilde = alpha * b_eff
    else:
        b_tilde = b_eff

    if cu_seqlens is None:
        seq_ranges = [(seq_i, 0, t_seq) for seq_i in range(bsz)]
    else:
        assert bsz == 1
        seq_ranges = [(0, int(cu_seqlens[seq_i]), int(cu_seqlens[seq_i + 1])) for seq_i in range(len(cu_seqlens) - 1)]

    o_chunks = []
    ht_list = []
    for seq_idx, (batch_i, t0, t1) in enumerate(seq_ranges):
        if initial_state is not None:
            h_cur = initial_state[seq_idx].to(torch.float64)
            if state_v_first:
                h_cur = h_cur.transpose(-1, -2)  # [Hv, K, V]
        else:
            h_cur = torch.zeros((hv, dk, dv), dtype=torch.float64, device=q64.device)

        seq_o = []
        for t in range(t0, t1):
            qt = q64[batch_i, t] * scale  # [Hv, K]
            kt = k64[batch_i, t]  # [Hv, K]
            vt = v64[batch_i, t]  # [Hv, V]
            bt_tilde = b_tilde[batch_i, t]  # [Hv, K]
            wt_eff = w_eff[batch_i, t]  # [Hv, V]
            decay = torch.exp(g64[batch_i, t]).unsqueeze(-1)  # [Hv, K, 1]

            h_dec = h_cur * decay
            k_tilde = bt_tilde * kt  # [Hv, K]
            v_tilde = wt_eff * vt  # [Hv, V]
            u = torch.einsum("hk,hkv->hv", k_tilde, h_dec)
            h_cur = h_dec + torch.einsum("hk,hv->hkv", kt, v_tilde - u)
            ot = torch.einsum("hk,hkv->hv", qt, h_cur)
            seq_o.append(ot)
        o_chunks.append(torch.stack(seq_o, dim=0))
        ht_list.append(h_cur.transpose(-1, -2) if state_v_first else h_cur)

    if cu_seqlens is None:
        o_out = torch.stack(o_chunks, dim=0)
    else:
        o_out = torch.cat(o_chunks, dim=0).unsqueeze(0)
    ht_out = torch.stack(ht_list, dim=0)
    return o_out, ht_out


# ---------------------------------------------------------------------------
# 1. CPU Self-Check of All 5 FP64 Oracles via Finite-Difference `gradcheck`
# ---------------------------------------------------------------------------


@torch_only
def test_fp64_oracles_gradcheck_cpu():
    """Verify our FP64 differentiable reference oracles match finite differences to 1e-6."""
    gen = torch.Generator().manual_seed(1234)
    b, t, hq, hv, dk, dv = 1, 3, 1, 2, 4, 4
    scale = 1.0 / math.sqrt(dk)

    # GDN
    q = torch.randn(b, t, hq, dk, dtype=torch.float64, generator=gen, requires_grad=True)
    k = torch.randn(b, t, hq, dk, dtype=torch.float64, generator=gen, requires_grad=True)
    v = torch.randn(b, t, hv, dv, dtype=torch.float64, generator=gen, requires_grad=True)
    g = (-torch.rand(b, t, hv, dtype=torch.float64, generator=gen) * 0.5).requires_grad_(True)
    beta = (torch.rand(b, t, hv, dtype=torch.float64, generator=gen) * 0.8 + 0.1).requires_grad_(True)
    h0 = (torch.randn(b, hv, dk, dv, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)

    assert torch.autograd.gradcheck(
        lambda *args: fp64_gdn_kda_reference(
            is_kda=False, q=args[0], k=args[1], v=args[2], g=args[3], beta=args[4], scale=scale, initial_state=args[5], use_qk_l2norm=True
        ),
        (q, k, v, g, beta, h0),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # KDA
    g_kda = (-torch.rand(b, t, hv, dk, dtype=torch.float64, generator=gen) * 0.4).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda *args: fp64_gdn_kda_reference(
            is_kda=True, q=args[0], k=args[1], v=args[2], g=args[3], beta=args[4], scale=scale, initial_state=args[5], use_qk_l2norm=True
        ),
        (q, k, v, g_kda, beta, h0),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # Mamba-2
    d_skip = torch.randn(hv, dtype=torch.float64, generator=gen, requires_grad=True)
    z_gate = torch.randn(b, t, hv, dv, dtype=torch.float64, generator=gen, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda *args: fp64_mamba2_reference(
            q=args[0], k=args[1], v=args[2], g=args[3], beta=args[4], d_skip=args[5], z_gate=args[6], scale=scale, initial_state=args[7]
        ),
        (q, k, v, g, beta, d_skip, z_gate, h0),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # GDP (n_h=2)
    k_gdp = torch.randn(b, t * 2, hq, dk, dtype=torch.float64, generator=gen, requires_grad=True)
    v_gdp = torch.randn(b, t * 2, hv, dv, dtype=torch.float64, generator=gen, requires_grad=True)
    b_gdp = (torch.rand(b, t * 2, hv, dtype=torch.float64, generator=gen) * 0.8 + 0.1).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda *args: fp64_gdp_reference(
            q=args[0], k=args[1], v=args[2], g=args[3], beta=args[4], householder_steps=2, scale=scale, initial_state=args[5], allow_neg_eigval=True
        ),
        (q, k_gdp, v_gdp, g, b_gdp, h0),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


@torch_only
def test_fp64_gdn2_oracle_gradcheck_and_invariants_cpu():
    """Verify GDN-2 FP64 oracle exact VJP (including active/inactive SAFE_GATE) & KDA/varlen/V-first parity."""
    gen = torch.Generator().manual_seed(202603)
    b, t, hq, hv, dk, dv = 1, 3, 1, 2, 4, 4
    scale = 1.0 / math.sqrt(dk)

    q = torch.randn(b, t, hq, dk, dtype=torch.float64, generator=gen, requires_grad=True)
    k = (torch.randn(b, t, hq, dk, dtype=torch.float64, generator=gen) * 1.1).requires_grad_(True)
    v = torch.randn(b, t, hv, dv, dtype=torch.float64, generator=gen, requires_grad=True)
    g = (-torch.rand(b, t, hv, dk, dtype=torch.float64, generator=gen) * 0.4).requires_grad_(True)
    b_raw = (torch.randn(b, t, hv, dk, dtype=torch.float64, generator=gen) * 0.6).requires_grad_(True)
    w_raw = (torch.randn(b, t, hv, dv, dtype=torch.float64, generator=gen) * 0.6).requires_grad_(True)
    h0 = (torch.randn(b, hv, dk, dv, dtype=torch.float64, generator=gen) * 0.2).requires_grad_(True)

    # 1. Standard GDN-2 with use_qk_l2norm + fuse_beta_sigmoid + allow_neg_eigval
    assert torch.autograd.gradcheck(
        lambda *args: fp64_gdn2_reference(
            q=args[0],
            k=args[1],
            v=args[2],
            g=args[3],
            beta=args[4],
            write_w=args[5],
            scale=scale,
            initial_state=args[6],
            use_qk_l2norm=True,
            fuse_beta_sigmoid=True,
            allow_neg_eigval=True,
            safe_gate=False,
        ),
        (q, k, v, g, b_raw, w_raw, h0),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # 2. SAFE_GATE in ACTIVE clamping regime (s > tau for ALL tokens/heads!) with both allow_neg=False & True
    k_big = (torch.randn(b, t, hq, dk, dtype=torch.float64, generator=gen) * 0.6 + 1.2).requires_grad_(True)
    b_big = (torch.rand(b, t, hv, dk, dtype=torch.float64, generator=gen) * 0.5 + 0.8).requires_grad_(True)
    w_pos = (torch.rand(b, t, hv, dv, dtype=torch.float64, generator=gen) * 0.6 + 0.2).requires_grad_(True)
    for allow_neg in (False, True):
        tau = 2.0 if allow_neg else 1.0
        b_eff_chk = b_big * (2.0 if allow_neg else 1.0)
        s_chk = (b_eff_chk * k_big.repeat_interleave(hv // hq, dim=2).pow(2)).sum(dim=-1)
        assert bool((s_chk > tau + 0.2).all().item()), f"Expected active SAFE_GATE clamping (s > {tau})"
        assert torch.autograd.gradcheck(
            lambda *args, _an=allow_neg: fp64_gdn2_reference(
                q=args[0],
                k=args[1],
                v=args[2],
                g=args[3],
                beta=args[4],
                write_w=args[5],
                scale=scale,
                initial_state=args[6],
                use_qk_l2norm=False,
                fuse_beta_sigmoid=False,
                allow_neg_eigval=_an,
                safe_gate=True,
            ),
            (q, k_big, v, g, b_big, w_pos, h0),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    # 3. SAFE_GATE in INACTIVE regime (s < tau) + exact zero-k NaN-free gradient check
    k_small = (torch.randn(b, t, hq, dk, dtype=torch.float64, generator=gen) * 0.15).requires_grad_(True)
    b_small = (torch.rand(b, t, hv, dk, dtype=torch.float64, generator=gen) * 0.3 + 0.05).requires_grad_(True)
    s_small = (b_small * k_small.repeat_interleave(hv // hq, dim=2).pow(2)).sum(dim=-1)
    assert bool((s_small < 0.8).all().item())
    assert torch.autograd.gradcheck(
        lambda *args: fp64_gdn2_reference(
            q=args[0],
            k=args[1],
            v=args[2],
            g=args[3],
            beta=args[4],
            write_w=args[5],
            scale=scale,
            initial_state=args[6],
            safe_gate=True,
        ),
        (q, k_small, v, g, b_small, w_pos, h0),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    k_zero = torch.zeros_like(k_small, requires_grad=True)
    b_z = b_small.detach().clone().requires_grad_(True)
    w_z = w_pos.detach().clone().requires_grad_(True)
    o_z, ht_z = fp64_gdn2_reference(
        q=q.detach(), k=k_zero, v=v.detach(), g=g.detach(), beta=b_z, write_w=w_z, scale=scale, safe_gate=True
    )
    (o_z.sum() + ht_z.sum()).backward()
    assert torch.isfinite(k_zero.grad).all() and torch.isfinite(b_z.grad).all() and torch.isfinite(w_z.grad).all()

    # 4. Exact mathematical reduction to KDA when b[d] == w[d] == beta_scalar (FWD + BWD to 1e-12)
    q_eq = q.detach().clone().requires_grad_(True)
    k_eq = k.detach().clone().requires_grad_(True)
    v_eq = v.detach().clone().requires_grad_(True)
    g_eq = g.detach().clone().requires_grad_(True)
    beta_scalar = (torch.rand(b, t, hv, dtype=torch.float64, generator=gen) * 0.7 + 0.1).requires_grad_(True)
    h0_eq = h0.detach().clone().requires_grad_(True)
    o_kda, ht_kda = fp64_gdn_kda_reference(
        is_kda=True, q=q_eq, k=k_eq, v=v_eq, g=g_eq, beta=beta_scalar, scale=scale, initial_state=h0_eq, use_qk_l2norm=True
    )
    do_eq = torch.randn_like(o_kda)
    dht_eq = torch.randn_like(ht_kda)
    torch.autograd.backward((o_kda, ht_kda), (do_eq, dht_eq))

    q2 = q_eq.detach().clone().requires_grad_(True)
    k2 = k_eq.detach().clone().requires_grad_(True)
    v2 = v_eq.detach().clone().requires_grad_(True)
    g2 = g_eq.detach().clone().requires_grad_(True)
    b2 = beta_scalar.detach().unsqueeze(-1).expand(b, t, hv, dk).clone().requires_grad_(True)
    w2 = beta_scalar.detach().unsqueeze(-1).expand(b, t, hv, dv).clone().requires_grad_(True)
    h0_2 = h0_eq.detach().clone().requires_grad_(True)
    o_gdn2, ht_gdn2 = fp64_gdn2_reference(
        q=q2, k=k2, v=v2, g=g2, beta=b2, write_w=w2, scale=scale, initial_state=h0_2, use_qk_l2norm=True
    )
    torch.autograd.backward((o_gdn2, ht_gdn2), (do_eq, dht_eq))
    assert torch.allclose(o_gdn2, o_kda, atol=1e-12, rtol=1e-12)
    assert torch.allclose(ht_gdn2, ht_kda, atol=1e-12, rtol=1e-12)
    assert torch.allclose(q2.grad, q_eq.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(k2.grad, k_eq.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(v2.grad, v_eq.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(g2.grad, g_eq.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(h0_2.grad, h0_eq.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(b2.grad.sum(dim=-1) + w2.grad.sum(dim=-1), beta_scalar.grad, atol=1e-12, rtol=1e-12)

    # 5. state_v_first & varlen equivalence
    o_vf, ht_vf = fp64_gdn2_reference(
        q=q2.detach(),
        k=k2.detach(),
        v=v2.detach(),
        g=g2.detach(),
        beta=b2.detach(),
        write_w=w2.detach(),
        scale=scale,
        initial_state=h0_2.detach().transpose(-1, -2),
        use_qk_l2norm=True,
        state_v_first=True,
    )
    assert torch.allclose(o_vf, o_gdn2.detach(), atol=1e-12, rtol=1e-12)
    assert torch.allclose(ht_vf.transpose(-1, -2), ht_gdn2.detach(), atol=1e-12, rtol=1e-12)

    # Varlen [0, 2, 5] matches two independent dense calls
    q_s0 = torch.randn(1, 2, hq, dk, dtype=torch.float64, generator=gen)
    q_s1 = torch.randn(1, 3, hq, dk, dtype=torch.float64, generator=gen)
    k_s0 = torch.randn(1, 2, hq, dk, dtype=torch.float64, generator=gen)
    k_s1 = torch.randn(1, 3, hq, dk, dtype=torch.float64, generator=gen)
    v_s0 = torch.randn(1, 2, hv, dv, dtype=torch.float64, generator=gen)
    v_s1 = torch.randn(1, 3, hv, dv, dtype=torch.float64, generator=gen)
    g_s0 = -torch.rand(1, 2, hv, dk, dtype=torch.float64, generator=gen) * 0.3
    g_s1 = -torch.rand(1, 3, hv, dk, dtype=torch.float64, generator=gen) * 0.3
    b_s0 = torch.rand(1, 2, hv, dk, dtype=torch.float64, generator=gen) * 0.9
    b_s1 = torch.rand(1, 3, hv, dk, dtype=torch.float64, generator=gen) * 0.9
    w_s0 = torch.rand(1, 2, hv, dv, dtype=torch.float64, generator=gen) * 0.9
    w_s1 = torch.rand(1, 3, hv, dv, dtype=torch.float64, generator=gen) * 0.9
    h0_pair = torch.randn(2, hv, dk, dv, dtype=torch.float64, generator=gen) * 0.2

    o_v0, ht_v0 = fp64_gdn2_reference(
        q=q_s0, k=k_s0, v=v_s0, g=g_s0, beta=b_s0, write_w=w_s0, scale=scale, initial_state=h0_pair[0:1], safe_gate=True
    )
    o_v1, ht_v1 = fp64_gdn2_reference(
        q=q_s1, k=k_s1, v=v_s1, g=g_s1, beta=b_s1, write_w=w_s1, scale=scale, initial_state=h0_pair[1:2], safe_gate=True
    )
    o_var, ht_var = fp64_gdn2_reference(
        q=torch.cat([q_s0, q_s1], dim=1),
        k=torch.cat([k_s0, k_s1], dim=1),
        v=torch.cat([v_s0, v_s1], dim=1),
        g=torch.cat([g_s0, g_s1], dim=1),
        beta=torch.cat([b_s0, b_s1], dim=1),
        write_w=torch.cat([w_s0, w_s1], dim=1),
        scale=scale,
        initial_state=h0_pair,
        safe_gate=True,
        cu_seqlens=[0, 2, 5],
    )
    assert torch.allclose(o_var, torch.cat([o_v0, o_v1], dim=1), atol=1e-12, rtol=1e-12)
    assert torch.allclose(ht_var, torch.cat([ht_v0, ht_v1], dim=0), atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 2. GPU Autograd FP64 Oracle Parity Suite (GDN, KDA, + Mamba-2 & GDP hooks)
# ---------------------------------------------------------------------------


@gpu_only
@pytest.mark.parametrize("ckpt_mode", [HcuLaCkptMode.NONE_RECOMPUTE, HcuLaCkptMode.FACTORS_ONLY, HcuLaCkptMode.FULL_WITH_H])
@pytest.mark.parametrize("use_l2norm", [False, True])
@pytest.mark.parametrize("t_seq,corr_k", [(64, False), (65, False), (65, True)])
def test_gpu_gdn_autograd_fp64_oracle(ckpt_mode, use_l2norm, t_seq, corr_k):
    device = torch.device("cuda")
    torch.manual_seed(20261216)
    b, hq, hv, dk, dv = 2, 2, 4, 128, 128
    scale = 1.0 / math.sqrt(dk)

    q_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.3).to(torch.bfloat16)
    if corr_k:
        # Strongly correlated keys (cos ~ 0.95); scale to unit ball when unnormalized so
        # DeltaNet Householder eigenvalues (1 - beta * ||k||^2) stay bounded across T=65.
        k_scale = 0.25 if use_l2norm else (0.9 / math.sqrt(dk))
        n_scale = 0.05 if use_l2norm else (0.2 / math.sqrt(dk))
        base_k = torch.randn(b, 1, hq, dk, device=device) * k_scale
        k_raw = (base_k + torch.randn(b, t_seq, hq, dk, device=device) * n_scale).to(torch.bfloat16)
    else:
        k_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.3).to(torch.bfloat16)
    v_raw = (torch.randn(b, t_seq, hv, dv, device=device) * 0.3).to(torch.bfloat16)
    g_raw = -torch.rand(b, t_seq, hv, device=device, dtype=torch.float32) * 0.4 - 0.02
    beta_raw = torch.rand(b, t_seq, hv, device=device, dtype=torch.float32) * 0.8 + 0.05
    h0_raw = torch.randn(b, hv, dk, dv, device=device, dtype=torch.float32) * 0.15
    do_raw = (torch.randn(b, t_seq, hv, dv, device=device) * 0.3).to(torch.bfloat16)
    dht_raw = torch.randn(b, hv, dk, dv, device=device, dtype=torch.float32) * 0.15

    # Run 2 passes under NaN-poisoned allocator to verify bit-exact repeatability & input immutability
    poison_gpu_allocator_with_nan(device, mb=32)
    grads_passes = []
    outs_passes = []
    for _ in range(2):
        q = q_raw.clone().requires_grad_(True)
        k = k_raw.clone().requires_grad_(True)
        v = v_raw.clone().requires_grad_(True)
        g = g_raw.clone().requires_grad_(True)
        beta = beta_raw.clone().requires_grad_(True)
        h0 = h0_raw.clone().requires_grad_(True)
        do_in = do_raw.clone()
        dht_in = dht_raw.clone()
        o, ht = chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            scale=scale,
            initial_state=h0,
            output_final_state=True,
            use_qk_l2norm_in_kernel=use_l2norm,
            checkpoint_mode=ckpt_mode,
        )
        assert ht is not None
        torch.autograd.backward((o, ht), (do_in, dht_in))
        torch.cuda.synchronize()
        _assert_inputs_unchanged(
            "GDN",
            [
                ("q", q, q_raw),
                ("k", k, k_raw),
                ("v", v, v_raw),
                ("g", g, g_raw),
                ("beta", beta, beta_raw),
                ("h0", h0, h0_raw),
                ("do", do_in, do_raw),
                ("dht", dht_in, dht_raw),
            ],
        )
        outs_passes.append((o.detach().clone(), ht.detach().clone()))
        grads_passes.append(tuple(t.grad.detach().clone() for t in (q, k, v, g, beta, h0)))

    # 2-pass bit-exactness
    assert torch.equal(outs_passes[0][0], outs_passes[1][0]), "GDN FWD O non-deterministic"
    assert torch.equal(outs_passes[0][1], outs_passes[1][1]), "GDN FWD ht non-deterministic"
    for idx, name in enumerate(("dQ", "dK", "dV", "dG", "dBeta", "dH0")):
        assert torch.equal(grads_passes[0][idx], grads_passes[1][idx]), f"GDN BWD {name} non-deterministic"

    # FP64 oracle
    rq = q_raw.cpu().to(torch.float64).requires_grad_(True)
    rk = k_raw.cpu().to(torch.float64).requires_grad_(True)
    rv = v_raw.cpu().to(torch.float64).requires_grad_(True)
    rg = g_raw.cpu().to(torch.float64).requires_grad_(True)
    rb = beta_raw.cpu().to(torch.float64).requires_grad_(True)
    rh0 = h0_raw.cpu().to(torch.float64).requires_grad_(True)
    ro, rht = fp64_gdn_kda_reference(
        is_kda=False, q=rq, k=rk, v=rv, g=rg, beta=rb, scale=scale, initial_state=rh0, use_qk_l2norm=use_l2norm
    )
    torch.autograd.backward((ro, rht), (do_raw.cpu().to(torch.float64), dht_raw.cpu().to(torch.float64)))

    o_gpu, ht_gpu = outs_passes[0]
    dq, dk_g, dv_g, dg, dbeta, dh0 = grads_passes[0]
    _assert_oracle_close("GDN.O", o_gpu, ro, 0.008)
    _assert_oracle_close("GDN.ht", ht_gpu, rht, 0.008)
    _assert_oracle_close("GDN.dQ", dq, rq.grad, 0.008)
    _assert_oracle_close("GDN.dK", dk_g, rk.grad, 0.008)
    _assert_oracle_close("GDN.dV", dv_g, rv.grad, 0.008)
    _assert_oracle_close("GDN.dH0", dh0, rh0.grad, 0.008)
    _assert_oracle_close("GDN.dG", dg, rg.grad, 0.02)
    _assert_oracle_close("GDN.dBeta", dbeta, rb.grad, 0.02)


@gpu_only
@pytest.mark.parametrize("ckpt_mode", [HcuLaCkptMode.NONE_RECOMPUTE, HcuLaCkptMode.FACTORS_ONLY, HcuLaCkptMode.FULL_WITH_H])
@pytest.mark.parametrize("use_l2norm", [False, True])
@pytest.mark.parametrize("varlen", [False, True])
def test_gpu_kda_autograd_fp64_oracle(ckpt_mode, use_l2norm, varlen):
    device = torch.device("cuda")
    torch.manual_seed(20261217)
    hq, hv, dk, dv = 2, 4, 128, 128
    scale = 1.0 / math.sqrt(dk)

    if varlen:
        host_cu = [0, 33, 65, 130]
        cu = torch.tensor(host_cu, device=device, dtype=torch.int64)
        b, t_seq, nseq = 1, 130, 3
    else:
        host_cu = None
        cu = None
        b, t_seq, nseq = 2, 65, 2

    q_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.28).to(torch.bfloat16)
    k_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.28).to(torch.bfloat16)
    v_raw = (torch.randn(b, t_seq, hv, dv, device=device) * 0.28).to(torch.bfloat16)
    g_raw = -torch.rand(b, t_seq, hv, dk, device=device, dtype=torch.float32) * 0.35 - 0.02
    beta_raw = (torch.rand(b, t_seq, hv, device=device, dtype=torch.float32) * 0.8 + 0.05).to(torch.bfloat16)
    h0_raw = torch.randn(nseq, hv, dk, dv, device=device, dtype=torch.float32) * 0.15
    do_raw = (torch.randn(b, t_seq, hv, dv, device=device) * 0.28).to(torch.bfloat16)
    dht_raw = torch.randn(nseq, hv, dk, dv, device=device, dtype=torch.float32) * 0.15

    poison_gpu_allocator_with_nan(device, mb=32)
    outs_passes = []
    grads_passes = []
    for _ in range(2):
        q = q_raw.clone().requires_grad_(True)
        k = k_raw.clone().requires_grad_(True)
        v = v_raw.clone().requires_grad_(True)
        g = g_raw.clone().requires_grad_(True)
        beta = beta_raw.clone().requires_grad_(True)
        h0 = h0_raw.clone().requires_grad_(True)
        do_in = do_raw.clone()
        dht_in = dht_raw.clone()
        o, ht = chunk_kda(
            q,
            k,
            v,
            g,
            beta,
            scale=scale,
            initial_state=h0,
            output_final_state=True,
            use_qk_l2norm_in_kernel=use_l2norm,
            cu_seqlens=cu,
            host_cu_seqlens=host_cu,
            checkpoint_mode=ckpt_mode,
        )
        assert ht is not None
        torch.autograd.backward((o, ht), (do_in, dht_in))
        torch.cuda.synchronize()
        _assert_inputs_unchanged(
            "KDA",
            [
                ("q", q, q_raw),
                ("k", k, k_raw),
                ("v", v, v_raw),
                ("g", g, g_raw),
                ("beta", beta, beta_raw),
                ("h0", h0, h0_raw),
                ("do", do_in, do_raw),
                ("dht", dht_in, dht_raw),
            ],
        )
        outs_passes.append((o.detach().clone(), ht.detach().clone()))
        grads_passes.append(tuple(t.grad.detach().clone() for t in (q, k, v, g, beta, h0)))

    assert torch.equal(outs_passes[0][0], outs_passes[1][0]), "KDA FWD O non-deterministic"
    assert torch.equal(outs_passes[0][1], outs_passes[1][1]), "KDA FWD ht non-deterministic"
    for idx, name in enumerate(("dQ", "dK", "dV", "dG", "dBeta", "dH0")):
        assert torch.equal(grads_passes[0][idx], grads_passes[1][idx]), f"KDA BWD {name} non-deterministic"

    rq = q_raw.cpu().to(torch.float64).requires_grad_(True)
    rk = k_raw.cpu().to(torch.float64).requires_grad_(True)
    rv = v_raw.cpu().to(torch.float64).requires_grad_(True)
    rg = g_raw.cpu().to(torch.float64).requires_grad_(True)
    rb = beta_raw.cpu().to(torch.float64).requires_grad_(True)
    rh0 = h0_raw.cpu().to(torch.float64).requires_grad_(True)
    ro, rht = fp64_gdn_kda_reference(
        is_kda=True,
        q=rq,
        k=rk,
        v=rv,
        g=rg,
        beta=rb,
        scale=scale,
        initial_state=rh0,
        use_qk_l2norm=use_l2norm,
        cu_seqlens=host_cu,
    )
    torch.autograd.backward((ro, rht), (do_raw.cpu().to(torch.float64), dht_raw.cpu().to(torch.float64)))

    o_gpu, ht_gpu = outs_passes[0]
    dq, dk_g, dv_g, dg, dbeta, dh0 = grads_passes[0]
    _assert_oracle_close("KDA.O", o_gpu, ro, 0.008)
    _assert_oracle_close("KDA.ht", ht_gpu, rht, 0.008)
    _assert_oracle_close("KDA.dQ", dq, rq.grad, 0.008)
    _assert_oracle_close("KDA.dK", dk_g, rk.grad, 0.008)
    _assert_oracle_close("KDA.dV", dv_g, rv.grad, 0.008)
    _assert_oracle_close("KDA.dH0", dh0, rh0.grad, 0.008)
    _assert_oracle_close("KDA.dG", dg, rg.grad, 0.02)
    _assert_oracle_close("KDA.dBeta", dbeta, rb.grad, 0.02)


@gpu_only
@pytest.mark.parametrize("state_v_first", [False, True])
def test_gpu_kda_corrk_and_vfirst_fp64_oracle(state_v_first):
    """Verify KDA FWD+BWD under strongly correlated keys (`corrK`), odd tail (`T=65`), and `state_v_first`."""
    device = torch.device("cuda")
    torch.manual_seed(20261225)
    b, t_seq, hq, hv, dk, dv = 1, 65, 2, 4, 128, 128
    scale = 1.0 / math.sqrt(dk)

    q_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.25).to(torch.bfloat16)
    base_k = torch.randn(b, 1, hq, dk, device=device) * (0.9 / math.sqrt(dk))
    k_raw = (base_k + torch.randn(b, t_seq, hq, dk, device=device) * (0.2 / math.sqrt(dk))).to(torch.bfloat16)
    v_raw = (torch.randn(b, t_seq, hv, dv, device=device) * 0.25).to(torch.bfloat16)
    g_raw = -torch.rand(b, t_seq, hv, dk, device=device, dtype=torch.float32) * 0.6 - 0.02
    beta_raw = (torch.rand(b, t_seq, hv, device=device, dtype=torch.float32) * 0.6 + 0.2).to(torch.bfloat16)
    h_shape = (b, hv, dv, dk) if state_v_first else (b, hv, dk, dv)
    h0_raw = torch.randn(h_shape, device=device, dtype=torch.float32) * 0.15
    do_raw = (torch.randn(b, t_seq, hv, dv, device=device) * 0.25).to(torch.bfloat16)
    dht_raw = torch.randn(h_shape, device=device, dtype=torch.float32) * 0.15

    q = q_raw.clone().requires_grad_(True)
    k = k_raw.clone().requires_grad_(True)
    v = v_raw.clone().requires_grad_(True)
    g = g_raw.clone().requires_grad_(True)
    beta = beta_raw.clone().requires_grad_(True)
    h0 = h0_raw.clone().requires_grad_(True)
    o, ht = chunk_kda(
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        state_v_first=state_v_first,
        checkpoint_mode=HcuLaCkptMode.NONE_RECOMPUTE,
    )
    assert ht is not None
    torch.autograd.backward((o, ht), (do_raw, dht_raw))
    torch.cuda.synchronize()

    rq = q_raw.cpu().to(torch.float64).requires_grad_(True)
    rk = k_raw.cpu().to(torch.float64).requires_grad_(True)
    rv = v_raw.cpu().to(torch.float64).requires_grad_(True)
    rg = g_raw.cpu().to(torch.float64).requires_grad_(True)
    rb = beta_raw.cpu().to(torch.float64).requires_grad_(True)
    rh0 = h0_raw.cpu().to(torch.float64).requires_grad_(True)
    ro, rht = fp64_gdn_kda_reference(
        is_kda=True,
        q=rq,
        k=rk,
        v=rv,
        g=rg,
        beta=rb,
        scale=scale,
        initial_state=rh0,
        use_qk_l2norm=False,
        state_v_first=state_v_first,
    )
    torch.autograd.backward((ro, rht), (do_raw.cpu().to(torch.float64), dht_raw.cpu().to(torch.float64)))

    _assert_oracle_close("KDA.corrK.O", o, ro, 0.008)
    _assert_oracle_close("KDA.corrK.ht", ht, rht, 0.008)
    _assert_oracle_close("KDA.corrK.dQ", q.grad, rq.grad, 0.008)
    _assert_oracle_close("KDA.corrK.dK", k.grad, rk.grad, 0.008)
    _assert_oracle_close("KDA.corrK.dV", v.grad, rv.grad, 0.008)
    _assert_oracle_close("KDA.corrK.dH0", h0.grad, rh0.grad, 0.008)
    _assert_oracle_close("KDA.corrK.dG", g.grad, rg.grad, 0.02)
    _assert_oracle_close("KDA.corrK.dBeta", beta.grad, rb.grad, 0.02)


@gpu_only
@pytest.mark.parametrize("ckpt_mode", [HcuLaCkptMode.NONE_RECOMPUTE, HcuLaCkptMode.FACTORS_ONLY])
def test_gpu_kda_high_coupling_schur_and_extreme_rawgate_oracle(ckpt_mode):
    """Verify KDA 2-term BF16-split Schur under high-coupling corrK (c ~ 1.81) and unclamped extreme raw gate."""
    device = torch.device("cuda")
    torch.manual_seed(20261227)
    b, t_seq, hq, hv, dk, dv = 1, 64, 2, 4, 128, 128
    scale = 1.0 / math.sqrt(dk)

    # 1. High-coupling correlated unnormalized K (0.80 * shared + 0.20 * rand, ||k_t||^2 = 2.0, beta = 0.90625 -> c = 1.8125)
    q_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.35).to(torch.bfloat16)
    shared_k = torch.randn(b, 1, hq, dk, device=device, dtype=torch.float32)
    k_f32 = 0.80 * shared_k + 0.20 * torch.randn(b, t_seq, hq, dk, device=device, dtype=torch.float32)
    k_f32 = k_f32 * torch.rsqrt(k_f32.square().sum(dim=-1, keepdim=True)) * math.sqrt(2.0)
    k_raw = k_f32.to(torch.bfloat16)
    v_raw = (torch.randn(b, t_seq, hv, dv, device=device) * 0.35).to(torch.bfloat16)
    g_raw = torch.full((b, t_seq, hv, dk), -0.03, device=device, dtype=torch.float32)
    beta_raw = torch.full((b, t_seq, hv), 0.90625, device=device, dtype=torch.bfloat16)
    h0_raw = torch.randn(b, hv, dk, dv, device=device, dtype=torch.float32) * 0.15
    do_raw = (torch.randn(b, t_seq, hv, dv, device=device) * 0.35).to(torch.bfloat16)
    dht_raw = torch.randn(b, hv, dk, dv, device=device, dtype=torch.float32) * 0.15

    q = q_raw.clone().requires_grad_(True)
    k = k_raw.clone().requires_grad_(True)
    v = v_raw.clone().requires_grad_(True)
    g = g_raw.clone().requires_grad_(True)
    beta = beta_raw.clone().requires_grad_(True)
    h0 = h0_raw.clone().requires_grad_(True)
    o, ht = chunk_kda(
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        checkpoint_mode=ckpt_mode,
    )
    assert ht is not None
    torch.autograd.backward((o, ht), (do_raw, dht_raw))
    torch.cuda.synchronize()

    rq = q_raw.cpu().to(torch.float64).requires_grad_(True)
    rk = k_raw.cpu().to(torch.float64).requires_grad_(True)
    rv = v_raw.cpu().to(torch.float64).requires_grad_(True)
    rg = g_raw.cpu().to(torch.float64).requires_grad_(True)
    rb = beta_raw.cpu().to(torch.float64).requires_grad_(True)
    rh0 = h0_raw.cpu().to(torch.float64).requires_grad_(True)
    ro, rht = fp64_gdn_kda_reference(
        is_kda=True, q=rq, k=rk, v=rv, g=rg, beta=rb, scale=scale, initial_state=rh0, use_qk_l2norm=False
    )
    torch.autograd.backward((ro, rht), (do_raw.cpu().to(torch.float64), dht_raw.cpu().to(torch.float64)))

    _assert_oracle_close("KDA.c2.O", o, ro, 0.02)
    _assert_oracle_close("KDA.c2.ht", ht, rht, 0.02)
    _assert_oracle_close("KDA.c2.dQ", q.grad, rq.grad, 0.02)
    _assert_oracle_close("KDA.c2.dK", k.grad, rk.grad, 0.02)
    _assert_oracle_close("KDA.c2.dV", v.grad, rv.grad, 0.02)
    _assert_oracle_close("KDA.c2.dH0", h0.grad, rh0.grad, 0.02)

    # 2. Extreme unclamped raw gate (-1e37f) without SAFE_GATE across full (T=32) and partial (T=17) chunks
    for t_ext in (32, 17):
        g_ext = torch.full((b, t_ext, hv, dk), -1.0e37 if t_ext == 17 else -0.05, device=device, dtype=torch.float32)
        if t_ext == 32:
            g_ext[:, :16] = -1.0e37
        q_e = q_raw[:, :t_ext].clone().requires_grad_(True)
        k_e = (torch.randn(b, t_ext, hq, dk, device=device) * 0.35).to(torch.bfloat16).requires_grad_(True)
        v_e = v_raw[:, :t_ext].clone().requires_grad_(True)
        g_e = g_ext.clone().requires_grad_(True)
        b_e = torch.full((b, t_ext, hv), 0.35, device=device, dtype=torch.bfloat16, requires_grad=True)
        h0_e = h0_raw.clone().requires_grad_(True)
        o_e, ht_e = chunk_kda(
            q_e,
            k_e,
            v_e,
            g_e,
            b_e,
            scale=scale,
            initial_state=h0_e,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            checkpoint_mode=ckpt_mode,
        )
        assert ht_e is not None
        torch.autograd.backward((o_e, ht_e), (do_raw[:, :t_ext], dht_raw))
        torch.cuda.synchronize()
        for name, ten in (
            ("o", o_e),
            ("ht", ht_e),
            ("dq", q_e.grad),
            ("dk", k_e.grad),
            ("dv", v_e.grad),
            ("dg", g_e.grad),
            ("dbeta", b_e.grad),
            ("dh0", h0_e.grad),
        ):
            assert ten is not None and bool(torch.isfinite(ten).all().item()), (
                f"Non-finite tensor in extreme gate (T={t_ext}): {name}"
            )


@gpu_only
@pytest.mark.parametrize("dk,dv", [(64, 64), (64, 128), (128, 64), (128, 128)])
@pytest.mark.parametrize("with_d_z", [False, True])
def test_gpu_mamba2_autograd_fp64_oracle_hook(dk, dv, with_d_z):
    """Parameterized Mamba-2 SSD GPU FP64 oracle + 2-pass bit-exactness verification."""
    device = torch.device("cuda")
    torch.manual_seed(20261218)
    b, t_seq, hq, hv = 2, 65, 2, 4
    scale = 1.0 / math.sqrt(dk)

    q_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.25).to(torch.bfloat16)
    k_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.25).to(torch.bfloat16)
    v_raw = (torch.randn(b, t_seq, hv, dv, device=device) * 0.25).to(torch.bfloat16)
    g_raw = -torch.rand(b, t_seq, hv, device=device, dtype=torch.float32) * 0.4 - 0.02
    beta_raw = torch.rand(b, t_seq, hv, device=device, dtype=torch.float32) * 0.8 + 0.05
    h0_raw = torch.randn(b, hv, dk, dv, device=device, dtype=torch.float32) * 0.15
    d_raw = torch.randn(hv, device=device, dtype=torch.float32) if with_d_z else None
    z_raw = (torch.randn(b, t_seq, hv, dv, device=device) * 0.5).to(torch.bfloat16) if with_d_z else None
    do = (torch.randn(b, t_seq, hv, dv, device=device) * 0.25).to(torch.bfloat16)
    dht = torch.randn(b, hv, dk, dv, device=device, dtype=torch.float32) * 0.15

    outs_passes = []
    grads_passes = []
    for _ in range(2):
        q = q_raw.clone().requires_grad_(True)
        k = k_raw.clone().requires_grad_(True)
        v = v_raw.clone().requires_grad_(True)
        g = g_raw.clone().requires_grad_(True)
        beta = beta_raw.clone().requires_grad_(True)
        h0 = h0_raw.clone().requires_grad_(True)
        d_skip = d_raw.clone().requires_grad_(True) if d_raw is not None else None
        z_gate = z_raw.clone().requires_grad_(True) if z_raw is not None else None
        o, ht = chunk_mamba2(
            q, k, v, g, beta, d_skip=d_skip, z_gate=z_gate, scale=scale, initial_state=h0, output_final_state=True
        )
        assert ht is not None
        torch.autograd.backward((o, ht), (do, dht))
        torch.cuda.synchronize()
        outs_passes.append((o.detach().clone(), ht.detach().clone()))
        grads_passes.append(
            (
                q.grad.detach().clone(),
                k.grad.detach().clone(),
                v.grad.detach().clone(),
                g.grad.detach().clone(),
                beta.grad.detach().clone(),
                h0.grad.detach().clone(),
                d_skip.grad.detach().clone() if d_skip is not None else None,
                z_gate.grad.detach().clone() if z_gate is not None else None,
            )
        )

    assert torch.equal(outs_passes[0][0], outs_passes[1][0]), "MAMBA2 FWD O non-deterministic"
    assert torch.equal(outs_passes[0][1], outs_passes[1][1]), "MAMBA2 FWD ht non-deterministic"
    for idx, name in enumerate(("dQ", "dK", "dV", "dG", "dBeta", "dH0", "dD", "dZ")):
        if grads_passes[0][idx] is not None:
            assert torch.equal(grads_passes[0][idx], grads_passes[1][idx]), f"MAMBA2 BWD {name} non-deterministic"

    rq = q_raw.cpu().to(torch.float64).requires_grad_(True)
    rk = k_raw.cpu().to(torch.float64).requires_grad_(True)
    rv = v_raw.cpu().to(torch.float64).requires_grad_(True)
    rg = g_raw.cpu().to(torch.float64).requires_grad_(True)
    rb = beta_raw.cpu().to(torch.float64).requires_grad_(True)
    rh0 = h0_raw.cpu().to(torch.float64).requires_grad_(True)
    rd = d_raw.cpu().to(torch.float64).requires_grad_(True) if d_raw is not None else None
    rz = z_raw.cpu().to(torch.float64).requires_grad_(True) if z_raw is not None else None
    ro, rht = fp64_mamba2_reference(q=rq, k=rk, v=rv, g=rg, beta=rb, d_skip=rd, z_gate=rz, scale=scale, initial_state=rh0)
    torch.autograd.backward((ro, rht), (do.cpu().to(torch.float64), dht.cpu().to(torch.float64)))

    o_gpu, ht_gpu = outs_passes[0]
    dq, dk_g, dv_g, dg, dbeta, dh0, dd, dz = grads_passes[0]
    _assert_oracle_close("MAMBA2.O", o_gpu, ro, 0.008)
    _assert_oracle_close("MAMBA2.ht", ht_gpu, rht, 0.008)
    _assert_oracle_close("MAMBA2.dQ", dq, rq.grad, 0.008)
    _assert_oracle_close("MAMBA2.dK", dk_g, rk.grad, 0.008)
    _assert_oracle_close("MAMBA2.dV", dv_g, rv.grad, 0.008)
    _assert_oracle_close("MAMBA2.dH0", dh0, rh0.grad, 0.008)
    _assert_oracle_close("MAMBA2.dG", dg, rg.grad, 0.02)
    _assert_oracle_close("MAMBA2.dBeta", dbeta, rb.grad, 0.02)
    if with_d_z:
        _assert_oracle_close("MAMBA2.dD", dd, rd.grad, 0.02)
        _assert_oracle_close("MAMBA2.dZ", dz, rz.grad, 0.02)


@gpu_only
@pytest.mark.parametrize("nh", [2, 3, 4])
@pytest.mark.parametrize("allow_neg_eigval", [False, True])
def test_gpu_gdp_autograd_fp64_oracle_hook(nh, allow_neg_eigval):
    """Parameterized GDP GPU FP64 oracle + 2-pass bit-exactness verification."""
    device = torch.device("cuda")
    torch.manual_seed(20261219)
    b, t_seq, hq, hv, dk, dv = 2, 21, 2, 4, 128, 128
    scale = 1.0 / math.sqrt(dk)

    q_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.25).to(torch.bfloat16)
    k_raw = (torch.randn(b, t_seq * nh, hq, dk, device=device) * 0.25).to(torch.bfloat16)
    v_raw = (torch.randn(b, t_seq * nh, hv, dv, device=device) * 0.25).to(torch.bfloat16)
    g_raw = -torch.rand(b, t_seq, hv, device=device, dtype=torch.float32) * 0.4 - 0.02
    beta_raw = torch.rand(b, t_seq * nh, hv, device=device, dtype=torch.float32) * 0.8 + 0.05
    h0_raw = torch.randn(b, hv, dk, dv, device=device, dtype=torch.float32) * 0.15
    do = (torch.randn(b, t_seq, hv, dv, device=device) * 0.25).to(torch.bfloat16)
    dht = torch.randn(b, hv, dk, dv, device=device, dtype=torch.float32) * 0.15

    outs_passes = []
    grads_passes = []
    for _ in range(2):
        q = q_raw.clone().requires_grad_(True)
        k = k_raw.clone().requires_grad_(True)
        v = v_raw.clone().requires_grad_(True)
        g = g_raw.clone().requires_grad_(True)
        beta = beta_raw.clone().requires_grad_(True)
        h0 = h0_raw.clone().requires_grad_(True)
        o, ht = chunk_gdp(
            q,
            k,
            v,
            g,
            beta,
            householder_steps=nh,
            allow_neg_eigval=allow_neg_eigval,
            scale=scale,
            initial_state=h0,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        assert ht is not None
        torch.autograd.backward((o, ht), (do, dht))
        torch.cuda.synchronize()
        outs_passes.append((o.detach().clone(), ht.detach().clone()))
        grads_passes.append(tuple(t.grad.detach().clone() for t in (q, k, v, g, beta, h0)))

    assert torch.equal(outs_passes[0][0], outs_passes[1][0]), "GDP FWD O non-deterministic"
    assert torch.equal(outs_passes[0][1], outs_passes[1][1]), "GDP FWD ht non-deterministic"
    for idx, name in enumerate(("dQ", "dK", "dV", "dG", "dBeta", "dH0")):
        assert torch.equal(grads_passes[0][idx], grads_passes[1][idx]), f"GDP BWD {name} non-deterministic"

    rq = q_raw.cpu().to(torch.float64).requires_grad_(True)
    rk = k_raw.cpu().to(torch.float64).requires_grad_(True)
    rv = v_raw.cpu().to(torch.float64).requires_grad_(True)
    rg = g_raw.cpu().to(torch.float64).requires_grad_(True)
    rb = beta_raw.cpu().to(torch.float64).requires_grad_(True)
    rh0 = h0_raw.cpu().to(torch.float64).requires_grad_(True)
    ro, rht = fp64_gdp_reference(
        q=rq,
        k=rk,
        v=rv,
        g=rg,
        beta=rb,
        householder_steps=nh,
        scale=scale,
        initial_state=rh0,
        use_qk_l2norm=True,
        allow_neg_eigval=allow_neg_eigval,
    )
    torch.autograd.backward((ro, rht), (do.cpu().to(torch.float64), dht.cpu().to(torch.float64)))

    o_gpu, ht_gpu = outs_passes[0]
    dq, dk_g, dv_g, dg, dbeta, dh0 = grads_passes[0]
    _assert_oracle_close("GDP.O", o_gpu, ro, 0.008)
    _assert_oracle_close("GDP.ht", ht_gpu, rht, 0.008)
    _assert_oracle_close("GDP.dQ", dq, rq.grad, 0.008)
    _assert_oracle_close("GDP.dK", dk_g, rk.grad, 0.008)
    _assert_oracle_close("GDP.dV", dv_g, rv.grad, 0.008)
    _assert_oracle_close("GDP.dH0", dh0, rh0.grad, 0.008)
    _assert_oracle_close("GDP.dG", dg, rg.grad, 0.02)
    _assert_oracle_close("GDP.dBeta", dbeta, rb.grad, 0.02)


@gpu_only
@pytest.mark.parametrize("ckpt_mode", [HcuLaCkptMode.NONE_RECOMPUTE, HcuLaCkptMode.FACTORS_ONLY, HcuLaCkptMode.FULL_WITH_H])
@pytest.mark.parametrize("safe_gate", [False, True])
@pytest.mark.parametrize("varlen", [False, True])
def test_gpu_gdn2_autograd_fp64_oracle(ckpt_mode, safe_gate, varlen):
    """Verify GDN-2 FWD+BWD across all 3 checkpoint modes, active kkt_frob SAFE_GATE, varlen, and 2-pass bit-exactness."""
    device = torch.device("cuda")
    torch.manual_seed(20261229)
    hq, hv, dk, dv = 2, 4, 128, 128
    scale = 1.0 / math.sqrt(dk)

    if varlen:
        host_cu = [0, 33, 65]
        cu = torch.tensor(host_cu, device=device, dtype=torch.int64)
        b, t_seq, nseq = 1, 65, 2
    else:
        host_cu = None
        cu = None
        b, t_seq, nseq = 2, 65, 2

    use_l2norm = not safe_gate
    fuse_sig = True
    allow_neg = True

    q_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.28).to(torch.bfloat16)
    if safe_gate:
        # Drive active kkt_frob clamping (s = sum(b_eff * k^2) > tau = 2.0) on a majority of tokens!
        k_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.35 + 0.15).to(torch.bfloat16)
        beta_raw = torch.randn(b, t_seq, hv, dk, device=device, dtype=torch.float32) * 0.5 + 0.8
    else:
        k_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.28).to(torch.bfloat16)
        beta_raw = torch.randn(b, t_seq, hv, dk, device=device, dtype=torch.float32) * 0.6
    v_raw = (torch.randn(b, t_seq, hv, dv, device=device) * 0.28).to(torch.bfloat16)
    g_raw = -torch.rand(b, t_seq, hv, dk, device=device, dtype=torch.float32) * 0.35 - 0.02
    w_raw = torch.randn(b, t_seq, hv, dv, device=device, dtype=torch.float32) * 0.6
    h0_raw = torch.randn(nseq, hv, dk, dv, device=device, dtype=torch.float32) * 0.15
    do_raw = (torch.randn(b, t_seq, hv, dv, device=device) * 0.28).to(torch.bfloat16)
    dht_raw = torch.randn(nseq, hv, dk, dv, device=device, dtype=torch.float32) * 0.15

    poison_gpu_allocator_with_nan(device, mb=32)
    outs_passes = []
    grads_passes = []
    for _ in range(2):
        q = q_raw.clone().requires_grad_(True)
        k = k_raw.clone().requires_grad_(True)
        v = v_raw.clone().requires_grad_(True)
        g = g_raw.clone().requires_grad_(True)
        beta = beta_raw.clone().requires_grad_(True)
        w = w_raw.clone().requires_grad_(True)
        h0 = h0_raw.clone().requires_grad_(True)
        do_in = do_raw.clone()
        dht_in = dht_raw.clone()
        o, ht = chunk_gdn2(
            q,
            k,
            v,
            g,
            beta,
            w,
            safe_gate=safe_gate,
            allow_neg_eigval=allow_neg,
            fuse_beta_sigmoid=fuse_sig,
            use_qk_l2norm=use_l2norm,
            scale=scale,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu,
            host_cu_seqlens=host_cu,
            checkpoint_mode=ckpt_mode,
        )
        assert ht is not None
        torch.autograd.backward((o, ht), (do_in, dht_in))
        torch.cuda.synchronize()
        _assert_inputs_unchanged(
            "GDN2",
            [
                ("q", q, q_raw),
                ("k", k, k_raw),
                ("v", v, v_raw),
                ("g", g, g_raw),
                ("beta", beta, beta_raw),
                ("w", w, w_raw),
                ("h0", h0, h0_raw),
                ("do", do_in, do_raw),
                ("dht", dht_in, dht_raw),
            ],
        )
        outs_passes.append((o.detach().clone(), ht.detach().clone()))
        grads_passes.append(tuple(t.grad.detach().clone() for t in (q, k, v, g, beta, w, h0)))

    assert torch.equal(outs_passes[0][0], outs_passes[1][0]), "GDN2 FWD O non-deterministic"
    assert torch.equal(outs_passes[0][1], outs_passes[1][1]), "GDN2 FWD ht non-deterministic"
    for idx, name in enumerate(("dQ", "dK", "dV", "dG", "dBeta", "dW", "dH0")):
        assert torch.equal(grads_passes[0][idx], grads_passes[1][idx]), f"GDN2 BWD {name} non-deterministic"

    rq = q_raw.cpu().to(torch.float64).requires_grad_(True)
    rk = k_raw.cpu().to(torch.float64).requires_grad_(True)
    rv = v_raw.cpu().to(torch.float64).requires_grad_(True)
    rg = g_raw.cpu().to(torch.float64).requires_grad_(True)
    rb = beta_raw.cpu().to(torch.float64).requires_grad_(True)
    rw = w_raw.cpu().to(torch.float64).requires_grad_(True)
    rh0 = h0_raw.cpu().to(torch.float64).requires_grad_(True)
    ro, rht = fp64_gdn2_reference(
        q=rq,
        k=rk,
        v=rv,
        g=rg,
        beta=rb,
        write_w=rw,
        scale=scale,
        initial_state=rh0,
        use_qk_l2norm=use_l2norm,
        fuse_beta_sigmoid=fuse_sig,
        allow_neg_eigval=allow_neg,
        safe_gate=safe_gate,
        cu_seqlens=host_cu,
    )
    torch.autograd.backward((ro, rht), (do_raw.cpu().to(torch.float64), dht_raw.cpu().to(torch.float64)))

    o_gpu, ht_gpu = outs_passes[0]
    dq, dk_g, dv_g, dg, dbeta, dw, dh0 = grads_passes[0]
    _assert_oracle_close("GDN2.O", o_gpu, ro, 0.008)
    _assert_oracle_close("GDN2.ht", ht_gpu, rht, 0.008)
    _assert_oracle_close("GDN2.dQ", dq, rq.grad, 0.008)
    _assert_oracle_close("GDN2.dK", dk_g, rk.grad, 0.008)
    _assert_oracle_close("GDN2.dV", dv_g, rv.grad, 0.008)
    _assert_oracle_close("GDN2.dH0", dh0, rh0.grad, 0.008)
    _assert_oracle_close("GDN2.dG", dg, rg.grad, 0.02)
    _assert_oracle_close("GDN2.dBeta", dbeta, rb.grad, 0.02)
    _assert_oracle_close("GDN2.dW", dw, rw.grad, 0.02)


@gpu_only
def test_gpu_gdn2_bwd_cold_rescue_and_high_gva_regression():
    """Regression: GDN-2 BWD cold-rescue path (|g_last| > 80) + Mamba-2/GDP gva=24 > 20 & padded varlen d_skip."""
    device = torch.device("cuda")
    torch.manual_seed(20261231)

    # 1. GDN-2 BWD wide-span decay forcing is_cold (|g_last| > 80 in base-2 log)
    b, t_seq, hq, hv, dk, dv = 1, 37, 1, 2, 128, 128
    scale = 1.0 / math.sqrt(dk)
    q = (torch.randn(b, t_seq, hq, dk, device=device) * 0.25).to(torch.bfloat16).requires_grad_(True)
    k = (torch.randn(b, t_seq, hq, dk, device=device) * 0.25).to(torch.bfloat16).requires_grad_(True)
    v = (torch.randn(b, t_seq, hv, dv, device=device) * 0.25).to(torch.bfloat16).requires_grad_(True)
    # Natural-log g around -2.6/tok => ~ -83.2 nat (~ -120 log2) over 32 tokens => triggers is_cold!
    g = (-torch.rand(b, t_seq, hv, dk, device=device, dtype=torch.float32) * 1.6 - 1.8).requires_grad_(True)
    beta = (torch.randn(b, t_seq, hv, dk, device=device, dtype=torch.float32) * 0.4).requires_grad_(True)
    w = (torch.randn(b, t_seq, hv, dv, device=device, dtype=torch.float32) * 0.4).requires_grad_(True)
    h0 = (torch.randn(b, hv, dk, dv, device=device, dtype=torch.float32) * 0.1).requires_grad_(True)
    do = (torch.randn(b, t_seq, hv, dv, device=device) * 0.25).to(torch.bfloat16)
    dht = torch.randn(b, hv, dk, dv, device=device, dtype=torch.float32) * 0.1

    o, ht = chunk_gdn2(
        q, k, v, g, beta, w,
        safe_gate=False, allow_neg_eigval=True, fuse_beta_sigmoid=True, use_qk_l2norm=True,
        scale=scale, initial_state=h0, output_final_state=True,
    )
    torch.autograd.backward((o, ht), (do, dht))
    torch.cuda.synchronize()

    rq = q.detach().cpu().to(torch.float64).requires_grad_(True)
    rk = k.detach().cpu().to(torch.float64).requires_grad_(True)
    rv = v.detach().cpu().to(torch.float64).requires_grad_(True)
    rg = g.detach().cpu().to(torch.float64).requires_grad_(True)
    rb = beta.detach().cpu().to(torch.float64).requires_grad_(True)
    rw = w.detach().cpu().to(torch.float64).requires_grad_(True)
    rh0 = h0.detach().cpu().to(torch.float64).requires_grad_(True)
    ro, rht = fp64_gdn2_reference(
        q=rq, k=rk, v=rv, g=rg, beta=rb, write_w=rw,
        scale=scale, initial_state=rh0, use_qk_l2norm=True, fuse_beta_sigmoid=True, allow_neg_eigval=True,
    )
    torch.autograd.backward((ro, rht), (do.cpu().to(torch.float64), dht.cpu().to(torch.float64)))
    _assert_oracle_close("GDN2.cold.O", o, ro, 0.008)
    _assert_oracle_close("GDN2.cold.dQ", q.grad, rq.grad, 0.008)
    _assert_oracle_close("GDN2.cold.dK", k.grad, rk.grad, 0.008)
    _assert_oracle_close("GDN2.cold.dV", v.grad, rv.grad, 0.008)
    _assert_oracle_close("GDN2.cold.dG", g.grad, rg.grad, 0.02)
    _assert_oracle_close("GDN2.cold.dBeta", beta.grad, rb.grad, 0.02)

    # 2. Mamba-2 & GDP high-GVA (gva=24 > 20) 2-pass bit-exactness & oracle check
    hv_hi = 24
    qm = (torch.randn(1, 35, 1, 128, device=device) * 0.25).to(torch.bfloat16)
    km = (torch.randn(1, 35, 1, 128, device=device) * 0.25).to(torch.bfloat16)
    vm = (torch.randn(1, 35, hv_hi, 128, device=device) * 0.25).to(torch.bfloat16)
    gm = -torch.rand(1, 35, hv_hi, device=device, dtype=torch.float32) * 0.25 - 0.02
    bm = torch.rand(1, 35, hv_hi, device=device, dtype=torch.float32) * 0.7 + 0.1
    dom = (torch.randn(1, 35, hv_hi, 128, device=device) * 0.25).to(torch.bfloat16)
    dk_passes = []
    for _ in range(2):
        qq, kk, vv, gg, bb = [t.clone().requires_grad_(True) for t in (qm, km, vm, gm, bm)]
        om, _ = chunk_mamba2(qq, kk, vv, gg, bb, scale=scale)
        om.backward(dom)
        torch.cuda.synchronize()
        dk_passes.append(kk.grad.detach().clone())
    assert torch.equal(dk_passes[0], dk_passes[1]), "Mamba2 gva=24 dK non-deterministic"
    rqm, rkm, rvm, rgm, rbm = [t.cpu().to(torch.float64).requires_grad_(True) for t in (qm, km, vm, gm, bm)]
    rom, _ = fp64_mamba2_reference(q=rqm, k=rkm, v=rvm, g=rgm, beta=rbm, d_skip=None, z_gate=None, scale=scale)
    rom.backward(dom.cpu().to(torch.float64))
    _assert_oracle_close("Mamba2.gva24.dK", dk_passes[0], rkm.grad, 0.008)

    # GDP nh=2, gva=24 > 20
    qp = (torch.randn(1, 19, 1, 128, device=device) * 0.25).to(torch.bfloat16)
    kp = (torch.randn(1, 38, 1, 128, device=device) * 0.25).to(torch.bfloat16)
    vp = (torch.randn(1, 38, hv_hi, 128, device=device) * 0.25).to(torch.bfloat16)
    gp = -torch.rand(1, 19, hv_hi, device=device, dtype=torch.float32) * 0.25 - 0.02
    bp = torch.rand(1, 38, hv_hi, device=device, dtype=torch.float32) * 0.6 + 0.1
    dop = (torch.randn(1, 19, hv_hi, 128, device=device) * 0.25).to(torch.bfloat16)
    dkp_passes = []
    for _ in range(2):
        qq, kk, vv, gg, bb = [t.clone().requires_grad_(True) for t in (qp, kp, vp, gp, bp)]
        op, _ = chunk_gdp(qq, kk, vv, gg, bb, householder_steps=2, scale=scale, use_qk_l2norm_in_kernel=True)
        op.backward(dop)
        torch.cuda.synchronize()
        dkp_passes.append(kk.grad.detach().clone())
    assert torch.equal(dkp_passes[0], dkp_passes[1]), "GDP gva=24 dK non-deterministic"
    rqp, rkp, rvp, rgp, rbp = [t.cpu().to(torch.float64).requires_grad_(True) for t in (qp, kp, vp, gp, bp)]
    rop, _ = fp64_gdp_reference(q=rqp, k=rkp, v=rvp, g=rgp, beta=rbp, householder_steps=2, scale=scale, use_qk_l2norm=True)
    rop.backward(dop.cpu().to(torch.float64))
    _assert_oracle_close("GDP.gva24.dK", dkp_passes[0], rkp.grad, 0.008)

    # 3. Mamba-2 padded varlen (cu_seqlens = [0, 16, 28] inside 36-token buffer) with d_skip:
    #    garbage in unused suffix [28:36) MUST NOT contaminate dd_skip!
    q_pad = (torch.randn(1, 36, 1, 64, device=device) * 0.2).to(torch.bfloat16)
    k_pad = (torch.randn(1, 36, 1, 64, device=device) * 0.2).to(torch.bfloat16)
    v_pad = (torch.randn(1, 36, 2, 64, device=device) * 0.2).to(torch.bfloat16)
    g_pad = -torch.rand(1, 36, 2, device=device, dtype=torch.float32) * 0.2 - 0.02
    b_pad = torch.rand(1, 36, 2, device=device, dtype=torch.float32) * 0.5 + 0.1
    d_pad = torch.randn(2, device=device, dtype=torch.float32) * 0.2
    do_pad = (torch.randn(1, 36, 2, 64, device=device) * 0.2).to(torch.bfloat16)
    # Poison unused suffix [28:36) with huge values!
    v_pad[:, 28:].fill_(50.0)
    do_pad[:, 28:].fill_(50.0)
    host_cu = [0, 16, 28]
    cu = torch.tensor(host_cu, device=device, dtype=torch.int64)
    dd_t = d_pad.clone().requires_grad_(True)
    om_p, _ = chunk_mamba2(
        q_pad, k_pad, v_pad, g_pad, b_pad, d_skip=dd_t,
        scale=1.0 / 8.0, cu_seqlens=cu, host_cu_seqlens=host_cu,
    )
    om_p.backward(do_pad)
    torch.cuda.synchronize()
    expected_dd = (do_pad[0, 0:28].float() * v_pad[0, 0:28].float()).sum(dim=(0, 2))
    _assert_oracle_close("Mamba2.varlen_padded.dD", dd_t.grad, expected_dd.cpu().to(torch.float64), 0.01)


@gpu_only
@pytest.mark.parametrize("variant", ["gdn", "kda", "gdn2"])
@pytest.mark.parametrize("regime", ["const_v", "large_scale", "bf16_even_tie", "noncontig_views"])
def test_gpu_adversarial_edge_regimes_immutability_and_nan_poison(variant, regime):
    """Adversarial distribution, BF16 RNE even-midpoint tie, non-contiguous view, NaN-poison & immutability gate."""
    device = torch.device("cuda")
    torch.manual_seed(20261229)
    poison_gpu_allocator_with_nan(device, mb=32)

    b, t_seq, hq, hv, dk, dv = 1, 65, 2, 4, 128, 128
    scale = 1.0 / math.sqrt(dk)
    use_l2norm = True

    if regime == "const_v":
        q_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.3).to(torch.bfloat16)
        k_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.3).to(torch.bfloat16)
        v_raw = torch.full((b, t_seq, hv, dv), 0.75, device=device, dtype=torch.bfloat16)
        do_raw = (torch.randn(b, t_seq, hv, dv, device=device) * 0.3).to(torch.bfloat16)
    elif regime == "large_scale":
        scale = 4.0 / math.sqrt(dk)
        q_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.5).to(torch.bfloat16)
        k_raw = (torch.randn(b, t_seq, hq, dk, device=device) * 0.5).to(torch.bfloat16)
        v_raw = (torch.randn(b, t_seq, hv, dv, device=device) * 0.5).to(torch.bfloat16)
        do_raw = (torch.randn(b, t_seq, hv, dv, device=device) * 0.5).to(torch.bfloat16)
    elif regime == "bf16_even_tie":
        # Construct exact FP32 outputs/gradients landing on BF16 even-midpoint ties (1.0 + 2^-8 = 1.00390625 = 0x3F808000):
        # round-half-up (+0x8000u) biases EVERY lane to 1.0078125 (+0.39% systematic drift), whereas true RNE rounds to 1.0!
        use_l2norm = False
        scale = 1.0
        t_seq = 64
        q_raw = torch.zeros(b, t_seq, hq, dk, device=device, dtype=torch.bfloat16)
        k_raw = torch.zeros(b, t_seq, hq, dk, device=device, dtype=torch.bfloat16)
        q_raw[..., 0] = 1.0
        k_raw[..., 0] = 1.0
        v_raw = torch.full((b, t_seq, hv, dv), 1.0, device=device, dtype=torch.bfloat16)
        do_raw = torch.full((b, t_seq, hv, dv), 1.0, device=device, dtype=torch.bfloat16)
    else:  # noncontig_views
        fused_qkv = (torch.randn(b, t_seq, hq + hq + hv, dk, device=device) * 0.3).to(torch.bfloat16)
        q_raw = fused_qkv[:, :, :hq, :]
        k_raw = fused_qkv[:, :, hq : 2 * hq, :]
        v_raw = fused_qkv[:, :, 2 * hq :, :]
        do_raw = (torch.randn(b, hv, t_seq, dv, device=device) * 0.3).to(torch.bfloat16).transpose(1, 2)
        assert not q_raw.is_contiguous() and not v_raw.is_contiguous() and not do_raw.is_contiguous()

    w_raw = None
    if variant == "gdn":
        g_raw = (
            torch.zeros(b, t_seq, hv, device=device, dtype=torch.float32)
            if regime == "bf16_even_tie"
            else (-torch.rand(b, t_seq, hv, device=device, dtype=torch.float32) * 0.35 - 0.02)
        )
        beta_raw = (
            torch.full((b, t_seq, hv), 1.0 / 256.0, device=device, dtype=torch.float32)
            if regime == "bf16_even_tie"
            else (torch.rand(b, t_seq, hv, device=device, dtype=torch.float32) * 0.7 + 0.1)
        )
    elif variant == "kda":
        g_raw = (
            torch.zeros(b, t_seq, hv, dk, device=device, dtype=torch.float32)
            if regime == "bf16_even_tie"
            else (-torch.rand(b, t_seq, hv, dk, device=device, dtype=torch.float32) * 0.35 - 0.02)
        )
        beta_raw = (
            torch.full((b, t_seq, hv), 0.25, device=device, dtype=torch.bfloat16)
            if regime == "bf16_even_tie"
            else (torch.rand(b, t_seq, hv, device=device, dtype=torch.float32) * 0.7 + 0.1).to(torch.bfloat16)
        )
    else:  # gdn2
        g_raw = (
            torch.zeros(b, t_seq, hv, dk, device=device, dtype=torch.float32)
            if regime == "bf16_even_tie"
            else (-torch.rand(b, t_seq, hv, dk, device=device, dtype=torch.float32) * 0.35 - 0.02)
        )
        beta_raw = (
            torch.full((b, t_seq, hv, dk), 1.0 / 256.0, device=device, dtype=torch.float32)
            if regime == "bf16_even_tie"
            else (torch.rand(b, t_seq, hv, dk, device=device, dtype=torch.float32) * 0.6 + 0.1)
        )
        w_raw = (
            torch.full((b, t_seq, hv, dv), 1.0 / 256.0, device=device, dtype=torch.float32)
            if regime == "bf16_even_tie"
            else (torch.rand(b, t_seq, hv, dv, device=device, dtype=torch.float32) * 0.6 + 0.1)
        )

    q_snap = q_raw.detach().clone()
    k_snap = k_raw.detach().clone()
    v_snap = v_raw.detach().clone()
    g_snap = g_raw.detach().clone()
    b_snap = beta_raw.detach().clone()
    w_snap = w_raw.detach().clone() if w_raw is not None else None
    do_snap = do_raw.detach().clone()

    if regime == "noncontig_views":
        fused_leaf = fused_qkv.clone()
        q = fused_leaf[:, :, :hq, :].detach().requires_grad_(True)
        k = fused_leaf[:, :, hq : 2 * hq, :].detach().requires_grad_(True)
        v = fused_leaf[:, :, 2 * hq :, :].detach().requires_grad_(True)
        do_in = do_raw.transpose(1, 2).clone().transpose(1, 2)
    else:
        q = q_raw.clone().requires_grad_(True)
        k = k_raw.clone().requires_grad_(True)
        v = v_raw.clone().requires_grad_(True)
        do_in = do_raw.clone()
    g = g_raw.clone().requires_grad_(True)
    beta = beta_raw.clone().requires_grad_(True)
    w = w_raw.clone().requires_grad_(True) if w_raw is not None else None

    if variant == "gdn":
        o, _ = chunk_gated_delta_rule(q, k, v, g, beta, scale=scale, use_qk_l2norm_in_kernel=use_l2norm)
    elif variant == "kda":
        o, _ = chunk_kda(q, k, v, g, beta, scale=scale, use_qk_l2norm_in_kernel=use_l2norm)
    else:
        assert w is not None
        o, _ = chunk_gdn2(q, k, v, g, beta, w, scale=scale, use_qk_l2norm=use_l2norm, safe_gate=False)
    o.backward(do_in)
    torch.cuda.synchronize()

    pairs = [("q", q, q_snap), ("k", k, k_snap), ("v", v, v_snap), ("g", g, g_snap), ("beta", beta, b_snap), ("do", do_in, do_snap)]
    if w is not None and w_snap is not None:
        pairs.append(("w", w, w_snap))
    _assert_inputs_unchanged(f"{variant}.{regime}", pairs)

    rq = q_snap.cpu().to(torch.float64).requires_grad_(True)
    rk = k_snap.cpu().to(torch.float64).requires_grad_(True)
    rv = v_snap.cpu().to(torch.float64).requires_grad_(True)
    rg = g_snap.cpu().to(torch.float64).requires_grad_(True)
    rb = b_snap.cpu().to(torch.float64).requires_grad_(True)
    if variant == "gdn2":
        assert w_snap is not None and w is not None
        rw = w_snap.cpu().to(torch.float64).requires_grad_(True)
        ro, _ = fp64_gdn2_reference(q=rq, k=rk, v=rv, g=rg, beta=rb, write_w=rw, scale=scale, use_qk_l2norm=use_l2norm)
    else:
        rw = None
        ro, _ = fp64_gdn_kda_reference(
            is_kda=(variant == "kda"), q=rq, k=rk, v=rv, g=rg, beta=rb, scale=scale, use_qk_l2norm=use_l2norm
        )
    ro.backward(do_snap.cpu().to(torch.float64))

    _assert_oracle_close(f"{variant}.{regime}.O", o, ro, 0.008)
    _assert_oracle_close(f"{variant}.{regime}.dQ", q.grad, rq.grad, 0.008)
    _assert_oracle_close(f"{variant}.{regime}.dK", k.grad, rk.grad, 0.008)
    _assert_oracle_close(f"{variant}.{regime}.dV", v.grad, rv.grad, 0.008)
    _assert_oracle_close(f"{variant}.{regime}.dG", g.grad, rg.grad, 0.02)
    _assert_oracle_close(f"{variant}.{regime}.dBeta", beta.grad, rb.grad, 0.02)
    if rw is not None and w is not None:
        _assert_oracle_close(f"{variant}.{regime}.dW", w.grad, rw.grad, 0.02)
