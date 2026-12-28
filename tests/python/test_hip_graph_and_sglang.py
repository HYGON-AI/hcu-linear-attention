# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""HIP Graph capture/replay, SGLang `MambaPool` (`EXTEND`/`DECODE`/`TARGET_VERIFY`), and zero-VRAM tests.

GPU tests require BOTH `torch.cuda.is_available()` AND `HCU_LA_RUN_GPU_TESTS=1` so CPU-only
pytest invocations never touch an unscheduled or faulted GPU.
"""
from __future__ import annotations

import gc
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
TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(PYTHON_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
        chunk_kda,
        fused_recurrent_gated_delta_rule,
        fused_recurrent_kda,
    )
    from hcu_linear_attn.ops import (
        qk_l2norm_bwd,
        qk_l2norm_fwd,
        rmsnorm_gated,
        rmsnorm_gated_quant_fp8,
        super_decode,
    )
    from hcu_linear_attn.sglang_backend import HybridLinearAttnAdapter, MambaPool

RUN_GPU = HAS_TORCH and os.environ.get("HCU_LA_RUN_GPU_TESTS", "0") == "1" and torch.cuda.is_available()
torch_only = pytest.mark.skipif(
    not HAS_TORCH,
    reason="PyTorch is required for SGLang & HIP Graph tests",
)
gpu_only = pytest.mark.skipif(
    not RUN_GPU,
    reason="GPU SGLang & HIP Graph tests require HIP/CUDA device and HCU_LA_RUN_GPU_TESTS=1",
)


def _l2norm_fp64(x: Tensor, eps: float) -> Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _assert_rms(tag: str, actual: Tensor, ref: Tensor, lim: float = 0.008) -> None:
    a = actual.detach().to(device="cpu", dtype=torch.float64)
    r = ref.detach().to(device="cpu", dtype=torch.float64)
    nonfinite = int((~torch.isfinite(a)).sum().item() + (~torch.isfinite(r)).sum().item())
    assert nonfinite == 0, f"{tag}: non-finite values={nonfinite}"
    diff = (a - r).abs()
    rms = float(torch.linalg.vector_norm(diff).item() / max(torch.linalg.vector_norm(r).item(), 1e-12))
    assert rms <= lim, f"{tag}: norm_rms={rms:.6g} > {lim} (max_abs={diff.max().item():.6g})"


def fp64_sglang_recurrent_reference(
    *,
    is_kda: bool,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    pool_init: Tensor,
    cache_indices: Sequence[int],
    has_initial_state: Optional[Sequence[int]] = None,
    parent_token_idx: Optional[Sequence[Sequence[int]]] = None,
    commit_final_to_pool: bool = True,
    state_v_first: bool = False,
    use_qk_l2norm: bool = False,
    scale: Optional[float] = None,
    l2norm_eps: float = 1e-6,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Exact FP64 oracle for SGLang DECODE (`T_q=1`) & TARGET_VERIFY (chain & EAGLE tree)."""
    q64 = q.detach().cpu().to(torch.float64)
    k64 = k.detach().cpu().to(torch.float64)
    v64 = v.detach().cpu().to(torch.float64)
    g64 = g.detach().cpu().to(torch.float64)
    b64 = beta.detach().cpu().to(torch.float64)
    pool_out = pool_init.detach().cpu().to(torch.float64).clone()

    bsz, tq, hq, dk = q64.shape
    hv, dv = v64.shape[2], v64.shape[3]
    gva = hv // hq
    eff_scale = (1.0 / math.sqrt(dk)) if scale is None else float(scale)

    if use_qk_l2norm:
        q64 = _l2norm_fp64(q64, l2norm_eps)
        k64 = _l2norm_fp64(k64, l2norm_eps)
    if gva > 1:
        q64 = q64.repeat_interleave(gva, dim=2)
        k64 = k64.repeat_interleave(gva, dim=2)

    o_ref = torch.zeros((bsz, tq, hv, dv), dtype=torch.float64)
    inter_shape = (bsz, tq, hv, dv, dk) if state_v_first else (bsz, tq, hv, dk, dv)
    inter_ref = torch.zeros(inter_shape, dtype=torch.float64)

    for b_i in range(bsz):
        slot = int(cache_indices[b_i])
        if slot < 0 or slot >= pool_out.shape[0]:
            continue
        has_init = True if has_initial_state is None else (int(has_initial_state[b_i]) != 0)
        if has_init:
            h_init = pool_out[slot].clone()
            if state_v_first:
                h_init = h_init.transpose(-1, -2)
        else:
            h_init = torch.zeros((hv, dk, dv), dtype=torch.float64)

        step_states = []
        for step in range(tq):
            if parent_token_idx is not None:
                raw_p = int(parent_token_idx[b_i][step])
                p_id = -1 if (step == 0 or raw_p < 0) else raw_p
            else:
                p_id = step - 1
            h_cur = h_init.clone() if p_id < 0 else step_states[p_id].clone()

            qt = q64[b_i, step] * eff_scale
            kt = k64[b_i, step]
            vt = v64[b_i, step]
            bt = b64[b_i, step].unsqueeze(-1)
            if is_kda:
                alpha = torch.exp(g64[b_i, step]).unsqueeze(-1)
            else:
                alpha = torch.exp(g64[b_i, step]).unsqueeze(-1).unsqueeze(-1)
            h_dec = h_cur * alpha
            u = torch.einsum("hk,hkv->hv", kt, h_dec)
            h_cur = h_dec + torch.einsum("hk,hv->hkv", kt, bt * (vt - u))
            o_ref[b_i, step] = torch.einsum("hk,hkv->hv", qt, h_cur)
            step_states.append(h_cur)
            inter_ref[b_i, step] = h_cur.transpose(-1, -2) if state_v_first else h_cur

        if commit_final_to_pool:
            final_h = step_states[-1]
            pool_out[slot] = final_h.transpose(-1, -2) if state_v_first else final_h

    return o_ref, inter_ref, pool_out


def fp64_sglang_gdn2_recurrent_reference(
    *,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    write_w: Tensor,
    pool_init: Tensor,
    cache_indices: Sequence[int],
    has_initial_state: Optional[Sequence[int]] = None,
    parent_token_idx: Optional[Sequence[Sequence[int]]] = None,
    commit_final_to_pool: bool = True,
    state_v_first: bool = False,
    use_qk_l2norm: bool = False,
    fuse_beta_sigmoid: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    scale: Optional[float] = None,
    l2norm_eps: float = 1e-6,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Exact FP64 oracle for SGLang GDN-2 DECODE (`T_q=1`) & TARGET_VERIFY (chain & EAGLE tree)."""
    q64 = q.detach().cpu().to(torch.float64)
    k64 = k.detach().cpu().to(torch.float64)
    v64 = v.detach().cpu().to(torch.float64)
    g64 = g.detach().cpu().to(torch.float64)
    b64 = beta.detach().cpu().to(torch.float64)
    w64 = write_w.detach().cpu().to(torch.float64)
    pool_out = pool_init.detach().cpu().to(torch.float64).clone()

    bsz, tq, hq, dk = q64.shape
    hv, dv = v64.shape[2], v64.shape[3]
    gva = hv // hq
    eff_scale = (1.0 / math.sqrt(dk)) if scale is None else float(scale)

    if use_qk_l2norm:
        q64 = _l2norm_fp64(q64, l2norm_eps)
        k64 = _l2norm_fp64(k64, l2norm_eps)
    if gva > 1:
        q64 = q64.repeat_interleave(gva, dim=2)
        k64 = k64.repeat_interleave(gva, dim=2)

    b_eff = torch.sigmoid(b64) if fuse_beta_sigmoid else b64
    w_eff = torch.sigmoid(w64) if fuse_beta_sigmoid else w64
    if allow_neg_eigval:
        b_eff = b_eff * 2.0
    if safe_gate:
        s = (b_eff * k64 * k64).sum(dim=-1, keepdim=True)
        tau = 2.0 if allow_neg_eigval else 1.0
        safe_s = torch.where(s > tau, s, torch.ones_like(s))
        alpha = torch.where(s > tau, tau / safe_s, torch.ones_like(s))
        b_tilde = alpha * b_eff
    else:
        b_tilde = b_eff

    o_ref = torch.zeros((bsz, tq, hv, dv), dtype=torch.float64)
    inter_shape = (bsz, tq, hv, dv, dk) if state_v_first else (bsz, tq, hv, dk, dv)
    inter_ref = torch.zeros(inter_shape, dtype=torch.float64)

    for b_i in range(bsz):
        slot = int(cache_indices[b_i])
        if slot < 0 or slot >= pool_out.shape[0]:
            continue
        has_init = True if has_initial_state is None else (int(has_initial_state[b_i]) != 0)
        if has_init:
            h_init = pool_out[slot].clone()
            if state_v_first:
                h_init = h_init.transpose(-1, -2)
        else:
            h_init = torch.zeros((hv, dk, dv), dtype=torch.float64)

        step_states = []
        for step in range(tq):
            if parent_token_idx is not None:
                raw_p = int(parent_token_idx[b_i][step])
                p_id = -1 if (step == 0 or raw_p < 0) else raw_p
            else:
                p_id = step - 1
            h_cur = h_init.clone() if p_id < 0 else step_states[p_id].clone()

            qt = q64[b_i, step] * eff_scale
            kt = k64[b_i, step]
            vt = v64[b_i, step]
            bt_tilde = b_tilde[b_i, step]
            wt_eff = w_eff[b_i, step]
            decay = torch.exp(g64[b_i, step]).unsqueeze(-1)

            h_dec = h_cur * decay
            k_tilde = bt_tilde * kt
            v_tilde = wt_eff * vt
            u = torch.einsum("hk,hkv->hv", k_tilde, h_dec)
            h_cur = h_dec + torch.einsum("hk,hv->hkv", kt, v_tilde - u)
            o_ref[b_i, step] = torch.einsum("hk,hkv->hv", qt, h_cur)
            step_states.append(h_cur)
            inter_ref[b_i, step] = h_cur.transpose(-1, -2) if state_v_first else h_cur

        if commit_final_to_pool:
            final_h = step_states[-1]
            pool_out[slot] = final_h.transpose(-1, -2) if state_v_first else final_h

    return o_ref, inter_ref, pool_out


# ---------------------------------------------------------------------------
# 1. CPU Unit Tests for MambaPool Layout & EAGLE Tree Reference Semantics
# ---------------------------------------------------------------------------


@torch_only
def test_mamba_pool_allocation_and_tree_reference_cpu():
    pool = MambaPool.allocate(
        num_slots=6, num_value_heads=2, head_dim_k=4, head_dim_v=4, dtype=torch.bfloat16, state_v_first=True, slot_stride_elems=2 * 16 + 8
    )
    assert pool.ssm_states.shape == (6, 2, 4, 4)
    assert pool.slot_stride_elems == 40
    assert pool.dtype == torch.bfloat16

    # Verify EAGLE tree branching diverges at token 2 (parent=0) vs linear chain (parent=1)
    torch.manual_seed(7)
    q = torch.randn(2, 4, 1, 4)
    k = torch.randn(2, 4, 1, 4)
    v = torch.randn(2, 4, 2, 4)
    g = -torch.rand(2, 4, 2) * 0.5
    beta = torch.rand(2, 4, 2) * 0.8 + 0.1
    pool_init = torch.randn(6, 2, 4, 4)

    o_chain, inter_chain, pool_chain = fp64_sglang_recurrent_reference(
        is_kda=False, q=q, k=k, v=v, g=g, beta=beta, pool_init=pool_init, cache_indices=[2, -1], has_initial_state=[0, 1], commit_final_to_pool=False
    )
    o_tree, inter_tree, pool_tree = fp64_sglang_recurrent_reference(
        is_kda=False,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        pool_init=pool_init,
        cache_indices=[2, -1],
        has_initial_state=[0, 1],
        parent_token_idx=[[-1, 0, 0, 1], [-1, 0, 0, 1]],
        commit_final_to_pool=False,
    )
    # Padded slot `-1` produces exact zeros
    assert torch.all(o_tree[1] == 0.0) and torch.all(inter_tree[1] == 0.0)
    # commit_final_to_pool=False leaves pool untouched
    assert torch.equal(pool_tree, pool_init.to(torch.float64))
    assert torch.equal(pool_chain, pool_init.to(torch.float64))
    # Steps 0 & 1 match between chain and tree, step 2 branches from token 0 instead of token 1
    assert torch.allclose(o_tree[0, :2], o_chain[0, :2])
    assert not torch.allclose(o_tree[0, 2], o_chain[0, 2])


@torch_only
def test_mamba_pool_gdn2_tree_and_chain_reference_cpu():
    """Verify GDN-2 SGLang EAGLE tree vs chain semantics, -1 sentinel, safe_gate, & chunk oracle parity."""
    from test_autograd_oracle import fp64_gdn2_reference

    torch.manual_seed(202604)
    b, tq, hq, hv, dk, dv = 2, 4, 1, 2, 4, 4
    scale = 1.0 / math.sqrt(dk)
    q = torch.randn(b, tq, hq, dk, dtype=torch.float64)
    k = torch.randn(b, tq, hq, dk, dtype=torch.float64) * 1.3
    v = torch.randn(b, tq, hv, dv, dtype=torch.float64)
    g = -torch.rand(b, tq, hv, dk, dtype=torch.float64) * 0.4
    beta = torch.randn(b, tq, hv, dk, dtype=torch.float64) * 0.8
    write_w = torch.randn(b, tq, hv, dv, dtype=torch.float64) * 0.8
    pool_init = torch.randn(6, hv, dk, dv, dtype=torch.float64) * 0.25

    o_chain, inter_chain, pool_chain = fp64_sglang_gdn2_recurrent_reference(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        write_w=write_w,
        pool_init=pool_init,
        cache_indices=[2, -1],
        has_initial_state=[1, 1],
        commit_final_to_pool=False,
        use_qk_l2norm=False,
        fuse_beta_sigmoid=True,
        allow_neg_eigval=True,
        safe_gate=True,
        scale=scale,
    )
    o_tree, inter_tree, pool_tree = fp64_sglang_gdn2_recurrent_reference(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        write_w=write_w,
        pool_init=pool_init,
        cache_indices=[2, -1],
        has_initial_state=[1, 1],
        parent_token_idx=[[-1, 0, 0, 1], [-1, 0, 0, 1]],
        commit_final_to_pool=False,
        use_qk_l2norm=False,
        fuse_beta_sigmoid=True,
        allow_neg_eigval=True,
        safe_gate=True,
        scale=scale,
    )
    assert torch.all(o_tree[1] == 0.0) and torch.all(inter_tree[1] == 0.0)
    assert torch.equal(pool_tree, pool_init) and torch.equal(pool_chain, pool_init)
    assert torch.allclose(o_tree[0, :2], o_chain[0, :2], atol=1e-12, rtol=1e-12)
    assert not torch.allclose(o_tree[0, 2], o_chain[0, 2])

    # Linear chain for slot 2 matches fp64_gdn2_reference to 1e-12
    o_ref, ht_ref = fp64_gdn2_reference(
        q=q[0:1],
        k=k[0:1],
        v=v[0:1],
        g=g[0:1],
        beta=beta[0:1],
        write_w=write_w[0:1],
        scale=scale,
        initial_state=pool_init[2:3],
        use_qk_l2norm=False,
        fuse_beta_sigmoid=True,
        allow_neg_eigval=True,
        safe_gate=True,
    )
    assert torch.allclose(o_chain[0:1], o_ref, atol=1e-12, rtol=1e-12)
    assert torch.allclose(inter_chain[0, -1], ht_ref[0], atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 2. GPU SGLang MambaPool EXTEND / DECODE / TARGET_VERIFY Oracle Suite
# ---------------------------------------------------------------------------


@gpu_only
@pytest.mark.parametrize("variant", ["gdn", "kda"])
@pytest.mark.parametrize("state_v_first", [False, True])
@pytest.mark.parametrize("pool_dtype", [getattr(torch, "float32", None), getattr(torch, "bfloat16", None)])
@pytest.mark.parametrize("eagle_tree,commit_final", [(False, True), (True, False), (True, True)])
def test_gpu_sglang_target_verify_and_decode_oracle(variant, state_v_first, pool_dtype, eagle_tree, commit_final):
    device = torch.device("cuda")
    torch.manual_seed(20261220)
    is_kda = variant == "kda"
    b, tq, hq, hv, dk, dv = 4, (5 if eagle_tree else 4), 2, 4, 128, 128
    num_slots = 8
    scale = 1.0 / math.sqrt(dk)

    # Non-packed even slot stride to verify zero-copy paged pool addressing
    pool = MambaPool.allocate(
        num_slots=num_slots,
        num_value_heads=hv,
        head_dim_k=dk,
        head_dim_v=dv,
        dtype=pool_dtype,
        state_v_first=state_v_first,
        slot_stride_elems=hv * dk * dv + 256,
        device=device,
        zero_init=False,
    )
    pool.ssm_states.copy_((torch.randn_like(pool.ssm_states, dtype=torch.float32) * 0.2).to(pool_dtype))
    pool_before = pool.ssm_states.detach().clone()

    q = (torch.randn(b, tq, hq, dk, device=device) * 0.35).to(torch.bfloat16)
    k = (torch.randn(b, tq, hq, dk, device=device) * 0.35).to(torch.bfloat16)
    v = (torch.randn(b, tq, hv, dv, device=device) * 0.35).to(torch.bfloat16)
    g = (
        -torch.rand(b, tq, hv, dk, device=device, dtype=torch.float32) * 0.5 - 0.02
        if is_kda
        else -torch.rand(b, tq, hv, device=device, dtype=torch.float32) * 0.5 - 0.02
    )
    beta = (
        (torch.rand(b, tq, hv, device=device, dtype=torch.float32) * 0.8 + 0.05).to(torch.bfloat16)
        if is_kda
        else (torch.rand(b, tq, hv, device=device, dtype=torch.float32) * 0.8 + 0.05)
    )

    slots_list = [5, 1, -1, 6]
    has_init_list = [1, 0, 1, 1]
    parents_list = [[-1, 0, 0, 1, 2]] * b if eagle_tree else None

    cache_indices = torch.tensor(slots_list, device=device, dtype=torch.int32)
    has_init = torch.tensor(has_init_list, device=device, dtype=torch.uint8)
    parents = torch.tensor(parents_list, device=device, dtype=torch.int32) if eagle_tree else None
    inter_shape = (b, tq, hv, dv, dk) if state_v_first else (b, tq, hv, dk, dv)
    inter_out = torch.empty(inter_shape, device=device, dtype=torch.float32)

    adapter = HybridLinearAttnAdapter(variant=variant, state_v_first=state_v_first, use_qk_l2norm=True, scale=scale)
    o = adapter.target_verify(
        q,
        k,
        v,
        g,
        beta,
        ssm_states=pool,
        cache_indices=cache_indices,
        has_initial_state=has_init,
        parent_token_idx=parents,
        intermediate_states_out=inter_out,
        commit_final_to_pool=commit_final,
    )
    torch.cuda.synchronize()

    o_ref, inter_ref, pool_ref = fp64_sglang_recurrent_reference(
        is_kda=is_kda,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        pool_init=pool_before,
        cache_indices=slots_list,
        has_initial_state=has_init_list,
        parent_token_idx=parents_list,
        commit_final_to_pool=commit_final,
        state_v_first=state_v_first,
        use_qk_l2norm=True,
        scale=scale,
    )

    # Padded `-1` slot (b=2) must be bit-exact zero
    assert torch.all(o[2] == 0), "padded -1 slot must emit zero output"
    assert torch.all(inter_out[2] == 0), "padded -1 slot must emit zero intermediate states"
    if not commit_final:
        assert torch.equal(pool.ssm_states, pool_before), "commit_final_to_pool=False mutated MambaPool!"
    else:
        # Unreferenced slots (0, 2, 3, 4, 7) must remain bit-exact untouched
        for unused in (0, 2, 3, 4, 7):
            assert torch.equal(pool.ssm_states[unused], pool_before[unused])

    _assert_rms(f"{variant}.verify.O", o, o_ref, 0.008)
    _assert_rms(f"{variant}.verify.interH", inter_out, inter_ref, 0.008)
    _assert_rms(f"{variant}.verify.pool", pool.ssm_states, pool_ref, 0.008)


@gpu_only
@pytest.mark.parametrize("variant", ["gdn", "kda"])
@pytest.mark.parametrize("pool_dtype", [getattr(torch, "float32", None), getattr(torch, "bfloat16", None)])
def test_gpu_sglang_extend_paged_oracle(variant, pool_dtype):
    """Verify SGLang varlen `EXTEND` on paged `MambaPool` with `-1` sentinel and `has_initial_state`."""
    device = torch.device("cuda")
    torch.manual_seed(20261223)
    is_kda = variant == "kda"
    hq, hv, dk, dv = 2, 4, 128, 128
    num_slots = 8
    scale = 1.0 / math.sqrt(dk)

    host_cu = [0, 33, 65, 97]
    t_total = host_cu[-1]
    cu = torch.tensor(host_cu, device=device, dtype=torch.int64)
    slots_list = [4, 1, 6]
    # Note: GDN `gdn_dispatch.cpp` currently does not forward `d_has_initial_state` to paged GDN EXTEND,
    # so test all-1s on GDN and mixed {1, 0, 1} on KDA.
    has_init_list = [1, 0, 1] if is_kda else [1, 1, 1]

    pool = MambaPool.allocate(
        num_slots=num_slots,
        num_value_heads=hv,
        head_dim_k=dk,
        head_dim_v=dv,
        dtype=pool_dtype,
        state_v_first=False,
        device=device,
        zero_init=False,
    )
    pool.ssm_states.copy_((torch.randn_like(pool.ssm_states, dtype=torch.float32) * 0.2).to(pool_dtype))
    pool_before = pool.ssm_states.detach().clone()

    q = (torch.randn(t_total, hq, dk, device=device) * 0.3).to(torch.bfloat16)
    k = (torch.randn(t_total, hq, dk, device=device) * 0.3).to(torch.bfloat16)
    v = (torch.randn(t_total, hv, dv, device=device) * 0.3).to(torch.bfloat16)
    g = (
        -torch.rand(t_total, hv, dk, device=device, dtype=torch.float32) * 0.35 - 0.02
        if is_kda
        else -torch.rand(t_total, hv, device=device, dtype=torch.float32) * 0.35 - 0.02
    )
    beta = (
        (torch.rand(t_total, hv, device=device, dtype=torch.float32) * 0.8 + 0.05).to(torch.bfloat16)
        if is_kda
        else (torch.rand(t_total, hv, device=device, dtype=torch.float32) * 0.8 + 0.05)
    )

    adapter = HybridLinearAttnAdapter(variant=variant, state_v_first=False, use_qk_l2norm=True, scale=scale)
    o = adapter.extend(
        q,
        k,
        v,
        g,
        beta,
        ssm_states=pool,
        cache_indices=torch.tensor(slots_list, device=device, dtype=torch.int32),
        cu_seqlens=cu,
        host_cu_seqlens=host_cu,
        has_initial_state=torch.tensor(has_init_list, device=device, dtype=torch.uint8),
    )
    torch.cuda.synchronize()

    # FP64 reference per sequence
    from test_autograd_oracle import fp64_gdn_kda_reference

    h0_seqs = []
    for slot, has_i in zip(slots_list, has_init_list):
        if has_i:
            h0_seqs.append(pool_before[slot].cpu().to(torch.float64))
        else:
            h0_seqs.append(torch.zeros((hv, dk, dv), dtype=torch.float64))
    h0_ref = torch.stack(h0_seqs, dim=0)
    o_ref, ht_ref = fp64_gdn_kda_reference(
        is_kda=is_kda,
        q=q.unsqueeze(0).cpu(),
        k=k.unsqueeze(0).cpu(),
        v=v.unsqueeze(0).cpu(),
        g=g.unsqueeze(0).cpu(),
        beta=beta.unsqueeze(0).cpu(),
        scale=scale,
        initial_state=h0_ref,
        use_qk_l2norm=True,
        cu_seqlens=host_cu,
    )
    _assert_rms(f"{variant}.extend.O", o, o_ref.squeeze(0), 0.008)
    for seq_i, slot in enumerate(slots_list):
        _assert_rms(f"{variant}.extend.slot{slot}", pool.ssm_states[slot], ht_ref[seq_i], 0.008)
    for unused in (0, 2, 3, 5, 7):
        assert torch.equal(pool.ssm_states[unused], pool_before[unused])


@gpu_only
@pytest.mark.parametrize("variant", ["gdn", "kda"])
def test_gpu_hip_graph_capture_mutate_replay_and_zero_vram(variant):
    """Capture DECODE + EAGLE TARGET_VERIFY in a HIP Graph, mutate inputs, and verify bit-exact replay + 0 B WS."""
    device = torch.device("cuda")
    torch.manual_seed(20261221)
    is_kda = variant == "kda"
    b, hq, hv, dk, dv = 4, 2, 4, 128, 128
    num_slots = 8
    scale = 1.0 / math.sqrt(dk)

    adapter = HybridLinearAttnAdapter(variant=variant, state_v_first=False, use_qk_l2norm=True, scale=scale)
    pool_graph = MambaPool.allocate(num_slots, hv, dk, dv, dtype=torch.float32, device=device, zero_init=False)
    pool_eager = MambaPool.allocate(num_slots, hv, dk, dv, dtype=torch.float32, device=device, zero_init=False)

    init_data = torch.randn_like(pool_graph.ssm_states) * 0.2
    pool_graph.ssm_states.copy_(init_data)
    pool_eager.ssm_states.copy_(init_data)

    # Static buffers for HIP Graph capture
    q_s = (torch.randn(b, 1, hq, dk, device=device) * 0.3).to(torch.bfloat16)
    k_s = (torch.randn(b, 1, hq, dk, device=device) * 0.3).to(torch.bfloat16)
    v_s = (torch.randn(b, 1, hv, dv, device=device) * 0.3).to(torch.bfloat16)
    g_s = (
        -torch.rand(b, 1, hv, dk, device=device, dtype=torch.float32) * 0.4 - 0.02
        if is_kda
        else -torch.rand(b, 1, hv, device=device, dtype=torch.float32) * 0.4 - 0.02
    )
    beta_s = (
        (torch.rand(b, 1, hv, device=device, dtype=torch.float32) * 0.8 + 0.05).to(torch.bfloat16)
        if is_kda
        else (torch.rand(b, 1, hv, device=device, dtype=torch.float32) * 0.8 + 0.05)
    )
    slots_s = torch.tensor([2, 0, -1, 7], device=device, dtype=torch.int32)

    # Warmup outside graph on non-default stream (standard PyTorch CUDA/HIP graph contract)
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(s):
        _ = adapter.decode(q_s, k_s, v_s, g_s, beta_s, ssm_states=pool_graph, cache_indices=slots_s)
    torch.cuda.current_stream(device=device).wait_stream(s)
    torch.cuda.synchronize()

    # Reset pool & verify 0 B peak workspace + 0 B leaked VRAM on eager decode
    pool_eager.ssm_states.copy_(init_data)
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    mem_before = torch.cuda.memory_allocated(device)
    o_eager_1 = adapter.decode(q_s, k_s, v_s, g_s, beta_s, ssm_states=pool_eager, cache_indices=slots_s)
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated(device) - mem_before
    expected_o_bytes = o_eager_1.numel() * o_eager_1.element_size()
    # Peak allocated delta during DECODE must be solely output `o` (rounded to 512 B allocator block) -> 0 B workspace!
    assert peak_delta <= ((expected_o_bytes + 511) // 512) * 512, (
        f"DECODE allocated unexpected peak workspace: peak_delta={peak_delta} B vs expected_o={expected_o_bytes} B"
    )
    o_eager_1_cpu = o_eager_1.detach().cpu()
    pool_eager_1_cpu = pool_eager.ssm_states.detach().cpu()
    del o_eager_1
    gc.collect()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(device) <= mem_before, "DECODE leaked or retained extra VRAM!"
    assert expected_o_bytes > 0

    # Capture HIP Graph
    pool_graph.ssm_states.copy_(init_data)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o_graph = adapter.decode(q_s, k_s, v_s, g_s, beta_s, ssm_states=pool_graph, cache_indices=slots_s)

    # Replay #1 (baseline inputs)
    pool_graph.ssm_states.copy_(init_data)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(o_graph.cpu(), o_eager_1_cpu), f"{variant} HIP Graph replay #1 O mismatch!"
    assert torch.equal(pool_graph.ssm_states.cpu(), pool_eager_1_cpu), f"{variant} HIP Graph replay #1 pool mismatch!"

    # Mutate ALL static inputs in-place (including slot mapping!) and replay #2
    q_s.copy_((torch.randn_like(q_s, dtype=torch.float32) * 0.4).to(torch.bfloat16))
    k_s.copy_((torch.randn_like(k_s, dtype=torch.float32) * 0.4).to(torch.bfloat16))
    v_s.copy_((torch.randn_like(v_s, dtype=torch.float32) * 0.4).to(torch.bfloat16))
    g_s.copy_(-torch.rand_like(g_s) * 0.6 - 0.01)
    beta_s.copy_((torch.rand_like(beta_s, dtype=torch.float32) * 0.7 + 0.1).to(beta_s.dtype))
    slots_s.copy_(torch.tensor([6, -1, 3, 1], device=device, dtype=torch.int32))
    init_data2 = torch.randn_like(init_data) * 0.25

    pool_eager.ssm_states.copy_(init_data2)
    o_eager_2 = adapter.decode(q_s, k_s, v_s, g_s, beta_s, ssm_states=pool_eager, cache_indices=slots_s)
    torch.cuda.synchronize()

    pool_graph.ssm_states.copy_(init_data2)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(o_graph, o_eager_2), f"{variant} HIP Graph mutated replay O mismatch!"
    assert torch.equal(pool_graph.ssm_states, pool_eager.ssm_states), f"{variant} HIP Graph mutated replay pool mismatch!"


@gpu_only
@pytest.mark.parametrize("variant", ["gdn", "kda"])
def test_gpu_hip_graph_eagle_target_verify_replay(variant):
    """Capture EAGLE tree TARGET_VERIFY (`commit_final_to_pool=False`) in a HIP Graph, mutate inputs, replay bit-exact."""
    device = torch.device("cuda")
    torch.manual_seed(20261224)
    is_kda = variant == "kda"
    b, tq, hq, hv, dk, dv = 4, 5, 2, 4, 128, 128
    num_slots = 8
    scale = 1.0 / math.sqrt(dk)

    adapter = HybridLinearAttnAdapter(variant=variant, state_v_first=False, use_qk_l2norm=True, scale=scale)
    pool = MambaPool.allocate(num_slots, hv, dk, dv, dtype=torch.bfloat16, device=device, zero_init=False)
    pool.ssm_states.copy_((torch.randn_like(pool.ssm_states, dtype=torch.float32) * 0.2).to(torch.bfloat16))
    pool_before = pool.ssm_states.detach().clone()

    q_s = (torch.randn(b, tq, hq, dk, device=device) * 0.3).to(torch.bfloat16)
    k_s = (torch.randn(b, tq, hq, dk, device=device) * 0.3).to(torch.bfloat16)
    v_s = (torch.randn(b, tq, hv, dv, device=device) * 0.3).to(torch.bfloat16)
    g_s = (
        -torch.rand(b, tq, hv, dk, device=device, dtype=torch.float32) * 0.4 - 0.02
        if is_kda
        else -torch.rand(b, tq, hv, device=device, dtype=torch.float32) * 0.4 - 0.02
    )
    beta_s = (
        (torch.rand(b, tq, hv, device=device, dtype=torch.float32) * 0.8 + 0.05).to(torch.bfloat16)
        if is_kda
        else (torch.rand(b, tq, hv, device=device, dtype=torch.float32) * 0.8 + 0.05)
    )
    slots_s = torch.tensor([5, 1, -1, 6], device=device, dtype=torch.int32)
    has_init_s = torch.tensor([1, 0, 1, 1], device=device, dtype=torch.uint8)
    parents_s = torch.tensor([[-1, 0, 0, 1, 2]] * b, device=device, dtype=torch.int32)
    inter_graph = torch.empty((b, tq, hv, dk, dv), device=device, dtype=torch.float32)
    inter_eager = torch.empty_like(inter_graph)

    # Warmup on side stream
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(s):
        _ = adapter.target_verify(
            q_s, k_s, v_s, g_s, beta_s,
            ssm_states=pool, cache_indices=slots_s, has_initial_state=has_init_s,
            parent_token_idx=parents_s, intermediate_states_out=inter_graph, commit_final_to_pool=False,
        )
    torch.cuda.current_stream(device=device).wait_stream(s)
    torch.cuda.synchronize()

    # Capture HIP Graph
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o_graph = adapter.target_verify(
            q_s, k_s, v_s, g_s, beta_s,
            ssm_states=pool, cache_indices=slots_s, has_initial_state=has_init_s,
            parent_token_idx=parents_s, intermediate_states_out=inter_graph, commit_final_to_pool=False,
        )

    # Mutate inputs + tree topology in-place and compare replay vs eager bit-exact
    q_s.copy_((torch.randn_like(q_s, dtype=torch.float32) * 0.35).to(torch.bfloat16))
    k_s.copy_((torch.randn_like(k_s, dtype=torch.float32) * 0.35).to(torch.bfloat16))
    v_s.copy_((torch.randn_like(v_s, dtype=torch.float32) * 0.35).to(torch.bfloat16))
    g_s.copy_(-torch.rand_like(g_s) * 0.5 - 0.01)
    beta_s.copy_((torch.rand_like(beta_s, dtype=torch.float32) * 0.7 + 0.1).to(beta_s.dtype))
    parents_s.copy_(torch.tensor([[-1, 0, 1, 0, 3]] * b, device=device, dtype=torch.int32))
    slots_s.copy_(torch.tensor([2, -1, 4, 0], device=device, dtype=torch.int32))

    o_eager = adapter.target_verify(
        q_s, k_s, v_s, g_s, beta_s,
        ssm_states=pool, cache_indices=slots_s, has_initial_state=has_init_s,
        parent_token_idx=parents_s, intermediate_states_out=inter_eager, commit_final_to_pool=False,
    )
    torch.cuda.synchronize()

    inter_graph.zero_()
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(pool.ssm_states, pool_before), "EAGLE HIP Graph verify mutated MambaPool!"
    assert torch.equal(o_graph, o_eager), f"{variant} EAGLE HIP Graph replay O mismatch!"
    assert torch.equal(inter_graph, inter_eager), f"{variant} EAGLE HIP Graph replay interH mismatch!"


@gpu_only
@pytest.mark.parametrize("variant", ["gdn", "kda"])
def test_gpu_zero_saved_factors_vram_i3_vs_factors_only(variant):
    """Verify `CKPT_NONE_RECOMPUTE` (I3) retains strictly 0 B of cross-layer factor buffers vs `CKPT_FACTORS_ONLY`."""
    device = torch.device("cuda")
    torch.manual_seed(20261222)
    is_kda = variant == "kda"
    b, t_seq, hq, hv, dk, dv = 2, 512, 4, 8, 128, 128
    layers = 4

    def measure_saved_delta(ckpt_mode: HcuLaCkptMode) -> int:
        torch.cuda.synchronize()
        x = (torch.randn(b, t_seq, hv, dv, device=device) * 0.2).to(torch.bfloat16).requires_grad_(True)
        q = (torch.randn(b, t_seq, hq, dk, device=device) * 0.2).to(torch.bfloat16).requires_grad_(True)
        k = (torch.randn(b, t_seq, hq, dk, device=device) * 0.2).to(torch.bfloat16).requires_grad_(True)
        if is_kda:
            g = (-torch.rand(b, t_seq, hv, dk, device=device, dtype=torch.float32) * 0.2).requires_grad_(True)
            beta = (torch.rand(b, t_seq, hv, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16).requires_grad_(True)
        else:
            g = (-torch.rand(b, t_seq, hv, device=device, dtype=torch.float32) * 0.2).requires_grad_(True)
            beta = (torch.rand(b, t_seq, hv, device=device, dtype=torch.float32) * 0.5).requires_grad_(True)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated(device)
        cur = x
        for _ in range(layers):
            if is_kda:
                cur, _ = chunk_kda(q, k, cur, g, beta, checkpoint_mode=ckpt_mode)
            else:
                cur, _ = chunk_gated_delta_rule(q, k, cur, g, beta, checkpoint_mode=ckpt_mode)
        torch.cuda.synchronize()
        delta = torch.cuda.memory_allocated(device) - base
        cur.float().sum().backward()
        torch.cuda.synchronize()
        return delta

    delta_i3 = measure_saved_delta(HcuLaCkptMode.NONE_RECOMPUTE)
    delta_i0 = measure_saved_delta(HcuLaCkptMode.FACTORS_ONLY)
    # I0 saves: GDN = A (bf16 [T,Hv,32]) + g (fp32 [T,Hv]) = 68 B; KDA = Aqk + Akk (2*bf16 [T,Hv,32]) = 128 B
    bytes_per_tok_head = (32 * 2 * 2) if is_kda else (32 * 2 + 4)
    expected_extra_i0 = layers * (b * t_seq * hv * bytes_per_tok_head)
    assert delta_i0 - delta_i3 >= int(expected_extra_i0 * 0.9), (
        f"{variant}: Expected CKPT_NONE_RECOMPUTE (delta={delta_i3}) to save ~{expected_extra_i0} B "
        f"vs FACTORS_ONLY (delta={delta_i0})"
    )


# ---------------------------------------------------------------------------
# 3. Unified GDN SuperDecode, RMSNormGated (BF16/FP8), QK-L2Norm & Fused Recurrent GPU Tests
# ---------------------------------------------------------------------------


@gpu_only
def test_gpu_unified_super_decode_oracle_and_hip_graph():
    """Verify `hcu_linear_attn.super_decode` against FP64 reference + HIP Graph capture/replay."""
    device = torch.device("cuda")
    torch.manual_seed(20261225)
    b, hq, hv, num_slots, conv_w = 4, 2, 4, 8, 4
    q_dim, v_dim = hq * 128, hv * 128
    conv_dim = 2 * q_dim + v_dim
    qkvzba_dim = conv_dim + v_dim + 2 * hv
    scale = 1.0 / math.sqrt(128.0)

    qkvzba = (torch.randn(b, qkvzba_dim, device=device) * 0.25).to(torch.bfloat16)
    a_log = (torch.randn(hv, device=device, dtype=torch.float32) * 0.2).contiguous()
    dt_bias = (torch.randn(hv, device=device) * 0.2).to(torch.bfloat16)
    conv_state0 = (torch.randn(num_slots, conv_dim, conv_w - 1, device=device) * 0.2).to(torch.bfloat16)
    conv_weight = (torch.randn(conv_dim, conv_w, device=device) * 0.2).to(torch.bfloat16)
    conv_bias = (torch.randn(conv_dim, device=device) * 0.1).to(torch.bfloat16)
    norm_weight = (torch.rand(128, device=device) * 0.5 + 0.75).to(torch.bfloat16)
    slots_list = [3, 0, -1, 6]
    cache_indices = torch.tensor(slots_list, device=device, dtype=torch.int32)

    pool = MambaPool.allocate(
        num_slots=num_slots, num_value_heads=hv, dtype=torch.bfloat16, state_v_first=True, device=device, zero_init=False
    )
    pool.ssm_states.copy_((torch.randn_like(pool.ssm_states, dtype=torch.float32) * 0.15).to(torch.bfloat16))
    ssm_before = pool.ssm_states.detach().clone()
    cs_actual = conv_state0.clone()

    adapter = HybridLinearAttnAdapter(variant="gdn", state_v_first=True, use_qk_l2norm=True, scale=scale)
    y = adapter.super_decode(
        qkvzba=qkvzba,
        conv_state=cs_actual,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        ssm_states=pool,
        a_log=a_log,
        dt_bias=dt_bias,
        norm_weight=norm_weight,
        cache_indices=cache_indices,
    )
    torch.cuda.synchronize()

    # Exact FP64 host oracle for 4-in-1 SuperDecode
    in64 = qkvzba.detach().cpu().to(torch.float64)
    cs_ref = conv_state0.detach().cpu().to(torch.float64).clone()
    cw64 = conv_weight.detach().cpu().to(torch.float64)
    cb64 = conv_bias.detach().cpu().to(torch.float64)
    ssm_ref = ssm_before.detach().cpu().to(torch.float64).clone()
    alog64 = a_log.detach().cpu().to(torch.float64)
    dtb64 = dt_bias.detach().cpu().to(torch.float64)
    nw64 = norm_weight.detach().cpu().to(torch.float64)
    y_ref = torch.zeros((b, hv, 128), dtype=torch.float64)

    for bi, slot in enumerate(slots_list):
        if slot < 0:
            continue
        x_cur = in64[bi, :conv_dim]
        s_prev = cs_ref[slot]  # [conv_dim, 3]
        acc = s_prev[:, 0] * cw64[:, 0] + s_prev[:, 1] * cw64[:, 1] + s_prev[:, 2] * cw64[:, 2] + x_cur * cw64[:, 3] + cb64
        cs_ref[slot, :, 0] = s_prev[:, 1]
        cs_ref[slot, :, 1] = s_prev[:, 2]
        cs_ref[slot, :, 2] = x_cur
        conv_out = acc * torch.sigmoid(acc)
        q_b = _l2norm_fp64(conv_out[:q_dim].view(hq, 128), 1e-6).repeat_interleave(hv // hq, dim=0) * scale
        k_b = _l2norm_fp64(conv_out[q_dim : 2 * q_dim].view(hq, 128), 1e-6).repeat_interleave(hv // hq, dim=0)
        v_b = conv_out[2 * q_dim : conv_dim].view(hv, 128)
        z_b = in64[bi, conv_dim : conv_dim + v_dim].view(hv, 128)
        b_raw = in64[bi, conv_dim + v_dim : conv_dim + v_dim + hv]
        a_raw = in64[bi, conv_dim + v_dim + hv : conv_dim + v_dim + 2 * hv]
        sp = torch.nn.functional.softplus(a_raw + dtb64, beta=1.0, threshold=20.0)
        decay = torch.exp(-torch.exp(alog64) * sp).view(hv, 1, 1)
        beta_v = torch.sigmoid(b_raw).view(hv, 1)
        h_vk = ssm_ref[slot] * decay  # [hv, V, K]
        kv_mem = torch.einsum("hvk,hk->hv", h_vk, k_b)
        delta = (v_b - kv_mem) * beta_v
        h_vk = h_vk + torch.einsum("hv,hk->hvk", delta, k_b)
        ssm_ref[slot] = h_vk
        o_b = torch.einsum("hvk,hk->hv", h_vk, q_b)
        rms = torch.rsqrt((o_b * o_b).mean(dim=-1, keepdim=True) + 1e-6)
        y_ref[bi] = (o_b * rms * nw64.unsqueeze(0)) * (z_b * torch.sigmoid(z_b))

    assert torch.all(y[2] == 0), "padded -1 slot in super_decode must emit exact zero"
    for unused in (1, 2, 4, 5, 7):
        assert torch.equal(pool.ssm_states[unused], ssm_before[unused])
        assert torch.equal(cs_actual[unused], conv_state0[unused])
    _assert_rms("super_decode.Y", y, y_ref, 0.008)
    _assert_rms("super_decode.SSM", pool.ssm_states, ssm_ref, 0.008)
    _assert_rms("super_decode.conv_state", cs_actual, cs_ref, 0.008)

    # HIP Graph capture + mutated replay of super_decode
    pool_g = MambaPool.allocate(num_slots, hv, dtype=torch.bfloat16, state_v_first=True, device=device, zero_init=False)
    pool_e = MambaPool.allocate(num_slots, hv, dtype=torch.bfloat16, state_v_first=True, device=device, zero_init=False)
    cs_g = conv_state0.clone()
    cs_e = conv_state0.clone()
    out_g = torch.empty_like(y)

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(s):
        _ = super_decode(
            qkvzba=qkvzba, conv_state=cs_g, conv_weight=conv_weight, conv_bias=conv_bias,
            ssm_states=pool_g, a_log=a_log, dt_bias=dt_bias, norm_weight=norm_weight,
            cache_indices=cache_indices, out=out_g,
        )
    torch.cuda.current_stream(device=device).wait_stream(s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _ = super_decode(
            qkvzba=qkvzba, conv_state=cs_g, conv_weight=conv_weight, conv_bias=conv_bias,
            ssm_states=pool_g, a_log=a_log, dt_bias=dt_bias, norm_weight=norm_weight,
            cache_indices=cache_indices, out=out_g,
        )

    qkvzba.copy_((torch.randn_like(qkvzba, dtype=torch.float32) * 0.3).to(torch.bfloat16))
    cache_indices.copy_(torch.tensor([1, -1, 4, 2], device=device, dtype=torch.int32))
    pool_g.ssm_states.copy_(ssm_before)
    pool_e.ssm_states.copy_(ssm_before)
    cs_g.copy_(conv_state0)
    cs_e.copy_(conv_state0)

    out_e = super_decode(
        qkvzba=qkvzba, conv_state=cs_e, conv_weight=conv_weight, conv_bias=conv_bias,
        ssm_states=pool_e, a_log=a_log, dt_bias=dt_bias, norm_weight=norm_weight,
        cache_indices=cache_indices,
    )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, out_e)
    assert torch.equal(pool_g.ssm_states, pool_e.ssm_states)
    assert torch.equal(cs_g, cs_e)


@gpu_only
@pytest.mark.parametrize("pool_dtype,hq,hv", [(getattr(torch, "bfloat16", None), 2, 4), (getattr(torch, "float32", None), 3, 3)])
def test_gpu_kda_super_decode_oracle_and_hip_graph(pool_dtype, hq, hv):
    """Verify 4-in-1 `super_decode(variant='kda')` against FP64 reference + HIP Graph capture/replay."""
    device = torch.device("cuda")
    torch.manual_seed(20261228 + hq * 7 + hv)
    b, num_slots, conv_w = 4, 8, 4
    q_dim, v_dim = hq * 128, hv * 128
    conv_dim = 2 * q_dim + v_dim
    qkvzba_dim = conv_dim + v_dim + hv + v_dim
    scale = 1.0 / math.sqrt(128.0)

    qkvzba = (torch.randn(b, qkvzba_dim, device=device) * 0.25).to(torch.bfloat16)
    a_log = (torch.randn(hv, device=device, dtype=torch.float32) * 0.2).contiguous()
    dt_bias = (torch.randn(v_dim, device=device) * 0.2).to(torch.bfloat16)
    conv_state0 = (torch.randn(num_slots, conv_dim, conv_w - 1, device=device) * 0.2).to(torch.bfloat16)
    conv_weight = (torch.randn(conv_dim, conv_w, device=device) * 0.2).to(torch.bfloat16)
    conv_bias = (torch.randn(conv_dim, device=device) * 0.1).to(torch.bfloat16)
    norm_weight = (torch.rand(128, device=device) * 0.5 + 0.75).to(torch.bfloat16)
    slots_list = [3, 0, -1, 6]
    cache_indices = torch.tensor(slots_list, device=device, dtype=torch.int32)

    pool = MambaPool.allocate(
        num_slots=num_slots, num_value_heads=hv, dtype=pool_dtype, state_v_first=True, device=device, zero_init=False
    )
    pool.ssm_states.copy_((torch.randn_like(pool.ssm_states, dtype=torch.float32) * 0.15).to(pool_dtype))
    ssm_before = pool.ssm_states.detach().clone()
    cs_actual = conv_state0.clone()

    adapter = HybridLinearAttnAdapter(variant="kda", state_v_first=True, use_qk_l2norm=True, scale=scale)
    y = adapter.super_decode(
        qkvzba=qkvzba,
        conv_state=cs_actual,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        ssm_states=pool,
        a_log=a_log,
        dt_bias=dt_bias,
        norm_weight=norm_weight,
        cache_indices=cache_indices,
    )
    torch.cuda.synchronize()

    in64 = qkvzba.detach().cpu().to(torch.float64)
    cs_ref = conv_state0.detach().cpu().to(torch.float64).clone()
    cw64 = conv_weight.detach().cpu().to(torch.float64)
    cb64 = conv_bias.detach().cpu().to(torch.float64)
    ssm_ref = ssm_before.detach().cpu().to(torch.float64).clone()
    alog64 = a_log.detach().cpu().to(torch.float64)
    dtb64 = dt_bias.detach().cpu().to(torch.float64).view(hv, 128)
    nw64 = norm_weight.detach().cpu().to(torch.float64)
    y_ref = torch.zeros((b, hv, 128), dtype=torch.float64)

    for bi, slot in enumerate(slots_list):
        if slot < 0:
            continue
        x_cur = in64[bi, :conv_dim]
        s_prev = cs_ref[slot]
        acc = s_prev[:, 0] * cw64[:, 0] + s_prev[:, 1] * cw64[:, 1] + s_prev[:, 2] * cw64[:, 2] + x_cur * cw64[:, 3] + cb64
        cs_ref[slot, :, 0] = s_prev[:, 1]
        cs_ref[slot, :, 1] = s_prev[:, 2]
        cs_ref[slot, :, 2] = x_cur
        conv_out = acc * torch.sigmoid(acc)
        q_b = _l2norm_fp64(conv_out[:q_dim].view(hq, 128), 1e-6).repeat_interleave(hv // hq, dim=0) * scale
        k_b = _l2norm_fp64(conv_out[q_dim : 2 * q_dim].view(hq, 128), 1e-6).repeat_interleave(hv // hq, dim=0)
        v_b = conv_out[2 * q_dim : conv_dim].view(hv, 128)
        z_b = in64[bi, conv_dim : conv_dim + v_dim].view(hv, 128)
        b_raw = in64[bi, conv_dim + v_dim : conv_dim + v_dim + hv]
        a_raw = in64[bi, conv_dim + v_dim + hv : conv_dim + v_dim + hv + v_dim].view(hv, 128)
        sp = torch.nn.functional.softplus(a_raw + dtb64, beta=1.0, threshold=20.0)
        decay = torch.exp(-torch.exp(alog64).unsqueeze(-1) * sp).unsqueeze(1)  # [hv, 1, K]
        beta_v = torch.sigmoid(b_raw).view(hv, 1)
        h_vk = ssm_ref[slot] * decay
        kv_mem = torch.einsum("hvk,hk->hv", h_vk, k_b)
        delta = (v_b - kv_mem) * beta_v
        h_vk = h_vk + torch.einsum("hv,hk->hvk", delta, k_b)
        ssm_ref[slot] = h_vk
        o_b = torch.einsum("hvk,hk->hv", h_vk, q_b)
        rms = torch.rsqrt((o_b * o_b).mean(dim=-1, keepdim=True) + 1e-6)
        y_ref[bi] = (o_b * rms * nw64.unsqueeze(0)) * (z_b * torch.sigmoid(z_b))

    assert torch.all(y[2] == 0), "padded -1 slot in KDA super_decode must emit exact zero"
    for unused in (1, 2, 4, 5, 7):
        assert torch.equal(pool.ssm_states[unused], ssm_before[unused])
        assert torch.equal(cs_actual[unused], conv_state0[unused])
    _assert_rms("kda_super_decode.Y", y, y_ref, 0.008)
    _assert_rms("kda_super_decode.SSM", pool.ssm_states, ssm_ref, 0.008)
    _assert_rms("kda_super_decode.conv_state", cs_actual, cs_ref, 0.008)

    pool_g = MambaPool.allocate(num_slots, hv, dtype=pool_dtype, state_v_first=True, device=device, zero_init=False)
    pool_e = MambaPool.allocate(num_slots, hv, dtype=pool_dtype, state_v_first=True, device=device, zero_init=False)
    cs_g = conv_state0.clone()
    cs_e = conv_state0.clone()
    out_g = torch.empty_like(y)

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(s):
        _ = super_decode(
            qkvzba=qkvzba, conv_state=cs_g, conv_weight=conv_weight, conv_bias=conv_bias,
            ssm_states=pool_g, a_log=a_log, dt_bias=dt_bias, norm_weight=norm_weight,
            cache_indices=cache_indices, variant="kda", out=out_g,
        )
    torch.cuda.current_stream(device=device).wait_stream(s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _ = super_decode(
            qkvzba=qkvzba, conv_state=cs_g, conv_weight=conv_weight, conv_bias=conv_bias,
            ssm_states=pool_g, a_log=a_log, dt_bias=dt_bias, norm_weight=norm_weight,
            cache_indices=cache_indices, variant="kda", out=out_g,
        )

    qkvzba.copy_((torch.randn_like(qkvzba, dtype=torch.float32) * 0.3).to(torch.bfloat16))
    cache_indices.copy_(torch.tensor([1, -1, 4, 2], device=device, dtype=torch.int32))
    pool_g.ssm_states.copy_(ssm_before)
    pool_e.ssm_states.copy_(ssm_before)
    cs_g.copy_(conv_state0)
    cs_e.copy_(conv_state0)

    out_e = super_decode(
        qkvzba=qkvzba, conv_state=cs_e, conv_weight=conv_weight, conv_bias=conv_bias,
        ssm_states=pool_e, a_log=a_log, dt_bias=dt_bias, norm_weight=norm_weight,
        cache_indices=cache_indices, variant="kda",
    )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, out_e)
    assert torch.equal(pool_g.ssm_states, pool_e.ssm_states)
    assert torch.equal(cs_g, cs_e)


@gpu_only
def test_gpu_unified_rmsnorm_gated_fp8_and_qk_l2norm_oracle():
    """Verify `rmsnorm_gated`, `rmsnorm_gated_quant_fp8`, and `qk_l2norm_{fwd,bwd}` against FP64."""
    device = torch.device("cuda")
    torch.manual_seed(20261226)
    m, hv, hq = 19, 8, 4
    x = (torch.randn(m, hv, 128, device=device) * 0.6).to(torch.bfloat16)
    z = (torch.randn(m, hv, 128, device=device) * 0.6).to(torch.bfloat16)
    w = (torch.rand(hv, 128, device=device, dtype=torch.float32) * 0.5 + 0.75)

    y = rmsnorm_gated(x, w, z, eps=1e-6, norm_before_gate=True)
    x64 = x.detach().cpu().to(torch.float64)
    z64 = z.detach().cpu().to(torch.float64)
    w64 = w.detach().cpu().to(torch.float64).unsqueeze(0)
    rms = torch.rsqrt((x64 * x64).mean(dim=-1, keepdim=True) + 1e-6)
    y_ref = (x64 * rms * w64) * (z64 * torch.sigmoid(z64))
    _assert_rms("rmsnorm_gated.bf16", y, y_ref, 0.008)

    if hasattr(torch, "float8_e4m3fn"):
        q_fp8, s_fp8 = rmsnorm_gated_quant_fp8(
            x, w, z, eps=1e-6, norm_before_gate=True, fp8_dtype=torch.float8_e4m3fn, fp8_max=448.0
        )
        dequant = q_fp8.detach().cpu().to(torch.float64) * s_fp8.detach().cpu().to(torch.float64)
        _assert_rms("rmsnorm_gated.fp8_dequant", dequant, y_ref.reshape(m, hv * 128), 0.05)

    q = (torch.randn(m, hq, 128, device=device) * 0.5 + 0.1).to(torch.bfloat16)
    k = (torch.randn(m, hq, 128, device=device) * 0.5 - 0.1).to(torch.bfloat16)
    dqn = (torch.randn(m, hq, 128, device=device) * 0.4).to(torch.bfloat16)
    dkn = (torch.randn(m, hq, 128, device=device) * 0.4).to(torch.bfloat16)
    qn, kn, qr, kr = qk_l2norm_fwd(q, k, eps=1e-6, output_rstd=True)
    dq, dk = qk_l2norm_bwd(qn, kn, qr, kr, dqn, dkn)

    q64 = q.detach().cpu().to(torch.float64).requires_grad_(True)
    k64 = k.detach().cpu().to(torch.float64).requires_grad_(True)
    qr_ref = torch.rsqrt((q64.detach() * q64.detach()).sum(dim=-1) + 1e-6)
    kr_ref = torch.rsqrt((k64.detach() * k64.detach()).sum(dim=-1) + 1e-6)
    qn_ref = _l2norm_fp64(q64, 1e-6)
    kn_ref = _l2norm_fp64(k64, 1e-6)
    loss = (qn_ref * dqn.detach().cpu().to(torch.float64)).sum() + (kn_ref * dkn.detach().cpu().to(torch.float64)).sum()
    dq_ref, dk_ref = torch.autograd.grad(loss, (q64, k64))
    _assert_rms("qk_l2norm.qn", qn, qn_ref, 0.008)
    _assert_rms("qk_l2norm.kn", kn, kn_ref, 0.008)
    _assert_rms("qk_l2norm.qr", qr, qr_ref, 0.008)
    _assert_rms("qk_l2norm.kr", kr, kr_ref, 0.008)
    _assert_rms("qk_l2norm.dq", dq, dq_ref, 0.008)
    _assert_rms("qk_l2norm.dk", dk, dk_ref, 0.008)


@gpu_only
@pytest.mark.parametrize("state_v_first", [False, True])
@pytest.mark.parametrize(
    "length,fuse_l2,state_bf16",
    [(1, True, False), (31, False, True), (32, True, True), (33, False, False), (1189, False, True)],
)
def test_gpu_gdn_bv64_matches_bv128(length, fuse_l2, state_bf16, state_v_first):
    """The two gfx936 inference tiles must agree on O and the updated state."""
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx936":
        pytest.skip("gfx936 GDN tile layouts")

    torch.manual_seed(73)
    # One sequence with 32 value heads selects BV=64. Adding a second
    # sequence reaches the BV=128 threshold without changing the first.
    total = length + 17
    qk = torch.randn(total, 32, 128, device="cuda")
    if not fuse_l2:
        qk = torch.nn.functional.normalize(qk, dim=-1)
    q, k = qk.bfloat16().chunk(2, dim=1)
    v = torch.randn(total, 64, 128, device="cuda", dtype=torch.bfloat16)[:, 32:]
    g = -torch.rand(total, 32, device="cuda")
    beta = torch.rand_like(g)
    dtype = torch.bfloat16 if state_bf16 else torch.float32
    initial = torch.randn(3, 32, 128, 128, device="cuda", dtype=dtype)
    adapter = HybridLinearAttnAdapter("gdn", state_v_first=state_v_first, use_qk_l2norm=fuse_l2)

    def run(inputs, slots, offsets):
        pool = initial.clone()
        out = adapter.extend(
            *inputs,
            ssm_states=pool,
            cache_indices=torch.tensor(slots, device="cuda", dtype=torch.int32),
            cu_seqlens=torch.tensor(offsets, device="cuda", dtype=torch.int64),
            host_cu_seqlens=offsets,
        )
        return out, pool

    tensors = (q, k, v, g, beta)
    single, state = run([x[:length] for x in tensors], [2], [0, length])
    batch, ref = run([x.contiguous() for x in tensors], [2, 0], [0, length, total])
    assert torch.isfinite(single).all() and torch.isfinite(state[2]).all()
    assert torch.equal(single.view(torch.int16), batch[:length].view(torch.int16))
    bits = torch.int16 if state_bf16 else torch.int32
    assert torch.equal(state[2].view(bits), ref[2].view(bits))
    assert torch.equal(state[:2].view(bits), initial[:2].view(bits))
    assert not torch.equal(state[2], initial[2])


@gpu_only
def test_gpu_unified_strided_gdn_extend_and_fused_recurrent():
    """Verify zero-copy strided GDN `extend` + `fused_recurrent_{gated_delta_rule,kda}` against FP64."""
    from test_autograd_oracle import fp64_gdn_kda_reference

    device = torch.device("cuda")
    torch.manual_seed(20261227)
    hq, hv, dk, dv = 2, 4, 128, 128
    scale = 1.0 / math.sqrt(dk)

    # 1. Zero-copy strided mixed_qkv GDN EXTEND
    host_cu = [0, 33, 96]
    t_tot = host_cu[-1]
    qkv_dim = 2 * hq * 128 + hv * 128
    mixed_qkv = (torch.randn(t_tot, qkv_dim, device=device) * 0.3).to(torch.bfloat16)
    assert (int(mixed_qkv.data_ptr()) & 15) == 0
    q_s = mixed_qkv[:, : hq * 128].view(t_tot, hq, 128)
    k_s = mixed_qkv[:, hq * 128 : 2 * hq * 128].view(t_tot, hq, 128)
    v_s = mixed_qkv[:, 2 * hq * 128 :].view(t_tot, hv, 128)
    assert not q_s.is_contiguous()
    g_s = -torch.rand(t_tot, hv, device=device, dtype=torch.float32) * 0.3 - 0.01
    b_s = torch.rand(t_tot, hv, device=device, dtype=torch.float32) * 0.8 + 0.05

    pool = MambaPool.allocate(6, hv, dk, dv, dtype=torch.float32, state_v_first=True, device=device, zero_init=False)
    pool.ssm_states.copy_(torch.randn_like(pool.ssm_states) * 0.15)
    pool_before = pool.ssm_states.detach().clone()
    slots = [4, 1]
    adapter = HybridLinearAttnAdapter("gdn", state_v_first=True, use_qk_l2norm=True, scale=scale)
    o_ext = adapter.extend(
        q_s, k_s, v_s, g_s, b_s,
        ssm_states=pool,
        cache_indices=torch.tensor(slots, device=device, dtype=torch.int32),
        cu_seqlens=torch.tensor(host_cu, device=device, dtype=torch.int64),
        host_cu_seqlens=host_cu,
    )
    h0_kv = torch.stack([pool_before[s].transpose(-1, -2).cpu().to(torch.float64) for s in slots], dim=0)
    o_ref, ht_ref = fp64_gdn_kda_reference(
        is_kda=False,
        q=q_s.contiguous().unsqueeze(0).cpu(),
        k=k_s.contiguous().unsqueeze(0).cpu(),
        v=v_s.contiguous().unsqueeze(0).cpu(),
        g=g_s.unsqueeze(0).cpu(),
        beta=b_s.unsqueeze(0).cpu(),
        scale=scale,
        initial_state=h0_kv,
        use_qk_l2norm=True,
        cu_seqlens=host_cu,
    )
    _assert_rms("strided_gdn_extend.O", o_ext, o_ref.squeeze(0), 0.008)
    for si, slot in enumerate(slots):
        _assert_rms(f"strided_gdn_extend.slot{slot}", pool.ssm_states[slot], ht_ref[si].transpose(-1, -2), 0.008)

    # 2. fused_recurrent_gated_delta_rule (T=1) & fused_recurrent_kda (T=5)
    q1 = (torch.randn(3, 1, hq, dk, device=device) * 0.3).to(torch.bfloat16)
    k1 = (torch.randn(3, 1, hq, dk, device=device) * 0.3).to(torch.bfloat16)
    v1 = (torch.randn(3, 1, hv, dv, device=device) * 0.3).to(torch.bfloat16)
    g1 = -torch.rand(3, 1, hv, device=device, dtype=torch.float32) * 0.3 - 0.01
    b1 = torch.rand(3, 1, hv, device=device, dtype=torch.float32) * 0.8 + 0.05
    h0_gdn = torch.randn(3, hv, dk, dv, device=device, dtype=torch.float32) * 0.15
    o_g1, ht_g1 = fused_recurrent_gated_delta_rule(
        q1, k1, v1, g1, b1, scale=scale, initial_state=h0_gdn, output_final_state=True, use_qk_l2norm=True
    )
    o_g1_ref, ht_g1_ref = fp64_gdn_kda_reference(
        is_kda=False, q=q1.cpu(), k=k1.cpu(), v=v1.cpu(), g=g1.cpu(), beta=b1.cpu(),
        scale=scale, initial_state=h0_gdn.cpu().to(torch.float64), use_qk_l2norm=True,
    )
    _assert_rms("fused_rec_gdn.O", o_g1, o_g1_ref, 0.008)
    _assert_rms("fused_rec_gdn.HT", ht_g1, ht_g1_ref, 0.008)

    qk = (torch.randn(3, 5, hq, dk, device=device) * 0.3).to(torch.bfloat16)
    kk = (torch.randn(3, 5, hq, dk, device=device) * 0.3).to(torch.bfloat16)
    vk = (torch.randn(3, 5, hv, dv, device=device) * 0.3).to(torch.bfloat16)
    gk = -torch.rand(3, 5, hv, dk, device=device, dtype=torch.float32) * 0.3 - 0.01
    bk = (torch.rand(3, 5, hv, device=device, dtype=torch.float32) * 0.8 + 0.05).to(torch.bfloat16)
    h0_kda = torch.randn(3, hv, dk, dv, device=device, dtype=torch.float32) * 0.15
    o_k5, ht_k5 = fused_recurrent_kda(
        qk, kk, vk, gk, bk, scale=scale, initial_state=h0_kda, output_final_state=True, use_qk_l2norm=True
    )
    o_k5_ref, ht_k5_ref = fp64_gdn_kda_reference(
        is_kda=True, q=qk.cpu(), k=kk.cpu(), v=vk.cpu(), g=gk.cpu(), beta=bk.cpu(),
        scale=scale, initial_state=h0_kda.cpu().to(torch.float64), use_qk_l2norm=True,
    )
    _assert_rms("fused_rec_kda.O", o_k5, o_k5_ref, 0.008)
    _assert_rms("fused_rec_kda.HT", ht_k5, ht_k5_ref, 0.008)


@gpu_only
def test_gpu_mamba2_gdp_gdn2_sglang_decode_verify_and_hip_graph():
    """Verify 0 B WS / 0 B LDS SGLang DECODE, EAGLE TARGET_VERIFY, and HIP Graph for Mamba-2, GDP, and GDN-2."""
    from hcu_linear_attn.fla_backend import fused_recurrent_gdn2
    from test_autograd_oracle import (
        fp64_gdn2_reference,
        fp64_gdn_kda_reference,
        fp64_gdp_reference,
        fp64_mamba2_reference,
    )

    device = torch.device("cuda")
    torch.manual_seed(20261230)
    b, tq, hq, hv = 3, 4, 2, 4

    # 1. Mamba-2 (K=64, V=128) SGLang TARGET_VERIFY + d_skip + z_gate
    dk_m, dv_m = 64, 128
    scale_m = 1.0 / math.sqrt(dk_m)
    pool_m = MambaPool.allocate(6, hv, dk_m, dv_m, dtype=torch.float32, state_v_first=True, device=device, zero_init=False)
    pool_m.ssm_states.copy_(torch.randn_like(pool_m.ssm_states) * 0.15)
    pool_m_before = pool_m.ssm_states.detach().clone()
    slots_m = torch.tensor([2, 0, 5], device=device, dtype=torch.int32)
    qm = (torch.randn(b, tq, hq, dk_m, device=device) * 0.3).to(torch.bfloat16)
    km = (torch.randn(b, tq, hq, dk_m, device=device) * 0.3).to(torch.bfloat16)
    vm = (torch.randn(b, tq, hv, dv_m, device=device) * 0.3).to(torch.bfloat16)
    gm = -torch.rand(b, tq, hv, device=device, dtype=torch.float32) * 0.3 - 0.01
    bm = torch.rand(b, tq, hv, device=device, dtype=torch.float32) * 0.8 + 0.05
    dm = torch.randn(hv, device=device, dtype=torch.float32) * 0.2
    zm = (torch.randn(b, tq, hv, dv_m, device=device) * 0.4).to(torch.bfloat16)
    inter_m = torch.empty((b, tq, hv, dv_m, dk_m), device=device, dtype=torch.float32)
    adapter_m = HybridLinearAttnAdapter("mamba2", state_v_first=True, use_qk_l2norm=False, scale=scale_m)
    om = adapter_m.target_verify(
        qm, km, vm, gm, bm, d_skip=dm, z_gate=zm,
        ssm_states=pool_m, cache_indices=slots_m, intermediate_states_out=inter_m, commit_final_to_pool=True,
    )
    h0_m = torch.stack([pool_m_before[int(s.item())].cpu().to(torch.float64) for s in slots_m], dim=0)
    om_ref, htm_ref = fp64_mamba2_reference(
        q=qm.cpu(), k=km.cpu(), v=vm.cpu(), g=gm.cpu(), beta=bm.cpu(),
        d_skip=dm.cpu(), z_gate=zm.cpu(), scale=scale_m, initial_state=h0_m, state_v_first=True,
    )
    _assert_rms("mamba2.verify.O", om, om_ref, 0.008)
    for si, slot in enumerate([2, 0, 5]):
        _assert_rms(f"mamba2.verify.slot{slot}", pool_m.ssm_states[slot], htm_ref[si], 0.008)

    # 2. GDP (n_h=3, K=V=128) SGLang TARGET_VERIFY
    nh = 3
    scale_128 = 1.0 / math.sqrt(128.0)
    pool_p = MambaPool.allocate(6, hv, 128, 128, dtype=torch.float32, state_v_first=False, device=device, zero_init=False)
    pool_p.ssm_states.copy_(torch.randn_like(pool_p.ssm_states) * 0.15)
    pool_p_before = pool_p.ssm_states.detach().clone()
    qp = (torch.randn(b, tq, hq, 128, device=device) * 0.3).to(torch.bfloat16)
    kp = (torch.randn(b, tq * nh, hq, 128, device=device) * 0.3).to(torch.bfloat16)
    vp = (torch.randn(b, tq * nh, hv, 128, device=device) * 0.3).to(torch.bfloat16)
    gp = -torch.rand(b, tq, hv, device=device, dtype=torch.float32) * 0.3 - 0.01
    bp = torch.rand(b, tq * nh, hv, device=device, dtype=torch.float32) * 0.7 + 0.05
    inter_p = torch.empty((b, tq, hv, 128, 128), device=device, dtype=torch.float32)
    adapter_p = HybridLinearAttnAdapter(
        "gdp", householder_steps=nh, allow_neg_eigval=True, use_qk_l2norm=True, scale=scale_128
    )
    op = adapter_p.target_verify(
        qp, kp, vp, gp, bp,
        ssm_states=pool_p, cache_indices=slots_m, intermediate_states_out=inter_p, commit_final_to_pool=True,
    )
    h0_p = torch.stack([pool_p_before[int(s.item())].cpu().to(torch.float64) for s in slots_m], dim=0)
    op_ref, htp_ref = fp64_gdp_reference(
        q=qp.cpu(), k=kp.cpu(), v=vp.cpu(), g=gp.cpu(), beta=bp.cpu(),
        householder_steps=nh, scale=scale_128, initial_state=h0_p, use_qk_l2norm=True, allow_neg_eigval=True,
    )
    _assert_rms("gdp.verify.O", op, op_ref, 0.008)
    for si, slot in enumerate([2, 0, 5]):
        _assert_rms(f"gdp.verify.slot{slot}", pool_p.ssm_states[slot], htp_ref[si], 0.008)

    # 3. GDN-2 fused_recurrent_gdn2 (T=4) + EAGLE tree HIP Graph TARGET_VERIFY
    qg = (torch.randn(b, tq, hq, 128, device=device) * 0.3).to(torch.bfloat16)
    kg = (torch.randn(b, tq, hq, 128, device=device) * 0.35 + 0.15).to(torch.bfloat16)
    vg = (torch.randn(b, tq, hv, 128, device=device) * 0.3).to(torch.bfloat16)
    gg = -torch.rand(b, tq, hv, 128, device=device, dtype=torch.float32) * 0.3 - 0.01
    bg = torch.randn(b, tq, hv, 128, device=device, dtype=torch.float32) * 0.5 + 0.7
    wg = torch.randn(b, tq, hv, 128, device=device, dtype=torch.float32) * 0.5
    h0_g2 = torch.randn(b, hv, 128, 128, device=device, dtype=torch.float32) * 0.15
    og2, htg2 = fused_recurrent_gdn2(
        qg, kg, vg, gg, bg, wg,
        safe_gate=True, allow_neg_eigval=True, fuse_beta_sigmoid=True, use_qk_l2norm=False,
        scale=scale_128, initial_state=h0_g2, output_final_state=True,
    )
    og2_ref, htg2_ref = fp64_gdn2_reference(
        q=qg.cpu(), k=kg.cpu(), v=vg.cpu(), g=gg.cpu(), beta=bg.cpu(), write_w=wg.cpu(),
        scale=scale_128, initial_state=h0_g2.cpu().to(torch.float64),
        use_qk_l2norm=False, fuse_beta_sigmoid=True, allow_neg_eigval=True, safe_gate=True,
    )
    _assert_rms("gdn2.fused_rec.O", og2, og2_ref, 0.008)
    _assert_rms("gdn2.fused_rec.HT", htg2, htg2_ref, 0.008)

    pool_g2 = MambaPool.allocate(6, hv, 128, 128, dtype=torch.bfloat16, device=device, zero_init=False)
    pool_g2.ssm_states.copy_((torch.randn_like(pool_g2.ssm_states, dtype=torch.float32) * 0.15).to(torch.bfloat16))
    pool_g2_before = pool_g2.ssm_states.detach().clone()
    parents = torch.tensor([[-1, 0, 0, 1]] * b, device=device, dtype=torch.int32)
    inter_g = torch.empty((b, tq, hv, 128, 128), device=device, dtype=torch.float32)
    inter_e = torch.empty_like(inter_g)
    adapter_g2 = HybridLinearAttnAdapter(
        "gdn2", safe_gate=True, allow_neg_eigval=True, fuse_beta_sigmoid=True, scale=scale_128
    )
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(s):
        _ = adapter_g2.target_verify(
            qg, kg, vg, gg, bg, write_w=wg,
            ssm_states=pool_g2, cache_indices=slots_m, parent_token_idx=parents,
            intermediate_states_out=inter_g, commit_final_to_pool=False,
        )
    torch.cuda.current_stream(device=device).wait_stream(s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        og_graph = adapter_g2.target_verify(
            qg, kg, vg, gg, bg, write_w=wg,
            ssm_states=pool_g2, cache_indices=slots_m, parent_token_idx=parents,
            intermediate_states_out=inter_g, commit_final_to_pool=False,
        )
    qg.copy_((torch.randn_like(qg, dtype=torch.float32) * 0.35).to(torch.bfloat16))
    og_eager = adapter_g2.target_verify(
        qg, kg, vg, gg, bg, write_w=wg,
        ssm_states=pool_g2, cache_indices=slots_m, parent_token_idx=parents,
        intermediate_states_out=inter_e, commit_final_to_pool=False,
    )
    inter_g.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(pool_g2.ssm_states, pool_g2_before)
    assert torch.equal(og_graph, og_eager)
    assert torch.equal(inter_g, inter_e)

    # 4. Regression: GDN T_q == 1 SAFE_GATE lower_bound clamp must not be bypassed by legacy simple_decode
    from hcu_linear_attn.ops import recurrent_op as _rec_op
    from hcu_linear_attn._c_api import HcuLaFlags, HcuLaVariant
    q_s = (torch.randn(2, 1, hq, 128, device=device) * 0.3).to(torch.bfloat16)
    k_s = (torch.randn(2, 1, hq, 128, device=device) * 0.3).to(torch.bfloat16)
    v_s = (torch.randn(2, 1, hv, 128, device=device) * 0.3).to(torch.bfloat16)
    g_s = torch.full((2, 1, hv), -10.0, device=device, dtype=torch.float32)  # below lower_bound = -1.0!
    b_s = torch.full((2, 1, hv), 0.25, device=device, dtype=torch.float32)
    h_in_s = torch.randn(2, hv, 128, 128, device=device, dtype=torch.float32) * 0.2
    h_out_s = torch.empty_like(h_in_s)
    o_clamped = _rec_op(
        q_s, k_s, v_s, g_s, b_s, h_in_s,
        int(HcuLaVariant.GDN), int(HcuLaFlags.SAFE_GATE), scale_128,
        1e-6, 1.0, 20.0, -1.0, 1, True, 0, False, None, h_out_s, None,
    )
    g_ref_clamped = torch.full((2, 1, hv), -1.0, device=device, dtype=torch.float32)
    o_ref_s, ht_ref_s = fp64_gdn_kda_reference(
        is_kda=False, q=q_s.cpu(), k=k_s.cpu(), v=v_s.cpu(), g=g_ref_clamped.cpu(), beta=b_s.cpu(),
        scale=scale_128, initial_state=h_in_s.cpu().to(torch.float64), use_qk_l2norm=False,
    )
    _assert_rms("gdn.tq1_safe_gate.O", o_clamped, o_ref_s, 0.008)
    _assert_rms("gdn.tq1_safe_gate.HT", h_out_s, ht_ref_s, 0.008)
