# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch `torch.library.custom_op` wrappers for `hcu-linear-attention` (`gfx936`/`gfx938`).

Design invariants:
- Zero Torch C++ extension dependency (dispatches directly to `libhcu_linear_attn.so` via `_c_api.py`).
- Zero implicit `hipMalloc` or stream synchronization inside operators: workspace bytes are queried
  from the C11 ABI and allocated explicitly as PyTorch tensors passed to `*_bind_workspace`.
- `HCU_LA_CKPT_NONE_RECOMPUTE` (`I3`, `0 B` saved cross-layer factor buffers) is enforced by default,
  with full support for `CKPT_FACTORS_ONLY` and `CKPT_FULL_WITH_H`.
- Full `torch.compile`, `FakeTensor` (`register_fake`), and PyTorch Autograd (`register_autograd`)
  support across all 5 variants (`GDN`, `KDA`, `MAMBA2`, `GDP`, `GDN2`).
"""
from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

from ._c_api import (
    HCU_LA_CHUNK_SIZE,
    HCU_LA_MAX_VERIFY_TOKENS,
    HcuLaCkptMode,
    HcuLaFlags,
    HcuLaGateFusion,
    HcuLaSuperDecodeFlags,
    HcuLaSuperDecodeParams,
    HcuLaVariant,
    current_hip_stream,
    get_library,
    make_host_i64_array,
    resolve_variant,
)

_LOG2E: float = 1.0 / math.log(2.0)


def _tensor_ptr(t: Optional[Tensor]) -> int:
    if t is None or t.numel() == 0:
        return 0
    return int(t.data_ptr())


def _is_stream_capturing() -> bool:
    return bool(torch.cuda.is_available() and torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing())


def _ensure_contig(t: Optional[Tensor], dtype: Optional[torch.dtype] = None) -> Optional[Tensor]:
    if t is None:
        return None
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype=dtype)
    if not t.is_contiguous():
        t = t.contiguous()
    return t


def _ensure_has_init_u8(t: Optional[Tensor]) -> Optional[Tensor]:
    """Keep `bool`/`uint8` zero-copy (1 B/elem, matches C `uint8_t*`); convert integer masks to `uint8`."""
    if t is None:
        return None
    if t.dtype in (torch.uint8, torch.bool):
        return t if t.is_contiguous() else t.contiguous()
    return t.to(dtype=torch.uint8).contiguous()


def _resolve_dqkv_is_fp32(variant: int, dqkv_is_fp32: int) -> int:
    if dqkv_is_fp32 >= 0:
        return 1 if dqkv_is_fp32 != 0 else 0
    if variant in (int(HcuLaVariant.KDA), int(HcuLaVariant.GDN2)):
        return 1
    return 0


def _variant_chunk_tokens(variant: int, householder_steps: int) -> int:
    nh = max(1, int(householder_steps))
    if variant == int(HcuLaVariant.GDP):
        return HCU_LA_CHUNK_SIZE // nh
    return HCU_LA_CHUNK_SIZE


def derive_total_chunks(
    variant: int,
    batch_size: int,
    num_tokens: int,
    num_sequences: int,
    householder_steps: int,
    is_varlen: bool,
    total_chunks: int = 0,
    host_cu_seqlens: Optional[Sequence[int]] = None,
) -> int:
    if total_chunks > 0:
        return int(total_chunks)
    if num_tokens <= 0:
        return 0
    c_q = _variant_chunk_tokens(variant, householder_steps)
    if not is_varlen:
        per_seq = num_tokens // batch_size
        return batch_size * ((per_seq + c_q - 1) // c_q)
    if host_cu_seqlens is not None and len(host_cu_seqlens) == num_sequences + 1:
        acc = 0
        for s in range(num_sequences):
            length = int(host_cu_seqlens[s + 1]) - int(host_cu_seqlens[s])
            if length > 0:
                acc += (length + c_q - 1) // c_q
        return acc
    return (num_tokens + c_q - 1) // c_q + num_sequences


def _resolve_varlen_metadata(
    lib: Any,
    variant: int,
    is_varlen: bool,
    batch_size: int,
    num_tokens: int,
    num_sequences: int,
    householder_steps: int,
    total_chunks: int,
    cu_seqlens: Optional[Tensor],
    chunk_offsets: Optional[Tensor],
    host_cu_seqlens: Optional[Sequence[int]],
    device: torch.device,
) -> Tuple[int, int, Optional[Tensor], Optional[Tensor], Optional[List[int]], Optional[Any], int]:
    """Resolve `num_sequences`, `total_chunks`, device `cu_seqlens`/`chunk_offsets`, and pinned host copy."""
    if not is_varlen:
        eff_nseq = batch_size
        eff_chunks = derive_total_chunks(
            variant, batch_size, num_tokens, eff_nseq, householder_steps, False, total_chunks
        )
        return eff_nseq, eff_chunks, None, None, None, None, 0

    if cu_seqlens is None:
        raise ValueError("is_varlen=True requires `cu_seqlens` tensor")
    cu_seqlens_c = _ensure_contig(cu_seqlens, torch.int64)
    assert cu_seqlens_c is not None
    eff_nseq = num_sequences if num_sequences > 0 else int(cu_seqlens_c.numel()) - 1

    eff_host_cu: Optional[List[int]] = None
    if host_cu_seqlens is not None:
        eff_host_cu = [int(x) for x in host_cu_seqlens]
    elif cu_seqlens_c.device.type == "cpu":
        eff_host_cu = [int(x) for x in cu_seqlens_c.tolist()]
    elif not _is_stream_capturing():
        eff_host_cu = [int(x) for x in cu_seqlens_c.detach().cpu().tolist()]

    chunk_offsets_c = _ensure_contig(chunk_offsets, torch.int64) if chunk_offsets is not None else None
    eff_chunks = int(total_chunks)

    host_cu_ref = None
    host_cu_addr = 0
    if eff_host_cu is not None:
        host_cu_ref, host_cu_addr = make_host_i64_array(eff_host_cu)
        c_q = _variant_chunk_tokens(variant, householder_steps)
        if chunk_offsets_c is None or eff_chunks <= 0:
            co_tuple, derived_chunks = lib.prepare_varlen_chunk_offsets(eff_host_cu, num_tokens, chunk_size=c_q)
            if eff_chunks <= 0:
                eff_chunks = derived_chunks
            if chunk_offsets_c is None:
                chunk_offsets_c = torch.tensor(co_tuple, dtype=torch.int64, device=device)
    else:
        if eff_chunks <= 0:
            eff_chunks = derive_total_chunks(
                variant, batch_size, num_tokens, eff_nseq, householder_steps, True, 0, None
            )

    if cu_seqlens_c.device != device:
        cu_seqlens_c = cu_seqlens_c.to(device=device, non_blocking=True)

    return eff_nseq, eff_chunks, cu_seqlens_c, chunk_offsets_c, eff_host_cu, host_cu_ref, host_cu_addr


def _extract_state_slot_stride(state: Optional[Tensor], hv: int, dk: int, dv: int) -> Tuple[Optional[Tensor], int, int]:
    """Preserve zero-copy paged slot stride when inner `(Hv, K, V)` is contiguous and stride is even."""
    if state is None:
        return None, 0, 0
    if state.ndim != 4:
        raise ValueError(f"Expected 4D state tensor [num_slots, Hv, K/V, V/K], got shape={tuple(state.shape)}")
    num_slots = int(state.shape[0])
    min_slot_elems = hv * dk * dv
    s0, s1, s2, s3 = state.stride()
    inner_contig = (
        s3 == 1
        and s2 == int(state.shape[3])
        and s1 == int(state.shape[2]) * int(state.shape[3])
    )
    if inner_contig and s0 >= min_slot_elems and (s0 % 2 == 0):
        slot_stride = 0 if s0 == min_slot_elems else int(s0)
        return state, slot_stride, num_slots
    state_c = state.contiguous()
    return state_c, 0, num_slots


def _extract_row_stride_qkv(t: Tensor, b: int, tq: int, heads: int, dim: int) -> Tuple[Tensor, int]:
    """Preserve zero-copy strided Q/K/V sliced from a fused QKV projection when valid."""
    if t.dtype != torch.bfloat16:
        t = t.to(dtype=torch.bfloat16)
    if t.ndim != 4:
        raise ValueError(f"Expected 4D [B, T_q, H, D] tensor, got shape={tuple(t.shape)}")
    min_stride = heads * dim
    s0, s1, s2, s3 = t.stride()
    inner_contig = (s3 == 1 and s2 == dim)
    batch_aligned = (b == 1) or (tq == 1 and s0 >= min_stride) or (s0 == tq * s1)
    row_stride = s0 if (tq == 1 and b > 1) else s1
    if inner_contig and batch_aligned and row_stride >= min_stride and (row_stride % 2 == 0):
        return t, (0 if row_stride == min_stride else int(row_stride))
    t_c = t.contiguous()
    return t_c, 0


def _extract_prefill_strided_qkv(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    variant: int,
    ckpt_mode: int,
    flags: int,
) -> Tuple[Tensor, Tensor, Tensor, int, int, int]:
    """Preserve zero-copy 16B-aligned strided [1, T, H, 128] mixed_qkv views on GDN inference."""
    if (
        variant == int(HcuLaVariant.GDN)
        and ckpt_mode == int(HcuLaCkptMode.NONE_RECOMPUTE)
        and (int(flags) & int(HcuLaFlags.LITERAL_ZERO_SCALE)) == 0
        and q.ndim == 4
        and k.ndim == 4
        and v.ndim == 4
        and q.shape[0] == 1
        and k.shape[0] == 1
        and v.shape[0] == 1
        and q.shape[1] == k.shape[1] == v.shape[1]
        and q.shape[2] == k.shape[2]
        and q.shape[3] == 128
        and k.shape[3] == 128
        and v.shape[3] == 128
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and v.dtype == torch.bfloat16
    ):
        hq = int(q.shape[2])
        hv = int(v.shape[2])

        def _check(t: Tensor, heads: int) -> Tuple[bool, int]:
            if t.is_contiguous():
                return True, 0
            st = t.stride()
            ok = (
                st[3] == 1
                and st[2] == 128
                and st[1] >= heads * 128
                and (st[1] & 7) == 0
                and (int(t.data_ptr()) & 15) == 0
            )
            return ok, (int(st[1]) if ok else 0)

        q_ok, q_rs = _check(q, hq)
        k_ok, k_rs = _check(k, hq)
        v_ok, v_rs = _check(v, hv)
        if q_ok and k_ok and v_ok and (q_rs > 0 or k_rs > 0 or v_rs > 0):
            return q, k, v, q_rs, k_rs, v_rs

    q_c = _ensure_contig(q, torch.bfloat16)
    k_c = _ensure_contig(k, torch.bfloat16)
    v_c = _ensure_contig(v, torch.bfloat16)
    assert q_c is not None and k_c is not None and v_c is not None
    return q_c, k_c, v_c, 0, 0, 0


def _kda_chunk_cumsum_log2(
    g_raw: Tensor,
    is_varlen: bool,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    *,
    safe_gate: bool = False,
    lower_bound: float = 0.0,
) -> Tensor:
    """Compute transient chunk-local base-2 cumulative sum of KDA natural-log decay `g_raw`."""
    g_f32 = g_raw if g_raw.dtype == torch.float32 else g_raw.to(torch.float32)
    if safe_gate and lower_bound < 0.0:
        g_f32 = g_f32.clamp_min(float(lower_bound))
    g_l2 = (g_f32 * _LOG2E).clamp_min(-320.0)
    if not is_varlen:
        b, t, hv, k = g_l2.shape
        rem = t % HCU_LA_CHUNK_SIZE
        if rem != 0:
            g_pad = torch.nn.functional.pad(g_l2, (0, 0, 0, 0, 0, HCU_LA_CHUNK_SIZE - rem))
            g_cum = g_pad.view(b, -1, HCU_LA_CHUNK_SIZE, hv, k).cumsum(dim=2).view(b, -1, hv, k)
            return g_cum[:, :t, :, :].contiguous()
        return g_l2.view(b, -1, HCU_LA_CHUNK_SIZE, hv, k).cumsum(dim=2).view(b, t, hv, k).contiguous()

    if host_cu_seqlens is None:
        raise ValueError("Varlen KDA backward with raw natural-log `g` requires `host_cu_seqlens`")
    out = torch.empty_like(g_l2)
    for s in range(len(host_cu_seqlens) - 1):
        s0 = int(host_cu_seqlens[s])
        s1 = int(host_cu_seqlens[s + 1])
        if s1 <= s0:
            continue
        seg = g_l2[:, s0:s1, :, :]
        seg_len = s1 - s0
        rem = seg_len % HCU_LA_CHUNK_SIZE
        if rem != 0:
            seg_pad = torch.nn.functional.pad(seg, (0, 0, 0, 0, 0, HCU_LA_CHUNK_SIZE - rem))
            seg_cum = seg_pad.view(1, -1, HCU_LA_CHUNK_SIZE, seg.shape[2], seg.shape[3]).cumsum(dim=2)
            out[:, s0:s1, :, :] = seg_cum.view(1, -1, seg.shape[2], seg.shape[3])[:, :seg_len, :, :]
        else:
            seg_cum = seg.view(1, -1, HCU_LA_CHUNK_SIZE, seg.shape[2], seg.shape[3]).cumsum(dim=2)
            out[:, s0:s1, :, :] = seg_cum.view(1, seg_len, seg.shape[2], seg.shape[3])
    return out.contiguous()


def _populate_fusion(
    fusion: HcuLaGateFusion,
    *,
    scale: float,
    l2norm_eps: float,
    softplus_beta: float,
    softplus_threshold: float,
    lower_bound: float,
    d_skip_per_channel: bool,
    a_log: Optional[Tensor],
    dt_bias: Optional[Tensor],
    raw_a: Optional[Tensor],
    raw_b: Optional[Tensor],
    d_skip: Optional[Tensor],
    z_gate: Optional[Tensor],
    gating_input_is_fp32: int = 0,
) -> None:
    fusion.scale = float(scale)
    fusion.l2norm_eps = float(l2norm_eps)
    fusion.softplus_beta = float(softplus_beta)
    fusion.softplus_threshold = float(softplus_threshold)
    fusion.lower_bound = float(lower_bound)
    fusion.dt_bias_is_bf16 = 1 if (dt_bias is not None and dt_bias.dtype == torch.bfloat16) else 0
    fusion.gating_input_is_fp32 = int(gating_input_is_fp32)
    fusion.d_skip_per_channel = 1 if d_skip_per_channel else 0
    fusion.a_log_ptr = _tensor_ptr(a_log)
    fusion.dt_bias_ptr = _tensor_ptr(dt_bias)
    fusion.raw_a_ptr = _tensor_ptr(raw_a)
    fusion.raw_b_ptr = _tensor_ptr(raw_b)
    fusion.d_skip_ptr = _tensor_ptr(d_skip)
    fusion.z_gate_ptr = _tensor_ptr(z_gate)


def _alloc_fwd_outputs(
    q: Tensor,
    v: Tensor,
    variant: int,
    ckpt_mode: int,
    flags: int,
    num_sequences: int,
    total_chunks: int,
    householder_steps: int,
    output_final_state: bool,
    cp_h0_bytes: int,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    b, t_seq, _hq, dk = q.shape
    hv = int(v.shape[2])
    dv = int(v.shape[3])
    kv_tok = b * t_seq * householder_steps
    dev = q.device

    o = torch.empty((b, t_seq, hv, dv), dtype=torch.bfloat16, device=dev)

    state_v_first = (flags & int(HcuLaFlags.STATE_V_FIRST)) != 0
    fin_dtype = torch.bfloat16 if (flags & int(HcuLaFlags.FINAL_STATE_BF16)) != 0 else torch.float32
    if output_final_state:
        fin_shape = (num_sequences, hv, dv, dk) if state_v_first else (num_sequences, hv, dk, dv)
        final_state = torch.empty(fin_shape, dtype=fin_dtype, device=dev)
    else:
        final_state = torch.empty((0,), dtype=fin_dtype, device=dev)

    if ckpt_mode in (int(HcuLaCkptMode.FACTORS_ONLY), int(HcuLaCkptMode.FULL_WITH_H)) and variant != int(
        HcuLaVariant.MAMBA2
    ):
        saved_factor0 = torch.empty((kv_tok, hv, HCU_LA_CHUNK_SIZE), dtype=torch.bfloat16, device=dev)
        if variant in (int(HcuLaVariant.GDN), int(HcuLaVariant.GDP)):
            saved_factor1 = torch.empty((kv_tok, hv), dtype=torch.float32, device=dev)
        else:
            saved_factor1 = torch.empty((kv_tok, hv, HCU_LA_CHUNK_SIZE), dtype=torch.bfloat16, device=dev)
    else:
        saved_factor0 = torch.empty((0,), dtype=torch.bfloat16, device=dev)
        f1_dtype = (
            torch.float32 if variant in (int(HcuLaVariant.GDN), int(HcuLaVariant.GDP)) else torch.bfloat16
        )
        saved_factor1 = torch.empty((0,), dtype=f1_dtype, device=dev)

    if ckpt_mode == int(HcuLaCkptMode.FULL_WITH_H):
        h_shape = (total_chunks, hv, dv, dk) if state_v_first else (total_chunks, hv, dk, dv)
        saved_h = torch.empty(h_shape, dtype=torch.bfloat16, device=dev)
    else:
        saved_h = torch.empty((0,), dtype=torch.bfloat16, device=dev)

    if cp_h0_bytes > 0:
        cp_h0 = torch.empty((cp_h0_bytes // 4,), dtype=torch.float32, device=dev)
    else:
        cp_h0 = torch.empty((0,), dtype=torch.float32, device=dev)

    return o, final_state, saved_factor0, saved_factor1, saved_h, cp_h0


# ---------------------------------------------------------------------------
# 1. hcu_linear_attn::fwd
# ---------------------------------------------------------------------------


@torch.library.custom_op("hcu_linear_attn::fwd", mutates_args=())
def fwd_op(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay_g: Optional[Tensor],
    beta: Optional[Tensor],
    write_w: Optional[Tensor],
    initial_state: Optional[Tensor],
    cu_seqlens: Optional[Tensor],
    chunk_offsets: Optional[Tensor],
    cache_indices: Optional[Tensor],
    has_initial_state: Optional[Tensor],
    a_log: Optional[Tensor],
    dt_bias: Optional[Tensor],
    raw_a: Optional[Tensor],
    raw_b: Optional[Tensor],
    d_skip: Optional[Tensor],
    z_gate: Optional[Tensor],
    variant: int,
    ckpt_mode: int = 0,
    flags: int = 0,
    scale: float = 0.0,
    l2norm_eps: float = 1e-6,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    lower_bound: float = 0.0,
    householder_steps: int = 1,
    is_varlen: bool = False,
    num_sequences: int = 0,
    total_chunks: int = 0,
    output_final_state: bool = False,
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
    d_skip_per_channel: bool = False,
    host_cu_seqlens: Optional[List[int]] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Forward pass custom op for all 5 variants (`GDN`, `KDA`, `MAMBA2`, `GDP`, `GDN2`)."""
    lib = get_library()

    q_c, k_c, v_c, q_rs, k_rs, v_rs = _extract_prefill_strided_qkv(
        q, k, v, variant, ckpt_mode, flags
    )

    b, t_seq, hq, dk = q_c.shape
    hv = int(v_c.shape[2])
    dv = int(v_c.shape[3])
    num_tokens = b * t_seq

    decay_g_c = _ensure_contig(decay_g, torch.float32) if decay_g is not None else None
    write_w_c = _ensure_contig(write_w, torch.float32) if write_w is not None else None

    eff_flags = int(flags)
    init_c, init_stride, init_slots = _extract_state_slot_stride(initial_state, hv, dk, dv)
    if init_c is not None and init_c.dtype == torch.bfloat16:
        eff_flags |= int(HcuLaFlags.INIT_STATE_BF16)

    eff_nseq, eff_chunks, cu_c, co_c, _host_cu, host_cu_ref, host_cu_addr = _resolve_varlen_metadata(
        lib,
        variant,
        is_varlen,
        b,
        num_tokens,
        num_sequences,
        householder_steps,
        total_chunks,
        cu_seqlens,
        chunk_offsets,
        host_cu_seqlens,
        q_c.device,
    )

    cache_idx_c = _ensure_contig(cache_indices) if cache_indices is not None else None
    has_init_c = _ensure_has_init_u8(has_initial_state)
    a_log_c = _ensure_contig(a_log, torch.float32) if a_log is not None else None
    dt_bias_c = _ensure_contig(dt_bias) if dt_bias is not None else None
    raw_a_c = _ensure_contig(raw_a) if raw_a is not None else None
    raw_b_c = _ensure_contig(raw_b) if raw_b is not None else None
    if raw_a_c is not None and raw_b_c is not None and raw_a_c.dtype != raw_b_c.dtype:
        target_dt = (
            torch.float32
            if (raw_a_c.dtype == torch.float32 or raw_b_c.dtype == torch.float32)
            else torch.bfloat16
        )
        raw_a_c = _ensure_contig(raw_a_c, target_dt)
        raw_b_c = _ensure_contig(raw_b_c, target_dt)
    gating_fp32 = 1 if (raw_a_c is not None and raw_a_c.dtype == torch.float32) else 0
    if beta is not None:
        beta_dtype = (
            torch.bfloat16
            if (variant == int(HcuLaVariant.KDA) and gating_fp32 == 0)
            else torch.float32
        )
        beta_c = _ensure_contig(beta, beta_dtype)
    else:
        beta_c = None
    d_skip_c = _ensure_contig(d_skip, torch.float32) if d_skip is not None else None
    z_gate_c = _ensure_contig(z_gate, torch.bfloat16) if z_gate is not None else None

    p = lib.fwd_params_init()
    p.variant = int(variant)
    p.ckpt_mode = int(ckpt_mode)
    p.flags = eff_flags

    p.topo.batch_size = int(b)
    p.topo.num_tokens = int(num_tokens)
    p.topo.num_sequences = int(eff_nseq)
    p.topo.total_chunks = int(eff_chunks)
    p.topo.num_query_heads = int(hq)
    p.topo.num_value_heads = int(hv)
    p.topo.head_dim_k = int(dk)
    p.topo.head_dim_v = int(dv)
    p.topo.householder_steps = int(householder_steps)
    p.topo.is_varlen = 1 if is_varlen else 0
    p.topo.cache_indices_is_i64 = 1 if (cache_idx_c is not None and cache_idx_c.dtype == torch.int64) else 0
    p.topo.num_xcds = int(num_xcds)
    p.topo.execution_cu_limit = int(execution_cu_limit)
    p.topo.host_cu_seqlens = host_cu_addr
    p.topo.d_cu_seqlens = _tensor_ptr(cu_c)
    p.topo.d_chunk_offsets = _tensor_ptr(co_c)
    p.topo.d_cache_indices = _tensor_ptr(cache_idx_c)
    p.topo.d_has_initial_state = _tensor_ptr(has_init_c)
    p.topo.state_slot_stride_elems = int(init_stride)
    p.topo.num_state_slots = int(init_slots) if (eff_flags & int(HcuLaFlags.PAGED_INIT_STATE)) else 0

    _populate_fusion(
        p.fusion,
        scale=scale,
        l2norm_eps=l2norm_eps,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        lower_bound=lower_bound,
        d_skip_per_channel=d_skip_per_channel,
        a_log=a_log_c,
        dt_bias=dt_bias_c,
        raw_a=raw_a_c,
        raw_b=raw_b_c,
        d_skip=d_skip_c,
        z_gate=z_gate_c,
        gating_input_is_fp32=gating_fp32,
    )

    cp_bytes = lib.fwd_cp_cache_bytes(p) if (eff_flags & int(HcuLaFlags.AUTO_CP)) else 0
    o, final_state, saved_f0, saved_f1, saved_h, cp_h0 = _alloc_fwd_outputs(
        q_c,
        v_c,
        variant,
        ckpt_mode,
        eff_flags,
        eff_nseq,
        eff_chunks,
        householder_steps,
        output_final_state,
        cp_bytes,
    )

    p.q_ptr = _tensor_ptr(q_c)
    p.k_ptr = _tensor_ptr(k_c)
    p.v_ptr = _tensor_ptr(v_c)
    p.decay_g_ptr = _tensor_ptr(decay_g_c)
    p.beta_ptr = _tensor_ptr(beta_c)
    p.write_w_ptr = _tensor_ptr(write_w_c)
    p.initial_state_ptr = _tensor_ptr(init_c)
    p.o_ptr = _tensor_ptr(o)
    p.final_state_ptr = _tensor_ptr(final_state) if output_final_state else 0
    p.saved_factor0_ptr = _tensor_ptr(saved_f0)
    p.saved_factor1_ptr = _tensor_ptr(saved_f1)
    p.saved_h_ptr = _tensor_ptr(saved_h)
    p.cp_h0_ptr = _tensor_ptr(cp_h0)
    p.cp_h0_bytes = int(cp_bytes)

    ws_bytes = lib.fwd_workspace_bytes(p)
    ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=q_c.device) if ws_bytes > 0 else None
    lib.check_status(
        lib.fwd_bind_workspace(p, _tensor_ptr(ws), ws_bytes),
        context="hcu_la_fwd_bind_workspace",
    )

    stream = current_hip_stream(q_c.device)
    if q_rs > 0 or k_rs > 0 or v_rs > 0:
        st = lib.fwd_strided_run(p, q_rs, k_rs, v_rs, stream)
        run_ctx = "hcu_la_fwd_strided_run"
    else:
        st = lib.fwd_run(p, stream)
        run_ctx = "hcu_la_fwd_run"
    # Keep host_cu_ref and transient workspace alive until launch returns.
    _keepalive = (host_cu_ref, ws)
    del _keepalive
    lib.check_status(st, context=run_ctx)
    return o, final_state, saved_f0, saved_f1, saved_h, cp_h0


@fwd_op.register_fake
def _fwd_op_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay_g: Optional[Tensor],
    beta: Optional[Tensor],
    write_w: Optional[Tensor],
    initial_state: Optional[Tensor],
    cu_seqlens: Optional[Tensor],
    chunk_offsets: Optional[Tensor],
    cache_indices: Optional[Tensor],
    has_initial_state: Optional[Tensor],
    a_log: Optional[Tensor],
    dt_bias: Optional[Tensor],
    raw_a: Optional[Tensor],
    raw_b: Optional[Tensor],
    d_skip: Optional[Tensor],
    z_gate: Optional[Tensor],
    variant: int,
    ckpt_mode: int = 0,
    flags: int = 0,
    scale: float = 0.0,
    l2norm_eps: float = 1e-6,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    lower_bound: float = 0.0,
    householder_steps: int = 1,
    is_varlen: bool = False,
    num_sequences: int = 0,
    total_chunks: int = 0,
    output_final_state: bool = False,
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
    d_skip_per_channel: bool = False,
    host_cu_seqlens: Optional[List[int]] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    b, t_seq, _hq, dk = q.shape
    hv = int(v.shape[2])
    dv = int(v.shape[3])
    num_tokens = b * t_seq
    if is_varlen:
        if num_sequences > 0:
            eff_nseq = num_sequences
        elif cu_seqlens is not None:
            eff_nseq = int(cu_seqlens.shape[0]) - 1
        elif host_cu_seqlens is not None:
            eff_nseq = len(host_cu_seqlens) - 1
        else:
            eff_nseq = 1
    else:
        eff_nseq = b
    eff_chunks = derive_total_chunks(
        variant, b, num_tokens, eff_nseq, householder_steps, is_varlen, total_chunks, host_cu_seqlens
    )
    cp_bytes = (192 * hv * dk * dv * 4) if ((int(flags) & int(HcuLaFlags.AUTO_CP)) and num_tokens > 0) else 0
    return _alloc_fwd_outputs(
        q,
        v,
        variant,
        ckpt_mode,
        int(flags),
        eff_nseq,
        eff_chunks,
        householder_steps,
        output_final_state,
        cp_bytes,
    )


# ---------------------------------------------------------------------------
# 2. hcu_linear_attn::bwd
# ---------------------------------------------------------------------------


def _alloc_bwd_outputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Optional[Tensor],
    initial_state: Optional[Tensor],
    d_skip: Optional[Tensor],
    z_gate: Optional[Tensor],
    variant: int,
    flags: int,
    num_sequences: int,
    dqkv_is_fp32: int,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    b, t_seq, hq, dk = q.shape
    hv = int(v.shape[2])
    dv = int(v.shape[3])
    dev = q.device

    eff_fp32 = _resolve_dqkv_is_fp32(variant, dqkv_is_fp32)
    dqk_dtype = torch.float32 if eff_fp32 else torch.bfloat16

    dq = torch.empty((b, t_seq, hq, dk), dtype=dqk_dtype, device=dev)
    dk_t = torch.empty(tuple(k.shape), dtype=dqk_dtype, device=dev)
    dv_t = torch.empty(tuple(v.shape), dtype=torch.bfloat16, device=dev)

    if variant in (int(HcuLaVariant.KDA), int(HcuLaVariant.GDN2)):
        dg = torch.empty((b, t_seq, hv, dk), dtype=torch.float32, device=dev)
    else:
        dg = torch.empty((b, t_seq, hv), dtype=torch.float32, device=dev)

    if variant == int(HcuLaVariant.MAMBA2) and beta is None:
        dbeta = torch.empty((0,), dtype=torch.float32, device=dev)
    elif variant == int(HcuLaVariant.GDN2):
        dbeta = torch.empty((b, t_seq, hv, dk), dtype=torch.float32, device=dev)
    else:
        dbeta = torch.empty((b, int(v.shape[1]), hv), dtype=torch.float32, device=dev)

    if variant == int(HcuLaVariant.GDN2):
        dw = torch.empty((b, t_seq, hv, dv), dtype=torch.float32, device=dev)
    else:
        dw = torch.empty((0,), dtype=torch.float32, device=dev)

    if variant == int(HcuLaVariant.MAMBA2) and z_gate is not None:
        dz = torch.empty((b, t_seq, hv, dv), dtype=torch.bfloat16, device=dev)
    else:
        dz = torch.empty((0,), dtype=torch.bfloat16, device=dev)

    if variant == int(HcuLaVariant.MAMBA2) and d_skip is not None:
        dd_skip = torch.empty(tuple(d_skip.shape), dtype=torch.float32, device=dev)
    else:
        dd_skip = torch.empty((0,), dtype=torch.float32, device=dev)

    if initial_state is not None:
        state_v_first = (flags & int(HcuLaFlags.STATE_V_FIRST)) != 0
        h_shape = (num_sequences, hv, dv, dk) if state_v_first else (num_sequences, hv, dk, dv)
        dh0 = torch.empty(h_shape, dtype=torch.float32, device=dev)
    else:
        dh0 = torch.empty((0,), dtype=torch.float32, device=dev)

    return dq, dk_t, dv_t, dg, dbeta, dw, dz, dd_skip, dh0


@torch.library.custom_op("hcu_linear_attn::bwd", mutates_args=())
def bwd_op(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay_g: Optional[Tensor],
    beta: Optional[Tensor],
    write_w: Optional[Tensor],
    dout: Tensor,
    initial_state: Optional[Tensor],
    dht: Optional[Tensor],
    saved_factor0: Optional[Tensor],
    saved_factor1: Optional[Tensor],
    saved_h: Optional[Tensor],
    cp_h0: Optional[Tensor],
    cu_seqlens: Optional[Tensor],
    chunk_offsets: Optional[Tensor],
    a_log: Optional[Tensor],
    dt_bias: Optional[Tensor],
    raw_a: Optional[Tensor],
    raw_b: Optional[Tensor],
    d_skip: Optional[Tensor],
    z_gate: Optional[Tensor],
    variant: int,
    ckpt_mode: int = 0,
    flags: int = 0,
    scale: float = 0.0,
    l2norm_eps: float = 1e-6,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    lower_bound: float = 0.0,
    householder_steps: int = 1,
    is_varlen: bool = False,
    num_sequences: int = 0,
    total_chunks: int = 0,
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
    d_skip_per_channel: bool = False,
    dqkv_is_fp32: int = -1,
    host_cu_seqlens: Optional[List[int]] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Backward pass custom op for all 5 variants (`GDN`, `KDA`, `MAMBA2`, `GDP`, `GDN2`)."""
    lib = get_library()

    q_c = _ensure_contig(q, torch.bfloat16)
    k_c = _ensure_contig(k, torch.bfloat16)
    v_c = _ensure_contig(v, torch.bfloat16)
    dout_c = _ensure_contig(dout, torch.bfloat16)
    assert q_c is not None and k_c is not None and v_c is not None and dout_c is not None

    b, t_seq, hq, dk = q_c.shape
    hv = int(v_c.shape[2])
    dv = int(v_c.shape[3])
    num_tokens = b * t_seq

    eff_nseq, eff_chunks, cu_c, co_c, eff_host_cu, host_cu_ref, host_cu_addr = _resolve_varlen_metadata(
        lib,
        variant,
        is_varlen,
        b,
        num_tokens,
        num_sequences,
        householder_steps,
        total_chunks,
        cu_seqlens,
        chunk_offsets,
        host_cu_seqlens,
        q_c.device,
    )

    eff_flags = int(flags)
    # KDA BWD consumes chunk-local base-2 `g_cum` (when FUSE_RAW_GATE is clear) or raw natural-log
    # `g_raw` (when FUSE_RAW_GATE is set), and directly returns `dg = dL/d(g_raw)`.
    # When FWD consumed raw natural-log `g` (`FUSE_RAW_GATE` with `a_log is None`) and host chunk
    # boundaries are available, precompute transient `g_cum` and CLEAR `FUSE_RAW_GATE` so native
    # BWD kernels do not double-cumsum `g` or allocate transient `ws.g_cum`. When device-only
    # varlen omits `host_cu_seqlens`, keep `FUSE_RAW_GATE` set for native on-device cumsum.
    decay_g_c = _ensure_contig(decay_g, torch.float32) if decay_g is not None else None
    if (
        variant == int(HcuLaVariant.KDA)
        and decay_g_c is not None
        and (eff_flags & int(HcuLaFlags.FUSE_RAW_GATE)) != 0
        and a_log is None
        and ((not is_varlen) or (eff_host_cu is not None))
    ):
        decay_g_c = _kda_chunk_cumsum_log2(
            decay_g_c,
            is_varlen,
            eff_host_cu,
            safe_gate=(eff_flags & int(HcuLaFlags.SAFE_GATE)) != 0,
            lower_bound=float(lower_bound),
        )
        eff_flags &= ~int(HcuLaFlags.FUSE_RAW_GATE)

    if beta is not None:
        beta_dtype = torch.bfloat16 if variant == int(HcuLaVariant.KDA) else torch.float32
        beta_c = _ensure_contig(beta, beta_dtype)
    else:
        beta_c = None
    write_w_c = _ensure_contig(write_w, torch.float32) if write_w is not None else None
    init_c = _ensure_contig(initial_state) if initial_state is not None else None
    if init_c is not None and init_c.dtype == torch.bfloat16:
        eff_flags |= int(HcuLaFlags.INIT_STATE_BF16)
    dht_c = _ensure_contig(dht, torch.float32) if (dht is not None and dht.numel() > 0) else None

    f0_c = _ensure_contig(saved_factor0) if (saved_factor0 is not None and saved_factor0.numel() > 0) else None
    f1_c = _ensure_contig(saved_factor1) if (saved_factor1 is not None and saved_factor1.numel() > 0) else None
    sh_c = _ensure_contig(saved_h) if (saved_h is not None and saved_h.numel() > 0) else None
    cp_c = _ensure_contig(cp_h0, torch.float32) if (cp_h0 is not None and cp_h0.numel() > 0) else None

    a_log_c = _ensure_contig(a_log, torch.float32) if a_log is not None else None
    dt_bias_c = _ensure_contig(dt_bias) if dt_bias is not None else None
    raw_a_c = _ensure_contig(raw_a) if raw_a is not None else None
    raw_b_c = _ensure_contig(raw_b) if raw_b is not None else None
    if raw_a_c is not None and raw_b_c is not None and raw_a_c.dtype != raw_b_c.dtype:
        target_dt = (
            torch.float32
            if (raw_a_c.dtype == torch.float32 or raw_b_c.dtype == torch.float32)
            else torch.bfloat16
        )
        raw_a_c = _ensure_contig(raw_a_c, target_dt)
        raw_b_c = _ensure_contig(raw_b_c, target_dt)
    d_skip_c = _ensure_contig(d_skip, torch.float32) if d_skip is not None else None
    z_gate_c = _ensure_contig(z_gate, torch.bfloat16) if z_gate is not None else None

    eff_fp32 = _resolve_dqkv_is_fp32(variant, dqkv_is_fp32)
    dq, dk_t, dv_t, dg, dbeta, dw, dz, dd_skip, dh0 = _alloc_bwd_outputs(
        q_c,
        k_c,
        v_c,
        beta_c,
        init_c,
        d_skip_c,
        z_gate_c,
        variant,
        eff_flags,
        eff_nseq,
        eff_fp32,
    )

    p = lib.bwd_params_init()
    p.variant = int(variant)
    p.ckpt_mode = int(ckpt_mode)
    p.flags = eff_flags

    p.topo.batch_size = int(b)
    p.topo.num_tokens = int(num_tokens)
    p.topo.num_sequences = int(eff_nseq)
    p.topo.total_chunks = int(eff_chunks)
    p.topo.num_query_heads = int(hq)
    p.topo.num_value_heads = int(hv)
    p.topo.head_dim_k = int(dk)
    p.topo.head_dim_v = int(dv)
    p.topo.householder_steps = int(householder_steps)
    p.topo.is_varlen = 1 if is_varlen else 0
    p.topo.num_xcds = int(num_xcds)
    p.topo.execution_cu_limit = int(execution_cu_limit)
    p.topo.host_cu_seqlens = host_cu_addr
    p.topo.d_cu_seqlens = _tensor_ptr(cu_c)
    p.topo.d_chunk_offsets = _tensor_ptr(co_c)

    gating_fp32 = 1 if (raw_a_c is not None and raw_a_c.dtype == torch.float32) else 0
    _populate_fusion(
        p.fusion,
        scale=scale,
        l2norm_eps=l2norm_eps,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        lower_bound=lower_bound,
        d_skip_per_channel=d_skip_per_channel,
        a_log=a_log_c,
        dt_bias=dt_bias_c,
        raw_a=raw_a_c,
        raw_b=raw_b_c,
        d_skip=d_skip_c,
        z_gate=z_gate_c,
        gating_input_is_fp32=gating_fp32,
    )

    p.q_ptr = _tensor_ptr(q_c)
    p.k_ptr = _tensor_ptr(k_c)
    p.v_ptr = _tensor_ptr(v_c)
    p.decay_g_ptr = _tensor_ptr(decay_g_c)
    p.beta_ptr = _tensor_ptr(beta_c)
    p.write_w_ptr = _tensor_ptr(write_w_c)
    p.dout_ptr = _tensor_ptr(dout_c)
    p.initial_state_ptr = _tensor_ptr(init_c)
    p.dht_ptr = _tensor_ptr(dht_c)

    p.saved_factor0_ptr = _tensor_ptr(f0_c)
    p.saved_factor1_ptr = _tensor_ptr(f1_c)
    p.saved_h_ptr = _tensor_ptr(sh_c)
    p.cp_h0_ptr = _tensor_ptr(cp_c)
    p.cp_h0_bytes = int(cp_c.numel() * cp_c.element_size()) if cp_c is not None else 0

    p.dq_ptr = _tensor_ptr(dq)
    p.dk_ptr = _tensor_ptr(dk_t)
    p.dv_ptr = _tensor_ptr(dv_t)
    p.dg_ptr = _tensor_ptr(dg)
    p.dbeta_ptr = _tensor_ptr(dbeta)
    p.dw_ptr = _tensor_ptr(dw)
    p.dz_ptr = _tensor_ptr(dz)
    p.dd_skip_ptr = _tensor_ptr(dd_skip)
    p.dh0_ptr = _tensor_ptr(dh0)
    p.dqkv_is_fp32 = int(eff_fp32)

    ws_bytes = lib.bwd_workspace_bytes(p)
    ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=q_c.device) if ws_bytes > 0 else None
    lib.check_status(
        lib.bwd_bind_workspace(p, _tensor_ptr(ws), ws_bytes),
        context="hcu_la_bwd_bind_workspace",
    )

    stream = current_hip_stream(q_c.device)
    st = lib.bwd_run(p, stream)
    _keepalive = (host_cu_ref, ws, decay_g_c)
    del _keepalive
    lib.check_status(st, context="hcu_la_bwd_run")
    return dq, dk_t, dv_t, dg, dbeta, dw, dz, dd_skip, dh0


@bwd_op.register_fake
def _bwd_op_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay_g: Optional[Tensor],
    beta: Optional[Tensor],
    write_w: Optional[Tensor],
    dout: Tensor,
    initial_state: Optional[Tensor],
    dht: Optional[Tensor],
    saved_factor0: Optional[Tensor],
    saved_factor1: Optional[Tensor],
    saved_h: Optional[Tensor],
    cp_h0: Optional[Tensor],
    cu_seqlens: Optional[Tensor],
    chunk_offsets: Optional[Tensor],
    a_log: Optional[Tensor],
    dt_bias: Optional[Tensor],
    raw_a: Optional[Tensor],
    raw_b: Optional[Tensor],
    d_skip: Optional[Tensor],
    z_gate: Optional[Tensor],
    variant: int,
    ckpt_mode: int = 0,
    flags: int = 0,
    scale: float = 0.0,
    l2norm_eps: float = 1e-6,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    lower_bound: float = 0.0,
    householder_steps: int = 1,
    is_varlen: bool = False,
    num_sequences: int = 0,
    total_chunks: int = 0,
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
    d_skip_per_channel: bool = False,
    dqkv_is_fp32: int = -1,
    host_cu_seqlens: Optional[List[int]] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    b = int(q.shape[0])
    if is_varlen:
        if num_sequences > 0:
            eff_nseq = num_sequences
        elif cu_seqlens is not None:
            eff_nseq = int(cu_seqlens.shape[0]) - 1
        elif host_cu_seqlens is not None:
            eff_nseq = len(host_cu_seqlens) - 1
        else:
            eff_nseq = 1
    else:
        eff_nseq = b
    return _alloc_bwd_outputs(
        q, k, v, beta, initial_state, d_skip, z_gate, variant, int(flags), eff_nseq, dqkv_is_fp32
    )


# ---------------------------------------------------------------------------
# Autograd registration for hcu_linear_attn::fwd
# ---------------------------------------------------------------------------


def _fwd_setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Tuple[Tensor, ...]) -> None:
    (
        q,
        k,
        v,
        decay_g,
        beta,
        write_w,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        _cache_indices,
        _has_initial_state,
        a_log,
        dt_bias,
        raw_a,
        raw_b,
        d_skip,
        z_gate,
        variant,
        ckpt_mode,
        flags,
        scale,
        l2norm_eps,
        softplus_beta,
        softplus_threshold,
        lower_bound,
        householder_steps,
        is_varlen,
        num_sequences,
        total_chunks,
        output_final_state,
        num_xcds,
        execution_cu_limit,
        d_skip_per_channel,
        host_cu_seqlens,
    ) = inputs
    _o, _final_state, saved_f0, saved_f1, saved_h, cp_h0 = output

    # Enforce CKPT_NONE_RECOMPUTE (I3): retain strictly 0 B of factor or H checkpoint buffers across layers!
    if int(ckpt_mode) == int(HcuLaCkptMode.NONE_RECOMPUTE):
        keep_f0 = None
        keep_f1 = None
        keep_h = None
    elif int(ckpt_mode) == int(HcuLaCkptMode.FACTORS_ONLY):
        keep_f0 = saved_f0 if saved_f0.numel() > 0 else None
        keep_f1 = saved_f1 if saved_f1.numel() > 0 else None
        keep_h = None
    else:
        keep_f0 = saved_f0 if saved_f0.numel() > 0 else None
        keep_f1 = saved_f1 if saved_f1.numel() > 0 else None
        keep_h = saved_h if saved_h.numel() > 0 else None

    keep_cp = cp_h0 if ((int(flags) & int(HcuLaFlags.AUTO_CP)) != 0 and cp_h0.numel() > 0) else None

    ctx.save_for_backward(
        q,
        k,
        v,
        decay_g,
        beta,
        write_w,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        a_log,
        dt_bias,
        raw_a,
        raw_b,
        d_skip,
        z_gate,
        keep_f0,
        keep_f1,
        keep_h,
        keep_cp,
    )
    ctx.variant = int(variant)
    ctx.ckpt_mode = int(ckpt_mode)
    ctx.flags = int(flags)
    ctx.scale = float(scale)
    ctx.l2norm_eps = float(l2norm_eps)
    ctx.softplus_beta = float(softplus_beta)
    ctx.softplus_threshold = float(softplus_threshold)
    ctx.lower_bound = float(lower_bound)
    ctx.householder_steps = int(householder_steps)
    ctx.is_varlen = bool(is_varlen)
    ctx.num_sequences = int(num_sequences)
    ctx.total_chunks = int(total_chunks)
    ctx.output_final_state = bool(output_final_state)
    ctx.num_xcds = int(num_xcds)
    ctx.execution_cu_limit = int(execution_cu_limit)
    ctx.d_skip_per_channel = bool(d_skip_per_channel)
    ctx.host_cu_seqlens = list(host_cu_seqlens) if host_cu_seqlens is not None else None


def _fwd_backward(
    ctx: Any,
    grad_o: Tensor,
    grad_final_state: Optional[Tensor],
    _grad_f0: Optional[Tensor],
    _grad_f1: Optional[Tensor],
    _grad_h: Optional[Tensor],
    _grad_cp: Optional[Tensor],
) -> Tuple[Optional[Tensor], ...]:
    (
        q,
        k,
        v,
        decay_g,
        beta,
        write_w,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        a_log,
        dt_bias,
        raw_a,
        raw_b,
        d_skip,
        z_gate,
        saved_f0,
        saved_f1,
        saved_h,
        cp_h0,
    ) = ctx.saved_tensors

    dht = (
        grad_final_state
        if (ctx.output_final_state and grad_final_state is not None and grad_final_state.numel() > 0)
        else None
    )

    dq, dk, dv, dg, dbeta, dw, dz, dd_skip, dh0 = bwd_op(
        q,
        k,
        v,
        decay_g,
        beta,
        write_w,
        grad_o,
        initial_state,
        dht,
        saved_f0,
        saved_f1,
        saved_h,
        cp_h0,
        cu_seqlens,
        chunk_offsets,
        a_log,
        dt_bias,
        raw_a,
        raw_b,
        d_skip,
        z_gate,
        ctx.variant,
        ctx.ckpt_mode,
        ctx.flags,
        ctx.scale,
        ctx.l2norm_eps,
        ctx.softplus_beta,
        ctx.softplus_threshold,
        ctx.lower_bound,
        ctx.householder_steps,
        ctx.is_varlen,
        ctx.num_sequences,
        ctx.total_chunks,
        ctx.num_xcds,
        ctx.execution_cu_limit,
        ctx.d_skip_per_channel,
        -1,
        ctx.host_cu_seqlens,
    )

    out_dq = dq.to(q.dtype) if ctx.needs_input_grad[0] else None
    out_dk = dk.to(k.dtype) if ctx.needs_input_grad[1] else None
    out_dv = dv.to(v.dtype) if ctx.needs_input_grad[2] else None
    out_dg = (
        dg.to(decay_g.dtype)
        if (decay_g is not None and ctx.needs_input_grad[3] and dg.numel() > 0)
        else None
    )
    out_dbeta = (
        dbeta.to(beta.dtype)
        if (beta is not None and ctx.needs_input_grad[4] and dbeta.numel() > 0)
        else None
    )
    out_dw = (
        dw.to(write_w.dtype)
        if (write_w is not None and ctx.needs_input_grad[5] and dw.numel() > 0)
        else None
    )
    out_dh0 = (
        dh0.to(initial_state.dtype)
        if (initial_state is not None and ctx.needs_input_grad[6] and dh0.numel() > 0)
        else None
    )
    out_dd_skip = (
        dd_skip.to(d_skip.dtype)
        if (d_skip is not None and ctx.needs_input_grad[15] and dd_skip.numel() > 0)
        else None
    )
    out_dz = (
        dz.to(z_gate.dtype)
        if (z_gate is not None and ctx.needs_input_grad[16] and dz.numel() > 0)
        else None
    )

    # 34 inputs total:
    # 0:q, 1:k, 2:v, 3:decay_g, 4:beta, 5:write_w, 6:initial_state,
    # 7:cu_seqlens, 8:chunk_offsets, 9:cache_indices, 10:has_initial_state,
    # 11:a_log, 12:dt_bias, 13:raw_a, 14:raw_b, 15:d_skip, 16:z_gate,
    # 17..33: 17 scalar/list parameters
    return (
        out_dq,
        out_dk,
        out_dv,
        out_dg,
        out_dbeta,
        out_dw,
        out_dh0,
        None,  # cu_seqlens
        None,  # chunk_offsets
        None,  # cache_indices
        None,  # has_initial_state
        None,  # a_log
        None,  # dt_bias
        None,  # raw_a
        None,  # raw_b
        out_dd_skip,
        out_dz,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


fwd_op.register_autograd(_fwd_backward, setup_context=_fwd_setup_context)


# ---------------------------------------------------------------------------
# 3. hcu_linear_attn::recurrent (0 B workspace, 0 B LDS, HIP Graph safe)
# ---------------------------------------------------------------------------


@torch.library.custom_op(
    "hcu_linear_attn::recurrent",
    mutates_args=("state_in", "state_out", "intermediate_states_out"),
)
def recurrent_op(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay_g: Optional[Tensor],
    beta: Optional[Tensor],
    state_in: Optional[Tensor],
    variant: int,
    flags: int,
    scale: float,
    l2norm_eps: float,
    softplus_beta: float,
    softplus_threshold: float,
    lower_bound: float,
    householder_steps: int,
    commit_final_to_pool: bool,
    num_xcds: int,
    d_skip_per_channel: bool,
    write_w: Optional[Tensor],
    state_out: Optional[Tensor],
    intermediate_states_out: Optional[Tensor],
    cache_indices: Optional[Tensor] = None,
    write_cache_indices: Optional[Tensor] = None,
    has_initial_state: Optional[Tensor] = None,
    parent_token_idx: Optional[Tensor] = None,
    a_log: Optional[Tensor] = None,
    dt_bias: Optional[Tensor] = None,
    raw_a: Optional[Tensor] = None,
    raw_b: Optional[Tensor] = None,
    d_skip: Optional[Tensor] = None,
    z_gate: Optional[Tensor] = None,
) -> Tensor:
    """Zero-workspace SGLang DECODE (`T_q=1`) & TARGET_VERIFY (`T_q in [2..16]`) custom op.

    Strictly HIP-Graph capture/replay safe:
    - 0 B workspace allocation,
    - 0 host synchronization,
    - Supports zero-copy strided Q/K/V and paged `MambaPool` state tensors,
    - When `commit_final_to_pool=True` and `state_out is None`, updates `state_in` in-place.
    """
    lib = get_library()

    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"recurrent expects 4D [B, T_q, H, D] tensors (k/v have T_q*nh rows for GDP), "
            f"got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )

    b, tq, hq, dk = q.shape
    hv = int(v.shape[2])
    dv = int(v.shape[3])
    if tq < 1 or tq > HCU_LA_MAX_VERIFY_TOKENS:
        raise ValueError(f"query_tokens_per_seq must be in [1..{HCU_LA_MAX_VERIFY_TOKENS}], got {tq}")

    q_c, q_row_stride = _extract_row_stride_qkv(q, b, tq, hq, dk)
    k_c, k_row_stride = _extract_row_stride_qkv(k, b, int(k.shape[1]), hq, dk)
    v_c, v_row_stride = _extract_row_stride_qkv(v, b, int(v.shape[1]), hv, dv)

    eff_flags = int(flags)
    fuse_raw_gate = (eff_flags & int(HcuLaFlags.FUSE_RAW_GATE)) != 0

    decay_g_c = _ensure_contig(decay_g, torch.float32) if decay_g is not None else None
    if beta is not None:
        if variant == int(HcuLaVariant.KDA) and beta.dtype == torch.bfloat16:
            beta_c = _ensure_contig(beta, torch.bfloat16)
        elif variant == int(HcuLaVariant.KDA) and beta.dtype == torch.float32:
            beta_c = _ensure_contig(beta, torch.float32)
        else:
            beta_c = _ensure_contig(beta, torch.float32)
    else:
        beta_c = None

    write_w_c = _ensure_contig(write_w, torch.float32) if write_w is not None else None
    a_log_c = _ensure_contig(a_log, torch.float32) if a_log is not None else None
    dt_bias_c = _ensure_contig(dt_bias) if dt_bias is not None else None
    raw_a_c = _ensure_contig(raw_a) if raw_a is not None else None
    raw_b_c = _ensure_contig(raw_b) if raw_b is not None else None
    if raw_a_c is not None and raw_b_c is not None and raw_a_c.dtype != raw_b_c.dtype:
        target_dt = (
            torch.float32
            if (raw_a_c.dtype == torch.float32 or raw_b_c.dtype == torch.float32)
            else torch.bfloat16
        )
        raw_a_c = _ensure_contig(raw_a_c, target_dt)
        raw_b_c = _ensure_contig(raw_b_c, target_dt)
    d_skip_c = _ensure_contig(d_skip, torch.float32) if d_skip is not None else None
    z_gate_c = _ensure_contig(z_gate, torch.bfloat16) if z_gate is not None else None

    state_in_c, in_slot_stride, in_slots = _extract_state_slot_stride(state_in, hv, dk, dv)
    state_out_c, out_slot_stride, out_slots = _extract_state_slot_stride(state_out, hv, dk, dv)

    if state_in_c is not None and state_in_c.dtype == torch.bfloat16:
        eff_flags |= int(HcuLaFlags.INIT_STATE_BF16)

    if commit_final_to_pool:
        orig_out = state_out if state_out is not None else state_in
        eff_out_tensor = state_out_c if state_out_c is not None else state_in_c
        if orig_out is not None and eff_out_tensor is not None and eff_out_tensor.data_ptr() != orig_out.data_ptr():
            raise ValueError(
                "recurrent state_out/state_in must have contiguous inner (Hv, K/V, V/K) dims and even slot stride when commit_final_to_pool=True"
            )
        if eff_out_tensor is not None and eff_out_tensor.dtype == torch.bfloat16:
            eff_flags |= int(HcuLaFlags.FINAL_STATE_BF16)
    else:
        eff_out_tensor = None

    inter_c = None
    if intermediate_states_out is not None:
        if not intermediate_states_out.is_contiguous():
            raise ValueError("intermediate_states_out must be contiguous")
        inter_c = intermediate_states_out
        if inter_c.dtype == torch.bfloat16:
            eff_flags |= int(HcuLaFlags.INTERMEDIATE_STATE_BF16)

    cache_idx_c = _ensure_contig(cache_indices) if cache_indices is not None else None
    w_cache_idx_c = _ensure_contig(write_cache_indices) if write_cache_indices is not None else None
    has_init_c = _ensure_has_init_u8(has_initial_state)
    parent_idx_c = _ensure_contig(parent_token_idx, torch.int32) if parent_token_idx is not None else None

    if cache_idx_c is not None:
        eff_flags |= int(HcuLaFlags.PAGED_INIT_STATE)
        if commit_final_to_pool:
            eff_flags |= int(HcuLaFlags.PAGED_FINAL_STATE)
    if w_cache_idx_c is not None and commit_final_to_pool:
        eff_flags |= int(HcuLaFlags.PAGED_FINAL_STATE)

    slot_stride = in_slot_stride if in_slot_stride > 0 else out_slot_stride
    num_slots = in_slots if in_slots > 0 else out_slots

    if variant == int(HcuLaVariant.KDA):
        gating_fp32 = 1 if (beta_c is not None and beta_c.dtype == torch.float32) else 0
    elif fuse_raw_gate:
        gating_fp32 = 1 if (raw_a_c is not None and raw_a_c.dtype == torch.float32) else 0
    else:
        gating_fp32 = 0

    o = torch.empty((b, tq, hv, dv), dtype=torch.bfloat16, device=q_c.device)

    p = lib.recurrent_params_init()
    p.variant = int(variant)
    p.flags = eff_flags
    p.batch_size = int(b)
    p.query_tokens_per_seq = int(tq)
    p.num_query_heads = int(hq)
    p.num_value_heads = int(hv)
    p.head_dim_k = int(dk)
    p.head_dim_v = int(dv)
    p.householder_steps = int(householder_steps)
    idx_tensor = cache_idx_c if cache_idx_c is not None else w_cache_idx_c
    p.cache_indices_is_i64 = 1 if (idx_tensor is not None and idx_tensor.dtype == torch.int64) else 0
    p.commit_final_to_pool = 1 if commit_final_to_pool else 0
    p.num_xcds = int(num_xcds)

    _populate_fusion(
        p.fusion,
        scale=scale,
        l2norm_eps=l2norm_eps,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        lower_bound=lower_bound,
        d_skip_per_channel=d_skip_per_channel,
        a_log=a_log_c,
        dt_bias=dt_bias_c,
        raw_a=raw_a_c,
        raw_b=raw_b_c,
        d_skip=d_skip_c,
        z_gate=z_gate_c,
        gating_input_is_fp32=gating_fp32,
    )

    p.q_row_stride_elems = int(q_row_stride)
    p.k_row_stride_elems = int(k_row_stride)
    p.v_row_stride_elems = int(v_row_stride)
    p.state_slot_stride_elems = int(slot_stride)
    p.num_state_slots = int(num_slots)

    p.d_cache_indices = _tensor_ptr(cache_idx_c)
    p.d_write_cache_indices = _tensor_ptr(w_cache_idx_c)
    p.d_has_initial_state = _tensor_ptr(has_init_c)
    p.d_parent_token_idx = _tensor_ptr(parent_idx_c)

    p.q_ptr = _tensor_ptr(q_c)
    p.k_ptr = _tensor_ptr(k_c)
    p.v_ptr = _tensor_ptr(v_c)
    p.decay_g_ptr = _tensor_ptr(decay_g_c)
    p.beta_ptr = _tensor_ptr(beta_c)
    p.write_w_ptr = _tensor_ptr(write_w_c)
    p.state_in_ptr = _tensor_ptr(state_in_c)
    p.o_ptr = _tensor_ptr(o)
    p.state_out_ptr = _tensor_ptr(eff_out_tensor)
    p.intermediate_states_out_ptr = _tensor_ptr(inter_c)

    stream = current_hip_stream(q_c.device)
    st = lib.recurrent_run(p, stream)
    lib.check_status(st, context="hcu_la_recurrent_run")
    return o


@recurrent_op.register_fake
def _recurrent_op_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay_g: Optional[Tensor],
    beta: Optional[Tensor],
    state_in: Optional[Tensor],
    variant: int,
    flags: int,
    scale: float,
    l2norm_eps: float,
    softplus_beta: float,
    softplus_threshold: float,
    lower_bound: float,
    householder_steps: int,
    commit_final_to_pool: bool,
    num_xcds: int,
    d_skip_per_channel: bool,
    write_w: Optional[Tensor],
    state_out: Optional[Tensor],
    intermediate_states_out: Optional[Tensor],
    cache_indices: Optional[Tensor] = None,
    write_cache_indices: Optional[Tensor] = None,
    has_initial_state: Optional[Tensor] = None,
    parent_token_idx: Optional[Tensor] = None,
    a_log: Optional[Tensor] = None,
    dt_bias: Optional[Tensor] = None,
    raw_a: Optional[Tensor] = None,
    raw_b: Optional[Tensor] = None,
    d_skip: Optional[Tensor] = None,
    z_gate: Optional[Tensor] = None,
) -> Tensor:
    b, tq, _hq, _dk = q.shape
    hv = int(v.shape[2])
    dv = int(v.shape[3])
    return torch.empty((b, tq, hv, dv), dtype=torch.bfloat16, device=q.device)


# ---------------------------------------------------------------------------
# 4. hcu_linear_attn::extend_inplace (SGLang MambaPool in-place EXTEND)
# ---------------------------------------------------------------------------


@torch.library.custom_op("hcu_linear_attn::extend_inplace", mutates_args=("ssm_states",))
def extend_inplace_op(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay_g: Optional[Tensor],
    beta: Optional[Tensor],
    ssm_states: Tensor,
    cu_seqlens: Optional[Tensor],
    chunk_offsets: Optional[Tensor],
    cache_indices: Optional[Tensor],
    has_initial_state: Optional[Tensor],
    variant: int,
    flags: int = 0,
    scale: float = 0.0,
    l2norm_eps: float = 1e-6,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    lower_bound: float = 0.0,
    householder_steps: int = 1,
    is_varlen: bool = True,
    num_sequences: int = 0,
    total_chunks: int = 0,
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
    d_skip_per_channel: bool = False,
    write_w: Optional[Tensor] = None,
    a_log: Optional[Tensor] = None,
    dt_bias: Optional[Tensor] = None,
    raw_a: Optional[Tensor] = None,
    raw_b: Optional[Tensor] = None,
    d_skip: Optional[Tensor] = None,
    z_gate: Optional[Tensor] = None,
    host_cu_seqlens: Optional[List[int]] = None,
) -> Tensor:
    """In-place paged `MambaPool` `EXTEND` custom op (`CKPT_NONE_RECOMPUTE`, zero state copy)."""
    lib = get_library()

    q_c, k_c, v_c, q_rs, k_rs, v_rs = _extract_prefill_strided_qkv(
        q, k, v, variant, int(HcuLaCkptMode.NONE_RECOMPUTE), flags
    )

    b, t_seq, hq, dk = q_c.shape
    hv = int(v_c.shape[2])
    dv = int(v_c.shape[3])
    num_tokens = b * t_seq

    decay_g_c = _ensure_contig(decay_g, torch.float32) if decay_g is not None else None
    write_w_c = _ensure_contig(write_w, torch.float32) if write_w is not None else None

    pool_c, slot_stride, num_slots = _extract_state_slot_stride(ssm_states, hv, dk, dv)
    assert pool_c is not None
    if pool_c.data_ptr() != ssm_states.data_ptr():
        raise ValueError("ssm_states must have contiguous inner (Hv, K/V, V/K) dims and even slot stride for in-place extend")

    eff_flags = int(flags) | int(HcuLaFlags.PAGED_INIT_STATE) | int(HcuLaFlags.PAGED_FINAL_STATE)
    if pool_c.dtype == torch.bfloat16:
        eff_flags |= int(HcuLaFlags.INIT_STATE_BF16) | int(HcuLaFlags.FINAL_STATE_BF16)

    eff_nseq, eff_chunks, cu_c, co_c, _host_cu, host_cu_ref, host_cu_addr = _resolve_varlen_metadata(
        lib,
        variant,
        is_varlen,
        b,
        num_tokens,
        num_sequences,
        householder_steps,
        total_chunks,
        cu_seqlens,
        chunk_offsets,
        host_cu_seqlens,
        q_c.device,
    )

    cache_idx_c = _ensure_contig(cache_indices) if cache_indices is not None else None
    has_init_c = _ensure_has_init_u8(has_initial_state)
    a_log_c = _ensure_contig(a_log, torch.float32) if a_log is not None else None
    dt_bias_c = _ensure_contig(dt_bias) if dt_bias is not None else None
    raw_a_c = _ensure_contig(raw_a) if raw_a is not None else None
    raw_b_c = _ensure_contig(raw_b) if raw_b is not None else None
    if raw_a_c is not None and raw_b_c is not None and raw_a_c.dtype != raw_b_c.dtype:
        target_dt = (
            torch.float32
            if (raw_a_c.dtype == torch.float32 or raw_b_c.dtype == torch.float32)
            else torch.bfloat16
        )
        raw_a_c = _ensure_contig(raw_a_c, target_dt)
        raw_b_c = _ensure_contig(raw_b_c, target_dt)
    gating_fp32 = 1 if (raw_a_c is not None and raw_a_c.dtype == torch.float32) else 0
    if beta is not None:
        beta_dtype = (
            torch.bfloat16
            if (variant == int(HcuLaVariant.KDA) and gating_fp32 == 0)
            else torch.float32
        )
        beta_c = _ensure_contig(beta, beta_dtype)
    else:
        beta_c = None
    d_skip_c = _ensure_contig(d_skip, torch.float32) if d_skip is not None else None
    z_gate_c = _ensure_contig(z_gate, torch.bfloat16) if z_gate is not None else None

    o = torch.empty((b, t_seq, hv, dv), dtype=torch.bfloat16, device=q_c.device)

    p = lib.fwd_params_init()
    p.variant = int(variant)
    p.ckpt_mode = int(HcuLaCkptMode.NONE_RECOMPUTE)
    p.flags = eff_flags

    p.topo.batch_size = int(b)
    p.topo.num_tokens = int(num_tokens)
    p.topo.num_sequences = int(eff_nseq)
    p.topo.total_chunks = int(eff_chunks)
    p.topo.num_query_heads = int(hq)
    p.topo.num_value_heads = int(hv)
    p.topo.head_dim_k = int(dk)
    p.topo.head_dim_v = int(dv)
    p.topo.householder_steps = int(householder_steps)
    p.topo.is_varlen = 1 if is_varlen else 0
    p.topo.cache_indices_is_i64 = 1 if (cache_idx_c is not None and cache_idx_c.dtype == torch.int64) else 0
    p.topo.num_xcds = int(num_xcds)
    p.topo.execution_cu_limit = int(execution_cu_limit)
    p.topo.host_cu_seqlens = host_cu_addr
    p.topo.d_cu_seqlens = _tensor_ptr(cu_c)
    p.topo.d_chunk_offsets = _tensor_ptr(co_c)
    p.topo.d_cache_indices = _tensor_ptr(cache_idx_c)
    p.topo.d_has_initial_state = _tensor_ptr(has_init_c)
    p.topo.state_slot_stride_elems = int(slot_stride)
    p.topo.num_state_slots = int(num_slots)

    _populate_fusion(
        p.fusion,
        scale=scale,
        l2norm_eps=l2norm_eps,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        lower_bound=lower_bound,
        d_skip_per_channel=d_skip_per_channel,
        a_log=a_log_c,
        dt_bias=dt_bias_c,
        raw_a=raw_a_c,
        raw_b=raw_b_c,
        d_skip=d_skip_c,
        z_gate=z_gate_c,
        gating_input_is_fp32=gating_fp32,
    )

    p.q_ptr = _tensor_ptr(q_c)
    p.k_ptr = _tensor_ptr(k_c)
    p.v_ptr = _tensor_ptr(v_c)
    p.decay_g_ptr = _tensor_ptr(decay_g_c)
    p.beta_ptr = _tensor_ptr(beta_c)
    p.write_w_ptr = _tensor_ptr(write_w_c)
    p.initial_state_ptr = _tensor_ptr(pool_c)
    p.final_state_ptr = _tensor_ptr(pool_c)
    p.o_ptr = _tensor_ptr(o)

    ws_bytes = lib.fwd_workspace_bytes(p)
    ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=q_c.device) if ws_bytes > 0 else None
    lib.check_status(
        lib.fwd_bind_workspace(p, _tensor_ptr(ws), ws_bytes),
        context="hcu_la_fwd_bind_workspace(extend_inplace)",
    )

    stream = current_hip_stream(q_c.device)
    if q_rs > 0 or k_rs > 0 or v_rs > 0:
        st = lib.fwd_strided_run(p, q_rs, k_rs, v_rs, stream)
        run_ctx = "hcu_la_fwd_strided_run(extend_inplace)"
    else:
        st = lib.fwd_run(p, stream)
        run_ctx = "hcu_la_fwd_run(extend_inplace)"
    _keepalive = (host_cu_ref, ws)
    del _keepalive
    lib.check_status(st, context=run_ctx)
    return o


@extend_inplace_op.register_fake
def _extend_inplace_op_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay_g: Optional[Tensor],
    beta: Optional[Tensor],
    ssm_states: Tensor,
    cu_seqlens: Optional[Tensor],
    chunk_offsets: Optional[Tensor],
    cache_indices: Optional[Tensor],
    has_initial_state: Optional[Tensor],
    variant: int,
    flags: int = 0,
    scale: float = 0.0,
    l2norm_eps: float = 1e-6,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    lower_bound: float = 0.0,
    householder_steps: int = 1,
    is_varlen: bool = True,
    num_sequences: int = 0,
    total_chunks: int = 0,
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
    d_skip_per_channel: bool = False,
    write_w: Optional[Tensor] = None,
    a_log: Optional[Tensor] = None,
    dt_bias: Optional[Tensor] = None,
    raw_a: Optional[Tensor] = None,
    raw_b: Optional[Tensor] = None,
    d_skip: Optional[Tensor] = None,
    z_gate: Optional[Tensor] = None,
    host_cu_seqlens: Optional[List[int]] = None,
) -> Tensor:
    b, t_seq, _hq, _dk = q.shape
    hv = int(v.shape[2])
    dv = int(v.shape[3])
    return torch.empty((b, t_seq, hv, dv), dtype=torch.bfloat16, device=q.device)


# ---------------------------------------------------------------------------
# 5. Specialized Fused GDN Extensions (Super Decode, RMSNormGated, QK L2Norm)
# ---------------------------------------------------------------------------


def _resolve_stream_arg(device: torch.device, stream: Optional[Any]) -> int:
    if stream is None:
        return current_hip_stream(device)
    if isinstance(stream, int):
        return int(stream)
    if hasattr(stream, "cuda_stream"):
        return int(stream.cuda_stream)
    raise TypeError(f"Unsupported stream type: {type(stream)!r}")


def _prepare_rmsnorm_bf16_tensor(
    t: Tensor, name: str, expected_shape: Tuple[int, ...], hv: int
) -> Tuple[Tensor, int]:
    if t.dtype != torch.bfloat16:
        raise TypeError(f"{name} must be torch.bfloat16, got {t.dtype}")
    if tuple(t.shape) != expected_shape:
        raise ValueError(f"{name} shape mismatch: expected {expected_shape}, got {tuple(t.shape)}")
    if t.is_contiguous():
        return t, 0
    if t.ndim == 3:
        st = t.stride()
        if (
            st[2] == 1
            and st[1] == 128
            and st[0] >= hv * 128
            and (st[0] & 7) == 0
            and (int(t.data_ptr()) & 15) == 0
        ):
            return t, int(st[0])
    return t.contiguous(), 0


def _prepare_rmsnorm_weight(weight: Tensor, hv: int) -> Tuple[Tensor, int, int]:
    if weight.dtype == torch.bfloat16:
        w_is_fp32 = 0
    elif weight.dtype == torch.float32:
        w_is_fp32 = 1
    else:
        raise TypeError(f"weight must be bfloat16 or float32, got {weight.dtype}")
    w = weight if weight.is_contiguous() else weight.contiguous()
    if w.numel() == 128 and (w.ndim == 1 or tuple(w.shape) == (1, 128)):
        return w, w_is_fp32, 1
    if w.numel() == hv * 128 and (tuple(w.shape) == (hv, 128) or tuple(w.shape) == (hv * 128,)):
        return w, w_is_fp32, 0
    raise ValueError(
        f"weight must have shape [128] (shared across heads) or [{hv}, 128] / [{hv * 128}], got {tuple(w.shape)}"
    )


def rmsnorm_gated(
    x: Tensor,
    weight: Tensor,
    z: Optional[Tensor] = None,
    *,
    eps: float = 1e-6,
    norm_before_gate: bool = True,
    out: Optional[Tensor] = None,
    stream: Optional[Any] = None,
) -> Tensor:
    """Fused per-head RMSNormGated on BF16 `[..., Hv, 128] -> BF16 [..., Hv, 128]`.

    Computes:
      - `norm_before_gate=True`:  `y = RMSNorm(x, weight, eps) * SiLU(z)`
      - `norm_before_gate=False`: `y = RMSNorm(x * SiLU(z), weight, eps)`
      - `z=None`:                 `y = RMSNorm(x, weight, eps)`
    Supports shared `[128]` or per-head `[Hv, 128]` / `[Hv * 128]` BF16/FP32 weights.
    """
    lib = get_library()
    if x.ndim < 2 or int(x.shape[-2]) <= 0 or int(x.shape[-1]) != 128:
        raise ValueError(f"x must have shape [..., Hv, 128] with Hv > 0, got {tuple(x.shape)}")
    x_shape = tuple(x.shape)
    hv = int(x_shape[-2])
    num_rows = 1
    for d in x_shape[:-2]:
        num_rows *= int(d)

    x_in, x_rs = _prepare_rmsnorm_bf16_tensor(x, "x", x_shape, hv)
    if z is not None:
        z_in, z_rs = _prepare_rmsnorm_bf16_tensor(z, "z", x_shape, hv)
        z_ptr = _tensor_ptr(z_in)
    else:
        z_rs = 0
        z_ptr = 0
    w_in, w_is_fp32, w_shared = _prepare_rmsnorm_weight(weight, hv)

    if out is not None:
        if out.dtype != torch.bfloat16 or tuple(out.shape) != x_shape or not out.is_contiguous():
            raise ValueError(
                f"out must be contiguous BF16 {x_shape}, got {out.dtype} {tuple(out.shape)}"
            )
        y = out
    else:
        y = torch.empty(x_shape, dtype=torch.bfloat16, device=x_in.device)

    stream_val = _resolve_stream_arg(x_in.device, stream)
    st = lib.rmsnorm_gated_bf16(
        _tensor_ptr(x_in),
        z_ptr,
        _tensor_ptr(w_in),
        _tensor_ptr(y),
        num_rows,
        hv,
        128,
        w_is_fp32,
        w_shared,
        1 if norm_before_gate else 0,
        float(eps),
        x_rs,
        z_rs,
        0,
        stream_val,
    )
    lib.check_status(st, context="hcu_la_rmsnorm_gated_bf16")
    return y


def rmsnorm_gated_quant_fp8(
    x: Tensor,
    weight: Tensor,
    z: Optional[Tensor] = None,
    *,
    eps: float = 1e-6,
    norm_before_gate: bool = True,
    fp8_dtype: Optional[torch.dtype] = None,
    fp8_max: Optional[float] = None,
    min_scale: float = 1e-12,
    out: Optional[Tensor] = None,
    scale_out: Optional[Tensor] = None,
    stream: Optional[Any] = None,
) -> Tuple[Tensor, Tensor]:
    """Fused per-head RMSNormGated + per-token dynamic FP8 quantization (`e4m3fn` or `e4m3fnuz`).

    Returns `(q_out, scale_out)` with default shapes `([M, Hv * 128], [M, 1])`.
    """
    lib = get_library()
    if x.ndim < 2 or int(x.shape[-2]) <= 0 or int(x.shape[-1]) != 128:
        raise ValueError(f"x must have shape [..., Hv, 128] with Hv > 0, got {tuple(x.shape)}")
    x_shape = tuple(x.shape)
    hv = int(x_shape[-2])
    num_rows = 1
    for d in x_shape[:-2]:
        num_rows *= int(d)

    x_in, x_rs = _prepare_rmsnorm_bf16_tensor(x, "x", x_shape, hv)
    if z is not None:
        z_in, z_rs = _prepare_rmsnorm_bf16_tensor(z, "z", x_shape, hv)
        z_ptr = _tensor_ptr(z_in)
    else:
        z_rs = 0
        z_ptr = 0
    w_in, w_is_fp32, w_shared = _prepare_rmsnorm_weight(weight, hv)

    dt_e4m3fn = getattr(torch, "float8_e4m3fn", None)
    dt_e4m3fnuz = getattr(torch, "float8_e4m3fnuz", None)
    if fp8_dtype is None:
        fp8_dtype = out.dtype if out is not None else dt_e4m3fn
    if fp8_dtype is None:
        raise RuntimeError("Installed PyTorch does not define float8_e4m3fn / float8_e4m3fnuz")
    if fp8_dtype == dt_e4m3fn:
        fp8_is_fnuz = 0
    elif dt_e4m3fnuz is not None and fp8_dtype == dt_e4m3fnuz:
        fp8_is_fnuz = 1
    else:
        raise TypeError(f"fp8_dtype must be float8_e4m3fn or float8_e4m3fnuz, got {fp8_dtype}")

    if out is not None:
        if out.dtype != fp8_dtype or out.numel() != num_rows * hv * 128 or not out.is_contiguous():
            raise ValueError(
                f"out must be contiguous {fp8_dtype} with {num_rows * hv * 128} elems, got {out.dtype} {tuple(out.shape)}"
            )
        q_out = out
    else:
        q_out = torch.empty((num_rows, hv * 128), dtype=fp8_dtype, device=x_in.device)

    if scale_out is not None:
        if scale_out.dtype != torch.float32 or scale_out.numel() != num_rows or not scale_out.is_contiguous():
            raise ValueError(
                f"scale_out must be contiguous float32 with {num_rows} elems, got {scale_out.dtype} {tuple(scale_out.shape)}"
            )
        s_out = scale_out
    else:
        s_out = torch.empty((num_rows, 1), dtype=torch.float32, device=x_in.device)

    eff_fp8_max = 0.0 if fp8_max is None else float(fp8_max)
    stream_val = _resolve_stream_arg(x_in.device, stream)
    st = lib.rmsnorm_gated_quant_fp8(
        _tensor_ptr(x_in),
        z_ptr,
        _tensor_ptr(w_in),
        _tensor_ptr(q_out),
        _tensor_ptr(s_out),
        num_rows,
        hv,
        128,
        w_is_fp32,
        w_shared,
        1 if norm_before_gate else 0,
        fp8_is_fnuz,
        float(eps),
        eff_fp8_max,
        float(min_scale),
        x_rs,
        z_rs,
        0,
        stream_val,
    )
    lib.check_status(st, context="hcu_la_rmsnorm_gated_quant_fp8")
    return q_out, s_out


def qk_l2norm_fwd(
    q: Tensor,
    k: Tensor,
    *,
    eps: float = 1e-6,
    output_rstd: bool = False,
    stream: Optional[Any] = None,
) -> Union[Tuple[Tensor, Tensor], Tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Standalone FP32 Q/K L2-normalization on BF16 `[..., Hq, 128]`."""
    lib = get_library()
    if q.shape != k.shape or q.ndim < 2 or int(q.shape[-2]) <= 0 or int(q.shape[-1]) != 128:
        raise ValueError(
            f"q and k must share shape [..., Hq, 128] with Hq > 0, got q={tuple(q.shape)}, k={tuple(k.shape)}"
        )
    q_c = _ensure_contig(q, torch.bfloat16)
    k_c = _ensure_contig(k, torch.bfloat16)
    assert q_c is not None and k_c is not None
    hq = int(q_c.shape[-2])
    num_rows = q_c.numel() // (hq * 128)
    q_norm = torch.empty_like(q_c)
    k_norm = torch.empty_like(k_c)
    rstd_shape = (*q_c.shape[:-1],)
    q_rstd = torch.empty(rstd_shape, dtype=torch.float32, device=q_c.device) if output_rstd else None
    k_rstd = torch.empty(rstd_shape, dtype=torch.float32, device=q_c.device) if output_rstd else None
    st = lib.qk_l2norm_fwd(
        _tensor_ptr(q_c),
        _tensor_ptr(k_c),
        _tensor_ptr(q_norm),
        _tensor_ptr(k_norm),
        _tensor_ptr(q_rstd),
        _tensor_ptr(k_rstd),
        num_rows,
        hq,
        float(eps),
        _resolve_stream_arg(q_c.device, stream),
    )
    lib.check_status(st, context="hcu_la_qk_l2norm_fwd")
    if output_rstd:
        assert q_rstd is not None and k_rstd is not None
        return q_norm, k_norm, q_rstd, k_rstd
    return q_norm, k_norm


def qk_l2norm_bwd(
    q_norm: Tensor,
    k_norm: Tensor,
    q_rstd: Tensor,
    k_rstd: Tensor,
    dq_norm: Tensor,
    dk_norm: Tensor,
    *,
    stream: Optional[Any] = None,
) -> Tuple[Tensor, Tensor]:
    """Standalone FP32 Q/K L2-normalization VJP on BF16 `[..., Hq, 128]`."""
    lib = get_library()
    if (
        q_norm.shape != k_norm.shape
        or q_norm.ndim < 2
        or int(q_norm.shape[-2]) <= 0
        or int(q_norm.shape[-1]) != 128
    ):
        raise ValueError(
            f"Expected matching [..., Hq, 128] q_norm/k_norm with Hq > 0, got q_norm={tuple(q_norm.shape)}, k_norm={tuple(k_norm.shape)}"
        )
    if dq_norm.shape != q_norm.shape or dk_norm.shape != k_norm.shape:
        raise ValueError(
            f"Expected dq_norm/dk_norm matching {tuple(q_norm.shape)}, got dq_norm={tuple(dq_norm.shape)}, dk_norm={tuple(dk_norm.shape)}"
        )
    expected_rstd = tuple(q_norm.shape[:-1])
    valid_rstd_shapes = (expected_rstd, (*expected_rstd, 1))
    if tuple(q_rstd.shape) not in valid_rstd_shapes or tuple(k_rstd.shape) not in valid_rstd_shapes:
        raise ValueError(
            f"Expected q_rstd/k_rstd shape {expected_rstd}, got q_rstd={tuple(q_rstd.shape)}, k_rstd={tuple(k_rstd.shape)}"
        )
    qn_c = _ensure_contig(q_norm, torch.bfloat16)
    kn_c = _ensure_contig(k_norm, torch.bfloat16)
    qr_c = _ensure_contig(q_rstd, torch.float32)
    kr_c = _ensure_contig(k_rstd, torch.float32)
    dqn_c = _ensure_contig(dq_norm, torch.bfloat16)
    dkn_c = _ensure_contig(dk_norm, torch.bfloat16)
    assert qn_c is not None and kn_c is not None and qr_c is not None and kr_c is not None
    assert dqn_c is not None and dkn_c is not None
    hq = int(qn_c.shape[-2])
    num_rows = qn_c.numel() // (hq * 128)
    dq = torch.empty_like(qn_c)
    dk = torch.empty_like(kn_c)
    st = lib.qk_l2norm_bwd(
        _tensor_ptr(qn_c),
        _tensor_ptr(kn_c),
        _tensor_ptr(qr_c),
        _tensor_ptr(kr_c),
        _tensor_ptr(dqn_c),
        _tensor_ptr(dkn_c),
        _tensor_ptr(dq),
        _tensor_ptr(dk),
        num_rows,
        hq,
        _resolve_stream_arg(qn_c.device, stream),
    )
    lib.check_status(st, context="hcu_la_qk_l2norm_bwd")
    return dq, dk


def _prep_sdec_2d_or_3d_bf16(t: Tensor, name: str, bsz: int, heads: int) -> Tuple[Tensor, int]:
    if t.dtype != torch.bfloat16:
        raise TypeError(f"{name} must be torch.bfloat16, got {t.dtype}")
    if t.ndim == 2:
        if int(t.shape[0]) != bsz or int(t.shape[1]) != heads * 128:
            raise ValueError(f"{name} expected [{bsz}, {heads * 128}], got {tuple(t.shape)}")
        if int(t.stride(1)) == 1:
            return t, int(t.stride(0))
        return t.contiguous(), heads * 128
    if t.ndim == 3:
        if int(t.shape[0]) != bsz or int(t.shape[1]) != heads or int(t.shape[2]) != 128:
            raise ValueError(f"{name} expected [{bsz}, {heads}, 128], got {tuple(t.shape)}")
        if int(t.stride(2)) == 1 and (heads == 1 or int(t.stride(1)) == 128):
            return t, int(t.stride(0))
        return t.contiguous(), heads * 128
    raise ValueError(f"{name} must be 2D or 3D, got {tuple(t.shape)}")


def _prep_sdec_ab(
    t: Tensor, name: str, bsz: int, width: int, *, allow_3d_hv_128: bool = False
) -> Tuple[Tensor, int, bool]:
    if t.dtype == torch.bfloat16:
        is_f32 = False
    elif t.dtype == torch.float32:
        is_f32 = True
    else:
        raise TypeError(f"{name} must be BF16 or FP32, got {t.dtype}")
    if t.ndim == 3 and int(t.shape[1]) == 1 and int(t.shape[2]) == width:
        t = t[:, 0, :]
    elif allow_3d_hv_128 and t.ndim == 3:
        hv = width // 128
        if int(t.shape[0]) != bsz or int(t.shape[1]) != hv or int(t.shape[2]) != 128:
            raise ValueError(f"{name} expected [{bsz}, {hv}, 128] or [{bsz}, {width}], got {tuple(t.shape)}")
        if int(t.stride(2)) == 1 and (hv == 1 or int(t.stride(1)) == 128):
            return t, int(t.stride(0)), is_f32
        return t.reshape(bsz, width).contiguous(), width, is_f32
    if t.ndim != 2 or int(t.shape[0]) != bsz or int(t.shape[1]) != width:
        raise ValueError(f"{name} expected [{bsz}, {width}], got {tuple(t.shape)}")
    if int(t.stride(1)) == 1:
        return t, int(t.stride(0)), is_f32
    return t.contiguous(), width, is_f32


def _prep_sdec_cache_indices(cache_indices: Optional[Tensor], bsz: int) -> Tuple[Optional[Tensor], bool]:
    if cache_indices is None:
        return None, True
    if cache_indices.ndim != 1 or int(cache_indices.shape[0]) != bsz:
        raise ValueError(f"cache_indices expected 1D [{bsz}], got {tuple(cache_indices.shape)}")
    if cache_indices.dtype == torch.int32:
        idx_is_i32 = True
        align_mask = 3
    elif cache_indices.dtype == torch.int64:
        idx_is_i32 = False
        align_mask = 7
    else:
        raise TypeError(f"cache_indices must be int32 or int64, got {cache_indices.dtype}")
    if cache_indices.is_contiguous() and (int(cache_indices.data_ptr()) & align_mask) == 0:
        return cache_indices, idx_is_i32
    return cache_indices.contiguous(), idx_is_i32


def super_decode(
    *,
    ssm_states: Any,
    a_log: Tensor,
    dt_bias: Tensor,
    conv_state: Optional[Tensor] = None,
    conv_weight: Optional[Tensor] = None,
    conv_bias: Optional[Tensor] = None,
    norm_weight: Optional[Tensor] = None,
    cache_indices: Optional[Tensor] = None,
    qkvzba: Optional[Tensor] = None,
    mixed_qkvz: Optional[Tensor] = None,
    mixed_ba: Optional[Tensor] = None,
    mixed_qkv: Optional[Tensor] = None,
    q: Optional[Tensor] = None,
    k: Optional[Tensor] = None,
    v: Optional[Tensor] = None,
    z: Optional[Tensor] = None,
    a: Optional[Tensor] = None,
    b: Optional[Tensor] = None,
    num_q_heads: Optional[int] = None,
    num_v_heads: Optional[int] = None,
    scale: Optional[float] = None,
    silu_activation: bool = True,
    use_qk_l2norm: bool = True,
    l2norm_eps: float = 1e-6,
    rms_eps: float = 1e-6,
    norm_before_gate: bool = True,
    variant: Union[int, str, HcuLaVariant] = HcuLaVariant.GDN,
    num_xcds: int = 0,
    out: Optional[Tensor] = None,
    stream: Optional[Any] = None,
) -> Tensor:
    """4-in-1 fused HCU GDN Decode (`T = 1`, `0 B` caller workspace, HIP Graph safe):
    strided `qkvzba` split + in-place `causal_conv1d_update` + V-first paged GDN decode + `RMSNormGated`.

    Accepts `ssm_states` either as a 4D V-first `Tensor` `[num_slots, Hv, V=128, K=128]`
    or a `MambaPool(..., state_v_first=True)` instance.
    """
    lib = get_library()
    resolved_var = resolve_variant(variant)

    if hasattr(ssm_states, "ssm_states"):
        if not getattr(ssm_states, "state_v_first", True):
            raise ValueError("super_decode requires a V-first MambaPool (state_v_first=True)")
        pool_tensor: Tensor = ssm_states.ssm_states
    else:
        pool_tensor = ssm_states

    if pool_tensor.ndim != 4 or int(pool_tensor.shape[2]) != 128 or int(pool_tensor.shape[3]) != 128:
        raise ValueError(
            f"ssm_states expected [num_slots, Hv, 128, 128], got {tuple(pool_tensor.shape)}"
        )
    hv = int(pool_tensor.shape[1]) if num_v_heads is None else int(num_v_heads)
    if hv != int(pool_tensor.shape[1]):
        raise ValueError(
            f"num_v_heads={hv} does not match ssm_states.shape[1]={pool_tensor.shape[1]}"
        )
    num_slots = int(pool_tensor.shape[0])
    ssm_slot_stride = int(pool_tensor.stride(0))
    if pool_tensor.dtype == torch.bfloat16:
        ssm_is_bf16 = True
    elif pool_tensor.dtype == torch.float32:
        ssm_is_bf16 = False
    else:
        raise TypeError(f"ssm_states must be BF16 or FP32, got {pool_tensor.dtype}")

    is_kda = resolved_var == HcuLaVariant.KDA
    a_width = (hv * 128) if is_kda else hv
    ba_width = hv + a_width

    if qkvzba is not None:
        if qkvzba.ndim != 2:
            raise ValueError(f"qkvzba expected 2D [B, D], got {tuple(qkvzba.shape)}")
        bsz = int(qkvzba.shape[0])
        rem = int(qkvzba.shape[1]) - 2 * hv * 128 - ba_width
        if rem <= 0 or (rem % 256) != 0:
            raise ValueError(
                f"Cannot infer num_q_heads from qkvzba shape {tuple(qkvzba.shape)} and Hv={hv}"
            )
        hq = rem // 256 if num_q_heads is None else int(num_q_heads)
        if hq <= 0 or rem != 256 * hq:
            raise ValueError(
                f"num_q_heads={hq} does not match qkvzba shape {tuple(qkvzba.shape)} and Hv={hv} (expected {rem // 256})"
            )
        q_dim = hq * 128
        v_dim = hv * 128
        q_t = qkvzba[:, :q_dim]
        k_t = qkvzba[:, q_dim : 2 * q_dim]
        v_t = qkvzba[:, 2 * q_dim : 2 * q_dim + v_dim]
        z_t: Optional[Tensor] = qkvzba[:, 2 * q_dim + v_dim : 2 * q_dim + 2 * v_dim]
        b_t = qkvzba[:, 2 * q_dim + 2 * v_dim : 2 * q_dim + 2 * v_dim + hv]
        a_t = qkvzba[:, 2 * q_dim + 2 * v_dim + hv : 2 * q_dim + 2 * v_dim + ba_width]
    elif mixed_qkvz is not None:
        if mixed_qkvz.ndim != 2:
            raise ValueError(f"mixed_qkvz expected 2D, got {tuple(mixed_qkvz.shape)}")
        bsz = int(mixed_qkvz.shape[0])
        rem = int(mixed_qkvz.shape[1]) - 2 * hv * 128
        if rem <= 0 or (rem % 256) != 0:
            raise ValueError(
                f"Cannot infer num_q_heads from mixed_qkvz {tuple(mixed_qkvz.shape)} and Hv={hv}"
            )
        hq = rem // 256 if num_q_heads is None else int(num_q_heads)
        if hq <= 0 or rem != 256 * hq:
            raise ValueError(
                f"num_q_heads={hq} does not match mixed_qkvz shape {tuple(mixed_qkvz.shape)} and Hv={hv} (expected {rem // 256})"
            )
        q_dim = hq * 128
        v_dim = hv * 128
        q_t = mixed_qkvz[:, :q_dim]
        k_t = mixed_qkvz[:, q_dim : 2 * q_dim]
        v_t = mixed_qkvz[:, 2 * q_dim : 2 * q_dim + v_dim]
        z_t = mixed_qkvz[:, 2 * q_dim + v_dim : 2 * q_dim + 2 * v_dim]
        if mixed_ba is not None:
            if mixed_ba.ndim != 2 or int(mixed_ba.shape[0]) != bsz or int(mixed_ba.shape[1]) != ba_width:
                raise ValueError(
                    f"mixed_ba expected [{bsz}, {ba_width}], got {tuple(mixed_ba.shape)}"
                )
            b_t = mixed_ba[:, :hv]
            a_t = mixed_ba[:, hv : ba_width]
        else:
            if a is None or b is None:
                raise ValueError("Must pass mixed_ba or both a and b with mixed_qkvz")
            a_t, b_t = a, b
    elif mixed_qkv is not None:
        if mixed_qkv.ndim != 2:
            raise ValueError(f"mixed_qkv expected 2D, got {tuple(mixed_qkv.shape)}")
        bsz = int(mixed_qkv.shape[0])
        rem = int(mixed_qkv.shape[1]) - hv * 128
        if rem <= 0 or (rem % 256) != 0:
            raise ValueError(
                f"Cannot infer num_q_heads from mixed_qkv {tuple(mixed_qkv.shape)} and Hv={hv}"
            )
        hq = rem // 256 if num_q_heads is None else int(num_q_heads)
        if hq <= 0 or rem != 256 * hq:
            raise ValueError(
                f"num_q_heads={hq} does not match mixed_qkv shape {tuple(mixed_qkv.shape)} and Hv={hv} (expected {rem // 256})"
            )
        q_dim = hq * 128
        v_dim = hv * 128
        q_t = mixed_qkv[:, :q_dim]
        k_t = mixed_qkv[:, q_dim : 2 * q_dim]
        v_t = mixed_qkv[:, 2 * q_dim : 2 * q_dim + v_dim]
        z_t = z
        if mixed_ba is not None:
            if mixed_ba.ndim != 2 or int(mixed_ba.shape[0]) != bsz or int(mixed_ba.shape[1]) != ba_width:
                raise ValueError(
                    f"mixed_ba expected [{bsz}, {ba_width}], got {tuple(mixed_ba.shape)}"
                )
            b_t = mixed_ba[:, :hv]
            a_t = mixed_ba[:, hv : ba_width]
        else:
            if a is None or b is None:
                raise ValueError("Must pass mixed_ba or both a and b")
            a_t, b_t = a, b
    else:
        if q is None or k is None or v is None or a is None or b is None:
            raise ValueError(
                "Must supply qkvzba, mixed_qkvz, mixed_qkv, or explicit q, k, v, a, b"
            )
        if q.ndim not in (2, 3):
            raise ValueError(f"q must be 2D or 3D, got {tuple(q.shape)}")
        bsz = int(q.shape[0])
        if q.ndim == 2:
            if int(q.shape[1]) <= 0 or (int(q.shape[1]) % 128) != 0:
                raise ValueError(f"q expected [B, Hq * 128], got {tuple(q.shape)}")
            inferred_hq = int(q.shape[1]) // 128
        else:
            inferred_hq = int(q.shape[1])
        hq = inferred_hq if num_q_heads is None else int(num_q_heads)
        if hq <= 0:
            raise ValueError(f"num_q_heads must be positive, got {hq}")
        q_t, k_t, v_t, z_t, a_t, b_t = q, k, v, z, a, b

    if hq <= 0 or hv <= 0 or (hv % hq) != 0:
        raise ValueError(f"num_value_heads={hv} must be a positive multiple of num_q_heads={hq}")

    q_in, q_rs = _prep_sdec_2d_or_3d_bf16(q_t, "q", bsz, hq)
    k_in, k_rs = _prep_sdec_2d_or_3d_bf16(k_t, "k", bsz, hq)
    v_in, v_rs = _prep_sdec_2d_or_3d_bf16(v_t, "v", bsz, hv)
    if z_t is not None:
        z_in, z_rs = _prep_sdec_2d_or_3d_bf16(z_t, "z", bsz, hv)
        z_ptr = _tensor_ptr(z_in)
    else:
        z_rs, z_ptr = 0, 0

    a_in, a_rs, a_is_f32 = _prep_sdec_ab(a_t, "a", bsz, a_width, allow_3d_hv_128=is_kda)
    b_in, b_rs, b_is_f32 = _prep_sdec_ab(b_t, "b", bsz, hv)
    if a_is_f32 != b_is_f32:
        a_in = a_in.reshape(bsz, a_width).to(torch.float32).contiguous()
        b_in = b_in.to(torch.float32).contiguous()
        a_rs = a_width
        b_rs = hv
        a_is_f32 = True

    if a_log.numel() != hv:
        raise ValueError(f"a_log expected {hv} elements, got shape {tuple(a_log.shape)}")
    a_log_in = (
        a_log
        if (a_log.dtype == torch.float32 and a_log.is_contiguous())
        else a_log.to(torch.float32).contiguous()
    )
    if dt_bias.numel() != a_width:
        raise ValueError(f"dt_bias expected {a_width} elements, got shape {tuple(dt_bias.shape)}")
    if dt_bias.dtype == torch.float32:
        dt_is_f32 = True
        dt_in = dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()
    elif dt_bias.dtype == torch.bfloat16:
        dt_is_f32 = False
        dt_in = dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()
    else:
        raise TypeError(f"dt_bias must be BF16 or FP32, got {dt_bias.dtype}")

    flags = 0
    if silu_activation:
        flags |= int(HcuLaSuperDecodeFlags.CONV_SILU)
    if use_qk_l2norm:
        flags |= int(HcuLaSuperDecodeFlags.USE_QK_L2NORM)
    if norm_before_gate:
        flags |= int(HcuLaSuperDecodeFlags.NORM_BEFORE_GATE)
    if ssm_is_bf16:
        flags |= int(HcuLaSuperDecodeFlags.SSM_IS_BF16)
    if a_is_f32:
        flags |= int(HcuLaSuperDecodeFlags.AB_IS_FP32)
    if dt_is_f32:
        flags |= int(HcuLaSuperDecodeFlags.DT_BIAS_IS_FP32)

    conv_dim = 2 * hq * 128 + hv * 128
    cb_in = None
    if conv_state is None or conv_weight is None:
        flags |= int(HcuLaSuperDecodeFlags.SKIP_CONV)
        cs_ptr = cw_ptr = cb_ptr = 0
        cs_slot_st = cs_dim_st = cs_tok_st = cw_dim_st = cw_tok_st = 0
        conv_width = 4
    else:
        if conv_state.dtype == torch.float32:
            flags |= int(HcuLaSuperDecodeFlags.CONV_STATE_IS_FP32)
        elif conv_state.dtype != torch.bfloat16:
            raise TypeError(f"conv_state must be BF16 or FP32, got {conv_state.dtype}")
        if conv_state.ndim != 3:
            raise ValueError(
                f"conv_state must be 3D [slots, conv_dim, W-1] or [slots, W-1, conv_dim], got {tuple(conv_state.shape)}"
            )
        cs_slot_st = int(conv_state.stride(0))
        if int(conv_state.shape[1]) == conv_dim:
            state_len = int(conv_state.shape[2])
            cs_dim_st = int(conv_state.stride(1))
            cs_tok_st = int(conv_state.stride(2))
        elif int(conv_state.shape[2]) == conv_dim:
            state_len = int(conv_state.shape[1])
            cs_tok_st = int(conv_state.stride(1))
            cs_dim_st = int(conv_state.stride(2))
        else:
            raise ValueError(
                f"conv_state shape {tuple(conv_state.shape)} does not match conv_dim={conv_dim}"
            )
        cs_ptr = _tensor_ptr(conv_state)

        cw = (
            conv_weight.squeeze(1)
            if (conv_weight.ndim == 3 and int(conv_weight.shape[1]) == 1)
            else conv_weight
        )
        if cw.ndim != 2 or int(cw.shape[0]) != conv_dim:
            raise ValueError(
                f"conv_weight expected [{conv_dim}, W] or [{conv_dim}, 1, W], got {tuple(conv_weight.shape)}"
            )
        conv_width = int(cw.shape[1])
        if state_len < conv_width - 1:
            raise ValueError(
                f"conv_state state_len={state_len} < conv_width-1={conv_width - 1}"
            )
        if cw.dtype == torch.float32:
            flags |= int(HcuLaSuperDecodeFlags.CONV_W_IS_FP32)
        elif cw.dtype != torch.bfloat16:
            raise TypeError(f"conv_weight must be BF16 or FP32, got {cw.dtype}")
        cw_dim_st = int(cw.stride(0))
        cw_tok_st = int(cw.stride(1))
        cw_ptr = _tensor_ptr(cw)

        if conv_bias is not None:
            if conv_bias.numel() != conv_dim:
                raise ValueError(
                    f"conv_bias expected {conv_dim} elements, got shape {tuple(conv_bias.shape)}"
                )
            if conv_bias.dtype == torch.float32:
                flags |= int(HcuLaSuperDecodeFlags.CONV_BIAS_IS_FP32)
            elif conv_bias.dtype != torch.bfloat16:
                raise TypeError(f"conv_bias must be BF16 or FP32, got {conv_bias.dtype}")
            cb_in = conv_bias if conv_bias.is_contiguous() else conv_bias.contiguous()
            cb_ptr = _tensor_ptr(cb_in)
        else:
            cb_ptr = 0

    nw_in = None
    if norm_weight is not None:
        nw_in, nw_is_f32, nw_shared = _prepare_rmsnorm_weight(norm_weight, hv)
        if nw_is_f32:
            flags |= int(HcuLaSuperDecodeFlags.NORM_W_IS_FP32)
        if nw_shared:
            flags |= int(HcuLaSuperDecodeFlags.NORM_W_SHARED)
        nw_ptr = _tensor_ptr(nw_in)
    else:
        nw_ptr = 0

    idx_in, idx_is_i32 = _prep_sdec_cache_indices(cache_indices, bsz)
    if idx_is_i32:
        flags |= int(HcuLaSuperDecodeFlags.IDX_IS_I32)
    idx_ptr = _tensor_ptr(idx_in)

    if out is not None:
        if (
            out.dtype != torch.bfloat16
            or out.numel() != bsz * hv * 128
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"out must be contiguous BF16 with {bsz * hv * 128} elems, got {out.dtype} {tuple(out.shape)}"
            )
        o_buf = out
    else:
        o_buf = torch.empty((bsz, hv, 128), dtype=torch.bfloat16, device=q_in.device)

    p: HcuLaSuperDecodeParams = lib.super_decode_params_init()
    p.variant = int(resolved_var)
    p.flags = int(flags)
    p.q_ptr = _tensor_ptr(q_in)
    p.k_ptr = _tensor_ptr(k_in)
    p.v_ptr = _tensor_ptr(v_in)
    p.z_ptr = z_ptr
    p.a_ptr = _tensor_ptr(a_in)
    p.b_ptr = _tensor_ptr(b_in)
    p.a_log_ptr = _tensor_ptr(a_log_in)
    p.dt_bias_ptr = _tensor_ptr(dt_in)
    p.conv_state_ptr = cs_ptr
    p.conv_weight_ptr = cw_ptr
    p.conv_bias_ptr = cb_ptr
    p.ssm_state_ptr = _tensor_ptr(pool_tensor)
    p.norm_weight_ptr = nw_ptr
    p.cache_indices_ptr = idx_ptr
    p.out_ptr = _tensor_ptr(o_buf)
    p.q_row_stride_elems = q_rs
    p.k_row_stride_elems = k_rs
    p.v_row_stride_elems = v_rs
    p.z_row_stride_elems = z_rs
    p.a_row_stride_elems = a_rs
    p.b_row_stride_elems = b_rs
    p.out_row_stride_elems = hv * 128
    p.conv_state_slot_stride_elems = cs_slot_st
    p.conv_state_dim_stride_elems = cs_dim_st
    p.conv_state_tok_stride_elems = cs_tok_st
    p.conv_w_dim_stride_elems = cw_dim_st
    p.conv_w_tok_stride_elems = cw_tok_st
    p.ssm_slot_stride_elems = ssm_slot_stride
    p.batch_size = bsz
    p.num_query_heads = hq
    p.num_value_heads = hv
    p.num_state_slots = num_slots
    p.conv_width = conv_width
    p.num_xcds = int(num_xcds)
    p.scale = 0.0 if scale is None else float(scale)
    p.l2norm_eps = float(l2norm_eps)
    p.rms_eps = float(rms_eps)

    stream_val = _resolve_stream_arg(q_in.device, stream)
    st = lib.super_decode_run(p, stream_val)
    _keepalive = (cb_in, nw_in, idx_in, a_log_in, dt_in)
    del _keepalive
    lib.check_status(st, context="hcu_la_super_decode_run")
    return o_buf


__all__ = [
    "bwd_op",
    "derive_total_chunks",
    "extend_inplace_op",
    "fwd_op",
    "qk_l2norm_bwd",
    "qk_l2norm_fwd",
    "recurrent_op",
    "rmsnorm_gated",
    "rmsnorm_gated_quant_fp8",
    "super_decode",
]
