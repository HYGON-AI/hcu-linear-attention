# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""High-level `fla`-compatible training entrypoints backed by `hcu_linear_attn::fwd/bwd`.

Provides:
- `chunk_gated_delta_rule` / `fused_recurrent_gated_delta_rule` (`HCU_LA_VARIANT_GDN`)
- `chunk_kda` / `fused_recurrent_kda` (`HCU_LA_VARIANT_KDA`)
- `chunk_mamba2` (`HCU_LA_VARIANT_MAMBA2`)
- `chunk_gdp` (`HCU_LA_VARIANT_GDP`)
- `chunk_gdn2` / `fused_recurrent_gdn2` (`HCU_LA_VARIANT_GDN2`)

All chunkwise entrypoints default to `checkpoint_mode=HcuLaCkptMode.NONE_RECOMPUTE` (`0 B` cross-layer saved
factor buffers) and route through `torch.library.custom_op` (`fwd_op` + `register_autograd` -> `bwd_op`).
`fused_recurrent_gdn2` routes dense inference (`1 <= T <= 16`, no grad) directly to the zero-workspace
`hcu_linear_attn::recurrent` custom op and falls back cleanly to `chunk_gdn2` for training, varlen, or `T > 16`.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

from ._c_api import (
    HCU_LA_MAX_VERIFY_TOKENS,
    HcuLaCkptMode,
    HcuLaFlags,
    HcuLaVariant,
    resolve_ckpt_mode,
)
from .ops import fwd_op, recurrent_op


def _resolve_l2norm(use_qk_l2norm_in_kernel: bool, use_qk_l2norm: Optional[bool]) -> bool:
    if use_qk_l2norm is not None:
        return bool(use_qk_l2norm)
    return bool(use_qk_l2norm_in_kernel)


def _resolve_scale(scale: Optional[float]) -> Tuple[float, int]:
    if scale is None:
        return 0.0, 0
    s = float(scale)
    if s == 0.0:
        return 0.0, int(HcuLaFlags.LITERAL_ZERO_SCALE)
    return s, 0


def _normalize_varlen_inputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Optional[Tensor],
    beta: Optional[Tensor],
    write_w: Optional[Tensor] = None,
    z_gate: Optional[Tensor] = None,
) -> Tuple[bool, Tensor, Tensor, Tensor, Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
    was_3d = q.ndim == 3
    if was_3d:
        q4 = q.unsqueeze(0)
        k4 = k.unsqueeze(0)
        v4 = v.unsqueeze(0)
        g4 = g.unsqueeze(0) if (g is not None and g.ndim in (2, 3)) else g
        b4 = beta.unsqueeze(0) if (beta is not None and beta.ndim in (2, 3)) else beta
        w4 = write_w.unsqueeze(0) if (write_w is not None and write_w.ndim == 3) else write_w
        z4 = z_gate.unsqueeze(0) if (z_gate is not None and z_gate.ndim == 3) else z_gate
        return True, q4, k4, v4, g4, b4, w4, z4
    if q.ndim != 4:
        raise ValueError(f"Expected 4D [B, T, Hq, K] or varlen 3D [T, Hq, K] q, got shape={tuple(q.shape)}")
    return False, q, k, v, g, beta, write_w, z_gate


def _run_chunk_variant(
    *,
    variant: HcuLaVariant,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Optional[Tensor],
    beta: Optional[Tensor],
    write_w: Optional[Tensor] = None,
    d_skip: Optional[Tensor] = None,
    z_gate: Optional[Tensor] = None,
    d_skip_per_channel: bool = False,
    scale: Optional[float] = None,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm: bool = False,
    l2norm_eps: float = 1e-6,
    cu_seqlens: Optional[Tensor] = None,
    chunk_offsets: Optional[Tensor] = None,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    checkpoint_mode: Union[int, str, HcuLaCkptMode] = HcuLaCkptMode.NONE_RECOMPUTE,
    state_v_first: bool = False,
    auto_cp: bool = False,
    extra_flags: int = 0,
    householder_steps: int = 1,
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]:
    was_3d, q4, k4, v4, g4, b4, w4, z4 = _normalize_varlen_inputs(q, k, v, g, beta, write_w, z_gate)
    is_varlen = cu_seqlens is not None
    ckpt = resolve_ckpt_mode(checkpoint_mode)

    eff_scale, scale_flag = _resolve_scale(scale)
    flags = int(extra_flags) | scale_flag
    if state_v_first:
        flags |= int(HcuLaFlags.STATE_V_FIRST)
    if use_qk_l2norm:
        flags |= int(HcuLaFlags.USE_QK_L2NORM)
    if auto_cp:
        flags |= int(HcuLaFlags.AUTO_CP)

    o4, final_state, _f0, _f1, _sh, _cp = fwd_op(
        q4,
        k4,
        v4,
        g4,
        b4,
        w4,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        None,  # cache_indices
        None,  # has_initial_state
        None,  # a_log
        None,  # dt_bias
        None,  # raw_a
        None,  # raw_b
        d_skip,
        z4,
        int(variant),
        int(ckpt),
        flags,
        eff_scale,
        float(l2norm_eps),
        1.0,
        20.0,
        0.0,
        int(householder_steps),
        is_varlen,
        0,
        0,
        bool(output_final_state),
        int(num_xcds),
        int(execution_cu_limit),
        bool(d_skip_per_channel),
        list(host_cu_seqlens) if host_cu_seqlens is not None else None,
    )
    o_out = o4.squeeze(0) if was_3d else o4
    ht_out = final_state if output_final_state else None
    return o_out, ht_out


def chunk_gated_delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[Tensor] = None,
    *,
    use_qk_l2norm: Optional[bool] = None,
    l2norm_eps: float = 1e-6,
    checkpoint_mode: Union[int, str, HcuLaCkptMode] = HcuLaCkptMode.NONE_RECOMPUTE,
    state_v_first: bool = False,
    auto_cp: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    chunk_offsets: Optional[Tensor] = None,
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]:
    """FLA-compatible Gated DeltaNet (`GDN`, `C=32`, `K=V=128`) chunkwise training entrypoint."""
    return _run_chunk_variant(
        variant=HcuLaVariant.GDN,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm=_resolve_l2norm(use_qk_l2norm_in_kernel, use_qk_l2norm),
        l2norm_eps=l2norm_eps,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        host_cu_seqlens=host_cu_seqlens,
        checkpoint_mode=checkpoint_mode,
        state_v_first=state_v_first,
        auto_cp=auto_cp,
        num_xcds=num_xcds,
        execution_cu_limit=execution_cu_limit,
    )


def chunk_kda(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[Tensor] = None,
    *,
    use_qk_l2norm: Optional[bool] = None,
    l2norm_eps: float = 1e-6,
    safe_gate: bool = False,
    g_is_cumsum_log2: bool = False,
    checkpoint_mode: Union[int, str, HcuLaCkptMode] = HcuLaCkptMode.NONE_RECOMPUTE,
    state_v_first: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    chunk_offsets: Optional[Tensor] = None,
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]:
    """FLA-compatible Kimi Delta Attention (`KDA`, `C=32`, `K=V=128`) chunkwise training entrypoint.

    By default (`g_is_cumsum_log2=False`), `g` is per-token natural-log decay `g <= 0` (`[B, T, Hv, 128]`),
    matching `fla.ops.kda.chunk_kda`.
    """
    extra = 0
    if not g_is_cumsum_log2:
        extra |= int(HcuLaFlags.FUSE_RAW_GATE)
    if safe_gate:
        extra |= int(HcuLaFlags.SAFE_GATE)
    return _run_chunk_variant(
        variant=HcuLaVariant.KDA,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm=_resolve_l2norm(use_qk_l2norm_in_kernel, use_qk_l2norm),
        l2norm_eps=l2norm_eps,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        host_cu_seqlens=host_cu_seqlens,
        checkpoint_mode=checkpoint_mode,
        state_v_first=state_v_first,
        extra_flags=extra,
        num_xcds=num_xcds,
        execution_cu_limit=execution_cu_limit,
    )


def chunk_mamba2(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Optional[Tensor] = None,
    *,
    d_skip: Optional[Tensor] = None,
    z_gate: Optional[Tensor] = None,
    d_skip_per_channel: bool = False,
    scale: Optional[float] = None,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_qk_l2norm: Optional[bool] = None,
    l2norm_eps: float = 1e-6,
    cu_seqlens: Optional[Tensor] = None,
    checkpoint_mode: Union[int, str, HcuLaCkptMode] = HcuLaCkptMode.NONE_RECOMPUTE,
    state_v_first: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    chunk_offsets: Optional[Tensor] = None,
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]:
    """FLA-compatible Mamba-2 SSD (`MAMBA2`, `C=32`, `K,V in {64,128}`) chunkwise training entrypoint."""
    return _run_chunk_variant(
        variant=HcuLaVariant.MAMBA2,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        d_skip=d_skip,
        z_gate=z_gate,
        d_skip_per_channel=d_skip_per_channel,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm=_resolve_l2norm(use_qk_l2norm_in_kernel, use_qk_l2norm),
        l2norm_eps=l2norm_eps,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        host_cu_seqlens=host_cu_seqlens,
        checkpoint_mode=checkpoint_mode,
        state_v_first=state_v_first,
        num_xcds=num_xcds,
        execution_cu_limit=execution_cu_limit,
    )


def chunk_gdp(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    *,
    householder_steps: Optional[int] = None,
    allow_neg_eigval: bool = False,
    scale: Optional[float] = None,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_qk_l2norm: Optional[bool] = None,
    l2norm_eps: float = 1e-6,
    cu_seqlens: Optional[Tensor] = None,
    checkpoint_mode: Union[int, str, HcuLaCkptMode] = HcuLaCkptMode.NONE_RECOMPUTE,
    state_v_first: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    chunk_offsets: Optional[Tensor] = None,
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]:
    """FLA-compatible Gated DeltaProduct (`GDP`, `K=V=128`, `n_h in {2,3,4}`) chunkwise training entrypoint.

    Accepts `k, v` either flattened as `[B, T * n_h, H, 128]` or structured as `[B, T, n_h, H, 128]`
    (and `beta` as `[B, T * n_h, Hv]` or `[B, T, n_h, Hv]`).
    """
    # Normalize optional 5D [B, T, n_h, H, D] step layout into 4D [B, T * n_h, H, D]
    if k.ndim == 5:
        nh = int(k.shape[2]) if householder_steps is None else int(householder_steps)
        k_flat = k.reshape(k.shape[0], k.shape[1] * k.shape[2], k.shape[3], k.shape[4])
        v_flat = v.reshape(v.shape[0], v.shape[1] * v.shape[2], v.shape[3], v.shape[4]) if v.ndim == 5 else v
        beta_flat = beta.reshape(beta.shape[0], beta.shape[1] * beta.shape[2], beta.shape[3]) if beta.ndim == 4 else beta
    elif k.ndim == 4 and q.ndim == 3:
        # Varlen 3D q [T, Hq, K] with 4D k [T, n_h, Hq, K]
        nh = int(k.shape[1]) if householder_steps is None else int(householder_steps)
        k_flat = k.reshape(k.shape[0] * k.shape[1], k.shape[2], k.shape[3])
        v_flat = v.reshape(v.shape[0] * v.shape[1], v.shape[2], v.shape[3]) if v.ndim == 4 else v
        beta_flat = beta.reshape(beta.shape[0] * beta.shape[1], beta.shape[2]) if beta.ndim == 3 else beta
    else:
        q_tok = int(q.shape[0]) if q.ndim == 3 else int(q.shape[1])
        k_tok = int(k.shape[0]) if k.ndim == 3 else int(k.shape[1])
        if householder_steps is None:
            if q_tok <= 0 or k_tok % q_tok != 0:
                raise ValueError(f"Cannot infer GDP householder_steps from q={tuple(q.shape)}, k={tuple(k.shape)}")
            nh = k_tok // q_tok
        else:
            nh = int(householder_steps)
        k_flat, v_flat, beta_flat = k, v, beta

    if nh not in (2, 3, 4):
        raise ValueError(f"GDP requires householder_steps (n_h) in {{2, 3, 4}}, got {nh}")

    extra = int(HcuLaFlags.ALLOW_NEG_EIGVAL) if allow_neg_eigval else 0
    return _run_chunk_variant(
        variant=HcuLaVariant.GDP,
        q=q,
        k=k_flat,
        v=v_flat,
        g=g,
        beta=beta_flat,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm=_resolve_l2norm(use_qk_l2norm_in_kernel, use_qk_l2norm),
        l2norm_eps=l2norm_eps,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        host_cu_seqlens=host_cu_seqlens,
        checkpoint_mode=checkpoint_mode,
        state_v_first=state_v_first,
        extra_flags=extra,
        householder_steps=nh,
        num_xcds=num_xcds,
        execution_cu_limit=execution_cu_limit,
    )


def _resolve_gdn2_gates(
    beta: Optional[Tensor],
    erase_b: Optional[Tensor],
    write_w: Optional[Tensor],
    fn_name: str,
) -> Tuple[Tensor, Tensor]:
    if beta is not None and erase_b is not None:
        raise ValueError(f"{fn_name}: pass only one of `beta` or `erase_b`, not both")
    eff_beta = beta if beta is not None else erase_b
    if eff_beta is None:
        raise ValueError(f"{fn_name} requires channel-wise erase gate `beta` (or `erase_b`)")
    if write_w is None:
        raise ValueError(f"{fn_name} requires channel-wise write gate `write_w`")
    return eff_beta, write_w


def chunk_gdn2(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Optional[Tensor] = None,
    write_w: Optional[Tensor] = None,
    *,
    erase_b: Optional[Tensor] = None,
    safe_gate: bool = False,
    allow_neg_eigval: bool = False,
    fuse_beta_sigmoid: bool = False,
    scale: Optional[float] = None,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_qk_l2norm: Optional[bool] = None,
    l2norm_eps: float = 1e-6,
    cu_seqlens: Optional[Tensor] = None,
    checkpoint_mode: Union[int, str, HcuLaCkptMode] = HcuLaCkptMode.NONE_RECOMPUTE,
    state_v_first: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    chunk_offsets: Optional[Tensor] = None,
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]:
    """FLA-compatible GDN-2 (`HCU_LA_VARIANT_GDN2`, channel decay `g`, erase `beta`/`b`, write `write_w`/`w`).

    Inputs:
    - `q`: `[B, T, Hq, 128]` (or varlen 3D `[T, Hq, 128]`) BF16
    - `k`: `[B, T, Hq, 128]` (or `[T, Hq, 128]`) BF16
    - `v`: `[B, T, Hv, 128]` (or `[T, Hv, 128]`) BF16
    - `g`: `[B, T, Hv, 128]` (or `[T, Hv, 128]`) FP32 per-channel natural-log decay (`g <= 0`)
    - `beta` (alias `erase_b`): `[B, T, Hv, 128]` (or `[T, Hv, 128]`) FP32 channel-wise erase gate
    - `write_w`: `[B, T, Hv, 128]` (or `[T, Hv, 128]`) FP32 channel-wise write gate
    """
    eff_beta, eff_w = _resolve_gdn2_gates(beta, erase_b, write_w, "chunk_gdn2")
    extra = 0
    if safe_gate:
        extra |= int(HcuLaFlags.SAFE_GATE)
    if allow_neg_eigval:
        extra |= int(HcuLaFlags.ALLOW_NEG_EIGVAL)
    if fuse_beta_sigmoid:
        extra |= int(HcuLaFlags.FUSE_BETA_SIGMOID)
    return _run_chunk_variant(
        variant=HcuLaVariant.GDN2,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=eff_beta,
        write_w=eff_w,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm=_resolve_l2norm(use_qk_l2norm_in_kernel, use_qk_l2norm),
        l2norm_eps=l2norm_eps,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        host_cu_seqlens=host_cu_seqlens,
        checkpoint_mode=checkpoint_mode,
        state_v_first=state_v_first,
        extra_flags=extra,
        num_xcds=num_xcds,
        execution_cu_limit=execution_cu_limit,
    )


def fused_recurrent_gdn2(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Optional[Tensor] = None,
    write_w: Optional[Tensor] = None,
    *,
    erase_b: Optional[Tensor] = None,
    safe_gate: bool = False,
    allow_neg_eigval: bool = False,
    fuse_beta_sigmoid: bool = False,
    scale: Optional[float] = None,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_qk_l2norm: Optional[bool] = None,
    l2norm_eps: float = 1e-6,
    cu_seqlens: Optional[Tensor] = None,
    state_v_first: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    num_xcds: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]:
    """FLA-compatible fused recurrent GDN-2 (`HCU_LA_VARIANT_GDN2`) entrypoint.

    - For dense inference (`cu_seqlens is None`, `1 <= T <= 16`, no autograd needed), dispatches
      directly to the zero-workspace / zero-LDS `hcu_linear_attn::recurrent` custom op (HIP Graph safe).
    - For training (`requires_grad=True`), varlen (`cu_seqlens is not None`), or `T > 16`, seamlessly
      delegates to `chunk_gdn2` (`I3` zero-saved-factor autograd).
    """
    eff_beta, eff_w = _resolve_gdn2_gates(beta, erase_b, write_w, "fused_recurrent_gdn2")
    eff_l2norm = _resolve_l2norm(use_qk_l2norm_in_kernel, use_qk_l2norm)

    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, g, eff_beta, eff_w, initial_state)
    )
    was_3d, q4, k4, v4, g4, b4, w4, _z4 = _normalize_varlen_inputs(q, k, v, g, eff_beta, eff_w, None)
    b, t_seq, _hq, dk = q4.shape
    hv = int(v4.shape[2])
    dv = int(v4.shape[3])

    if needs_grad or cu_seqlens is not None or t_seq < 1 or t_seq > HCU_LA_MAX_VERIFY_TOKENS:
        if inplace_final_state and needs_grad:
            raise ValueError("fused_recurrent_gdn2: inplace_final_state=True is not supported with autograd")
        need_ht = output_final_state or (inplace_final_state and initial_state is not None)
        o_out, ht_out = chunk_gdn2(
            q,
            k,
            v,
            g,
            eff_beta,
            eff_w,
            safe_gate=safe_gate,
            allow_neg_eigval=allow_neg_eigval,
            fuse_beta_sigmoid=fuse_beta_sigmoid,
            scale=scale,
            initial_state=initial_state,
            output_final_state=need_ht,
            use_qk_l2norm=eff_l2norm,
            l2norm_eps=l2norm_eps,
            cu_seqlens=cu_seqlens,
            state_v_first=state_v_first,
            host_cu_seqlens=host_cu_seqlens,
            num_xcds=num_xcds,
        )
        if inplace_final_state and initial_state is not None and ht_out is not None:
            initial_state.copy_(ht_out.to(dtype=initial_state.dtype))
            return o_out, (initial_state if output_final_state else None)
        return o_out, (ht_out if output_final_state else None)

    eff_scale, scale_flag = _resolve_scale(scale)
    flags = scale_flag
    if state_v_first:
        flags |= int(HcuLaFlags.STATE_V_FIRST)
    if eff_l2norm:
        flags |= int(HcuLaFlags.USE_QK_L2NORM)
    if safe_gate:
        flags |= int(HcuLaFlags.SAFE_GATE)
    if allow_neg_eigval:
        flags |= int(HcuLaFlags.ALLOW_NEG_EIGVAL)
    if fuse_beta_sigmoid:
        flags |= int(HcuLaFlags.FUSE_BETA_SIGMOID)

    if initial_state is None:
        has_init = torch.zeros((b,), dtype=torch.uint8, device=q4.device)
        state_in: Optional[Tensor] = None
        if output_final_state or t_seq > 1:
            h_shape = (b, hv, dv, dk) if state_v_first else (b, hv, dk, dv)
            state_out: Optional[Tensor] = torch.empty(h_shape, dtype=torch.float32, device=q4.device)
            commit_final = True
        else:
            state_out = None
            commit_final = False
    else:
        expected_h = (b, hv, dv, dk) if state_v_first else (b, hv, dk, dv)
        if tuple(initial_state.shape) != expected_h:
            raise ValueError(
                f"fused_recurrent_gdn2: expected initial_state {expected_h}, got {tuple(initial_state.shape)}"
            )
        has_init = None
        state_in = initial_state
        if inplace_final_state:
            s0, s1, s2, s3 = initial_state.stride()
            min_slot = hv * dk * dv
            inner_ok = (
                s3 == 1
                and s2 == int(initial_state.shape[3])
                and s1 == int(initial_state.shape[2]) * int(initial_state.shape[3])
                and s0 >= min_slot
                and (s0 % 2 == 0)
            )
            if not inner_ok:
                raise ValueError(
                    "fused_recurrent_gdn2: inplace_final_state=True requires contiguous inner (Hv, K/V, V/K) "
                    "dims and even slot stride on initial_state"
                )
            state_out = initial_state
            commit_final = True
        elif output_final_state or t_seq > 1:
            state_out = torch.empty(
                tuple(initial_state.shape), dtype=initial_state.dtype, device=initial_state.device
            )
            commit_final = True
        else:
            state_out = None
            commit_final = False

    o4 = recurrent_op(
        q4,
        k4,
        v4,
        g4,
        b4,
        state_in,
        int(HcuLaVariant.GDN2),
        flags,
        eff_scale,
        float(l2norm_eps),
        1.0,
        20.0,
        0.0,
        1,
        commit_final,
        int(num_xcds),
        False,
        w4,
        state_out,
        None,
        None,
        None,
        has_init,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    o_out = o4.squeeze(0) if was_3d else o4
    ht_out = state_out if output_final_state else None
    return o_out, ht_out


def fused_recurrent_gated_delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = True,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    *,
    use_qk_l2norm: Optional[bool] = None,
    l2norm_eps: float = 1e-6,
    cu_seqlens: Optional[Tensor] = None,
    state_v_first: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    num_xcds: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]:
    """FLA-compatible fused recurrent GDN (`HCU_LA_VARIANT_GDN`) entrypoint.

    - Dense `T == 1` inference (`no_grad`, `cu_seqlens is None`): dispatches directly to the
      zero-workspace / zero-LDS `hcu_linear_attn::recurrent` custom op (HIP Graph safe).
    - Training (`requires_grad=True`), varlen (`cu_seqlens is not None`), or `T > 1`: delegates
      cleanly to `chunk_gated_delta_rule`.
    """
    eff_l2norm = _resolve_l2norm(use_qk_l2norm_in_kernel, use_qk_l2norm)
    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, g, beta, initial_state)
    )
    was_3d = q.ndim == 3
    if was_3d and cu_seqlens is None:
        # 3D [B, Hq, 128] single-step decode convenience layout
        q4 = q.unsqueeze(1)
        k4 = k.unsqueeze(1)
        v4 = v.unsqueeze(1)
        g4 = g.unsqueeze(1) if g.ndim == 2 else g
        b4 = beta.unsqueeze(1) if beta.ndim == 2 else beta
        squeeze_t1 = True
    else:
        was_3d, q4, k4, v4, g4, b4, _w4, _z4 = _normalize_varlen_inputs(q, k, v, g, beta)
        squeeze_t1 = False

    b, t_seq, _hq, dk = q4.shape
    hv = int(v4.shape[2])
    dv = int(v4.shape[3])

    if needs_grad or cu_seqlens is not None or t_seq != 1:
        if inplace_final_state and needs_grad:
            raise ValueError(
                "fused_recurrent_gated_delta_rule: inplace_final_state=True is not supported with autograd"
            )
        need_ht = output_final_state or (inplace_final_state and initial_state is not None)
        o_out, ht_out = chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=need_ht,
            use_qk_l2norm=eff_l2norm,
            l2norm_eps=l2norm_eps,
            cu_seqlens=cu_seqlens,
            state_v_first=state_v_first,
            host_cu_seqlens=host_cu_seqlens,
            num_xcds=num_xcds,
        )
        if inplace_final_state and initial_state is not None and ht_out is not None:
            initial_state.copy_(ht_out.to(dtype=initial_state.dtype))
            return o_out, (initial_state if output_final_state else None)
        return o_out, (ht_out if output_final_state else None)

    eff_scale, scale_flag = _resolve_scale(scale)
    flags = scale_flag
    if state_v_first:
        flags |= int(HcuLaFlags.STATE_V_FIRST)
    if eff_l2norm:
        flags |= int(HcuLaFlags.USE_QK_L2NORM)

    if initial_state is None:
        h_shape = (b, hv, dv, dk) if state_v_first else (b, hv, dk, dv)
        state_in = torch.zeros(h_shape, dtype=torch.float32, device=q4.device)
        state_out: Optional[Tensor] = state_in
    else:
        expected_h = (b, hv, dv, dk) if state_v_first else (b, hv, dk, dv)
        if tuple(initial_state.shape) != expected_h:
            raise ValueError(
                f"fused_recurrent_gated_delta_rule: expected initial_state {expected_h}, got {tuple(initial_state.shape)}"
            )
        state_in = initial_state
        if inplace_final_state:
            state_out = initial_state
        else:
            state_out = torch.empty(
                tuple(initial_state.shape), dtype=initial_state.dtype, device=initial_state.device
            )

    o4 = recurrent_op(
        q4,
        k4,
        v4,
        g4,
        b4,
        state_in,
        int(HcuLaVariant.GDN),
        flags,
        eff_scale,
        float(l2norm_eps),
        1.0,
        20.0,
        0.0,
        1,
        True,
        int(num_xcds),
        False,
        None,
        state_out,
        None,
    )
    if squeeze_t1:
        o_out = o4.squeeze(1)
    else:
        o_out = o4.squeeze(0) if was_3d else o4
    return o_out, (state_out if output_final_state else None)


def fused_recurrent_kda(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = True,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    *,
    use_qk_l2norm: Optional[bool] = None,
    l2norm_eps: float = 1e-6,
    safe_gate: bool = False,
    cu_seqlens: Optional[Tensor] = None,
    state_v_first: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    num_xcds: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]:
    """FLA-compatible fused recurrent KDA (`HCU_LA_VARIANT_KDA`) entrypoint.

    - Dense `1 <= T <= 16` inference (`no_grad`, `cu_seqlens is None`): dispatches directly to the
      zero-workspace / zero-LDS `hcu_linear_attn::recurrent` custom op (HIP Graph safe).
    - Training (`requires_grad=True`), varlen (`cu_seqlens is not None`), or `T > 16`: delegates
      cleanly to `chunk_kda`.
    """
    eff_l2norm = _resolve_l2norm(use_qk_l2norm_in_kernel, use_qk_l2norm)
    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, g, beta, initial_state)
    )
    was_3d = q.ndim == 3
    if was_3d and cu_seqlens is None:
        q4 = q.unsqueeze(1)
        k4 = k.unsqueeze(1)
        v4 = v.unsqueeze(1)
        g4 = g.unsqueeze(1) if g.ndim == 3 else g
        b4 = beta.unsqueeze(1) if beta.ndim == 2 else beta
        squeeze_t1 = True
    else:
        was_3d, q4, k4, v4, g4, b4, _w4, _z4 = _normalize_varlen_inputs(q, k, v, g, beta)
        squeeze_t1 = False

    b, t_seq, _hq, dk = q4.shape
    hv = int(v4.shape[2])
    dv = int(v4.shape[3])

    if needs_grad or cu_seqlens is not None or t_seq < 1 or t_seq > HCU_LA_MAX_VERIFY_TOKENS:
        if inplace_final_state and needs_grad:
            raise ValueError("fused_recurrent_kda: inplace_final_state=True is not supported with autograd")
        need_ht = output_final_state or (inplace_final_state and initial_state is not None)
        o_out, ht_out = chunk_kda(
            q,
            k,
            v,
            g,
            beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=need_ht,
            use_qk_l2norm=eff_l2norm,
            l2norm_eps=l2norm_eps,
            safe_gate=safe_gate,
            cu_seqlens=cu_seqlens,
            state_v_first=state_v_first,
            host_cu_seqlens=host_cu_seqlens,
            num_xcds=num_xcds,
        )
        if inplace_final_state and initial_state is not None and ht_out is not None:
            initial_state.copy_(ht_out.to(dtype=initial_state.dtype))
            return o_out, (initial_state if output_final_state else None)
        return o_out, (ht_out if output_final_state else None)

    eff_scale, scale_flag = _resolve_scale(scale)
    flags = scale_flag
    if state_v_first:
        flags |= int(HcuLaFlags.STATE_V_FIRST)
    if eff_l2norm:
        flags |= int(HcuLaFlags.USE_QK_L2NORM)
    if safe_gate:
        flags |= int(HcuLaFlags.SAFE_GATE)

    if initial_state is None:
        has_init: Optional[Tensor] = torch.zeros((b,), dtype=torch.uint8, device=q4.device)
        state_in: Optional[Tensor] = None
        if output_final_state or t_seq > 1:
            h_shape = (b, hv, dv, dk) if state_v_first else (b, hv, dk, dv)
            state_out: Optional[Tensor] = torch.empty(h_shape, dtype=torch.float32, device=q4.device)
            commit_final = True
        else:
            state_out = None
            commit_final = False
    else:
        expected_h = (b, hv, dv, dk) if state_v_first else (b, hv, dk, dv)
        if tuple(initial_state.shape) != expected_h:
            raise ValueError(
                f"fused_recurrent_kda: expected initial_state {expected_h}, got {tuple(initial_state.shape)}"
            )
        has_init = None
        state_in = initial_state
        if inplace_final_state:
            state_out = initial_state
            commit_final = True
        elif output_final_state or t_seq > 1:
            state_out = torch.empty(
                tuple(initial_state.shape), dtype=initial_state.dtype, device=initial_state.device
            )
            commit_final = True
        else:
            state_out = None
            commit_final = False

    o4 = recurrent_op(
        q4,
        k4,
        v4,
        g4,
        b4,
        state_in,
        int(HcuLaVariant.KDA),
        flags,
        eff_scale,
        float(l2norm_eps),
        1.0,
        20.0,
        0.0,
        1,
        commit_final,
        int(num_xcds),
        False,
        None,
        state_out,
        None,
        None,
        None,
        has_init,
    )
    if squeeze_t1:
        o_out = o4.squeeze(1)
    else:
        o_out = o4.squeeze(0) if was_3d else o4
    return o_out, (state_out if output_final_state else None)


__all__ = [
    "chunk_gated_delta_rule",
    "chunk_gdn2",
    "chunk_gdp",
    "chunk_kda",
    "chunk_mamba2",
    "fused_recurrent_gated_delta_rule",
    "fused_recurrent_gdn2",
    "fused_recurrent_kda",
]
