# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""SGLang `HybridLinearAttn` & `MambaPool` backend adapter for `hcu-linear-attention` (`gfx936`/`gfx938`).

Supports:
- `MambaPool` paged state tensors (`[num_slots, Hv, K, V]` K-first or `[num_slots, Hv, V, K]` V-first,
  FP32 or BF16, `cache_indices` `int32`/`int64` with `-1` skip sentinel, optional extra slot stride).
- `extend()`: Prefill & chunked prefill with mixed prefix-cache batches (`has_initial_state` device
  mask, `cu_seqlens` / `query_start_loc`, `cache_indices`, optional `use_qk_l2norm`, in-place pool update).
- `decode()`: Single-token `T=1` decode (`0 B` workspace, `0 B` LDS, zero host sync, HIP Graph safe,
  zero-copy strided Q/K/V and optional fused `a_log`/`dt_bias`/`raw_a`/`raw_b` gating).
- `target_verify()`: Speculative linear MTP chain & EAGLE tree (`parent_token_idx` / `retrieve_parent_token`,
  `intermediate_states_out` / `intermediate_states_buffer`, `commit_final_to_pool=False/True`,
  `0 B` workspace, `0 B` LDS, HIP Graph safe).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

from ._c_api import (
    HCU_LA_MAX_VERIFY_TOKENS,
    HcuLaFlags,
    HcuLaVariant,
    resolve_variant,
)
from .ops import extend_inplace_op, recurrent_op, super_decode as _super_decode_op


@dataclass
class MambaPool:
    """Typed wrapper around an SGLang `MambaPool` paged state tensor."""

    ssm_states: Tensor
    state_v_first: bool = False

    @classmethod
    def allocate(
        cls,
        num_slots: int,
        num_value_heads: int,
        head_dim_k: int = 128,
        head_dim_v: int = 128,
        *,
        dtype: torch.dtype = torch.float32,
        state_v_first: bool = False,
        slot_stride_elems: Optional[int] = None,
        device: Optional[Union[str, torch.device]] = None,
        zero_init: bool = True,
    ) -> "MambaPool":
        if dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"MambaPool state dtype must be float32 or bfloat16, got {dtype}")
        min_slot_elems = num_value_heads * head_dim_k * head_dim_v
        inner_shape = (
            (num_value_heads, head_dim_v, head_dim_k)
            if state_v_first
            else (num_value_heads, head_dim_k, head_dim_v)
        )
        if slot_stride_elems is None or slot_stride_elems == min_slot_elems:
            fn = torch.zeros if zero_init else torch.empty
            buf = fn((num_slots, *inner_shape), dtype=dtype, device=device)
            return cls(ssm_states=buf, state_v_first=state_v_first)

        if slot_stride_elems < min_slot_elems or (slot_stride_elems % 2 != 0):
            raise ValueError(
                f"slot_stride_elems ({slot_stride_elems}) must be even and >= {min_slot_elems}"
            )
        fn = torch.zeros if zero_init else torch.empty
        raw = fn((num_slots, slot_stride_elems), dtype=dtype, device=device)
        view = raw.as_strided(
            size=(num_slots, *inner_shape),
            stride=(slot_stride_elems, inner_shape[1] * inner_shape[2], inner_shape[2], 1),
        )
        return cls(ssm_states=view, state_v_first=state_v_first)

    @property
    def num_slots(self) -> int:
        return int(self.ssm_states.shape[0])

    @property
    def dtype(self) -> torch.dtype:
        return self.ssm_states.dtype

    @property
    def slot_stride_elems(self) -> int:
        return int(self.ssm_states.stride(0))


def _resolve_scale_and_flag(scale: Optional[float]) -> Tuple[float, int]:
    if scale is None:
        return 0.0, 0
    s = float(scale)
    if s == 0.0:
        return 0.0, int(HcuLaFlags.LITERAL_ZERO_SCALE)
    return s, 0


def _normalize_extend_4d(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay_g: Optional[Tensor],
    beta: Optional[Tensor],
    write_w: Optional[Tensor],
    z_gate: Optional[Tensor],
) -> Tuple[bool, Tensor, Tensor, Tensor, Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
    """Accept SGLang packed 3D `[T, H, D]` or 4D `[B, T, H, D]` tensors without copying."""
    was_3d = q.ndim == 3
    if was_3d:
        q4 = q.unsqueeze(0)
        k4 = k.unsqueeze(0)
        v4 = v.unsqueeze(0)
        g4 = decay_g.unsqueeze(0) if (decay_g is not None and decay_g.ndim in (2, 3)) else decay_g
        b4 = beta.unsqueeze(0) if (beta is not None and beta.ndim in (2, 3)) else beta
        w4 = write_w.unsqueeze(0) if (write_w is not None and write_w.ndim == 3) else write_w
        z4 = z_gate.unsqueeze(0) if (z_gate is not None and z_gate.ndim == 3) else z_gate
        return True, q4, k4, v4, g4, b4, w4, z4
    if q.ndim != 4:
        raise ValueError(f"extend expects 3D [T, Hq, K] or 4D [B, T, Hq, K] q, got shape={tuple(q.shape)}")
    return False, q, k, v, decay_g, beta, write_w, z_gate


def _normalize_decode_4d(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay_g: Optional[Tensor],
    beta: Optional[Tensor],
    raw_a: Optional[Tensor],
    raw_b: Optional[Tensor],
    write_w: Optional[Tensor],
    z_gate: Optional[Tensor],
) -> Tuple[
    bool,
    Tensor,
    Tensor,
    Tensor,
    Optional[Tensor],
    Optional[Tensor],
    Optional[Tensor],
    Optional[Tensor],
    Optional[Tensor],
    Optional[Tensor],
]:
    """Accept 3D `[B, H, D]` or 4D `[B, 1, H, D]` decode tensors while preserving row strides."""
    was_3d = q.ndim == 3
    if was_3d:
        q4 = q.unsqueeze(1)
        k4 = k.unsqueeze(1)
        v4 = v.unsqueeze(1)
        g4 = decay_g.unsqueeze(1) if (decay_g is not None and decay_g.ndim in (2, 3)) else decay_g
        b4 = beta.unsqueeze(1) if (beta is not None and beta.ndim in (2, 3)) else beta
        ra4 = raw_a.unsqueeze(1) if (raw_a is not None and raw_a.ndim in (2, 3)) else raw_a
        rb4 = raw_b.unsqueeze(1) if (raw_b is not None and raw_b.ndim in (2, 3)) else raw_b
        w4 = write_w.unsqueeze(1) if (write_w is not None and write_w.ndim == 3) else write_w
        z4 = z_gate.unsqueeze(1) if (z_gate is not None and z_gate.ndim == 3) else z_gate
        return True, q4, k4, v4, g4, b4, ra4, rb4, w4, z4
    if q.ndim != 4 or q.shape[1] != 1:
        raise ValueError(f"decode expects [B, Hq, K] or [B, 1, Hq, K] q, got shape={tuple(q.shape)}")
    return False, q, k, v, decay_g, beta, raw_a, raw_b, write_w, z_gate


def _normalize_verify_4d(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay_g: Optional[Tensor],
    beta: Optional[Tensor],
    raw_a: Optional[Tensor],
    raw_b: Optional[Tensor],
    write_w: Optional[Tensor],
    z_gate: Optional[Tensor],
    parent_token_idx: Optional[Tensor],
    query_tokens_per_seq: Optional[int],
    householder_steps: int,
) -> Tuple[
    bool,
    int,
    int,
    Tensor,
    Tensor,
    Tensor,
    Optional[Tensor],
    Optional[Tensor],
    Optional[Tensor],
    Optional[Tensor],
    Optional[Tensor],
    Optional[Tensor],
    Optional[Tensor],
]:
    """Accept 4D `[B, T_q, H, D]` or SGLang flat 3D `[B * T_q, H, D]` with `query_tokens_per_seq`."""
    was_3d = q.ndim == 3
    if was_3d:
        if query_tokens_per_seq is None or query_tokens_per_seq < 1:
            raise ValueError("3D [B*T_q, Hq, K] target_verify requires query_tokens_per_seq (or cache_steps) >= 1")
        tq = int(query_tokens_per_seq)
        total_rows = int(q.shape[0])
        if total_rows % tq != 0:
            raise ValueError(f"q.shape[0]={total_rows} is not divisible by query_tokens_per_seq={tq}")
        b = total_rows // tq
        kv_tq = tq * householder_steps
        q4 = q.view(b, tq, q.shape[1], q.shape[2])
        k4 = k.view(b, kv_tq, k.shape[1], k.shape[2])
        v4 = v.view(b, kv_tq, v.shape[1], v.shape[2])

        def _unflat(x: Optional[Tensor], steps: int) -> Optional[Tensor]:
            if x is None:
                return None
            if x.shape[0] == b * steps:
                return x.view(b, steps, *x.shape[1:])
            return x

        g4 = _unflat(decay_g, tq)
        b4 = _unflat(beta, kv_tq)
        ra4 = _unflat(raw_a, tq)
        rb4 = _unflat(raw_b, kv_tq)
        w4 = _unflat(write_w, tq)
        z4 = _unflat(z_gate, tq)
        p_idx = parent_token_idx.view(b, tq) if (parent_token_idx is not None and parent_token_idx.ndim == 1) else parent_token_idx
        return True, b, tq, q4, k4, v4, g4, b4, ra4, rb4, w4, z4, p_idx

    if q.ndim != 4:
        raise ValueError(f"target_verify expects 4D [B, T_q, Hq, K] or 3D [B*T_q, Hq, K], got {tuple(q.shape)}")
    b, tq = int(q.shape[0]), int(q.shape[1])
    p_idx = parent_token_idx.view(b, tq) if (parent_token_idx is not None and parent_token_idx.ndim == 1) else parent_token_idx
    return False, b, tq, q, k, v, decay_g, beta, raw_a, raw_b, write_w, z_gate, p_idx


class HybridLinearAttnAdapter:
    """SGLang `HybridLinearAttn` adapter backed by `hcu-linear-attention` (`gfx936`/`gfx938`).

    Drop-in compatible with SGLang's `MambaPool`, `GDNKernelDispatcher`, and `KDAKernelDispatcher`
    conventions (`extend`, `decode`, `target_verify`), while supporting all 5 unified C11 variants.
    """

    def __init__(
        self,
        variant: Union[int, str, HcuLaVariant] = HcuLaVariant.GDN,
        *,
        state_v_first: bool = False,
        use_qk_l2norm: bool = False,
        l2norm_eps: float = 1e-6,
        scale: Optional[float] = None,
        householder_steps: int = 1,
        allow_neg_eigval: bool = False,
        safe_gate: bool = False,
        fuse_beta_sigmoid: bool = False,
        lower_bound: float = 0.0,
        softplus_beta: float = 1.0,
        softplus_threshold: float = 20.0,
        num_xcds: int = 0,
        execution_cu_limit: int = 0,
    ) -> None:
        self.variant = resolve_variant(variant)
        self.state_v_first = bool(state_v_first)
        self.use_qk_l2norm = bool(use_qk_l2norm)
        self.l2norm_eps = float(l2norm_eps)
        self.scale = scale
        self.householder_steps = int(householder_steps)
        self.allow_neg_eigval = bool(allow_neg_eigval)
        self.safe_gate = bool(safe_gate)
        self.fuse_beta_sigmoid = bool(fuse_beta_sigmoid)
        self.lower_bound = float(lower_bound)
        self.softplus_beta = float(softplus_beta)
        self.softplus_threshold = float(softplus_threshold)
        self.num_xcds = int(num_xcds)
        self.execution_cu_limit = int(execution_cu_limit)

    def _base_flags(
        self,
        *,
        state_v_first: Optional[bool],
        use_qk_l2norm: Optional[bool],
        allow_neg_eigval: Optional[bool],
        safe_gate: Optional[bool],
        fuse_beta_sigmoid: Optional[bool] = None,
    ) -> int:
        flags = 0
        if self.state_v_first if state_v_first is None else state_v_first:
            flags |= int(HcuLaFlags.STATE_V_FIRST)
        if self.use_qk_l2norm if use_qk_l2norm is None else use_qk_l2norm:
            flags |= int(HcuLaFlags.USE_QK_L2NORM)
        if self.allow_neg_eigval if allow_neg_eigval is None else allow_neg_eigval:
            flags |= int(HcuLaFlags.ALLOW_NEG_EIGVAL)
        if self.safe_gate if safe_gate is None else safe_gate:
            flags |= int(HcuLaFlags.SAFE_GATE)
        if self.fuse_beta_sigmoid if fuse_beta_sigmoid is None else fuse_beta_sigmoid:
            flags |= int(HcuLaFlags.FUSE_BETA_SIGMOID)
        return flags

    def extend(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Optional[Tensor],
        beta: Optional[Tensor],
        *,
        ssm_states: Union[Tensor, MambaPool],
        cache_indices: Tensor,
        cu_seqlens: Optional[Tensor] = None,
        query_start_loc: Optional[Tensor] = None,
        chunk_offsets: Optional[Tensor] = None,
        host_cu_seqlens: Optional[Sequence[int]] = None,
        has_initial_state: Optional[Tensor] = None,
        use_qk_l2norm: Optional[bool] = None,
        scale: Optional[float] = None,
        state_v_first: Optional[bool] = None,
        raw_gate: Optional[bool] = None,
        a_log: Optional[Tensor] = None,
        A_log: Optional[Tensor] = None,
        dt_bias: Optional[Tensor] = None,
        raw_a: Optional[Tensor] = None,
        raw_b: Optional[Tensor] = None,
        d_skip: Optional[Tensor] = None,
        z_gate: Optional[Tensor] = None,
        d_skip_per_channel: bool = False,
        write_w: Optional[Tensor] = None,
        allow_neg_eigval: Optional[bool] = None,
        safe_gate: Optional[bool] = None,
        fuse_beta_sigmoid: Optional[bool] = None,
        total_chunks: int = 0,
    ) -> Tensor:
        """SGLang `EXTEND` (prefill / chunked prefill) updating paged `MambaPool` in-place."""
        pool_tensor = ssm_states.ssm_states if isinstance(ssm_states, MambaPool) else ssm_states
        eff_v_first = (
            ssm_states.state_v_first
            if (isinstance(ssm_states, MambaPool) and state_v_first is None)
            else state_v_first
        )

        eff_cu = cu_seqlens if cu_seqlens is not None else query_start_loc
        eff_a_log = a_log if a_log is not None else A_log

        was_3d, q4, k4, v4, g4, b4, w4, z4 = _normalize_extend_4d(q, k, v, g, beta, write_w, z_gate)
        is_varlen = eff_cu is not None

        eff_scale, scale_flag = _resolve_scale_and_flag(self.scale if scale is None else scale)
        flags = (
            self._base_flags(
                state_v_first=eff_v_first,
                use_qk_l2norm=use_qk_l2norm,
                allow_neg_eigval=allow_neg_eigval,
                safe_gate=safe_gate,
                fuse_beta_sigmoid=fuse_beta_sigmoid,
            )
            | scale_flag
        )
        # For KDA EXTEND, raw natural-log `g` is the SGLang default (`raw_gate=True`).
        if self.variant == HcuLaVariant.KDA:
            if raw_gate is None or raw_gate:
                flags |= int(HcuLaFlags.FUSE_RAW_GATE)
        elif raw_gate or eff_a_log is not None:
            flags |= int(HcuLaFlags.FUSE_RAW_GATE)

        o4 = extend_inplace_op(
            q4,
            k4,
            v4,
            g4,
            b4,
            pool_tensor,
            eff_cu,
            chunk_offsets,
            cache_indices,
            has_initial_state,
            int(self.variant),
            flags,
            eff_scale,
            self.l2norm_eps,
            self.softplus_beta,
            self.softplus_threshold,
            self.lower_bound,
            self.householder_steps,
            is_varlen,
            0,
            int(total_chunks),
            self.num_xcds,
            self.execution_cu_limit,
            d_skip_per_channel,
            w4,
            eff_a_log,
            dt_bias,
            raw_a,
            raw_b,
            d_skip,
            z4,
            list(host_cu_seqlens) if host_cu_seqlens is not None else None,
        )
        return o4.squeeze(0) if was_3d else o4

    def decode(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Optional[Tensor] = None,
        beta: Optional[Tensor] = None,
        *,
        ssm_states: Union[Tensor, MambaPool],
        cache_indices: Optional[Tensor] = None,
        write_cache_indices: Optional[Tensor] = None,
        state_out: Optional[Tensor] = None,
        has_initial_state: Optional[Tensor] = None,
        a: Optional[Tensor] = None,
        b: Optional[Tensor] = None,
        a_log: Optional[Tensor] = None,
        A_log: Optional[Tensor] = None,
        dt_bias: Optional[Tensor] = None,
        fuse_beta_sigmoid: Optional[bool] = None,
        use_qk_l2norm: Optional[bool] = None,
        scale: Optional[float] = None,
        state_v_first: Optional[bool] = None,
        allow_neg_eigval: Optional[bool] = None,
        safe_gate: Optional[bool] = None,
        lower_bound: Optional[float] = None,
        d_skip: Optional[Tensor] = None,
        z_gate: Optional[Tensor] = None,
        d_skip_per_channel: bool = False,
        write_w: Optional[Tensor] = None,
        commit_final_to_pool: bool = True,
    ) -> Tensor:
        """SGLang `DECODE` (`T=1`, `0 B` workspace, `0 B` LDS, HIP Graph safe)."""
        pool_tensor = ssm_states.ssm_states if isinstance(ssm_states, MambaPool) else ssm_states
        eff_v_first = (
            ssm_states.state_v_first
            if (isinstance(ssm_states, MambaPool) and state_v_first is None)
            else state_v_first
        )
        eff_a_log = a_log if a_log is not None else A_log
        eff_lb = self.lower_bound if lower_bound is None else float(lower_bound)

        eff_scale, scale_flag = _resolve_scale_and_flag(self.scale if scale is None else scale)
        flags = (
            self._base_flags(
                state_v_first=eff_v_first,
                use_qk_l2norm=use_qk_l2norm,
                allow_neg_eigval=allow_neg_eigval,
                safe_gate=safe_gate,
                fuse_beta_sigmoid=fuse_beta_sigmoid,
            )
            | scale_flag
        )

        # Harmonize SGLang fused-gating `(a, b, A_log, dt_bias)` vs precomputed `(g, beta)`
        raw_a = a
        raw_b = b
        decay_g = g
        eff_beta = beta
        if eff_a_log is not None:
            flags |= int(HcuLaFlags.FUSE_RAW_GATE)
            if self.variant == HcuLaVariant.KDA:
                # KDA recurrent reads raw gate input from decay_g_ptr and beta from beta_ptr
                if decay_g is None and raw_a is not None:
                    decay_g = raw_a
                    raw_a = None
                if eff_beta is None and raw_b is not None:
                    eff_beta = raw_b
                    raw_b = None
                    flags |= int(HcuLaFlags.FUSE_BETA_SIGMOID)
            else:
                if raw_a is None and decay_g is not None:
                    raw_a = decay_g
                    decay_g = None
                if raw_b is None and eff_beta is not None:
                    raw_b = eff_beta
                    eff_beta = None

        was_3d, q4, k4, v4, g4, b4, ra4, rb4, w4, z4 = _normalize_decode_4d(
            q, k, v, decay_g, eff_beta, raw_a, raw_b, write_w, z_gate
        )

        o4 = recurrent_op(
            q4,
            k4,
            v4,
            g4,
            b4,
            pool_tensor,
            int(self.variant),
            flags,
            eff_scale,
            self.l2norm_eps,
            self.softplus_beta,
            self.softplus_threshold,
            eff_lb,
            self.householder_steps,
            commit_final_to_pool,
            self.num_xcds,
            d_skip_per_channel,
            w4,
            state_out,
            None,
            cache_indices,
            write_cache_indices,
            has_initial_state,
            None,
            eff_a_log,
            dt_bias,
            ra4,
            rb4,
            d_skip,
            z4,
        )
        return o4.squeeze(1) if was_3d else o4

    def target_verify(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Optional[Tensor] = None,
        beta: Optional[Tensor] = None,
        *,
        ssm_states: Union[Tensor, MambaPool],
        cache_indices: Optional[Tensor] = None,
        write_cache_indices: Optional[Tensor] = None,
        state_out: Optional[Tensor] = None,
        has_initial_state: Optional[Tensor] = None,
        parent_token_idx: Optional[Tensor] = None,
        retrieve_parent_token: Optional[Tensor] = None,
        intermediate_states_out: Optional[Tensor] = None,
        intermediate_states_buffer: Optional[Tensor] = None,
        commit_final_to_pool: bool = False,
        query_tokens_per_seq: Optional[int] = None,
        cache_steps: Optional[int] = None,
        a: Optional[Tensor] = None,
        b: Optional[Tensor] = None,
        a_log: Optional[Tensor] = None,
        A_log: Optional[Tensor] = None,
        dt_bias: Optional[Tensor] = None,
        fuse_beta_sigmoid: Optional[bool] = None,
        use_qk_l2norm: Optional[bool] = None,
        scale: Optional[float] = None,
        state_v_first: Optional[bool] = None,
        allow_neg_eigval: Optional[bool] = None,
        safe_gate: Optional[bool] = None,
        lower_bound: Optional[float] = None,
        d_skip: Optional[Tensor] = None,
        z_gate: Optional[Tensor] = None,
        d_skip_per_channel: bool = False,
        write_w: Optional[Tensor] = None,
    ) -> Tensor:
        """SGLang `TARGET_VERIFY` (MTP chain & EAGLE tree, `T_q in [1..16]`, `0 B` WS/LDS, HIP Graph safe)."""
        pool_tensor = ssm_states.ssm_states if isinstance(ssm_states, MambaPool) else ssm_states
        eff_v_first = (
            ssm_states.state_v_first
            if (isinstance(ssm_states, MambaPool) and state_v_first is None)
            else state_v_first
        )
        eff_a_log = a_log if a_log is not None else A_log
        eff_parent = parent_token_idx if parent_token_idx is not None else retrieve_parent_token
        eff_inter = (
            intermediate_states_out
            if intermediate_states_out is not None
            else intermediate_states_buffer
        )
        eff_tq = query_tokens_per_seq if query_tokens_per_seq is not None else cache_steps
        eff_lb = self.lower_bound if lower_bound is None else float(lower_bound)

        eff_scale, scale_flag = _resolve_scale_and_flag(self.scale if scale is None else scale)
        flags = (
            self._base_flags(
                state_v_first=eff_v_first,
                use_qk_l2norm=use_qk_l2norm,
                allow_neg_eigval=allow_neg_eigval,
                safe_gate=safe_gate,
                fuse_beta_sigmoid=fuse_beta_sigmoid,
            )
            | scale_flag
        )

        raw_a = a
        raw_b = b
        decay_g = g
        eff_beta = beta
        if eff_a_log is not None:
            flags |= int(HcuLaFlags.FUSE_RAW_GATE)
            if self.variant == HcuLaVariant.KDA:
                if decay_g is None and raw_a is not None:
                    decay_g = raw_a
                    raw_a = None
                if eff_beta is None and raw_b is not None:
                    eff_beta = raw_b
                    raw_b = None
                    flags |= int(HcuLaFlags.FUSE_BETA_SIGMOID)
            else:
                if raw_a is None and decay_g is not None:
                    raw_a = decay_g
                    decay_g = None
                if raw_b is None and eff_beta is not None:
                    raw_b = eff_beta
                    eff_beta = None

        was_3d, batch_sz, tq, q4, k4, v4, g4, b4, ra4, rb4, w4, z4, p_idx = _normalize_verify_4d(
            q,
            k,
            v,
            decay_g,
            eff_beta,
            raw_a,
            raw_b,
            write_w,
            z_gate,
            eff_parent,
            eff_tq,
            self.householder_steps,
        )
        if tq < 1 or tq > HCU_LA_MAX_VERIFY_TOKENS:
            raise ValueError(f"target_verify T_q must be in [1..{HCU_LA_MAX_VERIFY_TOKENS}], got {tq}")

        o4 = recurrent_op(
            q4,
            k4,
            v4,
            g4,
            b4,
            pool_tensor,
            int(self.variant),
            flags,
            eff_scale,
            self.l2norm_eps,
            self.softplus_beta,
            self.softplus_threshold,
            eff_lb,
            self.householder_steps,
            commit_final_to_pool,
            self.num_xcds,
            d_skip_per_channel,
            w4,
            state_out,
            eff_inter,
            cache_indices,
            write_cache_indices,
            has_initial_state,
            p_idx,
            eff_a_log,
            dt_bias,
            ra4,
            rb4,
            d_skip,
            z4,
        )
        return o4.reshape(batch_sz * tq, o4.shape[2], o4.shape[3]) if was_3d else o4

    def super_decode(
        self,
        *,
        ssm_states: Union[Tensor, MambaPool],
        a_log: Optional[Tensor] = None,
        A_log: Optional[Tensor] = None,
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
        use_qk_l2norm: Optional[bool] = None,
        l2norm_eps: Optional[float] = None,
        rms_eps: float = 1e-6,
        norm_before_gate: bool = True,
        out: Optional[Tensor] = None,
        stream: Optional[object] = None,
    ) -> Tensor:
        """4-in-1 fused V-first GDN `DECODE` (`conv1d` + paged GDN + `RMSNormGated`)."""
        eff_a_log = a_log if a_log is not None else A_log
        if eff_a_log is None:
            raise ValueError("super_decode requires `a_log` (or `A_log`)")
        return _super_decode_op(
            ssm_states=ssm_states,
            a_log=eff_a_log,
            dt_bias=dt_bias,
            conv_state=conv_state,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            norm_weight=norm_weight,
            cache_indices=cache_indices,
            qkvzba=qkvzba,
            mixed_qkvz=mixed_qkvz,
            mixed_ba=mixed_ba,
            mixed_qkv=mixed_qkv,
            q=q,
            k=k,
            v=v,
            z=z,
            a=a,
            b=b,
            num_q_heads=num_q_heads,
            num_v_heads=num_v_heads,
            scale=self.scale if scale is None else scale,
            silu_activation=silu_activation,
            use_qk_l2norm=self.use_qk_l2norm if use_qk_l2norm is None else use_qk_l2norm,
            l2norm_eps=self.l2norm_eps if l2norm_eps is None else float(l2norm_eps),
            rms_eps=rms_eps,
            norm_before_gate=norm_before_gate,
            variant=self.variant,
            num_xcds=self.num_xcds,
            out=out,
            stream=stream,
        )


def extend(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Optional[Tensor],
    beta: Optional[Tensor],
    *,
    ssm_states: Union[Tensor, MambaPool],
    cache_indices: Tensor,
    variant: Union[int, str, HcuLaVariant] = HcuLaVariant.GDN,
    **kwargs,
) -> Tensor:
    """Functional SGLang `EXTEND` convenience wrapper."""
    adapter = HybridLinearAttnAdapter(variant=variant)
    return adapter.extend(
        q, k, v, g, beta, ssm_states=ssm_states, cache_indices=cache_indices, **kwargs
    )


def decode(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Optional[Tensor] = None,
    beta: Optional[Tensor] = None,
    *,
    ssm_states: Union[Tensor, MambaPool],
    variant: Union[int, str, HcuLaVariant] = HcuLaVariant.GDN,
    **kwargs,
) -> Tensor:
    """Functional SGLang `DECODE` (`T=1`, `0 B` WS/LDS) convenience wrapper."""
    adapter = HybridLinearAttnAdapter(variant=variant)
    return adapter.decode(q, k, v, g, beta, ssm_states=ssm_states, **kwargs)


def target_verify(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Optional[Tensor] = None,
    beta: Optional[Tensor] = None,
    *,
    ssm_states: Union[Tensor, MambaPool],
    variant: Union[int, str, HcuLaVariant] = HcuLaVariant.GDN,
    **kwargs,
) -> Tensor:
    """Functional SGLang `TARGET_VERIFY` (chain & EAGLE tree, `0 B` WS/LDS) convenience wrapper."""
    adapter = HybridLinearAttnAdapter(variant=variant)
    return adapter.target_verify(q, k, v, g, beta, ssm_states=ssm_states, **kwargs)


__all__ = [
    "HybridLinearAttnAdapter",
    "MambaPool",
    "decode",
    "extend",
    "target_verify",
]
