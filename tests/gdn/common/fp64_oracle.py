#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Architecture-independent FP64 oracle for FlashQLA/Gated DeltaNet.

This module intentionally does not import torch, tilelang, HIP, or the
``flash_qla`` package.  It gives the HCU implementation a small, auditable
correctness root with three independent views of the same operator:

1. the token-by-token gated delta recurrence;
2. the dense chunk algebra used by FlashQLA;
3. an explicit reverse-mode derivation of the dense chunk algebra.

The public backward helper mirrors the current low-level FlashQLA contract:
``g_cumsum`` and ``A`` are saved forward values, while the returned ``dg`` is
with respect to the public raw gate because the chunk-local reverse cumsum is
included here.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable, Iterable, NamedTuple

import numpy as np


Array = np.ndarray
PrepareHStep = Callable[
    [Array, Array, Array, Array, Array, Array],
    tuple[Array, Array],
]


class ForwardResult(NamedTuple):
    g_cumsum: Array
    A: Array
    output: Array
    final_state: Array


class BackwardResult(NamedTuple):
    dq: Array
    dk: Array
    dv: Array
    dbeta: Array
    dg_raw: Array
    dh0: Array | None


@dataclass(frozen=True)
class ChunkCache:
    q: Array
    k: Array
    v: Array
    ell: Array
    beta: Array
    h: Array
    A: Array
    e: Array
    gamma: Array
    delta: Array
    btri: Array
    f: Array
    residual: Array
    y: Array
    z: Array
    output: Array
    h_next: Array


@dataclass(frozen=True)
class BackwardDebug:
    dell: Array
    dy_output_norm: Array
    dy_state_norm: Array
    gate_direct: Array
    gate_residual: Array
    gate_state_base: Array
    gate_state_delta: Array
    gate_gamma_f: Array
    gate_gamma_z: Array


@dataclass(frozen=True)
class GateBreakdown:
    direct: Array
    residual: Array
    state_base: Array
    state_delta: Array
    gamma_f: Array
    gamma_z: Array

    def total(self) -> Array:
        return (
            self.direct
            + self.residual
            + self.state_base
            + self.state_delta
            + self.gamma_f
            + self.gamma_z
        )


@dataclass(frozen=True)
class ChunkBackward:
    dq: Array
    dk: Array
    dv: Array
    dbeta: Array
    dell: Array
    dh: Array
    dy: Array
    dy_output_norm: float
    dy_state_norm: float
    gate: GateBreakdown


def _as_fp64(x: Array) -> Array:
    return np.asarray(x, dtype=np.float64)


def _state_to_kv(x: Array, state_v_first: bool) -> Array:
    x = _as_fp64(x)
    return np.swapaxes(x, -1, -2) if state_v_first else x


def _state_from_kv(x: Array, state_v_first: bool) -> Array:
    return np.swapaxes(x, -1, -2) if state_v_first else x


def _sequence_spans(
    batch: int,
    tokens: int,
    cu_seqlens: Array | None,
) -> list[tuple[int, int, int, int]]:
    """Return ``(state_index, batch_index, start, end)`` tuples."""

    if cu_seqlens is None:
        return [(b, b, 0, tokens) for b in range(batch)]

    cu = np.asarray(cu_seqlens)
    if batch != 1:
        raise ValueError("packed varlen mode requires B=1")
    if cu.ndim != 1 or len(cu) < 2 or int(cu[0]) != 0:
        raise ValueError("cu_seqlens must be a one-dimensional prefix array")
    if (
        np.any(cu[1:] < cu[:-1])
        or np.any(cu < 0)
        or np.any(cu > tokens)
    ):
        raise ValueError(
            "cu_seqlens must be monotonic and stay inside physical T"
        )
    return [(n, 0, int(cu[n]), int(cu[n + 1])) for n in range(len(cu) - 1)]


def _validate_inputs(
    q: Array,
    k: Array,
    v: Array,
    gate: Array,
    beta: Array,
    cu_seqlens: Array | None,
) -> tuple[int, int, int, int, int, int, list[tuple[int, int, int, int]]]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must have [B,T,H,D] layout")
    if gate.ndim != 3 or beta.ndim != 3:
        raise ValueError("gate and beta must have [B,T,Hv] layout")
    if q.shape != k.shape:
        raise ValueError("q and k shapes must match")
    batch, tokens, hq, key_dim = q.shape
    if v.shape[:2] != (batch, tokens):
        raise ValueError("v batch/token dimensions must match q")
    hv, value_dim = v.shape[2:]
    if gate.shape != (batch, tokens, hv) or beta.shape != gate.shape:
        raise ValueError("gate/beta shapes must match [B,T,Hv]")
    if hv % hq != 0:
        raise ValueError("Hv must be divisible by Hq")
    spans = _sequence_spans(batch, tokens, cu_seqlens)
    return batch, tokens, hq, hv, key_dim, value_dim, spans


def _head_map(value_head: int, hq: int, hv: int) -> int:
    return value_head // (hv // hq)


def _kkt_inverse(k: Array, beta: Array) -> Array:
    gram = k @ k.T
    n0 = np.tril(beta[:, None] * gram, k=-1)
    identity = np.eye(len(k), dtype=np.float64)
    return np.linalg.solve(identity + n0, identity)


def _chunk_cache(
    q: Array,
    k: Array,
    v: Array,
    ell: Array,
    beta: Array,
    h: Array,
    scale: float,
    A: Array | None = None,
) -> ChunkCache:
    length = len(q)
    if length == 0:
        raise ValueError("empty chunks are not valid")
    if A is None:
        A = _kkt_inverse(k, beta)

    e = np.exp(ell)
    causal = np.tri(length, dtype=np.float64)
    gamma = np.exp(ell[:, None] - ell[None, :]) * causal
    delta = np.exp(ell[-1] - ell)
    btri = A * beta[None, :]
    f = gamma * btri
    residual = v - (e[:, None] * k) @ h
    y = f @ residual
    z = scale * gamma * (q @ k.T)
    output = scale * (e[:, None] * q) @ h + z @ y
    h_next = e[-1] * h + k.T @ (delta[:, None] * y)
    return ChunkCache(
        q=q,
        k=k,
        v=v,
        ell=ell,
        beta=beta,
        h=h,
        A=A,
        e=e,
        gamma=gamma,
        delta=delta,
        btri=btri,
        f=f,
        residual=residual,
        y=y,
        z=z,
        output=output,
        h_next=h_next,
    )


def flashqla_forward_fp64(
    q: Array,
    k: Array,
    v: Array,
    g_raw: Array,
    beta: Array,
    *,
    scale: float | None = None,
    initial_state: Array | None = None,
    cu_seqlens: Array | None = None,
    state_v_first: bool = False,
    chunk_size: int = 64,
) -> ForwardResult:
    """Evaluate current FlashQLA chunk algebra in FP64."""

    q, k, v = map(_as_fp64, (q, k, v))
    g_raw, beta = map(_as_fp64, (g_raw, beta))
    batch, tokens, hq, hv, key_dim, value_dim, spans = _validate_inputs(
        q, k, v, g_raw, beta, cu_seqlens
    )
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    scale = key_dim**-0.5 if scale is None else float(scale)

    num_sequences = len(spans)
    if initial_state is None:
        h0_kv = np.zeros((num_sequences, hv, key_dim, value_dim), dtype=np.float64)
    else:
        h0_kv = _state_to_kv(initial_state, state_v_first)
        if h0_kv.shape != (num_sequences, hv, key_dim, value_dim):
            raise ValueError("initial_state has the wrong shape")

    ell_out = np.zeros((batch, tokens, hv), dtype=np.float64)
    a_out = np.zeros((batch, tokens, hv, chunk_size), dtype=np.float64)
    output = np.zeros_like(v, dtype=np.float64)
    final_kv = np.zeros_like(h0_kv)

    for state_index, batch_index, seq_start, seq_end in spans:
        for value_head in range(hv):
            query_head = _head_map(value_head, hq, hv)
            h = h0_kv[state_index, value_head].copy()
            for left in range(seq_start, seq_end, chunk_size):
                right = min(left + chunk_size, seq_end)
                ell = np.cumsum(g_raw[batch_index, left:right, value_head])
                cache = _chunk_cache(
                    q[batch_index, left:right, query_head],
                    k[batch_index, left:right, query_head],
                    v[batch_index, left:right, value_head],
                    ell,
                    beta[batch_index, left:right, value_head],
                    h,
                    scale,
                )
                length = right - left
                ell_out[batch_index, left:right, value_head] = ell
                a_out[batch_index, left:right, value_head, :length] = cache.A
                output[batch_index, left:right, value_head] = cache.output
                h = cache.h_next
            final_kv[state_index, value_head] = h

    return ForwardResult(
        g_cumsum=ell_out,
        A=a_out,
        output=output,
        final_state=_state_from_kv(final_kv, state_v_first),
    )


def flashqla_token_forward_fp64(
    q: Array,
    k: Array,
    v: Array,
    g_raw: Array,
    beta: Array,
    *,
    scale: float | None = None,
    initial_state: Array | None = None,
    cu_seqlens: Array | None = None,
    state_v_first: bool = False,
) -> tuple[Array, Array]:
    """Evaluate the defining token recurrence, without chunk algebra."""

    q, k, v = map(_as_fp64, (q, k, v))
    g_raw, beta = map(_as_fp64, (g_raw, beta))
    batch, tokens, hq, hv, key_dim, value_dim, spans = _validate_inputs(
        q, k, v, g_raw, beta, cu_seqlens
    )
    scale = key_dim**-0.5 if scale is None else float(scale)
    num_sequences = len(spans)
    if initial_state is None:
        h0_kv = np.zeros((num_sequences, hv, key_dim, value_dim), dtype=np.float64)
    else:
        h0_kv = _state_to_kv(initial_state, state_v_first)
    output = np.zeros_like(v, dtype=np.float64)
    final_kv = np.zeros((num_sequences, hv, key_dim, value_dim), dtype=np.float64)

    for state_index, batch_index, seq_start, seq_end in spans:
        for value_head in range(hv):
            query_head = _head_map(value_head, hq, hv)
            h = h0_kv[state_index, value_head].copy()
            for token in range(seq_start, seq_end):
                alpha = np.exp(g_raw[batch_index, token, value_head])
                key = k[batch_index, token, query_head]
                residual = (
                    v[batch_index, token, value_head]
                    - alpha * (key @ h)
                )
                h = (
                    alpha * h
                    + beta[batch_index, token, value_head]
                    * np.outer(key, residual)
                )
                output[batch_index, token, value_head] = (
                    scale * q[batch_index, token, query_head] @ h
                )
            final_kv[state_index, value_head] = h
    return output, _state_from_kv(final_kv, state_v_first)


def flashqla_token_backward_fp64(
    q: Array,
    k: Array,
    v: Array,
    g_raw: Array,
    beta: Array,
    do: Array,
    dht: Array | None = None,
    *,
    scale: float | None = None,
    initial_state: Array | None = None,
    cu_seqlens: Array | None = None,
    state_v_first: bool = False,
) -> BackwardResult:
    """Differentiate the token recurrence without using chunk intermediates."""

    q, k, v = map(_as_fp64, (q, k, v))
    g_raw, beta, do = map(_as_fp64, (g_raw, beta, do))
    batch, tokens, hq, hv, key_dim, value_dim, spans = _validate_inputs(
        q, k, v, g_raw, beta, cu_seqlens
    )
    if do.shape != v.shape:
        raise ValueError("do must have the same shape as v/output")
    scale = key_dim**-0.5 if scale is None else float(scale)
    num_sequences = len(spans)
    if initial_state is None:
        h0_kv = np.zeros((num_sequences, hv, key_dim, value_dim), dtype=np.float64)
    else:
        h0_kv = _state_to_kv(initial_state, state_v_first)
    if dht is None:
        dht_kv = np.zeros((num_sequences, hv, key_dim, value_dim), dtype=np.float64)
    else:
        dht_kv = _state_to_kv(dht, state_v_first)

    dq = np.zeros_like(q, dtype=np.float64)
    dk = np.zeros_like(k, dtype=np.float64)
    dv = np.zeros_like(v, dtype=np.float64)
    dbeta = np.zeros_like(beta, dtype=np.float64)
    dg_raw = np.zeros_like(g_raw, dtype=np.float64)
    dh0_kv = np.zeros_like(h0_kv)

    for state_index, batch_index, seq_start, seq_end in spans:
        for value_head in range(hv):
            query_head = _head_map(value_head, hq, hv)
            h = h0_kv[state_index, value_head].copy()
            token_cache: list[tuple[int, float, Array, Array, Array, Array]] = []
            for token in range(seq_start, seq_end):
                alpha = np.exp(g_raw[batch_index, token, value_head])
                key = k[batch_index, token, query_head]
                p = alpha * h
                residual = v[batch_index, token, value_head] - key @ p
                y = beta[batch_index, token, value_head] * residual
                h_next = p + np.outer(key, y)
                token_cache.append((token, alpha, h, p, residual, y))
                h = h_next

            dh = dht_kv[state_index, value_head].copy()
            for token, alpha, h_prev, p, residual, y in reversed(token_cache):
                query = q[batch_index, token, query_head]
                key = k[batch_index, token, query_head]
                output_gradient = do[batch_index, token, value_head]
                h_current = p + np.outer(key, y)

                dq[batch_index, token, query_head] += (
                    scale * output_gradient @ h_current.T
                )
                dh += scale * np.outer(query, output_gradient)

                dk_token = dh @ y
                dy = key @ dh
                dresidual = beta[batch_index, token, value_head] * dy
                dbeta[batch_index, token, value_head] = np.sum(dy * residual)
                dv[batch_index, token, value_head] = dresidual

                dk_token -= p @ dresidual
                dp = dh - np.outer(key, dresidual)
                dg_raw[batch_index, token, value_head] = (
                    alpha * np.sum(dp * h_prev)
                )
                dh = alpha * dp
                dk[batch_index, token, query_head] += dk_token
            dh0_kv[state_index, value_head] = dh

    return BackwardResult(
        dq=dq,
        dk=dk,
        dv=dv,
        dbeta=dbeta,
        dg_raw=dg_raw,
        dh0=(
            None
            if initial_state is None
            else _state_from_kv(dh0_kv, state_v_first)
        ),
    )


def _chunk_backward(
    cache: ChunkCache,
    do: Array,
    dh_next: Array,
    scale: float,
) -> ChunkBackward:
    q = cache.q
    k = cache.k
    beta = cache.beta
    h = cache.h
    A = cache.A
    e = cache.e
    gamma = cache.gamma
    delta = cache.delta
    btri = cache.btri
    f = cache.f
    residual = cache.residual
    y = cache.y
    z = cache.z

    dy_output = z.T @ do
    dy_state = (delta[:, None] * k) @ dh_next
    dy = dy_output + dy_state

    dz = do @ y.T
    dq_direct = scale * e[:, None] * (do @ h.T)
    dh_direct = scale * (e[:, None] * q).T @ do

    dk_state = (delta[:, None] * y) @ dh_next.T
    ddelta = np.sum((k @ dh_next) * y, axis=1)

    df = dy @ residual.T
    de_residual = f.T @ dy
    dv = de_residual.copy()
    egamma = -e[:, None] * de_residual
    dk_residual = egamma @ h.T
    dh_residual = k.T @ egamma
    dh = e[-1] * dh_next + dh_direct + dh_residual

    j = np.tril(dz)
    dscore = scale * gamma * j
    dgamma_z = scale * (q @ k.T) * j
    dq_score = dscore @ k
    dk_score = dscore.T @ q

    dbtri = gamma * df
    dgamma_f = btri * df
    dA = dbtri * beta[None, :]
    dbeta_btri = np.sum(A * dbtri, axis=0)

    dn0 = np.tril(-(A.T @ dA @ A.T), k=-1)
    gram = k @ k.T
    dbeta_inverse = np.sum(dn0 * gram, axis=1)
    dgram = beta[:, None] * dn0
    dk_inverse = (dgram + dgram.T) @ k

    dq = dq_direct + dq_score
    dk = dk_state + dk_residual + dk_score + dk_inverse
    dbeta = dbeta_btri + dbeta_inverse

    gate_direct = np.sum(q * dq_direct, axis=1)
    gate_residual = np.sum(egamma * (k @ h), axis=1)
    gate_state_base = np.zeros_like(cache.ell)
    gate_state_base[-1] = e[-1] * np.sum(dh_next * h)
    t = ddelta * delta
    gate_state_delta = -t
    gate_state_delta[-1] += np.sum(t)
    ratio_f = dgamma_f * gamma
    gate_gamma_f = np.sum(ratio_f, axis=1) - np.sum(ratio_f, axis=0)
    ratio_z = dgamma_z * gamma
    gate_gamma_z = np.sum(ratio_z, axis=1) - np.sum(ratio_z, axis=0)
    gate = GateBreakdown(
        direct=gate_direct,
        residual=gate_residual,
        state_base=gate_state_base,
        state_delta=gate_state_delta,
        gamma_f=gate_gamma_f,
        gamma_z=gate_gamma_z,
    )
    return ChunkBackward(
        dq=dq,
        dk=dk,
        dv=dv,
        dbeta=dbeta,
        dell=gate.total(),
        dh=dh,
        dy=dy,
        dy_output_norm=float(np.linalg.norm(dy_output)),
        dy_state_norm=float(np.linalg.norm(dy_state)),
        gate=gate,
    )


def _b32_nominal_finite(value: Array, label: str) -> Array:
    """Check an already materialized FP32 value; do not promote its dtype."""
    if np.asarray(value).dtype != np.dtype(np.float32):
        raise ValueError(f"B32 nominal {label} must be FP32")
    if not np.isfinite(value).all():
        raise ValueError(f"B32 nominal nonfinite {label}")
    return value


def _b32_nominal_mul(left: Array, right: Array) -> Array:
    return _b32_nominal_finite(
        np.multiply(left, right, dtype=np.float32), "multiply"
    )


def _b32_nominal_add(left: Array, right: Array) -> Array:
    return _b32_nominal_finite(np.add(left, right, dtype=np.float32), "add")


def _b32_nominal_sub(left: Array, right: Array) -> Array:
    return _b32_nominal_finite(np.subtract(left, right, dtype=np.float32), "subtract")


def _b32_nominal_neg(value: Array) -> Array:
    return _b32_nominal_finite(np.negative(value, dtype=np.float32), "negate")


def _b32_nominal_exp2(argument: Array) -> Array:
    return _b32_nominal_finite(np.exp2(argument, dtype=np.float32), "exp2")


def _b32_nominal_rne(value: Array) -> Array:
    """One finite BF16 RNE boundary, returned widened to FP32, without FTZ."""
    value = np.asarray(_b32_nominal_finite(value, "BF16 input"))
    words = value.view(np.uint32)
    rounded = words + np.uint32(0x7FFF) + ((words >> 16) & np.uint32(1))
    bits = (rounded >> 16).astype(np.uint16)
    widened = (bits.astype(np.uint32) << 16).view(np.float32)
    return _b32_nominal_finite(widened, "BF16 narrowing")


def _b32_nominal_decoded_bf16(value: Array, label: str) -> Array:
    """Require caller-provided decoded BF16, rather than silently rounding it."""
    value = np.asarray(value)
    _b32_nominal_finite(value, label)
    if np.any((value.view(np.uint32) & np.uint32(0xFFFF)) != 0):
        raise ValueError(f"B32 nominal {label} must be decoded BF16 values")
    return value


def _b32_nominal_mmac(
    left: Array, right: Array, seed: Array | None = None
) -> Array:
    """NONFUSED_FP32, ascending logical k, with the seed inside every update.

    This is a source-semantic contraction, not a hardware MMAC/tree emulator.
    No independently rounded dot is added to a carried accumulator afterward.
    """
    _b32_nominal_finite(left, "contraction lhs")
    _b32_nominal_finite(right, "contraction rhs")
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
        raise ValueError("B32 nominal contraction shape mismatch")
    shape = (left.shape[0], right.shape[1])
    if seed is None:
        accumulator = np.zeros(shape, dtype=np.float32)
    else:
        _b32_nominal_finite(seed, "contraction seed")
        if seed.shape != shape:
            raise ValueError("B32 nominal contraction seed shape mismatch")
        accumulator = seed.copy()
    for inner in range(left.shape[1]):
        product = _b32_nominal_mul(left[:, inner, None], right[None, inner, :])
        accumulator = _b32_nominal_add(accumulator, product)
    return accumulator


def _b32_nominal_rows(value: Array, seed: Array | None = None) -> Array:
    """Ascending columns; a carried row seed precedes the first addition."""
    _b32_nominal_finite(value, "row reduction input")
    if value.ndim != 2:
        raise ValueError("B32 nominal row reduction requires a matrix")
    if seed is None:
        accumulator = np.zeros(value.shape[0], dtype=np.float32)
    else:
        _b32_nominal_finite(seed, "row reduction seed")
        if seed.shape != (value.shape[0],):
            raise ValueError("B32 nominal row reduction seed shape mismatch")
        accumulator = seed.copy()
    for column in range(value.shape[1]):
        accumulator = _b32_nominal_add(accumulator, value[:, column])
    return accumulator


def _b32_nominal_sum(value: Array) -> Array:
    """Zero-seeded ascending C-order scalar reduction (canonical KV order)."""
    _b32_nominal_finite(value, "scalar reduction input")
    accumulator = np.float32(0)
    for item in value.reshape(-1):
        accumulator = _b32_nominal_add(accumulator, item)
    return accumulator


def _source_semantic_saved_b32_chunk_nominal(
    q: Array,
    k: Array,
    v: Array,
    ell: Array,
    beta: Array,
    a: Array,
    do: Array,
    h: Array,
    d_entry: Array,
    scale: Array,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Complete padded32 saved-input B graph, in canonical K,V coordinates.

    The caller supplies all32 rows, including source-defined tail padding.
    Return per-Hv decoded BF16 dq/dk/dv/dbeta, FP32 dell and live FP32 D.
    Nineteen contractions follow Hopper fused_bwd.py S323-448/K471-630/
    A641-928. Named source stages below are correspondence, not ISA claims.
    """
    log2_e = np.float32(1.442695)
    gamma = _b32_nominal_exp2(_b32_nominal_mul(ell, log2_e))
    delta = _b32_nominal_exp2(
        _b32_nominal_mul(_b32_nominal_sub(ell[31], ell), log2_e)
    )
    lower_gamma = np.zeros((32, 32), dtype=np.float32)
    # The source only evaluates the causal exp2; upper entries are +0.
    for row in range(32):
        lower_gamma[row, :row + 1] = _b32_nominal_exp2(
            _b32_nominal_mul(
                _b32_nominal_sub(ell[row], ell[:row + 1]), log2_e
            )
        )
    d_old16 = _b32_nominal_rne(d_entry)
    d_scaled = _b32_nominal_mul(d_entry, gamma[31])
    carry = _b32_nominal_sum(_b32_nominal_mul(d_scaled, h))

    # A00: Pg and F preserve multiply-by-mask, including finite signed zeros.
    p = _b32_nominal_mmac(q, k.T)
    pg16 = _b32_nominal_rne(
        _b32_nominal_mul(_b32_nominal_mul(p, lower_gamma), scale)
    )
    f16 = _b32_nominal_rne(
        _b32_nominal_mul(_b32_nominal_mul(a, beta[None, :]), lower_gamma)
    )
    # K01 -> K02: delta-scaled seed stays FP32 across the second contraction.
    dy = _b32_nominal_mul(_b32_nominal_mmac(k, d_old16), delta[:, None])
    dy = _b32_nominal_mmac(pg16.T, do, dy)
    dy16 = _b32_nominal_rne(dy)
    # A03: U16 and W16 come from two separate uses of original FP32 U.
    u = _b32_nominal_mmac(k, h)
    u16 = _b32_nominal_rne(u)
    w16 = _b32_nominal_rne(
        _b32_nominal_add(_b32_nominal_mul(u, _b32_nominal_neg(gamma[:, None])), v)
    )
    # K04/K05: public dV copy does not alter the FP32 gate operand.
    dv = _b32_nominal_mmac(f16.T, dy16)
    public_dv = _b32_nominal_rne(dv)
    dvg = _b32_nominal_mul(_b32_nominal_neg(dv), gamma[:, None])
    dell = _b32_nominal_rows(_b32_nominal_mul(u16, dvg))
    dvg16 = _b32_nominal_rne(dvg)
    # A05da/A05vp/A06: dAb and p_gate remain FP32 through the X chain.
    df = _b32_nominal_mmac(dy16, w16.T)
    y16 = _b32_nominal_rne(_b32_nominal_mmac(f16, w16))
    dpg = _b32_nominal_mmac(do, y16.T)
    dab = _b32_nominal_mul(df, lower_gamma)
    p_gate = _b32_nominal_mul(pg16, dpg)
    dp16 = _b32_nominal_rne(
        _b32_nominal_mul(_b32_nominal_mul(dpg, lower_gamma), scale)
    )
    # K07/K08, then S10: gate merges precede all later dK contributions.
    dk = _b32_nominal_mul(_b32_nominal_mmac(y16, d_old16.T), delta[:, None])
    k_gate = _b32_nominal_rows(_b32_nominal_mul(k, _b32_nominal_neg(dk)))
    dell = _b32_nominal_add(dell, k_gate)
    dell[31] = _b32_nominal_sub(dell[31], _b32_nominal_sum(k_gate))
    dell[31] = _b32_nominal_add(dell[31], carry)
    # A08/A09: original Q gate occurs before the seeded A10 contribution.
    dq = _b32_nominal_mul(
        _b32_nominal_mul(_b32_nominal_mmac(do, h.T), gamma[:, None]), scale
    )
    a_gate = _b32_nominal_rows(_b32_nominal_mul(q, dq))
    q_shadow = _b32_nominal_rne(q)
    k_shadow = _b32_nominal_rne(k)
    # K09/A10/S11/K12: each carried accumulator is the actual seeded input.
    dk = _b32_nominal_mmac(dvg16, h.T, dk)
    dq = _b32_nominal_mmac(dp16, k_shadow, dq)
    public_dq = _b32_nominal_rne(dq)
    d_state = _b32_nominal_mmac(k_shadow.T, dvg16, d_scaled)
    dk = _b32_nominal_mmac(dp16.T, q_shadow, dk)
    # A11: lossless FP32 X transpose; z16 has an independent dbeta lifetime.
    z = _b32_nominal_mul(a, dab)
    z16 = _b32_nominal_rne(z)
    x = _b32_nominal_add(_b32_nominal_mul(z, beta[None, :]), p_gate)
    x_transpose = x.T.copy()
    a_gate = _b32_nominal_rows(_b32_nominal_sub(x, x_transpose), a_gate)
    dell = _b32_nominal_add(dell, a_gate)
    dbeta = _b32_nominal_rows(z16.T)
    dar16 = _b32_nominal_rne(_b32_nominal_mul(dab, beta[None, :]))
    # A13ir/A13jr/A13Gram: inverse1 crosses BF16 before the second inverse.
    inverse1_16 = _b32_nominal_rne(_b32_nominal_mmac(a.T, dar16))
    inverse2 = _b32_nominal_mmac(inverse1_16, a.T)
    gram = _b32_nominal_mmac(k_shadow, k_shadow.T)
    strict_inverse = np.zeros((32, 32), dtype=np.float32)
    for row in range(1, 32):
        strict_inverse[row, :row] = _b32_nominal_neg(inverse2[row, :row])
    dbeta = _b32_nominal_rows(_b32_nominal_mul(gram, strict_inverse), dbeta)
    public_dbeta = _b32_nominal_rne(dbeta)
    # A14: original FP32 dAt plus transpose of narrowed dAt, then dAs RNE.
    dat = _b32_nominal_mul(strict_inverse, beta[:, None])
    dat16 = _b32_nominal_rne(dat)
    das16 = _b32_nominal_rne(_b32_nominal_add(dat, dat16.T))
    # S14 then K15. D remains FP32; only next iteration's operand copy narrows.
    dog16 = _b32_nominal_rne(
        _b32_nominal_mul(_b32_nominal_mul(scale, do), gamma[:, None])
    )
    d_state = _b32_nominal_mmac(q_shadow.T, dog16, d_state)
    dk = _b32_nominal_mmac(das16, k_shadow, dk)
    public_dk = _b32_nominal_rne(dk)
    return public_dq, public_dk, public_dv, public_dbeta, dell, d_state


def _source_semantic_backward_saved_b32_nominal(
    q: Array,
    k: Array,
    v: Array,
    g_cumsum: Array,
    beta: Array,
    A: Array,
    do: Array,
    h_checkpoints_kv: Array,
    dht: Array | None = None,
    *,
    scale: float | None = None,
    initial_state: Array | None = None,
    cu_seqlens: Array | None = None,
    state_v_first: bool = False,
    use_auto_cp: bool = False,
) -> BackwardResult:
    """Private complete SAVED-INPUT nominal B32; no upstream tensor generation.

    q/k/v/beta/do/A/H must be finite decoded BF16 in FP32 storage. A is
    [B,T,Hv,32]. H is BEFORE-chunk, sequence-major packed [total_chunks,Hv,
    128,128] in canonical K,V order, regardless of state_v_first. g/dHT/h0
    are finite FP32; h0 only validates saved-input identity/return presence.
    This function does not prove H/A/g were derived consistently from h0/raw g.

    NONFUSED_FP32 uses ascending logical contraction/reduction indices and
    descending valid-token raw-g scan. Target MMAC/exp2/FMA/FTZ behavior is
    not emulated. CP is explicitly unsupported; the default FP64 API/CLI
    remains independent. Outputs representing BF16 are decoded FP32 values;
    dg_raw/dh0 retain FP32 storage, and dh0 is None when h0 is absent.
    """
    if use_auto_cp:
        raise ValueError("B32 nominal saved-input API does not support AutoCP")
    q = _b32_nominal_decoded_bf16(q, "q")
    k = _b32_nominal_decoded_bf16(k, "k")
    v = _b32_nominal_decoded_bf16(v, "v")
    beta = _b32_nominal_decoded_bf16(beta, "beta")
    A = _b32_nominal_decoded_bf16(A, "saved A")
    do = _b32_nominal_decoded_bf16(do, "dO")
    h_checkpoints_kv = _b32_nominal_decoded_bf16(h_checkpoints_kv, "saved H")
    g_cumsum = np.asarray(g_cumsum)
    _b32_nominal_finite(g_cumsum, "saved g")
    if q.ndim != 4 or v.ndim != 4 or q.shape[0] <= 0:
        raise ValueError("B32 nominal q/v require positive [B,T,H,128] dimensions")
    if q.shape[2] <= 0 or v.shape[2] <= 0:
        raise ValueError("B32 nominal Hq/Hv must be positive")
    if q.shape[3] != 128 or v.shape[3] != 128:
        raise ValueError("B32 nominal requires K=V=128")
    if cu_seqlens is not None:
        cu_seqlens = np.asarray(cu_seqlens)
        if cu_seqlens.dtype != np.dtype(np.int64):
            raise ValueError("B32 nominal cu_seqlens must be int64")
    batch, tokens, hq, hv, _, _, spans = _validate_inputs(
        q, k, v, g_cumsum, beta, cu_seqlens
    )
    if do.shape != v.shape or A.shape != (batch, tokens, hv, 32):
        raise ValueError("B32 nominal dO/A shape mismatch")
    chunk_counts = [(end - start + 31) // 32 for _, _, start, end in spans]
    if h_checkpoints_kv.shape != (sum(chunk_counts), hv, 128, 128):
        raise ValueError("B32 nominal H must be sequence-major packed KV checkpoints")
    state_shape = (len(spans), hv, 128, 128)
    if initial_state is not None:
        initial_state = np.asarray(initial_state)
        _b32_nominal_finite(initial_state, "initial_state")
        if initial_state.shape != state_shape:
            raise ValueError("B32 nominal initial_state shape mismatch")
    if dht is None:
        dht_kv = np.zeros(state_shape, dtype=np.float32)
    else:
        dht = np.asarray(dht)
        _b32_nominal_finite(dht, "dHT")
        if dht.shape != state_shape:
            raise ValueError("B32 nominal dHT shape mismatch")
        dht_kv = np.swapaxes(dht, -1, -2) if state_v_first else dht
    scale32 = np.asarray(128**-0.5 if scale is None else scale, dtype=np.float32)
    if scale32.ndim != 0:
        raise ValueError("B32 nominal scale must be a scalar")
    _b32_nominal_finite(scale32, "scale")

    # Expanded Hv outputs are narrowed before any head-group accumulation.
    expanded_dq = np.zeros((batch, tokens, hv, 128), dtype=np.float32)
    expanded_dk = np.zeros_like(expanded_dq)
    dv = np.zeros_like(v)
    dbeta = np.zeros_like(beta)
    dg_raw = np.zeros_like(g_cumsum)
    dh0_kv = np.zeros(state_shape, dtype=np.float32)
    first_checkpoint = 0
    for span, num_chunks in zip(spans, chunk_counts):
        state_index, batch_index, seq_start, seq_end = span
        for value_head in range(hv):
            query_head = _head_map(value_head, hq, hv)
            # Once per raw sequence/head; never reload this FP32 carry per chunk.
            d_state = dht_kv[state_index, value_head].copy()
            for local_chunk in range(num_chunks - 1, -1, -1):
                left = seq_start + 32 * local_chunk
                right = min(left + 32, seq_end)
                length = right - left
                q32 = np.zeros((32, 128), dtype=np.float32)
                k32 = np.zeros_like(q32)
                v32 = np.zeros_like(q32)
                do32 = np.zeros_like(q32)
                beta32 = np.zeros(32, dtype=np.float32)
                a32 = np.zeros((32, 32), dtype=np.float32)
                q32[:length] = q[batch_index, left:right, query_head]
                k32[:length] = k[batch_index, left:right, query_head]
                v32[:length] = v[batch_index, left:right, value_head]
                do32[:length] = do[batch_index, left:right, value_head]
                beta32[:length] = beta[batch_index, left:right, value_head]
                a32[:length] = A[batch_index, left:right, value_head]
                if length < 32 and np.any(a32[:length, length:].view(np.uint32) != 0):
                    raise ValueError("B32 nominal saved A invalid columns must be +0")
                ell32 = np.empty(32, dtype=np.float32)
                ell32[:length] = g_cumsum[batch_index, left:right, value_head]
                ell32[length:] = ell32[length - 1]
                h = h_checkpoints_kv[first_checkpoint + local_chunk, value_head]
                dq_chunk, dk_chunk, dv_chunk, db_chunk, dell, d_state = (
                    _source_semantic_saved_b32_chunk_nominal(
                        q32, k32, v32, ell32, beta32, a32, do32, h, d_state, scale32
                    )
                )
                if length < 32:
                    # Physical dg31 carries the terminal term; fold only once.
                    dell[length - 1] = _b32_nominal_add(dell[length - 1], dell[31])
                expanded_dq[batch_index, left:right, value_head] = dq_chunk[:length]
                expanded_dk[batch_index, left:right, value_head] = dk_chunk[:length]
                dv[batch_index, left:right, value_head] = dv_chunk[:length]
                dbeta[batch_index, left:right, value_head] = db_chunk[:length]
                scan = np.float32(0)
                for row in range(length - 1, -1, -1):
                    scan = _b32_nominal_add(scan, dell[row])
                    dg_raw[batch_index, left + row, value_head] = scan
            dh0_kv[state_index, value_head] = d_state
        first_checkpoint += num_chunks

    dq = np.zeros_like(q)
    dk = np.zeros_like(k)
    group_size = hv // hq
    for query_head in range(hq):
        if group_size == 1:
            # The outer source skips GVA here; preserve even a BF16 -0 bit.
            dq[:, :, query_head] = expanded_dq[:, :, query_head]
            dk[:, :, query_head] = expanded_dk[:, :, query_head]
            continue
        dq_sum = np.zeros((batch, tokens, 128), dtype=np.float32)
        dk_sum = np.zeros_like(dq_sum)
        for group in range(group_size):
            value_head = query_head * group_size + group
            dq_sum = _b32_nominal_add(dq_sum, expanded_dq[:, :, value_head])
            dk_sum = _b32_nominal_add(dk_sum, expanded_dk[:, :, value_head])
        dq[:, :, query_head] = _b32_nominal_rne(dq_sum)
        dk[:, :, query_head] = _b32_nominal_rne(dk_sum)
    dh0 = np.swapaxes(dh0_kv, -1, -2) if state_v_first else dh0_kv
    return BackwardResult(
        dq=dq, dk=dk, dv=dv, dbeta=dbeta, dg_raw=dg_raw,
        dh0=None if initial_state is None else dh0,
    )


def flashqla_backward_fp64(
    q: Array,
    k: Array,
    v: Array,
    g_cumsum: Array,
    beta: Array,
    A: Array,
    do: Array,
    dht: Array | None = None,
    *,
    scale: float | None = None,
    initial_state: Array | None = None,
    cu_seqlens: Array | None = None,
    state_v_first: bool = False,
    chunk_size: int = 64,
    return_debug: bool = False,
    prepare_h_step: PrepareHStep | None = None,
) -> BackwardResult | tuple[BackwardResult, BackwardDebug]:
    """Evaluate the complete low-level FlashQLA backward contract in FP64.

    ``prepare_h_step`` is an optional, independently supplied model of the
    forward prepare-H implementation.  It receives ``(k, v, ell, beta, A,
    persistent_state)`` and returns ``(public_checkpoint, next_state)``.  The
    functional-case generator uses this hook to model the official BF16
    checkpoint/X/Y and FP32-accumulator lifecycle across chunks.  The default
    remains the pure FP64 formula oracle used by finite-difference and
    recurrence proofs.
    """

    q, k, v = map(_as_fp64, (q, k, v))
    g_cumsum, beta, A, do = map(_as_fp64, (g_cumsum, beta, A, do))
    batch, tokens, hq, hv, key_dim, value_dim, spans = _validate_inputs(
        q, k, v, g_cumsum, beta, cu_seqlens
    )
    if do.shape != v.shape:
        raise ValueError("do must have the same shape as v/output")
    if A.shape != (batch, tokens, hv, chunk_size):
        raise ValueError("A must have [B,T,Hv,chunk_size] layout")
    scale = key_dim**-0.5 if scale is None else float(scale)
    num_sequences = len(spans)

    if initial_state is None:
        h0_kv = np.zeros((num_sequences, hv, key_dim, value_dim), dtype=np.float64)
    else:
        h0_kv = _state_to_kv(initial_state, state_v_first)
        if h0_kv.shape != (num_sequences, hv, key_dim, value_dim):
            raise ValueError("initial_state has the wrong shape")
    if dht is None:
        dht_kv = np.zeros((num_sequences, hv, key_dim, value_dim), dtype=np.float64)
    else:
        dht_kv = _state_to_kv(dht, state_v_first)
        if dht_kv.shape != (num_sequences, hv, key_dim, value_dim):
            raise ValueError("dht has the wrong shape")

    dq = np.zeros_like(q, dtype=np.float64)
    dk = np.zeros_like(k, dtype=np.float64)
    dv = np.zeros_like(v, dtype=np.float64)
    dbeta = np.zeros_like(beta, dtype=np.float64)
    dg_raw = np.zeros_like(g_cumsum, dtype=np.float64)
    dell_debug = np.zeros_like(g_cumsum, dtype=np.float64)
    dy_output_norm = np.zeros((batch, tokens, hv), dtype=np.float64)
    dy_state_norm = np.zeros_like(dy_output_norm)
    gate_direct = np.zeros_like(g_cumsum, dtype=np.float64)
    gate_residual = np.zeros_like(g_cumsum, dtype=np.float64)
    gate_state_base = np.zeros_like(g_cumsum, dtype=np.float64)
    gate_state_delta = np.zeros_like(g_cumsum, dtype=np.float64)
    gate_gamma_f = np.zeros_like(g_cumsum, dtype=np.float64)
    gate_gamma_z = np.zeros_like(g_cumsum, dtype=np.float64)
    dh0_kv = np.zeros_like(h0_kv)

    for state_index, batch_index, seq_start, seq_end in spans:
        for value_head in range(hv):
            query_head = _head_map(value_head, hq, hv)
            h = h0_kv[state_index, value_head].copy()
            chunks: list[tuple[int, int, ChunkCache]] = []
            for left in range(seq_start, seq_end, chunk_size):
                right = min(left + chunk_size, seq_end)
                length = right - left
                chunk_k = k[batch_index, left:right, query_head]
                chunk_v = v[batch_index, left:right, value_head]
                chunk_ell = g_cumsum[batch_index, left:right, value_head]
                chunk_beta = beta[batch_index, left:right, value_head]
                chunk_a = A[batch_index, left:right, value_head, :length]
                if prepare_h_step is None:
                    h_checkpoint = h
                    next_h = None
                else:
                    h_checkpoint, next_h = prepare_h_step(
                        chunk_k,
                        chunk_v,
                        chunk_ell,
                        chunk_beta,
                        chunk_a,
                        h,
                    )
                    h_checkpoint = _as_fp64(h_checkpoint)
                    next_h = _as_fp64(next_h)
                    if h_checkpoint.shape != h.shape or next_h.shape != h.shape:
                        raise ValueError(
                            "prepare_h_step must return checkpoint/state with "
                            "the same shape as persistent_state"
                        )
                cache = _chunk_cache(
                    q[batch_index, left:right, query_head],
                    chunk_k,
                    chunk_v,
                    chunk_ell,
                    chunk_beta,
                    h_checkpoint,
                    scale,
                    A=chunk_a,
                )
                chunks.append((left, right, cache))
                h = cache.h_next if next_h is None else next_h

            dh = dht_kv[state_index, value_head].copy()
            for left, right, cache in reversed(chunks):
                chunk_backward = _chunk_backward(
                    cache,
                    do[batch_index, left:right, value_head],
                    dh,
                    scale,
                )
                dq[batch_index, left:right, query_head] += chunk_backward.dq
                dk[batch_index, left:right, query_head] += chunk_backward.dk
                dv[batch_index, left:right, value_head] = chunk_backward.dv
                dbeta[batch_index, left:right, value_head] = chunk_backward.dbeta
                dell_debug[batch_index, left:right, value_head] = chunk_backward.dell
                dg_raw[batch_index, left:right, value_head] = np.cumsum(
                    chunk_backward.dell[::-1]
                )[::-1]
                dy_output_norm[batch_index, left:right, value_head] = (
                    chunk_backward.dy_output_norm
                )
                dy_state_norm[batch_index, left:right, value_head] = (
                    chunk_backward.dy_state_norm
                )
                gate_direct[batch_index, left:right, value_head] = (
                    chunk_backward.gate.direct
                )
                gate_residual[batch_index, left:right, value_head] = (
                    chunk_backward.gate.residual
                )
                gate_state_base[batch_index, left:right, value_head] = (
                    chunk_backward.gate.state_base
                )
                gate_state_delta[batch_index, left:right, value_head] = (
                    chunk_backward.gate.state_delta
                )
                gate_gamma_f[batch_index, left:right, value_head] = (
                    chunk_backward.gate.gamma_f
                )
                gate_gamma_z[batch_index, left:right, value_head] = (
                    chunk_backward.gate.gamma_z
                )
                dh = chunk_backward.dh
            dh0_kv[state_index, value_head] = dh

    result = BackwardResult(
        dq=dq,
        dk=dk,
        dv=dv,
        dbeta=dbeta,
        dg_raw=dg_raw,
        dh0=(
            None
            if initial_state is None
            else _state_from_kv(dh0_kv, state_v_first)
        ),
    )
    if not return_debug:
        return result
    return result, BackwardDebug(
        dell=dell_debug,
        dy_output_norm=dy_output_norm,
        dy_state_norm=dy_state_norm,
        gate_direct=gate_direct,
        gate_residual=gate_residual,
        gate_state_base=gate_state_base,
        gate_state_delta=gate_state_delta,
        gate_gamma_f=gate_gamma_f,
        gate_gamma_z=gate_gamma_z,
    )


def _relative_error(actual: float, expected: float) -> float:
    return abs(actual - expected) / max(1.0, abs(actual), abs(expected))


def _max_relative_array_error(actual: Array, expected: Array) -> float:
    denominator = np.maximum(1.0, np.maximum(np.abs(actual), np.abs(expected)))
    return float(np.max(np.abs(actual - expected) / denominator))


def _directional_fd(
    loss_fn,
    value: Array,
    direction: Array,
    epsilon: float = 1e-6,
) -> float:
    return float(
        (loss_fn(value + epsilon * direction) - loss_fn(value - epsilon * direction))
        / (2.0 * epsilon)
    )


def _unit_direction(rng: np.random.Generator, shape: Iterable[int]) -> Array:
    direction = rng.normal(size=tuple(shape))
    return direction / np.linalg.norm(direction)


def run_self_test(seed: int = 20260827) -> dict[str, float]:
    """Run dense/recurrence, VJP, tail, varlen, GVA and layout checks."""

    rng = np.random.default_rng(seed)
    batch, tokens, hq, hv, key_dim, value_dim = 1, 7, 1, 2, 5, 3
    chunk_size = 4
    scale = 0.37
    q = rng.normal(scale=0.18, size=(batch, tokens, hq, key_dim))
    k = rng.normal(scale=0.16, size=q.shape)
    v = rng.normal(scale=0.22, size=(batch, tokens, hv, value_dim))
    g_raw = -rng.uniform(0.01, 0.12, size=(batch, tokens, hv))
    beta = rng.uniform(0.12, 0.68, size=(batch, tokens, hv))
    h0 = rng.normal(scale=0.14, size=(batch, hv, key_dim, value_dim))
    do = rng.normal(scale=0.17, size=v.shape)
    dht = rng.normal(scale=0.13, size=h0.shape)

    forward = flashqla_forward_fp64(
        q,
        k,
        v,
        g_raw,
        beta,
        scale=scale,
        initial_state=h0,
        chunk_size=chunk_size,
    )
    token_output, token_state = flashqla_token_forward_fp64(
        q,
        k,
        v,
        g_raw,
        beta,
        scale=scale,
        initial_state=h0,
    )
    dense_token_output = _max_relative_array_error(forward.output, token_output)
    dense_token_state = _max_relative_array_error(forward.final_state, token_state)
    if max(dense_token_output, dense_token_state) > 2e-12:
        raise AssertionError("dense chunk forward disagrees with token recurrence")

    backward, debug = flashqla_backward_fp64(
        q,
        k,
        v,
        forward.g_cumsum,
        beta,
        forward.A,
        do,
        dht,
        scale=scale,
        initial_state=h0,
        chunk_size=chunk_size,
        return_debug=True,
    )
    if np.min(debug.dy_output_norm) <= 0 or np.min(debug.dy_state_norm) <= 0:
        raise AssertionError("the test did not activate both dY upstream paths")

    token_backward = flashqla_token_backward_fp64(
        q,
        k,
        v,
        g_raw,
        beta,
        do,
        dht,
        scale=scale,
        initial_state=h0,
    )
    chunk_token_backward = max(
        _max_relative_array_error(chunk_value, token_value)
        for chunk_value, token_value in zip(backward, token_backward)
        if chunk_value is not None
    )
    if chunk_token_backward > 3e-12:
        raise AssertionError("chunk backward disagrees with token recurrence VJP")

    gate_total = (
        debug.gate_direct
        + debug.gate_residual
        + debug.gate_state_base
        + debug.gate_state_delta
        + debug.gate_gamma_f
        + debug.gate_gamma_z
    )
    gate_sum_error = _max_relative_array_error(gate_total, debug.dell)
    ratio_conservation = 0.0
    for left in range(0, tokens, chunk_size):
        right = min(left + chunk_size, tokens)
        for route in (
            debug.gate_state_delta,
            debug.gate_gamma_f,
            debug.gate_gamma_z,
        ):
            ratio_conservation = max(
                ratio_conservation,
                float(np.max(np.abs(np.sum(route[:, left:right], axis=1)))),
            )
    if gate_sum_error > 2e-12 or ratio_conservation > 2e-12:
        raise AssertionError("six-route gate decomposition invariant failed")

    def objective(
        q_value=q,
        k_value=k,
        v_value=v,
        g_value=g_raw,
        beta_value=beta,
        h0_value=h0,
        cu_value=None,
        do_value=do,
        dht_value=dht,
    ) -> float:
        result = flashqla_forward_fp64(
            q_value,
            k_value,
            v_value,
            g_value,
            beta_value,
            scale=scale,
            initial_state=h0_value,
            cu_seqlens=cu_value,
            chunk_size=chunk_size,
        )
        return float(np.sum(result.output * do_value) + np.sum(result.final_state * dht_value))

    fd_errors: dict[str, float] = {}
    fd_inputs = {
        "q": (q, backward.dq, lambda x: objective(q_value=x)),
        "k": (k, backward.dk, lambda x: objective(k_value=x)),
        "v": (v, backward.dv, lambda x: objective(v_value=x)),
        "g_raw": (g_raw, backward.dg_raw, lambda x: objective(g_value=x)),
        "beta": (beta, backward.dbeta, lambda x: objective(beta_value=x)),
        "h0": (h0, backward.dh0, lambda x: objective(h0_value=x)),
    }
    for name, (value, gradient, loss_fn) in fd_inputs.items():
        direction = _unit_direction(rng, value.shape)
        finite_difference = _directional_fd(loss_fn, value, direction)
        analytic = float(np.sum(gradient * direction))
        fd_errors[name] = _relative_error(analytic, finite_difference)
        if fd_errors[name] > 3e-8:
            raise AssertionError(
                f"directional finite difference failed for {name}: "
                f"analytic={analytic:.12e}, fd={finite_difference:.12e}, "
                f"relative={fd_errors[name]:.3e}"
            )

    zeros_do = np.zeros_like(do)
    zeros_dht = np.zeros_like(dht)
    do_only, do_only_debug = flashqla_backward_fp64(
        q,
        k,
        v,
        forward.g_cumsum,
        beta,
        forward.A,
        do,
        None,
        scale=scale,
        initial_state=h0,
        chunk_size=chunk_size,
        return_debug=True,
    )
    dht_only, dht_only_debug = flashqla_backward_fp64(
        q,
        k,
        v,
        forward.g_cumsum,
        beta,
        forward.A,
        zeros_do,
        dht,
        scale=scale,
        initial_state=h0,
        chunk_size=chunk_size,
        return_debug=True,
    )
    linearity_errors = []
    for combined, left, right in zip(backward, do_only, dht_only):
        if combined is not None:
            linearity_errors.append(
                _max_relative_array_error(combined, left + right)
            )
    upstream_linearity = max(linearity_errors)
    if upstream_linearity > 2e-12:
        raise AssertionError("do and dht upstream paths are not linear")
    if do_only.dh0 is None or np.linalg.norm(do_only.dh0) == 0:
        raise AssertionError("do-only must still produce dh0 when H0 exists")
    if np.max(dht_only_debug.dy_output_norm) != 0:
        raise AssertionError("dht-only must have zero output path into dY")
    last_chunk_left = ((tokens - 1) // chunk_size) * chunk_size
    if np.max(do_only_debug.dy_state_norm[:, last_chunk_left:]) != 0:
        raise AssertionError("do-only final chunk must start with zero state upstream")
    if np.max(do_only_debug.dy_state_norm[:, :chunk_size]) == 0:
        raise AssertionError("future do must reach earlier chunks through dH")

    h0_vk = np.swapaxes(h0, -1, -2)
    dht_vk = np.swapaxes(dht, -1, -2)
    forward_vk = flashqla_forward_fp64(
        q,
        k,
        v,
        g_raw,
        beta,
        scale=scale,
        initial_state=h0_vk,
        state_v_first=True,
        chunk_size=chunk_size,
    )
    backward_vk = flashqla_backward_fp64(
        q,
        k,
        v,
        forward_vk.g_cumsum,
        beta,
        forward_vk.A,
        do,
        dht_vk,
        scale=scale,
        initial_state=h0_vk,
        state_v_first=True,
        chunk_size=chunk_size,
    )
    state_layout_error = max(
        _max_relative_array_error(forward.output, forward_vk.output),
        _max_relative_array_error(
            forward.final_state,
            np.swapaxes(forward_vk.final_state, -1, -2),
        ),
        _max_relative_array_error(
            backward.dh0,
            np.swapaxes(backward_vk.dh0, -1, -2),
        ),
    )
    if state_layout_error > 2e-12:
        raise AssertionError("state_v_first changes operator semantics")

    cu = np.asarray([0, 3, 7], dtype=np.int32)
    packed_h0 = rng.normal(scale=0.11, size=(2, hv, key_dim, value_dim))
    packed_dht = rng.normal(scale=0.09, size=packed_h0.shape)
    packed_forward = flashqla_forward_fp64(
        q,
        k,
        v,
        g_raw,
        beta,
        scale=scale,
        initial_state=packed_h0,
        cu_seqlens=cu,
        chunk_size=chunk_size,
    )
    packed_token_output, packed_token_state = flashqla_token_forward_fp64(
        q,
        k,
        v,
        g_raw,
        beta,
        scale=scale,
        initial_state=packed_h0,
        cu_seqlens=cu,
    )
    varlen_error = max(
        _max_relative_array_error(packed_forward.output, packed_token_output),
        _max_relative_array_error(packed_forward.final_state, packed_token_state),
    )
    if varlen_error > 2e-12:
        raise AssertionError("packed varlen boundaries leak")
    packed_backward = flashqla_backward_fp64(
        q,
        k,
        v,
        packed_forward.g_cumsum,
        beta,
        packed_forward.A,
        do,
        packed_dht,
        scale=scale,
        initial_state=packed_h0,
        cu_seqlens=cu,
        chunk_size=chunk_size,
    )

    all_direction = {
        "q": _unit_direction(rng, q.shape),
        "k": _unit_direction(rng, k.shape),
        "v": _unit_direction(rng, v.shape),
        "g": _unit_direction(rng, g_raw.shape),
        "beta": _unit_direction(rng, beta.shape),
        "h0": _unit_direction(rng, packed_h0.shape),
    }

    def packed_loss(sign: float) -> float:
        epsilon = 1e-6
        result = flashqla_forward_fp64(
            q + sign * epsilon * all_direction["q"],
            k + sign * epsilon * all_direction["k"],
            v + sign * epsilon * all_direction["v"],
            g_raw + sign * epsilon * all_direction["g"],
            beta + sign * epsilon * all_direction["beta"],
            scale=scale,
            initial_state=packed_h0 + sign * epsilon * all_direction["h0"],
            cu_seqlens=cu,
            chunk_size=chunk_size,
        )
        return float(
            np.sum(result.output * do)
            + np.sum(result.final_state * packed_dht)
        )

    packed_fd = (packed_loss(1.0) - packed_loss(-1.0)) / (2e-6)
    packed_analytic = float(
        np.sum(packed_backward.dq * all_direction["q"])
        + np.sum(packed_backward.dk * all_direction["k"])
        + np.sum(packed_backward.dv * all_direction["v"])
        + np.sum(packed_backward.dg_raw * all_direction["g"])
        + np.sum(packed_backward.dbeta * all_direction["beta"])
        + np.sum(packed_backward.dh0 * all_direction["h0"])
    )
    packed_fd_error = _relative_error(packed_analytic, packed_fd)
    if packed_fd_error > 5e-8:
        raise AssertionError("packed varlen directional finite difference failed")

    physical_tokens = tokens + 2
    q_padded = np.concatenate(
        [q, rng.normal(scale=3.0, size=(batch, 2, hq, key_dim))], axis=1
    )
    k_padded = np.concatenate(
        [k, rng.normal(scale=3.0, size=(batch, 2, hq, key_dim))], axis=1
    )
    v_padded = np.concatenate(
        [v, rng.normal(scale=3.0, size=(batch, 2, hv, value_dim))], axis=1
    )
    g_padded = np.concatenate(
        [g_raw, rng.normal(scale=3.0, size=(batch, 2, hv))], axis=1
    )
    beta_padded = np.concatenate(
        [beta, rng.normal(scale=3.0, size=(batch, 2, hv))], axis=1
    )
    do_padded = np.concatenate(
        [do, rng.normal(scale=3.0, size=(batch, 2, hv, value_dim))], axis=1
    )
    assert q_padded.shape[1] == physical_tokens and int(cu[-1]) < physical_tokens

    padding_forward = flashqla_forward_fp64(
        q_padded,
        k_padded,
        v_padded,
        g_padded,
        beta_padded,
        scale=scale,
        initial_state=packed_h0,
        cu_seqlens=cu,
        chunk_size=chunk_size,
    )
    padding_backward = flashqla_backward_fp64(
        q_padded,
        k_padded,
        v_padded,
        padding_forward.g_cumsum,
        beta_padded,
        padding_forward.A,
        do_padded,
        packed_dht,
        scale=scale,
        initial_state=packed_h0,
        cu_seqlens=cu,
        chunk_size=chunk_size,
    )
    valid_end = int(cu[-1])
    padding_valid_error = max(
        _max_relative_array_error(
            padding_forward.output[:, :valid_end], packed_forward.output
        ),
        _max_relative_array_error(
            padding_forward.final_state, packed_forward.final_state
        ),
        *(
            _max_relative_array_error(
                padded_value[:, :valid_end], packed_value
            )
            for padded_value, packed_value in zip(
                padding_backward[:-1], packed_backward[:-1]
            )
        ),
        _max_relative_array_error(padding_backward.dh0, packed_backward.dh0),
    )
    padding_zero_error = max(
        float(np.max(np.abs(padding_forward.output[:, valid_end:]))),
        float(np.max(np.abs(padding_forward.g_cumsum[:, valid_end:]))),
        float(np.max(np.abs(padding_forward.A[:, valid_end:]))),
        *(
            float(np.max(np.abs(value[:, valid_end:])))
            for value in padding_backward[:-1]
        ),
    )
    if padding_valid_error > 2e-12 or padding_zero_error != 0.0:
        raise AssertionError(
            "physical packed padding influenced valid rows or was not zeroed"
        )

    return {
        "dense_token_output": dense_token_output,
        "dense_token_state": dense_token_state,
        "chunk_token_backward": chunk_token_backward,
        "gate_route_sum": gate_sum_error,
        "gate_ratio_conservation": ratio_conservation,
        **{f"fd_{name}": error for name, error in fd_errors.items()},
        "upstream_linearity": upstream_linearity,
        "state_layout": state_layout_error,
        "varlen_dense_token": varlen_error,
        "varlen_fd": packed_fd_error,
        "physical_padding_valid": padding_valid_error,
        "physical_padding_zero": padding_zero_error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run the FP64 gate suite")
    parser.add_argument("--seed", type=int, default=20260827)
    args = parser.parse_args()
    if not args.self_test:
        parser.print_help()
        return 0
    metrics = run_self_test(args.seed)
    for name, value in metrics.items():
        print(f"PASS {name}={value:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
