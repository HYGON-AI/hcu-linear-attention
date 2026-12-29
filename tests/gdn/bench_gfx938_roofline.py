#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Reproducible cold & steady-state Roofline benchmark + Triton comparison for HCU GDN gfx938/gfx936.

Supports two execution backends:
  - `torch` (default when PyTorch+HIP loads): empirical STREAM Copy + BF16 GEMM Roofline,
    `hcu_linear_attn` Python package (`decode`, `super_decode`, `rmsnorm_gated`, `chunk_gated_delta_rule`, `bwd_op`),
    plus fair Triton 3.2.0 Decode & Chunk-32 Prefill reference comparison (`--compare-triton`).
  - `hip_ctypes` (auto-fallback when PyTorch is absent/unavailable):
    pure-ctypes HIP runtime + `libhcu_linear_attn.so` execution with 64 MiB L2 flush,
    empirical D2D `hipMemcpyAsync` HBM BW calibration, and full Decode BF16/FP32 +
    4-in-1 Super Decode + RMSNormGated + Prefill + BWD coverage.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import socket
import statistics
import subprocess
import sys
import time
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, os.environ.get("HCU_LA_BENCH_PYTHON", str(REPO_ROOT / "python")))
sys.path.insert(0, str(REPO_ROOT / "tests" / "gdn" / "fwd"))
sys.path.insert(0, str(REPO_ROOT / "tests" / "gdn" / "bwd"))

import bwd_useful_ledger  # noqa: E402
import fwd_useful_ledger  # noqa: E402

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


# ============================================================================
# Fair Triton 3.2.0 Reference Kernels (Decode T=1 + Chunk-32 Prefill GDN)
# ============================================================================
if _HAS_TRITON:

    @triton.jit
    def _triton_gdn_decode_vfirst_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        G_ptr,
        BETA_ptr,
        S_ptr,
        O_ptr,
        scale,
        stride_qb,
        stride_qh,
        stride_vb,
        stride_vh,
        stride_gb,
        stride_sb,
        stride_sh,
        stride_sv,
        stride_ob,
        stride_oh,
        HQ: tl.constexpr,
        HV: tl.constexpr,
        K_DIM: tl.constexpr,
        BV: tl.constexpr,
        USE_L2NORM: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // HV
        hv = pid_bh % HV
        hq = hv // (HV // HQ)

        offs_k = tl.arange(0, K_DIM)
        offs_v = pid_v * BV + tl.arange(0, BV)

        q = tl.load(Q_ptr + b * stride_qb + hq * stride_qh + offs_k).to(tl.float32)
        k = tl.load(K_ptr + b * stride_qb + hq * stride_qh + offs_k).to(tl.float32)
        if USE_L2NORM:
            q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
        q = q * scale

        v = tl.load(V_ptr + b * stride_vb + hv * stride_vh + offs_v).to(tl.float32)
        g_raw = tl.load(G_ptr + b * stride_gb + hv).to(tl.float32)
        beta = tl.load(BETA_ptr + b * stride_gb + hv).to(tl.float32)
        decay = tl.exp(g_raw)

        s_ptrs = S_ptr + b * stride_sb + hv * stride_sh + offs_v[:, None] * stride_sv + offs_k[None, :]
        h = tl.load(s_ptrs).to(tl.float32)
        h = h * decay
        kv_mem = tl.sum(h * k[None, :], axis=1)
        delta = (v - kv_mem) * beta
        h = h + delta[:, None] * k[None, :]
        o = tl.sum(h * q[None, :], axis=1)

        tl.store(s_ptrs, h.to(S_ptr.dtype.element_ty))
        tl.store(O_ptr + b * stride_ob + hv * stride_oh + offs_v, o.to(tl.bfloat16))

    # --- Triton Chunk-32 Prefill Stage 1a: L2Norm on Q/K (BF16 -> BF16) ---
    @triton.jit
    def _triton_gdn_qk_l2norm_kernel(
        Q_ptr,
        K_ptr,
        QN_ptr,
        KN_ptr,
        T,
        HQ: tl.constexpr,
        K_DIM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid >= T * HQ:
            return
        offs = pid * K_DIM + tl.arange(0, K_DIM)
        q = tl.load(Q_ptr + offs).to(tl.float32)
        k = tl.load(K_ptr + offs).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)
        k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
        tl.store(QN_ptr + offs, q.to(tl.bfloat16))
        tl.store(KN_ptr + offs, k.to(tl.bfloat16))

    # --- Triton 4-Op Decode Chain (vs 4-in-1 Super Decode): Conv1D+Split+SiLU, Gating, RMSNormGated ---
    @triton.jit
    def _triton_conv1d_split_silu_kernel(
        QKVZBA_ptr,
        CS_ptr,
        CW_ptr,
        CB_ptr,
        Q_out_ptr,
        K_out_ptr,
        V_out_ptr,
        stride_in_b,
        stride_cs_slot,
        B,
        Q_DIM: tl.constexpr,
        V_DIM: tl.constexpr,
        CONV_DIM: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        b = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs_c < CONV_DIM

        x_cur = tl.load(QKVZBA_ptr + b * stride_in_b + offs_c, mask=mask, other=0.0).to(tl.float32)
        cs_base = CS_ptr + b * stride_cs_slot + offs_c * 3
        s0 = tl.load(cs_base + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(cs_base + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(cs_base + 2, mask=mask, other=0.0).to(tl.float32)

        cw_base = CW_ptr + offs_c * 4
        w0 = tl.load(cw_base + 0, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(cw_base + 1, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(cw_base + 2, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(cw_base + 3, mask=mask, other=0.0).to(tl.float32)
        cb = tl.load(CB_ptr + offs_c, mask=mask, other=0.0).to(tl.float32)

        # Shift conv_state in place: [s0, s1, s2] -> [s1, s2, x_cur]
        tl.store(cs_base + 0, s1.to(tl.bfloat16), mask=mask)
        tl.store(cs_base + 1, s2.to(tl.bfloat16), mask=mask)
        tl.store(cs_base + 2, x_cur.to(tl.bfloat16), mask=mask)

        acc = s0 * w0 + s1 * w1 + s2 * w2 + x_cur * w3 + cb
        out = (acc * tl.sigmoid(acc)).to(tl.bfloat16)

        m_q = offs_c < Q_DIM
        m_k = (offs_c >= Q_DIM) & (offs_c < 2 * Q_DIM)
        m_v = (offs_c >= 2 * Q_DIM) & (offs_c < CONV_DIM)
        tl.store(Q_out_ptr + b * Q_DIM + offs_c, out, mask=m_q)
        tl.store(K_out_ptr + b * Q_DIM + (offs_c - Q_DIM), out, mask=m_k)
        tl.store(V_out_ptr + b * V_DIM + (offs_c - 2 * Q_DIM), out, mask=m_v)

    @triton.jit
    def _triton_decode_gating_kernel(
        QKVZBA_ptr,
        ALOG_ptr,
        DTBIAS_ptr,
        G_out_ptr,
        BETA_out_ptr,
        stride_in_b,
        b_col_off,
        a_col_off,
        HV: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        b = tl.program_id(0)
        offs_h = tl.arange(0, BLOCK_H)
        mask = offs_h < HV
        b_val = tl.load(QKVZBA_ptr + b * stride_in_b + b_col_off + offs_h, mask=mask, other=0.0).to(tl.float32)
        a_val = tl.load(QKVZBA_ptr + b * stride_in_b + a_col_off + offs_h, mask=mask, other=0.0).to(tl.float32)
        a_log = tl.load(ALOG_ptr + offs_h, mask=mask, other=0.0).to(tl.float32)
        dt_bias = tl.load(DTBIAS_ptr + offs_h, mask=mask, other=0.0).to(tl.float32)
        x = a_val + dt_bias
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        g = -tl.exp(a_log) * sp
        beta = tl.sigmoid(b_val)
        tl.store(G_out_ptr + b * HV + offs_h, g, mask=mask)
        tl.store(BETA_out_ptr + b * HV + offs_h, beta, mask=mask)

    @triton.jit
    def _triton_rmsnorm_gated_kernel(
        X_ptr,
        Z_ptr,
        W_ptr,
        Y_ptr,
        stride_z_b,
        z_col_off,
        HV: tl.constexpr,
        D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // HV
        hv = pid % HV
        offs_d = tl.arange(0, D)
        x = tl.load(X_ptr + pid * D + offs_d).to(tl.float32)
        z = tl.load(Z_ptr + b * stride_z_b + z_col_off + hv * D + offs_d).to(tl.float32)
        w = tl.load(W_ptr + offs_d).to(tl.float32)
        rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / D) + 1e-6)
        y = (x * rms * w) * (z * tl.sigmoid(z))
        tl.store(Y_ptr + pid * D + offs_d, y.to(tl.bfloat16))

    # --- Triton Chunk-32 Prefill Stage 1a2: Chunk-local cumsum of g (multi-req B*HV) ---
    @triton.jit
    def _triton_gdn_chunk_cumsum_kernel(
        G_ptr,
        GCUM_ptr,
        T,
        HV: tl.constexpr,
        BT: tl.constexpr,
    ):
        c = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // HV
        hv = bh % HV
        offs_t = c * BT + tl.arange(0, BT)
        mask_t = offs_t < T
        base = b * T * HV + offs_t * HV + hv
        g_raw = tl.load(G_ptr + base, mask=mask_t, other=0.0).to(tl.float32)
        g_cum = tl.cumsum(g_raw, axis=0)
        tl.store(GCUM_ptr + base, g_cum, mask=mask_t)

    # --- Triton Chunk-32 Prefill Stage 1b: WY inverse (A, W, U; multi-req B*HV) ---
    @triton.jit
    def _triton_gdn_chunk_wy_kernel(
        K_ptr,
        V_ptr,
        GCUM_ptr,
        BETA_ptr,
        W_ptr,
        U_ptr,
        A_ptr,
        T,
        NC,
        HQ: tl.constexpr,
        HV: tl.constexpr,
        K_DIM: tl.constexpr,
        V_DIM: tl.constexpr,
        BT: tl.constexpr,
        SAVE_A: tl.constexpr,
    ):
        c = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // HV
        hv = bh % HV
        hq = hv // (HV // HQ)
        t0 = c * BT
        offs_t = t0 + tl.arange(0, BT)
        offs_k = tl.arange(0, K_DIM)
        offs_v = tl.arange(0, V_DIM)
        mask_t = offs_t < T

        g_base = b * T * HV + offs_t * HV + hv
        g_cum = tl.load(GCUM_ptr + g_base, mask=mask_t, other=0.0).to(tl.float32)
        beta = tl.load(BETA_ptr + g_base, mask=mask_t, other=0.0).to(tl.float32)

        k_base = b * T * HQ * K_DIM + offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :]
        v_base = b * T * HV * V_DIM + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :]
        k = tl.load(K_ptr + k_base, mask=mask_t[:, None], other=0.0)
        v = tl.load(V_ptr + v_base, mask=mask_t[:, None], other=0.0)

        kkt = tl.dot(k, tl.trans(k))
        row_idx = tl.arange(0, BT)[:, None]
        col_idx = tl.arange(0, BT)[None, :]
        strict_lower = row_idx > col_idx
        g_diff = tl.where(strict_lower, g_cum[:, None] - g_cum[None, :], -1.0e9)
        b_mat = tl.where(strict_lower, kkt * (beta[:, None] * tl.exp(g_diff)), 0.0)

        eye = tl.where(row_idx == col_idx, 1.0, 0.0)
        a_inv = eye - b_mat
        b2 = tl.dot(b_mat, b_mat)
        a_inv = tl.dot(a_inv, eye + b2)
        b4 = tl.dot(b2, b2)
        a_inv = tl.dot(a_inv, eye + b4)
        b8 = tl.dot(b4, b4)
        a_inv = tl.dot(a_inv, eye + b8)
        b16 = tl.dot(b8, b8)
        a_inv = tl.dot(a_inv, eye + b16)
        a_bf16 = a_inv.to(tl.bfloat16)

        if SAVE_A:
            a_base = (bh * NC + c) * (BT * BT) + row_idx * BT + col_idx
            tl.store(A_ptr + a_base, a_bf16)

        k_scaled = (k.to(tl.float32) * (beta * tl.exp(g_cum))[:, None]).to(tl.bfloat16)
        v_scaled = (v.to(tl.float32) * beta[:, None]).to(tl.bfloat16)
        w = tl.dot(a_bf16, k_scaled).to(tl.bfloat16)
        u = tl.dot(a_bf16, v_scaled).to(tl.bfloat16)

        w_base = b * T * HV * K_DIM + offs_t[:, None] * (HV * K_DIM) + hv * K_DIM + offs_k[None, :]
        tl.store(W_ptr + w_base, w, mask=mask_t[:, None])
        tl.store(U_ptr + v_base, u, mask=mask_t[:, None])

    # --- Triton Chunk-32 Prefill Stage 2: Recurrent Chunk State H Scan + V_new (multi-req B*HV) ---
    @triton.jit
    def _triton_gdn_chunk_state_h_kernel(
        K_ptr,
        W_ptr,
        U_ptr,
        GCUM_ptr,
        H0_ptr,
        HT_ptr,
        HCHUNK_ptr,
        VNEW_ptr,
        T,
        NC,
        HQ: tl.constexpr,
        HV: tl.constexpr,
        K_DIM: tl.constexpr,
        V_DIM: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        HAS_H0: tl.constexpr,
        STATE_V_FIRST: tl.constexpr,
    ):
        v_blk = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // HV
        hv = bh % HV
        hq = hv // (HV // HQ)

        offs_k = tl.arange(0, K_DIM)
        offs_v = v_blk * BV + tl.arange(0, BV)

        if HAS_H0:
            if STATE_V_FIRST:
                h_ptrs = H0_ptr + bh * (V_DIM * K_DIM) + offs_v[None, :] * K_DIM + offs_k[:, None]
            else:
                h_ptrs = H0_ptr + bh * (K_DIM * V_DIM) + offs_k[:, None] * V_DIM + offs_v[None, :]
            h = tl.load(h_ptrs).to(tl.float32)
        else:
            h = tl.zeros((K_DIM, BV), dtype=tl.float32)

        for c in range(NC):
            t0 = c * BT
            offs_t = t0 + tl.arange(0, BT)
            mask_t = offs_t < T

            hc_ptrs = HCHUNK_ptr + (bh * NC + c) * (K_DIM * V_DIM) + offs_k[:, None] * V_DIM + offs_v[None, :]
            h_bf16 = h.to(tl.bfloat16)
            tl.store(hc_ptrs, h_bf16)

            w = tl.load(
                W_ptr + b * T * HV * K_DIM + offs_t[:, None] * (HV * K_DIM) + hv * K_DIM + offs_k[None, :],
                mask=mask_t[:, None],
                other=0.0,
            )
            u = tl.load(
                U_ptr + b * T * HV * V_DIM + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :],
                mask=mask_t[:, None],
                other=0.0,
            ).to(tl.float32)
            v_new = u - tl.dot(w, h_bf16)
            v_new_bf16 = v_new.to(tl.bfloat16)
            tl.store(
                VNEW_ptr + b * T * HV * V_DIM + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :],
                v_new_bf16,
                mask=mask_t[:, None],
            )

            g_cum = tl.load(GCUM_ptr + b * T * HV + offs_t * HV + hv, mask=mask_t, other=0.0).to(tl.float32)
            t_last = tl.minimum(t0 + BT, T) - 1
            g_last = tl.load(GCUM_ptr + b * T * HV + t_last * HV + hv).to(tl.float32)

            k = tl.load(
                K_ptr + b * T * HQ * K_DIM + offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :],
                mask=mask_t[:, None],
                other=0.0,
            ).to(tl.float32)
            k_dec = (k * tl.where(mask_t, tl.exp(g_last - g_cum), 0.0)[:, None]).to(tl.bfloat16)
            h = h * tl.exp(g_last) + tl.dot(tl.trans(k_dec), v_new_bf16)

        if STATE_V_FIRST:
            ht_ptrs = HT_ptr + bh * (V_DIM * K_DIM) + offs_v[None, :] * K_DIM + offs_k[:, None]
        else:
            ht_ptrs = HT_ptr + bh * (K_DIM * V_DIM) + offs_k[:, None] * V_DIM + offs_v[None, :]
        tl.store(ht_ptrs, h.to(HT_ptr.dtype.element_ty))

    # --- Triton Chunk-32 Prefill Stage 3: Output O (multi-req B*HV) ---
    @triton.jit
    def _triton_gdn_chunk_fwd_o_kernel(
        Q_ptr,
        K_ptr,
        VNEW_ptr,
        HCHUNK_ptr,
        GCUM_ptr,
        O_ptr,
        scale,
        T,
        NC,
        HQ: tl.constexpr,
        HV: tl.constexpr,
        K_DIM: tl.constexpr,
        V_DIM: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
    ):
        v_blk = tl.program_id(0)
        c = tl.program_id(1)
        bh = tl.program_id(2)
        b = bh // HV
        hv = bh % HV
        hq = hv // (HV // HQ)

        t0 = c * BT
        offs_t = t0 + tl.arange(0, BT)
        offs_k = tl.arange(0, K_DIM)
        offs_v = v_blk * BV + tl.arange(0, BV)
        mask_t = offs_t < T

        q = tl.load(
            Q_ptr + b * T * HQ * K_DIM + offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :],
            mask=mask_t[:, None],
            other=0.0,
        )
        k = tl.load(
            K_ptr + b * T * HQ * K_DIM + offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :],
            mask=mask_t[:, None],
            other=0.0,
        )
        v_new = tl.load(
            VNEW_ptr + b * T * HV * V_DIM + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :],
            mask=mask_t[:, None],
            other=0.0,
        )
        hc = tl.load(
            HCHUNK_ptr + (bh * NC + c) * (K_DIM * V_DIM) + offs_k[:, None] * V_DIM + offs_v[None, :]
        )
        g_cum = tl.load(GCUM_ptr + b * T * HV + offs_t * HV + hv, mask=mask_t, other=0.0).to(tl.float32)

        q_exp = (q.to(tl.float32) * tl.exp(g_cum)[:, None]).to(tl.bfloat16)
        o_inter = tl.dot(q_exp, hc)

        qk = tl.dot(q, tl.trans(k))
        row_idx = tl.arange(0, BT)[:, None]
        col_idx = tl.arange(0, BT)[None, :]
        causal = row_idx >= col_idx
        g_diff = tl.where(causal, g_cum[:, None] - g_cum[None, :], -1.0e9)
        attn = tl.where(causal, qk * tl.exp(g_diff), 0.0).to(tl.bfloat16)
        o = (o_inter + tl.dot(attn, v_new)) * scale

        tl.store(
            O_ptr + b * T * HV * V_DIM + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :],
            o.to(tl.bfloat16),
            mask=mask_t[:, None],
        )

    # --- Triton Chunk-32 BWD Stage 2: Reverse dH scan + dV_new ---
    @triton.jit
    def _triton_gdn_bwd_dhu_kernel(
        Q_ptr,
        K_ptr,
        W_ptr,
        DO_ptr,
        GCUM_ptr,
        DHT_ptr,
        DH0_ptr,
        DHCHUNK_ptr,
        DVNEW_ptr,
        scale,
        T,
        NC,
        HQ: tl.constexpr,
        HV: tl.constexpr,
        K_DIM: tl.constexpr,
        V_DIM: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        HAS_DHT: tl.constexpr,
        STATE_V_FIRST: tl.constexpr,
    ):
        v_blk = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // HV
        hv = bh % HV
        hq = hv // (HV // HQ)

        offs_k = tl.arange(0, K_DIM)
        offs_v = v_blk * BV + tl.arange(0, BV)
        row_idx = tl.arange(0, BT)[:, None]
        col_idx = tl.arange(0, BT)[None, :]
        causal = row_idx >= col_idx

        if HAS_DHT:
            if STATE_V_FIRST:
                dh_ptrs = DHT_ptr + bh * (V_DIM * K_DIM) + offs_v[None, :] * K_DIM + offs_k[:, None]
            else:
                dh_ptrs = DHT_ptr + bh * (K_DIM * V_DIM) + offs_k[:, None] * V_DIM + offs_v[None, :]
            dh = tl.load(dh_ptrs).to(tl.float32)  # [K, BV]
        else:
            dh = tl.zeros((K_DIM, BV), dtype=tl.float32)

        for ci in range(NC):
            c = NC - 1 - ci
            t0 = c * BT
            offs_t = t0 + tl.arange(0, BT)
            mask_t = offs_t < T

            dh_bf16 = dh.to(tl.bfloat16)
            dhc_ptrs = DHCHUNK_ptr + (bh * NC + c) * (K_DIM * V_DIM) + offs_k[:, None] * V_DIM + offs_v[None, :]
            tl.store(dhc_ptrs, dh_bf16)

            q = tl.load(
                Q_ptr + b * T * HQ * K_DIM + offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :],
                mask=mask_t[:, None],
                other=0.0,
            )
            k = tl.load(
                K_ptr + b * T * HQ * K_DIM + offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :],
                mask=mask_t[:, None],
                other=0.0,
            )
            w = tl.load(
                W_ptr + b * T * HV * K_DIM + offs_t[:, None] * (HV * K_DIM) + hv * K_DIM + offs_k[None, :],
                mask=mask_t[:, None],
                other=0.0,
            )
            do = tl.load(
                DO_ptr + b * T * HV * V_DIM + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :],
                mask=mask_t[:, None],
                other=0.0,
            )
            g_cum = tl.load(GCUM_ptr + b * T * HV + offs_t * HV + hv, mask=mask_t, other=0.0).to(tl.float32)
            t_last = tl.minimum(t0 + BT, T) - 1
            g_last = tl.load(GCUM_ptr + b * T * HV + t_last * HV + hv).to(tl.float32)

            k_dec = (k.to(tl.float32) * tl.where(mask_t, tl.exp(g_last - g_cum), 0.0)[:, None]).to(tl.bfloat16)
            qk = tl.dot(q, tl.trans(k))
            g_diff = tl.where(causal, g_cum[:, None] - g_cum[None, :], -1.0e9)
            attn_t = tl.trans(tl.where(causal, qk * tl.exp(g_diff) * scale, 0.0)).to(tl.bfloat16)
            dv_new = tl.dot(k_dec, dh_bf16) + tl.dot(attn_t, do)
            dv_new_bf16 = dv_new.to(tl.bfloat16)
            tl.store(
                DVNEW_ptr + b * T * HV * V_DIM + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :],
                dv_new_bf16,
                mask=mask_t[:, None],
            )

            q_scaled = (q.to(tl.float32) * (tl.exp(g_cum) * scale)[:, None]).to(tl.bfloat16)
            dh = dh * tl.exp(g_last) + tl.dot(tl.trans(q_scaled), do) - tl.dot(tl.trans(w), dv_new_bf16)

        if STATE_V_FIRST:
            dh0_ptrs = DH0_ptr + bh * (V_DIM * K_DIM) + offs_v[None, :] * K_DIM + offs_k[:, None]
        else:
            dh0_ptrs = DH0_ptr + bh * (K_DIM * V_DIM) + offs_k[:, None] * V_DIM + offs_v[None, :]
        tl.store(dh0_ptrs, dh.to(DH0_ptr.dtype.element_ty))

    # --- Triton Chunk-32 BWD Stage 3: Per-chunk dQ, dK, dV, dbeta, dg_cum ---
    @triton.jit
    def _triton_gdn_bwd_chunk_dqkvwg_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        VNEW_ptr,
        DO_ptr,
        DVNEW_ptr,
        HCHUNK_ptr,
        DHCHUNK_ptr,
        A_ptr,
        GCUM_ptr,
        BETA_ptr,
        DQ_hv_ptr,
        DK_hv_ptr,
        DV_ptr,
        DBETA_ptr,
        DGCUM_ptr,
        scale,
        T,
        NC,
        HQ: tl.constexpr,
        HV: tl.constexpr,
        K_DIM: tl.constexpr,
        V_DIM: tl.constexpr,
        BT: tl.constexpr,
    ):
        c = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // HV
        hv = bh % HV
        hq = hv // (HV // HQ)

        t0 = c * BT
        offs_t = t0 + tl.arange(0, BT)
        offs_k = tl.arange(0, K_DIM)
        offs_v = tl.arange(0, V_DIM)
        mask_t = offs_t < T
        row_idx = tl.arange(0, BT)[:, None]
        col_idx = tl.arange(0, BT)[None, :]
        causal = row_idx >= col_idx
        strict_lower = row_idx > col_idx

        q = tl.load(Q_ptr + b * T * HQ * K_DIM + offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :], mask=mask_t[:, None], other=0.0)
        k = tl.load(K_ptr + b * T * HQ * K_DIM + offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :], mask=mask_t[:, None], other=0.0)
        v = tl.load(V_ptr + b * T * HV * V_DIM + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :], mask=mask_t[:, None], other=0.0)
        v_new = tl.load(VNEW_ptr + b * T * HV * V_DIM + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :], mask=mask_t[:, None], other=0.0)
        do = tl.load(DO_ptr + b * T * HV * V_DIM + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :], mask=mask_t[:, None], other=0.0)
        dv_new = tl.load(DVNEW_ptr + b * T * HV * V_DIM + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :], mask=mask_t[:, None], other=0.0)

        hc = tl.load(HCHUNK_ptr + (bh * NC + c) * (K_DIM * V_DIM) + offs_k[:, None] * V_DIM + offs_v[None, :])
        dhc = tl.load(DHCHUNK_ptr + (bh * NC + c) * (K_DIM * V_DIM) + offs_k[:, None] * V_DIM + offs_v[None, :])
        a_mat = tl.load(A_ptr + (bh * NC + c) * (BT * BT) + row_idx * BT + col_idx)

        g_cum = tl.load(GCUM_ptr + b * T * HV + offs_t * HV + hv, mask=mask_t, other=0.0).to(tl.float32)
        beta = tl.load(BETA_ptr + b * T * HV + offs_t * HV + hv, mask=mask_t, other=0.0).to(tl.float32)
        t_last = tl.minimum(t0 + BT, T) - 1
        g_last = tl.load(GCUM_ptr + b * T * HV + t_last * HV + hv).to(tl.float32)

        exp_g = tl.exp(g_cum)
        exp_gl_g = tl.where(mask_t, tl.exp(g_last - g_cum), 0.0)
        g_diff_c = tl.where(causal, g_cum[:, None] - g_cum[None, :], -1.0e9)
        exp_gdiff_c = tl.where(causal, tl.exp(g_diff_c), 0.0)
        exp_gdiff_sl = tl.where(strict_lower, exp_gdiff_c, 0.0)

        # 1. Output & state direct gradients: dQ, dK_intra, dK_inter, dW, dU
        do_s = (do.to(tl.float32) * scale).to(tl.bfloat16)
        dq_inter = tl.dot(do_s, tl.trans(hc)) * exp_g[:, None]
        ds_raw = tl.dot(do_s, tl.trans(v_new)) * exp_gdiff_c
        ds_bf16 = ds_raw.to(tl.bfloat16)
        dq = dq_inter + tl.dot(ds_bf16, k)

        dk_intra = tl.dot(tl.trans(ds_bf16), q)
        dk_inter_raw = tl.dot(v_new, tl.trans(dhc))
        dk_inter = dk_inter_raw * exp_gl_g[:, None]

        # dW = -dV_new @ H_chunk^T, dU = dV_new
        dw = -tl.dot(dv_new, tl.trans(hc))
        dw_bf16 = dw.to(tl.bfloat16)
        du_bf16 = dv_new

        # 2. Backprop through WY: W = A (beta * exp(g) * K), U = A (beta * V), A = (I + B)^{-1}
        k_f32 = k.to(tl.float32)
        v_f32 = v.to(tl.float32)
        k_scaled = (k_f32 * (beta * exp_g)[:, None]).to(tl.bfloat16)
        v_scaled = (v_f32 * beta[:, None]).to(tl.bfloat16)

        da = tl.where(strict_lower, tl.dot(dw_bf16, tl.trans(k_scaled)) + tl.dot(du_bf16, tl.trans(v_scaled)), 0.0)
        at_bf16 = tl.trans(a_mat)
        # dB = -(A^T @ dA @ A^T) * strictLower
        db_mat = tl.where(strict_lower, -tl.dot(tl.dot(at_bf16, da.to(tl.bfloat16)).to(tl.bfloat16), at_bf16), 0.0)

        at_du = tl.dot(at_bf16, du_bf16)
        at_dw = tl.dot(at_bf16, dw_bf16)
        dv = at_du * beta[:, None]
        dk_w = at_dw * (beta * exp_g)[:, None]

        # B_ij = strictLower(beta_i * exp(g_i - g_j) * (k_i . k_j))
        db_scaled = db_mat * (beta[:, None] * exp_gdiff_sl)
        db_sym = (db_scaled + tl.trans(db_scaled)).to(tl.bfloat16)
        dk_b = tl.dot(db_sym, k)
        dk = dk_intra + dk_inter + dk_w + dk_b

        kkt = tl.dot(k, tl.trans(k))
        dbeta_u = tl.sum(at_du * v_f32, axis=1)
        dbeta_w = tl.sum(at_dw * (k_f32 * exp_g[:, None]), axis=1)
        dbeta_b = tl.sum(db_mat * kkt * exp_gdiff_sl, axis=1)
        dbeta = dbeta_u + dbeta_w + dbeta_b

        # 3. Exact gradient w.r.t. chunk-local g_cum[i] (and g_last at row t_last)
        q_f32 = q.to(tl.float32)
        qk = tl.dot(q, tl.trans(k))
        ds_qk = ds_raw * qk
        db_b = db_mat * (beta[:, None] * exp_gdiff_sl * kkt)
        dg_q_inter = tl.sum(dq_inter * q_f32, axis=1)
        dg_k_w = tl.sum(dk_w * k_f32, axis=1)
        dg_k_inter = tl.sum(dk_inter * k_f32, axis=1)
        dg_s_row = tl.sum(ds_qk, axis=1)
        dg_s_col = tl.sum(ds_qk, axis=0)
        dg_b_row = tl.sum(db_b, axis=1)
        dg_b_col = tl.sum(db_b, axis=0)

        dg_cum = dg_q_inter + dg_k_w - dg_k_inter + (dg_s_row - dg_s_col) + (dg_b_row - dg_b_col)

        # Contribution to g_last from H_after = exp(g_last) * H_before + sum_i exp(g_last - g_i) k_i v_new_i^T
        dg_h_decay = tl.sum(tl.sum(dhc.to(tl.float32) * hc.to(tl.float32), axis=1), axis=0) * tl.exp(g_last)
        dg_last_total = dg_h_decay + tl.sum(dg_k_inter, axis=0)
        is_last = offs_t == t_last
        dg_cum = dg_cum + tl.where(is_last, dg_last_total, 0.0)

        hv_k_base = b * T * HV * K_DIM + offs_t[:, None] * (HV * K_DIM) + hv * K_DIM + offs_k[None, :]
        hv_v_base = b * T * HV * V_DIM + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :]
        g_base = b * T * HV + offs_t * HV + hv
        tl.store(DQ_hv_ptr + hv_k_base, dq.to(tl.bfloat16), mask=mask_t[:, None])
        tl.store(DK_hv_ptr + hv_k_base, dk.to(tl.bfloat16), mask=mask_t[:, None])
        tl.store(DV_ptr + hv_v_base, dv.to(tl.bfloat16), mask=mask_t[:, None])
        tl.store(DBETA_ptr + g_base, dbeta, mask=mask_t)
        tl.store(DGCUM_ptr + g_base, dg_cum, mask=mask_t)

    # --- Triton Chunk-32 BWD Stage 4: Chunk-local reverse cumsum of dg_cum -> dg_raw ---
    @triton.jit
    def _triton_gdn_chunk_rev_cumsum_kernel(
        DGCUM_ptr,
        DG_ptr,
        T,
        HV: tl.constexpr,
        BT: tl.constexpr,
    ):
        c = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // HV
        hv = bh % HV
        offs_t = c * BT + tl.arange(0, BT)
        mask_t = offs_t < T
        base = b * T * HV + offs_t * HV + hv
        dg_c = tl.load(DGCUM_ptr + base, mask=mask_t, other=0.0).to(tl.float32)
        # Reverse cumsum via total - inclusive + self (avoids Triton reverse=True bugs!)
        dg_rev = tl.sum(dg_c, axis=0) - tl.cumsum(dg_c, axis=0) + dg_c
        tl.store(DG_ptr + base, dg_rev, mask=mask_t)

    # =========================================================================
    # Triton 3.2.0 Packed-Varlen Packed Varlen Kernels (BT=32, LPT + 32-Head Interleave)
    # All PACKED_VARLEN document lengths are exact multiples of 32 (zero partial Chunk-32 tails).
    # =========================================================================
    @triton.jit
    def _triton_varlen_cumsum_kernel(
        G_ptr,
        GCUM_ptr,
        T,
        HV: tl.constexpr,
        BT: tl.constexpr,
    ):
        c = tl.program_id(0)
        hv = tl.program_id(1)
        offs_t = c * BT + tl.arange(0, BT)
        mask_t = offs_t < T
        base = offs_t * HV + hv
        g_raw = tl.load(G_ptr + base, mask=mask_t, other=0.0).to(tl.float32)
        g_cum = tl.cumsum(g_raw, axis=0)
        tl.store(GCUM_ptr + base, g_cum, mask=mask_t)

    @triton.jit
    def _triton_varlen_wy_kernel(
        K_ptr,
        V_ptr,
        GCUM_ptr,
        BETA_ptr,
        W_ptr,
        U_ptr,
        A_ptr,
        T,
        NT,
        HQ: tl.constexpr,
        HV: tl.constexpr,
        K_DIM: tl.constexpr,
        V_DIM: tl.constexpr,
        BT: tl.constexpr,
        SAVE_A: tl.constexpr,
    ):
        # 32-head interleave bijection across (NT, HV) for packed varlen training
        joint = tl.program_id(0) + (tl.program_id(1) % HV) * tl.num_programs(0)
        c = joint // HV
        hv = joint % HV
        hq = hv // (HV // HQ)

        offs_t = c * BT + tl.arange(0, BT)
        offs_k = tl.arange(0, K_DIM)
        offs_v = tl.arange(0, V_DIM)
        mask_t = offs_t < T

        g_base = offs_t * HV + hv
        g_cum = tl.load(GCUM_ptr + g_base, mask=mask_t, other=0.0).to(tl.float32)
        beta = tl.load(BETA_ptr + g_base, mask=mask_t, other=0.0).to(tl.float32)

        k_base = offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :]
        v_base = offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :]
        k = tl.load(K_ptr + k_base, mask=mask_t[:, None], other=0.0)
        v = tl.load(V_ptr + v_base, mask=mask_t[:, None], other=0.0)

        kkt = tl.dot(k, tl.trans(k))
        row_idx = tl.arange(0, BT)[:, None]
        col_idx = tl.arange(0, BT)[None, :]
        strict_lower = row_idx > col_idx
        g_diff = tl.where(strict_lower, g_cum[:, None] - g_cum[None, :], -1.0e9)
        b_mat = tl.where(strict_lower, kkt * (beta[:, None] * tl.exp(g_diff)), 0.0)

        eye = tl.where(row_idx == col_idx, 1.0, 0.0)
        a_inv = eye - b_mat
        b2 = tl.dot(b_mat, b_mat)
        a_inv = tl.dot(a_inv, eye + b2)
        b4 = tl.dot(b2, b2)
        a_inv = tl.dot(a_inv, eye + b4)
        b8 = tl.dot(b4, b4)
        a_inv = tl.dot(a_inv, eye + b8)
        b16 = tl.dot(b8, b8)
        a_inv = tl.dot(a_inv, eye + b16)
        a_bf16 = a_inv.to(tl.bfloat16)

        if SAVE_A:
            a_base = (c * HV + hv).to(tl.int64) * (BT * BT) + row_idx * BT + col_idx
            tl.store(A_ptr + a_base, a_bf16)

        k_scaled = (k.to(tl.float32) * (beta * tl.exp(g_cum))[:, None]).to(tl.bfloat16)
        v_scaled = (v.to(tl.float32) * beta[:, None]).to(tl.bfloat16)
        w = tl.dot(a_bf16, k_scaled).to(tl.bfloat16)
        u = tl.dot(a_bf16, v_scaled).to(tl.bfloat16)

        w_base = offs_t[:, None] * (HV * K_DIM) + hv * K_DIM + offs_k[None, :]
        tl.store(W_ptr + w_base, w, mask=mask_t[:, None])
        tl.store(U_ptr + v_base, u, mask=mask_t[:, None])

    @triton.jit
    def _triton_varlen_state_h_kernel(
        K_ptr,
        W_ptr,
        U_ptr,
        GCUM_ptr,
        CU_ptr,
        DOC_ORDER_ptr,
        HCHUNK_ptr,
        VNEW_ptr,
        HV: tl.constexpr,
        HQ: tl.constexpr,
        K_DIM: tl.constexpr,
        V_DIM: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
    ):
        v_blk = tl.program_id(0)
        nh = tl.program_id(1)
        doc_pos = nh // HV
        hv = nh % HV
        hq = hv // (HV // HQ)
        doc = tl.load(DOC_ORDER_ptr + doc_pos).to(tl.int32)
        bos = tl.load(CU_ptr + doc).to(tl.int32)
        eos = tl.load(CU_ptr + doc + 1).to(tl.int32)
        c0 = bos // BT
        c1 = eos // BT

        offs_k = tl.arange(0, K_DIM)
        offs_v = v_blk * BV + tl.arange(0, BV)
        h = tl.zeros((K_DIM, BV), dtype=tl.float32)

        for c in range(c0, c1):
            offs_t = c * BT + tl.arange(0, BT)
            hc_ptrs = HCHUNK_ptr + (c * HV + hv).to(tl.int64) * (K_DIM * V_DIM) + offs_k[:, None] * V_DIM + offs_v[None, :]
            h_bf16 = h.to(tl.bfloat16)
            tl.store(hc_ptrs, h_bf16)

            w = tl.load(W_ptr + offs_t[:, None] * (HV * K_DIM) + hv * K_DIM + offs_k[None, :])
            u = tl.load(U_ptr + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :]).to(tl.float32)
            v_new = u - tl.dot(w, h_bf16)
            v_new_bf16 = v_new.to(tl.bfloat16)
            tl.store(VNEW_ptr + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :], v_new_bf16)

            g_cum = tl.load(GCUM_ptr + offs_t * HV + hv).to(tl.float32)
            g_last = tl.load(GCUM_ptr + (c * BT + BT - 1) * HV + hv).to(tl.float32)
            k = tl.load(K_ptr + offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :]).to(tl.float32)
            k_dec = (k * tl.exp(g_last - g_cum)[:, None]).to(tl.bfloat16)
            h = h * tl.exp(g_last) + tl.dot(tl.trans(k_dec), v_new_bf16)

    @triton.jit
    def _triton_varlen_fwd_o_kernel(
        Q_ptr,
        K_ptr,
        VNEW_ptr,
        HCHUNK_ptr,
        GCUM_ptr,
        O_ptr,
        scale,
        HQ: tl.constexpr,
        HV: tl.constexpr,
        K_DIM: tl.constexpr,
        V_DIM: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
    ):
        v_blk = tl.program_id(0)
        joint = tl.program_id(1) + (tl.program_id(2) % HV) * tl.num_programs(1)
        c = joint // HV
        hv = joint % HV
        hq = hv // (HV // HQ)

        offs_t = c * BT + tl.arange(0, BT)
        offs_k = tl.arange(0, K_DIM)
        offs_v = v_blk * BV + tl.arange(0, BV)

        q = tl.load(Q_ptr + offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :])
        k = tl.load(K_ptr + offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :])
        v_new = tl.load(VNEW_ptr + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :])
        hc = tl.load(HCHUNK_ptr + (c * HV + hv).to(tl.int64) * (K_DIM * V_DIM) + offs_k[:, None] * V_DIM + offs_v[None, :])
        g_cum = tl.load(GCUM_ptr + offs_t * HV + hv).to(tl.float32)

        o_inter = tl.dot(q, hc) * tl.exp(g_cum)[:, None]
        qk = tl.dot(q, tl.trans(k))
        row_idx = tl.arange(0, BT)[:, None]
        col_idx = tl.arange(0, BT)[None, :]
        causal = row_idx >= col_idx
        g_diff = tl.where(causal, g_cum[:, None] - g_cum[None, :], -1.0e9)
        attn = tl.where(causal, qk * tl.exp(g_diff), 0.0).to(tl.bfloat16)
        o_intra = tl.dot(attn, v_new)
        o = ((o_inter + o_intra) * scale).to(tl.bfloat16)
        tl.store(O_ptr + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :], o)

    @triton.jit
    def _triton_varlen_bwd_dhu_kernel(
        Q_ptr,
        K_ptr,
        W_ptr,
        DO_ptr,
        GCUM_ptr,
        CU_ptr,
        DOC_ORDER_ptr,
        DHCHUNK_ptr,
        DVNEW_ptr,
        scale,
        HQ: tl.constexpr,
        HV: tl.constexpr,
        K_DIM: tl.constexpr,
        V_DIM: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
    ):
        v_blk = tl.program_id(0)
        nh = tl.program_id(1)
        doc_pos = nh // HV
        hv = nh % HV
        hq = hv // (HV // HQ)
        doc = tl.load(DOC_ORDER_ptr + doc_pos).to(tl.int32)
        bos = tl.load(CU_ptr + doc).to(tl.int32)
        eos = tl.load(CU_ptr + doc + 1).to(tl.int32)
        c0 = bos // BT
        c1 = eos // BT
        nc = c1 - c0

        offs_k = tl.arange(0, K_DIM)
        offs_v = v_blk * BV + tl.arange(0, BV)
        row_idx = tl.arange(0, BT)[:, None]
        col_idx = tl.arange(0, BT)[None, :]
        causal = row_idx >= col_idx
        dh = tl.zeros((K_DIM, BV), dtype=tl.float32)

        for ci in range(nc):
            c = c1 - 1 - ci
            offs_t = c * BT + tl.arange(0, BT)
            dh_bf16 = dh.to(tl.bfloat16)
            dhc_ptrs = DHCHUNK_ptr + (c * HV + hv).to(tl.int64) * (K_DIM * V_DIM) + offs_k[:, None] * V_DIM + offs_v[None, :]
            tl.store(dhc_ptrs, dh_bf16)

            q = tl.load(Q_ptr + offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :])
            k = tl.load(K_ptr + offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :])
            w = tl.load(W_ptr + offs_t[:, None] * (HV * K_DIM) + hv * K_DIM + offs_k[None, :])
            do = tl.load(DO_ptr + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :])
            g_cum = tl.load(GCUM_ptr + offs_t * HV + hv).to(tl.float32)
            g_last = tl.load(GCUM_ptr + (c * BT + BT - 1) * HV + hv).to(tl.float32)

            k_dec = (k.to(tl.float32) * tl.exp(g_last - g_cum)[:, None]).to(tl.bfloat16)
            qk = tl.dot(q, tl.trans(k))
            g_diff = tl.where(causal, g_cum[:, None] - g_cum[None, :], -1.0e9)
            attn_t = tl.trans(tl.where(causal, qk * tl.exp(g_diff) * scale, 0.0)).to(tl.bfloat16)
            dv_new = tl.dot(k_dec, dh_bf16) + tl.dot(attn_t, do)
            dv_new_bf16 = dv_new.to(tl.bfloat16)
            tl.store(DVNEW_ptr + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :], dv_new_bf16)

            q_scaled = (q.to(tl.float32) * (tl.exp(g_cum) * scale)[:, None]).to(tl.bfloat16)
            dh = dh * tl.exp(g_last) + tl.dot(tl.trans(q_scaled), do) - tl.dot(tl.trans(w), dv_new_bf16)

    @triton.jit
    def _triton_varlen_bwd_dqkvwg_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        VNEW_ptr,
        DO_ptr,
        DVNEW_ptr,
        HCHUNK_ptr,
        DHCHUNK_ptr,
        A_ptr,
        GCUM_ptr,
        BETA_ptr,
        DQ_hv_ptr,
        DK_hv_ptr,
        DV_ptr,
        DBETA_ptr,
        DGCUM_ptr,
        scale,
        HQ: tl.constexpr,
        HV: tl.constexpr,
        K_DIM: tl.constexpr,
        V_DIM: tl.constexpr,
        BT: tl.constexpr,
    ):
        joint = tl.program_id(0) + (tl.program_id(1) % 2) * tl.num_programs(0)
        c = joint // 2
        hv = (tl.program_id(1) // 2) * 2 + (joint % 2)
        hq = hv // (HV // HQ)

        offs_t = c * BT + tl.arange(0, BT)
        offs_k = tl.arange(0, K_DIM)
        offs_v = tl.arange(0, V_DIM)
        row_idx = tl.arange(0, BT)[:, None]
        col_idx = tl.arange(0, BT)[None, :]
        causal = row_idx >= col_idx
        strict_lower = row_idx > col_idx

        q = tl.load(Q_ptr + offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :])
        k = tl.load(K_ptr + offs_t[:, None] * (HQ * K_DIM) + hq * K_DIM + offs_k[None, :])
        v = tl.load(V_ptr + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :])
        v_new = tl.load(VNEW_ptr + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :])
        do = tl.load(DO_ptr + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :])
        dv_new = tl.load(DVNEW_ptr + offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :])

        ch_id = (c * HV + hv).to(tl.int64)
        hc = tl.load(HCHUNK_ptr + ch_id * (K_DIM * V_DIM) + offs_k[:, None] * V_DIM + offs_v[None, :])
        dhc = tl.load(DHCHUNK_ptr + ch_id * (K_DIM * V_DIM) + offs_k[:, None] * V_DIM + offs_v[None, :])
        a_mat = tl.load(A_ptr + ch_id * (BT * BT) + row_idx * BT + col_idx)

        g_cum = tl.load(GCUM_ptr + offs_t * HV + hv).to(tl.float32)
        beta = tl.load(BETA_ptr + offs_t * HV + hv).to(tl.float32)
        g_last = tl.load(GCUM_ptr + (c * BT + BT - 1) * HV + hv).to(tl.float32)

        exp_g = tl.exp(g_cum)
        exp_gl_g = tl.exp(g_last - g_cum)
        g_diff_c = tl.where(causal, g_cum[:, None] - g_cum[None, :], -1.0e9)
        exp_gdiff_c = tl.where(causal, tl.exp(g_diff_c), 0.0)
        exp_gdiff_sl = tl.where(strict_lower, exp_gdiff_c, 0.0)

        do_s = (do.to(tl.float32) * scale).to(tl.bfloat16)
        dq_inter = tl.dot(do_s, tl.trans(hc)) * exp_g[:, None]
        ds_raw = tl.dot(do_s, tl.trans(v_new)) * exp_gdiff_c
        ds_bf16 = ds_raw.to(tl.bfloat16)
        dq = dq_inter + tl.dot(ds_bf16, k)

        dk_intra = tl.dot(tl.trans(ds_bf16), q)
        dk_inter = tl.dot(v_new, tl.trans(dhc)) * exp_gl_g[:, None]

        dw = -tl.dot(dv_new, tl.trans(hc))
        dw_bf16 = dw.to(tl.bfloat16)
        du_bf16 = dv_new

        k_f32 = k.to(tl.float32)
        v_f32 = v.to(tl.float32)
        k_scaled = (k_f32 * (beta * exp_g)[:, None]).to(tl.bfloat16)
        v_scaled = (v_f32 * beta[:, None]).to(tl.bfloat16)

        da = tl.where(strict_lower, tl.dot(dw_bf16, tl.trans(k_scaled)) + tl.dot(du_bf16, tl.trans(v_scaled)), 0.0)
        at_bf16 = tl.trans(a_mat)
        db_mat = tl.where(strict_lower, -tl.dot(tl.dot(at_bf16, da.to(tl.bfloat16)).to(tl.bfloat16), at_bf16), 0.0)

        at_du = tl.dot(at_bf16, du_bf16)
        at_dw = tl.dot(at_bf16, dw_bf16)
        dv = at_du * beta[:, None]
        dk_w = at_dw * (beta * exp_g)[:, None]

        db_scaled = db_mat * (beta[:, None] * exp_gdiff_sl)
        db_sym = (db_scaled + tl.trans(db_scaled)).to(tl.bfloat16)
        dk_b = tl.dot(db_sym, k)
        dk = dk_intra + dk_inter + dk_w + dk_b

        kkt = tl.dot(k, tl.trans(k))
        dbeta = (
            tl.sum(at_du * v_f32, axis=1)
            + tl.sum(at_dw * (k_f32 * exp_g[:, None]), axis=1)
            + tl.sum(db_mat * kkt * exp_gdiff_sl, axis=1)
        )

        q_f32 = q.to(tl.float32)
        qk = tl.dot(q, tl.trans(k))
        ds_qk = ds_raw * qk
        db_b = db_mat * (beta[:, None] * exp_gdiff_sl * kkt)
        dg_q_inter = tl.sum(dq_inter * q_f32, axis=1)
        dg_k_w = tl.sum(dk_w * k_f32, axis=1)
        dg_k_inter = tl.sum(dk_inter * k_f32, axis=1)
        dg_cum = (
            dg_q_inter
            + dg_k_w
            - dg_k_inter
            + (tl.sum(ds_qk, axis=1) - tl.sum(ds_qk, axis=0))
            + (tl.sum(db_b, axis=1) - tl.sum(db_b, axis=0))
        )
        dg_h_decay = tl.sum(tl.sum(dhc.to(tl.float32) * hc.to(tl.float32), axis=1), axis=0) * tl.exp(g_last)
        dg_last_total = dg_h_decay + tl.sum(dg_k_inter, axis=0)
        is_last = tl.arange(0, BT) == (BT - 1)
        dg_cum = dg_cum + tl.where(is_last, dg_last_total, 0.0)

        hv_k_base = offs_t[:, None] * (HV * K_DIM) + hv * K_DIM + offs_k[None, :]
        hv_v_base = offs_t[:, None] * (HV * V_DIM) + hv * V_DIM + offs_v[None, :]
        g_base = offs_t * HV + hv
        tl.store(DQ_hv_ptr + hv_k_base, dq.to(tl.bfloat16))
        tl.store(DK_hv_ptr + hv_k_base, dk.to(tl.bfloat16))
        tl.store(DV_ptr + hv_v_base, dv.to(tl.bfloat16))
        tl.store(DBETA_ptr + g_base, dbeta)
        tl.store(DGCUM_ptr + g_base, dg_cum)

    @triton.jit
    def _triton_varlen_rev_cumsum_kernel(
        DGCUM_ptr,
        DG_ptr,
        T,
        HV: tl.constexpr,
        BT: tl.constexpr,
    ):
        c = tl.program_id(0)
        hv = tl.program_id(1)
        offs_t = c * BT + tl.arange(0, BT)
        mask_t = offs_t < T
        base = offs_t * HV + hv
        dg_c = tl.load(DGCUM_ptr + base, mask=mask_t, other=0.0).to(tl.float32)
        dg_rev = tl.sum(dg_c, axis=0) - tl.cumsum(dg_c, axis=0) + dg_c
        tl.store(DG_ptr + base, dg_rev, mask=mask_t)


def _git_sha(repo: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parse_shape_specs(raw: str, default_hq: int, default_hv: int) -> list[tuple[int, int, int, int]]:
    """Parse comma-separated specs like '4096' or '2x4096' or '4x4096:16:64' into (B, T, hq, hv)."""
    out: list[tuple[int, int, int, int]] = []
    for tok in raw.split(","):
        s = tok.strip()
        if not s:
            continue
        parts = s.split(":")
        bt = parts[0].lower()
        if "x" in bt:
            b_s, t_s = bt.split("x", 1)
            B, T = int(b_s), int(t_s)
        else:
            B, T = 1, int(bt)
        hq = int(parts[1]) if len(parts) > 1 else default_hq
        hv = int(parts[2]) if len(parts) > 2 else default_hv
        out.append((B, T, hq, hv))
    return out


PROD_PREFILL_SHAPES: list[tuple[int, int, int, int]] = [
    (1, 1024, 16, 32),
    (1, 2048, 16, 32),
    (1, 4096, 16, 32),
    (2, 4096, 16, 32),
    (3, 4096, 16, 32),
    (4, 4096, 16, 32),
    (1, 8192, 16, 32),
    (1, 16384, 16, 32),
    (1, 32768, 16, 32),
    (1, 4096, 16, 64),
    (4, 4096, 16, 64),
]

PROD_BWD_SHAPES: list[tuple[int, int, int, int]] = [
    (1, 1024, 16, 32),
    (1, 4096, 16, 32),
    (1, 8192, 16, 32),
    (1, 16384, 16, 32),
    (1, 4096, 16, 64),
    (1, 8192, 16, 64),
]

# Exact 5 priority packed varlen training cases for packed varlen training (GBS256 + GBS4096).
# All document lengths are exact multiples of 32 (zero partial Chunk-32 tails), H = HV = 32.
PACKED_VARLEN_DEFAULT_CASE_IDS: tuple[str, ...] = (
    "g256-s08-r10-m1",
    "g4096-s05-r08-m1",
    "g4096-s04-r09-m1",
    "g4096-s05-r08-m2",
    "g4096-s05-r08-m3",
)

PACKED_VARLEN_BUILTIN_CASES: dict[str, dict[str, Any]] = {
    "g256-s08-r10-m1": {
        "id": "g256-s08-r10-m1",
        "T": 9664,
        "docs": 17,
        "NT64": 156,
        "cu_seqlens": [
            0, 1056, 2112, 3072, 3904, 4640, 5312, 5920, 6496, 6976, 7456, 7904, 8288, 8640, 8960, 9248, 9504, 9664,
        ],
    },
    "g4096-s05-r08-m1": {
        "id": "g4096-s05-r08-m1",
        "T": 57344,
        "docs": 55,
        "NT64": 909,
        "cu_seqlens": [
            0, 1760, 3360, 4864, 6336, 7776, 9120, 10432, 11744, 13024, 14272, 15488, 16704, 17920, 19104, 20288,
            21440, 22592, 23712, 24800, 25888, 26976, 28032, 29088, 30112, 31136, 32160, 33152, 34144, 35136, 36096,
            37056, 38016, 38976, 39904, 40832, 41760, 42688, 43584, 44480, 45376, 46272, 47136, 48000, 48864, 49696,
            50528, 51360, 52192, 53024, 53856, 54656, 55456, 56256, 57056, 57344,
        ],
    },
    "g4096-s04-r09-m1": {
        "id": "g4096-s04-r09-m1",
        "T": 57344,
        "docs": 53,
        "NT64": 910,
        "cu_seqlens": [
            0, 2016, 3744, 5344, 6912, 8352, 9760, 11136, 12480, 13792, 15072, 16320, 17568, 18784, 19968, 21152,
            22304, 23456, 24576, 25696, 26784, 27872, 28928, 29984, 31040, 32064, 33088, 34112, 35104, 36096, 37088,
            38048, 39008, 39968, 40928, 41856, 42784, 43712, 44640, 45536, 46432, 47328, 48192, 49056, 49920, 50784,
            51616, 52448, 53280, 54112, 54944, 55744, 56544, 57344,
        ],
    },
    "g4096-s05-r08-m2": {
        "id": "g4096-s05-r08-m2",
        "T": 57344,
        "docs": 96,
        "NT64": 921,
        "cu_seqlens": [
            0, 800, 1568, 2336, 3104, 3872, 4640, 5408, 6144, 6880, 7616, 8352, 9088, 9824, 10560, 11264, 11968,
            12672, 13376, 14080, 14784, 15488, 16160, 16832, 17504, 18176, 18848, 19520, 20192, 20864, 21504, 22144,
            22784, 23424, 24064, 24704, 25344, 25984, 26624, 27232, 27840, 28448, 29056, 29664, 30272, 30880, 31488,
            32096, 32704, 33280, 33856, 34432, 35008, 35584, 36160, 36736, 37312, 37888, 38432, 38976, 39520, 40064,
            40608, 41152, 41696, 42240, 42784, 43328, 43872, 44416, 44960, 45472, 45984, 46496, 47008, 47520, 48032,
            48544, 49056, 49568, 50080, 50592, 51072, 51552, 52032, 52512, 52992, 53472, 53952, 54432, 54912, 55392,
            55872, 56320, 56768, 57216, 57344,
        ],
    },
    "g4096-s05-r08-m3": {
        "id": "g4096-s05-r08-m3",
        "T": 34336,
        "docs": 105,
        "NT64": 562,
        "cu_seqlens": [
            0, 448, 896, 1344, 1792, 2240, 2688, 3136, 3584, 4032, 4480, 4896, 5312, 5728, 6144, 6560, 6976, 7392,
            7808, 8224, 8640, 9056, 9440, 9824, 10208, 10592, 10976, 11360, 11744, 12128, 12512, 12896, 13280, 13664,
            14048, 14432, 14784, 15136, 15488, 15840, 16192, 16544, 16896, 17248, 17600, 17952, 18304, 18656, 19008,
            19360, 19712, 20064, 20384, 20704, 21024, 21344, 21664, 21984, 22304, 22624, 22944, 23264, 23584, 23904,
            24224, 24544, 24864, 25152, 25440, 25728, 26016, 26304, 26592, 26880, 27168, 27456, 27744, 28032, 28320,
            28576, 28832, 29088, 29344, 29600, 29856, 30112, 30368, 30624, 30880, 31104, 31328, 31552, 31776, 32000,
            32224, 32448, 32672, 32896, 33088, 33280, 33472, 33664, 33856, 34016, 34176, 34336,
        ],
    },
}


def _load_packed_varlen_cases(cases_jsonl: Path | None, case_ids_raw: str) -> list[dict[str, Any]]:
    wanted = [tok.strip() for tok in case_ids_raw.split(",") if tok.strip()] if case_ids_raw else list(PACKED_VARLEN_DEFAULT_CASE_IDS)
    catalog: dict[str, dict[str, Any]] = dict(PACKED_VARLEN_BUILTIN_CASES)
    if cases_jsonl is not None and cases_jsonl.is_file():
        with cases_jsonl.open("r", encoding="utf-8-sig") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if "id" in obj and "cu_seqlens" in obj:
                    catalog[obj["id"]] = obj
    out: list[dict[str, Any]] = []
    for cid in wanted:
        if cid not in catalog:
            raise ValueError(f"Unknown PACKED_VARLEN case id: {cid}")
        out.append(catalog[cid])
    return out


def _parse_int_list(raw: str) -> list[int]:
    return [int(tok.strip()) for tok in raw.split(",") if tok.strip()]


def _read_kfd_gpu_info() -> dict[str, Any]:
    """Read verified CU count, clock, and arch name from Linux KFD sysfs (no PyTorch needed)."""
    info: dict[str, Any] = {
        "device_name": "Unknown-HCU",
        "gcn_arch": "unknown",
        "cu_count": 0,
        "max_clk_mhz": 0,
    }
    nodes_root = Path("/sys/class/kfd/kfd/topology/nodes")
    if not nodes_root.is_dir():
        return info
    for nd in sorted(nodes_root.iterdir()):
        props_f = nd / "properties"
        if not props_f.is_file():
            continue
        kv: dict[str, int] = {}
        for ln in props_f.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = ln.split()
            if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                kv[parts[0]] = int(parts[1])
        simds = kv.get("simd_count", 0)
        simds_per_cu = kv.get("simd_per_cu", 4)
        if simds > 0 and simds_per_cu > 0:
            info["cu_count"] = simds // simds_per_cu
            info["max_clk_mhz"] = kv.get("max_engine_clk_fcompute", 0)
            gfx_ver = kv.get("gfx_target_version", 0)
            if gfx_ver > 0:
                maj = gfx_ver // 10000
                min_v = (gfx_ver % 10000) // 100
                step = gfx_ver % 100
                info["gcn_arch"] = f"gfx{maj}{min_v}{step}"
            name_f = nd / "name"
            if name_f.is_file():
                info["device_name"] = name_f.read_text(encoding="utf-8", errors="replace").strip()
            break
    return info


# ============================================================================
# Torch Backend Helpers
# ============================================================================
class L2Flusher:
    """Flushes GPU L2 cache (8-32 MiB) via a 64 MiB device buffer write outside timed brackets."""

    def __init__(self, torch_mod: Any, size_mb: int = 64) -> None:
        self._torch = torch_mod
        self._buf = torch_mod.empty((size_mb * 1024 * 1024 // 4,), dtype=torch_mod.int32, device="cuda")

    def flush(self) -> None:
        self._buf.zero_()


def _measure_gpu_ms(
    torch_mod: Any,
    fn: Callable[[], Any],
    *,
    mode: str,
    warmup: int,
    iters: int,
    flusher: L2Flusher | None,
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    if mode in ("cold", "both"):
        if flusher is not None:
            flusher.flush()
        torch_mod.cuda.synchronize()
        ev0 = torch_mod.cuda.Event(enable_timing=True)
        ev1 = torch_mod.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch_mod.cuda.synchronize()
        res["cold_ms"] = float(ev0.elapsed_time(ev1))

    if mode in ("steady", "both"):
        for _ in range(warmup):
            fn()
        torch_mod.cuda.synchronize()
        samples_ms: list[float] = []
        for _ in range(iters):
            if flusher is not None:
                flusher.flush()
            ev0 = torch_mod.cuda.Event(enable_timing=True)
            ev1 = torch_mod.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            torch_mod.cuda.synchronize()
            samples_ms.append(float(ev0.elapsed_time(ev1)))
        samples_ms.sort()
        res["steady_median_ms"] = float(statistics.median(samples_ms))
        res["steady_min_ms"] = float(samples_ms[0])
        res["steady_p90_ms"] = float(samples_ms[min(len(samples_ms) - 1, int(0.9 * len(samples_ms)))])
        res["steady_iters"] = iters
    return res


def calibrate_roofline_torch(
    torch_mod: Any,
    *,
    stream_mb: int = 256,
    gemm_n: int = 4096,
    iters: int = 15,
    peak_bw_override: float = 0.0,
    peak_tflops_override: float = 0.0,
) -> dict[str, Any]:
    props = torch_mod.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "unknown")
    cu_count = int(props.multi_processor_count)
    total_vram_mib = int(props.total_memory // (1024 * 1024))

    n_elems = (stream_mb * 1024 * 1024) // 4
    src = torch_mod.empty((n_elems,), dtype=torch_mod.float32, device="cuda")
    dst = torch_mod.empty((n_elems,), dtype=torch_mod.float32, device="cuda")
    src.fill_(1.0)
    for _ in range(5):
        dst.copy_(src)
    torch_mod.cuda.synchronize()
    copy_times: list[float] = []
    for _ in range(iters):
        ev0 = torch_mod.cuda.Event(enable_timing=True)
        ev1 = torch_mod.cuda.Event(enable_timing=True)
        ev0.record()
        dst.copy_(src)
        ev1.record()
        torch_mod.cuda.synchronize()
        copy_times.append(float(ev0.elapsed_time(ev1)))
    copy_med_ms = float(statistics.median(copy_times))
    measured_bw_gbs = (2.0 * float(n_elems) * 4.0) / (copy_med_ms * 1e-3) / 1e9
    del src, dst

    a = torch_mod.randn((gemm_n, gemm_n), dtype=torch_mod.bfloat16, device="cuda")
    b = torch_mod.randn((gemm_n, gemm_n), dtype=torch_mod.bfloat16, device="cuda")
    c = torch_mod.empty((gemm_n, gemm_n), dtype=torch_mod.bfloat16, device="cuda")
    for _ in range(5):
        torch_mod.mm(a, b, out=c)
    torch_mod.cuda.synchronize()
    gemm_times: list[float] = []
    for _ in range(iters):
        ev0 = torch_mod.cuda.Event(enable_timing=True)
        ev1 = torch_mod.cuda.Event(enable_timing=True)
        ev0.record()
        torch_mod.mm(a, b, out=c)
        ev1.record()
        torch_mod.cuda.synchronize()
        gemm_times.append(float(ev0.elapsed_time(ev1)))
    gemm_med_ms = float(statistics.median(gemm_times))
    measured_bf16_tflops = (2.0 * float(gemm_n) ** 3) / (gemm_med_ms * 1e-3) / 1e12
    del a, b, c
    torch_mod.cuda.empty_cache()

    eff_bw = peak_bw_override if peak_bw_override > 0.0 else measured_bw_gbs
    eff_tflops = peak_tflops_override if peak_tflops_override > 0.0 else measured_bf16_tflops
    ridge_ai = (eff_tflops * 1e3) / eff_bw if eff_bw > 0 else 0.0
    return {
        "backend": "torch",
        "device_name": props.name,
        "gcn_arch": arch,
        "cu_count": cu_count,
        "total_vram_mib": total_vram_mib,
        "stream_copy_mb": stream_mb,
        "measured_hbm_bw_gbs": round(measured_bw_gbs, 2),
        "gemm_n": gemm_n,
        "measured_bf16_gemm_tflops": round(measured_bf16_tflops, 2),
        "roofline_bw_gbs": round(eff_bw, 2),
        "roofline_tflops": round(eff_tflops, 2),
        "roofline_ridge_flop_per_byte": round(ridge_ai, 2),
        "bw_source": "override" if peak_bw_override > 0.0 else "empirical_stream_copy",
        "tflops_source": "override" if peak_tflops_override > 0.0 else "empirical_bf16_gemm",
    }


def _try_build_triton_decode_kernel():
    if not _HAS_TRITON:
        return None

    def _run_triton_decode(q, k, v, g, beta, state, scale, use_l2norm):
        B, HQ, K = q.shape
        HV = v.shape[1]
        V = v.shape[2]
        out = q.new_empty((B, HV, V))
        BV = 16
        grid = (V // BV, B * HV)
        _triton_gdn_decode_vfirst_kernel[grid](
            q,
            k,
            v,
            g,
            beta,
            state,
            out,
            scale,
            q.stride(0),
            q.stride(1),
            v.stride(0),
            v.stride(1),
            g.stride(0),
            state.stride(0),
            state.stride(1),
            state.stride(2),
            out.stride(0),
            out.stride(1),
            HQ=HQ,
            HV=HV,
            K_DIM=K,
            BV=BV,
            USE_L2NORM=use_l2norm,
            num_warps=4,
        )
        return out

    return _run_triton_decode


def _try_build_triton_super_decode_chain(torch_mod: Any):
    """Build a fair 4-op Triton 3.2.0 Decode chain (conv1d+split+silu -> gating -> gdn_decode -> rmsnorm_gated)."""
    if not _HAS_TRITON:
        return None

    def _run_triton_4op(
        qkvzba, a_log, dt_bias, conv_state, conv_weight, conv_bias, ssm_states, norm_weight, hq, hv, scale
    ):
        B = int(qkvzba.shape[0])
        q_dim = hq * 128
        v_dim = hv * 128
        conv_dim = 2 * q_dim + v_dim
        z_col_off = conv_dim
        b_col_off = conv_dim + v_dim
        a_col_off = b_col_off + hv

        q_out = torch_mod.empty((B, hq, 128), dtype=torch_mod.bfloat16, device=qkvzba.device)
        k_out = torch_mod.empty((B, hq, 128), dtype=torch_mod.bfloat16, device=qkvzba.device)
        v_out = torch_mod.empty((B, hv, 128), dtype=torch_mod.bfloat16, device=qkvzba.device)
        g_out = torch_mod.empty((B, hv), dtype=torch_mod.float32, device=qkvzba.device)
        beta_out = torch_mod.empty((B, hv), dtype=torch_mod.float32, device=qkvzba.device)
        o_dec = torch_mod.empty((B, hv, 128), dtype=torch_mod.bfloat16, device=qkvzba.device)
        y_out = torch_mod.empty((B, hv, 128), dtype=torch_mod.bfloat16, device=qkvzba.device)

        BLOCK_C = 128
        _triton_conv1d_split_silu_kernel[((conv_dim + BLOCK_C - 1) // BLOCK_C, B)](
            qkvzba, conv_state, conv_weight, conv_bias, q_out, k_out, v_out,
            qkvzba.stride(0), conv_state.stride(0), B,
            Q_DIM=q_dim, V_DIM=v_dim, CONV_DIM=conv_dim, BLOCK_C=BLOCK_C, num_warps=2,
        )
        BLOCK_H = 64 if hv <= 64 else 128
        _triton_decode_gating_kernel[(B,)](
            qkvzba, a_log, dt_bias, g_out, beta_out,
            qkvzba.stride(0), b_col_off, a_col_off, HV=hv, BLOCK_H=BLOCK_H, num_warps=1,
        )
        BV = 16
        _triton_gdn_decode_vfirst_kernel[(128 // BV, B * hv)](
            q_out, k_out, v_out, g_out, beta_out, ssm_states, o_dec, scale,
            q_out.stride(0), q_out.stride(1), v_out.stride(0), v_out.stride(1),
            g_out.stride(0), ssm_states.stride(0), ssm_states.stride(1), ssm_states.stride(2),
            o_dec.stride(0), o_dec.stride(1),
            HQ=hq, HV=hv, K_DIM=128, BV=BV, USE_L2NORM=True, num_warps=4,
        )
        _triton_rmsnorm_gated_kernel[(B * hv,)](
            o_dec, qkvzba, norm_weight, y_out,
            qkvzba.stride(0), z_col_off, HV=hv, D=128, num_warps=2,
        )
        return y_out

    return _run_triton_4op


def _try_get_triton_prefill(torch_mod: Any):
    """Return FLA Triton prefill if installed, else our faithful 4-stage Triton 3.2.0 Chunk-32 GDN prefill."""
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk_gdn  # type: ignore

        return ("triton_fla", fla_chunk_gdn)
    except Exception:
        pass
    if not _HAS_TRITON:
        return (None, None)

    def _run_triton_prefill(q, k, v, g, beta, *, scale, initial_state, state_v_first, use_qk_l2norm):
        # q,k: [B, T, HQ, 128] bf16; v: [B, T, HV, 128] bf16; g,beta: [B, T, HV] fp32
        B, T, HQ, K = q.shape
        HV = v.shape[2]
        V = v.shape[3]
        BT = 32
        NC = (T + BT - 1) // BT
        BV = 64

        q_flat = q.contiguous()
        k_flat = k.contiguous()
        v_flat = v.contiguous()
        g_flat = g.contiguous()
        b_flat = beta.contiguous()

        if use_qk_l2norm:
            qn = torch_mod.empty_like(q_flat)
            kn = torch_mod.empty_like(k_flat)
            _triton_gdn_qk_l2norm_kernel[(B * T * HQ,)](
                q_flat, k_flat, qn, kn, B * T, HQ=HQ, K_DIM=K, num_warps=2
            )
        else:
            qn, kn = q_flat, k_flat

        g_cum = torch_mod.empty_like(g_flat)
        _triton_gdn_chunk_cumsum_kernel[(NC, B * HV)](
            g_flat, g_cum, T, HV=HV, BT=BT, num_warps=2
        )
        w = torch_mod.empty((B, T, HV, K), dtype=torch_mod.bfloat16, device=q.device)
        u = torch_mod.empty((B, T, HV, V), dtype=torch_mod.bfloat16, device=q.device)
        dummy_a = torch_mod.empty((1,), dtype=torch_mod.bfloat16, device=q.device)
        _triton_gdn_chunk_wy_kernel[(NC, B * HV)](
            kn, v_flat, g_cum, b_flat, w, u, dummy_a, T, NC,
            HQ=HQ, HV=HV, K_DIM=K, V_DIM=V, BT=BT, SAVE_A=False, num_warps=4,
        )

        h_chunk = torch_mod.empty((B * HV, NC, K, V), dtype=torch_mod.bfloat16, device=q.device)
        v_new = torch_mod.empty((B, T, HV, V), dtype=torch_mod.bfloat16, device=q.device)
        has_h0 = initial_state is not None
        h0_t = initial_state.contiguous() if has_h0 else torch_mod.empty((1,), dtype=torch_mod.float32, device=q.device)
        ht = torch_mod.empty_like(h0_t) if has_h0 else torch_mod.empty((B, HV, V, K), dtype=torch_mod.bfloat16, device=q.device)
        _triton_gdn_chunk_state_h_kernel[(V // BV, B * HV)](
            kn, w, u, g_cum, h0_t, ht, h_chunk, v_new, T, NC,
            HQ=HQ, HV=HV, K_DIM=K, V_DIM=V, BT=BT, BV=BV,
            HAS_H0=has_h0, STATE_V_FIRST=state_v_first, num_warps=4,
        )

        out = torch_mod.empty((B, T, HV, V), dtype=torch_mod.bfloat16, device=q.device)
        _triton_gdn_chunk_fwd_o_kernel[(V // BV, NC, B * HV)](
            qn, kn, v_new, h_chunk, g_cum, out, scale, T, NC,
            HQ=HQ, HV=HV, K_DIM=K, V_DIM=V, BT=BT, BV=BV, num_warps=4,
        )
        return out, ht

    return ("triton_c32", _run_triton_prefill)


def _try_get_triton_bwd(torch_mod: Any):
    """Build faithful Triton 3.2.0 Chunk-32 GDN Backward (cumsum -> WY+A -> H -> dHu -> dQ/dK/dV/dbeta/dg -> GQA)."""
    if not _HAS_TRITON:
        return (None, None)

    def _run_triton_bwd(q, k, v, g, beta, dout, *, scale, initial_state, dht, state_v_first):
        B, T, HQ, K = q.shape
        HV = v.shape[2]
        V = v.shape[3]
        BT = 32
        NC = (T + BT - 1) // BT
        BV = 64

        q_c = q.contiguous(); k_c = k.contiguous(); v_c = v.contiguous()
        do_c = dout.contiguous(); g_c = g.contiguous(); b_c = beta.contiguous()

        g_cum = torch_mod.empty_like(g_c)
        _triton_gdn_chunk_cumsum_kernel[(NC, B * HV)](g_c, g_cum, T, HV=HV, BT=BT, num_warps=2)

        w = torch_mod.empty((B, T, HV, K), dtype=torch_mod.bfloat16, device=q.device)
        u = torch_mod.empty((B, T, HV, V), dtype=torch_mod.bfloat16, device=q.device)
        a_mat = torch_mod.empty((B * HV, NC, BT, BT), dtype=torch_mod.bfloat16, device=q.device)
        _triton_gdn_chunk_wy_kernel[(NC, B * HV)](
            k_c, v_c, g_cum, b_c, w, u, a_mat, T, NC,
            HQ=HQ, HV=HV, K_DIM=K, V_DIM=V, BT=BT, SAVE_A=True, num_warps=4,
        )

        h_chunk = torch_mod.empty((B * HV, NC, K, V), dtype=torch_mod.bfloat16, device=q.device)
        v_new = torch_mod.empty((B, T, HV, V), dtype=torch_mod.bfloat16, device=q.device)
        has_h0 = initial_state is not None
        h0_t = initial_state.contiguous() if has_h0 else torch_mod.empty((1,), dtype=torch_mod.float32, device=q.device)
        ht_dummy = torch_mod.empty((B, HV, V, K), dtype=torch_mod.float32, device=q.device)
        _triton_gdn_chunk_state_h_kernel[(V // BV, B * HV)](
            k_c, w, u, g_cum, h0_t, ht_dummy, h_chunk, v_new, T, NC,
            HQ=HQ, HV=HV, K_DIM=K, V_DIM=V, BT=BT, BV=BV,
            HAS_H0=has_h0, STATE_V_FIRST=state_v_first, num_warps=4,
        )

        dh_chunk = torch_mod.empty((B * HV, NC, K, V), dtype=torch_mod.bfloat16, device=q.device)
        dv_new = torch_mod.empty((B, T, HV, V), dtype=torch_mod.bfloat16, device=q.device)
        has_dht = dht is not None
        dht_t = dht.contiguous() if has_dht else torch_mod.empty((1,), dtype=torch_mod.float32, device=q.device)
        dh0 = torch_mod.empty((B, HV, V if state_v_first else K, K if state_v_first else V), dtype=torch_mod.float32, device=q.device)
        _triton_gdn_bwd_dhu_kernel[(V // BV, B * HV)](
            q_c, k_c, w, do_c, g_cum, dht_t, dh0, dh_chunk, dv_new, scale, T, NC,
            HQ=HQ, HV=HV, K_DIM=K, V_DIM=V, BT=BT, BV=BV,
            HAS_DHT=has_dht, STATE_V_FIRST=state_v_first, num_warps=4,
        )

        dq_hv = torch_mod.empty((B, T, HV, K), dtype=torch_mod.bfloat16, device=q.device)
        dk_hv = torch_mod.empty((B, T, HV, K), dtype=torch_mod.bfloat16, device=q.device)
        dv = torch_mod.empty((B, T, HV, V), dtype=torch_mod.bfloat16, device=q.device)
        dbeta = torch_mod.empty((B, T, HV), dtype=torch_mod.float32, device=q.device)
        dg_cum = torch_mod.empty((B, T, HV), dtype=torch_mod.float32, device=q.device)
        _triton_gdn_bwd_chunk_dqkvwg_kernel[(NC, B * HV)](
            q_c, k_c, v_c, v_new, do_c, dv_new, h_chunk, dh_chunk, a_mat, g_cum, b_c,
            dq_hv, dk_hv, dv, dbeta, dg_cum, scale, T, NC,
            HQ=HQ, HV=HV, K_DIM=K, V_DIM=V, BT=BT, num_warps=4,
        )

        dg = torch_mod.empty((B, T, HV), dtype=torch_mod.float32, device=q.device)
        _triton_gdn_chunk_rev_cumsum_kernel[(NC, B * HV)](dg_cum, dg, T, HV=HV, BT=BT, num_warps=2)

        if HV > HQ:
            gqa = HV // HQ
            dq = dq_hv.float().view(B, T, HQ, gqa, K).sum(dim=3).to(torch_mod.bfloat16)
            dk = dk_hv.float().view(B, T, HQ, gqa, K).sum(dim=3).to(torch_mod.bfloat16)
        else:
            dq, dk = dq_hv, dk_hv
        return {"dq": dq, "dk": dk, "dv": dv, "dg": dg, "dbeta": dbeta, "dh0": dh0}

    return ("triton_c32_bwd", _run_triton_bwd)


def bench_decode_suite_torch(
    torch_mod: Any,
    hcu_la: Any,
    roofline: dict[str, Any],
    *,
    batches: list[int],
    hq: int,
    hv: int,
    state_dtypes: list[str],
    mode: str,
    warmup: int,
    iters: int,
    flusher: L2Flusher | None,
    compare_triton: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    triton_fn = _try_build_triton_decode_kernel() if compare_triton else None
    scale = 1.0 / math.sqrt(128.0)
    peak_bw = float(roofline["roofline_bw_gbs"])
    adapter = hcu_la.HybridLinearAttnAdapter("gdn", state_v_first=True, use_qk_l2norm=True, scale=scale)

    for sd_name in state_dtypes:
        sd_dtype = torch_mod.bfloat16 if sd_name == "bf16" else torch_mod.float32
        sd_bytes = 2 if sd_name == "bf16" else 4
        for B in batches:
            num_slots = max(B + 4, 64)
            q = torch_mod.randn((B, hq, 128), dtype=torch_mod.bfloat16, device="cuda")
            k = torch_mod.randn((B, hq, 128), dtype=torch_mod.bfloat16, device="cuda")
            v = torch_mod.randn((B, hv, 128), dtype=torch_mod.bfloat16, device="cuda")
            g = -torch_mod.rand((B, hv), dtype=torch_mod.float32, device="cuda") * 0.1
            beta = torch_mod.sigmoid(torch_mod.randn((B, hv), dtype=torch_mod.float32, device="cuda"))
            state = torch_mod.randn((num_slots, hv, 128, 128), dtype=sd_dtype, device="cuda") * 0.01
            idx = torch_mod.arange(B, dtype=torch_mod.int32, device="cuda")

            def _call_hcu() -> Any:
                return adapter.decode(q, k, v, g, beta, ssm_states=state, cache_indices=idx)

            try:
                timings = _measure_gpu_ms(
                    torch_mod, _call_hcu, mode=mode, warmup=warmup, iters=iters, flusher=flusher
                )
            except Exception as exc:
                rows.append({"suite": "decode_paged", "shape": f"B={B},Hq={hq},Hv={hv},{sd_name}", "status": f"ERROR: {exc}"})
                continue

            min_bytes = (
                2 * B * hv * 128 * 128 * sd_bytes
                + 2 * B * hq * 128 * 2
                + 2 * B * hv * 128 * 2
                + 2 * B * hv * 4
            )
            primary_ms = timings.get("steady_median_ms", timings.get("cold_ms", 0.0))
            cold_ms = timings.get("cold_ms", 0.0)
            steady_bw = (min_bytes / (primary_ms * 1e-3) / 1e9) if primary_ms > 0 else 0.0
            cold_bw = (min_bytes / (cold_ms * 1e-3) / 1e9) if cold_ms > 0 else 0.0
            row: dict[str, Any] = {
                "suite": "decode_paged",
                "batch": B,
                "hq": hq,
                "hv": hv,
                "state_dtype": sd_name,
                "min_hbm_bytes": min_bytes,
                **timings,
                "steady_bw_gbs": round(steady_bw, 2),
                "cold_bw_gbs": round(cold_bw, 2),
                "pct_hbm_roofline": round((100.0 * steady_bw / peak_bw) if peak_bw > 0 else 0.0, 2),
                "status": "OK",
            }
            if triton_fn is not None:
                state_tr = state[:B].clone()
                try:
                    t_tr = _measure_gpu_ms(
                        torch_mod,
                        lambda: triton_fn(q, k, v, g, beta, state_tr, scale, True),
                        mode="steady",
                        warmup=max(2, warmup),
                        iters=iters,
                        flusher=flusher,
                    )
                    tr_ms = t_tr["steady_median_ms"]
                    row["triton_steady_ms"] = round(tr_ms, 4)
                    row["speedup_vs_triton"] = round(tr_ms / primary_ms, 3) if primary_ms > 0 else 0.0
                except Exception as exc:
                    row["triton_error"] = str(exc)
            rows.append(row)
    return rows


def bench_super_decode_suite_torch(
    torch_mod: Any,
    hcu_la: Any,
    roofline: dict[str, Any],
    *,
    batches: list[int],
    hq: int,
    hv: int,
    mode: str,
    warmup: int,
    iters: int,
    flusher: L2Flusher | None,
    compare_triton: bool = False,
    verify_triton: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    peak_bw = float(roofline["roofline_bw_gbs"])
    conv_dim = 2 * hq * 128 + hv * 128
    conv_w = 4
    qkvzba_dim = 2 * hq * 128 + 2 * hv * 128 + 2 * hv
    scale = 1.0 / math.sqrt(128.0)
    tr_4op = _try_build_triton_super_decode_chain(torch_mod) if compare_triton else None

    for B in batches:
        num_slots = max(B + 4, 64)
        qkvzba = torch_mod.randn((B, qkvzba_dim), dtype=torch_mod.bfloat16, device="cuda") * 0.1
        a_log = torch_mod.randn((hv,), dtype=torch_mod.float32, device="cuda") * 0.1
        dt_bias = torch_mod.randn((hv,), dtype=torch_mod.bfloat16, device="cuda") * 0.1
        conv_state0 = torch_mod.randn((num_slots, conv_dim, conv_w - 1), dtype=torch_mod.bfloat16, device="cuda") * 0.1
        conv_weight = torch_mod.randn((conv_dim, conv_w), dtype=torch_mod.bfloat16, device="cuda") * 0.1
        conv_bias = torch_mod.randn((conv_dim,), dtype=torch_mod.bfloat16, device="cuda") * 0.1
        ssm_states0 = torch_mod.randn((num_slots, hv, 128, 128), dtype=torch_mod.bfloat16, device="cuda") * 0.01
        norm_weight = torch_mod.ones((128,), dtype=torch_mod.bfloat16, device="cuda")
        cache_indices = torch_mod.arange(B, dtype=torch_mod.int32, device="cuda")
        out = torch_mod.zeros((B, hv, 128), dtype=torch_mod.bfloat16, device="cuda")

        # Verify single step against Triton 4-op chain BEFORE repeated in-place timing mutates state
        tr_rel_l2_y = None
        tr_rel_l2_ssm = None
        if tr_4op is not None and verify_triton:
            cs_f, ssm_f = conv_state0.clone(), ssm_states0.clone()
            y_f = hcu_la.super_decode(
                ssm_states=ssm_f, a_log=a_log, dt_bias=dt_bias,
                conv_state=cs_f, conv_weight=conv_weight, conv_bias=conv_bias,
                norm_weight=norm_weight, cache_indices=cache_indices, qkvzba=qkvzba,
                num_q_heads=hq, num_v_heads=hv, silu_activation=True,
                use_qk_l2norm=True, norm_before_gate=True,
            )
            cs_t, ssm_t = conv_state0[:B].clone(), ssm_states0[:B].clone()
            y_t = tr_4op(qkvzba, a_log, dt_bias, cs_t, conv_weight, conv_bias, ssm_t, norm_weight, hq, hv, scale)
            tr_rel_l2_y = round(
                float(torch_mod.linalg.norm((y_f.float() - y_t.float()).reshape(-1)))
                / max(float(torch_mod.linalg.norm(y_f.float().reshape(-1))), 1e-12),
                5,
            )
            tr_rel_l2_ssm = round(
                float(torch_mod.linalg.norm((ssm_f[:B].float() - ssm_t.float()).reshape(-1)))
                / max(float(torch_mod.linalg.norm(ssm_f[:B].float().reshape(-1))), 1e-12),
                5,
            )

        conv_state = conv_state0.clone()
        ssm_states = ssm_states0.clone()

        def _call_super() -> Any:
            return hcu_la.super_decode(
                ssm_states=ssm_states, a_log=a_log, dt_bias=dt_bias,
                conv_state=conv_state, conv_weight=conv_weight, conv_bias=conv_bias,
                norm_weight=norm_weight, cache_indices=cache_indices, qkvzba=qkvzba,
                num_q_heads=hq, num_v_heads=hv, silu_activation=True,
                use_qk_l2norm=True, norm_before_gate=True, out=out,
            )

        try:
            timings = _measure_gpu_ms(
                torch_mod, _call_super, mode=mode, warmup=warmup, iters=iters, flusher=flusher
            )
            if not torch_mod.isfinite(out).all().item() or not out.count_nonzero().item():
                raise RuntimeError("SuperDecode returned non-finite or all-zero output")
        except Exception as exc:
            rows.append({"suite": "super_decode", "shape": f"B={B},Hq={hq},Hv={hv},bf16", "status": f"ERROR: {exc}"})
            continue

        min_bytes = (
            2 * B * hv * 128 * 128 * 2
            + 2 * B * conv_dim * (conv_w - 1) * 2
            + B * qkvzba_dim * 2
            + B * hv * 128 * 2
            + conv_dim * (conv_w + 1) * 2
        )
        primary_ms = timings.get("steady_median_ms", timings.get("cold_ms", 0.0))
        cold_ms = timings.get("cold_ms", 0.0)
        steady_bw = (min_bytes / (primary_ms * 1e-3) / 1e9) if primary_ms > 0 else 0.0
        cold_bw = (min_bytes / (cold_ms * 1e-3) / 1e9) if cold_ms > 0 else 0.0
        row: dict[str, Any] = {
            "suite": "super_decode",
            "batch": B,
            "hq": hq,
            "hv": hv,
            "state_dtype": "bf16",
            "min_hbm_bytes": min_bytes,
            **timings,
            "steady_bw_gbs": round(steady_bw, 2),
            "cold_bw_gbs": round(cold_bw, 2),
            "pct_hbm_roofline": round((100.0 * steady_bw / peak_bw) if peak_bw > 0 else 0.0, 2),
            "status": "OK",
        }
        if tr_rel_l2_y is not None:
            row["triton_rel_l2_y"] = tr_rel_l2_y
            row["triton_rel_l2_ssm"] = tr_rel_l2_ssm
        if tr_4op is not None:
            cs_tr = conv_state0[:B].clone()
            ssm_tr = ssm_states0[:B].clone()
            try:
                t_tr = _measure_gpu_ms(
                    torch_mod,
                    lambda: tr_4op(qkvzba, a_log, dt_bias, cs_tr, conv_weight, conv_bias, ssm_tr, norm_weight, hq, hv, scale),
                    mode="steady", warmup=max(2, warmup), iters=iters, flusher=flusher,
                )
                tr_ms = t_tr["steady_median_ms"]
                row["triton_backend"] = "triton_4op_chain"
                row["triton_steady_ms"] = round(tr_ms, 4)
                row["speedup_vs_triton"] = round(tr_ms / primary_ms, 3) if primary_ms > 0 else 0.0
            except Exception as exc:
                row["triton_error"] = str(exc)
        rows.append(row)
    return rows


def bench_rmsnorm_suite_torch(
    torch_mod: Any,
    hcu_la: Any,
    roofline: dict[str, Any],
    *,
    mode: str,
    warmup: int,
    iters: int,
    flusher: L2Flusher | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    peak_bw = float(roofline["roofline_bw_gbs"])
    hv = 32
    for M in (1, 16, 64, 4096):
        x = torch_mod.randn((M, hv, 128), dtype=torch_mod.bfloat16, device="cuda")
        z = torch_mod.randn((M, hv, 128), dtype=torch_mod.bfloat16, device="cuda")
        w = torch_mod.ones((128,), dtype=torch_mod.bfloat16, device="cuda")
        out = torch_mod.empty_like(x)
        try:
            timings = _measure_gpu_ms(
                torch_mod,
                lambda: hcu_la.rmsnorm_gated(x, w, z, norm_before_gate=True, out=out),
                mode=mode, warmup=warmup, iters=iters, flusher=flusher,
            )
        except Exception as exc:
            rows.append({"suite": "rmsnorm_gated", "shape": f"M={M},Hv={hv}", "status": f"ERROR: {exc}"})
            continue
        min_bytes = 3 * M * hv * 128 * 2
        primary_ms = timings.get("steady_median_ms", timings.get("cold_ms", 0.0))
        steady_bw = (min_bytes / (primary_ms * 1e-3) / 1e9) if primary_ms > 0 else 0.0
        rows.append(
            {
                "suite": "rmsnorm_gated",
                "rows": M,
                "hv": hv,
                "min_hbm_bytes": min_bytes,
                **timings,
                "steady_bw_gbs": round(steady_bw, 2),
                "pct_hbm_roofline": round((100.0 * steady_bw / peak_bw) if peak_bw > 0 else 0.0, 2),
                "status": "OK",
            }
        )
    return rows


def bench_prefill_suite_torch(
    torch_mod: Any,
    hcu_la: Any,
    roofline: dict[str, Any],
    *,
    shapes: list[tuple[int, int, int, int]],
    state_dtypes: list[str],
    mode: str,
    warmup: int,
    iters: int,
    flusher: L2Flusher | None,
    compare_triton: bool,
    verify_triton: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    peak_tflops = float(roofline["roofline_tflops"])
    peak_bw = float(roofline["roofline_bw_gbs"])
    scale = 1.0 / math.sqrt(128.0)
    tr_kind, tr_fn = _try_get_triton_prefill(torch_mod) if compare_triton else (None, None)

    for sd_name in state_dtypes:
        sd_dtype = torch_mod.bfloat16 if sd_name == "bf16" else torch_mod.float32
        sd_bytes = 2 if sd_name == "bf16" else 4
        for B, T, hq, hv in shapes:
            q = torch_mod.randn((B, T, hq, 128), dtype=torch_mod.bfloat16, device="cuda") * 0.1
            k = torch_mod.randn((B, T, hq, 128), dtype=torch_mod.bfloat16, device="cuda") * 0.1
            v = torch_mod.randn((B, T, hv, 128), dtype=torch_mod.bfloat16, device="cuda") * 0.1
            g = -torch_mod.rand((B, T, hv), dtype=torch_mod.float32, device="cuda") * 0.05
            beta = torch_mod.sigmoid(torch_mod.randn((B, T, hv), dtype=torch_mod.float32, device="cuda"))
            h0 = torch_mod.randn((B, hv, 128, 128), dtype=sd_dtype, device="cuda") * 0.01
            last_res: dict[str, Any] = {}

            def _call_prefill() -> Any:
                o_t, ht_t = hcu_la.chunk_gated_delta_rule(
                    q, k, v, g, beta, scale=scale, initial_state=h0,
                    output_final_state=True, state_v_first=True,
                    use_qk_l2norm=True, auto_cp=True,
                )
                last_res["o"] = o_t
                last_res["ht"] = ht_t
                return o_t, ht_t

            try:
                timings = _measure_gpu_ms(
                    torch_mod, _call_prefill, mode=mode, warmup=warmup, iters=iters, flusher=flusher
                )
            except Exception as exc:
                rows.append({"suite": "prefill", "shape": f"{B}x{T} ({hq},{hv}) {sd_name}", "status": f"ERROR: {exc}"})
                continue

            ledger = fwd_useful_ledger.raw_full5_ledger([T] * B, hq, hv)
            useful_flops = float(ledger["canonical_useful_flops"])
            min_bytes = (
                2 * B * T * hq * 128 * 2
                + 2 * B * T * hv * 128 * 2
                + 2 * B * T * hv * 4
                + 2 * B * hv * 128 * 128 * sd_bytes
            )
            primary_ms = timings.get("steady_median_ms", timings.get("cold_ms", 0.0))
            cold_ms = timings.get("cold_ms", 0.0)
            steady_tflops = (useful_flops / (primary_ms * 1e-3) / 1e12) if primary_ms > 0 else 0.0
            cold_tflops = (useful_flops / (cold_ms * 1e-3) / 1e12) if cold_ms > 0 else 0.0
            steady_bw = (min_bytes / (primary_ms * 1e-3) / 1e9) if primary_ms > 0 else 0.0

            row: dict[str, Any] = {
                "suite": "prefill",
                "batch": B,
                "seq_len": T,
                "hq": hq,
                "hv": hv,
                "state_dtype": sd_name,
                "canonical_useful_flops": int(useful_flops),
                "min_hbm_bytes": min_bytes,
                "arith_intensity": round(useful_flops / float(min_bytes), 2),
                **timings,
                "steady_tflops": round(steady_tflops, 2),
                "cold_tflops": round(cold_tflops, 2),
                "pct_mfu": round((100.0 * steady_tflops / peak_tflops) if peak_tflops > 0 else 0.0, 2),
                "steady_bw_gbs": round(steady_bw, 2),
                "pct_hbm_roofline": round((100.0 * steady_bw / peak_bw) if peak_bw > 0 else 0.0, 2),
                "status": "OK",
            }

            if tr_fn is not None:
                try:
                    if tr_kind == "triton_fla":
                        def _call_tr():
                            return tr_fn(
                                q, k, v, g, beta, scale=scale, initial_state=h0.float(),
                                output_final_state=True, use_qk_l2norm_in_kernel=True,
                            )
                    else:
                        def _call_tr():
                            return tr_fn(
                                q, k, v, g, beta, scale=scale, initial_state=h0,
                                state_v_first=True, use_qk_l2norm=True,
                            )
                    if verify_triton:
                        out = last_res["o"]
                        ht = last_res["ht"]
                        tr_o, tr_ht = _call_tr()
                        diff_o = float(torch_mod.linalg.norm((out.float() - tr_o.float()).reshape(-1))) / max(
                            float(torch_mod.linalg.norm(out.float().reshape(-1))), 1e-12
                        )
                        diff_h = float(torch_mod.linalg.norm((ht.float() - tr_ht.float()).reshape(-1))) / max(
                            float(torch_mod.linalg.norm(ht.float().reshape(-1))), 1e-12
                        )
                        row["triton_rel_l2_o"] = round(diff_o, 5)
                        row["triton_rel_l2_ht"] = round(diff_h, 5)

                    t_tr = _measure_gpu_ms(
                        torch_mod, _call_tr, mode="steady",
                        warmup=max(2, warmup), iters=iters, flusher=flusher,
                    )
                    tr_ms = t_tr["steady_median_ms"]
                    row["triton_backend"] = tr_kind
                    row["triton_steady_ms"] = round(tr_ms, 4)
                    row["speedup_vs_triton"] = round(tr_ms / primary_ms, 3) if primary_ms > 0 else 0.0
                except Exception as exc:
                    row["triton_error"] = str(exc)

            rows.append(row)
    return rows


def bench_bwd_suite_torch(
    torch_mod: Any,
    hcu_la: Any,
    roofline: dict[str, Any],
    *,
    shapes: list[tuple[int, int, int, int]],
    mode: str,
    warmup: int,
    iters: int,
    flusher: L2Flusher | None,
    compare_triton: bool = False,
    verify_triton: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    peak_tflops = float(roofline["roofline_tflops"])
    peak_bw = float(roofline["roofline_bw_gbs"])
    scale = 1.0 / math.sqrt(128.0)
    tr_kind, tr_bwd = _try_get_triton_bwd(torch_mod) if compare_triton else (None, None)
    bwd_flags = int(hcu_la.HcuLaFlags.STATE_V_FIRST | hcu_la.HcuLaFlags.AUTO_CP)

    for B, T, hq, hv in shapes:
        q = torch_mod.randn((B, T, hq, 128), dtype=torch_mod.bfloat16, device="cuda") * 0.1
        k = torch_mod.randn((B, T, hq, 128), dtype=torch_mod.bfloat16, device="cuda") * 0.1
        v = torch_mod.randn((B, T, hv, 128), dtype=torch_mod.bfloat16, device="cuda") * 0.1
        dout = torch_mod.randn((B, T, hv, 128), dtype=torch_mod.bfloat16, device="cuda") * 0.1
        g = -torch_mod.rand((B, T, hv), dtype=torch_mod.float32, device="cuda") * 0.05
        beta = torch_mod.sigmoid(torch_mod.randn((B, T, hv), dtype=torch_mod.float32, device="cuda"))
        h0 = torch_mod.randn((B, hv, 128, 128), dtype=torch_mod.float32, device="cuda") * 0.01
        dht = torch_mod.randn((B, hv, 128, 128), dtype=torch_mod.float32, device="cuda") * 0.01

        def _call_bwd() -> dict[str, Any]:
            dq, dk, dv, dg, dbeta, _dw, _dz, _dd, dh0 = hcu_la.bwd_op(
                q, k, v, g, beta, None, dout, h0, dht,
                None, None, None, None, None, None,
                None, None, None, None, None, None,
                int(hcu_la.HcuLaVariant.GDN),
                int(hcu_la.HcuLaCkptMode.NONE_RECOMPUTE),
                bwd_flags,
                scale,
            )
            return {"dq": dq, "dk": dk, "dv": dv, "dg": dg, "dbeta": dbeta, "dh0": dh0}

        try:
            timings = _measure_gpu_ms(
                torch_mod, _call_bwd, mode=mode, warmup=warmup, iters=iters, flusher=flusher
            )
        except Exception as exc:
            rows.append({"suite": "bwd", "shape": f"{B}x{T} ({hq},{hv})", "status": f"ERROR: {exc}"})
            continue

        ledger = bwd_useful_ledger.raw_full6_ledger([T] * B, hq, hv)
        useful_flops = float(ledger["canonical_useful_flops"])
        min_bytes = (
            4 * B * T * hq * 128 * 2
            + 3 * B * T * hv * 128 * 2
            + 4 * B * T * hv * 4
            + 3 * B * hv * 128 * 128 * 4
        )
        primary_ms = timings.get("steady_median_ms", timings.get("cold_ms", 0.0))
        cold_ms = timings.get("cold_ms", 0.0)
        steady_tflops = (useful_flops / (primary_ms * 1e-3) / 1e12) if primary_ms > 0 else 0.0
        cold_tflops = (useful_flops / (cold_ms * 1e-3) / 1e12) if cold_ms > 0 else 0.0
        steady_bw = (min_bytes / (primary_ms * 1e-3) / 1e9) if primary_ms > 0 else 0.0
        row: dict[str, Any] = {
            "suite": "bwd",
            "batch": B,
            "seq_len": T,
            "hq": hq,
            "hv": hv,
            "state_dtype": "fp32",
            "canonical_useful_flops": int(useful_flops),
            "min_hbm_bytes": min_bytes,
            **timings,
            "steady_tflops": round(steady_tflops, 2),
            "cold_tflops": round(cold_tflops, 2),
            "pct_mfu": round((100.0 * steady_tflops / peak_tflops) if peak_tflops > 0 else 0.0, 2),
            "steady_bw_gbs": round(steady_bw, 2),
            "pct_hbm_roofline": round((100.0 * steady_bw / peak_bw) if peak_bw > 0 else 0.0, 2),
            "status": "OK",
        }
        if tr_bwd is not None:
            try:
                def _call_tr_bwd():
                    return tr_bwd(q, k, v, g, beta, dout, scale=scale, initial_state=h0, dht=dht, state_v_first=True)
                if verify_triton:
                    ref = _call_bwd()
                    tr_res = _call_tr_bwd()
                    for gname in ("dq", "dk", "dv", "dg", "dbeta", "dh0"):
                        a_t = ref[gname].float().reshape(-1)
                        b_t = tr_res[gname].float().reshape(-1)
                        row[f"triton_rel_l2_{gname}"] = round(
                            float(torch_mod.linalg.norm(a_t - b_t)) / max(float(torch_mod.linalg.norm(a_t)), 1e-12),
                            5,
                        )
                t_tr = _measure_gpu_ms(
                    torch_mod, _call_tr_bwd, mode="steady",
                    warmup=max(2, warmup), iters=iters, flusher=flusher,
                )
                tr_ms = t_tr["steady_median_ms"]
                row["triton_backend"] = tr_kind
                row["triton_steady_ms"] = round(tr_ms, 4)
                row["speedup_vs_triton"] = round(tr_ms / primary_ms, 3) if primary_ms > 0 else 0.0
            except Exception as exc:
                row["triton_error"] = str(exc)
        rows.append(row)
    return rows


def _try_get_triton_packed_varlen_varlen(torch_mod: Any) -> tuple[str | None, Any]:
    """Return Triton 3.2.0 packed-varlen packed varlen FWD+BWD runner (LPT + 32-head interleave)."""
    if not _HAS_TRITON:
        return None, None

    def _run_varlen_fwd(q, k, v, g, beta, cu_i32, doc_order, scale: float, many_docs: bool):
        _, T, Hq, K = q.shape
        Hv = v.shape[2]
        V = v.shape[3]
        BT = 32
        NT = T // BT
        N = cu_i32.numel() - 1
        BV_H = 128 if many_docs else 64
        warps_h = 4 if many_docs else 2

        g_cum = torch_mod.empty_like(g, dtype=torch_mod.float32)
        w = torch_mod.empty((1, T, Hv, K), dtype=torch_mod.bfloat16, device=q.device)
        u = torch_mod.empty((1, T, Hv, V), dtype=torch_mod.bfloat16, device=q.device)
        h_chunks = torch_mod.empty((NT, Hv, K, V), dtype=torch_mod.bfloat16, device=q.device)
        v_new = torch_mod.empty((1, T, Hv, V), dtype=torch_mod.bfloat16, device=q.device)
        o = torch_mod.empty((1, T, Hv, V), dtype=torch_mod.bfloat16, device=q.device)

        _triton_varlen_cumsum_kernel[(NT, Hv)](g, g_cum, T, HV=Hv, BT=BT, num_warps=1)
        _triton_varlen_wy_kernel[(NT, Hv)](
            k, v, g_cum, beta, w, u, g_cum, T, NT,
            HQ=Hq, HV=Hv, K_DIM=K, V_DIM=V, BT=BT, SAVE_A=False, num_warps=4,
        )
        _triton_varlen_state_h_kernel[(V // BV_H, N * Hv)](
            k, w, u, g_cum, cu_i32, doc_order, h_chunks, v_new,
            HV=Hv, HQ=Hq, K_DIM=K, V_DIM=V, BT=BT, BV=BV_H, num_warps=warps_h,
        )
        BV_O = 64
        _triton_varlen_fwd_o_kernel[(V // BV_O, NT, Hv)](
            q, k, v_new, h_chunks, g_cum, o, scale,
            HQ=Hq, HV=Hv, K_DIM=K, V_DIM=V, BT=BT, BV=BV_O, num_warps=2,
        )
        return o

    def _run_varlen_bwd(q, k, v, g, beta, dout, cu_i32, doc_order, scale: float, many_docs: bool):
        _, T, Hq, K = q.shape
        Hv = v.shape[2]
        V = v.shape[3]
        BT = 32
        NT = T // BT
        N = cu_i32.numel() - 1
        BV_H = 128 if many_docs else 64
        warps_h = 4 if many_docs else 2

        g_cum = torch_mod.empty_like(g, dtype=torch_mod.float32)
        w = torch_mod.empty((1, T, Hv, K), dtype=torch_mod.bfloat16, device=q.device)
        u = torch_mod.empty((1, T, Hv, V), dtype=torch_mod.bfloat16, device=q.device)
        a_mat = torch_mod.empty((NT, Hv, BT, BT), dtype=torch_mod.bfloat16, device=q.device)
        h_chunks = torch_mod.empty((NT, Hv, K, V), dtype=torch_mod.bfloat16, device=q.device)
        v_new = torch_mod.empty((1, T, Hv, V), dtype=torch_mod.bfloat16, device=q.device)
        dh_chunks = torch_mod.empty((NT, Hv, K, V), dtype=torch_mod.bfloat16, device=q.device)
        dv_new = torch_mod.empty((1, T, Hv, V), dtype=torch_mod.bfloat16, device=q.device)

        dq_hv = torch_mod.empty((1, T, Hv, K), dtype=torch_mod.bfloat16, device=q.device)
        dk_hv = torch_mod.empty((1, T, Hv, K), dtype=torch_mod.bfloat16, device=q.device)
        dv = torch_mod.empty((1, T, Hv, V), dtype=torch_mod.bfloat16, device=q.device)
        dbeta = torch_mod.empty((1, T, Hv), dtype=torch_mod.float32, device=q.device)
        dg_cum = torch_mod.empty((1, T, Hv), dtype=torch_mod.float32, device=q.device)
        dg = torch_mod.empty((1, T, Hv), dtype=torch_mod.float32, device=q.device)

        _triton_varlen_cumsum_kernel[(NT, Hv)](g, g_cum, T, HV=Hv, BT=BT, num_warps=1)
        _triton_varlen_wy_kernel[(NT, Hv)](
            k, v, g_cum, beta, w, u, a_mat, T, NT,
            HQ=Hq, HV=Hv, K_DIM=K, V_DIM=V, BT=BT, SAVE_A=True, num_warps=4,
        )
        _triton_varlen_state_h_kernel[(V // BV_H, N * Hv)](
            k, w, u, g_cum, cu_i32, doc_order, h_chunks, v_new,
            HV=Hv, HQ=Hq, K_DIM=K, V_DIM=V, BT=BT, BV=BV_H, num_warps=warps_h,
        )
        _triton_varlen_bwd_dhu_kernel[(V // 64, N * Hv)](
            q, k, w, dout, g_cum, cu_i32, doc_order, dh_chunks, dv_new, scale,
            HQ=Hq, HV=Hv, K_DIM=K, V_DIM=V, BT=BT, BV=64, num_warps=4,
        )
        _triton_varlen_bwd_dqkvwg_kernel[(NT, Hv)](
            q, k, v, v_new, dout, dv_new, h_chunks, dh_chunks, a_mat, g_cum, beta,
            dq_hv, dk_hv, dv, dbeta, dg_cum, scale,
            HQ=Hq, HV=Hv, K_DIM=K, V_DIM=V, BT=BT, num_warps=4,
        )
        _triton_varlen_rev_cumsum_kernel[(NT, Hv)](dg_cum, dg, T, HV=Hv, BT=BT, num_warps=1)

        if Hq == Hv:
            dq, dk = dq_hv, dk_hv
        else:
            gqa = Hv // Hq
            dq = dq_hv.view(1, T, Hq, gqa, K).float().sum(dim=3).to(torch_mod.bfloat16)
            dk = dk_hv.view(1, T, Hq, gqa, K).float().sum(dim=3).to(torch_mod.bfloat16)
        return {"dq": dq, "dk": dk, "dv": dv, "dg": dg, "dbeta": dbeta}

    return "triton_packed_varlen_c32", (_run_varlen_fwd, _run_varlen_bwd)


def bench_packed_varlen_suite_torch(
    torch_mod: Any,
    hcu_la: Any,
    roofline: dict[str, Any],
    *,
    cases: list[dict[str, Any]],
    hq: int,
    hv: int,
    mode: str,
    warmup: int,
    iters: int,
    flusher: L2Flusher | None,
    compare_triton: bool = False,
    verify_triton: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    peak_tflops = float(roofline["roofline_tflops"])
    peak_bw = float(roofline["roofline_bw_gbs"])
    scale = 1.0 / math.sqrt(128.0)
    tr_kind, tr_pair = _try_get_triton_packed_varlen_varlen(torch_mod) if compare_triton else (None, None)
    lib = hcu_la.get_library()
    auto_cp_flag = int(hcu_la.HcuLaFlags.AUTO_CP)

    for case in cases:
        cid = case["id"]
        cu_list = [int(x) for x in case["cu_seqlens"]]
        lengths = [b - a for a, b in zip(cu_list, cu_list[1:])]
        T = cu_list[-1]
        N = len(lengths)
        many_docs = N >= 48

        torch_mod.manual_seed(1218)
        cu_i64 = torch_mod.tensor(cu_list, dtype=torch_mod.int64, device="cuda")
        cu_i32 = torch_mod.tensor(cu_list, dtype=torch_mod.int32, device="cuda")
        doc_order_list = sorted(range(N), key=lambda i: (-lengths[i], i))
        doc_order = torch_mod.tensor(doc_order_list, dtype=torch_mod.int32, device="cuda")

        q_raw = torch_mod.randn((1, T, hq, 128), dtype=torch_mod.bfloat16, device="cuda")
        k_raw = torch_mod.randn((1, T, hq, 128), dtype=torch_mod.bfloat16, device="cuda")
        q = (q_raw.float() * torch_mod.rsqrt((q_raw.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6)).to(torch_mod.bfloat16).contiguous()
        k = (k_raw.float() * torch_mod.rsqrt((k_raw.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6)).to(torch_mod.bfloat16).contiguous()
        v = (torch_mod.randn((1, T, hv, 128), dtype=torch_mod.bfloat16, device="cuda") * 0.2).contiguous()
        g = (
            -torch_mod.linspace(0.02, 1.5, hv, device="cuda")
            * torch_mod.nn.functional.softplus(torch_mod.randn((1, T, hv), dtype=torch_mod.float32, device="cuda") - 2.5)
        ).contiguous()
        beta = torch_mod.sigmoid(torch_mod.randn((1, T, hv), dtype=torch_mod.float32, device="cuda")).contiguous()
        dout = (torch_mod.randn((1, T, hv, 128), dtype=torch_mod.bfloat16, device="cuda") * 0.25).contiguous()

        co_tuple, total_chunks = lib.prepare_varlen_chunk_offsets(cu_list, T)
        chunk_offsets = torch_mod.tensor(co_tuple, dtype=torch_mod.int64, device="cuda")
        last_fwd: dict[str, Any] = {}

        def _call_fwd():
            o_t, _ = hcu_la.chunk_gated_delta_rule(
                q, k, v, g, beta, scale=scale, initial_state=None,
                output_final_state=False, state_v_first=False,
                use_qk_l2norm=False, cu_seqlens=cu_i64,
                chunk_offsets=chunk_offsets, host_cu_seqlens=cu_list, auto_cp=True,
            )
            last_fwd["o"] = o_t
            return o_t

        def _call_bwd():
            dq, dk, dv, dg, dbeta, _dw, _dz, _dd, _dh0 = hcu_la.bwd_op(
                q, k, v, g, beta, None, dout, None, None,
                None, None, None, None, cu_i64, chunk_offsets,
                None, None, None, None, None, None,
                int(hcu_la.HcuLaVariant.GDN),
                int(hcu_la.HcuLaCkptMode.NONE_RECOMPUTE),
                auto_cp_flag,
                scale,
                is_varlen=True,
                num_sequences=N,
                total_chunks=total_chunks,
                host_cu_seqlens=cu_list,
            )
            return {"dq": dq, "dk": dk, "dv": dv, "dg": dg, "dbeta": dbeta}

        fwd_ms = 0.0
        tr_fwd_ms = 0.0
        bwd_ms = 0.0
        tr_bwd_ms = 0.0

        try:
            t_fwd = _measure_gpu_ms(torch_mod, _call_fwd, mode=mode, warmup=warmup, iters=iters, flusher=flusher)
            fwd_ledger = fwd_useful_ledger.raw_full5_ledger(lengths, hq, hv)
            fwd_flops = float(fwd_ledger["canonical_useful_flops"])
            fwd_bytes = 2 * T * hq * 128 * 2 + 2 * T * hv * 128 * 2 + 2 * T * hv * 4
            fwd_ms = t_fwd.get("steady_median_ms", t_fwd.get("cold_ms", 0.0))
            fwd_tflops = (fwd_flops / (fwd_ms * 1e-3) / 1e12) if fwd_ms > 0 else 0.0
            fwd_bw = (fwd_bytes / (fwd_ms * 1e-3) / 1e9) if fwd_ms > 0 else 0.0
            row_fwd: dict[str, Any] = {
                "suite": "packed_varlen_fwd",
                "case_id": cid,
                "docs": N,
                "seq_len": T,
                "hq": hq,
                "hv": hv,
                "canonical_useful_flops": int(fwd_flops),
                "min_hbm_bytes": fwd_bytes,
                **t_fwd,
                "steady_tflops": round(fwd_tflops, 2),
                "pct_mfu": round((100.0 * fwd_tflops / peak_tflops) if peak_tflops > 0 else 0.0, 2),
                "steady_bw_gbs": round(fwd_bw, 2),
                "pct_hbm_roofline": round((100.0 * fwd_bw / peak_bw) if peak_bw > 0 else 0.0, 2),
                "status": "OK",
            }
            if tr_pair is not None:
                tr_fwd_fn, _ = tr_pair
                try:
                    def _call_tr_fwd():
                        return tr_fwd_fn(q, k, v, g, beta, cu_i32, doc_order, scale, many_docs)
                    if verify_triton:
                        out = _call_fwd()
                        tr_o = _call_tr_fwd()
                        row_fwd["triton_rel_l2_o"] = round(
                            float(torch_mod.linalg.norm((out.float() - tr_o.float()).reshape(-1)))
                            / max(float(torch_mod.linalg.norm(out.float().reshape(-1))), 1e-12),
                            5,
                        )
                    t_tr_f = _measure_gpu_ms(
                        torch_mod, _call_tr_fwd, mode="steady",
                        warmup=max(2, warmup), iters=iters, flusher=flusher,
                    )
                    tr_fwd_ms = t_tr_f["steady_median_ms"]
                    row_fwd["triton_backend"] = tr_kind
                    row_fwd["triton_steady_ms"] = round(tr_fwd_ms, 4)
                    row_fwd["speedup_vs_triton"] = round(tr_fwd_ms / fwd_ms, 3) if fwd_ms > 0 else 0.0
                except Exception as exc:
                    row_fwd["triton_error"] = str(exc)
            rows.append(row_fwd)
        except Exception as exc:
            rows.append({"suite": "packed_varlen_fwd", "case_id": cid, "shape": f"{cid} T={T} N={N}", "status": f"ERROR: {exc}"})

        try:
            t_bwd = _measure_gpu_ms(torch_mod, _call_bwd, mode=mode, warmup=warmup, iters=iters, flusher=flusher)
            bwd_ledger = bwd_useful_ledger.raw_full6_ledger(lengths, hq, hv)
            bwd_flops = float(bwd_ledger["canonical_useful_flops"])
            bwd_bytes = 4 * T * hq * 128 * 2 + 3 * T * hv * 128 * 2 + 4 * T * hv * 4
            bwd_ms = t_bwd.get("steady_median_ms", t_bwd.get("cold_ms", 0.0))
            bwd_tflops = (bwd_flops / (bwd_ms * 1e-3) / 1e12) if bwd_ms > 0 else 0.0
            bwd_bw = (bwd_bytes / (bwd_ms * 1e-3) / 1e9) if bwd_ms > 0 else 0.0
            row_bwd: dict[str, Any] = {
                "suite": "packed_varlen_bwd",
                "case_id": cid,
                "docs": N,
                "seq_len": T,
                "hq": hq,
                "hv": hv,
                "canonical_useful_flops": int(bwd_flops),
                "min_hbm_bytes": bwd_bytes,
                **t_bwd,
                "steady_tflops": round(bwd_tflops, 2),
                "pct_mfu": round((100.0 * bwd_tflops / peak_tflops) if peak_tflops > 0 else 0.0, 2),
                "steady_bw_gbs": round(bwd_bw, 2),
                "pct_hbm_roofline": round((100.0 * bwd_bw / peak_bw) if peak_bw > 0 else 0.0, 2),
                "status": "OK",
            }
            if tr_pair is not None:
                _, tr_bwd_fn = tr_pair
                try:
                    def _call_tr_bwd():
                        return tr_bwd_fn(q, k, v, g, beta, dout, cu_i32, doc_order, scale, many_docs)
                    if verify_triton:
                        ref_b = _call_bwd()
                        tr_b = _call_tr_bwd()
                        for gname in ("dq", "dk", "dv", "dg", "dbeta"):
                            a_t = ref_b[gname].float().reshape(-1)
                            b_t = tr_b[gname].float().reshape(-1)
                            row_bwd[f"triton_rel_l2_{gname}"] = round(
                                float(torch_mod.linalg.norm(a_t - b_t)) / max(float(torch_mod.linalg.norm(a_t)), 1e-12),
                                5,
                            )
                    t_tr_b = _measure_gpu_ms(
                        torch_mod, _call_tr_bwd, mode="steady",
                        warmup=max(2, warmup), iters=iters, flusher=flusher,
                    )
                    tr_bwd_ms = t_tr_b["steady_median_ms"]
                    row_bwd["triton_backend"] = tr_kind
                    row_bwd["triton_steady_ms"] = round(tr_bwd_ms, 4)
                    row_bwd["speedup_vs_triton"] = round(tr_bwd_ms / bwd_ms, 3) if bwd_ms > 0 else 0.0
                except Exception as exc:
                    row_bwd["triton_error"] = str(exc)
            rows.append(row_bwd)
        except Exception as exc:
            rows.append({"suite": "packed_varlen_bwd", "case_id": cid, "shape": f"{cid} T={T} N={N}", "status": f"ERROR: {exc}"})

        if fwd_ms > 0 and bwd_ms > 0:
            step_ms = 2.0 * fwd_ms + bwd_ms
            row_step: dict[str, Any] = {
                "suite": "packed_varlen_step",
                "case_id": cid,
                "docs": N,
                "seq_len": T,
                "hq": hq,
                "hv": hv,
                "steady_median_ms": round(step_ms, 4),
                "fwd_ms": round(fwd_ms, 4),
                "bwd_ms": round(bwd_ms, 4),
                "status": "OK",
            }
            if tr_fwd_ms > 0 and tr_bwd_ms > 0:
                tr_step_ms = 2.0 * tr_fwd_ms + tr_bwd_ms
                row_step["triton_steady_ms"] = round(tr_step_ms, 4)
                row_step["speedup_vs_triton"] = round(tr_step_ms / step_ms, 3)
            rows.append(row_step)

        torch_mod.cuda.empty_cache()
    return rows


def bench_autograd_suite_torch(
    torch_mod: Any,
    hcu_la: Any,
    roofline: dict[str, Any],
    *,
    cases: list[dict[str, Any]],
    hq: int,
    hv: int,
    mode: str,
    warmup: int,
    iters: int,
    flusher: L2Flusher | None,
) -> list[dict[str, Any]]:
    """Benchmark real PyTorch autograd `hcu_linear_attn.chunk_gated_delta_rule` FWD+BWD + activation VRAM."""
    rows: list[dict[str, Any]] = []
    scale = 1.0 / math.sqrt(128.0)

    for case in cases:
        cid = case["id"]
        cu_list = [int(x) for x in case["cu_seqlens"]]
        T = cu_list[-1]
        N = len(cu_list) - 1

        torch_mod.manual_seed(1218)
        cu_i64 = torch_mod.tensor(cu_list, dtype=torch_mod.int64, device="cuda")
        q_base = torch_mod.randn((1, T, hq, 128), dtype=torch_mod.bfloat16, device="cuda") * 0.1
        k_base = torch_mod.randn((1, T, hq, 128), dtype=torch_mod.bfloat16, device="cuda") * 0.1
        v_base = torch_mod.randn((1, T, hv, 128), dtype=torch_mod.bfloat16, device="cuda") * 0.2
        g_base = (
            -torch_mod.linspace(0.02, 1.5, hv, device="cuda")
            * torch_mod.nn.functional.softplus(torch_mod.randn((1, T, hv), dtype=torch_mod.float32, device="cuda") - 2.5)
        ).contiguous()
        b_base = torch_mod.sigmoid(torch_mod.randn((1, T, hv), dtype=torch_mod.float32, device="cuda")).contiguous()
        dout = (torch_mod.randn((1, T, hv, 128), dtype=torch_mod.bfloat16, device="cuda") * 0.25).contiguous()

        q = q_base.detach().clone().requires_grad_(True)
        k = k_base.detach().clone().requires_grad_(True)
        v = v_base.detach().clone().requires_grad_(True)
        g = g_base.detach().clone().requires_grad_(True)
        beta = b_base.detach().clone().requires_grad_(True)

        def _call_autograd() -> Any:
            y, _ = hcu_la.chunk_gated_delta_rule(
                q, k, v, g=g, beta=beta, scale=scale, initial_state=None,
                output_final_state=False, cu_seqlens=cu_i64, host_cu_seqlens=cu_list,
                use_qk_l2norm_in_kernel=False, auto_cp=True,
            )
            return torch_mod.autograd.grad(y, (q, k, v, g, beta), dout)

        try:
            # Verify saved activation memory delta (catches accidental 1.90 GB/layer save_h=True regression)
            torch_mod.cuda.synchronize()
            mem_before = int(torch_mod.cuda.memory_allocated())
            y_chk, _ = hcu_la.chunk_gated_delta_rule(
                q, k, v, g=g, beta=beta, scale=scale, initial_state=None,
                output_final_state=False, cu_seqlens=cu_i64, host_cu_seqlens=cu_list,
                use_qk_l2norm_in_kernel=False, auto_cp=True,
            )
            torch_mod.cuda.synchronize()
            saved_mib = (int(torch_mod.cuda.memory_allocated()) - mem_before) / (1024.0 * 1024.0)
            grads = torch_mod.autograd.grad(y_chk, (q, k, v, g, beta), dout)
            all_finite = bool(torch_mod.isfinite(y_chk).all().item()) and all(
                bool(torch_mod.isfinite(gr).all().item()) for gr in grads
            )
            del y_chk, grads
            if not all_finite:
                raise RuntimeError("Non-finite output or gradient in chunk_gated_delta_rule autograd")

            timings = _measure_gpu_ms(
                torch_mod, _call_autograd, mode=mode, warmup=warmup, iters=iters, flusher=flusher
            )
            rows.append({
                "suite": "autograd_gdn",
                "case_id": cid,
                "docs": N,
                "seq_len": T,
                "hq": hq,
                "hv": hv,
                "saved_act_mib": round(saved_mib, 2),
                **timings,
                "status": "OK",
            })
        except Exception as exc:
            rows.append({"suite": "autograd_gdn", "case_id": cid, "shape": f"{cid} T={T} N={N}", "status": f"ERROR: {exc}"})
        torch_mod.cuda.empty_cache()
    return rows


# ============================================================================
# Pure-HIP ctypes Backend (Zero PyTorch Dependency)
# ============================================================================
class HipCtypesRuntime:
    """Minimal ABI-stable ctypes wrapper over the HIP runtime for PyTorch-free silicon benchmarks."""

    HIP_MEMCPY_H2D = 1
    HIP_MEMCPY_D2H = 2
    HIP_MEMCPY_D2D = 3
    _HIP_RUNTIME_CANDIDATES = ("libamdhip64.so.7", "libamdhip64.so", "libamdhip64.so.6")

    @staticmethod
    def _load_cdll_checked(path: str) -> ctypes.CDLL:
        try:
            return ctypes.CDLL(path)
        except OSError as exc:
            raise RuntimeError(
                f"HIP runtime library is unavailable or unreadable ({type(exc).__name__})"
            ) from None

    @staticmethod
    def _bind_hip_symbols(hip_lib: ctypes.CDLL) -> None:
        bindings = (
            ("hipMalloc", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t], ctypes.c_int),
            ("hipFree", [ctypes.c_void_p], ctypes.c_int),
            ("hipMemsetAsync", [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p], ctypes.c_int),
            (
                "hipMemcpyAsync",
                [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p],
                ctypes.c_int,
            ),
            ("hipDeviceSynchronize", [], ctypes.c_int),
            ("hipEventCreate", [ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int),
            ("hipEventDestroy", [ctypes.c_void_p], ctypes.c_int),
            ("hipEventRecord", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int),
            ("hipEventSynchronize", [ctypes.c_void_p], ctypes.c_int),
            ("hipEventElapsedTime", [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int),
            ("hipMemGetInfo", [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int),
        )
        for sym_name, argtypes, restype in bindings:
            try:
                fn = getattr(hip_lib, sym_name)
            except AttributeError:
                raise RuntimeError(
                    f"HIP runtime library is incompatible: missing required symbol '{sym_name}'"
                ) from None
            fn.argtypes = argtypes
            fn.restype = restype

    def __init__(self) -> None:
        roots: list[Path] = []
        for env_k in ("DTK_ROOT", "ROCM_PATH", "HIP_PATH"):
            v = os.environ.get(env_k, "").strip()
            if v:
                roots.append(Path(v))
        roots.extend([
            Path("/opt/dtk"),
            Path("/opt/rocm"),
            Path("/opt/rocm-7.0.0"),
            Path("/opt/rocm-6.3.3"),
        ])
        cands: list[Path] = []
        for root in roots:
            for lib_name in self._HIP_RUNTIME_CANDIDATES:
                cands.append(root / "lib" / lib_name)
                cands.append(root / "hip" / "lib" / lib_name)
        hip_path = next((str(p) for p in cands if p.is_file()), None)
        hip_lib = None
        if hip_path is not None:
            hip_lib = self._load_cdll_checked(hip_path)
        else:
            for fallback in self._HIP_RUNTIME_CANDIDATES:
                try:
                    hip_lib = ctypes.CDLL(fallback)
                    break
                except OSError:
                    continue
        if hip_lib is None:
            raise RuntimeError(
                "Could not locate HIP runtime library; check ROCM_PATH and library search path"
            )
        self._bind_hip_symbols(hip_lib)
        self.hip = hip_lib

    def _chk(self, st: int, op: str) -> None:
        if st != 0:
            raise RuntimeError(f"{op} failed with hipError={st}")

    def malloc(self, nbytes: int, zero: bool = True) -> int:
        ptr = ctypes.c_void_p(0)
        self._chk(self.hip.hipMalloc(ctypes.byref(ptr), max(256, nbytes)), "hipMalloc")
        if zero:
            self._chk(self.hip.hipMemsetAsync(ptr, 0, max(256, nbytes), None), "hipMemsetAsync")
        return int(ptr.value or 0)

    def free(self, ptr: int) -> None:
        if ptr:
            self._chk(self.hip.hipFree(ctypes.c_void_p(ptr)), "hipFree")

    def memcpy_h2d(self, dst_dev: int, host_buf: Any, nbytes: int) -> None:
        self._chk(
            self.hip.hipMemcpyAsync(ctypes.c_void_p(dst_dev), ctypes.byref(host_buf), nbytes, self.HIP_MEMCPY_H2D, None),
            "hipMemcpyAsync(H2D)",
        )

    def memcpy_d2d(self, dst_dev: int, src_dev: int, nbytes: int) -> None:
        self._chk(
            self.hip.hipMemcpyAsync(ctypes.c_void_p(dst_dev), ctypes.c_void_p(src_dev), nbytes, self.HIP_MEMCPY_D2D, None),
            "hipMemcpyAsync(D2D)",
        )

    def check_bf16_output(self, ptr: int, elements: int) -> None:
        words = (ctypes.c_uint16 * elements)()
        self._chk(
            self.hip.hipMemcpyAsync(ctypes.byref(words), ctypes.c_void_p(ptr),
                                    ctypes.sizeof(words), self.HIP_MEMCPY_D2H, None),
            "hipMemcpyAsync(D2H)",
        )
        self.sync()
        if any(w & 0x7F80 == 0x7F80 for w in words) or not any(w & 0x7FFF for w in words):
            raise RuntimeError("Decode returned non-finite or all-zero output")

    def memset(self, dst_dev: int, val: int, nbytes: int) -> None:
        self._chk(self.hip.hipMemsetAsync(ctypes.c_void_p(dst_dev), val, nbytes, None), "hipMemsetAsync")

    def fill_f32(self, dst_dev: int, count: int, value: float) -> None:
        buf = (ctypes.c_float * min(count, 65536))(*([value] * min(count, 65536)))
        done = 0
        while done < count:
            chunk = min(count - done, 65536)
            self.memcpy_h2d(dst_dev + done * 4, buf, chunk * 4)
            done += chunk

    def sync(self) -> None:
        self._chk(self.hip.hipDeviceSynchronize(), "hipDeviceSynchronize")

    def mem_info_mib(self) -> tuple[int, int]:
        free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
        self._chk(self.hip.hipMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b)), "hipMemGetInfo")
        return int(free_b.value // (1024 * 1024)), int(total_b.value // (1024 * 1024))

    def measure_ms(
        self,
        fn: Callable[[], int],
        *,
        mode: str,
        warmup: int,
        iters: int,
        l2_buf: int,
        l2_bytes: int,
    ) -> dict[str, Any]:
        ev0, ev1 = ctypes.c_void_p(0), ctypes.c_void_p(0)
        self._chk(self.hip.hipEventCreate(ctypes.byref(ev0)), "hipEventCreate")
        self._chk(self.hip.hipEventCreate(ctypes.byref(ev1)), "hipEventCreate")
        res: dict[str, Any] = {}
        try:
            if mode in ("cold", "both"):
                if l2_buf:
                    self.memset(l2_buf, 0, l2_bytes)
                self.sync()
                self._chk(self.hip.hipEventRecord(ev0, None), "hipEventRecord")
                st = fn()
                if st != 0:
                    raise RuntimeError(f"HCU Linear Attention C11 API status={st}")
                self._chk(self.hip.hipEventRecord(ev1, None), "hipEventRecord")
                self._chk(self.hip.hipEventSynchronize(ev1), "hipEventSynchronize")
                ms = ctypes.c_float(0.0)
                self._chk(self.hip.hipEventElapsedTime(ctypes.byref(ms), ev0, ev1), "hipEventElapsedTime")
                res["cold_ms"] = float(ms.value)

            if mode in ("steady", "both"):
                for _ in range(warmup):
                    st = fn()
                    if st != 0:
                        raise RuntimeError(f"HCU Linear Attention C11 API status={st}")
                self.sync()
                samples: list[float] = []
                for _ in range(iters):
                    if l2_buf:
                        self.memset(l2_buf, 0, l2_bytes)
                    self._chk(self.hip.hipEventRecord(ev0, None), "hipEventRecord")
                    st = fn()
                    if st != 0:
                        raise RuntimeError(f"HCU Linear Attention C11 API status={st}")
                    self._chk(self.hip.hipEventRecord(ev1, None), "hipEventRecord")
                    self._chk(self.hip.hipEventSynchronize(ev1), "hipEventSynchronize")
                    ms = ctypes.c_float(0.0)
                    self._chk(self.hip.hipEventElapsedTime(ctypes.byref(ms), ev0, ev1), "hipEventElapsedTime")
                    samples.append(float(ms.value))
                samples.sort()
                res["steady_median_ms"] = float(statistics.median(samples))
                res["steady_min_ms"] = float(samples[0])
                res["steady_p90_ms"] = float(samples[min(len(samples) - 1, int(0.9 * len(samples)))])
                res["steady_iters"] = iters
        finally:
            self.hip.hipEventDestroy(ev0)
            self.hip.hipEventDestroy(ev1)
        return res


def run_hip_ctypes_benchmarks(
    args: argparse.Namespace,
    requested: set[str],
    state_dtypes: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], Path | None, str]:
    from hcu_linear_attn._c_api import (  # noqa: E402
        HcuLaCkptMode,
        HcuLaFlags,
        HcuLaSuperDecodeFlags,
        HcuLaVariant,
        get_library_path,
        load_library,
    )

    rt = HipCtypesRuntime()
    kfd = _read_kfd_gpu_info()
    _, total_vram_mib = rt.mem_info_mib()

    # Empirical 256 MiB D2D HBM BW calibration
    stream_bytes = 256 * 1024 * 1024
    s_src = rt.malloc(stream_bytes, zero=True)
    s_dst = rt.malloc(stream_bytes, zero=True)
    rt.sync()
    t_copy = rt.measure_ms(
        lambda: (rt.memcpy_d2d(s_dst, s_src, stream_bytes) or 0),
        mode="steady", warmup=5, iters=15, l2_buf=0, l2_bytes=0,
    )
    rt.free(s_src)
    rt.free(s_dst)
    measured_bw_gbs = (2.0 * float(stream_bytes)) / (t_copy["steady_median_ms"] * 1e-3) / 1e9

    # Theoretical BF16 peak (4096 FLOP/CU/cycle = 4 SIMD * 1024 BF16 FMA/cycle)
    cu = int(kfd["cu_count"]) or 64
    clk_ghz = (float(kfd["max_clk_mhz"]) / 1000.0) if kfd["max_clk_mhz"] > 0 else 1.35
    theo_tflops = cu * clk_ghz * 4.096
    eff_bw = args.peak_bw_gbs if args.peak_bw_gbs > 0.0 else measured_bw_gbs
    eff_tflops = args.peak_tflops if args.peak_tflops > 0.0 else theo_tflops

    roofline = {
        "backend": "hip_ctypes",
        "device_name": kfd["device_name"],
        "gcn_arch": kfd["gcn_arch"],
        "cu_count": cu,
        "total_vram_mib": total_vram_mib,
        "stream_copy_mb": 256,
        "measured_hbm_bw_gbs": round(measured_bw_gbs, 2),
        "theoretical_bf16_tflops": round(theo_tflops, 2),
        "roofline_bw_gbs": round(eff_bw, 2),
        "roofline_tflops": round(eff_tflops, 2),
        "roofline_ridge_flop_per_byte": round((eff_tflops * 1e3) / eff_bw if eff_bw > 0 else 0.0, 2),
        "bw_source": "override" if args.peak_bw_gbs > 0.0 else "empirical_hipMemcpyD2D",
        "tflops_source": "override" if args.peak_tflops > 0.0 else "theoretical_kfd_4096fpc",
    }

    rows: list[dict[str, Any]] = []
    need_lib = bool(requested - {"calibrate"})
    if not need_lib:
        return roofline, rows, None, "none"

    lib_path = get_library_path().resolve()
    bin_sha = _file_sha256(lib_path) if lib_path.is_file() else "none"
    lib = load_library(lib_path)

    l2_bytes = 64 * 1024 * 1024
    l2_buf = 0 if args.no_flush_l2 else rt.malloc(l2_bytes, zero=True)
    scale = 1.0 / math.sqrt(128.0)
    hq, hv = args.hq, args.hv

    try:
        # 1. Decode Paged (BF16 / FP32) via unified hcu_la_recurrent_run
        if "decode" in requested:
            for sd_name in state_dtypes:
                sd_bytes = 2 if sd_name == "bf16" else 4
                for B in _parse_int_list(args.decode_batches):
                    num_slots = max(B + 4, 64)
                    d_q = rt.malloc(B * hq * 128 * 2)
                    d_k = rt.malloc(B * hq * 128 * 2)
                    d_v = rt.malloc(B * hv * 128 * 2)
                    d_o = rt.malloc(B * hv * 128 * 2)
                    # Repeated byte 0x3d gives a small, nonzero finite BF16 input.
                    for ptr, heads in ((d_q, hq), (d_k, hq), (d_v, hv)):
                        rt.memset(ptr, 0x3D, B * heads * 128 * 2)
                    d_g = rt.malloc(B * hv * 4, zero=False)
                    d_b = rt.malloc(B * hv * 4, zero=False)
                    rt.fill_f32(d_g, B * hv, -0.05)
                    rt.fill_f32(d_b, B * hv, 0.5)
                    d_s = rt.malloc(num_slots * hv * 128 * 128 * sd_bytes)
                    d_idx = rt.malloc(B * 4, zero=False)
                    host_idx = (ctypes.c_int32 * B)(*range(B))
                    rt.memcpy_h2d(d_idx, host_idx, B * 4)
                    rt.sync()

                    p = lib.recurrent_params_init()
                    p.variant = int(HcuLaVariant.GDN)
                    dec_flags = int(
                        HcuLaFlags.STATE_V_FIRST
                        | HcuLaFlags.USE_QK_L2NORM
                        | HcuLaFlags.PAGED_INIT_STATE
                        | HcuLaFlags.PAGED_FINAL_STATE
                    )
                    if sd_name == "bf16":
                        dec_flags |= int(HcuLaFlags.INIT_STATE_BF16 | HcuLaFlags.FINAL_STATE_BF16)
                    p.flags = dec_flags
                    p.batch_size = B
                    p.query_tokens_per_seq = 1
                    p.num_query_heads = hq
                    p.num_value_heads = hv
                    p.commit_final_to_pool = 1
                    p.num_state_slots = num_slots
                    p.fusion.scale = scale
                    p.fusion.l2norm_eps = 1e-6
                    p.d_cache_indices = d_idx
                    p.q_ptr = d_q
                    p.k_ptr = d_k
                    p.v_ptr = d_v
                    p.decay_g_ptr = d_g
                    p.beta_ptr = d_b
                    p.state_in_ptr = d_s
                    p.state_out_ptr = d_s
                    p.o_ptr = d_o

                    try:
                        timings = rt.measure_ms(
                            lambda: int(lib.recurrent_run(p, 0)),
                            mode=args.mode, warmup=args.warmup, iters=args.iters, l2_buf=l2_buf, l2_bytes=l2_bytes,
                        )
                        rt.check_bf16_output(d_o, B * hv * 128)
                        min_bytes = (
                            2 * B * hv * 128 * 128 * sd_bytes
                            + 2 * B * hq * 128 * 2
                            + 2 * B * hv * 128 * 2
                            + 2 * B * hv * 4
                        )
                        primary_ms = timings.get("steady_median_ms", timings.get("cold_ms", 0.0))
                        cold_ms = timings.get("cold_ms", 0.0)
                        steady_bw = (min_bytes / (primary_ms * 1e-3) / 1e9) if primary_ms > 0 else 0.0
                        cold_bw = (min_bytes / (cold_ms * 1e-3) / 1e9) if cold_ms > 0 else 0.0
                        rows.append({
                            "suite": "decode_paged", "batch": B, "hq": hq, "hv": hv, "state_dtype": sd_name,
                            "min_hbm_bytes": min_bytes, **timings,
                            "steady_bw_gbs": round(steady_bw, 2), "cold_bw_gbs": round(cold_bw, 2),
                            "pct_hbm_roofline": round((100.0 * steady_bw / eff_bw) if eff_bw > 0 else 0.0, 2),
                            "status": "OK",
                        })
                    except Exception as exc:
                        rows.append({"suite": "decode_paged", "shape": f"B={B},Hq={hq},Hv={hv},{sd_name}", "status": f"ERROR: {exc}"})
                    finally:
                        for ptr in (d_q, d_k, d_v, d_o, d_g, d_b, d_s, d_idx):
                            rt.free(ptr)

        # 2. 4-in-1 Super Decode (BF16 V-first) via unified hcu_la_super_decode_run
        if "super_decode" in requested:
            conv_dim = 2 * hq * 128 + hv * 128
            conv_w = 4
            qkvzba_dim = 2 * hq * 128 + 2 * hv * 128 + 2 * hv
            for B in _parse_int_list(args.decode_batches):
                num_slots = max(B + 4, 64)
                d_qkvzba = rt.malloc(B * qkvzba_dim * 2)
                d_alog = rt.malloc(hv * 4)
                d_dt = rt.malloc(hv * 2)
                d_cs = rt.malloc(num_slots * conv_dim * (conv_w - 1) * 2)
                d_cw = rt.malloc(conv_dim * conv_w * 2)
                d_cb = rt.malloc(conv_dim * 2)
                d_ssm = rt.malloc(num_slots * hv * 128 * 128 * 2)
                d_nw = rt.malloc(128 * 2)
                d_out = rt.malloc(B * hv * 128 * 2)
                d_idx = rt.malloc(B * 4, zero=False)
                host_idx = (ctypes.c_int32 * B)(*range(B))
                rt.memcpy_h2d(d_idx, host_idx, B * 4)
                rt.sync()

                q_dim = hq * 128
                v_dim = hv * 128
                sp = lib.super_decode_params_init()
                sp.variant = int(HcuLaVariant.GDN)
                sp.q_ptr = d_qkvzba
                sp.k_ptr = d_qkvzba + q_dim * 2
                sp.v_ptr = d_qkvzba + 2 * q_dim * 2
                sp.z_ptr = d_qkvzba + (2 * q_dim + v_dim) * 2
                sp.b_ptr = d_qkvzba + (2 * q_dim + 2 * v_dim) * 2
                sp.a_ptr = d_qkvzba + (2 * q_dim + 2 * v_dim + hv) * 2
                sp.a_log_ptr = d_alog
                sp.dt_bias_ptr = d_dt
                sp.conv_state_ptr = d_cs
                sp.conv_weight_ptr = d_cw
                sp.conv_bias_ptr = d_cb
                sp.ssm_state_ptr = d_ssm
                sp.norm_weight_ptr = d_nw
                sp.cache_indices_ptr = d_idx
                sp.out_ptr = d_out
                sp.q_row_stride_elems = qkvzba_dim
                sp.k_row_stride_elems = qkvzba_dim
                sp.v_row_stride_elems = qkvzba_dim
                sp.z_row_stride_elems = qkvzba_dim
                sp.a_row_stride_elems = qkvzba_dim
                sp.b_row_stride_elems = qkvzba_dim
                sp.out_row_stride_elems = v_dim
                sp.conv_state_slot_stride_elems = conv_dim * (conv_w - 1)
                sp.conv_state_dim_stride_elems = conv_w - 1
                sp.conv_state_tok_stride_elems = 1
                sp.conv_w_dim_stride_elems = conv_w
                sp.conv_w_tok_stride_elems = 1
                sp.ssm_slot_stride_elems = hv * 128 * 128
                sp.batch_size = B
                sp.num_query_heads = hq
                sp.num_value_heads = hv
                sp.num_state_slots = num_slots
                sp.conv_width = conv_w
                sp.flags = int(
                    HcuLaSuperDecodeFlags.CONV_SILU
                    | HcuLaSuperDecodeFlags.USE_QK_L2NORM
                    | HcuLaSuperDecodeFlags.NORM_BEFORE_GATE
                    | HcuLaSuperDecodeFlags.SSM_IS_BF16
                    | HcuLaSuperDecodeFlags.NORM_W_SHARED
                    | HcuLaSuperDecodeFlags.IDX_IS_I32
                )
                sp.scale = scale
                sp.l2norm_eps = 1e-6
                sp.rms_eps = 1e-6

                try:
                    timings = rt.measure_ms(
                        lambda: int(lib.super_decode_run(sp, 0)),
                        mode=args.mode, warmup=args.warmup, iters=args.iters, l2_buf=l2_buf, l2_bytes=l2_bytes,
                    )
                    min_bytes = (
                        2 * B * hv * 128 * 128 * 2
                        + 2 * B * conv_dim * (conv_w - 1) * 2
                        + B * qkvzba_dim * 2
                        + B * hv * 128 * 2
                        + conv_dim * (conv_w + 1) * 2
                    )
                    primary_ms = timings.get("steady_median_ms", timings.get("cold_ms", 0.0))
                    cold_ms = timings.get("cold_ms", 0.0)
                    steady_bw = (min_bytes / (primary_ms * 1e-3) / 1e9) if primary_ms > 0 else 0.0
                    cold_bw = (min_bytes / (cold_ms * 1e-3) / 1e9) if cold_ms > 0 else 0.0
                    rows.append({
                        "suite": "super_decode", "batch": B, "hq": hq, "hv": hv, "state_dtype": "bf16",
                        "min_hbm_bytes": min_bytes, **timings,
                        "steady_bw_gbs": round(steady_bw, 2), "cold_bw_gbs": round(cold_bw, 2),
                        "pct_hbm_roofline": round((100.0 * steady_bw / eff_bw) if eff_bw > 0 else 0.0, 2),
                        "status": "OK",
                    })
                except Exception as exc:
                    rows.append({"suite": "super_decode", "shape": f"B={B},Hq={hq},Hv={hv},bf16", "status": f"ERROR: {exc}"})
                finally:
                    for ptr in (d_qkvzba, d_alog, d_dt, d_cs, d_cw, d_cb, d_ssm, d_nw, d_out, d_idx):
                        rt.free(ptr)

        # 3. RMSNormGated BF16 via unified hcu_la_rmsnorm_gated_bf16
        if "rmsnorm" in requested:
            for M in (1, 16, 64, 4096):
                d_x = rt.malloc(M * hv * 128 * 2)
                d_z = rt.malloc(M * hv * 128 * 2)
                d_w = rt.malloc(128 * 2)
                d_y = rt.malloc(M * hv * 128 * 2)
                rt.sync()
                try:
                    timings = rt.measure_ms(
                        lambda: int(
                            lib.rmsnorm_gated_bf16(
                                d_x, d_z, d_w, d_y, M, hv, 128, 0, 1, 1, 1e-6,
                                hv * 128, hv * 128, hv * 128, 0,
                            )
                        ),
                        mode=args.mode, warmup=args.warmup, iters=args.iters, l2_buf=l2_buf, l2_bytes=l2_bytes,
                    )
                    min_bytes = 3 * M * hv * 128 * 2
                    primary_ms = timings.get("steady_median_ms", timings.get("cold_ms", 0.0))
                    steady_bw = (min_bytes / (primary_ms * 1e-3) / 1e9) if primary_ms > 0 else 0.0
                    rows.append({
                        "suite": "rmsnorm_gated", "rows": M, "hv": hv, "min_hbm_bytes": min_bytes, **timings,
                        "steady_bw_gbs": round(steady_bw, 2),
                        "pct_hbm_roofline": round((100.0 * steady_bw / eff_bw) if eff_bw > 0 else 0.0, 2),
                        "status": "OK",
                    })
                except Exception as exc:
                    rows.append({"suite": "rmsnorm_gated", "shape": f"M={M},Hv={hv}", "status": f"ERROR: {exc}"})
                finally:
                    for ptr in (d_x, d_z, d_w, d_y):
                        rt.free(ptr)

        # 4. Prefill via unified hcu_la_fwd_run
        if "prefill" in requested:
            prefill_shapes = (
                _parse_shape_specs(args.prefill_shapes, hq, hv)
                if args.prefill_shapes
                else (PROD_PREFILL_SHAPES if args.prod_matrix else [(1, t, hq, hv) for t in _parse_int_list(args.prefill_lens)])
            )
            for sd_name in state_dtypes:
                sd_bytes = 2 if sd_name == "bf16" else 4
                state_flags = int(HcuLaFlags.INIT_STATE_BF16 | HcuLaFlags.FINAL_STATE_BF16) if sd_name == "bf16" else 0
                for B, T, s_hq, s_hv in prefill_shapes:
                    nc_tot = B * ((T + 31) // 32)
                    d_q = rt.malloc(B * T * s_hq * 128 * 2)
                    d_k = rt.malloc(B * T * s_hq * 128 * 2)
                    d_v = rt.malloc(B * T * s_hv * 128 * 2)
                    d_o = rt.malloc(B * T * s_hv * 128 * 2)
                    d_g = rt.malloc(B * T * s_hv * 4, zero=False)
                    d_b = rt.malloc(B * T * s_hv * 4, zero=False)
                    rt.fill_f32(d_g, B * T * s_hv, -0.05)
                    rt.fill_f32(d_b, B * T * s_hv, 0.5)
                    d_h0 = rt.malloc(B * s_hv * 128 * 128 * sd_bytes)
                    d_ht = rt.malloc(B * s_hv * 128 * 128 * sd_bytes)

                    fp = lib.fwd_params_init()
                    fp.variant = int(HcuLaVariant.GDN)
                    fp.ckpt_mode = int(HcuLaCkptMode.NONE_RECOMPUTE)
                    fp.flags = int(HcuLaFlags.STATE_V_FIRST | HcuLaFlags.USE_QK_L2NORM | HcuLaFlags.AUTO_CP) | state_flags
                    fp.topo.batch_size = B
                    fp.topo.num_tokens = B * T
                    fp.topo.num_sequences = B
                    fp.topo.total_chunks = nc_tot
                    fp.topo.num_query_heads = s_hq
                    fp.topo.num_value_heads = s_hv
                    fp.topo.execution_cu_limit = cu
                    fp.fusion.scale = scale
                    fp.fusion.l2norm_eps = 1e-6
                    fp.q_ptr = d_q; fp.k_ptr = d_k; fp.v_ptr = d_v
                    fp.decay_g_ptr = d_g; fp.beta_ptr = d_b
                    fp.initial_state_ptr = d_h0; fp.final_state_ptr = d_ht; fp.o_ptr = d_o
                    ws_f = lib.fwd_workspace_bytes(fp)
                    d_ws_f = rt.malloc(ws_f) if ws_f > 0 else 0
                    lib.check_status(lib.fwd_bind_workspace(fp, d_ws_f, ws_f), "fwd_bind_workspace")
                    rt.sync()
                    try:
                        timings = rt.measure_ms(
                            lambda: int(lib.fwd_run(fp, 0)),
                            mode=args.mode, warmup=args.warmup, iters=args.iters, l2_buf=l2_buf, l2_bytes=l2_bytes,
                        )
                        ledger = fwd_useful_ledger.raw_full5_ledger([T] * B, s_hq, s_hv)
                        useful_flops = float(ledger["canonical_useful_flops"])
                        min_bytes = (
                            2 * B * T * s_hq * 128 * 2
                            + 2 * B * T * s_hv * 128 * 2
                            + 2 * B * T * s_hv * 4
                            + 2 * B * s_hv * 128 * 128 * sd_bytes
                        )
                        primary_ms = timings.get("steady_median_ms", timings.get("cold_ms", 0.0))
                        cold_ms = timings.get("cold_ms", 0.0)
                        steady_tflops = (useful_flops / (primary_ms * 1e-3) / 1e12) if primary_ms > 0 else 0.0
                        cold_tflops = (useful_flops / (cold_ms * 1e-3) / 1e12) if cold_ms > 0 else 0.0
                        steady_bw = (min_bytes / (primary_ms * 1e-3) / 1e9) if primary_ms > 0 else 0.0
                        rows.append({
                            "suite": "prefill", "batch": B, "seq_len": T, "hq": s_hq, "hv": s_hv, "state_dtype": sd_name,
                            "canonical_useful_flops": int(useful_flops), "min_hbm_bytes": min_bytes,
                            "arith_intensity": round(useful_flops / float(min_bytes), 2), **timings,
                            "steady_tflops": round(steady_tflops, 2), "cold_tflops": round(cold_tflops, 2),
                            "pct_mfu": round((100.0 * steady_tflops / eff_tflops) if eff_tflops > 0 else 0.0, 2),
                            "steady_bw_gbs": round(steady_bw, 2),
                            "pct_hbm_roofline": round((100.0 * steady_bw / eff_bw) if eff_bw > 0 else 0.0, 2),
                            "status": "OK",
                        })
                    except Exception as exc:
                        rows.append({"suite": "prefill", "shape": f"{B}x{T} ({s_hq},{s_hv}) {sd_name}", "status": f"ERROR: {exc}"})
                    finally:
                        for ptr in (d_q, d_k, d_v, d_o, d_g, d_b, d_h0, d_ht, d_ws_f):
                            rt.free(ptr)

        # 5. BWD via unified hcu_la_bwd_run
        if "bwd" in requested:
            bwd_shapes = (
                _parse_shape_specs(args.bwd_shapes, hq, hv)
                if args.bwd_shapes
                else (PROD_BWD_SHAPES if args.prod_matrix else [(1, t, hq, hv) for t in _parse_int_list(args.bwd_lens)])
            )
            for B, T, s_hq, s_hv in bwd_shapes:
                nc_tot = B * ((T + 31) // 32)
                d_q = rt.malloc(B * T * s_hq * 128 * 2)
                d_k = rt.malloc(B * T * s_hq * 128 * 2)
                d_v = rt.malloc(B * T * s_hv * 128 * 2)
                d_do = rt.malloc(B * T * s_hv * 128 * 2)
                d_g = rt.malloc(B * T * s_hv * 4, zero=False)
                d_b = rt.malloc(B * T * s_hv * 4, zero=False)
                rt.fill_f32(d_g, B * T * s_hv, -0.05)
                rt.fill_f32(d_b, B * T * s_hv, 0.5)
                d_h0 = rt.malloc(B * s_hv * 128 * 128 * 4)
                d_dht = rt.malloc(B * s_hv * 128 * 128 * 4)
                d_dq = rt.malloc(B * T * s_hq * 128 * 2)
                d_dk = rt.malloc(B * T * s_hq * 128 * 2)
                d_dv = rt.malloc(B * T * s_hv * 128 * 2)
                d_dg = rt.malloc(B * T * s_hv * 4)
                d_db = rt.malloc(B * T * s_hv * 4)
                d_dh0 = rt.malloc(B * s_hv * 128 * 128 * 4)
                bp = lib.bwd_params_init()
                bp.variant = int(HcuLaVariant.GDN)
                bp.ckpt_mode = int(HcuLaCkptMode.NONE_RECOMPUTE)
                bp.flags = int(HcuLaFlags.STATE_V_FIRST | HcuLaFlags.AUTO_CP)
                bp.topo.batch_size = B; bp.topo.num_tokens = B * T; bp.topo.num_sequences = B
                bp.topo.num_query_heads = s_hq; bp.topo.num_value_heads = s_hv; bp.topo.total_chunks = nc_tot
                bp.topo.execution_cu_limit = cu
                bp.fusion.scale = scale
                bp.q_ptr = d_q; bp.k_ptr = d_k; bp.v_ptr = d_v; bp.dout_ptr = d_do
                bp.decay_g_ptr = d_g; bp.beta_ptr = d_b; bp.initial_state_ptr = d_h0; bp.dht_ptr = d_dht
                bp.dq_ptr = d_dq; bp.dk_ptr = d_dk; bp.dv_ptr = d_dv; bp.dg_ptr = d_dg; bp.dbeta_ptr = d_db; bp.dh0_ptr = d_dh0
                ws_b = lib.bwd_workspace_bytes(bp)
                d_ws = rt.malloc(ws_b) if ws_b > 0 else 0
                lib.check_status(lib.bwd_bind_workspace(bp, d_ws, ws_b), "bwd_bind_workspace")
                rt.sync()
                try:
                    timings = rt.measure_ms(
                        lambda: int(lib.bwd_run(bp, 0)),
                        mode=args.mode, warmup=args.warmup, iters=args.iters, l2_buf=l2_buf, l2_bytes=l2_bytes,
                    )
                    ledger = bwd_useful_ledger.raw_full6_ledger([T] * B, s_hq, s_hv)
                    useful_flops = float(ledger["canonical_useful_flops"])
                    min_bytes = (
                        4 * B * T * s_hq * 128 * 2
                        + 3 * B * T * s_hv * 128 * 2
                        + 4 * B * T * s_hv * 4
                        + 3 * B * s_hv * 128 * 128 * 4
                    )
                    primary_ms = timings.get("steady_median_ms", timings.get("cold_ms", 0.0))
                    cold_ms = timings.get("cold_ms", 0.0)
                    steady_tflops = (useful_flops / (primary_ms * 1e-3) / 1e12) if primary_ms > 0 else 0.0
                    cold_tflops = (useful_flops / (cold_ms * 1e-3) / 1e12) if cold_ms > 0 else 0.0
                    steady_bw = (min_bytes / (primary_ms * 1e-3) / 1e9) if primary_ms > 0 else 0.0
                    rows.append({
                        "suite": "bwd", "batch": B, "seq_len": T, "hq": s_hq, "hv": s_hv, "state_dtype": "fp32",
                        "canonical_useful_flops": int(useful_flops), "min_hbm_bytes": min_bytes,
                        "workspace_bytes": ws_b, **timings,
                        "steady_tflops": round(steady_tflops, 2), "cold_tflops": round(cold_tflops, 2),
                        "pct_mfu": round((100.0 * steady_tflops / eff_tflops) if eff_tflops > 0 else 0.0, 2),
                        "steady_bw_gbs": round(steady_bw, 2),
                        "pct_hbm_roofline": round((100.0 * steady_bw / eff_bw) if eff_bw > 0 else 0.0, 2),
                        "status": "OK",
                    })
                except Exception as exc:
                    rows.append({"suite": "bwd", "shape": f"{B}x{T} ({s_hq},{s_hv})", "status": f"ERROR: {exc}"})
                finally:
                    for ptr in (d_q, d_k, d_v, d_do, d_g, d_b, d_h0, d_dht, d_dq, d_dk, d_dv, d_dg, d_db, d_dh0, d_ws):
                        rt.free(ptr)

        # 6. PACKED_VARLEN Packed Varlen FWD + BWD + Training Step (2*FWD + BWD), H=HV=32 by default
        if "packed_varlen" in requested:
            bw_hq = args.packed_varlen_hq
            bw_hv = args.packed_varlen_hv
            bw_cases = _load_packed_varlen_cases(args.packed_varlen_cases_jsonl, args.packed_varlen_cases)
            for case in bw_cases:
                cid = case["id"]
                cu_list = [int(x) for x in case["cu_seqlens"]]
                lengths = [b - a for a, b in zip(cu_list, cu_list[1:])]
                T = cu_list[-1]
                N = len(lengths)
                co_list = [0]
                for ln in lengths:
                    co_list.append(co_list[-1] + (ln + 31) // 32)
                nt32 = co_list[-1]

                d_cu = rt.malloc((N + 1) * 8, zero=False)
                d_co = rt.malloc((N + 1) * 8, zero=False)
                rt.memcpy_h2d(d_cu, (ctypes.c_int64 * (N + 1))(*cu_list), (N + 1) * 8)
                rt.memcpy_h2d(d_co, (ctypes.c_int64 * (N + 1))(*co_list), (N + 1) * 8)

                d_q = rt.malloc(T * bw_hq * 128 * 2)
                d_k = rt.malloc(T * bw_hq * 128 * 2)
                d_v = rt.malloc(T * bw_hv * 128 * 2)
                d_o = rt.malloc(T * bw_hv * 128 * 2)
                d_do = rt.malloc(T * bw_hv * 128 * 2)
                d_g = rt.malloc(T * bw_hv * 4, zero=False)
                d_b = rt.malloc(T * bw_hv * 4, zero=False)
                rt.fill_f32(d_g, T * bw_hv, -0.05)
                rt.fill_f32(d_b, T * bw_hv, 0.5)
                d_dq = rt.malloc(T * bw_hq * 128 * 2)
                d_dk = rt.malloc(T * bw_hq * 128 * 2)
                d_dv = rt.malloc(T * bw_hv * 128 * 2)
                d_dg = rt.malloc(T * bw_hv * 4)
                d_db = rt.malloc(T * bw_hv * 4)

                fp = lib.fwd_params_init()
                fp.variant = int(HcuLaVariant.GDN)
                fp.ckpt_mode = int(HcuLaCkptMode.NONE_RECOMPUTE)
                fp.flags = int(HcuLaFlags.AUTO_CP)
                fp.topo.batch_size = 1; fp.topo.num_tokens = T; fp.topo.num_sequences = N
                fp.topo.num_query_heads = bw_hq; fp.topo.num_value_heads = bw_hv; fp.topo.total_chunks = nt32
                fp.topo.is_varlen = 1; fp.topo.execution_cu_limit = cu
                fp.topo.d_cu_seqlens = d_cu; fp.topo.d_chunk_offsets = d_co
                fp.fusion.scale = scale
                fp.q_ptr = d_q; fp.k_ptr = d_k; fp.v_ptr = d_v; fp.decay_g_ptr = d_g; fp.beta_ptr = d_b; fp.o_ptr = d_o
                ws_f = lib.fwd_workspace_bytes(fp)
                d_ws_f = rt.malloc(ws_f) if ws_f > 0 else 0
                lib.check_status(lib.fwd_bind_workspace(fp, d_ws_f, ws_f), "varlen_fwd_bind_workspace")

                bp = lib.bwd_params_init()
                bp.variant = int(HcuLaVariant.GDN)
                bp.ckpt_mode = int(HcuLaCkptMode.NONE_RECOMPUTE)
                bp.flags = int(HcuLaFlags.AUTO_CP)
                bp.topo = fp.topo
                bp.fusion.scale = scale
                bp.q_ptr = d_q; bp.k_ptr = d_k; bp.v_ptr = d_v; bp.dout_ptr = d_do
                bp.decay_g_ptr = d_g; bp.beta_ptr = d_b
                bp.dq_ptr = d_dq; bp.dk_ptr = d_dk; bp.dv_ptr = d_dv; bp.dg_ptr = d_dg; bp.dbeta_ptr = d_db
                ws_b = lib.bwd_workspace_bytes(bp)
                d_ws = rt.malloc(ws_b) if ws_b > 0 else 0
                lib.check_status(lib.bwd_bind_workspace(bp, d_ws, ws_b), "varlen_bwd_bind_workspace")
                rt.sync()

                fwd_ms = 0.0
                bwd_ms = 0.0
                try:
                    t_fwd = rt.measure_ms(
                        lambda: int(lib.fwd_run(fp, 0)),
                        mode=args.mode, warmup=args.warmup, iters=args.iters, l2_buf=l2_buf, l2_bytes=l2_bytes,
                    )
                    fwd_ledger = fwd_useful_ledger.raw_full5_ledger(lengths, bw_hq, bw_hv)
                    fwd_flops = float(fwd_ledger["canonical_useful_flops"])
                    fwd_bytes = 2 * T * bw_hq * 128 * 2 + 2 * T * bw_hv * 128 * 2 + 2 * T * bw_hv * 4
                    fwd_ms = t_fwd.get("steady_median_ms", t_fwd.get("cold_ms", 0.0))
                    fwd_tflops = (fwd_flops / (fwd_ms * 1e-3) / 1e12) if fwd_ms > 0 else 0.0
                    fwd_bw = (fwd_bytes / (fwd_ms * 1e-3) / 1e9) if fwd_ms > 0 else 0.0
                    rows.append({
                        "suite": "packed_varlen_fwd", "case_id": cid, "docs": N, "seq_len": T, "hq": bw_hq, "hv": bw_hv,
                        "canonical_useful_flops": int(fwd_flops), "min_hbm_bytes": fwd_bytes, **t_fwd,
                        "steady_tflops": round(fwd_tflops, 2),
                        "pct_mfu": round((100.0 * fwd_tflops / eff_tflops) if eff_tflops > 0 else 0.0, 2),
                        "steady_bw_gbs": round(fwd_bw, 2),
                        "pct_hbm_roofline": round((100.0 * fwd_bw / eff_bw) if eff_bw > 0 else 0.0, 2),
                        "status": "OK",
                    })
                except Exception as exc:
                    rows.append({"suite": "packed_varlen_fwd", "case_id": cid, "shape": f"{cid} T={T} N={N}", "status": f"ERROR: {exc}"})

                try:
                    t_bwd = rt.measure_ms(
                        lambda: int(lib.bwd_run(bp, 0)),
                        mode=args.mode, warmup=args.warmup, iters=args.iters, l2_buf=l2_buf, l2_bytes=l2_bytes,
                    )
                    bwd_ledger = bwd_useful_ledger.raw_full6_ledger(lengths, bw_hq, bw_hv)
                    bwd_flops = float(bwd_ledger["canonical_useful_flops"])
                    bwd_bytes = 4 * T * bw_hq * 128 * 2 + 3 * T * bw_hv * 128 * 2 + 4 * T * bw_hv * 4
                    bwd_ms = t_bwd.get("steady_median_ms", t_bwd.get("cold_ms", 0.0))
                    bwd_tflops = (bwd_flops / (bwd_ms * 1e-3) / 1e12) if bwd_ms > 0 else 0.0
                    bwd_bw = (bwd_bytes / (bwd_ms * 1e-3) / 1e9) if bwd_ms > 0 else 0.0
                    rows.append({
                        "suite": "packed_varlen_bwd", "case_id": cid, "docs": N, "seq_len": T, "hq": bw_hq, "hv": bw_hv,
                        "canonical_useful_flops": int(bwd_flops), "min_hbm_bytes": bwd_bytes, "workspace_bytes": ws_b,
                        **t_bwd, "steady_tflops": round(bwd_tflops, 2),
                        "pct_mfu": round((100.0 * bwd_tflops / eff_tflops) if eff_tflops > 0 else 0.0, 2),
                        "steady_bw_gbs": round(bwd_bw, 2),
                        "pct_hbm_roofline": round((100.0 * bwd_bw / eff_bw) if eff_bw > 0 else 0.0, 2),
                        "status": "OK",
                    })
                except Exception as exc:
                    rows.append({"suite": "packed_varlen_bwd", "case_id": cid, "shape": f"{cid} T={T} N={N}", "status": f"ERROR: {exc}"})

                if fwd_ms > 0 and bwd_ms > 0:
                    rows.append({
                        "suite": "packed_varlen_step", "case_id": cid, "docs": N, "seq_len": T, "hq": bw_hq, "hv": bw_hv,
                        "steady_median_ms": round(2.0 * fwd_ms + bwd_ms, 4),
                        "fwd_ms": round(fwd_ms, 4), "bwd_ms": round(bwd_ms, 4), "status": "OK",
                    })
                for ptr in (d_cu, d_co, d_q, d_k, d_v, d_o, d_do, d_g, d_b, d_dq, d_dk, d_dv, d_dg, d_db, d_ws_f, d_ws):
                    rt.free(ptr)
    finally:
        rt.free(l2_buf)

    return roofline, rows, lib_path, bin_sha


def _print_table(roofline: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    print(
        f"\n=== Silicon Roofline [{roofline.get('backend', 'torch')}]: "
        f"{roofline['device_name']} ({roofline['gcn_arch']}, {roofline['cu_count']} CUs, "
        f"{roofline['total_vram_mib']} MiB) ==="
    )
    print(
        f"  HBM Ceiling: {roofline['roofline_bw_gbs']:.2f} GB/s ({roofline['bw_source']}) | "
        f"BF16 Ceiling: {roofline['roofline_tflops']:.2f} TFLOPS ({roofline['tflops_source']}) | "
        f"Ridge: {roofline['roofline_ridge_flop_per_byte']:.1f} FLOP/B"
    )
    if not rows:
        return
    print(
        f"\n{'Suite':<14} {'Shape':<26} {'Cold(ms)':>9} {'Steady(ms)':>10} {'Triton(ms)':>10} "
        f"{'vsTriton':>8} {'GB/s':>8} {'%BW':>6} {'TFLOPS':>7} {'%MFU':>6} {'Status'}"
    )
    print("-" * 122)
    for r in rows:
        suite = str(r.get("suite", ""))
        if suite.startswith("packed_varlen_") or suite == "autograd_gdn":
            extra = f" {r['saved_act_mib']:.0f}MiB" if "saved_act_mib" in r else ""
            shape = f"{r.get('case_id','')} N={r.get('docs',0)} ({r.get('hq')},{r.get('hv')}){extra}"
        elif suite in ("prefill", "bwd"):
            b = r.get("batch", 1)
            shape = f"{b}x{r.get('seq_len')} ({r.get('hq')},{r.get('hv')}) {r.get('state_dtype','')}"
        elif suite == "rmsnorm_gated":
            shape = f"M={r.get('rows')} Hv={r.get('hv')}"
        elif "batch" in r:
            shape = f"B={r.get('batch')} ({r.get('hq')},{r.get('hv')}) {r.get('state_dtype','')}"
        else:
            shape = str(r.get("shape", ""))
        cold = f"{r['cold_ms']:.4f}" if "cold_ms" in r else "-"
        steady = f"{r['steady_median_ms']:.4f}" if "steady_median_ms" in r else "-"
        tr_ms = f"{r['triton_steady_ms']:.4f}" if "triton_steady_ms" in r else "-"
        bw = f"{r['steady_bw_gbs']:.1f}" if "steady_bw_gbs" in r else "-"
        bw_pct = f"{r['pct_hbm_roofline']:.1f}%" if "pct_hbm_roofline" in r else "-"
        tf = f"{r['steady_tflops']:.2f}" if "steady_tflops" in r else "-"
        mfu = f"{r['pct_mfu']:.1f}%" if "pct_mfu" in r else "-"
        tr = f"{r['speedup_vs_triton']:.2f}x" if "speedup_vs_triton" in r else "-"
        print(
            f"{suite:<14} {shape:<26} {cold:>9} {steady:>10} {tr_ms:>10} "
            f"{tr:>8} {bw:>8} {bw_pct:>6} {tf:>7} {mfu:>6} {r.get('status', '')}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib-path", type=Path, default=None, help="Path to libhcu_linear_attn.so")
    ap.add_argument(
        "--backend",
        choices=("auto", "torch", "hip_ctypes"),
        default="auto",
        help="Execution backend (auto falls back to hip_ctypes if torch import fails)",
    )
    ap.add_argument(
        "--suites",
        type=str,
        default="calibrate,decode,super_decode,prefill",
        help="Comma-separated suites: calibrate,decode,super_decode,rmsnorm,prefill,bwd,all",
    )
    ap.add_argument("--mode", choices=("cold", "steady", "both"), default="both")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--no-flush-l2", action="store_true", help="Disable 64 MiB L2 flush between iterations")
    ap.add_argument("--decode-batches", type=str, default="1,2,4,8,16,32,64")
    ap.add_argument("--prefill-lens", type=str, default="4096,8192,12288,16384")
    ap.add_argument("--prefill-shapes", type=str, default="", help="Override prefill shapes: e.g. '1x1024:16:32,4x4096:16:64'")
    ap.add_argument("--bwd-lens", type=str, default="1024,4096,8192,16384")
    ap.add_argument("--bwd-shapes", type=str, default="", help="Override bwd shapes: e.g. '1x4096:16:32,1x4096:16:64'")
    ap.add_argument("--prod-matrix", action="store_true", help="Use full Round 3 production shape matrix (35B+397B, Nreq=1..4)")
    ap.add_argument("--packed_varlen-suite", action="store_true", help="Run packed varlen FWD+BWD+Step suite")
    ap.add_argument("--packed_varlen-cases-jsonl", type=Path, default=None, help="Optional path to PACKED_VARLEN cases.jsonl")
    ap.add_argument("--packed_varlen-cases", type=str, default="", help="Comma-separated PACKED_VARLEN case IDs (default: 5 priority cases)")
    ap.add_argument("--packed_varlen-hq", type=int, default=32, help="Query heads for PACKED_VARLEN suite (default: 32, GQA=1)")
    ap.add_argument("--packed_varlen-hv", type=int, default=32, help="Value heads for PACKED_VARLEN suite (default: 32)")
    ap.add_argument("--hq", type=int, default=16)
    ap.add_argument("--hv", type=int, default=32)
    ap.add_argument("--state-dtype", choices=("bf16", "fp32", "both"), default="bf16")
    ap.add_argument("--compare-triton", action="store_true", help="Benchmark Triton reference alongside hcu-linear-attention")
    ap.add_argument("--verify-triton", action="store_true", help="Also verify Triton reference output matches hcu-linear-attention")
    ap.add_argument("--peak-bw-gbs", type=float, default=0.0, help="Override HBM peak GB/s")
    ap.add_argument("--peak-tflops", type=float, default=0.0, help="Override BF16 peak TFLOPS")
    ap.add_argument("--receipt-out", type=Path, default=None, help="Write JSON performance receipt")
    args = ap.parse_args()

    if args.lib_path is not None:
        os.environ["HCU_LA_LIB_PATH"] = str(args.lib_path.resolve())

    requested = {s.strip().lower() for s in args.suites.split(",") if s.strip()}
    if args.packed_varlen_suite:
        requested.add("packed_varlen")
    if "all" in requested:
        requested.discard("all")
        requested |= {"calibrate", "decode", "super_decode", "rmsnorm", "prefill", "bwd"}
    state_dtypes = ["bf16", "fp32"] if args.state_dtype == "both" else [args.state_dtype]

    use_hip_ctypes = args.backend == "hip_ctypes"
    torch_mod = None
    if not use_hip_ctypes:
        try:
            import torch as _torch  # noqa: E402

            if _torch.cuda.is_available():
                torch_mod = _torch
            elif args.backend == "auto":
                use_hip_ctypes = True
            else:
                print("FAIL: CUDA/HIP GPU device not available in torch.", file=sys.stderr)
                return 1
        except Exception as exc:
            if args.backend == "auto":
                print(f"[INFO] PyTorch unavailable ({exc}); switching to pure-HIP ctypes backend.", file=sys.stderr)
                use_hip_ctypes = True
            else:
                raise

    if use_hip_ctypes:
        roofline, rows, lib_resolved, binary_sha256 = run_hip_ctypes_benchmarks(args, requested, state_dtypes)
    else:
        assert torch_mod is not None
        roofline = calibrate_roofline_torch(
            torch_mod, peak_bw_override=args.peak_bw_gbs, peak_tflops_override=args.peak_tflops
        )
        flusher = None if args.no_flush_l2 else L2Flusher(torch_mod, size_mb=64)
        rows = []
        need_lib = bool(requested - {"calibrate"})
        lib_resolved = None
        binary_sha256 = "none"

        if need_lib:
            import hcu_linear_attn as hcu_la  # noqa: E402

            lib_resolved = hcu_la.get_library_path().resolve()
            if lib_resolved.is_file():
                binary_sha256 = _file_sha256(lib_resolved)
            hcu_la.load_library(lib_resolved)

            prefill_shapes = (
                _parse_shape_specs(args.prefill_shapes, args.hq, args.hv)
                if args.prefill_shapes
                else (PROD_PREFILL_SHAPES if args.prod_matrix else [(1, t, args.hq, args.hv) for t in _parse_int_list(args.prefill_lens)])
            )
            bwd_shapes = (
                _parse_shape_specs(args.bwd_shapes, args.hq, args.hv)
                if args.bwd_shapes
                else (PROD_BWD_SHAPES if args.prod_matrix else [(1, t, args.hq, args.hv) for t in _parse_int_list(args.bwd_lens)])
            )

            if "decode" in requested:
                rows.extend(
                    bench_decode_suite_torch(
                        torch_mod, hcu_la, roofline,
                        batches=_parse_int_list(args.decode_batches), hq=args.hq, hv=args.hv,
                        state_dtypes=state_dtypes, mode=args.mode, warmup=args.warmup,
                        iters=args.iters, flusher=flusher, compare_triton=args.compare_triton,
                    )
                )
            if "super_decode" in requested:
                rows.extend(
                    bench_super_decode_suite_torch(
                        torch_mod, hcu_la, roofline,
                        batches=_parse_int_list(args.decode_batches), hq=args.hq, hv=args.hv,
                        mode=args.mode, warmup=args.warmup, iters=args.iters, flusher=flusher,
                        compare_triton=args.compare_triton, verify_triton=args.verify_triton,
                    )
                )
            if "rmsnorm" in requested:
                rows.extend(
                    bench_rmsnorm_suite_torch(
                        torch_mod, hcu_la, roofline,
                        mode=args.mode, warmup=args.warmup, iters=args.iters, flusher=flusher,
                    )
                )
            if "prefill" in requested:
                rows.extend(
                    bench_prefill_suite_torch(
                        torch_mod, hcu_la, roofline,
                        shapes=prefill_shapes,
                        state_dtypes=state_dtypes, mode=args.mode, warmup=args.warmup,
                        iters=args.iters, flusher=flusher, compare_triton=args.compare_triton,
                        verify_triton=args.verify_triton,
                    )
                )
            if "bwd" in requested:
                rows.extend(
                    bench_bwd_suite_torch(
                        torch_mod, hcu_la, roofline,
                        shapes=bwd_shapes,
                        mode=args.mode, warmup=args.warmup, iters=args.iters, flusher=flusher,
                        compare_triton=args.compare_triton, verify_triton=args.verify_triton,
                    )
                )
            if "packed_varlen" in requested:
                bw_cases = _load_packed_varlen_cases(args.packed_varlen_cases_jsonl, args.packed_varlen_cases)
                rows.extend(
                    bench_packed_varlen_suite_torch(
                        torch_mod, hcu_la, roofline,
                        cases=bw_cases, hq=args.packed_varlen_hq, hv=args.packed_varlen_hv,
                        mode=args.mode, warmup=args.warmup, iters=args.iters, flusher=flusher,
                        compare_triton=args.compare_triton, verify_triton=args.verify_triton,
                    )
                )
            if "autograd" in requested:
                bw_cases = _load_packed_varlen_cases(args.packed_varlen_cases_jsonl, args.packed_varlen_cases)
                rows.extend(
                    bench_autograd_suite_torch(
                        torch_mod, hcu_la, roofline,
                        cases=bw_cases, hq=args.packed_varlen_hq, hv=args.packed_varlen_hv,
                        mode=args.mode, warmup=args.warmup, iters=args.iters, flusher=flusher,
                    )
                )

    _print_table(roofline, rows)

    receipt = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment_id": f"{socket.gethostname()}:{roofline['gcn_arch']}:{platform.machine()}",
        "git_sha": _git_sha(REPO_ROOT),
        "library_path": str(lib_resolved) if lib_resolved else None,
        "binary_sha256": binary_sha256,
        "metric_unit": "gpu_us",
        "mode": args.mode,
        "flush_l2": not args.no_flush_l2,
        "warmup": args.warmup,
        "iters": args.iters,
        "roofline": roofline,
        "results": rows,
    }
    if args.receipt_out is not None:
        args.receipt_out.parent.mkdir(parents=True, exist_ok=True)
        args.receipt_out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nWrote receipt: {args.receipt_out}")

    failed = [r for r in rows if r.get("status") != "OK"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
