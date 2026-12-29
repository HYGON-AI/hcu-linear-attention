#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""50-Step Mini-Training FP32 Parity & BF16 RNE Midpoint Verification Suite.

Captures cumulative multi-step numerical drift (RTZ truncation, BF16 round-half-up `+ 0x8000u` bias,
uninitialized VRAM NaN leakage, or silent in-place input overwrite) that single-step smoke tests miss.

Usage:
  # On HCU GPU (runs pytest or standalone CLI):
  HCU_LA_RUN_GPU_TESTS=1 pytest -v tests/python/test_mini_train_fp32_parity.py
  python3 tests/python/test_mini_train_fp32_parity.py --steps 50 --variants gdn kda gdn2

  # CPU-only self-test (verifies BF16 RNE bit math without requiring GPU or PyTorch):
  python3 tests/python/test_mini_train_fp32_parity.py --self-test
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Sequence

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

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

if HAS_TORCH:
    from hcu_linear_attn._c_api import HcuLaError, HcuLaStatus
    from hcu_linear_attn.fla_backend import chunk_gated_delta_rule, chunk_gdn2, chunk_kda

RUN_GPU = HAS_TORCH and os.environ.get("HCU_LA_RUN_GPU_TESTS", "0") == "1" and torch.cuda.is_available()
gpu_only = pytest.mark.skipif(
    not RUN_GPU,
    reason="50-step mini-training parity requires HIP/CUDA device and HCU_LA_RUN_GPU_TESTS=1",
)


# ---------------------------------------------------------------------------
# 1. CPU Bit-Exact BF16 RNE vs Round-Half-Up Contract Self-Test (Zero Deps)
# ---------------------------------------------------------------------------


def _f32_to_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _bf16_rne_hi16_u16(x: float) -> int:
    """Bit-exact model of fixed `bf16_rne_hi16(f) = u + 0x7FFFu + ((u >> 16) & 1u)` upper 16 bits."""
    u = _f32_to_u32(x)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def _bf16_half_up_u16(x: float) -> int:
    """Buggy round-half-up model `u + 0x8000u` (biases exact even ties away from zero)."""
    u = _f32_to_u32(x)
    return ((u + 0x8000) >> 16) & 0xFFFF


def test_bf16_rne_hi16_even_midpoint_contract_cpu() -> None:
    """Verify branchless `u + 0x7FFFu + ((u >> 16) & 1u)` satisfies IEEE-754 RNE on even/odd ties and edge bits."""
    even_tie = struct.unpack("<f", struct.pack("<I", 0x3F808000))[0]
    assert _bf16_rne_hi16_u16(even_tie) == 0x3F80, "RNE must round even tie 0x3F808000 to even 0x3F80"
    assert _bf16_half_up_u16(even_tie) == 0x3F81, "Sanity: +0x8000u exhibits half-up upward bias"

    odd_tie = struct.unpack("<f", struct.pack("<I", 0x3F818000))[0]
    assert _bf16_rne_hi16_u16(odd_tie) == 0x3F82, "RNE must round odd tie 0x3F818000 to even 0x3F82"

    neg_even_tie = struct.unpack("<f", struct.pack("<I", 0xBF808000))[0]
    assert _bf16_rne_hi16_u16(neg_even_tie) == 0xBF80

    assert _bf16_rne_hi16_u16(0.0) == 0x0000
    assert _bf16_rne_hi16_u16(-0.0) == 0x8000
    assert _bf16_rne_hi16_u16(float("inf")) == 0x7F80
    assert _bf16_rne_hi16_u16(float("-inf")) == 0xFF80

    rne_err = 0.0
    half_up_err = 0.0
    for m in range(128):
        bits = 0x3F800000 | (m << 16) | 0x8000
        val = struct.unpack("<f", struct.pack("<I", bits))[0]
        r_f = struct.unpack("<f", struct.pack("<I", _bf16_rne_hi16_u16(val) << 16))[0]
        h_f = struct.unpack("<f", struct.pack("<I", _bf16_half_up_u16(val) << 16))[0]
        rne_err += r_f - val
        half_up_err += h_f - val
    assert abs(rne_err) == 0.0, f"RNE midpoint sum error must be exact 0.0, got {rne_err}"
    assert half_up_err > 0.2, f"Expected strong positive bias for +0x8000u, got {half_up_err}"


# ---------------------------------------------------------------------------
# 2. GPU 50-Step Mini-Training Paired vs Pure-FP32 Reference
# ---------------------------------------------------------------------------


if HAS_TORCH:

    def _poison_gpu_allocator(device: "torch.device", mb: int = 32) -> None:
        buf = torch.empty((mb * 1024 * 1024) // 4, device=device, dtype=torch.float32)
        buf.fill_(float("nan"))
        del buf
        torch.cuda.synchronize()

    def _l2norm_fp32(x: "torch.Tensor", eps: float = 1e-6) -> "torch.Tensor":
        return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)

    def _fp32_linear_attn_ref(
        variant: str,
        q: "torch.Tensor",
        k: "torch.Tensor",
        v: "torch.Tensor",
        g: "torch.Tensor",
        beta: "torch.Tensor",
        write_w: "torch.Tensor | None",
        scale: float,
    ) -> "torch.Tensor":
        q32 = _l2norm_fp32(q.float())
        k32 = _l2norm_fp32(k.float())
        v32 = v.float()
        g32 = g.float()
        b32 = beta.float()
        bsz, t_seq, hq, dk = q32.shape
        hv, dv = v32.shape[2], v32.shape[3]
        gva = hv // hq
        if gva > 1:
            q32 = q32.repeat_interleave(gva, dim=2)
            k32 = k32.repeat_interleave(gva, dim=2)

        if variant == "gdn2":
            assert write_w is not None
            w32 = write_w.float()
            s = (b32 * k32 * k32).sum(dim=-1, keepdim=True)
            safe_s = torch.where(s > 1.0, s, torch.ones_like(s))
            b32 = torch.where(s > 1.0, 1.0 / safe_s, torch.ones_like(s)) * b32
        else:
            w32 = None

        h = torch.zeros((bsz, hv, dk, dv), dtype=torch.float32, device=q32.device)
        outs = []
        for t in range(t_seq):
            qt = q32[:, t] * scale
            kt = k32[:, t]
            vt = v32[:, t]
            if variant == "gdn":
                alpha = torch.exp(g32[:, t]).unsqueeze(-1).unsqueeze(-1)
                h_dec = h * alpha
                u = torch.einsum("bhk,bhkv->bhv", kt, h_dec)
                delta = b32[:, t].unsqueeze(-1) * (vt - u)
                h = h_dec + torch.einsum("bhk,bhv->bhkv", kt, delta)
            elif variant == "kda":
                alpha = torch.exp(g32[:, t]).unsqueeze(-1)
                h_dec = h * alpha
                u = torch.einsum("bhk,bhkv->bhv", kt, h_dec)
                delta = b32[:, t].unsqueeze(-1) * (vt - u)
                h = h_dec + torch.einsum("bhk,bhv->bhkv", kt, delta)
            elif variant == "gdn2":
                assert w32 is not None
                alpha = torch.exp(g32[:, t]).unsqueeze(-1)
                h_dec = h * alpha
                k_tilde = b32[:, t] * kt
                v_tilde = w32[:, t] * vt
                u = torch.einsum("bhk,bhkv->bhv", k_tilde, h_dec)
                h = h_dec + torch.einsum("bhk,bhv->bhkv", kt, v_tilde - u)
            else:
                raise ValueError(f"Unsupported variant: {variant}")
            outs.append(torch.einsum("bhk,bhkv->bhv", qt, h))
        return torch.stack(outs, dim=1)

    class _MiniLinearAttnBlock(nn.Module):
        """Compact 2-layer residual Linear-Attention block for 50-step FP32 vs HCU parity checks."""

        def __init__(self, variant: str, d_model: int = 256, hq: int = 2, hv: int = 4, d_head: int = 128) -> None:
            super().__init__()
            self.variant = variant
            self.hq = hq
            self.hv = hv
            self.d_head = d_head
            self.scale = 1.0 / math.sqrt(d_head)

            self.norm1 = nn.LayerNorm(d_model)
            self.q_proj = nn.Linear(d_model, hq * d_head, bias=False)
            self.k_proj = nn.Linear(d_model, hq * d_head, bias=False)
            self.v_proj = nn.Linear(d_model, hv * d_head, bias=False)
            g_out = hv if variant == "gdn" else hv * d_head
            b_out = hv * d_head if variant == "gdn2" else hv
            self.g_proj = nn.Linear(d_model, g_out, bias=True)
            self.b_proj = nn.Linear(d_model, b_out, bias=True)
            self.w_proj = nn.Linear(d_model, hv * d_head, bias=True) if variant == "gdn2" else None
            self.o_proj = nn.Linear(hv * d_head, d_model, bias=False)
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn1 = nn.Linear(d_model, d_model * 2, bias=False)
            self.ffn2 = nn.Linear(d_model * 2, d_model, bias=False)

        def forward(self, x: "torch.Tensor", *, use_hcu: bool, check_immutability: bool = False) -> "torch.Tensor":
            bsz, t_seq, _ = x.shape
            h = self.norm1(x)
            q = self.q_proj(h).view(bsz, t_seq, self.hq, self.d_head)
            k = self.k_proj(h).view(bsz, t_seq, self.hq, self.d_head)
            v = self.v_proj(h).view(bsz, t_seq, self.hv, self.d_head)
            g_raw = -F.softplus(self.g_proj(h)) * 0.25 - 0.02
            g = g_raw.view(bsz, t_seq, self.hv) if self.variant == "gdn" else g_raw.view(bsz, t_seq, self.hv, self.d_head)
            b_raw = torch.sigmoid(self.b_proj(h)) * 0.85 + 0.05
            beta = b_raw.view(bsz, t_seq, self.hv, self.d_head) if self.variant == "gdn2" else b_raw.view(bsz, t_seq, self.hv)
            w = (
                (torch.sigmoid(self.w_proj(h)) * 0.85 + 0.05).view(bsz, t_seq, self.hv, self.d_head)
                if self.w_proj is not None
                else None
            )

            if use_hcu:
                q_in = q.to(torch.bfloat16)
                k_in = k.to(torch.bfloat16)
                v_in = v.to(torch.bfloat16)
                g_in = g.float()
                b_in = beta.to(torch.bfloat16) if self.variant == "kda" else beta.float()
                w_in = w.float() if w is not None else None

                snaps = (
                    [
                        (q_in, q_in.detach().clone()),
                        (k_in, k_in.detach().clone()),
                        (v_in, v_in.detach().clone()),
                        (g_in, g_in.detach().clone()),
                        (b_in, b_in.detach().clone()),
                    ]
                    + ([(w_in, w_in.detach().clone())] if w_in is not None else [])
                    if check_immutability
                    else []
                )
                if self.variant == "gdn":
                    o, _ = chunk_gated_delta_rule(q_in, k_in, v_in, g_in, b_in, scale=self.scale, use_qk_l2norm_in_kernel=True)
                elif self.variant == "kda":
                    o, _ = chunk_kda(q_in, k_in, v_in, g_in, b_in, scale=self.scale, use_qk_l2norm_in_kernel=True)
                elif self.variant == "gdn2":
                    assert w_in is not None
                    o, _ = chunk_gdn2(q_in, k_in, v_in, g_in, b_in, w_in, scale=self.scale, use_qk_l2norm=True, safe_gate=True)
                else:
                    raise ValueError(self.variant)
                for cur, snap in snaps:
                    assert torch.equal(cur.detach(), snap), f"{self.variant}: FWD mutated read-only input!"
                o_f32 = o.float()
            else:
                o_f32 = _fp32_linear_attn_ref(self.variant, q, k, v, g, beta, w, self.scale)

            x = x + self.o_proj(o_f32.reshape(bsz, t_seq, self.hv * self.d_head))
            x = x + self.ffn2(F.silu(self.ffn1(self.norm2(x))))
            return x

    def run_mini_training_parity(
        variant: str,
        *,
        steps: int = 50,
        bsz: int = 1,
        t_seq: int = 64,
        lr: float = 3e-3,
        seed: int = 20261229,
        max_rel_loss_diff: float = 0.03,
        min_weight_delta_cos: float = 0.995,
    ) -> Dict[str, float]:
        device = torch.device("cuda")
        torch.manual_seed(seed)
        _poison_gpu_allocator(device, mb=32)

        model_ref = _MiniLinearAttnBlock(variant).to(device=device, dtype=torch.float32)
        model_hcu = _MiniLinearAttnBlock(variant).to(device=device, dtype=torch.float32)
        model_hcu.load_state_dict(model_ref.state_dict())
        init_flat = torch.cat([p.detach().flatten().clone() for p in model_ref.parameters()])

        opt_ref = torch.optim.AdamW(model_ref.parameters(), lr=lr, weight_decay=1e-2)
        opt_hcu = torch.optim.AdamW(model_hcu.parameters(), lr=lr, weight_decay=1e-2)

        d_model = 256
        gen = torch.Generator(device=device).manual_seed(seed + 7)
        x_fixed = torch.randn(bsz, t_seq, d_model, device=device, generator=gen) * 0.4
        teacher_w = torch.randn(d_model, d_model, device=device, generator=gen) / math.sqrt(d_model)
        y_target = torch.tanh(x_fixed @ teacher_w)

        losses_ref: List[float] = []
        losses_hcu: List[float] = []

        for step in range(steps):
            if step == steps // 2:
                _poison_gpu_allocator(device, mb=32)

            opt_ref.zero_grad(set_to_none=True)
            out_ref = model_ref(x_fixed, use_hcu=False)
            loss_ref = F.mse_loss(out_ref, y_target)
            loss_ref.backward()
            torch.nn.utils.clip_grad_norm_(model_ref.parameters(), 1.0)
            opt_ref.step()

            opt_hcu.zero_grad(set_to_none=True)
            out_hcu = model_hcu(x_fixed, use_hcu=True, check_immutability=(step == 0))
            loss_hcu = F.mse_loss(out_hcu, y_target)
            loss_hcu.backward()
            for name, p in model_hcu.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"{variant} step={step}: non-finite grad in {name}"
            torch.nn.utils.clip_grad_norm_(model_hcu.parameters(), 1.0)
            opt_hcu.step()

            torch.cuda.synchronize()
            l_ref = float(loss_ref.item())
            l_hcu = float(loss_hcu.item())
            assert math.isfinite(l_ref) and math.isfinite(l_hcu), f"{variant} step={step}: non-finite loss ({l_ref}, {l_hcu})"
            losses_ref.append(l_ref)
            losses_hcu.append(l_hcu)

        final_ref_flat = torch.cat([p.detach().flatten() for p in model_ref.parameters()])
        final_hcu_flat = torch.cat([p.detach().flatten() for p in model_hcu.parameters()])
        assert torch.isfinite(final_hcu_flat).all(), f"{variant}: non-finite parameters after {steps} steps"

        delta_ref = final_ref_flat - init_flat
        delta_hcu = final_hcu_flat - init_flat
        cos_sim = float(F.cosine_similarity(delta_ref.unsqueeze(0), delta_hcu.unsqueeze(0)).item())
        rel_loss_diff = abs(losses_hcu[-1] - losses_ref[-1]) / max(abs(losses_ref[-1]), 1e-6)
        max_step_rel_diff = max(abs(lh - lr_) / max(abs(lr_), 1e-6) for lh, lr_ in zip(losses_hcu, losses_ref))

        assert losses_hcu[-1] < losses_hcu[0] * 0.75, (
            f"{variant}: HCU mini-training failed to converge (step0={losses_hcu[0]:.5f} -> step{steps-1}={losses_hcu[-1]:.5f})"
        )
        assert rel_loss_diff <= max_rel_loss_diff, (
            f"{variant}: step-{steps} loss drift {rel_loss_diff:.4f} > {max_rel_loss_diff} "
            f"(hcu={losses_hcu[-1]:.6f} vs fp32={losses_ref[-1]:.6f})"
        )
        assert cos_sim >= min_weight_delta_cos, (
            f"{variant}: cumulative weight-update cosine {cos_sim:.6f} < {min_weight_delta_cos}"
        )

        return {
            "loss_step0_ref": losses_ref[0],
            "loss_step0_hcu": losses_hcu[0],
            "loss_final_ref": losses_ref[-1],
            "loss_final_hcu": losses_hcu[-1],
            "final_rel_loss_diff": rel_loss_diff,
            "max_step_rel_loss_diff": max_step_rel_diff,
            "weight_delta_cosine": cos_sim,
        }


@gpu_only
@pytest.mark.parametrize("variant", ["gdn", "kda", "gdn2"])
def test_gpu_50_step_mini_training_fp32_parity(variant: str) -> None:
    """50-step AdamW training parity against pure-FP32 reference under NaN-poisoned allocator."""
    try:
        stats = run_mini_training_parity(variant, steps=50)
    except HcuLaError as exc:
        if exc.status == int(HcuLaStatus.UNSUPPORTED):
            pytest.skip(f"{variant} kernel not enabled in loaded libhcu_linear_attn.so: {exc}")
        raise
    print(
        f"[mini_train:{variant}] step0={stats['loss_step0_hcu']:.5f} final_hcu={stats['loss_final_hcu']:.5f} "
        f"final_fp32={stats['loss_final_ref']:.5f} rel_diff={stats['final_rel_loss_diff']:.4e} "
        f"delta_cos={stats['weight_delta_cosine']:.6f}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="50-Step Mini-Training FP32 Parity & BF16 RNE Verifier")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--variants", nargs="+", default=["gdn", "kda", "gdn2"], choices=["gdn", "kda", "gdn2"])
    ap.add_argument("--self-test", action="store_true", help="Run CPU BF16 RNE bit-contract self-test only")
    args = ap.parse_args(argv)

    test_bf16_rne_hi16_even_midpoint_contract_cpu()
    print("[self-test] BF16 RNE hi16 even-midpoint bit contract PASSED")
    if args.self_test:
        return 0
    if not HAS_TORCH or not torch.cuda.is_available():
        raise RuntimeError("GPU execution requires PyTorch with HIP/CUDA device available")

    for var in args.variants:
        stats = run_mini_training_parity(var, steps=args.steps)
        print(
            f"[PASS:{var}] steps={args.steps} loss0={stats['loss_step0_hcu']:.5f} "
            f"final_hcu={stats['loss_final_hcu']:.5f} final_fp32={stats['loss_final_ref']:.5f} "
            f"rel_diff={stats['final_rel_loss_diff']:.4e} delta_cos={stats['weight_delta_cosine']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
