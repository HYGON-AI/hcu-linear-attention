# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Host-only unit tests for the Python ctypes wrapper and wheel packaging."""

from __future__ import annotations

import ctypes
import inspect
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import flash_qla  # noqa: E402
import flash_qla.ops as flash_ops  # noqa: E402
from flash_qla._capi import (  # noqa: E402
    FlashQlaBwdCkpt,
    FlashQlaBwdExParams,
    FlashQlaBwdParams,
    FlashQlaDecodeExParams,
    FlashQlaDecodePagedParams,
    FlashQlaDecodeParams,
    FlashQlaFwdExParams,
    FlashQlaFwdPagedParams,
    FlashQlaFwdParams,
    FlashQlaStatus,
)


class TestPythonWrapperContracts(unittest.TestCase):
    def test_c_abi_struct_sizes(self) -> None:
        # Matches static_asserts in flash_qla_c_api.h
        self.assertEqual(ctypes.sizeof(FlashQlaBwdParams), 200)
        self.assertEqual(ctypes.sizeof(FlashQlaBwdCkpt), 24)
        self.assertGreater(ctypes.sizeof(FlashQlaFwdParams), 0)
        self.assertEqual(ctypes.sizeof(FlashQlaDecodeParams), 88)
        self.assertEqual(ctypes.sizeof(FlashQlaDecodeExParams), 96)
        self.assertEqual(ctypes.sizeof(FlashQlaDecodePagedParams), 208)
        self.assertEqual(FlashQlaDecodePagedParams.state_is_bf16.offset, 108)
        self.assertEqual(FlashQlaDecodePagedParams.state_slot_stride_elems.offset, 112)
        self.assertEqual(ctypes.sizeof(FlashQlaFwdExParams), 192)
        self.assertEqual(ctypes.sizeof(FlashQlaFwdPagedParams), 224)
        self.assertGreater(ctypes.sizeof(FlashQlaFwdExParams), ctypes.sizeof(FlashQlaFwdParams))
        self.assertGreater(
            ctypes.sizeof(FlashQlaBwdExParams),
            ctypes.sizeof(FlashQlaBwdParams) + ctypes.sizeof(FlashQlaBwdCkpt),
        )

    def test_status_codes_and_exports(self) -> None:
        self.assertEqual(FlashQlaStatus.SUCCESS, 0)
        self.assertEqual(FlashQlaStatus.INVALID_VALUE, 1)
        self.assertEqual(FlashQlaStatus.UNSUPPORTED, 2)
        self.assertEqual(FlashQlaStatus.HIP_ERROR, 3)
        for name in (
            "fwd",
            "bwd",
            "decode",
            "decode_paged",
            "FlashQlaDecodePagedParams",
            "FlashQlaFwdPagedParams",
            "chunk_gated_delta_rule",
            "fused_recurrent_gated_delta_rule",
            "rmsnorm_gated",
            "rmsnorm_gated_quant_fp8",
            "prepare_varlen_chunk_offsets",
            "cp_cache_bytes",
            "get_library_path",
            "get_include_dir",
            "load_library",
        ):
            self.assertTrue(hasattr(flash_qla, name), f"missing export: {name}")

    def test_ops_defaults_auto_cp_and_persistent_blocks(self) -> None:
        for fn in (flash_ops.fwd, flash_ops.bwd, flash_ops.chunk_gated_delta_rule, flash_ops.cp_cache_bytes):
            sig = inspect.signature(fn)
            self.assertEqual(sig.parameters["auto_cp"].default, 1, f"{fn.__name__} auto_cp default != 1")

        # Verify _resolve_persistent_blocks caches multi_processor_count and falls back to 48 on error
        flash_ops._MP_COUNT_CACHE.clear()
        calls = {"n": 0}

        def fake_props(_dev):
            calls["n"] += 1
            return types.SimpleNamespace(multi_processor_count=96)

        fake_cuda = types.SimpleNamespace(
            current_device=lambda: 0,
            get_device_properties=fake_props,
        )
        fake_torch = types.SimpleNamespace(cuda=fake_cuda)
        dev = types.SimpleNamespace(index=0)
        self.assertEqual(flash_ops._resolve_persistent_blocks(fake_torch, dev, 0), 96)
        self.assertEqual(flash_ops._resolve_persistent_blocks(fake_torch, dev, -1), 96)
        self.assertEqual(calls["n"], 1)  # cached
        self.assertEqual(flash_ops._resolve_persistent_blocks(fake_torch, dev, 32), 32)

        def raising_props(_dev):
            raise RuntimeError("no cuda")

        bad_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(current_device=lambda: 0, get_device_properties=raising_props)
        )
        self.assertEqual(flash_ops._resolve_persistent_blocks(bad_torch, types.SimpleNamespace(index=3), 0), 48)

    def test_decode_paged_wrapper_strided_zero_copy_and_fused_gating(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed on host")

        B, Hq, Hv, num_slots = 4, 2, 6, 8
        qkv_dim = Hq * 128 + Hq * 128 + Hv * 128 + 256  # extra trailing cols
        mixed_qkv = torch.zeros((B, qkv_dim), dtype=torch.bfloat16)
        q = mixed_qkv[:, : Hq * 128].view(B, Hq, 128)
        k = mixed_qkv[:, Hq * 128 : 2 * Hq * 128].view(B, Hq, 128)
        v = mixed_qkv[:, 2 * Hq * 128 : 2 * Hq * 128 + Hv * 128].view(B, Hv, 128)

        # Strided state pool [num_slots, Hv + 2, 128, 128] sliced to Hv
        pool_backing = torch.zeros((num_slots, Hv + 2, 128, 128), dtype=torch.float32)
        state = pool_backing[:, :Hv, :, :]
        cache_indices = torch.tensor([3, -1, 0, 5], dtype=torch.int32)
        a = torch.zeros((B, Hv), dtype=torch.bfloat16)
        b = torch.zeros((B, Hv), dtype=torch.bfloat16)
        a_log = torch.zeros((Hv,), dtype=torch.float32)
        dt_bias = torch.zeros((Hv,), dtype=torch.bfloat16)

        captured = {}

        class FakeLib:
            def flash_qla_decode_paged_params_init(self, p_ref):
                p = ctypes.cast(p_ref, ctypes.POINTER(FlashQlaDecodePagedParams)).contents
                ctypes.memset(ctypes.addressof(p), 0, ctypes.sizeof(p))
                p.base.base.state_v_first = 1
                p.base.l2norm_eps = 1.0e-6
                p.softplus_beta = 1.0
                p.softplus_threshold = 20.0

            def flash_qla_decode_paged(self, p_ref, stream_ptr):
                p = ctypes.cast(p_ref, ctypes.POINTER(FlashQlaDecodePagedParams)).contents
                buf = (ctypes.c_ubyte * ctypes.sizeof(p)).from_address(ctypes.addressof(p))
                captured["params"] = FlashQlaDecodePagedParams.from_buffer_copy(bytes(buf))
                captured["stream"] = stream_ptr
                return FlashQlaStatus.SUCCESS

        with mock.patch.object(flash_ops, "load_library", return_value=FakeLib()):
            o, new_state = flash_qla.decode_paged(
                q, k, v, state,
                cache_indices=cache_indices,
                a=a, b=b, a_log=a_log, dt_bias=dt_bias,
                softplus_beta=1.5, softplus_threshold=18.0,
                state_v_first=True, use_qk_l2norm=True, l2norm_eps=1e-5,
                inplace_state=True, stream=0x1234,
            )

        p = captured["params"]
        self.assertEqual(tuple(o.shape), (B, Hv, 128))
        self.assertIs(new_state, state)
        self.assertEqual(p.base.base.q_ptr, q.data_ptr())
        self.assertEqual(p.base.base.k_ptr, k.data_ptr())
        self.assertEqual(p.base.base.v_ptr, v.data_ptr())
        self.assertEqual(p.base.base.state_ptr, state.data_ptr())
        self.assertEqual(p.base.base.new_state_ptr, state.data_ptr())
        self.assertEqual(p.q_row_stride_elems, qkv_dim)
        self.assertEqual(p.k_row_stride_elems, qkv_dim)
        self.assertEqual(p.v_row_stride_elems, qkv_dim)
        self.assertEqual(p.state_slot_stride_elems, (Hv + 2) * 16384)
        self.assertEqual(p.num_state_slots, num_slots)
        self.assertEqual(p.state_indices_ptr, cache_indices.data_ptr())
        self.assertEqual(p.state_indices_is_i32, 1)
        self.assertEqual(p.fuse_gating, 1)
        self.assertEqual(p.gating_ab_is_fp32, 0)
        self.assertEqual(p.dt_bias_is_bf16, 1)
        self.assertEqual(p.a_ptr, a.data_ptr())
        self.assertEqual(p.b_ptr, b.data_ptr())
        self.assertEqual(p.a_log_ptr, a_log.data_ptr())
        self.assertEqual(p.dt_bias_ptr, dt_bias.data_ptr())
        self.assertAlmostEqual(p.softplus_beta, 1.5, places=6)
        self.assertAlmostEqual(p.softplus_threshold, 18.0, places=6)
        self.assertEqual(p.base.base.state_v_first, 1)
        self.assertEqual(p.base.use_qk_l2norm, 1)

        # Out-of-place strided state preserves slot stride and untouched slots, and does not alias state
        pool_backing.fill_(3.25)
        g = torch.zeros((B, 1, Hv), dtype=torch.float32)
        beta = torch.zeros((B, 1, Hv), dtype=torch.float32)
        idx64 = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        with mock.patch.object(flash_ops, "load_library", return_value=FakeLib()):
            o4, oop_state = flash_qla.decode_paged(
                q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), state,
                g=g, beta=beta, cache_indices=idx64, inplace_state=False, stream=0,
            )
        p2 = captured["params"]
        self.assertEqual(tuple(o4.shape), (B, 1, Hv, 128))
        self.assertIsNot(oop_state, state)
        self.assertEqual(oop_state.stride(0), (Hv + 2) * 16384)
        self.assertTrue(torch.equal(oop_state, state))
        self.assertEqual(p2.fuse_gating, 0)
        self.assertEqual(p2.state_indices_is_i32, 0)

        # Default cache_indices=None + fp32 3D [B, 1, Hv] gating inputs + validation error paths
        a_f32 = torch.zeros((B, 1, Hv), dtype=torch.float32)
        b_f32 = torch.zeros((B, 1, Hv), dtype=torch.float32)
        dt_f32 = torch.zeros((Hv,), dtype=torch.float32)
        with mock.patch.object(flash_ops, "load_library", return_value=FakeLib()):
            o_def, st_def = flash_qla.decode_paged(
                q, k, v, state,
                a=a_f32, b=b_f32, a_log=a_log, dt_bias=dt_f32,
                inplace_state=False, stream=0,
            )
        p3 = captured["params"]
        self.assertEqual(tuple(o_def.shape), (B, Hv, 128))
        self.assertIsNot(st_def, state)
        self.assertTrue(torch.equal(st_def, state))
        self.assertIsNone(p3.state_indices_ptr)
        self.assertEqual(p3.fuse_gating, 1)
        self.assertEqual(p3.gating_ab_is_fp32, 1)
        self.assertEqual(p3.dt_bias_is_bf16, 0)

        with mock.patch.object(flash_ops, "load_library", return_value=FakeLib()):
            with self.assertRaises(ValueError):
                flash_qla.decode_paged(q, k, v, state, a=a_f32)
            with self.assertRaises(ValueError):
                flash_qla.decode_paged(q, k, v, state)
            with self.assertRaises(ValueError):
                flash_qla.decode_paged(q, k[: B - 1], v, state, g=g, beta=beta)
            with self.assertRaises(ValueError):
                flash_qla.decode_paged(q, k, v[: B - 1], state, g=g, beta=beta)
            with self.assertRaises(ValueError):
                bad_v = torch.zeros((B, Hv + 1, 128), dtype=torch.bfloat16)
                flash_qla.decode_paged(q, k, bad_v, state, g=g, beta=beta)
            with self.assertRaises(ValueError):
                noncontig_state = state.transpose(-1, -2)
                flash_qla.decode_paged(q, k, v, noncontig_state, g=g, beta=beta, inplace_state=True)

    def test_cp_cache_bytes_resolves_persistent_blocks(self) -> None:
        flash_ops._MP_COUNT_CACHE.clear()
        seen = {}

        class FakeLib:
            def flash_qla_cp_cache_bytes(
                self, b, t, ns, tc, iv, hq, hv, vk, pb, acp, nx
            ):
                seen["pb"] = pb
                seen["acp"] = acp
                return 4096

        fake_cuda = types.SimpleNamespace(
            current_device=lambda: 0,
            get_device_properties=lambda _dev: types.SimpleNamespace(multi_processor_count=96),
        )
        fake_torch = types.SimpleNamespace(
            cuda=fake_cuda,
            device=lambda kind, idx: types.SimpleNamespace(type=kind, index=idx),
        )
        with mock.patch.object(flash_ops, "load_library", return_value=FakeLib()), \
             mock.patch.object(flash_ops, "_require_torch", return_value=fake_torch):
            out = flash_qla.cp_cache_bytes(1, 1024, 1, 32, False, 16, 32)
        self.assertEqual(out, 4096)
        self.assertEqual(seen["pb"], 96)
        self.assertEqual(seen["acp"], 1)

    def test_include_and_packaging_files_exist(self) -> None:
        self.assertTrue((flash_qla.get_include_dir() / "flash_qla_c_api.h").is_file())
        self.assertTrue((REPO_ROOT / "pyproject.toml").is_file())
        self.assertTrue((REPO_ROOT / "setup.py").is_file())
        cmake_text = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        setup_text = (REPO_ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn("/opt/dtk", cmake_text)
        self.assertIn("/opt/dtk", setup_text)

    def test_fwd_paged_wrapper_contracts(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed on host")

        B, T, Hq, Hv, N, num_slots = 1, 96, 2, 4, 3, 6
        q = torch.zeros((B, T, Hq, 128), dtype=torch.bfloat16)
        k = torch.zeros((B, T, Hq, 128), dtype=torch.bfloat16)
        v = torch.zeros((B, T, Hv, 128), dtype=torch.bfloat16)
        g = torch.zeros((B, T, Hv), dtype=torch.float32)
        beta = torch.zeros((B, T, Hv), dtype=torch.float32)
        cu_seqlens = torch.tensor([0, 32, 64, 96], dtype=torch.int32)
        pool_backing = torch.zeros((num_slots, Hv + 2, 128, 128), dtype=torch.float32)
        state_pool = pool_backing[:, :Hv, :, :]
        idx32 = torch.tensor([4, -1, 1], dtype=torch.int32)
        idx64 = torch.tensor([0, 2, 5], dtype=torch.int64)

        captured = {}

        class FakeLib:
            def flash_qla_prepare_varlen_chunk_offsets(self, _cu, _ns, _nt, _co, tc_ptr):
                ctypes.cast(tc_ptr, ctypes.POINTER(ctypes.c_int)).contents.value = 3
                return FlashQlaStatus.SUCCESS

            def flash_qla_fwd_paged_params_init(self, p_ref):
                p = ctypes.cast(p_ref, ctypes.POINTER(FlashQlaFwdPagedParams)).contents
                ctypes.memset(ctypes.addressof(p), 0, ctypes.sizeof(p))
                p.base.base.state_v_first = 1
                p.base.l2norm_eps = 1.0e-6
                p.base.base.auto_cp = 1

            def flash_qla_fwd_paged_workspace_bytes(self, _p_ref):
                return 0

            def flash_qla_fwd_paged_bind_workspace(self, _p_ref, _ws, _ws_bytes):
                return FlashQlaStatus.SUCCESS

            def flash_qla_fwd_paged(self, p_ref, stream_ptr):
                p = ctypes.cast(p_ref, ctypes.POINTER(FlashQlaFwdPagedParams)).contents
                buf = (ctypes.c_ubyte * ctypes.sizeof(p)).from_address(ctypes.addressof(p))
                captured["params"] = FlashQlaFwdPagedParams.from_buffer_copy(bytes(buf))
                captured["stream"] = stream_ptr
                return FlashQlaStatus.SUCCESS

        # Case 1: in-place paged read+write (flags=3) with strided pool and int32 pad indices
        with mock.patch.object(flash_ops, "load_library", return_value=FakeLib()):
            res1 = flash_qla.fwd(
                q, k, v, g, beta,
                cu_seqlens=cu_seqlens,
                initial_state=state_pool,
                cache_indices=idx32,
                inplace_state=True,
                has_initial_state=True,
                use_qk_l2norm=True,
                persistent_blocks=32,
                stream=0x1234,
            )
        p1 = captured["params"]
        self.assertEqual(tuple(res1["o"].shape), (B, T, Hv, 128))
        self.assertIs(res1["ht"], state_pool)
        self.assertEqual(p1.paged_state_flags, 3)
        self.assertEqual(p1.state_indices_ptr, idx32.data_ptr())
        self.assertEqual(p1.state_indices_is_i32, 1)
        self.assertEqual(p1.state_slot_stride_elems, (Hv + 2) * 16384)
        self.assertEqual(p1.num_state_slots, num_slots)
        self.assertEqual(p1.base.base.initial_state_ptr, state_pool.data_ptr())
        self.assertEqual(p1.base.base.ht_ptr, state_pool.data_ptr())
        self.assertEqual(captured["stream"].value, 0x1234)

        # Case 2: h0=0 (has_initial_state=False) skips H0 read while writing ht in-place (flags=2)
        with mock.patch.object(flash_ops, "load_library", return_value=FakeLib()):
            res2 = flash_qla.fwd(
                q, k, v, g, beta,
                cu_seqlens=cu_seqlens,
                initial_state=state_pool,
                cache_indices=idx64,
                inplace_state=True,
                has_initial_state=False,
                persistent_blocks=32,
                stream=0,
            )
        p2 = captured["params"]
        self.assertIs(res2["ht"], state_pool)
        self.assertEqual(p2.paged_state_flags, 2)
        self.assertEqual(p2.state_indices_is_i32, 0)
        self.assertIsNone(p2.base.base.initial_state_ptr)
        self.assertEqual(p2.base.base.ht_ptr, state_pool.data_ptr())

        # Case 3: initial_state=None + final_state_out=state_pool (flags=2)
        with mock.patch.object(flash_ops, "load_library", return_value=FakeLib()):
            res3 = flash_qla.fwd(
                q, k, v, g, beta,
                cu_seqlens=cu_seqlens,
                initial_state=None,
                output_final_state=True,
                cache_indices=idx32,
                final_state_out=state_pool,
                persistent_blocks=32,
                stream=0,
            )
        p3 = captured["params"]
        self.assertIs(res3["ht"], state_pool)
        self.assertEqual(p3.paged_state_flags, 2)
        self.assertIsNone(p3.base.base.initial_state_ptr)
        self.assertEqual(p3.base.base.ht_ptr, state_pool.data_ptr())

        # Case 4: paged H0 read + contiguous out-of-place HT write (flags=1)
        with mock.patch.object(flash_ops, "load_library", return_value=FakeLib()):
            res4 = flash_qla.fwd(
                q, k, v, g, beta,
                cu_seqlens=cu_seqlens,
                initial_state=state_pool,
                output_final_state=True,
                cache_indices=idx32,
                inplace_state=False,
                persistent_blocks=32,
                stream=0,
            )
        p4 = captured["params"]
        self.assertIsNot(res4["ht"], state_pool)
        self.assertEqual(tuple(res4["ht"].shape), (N, Hv, 128, 128))
        self.assertEqual(p4.paged_state_flags, 1)
        self.assertEqual(p4.base.base.initial_state_ptr, state_pool.data_ptr())
        self.assertEqual(p4.base.base.ht_ptr, res4["ht"].data_ptr())

        # Validation error paths
        with mock.patch.object(flash_ops, "load_library", return_value=FakeLib()):
            with self.assertRaises(ValueError):
                flash_qla.fwd(
                    q, k, v, g, beta,
                    cu_seqlens=cu_seqlens,
                    initial_state=None,
                    cache_indices=idx32,
                    inplace_state=True,
                )
            with self.assertRaises(ValueError):
                flash_qla.fwd(
                    q, k, v, g, beta,
                    cu_seqlens=cu_seqlens,
                    initial_state=state_pool,
                    cache_indices=torch.tensor([0, 1], dtype=torch.int32),
                    inplace_state=True,
                )
            with self.assertRaises(TypeError):
                flash_qla.fwd(
                    q, k, v, g, beta,
                    cu_seqlens=cu_seqlens,
                    initial_state=state_pool,
                    cache_indices=torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32),
                    inplace_state=True,
                )

    def test_bf16_state_pool_wrapper_contracts(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed on host")

        B, T, Hq, Hv, N, num_slots = 1, 96, 2, 4, 3, 6
        q = torch.zeros((B, T, Hq, 128), dtype=torch.bfloat16)
        k = torch.zeros((B, T, Hq, 128), dtype=torch.bfloat16)
        v = torch.zeros((B, T, Hv, 128), dtype=torch.bfloat16)
        g = torch.zeros((B, T, Hv), dtype=torch.float32)
        beta = torch.zeros((B, T, Hv), dtype=torch.float32)
        cu_seqlens = torch.tensor([0, 32, 64, 96], dtype=torch.int32)
        pool_backing = torch.zeros((num_slots, Hv + 2, 128, 128), dtype=torch.bfloat16)
        bf16_pool = pool_backing[:, :Hv, :, :]
        idx32 = torch.tensor([4, -1, 1], dtype=torch.int32)
        captured = {}

        class FakeLib:
            def flash_qla_prepare_varlen_chunk_offsets(self, _cu, _ns, _nt, _co, tc_ptr):
                ctypes.cast(tc_ptr, ctypes.POINTER(ctypes.c_int)).contents.value = 3
                return FlashQlaStatus.SUCCESS

            def flash_qla_fwd_paged_params_init(self, p_ref):
                p = ctypes.cast(p_ref, ctypes.POINTER(FlashQlaFwdPagedParams)).contents
                ctypes.memset(ctypes.addressof(p), 0, ctypes.sizeof(p))

            def flash_qla_fwd_paged_workspace_bytes(self, _p_ref):
                return 256

            def flash_qla_fwd_paged_bind_workspace(self, _p_ref, _ws, _sz):
                return FlashQlaStatus.SUCCESS

            def flash_qla_fwd_paged(self, p_ref, _stream_ptr):
                p = ctypes.cast(p_ref, ctypes.POINTER(FlashQlaFwdPagedParams)).contents
                buf = (ctypes.c_ubyte * ctypes.sizeof(p)).from_address(ctypes.addressof(p))
                captured["fwd"] = FlashQlaFwdPagedParams.from_buffer_copy(bytes(buf))
                return FlashQlaStatus.SUCCESS

            def flash_qla_decode_paged_params_init(self, p_ref):
                p = ctypes.cast(p_ref, ctypes.POINTER(FlashQlaDecodePagedParams)).contents
                ctypes.memset(ctypes.addressof(p), 0, ctypes.sizeof(p))

            def flash_qla_decode_paged(self, p_ref, _stream_ptr):
                p = ctypes.cast(p_ref, ctypes.POINTER(FlashQlaDecodePagedParams)).contents
                buf = (ctypes.c_ubyte * ctypes.sizeof(p)).from_address(ctypes.addressof(p))
                captured["dec"] = FlashQlaDecodePagedParams.from_buffer_copy(bytes(buf))
                return FlashQlaStatus.SUCCESS

        with mock.patch.object(flash_ops, "load_library", return_value=FakeLib()):
            # Paged BF16 fwd inplace with initial state
            res = flash_qla.fwd(
                q, k, v, g, beta,
                cu_seqlens=cu_seqlens,
                initial_state=bf16_pool,
                cache_indices=idx32,
                inplace_state=True,
                has_initial_state=True,
                output_final_state=True,
                persistent_blocks=32,
                stream=0,
            )
            pf = captured["fwd"]
            self.assertIs(res["ht"], bf16_pool)
            self.assertEqual(pf.paged_state_flags, 1 | 2 | 4 | 8)

            # Paged BF16 fwd inplace with has_initial_state=False (write-only BF16 ht)
            res2 = flash_qla.fwd(
                q, k, v, g, beta,
                cu_seqlens=cu_seqlens,
                initial_state=bf16_pool,
                cache_indices=idx32,
                inplace_state=True,
                has_initial_state=False,
                output_final_state=True,
                persistent_blocks=32,
                stream=0,
            )
            pf2 = captured["fwd"]
            self.assertIs(res2["ht"], bf16_pool)
            self.assertEqual(pf2.paged_state_flags, 2 | 8)
            self.assertIsNone(pf2.base.base.initial_state_ptr)

            # Contiguous BF16 fwd (non-paged)
            contig_bf16 = torch.zeros((N, Hv, 128, 128), dtype=torch.bfloat16)
            res3 = flash_qla.fwd(
                q, k, v, g, beta,
                cu_seqlens=cu_seqlens,
                initial_state=contig_bf16,
                output_final_state=True,
                persistent_blocks=32,
                stream=0,
            )
            pf3 = captured["fwd"]
            self.assertEqual(res3["ht"].dtype, torch.bfloat16)
            self.assertEqual(pf3.paged_state_flags, 4 | 8)

            # Paged BF16 decode_paged (inplace + out-of-place)
            qd = torch.zeros((N, Hq, 128), dtype=torch.bfloat16)
            kd = torch.zeros((N, Hq, 128), dtype=torch.bfloat16)
            vd = torch.zeros((N, Hv, 128), dtype=torch.bfloat16)
            gd = torch.zeros((N, Hv), dtype=torch.float32)
            bd = torch.zeros((N, Hv), dtype=torch.float32)
            _, st_ip = flash_qla.decode_paged(
                qd, kd, vd, bf16_pool, g=gd, beta=bd, cache_indices=idx32, inplace_state=True, stream=0
            )
            self.assertIs(st_ip, bf16_pool)
            self.assertEqual(captured["dec"].state_is_bf16, 1)

            _, st_oop = flash_qla.decode_paged(
                qd, kd, vd, bf16_pool, g=gd, beta=bd, cache_indices=idx32, inplace_state=False, stream=0
            )
            self.assertEqual(st_oop.dtype, torch.bfloat16)
            self.assertEqual(st_oop.stride(0), (Hv + 2) * 16384)
            self.assertEqual(captured["dec"].state_is_bf16, 1)

            # Non-paged decode() with BF16 state routes through decode_paged
            _, st_dec = flash_qla.decode(qd, kd, vd, gd, bd, contig_bf16, inplace_state=False, stream=0)
            self.assertEqual(st_dec.dtype, torch.bfloat16)
            self.assertEqual(captured["dec"].state_is_bf16, 1)

    def test_fwd_strided_mixed_qkv_zero_copy_routing(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed on host")

        T, Hq, Hv = 64, 16, 32
        qkv_dim = Hq * 128 + Hq * 128 + Hv * 128
        mixed_qkv = torch.zeros((T, qkv_dim), dtype=torch.bfloat16)
        q = mixed_qkv[:, : Hq * 128].view(1, T, Hq, 128)
        k = mixed_qkv[:, Hq * 128 : 2 * Hq * 128].view(1, T, Hq, 128)
        v = mixed_qkv[:, 2 * Hq * 128 :].view(1, T, Hv, 128)
        g = torch.zeros((1, T, Hv), dtype=torch.float32)
        beta = torch.zeros((1, T, Hv), dtype=torch.float32)
        cu = torch.tensor([0, T], dtype=torch.int64)
        co = torch.tensor([0, T // 32], dtype=torch.int64)
        state_pool = torch.zeros((4, Hv, 128, 128), dtype=torch.bfloat16)
        idx32 = torch.tensor([2], dtype=torch.int32)

        captured = {}

        class FakeLib:
            def flash_qla_fwd_paged_auto_strided(self, *args):
                captured["args"] = args
                return FlashQlaStatus.SUCCESS

        flash_ops._LAST_LIB_OBJ = None
        with mock.patch.object(flash_ops, "load_library", return_value=FakeLib()):
            res = flash_qla.fwd(
                q, k, v, g, beta,
                cu_seqlens=cu,
                chunk_offsets=co,
                total_chunks=T // 32,
                initial_state=state_pool,
                cache_indices=idx32,
                inplace_state=True,
                has_initial_state=True,
                output_final_state=True,
                use_qk_l2norm=True,
                state_v_first=True,
                persistent_blocks=96,
                stream=0x5678,
            )
        self.assertIn("args", captured)
        args = captured["args"]
        self.assertEqual(args[0], q.data_ptr())
        self.assertEqual(args[1], k.data_ptr())
        self.assertEqual(args[2], v.data_ptr())
        self.assertEqual(args[34], qkv_dim)
        self.assertEqual(args[35], qkv_dim)
        self.assertEqual(args[36], qkv_dim)
        self.assertEqual(args[37], 0x5678)
        self.assertIs(res["ht"], state_pool)
        self.assertEqual(tuple(res["o"].shape), (1, T, Hv, 128))

    def test_rmsnorm_gated_and_fp8_wrapper_contracts(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed on host")

        M, Hv = 16, 32
        x = torch.zeros((M, Hv, 128), dtype=torch.bfloat16)
        z = torch.zeros((M, Hv, 128), dtype=torch.bfloat16)
        w_shared = torch.ones((128,), dtype=torch.bfloat16)
        w_full_f32 = torch.ones((Hv, 128), dtype=torch.float32)

        captured = {}

        class FakeLib:
            def flash_qla_rmsnorm_gated_bf16(self, *args):
                captured["bf16"] = args
                return FlashQlaStatus.SUCCESS

            def flash_qla_rmsnorm_gated_quant_fp8(self, *args):
                captured["fp8"] = args
                return FlashQlaStatus.SUCCESS

        flash_ops._LAST_LIB_OBJ = None
        with mock.patch.object(flash_ops, "load_library", return_value=FakeLib()):
            y = flash_qla.rmsnorm_gated(x, w_shared, z, eps=1e-6, norm_before_gate=True, stream=0x1111)
            self.assertEqual(tuple(y.shape), (M, Hv, 128))
            a = captured["bf16"]
            self.assertEqual(a[0], x.data_ptr())
            self.assertEqual(a[1], z.data_ptr())
            self.assertEqual(a[2], w_shared.data_ptr())
            self.assertEqual(a[3], y.data_ptr())
            self.assertEqual(a[4], M)
            self.assertEqual(a[5], Hv)
            self.assertEqual(a[6], 128)
            self.assertEqual(a[7], 0)  # w_is_fp32
            self.assertEqual(a[8], 1)  # w_per_head_shared
            self.assertEqual(a[9], 1)  # norm_before_gate
            self.assertEqual(a[14], 0x1111)

            # z=None + full FP32 weights + norm_before_gate=False
            y2 = flash_qla.rmsnorm_gated(x, w_full_f32, None, norm_before_gate=False, stream=0)
            a2 = captured["bf16"]
            self.assertEqual(a2[1], 0)
            self.assertEqual(a2[7], 1)
            self.assertEqual(a2[8], 0)
            self.assertEqual(a2[9], 0)
            self.assertEqual(tuple(y2.shape), (M, Hv, 128))

            if hasattr(torch, "float8_e4m3fn"):
                xq, xs = flash_qla.rmsnorm_gated_quant_fp8(
                    x, w_shared, z, fp8_dtype=torch.float8_e4m3fn, fp8_max=448.0, min_scale=1e-12, stream=0x2222
                )
                self.assertEqual(tuple(xq.shape), (M, Hv * 128))
                self.assertEqual(tuple(xs.shape), (M, 1))
                f = captured["fp8"]
                self.assertEqual(f[0], x.data_ptr())
                self.assertEqual(f[1], z.data_ptr())
                self.assertEqual(f[11], 0)  # e4m3fn
                self.assertAlmostEqual(f[13], 448.0, places=5)
                self.assertEqual(f[18], 0x2222)

            if hasattr(torch, "float8_e4m3fnuz"):
                xq2, xs2 = flash_qla.rmsnorm_gated_quant_fp8(
                    x, w_shared, z, fp8_dtype=torch.float8_e4m3fnuz, fp8_max=224.0, stream=0
                )
                self.assertEqual(xq2.dtype, torch.float8_e4m3fnuz)
                self.assertEqual(captured["fp8"][11], 1)  # fnuz
                self.assertAlmostEqual(captured["fp8"][13], 224.0, places=5)

            with self.assertRaises(ValueError):
                flash_qla.rmsnorm_gated(x, torch.ones((64,), dtype=torch.bfloat16))

    def test_super_decode_wrapper_contracts(self) -> None:
        self.assertEqual(ctypes.sizeof(flash_qla.FlashQlaSuperDecodeParams), 272)
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed on host")

        B, Hq, Hv = 4, 16, 32
        conv_dim = 2 * Hq * 128 + Hv * 128
        qkvzba = torch.zeros((B, conv_dim + Hv * 128 + 2 * Hv), dtype=torch.bfloat16)
        conv_state_cl = torch.zeros((8, 3, conv_dim), dtype=torch.bfloat16)
        conv_w = torch.zeros((conv_dim, 1, 4), dtype=torch.bfloat16)
        conv_b = torch.zeros((conv_dim,), dtype=torch.bfloat16)
        ssm_pool = torch.zeros((8, Hv, 128, 128), dtype=torch.bfloat16)
        a_log = torch.zeros((Hv,), dtype=torch.float32)
        dt_bias = torch.zeros((Hv,), dtype=torch.bfloat16)
        norm_w = torch.ones((128,), dtype=torch.bfloat16)
        idx = torch.tensor([1, 3, -1, 5], dtype=torch.int32)

        captured = {}

        class FakeLib:
            def flash_qla_super_decode(self, params_ptr, stream):
                captured["p"] = flash_qla.FlashQlaSuperDecodeParams.from_buffer_copy(
                    params_ptr._obj
                )
                captured["stream"] = stream
                return FlashQlaStatus.SUCCESS

        with mock.patch.object(flash_ops, "load_library", return_value=FakeLib()):
            out = flash_qla.super_decode(
                qkvzba=qkvzba,
                conv_state=conv_state_cl,
                conv_weight=conv_w,
                conv_bias=conv_b,
                ssm_states=ssm_pool,
                a_log=a_log,
                dt_bias=dt_bias,
                norm_weight=norm_w,
                cache_indices=idx,
                stream=0x3333,
            )
            p = captured["p"]
            self.assertEqual(tuple(out.shape), (B, Hv, 128))
            self.assertEqual(p.q_ptr, qkvzba.data_ptr())
            self.assertEqual(p.q_row_stride_elems, qkvzba.shape[1])
            self.assertEqual(p.a_row_stride_elems, qkvzba.shape[1])
            self.assertEqual(p.conv_state_dim_stride_elems, 1)
            self.assertEqual(p.conv_state_tok_stride_elems, conv_dim)
            self.assertEqual(p.conv_width, 4)
            self.assertEqual(p.batch_size, B)
            self.assertEqual(p.num_query_heads, Hq)
            self.assertEqual(p.num_value_heads, Hv)
            self.assertEqual(captured["stream"], 0x3333)

            # Also verify channel-first conv_state [slots, conv_dim, 3] + mixed_qkvz/mixed_ba
            conv_state_cf = torch.zeros((8, conv_dim, 3), dtype=torch.bfloat16)
            mixed_qkvz = qkvzba[:, : conv_dim + Hv * 128].contiguous()
            mixed_ba = qkvzba[:, conv_dim + Hv * 128 :].contiguous()
            flash_qla.super_decode(
                mixed_qkvz=mixed_qkvz,
                mixed_ba=mixed_ba,
                conv_state=conv_state_cf,
                conv_weight=conv_w.squeeze(1),
                ssm_states=ssm_pool,
                a_log=a_log,
                dt_bias=dt_bias,
                cache_indices=idx,
                stream=0,
            )
            p2 = captured["p"]
            self.assertEqual(p2.conv_state_dim_stride_elems, 3)
            self.assertEqual(p2.conv_state_tok_stride_elems, 1)
            self.assertEqual(p2.norm_weight_ptr, None)


if __name__ == "__main__":
    unittest.main()
