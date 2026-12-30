# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Host-only unit tests for the unified `hcu_linear_attn` Python package and wheel packaging."""

from __future__ import annotations

import ctypes
import sys
import unittest
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import hcu_linear_attn  # noqa: E402
from hcu_linear_attn._c_api import (  # noqa: E402
    HCU_LA_ABI_VERSION,
    HCU_LA_CHUNK_SIZE,
    HcuLaBwdParams,
    HcuLaCkptMode,
    HcuLaFlags,
    HcuLaFwdParams,
    HcuLaGateFusion,
    HcuLaRecurrentParams,
    HcuLaStatus,
    HcuLaSuperDecodeFlags,
    HcuLaSuperDecodeParams,
    HcuLaTopology,
    HcuLaVariant,
    assert_abi_layout,
    set_library,
)


def _aligned_bf16_rows(torch_mod: Any, rows: int, cols: int) -> Any:
    """Allocate a 2D BF16 CPU tensor whose row 0 `data_ptr()` is guaranteed 16-byte aligned."""
    raw = torch_mod.zeros((rows + 1, cols + 8), dtype=torch_mod.bfloat16)
    mis = (int(raw.data_ptr()) & 15) // 2
    col_off = (8 - mis) % 8
    view = raw[:rows, col_off : col_off + cols]
    assert (int(view.data_ptr()) & 15) == 0
    return view


class FakeUnifiedLib:
    """In-process mock library capturing unified C11 calls without requiring a GPU."""

    def __init__(self) -> None:
        self.fwd_calls: List[HcuLaFwdParams] = []
        self.fwd_strided_calls: List[Tuple[HcuLaFwdParams, int, int, int, int]] = []
        self.bwd_calls: List[HcuLaBwdParams] = []
        self.rec_calls: List[Tuple[HcuLaRecurrentParams, int]] = []
        self.sdec_calls: List[Tuple[HcuLaSuperDecodeParams, int]] = []
        self.rmsnorm_bf16_calls: List[Tuple[Any, ...]] = []
        self.rmsnorm_fp8_calls: List[Tuple[Any, ...]] = []
        self.qk_l2norm_fwd_calls: List[Tuple[Any, ...]] = []
        self.qk_l2norm_bwd_calls: List[Tuple[Any, ...]] = []
        self.released: int = 0

    @staticmethod
    def _copy_struct(obj: Any) -> Any:
        dup = type(obj)()
        ctypes.memmove(ctypes.byref(dup), ctypes.byref(obj), ctypes.sizeof(obj))
        return dup

    def check_status(self, status: int, context: str = "") -> None:
        if int(status) != int(HcuLaStatus.SUCCESS):
            raise hcu_linear_attn.HcuLaError(int(status), f"HCU_LA_STATUS_{int(status)}", context=context)

    def fwd_params_init(self, params: Optional[HcuLaFwdParams] = None) -> HcuLaFwdParams:
        p = params if params is not None else HcuLaFwdParams()
        ctypes.memset(ctypes.byref(p), 0, ctypes.sizeof(p))
        p.struct_size = ctypes.sizeof(HcuLaFwdParams)
        p.abi_version = HCU_LA_ABI_VERSION
        p.variant = int(HcuLaVariant.GDN)
        p.ckpt_mode = int(HcuLaCkptMode.NONE_RECOMPUTE)
        p.topo.batch_size = 1
        p.topo.num_sequences = 1
        p.topo.head_dim_k = 128
        p.topo.head_dim_v = 128
        p.topo.householder_steps = 1
        p.fusion.l2norm_eps = 1e-6
        p.fusion.softplus_beta = 1.0
        p.fusion.softplus_threshold = 20.0
        return p

    def fwd_cp_cache_bytes(self, _params: HcuLaFwdParams) -> int:
        return 0

    def fwd_workspace_bytes(self, _params: HcuLaFwdParams) -> int:
        return 256

    def fwd_bind_workspace(self, params: HcuLaFwdParams, ws_ptr: int, ws_bytes: int) -> HcuLaStatus:
        params.workspace_ptr = ws_ptr
        params.workspace_bytes = ws_bytes
        return HcuLaStatus.SUCCESS

    def fwd_run(self, params: HcuLaFwdParams, _stream: int = 0) -> HcuLaStatus:
        self.fwd_calls.append(self._copy_struct(params))
        return HcuLaStatus.SUCCESS

    def fwd_strided_run(
        self, params: HcuLaFwdParams, q_rs: int, k_rs: int, v_rs: int, stream: int = 0
    ) -> HcuLaStatus:
        self.fwd_strided_calls.append((self._copy_struct(params), int(q_rs), int(k_rs), int(v_rs), int(stream)))
        return HcuLaStatus.SUCCESS

    def bwd_params_init(self, params: Optional[HcuLaBwdParams] = None) -> HcuLaBwdParams:
        p = params if params is not None else HcuLaBwdParams()
        ctypes.memset(ctypes.byref(p), 0, ctypes.sizeof(p))
        p.struct_size = ctypes.sizeof(HcuLaBwdParams)
        p.abi_version = HCU_LA_ABI_VERSION
        p.variant = int(HcuLaVariant.GDN)
        p.ckpt_mode = int(HcuLaCkptMode.NONE_RECOMPUTE)
        p.topo.batch_size = 1
        p.topo.num_sequences = 1
        p.topo.head_dim_k = 128
        p.topo.head_dim_v = 128
        p.topo.householder_steps = 1
        p.fusion.l2norm_eps = 1e-6
        return p

    def bwd_workspace_bytes(self, _params: HcuLaBwdParams) -> int:
        return 512

    def bwd_bind_workspace(self, params: HcuLaBwdParams, ws_ptr: int, ws_bytes: int) -> HcuLaStatus:
        params.workspace_ptr = ws_ptr
        params.workspace_bytes = ws_bytes
        return HcuLaStatus.SUCCESS

    def bwd_run(self, params: HcuLaBwdParams, _stream: int = 0) -> HcuLaStatus:
        self.bwd_calls.append(self._copy_struct(params))
        return HcuLaStatus.SUCCESS

    def recurrent_params_init(self, params: Optional[HcuLaRecurrentParams] = None) -> HcuLaRecurrentParams:
        p = params if params is not None else HcuLaRecurrentParams()
        ctypes.memset(ctypes.byref(p), 0, ctypes.sizeof(p))
        p.struct_size = ctypes.sizeof(HcuLaRecurrentParams)
        p.abi_version = HCU_LA_ABI_VERSION
        p.variant = int(HcuLaVariant.GDN)
        p.batch_size = 1
        p.query_tokens_per_seq = 1
        p.head_dim_k = 128
        p.head_dim_v = 128
        p.householder_steps = 1
        p.commit_final_to_pool = 1
        p.fusion.l2norm_eps = 1e-6
        p.fusion.softplus_beta = 1.0
        p.fusion.softplus_threshold = 20.0
        return p

    def recurrent_run(self, params: HcuLaRecurrentParams, stream: int = 0) -> HcuLaStatus:
        self.rec_calls.append((self._copy_struct(params), int(stream)))
        return HcuLaStatus.SUCCESS

    def super_decode_params_init(
        self, params: Optional[HcuLaSuperDecodeParams] = None
    ) -> HcuLaSuperDecodeParams:
        p = params if params is not None else HcuLaSuperDecodeParams()
        ctypes.memset(ctypes.byref(p), 0, ctypes.sizeof(p))
        p.struct_size = ctypes.sizeof(HcuLaSuperDecodeParams)
        p.abi_version = HCU_LA_ABI_VERSION
        p.variant = int(HcuLaVariant.GDN)
        p.conv_width = 4
        p.l2norm_eps = 1e-6
        p.rms_eps = 1e-6
        return p

    def super_decode_run(self, params: HcuLaSuperDecodeParams, stream: int = 0) -> HcuLaStatus:
        self.sdec_calls.append((self._copy_struct(params), int(stream)))
        return HcuLaStatus.SUCCESS

    def rmsnorm_gated_bf16(self, *args: Any) -> HcuLaStatus:
        self.rmsnorm_bf16_calls.append(args)
        return HcuLaStatus.SUCCESS

    def rmsnorm_gated_quant_fp8(self, *args: Any) -> HcuLaStatus:
        self.rmsnorm_fp8_calls.append(args)
        return HcuLaStatus.SUCCESS

    def qk_l2norm_fwd(self, *args: Any) -> HcuLaStatus:
        self.qk_l2norm_fwd_calls.append(args)
        return HcuLaStatus.SUCCESS

    def qk_l2norm_bwd(self, *args: Any) -> HcuLaStatus:
        self.qk_l2norm_bwd_calls.append(args)
        return HcuLaStatus.SUCCESS

    def prepare_varlen_chunk_offsets(
        self, host_cu_seqlens: Sequence[int], _num_tokens: int, chunk_size: int = HCU_LA_CHUNK_SIZE
    ) -> Tuple[Tuple[int, ...], int]:
        offsets = [0]
        for a, b in zip(host_cu_seqlens, host_cu_seqlens[1:]):
            offsets.append(offsets[-1] + (int(b) - int(a) + chunk_size - 1) // chunk_size)
        return tuple(offsets), offsets[-1]

    def release_caches(self) -> None:
        self.released += 1


class TestUnifiedPythonWrapperContracts(unittest.TestCase):
    def test_c_abi_struct_sizes_and_offsets(self) -> None:
        assert_abi_layout()
        self.assertEqual(ctypes.sizeof(HcuLaTopology), 112)
        self.assertEqual(ctypes.sizeof(HcuLaGateFusion), 80)
        self.assertEqual(ctypes.sizeof(HcuLaFwdParams), 344)
        self.assertEqual(ctypes.sizeof(HcuLaBwdParams), 424)
        self.assertEqual(ctypes.sizeof(HcuLaRecurrentParams), 288)
        self.assertEqual(ctypes.sizeof(HcuLaSuperDecodeParams), 280)
        self.assertEqual(HcuLaSuperDecodeParams.q_ptr.offset, 16)
        self.assertEqual(HcuLaSuperDecodeParams.out_ptr.offset, 128)
        self.assertEqual(HcuLaSuperDecodeParams.q_row_stride_elems.offset, 136)
        self.assertEqual(HcuLaSuperDecodeParams.batch_size.offset, 240)
        self.assertEqual(HcuLaSuperDecodeParams.reserved0.offset, 276)

    def test_status_codes_and_unified_exports(self) -> None:
        self.assertEqual(HcuLaStatus.SUCCESS, 0)
        self.assertEqual(HcuLaStatus.INVALID_VALUE, 1)
        self.assertEqual(HcuLaStatus.UNSUPPORTED, 2)
        self.assertEqual(HcuLaStatus.HIP_ERROR, 4)
        for name in (
            "HCU_LA_ABI_VERSION",
            "HCU_LA_CHUNK_SIZE",
            "HCU_LA_MAX_VERIFY_TOKENS",
            "HcuLaFwdParams",
            "HcuLaBwdParams",
            "HcuLaRecurrentParams",
            "HcuLaSuperDecodeParams",
            "HcuLaSuperDecodeFlags",
            "get_library_path",
            "get_include_dir",
            "get_build_info",
            "load_library",
            "get_library",
            "set_library",
            "release_caches",
        ):
            self.assertTrue(hasattr(hcu_linear_attn, name), f"missing base export: {name}")

        try:
            import torch as _torch  # noqa: F401
        except ImportError:
            has_torch = False
        else:
            has_torch = True
        if has_torch:
            for name in (
                "HybridLinearAttnAdapter",
                "MambaPool",
                "chunk_gated_delta_rule",
                "chunk_kda",
                "fused_recurrent_gated_delta_rule",
                "fused_recurrent_kda",
                "extend",
                "decode",
                "target_verify",
                "super_decode",
                "rmsnorm_gated",
                "rmsnorm_gated_quant_fp8",
                "qk_l2norm_fwd",
                "qk_l2norm_bwd",
            ):
                self.assertTrue(hasattr(hcu_linear_attn, name), f"missing torch export: {name}")

    def test_include_and_packaging_files_exist(self) -> None:
        self.assertTrue((hcu_linear_attn.get_include_dir() / "hcu_la_c_api.h").is_file())
        inc_entries = [p.name for p in sorted((REPO_ROOT / "include").iterdir()) if not p.name.startswith(".")]
        py_pkgs = [
            p.name
            for p in sorted((REPO_ROOT / "python").iterdir())
            if p.is_dir() and not p.name.startswith((".", "_")) and not p.name.endswith(".egg-info")
        ]
        self.assertEqual(inc_entries, ["hcu_la_c_api.h"])
        self.assertEqual(py_pkgs, ["hcu_linear_attn"])
        self.assertTrue((REPO_ROOT / "pyproject.toml").is_file())
        self.assertTrue((REPO_ROOT / "setup.py").is_file())
        cmake_text = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        setup_text = (REPO_ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn("/opt/dtk", cmake_text)
        self.assertIn("/opt/dtk", setup_text)
        self.assertIn('name="hcu-linear-attention"', setup_text)

    def test_wheel_version_resolution_and_tag_guard(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("_hcu_la_setup", REPO_ROOT / "setup.py")
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        self.assertEqual(mod.BASE_VERSION, hcu_linear_attn._DEFAULT_VERSION)
        self.assertEqual(mod.resolve_package_version("0.1.0", {}), "0.1.0")
        self.assertEqual(
            mod.resolve_package_version("0.1.0", {"HCU_LA_LOCAL_VERSION": "rocm7.gfx938"}),
            "0.1.0+rocm7.gfx938",
        )
        self.assertEqual(
            mod.resolve_package_version(
                "0.1.0",
                {"HCU_LA_VERSION": "v0.2.0", "HCU_LA_LOCAL_VERSION": "rocm7.gfx936", "HCU_LA_EXPECT_TAG": "v0.2.0"},
            ),
            "0.2.0+rocm7.gfx936",
        )
        self.assertEqual(
            mod.resolve_package_version(
                "0.1.0",
                {"HCU_LA_VERSION": "0.2.0rc1", "HCU_LA_LOCAL_VERSION": "rocm7.gfx938", "HCU_LA_EXPECT_TAG": "v0.2.0rc1"},
            ),
            "0.2.0rc1+rocm7.gfx938",
        )
        self.assertEqual(
            mod.resolve_package_version(
                "0.1.0",
                {"HCU_LA_VERSION": "0.2.0.dev20261228", "HCU_LA_LOCAL_VERSION": "rocm7.gfx938.g9e1564d"},
            ),
            "0.2.0.dev20261228+rocm7.gfx938.g9e1564d",
        )
        with self.assertRaises(ValueError):
            mod.resolve_package_version("0.1.0", {"HCU_LA_VERSION": "v0.2.0", "HCU_LA_EXPECT_TAG": "v0.3.0"})
        with self.assertRaises(ValueError):
            mod.resolve_package_version("0.1.0", {"HCU_LA_VERSION": "not-a-version"})
        with self.assertRaises(ValueError):
            mod.resolve_package_version("0.1.0", {"HCU_LA_LOCAL_VERSION": "rocm7_bad-char"})
        with self.assertRaises(ValueError):
            mod.resolve_package_version(
                "0.1.0", {"HCU_LA_VERSION": "0.2.0+rocm7", "HCU_LA_LOCAL_VERSION": "gfx938"}
            )

        parsed = mod.parse_prebuilt_libs("gfx938=/tmp/a.so,936=/tmp/b.so")
        self.assertEqual(set(parsed.keys()), {"gfx938", "gfx936"})
        with self.assertRaises(ValueError):
            mod.parse_prebuilt_libs("gfx900=/tmp/bad.so")
        with self.assertRaises(ValueError):
            mod.parse_prebuilt_libs("gfx938=/tmp/a.so,938=/tmp/b.so")

    def test_multi_arch_library_discovery(self) -> None:
        import os
        import tempfile
        from unittest.mock import patch

        from hcu_linear_attn import _c_api

        with tempfile.TemporaryDirectory() as tmp:
            pkg_root = Path(tmp) / "hcu_linear_attn"
            lib938 = pkg_root / "lib" / "gfx938" / "libhcu_linear_attn.so"
            lib936 = pkg_root / "lib" / "gfx936" / "libhcu_linear_attn.so"
            lib938.parent.mkdir(parents=True)
            lib936.parent.mkdir(parents=True)
            lib938.write_bytes(b"938")
            lib936.write_bytes(b"936")
            fake_file = pkg_root / "_c_api.py"
            fake_file.write_text("", encoding="utf-8")

            with patch.object(_c_api, "__file__", str(fake_file)):
                with patch.dict(os.environ, {"HCU_LA_ARCH": "gfx936"}, clear=False):
                    os.environ.pop("HCU_LA_LIB_PATH", None)
                    self.assertEqual(Path(_c_api.discover_library_path()), lib936.resolve())
                with patch.dict(os.environ, {"HCU_LA_ARCH": "938"}, clear=False):
                    os.environ.pop("HCU_LA_LIB_PATH", None)
                    self.assertEqual(Path(_c_api.discover_library_path()), lib938.resolve())
                with patch.dict(os.environ, {"HCU_LA_ARCH": "gfx900"}, clear=False):
                    os.environ.pop("HCU_LA_LIB_PATH", None)
                    with self.assertRaises(FileNotFoundError):
                        _c_api.discover_library_path()
                with patch.object(_c_api, "_detect_hcu_arch", return_value=None):
                    with patch.dict(os.environ, {}, clear=False):
                        os.environ.pop("HCU_LA_LIB_PATH", None)
                        os.environ.pop("HCU_LA_ARCH", None)
                        self.assertEqual(Path(_c_api.discover_library_path()), lib938.resolve())

    def test_super_decode_wrapper_contracts(self) -> None:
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
        pool = hcu_linear_attn.MambaPool.allocate(
            num_slots=8, num_value_heads=Hv, dtype=torch.bfloat16, state_v_first=True
        )
        a_log = torch.zeros((Hv,), dtype=torch.float32)
        dt_bias = torch.zeros((Hv,), dtype=torch.bfloat16)
        norm_w = torch.ones((128,), dtype=torch.bfloat16)
        idx = torch.tensor([1, 3, -1, 5], dtype=torch.int32)

        fake = FakeUnifiedLib()
        prev = set_library(fake)
        try:
            out = hcu_linear_attn.super_decode(
                qkvzba=qkvzba,
                conv_state=conv_state_cl,
                conv_weight=conv_w,
                conv_bias=conv_b,
                ssm_states=pool,
                a_log=a_log,
                dt_bias=dt_bias,
                norm_weight=norm_w,
                cache_indices=idx,
                stream=0x3333,
            )
            p, stream = fake.sdec_calls[-1]
            self.assertEqual(tuple(out.shape), (B, Hv, 128))
            self.assertEqual(p.variant, int(HcuLaVariant.GDN))
            self.assertEqual(p.q_ptr, qkvzba.data_ptr())
            self.assertEqual(p.q_row_stride_elems, qkvzba.shape[1])
            self.assertEqual(p.a_row_stride_elems, qkvzba.shape[1])
            self.assertEqual(p.conv_state_dim_stride_elems, 1)
            self.assertEqual(p.conv_state_tok_stride_elems, conv_dim)
            self.assertEqual(p.conv_width, 4)
            self.assertEqual(p.batch_size, B)
            self.assertEqual(p.num_query_heads, Hq)
            self.assertEqual(p.num_value_heads, Hv)
            self.assertEqual(stream, 0x3333)
            self.assertTrue(bool(p.flags & int(HcuLaSuperDecodeFlags.SSM_IS_BF16)))
            self.assertTrue(bool(p.flags & int(HcuLaSuperDecodeFlags.NORM_W_SHARED)))
            self.assertTrue(bool(p.flags & int(HcuLaSuperDecodeFlags.IDX_IS_I32)))

            # Channel-first conv_state [slots, conv_dim, 3] + mixed_qkvz/mixed_ba via HybridLinearAttnAdapter
            conv_state_cf = torch.zeros((8, conv_dim, 3), dtype=torch.bfloat16)
            mixed_qkvz = qkvzba[:, : conv_dim + Hv * 128].contiguous()
            mixed_ba = qkvzba[:, conv_dim + Hv * 128 :].contiguous()
            adapter = hcu_linear_attn.HybridLinearAttnAdapter("gdn", state_v_first=True)
            adapter.super_decode(
                mixed_qkvz=mixed_qkvz,
                mixed_ba=mixed_ba,
                conv_state=conv_state_cf,
                conv_weight=conv_w.squeeze(1),
                ssm_states=pool,
                A_log=a_log,
                dt_bias=dt_bias,
                cache_indices=idx.to(torch.int64),
                stream=0,
            )
            p2, _ = fake.sdec_calls[-1]
            self.assertEqual(p2.conv_state_dim_stride_elems, 3)
            self.assertEqual(p2.conv_state_tok_stride_elems, 1)
            self.assertEqual(p2.norm_weight_ptr, None)
            self.assertFalse(bool(p2.flags & int(HcuLaSuperDecodeFlags.IDX_IS_I32)))

            # SKIP_CONV when conv_state is None
            adapter.super_decode(
                qkvzba=qkvzba,
                ssm_states=pool.ssm_states,
                a_log=a_log,
                dt_bias=dt_bias,
                stream=0,
            )
            p3, _ = fake.sdec_calls[-1]
            self.assertTrue(bool(p3.flags & int(HcuLaSuperDecodeFlags.SKIP_CONV)))

            # KDA 4-in-1 SuperDecode contract: channel-wise a [B, Hv*128] & dt_bias [Hv*128]
            qkvzba_kda = torch.zeros((B, conv_dim + Hv * 128 + Hv + Hv * 128), dtype=torch.bfloat16)
            dt_bias_kda = torch.zeros((Hv, 128), dtype=torch.bfloat16)
            adapter_kda = hcu_linear_attn.HybridLinearAttnAdapter("kda", state_v_first=True)
            out_kda = adapter_kda.super_decode(
                qkvzba=qkvzba_kda,
                conv_state=conv_state_cf,
                conv_weight=conv_w.squeeze(1),
                conv_bias=conv_b,
                ssm_states=pool,
                a_log=a_log,
                dt_bias=dt_bias_kda,
                norm_weight=norm_w,
                cache_indices=idx,
                stream=0x4444,
            )
            pk, sk = fake.sdec_calls[-1]
            self.assertEqual(tuple(out_kda.shape), (B, Hv, 128))
            self.assertEqual(pk.variant, int(HcuLaVariant.KDA))
            self.assertEqual(pk.a_row_stride_elems, qkvzba_kda.shape[1])
            self.assertEqual(sk, 0x4444)
            with self.assertRaises(ValueError):
                adapter_kda.super_decode(
                    qkvzba=qkvzba_kda,
                    ssm_states=pool,
                    a_log=a_log,
                    dt_bias=dt_bias,
                )

            # Reject K-first MambaPool
            kfirst_pool = hcu_linear_attn.MambaPool.allocate(
                num_slots=4, num_value_heads=Hv, dtype=torch.bfloat16, state_v_first=False
            )
            with self.assertRaises(ValueError):
                hcu_linear_attn.super_decode(qkvzba=qkvzba, ssm_states=kfirst_pool, a_log=a_log, dt_bias=dt_bias)

            # Reject mismatched explicit num_q_heads across packed and split inputs
            with self.assertRaises(ValueError):
                hcu_linear_attn.super_decode(
                    qkvzba=qkvzba, ssm_states=pool, a_log=a_log, dt_bias=dt_bias, num_q_heads=Hq // 2
                )
            with self.assertRaises(ValueError):
                hcu_linear_attn.super_decode(
                    mixed_qkvz=mixed_qkvz,
                    mixed_ba=mixed_ba,
                    ssm_states=pool,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    num_q_heads=Hq // 2,
                )
            mixed_qkv_only = qkvzba[:, :conv_dim].contiguous()
            with self.assertRaises(ValueError):
                hcu_linear_attn.super_decode(
                    mixed_qkv=mixed_qkv_only,
                    mixed_ba=mixed_ba,
                    ssm_states=pool,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    num_q_heads=Hq // 2,
                )
            with self.assertRaises(ValueError):
                hcu_linear_attn.super_decode(
                    mixed_qkvz=mixed_qkvz,
                    mixed_ba=torch.zeros((B, 2 * Hv + 2), dtype=torch.bfloat16),
                    ssm_states=pool,
                    a_log=a_log,
                    dt_bias=dt_bias,
                )
            with self.assertRaises(ValueError):
                hcu_linear_attn.super_decode(
                    qkvzba=qkvzba,
                    ssm_states=pool,
                    a_log=torch.zeros((Hv - 1,), dtype=torch.float32),
                    dt_bias=dt_bias,
                )
            with self.assertRaises(ValueError):
                hcu_linear_attn.super_decode(
                    qkvzba=qkvzba,
                    ssm_states=pool,
                    a_log=a_log,
                    dt_bias=torch.zeros((Hv + 1,), dtype=torch.float32),
                )
            with self.assertRaises(ValueError):
                hcu_linear_attn.super_decode(
                    qkvzba=qkvzba,
                    conv_state=conv_state_cl,
                    conv_weight=conv_w,
                    conv_bias=torch.zeros((conv_dim - 1,), dtype=torch.bfloat16),
                    ssm_states=pool,
                    a_log=a_log,
                    dt_bias=dt_bias,
                )
        finally:
            set_library(prev)

    def test_rmsnorm_gated_fp8_and_qk_l2norm_wrapper_contracts(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed on host")

        M, Hv, Hq = 16, 32, 8
        x = torch.zeros((M, Hv, 128), dtype=torch.bfloat16)
        z = torch.zeros((M, Hv, 128), dtype=torch.bfloat16)
        w_shared = torch.ones((128,), dtype=torch.bfloat16)
        w_full_f32 = torch.ones((Hv, 128), dtype=torch.float32)

        fake = FakeUnifiedLib()
        prev = set_library(fake)
        try:
            y = hcu_linear_attn.rmsnorm_gated(x, w_shared, z, eps=1e-6, norm_before_gate=True, stream=0x1111)
            self.assertEqual(tuple(y.shape), (M, Hv, 128))
            a = fake.rmsnorm_bf16_calls[-1]
            self.assertEqual(a[0], x.data_ptr())
            self.assertEqual(a[1], z.data_ptr())
            self.assertEqual(a[2], w_shared.data_ptr())
            self.assertEqual(a[3], y.data_ptr())
            self.assertEqual(a[4], M)
            self.assertEqual(a[5], Hv)
            self.assertEqual(a[6], 128)
            self.assertEqual(a[7], 0)
            self.assertEqual(a[8], 1)
            self.assertEqual(a[9], 1)
            self.assertEqual(a[14], 0x1111)

            y2 = hcu_linear_attn.rmsnorm_gated(x, w_full_f32, None, norm_before_gate=False, stream=0)
            a2 = fake.rmsnorm_bf16_calls[-1]
            self.assertEqual(a2[1], 0)
            self.assertEqual(a2[7], 1)
            self.assertEqual(a2[8], 0)
            self.assertEqual(a2[9], 0)
            self.assertEqual(tuple(y2.shape), (M, Hv, 128))

            if hasattr(torch, "float8_e4m3fn"):
                xq, xs = hcu_linear_attn.rmsnorm_gated_quant_fp8(
                    x, w_shared, z, fp8_dtype=torch.float8_e4m3fn, fp8_max=448.0, min_scale=1e-12, stream=0x2222
                )
                self.assertEqual(tuple(xq.shape), (M, Hv * 128))
                self.assertEqual(tuple(xs.shape), (M, 1))
                f = fake.rmsnorm_fp8_calls[-1]
                self.assertEqual(f[11], 0)
                self.assertAlmostEqual(f[13], 448.0, places=5)
                self.assertEqual(f[18], 0x2222)

            if hasattr(torch, "float8_e4m3fnuz"):
                xq2, _ = hcu_linear_attn.rmsnorm_gated_quant_fp8(
                    x, w_shared, z, fp8_dtype=torch.float8_e4m3fnuz, fp8_max=224.0, stream=0
                )
                self.assertEqual(xq2.dtype, torch.float8_e4m3fnuz)
                self.assertEqual(fake.rmsnorm_fp8_calls[-1][11], 1)

            q = torch.zeros((M, Hq, 128), dtype=torch.bfloat16)
            k = torch.zeros((M, Hq, 128), dtype=torch.bfloat16)
            qn, kn, qr, kr = hcu_linear_attn.qk_l2norm_fwd(q, k, output_rstd=True, stream=0x4444)
            self.assertEqual(tuple(qn.shape), (M, Hq, 128))
            self.assertEqual(tuple(qr.shape), (M, Hq))
            dq, dk = hcu_linear_attn.qk_l2norm_bwd(qn, kn, qr, kr, qn, kn, stream=0x5555)
            self.assertEqual(tuple(dq.shape), (M, Hq, 128))
            self.assertEqual(tuple(dk.shape), (M, Hq, 128))

            # Reject mismatched rstd or upstream gradient shapes in qk_l2norm_bwd
            with self.assertRaises(ValueError):
                hcu_linear_attn.qk_l2norm_bwd(
                    qn, kn, torch.zeros((M, Hq - 1), dtype=torch.float32), kr, qn, kn
                )
            with self.assertRaises(ValueError):
                hcu_linear_attn.qk_l2norm_bwd(
                    qn, kn, qr, torch.zeros((M - 1, Hq), dtype=torch.float32), qn, kn
                )
            with self.assertRaises(ValueError):
                hcu_linear_attn.qk_l2norm_bwd(
                    qn, kn, qr, kr, torch.zeros((M, Hq, 64), dtype=torch.bfloat16), kn
                )
            with self.assertRaises(ValueError):
                hcu_linear_attn.qk_l2norm_bwd(
                    qn, kn, qr, kr, qn, torch.zeros((M - 1, Hq, 128), dtype=torch.bfloat16)
                )

            hcu_linear_attn.release_caches()
            self.assertEqual(fake.released, 1)
        finally:
            set_library(prev)

    def test_strided_gdn_prefill_and_fused_recurrent_routing(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed on host")

        T, Hq, Hv = 64, 4, 8
        qkv_dim = 2 * Hq * 128 + Hv * 128
        mixed_qkv = _aligned_bf16_rows(torch, T, qkv_dim)
        q = mixed_qkv[:, : Hq * 128].view(1, T, Hq, 128)
        k = mixed_qkv[:, Hq * 128 : 2 * Hq * 128].view(1, T, Hq, 128)
        v = mixed_qkv[:, 2 * Hq * 128 :].view(1, T, Hv, 128)
        g = torch.zeros((1, T, Hv), dtype=torch.float32)
        beta = torch.zeros((1, T, Hv), dtype=torch.float32)
        cu = torch.tensor([0, T], dtype=torch.int64)
        pool = hcu_linear_attn.MambaPool.allocate(4, Hv, dtype=torch.bfloat16, state_v_first=True)
        slots = torch.tensor([2], dtype=torch.int32)

        fake = FakeUnifiedLib()
        prev = set_library(fake)
        try:
            o_ext = hcu_linear_attn.extend(
                q.squeeze(0),
                k.squeeze(0),
                v.squeeze(0),
                g.squeeze(0),
                beta.squeeze(0),
                ssm_states=pool,
                cache_indices=slots,
                cu_seqlens=cu,
                host_cu_seqlens=[0, T],
                variant="gdn",
                use_qk_l2norm=True,
            )
            self.assertEqual(tuple(o_ext.shape), (T, Hv, 128))
            self.assertEqual(len(fake.fwd_strided_calls), 1)
            sp, q_rs, k_rs, v_rs, _ = fake.fwd_strided_calls[-1]
            self.assertEqual(sp.q_ptr, q.data_ptr())
            self.assertEqual(sp.k_ptr, k.data_ptr())
            self.assertEqual(sp.v_ptr, v.data_ptr())
            expected_rs = int(mixed_qkv.stride(0))
            self.assertEqual((q_rs, k_rs, v_rs), (expected_rs, expected_rs, expected_rs))
            self.assertTrue(bool(sp.flags & int(HcuLaFlags.PAGED_INIT_STATE)))
            self.assertTrue(bool(sp.flags & int(HcuLaFlags.PAGED_FINAL_STATE)))

            # fused_recurrent_gated_delta_rule: T=1 no_grad -> recurrent_run; T>1 -> fwd_run
            q1 = torch.zeros((2, 1, Hq, 128), dtype=torch.bfloat16)
            k1 = torch.zeros((2, 1, Hq, 128), dtype=torch.bfloat16)
            v1 = torch.zeros((2, 1, Hv, 128), dtype=torch.bfloat16)
            g1 = torch.zeros((2, 1, Hv), dtype=torch.float32)
            b1 = torch.zeros((2, 1, Hv), dtype=torch.float32)
            h0 = torch.zeros((2, Hv, 128, 128), dtype=torch.float32)
            o_rec, ht_rec = hcu_linear_attn.fused_recurrent_gated_delta_rule(
                q1, k1, v1, g1, b1, initial_state=h0, inplace_final_state=True
            )
            self.assertEqual(tuple(o_rec.shape), (2, 1, Hv, 128))
            self.assertIs(ht_rec, h0)
            self.assertEqual(len(fake.rec_calls), 1)

            # fused_recurrent_kda: T=4 no_grad -> recurrent_run; T=32 -> chunk fwd_run
            qk4 = torch.zeros((2, 4, Hq, 128), dtype=torch.bfloat16)
            vk4 = torch.zeros((2, 4, Hv, 128), dtype=torch.bfloat16)
            gk4 = torch.zeros((2, 4, Hv, 128), dtype=torch.float32)
            bk4 = torch.zeros((2, 4, Hv), dtype=torch.bfloat16)
            o_k4, ht_k4 = hcu_linear_attn.fused_recurrent_kda(qk4, qk4, vk4, gk4, bk4)
            self.assertEqual(tuple(o_k4.shape), (2, 4, Hv, 128))
            self.assertIsNotNone(ht_k4)
            self.assertEqual(len(fake.rec_calls), 2)

            qk32 = torch.zeros((1, 32, Hq, 128), dtype=torch.bfloat16)
            vk32 = torch.zeros((1, 32, Hv, 128), dtype=torch.bfloat16)
            gk32 = torch.zeros((1, 32, Hv, 128), dtype=torch.float32)
            bk32 = torch.zeros((1, 32, Hv), dtype=torch.bfloat16)
            hcu_linear_attn.fused_recurrent_kda(qk32, qk32, vk32, gk32, bk32)
            self.assertEqual(len(fake.fwd_calls), 1)
        finally:
            set_library(prev)


if __name__ == "__main__":
    unittest.main()
