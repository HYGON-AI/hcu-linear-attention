# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only C11 ctypes ABI, host validator, FakeTensor, and mock-dispatch tests.

Runs 100% on CPU with ZERO GPU access (safe even when no HCU/GPU is present).
"""
from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path
from typing import List, Optional

try:
    import pytest
except ImportError:
    import contextlib as _contextlib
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

        @staticmethod
        @_contextlib.contextmanager
        def raises(exc_type):
            try:
                yield
            except exc_type:
                return
            raise AssertionError(f"Expected {exc_type}")

    pytest = _PytestShim()  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from hcu_linear_attn._c_api import (
    ALL_VALID_FLAGS,
    HCU_LA_ABI_VERSION,
    HCU_LA_CHUNK_SIZE,
    HCU_LA_MAX_VERIFY_TOKENS,
    HcuLaBwdParams,
    HcuLaCkptMode,
    HcuLaError,
    HcuLaFlags,
    HcuLaFwdParams,
    HcuLaGateFusion,
    HcuLaRecurrentParams,
    HcuLaStatus,
    HcuLaTopology,
    HcuLaVariant,
    assert_abi_layout,
    current_hip_stream,
    discover_library_path,
    load_library,
    resolve_ckpt_mode,
    resolve_variant,
    set_library,
)

try:
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# Helpers: optional host-stub / shared-library discovery + pure-Python mock lib
# ---------------------------------------------------------------------------


def _try_load_native_lib():
    try:
        path = discover_library_path()
    except FileNotFoundError:
        return None
    try:
        return load_library(path)
    except OSError:
        return None


class RecordingMockLibrary:
    """In-process mock implementing `HcuLaLibrary` interface to verify Python->C11 marshalling on CPU."""

    def __init__(self, *, native_validator=None, force_fwd_ws: Optional[int] = None, force_bwd_ws: Optional[int] = None):
        self.native = native_validator
        self.force_fwd_ws = force_fwd_ws
        self.force_bwd_ws = force_bwd_ws
        self.fwd_calls: List[HcuLaFwdParams] = []
        self.bwd_calls: List[HcuLaBwdParams] = []
        self.rec_calls: List[HcuLaRecurrentParams] = []
        self.streams: List[int] = []

    def _clone(self, struct_obj):
        copy_obj = type(struct_obj)()
        ctypes.memmove(ctypes.byref(copy_obj), ctypes.byref(struct_obj), ctypes.sizeof(struct_obj))
        return copy_obj

    def status_string(self, status: int) -> str:
        if self.native is not None:
            return self.native.status_string(status)
        return f"HCU_LA_STATUS_{status}"

    def check_status(self, status: int, context: str = "") -> None:
        if int(status) != int(HcuLaStatus.SUCCESS):
            raise HcuLaError(int(status), self.status_string(int(status)), context=context)

    def fwd_params_init(self, params: Optional[HcuLaFwdParams] = None) -> HcuLaFwdParams:
        if self.native is not None:
            return self.native.fwd_params_init(params)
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

    def fwd_cp_cache_bytes(self, params: HcuLaFwdParams) -> int:
        if self.native is not None:
            return self.native.fwd_cp_cache_bytes(params)
        if (params.flags & int(HcuLaFlags.AUTO_CP)) == 0 or params.topo.num_tokens <= 0:
            return 0
        return 192 * params.topo.num_value_heads * params.topo.head_dim_k * params.topo.head_dim_v * 4

    def fwd_workspace_bytes(self, params: HcuLaFwdParams) -> int:
        if self.force_fwd_ws is not None:
            return self.force_fwd_ws
        if self.native is not None:
            return self.native.fwd_workspace_bytes(params)
        if params.variant in (int(HcuLaVariant.GDN), int(HcuLaVariant.GDP)) and params.ckpt_mode == 0:
            return 4096
        if (params.flags & int(HcuLaFlags.USE_QK_L2NORM)) != 0:
            return 4096
        return 0

    def fwd_bind_workspace(self, params: HcuLaFwdParams, workspace_ptr: int, workspace_bytes: int) -> HcuLaStatus:
        req = self.fwd_workspace_bytes(params)
        if req > 0 and (workspace_ptr == 0 or workspace_bytes < req):
            return HcuLaStatus.INVALID_VALUE
        params.workspace_ptr = workspace_ptr
        params.workspace_bytes = workspace_bytes
        return HcuLaStatus.SUCCESS

    def fwd_run(self, params: HcuLaFwdParams, stream: int = 0) -> HcuLaStatus:
        if self.native is not None:
            st = self.native.fwd_validate(params)
            if st != HcuLaStatus.SUCCESS:
                return st
        self.fwd_calls.append(self._clone(params))
        self.streams.append(int(stream))
        return HcuLaStatus.SUCCESS

    def bwd_params_init(self, params: Optional[HcuLaBwdParams] = None) -> HcuLaBwdParams:
        if self.native is not None:
            return self.native.bwd_params_init(params)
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
        p.fusion.softplus_beta = 1.0
        p.fusion.softplus_threshold = 20.0
        return p

    def bwd_workspace_bytes(self, params: HcuLaBwdParams) -> int:
        if self.force_bwd_ws is not None:
            return self.force_bwd_ws
        if self.native is not None:
            return self.native.bwd_workspace_bytes(params)
        return 8192

    def bwd_bind_workspace(self, params: HcuLaBwdParams, workspace_ptr: int, workspace_bytes: int) -> HcuLaStatus:
        req = self.bwd_workspace_bytes(params)
        if req > 0 and (workspace_ptr == 0 or workspace_bytes < req):
            return HcuLaStatus.INVALID_VALUE
        params.workspace_ptr = workspace_ptr
        params.workspace_bytes = workspace_bytes
        return HcuLaStatus.SUCCESS

    def bwd_run(self, params: HcuLaBwdParams, stream: int = 0) -> HcuLaStatus:
        if self.native is not None:
            st = self.native.bwd_validate(params)
            if st != HcuLaStatus.SUCCESS:
                return st
        self.bwd_calls.append(self._clone(params))
        self.streams.append(int(stream))
        return HcuLaStatus.SUCCESS

    def recurrent_params_init(self, params: Optional[HcuLaRecurrentParams] = None) -> HcuLaRecurrentParams:
        if self.native is not None:
            return self.native.recurrent_params_init(params)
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
        if self.native is not None:
            st = self.native.recurrent_validate(params)
            if st != HcuLaStatus.SUCCESS:
                return st
        self.rec_calls.append(self._clone(params))
        self.streams.append(int(stream))
        return HcuLaStatus.SUCCESS

    def prepare_varlen_chunk_offsets(self, host_cu_seqlens, num_tokens: int, chunk_size: int = HCU_LA_CHUNK_SIZE):
        if self.native is not None:
            return self.native.prepare_varlen_chunk_offsets(host_cu_seqlens, num_tokens, chunk_size)
        offsets = [0]
        acc = 0
        for s in range(len(host_cu_seqlens) - 1):
            length = int(host_cu_seqlens[s + 1]) - int(host_cu_seqlens[s])
            acc += (length + chunk_size - 1) // chunk_size
            offsets.append(acc)
        return tuple(offsets), acc


# ---------------------------------------------------------------------------
# 1. Pure ctypes ABI Layout & Enum Tests (ZERO Torch dependency)
# ---------------------------------------------------------------------------


def test_ctypes_struct_sizes_and_offsets():
    assert_abi_layout()
    assert ctypes.sizeof(HcuLaTopology) == 112
    assert ctypes.sizeof(HcuLaGateFusion) == 80
    assert ctypes.sizeof(HcuLaFwdParams) == 344
    assert ctypes.sizeof(HcuLaBwdParams) == 424
    assert ctypes.sizeof(HcuLaRecurrentParams) == 288
    assert HcuLaFwdParams.write_w_ptr.offset == 256
    assert HcuLaBwdParams.write_w_ptr.offset == 256
    assert HcuLaBwdParams.dw_ptr.offset == 368
    assert HcuLaRecurrentParams.write_w_ptr.offset == 248
    assert HCU_LA_ABI_VERSION == 1
    assert HCU_LA_CHUNK_SIZE == 32
    assert HCU_LA_MAX_VERIFY_TOKENS == 16


def test_enums_flags_and_resolvers():
    assert int(HcuLaStatus.SUCCESS) == 0
    assert int(HcuLaStatus.INVALID_VALUE) == 1
    assert int(HcuLaStatus.UNSUPPORTED) == 2
    assert int(HcuLaStatus.HIP_ERROR) == 4

    assert [int(v) for v in (HcuLaVariant.INVALID, HcuLaVariant.GDN, HcuLaVariant.KDA, HcuLaVariant.MAMBA2, HcuLaVariant.GDP, HcuLaVariant.GDN2)] == [0, 1, 2, 3, 4, 5]
    assert [int(m) for m in (HcuLaCkptMode.NONE_RECOMPUTE, HcuLaCkptMode.FACTORS_ONLY, HcuLaCkptMode.FULL_WITH_H)] == [0, 1, 2]
    assert ALL_VALID_FLAGS == (1 << 13) - 1

    assert resolve_variant("GDN") == HcuLaVariant.GDN
    assert resolve_variant("gated_delta_rule") == HcuLaVariant.GDN
    assert resolve_variant("kda") == HcuLaVariant.KDA
    assert resolve_variant("mamba-2") == HcuLaVariant.MAMBA2
    assert resolve_variant("gdp") == HcuLaVariant.GDP
    assert resolve_variant("gdn-2") == HcuLaVariant.GDN2
    assert resolve_variant("gdn_2") == HcuLaVariant.GDN2
    assert resolve_variant("gated_delta_net_2") == HcuLaVariant.GDN2

    assert resolve_ckpt_mode("none") == HcuLaCkptMode.NONE_RECOMPUTE
    assert resolve_ckpt_mode("i3") == HcuLaCkptMode.NONE_RECOMPUTE
    assert resolve_ckpt_mode("factors_only") == HcuLaCkptMode.FACTORS_ONLY
    assert resolve_ckpt_mode("full_with_h") == HcuLaCkptMode.FULL_WITH_H

    with pytest.raises(ValueError):
        resolve_variant("unknown_variant")
    with pytest.raises(ValueError):
        resolve_ckpt_mode("unknown_ckpt")


def test_current_hip_stream_cpu_safe():
    # Must never initialize CUDA or raise on CPU
    if HAS_TORCH:
        assert current_hip_stream(torch.device("cpu")) == 0
    else:
        assert current_hip_stream(None) == 0


# ---------------------------------------------------------------------------
# 2. Live Native C11 Shared Library Host-Validator Contract Tests (CPU-only)
# ---------------------------------------------------------------------------


def test_native_c11_library_abi_and_validators():
    lib = _try_load_native_lib()
    if lib is None:
        pytest.skip("libhcu_linear_attn.so not found via HCU_LA_LIB_PATH or repo build dirs")

    assert lib.status_string(HcuLaStatus.SUCCESS) == "HCU_LA_STATUS_SUCCESS"
    assert lib.status_string(HcuLaStatus.INVALID_VALUE) == "HCU_LA_STATUS_INVALID_VALUE"
    assert lib.status_string(HcuLaStatus.UNSUPPORTED) == "HCU_LA_STATUS_UNSUPPORTED"
    assert lib.status_string(HcuLaStatus.HIP_ERROR) == "HCU_LA_STATUS_HIP_ERROR"
    assert [lib.variant_string(i) for i in range(1, 6)] == ["GDN", "KDA", "MAMBA2", "GDP", "GDN2"]

    # Validate all 5 variants FWD & BWD (mirrors tests/cpp/test_hcu_la_c_api_host.cpp)
    cases = [
        (HcuLaVariant.GDN, 128, 128, 1, False),
        (HcuLaVariant.KDA, 128, 128, 1, False),
        (HcuLaVariant.MAMBA2, 64, 64, 1, False),
        (HcuLaVariant.GDP, 128, 128, 2, False),
        (HcuLaVariant.GDN2, 128, 128, 1, True),
    ]
    for var, dk, dv, nh, need_w in cases:
        fwd = lib.fwd_params_init()
        assert fwd.struct_size == 344
        assert fwd.abi_version == HCU_LA_ABI_VERSION
        fwd.variant = int(var)
        fwd.ckpt_mode = int(HcuLaCkptMode.NONE_RECOMPUTE)
        fwd.topo.batch_size = 2
        fwd.topo.num_sequences = 2
        fwd.topo.num_tokens = 128
        fwd.topo.num_query_heads = 4
        fwd.topo.num_value_heads = 8
        fwd.topo.head_dim_k = dk
        fwd.topo.head_dim_v = dv
        fwd.topo.householder_steps = nh

        fwd.q_ptr = 0x10000000
        fwd.k_ptr = 0x20000000
        fwd.v_ptr = 0x30000000
        fwd.decay_g_ptr = 0x40000000
        fwd.beta_ptr = 0 if var == HcuLaVariant.MAMBA2 else 0x50000000
        fwd.write_w_ptr = 0x60000000 if need_w else 0
        fwd.o_ptr = 0x70000000

        ws = lib.fwd_workspace_bytes(fwd)
        if var in (HcuLaVariant.KDA, HcuLaVariant.MAMBA2):
            assert ws == 0
        elif var == HcuLaVariant.GDN2:
            # Matches audit_vram_ledger.py GDN2_FWD_I3 budget (0 on stub, <= 2 * aligned(T*Hv*32*2) once landed)
            max_gdn2_fwd_ws = 2 * (((128 * 8 * 32 * 2 + 255) // 256) * 256)
            assert 0 <= ws <= max_gdn2_fwd_ws
            if ws > 0:
                assert lib.fwd_bind_workspace(fwd, 0x80000000, ws - 1) == HcuLaStatus.INVALID_VALUE
        else:
            assert ws > 0
            # Reject undersized workspace
            assert lib.fwd_bind_workspace(fwd, 0x80000000, ws - 1) == HcuLaStatus.INVALID_VALUE
        assert lib.fwd_bind_workspace(fwd, 0x80000000 if ws else 0, ws) == HcuLaStatus.SUCCESS
        assert lib.fwd_validate(fwd) == HcuLaStatus.SUCCESS

        # GDN-2 requires write_w_ptr != NULL
        if var == HcuLaVariant.GDN2:
            fwd.write_w_ptr = 0
            assert lib.fwd_validate(fwd) == HcuLaStatus.INVALID_VALUE
            fwd.write_w_ptr = 0x60000000

        # Overlap check
        fwd.o_ptr = 0x10000010
        assert lib.fwd_validate(fwd) == HcuLaStatus.INVALID_VALUE
        # 64-bit wraparound check
        fwd.o_ptr = (1 << 64) - 16
        assert lib.fwd_validate(fwd) == HcuLaStatus.INVALID_VALUE
        fwd.o_ptr = 0x70000000

        # Unknown flag rejected
        fwd.flags = 1 << 30
        assert lib.fwd_validate(fwd) == HcuLaStatus.INVALID_VALUE
        fwd.flags = 0

        # MAMBA2 rejects CKPT_FACTORS_ONLY
        if var == HcuLaVariant.MAMBA2:
            fwd.ckpt_mode = int(HcuLaCkptMode.FACTORS_ONLY)
            assert lib.fwd_validate(fwd) == HcuLaStatus.UNSUPPORTED
            fwd.ckpt_mode = int(HcuLaCkptMode.NONE_RECOMPUTE)

        # BWD check
        bwd = lib.bwd_params_init()
        assert bwd.struct_size == 424
        bwd.variant = int(var)
        bwd.ckpt_mode = int(HcuLaCkptMode.NONE_RECOMPUTE)
        bwd.topo = fwd.topo
        bwd.q_ptr = fwd.q_ptr
        bwd.k_ptr = fwd.k_ptr
        bwd.v_ptr = fwd.v_ptr
        bwd.decay_g_ptr = fwd.decay_g_ptr
        bwd.beta_ptr = fwd.beta_ptr
        bwd.write_w_ptr = fwd.write_w_ptr
        bwd.dout_ptr = 0x90000000
        bwd.dq_ptr = 0xA0000000
        bwd.dk_ptr = 0xB0000000
        bwd.dv_ptr = 0xC0000000
        bwd.dg_ptr = 0xD0000000
        bwd.dbeta_ptr = 0 if var == HcuLaVariant.MAMBA2 else 0xE0000000
        bwd.dw_ptr = 0xF0000000 if need_w else 0

        bws = lib.bwd_workspace_bytes(bwd)
        assert bws > 0
        if var == HcuLaVariant.KDA:
            assert bws == 4 * 8 * 57344
        elif var == HcuLaVariant.GDN2:
            max_gdn2_bwd_ws = (
                (((4 * 8 * 57344 + 255) // 256) * 256)
                + (((4 * 8 * 128 * 128 * 2 + 255) // 256) * 256)
            )
            assert 4 * 8 * 57344 <= bws <= max_gdn2_bwd_ws
        assert lib.bwd_bind_workspace(bwd, 0x100000000, bws) == HcuLaStatus.SUCCESS
        assert lib.bwd_validate(bwd) == HcuLaStatus.SUCCESS

        if var == HcuLaVariant.GDN2:
            bwd.dw_ptr = 0
            assert lib.bwd_validate(bwd) == HcuLaStatus.INVALID_VALUE
            bwd.dw_ptr = 0xF0000000

    # SGLang DECODE & TARGET_VERIFY validation
    rec = lib.recurrent_params_init()
    assert rec.struct_size == 288
    assert rec.commit_final_to_pool == 1
    rec.variant = int(HcuLaVariant.KDA)
    rec.flags = int(HcuLaFlags.PAGED_INIT_STATE | HcuLaFlags.PAGED_FINAL_STATE | HcuLaFlags.USE_QK_L2NORM)
    rec.batch_size = 8
    rec.query_tokens_per_seq = 5
    rec.num_query_heads = 4
    rec.num_value_heads = 16
    rec.num_state_slots = 64
    rec.commit_final_to_pool = 0
    rec.d_cache_indices = 0x51000000
    rec.d_parent_token_idx = 0x55000000
    rec.q_ptr = 0x52000000
    rec.k_ptr = 0x52004000
    rec.v_ptr = 0x52008000
    rec.decay_g_ptr = 0x53000000
    rec.beta_ptr = 0x54000000
    rec.state_in_ptr = 0x60000000
    rec.o_ptr = 0x90000000
    rec.intermediate_states_out_ptr = 0xA0000000
    assert lib.recurrent_validate(rec) == HcuLaStatus.SUCCESS

    # EAGLE tree without intermediate_states_out_ptr must be rejected
    rec.intermediate_states_out_ptr = 0
    rec.commit_final_to_pool = 1
    rec.state_out_ptr = 0x60000000
    assert lib.recurrent_validate(rec) == HcuLaStatus.INVALID_VALUE

    # GDN-2 recurrent validation (requires write_w_ptr; accepts SAFE_GATE/ALLOW_NEG_EIGVAL/FUSE_BETA_SIGMOID)
    rec_gdn2 = lib.recurrent_params_init()
    rec_gdn2.variant = int(HcuLaVariant.GDN2)
    rec_gdn2.flags = int(
        HcuLaFlags.PAGED_INIT_STATE
        | HcuLaFlags.PAGED_FINAL_STATE
        | HcuLaFlags.USE_QK_L2NORM
        | HcuLaFlags.SAFE_GATE
        | HcuLaFlags.ALLOW_NEG_EIGVAL
        | HcuLaFlags.FUSE_BETA_SIGMOID
    )
    rec_gdn2.batch_size = 4
    rec_gdn2.query_tokens_per_seq = 5
    rec_gdn2.num_query_heads = 2
    rec_gdn2.num_value_heads = 4
    rec_gdn2.num_state_slots = 16
    rec_gdn2.commit_final_to_pool = 0
    rec_gdn2.d_cache_indices = 0x51000000
    rec_gdn2.d_parent_token_idx = 0x55000000
    rec_gdn2.q_ptr = 0x52000000
    rec_gdn2.k_ptr = 0x52004000
    rec_gdn2.v_ptr = 0x52008000
    rec_gdn2.decay_g_ptr = 0x53000000
    rec_gdn2.beta_ptr = 0x54000000
    rec_gdn2.write_w_ptr = 0x56000000
    rec_gdn2.state_in_ptr = 0x60000000
    rec_gdn2.o_ptr = 0x90000000
    rec_gdn2.intermediate_states_out_ptr = 0xA0000000
    assert lib.recurrent_validate(rec_gdn2) == HcuLaStatus.SUCCESS
    rec_gdn2.write_w_ptr = 0
    assert lib.recurrent_validate(rec_gdn2) == HcuLaStatus.INVALID_VALUE

    # Varlen chunk offset derivation
    offsets, total_chunks = lib.prepare_varlen_chunk_offsets([0, 33, 65, 129], 129, 32)
    assert offsets == (0, 2, 3, 5)
    assert total_chunks == 5


# ---------------------------------------------------------------------------
# 3. PyTorch `torch.library` FakeTensor / Meta-Shape / Autograd / Mock Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this Python interpreter")
def test_torch_library_ops_registered():
    import hcu_linear_attn  # noqa: F401

    assert hasattr(torch.ops, "hcu_linear_attn")
    for op_name in ("fwd", "bwd", "recurrent", "extend_inplace"):
        assert hasattr(torch.ops.hcu_linear_attn, op_name), f"missing custom op hcu_linear_attn::{op_name}"


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this Python interpreter")
@pytest.mark.parametrize(
    "variant,dk,dv,nh,ckpt_mode,state_v_first,output_final_state",
    [
        (HcuLaVariant.GDN, 128, 128, 1, HcuLaCkptMode.NONE_RECOMPUTE, False, True),
        (HcuLaVariant.GDN, 128, 128, 1, HcuLaCkptMode.FACTORS_ONLY, True, False),
        (HcuLaVariant.GDN, 128, 128, 1, HcuLaCkptMode.FULL_WITH_H, False, True),
        (HcuLaVariant.KDA, 128, 128, 1, HcuLaCkptMode.NONE_RECOMPUTE, False, True),
        (HcuLaVariant.KDA, 128, 128, 1, HcuLaCkptMode.FACTORS_ONLY, True, True),
        (HcuLaVariant.KDA, 128, 128, 1, HcuLaCkptMode.FULL_WITH_H, False, False),
        (HcuLaVariant.MAMBA2, 64, 64, 1, HcuLaCkptMode.NONE_RECOMPUTE, False, True),
        (HcuLaVariant.MAMBA2, 64, 128, 1, HcuLaCkptMode.FULL_WITH_H, True, True),
        (HcuLaVariant.MAMBA2, 128, 64, 1, HcuLaCkptMode.NONE_RECOMPUTE, False, False),
        (HcuLaVariant.MAMBA2, 128, 128, 1, HcuLaCkptMode.FULL_WITH_H, False, True),
        (HcuLaVariant.GDP, 128, 128, 2, HcuLaCkptMode.NONE_RECOMPUTE, False, True),
        (HcuLaVariant.GDP, 128, 128, 3, HcuLaCkptMode.FACTORS_ONLY, False, True),
        (HcuLaVariant.GDP, 128, 128, 4, HcuLaCkptMode.FULL_WITH_H, True, False),
        (HcuLaVariant.GDN2, 128, 128, 1, HcuLaCkptMode.NONE_RECOMPUTE, False, True),
        (HcuLaVariant.GDN2, 128, 128, 1, HcuLaCkptMode.FACTORS_ONLY, False, False),
        (HcuLaVariant.GDN2, 128, 128, 1, HcuLaCkptMode.FULL_WITH_H, True, True),
    ],
)
def test_fake_tensor_fwd_and_bwd_all_variants(
    variant, dk, dv, nh, ckpt_mode, state_v_first, output_final_state
):
    from hcu_linear_attn.ops import bwd_op, derive_total_chunks, fwd_op

    b, t_seq, hq, hv = 2, 65, 2, 4
    flags = int(HcuLaFlags.STATE_V_FIRST) if state_v_first else 0
    if variant == HcuLaVariant.KDA:
        flags |= int(HcuLaFlags.FUSE_RAW_GATE)

    with FakeTensorMode():
        q = torch.empty((b, t_seq, hq, dk), dtype=torch.bfloat16)
        k = torch.empty((b, t_seq * nh, hq, dk), dtype=torch.bfloat16)
        v = torch.empty((b, t_seq * nh, hv, dv), dtype=torch.bfloat16)
        if variant in (HcuLaVariant.KDA, HcuLaVariant.GDN2):
            g = torch.empty((b, t_seq, hv, dk), dtype=torch.float32)
        else:
            g = torch.empty((b, t_seq, hv), dtype=torch.float32)

        if variant == HcuLaVariant.MAMBA2:
            beta = None
        elif variant == HcuLaVariant.KDA:
            beta = torch.empty((b, t_seq, hv), dtype=torch.bfloat16)
        elif variant == HcuLaVariant.GDN2:
            beta = torch.empty((b, t_seq, hv, dk), dtype=torch.float32)
        else:
            beta = torch.empty((b, t_seq * nh, hv), dtype=torch.float32)

        write_w = torch.empty((b, t_seq, hv, dv), dtype=torch.float32) if variant == HcuLaVariant.GDN2 else None
        d_skip = torch.empty((hv,), dtype=torch.float32) if variant == HcuLaVariant.MAMBA2 else None
        z_gate = torch.empty((b, t_seq, hv, dv), dtype=torch.bfloat16) if variant == HcuLaVariant.MAMBA2 else None
        h_shape = (b, hv, dv, dk) if state_v_first else (b, hv, dk, dv)
        h0 = torch.empty(h_shape, dtype=torch.float32)

        o, ht, f0, f1, sh, cp = fwd_op(
            q,
            k,
            v,
            g,
            beta,
            write_w,
            h0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            d_skip,
            z_gate,
            int(variant),
            int(ckpt_mode),
            flags,
            0.0,
            1e-6,
            1.0,
            20.0,
            0.0,
            nh,
            False,
            0,
            0,
            output_final_state,
            0,
            0,
            False,
            None,
        )

        assert o.shape == (b, t_seq, hv, dv)
        assert o.dtype == torch.bfloat16
        assert cp.numel() == 0

        if output_final_state:
            assert ht.shape == h_shape
            assert ht.dtype == torch.float32
        else:
            assert ht.numel() == 0

        expected_chunks = derive_total_chunks(int(variant), b, b * t_seq, b, nh, False)
        if ckpt_mode == HcuLaCkptMode.NONE_RECOMPUTE:
            assert f0.numel() == 0 and f1.numel() == 0 and sh.numel() == 0
        elif ckpt_mode == HcuLaCkptMode.FACTORS_ONLY:
            assert f0.shape == (b * t_seq * nh, hv, 32)
            assert f0.dtype == torch.bfloat16
            if variant in (HcuLaVariant.GDN, HcuLaVariant.GDP):
                assert f1.shape == (b * t_seq * nh, hv) and f1.dtype == torch.float32
            else:
                assert f1.shape == (b * t_seq * nh, hv, 32) and f1.dtype == torch.bfloat16
            assert sh.numel() == 0
        else:
            assert sh.shape == (expected_chunks, hv, dv if state_v_first else dk, dk if state_v_first else dv)
            assert sh.dtype == torch.bfloat16

        # Verify bwd_op fake meta-shapes
        dout = torch.empty_like(o)
        dht = torch.empty(h_shape, dtype=torch.float32) if output_final_state else None
        dq, dk_t, dv_t, dg, dbeta, dw, dz, dd_skip, dh0 = bwd_op(
            q,
            k,
            v,
            g,
            beta,
            write_w,
            dout,
            h0,
            dht,
            f0 if f0.numel() > 0 else None,
            f1 if f1.numel() > 0 else None,
            sh if sh.numel() > 0 else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            d_skip,
            z_gate,
            int(variant),
            int(ckpt_mode),
            flags,
            0.0,
            1e-6,
            1.0,
            20.0,
            0.0,
            nh,
            False,
            0,
            0,
            0,
            0,
            False,
            -1,
            None,
        )
        expected_dq_dtype = torch.float32 if variant in (HcuLaVariant.KDA, HcuLaVariant.GDN2) else torch.bfloat16
        assert dq.shape == q.shape and dq.dtype == expected_dq_dtype
        assert dk_t.shape == k.shape and dk_t.dtype == expected_dq_dtype
        assert dv_t.shape == v.shape and dv_t.dtype == torch.bfloat16
        assert dg.shape == g.shape and dg.dtype == torch.float32
        if variant == HcuLaVariant.MAMBA2:
            assert dbeta.numel() == 0
            assert dz.shape == z_gate.shape and dz.dtype == torch.bfloat16
            assert dd_skip.shape == d_skip.shape and dd_skip.dtype == torch.float32
        else:
            assert dbeta.shape == beta.shape and dbeta.dtype == torch.float32
            assert dz.numel() == 0 and dd_skip.numel() == 0
        if variant == HcuLaVariant.GDN2:
            assert dw.shape == write_w.shape and dw.dtype == torch.float32
        else:
            assert dw.numel() == 0
        assert dh0.shape == h_shape and dh0.dtype == torch.float32


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this Python interpreter")
def test_fake_tensor_sglang_extend_decode_and_target_verify():
    from hcu_linear_attn.sglang_backend import HybridLinearAttnAdapter, MambaPool

    with FakeTensorMode():
        pool = MambaPool.allocate(
            num_slots=16, num_value_heads=4, head_dim_k=128, head_dim_v=128, dtype=torch.bfloat16, state_v_first=True
        )
        adapter = HybridLinearAttnAdapter(variant="kda", state_v_first=True, use_qk_l2norm=True)

        # 1. EXTEND (packed 3D varlen)
        cu = torch.empty((4,), dtype=torch.int64)
        slots = torch.empty((3,), dtype=torch.int32)
        has_init = torch.empty((3,), dtype=torch.bool)
        q_ext = torch.empty((96, 2, 128), dtype=torch.bfloat16)
        k_ext = torch.empty((96, 2, 128), dtype=torch.bfloat16)
        v_ext = torch.empty((96, 4, 128), dtype=torch.bfloat16)
        g_ext = torch.empty((96, 4, 128), dtype=torch.float32)
        b_ext = torch.empty((96, 4), dtype=torch.bfloat16)
        o_ext = adapter.extend(
            q_ext,
            k_ext,
            v_ext,
            g_ext,
            b_ext,
            ssm_states=pool,
            cache_indices=slots,
            cu_seqlens=cu,
            host_cu_seqlens=[0, 33, 65, 96],
            has_initial_state=has_init,
        )
        assert o_ext.shape == (96, 4, 128)
        assert o_ext.dtype == torch.bfloat16

        # 2. DECODE (3D [B, H, D])
        q_dec = torch.empty((4, 2, 128), dtype=torch.bfloat16)
        k_dec = torch.empty((4, 2, 128), dtype=torch.bfloat16)
        v_dec = torch.empty((4, 4, 128), dtype=torch.bfloat16)
        g_dec = torch.empty((4, 4, 128), dtype=torch.float32)
        b_dec = torch.empty((4, 4), dtype=torch.bfloat16)
        o_dec = adapter.decode(
            q_dec,
            k_dec,
            v_dec,
            g_dec,
            b_dec,
            ssm_states=pool,
            cache_indices=torch.empty((4,), dtype=torch.int32),
        )
        assert o_dec.shape == (4, 4, 128)
        assert o_dec.dtype == torch.bfloat16

        # 3. TARGET_VERIFY (EAGLE tree, 3D [B*T_q, H, D], commit_final_to_pool=False)
        q_ver = torch.empty((20, 2, 128), dtype=torch.bfloat16)
        k_ver = torch.empty((20, 2, 128), dtype=torch.bfloat16)
        v_ver = torch.empty((20, 4, 128), dtype=torch.bfloat16)
        g_ver = torch.empty((20, 4, 128), dtype=torch.float32)
        b_ver = torch.empty((20, 4), dtype=torch.bfloat16)
        inter = torch.empty((4, 5, 4, 128, 128), dtype=torch.bfloat16)
        parents = torch.empty((4, 5), dtype=torch.int32)
        o_ver = adapter.target_verify(
            q_ver,
            k_ver,
            v_ver,
            g_ver,
            b_ver,
            ssm_states=pool,
            cache_indices=torch.empty((4,), dtype=torch.int32),
            parent_token_idx=parents,
            intermediate_states_out=inter,
            commit_final_to_pool=False,
            query_tokens_per_seq=5,
        )
        assert o_ver.shape == (20, 4, 128)
        assert o_ver.dtype == torch.bfloat16


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this Python interpreter")
def test_mock_dispatch_autograd_ckpt_zero_saved_and_sglang_marshalling():
    from hcu_linear_attn.fla_backend import chunk_gated_delta_rule, chunk_gdp, chunk_kda, chunk_mamba2
    from hcu_linear_attn.sglang_backend import HybridLinearAttnAdapter, MambaPool

    native = _try_load_native_lib()
    mock = RecordingMockLibrary(native_validator=native)
    prev = set_library(mock)
    try:
        # 1. FLA GDN autograd with default CKPT_NONE_RECOMPUTE (0 B saved factor tensors!)
        b, t_seq, hq, hv = 2, 33, 2, 4
        q = torch.randn(b, t_seq, hq, 128, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(b, t_seq, hq, 128, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(b, t_seq, hv, 128, dtype=torch.bfloat16, requires_grad=True)
        g = (-torch.rand(b, t_seq, hv, dtype=torch.float32)).requires_grad_(True)
        beta = torch.rand(b, t_seq, hv, dtype=torch.float32, requires_grad=True)
        h0 = torch.randn(b, hv, 128, 128, dtype=torch.float32, requires_grad=True)

        o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta, initial_state=h0, output_final_state=True, use_qk_l2norm_in_kernel=True
        )
        assert o.shape == (b, t_seq, hv, 128) and ht is not None and ht.shape == (b, hv, 128, 128)
        assert len(mock.fwd_calls) == 1
        fp = mock.fwd_calls[-1]
        assert fp.variant == int(HcuLaVariant.GDN)
        assert fp.ckpt_mode == int(HcuLaCkptMode.NONE_RECOMPUTE)
        assert fp.saved_factor0_ptr is None and fp.saved_factor1_ptr is None and fp.saved_h_ptr is None
        assert fp.workspace_bytes > 0 and fp.workspace_ptr is not None
        assert (fp.flags & int(HcuLaFlags.USE_QK_L2NORM)) != 0

        (o.float().sum() + ht.sum()).backward()
        assert len(mock.bwd_calls) == 1
        bp = mock.bwd_calls[-1]
        assert bp.variant == int(HcuLaVariant.GDN)
        assert bp.ckpt_mode == int(HcuLaCkptMode.NONE_RECOMPUTE)
        assert bp.saved_factor0_ptr is None and bp.saved_factor1_ptr is None and bp.saved_h_ptr is None
        assert bp.dqkv_is_fp32 == 0
        assert bp.dht_ptr is not None and bp.dh0_ptr is not None
        assert bp.workspace_bytes > 0 and bp.workspace_ptr is not None
        for inp in (q, k, v, g, beta, h0):
            assert inp.grad is not None and inp.grad.shape == inp.shape and inp.grad.dtype == inp.dtype

        # 2. FLA KDA varlen autograd + CKPT_FACTORS_ONLY
        cu_list = [0, 33, 65]
        cu = torch.tensor(cu_list, dtype=torch.int64)
        qk_v = torch.randn(65, hq, 128, dtype=torch.bfloat16, requires_grad=True)
        kk_v = torch.randn(65, hq, 128, dtype=torch.bfloat16, requires_grad=True)
        vk_v = torch.randn(65, hv, 128, dtype=torch.bfloat16, requires_grad=True)
        gk_v = (-torch.rand(65, hv, 128, dtype=torch.float32)).requires_grad_(True)
        bk_v = torch.rand(65, hv, dtype=torch.bfloat16, requires_grad=True)
        ok_v, _ = chunk_kda(
            qk_v,
            kk_v,
            vk_v,
            gk_v,
            bk_v,
            cu_seqlens=cu,
            host_cu_seqlens=cu_list,
            checkpoint_mode="factors_only",
        )
        assert ok_v.shape == (65, hv, 128)
        fp_kda = mock.fwd_calls[-1]
        assert fp_kda.variant == int(HcuLaVariant.KDA)
        assert fp_kda.ckpt_mode == int(HcuLaCkptMode.FACTORS_ONLY)
        assert fp_kda.topo.is_varlen == 1 and fp_kda.topo.num_sequences == 2 and fp_kda.topo.total_chunks == 3
        assert fp_kda.saved_factor0_ptr is not None and fp_kda.saved_factor1_ptr is not None and fp_kda.saved_h_ptr is None
        assert (fp_kda.flags & int(HcuLaFlags.FUSE_RAW_GATE)) != 0

        ok_v.float().sum().backward()
        bp_kda = mock.bwd_calls[-1]
        assert bp_kda.dqkv_is_fp32 == 1
        assert bp_kda.saved_factor0_ptr is not None and bp_kda.saved_factor1_ptr is not None
        assert bp_kda.decay_g_ptr != gk_v.data_ptr()  # transient chunk-local base-2 g_cum computed!
        # Must clear FUSE_RAW_GATE after precomputing g_cum so native BWD never double-cumsums g!
        assert (bp_kda.flags & int(HcuLaFlags.FUSE_RAW_GATE)) == 0

        # 2b. Dense KDA autograd also clears FUSE_RAW_GATE after transient g_cum precompute
        qk_d = torch.randn(1, 64, hq, 128, dtype=torch.bfloat16, requires_grad=True)
        kk_d = torch.randn(1, 64, hq, 128, dtype=torch.bfloat16, requires_grad=True)
        vk_d = torch.randn(1, 64, hv, 128, dtype=torch.bfloat16, requires_grad=True)
        gk_d = (-torch.rand(1, 64, hv, 128, dtype=torch.float32)).requires_grad_(True)
        bk_d = torch.rand(1, 64, hv, dtype=torch.bfloat16, requires_grad=True)
        ok_d, _ = chunk_kda(qk_d, kk_d, vk_d, gk_d, bk_d)
        ok_d.float().sum().backward()
        bp_kda_d = mock.bwd_calls[-1]
        assert bp_kda_d.decay_g_ptr != gk_d.data_ptr()
        assert (bp_kda_d.flags & int(HcuLaFlags.FUSE_RAW_GATE)) == 0

        # 2c. Device-only varlen KDA BWD (eff_host_cu=None, e.g. HIP Graph capture) keeps FUSE_RAW_GATE
        from unittest import mock as _mock
        import hcu_linear_attn.ops as _ops

        with _mock.patch.object(
            _ops,
            "_resolve_varlen_metadata",
            return_value=(2, 3, cu, None, None, None, 0),
        ):
            _ops.bwd_op(
                q=qk_v.detach().unsqueeze(0),
                k=kk_v.detach().unsqueeze(0),
                v=vk_v.detach().unsqueeze(0),
                decay_g=gk_v.detach().unsqueeze(0),
                beta=bk_v.detach().unsqueeze(0),
                write_w=None,
                dout=torch.randn(1, 65, hv, 128, dtype=torch.bfloat16),
                initial_state=None,
                dht=None,
                saved_factor0=None,
                saved_factor1=None,
                saved_h=None,
                cp_h0=None,
                cu_seqlens=cu,
                chunk_offsets=None,
                a_log=None,
                dt_bias=None,
                raw_a=None,
                raw_b=None,
                d_skip=None,
                z_gate=None,
                variant=int(HcuLaVariant.KDA),
                ckpt_mode=int(HcuLaCkptMode.NONE_RECOMPUTE),
                flags=int(HcuLaFlags.FUSE_RAW_GATE),
                scale=1.0 / math.sqrt(128.0),
                is_varlen=True,
                num_sequences=2,
                dqkv_is_fp32=1,
            )
        bp_kda_dev = mock.bwd_calls[-1]
        assert (bp_kda_dev.flags & int(HcuLaFlags.FUSE_RAW_GATE)) != 0
        assert bp_kda_dev.decay_g_ptr == gk_v.data_ptr()

        # 3. FLA Mamba-2 (K=64, V=128) + d_skip + z_gate + GDP (5D [B, T, n_h, H, D])
        q_m = torch.randn(1, 32, 2, 64, dtype=torch.bfloat16, requires_grad=True)
        k_m = torch.randn(1, 32, 2, 64, dtype=torch.bfloat16, requires_grad=True)
        v_m = torch.randn(1, 32, 4, 128, dtype=torch.bfloat16, requires_grad=True)
        g_m = (-torch.rand(1, 32, 4, dtype=torch.float32)).requires_grad_(True)
        d_m = torch.randn(4, dtype=torch.float32, requires_grad=True)
        z_m = torch.randn(1, 32, 4, 128, dtype=torch.bfloat16, requires_grad=True)
        o_m, _ = chunk_mamba2(q_m, k_m, v_m, g_m, d_skip=d_m, z_gate=z_m)
        assert o_m.shape == (1, 32, 4, 128)
        o_m.float().sum().backward()
        assert d_m.grad is not None and z_m.grad is not None

        q_p = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        k_p = torch.randn(1, 16, 2, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        v_p = torch.randn(1, 16, 2, 4, 128, dtype=torch.bfloat16, requires_grad=True)
        g_p = (-torch.rand(1, 16, 4, dtype=torch.float32)).requires_grad_(True)
        b_p = torch.rand(1, 16, 2, 4, dtype=torch.float32, requires_grad=True)
        o_p, _ = chunk_gdp(q_p, k_p, v_p, g_p, b_p, allow_neg_eigval=True)
        assert o_p.shape == (1, 16, 4, 128)
        assert mock.fwd_calls[-1].topo.householder_steps == 2
        assert (mock.fwd_calls[-1].flags & int(HcuLaFlags.ALLOW_NEG_EIGVAL)) != 0

        # 4. SGLang MambaPool non-packed stride + zero-copy strided fused-QKV DECODE + EAGLE TARGET_VERIFY
        min_slot = 4 * 128 * 128
        pool = MambaPool.allocate(
            num_slots=8,
            num_value_heads=4,
            head_dim_k=128,
            head_dim_v=128,
            dtype=torch.bfloat16,
            state_v_first=False,
            slot_stride_elems=min_slot + 256,
        )
        fused_qkv = torch.randn(4, (2 + 2 + 4) * 128, dtype=torch.bfloat16)
        q_strided = fused_qkv[:, : 2 * 128].view(4, 2, 128)
        k_strided = fused_qkv[:, 2 * 128 : 4 * 128].view(4, 2, 128)
        v_strided = fused_qkv[:, 4 * 128 :].view(4, 4, 128)
        adapter = HybridLinearAttnAdapter(variant="gdn", use_qk_l2norm=True)
        o_dec = adapter.decode(
            q_strided,
            k_strided,
            v_strided,
            -torch.rand(4, 4, dtype=torch.float32),
            torch.rand(4, 4, dtype=torch.float32),
            ssm_states=pool,
            cache_indices=torch.tensor([3, 1, -1, 5], dtype=torch.int32),
            has_initial_state=torch.tensor([1, 0, 1, 1], dtype=torch.uint8),
        )
        assert o_dec.shape == (4, 4, 128)
        rp = mock.rec_calls[-1]
        # Verify zero-copy strided QKV & zero-copy MambaPool slot stride!
        assert rp.q_ptr == q_strided.data_ptr()
        assert rp.k_ptr == k_strided.data_ptr()
        assert rp.v_ptr == v_strided.data_ptr()
        assert rp.q_row_stride_elems == 8 * 128
        assert rp.k_row_stride_elems == 8 * 128
        assert rp.v_row_stride_elems == 8 * 128
        assert rp.state_in_ptr == pool.ssm_states.data_ptr()
        assert rp.state_out_ptr == pool.ssm_states.data_ptr()  # in-place!
        assert rp.state_slot_stride_elems == min_slot + 256
        assert rp.num_state_slots == 8
        assert rp.commit_final_to_pool == 1
        assert (rp.flags & int(HcuLaFlags.INIT_STATE_BF16)) != 0
        assert (rp.flags & int(HcuLaFlags.FINAL_STATE_BF16)) != 0
        assert rp.d_has_initial_state is not None

        # EAGLE tree TARGET_VERIFY with commit_final_to_pool=False
        inter = torch.empty(4, 5, 4, 128, 128, dtype=torch.float32)
        parents = torch.tensor([[-1, 0, 0, 1, 2]] * 4, dtype=torch.int32)
        o_ver = adapter.target_verify(
            torch.randn(4, 5, 2, 128, dtype=torch.bfloat16),
            torch.randn(4, 5, 2, 128, dtype=torch.bfloat16),
            torch.randn(4, 5, 4, 128, dtype=torch.bfloat16),
            -torch.rand(4, 5, 4, dtype=torch.float32),
            torch.rand(4, 5, 4, dtype=torch.float32),
            ssm_states=pool,
            cache_indices=torch.tensor([3, 1, -1, 5], dtype=torch.int32),
            parent_token_idx=parents,
            intermediate_states_out=inter,
            commit_final_to_pool=False,
        )
        assert o_ver.shape == (4, 5, 4, 128)
        rp_v = mock.rec_calls[-1]
        assert rp_v.query_tokens_per_seq == 5
        assert rp_v.commit_final_to_pool == 0
        assert rp_v.state_out_ptr is None
        assert rp_v.intermediate_states_out_ptr == inter.data_ptr()
        assert rp_v.d_parent_token_idx == parents.data_ptr()
    finally:
        set_library(prev)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this Python interpreter")
def test_torch_compile_eager_backend_smoke():
    from hcu_linear_attn.fla_backend import chunk_gated_delta_rule, chunk_kda
    from hcu_linear_attn.sglang_backend import HybridLinearAttnAdapter, MambaPool

    native = _try_load_native_lib()
    mock = RecordingMockLibrary(native_validator=native)
    prev = set_library(mock)
    try:
        compiled_gdn = torch.compile(chunk_gated_delta_rule, backend="eager", fullgraph=True)
        q = torch.randn(1, 32, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, 32, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(1, 32, 4, 128, dtype=torch.bfloat16, requires_grad=True)
        g = (-torch.rand(1, 32, 4, dtype=torch.float32)).requires_grad_(True)
        beta = torch.rand(1, 32, 4, dtype=torch.float32, requires_grad=True)
        o, ht = compiled_gdn(q, k, v, g, beta, output_final_state=True)
        assert o.shape == (1, 32, 4, 128) and ht is not None
        (o.float().sum() + ht.sum()).backward()
        assert q.grad is not None and g.grad is not None

        adapter = HybridLinearAttnAdapter(variant="kda", use_qk_l2norm=True)
        pool = MambaPool.allocate(8, 4, 128, 128, dtype=torch.float32)

        def run_dec(qd, kd, vd, gd, bd, pool_t, idx):
            return adapter.decode(qd, kd, vd, gd, bd, ssm_states=pool_t, cache_indices=idx)

        compiled_dec = torch.compile(run_dec, backend="eager", fullgraph=True)
        o_d = compiled_dec(
            torch.randn(2, 2, 128, dtype=torch.bfloat16),
            torch.randn(2, 2, 128, dtype=torch.bfloat16),
            torch.randn(2, 4, 128, dtype=torch.bfloat16),
            -torch.rand(2, 4, 128, dtype=torch.float32),
            torch.rand(2, 4, dtype=torch.bfloat16),
            pool.ssm_states,
            torch.tensor([0, 3], dtype=torch.int32),
        )
        assert o_d.shape == (2, 4, 128)
        assert len(mock.rec_calls) >= 1
    finally:
        set_library(prev)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this Python interpreter")
def test_kda_chunk_cumsum_log2_dense_and_varlen():
    from hcu_linear_attn.ops import _kda_chunk_cumsum_log2

    torch.manual_seed(2026)
    log2e = 1.0 / math.log(2.0)

    # Dense with odd tail T=65 (3 chunks: 32, 32, 1)
    g_dense = -torch.rand(2, 65, 4, 16, dtype=torch.float32) * 0.3
    out_dense = _kda_chunk_cumsum_log2(g_dense, is_varlen=False)
    for b_i in range(2):
        for c0 in range(0, 65, 32):
            c1 = min(65, c0 + 32)
            ref = (g_dense[b_i, c0:c1].to(torch.float64) * log2e).cumsum(dim=0).to(torch.float32)
            assert torch.allclose(out_dense[b_i, c0:c1], ref, atol=1e-5, rtol=1e-5)

    # Varlen [0, 33, 65, 97] -> sequence lengths 33 (chunks 32+1), 32, 32
    cu = [0, 33, 65, 97]
    g_var = -torch.rand(1, 97, 4, 16, dtype=torch.float32) * 0.3
    out_var = _kda_chunk_cumsum_log2(g_var, is_varlen=True, host_cu_seqlens=cu)
    for s in range(len(cu) - 1):
        s0, s1 = cu[s], cu[s + 1]
        for c0 in range(s0, s1, 32):
            c1 = min(s1, c0 + 32)
            ref = (g_var[0, c0:c1].to(torch.float64) * log2e).cumsum(dim=0).to(torch.float32)
            assert torch.allclose(out_var[0, c0:c1], ref, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this Python interpreter")
def test_sglang_fused_gating_marshalling_gdn_and_kda():
    from hcu_linear_attn.sglang_backend import HybridLinearAttnAdapter, MambaPool

    native = _try_load_native_lib()
    mock = RecordingMockLibrary(native_validator=native)
    prev = set_library(mock)
    try:
        pool = MambaPool.allocate(8, 4, 128, 128, dtype=torch.float32)
        slots = torch.tensor([0, 2], dtype=torch.int32)
        q = torch.randn(2, 2, 128, dtype=torch.bfloat16)
        k = torch.randn(2, 2, 128, dtype=torch.bfloat16)
        v = torch.randn(2, 4, 128, dtype=torch.bfloat16)
        a_log = torch.randn(4, dtype=torch.float32)

        # GDN fused raw gate: raw_a/raw_b [B, Hv], a_log [Hv], dt_bias [Hv]
        gdn = HybridLinearAttnAdapter(variant="gdn")
        dt_bias_gdn = torch.randn(4, dtype=torch.bfloat16)
        raw_a = torch.randn(2, 4, dtype=torch.bfloat16)
        raw_b = torch.randn(2, 4, dtype=torch.bfloat16)
        o_gdn = gdn.decode(
            q, k, v, a=raw_a, b=raw_b, A_log=a_log, dt_bias=dt_bias_gdn, ssm_states=pool, cache_indices=slots
        )
        assert o_gdn.shape == (2, 4, 128)
        rp_gdn = mock.rec_calls[-1]
        assert (rp_gdn.flags & int(HcuLaFlags.FUSE_RAW_GATE)) != 0
        assert rp_gdn.fusion.a_log_ptr == a_log.data_ptr()
        assert rp_gdn.fusion.dt_bias_ptr == dt_bias_gdn.data_ptr()
        assert rp_gdn.fusion.dt_bias_is_bf16 == 1
        assert rp_gdn.fusion.raw_a_ptr == raw_a.data_ptr()
        assert rp_gdn.fusion.raw_b_ptr == raw_b.data_ptr()
        assert rp_gdn.fusion.gating_input_is_fp32 == 0

        # KDA fused raw gate: a [B, Hv, 128] FP32 -> decay_g_ptr, b [B, Hv] -> beta_ptr + FUSE_BETA_SIGMOID
        kda = HybridLinearAttnAdapter(variant="kda", safe_gate=True, lower_bound=-5.0)
        dt_bias_kda = torch.randn(4, 128, dtype=torch.float32)
        a_kda = torch.randn(2, 4, 128, dtype=torch.float32)
        b_kda = torch.randn(2, 4, dtype=torch.bfloat16)
        o_kda = kda.decode(
            q, k, v, a=a_kda, b=b_kda, A_log=a_log, dt_bias=dt_bias_kda, ssm_states=pool, cache_indices=slots
        )
        assert o_kda.shape == (2, 4, 128)
        rp_kda = mock.rec_calls[-1]
        assert (rp_kda.flags & int(HcuLaFlags.FUSE_RAW_GATE)) != 0
        assert (rp_kda.flags & int(HcuLaFlags.FUSE_BETA_SIGMOID)) != 0
        assert (rp_kda.flags & int(HcuLaFlags.SAFE_GATE)) != 0
        assert rp_kda.fusion.a_log_ptr == a_log.data_ptr()
        assert rp_kda.fusion.dt_bias_is_bf16 == 0
        assert rp_kda.decay_g_ptr == a_kda.data_ptr()
        assert rp_kda.beta_ptr == b_kda.data_ptr()
        assert math.isclose(rp_kda.fusion.lower_bound, -5.0, rel_tol=1e-6)

        # KDA EXTEND with FP32 raw_a + beta keeps gating_input_is_fp32=1 and passes FP32 beta
        q_ext = torch.randn(32, 2, 128, dtype=torch.bfloat16)
        k_ext = torch.randn(32, 2, 128, dtype=torch.bfloat16)
        v_ext = torch.randn(32, 4, 128, dtype=torch.bfloat16)
        ra_ext = torch.randn(32, 4, 128, dtype=torch.float32)
        b_ext = torch.rand(32, 4, dtype=torch.bfloat16)
        cu_ext = torch.tensor([0, 32], dtype=torch.int64)
        o_ext = kda.extend(
            q_ext,
            k_ext,
            v_ext,
            g=None,
            beta=b_ext,
            ssm_states=pool,
            cache_indices=torch.tensor([1], dtype=torch.int32),
            cu_seqlens=cu_ext,
            host_cu_seqlens=[0, 32],
            a_log=a_log,
            dt_bias=dt_bias_kda,
            raw_a=ra_ext,
        )
        assert o_ext.shape == (32, 4, 128)
        fp_ext = mock.fwd_calls[-1]
        assert fp_ext.fusion.gating_input_is_fp32 == 1
        assert fp_ext.beta_ptr != b_ext.data_ptr()  # promoted BF16 beta -> FP32 to match gating_input_is_fp32=1
    finally:
        set_library(prev)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this Python interpreter")
def test_fake_tensor_gdn2_fla_and_sglang():
    from hcu_linear_attn import HybridLinearAttnAdapter, MambaPool, chunk_gdn2, fused_recurrent_gdn2

    with FakeTensorMode():
        b, t_seq, hq, hv, dk, dv = 2, 65, 2, 4, 128, 128
        q = torch.empty((b, t_seq, hq, dk), dtype=torch.bfloat16)
        k = torch.empty((b, t_seq, hq, dk), dtype=torch.bfloat16)
        v = torch.empty((b, t_seq, hv, dv), dtype=torch.bfloat16)
        g = torch.empty((b, t_seq, hv, dk), dtype=torch.float32)
        beta = torch.empty((b, t_seq, hv, dk), dtype=torch.float32)
        write_w = torch.empty((b, t_seq, hv, dv), dtype=torch.float32)
        h0 = torch.empty((b, hv, dk, dv), dtype=torch.float32)

        for ckpt_mode in ("i3", "factors_only", "full_with_h"):
            o, ht = chunk_gdn2(
                q,
                k,
                v,
                g,
                beta,
                write_w,
                safe_gate=True,
                allow_neg_eigval=True,
                fuse_beta_sigmoid=True,
                use_qk_l2norm=True,
                initial_state=h0,
                output_final_state=True,
                checkpoint_mode=ckpt_mode,
            )
            assert o.shape == (b, t_seq, hv, dv) and o.dtype == torch.bfloat16
            assert ht is not None and ht.shape == (b, hv, dk, dv) and ht.dtype == torch.float32

        # fused_recurrent_gdn2: T=1, T=4 (recurrent path), and T=65 (chunk fallback)
        for t_rec in (1, 4):
            qr = torch.empty((b, t_rec, hq, dk), dtype=torch.bfloat16)
            kr = torch.empty((b, t_rec, hq, dk), dtype=torch.bfloat16)
            vr = torch.empty((b, t_rec, hv, dv), dtype=torch.bfloat16)
            gr = torch.empty((b, t_rec, hv, dk), dtype=torch.float32)
            br = torch.empty((b, t_rec, hv, dk), dtype=torch.float32)
            wr = torch.empty((b, t_rec, hv, dv), dtype=torch.float32)
            o_r, ht_r = fused_recurrent_gdn2(
                qr,
                kr,
                vr,
                gr,
                br,
                wr,
                safe_gate=True,
                allow_neg_eigval=True,
                fuse_beta_sigmoid=True,
                use_qk_l2norm=True,
                initial_state=None,
                output_final_state=True,
            )
            assert o_r.shape == (b, t_rec, hv, dv) and o_r.dtype == torch.bfloat16
            assert ht_r is not None and ht_r.shape == (b, hv, dk, dv) and ht_r.dtype == torch.float32

        o_fb, ht_fb = fused_recurrent_gdn2(q, k, v, g, beta, write_w, initial_state=h0, output_final_state=True)
        assert o_fb.shape == (b, t_seq, hv, dv) and ht_fb is not None and ht_fb.shape == (b, hv, dk, dv)

        # SGLang GDN-2 EXTEND / DECODE / TARGET_VERIFY
        pool = MambaPool.allocate(16, hv, dk, dv, dtype=torch.bfloat16, state_v_first=False)
        adapter = HybridLinearAttnAdapter(
            variant="gdn2", safe_gate=True, allow_neg_eigval=True, fuse_beta_sigmoid=True, use_qk_l2norm=True
        )
        o_ext = adapter.extend(
            torch.empty((96, hq, dk), dtype=torch.bfloat16),
            torch.empty((96, hq, dk), dtype=torch.bfloat16),
            torch.empty((96, hv, dv), dtype=torch.bfloat16),
            torch.empty((96, hv, dk), dtype=torch.float32),
            torch.empty((96, hv, dk), dtype=torch.float32),
            write_w=torch.empty((96, hv, dv), dtype=torch.float32),
            ssm_states=pool,
            cache_indices=torch.empty((3,), dtype=torch.int32),
            cu_seqlens=torch.empty((4,), dtype=torch.int64),
            host_cu_seqlens=[0, 33, 65, 96],
            has_initial_state=torch.empty((3,), dtype=torch.bool),
        )
        assert o_ext.shape == (96, hv, dv) and o_ext.dtype == torch.bfloat16

        o_dec = adapter.decode(
            torch.empty((4, hq, dk), dtype=torch.bfloat16),
            torch.empty((4, hq, dk), dtype=torch.bfloat16),
            torch.empty((4, hv, dv), dtype=torch.bfloat16),
            torch.empty((4, hv, dk), dtype=torch.float32),
            torch.empty((4, hv, dk), dtype=torch.float32),
            write_w=torch.empty((4, hv, dv), dtype=torch.float32),
            ssm_states=pool,
            cache_indices=torch.empty((4,), dtype=torch.int32),
        )
        assert o_dec.shape == (4, hv, dv) and o_dec.dtype == torch.bfloat16

        inter = torch.empty((4, 5, hv, dk, dv), dtype=torch.float32)
        o_ver = adapter.target_verify(
            torch.empty((20, hq, dk), dtype=torch.bfloat16),
            torch.empty((20, hq, dk), dtype=torch.bfloat16),
            torch.empty((20, hv, dv), dtype=torch.bfloat16),
            torch.empty((20, hv, dk), dtype=torch.float32),
            torch.empty((20, hv, dk), dtype=torch.float32),
            write_w=torch.empty((20, hv, dv), dtype=torch.float32),
            ssm_states=pool,
            cache_indices=torch.empty((4,), dtype=torch.int32),
            parent_token_idx=torch.empty((4, 5), dtype=torch.int32),
            intermediate_states_out=inter,
            commit_final_to_pool=False,
            query_tokens_per_seq=5,
        )
        assert o_ver.shape == (20, hv, dv) and o_ver.dtype == torch.bfloat16


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this Python interpreter")
def test_mock_dispatch_gdn2_autograd_ckpt_sglang_and_compile():
    from hcu_linear_attn import HybridLinearAttnAdapter, MambaPool, chunk_gdn2, fused_recurrent_gdn2

    native = _try_load_native_lib()
    mock = RecordingMockLibrary(native_validator=native)
    prev = set_library(mock)
    try:
        b, t_seq, hq, hv, dk, dv = 2, 33, 2, 4, 128, 128
        expected_flags = int(
            HcuLaFlags.SAFE_GATE
            | HcuLaFlags.ALLOW_NEG_EIGVAL
            | HcuLaFlags.FUSE_BETA_SIGMOID
            | HcuLaFlags.USE_QK_L2NORM
        )

        # 1. chunk_gdn2 autograd across all 3 checkpoint modes (I3, FACTORS_ONLY, FULL_WITH_H)
        for ckpt_mode in (
            HcuLaCkptMode.NONE_RECOMPUTE,
            HcuLaCkptMode.FACTORS_ONLY,
            HcuLaCkptMode.FULL_WITH_H,
        ):
            q = torch.randn(b, t_seq, hq, dk, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(b, t_seq, hq, dk, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(b, t_seq, hv, dv, dtype=torch.bfloat16, requires_grad=True)
            g = (-torch.rand(b, t_seq, hv, dk, dtype=torch.float32)).requires_grad_(True)
            beta = torch.randn(b, t_seq, hv, dk, dtype=torch.float32, requires_grad=True)
            w = torch.randn(b, t_seq, hv, dv, dtype=torch.float32, requires_grad=True)
            h0 = torch.randn(b, hv, dk, dv, dtype=torch.float32, requires_grad=True)

            o, ht = chunk_gdn2(
                q,
                k,
                v,
                g,
                beta,
                w,
                safe_gate=True,
                allow_neg_eigval=True,
                fuse_beta_sigmoid=True,
                use_qk_l2norm=True,
                initial_state=h0,
                output_final_state=True,
                checkpoint_mode=ckpt_mode,
            )
            assert o.shape == (b, t_seq, hv, dv) and ht is not None and ht.shape == (b, hv, dk, dv)
            fp = mock.fwd_calls[-1]
            assert fp.variant == int(HcuLaVariant.GDN2)
            assert fp.ckpt_mode == int(ckpt_mode)
            assert (fp.flags & expected_flags) == expected_flags
            assert (fp.flags & int(HcuLaFlags.FUSE_RAW_GATE)) == 0
            assert fp.decay_g_ptr == g.data_ptr()
            assert fp.beta_ptr == beta.data_ptr()
            assert fp.write_w_ptr == w.data_ptr()  # zero-copy FP32

            if ckpt_mode == HcuLaCkptMode.NONE_RECOMPUTE:
                assert fp.saved_factor0_ptr is None and fp.saved_factor1_ptr is None and fp.saved_h_ptr is None
            elif ckpt_mode == HcuLaCkptMode.FACTORS_ONLY:
                assert fp.saved_factor0_ptr is not None and fp.saved_factor1_ptr is not None and fp.saved_h_ptr is None
            else:
                assert fp.saved_factor0_ptr is not None and fp.saved_factor1_ptr is not None and fp.saved_h_ptr is not None

            (o.float().sum() + ht.sum()).backward()
            bp = mock.bwd_calls[-1]
            assert bp.variant == int(HcuLaVariant.GDN2)
            assert bp.ckpt_mode == int(ckpt_mode)
            assert (bp.flags & expected_flags) == expected_flags
            assert bp.dqkv_is_fp32 == 1
            assert bp.decay_g_ptr == g.data_ptr()  # GDN-2 passes raw log-decay directly (no KDA log2 cumsum)
            assert bp.beta_ptr == beta.data_ptr()
            assert bp.write_w_ptr == w.data_ptr()
            assert bp.dw_ptr is not None and bp.dbeta_ptr is not None and bp.dg_ptr is not None
            assert bp.dht_ptr is not None and bp.dh0_ptr is not None
            if ckpt_mode == HcuLaCkptMode.NONE_RECOMPUTE:
                assert bp.saved_factor0_ptr is None and bp.saved_factor1_ptr is None and bp.saved_h_ptr is None
            elif ckpt_mode == HcuLaCkptMode.FACTORS_ONLY:
                assert bp.saved_factor0_ptr is not None and bp.saved_factor1_ptr is not None and bp.saved_h_ptr is None
            else:
                assert bp.saved_factor0_ptr is not None and bp.saved_factor1_ptr is not None and bp.saved_h_ptr is not None
            for inp in (q, k, v, g, beta, w, h0):
                assert inp.grad is not None and inp.grad.shape == inp.shape and inp.grad.dtype == inp.dtype

        # 2. BF16 write_w is safely coerced to FP32 before C11 dispatch, and `erase_b` keyword alias works
        w_bf16 = torch.randn(1, 32, hv, dv, dtype=torch.bfloat16, requires_grad=True)
        q1 = torch.randn(1, 32, hq, dk, dtype=torch.bfloat16, requires_grad=True)
        k1 = torch.randn(1, 32, hq, dk, dtype=torch.bfloat16, requires_grad=True)
        v1 = torch.randn(1, 32, hv, dv, dtype=torch.bfloat16, requires_grad=True)
        g1 = (-torch.rand(1, 32, hv, dk, dtype=torch.float32)).requires_grad_(True)
        b1 = torch.rand(1, 32, hv, dk, dtype=torch.float32, requires_grad=True)
        o_bf, _ = chunk_gdn2(q1, k1, v1, g1, erase_b=b1, write_w=w_bf16)
        assert mock.fwd_calls[-1].write_w_ptr != w_bf16.data_ptr()
        o_bf.float().sum().backward()
        assert w_bf16.grad is not None and w_bf16.grad.dtype == torch.bfloat16

        # 3. 3D varlen chunk_gdn2 autograd
        cu_list = [0, 33, 65]
        cu = torch.tensor(cu_list, dtype=torch.int64)
        qv = torch.randn(65, hq, dk, dtype=torch.bfloat16, requires_grad=True)
        kv = torch.randn(65, hq, dk, dtype=torch.bfloat16, requires_grad=True)
        vv = torch.randn(65, hv, dv, dtype=torch.bfloat16, requires_grad=True)
        gv = (-torch.rand(65, hv, dk, dtype=torch.float32)).requires_grad_(True)
        bv = torch.rand(65, hv, dk, dtype=torch.float32, requires_grad=True)
        wv = torch.rand(65, hv, dv, dtype=torch.float32, requires_grad=True)
        ov, _ = chunk_gdn2(qv, kv, vv, gv, bv, wv, cu_seqlens=cu, host_cu_seqlens=cu_list, safe_gate=True)
        assert ov.shape == (65, hv, dv)
        assert mock.fwd_calls[-1].topo.is_varlen == 1 and mock.fwd_calls[-1].topo.total_chunks == 3
        ov.float().sum().backward()
        assert wv.grad is not None and wv.grad.shape == (65, hv, dv)

        # 4. fused_recurrent_gdn2: dense T=1/T=4 -> recurrent_run (0 B WS); T=33 or grad -> chunk_gdn2
        rec_before = len(mock.rec_calls)
        fwd_before = len(mock.fwd_calls)
        h_in = torch.randn(2, hv, dk, dv, dtype=torch.float32)
        qr = torch.randn(2, 1, hq, dk, dtype=torch.bfloat16)
        kr = torch.randn(2, 1, hq, dk, dtype=torch.bfloat16)
        vr = torch.randn(2, 1, hv, dv, dtype=torch.bfloat16)
        gr = -torch.rand(2, 1, hv, dk, dtype=torch.float32)
        br = torch.rand(2, 1, hv, dk, dtype=torch.float32)
        wr = torch.rand(2, 1, hv, dv, dtype=torch.float32)

        o_r1, ht_r1 = fused_recurrent_gdn2(
            qr,
            kr,
            vr,
            gr,
            br,
            wr,
            initial_state=h_in,
            output_final_state=True,
            inplace_final_state=False,
            safe_gate=True,
            allow_neg_eigval=True,
            fuse_beta_sigmoid=True,
            use_qk_l2norm=True,
        )
        assert len(mock.rec_calls) == rec_before + 1 and len(mock.fwd_calls) == fwd_before
        assert o_r1.shape == (2, 1, hv, dv) and ht_r1 is not None and ht_r1.data_ptr() != h_in.data_ptr()
        rp = mock.rec_calls[-1]
        assert rp.variant == int(HcuLaVariant.GDN2)
        assert (rp.flags & expected_flags) == expected_flags
        assert rp.write_w_ptr == wr.data_ptr()
        assert rp.state_in_ptr == h_in.data_ptr()
        assert rp.state_out_ptr == ht_r1.data_ptr()
        assert rp.commit_final_to_pool == 1

        # inplace_final_state=True mutates h_in in-place
        _, ht_ip = fused_recurrent_gdn2(
            qr, kr, vr, gr, br, wr, initial_state=h_in, output_final_state=True, inplace_final_state=True
        )
        assert ht_ip is h_in and mock.rec_calls[-1].state_out_ptr == h_in.data_ptr()

        # initial_state=None passes zeroed has_initial_state mask
        o_no_h, ht_no_h = fused_recurrent_gdn2(qr, kr, vr, gr, br, wr, initial_state=None, output_final_state=False)
        assert o_no_h.shape == (2, 1, hv, dv) and ht_no_h is None
        assert mock.rec_calls[-1].state_in_ptr is None and mock.rec_calls[-1].d_has_initial_state is not None
        assert mock.rec_calls[-1].commit_final_to_pool == 0

        # T=4 dense chain -> recurrent_run
        o_r4, ht_r4 = fused_recurrent_gdn2(
            torch.randn(2, 4, hq, dk, dtype=torch.bfloat16),
            torch.randn(2, 4, hq, dk, dtype=torch.bfloat16),
            torch.randn(2, 4, hv, dv, dtype=torch.bfloat16),
            -torch.rand(2, 4, hv, dk, dtype=torch.float32),
            torch.rand(2, 4, hv, dk, dtype=torch.float32),
            torch.rand(2, 4, hv, dv, dtype=torch.float32),
            initial_state=None,
            output_final_state=True,
        )
        assert o_r4.shape == (2, 4, hv, dv) and ht_r4 is not None and mock.rec_calls[-1].query_tokens_per_seq == 4

        # requires_grad=True -> seamlessly delegates to chunk_gdn2 autograd
        fwd_before = len(mock.fwd_calls)
        qr_g = qr.clone().requires_grad_(True)
        wr_g = wr.clone().requires_grad_(True)
        o_rg, _ = fused_recurrent_gdn2(qr_g, kr, vr, gr, br, wr_g, safe_gate=True)
        assert len(mock.fwd_calls) == fwd_before + 1
        o_rg.float().sum().backward()
        assert qr_g.grad is not None and wr_g.grad is not None

        # 5. SGLang GDN-2 EXTEND, zero-copy strided DECODE, and EAGLE TARGET_VERIFY
        min_slot = hv * dk * dv
        pool = MambaPool.allocate(8, hv, dk, dv, dtype=torch.bfloat16, slot_stride_elems=min_slot + 256)
        adapter = HybridLinearAttnAdapter(
            variant="gdn2",
            safe_gate=True,
            allow_neg_eigval=True,
            fuse_beta_sigmoid=True,
            use_qk_l2norm=True,
        )
        w_ext = torch.randn(65, hv, dv, dtype=torch.float32)
        o_ext = adapter.extend(
            torch.randn(65, hq, dk, dtype=torch.bfloat16),
            torch.randn(65, hq, dk, dtype=torch.bfloat16),
            torch.randn(65, hv, dv, dtype=torch.bfloat16),
            -torch.rand(65, hv, dk, dtype=torch.float32),
            torch.randn(65, hv, dk, dtype=torch.float32),
            write_w=w_ext,
            ssm_states=pool,
            cache_indices=torch.tensor([3, -1], dtype=torch.int32),
            cu_seqlens=cu,
            host_cu_seqlens=cu_list,
            has_initial_state=torch.tensor([1, 0], dtype=torch.uint8),
        )
        assert o_ext.shape == (65, hv, dv)
        fp_ext = mock.fwd_calls[-1]
        assert fp_ext.variant == int(HcuLaVariant.GDN2)
        assert fp_ext.write_w_ptr == w_ext.data_ptr()
        assert (fp_ext.flags & expected_flags) == expected_flags
        assert (fp_ext.flags & int(HcuLaFlags.FUSE_RAW_GATE)) == 0
        assert fp_ext.topo.d_has_initial_state is not None and fp_ext.topo.state_slot_stride_elems == min_slot + 256

        fused_qkv = torch.randn(4, (hq + hq + hv) * dk, dtype=torch.bfloat16)
        q_s = fused_qkv[:, : hq * dk].view(4, hq, dk)
        k_s = fused_qkv[:, hq * dk : 2 * hq * dk].view(4, hq, dk)
        v_s = fused_qkv[:, 2 * hq * dk :].view(4, hv, dv)
        w_dec = torch.randn(4, hv, dv, dtype=torch.float32)
        o_dec = adapter.decode(
            q_s,
            k_s,
            v_s,
            -torch.rand(4, hv, dk, dtype=torch.float32),
            torch.randn(4, hv, dk, dtype=torch.float32),
            write_w=w_dec,
            ssm_states=pool,
            cache_indices=torch.tensor([2, 0, -1, 5], dtype=torch.int32),
            has_initial_state=torch.tensor([1, 0, 1, 1], dtype=torch.uint8),
        )
        assert o_dec.shape == (4, hv, dv)
        rp_dec = mock.rec_calls[-1]
        assert rp_dec.variant == int(HcuLaVariant.GDN2)
        assert rp_dec.q_ptr == q_s.data_ptr() and rp_dec.write_w_ptr == w_dec.data_ptr()
        assert rp_dec.q_row_stride_elems == (hq + hq + hv) * dk
        assert rp_dec.state_slot_stride_elems == min_slot + 256
        assert (rp_dec.flags & expected_flags) == expected_flags

        inter = torch.empty(4, 5, hv, dk, dv, dtype=torch.float32)
        parents = torch.tensor([[-1, 0, 0, 1, 2]] * 4, dtype=torch.int32)
        w_ver = torch.randn(4, 5, hv, dv, dtype=torch.float32)
        o_ver = adapter.target_verify(
            torch.randn(4, 5, hq, dk, dtype=torch.bfloat16),
            torch.randn(4, 5, hq, dk, dtype=torch.bfloat16),
            torch.randn(4, 5, hv, dv, dtype=torch.bfloat16),
            -torch.rand(4, 5, hv, dk, dtype=torch.float32),
            torch.randn(4, 5, hv, dk, dtype=torch.float32),
            write_w=w_ver,
            ssm_states=pool,
            cache_indices=torch.tensor([2, 0, -1, 5], dtype=torch.int32),
            parent_token_idx=parents,
            intermediate_states_out=inter,
            commit_final_to_pool=False,
        )
        assert o_ver.shape == (4, 5, hv, dv)
        rp_ver = mock.rec_calls[-1]
        assert rp_ver.variant == int(HcuLaVariant.GDN2)
        assert rp_ver.query_tokens_per_seq == 5 and rp_ver.commit_final_to_pool == 0
        assert rp_ver.write_w_ptr == w_ver.data_ptr() and rp_ver.d_parent_token_idx == parents.data_ptr()
        assert rp_ver.intermediate_states_out_ptr == inter.data_ptr()

        # 6. torch.compile(backend="eager", fullgraph=True) for chunk_gdn2, fused_recurrent_gdn2, & SGLang GDN-2
        compiled_chunk_gdn2 = torch.compile(chunk_gdn2, backend="eager", fullgraph=True)
        qc = torch.randn(1, 32, hq, dk, dtype=torch.bfloat16, requires_grad=True)
        kc = torch.randn(1, 32, hq, dk, dtype=torch.bfloat16, requires_grad=True)
        vc = torch.randn(1, 32, hv, dv, dtype=torch.bfloat16, requires_grad=True)
        gc_t = (-torch.rand(1, 32, hv, dk, dtype=torch.float32)).requires_grad_(True)
        bc = torch.randn(1, 32, hv, dk, dtype=torch.float32, requires_grad=True)
        wc = torch.randn(1, 32, hv, dv, dtype=torch.float32, requires_grad=True)
        hc = torch.randn(1, hv, dk, dv, dtype=torch.float32, requires_grad=True)
        oc, htc = compiled_chunk_gdn2(
            qc,
            kc,
            vc,
            gc_t,
            bc,
            wc,
            safe_gate=True,
            allow_neg_eigval=True,
            fuse_beta_sigmoid=True,
            use_qk_l2norm=True,
            initial_state=hc,
            output_final_state=True,
        )
        assert oc.shape == (1, 32, hv, dv) and htc is not None
        (oc.float().sum() + htc.sum()).backward()
        for inp in (qc, kc, vc, gc_t, bc, wc, hc):
            assert inp.grad is not None and inp.grad.shape == inp.shape

        compiled_rec_gdn2 = torch.compile(fused_recurrent_gdn2, backend="eager", fullgraph=True)
        or_c, htr_c = compiled_rec_gdn2(
            qr, kr, vr, gr, br, wr, initial_state=h_in, output_final_state=True, safe_gate=True
        )
        assert or_c.shape == (2, 1, hv, dv) and htr_c is not None

        def run_sglang_gdn2_dec(qd, kd, vd, gd, bd, wd, pool_t, idx):
            return adapter.decode(qd, kd, vd, gd, bd, write_w=wd, ssm_states=pool_t, cache_indices=idx)

        compiled_sgl_dec = torch.compile(run_sglang_gdn2_dec, backend="eager", fullgraph=True)
        os_d = compiled_sgl_dec(
            torch.randn(2, hq, dk, dtype=torch.bfloat16),
            torch.randn(2, hq, dk, dtype=torch.bfloat16),
            torch.randn(2, hv, dv, dtype=torch.bfloat16),
            -torch.rand(2, hv, dk, dtype=torch.float32),
            torch.randn(2, hv, dk, dtype=torch.float32),
            torch.randn(2, hv, dv, dtype=torch.float32),
            pool.ssm_states,
            torch.tensor([0, 3], dtype=torch.int32),
        )
        assert os_d.shape == (2, hv, dv)
    finally:
        set_library(prev)
