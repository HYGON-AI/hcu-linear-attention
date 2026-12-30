# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Pure-Python ctypes bindings for the Torch-free C11 ABI (`include/hcu_la_c_api.h`).

This module deliberately has ZERO C++ extension or compile-time PyTorch dependency:
it mirrors every constant, enum, bitflag, struct, and function exported by
`libhcu_linear_attn.so` with runtime `sizeof` and `HCU_LA_ABI_VERSION` checks.
"""
from __future__ import annotations

import atexit
import ctypes
import os
import sys
from enum import IntEnum, IntFlag
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, Union

HCU_LA_ABI_VERSION: int = 1
HCU_LA_CHUNK_SIZE: int = 32
HCU_LA_MAX_VERIFY_TOKENS: int = 16


class HcuLaStatus(IntEnum):
    SUCCESS = 0
    INVALID_VALUE = 1
    UNSUPPORTED = 2
    HIP_ERROR = 4


class HcuLaVariant(IntEnum):
    INVALID = 0
    GDN = 1
    KDA = 2
    MAMBA2 = 3
    GDP = 4
    GDN2 = 5


class HcuLaCkptMode(IntEnum):
    NONE_RECOMPUTE = 0
    FACTORS_ONLY = 1
    FULL_WITH_H = 2


class HcuLaFlags(IntFlag):
    NONE = 0
    STATE_V_FIRST = 1 << 0
    USE_QK_L2NORM = 1 << 1
    FUSE_RAW_GATE = 1 << 2
    FUSE_BETA_SIGMOID = 1 << 3
    ALLOW_NEG_EIGVAL = 1 << 4
    SAFE_GATE = 1 << 5
    PAGED_INIT_STATE = 1 << 6
    PAGED_FINAL_STATE = 1 << 7
    INIT_STATE_BF16 = 1 << 8
    FINAL_STATE_BF16 = 1 << 9
    INTERMEDIATE_STATE_BF16 = 1 << 10
    AUTO_CP = 1 << 11
    LITERAL_ZERO_SCALE = 1 << 12


class HcuLaSuperDecodeFlags(IntFlag):
    NONE = 0
    CONV_SILU = 1 << 0
    USE_QK_L2NORM = 1 << 1
    NORM_BEFORE_GATE = 1 << 2
    SSM_IS_BF16 = 1 << 3
    CONV_STATE_IS_FP32 = 1 << 4
    CONV_W_IS_FP32 = 1 << 5
    CONV_BIAS_IS_FP32 = 1 << 6
    AB_IS_FP32 = 1 << 7
    DT_BIAS_IS_FP32 = 1 << 8
    NORM_W_IS_FP32 = 1 << 9
    NORM_W_SHARED = 1 << 10
    IDX_IS_I32 = 1 << 11
    SKIP_CONV = 1 << 12


ALL_VALID_FLAGS: int = int(
    HcuLaFlags.STATE_V_FIRST
    | HcuLaFlags.USE_QK_L2NORM
    | HcuLaFlags.FUSE_RAW_GATE
    | HcuLaFlags.FUSE_BETA_SIGMOID
    | HcuLaFlags.ALLOW_NEG_EIGVAL
    | HcuLaFlags.SAFE_GATE
    | HcuLaFlags.PAGED_INIT_STATE
    | HcuLaFlags.PAGED_FINAL_STATE
    | HcuLaFlags.INIT_STATE_BF16
    | HcuLaFlags.FINAL_STATE_BF16
    | HcuLaFlags.INTERMEDIATE_STATE_BF16
    | HcuLaFlags.AUTO_CP
    | HcuLaFlags.LITERAL_ZERO_SCALE
)


_VARIANT_ALIASES: Dict[str, HcuLaVariant] = {
    "gdn": HcuLaVariant.GDN,
    "gated_delta_net": HcuLaVariant.GDN,
    "gated_delta_rule": HcuLaVariant.GDN,
    "kda": HcuLaVariant.KDA,
    "kimi_delta_attention": HcuLaVariant.KDA,
    "mamba2": HcuLaVariant.MAMBA2,
    "mamba-2": HcuLaVariant.MAMBA2,
    "ssd": HcuLaVariant.MAMBA2,
    "gdp": HcuLaVariant.GDP,
    "gated_delta_product": HcuLaVariant.GDP,
    "gdn2": HcuLaVariant.GDN2,
    "gdn-2": HcuLaVariant.GDN2,
    "gdn_2": HcuLaVariant.GDN2,
    "gated_delta_net_2": HcuLaVariant.GDN2,
}

_CKPT_MODE_ALIASES: Dict[str, HcuLaCkptMode] = {
    "none": HcuLaCkptMode.NONE_RECOMPUTE,
    "none_recompute": HcuLaCkptMode.NONE_RECOMPUTE,
    "recompute": HcuLaCkptMode.NONE_RECOMPUTE,
    "i3": HcuLaCkptMode.NONE_RECOMPUTE,
    "factors": HcuLaCkptMode.FACTORS_ONLY,
    "factors_only": HcuLaCkptMode.FACTORS_ONLY,
    "i0": HcuLaCkptMode.FACTORS_ONLY,
    "full": HcuLaCkptMode.FULL_WITH_H,
    "full_with_h": HcuLaCkptMode.FULL_WITH_H,
}


def resolve_variant(variant: Union[int, str, HcuLaVariant]) -> HcuLaVariant:
    if isinstance(variant, HcuLaVariant):
        return variant
    if isinstance(variant, int) and not isinstance(variant, bool):
        return HcuLaVariant(variant)
    if isinstance(variant, str):
        key = variant.strip().lower()
        if key in _VARIANT_ALIASES:
            return _VARIANT_ALIASES[key]
    raise ValueError(f"Unsupported linear-attention variant: {variant!r}")


def resolve_ckpt_mode(mode: Union[int, str, HcuLaCkptMode]) -> HcuLaCkptMode:
    if isinstance(mode, HcuLaCkptMode):
        return mode
    if isinstance(mode, int) and not isinstance(mode, bool):
        return HcuLaCkptMode(mode)
    if isinstance(mode, str):
        key = mode.strip().lower()
        if key in _CKPT_MODE_ALIASES:
            return _CKPT_MODE_ALIASES[key]
    raise ValueError(f"Unsupported checkpoint mode: {mode!r}")


class HcuLaTopology(ctypes.Structure):
    _fields_ = [
        ("batch_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
        ("num_sequences", ctypes.c_int),
        ("total_chunks", ctypes.c_int),
        ("num_query_heads", ctypes.c_int),
        ("num_value_heads", ctypes.c_int),
        ("head_dim_k", ctypes.c_int),
        ("head_dim_v", ctypes.c_int),
        ("householder_steps", ctypes.c_int),
        ("is_varlen", ctypes.c_int),
        ("cache_indices_is_i64", ctypes.c_int),
        ("num_xcds", ctypes.c_int),
        ("execution_cu_limit", ctypes.c_int),
        ("reserved_pad0", ctypes.c_int),
        ("host_cu_seqlens", ctypes.c_void_p),
        ("d_cu_seqlens", ctypes.c_void_p),
        ("d_chunk_offsets", ctypes.c_void_p),
        ("d_cache_indices", ctypes.c_void_p),
        ("d_has_initial_state", ctypes.c_void_p),
        ("state_slot_stride_elems", ctypes.c_int64),
        ("num_state_slots", ctypes.c_int64),
    ]


class HcuLaGateFusion(ctypes.Structure):
    _fields_ = [
        ("scale", ctypes.c_float),
        ("l2norm_eps", ctypes.c_float),
        ("softplus_beta", ctypes.c_float),
        ("softplus_threshold", ctypes.c_float),
        ("lower_bound", ctypes.c_float),
        ("dt_bias_is_bf16", ctypes.c_int),
        ("gating_input_is_fp32", ctypes.c_int),
        ("d_skip_per_channel", ctypes.c_int),
        ("a_log_ptr", ctypes.c_void_p),
        ("dt_bias_ptr", ctypes.c_void_p),
        ("raw_a_ptr", ctypes.c_void_p),
        ("raw_b_ptr", ctypes.c_void_p),
        ("d_skip_ptr", ctypes.c_void_p),
        ("z_gate_ptr", ctypes.c_void_p),
    ]


class HcuLaFwdParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("variant", ctypes.c_int),
        ("ckpt_mode", ctypes.c_int),
        ("flags", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("topo", HcuLaTopology),
        ("fusion", HcuLaGateFusion),
        ("q_ptr", ctypes.c_void_p),
        ("k_ptr", ctypes.c_void_p),
        ("v_ptr", ctypes.c_void_p),
        ("decay_g_ptr", ctypes.c_void_p),
        ("beta_ptr", ctypes.c_void_p),
        ("write_w_ptr", ctypes.c_void_p),
        ("initial_state_ptr", ctypes.c_void_p),
        ("o_ptr", ctypes.c_void_p),
        ("final_state_ptr", ctypes.c_void_p),
        ("saved_factor0_ptr", ctypes.c_void_p),
        ("saved_factor1_ptr", ctypes.c_void_p),
        ("saved_h_ptr", ctypes.c_void_p),
        ("cp_h0_ptr", ctypes.c_void_p),
        ("cp_h0_bytes", ctypes.c_size_t),
        ("workspace_ptr", ctypes.c_void_p),
        ("workspace_bytes", ctypes.c_size_t),
    ]


class HcuLaBwdParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("variant", ctypes.c_int),
        ("ckpt_mode", ctypes.c_int),
        ("flags", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("topo", HcuLaTopology),
        ("fusion", HcuLaGateFusion),
        ("q_ptr", ctypes.c_void_p),
        ("k_ptr", ctypes.c_void_p),
        ("v_ptr", ctypes.c_void_p),
        ("decay_g_ptr", ctypes.c_void_p),
        ("beta_ptr", ctypes.c_void_p),
        ("write_w_ptr", ctypes.c_void_p),
        ("dout_ptr", ctypes.c_void_p),
        ("initial_state_ptr", ctypes.c_void_p),
        ("dht_ptr", ctypes.c_void_p),
        ("saved_factor0_ptr", ctypes.c_void_p),
        ("saved_factor1_ptr", ctypes.c_void_p),
        ("saved_h_ptr", ctypes.c_void_p),
        ("cp_h0_ptr", ctypes.c_void_p),
        ("cp_h0_bytes", ctypes.c_size_t),
        ("dq_ptr", ctypes.c_void_p),
        ("dk_ptr", ctypes.c_void_p),
        ("dv_ptr", ctypes.c_void_p),
        ("dg_ptr", ctypes.c_void_p),
        ("dbeta_ptr", ctypes.c_void_p),
        ("dw_ptr", ctypes.c_void_p),
        ("dz_ptr", ctypes.c_void_p),
        ("dd_skip_ptr", ctypes.c_void_p),
        ("dh0_ptr", ctypes.c_void_p),
        ("dqkv_is_fp32", ctypes.c_int),
        ("reserved1", ctypes.c_int),
        ("workspace_ptr", ctypes.c_void_p),
        ("workspace_bytes", ctypes.c_size_t),
    ]


class HcuLaRecurrentParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("variant", ctypes.c_int),
        ("flags", ctypes.c_uint32),
        ("batch_size", ctypes.c_int),
        ("query_tokens_per_seq", ctypes.c_int),
        ("num_query_heads", ctypes.c_int),
        ("num_value_heads", ctypes.c_int),
        ("head_dim_k", ctypes.c_int),
        ("head_dim_v", ctypes.c_int),
        ("householder_steps", ctypes.c_int),
        ("cache_indices_is_i64", ctypes.c_int),
        ("commit_final_to_pool", ctypes.c_int),
        ("num_xcds", ctypes.c_int),
        ("fusion", HcuLaGateFusion),
        ("q_row_stride_elems", ctypes.c_int64),
        ("k_row_stride_elems", ctypes.c_int64),
        ("v_row_stride_elems", ctypes.c_int64),
        ("state_slot_stride_elems", ctypes.c_int64),
        ("num_state_slots", ctypes.c_int64),
        ("d_cache_indices", ctypes.c_void_p),
        ("d_write_cache_indices", ctypes.c_void_p),
        ("d_has_initial_state", ctypes.c_void_p),
        ("d_parent_token_idx", ctypes.c_void_p),
        ("q_ptr", ctypes.c_void_p),
        ("k_ptr", ctypes.c_void_p),
        ("v_ptr", ctypes.c_void_p),
        ("decay_g_ptr", ctypes.c_void_p),
        ("beta_ptr", ctypes.c_void_p),
        ("write_w_ptr", ctypes.c_void_p),
        ("state_in_ptr", ctypes.c_void_p),
        ("o_ptr", ctypes.c_void_p),
        ("state_out_ptr", ctypes.c_void_p),
        ("intermediate_states_out_ptr", ctypes.c_void_p),
    ]


class HcuLaSuperDecodeParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("variant", ctypes.c_int),
        ("flags", ctypes.c_uint32),
        ("q_ptr", ctypes.c_void_p),
        ("k_ptr", ctypes.c_void_p),
        ("v_ptr", ctypes.c_void_p),
        ("z_ptr", ctypes.c_void_p),
        ("a_ptr", ctypes.c_void_p),
        ("b_ptr", ctypes.c_void_p),
        ("a_log_ptr", ctypes.c_void_p),
        ("dt_bias_ptr", ctypes.c_void_p),
        ("conv_state_ptr", ctypes.c_void_p),
        ("conv_weight_ptr", ctypes.c_void_p),
        ("conv_bias_ptr", ctypes.c_void_p),
        ("ssm_state_ptr", ctypes.c_void_p),
        ("norm_weight_ptr", ctypes.c_void_p),
        ("cache_indices_ptr", ctypes.c_void_p),
        ("out_ptr", ctypes.c_void_p),
        ("q_row_stride_elems", ctypes.c_int64),
        ("k_row_stride_elems", ctypes.c_int64),
        ("v_row_stride_elems", ctypes.c_int64),
        ("z_row_stride_elems", ctypes.c_int64),
        ("a_row_stride_elems", ctypes.c_int64),
        ("b_row_stride_elems", ctypes.c_int64),
        ("out_row_stride_elems", ctypes.c_int64),
        ("conv_state_slot_stride_elems", ctypes.c_int64),
        ("conv_state_dim_stride_elems", ctypes.c_int64),
        ("conv_state_tok_stride_elems", ctypes.c_int64),
        ("conv_w_dim_stride_elems", ctypes.c_int64),
        ("conv_w_tok_stride_elems", ctypes.c_int64),
        ("ssm_slot_stride_elems", ctypes.c_int64),
        ("batch_size", ctypes.c_int),
        ("num_query_heads", ctypes.c_int),
        ("num_value_heads", ctypes.c_int),
        ("num_state_slots", ctypes.c_int),
        ("conv_width", ctypes.c_int),
        ("num_xcds", ctypes.c_int),
        ("scale", ctypes.c_float),
        ("l2norm_eps", ctypes.c_float),
        ("rms_eps", ctypes.c_float),
        ("reserved0", ctypes.c_uint32),
    ]


EXPECTED_STRUCT_SIZES: Dict[type, int] = {
    HcuLaTopology: 112,
    HcuLaGateFusion: 80,
    HcuLaFwdParams: 344,
    HcuLaBwdParams: 424,
    HcuLaRecurrentParams: 288,
    HcuLaSuperDecodeParams: 280,
}

EXPECTED_FIELD_OFFSETS: Dict[Tuple[type, str], int] = {
    (HcuLaTopology, "batch_size"): 0,
    (HcuLaTopology, "host_cu_seqlens"): 56,
    (HcuLaTopology, "state_slot_stride_elems"): 96,
    (HcuLaTopology, "num_state_slots"): 104,
    (HcuLaGateFusion, "scale"): 0,
    (HcuLaGateFusion, "dt_bias_is_bf16"): 20,
    (HcuLaGateFusion, "a_log_ptr"): 32,
    (HcuLaGateFusion, "z_gate_ptr"): 72,
    (HcuLaFwdParams, "struct_size"): 0,
    (HcuLaFwdParams, "topo"): 24,
    (HcuLaFwdParams, "fusion"): 136,
    (HcuLaFwdParams, "q_ptr"): 216,
    (HcuLaFwdParams, "write_w_ptr"): 256,
    (HcuLaFwdParams, "o_ptr"): 272,
    (HcuLaFwdParams, "cp_h0_bytes"): 320,
    (HcuLaFwdParams, "workspace_ptr"): 328,
    (HcuLaFwdParams, "workspace_bytes"): 336,
    (HcuLaBwdParams, "topo"): 24,
    (HcuLaBwdParams, "fusion"): 136,
    (HcuLaBwdParams, "q_ptr"): 216,
    (HcuLaBwdParams, "write_w_ptr"): 256,
    (HcuLaBwdParams, "saved_factor0_ptr"): 288,
    (HcuLaBwdParams, "cp_h0_bytes"): 320,
    (HcuLaBwdParams, "dq_ptr"): 328,
    (HcuLaBwdParams, "dw_ptr"): 368,
    (HcuLaBwdParams, "dqkv_is_fp32"): 400,
    (HcuLaBwdParams, "workspace_ptr"): 408,
    (HcuLaBwdParams, "workspace_bytes"): 416,
    (HcuLaRecurrentParams, "batch_size"): 16,
    (HcuLaRecurrentParams, "fusion"): 56,
    (HcuLaRecurrentParams, "q_row_stride_elems"): 136,
    (HcuLaRecurrentParams, "d_cache_indices"): 176,
    (HcuLaRecurrentParams, "q_ptr"): 208,
    (HcuLaRecurrentParams, "write_w_ptr"): 248,
    (HcuLaRecurrentParams, "o_ptr"): 264,
    (HcuLaRecurrentParams, "intermediate_states_out_ptr"): 280,
    (HcuLaSuperDecodeParams, "struct_size"): 0,
    (HcuLaSuperDecodeParams, "q_ptr"): 16,
    (HcuLaSuperDecodeParams, "out_ptr"): 128,
    (HcuLaSuperDecodeParams, "q_row_stride_elems"): 136,
    (HcuLaSuperDecodeParams, "ssm_slot_stride_elems"): 232,
    (HcuLaSuperDecodeParams, "batch_size"): 240,
    (HcuLaSuperDecodeParams, "rms_eps"): 272,
    (HcuLaSuperDecodeParams, "reserved0"): 276,
}


def assert_abi_layout() -> None:
    """Verify ctypes struct sizes and offsets match `include/hcu_la_c_api.h` static_asserts."""
    if ctypes.sizeof(ctypes.c_void_p) != 8 or ctypes.sizeof(ctypes.c_size_t) != 8:
        raise RuntimeError(
            f"hcu_linear_attn requires a 64-bit LP64 runtime "
            f"(sizeof(void*)={ctypes.sizeof(ctypes.c_void_p)}, sizeof(size_t)={ctypes.sizeof(ctypes.c_size_t)})"
        )
    for cls, expected in EXPECTED_STRUCT_SIZES.items():
        actual = ctypes.sizeof(cls)
        if actual != expected:
            raise AssertionError(
                f"C11 ABI size mismatch for {cls.__name__}: ctypes.sizeof={actual}, expected={expected}"
            )
    for (cls, field_name), expected_off in EXPECTED_FIELD_OFFSETS.items():
        actual_off = getattr(cls, field_name).offset
        if actual_off != expected_off:
            raise AssertionError(
                f"C11 ABI offset mismatch for {cls.__name__}.{field_name}: "
                f"offset={actual_off}, expected={expected_off}"
            )


assert_abi_layout()


class HcuLaError(RuntimeError):
    """Exception raised when a C11 `hcu_la_*` entrypoint returns a non-SUCCESS status."""

    def __init__(self, status: int, status_name: str, context: str = "") -> None:
        self.status = int(status)
        self.status_name = status_name
        prefix = f"{context}: " if context else ""
        super().__init__(f"{prefix}{status_name} ({self.status})")


_SUPPORTED_ARCHES: Tuple[str, ...] = ("gfx938", "gfx936")


def _default_lib_names() -> Tuple[str, ...]:
    if sys.platform == "darwin":
        return ("libhcu_linear_attn.dylib", "libhcu_linear_attn.so")
    return ("libhcu_linear_attn.so",)


def _normalize_arch(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    token = raw.strip().lower().split(":", 1)[0]
    if token in ("938", "936"):
        return f"gfx{token}"
    return token or None


def _detect_arch_from_kfd() -> Optional[str]:
    nodes_root = Path("/sys/class/kfd/kfd/topology/nodes")
    if not nodes_root.is_dir():
        return None
    gpu_arches = []
    for node in sorted(nodes_root.iterdir()):
        props = node / "properties"
        if not props.is_file():
            continue
        try:
            text = props.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line in text.splitlines():
            if line.startswith("gfx_target_version "):
                try:
                    val = int(line.split()[1])
                except (IndexError, ValueError):
                    break
                if val > 0:
                    major = val // 10000
                    minor = (val // 100) % 100
                    step = val % 100
                    gpu_arches.append(f"gfx{major}{minor}{step}")
                break
    if not gpu_arches:
        return None
    vis = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("ROCR_VISIBLE_DEVICES") or ""
    if vis.strip():
        first = vis.split(",")[0].strip()
        if first.isdigit():
            idx = int(first)
            if 0 <= idx < len(gpu_arches):
                return gpu_arches[idx]
    unique = set(gpu_arches)
    if len(unique) == 1:
        return gpu_arches[0]
    return gpu_arches[0]


def _detect_hcu_arch(*, allow_torch_import: bool = False) -> Optional[str]:
    env_arch = _normalize_arch(os.environ.get("HCU_LA_ARCH"))
    if env_arch:
        return env_arch

    torch_mod = sys.modules.get("torch")
    if torch_mod is None and allow_torch_import:
        try:
            import torch as torch_mod  # type: ignore[no-redef]
        except Exception:
            torch_mod = None
    if torch_mod is not None:
        try:
            if getattr(getattr(torch_mod, "version", None), "hip", None) and torch_mod.cuda.is_available():
                dev = torch_mod.cuda.current_device()
                gcn = getattr(torch_mod.cuda.get_device_properties(dev), "gcnArchName", "")
                arch = _normalize_arch(gcn)
                if arch:
                    return arch
        except Exception:
            pass

    return _detect_arch_from_kfd()


def discover_library_path(lib_path: Optional[Union[str, os.PathLike[str]]] = None) -> str:
    """Locate `libhcu_linear_attn.so` via explicit arg, `HCU_LA_LIB_PATH`, bundled arch dirs, or build dirs."""
    searched = []

    if lib_path is not None:
        p = Path(lib_path).expanduser()
        if p.is_file():
            return str(p.resolve())
        raise FileNotFoundError(f"Explicit libhcu_linear_attn path does not exist: {p}")

    env_path = os.environ.get("HCU_LA_LIB_PATH", "").strip()
    if env_path:
        p = Path(env_path).expanduser()
        if p.is_file():
            return str(p.resolve())
        raise FileNotFoundError(f"HCU_LA_LIB_PATH points to a non-existent file: {p}")

    pkg_dir = Path(__file__).resolve().parent
    names = _default_lib_names()

    # Multi-arch wheel layout: `hcu_linear_attn/lib/{gfx938,gfx936}/libhcu_linear_attn.so`
    arch_libs: Dict[str, Path] = {}
    for arch in _SUPPORTED_ARCHES:
        for name in names:
            cand = pkg_dir / "lib" / arch / name
            searched.append(str(cand))
            if cand.is_file():
                arch_libs[arch] = cand.resolve()
                break
    if arch_libs:
        detected = _detect_hcu_arch(allow_torch_import=len(arch_libs) > 1)
        if detected:
            if detected in arch_libs:
                return str(arch_libs[detected])
            raise FileNotFoundError(
                f"Detected HCU architecture '{detected}' is not bundled in this package "
                f"(bundled: {sorted(arch_libs)}). Set HCU_LA_LIB_PATH to override."
            )
        # CPU-only host context: any bundled library shares the identical C11 host validator ABI.
        for arch in _SUPPORTED_ARCHES:
            if arch in arch_libs:
                return str(arch_libs[arch])

    repo_root = pkg_dir.parent.parent
    candidate_dirs = [
        pkg_dir,
        pkg_dir / "lib",
        repo_root / "build",
        repo_root / "build_938",
        repo_root / "build_936",
        repo_root / "build_host",
        repo_root / "build-release",
        Path.cwd() / "build",
        Path.cwd() / "build_host",
    ]
    for d in candidate_dirs:
        for name in names:
            cand = d / name
            searched.append(str(cand))
            if cand.is_file():
                return str(cand.resolve())

    # Fall back to standard dynamic loader lookup if installed on LD_LIBRARY_PATH
    for name in names:
        try:
            ctypes.CDLL(name)
            return name
        except OSError:
            searched.append(name)

    raise FileNotFoundError(
        "Could not locate libhcu_linear_attn shared library. "
        "Set HCU_LA_LIB_PATH=/path/to/libhcu_linear_attn.so or build the C/HIP library first. "
        f"Searched: {searched}"
    )


def get_library_path(lib_path: Optional[Union[str, os.PathLike[str]]] = None) -> Path:
    """Return resolved `Path` to `libhcu_linear_attn.so`."""
    return Path(discover_library_path(lib_path))


def get_include_dir() -> Path:
    """Return directory containing `hcu_la_c_api.h` (bundled wheel or source tree)."""
    pkg_dir = Path(__file__).resolve().parent
    bundled = pkg_dir / "include"
    if (bundled / "hcu_la_c_api.h").is_file():
        return bundled
    repo_inc = pkg_dir.parent.parent / "include"
    return repo_inc


def get_build_info() -> Optional[str]:
    """Return contents of bundled `BUILD_INFO.txt` if present in a wheel install."""
    pkg_dir = Path(__file__).resolve().parent
    info_path = pkg_dir / "lib" / "BUILD_INFO.txt"
    if info_path.is_file():
        return info_path.read_text(encoding="utf-8")
    return None


def _configure_cdll_signatures(raw: ctypes.CDLL) -> None:
    fwd_p = ctypes.POINTER(HcuLaFwdParams)
    bwd_p = ctypes.POINTER(HcuLaBwdParams)
    rec_p = ctypes.POINTER(HcuLaRecurrentParams)
    sdec_p = ctypes.POINTER(HcuLaSuperDecodeParams)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    int_p = ctypes.POINTER(ctypes.c_int)

    raw.hcu_la_fwd_params_init.argtypes = [fwd_p]
    raw.hcu_la_fwd_params_init.restype = None

    raw.hcu_la_fwd_validate.argtypes = [fwd_p]
    raw.hcu_la_fwd_validate.restype = ctypes.c_int

    raw.hcu_la_fwd_workspace_bytes.argtypes = [fwd_p]
    raw.hcu_la_fwd_workspace_bytes.restype = ctypes.c_size_t

    raw.hcu_la_fwd_cp_cache_bytes.argtypes = [fwd_p]
    raw.hcu_la_fwd_cp_cache_bytes.restype = ctypes.c_size_t

    raw.hcu_la_fwd_bind_workspace.argtypes = [fwd_p, ctypes.c_void_p, ctypes.c_size_t]
    raw.hcu_la_fwd_bind_workspace.restype = ctypes.c_int

    raw.hcu_la_fwd_run.argtypes = [fwd_p, ctypes.c_void_p]
    raw.hcu_la_fwd_run.restype = ctypes.c_int

    raw.hcu_la_fwd_strided_run.argtypes = [
        fwd_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    raw.hcu_la_fwd_strided_run.restype = ctypes.c_int

    raw.hcu_la_bwd_params_init.argtypes = [bwd_p]
    raw.hcu_la_bwd_params_init.restype = None

    raw.hcu_la_bwd_validate.argtypes = [bwd_p]
    raw.hcu_la_bwd_validate.restype = ctypes.c_int

    raw.hcu_la_bwd_workspace_bytes.argtypes = [bwd_p]
    raw.hcu_la_bwd_workspace_bytes.restype = ctypes.c_size_t

    raw.hcu_la_bwd_bind_workspace.argtypes = [bwd_p, ctypes.c_void_p, ctypes.c_size_t]
    raw.hcu_la_bwd_bind_workspace.restype = ctypes.c_int

    raw.hcu_la_bwd_run.argtypes = [bwd_p, ctypes.c_void_p]
    raw.hcu_la_bwd_run.restype = ctypes.c_int

    raw.hcu_la_recurrent_params_init.argtypes = [rec_p]
    raw.hcu_la_recurrent_params_init.restype = None

    raw.hcu_la_recurrent_validate.argtypes = [rec_p]
    raw.hcu_la_recurrent_validate.restype = ctypes.c_int

    raw.hcu_la_recurrent_run.argtypes = [rec_p, ctypes.c_void_p]
    raw.hcu_la_recurrent_run.restype = ctypes.c_int

    raw.hcu_la_super_decode_params_init.argtypes = [sdec_p]
    raw.hcu_la_super_decode_params_init.restype = None

    raw.hcu_la_super_decode_validate.argtypes = [sdec_p]
    raw.hcu_la_super_decode_validate.restype = ctypes.c_int

    raw.hcu_la_super_decode_run.argtypes = [sdec_p, ctypes.c_void_p]
    raw.hcu_la_super_decode_run.restype = ctypes.c_int

    raw.hcu_la_rmsnorm_gated_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    raw.hcu_la_rmsnorm_gated_bf16.restype = ctypes.c_int

    raw.hcu_la_rmsnorm_gated_quant_fp8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    raw.hcu_la_rmsnorm_gated_quant_fp8.restype = ctypes.c_int

    raw.hcu_la_qk_l2norm_fwd.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    raw.hcu_la_qk_l2norm_fwd.restype = ctypes.c_int

    raw.hcu_la_qk_l2norm_bwd.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    raw.hcu_la_qk_l2norm_bwd.restype = ctypes.c_int

    raw.hcu_la_prepare_varlen_chunk_offsets.argtypes = [
        i64_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        i64_p,
        int_p,
    ]
    raw.hcu_la_prepare_varlen_chunk_offsets.restype = ctypes.c_int

    raw.hcu_la_release_caches.argtypes = []
    raw.hcu_la_release_caches.restype = None

    raw.hcu_la_status_string.argtypes = [ctypes.c_int]
    raw.hcu_la_status_string.restype = ctypes.c_char_p

    raw.hcu_la_variant_string.argtypes = [ctypes.c_int]
    raw.hcu_la_variant_string.restype = ctypes.c_char_p


class HcuLaLibrary:
    """Typed wrapper around `libhcu_linear_attn.so` with runtime ABI verification."""

    def __init__(self, path: str, cdll: Optional[ctypes.CDLL] = None) -> None:
        self.path = path
        self.raw = cdll if cdll is not None else ctypes.CDLL(path)
        _configure_cdll_signatures(self.raw)
        self.verify_abi()
        atexit.register(self.release_caches)

    def verify_abi(self) -> None:
        """Runtime check that the loaded `.so` matches our struct sizes and ABI v1."""
        assert_abi_layout()

        fwd = HcuLaFwdParams()
        self.raw.hcu_la_fwd_params_init(ctypes.byref(fwd))
        if fwd.struct_size != ctypes.sizeof(HcuLaFwdParams) or fwd.abi_version != HCU_LA_ABI_VERSION:
            raise RuntimeError(
                f"ABI mismatch in {self.path} for HcuLaFwdParams: "
                f"struct_size={fwd.struct_size} (expected {ctypes.sizeof(HcuLaFwdParams)}), "
                f"abi_version={fwd.abi_version} (expected {HCU_LA_ABI_VERSION})"
            )

        bwd = HcuLaBwdParams()
        self.raw.hcu_la_bwd_params_init(ctypes.byref(bwd))
        if bwd.struct_size != ctypes.sizeof(HcuLaBwdParams) or bwd.abi_version != HCU_LA_ABI_VERSION:
            raise RuntimeError(
                f"ABI mismatch in {self.path} for HcuLaBwdParams: "
                f"struct_size={bwd.struct_size} (expected {ctypes.sizeof(HcuLaBwdParams)}), "
                f"abi_version={bwd.abi_version} (expected {HCU_LA_ABI_VERSION})"
            )

        rec = HcuLaRecurrentParams()
        self.raw.hcu_la_recurrent_params_init(ctypes.byref(rec))
        if rec.struct_size != ctypes.sizeof(HcuLaRecurrentParams) or rec.abi_version != HCU_LA_ABI_VERSION:
            raise RuntimeError(
                f"ABI mismatch in {self.path} for HcuLaRecurrentParams: "
                f"struct_size={rec.struct_size} (expected {ctypes.sizeof(HcuLaRecurrentParams)}), "
                f"abi_version={rec.abi_version} (expected {HCU_LA_ABI_VERSION})"
            )

        sdec = HcuLaSuperDecodeParams()
        self.raw.hcu_la_super_decode_params_init(ctypes.byref(sdec))
        if (
            sdec.struct_size != ctypes.sizeof(HcuLaSuperDecodeParams)
            or sdec.abi_version != HCU_LA_ABI_VERSION
        ):
            raise RuntimeError(
                f"ABI mismatch in {self.path} for HcuLaSuperDecodeParams: "
                f"struct_size={sdec.struct_size} (expected {ctypes.sizeof(HcuLaSuperDecodeParams)}), "
                f"abi_version={sdec.abi_version} (expected {HCU_LA_ABI_VERSION})"
            )

        ok_str = self.status_string(HcuLaStatus.SUCCESS)
        if ok_str != "HCU_LA_STATUS_SUCCESS":
            raise RuntimeError(f"Unexpected hcu_la_status_string(0)={ok_str!r} from {self.path}")

    def status_string(self, status: int) -> str:
        raw_str = self.raw.hcu_la_status_string(int(status))
        return raw_str.decode("utf-8") if raw_str else f"HCU_LA_STATUS_{int(status)}"

    def variant_string(self, variant: int) -> str:
        raw_str = self.raw.hcu_la_variant_string(int(variant))
        return raw_str.decode("utf-8") if raw_str else "INVALID"

    def check_status(self, status: int, context: str = "") -> None:
        if int(status) != int(HcuLaStatus.SUCCESS):
            raise HcuLaError(int(status), self.status_string(int(status)), context=context)

    def fwd_params_init(self, params: Optional[HcuLaFwdParams] = None) -> HcuLaFwdParams:
        p = params if params is not None else HcuLaFwdParams()
        self.raw.hcu_la_fwd_params_init(ctypes.byref(p))
        return p

    def fwd_validate(self, params: HcuLaFwdParams) -> HcuLaStatus:
        return HcuLaStatus(int(self.raw.hcu_la_fwd_validate(ctypes.byref(params))))

    def fwd_workspace_bytes(self, params: HcuLaFwdParams) -> int:
        return int(self.raw.hcu_la_fwd_workspace_bytes(ctypes.byref(params)))

    def fwd_cp_cache_bytes(self, params: HcuLaFwdParams) -> int:
        return int(self.raw.hcu_la_fwd_cp_cache_bytes(ctypes.byref(params)))

    def fwd_bind_workspace(self, params: HcuLaFwdParams, workspace_ptr: int, workspace_bytes: int) -> HcuLaStatus:
        return HcuLaStatus(
            int(
                self.raw.hcu_la_fwd_bind_workspace(
                    ctypes.byref(params),
                    ctypes.c_void_p(workspace_ptr if workspace_ptr else 0),
                    ctypes.c_size_t(workspace_bytes),
                )
            )
        )

    def fwd_run(self, params: HcuLaFwdParams, stream: int = 0) -> HcuLaStatus:
        return HcuLaStatus(
            int(self.raw.hcu_la_fwd_run(ctypes.byref(params), ctypes.c_void_p(stream if stream else 0)))
        )

    def fwd_strided_run(
        self,
        params: HcuLaFwdParams,
        q_row_stride_elems: int = 0,
        k_row_stride_elems: int = 0,
        v_row_stride_elems: int = 0,
        stream: int = 0,
    ) -> HcuLaStatus:
        return HcuLaStatus(
            int(
                self.raw.hcu_la_fwd_strided_run(
                    ctypes.byref(params),
                    ctypes.c_int64(q_row_stride_elems),
                    ctypes.c_int64(k_row_stride_elems),
                    ctypes.c_int64(v_row_stride_elems),
                    ctypes.c_void_p(stream if stream else 0),
                )
            )
        )

    def bwd_params_init(self, params: Optional[HcuLaBwdParams] = None) -> HcuLaBwdParams:
        p = params if params is not None else HcuLaBwdParams()
        self.raw.hcu_la_bwd_params_init(ctypes.byref(p))
        return p

    def bwd_validate(self, params: HcuLaBwdParams) -> HcuLaStatus:
        return HcuLaStatus(int(self.raw.hcu_la_bwd_validate(ctypes.byref(params))))

    def bwd_workspace_bytes(self, params: HcuLaBwdParams) -> int:
        return int(self.raw.hcu_la_bwd_workspace_bytes(ctypes.byref(params)))

    def bwd_bind_workspace(self, params: HcuLaBwdParams, workspace_ptr: int, workspace_bytes: int) -> HcuLaStatus:
        return HcuLaStatus(
            int(
                self.raw.hcu_la_bwd_bind_workspace(
                    ctypes.byref(params),
                    ctypes.c_void_p(workspace_ptr if workspace_ptr else 0),
                    ctypes.c_size_t(workspace_bytes),
                )
            )
        )

    def bwd_run(self, params: HcuLaBwdParams, stream: int = 0) -> HcuLaStatus:
        return HcuLaStatus(
            int(self.raw.hcu_la_bwd_run(ctypes.byref(params), ctypes.c_void_p(stream if stream else 0)))
        )

    def recurrent_params_init(self, params: Optional[HcuLaRecurrentParams] = None) -> HcuLaRecurrentParams:
        p = params if params is not None else HcuLaRecurrentParams()
        self.raw.hcu_la_recurrent_params_init(ctypes.byref(p))
        return p

    def recurrent_validate(self, params: HcuLaRecurrentParams) -> HcuLaStatus:
        return HcuLaStatus(int(self.raw.hcu_la_recurrent_validate(ctypes.byref(params))))

    def recurrent_run(self, params: HcuLaRecurrentParams, stream: int = 0) -> HcuLaStatus:
        return HcuLaStatus(
            int(self.raw.hcu_la_recurrent_run(ctypes.byref(params), ctypes.c_void_p(stream if stream else 0)))
        )

    def super_decode_params_init(
        self, params: Optional[HcuLaSuperDecodeParams] = None
    ) -> HcuLaSuperDecodeParams:
        p = params if params is not None else HcuLaSuperDecodeParams()
        self.raw.hcu_la_super_decode_params_init(ctypes.byref(p))
        return p

    def super_decode_validate(self, params: HcuLaSuperDecodeParams) -> HcuLaStatus:
        return HcuLaStatus(int(self.raw.hcu_la_super_decode_validate(ctypes.byref(params))))

    def super_decode_run(self, params: HcuLaSuperDecodeParams, stream: int = 0) -> HcuLaStatus:
        return HcuLaStatus(
            int(self.raw.hcu_la_super_decode_run(ctypes.byref(params), ctypes.c_void_p(stream if stream else 0)))
        )

    def rmsnorm_gated_bf16(
        self,
        x_ptr: int,
        z_ptr: int,
        w_ptr: int,
        y_ptr: int,
        num_rows: int,
        num_heads: int,
        head_dim: int,
        w_is_fp32: int,
        w_per_head_shared: int,
        norm_before_gate: int,
        eps: float,
        x_row_stride_elems: int = 0,
        z_row_stride_elems: int = 0,
        y_row_stride_elems: int = 0,
        stream: int = 0,
    ) -> HcuLaStatus:
        return HcuLaStatus(
            int(
                self.raw.hcu_la_rmsnorm_gated_bf16(
                    ctypes.c_void_p(x_ptr if x_ptr else 0),
                    ctypes.c_void_p(z_ptr if z_ptr else 0),
                    ctypes.c_void_p(w_ptr if w_ptr else 0),
                    ctypes.c_void_p(y_ptr if y_ptr else 0),
                    ctypes.c_int64(num_rows),
                    ctypes.c_int(num_heads),
                    ctypes.c_int(head_dim),
                    ctypes.c_int(w_is_fp32),
                    ctypes.c_int(w_per_head_shared),
                    ctypes.c_int(norm_before_gate),
                    ctypes.c_float(eps),
                    ctypes.c_int64(x_row_stride_elems),
                    ctypes.c_int64(z_row_stride_elems),
                    ctypes.c_int64(y_row_stride_elems),
                    ctypes.c_void_p(stream if stream else 0),
                )
            )
        )

    def rmsnorm_gated_quant_fp8(
        self,
        x_ptr: int,
        z_ptr: int,
        w_ptr: int,
        q_out_ptr: int,
        scale_out_ptr: int,
        num_rows: int,
        num_heads: int,
        head_dim: int,
        w_is_fp32: int,
        w_per_head_shared: int,
        norm_before_gate: int,
        fp8_is_fnuz: int,
        eps: float,
        fp8_max: float = 0.0,
        min_scale: float = 1e-12,
        x_row_stride_elems: int = 0,
        z_row_stride_elems: int = 0,
        q_row_stride_elems: int = 0,
        stream: int = 0,
    ) -> HcuLaStatus:
        return HcuLaStatus(
            int(
                self.raw.hcu_la_rmsnorm_gated_quant_fp8(
                    ctypes.c_void_p(x_ptr if x_ptr else 0),
                    ctypes.c_void_p(z_ptr if z_ptr else 0),
                    ctypes.c_void_p(w_ptr if w_ptr else 0),
                    ctypes.c_void_p(q_out_ptr if q_out_ptr else 0),
                    ctypes.c_void_p(scale_out_ptr if scale_out_ptr else 0),
                    ctypes.c_int64(num_rows),
                    ctypes.c_int(num_heads),
                    ctypes.c_int(head_dim),
                    ctypes.c_int(w_is_fp32),
                    ctypes.c_int(w_per_head_shared),
                    ctypes.c_int(norm_before_gate),
                    ctypes.c_int(fp8_is_fnuz),
                    ctypes.c_float(eps),
                    ctypes.c_float(fp8_max),
                    ctypes.c_float(min_scale),
                    ctypes.c_int64(x_row_stride_elems),
                    ctypes.c_int64(z_row_stride_elems),
                    ctypes.c_int64(q_row_stride_elems),
                    ctypes.c_void_p(stream if stream else 0),
                )
            )
        )

    def qk_l2norm_fwd(
        self,
        q_ptr: int,
        k_ptr: int,
        q_norm_ptr: int,
        k_norm_ptr: int,
        q_rstd_ptr: int,
        k_rstd_ptr: int,
        num_rows: int,
        num_query_heads: int,
        eps: float = 1e-6,
        stream: int = 0,
    ) -> HcuLaStatus:
        return HcuLaStatus(
            int(
                self.raw.hcu_la_qk_l2norm_fwd(
                    ctypes.c_void_p(q_ptr if q_ptr else 0),
                    ctypes.c_void_p(k_ptr if k_ptr else 0),
                    ctypes.c_void_p(q_norm_ptr if q_norm_ptr else 0),
                    ctypes.c_void_p(k_norm_ptr if k_norm_ptr else 0),
                    ctypes.c_void_p(q_rstd_ptr if q_rstd_ptr else 0),
                    ctypes.c_void_p(k_rstd_ptr if k_rstd_ptr else 0),
                    ctypes.c_int64(num_rows),
                    ctypes.c_int(num_query_heads),
                    ctypes.c_float(eps),
                    ctypes.c_void_p(stream if stream else 0),
                )
            )
        )

    def qk_l2norm_bwd(
        self,
        q_norm_ptr: int,
        k_norm_ptr: int,
        q_rstd_ptr: int,
        k_rstd_ptr: int,
        dq_norm_ptr: int,
        dk_norm_ptr: int,
        dq_ptr: int,
        dk_ptr: int,
        num_rows: int,
        num_query_heads: int,
        stream: int = 0,
    ) -> HcuLaStatus:
        return HcuLaStatus(
            int(
                self.raw.hcu_la_qk_l2norm_bwd(
                    ctypes.c_void_p(q_norm_ptr if q_norm_ptr else 0),
                    ctypes.c_void_p(k_norm_ptr if k_norm_ptr else 0),
                    ctypes.c_void_p(q_rstd_ptr if q_rstd_ptr else 0),
                    ctypes.c_void_p(k_rstd_ptr if k_rstd_ptr else 0),
                    ctypes.c_void_p(dq_norm_ptr if dq_norm_ptr else 0),
                    ctypes.c_void_p(dk_norm_ptr if dk_norm_ptr else 0),
                    ctypes.c_void_p(dq_ptr if dq_ptr else 0),
                    ctypes.c_void_p(dk_ptr if dk_ptr else 0),
                    ctypes.c_int64(num_rows),
                    ctypes.c_int(num_query_heads),
                    ctypes.c_void_p(stream if stream else 0),
                )
            )
        )

    def prepare_varlen_chunk_offsets(
        self,
        host_cu_seqlens: Sequence[int],
        num_tokens: int,
        chunk_size: int = HCU_LA_CHUNK_SIZE,
    ) -> Tuple[Tuple[int, ...], int]:
        num_sequences = len(host_cu_seqlens) - 1
        if num_sequences < 0:
            raise ValueError("host_cu_seqlens must have at least 1 entry")
        cu_arr = (ctypes.c_int64 * len(host_cu_seqlens))(*[int(x) for x in host_cu_seqlens])
        co_arr = (ctypes.c_int64 * (num_sequences + 1))()
        total_chunks = ctypes.c_int(0)
        st = int(
            self.raw.hcu_la_prepare_varlen_chunk_offsets(
                cu_arr,
                ctypes.c_int(num_sequences),
                ctypes.c_int(num_tokens),
                ctypes.c_int(chunk_size),
                co_arr,
                ctypes.byref(total_chunks),
            )
        )
        self.check_status(st, context="hcu_la_prepare_varlen_chunk_offsets")
        return tuple(int(co_arr[i]) for i in range(num_sequences + 1)), int(total_chunks.value)

    def release_caches(self) -> None:
        self.raw.hcu_la_release_caches()


_LIB_CACHE: Dict[str, HcuLaLibrary] = {}
_ACTIVE_LIB: Optional[HcuLaLibrary] = None


def load_library(lib_path: Optional[Union[str, os.PathLike[str]]] = None) -> HcuLaLibrary:
    """Load (and cache) `libhcu_linear_attn.so` with ABI verification."""
    resolved = discover_library_path(lib_path)
    lib = _LIB_CACHE.get(resolved)
    if lib is None:
        lib = HcuLaLibrary(resolved)
        _LIB_CACHE[resolved] = lib
    return lib


def get_library(lib_path: Optional[Union[str, os.PathLike[str]]] = None) -> HcuLaLibrary:
    """Return the active library override if set, otherwise load via `HCU_LA_LIB_PATH`/discovery."""
    global _ACTIVE_LIB
    if lib_path is not None:
        return load_library(lib_path)
    if _ACTIVE_LIB is not None:
        return _ACTIVE_LIB
    _ACTIVE_LIB = load_library()
    return _ACTIVE_LIB


def set_library(lib: Optional[Any]) -> Optional[Any]:
    """Override the active library handle (useful for host-stub or mock testing). Returns previous."""
    global _ACTIVE_LIB
    prev = _ACTIVE_LIB
    _ACTIVE_LIB = lib
    return prev


def clear_library_cache() -> None:
    """Clear cached library handles and reset active override."""
    global _ACTIVE_LIB
    _ACTIVE_LIB = None
    _LIB_CACHE.clear()


def release_caches() -> None:
    """Release internal scratch caches across any loaded `libhcu_linear_attn.so` handles."""
    seen = set()
    if _ACTIVE_LIB is not None and hasattr(_ACTIVE_LIB, "release_caches"):
        _ACTIVE_LIB.release_caches()
        seen.add(id(_ACTIVE_LIB))
    for lib in list(_LIB_CACHE.values()):
        if id(lib) not in seen and hasattr(lib, "release_caches"):
            lib.release_caches()
            seen.add(id(lib))


def make_host_i64_array(values: Iterable[int]) -> Tuple[Any, int]:
    """Allocate a pinned ctypes int64 array and return `(array_ref, raw_address)`."""
    seq = [int(v) for v in values]
    arr = (ctypes.c_int64 * len(seq))(*seq)
    return arr, ctypes.addressof(arr) if seq else 0


def current_hip_stream(device: Optional[Any] = None) -> int:
    """Extract the active PyTorch HIP/CUDA stream pointer (`hipStream_t`) without syncing.

    Returns `0` for CPU tensors or when PyTorch CUDA/HIP is not initialized.
    """
    if device is not None:
        dev_type = getattr(device, "type", None)
        if dev_type is not None and dev_type != "cuda":
            return 0
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return 0

    if device is not None and isinstance(device, torch.device) and device.type != "cuda":
        return 0
    if not torch.cuda.is_available():
        return 0
    if device is None and not torch.cuda.is_initialized():
        return 0
    stream = torch.cuda.current_stream(device) if device is not None else torch.cuda.current_stream()
    return int(stream.cuda_stream)


__all__ = [
    "ALL_VALID_FLAGS",
    "HCU_LA_ABI_VERSION",
    "HCU_LA_CHUNK_SIZE",
    "HCU_LA_MAX_VERIFY_TOKENS",
    "HcuLaBwdParams",
    "HcuLaCkptMode",
    "HcuLaError",
    "HcuLaFlags",
    "HcuLaFwdParams",
    "HcuLaGateFusion",
    "HcuLaLibrary",
    "HcuLaRecurrentParams",
    "HcuLaStatus",
    "HcuLaSuperDecodeFlags",
    "HcuLaSuperDecodeParams",
    "HcuLaTopology",
    "HcuLaVariant",
    "EXPECTED_FIELD_OFFSETS",
    "EXPECTED_STRUCT_SIZES",
    "assert_abi_layout",
    "clear_library_cache",
    "current_hip_stream",
    "discover_library_path",
    "get_build_info",
    "get_include_dir",
    "get_library",
    "get_library_path",
    "load_library",
    "make_host_i64_array",
    "release_caches",
    "resolve_ckpt_mode",
    "resolve_variant",
    "set_library",
]
