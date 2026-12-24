# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Low-level ctypes bindings for flash_qla_c_api.h (ABI-exact)."""

from __future__ import annotations

import atexit
import ctypes
import os
from pathlib import Path
from typing import Optional

_PKG_DIR = Path(__file__).resolve().parent


class FlashQlaStatus:
    SUCCESS = 0
    INVALID_VALUE = 1
    UNSUPPORTED = 2
    HIP_ERROR = 3


FLASH_QLA_FWD_STATE_FLAG_PAGED_INIT = 1
FLASH_QLA_FWD_STATE_FLAG_PAGED_HT = 2
FLASH_QLA_FWD_STATE_FLAG_INIT_BF16 = 4
FLASH_QLA_FWD_STATE_FLAG_HT_BF16 = 8
FLASH_QLA_FWD_STATE_FLAG_VARLEN_UNIFORM_CHUNKS = 16


class FlashQlaFwdParams(ctypes.Structure):
    _fields_ = [
        ("q_ptr", ctypes.c_void_p),
        ("k_ptr", ctypes.c_void_p),
        ("v_ptr", ctypes.c_void_p),
        ("raw_g_ptr", ctypes.c_void_p),
        ("beta_ptr", ctypes.c_void_p),
        ("initial_state_ptr", ctypes.c_void_p),
        ("cu_seqlens_ptr", ctypes.c_void_p),
        ("chunk_offsets_ptr", ctypes.c_void_p),
        ("a_ptr", ctypes.c_void_p),
        ("g_ptr", ctypes.c_void_p),
        ("o_ptr", ctypes.c_void_p),
        ("h_ptr", ctypes.c_void_p),
        ("ht_ptr", ctypes.c_void_p),
        ("batch_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
        ("num_sequences", ctypes.c_int),
        ("num_query_heads", ctypes.c_int),
        ("num_value_heads", ctypes.c_int),
        ("total_chunks", ctypes.c_int),
        ("is_varlen", ctypes.c_int),
        ("state_v_first", ctypes.c_int),
        ("persistent_blocks", ctypes.c_int),
        ("scale", ctypes.c_float),
        ("auto_cp", ctypes.c_int),
        ("num_xcds", ctypes.c_int),
        ("workspace_ptr", ctypes.c_void_p),
        ("workspace_bytes", ctypes.c_size_t),
    ]


class FlashQlaBwdParams(ctypes.Structure):
    _fields_ = [
        ("q_ptr", ctypes.c_void_p),
        ("k_ptr", ctypes.c_void_p),
        ("v_ptr", ctypes.c_void_p),
        ("raw_g_ptr", ctypes.c_void_p),
        ("beta_ptr", ctypes.c_void_p),
        ("dout_ptr", ctypes.c_void_p),
        ("initial_state_ptr", ctypes.c_void_p),
        ("dht_ptr", ctypes.c_void_p),
        ("cu_seqlens_ptr", ctypes.c_void_p),
        ("chunk_offsets_ptr", ctypes.c_void_p),
        ("dq_ptr", ctypes.c_void_p),
        ("dk_ptr", ctypes.c_void_p),
        ("dv_ptr", ctypes.c_void_p),
        ("dg_ptr", ctypes.c_void_p),
        ("dbeta_ptr", ctypes.c_void_p),
        ("dh0_ptr", ctypes.c_void_p),
        ("workspace_ptr", ctypes.c_void_p),
        ("workspace_bytes", ctypes.c_size_t),
        ("batch_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
        ("num_sequences", ctypes.c_int),
        ("num_query_heads", ctypes.c_int),
        ("num_value_heads", ctypes.c_int),
        ("total_chunks", ctypes.c_int),
        ("is_varlen", ctypes.c_int),
        ("state_v_first", ctypes.c_int),
        ("has_initial_state", ctypes.c_int),
        ("has_dht", ctypes.c_int),
        ("persistent_blocks", ctypes.c_int),
        ("scale", ctypes.c_float),
        ("auto_cp", ctypes.c_int),
        ("num_xcds", ctypes.c_int),
    ]


class FlashQlaBwdCkpt(ctypes.Structure):
    _fields_ = [
        ("saved_h_ptr", ctypes.c_void_p),
        ("saved_a_ptr", ctypes.c_void_p),
        ("saved_g_ptr", ctypes.c_void_p),
    ]


class FlashQlaDecodeParams(ctypes.Structure):
    _fields_ = [
        ("q_ptr", ctypes.c_void_p),
        ("k_ptr", ctypes.c_void_p),
        ("v_ptr", ctypes.c_void_p),
        ("raw_g_ptr", ctypes.c_void_p),
        ("beta_ptr", ctypes.c_void_p),
        ("state_ptr", ctypes.c_void_p),
        ("o_ptr", ctypes.c_void_p),
        ("new_state_ptr", ctypes.c_void_p),
        ("batch_size", ctypes.c_int),
        ("num_query_heads", ctypes.c_int),
        ("num_value_heads", ctypes.c_int),
        ("state_v_first", ctypes.c_int),
        ("scale", ctypes.c_float),
        ("num_xcds", ctypes.c_int),
    ]


class FlashQlaFwdExParams(ctypes.Structure):
    _fields_ = [
        ("base", FlashQlaFwdParams),
        ("use_qk_l2norm", ctypes.c_int),
        ("l2norm_eps", ctypes.c_float),
        ("cp_h0_ptr", ctypes.c_void_p),
        ("cp_h0_bytes", ctypes.c_size_t),
    ]


class FlashQlaFwdPagedParams(ctypes.Structure):
    _fields_ = [
        ("base", FlashQlaFwdExParams),
        ("state_indices_ptr", ctypes.c_void_p),
        ("state_indices_is_i32", ctypes.c_int),
        ("paged_state_flags", ctypes.c_int),
        ("state_slot_stride_elems", ctypes.c_int64),
        ("num_state_slots", ctypes.c_int64),
    ]


class FlashQlaBwdExParams(ctypes.Structure):
    _fields_ = [
        ("base", FlashQlaBwdParams),
        ("ckpt", FlashQlaBwdCkpt),
        ("use_qk_l2norm", ctypes.c_int),
        ("l2norm_eps", ctypes.c_float),
        ("cp_h0_ptr", ctypes.c_void_p),
        ("cp_h0_bytes", ctypes.c_size_t),
    ]


class FlashQlaDecodeExParams(ctypes.Structure):
    _fields_ = [
        ("base", FlashQlaDecodeParams),
        ("use_qk_l2norm", ctypes.c_int),
        ("l2norm_eps", ctypes.c_float),
    ]


class FlashQlaDecodePagedParams(ctypes.Structure):
    _fields_ = [
        ("base", FlashQlaDecodeExParams),
        ("state_indices_ptr", ctypes.c_void_p),
        ("state_indices_is_i32", ctypes.c_int),
        ("state_is_bf16", ctypes.c_int),
        ("state_slot_stride_elems", ctypes.c_int64),
        ("num_state_slots", ctypes.c_int64),
        ("fuse_gating", ctypes.c_int),
        ("gating_ab_is_fp32", ctypes.c_int),
        ("dt_bias_is_bf16", ctypes.c_int),
        ("a_ptr", ctypes.c_void_p),
        ("b_ptr", ctypes.c_void_p),
        ("a_log_ptr", ctypes.c_void_p),
        ("dt_bias_ptr", ctypes.c_void_p),
        ("softplus_beta", ctypes.c_float),
        ("softplus_threshold", ctypes.c_float),
        ("q_row_stride_elems", ctypes.c_int64),
        ("k_row_stride_elems", ctypes.c_int64),
        ("v_row_stride_elems", ctypes.c_int64),
    ]


FLASH_QLA_SUPER_DECODE_FLAG_CONV_SILU = 1 << 0
FLASH_QLA_SUPER_DECODE_FLAG_USE_QK_L2NORM = 1 << 1
FLASH_QLA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE = 1 << 2
FLASH_QLA_SUPER_DECODE_FLAG_SSM_IS_BF16 = 1 << 3
FLASH_QLA_SUPER_DECODE_FLAG_CONV_STATE_IS_FP32 = 1 << 4
FLASH_QLA_SUPER_DECODE_FLAG_CONV_W_IS_FP32 = 1 << 5
FLASH_QLA_SUPER_DECODE_FLAG_CONV_BIAS_IS_FP32 = 1 << 6
FLASH_QLA_SUPER_DECODE_FLAG_AB_IS_FP32 = 1 << 7
FLASH_QLA_SUPER_DECODE_FLAG_DT_BIAS_IS_FP32 = 1 << 8
FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_IS_FP32 = 1 << 9
FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_SHARED = 1 << 10
FLASH_QLA_SUPER_DECODE_FLAG_IDX_IS_I32 = 1 << 11
FLASH_QLA_SUPER_DECODE_FLAG_SKIP_CONV = 1 << 12


class FlashQlaSuperDecodeParams(ctypes.Structure):
    _fields_ = [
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
        ("flags", ctypes.c_int),
        ("num_xcds", ctypes.c_int),
        ("_reserved0", ctypes.c_int),
        ("scale", ctypes.c_float),
        ("l2norm_eps", ctypes.c_float),
        ("rms_eps", ctypes.c_float),
        ("_reserved1", ctypes.c_int),
    ]


_LIB_CACHE: Optional[ctypes.CDLL] = None


def get_library_path() -> Path:
    """Resolve shared library path (env override -> bundled wheel lib -> dev build dir)."""
    for env_key in ("FLASH_QLA_LIB_PATH", "HCU_LA_LIB_PATH"):
        env_path = os.environ.get(env_key)
        if env_path:
            return Path(env_path).expanduser().resolve()
    for name in ("libhcu_linear_attn.so", "libflash_qla.so"):
        bundled = _PKG_DIR / "_lib" / name
        if bundled.is_file():
            return bundled
    for name in ("libhcu_linear_attn.so", "libflash_qla.so"):
        repo_build = _PKG_DIR.parent.parent / "build" / name
        if repo_build.is_file():
            return repo_build
    return _PKG_DIR / "_lib" / "libflash_qla.so"


def get_include_dir() -> Path:
    """Return directory containing flash_qla_c_api.h."""
    bundled = _PKG_DIR / "_include"
    if (bundled / "flash_qla_c_api.h").is_file():
        return bundled
    compat_inc = _PKG_DIR.parent.parent / "include" / "compat"
    if (compat_inc / "flash_qla_c_api.h").is_file():
        return compat_inc
    return _PKG_DIR.parent.parent


def get_build_info() -> str:
    """Return bundled BUILD_INFO.txt content if present."""
    info = _PKG_DIR / "_lib" / "BUILD_INFO.txt"
    if info.is_file():
        return info.read_text(encoding="utf-8")
    return ""


def _bind_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_int64 = ctypes.c_int64
    c_float = ctypes.c_float
    c_size_t = ctypes.c_size_t
    c_char_p = ctypes.c_char_p
    P = ctypes.POINTER

    lib.flash_qla_status_string.argtypes = [c_int]
    lib.flash_qla_status_string.restype = c_char_p

    # Legacy FWD
    lib.flash_qla_fwd_params_init.argtypes = [P(FlashQlaFwdParams)]
    lib.flash_qla_fwd_params_init.restype = None
    lib.flash_qla_fwd_validate.argtypes = [P(FlashQlaFwdParams)]
    lib.flash_qla_fwd_validate.restype = c_int
    lib.flash_qla_fwd_workspace_bytes.argtypes = [P(FlashQlaFwdParams)]
    lib.flash_qla_fwd_workspace_bytes.restype = c_size_t
    lib.flash_qla_fwd_bind_workspace.argtypes = [P(FlashQlaFwdParams), c_void_p, c_size_t]
    lib.flash_qla_fwd_bind_workspace.restype = c_int
    lib.flash_qla_fwd.argtypes = [P(FlashQlaFwdParams), c_void_p]
    lib.flash_qla_fwd.restype = c_int

    # Legacy BWD
    lib.flash_qla_bwd_params_init.argtypes = [P(FlashQlaBwdParams)]
    lib.flash_qla_bwd_params_init.restype = None
    lib.flash_qla_bwd_validate.argtypes = [P(FlashQlaBwdParams)]
    lib.flash_qla_bwd_validate.restype = c_int
    lib.flash_qla_bwd_workspace_bytes.argtypes = [P(FlashQlaBwdParams)]
    lib.flash_qla_bwd_workspace_bytes.restype = c_size_t
    lib.flash_qla_bwd_bind_workspace.argtypes = [P(FlashQlaBwdParams), c_void_p, c_size_t]
    lib.flash_qla_bwd_bind_workspace.restype = c_int
    lib.flash_qla_bwd.argtypes = [P(FlashQlaBwdParams), c_void_p]
    lib.flash_qla_bwd.restype = c_int
    lib.flash_qla_bwd_workspace_bytes_with_ckpt.argtypes = [P(FlashQlaBwdParams), P(FlashQlaBwdCkpt)]
    lib.flash_qla_bwd_workspace_bytes_with_ckpt.restype = c_size_t
    lib.flash_qla_bwd_bind_workspace_with_ckpt.argtypes = [P(FlashQlaBwdParams), P(FlashQlaBwdCkpt), c_void_p, c_size_t]
    lib.flash_qla_bwd_bind_workspace_with_ckpt.restype = c_int
    lib.flash_qla_bwd_validate_ckpt.argtypes = [P(FlashQlaBwdParams), P(FlashQlaBwdCkpt)]
    lib.flash_qla_bwd_validate_ckpt.restype = c_int
    lib.flash_qla_bwd_with_ckpt.argtypes = [P(FlashQlaBwdParams), P(FlashQlaBwdCkpt), c_void_p]
    lib.flash_qla_bwd_with_ckpt.restype = c_int

    # Legacy Decode
    lib.flash_qla_decode_params_init.argtypes = [P(FlashQlaDecodeParams)]
    lib.flash_qla_decode_params_init.restype = None
    lib.flash_qla_decode_validate.argtypes = [P(FlashQlaDecodeParams)]
    lib.flash_qla_decode_validate.restype = c_int
    lib.flash_qla_decode.argtypes = [P(FlashQlaDecodeParams), c_void_p]
    lib.flash_qla_decode.restype = c_int

    # Utilities
    lib.flash_qla_prepare_varlen_chunk_offsets.argtypes = [
        P(c_int64), c_int, c_int, P(c_int64), P(c_int)
    ]
    lib.flash_qla_prepare_varlen_chunk_offsets.restype = c_int

    lib.flash_qla_cp_cache_bytes.argtypes = [
        c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int
    ]
    lib.flash_qla_cp_cache_bytes.restype = c_size_t

    # Extended FWD / BWD / Decode
    lib.flash_qla_fwd_ex_params_init.argtypes = [P(FlashQlaFwdExParams)]
    lib.flash_qla_fwd_ex_params_init.restype = None
    lib.flash_qla_fwd_ex_workspace_bytes.argtypes = [P(FlashQlaFwdExParams)]
    lib.flash_qla_fwd_ex_workspace_bytes.restype = c_size_t
    lib.flash_qla_fwd_ex_bind_workspace.argtypes = [P(FlashQlaFwdExParams), c_void_p, c_size_t]
    lib.flash_qla_fwd_ex_bind_workspace.restype = c_int
    lib.flash_qla_fwd_ex_validate.argtypes = [P(FlashQlaFwdExParams)]
    lib.flash_qla_fwd_ex_validate.restype = c_int
    lib.flash_qla_fwd_ex.argtypes = [P(FlashQlaFwdExParams), c_void_p]
    lib.flash_qla_fwd_ex.restype = c_int

    lib.flash_qla_fwd_paged_params_init.argtypes = [P(FlashQlaFwdPagedParams)]
    lib.flash_qla_fwd_paged_params_init.restype = None
    lib.flash_qla_fwd_paged_workspace_bytes.argtypes = [P(FlashQlaFwdPagedParams)]
    lib.flash_qla_fwd_paged_workspace_bytes.restype = c_size_t
    lib.flash_qla_fwd_paged_bind_workspace.argtypes = [P(FlashQlaFwdPagedParams), c_void_p, c_size_t]
    lib.flash_qla_fwd_paged_bind_workspace.restype = c_int
    lib.flash_qla_fwd_paged_validate.argtypes = [P(FlashQlaFwdPagedParams)]
    lib.flash_qla_fwd_paged_validate.restype = c_int
    lib.flash_qla_fwd_paged.argtypes = [P(FlashQlaFwdPagedParams), c_void_p]
    lib.flash_qla_fwd_paged.restype = c_int
    if hasattr(lib, "flash_qla_fwd_paged_auto"):
        lib.flash_qla_fwd_paged_auto.argtypes = [
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p, c_void_p, c_size_t,
            c_void_p, c_int, c_int, c_int64, c_int64,
            c_int, c_int, c_int, c_int, c_int,
            c_int, c_int, c_int, c_int, c_float,
            c_int, c_int, c_int, c_float, c_void_p,
        ]
        lib.flash_qla_fwd_paged_auto.restype = c_int
    if hasattr(lib, "flash_qla_fwd_paged_auto_strided"):
        lib.flash_qla_fwd_paged_auto_strided.argtypes = [
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            c_void_p, c_void_p, c_void_p, c_void_p, c_size_t,
            c_void_p, c_int, c_int, c_int64, c_int64,
            c_int, c_int, c_int, c_int, c_int,
            c_int, c_int, c_int, c_int, c_float,
            c_int, c_int, c_int, c_float,
            c_int64, c_int64, c_int64, c_void_p,
        ]
        lib.flash_qla_fwd_paged_auto_strided.restype = c_int
    if hasattr(lib, "flash_qla_rmsnorm_gated_bf16"):
        lib.flash_qla_rmsnorm_gated_bf16.argtypes = [
            c_void_p, c_void_p, c_void_p, c_void_p,
            c_int64, c_int, c_int, c_int, c_int, c_int, c_float,
            c_int64, c_int64, c_int64, c_void_p,
        ]
        lib.flash_qla_rmsnorm_gated_bf16.restype = c_int
    if hasattr(lib, "flash_qla_rmsnorm_gated_quant_fp8"):
        lib.flash_qla_rmsnorm_gated_quant_fp8.argtypes = [
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            c_int64, c_int, c_int, c_int, c_int, c_int, c_int,
            c_float, c_float, c_float,
            c_int64, c_int64, c_int64, c_void_p,
        ]
        lib.flash_qla_rmsnorm_gated_quant_fp8.restype = c_int

    lib.flash_qla_bwd_ex_params_init.argtypes = [P(FlashQlaBwdExParams)]
    lib.flash_qla_bwd_ex_params_init.restype = None
    lib.flash_qla_bwd_ex_workspace_bytes.argtypes = [P(FlashQlaBwdExParams)]
    lib.flash_qla_bwd_ex_workspace_bytes.restype = c_size_t
    lib.flash_qla_bwd_ex_bind_workspace.argtypes = [P(FlashQlaBwdExParams), c_void_p, c_size_t]
    lib.flash_qla_bwd_ex_bind_workspace.restype = c_int
    lib.flash_qla_bwd_ex_validate.argtypes = [P(FlashQlaBwdExParams)]
    lib.flash_qla_bwd_ex_validate.restype = c_int
    lib.flash_qla_bwd_ex.argtypes = [P(FlashQlaBwdExParams), c_void_p]
    lib.flash_qla_bwd_ex.restype = c_int

    lib.flash_qla_decode_ex_params_init.argtypes = [P(FlashQlaDecodeExParams)]
    lib.flash_qla_decode_ex_params_init.restype = None
    lib.flash_qla_decode_ex_validate.argtypes = [P(FlashQlaDecodeExParams)]
    lib.flash_qla_decode_ex_validate.restype = c_int
    lib.flash_qla_decode_ex.argtypes = [P(FlashQlaDecodeExParams), c_void_p]
    lib.flash_qla_decode_ex.restype = c_int

    lib.flash_qla_decode_paged_params_init.argtypes = [P(FlashQlaDecodePagedParams)]
    lib.flash_qla_decode_paged_params_init.restype = None
    lib.flash_qla_decode_paged_validate.argtypes = [P(FlashQlaDecodePagedParams)]
    lib.flash_qla_decode_paged_validate.restype = c_int
    lib.flash_qla_decode_paged.argtypes = [P(FlashQlaDecodePagedParams), c_void_p]
    lib.flash_qla_decode_paged.restype = c_int
    if hasattr(lib, "flash_qla_super_decode"):
        lib.flash_qla_super_decode_params_init.argtypes = [P(FlashQlaSuperDecodeParams)]
        lib.flash_qla_super_decode_params_init.restype = None
        lib.flash_qla_super_decode_validate.argtypes = [P(FlashQlaSuperDecodeParams)]
        lib.flash_qla_super_decode_validate.restype = c_int
        lib.flash_qla_super_decode.argtypes = [P(FlashQlaSuperDecodeParams), c_void_p]
        lib.flash_qla_super_decode.restype = c_int
    if hasattr(lib, "flash_qla_release_caches"):
        lib.flash_qla_release_caches.argtypes = []
        lib.flash_qla_release_caches.restype = None

    return lib


def load_library(path: Optional[str | os.PathLike[str]] = None) -> ctypes.CDLL:
    """Load and cache libflash_qla.so via ctypes."""
    global _LIB_CACHE
    if path is None and _LIB_CACHE is not None:
        return _LIB_CACHE
    lib_path = Path(path).expanduser().resolve() if path is not None else get_library_path()
    if not lib_path.is_file():
        raise FileNotFoundError(
            f"libflash_qla.so not found at {lib_path}. "
            "Install a prebuilt flash_qla wheel or set FLASH_QLA_LIB_PATH."
        )
    lib = _bind_symbols(ctypes.CDLL(str(lib_path)))
    if path is None:
        _LIB_CACHE = lib
        if hasattr(lib, "flash_qla_release_caches"):
            atexit.register(lib.flash_qla_release_caches)
    return lib


def check_status(status: int, op_name: str, lib: Optional[ctypes.CDLL] = None) -> None:
    if status == FlashQlaStatus.SUCCESS:
        return
    msg = f"status={status}"
    if lib is not None:
        raw = lib.flash_qla_status_string(status)
        if raw:
            msg = f"{raw.decode('utf-8', errors='replace')} (status={status})"
    raise RuntimeError(f"{op_name} failed: {msg}")
