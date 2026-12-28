# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Zero-Torch-C++-dependency Python/PyTorch/SGLang/FLA package for `hcu-linear-attention` (`gfx936`/`gfx938`)."""
from __future__ import annotations

from ._c_api import (
    HCU_LA_ABI_VERSION,
    HCU_LA_CHUNK_SIZE,
    HCU_LA_MAX_VERIFY_TOKENS,
    HcuLaBwdParams,
    HcuLaCkptMode,
    HcuLaError,
    HcuLaFlags,
    HcuLaFwdParams,
    HcuLaGateFusion,
    HcuLaLibrary,
    HcuLaRecurrentParams,
    HcuLaStatus,
    HcuLaSuperDecodeFlags,
    HcuLaSuperDecodeParams,
    HcuLaTopology,
    HcuLaVariant,
    assert_abi_layout,
    clear_library_cache,
    current_hip_stream,
    discover_library_path,
    get_build_info,
    get_include_dir,
    get_library,
    get_library_path,
    load_library,
    release_caches,
    resolve_ckpt_mode,
    resolve_variant,
    set_library,
)

from importlib import metadata as _importlib_metadata

_DEFAULT_VERSION = "0.1.0"
try:
    __version__ = _importlib_metadata.version("hcu-linear-attention")
except _importlib_metadata.PackageNotFoundError:
    __version__ = _DEFAULT_VERSION

__all__ = [
    "__version__",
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
    "assert_abi_layout",
    "clear_library_cache",
    "current_hip_stream",
    "discover_library_path",
    "get_build_info",
    "get_include_dir",
    "get_library",
    "get_library_path",
    "load_library",
    "release_caches",
    "resolve_ckpt_mode",
    "resolve_variant",
    "set_library",
]

try:
    import torch as _torch  # noqa: F401
except ImportError:
    _HAS_TORCH = False
else:
    _HAS_TORCH = True
    from .fla_backend import (
        chunk_gated_delta_rule,
        chunk_gdn2,
        chunk_gdp,
        chunk_kda,
        chunk_mamba2,
        fused_recurrent_gated_delta_rule,
        fused_recurrent_gdn2,
        fused_recurrent_kda,
    )
    from .ops import (
        bwd_op,
        derive_total_chunks,
        extend_inplace_op,
        fwd_op,
        qk_l2norm_bwd,
        qk_l2norm_fwd,
        recurrent_op,
        rmsnorm_gated,
        rmsnorm_gated_quant_fp8,
        super_decode,
    )
    from .sglang_backend import (
        HybridLinearAttnAdapter,
        MambaPool,
        decode,
        extend,
        target_verify,
    )

    __all__.extend(
        [
            "HybridLinearAttnAdapter",
            "MambaPool",
            "bwd_op",
            "chunk_gated_delta_rule",
            "chunk_gdn2",
            "chunk_gdp",
            "chunk_kda",
            "chunk_mamba2",
            "decode",
            "derive_total_chunks",
            "extend",
            "extend_inplace_op",
            "fused_recurrent_gated_delta_rule",
            "fused_recurrent_gdn2",
            "fused_recurrent_kda",
            "fwd_op",
            "qk_l2norm_bwd",
            "qk_l2norm_fwd",
            "recurrent_op",
            "rmsnorm_gated",
            "rmsnorm_gated_quant_fp8",
            "super_decode",
            "target_verify",
        ]
    )
