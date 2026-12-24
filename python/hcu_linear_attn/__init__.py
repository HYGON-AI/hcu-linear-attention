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
    HcuLaTopology,
    HcuLaVariant,
    assert_abi_layout,
    clear_library_cache,
    current_hip_stream,
    discover_library_path,
    get_library,
    load_library,
    resolve_ckpt_mode,
    resolve_variant,
    set_library,
)

__version__ = "0.1.0"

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
    "HcuLaTopology",
    "HcuLaVariant",
    "assert_abi_layout",
    "clear_library_cache",
    "current_hip_stream",
    "discover_library_path",
    "get_library",
    "load_library",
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
        fused_recurrent_gdn2,
    )
    from .ops import (
        bwd_op,
        derive_total_chunks,
        extend_inplace_op,
        fwd_op,
        recurrent_op,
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
            "fused_recurrent_gdn2",
            "fwd_op",
            "recurrent_op",
            "target_verify",
        ]
    )
