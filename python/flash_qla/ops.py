# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch Tensor wrappers and FLA-compatible entrypoints for flashQLA."""

from __future__ import annotations

import ctypes
from typing import Any, Dict, Optional, Tuple

from ._capi import (
    FLASH_QLA_FWD_STATE_FLAG_HT_BF16,
    FLASH_QLA_FWD_STATE_FLAG_INIT_BF16,
    FLASH_QLA_FWD_STATE_FLAG_PAGED_HT,
    FLASH_QLA_FWD_STATE_FLAG_PAGED_INIT,
    FLASH_QLA_FWD_STATE_FLAG_VARLEN_UNIFORM_CHUNKS,
    FLASH_QLA_SUPER_DECODE_FLAG_AB_IS_FP32,
    FLASH_QLA_SUPER_DECODE_FLAG_CONV_BIAS_IS_FP32,
    FLASH_QLA_SUPER_DECODE_FLAG_CONV_SILU,
    FLASH_QLA_SUPER_DECODE_FLAG_CONV_STATE_IS_FP32,
    FLASH_QLA_SUPER_DECODE_FLAG_CONV_W_IS_FP32,
    FLASH_QLA_SUPER_DECODE_FLAG_DT_BIAS_IS_FP32,
    FLASH_QLA_SUPER_DECODE_FLAG_IDX_IS_I32,
    FLASH_QLA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE,
    FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_IS_FP32,
    FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_SHARED,
    FLASH_QLA_SUPER_DECODE_FLAG_SKIP_CONV,
    FLASH_QLA_SUPER_DECODE_FLAG_SSM_IS_BF16,
    FLASH_QLA_SUPER_DECODE_FLAG_USE_QK_L2NORM,
    FlashQlaBwdExParams,
    FlashQlaDecodeExParams,
    FlashQlaDecodePagedParams,
    FlashQlaFwdExParams,
    FlashQlaFwdPagedParams,
    FlashQlaStatus,
    FlashQlaSuperDecodeParams,
    check_status,
    load_library,
)

_MP_COUNT_CACHE: Dict[int, int] = {}
_CUDA_DEV_CACHE: Dict[int, Any] = {}
_LAST_LIB_OBJ: Any = None
_LAST_FWD_AUTO_FN: Any = None
_LAST_FWD_AUTO_STRIDED_FN: Any = None
_LAST_RMSNORM_GATED_BF16_FN: Any = None
_LAST_RMSNORM_GATED_FP8_FN: Any = None
_VARLEN_OFFSET_CACHE: Any = None
_TORCH_CACHE: Any = None
_GET_RAW_STREAM_FN: Any = None
_DTYPE_BF16: Any = None
_DTYPE_FP32: Any = None
_DTYPE_I64: Any = None
_DTYPE_I32: Any = None
_TORCH_EMPTY: Any = None


def _resolve_persistent_blocks_idx(torch_mod: Any, dev_idx: int, persistent_blocks: int) -> int:
    if persistent_blocks > 0:
        return persistent_blocks
    cached = _MP_COUNT_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    try:
        mp_count = int(torch_mod.cuda.get_device_properties(dev_idx).multi_processor_count)
        if mp_count > 0:
            _MP_COUNT_CACHE[dev_idx] = mp_count
            return mp_count
    except Exception:
        pass
    return 48


def _resolve_persistent_blocks(torch_mod: Any, device: Any, persistent_blocks: int) -> int:
    if persistent_blocks > 0:
        return int(persistent_blocks)
    dev_idx = device.index
    if dev_idx is None:
        try:
            dev_idx = int(torch_mod.cuda.current_device())
        except Exception:
            return 48
    return _resolve_persistent_blocks_idx(torch_mod, dev_idx, 0)


def _require_torch():
    global _TORCH_CACHE, _GET_RAW_STREAM_FN, _DTYPE_BF16, _DTYPE_FP32, _DTYPE_I64, _DTYPE_I32, _TORCH_EMPTY
    if _TORCH_CACHE is not None:
        return _TORCH_CACHE
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for flash_qla tensor ops (install torch on ROCm)."
        ) from exc
    _TORCH_CACHE = torch
    _GET_RAW_STREAM_FN = getattr(getattr(torch, "_C", None), "_cuda_getCurrentRawStream", None)
    _DTYPE_BF16 = torch.bfloat16
    _DTYPE_FP32 = torch.float32
    _DTYPE_I64 = torch.int64
    _DTYPE_I32 = torch.int32
    _TORCH_EMPTY = torch.empty
    return torch


def _stream_int(torch_mod: Any, device: Any, stream: Optional[Any]) -> int:
    if stream is None:
        fn = _GET_RAW_STREAM_FN
        if fn is not None:
            idx = device.index
            return int(fn(idx if idx is not None else int(torch_mod.cuda.current_device())))
        return int(torch_mod.cuda.current_stream(device).cuda_stream)
    if isinstance(stream, int):
        return stream
    if hasattr(stream, "cuda_stream"):
        return int(stream.cuda_stream)
    raise TypeError(f"Unsupported stream type: {type(stream)!r}")


def _stream_ptr(torch_mod: Any, device: Any, stream: Optional[Any]) -> ctypes.c_void_p:
    return ctypes.c_void_p(_stream_int(torch_mod, device, stream))


def _data_ptr(tensor: Optional[Any]) -> ctypes.c_void_p:
    return ctypes.c_void_p(0 if tensor is None else int(tensor.data_ptr()))


def _ensure_contig_bf16(torch_mod: Any, t: Any, name: str) -> Any:
    if t.dtype != torch_mod.bfloat16:
        raise TypeError(f"{name} must be torch.bfloat16, got {t.dtype}")
    return t if t.is_contiguous() else t.contiguous()


def _ensure_contig_fp32(torch_mod: Any, t: Any, name: str) -> Any:
    if t.dtype != torch_mod.float32:
        raise TypeError(f"{name} must be torch.float32, got {t.dtype}")
    return t if t.is_contiguous() else t.contiguous()


def _prepare_strided_qkv_bf16(torch_mod: Any, t: Any, name: str, expected_heads: int) -> Tuple[Any, int]:
    if t.dtype != torch_mod.bfloat16:
        raise TypeError(f"{name} must be torch.bfloat16, got {t.dtype}")
    if t.ndim != 3:
        raise ValueError(f"{name} expected 3D [B, {expected_heads}, 128], got {tuple(t.shape)}")
    B, H, D = (int(x) for x in t.shape)
    if H != expected_heads or D != 128:
        raise ValueError(f"{name} expected [B, {expected_heads}, 128], got {tuple(t.shape)}")
    s0, s1, s2 = (int(s) for s in t.stride())
    last2_contig = (s2 == 1) and (H == 1 or s1 == 128)
    ptr_aligned = (int(t.data_ptr()) & 3) == 0
    if last2_contig and ptr_aligned:
        if B == 1:
            row_stride = s0 if (s0 >= H * 128 and (s0 & 1) == 0) else (H * 128)
            return t, row_stride
        if s0 >= H * 128 and (s0 & 1) == 0:
            return t, s0
    t_c = t.contiguous()
    return t_c, H * 128


def _prepare_strided_state(
    torch_mod: Any, state: Any, expected_hv: int, inplace_state: bool
) -> Tuple[Any, int, int, bool]:
    if state.dtype == torch_mod.float32:
        state_is_bf16 = False
        ptr_align_mask = 7
    elif state.dtype == torch_mod.bfloat16:
        state_is_bf16 = True
        ptr_align_mask = 3
    else:
        raise TypeError(f"state must be torch.float32 or torch.bfloat16, got {state.dtype}")
    if state.ndim != 4:
        raise ValueError(f"state expected 4D [num_slots, Hv, 128, 128], got {tuple(state.shape)}")
    num_slots, Hv, d0, d1 = (int(x) for x in state.shape)
    if num_slots <= 0 or Hv != expected_hv or d0 != 128 or d1 != 128:
        raise ValueError(
            f"state expected [num_slots>0, {expected_hv}, 128, 128], got {tuple(state.shape)}"
        )
    s0, s1, s2, s3 = (int(s) for s in state.stride())
    tail_contig = (s3 == 1) and (s2 == 128) and (Hv == 1 or s1 == 16384)
    min_slot_stride = Hv * 16384
    slot_ok = (num_slots == 1 and s0 == 0) or (s0 >= min_slot_stride and (s0 & 1) == 0)
    ptr_aligned = (int(state.data_ptr()) & ptr_align_mask) == 0
    if tail_contig and slot_ok and ptr_aligned:
        return state, (min_slot_stride if (num_slots == 1 and s0 == 0) else s0), num_slots, state_is_bf16
    if inplace_state:
        req_align = 4 if state_is_bf16 else 8
        raise ValueError(
            f"inplace_state=True requires state with contiguous [Hv, 128, 128], "
            f"{req_align}-byte alignment, and even slot stride >= Hv * 16384"
        )
    state_c = state.contiguous()
    return state_c, min_slot_stride, num_slots, state_is_bf16


def _prepare_cache_indices(
    torch_mod: Any, cache_indices: Optional[Any], expected_len: int
) -> Tuple[Optional[Any], int]:
    if cache_indices is None:
        return None, 1
    if cache_indices.ndim != 1 or int(cache_indices.shape[0]) != expected_len:
        raise ValueError(f"cache_indices expected 1D [{expected_len}], got {tuple(cache_indices.shape)}")
    if cache_indices.dtype == torch_mod.int32:
        idx_is_i32 = 1
        idx_align_mask = 3
    elif cache_indices.dtype == torch_mod.int64:
        idx_is_i32 = 0
        idx_align_mask = 7
    else:
        raise TypeError(f"cache_indices must be int32 or int64, got {cache_indices.dtype}")
    if cache_indices.is_contiguous() and (int(cache_indices.data_ptr()) & idx_align_mask) == 0:
        return cache_indices, idx_is_i32
    return cache_indices.contiguous(), idx_is_i32


def prepare_varlen_chunk_offsets(cu_seqlens: Any, num_tokens: int) -> Tuple[Any, int]:
    """Compute 32-token chunk offsets and total_chunks from cu_seqlens (int64)."""
    torch = _require_torch()
    lib = load_library()
    cu_cpu = cu_seqlens.detach().to(device="cpu", dtype=torch.int64).contiguous()
    if cu_cpu.ndim != 1 or cu_cpu.numel() < 2:
        raise ValueError(f"cu_seqlens must be 1D with length >= 2, got {tuple(cu_cpu.shape)}")
    num_sequences = int(cu_cpu.numel()) - 1
    out_cpu = torch.empty(num_sequences + 1, dtype=torch.int64)
    total_chunks = ctypes.c_int(0)
    status = lib.flash_qla_prepare_varlen_chunk_offsets(
        ctypes.cast(cu_cpu.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
        num_sequences,
        int(num_tokens),
        ctypes.cast(out_cpu.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
        ctypes.byref(total_chunks),
    )
    check_status(status, "flash_qla_prepare_varlen_chunk_offsets", lib)
    out_dev = out_cpu.to(device=cu_seqlens.device)
    ntok_i = int(num_tokens)
    if num_sequences > 0 and (ntok_i % num_sequences) == 0:
        seq_len = ntok_i // num_sequences
        if seq_len >= 32 and (seq_len & 31) == 0:
            cu_list = cu_cpu.tolist()
            if cu_list[0] == 0 and cu_list[-1] == ntok_i and all(
                cu_list[i] == i * seq_len for i in range(1, num_sequences)
            ):
                try:
                    out_dev._flashqla_uniform_meta = (
                        id(cu_seqlens),
                        getattr(cu_seqlens, "_version", -1),
                        ntok_i,
                        num_sequences,
                    )
                except Exception:
                    pass
    return out_dev, int(total_chunks.value)


def cp_cache_bytes(
    batch_size: int,
    num_tokens: int,
    num_sequences: int,
    total_chunks: int,
    is_varlen: bool,
    num_query_heads: int,
    num_value_heads: int,
    state_v_first: bool = False,
    persistent_blocks: int = 0,
    auto_cp: int = 1,
    num_xcds: int = 0,
) -> int:
    lib = load_library()
    if persistent_blocks <= 0:
        try:
            torch_mod = _require_torch()
            persistent_blocks = _resolve_persistent_blocks(
                torch_mod,
                torch_mod.device("cuda", int(torch_mod.cuda.current_device())),
                persistent_blocks,
            )
        except Exception:
            persistent_blocks = 48
    return int(
        lib.flash_qla_cp_cache_bytes(
            int(batch_size),
            int(num_tokens),
            int(num_sequences),
            int(total_chunks),
            1 if is_varlen else 0,
            int(num_query_heads),
            int(num_value_heads),
            1 if state_v_first else 0,
            int(persistent_blocks),
            int(auto_cp),
            int(num_xcds),
        )
    )


def fwd(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    scale: Optional[float] = None,
    initial_state: Optional[Any] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[Any] = None,
    chunk_offsets: Optional[Any] = None,
    total_chunks: Optional[int] = None,
    state_v_first: bool = False,
    use_qk_l2norm: bool = False,
    l2norm_eps: float = 1e-6,
    return_ckpt: bool = False,
    save_h: bool = False,
    return_cp_h0: bool = False,
    persistent_blocks: int = 0,
    auto_cp: int = 1,
    num_xcds: int = 0,
    stream: Optional[Any] = None,
    cache_indices: Optional[Any] = None,
    inplace_state: bool = False,
    has_initial_state: Optional[bool] = None,
    final_state_out: Optional[Any] = None,
    out: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run flash_qla_fwd_ex or flash_qla_fwd_paged on BF16 q/k/v and FP32 g/beta."""
    global _LAST_LIB_OBJ, _LAST_FWD_AUTO_FN, _LAST_FWD_AUTO_STRIDED_FN, _LAST_RMSNORM_GATED_BF16_FN, _LAST_RMSNORM_GATED_FP8_FN, _VARLEN_OFFSET_CACHE
    torch = _TORCH_CACHE if _TORCH_CACHE is not None else _require_torch()
    lib = load_library()
    if lib is _LAST_LIB_OBJ:
        fwd_auto = _LAST_FWD_AUTO_FN
        fwd_auto_strided = _LAST_FWD_AUTO_STRIDED_FN
    else:
        fwd_auto = getattr(lib, "flash_qla_fwd_paged_auto", None)
        fwd_auto_strided = getattr(lib, "flash_qla_fwd_paged_auto_strided", None)
        _LAST_LIB_OBJ = lib
        _LAST_FWD_AUTO_FN = fwd_auto
        _LAST_FWD_AUTO_STRIDED_FN = fwd_auto_strided
        _LAST_RMSNORM_GATED_BF16_FN = getattr(lib, "flash_qla_rmsnorm_gated_bf16", None)
        _LAST_RMSNORM_GATED_FP8_FN = getattr(lib, "flash_qla_rmsnorm_gated_quant_fp8", None)

    bf16 = _DTYPE_BF16
    fp32 = _DTYPE_FP32

    # Batch-level 1-entry cu_seqlens -> (cu_i64, chunk_offsets, total_chunks) cache:
    # eliminates repeated per-layer .to(int64) + D2H prepare_varlen_chunk_offsets stalls
    # across 30+ transformer layers sharing the same query_start_loc tensor, and routes
    # directly into the flash_qla_fwd_paged_auto fast path.
    if (
        cu_seqlens is not None
        and chunk_offsets is None
        and total_chunks is None
        and getattr(q, "ndim", 0) == 4
        and getattr(cu_seqlens, "ndim", 0) == 1
        and int(cu_seqlens.numel()) >= 2
        and getattr(q, "is_cuda", False)
    ):
        T_vl = int(q.shape[1])
        q_dev_idx = q.get_device()
        cu_is_cuda = getattr(cu_seqlens, "is_cuda", False)
        cu_dev_idx = cu_seqlens.get_device() if cu_is_cuda else -1
        cache_key = (
            id(lib),
            id(cu_seqlens),
            int(cu_seqlens.data_ptr()),
            getattr(cu_seqlens, "_version", -1),
            int(cu_seqlens.numel()),
            cu_seqlens.dtype,
            cu_dev_idx,
            q_dev_idx,
            T_vl,
        )
        vc = _VARLEN_OFFSET_CACHE
        if vc is not None and vc[0] == cache_key:
            cu_seqlens, chunk_offsets, total_chunks = vc[2], vc[3], vc[4]
        else:
            cu_src = cu_seqlens
            cu_i64 = (
                cu_src
                if (cu_src.dtype is _DTYPE_I64 and cu_src.is_contiguous() and cu_dev_idx == q_dev_idx)
                else cu_src.to(device=q.device, dtype=_DTYPE_I64).contiguous()
            )
            co_dev, tc_int = prepare_varlen_chunk_offsets(cu_i64, T_vl)
            _VARLEN_OFFSET_CACHE = (cache_key, cu_src, cu_i64, co_dev, tc_int)
            cu_seqlens, chunk_offsets, total_chunks = cu_i64, co_dev, tc_int

    # Ultra-thin hot path for inference prefill (contiguous BF16/FP32 or zero-copy strided [1, T, H, 128] Q/K/V views)
    q_is_contig = q.is_contiguous()
    k_is_contig = k.is_contiguous()
    v_is_contig = v.is_contiguous()
    qkv_all_contig = q_is_contig and k_is_contig and v_is_contig
    q_rs = 0
    k_rs = 0
    v_rs = 0
    qkv_strided_ok = False
    if (
        not qkv_all_contig
        and fwd_auto_strided is not None
        and q.dtype is bf16 and k.dtype is bf16 and v.dtype is bf16
        and q.ndim == 4 and k.ndim == 4 and v.ndim == 4
        and q.shape[0] == 1 and k.shape[0] == 1 and v.shape[0] == 1
        and q.shape[1] == k.shape[1] and q.shape[1] == v.shape[1]
        and q.shape[2] == k.shape[2]
        and q.shape[3] == 128 and k.shape[3] == 128 and v.shape[3] == 128
    ):
        _hq = int(q.shape[2])
        _hv = int(v.shape[2])
        _qst = q.stride()
        _kst = k.stride()
        _vst = v.stride()
        _q_ok = q_is_contig or (_qst[3] == 1 and _qst[2] == 128 and _qst[1] >= _hq * 128 and (_qst[1] & 7) == 0 and (q.data_ptr() & 15) == 0)
        _k_ok = k_is_contig or (_kst[3] == 1 and _kst[2] == 128 and _kst[1] >= _hq * 128 and (_kst[1] & 7) == 0 and (k.data_ptr() & 15) == 0)
        _v_ok = v_is_contig or (_vst[3] == 1 and _vst[2] == 128 and _vst[1] >= _hv * 128 and (_vst[1] & 7) == 0 and (v.data_ptr() & 15) == 0)
        if _q_ok and _k_ok and _v_ok:
            q_rs = 0 if q_is_contig else int(_qst[1])
            k_rs = 0 if k_is_contig else int(_kst[1])
            v_rs = 0 if v_is_contig else int(_vst[1])
            qkv_strided_ok = True

    if (
        (fwd_auto is not None or (qkv_strided_ok and fwd_auto_strided is not None))
        and not return_ckpt
        and not return_cp_h0
        and final_state_out is None
        and q.dtype is bf16 and k.dtype is bf16 and v.dtype is bf16
        and (qkv_all_contig or qkv_strided_ok)
        and g.dtype is fp32 and g.is_contiguous()
        and beta.dtype is fp32 and beta.is_contiguous()
        and q.ndim == 4 and v.ndim == 4
        and (cu_seqlens is None or (chunk_offsets is not None and total_chunks is not None))
        and (initial_state is None or (initial_state.ndim == 4 and initial_state.is_contiguous() and (initial_state.dtype is bf16 or initial_state.dtype is fp32)))
        and (cache_indices is None or (cache_indices.ndim == 1 and cache_indices.is_contiguous() and (cache_indices.dtype is _DTYPE_I32 or cache_indices.dtype is _DTYPE_I64)))
        and (inplace_state or not output_final_state)
    ):
        B, T, Hq, D = q.shape
        Hv = v.shape[2]
        if D == 128 and v.shape[3] == 128 and (cu_seqlens is None or B == 1):
            dev_idx = q.get_device()
            pb = persistent_blocks or _MP_COUNT_CACHE.get(dev_idx) or _resolve_persistent_blocks_idx(torch, dev_idx, 0)
            i64 = _DTYPE_I64
            if cu_seqlens is not None:
                cu_dev = cu_seqlens if (cu_seqlens.dtype is i64 and cu_seqlens.is_contiguous() and cu_seqlens.get_device() == dev_idx) else cu_seqlens.to(device=q.device, dtype=i64).contiguous()
                num_sequences = cu_dev.numel() - 1
                meta = getattr(chunk_offsets, "_flashqla_uniform_meta", None)
                varlen_uniform = (
                    meta is not None
                    and meta == (id(cu_seqlens), getattr(cu_seqlens, "_version", -1), T, num_sequences)
                )
                co_dev = chunk_offsets if (chunk_offsets.dtype is i64 and chunk_offsets.is_contiguous() and chunk_offsets.get_device() == dev_idx) else chunk_offsets.to(device=q.device, dtype=i64).contiguous()
                tc_val = int(total_chunks)
                cu_ptr = cu_dev.data_ptr()
                co_ptr = co_dev.data_ptr()
                is_vl = 1
            else:
                cu_dev = None
                co_dev = None
                num_sequences = B
                varlen_uniform = False
                tc_val = B * ((T + 31) >> 5)
                cu_ptr = 0
                co_ptr = 0
                is_vl = 0

            read_init = (initial_state is not None) if has_initial_state is None else bool(has_initial_state)
            st_ok = (initial_state is None) or (
                initial_state.shape[1] == Hv and initial_state.shape[2] == 128 and initial_state.shape[3] == 128
            )
            idx_ok = (cache_indices is None) or (cache_indices.numel() == num_sequences)
            out_ok = (out is None) or (
                out.dtype is bf16 and out.is_contiguous() and out.shape == (B, T, Hv, 128)
            )
            if st_ok and idx_ok and out_ok and (not read_init or initial_state is not None) and (not inplace_state or initial_state is not None):
                if cache_indices is not None:
                    idx_ptr = cache_indices.data_ptr()
                    idx_i32 = 1 if cache_indices.dtype is _DTYPE_I32 else 0
                else:
                    idx_ptr = 0
                    idx_i32 = 0

                paged_flags = 16 if varlen_uniform else 0
                slot_stride = 0
                num_slots = 0
                if initial_state is not None:
                    st_ptr = initial_state.data_ptr()
                    st_slots = initial_state.shape[0]
                    st_stride = Hv * 16384
                    st_bf16 = initial_state.dtype is bf16
                    is_paged_st = (idx_ptr != 0) or (st_slots != num_sequences)
                    init_ptr = st_ptr if read_init else 0
                    ht_obj = initial_state if inplace_state else None
                    ht_ptr = st_ptr if inplace_state else 0
                    if read_init and is_paged_st:
                        paged_flags |= 1
                        slot_stride = st_stride
                        num_slots = st_slots
                    if inplace_state and is_paged_st:
                        paged_flags |= 2
                        slot_stride = st_stride
                        num_slots = st_slots
                    if read_init and st_bf16:
                        paged_flags |= 4
                    if inplace_state and st_bf16:
                        paged_flags |= 8
                else:
                    init_ptr = 0
                    ht_obj = None
                    ht_ptr = 0

                if out is not None:
                    o = out
                else:
                    dev_obj = _CUDA_DEV_CACHE.get(dev_idx)
                    if dev_obj is None:
                        dev_obj = q.device
                        _CUDA_DEV_CACHE[dev_idx] = dev_obj
                    o = _TORCH_EMPTY((B, T, Hv, 128), dtype=bf16, device=dev_obj)

                if stream is None and _GET_RAW_STREAM_FN is not None:
                    stream_raw = _GET_RAW_STREAM_FN(dev_idx)
                else:
                    stream_raw = _stream_int(torch, q.device, stream)

                if qkv_strided_ok:
                    st_auto = fwd_auto_strided(
                        q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), beta.data_ptr(),
                        init_ptr, cu_ptr, co_ptr, 0, 0, o.data_ptr(), 0, ht_ptr, 0, 0,
                        idx_ptr, idx_i32, paged_flags, slot_stride, num_slots,
                        B, T, num_sequences, Hq, Hv, tc_val, is_vl,
                        1 if state_v_first else 0, pb,
                        0.0 if scale is None else scale,
                        auto_cp, num_xcds,
                        1 if use_qk_l2norm else 0, l2norm_eps,
                        q_rs, k_rs, v_rs, stream_raw,
                    )
                else:
                    st_auto = fwd_auto(
                        q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), beta.data_ptr(),
                        init_ptr, cu_ptr, co_ptr, 0, 0, o.data_ptr(), 0, ht_ptr, 0, 0,
                        idx_ptr, idx_i32, paged_flags, slot_stride, num_slots,
                        B, T, num_sequences, Hq, Hv, tc_val, is_vl,
                        1 if state_v_first else 0, pb,
                        0.0 if scale is None else scale,
                        auto_cp, num_xcds,
                        1 if use_qk_l2norm else 0, l2norm_eps, stream_raw,
                    )
                if st_auto == 0:
                    return {
                        "o": o,
                        "ht": ht_obj,
                        "saved_a": None,
                        "saved_g": None,
                        "saved_h": None,
                        "cp_h0": None,
                        "chunk_offsets": co_dev,
                        "total_chunks": tc_val,
                    }
                if st_auto != FlashQlaStatus.UNSUPPORTED:
                    check_status(st_auto, "flash_qla_fwd_paged_auto", lib)

    if q.dtype is not bf16:
        raise TypeError(f"q must be torch.bfloat16, got {q.dtype}")
    if not q.is_contiguous():
        q = q.contiguous()
    if k.dtype is not bf16:
        raise TypeError(f"k must be torch.bfloat16, got {k.dtype}")
    if not k.is_contiguous():
        k = k.contiguous()
    if v.dtype is not bf16:
        raise TypeError(f"v must be torch.bfloat16, got {v.dtype}")
    if not v.is_contiguous():
        v = v.contiguous()
    if g.dtype is not fp32:
        raise TypeError(f"g must be torch.float32, got {g.dtype}")
    if not g.is_contiguous():
        g = g.contiguous()
    if beta.dtype is not fp32:
        raise TypeError(f"beta must be torch.float32, got {beta.dtype}")
    if not beta.is_contiguous():
        beta = beta.contiguous()

    q_dev = q.device
    persistent_blocks = _resolve_persistent_blocks(torch, q_dev, persistent_blocks)

    q_shape = q.shape
    v_shape = v.shape
    if len(q_shape) != 4 or len(v_shape) != 4:
        raise ValueError(f"Expected 4D [B, T, H, 128] tensors, got q={tuple(q_shape)}, v={tuple(v_shape)}")
    B, T, Hq, D = q_shape
    Hv = v_shape[2]
    if D != 128 or v_shape[3] != 128:
        raise ValueError(f"Head dim must be 128, got q_d={D}, v_d={v_shape[3]}")

    is_varlen = cu_seqlens is not None
    varlen_uniform = False
    if is_varlen:
        if B != 1:
            raise ValueError(f"Varlen mode requires B=1, got B={B}")
        i64 = torch.int64
        if cu_seqlens.dtype is i64 and cu_seqlens.device == q_dev and cu_seqlens.is_contiguous():
            cu_dev = cu_seqlens
        else:
            cu_dev = cu_seqlens.to(device=q_dev, dtype=i64).contiguous()
        num_sequences = cu_dev.numel() - 1
        if chunk_offsets is None or total_chunks is None:
            chunk_offsets_dev, total_chunks_val = prepare_varlen_chunk_offsets(cu_dev, T)
            meta = getattr(chunk_offsets_dev, "_flashqla_uniform_meta", None)
            varlen_uniform = (
                meta is not None
                and meta == (id(cu_dev), getattr(cu_dev, "_version", -1), T, num_sequences)
            )
        else:
            meta = getattr(chunk_offsets, "_flashqla_uniform_meta", None)
            varlen_uniform = (
                meta is not None
                and meta == (id(cu_seqlens), getattr(cu_seqlens, "_version", -1), T, num_sequences)
            )
            if chunk_offsets.dtype is i64 and chunk_offsets.device == q_dev and chunk_offsets.is_contiguous():
                chunk_offsets_dev = chunk_offsets
            else:
                chunk_offsets_dev = chunk_offsets.to(device=q_dev, dtype=i64).contiguous()
            total_chunks_val = int(total_chunks)
    else:
        cu_dev = None
        chunk_offsets_dev = None
        num_sequences = B
        total_chunks_val = B * ((T + 31) >> 5)

    read_initial_state = (initial_state is not None) if has_initial_state is None else bool(has_initial_state)
    if read_initial_state and initial_state is None:
        raise ValueError("initial_state must be provided when has_initial_state=True")
    if inplace_state and initial_state is None and final_state_out is None:
        raise ValueError("inplace_state=True requires initial_state or final_state_out")
    if inplace_state and initial_state is not None and final_state_out is not None and final_state_out is not initial_state:
        raise ValueError("Cannot specify both inplace_state=True and a distinct final_state_out tensor")

    indices_in, idx_is_i32 = _prepare_cache_indices(torch, cache_indices, num_sequences)
    write_ht = bool(output_final_state or inplace_state or (final_state_out is not None))
    any_bf16_state = (
        (initial_state is not None and initial_state.dtype is bf16)
        or (final_state_out is not None and final_state_out.dtype is bf16)
    )
    use_paged = (indices_in is not None) or inplace_state or (final_state_out is not None) or any_bf16_state

    if out is not None:
        if out.dtype is not bf16 or tuple(out.shape) != (B, T, Hv, 128) or not out.is_contiguous():
            raise ValueError(f"out must be contiguous BF16 [{B}, {T}, {Hv}, 128], got {out.dtype} {tuple(out.shape)}")
        o = out
    else:
        o = torch.empty((B, T, Hv, 128), dtype=bf16, device=q_dev)
    saved_a = torch.empty((B, T, Hv, 32), dtype=bf16, device=q_dev) if return_ckpt else None
    saved_g = torch.empty((B, T, Hv), dtype=fp32, device=q_dev) if return_ckpt else None
    saved_h = torch.empty((total_chunks_val, Hv, 128, 128), dtype=bf16, device=q_dev) if (return_ckpt and save_h) else None

    cp_h0 = None
    cp_bytes = 0
    if return_cp_h0:
        cp_bytes = cp_cache_bytes(
            B, T, num_sequences, total_chunks_val, is_varlen, Hq, Hv,
            state_v_first=state_v_first, persistent_blocks=persistent_blocks,
            auto_cp=auto_cp, num_xcds=num_xcds,
        )
        if cp_bytes > 0:
            cp_h0 = torch.empty(cp_bytes // 4, dtype=fp32, device=q_dev)

    init_in = None
    ht = None
    paged_flags = 0
    slot_stride_elems = 0
    num_slots = 0

    if not use_paged:
        if read_initial_state:
            init_in = _ensure_contig_fp32(torch, initial_state, "initial_state")
        if write_ht:
            ht = torch.empty((num_sequences, Hv, 128, 128), dtype=fp32, device=q_dev)
    else:
        init_pool = None
        init_stride = 0
        init_slots = 0
        init_bf16 = False
        if initial_state is not None:
            init_pool, init_stride, init_slots, init_bf16 = _prepare_strided_state(
                torch, initial_state, Hv, inplace_state
            )

        out_pool = None
        out_stride = 0
        out_slots = 0
        out_bf16 = False
        if final_state_out is not None:
            out_pool, out_stride, out_slots, out_bf16 = _prepare_strided_state(
                torch, final_state_out, Hv, True
            )

        init_in = init_pool if read_initial_state else None
        init_is_paged = (init_in is not None) and (
            (indices_in is not None) or (init_stride != Hv * 16384) or (init_slots != num_sequences)
        )
        init_in_bf16 = bool(init_in is not None and init_bf16)

        if inplace_state:
            ht = init_pool if init_pool is not None else out_pool
            ht_stride = init_stride if init_pool is not None else out_stride
            ht_slots = init_slots if init_pool is not None else out_slots
            ht_is_bf16 = init_bf16 if init_pool is not None else out_bf16
            ht_is_paged = (indices_in is not None) or (ht_stride != Hv * 16384) or (ht_slots != num_sequences)
        elif out_pool is not None:
            ht = out_pool
            ht_stride = out_stride
            ht_slots = out_slots
            ht_is_bf16 = out_bf16
            ht_is_paged = (indices_in is not None) or (ht_stride != Hv * 16384) or (ht_slots != num_sequences)
        elif write_ht:
            ht_dtype = bf16 if init_in_bf16 else fp32
            ht = torch.empty((num_sequences, Hv, 128, 128), dtype=ht_dtype, device=q_dev)
            ht_stride = Hv * 16384
            ht_slots = num_sequences
            ht_is_bf16 = (ht_dtype is bf16)
            ht_is_paged = False
        else:
            ht = None
            ht_stride = 0
            ht_slots = 0
            ht_is_bf16 = False
            ht_is_paged = False

        if init_is_paged and ht_is_paged and (init_stride != ht_stride or init_slots != ht_slots):
            raise ValueError(
                f"initial_state and final_state_out pools must have matching slot stride and slot count "
                f"({init_slots}/{init_stride} vs {ht_slots}/{ht_stride})"
            )

        if init_is_paged:
            paged_flags |= FLASH_QLA_FWD_STATE_FLAG_PAGED_INIT
            slot_stride_elems = init_stride
            num_slots = init_slots
        if ht_is_paged:
            paged_flags |= FLASH_QLA_FWD_STATE_FLAG_PAGED_HT
            slot_stride_elems = ht_stride
            num_slots = ht_slots
        if init_in_bf16:
            paged_flags |= FLASH_QLA_FWD_STATE_FLAG_INIT_BF16
        if ht is not None and ht_is_bf16:
            paged_flags |= FLASH_QLA_FWD_STATE_FLAG_HT_BF16
    stream_raw = _stream_int(torch, q_dev, stream)
    fwd_auto = getattr(lib, "flash_qla_fwd_paged_auto", None)
    if varlen_uniform and fwd_auto is not None:
        paged_flags |= FLASH_QLA_FWD_STATE_FLAG_VARLEN_UNIFORM_CHUNKS
    if fwd_auto is not None:
        st_auto = int(
            fwd_auto(
                q.data_ptr(),
                k.data_ptr(),
                v.data_ptr(),
                g.data_ptr(),
                beta.data_ptr(),
                0 if init_in is None else init_in.data_ptr(),
                0 if cu_dev is None else cu_dev.data_ptr(),
                0 if chunk_offsets_dev is None else chunk_offsets_dev.data_ptr(),
                0 if saved_a is None else saved_a.data_ptr(),
                0 if saved_g is None else saved_g.data_ptr(),
                o.data_ptr(),
                0 if saved_h is None else saved_h.data_ptr(),
                0 if ht is None else ht.data_ptr(),
                0 if cp_h0 is None else cp_h0.data_ptr(),
                cp_bytes,
                0 if indices_in is None else indices_in.data_ptr(),
                idx_is_i32,
                paged_flags,
                slot_stride_elems,
                num_slots,
                B,
                T,
                num_sequences,
                Hq,
                Hv,
                total_chunks_val,
                1 if is_varlen else 0,
                1 if state_v_first else 0,
                persistent_blocks,
                0.0 if scale is None else float(scale),
                int(auto_cp),
                int(num_xcds),
                1 if use_qk_l2norm else 0,
                float(l2norm_eps),
                stream_raw,
            )
        )
        if st_auto == FlashQlaStatus.SUCCESS:
            return {
                "o": o,
                "ht": ht,
                "saved_a": saved_a,
                "saved_g": saved_g,
                "saved_h": saved_h,
                "cp_h0": cp_h0,
                "chunk_offsets": chunk_offsets_dev,
                "total_chunks": total_chunks_val,
            }
        if st_auto != FlashQlaStatus.UNSUPPORTED:
            check_status(st_auto, "flash_qla_fwd_paged_auto", lib)

    p = FlashQlaFwdPagedParams() if use_paged else FlashQlaFwdExParams()
    ex_p = p.base if use_paged else p
    if use_paged:
        lib.flash_qla_fwd_paged_params_init(ctypes.byref(p))
    else:
        lib.flash_qla_fwd_ex_params_init(ctypes.byref(p))

    ex_p.base.q_ptr = _data_ptr(q)
    ex_p.base.k_ptr = _data_ptr(k)
    ex_p.base.v_ptr = _data_ptr(v)
    ex_p.base.raw_g_ptr = _data_ptr(g)
    ex_p.base.beta_ptr = _data_ptr(beta)
    ex_p.base.initial_state_ptr = _data_ptr(init_in)
    ex_p.base.cu_seqlens_ptr = _data_ptr(cu_dev)
    ex_p.base.chunk_offsets_ptr = _data_ptr(chunk_offsets_dev)
    ex_p.base.a_ptr = _data_ptr(saved_a)
    ex_p.base.g_ptr = _data_ptr(saved_g)
    ex_p.base.o_ptr = _data_ptr(o)
    ex_p.base.h_ptr = _data_ptr(saved_h)
    ex_p.base.ht_ptr = _data_ptr(ht)
    ex_p.base.batch_size = B
    ex_p.base.num_tokens = T
    ex_p.base.num_sequences = num_sequences
    ex_p.base.num_query_heads = Hq
    ex_p.base.num_value_heads = Hv
    ex_p.base.total_chunks = total_chunks_val
    ex_p.base.is_varlen = 1 if is_varlen else 0
    ex_p.base.state_v_first = 1 if state_v_first else 0
    ex_p.base.persistent_blocks = int(persistent_blocks)
    ex_p.base.scale = 0.0 if scale is None else float(scale)
    ex_p.base.auto_cp = int(auto_cp)
    ex_p.base.num_xcds = int(num_xcds)
    ex_p.use_qk_l2norm = 1 if use_qk_l2norm else 0
    ex_p.l2norm_eps = float(l2norm_eps)
    ex_p.cp_h0_ptr = _data_ptr(cp_h0)
    ex_p.cp_h0_bytes = int(cp_bytes)

    if use_paged:
        p.state_indices_ptr = _data_ptr(indices_in)
        p.state_indices_is_i32 = idx_is_i32
        p.paged_state_flags = paged_flags
        p.state_slot_stride_elems = slot_stride_elems
        p.num_state_slots = num_slots
        ws_bytes = int(lib.flash_qla_fwd_paged_workspace_bytes(ctypes.byref(p)))
        ws = torch.empty(ws_bytes, dtype=torch.uint8, device=q_dev) if ws_bytes > 0 else None
        check_status(
            lib.flash_qla_fwd_paged_bind_workspace(ctypes.byref(p), _data_ptr(ws), ws_bytes),
            "flash_qla_fwd_paged_bind_workspace",
            lib,
        )
        check_status(
            lib.flash_qla_fwd_paged(ctypes.byref(p), ctypes.c_void_p(stream_raw)),
            "flash_qla_fwd_paged",
            lib,
        )
    else:
        ws_bytes = int(lib.flash_qla_fwd_ex_workspace_bytes(ctypes.byref(p)))
        ws = torch.empty(ws_bytes, dtype=torch.uint8, device=q_dev) if ws_bytes > 0 else None
        check_status(
            lib.flash_qla_fwd_ex_bind_workspace(ctypes.byref(p), _data_ptr(ws), ws_bytes),
            "flash_qla_fwd_ex_bind_workspace",
            lib,
        )
        check_status(
            lib.flash_qla_fwd_ex(ctypes.byref(p), ctypes.c_void_p(stream_raw)),
            "flash_qla_fwd_ex",
            lib,
        )

    return {
        "o": o,
        "ht": ht,
        "saved_a": saved_a,
        "saved_g": saved_g,
        "saved_h": saved_h,
        "cp_h0": cp_h0,
        "chunk_offsets": chunk_offsets_dev,
        "total_chunks": total_chunks_val,
    }


def bwd(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    dout: Any,
    *,
    scale: Optional[float] = None,
    initial_state: Optional[Any] = None,
    dht: Optional[Any] = None,
    cu_seqlens: Optional[Any] = None,
    chunk_offsets: Optional[Any] = None,
    total_chunks: Optional[int] = None,
    state_v_first: bool = False,
    use_qk_l2norm: bool = False,
    l2norm_eps: float = 1e-6,
    saved_a: Optional[Any] = None,
    saved_g: Optional[Any] = None,
    saved_h: Optional[Any] = None,
    cp_h0: Optional[Any] = None,
    persistent_blocks: int = 0,
    auto_cp: int = 1,
    num_xcds: int = 0,
    stream: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run flash_qla_bwd_ex and return dict(dq, dk, dv, dg, dbeta, dh0)."""
    torch = _require_torch()
    lib = load_library()

    q = _ensure_contig_bf16(torch, q, "q")
    k = _ensure_contig_bf16(torch, k, "k")
    v = _ensure_contig_bf16(torch, v, "v")
    dout = _ensure_contig_bf16(torch, dout, "dout")
    g = _ensure_contig_fp32(torch, g, "g")
    beta = _ensure_contig_fp32(torch, beta, "beta")
    persistent_blocks = _resolve_persistent_blocks(torch, q.device, persistent_blocks)

    B, T, Hq, _ = (int(x) for x in q.shape)
    Hv = int(v.shape[2])

    is_varlen = cu_seqlens is not None
    if is_varlen:
        cu_dev = cu_seqlens.to(device=q.device, dtype=torch.int64).contiguous()
        num_sequences = int(cu_dev.numel()) - 1
        if chunk_offsets is None or total_chunks is None:
            chunk_offsets_dev, total_chunks_val = prepare_varlen_chunk_offsets(cu_dev, T)
        else:
            chunk_offsets_dev = chunk_offsets.to(device=q.device, dtype=torch.int64).contiguous()
            total_chunks_val = int(total_chunks)
    else:
        cu_dev = None
        chunk_offsets_dev = None
        num_sequences = B
        total_chunks_val = B * ((T + 31) // 32)

    if initial_state is not None:
        initial_state = _ensure_contig_fp32(torch, initial_state, "initial_state")
    if dht is not None:
        dht = _ensure_contig_fp32(torch, dht, "dht")
    if saved_a is not None:
        saved_a = _ensure_contig_bf16(torch, saved_a, "saved_a")
    if saved_g is not None:
        saved_g = _ensure_contig_fp32(torch, saved_g, "saved_g")
    if saved_h is not None:
        saved_h = _ensure_contig_bf16(torch, saved_h, "saved_h")
    if cp_h0 is not None:
        cp_h0 = _ensure_contig_fp32(torch, cp_h0, "cp_h0")

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dg = torch.empty_like(g)
    dbeta = torch.empty_like(beta)
    dh0 = torch.empty((num_sequences, Hv, 128, 128), dtype=torch.float32, device=q.device) if initial_state is not None else None

    p = FlashQlaBwdExParams()
    lib.flash_qla_bwd_ex_params_init(ctypes.byref(p))
    p.base.q_ptr = _data_ptr(q)
    p.base.k_ptr = _data_ptr(k)
    p.base.v_ptr = _data_ptr(v)
    p.base.raw_g_ptr = _data_ptr(g)
    p.base.beta_ptr = _data_ptr(beta)
    p.base.dout_ptr = _data_ptr(dout)
    p.base.initial_state_ptr = _data_ptr(initial_state)
    p.base.dht_ptr = _data_ptr(dht)
    p.base.cu_seqlens_ptr = _data_ptr(cu_dev)
    p.base.chunk_offsets_ptr = _data_ptr(chunk_offsets_dev)
    p.base.dq_ptr = _data_ptr(dq)
    p.base.dk_ptr = _data_ptr(dk)
    p.base.dv_ptr = _data_ptr(dv)
    p.base.dg_ptr = _data_ptr(dg)
    p.base.dbeta_ptr = _data_ptr(dbeta)
    p.base.dh0_ptr = _data_ptr(dh0)
    p.base.batch_size = B
    p.base.num_tokens = T
    p.base.num_sequences = num_sequences
    p.base.num_query_heads = Hq
    p.base.num_value_heads = Hv
    p.base.total_chunks = total_chunks_val
    p.base.is_varlen = 1 if is_varlen else 0
    p.base.state_v_first = 1 if state_v_first else 0
    p.base.has_initial_state = 1 if initial_state is not None else 0
    p.base.has_dht = 1 if dht is not None else 0
    p.base.persistent_blocks = int(persistent_blocks)
    p.base.scale = 0.0 if scale is None else float(scale)
    p.base.auto_cp = int(auto_cp)
    p.base.num_xcds = int(num_xcds)
    p.ckpt.saved_a_ptr = _data_ptr(saved_a)
    p.ckpt.saved_g_ptr = _data_ptr(saved_g)
    p.ckpt.saved_h_ptr = _data_ptr(saved_h)
    p.use_qk_l2norm = 1 if use_qk_l2norm else 0
    p.l2norm_eps = float(l2norm_eps)
    p.cp_h0_ptr = _data_ptr(cp_h0)
    p.cp_h0_bytes = 0 if cp_h0 is None else int(cp_h0.numel() * cp_h0.element_size())

    ws_bytes = int(lib.flash_qla_bwd_ex_workspace_bytes(ctypes.byref(p)))
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=q.device) if ws_bytes > 0 else None
    check_status(
        lib.flash_qla_bwd_ex_bind_workspace(ctypes.byref(p), _data_ptr(ws), ws_bytes),
        "flash_qla_bwd_ex_bind_workspace",
        lib,
    )
    check_status(lib.flash_qla_bwd_ex(ctypes.byref(p), _stream_ptr(torch, q.device, stream)), "flash_qla_bwd_ex", lib)

    return {"dq": dq, "dk": dk, "dv": dv, "dg": dg, "dbeta": dbeta, "dh0": dh0}


def decode(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    state: Any,
    *,
    scale: Optional[float] = None,
    state_v_first: bool = False,
    use_qk_l2norm: bool = False,
    l2norm_eps: float = 1e-6,
    inplace_state: bool = False,
    num_xcds: int = 0,
    stream: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """Run zero-workspace T=1 recurrent decode (flash_qla_decode_ex)."""
    torch = _require_torch()
    lib = load_library()

    squeeze_t = False
    if q.ndim == 4:
        if int(q.shape[1]) != 1:
            raise ValueError(f"decode requires T=1, got q.shape={tuple(q.shape)}")
        q_in, k_in, v_in = q[:, 0], k[:, 0], v[:, 0]
        g_in = g[:, 0] if g.ndim == 3 else g
        beta_in = beta[:, 0] if beta.ndim == 3 else beta
    elif q.ndim == 3:
        squeeze_t = True
        q_in, k_in, v_in, g_in, beta_in = q, k, v, g, beta
    else:
        raise ValueError(f"Expected 3D [B, H, 128] or 4D [B, 1, H, 128] q, got {tuple(q.shape)}")

    q_in = _ensure_contig_bf16(torch, q_in, "q")
    k_in = _ensure_contig_bf16(torch, k_in, "k")
    v_in = _ensure_contig_bf16(torch, v_in, "v")
    g_in = _ensure_contig_fp32(torch, g_in, "g")
    beta_in = _ensure_contig_fp32(torch, beta_in, "beta")
    if state.dtype == torch.bfloat16:
        return decode_paged(
            q, k, v, state,
            g=g, beta=beta,
            scale=scale,
            state_v_first=state_v_first,
            use_qk_l2norm=use_qk_l2norm,
            l2norm_eps=l2norm_eps,
            inplace_state=inplace_state,
            num_xcds=num_xcds,
            stream=stream,
        )
    state = _ensure_contig_fp32(torch, state, "state")

    B, Hq, D = (int(x) for x in q_in.shape)
    Hv = int(v_in.shape[1])
    if D != 128 or int(v_in.shape[2]) != 128:
        raise ValueError(f"Head dim must be 128, got q_d={D}, v_d={int(v_in.shape[2])}")
    if int(k_in.shape[0]) != B:
        raise ValueError(f"k batch size {int(k_in.shape[0])} does not match q batch size {B}")
    if int(v_in.shape[0]) != B:
        raise ValueError(f"v batch size {int(v_in.shape[0])} does not match q batch size {B}")
    if Hq <= 0 or Hv <= 0 or (Hv % Hq) != 0:
        raise ValueError(f"num_value_heads ({Hv}) must be a positive multiple of num_query_heads ({Hq})")

    o = torch.empty((B, Hv, 128), dtype=torch.bfloat16, device=q_in.device)
    new_state = state if inplace_state else torch.empty_like(state)

    p = FlashQlaDecodeExParams()
    lib.flash_qla_decode_ex_params_init(ctypes.byref(p))
    p.base.q_ptr = _data_ptr(q_in)
    p.base.k_ptr = _data_ptr(k_in)
    p.base.v_ptr = _data_ptr(v_in)
    p.base.raw_g_ptr = _data_ptr(g_in)
    p.base.beta_ptr = _data_ptr(beta_in)
    p.base.state_ptr = _data_ptr(state)
    p.base.o_ptr = _data_ptr(o)
    p.base.new_state_ptr = _data_ptr(new_state)
    p.base.batch_size = B
    p.base.num_query_heads = Hq
    p.base.num_value_heads = Hv
    p.base.state_v_first = 1 if state_v_first else 0
    p.base.scale = 0.0 if scale is None else float(scale)
    p.base.num_xcds = int(num_xcds)
    p.use_qk_l2norm = 1 if use_qk_l2norm else 0
    p.l2norm_eps = float(l2norm_eps)

    check_status(
        lib.flash_qla_decode_ex(ctypes.byref(p), _stream_ptr(torch, q_in.device, stream)),
        "flash_qla_decode_ex",
        lib,
    )
    return (o, new_state) if squeeze_t else (o.unsqueeze(1), new_state)


def decode_paged(
    q: Any,
    k: Any,
    v: Any,
    state: Any,
    *,
    g: Optional[Any] = None,
    beta: Optional[Any] = None,
    cache_indices: Optional[Any] = None,
    a: Optional[Any] = None,
    b: Optional[Any] = None,
    a_log: Optional[Any] = None,
    dt_bias: Optional[Any] = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    scale: Optional[float] = None,
    state_v_first: bool = False,
    use_qk_l2norm: bool = False,
    l2norm_eps: float = 1e-6,
    inplace_state: bool = False,
    num_xcds: int = 0,
    stream: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """Run zero-workspace T=1 paged recurrent decode with optional fused gating and strided QKV."""
    torch = _require_torch()
    lib = load_library()

    squeeze_t = False
    if q.ndim == 4:
        if int(q.shape[1]) != 1 or k.ndim != 4 or v.ndim != 4 or int(k.shape[1]) != 1 or int(v.shape[1]) != 1:
            raise ValueError(
                f"decode_paged requires T=1, got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
            )
        q_in, k_in, v_in = q[:, 0], k[:, 0], v[:, 0]
    elif q.ndim == 3:
        if k.ndim != 3 or v.ndim != 3:
            raise ValueError(
                f"decode_paged requires matching 3D q/k/v, got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
            )
        squeeze_t = True
        q_in, k_in, v_in = q, k, v
    else:
        raise ValueError(f"Expected 3D [B, H, 128] or 4D [B, 1, H, 128] q, got {tuple(q.shape)}")

    B, Hq, D = (int(x) for x in q_in.shape)
    Hv = int(v_in.shape[1])
    if D != 128 or int(v_in.shape[2]) != 128:
        raise ValueError(f"Head dim must be 128, got q_d={D}, v_d={int(v_in.shape[2])}")
    if int(k_in.shape[0]) != B:
        raise ValueError(f"k batch size {int(k_in.shape[0])} does not match q batch size {B}")
    if int(v_in.shape[0]) != B:
        raise ValueError(f"v batch size {int(v_in.shape[0])} does not match q batch size {B}")
    if Hq <= 0 or Hv <= 0 or (Hv % Hq) != 0:
        raise ValueError(f"num_value_heads ({Hv}) must be a positive multiple of num_query_heads ({Hq})")

    q_in, q_row_stride = _prepare_strided_qkv_bf16(torch, q_in, "q", Hq)
    k_in, k_row_stride = _prepare_strided_qkv_bf16(torch, k_in, "k", Hq)
    v_in, v_row_stride = _prepare_strided_qkv_bf16(torch, v_in, "v", Hv)
    state_in, slot_stride_elems, num_slots, state_is_bf16 = _prepare_strided_state(
        torch, state, Hv, inplace_state
    )

    indices_in, idx_is_i32 = _prepare_cache_indices(torch, cache_indices, B)

    has_fused = any(x is not None for x in (a, b, a_log, dt_bias))
    g_in = None
    beta_in = None
    a_in = None
    b_in = None
    a_log_in = None
    dt_bias_in = None
    gating_ab_is_fp32 = 0
    dt_bias_is_bf16 = 0

    if has_fused:
        if any(x is None for x in (a, b, a_log, dt_bias)):
            raise ValueError("a, b, a_log, and dt_bias must all be provided when fuse_gating is enabled")
        a_in = a[:, 0] if a.ndim == 3 and int(a.shape[1]) == 1 else a
        b_in = b[:, 0] if b.ndim == 3 and int(b.shape[1]) == 1 else b
        if a_in.ndim != 2 or tuple(a_in.shape) != (B, Hv):
            raise ValueError(f"a expected [{B}, {Hv}], got {tuple(a.shape)}")
        if b_in.ndim != 2 or tuple(b_in.shape) != (B, Hv):
            raise ValueError(f"b expected [{B}, {Hv}], got {tuple(b.shape)}")
        if a_in.dtype != b_in.dtype or a_in.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(f"a and b must have matching bfloat16 or float32 dtype, got {a_in.dtype} and {b_in.dtype}")
        gating_ab_is_fp32 = 1 if a_in.dtype == torch.float32 else 0
        a_in = a_in if a_in.is_contiguous() else a_in.contiguous()
        b_in = b_in if b_in.is_contiguous() else b_in.contiguous()

        if a_log.ndim != 1 or int(a_log.shape[0]) != Hv:
            raise ValueError(f"a_log expected [{Hv}], got {tuple(a_log.shape)}")
        a_log_in = _ensure_contig_fp32(torch, a_log, "a_log")

        if dt_bias.ndim != 1 or int(dt_bias.shape[0]) != Hv:
            raise ValueError(f"dt_bias expected [{Hv}], got {tuple(dt_bias.shape)}")
        if dt_bias.dtype == torch.float32:
            dt_bias_is_bf16 = 0
        elif dt_bias.dtype == torch.bfloat16:
            dt_bias_is_bf16 = 1
        else:
            raise TypeError(f"dt_bias must be float32 or bfloat16, got {dt_bias.dtype}")
        dt_bias_in = dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()
    else:
        if g is None or beta is None:
            raise ValueError("Either (g, beta) or (a, b, a_log, dt_bias) must be provided")
        g_in = g[:, 0] if g.ndim == 3 and int(g.shape[1]) == 1 else g
        beta_in = beta[:, 0] if beta.ndim == 3 and int(beta.shape[1]) == 1 else beta
        if tuple(g_in.shape) != (B, Hv) or tuple(beta_in.shape) != (B, Hv):
            raise ValueError(f"g and beta expected [{B}, {Hv}], got g={tuple(g.shape)}, beta={tuple(beta.shape)}")
        g_in = _ensure_contig_fp32(torch, g_in, "g")
        beta_in = _ensure_contig_fp32(torch, beta_in, "beta")

    o = torch.empty((B, Hv, 128), dtype=torch.bfloat16, device=q_in.device)
    if inplace_state:
        new_state = state_in
    elif slot_stride_elems == Hv * 16384:
        new_state = torch.empty((num_slots, Hv, 128, 128), dtype=state_in.dtype, device=q_in.device)
    else:
        new_state = torch.empty_strided(
            (num_slots, Hv, 128, 128),
            (slot_stride_elems, 16384, 128, 1),
            dtype=state_in.dtype,
            device=q_in.device,
        )
    if not inplace_state and (indices_in is not None or num_slots != B):
        new_state.copy_(state_in)

    p = FlashQlaDecodePagedParams()
    lib.flash_qla_decode_paged_params_init(ctypes.byref(p))
    p.base.base.q_ptr = _data_ptr(q_in)
    p.base.base.k_ptr = _data_ptr(k_in)
    p.base.base.v_ptr = _data_ptr(v_in)
    p.base.base.raw_g_ptr = _data_ptr(g_in)
    p.base.base.beta_ptr = _data_ptr(beta_in)
    p.base.base.state_ptr = _data_ptr(state_in)
    p.base.base.o_ptr = _data_ptr(o)
    p.base.base.new_state_ptr = _data_ptr(new_state)
    p.base.base.batch_size = B
    p.base.base.num_query_heads = Hq
    p.base.base.num_value_heads = Hv
    p.base.base.state_v_first = 1 if state_v_first else 0
    p.base.base.scale = 0.0 if scale is None else float(scale)
    p.base.base.num_xcds = int(num_xcds)
    p.base.use_qk_l2norm = 1 if use_qk_l2norm else 0
    p.base.l2norm_eps = float(l2norm_eps)

    p.state_indices_ptr = _data_ptr(indices_in)
    p.state_indices_is_i32 = idx_is_i32
    p.state_is_bf16 = 1 if state_is_bf16 else 0
    p.state_slot_stride_elems = slot_stride_elems
    p.num_state_slots = num_slots
    p.fuse_gating = 1 if has_fused else 0
    p.gating_ab_is_fp32 = gating_ab_is_fp32
    p.dt_bias_is_bf16 = dt_bias_is_bf16
    p.a_ptr = _data_ptr(a_in)
    p.b_ptr = _data_ptr(b_in)
    p.a_log_ptr = _data_ptr(a_log_in)
    p.dt_bias_ptr = _data_ptr(dt_bias_in)
    p.softplus_beta = float(softplus_beta)
    p.softplus_threshold = float(softplus_threshold)
    p.q_row_stride_elems = q_row_stride
    p.k_row_stride_elems = k_row_stride
    p.v_row_stride_elems = v_row_stride

    check_status(
        lib.flash_qla_decode_paged(ctypes.byref(p), _stream_ptr(torch, q_in.device, stream)),
        "flash_qla_decode_paged",
        lib,
    )
    return (o, new_state) if squeeze_t else (o.unsqueeze(1), new_state)


def chunk_gated_delta_rule(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    scale: Optional[float] = None,
    initial_state: Optional[Any] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[Any] = None,
    use_qk_l2norm_in_kernel: bool = False,
    state_v_first: bool = False,
    l2norm_eps: float = 1e-6,
    auto_cp: int = 1,
    num_xcds: int = 0,
    save_h: bool = False,
) -> Tuple[Any, Optional[Any]]:
    """FLA-compatible chunked GDN entrypoint with PyTorch autograd support."""
    torch = _require_torch()

    needs_grad = any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (q, k, v, g, beta, initial_state)
    )
    if not needs_grad:
        res = fwd(
            q, k, v, g, beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            state_v_first=state_v_first,
            use_qk_l2norm=use_qk_l2norm_in_kernel,
            l2norm_eps=l2norm_eps,
            auto_cp=auto_cp,
            num_xcds=num_xcds,
        )
        return res["o"], res["ht"]

    class _ChunkGDNFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q_, k_, v_, g_, beta_, init_state_):
            res = fwd(
                q_, k_, v_, g_, beta_,
                scale=scale,
                initial_state=init_state_,
                output_final_state=output_final_state,
                cu_seqlens=cu_seqlens,
                state_v_first=state_v_first,
                use_qk_l2norm=use_qk_l2norm_in_kernel,
                l2norm_eps=l2norm_eps,
                return_ckpt=True,
                save_h=bool(save_h and (not state_v_first)),
                return_cp_h0=True,
                auto_cp=auto_cp,
                num_xcds=num_xcds,
            )
            ctx.save_for_backward(
                q_, k_, v_, g_, beta_, init_state_,
                res["saved_a"], res["saved_g"], res["saved_h"], res["cp_h0"], res["chunk_offsets"],
            )
            ctx.total_chunks = res["total_chunks"]
            return (res["o"], res["ht"]) if output_final_state else res["o"]

        @staticmethod
        def backward(ctx, *grad_outputs):
            (
                q_, k_, v_, g_, beta_, init_state_,
                saved_a, saved_g, saved_h, cp_h0, chunk_offsets_dev,
            ) = ctx.saved_tensors
            dout = grad_outputs[0]
            dht = grad_outputs[1] if (output_final_state and len(grad_outputs) > 1) else None
            grads = bwd(
                q_, k_, v_, g_, beta_, dout,
                scale=scale,
                initial_state=init_state_,
                dht=dht,
                cu_seqlens=cu_seqlens,
                chunk_offsets=chunk_offsets_dev,
                total_chunks=ctx.total_chunks,
                state_v_first=state_v_first,
                use_qk_l2norm=use_qk_l2norm_in_kernel,
                l2norm_eps=l2norm_eps,
                saved_a=saved_a,
                saved_g=saved_g,
                saved_h=saved_h,
                cp_h0=cp_h0,
                auto_cp=auto_cp,
                num_xcds=num_xcds,
            )
            return grads["dq"], grads["dk"], grads["dv"], grads["dg"], grads["dbeta"], grads["dh0"]

    out = _ChunkGDNFn.apply(q, k, v, g, beta, initial_state)
    return out if output_final_state else (out, None)


def fused_recurrent_gated_delta_rule(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    scale: Optional[float] = None,
    initial_state: Optional[Any] = None,
    output_final_state: bool = True,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    state_v_first: bool = False,
    l2norm_eps: float = 1e-6,
    num_xcds: int = 0,
) -> Tuple[Any, Optional[Any]]:
    """FLA-compatible T=1 recurrent decode entrypoint."""
    if initial_state is None:
        torch = _require_torch()
        B = int(q.shape[0])
        Hv = int(v.shape[2] if v.ndim == 4 else v.shape[1])
        initial_state = torch.zeros((B, Hv, 128, 128), dtype=torch.float32, device=q.device)
    o, new_state = decode(
        q, k, v, g, beta, initial_state,
        scale=scale,
        state_v_first=state_v_first,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        l2norm_eps=l2norm_eps,
        inplace_state=inplace_final_state,
        num_xcds=num_xcds,
    )
    return o, (new_state if output_final_state else None)


def _prepare_rmsnorm_bf16_tensor(t: Any, name: str, expected_shape: Tuple[int, ...], hv: int, bf16: Any) -> Tuple[Any, int]:
    """Validate/normalize BF16 [..., Hv, 128] tensor, returning (tensor, row_stride_elems)."""
    if t.dtype is not bf16:
        raise TypeError(f"{name} must be torch.bfloat16, got {t.dtype}")
    if tuple(t.shape) != expected_shape:
        raise ValueError(f"{name} shape mismatch: expected {expected_shape}, got {tuple(t.shape)}")
    if t.is_contiguous():
        return t, 0
    if t.ndim == 3:
        st = t.stride()
        if st[2] == 1 and st[1] == 128 and st[0] >= hv * 128 and (st[0] & 7) == 0 and (t.data_ptr() & 15) == 0:
            return t, int(st[0])
    t_c = t.contiguous()
    return t_c, 0


def _prepare_rmsnorm_weight(weight: Any, hv: int, bf16: Any, fp32: Any) -> Tuple[Any, int, int]:
    """Return (contiguous_weight, w_is_fp32, w_per_head_shared)."""
    if weight.dtype is bf16:
        w_is_fp32 = 0
    elif weight.dtype is fp32:
        w_is_fp32 = 1
    else:
        raise TypeError(f"weight must be bfloat16 or float32, got {weight.dtype}")
    w = weight if weight.is_contiguous() else weight.contiguous()
    if w.numel() == 128 and (w.ndim == 1 or tuple(w.shape) == (1, 128)):
        return w, w_is_fp32, 1
    if w.numel() == hv * 128 and (tuple(w.shape) == (hv, 128) or tuple(w.shape) == (hv * 128,)):
        return w, w_is_fp32, 0
    raise ValueError(
        f"weight must have shape [128] (shared across heads) or [{hv}, 128] / [{hv * 128}], got {tuple(w.shape)}"
    )


def rmsnorm_gated(
    x: Any,
    weight: Any,
    z: Optional[Any] = None,
    *,
    eps: float = 1e-6,
    norm_before_gate: bool = True,
    out: Optional[Any] = None,
    stream: Optional[Any] = None,
) -> Any:
    """Fused per-head RMSNormGated on BF16 [..., Hv, 128] -> BF16 [..., Hv, 128].

    Computes:
      - norm_before_gate=True:  y = RMSNorm(x, weight, eps) * SiLU(z)
      - norm_before_gate=False: y = RMSNorm(x * SiLU(z), weight, eps)
      - z=None:                 y = RMSNorm(x, weight, eps)
    Supports shared [128] or per-head [Hv, 128] / [Hv*128] BF16/FP32 weights.
    """
    global _LAST_LIB_OBJ, _LAST_FWD_AUTO_FN, _LAST_FWD_AUTO_STRIDED_FN
    global _LAST_RMSNORM_GATED_BF16_FN, _LAST_RMSNORM_GATED_FP8_FN
    torch = _TORCH_CACHE if _TORCH_CACHE is not None else _require_torch()
    lib = load_library()
    if lib is _LAST_LIB_OBJ:
        fn = _LAST_RMSNORM_GATED_BF16_FN
    else:
        _LAST_LIB_OBJ = lib
        _LAST_FWD_AUTO_FN = getattr(lib, "flash_qla_fwd_paged_auto", None)
        _LAST_FWD_AUTO_STRIDED_FN = getattr(lib, "flash_qla_fwd_paged_auto_strided", None)
        fn = getattr(lib, "flash_qla_rmsnorm_gated_bf16", None)
        _LAST_RMSNORM_GATED_BF16_FN = fn
        _LAST_RMSNORM_GATED_FP8_FN = getattr(lib, "flash_qla_rmsnorm_gated_quant_fp8", None)
    if fn is None:
        raise RuntimeError("Loaded libflash_qla.so does not export flash_qla_rmsnorm_gated_bf16")

    bf16 = _DTYPE_BF16
    fp32 = _DTYPE_FP32
    if x.ndim < 2 or int(x.shape[-1]) != 128:
        raise ValueError(f"x must have shape [..., Hv, 128], got {tuple(x.shape)}")
    x_shape = tuple(x.shape)
    hv = int(x_shape[-2])
    num_rows = 1
    for d in x_shape[:-2]:
        num_rows *= int(d)

    x_in, x_rs = _prepare_rmsnorm_bf16_tensor(x, "x", x_shape, hv, bf16)
    if z is not None:
        z_in, z_rs = _prepare_rmsnorm_bf16_tensor(z, "z", x_shape, hv, bf16)
        z_ptr = z_in.data_ptr()
    else:
        z_in = None
        z_rs = 0
        z_ptr = 0
    w_in, w_is_fp32, w_shared = _prepare_rmsnorm_weight(weight, hv, bf16, fp32)

    if out is not None:
        if out.dtype is not bf16 or tuple(out.shape) != x_shape or not out.is_contiguous():
            raise ValueError(f"out must be contiguous BF16 {x_shape}, got {out.dtype} {tuple(out.shape)}")
        y = out
    else:
        y = _TORCH_EMPTY(x_shape, dtype=bf16, device=x_in.device)

    stream_raw = _stream_int(torch, x_in.device, stream)
    st = fn(
        x_in.data_ptr(), z_ptr, w_in.data_ptr(), y.data_ptr(),
        num_rows, hv, 128, w_is_fp32, w_shared,
        1 if norm_before_gate else 0, float(eps),
        x_rs, z_rs, 0, stream_raw,
    )
    check_status(st, "flash_qla_rmsnorm_gated_bf16", lib)
    return y


def rmsnorm_gated_quant_fp8(
    x: Any,
    weight: Any,
    z: Optional[Any] = None,
    *,
    eps: float = 1e-6,
    norm_before_gate: bool = True,
    fp8_dtype: Optional[Any] = None,
    fp8_max: Optional[float] = None,
    min_scale: float = 1e-12,
    out: Optional[Any] = None,
    scale_out: Optional[Any] = None,
    stream: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """Fused per-head RMSNormGated + per-token dynamic FP8 quantization (`e4m3fn` or `e4m3fnuz`).

    Replaces `RMSNormGated(x, z)` + `per_token_quant_fp8(y.reshape(M, Hv*128))` in one pass.
    Returns `(x_q, x_scale)` with default shapes `([M, Hv * 128], [M, 1])` (matching SGLang `out_proj`).
    """
    global _LAST_LIB_OBJ, _LAST_FWD_AUTO_FN, _LAST_FWD_AUTO_STRIDED_FN
    global _LAST_RMSNORM_GATED_BF16_FN, _LAST_RMSNORM_GATED_FP8_FN
    torch = _TORCH_CACHE if _TORCH_CACHE is not None else _require_torch()
    lib = load_library()
    if lib is _LAST_LIB_OBJ:
        fn = _LAST_RMSNORM_GATED_FP8_FN
    else:
        _LAST_LIB_OBJ = lib
        _LAST_FWD_AUTO_FN = getattr(lib, "flash_qla_fwd_paged_auto", None)
        _LAST_FWD_AUTO_STRIDED_FN = getattr(lib, "flash_qla_fwd_paged_auto_strided", None)
        _LAST_RMSNORM_GATED_BF16_FN = getattr(lib, "flash_qla_rmsnorm_gated_bf16", None)
        fn = getattr(lib, "flash_qla_rmsnorm_gated_quant_fp8", None)
        _LAST_RMSNORM_GATED_FP8_FN = fn
    if fn is None:
        raise RuntimeError("Loaded libflash_qla.so does not export flash_qla_rmsnorm_gated_quant_fp8")

    bf16 = _DTYPE_BF16
    fp32 = _DTYPE_FP32
    if x.ndim < 2 or int(x.shape[-1]) != 128:
        raise ValueError(f"x must have shape [..., Hv, 128], got {tuple(x.shape)}")
    x_shape = tuple(x.shape)
    hv = int(x_shape[-2])
    num_rows = 1
    for d in x_shape[:-2]:
        num_rows *= int(d)

    x_in, x_rs = _prepare_rmsnorm_bf16_tensor(x, "x", x_shape, hv, bf16)
    if z is not None:
        z_in, z_rs = _prepare_rmsnorm_bf16_tensor(z, "z", x_shape, hv, bf16)
        z_ptr = z_in.data_ptr()
    else:
        z_in = None
        z_rs = 0
        z_ptr = 0
    w_in, w_is_fp32, w_shared = _prepare_rmsnorm_weight(weight, hv, bf16, fp32)

    dt_e4m3fn = getattr(torch, "float8_e4m3fn", None)
    dt_e4m3fnuz = getattr(torch, "float8_e4m3fnuz", None)
    if fp8_dtype is None:
        fp8_dtype = out.dtype if out is not None else dt_e4m3fn
    if fp8_dtype is None:
        raise RuntimeError("Installed PyTorch does not define float8_e4m3fn / float8_e4m3fnuz")
    if fp8_dtype is dt_e4m3fn:
        fp8_is_fnuz = 0
    elif dt_e4m3fnuz is not None and fp8_dtype is dt_e4m3fnuz:
        fp8_is_fnuz = 1
    else:
        raise TypeError(f"fp8_dtype must be float8_e4m3fn or float8_e4m3fnuz, got {fp8_dtype}")

    if out is not None:
        if out.dtype is not fp8_dtype or out.numel() != num_rows * hv * 128 or not out.is_contiguous():
            raise ValueError(
                f"out must be contiguous {fp8_dtype} with {num_rows * hv * 128} elems, got {out.dtype} {tuple(out.shape)}"
            )
        q_out = out
    else:
        q_out = _TORCH_EMPTY((num_rows, hv * 128), dtype=fp8_dtype, device=x_in.device)

    if scale_out is not None:
        if scale_out.dtype is not fp32 or scale_out.numel() != num_rows or not scale_out.is_contiguous():
            raise ValueError(
                f"scale_out must be contiguous float32 with {num_rows} elems, got {scale_out.dtype} {tuple(scale_out.shape)}"
            )
        s_out = scale_out
    else:
        s_out = _TORCH_EMPTY((num_rows, 1), dtype=fp32, device=x_in.device)

    eff_fp8_max = 0.0 if fp8_max is None else float(fp8_max)
    stream_raw = _stream_int(torch, x_in.device, stream)
    st = fn(
        x_in.data_ptr(), z_ptr, w_in.data_ptr(), q_out.data_ptr(), s_out.data_ptr(),
        num_rows, hv, 128, w_is_fp32, w_shared,
        1 if norm_before_gate else 0, fp8_is_fnuz,
        float(eps), eff_fp8_max, float(min_scale),
        x_rs, z_rs, 0, stream_raw,
    )
    check_status(st, "flash_qla_rmsnorm_gated_quant_fp8", lib)
    return q_out, s_out


def _prep_sdec_2d_or_3d_bf16(t: Any, name: str, B: int, H: int, bf16: Any) -> Tuple[Any, int]:
    """Accept contiguous or row-strided [B, H*128] / [B, H, 128] BF16 view without copy."""
    if t.dtype is not bf16:
        raise TypeError(f"{name} must be torch.bfloat16, got {t.dtype}")
    if t.ndim == 2:
        if int(t.shape[0]) != B or int(t.shape[1]) != H * 128:
            raise ValueError(f"{name} expected [{B}, {H * 128}], got {tuple(t.shape)}")
        if int(t.stride(1)) == 1:
            return t, int(t.stride(0))
        tc = t.contiguous()
        return tc, H * 128
    if t.ndim == 3:
        if int(t.shape[0]) != B or int(t.shape[1]) != H or int(t.shape[2]) != 128:
            raise ValueError(f"{name} expected [{B}, {H}, 128], got {tuple(t.shape)}")
        if int(t.stride(2)) == 1 and (H == 1 or int(t.stride(1)) == 128):
            return t, int(t.stride(0))
        tc = t.contiguous()
        return tc, H * 128
    raise ValueError(f"{name} must be 2D or 3D, got {tuple(t.shape)}")


def _prep_sdec_ab(t: Any, name: str, B: int, Hv: int, bf16: Any, fp32: Any) -> Tuple[Any, int, bool]:
    if t.dtype is bf16:
        is_f32 = False
    elif t.dtype is fp32:
        is_f32 = True
    else:
        raise TypeError(f"{name} must be BF16 or FP32, got {t.dtype}")
    if t.ndim == 3 and int(t.shape[1]) == 1:
        t = t[:, 0, :]
    if t.ndim != 2 or int(t.shape[0]) != B or int(t.shape[1]) != Hv:
        raise ValueError(f"{name} expected [{B}, {Hv}], got {tuple(t.shape)}")
    if int(t.stride(1)) == 1:
        return t, int(t.stride(0)), is_f32
    tc = t.contiguous()
    return tc, Hv, is_f32


def super_decode(
    *,
    ssm_states: Any,
    a_log: Any,
    dt_bias: Any,
    conv_state: Optional[Any] = None,
    conv_weight: Optional[Any] = None,
    conv_bias: Optional[Any] = None,
    norm_weight: Optional[Any] = None,
    cache_indices: Optional[Any] = None,
    qkvzba: Optional[Any] = None,
    mixed_qkvz: Optional[Any] = None,
    mixed_ba: Optional[Any] = None,
    mixed_qkv: Optional[Any] = None,
    q: Optional[Any] = None,
    k: Optional[Any] = None,
    v: Optional[Any] = None,
    z: Optional[Any] = None,
    a: Optional[Any] = None,
    b: Optional[Any] = None,
    num_q_heads: Optional[int] = None,
    num_v_heads: Optional[int] = None,
    scale: Optional[float] = None,
    silu_activation: bool = True,
    use_qk_l2norm: bool = True,
    l2norm_eps: float = 1e-6,
    rms_eps: float = 1e-6,
    norm_before_gate: bool = True,
    num_xcds: int = 0,
    out: Optional[Any] = None,
    stream: Optional[Any] = None,
) -> Any:
    """4-in-1 fused HCU GDN Decode:
    strided qkvzba split + in-place causal_conv1d_update + V-first paged GDN decode + RMSNormGated.

    Input modes (all zero-copy strided views):
      1. `qkvzba` (`[B, 2*Hq*128 + 2*Hv*128 + 2*Hv]`, layout `[q|k|v|z|b|a]`)
      2. `mixed_qkvz` (`[B, 2*Hq*128 + 2*Hv*128]`, `[q|k|v|z]`) + `mixed_ba` (`[B, 2*Hv]`, `[b|a]`)
      3. `mixed_qkv` (`[B, 2*Hq*128 + Hv*128]`, `[q|k|v]`) + `z`, `a`, `b`
      4. explicit `q`, `k`, `v`, `z` (optional), `a`, `b`

    Returns BF16 `[B, Hv, 128]` (or writes into pre-allocated `out`). Zero workspace, HIP-Graph native.
    """
    torch = _TORCH_CACHE if _TORCH_CACHE is not None else _require_torch()
    lib = load_library()
    if not hasattr(lib, "flash_qla_super_decode"):
        raise RuntimeError("Loaded libflash_qla.so does not export flash_qla_super_decode")
    bf16 = _DTYPE_BF16
    fp32 = _DTYPE_FP32

    if ssm_states.ndim != 4 or int(ssm_states.shape[2]) != 128 or int(ssm_states.shape[3]) != 128:
        raise ValueError(f"ssm_states expected [num_slots, Hv, 128, 128], got {tuple(ssm_states.shape)}")
    hv = int(ssm_states.shape[1]) if num_v_heads is None else int(num_v_heads)
    if hv != int(ssm_states.shape[1]):
        raise ValueError(f"num_v_heads={hv} does not match ssm_states.shape[1]={ssm_states.shape[1]}")
    num_slots = int(ssm_states.shape[0])
    ssm_slot_stride = int(ssm_states.stride(0))
    if ssm_states.dtype is bf16:
        ssm_is_bf16 = True
    elif ssm_states.dtype is fp32:
        ssm_is_bf16 = False
    else:
        raise TypeError(f"ssm_states must be BF16 or FP32, got {ssm_states.dtype}")

    # Resolve input views without copies
    if qkvzba is not None:
        if qkvzba.ndim != 2:
            raise ValueError(f"qkvzba expected 2D [B, D], got {tuple(qkvzba.shape)}")
        B = int(qkvzba.shape[0])
        rem = int(qkvzba.shape[1]) - 2 * hv * 128 - 2 * hv
        if rem <= 0 or (rem % 256) != 0:
            raise ValueError(f"Cannot infer num_q_heads from qkvzba shape {tuple(qkvzba.shape)} and Hv={hv}")
        hq = rem // 256 if num_q_heads is None else int(num_q_heads)
        q_dim = hq * 128
        v_dim = hv * 128
        q_t = qkvzba[:, :q_dim]
        k_t = qkvzba[:, q_dim : 2 * q_dim]
        v_t = qkvzba[:, 2 * q_dim : 2 * q_dim + v_dim]
        z_t = qkvzba[:, 2 * q_dim + v_dim : 2 * q_dim + 2 * v_dim]
        b_t = qkvzba[:, 2 * q_dim + 2 * v_dim : 2 * q_dim + 2 * v_dim + hv]
        a_t = qkvzba[:, 2 * q_dim + 2 * v_dim + hv : 2 * q_dim + 2 * v_dim + 2 * hv]
    elif mixed_qkvz is not None:
        if mixed_qkvz.ndim != 2:
            raise ValueError(f"mixed_qkvz expected 2D, got {tuple(mixed_qkvz.shape)}")
        B = int(mixed_qkvz.shape[0])
        rem = int(mixed_qkvz.shape[1]) - 2 * hv * 128
        if rem <= 0 or (rem % 256) != 0:
            raise ValueError(f"Cannot infer num_q_heads from mixed_qkvz {tuple(mixed_qkvz.shape)} and Hv={hv}")
        hq = rem // 256 if num_q_heads is None else int(num_q_heads)
        q_dim = hq * 128
        v_dim = hv * 128
        q_t = mixed_qkvz[:, :q_dim]
        k_t = mixed_qkvz[:, q_dim : 2 * q_dim]
        v_t = mixed_qkvz[:, 2 * q_dim : 2 * q_dim + v_dim]
        z_t = mixed_qkvz[:, 2 * q_dim + v_dim : 2 * q_dim + 2 * v_dim]
        if mixed_ba is not None:
            b_t = mixed_ba[:, :hv]
            a_t = mixed_ba[:, hv : 2 * hv]
        else:
            if a is None or b is None:
                raise ValueError("Must pass mixed_ba or both a and b with mixed_qkvz")
            a_t, b_t = a, b
    elif mixed_qkv is not None:
        if mixed_qkv.ndim != 2:
            raise ValueError(f"mixed_qkv expected 2D, got {tuple(mixed_qkv.shape)}")
        B = int(mixed_qkv.shape[0])
        rem = int(mixed_qkv.shape[1]) - hv * 128
        if rem <= 0 or (rem % 256) != 0:
            raise ValueError(f"Cannot infer num_q_heads from mixed_qkv {tuple(mixed_qkv.shape)} and Hv={hv}")
        hq = rem // 256 if num_q_heads is None else int(num_q_heads)
        q_dim = hq * 128
        v_dim = hv * 128
        q_t = mixed_qkv[:, :q_dim]
        k_t = mixed_qkv[:, q_dim : 2 * q_dim]
        v_t = mixed_qkv[:, 2 * q_dim : 2 * q_dim + v_dim]
        z_t = z
        if mixed_ba is not None:
            b_t = mixed_ba[:, :hv]
            a_t = mixed_ba[:, hv : 2 * hv]
        else:
            if a is None or b is None:
                raise ValueError("Must pass mixed_ba or both a and b")
            a_t, b_t = a, b
    else:
        if q is None or k is None or v is None or a is None or b is None:
            raise ValueError("Must supply qkvzba, mixed_qkvz, mixed_qkv, or explicit q, k, v, a, b")
        B = int(q.shape[0])
        hq = (int(q.shape[1]) // 128) if q.ndim == 2 else int(q.shape[1])
        q_t, k_t, v_t, z_t, a_t, b_t = q, k, v, z, a, b

    q_in, q_rs = _prep_sdec_2d_or_3d_bf16(q_t, "q", B, hq, bf16)
    k_in, k_rs = _prep_sdec_2d_or_3d_bf16(k_t, "k", B, hq, bf16)
    v_in, v_rs = _prep_sdec_2d_or_3d_bf16(v_t, "v", B, hv, bf16)
    if z_t is not None:
        z_in, z_rs = _prep_sdec_2d_or_3d_bf16(z_t, "z", B, hv, bf16)
        z_ptr = z_in.data_ptr()
    else:
        z_in, z_rs, z_ptr = None, 0, 0

    a_in, a_rs, a_is_f32 = _prep_sdec_ab(a_t, "a", B, hv, bf16, fp32)
    b_in, b_rs, b_is_f32 = _prep_sdec_ab(b_t, "b", B, hv, bf16, fp32)
    if a_is_f32 != b_is_f32:
        a_in = a_in.to(fp32).contiguous()
        b_in = b_in.to(fp32).contiguous()
        a_rs = b_rs = hv
        a_is_f32 = True

    a_log_in = a_log if (a_log.dtype is fp32 and a_log.is_contiguous()) else a_log.to(fp32).contiguous()
    if dt_bias.dtype is fp32:
        dt_is_f32 = True
        dt_in = dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()
    elif dt_bias.dtype is bf16:
        dt_is_f32 = False
        dt_in = dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()
    else:
        raise TypeError(f"dt_bias must be BF16 or FP32, got {dt_bias.dtype}")

    flags = 0
    if silu_activation:
        flags |= FLASH_QLA_SUPER_DECODE_FLAG_CONV_SILU
    if use_qk_l2norm:
        flags |= FLASH_QLA_SUPER_DECODE_FLAG_USE_QK_L2NORM
    if norm_before_gate:
        flags |= FLASH_QLA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE
    if ssm_is_bf16:
        flags |= FLASH_QLA_SUPER_DECODE_FLAG_SSM_IS_BF16
    if a_is_f32:
        flags |= FLASH_QLA_SUPER_DECODE_FLAG_AB_IS_FP32
    if dt_is_f32:
        flags |= FLASH_QLA_SUPER_DECODE_FLAG_DT_BIAS_IS_FP32

    conv_dim = 2 * hq * 128 + hv * 128
    if conv_state is None or conv_weight is None:
        flags |= FLASH_QLA_SUPER_DECODE_FLAG_SKIP_CONV
        cs_ptr = cw_ptr = cb_ptr = 0
        cs_slot_st = cs_dim_st = cs_tok_st = cw_dim_st = cw_tok_st = 0
        conv_width = 4
    else:
        if conv_state.dtype is fp32:
            flags |= FLASH_QLA_SUPER_DECODE_FLAG_CONV_STATE_IS_FP32
        elif conv_state.dtype is not bf16:
            raise TypeError(f"conv_state must be BF16 or FP32, got {conv_state.dtype}")
        if conv_state.ndim != 3:
            raise ValueError(f"conv_state must be 3D [slots, conv_dim, W-1] or [slots, W-1, conv_dim], got {tuple(conv_state.shape)}")
        cs_slot_st = int(conv_state.stride(0))
        if int(conv_state.shape[1]) == conv_dim:
            state_len = int(conv_state.shape[2])
            cs_dim_st = int(conv_state.stride(1))
            cs_tok_st = int(conv_state.stride(2))
        elif int(conv_state.shape[2]) == conv_dim:
            state_len = int(conv_state.shape[1])
            cs_tok_st = int(conv_state.stride(1))
            cs_dim_st = int(conv_state.stride(2))
        else:
            raise ValueError(f"conv_state shape {tuple(conv_state.shape)} does not match conv_dim={conv_dim}")
        cs_ptr = conv_state.data_ptr()

        cw = conv_weight.squeeze(1) if (conv_weight.ndim == 3 and int(conv_weight.shape[1]) == 1) else conv_weight
        if cw.ndim != 2 or int(cw.shape[0]) != conv_dim:
            raise ValueError(f"conv_weight expected [{conv_dim}, W] or [{conv_dim}, 1, W], got {tuple(conv_weight.shape)}")
        conv_width = int(cw.shape[1])
        if state_len < conv_width - 1:
            raise ValueError(f"conv_state state_len={state_len} < conv_width-1={conv_width - 1}")
        if cw.dtype is fp32:
            flags |= FLASH_QLA_SUPER_DECODE_FLAG_CONV_W_IS_FP32
        elif cw.dtype is not bf16:
            raise TypeError(f"conv_weight must be BF16 or FP32, got {cw.dtype}")
        cw_dim_st = int(cw.stride(0))
        cw_tok_st = int(cw.stride(1))
        cw_ptr = cw.data_ptr()

        if conv_bias is not None:
            if conv_bias.dtype is fp32:
                flags |= FLASH_QLA_SUPER_DECODE_FLAG_CONV_BIAS_IS_FP32
            elif conv_bias.dtype is not bf16:
                raise TypeError(f"conv_bias must be BF16 or FP32, got {conv_bias.dtype}")
            cb_in = conv_bias if conv_bias.is_contiguous() else conv_bias.contiguous()
            cb_ptr = cb_in.data_ptr()
        else:
            cb_in = None
            cb_ptr = 0

    if norm_weight is not None:
        nw_in, nw_is_f32, nw_shared = _prepare_rmsnorm_weight(norm_weight, hv, bf16, fp32)
        if nw_is_f32:
            flags |= FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_IS_FP32
        if nw_shared:
            flags |= FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_SHARED
        nw_ptr = nw_in.data_ptr()
    else:
        nw_in = None
        nw_ptr = 0

    idx_in, idx_is_i32 = _prepare_cache_indices(torch, cache_indices, B)
    if idx_is_i32:
        flags |= FLASH_QLA_SUPER_DECODE_FLAG_IDX_IS_I32
    idx_ptr = 0 if idx_in is None else idx_in.data_ptr()

    if out is not None:
        if out.dtype is not bf16 or out.numel() != B * hv * 128 or not out.is_contiguous():
            raise ValueError(f"out must be contiguous BF16 with {B * hv * 128} elems, got {out.dtype} {tuple(out.shape)}")
        o_buf = out
    else:
        o_buf = _TORCH_EMPTY((B, hv, 128), dtype=bf16, device=q_in.device)

    params = FlashQlaSuperDecodeParams()
    params.q_ptr = q_in.data_ptr()
    params.k_ptr = k_in.data_ptr()
    params.v_ptr = v_in.data_ptr()
    params.z_ptr = z_ptr
    params.a_ptr = a_in.data_ptr()
    params.b_ptr = b_in.data_ptr()
    params.a_log_ptr = a_log_in.data_ptr()
    params.dt_bias_ptr = dt_in.data_ptr()
    params.conv_state_ptr = cs_ptr
    params.conv_weight_ptr = cw_ptr
    params.conv_bias_ptr = cb_ptr
    params.ssm_state_ptr = ssm_states.data_ptr()
    params.norm_weight_ptr = nw_ptr
    params.cache_indices_ptr = idx_ptr
    params.out_ptr = o_buf.data_ptr()
    params.q_row_stride_elems = q_rs
    params.k_row_stride_elems = k_rs
    params.v_row_stride_elems = v_rs
    params.z_row_stride_elems = z_rs
    params.a_row_stride_elems = a_rs
    params.b_row_stride_elems = b_rs
    params.out_row_stride_elems = hv * 128
    params.conv_state_slot_stride_elems = cs_slot_st
    params.conv_state_dim_stride_elems = cs_dim_st
    params.conv_state_tok_stride_elems = cs_tok_st
    params.conv_w_dim_stride_elems = cw_dim_st
    params.conv_w_tok_stride_elems = cw_tok_st
    params.ssm_slot_stride_elems = ssm_slot_stride
    params.batch_size = B
    params.num_query_heads = hq
    params.num_value_heads = hv
    params.num_state_slots = num_slots
    params.conv_width = conv_width
    params.flags = flags
    params.num_xcds = int(num_xcds)
    params.scale = 0.0 if scale is None else float(scale)
    params.l2norm_eps = float(l2norm_eps)
    params.rms_eps = float(rms_eps)

    stream_raw = _stream_int(torch, q_in.device, stream)
    st = lib.flash_qla_super_decode(ctypes.byref(params), stream_raw)
    check_status(st, "flash_qla_super_decode", lib)
    return o_buf
