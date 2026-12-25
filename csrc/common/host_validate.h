// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include "hcu_la_c_api.h"

namespace hcu_la::common {

struct MemorySpan {
    std::uintptr_t begin;
    std::uintptr_t end;
    bool writable;
};

// Returns false if [ptr, ptr + bytes) overflows 64-bit address space or is null with non-zero bytes.
bool make_span(const void* ptr, std::size_t bytes, bool writable, MemorySpan* out) noexcept;

// Checks all spans for:
//   1. No overlap between any two writable spans.
//   2. No overlap between any writable span and any read-only span.
bool check_disjoint_writable(const MemorySpan* spans, std::size_t count) noexcept;

HcuLaStatus validate_fwd_params(const HcuLaFwdParams* p) noexcept;
HcuLaStatus validate_fwd_strided_params(
    const HcuLaFwdParams* p,
    std::int64_t q_row_stride_elems,
    std::int64_t k_row_stride_elems,
    std::int64_t v_row_stride_elems) noexcept;
HcuLaStatus validate_bwd_params(const HcuLaBwdParams* p) noexcept;
HcuLaStatus validate_recurrent_params(const HcuLaRecurrentParams* p) noexcept;
HcuLaStatus validate_super_decode_params(const HcuLaSuperDecodeParams* p) noexcept;
HcuLaStatus validate_rmsnorm_gated_bf16_params(
    const void* x_ptr,
    const void* z_ptr,
    const void* w_ptr,
    void* y_ptr,
    std::int64_t num_rows,
    int num_heads,
    int head_dim,
    float eps,
    std::int64_t x_row_stride_elems,
    std::int64_t z_row_stride_elems,
    std::int64_t y_row_stride_elems) noexcept;
HcuLaStatus validate_rmsnorm_gated_quant_fp8_params(
    const void* x_ptr,
    const void* z_ptr,
    const void* w_ptr,
    void* q_out_ptr,
    float* scale_out_ptr,
    std::int64_t num_rows,
    int num_heads,
    int head_dim,
    float eps,
    std::int64_t x_row_stride_elems,
    std::int64_t z_row_stride_elems,
    std::int64_t q_row_stride_elems) noexcept;
HcuLaStatus validate_qk_l2norm_fwd_params(
    const void* q_ptr,
    const void* k_ptr,
    void* q_norm_ptr,
    void* k_norm_ptr,
    float* q_rstd_ptr,
    float* k_rstd_ptr,
    std::int64_t num_rows,
    int num_query_heads,
    float eps) noexcept;
HcuLaStatus validate_qk_l2norm_bwd_params(
    const void* q_norm_ptr,
    const void* k_norm_ptr,
    const float* q_rstd_ptr,
    const float* k_rstd_ptr,
    const void* dq_norm_ptr,
    const void* dk_norm_ptr,
    void* dq_ptr,
    void* dk_ptr,
    std::int64_t num_rows,
    int num_query_heads) noexcept;

std::size_t compute_fwd_workspace_bytes(const HcuLaFwdParams* p) noexcept;
std::size_t compute_bwd_workspace_bytes(const HcuLaBwdParams* p) noexcept;
std::size_t compute_fwd_cp_cache_bytes(const HcuLaFwdParams* p) noexcept;

}  // namespace hcu_la::common
