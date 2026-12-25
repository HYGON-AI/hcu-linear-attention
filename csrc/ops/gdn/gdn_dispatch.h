// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include "hcu_la_c_api.h"

namespace hcu_la::ops::gdn {

std::size_t fwd_workspace_bytes(const HcuLaFwdParams* params) noexcept;
std::size_t fwd_cp_cache_bytes(const HcuLaFwdParams* params) noexcept;
HcuLaStatus fwd_run(const HcuLaFwdParams* params, hipStream_t stream);
HcuLaStatus fwd_strided_run(
    const HcuLaFwdParams* params,
    std::int64_t q_row_stride_elems,
    std::int64_t k_row_stride_elems,
    std::int64_t v_row_stride_elems,
    hipStream_t stream);

std::size_t bwd_workspace_bytes(const HcuLaBwdParams* params) noexcept;
HcuLaStatus bwd_run(const HcuLaBwdParams* params, hipStream_t stream);

HcuLaStatus recurrent_run(const HcuLaRecurrentParams* params, hipStream_t stream);
HcuLaStatus super_decode_run(const HcuLaSuperDecodeParams* params, hipStream_t stream);

HcuLaStatus rmsnorm_gated_bf16(
    const void* x_ptr,
    const void* z_ptr,
    const void* w_ptr,
    void* y_ptr,
    std::int64_t num_rows,
    int num_heads,
    int head_dim,
    int w_is_fp32,
    int w_per_head_shared,
    int norm_before_gate,
    float eps,
    std::int64_t x_row_stride_elems,
    std::int64_t z_row_stride_elems,
    std::int64_t y_row_stride_elems,
    hipStream_t stream);

HcuLaStatus rmsnorm_gated_quant_fp8(
    const void* x_ptr,
    const void* z_ptr,
    const void* w_ptr,
    void* q_out_ptr,
    float* scale_out_ptr,
    std::int64_t num_rows,
    int num_heads,
    int head_dim,
    int w_is_fp32,
    int w_per_head_shared,
    int norm_before_gate,
    int fp8_is_fnuz,
    float eps,
    float fp8_max,
    float min_scale,
    std::int64_t x_row_stride_elems,
    std::int64_t z_row_stride_elems,
    std::int64_t q_row_stride_elems,
    hipStream_t stream);

HcuLaStatus qk_l2norm_fwd(
    const void* q_ptr,
    const void* k_ptr,
    void* q_norm_ptr,
    void* k_norm_ptr,
    float* q_rstd_ptr,
    float* k_rstd_ptr,
    std::int64_t num_rows,
    int num_query_heads,
    float eps,
    hipStream_t stream);

HcuLaStatus qk_l2norm_bwd(
    const void* q_norm_ptr,
    const void* k_norm_ptr,
    const float* q_rstd_ptr,
    const float* k_rstd_ptr,
    const void* dq_norm_ptr,
    const void* dk_norm_ptr,
    void* dq_ptr,
    void* dk_ptr,
    std::int64_t num_rows,
    int num_query_heads,
    hipStream_t stream);

void release_caches() noexcept;

}  // namespace hcu_la::ops::gdn
