// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "hcu_la_c_api.h"

#include <cstring>
#include "common/host_validate.h"
#if !defined(HCU_LA_HOST_STUB)
#include "ops/gdn/gdn_dispatch.h"
#include "ops/gdn2/gdn2_dispatch.h"
#include "ops/gdp/gdp_dispatch.h"
#include "ops/kda/kda_dispatch.h"
#include "ops/mamba2/mamba2_dispatch.h"
#endif

namespace {

void init_default_topology(HcuLaTopology* t) noexcept {
    std::memset(t, 0, sizeof(*t));
    t->batch_size = 1;
    t->num_sequences = 1;
    t->head_dim_k = 128;
    t->head_dim_v = 128;
    t->householder_steps = 1;
}

void init_default_fusion(HcuLaGateFusion* f) noexcept {
    std::memset(f, 0, sizeof(*f));
    f->scale = 0.0f;  // Auto-resolves to 1 / sqrt(K) unless LITERAL_ZERO_SCALE is set
    f->l2norm_eps = 1e-6f;
    f->softplus_beta = 1.0f;
    f->softplus_threshold = 20.0f;
    f->lower_bound = 0.0f;
}

}  // namespace

extern "C" {

void hcu_la_fwd_params_init(HcuLaFwdParams* params) {
    if (params == nullptr) {
        return;
    }
    std::memset(params, 0, sizeof(*params));
    params->struct_size = static_cast<uint32_t>(sizeof(HcuLaFwdParams));
    params->abi_version = HCU_LA_ABI_VERSION;
    params->variant = HCU_LA_VARIANT_GDN;
    params->ckpt_mode = HCU_LA_CKPT_NONE_RECOMPUTE;
    init_default_topology(&params->topo);
    init_default_fusion(&params->fusion);
}

HcuLaStatus hcu_la_fwd_validate(const HcuLaFwdParams* params) {
    return hcu_la::common::validate_fwd_params(params);
}

size_t hcu_la_fwd_workspace_bytes(const HcuLaFwdParams* params) {
    if (params == nullptr || params->topo.num_tokens <= 0) {
        return 0u;
    }
#if !defined(HCU_LA_HOST_STUB)
    if (params->variant == HCU_LA_VARIANT_GDN) {
        return hcu_la::ops::gdn::fwd_workspace_bytes(params);
    }
    if (params->variant == HCU_LA_VARIANT_KDA) {
        return hcu_la::ops::kda::fwd_workspace_bytes(params);
    }
    if (params->variant == HCU_LA_VARIANT_MAMBA2) {
        return hcu_la::ops::mamba2::fwd_workspace_bytes(params);
    }
    if (params->variant == HCU_LA_VARIANT_GDP) {
        return hcu_la::ops::gdp::fwd_workspace_bytes(params);
    }
    if (params->variant == HCU_LA_VARIANT_GDN2) {
        return hcu_la::ops::gdn2::fwd_workspace_bytes(params);
    }
#endif
    return hcu_la::common::compute_fwd_workspace_bytes(params);
}

size_t hcu_la_fwd_cp_cache_bytes(const HcuLaFwdParams* params) {
    if (params == nullptr || params->topo.num_tokens <= 0) {
        return 0u;
    }
#if !defined(HCU_LA_HOST_STUB)
    if (params->variant == HCU_LA_VARIANT_GDN) {
        return hcu_la::ops::gdn::fwd_cp_cache_bytes(params);
    }
    if (params->variant == HCU_LA_VARIANT_KDA) {
        return hcu_la::ops::kda::fwd_cp_cache_bytes(params);
    }
#endif
    return hcu_la::common::compute_fwd_cp_cache_bytes(params);
}

HcuLaStatus hcu_la_fwd_bind_workspace(HcuLaFwdParams* params, void* workspace, size_t workspace_bytes) {
    if (params == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const size_t required = hcu_la_fwd_workspace_bytes(params);
    if (required > 0 && (workspace == nullptr || workspace_bytes < required)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    params->workspace_ptr = workspace;
    params->workspace_bytes = workspace_bytes;
    return HCU_LA_STATUS_SUCCESS;
}

HcuLaStatus hcu_la_fwd_run(const HcuLaFwdParams* params, hipStream_t stream) {
    const HcuLaStatus st = hcu_la_fwd_validate(params);
    if (st != HCU_LA_STATUS_SUCCESS) {
        return st;
    }
    if (params->topo.num_tokens == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
#if !defined(HCU_LA_HOST_STUB)
    if (params->variant == HCU_LA_VARIANT_GDN) {
        return hcu_la::ops::gdn::fwd_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_KDA) {
        return hcu_la::ops::kda::fwd_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_MAMBA2) {
        return hcu_la::ops::mamba2::fwd_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_GDP) {
        return hcu_la::ops::gdp::fwd_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_GDN2) {
        return hcu_la::ops::gdn2::fwd_run(params, stream);
    }
#else
    (void)stream;
#endif
    return HCU_LA_STATUS_UNSUPPORTED;
}

HcuLaStatus hcu_la_fwd_strided_run(
    const HcuLaFwdParams* params,
    int64_t q_row_stride_elems,
    int64_t k_row_stride_elems,
    int64_t v_row_stride_elems,
    hipStream_t stream) {
    const HcuLaStatus st = hcu_la::common::validate_fwd_strided_params(
        params, q_row_stride_elems, k_row_stride_elems, v_row_stride_elems);
    if (st != HCU_LA_STATUS_SUCCESS) {
        return st;
    }
    if (params->topo.num_tokens == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
#if !defined(HCU_LA_HOST_STUB)
    if (params->variant == HCU_LA_VARIANT_GDN) {
        return hcu_la::ops::gdn::fwd_strided_run(
            params, q_row_stride_elems, k_row_stride_elems, v_row_stride_elems, stream);
    }
    if (params->variant == HCU_LA_VARIANT_KDA) {
        return hcu_la::ops::kda::fwd_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_MAMBA2) {
        return hcu_la::ops::mamba2::fwd_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_GDP) {
        return hcu_la::ops::gdp::fwd_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_GDN2) {
        return hcu_la::ops::gdn2::fwd_run(params, stream);
    }
#else
    (void)stream;
#endif
    return HCU_LA_STATUS_UNSUPPORTED;
}

void hcu_la_bwd_params_init(HcuLaBwdParams* params) {
    if (params == nullptr) {
        return;
    }
    std::memset(params, 0, sizeof(*params));
    params->struct_size = static_cast<uint32_t>(sizeof(HcuLaBwdParams));
    params->abi_version = HCU_LA_ABI_VERSION;
    params->variant = HCU_LA_VARIANT_GDN;
    params->ckpt_mode = HCU_LA_CKPT_NONE_RECOMPUTE;
    init_default_topology(&params->topo);
    init_default_fusion(&params->fusion);
}

HcuLaStatus hcu_la_bwd_validate(const HcuLaBwdParams* params) {
    return hcu_la::common::validate_bwd_params(params);
}

size_t hcu_la_bwd_workspace_bytes(const HcuLaBwdParams* params) {
    if (params == nullptr || params->topo.num_tokens <= 0) {
        return 0u;
    }
#if !defined(HCU_LA_HOST_STUB)
    if (params->variant == HCU_LA_VARIANT_GDN) {
        return hcu_la::ops::gdn::bwd_workspace_bytes(params);
    }
    if (params->variant == HCU_LA_VARIANT_KDA) {
        return hcu_la::ops::kda::bwd_workspace_bytes(params);
    }
    if (params->variant == HCU_LA_VARIANT_MAMBA2) {
        return hcu_la::ops::mamba2::bwd_workspace_bytes(params);
    }
    if (params->variant == HCU_LA_VARIANT_GDP) {
        return hcu_la::ops::gdp::bwd_workspace_bytes(params);
    }
    if (params->variant == HCU_LA_VARIANT_GDN2) {
        return hcu_la::ops::gdn2::bwd_workspace_bytes(params);
    }
#endif
    return hcu_la::common::compute_bwd_workspace_bytes(params);
}

HcuLaStatus hcu_la_bwd_bind_workspace(HcuLaBwdParams* params, void* workspace, size_t workspace_bytes) {
    if (params == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const size_t required = hcu_la_bwd_workspace_bytes(params);
    if (required > 0 && (workspace == nullptr || workspace_bytes < required)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    params->workspace_ptr = workspace;
    params->workspace_bytes = workspace_bytes;
    return HCU_LA_STATUS_SUCCESS;
}

HcuLaStatus hcu_la_bwd_run(const HcuLaBwdParams* params, hipStream_t stream) {
    const HcuLaStatus st = hcu_la_bwd_validate(params);
    if (st != HCU_LA_STATUS_SUCCESS) {
        return st;
    }
    if (params->topo.num_tokens == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
#if !defined(HCU_LA_HOST_STUB)
    if (params->variant == HCU_LA_VARIANT_GDN) {
        return hcu_la::ops::gdn::bwd_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_KDA) {
        return hcu_la::ops::kda::bwd_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_MAMBA2) {
        return hcu_la::ops::mamba2::bwd_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_GDP) {
        return hcu_la::ops::gdp::bwd_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_GDN2) {
        return hcu_la::ops::gdn2::bwd_run(params, stream);
    }
#else
    (void)stream;
#endif
    return HCU_LA_STATUS_UNSUPPORTED;
}

void hcu_la_recurrent_params_init(HcuLaRecurrentParams* params) {
    if (params == nullptr) {
        return;
    }
    std::memset(params, 0, sizeof(*params));
    params->struct_size = static_cast<uint32_t>(sizeof(HcuLaRecurrentParams));
    params->abi_version = HCU_LA_ABI_VERSION;
    params->variant = HCU_LA_VARIANT_GDN;
    params->batch_size = 1;
    params->query_tokens_per_seq = 1;
    params->head_dim_k = 128;
    params->head_dim_v = 128;
    params->householder_steps = 1;
    params->commit_final_to_pool = 1;
    init_default_fusion(&params->fusion);
}

HcuLaStatus hcu_la_recurrent_validate(const HcuLaRecurrentParams* params) {
    return hcu_la::common::validate_recurrent_params(params);
}

HcuLaStatus hcu_la_recurrent_run(const HcuLaRecurrentParams* params, hipStream_t stream) {
    const HcuLaStatus st = hcu_la_recurrent_validate(params);
    if (st != HCU_LA_STATUS_SUCCESS) {
        return st;
    }
#if !defined(HCU_LA_HOST_STUB)
    if (params->variant == HCU_LA_VARIANT_GDN) {
        return hcu_la::ops::gdn::recurrent_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_KDA) {
        return hcu_la::ops::kda::recurrent_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_MAMBA2) {
        return hcu_la::ops::mamba2::recurrent_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_GDP) {
        return hcu_la::ops::gdp::recurrent_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_GDN2) {
        return hcu_la::ops::gdn2::recurrent_run(params, stream);
    }
#else
    (void)stream;
#endif
    return HCU_LA_STATUS_UNSUPPORTED;
}

void hcu_la_super_decode_params_init(HcuLaSuperDecodeParams* params) {
    if (params == nullptr) {
        return;
    }
    std::memset(params, 0, sizeof(*params));
    params->struct_size = static_cast<uint32_t>(sizeof(HcuLaSuperDecodeParams));
    params->abi_version = HCU_LA_ABI_VERSION;
    params->variant = HCU_LA_VARIANT_GDN;
    params->flags = HCU_LA_SUPER_DECODE_FLAG_CONV_SILU |
                    HCU_LA_SUPER_DECODE_FLAG_USE_QK_L2NORM |
                    HCU_LA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE |
                    HCU_LA_SUPER_DECODE_FLAG_SSM_IS_BF16 |
                    HCU_LA_SUPER_DECODE_FLAG_NORM_W_SHARED |
                    HCU_LA_SUPER_DECODE_FLAG_IDX_IS_I32;
    params->conv_width = 4;
    params->scale = 0.0f;
    params->l2norm_eps = 1.0e-6f;
    params->rms_eps = 1.0e-6f;
}

HcuLaStatus hcu_la_super_decode_validate(const HcuLaSuperDecodeParams* params) {
    return hcu_la::common::validate_super_decode_params(params);
}

HcuLaStatus hcu_la_super_decode_run(const HcuLaSuperDecodeParams* params, hipStream_t stream) {
    const HcuLaStatus st = hcu_la_super_decode_validate(params);
    if (st != HCU_LA_STATUS_SUCCESS) {
        return st;
    }
    if (params->batch_size == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
#if !defined(HCU_LA_HOST_STUB)
    if (params->variant == HCU_LA_VARIANT_GDN) {
        return hcu_la::ops::gdn::super_decode_run(params, stream);
    }
    if (params->variant == HCU_LA_VARIANT_KDA) {
        return hcu_la::ops::kda::super_decode_run(params, stream);
    }
#else
    (void)stream;
#endif
    return HCU_LA_STATUS_UNSUPPORTED;
}

HcuLaStatus hcu_la_rmsnorm_gated_bf16(
    const void* x_ptr,
    const void* z_ptr,
    const void* w_ptr,
    void* y_ptr,
    int64_t num_rows,
    int num_heads,
    int head_dim,
    int w_is_fp32,
    int w_per_head_shared,
    int norm_before_gate,
    float eps,
    int64_t x_row_stride_elems,
    int64_t z_row_stride_elems,
    int64_t y_row_stride_elems,
    hipStream_t stream) {
    const HcuLaStatus st = hcu_la::common::validate_rmsnorm_gated_bf16_params(
        x_ptr, z_ptr, w_ptr, y_ptr, num_rows, num_heads, head_dim, eps,
        x_row_stride_elems, z_row_stride_elems, y_row_stride_elems);
    if (st != HCU_LA_STATUS_SUCCESS) {
        return st;
    }
    if (num_rows == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
#if !defined(HCU_LA_HOST_STUB)
    return hcu_la::ops::gdn::rmsnorm_gated_bf16(
        x_ptr, z_ptr, w_ptr, y_ptr, num_rows, num_heads, head_dim,
        w_is_fp32, w_per_head_shared, norm_before_gate, eps,
        x_row_stride_elems, z_row_stride_elems, y_row_stride_elems, stream);
#else
    (void)w_is_fp32;
    (void)w_per_head_shared;
    (void)norm_before_gate;
    (void)stream;
    return HCU_LA_STATUS_UNSUPPORTED;
#endif
}

HcuLaStatus hcu_la_rmsnorm_gated_quant_fp8(
    const void* x_ptr,
    const void* z_ptr,
    const void* w_ptr,
    void* q_out_ptr,
    float* scale_out_ptr,
    int64_t num_rows,
    int num_heads,
    int head_dim,
    int w_is_fp32,
    int w_per_head_shared,
    int norm_before_gate,
    int fp8_is_fnuz,
    float eps,
    float fp8_max,
    float min_scale,
    int64_t x_row_stride_elems,
    int64_t z_row_stride_elems,
    int64_t q_row_stride_elems,
    hipStream_t stream) {
    const HcuLaStatus st = hcu_la::common::validate_rmsnorm_gated_quant_fp8_params(
        x_ptr, z_ptr, w_ptr, q_out_ptr, scale_out_ptr, num_rows, num_heads, head_dim, eps,
        x_row_stride_elems, z_row_stride_elems, q_row_stride_elems);
    if (st != HCU_LA_STATUS_SUCCESS) {
        return st;
    }
    if (num_rows == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
#if !defined(HCU_LA_HOST_STUB)
    return hcu_la::ops::gdn::rmsnorm_gated_quant_fp8(
        x_ptr, z_ptr, w_ptr, q_out_ptr, scale_out_ptr, num_rows, num_heads, head_dim,
        w_is_fp32, w_per_head_shared, norm_before_gate, fp8_is_fnuz, eps,
        fp8_max, min_scale, x_row_stride_elems, z_row_stride_elems, q_row_stride_elems, stream);
#else
    (void)w_is_fp32;
    (void)w_per_head_shared;
    (void)norm_before_gate;
    (void)fp8_is_fnuz;
    (void)fp8_max;
    (void)min_scale;
    (void)stream;
    return HCU_LA_STATUS_UNSUPPORTED;
#endif
}

HcuLaStatus hcu_la_qk_l2norm_fwd(
    const void* q_ptr,
    const void* k_ptr,
    void* q_norm_ptr,
    void* k_norm_ptr,
    float* q_rstd_ptr,
    float* k_rstd_ptr,
    int64_t num_rows,
    int num_query_heads,
    float eps,
    hipStream_t stream) {
    const HcuLaStatus st = hcu_la::common::validate_qk_l2norm_fwd_params(
        q_ptr, k_ptr, q_norm_ptr, k_norm_ptr, q_rstd_ptr, k_rstd_ptr,
        num_rows, num_query_heads, eps);
    if (st != HCU_LA_STATUS_SUCCESS) {
        return st;
    }
    if (num_rows == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
#if !defined(HCU_LA_HOST_STUB)
    return hcu_la::ops::gdn::qk_l2norm_fwd(
        q_ptr, k_ptr, q_norm_ptr, k_norm_ptr, q_rstd_ptr, k_rstd_ptr,
        num_rows, num_query_heads, eps, stream);
#else
    (void)stream;
    return HCU_LA_STATUS_UNSUPPORTED;
#endif
}

HcuLaStatus hcu_la_qk_l2norm_bwd(
    const void* q_norm_ptr,
    const void* k_norm_ptr,
    const float* q_rstd_ptr,
    const float* k_rstd_ptr,
    const void* dq_norm_ptr,
    const void* dk_norm_ptr,
    void* dq_ptr,
    void* dk_ptr,
    int64_t num_rows,
    int num_query_heads,
    hipStream_t stream) {
    const HcuLaStatus st = hcu_la::common::validate_qk_l2norm_bwd_params(
        q_norm_ptr, k_norm_ptr, q_rstd_ptr, k_rstd_ptr,
        dq_norm_ptr, dk_norm_ptr, dq_ptr, dk_ptr,
        num_rows, num_query_heads);
    if (st != HCU_LA_STATUS_SUCCESS) {
        return st;
    }
    if (num_rows == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
#if !defined(HCU_LA_HOST_STUB)
    return hcu_la::ops::gdn::qk_l2norm_bwd(
        q_norm_ptr, k_norm_ptr, q_rstd_ptr, k_rstd_ptr,
        dq_norm_ptr, dk_norm_ptr, dq_ptr, dk_ptr,
        num_rows, num_query_heads, stream);
#else
    (void)stream;
    return HCU_LA_STATUS_UNSUPPORTED;
#endif
}

int hcu_la_prepare_varlen_chunk_offsets(
    const int64_t* host_cu_seqlens,
    int num_sequences,
    int num_tokens,
    int chunk_size,
    int64_t* host_chunk_offsets_out,
    int* total_chunks_out) {
    if (host_cu_seqlens == nullptr || num_sequences < 0 || num_tokens < 0 ||
        chunk_size <= 0 || total_chunks_out == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (host_cu_seqlens[0] < 0 || host_cu_seqlens[num_sequences] > num_tokens) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    int64_t acc_chunks = 0;
    if (host_chunk_offsets_out != nullptr) {
        host_chunk_offsets_out[0] = 0;
    }
    for (int s = 0; s < num_sequences; ++s) {
        const int64_t start = host_cu_seqlens[s];
        const int64_t end = host_cu_seqlens[s + 1];
        if (end < start) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        const int64_t len = end - start;
        const int64_t ch = (len + chunk_size - 1) / chunk_size;
        acc_chunks += ch;
        if (host_chunk_offsets_out != nullptr) {
            host_chunk_offsets_out[s + 1] = acc_chunks;
        }
    }
    *total_chunks_out = static_cast<int>(acc_chunks);
    return HCU_LA_STATUS_SUCCESS;
}

void hcu_la_release_caches(void) {
#if !defined(HCU_LA_HOST_STUB)
    hcu_la::ops::gdn::release_caches();
#endif
}

const char* hcu_la_status_string(int status) {
    switch (status) {
        case HCU_LA_STATUS_SUCCESS:
            return "HCU_LA_STATUS_SUCCESS";
        case HCU_LA_STATUS_INVALID_VALUE:
            return "HCU_LA_STATUS_INVALID_VALUE";
        case HCU_LA_STATUS_UNSUPPORTED:
            return "HCU_LA_STATUS_UNSUPPORTED";
        case HCU_LA_STATUS_HIP_ERROR:
            return "HCU_LA_STATUS_HIP_ERROR";
        default:
            return "HCU_LA_STATUS_UNKNOWN";
    }
}

const char* hcu_la_variant_string(int variant) {
    switch (variant) {
        case HCU_LA_VARIANT_GDN:
            return "GDN";
        case HCU_LA_VARIANT_KDA:
            return "KDA";
        case HCU_LA_VARIANT_MAMBA2:
            return "MAMBA2";
        case HCU_LA_VARIANT_GDP:
            return "GDP";
        case HCU_LA_VARIANT_GDN2:
            return "GDN2";
        default:
            return "INVALID";
    }
}

}  // extern "C"
