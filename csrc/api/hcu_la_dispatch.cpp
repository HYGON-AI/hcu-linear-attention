// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "hcu_la_c_api.h"

#include <cstring>
#include "common/host_validate.h"
#if !defined(HCU_LA_HOST_STUB)
#include "ops/gdn/gdn_dispatch.h"
#include "ops/kda/kda_dispatch.h"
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
#else
    (void)stream;
#endif
    // Mamba-2 / GDP / GDN-2 are reserved (unimplemented on gfx936/gfx938).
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
#else
    (void)stream;
#endif
    return HCU_LA_STATUS_UNSUPPORTED;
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
