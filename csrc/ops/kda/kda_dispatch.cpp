// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Pure host C11/C++17 bridge for HCU_LA_VARIANT_KDA on gfx936/gfx938.
#include "ops/kda/kda_dispatch.h"

#include "ops/kda/gfx936-gfx938/kda_bwd_gfx938.h"
#include "ops/kda/gfx936-gfx938/kda_common_gfx938.h"
#include "ops/kda/gfx936-gfx938/kda_fwd_gfx938.h"
#include "ops/kda/gfx936-gfx938/kda_infer_gfx938.h"
#include "ops/kda/gfx936-gfx938/kda_super_decode_gfx938.h"

namespace hcu_la::ops::kda {
namespace {

using namespace hcu_la::ops::kda::gfx938;

KdaParams build_common_from_topo(
    const HcuLaTopology& t,
    const HcuLaGateFusion& f,
    HcuLaCkptMode ckpt_mode,
    std::uint32_t flags) noexcept {
    KdaParams c{};
    c.batch_size = t.batch_size;
    c.num_tokens = t.num_tokens;
    c.num_sequences = t.num_sequences;
    c.total_chunks = resolve_kda_total_chunks(t);
    c.num_query_heads = t.num_query_heads;
    c.num_value_heads = t.num_value_heads;
    c.gva = (t.num_query_heads > 0) ? (t.num_value_heads / t.num_query_heads) : 1;
    c.is_varlen = t.is_varlen;
    c.ckpt_mode = ckpt_mode;
    c.flags = flags;

    c.eff_scale = resolve_kda_scale(f.scale, flags);
    c.l2norm_eps = f.l2norm_eps;
    c.softplus_beta = (f.softplus_beta > 0.0f) ? f.softplus_beta : 1.0f;
    c.softplus_threshold = f.softplus_threshold;
    c.lower_bound = f.lower_bound;
    c.dt_bias_is_bf16 = f.dt_bias_is_bf16;
    c.gating_input_is_fp32 = f.gating_input_is_fp32;

    c.cache_indices_is_i64 = t.cache_indices_is_i64;
    c.num_xcds = (t.num_xcds > 0) ? t.num_xcds : 1;
    c.execution_cu_limit = t.execution_cu_limit;
    const std::int64_t min_slot_elems =
        static_cast<std::int64_t>(t.num_value_heads) * static_cast<std::int64_t>(kStateElems);
    c.state_slot_stride_elems =
        (t.state_slot_stride_elems > 0) ? t.state_slot_stride_elems : min_slot_elems;
    // Preserve 0 as unbounded/unspecified pool cap (valid per host_validate.cpp & slot_is_valid).
    c.num_state_slots = t.num_state_slots;
    return c;
}

}  // namespace

std::size_t fwd_workspace_bytes(const HcuLaFwdParams* params) noexcept {
    return kda_fwd_workspace_bytes(params);
}

std::size_t fwd_cp_cache_bytes(const HcuLaFwdParams* params) noexcept {
    return kda_fwd_cp_cache_bytes(params);
}

HcuLaStatus fwd_run(const HcuLaFwdParams* params, hipStream_t stream) {
    if (params == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const bool fuse_raw = (params->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u;
    if (fuse_raw) {
        const bool fuse_proj = (params->fusion.a_log_ptr != nullptr);
        const void* g_src = (fuse_proj && params->fusion.raw_a_ptr != nullptr)
                                ? params->fusion.raw_a_ptr
                                : params->decay_g_ptr;
        if (g_src == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if (params->beta_ptr == nullptr && params->fusion.raw_b_ptr == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    }

    KdaFwdParams kp{};
    kp.common = build_common_from_topo(params->topo, params->fusion, params->ckpt_mode, params->flags);
    kp.raw = params;

    kp.q_ptr = params->q_ptr;
    kp.k_ptr = params->k_ptr;
    kp.v_ptr = params->v_ptr;
    kp.decay_g_ptr = params->decay_g_ptr;
    kp.beta_ptr = (params->beta_ptr != nullptr) ? params->beta_ptr : params->fusion.raw_b_ptr;
    kp.initial_state_ptr = params->initial_state_ptr;

    kp.a_log_ptr = params->fusion.a_log_ptr;
    kp.dt_bias_ptr = params->fusion.dt_bias_ptr;
    kp.raw_a_ptr = params->fusion.raw_a_ptr;
    kp.raw_b_ptr = params->fusion.raw_b_ptr;

    kp.host_cu_seqlens = params->topo.host_cu_seqlens;
    kp.d_cu_seqlens = params->topo.d_cu_seqlens;
    kp.d_chunk_offsets = params->topo.d_chunk_offsets;
    kp.d_cache_indices = params->topo.d_cache_indices;
    kp.d_has_initial_state = params->topo.d_has_initial_state;

    kp.o_ptr = params->o_ptr;
    kp.final_state_ptr = params->final_state_ptr;
    kp.saved_factor0_ptr = params->saved_factor0_ptr;
    kp.saved_factor1_ptr = params->saved_factor1_ptr;
    kp.saved_h_ptr = params->saved_h_ptr;
    kp.cp_h0_ptr = params->cp_h0_ptr;
    kp.cp_h0_bytes = params->cp_h0_bytes;

    kp.workspace_ptr = params->workspace_ptr;
    kp.workspace_bytes = params->workspace_bytes;

    return launch_kda_fwd(kp, stream);
}

std::size_t bwd_workspace_bytes(const HcuLaBwdParams* params) noexcept {
    return kda_bwd_workspace_bytes(params);
}

HcuLaStatus bwd_run(const HcuLaBwdParams* params, hipStream_t stream) {
    if (params == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const bool fuse_raw = (params->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u;
    if (fuse_raw) {
        const bool fuse_proj = (params->fusion.a_log_ptr != nullptr);
        const void* g_src = (fuse_proj && params->fusion.raw_a_ptr != nullptr)
                                ? params->fusion.raw_a_ptr
                                : params->decay_g_ptr;
        if (g_src == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if (params->beta_ptr == nullptr && params->fusion.raw_b_ptr == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    }

    KdaBwdParams kp{};
    kp.common = build_common_from_topo(params->topo, params->fusion, params->ckpt_mode, params->flags);
    kp.ws = plan_kda_bwd_workspace(params);
    kp.raw = params;
    kp.dqkv_is_fp32 = params->dqkv_is_fp32;

    kp.q_ptr = params->q_ptr;
    kp.k_ptr = params->k_ptr;
    kp.v_ptr = params->v_ptr;
    kp.decay_g_ptr = params->decay_g_ptr;
    kp.beta_ptr = (params->beta_ptr != nullptr) ? params->beta_ptr : params->fusion.raw_b_ptr;
    kp.dout_ptr = params->dout_ptr;
    kp.initial_state_ptr = params->initial_state_ptr;
    kp.dht_ptr = params->dht_ptr;

    kp.a_log_ptr = params->fusion.a_log_ptr;
    kp.dt_bias_ptr = params->fusion.dt_bias_ptr;
    kp.raw_a_ptr = params->fusion.raw_a_ptr;
    kp.raw_b_ptr = params->fusion.raw_b_ptr;

    kp.host_cu_seqlens = params->topo.host_cu_seqlens;
    kp.d_cu_seqlens = params->topo.d_cu_seqlens;
    kp.d_chunk_offsets = params->topo.d_chunk_offsets;

    kp.saved_factor0_ptr = params->saved_factor0_ptr;
    kp.saved_factor1_ptr = params->saved_factor1_ptr;
    kp.saved_h_ptr = params->saved_h_ptr;
    kp.cp_h0_ptr = params->cp_h0_ptr;
    kp.cp_h0_bytes = params->cp_h0_bytes;

    kp.dq_ptr = params->dq_ptr;
    kp.dk_ptr = params->dk_ptr;
    kp.dv_ptr = params->dv_ptr;
    kp.dg_ptr = params->dg_ptr;
    kp.dbeta_ptr = params->dbeta_ptr;
    kp.dh0_ptr = params->dh0_ptr;

    kp.workspace_ptr = params->workspace_ptr;
    kp.workspace_bytes = params->workspace_bytes;

    return launch_kda_bwd(kp, stream);
}

HcuLaStatus recurrent_run(const HcuLaRecurrentParams* params, hipStream_t stream) {
    if (params == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const bool fuse_raw = (params->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u;
    if (fuse_raw) {
        const bool fuse_proj = (params->fusion.a_log_ptr != nullptr);
        const void* g_src = (fuse_proj && params->fusion.raw_a_ptr != nullptr)
                                ? params->fusion.raw_a_ptr
                                : params->decay_g_ptr;
        if (g_src == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if (params->beta_ptr == nullptr && params->fusion.raw_b_ptr == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    }

    KdaRecurrentParams kp{};
    kp.raw = params;
    kp.query_tokens_per_seq = params->query_tokens_per_seq;
    kp.commit_final_to_pool = params->commit_final_to_pool;

    KdaParams& c = kp.common;
    c.batch_size = params->batch_size;
    c.num_tokens = params->batch_size * params->query_tokens_per_seq;
    c.num_sequences = params->batch_size;
    c.total_chunks = 0;
    c.num_query_heads = params->num_query_heads;
    c.num_value_heads = params->num_value_heads;
    c.gva = (params->num_query_heads > 0) ? (params->num_value_heads / params->num_query_heads) : 1;
    c.is_varlen = 0;
    c.ckpt_mode = HCU_LA_CKPT_NONE_RECOMPUTE;
    c.flags = params->flags;

    c.eff_scale = resolve_kda_scale(params->fusion.scale, params->flags);
    c.l2norm_eps = params->fusion.l2norm_eps;
    c.softplus_beta = (params->fusion.softplus_beta > 0.0f) ? params->fusion.softplus_beta : 1.0f;
    c.softplus_threshold = params->fusion.softplus_threshold;
    c.lower_bound = params->fusion.lower_bound;
    c.dt_bias_is_bf16 = params->fusion.dt_bias_is_bf16;
    c.gating_input_is_fp32 = params->fusion.gating_input_is_fp32;

    c.cache_indices_is_i64 = params->cache_indices_is_i64;
    c.num_xcds = (params->num_xcds > 0) ? params->num_xcds : 1;
    c.execution_cu_limit = 0;
    const std::int64_t min_slot_elems =
        static_cast<std::int64_t>(params->num_value_heads) * static_cast<std::int64_t>(kStateElems);
    c.state_slot_stride_elems =
        (params->state_slot_stride_elems > 0) ? params->state_slot_stride_elems : min_slot_elems;
    // Preserve 0 as unbounded/unspecified pool cap (valid per host_validate.cpp & slot_is_valid).
    c.num_state_slots = params->num_state_slots;

    const std::int64_t min_qk_stride =
        static_cast<std::int64_t>(params->num_query_heads) * static_cast<std::int64_t>(kHeadDimK);
    const std::int64_t min_v_stride =
        static_cast<std::int64_t>(params->num_value_heads) * static_cast<std::int64_t>(kHeadDimV);
    kp.q_row_stride_elems =
        (params->q_row_stride_elems > 0) ? params->q_row_stride_elems : min_qk_stride;
    kp.k_row_stride_elems =
        (params->k_row_stride_elems > 0) ? params->k_row_stride_elems : min_qk_stride;
    kp.v_row_stride_elems =
        (params->v_row_stride_elems > 0) ? params->v_row_stride_elems : min_v_stride;

    kp.d_cache_indices = params->d_cache_indices;
    kp.d_write_cache_indices = params->d_write_cache_indices;
    kp.d_has_initial_state = params->d_has_initial_state;
    kp.d_parent_token_idx = params->d_parent_token_idx;

    kp.q_ptr = params->q_ptr;
    kp.k_ptr = params->k_ptr;
    kp.v_ptr = params->v_ptr;
    kp.decay_g_ptr = params->decay_g_ptr;
    kp.beta_ptr = (params->beta_ptr != nullptr) ? params->beta_ptr : params->fusion.raw_b_ptr;
    kp.a_log_ptr = params->fusion.a_log_ptr;
    kp.dt_bias_ptr = params->fusion.dt_bias_ptr;
    kp.raw_a_ptr = params->fusion.raw_a_ptr;
    kp.raw_b_ptr = params->fusion.raw_b_ptr;
    kp.state_in_ptr = params->state_in_ptr;

    kp.o_ptr = params->o_ptr;
    kp.state_out_ptr = params->state_out_ptr;
    kp.intermediate_states_out_ptr = params->intermediate_states_out_ptr;

    return launch_kda_recurrent(kp, stream);
}

HcuLaStatus super_decode_run(const HcuLaSuperDecodeParams* params, hipStream_t stream) {
    return launch_kda_super_decode(params, stream);
}

}  // namespace hcu_la::ops::kda
