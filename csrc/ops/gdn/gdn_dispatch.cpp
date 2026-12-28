// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "ops/gdn/gdn_dispatch.h"

#include "ops/gdn/gfx936-gfx938/decode_gfx938.h"
#include "ops/gdn/gfx936-gfx938/gdn_internal_api.h"

namespace hcu_la::ops::gdn {
namespace {

HcuLaStatus map_status(int st) noexcept {
    switch (st) {
        case FLASH_QLA_STATUS_SUCCESS:
            return HCU_LA_STATUS_SUCCESS;
        case FLASH_QLA_STATUS_INVALID_VALUE:
            return HCU_LA_STATUS_INVALID_VALUE;
        case FLASH_QLA_STATUS_UNSUPPORTED:
            return HCU_LA_STATUS_UNSUPPORTED;
        default:
            return HCU_LA_STATUS_HIP_ERROR;
    }
}

float resolve_gdn_scale(float scale, uint32_t flags) noexcept {
    if ((flags & HCU_LA_FLAG_LITERAL_ZERO_SCALE) == 0u && scale == 0.0f) {
        return 0.0f;  // FlashQla*ExParams resolves 0.0f to 1/sqrt(128)
    }
    return scale;
}

int resolve_gdn_tokens(const HcuLaTopology& t) noexcept {
    if (t.is_varlen != 0 || t.batch_size <= 1) {
        return t.num_tokens;
    }
    return t.num_tokens / t.batch_size;
}

int resolve_gdn_total_chunks(const HcuLaTopology& t) noexcept {
    if (t.total_chunks > 0) {
        return t.total_chunks;
    }
    if (t.is_varlen == 0 && t.batch_size > 0 && t.num_tokens > 0) {
        const int per_seq = t.num_tokens / t.batch_size;
        return t.batch_size * ((per_seq + HCU_LA_CHUNK_SIZE - 1) / HCU_LA_CHUNK_SIZE);
    }
    if (t.is_varlen != 0 && t.host_cu_seqlens != nullptr && t.num_sequences > 0) {
        int acc = 0;
        for (int s = 0; s < t.num_sequences; ++s) {
            const int64_t len = t.host_cu_seqlens[s + 1] - t.host_cu_seqlens[s];
            if (len <= 0) return 0;
            acc += static_cast<int>((len + HCU_LA_CHUNK_SIZE - 1) / HCU_LA_CHUNK_SIZE);
        }
        return acc;
    }
    return 0;
}

int build_fwd_paged_params(const HcuLaFwdParams* p, FlashQlaFwdPagedParams* out) noexcept {
    flash_qla_fwd_paged_params_init(out);
    FlashQlaFwdParams& base = out->base.base;
    base.q_ptr = p->q_ptr;
    base.k_ptr = p->k_ptr;
    base.v_ptr = p->v_ptr;
    base.raw_g_ptr = static_cast<const float*>(p->decay_g_ptr);
    base.beta_ptr = static_cast<const float*>(p->beta_ptr);
    base.initial_state_ptr = static_cast<const float*>(p->initial_state_ptr);
    base.cu_seqlens_ptr = p->topo.d_cu_seqlens;
    base.chunk_offsets_ptr = p->topo.d_chunk_offsets;
    base.a_ptr = p->saved_factor0_ptr;
    base.g_ptr = static_cast<float*>(p->saved_factor1_ptr);
    base.o_ptr = p->o_ptr;
    base.h_ptr = p->saved_h_ptr;
    base.ht_ptr = static_cast<float*>(p->final_state_ptr);
    base.batch_size = p->topo.batch_size;
    base.num_tokens = resolve_gdn_tokens(p->topo);
    base.num_sequences = p->topo.num_sequences;
    base.num_query_heads = p->topo.num_query_heads;
    base.num_value_heads = p->topo.num_value_heads;
    base.total_chunks = resolve_gdn_total_chunks(p->topo);
    base.is_varlen = p->topo.is_varlen;
    base.state_v_first = ((p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u) ? 1 : 0;
    base.persistent_blocks = p->topo.execution_cu_limit;
    base.scale = resolve_gdn_scale(p->fusion.scale, p->flags);
    base.auto_cp = ((p->flags & HCU_LA_FLAG_AUTO_CP) != 0u) ? 1 : 0;
    base.num_xcds = p->topo.num_xcds;
    base.workspace_ptr = p->workspace_ptr;
    base.workspace_bytes = p->workspace_bytes;

    out->base.use_qk_l2norm = ((p->flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) ? 1 : 0;
    out->base.l2norm_eps = p->fusion.l2norm_eps;
    out->base.cp_h0_ptr = p->cp_h0_ptr;
    out->base.cp_h0_bytes = p->cp_h0_bytes;

    out->state_indices_ptr = p->topo.d_cache_indices;
    out->state_indices_is_i32 = (p->topo.cache_indices_is_i64 == 0) ? 1 : 0;
    int pf = 0;
    if ((p->flags & HCU_LA_FLAG_PAGED_INIT_STATE) != 0u) pf |= FLASH_QLA_FWD_STATE_FLAG_PAGED_INIT;
    if ((p->flags & HCU_LA_FLAG_PAGED_FINAL_STATE) != 0u) pf |= FLASH_QLA_FWD_STATE_FLAG_PAGED_HT;
    if ((p->flags & HCU_LA_FLAG_INIT_STATE_BF16) != 0u) pf |= FLASH_QLA_FWD_STATE_FLAG_INIT_BF16;
    if ((p->flags & HCU_LA_FLAG_FINAL_STATE_BF16) != 0u) pf |= FLASH_QLA_FWD_STATE_FLAG_HT_BF16;
    out->paged_state_flags = pf;
    out->state_slot_stride_elems = p->topo.state_slot_stride_elems;
    out->num_state_slots = p->topo.num_state_slots;
    return 0;
}

void build_bwd_ex_params(const HcuLaBwdParams* p, FlashQlaBwdExParams* out) noexcept {
    flash_qla_bwd_ex_params_init(out);
    FlashQlaBwdParams& base = out->base;
    base.q_ptr = p->q_ptr;
    base.k_ptr = p->k_ptr;
    base.v_ptr = p->v_ptr;
    base.raw_g_ptr = static_cast<const float*>(p->decay_g_ptr);
    base.beta_ptr = static_cast<const float*>(p->beta_ptr);
    base.dout_ptr = p->dout_ptr;
    base.initial_state_ptr = static_cast<const float*>(p->initial_state_ptr);
    base.dht_ptr = p->dht_ptr;
    base.cu_seqlens_ptr = p->topo.d_cu_seqlens;
    base.chunk_offsets_ptr = p->topo.d_chunk_offsets;
    base.dq_ptr = p->dq_ptr;
    base.dk_ptr = p->dk_ptr;
    base.dv_ptr = p->dv_ptr;
    base.dg_ptr = p->dg_ptr;
    base.dbeta_ptr = p->dbeta_ptr;
    base.dh0_ptr = p->dh0_ptr;
    base.workspace_ptr = p->workspace_ptr;
    base.workspace_bytes = p->workspace_bytes;
    base.batch_size = p->topo.batch_size;
    base.num_tokens = resolve_gdn_tokens(p->topo);
    base.num_sequences = p->topo.num_sequences;
    base.num_query_heads = p->topo.num_query_heads;
    base.num_value_heads = p->topo.num_value_heads;
    base.total_chunks = resolve_gdn_total_chunks(p->topo);
    base.is_varlen = p->topo.is_varlen;
    base.state_v_first = ((p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u) ? 1 : 0;
    base.has_initial_state = (p->initial_state_ptr != nullptr) ? 1 : 0;
    base.has_dht = (p->dht_ptr != nullptr) ? 1 : 0;
    base.persistent_blocks = p->topo.execution_cu_limit;
    base.scale = resolve_gdn_scale(p->fusion.scale, p->flags);
    base.auto_cp = ((p->flags & HCU_LA_FLAG_AUTO_CP) != 0u) ? 1 : 0;
    base.num_xcds = p->topo.num_xcds;

    out->ckpt.saved_a_ptr = p->saved_factor0_ptr;
    out->ckpt.saved_g_ptr = static_cast<const float*>(p->saved_factor1_ptr);
    out->ckpt.saved_h_ptr = p->saved_h_ptr;
    out->use_qk_l2norm = ((p->flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) ? 1 : 0;
    out->l2norm_eps = p->fusion.l2norm_eps;
    out->cp_h0_ptr = p->cp_h0_ptr;
    out->cp_h0_bytes = p->cp_h0_bytes;
}

}  // namespace

std::size_t fwd_workspace_bytes(const HcuLaFwdParams* params) noexcept {
    FlashQlaFwdPagedParams fp;
    build_fwd_paged_params(params, &fp);
    return flash_qla_fwd_paged_workspace_bytes(&fp);
}

std::size_t fwd_cp_cache_bytes(const HcuLaFwdParams* params) noexcept {
    if (params == nullptr || (params->flags & HCU_LA_FLAG_AUTO_CP) == 0u) {
        return 0u;
    }
    const HcuLaTopology& t = params->topo;
    return flash_qla_cp_cache_bytes(
        t.batch_size, resolve_gdn_tokens(t), t.num_sequences, resolve_gdn_total_chunks(t),
        t.is_varlen, t.num_query_heads, t.num_value_heads,
        ((params->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u) ? 1 : 0,
        t.execution_cu_limit, 1, t.num_xcds);
}

HcuLaStatus fwd_run(const HcuLaFwdParams* params, hipStream_t stream) {
    if ((params->flags & HCU_LA_FLAG_LITERAL_ZERO_SCALE) != 0u && params->fusion.scale == 0.0f &&
        (params->flags & (HCU_LA_FLAG_USE_QK_L2NORM | HCU_LA_FLAG_PAGED_INIT_STATE |
                          HCU_LA_FLAG_PAGED_FINAL_STATE | HCU_LA_FLAG_INIT_STATE_BF16 |
                          HCU_LA_FLAG_FINAL_STATE_BF16)) == 0u &&
        params->cp_h0_ptr == nullptr) {
        FlashQlaFwdPagedParams fp;
        build_fwd_paged_params(params, &fp);
        return map_status(flash_qla_fwd(&fp.base.base, stream));
    }
    FlashQlaFwdPagedParams fp;
    build_fwd_paged_params(params, &fp);
    return map_status(flash_qla_fwd_paged(&fp, stream));
}

HcuLaStatus fwd_strided_run(
    const HcuLaFwdParams* params,
    std::int64_t q_row_stride_elems,
    std::int64_t k_row_stride_elems,
    std::int64_t v_row_stride_elems,
    hipStream_t stream) {
    const std::int64_t min_qk =
        static_cast<std::int64_t>(params->topo.num_query_heads) * params->topo.head_dim_k;
    const std::int64_t min_v =
        static_cast<std::int64_t>(params->topo.num_value_heads) * params->topo.head_dim_v;
    const std::int64_t qs = (q_row_stride_elems == min_qk) ? 0 : q_row_stride_elems;
    const std::int64_t ks = (k_row_stride_elems == min_qk) ? 0 : k_row_stride_elems;
    const std::int64_t vs = (v_row_stride_elems == min_v) ? 0 : v_row_stride_elems;
    if (qs == 0 && ks == 0 && vs == 0) {
        return fwd_run(params, stream);
    }
    if ((params->flags & HCU_LA_FLAG_LITERAL_ZERO_SCALE) != 0u && params->fusion.scale == 0.0f) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }
    FlashQlaFwdPagedParams fp;
    build_fwd_paged_params(params, &fp);
    return map_status(flash_qla_fwd_paged_strided(&fp, qs, ks, vs, stream));
}

std::size_t bwd_workspace_bytes(const HcuLaBwdParams* params) noexcept {
    FlashQlaBwdExParams bp;
    build_bwd_ex_params(params, &bp);
    return flash_qla_bwd_ex_workspace_bytes(&bp);
}

HcuLaStatus bwd_run(const HcuLaBwdParams* params, hipStream_t stream) {
    if (params->dqkv_is_fp32 != 0) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }
    FlashQlaBwdExParams bp;
    build_bwd_ex_params(params, &bp);
    return map_status(flash_qla_bwd_ex(&bp, stream));
}

HcuLaStatus recurrent_run(const HcuLaRecurrentParams* params, hipStream_t stream) {
    const bool init_bf16 = (params->flags & HCU_LA_FLAG_INIT_STATE_BF16) != 0u;
    const bool final_bf16 = (params->flags & HCU_LA_FLAG_FINAL_STATE_BF16) != 0u;
    const bool paged_init = (params->flags & HCU_LA_FLAG_PAGED_INIT_STATE) != 0u;
    const bool paged_final = (params->flags & HCU_LA_FLAG_PAGED_FINAL_STATE) != 0u;
    const bool fuse_raw_gate = (params->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u;
    const bool raw_gate_legacy_ok =
        !fuse_raw_gate ||
        (params->fusion.raw_a_ptr != nullptr &&
         params->fusion.raw_b_ptr != nullptr &&
         params->fusion.dt_bias_ptr != nullptr);
    const bool simple_decode =
        params->query_tokens_per_seq == 1 &&
        params->commit_final_to_pool != 0 &&
        params->d_has_initial_state == nullptr &&
        params->d_write_cache_indices == nullptr &&
        params->d_parent_token_idx == nullptr &&
        params->intermediate_states_out_ptr == nullptr &&
        params->state_in_ptr != nullptr &&
        params->state_out_ptr != nullptr &&
        init_bf16 == final_bf16 &&
        paged_init == paged_final &&
        raw_gate_legacy_ok &&
        (params->flags & (HCU_LA_FLAG_FUSE_BETA_SIGMOID | HCU_LA_FLAG_ALLOW_NEG_EIGVAL |
                          HCU_LA_FLAG_LITERAL_ZERO_SCALE | HCU_LA_FLAG_SAFE_GATE)) == 0u;
    if (simple_decode) {
        FlashQlaDecodePagedParams dp;
        flash_qla_decode_paged_params_init(&dp);
        dp.base.base.q_ptr = params->q_ptr;
        dp.base.base.k_ptr = params->k_ptr;
        dp.base.base.v_ptr = params->v_ptr;
        dp.base.base.raw_g_ptr = static_cast<const float*>(params->decay_g_ptr);
        dp.base.base.beta_ptr = static_cast<const float*>(params->beta_ptr);
        dp.base.base.state_ptr = static_cast<const float*>(params->state_in_ptr);
        dp.base.base.o_ptr = params->o_ptr;
        dp.base.base.new_state_ptr = static_cast<float*>(params->state_out_ptr);
        dp.base.base.batch_size = params->batch_size;
        dp.base.base.num_query_heads = params->num_query_heads;
        dp.base.base.num_value_heads = params->num_value_heads;
        dp.base.base.state_v_first = ((params->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u) ? 1 : 0;
        dp.base.base.scale = params->fusion.scale;
        dp.base.base.num_xcds = params->num_xcds;
        dp.base.use_qk_l2norm = ((params->flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) ? 1 : 0;
        dp.base.l2norm_eps = params->fusion.l2norm_eps;
        dp.state_indices_ptr = params->d_cache_indices;
        dp.state_indices_is_i32 = (params->cache_indices_is_i64 == 0) ? 1 : 0;
        dp.state_is_bf16 = init_bf16 ? 1 : 0;
        dp.state_slot_stride_elems = params->state_slot_stride_elems;
        dp.num_state_slots = params->num_state_slots;
        dp.fuse_gating = ((params->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) ? 1 : 0;
        dp.gating_ab_is_fp32 = params->fusion.gating_input_is_fp32;
        dp.dt_bias_is_bf16 = params->fusion.dt_bias_is_bf16;
        dp.a_ptr = params->fusion.raw_a_ptr;
        dp.b_ptr = params->fusion.raw_b_ptr;
        dp.a_log_ptr = params->fusion.a_log_ptr;
        dp.dt_bias_ptr = params->fusion.dt_bias_ptr;
        dp.softplus_beta = (params->fusion.softplus_beta > 0.0f) ? params->fusion.softplus_beta : 1.0f;
        dp.softplus_threshold = params->fusion.softplus_threshold;
        dp.q_row_stride_elems = params->q_row_stride_elems;
        dp.k_row_stride_elems = params->k_row_stride_elems;
        dp.v_row_stride_elems = params->v_row_stride_elems;
        return map_status(flash_qla_decode_paged(&dp, stream));
    }
    return flashqla::gfx938::decode::launch_recurrent_verify(params, stream);
}

HcuLaStatus super_decode_run(const HcuLaSuperDecodeParams* params, hipStream_t stream) {
    FlashQlaSuperDecodeParams sp;
    flash_qla_super_decode_params_init(&sp);
    sp.q_ptr = params->q_ptr;
    sp.k_ptr = params->k_ptr;
    sp.v_ptr = params->v_ptr;
    sp.z_ptr = params->z_ptr;
    sp.a_ptr = params->a_ptr;
    sp.b_ptr = params->b_ptr;
    sp.a_log_ptr = params->a_log_ptr;
    sp.dt_bias_ptr = params->dt_bias_ptr;
    sp.conv_state_ptr = params->conv_state_ptr;
    sp.conv_weight_ptr = params->conv_weight_ptr;
    sp.conv_bias_ptr = params->conv_bias_ptr;
    sp.ssm_state_ptr = params->ssm_state_ptr;
    sp.norm_weight_ptr = params->norm_weight_ptr;
    sp.cache_indices_ptr = params->cache_indices_ptr;
    sp.out_ptr = params->out_ptr;
    sp.q_row_stride_elems = params->q_row_stride_elems;
    sp.k_row_stride_elems = params->k_row_stride_elems;
    sp.v_row_stride_elems = params->v_row_stride_elems;
    sp.z_row_stride_elems = params->z_row_stride_elems;
    sp.a_row_stride_elems = params->a_row_stride_elems;
    sp.b_row_stride_elems = params->b_row_stride_elems;
    sp.out_row_stride_elems = params->out_row_stride_elems;
    sp.conv_state_slot_stride_elems = params->conv_state_slot_stride_elems;
    sp.conv_state_dim_stride_elems = params->conv_state_dim_stride_elems;
    sp.conv_state_tok_stride_elems = params->conv_state_tok_stride_elems;
    sp.conv_w_dim_stride_elems = params->conv_w_dim_stride_elems;
    sp.conv_w_tok_stride_elems = params->conv_w_tok_stride_elems;
    sp.ssm_slot_stride_elems = params->ssm_slot_stride_elems;
    sp.batch_size = params->batch_size;
    sp.num_query_heads = params->num_query_heads;
    sp.num_value_heads = params->num_value_heads;
    sp.num_state_slots = params->num_state_slots;
    sp.conv_width = params->conv_width;
    sp.flags = static_cast<int>(params->flags);
    sp.num_xcds = params->num_xcds;
    sp.scale = params->scale;
    sp.l2norm_eps = params->l2norm_eps;
    sp.rms_eps = params->rms_eps;
    return map_status(flash_qla_super_decode(&sp, stream));
}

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
    hipStream_t stream) {
    return map_status(flash_qla_rmsnorm_gated_bf16(
        x_ptr, z_ptr, w_ptr, y_ptr, num_rows, num_heads, head_dim,
        w_is_fp32, w_per_head_shared, norm_before_gate, eps,
        x_row_stride_elems, z_row_stride_elems, y_row_stride_elems, stream));
}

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
    hipStream_t stream) {
    return map_status(flash_qla_rmsnorm_gated_quant_fp8(
        x_ptr, z_ptr, w_ptr, q_out_ptr, scale_out_ptr, num_rows, num_heads, head_dim,
        w_is_fp32, w_per_head_shared, norm_before_gate, fp8_is_fnuz, eps,
        fp8_max, min_scale, x_row_stride_elems, z_row_stride_elems, q_row_stride_elems, stream));
}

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
    hipStream_t stream) {
    return map_status(flash_qla_qk_l2norm_fwd(
        q_ptr, k_ptr, q_norm_ptr, k_norm_ptr, q_rstd_ptr, k_rstd_ptr,
        num_rows, num_query_heads, eps, stream));
}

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
    hipStream_t stream) {
    return map_status(flash_qla_qk_l2norm_bwd(
        q_norm_ptr, k_norm_ptr, q_rstd_ptr, k_rstd_ptr,
        dq_norm_ptr, dk_norm_ptr, dq_ptr, dk_ptr,
        num_rows, num_query_heads, stream));
}

void release_caches() noexcept {
    flash_qla_release_caches();
}

}  // namespace hcu_la::ops::gdn
