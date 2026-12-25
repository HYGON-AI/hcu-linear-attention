// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Internal GDN gfx936/gfx938 host-to-kernel backend interface (hidden visibility;
// never exported in libhcu_linear_attn.so's public dynamic symbol table).

#pragma once

#include "hcu_la_c_api.h"

#if defined(__GNUC__) || defined(__clang__)
#define HCU_LA_GDN_INTERNAL __attribute__((visibility("hidden")))
#else
#define HCU_LA_GDN_INTERNAL
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum FlashQlaStatus {
    FLASH_QLA_STATUS_SUCCESS = 0,
    FLASH_QLA_STATUS_INVALID_VALUE = 1,
    FLASH_QLA_STATUS_UNSUPPORTED = 2,
    FLASH_QLA_STATUS_HIP_ERROR = 3
} FlashQlaStatus;

typedef struct FlashQlaFwdParams {
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const float* raw_g_ptr;
    const float* beta_ptr;
    const float* initial_state_ptr;
    const int64_t* cu_seqlens_ptr;
    const int64_t* chunk_offsets_ptr;
    void* a_ptr;
    float* g_ptr;
    void* o_ptr;
    void* h_ptr;
    float* ht_ptr;
    int batch_size;
    int num_tokens;
    int num_sequences;
    int num_query_heads;
    int num_value_heads;
    int total_chunks;
    int is_varlen;
    int state_v_first;
    int persistent_blocks;
    float scale;
    int auto_cp;
    int num_xcds;
    void* workspace_ptr;
    size_t workspace_bytes;
} FlashQlaFwdParams;

typedef struct FlashQlaBwdParams {
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const float* raw_g_ptr;
    const float* beta_ptr;
    const void* dout_ptr;
    const float* initial_state_ptr;
    const float* dht_ptr;
    const int64_t* cu_seqlens_ptr;
    const int64_t* chunk_offsets_ptr;
    void* dq_ptr;
    void* dk_ptr;
    void* dv_ptr;
    float* dg_ptr;
    float* dbeta_ptr;
    float* dh0_ptr;
    void* workspace_ptr;
    size_t workspace_bytes;
    int batch_size;
    int num_tokens;
    int num_sequences;
    int num_query_heads;
    int num_value_heads;
    int total_chunks;
    int is_varlen;
    int state_v_first;
    int has_initial_state;
    int has_dht;
    int persistent_blocks;
    float scale;
    int auto_cp;
    int num_xcds;
} FlashQlaBwdParams;

typedef struct FlashQlaBwdCkpt {
    const void* saved_h_ptr;
    const void* saved_a_ptr;
    const float* saved_g_ptr;
} FlashQlaBwdCkpt;

typedef struct FlashQlaDecodeParams {
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const float* raw_g_ptr;
    const float* beta_ptr;
    const float* state_ptr;
    void* o_ptr;
    float* new_state_ptr;
    int batch_size;
    int num_query_heads;
    int num_value_heads;
    int state_v_first;
    float scale;
    int num_xcds;
} FlashQlaDecodeParams;

typedef struct FlashQlaFwdExParams {
    FlashQlaFwdParams base;
    int use_qk_l2norm;
    float l2norm_eps;
    float* cp_h0_ptr;
    size_t cp_h0_bytes;
} FlashQlaFwdExParams;

#define FLASH_QLA_FWD_STATE_FLAG_PAGED_INIT 1
#define FLASH_QLA_FWD_STATE_FLAG_PAGED_HT   2
#define FLASH_QLA_FWD_STATE_FLAG_INIT_BF16  4
#define FLASH_QLA_FWD_STATE_FLAG_HT_BF16    8
#define FLASH_QLA_FWD_STATE_FLAG_VARLEN_UNIFORM_CHUNKS 16

typedef struct FlashQlaFwdPagedParams {
    FlashQlaFwdExParams base;
    const void* state_indices_ptr;
    int state_indices_is_i32;
    int paged_state_flags;
    int64_t state_slot_stride_elems;
    int64_t num_state_slots;
} FlashQlaFwdPagedParams;

typedef struct FlashQlaBwdExParams {
    FlashQlaBwdParams base;
    FlashQlaBwdCkpt ckpt;
    int use_qk_l2norm;
    float l2norm_eps;
    const float* cp_h0_ptr;
    size_t cp_h0_bytes;
} FlashQlaBwdExParams;

typedef struct FlashQlaDecodeExParams {
    FlashQlaDecodeParams base;
    int use_qk_l2norm;
    float l2norm_eps;
} FlashQlaDecodeExParams;

typedef struct FlashQlaDecodePagedParams {
    FlashQlaDecodeExParams base;
    const void* state_indices_ptr;
    int state_indices_is_i32;
    int state_is_bf16;
    int64_t state_slot_stride_elems;
    int64_t num_state_slots;
    int fuse_gating;
    int gating_ab_is_fp32;
    int dt_bias_is_bf16;
    const void* a_ptr;
    const void* b_ptr;
    const float* a_log_ptr;
    const void* dt_bias_ptr;
    float softplus_beta;
    float softplus_threshold;
    int64_t q_row_stride_elems;
    int64_t k_row_stride_elems;
    int64_t v_row_stride_elems;
} FlashQlaDecodePagedParams;

#define FLASH_QLA_SUPER_DECODE_FLAG_CONV_SILU          (1 << 0)
#define FLASH_QLA_SUPER_DECODE_FLAG_USE_QK_L2NORM      (1 << 1)
#define FLASH_QLA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE   (1 << 2)
#define FLASH_QLA_SUPER_DECODE_FLAG_SSM_IS_BF16        (1 << 3)
#define FLASH_QLA_SUPER_DECODE_FLAG_CONV_STATE_IS_FP32 (1 << 4)
#define FLASH_QLA_SUPER_DECODE_FLAG_CONV_W_IS_FP32     (1 << 5)
#define FLASH_QLA_SUPER_DECODE_FLAG_CONV_BIAS_IS_FP32  (1 << 6)
#define FLASH_QLA_SUPER_DECODE_FLAG_AB_IS_FP32         (1 << 7)
#define FLASH_QLA_SUPER_DECODE_FLAG_DT_BIAS_IS_FP32    (1 << 8)
#define FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_IS_FP32     (1 << 9)
#define FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_SHARED      (1 << 10)
#define FLASH_QLA_SUPER_DECODE_FLAG_IDX_IS_I32         (1 << 11)
#define FLASH_QLA_SUPER_DECODE_FLAG_SKIP_CONV          (1 << 12)

typedef struct FlashQlaSuperDecodeParams {
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* z_ptr;
    const void* a_ptr;
    const void* b_ptr;
    const float* a_log_ptr;
    const void* dt_bias_ptr;
    void* conv_state_ptr;
    const void* conv_weight_ptr;
    const void* conv_bias_ptr;
    void* ssm_state_ptr;
    const void* norm_weight_ptr;
    const void* cache_indices_ptr;
    void* out_ptr;
    int64_t q_row_stride_elems;
    int64_t k_row_stride_elems;
    int64_t v_row_stride_elems;
    int64_t z_row_stride_elems;
    int64_t a_row_stride_elems;
    int64_t b_row_stride_elems;
    int64_t out_row_stride_elems;
    int64_t conv_state_slot_stride_elems;
    int64_t conv_state_dim_stride_elems;
    int64_t conv_state_tok_stride_elems;
    int64_t conv_w_dim_stride_elems;
    int64_t conv_w_tok_stride_elems;
    int64_t ssm_slot_stride_elems;
    int batch_size;
    int num_query_heads;
    int num_value_heads;
    int num_state_slots;
    int conv_width;
    int flags;
    int num_xcds;
    int _reserved0;
    float scale;
    float l2norm_eps;
    float rms_eps;
    int _reserved1;
} FlashQlaSuperDecodeParams;

HCU_LA_GDN_INTERNAL void flash_qla_fwd_params_init(FlashQlaFwdParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_fwd_validate(const FlashQlaFwdParams* params);
HCU_LA_GDN_INTERNAL size_t flash_qla_fwd_workspace_bytes(const FlashQlaFwdParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_fwd_bind_workspace(
    FlashQlaFwdParams* params, void* workspace, size_t workspace_bytes);
HCU_LA_GDN_INTERNAL int flash_qla_fwd(const FlashQlaFwdParams* params, hipStream_t stream);

HCU_LA_GDN_INTERNAL void flash_qla_bwd_params_init(FlashQlaBwdParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_bwd_validate(const FlashQlaBwdParams* params);
HCU_LA_GDN_INTERNAL size_t flash_qla_bwd_workspace_bytes(const FlashQlaBwdParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_bwd_bind_workspace(
    FlashQlaBwdParams* params, void* workspace, size_t workspace_bytes);
HCU_LA_GDN_INTERNAL int flash_qla_bwd(const FlashQlaBwdParams* params, hipStream_t stream);
HCU_LA_GDN_INTERNAL size_t flash_qla_bwd_workspace_bytes_with_ckpt(
    const FlashQlaBwdParams* params, const FlashQlaBwdCkpt* ckpt);
HCU_LA_GDN_INTERNAL int flash_qla_bwd_bind_workspace_with_ckpt(
    FlashQlaBwdParams* params, const FlashQlaBwdCkpt* ckpt, void* workspace, size_t workspace_bytes);
HCU_LA_GDN_INTERNAL int flash_qla_bwd_validate_ckpt(
    const FlashQlaBwdParams* params, const FlashQlaBwdCkpt* ckpt);
HCU_LA_GDN_INTERNAL int flash_qla_bwd_with_ckpt(
    const FlashQlaBwdParams* params, const FlashQlaBwdCkpt* ckpt, hipStream_t stream);

HCU_LA_GDN_INTERNAL void flash_qla_decode_params_init(FlashQlaDecodeParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_decode_validate(const FlashQlaDecodeParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_decode(const FlashQlaDecodeParams* params, hipStream_t stream);

HCU_LA_GDN_INTERNAL int flash_qla_qk_l2norm_fwd(
    const void* q_ptr,
    const void* k_ptr,
    void* q_norm_ptr,
    void* k_norm_ptr,
    float* q_rstd_ptr,
    float* k_rstd_ptr,
    int64_t num_rows,
    int num_query_heads,
    float eps,
    hipStream_t stream);

HCU_LA_GDN_INTERNAL int flash_qla_qk_l2norm_bwd(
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
    hipStream_t stream);

HCU_LA_GDN_INTERNAL int flash_qla_prepare_varlen_chunk_offsets(
    const int64_t* host_cu_seqlens,
    int num_sequences,
    int num_tokens,
    int64_t* host_chunk_offsets_out,
    int* total_chunks_out);

HCU_LA_GDN_INTERNAL size_t flash_qla_cp_cache_bytes(
    int batch_size,
    int num_tokens,
    int num_sequences,
    int total_chunks,
    int is_varlen,
    int num_query_heads,
    int num_value_heads,
    int state_v_first,
    int persistent_blocks,
    int auto_cp,
    int num_xcds);

HCU_LA_GDN_INTERNAL void flash_qla_fwd_ex_params_init(FlashQlaFwdExParams* params);
HCU_LA_GDN_INTERNAL size_t flash_qla_fwd_ex_workspace_bytes(const FlashQlaFwdExParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_fwd_ex_bind_workspace(
    FlashQlaFwdExParams* params, void* workspace, size_t workspace_bytes);
HCU_LA_GDN_INTERNAL int flash_qla_fwd_ex_validate(const FlashQlaFwdExParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_fwd_ex(const FlashQlaFwdExParams* params, hipStream_t stream);

HCU_LA_GDN_INTERNAL void flash_qla_fwd_paged_params_init(FlashQlaFwdPagedParams* params);
HCU_LA_GDN_INTERNAL size_t flash_qla_fwd_paged_workspace_bytes(const FlashQlaFwdPagedParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_fwd_paged_bind_workspace(
    FlashQlaFwdPagedParams* params, void* workspace, size_t workspace_bytes);
HCU_LA_GDN_INTERNAL int flash_qla_fwd_paged_validate(const FlashQlaFwdPagedParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_fwd_paged(const FlashQlaFwdPagedParams* params, hipStream_t stream);
HCU_LA_GDN_INTERNAL int flash_qla_fwd_paged_strided(
    const FlashQlaFwdPagedParams* params,
    int64_t q_row_stride_elems,
    int64_t k_row_stride_elems,
    int64_t v_row_stride_elems,
    hipStream_t stream);
HCU_LA_GDN_INTERNAL int flash_qla_fwd_paged_auto(
    const void* q_ptr,
    const void* k_ptr,
    const void* v_ptr,
    const float* raw_g_ptr,
    const float* beta_ptr,
    const void* initial_state_ptr,
    const int64_t* cu_seqlens_ptr,
    const int64_t* chunk_offsets_ptr,
    void* a_ptr,
    float* g_ptr,
    void* o_ptr,
    void* h_ptr,
    void* ht_ptr,
    float* cp_h0_ptr,
    size_t cp_h0_bytes,
    const void* state_indices_ptr,
    int state_indices_is_i32,
    int paged_state_flags,
    int64_t state_slot_stride_elems,
    int64_t num_state_slots,
    int batch_size,
    int num_tokens,
    int num_sequences,
    int num_query_heads,
    int num_value_heads,
    int total_chunks,
    int is_varlen,
    int state_v_first,
    int persistent_blocks,
    float scale,
    int auto_cp,
    int num_xcds,
    int use_qk_l2norm,
    float l2norm_eps,
    hipStream_t stream);

HCU_LA_GDN_INTERNAL int flash_qla_fwd_paged_auto_strided(
    const void* q_ptr,
    const void* k_ptr,
    const void* v_ptr,
    const float* raw_g_ptr,
    const float* beta_ptr,
    const void* initial_state_ptr,
    const int64_t* cu_seqlens_ptr,
    const int64_t* chunk_offsets_ptr,
    void* a_ptr,
    float* g_ptr,
    void* o_ptr,
    void* h_ptr,
    void* ht_ptr,
    float* cp_h0_ptr,
    size_t cp_h0_bytes,
    const void* state_indices_ptr,
    int state_indices_is_i32,
    int paged_state_flags,
    int64_t state_slot_stride_elems,
    int64_t num_state_slots,
    int batch_size,
    int num_tokens,
    int num_sequences,
    int num_query_heads,
    int num_value_heads,
    int total_chunks,
    int is_varlen,
    int state_v_first,
    int persistent_blocks,
    float scale,
    int auto_cp,
    int num_xcds,
    int use_qk_l2norm,
    float l2norm_eps,
    int64_t q_row_stride_elems,
    int64_t k_row_stride_elems,
    int64_t v_row_stride_elems,
    hipStream_t stream);

HCU_LA_GDN_INTERNAL int flash_qla_rmsnorm_gated_bf16(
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
    hipStream_t stream);

HCU_LA_GDN_INTERNAL int flash_qla_rmsnorm_gated_quant_fp8(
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
    hipStream_t stream);

HCU_LA_GDN_INTERNAL void flash_qla_bwd_ex_params_init(FlashQlaBwdExParams* params);
HCU_LA_GDN_INTERNAL size_t flash_qla_bwd_ex_workspace_bytes(const FlashQlaBwdExParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_bwd_ex_bind_workspace(
    FlashQlaBwdExParams* params, void* workspace, size_t workspace_bytes);
HCU_LA_GDN_INTERNAL int flash_qla_bwd_ex_validate(const FlashQlaBwdExParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_bwd_ex(const FlashQlaBwdExParams* params, hipStream_t stream);

HCU_LA_GDN_INTERNAL void flash_qla_decode_ex_params_init(FlashQlaDecodeExParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_decode_ex_validate(const FlashQlaDecodeExParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_decode_ex(const FlashQlaDecodeExParams* params, hipStream_t stream);

HCU_LA_GDN_INTERNAL void flash_qla_decode_paged_params_init(FlashQlaDecodePagedParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_decode_paged_validate(const FlashQlaDecodePagedParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_decode_paged(const FlashQlaDecodePagedParams* params, hipStream_t stream);

HCU_LA_GDN_INTERNAL void flash_qla_super_decode_params_init(FlashQlaSuperDecodeParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_super_decode_validate(const FlashQlaSuperDecodeParams* params);
HCU_LA_GDN_INTERNAL int flash_qla_super_decode(const FlashQlaSuperDecodeParams* params, hipStream_t stream);

HCU_LA_GDN_INTERNAL void flash_qla_release_caches(void);
HCU_LA_GDN_INTERNAL const char* flash_qla_status_string(int status);

#ifdef __cplusplus
}  // extern "C"
static_assert(sizeof(FlashQlaBwdParams) == 200, "FlashQlaBwdParams size must remain 200 bytes");
static_assert(sizeof(FlashQlaFwdExParams) == 192, "FlashQlaFwdExParams size must remain 192 bytes");
static_assert(sizeof(FlashQlaFwdPagedParams) == 224, "FlashQlaFwdPagedParams size must remain 224 bytes");
static_assert(sizeof(FlashQlaDecodeParams) == 88, "FlashQlaDecodeParams size must remain 88 bytes");
static_assert(sizeof(FlashQlaDecodeExParams) == 96, "FlashQlaDecodeExParams size must remain 96 bytes");
static_assert(sizeof(FlashQlaDecodePagedParams) == 208, "FlashQlaDecodePagedParams size must be 208 bytes");
static_assert(offsetof(FlashQlaDecodePagedParams, state_slot_stride_elems) == 112,
              "FlashQlaDecodePagedParams::state_slot_stride_elems offset must remain 112");
static_assert(sizeof(FlashQlaSuperDecodeParams) == 272, "FlashQlaSuperDecodeParams size must remain 272 bytes");
#endif
