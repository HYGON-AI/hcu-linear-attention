// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>
#ifndef __cplusplus
#include <stdbool.h>
#endif

#if !defined(HCU_LA_HOST_STUB) && (defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_NVIDIA__) || defined(__HIPCC__))
#include <hip/hip_runtime_api.h>
#else
typedef struct ihipStream_t* hipStream_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HCU_LA_ABI_VERSION 1u
#define HCU_LA_CHUNK_SIZE  32
#define HCU_LA_MAX_VERIFY_TOKENS 16

typedef enum HcuLaStatus {
    HCU_LA_STATUS_SUCCESS       = 0,
    HCU_LA_STATUS_INVALID_VALUE = 1,
    HCU_LA_STATUS_UNSUPPORTED   = 2,
    HCU_LA_STATUS_HIP_ERROR     = 4
} HcuLaStatus;

typedef enum HcuLaVariant {
    HCU_LA_VARIANT_INVALID = 0,
    HCU_LA_VARIANT_GDN     = 1, /* Scalar decay g [T,Hv], scalar beta [T,Hv] */
    HCU_LA_VARIANT_KDA     = 2, /* Channel decay g [T,Hv,K], scalar beta [T,Hv] */
    HCU_LA_VARIANT_MAMBA2  = 3, /* Scalar decay g [T,Hv], optional dt/beta, D skip, z SiLU gate */
    HCU_LA_VARIANT_GDP     = 4, /* n_h Householder updates per token (K/V/beta length = T * n_h) */
    HCU_LA_VARIANT_GDN2    = 5  /* Channel decay g [T,Hv,K], erase b [T,Hv,K], write w [T,Hv,V] */
} HcuLaVariant;

typedef enum HcuLaCkptMode {
    HCU_LA_CKPT_NONE_RECOMPUTE = 0, /* Inference EXTEND or Training I3 (0 B saved cross-layer factors) */
    HCU_LA_CKPT_FACTORS_ONLY   = 1, /* Save intra-chunk factors (GDN: A+g; KDA/GDN2: Aqk+Akk) */
    HCU_LA_CKPT_FULL_WITH_H    = 2  /* Save intra-chunk factors + pre-chunk state H_before */
} HcuLaCkptMode;

enum HcuLaFlags {
    HCU_LA_FLAG_NONE                    = 0u,
    HCU_LA_FLAG_STATE_V_FIRST           = 1u << 0,  /* 0: [K, V] (K-major default), 1: [V, K] */
    HCU_LA_FLAG_USE_QK_L2NORM           = 1u << 1,  /* Fused FP32 Q/K L2-norm (with exact VJP in BWD) */
    HCU_LA_FLAG_FUSE_RAW_GATE           = 1u << 2,  /* Fused gate projection (A_log, dt_bias, softplus, lower_bound) */
    HCU_LA_FLAG_FUSE_BETA_SIGMOID       = 1u << 3,  /* beta = sigmoid(raw_beta) (* 2 if ALLOW_NEG_EIGVAL) */
    HCU_LA_FLAG_ALLOW_NEG_EIGVAL        = 1u << 4,  /* Allow Householder eigenvalues in (-1, 1) */
    HCU_LA_FLAG_SAFE_GATE               = 1u << 5,  /* Bounded log-gate (KDA) / kkt_frob spectral guard (GDN-2) */
    HCU_LA_FLAG_PAGED_INIT_STATE        = 1u << 6,  /* Index initial_state_ptr via d_cache_indices */
    HCU_LA_FLAG_PAGED_FINAL_STATE       = 1u << 7,  /* Index final_state_ptr via d_cache_indices */
    HCU_LA_FLAG_INIT_STATE_BF16         = 1u << 8,  /* initial_state_ptr stores IEEE BF16 (default FP32) */
    HCU_LA_FLAG_FINAL_STATE_BF16        = 1u << 9,  /* final_state_ptr stores IEEE BF16 (default FP32) */
    HCU_LA_FLAG_INTERMEDIATE_STATE_BF16 = 1u << 10, /* TARGET_VERIFY intermediate_states_out_ptr is BF16 */
    HCU_LA_FLAG_AUTO_CP                 = 1u << 11, /* Enable intra-card Auto-CP segment parallelism */
    HCU_LA_FLAG_LITERAL_ZERO_SCALE      = 1u << 12  /* Treat fusion.scale == 0.0f literally instead of 1/sqrt(K) */
};

enum HcuLaSuperDecodeFlags {
    HCU_LA_SUPER_DECODE_FLAG_NONE               = 0u,
    HCU_LA_SUPER_DECODE_FLAG_CONV_SILU          = 1u << 0,  /* Apply SiLU after causal_conv1d_update */
    HCU_LA_SUPER_DECODE_FLAG_USE_QK_L2NORM      = 1u << 1,  /* Fused FP32 L2-norm on post-conv Q and K */
    HCU_LA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE   = 1u << 2,  /* 1: RMSNorm(x)*SiLU(z), 0: RMSNorm(x*SiLU(z)) */
    HCU_LA_SUPER_DECODE_FLAG_SSM_IS_BF16        = 1u << 3,  /* ssm_state_ptr [slots,Hv,V,K] is BF16 (0: FP32) */
    HCU_LA_SUPER_DECODE_FLAG_CONV_STATE_IS_FP32 = 1u << 4,  /* conv_state_ptr is FP32 (0: BF16) */
    HCU_LA_SUPER_DECODE_FLAG_CONV_W_IS_FP32     = 1u << 5,  /* conv_weight_ptr is FP32 (0: BF16) */
    HCU_LA_SUPER_DECODE_FLAG_CONV_BIAS_IS_FP32  = 1u << 6,  /* conv_bias_ptr is FP32 (0: BF16) */
    HCU_LA_SUPER_DECODE_FLAG_AB_IS_FP32         = 1u << 7,  /* a_ptr and b_ptr are FP32 (0: BF16) */
    HCU_LA_SUPER_DECODE_FLAG_DT_BIAS_IS_FP32    = 1u << 8,  /* dt_bias_ptr is FP32 (0: BF16) */
    HCU_LA_SUPER_DECODE_FLAG_NORM_W_IS_FP32     = 1u << 9,  /* norm_weight_ptr is FP32 (0: BF16) */
    HCU_LA_SUPER_DECODE_FLAG_NORM_W_SHARED      = 1u << 10, /* norm_weight_ptr is [128] shared (0: [Hv,128]) */
    HCU_LA_SUPER_DECODE_FLAG_IDX_IS_I32         = 1u << 11, /* cache_indices_ptr is int32 (0: int64) */
    HCU_LA_SUPER_DECODE_FLAG_SKIP_CONV          = 1u << 12  /* Bypass causal_conv1d_update */
};

/*
 * Sequence & SGLang MambaPool / MambaRadixCache state-addressing topology:
 * - Supports dense [B, T_seq, ...], packed/padded varlen [1, total_tokens, ...] (`is_varlen != 0`),
 *   and SGLang `EXTEND` mixed prefix-cached batches:
 *   * `d_cache_indices`: int32[S] by default (`cache_indices_is_i64 == 0`), `-1` sentinel skips
 *     state pool R/W and emits zero `o` for padded HIP-Graph slots.
 *   * `d_has_initial_state`: optional uint8_t[S]; `0` sets H_0 = 0 in-register with zero HBM read
 *     while still storing terminal H_T to `d_cache_indices[s]` (eliminating separate zero_state launches).
 */
typedef struct HcuLaTopology {
    int batch_size;
    int num_tokens;
    int num_sequences;
    int total_chunks;
    int num_query_heads;
    int num_value_heads;
    int head_dim_k;
    int head_dim_v;
    int householder_steps;
    int is_varlen;
    int cache_indices_is_i64;
    int num_xcds;
    int execution_cu_limit;
    int reserved_pad0;

    const int64_t* host_cu_seqlens;
    const int64_t* d_cu_seqlens;
    const int64_t* d_chunk_offsets;
    const void* d_cache_indices;
    const uint8_t* d_has_initial_state;
    int64_t state_slot_stride_elems;
    int64_t num_state_slots;
} HcuLaTopology;

typedef struct HcuLaGateFusion {
    float scale;
    float l2norm_eps;
    float softplus_beta;
    float softplus_threshold;
    float lower_bound;
    int dt_bias_is_bf16;
    int gating_input_is_fp32;
    int d_skip_per_channel;

    const float* a_log_ptr;
    const void* dt_bias_ptr;
    const void* raw_a_ptr;
    const void* raw_b_ptr;
    const void* d_skip_ptr;
    const void* z_gate_ptr;
} HcuLaGateFusion;

typedef struct HcuLaFwdParams {
    uint32_t struct_size;
    uint32_t abi_version;
    HcuLaVariant variant;
    HcuLaCkptMode ckpt_mode;
    uint32_t flags;
    uint32_t reserved0;

    HcuLaTopology topo;
    HcuLaGateFusion fusion;

    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* decay_g_ptr;
    const void* beta_ptr;
    const void* write_w_ptr;
    const void* initial_state_ptr;

    void* o_ptr;
    void* final_state_ptr;
    void* saved_factor0_ptr;
    void* saved_factor1_ptr;
    void* saved_h_ptr;
    float* cp_h0_ptr;
    size_t cp_h0_bytes;

    void* workspace_ptr;
    size_t workspace_bytes;
} HcuLaFwdParams;

typedef struct HcuLaBwdParams {
    uint32_t struct_size;
    uint32_t abi_version;
    HcuLaVariant variant;
    HcuLaCkptMode ckpt_mode;
    uint32_t flags;
    uint32_t reserved0;

    HcuLaTopology topo;
    HcuLaGateFusion fusion;

    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* decay_g_ptr;
    const void* beta_ptr;
    const void* write_w_ptr;
    const void* dout_ptr;
    const void* initial_state_ptr;
    const float* dht_ptr;

    const void* saved_factor0_ptr;
    const void* saved_factor1_ptr;
    const void* saved_h_ptr;
    const float* cp_h0_ptr;
    size_t cp_h0_bytes;

    void* dq_ptr;
    void* dk_ptr;
    void* dv_ptr;
    float* dg_ptr;
    float* dbeta_ptr;
    float* dw_ptr;
    void* dz_ptr;
    float* dd_skip_ptr;
    float* dh0_ptr;
    int dqkv_is_fp32;
    int reserved1;

    void* workspace_ptr;
    size_t workspace_bytes;
} HcuLaBwdParams;

/*
 * SGLang-native Recurrent Inference ABI (`0 B` workspace, `0 B` LDS):
 * - `query_tokens_per_seq == 1`: Standard `ForwardMode.DECODE` (single-token update).
 * - `query_tokens_per_seq in [2..16]`: `ForwardMode.TARGET_VERIFY`:
 *   * `d_parent_token_idx == NULL`: Linear MTP draft chain (`0 -> 1 -> ... -> T_q - 1`).
 *   * `d_parent_token_idx != NULL`: EAGLE tree draft parent index (`int32[B, T_q]`, `-1` or `0` root).
 *   * `intermediate_states_out_ptr`: Optional `[B, T_q, Hv, K, V]` buffer capturing every draft step's
 *     post-update state without polluting `state_in_ptr` when `commit_final_to_pool == 0`.
 */
typedef struct HcuLaRecurrentParams {
    uint32_t struct_size;
    uint32_t abi_version;
    HcuLaVariant variant;
    uint32_t flags;

    int batch_size;
    int query_tokens_per_seq;
    int num_query_heads;
    int num_value_heads;
    int head_dim_k;
    int head_dim_v;
    int householder_steps;
    int cache_indices_is_i64;
    int commit_final_to_pool;
    int num_xcds;

    HcuLaGateFusion fusion;

    int64_t q_row_stride_elems;
    int64_t k_row_stride_elems;
    int64_t v_row_stride_elems;
    int64_t state_slot_stride_elems;
    int64_t num_state_slots;

    const void* d_cache_indices;
    const void* d_write_cache_indices;
    const uint8_t* d_has_initial_state;
    const int32_t* d_parent_token_idx;

    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* decay_g_ptr;
    const void* beta_ptr;
    const void* write_w_ptr;
    const void* state_in_ptr;

    void* o_ptr;
    void* state_out_ptr;
    void* intermediate_states_out_ptr;
} HcuLaRecurrentParams;

/*
 * 4-in-1 Fused Recurrent Super Decode (`T = 1`, `0 B` caller workspace, HIP Graph safe):
 * Fuses strided `in_proj` split (`q, k, v, z, a, b`) + in-place `causal_conv1d_update` (`W in {2,3,4}`)
 * + V-first (`[num_slots, Hv, V=128, K=128]`) paged recurrent update + per-head `RMSNormGated`.
 */
typedef struct HcuLaSuperDecodeParams {
    uint32_t struct_size;
    uint32_t abi_version;
    HcuLaVariant variant;
    uint32_t flags;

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
    int num_xcds;
    float scale;
    float l2norm_eps;
    float rms_eps;
    uint32_t reserved0;
} HcuLaSuperDecodeParams;

void        hcu_la_fwd_params_init(HcuLaFwdParams* params);
HcuLaStatus hcu_la_fwd_validate(const HcuLaFwdParams* params);
size_t      hcu_la_fwd_workspace_bytes(const HcuLaFwdParams* params);
size_t      hcu_la_fwd_cp_cache_bytes(const HcuLaFwdParams* params);
HcuLaStatus hcu_la_fwd_bind_workspace(HcuLaFwdParams* params, void* workspace, size_t workspace_bytes);
HcuLaStatus hcu_la_fwd_run(const HcuLaFwdParams* params, hipStream_t stream);
HcuLaStatus hcu_la_fwd_strided_run(
                const HcuLaFwdParams* params,
                int64_t q_row_stride_elems,
                int64_t k_row_stride_elems,
                int64_t v_row_stride_elems,
                hipStream_t stream);

void        hcu_la_bwd_params_init(HcuLaBwdParams* params);
HcuLaStatus hcu_la_bwd_validate(const HcuLaBwdParams* params);
size_t      hcu_la_bwd_workspace_bytes(const HcuLaBwdParams* params);
HcuLaStatus hcu_la_bwd_bind_workspace(HcuLaBwdParams* params, void* workspace, size_t workspace_bytes);
HcuLaStatus hcu_la_bwd_run(const HcuLaBwdParams* params, hipStream_t stream);

void        hcu_la_recurrent_params_init(HcuLaRecurrentParams* params);
HcuLaStatus hcu_la_recurrent_validate(const HcuLaRecurrentParams* params);
HcuLaStatus hcu_la_recurrent_run(const HcuLaRecurrentParams* params, hipStream_t stream);

void        hcu_la_super_decode_params_init(HcuLaSuperDecodeParams* params);
HcuLaStatus hcu_la_super_decode_validate(const HcuLaSuperDecodeParams* params);
HcuLaStatus hcu_la_super_decode_run(const HcuLaSuperDecodeParams* params, hipStream_t stream);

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
                hipStream_t stream);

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
                hipStream_t stream);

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
                hipStream_t stream);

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
                hipStream_t stream);

int         hcu_la_prepare_varlen_chunk_offsets(
                const int64_t* host_cu_seqlens,
                int num_sequences,
                int num_tokens,
                int chunk_size,
                int64_t* host_chunk_offsets_out,
                int* total_chunks_out);

void        hcu_la_release_caches(void);
const char* hcu_la_status_string(int status);
const char* hcu_la_variant_string(int variant);

#ifdef __cplusplus
}  /* extern "C" */
static_assert(sizeof(HcuLaTopology) == 112, "HcuLaTopology C ABI size must remain 112 bytes");
static_assert(sizeof(HcuLaGateFusion) == 80, "HcuLaGateFusion C ABI size must remain 80 bytes");
static_assert(sizeof(HcuLaFwdParams) == 344, "HcuLaFwdParams C ABI size must remain 344 bytes");
static_assert(sizeof(HcuLaBwdParams) == 424, "HcuLaBwdParams C ABI size must remain 424 bytes");
static_assert(sizeof(HcuLaRecurrentParams) == 288, "HcuLaRecurrentParams C ABI size must remain 288 bytes");
static_assert(sizeof(HcuLaSuperDecodeParams) == 280, "HcuLaSuperDecodeParams C ABI size must remain 280 bytes");
#endif
