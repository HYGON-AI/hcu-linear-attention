// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stddef.h>
#include <stdint.h>
#ifndef __cplusplus
#include <stdbool.h>
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_NVIDIA__) || defined(__HIPCC__)
#include <hip/hip_runtime_api.h>
#else
typedef struct ihipStream_t* hipStream_t;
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

// Operator dtype contract:
// All `void*` activation/gradient tensors (`q, k, v, o, a, h, dout, dq, dk, dv`) in this C API
// are specialized for IEEE BF16; `raw_g`, `beta`, `g`, `dg`, `dbeta`, and recurrent states
// (`initial_state`, `ht`, `dht`, `dh0`, `cp_h0`) are IEEE FP32 by default (FP16 Q/K/V is out of scope).
// `flash_qla_fwd_paged` and `flash_qla_decode_paged` additionally support native IEEE BF16 recurrent
// state pools via `FLASH_QLA_FWD_STATE_FLAG_INIT_BF16` / `FLASH_QLA_FWD_STATE_FLAG_HT_BF16` and
// `FlashQlaDecodePagedParams::state_is_bf16`.
//
// Legacy C32 forward parameters (ABI-frozen):
// - `q_ptr`, `k_ptr`: BF16 `[B, T, Hq, 128]` (`B=1` when `is_varlen != 0`).
// - `v_ptr`, `o_ptr`: BF16 `[B, T, Hv, 128]`.
// - `a_ptr`: Optional BF16 `[B, T, Hv, 32]` (`a_ptr` and `g_ptr` must be both non-null or both null).
// - `h_ptr`: Optional BF16 `[total_chunks, Hv, 128, 128]` (`[V, K]` if `state_v_first != 0` else `[K, V]`).
// - `initial_state_ptr`, `ht_ptr`: Optional FP32 `[num_sequences, Hv, 128, 128]`; `ht_ptr` may equal
//   `initial_state_ptr` for exact in-place state update, while partial overlaps are rejected.
// - `scale`: Literal attention scale (`flash_qla_fwd_params_init` sets `1.0f`; `0.0f` means literal zero).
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

// Optional checkpoint tensors produced by the matching `flash_qla_fwd` call:
// - `saved_a_ptr`: BF16 `[B, T, Hv, 32]` lower-triangular inverse A = (I + strictLower(diag(beta) K K^T))^{-1}
//                  (excludes log-decay exp; must be 64-byte aligned for fast32 reuse).
// - `saved_g_ptr`: FP32 `[B, T, Hv]` chunk-local prefix sum of natural-log decay `raw_g`
//                  (must be 8-byte aligned for fast32 reuse).
// - `saved_h_ptr`: Optional BF16 `[total_chunks, Hv, 128, 128]` pre-chunk state `H_before`,
//                  whose [K, V] vs [V, K] layout MUST match `params->state_v_first`
//                  (must be 64-byte aligned for zero-copy K-major fast32 reuse).
// Valid pointer combinations:
//   (1) All null (`a == g == h == nullptr`): full recompute.
//   (2) A+g-only (`a != nullptr && g != nullptr && h == nullptr`): skips AG via QK-only fast32
//       and runs `prepare_h` (recommended for V-major to avoid holding external H).
//   (3) Full (`a != nullptr && g != nullptr && h != nullptr`): zero-copy K-major (`state_v_first == 0`,
//       all dense B>=1, varlen, and Auto-CP shapes) skips AG, forward H seeding, and `prepare_h`;
//       V-major (`state_v_first == 1`) uses A+g reuse without duplicating H.
typedef struct FlashQlaBwdCkpt {
    const void* saved_h_ptr;
    const void* saved_a_ptr;
    const float* saved_g_ptr;
} FlashQlaBwdCkpt;

// Single-token (`T=1`) recurrent GDN decode parameters.
// Aliasing contract: `new_state_ptr` MUST either equal `state_ptr` (in-place update) or point to
// a completely disjoint `[B, Hv, 128, 128]` FP32 buffer; partially overlapping ranges are rejected.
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

// Extended BF16-specialized forward parameters providing official `flashQLA` BF16 feature parity
// while keeping `FlashQlaFwdParams` ABI-frozen:
// - `base.scale`: `flash_qla_fwd_ex_params_init` sets `0.0f`, which resolves to official `flashQLA`'s
//   `1 / sqrt(128)` default in `flash_qla_fwd_ex` (legacy `flash_qla_fwd` keeps `0.0f` literal).
// - `use_qk_l2norm`: when non-zero, normalizes `q` and `k` along `D=128` (`rstd = rsqrt(sum(x^2) + l2norm_eps)`,
//   honoring explicit `l2norm_eps == 0.0f`) using workspace scratch without mutating caller `q_ptr`/`k_ptr`.
// - `cp_h0_ptr` / `cp_h0_bytes`: optional lightweight Auto-CP segment-initial-state cache
//   (`enable_fwd_cp_cache` equivalent: `[num_segments, Hv, 128, 128]` FP32, queried via
//   `flash_qla_cp_cache_bytes`). ~170x smaller than full per-chunk `saved_h` at 32K context.
typedef struct FlashQlaFwdExParams {
    FlashQlaFwdParams base;
    int use_qk_l2norm;
    float l2norm_eps;
    float* cp_h0_ptr;
    size_t cp_h0_bytes;
} FlashQlaFwdExParams;

// Bitmask flags for `FlashQlaFwdPagedParams::paged_state_flags`:
#define FLASH_QLA_FWD_STATE_FLAG_PAGED_INIT 1
#define FLASH_QLA_FWD_STATE_FLAG_PAGED_HT   2
#define FLASH_QLA_FWD_STATE_FLAG_INIT_BF16  4
#define FLASH_QLA_FWD_STATE_FLAG_HT_BF16    8
#define FLASH_QLA_FWD_STATE_FLAG_VARLEN_UNIFORM_CHUNKS 16

// Extended BF16-specialized forward parameters adding native paged and/or BF16 state pool R/W.
// Keeps `FlashQlaFwdParams` and `FlashQlaFwdExParams` ABI-frozen.
// - `state_indices_ptr`: Optional `[num_sequences]` int32 (`state_indices_is_i32 != 0`) or int64 (`0`)
//   slot map. Null maps sequence `s -> slot s`; negative `slot_idx < 0` (or `>= num_state_slots`
//   when `num_state_slots > 0`) treats `initial_state` as 0 and skips storing `ht`.
// - `paged_state_flags`: Bitmask controlling paged indexing and state element dtype:
//     - bits 0..1 == `0` (auto): any non-null `initial_state_ptr` / `ht_ptr` uses paged addressing
//       whenever `state_indices_ptr != NULL` or `state_slot_stride_elems > 0` or `num_state_slots > 0`.
//     - bit 0 (`FLASH_QLA_FWD_STATE_FLAG_PAGED_INIT = 1`): `initial_state_ptr` is paged.
//     - bit 1 (`FLASH_QLA_FWD_STATE_FLAG_PAGED_HT   = 2`): `ht_ptr` is paged.
//     - bit 2 (`FLASH_QLA_FWD_STATE_FLAG_INIT_BF16  = 4`): `initial_state_ptr` stores IEEE BF16 (2 B/elem).
//     - bit 3 (`FLASH_QLA_FWD_STATE_FLAG_HT_BF16    = 8`): `ht_ptr` stores IEEE BF16 (2 B/elem).
//   Note: distinct active (non-negative) sequences MUST map to distinct slots when writing `ht` in-place,
//   and in-place (`ht_ptr == initial_state_ptr`) requires matching FP32/BF16 dtype bits.
// - `state_slot_stride_elems`: Elements between consecutive state slots (`0` -> `Hv * 16384`;
//   `>0` must be `>= Hv * 16384` and even; multiples of 4 enable vectorized Fast32 loads/stores).
typedef struct FlashQlaFwdPagedParams {
    FlashQlaFwdExParams base;
    const void* state_indices_ptr;
    int state_indices_is_i32;
    int paged_state_flags;
    int64_t state_slot_stride_elems;
    int64_t num_state_slots;
} FlashQlaFwdPagedParams;

// Extended BF16-specialized backward parameters providing official `flashQLA` BF16 feature parity
// while keeping `FlashQlaBwdParams` (200 B) ABI-frozen:
// - `base.scale`: `flash_qla_bwd_ex_params_init` sets `0.0f`, resolving to `1 / sqrt(128)` in `flash_qla_bwd_ex`.
// - `use_qk_l2norm`: when non-zero, applies exact forward Q/K L2 normalization (`l2norm_eps >= 0.0f`) and
//   backpropagates through the L2-norm VJP `dx = (dy - y * sum(dy * y)) * rstd` into `dq_ptr` and `dk_ptr`.
// - `cp_h0_ptr` / `cp_h0_bytes`: optional cached Auto-CP segment initial states from `flash_qla_fwd_ex`;
//   skips forward CP seeding (`dht_only`) and omits `corrected_segment_h0` from BWD workspace.
typedef struct FlashQlaBwdExParams {
    FlashQlaBwdParams base;
    FlashQlaBwdCkpt ckpt;
    int use_qk_l2norm;
    float l2norm_eps;
    const float* cp_h0_ptr;
    size_t cp_h0_bytes;
} FlashQlaBwdExParams;

// Extended BF16-specialized T=1 recurrent decode parameters supporting fused zero-LDS in-register
// Q/K L2 normalization (`base.scale == 0.0f` resolves to `1 / sqrt(128)` in `flash_qla_decode_ex`).
typedef struct FlashQlaDecodeExParams {
    FlashQlaDecodeParams base;
    int use_qk_l2norm;
    float l2norm_eps;
} FlashQlaDecodeExParams;

// Paged-state, fused-gating, and strided-QKV T=1 recurrent decode parameters.
// Keeps `FlashQlaDecodeParams`, `FlashQlaDecodeExParams`, and `FlashQlaDecodePagedParams` (208 B) ABI-frozen.
// - `state_indices_ptr`: Optional `[B]` int32 (`state_indices_is_i32 != 0`) or int64 (`0`) slot map.
//   Null maps batch `b -> slot b`; negative `slot_idx < 0` (or `>= num_state_slots` when
//   `num_state_slots > 0`) skips state read/write and outputs zero BF16 `o`.
// - `state_is_bf16`: `0` -> FP32 state (`state_ptr`/`new_state_ptr`), `1` -> IEEE BF16 state (2 B/elem).
//   Occupies the existing 4-byte alignment slot before `state_slot_stride_elems` (0-initialized by init).
// - `state_slot_stride_elems`: Elements between consecutive state slots (`0` -> `Hv * 16384`;
//   `>0` must be `>= Hv * 16384` and even).
// - `fuse_gating`: When non-zero, ignores `base.base.raw_g_ptr`/`beta_ptr` and computes
//   `raw_g`/`beta` from `a_ptr`, `b_ptr`, `a_log_ptr`, and `dt_bias_ptr`.
// - `q_row_stride_elems`, `k_row_stride_elems`, `v_row_stride_elems`: Stride in BF16 elements
//   between batch rows (`0` -> default `Hq * 128` or `Hv * 128`; `>0` must be >= default and even).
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

void flash_qla_fwd_params_init(FlashQlaFwdParams* params);
int flash_qla_fwd_validate(const FlashQlaFwdParams* params);
size_t flash_qla_fwd_workspace_bytes(const FlashQlaFwdParams* params);
int flash_qla_fwd_bind_workspace(FlashQlaFwdParams* params, void* workspace, size_t workspace_bytes);
int flash_qla_fwd(const FlashQlaFwdParams* params, hipStream_t stream);

void flash_qla_bwd_params_init(FlashQlaBwdParams* params);
int flash_qla_bwd_validate(const FlashQlaBwdParams* params);
size_t flash_qla_bwd_workspace_bytes(const FlashQlaBwdParams* params);
int flash_qla_bwd_bind_workspace(FlashQlaBwdParams* params, void* workspace, size_t workspace_bytes);
int flash_qla_bwd(const FlashQlaBwdParams* params, hipStream_t stream);
size_t flash_qla_bwd_workspace_bytes_with_ckpt(const FlashQlaBwdParams* params, const FlashQlaBwdCkpt* ckpt);
int flash_qla_bwd_bind_workspace_with_ckpt(
    FlashQlaBwdParams* params, const FlashQlaBwdCkpt* ckpt, void* workspace, size_t workspace_bytes);
int flash_qla_bwd_validate_ckpt(const FlashQlaBwdParams* params, const FlashQlaBwdCkpt* ckpt);
int flash_qla_bwd_with_ckpt(const FlashQlaBwdParams* params, const FlashQlaBwdCkpt* ckpt, hipStream_t stream);

void flash_qla_decode_params_init(FlashQlaDecodeParams* params);
int flash_qla_decode_validate(const FlashQlaDecodeParams* params);
int flash_qla_decode(const FlashQlaDecodeParams* params, hipStream_t stream);

int flash_qla_qk_l2norm_fwd(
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

int flash_qla_qk_l2norm_bwd(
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

// Derives 32-token chunk prefix offsets (`host_chunk_offsets_out` of length `num_sequences + 1`,
// optional if null) and `*total_chunks_out` from host `cu_seqlens` (`0 <= cu[0] < ... < cu[S] <= num_tokens`),
// matching official `flashQLA`'s `prepare_chunk_offsets(cu_seqlens, 32)`.
int flash_qla_prepare_varlen_chunk_offsets(
    const int64_t* host_cu_seqlens,
    int num_sequences,
    int num_tokens,
    int64_t* host_chunk_offsets_out,
    int* total_chunks_out);

size_t flash_qla_cp_cache_bytes(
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

void flash_qla_fwd_ex_params_init(FlashQlaFwdExParams* params);
size_t flash_qla_fwd_ex_workspace_bytes(const FlashQlaFwdExParams* params);
int flash_qla_fwd_ex_bind_workspace(FlashQlaFwdExParams* params, void* workspace, size_t workspace_bytes);
int flash_qla_fwd_ex_validate(const FlashQlaFwdExParams* params);
int flash_qla_fwd_ex(const FlashQlaFwdExParams* params, hipStream_t stream);

void flash_qla_fwd_paged_params_init(FlashQlaFwdPagedParams* params);
size_t flash_qla_fwd_paged_workspace_bytes(const FlashQlaFwdPagedParams* params);
int flash_qla_fwd_paged_bind_workspace(FlashQlaFwdPagedParams* params, void* workspace, size_t workspace_bytes);
int flash_qla_fwd_paged_validate(const FlashQlaFwdPagedParams* params);
int flash_qla_fwd_paged(const FlashQlaFwdPagedParams* params, hipStream_t stream);
int flash_qla_fwd_paged_auto(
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

// Zero-copy strided-QKV extension of `flash_qla_fwd_paged_auto`: accepts strided BF16 token rows
// (e.g. direct views into post-conv `mixed_qkv [T, 8192]` without `fused_qkv_split_gdn_prefill`).
// `*_row_stride_elems == 0` falls back to contiguous `Hq * 128` / `Hv * 128`; non-zero values
// must be >= default and multiples of 8 (16-byte aligned rows/pointers).
int flash_qla_fwd_paged_auto_strided(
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

// Fused per-head RMSNormGated (y = RMSNorm(x, w, eps) * SiLU(z)) on BF16 [M, Hv, 128].
int flash_qla_rmsnorm_gated_bf16(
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

// Fused per-head RMSNormGated + per-token dynamic FP8 quantization (`e4m3fn` or `e4m3fnuz`).
int flash_qla_rmsnorm_gated_quant_fp8(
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

void flash_qla_bwd_ex_params_init(FlashQlaBwdExParams* params);
size_t flash_qla_bwd_ex_workspace_bytes(const FlashQlaBwdExParams* params);
int flash_qla_bwd_ex_bind_workspace(FlashQlaBwdExParams* params, void* workspace, size_t workspace_bytes);
int flash_qla_bwd_ex_validate(const FlashQlaBwdExParams* params);
int flash_qla_bwd_ex(const FlashQlaBwdExParams* params, hipStream_t stream);

void flash_qla_decode_ex_params_init(FlashQlaDecodeExParams* params);
int flash_qla_decode_ex_validate(const FlashQlaDecodeExParams* params);
int flash_qla_decode_ex(const FlashQlaDecodeExParams* params, hipStream_t stream);

void flash_qla_decode_paged_params_init(FlashQlaDecodePagedParams* params);
int flash_qla_decode_paged_validate(const FlashQlaDecodePagedParams* params);
int flash_qla_decode_paged(const FlashQlaDecodePagedParams* params, hipStream_t stream);

// Flags for FlashQlaSuperDecodeParams::flags (4-in-1 fused decode:
// strided qkvzba split + causal_conv1d_update + GDN paged decode + RMSNormGated).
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

void flash_qla_super_decode_params_init(FlashQlaSuperDecodeParams* params);
int flash_qla_super_decode_validate(const FlashQlaSuperDecodeParams* params);
int flash_qla_super_decode(const FlashQlaSuperDecodeParams* params, hipStream_t stream);

void flash_qla_release_caches(void);
const char* flash_qla_status_string(int status);

#ifdef __cplusplus
}  // extern "C"
static_assert(sizeof(FlashQlaBwdParams) == 200, "FlashQlaBwdParams C ABI size must remain 200 bytes");
static_assert(sizeof(FlashQlaFwdExParams) == 192, "FlashQlaFwdExParams C ABI size must remain 192 bytes");
static_assert(sizeof(FlashQlaFwdPagedParams) == 224, "FlashQlaFwdPagedParams C ABI size must remain 224 bytes");
static_assert(sizeof(FlashQlaDecodeParams) == 88, "FlashQlaDecodeParams C ABI size must remain 88 bytes");
static_assert(sizeof(FlashQlaDecodeExParams) == 96, "FlashQlaDecodeExParams C ABI size must remain 96 bytes");
static_assert(sizeof(FlashQlaDecodePagedParams) == 208, "FlashQlaDecodePagedParams C ABI size must be 208 bytes");
static_assert(offsetof(FlashQlaDecodePagedParams, state_slot_stride_elems) == 112,
              "FlashQlaDecodePagedParams::state_slot_stride_elems offset must remain 112");
static_assert(sizeof(FlashQlaSuperDecodeParams) == 272, "FlashQlaSuperDecodeParams C ABI size must remain 272 bytes");
#endif
