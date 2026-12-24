// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Shared KDA (Kimi Delta Attention, C=32, K=128, V=128) host/device contract
// for gfx936 and gfx938.
//
// Provides shared contracts across the 3 KDA kernel modules:
//   - csrc/ops/kda/gfx936-gfx938/kda_fwd_gfx938.{h,cpp}
//   - csrc/ops/kda/gfx936-gfx938/kda_bwd_gfx938.{h,cpp}
//   - csrc/ops/kda/gfx936-gfx938/kda_infer_gfx938.{h,cpp}
//
// Architecture envelope:
//   - wave64, 4 SIMDs/CU, 64 KiB LDS/CU (512 B SPI granule), <= 32 KiB LDS/CTA
//     (<= 21.3 KiB/CTA for 3-CTA/CU residency; 0 B LDS on DECODE/TARGET_VERIFY),
//     768 VGPRs/SIMD (-mllvm -support-768-vgprs=true), 1024 SGPRs/SIMD, 0 spills,
//     0 private scratch, hot .text <= 32 KiB.
//   - Zero unsupported ISA (no s_abarrier*, s_ebarrier*, s_set_vgpr_size, bps, 32x32 MMAC).
//   - Strict gfx936 vs gfx938 split via `#if defined(__gfx938__)`.

#pragma once

#include "hcu_la_c_api.h"

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#include "ops/gdn/gfx936-gfx938/primitives_gfx938.h"
#endif

namespace hcu_la::ops::kda::gfx938 {

// ============================================================================
// Exact KDA Math & Layout Constants (C=32, K=128, V=128)
// ============================================================================
inline constexpr int kChunkSize = HCU_LA_CHUNK_SIZE;  // 32
inline constexpr int kHeadDimK = 128;
inline constexpr int kHeadDimV = 128;
inline constexpr int kStateElems = kHeadDimK * kHeadDimV;  // 16384
inline constexpr float kInvSqrt128 = 0.08838834764831845F;  // 1 / sqrt(128)
inline constexpr float kLog2E = 1.4426950408889634F;
inline constexpr float kLn2 = 0.6931471805599453F;
inline constexpr std::size_t kAlignBytes = 256u;

// Matches kda_bwd C32Tape exact byte budget (56 KiB per 32-token chunk per vhead):
//   - 32 KiB: H_before BF16 [128, 128] (reusable in-place after consumption for
//             GQA FP32 dQ_partial [32, 128] (16 KiB) + dK_partial [32, 128] (16 KiB))
//   - 24 KiB: U/W/Kg/Aqk/Akk/chunk-meta scratch (e.g. W 8 KiB + U 8 KiB + Aqk 2 KiB + Akk 2 KiB + aux 4 KiB)
inline constexpr std::size_t kKdaBwdTapeBytesPerChunkHead = 57344u;

inline constexpr std::size_t align_up(std::size_t x, std::size_t align = kAlignBytes) noexcept {
    const std::size_t rem = x % align;
    return rem == 0u ? x : (x + (align - rem));
}

inline constexpr float resolve_kda_scale(float scale, std::uint32_t flags) noexcept {
    if ((flags & HCU_LA_FLAG_LITERAL_ZERO_SCALE) == 0u && scale == 0.0f) {
        return kInvSqrt128;
    }
    return scale;
}

inline int resolve_kda_total_chunks(const HcuLaTopology& t) noexcept {
    if (t.total_chunks > 0) {
        return t.total_chunks;
    }
    if (t.num_tokens <= 0) {
        return 0;
    }
    if (t.is_varlen == 0) {
        if (t.batch_size <= 0) return 0;
        const int per_seq = t.num_tokens / t.batch_size;
        return t.batch_size * ((per_seq + kChunkSize - 1) / kChunkSize);
    }
    if (t.host_cu_seqlens != nullptr && t.num_sequences > 0) {
        int acc = 0;
        for (int s = 0; s < t.num_sequences; ++s) {
            const std::int64_t len = t.host_cu_seqlens[s + 1] - t.host_cu_seqlens[s];
            if (len < 0) return 0;
            if (len > 0) {
                acc += static_cast<int>((len + kChunkSize - 1) / kChunkSize);
            }
        }
        return acc;
    }
    return (t.num_tokens + kChunkSize - 1) / kChunkSize + t.num_sequences;
}

inline bool kda_fwd_needs_g_prep(const HcuLaFwdParams* p) noexcept {
    if (p == nullptr) return false;
    const bool fuse_raw = (p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u;
    const bool safe_gate = (p->flags & HCU_LA_FLAG_SAFE_GATE) != 0u && p->fusion.lower_bound < 0.0f;
    return fuse_raw || safe_gate;
}

inline bool kda_fwd_needs_beta_prep(const HcuLaFwdParams* p) noexcept {
    if (p == nullptr) return false;
    const bool fuse_beta = (p->flags & HCU_LA_FLAG_FUSE_BETA_SIGMOID) != 0u;
    const bool neg_eig = (p->flags & HCU_LA_FLAG_ALLOW_NEG_EIGVAL) != 0u;
    const bool fp32_beta = (p->fusion.gating_input_is_fp32 != 0);
    return fuse_beta || neg_eig || fp32_beta;
}

// ============================================================================
// Workspace Layouts (Unified KdaWorkspaceLayout + FWD/BWD Planners)
// ============================================================================
struct KdaWorkspaceLayout {
    std::size_t total_bytes = 0u;

    // Optional Q/K L2Norm staging (FWD & BWD when HCU_LA_FLAG_USE_QK_L2NORM)
    std::size_t q_norm_off = 0u;
    std::size_t q_norm_bytes = 0u;
    std::size_t k_norm_off = 0u;
    std::size_t k_norm_bytes = 0u;
    std::size_t q_rstd_off = 0u;    // BWD only (FP32 [T, Hq])
    std::size_t q_rstd_bytes = 0u;
    std::size_t k_rstd_off = 0u;    // BWD only (FP32 [T, Hq])
    std::size_t k_rstd_bytes = 0u;

    // Optional transient chunk-local log2 cumsum g_cum (FP32 [T, Hv, 128])
    // when FUSE_RAW_GATE or SAFE_GATE requires materialization
    std::size_t g_cum_off = 0u;
    std::size_t g_cum_bytes = 0u;

    // Optional prepared beta buffer (FP32 [T, Hv]) when beta fusion / FP32 input is active
    std::size_t beta_prep_off = 0u;
    std::size_t beta_prep_bytes = 0u;

    // Optional device-derived varlen chunk_offsets (int64[S+1]) & LPT doc_order (int32[S])
    std::size_t chunk_offsets_off = 0u;
    std::size_t chunk_offsets_bytes = 0u;
    std::size_t doc_order_off = 0u;
    std::size_t doc_order_bytes = 0u;

    // BWD C32Tape (57,344 B per (chunk, hv), aligned to 256 B)
    std::size_t bwd_tape_off = 0u;
    std::size_t bwd_tape_bytes = 0u;

    template <typename T>
    T* slice_ptr(void* base, std::size_t off, std::size_t bytes) const noexcept {
        if (base == nullptr || bytes == 0u) return nullptr;
        return reinterpret_cast<T*>(static_cast<std::uint8_t*>(base) + off);
    }
};

using KdaFwdWorkspaceLayout = KdaWorkspaceLayout;
using KdaBwdWorkspaceLayout = KdaWorkspaceLayout;

// Dense flags==0 KDA FWD requires strictly 0 B workspace (host ABI + VRAM ledger invariant).
inline KdaWorkspaceLayout plan_kda_fwd_workspace(const HcuLaFwdParams* p) noexcept {
    KdaWorkspaceLayout ws{};
    if (p == nullptr || p->topo.num_tokens <= 0) {
        return ws;
    }
    const HcuLaTopology& t = p->topo;
    const auto tok = static_cast<std::size_t>(t.num_tokens);
    const auto hq = static_cast<std::size_t>(t.num_query_heads);
    const auto hv = static_cast<std::size_t>(t.num_value_heads);
    std::size_t cur = 0u;

    if ((p->flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) {
        ws.q_norm_off = cur;
        ws.q_norm_bytes = align_up(tok * hq * static_cast<std::size_t>(kHeadDimK) * 2u);
        cur += ws.q_norm_bytes;
        ws.k_norm_off = cur;
        ws.k_norm_bytes = align_up(tok * hq * static_cast<std::size_t>(kHeadDimK) * 2u);
        cur += ws.k_norm_bytes;
    }
    if (kda_fwd_needs_g_prep(p)) {
        ws.g_cum_off = cur;
        ws.g_cum_bytes = align_up(tok * hv * static_cast<std::size_t>(kHeadDimK) * sizeof(float));
        cur += ws.g_cum_bytes;
    }
    if (kda_fwd_needs_beta_prep(p)) {
        ws.beta_prep_off = cur;
        ws.beta_prep_bytes = align_up(tok * hv * sizeof(float));
        cur += ws.beta_prep_bytes;
    }
    if (t.is_varlen != 0 && t.num_sequences > 0) {
        if (t.d_chunk_offsets == nullptr) {
            ws.chunk_offsets_off = cur;
            ws.chunk_offsets_bytes = align_up(static_cast<std::size_t>(t.num_sequences + 1) * sizeof(std::int64_t));
            cur += ws.chunk_offsets_bytes;
        }
        if (t.num_sequences >= 2) {
            ws.doc_order_off = cur;
            ws.doc_order_bytes = align_up(static_cast<std::size_t>(t.num_sequences) * sizeof(std::int32_t));
            cur += ws.doc_order_bytes;
        }
    }
    ws.total_bytes = cur;
    return ws;
}

// Dense flags==0 KDA BWD requires strictly chunks * Hv * 57,344 B (host ABI + VRAM ledger invariant).
inline KdaWorkspaceLayout plan_kda_bwd_workspace(const HcuLaBwdParams* p) noexcept {
    KdaWorkspaceLayout ws{};
    if (p == nullptr || p->topo.num_tokens <= 0) {
        return ws;
    }
    const HcuLaTopology& t = p->topo;
    const auto tok = static_cast<std::size_t>(t.num_tokens);
    const auto hq = static_cast<std::size_t>(t.num_query_heads);
    const auto hv = static_cast<std::size_t>(t.num_value_heads);
    const auto chunks = static_cast<std::size_t>(resolve_kda_total_chunks(t));
    std::size_t cur = 0u;

    ws.bwd_tape_off = cur;
    ws.bwd_tape_bytes = align_up(chunks * hv * kKdaBwdTapeBytesPerChunkHead);
    cur += ws.bwd_tape_bytes;

    if ((p->flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) {
        ws.q_norm_off = cur;
        ws.q_norm_bytes = align_up(tok * hq * static_cast<std::size_t>(kHeadDimK) * 2u);
        cur += ws.q_norm_bytes;
        ws.k_norm_off = cur;
        ws.k_norm_bytes = align_up(tok * hq * static_cast<std::size_t>(kHeadDimK) * 2u);
        cur += ws.k_norm_bytes;
        ws.q_rstd_off = cur;
        ws.q_rstd_bytes = align_up(tok * hq * sizeof(float));
        cur += ws.q_rstd_bytes;
        ws.k_rstd_off = cur;
        ws.k_rstd_bytes = align_up(tok * hq * sizeof(float));
        cur += ws.k_rstd_bytes;
    }
    if ((p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) {
        ws.g_cum_off = cur;
        ws.g_cum_bytes = align_up(tok * hv * static_cast<std::size_t>(kHeadDimK) * sizeof(float));
        cur += ws.g_cum_bytes;
    }
    if (t.is_varlen != 0 && t.num_sequences > 0 && t.d_chunk_offsets == nullptr) {
        ws.chunk_offsets_off = cur;
        ws.chunk_offsets_bytes = align_up(static_cast<std::size_t>(t.num_sequences + 1) * sizeof(std::int64_t));
        cur += ws.chunk_offsets_bytes;
    }
    ws.total_bytes = cur;
    return ws;
}

// ============================================================================
// Resolved Parameter Descriptors (Passed from kda_dispatch to the 3 Modules)
// ============================================================================
struct KdaParams {
    int batch_size = 0;
    int num_tokens = 0;
    int num_sequences = 0;
    int total_chunks = 0;
    int num_query_heads = 0;
    int num_value_heads = 0;
    int gva = 1;  // num_value_heads / num_query_heads
    int is_varlen = 0;
    HcuLaCkptMode ckpt_mode = HCU_LA_CKPT_NONE_RECOMPUTE;
    std::uint32_t flags = 0u;

    float eff_scale = kInvSqrt128;
    float l2norm_eps = 1.0e-6F;
    float softplus_beta = 1.0F;
    float softplus_threshold = 20.0F;
    float lower_bound = 0.0F;
    int dt_bias_is_bf16 = 0;
    int gating_input_is_fp32 = 0;

    int cache_indices_is_i64 = 0;
    int num_xcds = 1;
    int execution_cu_limit = 0;
    std::int64_t state_slot_stride_elems = 0;
    std::int64_t num_state_slots = 0;

    bool state_v_first() const noexcept { return (flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u; }
    bool use_qk_l2norm() const noexcept { return (flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u; }
    bool fuse_raw_gate() const noexcept { return (flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u; }
    bool fuse_beta_sigmoid() const noexcept { return (flags & HCU_LA_FLAG_FUSE_BETA_SIGMOID) != 0u; }
    bool allow_neg_eigval() const noexcept { return (flags & HCU_LA_FLAG_ALLOW_NEG_EIGVAL) != 0u; }
    bool safe_gate() const noexcept { return (flags & HCU_LA_FLAG_SAFE_GATE) != 0u; }
    bool paged_init_state() const noexcept { return (flags & HCU_LA_FLAG_PAGED_INIT_STATE) != 0u; }
    bool paged_final_state() const noexcept { return (flags & HCU_LA_FLAG_PAGED_FINAL_STATE) != 0u; }
    bool init_state_bf16() const noexcept { return (flags & HCU_LA_FLAG_INIT_STATE_BF16) != 0u; }
    bool final_state_bf16() const noexcept { return (flags & HCU_LA_FLAG_FINAL_STATE_BF16) != 0u; }
    bool inter_state_bf16() const noexcept { return (flags & HCU_LA_FLAG_INTERMEDIATE_STATE_BF16) != 0u; }
    bool auto_cp() const noexcept { return (flags & HCU_LA_FLAG_AUTO_CP) != 0u; }
};

struct KdaFwdParams {
    KdaParams common{};
    KdaWorkspaceLayout ws{};
    const HcuLaFwdParams* raw = nullptr;

    // Inputs
    const void* q_ptr = nullptr;              // BF16 [T, Hq, 128]
    const void* k_ptr = nullptr;              // BF16 [T, Hq, 128]
    const void* v_ptr = nullptr;              // BF16 [T, Hv, 128]
    // Decay input semantics:
    //   - !fuse_raw_gate(): FP32 chunk-local base-2 cumsum g_cum_log2 [T, Hv, 128]
    //   - fuse_raw_gate() && a_log_ptr == nullptr: FP32 raw per-token natural-log g_nat [T, Hv, 128]
    //   - fuse_raw_gate() && a_log_ptr != nullptr: fused projection -exp(a_log)*softplus(x + dt_bias),
    //     reading x from raw_a_ptr (BF16 if !gating_input_is_fp32 else FP32) when non-null, else decay_g_ptr (FP32).
    const void* decay_g_ptr = nullptr;
    const void* beta_ptr = nullptr;           // BF16 (default) or FP32 (gating_input_is_fp32 != 0) [T, Hv]
    const void* initial_state_ptr = nullptr;  // FP32 or BF16 [S or slots, Hv, 128, 128]

    // Fused gating inputs (optional when HCU_LA_FLAG_FUSE_RAW_GATE)
    const float* a_log_ptr = nullptr;         // FP32 [Hv]
    const void* dt_bias_ptr = nullptr;        // FP32 or BF16 [Hv, 128]
    const void* raw_a_ptr = nullptr;          // BF16 or FP32 [T, Hv, 128]
    const void* raw_b_ptr = nullptr;          // Optional BF16 or FP32 [T, Hv]

    // Varlen & paged state topology
    const std::int64_t* host_cu_seqlens = nullptr;
    const std::int64_t* d_cu_seqlens = nullptr;
    const std::int64_t* d_chunk_offsets = nullptr;
    const void* d_cache_indices = nullptr;
    const std::uint8_t* d_has_initial_state = nullptr;

    // Outputs
    void* o_ptr = nullptr;                    // BF16 [T, Hv, 128]
    void* final_state_ptr = nullptr;          // Optional FP32 or BF16 [S or slots, Hv, 128, 128]
    void* saved_factor0_ptr = nullptr;        // Optional BF16 Aqk [T, Hv, 32]
    void* saved_factor1_ptr = nullptr;        // Optional BF16 Akk [T, Hv, 32]
    void* saved_h_ptr = nullptr;              // Optional BF16 H_before [total_chunks, Hv, 128, 128]
    float* cp_h0_ptr = nullptr;               // Optional Auto-CP segment H0 cache
    std::size_t cp_h0_bytes = 0u;

    // Caller-owned workspace
    void* workspace_ptr = nullptr;
    std::size_t workspace_bytes = 0u;
};

struct KdaBwdParams {
    KdaParams common{};
    KdaWorkspaceLayout ws{};
    const HcuLaBwdParams* raw = nullptr;
    int dqkv_is_fp32 = 1;  // 1: FP32 dq/dk (KDA default), 0: BF16 dq/dk; dv is always BF16

    // Inputs
    const void* q_ptr = nullptr;
    const void* k_ptr = nullptr;
    const void* v_ptr = nullptr;
    // Decay input semantics (matches FWD):
    //   - !fuse_raw_gate(): FP32 chunk-local base-2 cumsum g_cum_log2 [T, Hv, 128]
    //   - fuse_raw_gate() && a_log_ptr == nullptr: FP32 raw per-token natural-log g_nat [T, Hv, 128]
    //   - fuse_raw_gate() && a_log_ptr != nullptr: fused projection from raw_a_ptr (if non-null) else decay_g_ptr.
    const void* decay_g_ptr = nullptr;
    const void* beta_ptr = nullptr;           // BF16 (default) or FP32 (gating_input_is_fp32 != 0)
    const void* dout_ptr = nullptr;           // BF16 [T, Hv, 128]
    const void* initial_state_ptr = nullptr;  // Optional FP32 or BF16 [S, Hv, 128, 128]
    const float* dht_ptr = nullptr;           // Optional FP32 [S, Hv, 128, 128]

    // Optional fused gating inputs
    const float* a_log_ptr = nullptr;
    const void* dt_bias_ptr = nullptr;
    const void* raw_a_ptr = nullptr;
    const void* raw_b_ptr = nullptr;

    // Varlen topology
    const std::int64_t* host_cu_seqlens = nullptr;
    const std::int64_t* d_cu_seqlens = nullptr;
    const std::int64_t* d_chunk_offsets = nullptr;

    // Saved checkpoints (per ckpt_mode)
    const void* saved_factor0_ptr = nullptr;  // Optional BF16 Aqk [T, Hv, 32]
    const void* saved_factor1_ptr = nullptr;  // Optional BF16 Akk [T, Hv, 32]
    const void* saved_h_ptr = nullptr;        // Optional BF16 H_before [total_chunks, Hv, 128, 128]
    const float* cp_h0_ptr = nullptr;
    std::size_t cp_h0_bytes = 0u;

    // Outputs
    void* dq_ptr = nullptr;                   // FP32 (dqkv_is_fp32!=0) or BF16 [T, Hq, 128]
    void* dk_ptr = nullptr;                   // FP32 (dqkv_is_fp32!=0) or BF16 [T, Hq, 128]
    void* dv_ptr = nullptr;                   // BF16 [T, Hv, 128]
    float* dg_ptr = nullptr;                  // FP32 dL/d(g_nat) [T, Hv, 128]
    float* dbeta_ptr = nullptr;               // FP32 [T, Hv]
    float* dh0_ptr = nullptr;                 // Optional FP32 [S, Hv, 128, 128]

    // Caller-owned workspace
    void* workspace_ptr = nullptr;
    std::size_t workspace_bytes = 0u;
};

struct KdaRecurrentParams {
    KdaParams common{};
    const HcuLaRecurrentParams* raw = nullptr;

    int query_tokens_per_seq = 1;             // 1: DECODE, 2..16: TARGET_VERIFY
    int commit_final_to_pool = 1;

    // Resolved token-row strides in BF16 elements (always >= H * 128)
    std::int64_t q_row_stride_elems = 0;
    std::int64_t k_row_stride_elems = 0;
    std::int64_t v_row_stride_elems = 0;

    // Paged pool & EAGLE tree addressing
    const void* d_cache_indices = nullptr;          // int32 or int64 [B], -1 sentinel skips R/W & zeroes O
    const void* d_write_cache_indices = nullptr;    // Optional separate write slots
    const std::uint8_t* d_has_initial_state = nullptr;
    const std::int32_t* d_parent_token_idx = nullptr;  // Optional [B, Tq] EAGLE tree parent

    // Inputs
    const void* q_ptr = nullptr;
    const void* k_ptr = nullptr;
    const void* v_ptr = nullptr;
    const void* decay_g_ptr = nullptr;        // FP32 natural-log g [B, Tq, Hv, 128]
    const void* beta_ptr = nullptr;           // BF16 (default) or FP32 [B, Tq, Hv]
    const float* a_log_ptr = nullptr;
    const void* dt_bias_ptr = nullptr;
    const void* raw_a_ptr = nullptr;
    const void* raw_b_ptr = nullptr;
    const void* state_in_ptr = nullptr;

    // Outputs
    void* o_ptr = nullptr;                    // BF16 [B, Tq, Hv, 128]
    void* state_out_ptr = nullptr;            // Optional FP32 or BF16 pool
    void* intermediate_states_out_ptr = nullptr;  // Optional [B, Tq, Hv, 128, 128] FP32 or BF16
};

// ============================================================================
// Module Entrypoints
// ============================================================================
std::size_t kda_fwd_workspace_bytes(const HcuLaFwdParams* params) noexcept;
std::size_t kda_fwd_cp_cache_bytes(const HcuLaFwdParams* params) noexcept;
HcuLaStatus launch_kda_fwd(const KdaFwdParams& params, hipStream_t stream);

std::size_t kda_bwd_workspace_bytes(const HcuLaBwdParams* params) noexcept;
HcuLaStatus launch_kda_bwd(const KdaBwdParams& params, hipStream_t stream);

HcuLaStatus launch_kda_recurrent(const KdaRecurrentParams& params, hipStream_t stream);

// ============================================================================
// Shared Device Primitives & Math Helpers (reusing GDN gfx936/gfx938 primitives)
// ============================================================================
#if defined(__HIPCC__)
namespace dev {

namespace prim = ::flashqla::gfx938::prim;

// Explicit global address_space(1) casts (guarantees 0 generic flat_* instructions).
template <typename T>
__device__ __forceinline__ const __attribute__((address_space(1))) T* as_global_const(const void* p) {
    return (const __attribute__((address_space(1))) T*)(reinterpret_cast<std::uintptr_t>(p));
}

template <typename T>
__device__ __forceinline__ __attribute__((address_space(1))) T* as_global_mut(void* p) {
    return (__attribute__((address_space(1))) T*)(reinterpret_cast<std::uintptr_t>(p));
}

// 1-instruction hardware exp2/log2 (avoids LLVM's multi-op subnormal expansion).
__device__ __forceinline__ float hw_exp2_f32(float x) {
#if defined(__gfx936__) || defined(__gfx938__)
    float out;
    asm("v_exp_f32_e32 %0, %1" : "=v"(out) : "v"(x));
    return out;
#else
    return prim::fast_exp2f(x);
#endif
}

__device__ __forceinline__ float hw_log2_f32(float x) {
#if defined(__gfx936__) || defined(__gfx938__)
    float out;
    asm("v_log_f32_e32 %0, %1" : "=v"(out) : "v"(x));
    return out;
#else
    return prim::fast_log2f(x);
#endif
}

__device__ __forceinline__ float hw_expf(float x) {
    return hw_exp2_f32(x * kLog2E);
}

__device__ __forceinline__ float kda_rcp_exact(float x) {
#pragma clang fp contract(off)
    const float r = prim::fast_rcpf(x);
    return r * fmaf(-x, r, 2.0F);
}

__device__ __forceinline__ float kda_rsqrt_exact(float x) {
#pragma clang fp contract(off)
    const float y0 = prim::fast_rsqrtf(x);
    const float y1 = fmaf(y0, fmaf(-0.5F * x, y0 * y0, 0.5F), y0);
    return (x > 1.0e-36F && x < 1.0e36F) ? y1 : y0;
}

__device__ __forceinline__ float kda_softplus_f32(
    float x, float beta, float inv_beta, float threshold) {
#pragma clang fp contract(off)
    const float bx = beta * x;
    if (bx > threshold) return x;
    return (hw_log2_f32(1.0F + hw_exp2_f32(bx * kLog2E)) * kLn2) * inv_beta;
}

__device__ __forceinline__ float kda_sigmoid_f32(float x) {
#pragma clang fp contract(off)
    const float neg_x_l2 = fminf(-x * kLog2E, 88.0F);
    return kda_rcp_exact(1.0F + hw_exp2_f32(neg_x_l2));
}

// Pure VALU bit-mask helpers (1-op v_bfi_b32, 0 EXEC divergence).
__device__ __forceinline__ std::uint32_t bfi_u32(
    std::uint32_t m, std::uint32_t t, std::uint32_t f) {
#if defined(__HIP_DEVICE_COMPILE__)
    std::uint32_t out;
    asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(out) : "v"(m), "v"(t), "v"(f));
    return out;
#else
    return (m & t) | (~m & f);
#endif
}

__device__ __forceinline__ std::uint32_t mask_gt_i32(int a, int b) {
    return static_cast<std::uint32_t>(static_cast<std::int32_t>(b - a) >> 31);
}

__device__ __forceinline__ std::uint32_t mask_eq_i32(int a, int b) {
    const std::uint32_t d = static_cast<std::uint32_t>(a ^ b);
    return ~static_cast<std::uint32_t>(static_cast<std::int32_t>(d | (0u - d)) >> 31);
}

__device__ __forceinline__ float f32_mask(std::uint32_t m, float x) {
    return __uint_as_float(m & __float_as_uint(x));
}

__device__ __forceinline__ float f32_sel(std::uint32_t m, float t, float f) {
    return __uint_as_float(bfi_u32(m, __float_as_uint(t), __float_as_uint(f)));
}

// Hardware packed FP32x2 VALU ops (2x FP32 ALU throughput on gfx936 & gfx938).
__device__ __forceinline__ prim::vec2_fp32 pk_mul_f32(prim::vec2_fp32 a, prim::vec2_fp32 b) {
#if defined(__gfx936__) || defined(__gfx938__)
    prim::vec2_fp32 out;
    asm("v_pk_mul_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
#else
    return prim::vec2_fp32{a[0] * b[0], a[1] * b[1]};
#endif
}

__device__ __forceinline__ prim::vec2_fp32 pk_add_f32(prim::vec2_fp32 a, prim::vec2_fp32 b) {
#if defined(__gfx936__) || defined(__gfx938__)
    prim::vec2_fp32 out;
    asm("v_pk_add_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
#else
    return prim::vec2_fp32{a[0] + b[0], a[1] + b[1]};
#endif
}

__device__ __forceinline__ prim::vec2_fp32 pk_fma_f32(
    prim::vec2_fp32 a, prim::vec2_fp32 b, prim::vec2_fp32 c) {
#if defined(__gfx936__) || defined(__gfx938__)
    prim::vec2_fp32 out;
    asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
#else
    return prim::vec2_fp32{fmaf(a[0], b[0], c[0]), fmaf(a[1], b[1], c[1])};
#endif
}

// Architecture-adaptive 16x16x16 BF16 MMAC (lit=1 contiguous on gfx938, jump on gfx936).
__device__ __forceinline__ prim::vec4_fp32 mmac_bf16(
    prim::vec4_bf16 a, prim::vec4_bf16 b, prim::vec4_fp32 c) {
#if defined(__gfx938__)
    return prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(a, b, c);
#else
    return prim::mmac_f32_16x16x16_bf16(a, b, c);
#endif
}

__device__ __forceinline__ int mmac_col_in_tile16(int g, int j) {
#if defined(__gfx938__)
    return g * 4 + j;
#else
    return g + j * 4;
#endif
}

// Convert MMAC C jump layout (col = g + 4*j) to contiguous (col = g*4 + k).
// 0 instructions on gfx938 (lit=1), 2-stage butterfly on gfx936.
__device__ __forceinline__ void jump_to_contig_u32x4(
    std::uint32_t u0, std::uint32_t u1, std::uint32_t u2, std::uint32_t u3,
    int r, int g,
    std::uint32_t& q0, std::uint32_t& q1, std::uint32_t& q2, std::uint32_t& q3) {
#if defined(__gfx938__)
    (void)r; (void)g;
    q0 = u0; q1 = u1; q2 = u2; q3 = u3;
#elif defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t ug = static_cast<std::uint32_t>(g);
    const std::uint32_t m0 = 0u - (ug & 1u);
    const std::uint32_t m1 = 0u - ((ug >> 1) & 1u);
    const std::uint32_t s0 = bfi_u32(m0, u0, u1);
    const std::uint32_t s1 = bfi_u32(m0, u2, u3);
    const std::uint32_t t0 = static_cast<std::uint32_t>(
        __builtin_amdgcn_ds_swizzle(static_cast<int>(s0), 0x401F));
    const std::uint32_t t1 = static_cast<std::uint32_t>(
        __builtin_amdgcn_ds_swizzle(static_cast<int>(s1), 0x401F));
    const std::uint32_t a0 = bfi_u32(m0, t0, u0);
    const std::uint32_t a1 = bfi_u32(m0, u1, t0);
    const std::uint32_t a2 = bfi_u32(m0, t1, u2);
    const std::uint32_t a3 = bfi_u32(m0, u3, t1);
    const int addr2 = (((g ^ 2) << 4) | r) << 2;
    const std::uint32_t p0 = bfi_u32(m1, a0, a2);
    const std::uint32_t p1 = bfi_u32(m1, a1, a3);
    const std::uint32_t w0 = static_cast<std::uint32_t>(
        __builtin_amdgcn_ds_bpermute(addr2, static_cast<int>(p0)));
    const std::uint32_t w1 = static_cast<std::uint32_t>(
        __builtin_amdgcn_ds_bpermute(addr2, static_cast<int>(p1)));
    q0 = bfi_u32(m1, w0, a0);
    q1 = bfi_u32(m1, w1, a1);
    q2 = bfi_u32(m1, a2, w0);
    q3 = bfi_u32(m1, a3, w1);
#else
    (void)r; (void)g;
    q0 = u0; q1 = u1; q2 = u2; q3 = u3;
#endif
}

__device__ __forceinline__ prim::vec4_fp32 mmac_to_contig_f32x4(
    prim::vec4_fp32 c, int r, int g) {
#if defined(__gfx938__)
    (void)r; (void)g;
    return c;
#else
    std::uint32_t q0, q1, q2, q3;
    jump_to_contig_u32x4(
        __float_as_uint(c[0]), __float_as_uint(c[1]),
        __float_as_uint(c[2]), __float_as_uint(c[3]),
        r, g, q0, q1, q2, q3);
    return prim::vec4_fp32{
        __uint_as_float(q0), __uint_as_float(q1),
        __uint_as_float(q2), __uint_as_float(q3)};
#endif
}

__device__ __forceinline__ prim::vec4_bf16 pack_f32x4_bf16_rne(prim::vec4_fp32 x) {
    return prim::vec4_bf16{
        prim::f32_to_bf16_fast(x[0]),
        prim::f32_to_bf16_fast(x[1]),
        prim::f32_to_bf16_fast(x[2]),
        prim::f32_to_bf16_fast(x[3])};
}

// Parallel dual-32-lane inclusive prefix sum across wave64:
//   lanes  0..31 -> inclusive prefix sum of lanes  0..31
//   lanes 32..63 -> inclusive prefix sum of lanes 32..63
__device__ __forceinline__ float scan_prefix_32(float x, int lane) {
#pragma clang fp contract(off)
#if defined(__HIP_DEVICE_COMPILE__)
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x111, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x112, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x114, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x118, 15, 15, true));
    const float r0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 15));
    const float r2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 47));
    const std::uint32_t ul = static_cast<std::uint32_t>(lane);
    const float carry = f32_sel(0u - ((ul >> 5) & 1u), r2, r0);
    return x + f32_mask(0u - ((ul >> 4) & 1u), carry);
#else
    (void)lane;
    return x;
#endif
}

// Parallel dual-32-lane inclusive reverse suffix sum across wave64:
//   lanes  0..31 -> inclusive suffix sum of lanes  0..31
//   lanes 32..63 -> inclusive suffix sum of lanes 32..63
__device__ __forceinline__ float scan_suffix_32(float x, int lane) {
#pragma clang fp contract(off)
#if defined(__HIP_DEVICE_COMPILE__)
    const int rev_lane = lane ^ 31;
    const float xr = prim::bpermute_f32(x, rev_lane);
    const float ps = scan_prefix_32(xr, lane);
    return prim::bpermute_f32(ps, rev_lane);
#else
    (void)lane;
    return x;
#endif
}

// Wave-uniform paged pool helpers (zero flat_*, safe for 64-bit GPUVM).
__device__ __forceinline__ std::int64_t load_i64_uniform(const std::int64_t* ptr, int idx) {
    const std::uint64_t raw = as_global_const<std::uint64_t>(ptr)[idx];
    return static_cast<std::int64_t>(prim::readfirstlane_u64(raw));
}

__device__ __forceinline__ std::int64_t resolve_slot_idx(
    const void* d_indices, int indices_is_i64, int seq_idx) {
    if (d_indices == nullptr) {
        return static_cast<std::int64_t>(seq_idx);
    }
    if (indices_is_i64 != 0) {
        return load_i64_uniform(static_cast<const std::int64_t*>(d_indices), seq_idx);
    }
    const std::int32_t s32 = as_global_const<std::int32_t>(d_indices)[seq_idx];
    return static_cast<std::int64_t>(prim::readfirstlane(s32));
}

__device__ __forceinline__ bool slot_is_valid(std::int64_t slot, std::int64_t num_slots) {
    if (slot < 0) return false;
    if (num_slots > 0 && slot >= num_slots) return false;
    return true;
}

__device__ __forceinline__ bool has_initial_state_for_seq(
    const std::uint8_t* d_has_init, int seq_idx) {
    if (d_has_init == nullptr) return true;
    const int v = static_cast<int>(as_global_const<std::uint8_t>(d_has_init)[seq_idx]);
    return prim::readfirstlane(v) != 0;
}

__device__ __forceinline__ bool locate_chunk_span(
    int is_varlen,
    int per_seq_tokens,
    int num_sequences,
    int total_chunks,
    const std::int64_t* d_cu_seqlens,
    const std::int64_t* d_chunk_offsets,
    int chunk_id,
    std::int64_t& tok0_out,
    int& valid_rows_out,
    int& seq_out,
    int& local_chunk_out,
    int& seq_num_chunks_out) {
    if (chunk_id < 0 || chunk_id >= total_chunks) return false;
    if (is_varlen == 0) {
        const int c_per_seq = (per_seq_tokens + kChunkSize - 1) / kChunkSize;
        const int seq = chunk_id / c_per_seq;
        const int lc = chunk_id - seq * c_per_seq;
        tok0_out = static_cast<std::int64_t>(seq) * static_cast<std::int64_t>(per_seq_tokens) +
                   static_cast<std::int64_t>(lc) * static_cast<std::int64_t>(kChunkSize);
        const int rem = per_seq_tokens - lc * kChunkSize;
        if (rem <= 0) return false;
        valid_rows_out = (rem < kChunkSize) ? rem : kChunkSize;
        seq_out = seq;
        local_chunk_out = lc;
        seq_num_chunks_out = c_per_seq;
        return true;
    }
    if (d_cu_seqlens == nullptr || d_chunk_offsets == nullptr || num_sequences <= 0) return false;
    const std::int64_t valid_total = load_i64_uniform(d_chunk_offsets, num_sequences);
    if (static_cast<std::int64_t>(chunk_id) >= valid_total) return false;
    int lo = 0;
    int hi = num_sequences - 1;
    while (lo < hi) {
        const int mid = lo + ((hi - lo + 1) >> 1);
        if (load_i64_uniform(d_chunk_offsets, mid) <= static_cast<std::int64_t>(chunk_id)) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    const std::int64_t c0 = load_i64_uniform(d_chunk_offsets, lo);
    const std::int64_t c1 = load_i64_uniform(d_chunk_offsets, lo + 1);
    if (static_cast<std::int64_t>(chunk_id) < c0 || static_cast<std::int64_t>(chunk_id) >= c1) {
        return false;
    }
    const std::int64_t t_beg = load_i64_uniform(d_cu_seqlens, lo);
    const std::int64_t t_end = load_i64_uniform(d_cu_seqlens, lo + 1);
    const int lc = static_cast<int>(static_cast<std::int64_t>(chunk_id) - c0);
    tok0_out = t_beg + static_cast<std::int64_t>(lc) * static_cast<std::int64_t>(kChunkSize);
    const std::int64_t rem = t_end - tok0_out;
    if (rem <= 0) return false;
    valid_rows_out = (rem < static_cast<std::int64_t>(kChunkSize)) ? static_cast<int>(rem) : kChunkSize;
    seq_out = lo;
    local_chunk_out = lc;
    seq_num_chunks_out = static_cast<int>(c1 - c0);
    return true;
}

}  // namespace dev
#endif  // defined(__HIPCC__)

}  // namespace hcu_la::ops::kda::gfx938
