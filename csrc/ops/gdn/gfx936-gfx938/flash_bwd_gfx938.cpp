// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// FlashQLA gfx938/gfx936 Chunk-32 Backward (BWD) implementation:
//   - Complete C API validation, workspace planning/carving, checkpoint reuse,
//     optional Q/K L2Norm VJP, varlen/dense/GQA, and Auto-CP (fwd & bwd seeding).
//   - Stage 1: `bwd_ag_qk_kk_gfx938_kernel<ComputeAG>` (4-wave, 16 KiB LDS, 4 blk/CU)
//   - Stage 2a: `bwd_cp_seed_fwd_gfx938_kernel` (4-wave BV=64, <= 26 KiB LDS, 2 blk/CU)
//   - Stage 2b: `bwd_prepare_h_gfx938_kernel` (4-wave BV=64, <= 25.5 KiB LDS, 2 blk/CU)
//   - Stage 2c: `bwd_cp_seed_dht_gfx938_kernel` (4-wave BV=64, <= 26 KiB LDS, 2 blk/CU)
//   - Stage 3: `bwd_core_8wave_gfx938_kernel` (8-wave BV=128, <= 31 KiB LDS, 2 blk/CU = 16w/CU)
//   - Stage 4: `bwd_gqa_reduce_dq_dk_gfx938_kernel` (0 LDS, deterministic fixed-order GQA sum)
//

#include "ops/gdn/gfx936-gfx938/bwd_gfx938.h"
#include "ops/gdn/gfx936-gfx938/decode_gfx938.h"
#ifndef FLASHQLA_MLS_ALIGN_BYTES
#define FLASHQLA_MLS_ALIGN_BYTES 16u
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

namespace flashqla::gfx938::bwd {
namespace {

using prim::Bf16x8;
using prim::vec2_fp32;
using prim::vec2_uint;
using prim::vec4_bf16;
using prim::vec4_fp32;
using prim::vec4_uint;

inline constexpr int kBV64 = 64;
inline constexpr int kVSplits64 = 128 / kBV64;  // 2
inline constexpr int kVSubTiles64 = kBV64 / 16; // 4

// ============================================================================
// Host Validation, Safe Arithmetic & Auto-CP Topology (exact parity with FWD)
// ============================================================================
inline bool checked_add_sz(std::size_t a, std::size_t b, std::size_t* out) {
    if (a > std::numeric_limits<std::size_t>::max() - b) return false;
    *out = a + b;
    return true;
}

inline bool checked_align256(std::size_t n, std::size_t* out) {
    if (n > std::numeric_limits<std::size_t>::max() - 255u) return false;
    *out = (n + 255u) & ~std::size_t{255u};
    return true;
}

inline std::size_t align256_unsafe(std::size_t n) {
    return (n + 255u) & ~std::size_t{255u};
}

inline bool checked_mul_bytes(
    std::initializer_list<std::size_t> factors,
    std::size_t elem_bytes,
    std::size_t* out) {
    std::size_t acc = elem_bytes;
    for (const std::size_t f : factors) {
        if (f == 0u) {
            *out = 0u;
            return true;
        }
        if (acc > std::numeric_limits<std::size_t>::max() / f) return false;
        acc *= f;
    }
    *out = acc;
    return true;
}

inline bool ranges_overlap(
    const void* a, std::size_t a_bytes,
    const void* b, std::size_t b_bytes) {
    if (!a || !b || a_bytes == 0u || b_bytes == 0u) return false;
    const std::uintptr_t a0 = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t b0 = reinterpret_cast<std::uintptr_t>(b);
    const std::uintptr_t a1 = (a0 > std::numeric_limits<std::uintptr_t>::max() - a_bytes)
        ? std::numeric_limits<std::uintptr_t>::max() : (a0 + a_bytes);
    const std::uintptr_t b1 = (b0 > std::numeric_limits<std::uintptr_t>::max() - b_bytes)
        ? std::numeric_limits<std::uintptr_t>::max() : (b0 + b_bytes);
    return (a0 < b1) && (b0 < a1);
}

inline bool is_valid_varlen_host_bounds(int num_sequences, int num_tokens, int total_chunks) {
    if (num_sequences <= 0 || num_tokens < num_sequences || total_chunks < num_sequences) {
        return false;
    }
    const std::int64_t min_tokens =
        32LL * static_cast<std::int64_t>(total_chunks) -
        31LL * static_cast<std::int64_t>(num_sequences);
    return min_tokens <= static_cast<std::int64_t>(num_tokens);
}

inline bool can_share_cp_h0_cache(int num_query_heads, int num_value_heads, int total_chunks) {
    if (num_query_heads <= 0 || num_value_heads <= 0 || total_chunks <= 0 ||
        (num_value_heads % num_query_heads) != 0 ||
        static_cast<std::int64_t>(num_value_heads) > 4LL * static_cast<std::int64_t>(num_query_heads)) {
        return false;
    }
    return (static_cast<std::uint64_t>(static_cast<unsigned>(total_chunks)) *
            static_cast<std::uint64_t>(static_cast<unsigned>(num_value_heads))) < (1ULL << 24);
}

inline bool is_valid_bwd_ckpt_struct(const FlashQlaBwdCkpt* ckpt) {
    if (ckpt == nullptr) return true;
    const bool has_h = (ckpt->saved_h_ptr != nullptr);
    const bool has_a = (ckpt->saved_a_ptr != nullptr);
    const bool has_g = (ckpt->saved_g_ptr != nullptr);
    if (!has_h && !has_a && !has_g) return true;  // all null
    if (!has_h && has_a && has_g) return true;    // A+g only
    if (has_h && has_a && has_g) return true;     // full A+g+H
    return false;
}

struct BwdCpTopology {
    bool enabled = false;
    int raw_seqs = 0;
    int seq_tokens = 0;
    int chunks_per_seq = 0;
    int split_k = 1;
    int total_tokens = 0;
    int total_chunks = 0;
    int num_segments = 0;
    std::size_t packed_word_count = 0u;
    std::size_t off_seg_cu = 0u;
    std::size_t off_seg_co = 0u;
    std::size_t off_seg_to_raw = 0u;
    std::size_t off_raw_to_seg = 0u;
    std::size_t off_raw_cu = 0u;
    std::size_t off_raw_co = 0u;
};

BwdCpTopology build_bwd_cp_topology(
    int batch_size, int num_tokens, int num_sequences, int total_chunks,
    int is_varlen, int num_query_heads, int num_value_heads,
    int persistent_blocks, int auto_cp) {
    BwdCpTopology t{};
    if (auto_cp == 0 || persistent_blocks <= 0) return t;
    if (!can_share_cp_h0_cache(num_query_heads, num_value_heads, total_chunks)) return t;

    int raw_seqs = 0;
    int seq_tokens = 0;
    if (is_varlen == 0) {
        if (batch_size <= 0 || num_sequences != batch_size ||
            num_tokens < 64 || (num_tokens & 31) != 0) {
            return t;
        }
        const int c_per_seq = num_tokens >> 5;
        if (static_cast<std::int64_t>(batch_size) * c_per_seq != total_chunks) return t;
        raw_seqs = batch_size;
        seq_tokens = num_tokens;
    } else {
        if (batch_size != 1 || num_sequences != 1 ||
            num_tokens < 64 || (num_tokens & 31) != 0 ||
            (num_tokens >> 5) != total_chunks) {
            return t;
        }
        raw_seqs = 1;
        seq_tokens = num_tokens;
    }

    const int c_per_seq = seq_tokens >> 5;
    const int k = choose_fast_cp_split_gfx938(raw_seqs, c_per_seq, num_value_heads, persistent_blocks);
    if (k < 2) return t;

    t.enabled = true;
    t.raw_seqs = raw_seqs;
    t.seq_tokens = seq_tokens;
    t.chunks_per_seq = c_per_seq;
    t.split_k = k;
    t.total_tokens = raw_seqs * seq_tokens;
    t.total_chunks = total_chunks;
    t.num_segments = raw_seqs * k;

    const std::size_t n_seg = static_cast<std::size_t>(t.num_segments);
    const std::size_t n_raw = static_cast<std::size_t>(raw_seqs);
    std::size_t off = 0u;
    t.off_seg_cu = off;      off += n_seg + 1u;
    t.off_seg_co = off;      off += n_seg + 1u;
    t.off_seg_to_raw = off;  off += n_seg;
    t.off_raw_to_seg = off;  off += n_raw + 1u;
    t.off_raw_cu = off;      off += n_raw + 1u;
    t.off_raw_co = off;      off += n_raw + 1u;
    t.packed_word_count = off;
    return t;
}

struct BwdWorkspaceLayout {
    std::size_t qk_bytes = 0u;
    std::size_t vo_bytes = 0u;
    std::size_t gb_bytes = 0u;
    std::size_t a_bytes = 0u;
    std::size_t h_bytes = 0u;
    std::size_t state_bytes = 0u;
    std::size_t cu_bytes = 0u;

    bool reuse_ag = false;
    bool zero_copy_h = false;
    bool external_cp_h0_active = false;
    bool l2_in_place_dqk = false;
    BwdCpTopology cp{};

    // Internal workspace slices (0 if omitted/reused)
    std::size_t ws_a_bytes = 0u;
    std::size_t ws_g_bytes = 0u;
    std::size_t ws_s_qk_bytes = 0u;
    std::size_t ws_s_kk_bytes = 0u;
    std::size_t ws_h_ckpt_bytes = 0u;
    std::size_t ws_dq_exp_bytes = 0u;
    std::size_t ws_dk_exp_bytes = 0u;
    std::size_t ws_cp_h0_bytes = 0u;
    std::size_t ws_cp_dht_bytes = 0u;
    std::size_t ws_cp_meta_bytes = 0u;
    std::size_t ws_desc_bytes = 0u;
    std::size_t ws_varlen_co_bytes = 0u;
    std::size_t ws_lpt_order_bytes = 0u;
    std::size_t ws_l2_q_norm_bytes = 0u;
    std::size_t ws_l2_k_norm_bytes = 0u;
    std::size_t ws_l2_q_rstd_bytes = 0u;
    std::size_t ws_l2_k_rstd_bytes = 0u;
    std::size_t ws_l2_dq_norm_bytes = 0u;
    std::size_t ws_l2_dk_norm_bytes = 0u;
    std::size_t total_bytes = 0u;
};

struct BwdCarvedWorkspace {
    std::uint16_t* a_buf = nullptr;
    float* g_buf = nullptr;
    std::uint16_t* s_qk_buf = nullptr;
    std::uint16_t* s_kk_buf = nullptr;
    std::uint16_t* h_ckpt_buf = nullptr;
    std::uint16_t* dq_exp_buf = nullptr;
    std::uint16_t* dk_exp_buf = nullptr;
    float* cp_h0_buf = nullptr;
    float* cp_dht_buf = nullptr;
    std::int64_t* cp_meta_buf = nullptr;
    unsigned char* desc_buf = nullptr;
    std::int64_t* varlen_co_buf = nullptr;
    int* lpt_order_buf = nullptr;
    void* l2_q_norm = nullptr;
    void* l2_k_norm = nullptr;
    float* l2_q_rstd = nullptr;
    float* l2_k_rstd = nullptr;
    void* l2_dq_norm = nullptr;
    void* l2_dk_norm = nullptr;
};

bool compute_bwd_layout(
    const FlashQlaBwdParams& params,
    const FlashQlaBwdCkpt* ckpt,
    int use_qk_l2norm,
    const float* external_cp_h0,
    std::size_t external_cp_h0_bytes,
    BwdWorkspaceLayout* out) {
    if (!out || !is_valid_bwd_ckpt_struct(ckpt)) return false;
    *out = {};
    if (params.batch_size <= 0 || params.num_tokens <= 0 ||
        params.num_sequences <= 0 || params.total_chunks <= 0 ||
        params.num_query_heads <= 0 || params.num_value_heads <= 0 ||
        (params.num_value_heads % params.num_query_heads) != 0 ||
        (params.is_varlen != 0 && params.is_varlen != 1) ||
        (params.state_v_first != 0 && params.state_v_first != 1) ||
        (params.has_initial_state != 0 && params.has_initial_state != 1) ||
        (params.has_dht != 0 && params.has_dht != 1) ||
        params.persistent_blocks < 0 ||
        (params.auto_cp != 0 && params.auto_cp != 1) ||
        params.num_xcds < 0 ||
        !std::isfinite(params.scale) ||
        (use_qk_l2norm != 0 && use_qk_l2norm != 1)) {
        return false;
    }
    if (params.is_varlen == 0) {
        if (params.num_sequences != params.batch_size) return false;
        const std::int64_t c_per_seq = (static_cast<std::int64_t>(params.num_tokens) + 31LL) >> 5;
        if (static_cast<std::int64_t>(params.batch_size) * c_per_seq !=
            static_cast<std::int64_t>(params.total_chunks)) {
            return false;
        }
    } else {
        if (params.batch_size != 1) return false;
        if (!is_valid_varlen_host_bounds(
                params.num_sequences, params.num_tokens, params.total_chunks)) {
            return false;
        }
    }
    if (external_cp_h0 != nullptr &&
        (reinterpret_cast<std::uintptr_t>(external_cp_h0) & 15u) != 0u) {
        return false;
    }

    const std::size_t data_batches = params.is_varlen != 0 ? 1u : static_cast<std::size_t>(params.batch_size);
    const std::size_t tokens = static_cast<std::size_t>(params.num_tokens);
    const std::size_t seqs = static_cast<std::size_t>(params.num_sequences);
    const std::size_t chunks = static_cast<std::size_t>(params.total_chunks);
    const std::size_t nqh = static_cast<std::size_t>(params.num_query_heads);
    const std::size_t nvh = static_cast<std::size_t>(params.num_value_heads);

    if (!checked_mul_bytes({data_batches, tokens, nqh, 128u}, 2u, &out->qk_bytes) ||
        !checked_mul_bytes({data_batches, tokens, nvh, 128u}, 2u, &out->vo_bytes) ||
        !checked_mul_bytes({data_batches, tokens, nvh}, sizeof(float), &out->gb_bytes) ||
        !checked_mul_bytes({data_batches, tokens, nvh, 32u}, 2u, &out->a_bytes) ||
        !checked_mul_bytes({chunks, nvh, 16384u}, 2u, &out->h_bytes) ||
        !checked_mul_bytes({seqs, nvh, 16384u}, sizeof(float), &out->state_bytes) ||
        !checked_mul_bytes({seqs + 1u}, sizeof(std::int64_t), &out->cu_bytes)) {
        return false;
    }

    // L2Norm in-place dq/dk eligibility (exact contract with test_flash_qla_c_api)
    if (use_qk_l2norm != 0) {
        const float* eff_h0 = params.has_initial_state != 0 ? params.initial_state_ptr : nullptr;
        const float* eff_dht = params.has_dht != 0 ? params.dht_ptr : nullptr;
        const float* eff_dh0 = params.has_initial_state != 0 ? params.dh0_ptr : nullptr;
        const void* saved_a = ckpt ? ckpt->saved_a_ptr : nullptr;
        const float* saved_g = ckpt ? ckpt->saved_g_ptr : nullptr;
        const void* saved_h = ckpt ? ckpt->saved_h_ptr : nullptr;
        auto conflicts_core_bwd = [&](const void* dqk) {
            return ranges_overlap(dqk, out->qk_bytes, params.q_ptr, out->qk_bytes) ||
                   ranges_overlap(dqk, out->qk_bytes, params.k_ptr, out->qk_bytes) ||
                   ranges_overlap(dqk, out->qk_bytes, params.v_ptr, out->vo_bytes) ||
                   ranges_overlap(dqk, out->qk_bytes, params.dout_ptr, out->vo_bytes) ||
                   ranges_overlap(dqk, out->qk_bytes, params.raw_g_ptr, out->gb_bytes) ||
                   ranges_overlap(dqk, out->qk_bytes, params.beta_ptr, out->gb_bytes) ||
                   ranges_overlap(dqk, out->qk_bytes, eff_h0, out->state_bytes) ||
                   ranges_overlap(dqk, out->qk_bytes, eff_dht, out->state_bytes) ||
                   ranges_overlap(dqk, out->qk_bytes, saved_a, out->a_bytes) ||
                   ranges_overlap(dqk, out->qk_bytes, saved_g, out->gb_bytes) ||
                   ranges_overlap(dqk, out->qk_bytes, saved_h, out->h_bytes) ||
                   ranges_overlap(dqk, out->qk_bytes, external_cp_h0, external_cp_h0_bytes) ||
                   ranges_overlap(dqk, out->qk_bytes, params.dv_ptr, out->vo_bytes) ||
                   ranges_overlap(dqk, out->qk_bytes, params.dg_ptr, out->gb_bytes) ||
                   ranges_overlap(dqk, out->qk_bytes, params.dbeta_ptr, out->gb_bytes) ||
                   ranges_overlap(dqk, out->qk_bytes, eff_dh0, out->state_bytes);
        };
        out->l2_in_place_dqk =
            (params.dq_ptr != nullptr && params.dk_ptr != nullptr) &&
            (((reinterpret_cast<std::uintptr_t>(params.dq_ptr) |
               reinterpret_cast<std::uintptr_t>(params.dk_ptr)) & 15u) == 0u) &&
            !ranges_overlap(params.dq_ptr, out->qk_bytes, params.dk_ptr, out->qk_bytes) &&
            !conflicts_core_bwd(params.dq_ptr) &&
            !conflicts_core_bwd(params.dk_ptr);
    }

    // Auto-CP topology (matches flash_qla_cp_cache_bytes & flash_qla_fwd_ex)
    out->cp = build_bwd_cp_topology(
        params.batch_size, params.num_tokens, params.num_sequences, params.total_chunks,
        params.is_varlen, params.num_query_heads, params.num_value_heads,
        params.persistent_blocks, params.auto_cp);

    // Checkpoint reuse eligibility (matches FLASHQLA_MLS_ALIGN_BYTES contract)
    if (ckpt != nullptr && ckpt->saved_a_ptr != nullptr && ckpt->saved_g_ptr != nullptr) {
        constexpr std::uintptr_t kMlsAlignMask = static_cast<std::uintptr_t>(FLASHQLA_MLS_ALIGN_BYTES) - 1u;
        const bool ag_aligned =
            ((reinterpret_cast<std::uintptr_t>(ckpt->saved_a_ptr) & kMlsAlignMask) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(ckpt->saved_g_ptr) & 7u) == 0u);
        if (ag_aligned) {
            out->reuse_ag = true;
            if (ckpt->saved_h_ptr != nullptr &&
                ((reinterpret_cast<std::uintptr_t>(ckpt->saved_h_ptr) & kMlsAlignMask) == 0u) &&
                params.state_v_first == 0) {
                out->zero_copy_h = true;
            }
        }
    }

    // Core workspace buffers
    if (!out->reuse_ag) {
        out->ws_a_bytes = out->a_bytes;
        out->ws_g_bytes = out->gb_bytes;
    }
    if (!checked_mul_bytes({chunks, nqh, 32u, 32u}, 2u, &out->ws_s_qk_bytes) ||
        !checked_mul_bytes({chunks, nqh, 32u, 32u}, 2u, &out->ws_s_kk_bytes)) {
        return false;
    }
    if (!out->zero_copy_h) {
        out->ws_h_ckpt_bytes = out->h_bytes;
    }
    if (nqh != nvh) {
        out->ws_dq_exp_bytes = out->vo_bytes;
        out->ws_dk_exp_bytes = out->vo_bytes;
    }

    // Auto-CP workspace buffers
    if (out->cp.enabled) {
        std::size_t seg_state_bytes = 0u;
        if (!checked_mul_bytes({static_cast<std::size_t>(out->cp.num_segments), nvh, 16384u},
                               sizeof(float), &seg_state_bytes)) {
            return false;
        }
        if (external_cp_h0 != nullptr) {
            std::size_t req_aligned = 0u;
            if (!checked_align256(seg_state_bytes, &req_aligned) ||
                external_cp_h0_bytes < req_aligned) {
                return false;
            }
            out->external_cp_h0_active = true;
            out->ws_cp_h0_bytes = 0u;
        } else if (!out->zero_copy_h) {
            out->ws_cp_h0_bytes = seg_state_bytes;
        }
        out->ws_cp_dht_bytes = seg_state_bytes;
        if (!checked_mul_bytes({out->cp.packed_word_count}, sizeof(std::int64_t),
                               &out->ws_cp_meta_bytes)) {
            return false;
        }
    }

    // Device-side kernel launch descriptors (3 x 256 B = 768 B -> 2 SGPR kernel arg)
    out->ws_desc_bytes = 1024u;

    // Varlen chunk_offsets workspace (if caller omitted chunk_offsets_ptr)
    if (params.is_varlen != 0 && params.chunk_offsets_ptr == nullptr) {
        out->ws_varlen_co_bytes = out->cu_bytes;
    }

    // Varlen LPT longest-document-first schedule table (2 <= N <= 1024, non-CP, memcpy=0)
    if (params.is_varlen != 0 && !out->cp.enabled &&
        params.num_sequences >= 2 && params.num_sequences <= 1024) {
        out->ws_lpt_order_bytes = static_cast<std::size_t>(params.num_sequences) * sizeof(int);
    }

    // Q/K L2Norm workspace
    if (use_qk_l2norm != 0) {
        if (!checked_mul_bytes({data_batches, tokens, nqh}, sizeof(float), &out->ws_l2_q_rstd_bytes)) {
            return false;
        }
        out->ws_l2_q_norm_bytes = out->qk_bytes;
        out->ws_l2_k_norm_bytes = out->qk_bytes;
        out->ws_l2_k_rstd_bytes = out->ws_l2_q_rstd_bytes;
        if (!out->l2_in_place_dqk) {
            out->ws_l2_dq_norm_bytes = out->qk_bytes;
            out->ws_l2_dk_norm_bytes = out->qk_bytes;
        }
    }

    const std::size_t parts[] = {
        out->ws_a_bytes, out->ws_g_bytes,
        out->ws_s_qk_bytes, out->ws_s_kk_bytes,
        out->ws_h_ckpt_bytes,
        out->ws_dq_exp_bytes, out->ws_dk_exp_bytes,
        out->ws_cp_h0_bytes, out->ws_cp_dht_bytes, out->ws_cp_meta_bytes,
        out->ws_desc_bytes,
        out->ws_varlen_co_bytes,
        out->ws_lpt_order_bytes,
        out->ws_l2_q_norm_bytes, out->ws_l2_k_norm_bytes,
        out->ws_l2_q_rstd_bytes, out->ws_l2_k_rstd_bytes,
        out->ws_l2_dq_norm_bytes, out->ws_l2_dk_norm_bytes,
    };
    std::size_t total = 0u;
    for (const std::size_t p : parts) {
        std::size_t aligned = 0u;
        if (!checked_align256(p, &aligned) || !checked_add_sz(total, aligned, &total)) {
            return false;
        }
    }
    if (total == 0u) return false;
    out->total_bytes = total;
    return true;
}

bool carve_bwd_workspace(
    const BwdWorkspaceLayout& layout,
    void* raw_ptr,
    std::size_t raw_bytes,
    BwdCarvedWorkspace* out) {
    if (!out) return false;
    *out = {};
    if (layout.total_bytes == 0u || !raw_ptr || raw_bytes < layout.total_bytes ||
        (reinterpret_cast<std::uintptr_t>(raw_ptr) & 255u) != 0u) {
        return false;
    }
    auto* base = static_cast<unsigned char*>(raw_ptr);
    std::size_t off = 0u;
    auto take = [&](std::size_t bytes) -> void* {
        if (bytes == 0u) return nullptr;
        void* p = base + off;
        off += align256_unsafe(bytes);
        return p;
    };
    out->a_buf = static_cast<std::uint16_t*>(take(layout.ws_a_bytes));
    out->g_buf = static_cast<float*>(take(layout.ws_g_bytes));
    out->s_qk_buf = static_cast<std::uint16_t*>(take(layout.ws_s_qk_bytes));
    out->s_kk_buf = static_cast<std::uint16_t*>(take(layout.ws_s_kk_bytes));
    out->h_ckpt_buf = static_cast<std::uint16_t*>(take(layout.ws_h_ckpt_bytes));
    out->dq_exp_buf = static_cast<std::uint16_t*>(take(layout.ws_dq_exp_bytes));
    out->dk_exp_buf = static_cast<std::uint16_t*>(take(layout.ws_dk_exp_bytes));
    out->cp_h0_buf = static_cast<float*>(take(layout.ws_cp_h0_bytes));
    out->cp_dht_buf = static_cast<float*>(take(layout.ws_cp_dht_bytes));
    out->cp_meta_buf = static_cast<std::int64_t*>(take(layout.ws_cp_meta_bytes));
    out->desc_buf = static_cast<unsigned char*>(take(layout.ws_desc_bytes));
    out->varlen_co_buf = static_cast<std::int64_t*>(take(layout.ws_varlen_co_bytes));
    out->lpt_order_buf = static_cast<int*>(take(layout.ws_lpt_order_bytes));
    out->l2_q_norm = take(layout.ws_l2_q_norm_bytes);
    out->l2_k_norm = take(layout.ws_l2_k_norm_bytes);
    out->l2_q_rstd = static_cast<float*>(take(layout.ws_l2_q_rstd_bytes));
    out->l2_k_rstd = static_cast<float*>(take(layout.ws_l2_k_rstd_bytes));
    out->l2_dq_norm = take(layout.ws_l2_dq_norm_bytes);
    out->l2_dk_norm = take(layout.ws_l2_dk_norm_bytes);
    return off <= raw_bytes;
}

// ============================================================================
// Utility Device Kernels (0 LDS, high occupancy, 0 spill)
// ============================================================================
__global__ __launch_bounds__(64, 4)
void bwd_build_varlen_chunk_offsets_kernel(
    const std::int64_t* __restrict__ cu_seqlens,
    int num_sequences,
    int max_chunks,
    std::int64_t* __restrict__ chunk_offsets_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    std::int64_t running = 0;
    const std::int64_t lim = static_cast<std::int64_t>(max_chunks);
    chunk_offsets_out[0] = 0;
    for (int s = 0; s < num_sequences; ++s) {
        const std::int64_t len = cu_seqlens[s + 1] - cu_seqlens[s];
        const std::int64_t chunks = (len > 0) ? ((len + 31LL) >> 5) : 0LL;
        running += chunks;
        if (running > lim) running = lim;
        chunk_offsets_out[s + 1] = running;
    }
}

// HIP-Graph-safe (memcpy=0) device-side descriptor staging (0 scratch, 0 LDS, 0 spill).
template <typename ArgsT>
__global__ __launch_bounds__(64, 4)
void bwd_stage_desc_kernel(ArgsT args, ArgsT* __restrict__ dst) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        constexpr int kWords = static_cast<int>((sizeof(ArgsT) + 3u) / 4u);
        std::uint32_t words[kWords];
        __builtin_memcpy(words, &args, sizeof(ArgsT));
        auto* dst_u = (__attribute__((address_space(1))) std::uint32_t*)(dst);
#pragma unroll
        for (int i = 0; i < kWords; ++i) {
            dst_u[i] = words[i];
        }
    }
}

// HIP-Graph-safe (memcpy=0) on-device Auto-CP metadata builder (handles padded 1-seq varlen bounds).
__global__ __launch_bounds__(64, 4)
void bwd_build_uniform_cp_meta_kernel(
    int raw_seqs,
    int seq_tokens,
    int chunks_per_seq,
    int split_k,
    int is_varlen,
    const std::int64_t* __restrict__ raw_cu_in,
    const std::int64_t* __restrict__ raw_co_in,
    int off_seg_cu,
    int off_seg_co,
    int off_seg_to_raw,
    int off_raw_to_seg,
    int off_raw_cu,
    int off_raw_co,
    std::int64_t* __restrict__ out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    std::int64_t* seg_cu = out + off_seg_cu;
    std::int64_t* seg_co = out + off_seg_co;
    std::int64_t* seg_to_raw = out + off_seg_to_raw;
    std::int64_t* raw_to_seg = out + off_raw_to_seg;
    std::int64_t* raw_cu = out + off_raw_cu;
    std::int64_t* raw_co = out + off_raw_co;

    const int q = chunks_per_seq / split_k;
    const int r = chunks_per_seq % split_k;
    raw_to_seg[0] = 0;
    if (is_varlen != 0 && raw_seqs == 1 && raw_cu_in != nullptr) {
        const std::int64_t seq_l = raw_cu_in[0];
        const std::int64_t seq_r = raw_cu_in[1];
        const std::int64_t len = (seq_r > seq_l) ? (seq_r - seq_l) : 0LL;
        const std::int64_t act_chunks = (len > 0) ? ((len + 31LL) >> 5) : 0LL;
        const std::int64_t c_start = (raw_co_in != nullptr) ? raw_co_in[0] : 0LL;
        const std::int64_t c_end_in = (raw_co_in != nullptr)
            ? raw_co_in[1] : static_cast<std::int64_t>(chunks_per_seq);
        const std::int64_t c_avail = (c_end_in > c_start) ? (c_end_in - c_start) : 0LL;
        const std::int64_t c_max = (static_cast<std::int64_t>(chunks_per_seq) > c_start)
            ? (static_cast<std::int64_t>(chunks_per_seq) - c_start) : 0LL;
        std::int64_t c_lim = (act_chunks < c_avail) ? act_chunks : c_avail;
        if (c_max < c_lim) c_lim = c_max;
        raw_cu[0] = seq_l;
        raw_cu[1] = seq_r;
        raw_co[0] = c_start;
        raw_co[1] = c_start + c_lim;
        seg_cu[0] = seq_l;
        seg_co[0] = c_start;
        std::int64_t run_c = 0;
        for (int j = 0; j < split_k; ++j) {
            const int sc = q + ((j < r) ? 1 : 0);
            run_c += sc;
            const std::int64_t clamped_c = (run_c < c_lim) ? run_c : c_lim;
            seg_co[j + 1] = c_start + clamped_c;
            const std::int64_t tok = seq_l + clamped_c * 32LL;
            seg_cu[j + 1] = (tok < seq_r) ? tok : seq_r;
            seg_to_raw[j] = 0;
        }
        raw_to_seg[1] = static_cast<std::int64_t>(split_k);
    } else {
        raw_co[0] = 0;
        seg_co[0] = 0;
        raw_cu[0] = 0;
        seg_cu[0] = 0;
        std::int64_t run_tok = 0;
        std::int64_t run_c = 0;
        int seg_idx = 0;
        for (int s = 0; s < raw_seqs; ++s) {
            raw_cu[s + 1] = static_cast<std::int64_t>(s + 1) * static_cast<std::int64_t>(seq_tokens);
            raw_co[s + 1] = static_cast<std::int64_t>(s + 1) * static_cast<std::int64_t>(chunks_per_seq);
            for (int j = 0; j < split_k; ++j) {
                const int sc = q + ((j < r) ? 1 : 0);
                run_c += sc;
                run_tok += static_cast<std::int64_t>(sc) * 32LL;
                seg_co[seg_idx + 1] = run_c;
                seg_cu[seg_idx + 1] = run_tok;
                seg_to_raw[seg_idx] = static_cast<std::int64_t>(s);
                ++seg_idx;
            }
            raw_to_seg[s + 1] = static_cast<std::int64_t>(seg_idx);
        }
    }
}

__global__ __launch_bounds__(256, 2)
void bwd_zero_varlen_padded_rows_kernel(
    const std::int64_t* __restrict__ cu_seqlens,
    int num_sequences,
    int num_tokens,
    int nqh,
    int nvh,
    std::uint16_t* __restrict__ dq_ptr,
    std::uint16_t* __restrict__ dk_ptr,
    std::uint16_t* __restrict__ dv_ptr,
    float* __restrict__ dg_ptr,
    float* __restrict__ dbeta_ptr) {
    const std::int64_t active_beg = (num_sequences > 0) ? cu_seqlens[0] : 0LL;
    const std::int64_t active_end = (num_sequences > 0) ? cu_seqlens[num_sequences] : 0LL;
    if (active_beg <= 0LL && active_end >= static_cast<std::int64_t>(num_tokens)) return;

    const std::int64_t gid =
        static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(blockDim.x) +
        static_cast<std::int64_t>(threadIdx.x);
    const std::int64_t stride =
        static_cast<std::int64_t>(gridDim.x) * static_cast<std::int64_t>(blockDim.x);
    const std::int64_t qk_row = static_cast<std::int64_t>(nqh) * 128LL;
    const std::int64_t v_row = static_cast<std::int64_t>(nvh) * 128LL;

#pragma unroll 1
    for (std::int64_t t = 0; t < static_cast<std::int64_t>(num_tokens); ++t) {
        if (t >= active_beg && t < active_end) continue;
        std::uint16_t* dq_r = dq_ptr + t * qk_row;
        std::uint16_t* dk_r = dk_ptr + t * qk_row;
        for (std::int64_t i = gid; i < qk_row; i += stride) {
            dq_r[i] = 0u;
            dk_r[i] = 0u;
        }
        std::uint16_t* dv_r = dv_ptr + t * v_row;
        for (std::int64_t i = gid; i < v_row; i += stride) {
            dv_r[i] = 0u;
        }
        float* dg_r = dg_ptr + t * static_cast<std::int64_t>(nvh);
        float* db_r = dbeta_ptr + t * static_cast<std::int64_t>(nvh);
        for (std::int64_t i = gid; i < static_cast<std::int64_t>(nvh); i += stride) {
            dg_r[i] = 0.0F;
            db_r[i] = 0.0F;
        }
    }
}

// Deterministic fixed-order GQA reduction: sum hv in [hq*gqa, (hq+1)*gqa) -> dq_out, dk_out.
// Vectorized 4-token/CTA (1 wave/token, 32 lanes dQ + 32 lanes dK, 4 BF16 = 8B/thread, 0 flat_*).
template <bool FuseL2NormVjp = false>
__global__ __launch_bounds__(256, 4)
void bwd_gqa_reduce_dq_dk_gfx938_kernel(
    const std::uint16_t* __restrict__ dq_exp,
    const std::uint16_t* __restrict__ dk_exp,
    std::uint16_t* __restrict__ dq_out,
    std::uint16_t* __restrict__ dk_out,
    const std::uint16_t* __restrict__ q_norm,
    const std::uint16_t* __restrict__ k_norm,
    const float* __restrict__ q_rstd,
    const float* __restrict__ k_rstd,
    std::int64_t total_tokens,
    int nqh,
    int nvh) {
#pragma clang fp contract(off)
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;  // 0..3 (token within CTA)
    const int lane = tid & 63;  // 0..31 -> dQ, 32..63 -> dK
    const std::int64_t tok = static_cast<std::int64_t>(blockIdx.x) * 4LL + wave;
    const int hq = static_cast<int>(blockIdx.y);
    if (tok >= total_tokens || hq >= nqh) return;

    const int gqa = nvh / nqh;
    const bool is_dk = (lane >= 32);
    const int d0 = (lane & 31) * 4;
    const std::uint16_t* src = is_dk ? dk_exp : dq_exp;
    std::uint16_t* dst = is_dk ? dk_out : dq_out;

    const std::int64_t src_base = (tok * static_cast<std::int64_t>(nvh) +
                                   static_cast<std::int64_t>(hq * gqa)) * 128LL + d0;
    float a0 = 0.0F, a1 = 0.0F, a2 = 0.0F, a3 = 0.0F;
#pragma unroll 1
    for (int g = 0; g < gqa; ++g) {
        const auto* gsrc = (const __attribute__((address_space(1))) vec2_uint*)(
            src + src_base + static_cast<std::int64_t>(g) * 128LL);
        const vec2_uint u = *gsrc;
        vec4_bf16 vb{};
        __builtin_memcpy(&vb, &u, 8u);
        a0 += prim::bf16_to_f32(vb[0]);
        a1 += prim::bf16_to_f32(vb[1]);
        a2 += prim::bf16_to_f32(vb[2]);
        a3 += prim::bf16_to_f32(vb[3]);
    }
    const std::int64_t qk_vec = tok * static_cast<std::int64_t>(nqh) + static_cast<std::int64_t>(hq);
    if constexpr (FuseL2NormVjp) {
        const std::uint16_t* norm_src = is_dk ? k_norm : q_norm;
        const float* rstd_src = is_dk ? k_rstd : q_rstd;
        const auto* gnorm = (const __attribute__((address_space(1))) vec2_uint*)(
            norm_src + qk_vec * 128LL + d0);
        const vec2_uint nu = *gnorm;
        vec4_bf16 nb{};
        __builtin_memcpy(&nb, &nu, 8u);
        const float y0 = prim::bf16_to_f32(nb[0]);
        const float y1 = prim::bf16_to_f32(nb[1]);
        const float y2 = prim::bf16_to_f32(nb[2]);
        const float y3 = prim::bf16_to_f32(nb[3]);
        const float dot = prim::warp_sum_32(
            fmaf(a0, y0, fmaf(a1, y1, fmaf(a2, y2, a3 * y3))));
        const float rstd = ((const __attribute__((address_space(1))) float*)rstd_src)[qk_vec];
        a0 = rstd * fmaf(-y0, dot, a0);
        a1 = rstd * fmaf(-y1, dot, a1);
        a2 = rstd * fmaf(-y2, dot, a2);
        a3 = rstd * fmaf(-y3, dot, a3);
    }
    const vec4_bf16 out_b = detail::pack_f32x4_bf16(vec4_fp32{a0, a1, a2, a3});
    std::uint16_t* dst_ptr = dst + qk_vec * 128LL + d0;
    if ((reinterpret_cast<std::uintptr_t>(dst_ptr) & 7u) == 0u) {
        vec2_uint out_u{};
        __builtin_memcpy(&out_u, &out_b, 8u);
        *(__attribute__((address_space(1))) vec2_uint*)(dst_ptr) = out_u;
    } else {
        auto* gd = (__attribute__((address_space(1))) std::uint16_t*)(dst_ptr);
#pragma unroll
        for (int i = 0; i < 4; ++i) gd[i] = out_b[i];
    }
}

// ============================================================================
// Common Device Helpers (varlen chunk lookup, safe global loads/stores, LDS)
// ============================================================================
__device__ __forceinline__ void resolve_chunk_bounds(
    int chunk_idx,
    int is_varlen,
    int num_tokens,
    int num_sequences,
    const std::int64_t* cu_seqlens,
    const std::int64_t* chunk_offsets,
    std::int64_t& tok0_out,
    int& valid_rows_out) {
    if (is_varlen == 0) {
        const int c_per_seq = (num_tokens + 31) >> 5;
        const int seq = chunk_idx / c_per_seq;
        const int lc = chunk_idx - seq * c_per_seq;
        tok0_out = static_cast<std::int64_t>(seq) * static_cast<std::int64_t>(num_tokens) +
                   static_cast<std::int64_t>(lc) * 32LL;
        const int rem = num_tokens - lc * 32;
        valid_rows_out = (rem < 32) ? rem : 32;
    } else {
        const auto* g_cu = (__attribute__((address_space(1))) const std::int64_t*)(cu_seqlens);
        const auto* g_co = (__attribute__((address_space(1))) const std::int64_t*)(chunk_offsets);
        const std::int64_t c_idx = static_cast<std::int64_t>(chunk_idx);
        const std::int64_t co0 = g_co[0];
        const std::int64_t coN = g_co[num_sequences];
        if (num_sequences <= 0 || c_idx < co0 || c_idx >= coN) {
            tok0_out = 0;
            valid_rows_out = 0;
            return;
        }
        const std::int64_t cu0 = g_cu[0];
        const std::int64_t cuN = g_cu[num_sequences];
        if ((cuN - cu0) == (coN - co0) * 32LL) {
            tok0_out = cu0 + (c_idx - co0) * 32LL;
            valid_rows_out = 32;
            return;
        }
        int lo = 0;
        int hi = num_sequences - 1;
        while (lo < hi) {
            const int mid = lo + ((hi - lo + 1) >> 1);
            if (g_co[mid] <= c_idx) lo = mid;
            else hi = mid - 1;
        }
        const std::int64_t left = g_cu[lo];
        const std::int64_t right = g_cu[lo + 1];
        const std::int64_t lc = c_idx - g_co[lo];
        if (lc < 0 || left >= right) {
            tok0_out = 0;
            valid_rows_out = 0;
            return;
        }
        tok0_out = left + lc * 32LL;
        const std::int64_t rem = right - tok0_out;
        if (rem <= 0LL) {
            tok0_out = 0;
            valid_rows_out = 0;
            return;
        }
        valid_rows_out = (rem < 32LL) ? static_cast<int>(rem) : 32;
    }
}

__device__ __forceinline__ void resolve_owner_bounds(
    int owner,
    int is_varlen,
    int cp_enabled,
    int num_tokens,
    const std::int64_t* cu_seqlens,
    const std::int64_t* chunk_offsets,
    std::int64_t& left_out,
    std::int64_t& right_out,
    std::int64_t& c0_out,
    int& num_chunks_out) {
    if (cp_enabled != 0 || is_varlen != 0) {
        const auto* g_cu = (__attribute__((address_space(1))) const std::int64_t*)(cu_seqlens);
        const auto* g_co = (__attribute__((address_space(1))) const std::int64_t*)(chunk_offsets);
        left_out = detail::readfirstlane_i64(g_cu[owner]);
        right_out = detail::readfirstlane_i64(g_cu[owner + 1]);
        c0_out = detail::readfirstlane_i64(g_co[owner]);
        const std::int64_t c1 = detail::readfirstlane_i64(g_co[owner + 1]);
        num_chunks_out = prim::readfirstlane(static_cast<int>(c1 - c0_out));
    } else {
        const int c_per_seq = (num_tokens + 31) >> 5;
        left_out = static_cast<std::int64_t>(owner) * static_cast<std::int64_t>(num_tokens);
        right_out = left_out + static_cast<std::int64_t>(num_tokens);
        c0_out = static_cast<std::int64_t>(owner) * static_cast<std::int64_t>(c_per_seq);
        num_chunks_out = c_per_seq;
    }
}

// Typed global address_space(1) pointer helpers (0 flat_* ops, exact compiler waitcnt & regalloc).
template <typename T>
__device__ __forceinline__ const __attribute__((address_space(1))) T* as_g1_const(const T* p) {
    return (const __attribute__((address_space(1))) T*)(p);
}

template <typename T>
__device__ __forceinline__ __attribute__((address_space(1))) T* as_g1_mut(T* p) {
    return (__attribute__((address_space(1))) T*)(p);
}

__device__ __forceinline__ std::uint16_t global_load_u16(const std::uint16_t* ptr) {
    return *as_g1_const(ptr);
}

__device__ __forceinline__ float global_load_f32(const float* ptr) {
    return *as_g1_const(ptr);
}

__device__ __forceinline__ void global_store_f32(float* ptr, float val) {
    *as_g1_mut(ptr) = val;
}

__device__ __forceinline__ vec4_uint global_load_v4u(const void* ptr) {
    return *as_g1_const(static_cast<const vec4_uint*>(ptr));
}

__device__ __forceinline__ vec2_uint global_load_v2u(const void* ptr) {
    return *as_g1_const(static_cast<const vec2_uint*>(ptr));
}

__device__ __forceinline__ void global_store_v4u(void* ptr, vec4_uint v) {
    *as_g1_mut(static_cast<vec4_uint*>(ptr)) = v;
}

__device__ __forceinline__ void global_store_v4u_nt(void* ptr, vec4_uint v) {
#if defined(__gfx936__)
    __builtin_nontemporal_store(v, as_g1_mut(static_cast<vec4_uint*>(ptr)));
#else
    *as_g1_mut(static_cast<vec4_uint*>(ptr)) = v;
#endif
}

__device__ __forceinline__ void global_store_v2u(void* ptr, vec2_uint v) {
    *as_g1_mut(static_cast<vec2_uint*>(ptr)) = v;
}

// Cooperatively copy a device descriptor into LDS using 1 dword/thread (2 SGPRs, 0 flat_*).
template <typename ArgsT>
__device__ __forceinline__ void load_desc_to_lds(
    ArgsT& lds_dst, const ArgsT* __restrict__ dev_src, int tid) {
    constexpr int kWords = static_cast<int>((sizeof(ArgsT) + 3u) / 4u);
    if (tid < kWords) {
        const auto* src_u = as_g1_const(reinterpret_cast<const std::uint32_t*>(dev_src));
        auto* dst_u = (__attribute__((address_space(3))) std::uint32_t*)(&lds_dst);
        dst_u[tid] = src_u[tid];
    }
    prim::wait_lgkmcnt<0, true>();
}

// Scalar K-cache field loader (1-op s_load_dword[x2] from uniform dev_args, 0 LDS, 0 v_readfirstlane).
template <int ByteOff, typename T>
__device__ __forceinline__ T kcache_field(const void* base_dev_args) {
#if defined(__gfx936__) || defined(__gfx938__)
    static_assert(sizeof(T) == 4u || sizeof(T) == 8u);
    if constexpr (sizeof(T) == 8u) {
        std::uint64_t u = 0ull;
        asm volatile(
            "s_load_dwordx2 %0, %1, %2\n\t"
            "s_waitcnt lgkmcnt(0)\n"
            : "=s"(u) : "s"(base_dev_args), "n"(ByteOff));
        T v;
        __builtin_memcpy(&v, &u, 8u);
        return v;
    } else {
        std::uint32_t u = 0u;
        asm volatile(
            "s_load_dword %0, %1, %2\n\t"
            "s_waitcnt lgkmcnt(0)\n"
            : "=s"(u) : "s"(base_dev_args), "n"(ByteOff));
        T v;
        __builtin_memcpy(&v, &u, 4u);
        return v;
    }
#else
    return *reinterpret_cast<const T*>(static_cast<const char*>(base_dev_args) + ByteOff);
#endif
}

#define BWD_KARG(ptr, TStruct, field) \
    kcache_field<static_cast<int>(offsetof(TStruct, field)), decltype((ptr)->field)>(ptr)

// Reload a uniform scalar/pointer directly from LDS address_space(3) (0 flat_*, 0 hoisted SGPRs).
template <typename T>
__device__ __forceinline__ T lds_read_arg(const T& field) {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* p = (const volatile __attribute__((address_space(3))) std::uint32_t*)(&field);
    if constexpr (sizeof(T) == 8u) {
        const std::uint32_t lo = static_cast<std::uint32_t>(prim::readfirstlane(static_cast<int>(p[0])));
        const std::uint32_t hi = static_cast<std::uint32_t>(prim::readfirstlane(static_cast<int>(p[1])));
        const std::uint64_t u = (static_cast<std::uint64_t>(hi) << 32) | lo;
        T v;
        __builtin_memcpy(&v, &u, 8u);
        return v;
    } else {
        const std::uint32_t lo = static_cast<std::uint32_t>(prim::readfirstlane(static_cast<int>(p[0])));
        T v;
        __builtin_memcpy(&v, &lo, 4u);
        return v;
    }
#else
    return field;
#endif
}
__device__ __forceinline__ void load_32x128_4wave_to_lds(
    std::uint16_t (&dst_lds)[2][4][512],
    const std::uint16_t* src_base,
    int row_stride_elems,
    int valid_rows,
    int wave,
    int lane) {
    const int row_in_t = lane >> 2;       // 0..15
    const int col_in_t = (lane & 3) * 8;  // 0, 8, 16, 24
    const int col_base = wave * 32 + col_in_t;
#pragma unroll
    for (int th = 0; th < 2; ++th) {
        const int row = th * 16 + row_in_t;
        vec4_uint v{0u, 0u, 0u, 0u};
        if (row < valid_rows) {
            const std::uint16_t* ptr =
                src_base + static_cast<std::int64_t>(row) * row_stride_elems + col_base;
            v = global_load_v4u(ptr);
        }
        __builtin_memcpy(&dst_lds[th][wave][lane * 8], &v, 16u);
    }
}

// Zero-instruction anti-LICM barrier: prevents LLVM from hoisting loop-invariant
// per-lane offsets/predicates across the outer chunk loop into live VGPRs/SGPRs.
__device__ __forceinline__ int no_licm_i32(int x) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(x));
#endif
    return x;
}

// Zero-byte 0%-bank-conflict XOR swizzle for [16, 32] BF16 LDS tiles (32 banks, 4B/bank):
//   c4_s = c4 ^ (r >> 1) spreads all 16 rows r=0..15 across all 32 banks with ZERO conflicts!
__device__ __forceinline__ int swiz16x32_c4(int r, int c4) {
    return (r << 5) + ((c4 ^ (r >> 1)) << 2);
}

__device__ __forceinline__ int swiz16x32_elem(int r, int c) {
    return (r << 5) + (((c >> 2) ^ (r >> 1)) << 2) + (c & 3);
}

__device__ __forceinline__ void swiz16x32_store_16b(
    std::uint16_t* tile512, int r, int c8, vec4_uint v) {
    const std::uint32_t m = 0u - static_cast<std::uint32_t>((r >> 1) & 1);
    const vec4_uint sw{
        detail::bfi_u32(m, v[2], v[0]),
        detail::bfi_u32(m, v[3], v[1]),
        detail::bfi_u32(m, v[0], v[2]),
        detail::bfi_u32(m, v[1], v[3])};
    __builtin_memcpy(tile512 + (r << 5) + ((c8 ^ (r >> 2)) << 3), &sw, 16u);
}

__device__ __forceinline__ std::uint32_t bpermute_u32(std::uint32_t x, int src_lane) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<std::uint32_t>(
        __builtin_amdgcn_ds_bpermute(src_lane << 2, static_cast<int>(x)));
#else
    (void)src_lane;
    return x;
#endif
}

// 0%-bank-conflict write of a [16, 32] BF16 tile held in (r = lane & 15, g = lane >> 4)
// into plain row-major `tile512` (kills the 8-way LDS bank conflict of `r * 32 + g * 4`).
template <bool NoLicm = false>
__device__ __forceinline__ void store_plain16x32_0bc(
    std::uint16_t* tile512, vec4_bf16 b0, vec4_bf16 b1, int lane) {
    vec2_uint u0{}, u1{};
    __builtin_memcpy(&u0, &b0, 8u);
    __builtin_memcpy(&u1, &b1, 8u);
    const int l = NoLicm ? no_licm_i32(lane) : lane;
    const int row = l >> 2;
    const int gd  = l & 3;
    const int src_lane = (gd << 4) | row;
    const vec2_uint p0{bpermute_u32(u0[0], src_lane), bpermute_u32(u0[1], src_lane)};
    const vec2_uint p1{bpermute_u32(u1[0], src_lane), bpermute_u32(u1[1], src_lane)};
    const int flip = (row >> 1) & 1;
    const std::uint32_t m = 0u - static_cast<std::uint32_t>(flip);
    const vec2_uint w_first{detail::bfi_u32(m, p1[0], p0[0]), detail::bfi_u32(m, p1[1], p0[1])};
    const vec2_uint w_second{detail::bfi_u32(m, p0[0], p1[0]), detail::bfi_u32(m, p0[1], p1[1])};
    __builtin_memcpy(tile512 + row * 32 + (flip << 4) + gd * 4, &w_first, 8u);
    __builtin_memcpy(tile512 + row * 32 + ((flip ^ 1) << 4) + gd * 4, &w_second, 8u);
}

// 0%-bank-conflict read of plain row-major [16, 32] BF16 `tile512` into (r = lane & 15, g = lane >> 4).
template <bool NoLicm = false>
__device__ __forceinline__ void load_plain16x32_0bc(
    const std::uint16_t* tile512, int lane, vec4_bf16& b0, vec4_bf16& b1) {
    const int l = NoLicm ? no_licm_i32(lane) : lane;
    const int row = l >> 2;
    const int gd  = l & 3;
    const int flip = (row >> 1) & 1;
    vec2_uint r_first{}, r_second{};
    __builtin_memcpy(&r_first, tile512 + row * 32 + (flip << 4) + gd * 4, 8u);
    __builtin_memcpy(&r_second, tile512 + row * 32 + ((flip ^ 1) << 4) + gd * 4, 8u);
    const std::uint32_t m = 0u - static_cast<std::uint32_t>(flip);
    const vec2_uint p0{detail::bfi_u32(m, r_second[0], r_first[0]), detail::bfi_u32(m, r_second[1], r_first[1])};
    const vec2_uint p1{detail::bfi_u32(m, r_first[0], r_second[0]), detail::bfi_u32(m, r_first[1], r_second[1])};
    const int inv_src = ((l & 15) << 2) | (l >> 4);
    const vec2_uint u0{bpermute_u32(p0[0], inv_src), bpermute_u32(p0[1], inv_src)};
    const vec2_uint u1{bpermute_u32(p1[0], inv_src), bpermute_u32(p1[1], inv_src)};
    __builtin_memcpy(&b0, &u0, 8u);
    __builtin_memcpy(&b1, &u1, 8u);
}

__device__ __forceinline__ float dpp_row_sum_16_to_r0(float x) {
#if defined(__gfx936__) || defined(__gfx938__)
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0xB1, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x4E, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x104, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x108, 15, 15, true));
    return x;
#else
    return prim::warp_sum_16(x);
#endif
}

__device__ __forceinline__ void store_bf16_row_pair_8b_aligned(
    std::uint16_t* dst_row_32, vec4_bf16 b0, vec4_bf16 b1, int g) {
    vec2_uint u0{}, u1{};
    __builtin_memcpy(&u0, &b0, 8u);
    __builtin_memcpy(&u1, &b1, 8u);
    global_store_v2u(dst_row_32 + g * 4, u0);
    global_store_v2u(dst_row_32 + 16 + g * 4, u1);
}

// Coalesced 8B load of a [16, 32] BF16 tile (4 adjacent lanes -> 32B contiguous, 0 LDS, 0 barriers!)
// into (r = lane & 15, g = lane >> 4) register layout via 4x in-wave ds_bpermute.
__device__ __forceinline__ void load_bf16_16x32_coalesced_8b(
    const std::uint16_t* chunk_head_base,
    int row_stride_elems,
    int valid_rows,
    int tr, int tc, int lane,
    vec4_bf16& out0, vec4_bf16& out1) {
    const int rm = lane >> 2;
    const int gd = lane & 3;
    const int row_m = tr * 16 + rm;
    vec2_uint r0{0u, 0u}, r1{0u, 0u};
    if (row_m < valid_rows) {
        const std::uint16_t* ptr =
            chunk_head_base + static_cast<std::uint32_t>(row_m * row_stride_elems + tc * 32 + gd * 4);
        r0 = global_load_v2u(ptr);
        r1 = global_load_v2u(ptr + 16);
    }
    const int inv_src = ((lane & 15) << 2) | (lane >> 4);
    const vec2_uint u0{bpermute_u32(r0[0], inv_src), bpermute_u32(r0[1], inv_src)};
    const vec2_uint u1{bpermute_u32(r1[0], inv_src), bpermute_u32(r1[1], inv_src)};
    __builtin_memcpy(&out0, &u0, 8u);
    __builtin_memcpy(&out1, &u1, 8u);
}

__device__ __forceinline__ void store_bf16_16x16_coalesced_8b(
    std::uint16_t* dst_32x32, int row_base, int col_base, int lane, vec4_bf16 b) {
    vec2_uint u{};
    __builtin_memcpy(&u, &b, 8u);
    const int rm = lane >> 2;
    const int gd = lane & 3;
    const int src = (gd << 4) | rm;
    const vec2_uint p{bpermute_u32(u[0], src), bpermute_u32(u[1], src)};
    global_store_v2u(dst_32x32 + (row_base + rm) * 32 + col_base + gd * 4, p);
}

// Coalesced 16B (64B/row full cache line!) store of a [16, 32] BF16 tile held in
// (r = lane & 15, g = lane >> 4): 4 adjacent lanes x 16B = 64B contiguous, 0 LDS, 0 barriers!
__device__ __forceinline__ void store_bf16_16x32_coalesced_16b(
    std::uint16_t* chunk_head_base,
    int row_stride_elems,
    int valid_rows,
    int tr, int tc, int lane,
    vec4_bf16 b0, vec4_bf16 b1) {
    vec2_uint u0{}, u1{};
    __builtin_memcpy(&u0, &b0, 8u);
    __builtin_memcpy(&u1, &b1, 8u);
    const int rm = lane >> 2;
    const int blk8 = lane & 3;
    const int g_lo = (blk8 & 1) * 2;
    const int src_lo = (g_lo << 4) | rm;
    const int src_hi = ((g_lo + 1) << 4) | rm;
    const bool hi_tile = (blk8 >= 2);
    const std::uint32_t a0 = bpermute_u32(u0[0], src_lo);
    const std::uint32_t a1 = bpermute_u32(u0[1], src_lo);
    const std::uint32_t a2 = bpermute_u32(u0[0], src_hi);
    const std::uint32_t a3 = bpermute_u32(u0[1], src_hi);
    const std::uint32_t c0 = bpermute_u32(u1[0], src_lo);
    const std::uint32_t c1 = bpermute_u32(u1[1], src_lo);
    const std::uint32_t c2 = bpermute_u32(u1[0], src_hi);
    const std::uint32_t c3 = bpermute_u32(u1[1], src_hi);
    const vec4_uint out{
        hi_tile ? c0 : a0, hi_tile ? c1 : a1,
        hi_tile ? c2 : a2, hi_tile ? c3 : a3};
    const int row_m = tr * 16 + rm;
    if (row_m < valid_rows) {
        std::uint16_t* ptr =
            chunk_head_base + static_cast<std::uint32_t>(row_m * row_stride_elems + tc * 32 + blk8 * 8);
        global_store_v4u(ptr, out);
    }
}

// Coalesced 8B store of a [16, 32] BF16 tile held in (r = lane & 15, g = lane >> 4)
// (4 adjacent lanes -> 32B contiguous, 0 LDS, 0 barriers!).
__device__ __forceinline__ void store_bf16_16x32_coalesced_8b(
    std::uint16_t* chunk_head_base,
    int row_stride_elems,
    int valid_rows,
    int tr, int tc, int lane,
    vec4_bf16 b0, vec4_bf16 b1) {
    vec2_uint u0{}, u1{};
    __builtin_memcpy(&u0, &b0, 8u);
    __builtin_memcpy(&u1, &b1, 8u);
    const int rm = lane >> 2;
    const int gd = lane & 3;
    const int src_lane = (gd << 4) | rm;
    const vec2_uint p0{bpermute_u32(u0[0], src_lane), bpermute_u32(u0[1], src_lane)};
    const vec2_uint p1{bpermute_u32(u1[0], src_lane), bpermute_u32(u1[1], src_lane)};
    const int row_m = tr * 16 + rm;
    if (row_m < valid_rows) {
        std::uint16_t* ptr =
            chunk_head_base + static_cast<std::uint32_t>(row_m * row_stride_elems + tc * 32 + gd * 4);
        global_store_v2u(ptr, p0);
        global_store_v2u(ptr + 16, p1);
    }
}

// Zero-byte-overhead XOR bank-swizzle helpers for [16, 128] BF16 LDS tiles (silicon-verified
// swiz_diff=0 with ds_read_m32x16_bf16 — 0% BC on matrix reads, 0 ds_bpermute, 0 v_bfi!).
inline constexpr int kBwdSwiz128Elems = 2048;  // 16 * 128 BF16 = 4,096 B
inline constexpr int kBwdAgMmacStride = 40;    // 40 BF16 = 80 B (16B aligned, 0%-BC ds_read_m32x16)

__device__ __forceinline__ unsigned bwd_swiz_row_mask(int row) {
    return ((static_cast<unsigned>(row) & 1u) << 2) | ((static_cast<unsigned>(row) >> 1) & 3u);
}

__device__ __forceinline__ unsigned bwd_swiz128_elem_blk8(int row, int blk8) {
    return static_cast<unsigned>(row) * 128u +
           ((static_cast<unsigned>(blk8) ^ bwd_swiz_row_mask(row)) << 3);
}

__device__ __forceinline__ unsigned bwd_swiz128_elem_blk4(int row, int col_blk4) {
    const unsigned blk8 = static_cast<unsigned>(col_blk4) >> 1;
    const unsigned half = static_cast<unsigned>(col_blk4) & 1u;
    return static_cast<unsigned>(row) * 128u +
           (((blk8 ^ bwd_swiz_row_mask(row)) << 1) + half) * 4u;
}

__device__ __forceinline__ Bf16x8 bwd_read_m32x16_swiz128(
    const std::uint16_t* tile16x128, int tc, int lane) {
    const int rm = lane >> 2;
    const int blk8 = lane & 3;
    return prim::ds_read_m32x16_bf16(tile16x128 + bwd_swiz128_elem_blk8(rm, tc * 4 + blk8));
}

__device__ __forceinline__ unsigned bwd_swiz32_elem_blk8(int row, int blk8) {
    return static_cast<unsigned>(row) * 32u +
           ((static_cast<unsigned>(blk8) ^ ((static_cast<unsigned>(row) >> 1) & 3u)) << 3);
}

__device__ __forceinline__ unsigned bwd_swiz32_elem_blk4(int row, int col_blk4) {
    const unsigned blk8 = static_cast<unsigned>(col_blk4) >> 1;
    const unsigned half = static_cast<unsigned>(col_blk4) & 1u;
    return static_cast<unsigned>(row) * 32u +
           ((blk8 ^ ((static_cast<unsigned>(row) >> 1) & 3u)) << 3) + (half << 2);
}

#if defined(__gfx938__)
template <int ImmByteOff = 0>
__device__ __forceinline__ Bf16x8 bwd_ds_read_matrix_format_bf16_gfx938(const void* lds_base_ptr) {
    Bf16x8 out{};
    auto* ptr = (__attribute__((address_space(3))) short*)const_cast<void*>(lds_base_ptr);
    out.i16x8 = __builtin_hcu_ds_read_matrix_format_bf16(ptr, ImmByteOff, 2, 1, 0);
    return out;
}

__device__ __forceinline__ Bf16x8 bwd_read_mls_a_gfx938(const std::uint16_t* tile32x32, int wr) {
    return (wr == 0)
        ? prim::ds_read_matrix_trans_format_bf16_gfx938<0>(tile32x32)
        : prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(tile32x32);
}

__device__ __forceinline__ Bf16x8 bwd_read_mls_t_a_gfx938(
    const std::uint16_t* tile32x32, int wr, int lane) {
    return prim::ds_read_mt16x32_bf16_alt2_gfx938(tile32x32 + wr * 512 + lane * 8);
}

// Helper: [32, 32] (swiz32) @ [32, 128] (gfx938 MLS-t) -> [16, 32] FP32 (0% BC, 0 swiz VALU!)
__device__ __forceinline__ void matmul_32x32_32x128_8wave_swiz32_mlst_gfx938(
    const std::uint16_t (&mat)[2][512],
    const std::uint16_t (&rhs_mls)[4][1024],
    int tr, int tc, int r, int g,
    vec4_fp32& out0, vec4_fp32& out1) {
    vec4_bf16 ma0{}, ma1{};
    __builtin_memcpy(&ma0, &mat[tr][bwd_swiz32_elem_blk4(r, g)], 8u);
    const Bf16x8 rb0 = bwd_ds_read_matrix_format_bf16_gfx938<0>(rhs_mls[tc]);
    __builtin_memcpy(&ma1, &mat[tr][bwd_swiz32_elem_blk4(r, 4 + g)], 8u);
    const Bf16x8 rb1 = bwd_ds_read_matrix_format_bf16_gfx938<1024>(rhs_mls[tc]);
    prim::wait_lgkmcnt<2>();
    vec4_fp32 c0 = detail::mmac_bf16(ma0, rb0.b16x4[0], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    vec4_fp32 c1 = detail::mmac_bf16(ma0, rb0.b16x4[1], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    prim::wait_lgkmcnt<0>();
    c0 = detail::mmac_bf16(ma1, rb1.b16x4[0], c0);
    c1 = detail::mmac_bf16(ma1, rb1.b16x4[1], c1);
    out0 = c0;
    out1 = c1;
}

// Helper: 8-wave state update dh_reg = scale_prev * dh_reg + lhs_mls^T @ rhs_swiz128 (0% BC!)
__device__ __forceinline__ void update_dh_8wave_mlst_swiz128_gfx938(
    vec4_fp32 (&dh_reg)[2][4],
    const std::uint16_t (&lhs_mls)[4][1024],
    const std::uint16_t (&rhs)[2][kBwdSwiz128Elems],
    float scale_prev,
    int wk, int wv, int lane) {
    if (scale_prev != 1.0F) {
        const vec2_fp32 sp2{scale_prev, scale_prev};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int vs = 0; vs < 4; ++vs) {
                dh_reg[ks][vs] = detail::pk_mul4_s(dh_reg[ks][vs], sp2);
            }
    }
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        const Bf16x8 la = (kt == 0)
            ? bwd_ds_read_matrix_format_bf16_gfx938<0>(lhs_mls[wk])
            : bwd_ds_read_matrix_format_bf16_gfx938<1024>(lhs_mls[wk]);
        const Bf16x8 rb0 = bwd_read_m32x16_swiz128(rhs[kt], wv * 2 + 0, lane);
        const Bf16x8 rb1 = bwd_read_m32x16_swiz128(rhs[kt], wv * 2 + 1, lane);
        prim::wait_lgkmcnt<1>();
        dh_reg[0][0] = detail::mmac_bf16(la.b16x4[0], rb0.b16x4[0], dh_reg[0][0]);
        dh_reg[0][1] = detail::mmac_bf16(la.b16x4[0], rb0.b16x4[1], dh_reg[0][1]);
        dh_reg[1][0] = detail::mmac_bf16(la.b16x4[1], rb0.b16x4[0], dh_reg[1][0]);
        dh_reg[1][1] = detail::mmac_bf16(la.b16x4[1], rb0.b16x4[1], dh_reg[1][1]);
        prim::wait_lgkmcnt<0>();
        dh_reg[0][2] = detail::mmac_bf16(la.b16x4[0], rb1.b16x4[0], dh_reg[0][2]);
        dh_reg[0][3] = detail::mmac_bf16(la.b16x4[0], rb1.b16x4[1], dh_reg[0][3]);
        dh_reg[1][2] = detail::mmac_bf16(la.b16x4[1], rb1.b16x4[0], dh_reg[1][2]);
        dh_reg[1][3] = detail::mmac_bf16(la.b16x4[1], rb1.b16x4[1], dh_reg[1][3]);
    }
}
#endif

// Helper: [32, 32] (swiz16x32) @ [32, 128] (swiz128) -> [16, 32] FP32 (0 ds_bpermute, 0% BC!)
__device__ __forceinline__ void matmul_32x32_32x128_8wave_swiz128(
    const std::uint16_t (&mat)[2][512],
    const std::uint16_t (&rhs)[2][kBwdSwiz128Elems],
    int tr, int tc, int lane, int r, int g,
    vec4_fp32& out0, vec4_fp32& out1) {
    vec4_bf16 ma0{}, ma1{};
    __builtin_memcpy(&ma0, &mat[tr][swiz16x32_c4(r, g)], 8u);
    const Bf16x8 rb0 = bwd_read_m32x16_swiz128(rhs[0], tc, lane);
    __builtin_memcpy(&ma1, &mat[tr][swiz16x32_c4(r, 4 + g)], 8u);
    const Bf16x8 rb1 = bwd_read_m32x16_swiz128(rhs[1], tc, lane);
    prim::wait_lgkmcnt<2>();
    vec4_fp32 c0 = detail::mmac_bf16(ma0, rb0.b16x4[0], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    vec4_fp32 c1 = detail::mmac_bf16(ma0, rb0.b16x4[1], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    prim::wait_lgkmcnt<0>();
    c0 = detail::mmac_bf16(ma1, rb1.b16x4[0], c0);
    c1 = detail::mmac_bf16(ma1, rb1.b16x4[1], c1);
    out0 = detail::mmac_to_contig_f32x4(c0, r, g);
    out1 = detail::mmac_to_contig_f32x4(c1, r, g);
}

__device__ __forceinline__ Bf16x8 bwd_read_m32x16_swiz32(
    const std::uint16_t* tile16x32, int lane) {
    const int rm = lane >> 2;
    const int blk8 = lane & 3;
    return prim::ds_read_m32x16_bf16(tile16x32 + bwd_swiz32_elem_blk8(rm, blk8));
}

__device__ __forceinline__ void load_32x128_8wave_to_lds_swiz128(
    std::uint16_t (&dst_lds)[2][kBwdSwiz128Elems],
    const std::uint16_t* src_base,
    int row_stride_elems,
    int valid_rows,
    int wave,
    int lane) {
    const int th = wave >> 2;
    const int cb = wave & 3;
    const int row_in_t = lane >> 2;
    const int c8 = lane & 3;
    const int row = th * 16 + row_in_t;
    vec4_uint v{0u, 0u, 0u, 0u};
    if (row < valid_rows) {
        const std::uint16_t* ptr =
            src_base + static_cast<std::int64_t>(row) * row_stride_elems + cb * 32 + c8 * 8;
        v = global_load_v4u(ptr);
    }
    __builtin_memcpy(&dst_lds[th][bwd_swiz128_elem_blk8(row_in_t, cb * 4 + c8)], &v, 16u);
}

// Helper: [32, 32] (swiz32) @ [32, 128] (swiz128) -> [16, 32] FP32 (0 ds_bpermute, 0 v_bfi!)
__device__ __forceinline__ void matmul_32x32_32x128_8wave_swiz32(
    const std::uint16_t (&mat)[2][512],
    const std::uint16_t (&rhs)[2][kBwdSwiz128Elems],
    int tr, int tc, int lane, int r, int g,
    vec4_fp32& out0, vec4_fp32& out1) {
    vec4_bf16 ma0{}, ma1{};
    __builtin_memcpy(&ma0, &mat[tr][bwd_swiz32_elem_blk4(r, g)], 8u);
    const Bf16x8 rb0 = bwd_read_m32x16_swiz128(rhs[0], tc, lane);
    __builtin_memcpy(&ma1, &mat[tr][bwd_swiz32_elem_blk4(r, 4 + g)], 8u);
    const Bf16x8 rb1 = bwd_read_m32x16_swiz128(rhs[1], tc, lane);
    prim::wait_lgkmcnt<2>();
    vec4_fp32 c0 = detail::mmac_bf16(ma0, rb0.b16x4[0], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    vec4_fp32 c1 = detail::mmac_bf16(ma0, rb0.b16x4[1], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    prim::wait_lgkmcnt<0>();
    c0 = detail::mmac_bf16(ma1, rb1.b16x4[0], c0);
    c1 = detail::mmac_bf16(ma1, rb1.b16x4[1], c1);
    out0 = detail::mmac_to_contig_f32x4(c0, r, g);
    out1 = detail::mmac_to_contig_f32x4(c1, r, g);
}

// Helper: [32, 32]^T (swiz32) @ [32, 128] (plain 0%-BC) -> [16, 32] FP32 (0% BC, 0 swiz VALU!)
__device__ __forceinline__ void matmul_32x32T_32x128_8wave_swiz32_plain(
    const std::uint16_t (&mat)[2][512],
    const std::uint16_t (&rhs_plain)[2][4][512],
    int tr, int tc, int lane, int r, int g,
    vec4_fp32& out0, vec4_fp32& out1) {
    const Bf16x8 mt0 = bwd_read_m32x16_swiz32(mat[0], lane);
    const Bf16x8 rb0 = prim::ds_read_m32x16_bf16(&rhs_plain[0][tc][lane * 8]);
    const Bf16x8 mt1 = bwd_read_m32x16_swiz32(mat[1], lane);
    const Bf16x8 rb1 = prim::ds_read_m32x16_bf16(&rhs_plain[1][tc][lane * 8]);
    prim::wait_lgkmcnt<2>();
    const vec4_bf16 ma0 = (tr == 0) ? mt0.b16x4[0] : mt0.b16x4[1];
    vec4_fp32 c0 = detail::mmac_bf16(ma0, rb0.b16x4[0], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    vec4_fp32 c1 = detail::mmac_bf16(ma0, rb0.b16x4[1], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    prim::wait_lgkmcnt<0>();
    const vec4_bf16 ma1 = (tr == 0) ? mt1.b16x4[0] : mt1.b16x4[1];
    c0 = detail::mmac_bf16(ma1, rb1.b16x4[0], c0);
    c1 = detail::mmac_bf16(ma1, rb1.b16x4[1], c1);
    out0 = detail::mmac_to_contig_f32x4(c0, r, g);
    out1 = detail::mmac_to_contig_f32x4(c1, r, g);
}

#if defined(__gfx938__)
// Helper: 8-wave state update dh_reg = scale_prev * dh_reg + lhs_mls^T @ rhs_plain (0% BC on BOTH!)
__device__ __forceinline__ void update_dh_8wave_mlst_plain_gfx938(
    vec4_fp32 (&dh_reg)[2][4],
    const std::uint16_t (&lhs_mls)[4][1024],
    const std::uint16_t (&rhs_plain)[2][4][512],
    float scale_prev,
    int wk, int wv, int lane) {
    if (scale_prev != 1.0F) {
        const vec2_fp32 sp2{scale_prev, scale_prev};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int vs = 0; vs < 4; ++vs) {
                dh_reg[ks][vs] = detail::pk_mul4_s(dh_reg[ks][vs], sp2);
            }
    }
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        const Bf16x8 la = (kt == 0)
            ? bwd_ds_read_matrix_format_bf16_gfx938<0>(lhs_mls[wk])
            : bwd_ds_read_matrix_format_bf16_gfx938<1024>(lhs_mls[wk]);
        const Bf16x8 rb0 = prim::ds_read_m32x16_bf16(&rhs_plain[kt][wv * 2 + 0][lane * 8]);
        const Bf16x8 rb1 = prim::ds_read_m32x16_bf16(&rhs_plain[kt][wv * 2 + 1][lane * 8]);
        prim::wait_lgkmcnt<1>();
        dh_reg[0][0] = detail::mmac_bf16(la.b16x4[0], rb0.b16x4[0], dh_reg[0][0]);
        dh_reg[0][1] = detail::mmac_bf16(la.b16x4[0], rb0.b16x4[1], dh_reg[0][1]);
        dh_reg[1][0] = detail::mmac_bf16(la.b16x4[1], rb0.b16x4[0], dh_reg[1][0]);
        dh_reg[1][1] = detail::mmac_bf16(la.b16x4[1], rb0.b16x4[1], dh_reg[1][1]);
        prim::wait_lgkmcnt<0>();
        dh_reg[0][2] = detail::mmac_bf16(la.b16x4[0], rb1.b16x4[0], dh_reg[0][2]);
        dh_reg[0][3] = detail::mmac_bf16(la.b16x4[0], rb1.b16x4[1], dh_reg[0][3]);
        dh_reg[1][2] = detail::mmac_bf16(la.b16x4[1], rb1.b16x4[0], dh_reg[1][2]);
        dh_reg[1][3] = detail::mmac_bf16(la.b16x4[1], rb1.b16x4[1], dh_reg[1][3]);
    }
}
#endif

// Helper: [32, 32]^T (swiz32) @ [32, 128] (swiz128) -> [16, 32] FP32 (0% BC on BOTH matrix reads!)
__device__ __forceinline__ void matmul_32x32T_32x128_8wave_swiz32(
    const std::uint16_t (&mat)[2][512],
    const std::uint16_t (&rhs)[2][kBwdSwiz128Elems],
    int tr, int tc, int lane, int r, int g,
    vec4_fp32& out0, vec4_fp32& out1) {
    const Bf16x8 mt0 = bwd_read_m32x16_swiz32(mat[0], lane);
    const Bf16x8 rb0 = bwd_read_m32x16_swiz128(rhs[0], tc, lane);
    const Bf16x8 mt1 = bwd_read_m32x16_swiz32(mat[1], lane);
    const Bf16x8 rb1 = bwd_read_m32x16_swiz128(rhs[1], tc, lane);
    prim::wait_lgkmcnt<2>();
    const vec4_bf16 ma0 = (tr == 0) ? mt0.b16x4[0] : mt0.b16x4[1];
    vec4_fp32 c0 = detail::mmac_bf16(ma0, rb0.b16x4[0], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    vec4_fp32 c1 = detail::mmac_bf16(ma0, rb0.b16x4[1], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    prim::wait_lgkmcnt<0>();
    const vec4_bf16 ma1 = (tr == 0) ? mt1.b16x4[0] : mt1.b16x4[1];
    c0 = detail::mmac_bf16(ma1, rb1.b16x4[0], c0);
    c1 = detail::mmac_bf16(ma1, rb1.b16x4[1], c1);
    out0 = detail::mmac_to_contig_f32x4(c0, r, g);
    out1 = detail::mmac_to_contig_f32x4(c1, r, g);
}

// Helper: 8-wave state update dh_reg = scale_prev * dh_reg + lhs^T @ rhs (both swiz128, 0% BC!)
__device__ __forceinline__ void update_dh_8wave_swiz128(
    vec4_fp32 (&dh_reg)[2][4],
    const std::uint16_t (&lhs)[2][kBwdSwiz128Elems],
    const std::uint16_t (&rhs)[2][kBwdSwiz128Elems],
    float scale_prev,
    int wk, int wv, int lane) {
    if (scale_prev != 1.0F) {
        const vec2_fp32 sp2{scale_prev, scale_prev};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int vs = 0; vs < 4; ++vs) {
                dh_reg[ks][vs] = detail::pk_mul4_s(dh_reg[ks][vs], sp2);
            }
    }
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        const Bf16x8 la = bwd_read_m32x16_swiz128(lhs[kt], wk, lane);
        const Bf16x8 rb0 = bwd_read_m32x16_swiz128(rhs[kt], wv * 2 + 0, lane);
        const Bf16x8 rb1 = bwd_read_m32x16_swiz128(rhs[kt], wv * 2 + 1, lane);
        prim::wait_lgkmcnt<1>();
        dh_reg[0][0] = detail::mmac_bf16(la.b16x4[0], rb0.b16x4[0], dh_reg[0][0]);
        dh_reg[0][1] = detail::mmac_bf16(la.b16x4[0], rb0.b16x4[1], dh_reg[0][1]);
        dh_reg[1][0] = detail::mmac_bf16(la.b16x4[1], rb0.b16x4[0], dh_reg[1][0]);
        dh_reg[1][1] = detail::mmac_bf16(la.b16x4[1], rb0.b16x4[1], dh_reg[1][1]);
        prim::wait_lgkmcnt<0>();
        dh_reg[0][2] = detail::mmac_bf16(la.b16x4[0], rb1.b16x4[0], dh_reg[0][2]);
        dh_reg[0][3] = detail::mmac_bf16(la.b16x4[0], rb1.b16x4[1], dh_reg[0][3]);
        dh_reg[1][2] = detail::mmac_bf16(la.b16x4[1], rb1.b16x4[0], dh_reg[1][2]);
        dh_reg[1][3] = detail::mmac_bf16(la.b16x4[1], rb1.b16x4[1], dh_reg[1][3]);
    }
}

// Load [32, 128] BF16 matrix into [2][4][512] LDS using 8 waves with 0%-conflict XOR swizzle.
__device__ __forceinline__ void load_32x128_8wave_to_lds_swiz(
    std::uint16_t (&dst_lds)[2][4][512],
    const std::uint16_t* src_base,
    int row_stride_elems,
    int valid_rows,
    int wave,
    int lane) {
    const int th = wave >> 2;
    const int cb = wave & 3;
    const int row_in_t = lane >> 2;
    const int c8 = lane & 3;
    const int row = th * 16 + row_in_t;
    vec4_uint v{0u, 0u, 0u, 0u};
    if (row < valid_rows) {
        const std::uint16_t* ptr =
            src_base + static_cast<std::int64_t>(row) * row_stride_elems + cb * 32 + c8 * 8;
        v = global_load_v4u(ptr);
    }
    swiz16x32_store_16b(&dst_lds[th][cb][0], row_in_t, c8, v);
}

// Load [32, 128] BF16 matrix into [2][4][512] LDS using 8 waves (512 thr, 0 flat_*).
__device__ __forceinline__ void load_32x128_8wave_to_lds(
    std::uint16_t (&dst_lds)[2][4][512],
    const std::uint16_t* src_base,
    int row_stride_elems,
    int valid_rows,
    int wave,
    int lane) {
    const int th = wave >> 2;             // 0..1
    const int cb = wave & 3;              // 0..3
    const int row_in_t = lane >> 2;       // 0..15
    const int col_in_t = (lane & 3) * 8;  // 0, 8, 16, 24
    const int row = th * 16 + row_in_t;
    vec4_uint v{0u, 0u, 0u, 0u};
    if (row < valid_rows) {
        const std::uint16_t* ptr =
            src_base + static_cast<std::int64_t>(row) * row_stride_elems + cb * 32 + col_in_t;
        v = global_load_v4u(ptr);
    }
    __builtin_memcpy(&dst_lds[th][cb][lane * 8], &v, 16u);
}

// ============================================================================
// Stage 1: AG + S_qk + S_kk (4 waves / 256 thr, 16 KiB LDS -> 4 CTAs/CU)
// ============================================================================
struct BwdAgArgs {
    const std::uint16_t* q_ptr;
    const std::uint16_t* k_ptr;
    const float* raw_g_ptr;
    const float* beta_ptr;
    const std::int64_t* cu_seqlens_ptr;
    const std::int64_t* chunk_offsets_ptr;
    std::uint16_t* a_out_ptr;
    float* g_out_ptr;
    std::uint16_t* s_qk_out_ptr;
    std::uint16_t* s_kk_out_ptr;
    int num_tokens;
    int num_sequences;
    int num_query_heads;
    int num_value_heads;
    int total_chunks;
    int is_varlen;
};

struct alignas(16) BwdAgPhaseALds {
    std::uint16_t k_lds[32 * 128];  // 8,192 B (XOR bank-swizzled)
    std::uint16_t q_lds[32 * 128];  // 8,192 B (XOR bank-swizzled)
};

struct alignas(16) BwdAgPhaseBLds {
    float gram[6 * 256];                          // 6,144 B: up to 2 heads x (G00, G10, G11)
    std::uint16_t wave_mmac[4 * 16 * kBwdAgMmacStride]; // 5,120 B: 4 x [16, 40] BF16 (0%-BC stride=40)
    float a00_share[2 * 256];                     // 2,048 B: 2-wave parallel a00 handoff (up to 2 heads)
};

union alignas(16) BwdAgLds {
    BwdAgPhaseALds a;
    BwdAgPhaseBLds b;
};
static_assert(sizeof(BwdAgLds) == 16384u, "BWD Stage 1 AG LDS must be <= 16 KiB (4 CTAs/CU)");

__device__ __forceinline__ unsigned ag_swiz_blk8(int row, int blk8) {
    return static_cast<unsigned>(row) * 16u + (static_cast<unsigned>(blk8) ^ static_cast<unsigned>(row & 7));
}

__device__ __forceinline__ unsigned ag_swiz_blk4(int row, int blk4) {
    const unsigned b8 = static_cast<unsigned>(blk4) >> 1;
    const unsigned half = static_cast<unsigned>(blk4) & 1u;
    return static_cast<unsigned>(row) * 32u + ((b8 ^ static_cast<unsigned>(row & 7)) << 1) + half;
}

__device__ __forceinline__ vec4_bf16 ag_load_qk_lds4(
    const std::uint16_t* base, int row, int k_step, int g) {
    const unsigned idx4 = ag_swiz_blk4(row, (k_step >> 2) + g);
    vec4_bf16 out{};
    __builtin_memcpy(&out, base + idx4 * 4u, 8u);
    return out;
}

__device__ __forceinline__ void ag_load_32x128_swiz(
    std::uint16_t* dst_lds,
    const std::uint16_t* src_base,
    int row_stride_elems,
    int valid_rows,
    int wave,
    int lane) {
    const int r_in_iter = lane >> 4;
    const int blk8 = lane & 15;
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int row = wave * 8 + iter * 4 + r_in_iter;
        vec4_uint v{0u, 0u, 0u, 0u};
        if (row < valid_rows) {
            const std::uint16_t* ptr =
                src_base + static_cast<std::int64_t>(row) * row_stride_elems + blk8 * 8;
            if ((reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u) {
                v = global_load_v4u(ptr);
            } else {
                const auto* gptr = as_g1_const(ptr);
                std::uint16_t tmp[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) tmp[i] = gptr[i];
                __builtin_memcpy(&v, tmp, 16u);
            }
        }
        const unsigned dst_blk = ag_swiz_blk8(row, blk8);
        __builtin_memcpy(dst_lds + dst_blk * 8u, &v, 16u);
    }
}

__device__ __forceinline__ vec4_fp32 bwd_ag_diag4_inv_dpp(
    int r4, std::uint32_t m_diag4, vec4_fp32 neg_l) {
#pragma clang fp contract(off)
    const std::uint32_t m_gt0 = detail::mask_gt_i32(r4, 0);
    const std::uint32_t m_gt1 = detail::mask_gt_i32(r4, 1);
    const std::uint32_t m_gt2 = detail::mask_gt_i32(r4, 2);
    const float nl0 = detail::f32_mask(m_gt0, neg_l[0]);
    const float nl1 = detail::f32_mask(m_gt1, neg_l[1]);
    const float nl2 = detail::f32_mask(m_gt2, neg_l[2]);
    float a0 = nl0;
    float a1 = nl1;
    const float a2 = nl2;
#if defined(__HIP_DEVICE_COMPILE__)
    const float a10 = __int_as_float(
        __builtin_amdgcn_update_dpp(0, __float_as_int(a0), 0x55, 15, 15, true));
    a0 = fmaf(nl1, a10, a0);
    const float a20 = __int_as_float(
        __builtin_amdgcn_update_dpp(0, __float_as_int(a0), 0xAA, 15, 15, true));
    const float a21 = __int_as_float(
        __builtin_amdgcn_update_dpp(0, __float_as_int(a1), 0xAA, 15, 15, true));
    a0 = fmaf(nl2, a20, a0);
    a1 = fmaf(nl2, a21, a1);
    asm volatile("" : "+v"(a0), "+v"(a1));
#endif
    return vec4_fp32{
        detail::f32_mask(m_diag4, detail::f32_sel(detail::mask_eq_i32(r4, 0), 1.0F, a0)),
        detail::f32_mask(m_diag4, detail::f32_sel(detail::mask_eq_i32(r4, 1), 1.0F, detail::f32_mask(m_gt1, a1))),
        detail::f32_mask(m_diag4, detail::f32_sel(detail::mask_eq_i32(r4, 2), 1.0F, detail::f32_mask(m_gt2, a2))),
        detail::f32_mask(m_diag4, detail::f32_mask(detail::mask_eq_i32(r4, 3), 1.0F))};
}

__device__ __forceinline__ vec4_fp32 bwd_ag_matmul_16x16_split_bf16(
    vec4_fp32 lhs, vec4_fp32 rhs, std::uint16_t* wave_lds, int lane, int r, int g) {
#pragma clang fp contract(off)
    vec4_bf16 a_hi, a_lo, b_hi, b_lo;
    detail::split_f32x4_bf16(lhs, a_hi, a_lo);
    detail::split_f32x4_bf16(rhs, b_hi, b_lo);
    __builtin_memcpy(wave_lds + r * kBwdAgMmacStride + g * 4, &b_hi, 8u);
    __builtin_memcpy(wave_lds + r * kBwdAgMmacStride + 16 + g * 4, &b_lo, 8u);
    prim::wait_lgkmcnt<0>();
    const Bf16x8 b_frag = prim::ds_read_m32x16_bf16(
        wave_lds + (lane >> 2) * kBwdAgMmacStride + (lane & 3) * 8);
    prim::wait_lgkmcnt<0>();
    vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
    acc = detail::mmac_bf16(a_hi, b_frag.b16x4[0], acc);
    acc = detail::mmac_bf16(a_hi, b_frag.b16x4[1], acc);
    acc = detail::mmac_bf16(a_lo, b_frag.b16x4[0], acc);
    return detail::mmac_to_contig_f32x4(acc, r, g);
}

__device__ __forceinline__ vec4_fp32 bwd_ag_block_expand_split_bf16(
    vec4_fp32 a_cur, vec4_fp32 nl_off, std::uint16_t* wave_lds, int lane, int r, int g) {
#pragma clang fp contract(off)
    vec4_bf16 a_hi, a_lo, nl_hi, nl_lo;
    detail::split_f32x4_bf16(a_cur, a_hi, a_lo);
    detail::split_f32x4_bf16(nl_off, nl_hi, nl_lo);
    __builtin_memcpy(wave_lds + r * kBwdAgMmacStride + g * 4, &nl_hi, 8u);
    __builtin_memcpy(wave_lds + r * kBwdAgMmacStride + 16 + g * 4, &nl_lo, 8u);
    prim::wait_lgkmcnt<0>();
    const Bf16x8 nl_frag = prim::ds_read_m32x16_bf16(
        wave_lds + (lane >> 2) * kBwdAgMmacStride + (lane & 3) * 8);
    prim::wait_lgkmcnt<0>();
    vec4_fp32 t_acc{0.0F, 0.0F, 0.0F, 0.0F};
    t_acc = detail::mmac_bf16(a_hi, nl_frag.b16x4[0], t_acc);
    t_acc = detail::mmac_bf16(a_hi, nl_frag.b16x4[1], t_acc);
    t_acc = detail::mmac_bf16(a_lo, nl_frag.b16x4[0], t_acc);
    const vec4_fp32 t_c = detail::mmac_to_contig_f32x4(t_acc, r, g);

    vec4_bf16 t_hi, t_lo;
    detail::split_f32x4_bf16(t_c, t_hi, t_lo);
    __builtin_memcpy(wave_lds + r * kBwdAgMmacStride + g * 4, &a_hi, 8u);
    __builtin_memcpy(wave_lds + r * kBwdAgMmacStride + 16 + g * 4, &a_lo, 8u);
    prim::wait_lgkmcnt<0>();
    const Bf16x8 a_frag = prim::ds_read_m32x16_bf16(
        wave_lds + (lane >> 2) * kBwdAgMmacStride + (lane & 3) * 8);
    prim::wait_lgkmcnt<0>();
    vec4_fp32 d_acc{0.0F, 0.0F, 0.0F, 0.0F};
    d_acc = detail::mmac_bf16(t_hi, a_frag.b16x4[0], d_acc);
    d_acc = detail::mmac_bf16(t_hi, a_frag.b16x4[1], d_acc);
    d_acc = detail::mmac_bf16(t_lo, a_frag.b16x4[0], d_acc);
    const vec4_fp32 d_c = detail::mmac_to_contig_f32x4(d_acc, r, g);
    return vec4_fp32{a_cur[0] + d_c[0], a_cur[1] + d_c[1], a_cur[2] + d_c[2], a_cur[3] + d_c[3]};
}

__device__ __forceinline__ vec4_bf16 bwd_ag_enforce_unit_lower_diag16(
    vec4_bf16 v, int r, int g) {
    constexpr std::uint32_t kBf16One = 0x3F80u;
    const int col0 = g * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = col0 + j;
        const std::uint32_t m_lt = detail::mask_gt_i32(r, c);
        const std::uint32_t m_eq = detail::mask_eq_i32(r, c);
        v[j] = static_cast<unsigned short>(
            detail::bfi_u32(m_eq, kBf16One, m_lt & static_cast<std::uint32_t>(v[j])));
    }
    return v;
}

__device__ __forceinline__ vec4_fp32 bwd_ag_invert_16x16_diag(
    vec4_fp32 g_diag, float beta_row, std::uint16_t* wave_lds, int lane, int r, int g) {
#pragma clang fp contract(off)
    const int r4 = r & 3;
    const int g_blk = r >> 2;
    const std::uint32_t m_diag4 = detail::mask_eq_i32(g_blk, g);
    const vec4_fp32 nl{
        -beta_row * g_diag[0], -beta_row * g_diag[1],
        -beta_row * g_diag[2], -beta_row * g_diag[3]};
    vec4_fp32 a_cur = bwd_ag_diag4_inv_dpp(r4, m_diag4, nl);

    const std::uint32_t m_off8 = detail::mask_eq_i32(g_blk & 1, 1) & detail::mask_eq_i32(g, g_blk - 1);
    const vec4_fp32 nl_off8{
        detail::f32_mask(m_off8, nl[0]), detail::f32_mask(m_off8, nl[1]),
        detail::f32_mask(m_off8, nl[2]), detail::f32_mask(m_off8, nl[3])};
    a_cur = bwd_ag_block_expand_split_bf16(a_cur, nl_off8, wave_lds, lane, r, g);

    const std::uint32_t m_off16 = detail::mask_gt_i32(g_blk, 1) & detail::mask_gt_i32(2, g);
    const vec4_fp32 nl_off16{
        detail::f32_mask(m_off16, nl[0]), detail::f32_mask(m_off16, nl[1]),
        detail::f32_mask(m_off16, nl[2]), detail::f32_mask(m_off16, nl[3])};
    return bwd_ag_block_expand_split_bf16(a_cur, nl_off16, wave_lds, lane, r, g);
}

// PhaseBMode: 0 = GQA>=3 per-wave head loop, 1 = 2-wave parallel (gqa<=2, 1 head/CTA),
//             2 = 2-head packed 4-wave parallel (gqa==1, even nqh, 2 heads/CTA -> 100% Phase B wave util)
template <bool ComputeAG, int PhaseBMode = 0>
__global__ __launch_bounds__(256, 4)
void bwd_ag_qk_kk_gfx938_kernel(BwdAgArgs args) {
#pragma clang fp contract(off)
#if defined(__gfx936__) || defined(__gfx938__)
    __shared__ BwdAgLds lds;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = prim::readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;

    const int chunk_idx = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int hq_base = prim::readfirstlane(
        (PhaseBMode == 2) ? (static_cast<int>(blockIdx.y) * 2) : static_cast<int>(blockIdx.y));
    if (chunk_idx >= args.total_chunks || hq_base >= args.num_query_heads) return;

    std::int64_t tok0 = 0;
    int valid_rows = 32;
    resolve_chunk_bounds(
        chunk_idx, args.is_varlen, args.num_tokens, args.num_sequences,
        args.cu_seqlens_ptr, args.chunk_offsets_ptr, tok0, valid_rows);
    tok0 = detail::readfirstlane_i64(tok0);
    valid_rows = prim::readfirstlane(valid_rows);
    if (valid_rows <= 0) return;

    const int qk_stride = args.num_query_heads * 128;
    const int tile_row_base = (wave == 0) ? 0 : 16;
    const int tile_col_base = (wave >= 2) ? 16 : 0;
    const int row_id = tile_row_base + r;
    const int col0 = tile_col_base + g * 4;

    constexpr int kHeadsPerCta = (PhaseBMode == 2) ? 2 : 1;
    vec4_fp32 kk_h0{0.0F, 0.0F, 0.0F, 0.0F};
    vec4_fp32 kk_h1{0.0F, 0.0F, 0.0F, 0.0F};

#pragma unroll 1
    for (int hp = 0; hp < kHeadsPerCta; ++hp) {
        const int hq = hq_base + hp;
        if (hp > 0) prim::s_barrier();
        const std::uint16_t* k_chunk = args.k_ptr + tok0 * qk_stride + static_cast<std::int64_t>(hq) * 128LL;
        const std::uint16_t* q_chunk = args.q_ptr + tok0 * qk_stride + static_cast<std::int64_t>(hq) * 128LL;

        // 4-wave balanced Phase A: wave 0 -> (0,0) KK+QK, wave 1 -> (1,0) KK+QK,
        //                          wave 2 -> (1,1) KK only, wave 3 -> (1,1) QK only!
        vec4_fp32 acc_kk{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 acc_qk{0.0F, 0.0F, 0.0F, 0.0F};

#if defined(__gfx938__)
        const bool use_mls =
            (valid_rows == 32) && ((qk_stride & 7) == 0) &&
            (((reinterpret_cast<std::uintptr_t>(k_chunk) |
               reinterpret_cast<std::uintptr_t>(q_chunk)) & 15u) == 0u);
        if (use_mls) {
            prim::publish_32x32_bf16_matrix_gfx938(
                lds.a.k_lds + wave * 1024, k_chunk + wave * 32, qk_stride);
            prim::publish_32x32_bf16_matrix_gfx938(
                lds.a.q_lds + wave * 1024, q_chunk + wave * 32, qk_stride);
            prim::wait_vmcnt<0, true>();

            if (wave == 0) {
                Bf16x8 k_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<0>(lds.a.k_lds);
                Bf16x8 q_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<0>(lds.a.q_lds);
#pragma unroll
                for (int wt = 0; wt < 4; ++wt) {
                    Bf16x8 k_nxt{}, q_nxt{};
                    if (wt + 1 < 4) {
                        k_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<0>(lds.a.k_lds + (wt + 1) * 1024);
                        q_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<0>(lds.a.q_lds + (wt + 1) * 1024);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    acc_kk = detail::mmac_bf16(k_cur.b16x4[0], k_cur.b16x4[0], acc_kk);
                    acc_kk = detail::mmac_bf16(k_cur.b16x4[1], k_cur.b16x4[1], acc_kk);
                    acc_qk = detail::mmac_bf16(q_cur.b16x4[0], k_cur.b16x4[0], acc_qk);
                    acc_qk = detail::mmac_bf16(q_cur.b16x4[1], k_cur.b16x4[1], acc_qk);
                    k_cur = k_nxt;
                    q_cur = q_nxt;
                }
            } else if (wave == 1) {
                Bf16x8 k1_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(lds.a.k_lds);
                Bf16x8 k0_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<0>(lds.a.k_lds);
                Bf16x8 q1_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(lds.a.q_lds);
#pragma unroll
                for (int wt = 0; wt < 4; ++wt) {
                    Bf16x8 k1_nxt{}, k0_nxt{}, q1_nxt{};
                    if (wt + 1 < 4) {
                        k1_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(lds.a.k_lds + (wt + 1) * 1024);
                        k0_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<0>(lds.a.k_lds + (wt + 1) * 1024);
                        q1_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(lds.a.q_lds + (wt + 1) * 1024);
                        prim::wait_lgkmcnt<3>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    acc_kk = detail::mmac_bf16(k1_cur.b16x4[0], k0_cur.b16x4[0], acc_kk);
                    acc_kk = detail::mmac_bf16(k1_cur.b16x4[1], k0_cur.b16x4[1], acc_kk);
                    acc_qk = detail::mmac_bf16(q1_cur.b16x4[0], k0_cur.b16x4[0], acc_qk);
                    acc_qk = detail::mmac_bf16(q1_cur.b16x4[1], k0_cur.b16x4[1], acc_qk);
                    k1_cur = k1_nxt;
                    k0_cur = k0_nxt;
                    q1_cur = q1_nxt;
                }
            } else if (wave == 2) {
                Bf16x8 k1_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(lds.a.k_lds);
#pragma unroll
                for (int wt = 0; wt < 4; ++wt) {
                    Bf16x8 k1_nxt{};
                    if (wt + 1 < 4) {
                        k1_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(lds.a.k_lds + (wt + 1) * 1024);
                        prim::wait_lgkmcnt<1>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    acc_kk = detail::mmac_bf16(k1_cur.b16x4[0], k1_cur.b16x4[0], acc_kk);
                    acc_kk = detail::mmac_bf16(k1_cur.b16x4[1], k1_cur.b16x4[1], acc_kk);
                    k1_cur = k1_nxt;
                }
            } else {
                Bf16x8 q1_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(lds.a.q_lds);
                Bf16x8 k1_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(lds.a.k_lds);
#pragma unroll
                for (int wt = 0; wt < 4; ++wt) {
                    Bf16x8 q1_nxt{}, k1_nxt{};
                    if (wt + 1 < 4) {
                        q1_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(lds.a.q_lds + (wt + 1) * 1024);
                        k1_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(lds.a.k_lds + (wt + 1) * 1024);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    acc_qk = detail::mmac_bf16(q1_cur.b16x4[0], k1_cur.b16x4[0], acc_qk);
                    acc_qk = detail::mmac_bf16(q1_cur.b16x4[1], k1_cur.b16x4[1], acc_qk);
                    q1_cur = q1_nxt;
                    k1_cur = k1_nxt;
                }
            }
        } else
#endif
        {
            ag_load_32x128_swiz(lds.a.k_lds, k_chunk, qk_stride, valid_rows, wave, lane);
            ag_load_32x128_swiz(lds.a.q_lds, q_chunk, qk_stride, valid_rows, wave, lane);
            prim::wait_vmcnt<0>();
            prim::wait_lgkmcnt<0, true>();

            if (wave < 2) {
                vec4_bf16 ka_c = ag_load_qk_lds4(lds.a.k_lds, row_id, 0, g);
                vec4_bf16 qa_c = ag_load_qk_lds4(lds.a.q_lds, row_id, 0, g);
                vec4_bf16 kb_c = ag_load_qk_lds4(lds.a.k_lds, tile_col_base + r, 0, g);
#pragma unroll
                for (int ks = 0; ks < 128; ks += 16) {
                    vec4_bf16 ka_n{}, qa_n{}, kb_n{};
                    if (ks + 16 < 128) {
                        ka_n = ag_load_qk_lds4(lds.a.k_lds, row_id, ks + 16, g);
                        qa_n = ag_load_qk_lds4(lds.a.q_lds, row_id, ks + 16, g);
                        kb_n = ag_load_qk_lds4(lds.a.k_lds, tile_col_base + r, ks + 16, g);
                        prim::wait_lgkmcnt<3>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    acc_kk = detail::mmac_bf16(ka_c, kb_c, acc_kk);
                    acc_qk = detail::mmac_bf16(qa_c, kb_c, acc_qk);
                    ka_c = ka_n;
                    qa_c = qa_n;
                    kb_c = kb_n;
                }
            } else if (wave == 2) {
                vec4_bf16 ka_c = ag_load_qk_lds4(lds.a.k_lds, row_id, 0, g);
#pragma unroll
                for (int ks = 0; ks < 128; ks += 16) {
                    vec4_bf16 ka_n{};
                    if (ks + 16 < 128) {
                        ka_n = ag_load_qk_lds4(lds.a.k_lds, row_id, ks + 16, g);
                        prim::wait_lgkmcnt<1>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    acc_kk = detail::mmac_bf16(ka_c, ka_c, acc_kk);
                    ka_c = ka_n;
                }
            } else {
                vec4_bf16 qa_c = ag_load_qk_lds4(lds.a.q_lds, row_id, 0, g);
                vec4_bf16 kb_c = ag_load_qk_lds4(lds.a.k_lds, row_id, 0, g);
#pragma unroll
                for (int ks = 0; ks < 128; ks += 16) {
                    vec4_bf16 qa_n{}, kb_n{};
                    if (ks + 16 < 128) {
                        qa_n = ag_load_qk_lds4(lds.a.q_lds, row_id, ks + 16, g);
                        kb_n = ag_load_qk_lds4(lds.a.k_lds, row_id, ks + 16, g);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    acc_qk = detail::mmac_bf16(qa_c, kb_c, acc_qk);
                    qa_c = qa_n;
                    kb_c = kb_n;
                }
            }
        }
        const vec4_fp32 kk_c = detail::mmac_to_contig_f32x4(acc_kk, r, g);
        const vec4_fp32 qk_c = detail::mmac_to_contig_f32x4(acc_qk, r, g);
        if (hp == 0) {
            kk_h0 = kk_c;
        } else {
            kk_h1 = kk_c;
        }

        // Export S_qk (causal i >= j) and S_kk (strictLower i > j) to [total_chunks, Hq, 32, 32] BF16
        const std::int64_t s_base =
            (static_cast<std::int64_t>(chunk_idx) * static_cast<std::int64_t>(args.num_query_heads) +
             static_cast<std::int64_t>(hq)) * 1024LL;
        std::uint16_t* s_qk_dst = args.s_qk_out_ptr + s_base;
        std::uint16_t* s_kk_dst = args.s_kk_out_ptr + s_base;
        const bool in_v = (row_id < valid_rows);

        if (wave < 2) {
            vec4_bf16 qk_b{}, kk_b{};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = col0 + j;
                const bool ge = in_v && (row_id >= c);
                const bool gt = in_v && (row_id > c);
                qk_b[j] = ge ? detail::bf16_rne_fast(qk_c[j]) : 0u;
                kk_b[j] = gt ? detail::bf16_rne_fast(kk_c[j]) : 0u;
            }
            store_bf16_16x16_coalesced_8b(s_qk_dst, tile_row_base, tile_col_base, lane, qk_b);
            store_bf16_16x16_coalesced_8b(s_kk_dst, tile_row_base, tile_col_base, lane, kk_b);
        } else if (wave == 2) {
            vec4_bf16 kk_b{};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = col0 + j;
                kk_b[j] = (in_v && (row_id > c)) ? detail::bf16_rne_fast(kk_c[j]) : 0u;
            }
            store_bf16_16x16_coalesced_8b(s_kk_dst, tile_row_base, tile_col_base, lane, kk_b);
        } else {
            vec4_bf16 qk_b{};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = col0 + j;
                qk_b[j] = (in_v && (row_id >= c)) ? detail::bf16_rne_fast(qk_c[j]) : 0u;
            }
            store_bf16_16x16_coalesced_8b(s_qk_dst, tile_row_base, tile_col_base, lane, qk_b);
        }
    }

    if constexpr (!ComputeAG) return;

    // Phase B: write K@K^T gram blocks into lds.b.gram (0%-conflict swizzle: g ^ ((r >> 1) & 3))
    const int gram_off = r * 16 + ((g ^ ((r >> 1) & 3)) << 2);
    prim::s_barrier();
    if (wave < 3) {
        __builtin_memcpy(&lds.b.gram[wave * 256 + gram_off], &kk_h0, 16u);
        if constexpr (kHeadsPerCta == 2) {
            __builtin_memcpy(&lds.b.gram[(3 + wave) * 256 + gram_off], &kk_h1, 16u);
        }
    }
    prim::wait_lgkmcnt<0, true>();

    const int nvh = args.num_value_heads;
    const int gqa = nvh / args.num_query_heads;
    const int hv_base = hq_base * gqa;
    std::uint16_t* wlds = &lds.b.wave_mmac[wave * 16 * kBwdAgMmacStride];

    if constexpr (PhaseBMode == 1 || PhaseBMode == 2) {
        // 2-wave parallel Phase B per value head:
        //   PhaseBMode == 1: gqa <= 2, 1 query head/CTA (gh = wave >> 1, gram_base = 0)
        //   PhaseBMode == 2: gqa == 1, 2 query heads/CTA (hp = wave >> 1, gram_base = hp * 3 * 256 -> ALL 4 waves 100% busy!)
        const int slot = prim::readfirstlane(wave >> 1);
        const int sub = prim::readfirstlane(wave & 1);
        const bool active = (PhaseBMode == 2) ? true : (slot < gqa);
        const int hv = hv_base + slot;
        const int gram_base = (PhaseBMode == 2) ? (slot * 3 * 256) : 0;
        vec4_fp32 t10_hold{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 a11_hold{0.0F, 0.0F, 0.0F, 0.0F};
        if (active) {
            if (sub == 0) {
                float raw_g_val = 0.0F;
                if (lane < valid_rows) {
                    raw_g_val = global_load_f32(args.raw_g_ptr + (tok0 + lane) * static_cast<std::int64_t>(nvh) + hv);
                }
                const float g_pref = detail::scan_prefix_32(raw_g_val, lane);
                if (lane < valid_rows) {
                    global_store_f32(args.g_out_ptr + (tok0 + lane) * static_cast<std::int64_t>(nvh) + hv, g_pref);
                }
                const float beta0 = (r < valid_rows)
                    ? global_load_f32(args.beta_ptr + (tok0 + r) * static_cast<std::int64_t>(nvh) + hv)
                    : 0.0F;
                vec4_fp32 g00{};
                __builtin_memcpy(&g00, &lds.b.gram[gram_base + 0 * 256 + gram_off], 16u);
                const vec4_fp32 a00 = bwd_ag_invert_16x16_diag(g00, beta0, wlds, lane, r, g);
                __builtin_memcpy(&lds.b.a00_share[slot * 256 + gram_off], &a00, 16u);
                const vec4_bf16 a00_b = bwd_ag_enforce_unit_lower_diag16(
                    detail::pack_f32x4_bf16(a00), r, g);
                const vec4_bf16 z_b{0u, 0u, 0u, 0u};
                __builtin_memcpy(wlds + r * kBwdAgMmacStride + g * 4, &a00_b, 8u);
                __builtin_memcpy(wlds + r * kBwdAgMmacStride + 16 + g * 4, &z_b, 8u);
                prim::wait_lgkmcnt<0>();
                const int ar0 = lane >> 2;
                const int ac8 = lane & 3;
                if (ar0 < valid_rows) {
                    vec4_uint au4{};
                    __builtin_memcpy(&au4, wlds + ar0 * kBwdAgMmacStride + ac8 * 8, 16u);
                    std::uint16_t* dst0 = args.a_out_ptr +
                        ((tok0 + ar0) * static_cast<std::int64_t>(nvh) + hv) * 32LL + ac8 * 8;
                    global_store_v4u(dst0, au4);
                }
            } else {
                const float beta1 = (16 + r < valid_rows)
                    ? global_load_f32(args.beta_ptr + (tok0 + 16 + r) * static_cast<std::int64_t>(nvh) + hv)
                    : 0.0F;
                vec4_fp32 g10{}, g11{};
                __builtin_memcpy(&g10, &lds.b.gram[gram_base + 1 * 256 + gram_off], 16u);
                __builtin_memcpy(&g11, &lds.b.gram[gram_base + 2 * 256 + gram_off], 16u);
                a11_hold = bwd_ag_invert_16x16_diag(g11, beta1, wlds, lane, r, g);
                const vec4_fp32 nl10{
                    -beta1 * g10[0], -beta1 * g10[1], -beta1 * g10[2], -beta1 * g10[3]};
                t10_hold = bwd_ag_matmul_16x16_split_bf16(a11_hold, nl10, wlds, lane, r, g);
            }
        }
        prim::wait_lgkmcnt<0, true>();
        if (active && sub == 1) {
            vec4_fp32 a00{};
            __builtin_memcpy(&a00, &lds.b.a00_share[slot * 256 + gram_off], 16u);
            const vec4_fp32 a10 = bwd_ag_matmul_16x16_split_bf16(t10_hold, a00, wlds, lane, r, g);
            const vec4_bf16 a10_b = detail::pack_f32x4_bf16(a10);
            const vec4_bf16 a11_b = bwd_ag_enforce_unit_lower_diag16(
                detail::pack_f32x4_bf16(a11_hold), r, g);
            __builtin_memcpy(wlds + r * kBwdAgMmacStride + g * 4, &a10_b, 8u);
            __builtin_memcpy(wlds + r * kBwdAgMmacStride + 16 + g * 4, &a11_b, 8u);
            prim::wait_lgkmcnt<0>();
            const int ar1 = 16 + (lane >> 2);
            const int ac8 = lane & 3;
            if (ar1 < valid_rows) {
                vec4_uint au4{};
                __builtin_memcpy(&au4, wlds + (lane >> 2) * kBwdAgMmacStride + ac8 * 8, 16u);
                std::uint16_t* dst1 = args.a_out_ptr +
                    ((tok0 + ar1) * static_cast<std::int64_t>(nvh) + hv) * 32LL + ac8 * 8;
                global_store_v4u(dst1, au4);
            }
        }
        return;
    } else {
        // Parallelize across GQA value heads (gqa >= 3): each wave computes one hv at a time (step by 4)
#pragma unroll 1
        for (int gh = wave; gh < gqa; gh += 4) {
            const int hv = hv_base + gh;

            // 1. Prefix sum raw_g -> g_out (lanes 0..31)
            float raw_g_val = 0.0F;
            if (lane < valid_rows) {
                raw_g_val = global_load_f32(args.raw_g_ptr + (tok0 + lane) * static_cast<std::int64_t>(nvh) + hv);
            }
            const float g_pref = detail::scan_prefix_32(raw_g_val, lane);
            if (lane < valid_rows) {
                global_store_f32(args.g_out_ptr + (tok0 + lane) * static_cast<std::int64_t>(nvh) + hv, g_pref);
            }

            // 2. Invert 32x32 A = (I + strictLower(diag(beta) * K@K^T))^{-1} in 2-term BF16 split
            const float beta0 = (r < valid_rows)
                ? global_load_f32(args.beta_ptr + (tok0 + r) * static_cast<std::int64_t>(nvh) + hv)
                : 0.0F;
            const float beta1 = (16 + r < valid_rows)
                ? global_load_f32(args.beta_ptr + (tok0 + 16 + r) * static_cast<std::int64_t>(nvh) + hv)
                : 0.0F;

            vec4_fp32 g00{}, g10{}, g11{};
            __builtin_memcpy(&g00, &lds.b.gram[0 * 256 + gram_off], 16u);
            __builtin_memcpy(&g10, &lds.b.gram[1 * 256 + gram_off], 16u);
            __builtin_memcpy(&g11, &lds.b.gram[2 * 256 + gram_off], 16u);

            const vec4_fp32 a00 = bwd_ag_invert_16x16_diag(g00, beta0, wlds, lane, r, g);
            const vec4_fp32 a11 = bwd_ag_invert_16x16_diag(g11, beta1, wlds, lane, r, g);

            const vec4_fp32 nl10{
                -beta1 * g10[0], -beta1 * g10[1], -beta1 * g10[2], -beta1 * g10[3]};
            const vec4_fp32 t10 = bwd_ag_matmul_16x16_split_bf16(a11, nl10, wlds, lane, r, g);
            const vec4_fp32 a10 = bwd_ag_matmul_16x16_split_bf16(t10, a00, wlds, lane, r, g);

            // Store A [valid_rows, 32] BF16 with bit-exact unit diag & upper 0
            if (r < valid_rows) {
                const vec4_bf16 a00_b = bwd_ag_enforce_unit_lower_diag16(
                    detail::pack_f32x4_bf16(a00), r, g);
                std::uint16_t* dst0 = args.a_out_ptr +
                    ((tok0 + r) * static_cast<std::int64_t>(nvh) + hv) * 32LL;
                vec2_uint u0{}, z0{0u, 0u};
                __builtin_memcpy(&u0, &a00_b, 8u);
                global_store_v2u(dst0 + g * 4, u0);
                global_store_v2u(dst0 + 16 + g * 4, z0);
            }
            if (16 + r < valid_rows) {
                const vec4_bf16 a10_b = detail::pack_f32x4_bf16(a10);
                const vec4_bf16 a11_b = bwd_ag_enforce_unit_lower_diag16(
                    detail::pack_f32x4_bf16(a11), r, g);
                std::uint16_t* dst1 = args.a_out_ptr +
                    ((tok0 + 16 + r) * static_cast<std::int64_t>(nvh) + hv) * 32LL;
                vec2_uint u10{}, u11{};
                __builtin_memcpy(&u10, &a10_b, 8u);
                __builtin_memcpy(&u11, &a11_b, 8u);
                global_store_v2u(dst1 + g * 4, u10);
                global_store_v2u(dst1 + 16 + g * 4, u11);
            }
        }
    }
#else
    (void)args;
#endif
}

// ============================================================================
// Stage 2 Helpers: BV=64 4-wave State Load/Store/Stage/Update (<= 26 KiB LDS)
// ============================================================================

struct alignas(16) BwdCtrlLds {
    float g_l2[32];
    float gamma[32];
    float delta[32];
    float beta[32];
};
static_assert(sizeof(BwdCtrlLds) == 512u);

struct alignas(16) BwdPrepHLds {
    std::uint16_t k_lds[2][4][512];            //  8,192 B
    union {
        std::uint16_t h_full[8][2][512];       // 16,384 B
        std::uint16_t w_vn_lds[2][2][512];     //  4,096 B
    } work;                                    // 16,384 B
    BwdCtrlLds ctrl;                           //    512 B
    float wave_max[4];                         //     16 B
    int plan_ctrl[4];                          //     16 B
    int chain_targets[64];                     //    256 B
};
static_assert(sizeof(BwdPrepHLds) <= 26112u, "BWD Stage 2 LDS must stay <= 25.5 KiB (2 CTAs/CU)");

__device__ __forceinline__ void load_ctrl_lds(
    BwdCtrlLds& ctrl,
    const float* g_chunk_ptr,
    const float* beta_chunk_ptr,
    int nvh,
    int valid_rows,
    int lane) {
    float g_val = 0.0F;
    float b_val = 0.0F;
    if (lane < valid_rows) {
        const std::int64_t off = static_cast<std::int64_t>(lane) * static_cast<std::int64_t>(nvh);
        g_val = global_load_f32(g_chunk_ptr + off);
        b_val = global_load_f32(beta_chunk_ptr + off);
    }
    const float g_l2 = g_val * detail::kLog2E;
#if defined(__HIP_DEVICE_COMPILE__)
    const float last_l2 = __int_as_float(
        __builtin_amdgcn_readlane(__float_as_int(g_l2), valid_rows - 1));
#else
    const float last_l2 = g_l2;
#endif
    if (lane < 32) {
        const bool in_b = (lane < valid_rows);
        const float eff_l2 = in_b ? g_l2 : last_l2;
        ctrl.g_l2[lane] = eff_l2;
        ctrl.gamma[lane] = in_b ? prim::fast_exp2f(eff_l2) : 0.0F;
        ctrl.delta[lane] = in_b ? prim::fast_exp2f(last_l2 - eff_l2) : 0.0F;
        ctrl.beta[lane] = in_b ? b_val : 0.0F;
    }
}

__device__ __forceinline__ void load_state_fp32_to_reg64(
    vec4_fp32 (&s_reg)[2][kVSubTiles64],
    const float* state_ptr,
    int state_v_first,
    int v_base,
    int wave,
    int r,
    int g) {
    if (state_ptr == nullptr) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int vs = 0; vs < kVSubTiles64; ++vs)
                s_reg[ks][vs] = vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
        return;
    }
#pragma unroll 1
    for (int ks = 0; ks < 2; ++ks) {
        const int k = wave * 32 + ks * 16 + r;
#pragma unroll
        for (int vs = 0; vs < kVSubTiles64; ++vs) {
            vec4_fp32 vals{};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = v_base + vs * 16 + detail::mmac_col_in_tile16(g, j);
                const int idx = state_v_first ? (v * 128 + k) : (k * 128 + v);
                vals[j] = global_load_f32(state_ptr + idx);
            }
            if (ks == 0) s_reg[0][vs] = vals;
            else s_reg[1][vs] = vals;
        }
    }
}

__device__ __forceinline__ void store_reg64_to_state_fp32(
    const vec4_fp32 (&s_reg)[2][kVSubTiles64],
    float* state_ptr,
    int state_v_first,
    int v_base,
    int wave,
    int r,
    int g) {
    if (state_ptr == nullptr) return;
#pragma unroll 1
    for (int ks = 0; ks < 2; ++ks) {
        const int k = wave * 32 + ks * 16 + r;
#pragma unroll
        for (int vs = 0; vs < kVSubTiles64; ++vs) {
            const vec4_fp32 vals = (ks == 0) ? s_reg[0][vs] : s_reg[1][vs];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = v_base + vs * 16 + detail::mmac_col_in_tile16(g, j);
                const int idx = state_v_first ? (v * 128 + k) : (k * 128 + v);
                global_store_f32(state_ptr + idx, vals[j]);
            }
        }
    }
}

__device__ __forceinline__ void stage_reg64_to_hfull(
    std::uint16_t (&h_full)[8][2][512],
    const vec4_fp32 (&s_reg)[2][kVSubTiles64],
    int wave,
    int r,
    int g) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int kt = wave * 2 + ks;
        vec4_bf16 b0, b1, b2, b3;
        detail::mmac_2x_f32x4_to_contig_bf16x4(s_reg[ks][0], s_reg[ks][1], r, g, b0, b1);
        detail::mmac_2x_f32x4_to_contig_bf16x4(s_reg[ks][2], s_reg[ks][3], r, g, b2, b3);
        __builtin_memcpy(&h_full[kt][0][r * 32 + g * 4], &b0, 8u);
        __builtin_memcpy(&h_full[kt][0][r * 32 + 16 + g * 4], &b1, 8u);
        __builtin_memcpy(&h_full[kt][1][r * 32 + g * 4], &b2, 8u);
        __builtin_memcpy(&h_full[kt][1][r * 32 + 16 + g * 4], &b3, 8u);
    }
}

__device__ __forceinline__ void export_hfull_kmajor_64(
    const std::uint16_t (&h_full)[8][2][512],
    std::uint16_t* dst_h_chunk_ptr,
    int v_base,
    int tid) {
    const int k_base = tid >> 2;      // 0..63
    const int v_blk = (tid & 3) * 16; // 0, 16, 32, 48
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        const int k_loc = h * 64 + k_base;
        const std::uint16_t* src = &h_full[k_loc >> 4][v_blk >> 5][(k_loc & 15) * 32 + (v_blk & 31)];
        std::uint16_t* dst = dst_h_chunk_ptr + k_loc * 128 + v_base + v_blk;
        vec4_uint d0{}, d1{};
        __builtin_memcpy(&d0, src, 16u);
        __builtin_memcpy(&d1, src + 8, 16u);
        global_store_v4u(dst, d0);
        global_store_v4u(dst + 8, d1);
    }
}

__device__ __forceinline__ void update_reg64_kt_rhs(
    vec4_fp32 (&s_reg)[2][kVSubTiles64],
    const std::uint16_t (&k_lds)[2][4][512],
    const std::uint16_t (&rhs_lds)[2][2][512],
    float scale_prev,
    int wave,
    int lane) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
        for (int vs = 0; vs < kVSubTiles64; ++vs) {
            s_reg[ks][vs][0] *= scale_prev;
            s_reg[ks][vs][1] *= scale_prev;
            s_reg[ks][vs][2] *= scale_prev;
            s_reg[ks][vs][3] *= scale_prev;
        }
    }
    const Bf16x8 ka0 = prim::ds_read_m32x16_bf16(&k_lds[0][wave][lane * 8]);
    const Bf16x8 vb00 = prim::ds_read_m32x16_bf16(&rhs_lds[0][0][lane * 8]);
    const Bf16x8 vb01 = prim::ds_read_m32x16_bf16(&rhs_lds[0][1][lane * 8]);
    const Bf16x8 ka1 = prim::ds_read_m32x16_bf16(&k_lds[1][wave][lane * 8]);
    const Bf16x8 vb10 = prim::ds_read_m32x16_bf16(&rhs_lds[1][0][lane * 8]);
    const Bf16x8 vb11 = prim::ds_read_m32x16_bf16(&rhs_lds[1][1][lane * 8]);
    prim::wait_lgkmcnt<3>();
    s_reg[0][0] = detail::mmac_bf16(ka0.b16x4[0], vb00.b16x4[0], s_reg[0][0]);
    s_reg[0][1] = detail::mmac_bf16(ka0.b16x4[0], vb00.b16x4[1], s_reg[0][1]);
    s_reg[0][2] = detail::mmac_bf16(ka0.b16x4[0], vb01.b16x4[0], s_reg[0][2]);
    s_reg[0][3] = detail::mmac_bf16(ka0.b16x4[0], vb01.b16x4[1], s_reg[0][3]);
    s_reg[1][0] = detail::mmac_bf16(ka0.b16x4[1], vb00.b16x4[0], s_reg[1][0]);
    s_reg[1][1] = detail::mmac_bf16(ka0.b16x4[1], vb00.b16x4[1], s_reg[1][1]);
    s_reg[1][2] = detail::mmac_bf16(ka0.b16x4[1], vb01.b16x4[0], s_reg[1][2]);
    s_reg[1][3] = detail::mmac_bf16(ka0.b16x4[1], vb01.b16x4[1], s_reg[1][3]);
    prim::wait_lgkmcnt<0>();
    s_reg[0][0] = detail::mmac_bf16(ka1.b16x4[0], vb10.b16x4[0], s_reg[0][0]);
    s_reg[0][1] = detail::mmac_bf16(ka1.b16x4[0], vb10.b16x4[1], s_reg[0][1]);
    s_reg[0][2] = detail::mmac_bf16(ka1.b16x4[0], vb11.b16x4[0], s_reg[0][2]);
    s_reg[0][3] = detail::mmac_bf16(ka1.b16x4[0], vb11.b16x4[1], s_reg[0][3]);
    s_reg[1][0] = detail::mmac_bf16(ka1.b16x4[1], vb10.b16x4[0], s_reg[1][0]);
    s_reg[1][1] = detail::mmac_bf16(ka1.b16x4[1], vb10.b16x4[1], s_reg[1][1]);
    s_reg[1][2] = detail::mmac_bf16(ka1.b16x4[1], vb11.b16x4[0], s_reg[1][2]);
    s_reg[1][3] = detail::mmac_bf16(ka1.b16x4[1], vb11.b16x4[1], s_reg[1][3]);
}

// ============================================================================
// Stage 2a: Forward Auto-CP Seeding (`cp_h0`, state_v_first layout)
// ============================================================================
struct BwdCpSeedFwdArgs {
    const std::uint16_t* k_ptr;
    const std::uint16_t* v_ptr;
    const std::uint16_t* a_ptr;
    const float* g_ptr;
    const float* beta_ptr;
    const float* initial_state_ptr;
    const std::int64_t* seg_cu_seqlens;
    const std::int64_t* seg_chunk_offsets;
    const std::int64_t* raw_to_seg;
    const std::int64_t* raw_cu_seqlens;
    const std::int64_t* raw_chunk_offsets;
    float* segment_h0_out;
    int num_sequences;
    int num_segments;
    int num_query_heads;
    int num_value_heads;
    int state_v_first;
};

__device__ __forceinline__ void copy_state_tile_64(
    float* dst_base,
    const float* src_ptr,
    int dst_v_first,
    int src_v_first,
    int dst_idx,
    int hv,
    int nvh,
    int v_base,
    int tid) {
    float* dst = dst_base +
        (static_cast<std::int64_t>(dst_idx) * static_cast<std::int64_t>(nvh) + hv) * 16384LL;
#pragma unroll 1
    for (int idx = tid; idx < 128 * kBV64; idx += 256) {
        const int v_loc = idx >> 7;
        const int k_loc = idx & 127;
        const int v_glob = v_base + v_loc;
        const int s_elem = src_v_first ? (v_glob * 128 + k_loc) : (k_loc * 128 + v_glob);
        const int d_elem = dst_v_first ? (v_glob * 128 + k_loc) : (k_loc * 128 + v_glob);
        global_store_f32(dst + d_elem, (src_ptr != nullptr) ? global_load_f32(src_ptr + s_elem) : 0.0F);
    }
}

__device__ __forceinline__ float compute_state_slice_max_64(
    const float* state_ptr, int state_v_first, int v_base,
    int tid, int wave, int lane, float (&wave_max)[4]) {
    if (state_ptr == nullptr) return 0.0F;
    float tmax = 0.0F;
    bool tbad = false;
#pragma unroll 1
    for (int idx = tid; idx < 128 * kBV64; idx += 256) {
        const int v_loc = idx >> 7;
        const int k_loc = idx & 127;
        const int v_glob = v_base + v_loc;
        const int elem = state_v_first ? (v_glob * 128 + k_loc) : (k_loc * 128 + v_glob);
        const float ax = fabsf(global_load_f32(state_ptr + elem));
        if (!(ax < 3.4e38F)) tbad = true;
        tmax = fmaxf(tmax, ax);
    }
    const float wm = prim::warp_max_64(tbad ? __int_as_float(0x7F800000) : tmax);
    if (lane == 0) wave_max[wave] = wm;
    prim::wait_lgkmcnt<0, true>();
    const float sm = fmaxf(fmaxf(wave_max[0], wave_max[1]), fmaxf(wave_max[2], wave_max[3]));
    const bool any_bad = !(wave_max[0] < 3.4e38F) || !(wave_max[1] < 3.4e38F) ||
                         !(wave_max[2] < 3.4e38F) || !(wave_max[3] < 3.4e38F);
    prim::s_barrier();
    return any_bad ? __int_as_float(0x7F800000) : sm;
}

// One forward chunk step on BV=64 4-wave H_reg (updates H_reg in place; optionally exports H_before).
template <bool ExportHBefore>
__device__ __forceinline__ void fwd_chunk_step_64(
    BwdPrepHLds& lds,
    vec4_fp32 (&h_reg)[2][kVSubTiles64],
    const std::uint16_t* k_chunk,
    const std::uint16_t* v_chunk,
    const std::uint16_t* a_chunk,
    const float* g_chunk,
    const float* beta_chunk,
    std::uint16_t* h_ckpt_chunk_dst,
    int k_stride,
    int v_stride,
    int nvh,
    int valid_rows,
    int v_base,
    int tid,
    int wave,
    int lane,
    int r,
    int g) {
    const int wr = wave >> 1;
    const int wc = wave & 1;
    const int row = wr * 16 + r;
    const bool row_valid = (row < valid_rows);

    load_32x128_4wave_to_lds(lds.k_lds, k_chunk, k_stride, valid_rows, wave, lane);
    if (wave == 0) {
        load_ctrl_lds(lds.ctrl, g_chunk, beta_chunk, nvh, valid_rows, lane);
    }
    vec4_bf16 v0_b{0u, 0u, 0u, 0u};
    vec4_bf16 v1_b{0u, 0u, 0u, 0u};
    if (row_valid) {
        const std::uint16_t* v_row = v_chunk + static_cast<std::int64_t>(row) * v_stride + v_base + wc * 32;
        const vec2_uint vu0 = global_load_v2u(v_row + g * 4);
        const vec2_uint vu1 = global_load_v2u(v_row + 16 + g * 4);
        __builtin_memcpy(&v0_b, &vu0, 8u);
        __builtin_memcpy(&v1_b, &vu1, 8u);
    }
    stage_reg64_to_hfull(lds.work.h_full, h_reg, wave, r, g);
    prim::wait_vmcnt<0>();
    prim::wait_lgkmcnt<0, true>();

    if constexpr (ExportHBefore) {
        export_hfull_kmajor_64(lds.work.h_full, h_ckpt_chunk_dst, v_base, tid);
    }

    vec4_fp32 u0{0.0F, 0.0F, 0.0F, 0.0F};
    vec4_fp32 u1{0.0F, 0.0F, 0.0F, 0.0F};
    {
        vec4_bf16 k_cur{};
        __builtin_memcpy(&k_cur, &lds.k_lds[wr][0][r * 32 + g * 4], 8u);
        Bf16x8 h_cur = prim::ds_read_m32x16_bf16(&lds.work.h_full[0][wc][lane * 8]);
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            vec4_bf16 k_nxt{};
            Bf16x8 h_nxt{};
            if (kt + 1 < 8) {
                __builtin_memcpy(
                    &k_nxt, &lds.k_lds[wr][(kt + 1) >> 1][r * 32 + ((kt + 1) & 1) * 16 + g * 4], 8u);
                h_nxt = prim::ds_read_m32x16_bf16(&lds.work.h_full[kt + 1][wc][lane * 8]);
                prim::wait_lgkmcnt<2>();
            } else {
                prim::wait_lgkmcnt<0>();
            }
            u0 = detail::mmac_bf16(k_cur, h_cur.b16x4[0], u0);
            u1 = detail::mmac_bf16(k_cur, h_cur.b16x4[1], u1);
            k_cur = k_nxt;
            h_cur = h_nxt;
        }
    }

    const vec4_fp32 u0_c = detail::mmac_to_contig_f32x4(u0, r, g);
    const vec4_fp32 u1_c = detail::mmac_to_contig_f32x4(u1, r, g);
    const float gam_r = lds.ctrl.gamma[row];
    const vec4_fp32 v0_f = detail::unpack_bf16x4_f32(v0_b);
    const vec4_fp32 v1_f = detail::unpack_bf16x4_f32(v1_b);
    vec4_bf16 w0_b{0u, 0u, 0u, 0u};
    vec4_bf16 w1_b{0u, 0u, 0u, 0u};
    if (row_valid) {
        w0_b = detail::pack_f32x4_bf16(vec4_fp32{
            v0_f[0] - gam_r * u0_c[0], v0_f[1] - gam_r * u0_c[1],
            v0_f[2] - gam_r * u0_c[2], v0_f[3] - gam_r * u0_c[3]});
        w1_b = detail::pack_f32x4_bf16(vec4_fp32{
            v1_f[0] - gam_r * u1_c[0], v1_f[1] - gam_r * u1_c[1],
            v1_f[2] - gam_r * u1_c[2], v1_f[3] - gam_r * u1_c[3]});
    }
    prim::s_barrier();
    __builtin_memcpy(&lds.work.w_vn_lds[wr][wc][r * 32 + g * 4], &w0_b, 8u);
    __builtin_memcpy(&lds.work.w_vn_lds[wr][wc][r * 32 + 16 + g * 4], &w1_b, 8u);
    prim::wait_lgkmcnt<0, true>();

    const float g_r = lds.ctrl.g_l2[row];
    vec4_bf16 f0_b{0u, 0u, 0u, 0u};
    vec4_bf16 f1_b{0u, 0u, 0u, 0u};
    if (row_valid) {
        const std::uint16_t* a_row = a_chunk + static_cast<std::int64_t>(row) * static_cast<std::int64_t>(nvh) * 32LL;
        const vec2_uint a0_u = global_load_v2u(a_row + g * 4);
        vec4_bf16 a0_b{};
        __builtin_memcpy(&a0_b, &a0_u, 8u);
        vec4_fp32 g_c0{}, b_c0{};
        __builtin_memcpy(&g_c0, &lds.ctrl.g_l2[g * 4], 16u);
        __builtin_memcpy(&b_c0, &lds.ctrl.beta[g * 4], 16u);
        const vec4_fp32 a0_f = detail::unpack_bf16x4_f32(a0_b);
        vec4_fp32 f0_f{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = g * 4 + j;
            f0_f[j] = (row >= col) ? (a0_f[j] * prim::fast_exp2f(g_r - g_c0[j]) * b_c0[j]) : 0.0F;
        }
        f0_b = detail::pack_f32x4_bf16(f0_f);
        if (wr == 1) {
            const vec2_uint a1_u = global_load_v2u(a_row + 16 + g * 4);
            vec4_bf16 a1_b{};
            __builtin_memcpy(&a1_b, &a1_u, 8u);
            vec4_fp32 g_c1{}, b_c1{};
            __builtin_memcpy(&g_c1, &lds.ctrl.g_l2[16 + g * 4], 16u);
            __builtin_memcpy(&b_c1, &lds.ctrl.beta[16 + g * 4], 16u);
            const vec4_fp32 a1_f = detail::unpack_bf16x4_f32(a1_b);
            vec4_fp32 f1_f{};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = 16 + g * 4 + j;
                f1_f[j] = (row >= col) ? (a1_f[j] * prim::fast_exp2f(g_r - g_c1[j]) * b_c1[j]) : 0.0F;
            }
            f1_b = detail::pack_f32x4_bf16(f1_f);
        }
    }

    const Bf16x8 wt0 = prim::ds_read_m32x16_bf16(&lds.work.w_vn_lds[0][wc][lane * 8]);
    Bf16x8 wt1{};
    if (wr == 1) wt1 = prim::ds_read_m32x16_bf16(&lds.work.w_vn_lds[1][wc][lane * 8]);
    prim::wait_lgkmcnt<0>();
    vec4_fp32 y0 = detail::mmac_bf16(f0_b, wt0.b16x4[0], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    vec4_fp32 y1 = detail::mmac_bf16(f0_b, wt0.b16x4[1], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    if (wr == 1) {
        y0 = detail::mmac_bf16(f1_b, wt1.b16x4[0], y0);
        y1 = detail::mmac_bf16(f1_b, wt1.b16x4[1], y1);
    }
    const vec4_fp32 y0_c = detail::mmac_to_contig_f32x4(y0, r, g);
    const vec4_fp32 y1_c = detail::mmac_to_contig_f32x4(y1, r, g);
    const float del_r = row_valid ? lds.ctrl.delta[row] : 0.0F;
    const vec4_bf16 vn0_b = detail::pack_f32x4_bf16(vec4_fp32{
        y0_c[0] * del_r, y0_c[1] * del_r, y0_c[2] * del_r, y0_c[3] * del_r});
    const vec4_bf16 vn1_b = detail::pack_f32x4_bf16(vec4_fp32{
        y1_c[0] * del_r, y1_c[1] * del_r, y1_c[2] * del_r, y1_c[3] * del_r});
    prim::s_barrier();
    __builtin_memcpy(&lds.work.w_vn_lds[wr][wc][r * 32 + g * 4], &vn0_b, 8u);
    __builtin_memcpy(&lds.work.w_vn_lds[wr][wc][r * 32 + 16 + g * 4], &vn1_b, 8u);
    prim::wait_lgkmcnt<0, true>();

    update_reg64_kt_rhs(h_reg, lds.k_lds, lds.work.w_vn_lds, lds.ctrl.gamma[valid_rows - 1], wave, lane);
    prim::s_barrier();
}

struct alignas(16) BwdSeedFwdLds {
    BwdPrepHLds base;
    BwdCpSeedFwdArgs s_args;
};
static_assert(sizeof(BwdSeedFwdLds) <= 26624u, "BWD Seed Fwd LDS must stay <= 26 KiB (2 CTAs/CU)");

__global__ __launch_bounds__(256, 2)
void bwd_cp_seed_fwd_gfx938_kernel(const BwdCpSeedFwdArgs* __restrict__ dev_args) {
#pragma clang fp contract(off)
#if defined(__gfx936__) || defined(__gfx938__)
    __shared__ BwdSeedFwdLds s_lds;
    BwdPrepHLds& lds = s_lds.base;
    const int tid = static_cast<int>(threadIdx.x);
    load_desc_to_lds(s_lds.s_args, dev_args, tid);

    const int wave = prim::readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;

    const int nqh = lds_read_arg(s_lds.s_args.num_query_heads);
    const int nvh = lds_read_arg(s_lds.s_args.num_value_heads);
    const int nseq = lds_read_arg(s_lds.s_args.num_sequences);
    const int active_total = prim::readfirstlane(lds_read_arg(s_lds.s_args.num_segments) - nseq);

    const int hv_vs = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int hv = prim::readfirstlane(hv_vs / kVSplits64);
    const int v_split = prim::readfirstlane(hv_vs - hv * kVSplits64);
    const int v_base = v_split * kBV64;
    const int a_rank = prim::readfirstlane(static_cast<int>(blockIdx.y));
    if (hv >= nvh || a_rank >= active_total || nseq <= 0) return;

    const auto* raw_to_seg = as_g1_const(lds_read_arg(s_lds.s_args.raw_to_seg));
    int lo = 0, hi = nseq - 1;
    while (lo < hi) {
        const int mid = lo + ((hi - lo + 1) >> 1);
        if (raw_to_seg[mid] - mid <= a_rank) lo = mid;
        else hi = mid - 1;
    }
    const int seq = prim::readfirstlane(lo);
    const int first_seg = prim::readfirstlane(static_cast<int>(raw_to_seg[seq]));
    const int last_seg = prim::readfirstlane(static_cast<int>(raw_to_seg[seq + 1]) - 1);
    const int my_k = prim::readfirstlane(a_rank - (first_seg - seq));
    const int num_out = prim::readfirstlane(last_seg - first_seg);
    const int hq = prim::readfirstlane(hv / (nvh / nqh));
    const int svf = lds_read_arg(s_lds.s_args.state_v_first);

    const float* init_base = lds_read_arg(s_lds.s_args.initial_state_ptr);
    const float* raw_h0_hv = (init_base != nullptr)
        ? (init_base + (static_cast<std::int64_t>(seq) * nvh + hv) * 16384LL)
        : nullptr;

    if (my_k == 0) {
        copy_state_tile_64(
            lds_read_arg(s_lds.s_args.segment_h0_out), raw_h0_hv, svf, svf,
            first_seg, hv, nvh, v_base, tid);
    }

    const float h0_max = compute_state_slice_max_64(
        raw_h0_hv, svf, v_base, tid, wave, lane, lds.wave_max);

    const auto* raw_cu = as_g1_const(lds_read_arg(s_lds.s_args.raw_cu_seqlens));
    const auto* raw_co = as_g1_const(lds_read_arg(s_lds.s_args.raw_chunk_offsets));
    const std::int64_t left = detail::readfirstlane_i64(raw_cu[seq]);
    const std::int64_t right = detail::readfirstlane_i64(raw_cu[seq + 1]);
    const std::int64_t first_c = detail::readfirstlane_i64(raw_co[seq]);

    // 64-lane parallel backward horizon scan in wave 0 (replaces 1-thread serial scan).
    if (wave == 0) {
        const auto* seg_co = as_g1_const(lds_read_arg(s_lds.s_args.seg_chunk_offsets));
        const float* g_ptr_loc = lds_read_arg(s_lds.s_args.g_ptr);
        const bool need_full = (raw_h0_hv != nullptr);
        int plan_exit = 0, plan_start = 0, plan_target = 0, plan_use_h0 = 1, chain_len = 0;
#pragma unroll 1
        for (int k = my_k; k < num_out; ++k) {
            const int prev_c = (k == 0) ? 0
                : prim::readfirstlane(static_cast<int>(seg_co[first_seg + k] - first_c));
            const int cur_t = prim::readfirstlane(static_cast<int>(seg_co[first_seg + 1 + k] - first_c));
            int cand = prev_c;
            int kindep = 0;
            if (cur_t > prev_c) {
                float running = 0.0F;
                int found_start = -1;
                bool force_exact = false;
                for (int base = cur_t - 1; base >= 0; base -= 64) {
                    const int c = base - lane;
                    float gc = 0.0F;
                    bool bad = false;
                    if (c >= 0) {
                        const std::int64_t raw_c = left + static_cast<std::int64_t>(c) * 32LL;
                        const int vc = static_cast<int>((right - raw_c < 32LL) ? (right - raw_c) : 32LL);
                        if (vc > 0) {
                            gc = global_load_f32(g_ptr_loc + (raw_c + vc - 1) * static_cast<std::int64_t>(nvh) + hv);
                            if (!(gc <= 0.0F) || !isfinite(gc)) bad = true;
                        }
                    }
                    if (__ballot(bad) != 0ULL) { force_exact = true; break; }
                    float p = gc;
#pragma unroll
                    for (int off = 1; off < 64; off <<= 1) {
                        const float up = __shfl_up(p, off, 64);
                        if (lane >= off) p += up;
                    }
                    const float tot = running + p;
                    const unsigned long long hit = __ballot((c >= 0) && (tot * detail::kLog2E <= -27.5F));
                    if (found_start < 0 && hit != 0ULL) {
                        const int hit_lane = __ffsll(hit) - 1;
                        found_start = base - hit_lane;
                        if (found_start <= prev_c) break;
                        if (!need_full) break;
                    }
                    running = __shfl(tot, 63, 64);
                    if (base - 63 < prev_c && found_start <= prev_c) break;
                }
                if (!force_exact && found_start > prev_c) {
                    cand = found_start;
                    const bool ok = !need_full ||
                        ((h0_max < 3.4e38F) &&
                         (h0_max == 0.0F || (running * detail::kLog2E + prim::fast_log2f(h0_max) <= -27.5F)));
                    kindep = ok ? 1 : 0;
                }
            }
            if (k == my_k) {
                if (my_k > 0 && !kindep) { plan_exit = 1; break; }
                plan_target = cur_t;
                plan_start = kindep ? cand : 0;
                plan_use_h0 = kindep ? 0 : 1;
            } else if (kindep) {
                break;
            }
            if (lane == 0 && chain_len < 64) lds.chain_targets[chain_len] = cur_t;
            ++chain_len;
        }
        if (lane == 0) {
            lds.plan_ctrl[0] = plan_start;
            lds.plan_ctrl[1] = plan_target;
            lds.plan_ctrl[2] = (plan_use_h0 & 1) | ((plan_exit & 1) << 1);
            lds.plan_ctrl[3] = chain_len;
        }
    }
    prim::wait_lgkmcnt<0, true>();

    int seg_start = prim::readfirstlane(lds.plan_ctrl[0]);
    const int seg_target = prim::readfirstlane(lds.plan_ctrl[1]);
    const int pflags = prim::readfirstlane(lds.plan_ctrl[2]);
    const int chain_len = prim::readfirstlane(lds.plan_ctrl[3]);
    if ((pflags & 2) != 0) return;

    vec4_fp32 h_reg[2][kVSubTiles64];
    load_state_fp32_to_reg64(
        h_reg, ((pflags & 1) != 0) ? raw_h0_hv : nullptr,
        svf, v_base, wave, r, g);

    const std::int64_t seq_rem_total = right - left;
    const int k_stride = nqh * 128;
    const int v_stride = nvh * 128;
#pragma unroll 1
    for (int chain_j = 0; chain_j < chain_len; ++chain_j) {
        const int target_c = (chain_j == 0)
            ? seg_target
            : ((chain_j < 64)
                   ? prim::readfirstlane(lds.chain_targets[chain_j])
                   : prim::readfirstlane(static_cast<int>(
                         as_g1_const(lds_read_arg(s_lds.s_args.seg_chunk_offsets))[first_seg + 1 + my_k + chain_j] - first_c)));
#pragma unroll 1
        for (int lc = seg_start; lc < target_c; ++lc) {
            const std::int64_t tok0 = left + static_cast<std::int64_t>(lc) * 32LL;
            const std::int64_t rem = seq_rem_total - static_cast<std::int64_t>(lc) * 32LL;
            const int valid_rows = (rem < 32LL) ? static_cast<int>(rem) : 32;
            fwd_chunk_step_64<false>(
                lds, h_reg,
                lds_read_arg(s_lds.s_args.k_ptr) + tok0 * k_stride + static_cast<std::int64_t>(hq) * 128LL,
                lds_read_arg(s_lds.s_args.v_ptr) + tok0 * v_stride + static_cast<std::int64_t>(hv) * 128LL,
                lds_read_arg(s_lds.s_args.a_ptr) + (tok0 * nvh + hv) * 32LL,
                lds_read_arg(s_lds.s_args.g_ptr) + tok0 * nvh + hv,
                lds_read_arg(s_lds.s_args.beta_ptr) + tok0 * nvh + hv,
                nullptr, k_stride, v_stride, nvh, valid_rows, v_base,
                tid, wave, lane, r, g);
        }
        const int dst_seg = first_seg + 1 + my_k + chain_j;
        float* dst_ptr = lds_read_arg(s_lds.s_args.segment_h0_out) +
            (static_cast<std::int64_t>(dst_seg) * nvh + hv) * 16384LL;
        store_reg64_to_state_fp32(h_reg, dst_ptr, svf, v_base, wave, r, g);
        seg_start = target_c;
    }
#else
    (void)dev_args;
#endif
}

// ============================================================================
// Stage 2b: Prepare Per-Chunk K-Major BF16 H_ckpt (8-wave BV=128, 26.5 KiB LDS)
// ============================================================================
struct BwdPrepareHArgs {
    const std::uint16_t* k_ptr;
    const std::uint16_t* v_ptr;
    const std::uint16_t* a_ptr;
    const std::uint16_t* s_kk_ptr;  // used when EmitWY=true to precompute R = W - strictLower(S_kk*Gamma)@Y
    const float* g_ptr;
    const float* beta_ptr;
    const float* init_state_ptr;  // cp_h0 (if cp_enabled) or initial_state (else)
    const std::int64_t* cu_seqlens_ptr;
    const std::int64_t* chunk_offsets_ptr;
    const int* owner_order_ptr;
    std::uint16_t* h_ckpt_out_ptr;  // [total_chunks, Hv, 128, 128] BF16 K-major
    std::uint16_t* w_out_ptr;       // optional [total_tokens, Hv, 128] BF16 R output (aliased to dq_dst_ptr)
    std::uint16_t* y_out_ptr;       // optional [total_tokens, Hv, 128] BF16 Y output (aliased to dk_dst_ptr)
    int num_tokens;
    int num_owners;
    int num_query_heads;
    int num_value_heads;
    int is_varlen;
    int cp_enabled;
    int state_v_first;
};

struct alignas(16) BwdPrepH8Lds {
    union {
        std::uint16_t s128[2][kBwdSwiz128Elems];    //  8,192 B (swiz128 fallback / gfx936)
        std::uint16_t mls[4][1024];                 //  8,192 B (gfx938 native MLS-t)
    } k_lds;
    union {
        std::uint16_t h_khalf[4][kBwdSwiz128Elems]; // 16,384 B ([64, 128] swiz128 BF16)
        struct {
            std::uint16_t w[2][kBwdSwiz128Elems];   //  8,192 B (swiz128)
            std::uint16_t vn[2][kBwdSwiz128Elems];  //  8,192 B (swiz128)
        } pair;
    } work;                                         // 16,384 B
    std::uint16_t mat0[2][512];                     //  2,048 B (F in swiz16x32)
    BwdCtrlLds ctrl;                                //    512 B
};
static_assert(sizeof(BwdPrepH8Lds) <= 27648u, "BWD PrepareH BV=128 LDS must stay <= 27 KiB (2 CTAs/CU)");

template <bool EmitWY>
__device__ __forceinline__
void bwd_prepare_h_gfx938_body(BwdPrepareHArgs args) {
#pragma clang fp contract(off)
#if defined(__gfx936__) || defined(__gfx938__)
    __shared__ BwdPrepH8Lds lds;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = prim::readfirstlane(tid >> 6);  // 0..7
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;
    const int tr = prim::readfirstlane(wave >> 2);   // 0..1
    const int tc = prim::readfirstlane(wave & 3);    // 0..3
    const int wk = prim::readfirstlane(wave >> 1);   // 0..3
    const int wv = prim::readfirstlane(wave & 1);    // 0..1

    const int nqh = prim::readfirstlane(args.num_query_heads);
    const int nvh = prim::readfirstlane(args.num_value_heads);
    const int hv = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int owner_slot = prim::readfirstlane(static_cast<int>(blockIdx.y));
    if (hv >= nvh || owner_slot >= args.num_owners) return;
    const int owner = (args.owner_order_ptr != nullptr)
        ? prim::readfirstlane(as_g1_const(args.owner_order_ptr)[owner_slot])
        : owner_slot;

    const int hq = prim::readfirstlane(hv / (nvh / nqh));
    std::int64_t left = 0, right = 0, c0 = 0;
    int num_chunks = 0;
    resolve_owner_bounds(
        owner, args.is_varlen, args.cp_enabled, args.num_tokens,
        args.cu_seqlens_ptr, args.chunk_offsets_ptr, left, right, c0, num_chunks);

    const float* init_ptr = (args.init_state_ptr != nullptr)
        ? (args.init_state_ptr + (static_cast<std::int64_t>(owner) * nvh + hv) * 16384LL)
        : nullptr;
    vec4_fp32 h_reg[2][4];
    load_state_fp32_to_reg64(h_reg, init_ptr, args.state_v_first, wv * 64, wk, r, g);

    const std::int64_t seq_rem_total = right - left;
    const int k_stride = nqh * 128;
    const int v_stride = nvh * 128;
    const int r_h = lane >> 2;
    const int c8_k = lane & 3;
    const int c_h = c8_k * 8;
    const int row_k = tr * 16 + r_h;

#pragma unroll 1
    for (int lc = 0; lc < num_chunks; ++lc) {
        const std::int64_t tok0 = left + static_cast<std::int64_t>(lc) * 32LL;
        const std::int64_t rem = seq_rem_total - static_cast<std::int64_t>(lc) * 32LL;
        const int valid_rows = (rem < 32LL) ? static_cast<int>(rem) : 32;
        const int row = tr * 16 + r;
        const bool row_valid = (row < valid_rows);
        const bool need_advance = (lc + 1 < num_chunks);
        const bool do_wy = EmitWY || need_advance;
        std::uint16_t* h_dst = args.h_ckpt_out_ptr +
            ((c0 + lc) * static_cast<std::int64_t>(nvh) + hv) * 16384LL;

        vec4_bf16 v0_b{0u, 0u, 0u, 0u}, v1_b{0u, 0u, 0u, 0u};
#if defined(__gfx938__)
        const bool k_mls_ok =
            (valid_rows == 32) && ((reinterpret_cast<std::uintptr_t>(args.k_ptr) & 15u) == 0u);
#endif
        if (do_wy) {
#if defined(__gfx938__)
            if (k_mls_ok) {
                if (wave < 4) {
                    const std::uint16_t* k_tile =
                        args.k_ptr + tok0 * static_cast<std::int64_t>(k_stride) +
                        static_cast<std::int64_t>(hq) * 128LL + wave * 32;
                    prim::publish_32x32_bf16_t_gfx938(lds.k_lds.mls[wave], k_tile, k_stride);
                }
            } else
#endif
            {
                vec4_uint k_vec4{0u, 0u, 0u, 0u};
                if (row_k < valid_rows) {
                    const std::uint16_t* k_ptr_l =
                        args.k_ptr + (tok0 + row_k) * static_cast<std::int64_t>(k_stride) +
                        static_cast<std::int64_t>(hq) * 128LL + tc * 32 + c_h;
                    k_vec4 = global_load_v4u(k_ptr_l);
                }
                __builtin_memcpy(&lds.k_lds.s128[tr][bwd_swiz128_elem_blk8(r_h, tc * 4 + c8_k)], &k_vec4, 16u);
            }
            if (wave == 0) {
                load_ctrl_lds(
                    lds.ctrl, args.g_ptr + tok0 * nvh + hv,
                    args.beta_ptr + tok0 * nvh + hv, nvh, valid_rows, lane);
            }
            load_bf16_16x32_coalesced_8b(
                args.v_ptr + tok0 * static_cast<std::int64_t>(v_stride) + static_cast<std::int64_t>(hv) * 128LL,
                v_stride, valid_rows, tr, tc, lane, v0_b, v1_b);
        }

        vec4_fp32 u0{0.0F, 0.0F, 0.0F, 0.0F}, u1{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll 1
        for (int kh = 0; kh < 2; ++kh) {
            if ((wk >> 1) == kh) {
                const int k_tile_in_h = (wk & 1) * 2;
                const int v_c4 = wv * 16 + g;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    vec4_bf16 b0, b1, b2, b3;
                    detail::mmac_2x_f32x4_to_contig_bf16x4(h_reg[ks][0], h_reg[ks][1], r, g, b0, b1);
                    detail::mmac_2x_f32x4_to_contig_bf16x4(h_reg[ks][2], h_reg[ks][3], r, g, b2, b3);
                    std::uint16_t* ht = &lds.work.h_khalf[k_tile_in_h + ks][0];
                    __builtin_memcpy(ht + bwd_swiz128_elem_blk4(r, v_c4 + 0), &b0, 8u);
                    __builtin_memcpy(ht + bwd_swiz128_elem_blk4(r, v_c4 + 4), &b1, 8u);
                    __builtin_memcpy(ht + bwd_swiz128_elem_blk4(r, v_c4 + 8), &b2, 8u);
                    __builtin_memcpy(ht + bwd_swiz128_elem_blk4(r, v_c4 + 12), &b3, 8u);
                }
            }
#if defined(__gfx938__)
            if (kh == 0 && do_wy && k_mls_ok) prim::wait_vmcnt<0>();
#endif
            prim::wait_lgkmcnt<0, true>();

            // Coalesced 16B H_ckpt export from swiz128 LDS (0% BC, overlaps K@H!)
            {
                vec4_uint h0{}, h1{};
                __builtin_memcpy(&h0, &lds.work.h_khalf[wk][bwd_swiz128_elem_blk8(r_h, wv * 8 + c8_k)], 16u);
                __builtin_memcpy(&h1, &lds.work.h_khalf[wk][bwd_swiz128_elem_blk8(r_h, wv * 8 + 4 + c8_k)], 16u);
                std::uint16_t* dst0 = h_dst + (kh * 64 + wk * 16 + r_h) * 128 + wv * 64 + c_h;
                global_store_v4u(dst0, h0);
                global_store_v4u(dst0 + 32, h1);
            }

            if (do_wy) {
#if defined(__gfx938__)
                if (k_mls_ok) {
                    const Bf16x8 kt0 = bwd_read_mls_t_a_gfx938(lds.k_lds.mls[kh * 2 + 0], tr, lane);
                    const Bf16x8 hb0 = bwd_read_m32x16_swiz128(lds.work.h_khalf[0], tc, lane);
                    const Bf16x8 hb1 = bwd_read_m32x16_swiz128(lds.work.h_khalf[1], tc, lane);
                    const Bf16x8 kt1 = bwd_read_mls_t_a_gfx938(lds.k_lds.mls[kh * 2 + 1], tr, lane);
                    const Bf16x8 hb2 = bwd_read_m32x16_swiz128(lds.work.h_khalf[2], tc, lane);
                    const Bf16x8 hb3 = bwd_read_m32x16_swiz128(lds.work.h_khalf[3], tc, lane);
                    prim::wait_lgkmcnt<4>();
                    u0 = detail::mmac_bf16(kt0.b16x4[0], hb0.b16x4[0], u0);
                    u1 = detail::mmac_bf16(kt0.b16x4[0], hb0.b16x4[1], u1);
                    prim::wait_lgkmcnt<3>();
                    u0 = detail::mmac_bf16(kt0.b16x4[1], hb1.b16x4[0], u0);
                    u1 = detail::mmac_bf16(kt0.b16x4[1], hb1.b16x4[1], u1);
                    prim::wait_lgkmcnt<1>();
                    u0 = detail::mmac_bf16(kt1.b16x4[0], hb2.b16x4[0], u0);
                    u1 = detail::mmac_bf16(kt1.b16x4[0], hb2.b16x4[1], u1);
                    prim::wait_lgkmcnt<0>();
                    u0 = detail::mmac_bf16(kt1.b16x4[1], hb3.b16x4[0], u0);
                    u1 = detail::mmac_bf16(kt1.b16x4[1], hb3.b16x4[1], u1);
                } else
#endif
                {
                    const int kb0 = kh * 4;
                    vec4_bf16 ka_c{};
                    __builtin_memcpy(&ka_c, &lds.k_lds.s128[tr][bwd_swiz128_elem_blk4(r, kb0 * 4 + g)], 8u);
                    Bf16x8 hb_c = bwd_read_m32x16_swiz128(lds.work.h_khalf[0], tc, lane);
#pragma unroll
                    for (int kt = 0; kt < 4; ++kt) {
                        vec4_bf16 ka_n{};
                        Bf16x8 hb_n{};
                        if (kt + 1 < 4) {
                            const int kb_n = kb0 + kt + 1;
                            __builtin_memcpy(&ka_n, &lds.k_lds.s128[tr][bwd_swiz128_elem_blk4(r, kb_n * 4 + g)], 8u);
                            hb_n = bwd_read_m32x16_swiz128(lds.work.h_khalf[kt + 1], tc, lane);
                            prim::wait_lgkmcnt<2>();
                        } else {
                            prim::wait_lgkmcnt<0>();
                        }
                        u0 = detail::mmac_bf16(ka_c, hb_c.b16x4[0], u0);
                        u1 = detail::mmac_bf16(ka_c, hb_c.b16x4[1], u1);
                        ka_c = ka_n;
                        hb_c = hb_n;
                    }
                }
            }
            prim::s_barrier();
        }

        if (!do_wy) break;

        const vec4_fp32 u0_c = detail::mmac_to_contig_f32x4(u0, r, g);
        const vec4_fp32 u1_c = detail::mmac_to_contig_f32x4(u1, r, g);
        const float ngam_r = -lds.ctrl.gamma[row];
        const vec2_fp32 ngam2{ngam_r, ngam_r};
        const vec4_fp32 v0_f = detail::unpack_bf16x4_f32(v0_b);
        const vec4_fp32 v1_f = detail::unpack_bf16x4_f32(v1_b);
        const vec4_bf16 w0_b = detail::pack_f32x4_bf16(detail::pk_fma4_s(u0_c, ngam2, v0_f));
        const vec4_bf16 w1_b = detail::pack_f32x4_bf16(detail::pk_fma4_s(u1_c, ngam2, v1_f));
        __builtin_memcpy(&lds.work.pair.w[tr][bwd_swiz128_elem_blk4(r, tc * 8 + g)], &w0_b, 8u);
        __builtin_memcpy(&lds.work.pair.w[tr][bwd_swiz128_elem_blk4(r, tc * 8 + 4 + g)], &w1_b, 8u);

        vec4_bf16 skk_b_pf{0u, 0u, 0u, 0u};
        int skk_mr_pf = 0;
        int skk_c4_pf = 0;
        {
            const int tid_m = no_licm_i32(tid);
            if (tid_m < 256) {
                const int mr = tid_m >> 3;
                const int c4 = tid_m & 7;
                const int mc0 = c4 << 2;
                vec4_bf16 fb{0u, 0u, 0u, 0u};
                if (mr >= mc0 && mr < valid_rows) {
                    const vec2_uint au = global_load_v2u(args.a_ptr + ((tok0 + mr) * nvh + hv) * 32LL + mc0);
                    vec4_bf16 av{};
                    __builtin_memcpy(&av, &au, 8u);
                    const vec4_fp32 af = detail::unpack_bf16x4_f32(av);
                    vec4_fp32 gc4{}, bc4{};
                    __builtin_memcpy(&gc4, &lds.ctrl.g_l2[mc0], 16u);
                    __builtin_memcpy(&bc4, &lds.ctrl.beta[mc0], 16u);
                    const float gr = lds.ctrl.g_l2[mr];
                    vec4_fp32 ff{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float v = af[j] * prim::fast_exp2f(gr - gc4[j]) * bc4[j];
                        ff[j] = (mr >= mc0 + j) ? v : 0.0F;
                    }
                    fb = detail::pack_f32x4_bf16(ff);
                }
                __builtin_memcpy(&lds.mat0[mr >> 4][swiz16x32_c4(mr & 15, c4)], &fb, 8u);
            } else if constexpr (EmitWY) {
                // Idle waves 4..7: load & compute strictLower(S_kk * Gamma) in parallel with F!
                const int sub_tid = tid_m - 256;
                skk_mr_pf = sub_tid >> 3;
                skk_c4_pf = sub_tid & 7;
                const int mc0 = skk_c4_pf << 2;
                if (skk_mr_pf > mc0 && skk_mr_pf < valid_rows) {
                    const std::uint16_t* skk_chunk =
                        args.s_kk_ptr + ((c0 + lc) * static_cast<std::int64_t>(nqh) + hq) * 1024LL;
                    const vec2_uint su = global_load_v2u(skk_chunk + static_cast<std::uint32_t>(skk_mr_pf * 32 + mc0));
                    vec4_bf16 sv{};
                    __builtin_memcpy(&sv, &su, 8u);
                    const vec4_fp32 sf = detail::unpack_bf16x4_f32(sv);
                    vec4_fp32 gc4{};
                    __builtin_memcpy(&gc4, &lds.ctrl.g_l2[mc0], 16u);
                    const float gr = lds.ctrl.g_l2[skk_mr_pf];
                    vec4_fp32 sbf{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float v = sf[j] * prim::fast_exp2f(gr - gc4[j]);
                        sbf[j] = (skk_mr_pf > mc0 + j) ? v : 0.0F;
                    }
                    skk_b_pf = detail::pack_f32x4_bf16(sbf);
                }
            }
        }
        prim::wait_lgkmcnt<0, true>();

        vec4_fp32 y0_c{}, y1_c{};
        matmul_32x32_32x128_8wave_swiz128(lds.mat0, lds.work.pair.w, tr, tc, lane, r, g, y0_c, y1_c);
        if constexpr (EmitWY) {
            const vec4_bf16 y0_b = detail::pack_f32x4_bf16(y0_c);
            const vec4_bf16 y1_b = detail::pack_f32x4_bf16(y1_c);
            prim::s_barrier();
            __builtin_memcpy(&lds.work.pair.w[tr][bwd_swiz128_elem_blk4(r, tc * 8 + g)], &y0_b, 8u);
            __builtin_memcpy(&lds.work.pair.w[tr][bwd_swiz128_elem_blk4(r, tc * 8 + 4 + g)], &y1_b, 8u);
            if (need_advance) {
                const float del_r = lds.ctrl.delta[row];
                const vec2_fp32 del2{del_r, del_r};
                const vec4_bf16 vn0_b = detail::pack_f32x4_bf16(detail::pk_mul4_s(y0_c, del2));
                const vec4_bf16 vn1_b = detail::pack_f32x4_bf16(detail::pk_mul4_s(y1_c, del2));
                __builtin_memcpy(&lds.work.pair.vn[tr][bwd_swiz128_elem_blk4(r, tc * 8 + g)], &vn0_b, 8u);
                __builtin_memcpy(&lds.work.pair.vn[tr][bwd_swiz128_elem_blk4(r, tc * 8 + 4 + g)], &vn1_b, 8u);
            }
            if (no_licm_i32(tid) >= 256) {
                __builtin_memcpy(&lds.mat0[skk_mr_pf >> 4][swiz16x32_c4(skk_mr_pf & 15, skk_c4_pf)], &skk_b_pf, 8u);
            }
            prim::wait_lgkmcnt<0, true>();

            if (row_k < valid_rows) {
                vec4_uint y_u4{};
                __builtin_memcpy(&y_u4, &lds.work.pair.w[tr][bwd_swiz128_elem_blk8(r_h, tc * 4 + c8_k)], 16u);
                std::uint16_t* y_dst = args.y_out_ptr +
                    (tok0 + row_k) * static_cast<std::int64_t>(v_stride) +
                    static_cast<std::int64_t>(hv) * 128LL + tc * 32 + c_h;
                global_store_v4u(y_dst, y_u4);
            }
            vec4_fp32 t0{}, t1{};
            matmul_32x32_32x128_8wave_swiz128(lds.mat0, lds.work.pair.w, tr, tc, lane, r, g, t0, t1);
            const vec4_bf16 r0_b = detail::pack_f32x4_bf16(detail::pk_sub4(detail::unpack_bf16x4_f32(w0_b), t0));
            const vec4_bf16 r1_b = detail::pack_f32x4_bf16(detail::pk_sub4(detail::unpack_bf16x4_f32(w1_b), t1));
            store_bf16_16x32_coalesced_8b(
                args.w_out_ptr + tok0 * static_cast<std::int64_t>(v_stride) + static_cast<std::int64_t>(hv) * 128LL,
                v_stride, valid_rows, tr, tc, lane, r0_b, r1_b);
        } else {
            if (need_advance) {
                const float del_r = lds.ctrl.delta[row];
                const vec2_fp32 del2{del_r, del_r};
                const vec4_bf16 vn0_b = detail::pack_f32x4_bf16(detail::pk_mul4_s(y0_c, del2));
                const vec4_bf16 vn1_b = detail::pack_f32x4_bf16(detail::pk_mul4_s(y1_c, del2));
                __builtin_memcpy(&lds.work.pair.vn[tr][bwd_swiz128_elem_blk4(r, tc * 8 + g)], &vn0_b, 8u);
                __builtin_memcpy(&lds.work.pair.vn[tr][bwd_swiz128_elem_blk4(r, tc * 8 + 4 + g)], &vn1_b, 8u);
            }
            prim::wait_lgkmcnt<0, true>();
        }

        if (need_advance) {
#if defined(__gfx938__)
            if (k_mls_ok) {
                update_dh_8wave_mlst_swiz128_gfx938(
                    h_reg, lds.k_lds.mls, lds.work.pair.vn, lds.ctrl.gamma[valid_rows - 1], wk, wv, lane);
            } else
#endif
            {
                update_dh_8wave_swiz128(
                    h_reg, lds.k_lds.s128, lds.work.pair.vn, lds.ctrl.gamma[valid_rows - 1], wk, wv, lane);
            }
            prim::s_barrier();
        }
    }
#else
    (void)args;
#endif
}

template <bool EmitWY>
__global__ __launch_bounds__(512, 2)
void bwd_prepare_h_gfx938_kernel(BwdPrepareHArgs args) {
    bwd_prepare_h_gfx938_body<EmitWY>(args);
}

#if defined(FLASHQLA_ARCH_GFX938)
// ============================================================================
// Stage 2b (gfx938 Native 3blk/24w/CU): H^T-resident Zero-Intermediate-LDS
// PrepareH (EmitWY=true).
//   - LDS = 19,712 B <= 20,480 B (TRUE 3blk/24w/CU, <= 128 VGPRs, 0.00% LDSBC!)
//   - Exports H_ckpt in V-major H^T [128_V, 128_K] directly from ht_reg[8]
//     overlapped with K@H MMACs (ZERO LDS, ZERO extra barriers!)
//   - Computes W, Y=F@W, R=W-strictLower(S_kk*Gamma)@Y, H^T += Vn^T@K in regs
//   - Transposes Y & R via per-wave private 1 KiB 0%-BC LDS slices (no barrier!)
// ============================================================================
__device__ __forceinline__ unsigned bwd_fz_blk4(int r, int g) {
    return static_cast<unsigned>(r) * 4u + (static_cast<unsigned>(g) ^ (static_cast<unsigned>(r) >> 2));
}

struct alignas(16) BwdPrepHtLds128Mls938 {
    std::uint16_t k_lds[4][1024];    //  8,192 B (4 x [32,32] unswizzled MLS; reused for H_ckpt & R)
    std::uint16_t v_lds[4][1024];    //  8,192 B (4 x [32,32] unswizzled MLS; reused for H_ckpt & Y)
    std::uint16_t f_lds[3][256];     //  1,536 B (00, 10, 11 blocks, bwd_fz_blk4 0.00% BC)
    std::uint16_t skk_lds[3][256];   //  1,536 B (00, 10, 11 blocks, bwd_fz_blk4 0.00% BC)
    float g_l2[32];                  //    128 B
    float gamma[32];                 //    128 B
    float delta[32];                 //    128 B
    float beta[32];                  //    128 B
};
static_assert(sizeof(BwdPrepHtLds128Mls938) <= 20480u,
              "BWD PrepareH HT MLS938 LDS must stay <= 20 KiB (3 CTAs/CU = 24w/CU)");

__device__ __forceinline__ unsigned bwd_q64_c4(int row, int c4) {
    return static_cast<unsigned>(row) * 16u + (static_cast<unsigned>(c4) ^ static_cast<unsigned>(row));
}

// Export [16_V, 64_K] (4 x vec4_bf16) from registers via per-wave private 2 KiB 0%-BC LDS
// into 128B full-cache-line global_store_v4u (ZERO ds_bpermute, ZERO intra-wave barrier!).
__device__ __forceinline__ void export_ht_half64_0bc_16b(
    std::uint16_t* priv_2k_bf16,
    std::uint16_t* h_dst_half_base,
    int wave,
    int lane,
    vec4_bf16 b0,
    vec4_bf16 b1,
    vec4_bf16 b2,
    vec4_bf16 b3) {
    const int r = lane & 15;
    const int g = lane >> 4;
    __builtin_memcpy(priv_2k_bf16 + bwd_q64_c4(r, 0 + g) * 4u, &b0, 8u);
    __builtin_memcpy(priv_2k_bf16 + bwd_q64_c4(r, 4 + g) * 4u, &b1, 8u);
    __builtin_memcpy(priv_2k_bf16 + bwd_q64_c4(r, 8 + g) * 4u, &b2, 8u);
    __builtin_memcpy(priv_2k_bf16 + bwd_q64_c4(r, 12 + g) * 4u, &b3, 8u);
    prim::wait_lgkmcnt<0>();

    const int row0 = lane >> 3;        // 0..7
    const int row1 = 8 + row0;         // 8..15
    const int blk8 = lane & 7;         // 0..7 -> 8 lanes x 16B = 128B contiguous!
    vec2_uint lo0{}, hi0{}, lo1{}, hi1{};
    __builtin_memcpy(&lo0, priv_2k_bf16 + bwd_q64_c4(row0, blk8 * 2 + 0) * 4u, 8u);
    __builtin_memcpy(&hi0, priv_2k_bf16 + bwd_q64_c4(row0, blk8 * 2 + 1) * 4u, 8u);
    __builtin_memcpy(&lo1, priv_2k_bf16 + bwd_q64_c4(row1, blk8 * 2 + 0) * 4u, 8u);
    __builtin_memcpy(&hi1, priv_2k_bf16 + bwd_q64_c4(row1, blk8 * 2 + 1) * 4u, 8u);
    prim::wait_lgkmcnt<2>();
    global_store_v4u_nt(
        h_dst_half_base + static_cast<std::uint32_t>((wave * 16 + row0) * 128 + blk8 * 8),
        vec4_uint{lo0[0], lo0[1], hi0[0], hi0[1]});
    prim::wait_lgkmcnt<0>();
    global_store_v4u_nt(
        h_dst_half_base + static_cast<std::uint32_t>((wave * 16 + row1) * 128 + blk8 * 8),
        vec4_uint{lo1[0], lo1[1], hi1[0], hi1[1]});
}

__device__ __forceinline__ void load_state_fp32_to_htreg_8w_938(
    vec4_fp32 (&ht_reg)[8],
    const float* state_ptr,
    int state_v_first,
    int wave,
    int r,
    int g) {
    if (state_ptr == nullptr) {
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            ht_reg[kt] = vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
        }
        return;
    }
    const auto* f32_p = as_g1_const(state_ptr);
    const int v = wave * 16 + r;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        vec4_fp32 vals{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = kt * 16 + detail::mmac_col_in_tile16(g, j);
            const int idx = state_v_first ? (v * 128 + k) : (k * 128 + v);
            vals[j] = f32_p[idx];
        }
        ht_reg[kt] = vals;
        if ((kt & 1) == 1) prim::sched_barrier();
    }
}

__device__ __forceinline__ void write_16v32t_to_32x128_lds_0bc(
    std::uint32_t* lds_32x64_u32,
    int wave,
    int lane,
    vec4_bf16 a_lo,
    vec4_bf16 a_hi) {
    const int r = lane & 15;
    const int g = lane >> 4;
    const int vp = r >> 1;
    const int odd = r & 1;
    const int partner = lane ^ 1;

    vec2_uint u_lo{}, u_hi{};
    __builtin_memcpy(&u_lo, &a_lo, 8u);
    __builtin_memcpy(&u_hi, &a_hi, 8u);

    const std::uint32_t send_lo = odd ? u_lo[0] : u_lo[1];
    const std::uint32_t keep_lo = odd ? u_lo[1] : u_lo[0];
    const std::uint32_t recv_lo = bpermute_u32(send_lo, partner);
    const std::uint32_t ev_lo = odd ? recv_lo : keep_lo;
    const std::uint32_t od_lo = odd ? keep_lo : recv_lo;
    const std::uint32_t p_lo0 = (ev_lo & 0xFFFFu) | ((od_lo & 0xFFFFu) << 16);
    const std::uint32_t p_lo1 = (ev_lo >> 16) | (od_lo & 0xFFFF0000u);

    const std::uint32_t send_hi = odd ? u_hi[0] : u_hi[1];
    const std::uint32_t keep_hi = odd ? u_hi[1] : u_hi[0];
    const std::uint32_t recv_hi = bpermute_u32(send_hi, partner);
    const std::uint32_t ev_hi = odd ? recv_hi : keep_hi;
    const std::uint32_t od_hi = odd ? keep_hi : recv_hi;
    const std::uint32_t p_hi0 = (ev_hi & 0xFFFFu) | ((od_hi & 0xFFFFu) << 16);
    const std::uint32_t p_hi1 = (ev_hi >> 16) | (od_hi & 0xFFFF0000u);

    // 0.00%-BC XOR swizzle across 32 lanes: col_swiz = (wave*8 + vp) ^ (((t >> 1) & 3) << 3)
    const int t0 = g * 4 + odd * 2;
    const int col_base = wave * 8 + vp;
    const int sw_lo = ((t0 >> 1) & 3) << 3;
    const int col_sw = col_base ^ sw_lo;
    lds_32x64_u32[(t0 + 0) * 64 + col_sw] = p_lo0;
    lds_32x64_u32[(t0 + 1) * 64 + col_sw] = p_lo1;
    lds_32x64_u32[(16 + t0 + 0) * 64 + col_sw] = p_hi0;
    lds_32x64_u32[(16 + t0 + 1) * 64 + col_sw] = p_hi1;
}

#if defined(__gfx936__)
// Convert two contiguous BF16x4 vectors to jump-4 FP32x4 vectors in 1 jump_to_contig_u32x4 (3 ds_bpermute).
__device__ __forceinline__ void contig_2x_bf16x4_to_jump_f32(
    vec4_bf16 a, vec4_bf16 b, int r, int g, vec4_fp32& out_a, vec4_fp32& out_b) {
    vec2_uint au{}, bu{};
    __builtin_memcpy(&au, &a, 8u);
    __builtin_memcpy(&bu, &b, 8u);
    const std::uint32_t u0 = __builtin_amdgcn_perm(bu[0], au[0], 0x05040100u);
    const std::uint32_t u1 = __builtin_amdgcn_perm(bu[0], au[0], 0x07060302u);
    const std::uint32_t u2 = __builtin_amdgcn_perm(bu[1], au[1], 0x05040100u);
    const std::uint32_t u3 = __builtin_amdgcn_perm(bu[1], au[1], 0x07060302u);
    std::uint32_t q0, q1, q2, q3;
    detail::jump_to_contig_u32x4(u0, u1, u2, u3, r, g, q0, q1, q2, q3);
    out_a = vec4_fp32{
        __uint_as_float(q0 << 16), __uint_as_float(q1 << 16),
        __uint_as_float(q2 << 16), __uint_as_float(q3 << 16)};
    out_b = vec4_fp32{
        __uint_as_float(q0 & 0xFFFF0000u), __uint_as_float(q1 & 0xFFFF0000u),
        __uint_as_float(q2 & 0xFFFF0000u), __uint_as_float(q3 & 0xFFFF0000u)};
}
#endif

__global__ __launch_bounds__(512, 3)
void bwd_prepare_h_ht_mls938_kernel(BwdPrepareHArgs args) {
#pragma clang fp contract(off)
#if defined(__gfx938__)
    __shared__ BwdPrepHtLds128Mls938 lds;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_init = prim::readfirstlane(tid >> 6);
    const int lane_init = tid & 63;

    const int nqh = prim::readfirstlane(args.num_query_heads);
    const int nvh = prim::readfirstlane(args.num_value_heads);
    const int hv = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int owner_slot = prim::readfirstlane(static_cast<int>(blockIdx.y));
    if (hv >= nvh || owner_slot >= args.num_owners) return;
    const int owner = (args.owner_order_ptr != nullptr)
        ? prim::readfirstlane(as_g1_const(args.owner_order_ptr)[owner_slot])
        : owner_slot;

    const int hq = prim::readfirstlane(hv / (nvh / nqh));
    std::int64_t left = 0, right = 0, c0 = 0;
    int num_chunks = 0;
    resolve_owner_bounds(
        owner, args.is_varlen, args.cp_enabled, args.num_tokens,
        args.cu_seqlens_ptr, args.chunk_offsets_ptr, left, right, c0, num_chunks);

    const float* init_ptr = (args.init_state_ptr != nullptr)
        ? (args.init_state_ptr + (static_cast<std::int64_t>(owner) * nvh + hv) * 16384LL)
        : nullptr;
    vec4_fp32 ht_reg[8];
    load_state_fp32_to_htreg_8w_938(
        ht_reg, init_ptr, args.state_v_first, wave_init, lane_init & 15, lane_init >> 4);

    const std::int64_t seq_rem_total = right - left;
    const int k_stride = nqh * 128;
    const int v_stride = nvh * 128;
    const bool ptrs_aligned16 =
        (((reinterpret_cast<std::uintptr_t>(args.k_ptr) |
           reinterpret_cast<std::uintptr_t>(args.v_ptr)) & 15u) == 0u);

#pragma unroll 1
    for (int lc = 0; lc < num_chunks; ++lc) {
        const int lane = no_licm_i32(lane_init);
        int wave = wave_init;
        asm volatile("" : "+s"(wave));
        const int r = lane & 15;
        const int g = lane >> 4;
        const int v_tile_idx = wave >> 1;
        const int v_tile_sub = wave & 1;
        const unsigned fz_off = bwd_fz_blk4(r, g) * 4u;

        const std::int64_t tok0 = left + static_cast<std::int64_t>(lc) * 32LL;
        const std::int64_t rem = seq_rem_total - static_cast<std::int64_t>(lc) * 32LL;
        const int valid_rows = (rem < 32LL) ? static_cast<int>(rem) : 32;
        const bool need_advance = (lc + 1 < num_chunks);
        std::uint16_t* h_dst = args.h_ckpt_out_ptr +
            ((c0 + lc) * static_cast<std::int64_t>(nvh) + hv) * 16384LL;

        // --------------------------------------------------------------------
        // Phase 0: Export H^T [128_V, 128_K] -> h_dst via per-wave private 2 KiB
        //          0.00%-BC LDS (128B full-line global_store_v4u, ZERO ds_bpermute!)
        //          + Wave 0 loads g_l2/gamma/delta/beta -> LDS!
        // --------------------------------------------------------------------
        {
            if (wave == 0) {
                float g_l2_w = 0.0F;
                float b_w = 0.0F;
                if (lane < valid_rows) {
                    const std::int64_t gb_off = (tok0 + lane) * static_cast<std::int64_t>(nvh) + hv;
                    g_l2_w = as_g1_const(args.g_ptr)[gb_off] * detail::kLog2E;
                    b_w = as_g1_const(args.beta_ptr)[gb_off];
                }
                const float last_l2 = __int_as_float(
                    __builtin_amdgcn_readlane(__float_as_int(g_l2_w), valid_rows - 1));
                if (lane < 32) {
                    lds.g_l2[lane] = g_l2_w;
                    lds.gamma[lane] = (lane < valid_rows) ? prim::fast_exp2f(g_l2_w) : 0.0F;
                    lds.delta[lane] = (lane < valid_rows) ? prim::fast_exp2f(last_l2 - g_l2_w) : 0.0F;
                    lds.beta[lane] = b_w;
                }
            }
            std::uint16_t* priv_h = (wave < 4) ? &lds.k_lds[wave][0] : &lds.v_lds[wave - 4][0];
            export_ht_half64_0bc_16b(
                priv_h, h_dst + 0, wave, lane,
                detail::pack_f32x4_bf16(ht_reg[0]), detail::pack_f32x4_bf16(ht_reg[1]),
                detail::pack_f32x4_bf16(ht_reg[2]), detail::pack_f32x4_bf16(ht_reg[3]));
            export_ht_half64_0bc_16b(
                priv_h, h_dst + 64, wave, lane,
                detail::pack_f32x4_bf16(ht_reg[4]), detail::pack_f32x4_bf16(ht_reg[5]),
                detail::pack_f32x4_bf16(ht_reg[6]), detail::pack_f32x4_bf16(ht_reg[7]));
        }
        // Barrier #1: H_ckpt LDS readback done + g_l2/gamma/delta/beta ready in LDS!
        prim::wait_lgkmcnt<0, true>();

        // --------------------------------------------------------------------
        // Phase 1: Parallel K[0..3] (waves 0..3) & V[0..3] (waves 4..7) MLS,
        //          plus f_lds (waves 0..2) & skk_lds (waves 3..5) from LDS (0% BC!)
        // --------------------------------------------------------------------
        if (valid_rows == 32 && ptrs_aligned16) {
            if (wave < 4) {
                const std::uint16_t* k_tile =
                    args.k_ptr + tok0 * static_cast<std::int64_t>(k_stride) +
                    static_cast<std::int64_t>(hq) * 128LL + wave * 32;
                prim::publish_32x32_bf16_t_gfx938(lds.k_lds[wave], k_tile, k_stride);
            } else {
                const int vt_w = wave - 4;
                const std::uint16_t* v_tile =
                    args.v_ptr + tok0 * static_cast<std::int64_t>(v_stride) +
                    static_cast<std::int64_t>(hv) * 128LL + vt_w * 32;
                prim::publish_32x32_bf16_t_gfx938(lds.v_lds[vt_w], v_tile, v_stride);
            }
        } else {
            const int row_l = wave * 4 + (lane >> 4);
            const int blk8 = lane & 15;
            const int tile_idx = blk8 >> 2;
            const int col_in_tile = (blk8 & 3) * 8;
            vec4_uint kv{0u, 0u, 0u, 0u};
            vec4_uint vv{0u, 0u, 0u, 0u};
            if (row_l < valid_rows) {
                const std::uint16_t* k_p =
                    args.k_ptr + (tok0 + row_l) * static_cast<std::int64_t>(k_stride) +
                    static_cast<std::int64_t>(hq) * 128LL + blk8 * 8;
                const std::uint16_t* v_p =
                    args.v_ptr + (tok0 + row_l) * static_cast<std::int64_t>(v_stride) +
                    static_cast<std::int64_t>(hv) * 128LL + blk8 * 8;
                kv = global_load_v4u(k_p);
                vv = global_load_v4u(v_p);
            }
            __builtin_memcpy(&lds.k_lds[tile_idx][row_l * 32 + col_in_tile], &kv, 16u);
            __builtin_memcpy(&lds.v_lds[tile_idx][row_l * 32 + col_in_tile], &vv, 16u);
        }

        if (wave < 6) {
            const int blk = (wave < 3) ? wave : (wave - 3);
            const int row_f = ((blk == 0) ? 0 : 16) + r;
            const int col_base = (blk == 2) ? 16 : 0;
            vec4_bf16 out_b{0u, 0u, 0u, 0u};
            if (row_f < valid_rows) {
                vec2_uint raw_u{};
                if (wave < 3) {
                    const std::uint16_t* a_row =
                        args.a_ptr + ((tok0 + row_f) * static_cast<std::int64_t>(nvh) + hv) * 32LL +
                        col_base + g * 4;
                    raw_u = global_load_v2u(a_row);
                } else {
                    const std::uint16_t* s_row =
                        args.s_kk_ptr + ((c0 + lc) * static_cast<std::int64_t>(nqh) + hq) * 1024LL +
                        row_f * 32 + col_base + g * 4;
                    raw_u = global_load_v2u(s_row);
                }
                const float g_rf = lds.g_l2[row_f];
                vec4_fp32 g_c{};
                __builtin_memcpy(&g_c, &lds.g_l2[col_base + g * 4], 16u);
                vec4_bf16 raw_b{};
                __builtin_memcpy(&raw_b, &raw_u, 8u);
                const vec4_fp32 raw_f = detail::unpack_bf16x4_f32(raw_b);
                vec4_fp32 out_f{0.0F, 0.0F, 0.0F, 0.0F};
                if (wave < 3) {
                    vec4_fp32 b_c{};
                    __builtin_memcpy(&b_c, &lds.beta[col_base + g * 4], 16u);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = col_base + g * 4 + j;
                        const float val = raw_f[j] * prim::fast_exp2f(g_rf - g_c[j]) * b_c[j];
                        out_f[j] = (row_f >= col) ? val : 0.0F;
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = col_base + g * 4 + j;
                        const float val = raw_f[j] * prim::fast_exp2f(g_rf - g_c[j]);
                        out_f[j] = (row_f > col) ? val : 0.0F;
                    }
                }
                out_b = detail::pack_f32x4_bf16(out_f);
            }
            if (wave < 3) {
                __builtin_memcpy(&lds.f_lds[wave][fz_off], &out_b, 8u);
            } else {
                __builtin_memcpy(&lds.skk_lds[wave - 3][fz_off], &out_b, 8u);
            }
        }
        prim::wait_vmcnt<0>();
        // Barrier #2: K, V, f_lds, skk_lds are all ready in LDS!
        prim::wait_lgkmcnt<0, true>();

        // --------------------------------------------------------------------
        // Phase 2 (ZERO BARRIERS!):
        //   - U = K @ H (Lit=1,Lts=1)
        //   - W = V - gamma * U
        //   - Y = F @ W (Lit=1,Lts=1)
        //   - R = W - strictLower(S_kk * Gamma) @ Y (Lit=1,Lts=1)
        //   - H^T = gamma_last * H^T + Vn^T @ K (if need_advance)
        // --------------------------------------------------------------------
        vec4_fp32 u_lo{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 u_hi{0.0F, 0.0F, 0.0F, 0.0F};
        {
            Bf16x8 k0_cur = bwd_read_mls_t_a_gfx938(lds.k_lds[0], 0, lane);
            Bf16x8 k1_cur = bwd_read_mls_t_a_gfx938(lds.k_lds[0], 1, lane);
#pragma unroll
            for (int wt = 0; wt < 4; ++wt) {
                const vec4_bf16 h0_b = detail::pack_f32x4_bf16(ht_reg[wt * 2]);
                const vec4_bf16 h1_b = detail::pack_f32x4_bf16(ht_reg[wt * 2 + 1]);
                Bf16x8 k0_nxt{}, k1_nxt{};
                if (wt + 1 < 4) {
                    k0_nxt = bwd_read_mls_t_a_gfx938(lds.k_lds[wt + 1], 0, lane);
                    k1_nxt = bwd_read_mls_t_a_gfx938(lds.k_lds[wt + 1], 1, lane);
                    prim::wait_lgkmcnt<2>();
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                u_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k0_cur.b16x4[0], h0_b, u_lo);
                u_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k0_cur.b16x4[1], h1_b, u_lo);
                u_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k1_cur.b16x4[0], h0_b, u_hi);
                u_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k1_cur.b16x4[1], h1_b, u_hi);
                k0_cur = k0_nxt;
                k1_cur = k1_nxt;
            }
        }

        const Bf16x8 vt0 = bwd_ds_read_matrix_format_bf16_gfx938<0>(lds.v_lds[v_tile_idx]);
        const Bf16x8 vt1 = bwd_ds_read_matrix_format_bf16_gfx938<1024>(lds.v_lds[v_tile_idx]);
        vec4_fp32 gam_lo{}, gam_hi{};
        __builtin_memcpy(&gam_lo, &lds.gamma[g * 4], 16u);
        __builtin_memcpy(&gam_hi, &lds.gamma[16 + g * 4], 16u);
        vec4_bf16 f00{}, f10{}, f11{};
        __builtin_memcpy(&f00, &lds.f_lds[0][fz_off], 8u);
        __builtin_memcpy(&f10, &lds.f_lds[1][fz_off], 8u);
        __builtin_memcpy(&f11, &lds.f_lds[2][fz_off], 8u);
        prim::wait_lgkmcnt<0>();

        const vec4_fp32 v0_f = detail::unpack_bf16x4_f32((v_tile_sub == 0) ? vt0.b16x4[0] : vt0.b16x4[1]);
        const vec4_fp32 v1_f = detail::unpack_bf16x4_f32((v_tile_sub == 0) ? vt1.b16x4[0] : vt1.b16x4[1]);
        const vec4_bf16 w_lo_b = detail::pack_f32x4_bf16(vec4_fp32{
            detail::pk_fma_f32(vec2_fp32{-gam_lo[0], -gam_lo[1]}, vec2_fp32{u_lo[0], u_lo[1]}, vec2_fp32{v0_f[0], v0_f[1]})[0],
            detail::pk_fma_f32(vec2_fp32{-gam_lo[0], -gam_lo[1]}, vec2_fp32{u_lo[0], u_lo[1]}, vec2_fp32{v0_f[0], v0_f[1]})[1],
            detail::pk_fma_f32(vec2_fp32{-gam_lo[2], -gam_lo[3]}, vec2_fp32{u_lo[2], u_lo[3]}, vec2_fp32{v0_f[2], v0_f[3]})[0],
            detail::pk_fma_f32(vec2_fp32{-gam_lo[2], -gam_lo[3]}, vec2_fp32{u_lo[2], u_lo[3]}, vec2_fp32{v0_f[2], v0_f[3]})[1]});
        const vec4_bf16 w_hi_b = detail::pack_f32x4_bf16(vec4_fp32{
            detail::pk_fma_f32(vec2_fp32{-gam_hi[0], -gam_hi[1]}, vec2_fp32{u_hi[0], u_hi[1]}, vec2_fp32{v1_f[0], v1_f[1]})[0],
            detail::pk_fma_f32(vec2_fp32{-gam_hi[0], -gam_hi[1]}, vec2_fp32{u_hi[0], u_hi[1]}, vec2_fp32{v1_f[0], v1_f[1]})[1],
            detail::pk_fma_f32(vec2_fp32{-gam_hi[2], -gam_hi[3]}, vec2_fp32{u_hi[2], u_hi[3]}, vec2_fp32{v1_f[2], v1_f[3]})[0],
            detail::pk_fma_f32(vec2_fp32{-gam_hi[2], -gam_hi[3]}, vec2_fp32{u_hi[2], u_hi[3]}, vec2_fp32{v1_f[2], v1_f[3]})[1]});

        vec4_bf16 skk00{}, skk10{}, skk11{};
        __builtin_memcpy(&skk00, &lds.skk_lds[0][fz_off], 8u);
        __builtin_memcpy(&skk10, &lds.skk_lds[1][fz_off], 8u);
        __builtin_memcpy(&skk11, &lds.skk_lds[2][fz_off], 8u);
        vec4_fp32 del_lo{}, del_hi{};
        __builtin_memcpy(&del_lo, &lds.delta[g * 4], 16u);
        __builtin_memcpy(&del_hi, &lds.delta[16 + g * 4], 16u);

        const vec4_fp32 y_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(
            f00, w_lo_b, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
        vec4_fp32 y_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(
            f10, w_lo_b, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
        y_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(f11, w_hi_b, y_hi);
        const vec4_bf16 y_lo_b = detail::pack_f32x4_bf16(y_lo);
        const vec4_bf16 y_hi_b = detail::pack_f32x4_bf16(y_hi);
        prim::wait_lgkmcnt<0>();

        const vec4_fp32 sy_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(
            skk00, y_lo_b, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
        vec4_fp32 sy_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(
            skk10, y_lo_b, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
        sy_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(skk11, y_hi_b, sy_hi);
        const vec4_bf16 r_lo_b = detail::pack_f32x4_bf16(
            detail::pk_sub4(detail::unpack_bf16x4_f32(w_lo_b), sy_lo));
        const vec4_bf16 r_hi_b = detail::pack_f32x4_bf16(
            detail::pk_sub4(detail::unpack_bf16x4_f32(w_hi_b), sy_hi));

        if (need_advance) {
            const vec2_fp32 vn0a = detail::pk_mul_f32(vec2_fp32{y_lo[0], y_lo[1]}, vec2_fp32{del_lo[0], del_lo[1]});
            const vec2_fp32 vn0b = detail::pk_mul_f32(vec2_fp32{y_lo[2], y_lo[3]}, vec2_fp32{del_lo[2], del_lo[3]});
            const vec2_fp32 vn1a = detail::pk_mul_f32(vec2_fp32{y_hi[0], y_hi[1]}, vec2_fp32{del_hi[0], del_hi[1]});
            const vec2_fp32 vn1b = detail::pk_mul_f32(vec2_fp32{y_hi[2], y_hi[3]}, vec2_fp32{del_hi[2], del_hi[3]});
            const vec4_bf16 vn_lo_b = detail::pack_f32x4_bf16(vec4_fp32{vn0a[0], vn0a[1], vn0b[0], vn0b[1]});
            const vec4_bf16 vn_hi_b = detail::pack_f32x4_bf16(vec4_fp32{vn1a[0], vn1a[1], vn1b[0], vn1b[1]});
            const float gamma_last = lds.gamma[valid_rows - 1];
            const vec2_fp32 gl2{gamma_last, gamma_last};
            Bf16x8 kt0_cur = bwd_ds_read_matrix_format_bf16_gfx938<0>(lds.k_lds[0]);
            Bf16x8 kt1_cur = bwd_ds_read_matrix_format_bf16_gfx938<1024>(lds.k_lds[0]);
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                ht_reg[kt] = detail::pk_mul4_s(ht_reg[kt], gl2);
            }
#pragma unroll
            for (int wt = 0; wt < 4; ++wt) {
                Bf16x8 kt0_nxt{}, kt1_nxt{};
                if (wt + 1 < 4) {
                    kt0_nxt = bwd_ds_read_matrix_format_bf16_gfx938<0>(lds.k_lds[wt + 1]);
                    kt1_nxt = bwd_ds_read_matrix_format_bf16_gfx938<1024>(lds.k_lds[wt + 1]);
                    prim::wait_lgkmcnt<2>();
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                ht_reg[wt * 2] = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(
                    vn_lo_b, kt0_cur.b16x4[0], ht_reg[wt * 2]);
                ht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(
                    vn_lo_b, kt0_cur.b16x4[1], ht_reg[wt * 2 + 1]);
                ht_reg[wt * 2] = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(
                    vn_hi_b, kt1_cur.b16x4[0], ht_reg[wt * 2]);
                ht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(
                    vn_hi_b, kt1_cur.b16x4[1], ht_reg[wt * 2 + 1]);
                kt0_cur = kt0_nxt;
                kt1_cur = kt1_nxt;
            }
        }

        // Barrier #2: all waves done reading k_lds/v_lds; stage Y->v_lds & R->k_lds (0.00% BC!),
        //             then emit 100% 256B full-row coalesced 16B stores (global_store_v4u)!
        prim::s_barrier();
        std::uint32_t* y_lds_u32 = reinterpret_cast<std::uint32_t*>(&lds.v_lds[0][0]);
        std::uint32_t* r_lds_u32 = reinterpret_cast<std::uint32_t*>(&lds.k_lds[0][0]);
        write_16v32t_to_32x128_lds_0bc(y_lds_u32, wave, lane, y_lo_b, y_hi_b);
        write_16v32t_to_32x128_lds_0bc(r_lds_u32, wave, lane, r_lo_b, r_hi_b);
        prim::wait_lgkmcnt<0, true>();

        const int row_s = wave * 4 + (lane >> 4);
        const int blk8_s = lane & 15;
        if (row_s < valid_rows) {
            const int col_sw_s = (blk8_s * 4) ^ (((row_s >> 1) & 3) << 3);
            vec4_uint yu4{}, ru4{};
            __builtin_memcpy(&yu4, &y_lds_u32[row_s * 64 + col_sw_s], 16u);
            __builtin_memcpy(&ru4, &r_lds_u32[row_s * 64 + col_sw_s], 16u);
            prim::wait_lgkmcnt<0>();
            const std::int64_t dst_off =
                (tok0 + row_s) * static_cast<std::int64_t>(v_stride) +
                static_cast<std::int64_t>(hv) * 128LL + blk8_s * 8;
            global_store_v4u_nt(args.y_out_ptr + dst_off, yu4);
            global_store_v4u_nt(args.w_out_ptr + dst_off, ru4);
        }

        if (need_advance) {
            prim::s_barrier();
        }
    }
#elif defined(__gfx936__)
    // gfx936 Native 3blk/24w/CU H^T-resident PrepareH (EmitWY=true):
    //   - LDS = 19,968 B <= 20,480 B (3 CTAs/CU = 24w/CU, <= 128 VGPRs!)
    //   - Zero MLS/lit_lts needed: K & V in 0%-BC swiz128, F & S_kk in 0%-BC fz_blk4,
    //     H_ckpt exported V-major H^T via 128B global_store_v4u, Y & R via 256B global_store_v4u!
    __shared__ BwdPrepHtLds128Mls938 lds;
    auto& k_s128 = *reinterpret_cast<std::uint16_t (*)[2][kBwdSwiz128Elems]>(&lds.k_lds[0][0]);
    auto& v_s128 = *reinterpret_cast<std::uint16_t (*)[2][kBwdSwiz128Elems]>(&lds.v_lds[0][0]);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_init = prim::readfirstlane(tid >> 6);
    const int lane_init = tid & 63;

    const int nqh = prim::readfirstlane(args.num_query_heads);
    const int nvh = prim::readfirstlane(args.num_value_heads);
    const int hv = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int owner_slot = prim::readfirstlane(static_cast<int>(blockIdx.y));
    if (hv >= nvh || owner_slot >= args.num_owners) return;
    const int owner = (args.owner_order_ptr != nullptr)
        ? prim::readfirstlane(as_g1_const(args.owner_order_ptr)[owner_slot])
        : owner_slot;

    const int hq = prim::readfirstlane(hv / (nvh / nqh));
    std::int64_t left = 0, right = 0, c0 = 0;
    int num_chunks = 0;
    resolve_owner_bounds(
        owner, args.is_varlen, args.cp_enabled, args.num_tokens,
        args.cu_seqlens_ptr, args.chunk_offsets_ptr, left, right, c0, num_chunks);

    const float* init_ptr = (args.init_state_ptr != nullptr)
        ? (args.init_state_ptr + (static_cast<std::int64_t>(owner) * nvh + hv) * 16384LL)
        : nullptr;
    vec4_fp32 ht_reg[8];
    load_state_fp32_to_htreg_8w_938(
        ht_reg, init_ptr, args.state_v_first, wave_init, lane_init & 15, lane_init >> 4);

    const std::int64_t seq_rem_total = right - left;
    const int k_stride = nqh * 128;
    const int v_stride = nvh * 128;

#pragma unroll 1
    for (int lc = 0; lc < num_chunks; ++lc) {
        const int lane = no_licm_i32(lane_init);
        int wave = wave_init;
        asm volatile("" : "+s"(wave));
        const int r = lane & 15;
        const int g = lane >> 4;
        const int v_tile_idx = wave >> 1;
        const int v_tile_sub = wave & 1;
        const unsigned fz_off = bwd_fz_blk4(r, g) * 4u;

        const std::int64_t tok0 = left + static_cast<std::int64_t>(lc) * 32LL;
        const std::int64_t rem = seq_rem_total - static_cast<std::int64_t>(lc) * 32LL;
        const int valid_rows = (rem < 32LL) ? static_cast<int>(rem) : 32;
        const bool need_advance = (lc + 1 < num_chunks);
        std::uint16_t* h_dst = args.h_ckpt_out_ptr +
            ((c0 + lc) * static_cast<std::int64_t>(nvh) + hv) * 16384LL;

        // Phase 0: Export H^T [128_V, 128_K] -> h_dst via per-wave 2 KiB 0%-BC LDS (128B stores)
        //          Keep h_b[8] in contiguous BF16 for Phase 2 U^T = H^T @ K^T (0 duplicate converts!)
        //          + Wave 0 loads g_l2/gamma/delta/beta -> LDS!
        vec4_bf16 h_b[8];
        {
            if (wave == 0) {
                float g_l2_w = 0.0F;
                float b_w = 0.0F;
                if (lane < valid_rows) {
                    const std::int64_t gb_off = (tok0 + lane) * static_cast<std::int64_t>(nvh) + hv;
                    g_l2_w = as_g1_const(args.g_ptr)[gb_off] * detail::kLog2E;
                    b_w = as_g1_const(args.beta_ptr)[gb_off];
                }
                const float last_l2 = __int_as_float(
                    __builtin_amdgcn_readlane(__float_as_int(g_l2_w), valid_rows - 1));
                if (lane < 32) {
                    lds.g_l2[lane] = g_l2_w;
                    lds.gamma[lane] = (lane < valid_rows) ? prim::fast_exp2f(g_l2_w) : 0.0F;
                    lds.delta[lane] = (lane < valid_rows) ? prim::fast_exp2f(last_l2 - g_l2_w) : 0.0F;
                    lds.beta[lane] = b_w;
                }
            }
            std::uint16_t* priv_h = (wave < 4) ? &lds.k_lds[wave][0] : &lds.v_lds[wave - 4][0];
            detail::mmac_2x_f32x4_to_contig_bf16x4(ht_reg[0], ht_reg[1], r, g, h_b[0], h_b[1]);
            detail::mmac_2x_f32x4_to_contig_bf16x4(ht_reg[2], ht_reg[3], r, g, h_b[2], h_b[3]);
            export_ht_half64_0bc_16b(priv_h, h_dst + 0, wave, lane, h_b[0], h_b[1], h_b[2], h_b[3]);
            detail::mmac_2x_f32x4_to_contig_bf16x4(ht_reg[4], ht_reg[5], r, g, h_b[4], h_b[5]);
            detail::mmac_2x_f32x4_to_contig_bf16x4(ht_reg[6], ht_reg[7], r, g, h_b[6], h_b[7]);
            export_ht_half64_0bc_16b(priv_h, h_dst + 64, wave, lane, h_b[4], h_b[5], h_b[6], h_b[7]);
        }
        prim::wait_lgkmcnt<0, true>();

        // Phase 1: Load K -> k_s128, V -> v_s128 (256B coalesced, 0%-BC swiz128),
        //          plus F -> f_lds (waves 0..2) & strictLower(S_kk*G) -> skk_lds (waves 3..5)!
        load_32x128_8wave_to_lds_swiz128(
            k_s128, args.k_ptr + tok0 * static_cast<std::int64_t>(k_stride) + static_cast<std::int64_t>(hq) * 128LL,
            k_stride, valid_rows, wave, lane);
        load_32x128_8wave_to_lds_swiz128(
            v_s128, args.v_ptr + tok0 * static_cast<std::int64_t>(v_stride) + static_cast<std::int64_t>(hv) * 128LL,
            v_stride, valid_rows, wave, lane);
        if (wave < 6) {
            const int blk = (wave < 3) ? wave : (wave - 3);
            const int row_f = ((blk == 0) ? 0 : 16) + r;
            const int col_base = (blk == 2) ? 16 : 0;
            vec4_bf16 out_b{0u, 0u, 0u, 0u};
            if (row_f < valid_rows) {
                vec2_uint raw_u{};
                if (wave < 3) {
                    const std::uint16_t* a_row =
                        args.a_ptr + ((tok0 + row_f) * static_cast<std::int64_t>(nvh) + hv) * 32LL +
                        col_base + g * 4;
                    raw_u = global_load_v2u(a_row);
                } else {
                    const std::uint16_t* s_row =
                        args.s_kk_ptr + ((c0 + lc) * static_cast<std::int64_t>(nqh) + hq) * 1024LL +
                        row_f * 32 + col_base + g * 4;
                    raw_u = global_load_v2u(s_row);
                }
                const float g_rf = lds.g_l2[row_f];
                vec4_fp32 g_c{};
                __builtin_memcpy(&g_c, &lds.g_l2[col_base + g * 4], 16u);
                vec4_bf16 raw_b{};
                __builtin_memcpy(&raw_b, &raw_u, 8u);
                const vec4_fp32 raw_f = detail::unpack_bf16x4_f32(raw_b);
                vec4_fp32 out_f{0.0F, 0.0F, 0.0F, 0.0F};
                if (wave < 3) {
                    vec4_fp32 b_c{};
                    __builtin_memcpy(&b_c, &lds.beta[col_base + g * 4], 16u);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = col_base + g * 4 + j;
                        const float val = raw_f[j] * prim::fast_exp2f(g_rf - g_c[j]) * b_c[j];
                        out_f[j] = (row_f >= col) ? val : 0.0F;
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = col_base + g * 4 + j;
                        const float val = raw_f[j] * prim::fast_exp2f(g_rf - g_c[j]);
                        out_f[j] = (row_f > col) ? val : 0.0F;
                    }
                }
                out_b = detail::pack_f32x4_bf16(out_f);
            }
            if (wave < 3) {
                __builtin_memcpy(&lds.f_lds[wave][fz_off], &out_b, 8u);
            } else {
                __builtin_memcpy(&lds.skk_lds[wave - 3][fz_off], &out_b, 8u);
            }
        }
        prim::wait_vmcnt<0>();
        prim::wait_lgkmcnt<0, true>();

        // Phase 2 (ZERO BARRIERS, jump-4 resident U/W/Y/R/Vn -> 9 total shuffles vs 14!):
        vec4_fp32 u_lo{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 u_hi{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int wt = 0; wt < 4; ++wt) {
            vec4_bf16 k00{}, k01{}, k10{}, k11{};
            __builtin_memcpy(&k00, &k_s128[0][bwd_swiz128_elem_blk4(r, wt * 8 + g)], 8u);
            __builtin_memcpy(&k01, &k_s128[0][bwd_swiz128_elem_blk4(r, wt * 8 + 4 + g)], 8u);
            __builtin_memcpy(&k10, &k_s128[1][bwd_swiz128_elem_blk4(r, wt * 8 + g)], 8u);
            __builtin_memcpy(&k11, &k_s128[1][bwd_swiz128_elem_blk4(r, wt * 8 + 4 + g)], 8u);
            prim::wait_lgkmcnt<2>();
            u_lo = prim::mmac_f32_16x16x16_bf16(h_b[wt * 2], k00, u_lo);
            u_lo = prim::mmac_f32_16x16x16_bf16(h_b[wt * 2 + 1], k01, u_lo);
            prim::wait_lgkmcnt<0>();
            u_hi = prim::mmac_f32_16x16x16_bf16(h_b[wt * 2], k10, u_hi);
            u_hi = prim::mmac_f32_16x16x16_bf16(h_b[wt * 2 + 1], k11, u_hi);
        }

        const Bf16x8 vt0 = bwd_read_m32x16_swiz128(v_s128[0], v_tile_idx, lane);
        const Bf16x8 vt1 = bwd_read_m32x16_swiz128(v_s128[1], v_tile_idx, lane);
        const vec4_fp32 gam_lo{lds.gamma[g], lds.gamma[g + 4], lds.gamma[g + 8], lds.gamma[g + 12]};
        const vec4_fp32 gam_hi{lds.gamma[16 + g], lds.gamma[20 + g], lds.gamma[24 + g], lds.gamma[28 + g]};
        vec4_bf16 f00{}, f10{}, f11{};
        __builtin_memcpy(&f00, &lds.f_lds[0][fz_off], 8u);
        __builtin_memcpy(&f10, &lds.f_lds[1][fz_off], 8u);
        __builtin_memcpy(&f11, &lds.f_lds[2][fz_off], 8u);
        prim::wait_lgkmcnt<0>();

        vec4_fp32 v0_j{}, v1_j{};
        contig_2x_bf16x4_to_jump_f32(
            (v_tile_sub == 0) ? vt0.b16x4[0] : vt0.b16x4[1],
            (v_tile_sub == 0) ? vt1.b16x4[0] : vt1.b16x4[1],
            r, g, v0_j, v1_j);
        const vec2_fp32 w0a = detail::pk_fma_f32(vec2_fp32{-gam_lo[0], -gam_lo[1]}, vec2_fp32{u_lo[0], u_lo[1]}, vec2_fp32{v0_j[0], v0_j[1]});
        const vec2_fp32 w0b = detail::pk_fma_f32(vec2_fp32{-gam_lo[2], -gam_lo[3]}, vec2_fp32{u_lo[2], u_lo[3]}, vec2_fp32{v0_j[2], v0_j[3]});
        const vec2_fp32 w1a = detail::pk_fma_f32(vec2_fp32{-gam_hi[0], -gam_hi[1]}, vec2_fp32{u_hi[0], u_hi[1]}, vec2_fp32{v1_j[0], v1_j[1]});
        const vec2_fp32 w1b = detail::pk_fma_f32(vec2_fp32{-gam_hi[2], -gam_hi[3]}, vec2_fp32{u_hi[2], u_hi[3]}, vec2_fp32{v1_j[2], v1_j[3]});
        const vec4_fp32 w_lo_j{w0a[0], w0a[1], w0b[0], w0b[1]};
        const vec4_fp32 w_hi_j{w1a[0], w1a[1], w1b[0], w1b[1]};
        vec4_bf16 w_lo_b{}, w_hi_b{};
        detail::mmac_2x_f32x4_to_contig_bf16x4(w_lo_j, w_hi_j, r, g, w_lo_b, w_hi_b);

        vec4_bf16 skk00{}, skk10{}, skk11{};
        __builtin_memcpy(&skk00, &lds.skk_lds[0][fz_off], 8u);
        __builtin_memcpy(&skk10, &lds.skk_lds[1][fz_off], 8u);
        __builtin_memcpy(&skk11, &lds.skk_lds[2][fz_off], 8u);

        const vec4_fp32 y_lo = prim::mmac_f32_16x16x16_bf16(w_lo_b, f00, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
        vec4_fp32 y_hi = prim::mmac_f32_16x16x16_bf16(w_lo_b, f10, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
        y_hi = prim::mmac_f32_16x16x16_bf16(w_hi_b, f11, y_hi);
        vec4_bf16 y_lo_b{}, y_hi_b{};
        detail::mmac_2x_f32x4_to_contig_bf16x4(y_lo, y_hi, r, g, y_lo_b, y_hi_b);
        prim::wait_lgkmcnt<0>();

        const vec4_fp32 sy_lo = prim::mmac_f32_16x16x16_bf16(y_lo_b, skk00, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
        vec4_fp32 sy_hi = prim::mmac_f32_16x16x16_bf16(y_lo_b, skk10, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
        sy_hi = prim::mmac_f32_16x16x16_bf16(y_hi_b, skk11, sy_hi);
        vec4_bf16 r_lo_b{}, r_hi_b{};
        detail::mmac_2x_f32x4_to_contig_bf16x4(
            detail::pk_sub4(w_lo_j, sy_lo), detail::pk_sub4(w_hi_j, sy_hi), r, g, r_lo_b, r_hi_b);

        if (need_advance) {
            const vec4_fp32 del_lo{lds.delta[g], lds.delta[g + 4], lds.delta[g + 8], lds.delta[g + 12]};
            const vec4_fp32 del_hi{lds.delta[16 + g], lds.delta[20 + g], lds.delta[24 + g], lds.delta[28 + g]};
            const float gamma_last = lds.gamma[valid_rows - 1];
            const vec2_fp32 gl2{gamma_last, gamma_last};
            Bf16x8 kt0_cur = bwd_read_m32x16_swiz128(k_s128[0], 0, lane);
            Bf16x8 kt1_cur = bwd_read_m32x16_swiz128(k_s128[1], 0, lane);
            const vec2_fp32 vn0a = detail::pk_mul_f32(vec2_fp32{y_lo[0], y_lo[1]}, vec2_fp32{del_lo[0], del_lo[1]});
            const vec2_fp32 vn0b = detail::pk_mul_f32(vec2_fp32{y_lo[2], y_lo[3]}, vec2_fp32{del_lo[2], del_lo[3]});
            const vec2_fp32 vn1a = detail::pk_mul_f32(vec2_fp32{y_hi[0], y_hi[1]}, vec2_fp32{del_hi[0], del_hi[1]});
            const vec2_fp32 vn1b = detail::pk_mul_f32(vec2_fp32{y_hi[2], y_hi[3]}, vec2_fp32{del_hi[2], del_hi[3]});
            vec4_bf16 vn_lo_b{}, vn_hi_b{};
            detail::mmac_2x_f32x4_to_contig_bf16x4(
                vec4_fp32{vn0a[0], vn0a[1], vn0b[0], vn0b[1]},
                vec4_fp32{vn1a[0], vn1a[1], vn1b[0], vn1b[1]},
                r, g, vn_lo_b, vn_hi_b);
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                ht_reg[kt] = detail::pk_mul4_s(ht_reg[kt], gl2);
            }
#pragma unroll
            for (int wt = 0; wt < 4; ++wt) {
                Bf16x8 kt0_nxt{}, kt1_nxt{};
                if (wt + 1 < 4) {
                    kt0_nxt = bwd_read_m32x16_swiz128(k_s128[0], wt + 1, lane);
                    kt1_nxt = bwd_read_m32x16_swiz128(k_s128[1], wt + 1, lane);
                    prim::wait_lgkmcnt<2>();
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                ht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16(vn_lo_b, kt0_cur.b16x4[0], ht_reg[wt * 2]);
                ht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16(vn_lo_b, kt0_cur.b16x4[1], ht_reg[wt * 2 + 1]);
                ht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16(vn_hi_b, kt1_cur.b16x4[0], ht_reg[wt * 2]);
                ht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16(vn_hi_b, kt1_cur.b16x4[1], ht_reg[wt * 2 + 1]);
                kt0_cur = kt0_nxt;
                kt1_cur = kt1_nxt;
            }
        }

        // Stage Y->v_lds & R->k_lds (0.00% BC!), then 256B full-row coalesced 16B stores!
        prim::s_barrier();
        std::uint32_t* y_lds_u32 = reinterpret_cast<std::uint32_t*>(&lds.v_lds[0][0]);
        std::uint32_t* r_lds_u32 = reinterpret_cast<std::uint32_t*>(&lds.k_lds[0][0]);
        write_16v32t_to_32x128_lds_0bc(y_lds_u32, wave, lane, y_lo_b, y_hi_b);
        write_16v32t_to_32x128_lds_0bc(r_lds_u32, wave, lane, r_lo_b, r_hi_b);
        prim::wait_lgkmcnt<0, true>();

        const int row_s = wave * 4 + (lane >> 4);
        const int blk8_s = lane & 15;
        if (row_s < valid_rows) {
            const int col_sw_s = (blk8_s * 4) ^ (((row_s >> 1) & 3) << 3);
            vec4_uint yu4{}, ru4{};
            __builtin_memcpy(&yu4, &y_lds_u32[row_s * 64 + col_sw_s], 16u);
            __builtin_memcpy(&ru4, &r_lds_u32[row_s * 64 + col_sw_s], 16u);
            prim::wait_lgkmcnt<0>();
            const std::int64_t dst_off =
                (tok0 + row_s) * static_cast<std::int64_t>(v_stride) +
                static_cast<std::int64_t>(hv) * 128LL + blk8_s * 8;
            global_store_v4u_nt(args.y_out_ptr + dst_off, yu4);
            global_store_v4u_nt(args.w_out_ptr + dst_off, ru4);
        }

        if (need_advance) {
            prim::s_barrier();
        }
    }
#else
    (void)args;
#endif
}
#endif

// ============================================================================
// Stage 2c: Backward Auto-CP Seeding (`cp_dht`, K-major FP32, BV=64 4-wave)
// ============================================================================
struct BwdCpSeedDhtArgs {
    const std::uint16_t* q_ptr;
    const std::uint16_t* k_ptr;
    const std::uint16_t* dout_ptr;
    const std::uint16_t* a_ptr;
    const std::uint16_t* s_qk_ptr;
    const float* g_ptr;
    const float* beta_ptr;
    const float* dht_ptr;
    const std::int64_t* seg_cu_seqlens;
    const std::int64_t* seg_chunk_offsets;
    const std::int64_t* raw_to_seg;
    const std::int64_t* raw_cu_seqlens;
    const std::int64_t* raw_chunk_offsets;
    float* segment_dht_out;  // [num_segments, Hv, 128, 128] FP32 K-major
    int num_sequences;
    int num_segments;
    int num_query_heads;
    int num_value_heads;
    int state_v_first;
    float scale;
};

struct alignas(16) BwdSeedDhtLds {
    std::uint16_t qk_lds[2][4][512];           //  8,192 B (K then Q)
    union {
        std::uint16_t dh_full[8][2][512];      // 16,384 B
        struct {
            std::uint16_t v0[2][2][512];       //  4,096 B
            std::uint16_t v1[2][2][512];       //  4,096 B
        } vbuf;
    } work;                                    // 16,384 B
    std::uint16_t mat32[2][512];               //  2,048 B
    BwdCtrlLds ctrl;                           //    512 B
    float wave_max[4];                         //     16 B
    int plan_ctrl[4];                          //     16 B
    int chain_targets[64];                     //    256 B
    BwdCpSeedDhtArgs s_args;                   //   ~160 B
};
static_assert(sizeof(BwdSeedDhtLds) <= 28672u, "BWD Seed dHt LDS must stay <= 28 KiB (2 CTAs/CU)");

__global__ __launch_bounds__(256, 2)
void bwd_cp_seed_dht_gfx938_kernel(const BwdCpSeedDhtArgs* __restrict__ dev_args) {
#pragma clang fp contract(off)
#if defined(__gfx936__) || defined(__gfx938__)
    __shared__ BwdSeedDhtLds lds;
    const int tid = static_cast<int>(threadIdx.x);
    load_desc_to_lds(lds.s_args, dev_args, tid);

    const int wave = prim::readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;
    const int wr = wave >> 1;
    const int wc = wave & 1;

    const int nqh = lds_read_arg(lds.s_args.num_query_heads);
    const int nvh = lds_read_arg(lds.s_args.num_value_heads);
    const int nseq = lds_read_arg(lds.s_args.num_sequences);
    const int active_total = prim::readfirstlane(lds_read_arg(lds.s_args.num_segments) - nseq);

    const int hv_vs = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int hv = prim::readfirstlane(hv_vs / kVSplits64);
    const int v_split = prim::readfirstlane(hv_vs - hv * kVSplits64);
    const int v_base = v_split * kBV64;
    const int a_rank = prim::readfirstlane(static_cast<int>(blockIdx.y));
    if (hv >= nvh || a_rank >= active_total || nseq <= 0) return;

    const auto* raw_to_seg = as_g1_const(lds_read_arg(lds.s_args.raw_to_seg));
    int lo = 0, hi = nseq - 1;
    while (lo < hi) {
        const int mid = lo + ((hi - lo + 1) >> 1);
        if (raw_to_seg[mid] - mid <= a_rank) lo = mid;
        else hi = mid - 1;
    }
    const int seq = prim::readfirstlane(lo);
    const int first_seg = prim::readfirstlane(static_cast<int>(raw_to_seg[seq]));
    const int last_seg = prim::readfirstlane(static_cast<int>(raw_to_seg[seq + 1]) - 1);
    const int num_out = prim::readfirstlane(last_seg - first_seg);
    const int my_k = prim::readfirstlane(a_rank - (first_seg - seq));
    const int hq = prim::readfirstlane(hv / (nvh / nqh));
    const int svf = lds_read_arg(lds.s_args.state_v_first);

    const float* dht_base = lds_read_arg(lds.s_args.dht_ptr);
    const float* raw_dht_hv = (dht_base != nullptr)
        ? (dht_base + (static_cast<std::int64_t>(seq) * nvh + hv) * 16384LL)
        : nullptr;

    if (my_k == 0) {
        copy_state_tile_64(
            lds_read_arg(lds.s_args.segment_dht_out), raw_dht_hv, 0, svf,
            last_seg, hv, nvh, v_base, tid);
    }

    const float dht_max = compute_state_slice_max_64(
        raw_dht_hv, svf, v_base, tid, wave, lane, lds.wave_max);

    const auto* raw_cu = as_g1_const(lds_read_arg(lds.s_args.raw_cu_seqlens));
    const auto* raw_co = as_g1_const(lds_read_arg(lds.s_args.raw_chunk_offsets));
    const std::int64_t left = detail::readfirstlane_i64(raw_cu[seq]);
    const std::int64_t right = detail::readfirstlane_i64(raw_cu[seq + 1]);
    const std::int64_t first_c = detail::readfirstlane_i64(raw_co[seq]);
    const int seq_chunks = prim::readfirstlane(static_cast<int>(raw_co[seq + 1] - first_c));

    // 64-lane parallel forward horizon scan in wave 0 (replaces 1-thread serial scan).
    if (wave == 0) {
        const auto* seg_co = as_g1_const(lds_read_arg(lds.s_args.seg_chunk_offsets));
        const float* g_ptr_loc = lds_read_arg(lds.s_args.g_ptr);
        const bool need_full = (raw_dht_hv != nullptr);
        int plan_exit = 0, plan_start = seq_chunks, plan_target = 0, plan_use_dht = 1, chain_len = 0;
#pragma unroll 1
        for (int k = my_k; k < num_out; ++k) {
            const int dst_seg = last_seg - 1 - k;
            const int prev_end = (k == 0) ? seq_chunks
                : prim::readfirstlane(static_cast<int>(seg_co[dst_seg + 2] - first_c));
            const int cur_t = prim::readfirstlane(static_cast<int>(seg_co[dst_seg + 1] - first_c));
            int cand = prev_end;
            int kindep = 0;
            if (prev_end > cur_t) {
                float running = 0.0F;
                int found_end = -1;
                bool force_exact = false;
                for (int base = cur_t; base < seq_chunks; base += 64) {
                    const int c = base + lane;
                    float gc = 0.0F;
                    bool bad = false;
                    if (c < seq_chunks) {
                        const std::int64_t raw_c = left + static_cast<std::int64_t>(c) * 32LL;
                        const int vc = static_cast<int>((right - raw_c < 32LL) ? (right - raw_c) : 32LL);
                        if (vc > 0) {
                            gc = global_load_f32(g_ptr_loc + (raw_c + vc - 1) * static_cast<std::int64_t>(nvh) + hv);
                            if (!(gc <= 0.0F) || !isfinite(gc)) bad = true;
                        }
                    }
                    if (__ballot(bad) != 0ULL) { force_exact = true; break; }
                    float p = gc;
#pragma unroll
                    for (int off = 1; off < 64; off <<= 1) {
                        const float up = __shfl_up(p, off, 64);
                        if (lane >= off) p += up;
                    }
                    const float tot = running + p;
                    const unsigned long long hit = __ballot((c < seq_chunks) && (tot * detail::kLog2E <= -27.5F));
                    if (found_end < 0 && hit != 0ULL) {
                        const int hit_lane = __ffsll(hit) - 1;
                        found_end = base + hit_lane + 1;
                        if (found_end >= prev_end) break;
                        if (!need_full) break;
                    }
                    running = __shfl(tot, 63, 64);
                    if (base + 63 >= prev_end && found_end >= prev_end) break;
                }
                if (!force_exact && found_end > 0 && found_end < prev_end) {
                    cand = found_end;
                    const bool ok = !need_full ||
                        ((dht_max < 3.4e38F) &&
                         (dht_max == 0.0F || (running * detail::kLog2E + prim::fast_log2f(dht_max) <= -27.5F)));
                    kindep = ok ? 1 : 0;
                }
            }
            if (k == my_k) {
                if (my_k > 0 && !kindep) { plan_exit = 1; break; }
                plan_target = cur_t;
                plan_start = kindep ? cand : seq_chunks;
                plan_use_dht = kindep ? 0 : 1;
            } else if (kindep) {
                break;
            }
            if (lane == 0 && chain_len < 64) lds.chain_targets[chain_len] = cur_t;
            ++chain_len;
        }
        if (lane == 0) {
            lds.plan_ctrl[0] = plan_start;
            lds.plan_ctrl[1] = plan_target;
            lds.plan_ctrl[2] = (plan_use_dht & 1) | ((plan_exit & 1) << 1);
            lds.plan_ctrl[3] = chain_len;
        }
    }
    prim::wait_lgkmcnt<0, true>();

    int seg_start = prim::readfirstlane(lds.plan_ctrl[0]);
    const int seg_target = prim::readfirstlane(lds.plan_ctrl[1]);
    const int pflags = prim::readfirstlane(lds.plan_ctrl[2]);
    const int chain_len = prim::readfirstlane(lds.plan_ctrl[3]);
    if ((pflags & 2) != 0) return;

    vec4_fp32 dh_reg[2][kVSubTiles64];
    load_state_fp32_to_reg64(
        dh_reg, ((pflags & 1) != 0) ? raw_dht_hv : nullptr,
        svf, v_base, wave, r, g);

    const std::int64_t seq_rem_total = right - left;
    const int qk_stride = nqh * 128;
    const int v_stride = nvh * 128;
    const float scale = lds_read_arg(lds.s_args.scale);

#pragma unroll 1
    for (int chain_j = 0; chain_j < chain_len; ++chain_j) {
        const int target_c = (chain_j == 0)
            ? seg_target
            : ((chain_j < 64)
                   ? prim::readfirstlane(lds.chain_targets[chain_j])
                   : prim::readfirstlane(static_cast<int>(
                         as_g1_const(lds_read_arg(lds.s_args.seg_chunk_offsets))[last_seg - (my_k + chain_j)] - first_c)));
#pragma unroll 1
        for (int lc = seg_start - 1; lc >= target_c; --lc) {
            const std::int64_t tok0 = left + static_cast<std::int64_t>(lc) * 32LL;
            const std::int64_t rem = seq_rem_total - static_cast<std::int64_t>(lc) * 32LL;
            const int valid_rows = (rem < 32LL) ? static_cast<int>(rem) : 32;
            const int row = wr * 16 + r;
            const bool row_valid = (row < valid_rows);

            load_32x128_4wave_to_lds(
                lds.qk_lds, lds_read_arg(lds.s_args.k_ptr) + tok0 * qk_stride + static_cast<std::int64_t>(hq) * 128LL,
                qk_stride, valid_rows, wave, lane);
            if (wave == 0) {
                load_ctrl_lds(
                    lds.ctrl, lds_read_arg(lds.s_args.g_ptr) + tok0 * nvh + hv,
                    lds_read_arg(lds.s_args.beta_ptr) + tok0 * nvh + hv,
                    nvh, valid_rows, lane);
            }
            vec4_bf16 do0_b{0u, 0u, 0u, 0u}, do1_b{0u, 0u, 0u, 0u};
            if (row_valid && scale != 0.0F) {
                const std::uint16_t* do_row =
                    lds_read_arg(lds.s_args.dout_ptr) + (tok0 + row) * v_stride + static_cast<std::int64_t>(hv) * 128LL +
                    v_base + wc * 32;
                const vec2_uint du0 = global_load_v2u(do_row + g * 4);
                const vec2_uint du1 = global_load_v2u(do_row + 16 + g * 4);
                vec4_bf16 r0{}, r1{};
                __builtin_memcpy(&r0, &du0, 8u);
                __builtin_memcpy(&r1, &du1, 8u);
                const vec4_fp32 f0 = detail::unpack_bf16x4_f32(r0);
                const vec4_fp32 f1 = detail::unpack_bf16x4_f32(r1);
                do0_b = detail::pack_f32x4_bf16(vec4_fp32{f0[0] * scale, f0[1] * scale, f0[2] * scale, f0[3] * scale});
                do1_b = detail::pack_f32x4_bf16(vec4_fp32{f1[0] * scale, f1[1] * scale, f1[2] * scale, f1[3] * scale});
            }
            stage_reg64_to_hfull(lds.work.dh_full, dh_reg, wave, r, g);
            prim::wait_vmcnt<0>();
            prim::wait_lgkmcnt<0, true>();

            vec4_fp32 dyh0{0.0F, 0.0F, 0.0F, 0.0F}, dyh1{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                vec4_bf16 ka{};
                __builtin_memcpy(&ka, &lds.qk_lds[wr][kt >> 1][r * 32 + (kt & 1) * 16 + g * 4], 8u);
                const Bf16x8 dhb = prim::ds_read_m32x16_bf16(&lds.work.dh_full[kt][wc][lane * 8]);
                prim::wait_lgkmcnt<0>();
                dyh0 = detail::mmac_bf16(ka, dhb.b16x4[0], dyh0);
                dyh1 = detail::mmac_bf16(ka, dhb.b16x4[1], dyh1);
            }
            vec4_fp32 dyh0_c = detail::mmac_to_contig_f32x4(dyh0, r, g);
            vec4_fp32 dyh1_c = detail::mmac_to_contig_f32x4(dyh1, r, g);
            const float del_r = lds.ctrl.delta[row];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                dyh0_c[j] = row_valid ? (dyh0_c[j] * del_r) : 0.0F;
                dyh1_c[j] = row_valid ? (dyh1_c[j] * del_r) : 0.0F;
            }
            prim::s_barrier();

            __builtin_memcpy(&lds.work.vbuf.v0[wr][wc][r * 32 + g * 4], &do0_b, 8u);
            __builtin_memcpy(&lds.work.vbuf.v0[wr][wc][r * 32 + 16 + g * 4], &do1_b, 8u);
            const std::uint16_t* sqk_chunk = lds_read_arg(lds.s_args.s_qk_ptr) +
                ((first_c + lc) * static_cast<std::int64_t>(nqh) + hq) * 1024LL;
#pragma unroll 1
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 256 + tid;
                const int mr = idx >> 5;
                const int mc = idx & 31;
                std::uint16_t val_b = 0u;
                if (mc >= mr && mc < valid_rows) {
                    const float s_val = prim::bf16_to_f32(global_load_u16(sqk_chunk + mc * 32 + mr));
                    val_b = detail::bf16_rne_fast(s_val * prim::fast_exp2f(lds.ctrl.g_l2[mc] - lds.ctrl.g_l2[mr]));
                }
                lds.mat32[mr >> 4][(mr & 15) * 32 + mc] = val_b;
            }
            prim::wait_lgkmcnt<0, true>();

            vec4_fp32 dyo0{0.0F, 0.0F, 0.0F, 0.0F}, dyo1{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                vec4_bf16 ma{};
                __builtin_memcpy(&ma, &lds.mat32[wr][r * 32 + kt * 16 + g * 4], 8u);
                const Bf16x8 dob = prim::ds_read_m32x16_bf16(&lds.work.vbuf.v0[kt][wc][lane * 8]);
                prim::wait_lgkmcnt<0>();
                dyo0 = detail::mmac_bf16(ma, dob.b16x4[0], dyo0);
                dyo1 = detail::mmac_bf16(ma, dob.b16x4[1], dyo1);
            }
            const vec4_fp32 dyo0_c = detail::mmac_to_contig_f32x4(dyo0, r, g);
            const vec4_fp32 dyo1_c = detail::mmac_to_contig_f32x4(dyo1, r, g);
            vec4_bf16 dy0_b{0u, 0u, 0u, 0u}, dy1_b{0u, 0u, 0u, 0u};
            if (row_valid) {
                dy0_b = detail::pack_f32x4_bf16(vec4_fp32{
                    dyh0_c[0] + dyo0_c[0], dyh0_c[1] + dyo0_c[1],
                    dyh0_c[2] + dyo0_c[2], dyh0_c[3] + dyo0_c[3]});
                dy1_b = detail::pack_f32x4_bf16(vec4_fp32{
                    dyh1_c[0] + dyo1_c[0], dyh1_c[1] + dyo1_c[1],
                    dyh1_c[2] + dyo1_c[2], dyh1_c[3] + dyo1_c[3]});
            }
            prim::s_barrier();

            __builtin_memcpy(&lds.work.vbuf.v1[wr][wc][r * 32 + g * 4], &dy0_b, 8u);
            __builtin_memcpy(&lds.work.vbuf.v1[wr][wc][r * 32 + 16 + g * 4], &dy1_b, 8u);
            const std::uint16_t* a_ptr_loc = lds_read_arg(lds.s_args.a_ptr);
#pragma unroll 1
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 256 + tid;
                const int mr = idx >> 5;
                const int mc = idx & 31;
                std::uint16_t val_b = 0u;
                if (mc >= mr && mc < valid_rows) {
                    const std::uint16_t a_raw = global_load_u16(a_ptr_loc + ((tok0 + mc) * nvh + hv) * 32LL + mr);
                    val_b = detail::bf16_rne_fast(
                        prim::bf16_to_f32(a_raw) * prim::fast_exp2f(lds.ctrl.g_l2[mc] - lds.ctrl.g_l2[mr]));
                }
                lds.mat32[mr >> 4][(mr & 15) * 32 + mc] = val_b;
            }
            prim::wait_lgkmcnt<0, true>();

            vec4_fp32 ub0{0.0F, 0.0F, 0.0F, 0.0F}, ub1{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                vec4_bf16 ma{};
                __builtin_memcpy(&ma, &lds.mat32[wr][r * 32 + kt * 16 + g * 4], 8u);
                const Bf16x8 dyb = prim::ds_read_m32x16_bf16(&lds.work.vbuf.v1[kt][wc][lane * 8]);
                prim::wait_lgkmcnt<0>();
                ub0 = detail::mmac_bf16(ma, dyb.b16x4[0], ub0);
                ub1 = detail::mmac_bf16(ma, dyb.b16x4[1], ub1);
            }
            const vec4_fp32 ub0_c = detail::mmac_to_contig_f32x4(ub0, r, g);
            const vec4_fp32 ub1_c = detail::mmac_to_contig_f32x4(ub1, r, g);
            const float ngb = row_valid ? (-lds.ctrl.gamma[row] * lds.ctrl.beta[row]) : 0.0F;
            const vec4_bf16 ngdv0 = detail::pack_f32x4_bf16(vec4_fp32{
                ub0_c[0] * ngb, ub0_c[1] * ngb, ub0_c[2] * ngb, ub0_c[3] * ngb});
            const vec4_bf16 ngdv1 = detail::pack_f32x4_bf16(vec4_fp32{
                ub1_c[0] * ngb, ub1_c[1] * ngb, ub1_c[2] * ngb, ub1_c[3] * ngb});
            const float gam_r = row_valid ? lds.ctrl.gamma[row] : 0.0F;
            const vec4_fp32 do0_f = detail::unpack_bf16x4_f32(do0_b);
            const vec4_fp32 do1_f = detail::unpack_bf16x4_f32(do1_b);
            const vec4_bf16 gdo0 = detail::pack_f32x4_bf16(vec4_fp32{
                do0_f[0] * gam_r, do0_f[1] * gam_r, do0_f[2] * gam_r, do0_f[3] * gam_r});
            const vec4_bf16 gdo1 = detail::pack_f32x4_bf16(vec4_fp32{
                do1_f[0] * gam_r, do1_f[1] * gam_r, do1_f[2] * gam_r, do1_f[3] * gam_r});
            prim::s_barrier();

            __builtin_memcpy(&lds.work.vbuf.v1[wr][wc][r * 32 + g * 4], &ngdv0, 8u);
            __builtin_memcpy(&lds.work.vbuf.v1[wr][wc][r * 32 + 16 + g * 4], &ngdv1, 8u);
            __builtin_memcpy(&lds.work.vbuf.v0[wr][wc][r * 32 + g * 4], &gdo0, 8u);
            __builtin_memcpy(&lds.work.vbuf.v0[wr][wc][r * 32 + 16 + g * 4], &gdo1, 8u);
            prim::wait_lgkmcnt<0, true>();

            update_reg64_kt_rhs(dh_reg, lds.qk_lds, lds.work.vbuf.v1, lds.ctrl.gamma[valid_rows - 1], wave, lane);
            prim::s_barrier();

            if (scale != 0.0F) {
                load_32x128_4wave_to_lds(
                    lds.qk_lds, lds_read_arg(lds.s_args.q_ptr) + tok0 * qk_stride + static_cast<std::int64_t>(hq) * 128LL,
                    qk_stride, valid_rows, wave, lane);
                prim::wait_vmcnt<0>();
                prim::wait_lgkmcnt<0, true>();
                update_reg64_kt_rhs(dh_reg, lds.qk_lds, lds.work.vbuf.v0, 1.0F, wave, lane);
                prim::s_barrier();
            }
        }
        const int dst_seg = last_seg - 1 - (my_k + chain_j);
        float* dst_ptr = lds_read_arg(lds.s_args.segment_dht_out) +
            (static_cast<std::int64_t>(dst_seg) * nvh + hv) * 16384LL;
        store_reg64_to_state_fp32(dh_reg, dst_ptr, 0, v_base, wave, r, g);
        seg_start = target_c;
    }
#else
    (void)dev_args;
#endif
}

// ============================================================================
// Stage 3: Full Backward Chunk-32 Core (8-wave / 512 thr, BV=128, <= 31 KiB LDS)
// ============================================================================
struct BwdCoreArgs {
    const std::uint16_t* q_ptr;
    const std::uint16_t* k_ptr;
    const std::uint16_t* v_ptr;
    const std::uint16_t* dout_ptr;
    const std::uint16_t* a_ptr;
    const std::uint16_t* s_qk_ptr;
    const std::uint16_t* s_kk_ptr;
    const std::uint16_t* h_ckpt_ptr;  // [total_chunks, Hv, 128, 128] BF16 K-major
    const float* g_ptr;
    const float* beta_ptr;
    const float* dht_ptr;             // cp_dht (K-major if cp_enabled) or raw dht (state_v_first)
    const std::int64_t* cu_seqlens_ptr;
    const std::int64_t* chunk_offsets_ptr;
    const std::int64_t* seg_to_raw_ptr;
    const std::int64_t* raw_to_seg_ptr;
    const int* owner_order_ptr;
    std::uint16_t* dq_dst_ptr;        // dq_ptr if Hq==Hv else dq_exp_buf
    std::uint16_t* dk_dst_ptr;        // dk_ptr if Hq==Hv else dk_exp_buf
    std::uint16_t* dv_ptr;
    float* dg_ptr;
    float* dbeta_ptr;
    float* dh0_ptr;                   // Optional (null if !has_initial_state or detached)
    int num_tokens;
    int num_owners;
    int num_query_heads;
    int num_value_heads;
    int is_varlen;
    int cp_enabled;
    int state_v_first;
    float scale;
};

struct BwdCoreMetaLds {
    std::int64_t left;
    std::int64_t c0;
    std::int64_t seq_rem_total;
    int owner;
    int hv;
    int hq;
    int nqh;
    int nvh;
};

union alignas(16) BwdTile32x128Lds {
    std::uint16_t s128[2][kBwdSwiz128Elems];       //  8,192 B (swiz128: 0%-BC ds_read_m32x16)
    std::uint16_t s16[2][4][512];                  //  8,192 B (swiz16x32: 0%-BC ds_read/write_b64)
    std::uint16_t mls[4][1024];                    //  8,192 B (gfx938 native MLS 4x[32,32])
};

struct alignas(16) BwdCoreLds {
    BwdTile32x128Lds buf_a;                        //  8,192 B
    union {
        std::uint16_t h_khalf[4][kBwdSwiz128Elems];// 16,384 B: [64, 128] BF16 (swiz128)
        std::uint16_t h_khalf_p[4][4][512];        // 16,384 B: [64, 128] BF16 (plain 0%-BC)
        std::uint16_t h_vhalf[8][2][512];          // 16,384 B: [128, 64] BF16 (swiz16x32)
        std::uint16_t h_mls[4][2][1024];           // 16,384 B: [128, 64] BF16 (gfx938 native MLS)
        struct {
            BwdTile32x128Lds b0;                   //  8,192 B
            BwdTile32x128Lds b1;                   //  8,192 B
        } pair;
    } work;                                        // 16,384 B
    std::uint16_t mat0[2][512];                    //  2,048 B: dS_qk or temp 32x32 (swiz32)
    std::uint16_t mat1[2][512];                    //  2,048 B: dS_kk or A*Gamma (swiz32)
    BwdCtrlLds ctrl;                               //    512 B
    float dyh_y_w[4][32];                          //    512 B
    float dqk_or_db_w[4][32];                      //    512 B (dbeta_w in Step 3, dqk_w in Step 6)
    float m_dot_row[4][32];                        //    512 B
    float m_dot_col[4][32];                        //    512 B
    float anchor_w[8];                             //     32 B
    BwdCoreMetaLds meta;                           //     48 B (keeps 12+ uniform scalars in LDS -> 0 SGPR spill!)
};
static_assert(sizeof(BwdCoreLds) <= 32768u, "BWD Core 8-wave LDS must stay <= 32 KiB (2 CTAs/CU)");

// Helper: [32, 32] (swiz16x32) @ [32, 128] (plain) -> [16, 32] FP32 using 1-op hardware ds_read_m32x16_bf16.
__device__ __forceinline__ void matmul_32x32_32x128_8wave_hw(
    const std::uint16_t (&mat)[2][512],
    const std::uint16_t (&rhs)[2][4][512],
    int tr, int tc, int lane, int r, int g,
    vec4_fp32& out0, vec4_fp32& out1) {
    vec4_bf16 ma0{}, ma1{};
    __builtin_memcpy(&ma0, &mat[tr][swiz16x32_c4(r, g)], 8u);
    const Bf16x8 rb0 = prim::ds_read_m32x16_bf16(&rhs[0][tc][lane * 8]);
    __builtin_memcpy(&ma1, &mat[tr][swiz16x32_c4(r, 4 + g)], 8u);
    const Bf16x8 rb1 = prim::ds_read_m32x16_bf16(&rhs[1][tc][lane * 8]);
    prim::wait_lgkmcnt<2>();
    vec4_fp32 c0 = detail::mmac_bf16(ma0, rb0.b16x4[0], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    vec4_fp32 c1 = detail::mmac_bf16(ma0, rb0.b16x4[1], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    prim::wait_lgkmcnt<0>();
    c0 = detail::mmac_bf16(ma1, rb1.b16x4[0], c0);
    c1 = detail::mmac_bf16(ma1, rb1.b16x4[1], c1);
    out0 = detail::mmac_to_contig_f32x4(c0, r, g);
    out1 = detail::mmac_to_contig_f32x4(c1, r, g);
}

// Helper: [32, 32]^T (plain) @ [32, 128] (plain) -> [16, 32] FP32 using 1-op hardware ds_read_m32x16_bf16.
__device__ __forceinline__ void matmul_32x32T_32x128_8wave_hw(
    const std::uint16_t (&mat_plain)[2][512],
    const std::uint16_t (&rhs_plain)[2][4][512],
    int tr, int tc, int lane, int r, int g,
    vec4_fp32& out0, vec4_fp32& out1) {
    const Bf16x8 mt0 = prim::ds_read_m32x16_bf16(&mat_plain[0][lane * 8]);
    const Bf16x8 rb0 = prim::ds_read_m32x16_bf16(&rhs_plain[0][tc][lane * 8]);
    const Bf16x8 mt1 = prim::ds_read_m32x16_bf16(&mat_plain[1][lane * 8]);
    const Bf16x8 rb1 = prim::ds_read_m32x16_bf16(&rhs_plain[1][tc][lane * 8]);
    prim::wait_lgkmcnt<2>();
    const vec4_bf16 ma0 = (tr == 0) ? mt0.b16x4[0] : mt0.b16x4[1];
    vec4_fp32 c0 = detail::mmac_bf16(ma0, rb0.b16x4[0], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    vec4_fp32 c1 = detail::mmac_bf16(ma0, rb0.b16x4[1], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    prim::wait_lgkmcnt<0>();
    const vec4_bf16 ma1 = (tr == 0) ? mt1.b16x4[0] : mt1.b16x4[1];
    c0 = detail::mmac_bf16(ma1, rb1.b16x4[0], c0);
    c1 = detail::mmac_bf16(ma1, rb1.b16x4[1], c1);
    out0 = detail::mmac_to_contig_f32x4(c0, r, g);
    out1 = detail::mmac_to_contig_f32x4(c1, r, g);
}

// Helper: [32, 32] (plain row-major mat) @ [32, 128] (plain row-major rhs) -> [16, 32] contiguous FP32.
template <bool NoLicm = false>
__device__ __forceinline__ void matmul_32x32_32x128_8wave_plain(
    const std::uint16_t (&mat_plain)[2][512],
    const std::uint16_t (&rhs_plain)[2][4][512],
    int tr, int tc, int lane, int r, int g,
    vec4_fp32& out0, vec4_fp32& out1) {
    vec4_bf16 ma0{}, ma1{};
    load_plain16x32_0bc<NoLicm>(&mat_plain[tr][0], lane, ma0, ma1);
    const Bf16x8 rb0 = prim::ds_read_m32x16_bf16(&rhs_plain[0][tc][lane * 8]);
    const Bf16x8 rb1 = prim::ds_read_m32x16_bf16(&rhs_plain[1][tc][lane * 8]);
    prim::wait_lgkmcnt<1>();
    vec4_fp32 c0 = detail::mmac_bf16(ma0, rb0.b16x4[0], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    vec4_fp32 c1 = detail::mmac_bf16(ma0, rb0.b16x4[1], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
    prim::wait_lgkmcnt<0>();
    c0 = detail::mmac_bf16(ma1, rb1.b16x4[0], c0);
    c1 = detail::mmac_bf16(ma1, rb1.b16x4[1], c1);
    out0 = detail::mmac_to_contig_f32x4(c0, r, g);
    out1 = detail::mmac_to_contig_f32x4(c1, r, g);
}

// Helper: 8-wave state update dh_reg = scale_prev * dh_reg + lhs^T @ rhs (3 hardware ds_read_m32x16, 0 VALU!)
__device__ __forceinline__ void update_dh_8wave_hw(
    vec4_fp32 (&dh_reg)[2][4],
    const std::uint16_t (&lhs)[2][4][512],
    const std::uint16_t (&rhs)[2][4][512],
    float scale_prev,
    int wk, int wv, int lane) {
    if (scale_prev != 1.0F) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int vs = 0; vs < 4; ++vs) {
                dh_reg[ks][vs][0] *= scale_prev;
                dh_reg[ks][vs][1] *= scale_prev;
                dh_reg[ks][vs][2] *= scale_prev;
                dh_reg[ks][vs][3] *= scale_prev;
            }
    }
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        const Bf16x8 la = prim::ds_read_m32x16_bf16(&lhs[kt][wk][lane * 8]);
        const Bf16x8 rb0 = prim::ds_read_m32x16_bf16(&rhs[kt][wv * 2 + 0][lane * 8]);
        const Bf16x8 rb1 = prim::ds_read_m32x16_bf16(&rhs[kt][wv * 2 + 1][lane * 8]);
        prim::wait_lgkmcnt<1>();
        dh_reg[0][0] = detail::mmac_bf16(la.b16x4[0], rb0.b16x4[0], dh_reg[0][0]);
        dh_reg[0][1] = detail::mmac_bf16(la.b16x4[0], rb0.b16x4[1], dh_reg[0][1]);
        dh_reg[1][0] = detail::mmac_bf16(la.b16x4[1], rb0.b16x4[0], dh_reg[1][0]);
        dh_reg[1][1] = detail::mmac_bf16(la.b16x4[1], rb0.b16x4[1], dh_reg[1][1]);
        prim::wait_lgkmcnt<0>();
        dh_reg[0][2] = detail::mmac_bf16(la.b16x4[0], rb1.b16x4[0], dh_reg[0][2]);
        dh_reg[0][3] = detail::mmac_bf16(la.b16x4[0], rb1.b16x4[1], dh_reg[0][3]);
        dh_reg[1][2] = detail::mmac_bf16(la.b16x4[1], rb1.b16x4[0], dh_reg[1][2]);
        dh_reg[1][3] = detail::mmac_bf16(la.b16x4[1], rb1.b16x4[1], dh_reg[1][3]);
    }
}

__device__ __forceinline__ void store_bf16_row_pair_8b(
    std::uint16_t* dst_row_32, vec4_bf16 b0, vec4_bf16 b1, int g) {
    vec2_uint u0{}, u1{};
    __builtin_memcpy(&u0, &b0, 8u);
    __builtin_memcpy(&u1, &b1, 8u);
    if ((reinterpret_cast<std::uintptr_t>(dst_row_32) & 7u) == 0u) {
        global_store_v2u(dst_row_32 + g * 4, u0);
        global_store_v2u(dst_row_32 + 16 + g * 4, u1);
    } else {
        auto* gd0 = as_g1_mut(dst_row_32 + g * 4);
        auto* gd1 = as_g1_mut(dst_row_32 + 16 + g * 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            gd0[i] = b0[i];
            gd1[i] = b1[i];
        }
    }
}

template <bool PrecompWY>
__device__ __forceinline__
void bwd_core_8wave_gfx938_body(const BwdCoreArgs* __restrict__ dev_args) {
#pragma clang fp contract(off)
#if defined(__gfx936__) || defined(__gfx938__)
    __shared__ BwdCoreLds lds;
    const int tid = static_cast<int>(threadIdx.x);

    const int wave_init = prim::readfirstlane(tid >> 6);  // 0..7
    const int lane_init = tid & 63;
    const int r_init = lane_init & 15;
    const int g_init = lane_init >> 4;

    // Two views over the 8 waves (re-derived inside chunk loop to prevent SGPR LICM!)
    const int wk_init = prim::readfirstlane(wave_init >> 1);   // 0..3 (state K 32-row block)
    const int wv_init = prim::readfirstlane(wave_init & 1);    // 0..1 (state V 64-col half)

    const int nqh_init = BWD_KARG(dev_args, BwdCoreArgs, num_query_heads);
    const int nvh_init = BWD_KARG(dev_args, BwdCoreArgs, num_value_heads);
    const int hv_init = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int owner_slot = prim::readfirstlane(static_cast<int>(blockIdx.y));
    if (hv_init >= nvh_init || owner_slot >= BWD_KARG(dev_args, BwdCoreArgs, num_owners)) return;
    const int* order_ptr = BWD_KARG(dev_args, BwdCoreArgs, owner_order_ptr);
    const int owner_init = (order_ptr != nullptr)
        ? prim::readfirstlane(as_g1_const(order_ptr)[owner_slot])
        : owner_slot;
    const int hq_init = prim::readfirstlane(hv_init / (nvh_init / nqh_init));

    std::int64_t left_init = 0, right_init = 0, c0_init = 0;
    int num_chunks = 0;
    resolve_owner_bounds(
        owner_init, BWD_KARG(dev_args, BwdCoreArgs, is_varlen), BWD_KARG(dev_args, BwdCoreArgs, cp_enabled),
        BWD_KARG(dev_args, BwdCoreArgs, num_tokens),
        BWD_KARG(dev_args, BwdCoreArgs, cu_seqlens_ptr), BWD_KARG(dev_args, BwdCoreArgs, chunk_offsets_ptr),
        left_init, right_init, c0_init, num_chunks);

    if (tid == 0) {
        lds.meta.left = left_init;
        lds.meta.c0 = c0_init;
        lds.meta.seq_rem_total = right_init - left_init;
        lds.meta.owner = owner_init;
        lds.meta.hv = hv_init;
        lds.meta.hq = hq_init;
        lds.meta.nqh = nqh_init;
        lds.meta.nvh = nvh_init;
    }
    prim::wait_lgkmcnt<0, true>();

    // Load initial dH [128, 128] FP32 into dh_reg[2][4] (32 VGPRs/thread)
    vec4_fp32 dh_reg[2][4];
    {
        const float* dht_base = BWD_KARG(dev_args, BwdCoreArgs, dht_ptr);
        const float* dht_src = (dht_base != nullptr)
            ? (dht_base + (static_cast<std::int64_t>(owner_init) * nvh_init + hv_init) * 16384LL)
            : nullptr;
        const int dht_v_first = (BWD_KARG(dev_args, BwdCoreArgs, cp_enabled) != 0)
            ? 0 : BWD_KARG(dev_args, BwdCoreArgs, state_v_first);
        load_state_fp32_to_reg64(dh_reg, dht_src, dht_v_first, wv_init * 64, wk_init, r_init, g_init);
    }

#pragma unroll 1
    for (int lc = num_chunks - 1; lc >= 0; --lc) {
        int wave = wave_init;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+s"(wave));
#endif
        const int tr = wave >> 2;
        const int tc = wave & 3;
        const int wk = wave >> 1;
        const int wv = wave & 1;
        const int lane = no_licm_i32(lane_init);
        const int r = lane & 15;
        const int g = lane >> 4;
        const std::int64_t tok0 = lds_read_arg(lds.meta.left) + static_cast<std::int64_t>(lc) * 32LL;
        const std::int64_t c_glob = lds_read_arg(lds.meta.c0) + static_cast<std::int64_t>(lc);
        const std::int64_t rem = lds_read_arg(lds.meta.seq_rem_total) - static_cast<std::int64_t>(lc) * 32LL;
        const int valid_rows = (rem < 32LL) ? static_cast<int>(rem) : 32;
        const int nqh = BWD_KARG(dev_args, BwdCoreArgs, num_query_heads);
        const int nvh = BWD_KARG(dev_args, BwdCoreArgs, num_value_heads);
        const int hv = lds_read_arg(lds.meta.hv);
        const int hq = lds_read_arg(lds.meta.hq);
        const int qk_stride = nqh * 128;
        const int v_stride = nvh * 128;
        const int row = tr * 16 + r;
        const bool row_valid = (row < valid_rows);

        // Wave-uniform 64-bit chunk offsets (compute s_chunk_off/a_chunk_off locally to keep SGPRs < 90!)
        const std::int64_t qk_chunk_off = tok0 * static_cast<std::int64_t>(qk_stride) + static_cast<std::int64_t>(hq) * 128LL;
        const std::int64_t v_chunk_off = tok0 * static_cast<std::int64_t>(v_stride) + static_cast<std::int64_t>(hv) * 128LL;
        const std::uint32_t row_v_off = static_cast<std::uint32_t>(row * v_stride + tc * 32);

        // Precompute the 4 hot per-lane LDS offsets once per chunk (reused 15-20x each!)
        const unsigned off128_0 = bwd_swiz128_elem_blk4(r, tc * 8 + g);
        const unsigned off128_1 = bwd_swiz128_elem_blk4(r, tc * 8 + 4 + g);
        const unsigned off16_0 = static_cast<unsigned>(swiz16x32_c4(r, g));
        const unsigned off16_1 = static_cast<unsigned>(swiz16x32_c4(r, 4 + g));

        // ====================================================================
        // Step 1: Load K -> buf_a (gfx938 MLS or 0%-BC swiz16x32), ctrl, s*dO -> do_reg;
        //         PrecompWY=true: load Y directly -> y_reg, overlap dh_reg(kh=0) -> h_khalf!
        //                         (0 W load, 0 S_kk load, 0 S_kk@Y, only 1 barrier!)
        //         PrecompWY=false: full recompute from H_c + V (zero_copy_h / aliased outputs).
        // ====================================================================
#if defined(__gfx938__)
        const bool mls_ok = PrecompWY && (valid_rows == 32) &&
            ((reinterpret_cast<std::uintptr_t>(BWD_KARG(dev_args, BwdCoreArgs, k_ptr)) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(BWD_KARG(dev_args, BwdCoreArgs, q_ptr)) & 15u) == 0u);
        {
            const std::uint16_t* k_base_s1 = BWD_KARG(dev_args, BwdCoreArgs, k_ptr) + qk_chunk_off;
            if (mls_ok) {
                if (wave < 4) {
                    prim::publish_32x32_bf16_matrix_gfx938(lds.buf_a.mls[wave], k_base_s1 + wave * 32, qk_stride);
                }
            } else {
                load_32x128_8wave_to_lds_swiz(lds.buf_a.s16, k_base_s1, qk_stride, valid_rows, wave, lane);
            }
        }
#else
        load_32x128_8wave_to_lds_swiz(
            lds.buf_a.s16, BWD_KARG(dev_args, BwdCoreArgs, k_ptr) + qk_chunk_off,
            qk_stride, valid_rows, wave, lane);
#endif
        if (no_licm_i32(wave) == 0) {
            load_ctrl_lds(
                lds.ctrl, BWD_KARG(dev_args, BwdCoreArgs, g_ptr) + tok0 * nvh + hv,
                BWD_KARG(dev_args, BwdCoreArgs, beta_ptr) + tok0 * nvh + hv,
                nvh, valid_rows, lane);
        }

        vec4_bf16 do_reg0{0u, 0u, 0u, 0u}, do_reg1{0u, 0u, 0u, 0u};
        vec4_bf16 y_reg0{0u, 0u, 0u, 0u}, y_reg1{0u, 0u, 0u, 0u};
        vec4_bf16 r_reg0{0u, 0u, 0u, 0u}, r_reg1{0u, 0u, 0u, 0u};
        float gam_r = 0.0F;

        if constexpr (PrecompWY) {
            const int rm_l = lane >> 2;
            const int gd_l = lane & 3;
            const int row_ml = tr * 16 + rm_l;
            const std::uint32_t coal_v_off = static_cast<std::uint32_t>(row_ml * v_stride + tc * 32 + gd_l * 4);
            vec2_uint dr0_u{0u, 0u}, dr1_u{0u, 0u}, yr0_u{0u, 0u}, yr1_u{0u, 0u};
            const float scale_s1 = BWD_KARG(dev_args, BwdCoreArgs, scale);
            if (row_ml < valid_rows) {
                const std::uint16_t* y_ptr_c = BWD_KARG(dev_args, BwdCoreArgs, dk_dst_ptr) + v_chunk_off + coal_v_off;
                yr0_u = global_load_v2u(y_ptr_c);
                yr1_u = global_load_v2u(y_ptr_c + 16);
                if (scale_s1 != 0.0F) {
                    const std::uint16_t* do_ptr_c = BWD_KARG(dev_args, BwdCoreArgs, dout_ptr) + v_chunk_off + coal_v_off;
                    dr0_u = global_load_v2u(do_ptr_c);
                    dr1_u = global_load_v2u(do_ptr_c + 16);
                }
            }
            // Overlap dh_reg (kh=0) -> lds.work.h_khalf_p (0.0%-BC plain!) while K/dO/Y/ctrl loads are in flight!
            if ((wk >> 1) == 0) {
                const int k_tile_in_h = (wk & 1) * 2;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    vec4_bf16 b0, b1, b2, b3;
                    detail::mmac_2x_f32x4_to_contig_bf16x4(dh_reg[ks][0], dh_reg[ks][1], r, g, b0, b1);
                    detail::mmac_2x_f32x4_to_contig_bf16x4(dh_reg[ks][2], dh_reg[ks][3], r, g, b2, b3);
                    store_plain16x32_0bc<false>(&lds.work.h_khalf_p[k_tile_in_h + ks][wv * 2 + 0][0], b0, b1, lane);
                    store_plain16x32_0bc<false>(&lds.work.h_khalf_p[k_tile_in_h + ks][wv * 2 + 1][0], b2, b3, lane);
                }
            }
            prim::wait_vmcnt<0>();
            {
                const int inv_src = (r << 2) | g;
                const vec2_uint yu0{bpermute_u32(yr0_u[0], inv_src), bpermute_u32(yr0_u[1], inv_src)};
                const vec2_uint yu1{bpermute_u32(yr1_u[0], inv_src), bpermute_u32(yr1_u[1], inv_src)};
                __builtin_memcpy(&y_reg0, &yu0, 8u);
                __builtin_memcpy(&y_reg1, &yu1, 8u);
                if (scale_s1 != 0.0F) {
                    const vec2_uint du0{bpermute_u32(dr0_u[0], inv_src), bpermute_u32(dr0_u[1], inv_src)};
                    const vec2_uint du1{bpermute_u32(dr1_u[0], inv_src), bpermute_u32(dr1_u[1], inv_src)};
                    vec4_bf16 r0{}, r1{};
                    __builtin_memcpy(&r0, &du0, 8u);
                    __builtin_memcpy(&r1, &du1, 8u);
                    const vec2_fp32 sc2{scale_s1, scale_s1};
                    do_reg0 = detail::pack_f32x4_bf16(detail::pk_mul4_s(detail::unpack_bf16x4_f32(r0), sc2));
                    do_reg1 = detail::pack_f32x4_bf16(detail::pk_mul4_s(detail::unpack_bf16x4_f32(r1), sc2));
                }
            }
            prim::wait_lgkmcnt<0, true>();
            gam_r = lds.ctrl.gamma[row];
        } else {
            vec4_bf16 v_reg0{0u, 0u, 0u, 0u}, v_reg1{0u, 0u, 0u, 0u};
            if (row_valid) {
                const float scale = BWD_KARG(dev_args, BwdCoreArgs, scale);
                const std::uint16_t* v_row = BWD_KARG(dev_args, BwdCoreArgs, v_ptr) + v_chunk_off + row_v_off;
                const vec2_uint vr0_u = global_load_v2u(v_row + g * 4);
                const vec2_uint vr1_u = global_load_v2u(v_row + 16 + g * 4);
                __builtin_memcpy(&v_reg0, &vr0_u, 8u);
                __builtin_memcpy(&v_reg1, &vr1_u, 8u);
                if (scale != 0.0F) {
                    const std::uint16_t* do_row = BWD_KARG(dev_args, BwdCoreArgs, dout_ptr) + v_chunk_off + row_v_off;
                    const vec2_uint dr0_u = global_load_v2u(do_row + g * 4);
                    const vec2_uint dr1_u = global_load_v2u(do_row + 16 + g * 4);
                    vec4_bf16 r0{}, r1{};
                    __builtin_memcpy(&r0, &dr0_u, 8u);
                    __builtin_memcpy(&r1, &dr1_u, 8u);
                    const vec2_fp32 sc2{scale, scale};
                    do_reg0 = detail::pack_f32x4_bf16(detail::pk_mul4_s(detail::unpack_bf16x4_f32(r0), sc2));
                    do_reg1 = detail::pack_f32x4_bf16(detail::pk_mul4_s(detail::unpack_bf16x4_f32(r1), sc2));
                }
            }

            vec4_fp32 u_fwd0{0.0F, 0.0F, 0.0F, 0.0F}, u_fwd1{0.0F, 0.0F, 0.0F, 0.0F};
            float anchor_acc = 0.0F;
            {
                const std::uint16_t* h_chunk =
                    BWD_KARG(dev_args, BwdCoreArgs, h_ckpt_ptr) + (c_glob * static_cast<std::int64_t>(nvh) + hv) * 16384LL;
#pragma unroll 1
                for (int kh = 0; kh < 2; ++kh) {
                    const int r_h = lane >> 2;
                    const int c8_h = lane & 3;
                    const std::uint16_t* src0 = h_chunk + (kh * 64 + wk * 16 + r_h) * 128 + wv * 64 + c8_h * 8;
                    const vec4_uint h0 = global_load_v4u(src0);
                    const vec4_uint h1 = global_load_v4u(src0 + 32);
                    __builtin_memcpy(&lds.work.h_khalf[wk][bwd_swiz128_elem_blk8(r_h, wv * 8 + c8_h)], &h0, 16u);
                    __builtin_memcpy(&lds.work.h_khalf[wk][bwd_swiz128_elem_blk8(r_h, wv * 8 + 4 + c8_h)], &h1, 16u);
                    prim::wait_vmcnt<0>();
                    prim::wait_lgkmcnt<0, true>();

                    {
                        const int kb0 = kh * 4;
                        vec4_bf16 ka_cur{};
                        __builtin_memcpy(&ka_cur, &lds.buf_a.s16[tr][kb0 >> 1][off16_0], 8u);
                        Bf16x8 hb_cur = bwd_read_m32x16_swiz128(lds.work.h_khalf[0], tc, lane);
#pragma unroll
                        for (int kt = 0; kt < 4; ++kt) {
                            vec4_bf16 ka_nxt{};
                            Bf16x8 hb_nxt{};
                            if (kt + 1 < 4) {
                                const int kb_n = kb0 + kt + 1;
                                __builtin_memcpy(&ka_nxt, &lds.buf_a.s16[tr][kb_n >> 1][(kb_n & 1) ? off16_1 : off16_0], 8u);
                                hb_nxt = bwd_read_m32x16_swiz128(lds.work.h_khalf[kt + 1], tc, lane);
                                prim::wait_lgkmcnt<2>();
                            } else {
                                prim::wait_lgkmcnt<0>();
                            }
                            u_fwd0 = detail::mmac_bf16(ka_cur, hb_cur.b16x4[0], u_fwd0);
                            u_fwd1 = detail::mmac_bf16(ka_cur, hb_cur.b16x4[1], u_fwd1);
                            ka_cur = ka_nxt;
                            hb_cur = hb_nxt;
                        }
                    }

                    if ((wk >> 1) == kh) {
                        const int k_tile_in_h = (wk & 1) * 2;
#pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            const std::uint16_t* ht = &lds.work.h_khalf[k_tile_in_h + ks][0];
#if defined(__gfx938__)
#pragma unroll
                            for (int vs = 0; vs < 4; ++vs) {
                                vec4_bf16 hcv{};
                                __builtin_memcpy(&hcv, ht + bwd_swiz128_elem_blk4(r, wv * 16 + vs * 4 + g), 8u);
                                const vec4_fp32 hcf = detail::unpack_bf16x4_f32(hcv);
                                anchor_acc = fmaf(dh_reg[ks][vs][0], hcf[0], anchor_acc);
                                anchor_acc = fmaf(dh_reg[ks][vs][1], hcf[1], anchor_acc);
                                anchor_acc = fmaf(dh_reg[ks][vs][2], hcf[2], anchor_acc);
                                anchor_acc = fmaf(dh_reg[ks][vs][3], hcf[3], anchor_acc);
                            }
#else
#pragma unroll
                            for (int vp = 0; vp < 2; ++vp) {
                                vec4_bf16 hcv0{}, hcv1{};
                                __builtin_memcpy(&hcv0, ht + bwd_swiz128_elem_blk4(r, wv * 16 + vp * 8 + g), 8u);
                                __builtin_memcpy(&hcv1, ht + bwd_swiz128_elem_blk4(r, wv * 16 + vp * 8 + 4 + g), 8u);
                                const std::uint32_t u0 = static_cast<std::uint32_t>(hcv0[0]) | (static_cast<std::uint32_t>(hcv1[0]) << 16);
                                const std::uint32_t u1 = static_cast<std::uint32_t>(hcv0[1]) | (static_cast<std::uint32_t>(hcv1[1]) << 16);
                                const std::uint32_t u2 = static_cast<std::uint32_t>(hcv0[2]) | (static_cast<std::uint32_t>(hcv1[2]) << 16);
                                const std::uint32_t u3 = static_cast<std::uint32_t>(hcv0[3]) | (static_cast<std::uint32_t>(hcv1[3]) << 16);
                                std::uint32_t q0, q1, q2, q3;
                                detail::jump_to_contig_u32x4(u0, u1, u2, u3, r, g, q0, q1, q2, q3);
                                const int vs0 = vp * 2;
                                anchor_acc = fmaf(dh_reg[ks][vs0][0], __uint_as_float(q0 << 16), anchor_acc);
                                anchor_acc = fmaf(dh_reg[ks][vs0][1], __uint_as_float(q1 << 16), anchor_acc);
                                anchor_acc = fmaf(dh_reg[ks][vs0][2], __uint_as_float(q2 << 16), anchor_acc);
                                anchor_acc = fmaf(dh_reg[ks][vs0][3], __uint_as_float(q3 << 16), anchor_acc);
                                anchor_acc = fmaf(dh_reg[ks][vs0 + 1][0], __uint_as_float(q0 & 0xFFFF0000u), anchor_acc);
                                anchor_acc = fmaf(dh_reg[ks][vs0 + 1][1], __uint_as_float(q1 & 0xFFFF0000u), anchor_acc);
                                anchor_acc = fmaf(dh_reg[ks][vs0 + 1][2], __uint_as_float(q2 & 0xFFFF0000u), anchor_acc);
                                anchor_acc = fmaf(dh_reg[ks][vs0 + 1][3], __uint_as_float(q3 & 0xFFFF0000u), anchor_acc);
                            }
#endif
                        }
                    }
                    prim::s_barrier();
                }
            }
            anchor_acc = prim::warp_sum_64(anchor_acc);
            if (lane == 0) lds.anchor_w[wave] = anchor_acc;

            const vec4_fp32 uf0_c = detail::mmac_to_contig_f32x4(u_fwd0, r, g);
            const vec4_fp32 uf1_c = detail::mmac_to_contig_f32x4(u_fwd1, r, g);
            const vec4_fp32 vf0 = detail::unpack_bf16x4_f32(v_reg0);
            const vec4_fp32 vf1 = detail::unpack_bf16x4_f32(v_reg1);
            gam_r = lds.ctrl.gamma[row];
            const vec2_fp32 ng2{-gam_r, -gam_r};
            const vec4_fp32 wf0 = detail::pk_fma4_s(uf0_c, ng2, vf0);
            const vec4_fp32 wf1 = detail::pk_fma4_s(uf1_c, ng2, vf1);
            const vec4_bf16 wb0 = detail::pack_f32x4_bf16(wf0);
            const vec4_bf16 wb1 = detail::pack_f32x4_bf16(wf1);
            __builtin_memcpy(&lds.work.pair.b0.s128[tr][off128_0], &wb0, 8u);
            __builtin_memcpy(&lds.work.pair.b0.s128[tr][off128_1], &wb1, 8u);

            // Single-pass A load: F -> mat0 (swiz32) AND A*Gamma -> mat1 (swiz32)
            {
                const int tid_m = no_licm_i32(tid);
                if (tid_m < 256) {
                    const int mr = tid_m >> 3;
                    const int c4 = tid_m & 7;
                    const int mc0 = c4 << 2;
                    vec4_bf16 fb{0u, 0u, 0u, 0u};
                    vec4_bf16 agb{0u, 0u, 0u, 0u};
                    if (mr >= mc0 && mr < valid_rows) {
                        const std::uint16_t* a_ptr_loc = BWD_KARG(dev_args, BwdCoreArgs, a_ptr) + (tok0 * static_cast<std::int64_t>(nvh) + hv) * 32LL;
                        const vec2_uint au = global_load_v2u(a_ptr_loc + static_cast<std::uint32_t>(mr * nvh * 32 + mc0));
                        vec4_bf16 av{};
                        __builtin_memcpy(&av, &au, 8u);
                        const vec4_fp32 af = detail::unpack_bf16x4_f32(av);
                        vec4_fp32 gc4{}, bc4{};
                        __builtin_memcpy(&gc4, &lds.ctrl.g_l2[mc0], 16u);
                        __builtin_memcpy(&bc4, &lds.ctrl.beta[mc0], 16u);
                        const float gr = lds.ctrl.g_l2[mr];
                        vec4_fp32 agf{0.0F, 0.0F, 0.0F, 0.0F};
                        vec4_fp32 ff{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float ag_val = af[j] * prim::fast_exp2f(gr - gc4[j]);
                            const bool keep = (mr >= mc0 + j);
                            agf[j] = keep ? ag_val : 0.0F;
                            ff[j] = keep ? (ag_val * bc4[j]) : 0.0F;
                        }
                        agb = detail::pack_f32x4_bf16(agf);
                        fb = detail::pack_f32x4_bf16(ff);
                    }
                    const unsigned moff = bwd_swiz32_elem_blk4(mr & 15, c4);
                    __builtin_memcpy(&lds.mat0[mr >> 4][moff], &fb, 8u);
                    __builtin_memcpy(&lds.mat1[mr >> 4][moff], &agb, 8u);
                }
            }
            prim::wait_lgkmcnt<0, true>();

            vec4_fp32 yf0{}, yf1{};
            matmul_32x32_32x128_8wave_swiz32(lds.mat0, lds.work.pair.b0.s128, tr, tc, lane, r, g, yf0, yf1);
            y_reg0 = detail::pack_f32x4_bf16(yf0);
            y_reg1 = detail::pack_f32x4_bf16(yf1);
            __builtin_memcpy(&lds.work.pair.b1.s128[tr][off128_0], &y_reg0, 8u);
            __builtin_memcpy(&lds.work.pair.b1.s128[tr][off128_1], &y_reg1, 8u);

            prim::s_barrier();
            // Coalesced 8B (4 BF16/thread) strictLower(S_kk * Gamma) -> mat0 (swiz32)
            {
                const int tid_m = no_licm_i32(tid);
                if (tid_m < 256) {
                    const int mr = tid_m >> 3;
                    const int c4 = tid_m & 7;
                    const int mc0 = c4 << 2;
                    vec4_bf16 sb{0u, 0u, 0u, 0u};
                    if (mr > mc0 && mr < valid_rows) {
                        const std::uint16_t* skk_chunk = BWD_KARG(dev_args, BwdCoreArgs, s_kk_ptr) + (c_glob * static_cast<std::int64_t>(nqh) + hq) * 1024LL;
                        const vec2_uint su = global_load_v2u(skk_chunk + static_cast<std::uint32_t>(mr * 32 + mc0));
                        vec4_bf16 sv{};
                        __builtin_memcpy(&sv, &su, 8u);
                        const vec4_fp32 sf = detail::unpack_bf16x4_f32(sv);
                        vec4_fp32 gc4{};
                        __builtin_memcpy(&gc4, &lds.ctrl.g_l2[mc0], 16u);
                        const float gr = lds.ctrl.g_l2[mr];
                        vec4_fp32 sbf{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float v = sf[j] * prim::fast_exp2f(gr - gc4[j]);
                            sbf[j] = (mr > mc0 + j) ? v : 0.0F;
                        }
                        sb = detail::pack_f32x4_bf16(sbf);
                    }
                    __builtin_memcpy(&lds.mat0[mr >> 4][bwd_swiz32_elem_blk4(mr & 15, c4)], &sb, 8u);
                }
            }
            prim::wait_lgkmcnt<0, true>();

            vec4_fp32 t0{}, t1{};
            matmul_32x32_32x128_8wave_swiz32(lds.mat0, lds.work.pair.b1.s128, tr, tc, lane, r, g, t0, t1);
            r_reg0 = detail::pack_f32x4_bf16(detail::pk_sub4(wf0, t0));
            r_reg1 = detail::pack_f32x4_bf16(detail::pk_sub4(wf1, t1));
            prim::s_barrier();
        }

        // ====================================================================
        // Step 2: dY^(H) = diag(delta)*(K @ dH_end), <dY^(H), Y>, dY^(O), dY.
        //         PrecompWY=true: kh=0 already in h_khalf; overlap A*Gamma in idle waves during kh=1!
        // ====================================================================
        vec4_fp32 dyh0{0.0F, 0.0F, 0.0F, 0.0F}, dyh1{0.0F, 0.0F, 0.0F, 0.0F};
        if constexpr (PrecompWY) {
            // kh = 0: K (gfx938 MLS or buf_a.s16 0%-BC) @ dH_end[0:64] (h_khalf_p 0.0%-BC plain!)
#if defined(__gfx938__)
            if (mls_ok) {
                const Bf16x8 kt0 = bwd_read_mls_a_gfx938(lds.buf_a.mls[0], tr);
                const Bf16x8 dhb0 = prim::ds_read_m32x16_bf16(&lds.work.h_khalf_p[0][tc][lane * 8]);
                const Bf16x8 dhb1 = prim::ds_read_m32x16_bf16(&lds.work.h_khalf_p[1][tc][lane * 8]);
                const Bf16x8 kt1 = bwd_read_mls_a_gfx938(lds.buf_a.mls[1], tr);
                const Bf16x8 dhb2 = prim::ds_read_m32x16_bf16(&lds.work.h_khalf_p[2][tc][lane * 8]);
                const Bf16x8 dhb3 = prim::ds_read_m32x16_bf16(&lds.work.h_khalf_p[3][tc][lane * 8]);
                prim::wait_lgkmcnt<4>();
                dyh0 = detail::mmac_bf16(kt0.b16x4[0], dhb0.b16x4[0], dyh0);
                dyh1 = detail::mmac_bf16(kt0.b16x4[0], dhb0.b16x4[1], dyh1);
                prim::wait_lgkmcnt<3>();
                dyh0 = detail::mmac_bf16(kt0.b16x4[1], dhb1.b16x4[0], dyh0);
                dyh1 = detail::mmac_bf16(kt0.b16x4[1], dhb1.b16x4[1], dyh1);
                prim::wait_lgkmcnt<1>();
                dyh0 = detail::mmac_bf16(kt1.b16x4[0], dhb2.b16x4[0], dyh0);
                dyh1 = detail::mmac_bf16(kt1.b16x4[0], dhb2.b16x4[1], dyh1);
                prim::wait_lgkmcnt<0>();
                dyh0 = detail::mmac_bf16(kt1.b16x4[1], dhb3.b16x4[0], dyh0);
                dyh1 = detail::mmac_bf16(kt1.b16x4[1], dhb3.b16x4[1], dyh1);
            } else
#endif
            {
                vec4_bf16 ka_cur{};
                __builtin_memcpy(&ka_cur, &lds.buf_a.s16[tr][0][off16_0], 8u);
                Bf16x8 dhb_cur = prim::ds_read_m32x16_bf16(&lds.work.h_khalf_p[0][tc][lane * 8]);
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    vec4_bf16 ka_nxt{};
                    Bf16x8 dhb_nxt{};
                    if (kt + 1 < 4) {
                        const int kb_n = kt + 1;
                        __builtin_memcpy(&ka_nxt, &lds.buf_a.s16[tr][kb_n >> 1][(kb_n & 1) ? off16_1 : off16_0], 8u);
                        dhb_nxt = prim::ds_read_m32x16_bf16(&lds.work.h_khalf_p[kt + 1][tc][lane * 8]);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    dyh0 = detail::mmac_bf16(ka_cur, dhb_cur.b16x4[0], dyh0);
                    dyh1 = detail::mmac_bf16(ka_cur, dhb_cur.b16x4[1], dyh1);
                    ka_cur = ka_nxt;
                    dhb_cur = dhb_nxt;
                }
            }
            prim::s_barrier();

            // kh = 1: waves 4..7 spill dh_reg -> h_khalf_p (0.0%-BC plain); IDLE waves 0..3 load A*Gamma -> mat1!
            if ((wk >> 1) == 1) {
                const int k_tile_in_h = (wk & 1) * 2;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    vec4_bf16 b0, b1, b2, b3;
                    detail::mmac_2x_f32x4_to_contig_bf16x4(dh_reg[ks][0], dh_reg[ks][1], r, g, b0, b1);
                    detail::mmac_2x_f32x4_to_contig_bf16x4(dh_reg[ks][2], dh_reg[ks][3], r, g, b2, b3);
                    store_plain16x32_0bc<false>(&lds.work.h_khalf_p[k_tile_in_h + ks][wv * 2 + 0][0], b0, b1, lane);
                    store_plain16x32_0bc<false>(&lds.work.h_khalf_p[k_tile_in_h + ks][wv * 2 + 1][0], b2, b3, lane);
                }
            } else {
                // Waves 0..3 (tid < 256): load A*Gamma -> mat1 (swiz32) in parallel for free!
                const int tid_m = no_licm_i32(tid);
                const int mr = tid_m >> 3;
                const int c4 = tid_m & 7;
                const int mc0 = c4 << 2;
                vec4_bf16 agb{0u, 0u, 0u, 0u};
                if (mr >= mc0 && mr < valid_rows) {
                    const std::uint16_t* a_ptr_loc = BWD_KARG(dev_args, BwdCoreArgs, a_ptr) + (tok0 * static_cast<std::int64_t>(nvh) + hv) * 32LL;
                    const vec2_uint au = global_load_v2u(a_ptr_loc + static_cast<std::uint32_t>(mr * nvh * 32 + mc0));
                    vec4_bf16 av{};
                    __builtin_memcpy(&av, &au, 8u);
                    const vec4_fp32 af = detail::unpack_bf16x4_f32(av);
                    vec4_fp32 gc4{};
                    __builtin_memcpy(&gc4, &lds.ctrl.g_l2[mc0], 16u);
                    const float gr = lds.ctrl.g_l2[mr];
                    vec4_fp32 agf{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float v = af[j] * prim::fast_exp2f(gr - gc4[j]);
                        agf[j] = (mr >= mc0 + j) ? v : 0.0F;
                    }
                    agb = detail::pack_f32x4_bf16(agf);
                }
                __builtin_memcpy(&lds.mat1[mr >> 4][bwd_swiz32_elem_blk4(mr & 15, c4)], &agb, 8u);
            }
            prim::wait_vmcnt<0>();
            prim::wait_lgkmcnt<0, true>();
#if defined(__gfx938__)
            if (mls_ok) {
                const Bf16x8 kt0 = bwd_read_mls_a_gfx938(lds.buf_a.mls[2], tr);
                const Bf16x8 dhb0 = prim::ds_read_m32x16_bf16(&lds.work.h_khalf_p[0][tc][lane * 8]);
                const Bf16x8 dhb1 = prim::ds_read_m32x16_bf16(&lds.work.h_khalf_p[1][tc][lane * 8]);
                const Bf16x8 kt1 = bwd_read_mls_a_gfx938(lds.buf_a.mls[3], tr);
                const Bf16x8 dhb2 = prim::ds_read_m32x16_bf16(&lds.work.h_khalf_p[2][tc][lane * 8]);
                const Bf16x8 dhb3 = prim::ds_read_m32x16_bf16(&lds.work.h_khalf_p[3][tc][lane * 8]);
                prim::wait_lgkmcnt<4>();
                dyh0 = detail::mmac_bf16(kt0.b16x4[0], dhb0.b16x4[0], dyh0);
                dyh1 = detail::mmac_bf16(kt0.b16x4[0], dhb0.b16x4[1], dyh1);
                prim::wait_lgkmcnt<3>();
                dyh0 = detail::mmac_bf16(kt0.b16x4[1], dhb1.b16x4[0], dyh0);
                dyh1 = detail::mmac_bf16(kt0.b16x4[1], dhb1.b16x4[1], dyh1);
                prim::wait_lgkmcnt<1>();
                dyh0 = detail::mmac_bf16(kt1.b16x4[0], dhb2.b16x4[0], dyh0);
                dyh1 = detail::mmac_bf16(kt1.b16x4[0], dhb2.b16x4[1], dyh1);
                prim::wait_lgkmcnt<0>();
                dyh0 = detail::mmac_bf16(kt1.b16x4[1], dhb3.b16x4[0], dyh0);
                dyh1 = detail::mmac_bf16(kt1.b16x4[1], dhb3.b16x4[1], dyh1);
            } else
#endif
            {
                vec4_bf16 ka_cur{};
                __builtin_memcpy(&ka_cur, &lds.buf_a.s16[tr][2][off16_0], 8u);
                Bf16x8 dhb_cur = prim::ds_read_m32x16_bf16(&lds.work.h_khalf_p[0][tc][lane * 8]);
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    vec4_bf16 ka_nxt{};
                    Bf16x8 dhb_nxt{};
                    if (kt + 1 < 4) {
                        const int kb_n = 4 + kt + 1;
                        __builtin_memcpy(&ka_nxt, &lds.buf_a.s16[tr][kb_n >> 1][(kb_n & 1) ? off16_1 : off16_0], 8u);
                        dhb_nxt = prim::ds_read_m32x16_bf16(&lds.work.h_khalf_p[kt + 1][tc][lane * 8]);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    dyh0 = detail::mmac_bf16(ka_cur, dhb_cur.b16x4[0], dyh0);
                    dyh1 = detail::mmac_bf16(ka_cur, dhb_cur.b16x4[1], dyh1);
                    ka_cur = ka_nxt;
                    dhb_cur = dhb_nxt;
                }
            }
            prim::s_barrier();
        } else {
#pragma unroll 1
            for (int kh = 0; kh < 2; ++kh) {
                if ((wk >> 1) == kh) {
                    const int k_tile_in_h = (wk & 1) * 2;
                    const int v_c4 = wv * 16 + g;
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        vec4_bf16 b0, b1, b2, b3;
                        detail::mmac_2x_f32x4_to_contig_bf16x4(dh_reg[ks][0], dh_reg[ks][1], r, g, b0, b1);
                        detail::mmac_2x_f32x4_to_contig_bf16x4(dh_reg[ks][2], dh_reg[ks][3], r, g, b2, b3);
                        std::uint16_t* ht = &lds.work.h_khalf[k_tile_in_h + ks][0];
                        __builtin_memcpy(ht + bwd_swiz128_elem_blk4(r, v_c4 + 0), &b0, 8u);
                        __builtin_memcpy(ht + bwd_swiz128_elem_blk4(r, v_c4 + 4), &b1, 8u);
                        __builtin_memcpy(ht + bwd_swiz128_elem_blk4(r, v_c4 + 8), &b2, 8u);
                        __builtin_memcpy(ht + bwd_swiz128_elem_blk4(r, v_c4 + 12), &b3, 8u);
                    }
                }
                prim::wait_lgkmcnt<0, true>();
                {
                    const int kb0 = kh * 4;
                    vec4_bf16 ka_cur{};
                    __builtin_memcpy(&ka_cur, &lds.buf_a.s16[tr][kb0 >> 1][off16_0], 8u);
                    Bf16x8 dhb_cur = bwd_read_m32x16_swiz128(lds.work.h_khalf[0], tc, lane);
#pragma unroll
                    for (int kt = 0; kt < 4; ++kt) {
                        vec4_bf16 ka_nxt{};
                        Bf16x8 dhb_nxt{};
                        if (kt + 1 < 4) {
                            const int kb_n = kb0 + kt + 1;
                            __builtin_memcpy(&ka_nxt, &lds.buf_a.s16[tr][kb_n >> 1][(kb_n & 1) ? off16_1 : off16_0], 8u);
                            dhb_nxt = bwd_read_m32x16_swiz128(lds.work.h_khalf[kt + 1], tc, lane);
                            prim::wait_lgkmcnt<2>();
                        } else {
                            prim::wait_lgkmcnt<0>();
                        }
                        dyh0 = detail::mmac_bf16(ka_cur, dhb_cur.b16x4[0], dyh0);
                        dyh1 = detail::mmac_bf16(ka_cur, dhb_cur.b16x4[1], dyh1);
                        ka_cur = ka_nxt;
                        dhb_cur = dhb_nxt;
                    }
                }
                prim::s_barrier();
            }
        }
        const float del_r = lds.ctrl.delta[row];
        const vec2_fp32 del2{del_r, del_r};
        const vec4_fp32 dyh0_c = detail::pk_mul4_s(detail::mmac_to_contig_f32x4(dyh0, r, g), del2);
        const vec4_fp32 dyh1_c = detail::pk_mul4_s(detail::mmac_to_contig_f32x4(dyh1, r, g), del2);
        const vec4_fp32 yr0 = detail::unpack_bf16x4_f32(y_reg0);
        const vec4_fp32 yr1 = detail::unpack_bf16x4_f32(y_reg1);
        float dyh_y_dot = 0.0F;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dyh_y_dot = fmaf(dyh0_c[j], yr0[j], dyh_y_dot);
            dyh_y_dot = fmaf(dyh1_c[j], yr1[j], dyh_y_dot);
        }
        dyh_y_dot += prim::shfl_swap_f32<16>(dyh_y_dot);
        dyh_y_dot += prim::shfl_xor_f32(dyh_y_dot, 32);
        if (no_licm_i32(g) == 0) lds.dyh_y_w[tc][row] = dyh_y_dot;

        store_plain16x32_0bc<false>(&lds.buf_a.s16[tr][tc][0], do_reg0, do_reg1, lane);
        // Coalesced 8B load of S_qk -> mat0 (swiz32, transposed on read!)
        {
            const int tid_m = no_licm_i32(tid);
            if (tid_m < 256) {
                const int mr = tid_m >> 3;
                const int c4 = tid_m & 7;
                const int mc0 = c4 << 2;
                vec4_bf16 sb{0u, 0u, 0u, 0u};
                if (mr >= mc0 && mr < valid_rows) {
                    const std::uint16_t* sqk_chunk = BWD_KARG(dev_args, BwdCoreArgs, s_qk_ptr) + (c_glob * static_cast<std::int64_t>(nqh) + hq) * 1024LL;
                    const vec2_uint su = global_load_v2u(sqk_chunk + static_cast<std::uint32_t>(mr * 32 + mc0));
                    vec4_bf16 sv{};
                    __builtin_memcpy(&sv, &su, 8u);
                    const vec4_fp32 sf = detail::unpack_bf16x4_f32(sv);
                    vec4_fp32 gc4{};
                    __builtin_memcpy(&gc4, &lds.ctrl.g_l2[mc0], 16u);
                    const float gr = lds.ctrl.g_l2[mr];
                    vec4_fp32 sbf{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float v = sf[j] * prim::fast_exp2f(gr - gc4[j]);
                        sbf[j] = (mr >= mc0 + j) ? v : 0.0F;
                    }
                    sb = detail::pack_f32x4_bf16(sbf);
                }
                __builtin_memcpy(&lds.mat0[mr >> 4][bwd_swiz32_elem_blk4(mr & 15, c4)], &sb, 8u);
            }
        }
        prim::wait_vmcnt<0>();
        prim::wait_lgkmcnt<0, true>();

        vec4_fp32 dyo0{}, dyo1{};
        matmul_32x32T_32x128_8wave_swiz32_plain(lds.mat0, lds.buf_a.s16, tr, tc, lane, r, g, dyo0, dyo1);
        const vec4_bf16 dy0_b = detail::pack_f32x4_bf16(detail::pk_add4(dyh0_c, dyo0));
        const vec4_bf16 dy1_b = detail::pack_f32x4_bf16(detail::pk_add4(dyh1_c, dyo1));
        prim::s_barrier();

        // ====================================================================
        // Step 3: U_bwd = (A*Gamma)^T @ dY (reuses mat1 — ZERO A reload!),
        //         dV = diag(beta)*U_bwd, dbeta = <U_bwd, R> (R load overlaps U_bwd!)
        // ====================================================================
        store_plain16x32_0bc<false>(&lds.work.pair.b0.s16[tr][tc][0], dy0_b, dy1_b, lane);
        vec2_uint r_ld0{0u, 0u}, r_ld1{0u, 0u};
        if constexpr (PrecompWY) {
            const int rm_r = lane >> 2;
            const int gd_r = lane & 3;
            const int row_mr = tr * 16 + rm_r;
            if (row_mr < valid_rows) {
                const std::uint16_t* r_ptr_c =
                    BWD_KARG(dev_args, BwdCoreArgs, dq_dst_ptr) + v_chunk_off +
                    static_cast<std::uint32_t>(row_mr * v_stride + tc * 32 + gd_r * 4);
                r_ld0 = global_load_v2u(r_ptr_c);
                r_ld1 = global_load_v2u(r_ptr_c + 16);
            }
        }
        prim::wait_lgkmcnt<0, true>();

        vec4_fp32 ub0{}, ub1{};
        matmul_32x32T_32x128_8wave_swiz32_plain(lds.mat1, lds.work.pair.b0.s16, tr, tc, lane, r, g, ub0, ub1);
        if constexpr (PrecompWY) {
            prim::wait_vmcnt<0>();
            const int inv_src = (r << 2) | g;
            const vec2_uint ru0{bpermute_u32(r_ld0[0], inv_src), bpermute_u32(r_ld0[1], inv_src)};
            const vec2_uint ru1{bpermute_u32(r_ld1[0], inv_src), bpermute_u32(r_ld1[1], inv_src)};
            __builtin_memcpy(&r_reg0, &ru0, 8u);
            __builtin_memcpy(&r_reg1, &ru1, 8u);
        }
        const vec4_fp32 rr0 = detail::unpack_bf16x4_f32(r_reg0);
        const vec4_fp32 rr1 = detail::unpack_bf16x4_f32(r_reg1);
        float db_dot = 0.0F;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            db_dot = fmaf(ub0[j], rr0[j], db_dot);
            db_dot = fmaf(ub1[j], rr1[j], db_dot);
        }
        db_dot += prim::shfl_swap_f32<16>(db_dot);
        db_dot += prim::shfl_xor_f32(db_dot, 32);
        if (no_licm_i32(g) == 0) lds.dqk_or_db_w[tc][row] = db_dot;

        const float beta_r = lds.ctrl.beta[row];
        const vec2_fp32 beta2{beta_r, beta_r};
        const vec4_bf16 dv_reg0 = detail::pack_f32x4_bf16(detail::pk_mul4_s(ub0, beta2));
        const vec4_bf16 dv_reg1 = detail::pack_f32x4_bf16(detail::pk_mul4_s(ub1, beta2));
        if constexpr (PrecompWY) {
            store_bf16_16x32_coalesced_8b(
                BWD_KARG(dev_args, BwdCoreArgs, dv_ptr) + v_chunk_off,
                v_stride, valid_rows, tr, tc, lane, dv_reg0, dv_reg1);
        } else if (row_valid) {
            std::uint16_t* dv_row = BWD_KARG(dev_args, BwdCoreArgs, dv_ptr) + v_chunk_off + row_v_off;
            store_bf16_row_pair_8b(dv_row, dv_reg0, dv_reg1, g);
        }
        prim::s_barrier();

        if (no_licm_i32(wave) == 0 && lane < valid_rows) {
            const float db_sum =
                (lds.dqk_or_db_w[0][lane] + lds.dqk_or_db_w[1][lane]) +
                (lds.dqk_or_db_w[2][lane] + lds.dqk_or_db_w[3][lane]);
            global_store_f32(
                BWD_KARG(dev_args, BwdCoreArgs, dbeta_ptr) + tok0 * static_cast<std::int64_t>(nvh) + hv +
                static_cast<std::uint32_t>(lane * nvh),
                db_sum);
        }
        // Stage do_reg (buf_a.s16), dv_reg (pair.b0.s16), y_reg (pair.b1.s16) in 0.0%-BC swiz16x32 for Step 4!
        __builtin_memcpy(&lds.buf_a.s16[tr][tc][off16_0], &do_reg0, 8u);
        __builtin_memcpy(&lds.buf_a.s16[tr][tc][off16_1], &do_reg1, 8u);
        __builtin_memcpy(&lds.work.pair.b0.s16[tr][tc][off16_0], &dv_reg0, 8u);
        __builtin_memcpy(&lds.work.pair.b0.s16[tr][tc][off16_1], &dv_reg1, 8u);
        __builtin_memcpy(&lds.work.pair.b1.s16[tr][tc][off16_0], &y_reg0, 8u);
        __builtin_memcpy(&lds.work.pair.b1.s16[tr][tc][off16_1], &y_reg1, 8u);
        prim::wait_lgkmcnt<0, true>();

        // ====================================================================
        // Step 4: Parallel dS_qk (waves 0..3 -> mat0) & dS_kk (waves 4..7 -> mat1) [0.0%-BC swiz16x32!]
        // ====================================================================
        {
            const int is_kk = prim::readfirstlane(wave >> 2);
            const int wt = prim::readfirstlane(wave & 3);
            const int tr_m = prim::readfirstlane(wt >> 1);
            const int tc_m = prim::readfirstlane(wt & 1);
            const int r_s4 = no_licm_i32(r);
            const int g_s4 = no_licm_i32(g);
            const int ii = tr_m * 16 + r_s4;
            const int jj0 = tc_m * 16 + g_s4 * 4;
            vec2_uint su_pf{0u, 0u};
            if (tr_m >= tc_m && ii < valid_rows && ii > jj0) {
                const std::uint16_t* s_chunk =
                    ((is_kk == 0) ? BWD_KARG(dev_args, BwdCoreArgs, s_qk_ptr)
                                  : BWD_KARG(dev_args, BwdCoreArgs, s_kk_ptr)) +
                    (c_glob * static_cast<std::int64_t>(nqh) + hq) * 1024LL;
                su_pf = global_load_v2u(s_chunk + static_cast<std::uint32_t>(ii * 32 + jj0));
            }
            vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
            if (tr_m >= tc_m) {
                const auto& a_tile = (is_kk == 0) ? lds.buf_a.s16[tr_m] : lds.work.pair.b0.s16[tr_m];
                const auto& b_tile = lds.work.pair.b1.s16[tc_m];
                vec4_bf16 af_cur{}, bf_cur{};
                __builtin_memcpy(&af_cur, &a_tile[0][off16_0], 8u);
                __builtin_memcpy(&bf_cur, &b_tile[0][off16_0], 8u);
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    vec4_bf16 af_nxt{}, bf_nxt{};
                    if (kt + 1 < 8) {
                        const int vb = (kt + 1) >> 1;
                        const unsigned off_n = ((kt + 1) & 1) ? off16_1 : off16_0;
                        __builtin_memcpy(&af_nxt, &a_tile[vb][off_n], 8u);
                        __builtin_memcpy(&bf_nxt, &b_tile[vb][off_n], 8u);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    acc = detail::mmac_bf16(af_cur, bf_cur, acc);
                    af_cur = af_nxt;
                    bf_cur = bf_nxt;
                }
            }
            const vec4_fp32 acc_c = detail::mmac_to_contig_f32x4(acc, r, g);
            const float gi = (ii < valid_rows) ? lds.ctrl.g_l2[ii] : 0.0F;
            vec4_bf16 out_b{0u, 0u, 0u, 0u};
            float m_val[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            prim::wait_vmcnt<0>();
            if (tr_m >= tc_m && ii < valid_rows) {
                vec4_bf16 s_vec{0u, 0u, 0u, 0u};
                if (ii > jj0) {
                    __builtin_memcpy(&s_vec, &su_pf, 8u);
                }
                const vec4_fp32 s_f = detail::unpack_bf16x4_f32(s_vec);
                vec4_fp32 gj4{};
                __builtin_memcpy(&gj4, &lds.ctrl.g_l2[jj0], 16u);
                const vec4_fp32 signed_acc = (is_kk == 0)
                    ? acc_c
                    : vec4_fp32{-acc_c[0], -acc_c[1], -acc_c[2], -acc_c[3]};
                vec4_fp32 out_f{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int jj = jj0 + j;
                    const bool gt = (ii > jj);
                    const bool keep = (is_kk == 0) ? (ii >= jj) : gt;
                    const float v = signed_acc[j] * prim::fast_exp2f(gi - gj4[j]);
                    out_f[j] = keep ? v : 0.0F;
                    m_val[j] = gt ? (v * s_f[j]) : 0.0F;
                }
                out_b = detail::pack_f32x4_bf16(out_f);
            }
            const unsigned mat_off = bwd_swiz32_elem_blk4(r_s4, tc_m * 4 + g_s4);
            if (is_kk == 0) {
                __builtin_memcpy(&lds.mat0[tr_m][mat_off], &out_b, 8u);
            } else {
                __builtin_memcpy(&lds.mat1[tr_m][mat_off], &out_b, 8u);
            }
            float rsum = (m_val[0] + m_val[1]) + (m_val[2] + m_val[3]);
            rsum += prim::shfl_swap_f32<16>(rsum);
            rsum += prim::shfl_xor_f32(rsum, 32);
            if (g == 0) lds.m_dot_row[is_kk * 2 + tc_m][ii] = rsum;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float csum = dpp_row_sum_16_to_r0(m_val[j]);
                if (r == 0) lds.m_dot_col[is_kk * 2 + tr_m][jj0 + j] = csum;
            }
        }
        prim::wait_lgkmcnt<0, true>();

        // ====================================================================
        // Step 5a: dK_h = diag(delta) * (Y @ dH_end^T) [0.0%-BC swiz16x32]
        //          Overlaps H_c (vh=0) prefetch behind Step 5a vh=1 MMACs!
        // ====================================================================
        __builtin_memcpy(&lds.buf_a.s16[tr][tc][off16_0], &y_reg0, 8u);
        __builtin_memcpy(&lds.buf_a.s16[tr][tc][off16_1], &y_reg1, 8u);
        vec4_fp32 dkh0{0.0F, 0.0F, 0.0F, 0.0F}, dkh1{0.0F, 0.0F, 0.0F, 0.0F};
        const std::uint16_t* h_chunk =
            BWD_KARG(dev_args, BwdCoreArgs, h_ckpt_ptr) + (c_glob * static_cast<std::int64_t>(nvh) + hv) * 16384LL;
        const int r_v = lane >> 2;
        const int c8_v = lane & 3;
        constexpr bool kUseHcMls938 = prim::kIsGfx938Native && PrecompWY;
        vec4_uint pf0{0u, 0u, 0u, 0u}, pf1{0u, 0u, 0u, 0u};
#pragma unroll 1
        for (int vh = 0; vh < 2; ++vh) {
            if (vh == 1) prim::s_barrier();
            if (wv == vh) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    vec4_bf16 b0, b1, b2, b3;
                    detail::mmac_2x_f32x4_to_contig_bf16x4(dh_reg[ks][0], dh_reg[ks][1], r, g, b0, b1);
                    detail::mmac_2x_f32x4_to_contig_bf16x4(dh_reg[ks][2], dh_reg[ks][3], r, g, b2, b3);
                    __builtin_memcpy(&lds.work.h_vhalf[wk * 2 + ks][0][off16_0], &b0, 8u);
                    __builtin_memcpy(&lds.work.h_vhalf[wk * 2 + ks][0][off16_1], &b1, 8u);
                    __builtin_memcpy(&lds.work.h_vhalf[wk * 2 + ks][1][off16_0], &b2, 8u);
                    __builtin_memcpy(&lds.work.h_vhalf[wk * 2 + ks][1][off16_1], &b3, 8u);
                }
            }
            if constexpr (!kUseHcMls938) {
                if (vh == 1) {
                    // Prefetch Step 5b H_c (vh=0, 16 KiB) behind Step 5a vh=1 MMACs!
                    const std::uint16_t* src0 = h_chunk + static_cast<std::uint32_t>((wave * 16 + r_v) * 128 + c8_v * 8);
                    pf0 = global_load_v4u(src0);
                    pf1 = global_load_v4u(src0 + 32);
                }
            }
            prim::wait_lgkmcnt<0, true>();
#pragma unroll
            for (int vt = 0; vt < 4; ++vt) {
                const unsigned off_c = (vt & 1) ? off16_1 : off16_0;
                vec4_bf16 ay{}, b0{}, b1{};
                __builtin_memcpy(&ay, &lds.buf_a.s16[tr][vh * 2 + (vt >> 1)][off_c], 8u);
                __builtin_memcpy(&b0, &lds.work.h_vhalf[tc * 2 + 0][vt >> 1][off_c], 8u);
                __builtin_memcpy(&b1, &lds.work.h_vhalf[tc * 2 + 1][vt >> 1][off_c], 8u);
                prim::wait_lgkmcnt<1>();
                dkh0 = detail::mmac_bf16(ay, b0, dkh0);
                prim::wait_lgkmcnt<0>();
                dkh1 = detail::mmac_bf16(ay, b1, dkh1);
            }
        }
        vec4_fp32 dkh0_c = detail::pk_mul4_s(detail::mmac_to_contig_f32x4(dkh0, r, g), del2);
        vec4_fp32 dkh1_c = detail::pk_mul4_s(detail::mmac_to_contig_f32x4(dkh1, r, g), del2);

        // ====================================================================
        // Step 5b: dQ_state, dK_w, and (PrecompWY) anchor = <dH_end, H_c>
        //          gfx938: double-buffered [128,32] H_c MLS (vb=0..3) + overlaps Step 6 Q MLS!
        // ====================================================================
        vec4_fp32 dqs0{0.0F, 0.0F, 0.0F, 0.0F}, dqs1{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 dkw0{0.0F, 0.0F, 0.0F, 0.0F}, dkw1{0.0F, 0.0F, 0.0F, 0.0F};
        {
            float anchor_acc_5b = 0.0F;
#if defined(__gfx938__)
            if constexpr (kUseHcMls938) {
                // On gfx938 PrecompWY=true, bwd_prepare_h_ht_mls938_kernel stores H_ckpt
                // in V-major H^T [128_V, 128_K] layout! Each vb=0..3 tile is 32 contiguous
                // rows x 128 K-cols (100% HBM cache-line utilization, 0% LDSBC!).
                auto step5b_vb_compute = [&](const std::uint16_t (&h_buf)[4][1024], int slot, int vh_idx, int vs_half) {
                    const Bf16x8 h0 = bwd_ds_read_matrix_format_bf16_gfx938<0>(h_buf[tc]);
                    const Bf16x8 h1 = bwd_ds_read_matrix_format_bf16_gfx938<1024>(h_buf[tc]);
                    vec4_bf16 ado0{}, ado1{}, adv0{}, adv1{};
                    __builtin_memcpy(&ado0, &lds.buf_a.s16[tr][slot][off16_0], 8u);
                    __builtin_memcpy(&adv0, &lds.buf_a.s16[tr][2 + slot][off16_0], 8u);
                    __builtin_memcpy(&ado1, &lds.buf_a.s16[tr][slot][off16_1], 8u);
                    __builtin_memcpy(&adv1, &lds.buf_a.s16[tr][2 + slot][off16_1], 8u);
                    prim::wait_lgkmcnt<2>();
                    dqs0 = detail::mmac_bf16(ado0, h0.b16x4[0], dqs0);
                    dqs1 = detail::mmac_bf16(ado0, h0.b16x4[1], dqs1);
                    dkw0 = detail::mmac_bf16(adv0, h0.b16x4[0], dkw0);
                    dkw1 = detail::mmac_bf16(adv0, h0.b16x4[1], dkw1);
                    prim::wait_lgkmcnt<0>();
                    dqs0 = detail::mmac_bf16(ado1, h1.b16x4[0], dqs0);
                    dqs1 = detail::mmac_bf16(ado1, h1.b16x4[1], dqs1);
                    dkw0 = detail::mmac_bf16(adv1, h1.b16x4[0], dkw0);
                    dkw1 = detail::mmac_bf16(adv1, h1.b16x4[1], dkw1);
                    if (wv == vh_idx) {
                        const Bf16x8 a0 = bwd_ds_read_matrix_format_bf16_gfx938<0>(h_buf[wk]);
                        const Bf16x8 a1 = bwd_ds_read_matrix_format_bf16_gfx938<1024>(h_buf[wk]);
                        prim::wait_lgkmcnt<1>();
                        const vec4_fp32 f00 = detail::unpack_bf16x4_f32(a0.b16x4[0]);
                        const vec4_fp32 f10 = detail::unpack_bf16x4_f32(a0.b16x4[1]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            anchor_acc_5b = fmaf(dh_reg[0][vs_half * 2 + 0][j], f00[j], anchor_acc_5b);
                            anchor_acc_5b = fmaf(dh_reg[1][vs_half * 2 + 0][j], f10[j], anchor_acc_5b);
                        }
                        prim::wait_lgkmcnt<0>();
                        const vec4_fp32 f01 = detail::unpack_bf16x4_f32(a1.b16x4[0]);
                        const vec4_fp32 f11 = detail::unpack_bf16x4_f32(a1.b16x4[1]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            anchor_acc_5b = fmaf(dh_reg[0][vs_half * 2 + 1][j], f01[j], anchor_acc_5b);
                            anchor_acc_5b = fmaf(dh_reg[1][vs_half * 2 + 1][j], f11[j], anchor_acc_5b);
                        }
                    }
                };

                // Prologue: issue H^T vb=0 (V=0..31 -> pair.b0.mls) + stage do/dv (V=0..63 -> buf_a.s16)
                prim::s_barrier();
                if (wave < 4) {
                    prim::publish_32x32_bf16_t_gfx938(
                        lds.work.pair.b0.mls[wave], h_chunk + 0 * 128 + wave * 32, 128);
                }
                if ((tc >> 1) == 0) {
                    const int slot = tc & 1;
                    __builtin_memcpy(&lds.buf_a.s16[tr][slot][off16_0], &do_reg0, 8u);
                    __builtin_memcpy(&lds.buf_a.s16[tr][slot][off16_1], &do_reg1, 8u);
                    __builtin_memcpy(&lds.buf_a.s16[tr][2 + slot][off16_0], &dv_reg0, 8u);
                    __builtin_memcpy(&lds.buf_a.s16[tr][2 + slot][off16_1], &dv_reg1, 8u);
                }
                prim::wait_vmcnt<0>();
                prim::wait_lgkmcnt<0, true>();

                // vb = 0: compute on b0 while waves 4..7 DMA vb=1 -> b1!
                if (wave >= 4) {
                    prim::publish_32x32_bf16_t_gfx938(
                        lds.work.pair.b1.mls[wave - 4], h_chunk + 32 * 128 + (wave - 4) * 32, 128);
                }
                step5b_vb_compute(lds.work.pair.b0.mls, 0, 0, 0);
                prim::wait_vmcnt<0>();
                prim::s_barrier();

                // vb = 1: compute on b1 while waves 0..3 DMA vb=2 -> b0!
                if (wave < 4) {
                    prim::publish_32x32_bf16_t_gfx938(
                        lds.work.pair.b0.mls[wave], h_chunk + 64 * 128 + wave * 32, 128);
                }
                step5b_vb_compute(lds.work.pair.b1.mls, 1, 0, 1);
                prim::s_barrier();
                if ((tc >> 1) == 1) {
                    const int slot = tc & 1;
                    __builtin_memcpy(&lds.buf_a.s16[tr][slot][off16_0], &do_reg0, 8u);
                    __builtin_memcpy(&lds.buf_a.s16[tr][slot][off16_1], &do_reg1, 8u);
                    __builtin_memcpy(&lds.buf_a.s16[tr][2 + slot][off16_0], &dv_reg0, 8u);
                    __builtin_memcpy(&lds.buf_a.s16[tr][2 + slot][off16_1], &dv_reg1, 8u);
                }
                prim::wait_vmcnt<0>();
                prim::wait_lgkmcnt<0, true>();

                // vb = 2: compute on b0 while waves 4..7 DMA vb=3 -> b1!
                if (wave >= 4) {
                    prim::publish_32x32_bf16_t_gfx938(
                        lds.work.pair.b1.mls[wave - 4], h_chunk + 96 * 128 + (wave - 4) * 32, 128);
                }
                step5b_vb_compute(lds.work.pair.b0.mls, 0, 1, 0);
                prim::wait_vmcnt<0>();
                prim::s_barrier();

                // vb = 3: compute on b1 while waves 0..3 DMA Step 6 Q -> b0 (if mls_ok)!
                if (mls_ok && wave < 4) {
                    const std::uint16_t* q_base_pf = BWD_KARG(dev_args, BwdCoreArgs, q_ptr) + qk_chunk_off;
                    prim::publish_32x32_bf16_t_gfx938(lds.work.pair.b0.mls[wave], q_base_pf + wave * 32, qk_stride);
                }
                step5b_vb_compute(lds.work.pair.b1.mls, 1, 1, 1);
            } else
#endif
            {
#pragma unroll 1
                for (int vh = 0; vh < 2; ++vh) {
                    prim::s_barrier();
                    prim::wait_vmcnt<0>();
                    swiz16x32_store_16b(&lds.work.h_vhalf[wave][0][0], r_v, c8_v, pf0);
                    swiz16x32_store_16b(&lds.work.h_vhalf[wave][1][0], r_v, c8_v, pf1);
                    if ((tc >> 1) == vh) {
                        const int slot = tc & 1;
                        __builtin_memcpy(&lds.buf_a.s16[tr][slot][off16_0], &do_reg0, 8u);
                        __builtin_memcpy(&lds.buf_a.s16[tr][slot][off16_1], &do_reg1, 8u);
                        __builtin_memcpy(&lds.buf_a.s16[tr][2 + slot][off16_0], &dv_reg0, 8u);
                        __builtin_memcpy(&lds.buf_a.s16[tr][2 + slot][off16_1], &dv_reg1, 8u);
                    }
                    prim::wait_lgkmcnt<0, true>();

                    // Prefetch next 16 KiB HBM load behind this iteration's 16 MMACs + anchor!
                    if (vh == 0) {
                        const std::uint16_t* src1 = h_chunk + static_cast<std::uint32_t>((wave * 16 + r_v) * 128 + 64 + c8_v * 8);
                        pf0 = global_load_v4u(src1);
                        pf1 = global_load_v4u(src1 + 32);
                    } else {
                        const int row_qk = tr * 16 + r_v;
                        pf0 = vec4_uint{0u, 0u, 0u, 0u};
                        pf1 = vec4_uint{0u, 0u, 0u, 0u};
                        if (row_qk < valid_rows) {
                            const std::uint32_t qk_l_off = static_cast<std::uint32_t>(row_qk * qk_stride + tc * 32 + c8_v * 8);
                            pf0 = global_load_v4u(BWD_KARG(dev_args, BwdCoreArgs, q_ptr) + qk_chunk_off + qk_l_off);
                            pf1 = global_load_v4u(BWD_KARG(dev_args, BwdCoreArgs, k_ptr) + qk_chunk_off + qk_l_off);
                        }
                    }

                    vec4_bf16 b0_c{}, b1_c{}, ado_c{}, adv_c{};
                    __builtin_memcpy(&b0_c, &lds.work.h_vhalf[tc * 2 + 0][0][off16_0], 8u);
                    __builtin_memcpy(&ado_c, &lds.buf_a.s16[tr][0][off16_0], 8u);
                    __builtin_memcpy(&b1_c, &lds.work.h_vhalf[tc * 2 + 1][0][off16_0], 8u);
                    __builtin_memcpy(&adv_c, &lds.buf_a.s16[tr][2][off16_0], 8u);
#pragma unroll
                    for (int vt = 0; vt < 4; ++vt) {
                        vec4_bf16 b0_n{}, b1_n{}, ado_n{}, adv_n{};
                        if (vt + 1 < 4) {
                            const int vt1 = vt + 1;
                            const unsigned off_n = (vt1 & 1) ? off16_1 : off16_0;
                            __builtin_memcpy(&b0_n, &lds.work.h_vhalf[tc * 2 + 0][vt1 >> 1][off_n], 8u);
                            __builtin_memcpy(&ado_n, &lds.buf_a.s16[tr][vt1 >> 1][off_n], 8u);
                            __builtin_memcpy(&b1_n, &lds.work.h_vhalf[tc * 2 + 1][vt1 >> 1][off_n], 8u);
                            __builtin_memcpy(&adv_n, &lds.buf_a.s16[tr][2 + (vt1 >> 1)][off_n], 8u);
                            prim::wait_lgkmcnt<4>();
                        } else {
                            prim::wait_lgkmcnt<0>();
                        }
                        dqs0 = detail::mmac_bf16(ado_c, b0_c, dqs0);
                        dqs1 = detail::mmac_bf16(ado_c, b1_c, dqs1);
                        dkw0 = detail::mmac_bf16(adv_c, b0_c, dkw0);
                        dkw1 = detail::mmac_bf16(adv_c, b1_c, dkw1);
                        b0_c = b0_n; b1_c = b1_n; ado_c = ado_n; adv_c = adv_n;
                    }

                    if constexpr (PrecompWY) {
                        if (wv == vh) {
#pragma unroll
                            for (int ks = 0; ks < 2; ++ks) {
                                vec4_bf16 hcv00{}, hcv01{}, hcv10{}, hcv11{};
                                __builtin_memcpy(&hcv00, &lds.work.h_vhalf[wk * 2 + ks][0][off16_0], 8u);
                                __builtin_memcpy(&hcv01, &lds.work.h_vhalf[wk * 2 + ks][0][off16_1], 8u);
                                __builtin_memcpy(&hcv10, &lds.work.h_vhalf[wk * 2 + ks][1][off16_0], 8u);
                                __builtin_memcpy(&hcv11, &lds.work.h_vhalf[wk * 2 + ks][1][off16_1], 8u);
                                prim::wait_lgkmcnt<0>();
#pragma unroll
                                for (int vp = 0; vp < 2; ++vp) {
                                    const vec4_bf16 hcv0 = (vp == 0) ? hcv00 : hcv10;
                                    const vec4_bf16 hcv1 = (vp == 0) ? hcv01 : hcv11;
                                    const std::uint32_t u0 = static_cast<std::uint32_t>(hcv0[0]) | (static_cast<std::uint32_t>(hcv1[0]) << 16);
                                    const std::uint32_t u1 = static_cast<std::uint32_t>(hcv0[1]) | (static_cast<std::uint32_t>(hcv1[1]) << 16);
                                    const std::uint32_t u2 = static_cast<std::uint32_t>(hcv0[2]) | (static_cast<std::uint32_t>(hcv1[2]) << 16);
                                    const std::uint32_t u3 = static_cast<std::uint32_t>(hcv0[3]) | (static_cast<std::uint32_t>(hcv1[3]) << 16);
                                    std::uint32_t q0, q1, q2, q3;
                                    detail::jump_to_contig_u32x4(u0, u1, u2, u3, r, g, q0, q1, q2, q3);
                                    const int vs0 = vp * 2;
                                    anchor_acc_5b = fmaf(dh_reg[ks][vs0][0], __uint_as_float(q0 << 16), anchor_acc_5b);
                                    anchor_acc_5b = fmaf(dh_reg[ks][vs0][1], __uint_as_float(q1 << 16), anchor_acc_5b);
                                    anchor_acc_5b = fmaf(dh_reg[ks][vs0][2], __uint_as_float(q2 << 16), anchor_acc_5b);
                                    anchor_acc_5b = fmaf(dh_reg[ks][vs0][3], __uint_as_float(q3 << 16), anchor_acc_5b);
                                    anchor_acc_5b = fmaf(dh_reg[ks][vs0 + 1][0], __uint_as_float(q0 & 0xFFFF0000u), anchor_acc_5b);
                                    anchor_acc_5b = fmaf(dh_reg[ks][vs0 + 1][1], __uint_as_float(q1 & 0xFFFF0000u), anchor_acc_5b);
                                    anchor_acc_5b = fmaf(dh_reg[ks][vs0 + 1][2], __uint_as_float(q2 & 0xFFFF0000u), anchor_acc_5b);
                                    anchor_acc_5b = fmaf(dh_reg[ks][vs0 + 1][3], __uint_as_float(q3 & 0xFFFF0000u), anchor_acc_5b);
                                }
                            }
                        }
                    }
                }
            }
            if constexpr (PrecompWY) {
                anchor_acc_5b = prim::warp_sum_64(anchor_acc_5b);
                if (lane == 0) lds.anchor_w[wave] = anchor_acc_5b;
            }
        }
        const float ngam_r = -gam_r;
        const vec2_fp32 gam2{gam_r, gam_r};
        const vec2_fp32 ngam2{ngam_r, ngam_r};
        const vec4_fp32 dqs0_c = detail::pk_mul4_s(detail::mmac_to_contig_f32x4(dqs0, r, g), gam2);
        const vec4_fp32 dqs1_c = detail::pk_mul4_s(detail::mmac_to_contig_f32x4(dqs1, r, g), gam2);
        const vec4_fp32 dkw0_c = detail::pk_mul4_s(detail::mmac_to_contig_f32x4(dkw0, r, g), ngam2);
        const vec4_fp32 dkw1_c = detail::pk_mul4_s(detail::mmac_to_contig_f32x4(dkw1, r, g), ngam2);
        prim::s_barrier();

        // ====================================================================
        // Step 6: Load Q -> pair.b0, K -> pair.b1 (Q already prefetched on gfx938 mls_ok!);
        //         finish dQ, dK, and dqk_dot
        // ====================================================================
#if defined(__gfx938__)
        if constexpr (kUseHcMls938) {
            const std::uint16_t* k_base_s6 = BWD_KARG(dev_args, BwdCoreArgs, k_ptr) + qk_chunk_off;
            if (mls_ok) {
                // Q -> pair.b0.mls was ALREADY issued during Step 5b vb=3! Only issue K -> pair.b1.mls!
                if (wave >= 4) {
                    prim::publish_32x32_bf16_t_gfx938(lds.work.pair.b1.mls[wave - 4], k_base_s6 + (wave - 4) * 32, qk_stride);
                }
                prim::wait_vmcnt<0>();
                prim::s_barrier();
            } else {
                const std::uint16_t* q_base_s6 = BWD_KARG(dev_args, BwdCoreArgs, q_ptr) + qk_chunk_off;
                load_32x128_8wave_to_lds_swiz128(lds.work.pair.b0.s128, q_base_s6, qk_stride, valid_rows, wave, lane);
                load_32x128_8wave_to_lds_swiz128(lds.work.pair.b1.s128, k_base_s6, qk_stride, valid_rows, wave, lane);
                prim::wait_vmcnt<0>();
                prim::wait_lgkmcnt<0, true>();
            }
        } else
#endif
        {
            prim::wait_vmcnt<0>();
            const unsigned qk_swiz_off = bwd_swiz128_elem_blk8(r_v, tc * 4 + c8_v);
            __builtin_memcpy(&lds.work.pair.b0.s128[tr][qk_swiz_off], &pf0, 16u);
            __builtin_memcpy(&lds.work.pair.b1.s128[tr][qk_swiz_off], &pf1, 16u);
            prim::wait_lgkmcnt<0, true>();
        }

        {
            vec4_bf16 q0b{}, q1b{}, k0b{}, k1b{};
#if defined(__gfx938__)
            if (mls_ok) {
                const Bf16x8 q01 = bwd_read_mls_t_a_gfx938(lds.work.pair.b0.mls[tc], tr, lane);
                const Bf16x8 k01 = bwd_read_mls_t_a_gfx938(lds.work.pair.b1.mls[tc], tr, lane);
                q0b = q01.b16x4[0]; q1b = q01.b16x4[1];
                k0b = k01.b16x4[0]; k1b = k01.b16x4[1];
            } else
#endif
            {
                __builtin_memcpy(&q0b, &lds.work.pair.b0.s128[tr][off128_0], 8u);
                __builtin_memcpy(&q1b, &lds.work.pair.b0.s128[tr][off128_1], 8u);
                __builtin_memcpy(&k0b, &lds.work.pair.b1.s128[tr][off128_0], 8u);
                __builtin_memcpy(&k1b, &lds.work.pair.b1.s128[tr][off128_1], 8u);
            }
            const vec4_fp32 q0f = detail::unpack_bf16x4_f32(q0b);
            const vec4_fp32 q1f = detail::unpack_bf16x4_f32(q1b);
            const vec4_fp32 k0f = detail::unpack_bf16x4_f32(k0b);
            const vec4_fp32 k1f = detail::unpack_bf16x4_f32(k1b);
            float dot = 0.0F;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                dot = fmaf(dqs0_c[j], q0f[j], dot);
                dot = fmaf(dqs1_c[j], q1f[j], dot);
                dot = fmaf(dkw0_c[j], k0f[j], dot);
                dot = fmaf(dkw1_c[j], k1f[j], dot);
            }
            dkh0_c = detail::pk_add4(dkh0_c, dkw0_c);
            dkh1_c = detail::pk_add4(dkh1_c, dkw1_c);
            dot += prim::shfl_swap_f32<16>(dot);
            dot += prim::shfl_xor_f32(dot, 32);
            if (no_licm_i32(g) == 0) lds.dqk_or_db_w[tc][row] = dot;
        }

        // dQ = dQ_state + dS_qk @ K
        {
            const bool gqa1 = (nqh == nvh);
            const int dq_stride = (gqa1 ? nqh : nvh) * 128;
            const std::int64_t dq_chunk_off =
                tok0 * static_cast<std::int64_t>(dq_stride) + static_cast<std::int64_t>(gqa1 ? hq : hv) * 128LL;
            const std::uint32_t row_dq_off = static_cast<std::uint32_t>(row * dq_stride + tc * 32);
            vec4_fp32 dqi0{}, dqi1{};
#if defined(__gfx938__)
            if (mls_ok) {
                matmul_32x32_32x128_8wave_swiz32_mlst_gfx938(lds.mat0, lds.work.pair.b1.mls, tr, tc, r, g, dqi0, dqi1);
            } else
#endif
            {
                matmul_32x32_32x128_8wave_swiz32(lds.mat0, lds.work.pair.b1.s128, tr, tc, lane, r, g, dqi0, dqi1);
            }
            {
                const float scale = BWD_KARG(dev_args, BwdCoreArgs, scale);
                vec4_bf16 dq_out0{0u, 0u, 0u, 0u}, dq_out1{0u, 0u, 0u, 0u};
                if (scale != 0.0F) {
                    dq_out0 = detail::pack_f32x4_bf16(detail::pk_add4(dqs0_c, dqi0));
                    dq_out1 = detail::pack_f32x4_bf16(detail::pk_add4(dqs1_c, dqi1));
                }
                if constexpr (PrecompWY) {
                    store_bf16_16x32_coalesced_8b(
                        BWD_KARG(dev_args, BwdCoreArgs, dq_dst_ptr) + dq_chunk_off,
                        dq_stride, valid_rows, tr, tc, lane, dq_out0, dq_out1);
                } else if (row_valid) {
                    std::uint16_t* dq_row = BWD_KARG(dev_args, BwdCoreArgs, dq_dst_ptr) + dq_chunk_off + row_dq_off;
                    store_bf16_row_pair_8b(dq_row, dq_out0, dq_out1, g);
                }
            }
            prim::sched_barrier();

            // dK = (dK_h + dK_w) + dS_qk^T @ Q + (dS_kk | dS_kk^T) @ K
            vec4_bf16 m1_lo0{}, m1_lo1{};
            __builtin_memcpy(&m1_lo0, &lds.mat1[tr][bwd_swiz32_elem_blk4(r, g)], 8u);
            __builtin_memcpy(&m1_lo1, &lds.mat1[tr][bwd_swiz32_elem_blk4(r, 4 + g)], 8u);
            vec4_fp32 dki0{0.0F, 0.0F, 0.0F, 0.0F}, dki1{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const Bf16x8 mt0 = bwd_read_m32x16_swiz32(lds.mat0[kt], lane);
                Bf16x8 qb{}, kb{};
#if defined(__gfx938__)
                if (mls_ok) {
                    qb = (kt == 0)
                        ? bwd_ds_read_matrix_format_bf16_gfx938<0>(lds.work.pair.b0.mls[tc])
                        : bwd_ds_read_matrix_format_bf16_gfx938<1024>(lds.work.pair.b0.mls[tc]);
                } else
#endif
                {
                    qb = bwd_read_m32x16_swiz128(lds.work.pair.b0.s128[kt], tc, lane);
                }
                const Bf16x8 mt1 = bwd_read_m32x16_swiz32(lds.mat1[kt], lane);
#if defined(__gfx938__)
                if (mls_ok) {
                    kb = (kt == 0)
                        ? bwd_ds_read_matrix_format_bf16_gfx938<0>(lds.work.pair.b1.mls[tc])
                        : bwd_ds_read_matrix_format_bf16_gfx938<1024>(lds.work.pair.b1.mls[tc]);
                } else
#endif
                {
                    kb = bwd_read_m32x16_swiz128(lds.work.pair.b1.s128[kt], tc, lane);
                }
                prim::wait_lgkmcnt<2>();
                const vec4_bf16 a_qkt = (tr == 0) ? mt0.b16x4[0] : mt0.b16x4[1];
                dki0 = detail::mmac_bf16(a_qkt, qb.b16x4[0], dki0);
                dki1 = detail::mmac_bf16(a_qkt, qb.b16x4[1], dki1);
                prim::wait_lgkmcnt<0>();
                const vec4_bf16 m1_hi = (tr == 0) ? mt1.b16x4[0] : mt1.b16x4[1];
                vec2_uint m1_lo_u{}, m1_hi_u{};
                if (kt == 0) {
                    __builtin_memcpy(&m1_lo_u, &m1_lo0, 8u);
                } else {
                    __builtin_memcpy(&m1_lo_u, &m1_lo1, 8u);
                }
                __builtin_memcpy(&m1_hi_u, &m1_hi, 8u);
                const vec2_uint a_kks_u{m1_lo_u[0] | m1_hi_u[0], m1_lo_u[1] | m1_hi_u[1]};
                vec4_bf16 a_kks{};
                __builtin_memcpy(&a_kks, &a_kks_u, 8u);
                dki0 = detail::mmac_bf16(a_kks, kb.b16x4[0], dki0);
                dki1 = detail::mmac_bf16(a_kks, kb.b16x4[1], dki1);
            }
            const vec4_fp32 dki0_c = detail::mmac_to_contig_f32x4(dki0, r, g);
            const vec4_fp32 dki1_c = detail::mmac_to_contig_f32x4(dki1, r, g);
            {
                const vec4_bf16 dk_out0 = detail::pack_f32x4_bf16(detail::pk_add4(dkh0_c, dki0_c));
                const vec4_bf16 dk_out1 = detail::pack_f32x4_bf16(detail::pk_add4(dkh1_c, dki1_c));
                if constexpr (PrecompWY) {
                    store_bf16_16x32_coalesced_8b(
                        BWD_KARG(dev_args, BwdCoreArgs, dk_dst_ptr) + dq_chunk_off,
                        dq_stride, valid_rows, tr, tc, lane, dk_out0, dk_out1);
                } else if (row_valid) {
                    std::uint16_t* dk_row = BWD_KARG(dev_args, BwdCoreArgs, dk_dst_ptr) + dq_chunk_off + row_dq_off;
                    store_bf16_row_pair_8b(dk_row, dk_out0, dk_out1, g);
                }
            }
        }

        // ====================================================================
        // Step 7: Finalize dg (wave 0) & Update dh_reg in FP32
        // ====================================================================
        const vec4_bf16 gdo0 = detail::pack_f32x4_bf16(detail::pk_mul4_s(detail::unpack_bf16x4_f32(do_reg0), gam2));
        const vec4_bf16 gdo1 = detail::pack_f32x4_bf16(detail::pk_mul4_s(detail::unpack_bf16x4_f32(do_reg1), gam2));
#if defined(__gfx938__)
        if (mls_ok) {
            store_plain16x32_0bc<false>(&lds.buf_a.s16[tr][tc][0], gdo0, gdo1, lane);
        } else
#endif
        {
            __builtin_memcpy(&lds.buf_a.s128[tr][off128_0], &gdo0, 8u);
            __builtin_memcpy(&lds.buf_a.s128[tr][off128_1], &gdo1, 8u);
        }
        prim::wait_lgkmcnt<0, true>();

        if (no_licm_i32(wave) == 0 && lane < 32) {
            const bool in_b = (lane < valid_rows);
            float dg_tok = 0.0F;
            float h_tok = 0.0F;
            if (in_b) {
                const float dqk_s = (lds.dqk_or_db_w[0][lane] + lds.dqk_or_db_w[1][lane]) +
                                    (lds.dqk_or_db_w[2][lane] + lds.dqk_or_db_w[3][lane]);
                const float mr_s = (lds.m_dot_row[0][lane] + lds.m_dot_row[1][lane]) +
                                   (lds.m_dot_row[2][lane] + lds.m_dot_row[3][lane]);
                const float mc_s = (lds.m_dot_col[0][lane] + lds.m_dot_col[1][lane]) +
                                   (lds.m_dot_col[2][lane] + lds.m_dot_col[3][lane]);
                dg_tok = dqk_s + (mr_s - mc_s);
                h_tok = (lds.dyh_y_w[0][lane] + lds.dyh_y_w[1][lane]) +
                        (lds.dyh_y_w[2][lane] + lds.dyh_y_w[3][lane]);
            }
            const float suf_dg = detail::scan_suffix_32(dg_tok, lane);
            const float pref_h = detail::scan_prefix_32(h_tok, lane) - h_tok;
            const float anc = ((lds.anchor_w[0] + lds.anchor_w[1]) + (lds.anchor_w[2] + lds.anchor_w[3])) +
                              ((lds.anchor_w[4] + lds.anchor_w[5]) + (lds.anchor_w[6] + lds.anchor_w[7]));
            const float dg_final = fmaf(lds.ctrl.gamma[valid_rows - 1], anc, pref_h + suf_dg);
            if (in_b) {
                global_store_f32(
                    BWD_KARG(dev_args, BwdCoreArgs, dg_ptr) + tok0 * static_cast<std::int64_t>(nvh) + hv +
                    static_cast<std::uint32_t>(lane * nvh),
                    dg_final);
            }
        }

        if (lc > 0 || BWD_KARG(dev_args, BwdCoreArgs, dh0_ptr) != nullptr) {
#if defined(__gfx938__)
            if (mls_ok) {
                update_dh_8wave_mlst_plain_gfx938(
                    dh_reg, lds.work.pair.b0.mls, lds.buf_a.s16, lds.ctrl.gamma[valid_rows - 1], wk, wv, lane);
            } else
#endif
            {
                update_dh_8wave_swiz128(
                    dh_reg, lds.work.pair.b0.s128, lds.buf_a.s128, lds.ctrl.gamma[valid_rows - 1], wk, wv, lane);
            }
            prim::s_barrier();

            const vec4_bf16 ngdv0 = detail::pack_f32x4_bf16(detail::pk_mul4_s(detail::unpack_bf16x4_f32(dv_reg0), ngam2));
            const vec4_bf16 ngdv1 = detail::pack_f32x4_bf16(detail::pk_mul4_s(detail::unpack_bf16x4_f32(dv_reg1), ngam2));
#if defined(__gfx938__)
            if (mls_ok) {
                store_plain16x32_0bc<false>(&lds.buf_a.s16[tr][tc][0], ngdv0, ngdv1, lane);
            } else
#endif
            {
                __builtin_memcpy(&lds.buf_a.s128[tr][off128_0], &ngdv0, 8u);
                __builtin_memcpy(&lds.buf_a.s128[tr][off128_1], &ngdv1, 8u);
            }
            prim::wait_lgkmcnt<0, true>();

#if defined(__gfx938__)
            if (mls_ok) {
                update_dh_8wave_mlst_plain_gfx938(
                    dh_reg, lds.work.pair.b1.mls, lds.buf_a.s16, 1.0F, wk, wv, lane);
            } else
#endif
            {
                update_dh_8wave_swiz128(
                    dh_reg, lds.work.pair.b1.s128, lds.buf_a.s128, 1.0F, wk, wv, lane);
            }
            prim::s_barrier();
        }
    }

    if (BWD_KARG(dev_args, BwdCoreArgs, dh0_ptr) != nullptr) {
        const int owner = lds_read_arg(lds.meta.owner);
        const int nvh = BWD_KARG(dev_args, BwdCoreArgs, num_value_heads);
        const int hv = lds_read_arg(lds.meta.hv);
        int dst_seq = owner;
        bool write_dh0 = true;
        if (BWD_KARG(dev_args, BwdCoreArgs, cp_enabled) != 0) {
            const int raw_seq = prim::readfirstlane(static_cast<int>(as_g1_const(BWD_KARG(dev_args, BwdCoreArgs, seg_to_raw_ptr))[owner]));
            const int first_seg = prim::readfirstlane(static_cast<int>(as_g1_const(BWD_KARG(dev_args, BwdCoreArgs, raw_to_seg_ptr))[raw_seq]));
            write_dh0 = (owner == first_seg);
            dst_seq = raw_seq;
        }
        if (write_dh0) {
            float* dh0_dst = BWD_KARG(dev_args, BwdCoreArgs, dh0_ptr) +
                (static_cast<std::int64_t>(dst_seq) * nvh + hv) * 16384LL;
            store_reg64_to_state_fp32(
                dh_reg, dh0_dst, BWD_KARG(dev_args, BwdCoreArgs, state_v_first), wv_init * 64, wk_init, r_init, g_init);
        }
    }
#else
    (void)dev_args;
#endif
}

template <bool PrecompWY>
__global__ __launch_bounds__(512, 2)
void bwd_core_8wave_gfx938_kernel(const BwdCoreArgs* __restrict__ dev_args) {
    bwd_core_8wave_gfx938_body<PrecompWY>(dev_args);
}

#if defined(FLASHQLA_ARCH_GFX938)
// ============================================================================
// Stage 3 (gfx938 Native 3blk/24w/CU): dH^T-resident Zero-Spill Core Engine
//   - LDS = 21,328 B <= 21,504 B (TRUE 3blk/24w/CU, <= 128 VGPRs!)
//   - Each wave owns 16 V-rows x 128 K-cols in dht_reg[8] (32 VGPRs)
//   - Step 1 (K@dH), Step 2 (S_qk^T@dO), Step 3 ((A*G)^T@dY, dV) chain 100%
//     in registers via Lit=1/Lts=1 MMACs (ZERO dh_reg spill, ZERO dO/dY LDS!)
//   - Step 7 (dH^T += gdo^T@Q - ngdv^T@K) chains 100% in registers (ZERO barriers!)
// ============================================================================
struct alignas(16) BwdCoreHtLds938 {
    union {
        std::uint16_t mls[4][1024];      // 8,192 B: 4 x [32, 32] unswizzled/swizzled MLS
        std::uint32_t u32[4][512];       // 8,192 B: same storage viewed as 4 x [32, 16] u32
        std::uint16_t s128[2][kBwdSwiz128Elems]; // 8,192 B: swiz128 for gfx936 3blk/24w path!
    } a;                                 // 8,192 B
    union {
        std::uint16_t mls[4][1024];      // 8,192 B: 4 x [32, 32] unswizzled MLS
        std::uint32_t u32[4][512];       // 8,192 B: same storage viewed as 4 x [32, 16] u32
        std::uint16_t s128[2][kBwdSwiz128Elems]; // 8,192 B: swiz128 for 0%-BC Step 5a dH^T!
    } b;                                 // 8,192 B
    std::uint16_t mat0[2][512];          // 2,048 B: (S_qk*G)^T fz_blk4 (Step 2) / dS_qk swiz32 (Step 4-6)
    union {
        std::uint16_t m[2][512];         // 2,048 B: (A*G)^T fz_blk4 (Step 2) / dS_kk swiz32 (Step 4-6)
        struct {
            float a[8][32];              // 1,024 B: deterministic 8-wave dyh_y reduction
            float b[8][32];              // 1,024 B: deterministic 8-wave dbeta reduction
        } red8;                          // 2,048 B
    } mat1;                              // 2,048 B
    float gamma[32];                     //   128 B (alive Phase 1 -> Step 7)
    union {
        float delta[32];                 //   128 B (alive Phase 1 -> Step 5a)
        float dqk0[32];                  //   128 B (Step 6 tc=0)
    } u_del;                             //   128 B
    union {
        float g_l2[32];                  //   128 B (alive Phase 1 -> Phase 4)
        float dqk1[32];                  //   128 B (Step 6 tc=1)
    } u_gl2;                             //   128 B
    union {
        float beta[32];                  //   128 B (alive Phase 1 -> Phase 2)
        float dyh_y_tot[32];             //   128 B (Phase 3A -> Step 7)
    } u_bet;                             //   128 B
    float m_dot_net[32];                 //   128 B (Phase 3A -> Step 7)
    union {
        float m_tmp[4][16];              //   256 B: [0]=rsum11, [1]=csum00, [2]=csum10, [3]=csum11
        float dqk23[2][32];              //   256 B: Step 6 tc=2,3
    } u_mt;                              //   256 B
    float anchor_w[8];                   //    32 B
    BwdCoreMetaLds meta;                 //    48 B
};
static_assert(sizeof(BwdCoreHtLds938) <= 21504u,
              "BWD Core HT MLS938 LDS must stay <= 21504 B (3 CTAs/CU = 24w/CU)");

#if defined(__gfx936__) || defined(__gfx938__)
__device__ __forceinline__ void store_htreg_to_state_fp32_8w_938(
    const vec4_fp32 (&ht_reg)[8],
    float* state_ptr,
    int state_v_first,
    int wave,
    int r,
    int g) {
    if (state_ptr == nullptr) return;
    const int v = wave * 16 + r;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const vec4_fp32 vals = ht_reg[kt];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = kt * 16 + detail::mmac_col_in_tile16(g, j);
            const int idx = state_v_first ? (v * 128 + k) : (k * 128 + v);
            global_store_f32(state_ptr + idx, vals[j]);
        }
    }
}

#if defined(__gfx938__)
__device__ __forceinline__ void load_32x128_to_mls_t_938(
    std::uint16_t (&dst_mls)[4][1024],
    const std::uint16_t* src_base,
    int row_stride_elems,
    int valid_rows,
    bool ptr_aligned16,
    int wave,
    int lane,
    int wave_lo,
    int wave_hi) {
    if (valid_rows == 32 && ptr_aligned16) {
        if (wave >= wave_lo && wave < wave_hi) {
            const int wt = wave - wave_lo;
            prim::publish_32x32_bf16_t_gfx938(dst_mls[wt], src_base + wt * 32, row_stride_elems);
        }
    } else {
        const int row_l = wave * 4 + (lane >> 4);
        const int blk8 = lane & 15;
        const int tile_idx = blk8 >> 2;
        const int col_in_tile = (blk8 & 3) * 8;
        vec4_uint v{0u, 0u, 0u, 0u};
        if (row_l < valid_rows) {
            v = global_load_v4u(
                src_base + static_cast<std::uint32_t>(row_l * row_stride_elems + blk8 * 8));
        }
        __builtin_memcpy(&dst_mls[tile_idx][row_l * 32 + col_in_tile], &v, 16u);
    }
}
#endif

// 4-stream interleaved 16-lane DPP row sum (lanes r=0..15 -> r=0):
// Interleaving 8 independent streams eliminates ALL s_nop hazard stalls!
__device__ __forceinline__ void dpp_row_sum8_16_to_r0(vec4_fp32& a, vec4_fp32& b) {
#if defined(__HIP_DEVICE_COMPILE__)
#define BWD_DPP_STEP(V, CTRL) \
    (V) += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(V), (CTRL), 0xF, 0xF, true))
#pragma unroll
    for (int j = 0; j < 4; ++j) { BWD_DPP_STEP(a[j], 0xB1); BWD_DPP_STEP(b[j], 0xB1); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { BWD_DPP_STEP(a[j], 0x4E); BWD_DPP_STEP(b[j], 0x4E); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { BWD_DPP_STEP(a[j], 0x104); BWD_DPP_STEP(b[j], 0x104); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { BWD_DPP_STEP(a[j], 0x108); BWD_DPP_STEP(b[j], 0x108); }
#undef BWD_DPP_STEP
#else
    (void)a; (void)b;
#endif
}

__device__ __forceinline__ void dpp_row_sum4_16_to_r0(float (&v)[4]) {
#if defined(__HIP_DEVICE_COMPILE__)
#define BWD_DPP_STEP4(CTRL) \
    v[0] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v[0]), (CTRL), 0xF, 0xF, true)); \
    v[1] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v[1]), (CTRL), 0xF, 0xF, true)); \
    v[2] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v[2]), (CTRL), 0xF, 0xF, true)); \
    v[3] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v[3]), (CTRL), 0xF, 0xF, true))
    BWD_DPP_STEP4(0xB1);
    BWD_DPP_STEP4(0x4E);
    BWD_DPP_STEP4(0x104);
    BWD_DPP_STEP4(0x108);
#undef BWD_DPP_STEP4
#else
    (void)v;
#endif
}

__device__ __forceinline__ vec4_fp32 pk_mul4_v(vec4_fp32 a, vec4_fp32 b) {
    const vec2_fp32 p0 = detail::pk_mul_f32(vec2_fp32{a[0], a[1]}, vec2_fp32{b[0], b[1]});
    const vec2_fp32 p1 = detail::pk_mul_f32(vec2_fp32{a[2], a[3]}, vec2_fp32{b[2], b[3]});
    return vec4_fp32{p0[0], p0[1], p1[0], p1[1]};
}

// 0.00%-BC swizzle for [32_T][32_u32] (64 BF16/row = 128 B = 32 banks):
// 0.00% BC on ds_write_b32 (32 lanes) AND 0.00% BC on ds_read_b64 (16 lanes)!
__device__ __forceinline__ int swiz64_u32_col(int t, int col_u32) {
    const int m = (((t >> 1) & 3) << 3) | ((t & 1) << 2) | (((t >> 3) & 1) << 1);
    return col_u32 ^ m;
}

__device__ __forceinline__ void write_16v32t_to_swiz64_938(
    std::uint32_t* buf_32x32_u32,
    int col_u32_base,
    int lane,
    vec4_bf16 a_lo,
    vec4_bf16 a_hi) {
    const int r = lane & 15;
    const int g = lane >> 4;
    const int vp = r >> 1;
    const int odd = r & 1;
    const int partner = lane ^ 1;

    vec2_uint u_lo{}, u_hi{};
    __builtin_memcpy(&u_lo, &a_lo, 8u);
    __builtin_memcpy(&u_hi, &a_hi, 8u);

    const std::uint32_t send_lo = odd ? u_lo[0] : u_lo[1];
    const std::uint32_t keep_lo = odd ? u_lo[1] : u_lo[0];
    const std::uint32_t recv_lo = bpermute_u32(send_lo, partner);
    const std::uint32_t ev_lo = odd ? recv_lo : keep_lo;
    const std::uint32_t od_lo = odd ? keep_lo : recv_lo;
    const std::uint32_t p_lo0 = (ev_lo & 0xFFFFu) | ((od_lo & 0xFFFFu) << 16);
    const std::uint32_t p_lo1 = (ev_lo >> 16) | (od_lo & 0xFFFF0000u);

    const std::uint32_t send_hi = odd ? u_hi[0] : u_hi[1];
    const std::uint32_t keep_hi = odd ? u_hi[1] : u_hi[0];
    const std::uint32_t recv_hi = bpermute_u32(send_hi, partner);
    const std::uint32_t ev_hi = odd ? recv_hi : keep_hi;
    const std::uint32_t od_hi = odd ? keep_hi : recv_hi;
    const std::uint32_t p_hi0 = (ev_hi & 0xFFFFu) | ((od_hi & 0xFFFFu) << 16);
    const std::uint32_t p_hi1 = (ev_hi >> 16) | (od_hi & 0xFFFF0000u);

    const int t0 = g * 4 + odd * 2;
    const int c = col_u32_base + vp;
    buf_32x32_u32[(t0 + 0) * 32 + swiz64_u32_col(t0 + 0, c)] = p_lo0;
    buf_32x32_u32[(t0 + 1) * 32 + swiz64_u32_col(t0 + 1, c)] = p_lo1;
    buf_32x32_u32[(16 + t0 + 0) * 32 + swiz64_u32_col(t0 + 0, c)] = p_hi0;
    buf_32x32_u32[(16 + t0 + 1) * 32 + swiz64_u32_col(t0 + 1, c)] = p_hi1;
}

__device__ __forceinline__ void write_16v32t_to_mls_tile_938(
    std::uint32_t* tile_32x16_u32,
    int v_sub,
    int lane,
    vec4_bf16 a_lo,
    vec4_bf16 a_hi) {
    const int r = lane & 15;
    const int g = lane >> 4;
    const int vp = r >> 1;
    const int odd = r & 1;
    const int partner = lane ^ 1;

    vec2_uint u_lo{}, u_hi{};
    __builtin_memcpy(&u_lo, &a_lo, 8u);
    __builtin_memcpy(&u_hi, &a_hi, 8u);

    const std::uint32_t send_lo = odd ? u_lo[0] : u_lo[1];
    const std::uint32_t keep_lo = odd ? u_lo[1] : u_lo[0];
    const std::uint32_t recv_lo = bpermute_u32(send_lo, partner);
    const std::uint32_t ev_lo = odd ? recv_lo : keep_lo;
    const std::uint32_t od_lo = odd ? keep_lo : recv_lo;
    const std::uint32_t p_lo0 = (ev_lo & 0xFFFFu) | ((od_lo & 0xFFFFu) << 16);
    const std::uint32_t p_lo1 = (ev_lo >> 16) | (od_lo & 0xFFFF0000u);

    const std::uint32_t send_hi = odd ? u_hi[0] : u_hi[1];
    const std::uint32_t keep_hi = odd ? u_hi[1] : u_hi[0];
    const std::uint32_t recv_hi = bpermute_u32(send_hi, partner);
    const std::uint32_t ev_hi = odd ? recv_hi : keep_hi;
    const std::uint32_t od_hi = odd ? keep_hi : recv_hi;
    const std::uint32_t p_hi0 = (ev_hi & 0xFFFFu) | ((od_hi & 0xFFFFu) << 16);
    const std::uint32_t p_hi1 = (ev_hi >> 16) | (od_hi & 0xFFFF0000u);

    const int t0 = g * 4 + odd * 2;
    const int col_u32 = v_sub * 8 + vp;
    tile_32x16_u32[(t0 + 0) * 16 + col_u32] = p_lo0;
    tile_32x16_u32[(t0 + 1) * 16 + col_u32] = p_lo1;
    tile_32x16_u32[(16 + t0 + 0) * 16 + col_u32] = p_hi0;
    tile_32x16_u32[(16 + t0 + 1) * 16 + col_u32] = p_hi1;
}

__device__ __forceinline__ void write_16v32t_to_swiz128_936(
    std::uint16_t (&dst_s128)[2][kBwdSwiz128Elems],
    int wave,
    int lane,
    vec4_bf16 a_lo,
    vec4_bf16 a_hi) {
    const int r = lane & 15;
    const int g = lane >> 4;
    const int vp = r >> 1;
    const int odd = r & 1;
    const int partner = lane ^ 1;

    vec2_uint u_lo{}, u_hi{};
    __builtin_memcpy(&u_lo, &a_lo, 8u);
    __builtin_memcpy(&u_hi, &a_hi, 8u);

    const std::uint32_t send_lo = odd ? u_lo[0] : u_lo[1];
    const std::uint32_t keep_lo = odd ? u_lo[1] : u_lo[0];
    const std::uint32_t recv_lo = bpermute_u32(send_lo, partner);
    const std::uint32_t ev_lo = odd ? recv_lo : keep_lo;
    const std::uint32_t od_lo = odd ? keep_lo : recv_lo;
    const std::uint32_t p_lo0 = (ev_lo & 0xFFFFu) | ((od_lo & 0xFFFFu) << 16);
    const std::uint32_t p_lo1 = (ev_lo >> 16) | (od_lo & 0xFFFF0000u);

    const std::uint32_t send_hi = odd ? u_hi[0] : u_hi[1];
    const std::uint32_t keep_hi = odd ? u_hi[1] : u_hi[0];
    const std::uint32_t recv_hi = bpermute_u32(send_hi, partner);
    const std::uint32_t ev_hi = odd ? recv_hi : keep_hi;
    const std::uint32_t od_hi = odd ? keep_hi : recv_hi;
    const std::uint32_t p_hi0 = (ev_hi & 0xFFFFu) | ((od_hi & 0xFFFFu) << 16);
    const std::uint32_t p_hi1 = (ev_hi >> 16) | (od_hi & 0xFFFF0000u);

    const int t0 = g * 4 + odd * 2;
    const unsigned col_u32 = static_cast<unsigned>(wave * 8 + vp);
    const unsigned blk8 = col_u32 >> 2;
    const unsigned sub_u32 = col_u32 & 3u;
    const unsigned off0 = static_cast<unsigned>(t0) * 64u + (((blk8 ^ bwd_swiz_row_mask(t0)) << 2) | sub_u32);
    const unsigned off1 = static_cast<unsigned>(t0 + 1) * 64u + (((blk8 ^ bwd_swiz_row_mask(t0 + 1)) << 2) | sub_u32);
    auto* d0 = reinterpret_cast<std::uint32_t*>(dst_s128[0]);
    auto* d1 = reinterpret_cast<std::uint32_t*>(dst_s128[1]);
    d0[off0] = p_lo0;
    d0[off1] = p_lo1;
    d1[off0] = p_hi0;
    d1[off1] = p_hi1;
}
#endif

__global__ __launch_bounds__(512, 3)
void bwd_core_ht_mls938_kernel(const BwdCoreArgs* dev_args) {
#pragma clang fp contract(off)
#if defined(__gfx938__)
    __shared__ BwdCoreHtLds938 lds;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_init = prim::readfirstlane(tid >> 6);
    const int lane_init = tid & 63;

    const int nvh_init = BWD_KARG(dev_args, BwdCoreArgs, num_value_heads);
    const int hv_init = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int owner_slot = prim::readfirstlane(static_cast<int>(blockIdx.y));
    if (hv_init >= nvh_init || owner_slot >= BWD_KARG(dev_args, BwdCoreArgs, num_owners)) return;

    if (tid == 0) {
        const int* order_p = BWD_KARG(dev_args, BwdCoreArgs, owner_order_ptr);
        const int owner = (order_p != nullptr) ? as_g1_const(order_p)[owner_slot] : owner_slot;
        const int nqh = BWD_KARG(dev_args, BwdCoreArgs, num_query_heads);
        std::int64_t left = 0, right = 0, c0 = 0;
        int num_chunks_loc = 0;
        resolve_owner_bounds(
            owner,
            BWD_KARG(dev_args, BwdCoreArgs, is_varlen),
            BWD_KARG(dev_args, BwdCoreArgs, cp_enabled),
            BWD_KARG(dev_args, BwdCoreArgs, num_tokens),
            BWD_KARG(dev_args, BwdCoreArgs, cu_seqlens_ptr),
            BWD_KARG(dev_args, BwdCoreArgs, chunk_offsets_ptr),
            left, right, c0, num_chunks_loc);
        lds.meta.left = left;
        lds.meta.c0 = c0;
        lds.meta.seq_rem_total = right - left;
        lds.meta.owner = owner;
        lds.meta.hv = hv_init;
        lds.meta.hq = hv_init / (nvh_init / nqh);
        lds.meta.nqh = num_chunks_loc;
        lds.meta.nvh = nvh_init;
    }
    prim::wait_lgkmcnt<0, true>();

    const int num_chunks = lds_read_arg(lds.meta.nqh);
    vec4_fp32 dht_reg[8];
    {
        const float* dht_base = BWD_KARG(dev_args, BwdCoreArgs, dht_ptr);
        const int owner = lds_read_arg(lds.meta.owner);
        const float* dht_src = (dht_base != nullptr)
            ? (dht_base + (static_cast<std::int64_t>(owner) * nvh_init + hv_init) * 16384LL)
            : nullptr;
        const int dht_v_first = (BWD_KARG(dev_args, BwdCoreArgs, cp_enabled) != 0)
            ? 0 : BWD_KARG(dev_args, BwdCoreArgs, state_v_first);
        load_state_fp32_to_htreg_8w_938(
            dht_reg, dht_src, dht_v_first, wave_init, lane_init & 15, lane_init >> 4);
    }

    const bool ptrs_aligned16 =
        (((reinterpret_cast<std::uintptr_t>(BWD_KARG(dev_args, BwdCoreArgs, q_ptr)) |
           reinterpret_cast<std::uintptr_t>(BWD_KARG(dev_args, BwdCoreArgs, k_ptr)) |
           reinterpret_cast<std::uintptr_t>(BWD_KARG(dev_args, BwdCoreArgs, dout_ptr)) |
           reinterpret_cast<std::uintptr_t>(BWD_KARG(dev_args, BwdCoreArgs, dq_dst_ptr)) |
           reinterpret_cast<std::uintptr_t>(BWD_KARG(dev_args, BwdCoreArgs, dk_dst_ptr))) & 15u) == 0u);

#pragma unroll 1
    for (int lc = num_chunks - 1; lc >= 0; --lc) {
        int wave = wave_init;
        asm volatile("" : "+s"(wave));
        const int lane = no_licm_i32(lane_init);
        const int r = lane & 15;
        const int g = lane >> 4;
        const int tr = wave >> 2;
        const int tc = wave & 3;
        const int v_tile_idx = wave >> 1;
        const int v_tile_sub = wave & 1;

        const std::int64_t tok0 = lds_read_arg(lds.meta.left) + static_cast<std::int64_t>(lc) * 32LL;
        const std::int64_t c_glob = lds_read_arg(lds.meta.c0) + static_cast<std::int64_t>(lc);
        const std::int64_t rem = lds_read_arg(lds.meta.seq_rem_total) - static_cast<std::int64_t>(lc) * 32LL;
        const int valid_rows = (rem < 32LL) ? static_cast<int>(rem) : 32;
        const int nqh = BWD_KARG(dev_args, BwdCoreArgs, num_query_heads);
        const int nvh = BWD_KARG(dev_args, BwdCoreArgs, num_value_heads);
        const int hv = lds_read_arg(lds.meta.hv);
        const int hq = lds_read_arg(lds.meta.hq);
        const int qk_stride = nqh * 128;
        const int v_stride = nvh * 128;
        const std::int64_t qk_chunk_off = tok0 * static_cast<std::int64_t>(qk_stride) + static_cast<std::int64_t>(hq) * 128LL;
        const std::int64_t v_chunk_off = tok0 * static_cast<std::int64_t>(v_stride) + static_cast<std::int64_t>(hv) * 128LL;
        const float scale_val = BWD_KARG(dev_args, BwdCoreArgs, scale);

        // ====================================================================
        // Phase 1A: Load K -> lds.a.mls (swizzled MLS 0%-BC!), dO -> lds.b.mls, ctrl
        // ====================================================================
        const bool fast32_mls = (valid_rows == 32) && ptrs_aligned16;
        if (fast32_mls) {
            if (wave < 4) {
                const std::uint16_t* k_base = BWD_KARG(dev_args, BwdCoreArgs, k_ptr) + qk_chunk_off;
                prim::publish_32x32_bf16_matrix_gfx938(lds.a.mls[wave], k_base + wave * 32, qk_stride);
            } else {
                const int wt = wave - 4;
                const std::uint16_t* do_base = BWD_KARG(dev_args, BwdCoreArgs, dout_ptr) + v_chunk_off;
                prim::publish_32x32_bf16_t_gfx938(lds.b.mls[wt], do_base + wt * 32, v_stride);
            }
        } else {
            load_32x128_to_mls_t_938(
                lds.a.mls, BWD_KARG(dev_args, BwdCoreArgs, k_ptr) + qk_chunk_off,
                qk_stride, valid_rows, false, wave, lane, 0, 4);
            load_32x128_to_mls_t_938(
                lds.b.mls, BWD_KARG(dev_args, BwdCoreArgs, dout_ptr) + v_chunk_off,
                v_stride, valid_rows, false, wave, lane, 4, 8);
        }
        if (wave == 0) {
            float g_l2_w = 0.0F;
            float b_w = 0.0F;
            if (lane < valid_rows) {
                const std::int64_t gb_off = (tok0 + lane) * static_cast<std::int64_t>(nvh) + hv;
                g_l2_w = as_g1_const(BWD_KARG(dev_args, BwdCoreArgs, g_ptr))[gb_off] * detail::kLog2E;
                b_w = as_g1_const(BWD_KARG(dev_args, BwdCoreArgs, beta_ptr))[gb_off];
            }
            const float last_l2 = __int_as_float(
                __builtin_amdgcn_readlane(__float_as_int(g_l2_w), valid_rows - 1));
            if (lane < 32) {
                lds.u_gl2.g_l2[lane] = g_l2_w;
                lds.gamma[lane] = (lane < valid_rows) ? prim::fast_exp2f(g_l2_w) : 0.0F;
                lds.u_del.delta[lane] = (lane < valid_rows) ? prim::fast_exp2f(last_l2 - g_l2_w) : 0.0F;
                lds.u_bet.beta[lane] = b_w;
            }
        }
        prim::wait_vmcnt<0>();
        prim::wait_lgkmcnt<0, true>();

        // ====================================================================
        // Phase 1B: Issue coalesced 64B/row S_qk (waves 0..3) & A (waves 4..7)
        //           loads FIRST — 100% overlapped behind K @ dH (16 MMACs)!
        //           Compute dY^H = delta * (K @ dH) in regs, read s*dO -> do_lo_b/hi_b,
        //           then publish (S_qk*G) -> mat0 & (A*G) -> mat1.m in swiz32!
        // ====================================================================
        const int row_as = (wave & 3) * 8 + (lane >> 3);  // 0..31
        const int col4_as = lane & 7;                     // 0..7 (p = col4_as*4 .. +3)
        const bool need_as = (row_as < valid_rows) && (row_as >= col4_as * 4);
        vec2_uint raw_as{0u, 0u};
        if (need_as) {
            if (wave < 4) {
                const std::uint16_t* sqk_chunk =
                    BWD_KARG(dev_args, BwdCoreArgs, s_qk_ptr) +
                    (c_glob * static_cast<std::int64_t>(nqh) + hq) * 1024LL;
                raw_as = global_load_v2u(sqk_chunk + static_cast<std::uint32_t>(row_as * 32 + col4_as * 4));
            } else {
                const std::uint16_t* a_chunk =
                    BWD_KARG(dev_args, BwdCoreArgs, a_ptr) +
                    (tok0 * static_cast<std::int64_t>(nvh) + hv) * 32LL;
                raw_as = global_load_v2u(a_chunk + static_cast<std::uint32_t>(row_as * nvh * 32 + col4_as * 4));
            }
        }

        vec4_fp32 dyh_lo{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 dyh_hi{0.0F, 0.0F, 0.0F, 0.0F};
        if (fast32_mls) {
            Bf16x8 k0_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<0>(lds.a.mls[0]);
            Bf16x8 k1_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(lds.a.mls[0]);
#pragma unroll
            for (int wt = 0; wt < 4; ++wt) {
                const vec4_bf16 dh0_b = detail::pack_f32x4_bf16(dht_reg[wt * 2]);
                const vec4_bf16 dh1_b = detail::pack_f32x4_bf16(dht_reg[wt * 2 + 1]);
                Bf16x8 k0_nxt{}, k1_nxt{};
                if (wt + 1 < 4) {
                    k0_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<0>(lds.a.mls[wt + 1]);
                    k1_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(lds.a.mls[wt + 1]);
                    prim::wait_lgkmcnt<2>();
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                dyh_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k0_cur.b16x4[0], dh0_b, dyh_lo);
                dyh_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k0_cur.b16x4[1], dh1_b, dyh_lo);
                dyh_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k1_cur.b16x4[0], dh0_b, dyh_hi);
                dyh_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k1_cur.b16x4[1], dh1_b, dyh_hi);
                k0_cur = k0_nxt;
                k1_cur = k1_nxt;
            }
        } else {
            Bf16x8 k0_cur = bwd_read_mls_t_a_gfx938(lds.a.mls[0], 0, lane);
            Bf16x8 k1_cur = bwd_read_mls_t_a_gfx938(lds.a.mls[0], 1, lane);
#pragma unroll
            for (int wt = 0; wt < 4; ++wt) {
                const vec4_bf16 dh0_b = detail::pack_f32x4_bf16(dht_reg[wt * 2]);
                const vec4_bf16 dh1_b = detail::pack_f32x4_bf16(dht_reg[wt * 2 + 1]);
                Bf16x8 k0_nxt{}, k1_nxt{};
                if (wt + 1 < 4) {
                    k0_nxt = bwd_read_mls_t_a_gfx938(lds.a.mls[wt + 1], 0, lane);
                    k1_nxt = bwd_read_mls_t_a_gfx938(lds.a.mls[wt + 1], 1, lane);
                    prim::wait_lgkmcnt<2>();
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                dyh_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k0_cur.b16x4[0], dh0_b, dyh_lo);
                dyh_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k0_cur.b16x4[1], dh1_b, dyh_lo);
                dyh_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k1_cur.b16x4[0], dh0_b, dyh_hi);
                dyh_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k1_cur.b16x4[1], dh1_b, dyh_hi);
                k0_cur = k0_nxt;
                k1_cur = k1_nxt;
            }
        }
        {
            vec4_fp32 del_lo{}, del_hi{};
            __builtin_memcpy(&del_lo, &lds.u_del.delta[g * 4], 16u);
            __builtin_memcpy(&del_hi, &lds.u_del.delta[16 + g * 4], 16u);
            dyh_lo = pk_mul4_v(dyh_lo, del_lo);
            dyh_hi = pk_mul4_v(dyh_hi, del_hi);
        }

        vec4_bf16 do_lo_b{0u, 0u, 0u, 0u}, do_hi_b{0u, 0u, 0u, 0u};
        if (scale_val != 0.0F) {
            const Bf16x8 do0 = bwd_ds_read_matrix_format_bf16_gfx938<0>(lds.b.mls[v_tile_idx]);
            const Bf16x8 do1 = bwd_ds_read_matrix_format_bf16_gfx938<1024>(lds.b.mls[v_tile_idx]);
            prim::wait_lgkmcnt<0>();
            const vec2_fp32 sc2{scale_val, scale_val};
            do_lo_b = detail::pack_f32x4_bf16(detail::pk_mul4_s(
                detail::unpack_bf16x4_f32((v_tile_sub == 0) ? do0.b16x4[0] : do0.b16x4[1]), sc2));
            do_hi_b = detail::pack_f32x4_bf16(detail::pk_mul4_s(
                detail::unpack_bf16x4_f32((v_tile_sub == 0) ? do1.b16x4[0] : do1.b16x4[1]), sc2));
        }

        // Finalize overlapped S_qk*G -> mat0 & A*G -> mat1.m in swiz32!
        {
            prim::wait_vmcnt<0>();
            vec4_bf16 out_b{0u, 0u, 0u, 0u};
            if (need_as) {
                vec4_bf16 raw_b{};
                __builtin_memcpy(&raw_b, &raw_as, 8u);
                const vec4_fp32 raw_f = detail::unpack_bf16x4_f32(raw_b);
                const float gq = lds.u_gl2.g_l2[row_as];
                vec4_fp32 gp4{};
                __builtin_memcpy(&gp4, &lds.u_gl2.g_l2[col4_as * 4], 16u);
                vec4_fp32 out_f{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int p_col = col4_as * 4 + j;
                    if (row_as >= p_col) {
                        out_f[j] = raw_f[j] * prim::fast_exp2f(gq - gp4[j]);
                    }
                }
                out_b = detail::pack_f32x4_bf16(out_f);
            }
            std::uint16_t (&mat_dst)[2][512] = (wave < 4) ? lds.mat0 : lds.mat1.m;
            __builtin_memcpy(
                &mat_dst[row_as >> 4][bwd_swiz32_elem_blk4(row_as & 15, col4_as)], &out_b, 8u);
        }
        prim::wait_lgkmcnt<0, true>();

        // ====================================================================
        // Phase 2: Hardware MLS load Y -> lds.a.mls (waves 0..3), keep raw dO in
        //          lds.b.mls (ZERO dO rewrite, ZERO extra barrier!), prefetch R
        //          behind 6 chained MMACs using 0%-BC bwd_read_m32x16_swiz32!
        // ====================================================================
        load_32x128_to_mls_t_938(
            lds.a.mls, BWD_KARG(dev_args, BwdCoreArgs, dk_dst_ptr) + v_chunk_off,
            v_stride, valid_rows, ptrs_aligned16, wave, lane, 0, 4);

        vec4_bf16 r_lo_pf{0u, 0u, 0u, 0u}, r_hi_pf{0u, 0u, 0u, 0u};
        {
            const std::uint32_t v_step = static_cast<std::uint32_t>(v_stride);
            const std::uint16_t* r_p0 =
                BWD_KARG(dev_args, BwdCoreArgs, dq_dst_ptr) + v_chunk_off +
                static_cast<std::uint32_t>((g * 4) * v_stride + wave * 16 + r);
            const std::uint16_t* r_p1 = r_p0 + static_cast<std::uint32_t>(16u * v_step);
            if (fast32_mls) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    r_lo_pf[j] = global_load_u16(r_p0 + static_cast<std::uint32_t>(j) * v_step);
                    r_hi_pf[j] = global_load_u16(r_p1 + static_cast<std::uint32_t>(j) * v_step);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int t0 = g * 4 + j;
                    const int t1 = 16 + t0;
                    r_lo_pf[j] = (t0 < valid_rows) ? global_load_u16(r_p0 + static_cast<std::uint32_t>(j) * v_step) : 0u;
                    r_hi_pf[j] = (t1 < valid_rows) ? global_load_u16(r_p1 + static_cast<std::uint32_t>(j) * v_step) : 0u;
                }
            }
        }

        vec4_fp32 ub_lo{0.0F, 0.0F, 0.0F, 0.0F}, ub_hi{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_bf16 dv_lo_b{}, dv_hi_b{};
        {
            const Bf16x8 m0_lo = bwd_read_m32x16_swiz32(lds.mat0[0], lane);
            const Bf16x8 m0_hi = bwd_read_m32x16_swiz32(lds.mat0[1], lane);
            prim::wait_lgkmcnt<0>();
            vec4_fp32 dy_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(m0_lo.b16x4[0], do_lo_b, dyh_lo);
            dy_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(m0_hi.b16x4[0], do_hi_b, dy_lo);
            const vec4_fp32 dy_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(m0_hi.b16x4[1], do_hi_b, dyh_hi);
            const vec4_bf16 dy_lo_b = detail::pack_f32x4_bf16(dy_lo);
            const vec4_bf16 dy_hi_b = detail::pack_f32x4_bf16(dy_hi);
            prim::sched_barrier();

            const Bf16x8 m1_lo = bwd_read_m32x16_swiz32(lds.mat1.m[0], lane);
            const Bf16x8 m1_hi = bwd_read_m32x16_swiz32(lds.mat1.m[1], lane);
            vec4_fp32 beta_lo{}, beta_hi{};
            __builtin_memcpy(&beta_lo, &lds.u_bet.beta[g * 4], 16u);
            __builtin_memcpy(&beta_hi, &lds.u_bet.beta[16 + g * 4], 16u);
            prim::wait_lgkmcnt<2>();
            ub_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(m1_lo.b16x4[0], dy_lo_b, ub_lo);
            ub_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(m1_hi.b16x4[0], dy_hi_b, ub_lo);
            ub_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(m1_hi.b16x4[1], dy_hi_b, ub_hi);
            prim::wait_lgkmcnt<0>();
            dv_lo_b = detail::pack_f32x4_bf16(pk_mul4_v(ub_lo, beta_lo));
            dv_hi_b = detail::pack_f32x4_bf16(pk_mul4_v(ub_hi, beta_hi));
        }
        prim::wait_vmcnt<0>();
        prim::wait_lgkmcnt<0, true>();

        // ====================================================================
        // Phase 3: Y in lds.a.mls, raw dO STILL in lds.b.mls, R already in regs!
        //   - ALL 8 waves: 4-stream interleaved DPP + 16B ds_write_b128!
        //   - Waves 0..3: dS_qk = lower((scale*dO) @ Y^T) * Gamma -> lds.mat0 (swiz32)
        // ====================================================================
        {
            const Bf16x8 y0 = bwd_ds_read_matrix_format_bf16_gfx938<0>(lds.a.mls[v_tile_idx]);
            const Bf16x8 y1 = bwd_ds_read_matrix_format_bf16_gfx938<1024>(lds.a.mls[v_tile_idx]);
            vec4_fp32 db_lo = pk_mul4_v(ub_lo, detail::unpack_bf16x4_f32(r_lo_pf));
            dpp_row_sum4_16_to_r0(reinterpret_cast<float (&)[4]>(db_lo));
            if (r == 0) __builtin_memcpy(&lds.mat1.red8.b[wave][g * 4], &db_lo, 16u);
            vec4_fp32 db_hi = pk_mul4_v(ub_hi, detail::unpack_bf16x4_f32(r_hi_pf));
            dpp_row_sum4_16_to_r0(reinterpret_cast<float (&)[4]>(db_hi));
            if (r == 0) __builtin_memcpy(&lds.mat1.red8.b[wave][16 + g * 4], &db_hi, 16u);
            prim::wait_lgkmcnt<0>();
            vec4_fp32 hy_lo = pk_mul4_v(dyh_lo, detail::unpack_bf16x4_f32((v_tile_sub == 0) ? y0.b16x4[0] : y0.b16x4[1]));
            dpp_row_sum4_16_to_r0(reinterpret_cast<float (&)[4]>(hy_lo));
            if (r == 0) __builtin_memcpy(&lds.mat1.red8.a[wave][g * 4], &hy_lo, 16u);
            vec4_fp32 hy_hi = pk_mul4_v(dyh_hi, detail::unpack_bf16x4_f32((v_tile_sub == 0) ? y1.b16x4[0] : y1.b16x4[1]));
            dpp_row_sum4_16_to_r0(reinterpret_cast<float (&)[4]>(hy_hi));
            if (r == 0) __builtin_memcpy(&lds.mat1.red8.a[wave][16 + g * 4], &hy_hi, 16u);
        }
        prim::sched_barrier();
        if (wave < 4) {
            const int l_p3 = no_licm_i32(lane_init);
            const int r_p3 = l_p3 & 15;
            const int g_p3 = l_p3 >> 4;
            const int tr_m = (wave == 1 || wave == 2) ? 1 : 0;
            const int tc_m = (wave == 2 || wave == 3) ? 1 : 0;
            const int ii = tr_m * 16 + r_p3;
            const int jj0 = tc_m * 16 + g_p3 * 4;
            vec2_uint su_pf{0u, 0u};
            if (wave < 3 && ii < valid_rows && ii > jj0) {
                const std::uint16_t* s_chunk =
                    BWD_KARG(dev_args, BwdCoreArgs, s_qk_ptr) + (c_glob * static_cast<std::int64_t>(nqh) + hq) * 1024LL;
                su_pf = global_load_v2u(s_chunk + static_cast<std::uint32_t>(ii * 32 + jj0));
            }
            vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
            if (wave < 3 && scale_val != 0.0F) {
                Bf16x8 a_cur = bwd_read_mls_t_a_gfx938(lds.b.mls[0], tr_m, l_p3);
                Bf16x8 b_cur = bwd_read_mls_t_a_gfx938(lds.a.mls[0], tc_m, l_p3);
#pragma unroll
                for (int wt = 0; wt < 4; ++wt) {
                    Bf16x8 a_nxt{}, b_nxt{};
                    if (wt + 1 < 4) {
                        a_nxt = bwd_read_mls_t_a_gfx938(lds.b.mls[wt + 1], tr_m, l_p3);
                        b_nxt = bwd_read_mls_t_a_gfx938(lds.a.mls[wt + 1], tc_m, l_p3);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    acc = detail::mmac_bf16(a_cur.b16x4[0], b_cur.b16x4[0], acc);
                    acc = detail::mmac_bf16(a_cur.b16x4[1], b_cur.b16x4[1], acc);
                    a_cur = a_nxt;
                    b_cur = b_nxt;
                }
            }
            vec4_bf16 out_b{0u, 0u, 0u, 0u};
            float m_val[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            prim::wait_vmcnt<0>();
            if (wave < 3 && ii < valid_rows) {
                vec4_bf16 s_vec{0u, 0u, 0u, 0u};
                if (ii > jj0) __builtin_memcpy(&s_vec, &su_pf, 8u);
                const vec4_fp32 s_f = detail::unpack_bf16x4_f32(s_vec);
                vec4_fp32 gj4{};
                __builtin_memcpy(&gj4, &lds.u_gl2.g_l2[jj0], 16u);
                const float gi = lds.u_gl2.g_l2[ii];
                vec4_fp32 out_f{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int jj = jj0 + j;
                    const float v = (scale_val * acc[j]) * prim::fast_exp2f(gi - gj4[j]);
                    out_f[j] = (ii >= jj) ? v : 0.0F;
                    m_val[j] = (ii > jj) ? (v * s_f[j]) : 0.0F;
                }
                out_b = detail::pack_f32x4_bf16(out_f);
            }
            __builtin_memcpy(&lds.mat0[tr_m][bwd_swiz32_elem_blk4(r_p3, tc_m * 4 + g_p3)], &out_b, 8u);
            if (wave < 3) {
                float rsum = (m_val[0] + m_val[1]) + (m_val[2] + m_val[3]);
                rsum += prim::shfl_swap_f32<16>(rsum);
                rsum += prim::shfl_xor_f32(rsum, 32);
                if (g_p3 == 0) {
                    if (wave == 0) lds.m_dot_net[r_p3] = rsum;
                    else if (wave == 1) lds.m_dot_net[16 + r_p3] = rsum;
                    else lds.u_mt.m_tmp[0][r_p3] = rsum;
                }
                dpp_row_sum4_16_to_r0(m_val);
                if (r_p3 == 0) __builtin_memcpy(&lds.u_mt.m_tmp[1 + wave][g_p3 * 4], &m_val[0], 16u);
            }
        }
        prim::wait_lgkmcnt<0, true>();

        // ====================================================================
        // Phase 4: Wave 0 finalizes dyh_y_tot, dbeta, & dS_qk m_dot_net while
        //          ALL 8 waves stage dV -> lds.b.mls; then 0.0%-BC dV store & dS_kk!
        // ====================================================================
        if (wave == 0 && lane < 32) {
            const float hy =
                ((lds.mat1.red8.a[0][lane] + lds.mat1.red8.a[1][lane]) +
                 (lds.mat1.red8.a[2][lane] + lds.mat1.red8.a[3][lane])) +
                ((lds.mat1.red8.a[4][lane] + lds.mat1.red8.a[5][lane]) +
                 (lds.mat1.red8.a[6][lane] + lds.mat1.red8.a[7][lane]));
            lds.u_bet.dyh_y_tot[lane] = hy;
            if (lane < valid_rows) {
                const float db_sum =
                    ((lds.mat1.red8.b[0][lane] + lds.mat1.red8.b[1][lane]) +
                     (lds.mat1.red8.b[2][lane] + lds.mat1.red8.b[3][lane])) +
                    ((lds.mat1.red8.b[4][lane] + lds.mat1.red8.b[5][lane]) +
                     (lds.mat1.red8.b[6][lane] + lds.mat1.red8.b[7][lane]));
                global_store_f32(
                    BWD_KARG(dev_args, BwdCoreArgs, dbeta_ptr) + tok0 * static_cast<std::int64_t>(nvh) + hv +
                    static_cast<std::uint32_t>(lane * nvh),
                    db_sum);
            }
            float mn = lds.m_dot_net[lane];
            if (lane < 16) {
                mn -= (lds.u_mt.m_tmp[1][lane] + lds.u_mt.m_tmp[2][lane]);
            } else {
                mn += lds.u_mt.m_tmp[0][lane - 16] - lds.u_mt.m_tmp[3][lane - 16];
            }
            lds.m_dot_net[lane] = mn;
        }
        write_16v32t_to_mls_tile_938(lds.b.u32[v_tile_idx], v_tile_sub, lane, dv_lo_b, dv_hi_b);
        prim::wait_lgkmcnt<0, true>();

        // 0.00%-BC ds_read_b128 + 64B full-cache-line global_store_v4u for dV!
        {
            const int l_dv = no_licm_i32(lane_init);
            const int row_s = tr * 16 + (l_dv >> 2);
            const int c8_s = l_dv & 3;
            if (row_s < valid_rows) {
                vec4_uint dvu4{};
                __builtin_memcpy(&dvu4, &lds.b.mls[tc][row_s * 32 + c8_s * 8], 16u);
                prim::wait_lgkmcnt<0>();
                global_store_v4u(
                    BWD_KARG(dev_args, BwdCoreArgs, dv_ptr) + v_chunk_off +
                    static_cast<std::uint32_t>(row_s * v_stride + tc * 32 + c8_s * 8),
                    dvu4);
            }
        }
        if (wave < 4) {
            prim::sched_barrier();
            const int l_p4 = no_licm_i32(lane_init);
            const int r_p4 = l_p4 & 15;
            const int g_p4 = l_p4 >> 4;
            const int tr_m = (wave == 1 || wave == 2) ? 1 : 0;
            const int tc_m = (wave == 2 || wave == 3) ? 1 : 0;
            const int ii = tr_m * 16 + r_p4;
            const int jj0 = tc_m * 16 + g_p4 * 4;
            vec2_uint su_pf{0u, 0u};
            if (wave < 3 && ii < valid_rows && ii > jj0) {
                const std::uint16_t* s_chunk =
                    BWD_KARG(dev_args, BwdCoreArgs, s_kk_ptr) + (c_glob * static_cast<std::int64_t>(nqh) + hq) * 1024LL;
                su_pf = global_load_v2u(s_chunk + static_cast<std::uint32_t>(ii * 32 + jj0));
            }
            vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
            if (wave < 3) {
                Bf16x8 a_cur = bwd_read_mls_t_a_gfx938(lds.b.mls[0], tr_m, l_p4);
                Bf16x8 b_cur = bwd_read_mls_t_a_gfx938(lds.a.mls[0], tc_m, l_p4);
#pragma unroll
                for (int wt = 0; wt < 4; ++wt) {
                    Bf16x8 a_nxt{}, b_nxt{};
                    if (wt + 1 < 4) {
                        a_nxt = bwd_read_mls_t_a_gfx938(lds.b.mls[wt + 1], tr_m, l_p4);
                        b_nxt = bwd_read_mls_t_a_gfx938(lds.a.mls[wt + 1], tc_m, l_p4);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    acc = detail::mmac_bf16(a_cur.b16x4[0], b_cur.b16x4[0], acc);
                    acc = detail::mmac_bf16(a_cur.b16x4[1], b_cur.b16x4[1], acc);
                    a_cur = a_nxt;
                    b_cur = b_nxt;
                }
            }
            vec4_bf16 out_b{0u, 0u, 0u, 0u};
            float m_val[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            prim::wait_vmcnt<0>();
            if (wave < 3 && ii < valid_rows) {
                vec4_bf16 s_vec{0u, 0u, 0u, 0u};
                if (ii > jj0) __builtin_memcpy(&s_vec, &su_pf, 8u);
                const vec4_fp32 s_f = detail::unpack_bf16x4_f32(s_vec);
                vec4_fp32 gj4{};
                __builtin_memcpy(&gj4, &lds.u_gl2.g_l2[jj0], 16u);
                const float gi = lds.u_gl2.g_l2[ii];
                vec4_fp32 out_f{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int jj = jj0 + j;
                    const bool gt = (ii > jj);
                    const float v = (-acc[j]) * prim::fast_exp2f(gi - gj4[j]);
                    out_f[j] = gt ? v : 0.0F;
                    m_val[j] = gt ? (v * s_f[j]) : 0.0F;
                }
                out_b = detail::pack_f32x4_bf16(out_f);
            }
            __builtin_memcpy(&lds.mat1.m[tr_m][bwd_swiz32_elem_blk4(r_p4, tc_m * 4 + g_p4)], &out_b, 8u);
            if (wave < 3) {
                float rsum = (m_val[0] + m_val[1]) + (m_val[2] + m_val[3]);
                rsum += prim::shfl_swap_f32<16>(rsum);
                rsum += prim::shfl_xor_f32(rsum, 32);
                if (g_p4 == 0) {
                    if (wave == 0) lds.m_dot_net[r_p4] += rsum;
                    else if (wave == 1) lds.m_dot_net[16 + r_p4] += rsum;
                    else lds.u_mt.m_tmp[0][r_p4] = rsum;
                }
                dpp_row_sum4_16_to_r0(m_val);
                if (r_p4 == 0) __builtin_memcpy(&lds.u_mt.m_tmp[1 + wave][g_p4 * 4], &m_val[0], 16u);
            }
        }
        prim::wait_lgkmcnt<0, true>();

        // ====================================================================
        // Step 5a: dK_h = delta * (Y @ dH^T) — Y is STILL in lds.a.mls[0..3]!
        //          Overlaps H_ckpt[0] 16B/thr coalesced prefetch behind Step 5a!
        //          Wave 0 overlaps deterministic dS_kk m_dot_net update!
        // ====================================================================
        prim::sched_barrier();
        const int lane5 = no_licm_i32(lane_init);
        const int r5 = lane5 & 15;
        const int g5 = lane5 >> 4;
        const std::uint16_t* h_chunk =
            BWD_KARG(dev_args, BwdCoreArgs, h_ckpt_ptr) + (c_glob * static_cast<std::int64_t>(nvh) + hv) * 16384LL;
        const int pf_row5 = tr * 16 + (lane5 >> 2);
        const int pf_c8_5 = lane5 & 3;
        const std::uint16_t* h_pf_ptr =
            h_chunk + static_cast<std::uint32_t>(pf_row5 * 128 + tc * 32 + pf_c8_5 * 8);
        // Prefetch H_ckpt[0] ([32_V, 128_K] = 8 KiB = 16 B/thr, 64B-coalesced, 0.00%-BC ds_write_b128!)
        vec4_uint h_pf = global_load_v4u(h_pf_ptr);
        if (wave == 0 && lane5 < 32) {
            float mn = lds.m_dot_net[lane5];
            if (lane5 < 16) {
                mn -= (lds.u_mt.m_tmp[1][lane5] + lds.u_mt.m_tmp[2][lane5]);
            } else {
                mn += lds.u_mt.m_tmp[0][lane5 - 16] - lds.u_mt.m_tmp[3][lane5 - 16];
            }
            lds.m_dot_net[lane5] = mn;
        }
        vec4_fp32 dkh0{0.0F, 0.0F, 0.0F, 0.0F}, dkh1{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll 1
        for (int vb = 0; vb < 4; ++vb) {
            if (vb > 0) prim::s_barrier();
            if (v_tile_idx == vb) {
                const int l_5a = no_licm_i32(lane_init);
                const int r_5a = l_5a & 15;
                const int g_5a = l_5a >> 4;
#pragma unroll
                for (int wt = 0; wt < 4; ++wt) {
                    const vec4_bf16 b0 = detail::pack_f32x4_bf16(dht_reg[wt * 2]);
                    const vec4_bf16 b1 = detail::pack_f32x4_bf16(dht_reg[wt * 2 + 1]);
                    __builtin_memcpy(&lds.b.s128[v_tile_sub][bwd_swiz128_elem_blk4(r_5a, wt * 8 + g_5a)], &b0, 8u);
                    __builtin_memcpy(&lds.b.s128[v_tile_sub][bwd_swiz128_elem_blk4(r_5a, wt * 8 + 4 + g_5a)], &b1, 8u);
                }
            }
            prim::wait_lgkmcnt<0, true>();
            const Bf16x8 ya = bwd_read_mls_t_a_gfx938(lds.a.mls[vb], tr, lane5);
            const Bf16x8 dh0 = bwd_read_m32x16_swiz128(lds.b.s128[0], tc, lane5);
            const Bf16x8 dh1 = bwd_read_m32x16_swiz128(lds.b.s128[1], tc, lane5);
            prim::wait_lgkmcnt<1>();
            dkh0 = detail::mmac_bf16(ya.b16x4[0], dh0.b16x4[0], dkh0);
            dkh1 = detail::mmac_bf16(ya.b16x4[0], dh0.b16x4[1], dkh1);
            prim::wait_lgkmcnt<0>();
            dkh0 = detail::mmac_bf16(ya.b16x4[1], dh1.b16x4[0], dkh0);
            dkh1 = detail::mmac_bf16(ya.b16x4[1], dh1.b16x4[1], dkh1);
        }
        const int row_t = tr * 16 + r5;
        {
            const float del_r = lds.u_del.delta[row_t];
            const vec2_fp32 del2{del_r, del_r};
            dkh0 = detail::pk_mul4_s(dkh0, del2);
            dkh1 = detail::pk_mul4_s(dkh1, del2);
        }

        // ====================================================================
        // Step 5b: dQ_s = gamma*(s*dO @ H^T), dK_w = -gamma*(dV @ H^T), anchor = <dH^T, H^T>
        //          Software-pipelined H_ckpt[vb+1] & Step-6 Q prefetch in h_pf (4 VGPRs),
        //          0.00%-BC ds_write_b128 + 0.00%-BC swiz64 for dO/dV!
        // ====================================================================
        vec4_fp32 dqs0{0.0F, 0.0F, 0.0F, 0.0F}, dqs1{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 dkw0{0.0F, 0.0F, 0.0F, 0.0F}, dkw1{0.0F, 0.0F, 0.0F, 0.0F};
        float anchor_acc = 0.0F;
        std::uint32_t* do_sw64 = &lds.a.u32[0][0];  // [32_T][32_u32] = 4 KiB
        std::uint32_t* dv_sw64 = &lds.a.u32[2][0];  // [32_T][32_u32] = 4 KiB
#pragma unroll 1
        for (int vh = 0; vh < 2; ++vh) {
            prim::s_barrier();
            if ((wave >> 2) == vh) {
                const int col_base_u32 = (wave & 3) * 8;
                write_16v32t_to_swiz64_938(do_sw64, col_base_u32, lane5, do_lo_b, do_hi_b);
                write_16v32t_to_swiz64_938(dv_sw64, col_base_u32, lane5, dv_lo_b, dv_hi_b);
            }
            prim::wait_vmcnt<0>();
            __builtin_memcpy(&lds.b.mls[tc][pf_row5 * 32 + pf_c8_5 * 8], &h_pf, 16u);
            // Issue H_ckpt[vh*2 + 1] prefetch overlapped behind sub_v=0 compute!
            h_pf = global_load_v4u(h_pf_ptr + (vh * 2 + 1) * 4096);
            prim::wait_lgkmcnt<0, true>();

#pragma unroll 1
            for (int sub_v = 0; sub_v < 2; ++sub_v) {
                const int vb = vh * 2 + sub_v;
                if (sub_v == 1) {
                    prim::s_barrier();
                    prim::wait_vmcnt<0>();
                    __builtin_memcpy(&lds.b.mls[tc][pf_row5 * 32 + pf_c8_5 * 8], &h_pf, 16u);
                    if (vh == 0) {
                        // Prefetch H_ckpt[2] behind vb=1 compute!
                        h_pf = global_load_v4u(h_pf_ptr + 8192);
                    } else {
                        // Prefetch Step-6 Q behind vb=3 compute + anchor + gamma scaling!
                        if (pf_row5 < valid_rows) {
                            h_pf = global_load_v4u(
                                BWD_KARG(dev_args, BwdCoreArgs, q_ptr) + qk_chunk_off +
                                static_cast<std::uint32_t>(pf_row5 * qk_stride + tc * 32 + pf_c8_5 * 8));
                        } else {
                            h_pf = vec4_uint{0u, 0u, 0u, 0u};
                        }
                    }
                    prim::wait_lgkmcnt<0, true>();
                }
                prim::sched_barrier();
                {
                    const int sv_xor = sub_v << 4;
                    const int off_c0 = row_t * 32 + (swiz64_u32_col(r5, g5 * 2) ^ sv_xor);
                    vec4_bf16 ado0{}, adv0{};
                    __builtin_memcpy(&ado0, &do_sw64[off_c0], 8u);
                    __builtin_memcpy(&adv0, &dv_sw64[off_c0], 8u);
                    const Bf16x8 h0 = bwd_ds_read_matrix_format_bf16_gfx938<0>(lds.b.mls[tc]);
                    prim::wait_lgkmcnt<0>();
                    dqs0 = detail::mmac_bf16(ado0, h0.b16x4[0], dqs0);
                    dqs1 = detail::mmac_bf16(ado0, h0.b16x4[1], dqs1);
                    dkw0 = detail::mmac_bf16(adv0, h0.b16x4[0], dkw0);
                    dkw1 = detail::mmac_bf16(adv0, h0.b16x4[1], dkw1);
                }
                prim::sched_barrier();
                {
                    const int sv_xor = sub_v << 4;
                    const int off_c1 = row_t * 32 + (swiz64_u32_col(r5, 8 + g5 * 2) ^ sv_xor);
                    vec4_bf16 ado1{}, adv1{};
                    __builtin_memcpy(&ado1, &do_sw64[off_c1], 8u);
                    __builtin_memcpy(&adv1, &dv_sw64[off_c1], 8u);
                    const Bf16x8 h1 = bwd_ds_read_matrix_format_bf16_gfx938<1024>(lds.b.mls[tc]);
                    prim::wait_lgkmcnt<0>();
                    dqs0 = detail::mmac_bf16(ado1, h1.b16x4[0], dqs0);
                    dqs1 = detail::mmac_bf16(ado1, h1.b16x4[1], dqs1);
                    dkw0 = detail::mmac_bf16(adv1, h1.b16x4[0], dkw0);
                    dkw1 = detail::mmac_bf16(adv1, h1.b16x4[1], dkw1);
                }
                prim::sched_barrier();

                if (v_tile_idx == vb) {
                    vec2_fp32 anc2{0.0F, 0.0F};
#pragma unroll
                    for (int wt = 0; wt < 4; ++wt) {
                        const Bf16x8 ht_cur = bwd_read_mls_t_a_gfx938(lds.b.mls[wt], v_tile_sub, lane5);
                        prim::wait_lgkmcnt<0>();
                        const vec4_fp32 hf0 = detail::unpack_bf16x4_f32(ht_cur.b16x4[0]);
                        const vec4_fp32 d0 = dht_reg[wt * 2];
                        anc2 = detail::pk_fma_f32(vec2_fp32{d0[0], d0[1]}, vec2_fp32{hf0[0], hf0[1]}, anc2);
                        anc2 = detail::pk_fma_f32(vec2_fp32{d0[2], d0[3]}, vec2_fp32{hf0[2], hf0[3]}, anc2);
                        const vec4_fp32 hf1 = detail::unpack_bf16x4_f32(ht_cur.b16x4[1]);
                        const vec4_fp32 d1 = dht_reg[wt * 2 + 1];
                        anc2 = detail::pk_fma_f32(vec2_fp32{d1[0], d1[1]}, vec2_fp32{hf1[0], hf1[1]}, anc2);
                        anc2 = detail::pk_fma_f32(vec2_fp32{d1[2], d1[3]}, vec2_fp32{hf1[2], hf1[3]}, anc2);
                    }
                    anchor_acc += anc2[0] + anc2[1];
                }
            }
        }
        anchor_acc = prim::warp_sum_64(anchor_acc);
        if (lane5 == 0) lds.anchor_w[wave] = anchor_acc;
        const float gam_r = lds.gamma[row_t];
        {
            const vec2_fp32 gam2{gam_r, gam_r};
            const vec2_fp32 ngam2{-gam_r, -gam_r};
            dqs0 = detail::pk_mul4_s(dqs0, gam2);
            dqs1 = detail::pk_mul4_s(dqs1, gam2);
            dkw0 = detail::pk_mul4_s(dkw0, ngam2);
            dkw1 = detail::pk_mul4_s(dkw1, ngam2);
        }
        prim::s_barrier();

        // ====================================================================
        // Step 6: Stage prefetched Q -> lds.a.mls, load L2-hot K -> lds.b.mls
        //         -> deterministic dqk_dot, dQ, dK!
        // ====================================================================
        const int lane6 = no_licm_i32(lane_init);
        const int r6 = lane6 & 15;
        const int g6 = lane6 >> 4;
        const int row_t6 = tr * 16 + r6;
        const int pf_row6 = tr * 16 + (lane6 >> 2);
        const int pf_c8_6 = lane6 & 3;
        prim::wait_vmcnt<0>();
        __builtin_memcpy(&lds.a.mls[tc][pf_row6 * 32 + pf_c8_6 * 8], &h_pf, 16u);
        load_32x128_to_mls_t_938(
            lds.b.mls, BWD_KARG(dev_args, BwdCoreArgs, k_ptr) + qk_chunk_off,
            qk_stride, valid_rows, ptrs_aligned16, wave, lane6, 4, 8);
        prim::wait_vmcnt<0>();
        prim::wait_lgkmcnt<0, true>();

        {
            const Bf16x8 q01 = bwd_read_mls_t_a_gfx938(lds.a.mls[tc], tr, lane6);
            const Bf16x8 k01 = bwd_read_mls_t_a_gfx938(lds.b.mls[tc], tr, lane6);
            prim::wait_lgkmcnt<0>();
            const vec4_fp32 q0f = detail::unpack_bf16x4_f32(q01.b16x4[0]);
            const vec4_fp32 q1f = detail::unpack_bf16x4_f32(q01.b16x4[1]);
            const vec4_fp32 k0f = detail::unpack_bf16x4_f32(k01.b16x4[0]);
            const vec4_fp32 k1f = detail::unpack_bf16x4_f32(k01.b16x4[1]);
            vec2_fp32 dot2{0.0F, 0.0F};
            dot2 = detail::pk_fma_f32(vec2_fp32{dqs0[0], dqs0[1]}, vec2_fp32{q0f[0], q0f[1]}, dot2);
            dot2 = detail::pk_fma_f32(vec2_fp32{dqs0[2], dqs0[3]}, vec2_fp32{q0f[2], q0f[3]}, dot2);
            dot2 = detail::pk_fma_f32(vec2_fp32{dqs1[0], dqs1[1]}, vec2_fp32{q1f[0], q1f[1]}, dot2);
            dot2 = detail::pk_fma_f32(vec2_fp32{dqs1[2], dqs1[3]}, vec2_fp32{q1f[2], q1f[3]}, dot2);
            dot2 = detail::pk_fma_f32(vec2_fp32{dkw0[0], dkw0[1]}, vec2_fp32{k0f[0], k0f[1]}, dot2);
            dot2 = detail::pk_fma_f32(vec2_fp32{dkw0[2], dkw0[3]}, vec2_fp32{k0f[2], k0f[3]}, dot2);
            dot2 = detail::pk_fma_f32(vec2_fp32{dkw1[0], dkw1[1]}, vec2_fp32{k1f[0], k1f[1]}, dot2);
            dot2 = detail::pk_fma_f32(vec2_fp32{dkw1[2], dkw1[3]}, vec2_fp32{k1f[2], k1f[3]}, dot2);
            float dot = dot2[0] + dot2[1];
            dkh0 = detail::pk_add4(dkh0, dkw0);
            dkh1 = detail::pk_add4(dkh1, dkw1);
            dot += prim::shfl_swap_f32<16>(dot);
            dot += prim::shfl_xor_f32(dot, 32);
            if (g6 == 0) {
                if (tc == 0) lds.u_del.dqk0[row_t6] = dot;
                else if (tc == 1) lds.u_gl2.dqk1[row_t6] = dot;
                else lds.u_mt.dqk23[tc - 2][row_t6] = dot;
            }
        }

        {
            const bool gqa1 = (nqh == nvh);
            const int dq_stride = (gqa1 ? nqh : nvh) * 128;
            const std::int64_t dq_chunk_off =
                tok0 * static_cast<std::int64_t>(dq_stride) + static_cast<std::int64_t>(gqa1 ? hq : hv) * 128LL;
            // dS_qk (mat0) is lower-triangular -> skip dead kt=1 (cols 16..31) when tr==0!
            vec4_bf16 ma0{};
            __builtin_memcpy(&ma0, &lds.mat0[tr][bwd_swiz32_elem_blk4(r6, g6)], 8u);
            const Bf16x8 rb0 = bwd_ds_read_matrix_format_bf16_gfx938<0>(lds.b.mls[tc]);
            vec4_fp32 dqi0{0.0F, 0.0F, 0.0F, 0.0F}, dqi1{0.0F, 0.0F, 0.0F, 0.0F};
            if (tr == 1) {
                vec4_bf16 ma1{};
                __builtin_memcpy(&ma1, &lds.mat0[1][bwd_swiz32_elem_blk4(r6, 4 + g6)], 8u);
                const Bf16x8 rb1 = bwd_ds_read_matrix_format_bf16_gfx938<1024>(lds.b.mls[tc]);
                prim::wait_lgkmcnt<2>();
                dqi0 = detail::mmac_bf16(ma0, rb0.b16x4[0], dqi0);
                dqi1 = detail::mmac_bf16(ma0, rb0.b16x4[1], dqi1);
                prim::wait_lgkmcnt<0>();
                dqi0 = detail::mmac_bf16(ma1, rb1.b16x4[0], dqi0);
                dqi1 = detail::mmac_bf16(ma1, rb1.b16x4[1], dqi1);
            } else {
                prim::wait_lgkmcnt<0>();
                dqi0 = detail::mmac_bf16(ma0, rb0.b16x4[0], dqi0);
                dqi1 = detail::mmac_bf16(ma0, rb0.b16x4[1], dqi1);
            }
            vec4_bf16 dq_out0{0u, 0u, 0u, 0u}, dq_out1{0u, 0u, 0u, 0u};
            if (scale_val != 0.0F) {
                dq_out0 = detail::pack_f32x4_bf16(detail::pk_add4(dqs0, dqi0));
                dq_out1 = detail::pack_f32x4_bf16(detail::pk_add4(dqs1, dqi1));
            }
            store_bf16_16x32_coalesced_8b(
                BWD_KARG(dev_args, BwdCoreArgs, dq_dst_ptr) + dq_chunk_off,
                dq_stride, valid_rows, tr, tc, lane6, dq_out0, dq_out1);
            prim::sched_barrier();

            vec4_bf16 m1_lo0{}, m1_lo1{};
            __builtin_memcpy(&m1_lo0, &lds.mat1.m[tr][bwd_swiz32_elem_blk4(r6, g6)], 8u);
            __builtin_memcpy(&m1_lo1, &lds.mat1.m[tr][bwd_swiz32_elem_blk4(r6, 4 + g6)], 8u);
            vec4_fp32 dki0{0.0F, 0.0F, 0.0F, 0.0F}, dki1{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                // dS_qk^T is upper-triangular -> skip dead kt==0 when tr==1!
                const bool need_qkt = (kt == 1) || (tr == 0);
                Bf16x8 mt0{}, qb{};
                if (need_qkt) {
                    mt0 = bwd_read_m32x16_swiz32(lds.mat0[kt], lane6);
                    qb = (kt == 0)
                        ? bwd_ds_read_matrix_format_bf16_gfx938<0>(lds.a.mls[tc])
                        : bwd_ds_read_matrix_format_bf16_gfx938<1024>(lds.a.mls[tc]);
                }
                const Bf16x8 mt1 = bwd_read_m32x16_swiz32(lds.mat1.m[kt], lane6);
                const Bf16x8 kb = (kt == 0)
                    ? bwd_ds_read_matrix_format_bf16_gfx938<0>(lds.b.mls[tc])
                    : bwd_ds_read_matrix_format_bf16_gfx938<1024>(lds.b.mls[tc]);
                if (need_qkt) {
                    prim::wait_lgkmcnt<2>();
                    const vec4_bf16 a_qkt = (tr == 0) ? mt0.b16x4[0] : mt0.b16x4[1];
                    dki0 = detail::mmac_bf16(a_qkt, qb.b16x4[0], dki0);
                    dki1 = detail::mmac_bf16(a_qkt, qb.b16x4[1], dki1);
                }
                prim::wait_lgkmcnt<0>();
                const vec4_bf16 m1_hi = (tr == 0) ? mt1.b16x4[0] : mt1.b16x4[1];
                vec2_uint m1_lo_u{}, m1_hi_u{};
                if (kt == 0) __builtin_memcpy(&m1_lo_u, &m1_lo0, 8u);
                else __builtin_memcpy(&m1_lo_u, &m1_lo1, 8u);
                __builtin_memcpy(&m1_hi_u, &m1_hi, 8u);
                const vec2_uint a_kks_u{m1_lo_u[0] | m1_hi_u[0], m1_lo_u[1] | m1_hi_u[1]};
                vec4_bf16 a_kks{};
                __builtin_memcpy(&a_kks, &a_kks_u, 8u);
                dki0 = detail::mmac_bf16(a_kks, kb.b16x4[0], dki0);
                dki1 = detail::mmac_bf16(a_kks, kb.b16x4[1], dki1);
            }
            const vec4_bf16 dk_out0 = detail::pack_f32x4_bf16(detail::pk_add4(dkh0, dki0));
            const vec4_bf16 dk_out1 = detail::pack_f32x4_bf16(detail::pk_add4(dkh1, dki1));
            store_bf16_16x32_coalesced_8b(
                BWD_KARG(dev_args, BwdCoreArgs, dk_dst_ptr) + dq_chunk_off,
                dq_stride, valid_rows, tr, tc, lane6, dk_out0, dk_out1);
        }

        // Barrier ensures all deterministic dqk stores finished before Wave 0 finalizes dg!
        prim::wait_lgkmcnt<0, true>();

        // ====================================================================
        // Step 7 (ZERO BARRIERS!): Wave 0 finalizes dg, ALL 8 waves update
        //   dH^T = gamma_last * dH^T + (gamma*s*dO)^T @ Q - (gamma*dV)^T @ K
        // ====================================================================
        if (wave == 0 && lane6 < 32) {
            const bool in_b = (lane6 < valid_rows);
            float dg_tok = 0.0F;
            float h_tok = 0.0F;
            if (in_b) {
                const float dqk_s =
                    (lds.u_del.dqk0[lane6] + lds.u_gl2.dqk1[lane6]) +
                    (lds.u_mt.dqk23[0][lane6] + lds.u_mt.dqk23[1][lane6]);
                dg_tok = dqk_s + lds.m_dot_net[lane6];
                h_tok = lds.u_bet.dyh_y_tot[lane6];
            }
            const float suf_dg = detail::scan_suffix_32(dg_tok, lane6);
            const float pref_h = detail::scan_prefix_32(h_tok, lane6) - h_tok;
            const float anc = ((lds.anchor_w[0] + lds.anchor_w[1]) + (lds.anchor_w[2] + lds.anchor_w[3])) +
                              ((lds.anchor_w[4] + lds.anchor_w[5]) + (lds.anchor_w[6] + lds.anchor_w[7]));
            const float dg_final = fmaf(lds.gamma[valid_rows - 1], anc, pref_h + suf_dg);
            if (in_b) {
                global_store_f32(
                    BWD_KARG(dev_args, BwdCoreArgs, dg_ptr) + tok0 * static_cast<std::int64_t>(nvh) + hv +
                    static_cast<std::uint32_t>(lane6 * nvh),
                    dg_final);
            }
        }

        if (lc > 0 || BWD_KARG(dev_args, BwdCoreArgs, dh0_ptr) != nullptr) {
            vec4_fp32 gam_lo{}, gam_hi{};
            __builtin_memcpy(&gam_lo, &lds.gamma[g6 * 4], 16u);
            __builtin_memcpy(&gam_hi, &lds.gamma[16 + g6 * 4], 16u);
            const vec4_fp32 dof_lo = detail::unpack_bf16x4_f32(do_lo_b);
            const vec4_fp32 dof_hi = detail::unpack_bf16x4_f32(do_hi_b);
            const vec4_fp32 dvf_lo = detail::unpack_bf16x4_f32(dv_lo_b);
            const vec4_fp32 dvf_hi = detail::unpack_bf16x4_f32(dv_hi_b);
            const vec4_bf16 gdo_lo = detail::pack_f32x4_bf16(pk_mul4_v(dof_lo, gam_lo));
            const vec4_bf16 gdo_hi = detail::pack_f32x4_bf16(pk_mul4_v(dof_hi, gam_hi));
            const vec4_fp32 ngam_lo{-gam_lo[0], -gam_lo[1], -gam_lo[2], -gam_lo[3]};
            const vec4_fp32 ngam_hi{-gam_hi[0], -gam_hi[1], -gam_hi[2], -gam_hi[3]};
            const vec4_bf16 ngdv_lo = detail::pack_f32x4_bf16(pk_mul4_v(dvf_lo, ngam_lo));
            const vec4_bf16 ngdv_hi = detail::pack_f32x4_bf16(pk_mul4_v(dvf_hi, ngam_hi));

            const float gamma_last = lds.gamma[valid_rows - 1];
            const vec2_fp32 gl2{gamma_last, gamma_last};
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                dht_reg[kt] = detail::pk_mul4_s(dht_reg[kt], gl2);
            }
            Bf16x8 qt0_cur = bwd_ds_read_matrix_format_bf16_gfx938<0>(lds.a.mls[0]);
            Bf16x8 qt1_cur = bwd_ds_read_matrix_format_bf16_gfx938<1024>(lds.a.mls[0]);
            Bf16x8 kt0_cur = bwd_ds_read_matrix_format_bf16_gfx938<0>(lds.b.mls[0]);
            Bf16x8 kt1_cur = bwd_ds_read_matrix_format_bf16_gfx938<1024>(lds.b.mls[0]);
#pragma unroll
            for (int wt = 0; wt < 4; ++wt) {
                Bf16x8 qt0_nxt{}, qt1_nxt{}, kt0_nxt{}, kt1_nxt{};
                if (wt + 1 < 4) {
                    qt0_nxt = bwd_ds_read_matrix_format_bf16_gfx938<0>(lds.a.mls[wt + 1]);
                    qt1_nxt = bwd_ds_read_matrix_format_bf16_gfx938<1024>(lds.a.mls[wt + 1]);
                    kt0_nxt = bwd_ds_read_matrix_format_bf16_gfx938<0>(lds.b.mls[wt + 1]);
                    kt1_nxt = bwd_ds_read_matrix_format_bf16_gfx938<1024>(lds.b.mls[wt + 1]);
                    prim::wait_lgkmcnt<4>();
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                dht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(gdo_lo,  qt0_cur.b16x4[0], dht_reg[wt * 2]);
                dht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(gdo_lo,  qt0_cur.b16x4[1], dht_reg[wt * 2 + 1]);
                dht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(gdo_hi,  qt1_cur.b16x4[0], dht_reg[wt * 2]);
                dht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(gdo_hi,  qt1_cur.b16x4[1], dht_reg[wt * 2 + 1]);
                dht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(ngdv_lo, kt0_cur.b16x4[0], dht_reg[wt * 2]);
                dht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(ngdv_lo, kt0_cur.b16x4[1], dht_reg[wt * 2 + 1]);
                dht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(ngdv_hi, kt1_cur.b16x4[0], dht_reg[wt * 2]);
                dht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(ngdv_hi, kt1_cur.b16x4[1], dht_reg[wt * 2 + 1]);
                qt0_cur = qt0_nxt; qt1_cur = qt1_nxt;
                kt0_cur = kt0_nxt; kt1_cur = kt1_nxt;
            }
        }
        if (lc > 0) {
            prim::s_barrier();
        }
    }

    if (BWD_KARG(dev_args, BwdCoreArgs, dh0_ptr) != nullptr) {
        const int owner = lds_read_arg(lds.meta.owner);
        const int nvh = BWD_KARG(dev_args, BwdCoreArgs, num_value_heads);
        const int hv = lds_read_arg(lds.meta.hv);
        int dst_seq = owner;
        bool write_dh0 = true;
        if (BWD_KARG(dev_args, BwdCoreArgs, cp_enabled) != 0) {
            const int raw_seq = prim::readfirstlane(
                static_cast<int>(as_g1_const(BWD_KARG(dev_args, BwdCoreArgs, seg_to_raw_ptr))[owner]));
            const int first_seg = prim::readfirstlane(
                static_cast<int>(as_g1_const(BWD_KARG(dev_args, BwdCoreArgs, raw_to_seg_ptr))[raw_seq]));
            write_dh0 = (owner == first_seg);
            dst_seq = raw_seq;
        }
        if (write_dh0) {
            float* dh0_dst = BWD_KARG(dev_args, BwdCoreArgs, dh0_ptr) +
                (static_cast<std::int64_t>(dst_seq) * nvh + hv) * 16384LL;
            store_htreg_to_state_fp32_8w_938(
                dht_reg, dh0_dst, BWD_KARG(dev_args, BwdCoreArgs, state_v_first),
                wave_init, lane_init & 15, lane_init >> 4);
        }
    }
#elif defined(__gfx936__)
    // ========================================================================
    // Stage 3 (gfx936 Native 3blk/24w/CU): dH^T-resident Zero-Spill Core Engine
    //   - LDS = 21,456 B <= 21,504 B (3blk/24w/CU = 1,920w on 80-CU gfx936)
    //   - Zero MLS/lit_lts needed: 0%-BC swiz128/swiz64/swiz32 + software-pipelined
    //     H_ckpt[0..3] & Step-6 Q prefetch in h_pf (4 VGPRs)!
    // ========================================================================
    __shared__ BwdCoreHtLds938 lds;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_init = prim::readfirstlane(tid >> 6);
    const int lane_init = tid & 63;

    const int nvh_init = BWD_KARG(dev_args, BwdCoreArgs, num_value_heads);
    const int hv_init = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int owner_slot = prim::readfirstlane(static_cast<int>(blockIdx.y));
    if (hv_init >= nvh_init || owner_slot >= BWD_KARG(dev_args, BwdCoreArgs, num_owners)) return;

    if (tid == 0) {
        const int* order_p = BWD_KARG(dev_args, BwdCoreArgs, owner_order_ptr);
        const int owner = (order_p != nullptr) ? as_g1_const(order_p)[owner_slot] : owner_slot;
        const int nqh = BWD_KARG(dev_args, BwdCoreArgs, num_query_heads);
        std::int64_t left_i = 0, right_i = 0, c0_i = 0;
        int num_chunks_loc = 0;
        resolve_owner_bounds(
            owner,
            BWD_KARG(dev_args, BwdCoreArgs, is_varlen),
            BWD_KARG(dev_args, BwdCoreArgs, cp_enabled),
            BWD_KARG(dev_args, BwdCoreArgs, num_tokens),
            BWD_KARG(dev_args, BwdCoreArgs, cu_seqlens_ptr),
            BWD_KARG(dev_args, BwdCoreArgs, chunk_offsets_ptr),
            left_i, right_i, c0_i, num_chunks_loc);
        lds.meta.left = left_i;
        lds.meta.c0 = c0_i;
        lds.meta.seq_rem_total = right_i - left_i;
        lds.meta.owner = owner;
        lds.meta.hv = hv_init;
        lds.meta.hq = hv_init / (nvh_init / nqh);
        lds.meta.nqh = num_chunks_loc;
        lds.meta.nvh = nvh_init;
    }
    prim::wait_lgkmcnt<0, true>();

    const int num_chunks_loop = lds_read_arg(lds.meta.nqh);
    vec4_fp32 dht_reg[8];
    {
        const float* dht_base = BWD_KARG(dev_args, BwdCoreArgs, dht_ptr);
        const int owner = lds_read_arg(lds.meta.owner);
        const float* dht_src = (dht_base != nullptr)
            ? (dht_base + (static_cast<std::int64_t>(owner) * nvh_init + hv_init) * 16384LL)
            : nullptr;
        const int dht_v_first = (BWD_KARG(dev_args, BwdCoreArgs, cp_enabled) != 0)
            ? 0 : BWD_KARG(dev_args, BwdCoreArgs, state_v_first);
        load_state_fp32_to_htreg_8w_938(
            dht_reg, dht_src, dht_v_first, wave_init, lane_init & 15, lane_init >> 4);
    }
#pragma unroll 1
    for (int lc = num_chunks_loop - 1; lc >= 0; --lc) {
        int wave = wave_init;
        asm volatile("" : "+s"(wave));
        const int lane = no_licm_i32(lane_init);
        const int r = lane & 15;
        const int g = lane >> 4;
        const int tr = wave >> 2;
        const int tc = wave & 3;
        const int v_tile_idx = wave >> 1;
        const int v_tile_sub = wave & 1;

        const std::int64_t tok0 = lds_read_arg(lds.meta.left) + static_cast<std::int64_t>(lc) * 32LL;
        const std::int64_t c_glob = lds_read_arg(lds.meta.c0) + static_cast<std::int64_t>(lc);
        const std::int64_t rem = lds_read_arg(lds.meta.seq_rem_total) - static_cast<std::int64_t>(lc) * 32LL;
        const int valid_rows = (rem < 32LL) ? static_cast<int>(rem) : 32;
        const int nqh = BWD_KARG(dev_args, BwdCoreArgs, num_query_heads);
        const int nvh = BWD_KARG(dev_args, BwdCoreArgs, num_value_heads);
        const int hv = lds_read_arg(lds.meta.hv);
        const int hq = lds_read_arg(lds.meta.hq);
        const int qk_stride = nqh * 128;
        const int v_stride = nvh * 128;
        const std::int64_t qk_chunk_off = tok0 * static_cast<std::int64_t>(qk_stride) + static_cast<std::int64_t>(hq) * 128LL;
        const std::int64_t v_chunk_off = tok0 * static_cast<std::int64_t>(v_stride) + static_cast<std::int64_t>(hv) * 128LL;
        const float scale_val = BWD_KARG(dev_args, BwdCoreArgs, scale);

        // Phase 1A: Load K -> lds.a.s128, dO -> lds.b.s128 (256B coalesced, 0%-BC swiz128), ctrl
        load_32x128_8wave_to_lds_swiz128(
            lds.a.s128, BWD_KARG(dev_args, BwdCoreArgs, k_ptr) + qk_chunk_off,
            qk_stride, valid_rows, wave, lane);
        load_32x128_8wave_to_lds_swiz128(
            lds.b.s128, BWD_KARG(dev_args, BwdCoreArgs, dout_ptr) + v_chunk_off,
            v_stride, valid_rows, wave, lane);
        if (wave == 0) {
            float g_l2_w = 0.0F;
            float b_w = 0.0F;
            if (lane < valid_rows) {
                const std::int64_t gb_off = (tok0 + lane) * static_cast<std::int64_t>(nvh) + hv;
                g_l2_w = as_g1_const(BWD_KARG(dev_args, BwdCoreArgs, g_ptr))[gb_off] * detail::kLog2E;
                b_w = as_g1_const(BWD_KARG(dev_args, BwdCoreArgs, beta_ptr))[gb_off];
            }
            const float last_l2 = __int_as_float(
                __builtin_amdgcn_readlane(__float_as_int(g_l2_w), valid_rows - 1));
            if (lane < 32) {
                lds.u_gl2.g_l2[lane] = g_l2_w;
                lds.gamma[lane] = (lane < valid_rows) ? prim::fast_exp2f(g_l2_w) : 0.0F;
                lds.u_del.delta[lane] = (lane < valid_rows) ? prim::fast_exp2f(last_l2 - g_l2_w) : 0.0F;
                lds.u_bet.beta[lane] = b_w;
            }
        }
        prim::wait_vmcnt<0>();
        prim::wait_lgkmcnt<0, true>();

        // Phase 1B: Coalesced S_qk (waves 0..3) & A (waves 4..7) prefetched behind K @ dH!
        const int row_as = (wave & 3) * 8 + (lane >> 3);
        const int col4_as = lane & 7;
        const bool need_as = (row_as < valid_rows) && (row_as >= col4_as * 4);
        vec2_uint raw_as{0u, 0u};
        if (need_as) {
            if (wave < 4) {
                const std::uint16_t* sqk_chunk =
                    BWD_KARG(dev_args, BwdCoreArgs, s_qk_ptr) +
                    (c_glob * static_cast<std::int64_t>(nqh) + hq) * 1024LL;
                raw_as = global_load_v2u(sqk_chunk + static_cast<std::uint32_t>(row_as * 32 + col4_as * 4));
            } else {
                const std::uint16_t* a_chunk =
                    BWD_KARG(dev_args, BwdCoreArgs, a_ptr) +
                    (tok0 * static_cast<std::int64_t>(nvh) + hv) * 32LL;
                raw_as = global_load_v2u(a_chunk + static_cast<std::uint32_t>(row_as * nvh * 32 + col4_as * 4));
            }
        }

        vec4_fp32 dyh_lo{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 dyh_hi{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int wt = 0; wt < 4; ++wt) {
            vec4_bf16 dh0_b{}, dh1_b{};
            detail::mmac_2x_f32x4_to_contig_bf16x4(dht_reg[wt * 2], dht_reg[wt * 2 + 1], r, g, dh0_b, dh1_b);
            vec4_bf16 k00{}, k01{}, k10{}, k11{};
            __builtin_memcpy(&k00, &lds.a.s128[0][bwd_swiz128_elem_blk4(r, wt * 8 + g)], 8u);
            __builtin_memcpy(&k01, &lds.a.s128[0][bwd_swiz128_elem_blk4(r, wt * 8 + 4 + g)], 8u);
            __builtin_memcpy(&k10, &lds.a.s128[1][bwd_swiz128_elem_blk4(r, wt * 8 + g)], 8u);
            __builtin_memcpy(&k11, &lds.a.s128[1][bwd_swiz128_elem_blk4(r, wt * 8 + 4 + g)], 8u);
            prim::wait_lgkmcnt<2>();
            dyh_lo = prim::mmac_f32_16x16x16_bf16(dh0_b, k00, dyh_lo);
            dyh_lo = prim::mmac_f32_16x16x16_bf16(dh1_b, k01, dyh_lo);
            prim::wait_lgkmcnt<0>();
            dyh_hi = prim::mmac_f32_16x16x16_bf16(dh0_b, k10, dyh_hi);
            dyh_hi = prim::mmac_f32_16x16x16_bf16(dh1_b, k11, dyh_hi);
        }
        {
            const vec4_fp32 del_lo{
                lds.u_del.delta[g], lds.u_del.delta[g + 4],
                lds.u_del.delta[g + 8], lds.u_del.delta[g + 12]};
            const vec4_fp32 del_hi{
                lds.u_del.delta[16 + g], lds.u_del.delta[20 + g],
                lds.u_del.delta[24 + g], lds.u_del.delta[28 + g]};
            dyh_lo = pk_mul4_v(dyh_lo, del_lo);
            dyh_hi = pk_mul4_v(dyh_hi, del_hi);
        }

        vec4_bf16 do_lo_b{0u, 0u, 0u, 0u}, do_hi_b{0u, 0u, 0u, 0u};
        if (scale_val != 0.0F) {
            const Bf16x8 do0 = bwd_read_m32x16_swiz128(lds.b.s128[0], v_tile_idx, lane);
            const Bf16x8 do1 = bwd_read_m32x16_swiz128(lds.b.s128[1], v_tile_idx, lane);
            prim::wait_lgkmcnt<0>();
            const vec2_fp32 sc2{scale_val, scale_val};
            do_lo_b = detail::pack_f32x4_bf16(detail::pk_mul4_s(
                detail::unpack_bf16x4_f32((v_tile_sub == 0) ? do0.b16x4[0] : do0.b16x4[1]), sc2));
            do_hi_b = detail::pack_f32x4_bf16(detail::pk_mul4_s(
                detail::unpack_bf16x4_f32((v_tile_sub == 0) ? do1.b16x4[0] : do1.b16x4[1]), sc2));
        }

        {
            prim::wait_vmcnt<0>();
            vec4_bf16 out_b{0u, 0u, 0u, 0u};
            if (need_as) {
                vec4_bf16 raw_b{};
                __builtin_memcpy(&raw_b, &raw_as, 8u);
                const vec4_fp32 raw_f = detail::unpack_bf16x4_f32(raw_b);
                const float gq = lds.u_gl2.g_l2[row_as];
                vec4_fp32 gp4{};
                __builtin_memcpy(&gp4, &lds.u_gl2.g_l2[col4_as * 4], 16u);
                vec4_fp32 out_f{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int p_col = col4_as * 4 + j;
                    if (row_as >= p_col) {
                        out_f[j] = raw_f[j] * prim::fast_exp2f(gq - gp4[j]);
                    }
                }
                out_b = detail::pack_f32x4_bf16(out_f);
            }
            std::uint16_t (&mat_dst)[2][512] = (wave < 4) ? lds.mat0 : lds.mat1.m;
            __builtin_memcpy(
                &mat_dst[row_as >> 4][bwd_swiz32_elem_blk4(row_as & 15, col4_as)], &out_b, 8u);
        }
        prim::wait_lgkmcnt<0, true>();

        // Phase 2: Prefetch Y (256B coalesced -> lds.a.s128) & R (direct jump-4 32B-coalesced)
        //          overlapped behind 6 chained MMACs; raw dO stays untouched in lds.b.s128!
        const int pf_row2 = wave * 4 + g;
        vec4_uint y_pf{0u, 0u, 0u, 0u};
        if (pf_row2 < valid_rows) {
            y_pf = global_load_v4u(
                BWD_KARG(dev_args, BwdCoreArgs, dk_dst_ptr) + v_chunk_off +
                static_cast<std::uint32_t>(pf_row2 * v_stride + r * 8));
        }
        vec4_bf16 r_lo_pf{0u, 0u, 0u, 0u}, r_hi_pf{0u, 0u, 0u, 0u};
        {
            const std::uint32_t v_step4 = static_cast<std::uint32_t>(v_stride * 4);
            const std::uint16_t* r_p0 =
                BWD_KARG(dev_args, BwdCoreArgs, dq_dst_ptr) + v_chunk_off +
                static_cast<std::uint32_t>(g * v_stride + wave * 16 + r);
            const std::uint16_t* r_p1 = r_p0 + static_cast<std::uint32_t>(16 * v_stride);
            if (valid_rows == 32) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    r_lo_pf[j] = global_load_u16(r_p0 + static_cast<std::uint32_t>(j) * v_step4);
                    r_hi_pf[j] = global_load_u16(r_p1 + static_cast<std::uint32_t>(j) * v_step4);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int t0 = g + j * 4;
                    const int t1 = 16 + t0;
                    r_lo_pf[j] = (t0 < valid_rows) ? global_load_u16(r_p0 + static_cast<std::uint32_t>(j) * v_step4) : 0u;
                    r_hi_pf[j] = (t1 < valid_rows) ? global_load_u16(r_p1 + static_cast<std::uint32_t>(j) * v_step4) : 0u;
                }
            }
        }

        vec4_fp32 ub_lo{0.0F, 0.0F, 0.0F, 0.0F}, ub_hi{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_bf16 dv_lo_b{}, dv_hi_b{};
        {
            const Bf16x8 m0_lo = bwd_read_m32x16_swiz32(lds.mat0[0], lane);
            const Bf16x8 m0_hi = bwd_read_m32x16_swiz32(lds.mat0[1], lane);
            prim::wait_lgkmcnt<0>();
            vec4_fp32 dy_lo = prim::mmac_f32_16x16x16_bf16(do_lo_b, m0_lo.b16x4[0], dyh_lo);
            dy_lo = prim::mmac_f32_16x16x16_bf16(do_hi_b, m0_hi.b16x4[0], dy_lo);
            const vec4_fp32 dy_hi = prim::mmac_f32_16x16x16_bf16(do_hi_b, m0_hi.b16x4[1], dyh_hi);
            vec4_bf16 dy_lo_b{}, dy_hi_b{};
            detail::mmac_2x_f32x4_to_contig_bf16x4(dy_lo, dy_hi, r, g, dy_lo_b, dy_hi_b);
            prim::sched_barrier();

            const Bf16x8 m1_lo = bwd_read_m32x16_swiz32(lds.mat1.m[0], lane);
            const Bf16x8 m1_hi = bwd_read_m32x16_swiz32(lds.mat1.m[1], lane);
            const vec4_fp32 beta_lo{
                lds.u_bet.beta[g], lds.u_bet.beta[g + 4],
                lds.u_bet.beta[g + 8], lds.u_bet.beta[g + 12]};
            const vec4_fp32 beta_hi{
                lds.u_bet.beta[16 + g], lds.u_bet.beta[20 + g],
                lds.u_bet.beta[24 + g], lds.u_bet.beta[28 + g]};
            prim::wait_lgkmcnt<8>();
            ub_lo = prim::mmac_f32_16x16x16_bf16(dy_lo_b, m1_lo.b16x4[0], ub_lo);
            ub_lo = prim::mmac_f32_16x16x16_bf16(dy_hi_b, m1_hi.b16x4[0], ub_lo);
            ub_hi = prim::mmac_f32_16x16x16_bf16(dy_hi_b, m1_hi.b16x4[1], ub_hi);
            prim::wait_lgkmcnt<0>();
            detail::mmac_2x_f32x4_to_contig_bf16x4(
                pk_mul4_v(ub_lo, beta_lo), pk_mul4_v(ub_hi, beta_hi), r, g, dv_lo_b, dv_hi_b);
        }
        prim::wait_vmcnt<0>();
        __builtin_memcpy(&lds.a.s128[pf_row2 >> 4][bwd_swiz128_elem_blk8(pf_row2 & 15, r)], &y_pf, 16u);
        prim::wait_lgkmcnt<0, true>();

        // Phase 3: Y in lds.a.s128, raw dO STILL in lds.b.s128, R already in jump-4 regs!
        //   ZERO barriers between Phase 3A (dbeta, <dY^H, Y>) and Phase 3B (dS_qk)!
        {
            const Bf16x8 y0 = bwd_read_m32x16_swiz128(lds.a.s128[0], v_tile_idx, lane);
            const Bf16x8 y1 = bwd_read_m32x16_swiz128(lds.a.s128[1], v_tile_idx, lane);
            vec4_fp32 db_lo = pk_mul4_v(ub_lo, detail::unpack_bf16x4_f32(r_lo_pf));
            dpp_row_sum4_16_to_r0(reinterpret_cast<float (&)[4]>(db_lo));
            if (r == 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) lds.mat1.red8.b[wave][g + j * 4] = db_lo[j];
            }
            vec4_fp32 db_hi = pk_mul4_v(ub_hi, detail::unpack_bf16x4_f32(r_hi_pf));
            dpp_row_sum4_16_to_r0(reinterpret_cast<float (&)[4]>(db_hi));
            if (r == 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) lds.mat1.red8.b[wave][16 + g + j * 4] = db_hi[j];
            }
            prim::wait_lgkmcnt<0>();
            vec4_fp32 y0_j{}, y1_j{};
            contig_2x_bf16x4_to_jump_f32(
                (v_tile_sub == 0) ? y0.b16x4[0] : y0.b16x4[1],
                (v_tile_sub == 0) ? y1.b16x4[0] : y1.b16x4[1],
                r, g, y0_j, y1_j);
            vec4_fp32 hy_lo = pk_mul4_v(dyh_lo, y0_j);
            dpp_row_sum4_16_to_r0(reinterpret_cast<float (&)[4]>(hy_lo));
            if (r == 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) lds.mat1.red8.a[wave][g + j * 4] = hy_lo[j];
            }
            vec4_fp32 hy_hi = pk_mul4_v(dyh_hi, y1_j);
            dpp_row_sum4_16_to_r0(reinterpret_cast<float (&)[4]>(hy_hi));
            if (r == 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) lds.mat1.red8.a[wave][16 + g + j * 4] = hy_hi[j];
            }
        }
        prim::sched_barrier();
        if (wave < 4) {
            const int l_p3 = no_licm_i32(lane_init);
            const int r_p3 = l_p3 & 15;
            const int g_p3 = l_p3 >> 4;
            const int tr_m = (wave == 1 || wave == 2) ? 1 : 0;
            const int tc_m = (wave == 2 || wave == 3) ? 1 : 0;
            const int ii = tr_m * 16 + r_p3;
            const int jj0 = tc_m * 16 + g_p3 * 4;
            vec2_uint su_pf{0u, 0u};
            if (wave < 3 && ii < valid_rows && ii > jj0) {
                const std::uint16_t* s_chunk =
                    BWD_KARG(dev_args, BwdCoreArgs, s_qk_ptr) + (c_glob * static_cast<std::int64_t>(nqh) + hq) * 1024LL;
                su_pf = global_load_v2u(s_chunk + static_cast<std::uint32_t>(ii * 32 + jj0));
            }
            vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
            if (wave < 3 && scale_val != 0.0F) {
                vec4_bf16 a_cur{}, b_cur{};
                __builtin_memcpy(&a_cur, &lds.b.s128[tr_m][bwd_swiz128_elem_blk4(r_p3, g_p3)], 8u);
                __builtin_memcpy(&b_cur, &lds.a.s128[tc_m][bwd_swiz128_elem_blk4(r_p3, g_p3)], 8u);
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    vec4_bf16 a_nxt{}, b_nxt{};
                    if (kt + 1 < 8) {
                        __builtin_memcpy(&a_nxt, &lds.b.s128[tr_m][bwd_swiz128_elem_blk4(r_p3, (kt + 1) * 4 + g_p3)], 8u);
                        __builtin_memcpy(&b_nxt, &lds.a.s128[tc_m][bwd_swiz128_elem_blk4(r_p3, (kt + 1) * 4 + g_p3)], 8u);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    acc = prim::mmac_f32_16x16x16_bf16(a_cur, b_cur, acc);
                    a_cur = a_nxt;
                    b_cur = b_nxt;
                }
                acc = detail::jump_to_contig_f32x4(acc, r_p3, g_p3);
            }
            vec4_bf16 out_b{0u, 0u, 0u, 0u};
            float m_val[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            prim::wait_vmcnt<0>();
            if (wave < 3 && ii < valid_rows) {
                vec4_bf16 s_vec{0u, 0u, 0u, 0u};
                if (ii > jj0) __builtin_memcpy(&s_vec, &su_pf, 8u);
                const vec4_fp32 s_f = detail::unpack_bf16x4_f32(s_vec);
                vec4_fp32 gj4{};
                __builtin_memcpy(&gj4, &lds.u_gl2.g_l2[jj0], 16u);
                const float gi = lds.u_gl2.g_l2[ii];
                vec4_fp32 out_f{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int jj = jj0 + j;
                    const float v = (scale_val * acc[j]) * prim::fast_exp2f(gi - gj4[j]);
                    out_f[j] = (ii >= jj) ? v : 0.0F;
                    m_val[j] = (ii > jj) ? (v * s_f[j]) : 0.0F;
                }
                out_b = detail::pack_f32x4_bf16(out_f);
            }
            __builtin_memcpy(&lds.mat0[tr_m][bwd_swiz32_elem_blk4(r_p3, tc_m * 4 + g_p3)], &out_b, 8u);
            if (wave < 3) {
                float rsum = (m_val[0] + m_val[1]) + (m_val[2] + m_val[3]);
                rsum += prim::shfl_swap_f32<16>(rsum);
                rsum += prim::shfl_xor_f32(rsum, 32);
                if (g_p3 == 0) {
                    if (wave == 0) lds.m_dot_net[r_p3] = rsum;
                    else if (wave == 1) lds.m_dot_net[16 + r_p3] = rsum;
                    else lds.u_mt.m_tmp[0][r_p3] = rsum;
                }
                dpp_row_sum4_16_to_r0(m_val);
                if (r_p3 == 0) __builtin_memcpy(&lds.u_mt.m_tmp[1 + wave][g_p3 * 4], &m_val[0], 16u);
            }
        }
        prim::wait_lgkmcnt<0, true>();

        // Phase 4: Wave 0 finalizes dyh_y_tot/dbeta/m_dot_net; stage dV -> lds.b.s128 -> store dV + dS_kk!
        if (wave == 0 && lane < 32) {
            const float hy =
                ((lds.mat1.red8.a[0][lane] + lds.mat1.red8.a[1][lane]) +
                 (lds.mat1.red8.a[2][lane] + lds.mat1.red8.a[3][lane])) +
                ((lds.mat1.red8.a[4][lane] + lds.mat1.red8.a[5][lane]) +
                 (lds.mat1.red8.a[6][lane] + lds.mat1.red8.a[7][lane]));
            lds.u_bet.dyh_y_tot[lane] = hy;
            if (lane < valid_rows) {
                const float db_sum =
                    ((lds.mat1.red8.b[0][lane] + lds.mat1.red8.b[1][lane]) +
                     (lds.mat1.red8.b[2][lane] + lds.mat1.red8.b[3][lane])) +
                    ((lds.mat1.red8.b[4][lane] + lds.mat1.red8.b[5][lane]) +
                     (lds.mat1.red8.b[6][lane] + lds.mat1.red8.b[7][lane]));
                global_store_f32(
                    BWD_KARG(dev_args, BwdCoreArgs, dbeta_ptr) + tok0 * static_cast<std::int64_t>(nvh) + hv +
                    static_cast<std::uint32_t>(lane * nvh),
                    db_sum);
            }
            float mn = lds.m_dot_net[lane];
            if (lane < 16) {
                mn -= (lds.u_mt.m_tmp[1][lane] + lds.u_mt.m_tmp[2][lane]);
            } else {
                mn += lds.u_mt.m_tmp[0][lane - 16] - lds.u_mt.m_tmp[3][lane - 16];
            }
            lds.m_dot_net[lane] = mn;
        }
        write_16v32t_to_swiz128_936(lds.b.s128, wave, lane, dv_lo_b, dv_hi_b);
        prim::wait_lgkmcnt<0, true>();

        // 0.00%-BC ds_read_b128 + 64B full-cache-line global_store_v4u for dV!
        {
            const int l_dv = no_licm_i32(lane_init);
            const int row_in_t = l_dv >> 2;
            const int row_s = tr * 16 + row_in_t;
            const int c8_s = l_dv & 3;
            if (row_s < valid_rows) {
                vec4_uint dvu4{};
                __builtin_memcpy(&dvu4, &lds.b.s128[tr][bwd_swiz128_elem_blk8(row_in_t, tc * 4 + c8_s)], 16u);
                prim::wait_lgkmcnt<0>();
                global_store_v4u(
                    BWD_KARG(dev_args, BwdCoreArgs, dv_ptr) + v_chunk_off +
                    static_cast<std::uint32_t>(row_s * v_stride + tc * 32 + c8_s * 8),
                    dvu4);
            }
        }
        if (wave < 4) {
            prim::sched_barrier();
            const int l_p4 = no_licm_i32(lane_init);
            const int r_p4 = l_p4 & 15;
            const int g_p4 = l_p4 >> 4;
            const int tr_m = (wave == 1 || wave == 2) ? 1 : 0;
            const int tc_m = (wave == 2 || wave == 3) ? 1 : 0;
            const int ii = tr_m * 16 + r_p4;
            const int jj0 = tc_m * 16 + g_p4 * 4;
            vec2_uint su_pf{0u, 0u};
            if (wave < 3 && ii < valid_rows && ii > jj0) {
                const std::uint16_t* s_chunk =
                    BWD_KARG(dev_args, BwdCoreArgs, s_kk_ptr) + (c_glob * static_cast<std::int64_t>(nqh) + hq) * 1024LL;
                su_pf = global_load_v2u(s_chunk + static_cast<std::uint32_t>(ii * 32 + jj0));
            }
            vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
            if (wave < 3) {
                vec4_bf16 a_cur{}, b_cur{};
                __builtin_memcpy(&a_cur, &lds.b.s128[tr_m][bwd_swiz128_elem_blk4(r_p4, g_p4)], 8u);
                __builtin_memcpy(&b_cur, &lds.a.s128[tc_m][bwd_swiz128_elem_blk4(r_p4, g_p4)], 8u);
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    vec4_bf16 a_nxt{}, b_nxt{};
                    if (kt + 1 < 8) {
                        __builtin_memcpy(&a_nxt, &lds.b.s128[tr_m][bwd_swiz128_elem_blk4(r_p4, (kt + 1) * 4 + g_p4)], 8u);
                        __builtin_memcpy(&b_nxt, &lds.a.s128[tc_m][bwd_swiz128_elem_blk4(r_p4, (kt + 1) * 4 + g_p4)], 8u);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    acc = prim::mmac_f32_16x16x16_bf16(a_cur, b_cur, acc);
                    a_cur = a_nxt;
                    b_cur = b_nxt;
                }
                acc = detail::jump_to_contig_f32x4(acc, r_p4, g_p4);
            }
            vec4_bf16 out_b{0u, 0u, 0u, 0u};
            float m_val[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            prim::wait_vmcnt<0>();
            if (wave < 3 && ii < valid_rows) {
                vec4_bf16 s_vec{0u, 0u, 0u, 0u};
                if (ii > jj0) __builtin_memcpy(&s_vec, &su_pf, 8u);
                const vec4_fp32 s_f = detail::unpack_bf16x4_f32(s_vec);
                vec4_fp32 gj4{};
                __builtin_memcpy(&gj4, &lds.u_gl2.g_l2[jj0], 16u);
                const float gi = lds.u_gl2.g_l2[ii];
                vec4_fp32 out_f{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int jj = jj0 + j;
                    const bool gt = (ii > jj);
                    const float v = (-acc[j]) * prim::fast_exp2f(gi - gj4[j]);
                    out_f[j] = gt ? v : 0.0F;
                    m_val[j] = gt ? (v * s_f[j]) : 0.0F;
                }
                out_b = detail::pack_f32x4_bf16(out_f);
            }
            __builtin_memcpy(&lds.mat1.m[tr_m][bwd_swiz32_elem_blk4(r_p4, tc_m * 4 + g_p4)], &out_b, 8u);
            if (wave < 3) {
                float rsum = (m_val[0] + m_val[1]) + (m_val[2] + m_val[3]);
                rsum += prim::shfl_swap_f32<16>(rsum);
                rsum += prim::shfl_xor_f32(rsum, 32);
                if (g_p4 == 0) {
                    if (wave == 0) lds.m_dot_net[r_p4] += rsum;
                    else if (wave == 1) lds.m_dot_net[16 + r_p4] += rsum;
                    else lds.u_mt.m_tmp[0][r_p4] = rsum;
                }
                dpp_row_sum4_16_to_r0(m_val);
                if (r_p4 == 0) __builtin_memcpy(&lds.u_mt.m_tmp[1 + wave][g_p4 * 4], &m_val[0], 16u);
            }
        }
        prim::wait_lgkmcnt<0, true>();

        // Step 5a: dK_h = delta * (Y @ dH^T), overlapping H_ckpt[0] prefetch behind Step 5a!
        prim::sched_barrier();
        const int lane5 = no_licm_i32(lane_init);
        const int r5 = lane5 & 15;
        const int g5 = lane5 >> 4;
        const std::uint16_t* h_chunk =
            BWD_KARG(dev_args, BwdCoreArgs, h_ckpt_ptr) + (c_glob * static_cast<std::int64_t>(nvh) + hv) * 16384LL;
        const int pf_row5 = wave * 4 + g5;
        const std::uint16_t* h_pf_ptr = h_chunk + static_cast<std::uint32_t>(pf_row5 * 128 + r5 * 8);
        vec4_uint h_pf = global_load_v4u(h_pf_ptr);
        if (wave == 0 && lane5 < 32) {
            float mn = lds.m_dot_net[lane5];
            if (lane5 < 16) {
                mn -= (lds.u_mt.m_tmp[1][lane5] + lds.u_mt.m_tmp[2][lane5]);
            } else {
                mn += lds.u_mt.m_tmp[0][lane5 - 16] - lds.u_mt.m_tmp[3][lane5 - 16];
            }
            lds.m_dot_net[lane5] = mn;
        }
        vec4_fp32 dkh0{0.0F, 0.0F, 0.0F, 0.0F}, dkh1{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll 1
        for (int vb = 0; vb < 4; ++vb) {
            if (vb > 0) prim::s_barrier();
            if (v_tile_idx == vb) {
                const int l_5a = no_licm_i32(lane_init);
                const int r_5a = l_5a & 15;
                const int g_5a = l_5a >> 4;
#pragma unroll
                for (int wt = 0; wt < 4; ++wt) {
                    vec4_bf16 b0{}, b1{};
                    detail::mmac_2x_f32x4_to_contig_bf16x4(
                        dht_reg[wt * 2], dht_reg[wt * 2 + 1], r_5a, g_5a, b0, b1);
                    __builtin_memcpy(&lds.b.s128[v_tile_sub][bwd_swiz128_elem_blk4(r_5a, wt * 8 + g_5a)], &b0, 8u);
                    __builtin_memcpy(&lds.b.s128[v_tile_sub][bwd_swiz128_elem_blk4(r_5a, wt * 8 + 4 + g_5a)], &b1, 8u);
                }
            }
            prim::wait_lgkmcnt<0, true>();
            vec4_bf16 ya0{}, ya1{};
            __builtin_memcpy(&ya0, &lds.a.s128[tr][bwd_swiz128_elem_blk4(r5, vb * 8 + g5)], 8u);
            __builtin_memcpy(&ya1, &lds.a.s128[tr][bwd_swiz128_elem_blk4(r5, vb * 8 + 4 + g5)], 8u);
            const Bf16x8 dh0 = bwd_read_m32x16_swiz128(lds.b.s128[0], tc, lane5);
            const Bf16x8 dh1 = bwd_read_m32x16_swiz128(lds.b.s128[1], tc, lane5);
            prim::wait_lgkmcnt<1>();
            dkh0 = prim::mmac_f32_16x16x16_bf16(ya0, dh0.b16x4[0], dkh0);
            dkh1 = prim::mmac_f32_16x16x16_bf16(ya0, dh0.b16x4[1], dkh1);
            prim::wait_lgkmcnt<0>();
            dkh0 = prim::mmac_f32_16x16x16_bf16(ya1, dh1.b16x4[0], dkh0);
            dkh1 = prim::mmac_f32_16x16x16_bf16(ya1, dh1.b16x4[1], dkh1);
        }
        const int row_t = tr * 16 + r5;
        {
            const float del_r = lds.u_del.delta[row_t];
            const vec2_fp32 del2{del_r, del_r};
            dkh0 = detail::pk_mul4_s(dkh0, del2);
            dkh1 = detail::pk_mul4_s(dkh1, del2);
        }

        // Step 5b: Software-pipelined H_ckpt[0..3] & Step-6 Q prefetch in h_pf (0%-BC swiz128 + swiz64!)
        vec4_fp32 dqs0{0.0F, 0.0F, 0.0F, 0.0F}, dqs1{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 dkw0{0.0F, 0.0F, 0.0F, 0.0F}, dkw1{0.0F, 0.0F, 0.0F, 0.0F};
        float anchor_acc = 0.0F;
        std::uint32_t* do_sw64 = &lds.a.u32[0][0];
        std::uint32_t* dv_sw64 = &lds.a.u32[2][0];
#pragma unroll 1
        for (int vh = 0; vh < 2; ++vh) {
            prim::s_barrier();
            if ((wave >> 2) == vh) {
                const int col_base_u32 = (wave & 3) * 8;
                write_16v32t_to_swiz64_938(do_sw64, col_base_u32, lane5, do_lo_b, do_hi_b);
                write_16v32t_to_swiz64_938(dv_sw64, col_base_u32, lane5, dv_lo_b, dv_hi_b);
            }
            prim::wait_vmcnt<0>();
            __builtin_memcpy(&lds.b.s128[pf_row5 >> 4][bwd_swiz128_elem_blk8(pf_row5 & 15, r5)], &h_pf, 16u);
            h_pf = global_load_v4u(h_pf_ptr + (vh * 2 + 1) * 4096);
            prim::wait_lgkmcnt<0, true>();

#pragma unroll 1
            for (int sub_v = 0; sub_v < 2; ++sub_v) {
                const int vb = vh * 2 + sub_v;
                if (sub_v == 1) {
                    prim::s_barrier();
                    prim::wait_vmcnt<0>();
                    __builtin_memcpy(&lds.b.s128[pf_row5 >> 4][bwd_swiz128_elem_blk8(pf_row5 & 15, r5)], &h_pf, 16u);
                    if (vh == 0) {
                        h_pf = global_load_v4u(h_pf_ptr + 8192);
                    } else {
                        if (pf_row5 < valid_rows) {
                            h_pf = global_load_v4u(
                                BWD_KARG(dev_args, BwdCoreArgs, q_ptr) + qk_chunk_off +
                                static_cast<std::uint32_t>(pf_row5 * qk_stride + r5 * 8));
                        } else {
                            h_pf = vec4_uint{0u, 0u, 0u, 0u};
                        }
                    }
                    prim::wait_lgkmcnt<0, true>();
                }
                prim::sched_barrier();
                {
                    const int sv_xor = sub_v << 4;
                    const int off_c0 = row_t * 32 + (swiz64_u32_col(r5, g5 * 2) ^ sv_xor);
                    vec4_bf16 ado0{}, adv0{};
                    __builtin_memcpy(&ado0, &do_sw64[off_c0], 8u);
                    __builtin_memcpy(&adv0, &dv_sw64[off_c0], 8u);
                    const Bf16x8 h0 = bwd_read_m32x16_swiz128(lds.b.s128[0], tc, lane5);
                    prim::wait_lgkmcnt<0>();
                    dqs0 = prim::mmac_f32_16x16x16_bf16(ado0, h0.b16x4[0], dqs0);
                    dqs1 = prim::mmac_f32_16x16x16_bf16(ado0, h0.b16x4[1], dqs1);
                    dkw0 = prim::mmac_f32_16x16x16_bf16(adv0, h0.b16x4[0], dkw0);
                    dkw1 = prim::mmac_f32_16x16x16_bf16(adv0, h0.b16x4[1], dkw1);
                }
                prim::sched_barrier();
                {
                    const int sv_xor = sub_v << 4;
                    const int off_c1 = row_t * 32 + (swiz64_u32_col(r5, 8 + g5 * 2) ^ sv_xor);
                    vec4_bf16 ado1{}, adv1{};
                    __builtin_memcpy(&ado1, &do_sw64[off_c1], 8u);
                    __builtin_memcpy(&adv1, &dv_sw64[off_c1], 8u);
                    const Bf16x8 h1 = bwd_read_m32x16_swiz128(lds.b.s128[1], tc, lane5);
                    prim::wait_lgkmcnt<0>();
                    dqs0 = prim::mmac_f32_16x16x16_bf16(ado1, h1.b16x4[0], dqs0);
                    dqs1 = prim::mmac_f32_16x16x16_bf16(ado1, h1.b16x4[1], dqs1);
                    dkw0 = prim::mmac_f32_16x16x16_bf16(adv1, h1.b16x4[0], dkw0);
                    dkw1 = prim::mmac_f32_16x16x16_bf16(adv1, h1.b16x4[1], dkw1);
                }
                prim::sched_barrier();

                if (v_tile_idx == vb) {
                    vec2_fp32 anc2{0.0F, 0.0F};
#pragma unroll
                    for (int wt = 0; wt < 4; ++wt) {
                        vec4_bf16 hb0{}, hb1{};
                        __builtin_memcpy(&hb0, &lds.b.s128[v_tile_sub][bwd_swiz128_elem_blk4(r5, wt * 8 + g5)], 8u);
                        __builtin_memcpy(&hb1, &lds.b.s128[v_tile_sub][bwd_swiz128_elem_blk4(r5, wt * 8 + 4 + g5)], 8u);
                        prim::wait_lgkmcnt<0>();
                        vec4_fp32 h0f{}, h1f{};
                        contig_2x_bf16x4_to_jump_f32(hb0, hb1, r5, g5, h0f, h1f);
                        anc2 = detail::pk_fma_f32(vec2_fp32{dht_reg[wt * 2][0], dht_reg[wt * 2][1]}, vec2_fp32{h0f[0], h0f[1]}, anc2);
                        anc2 = detail::pk_fma_f32(vec2_fp32{dht_reg[wt * 2][2], dht_reg[wt * 2][3]}, vec2_fp32{h0f[2], h0f[3]}, anc2);
                        anc2 = detail::pk_fma_f32(vec2_fp32{dht_reg[wt * 2 + 1][0], dht_reg[wt * 2 + 1][1]}, vec2_fp32{h1f[0], h1f[1]}, anc2);
                        anc2 = detail::pk_fma_f32(vec2_fp32{dht_reg[wt * 2 + 1][2], dht_reg[wt * 2 + 1][3]}, vec2_fp32{h1f[2], h1f[3]}, anc2);
                    }
                    anchor_acc += anc2[0] + anc2[1];
                }
            }
        }
        anchor_acc = prim::warp_sum_64(anchor_acc);
        if (lane5 == 0) lds.anchor_w[wave] = anchor_acc;
        const float gam_r = lds.gamma[row_t];
        {
            const vec2_fp32 gam2{gam_r, gam_r};
            const vec2_fp32 ngam2{-gam_r, -gam_r};
            dqs0 = detail::pk_mul4_s(dqs0, gam2);
            dqs1 = detail::pk_mul4_s(dqs1, gam2);
            dkw0 = detail::pk_mul4_s(dkw0, ngam2);
            dkw1 = detail::pk_mul4_s(dkw1, ngam2);
        }
        prim::s_barrier();

        // Step 6: Stage prefetched Q -> lds.a.s128, load L2-hot K -> lds.b.s128 -> dqk_dot, dQ, dK!
        const int lane6 = no_licm_i32(lane_init);
        const int r6 = lane6 & 15;
        const int g6 = lane6 >> 4;
        const int row_t6 = tr * 16 + r6;
        const int pf_row6 = wave * 4 + g6;
        prim::wait_vmcnt<0>();
        __builtin_memcpy(&lds.a.s128[pf_row6 >> 4][bwd_swiz128_elem_blk8(pf_row6 & 15, r6)], &h_pf, 16u);
        load_32x128_8wave_to_lds_swiz128(
            lds.b.s128, BWD_KARG(dev_args, BwdCoreArgs, k_ptr) + qk_chunk_off,
            qk_stride, valid_rows, wave, lane6);
        prim::wait_vmcnt<0>();
        prim::wait_lgkmcnt<0, true>();

        {
            vec4_bf16 q0b{}, q1b{}, k0b{}, k1b{};
            __builtin_memcpy(&q0b, &lds.a.s128[tr][bwd_swiz128_elem_blk4(r6, tc * 8 + g6)], 8u);
            __builtin_memcpy(&q1b, &lds.a.s128[tr][bwd_swiz128_elem_blk4(r6, tc * 8 + 4 + g6)], 8u);
            __builtin_memcpy(&k0b, &lds.b.s128[tr][bwd_swiz128_elem_blk4(r6, tc * 8 + g6)], 8u);
            __builtin_memcpy(&k1b, &lds.b.s128[tr][bwd_swiz128_elem_blk4(r6, tc * 8 + 4 + g6)], 8u);
            prim::wait_lgkmcnt<2>();
            vec4_fp32 q0f{}, q1f{}, k0f{}, k1f{};
            contig_2x_bf16x4_to_jump_f32(q0b, q1b, r6, g6, q0f, q1f);
            vec2_fp32 dot2{0.0F, 0.0F};
            dot2 = detail::pk_fma_f32(vec2_fp32{dqs0[0], dqs0[1]}, vec2_fp32{q0f[0], q0f[1]}, dot2);
            dot2 = detail::pk_fma_f32(vec2_fp32{dqs0[2], dqs0[3]}, vec2_fp32{q0f[2], q0f[3]}, dot2);
            dot2 = detail::pk_fma_f32(vec2_fp32{dqs1[0], dqs1[1]}, vec2_fp32{q1f[0], q1f[1]}, dot2);
            dot2 = detail::pk_fma_f32(vec2_fp32{dqs1[2], dqs1[3]}, vec2_fp32{q1f[2], q1f[3]}, dot2);
            prim::wait_lgkmcnt<0>();
            contig_2x_bf16x4_to_jump_f32(k0b, k1b, r6, g6, k0f, k1f);
            dot2 = detail::pk_fma_f32(vec2_fp32{dkw0[0], dkw0[1]}, vec2_fp32{k0f[0], k0f[1]}, dot2);
            dot2 = detail::pk_fma_f32(vec2_fp32{dkw0[2], dkw0[3]}, vec2_fp32{k0f[2], k0f[3]}, dot2);
            dot2 = detail::pk_fma_f32(vec2_fp32{dkw1[0], dkw1[1]}, vec2_fp32{k1f[0], k1f[1]}, dot2);
            dot2 = detail::pk_fma_f32(vec2_fp32{dkw1[2], dkw1[3]}, vec2_fp32{k1f[2], k1f[3]}, dot2);
            float dot = dot2[0] + dot2[1];
            dkh0 = detail::pk_add4(dkh0, dkw0);
            dkh1 = detail::pk_add4(dkh1, dkw1);
            dot += prim::shfl_swap_f32<16>(dot);
            dot += prim::shfl_xor_f32(dot, 32);
            if (g6 == 0) {
                if (tc == 0) lds.u_del.dqk0[row_t6] = dot;
                else if (tc == 1) lds.u_gl2.dqk1[row_t6] = dot;
                else lds.u_mt.dqk23[tc - 2][row_t6] = dot;
            }
        }

        {
            const bool gqa1 = (nqh == nvh);
            const int dq_stride = (gqa1 ? nqh : nvh) * 128;
            const std::int64_t dq_chunk_off =
                tok0 * static_cast<std::int64_t>(dq_stride) + static_cast<std::int64_t>(gqa1 ? hq : hv) * 128LL;
            vec4_bf16 ma0{};
            __builtin_memcpy(&ma0, &lds.mat0[tr][bwd_swiz32_elem_blk4(r6, g6)], 8u);
            const Bf16x8 rb0 = bwd_read_m32x16_swiz128(lds.b.s128[0], tc, lane6);
            vec4_fp32 dqi0{0.0F, 0.0F, 0.0F, 0.0F}, dqi1{0.0F, 0.0F, 0.0F, 0.0F};
            if (tr == 1) {
                vec4_bf16 ma1{};
                __builtin_memcpy(&ma1, &lds.mat0[1][bwd_swiz32_elem_blk4(r6, 4 + g6)], 8u);
                const Bf16x8 rb1 = bwd_read_m32x16_swiz128(lds.b.s128[1], tc, lane6);
                prim::wait_lgkmcnt<2>();
                dqi0 = prim::mmac_f32_16x16x16_bf16(ma0, rb0.b16x4[0], dqi0);
                dqi1 = prim::mmac_f32_16x16x16_bf16(ma0, rb0.b16x4[1], dqi1);
                prim::wait_lgkmcnt<0>();
                dqi0 = prim::mmac_f32_16x16x16_bf16(ma1, rb1.b16x4[0], dqi0);
                dqi1 = prim::mmac_f32_16x16x16_bf16(ma1, rb1.b16x4[1], dqi1);
            } else {
                prim::wait_lgkmcnt<0>();
                dqi0 = prim::mmac_f32_16x16x16_bf16(ma0, rb0.b16x4[0], dqi0);
                dqi1 = prim::mmac_f32_16x16x16_bf16(ma0, rb0.b16x4[1], dqi1);
            }
            vec4_bf16 dq_out0{0u, 0u, 0u, 0u}, dq_out1{0u, 0u, 0u, 0u};
            if (scale_val != 0.0F) {
                detail::mmac_2x_f32x4_to_contig_bf16x4(
                    detail::pk_add4(dqs0, dqi0), detail::pk_add4(dqs1, dqi1), r6, g6, dq_out0, dq_out1);
            }
            store_bf16_16x32_coalesced_8b(
                BWD_KARG(dev_args, BwdCoreArgs, dq_dst_ptr) + dq_chunk_off,
                dq_stride, valid_rows, tr, tc, lane6, dq_out0, dq_out1);
            prim::sched_barrier();

            vec4_bf16 m1_lo0{}, m1_lo1{};
            __builtin_memcpy(&m1_lo0, &lds.mat1.m[tr][bwd_swiz32_elem_blk4(r6, g6)], 8u);
            __builtin_memcpy(&m1_lo1, &lds.mat1.m[tr][bwd_swiz32_elem_blk4(r6, 4 + g6)], 8u);
            vec4_fp32 dki0{0.0F, 0.0F, 0.0F, 0.0F}, dki1{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const bool need_qkt = (kt == 1) || (tr == 0);
                Bf16x8 mt0{}, qb{};
                if (need_qkt) {
                    mt0 = bwd_read_m32x16_swiz32(lds.mat0[kt], lane6);
                    qb = bwd_read_m32x16_swiz128(lds.a.s128[kt], tc, lane6);
                }
                const Bf16x8 mt1 = bwd_read_m32x16_swiz32(lds.mat1.m[kt], lane6);
                const Bf16x8 kb = bwd_read_m32x16_swiz128(lds.b.s128[kt], tc, lane6);
                if (need_qkt) {
                    prim::wait_lgkmcnt<2>();
                    const vec4_bf16 a_qkt = (tr == 0) ? mt0.b16x4[0] : mt0.b16x4[1];
                    dki0 = prim::mmac_f32_16x16x16_bf16(a_qkt, qb.b16x4[0], dki0);
                    dki1 = prim::mmac_f32_16x16x16_bf16(a_qkt, qb.b16x4[1], dki1);
                }
                prim::wait_lgkmcnt<0>();
                const vec4_bf16 m1_hi = (tr == 0) ? mt1.b16x4[0] : mt1.b16x4[1];
                vec2_uint m1_lo_u{}, m1_hi_u{};
                if (kt == 0) __builtin_memcpy(&m1_lo_u, &m1_lo0, 8u);
                else __builtin_memcpy(&m1_lo_u, &m1_lo1, 8u);
                __builtin_memcpy(&m1_hi_u, &m1_hi, 8u);
                const vec2_uint a_kks_u{m1_lo_u[0] | m1_hi_u[0], m1_lo_u[1] | m1_hi_u[1]};
                vec4_bf16 a_kks{};
                __builtin_memcpy(&a_kks, &a_kks_u, 8u);
                dki0 = prim::mmac_f32_16x16x16_bf16(a_kks, kb.b16x4[0], dki0);
                dki1 = prim::mmac_f32_16x16x16_bf16(a_kks, kb.b16x4[1], dki1);
            }
            vec4_bf16 dk_out0{}, dk_out1{};
            detail::mmac_2x_f32x4_to_contig_bf16x4(
                detail::pk_add4(dkh0, dki0), detail::pk_add4(dkh1, dki1), r6, g6, dk_out0, dk_out1);
            store_bf16_16x32_coalesced_8b(
                BWD_KARG(dev_args, BwdCoreArgs, dk_dst_ptr) + dq_chunk_off,
                dq_stride, valid_rows, tr, tc, lane6, dk_out0, dk_out1);
        }

        prim::wait_lgkmcnt<0, true>();

        // Step 7 (ZERO BARRIERS!): Wave 0 finalizes dg, ALL 8 waves update dH^T in registers!
        if (wave == 0 && lane6 < 32) {
            const bool in_b = (lane6 < valid_rows);
            float dg_tok = 0.0F;
            float h_tok = 0.0F;
            if (in_b) {
                const float dqk_s =
                    (lds.u_del.dqk0[lane6] + lds.u_gl2.dqk1[lane6]) +
                    (lds.u_mt.dqk23[0][lane6] + lds.u_mt.dqk23[1][lane6]);
                dg_tok = dqk_s + lds.m_dot_net[lane6];
                h_tok = lds.u_bet.dyh_y_tot[lane6];
            }
            const float suf_dg = detail::scan_suffix_32(dg_tok, lane6);
            const float pref_h = detail::scan_prefix_32(h_tok, lane6) - h_tok;
            const float anc = ((lds.anchor_w[0] + lds.anchor_w[1]) + (lds.anchor_w[2] + lds.anchor_w[3])) +
                              ((lds.anchor_w[4] + lds.anchor_w[5]) + (lds.anchor_w[6] + lds.anchor_w[7]));
            const float dg_final = fmaf(lds.gamma[valid_rows - 1], anc, pref_h + suf_dg);
            if (in_b) {
                global_store_f32(
                    BWD_KARG(dev_args, BwdCoreArgs, dg_ptr) + tok0 * static_cast<std::int64_t>(nvh) + hv +
                    static_cast<std::uint32_t>(lane6 * nvh),
                    dg_final);
            }
        }

        if (lc > 0 || BWD_KARG(dev_args, BwdCoreArgs, dh0_ptr) != nullptr) {
            vec4_fp32 gam_lo{}, gam_hi{};
            __builtin_memcpy(&gam_lo, &lds.gamma[g6 * 4], 16u);
            __builtin_memcpy(&gam_hi, &lds.gamma[16 + g6 * 4], 16u);
            const vec4_fp32 dof_lo = detail::unpack_bf16x4_f32(do_lo_b);
            const vec4_fp32 dof_hi = detail::unpack_bf16x4_f32(do_hi_b);
            const vec4_fp32 dvf_lo = detail::unpack_bf16x4_f32(dv_lo_b);
            const vec4_fp32 dvf_hi = detail::unpack_bf16x4_f32(dv_hi_b);
            const vec4_bf16 gdo_lo = detail::pack_f32x4_bf16(pk_mul4_v(dof_lo, gam_lo));
            const vec4_bf16 gdo_hi = detail::pack_f32x4_bf16(pk_mul4_v(dof_hi, gam_hi));
            const vec4_fp32 ngam_lo{-gam_lo[0], -gam_lo[1], -gam_lo[2], -gam_lo[3]};
            const vec4_fp32 ngam_hi{-gam_hi[0], -gam_hi[1], -gam_hi[2], -gam_hi[3]};
            const vec4_bf16 ngdv_lo = detail::pack_f32x4_bf16(pk_mul4_v(dvf_lo, ngam_lo));
            const vec4_bf16 ngdv_hi = detail::pack_f32x4_bf16(pk_mul4_v(dvf_hi, ngam_hi));

            const float gamma_last = lds.gamma[valid_rows - 1];
            const vec2_fp32 gl2{gamma_last, gamma_last};
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                dht_reg[kt] = detail::pk_mul4_s(dht_reg[kt], gl2);
            }
            Bf16x8 qt0_cur = bwd_read_m32x16_swiz128(lds.a.s128[0], 0, lane6);
            Bf16x8 qt1_cur = bwd_read_m32x16_swiz128(lds.a.s128[1], 0, lane6);
            Bf16x8 kt0_cur = bwd_read_m32x16_swiz128(lds.b.s128[0], 0, lane6);
            Bf16x8 kt1_cur = bwd_read_m32x16_swiz128(lds.b.s128[1], 0, lane6);
#pragma unroll
            for (int wt = 0; wt < 4; ++wt) {
                Bf16x8 qt0_nxt{}, qt1_nxt{}, kt0_nxt{}, kt1_nxt{};
                if (wt + 1 < 4) {
                    qt0_nxt = bwd_read_m32x16_swiz128(lds.a.s128[0], wt + 1, lane6);
                    qt1_nxt = bwd_read_m32x16_swiz128(lds.a.s128[1], wt + 1, lane6);
                    kt0_nxt = bwd_read_m32x16_swiz128(lds.b.s128[0], wt + 1, lane6);
                    kt1_nxt = bwd_read_m32x16_swiz128(lds.b.s128[1], wt + 1, lane6);
                    prim::wait_lgkmcnt<4>();
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                dht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16(gdo_lo,  qt0_cur.b16x4[0], dht_reg[wt * 2]);
                dht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16(gdo_lo,  qt0_cur.b16x4[1], dht_reg[wt * 2 + 1]);
                dht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16(gdo_hi,  qt1_cur.b16x4[0], dht_reg[wt * 2]);
                dht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16(gdo_hi,  qt1_cur.b16x4[1], dht_reg[wt * 2 + 1]);
                dht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16(ngdv_lo, kt0_cur.b16x4[0], dht_reg[wt * 2]);
                dht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16(ngdv_lo, kt0_cur.b16x4[1], dht_reg[wt * 2 + 1]);
                dht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16(ngdv_hi, kt1_cur.b16x4[0], dht_reg[wt * 2]);
                dht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16(ngdv_hi, kt1_cur.b16x4[1], dht_reg[wt * 2 + 1]);
                qt0_cur = qt0_nxt; qt1_cur = qt1_nxt;
                kt0_cur = kt0_nxt; kt1_cur = kt1_nxt;
            }
        }
        if (lc > 0) {
            prim::s_barrier();
        }
    }

    if (BWD_KARG(dev_args, BwdCoreArgs, dh0_ptr) != nullptr) {
        const int owner = lds_read_arg(lds.meta.owner);
        const int nvh = BWD_KARG(dev_args, BwdCoreArgs, num_value_heads);
        const int hv = lds_read_arg(lds.meta.hv);
        int dst_seq = owner;
        bool write_dh0 = true;
        if (BWD_KARG(dev_args, BwdCoreArgs, cp_enabled) != 0) {
            const int raw_seq = prim::readfirstlane(
                static_cast<int>(as_g1_const(BWD_KARG(dev_args, BwdCoreArgs, seg_to_raw_ptr))[owner]));
            const int first_seg = prim::readfirstlane(
                static_cast<int>(as_g1_const(BWD_KARG(dev_args, BwdCoreArgs, raw_to_seg_ptr))[raw_seq]));
            write_dh0 = (owner == first_seg);
            dst_seq = raw_seq;
        }
        if (write_dh0) {
            float* dh0_dst = BWD_KARG(dev_args, BwdCoreArgs, dh0_ptr) +
                (static_cast<std::int64_t>(dst_seq) * nvh + hv) * 16384LL;
            store_htreg_to_state_fp32_8w_938(
                dht_reg, dh0_dst, BWD_KARG(dev_args, BwdCoreArgs, state_v_first),
                wave_init, lane_init & 15, lane_init >> 4);
        }
    }
#else
    (void)dev_args;
#endif
}
#endif

}  // namespace

// ============================================================================
// Public BWD Entrypoints (called by src/gfx938/flash_gfx938_api.cpp)
// ============================================================================
std::size_t query_bwd_workspace_bytes(
    const FlashQlaBwdParams& params,
    const FlashQlaBwdCkpt* ckpt,
    int use_qk_l2norm,
    const float* cp_h0_ptr,
    std::size_t cp_h0_bytes) {
    BwdWorkspaceLayout layout{};
    if (!compute_bwd_layout(params, ckpt, use_qk_l2norm, cp_h0_ptr, cp_h0_bytes, &layout)) {
        return 0u;
    }
    return layout.total_bytes;
}

int validate_bwd(
    const FlashQlaBwdParams& params,
    const FlashQlaBwdCkpt* ckpt,
    int use_qk_l2norm,
    float l2norm_eps,
    const float* cp_h0_ptr,
    std::size_t cp_h0_bytes) {
    if ((use_qk_l2norm != 0 && use_qk_l2norm != 1) ||
        !std::isfinite(l2norm_eps) || l2norm_eps < 0.0F) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    BwdWorkspaceLayout layout{};
    if (!compute_bwd_layout(params, ckpt, use_qk_l2norm, cp_h0_ptr, cp_h0_bytes, &layout)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (!params.q_ptr || !params.k_ptr || !params.v_ptr ||
        !params.raw_g_ptr || !params.beta_ptr || !params.dout_ptr ||
        !params.dq_ptr || !params.dk_ptr || !params.dv_ptr ||
        !params.dg_ptr || !params.dbeta_ptr) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (params.has_initial_state != 0 && !params.initial_state_ptr) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (params.dh0_ptr != nullptr &&
        (reinterpret_cast<std::uintptr_t>(params.dh0_ptr) & 3u) != 0u) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (params.has_dht != 0 && !params.dht_ptr) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (params.is_varlen != 0 && !params.cu_seqlens_ptr) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    if (use_qk_l2norm != 0) {
        if (((reinterpret_cast<std::uintptr_t>(params.q_ptr) |
              reinterpret_cast<std::uintptr_t>(params.k_ptr) |
              reinterpret_cast<std::uintptr_t>(params.dq_ptr) |
              reinterpret_cast<std::uintptr_t>(params.dk_ptr)) & 3u) != 0u) {
            return FLASH_QLA_STATUS_INVALID_VALUE;
        }
        const float* eff_dh0 = params.has_initial_state != 0 ? params.dh0_ptr : nullptr;
        auto overlaps_other_bwd_out = [&](const void* dqk) {
            return ranges_overlap(dqk, layout.qk_bytes, params.dv_ptr, layout.vo_bytes) ||
                   ranges_overlap(dqk, layout.qk_bytes, params.dg_ptr, layout.gb_bytes) ||
                   ranges_overlap(dqk, layout.qk_bytes, params.dbeta_ptr, layout.gb_bytes) ||
                   ranges_overlap(dqk, layout.qk_bytes, eff_dh0, layout.state_bytes);
        };
        if (ranges_overlap(params.dq_ptr, layout.qk_bytes, params.dk_ptr, layout.qk_bytes) ||
            overlaps_other_bwd_out(params.dq_ptr) ||
            overlaps_other_bwd_out(params.dk_ptr)) {
            return FLASH_QLA_STATUS_INVALID_VALUE;
        }
    }
    BwdCarvedWorkspace ws{};
    if (!carve_bwd_workspace(layout, params.workspace_ptr, params.workspace_bytes, &ws)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    return FLASH_QLA_STATUS_SUCCESS;
}

int launch_bwd(
    const FlashQlaBwdParams& params,
    const FlashQlaBwdCkpt* ckpt,
    int use_qk_l2norm,
    float l2norm_eps,
    const float* cp_h0_ptr,
    std::size_t cp_h0_bytes,
    bool default_zero_scale,
    hipStream_t stream) {
    const int v = validate_bwd(params, ckpt, use_qk_l2norm, l2norm_eps, cp_h0_ptr, cp_h0_bytes);
    if (v != FLASH_QLA_STATUS_SUCCESS) return v;

    BwdWorkspaceLayout layout{};
    if (!compute_bwd_layout(params, ckpt, use_qk_l2norm, cp_h0_ptr, cp_h0_bytes, &layout)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    BwdCarvedWorkspace ws{};
    if (!carve_bwd_workspace(layout, params.workspace_ptr, params.workspace_bytes, &ws)) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }

    const float eff_scale = (default_zero_scale && params.scale == 0.0F) ? kInvSqrt128 : params.scale;
    const std::int64_t total_tokens =
        static_cast<std::int64_t>(params.is_varlen ? 1 : params.batch_size) *
        static_cast<std::int64_t>(params.num_tokens);

    // 1. Varlen chunk_offsets (if omitted) & LPT doc-order table (2 <= N <= 1024, non-CP)
    const std::int64_t* eff_chunk_offsets = params.chunk_offsets_ptr;
    if (params.is_varlen != 0 && eff_chunk_offsets == nullptr) {
        hipLaunchKernelGGL(
            bwd_build_varlen_chunk_offsets_kernel,
            dim3(1u), dim3(64u), 0, stream,
            params.cu_seqlens_ptr, params.num_sequences, params.total_chunks, ws.varlen_co_buf);
        if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
        eff_chunk_offsets = ws.varlen_co_buf;
    }
    const int* eff_owner_order = nullptr;
    if (ws.lpt_order_buf != nullptr) {
        if (launch_build_varlen_lpt_order(
                params.cu_seqlens_ptr, params.num_sequences, ws.lpt_order_buf, stream) != hipSuccess) {
            return FLASH_QLA_STATUS_HIP_ERROR;
        }
        eff_owner_order = ws.lpt_order_buf;
    }

    // 2. Optional Q/K L2Norm forward
    const void* eff_q = params.q_ptr;
    const void* eff_k = params.k_ptr;
    void* eff_dq = params.dq_ptr;
    void* eff_dk = params.dk_ptr;
    if (use_qk_l2norm != 0) {
        const int l2_st = decode::launch_qk_l2norm_fwd(
            params.q_ptr, params.k_ptr, ws.l2_q_norm, ws.l2_k_norm,
            ws.l2_q_rstd, ws.l2_k_rstd, total_tokens, params.num_query_heads,
            0, 0, l2norm_eps, stream);
        if (l2_st != FLASH_QLA_STATUS_SUCCESS) return l2_st;
        eff_q = ws.l2_q_norm;
        eff_k = ws.l2_k_norm;
        if (!layout.l2_in_place_dqk) {
            eff_dq = ws.l2_dq_norm;
            eff_dk = ws.l2_dk_norm;
        }
    }

    // 3. Stage 1: AG + S_qk + S_kk (or S_qk + S_kk only when ckpt A+g reused)
    const std::uint16_t* eff_a = layout.reuse_ag
        ? static_cast<const std::uint16_t*>(ckpt->saved_a_ptr) : ws.a_buf;
    const float* eff_g = layout.reuse_ag ? ckpt->saved_g_ptr : ws.g_buf;
    {
        BwdAgArgs ag_args{};
        ag_args.q_ptr = static_cast<const std::uint16_t*>(eff_q);
        ag_args.k_ptr = static_cast<const std::uint16_t*>(eff_k);
        ag_args.raw_g_ptr = params.raw_g_ptr;
        ag_args.beta_ptr = params.beta_ptr;
        ag_args.cu_seqlens_ptr = params.cu_seqlens_ptr;
        ag_args.chunk_offsets_ptr = eff_chunk_offsets;
        ag_args.a_out_ptr = ws.a_buf;
        ag_args.g_out_ptr = ws.g_buf;
        ag_args.s_qk_out_ptr = ws.s_qk_buf;
        ag_args.s_kk_out_ptr = ws.s_kk_buf;
        ag_args.num_tokens = params.num_tokens;
        ag_args.num_sequences = params.num_sequences;
        ag_args.num_query_heads = params.num_query_heads;
        ag_args.num_value_heads = params.num_value_heads;
        ag_args.total_chunks = params.total_chunks;
        ag_args.is_varlen = params.is_varlen;

        if (layout.reuse_ag) {
            const dim3 grid(static_cast<unsigned>(params.total_chunks),
                            static_cast<unsigned>(params.num_query_heads));
            hipLaunchKernelGGL(
                (bwd_ag_qk_kk_gfx938_kernel<false, 0>), grid, dim3(256u), 0, stream, ag_args);
        } else if (params.num_value_heads == params.num_query_heads && (params.num_query_heads & 1) == 0) {
            const dim3 grid(static_cast<unsigned>(params.total_chunks),
                            static_cast<unsigned>(params.num_query_heads / 2));
            hipLaunchKernelGGL(
                (bwd_ag_qk_kk_gfx938_kernel<true, 2>), grid, dim3(256u), 0, stream, ag_args);
        } else if ((params.num_value_heads / params.num_query_heads) <= 2) {
            const dim3 grid(static_cast<unsigned>(params.total_chunks),
                            static_cast<unsigned>(params.num_query_heads));
            hipLaunchKernelGGL(
                (bwd_ag_qk_kk_gfx938_kernel<true, 1>), grid, dim3(256u), 0, stream, ag_args);
        } else {
            const dim3 grid(static_cast<unsigned>(params.total_chunks),
                            static_cast<unsigned>(params.num_query_heads));
            hipLaunchKernelGGL(
                (bwd_ag_qk_kk_gfx938_kernel<true, 0>), grid, dim3(256u), 0, stream, ag_args);
        }
        if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
    }

    // 4. Build Auto-CP metadata on device if enabled (memcpy=0, HIP-Graph safe)
    const std::int64_t* d_seg_cu = nullptr;
    const std::int64_t* d_seg_co = nullptr;
    const std::int64_t* d_seg_to_raw = nullptr;
    const std::int64_t* d_raw_to_seg = nullptr;
    const std::int64_t* d_raw_cu = nullptr;
    const std::int64_t* d_raw_co = nullptr;
    if (layout.cp.enabled) {
        hipLaunchKernelGGL(
            bwd_build_uniform_cp_meta_kernel,
            dim3(1u), dim3(64u), 0, stream,
            layout.cp.raw_seqs, layout.cp.seq_tokens, layout.cp.chunks_per_seq,
            layout.cp.split_k, params.is_varlen, params.cu_seqlens_ptr, eff_chunk_offsets,
            static_cast<int>(layout.cp.off_seg_cu),
            static_cast<int>(layout.cp.off_seg_co),
            static_cast<int>(layout.cp.off_seg_to_raw),
            static_cast<int>(layout.cp.off_raw_to_seg),
            static_cast<int>(layout.cp.off_raw_cu),
            static_cast<int>(layout.cp.off_raw_co),
            ws.cp_meta_buf);
        if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
        d_seg_cu = ws.cp_meta_buf + layout.cp.off_seg_cu;
        d_seg_co = ws.cp_meta_buf + layout.cp.off_seg_co;
        d_seg_to_raw = ws.cp_meta_buf + layout.cp.off_seg_to_raw;
        d_raw_to_seg = ws.cp_meta_buf + layout.cp.off_raw_to_seg;
        d_raw_cu = ws.cp_meta_buf + layout.cp.off_raw_cu;
        d_raw_co = ws.cp_meta_buf + layout.cp.off_raw_co;
    }

    // 5. Stage 2a & 2b: Forward CP Seeding + H_ckpt preparation (skipped if zero-copy H!)
    const bool gqa1 = (params.num_query_heads == params.num_value_heads);
    std::uint16_t* const dq_core_dst = gqa1 ? static_cast<std::uint16_t*>(eff_dq) : ws.dq_exp_buf;
    std::uint16_t* const dk_core_dst = gqa1 ? static_cast<std::uint16_t*>(eff_dk) : ws.dk_exp_buf;
    const bool wy_alias_ok =
        !layout.zero_copy_h &&
        (((reinterpret_cast<std::uintptr_t>(dq_core_dst) |
           reinterpret_cast<std::uintptr_t>(dk_core_dst) |
           reinterpret_cast<std::uintptr_t>(params.dv_ptr) |
           reinterpret_cast<std::uintptr_t>(params.dout_ptr)) & 15u) == 0u) &&
        (!gqa1 ||
         (!ranges_overlap(dq_core_dst, layout.vo_bytes, dk_core_dst, layout.vo_bytes) &&
          !ranges_overlap(dq_core_dst, layout.vo_bytes, eff_q, layout.qk_bytes) &&
          !ranges_overlap(dq_core_dst, layout.vo_bytes, eff_k, layout.qk_bytes) &&
          !ranges_overlap(dq_core_dst, layout.vo_bytes, params.v_ptr, layout.vo_bytes) &&
          !ranges_overlap(dq_core_dst, layout.vo_bytes, params.dout_ptr, layout.vo_bytes) &&
          !ranges_overlap(dq_core_dst, layout.vo_bytes, eff_a, layout.a_bytes) &&
          !ranges_overlap(dq_core_dst, layout.vo_bytes, eff_g, layout.gb_bytes) &&
          !ranges_overlap(dq_core_dst, layout.vo_bytes, params.beta_ptr, layout.gb_bytes) &&
          !ranges_overlap(dk_core_dst, layout.vo_bytes, eff_q, layout.qk_bytes) &&
          !ranges_overlap(dk_core_dst, layout.vo_bytes, eff_k, layout.qk_bytes) &&
          !ranges_overlap(dk_core_dst, layout.vo_bytes, params.v_ptr, layout.vo_bytes) &&
          !ranges_overlap(dk_core_dst, layout.vo_bytes, params.dout_ptr, layout.vo_bytes) &&
          !ranges_overlap(dk_core_dst, layout.vo_bytes, eff_a, layout.a_bytes) &&
          !ranges_overlap(dk_core_dst, layout.vo_bytes, eff_g, layout.gb_bytes) &&
          !ranges_overlap(dk_core_dst, layout.vo_bytes, params.beta_ptr, layout.gb_bytes)));

    const std::uint16_t* eff_h_ckpt = layout.zero_copy_h
        ? static_cast<const std::uint16_t*>(ckpt->saved_h_ptr)
        : ws.h_ckpt_buf;
    if (!layout.zero_copy_h) {
        const float* prep_init_ptr = params.has_initial_state ? params.initial_state_ptr : nullptr;
        if (layout.cp.enabled) {
            if (layout.external_cp_h0_active) {
                prep_init_ptr = cp_h0_ptr;
            } else {
                BwdCpSeedFwdArgs sf_args{};
                sf_args.k_ptr = static_cast<const std::uint16_t*>(eff_k);
                sf_args.v_ptr = static_cast<const std::uint16_t*>(params.v_ptr);
                sf_args.a_ptr = eff_a;
                sf_args.g_ptr = eff_g;
                sf_args.beta_ptr = params.beta_ptr;
                sf_args.initial_state_ptr = prep_init_ptr;
                sf_args.seg_cu_seqlens = d_seg_cu;
                sf_args.seg_chunk_offsets = d_seg_co;
                sf_args.raw_to_seg = d_raw_to_seg;
                sf_args.raw_cu_seqlens = d_raw_cu;
                sf_args.raw_chunk_offsets = d_raw_co;
                sf_args.segment_h0_out = ws.cp_h0_buf;
                sf_args.num_sequences = layout.cp.raw_seqs;
                sf_args.num_segments = layout.cp.num_segments;
                sf_args.num_query_heads = params.num_query_heads;
                sf_args.num_value_heads = params.num_value_heads;
                sf_args.state_v_first = params.state_v_first;

                const dim3 grid_sf(
                    static_cast<unsigned>(params.num_value_heads * kVSplits64),
                    static_cast<unsigned>(layout.cp.num_segments - layout.cp.raw_seqs));
                auto* d_sf_args = reinterpret_cast<BwdCpSeedFwdArgs*>(ws.desc_buf + 0u);
                hipLaunchKernelGGL(
                    bwd_stage_desc_kernel<BwdCpSeedFwdArgs>, dim3(1u), dim3(64u), 0, stream, sf_args, d_sf_args);
                if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
                hipLaunchKernelGGL(
                    bwd_cp_seed_fwd_gfx938_kernel, grid_sf, dim3(256u), 0, stream, d_sf_args);
                if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
                prep_init_ptr = ws.cp_h0_buf;
            }
        }

        BwdPrepareHArgs ph_args{};
        ph_args.k_ptr = static_cast<const std::uint16_t*>(eff_k);
        ph_args.v_ptr = static_cast<const std::uint16_t*>(params.v_ptr);
        ph_args.a_ptr = eff_a;
        ph_args.s_kk_ptr = ws.s_kk_buf;
        ph_args.g_ptr = eff_g;
        ph_args.beta_ptr = params.beta_ptr;
        ph_args.init_state_ptr = prep_init_ptr;
        ph_args.cu_seqlens_ptr = layout.cp.enabled ? d_seg_cu : params.cu_seqlens_ptr;
        ph_args.chunk_offsets_ptr = layout.cp.enabled ? d_seg_co : eff_chunk_offsets;
        ph_args.owner_order_ptr = eff_owner_order;
        ph_args.h_ckpt_out_ptr = ws.h_ckpt_buf;
        ph_args.w_out_ptr = wy_alias_ok ? dq_core_dst : nullptr;
        ph_args.y_out_ptr = wy_alias_ok ? dk_core_dst : nullptr;
        ph_args.num_tokens = params.num_tokens;
        ph_args.num_owners = layout.cp.enabled ? layout.cp.num_segments : params.num_sequences;
        ph_args.num_query_heads = params.num_query_heads;
        ph_args.num_value_heads = params.num_value_heads;
        ph_args.is_varlen = params.is_varlen;
        ph_args.cp_enabled = layout.cp.enabled ? 1 : 0;
        ph_args.state_v_first = params.state_v_first;

        const dim3 grid_ph(
            static_cast<unsigned>(params.num_value_heads),
            static_cast<unsigned>(ph_args.num_owners));
        if (wy_alias_ok) {
#if defined(FLASHQLA_ARCH_GFX938)
            hipLaunchKernelGGL(
                bwd_prepare_h_ht_mls938_kernel, grid_ph, dim3(512u), 0, stream, ph_args);
#else
            hipLaunchKernelGGL(
                (bwd_prepare_h_gfx938_kernel<true>), grid_ph, dim3(512u), 0, stream, ph_args);
#endif
        } else {
            hipLaunchKernelGGL(
                (bwd_prepare_h_gfx938_kernel<false>), grid_ph, dim3(512u), 0, stream, ph_args);
        }
        if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
    }

    // 6. Stage 2c: Backward CP Seeding (`cp_dht`, K-major FP32)
    const float* core_dht_ptr = params.has_dht ? params.dht_ptr : nullptr;
    if (layout.cp.enabled) {
        BwdCpSeedDhtArgs sd_args{};
        sd_args.q_ptr = static_cast<const std::uint16_t*>(eff_q);
        sd_args.k_ptr = static_cast<const std::uint16_t*>(eff_k);
        sd_args.dout_ptr = static_cast<const std::uint16_t*>(params.dout_ptr);
        sd_args.a_ptr = eff_a;
        sd_args.s_qk_ptr = ws.s_qk_buf;
        sd_args.g_ptr = eff_g;
        sd_args.beta_ptr = params.beta_ptr;
        sd_args.dht_ptr = core_dht_ptr;
        sd_args.seg_cu_seqlens = d_seg_cu;
        sd_args.seg_chunk_offsets = d_seg_co;
        sd_args.raw_to_seg = d_raw_to_seg;
        sd_args.raw_cu_seqlens = d_raw_cu;
        sd_args.raw_chunk_offsets = d_raw_co;
        sd_args.segment_dht_out = ws.cp_dht_buf;
        sd_args.num_sequences = layout.cp.raw_seqs;
        sd_args.num_segments = layout.cp.num_segments;
        sd_args.num_query_heads = params.num_query_heads;
        sd_args.num_value_heads = params.num_value_heads;
        sd_args.state_v_first = params.state_v_first;
        sd_args.scale = eff_scale;

        const dim3 grid_sd(
            static_cast<unsigned>(params.num_value_heads * kVSplits64),
            static_cast<unsigned>(layout.cp.num_segments - layout.cp.raw_seqs));
        auto* d_sd_args = reinterpret_cast<BwdCpSeedDhtArgs*>(ws.desc_buf + 256u);
        hipLaunchKernelGGL(
            bwd_stage_desc_kernel<BwdCpSeedDhtArgs>, dim3(1u), dim3(64u), 0, stream, sd_args, d_sd_args);
        if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
        hipLaunchKernelGGL(
            bwd_cp_seed_dht_gfx938_kernel, grid_sd, dim3(256u), 0, stream, d_sd_args);
        if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
        core_dht_ptr = ws.cp_dht_buf;
    }

    // 7. Stage 3: Full 8-wave BV=128 Backward Core Recurrence
    {
        BwdCoreArgs c_args{};
        c_args.q_ptr = static_cast<const std::uint16_t*>(eff_q);
        c_args.k_ptr = static_cast<const std::uint16_t*>(eff_k);
        c_args.v_ptr = static_cast<const std::uint16_t*>(params.v_ptr);
        c_args.dout_ptr = static_cast<const std::uint16_t*>(params.dout_ptr);
        c_args.a_ptr = eff_a;
        c_args.s_qk_ptr = ws.s_qk_buf;
        c_args.s_kk_ptr = ws.s_kk_buf;
        c_args.h_ckpt_ptr = eff_h_ckpt;
        c_args.g_ptr = eff_g;
        c_args.beta_ptr = params.beta_ptr;
        c_args.dht_ptr = core_dht_ptr;
        c_args.cu_seqlens_ptr = layout.cp.enabled ? d_seg_cu : params.cu_seqlens_ptr;
        c_args.chunk_offsets_ptr = layout.cp.enabled ? d_seg_co : eff_chunk_offsets;
        c_args.seg_to_raw_ptr = d_seg_to_raw;
        c_args.raw_to_seg_ptr = d_raw_to_seg;
        c_args.owner_order_ptr = eff_owner_order;
        c_args.dq_dst_ptr = dq_core_dst;
        c_args.dk_dst_ptr = dk_core_dst;
        c_args.dv_ptr = static_cast<std::uint16_t*>(params.dv_ptr);
        c_args.dg_ptr = params.dg_ptr;
        c_args.dbeta_ptr = params.dbeta_ptr;
        c_args.dh0_ptr = (params.has_initial_state != 0) ? params.dh0_ptr : nullptr;
        c_args.num_tokens = params.num_tokens;
        c_args.num_owners = layout.cp.enabled ? layout.cp.num_segments : params.num_sequences;
        c_args.num_query_heads = params.num_query_heads;
        c_args.num_value_heads = params.num_value_heads;
        c_args.is_varlen = params.is_varlen;
        c_args.cp_enabled = layout.cp.enabled ? 1 : 0;
        c_args.state_v_first = params.state_v_first;
        c_args.scale = eff_scale;

        const dim3 grid_core(
            static_cast<unsigned>(params.num_value_heads),
            static_cast<unsigned>(c_args.num_owners));
        auto* d_core_args = reinterpret_cast<BwdCoreArgs*>(ws.desc_buf + 512u);
        hipLaunchKernelGGL(
            bwd_stage_desc_kernel<BwdCoreArgs>, dim3(1u), dim3(64u), 0, stream, c_args, d_core_args);
        if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
        if (wy_alias_ok) {
#if defined(FLASHQLA_ARCH_GFX938)
            hipLaunchKernelGGL(
                bwd_core_ht_mls938_kernel, grid_core, dim3(512u), 0, stream, d_core_args);
#else
            hipLaunchKernelGGL(
                (bwd_core_8wave_gfx938_kernel<true>), grid_core, dim3(512u), 0, stream, d_core_args);
#endif
        } else {
            hipLaunchKernelGGL(
                (bwd_core_8wave_gfx938_kernel<false>), grid_core, dim3(512u), 0, stream, d_core_args);
        }
        if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
    }

    // 8. Stage 4: Deterministic GQA Reduction (when Hq < Hv; 4 tokens/CTA, 8B/thread,
    //    with inlined FP32 Q/K L2Norm VJP eliminating intermediate BF16 HBM round-trip!)
    const bool gqa_fused_l2_vjp =
        (params.num_query_heads != params.num_value_heads) && (use_qk_l2norm != 0);
    if (params.num_query_heads != params.num_value_heads) {
        const dim3 grid_gqa(
            static_cast<unsigned>((total_tokens + 3LL) / 4LL),
            static_cast<unsigned>(params.num_query_heads));
        if (gqa_fused_l2_vjp) {
            hipLaunchKernelGGL(
                (bwd_gqa_reduce_dq_dk_gfx938_kernel<true>), grid_gqa, dim3(256u), 0, stream,
                ws.dq_exp_buf, ws.dk_exp_buf,
                static_cast<std::uint16_t*>(params.dq_ptr),
                static_cast<std::uint16_t*>(params.dk_ptr),
                static_cast<const std::uint16_t*>(ws.l2_q_norm),
                static_cast<const std::uint16_t*>(ws.l2_k_norm),
                ws.l2_q_rstd, ws.l2_k_rstd,
                total_tokens, params.num_query_heads, params.num_value_heads);
        } else {
            hipLaunchKernelGGL(
                (bwd_gqa_reduce_dq_dk_gfx938_kernel<false>), grid_gqa, dim3(256u), 0, stream,
                ws.dq_exp_buf, ws.dk_exp_buf,
                static_cast<std::uint16_t*>(eff_dq),
                static_cast<std::uint16_t*>(eff_dk),
                nullptr, nullptr, nullptr, nullptr,
                total_tokens, params.num_query_heads, params.num_value_heads);
        }
        if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
    }

    // 9. Optional Q/K L2Norm backward VJP (only needed when Hq == Hv; Hq < Hv fused in Stage 4)
    if (use_qk_l2norm != 0 && !gqa_fused_l2_vjp) {
        const int l2b_st = decode::launch_qk_l2norm_bwd(
            ws.l2_q_norm, ws.l2_k_norm, ws.l2_q_rstd, ws.l2_k_rstd,
            eff_dq, eff_dk, params.dq_ptr, params.dk_ptr,
            total_tokens, params.num_query_heads, stream);
        if (l2b_st != FLASH_QLA_STATUS_SUCCESS) return l2b_st;
    }

    // 10. Zero padded varlen rows (after L2Norm VJP, handles NaN-padded tails)
    if (params.is_varlen != 0) {
        hipLaunchKernelGGL(
            bwd_zero_varlen_padded_rows_kernel, dim3(1u), dim3(256u), 0, stream,
            params.cu_seqlens_ptr, params.num_sequences, params.num_tokens,
            params.num_query_heads, params.num_value_heads,
            static_cast<std::uint16_t*>(params.dq_ptr),
            static_cast<std::uint16_t*>(params.dk_ptr),
            static_cast<std::uint16_t*>(params.dv_ptr),
            params.dg_ptr, params.dbeta_ptr);
        if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
    }

    return FLASH_QLA_STATUS_SUCCESS;
}

}  // namespace flashqla::gfx938::bwd
