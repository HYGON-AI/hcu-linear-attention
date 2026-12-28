// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Native Mamba-2 SSD Forward Engine (C=32, K in {64, 128}, V in {64, 128})
// for gfx936 (80 CU) and gfx938 (64 CU).
//
// Architecture:
//   - 4-wave (256-thread) chunk-32 pipeline with <= 20.0 KiB LDS (3 CTAs/CU residency).
//   - Register-resident FP32 state H [K, VSub] stored in MMAC native column layout
//     (contiguous 4g+i on gfx938 via lit=1; pre-permuted g+4i involution on gfx936 -> 0 shuffles
//     on state update!).
//   - Subtraction-free intra-chunk scalar decay Gamma[i, j] = exp(sum_{m=j+1}^i g_m)
//     (immune to extreme negative gates / 0*Inf NaNs).
//   - Supports dense & varlen, paged init/final state, K-first & V-first, FULL_WITH_H saved_h,
//     optional beta, optional 1D/2D d_skip, optional z_gate SiLU, USE_QK_L2NORM, FUSE_RAW_GATE,
//     FUSE_BETA_SIGMOID, ALLOW_NEG_EIGVAL, and SAFE_GATE.

#include "ops/mamba2/gfx936-gfx938/mamba2_common_gfx938.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace hcu_la::ops::mamba2::gfx938 {
namespace {

namespace prim = ::flashqla::gfx938::prim;
namespace dev = cprim::dev;

struct Mamba2FwdArgs {
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* g_ptr;
    const void* beta_ptr;
    const void* init_state_ptr;
    const float* a_log_ptr;
    const void* dt_bias_ptr;
    const void* raw_a_ptr;
    const void* raw_b_ptr;
    const float* d_skip_ptr;
    const void* z_gate_ptr;
    const std::int64_t* d_cu_seqlens;
    const std::int64_t* d_chunk_offsets;
    const void* d_cache_indices;
    const std::uint8_t* d_has_init;
    void* o_ptr;
    void* final_state_ptr;
    void* saved_h_ptr;

    std::int64_t state_slot_stride;
    std::int64_t num_state_slots;
    int per_seq_tokens;
    int num_sequences;
    int total_chunks;
    int num_query_heads;
    int num_value_heads;
    int gva;
    int is_varlen;
    int cache_idx_is_i64;
    int dt_bias_is_bf16;
    int gating_fp32;
    int d_skip_per_channel;
    std::uint32_t flags;
    float scale;
    float l2norm_eps;
    float sp_beta;
    float inv_sp_beta;
    float sp_thresh;
    float lower_bound;
};

template <int HeadDimK>
struct Mamba2FwdLds {
    static constexpr int kPadK = dev::kPadBf16<HeadDimK>;
    union {
        struct {
            std::uint16_t q[32][kPadK];     // <= 8,448 B
            std::uint16_t k[32][kPadK];     // <= 8,448 B
        } qk;                               // <= 16,896 B
        std::uint16_t ht[64][kPadK];        // <= 16,896 B (H_before^T [VSub=64, K])
        struct {
            std::uint16_t kt[HeadDimK][36]; // <= 9,216 B (K_tail^T [K, 32])
            std::uint16_t vt[64][36];       //   4,608 B (V_tilde^T [64, 32])
        } upd;                              // <= 13,824 B
    } main_buf;                             // <= 16,896 B
    union {
        std::uint16_t m_bf16[32][36];       //   2,304 B
    } aux_buf;
    float g_l2[32];                         //     128 B
    float gamma_init[32];                   //     128 B
    float gamma_tail[32];                   //     128 B
    float beta_val[32];                     //     128 B
    float gamma_chunk;                      //       4 B
    Mamba2FwdArgs args;
};

template <typename ArgsLdsPtr>
__device__ __forceinline__ float eval_mamba2_g_l2(
    ArgsLdsPtr p, std::int64_t tok_idx, int hv) {
#pragma clang fp contract(off)
    const std::uint32_t fl = p->flags;
    const std::int64_t off = tok_idx * static_cast<std::int64_t>(p->num_value_heads) + hv;
    float g_nat = 0.0F;
    if ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) {
        const float a_log = fminf(dev::gptr_const<float>(p->a_log_ptr)[hv], 88.0F);
        const float neg_exp_a = -dev::hw_exp2(a_log * cprim::kLog2E);
        float raw_x = 0.0F;
        if (p->raw_a_ptr != nullptr) {
            raw_x = (p->gating_fp32 != 0)
                ? dev::gptr_const<float>(p->raw_a_ptr)[off]
                : prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(p->raw_a_ptr)[off]);
        } else {
            raw_x = dev::gptr_const<float>(p->g_ptr)[off];
        }
        float dt_b = 0.0F;
        if (p->dt_bias_ptr != nullptr) {
            dt_b = (p->dt_bias_is_bf16 != 0)
                ? prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(p->dt_bias_ptr)[hv])
                : dev::gptr_const<float>(p->dt_bias_ptr)[hv];
        }
        g_nat = neg_exp_a * dev::softplus_f32(raw_x + dt_b, p->sp_beta, p->inv_sp_beta, p->sp_thresh);
    } else {
        g_nat = dev::gptr_const<float>(p->g_ptr)[off];
    }
    if ((fl & HCU_LA_FLAG_SAFE_GATE) != 0u && p->lower_bound < 0.0F) {
        g_nat = fmaxf(g_nat, p->lower_bound);
    }
    return g_nat * cprim::kLog2E;
}

template <typename ArgsLdsPtr>
__device__ __forceinline__ float eval_mamba2_beta(
    ArgsLdsPtr p, std::int64_t tok_idx, int hv) {
#pragma clang fp contract(off)
    const std::uint32_t fl = p->flags;
    const void* bsrc = ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u && p->raw_b_ptr != nullptr)
        ? p->raw_b_ptr
        : p->beta_ptr;
    if (bsrc == nullptr) {
        return 1.0F;
    }
    const std::int64_t off = tok_idx * static_cast<std::int64_t>(p->num_value_heads) + hv;
    const bool b_is_bf16 = ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) && (p->gating_fp32 == 0);
    float b = b_is_bf16
        ? prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(bsrc)[off])
        : dev::gptr_const<float>(bsrc)[off];
    if ((fl & HCU_LA_FLAG_FUSE_BETA_SIGMOID) != 0u) {
        b = dev::sigmoid_f32(b);
    }
    if ((fl & HCU_LA_FLAG_ALLOW_NEG_EIGVAL) != 0u) {
        b *= 2.0F;
    }
    return b;
}

// Coalesced Q or K chunk loader [valid_rows, HeadDimK] -> LDS [32][kPadK] with optional L2Norm & row scale.
template <int HeadDimK>
__device__ __forceinline__ void load_qk_chunk_to_lds(
    const void* src_ptr,
    std::int64_t tok0,
    int valid_rows,
    int num_heads,
    int head_idx,
    bool do_l2norm,
    float eps,
    const float* row_mul,
    float const_mul,
    std::uint16_t (&dst)[32][dev::kPadBf16<HeadDimK>],
    int tid) {
#pragma clang fp contract(off)
    // 256 threads: 8 threads per row across 32 rows!
    const int row = tid >> 3;
    const int sub = tid & 7;  // 8 threads/row -> 16 elems/thread (K=128) or 8 elems/thread (K=64)
    constexpr int kElems = HeadDimK / 8;
    float vals[kElems];
    float sq = 0.0F;
    if (row < valid_rows) {
        const std::int64_t base =
            ((tok0 + row) * static_cast<std::int64_t>(num_heads) + head_idx) * HeadDimK + sub * kElems;
        const auto* gp = dev::gptr_const<std::uint16_t>(src_ptr) + base;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
            const float f = prim::bf16_to_f32(gp[e]);
            vals[e] = f;
            sq = fmaf(f, f, sq);
        }
    } else {
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
            vals[e] = 0.0F;
        }
    }
    float scale = (row < valid_rows) ? (const_mul * (row_mul != nullptr ? row_mul[row] : 1.0F)) : 0.0F;
    if (do_l2norm) {
        // Reduce across 8 consecutive lanes (sub = 0..7) within the same 16-lane row!
        sq += prim::dpp_quad_swap_1_f32(sq);
        sq += prim::dpp_quad_swap_2_f32(sq);
        sq += prim::shfl_swap_f32<4>(sq);
        scale *= (row < valid_rows) ? dev::rsqrt_exact(sq + eps) : 0.0F;
    }
    const int c0 = sub * kElems;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
        dst[row][c0 + e] = prim::f32_to_bf16_fast(vals[e] * scale);
        if (e == 7) prim::wait_lgkmcnt<0>();
    }
}

template <int HeadDimK, int HeadDimV>
__global__ __launch_bounds__(256, 3)
void mamba2_fwd_chunk32_kernel(Mamba2FwdArgs args_in) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    static_assert(HeadDimK == 64 || HeadDimK == 128);
    static_assert(HeadDimV == 64 || HeadDimV == 128);
    constexpr int kKTiles = HeadDimK / 16;
    constexpr int kVSub = 64;

    __shared__ Mamba2FwdLds<HeadDimK> lds;
    static_assert(sizeof(lds) <= 21504u, "Mamba2FwdLds must stay <= 21,504 B for 3 CTAs/CU");

    const int tid = static_cast<int>(threadIdx.x);
    const auto* p = dev::stage_args_lds(lds.args, args_in, tid);

    const int v_panel = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int seq_hv = prim::readfirstlane(static_cast<int>(blockIdx.y));
    const int nvh = prim::readfirstlane(p->num_value_heads);
    const int seq = prim::readfirstlane(seq_hv / nvh);
    const int hv = prim::readfirstlane(seq_hv - seq * nvh);
    const int hq = prim::readfirstlane(hv / p->gva);
    const int v_base = v_panel * kVSub;

    if (seq >= p->num_sequences || v_base >= HeadDimV) {
        return;
    }

    const int wave = prim::readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;
    const int v_wave0 = v_base + wave * 16;

    std::int64_t seq_tok0 = 0;
    int seq_tokens = 0, chunk0 = 0, seq_chunks = 0;
    dev::locate_seq(
        p->is_varlen, kChunkSize, p->per_seq_tokens, p->num_sequences,
        p->d_cu_seqlens, p->d_chunk_offsets, seq,
        seq_tok0, seq_tokens, chunk0, seq_chunks);

    const std::uint32_t fl = prim::readfirstlane_u32(p->flags);
    const bool v_first = (fl & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
    const bool init_bf16 = (fl & HCU_LA_FLAG_INIT_STATE_BF16) != 0u;
    const bool final_bf16 = (fl & HCU_LA_FLAG_FINAL_STATE_BF16) != 0u;
    const bool paged_init = (fl & HCU_LA_FLAG_PAGED_INIT_STATE) != 0u;
    const bool paged_final = (fl & HCU_LA_FLAG_PAGED_FINAL_STATE) != 0u;
    const bool do_l2norm = (fl & HCU_LA_FLAG_USE_QK_L2NORM) != 0u;
    const bool has_d = prim::readfirstlane(p->d_skip_ptr != nullptr ? 1 : 0) != 0;
    const bool has_z = prim::readfirstlane(p->z_gate_ptr != nullptr ? 1 : 0) != 0;
    const int d_per_ch = prim::readfirstlane(p->d_skip_per_channel);

    const std::int64_t init_slot = paged_init
        ? dev::resolve_slot_uniform(p->d_cache_indices, seq, p->cache_idx_is_i64)
        : static_cast<std::int64_t>(seq);
    const std::int64_t final_slot = paged_final
        ? dev::resolve_slot_uniform(p->d_cache_indices, seq, p->cache_idx_is_i64)
        : static_cast<std::int64_t>(seq);
    const bool init_ok = (p->init_state_ptr != nullptr) &&
                         dev::slot_valid(init_slot, p->num_state_slots) &&
                         dev::seq_has_init_state(p->d_has_init, seq);
    const bool final_ok = (p->final_state_ptr != nullptr) &&
                          dev::slot_valid(final_slot, p->num_state_slots);

    // Load initial state H [HeadDimK, 64] into h_reg[kKTiles] in MMAC raw col layout!
    prim::vec4_fp32 h_reg[kKTiles];
#pragma unroll
    for (int kt = 0; kt < kKTiles; ++kt) {
        h_reg[kt] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
    }
    if (init_ok) {
        const std::int64_t head_base =
            init_slot * p->state_slot_stride + static_cast<std::int64_t>(hv) * HeadDimK * HeadDimV;
        if (init_bf16) {
            const auto* sp = dev::gptr_const<std::uint16_t>(p->init_state_ptr) + head_base;
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const int k_idx = kt * 16 + r;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int v_idx = v_wave0 + dev::mmac_raw_col16(g, i);
                    const std::int64_t off = v_first
                        ? (static_cast<std::int64_t>(v_idx) * HeadDimK + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * HeadDimV + v_idx);
                    h_reg[kt][i] = prim::bf16_to_f32(sp[off]);
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
        } else {
            const auto* sp = dev::gptr_const<float>(p->init_state_ptr) + head_base;
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const int k_idx = kt * 16 + r;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int v_idx = v_wave0 + dev::mmac_raw_col16(g, i);
                    const std::int64_t off = v_first
                        ? (static_cast<std::int64_t>(v_idx) * HeadDimK + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * HeadDimV + v_idx);
                    h_reg[kt][i] = sp[off];
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
        }
    }

#pragma unroll 1
    for (int lc = 0; lc < seq_chunks; ++lc) {
        const int tid_nl = dev::no_licm(tid);
        const int wave_nl = prim::readfirstlane(tid_nl >> 6);
        const int lane_nl = tid_nl & 63;
        const int r_nl = lane_nl & 15;
        const int g_nl = lane_nl >> 4;
        const int v_wave0_nl = v_base + wave_nl * 16;

        const int chunk_id = chunk0 + lc;
        const std::int64_t tok0 = seq_tok0 + static_cast<std::int64_t>(lc) * kChunkSize;
        const int rem = seq_tokens - lc * kChunkSize;
        const int valid_rows = (rem < kChunkSize) ? rem : kChunkSize;

        // Save H_before when FULL_WITH_H is requested
        if (p->saved_h_ptr != nullptr) {
            auto* sh = dev::gptr_mut<std::uint16_t>(p->saved_h_ptr) +
                (static_cast<std::int64_t>(chunk_id) * nvh + hv) * HeadDimK * HeadDimV;
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const int k_idx = kt * 16 + r_nl;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int v_idx = v_wave0_nl + dev::mmac_raw_col16(g_nl, i);
                    const std::int64_t off = v_first
                        ? (static_cast<std::int64_t>(v_idx) * HeadDimK + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * HeadDimV + v_idx);
                    sh[off] = prim::f32_to_bf16_fast(h_reg[kt][i]);
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
        }

        // Step 1: Load per-token g_l2[0..31], beta[0..31], gamma_init[0..31], gamma_tail[0..31]
        if (tid_nl < 32) {
            const float gl2 = (tid_nl < valid_rows) ? eval_mamba2_g_l2(p, tok0 + tid_nl, hv) : 0.0F;
            const float bv = (tid_nl < valid_rows) ? eval_mamba2_beta(p, tok0 + tid_nl, hv) : 0.0F;
            lds.g_l2[tid_nl] = gl2;
            lds.beta_val[tid_nl] = bv;
        }
        __syncthreads();

        if (tid_nl < 32) {
            float acc_init = 0.0F;
            for (int m = 0; m <= tid_nl; ++m) {
                acc_init += lds.g_l2[m];
            }
            lds.gamma_init[tid_nl] = (tid_nl < valid_rows) ? dev::hw_exp2(acc_init) : 0.0F;

            float acc_tail = 0.0F;
            for (int m = tid_nl + 1; m < valid_rows; ++m) {
                acc_tail += lds.g_l2[m];
            }
            lds.gamma_tail[tid_nl] = (tid_nl < valid_rows) ? dev::hw_exp2(acc_tail) : 0.0F;
            if (tid_nl == valid_rows - 1) {
                lds.gamma_chunk = dev::hw_exp2(acc_init);
            }
        }

        float local_amax = 0.0F;
#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                local_amax = fmaxf(local_amax, fabsf(h_reg[kt][i]));
            }
        }
        const float wave_amax = prim::warp_max_64(local_amax);
        float h_scale = 1.0F;
        float h_inv_scale = 1.0F;
        if (wave_amax > 0.0F && (wave_amax > 64.0F || wave_amax < 0.015625F)) {
            int exp_i = 0;
            frexpf(wave_amax, &exp_i);
            h_scale = ldexpf(1.0F, -exp_i);
            h_inv_scale = ldexpf(1.0F, exp_i);
        }

        load_qk_chunk_to_lds<HeadDimK>(
            p->q_ptr, tok0, valid_rows, p->num_query_heads, hq,
            do_l2norm, p->l2norm_eps, nullptr, p->scale, lds.main_buf.qk.q, tid_nl);
        load_qk_chunk_to_lds<HeadDimK>(
            p->k_ptr, tok0, valid_rows, p->num_query_heads, hq,
            do_l2norm, p->l2norm_eps, nullptr, 1.0F, lds.main_buf.qk.k, tid_nl);
        __syncthreads();

        // Cache Q_scaled fragments in registers (`m_half in {0, 1}` -> rows 0..15 and 16..31)
        prim::vec4_bf16 q_frag[2][kKTiles];
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                q_frag[mh][kt] = dev::load_lds_bf16x4(lds.main_buf.qk.q[mh * 16 + r_nl], kt * 16 + g_nl * 4);
            }
            prim::wait_lgkmcnt<0>();
        }

        // Step 2: 4 waves compute M = Gamma .* (Q_scaled @ K_hat^T) (all 4 waves execute MMAC unconditionally!)
        {
            const int q_half = (wave_nl == 1 || wave_nl == 2) ? 1 : 0;
            const int k_half = (wave_nl == 2 || wave_nl == 3) ? 1 : 0;
            prim::vec4_fp32 s_acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const prim::vec4_bf16 a_q = (q_half != 0) ? q_frag[1][kt] : q_frag[0][kt];
                const prim::vec4_bf16 b_k =
                    dev::load_lds_bf16x4(lds.main_buf.qk.k[k_half * 16 + r_nl], kt * 16 + g_nl * 4);
                if (kt == 3) prim::wait_lgkmcnt<0>();
                s_acc = dev::mmac_bf16(a_q, b_k, s_acc);
            }
            prim::wait_lgkmcnt<0>();
            s_acc = dev::mmac_to_contig(s_acc, r_nl, g_nl);
            const int row_i = q_half * 16 + r_nl;
            const int col_j0 = k_half * 16 + g_nl * 4;
            prim::vec4_fp32 m_val{0.0F, 0.0F, 0.0F, 0.0F};
            if (wave_nl < 3 && row_i < valid_rows) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int col_j = col_j0 + i;
                    if (col_j <= row_i && col_j < valid_rows) {
                        float g_sum = 0.0F;
                        for (int m = col_j + 1; m <= row_i; ++m) {
                            g_sum += lds.g_l2[m];
                        }
                        m_val[i] = s_acc[i] * dev::hw_exp2(g_sum);
                    }
                }
            }
            dev::store_lds_bf16x4(lds.aux_buf.m_bf16[row_i], col_j0, dev::pack_bf16x4(m_val));
        }

        // Also cache K_hat fragments in registers before main_buf is reused for ht & upd!
        constexpr int kKElemsPerThr = HeadDimK / 8;
        const int thr_row = tid_nl >> 3;
        const int thr_ksub = tid_nl & 7;
        std::uint16_t k_saved[kKElemsPerThr];
#pragma unroll
        for (int e = 0; e < kKElemsPerThr; ++e) {
            k_saved[e] = lds.main_buf.qk.k[thr_row][thr_ksub * kKElemsPerThr + e];
            if (e == 7) prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        // Step 3: Stage H_before^T [64, HeadDimK] into lds.main_buf.ht and compute Y_inter = diag(gamma_init) * (Q_scaled @ H_before)!
#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            const int k_idx = kt * 16 + r_nl;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int v_local = wave_nl * 16 + dev::mmac_raw_col16(g_nl, i);
                lds.main_buf.ht[v_local][k_idx] = prim::f32_to_bf16_fast(h_reg[kt][i] * h_scale);
            }
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        prim::vec4_fp32 y_acc[2];
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const prim::vec4_bf16 b_ht =
                    dev::load_lds_bf16x4(lds.main_buf.ht[wave_nl * 16 + r_nl], kt * 16 + g_nl * 4);
                if (kt == 3) prim::wait_lgkmcnt<0>();
                acc = dev::mmac_bf16(q_frag[mh][kt], b_ht, acc);
            }
            prim::wait_lgkmcnt<0>();
            acc = dev::mmac_to_contig(acc, r_nl, g_nl);
            const float gi = ((mh * 16 + r_nl) < valid_rows) ? (lds.gamma_init[mh * 16 + r_nl] * h_inv_scale) : 0.0F;
            y_acc[mh] = prim::vec4_fp32{acc[0] * gi, acc[1] * gi, acc[2] * gi, acc[3] * gi};
        }
        __syncthreads();

        // Step 4: Populate upd.kt = (gamma_tail * K_hat)^T [HeadDimK][36] and upd.vt = (beta * V)^T [64][36]
        {
            const float gt = (thr_row < valid_rows) ? lds.gamma_tail[thr_row] : 0.0F;
            prim::wait_lgkmcnt<0>();
#pragma unroll
            for (int e = 0; e < kKElemsPerThr; ++e) {
                const int k_col = thr_ksub * kKElemsPerThr + e;
                lds.main_buf.upd.kt[k_col][thr_row] =
                    prim::f32_to_bf16_fast(prim::bf16_to_f32(k_saved[e]) * gt);
                if (e == 7) prim::wait_lgkmcnt<0>();
            }
            prim::wait_lgkmcnt<0>();
        }
        {
            const int v_c0 = thr_ksub * 8;
            const float bv = (thr_row < valid_rows) ? lds.beta_val[thr_row] : 0.0F;
            prim::wait_lgkmcnt<0>();
            if (thr_row < valid_rows) {
                const std::int64_t v_off =
                    ((tok0 + thr_row) * static_cast<std::int64_t>(nvh) + hv) * HeadDimV + v_base + v_c0;
                const auto* vp = dev::gptr_const<std::uint16_t>(p->v_ptr) + v_off;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float vf = prim::bf16_to_f32(vp[e]);
                    lds.main_buf.upd.vt[v_c0 + e][thr_row] = prim::f32_to_bf16_fast(vf * bv);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    lds.main_buf.upd.vt[v_c0 + e][thr_row] = 0u;
                }
            }
        }
        __syncthreads();

        // Step 5: Intra-chunk output Y += M [32, 32] @ V_tilde [32, 64]
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            prim::vec4_fp32 intra{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int jh = 0; jh < 2; ++jh) {
                const prim::vec4_bf16 a_m =
                    dev::load_lds_bf16x4(lds.aux_buf.m_bf16[mh * 16 + r_nl], jh * 16 + g_nl * 4);
                const prim::vec4_bf16 b_vt =
                    dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave_nl * 16 + r_nl], jh * 16 + g_nl * 4);
                intra = dev::mmac_bf16(a_m, b_vt, intra);
            }
            prim::wait_lgkmcnt<0>();
            intra = dev::mmac_to_contig(intra, r_nl, g_nl);
            y_acc[mh][0] += intra[0];
            y_acc[mh][1] += intra[1];
            y_acc[mh][2] += intra[2];
            y_acc[mh][3] += intra[3];
        }

        // Step 6: State update H = gamma_chunk * H + K_tail^T @ V_tilde
        const float gc = lds.gamma_chunk;
        prim::vec4_bf16 b_vt0 = dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave_nl * 16 + r_nl], 0 + g_nl * 4);
        prim::vec4_bf16 b_vt1 = dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave_nl * 16 + r_nl], 16 + g_nl * 4);
        prim::wait_lgkmcnt<0>();
#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            prim::vec4_fp32 h_cur{
                h_reg[kt][0] * gc, h_reg[kt][1] * gc, h_reg[kt][2] * gc, h_reg[kt][3] * gc};
            const prim::vec4_bf16 a_kt0 = dev::load_lds_bf16x4(lds.main_buf.upd.kt[kt * 16 + r_nl], 0 + g_nl * 4);
            const prim::vec4_bf16 a_kt1 = dev::load_lds_bf16x4(lds.main_buf.upd.kt[kt * 16 + r_nl], 16 + g_nl * 4);
            h_cur = dev::mmac_bf16(a_kt0, b_vt0, h_cur);
            h_cur = dev::mmac_bf16(a_kt1, b_vt1, h_cur);
            if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
            h_reg[kt] = h_cur;
        }

        // Step 7: Optional d_skip * V + z_gate SiLU + store O [valid_rows, v_base..v_base+63]
        float d_head_scalar = 0.0F;
        if (has_d && d_per_ch == 0) {
            d_head_scalar = dev::gptr_const<float>(p->d_skip_ptr)[hv];
        }
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int row_i = mh * 16 + r_nl;
            if (row_i < valid_rows) {
                const int v_col0 = v_wave0_nl + g_nl * 4;
                const std::int64_t row_off =
                    ((tok0 + row_i) * static_cast<std::int64_t>(nvh) + hv) * HeadDimV + v_col0;
                auto* op = dev::gptr_mut<std::uint16_t>(p->o_ptr) + row_off;
                const auto* vp = dev::gptr_const<std::uint16_t>(p->v_ptr) + row_off;
                const auto* zp = has_z ? (dev::gptr_const<std::uint16_t>(p->z_gate_ptr) + row_off) : nullptr;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float y = y_acc[mh][i];
                    if (has_d) {
                        const float dv = (d_per_ch != 0)
                            ? dev::gptr_const<float>(p->d_skip_ptr)[static_cast<std::int64_t>(hv) * HeadDimV + v_col0 + i]
                            : d_head_scalar;
                        y = fmaf(dv, prim::bf16_to_f32(vp[i]), y);
                    }
                    if (has_z) {
                        const float z = prim::bf16_to_f32(zp[i]);
                        y *= dev::silu_f32(z);
                    }
                    op[i] = prim::f32_to_bf16_fast(y);
                }
            }
        }
        __syncthreads();
    }

    // Write final state H_T
    if (final_ok) {
        const std::int64_t head_base =
            final_slot * p->state_slot_stride + static_cast<std::int64_t>(hv) * HeadDimK * HeadDimV;
        if (final_bf16) {
            auto* dp = dev::gptr_mut<std::uint16_t>(p->final_state_ptr) + head_base;
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const int k_idx = kt * 16 + r;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int v_idx = v_wave0 + dev::mmac_raw_col16(g, i);
                    const std::int64_t off = v_first
                        ? (static_cast<std::int64_t>(v_idx) * HeadDimK + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * HeadDimV + v_idx);
                    dp[off] = prim::f32_to_bf16_fast(h_reg[kt][i]);
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
        } else {
            auto* dp = dev::gptr_mut<float>(p->final_state_ptr) + head_base;
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const int k_idx = kt * 16 + r;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int v_idx = v_wave0 + dev::mmac_raw_col16(g, i);
                    const std::int64_t off = v_first
                        ? (static_cast<std::int64_t>(v_idx) * HeadDimK + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * HeadDimV + v_idx);
                    dp[off] = h_reg[kt][i];
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
        }
    }
#else
    (void)args_in;
#endif
}

}  // namespace

std::size_t mamba2_fwd_workspace_bytes(const HcuLaFwdParams* p) noexcept {
    if (p == nullptr || p->topo.num_tokens <= 0) {
        return 0u;
    }
    if ((p->flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) {
        const HcuLaTopology& t = p->topo;
        const auto tok = static_cast<std::size_t>(t.num_tokens);
        const auto hq = static_cast<std::size_t>(t.num_query_heads);
        const auto dk = static_cast<std::size_t>(t.head_dim_k);
        return cprim::align_up(tok * hq * dk * 2u) * 2u;
    }
    return 0u;
}

HcuLaStatus launch_mamba2_fwd(const HcuLaFwdParams* p, hipStream_t stream) {
    if (p == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const HcuLaTopology& t = p->topo;
    if (t.num_tokens == 0 || t.num_sequences == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
    const int dk = t.head_dim_k;
    const int dv = t.head_dim_v;
    if ((dk != 64 && dk != 128) || (dv != 64 && dv != 128) || t.householder_steps != 1) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }

    Mamba2FwdArgs args{};
    args.q_ptr = p->q_ptr;
    args.k_ptr = p->k_ptr;
    args.v_ptr = p->v_ptr;
    args.g_ptr = p->decay_g_ptr;
    args.beta_ptr = p->beta_ptr;
    args.init_state_ptr = p->initial_state_ptr;
    args.a_log_ptr = p->fusion.a_log_ptr;
    args.dt_bias_ptr = p->fusion.dt_bias_ptr;
    args.raw_a_ptr = p->fusion.raw_a_ptr;
    args.raw_b_ptr = p->fusion.raw_b_ptr;
    args.d_skip_ptr = static_cast<const float*>(p->fusion.d_skip_ptr);
    args.z_gate_ptr = p->fusion.z_gate_ptr;
    args.d_cu_seqlens = t.d_cu_seqlens;
    args.d_chunk_offsets = t.d_chunk_offsets;
    args.d_cache_indices = t.d_cache_indices;
    args.d_has_init = t.d_has_initial_state;
    args.o_ptr = p->o_ptr;
    args.final_state_ptr = p->final_state_ptr;
    args.saved_h_ptr = (p->ckpt_mode == HCU_LA_CKPT_FULL_WITH_H) ? p->saved_h_ptr : nullptr;

    const std::int64_t min_slot = static_cast<std::int64_t>(t.num_value_heads) * dk * dv;
    args.state_slot_stride = (t.state_slot_stride_elems > 0) ? t.state_slot_stride_elems : min_slot;
    args.num_state_slots = t.num_state_slots;
    args.per_seq_tokens = (t.is_varlen == 0 && t.batch_size > 0) ? (t.num_tokens / t.batch_size) : 0;
    args.num_sequences = t.num_sequences;
    args.total_chunks = cprim::derive_chunks(t, kChunkSize);
    args.num_query_heads = t.num_query_heads;
    args.num_value_heads = t.num_value_heads;
    args.gva = t.num_value_heads / t.num_query_heads;
    args.is_varlen = t.is_varlen;
    args.cache_idx_is_i64 = t.cache_indices_is_i64;
    args.dt_bias_is_bf16 = p->fusion.dt_bias_is_bf16;
    args.gating_fp32 = p->fusion.gating_input_is_fp32;
    args.d_skip_per_channel = p->fusion.d_skip_per_channel;
    args.flags = p->flags;
    args.scale = cprim::resolve_scale(p->fusion.scale, p->flags, dk);
    args.l2norm_eps = p->fusion.l2norm_eps;
    args.sp_beta = (p->fusion.softplus_beta > 0.0F) ? p->fusion.softplus_beta : 1.0F;
    args.inv_sp_beta = 1.0F / args.sp_beta;
    args.sp_thresh = p->fusion.softplus_threshold;
    args.lower_bound = p->fusion.lower_bound;

    const dim3 grid(static_cast<unsigned>(dv / 64),
                    static_cast<unsigned>(t.num_sequences * t.num_value_heads));
    const dim3 block(256u);

    if (dk == 64 && dv == 64) {
        hipLaunchKernelGGL((mamba2_fwd_chunk32_kernel<64, 64>), grid, block, 0, stream, args);
    } else if (dk == 64 && dv == 128) {
        hipLaunchKernelGGL((mamba2_fwd_chunk32_kernel<64, 128>), grid, block, 0, stream, args);
    } else if (dk == 128 && dv == 64) {
        hipLaunchKernelGGL((mamba2_fwd_chunk32_kernel<128, 64>), grid, block, 0, stream, args);
    } else {
        hipLaunchKernelGGL((mamba2_fwd_chunk32_kernel<128, 128>), grid, block, 0, stream, args);
    }
    return (hipGetLastError() == hipSuccess) ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_HIP_ERROR;
}

}  // namespace hcu_la::ops::mamba2::gfx938
