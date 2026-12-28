// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Native Gated DeltaProduct (GDP, K=128, V=128, n_h in {2, 3, 4}) Backward Engine
// for gfx936 (80 CU) and gfx938 (64 CU).
//
// 3-Stage Zero-Atomic Deterministic Virtual-32-Step Chunk Pipeline (<= 21.0 KiB LDS, 0 spills, 0 scratch):
//   - Stage 1 (`gdp_bwd_fwd_h_kernel`, skipped under FULL_WITH_H):
//       Split-V=2 forward state replay in full FP32 registers -> BF16 H_before in ws_h_ckpt.
//   - Stage 2 (`gdp_bwd_rev_dh_kernel`, 8 waves = 512 threads, 16 V-cols/wave, 0 `vp` loop!):
//       Reverse state scan carrying full FP32 dH [128, 128] across chunks, computing exact dV,
//       dBeta (with ALLOW_NEG_EIGVAL / sigmoid VJP), telescopic reverse-suffix dG at u = tau*nh,
//       dH0, and per-row Q15 dQ_hv + dK_hv into workspace (`0 B` extra VRAM).
//   - Stage 3 (`gdp_bwd_epilogue_qk_kernel`, 0 B LDS, 40 waves/CU):
//       Chunk-parallel GQA reduction across hv -> hq for dQ (at emit steps u = tau*nh + nh - 1)
//       and dK (across all n_h steps) with optional USE_QK_L2NORM VJP.

#include "ops/gdp/gfx936-gfx938/gdp_common_gfx938.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace hcu_la::ops::gdp::gfx938 {
namespace {

namespace prim = ::flashqla::gfx938::prim;
namespace dev = cprim::dev;

struct GdpBwdArgs {
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* g_ptr;
    const void* beta_ptr;
    const void* dout_ptr;
    const void* init_state_ptr;
    const float* dht_ptr;
    const float* a_log_ptr;
    const void* dt_bias_ptr;
    const void* raw_a_ptr;
    const void* raw_b_ptr;
    const std::int64_t* d_cu_seqlens;
    const std::int64_t* d_chunk_offsets;

    void* h_ckpt_ptr;
    void* qk_hv_ptr;       // 16,384 B per (chunk, hv): Q15 int16 dq_hv [0..8192) + dk_hv [8192..16384)
    float* qk_scale_ptr;   // Per-row FP32 scales (64 floats = 256 B per (chunk, hv) when gva <= 20; 2 floats otherwise)
    void* dq_ptr;
    void* dk_ptr;
    void* dv_ptr;
    float* dg_ptr;
    float* dbeta_ptr;
    float* dh0_ptr;

    int per_seq_tokens;
    int num_sequences;
    int total_chunks;
    std::int16_t nh;
    std::int16_t cq;
    std::int16_t nqh;
    std::int16_t nvh;
    std::int16_t gva;
    std::uint8_t is_varlen;
    std::uint8_t dqkv_is_fp32;
    std::uint8_t dt_bias_is_bf16;
    std::uint8_t gating_fp32;
    std::uint32_t flags;
    float scale;
    float l2norm_eps;
    float sp_beta;
    float inv_sp_beta;
    float sp_thresh;
    float lower_bound;
};

template <typename ArgsLdsPtr>
__device__ __forceinline__ void eval_gdp_g_and_grad(
    ArgsLdsPtr p, std::int64_t q_tok, int hv, float& g_l2_out, float& dg_mult_out) {
#pragma clang fp contract(off)
    const std::uint32_t fl = p->flags;
    const std::int64_t off = q_tok * static_cast<std::int64_t>(p->nvh) + hv;
    float g_nat = 0.0F;
    float mult = 1.0F;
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
        const float x = raw_x + dt_b;
        g_nat = neg_exp_a * dev::softplus_f32(x, p->sp_beta, p->inv_sp_beta, p->sp_thresh);
        mult = neg_exp_a * dev::softplus_grad_f32(x, p->sp_beta, p->sp_thresh);
    } else {
        g_nat = dev::gptr_const<float>(p->g_ptr)[off];
    }
    if ((fl & HCU_LA_FLAG_SAFE_GATE) != 0u && p->lower_bound < 0.0F && g_nat < p->lower_bound) {
        g_nat = p->lower_bound;
        mult = 0.0F;
    }
    g_l2_out = g_nat * cprim::kLog2E;
    dg_mult_out = mult;
}

template <typename ArgsLdsPtr>
__device__ __forceinline__ void eval_gdp_beta_and_grad(
    ArgsLdsPtr p, std::int64_t kv_tok, int hv, float& beta_out, float& dbeta_mult_out) {
#pragma clang fp contract(off)
    const std::uint32_t fl = p->flags;
    const void* bsrc = ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u && p->raw_b_ptr != nullptr)
        ? p->raw_b_ptr
        : p->beta_ptr;
    const std::int64_t off = kv_tok * static_cast<std::int64_t>(p->nvh) + hv;
    const bool b_is_bf16 = ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) && (p->gating_fp32 == 0);
    float b = b_is_bf16
        ? prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(bsrc)[off])
        : dev::gptr_const<float>(bsrc)[off];
    float mult = 1.0F;
    if ((fl & HCU_LA_FLAG_FUSE_BETA_SIGMOID) != 0u) {
        const float sig = dev::sigmoid_f32(b);
        b = sig;
        mult = sig * (1.0F - sig);
    }
    if ((fl & HCU_LA_FLAG_ALLOW_NEG_EIGVAL) != 0u) {
        b *= 2.0F;
        mult *= 2.0F;
    }
    beta_out = b;
    dbeta_mult_out = mult;
}

// ============================================================================
// Stage 1: Split-V=2 Forward State Replay -> BF16 H_before in h_ckpt_ptr
// ============================================================================
struct GdpBwdStage1Lds {
    static constexpr int kPadK = dev::kPadBf16<128>;
    union {
        std::uint16_t k_rm[32][kPadK];    //  8,448 B
        float l_f32[32][33];              //  4,224 B
        std::uint16_t ht[64][kPadK];      // 16,896 B
        struct {
            std::uint16_t kt[128][36];    //  9,216 B
            std::uint16_t vt[64][36];     //  4,608 B
        } upd;                            // 13,824 B
    } main_buf;                           // 16,896 B
    std::uint16_t t_bf16[32][36];         //  2,304 B
    float g_l2[32];
    float gamma_init[32];
    float gamma_tail[32];
    float beta_val[32];
    float gamma_chunk;
    GdpBwdArgs args;
};
static_assert(sizeof(GdpBwdStage1Lds) <= 21504u, "GdpBwdStage1Lds <= 21,504 B");

__global__ __launch_bounds__(256, 3)
void gdp_bwd_fwd_h_kernel(GdpBwdArgs args_in) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    constexpr int kKTiles = 8;
    constexpr int kVSub = 64;

    __shared__ GdpBwdStage1Lds lds;
    const int tid = static_cast<int>(threadIdx.x);
    const auto* p = dev::stage_args_lds(lds.args, args_in, tid);

    const int v_panel = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int seq_hv = prim::readfirstlane(static_cast<int>(blockIdx.y));
    const int nvh = prim::readfirstlane(static_cast<int>(p->nvh));
    const int seq = prim::readfirstlane(seq_hv / nvh);
    const int hv = prim::readfirstlane(seq_hv - seq * nvh);
    const int hq = prim::readfirstlane(hv / static_cast<int>(p->gva));
    const int nh = prim::readfirstlane(static_cast<int>(p->nh));
    const int cq = prim::readfirstlane(static_cast<int>(p->cq));
    const int v_base = v_panel * kVSub;
    if (seq >= p->num_sequences || v_base >= 128) return;

    const int wave = prim::readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;
    const int v_wave0 = v_base + wave * 16;
    const int thr_row = tid >> 3;
    const int thr_sub = tid & 7;
    const int thr_c0 = thr_sub * 16;

    std::int64_t seq_tok0 = 0;
    int seq_tokens = 0, chunk0 = 0, seq_chunks = 0;
    dev::locate_seq(
        p->is_varlen, cq, p->per_seq_tokens, p->num_sequences,
        p->d_cu_seqlens, p->d_chunk_offsets, seq,
        seq_tok0, seq_tokens, chunk0, seq_chunks);

    const std::uint32_t fl = prim::readfirstlane_u32(p->flags);
    const bool v_first = (fl & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
    const bool init_bf16 = (fl & HCU_LA_FLAG_INIT_STATE_BF16) != 0u;
    const bool do_l2norm = (fl & HCU_LA_FLAG_USE_QK_L2NORM) != 0u;

    prim::vec4_fp32 h_reg[kKTiles];
#pragma unroll
    for (int kt = 0; kt < kKTiles; ++kt) {
        h_reg[kt] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
    }
    if (p->init_state_ptr != nullptr) {
        const std::int64_t head_base = (static_cast<std::int64_t>(seq) * nvh + hv) * 16384LL;
        if (init_bf16) {
            const auto* sp = dev::gptr_const<std::uint16_t>(p->init_state_ptr) + head_base;
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const int k_idx = kt * 16 + r;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int v_idx = v_wave0 + dev::mmac_raw_col16(g, i);
                    const std::int64_t off = v_first
                        ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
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
                        ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                    h_reg[kt][i] = sp[off];
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
        }
    }

#pragma unroll 1
    for (int lc = 0; lc < seq_chunks; ++lc) {
        int tid_nl = dev::no_licm(tid);
        int wave_nl = prim::readfirstlane(tid_nl >> 6);
        int lane_nl = tid_nl & 63;
        int r_nl = lane_nl & 15;
        int g_nl = lane_nl >> 4;
        int v_wave0_nl = v_base + wave_nl * 16;
        int tr_nl = tid_nl >> 3;
        int ts_nl = tid_nl & 7;
        int tc0_nl = ts_nl * 16;

        const int chunk_id = chunk0 + lc;
        const std::int64_t tok0 = seq_tok0 + static_cast<std::int64_t>(lc) * cq;
        const int rem_q = seq_tokens - lc * cq;
        const int valid_q = (rem_q < cq) ? rem_q : cq;
        const int valid_kv = valid_q * nh;
        const std::int64_t kv0 = tok0 * static_cast<std::int64_t>(nh);

        auto* hc = dev::gptr_mut<std::uint16_t>(p->h_ckpt_ptr) +
            (static_cast<std::int64_t>(chunk_id) * nvh + hv) * 16384LL;
#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            const int k_idx = kt * 16 + r_nl;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int v_idx = v_wave0_nl + dev::mmac_raw_col16(g_nl, i);
                const std::int64_t off = v_first
                    ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                    : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                hc[off] = prim::f32_to_bf16_fast(h_reg[kt][i]);
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        }

        if (tid_nl < 32) {
            float gl2 = 0.0F, dgm = 1.0F, bv = 0.0F, dbm = 0.0F;
            if (tid_nl < valid_kv) {
                const int tau = tid_nl / nh;
                if (tid_nl == tau * nh) eval_gdp_g_and_grad(p, tok0 + tau, hv, gl2, dgm);
                eval_gdp_beta_and_grad(p, kv0 + tid_nl, hv, bv, dbm);
            }
            lds.g_l2[tid_nl] = gl2;
            lds.beta_val[tid_nl] = bv;
        }

        std::uint32_t k_pk[8];
        {
            float kv[16];
            float k_sq = 0.0F;
            if (tr_nl < valid_kv) {
                const auto* kp = dev::gptr_const<std::uint16_t>(p->k_ptr) +
                    ((kv0 + tr_nl) * static_cast<std::int64_t>(p->nqh) + hq) * 128 + tc0_nl;
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    const float f = prim::bf16_to_f32(kp[e]);
                    kv[e] = f;
                    k_sq = fmaf(f, f, k_sq);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 16; ++e) kv[e] = 0.0F;
            }
            float k_sc = (tr_nl < valid_kv) ? 1.0F : 0.0F;
            if (do_l2norm) {
                k_sq += prim::dpp_quad_swap_1_f32(k_sq);
                k_sq += prim::dpp_quad_swap_2_f32(k_sq);
                k_sq += prim::shfl_swap_f32<4>(k_sq);
                prim::wait_lgkmcnt<0>();
                if (tr_nl < valid_kv) k_sc *= dev::rsqrt_exact(k_sq + p->l2norm_eps);
            }
#pragma unroll
            for (int p2 = 0; p2 < 8; ++p2) {
                const std::uint16_t b0 = prim::f32_to_bf16_fast(kv[2 * p2 + 0] * k_sc);
                const std::uint16_t b1 = prim::f32_to_bf16_fast(kv[2 * p2 + 1] * k_sc);
                lds.main_buf.k_rm[tr_nl][tc0_nl + 2 * p2 + 0] = b0;
                lds.main_buf.k_rm[tr_nl][tc0_nl + 2 * p2 + 1] = b1;
                k_pk[p2] = static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 16);
                if ((p2 & 3) == 3) prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        if (tid_nl < 32) {
            float acc_i = 0.0F;
            for (int m = 0; m <= tid_nl; ++m) acc_i += lds.g_l2[m];
            lds.gamma_init[tid_nl] = (tid_nl < valid_kv) ? dev::hw_exp2(acc_i) : 0.0F;
            float acc_t = 0.0F;
            for (int m = tid_nl + 1; m < valid_kv; ++m) acc_t += lds.g_l2[m];
            lds.gamma_tail[tid_nl] = (tid_nl < valid_kv) ? dev::hw_exp2(acc_t) : 0.0F;
            if (tid_nl == valid_kv - 1) lds.gamma_chunk = dev::hw_exp2(acc_i);
        }
        __syncthreads();

        prim::vec4_fp32 kk_quad{0.0F, 0.0F, 0.0F, 0.0F};
        {
            const int rh = (wave_nl == 1 || wave_nl == 2) ? 1 : 0;
            const int ch = (wave_nl >= 2) ? 1 : 0;
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const prim::vec4_bf16 a_k =
                    dev::load_lds_bf16x4(lds.main_buf.k_rm[rh * 16 + r_nl], kt * 16 + g_nl * 4);
                const prim::vec4_bf16 b_k =
                    dev::load_lds_bf16x4(lds.main_buf.k_rm[ch * 16 + r_nl], kt * 16 + g_nl * 4);
                if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                kk_quad = dev::mmac_bf16(a_k, b_k, kk_quad);
            }
            kk_quad = dev::mmac_to_contig(kk_quad, r_nl, g_nl);
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        {
            const int rh = (wave_nl == 1 || wave_nl == 2) ? 1 : 0;
            const int ch = (wave_nl >= 2) ? 1 : 0;
            const int row_i = rh * 16 + r_nl;
            const int col_j0 = ch * 16 + g_nl * 4;
            const float bi = (row_i < valid_kv) ? lds.beta_val[row_i] : 0.0F;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col_j = col_j0 + i;
                float l_val = 0.0F;
                if (wave_nl < 3 && row_i < valid_kv && col_j < row_i) {
                    float gs = 0.0F;
                    for (int m = col_j + 1; m <= row_i; ++m) gs += lds.g_l2[m];
                    l_val = bi * dev::hw_exp2(gs) * kk_quad[i];
                }
                lds.main_buf.l_f32[row_i][col_j] = l_val;
            }
        }
        __syncthreads();

        dev::invert_unit_lower_32x32_wave0(lds.main_buf.l_f32, valid_kv, tid_nl);
        __syncthreads();

        {
            const int row_i = tid_nl >> 3;
            const int c0 = (tid_nl & 7) * 4;
            dev::store_lds_bf16x4(
                lds.t_bf16[row_i], c0,
                dev::pack_bf16x4(prim::vec4_fp32{
                    lds.main_buf.l_f32[row_i][c0 + 0],
                    lds.main_buf.l_f32[row_i][c0 + 1],
                    lds.main_buf.l_f32[row_i][c0 + 2],
                    lds.main_buf.l_f32[row_i][c0 + 3]}));
        }
        __syncthreads();

        {
            const float bg = (tr_nl < valid_kv) ? (lds.beta_val[tr_nl] * lds.gamma_init[tr_nl]) : 0.0F;
            prim::wait_lgkmcnt<0>();
#pragma unroll
            for (int p2 = 0; p2 < 8; ++p2) {
                const std::uint16_t k0 = static_cast<std::uint16_t>(k_pk[p2] & 0xFFFFu);
                const std::uint16_t k1 = static_cast<std::uint16_t>(k_pk[p2] >> 16);
                lds.main_buf.upd.kt[tc0_nl + 2 * p2 + 0][tr_nl] =
                    prim::f32_to_bf16_fast(prim::bf16_to_f32(k0) * bg);
                lds.main_buf.upd.kt[tc0_nl + 2 * p2 + 1][tr_nl] =
                    prim::f32_to_bf16_fast(prim::bf16_to_f32(k1) * bg);
                if ((p2 & 3) == 3) prim::wait_lgkmcnt<0>();
            }
            const int v_c0 = ts_nl * 8;
            const float bv = (tr_nl < valid_kv) ? lds.beta_val[tr_nl] : 0.0F;
            prim::wait_lgkmcnt<0>();
            if (tr_nl < valid_kv) {
                const auto* vp = dev::gptr_const<std::uint16_t>(p->v_ptr) +
                    ((kv0 + tr_nl) * static_cast<std::int64_t>(nvh) + hv) * 128 + v_base + v_c0;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    lds.main_buf.upd.vt[v_c0 + e][tr_nl] =
                        prim::f32_to_bf16_fast(prim::bf16_to_f32(vp[e]) * bv);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) lds.main_buf.upd.vt[v_c0 + e][tr_nl] = 0u;
            }
        }
        __syncthreads();

        prim::vec4_fp32 u_reg[2];
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int jh = 0; jh < 2; ++jh) {
                acc = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.t_bf16[mh * 16 + r_nl], jh * 16 + g_nl * 4),
                    dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave_nl * 16 + r_nl], jh * 16 + g_nl * 4),
                    acc);
            }
            prim::wait_lgkmcnt<0>();
            u_reg[mh] = dev::mmac_to_contig(acc, r_nl, g_nl);
            prim::wait_lgkmcnt<0>();
        }

        prim::vec4_bf16 w_my[2][2];
#pragma unroll
        for (int kw = 0; kw < 2; ++kw) {
            const int kt_own = wave_nl * 2 + kw;
            const prim::vec4_bf16 b_k0 = dev::load_lds_bf16x4(lds.main_buf.upd.kt[kt_own * 16 + r_nl], 0 + g_nl * 4);
            const prim::vec4_bf16 b_k1 = dev::load_lds_bf16x4(lds.main_buf.upd.kt[kt_own * 16 + r_nl], 16 + g_nl * 4);
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.t_bf16[mh * 16 + r_nl], 0 + g_nl * 4), b_k0, acc);
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.t_bf16[mh * 16 + r_nl], 16 + g_nl * 4), b_k1, acc);
                prim::wait_lgkmcnt<0>();
                w_my[mh][kw] = dev::pack_bf16x4(dev::mmac_to_contig(acc, r_nl, g_nl));
                prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

#pragma unroll
        for (int kw = 0; kw < 2; ++kw) {
            const int kt_own = wave_nl * 2 + kw;
            dev::store_lds_bf16x4(lds.main_buf.k_rm[0 * 16 + r_nl], kt_own * 16 + g_nl * 4, w_my[0][kw]);
            dev::store_lds_bf16x4(lds.main_buf.k_rm[1 * 16 + r_nl], kt_own * 16 + g_nl * 4, w_my[1][kw]);
        }
        __syncthreads();

        prim::vec4_fp32 vnew_reg[2];
        {
            prim::vec4_bf16 w_frag[2][kKTiles];
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
                    w_frag[mh][kt] = dev::load_lds_bf16x4(lds.main_buf.k_rm[mh * 16 + r_nl], kt * 16 + g_nl * 4);
                }
                prim::wait_lgkmcnt<0>();
            }
            __syncthreads();

#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const int k_idx = kt * 16 + r_nl;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lds.main_buf.ht[wave_nl * 16 + dev::mmac_raw_col16(g_nl, i)][k_idx] =
                        prim::f32_to_bf16_fast(h_reg[kt][i]);
                }
                prim::wait_lgkmcnt<0>();
            }
            __syncthreads();

#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 wh{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
                    wh = dev::mmac_bf16(
                        w_frag[mh][kt],
                        dev::load_lds_bf16x4(lds.main_buf.ht[wave_nl * 16 + r_nl], kt * 16 + g_nl * 4),
                        wh);
                    if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                }
                wh = dev::mmac_to_contig(wh, r_nl, g_nl);
                prim::wait_lgkmcnt<0>();
                const float mv = ((mh * 16 + r_nl) < valid_kv) ? 1.0F : 0.0F;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    vnew_reg[mh][i] = mv * (u_reg[mh][i] - wh[i]);
                }
            }
        }
        __syncthreads();

        {
            const float gt = (tr_nl < valid_kv) ? lds.gamma_tail[tr_nl] : 0.0F;
            prim::wait_lgkmcnt<0>();
#pragma unroll
            for (int p2 = 0; p2 < 8; ++p2) {
                const std::uint16_t k0 = static_cast<std::uint16_t>(k_pk[p2] & 0xFFFFu);
                const std::uint16_t k1 = static_cast<std::uint16_t>(k_pk[p2] >> 16);
                lds.main_buf.upd.kt[tc0_nl + 2 * p2 + 0][tr_nl] =
                    prim::f32_to_bf16_fast(prim::bf16_to_f32(k0) * gt);
                lds.main_buf.upd.kt[tc0_nl + 2 * p2 + 1][tr_nl] =
                    prim::f32_to_bf16_fast(prim::bf16_to_f32(k1) * gt);
                if ((p2 & 3) == 3) prim::wait_lgkmcnt<0>();
            }
        }
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.main_buf.upd.vt[wave_nl * 16 + g_nl * 4 + i][mh * 16 + r_nl] =
                    prim::f32_to_bf16_fast(vnew_reg[mh][i]);
            }
        }
        __syncthreads();

        const float gc = lds.gamma_chunk;
        const prim::vec4_bf16 b_vn0 = dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave_nl * 16 + r_nl], 0 + g_nl * 4);
        const prim::vec4_bf16 b_vn1 = dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave_nl * 16 + r_nl], 16 + g_nl * 4);
        prim::wait_lgkmcnt<0>();
#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            prim::vec4_fp32 h_cur{
                h_reg[kt][0] * gc, h_reg[kt][1] * gc, h_reg[kt][2] * gc, h_reg[kt][3] * gc};
            h_cur = dev::mmac_bf16(dev::load_lds_bf16x4(lds.main_buf.upd.kt[kt * 16 + r_nl], 0 + g_nl * 4), b_vn0, h_cur);
            h_cur = dev::mmac_bf16(dev::load_lds_bf16x4(lds.main_buf.upd.kt[kt * 16 + r_nl], 16 + g_nl * 4), b_vn1, h_cur);
            if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
            h_reg[kt] = h_cur;
        }
        __syncthreads();
    }
#else
    (void)args_in;
#endif
}

// ============================================================================
// Stage 2: 8-Wave (512-Thread) Reverse dH Scan (`16` V-cols/wave -> 0 `vp` loop!)
// ============================================================================
struct GdpBwdStage2Lds {
    static constexpr int kPadK = dev::kPadBf16<128>;
    union {
        struct {
            std::uint16_t q[32][kPadK];     //  8,448 B
            std::uint16_t k[32][kPadK];     //  8,448 B
        } qk;
        float l_f32[32][33];                //  4,224 B
        std::uint16_t vt_all[128][36];      //  9,216 B (all 128 V-cols transposed!)
        std::uint16_t h_k[128][68];         // 17,408 B
        struct {
            std::uint16_t a[32][68];        //  4,352 B (dO_virt or dV_tilde [32, 64])
            std::uint16_t b[32][68];        //  4,352 B (V_new [32, 64])
            std::uint16_t at[64][36];       //  4,608 B
            std::uint16_t bt[64][36];       //  4,608 B
        } pv;                               // 17,920 B
        float f_buf[32][129];               // 16,512 B (FP32 staging for Q15/dG/dBeta)
    } main_buf;                             // 17,920 B
    std::uint16_t sq_bf16[32][36];          //  2,304 B
    std::uint16_t t_mat_lds[32][36];        //  2,304 B (retains T_mat on-chip -> 0 t_quad/aqk_quad/w_pk VGPRs!)
    float g_l2[32];                         //    128 B
    float dg_mult[16];                      //     64 B
    float gamma_init[32];                   //    128 B (reused for dg_diff at chunk end!)
    float gamma_tail[32];                   //    128 B
    float beta_val[32];                     //    128 B
    float dbeta_mult[32];                   //    128 B
    float dbeta_acc[32];                    //    128 B
    float wave_red[8];                      //     32 B
    std::int64_t seq_tok0;                  //      8 B
    int seq_tokens;                         //      4 B
    int chunk0;                             //      4 B
    int seq;                                //      4 B
    int hv;                                 //      4 B
    float gamma_chunk;                      //      4 B
    GdpBwdArgs args;
};
static_assert(sizeof(GdpBwdStage2Lds) <= 24576u, "GdpBwdStage2Lds <= 24,576 B (2blk/16w, 0 FLAG-LDS-24K)");

__device__ __forceinline__ int gdp_div_nh(int u, int nh) {
    return (nh == 2) ? (u >> 1) : ((nh == 4) ? (u >> 2) : ((u * 43) >> 7));
}

__global__ __launch_bounds__(512, 4)
void gdp_bwd_rev_dh_kernel(GdpBwdArgs args_in) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    constexpr int kWaves = 8;
    constexpr int kThreads = 512;
    constexpr int kKTiles = 8;  // 1 K-tile per wave for dq/dk accumulators!

    __shared__ GdpBwdStage2Lds lds;
    const int tid = static_cast<int>(threadIdx.x);
    const auto* p = dev::stage_args_lds(lds.args, args_in, tid);

    const int seq_hv = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int nvh0 = prim::readfirstlane(static_cast<int>(p->nvh));
    const int seq0 = prim::readfirstlane(seq_hv / nvh0);
    const int hv0 = prim::readfirstlane(seq_hv - seq0 * nvh0);
    if (seq0 >= p->num_sequences) return;

    std::int64_t seq_tok0_init = 0;
    int seq_tokens_init = 0, chunk0_init = 0, seq_chunks = 0;
    dev::locate_seq(
        p->is_varlen, static_cast<int>(p->cq), p->per_seq_tokens, p->num_sequences,
        p->d_cu_seqlens, p->d_chunk_offsets, seq0,
        seq_tok0_init, seq_tokens_init, chunk0_init, seq_chunks);
    if (tid == 0) {
        lds.seq_tok0 = seq_tok0_init;
        lds.seq_tokens = seq_tokens_init;
        lds.chunk0 = chunk0_init;
        lds.seq = seq0;
        lds.hv = hv0;
    }
    __syncthreads();

    prim::vec4_fp32 dh_reg[kKTiles];
#pragma unroll
    for (int kt = 0; kt < kKTiles; ++kt) {
        dh_reg[kt] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
    }
    if (p->dht_ptr != nullptr) {
        const int wave0 = prim::readfirstlane(tid >> 6);
        const int lane0 = tid & 63;
        const int r0 = lane0 & 15;
        const int g0 = lane0 >> 4;
        const bool vf0 = (p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
        const auto* dht_h = dev::gptr_const<float>(p->dht_ptr) +
            (static_cast<std::int64_t>(seq0) * nvh0 + hv0) * 16384LL;
#pragma unroll 1
        for (int sp = 0; sp < 4; ++sp) {
#pragma unroll 1
            for (int base = 0; base < 32 * 128; base += kThreads) {
                const int idx = base + tid;
                const int v_loc = vf0 ? (idx >> 7) : (idx & 31);
                const int k_idx = vf0 ? (idx & 127) : (idx >> 5);
                const int v_idx = sp * 32 + v_loc;
                const std::int64_t off = vf0
                    ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                    : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                lds.main_buf.f_buf[v_loc][k_idx] = dht_h[off];
            }
            __syncthreads();
            if ((wave0 >> 1) == sp) {
                const int sub_w = wave0 & 1;
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dh_reg[kt][i] =
                            lds.main_buf.f_buf[sub_w * 16 + dev::mmac_raw_col16(g0, i)][kt * 16 + r0];
                    }
                    if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();
        }
    }

#pragma unroll 1
    for (int lc = seq_chunks - 1; lc >= 0; --lc) {
        int tid_nl = dev::no_licm(tid);
        int wave = prim::readfirstlane(tid_nl >> 6);
        int lane = tid_nl & 63;
        int r = lane & 15;
        int g = lane >> 4;
        int v_wave0 = wave * 16;
        int qk_row = tid_nl >> 4;
        int qk_sub = tid_nl & 15;
        int qk_c0 = qk_sub * 8;

        const int nvh = prim::readfirstlane(static_cast<int>(p->nvh));
        const int hv = prim::readfirstlane(lds.hv);
        const int nh = prim::readfirstlane(static_cast<int>(p->nh));
        const int cq = prim::readfirstlane(static_cast<int>(p->cq));
        const int chunk_id = prim::readfirstlane(lds.chunk0) + lc;
        const std::int64_t seq_tok0 =
            static_cast<std::int64_t>(prim::readfirstlane_u64(static_cast<std::uint64_t>(lds.seq_tok0)));
        const int seq_tokens = prim::readfirstlane(lds.seq_tokens);
        const std::int64_t tok0 = seq_tok0 + static_cast<std::int64_t>(lc) * cq;
        const int rem_q = seq_tokens - lc * cq;
        const int valid_q = (rem_q < cq) ? rem_q : cq;
        const int valid_kv = valid_q * nh;
        const std::int64_t kv0 = tok0 * static_cast<std::int64_t>(nh);
        const std::size_t slot_idx =
            static_cast<std::size_t>(chunk_id) * static_cast<std::size_t>(nvh) + hv;
        auto* slot_bytes = dev::gptr_mut<std::uint8_t>(p->qk_hv_ptr) + slot_idx * 16384u;
        auto* q_hat_slot = reinterpret_cast<__attribute__((address_space(1))) std::uint16_t*>(slot_bytes);
        auto* k_hat_slot = reinterpret_cast<__attribute__((address_space(1))) std::uint16_t*>(slot_bytes + 8192u);

        if (tid_nl < 32) {
            float gl2 = 0.0F, dgm = 1.0F, bv = 0.0F, dbm = 0.0F;
            if (tid_nl < valid_kv) {
                const int tau = gdp_div_nh(tid_nl, nh);
                if (tid_nl == tau * nh) {
                    eval_gdp_g_and_grad(p, tok0 + tau, hv, gl2, dgm);
                    lds.dg_mult[tau] = dgm;
                }
                eval_gdp_beta_and_grad(p, kv0 + tid_nl, hv, bv, dbm);
            }
            lds.g_l2[tid_nl] = gl2;
            lds.beta_val[tid_nl] = bv;
            lds.dbeta_mult[tid_nl] = dbm;
            lds.dbeta_acc[tid_nl] = 0.0F;
        }

        // Load unscaled Q_hat [32, 128] (active at u % nh == nh - 1) then K_hat [32, 128] via rolled 2-pass loop (-900 B .text, -8 VGPRs!)
        {
            const int hq = prim::readfirstlane(hv / static_cast<int>(p->gva));
            const int tau = gdp_div_nh(qk_row, nh);
            const bool q_active = (qk_row < valid_kv) && ((qk_row - tau * nh) == nh - 1);
            const bool do_l2 = (p->flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u;
#pragma unroll 1
            for (int is_k = 0; is_k < 2; ++is_k) {
                const bool act = (is_k == 0) ? q_active : (qk_row < valid_kv);
                float v[8];
                float v_sq = 0.0F;
                if (act) {
                    const auto* src_p = dev::gptr_const<std::uint16_t>((is_k == 0) ? p->q_ptr : p->k_ptr) +
                        (((is_k == 0) ? (tok0 + tau) : (kv0 + qk_row)) * static_cast<std::int64_t>(p->nqh) + hq) * 128 + qk_c0;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float f = prim::bf16_to_f32(src_p[e]);
                        v[e] = f;
                        v_sq = fmaf(f, f, v_sq);
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) v[e] = 0.0F;
                }
                float v_sc = act ? 1.0F : 0.0F;
                if (do_l2) {
                    v_sq += prim::dpp_quad_swap_1_f32(v_sq);
                    v_sq += prim::dpp_quad_swap_2_f32(v_sq);
                    v_sq += prim::shfl_swap_f32<4>(v_sq);
                    v_sq += prim::shfl_swap_f32<8>(v_sq);
                    prim::wait_lgkmcnt<0>();
                    if (act) v_sc *= dev::rsqrt_exact(v_sq + p->l2norm_eps);
                }
                std::uint16_t* dst_lds = (is_k == 0) ? lds.main_buf.qk.q[qk_row] : lds.main_buf.qk.k[qk_row];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    dst_lds[qk_c0 + e] = prim::f32_to_bf16_fast(v[e] * v_sc);
                }
                prim::wait_lgkmcnt<0>();
            }
#pragma unroll 1
            for (int e = 0; e < 8; ++e) {
                q_hat_slot[qk_row * 128 + qk_c0 + e] = lds.main_buf.qk.q[qk_row][qk_c0 + e];
                k_hat_slot[qk_row * 128 + qk_c0 + e] = lds.main_buf.qk.k[qk_row][qk_c0 + e];
                prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        if (tid_nl < 32) {
            float acc_i = 0.0F;
            for (int m = 0; m <= tid_nl; ++m) acc_i += lds.g_l2[m];
            lds.gamma_init[tid_nl] = (tid_nl < valid_kv) ? dev::hw_exp2(acc_i) : 0.0F;
            float acc_t = 0.0F;
            for (int m = tid_nl + 1; m < valid_kv; ++m) acc_t += lds.g_l2[m];
            lds.gamma_tail[tid_nl] = (tid_nl < valid_kv) ? dev::hw_exp2(acc_t) : 0.0F;
            if (tid_nl == valid_kv - 1) lds.gamma_chunk = dev::hw_exp2(acc_i);
        }
        __syncthreads();

        // Compute K_hat @ K_hat^T and Q_hat @ K_hat^T unconditionally across all waves!
        prim::vec4_fp32 kk_quad{0.0F, 0.0F, 0.0F, 0.0F};
        prim::vec4_fp32 aqk_quad{0.0F, 0.0F, 0.0F, 0.0F};
        {
            const int sub_w = wave & 3;
            const int rh = (sub_w == 1 || sub_w == 2) ? 1 : 0;
            const int ch = (sub_w >= 2) ? 1 : 0;
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const prim::vec4_bf16 a_q =
                    dev::load_lds_bf16x4(lds.main_buf.qk.q[rh * 16 + r], kt * 16 + g * 4);
                const prim::vec4_bf16 a_k =
                    dev::load_lds_bf16x4(lds.main_buf.qk.k[rh * 16 + r], kt * 16 + g * 4);
                const prim::vec4_bf16 b_k =
                    dev::load_lds_bf16x4(lds.main_buf.qk.k[ch * 16 + r], kt * 16 + g * 4);
                if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                kk_quad = dev::mmac_bf16(a_k, b_k, kk_quad);
                aqk_quad = dev::mmac_bf16(a_q, b_k, aqk_quad);
            }
            kk_quad = dev::mmac_to_contig(kk_quad, r, g);
            prim::wait_lgkmcnt<0>();
            aqk_quad = dev::mmac_to_contig(aqk_quad, r, g);
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        {
#pragma unroll 1
            for (int idx = tid_nl; idx < 32 * 36; idx += kThreads) (&lds.sq_bf16[0][0])[idx] = 0u;
        }
        __syncthreads();

        // Stage kk_quad/aqk_quad into upper half of f_buf (offset >= 8,256 B > sizeof(l_f32) = 4,224 B) so exp2 loop stays rolled!
        static_assert(sizeof(lds.main_buf.l_f32) <= 16u * 129u * sizeof(float), "f_buf[16..] disjoint from l_f32");
        {
            const int sub_w = wave & 3;
            const int rh = (sub_w == 1 || sub_w == 2) ? 1 : 0;
            const int ch = (sub_w >= 2) ? 1 : 0;
            const int row_i = rh * 16 + r;
            const int col_j0 = ch * 16 + g * 4;
            if (wave < 4) {
                const int fr = 16 + (row_i >> 1);
                const int fc = (row_i & 1) * 32 + col_j0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lds.main_buf.f_buf[fr][fc + i] = kk_quad[i];
                    lds.main_buf.f_buf[fr][64 + fc + i] = aqk_quad[i];
                }
                prim::wait_lgkmcnt<0>();
            }
            const float bi = (row_i < valid_kv) ? lds.beta_val[row_i] : 0.0F;
            const float sc_loc = p->scale;
            const int fr = 16 + (row_i >> 1);
            const int fc = (row_i & 1) * 32 + col_j0;
#pragma unroll 1
            for (int i = 0; i < 4; ++i) {
                const int col_j = col_j0 + i;
                float l_val = 0.0F, a_val = 0.0F;
                if (wave < 3 && row_i < valid_kv && col_j <= row_i && col_j < valid_kv) {
                    float gs = 0.0F;
                    for (int m = col_j + 1; m <= row_i; ++m) gs += lds.g_l2[m];
                    const float gam = dev::hw_exp2(gs);
                    a_val = sc_loc * lds.main_buf.f_buf[fr][64 + fc + i] * gam;
                    if (col_j < row_i) l_val = bi * gam * lds.main_buf.f_buf[fr][fc + i];
                }
                if (wave < 3) {
                    lds.sq_bf16[col_j][row_i] = prim::f32_to_bf16_fast(a_val);
                }
                if (wave < 4) {
                    lds.main_buf.l_f32[row_i][col_j] = l_val;
                }
                prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        dev::invert_unit_lower_32x32_wave0(lds.main_buf.l_f32, valid_kv, tid_nl);
        __syncthreads();

        // Store T_mat in lds.t_mat_lds (0 t_quad/aqk_quad/w_pk VGPRs retained!)
        if (wave < 4) {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave >= 2) ? 1 : 0;
            const int row_i = rh * 16 + r;
            const int col_j0 = ch * 16 + g * 4;
            prim::vec4_fp32 t_q;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                t_q[i] = lds.main_buf.l_f32[row_i][col_j0 + i];
            }
            dev::store_lds_bf16x4(lds.t_mat_lds[row_i], col_j0, dev::pack_bf16x4(t_q));
        }
        __syncthreads();

        // Recompute U = T_mat @ (beta * V) across ALL 8 waves (128 V-cols) first via vt_all[128][36]!
        {
            const float bv = (qk_row < valid_kv) ? lds.beta_val[qk_row] : 0.0F;
            prim::wait_lgkmcnt<0>();
            if (qk_row < valid_kv) {
                const auto* vp_g = dev::gptr_const<std::uint16_t>(p->v_ptr) +
                    ((kv0 + qk_row) * static_cast<std::int64_t>(nvh) + hv) * 128 + qk_c0;
#pragma unroll 1
                for (int e = 0; e < 8; ++e) {
                    lds.main_buf.vt_all[qk_c0 + e][qk_row] =
                        prim::f32_to_bf16_fast(prim::bf16_to_f32(vp_g[e]) * bv);
                    prim::wait_lgkmcnt<0>();
                }
            } else {
#pragma unroll 1
                for (int e = 0; e < 8; ++e) lds.main_buf.vt_all[qk_c0 + e][qk_row] = 0u;
            }
        }
        __syncthreads();

        prim::vec4_fp32 vnew_my[2];
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int jh = 0; jh < 2; ++jh) {
                acc = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.t_mat_lds[mh * 16 + r], jh * 16 + g * 4),
                    dev::load_lds_bf16x4(lds.main_buf.vt_all[v_wave0 + r], jh * 16 + g * 4),
                    acc);
            }
            prim::wait_lgkmcnt<0>();
            vnew_my[mh] = dev::mmac_to_contig(acc, r, g);
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        // Compute W = T_mat @ (beta * gamma_init * K_hat) directly into main_buf.qk.q (0 w_pk VGPRs!)
        {
            const float bg = (qk_row < valid_kv) ? (lds.beta_val[qk_row] * lds.gamma_init[qk_row]) : 0.0F;
            prim::wait_lgkmcnt<0>();
#pragma unroll 1
            for (int e = 0; e < 8; ++e) {
                const std::uint16_t kb = k_hat_slot[qk_row * 128 + qk_c0 + e];
                lds.main_buf.h_k[qk_c0 + e][qk_row] =
                    prim::f32_to_bf16_fast(prim::bf16_to_f32(kb) * bg);
                prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        {
            prim::vec4_bf16 w_own[2];
            const prim::vec4_bf16 bk0 = dev::load_lds_bf16x4(lds.main_buf.h_k[wave * 16 + r], 0 + g * 4);
            const prim::vec4_bf16 bk1 = dev::load_lds_bf16x4(lds.main_buf.h_k[wave * 16 + r], 16 + g * 4);
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.t_mat_lds[mh * 16 + r], 0 + g * 4), bk0, acc);
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.t_mat_lds[mh * 16 + r], 16 + g * 4), bk1, acc);
                prim::wait_lgkmcnt<0>();
                w_own[mh] = dev::pack_bf16x4(dev::mmac_to_contig(acc, r, g));
                prim::wait_lgkmcnt<0>();
            }
            __syncthreads();
            dev::store_lds_bf16x4(lds.main_buf.qk.q[0 * 16 + r], wave * 16 + g * 4, w_own[0]);
            dev::store_lds_bf16x4(lds.main_buf.qk.q[1 * 16 + r], wave * 16 + g * 4, w_own[1]);
        }
        __syncthreads();

        // Compute V_new = U - W @ H_before by streaming H_before^T 32 V-cols/pass!
        const auto* hc_base = dev::gptr_const<std::uint16_t>(p->h_ckpt_ptr) +
            (static_cast<std::int64_t>(chunk_id) * nvh + hv) * 16384LL;

#pragma unroll 1
        for (int wp2 = 0; wp2 < kWaves / 2; ++wp2) {
            const int w_loc = wave & 1;
            if ((wave >> 1) == wp2) {
                const bool vf_loc = (p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
#pragma unroll 1
                for (int kt = 0; kt < kKTiles; ++kt) {
                    const int k_idx = kt * 16 + r;
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        const int v_idx = v_wave0 + dev::mmac_raw_col16(g, i);
                        const std::int64_t off = vf_loc
                            ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                            : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                        lds.main_buf.qk.k[w_loc * 16 + dev::mmac_raw_col16(g, i)][k_idx] = hc_base[off];
                    }
                    prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 wh{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
                    wh = dev::mmac_bf16(
                        dev::load_lds_bf16x4(lds.main_buf.qk.q[mh * 16 + r], kt * 16 + g * 4),
                        dev::load_lds_bf16x4(lds.main_buf.qk.k[w_loc * 16 + r], kt * 16 + g * 4),
                        wh);
                    if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                }
                wh = dev::mmac_to_contig(wh, r, g);
                prim::wait_lgkmcnt<0>();
                if ((wave >> 1) == wp2) {
                    const float mv = ((mh * 16 + r) < valid_kv) ? 1.0F : 0.0F;
                    vnew_my[mh][0] = mv * (vnew_my[mh][0] - wh[0]);
                    vnew_my[mh][1] = mv * (vnew_my[mh][1] - wh[1]);
                    vnew_my[mh][2] = mv * (vnew_my[mh][2] - wh[2]);
                    vnew_my[mh][3] = mv * (vnew_my[mh][3] - wh[3]);
                }
            }
            __syncthreads();
        }

        // Refresh tid_nl mid-chunk
        tid_nl = dev::no_licm(tid);
        wave = prim::readfirstlane(tid_nl >> 6);
        lane = tid_nl & 63;
        r = lane & 15;
        g = lane >> 4;
        v_wave0 = wave * 16;
        qk_row = tid_nl >> 4;
        qk_sub = tid_nl & 15;
        qk_c0 = qk_sub * 8;

        // A_qk^T is ALREADY in lds.sq_bf16! Load dO_virt & V_new per half-panel -> accumulate daqk_acc & cache only do_t_my/vn_t_my!
        prim::vec4_bf16 do_t_my[2], vn_t_my[2];
        prim::vec4_fp32 daqk_acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll 1
        for (int hp = 0; hp < 2; ++hp) {
            const int hp_my = wave >> 2;
            const int sub_w = wave & 3;
            if (hp_my == hp) {
                const int vc_loc = sub_w * 16 + g * 4;
                dev::store_lds_bf16x4(lds.main_buf.pv.b[0 * 16 + r], vc_loc, dev::pack_bf16x4(vnew_my[0]));
                dev::store_lds_bf16x4(lds.main_buf.pv.b[1 * 16 + r], vc_loc, dev::pack_bf16x4(vnew_my[1]));
                prim::wait_lgkmcnt<0>();
                const int vc_glob = v_wave0 + g * 4;
#pragma unroll 1
                for (int mh = 0; mh < 2; ++mh) {
                    const int row_u = mh * 16 + r;
                    const int tau = gdp_div_nh(row_u, nh);
                    const bool emit = (row_u < valid_kv) && ((row_u - tau * nh) == nh - 1);
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        std::uint16_t do_b = 0u;
                        if (emit) {
                            do_b = dev::gptr_const<std::uint16_t>(p->dout_ptr)[
                                ((tok0 + tau) * static_cast<std::int64_t>(nvh) + hv) * 128 + vc_glob + i];
                        }
                        const std::uint16_t vn_b = lds.main_buf.pv.b[row_u][vc_loc + i];
                        lds.main_buf.pv.a[row_u][vc_loc + i] = do_b;
                        lds.main_buf.pv.at[vc_loc + i][row_u] = do_b;
                        lds.main_buf.pv.bt[vc_loc + i][row_u] = vn_b;
                        prim::wait_lgkmcnt<0>();
                    }
                }
            }
            __syncthreads();

            {
                const int rh = (sub_w == 1 || sub_w == 2) ? 1 : 0;
                const int ch = (sub_w >= 2) ? 1 : 0;
#pragma unroll
                for (int vt = 0; vt < 4; ++vt) {
                    daqk_acc = dev::mmac_bf16(
                        dev::load_lds_bf16x4(lds.main_buf.pv.a[rh * 16 + r], vt * 16 + g * 4),
                        dev::load_lds_bf16x4(lds.main_buf.pv.b[ch * 16 + r], vt * 16 + g * 4),
                        daqk_acc);
                }
                prim::wait_lgkmcnt<0>();
            }
            if (hp_my == hp) {
#pragma unroll
                for (int mh = 0; mh < 2; ++mh) {
                    do_t_my[mh] = dev::load_lds_bf16x4(lds.main_buf.pv.at[sub_w * 16 + r], mh * 16 + g * 4);
                    vn_t_my[mh] = dev::load_lds_bf16x4(lds.main_buf.pv.bt[sub_w * 16 + r], mh * 16 + g * 4);
                }
                prim::wait_lgkmcnt<0>();
            }
            __syncthreads();
        }

        // Compute dV_new_intra = A_qk^T @ do_t_my across all 8 waves simultaneously!
        prim::vec4_fp32 dvnew_my[2];
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int ih = 0; ih < 2; ++ih) {
                acc = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], ih * 16 + g * 4),
                    do_t_my[ih],
                    acc);
            }
            prim::wait_lgkmcnt<0>();
            dvnew_my[mh] = dev::mmac_to_contig(acc, r, g);
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        // Add gamma_tail * (K_hat @ dH_after) to dvnew_my!
#pragma unroll 1
        for (int e = 0; e < 8; ++e) {
            lds.main_buf.qk.q[qk_row][qk_c0 + e] = k_hat_slot[qk_row * 128 + qk_c0 + e];
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        float dh_amax = 0.0F;
#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) dh_amax = fmaxf(dh_amax, fabsf(dh_reg[kt][i]));
        }
        const float dh_wmax = prim::warp_max_64(dh_amax);
        float dh_sc = 1.0F, dh_isc = 1.0F;
        if (dh_wmax > 0.0F && (dh_wmax > 64.0F || dh_wmax < 0.015625F)) {
            int exp_i = 0;
            frexpf(dh_wmax, &exp_i);
            dh_sc = ldexpf(1.0F, -exp_i);
            dh_isc = ldexpf(1.0F, exp_i);
        }

#pragma unroll 1
        for (int wp2 = 0; wp2 < kWaves / 2; ++wp2) {
            const int w_loc = wave & 1;
            if ((wave >> 1) == wp2) {
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
                    const int k_idx = kt * 16 + r;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        lds.main_buf.qk.k[w_loc * 16 + dev::mmac_raw_col16(g, i)][k_idx] =
                            prim::f32_to_bf16_fast(dh_reg[kt][i] * dh_sc);
                    }
                    prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
                    acc = dev::mmac_bf16(
                        dev::load_lds_bf16x4(lds.main_buf.qk.q[mh * 16 + r], kt * 16 + g * 4),
                        dev::load_lds_bf16x4(lds.main_buf.qk.k[w_loc * 16 + r], kt * 16 + g * 4),
                        acc);
                    if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                }
                acc = dev::mmac_to_contig(acc, r, g);
                prim::wait_lgkmcnt<0>();
                if ((wave >> 1) == wp2) {
                    const float gt = ((mh * 16 + r) < valid_kv) ? (lds.gamma_tail[mh * 16 + r] * dh_isc) : 0.0F;
                    dvnew_my[mh][0] = fmaf(acc[0], gt, dvnew_my[mh][0]);
                    dvnew_my[mh][1] = fmaf(acc[1], gt, dvnew_my[mh][1]);
                    dvnew_my[mh][2] = fmaf(acc[2], gt, dvnew_my[mh][2]);
                    dvnew_my[mh][3] = fmaf(acc[3], gt, dvnew_my[mh][3]);
                }
            }
            __syncthreads();
        }

        // Stage T_mat^T from lds.t_mat_lds into sq_bf16 and dV_new^T [128][36] into vt_all -> dV_tilde = T_mat^T @ dV_new!
#pragma unroll 1
        for (int idx = tid_nl; idx < 32 * 36; idx += kThreads) (&lds.sq_bf16[0][0])[idx] = 0u;
        __syncthreads();
        if (wave < 3) {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave == 2) ? 1 : 0;
            const prim::vec4_bf16 tb = dev::load_lds_bf16x4(lds.t_mat_lds[rh * 16 + r], ch * 16 + g * 4);
            prim::wait_lgkmcnt<0>();
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.sq_bf16[ch * 16 + g * 4 + i][rh * 16 + r] = tb[i];
            }
        }
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int row_u = mh * 16 + r;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.main_buf.vt_all[v_wave0 + g * 4 + i][row_u] = prim::f32_to_bf16_fast(dvnew_my[mh][i]);
            }
        }
        __syncthreads();

        prim::vec4_bf16 dvnew_t_my[2];
        prim::vec4_fp32 dvtilde_my[2];
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            dvnew_t_my[mh] = dev::load_lds_bf16x4(lds.main_buf.vt_all[v_wave0 + r], mh * 16 + g * 4);
        }
        prim::wait_lgkmcnt<0>();
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int ih = 0; ih < 2; ++ih) {
                acc = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], ih * 16 + g * 4),
                    dvnew_t_my[ih],
                    acc);
            }
            prim::wait_lgkmcnt<0>();
            dvtilde_my[mh] = dev::mmac_to_contig(acc, r, g);
            prim::wait_lgkmcnt<0>();
        }

        // Stage dvtilde_my into f_buf so dV & <dV_tilde, V> writeback stays rolled (-1.2 KiB .text!)
        prim::vec4_bf16 dvt_rm[2];
        __syncthreads();
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            dvt_rm[mh] = dev::pack_bf16x4(dvtilde_my[mh]);
            const int row_u = mh * 16 + r;
            const int vc_glob = v_wave0 + g * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.main_buf.f_buf[row_u][vc_glob + i] = dvtilde_my[mh][i];
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int mh = 0; mh < 2; ++mh) {
            const int row_u = mh * 16 + r;
            const int vc_glob = v_wave0 + g * 4;
            float db_part = 0.0F;
            if (row_u < valid_kv) {
                const std::int64_t off =
                    ((kv0 + row_u) * static_cast<std::int64_t>(nvh) + hv) * 128 + vc_glob;
                const auto* vp_g = dev::gptr_const<std::uint16_t>(p->v_ptr) + off;
                auto* dv_g = dev::gptr_mut<std::uint16_t>(p->dv_ptr) + off;
                const float bv = lds.beta_val[row_u];
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const float dvt_v = lds.main_buf.f_buf[row_u][vc_glob + i];
                    const float vf = prim::bf16_to_f32(vp_g[i]);
                    db_part = fmaf(dvt_v, vf, db_part);
                    dv_g[i] = prim::f32_to_bf16_fast(bv * dvt_v);
                    prim::wait_lgkmcnt<0>();
                }
            }
            db_part += prim::bpermute_f32(db_part, r + 16 * (g ^ 1));
            db_part += prim::bpermute_f32(db_part, r + 16 * (g ^ 2));
            prim::wait_lgkmcnt<0>();
#pragma unroll 1
            for (int w_turn = 0; w_turn < kWaves; ++w_turn) {
                if (wave == w_turn && g == 0 && row_u < valid_kv) {
                    lds.dbeta_acc[row_u] += db_part;
                }
                __syncthreads();
            }
        }

        // Refresh tid_nl before inter-chunk + intra-chunk Q/K epilogue
        tid_nl = dev::no_licm(tid);
        wave = prim::readfirstlane(tid_nl >> 6);
        lane = tid_nl & 63;
        r = lane & 15;
        g = lane >> 4;
        v_wave0 = wave * 16;
        qk_row = tid_nl >> 4;
        qk_sub = tid_nl & 15;
        qk_c0 = qk_sub * 8;

        // Accumulate dl_acc & dkt_acc[2] first using vn_t_my transposed (0 vn_rm/do_rm/w_pk VGPRs!), then run H_after + dh_reg!
        prim::vec4_fp32 dl_acc{0.0F, 0.0F, 0.0F, 0.0F};
        prim::vec4_fp32 dkt_acc[2] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};

#pragma unroll 1
        for (int hp = 0; hp < 2; ++hp) {
            const int hp_my = wave >> 2;
            const int sub_w = wave & 3;
            if (hp_my == hp) {
                dev::store_lds_bf16x4(lds.main_buf.pv.a[0 * 16 + r], sub_w * 16 + g * 4, dvt_rm[0]);
                dev::store_lds_bf16x4(lds.main_buf.pv.a[1 * 16 + r], sub_w * 16 + g * 4, dvt_rm[1]);
#pragma unroll
                for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        lds.main_buf.pv.b[mh * 16 + g * 4 + i][sub_w * 16 + r] = vn_t_my[mh][i];
                    }
                }
            }
            if (hp_my == hp && lane == 0) {
                lds.wave_red[sub_w] = dh_wmax;
            }
            __syncthreads();

            // 1) dl_acc += dV_tilde_hp @ V_new_hp^T
            {
                const int rh = (sub_w == 1 || sub_w == 2) ? 1 : 0;
                const int ch = (sub_w >= 2) ? 1 : 0;
#pragma unroll
                for (int vt = 0; vt < 4; ++vt) {
                    dl_acc = dev::mmac_bf16(
                        dev::load_lds_bf16x4(lds.main_buf.pv.a[rh * 16 + r], vt * 16 + g * 4),
                        dev::load_lds_bf16x4(lds.main_buf.pv.b[ch * 16 + r], vt * 16 + g * 4),
                        dl_acc);
                }
                prim::wait_lgkmcnt<0>();
            }
            __syncthreads();

            // 2) Uniform half-panel scale for dH_after_hp -> dkt_acc += hp_isc * (V_new_hp @ dH_after_hp^T)
            const float hp_max = fmaxf(
                fmaxf(lds.wave_red[0], lds.wave_red[1]),
                fmaxf(lds.wave_red[2], lds.wave_red[3]));
            float hp_sc = 1.0F, hp_isc = 1.0F;
            if (hp_max > 0.0F && (hp_max > 64.0F || hp_max < 0.015625F)) {
                int exp_i = 0;
                frexpf(hp_max, &exp_i);
                hp_sc = ldexpf(1.0F, -exp_i);
                hp_isc = ldexpf(1.0F, exp_i);
            }
            if (hp_my == hp) {
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
                    const int k_idx = kt * 16 + r;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        lds.main_buf.h_k[k_idx][sub_w * 16 + dev::mmac_raw_col16(g, i)] =
                            prim::f32_to_bf16_fast(dh_reg[kt][i] * hp_sc);
                    }
                    prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();

#pragma unroll 1
            for (int sh = 0; sh < 2; ++sh) {
                if (hp_my == hp && (sub_w >> 1) == sh) {
                    const int loc_c = (sub_w & 1) * 16 + r;
#pragma unroll
                    for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            lds.sq_bf16[mh * 16 + g * 4 + i][loc_c] = vn_t_my[mh][i];
                        }
                    }
                }
                __syncthreads();
#pragma unroll
                for (int mh = 0; mh < 2; ++mh) {
                    prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                    for (int vt = 0; vt < 2; ++vt) {
                        acc = dev::mmac_bf16(
                            dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], vt * 16 + g * 4),
                            dev::load_lds_bf16x4(lds.main_buf.h_k[wave * 16 + r], (sh * 2 + vt) * 16 + g * 4),
                            acc);
                    }
                    prim::wait_lgkmcnt<0>();
                    acc = dev::mmac_to_contig(acc, r, g);
                    prim::wait_lgkmcnt<0>();
#pragma unroll
                    for (int i = 0; i < 4; ++i) dkt_acc[mh][i] = fmaf(acc[i], hp_isc, dkt_acc[mh][i]);
                }
                __syncthreads();
            }
        }

        // Compute H_after -> phi_after_lane = <dH_after, H_after>_F, and update dh_reg!
        {
            const float gt = (qk_row < valid_kv) ? lds.gamma_tail[qk_row] : 0.0F;
            const float gi = (qk_row < valid_kv) ? (p->scale * lds.gamma_init[qk_row]) : 0.0F;
            prim::wait_lgkmcnt<0>();
#pragma unroll 1
            for (int e = 0; e < 8; ++e) {
                const std::uint16_t kb = k_hat_slot[qk_row * 128 + qk_c0 + e];
                const std::uint16_t qb = q_hat_slot[qk_row * 128 + qk_c0 + e];
                lds.main_buf.h_k[qk_c0 + e][qk_row] =
                    prim::f32_to_bf16_fast(prim::bf16_to_f32(kb) * gt);
                lds.main_buf.h_k[qk_c0 + e][32 + qk_row] =
                    prim::f32_to_bf16_fast(prim::bf16_to_f32(qb) * gi);
                prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        float phi_after_lane = 0.0F;
        {
            const float gc = lds.gamma_chunk;
            const bool vf_loc = (p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
            const int step_kt = vf_loc ? 16 : 2048;
            int hc_off[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int v_idx = v_wave0 + dev::mmac_raw_col16(g, i);
                hc_off[i] = vf_loc ? (v_idx * 128 + r) : (r * 128 + v_idx);
            }
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const int k_idx = kt * 16 + r;
                prim::vec4_fp32 h_aft;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h_aft[i] = prim::bf16_to_f32(hc_base[hc_off[i]]) * gc;
                    hc_off[i] += step_kt;
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                h_aft = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.main_buf.h_k[k_idx], 0 + g * 4), vn_t_my[0], h_aft);
                h_aft = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.main_buf.h_k[k_idx], 16 + g * 4), vn_t_my[1], h_aft);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    phi_after_lane = fmaf(dh_reg[kt][i], h_aft[i], phi_after_lane);
                }
                prim::vec4_fp32 dh_cur{
                    dh_reg[kt][0] * gc, dh_reg[kt][1] * gc, dh_reg[kt][2] * gc, dh_reg[kt][3] * gc};
                dh_cur = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.main_buf.h_k[k_idx], 32 + g * 4), do_t_my[0], dh_cur);
                dh_cur = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.main_buf.h_k[k_idx], 48 + g * 4), do_t_my[1], dh_cur);
                prim::wait_lgkmcnt<0>();
                dh_reg[kt] = dh_cur;
            }
        }
        __syncthreads();

        // Recompute (-W)^T = (-T_mat @ (beta * gamma_init * K_hat))^T directly into main_buf.h_k (0 w_pk VGPRs!)
        {
            const float bg = (qk_row < valid_kv) ? (lds.beta_val[qk_row] * lds.gamma_init[qk_row]) : 0.0F;
            prim::wait_lgkmcnt<0>();
#pragma unroll 1
            for (int e = 0; e < 8; ++e) {
                const std::uint16_t kb = k_hat_slot[qk_row * 128 + qk_c0 + e];
                lds.main_buf.h_k[qk_c0 + e][qk_row] =
                    prim::f32_to_bf16_fast(prim::bf16_to_f32(kb) * bg);
                prim::wait_lgkmcnt<0>();
            }
            __syncthreads();
            prim::vec4_bf16 nw_own[2];
            const prim::vec4_bf16 bk0 = dev::load_lds_bf16x4(lds.main_buf.h_k[wave * 16 + r], 0 + g * 4);
            const prim::vec4_bf16 bk1 = dev::load_lds_bf16x4(lds.main_buf.h_k[wave * 16 + r], 16 + g * 4);
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.t_mat_lds[mh * 16 + r], 0 + g * 4), bk0, acc);
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.t_mat_lds[mh * 16 + r], 16 + g * 4), bk1, acc);
                prim::wait_lgkmcnt<0>();
                const prim::vec4_fp32 wc = dev::mmac_to_contig(acc, r, g);
                prim::wait_lgkmcnt<0>();
                // Flip BF16 sign bit of packed W (exact match to -bf16_to_f32(bf16(W)) without double RNE!)
                const prim::vec4_bf16 wp = dev::pack_bf16x4(wc);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    nw_own[mh][i] = static_cast<std::uint16_t>(wp[i] ^ 0x8000u);
                }
            }
            __syncthreads();
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lds.main_buf.h_k[wave * 16 + g * 4 + i][mh * 16 + r] = nw_own[mh][i];
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            const int k_idx = kt * 16 + r;
            prim::vec4_fp32 dh_cur = dh_reg[kt];
            dh_cur = dev::mmac_bf16(
                dev::load_lds_bf16x4(lds.main_buf.h_k[k_idx], 0 + g * 4), dvnew_t_my[0], dh_cur);
            dh_cur = dev::mmac_bf16(
                dev::load_lds_bf16x4(lds.main_buf.h_k[k_idx], 16 + g * 4), dvnew_t_my[1], dh_cur);
            prim::wait_lgkmcnt<0>();
            dh_reg[kt] = dh_cur;
        }
        __syncthreads();

        // Compute g_daqk (stored BF16 in t_mat_lds) & g_dl (packed BF16, 2 VGPRs) via rolled exp2 loop (-1.2 KiB .text!)
        daqk_acc = dev::mmac_to_contig(daqk_acc, r, g);
        prim::wait_lgkmcnt<0>();
        dl_acc = dev::mmac_to_contig(dl_acc, r, g);
        prim::wait_lgkmcnt<0>();
        prim::vec4_bf16 g_dl_bf{0u, 0u, 0u, 0u};
        {
            if (wave < 4) {
                const int rh = (wave == 1 || wave == 2) ? 1 : 0;
                const int ch = (wave >= 2) ? 1 : 0;
                const int row_i = rh * 16 + r;
                const int col_j0 = ch * 16 + g * 4;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lds.main_buf.f_buf[row_i][col_j0 + i] = daqk_acc[i];
                    lds.main_buf.f_buf[row_i][32 + col_j0 + i] = dl_acc[i];
                }
                prim::wait_lgkmcnt<0>();
            }
#pragma unroll 1
            for (int idx = tid_nl; idx < 32 * 36; idx += kThreads) (&lds.sq_bf16[0][0])[idx] = 0u;
            __syncthreads();
            if (wave < 4) {
                const int rh = (wave == 1 || wave == 2) ? 1 : 0;
                const int ch = (wave >= 2) ? 1 : 0;
                const int row_i = rh * 16 + r;
                const int col_j0 = ch * 16 + g * 4;
                const float sc_loc = p->scale;
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const int col_j = col_j0 + i;
                    float gq = 0.0F, gl = 0.0F;
                    if (wave < 3 && row_i < valid_kv && col_j <= row_i && col_j < valid_kv) {
                        float gs = 0.0F;
                        for (int m = col_j + 1; m <= row_i; ++m) gs += lds.g_l2[m];
                        const float gam = dev::hw_exp2(gs);
                        gq = sc_loc * gam * lds.main_buf.f_buf[row_i][col_j];
                        if (col_j < row_i) gl = -gam * lds.main_buf.f_buf[row_i][32 + col_j];
                    }
                    const std::uint16_t gq_b = prim::f32_to_bf16_fast(gq);
                    lds.t_mat_lds[row_i][col_j] = gq_b;
                    if (wave < 3) {
                        lds.sq_bf16[col_j][row_i] = gq_b;
                    }
                    lds.main_buf.f_buf[row_i][64 + col_j] = gl;
                    prim::wait_lgkmcnt<0>();
                }
                prim::vec4_fp32 g_dl_v;
#pragma unroll
                for (int i = 0; i < 4; ++i) g_dl_v[i] = lds.main_buf.f_buf[row_i][64 + col_j0 + i];
                prim::wait_lgkmcnt<0>();
                g_dl_bf = dev::pack_bf16x4(g_dl_v);
            }
            __syncthreads();
        }
        {
            const float bv = (qk_row < valid_kv) ? lds.beta_val[qk_row] : 0.0F;
            prim::wait_lgkmcnt<0>();
#pragma unroll 1
            for (int e = 0; e < 8; ++e) {
                const std::uint16_t kb = k_hat_slot[qk_row * 128 + qk_c0 + e];
                lds.main_buf.h_k[qk_c0 + e][qk_row] = q_hat_slot[qk_row * 128 + qk_c0 + e];
                lds.main_buf.h_k[qk_c0 + e][32 + qk_row] =
                    prim::f32_to_bf16_fast(prim::bf16_to_f32(kb) * bv);
                prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        prim::vec4_fp32 dk_pair[2];
        {
            const prim::vec4_bf16 bq0 = dev::load_lds_bf16x4(lds.main_buf.h_k[wave * 16 + r], 0 + g * 4);
            const prim::vec4_bf16 bq1 = dev::load_lds_bf16x4(lds.main_buf.h_k[wave * 16 + r], 16 + g * 4);
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 0 + g * 4), bq0, acc);
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 16 + g * 4), bq1, acc);
                prim::wait_lgkmcnt<0>();
                acc = dev::mmac_to_contig(acc, r, g);
                prim::wait_lgkmcnt<0>();
                const float gt = ((mh * 16 + r) < valid_kv) ? lds.gamma_tail[mh * 16 + r] : 0.0F;
#pragma unroll
                for (int i = 0; i < 4; ++i) dk_pair[mh][i] = fmaf(dkt_acc[mh][i], gt, acc[i]);
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int idx = tid_nl; idx < 32 * 36; idx += kThreads) (&lds.sq_bf16[0][0])[idx] = 0u;
        __syncthreads();
        if (wave < 3) {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave == 2) ? 1 : 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.sq_bf16[ch * 16 + g * 4 + i][rh * 16 + r] = g_dl_bf[i];
            }
        }
        __syncthreads();

        {
            const prim::vec4_bf16 bkt0 = dev::load_lds_bf16x4(lds.main_buf.h_k[wave * 16 + r], 32 + g * 4);
            const prim::vec4_bf16 bkt1 = dev::load_lds_bf16x4(lds.main_buf.h_k[wave * 16 + r], 48 + g * 4);
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 0 + g * 4), bkt0, acc);
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 16 + g * 4), bkt1, acc);
                prim::wait_lgkmcnt<0>();
                acc = dev::mmac_to_contig(acc, r, g);
                prim::wait_lgkmcnt<0>();
#pragma unroll
                for (int i = 0; i < 4; ++i) dk_pair[mh][i] += acc[i];
            }
        }
        __syncthreads();

        // Now dkt_acc, daqk_acc, dl_acc, vn_t_my, do_t_my, dvnew_t_my are ALL dead! Stage H_before_hp -> dqg_acc & dkg_acc!
        prim::vec4_fp32 dqg_acc[2] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
        prim::vec4_fp32 dkg_acc[2] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
#pragma unroll 1
        for (int hp = 0; hp < 2; ++hp) {
            const int hp_my = wave >> 2;
            const int sub_w = wave & 3;
            if (hp_my == hp) {
                const bool vf_loc = (p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
#pragma unroll 1
                for (int kt = 0; kt < kKTiles; ++kt) {
                    const int k_idx = kt * 16 + r;
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        const int v_idx = v_wave0 + dev::mmac_raw_col16(g, i);
                        const std::int64_t off = vf_loc
                            ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                            : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                        lds.main_buf.h_k[k_idx][sub_w * 16 + dev::mmac_raw_col16(g, i)] = hc_base[off];
                    }
                    prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();

#pragma unroll 1
            for (int sh = 0; sh < 2; ++sh) {
#pragma unroll 1
                for (int is_k = 0; is_k < 2; ++is_k) {
                    if (hp_my == hp && (sub_w >> 1) == sh) {
                        const int loc_c0 = (sub_w & 1) * 16 + g * 4;
                        if (is_k == 0) {
                            const int vc_glob = v_wave0 + g * 4;
#pragma unroll 1
                            for (int mh = 0; mh < 2; ++mh) {
                                const int row_u = mh * 16 + r;
                                const int tau = gdp_div_nh(row_u, nh);
                                const bool emit = (row_u < valid_kv) && ((row_u - tau * nh) == nh - 1);
#pragma unroll 1
                                for (int i = 0; i < 4; ++i) {
                                    lds.sq_bf16[row_u][loc_c0 + i] = emit
                                        ? dev::gptr_const<std::uint16_t>(p->dout_ptr)[
                                            ((tok0 + tau) * static_cast<std::int64_t>(nvh) + hv) * 128 + vc_glob + i]
                                        : 0u;
                                }
                                prim::wait_lgkmcnt<0>();
                            }
                        } else {
                            dev::store_lds_bf16x4(lds.sq_bf16[0 * 16 + r], loc_c0, dvt_rm[0]);
                            dev::store_lds_bf16x4(lds.sq_bf16[1 * 16 + r], loc_c0, dvt_rm[1]);
                        }
                    }
                    __syncthreads();
#pragma unroll
                    for (int mh = 0; mh < 2; ++mh) {
                        prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                        for (int vt = 0; vt < 2; ++vt) {
                            acc = dev::mmac_bf16(
                                dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], vt * 16 + g * 4),
                                dev::load_lds_bf16x4(lds.main_buf.h_k[wave * 16 + r], (sh * 2 + vt) * 16 + g * 4),
                                acc);
                        }
                        prim::wait_lgkmcnt<0>();
                        acc = dev::mmac_to_contig(acc, r, g);
                        prim::wait_lgkmcnt<0>();
                        if (is_k == 0) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) dqg_acc[mh][i] += acc[i];
                        } else {
#pragma unroll
                            for (int i = 0; i < 4; ++i) dkg_acc[mh][i] -= acc[i];
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // Split dq_hat (using t_mat_lds) + Q15 dq_hv BEFORE dk_tilde so dqg_acc & dq_hat (16 VGPRs) die first!
#pragma unroll 1
        for (int e = 0; e < 8; ++e) {
            lds.main_buf.h_k[qk_c0 + e][qk_row] = k_hat_slot[qk_row * 128 + qk_c0 + e];
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        {
            prim::vec4_fp32 dq_hat0{0.0F, 0.0F, 0.0F, 0.0F};
            prim::vec4_fp32 dq_hat1{0.0F, 0.0F, 0.0F, 0.0F};
            const float sc_loc = p->scale;
            const prim::vec4_bf16 bk0 = dev::load_lds_bf16x4(lds.main_buf.h_k[wave * 16 + r], 0 + g * 4);
            const prim::vec4_bf16 bk1 = dev::load_lds_bf16x4(lds.main_buf.h_k[wave * 16 + r], 16 + g * 4);
#pragma unroll 1
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 aq{0.0F, 0.0F, 0.0F, 0.0F};
                aq = dev::mmac_bf16(dev::load_lds_bf16x4(lds.t_mat_lds[mh * 16 + r], 0 + g * 4), bk0, aq);
                aq = dev::mmac_bf16(dev::load_lds_bf16x4(lds.t_mat_lds[mh * 16 + r], 16 + g * 4), bk1, aq);
                prim::wait_lgkmcnt<0>();
                aq = dev::mmac_to_contig(aq, r, g);
                prim::wait_lgkmcnt<0>();
                const float gi = ((mh * 16 + r) < valid_kv) ? lds.gamma_init[mh * 16 + r] : 0.0F;
                const prim::vec4_fp32 dg_cur = (mh == 0) ? dqg_acc[0] : dqg_acc[1];
                prim::vec4_fp32 out;
#pragma unroll
                for (int i = 0; i < 4; ++i) out[i] = fmaf(dg_cur[i], sc_loc * gi, aq[i]);
                if (mh == 0) {
                    dq_hat0 = out;
                } else {
                    dq_hat1 = out;
                }
            }
            __syncthreads();
            const int kc0 = wave * 16 + g * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.main_buf.f_buf[0 * 16 + r][kc0 + i] = (r < valid_kv) ? dq_hat0[i] : 0.0F;
                lds.main_buf.f_buf[1 * 16 + r][kc0 + i] = ((16 + r) < valid_kv) ? dq_hat1[i] : 0.0F;
            }
        }
        __syncthreads();

        float dg_thr_part = 0.0F;
        float dq_amax = 0.0F;
#pragma unroll 1
        for (int e = 0; e < 8; ++e) {
            const float dqv = lds.main_buf.f_buf[qk_row][qk_c0 + e];
            const float qv = prim::bf16_to_f32(q_hat_slot[qk_row * 128 + qk_c0 + e]);
            dg_thr_part = fmaf(dqv, qv, dg_thr_part);
            dq_amax = fmaxf(dq_amax, fabsf(dqv));
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();
        {
            float q_scale = 0.0F, q_inv = 0.0F;
            if (p->gva <= 20) {
                float rmax = dq_amax;
                rmax = fmaxf(rmax, prim::dpp_quad_swap_1_f32(rmax));
                rmax = fmaxf(rmax, prim::dpp_quad_swap_2_f32(rmax));
                rmax = fmaxf(rmax, prim::shfl_swap_f32<4>(rmax));
                rmax = fmaxf(rmax, prim::shfl_swap_f32<8>(rmax));
                prim::wait_lgkmcnt<0>();
                q_scale = (rmax > 0.0F) ? (rmax * (1.0F / 32767.0F)) : 0.0F;
                q_inv = (rmax > 0.0F) ? (32767.0F * dev::rcp_exact(rmax)) : 0.0F;
                if (qk_sub == 0) {
                    dev::gptr_mut<float>(p->qk_scale_ptr)[slot_idx * 64u + static_cast<std::size_t>(qk_row)] = q_scale;
                }
            } else {
                const float wmax = prim::warp_max_64(dq_amax);
                if (lane == 0) lds.wave_red[wave] = wmax;
                __syncthreads();
                float cmax = 0.0F;
#pragma unroll 1
                for (int w = 0; w < kWaves; ++w) cmax = fmaxf(cmax, lds.wave_red[w]);
                prim::wait_lgkmcnt<0>();
                q_scale = (cmax > 0.0F) ? (cmax * (1.0F / 32767.0F)) : 0.0F;
                q_inv = (cmax > 0.0F) ? (32767.0F * dev::rcp_exact(cmax)) : 0.0F;
                if (tid_nl == 0) {
                    dev::gptr_mut<float>(p->qk_scale_ptr)[slot_idx * 2u + 0u] = q_scale;
                }
            }
            auto* dq_i16 = reinterpret_cast<__attribute__((address_space(1))) std::int16_t*>(slot_bytes);
#pragma unroll 1
            for (int e = 0; e < 8; ++e) {
                if (qk_row < valid_kv) {
                    const float sv = fminf(fmaxf(lds.main_buf.f_buf[qk_row][qk_c0 + e] * q_inv, -32767.0F), 32767.0F);
                    dq_i16[qk_row * 128 + qk_c0 + e] = static_cast<std::int16_t>(__float2int_rn(sv));
                }
            }
        }
        __syncthreads();

        // Now dqg_acc & dq_hat are dead: compute dk_tilde (g_dl_bf -> sq_bf16, k_hat -> h_k)!
        if (wave < 4) {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave >= 2) ? 1 : 0;
            dev::store_lds_bf16x4(lds.sq_bf16[rh * 16 + r], ch * 16 + g * 4, g_dl_bf);
        }
#pragma unroll 1
        for (int e = 0; e < 8; ++e) {
            lds.main_buf.h_k[qk_c0 + e][qk_row] = k_hat_slot[qk_row * 128 + qk_c0 + e];
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        prim::vec4_fp32 dk_tilde[2];
        {
            prim::vec4_fp32 dk0{0.0F, 0.0F, 0.0F, 0.0F};
            prim::vec4_fp32 dk1{0.0F, 0.0F, 0.0F, 0.0F};
            const prim::vec4_bf16 bk0 = dev::load_lds_bf16x4(lds.main_buf.h_k[wave * 16 + r], 0 + g * 4);
            const prim::vec4_bf16 bk1 = dev::load_lds_bf16x4(lds.main_buf.h_k[wave * 16 + r], 16 + g * 4);
#pragma unroll 1
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 ak{0.0F, 0.0F, 0.0F, 0.0F};
                ak = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 0 + g * 4), bk0, ak);
                ak = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 16 + g * 4), bk1, ak);
                prim::wait_lgkmcnt<0>();
                ak = dev::mmac_to_contig(ak, r, g);
                prim::wait_lgkmcnt<0>();
                const float gi = ((mh * 16 + r) < valid_kv) ? lds.gamma_init[mh * 16 + r] : 0.0F;
                const prim::vec4_fp32 dkg_cur = (mh == 0) ? dkg_acc[0] : dkg_acc[1];
                prim::vec4_fp32 out;
#pragma unroll
                for (int i = 0; i < 4; ++i) out[i] = fmaf(dkg_cur[i], gi, ak[i]);
                if (mh == 0) {
                    dk0 = out;
                } else {
                    dk1 = out;
                }
            }
            dk_tilde[0] = dk0;
            dk_tilde[1] = dk1;
        }
        __syncthreads();

        // Stage dk_tilde into f_buf -> accumulate <dk_tilde, k_hat> for dBeta & <beta*k_hat, dk_tilde> for dG
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int row_u = mh * 16 + r;
            const int kc0 = wave * 16 + g * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.main_buf.f_buf[row_u][kc0 + i] = (row_u < valid_kv) ? dk_tilde[mh][i] : 0.0F;
            }
        }
        __syncthreads();

        float db_k_thr = 0.0F;
        {
            const float bv = (qk_row < valid_kv) ? lds.beta_val[qk_row] : 0.0F;
#pragma unroll 1
            for (int e = 0; e < 8; ++e) {
                const float dkt_v = lds.main_buf.f_buf[qk_row][qk_c0 + e];
                const float kv = prim::bf16_to_f32(k_hat_slot[qk_row * 128 + qk_c0 + e]);
                const float prod = dkt_v * kv;
                db_k_thr += prod;
                dg_thr_part = fmaf(bv, prod, dg_thr_part);
                prim::wait_lgkmcnt<0>();
            }
            prim::wait_lgkmcnt<0>();
            db_k_thr += prim::dpp_quad_swap_1_f32(db_k_thr);
            db_k_thr += prim::dpp_quad_swap_2_f32(db_k_thr);
            db_k_thr += prim::shfl_swap_f32<4>(db_k_thr);
            db_k_thr += prim::shfl_swap_f32<8>(db_k_thr);
            prim::wait_lgkmcnt<0>();
            if (qk_sub == 0 && qk_row < valid_kv) {
                lds.dbeta_acc[qk_row] += db_k_thr;
            }
        }
        __syncthreads();

        // Stage dk_pair into f_buf -> subtract <dk_pair, k_hat> from dg_thr_part, form dk_hv = beta*dk_tilde + dk_pair -> Q15!
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int row_u = mh * 16 + r;
            const int kc0 = wave * 16 + g * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.main_buf.f_buf[row_u][kc0 + i] = (row_u < valid_kv) ? dk_pair[mh][i] : 0.0F;
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int e = 0; e < 8; ++e) {
            const float dkp_v = lds.main_buf.f_buf[qk_row][qk_c0 + e];
            const float kv = prim::bf16_to_f32(k_hat_slot[qk_row * 128 + qk_c0 + e]);
            dg_thr_part = fmaf(-dkp_v, kv, dg_thr_part);
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int row_u = mh * 16 + r;
            const float bv = (row_u < valid_kv) ? lds.beta_val[row_u] : 0.0F;
            const int kc0 = wave * 16 + g * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.main_buf.f_buf[row_u][kc0 + i] =
                    (row_u < valid_kv) ? fmaf(bv, dk_tilde[mh][i], dk_pair[mh][i]) : 0.0F;
            }
        }
        __syncthreads();

        float dk_amax = 0.0F;
#pragma unroll 1
        for (int e = 0; e < 8; ++e) {
            dk_amax = fmaxf(dk_amax, fabsf(lds.main_buf.f_buf[qk_row][qk_c0 + e]));
            prim::wait_lgkmcnt<0>();
        }
        prim::wait_lgkmcnt<0>();
        {
            float k_scale = 0.0F, k_inv = 0.0F;
            if (p->gva <= 20) {
                float rmax = dk_amax;
                rmax = fmaxf(rmax, prim::dpp_quad_swap_1_f32(rmax));
                rmax = fmaxf(rmax, prim::dpp_quad_swap_2_f32(rmax));
                rmax = fmaxf(rmax, prim::shfl_swap_f32<4>(rmax));
                rmax = fmaxf(rmax, prim::shfl_swap_f32<8>(rmax));
                prim::wait_lgkmcnt<0>();
                k_scale = (rmax > 0.0F) ? (rmax * (1.0F / 32767.0F)) : 0.0F;
                k_inv = (rmax > 0.0F) ? (32767.0F * dev::rcp_exact(rmax)) : 0.0F;
                if (qk_sub == 0) {
                    dev::gptr_mut<float>(p->qk_scale_ptr)[slot_idx * 64u + 32u + static_cast<std::size_t>(qk_row)] = k_scale;
                }
            } else {
                const float wmax = prim::warp_max_64(dk_amax);
                if (lane == 0) lds.wave_red[wave] = wmax;
                __syncthreads();
                float cmax = 0.0F;
#pragma unroll 1
                for (int w = 0; w < kWaves; ++w) cmax = fmaxf(cmax, lds.wave_red[w]);
                prim::wait_lgkmcnt<0>();
                k_scale = (cmax > 0.0F) ? (cmax * (1.0F / 32767.0F)) : 0.0F;
                k_inv = (cmax > 0.0F) ? (32767.0F * dev::rcp_exact(cmax)) : 0.0F;
                if (tid_nl == 0) {
                    dev::gptr_mut<float>(p->qk_scale_ptr)[slot_idx * 2u + 1u] = k_scale;
                }
            }
            auto* dk_i16 = reinterpret_cast<__attribute__((address_space(1))) std::int16_t*>(slot_bytes + 8192u);
#pragma unroll 1
            for (int e = 0; e < 8; ++e) {
                if (qk_row < valid_kv) {
                    const float sv = fminf(fmaxf(lds.main_buf.f_buf[qk_row][qk_c0 + e] * k_inv, -32767.0F), 32767.0F);
                    dk_i16[qk_row * 128 + qk_c0 + e] = static_cast<std::int16_t>(__float2int_rn(sv));
                }
            }
        }
        // Barrier prevents WAR race on lds.wave_red (gva > 20 reads wave_red above before wave_phi overwrites it!)
        __syncthreads();

        // Reduce dg_thr_part across 16 consecutive threads & phi_after_lane across 8 waves -> write dBeta & dG!
        dg_thr_part += prim::dpp_quad_swap_1_f32(dg_thr_part);
        dg_thr_part += prim::dpp_quad_swap_2_f32(dg_thr_part);
        dg_thr_part += prim::shfl_swap_f32<4>(dg_thr_part);
        dg_thr_part += prim::shfl_swap_f32<8>(dg_thr_part);
        prim::wait_lgkmcnt<0>();
        if (qk_sub == 0) {
            lds.gamma_init[qk_row] = (qk_row < valid_kv) ? dg_thr_part : 0.0F;
        }
        const float wave_phi = prim::warp_sum_64(phi_after_lane);
        if (lane == 0) {
            lds.wave_red[wave] = wave_phi;
        }
        __syncthreads();

        if (tid_nl < 32 && tid_nl < valid_kv) {
            dev::gptr_mut<float>(p->dbeta_ptr)[(kv0 + tid_nl) * nvh + hv] =
                lds.dbeta_acc[tid_nl] * lds.dbeta_mult[tid_nl];
            const int tau = gdp_div_nh(tid_nl, nh);
            if (tid_nl == tau * nh) {
                float phi_tot = 0.0F;
#pragma unroll 1
                for (int w = 0; w < kWaves; ++w) phi_tot += lds.wave_red[w];
                float suf = 0.0F;
                for (int m = tid_nl; m < valid_kv; ++m) suf += lds.gamma_init[m];
                dev::gptr_mut<float>(p->dg_ptr)[(tok0 + tau) * nvh + hv] =
                    (phi_tot + suf) * lds.dg_mult[tau];
            }
        }
        __syncthreads();
    }

    if (p->dh0_ptr != nullptr) {
        const int tid_e = dev::no_licm(static_cast<int>(threadIdx.x));
        const int wave0 = prim::readfirstlane(tid_e >> 6);
        const int lane0 = tid_e & 63;
        const int r0 = lane0 & 15;
        const int g0 = lane0 >> 4;
        const int nvh_e = prim::readfirstlane(static_cast<int>(p->nvh));
        const int seq_e = prim::readfirstlane(lds.seq);
        const int hv_e = prim::readfirstlane(lds.hv);
        const bool vf0 = (p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
        auto* dh0_h = dev::gptr_mut<float>(p->dh0_ptr) +
            (static_cast<std::int64_t>(seq_e) * nvh_e + hv_e) * 16384LL;
#pragma unroll 1
        for (int sp = 0; sp < 4; ++sp) {
            if ((wave0 >> 1) == sp) {
                const int sub_w = wave0 & 1;
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        lds.main_buf.f_buf[sub_w * 16 + dev::mmac_raw_col16(g0, i)][kt * 16 + r0] =
                            dh_reg[kt][i];
                    }
                    if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int base = 0; base < 32 * 128; base += kThreads) {
                const int idx = base + tid_e;
                const int v_loc = vf0 ? (idx >> 7) : (idx & 31);
                const int k_idx = vf0 ? (idx & 127) : (idx >> 5);
                const int v_idx = sp * 32 + v_loc;
                const std::int64_t off = vf0
                    ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                    : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                dh0_h[off] = lds.main_buf.f_buf[v_loc][k_idx];
            }
            __syncthreads();
        }
    }
#else
    (void)args_in;
#endif
}

// ============================================================================
// Stage 3: 0-LDS Chunk-Parallel GQA Reduction for dQ & dK + Optional L2Norm VJP
// Grid: (Hq, total_chunks), Block: 64 (1 wave64, 40 waves/CU, 0 B LDS!)
// ============================================================================
__global__ __launch_bounds__(64, 8)
void gdp_bwd_epilogue_qk_kernel(GdpBwdArgs p) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    const int hq = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int chunk_id = prim::readfirstlane(static_cast<int>(blockIdx.y));
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const int d0 = lane * 2;
    const int d1 = d0 + 1;
    const int nh = static_cast<int>(p.nh);
    const int cq = static_cast<int>(p.cq);

    std::int64_t tok0 = 0;
    int valid_q = 0, seq = 0, lc = 0, seq_chunks = 0;
    if (!dev::locate_chunk(
            p.is_varlen, cq, p.per_seq_tokens, p.num_sequences, p.total_chunks,
            p.d_cu_seqlens, p.d_chunk_offsets, chunk_id,
            tok0, valid_q, seq, lc, seq_chunks)) {
        return;
    }
    const int valid_kv = valid_q * nh;
    const std::int64_t kv0 = tok0 * static_cast<std::int64_t>(nh);

    const bool do_l2norm = (p.flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u;
    const auto* qp = dev::gptr_const<std::uint16_t>(dev::keep_in_vgpr(p.q_ptr));
    const auto* kp = dev::gptr_const<std::uint16_t>(dev::keep_in_vgpr(p.k_ptr));
    const auto* qk_base = dev::gptr_const<std::uint8_t>(dev::keep_in_vgpr(p.qk_hv_ptr));
    const auto* sc_base = dev::gptr_const<float>(dev::keep_in_vgpr(p.qk_scale_ptr));

#pragma unroll 1
    for (int row_u = 0; row_u < valid_kv; ++row_u) {
        const int tau = row_u / nh;
        const bool is_emit = ((row_u - tau * nh) == nh - 1);

        float dq0 = 0.0F, dq1 = 0.0F;
        float dk0 = 0.0F, dk1 = 0.0F;
#pragma unroll 1
        for (int gi = 0; gi < p.gva; ++gi) {
            const int hv = hq * p.gva + gi;
            const std::size_t slot_idx =
                static_cast<std::size_t>(chunk_id) * static_cast<std::size_t>(p.nvh) + hv;
            const auto* slot = qk_base + slot_idx * 16384u;
            const float ks = (p.gva <= 20)
                ? sc_base[slot_idx * 64u + 32u + static_cast<std::size_t>(row_u)]
                : sc_base[slot_idx * 2u + 1u];
            const auto* tdk = reinterpret_cast<const __attribute__((address_space(1))) std::int16_t*>(slot + 8192u);
            dk0 = fmaf(static_cast<float>(tdk[row_u * 128 + d0]), ks, dk0);
            dk1 = fmaf(static_cast<float>(tdk[row_u * 128 + d1]), ks, dk1);
            if (is_emit) {
                const float qs = (p.gva <= 20)
                    ? sc_base[slot_idx * 64u + static_cast<std::size_t>(row_u)]
                    : sc_base[slot_idx * 2u + 0u];
                const auto* tdq = reinterpret_cast<const __attribute__((address_space(1))) std::int16_t*>(slot);
                dq0 = fmaf(static_cast<float>(tdq[row_u * 128 + d0]), qs, dq0);
                dq1 = fmaf(static_cast<float>(tdq[row_u * 128 + d1]), qs, dq1);
            }
        }

        const std::int64_t k_off =
            ((kv0 + row_u) * static_cast<std::int64_t>(p.nqh) + hq) * 128;
        if (do_l2norm) {
            const float k0 = prim::bf16_to_f32(kp[k_off + d0]);
            const float k1 = prim::bf16_to_f32(kp[k_off + d1]);
            const float kr = dev::rsqrt_exact(prim::warp_sum_64(fmaf(k0, k0, k1 * k1)) + p.l2norm_eps);
            const float kh0 = k0 * kr, kh1 = k1 * kr;
            const float kdot = prim::warp_sum_64(fmaf(dk0, kh0, dk1 * kh1));
            dk0 = kr * fmaf(-kdot, kh0, dk0);
            dk1 = kr * fmaf(-kdot, kh1, dk1);
        }
        if (p.dqkv_is_fp32 != 0) {
            auto* dko = dev::gptr_mut<float>(dev::keep_in_vgpr(p.dk_ptr)) + k_off;
            dko[d0] = dk0;
            dko[d1] = dk1;
        } else {
            auto* dko = dev::gptr_mut<std::uint16_t>(dev::keep_in_vgpr(p.dk_ptr)) + k_off;
            dko[d0] = prim::f32_to_bf16_fast(dk0);
            dko[d1] = prim::f32_to_bf16_fast(dk1);
        }

        if (is_emit) {
            const std::int64_t q_off =
                ((tok0 + tau) * static_cast<std::int64_t>(p.nqh) + hq) * 128;
            if (do_l2norm) {
                const float q0 = prim::bf16_to_f32(qp[q_off + d0]);
                const float q1 = prim::bf16_to_f32(qp[q_off + d1]);
                const float qr = dev::rsqrt_exact(prim::warp_sum_64(fmaf(q0, q0, q1 * q1)) + p.l2norm_eps);
                const float qh0 = q0 * qr, qh1 = q1 * qr;
                const float qdot = prim::warp_sum_64(fmaf(dq0, qh0, dq1 * qh1));
                dq0 = qr * fmaf(-qdot, qh0, dq0);
                dq1 = qr * fmaf(-qdot, qh1, dq1);
            }
            if (p.dqkv_is_fp32 != 0) {
                auto* dqo = dev::gptr_mut<float>(dev::keep_in_vgpr(p.dq_ptr)) + q_off;
                dqo[d0] = dq0;
                dqo[d1] = dq1;
            } else {
                auto* dqo = dev::gptr_mut<std::uint16_t>(dev::keep_in_vgpr(p.dq_ptr)) + q_off;
                dqo[d0] = prim::f32_to_bf16_fast(dq0);
                dqo[d1] = prim::f32_to_bf16_fast(dq1);
            }
        }
    }
#else
    (void)p;
#endif
}

}  // namespace

std::size_t gdp_bwd_workspace_bytes(const HcuLaBwdParams* p) noexcept {
    return plan_gdp_bwd_workspace(p).total_bytes;
}

HcuLaStatus launch_gdp_bwd(const HcuLaBwdParams* p, hipStream_t stream) {
    if (p == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const HcuLaTopology& t = p->topo;
    if (t.num_tokens == 0 || t.num_sequences == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
    if (t.head_dim_k != 128 || t.head_dim_v != 128 ||
        t.householder_steps < 2 || t.householder_steps > 4) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }

    const GdpBwdWorkspace ws = plan_gdp_bwd_workspace(p);
    if (ws.total_bytes > 0 && (p->workspace_ptr == nullptr || p->workspace_bytes < ws.total_bytes)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    auto* ws_base = static_cast<std::uint8_t*>(p->workspace_ptr);

    GdpBwdArgs args{};
    args.q_ptr = p->q_ptr;
    args.k_ptr = p->k_ptr;
    args.v_ptr = p->v_ptr;
    args.g_ptr = p->decay_g_ptr;
    args.beta_ptr = p->beta_ptr;
    args.dout_ptr = p->dout_ptr;
    args.init_state_ptr = p->initial_state_ptr;
    args.dht_ptr = p->dht_ptr;
    args.a_log_ptr = p->fusion.a_log_ptr;
    args.dt_bias_ptr = p->fusion.dt_bias_ptr;
    args.raw_a_ptr = p->fusion.raw_a_ptr;
    args.raw_b_ptr = p->fusion.raw_b_ptr;
    args.d_cu_seqlens = t.d_cu_seqlens;
    args.d_chunk_offsets = t.d_chunk_offsets;

    args.qk_hv_ptr = static_cast<void*>(ws_base + ws.qk_hv_off);
    args.qk_scale_ptr = reinterpret_cast<float*>(ws_base + ws.qk_scale_off);
    args.h_ckpt_ptr = (p->ckpt_mode == HCU_LA_CKPT_FULL_WITH_H)
        ? const_cast<void*>(p->saved_h_ptr)
        : static_cast<void*>(ws_base + ws.h_ckpt_off);

    args.dq_ptr = p->dq_ptr;
    args.dk_ptr = p->dk_ptr;
    args.dv_ptr = p->dv_ptr;
    args.dg_ptr = p->dg_ptr;
    args.dbeta_ptr = p->dbeta_ptr;
    args.dh0_ptr = p->dh0_ptr;

    args.nh = static_cast<std::int16_t>(t.householder_steps);
    args.cq = static_cast<std::int16_t>(kVirtualChunk / t.householder_steps);
    args.per_seq_tokens = (t.is_varlen == 0 && t.batch_size > 0) ? (t.num_tokens / t.batch_size) : 0;
    args.num_sequences = t.num_sequences;
    args.total_chunks = cprim::derive_chunks(t, static_cast<int>(args.cq));
    args.nqh = static_cast<std::int16_t>(t.num_query_heads);
    args.nvh = static_cast<std::int16_t>(t.num_value_heads);
    args.gva = static_cast<std::int16_t>(t.num_value_heads / t.num_query_heads);
    args.is_varlen = static_cast<std::uint8_t>(t.is_varlen != 0);
    args.dqkv_is_fp32 = static_cast<std::uint8_t>(p->dqkv_is_fp32 != 0);
    args.dt_bias_is_bf16 = static_cast<std::uint8_t>(p->fusion.dt_bias_is_bf16 != 0);
    args.gating_fp32 = static_cast<std::uint8_t>(p->fusion.gating_input_is_fp32 != 0);
    args.flags = p->flags;
    args.scale = cprim::resolve_scale(p->fusion.scale, p->flags, 128);
    args.l2norm_eps = p->fusion.l2norm_eps;
    args.sp_beta = (p->fusion.softplus_beta > 0.0F) ? p->fusion.softplus_beta : 1.0F;
    args.inv_sp_beta = 1.0F / args.sp_beta;
    args.sp_thresh = p->fusion.softplus_threshold;
    args.lower_bound = p->fusion.lower_bound;

    if (p->ckpt_mode != HCU_LA_CKPT_FULL_WITH_H) {
        const dim3 g1(2u, static_cast<unsigned>(t.num_sequences * t.num_value_heads));
        hipLaunchKernelGGL(gdp_bwd_fwd_h_kernel, g1, dim3(256u), 0, stream, args);
    }
    const dim3 g2(static_cast<unsigned>(t.num_sequences * t.num_value_heads));
    hipLaunchKernelGGL(gdp_bwd_rev_dh_kernel, g2, dim3(512u), 0, stream, args);

    const dim3 g3(static_cast<unsigned>(t.num_query_heads),
                  static_cast<unsigned>(args.total_chunks));
    hipLaunchKernelGGL(gdp_bwd_epilogue_qk_kernel, g3, dim3(64u), 0, stream, args);

    return (hipGetLastError() == hipSuccess) ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_HIP_ERROR;
}

}  // namespace hcu_la::ops::gdp::gfx938
