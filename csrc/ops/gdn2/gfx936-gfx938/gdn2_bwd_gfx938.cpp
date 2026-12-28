// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Native GDN-2 Backward Engine (C=32, K=128, V=128, channel-wise decay g, erase b, write w,
// optional kkt_frob SAFE_GATE spectral projection) for gfx936 (80 CU) and gfx938 (64 CU).
//
// 4-Kernel Zero-Atomic Deterministic Pipeline (<= 21.0 KiB LDS -> 3 CTAs/CU; 0 spills; 0 scratch):
//   - Stage 1 (`gdn2_bwd_fwd_h_kernel`, Split-V=2, skipped under FULL_WITH_H):
//       Forward state replay in full FP32 registers -> BF16 H_before in ws_h_ckpt.
//   - Stage 2A (`gdn2_bwd_rev_dh_scan_kernel`, Split-V=2, Grid(2, num_sequences * Hv)):
//       Per-64-col V-panel reverse FP32 dH scan (32 dh_reg VGPRs, 0 `vp` loop!), writing exact dV,
//       dW, dH0, and exporting disjoint panel slices (dH_after, V_new, dV_tilde, exact FP32 phi_panel,
//       uniform panel dh_isc) into the existing 57,344 B tape (`0 B` extra VRAM).
//   - Stage 2B (`gdn2_bwd_chunk_dqkg_kernel`, 100% chunk-parallel Grid(total_chunks, Hv)):
//       Computes dA_qk, dL, dK_dec, dQ_g, dK_g, midpoint/cold dq_hat + dk_tilde + dk_pair,
//       exact kkt_frob SAFE_GATE VJP + dBeta + channel-wise reverse-suffix dG, and writes FP32
//       dq_hv + dk_hv into tape[0..32768).
//   - Stage 3 (`gdn2_bwd_epilogue_qk_kernel`, 0 B LDS, 40 waves/CU):
//       Chunk-parallel GQA reduction across hv -> hq + optional USE_QK_L2NORM VJP.

#include "ops/gdn2/gfx936-gfx938/gdn2_common_gfx938.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace hcu_la::ops::gdn2::gfx938 {
namespace {

namespace prim = ::flashqla::gfx938::prim;
namespace dev = cprim::dev;

// Disjoint offsets within the 57,344 B per-(chunk, hv) tape slot:
//   - Between Stage 2A and Stage 2B:
//       [0     .. 32768) : BF16 dH_after_panel[2][128][64] (16,384 B per panel)
//       [32768 .. 40960) : BF16 V_new_panel[2][32][64]     ( 4,096 B per panel)
//       [40960 .. 49152) : BF16 dV_tilde_panel[2][32][64]  ( 4,096 B per panel)
//       [49152 .. 50176) : FP32 phi_panel[2][128]          (   512 B per panel)
//       [50176 .. 50184) : FP32 dh_isc[2]                  (     4 B per panel)
//   - Between Stage 2B and Stage 3:
//       [0     .. 16384) : FP32 dq_hv[32][128]
//       [16384 .. 32768) : FP32 dk_hv[32][128]
inline constexpr std::size_t kTapeDhOff      = 0u;
inline constexpr std::size_t kTapeVnOff      = 32768u;
inline constexpr std::size_t kTapeDvtOff     = 40960u;
inline constexpr std::size_t kTapePhiOff     = 49152u;
inline constexpr std::size_t kTapeDhIscOff   = 50176u;

struct Gdn2BwdArgs {
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* g_ptr;
    const void* beta_ptr;
    const float* write_w_ptr;
    const void* dout_ptr;
    const void* init_state_ptr;
    const float* dht_ptr;
    const float* a_log_ptr;
    const void* dt_bias_ptr;
    const void* raw_a_ptr;
    const void* raw_b_ptr;
    const std::int64_t* d_cu_seqlens;
    const std::int64_t* d_chunk_offsets;

    std::uint8_t* tape_ptr;
    void* h_ckpt_ptr;
    void* dq_ptr;
    void* dk_ptr;
    void* dv_ptr;
    float* dg_ptr;
    float* dbeta_ptr;
    float* dw_ptr;
    float* dh0_ptr;

    int per_seq_tokens;
    int num_sequences;
    int total_chunks;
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
__device__ __forceinline__ void eval_gdn2_g_and_grad(
    ArgsLdsPtr p, std::int64_t tok_idx, int hv, int d, float neg_exp_a,
    float& g_l2_out, float& dg_mult_out) {
#pragma clang fp contract(off)
    const std::uint32_t fl = p->flags;
    const std::int64_t off = (tok_idx * static_cast<std::int64_t>(p->nvh) + hv) * 128 + d;
    float g_nat = 0.0F;
    float mult = 1.0F;
    if ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) {
        float raw_x = (p->raw_a_ptr != nullptr)
            ? ((p->gating_fp32 != 0)
                ? dev::gptr_const<float>(p->raw_a_ptr)[off]
                : prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(p->raw_a_ptr)[off]))
            : dev::gptr_const<float>(p->g_ptr)[off];
        float dt_b = 0.0F;
        if (p->dt_bias_ptr != nullptr) {
            const std::int64_t doff = static_cast<std::int64_t>(hv) * 128 + d;
            dt_b = (p->dt_bias_is_bf16 != 0)
                ? prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(p->dt_bias_ptr)[doff])
                : dev::gptr_const<float>(p->dt_bias_ptr)[doff];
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
    const float gl2 = g_nat * cprim::kLog2E;
    if (gl2 < -320.0F) {
        g_l2_out = -320.0F;
        dg_mult_out = 0.0F;
    } else {
        g_l2_out = gl2;
        dg_mult_out = mult;
    }
}

// ============================================================================
// Stage 1: Split-V=2 Forward State Replay -> BF16 H_before in h_ckpt_ptr
// ============================================================================
struct Gdn2BwdStage1Lds {
    static constexpr int kPadK = dev::kPadBf16<128>;
    union {
        float g_f32[32][129];
        struct {
            std::uint16_t a[32][kPadK];
            std::uint16_t b[32][kPadK];
        } qk;
        float l_f32[32][33];
        std::uint16_t ht[64][kPadK];
        struct {
            std::uint16_t kt[128][36];
            std::uint16_t vt[64][36];
        } upd;
    } main_buf;
    std::uint16_t sq_bf16[32][36];
    float g_mid[128];
    float g_last[128];
    int cold_flag;
    Gdn2BwdArgs args;
};
static_assert(sizeof(Gdn2BwdStage1Lds) <= 21504u, "Gdn2BwdStage1Lds <= 21,504 B");

__global__ __launch_bounds__(256, 3)
void gdn2_bwd_fwd_h_kernel(Gdn2BwdArgs args_in) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    constexpr int kKTiles = 8;
    constexpr int kVSub = 64;

    __shared__ Gdn2BwdStage1Lds lds;
    const int tid = static_cast<int>(threadIdx.x);
    const auto* p = dev::stage_args_lds(lds.args, args_in, tid);

    const int v_panel = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int seq_hv = prim::readfirstlane(static_cast<int>(blockIdx.y));
    const int nvh = prim::readfirstlane(static_cast<int>(p->nvh));
    const int seq = prim::readfirstlane(seq_hv / nvh);
    const int hv = prim::readfirstlane(seq_hv - seq * nvh);
    const int v_base = v_panel * kVSub;
    if (seq >= p->num_sequences || v_base >= 128) return;

    std::int64_t seq_tok0 = 0;
    int seq_tokens = 0, chunk0 = 0, seq_chunks = 0;
    dev::locate_seq(
        p->is_varlen, kChunkSize, p->per_seq_tokens, p->num_sequences,
        p->d_cu_seqlens, p->d_chunk_offsets, seq,
        seq_tok0, seq_tokens, chunk0, seq_chunks);

    float neg_exp_a = 0.0F;
    if ((p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) {
        const float al = fminf(dev::gptr_const<float>(p->a_log_ptr)[hv], 88.0F);
        neg_exp_a = -dev::hw_exp2(al * cprim::kLog2E);
    }

    prim::vec4_fp32 h_reg[kKTiles];
#pragma unroll
    for (int kt = 0; kt < kKTiles; ++kt) {
        h_reg[kt] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
    }
    if (p->init_state_ptr != nullptr) {
        const int wave0 = tid >> 6;
        const int lane0 = tid & 63;
        const int r0 = lane0 & 15;
        const int g0 = lane0 >> 4;
        const int vw0 = v_base + wave0 * 16;
        const bool vf0 = (p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
        const bool ibf = (p->flags & HCU_LA_FLAG_INIT_STATE_BF16) != 0u;
        const std::int64_t head_base = (static_cast<std::int64_t>(seq) * nvh + hv) * 16384LL;
        if (ibf) {
            const auto* sp = dev::gptr_const<std::uint16_t>(p->init_state_ptr) + head_base;
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const int k_idx = kt * 16 + r0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int v_idx = vw0 + dev::mmac_raw_col16(g0, i);
                    const std::int64_t off = vf0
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
                const int k_idx = kt * 16 + r0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int v_idx = vw0 + dev::mmac_raw_col16(g0, i);
                    const std::int64_t off = vf0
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
        int wave = prim::readfirstlane(tid_nl >> 6);
        int lane = tid_nl & 63;
        int r = lane & 15;
        int g = lane >> 4;
        int v_wave0 = v_base + wave * 16;
        int thr_row = tid_nl >> 3;
        int thr_sub = tid_nl & 7;
        int thr_c0 = thr_sub * 16;

        const int chunk_id = chunk0 + lc;
        const std::int64_t tok0 = seq_tok0 + static_cast<std::int64_t>(lc) * kChunkSize;
        const int rem = seq_tokens - lc * kChunkSize;
        const int valid_rows = (rem < kChunkSize) ? rem : kChunkSize;

        {
            const bool vf_loc = (p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
            auto* hc = dev::gptr_mut<std::uint16_t>(p->h_ckpt_ptr) +
                (static_cast<std::int64_t>(chunk_id) * nvh + hv) * 16384LL;
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const int k_idx = kt * 16 + r;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int v_idx = v_wave0 + dev::mmac_raw_col16(g, i);
                    const std::int64_t off = vf_loc
                        ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                    hc[off] = prim::f32_to_bf16_fast(h_reg[kt][i]);
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
        }

        if (tid_nl == 0) lds.cold_flag = 0;
        std::uint32_t kg_pk[8];
        std::uint32_t kdec_pk[8];
        prim::vec4_fp32 l_quad{0.0F, 0.0F, 0.0F, 0.0F};
        {
            float k_my[16], kt_my[16], gcum_my[16];
            {
                const std::uint32_t fl = p->flags;
                const int hq = hv / static_cast<int>(p->gva);
                float k_sq = 0.0F;
                if (thr_row < valid_rows) {
                    const std::int64_t koff =
                        ((tok0 + thr_row) * static_cast<std::int64_t>(p->nqh) + hq) * 128 + thr_c0;
                    const auto* kp = dev::gptr_const<std::uint16_t>(p->k_ptr) + koff;
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        const float kf = prim::bf16_to_f32(kp[e]);
                        k_my[e] = kf;
                        k_sq = fmaf(kf, kf, k_sq);
                    }
#pragma unroll 1
                    for (int e = 0; e < 16; ++e) {
                        float gl2 = 0.0F, dgm = 1.0F;
                        eval_gdn2_g_and_grad(p, tok0 + thr_row, hv, thr_c0 + e, neg_exp_a, gl2, dgm);
                        lds.main_buf.g_f32[thr_row][thr_c0 + e] = gl2;
                        prim::wait_lgkmcnt<0>();
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        k_my[e] = 0.0F;
                        lds.main_buf.g_f32[thr_row][thr_c0 + e] = 0.0F;
                        if (e == 7) prim::wait_lgkmcnt<0>();
                    }
                }
                float k_sc = (thr_row < valid_rows) ? 1.0F : 0.0F;
                if ((fl & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) {
                    k_sq += prim::dpp_quad_swap_1_f32(k_sq);
                    k_sq += prim::dpp_quad_swap_2_f32(k_sq);
                    k_sq += prim::shfl_swap_f32<4>(k_sq);
                    prim::wait_lgkmcnt<0>();
                    if (thr_row < valid_rows) k_sc *= dev::rsqrt_exact(k_sq + p->l2norm_eps);
                }
                const void* bsrc = ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u && p->raw_b_ptr != nullptr)
                    ? p->raw_b_ptr
                    : p->beta_ptr;
                const bool b_bf16 = ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) && (p->gating_fp32 == 0);
                const bool fuse_sig = (fl & HCU_LA_FLAG_FUSE_BETA_SIGMOID) != 0u;
                const bool allow_neg = (fl & HCU_LA_FLAG_ALLOW_NEG_EIGVAL) != 0u;
                float s_frob = 0.0F;
                if (thr_row < valid_rows) {
                    const std::int64_t boff =
                        ((tok0 + thr_row) * static_cast<std::int64_t>(nvh) + hv) * 128 + thr_c0;
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        k_my[e] *= k_sc;
                        float bv = b_bf16
                            ? prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(bsrc)[boff + e])
                            : dev::gptr_const<float>(bsrc)[boff + e];
                        if (fuse_sig) bv = dev::sigmoid_f32(bv);
                        if (allow_neg) bv *= 2.0F;
                        kt_my[e] = bv * k_my[e];
                        s_frob = fmaf(bv, k_my[e] * k_my[e], s_frob);
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        k_my[e] = 0.0F;
                        kt_my[e] = 0.0F;
                    }
                }
                if ((fl & HCU_LA_FLAG_SAFE_GATE) != 0u) {
                    s_frob += prim::dpp_quad_swap_1_f32(s_frob);
                    s_frob += prim::dpp_quad_swap_2_f32(s_frob);
                    s_frob += prim::shfl_swap_f32<4>(s_frob);
                    prim::wait_lgkmcnt<0>();
                    const float tau_frob = allow_neg ? 2.0F : 1.0F;
                    if (thr_row < valid_rows && s_frob > tau_frob) {
                        const float alpha_frob = tau_frob * dev::rcp_exact(s_frob);
#pragma unroll
                        for (int e = 0; e < 16; ++e) kt_my[e] *= alpha_frob;
                    }
                }
            }
            __syncthreads();

            if (tid_nl < 128) {
                const int mid_row = (valid_rows - 1) >> 1;
                float acc = 0.0F;
                float g0 = 0.0F;
                for (int m = 0; m < valid_rows; ++m) {
                    acc += lds.main_buf.g_f32[m][tid_nl];
                    if (m == 0) g0 = acc;
                    lds.main_buf.g_f32[m][tid_nl] = acc;
                    if (m == mid_row) lds.g_mid[tid_nl] = acc;
                }
                prim::wait_lgkmcnt<0>();
                for (int m = valid_rows; m < 32; ++m) {
                    lds.main_buf.g_f32[m][tid_nl] = 0.0F;
                    prim::wait_lgkmcnt<0>();
                }
                lds.g_last[tid_nl] = acc;
                if (fabsf(acc) > 14.0F || fabsf(g0 - acc) > 14.0F) lds.cold_flag = 1;
            }
            __syncthreads();

#pragma unroll
            for (int e = 0; e < 16; ++e) {
                gcum_my[e] = lds.main_buf.g_f32[thr_row][thr_c0 + e];
                if (e == 7) prim::wait_lgkmcnt<0>();
            }
            prim::wait_lgkmcnt<0>();
            const bool is_cold = prim::readfirstlane(lds.cold_flag) != 0;
            __syncthreads();

            if (!is_cold) {
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    const float gm = lds.g_mid[thr_c0 + e];
                    const float p_pos = (thr_row < valid_rows) ? dev::hw_exp2(gcum_my[e] - gm) : 0.0F;
                    const float p_neg = (thr_row < valid_rows) ? dev::hw_exp2(gm - gcum_my[e]) : 0.0F;
                    lds.main_buf.qk.a[thr_row][thr_c0 + e] = prim::f32_to_bf16_fast(kt_my[e] * p_pos);
                    lds.main_buf.qk.b[thr_row][thr_c0 + e] = prim::f32_to_bf16_fast(k_my[e] * p_neg);
                    if ((e & 3) == 3) prim::wait_lgkmcnt<0>();
                }
                __syncthreads();
                {
                    const int rh = (wave == 1 || wave == 2) ? 1 : 0;
                    const int ch = (wave >= 2) ? 1 : 0;
#pragma unroll
                    for (int kt = 0; kt < kKTiles; ++kt) {
                        l_quad = dev::mmac_bf16(
                            dev::load_lds_bf16x4(lds.main_buf.qk.a[rh * 16 + r], kt * 16 + g * 4),
                            dev::load_lds_bf16x4(lds.main_buf.qk.b[ch * 16 + r], kt * 16 + g * 4),
                            l_quad);
                        if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                    }
                    l_quad = dev::mmac_to_contig(l_quad, r, g);
                    prim::wait_lgkmcnt<0>();
                }
                __syncthreads();
            } else {
                const int rh = (wave == 1 || wave == 2) ? 1 : 0;
                const int ch = (wave >= 2) ? 1 : 0;
                const int row_i = rh * 16 + r;
                const int col_j0 = ch * 16 + g * 4;
#pragma unroll
                for (int i = 0; i < 4; ++i) lds.main_buf.g_f32[row_i][64 + col_j0 + i] = 0.0F;
                __syncthreads();
#pragma unroll 1
                for (int cs = 0; cs < 8; ++cs) {
                    const int t_cs = dev::no_licm(tid);
                    if ((t_cs & 7) == cs) {
                        const int tr_cs = t_cs >> 3;
#pragma unroll
                        for (int e = 0; e < 16; ++e) {
                            lds.main_buf.g_f32[tr_cs][0 + e] = k_my[e];
                            lds.main_buf.g_f32[tr_cs][16 + e] = kt_my[e];
                            lds.main_buf.g_f32[tr_cs][32 + e] = gcum_my[e];
                            if ((e & 1) == 1) prim::wait_lgkmcnt<0>();
                        }
                    }
                    __syncthreads();
                    if (wave < 3 && row_i < valid_rows) {
#pragma unroll 1
                        for (int i = 0; i < 4; ++i) {
                            const int col_j = col_j0 + i;
                            if (col_j < row_i) {
                                float sl = lds.main_buf.g_f32[row_i][64 + col_j];
#pragma unroll 1
                                for (int e = 0; e < 16; ++e) {
                                    const float dec = dev::hw_exp2(
                                        lds.main_buf.g_f32[row_i][32 + e] - lds.main_buf.g_f32[col_j][32 + e]);
                                    sl = fmaf(
                                        lds.main_buf.g_f32[row_i][16 + e] * lds.main_buf.g_f32[col_j][0 + e],
                                        dec, sl);
                                    prim::wait_lgkmcnt<0>();
                                }
                                lds.main_buf.g_f32[row_i][64 + col_j] = sl;
                                prim::wait_lgkmcnt<0>();
                            }
                        }
                    }
                    __syncthreads();
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) l_quad[i] = lds.main_buf.g_f32[row_i][64 + col_j0 + i];
                prim::wait_lgkmcnt<0>();
                __syncthreads();
            }

#pragma unroll
            for (int p2 = 0; p2 < 8; ++p2) {
                const int e0 = 2 * p2 + 0;
                const int e1 = 2 * p2 + 1;
                const float gl0 = lds.g_last[thr_c0 + e0];
                const float gl1 = lds.g_last[thr_c0 + e1];
                if (p2 == 3) prim::wait_lgkmcnt<0>();
                const float eg0 = (thr_row < valid_rows) ? dev::hw_exp2(gcum_my[e0]) : 0.0F;
                const float eg1 = (thr_row < valid_rows) ? dev::hw_exp2(gcum_my[e1]) : 0.0F;
                const float ed0 = (thr_row < valid_rows) ? dev::hw_exp2(gl0 - gcum_my[e0]) : 0.0F;
                const float ed1 = (thr_row < valid_rows) ? dev::hw_exp2(gl1 - gcum_my[e1]) : 0.0F;
                kg_pk[p2] = static_cast<std::uint32_t>(prim::f32_to_bf16_fast(kt_my[e0] * eg0)) |
                            (static_cast<std::uint32_t>(prim::f32_to_bf16_fast(kt_my[e1] * eg1)) << 16);
                kdec_pk[p2] = static_cast<std::uint32_t>(prim::f32_to_bf16_fast(k_my[e0] * ed0)) |
                              (static_cast<std::uint32_t>(prim::f32_to_bf16_fast(k_my[e1] * ed1)) << 16);
            }
            prim::wait_lgkmcnt<0>();
        }

        {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave >= 2) ? 1 : 0;
            const int row_i = rh * 16 + r;
            const int col_j0 = ch * 16 + g * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col_j = col_j0 + i;
                lds.main_buf.l_f32[row_i][col_j] =
                    (wave < 3 && row_i < valid_rows && col_j < row_i) ? l_quad[i] : 0.0F;
            }
        }
        __syncthreads();

        dev::invert_unit_lower_32x32_wave0(lds.main_buf.l_f32, valid_rows, tid_nl);
        __syncthreads();

        {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave >= 2) ? 1 : 0;
            const int row_i = rh * 16 + r;
            const int col_j0 = ch * 16 + g * 4;
            dev::store_lds_bf16x4(
                lds.sq_bf16[row_i], col_j0,
                dev::pack_bf16x4(prim::vec4_fp32{
                    lds.main_buf.l_f32[row_i][col_j0 + 0],
                    lds.main_buf.l_f32[row_i][col_j0 + 1],
                    lds.main_buf.l_f32[row_i][col_j0 + 2],
                    lds.main_buf.l_f32[row_i][col_j0 + 3]}));
        }
        __syncthreads();

        {
#pragma unroll
            for (int p2 = 0; p2 < 8; ++p2) {
                lds.main_buf.upd.kt[thr_c0 + 2 * p2 + 0][thr_row] =
                    static_cast<std::uint16_t>(kg_pk[p2] & 0xFFFFu);
                lds.main_buf.upd.kt[thr_c0 + 2 * p2 + 1][thr_row] =
                    static_cast<std::uint16_t>(kg_pk[p2] >> 16);
                if ((p2 & 3) == 3) prim::wait_lgkmcnt<0>();
            }
            const int v_c0 = thr_sub * 8;
            if (thr_row < valid_rows) {
                const bool fuse_sig = (p->flags & HCU_LA_FLAG_FUSE_BETA_SIGMOID) != 0u;
                const std::int64_t vw_off =
                    ((tok0 + thr_row) * static_cast<std::int64_t>(nvh) + hv) * 128 + v_base + v_c0;
                const auto* vp = dev::gptr_const<std::uint16_t>(p->v_ptr) + vw_off;
                const auto* wp = dev::gptr_const<float>(p->write_w_ptr) + vw_off;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float wv = wp[e];
                    if (fuse_sig) wv = dev::sigmoid_f32(wv);
                    lds.main_buf.upd.vt[v_c0 + e][thr_row] =
                        prim::f32_to_bf16_fast(prim::bf16_to_f32(vp[e]) * wv);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) lds.main_buf.upd.vt[v_c0 + e][thr_row] = 0u;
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
                    dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], jh * 16 + g * 4),
                    dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave * 16 + r], jh * 16 + g * 4),
                    acc);
            }
            prim::wait_lgkmcnt<0>();
            u_reg[mh] = dev::mmac_to_contig(acc, r, g);
            prim::wait_lgkmcnt<0>();
        }

        prim::vec4_bf16 w_my[2][2];
#pragma unroll
        for (int kw = 0; kw < 2; ++kw) {
            const int kt_own = wave * 2 + kw;
            const prim::vec4_bf16 bk0 = dev::load_lds_bf16x4(lds.main_buf.upd.kt[kt_own * 16 + r], 0 + g * 4);
            const prim::vec4_bf16 bk1 = dev::load_lds_bf16x4(lds.main_buf.upd.kt[kt_own * 16 + r], 16 + g * 4);
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 0 + g * 4), bk0, acc);
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 16 + g * 4), bk1, acc);
                prim::wait_lgkmcnt<0>();
                w_my[mh][kw] = dev::pack_bf16x4(dev::mmac_to_contig(acc, r, g));
                prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

#pragma unroll
        for (int kw = 0; kw < 2; ++kw) {
            const int kt_own = wave * 2 + kw;
            dev::store_lds_bf16x4(lds.main_buf.qk.a[0 * 16 + r], kt_own * 16 + g * 4, w_my[0][kw]);
            dev::store_lds_bf16x4(lds.main_buf.qk.a[1 * 16 + r], kt_own * 16 + g * 4, w_my[1][kw]);
        }
        __syncthreads();

        prim::vec4_fp32 vnew_reg[2];
        {
            prim::vec4_bf16 w_frag[2][kKTiles];
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
                    w_frag[mh][kt] = dev::load_lds_bf16x4(lds.main_buf.qk.a[mh * 16 + r], kt * 16 + g * 4);
                }
                prim::wait_lgkmcnt<0>();
            }
            __syncthreads();

#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const int k_idx = kt * 16 + r;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lds.main_buf.ht[wave * 16 + dev::mmac_raw_col16(g, i)][k_idx] =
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
                        dev::load_lds_bf16x4(lds.main_buf.ht[wave * 16 + r], kt * 16 + g * 4),
                        wh);
                    if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                }
                wh = dev::mmac_to_contig(wh, r, g);
                prim::wait_lgkmcnt<0>();
                const float mv = ((mh * 16 + r) < valid_rows) ? 1.0F : 0.0F;
#pragma unroll
                for (int i = 0; i < 4; ++i) vnew_reg[mh][i] = mv * (u_reg[mh][i] - wh[i]);
            }
        }
        __syncthreads();

#pragma unroll
        for (int p2 = 0; p2 < 8; ++p2) {
            lds.main_buf.upd.kt[thr_c0 + 2 * p2 + 0][thr_row] =
                static_cast<std::uint16_t>(kdec_pk[p2] & 0xFFFFu);
            lds.main_buf.upd.kt[thr_c0 + 2 * p2 + 1][thr_row] =
                static_cast<std::uint16_t>(kdec_pk[p2] >> 16);
            if ((p2 & 3) == 3) prim::wait_lgkmcnt<0>();
        }
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.main_buf.upd.vt[wave * 16 + g * 4 + i][mh * 16 + r] =
                    prim::f32_to_bf16_fast(vnew_reg[mh][i]);
            }
        }
        __syncthreads();

        const prim::vec4_bf16 b_vn0 = dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave * 16 + r], 0 + g * 4);
        const prim::vec4_bf16 b_vn1 = dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave * 16 + r], 16 + g * 4);
        prim::wait_lgkmcnt<0>();
#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            const float ac = dev::hw_exp2(lds.g_last[kt * 16 + r]);
            prim::vec4_fp32 h_cur{
                h_reg[kt][0] * ac, h_reg[kt][1] * ac, h_reg[kt][2] * ac, h_reg[kt][3] * ac};
            h_cur = dev::mmac_bf16(dev::load_lds_bf16x4(lds.main_buf.upd.kt[kt * 16 + r], 0 + g * 4), b_vn0, h_cur);
            h_cur = dev::mmac_bf16(dev::load_lds_bf16x4(lds.main_buf.upd.kt[kt * 16 + r], 16 + g * 4), b_vn1, h_cur);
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
// Stage 2A: Split-V=2 Reverse dH Scan (Grid(2, num_sequences * Hv), 256 threads)
//   - Carries ONLY 1 V-panel (`dh_reg[8]` = 32 VGPRs, 0 `vp` loop!)
//   - Writes exact dV, dW, dH0, and exports disjoint panel slices into tape_slot.
// ============================================================================
struct Gdn2BwdStage2ALds {
    static constexpr int kPadK = dev::kPadBf16<128>;
    union {
        float g_f32[32][129];               // 16,512 B
        struct {
            std::uint16_t a[32][kPadK];     //  8,448 B
            std::uint16_t b[32][kPadK];     //  8,448 B
        } qk;                               // 16,896 B
        float l_f32[32][33];                //  4,224 B
        std::uint16_t h_t[64][kPadK];       // 16,896 B
        std::uint16_t h_k[128][68];         // 17,408 B
        struct {
            std::uint16_t at[64][36];       //  4,608 B
            std::uint16_t bt[64][36];       //  4,608 B
        } pv;                               //  9,216 B
    } main_buf;                             // 17,408 B
    std::uint16_t sq_bf16[32][36];          //  2,304 B
    float g_mid[128];                       //    512 B (reused for phi_panel[128]!)
    float g_last[128];                      //    512 B
    float wave_red[4];                      //     16 B
    int cold_flag;                          //      4 B
    Gdn2BwdArgs args;
};
static_assert(sizeof(Gdn2BwdStage2ALds) <= 21504u, "Gdn2BwdStage2ALds <= 21,504 B");

__global__ __launch_bounds__(256, 3)
void gdn2_bwd_rev_dh_scan_kernel(Gdn2BwdArgs args_in) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    constexpr int kKTiles = 8;
    constexpr int kVSub = 64;

    __shared__ Gdn2BwdStage2ALds lds;
    const int tid = static_cast<int>(threadIdx.x);
    const auto* p = dev::stage_args_lds(lds.args, args_in, tid);

    const int v_panel = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int seq_hv = prim::readfirstlane(static_cast<int>(blockIdx.y));
    const int nvh = prim::readfirstlane(static_cast<int>(p->nvh));
    const int seq = prim::readfirstlane(seq_hv / nvh);
    const int hv = prim::readfirstlane(seq_hv - seq * nvh);
    const int v_base = v_panel * kVSub;
    if (seq >= p->num_sequences || v_base >= 128) return;

    std::int64_t seq_tok0 = 0;
    int seq_tokens = 0, chunk0 = 0, seq_chunks = 0;
    dev::locate_seq(
        p->is_varlen, kChunkSize, p->per_seq_tokens, p->num_sequences,
        p->d_cu_seqlens, p->d_chunk_offsets, seq,
        seq_tok0, seq_tokens, chunk0, seq_chunks);

    float neg_exp_a = 0.0F;
    if ((p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) {
        const float al = fminf(dev::gptr_const<float>(p->a_log_ptr)[hv], 88.0F);
        neg_exp_a = -dev::hw_exp2(al * cprim::kLog2E);
    }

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
            (static_cast<std::int64_t>(seq) * nvh + hv) * 16384LL;
#pragma unroll 1
        for (int hp = 0; hp < 2; ++hp) {
#pragma unroll 1
            for (int base = 0; base < 32 * 128; base += 256) {
                const int idx = base + tid;
                const int v_loc = vf0 ? (idx >> 7) : (idx & 31);
                const int k_idx = vf0 ? (idx & 127) : (idx >> 5);
                const int v_idx = v_base + hp * 32 + v_loc;
                const std::int64_t off = vf0
                    ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                    : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                lds.main_buf.g_f32[v_loc][k_idx] = dht_h[off];
            }
            __syncthreads();
            if ((wave0 >> 1) == hp) {
                const int sub_w = wave0 & 1;
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dh_reg[kt][i] =
                            lds.main_buf.g_f32[sub_w * 16 + dev::mmac_raw_col16(g0, i)][kt * 16 + r0];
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
        int v_wave0 = v_base + wave * 16;
        int thr_row = tid_nl >> 3;
        int thr_sub = tid_nl & 7;
        int thr_c0 = thr_sub * 16;

        const int chunk_id = chunk0 + lc;
        const std::int64_t tok0 = seq_tok0 + static_cast<std::int64_t>(lc) * kChunkSize;
        const int rem = seq_tokens - lc * kChunkSize;
        const int valid_rows = (rem < kChunkSize) ? rem : kChunkSize;

        if (tid_nl == 0) lds.cold_flag = 0;

        std::uint32_t kg_pk[8];
        std::uint32_t kdec_pk[8];
        std::uint32_t qg_pk[8];
        prim::vec4_fp32 l_quad{0.0F, 0.0F, 0.0F, 0.0F};
        prim::vec4_fp32 aqk_quad{0.0F, 0.0F, 0.0F, 0.0F};
        {
            float q_my[16], k_my[16], kt_my[16], gcum_my[16];
            {
                const std::uint32_t fl = p->flags;
                const int hq = hv / static_cast<int>(p->gva);
                float q_sq = 0.0F, k_sq = 0.0F;
                if (thr_row < valid_rows) {
                    const std::int64_t qk_off =
                        ((tok0 + thr_row) * static_cast<std::int64_t>(p->nqh) + hq) * 128 + thr_c0;
                    const auto* qp = dev::gptr_const<std::uint16_t>(p->q_ptr) + qk_off;
                    const auto* kp = dev::gptr_const<std::uint16_t>(p->k_ptr) + qk_off;
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        const float qf = prim::bf16_to_f32(qp[e]);
                        const float kf = prim::bf16_to_f32(kp[e]);
                        q_my[e] = qf;
                        k_my[e] = kf;
                        q_sq = fmaf(qf, qf, q_sq);
                        k_sq = fmaf(kf, kf, k_sq);
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        q_my[e] = 0.0F;
                        k_my[e] = 0.0F;
                    }
                }
                float q_sc = (thr_row < valid_rows) ? p->scale : 0.0F;
                float k_sc = (thr_row < valid_rows) ? 1.0F : 0.0F;
                if ((fl & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) {
                    q_sq += prim::dpp_quad_swap_1_f32(q_sq);
                    q_sq += prim::dpp_quad_swap_2_f32(q_sq);
                    q_sq += prim::shfl_swap_f32<4>(q_sq);
                    prim::wait_lgkmcnt<0>();
                    k_sq += prim::dpp_quad_swap_1_f32(k_sq);
                    k_sq += prim::dpp_quad_swap_2_f32(k_sq);
                    k_sq += prim::shfl_swap_f32<4>(k_sq);
                    prim::wait_lgkmcnt<0>();
                    if (thr_row < valid_rows) {
                        q_sc *= dev::rsqrt_exact(q_sq + p->l2norm_eps);
                        k_sc *= dev::rsqrt_exact(k_sq + p->l2norm_eps);
                    }
                }
                const void* bsrc = ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u && p->raw_b_ptr != nullptr)
                    ? p->raw_b_ptr
                    : p->beta_ptr;
                const bool b_bf16 = ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) && (p->gating_fp32 == 0);
                const bool fuse_sig = (fl & HCU_LA_FLAG_FUSE_BETA_SIGMOID) != 0u;
                const bool allow_neg = (fl & HCU_LA_FLAG_ALLOW_NEG_EIGVAL) != 0u;
                float s_frob = 0.0F;
                if (thr_row < valid_rows) {
                    const std::int64_t boff =
                        ((tok0 + thr_row) * static_cast<std::int64_t>(nvh) + hv) * 128 + thr_c0;
#pragma unroll 1
                    for (int e = 0; e < 16; ++e) {
                        float bv = b_bf16
                            ? prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(bsrc)[boff + e])
                            : dev::gptr_const<float>(bsrc)[boff + e];
                        if (fuse_sig) bv = dev::sigmoid_f32(bv);
                        if (allow_neg) bv *= 2.0F;
                        lds.main_buf.g_f32[thr_row][thr_c0 + e] = bv;
                        prim::wait_lgkmcnt<0>();
                    }
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        q_my[e] *= q_sc;
                        k_my[e] *= k_sc;
                        const float bv = lds.main_buf.g_f32[thr_row][thr_c0 + e];
                        if ((e & 7) == 7) prim::wait_lgkmcnt<0>();
                        kt_my[e] = bv * k_my[e];
                        s_frob = fmaf(bv, k_my[e] * k_my[e], s_frob);
                    }
                    prim::wait_lgkmcnt<0>();
#pragma unroll 1
                    for (int e = 0; e < 16; ++e) {
                        float gl2 = 0.0F, dgm = 1.0F;
                        eval_gdn2_g_and_grad(p, tok0 + thr_row, hv, thr_c0 + e, neg_exp_a, gl2, dgm);
                        lds.main_buf.g_f32[thr_row][thr_c0 + e] = gl2;
                        prim::wait_lgkmcnt<0>();
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        q_my[e] = 0.0F;
                        k_my[e] = 0.0F;
                        kt_my[e] = 0.0F;
                        lds.main_buf.g_f32[thr_row][thr_c0 + e] = 0.0F;
                        if (e == 7) prim::wait_lgkmcnt<0>();
                    }
                }
                if ((fl & HCU_LA_FLAG_SAFE_GATE) != 0u) {
                    s_frob += prim::dpp_quad_swap_1_f32(s_frob);
                    s_frob += prim::dpp_quad_swap_2_f32(s_frob);
                    s_frob += prim::shfl_swap_f32<4>(s_frob);
                    prim::wait_lgkmcnt<0>();
                    const float tau_frob = allow_neg ? 2.0F : 1.0F;
                    if (thr_row < valid_rows && s_frob > tau_frob) {
                        const float alpha_frob = tau_frob * dev::rcp_exact(s_frob);
#pragma unroll
                        for (int e = 0; e < 16; ++e) kt_my[e] *= alpha_frob;
                    }
                }
            }
            __syncthreads();

            if (tid_nl < 128) {
                const int mid_row = (valid_rows - 1) >> 1;
                float acc = 0.0F;
                float g0 = 0.0F;
                for (int m = 0; m < valid_rows; ++m) {
                    acc += lds.main_buf.g_f32[m][tid_nl];
                    if (m == 0) g0 = acc;
                    lds.main_buf.g_f32[m][tid_nl] = acc;
                    if (m == mid_row) lds.g_mid[tid_nl] = acc;
                }
                prim::wait_lgkmcnt<0>();
                for (int m = valid_rows; m < 32; ++m) {
                    lds.main_buf.g_f32[m][tid_nl] = 0.0F;
                    prim::wait_lgkmcnt<0>();
                }
                lds.g_last[tid_nl] = acc;
                if (fabsf(acc) > 14.0F || fabsf(g0 - acc) > 14.0F) lds.cold_flag = 1;
            }
            __syncthreads();

#pragma unroll
            for (int e = 0; e < 16; ++e) {
                gcum_my[e] = lds.main_buf.g_f32[thr_row][thr_c0 + e];
                if (e == 7) prim::wait_lgkmcnt<0>();
            }
            prim::wait_lgkmcnt<0>();
            const bool is_cold = prim::readfirstlane(lds.cold_flag) != 0;
            __syncthreads();

            if (!is_cold) {
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    const float gm = lds.g_mid[thr_c0 + e];
                    const float p_pos = (thr_row < valid_rows) ? dev::hw_exp2(gcum_my[e] - gm) : 0.0F;
                    const float p_neg = (thr_row < valid_rows) ? dev::hw_exp2(gm - gcum_my[e]) : 0.0F;
                    lds.main_buf.qk.a[thr_row][thr_c0 + e] = prim::f32_to_bf16_fast(kt_my[e] * p_pos);
                    lds.main_buf.qk.b[thr_row][thr_c0 + e] = prim::f32_to_bf16_fast(k_my[e] * p_neg);
                    if ((e & 3) == 3) prim::wait_lgkmcnt<0>();
                }
                __syncthreads();
                {
                    const int rh = (wave == 1 || wave == 2) ? 1 : 0;
                    const int ch = (wave >= 2) ? 1 : 0;
#pragma unroll
                    for (int kt = 0; kt < kKTiles; ++kt) {
                        l_quad = dev::mmac_bf16(
                            dev::load_lds_bf16x4(lds.main_buf.qk.a[rh * 16 + r], kt * 16 + g * 4),
                            dev::load_lds_bf16x4(lds.main_buf.qk.b[ch * 16 + r], kt * 16 + g * 4),
                            l_quad);
                        if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                    }
                    l_quad = dev::mmac_to_contig(l_quad, r, g);
                    prim::wait_lgkmcnt<0>();
                }
                __syncthreads();

#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    const float gm = lds.g_mid[thr_c0 + e];
                    const float p_pos = (thr_row < valid_rows) ? dev::hw_exp2(gcum_my[e] - gm) : 0.0F;
                    lds.main_buf.qk.a[thr_row][thr_c0 + e] = prim::f32_to_bf16_fast(q_my[e] * p_pos);
                    if ((e & 3) == 3) prim::wait_lgkmcnt<0>();
                }
                __syncthreads();
                {
                    const int rh = (wave == 1 || wave == 2) ? 1 : 0;
                    const int ch = (wave >= 2) ? 1 : 0;
#pragma unroll
                    for (int kt = 0; kt < kKTiles; ++kt) {
                        aqk_quad = dev::mmac_bf16(
                            dev::load_lds_bf16x4(lds.main_buf.qk.a[rh * 16 + r], kt * 16 + g * 4),
                            dev::load_lds_bf16x4(lds.main_buf.qk.b[ch * 16 + r], kt * 16 + g * 4),
                            aqk_quad);
                        if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                    }
                    aqk_quad = dev::mmac_to_contig(aqk_quad, r, g);
                    prim::wait_lgkmcnt<0>();
                }
                __syncthreads();
            } else {
                const int rh = (wave == 1 || wave == 2) ? 1 : 0;
                const int ch = (wave >= 2) ? 1 : 0;
                const int row_i = rh * 16 + r;
                const int col_j0 = ch * 16 + g * 4;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lds.main_buf.g_f32[row_i][64 + col_j0 + i] = 0.0F;
                    lds.main_buf.g_f32[row_i][96 + col_j0 + i] = 0.0F;
                }
                __syncthreads();
#pragma unroll 1
                for (int cs = 0; cs < 8; ++cs) {
                    const int t_cs = dev::no_licm(tid);
                    if ((t_cs & 7) == cs) {
                        const int tr_cs = t_cs >> 3;
#pragma unroll
                        for (int e = 0; e < 16; ++e) {
                            lds.main_buf.g_f32[tr_cs][0 + e] = q_my[e];
                            lds.main_buf.g_f32[tr_cs][16 + e] = k_my[e];
                            lds.main_buf.g_f32[tr_cs][32 + e] = kt_my[e];
                            lds.main_buf.g_f32[tr_cs][48 + e] = gcum_my[e];
                            if ((e & 1) == 1) prim::wait_lgkmcnt<0>();
                        }
                    }
                    __syncthreads();
                    if (wave < 3 && row_i < valid_rows) {
#pragma unroll 1
                        for (int i = 0; i < 4; ++i) {
                            const int col_j = col_j0 + i;
                            if (col_j <= row_i && col_j < valid_rows) {
                                float sa = lds.main_buf.g_f32[row_i][64 + col_j];
                                float sl = lds.main_buf.g_f32[row_i][96 + col_j];
#pragma unroll 1
                                for (int e = 0; e < 16; ++e) {
                                    const float dec = dev::hw_exp2(
                                        lds.main_buf.g_f32[row_i][48 + e] - lds.main_buf.g_f32[col_j][48 + e]);
                                    const float kj = lds.main_buf.g_f32[col_j][16 + e];
                                    sa = fmaf(lds.main_buf.g_f32[row_i][0 + e] * kj, dec, sa);
                                    if (col_j < row_i) {
                                        sl = fmaf(lds.main_buf.g_f32[row_i][32 + e] * kj, dec, sl);
                                    }
                                    prim::wait_lgkmcnt<0>();
                                }
                                lds.main_buf.g_f32[row_i][64 + col_j] = sa;
                                if (col_j < row_i) {
                                    lds.main_buf.g_f32[row_i][96 + col_j] = sl;
                                }
                                prim::wait_lgkmcnt<0>();
                            }
                        }
                    }
                    __syncthreads();
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    aqk_quad[i] = lds.main_buf.g_f32[row_i][64 + col_j0 + i];
                    l_quad[i] = lds.main_buf.g_f32[row_i][96 + col_j0 + i];
                }
                prim::wait_lgkmcnt<0>();
                __syncthreads();
            }

#pragma unroll
            for (int p2 = 0; p2 < 8; ++p2) {
                const int e0 = 2 * p2 + 0;
                const int e1 = 2 * p2 + 1;
                const float gl0 = lds.g_last[thr_c0 + e0];
                const float gl1 = lds.g_last[thr_c0 + e1];
                if (p2 == 3) prim::wait_lgkmcnt<0>();
                const float eg0 = (thr_row < valid_rows) ? dev::hw_exp2(gcum_my[e0]) : 0.0F;
                const float eg1 = (thr_row < valid_rows) ? dev::hw_exp2(gcum_my[e1]) : 0.0F;
                const float ed0 = (thr_row < valid_rows) ? dev::hw_exp2(gl0 - gcum_my[e0]) : 0.0F;
                const float ed1 = (thr_row < valid_rows) ? dev::hw_exp2(gl1 - gcum_my[e1]) : 0.0F;
                kg_pk[p2] = static_cast<std::uint32_t>(prim::f32_to_bf16_fast(kt_my[e0] * eg0)) |
                            (static_cast<std::uint32_t>(prim::f32_to_bf16_fast(kt_my[e1] * eg1)) << 16);
                kdec_pk[p2] = static_cast<std::uint32_t>(prim::f32_to_bf16_fast(k_my[e0] * ed0)) |
                              (static_cast<std::uint32_t>(prim::f32_to_bf16_fast(k_my[e1] * ed1)) << 16);
                qg_pk[p2] = static_cast<std::uint32_t>(prim::f32_to_bf16_fast(q_my[e0] * eg0)) |
                            (static_cast<std::uint32_t>(prim::f32_to_bf16_fast(q_my[e1] * eg1)) << 16);
            }
            prim::wait_lgkmcnt<0>();
        }

        // Refresh tid_nl mid-chunk
        tid_nl = dev::no_licm(tid);
        wave = prim::readfirstlane(tid_nl >> 6);
        lane = tid_nl & 63;
        r = lane & 15;
        g = lane >> 4;
        v_wave0 = v_base + wave * 16;
        thr_row = tid_nl >> 3;
        thr_sub = tid_nl & 7;
        thr_c0 = thr_sub * 16;

        {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave >= 2) ? 1 : 0;
            const int row_i = rh * 16 + r;
            const int col_j0 = ch * 16 + g * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col_j = col_j0 + i;
                const bool ok_a = (wave < 3) && (row_i < valid_rows) && (col_j <= row_i);
                aqk_quad[i] = ok_a ? aqk_quad[i] : 0.0F;
                lds.main_buf.l_f32[row_i][col_j] = (ok_a && col_j < row_i) ? l_quad[i] : 0.0F;
            }
        }
        __syncthreads();

        dev::invert_unit_lower_32x32_wave0(lds.main_buf.l_f32, valid_rows, tid_nl);
        __syncthreads();

        prim::vec4_fp32 t_quad{0.0F, 0.0F, 0.0F, 0.0F};
        {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave >= 2) ? 1 : 0;
            const int row_i = rh * 16 + r;
            const int col_j0 = ch * 16 + g * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) t_quad[i] = lds.main_buf.l_f32[row_i][col_j0 + i];
            dev::store_lds_bf16x4(lds.sq_bf16[row_i], col_j0, dev::pack_bf16x4(t_quad));
        }
        __syncthreads();

        // Compute U = T_mat @ (w_eff * V) [32, 64] and W = T_mat @ K_g [32, 128] -> w_pk[8]
        {
#pragma unroll
            for (int p2 = 0; p2 < 8; ++p2) {
                lds.main_buf.h_k[thr_c0 + 2 * p2 + 0][thr_row] = static_cast<std::uint16_t>(kg_pk[p2] & 0xFFFFu);
                lds.main_buf.h_k[thr_c0 + 2 * p2 + 1][thr_row] = static_cast<std::uint16_t>(kg_pk[p2] >> 16);
                if ((p2 & 3) == 3) prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        prim::vec4_bf16 w_my[2][2];
#pragma unroll
        for (int kw = 0; kw < 2; ++kw) {
            const int kt_own = wave * 2 + kw;
            const prim::vec4_bf16 bk0 = dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], 0 + g * 4);
            const prim::vec4_bf16 bk1 = dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], 16 + g * 4);
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 0 + g * 4), bk0, acc);
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 16 + g * 4), bk1, acc);
                prim::wait_lgkmcnt<0>();
                w_my[mh][kw] = dev::pack_bf16x4(dev::mmac_to_contig(acc, r, g));
                prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        {
            const int v_c0 = thr_sub * 8;
            if (thr_row < valid_rows) {
                const bool fuse_sig = (p->flags & HCU_LA_FLAG_FUSE_BETA_SIGMOID) != 0u;
                const std::int64_t vw_off =
                    ((tok0 + thr_row) * static_cast<std::int64_t>(nvh) + hv) * 128 + v_base + v_c0;
                const auto* vp_g = dev::gptr_const<std::uint16_t>(p->v_ptr) + vw_off;
                const auto* wp_g = dev::gptr_const<float>(p->write_w_ptr) + vw_off;
#pragma unroll 1
                for (int e = 0; e < 8; ++e) {
                    float wv = wp_g[e];
                    if (fuse_sig) wv = dev::sigmoid_f32(wv);
                    lds.main_buf.pv.bt[v_c0 + e][thr_row] =
                        prim::f32_to_bf16_fast(prim::bf16_to_f32(vp_g[e]) * wv);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) lds.main_buf.pv.bt[v_c0 + e][thr_row] = 0u;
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
                    dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], jh * 16 + g * 4),
                    dev::load_lds_bf16x4(lds.main_buf.pv.bt[wave * 16 + r], jh * 16 + g * 4),
                    acc);
            }
            prim::wait_lgkmcnt<0>();
            u_reg[mh] = dev::mmac_to_contig(acc, r, g);
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

#pragma unroll
        for (int kw = 0; kw < 2; ++kw) {
            const int kt_own = wave * 2 + kw;
            dev::store_lds_bf16x4(lds.main_buf.qk.a[0 * 16 + r], kt_own * 16 + g * 4, w_my[0][kw]);
            dev::store_lds_bf16x4(lds.main_buf.qk.a[1 * 16 + r], kt_own * 16 + g * 4, w_my[1][kw]);
        }
        __syncthreads();

        std::uint32_t w_pk[8];
#pragma unroll
        for (int p2 = 0; p2 < 8; ++p2) {
            const std::uint32_t wl = lds.main_buf.qk.a[thr_row][thr_c0 + 2 * p2 + 0];
            const std::uint32_t wh = lds.main_buf.qk.a[thr_row][thr_c0 + 2 * p2 + 1];
            w_pk[p2] = wl | (wh << 16);
            if ((p2 & 3) == 3) prim::wait_lgkmcnt<0>();
        }

        const auto* hc_base = dev::gptr_const<std::uint16_t>(p->h_ckpt_ptr) +
            (static_cast<std::int64_t>(chunk_id) * nvh + hv) * 16384LL;
        {
            const bool vf_loc = (p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
#pragma unroll 1
            for (int kt = 0; kt < kKTiles; ++kt) {
                const int k_idx = kt * 16 + r;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int v_idx = v_wave0 + dev::mmac_raw_col16(g, i);
                    const std::int64_t off = vf_loc
                        ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                    lds.main_buf.h_t[wave * 16 + dev::mmac_raw_col16(g, i)][k_idx] = hc_base[off];
                }
                prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        prim::vec4_fp32 vnew_reg[2] = {u_reg[0], u_reg[1]};
#pragma unroll 1
        for (int kp4 = 0; kp4 < 4; ++kp4) {
            if ((thr_sub >> 1) == kp4) {
                const int loc_c0 = (thr_sub & 1) * 16;
#pragma unroll
                for (int p2 = 0; p2 < 8; ++p2) {
                    lds.sq_bf16[thr_row][loc_c0 + 2 * p2 + 0] = static_cast<std::uint16_t>(w_pk[p2] & 0xFFFFu);
                    lds.sq_bf16[thr_row][loc_c0 + 2 * p2 + 1] = static_cast<std::uint16_t>(w_pk[p2] >> 16);
                    if ((p2 & 3) == 3) prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 wh{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int lk = 0; lk < 2; ++lk) {
                    const int kt = kp4 * 2 + lk;
                    wh = dev::mmac_bf16(
                        dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], lk * 16 + g * 4),
                        dev::load_lds_bf16x4(lds.main_buf.h_t[wave * 16 + r], kt * 16 + g * 4),
                        wh);
                }
                prim::wait_lgkmcnt<0>();
                wh = dev::mmac_to_contig(wh, r, g);
                prim::wait_lgkmcnt<0>();
#pragma unroll
                for (int i = 0; i < 4; ++i) vnew_reg[mh][i] -= wh[i];
            }
            __syncthreads();
        }
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            if ((mh * 16 + r) >= valid_rows) {
                vnew_reg[mh] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
            }
        }

        // Refresh tid_nl before tape export & dH update
        tid_nl = dev::no_licm(tid);
        wave = prim::readfirstlane(tid_nl >> 6);
        lane = tid_nl & 63;
        r = lane & 15;
        g = lane >> 4;
        v_wave0 = v_base + wave * 16;
        thr_row = tid_nl >> 3;
        thr_sub = tid_nl & 7;
        thr_c0 = thr_sub * 16;

        auto* tape_slot = dev::gptr_mut<std::uint8_t>(p->tape_ptr) +
            (static_cast<std::size_t>(chunk_id) * static_cast<std::size_t>(nvh) + hv) * kGdn2TapeStrideBytes;
        auto* tape_vn = reinterpret_cast<__attribute__((address_space(1))) std::uint16_t*>(
            tape_slot + kTapeVnOff + static_cast<std::size_t>(v_panel) * 4096u);
        auto* tape_dvt = reinterpret_cast<__attribute__((address_space(1))) std::uint16_t*>(
            tape_slot + kTapeDvtOff + static_cast<std::size_t>(v_panel) * 4096u);
        auto* tape_dh = reinterpret_cast<__attribute__((address_space(1))) std::uint16_t*>(
            tape_slot + kTapeDhOff + static_cast<std::size_t>(v_panel) * 16384u);
        auto* tape_phi = reinterpret_cast<__attribute__((address_space(1))) float*>(
            tape_slot + kTapePhiOff + static_cast<std::size_t>(v_panel) * 512u);
        auto* tape_dh_isc = reinterpret_cast<__attribute__((address_space(1))) float*>(
            tape_slot + kTapeDhIscOff);

        // Stage A_qk^T into sq_bf16, dO^T into pv.at, V_new^T into pv.bt, and export V_new_panel to tape!
        for (int idx = tid_nl; idx < 32 * 36; idx += 256) (&lds.sq_bf16[0][0])[idx] = 0u;
        __syncthreads();
        if (wave < 3) {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave == 2) ? 1 : 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.sq_bf16[ch * 16 + g * 4 + i][rh * 16 + r] = prim::f32_to_bf16_fast(aqk_quad[i]);
            }
            prim::wait_lgkmcnt<0>();
        }
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int row_i = mh * 16 + r;
            const int vc_loc = wave * 16 + g * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                std::uint16_t do_b = 0u;
                if (row_i < valid_rows) {
                    do_b = dev::gptr_const<std::uint16_t>(p->dout_ptr)[
                        ((tok0 + row_i) * static_cast<std::int64_t>(nvh) + hv) * 128 + v_base + vc_loc + i];
                }
                const std::uint16_t vn_b = prim::f32_to_bf16_fast(vnew_reg[mh][i]);
                lds.main_buf.pv.at[vc_loc + i][row_i] = do_b;
                tape_vn[row_i * 64 + vc_loc + i] = vn_b;
            }
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        prim::vec4_bf16 do_t_reg[2];
        prim::vec4_fp32 dvnew_reg[2];
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            do_t_reg[mh] = dev::load_lds_bf16x4(lds.main_buf.pv.at[wave * 16 + r], mh * 16 + g * 4);
        }
        prim::wait_lgkmcnt<0>();
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int ih = 0; ih < 2; ++ih) {
                acc = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], ih * 16 + g * 4),
                    do_t_reg[ih],
                    acc);
            }
            prim::wait_lgkmcnt<0>();
            dvnew_reg[mh] = dev::mmac_to_contig(acc, r, g);
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        // Uniform 64-col panel scale for dH_after_panel -> export dH_after_panel to tape AND add K_dec @ dH_after to dvnew_reg!
        float dh_amax = 0.0F;
#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) dh_amax = fmaxf(dh_amax, fabsf(dh_reg[kt][i]));
        }
        const float dh_wmax = prim::warp_max_64(dh_amax);
        if (lane == 0) lds.wave_red[wave] = dh_wmax;
        __syncthreads();
        const float panel_max = fmaxf(
            fmaxf(lds.wave_red[0], lds.wave_red[1]),
            fmaxf(lds.wave_red[2], lds.wave_red[3]));
        float panel_sc = 1.0F, panel_isc = 1.0F;
        if (panel_max > 0.0F && (panel_max > 64.0F || panel_max < 0.015625F)) {
            int exp_i = 0;
            frexpf(panel_max, &exp_i);
            panel_sc = ldexpf(1.0F, -exp_i);
            panel_isc = ldexpf(1.0F, exp_i);
        }
        if (tid_nl == 0) {
            tape_dh_isc[v_panel] = panel_isc;
        }
#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            const int k_idx = kt * 16 + r;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int v_loc = wave * 16 + dev::mmac_raw_col16(g, i);
                lds.main_buf.h_t[v_loc][k_idx] = prim::f32_to_bf16_fast(dh_reg[kt][i] * panel_sc);
            }
            if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
        }
        __syncthreads();
#pragma unroll 1
        for (int base = 0; base < 128 * 64; base += 256) {
            const int idx = base + tid_nl;
            tape_dh[idx] = lds.main_buf.h_t[idx & 63][idx >> 6];
        }

#pragma unroll 1
        for (int kp4 = 0; kp4 < 4; ++kp4) {
            if ((thr_sub >> 1) == kp4) {
                const int loc_c0 = (thr_sub & 1) * 16;
#pragma unroll
                for (int p2 = 0; p2 < 8; ++p2) {
                    lds.sq_bf16[thr_row][loc_c0 + 2 * p2 + 0] = static_cast<std::uint16_t>(kdec_pk[p2] & 0xFFFFu);
                    lds.sq_bf16[thr_row][loc_c0 + 2 * p2 + 1] = static_cast<std::uint16_t>(kdec_pk[p2] >> 16);
                    if ((p2 & 3) == 3) prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int lk = 0; lk < 2; ++lk) {
                    const int kt = kp4 * 2 + lk;
                    acc = dev::mmac_bf16(
                        dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], lk * 16 + g * 4),
                        dev::load_lds_bf16x4(lds.main_buf.h_t[wave * 16 + r], kt * 16 + g * 4),
                        acc);
                }
                prim::wait_lgkmcnt<0>();
                acc = dev::mmac_to_contig(acc, r, g);
                prim::wait_lgkmcnt<0>();
                const float mv = ((mh * 16 + r) < valid_rows) ? panel_isc : 0.0F;
#pragma unroll
                for (int i = 0; i < 4; ++i) dvnew_reg[mh][i] = fmaf(acc[i], mv, dvnew_reg[mh][i]);
            }
            __syncthreads();
        }

        // Stage T_mat^T into sq_bf16 and dV_new^T into pv.at -> dV_tilde = T_mat^T @ dV_new
        for (int idx = tid_nl; idx < 32 * 36; idx += 256) (&lds.sq_bf16[0][0])[idx] = 0u;
        __syncthreads();
        if (wave < 3) {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave == 2) ? 1 : 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.sq_bf16[ch * 16 + g * 4 + i][rh * 16 + r] = prim::f32_to_bf16_fast(t_quad[i]);
            }
        }
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int row_i = mh * 16 + r;
            const int vc_loc = wave * 16 + g * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.main_buf.pv.at[vc_loc + i][row_i] = prim::f32_to_bf16_fast(dvnew_reg[mh][i]);
            }
        }
        __syncthreads();

        prim::vec4_bf16 dvnew_t_reg[2];
        prim::vec4_fp32 dvtilde_reg[2];
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            dvnew_t_reg[mh] = dev::load_lds_bf16x4(lds.main_buf.pv.at[wave * 16 + r], mh * 16 + g * 4);
        }
        prim::wait_lgkmcnt<0>();
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int ih = 0; ih < 2; ++ih) {
                acc = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], ih * 16 + g * 4),
                    dvnew_t_reg[ih],
                    acc);
            }
            prim::wait_lgkmcnt<0>();
            dvtilde_reg[mh] = dev::mmac_to_contig(acc, r, g);
            prim::wait_lgkmcnt<0>();
        }

        // Stage dvtilde_reg into lds.main_buf.g_f32[0..31][0..63] so dV/dW/tape_dvt writeback stays rolled (-2.5 KiB .text!)
        __syncthreads();
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int row_i = mh * 16 + r;
            const int vc_loc = wave * 16 + g * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.main_buf.g_f32[row_i][vc_loc + i] = dvtilde_reg[mh][i];
            }
        }
        __syncthreads();
        {
            const bool fuse_sig = (p->flags & HCU_LA_FLAG_FUSE_BETA_SIGMOID) != 0u;
#pragma unroll 1
            for (int mh = 0; mh < 2; ++mh) {
                const int row_i = mh * 16 + r;
                const int vc_loc = wave * 16 + g * 4;
                const int vc_glob = v_base + vc_loc;
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const float dvt_val = lds.main_buf.g_f32[row_i][vc_loc + i];
                    tape_dvt[row_i * 64 + vc_loc + i] =
                        (row_i < valid_rows) ? prim::f32_to_bf16_fast(dvt_val) : 0u;
                    if (row_i < valid_rows) {
                        const std::int64_t off =
                            ((tok0 + row_i) * static_cast<std::int64_t>(nvh) + hv) * 128 + vc_glob + i;
                        const float vf = prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(p->v_ptr)[off]);
                        float w_eff = dev::gptr_const<float>(p->write_w_ptr)[off];
                        float w_mult = 1.0F;
                        if (fuse_sig) {
                            const float sig = dev::sigmoid_f32(w_eff);
                            w_eff = sig;
                            w_mult = sig * (1.0F - sig);
                        }
                        dev::gptr_mut<std::uint16_t>(p->dv_ptr)[off] = prim::f32_to_bf16_fast(w_eff * dvt_val);
                        dev::gptr_mut<float>(p->dw_ptr)[off] = (vf * dvt_val) * w_mult;
                    }
                    prim::wait_lgkmcnt<0>();
                }
            }
        }
        __syncthreads();

        // Compute exact FP32 phi_before = <dH_after, alpha_chunk * H_before>_F (no k_dec*v_new self-term cancellation in dG!)
        // AND update dh_reg = alpha_chunk * dh_reg + Q_g^T @ dO!
#pragma unroll
        for (int p2 = 0; p2 < 8; ++p2) {
            lds.main_buf.h_k[thr_c0 + 2 * p2 + 0][32 + thr_row] = static_cast<std::uint16_t>(qg_pk[p2] & 0xFFFFu);
            lds.main_buf.h_k[thr_c0 + 2 * p2 + 1][32 + thr_row] = static_cast<std::uint16_t>(qg_pk[p2] >> 16);
            if ((p2 & 3) == 3) prim::wait_lgkmcnt<0>();
        }
        if (tid_nl < 128) lds.g_mid[tid_nl] = 0.0F;
        __syncthreads();

        float phi_k_row[kKTiles];
        {
            const bool vf_loc = (p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const int k_idx = kt * 16 + r;
                const float ac = dev::hw_exp2(lds.g_last[k_idx]);
                float p_acc = 0.0F;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int v_idx = v_wave0 + dev::mmac_raw_col16(g, i);
                    const std::int64_t off = vf_loc
                        ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                    p_acc = fmaf(dh_reg[kt][i], prim::bf16_to_f32(hc_base[off]) * ac, p_acc);
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                phi_k_row[kt] = p_acc;

                prim::vec4_fp32 dh_cur{
                    dh_reg[kt][0] * ac, dh_reg[kt][1] * ac, dh_reg[kt][2] * ac, dh_reg[kt][3] * ac};
                dh_cur = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.main_buf.h_k[k_idx], 32 + g * 4), do_t_reg[0], dh_cur);
                dh_cur = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.main_buf.h_k[k_idx], 48 + g * 4), do_t_reg[1], dh_cur);
                prim::wait_lgkmcnt<0>();
                dh_reg[kt] = dh_cur;
            }
        }
        __syncthreads();

#pragma unroll
        for (int p2 = 0; p2 < 8; ++p2) {
            const std::uint16_t w0 = static_cast<std::uint16_t>(w_pk[p2] & 0xFFFFu);
            const std::uint16_t w1 = static_cast<std::uint16_t>(w_pk[p2] >> 16);
            lds.main_buf.h_k[thr_c0 + 2 * p2 + 0][thr_row] = prim::f32_to_bf16_fast(-prim::bf16_to_f32(w0));
            lds.main_buf.h_k[thr_c0 + 2 * p2 + 1][thr_row] = prim::f32_to_bf16_fast(-prim::bf16_to_f32(w1));
            if ((p2 & 3) == 3) prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            const int k_idx = kt * 16 + r;
            prim::vec4_fp32 dh_cur = dh_reg[kt];
            dh_cur = dev::mmac_bf16(
                dev::load_lds_bf16x4(lds.main_buf.h_k[k_idx], 0 + g * 4), dvnew_t_reg[0], dh_cur);
            dh_cur = dev::mmac_bf16(
                dev::load_lds_bf16x4(lds.main_buf.h_k[k_idx], 16 + g * 4), dvnew_t_reg[1], dh_cur);
            prim::wait_lgkmcnt<0>();
            dh_reg[kt] = dh_cur;
        }
        __syncthreads();

#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            const int k_idx = kt * 16 + r;
            float p_row = phi_k_row[kt];
            p_row += prim::bpermute_f32(p_row, r + 16 * (g ^ 1));
            p_row += prim::bpermute_f32(p_row, r + 16 * (g ^ 2));
            prim::wait_lgkmcnt<0>();
            if (g == 0) {
                lds.main_buf.g_f32[wave][k_idx] = p_row;
            }
        }
        __syncthreads();
        if (tid_nl < 128) {
            tape_phi[tid_nl] =
                (lds.main_buf.g_f32[0][tid_nl] + lds.main_buf.g_f32[1][tid_nl]) +
                (lds.main_buf.g_f32[2][tid_nl] + lds.main_buf.g_f32[3][tid_nl]);
        }
        __syncthreads();
    }

    if (p->dh0_ptr != nullptr) {
        const int wave0 = prim::readfirstlane(tid >> 6);
        const int lane0 = tid & 63;
        const int r0 = lane0 & 15;
        const int g0 = lane0 >> 4;
        const bool vf0 = (p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
        auto* dh0_h = dev::gptr_mut<float>(p->dh0_ptr) +
            (static_cast<std::int64_t>(seq) * nvh + hv) * 16384LL;
#pragma unroll 1
        for (int hp = 0; hp < 2; ++hp) {
            if ((wave0 >> 1) == hp) {
                const int sub_w = wave0 & 1;
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        lds.main_buf.g_f32[sub_w * 16 + dev::mmac_raw_col16(g0, i)][kt * 16 + r0] =
                            dh_reg[kt][i];
                    }
                    if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int base = 0; base < 32 * 128; base += 256) {
                const int idx = base + tid;
                const int v_loc = vf0 ? (idx >> 7) : (idx & 31);
                const int k_idx = vf0 ? (idx & 127) : (idx >> 5);
                const int v_idx = v_base + hp * 32 + v_loc;
                const std::int64_t off = vf0
                    ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                    : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                dh0_h[off] = lds.main_buf.g_f32[v_loc][k_idx];
            }
            __syncthreads();
        }
    }
#else
    (void)args_in;
#endif
}

// ============================================================================
// Stage 2B: 100% Chunk-Parallel dQ_hv, dK_hv, SAFE_GATE VJP, dBeta, & dG Kernel
// Grid: (total_chunks, Hv), Block: 256 (4 waves), <= 21.0 KiB LDS (3 CTAs/CU!)
// ============================================================================
struct Gdn2BwdStage2BLds {
    union {
        float g_f32[32][129];               // 16,512 B
        float l_f32[32][33];                //  4,224 B
        std::uint16_t h_k[128][68];         // 17,408 B
        struct {
            std::uint16_t do_p[32][68];     //  4,352 B
            std::uint16_t vn_p[32][68];     //  4,352 B
            std::uint16_t dvt_p[32][68];    //  4,352 B
        } pv;                               // 13,056 B
    } main_buf;                             // 17,408 B
    std::uint16_t sq_bf16[32][36];          //  2,304 B
    float g_mid[128];                       //    512 B
    float g_last[128];                      //    512 B
    int cold_flag;                          //      4 B
    Gdn2BwdArgs args;
};
static_assert(sizeof(Gdn2BwdStage2BLds) <= 21504u, "Gdn2BwdStage2BLds <= 21,504 B");

__global__ __launch_bounds__(256, 3)
void gdn2_bwd_chunk_dqkg_kernel(Gdn2BwdArgs args_in) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    constexpr int kKTiles = 8;
    constexpr int kKTilesPerWave = 2;

    __shared__ Gdn2BwdStage2BLds lds;
    const int tid = static_cast<int>(threadIdx.x);
    const auto* p = dev::stage_args_lds(lds.args, args_in, tid);

    const int chunk_id = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int hv = prim::readfirstlane(static_cast<int>(blockIdx.y));
    const int nvh = prim::readfirstlane(static_cast<int>(p->nvh));
    const int hq = prim::readfirstlane(hv / static_cast<int>(p->gva));

    std::int64_t tok0 = 0;
    int valid_rows = 0, seq = 0, lc = 0, seq_chunks = 0;
    if (!dev::locate_chunk(
            p->is_varlen, kChunkSize, p->per_seq_tokens, p->num_sequences, p->total_chunks,
            p->d_cu_seqlens, p->d_chunk_offsets, chunk_id,
            tok0, valid_rows, seq, lc, seq_chunks)) {
        return;
    }

    int tid_nl = dev::no_licm(tid);
    int wave = prim::readfirstlane(tid_nl >> 6);
    int lane = tid_nl & 63;
    int r = lane & 15;
    int g = lane >> 4;
    int thr_row = tid_nl >> 3;
    int thr_sub = tid_nl & 7;
    int thr_c0 = thr_sub * 16;

    float neg_exp_a = 0.0F;
    if ((p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) {
        const float al = fminf(dev::gptr_const<float>(p->a_log_ptr)[hv], 88.0F);
        neg_exp_a = -dev::hw_exp2(al * cprim::kLog2E);
    }

    auto* tape_slot = dev::gptr_mut<std::uint8_t>(p->tape_ptr) +
        (static_cast<std::size_t>(chunk_id) * static_cast<std::size_t>(nvh) + hv) * kGdn2TapeStrideBytes;
    const auto* hc_base = dev::gptr_const<std::uint16_t>(p->h_ckpt_ptr) +
        (static_cast<std::int64_t>(chunk_id) * nvh + hv) * 16384LL;

    auto* t_buf0 = reinterpret_cast<__attribute__((address_space(1))) float*>(tape_slot);
    auto* t_buf1 = reinterpret_cast<__attribute__((address_space(1))) float*>(tape_slot + 16384u);
    auto* t_buf2 = reinterpret_cast<__attribute__((address_space(1))) float*>(tape_slot + 32768u);

    // Step 1: Accumulate daqk_acc, dl_acc, dkd_acc, dqg_acc, dkg_acc across the 2 V-panels from tape_slot + h_ckpt!
    prim::vec4_fp32 daqk_acc{0.0F, 0.0F, 0.0F, 0.0F};
    prim::vec4_fp32 dl_acc{0.0F, 0.0F, 0.0F, 0.0F};
    {
        prim::vec4_fp32 dqg_acc[2][kKTilesPerWave];
        prim::vec4_fp32 dkg_acc[2][kKTilesPerWave];
        prim::vec4_fp32 dkd_acc[2][kKTilesPerWave];
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
            for (int kw = 0; kw < kKTilesPerWave; ++kw) {
                dqg_acc[mh][kw] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
                dkg_acc[mh][kw] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
                dkd_acc[mh][kw] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
            }
        }

#pragma unroll 1
        for (int vp = 0; vp < 2; ++vp) {
            const int t_vp = dev::no_licm(tid);
            const int w_vp = prim::readfirstlane(t_vp >> 6);
            const int r_vp = t_vp & 15;
            const int g_vp = (t_vp >> 4) & 3;
            const int tr_vp = t_vp >> 3;
            const int ts_vp = t_vp & 7;
            const int v_base = vp * 64;
            const int vc0 = ts_vp * 8;
            const auto* tape_vn = reinterpret_cast<const __attribute__((address_space(1))) std::uint16_t*>(
                tape_slot + kTapeVnOff + static_cast<std::size_t>(vp) * 4096u);
            const auto* tape_dvt = reinterpret_cast<const __attribute__((address_space(1))) std::uint16_t*>(
                tape_slot + kTapeDvtOff + static_cast<std::size_t>(vp) * 4096u);
            const auto* tape_dh = reinterpret_cast<const __attribute__((address_space(1))) std::uint16_t*>(
                tape_slot + kTapeDhOff + static_cast<std::size_t>(vp) * 16384u);
            const float vp_isc = reinterpret_cast<const __attribute__((address_space(1))) float*>(
                tape_slot + kTapeDhIscOff)[vp];

#pragma unroll 1
            for (int e = 0; e < 8; ++e) {
                std::uint16_t do_b = 0u;
                if (tr_vp < valid_rows) {
                    do_b = dev::gptr_const<std::uint16_t>(p->dout_ptr)[
                        ((tok0 + tr_vp) * static_cast<std::int64_t>(nvh) + hv) * 128 + v_base + vc0 + e];
                }
                lds.main_buf.pv.do_p[tr_vp][vc0 + e] = do_b;
                lds.main_buf.pv.vn_p[tr_vp][vc0 + e] = tape_vn[tr_vp * 64 + vc0 + e];
                lds.main_buf.pv.dvt_p[tr_vp][vc0 + e] = tape_dvt[tr_vp * 64 + vc0 + e];
                prim::wait_lgkmcnt<0>();
            }
            __syncthreads();

            {
                const int rh = (w_vp == 1 || w_vp == 2) ? 1 : 0;
                const int ch = (w_vp >= 2) ? 1 : 0;
#pragma unroll
                for (int vt = 0; vt < 4; ++vt) {
                    const prim::vec4_bf16 b_vn =
                        dev::load_lds_bf16x4(lds.main_buf.pv.vn_p[ch * 16 + r_vp], vt * 16 + g_vp * 4);
                    daqk_acc = dev::mmac_bf16(
                        dev::load_lds_bf16x4(lds.main_buf.pv.do_p[rh * 16 + r_vp], vt * 16 + g_vp * 4),
                        b_vn, daqk_acc);
                    dl_acc = dev::mmac_bf16(
                        dev::load_lds_bf16x4(lds.main_buf.pv.dvt_p[rh * 16 + r_vp], vt * 16 + g_vp * 4),
                        b_vn, dl_acc);
                    if ((vt & 1) == 1) prim::wait_lgkmcnt<0>();
                }
                prim::wait_lgkmcnt<0>();
            }
            __syncthreads();

#pragma unroll 1
            for (int base = 0; base < 128 * 64; base += 256) {
                const int idx = base + t_vp;
                lds.main_buf.h_k[idx >> 6][idx & 63] = tape_dh[idx];
                prim::wait_lgkmcnt<0>();
            }
            __syncthreads();

#pragma unroll 1
            for (int sh = 0; sh < 2; ++sh) {
                if (ts_vp < 4) {
                    const int sc0 = ts_vp * 8;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        lds.sq_bf16[tr_vp][sc0 + e] = tape_vn[tr_vp * 64 + sh * 32 + sc0 + e];
                    }
                }
                __syncthreads();
#pragma unroll
                for (int kw = 0; kw < kKTilesPerWave; ++kw) {
                    const int kt_own = w_vp * kKTilesPerWave + kw;
#pragma unroll
                    for (int mh = 0; mh < 2; ++mh) {
                        prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                        for (int vt = 0; vt < 2; ++vt) {
                            acc = dev::mmac_bf16(
                                dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r_vp], vt * 16 + g_vp * 4),
                                dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r_vp], (sh * 2 + vt) * 16 + g_vp * 4),
                                acc);
                        }
                        prim::wait_lgkmcnt<0>();
                        acc = dev::mmac_to_contig(acc, r_vp, g_vp);
                        prim::wait_lgkmcnt<0>();
#pragma unroll
                        for (int i = 0; i < 4; ++i) dkd_acc[mh][kw][i] = fmaf(acc[i], vp_isc, dkd_acc[mh][kw][i]);
                    }
                }
                __syncthreads();
            }

            {
                const bool vf_loc = (p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
                const int v_wave0 = v_base + w_vp * 16;
#pragma unroll 1
                for (int kt = 0; kt < kKTiles; ++kt) {
                    const int k_idx = kt * 16 + r_vp;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int v_loc = w_vp * 16 + dev::mmac_raw_col16(g_vp, i);
                        const int v_idx = v_wave0 + dev::mmac_raw_col16(g_vp, i);
                        const std::int64_t off = vf_loc
                            ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                            : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                        lds.main_buf.h_k[k_idx][v_loc] = hc_base[off];
                    }
                    prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();

#pragma unroll 1
            for (int sh = 0; sh < 2; ++sh) {
                if (ts_vp < 4) {
                    const int sc0 = ts_vp * 8;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        std::uint16_t do_b = 0u;
                        if (tr_vp < valid_rows) {
                            do_b = dev::gptr_const<std::uint16_t>(p->dout_ptr)[
                                ((tok0 + tr_vp) * static_cast<std::int64_t>(nvh) + hv) * 128 + v_base + sh * 32 + sc0 + e];
                        }
                        lds.sq_bf16[tr_vp][sc0 + e] = do_b;
                    }
                }
                __syncthreads();
#pragma unroll
                for (int kw = 0; kw < kKTilesPerWave; ++kw) {
                    const int kt_own = w_vp * kKTilesPerWave + kw;
#pragma unroll
                    for (int mh = 0; mh < 2; ++mh) {
                        prim::vec4_fp32 aq{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                        for (int vt = 0; vt < 2; ++vt) {
                            aq = dev::mmac_bf16(
                                dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r_vp], vt * 16 + g_vp * 4),
                                dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r_vp], (sh * 2 + vt) * 16 + g_vp * 4),
                                aq);
                        }
                        prim::wait_lgkmcnt<0>();
                        aq = dev::mmac_to_contig(aq, r_vp, g_vp);
                        prim::wait_lgkmcnt<0>();
#pragma unroll
                        for (int i = 0; i < 4; ++i) dqg_acc[mh][kw][i] += aq[i];
                    }
                }
                __syncthreads();

                if (ts_vp < 4) {
                    const int sc0 = ts_vp * 8;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        lds.sq_bf16[tr_vp][sc0 + e] = tape_dvt[tr_vp * 64 + sh * 32 + sc0 + e];
                    }
                }
                __syncthreads();
#pragma unroll
                for (int kw = 0; kw < kKTilesPerWave; ++kw) {
                    const int kt_own = w_vp * kKTilesPerWave + kw;
#pragma unroll
                    for (int mh = 0; mh < 2; ++mh) {
                        prim::vec4_fp32 ak{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                        for (int vt = 0; vt < 2; ++vt) {
                            ak = dev::mmac_bf16(
                                dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r_vp], vt * 16 + g_vp * 4),
                                dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r_vp], (sh * 2 + vt) * 16 + g_vp * 4),
                                ak);
                        }
                        prim::wait_lgkmcnt<0>();
                        ak = dev::mmac_to_contig(ak, r_vp, g_vp);
                        prim::wait_lgkmcnt<0>();
#pragma unroll
                        for (int i = 0; i < 4; ++i) dkg_acc[mh][kw][i] -= ak[i];
                    }
                }
                __syncthreads();
            }
        }

        // Spill-free staging: spill dqg_acc, dkg_acc, dkd_acc into dead tape_slot[0..49152) so 48 VGPRs die here!
        const int t_st = dev::no_licm(tid);
        const int w_st = prim::readfirstlane(t_st >> 6);
        const int r_st = t_st & 15;
        const int g_st = (t_st >> 4) & 3;
#pragma unroll
        for (int kw = 0; kw < kKTilesPerWave; ++kw) {
            const int kc0 = (w_st * kKTilesPerWave + kw) * 16 + g_st * 4;
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                const int row_i = mh * 16 + r_st;
                const bool ok_r = (row_i < valid_rows);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx = row_i * 128 + kc0 + i;
                    t_buf0[idx] = ok_r ? dqg_acc[mh][kw][i] : 0.0F;
                    t_buf1[idx] = ok_r ? dkg_acc[mh][kw][i] : 0.0F;
                    t_buf2[idx] = ok_r ? dkd_acc[mh][kw][i] : 0.0F;
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
        }
        __syncthreads();
    }

    tid_nl = dev::no_licm(tid);
    wave = prim::readfirstlane(tid_nl >> 6);
    lane = tid_nl & 63;
    r = lane & 15;
    g = lane >> 4;
    thr_row = tid_nl >> 3;
    thr_sub = tid_nl & 7;
    thr_c0 = thr_sub * 16;

    daqk_acc = dev::mmac_to_contig(daqk_acc, r, g);
    prim::wait_lgkmcnt<0>();
    dl_acc = dev::mmac_to_contig(dl_acc, r, g);
    prim::wait_lgkmcnt<0>();
    if (wave < 3) {
        const int rh = (wave == 1 || wave == 2) ? 1 : 0;
        const int ch = (wave == 2) ? 1 : 0;
        const int row_i = rh * 16 + r;
        const int col_j0 = ch * 16 + g * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col_j = col_j0 + i;
            const bool ok_a = (row_i < valid_rows) && (col_j <= row_i);
            daqk_acc[i] = ok_a ? daqk_acc[i] : 0.0F;
            dl_acc[i] = (ok_a && col_j < row_i) ? (-dl_acc[i]) : 0.0F;
        }
    } else {
        daqk_acc = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
        dl_acc = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
    }

    // Step 2: Load Q, K, beta, g_l2 -> cumsum + midpoint/cold dq_hat, dk_tilde, dk_pair!
    if (tid_nl == 0) lds.cold_flag = 0;
    float q_my[16], k_my[16], kt_my[16], gcum_my[16];
    float s_frob = 0.0F;
    float alpha_frob = 1.0F;
    bool safe_active = false;
    {
        const std::uint32_t fl = p->flags;
        const bool fuse_sig = (fl & HCU_LA_FLAG_FUSE_BETA_SIGMOID) != 0u;
        const bool allow_neg = (fl & HCU_LA_FLAG_ALLOW_NEG_EIGVAL) != 0u;
        float q_sq = 0.0F, k_sq = 0.0F;
        if (thr_row < valid_rows) {
            const std::int64_t qk_off =
                ((tok0 + thr_row) * static_cast<std::int64_t>(p->nqh) + hq) * 128 + thr_c0;
            const auto* qp = dev::gptr_const<std::uint16_t>(p->q_ptr) + qk_off;
            const auto* kp = dev::gptr_const<std::uint16_t>(p->k_ptr) + qk_off;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float qf = prim::bf16_to_f32(qp[e]);
                const float kf = prim::bf16_to_f32(kp[e]);
                q_my[e] = qf;
                k_my[e] = kf;
                q_sq = fmaf(qf, qf, q_sq);
                k_sq = fmaf(kf, kf, k_sq);
            }
        } else {
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                q_my[e] = 0.0F;
                k_my[e] = 0.0F;
            }
        }
        float qr = (thr_row < valid_rows) ? 1.0F : 0.0F;
        float kr = (thr_row < valid_rows) ? 1.0F : 0.0F;
        if ((fl & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) {
            q_sq += prim::dpp_quad_swap_1_f32(q_sq);
            q_sq += prim::dpp_quad_swap_2_f32(q_sq);
            q_sq += prim::shfl_swap_f32<4>(q_sq);
            prim::wait_lgkmcnt<0>();
            k_sq += prim::dpp_quad_swap_1_f32(k_sq);
            k_sq += prim::dpp_quad_swap_2_f32(k_sq);
            k_sq += prim::shfl_swap_f32<4>(k_sq);
            prim::wait_lgkmcnt<0>();
            if (thr_row < valid_rows) {
                qr = dev::rsqrt_exact(q_sq + p->l2norm_eps);
                kr = dev::rsqrt_exact(k_sq + p->l2norm_eps);
            }
        }
        const void* bsrc = ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u && p->raw_b_ptr != nullptr)
            ? p->raw_b_ptr
            : p->beta_ptr;
        const bool b_bf16 = ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) && (p->gating_fp32 == 0);
        if (thr_row < valid_rows) {
            const std::int64_t boff =
                ((tok0 + thr_row) * static_cast<std::int64_t>(nvh) + hv) * 128 + thr_c0;
#pragma unroll 1
            for (int e = 0; e < 16; ++e) {
                float bv = b_bf16
                    ? prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(bsrc)[boff + e])
                    : dev::gptr_const<float>(bsrc)[boff + e];
                if (fuse_sig) bv = dev::sigmoid_f32(bv);
                if (allow_neg) bv *= 2.0F;
                lds.main_buf.g_f32[thr_row][thr_c0 + e] = bv;
                prim::wait_lgkmcnt<0>();
            }
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                q_my[e] *= qr;
                k_my[e] *= kr;
                const float bv = lds.main_buf.g_f32[thr_row][thr_c0 + e];
                if ((e & 7) == 7) prim::wait_lgkmcnt<0>();
                kt_my[e] = bv * k_my[e];
                s_frob = fmaf(bv, k_my[e] * k_my[e], s_frob);
            }
            prim::wait_lgkmcnt<0>();
#pragma unroll 1
            for (int e = 0; e < 16; ++e) {
                float gl2 = 0.0F, dgm = 1.0F;
                eval_gdn2_g_and_grad(p, tok0 + thr_row, hv, thr_c0 + e, neg_exp_a, gl2, dgm);
                lds.main_buf.g_f32[thr_row][thr_c0 + e] = gl2;
                prim::wait_lgkmcnt<0>();
            }
        } else {
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                q_my[e] = 0.0F;
                k_my[e] = 0.0F;
                kt_my[e] = 0.0F;
                lds.main_buf.g_f32[thr_row][thr_c0 + e] = 0.0F;
                if (e == 7) prim::wait_lgkmcnt<0>();
            }
        }
        if ((fl & HCU_LA_FLAG_SAFE_GATE) != 0u) {
            s_frob += prim::dpp_quad_swap_1_f32(s_frob);
            s_frob += prim::dpp_quad_swap_2_f32(s_frob);
            s_frob += prim::shfl_swap_f32<4>(s_frob);
            prim::wait_lgkmcnt<0>();
            const float tau_frob = allow_neg ? 2.0F : 1.0F;
            if (thr_row < valid_rows && s_frob > tau_frob) {
                safe_active = true;
                alpha_frob = tau_frob * dev::rcp_exact(s_frob);
#pragma unroll
                for (int e = 0; e < 16; ++e) kt_my[e] *= alpha_frob;
            }
        }
    }
    __syncthreads();

    if (tid_nl < 128) {
        const int mid_row = (valid_rows - 1) >> 1;
        float acc = 0.0F;
        float g0 = 0.0F;
        for (int m = 0; m < valid_rows; ++m) {
            acc += lds.main_buf.g_f32[m][tid_nl];
            if (m == 0) g0 = acc;
            lds.main_buf.g_f32[m][tid_nl] = acc;
            if (m == mid_row) lds.g_mid[tid_nl] = acc;
        }
        prim::wait_lgkmcnt<0>();
        for (int m = valid_rows; m < 32; ++m) {
            lds.main_buf.g_f32[m][tid_nl] = 0.0F;
            prim::wait_lgkmcnt<0>();
        }
        lds.g_last[tid_nl] = acc;
        if (fabsf(acc) > 14.0F || fabsf(g0 - acc) > 14.0F) lds.cold_flag = 1;
    }
    __syncthreads();

#pragma unroll
    for (int e = 0; e < 16; ++e) {
        gcum_my[e] = lds.main_buf.g_f32[thr_row][thr_c0 + e];
        if (e == 7) prim::wait_lgkmcnt<0>();
    }
    prim::wait_lgkmcnt<0>();
    const bool is_cold = prim::readfirstlane(lds.cold_flag) != 0;
    // Stash exact dk_dec = exp2(g_last - g_cum) * dkd_v into CTA-owned p->dg_ptr BEFORE Step 2 overwrites t_buf2!
    // Keeps dk_intra strictly separated from dk_dec so dG prefix+suffix has ZERO O(1) self-term cancellation!
    if (thr_row < valid_rows) {
        auto* dg_tmp = dev::gptr_mut<float>(p->dg_ptr) +
            ((tok0 + thr_row) * static_cast<std::int64_t>(nvh) + hv) * 128 + thr_c0;
#pragma unroll 1
        for (int e = 0; e < 16; ++e) {
            const int d = thr_c0 + e;
            const float gt = dev::hw_exp2(lds.g_last[d] - gcum_my[e]);
            dg_tmp[e] = gt * t_buf2[thr_row * 128 + d];
            prim::wait_lgkmcnt<0>();
        }
    }
    __syncthreads();

    if (!is_cold) {
        prim::vec4_fp32 dq_hat[2][kKTilesPerWave];
        prim::vec4_fp32 dk_tilde[2][kKTilesPerWave];
        prim::vec4_fp32 dk_pair[2][kKTilesPerWave];
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
            for (int kw = 0; kw < kKTilesPerWave; ++kw) {
                dq_hat[mh][kw] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
                dk_tilde[mh][kw] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
                dk_pair[mh][kw] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
            }
        }

#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const float gm = lds.g_mid[thr_c0 + e];
            const float kn = (thr_row < valid_rows) ? (k_my[e] * dev::hw_exp2(gm - gcum_my[e])) : 0.0F;
            lds.main_buf.h_k[thr_c0 + e][thr_row] = prim::f32_to_bf16_fast(kn);
            if ((e & 3) == 3) prim::wait_lgkmcnt<0>();
        }
        {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave >= 2) ? 1 : 0;
            dev::store_lds_bf16x4(lds.sq_bf16[rh * 16 + r], ch * 16 + g * 4, dev::pack_bf16x4(daqk_acc));
        }
        __syncthreads();

#pragma unroll
        for (int kw = 0; kw < kKTilesPerWave; ++kw) {
            const int kt_own = wave * kKTilesPerWave + kw;
            const prim::vec4_bf16 bk0 = dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], 0 + g * 4);
            const prim::vec4_bf16 bk1 = dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], 16 + g * 4);
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 0 + g * 4), bk0, acc);
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 16 + g * 4), bk1, acc);
                prim::wait_lgkmcnt<0>();
                dq_hat[mh][kw] = dev::mmac_to_contig(acc, r, g);
                prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave >= 2) ? 1 : 0;
            dev::store_lds_bf16x4(lds.sq_bf16[rh * 16 + r], ch * 16 + g * 4, dev::pack_bf16x4(dl_acc));
        }
        __syncthreads();

#pragma unroll
        for (int kw = 0; kw < kKTilesPerWave; ++kw) {
            const int kt_own = wave * kKTilesPerWave + kw;
            const prim::vec4_bf16 bk0 = dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], 0 + g * 4);
            const prim::vec4_bf16 bk1 = dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], 16 + g * 4);
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 0 + g * 4), bk0, acc);
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 16 + g * 4), bk1, acc);
                prim::wait_lgkmcnt<0>();
                dk_tilde[mh][kw] = dev::mmac_to_contig(acc, r, g);
                prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        for (int idx = tid_nl; idx < 32 * 36; idx += 256) (&lds.sq_bf16[0][0])[idx] = 0u;
        prim::wait_lgkmcnt<0>();
        {
            const float sc_loc = p->scale;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float gm = lds.g_mid[thr_c0 + e];
                const float pp = (thr_row < valid_rows) ? dev::hw_exp2(gcum_my[e] - gm) : 0.0F;
                lds.main_buf.h_k[thr_c0 + e][thr_row] = prim::f32_to_bf16_fast(sc_loc * q_my[e] * pp);
                lds.main_buf.h_k[thr_c0 + e][32 + thr_row] = prim::f32_to_bf16_fast(kt_my[e] * pp);
                if ((e & 1) == 1) prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();
        if (wave < 3) {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave == 2) ? 1 : 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.sq_bf16[ch * 16 + g * 4 + i][rh * 16 + r] = prim::f32_to_bf16_fast(daqk_acc[i]);
            }
        }
        __syncthreads();

#pragma unroll
        for (int kw = 0; kw < kKTilesPerWave; ++kw) {
            const int kt_own = wave * kKTilesPerWave + kw;
            const prim::vec4_bf16 bq0 = dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], 0 + g * 4);
            const prim::vec4_bf16 bq1 = dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], 16 + g * 4);
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 0 + g * 4), bq0, acc);
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 16 + g * 4), bq1, acc);
                prim::wait_lgkmcnt<0>();
                dk_pair[mh][kw] = dev::mmac_to_contig(acc, r, g);
                prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        for (int idx = tid_nl; idx < 32 * 36; idx += 256) (&lds.sq_bf16[0][0])[idx] = 0u;
        __syncthreads();
        if (wave < 3) {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave == 2) ? 1 : 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.sq_bf16[ch * 16 + g * 4 + i][rh * 16 + r] = prim::f32_to_bf16_fast(dl_acc[i]);
            }
        }
        __syncthreads();

#pragma unroll
        for (int kw = 0; kw < kKTilesPerWave; ++kw) {
            const int kt_own = wave * kKTilesPerWave + kw;
            const prim::vec4_bf16 bkt0 = dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], 32 + g * 4);
            const prim::vec4_bf16 bkt1 = dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], 48 + g * 4);
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 0 + g * 4), bkt0, acc);
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], 16 + g * 4), bkt1, acc);
                prim::wait_lgkmcnt<0>();
                acc = dev::mmac_to_contig(acc, r, g);
                prim::wait_lgkmcnt<0>();
#pragma unroll
                for (int i = 0; i < 4; ++i) dk_pair[mh][kw][i] += acc[i];
            }
        }
        __syncthreads();

#pragma unroll
        for (int e = 0; e < 16; ++e) {
            lds.main_buf.g_f32[thr_row][thr_c0 + e] = gcum_my[e];
            if (e == 7) prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        const float sc_loc = p->scale;
#pragma unroll
        for (int kw = 0; kw < kKTilesPerWave; ++kw) {
            const int kt_own = wave * kKTilesPerWave + kw;
            const int kc0 = kt_own * 16 + g * 4;
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                const int row_i = mh * 16 + r;
                if (row_i < valid_rows) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int d = kc0 + i;
                        const int idx = row_i * 128 + d;
                        const float gc = lds.main_buf.g_f32[row_i][d];
                        const float gm = lds.g_mid[d];
                        const float gi = dev::hw_exp2(gc);
                        const float p_pos = dev::hw_exp2(gc - gm);
                        const float p_neg = dev::hw_exp2(gm - gc);
                        const float dqg_v = t_buf0[idx];
                        const float dkg_v = t_buf1[idx];
                        t_buf0[idx] = sc_loc * fmaf(gi, dqg_v, p_pos * dq_hat[mh][kw][i]);
                        // Store dk_intra ONLY in t_buf1 (dk_dec is stashed in p->dg_ptr for cancellation-free dG!)
                        t_buf1[idx] = p_neg * dk_pair[mh][kw][i];
                        t_buf2[idx] = fmaf(gi, dkg_v, p_pos * dk_tilde[mh][kw][i]);
                    }
                    prim::wait_lgkmcnt<0>();
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                }
            }
        }
        __syncthreads();
    } else {
        const float sc_loc = p->scale;
        const int rh = (wave == 1 || wave == 2) ? 1 : 0;
        const int ch = (wave >= 2) ? 1 : 0;
        // Keep daqk_acc/dl_acc in disjoint g_f32 cols [0..31] (never alias l_f32 with g_f32[tr_cs][64..111]!)
        {
            const int row_i = rh * 16 + r;
            const int col_j0 = ch * 16 + g * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) lds.main_buf.g_f32[row_i][col_j0 + i] = daqk_acc[i];
        }
        __syncthreads();
#pragma unroll 1
        for (int cs = 0; cs < 8; ++cs) {
            const int t_cs = dev::no_licm(tid);
            if ((t_cs & 7) == cs) {
                const int tr_cs = t_cs >> 3;
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    lds.main_buf.g_f32[tr_cs][64 + e] = sc_loc * q_my[e];
                    lds.main_buf.g_f32[tr_cs][80 + e] = k_my[e];
                    lds.main_buf.g_f32[tr_cs][96 + e] = gcum_my[e];
                    if ((e & 1) == 1) prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();
            if (wave == (cs >> 1)) {
                const int e0 = g * 4;
#pragma unroll 1
                for (int mh = 0; mh < 2; ++mh) {
                    const int row_i = mh * 16 + r;
                    if (row_i < valid_rows) {
#pragma unroll 1
                        for (int i = 0; i < 4; ++i) {
                            const int e = e0 + i;
                            const int d = cs * 16 + e;
                            const int idx = row_i * 128 + d;
                            const float gci = lds.main_buf.g_f32[row_i][96 + e];
                            float sq_q = 0.0F, sq_k = 0.0F;
#pragma unroll 1
                            for (int j = 0; j <= row_i; ++j) {
                                const float dec = dev::hw_exp2(gci - lds.main_buf.g_f32[j][96 + e]);
                                sq_q = fmaf(lds.main_buf.g_f32[row_i][j] * lds.main_buf.g_f32[j][80 + e], dec, sq_q);
                                prim::wait_lgkmcnt<0>();
                            }
#pragma unroll 1
                            for (int ii = row_i; ii < valid_rows; ++ii) {
                                const float dec = dev::hw_exp2(lds.main_buf.g_f32[ii][96 + e] - gci);
                                sq_k = fmaf(lds.main_buf.g_f32[ii][row_i] * lds.main_buf.g_f32[ii][64 + e], dec, sq_k);
                                prim::wait_lgkmcnt<0>();
                            }
                            const float dqg_v = t_buf0[idx];
                            t_buf0[idx] = sc_loc * fmaf(dev::hw_exp2(gci), dqg_v, sq_q);
                            // Store sq_k (intra-chunk part ONLY; dk_dec is stashed in p->dg_ptr!)
                            t_buf2[idx] = sq_k;
                            prim::wait_lgkmcnt<0>();
                        }
                    }
                }
            }
            __syncthreads();
        }
        {
            const int row_i = rh * 16 + r;
            const int col_j0 = ch * 16 + g * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) lds.main_buf.g_f32[row_i][col_j0 + i] = dl_acc[i];
        }
        __syncthreads();
#pragma unroll 1
        for (int cs = 0; cs < 8; ++cs) {
            const int t_cs = dev::no_licm(tid);
            if ((t_cs & 7) == cs) {
                const int tr_cs = t_cs >> 3;
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    lds.main_buf.g_f32[tr_cs][64 + e] = k_my[e];
                    lds.main_buf.g_f32[tr_cs][80 + e] = kt_my[e];
                    lds.main_buf.g_f32[tr_cs][96 + e] = gcum_my[e];
                    if ((e & 1) == 1) prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();
            if (wave == (cs >> 1)) {
                const int e0 = g * 4;
#pragma unroll 1
                for (int mh = 0; mh < 2; ++mh) {
                    const int row_i = mh * 16 + r;
                    if (row_i < valid_rows) {
#pragma unroll 1
                        for (int i = 0; i < 4; ++i) {
                            const int e = e0 + i;
                            const int d = cs * 16 + e;
                            const int idx = row_i * 128 + d;
                            const float gci = lds.main_buf.g_f32[row_i][96 + e];
                            float skt = 0.0F, skp = 0.0F;
#pragma unroll 1
                            for (int j = 0; j < row_i; ++j) {
                                const float dec = dev::hw_exp2(gci - lds.main_buf.g_f32[j][96 + e]);
                                skt = fmaf(lds.main_buf.g_f32[row_i][j] * lds.main_buf.g_f32[j][64 + e], dec, skt);
                                prim::wait_lgkmcnt<0>();
                            }
#pragma unroll 1
                            for (int ii = row_i + 1; ii < valid_rows; ++ii) {
                                const float dec = dev::hw_exp2(lds.main_buf.g_f32[ii][96 + e] - gci);
                                skp = fmaf(lds.main_buf.g_f32[ii][row_i] * lds.main_buf.g_f32[ii][80 + e], dec, skp);
                                prim::wait_lgkmcnt<0>();
                            }
                            const float dkg_v = t_buf1[idx];
                            const float dkp_prev = t_buf2[idx];
                            t_buf1[idx] = dkp_prev + skp;
                            t_buf2[idx] = fmaf(dev::hw_exp2(gci), dkg_v, skt);
                            prim::wait_lgkmcnt<0>();
                        }
                    }
                }
            }
            __syncthreads();
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
    }

    // Step 3: Finalize FP32 dq_hv + dk_hv in tape[0..32768), exact kkt_frob SAFE_GATE VJP -> dBeta, & reverse-suffix dG!
    const auto* tape_phi0 = reinterpret_cast<const __attribute__((address_space(1))) float*>(tape_slot + kTapePhiOff);
    const auto* tape_phi1 = reinterpret_cast<const __attribute__((address_space(1))) float*>(tape_slot + kTapePhiOff + 512u);

    {
        float dkt_my[16];
        float dot_bt = 0.0F;
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            dkt_my[e] = (thr_row < valid_rows) ? t_buf2[thr_row * 128 + thr_c0 + e] : 0.0F;
            dot_bt = fmaf(kt_my[e], dkt_my[e], dot_bt);
        }
        float gamma_s = 0.0F;
        if (safe_active) {
            dot_bt += prim::dpp_quad_swap_1_f32(dot_bt);
            dot_bt += prim::dpp_quad_swap_2_f32(dot_bt);
            dot_bt += prim::shfl_swap_f32<4>(dot_bt);
            prim::wait_lgkmcnt<0>();
            gamma_s = -dot_bt * dev::rcp_exact(s_frob);
        }
        if (thr_row < valid_rows) {
            const std::uint32_t fl = p->flags;
            const bool fuse_sig = (fl & HCU_LA_FLAG_FUSE_BETA_SIGMOID) != 0u;
            const bool allow_neg = (fl & HCU_LA_FLAG_ALLOW_NEG_EIGVAL) != 0u;
            const void* bsrc = ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u && p->raw_b_ptr != nullptr)
                ? p->raw_b_ptr
                : p->beta_ptr;
            const bool b_bf16 = ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) && (p->gating_fp32 == 0);
            const std::int64_t boff =
                ((tok0 + thr_row) * static_cast<std::int64_t>(nvh) + hv) * 128 + thr_c0;
            auto* db_out = dev::gptr_mut<float>(p->dbeta_ptr) + boff;
#pragma unroll 1
            for (int e = 0; e < 16; ++e) {
                float bv = b_bf16
                    ? prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(bsrc)[boff + e])
                    : dev::gptr_const<float>(bsrc)[boff + e];
                if (fuse_sig) bv = dev::sigmoid_f32(bv);
                if (allow_neg) bv *= 2.0F;
                lds.main_buf.g_f32[thr_row][thr_c0 + e] = bv;
                prim::wait_lgkmcnt<0>();
            }
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const int d = thr_c0 + e;
                const float bv = lds.main_buf.g_f32[thr_row][d];
                prim::wait_lgkmcnt<0>();
                const float bm = fuse_sig
                    ? (allow_neg ? (bv * (1.0F - 0.5F * bv)) : (bv * (1.0F - bv)))
                    : (allow_neg ? 2.0F : 1.0F);
                const float db_tilde = k_my[e] * dkt_my[e];
                const float b_tilde = alpha_frob * bv;
                const float db_eff = safe_active
                    ? fmaf(gamma_s, k_my[e] * k_my[e], alpha_frob * db_tilde)
                    : db_tilde;
                const float dk_safe = safe_active ? (2.0F * gamma_s * bv * k_my[e]) : 0.0F;
                db_out[e] = db_eff * bm;

                const int idx = thr_row * 128 + d;
                const float dq_v = t_buf0[idx];
                const float dkp_intra = t_buf1[idx];
                auto* dg_tmp = dev::gptr_mut<float>(p->dg_ptr) + boff;
                const float dk_dec = dg_tmp[e];
                // Full dK combines dk_intra + dk_dec + b_tilde * dkt + dk_safe
                t_buf1[idx] = dkp_intra + dk_dec + b_tilde * dkt_my[e] + dk_safe;

                // Cancellation-free dG: suffix accumulates intra + H_before terms; prefix accumulates k * dk_dec!
                float dg_suf = fmaf(q_my[e], dq_v, kt_my[e] * dkt_my[e]);
                dg_suf = fmaf(-k_my[e], dkp_intra, dg_suf);
                lds.main_buf.g_f32[thr_row][d] = dg_suf;
                dg_tmp[e] = k_my[e] * dk_dec;
                if (e == 7) prim::wait_lgkmcnt<0>();
            }
        }
    }
    __syncthreads();

    if (tid_nl < 128) {
        float suf = 0.0F;
        for (int m = valid_rows - 1; m >= 0; --m) {
            suf += lds.main_buf.g_f32[m][tid_nl];
            lds.main_buf.g_f32[m][tid_nl] = suf;
        }
        float pref = tape_phi0[tid_nl] + tape_phi1[tid_nl];
        for (int m = 0; m < valid_rows; ++m) {
            const float k_dkd = dev::gptr_const<float>(p->dg_ptr)[
                ((tok0 + m) * static_cast<std::int64_t>(nvh) + hv) * 128 + tid_nl];
            lds.main_buf.g_f32[m][tid_nl] += pref;
            pref += k_dkd;
        }
    }
    __syncthreads();

    if (thr_row < valid_rows) {
        auto* dg_out = dev::gptr_mut<float>(p->dg_ptr) +
            ((tok0 + thr_row) * static_cast<std::int64_t>(nvh) + hv) * 128 + thr_c0;
#pragma unroll 1
        for (int e = 0; e < 16; ++e) {
            float gl2 = 0.0F, dgm = 1.0F;
            eval_gdn2_g_and_grad(p, tok0 + thr_row, hv, thr_c0 + e, neg_exp_a, gl2, dgm);
            dg_out[e] = lds.main_buf.g_f32[thr_row][thr_c0 + e] * dgm;
            prim::wait_lgkmcnt<0>();
        }
    }
#else
    (void)args_in;
#endif
}

// ============================================================================
// Stage 3: 0-LDS Chunk-Parallel GQA Reduction + Optional USE_QK_L2NORM VJP
// Grid: (Hq, total_chunks), Block: 64 (1 wave64, 2 channels/lane -> 0 B LDS!)
// ============================================================================
__global__ __launch_bounds__(64, 8)
void gdn2_bwd_epilogue_qk_kernel(Gdn2BwdArgs p) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    const int hq = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int chunk_id = prim::readfirstlane(static_cast<int>(blockIdx.y));
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const int d0 = lane * 2;
    const int d1 = d0 + 1;

    std::int64_t tok0 = 0;
    int valid_rows = 0, seq = 0, lc = 0, seq_chunks = 0;
    if (!dev::locate_chunk(
            p.is_varlen, kChunkSize, p.per_seq_tokens, p.num_sequences, p.total_chunks,
            p.d_cu_seqlens, p.d_chunk_offsets, chunk_id,
            tok0, valid_rows, seq, lc, seq_chunks)) {
        return;
    }

    const bool do_l2norm = (p.flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u;
    const auto* qp = dev::gptr_const<std::uint16_t>(dev::keep_in_vgpr(p.q_ptr));
    const auto* kp = dev::gptr_const<std::uint16_t>(dev::keep_in_vgpr(p.k_ptr));
    const auto* tape_base = dev::gptr_const<std::uint8_t>(dev::keep_in_vgpr(p.tape_ptr));

#pragma unroll 1
    for (int row = 0; row < valid_rows; ++row) {
        float dq0 = 0.0F, dq1 = 0.0F, dk0 = 0.0F, dk1 = 0.0F;
#pragma unroll 1
        for (int gi = 0; gi < p.gva; ++gi) {
            const int hv = hq * p.gva + gi;
            const auto* slot = tape_base +
                (static_cast<std::size_t>(chunk_id) * static_cast<std::size_t>(p.nvh) + hv) * kGdn2TapeStrideBytes;
            const auto* tdq = reinterpret_cast<const __attribute__((address_space(1))) float*>(slot);
            const auto* tdk = reinterpret_cast<const __attribute__((address_space(1))) float*>(slot + 16384u);
            dq0 += tdq[row * 128 + d0];
            dq1 += tdq[row * 128 + d1];
            dk0 += tdk[row * 128 + d0];
            dk1 += tdk[row * 128 + d1];
        }

        const std::int64_t qk_off =
            ((tok0 + row) * static_cast<std::int64_t>(p.nqh) + hq) * 128;
        if (do_l2norm) {
            const float q0 = prim::bf16_to_f32(qp[qk_off + d0]);
            const float q1 = prim::bf16_to_f32(qp[qk_off + d1]);
            const float k0 = prim::bf16_to_f32(kp[qk_off + d0]);
            const float k1 = prim::bf16_to_f32(kp[qk_off + d1]);
            const float qr = dev::rsqrt_exact(prim::warp_sum_64(fmaf(q0, q0, q1 * q1)) + p.l2norm_eps);
            const float kr = dev::rsqrt_exact(prim::warp_sum_64(fmaf(k0, k0, k1 * k1)) + p.l2norm_eps);
            const float qh0 = q0 * qr, qh1 = q1 * qr;
            const float kh0 = k0 * kr, kh1 = k1 * kr;
            const float qdot = prim::warp_sum_64(fmaf(dq0, qh0, dq1 * qh1));
            const float kdot = prim::warp_sum_64(fmaf(dk0, kh0, dk1 * kh1));
            dq0 = qr * fmaf(-qdot, qh0, dq0);
            dq1 = qr * fmaf(-qdot, qh1, dq1);
            dk0 = kr * fmaf(-kdot, kh0, dk0);
            dk1 = kr * fmaf(-kdot, kh1, dk1);
        }

        if (p.dqkv_is_fp32 != 0) {
            auto* dqo = dev::gptr_mut<float>(dev::keep_in_vgpr(p.dq_ptr)) + qk_off;
            auto* dko = dev::gptr_mut<float>(dev::keep_in_vgpr(p.dk_ptr)) + qk_off;
            dqo[d0] = dq0; dqo[d1] = dq1;
            dko[d0] = dk0; dko[d1] = dk1;
        } else {
            auto* dqo = dev::gptr_mut<std::uint16_t>(dev::keep_in_vgpr(p.dq_ptr)) + qk_off;
            auto* dko = dev::gptr_mut<std::uint16_t>(dev::keep_in_vgpr(p.dk_ptr)) + qk_off;
            dqo[d0] = prim::f32_to_bf16_fast(dq0);
            dqo[d1] = prim::f32_to_bf16_fast(dq1);
            dko[d0] = prim::f32_to_bf16_fast(dk0);
            dko[d1] = prim::f32_to_bf16_fast(dk1);
        }
    }
#else
    (void)p;
#endif
}

}  // namespace

std::size_t gdn2_bwd_workspace_bytes(const HcuLaBwdParams* p) noexcept {
    return plan_gdn2_bwd_workspace(p).total_bytes;
}

HcuLaStatus launch_gdn2_bwd(const HcuLaBwdParams* p, hipStream_t stream) {
    if (p == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const HcuLaTopology& t = p->topo;
    if (t.num_tokens == 0 || t.num_sequences == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
    if (t.head_dim_k != 128 || t.head_dim_v != 128 || t.householder_steps != 1 ||
        p->write_w_ptr == nullptr || p->dw_ptr == nullptr) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }

    const Gdn2BwdWorkspace ws = plan_gdn2_bwd_workspace(p);
    if (ws.total_bytes > 0 && (p->workspace_ptr == nullptr || p->workspace_bytes < ws.total_bytes)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    auto* ws_base = static_cast<std::uint8_t*>(p->workspace_ptr);

    Gdn2BwdArgs args{};
    args.q_ptr = p->q_ptr;
    args.k_ptr = p->k_ptr;
    args.v_ptr = p->v_ptr;
    args.g_ptr = p->decay_g_ptr;
    args.beta_ptr = p->beta_ptr;
    args.write_w_ptr = static_cast<const float*>(p->write_w_ptr);
    args.dout_ptr = p->dout_ptr;
    args.init_state_ptr = p->initial_state_ptr;
    args.dht_ptr = p->dht_ptr;
    args.a_log_ptr = p->fusion.a_log_ptr;
    args.dt_bias_ptr = p->fusion.dt_bias_ptr;
    args.raw_a_ptr = p->fusion.raw_a_ptr;
    args.raw_b_ptr = p->fusion.raw_b_ptr;
    args.d_cu_seqlens = t.d_cu_seqlens;
    args.d_chunk_offsets = t.d_chunk_offsets;

    args.tape_ptr = ws_base + ws.tape_off;
    args.h_ckpt_ptr = (p->ckpt_mode == HCU_LA_CKPT_FULL_WITH_H)
        ? const_cast<void*>(p->saved_h_ptr)
        : static_cast<void*>(ws_base + ws.h_ckpt_off);

    args.dq_ptr = p->dq_ptr;
    args.dk_ptr = p->dk_ptr;
    args.dv_ptr = p->dv_ptr;
    args.dg_ptr = p->dg_ptr;
    args.dbeta_ptr = p->dbeta_ptr;
    args.dw_ptr = p->dw_ptr;
    args.dh0_ptr = p->dh0_ptr;

    args.per_seq_tokens = (t.is_varlen == 0 && t.batch_size > 0) ? (t.num_tokens / t.batch_size) : 0;
    args.num_sequences = t.num_sequences;
    args.total_chunks = cprim::derive_chunks(t, kChunkSize);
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

    const dim3 g_panel(2u, static_cast<unsigned>(t.num_sequences * t.num_value_heads));
    if (p->ckpt_mode != HCU_LA_CKPT_FULL_WITH_H) {
        hipLaunchKernelGGL(gdn2_bwd_fwd_h_kernel, g_panel, dim3(256u), 0, stream, args);
    }
    hipLaunchKernelGGL(gdn2_bwd_rev_dh_scan_kernel, g_panel, dim3(256u), 0, stream, args);

    const dim3 g_chunk(static_cast<unsigned>(args.total_chunks),
                       static_cast<unsigned>(t.num_value_heads));
    hipLaunchKernelGGL(gdn2_bwd_chunk_dqkg_kernel, g_chunk, dim3(256u), 0, stream, args);

    const dim3 g_epi(static_cast<unsigned>(t.num_query_heads),
                     static_cast<unsigned>(args.total_chunks));
    hipLaunchKernelGGL(gdn2_bwd_epilogue_qk_kernel, g_epi, dim3(64u), 0, stream, args);

    return (hipGetLastError() == hipSuccess) ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_HIP_ERROR;
}

}  // namespace hcu_la::ops::gdn2::gfx938
