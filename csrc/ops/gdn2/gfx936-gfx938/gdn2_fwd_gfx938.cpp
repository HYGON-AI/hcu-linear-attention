// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Native GDN-2 Forward Engine (C=32, K=128, V=128, channel-wise decay g, erase b, write w,
// optional kkt_frob SAFE_GATE spectral projection) for gfx936 (80 CU) and gfx938 (64 CU).
//
// Architecture:
//   - 4-wave (256-thread), Split-V=2 (`VSub=64`) chunk-32 pipeline with <= 21.0 KiB LDS
//     (3 CTAs/CU residency on both gfx936 and gfx938).
//   - Register-resident FP32 G_l2[row, 16] per thread + midpoint-anchored `16x16x16` MMAC
//     for L and A_qk (with exact FP32 cold rescue when chunk log2 span > 80.0f).
//   - Exact FP32 `(I + L)^{-1}` unit-lower-triangular inversion and MMAC-native FP32 state H.

#include "ops/gdn2/gfx936-gfx938/gdn2_common_gfx938.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace hcu_la::ops::gdn2::gfx938 {
namespace {

namespace prim = ::flashqla::gfx938::prim;
namespace dev = cprim::dev;

struct Gdn2FwdArgs {
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* g_ptr;
    const void* beta_ptr;
    const float* write_w_ptr;
    const void* init_state_ptr;
    const float* a_log_ptr;
    const void* dt_bias_ptr;
    const void* raw_a_ptr;
    const void* raw_b_ptr;
    const std::int64_t* d_cu_seqlens;
    const std::int64_t* d_chunk_offsets;
    const void* d_cache_indices;
    const std::uint8_t* d_has_init;
    void* o_ptr;
    void* final_state_ptr;
    void* saved_f0_ptr;
    void* saved_f1_ptr;
    void* saved_h_ptr;

    std::int64_t state_slot_stride;
    std::int64_t num_state_slots;
    int per_seq_tokens;
    int num_sequences;
    int total_chunks;
    int nqh;
    int nvh;
    int gva;
    int is_varlen;
    int cache_idx_is_i64;
    int dt_bias_is_bf16;
    int gating_fp32;
    std::uint32_t flags;
    float scale;
    float l2norm_eps;
    float sp_beta;
    float inv_sp_beta;
    float sp_thresh;
    float lower_bound;
};

struct Gdn2FwdLds {
    static constexpr int kPadK = dev::kPadBf16<128>;
    union {
        float g_f32[32][129];               // 16,512 B (0% BC channel-wise g cumsum & cold rescue!)
        struct {
            std::uint16_t a[32][kPadK];     //  8,448 B
            std::uint16_t b[32][kPadK];     //  8,448 B
        } qk;                               // 16,896 B
        float l_f32[32][33];                //  4,224 B
        std::uint16_t ht[64][kPadK];        // 16,896 B
        struct {
            std::uint16_t kt[128][36];      //  9,216 B
            std::uint16_t vt[64][36];       //  4,608 B
        } upd;                              // 13,824 B
    } main_buf;                             // 16,896 B
    std::uint16_t sq_bf16[32][36];          //  2,304 B
    float g_mid[128];                       //    512 B
    float g_last[128];                      //    512 B
    float alpha_chunk[128];                 //    512 B
    int cold_flag;                          //      4 B
    Gdn2FwdArgs args;
};
static_assert(sizeof(Gdn2FwdLds) <= 21504u, "Gdn2FwdLds must stay <= 21,504 B for 3 CTAs/CU");

template <typename ArgsLdsPtr>
__device__ __forceinline__ float eval_gdn2_g_l2(
    ArgsLdsPtr p, std::int64_t tok_idx, int hv, int d, float neg_exp_a) {
#pragma clang fp contract(off)
    const std::uint32_t fl = p->flags;
    const std::int64_t off = (tok_idx * static_cast<std::int64_t>(p->nvh) + hv) * 128 + d;
    float g_nat = 0.0F;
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
        g_nat = neg_exp_a * dev::softplus_f32(raw_x + dt_b, p->sp_beta, p->inv_sp_beta, p->sp_thresh);
    } else {
        g_nat = dev::gptr_const<float>(p->g_ptr)[off];
    }
    if ((fl & HCU_LA_FLAG_SAFE_GATE) != 0u && p->lower_bound < 0.0F) {
        g_nat = fmaxf(g_nat, p->lower_bound);
    }
    return fmaxf(g_nat * cprim::kLog2E, -320.0F);
}

__global__ __launch_bounds__(256, 3)
void gdn2_fwd_chunk32_kernel(Gdn2FwdArgs args_in) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    constexpr int kKTiles = 8;
    constexpr int kVSub = 64;

    __shared__ Gdn2FwdLds lds;
    const int tid = static_cast<int>(threadIdx.x);
    const auto* p = dev::stage_args_lds(lds.args, args_in, tid);

    const int v_panel = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int seq_hv = prim::readfirstlane(static_cast<int>(blockIdx.y));
    const int nvh = prim::readfirstlane(p->nvh);
    const int seq = prim::readfirstlane(seq_hv / nvh);
    const int hv = prim::readfirstlane(seq_hv - seq * nvh);
    const int v_base = v_panel * kVSub;
    if (seq >= p->num_sequences || v_base >= 128) return;

    const int wave0 = prim::readfirstlane(tid >> 6);
    const int lane0 = tid & 63;
    const int r0 = lane0 & 15;
    const int g0 = lane0 >> 4;
    const int v_wave0_init = v_base + wave0 * 16;

    std::int64_t seq_tok0 = 0;
    int seq_tokens = 0, chunk0 = 0, seq_chunks = 0;
    dev::locate_seq(
        p->is_varlen, kChunkSize, p->per_seq_tokens, p->num_sequences,
        p->d_cu_seqlens, p->d_chunk_offsets, seq,
        seq_tok0, seq_tokens, chunk0, seq_chunks);

    const std::uint32_t fl0 = prim::readfirstlane_u32(p->flags);
    const bool v_first0 = (fl0 & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
    const bool init_bf16 = (fl0 & HCU_LA_FLAG_INIT_STATE_BF16) != 0u;
    const bool final_bf16 = (fl0 & HCU_LA_FLAG_FINAL_STATE_BF16) != 0u;
    const bool paged_init = (fl0 & HCU_LA_FLAG_PAGED_INIT_STATE) != 0u;
    const bool paged_final = (fl0 & HCU_LA_FLAG_PAGED_FINAL_STATE) != 0u;

    float neg_exp_a = 0.0F;
    if ((fl0 & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) {
        const float al = fminf(dev::gptr_const<float>(p->a_log_ptr)[hv], 88.0F);
        neg_exp_a = -dev::hw_exp2(al * cprim::kLog2E);
    }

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

    prim::vec4_fp32 h_reg[kKTiles];
#pragma unroll
    for (int kt = 0; kt < kKTiles; ++kt) {
        h_reg[kt] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
    }
    if (init_ok) {
        const std::int64_t head_base =
            init_slot * p->state_slot_stride + static_cast<std::int64_t>(hv) * 16384LL;
#pragma unroll 1
        for (int hp = 0; hp < 2; ++hp) {
#pragma unroll 1
            for (int base = 0; base < 32 * 128; base += 256) {
                const int idx = base + tid;
                const int v_loc = v_first0 ? (idx >> 7) : (idx & 31);
                const int k_idx = v_first0 ? (idx & 127) : (idx >> 5);
                const int v_idx = v_base + hp * 32 + v_loc;
                const std::int64_t off = v_first0
                    ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                    : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                lds.main_buf.g_f32[v_loc][k_idx] = init_bf16
                    ? prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(p->init_state_ptr)[head_base + off])
                    : dev::gptr_const<float>(p->init_state_ptr)[head_base + off];
            }
            __syncthreads();
            if ((wave0 >> 1) == hp) {
                const int sub_w = wave0 & 1;
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        h_reg[kt][i] =
                            lds.main_buf.g_f32[sub_w * 16 + dev::mmac_raw_col16(g0, i)][kt * 16 + r0];
                    }
                    if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();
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

        if (p->saved_h_ptr != nullptr) {
            const bool vf = (p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
            auto* sh = dev::gptr_mut<std::uint16_t>(p->saved_h_ptr) +
                (static_cast<std::int64_t>(chunk_id) * nvh + hv) * 16384LL;
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lds.main_buf.ht[wave * 16 + dev::mmac_raw_col16(g, i)][kt * 16 + r] =
                        prim::f32_to_bf16_fast(h_reg[kt][i]);
                }
                if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
            }
            __syncthreads();
#pragma unroll 1
            for (int base = 0; base < 64 * 128; base += 256) {
                const int idx = base + tid_nl;
                const int v_loc = vf ? (idx >> 7) : (idx & 63);
                const int k_idx = vf ? (idx & 127) : (idx >> 6);
                const std::int64_t off = vf
                    ? (static_cast<std::int64_t>(v_base + v_loc) * 128 + k_idx)
                    : (static_cast<std::int64_t>(k_idx) * 128 + v_base + v_loc);
                sh[off] = lds.main_buf.ht[v_loc][k_idx];
            }
            __syncthreads();
        }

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
                const int hq = hv / p->gva;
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
#pragma unroll 1
                    for (int e = 0; e < 16; ++e) {
                        lds.main_buf.g_f32[thr_row][thr_c0 + e] =
                            eval_gdn2_g_l2(p, tok0 + thr_row, hv, thr_c0 + e, neg_exp_a);
                        prim::wait_lgkmcnt<0>();
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        q_my[e] = 0.0F;
                        k_my[e] = 0.0F;
                        lds.main_buf.g_f32[thr_row][thr_c0 + e] = 0.0F;
                        if (e == 7) prim::wait_lgkmcnt<0>();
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
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        q_my[e] *= q_sc;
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
                        q_my[e] = 0.0F;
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
                float g_first = 0.0F;
                for (int m = 0; m < valid_rows; ++m) {
                    acc += lds.main_buf.g_f32[m][tid_nl];
                    if (m == 0) g_first = acc;
                    lds.main_buf.g_f32[m][tid_nl] = acc;
                    if (m == mid_row) lds.g_mid[tid_nl] = acc;
                }
                prim::wait_lgkmcnt<0>();
                for (int m = valid_rows; m < 32; ++m) {
                    lds.main_buf.g_f32[m][tid_nl] = 0.0F;
                    prim::wait_lgkmcnt<0>();
                }
                lds.g_last[tid_nl] = acc;
                lds.alpha_chunk[tid_nl] = dev::hw_exp2(acc);
                if (fabsf(acc) > 14.0F || fabsf(g_first - acc) > 14.0F) {
                    lds.cold_flag = 1;
                }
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
                    const int ch = (wave == 2 || wave == 3) ? 1 : 0;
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
                    const int ch = (wave == 2 || wave == 3) ? 1 : 0;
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
                const int ch = (wave == 2 || wave == 3) ? 1 : 0;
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

            // Pack K_g, K_dec, Q_g into 8+8+8 = 24 VGPRs before exiting scope of q_my/k_my/kt_my/gcum_my!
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

        tid_nl = dev::no_licm(tid);
        wave = prim::readfirstlane(tid_nl >> 6);
        lane = tid_nl & 63;
        r = lane & 15;
        g = lane >> 4;
        v_wave0 = v_base + wave * 16;
        thr_row = tid_nl >> 3;
        thr_sub = tid_nl & 7;
        thr_c0 = thr_sub * 16;

        // Mask strictly lower-triangular L and lower-triangular A_qk, then invert T_mat = (I + L)^{-1} in FP32!
        {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave == 2 || wave == 3) ? 1 : 0;
            const int row_i = rh * 16 + r;
            const int col_j0 = ch * 16 + g * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col_j = col_j0 + i;
                const bool ok_a = (wave < 3) && (row_i < valid_rows) && (col_j <= row_i);
                const bool ok_l = ok_a && (col_j < row_i);
                aqk_quad[i] = ok_a ? aqk_quad[i] : 0.0F;
                lds.main_buf.l_f32[row_i][col_j] = ok_l ? l_quad[i] : 0.0F;
            }
        }
        __syncthreads();

        dev::invert_unit_lower_32x32_wave0(lds.main_buf.l_f32, valid_rows, tid_nl);
        __syncthreads();

        // Pack T_mat into sq_bf16 and optionally save saved_factor0 (Aqk) & saved_factor1 (Akk = T_mat)
        {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave == 2 || wave == 3) ? 1 : 0;
            const int row_i = rh * 16 + r;
            const int col_j0 = ch * 16 + g * 4;
            const prim::vec4_fp32 tf{
                lds.main_buf.l_f32[row_i][col_j0 + 0],
                lds.main_buf.l_f32[row_i][col_j0 + 1],
                lds.main_buf.l_f32[row_i][col_j0 + 2],
                lds.main_buf.l_f32[row_i][col_j0 + 3]};
            const prim::vec4_bf16 tb = dev::pack_bf16x4(tf);
            dev::store_lds_bf16x4(lds.sq_bf16[row_i], col_j0, tb);
            if (v_panel == 0 && row_i < valid_rows) {
                if (p->saved_f0_ptr != nullptr) {
                    const prim::vec4_bf16 ab = dev::pack_bf16x4(aqk_quad);
                    auto* f0 = dev::gptr_mut<std::uint16_t>(p->saved_f0_ptr) +
                        ((tok0 + row_i) * nvh + hv) * 32 + col_j0;
                    f0[0] = ab[0]; f0[1] = ab[1]; f0[2] = ab[2]; f0[3] = ab[3];
                }
                if (p->saved_f1_ptr != nullptr) {
                    auto* f1 = dev::gptr_mut<std::uint16_t>(p->saved_f1_ptr) +
                        ((tok0 + row_i) * nvh + hv) * 32 + col_j0;
                    f1[0] = tb[0]; f1[1] = tb[1]; f1[2] = tb[2]; f1[3] = tb[3];
                }
            }
        }
        __syncthreads();

        // Stage K_g^T [128][36] from kg_pk[8] and V_tilde^T = (w_eff * V)^T [64][36]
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
#pragma unroll 1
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

        // Compute U = T_mat @ V_tilde [32, 64] and W = T_mat @ K_g [32, 128]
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

        // Stage H_before^T ONCE in main_buf.ht, then stream W and Q_g 32 cols/pass through sq_bf16 (-6 KiB .text, -48 VGPRs!)
        float local_amax = 0.0F;
#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) local_amax = fmaxf(local_amax, fabsf(h_reg[kt][i]));
        }
        const float wave_amax = prim::warp_max_64(local_amax);
        float h_sc = 1.0F, h_isc = 1.0F;
        if (wave_amax > 0.0F && (wave_amax > 64.0F || wave_amax < 0.015625F)) {
            int exp_i = 0;
            frexpf(wave_amax, &exp_i);
            h_sc = ldexpf(1.0F, -exp_i);
            h_isc = ldexpf(1.0F, exp_i);
        }

#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            const int k_idx = kt * 16 + r;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.main_buf.ht[wave * 16 + dev::mmac_raw_col16(g, i)][k_idx] =
                    prim::f32_to_bf16_fast(h_reg[kt][i] * h_sc);
            }
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        prim::vec4_fp32 vnew_reg[2] = {u_reg[0], u_reg[1]};
#pragma unroll 1
        for (int kp4 = 0; kp4 < 4; ++kp4) {
            if (wave == kp4) {
#pragma unroll
                for (int kw = 0; kw < 2; ++kw) {
                    dev::store_lds_bf16x4(lds.sq_bf16[0 * 16 + r], kw * 16 + g * 4, w_my[0][kw]);
                    dev::store_lds_bf16x4(lds.sq_bf16[1 * 16 + r], kw * 16 + g * 4, w_my[1][kw]);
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
                        dev::load_lds_bf16x4(lds.main_buf.ht[wave * 16 + r], kt * 16 + g * 4),
                        wh);
                }
                prim::wait_lgkmcnt<0>();
                wh = dev::mmac_to_contig(wh, r, g);
                prim::wait_lgkmcnt<0>();
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    vnew_reg[mh][i] = fmaf(-wh[i], h_isc, vnew_reg[mh][i]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            if ((mh * 16 + r) >= valid_rows) {
                vnew_reg[mh] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
            }
        }

        prim::vec4_fp32 o_acc[2] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
#pragma unroll 1
        for (int kp4 = 0; kp4 < 4; ++kp4) {
            if ((thr_sub >> 1) == kp4) {
                const int loc_c0 = (thr_sub & 1) * 16;
#pragma unroll
                for (int p2 = 0; p2 < 8; ++p2) {
                    lds.sq_bf16[thr_row][loc_c0 + 2 * p2 + 0] = static_cast<std::uint16_t>(qg_pk[p2] & 0xFFFFu);
                    lds.sq_bf16[thr_row][loc_c0 + 2 * p2 + 1] = static_cast<std::uint16_t>(qg_pk[p2] >> 16);
                    if ((p2 & 3) == 3) prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 qh{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int lk = 0; lk < 2; ++lk) {
                    const int kt = kp4 * 2 + lk;
                    qh = dev::mmac_bf16(
                        dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], lk * 16 + g * 4),
                        dev::load_lds_bf16x4(lds.main_buf.ht[wave * 16 + r], kt * 16 + g * 4),
                        qh);
                }
                prim::wait_lgkmcnt<0>();
                qh = dev::mmac_to_contig(qh, r, g);
                prim::wait_lgkmcnt<0>();
                const float mv = ((mh * 16 + r) < valid_rows) ? h_isc : 0.0F;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o_acc[mh][i] = fmaf(qh[i], mv, o_acc[mh][i]);
                }
            }
            __syncthreads();
        }
        {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave == 2 || wave == 3) ? 1 : 0;
            dev::store_lds_bf16x4(lds.sq_bf16[rh * 16 + r], ch * 16 + g * 4, dev::pack_bf16x4(aqk_quad));
        }
        __syncthreads();

        // Stage K_dec^T [128][36] from kdec_pk[8] and V_new^T [64][36]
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

        // Intra-chunk O_acc += A_qk @ V_new
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            prim::vec4_fp32 intra{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int jh = 0; jh < 2; ++jh) {
                intra = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r], jh * 16 + g * 4),
                    dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave * 16 + r], jh * 16 + g * 4),
                    intra);
            }
            prim::wait_lgkmcnt<0>();
            intra = dev::mmac_to_contig(intra, r, g);
            prim::wait_lgkmcnt<0>();
#pragma unroll
            for (int i = 0; i < 4; ++i) o_acc[mh][i] += intra[i];
        }

        // State update H[d, :] = alpha_chunk[d] * H[d, :] + (K_dec^T @ V_new)[d, :]
        const prim::vec4_bf16 b_vn0 = dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave * 16 + r], 0 + g * 4);
        const prim::vec4_bf16 b_vn1 = dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave * 16 + r], 16 + g * 4);
        prim::wait_lgkmcnt<0>();
#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            const float ac = lds.alpha_chunk[kt * 16 + r];
            prim::vec4_fp32 h_cur{
                h_reg[kt][0] * ac, h_reg[kt][1] * ac, h_reg[kt][2] * ac, h_reg[kt][3] * ac};
            h_cur = dev::mmac_bf16(dev::load_lds_bf16x4(lds.main_buf.upd.kt[kt * 16 + r], 0 + g * 4), b_vn0, h_cur);
            h_cur = dev::mmac_bf16(dev::load_lds_bf16x4(lds.main_buf.upd.kt[kt * 16 + r], 16 + g * 4), b_vn1, h_cur);
            if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
            h_reg[kt] = h_cur;
        }

        // Write O [valid_rows, v_base..v_base+63]
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int row_i = mh * 16 + r;
            if (row_i < valid_rows) {
                auto* op = dev::gptr_mut<std::uint16_t>(p->o_ptr) +
                    ((tok0 + row_i) * static_cast<std::int64_t>(nvh) + hv) * 128 + v_wave0 + g * 4;
                op[0] = prim::f32_to_bf16_fast(o_acc[mh][0]);
                op[1] = prim::f32_to_bf16_fast(o_acc[mh][1]);
                op[2] = prim::f32_to_bf16_fast(o_acc[mh][2]);
                op[3] = prim::f32_to_bf16_fast(o_acc[mh][3]);
            }
        }
        __syncthreads();
    }

    if (final_ok) {
        const std::int64_t head_base =
            final_slot * p->state_slot_stride + static_cast<std::int64_t>(hv) * 16384LL;
#pragma unroll 1
        for (int hp = 0; hp < 2; ++hp) {
            if ((wave0 >> 1) == hp) {
                const int sub_w = wave0 & 1;
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        lds.main_buf.g_f32[sub_w * 16 + dev::mmac_raw_col16(g0, i)][kt * 16 + r0] =
                            h_reg[kt][i];
                    }
                    if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int base = 0; base < 32 * 128; base += 256) {
                const int idx = base + tid;
                const int v_loc = v_first0 ? (idx >> 7) : (idx & 31);
                const int k_idx = v_first0 ? (idx & 127) : (idx >> 5);
                const int v_idx = v_base + hp * 32 + v_loc;
                const std::int64_t off = v_first0
                    ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                    : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                const float val = lds.main_buf.g_f32[v_loc][k_idx];
                if (final_bf16) {
                    dev::gptr_mut<std::uint16_t>(p->final_state_ptr)[head_base + off] =
                        prim::f32_to_bf16_fast(val);
                } else {
                    dev::gptr_mut<float>(p->final_state_ptr)[head_base + off] = val;
                }
            }
            __syncthreads();
        }
    }
#else
    (void)args_in;
#endif
}

}  // namespace

std::size_t gdn2_fwd_workspace_bytes(const HcuLaFwdParams* p) noexcept {
    if (p == nullptr || p->topo.num_tokens <= 0) {
        return 0u;
    }
    const HcuLaTopology& t = p->topo;
    const auto tok = static_cast<std::size_t>(t.num_tokens);
    const auto hq = static_cast<std::size_t>(t.num_query_heads);
    const auto hv = static_cast<std::size_t>(t.num_value_heads);
    const auto dk = static_cast<std::size_t>(t.head_dim_k);
    std::size_t total = 0u;
    if ((p->flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) {
        total += cprim::align_up(tok * hq * dk * 2u) * 2u;
    }
    if (p->ckpt_mode == HCU_LA_CKPT_NONE_RECOMPUTE) {
        total += cprim::align_up(tok * hv * HCU_LA_CHUNK_SIZE * 2u) * 2u;
    }
    return total;
}

HcuLaStatus launch_gdn2_fwd(const HcuLaFwdParams* p, hipStream_t stream) {
    if (p == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const HcuLaTopology& t = p->topo;
    if (t.num_tokens == 0 || t.num_sequences == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
    if (t.head_dim_k != 128 || t.head_dim_v != 128 || t.householder_steps != 1 || p->write_w_ptr == nullptr) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }

    Gdn2FwdArgs args{};
    args.q_ptr = p->q_ptr;
    args.k_ptr = p->k_ptr;
    args.v_ptr = p->v_ptr;
    args.g_ptr = p->decay_g_ptr;
    args.beta_ptr = p->beta_ptr;
    args.write_w_ptr = static_cast<const float*>(p->write_w_ptr);
    args.init_state_ptr = p->initial_state_ptr;
    args.a_log_ptr = p->fusion.a_log_ptr;
    args.dt_bias_ptr = p->fusion.dt_bias_ptr;
    args.raw_a_ptr = p->fusion.raw_a_ptr;
    args.raw_b_ptr = p->fusion.raw_b_ptr;
    args.d_cu_seqlens = t.d_cu_seqlens;
    args.d_chunk_offsets = t.d_chunk_offsets;
    args.d_cache_indices = t.d_cache_indices;
    args.d_has_init = t.d_has_initial_state;
    args.o_ptr = p->o_ptr;
    args.final_state_ptr = p->final_state_ptr;
    args.saved_f0_ptr = (p->ckpt_mode != HCU_LA_CKPT_NONE_RECOMPUTE) ? p->saved_factor0_ptr : nullptr;
    args.saved_f1_ptr = (p->ckpt_mode != HCU_LA_CKPT_NONE_RECOMPUTE) ? p->saved_factor1_ptr : nullptr;
    args.saved_h_ptr = (p->ckpt_mode == HCU_LA_CKPT_FULL_WITH_H) ? p->saved_h_ptr : nullptr;

    const std::int64_t min_slot = static_cast<std::int64_t>(t.num_value_heads) * 16384LL;
    args.state_slot_stride = (t.state_slot_stride_elems > 0) ? t.state_slot_stride_elems : min_slot;
    args.num_state_slots = t.num_state_slots;
    args.per_seq_tokens = (t.is_varlen == 0 && t.batch_size > 0) ? (t.num_tokens / t.batch_size) : 0;
    args.num_sequences = t.num_sequences;
    args.total_chunks = cprim::derive_chunks(t, kChunkSize);
    args.nqh = t.num_query_heads;
    args.nvh = t.num_value_heads;
    args.gva = t.num_value_heads / t.num_query_heads;
    args.is_varlen = t.is_varlen;
    args.cache_idx_is_i64 = t.cache_indices_is_i64;
    args.dt_bias_is_bf16 = p->fusion.dt_bias_is_bf16;
    args.gating_fp32 = p->fusion.gating_input_is_fp32;
    args.flags = p->flags;
    args.scale = cprim::resolve_scale(p->fusion.scale, p->flags, 128);
    args.l2norm_eps = p->fusion.l2norm_eps;
    args.sp_beta = (p->fusion.softplus_beta > 0.0F) ? p->fusion.softplus_beta : 1.0F;
    args.inv_sp_beta = 1.0F / args.sp_beta;
    args.sp_thresh = p->fusion.softplus_threshold;
    args.lower_bound = p->fusion.lower_bound;

    const dim3 grid(2u, static_cast<unsigned>(t.num_sequences * t.num_value_heads));
    const dim3 block(256u);
    hipLaunchKernelGGL(gdn2_fwd_chunk32_kernel, grid, block, 0, stream, args);
    return (hipGetLastError() == hipSuccess) ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_HIP_ERROR;
}

}  // namespace hcu_la::ops::gdn2::gfx938
