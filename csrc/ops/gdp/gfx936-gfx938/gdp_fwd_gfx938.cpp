// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Native Gated DeltaProduct (GDP, K=128, V=128, n_h in {2, 3, 4}) Forward Engine
// for gfx936 (80 CU) and gfx938 (64 CU).
//
// Maps each chunk of `cq = 32 / n_h` query tokens (`cq * n_h <= 32` Householder updates)
// onto a <= 20.0 KiB LDS (3 CTAs/CU) virtual-32-step chunk pipeline with exact FP32
// `(I + L)^{-1}` unit-lower-triangular inversion, register-resident FP32 state H [128, 64]
// in MMAC native column layout (4g+i on gfx938; g+4i involution on gfx936), and subtraction-free
// scalar decay products.

#include "ops/gdp/gfx936-gfx938/gdp_common_gfx938.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace hcu_la::ops::gdp::gfx938 {
namespace {

namespace prim = ::flashqla::gfx938::prim;
namespace dev = cprim::dev;

struct GdpFwdArgs {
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
    const std::int64_t* d_cu_seqlens;
    const std::int64_t* d_chunk_offsets;
    const void* d_cache_indices;
    const std::uint8_t* d_has_init;
    void* o_ptr;
    void* final_state_ptr;
    void* saved_f0_ptr;
    float* saved_f1_ptr;
    void* saved_h_ptr;

    std::int64_t state_slot_stride;
    std::int64_t num_state_slots;
    int nh;
    int cq;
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

struct GdpFwdLds {
    static constexpr int kPadK = dev::kPadBf16<128>;
    union {
        float f_buf[32][129];             // 16,512 B (init/final FP32 state staging)
        struct {
            std::uint16_t q[32][kPadK];   //  8,448 B
            std::uint16_t k[32][kPadK];   //  8,448 B
        } qk;                             // 16,896 B
        float l_f32[32][33];              //  4,224 B
        std::uint16_t ht[64][kPadK];      // 16,896 B
        struct {
            std::uint16_t kt[128][36];    //  9,216 B
            std::uint16_t vt[64][36];     //  4,608 B
        } upd;                            // 13,824 B
    } main_buf;                           // 16,896 B
    std::uint16_t sq_bf16[32][36];        //  2,304 B (T_mat, then A_qk)
    float g_l2[32];                       //    128 B
    float gamma_init[32];                 //    128 B
    float gamma_tail[32];                 //    128 B
    float beta_val[32];                   //    128 B
    float gamma_chunk;                    //      4 B
    GdpFwdArgs args;
};
static_assert(sizeof(GdpFwdLds) <= 21504u, "GdpFwdLds must stay <= 21,504 B for 3 CTAs/CU");

template <typename ArgsLdsPtr>
__device__ __forceinline__ float eval_gdp_query_g_l2(
    ArgsLdsPtr p, std::int64_t q_tok, int hv) {
#pragma clang fp contract(off)
    const std::uint32_t fl = p->flags;
    const std::int64_t off = q_tok * static_cast<std::int64_t>(p->nvh) + hv;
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
__device__ __forceinline__ float eval_gdp_step_beta(
    ArgsLdsPtr p, std::int64_t kv_tok, int hv) {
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
    if ((fl & HCU_LA_FLAG_FUSE_BETA_SIGMOID) != 0u) {
        b = dev::sigmoid_f32(b);
    }
    if ((fl & HCU_LA_FLAG_ALLOW_NEG_EIGVAL) != 0u) {
        b *= 2.0F;
    }
    return b;
}

__global__ __launch_bounds__(256, 3)
void gdp_fwd_chunk32_kernel(GdpFwdArgs args_in) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    constexpr int kKTiles = 8;  // 128 / 16
    constexpr int kVSub = 64;

    __shared__ GdpFwdLds lds;
    const int tid = static_cast<int>(threadIdx.x);
    const auto* p = dev::stage_args_lds(lds.args, args_in, tid);

    const int v_panel = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int seq_hv = prim::readfirstlane(static_cast<int>(blockIdx.y));
    const int nvh = prim::readfirstlane(p->nvh);
    const int seq = prim::readfirstlane(seq_hv / nvh);
    const int hv = prim::readfirstlane(seq_hv - seq * nvh);
    const int hq = prim::readfirstlane(hv / p->gva);
    const int nh = prim::readfirstlane(p->nh);
    const int cq = prim::readfirstlane(p->cq);
    const int v_base = v_panel * kVSub;

    if (seq >= p->num_sequences || v_base >= kHeadDim) return;

    const int wave = prim::readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;
    const int v_wave0 = v_base + wave * 16;

    std::int64_t seq_tok0 = 0;
    int seq_tokens = 0, chunk0 = 0, seq_chunks = 0;
    dev::locate_seq(
        p->is_varlen, cq, p->per_seq_tokens, p->num_sequences,
        p->d_cu_seqlens, p->d_chunk_offsets, seq,
        seq_tok0, seq_tokens, chunk0, seq_chunks);

    const std::uint32_t fl = prim::readfirstlane_u32(p->flags);
    const bool v_first = (fl & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
    const bool init_bf16 = (fl & HCU_LA_FLAG_INIT_STATE_BF16) != 0u;
    const bool final_bf16 = (fl & HCU_LA_FLAG_FINAL_STATE_BF16) != 0u;
    const bool paged_init = (fl & HCU_LA_FLAG_PAGED_INIT_STATE) != 0u;
    const bool paged_final = (fl & HCU_LA_FLAG_PAGED_FINAL_STATE) != 0u;
    const bool do_l2norm = (fl & HCU_LA_FLAG_USE_QK_L2NORM) != 0u;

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
                const int v_loc = v_first ? (idx >> 7) : (idx & 31);
                const int k_idx = v_first ? (idx & 127) : (idx >> 5);
                const int v_idx = v_base + hp * 32 + v_loc;
                const std::int64_t off = v_first
                    ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                    : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                lds.main_buf.f_buf[v_loc][k_idx] = init_bf16
                    ? prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(p->init_state_ptr)[head_base + off])
                    : dev::gptr_const<float>(p->init_state_ptr)[head_base + off];
            }
            __syncthreads();
            if ((wave >> 1) == hp) {
                const int sub_w = wave & 1;
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        h_reg[kt][i] =
                            lds.main_buf.f_buf[sub_w * 16 + dev::mmac_raw_col16(g, i)][kt * 16 + r];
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
        int wave_nl = prim::readfirstlane(tid_nl >> 6);
        int lane_nl = tid_nl & 63;
        int r_nl = lane_nl & 15;
        int g_nl = lane_nl >> 4;
        int v_wave0_nl = v_base + wave_nl * 16;

        const int chunk_id = chunk0 + lc;
        const std::int64_t tok0 = seq_tok0 + static_cast<std::int64_t>(lc) * cq;
        const int rem_q = seq_tokens - lc * cq;
        const int valid_q = (rem_q < cq) ? rem_q : cq;
        const int valid_kv = valid_q * nh;
        const std::int64_t kv0 = tok0 * static_cast<std::int64_t>(nh);

        if (p->saved_h_ptr != nullptr) {
            auto* sh = dev::gptr_mut<std::uint16_t>(p->saved_h_ptr) +
                (static_cast<std::int64_t>(chunk_id) * nvh + hv) * 16384LL;
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lds.main_buf.ht[wave_nl * 16 + dev::mmac_raw_col16(g_nl, i)][kt * 16 + r_nl] =
                        prim::f32_to_bf16_fast(h_reg[kt][i]);
                }
                if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
            }
            __syncthreads();
#pragma unroll 1
            for (int base = 0; base < 64 * 128; base += 256) {
                const int idx = base + tid_nl;
                const int v_loc = v_first ? (idx >> 7) : (idx & 63);
                const int k_idx = v_first ? (idx & 127) : (idx >> 6);
                const std::int64_t off = v_first
                    ? (static_cast<std::int64_t>(v_base + v_loc) * 128 + k_idx)
                    : (static_cast<std::int64_t>(k_idx) * 128 + v_base + v_loc);
                sh[off] = lds.main_buf.ht[v_loc][k_idx];
            }
            __syncthreads();
        }

        // Virtual step decay g_l2[0..31] (non-zero at u % nh == 0) & beta_val[0..31]
        if (tid_nl < 32) {
            float gl2 = 0.0F;
            float bv = 0.0F;
            if (tid_nl < valid_kv) {
                const int tau = tid_nl / nh;
                const int rem_h = tid_nl - tau * nh;
                if (rem_h == 0) {
                    gl2 = eval_gdp_query_g_l2(p, tok0 + tau, hv);
                }
                bv = eval_gdp_step_beta(p, kv0 + tid_nl, hv);
            }
            lds.g_l2[tid_nl] = gl2;
            lds.beta_val[tid_nl] = bv;
        }

        // Load virtual Q_tilde [32, 128] (active at u % nh == nh - 1) and K_hat [32, 128]
        {
            const int row = tid_nl >> 3;
            const int sub = tid_nl & 7;
            const int c0 = sub * 16;
            const int tau = row / nh;
            const int rem_h = row - tau * nh;
            const bool q_active = (row < valid_kv) && (rem_h == nh - 1);

            float qv[16], kv[16];
            float q_sq = 0.0F, k_sq = 0.0F;
            if (q_active) {
                const auto* qp = dev::gptr_const<std::uint16_t>(p->q_ptr) +
                    ((tok0 + tau) * static_cast<std::int64_t>(p->nqh) + hq) * 128 + c0;
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    const float f = prim::bf16_to_f32(qp[e]);
                    qv[e] = f;
                    q_sq = fmaf(f, f, q_sq);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 16; ++e) qv[e] = 0.0F;
            }
            if (row < valid_kv) {
                const auto* kp = dev::gptr_const<std::uint16_t>(p->k_ptr) +
                    ((kv0 + row) * static_cast<std::int64_t>(p->nqh) + hq) * 128 + c0;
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

            float q_sc = q_active ? p->scale : 0.0F;
            float k_sc = (row < valid_kv) ? 1.0F : 0.0F;
            if (do_l2norm) {
                q_sq += prim::dpp_quad_swap_1_f32(q_sq);
                q_sq += prim::dpp_quad_swap_2_f32(q_sq);
                q_sq += prim::shfl_swap_f32<4>(q_sq);
                prim::wait_lgkmcnt<0>();
                k_sq += prim::dpp_quad_swap_1_f32(k_sq);
                k_sq += prim::dpp_quad_swap_2_f32(k_sq);
                k_sq += prim::shfl_swap_f32<4>(k_sq);
                prim::wait_lgkmcnt<0>();
                if (q_active) q_sc *= dev::rsqrt_exact(q_sq + p->l2norm_eps);
                if (row < valid_kv) k_sc *= dev::rsqrt_exact(k_sq + p->l2norm_eps);
            }
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                lds.main_buf.qk.q[row][c0 + e] = prim::f32_to_bf16_fast(qv[e] * q_sc);
                lds.main_buf.qk.k[row][c0 + e] = prim::f32_to_bf16_fast(kv[e] * k_sc);
                if ((e & 3) == 3) prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        if (tid_nl < 32) {
            float acc_i = 0.0F;
            for (int m = 0; m <= tid_nl; ++m) acc_i += lds.g_l2[m];
            lds.gamma_init[tid_nl] = (tid_nl < valid_kv) ? dev::hw_exp2(acc_i) : 0.0F;
            if (p->saved_f1_ptr != nullptr && v_panel == 0 && tid_nl < valid_kv) {
                dev::gptr_mut<float>(p->saved_f1_ptr)[(kv0 + tid_nl) * nvh + hv] = acc_i * cprim::kLn2;
            }
            float acc_t = 0.0F;
            for (int m = tid_nl + 1; m < valid_kv; ++m) acc_t += lds.g_l2[m];
            lds.gamma_tail[tid_nl] = (tid_nl < valid_kv) ? dev::hw_exp2(acc_t) : 0.0F;
            if (tid_nl == valid_kv - 1) {
                lds.gamma_chunk = dev::hw_exp2(acc_i);
            }
        }
        __syncthreads();

        const int thr_row = tid_nl >> 3;
        const int thr_sub = tid_nl & 7;
        const int thr_c0 = thr_sub * 16;
        std::uint32_t q_pk[8];
        std::uint32_t k_pk[8];
#pragma unroll
        for (int p2 = 0; p2 < 8; ++p2) {
            const std::uint32_t ql = lds.main_buf.qk.q[thr_row][thr_c0 + 2 * p2 + 0];
            const std::uint32_t qh = lds.main_buf.qk.q[thr_row][thr_c0 + 2 * p2 + 1];
            const std::uint32_t kl = lds.main_buf.qk.k[thr_row][thr_c0 + 2 * p2 + 0];
            const std::uint32_t kh = lds.main_buf.qk.k[thr_row][thr_c0 + 2 * p2 + 1];
            q_pk[p2] = ql | (qh << 16);
            k_pk[p2] = kl | (kh << 16);
            if ((p2 & 1) == 1) prim::wait_lgkmcnt<0>();
        }

        // Compute K_hat @ K_hat^T and Q_tilde @ K_hat^T directly from LDS across all 4 waves!
        prim::vec4_fp32 kk_quad{0.0F, 0.0F, 0.0F, 0.0F};
        prim::vec4_fp32 aqk_quad{0.0F, 0.0F, 0.0F, 0.0F};
        {
            const int rh = (wave_nl == 1 || wave_nl == 2) ? 1 : 0;
            const int ch = (wave_nl == 2 || wave_nl == 3) ? 1 : 0;
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const prim::vec4_bf16 a_k =
                    dev::load_lds_bf16x4(lds.main_buf.qk.k[rh * 16 + r_nl], kt * 16 + g_nl * 4);
                const prim::vec4_bf16 a_q =
                    dev::load_lds_bf16x4(lds.main_buf.qk.q[rh * 16 + r_nl], kt * 16 + g_nl * 4);
                const prim::vec4_bf16 b_k =
                    dev::load_lds_bf16x4(lds.main_buf.qk.k[ch * 16 + r_nl], kt * 16 + g_nl * 4);
                if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                kk_quad = dev::mmac_bf16(a_k, b_k, kk_quad);
                aqk_quad = dev::mmac_bf16(a_q, b_k, aqk_quad);
            }
            kk_quad = dev::mmac_to_contig(kk_quad, r_nl, g_nl);
            prim::wait_lgkmcnt<0>();
            aqk_quad = dev::mmac_to_contig(aqk_quad, r_nl, g_nl);
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        // Populate strictly lower-triangular L_{i,j} in main_buf.l_f32 [32][33] and scale aqk_quad
        {
            const int rh = (wave_nl == 1 || wave_nl == 2) ? 1 : 0;
            const int ch = (wave_nl == 2 || wave_nl == 3) ? 1 : 0;
            const int row_i = rh * 16 + r_nl;
            const int col_j0 = ch * 16 + g_nl * 4;
            const float bi = (row_i < valid_kv) ? lds.beta_val[row_i] : 0.0F;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col_j = col_j0 + i;
                float l_val = 0.0F;
                float a_val = 0.0F;
                if (wave_nl < 3 && row_i < valid_kv && col_j <= row_i && col_j < valid_kv) {
                    float gs = 0.0F;
                    for (int m = col_j + 1; m <= row_i; ++m) gs += lds.g_l2[m];
                    const float gam = dev::hw_exp2(gs);
                    a_val = aqk_quad[i] * gam;
                    if (col_j < row_i) {
                        l_val = bi * gam * kk_quad[i];
                    }
                }
                aqk_quad[i] = a_val;
                lds.main_buf.l_f32[row_i][col_j] = l_val;
            }
        }
        __syncthreads();

        // Exact FP32 inversion T_mat = (I + L)^{-1} in lds.main_buf.l_f32!
        dev::invert_unit_lower_32x32_wave0(lds.main_buf.l_f32, valid_kv, tid_nl);
        __syncthreads();

        // Pack T_mat into sq_bf16 [32][36] (and save saved_f0 if requested)
        {
            const int row_i = tid_nl >> 3;
            const int sub = tid_nl & 7;
            const int c0 = sub * 4;
            prim::vec4_fp32 tf{
                lds.main_buf.l_f32[row_i][c0 + 0],
                lds.main_buf.l_f32[row_i][c0 + 1],
                lds.main_buf.l_f32[row_i][c0 + 2],
                lds.main_buf.l_f32[row_i][c0 + 3]};
            const prim::vec4_bf16 tb = dev::pack_bf16x4(tf);
            dev::store_lds_bf16x4(lds.sq_bf16[row_i], c0, tb);
            if (p->saved_f0_ptr != nullptr && v_panel == 0 && row_i < valid_kv) {
                auto* f0 = dev::gptr_mut<std::uint16_t>(p->saved_f0_ptr) +
                    ((kv0 + row_i) * nvh + hv) * 32 + c0;
                f0[0] = tb[0]; f0[1] = tb[1]; f0[2] = tb[2]; f0[3] = tb[3];
            }
        }
        __syncthreads();

        // Stage K_bg^T = (beta * gamma_init * K_hat)^T [128][36] and V_b^T = (beta * V)^T [64][36]
        {
            const float bg = (thr_row < valid_kv) ? (lds.beta_val[thr_row] * lds.gamma_init[thr_row]) : 0.0F;
            prim::wait_lgkmcnt<0>();
#pragma unroll
            for (int p2 = 0; p2 < 8; ++p2) {
                const std::uint16_t k0 = static_cast<std::uint16_t>(k_pk[p2] & 0xFFFFu);
                const std::uint16_t k1 = static_cast<std::uint16_t>(k_pk[p2] >> 16);
                lds.main_buf.upd.kt[thr_c0 + 2 * p2 + 0][thr_row] =
                    prim::f32_to_bf16_fast(prim::bf16_to_f32(k0) * bg);
                lds.main_buf.upd.kt[thr_c0 + 2 * p2 + 1][thr_row] =
                    prim::f32_to_bf16_fast(prim::bf16_to_f32(k1) * bg);
                if ((p2 & 3) == 3) prim::wait_lgkmcnt<0>();
            }
            const int v_c0 = thr_sub * 8;
            const float bv = (thr_row < valid_kv) ? lds.beta_val[thr_row] : 0.0F;
            prim::wait_lgkmcnt<0>();
            if (thr_row < valid_kv) {
                const auto* vp = dev::gptr_const<std::uint16_t>(p->v_ptr) +
                    ((kv0 + thr_row) * static_cast<std::int64_t>(nvh) + hv) * 128 + v_base + v_c0;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    lds.main_buf.upd.vt[v_c0 + e][thr_row] =
                        prim::f32_to_bf16_fast(prim::bf16_to_f32(vp[e]) * bv);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    lds.main_buf.upd.vt[v_c0 + e][thr_row] = 0u;
                }
            }
        }
        __syncthreads();

        tid_nl = dev::no_licm(tid);
        wave_nl = prim::readfirstlane(tid_nl >> 6);
        lane_nl = tid_nl & 63;
        r_nl = lane_nl & 15;
        g_nl = lane_nl >> 4;
        v_wave0_nl = v_base + wave_nl * 16;

        prim::vec4_fp32 u_reg[2];
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int jh = 0; jh < 2; ++jh) {
                const prim::vec4_bf16 a_t = dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r_nl], jh * 16 + g_nl * 4);
                const prim::vec4_bf16 b_vb = dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave_nl * 16 + r_nl], jh * 16 + g_nl * 4);
                acc = dev::mmac_bf16(a_t, b_vb, acc);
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
                const prim::vec4_bf16 a_t0 = dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r_nl], 0 + g_nl * 4);
                const prim::vec4_bf16 a_t1 = dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r_nl], 16 + g_nl * 4);
                acc = dev::mmac_bf16(a_t0, b_k0, acc);
                acc = dev::mmac_bf16(a_t1, b_k1, acc);
                prim::wait_lgkmcnt<0>();
                w_my[mh][kw] = dev::pack_bf16x4(dev::mmac_to_contig(acc, r_nl, g_nl));
                prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        // Broadcast W [32, 128] via main_buf.qk.q -> w_frag[2][8]
#pragma unroll
        for (int kw = 0; kw < 2; ++kw) {
            const int kt_own = wave_nl * 2 + kw;
            dev::store_lds_bf16x4(lds.main_buf.qk.q[0 * 16 + r_nl], kt_own * 16 + g_nl * 4, w_my[0][kw]);
            dev::store_lds_bf16x4(lds.main_buf.qk.q[1 * 16 + r_nl], kt_own * 16 + g_nl * 4, w_my[1][kw]);
        }
        __syncthreads();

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

        // 1) Compute V_new = U - W @ H_before (then w_frag dies, freeing 32 VGPRs!)
        prim::vec4_fp32 vnew_reg[2];
        {
            prim::vec4_bf16 w_frag[2][kKTiles];
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
                    w_frag[mh][kt] = dev::load_lds_bf16x4(lds.main_buf.qk.q[mh * 16 + r_nl], kt * 16 + g_nl * 4);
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
                        prim::f32_to_bf16_fast(h_reg[kt][i] * h_sc);
                }
                prim::wait_lgkmcnt<0>();
            }
            {
                const int rh = (wave_nl == 1 || wave_nl == 2) ? 1 : 0;
                const int ch = (wave_nl == 2 || wave_nl == 3) ? 1 : 0;
                dev::store_lds_bf16x4(lds.sq_bf16[rh * 16 + r_nl], ch * 16 + g_nl * 4, dev::pack_bf16x4(aqk_quad));
            }
            __syncthreads();

#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 wh{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
                    const prim::vec4_bf16 b_ht =
                        dev::load_lds_bf16x4(lds.main_buf.ht[wave_nl * 16 + r_nl], kt * 16 + g_nl * 4);
                    if (kt == 3) prim::wait_lgkmcnt<0>();
                    wh = dev::mmac_bf16(w_frag[mh][kt], b_ht, wh);
                }
                prim::wait_lgkmcnt<0>();
                wh = dev::mmac_to_contig(wh, r_nl, g_nl);
                prim::wait_lgkmcnt<0>();
                const float mask_v = ((mh * 16 + r_nl) < valid_kv) ? 1.0F : 0.0F;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    vnew_reg[mh][i] = mask_v * fmaf(-wh[i], h_isc, u_reg[mh][i]);
                }
            }
        }
        __syncthreads();

        // 2) Restore Q_tilde from q_pk[8] -> main_buf.qk.q -> q_frag[2][8], re-stage H_before^T -> O_inter!
        const int tr2 = tid_nl >> 3;
        const int tc0_2 = (tid_nl & 7) * 16;
#pragma unroll
        for (int p2 = 0; p2 < 8; ++p2) {
            lds.main_buf.qk.q[tr2][tc0_2 + 2 * p2 + 0] = static_cast<std::uint16_t>(q_pk[p2] & 0xFFFFu);
            lds.main_buf.qk.q[tr2][tc0_2 + 2 * p2 + 1] = static_cast<std::uint16_t>(q_pk[p2] >> 16);
            if ((p2 & 3) == 3) prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        prim::vec4_fp32 o_acc[2];
        {
            prim::vec4_bf16 q_frag[2][kKTiles];
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
                    q_frag[mh][kt] = dev::load_lds_bf16x4(lds.main_buf.qk.q[mh * 16 + r_nl], kt * 16 + g_nl * 4);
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
                        prim::f32_to_bf16_fast(h_reg[kt][i] * h_sc);
                }
                prim::wait_lgkmcnt<0>();
            }
            __syncthreads();

#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 qh{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
                    const prim::vec4_bf16 b_ht =
                        dev::load_lds_bf16x4(lds.main_buf.ht[wave_nl * 16 + r_nl], kt * 16 + g_nl * 4);
                    if (kt == 3) prim::wait_lgkmcnt<0>();
                    qh = dev::mmac_bf16(q_frag[mh][kt], b_ht, qh);
                }
                prim::wait_lgkmcnt<0>();
                qh = dev::mmac_to_contig(qh, r_nl, g_nl);
                prim::wait_lgkmcnt<0>();
                const int row_i = mh * 16 + r_nl;
                const float gi = (row_i < valid_kv) ? (lds.gamma_init[row_i] * h_isc) : 0.0F;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o_acc[mh][i] = qh[i] * gi;
                }
            }
        }
        __syncthreads();

        // Stage K_tail^T [128][36] from k_pk[8] and V_new^T [64][36] into main_buf.upd
        {
            const float gt = (tr2 < valid_kv) ? lds.gamma_tail[tr2] : 0.0F;
            prim::wait_lgkmcnt<0>();
#pragma unroll
            for (int p2 = 0; p2 < 8; ++p2) {
                const std::uint16_t k0 = static_cast<std::uint16_t>(k_pk[p2] & 0xFFFFu);
                const std::uint16_t k1 = static_cast<std::uint16_t>(k_pk[p2] >> 16);
                lds.main_buf.upd.kt[tc0_2 + 2 * p2 + 0][tr2] =
                    prim::f32_to_bf16_fast(prim::bf16_to_f32(k0) * gt);
                lds.main_buf.upd.kt[tc0_2 + 2 * p2 + 1][tr2] =
                    prim::f32_to_bf16_fast(prim::bf16_to_f32(k1) * gt);
                if ((p2 & 3) == 3) prim::wait_lgkmcnt<0>();
            }
        }
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int row_i = mh * 16 + r_nl;
            const int vc_local = wave_nl * 16 + g_nl * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.main_buf.upd.vt[vc_local + i][row_i] = prim::f32_to_bf16_fast(vnew_reg[mh][i]);
            }
        }
        __syncthreads();

        // Intra-chunk O_acc += A_qk @ V_new
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            prim::vec4_fp32 intra{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int jh = 0; jh < 2; ++jh) {
                const prim::vec4_bf16 a_aqk =
                    dev::load_lds_bf16x4(lds.sq_bf16[mh * 16 + r_nl], jh * 16 + g_nl * 4);
                const prim::vec4_bf16 b_vn =
                    dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave_nl * 16 + r_nl], jh * 16 + g_nl * 4);
                intra = dev::mmac_bf16(a_aqk, b_vn, intra);
            }
            prim::wait_lgkmcnt<0>();
            intra = dev::mmac_to_contig(intra, r_nl, g_nl);
            prim::wait_lgkmcnt<0>();
            o_acc[mh][0] += intra[0];
            o_acc[mh][1] += intra[1];
            o_acc[mh][2] += intra[2];
            o_acc[mh][3] += intra[3];
        }

        // Update state H = gamma_chunk * H + K_tail^T @ V_new
        const float gc = lds.gamma_chunk;
        const prim::vec4_bf16 b_vn0 = dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave_nl * 16 + r_nl], 0 + g_nl * 4);
        const prim::vec4_bf16 b_vn1 = dev::load_lds_bf16x4(lds.main_buf.upd.vt[wave_nl * 16 + r_nl], 16 + g_nl * 4);
        prim::wait_lgkmcnt<0>();
#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            prim::vec4_fp32 h_cur{
                h_reg[kt][0] * gc, h_reg[kt][1] * gc, h_reg[kt][2] * gc, h_reg[kt][3] * gc};
            const prim::vec4_bf16 a_kt0 = dev::load_lds_bf16x4(lds.main_buf.upd.kt[kt * 16 + r_nl], 0 + g_nl * 4);
            const prim::vec4_bf16 a_kt1 = dev::load_lds_bf16x4(lds.main_buf.upd.kt[kt * 16 + r_nl], 16 + g_nl * 4);
            h_cur = dev::mmac_bf16(a_kt0, b_vn0, h_cur);
            h_cur = dev::mmac_bf16(a_kt1, b_vn1, h_cur);
            if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
            h_reg[kt] = h_cur;
        }

        // Emit output O ONLY for query rows u = tau * nh + (nh - 1)!
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int row_u = mh * 16 + r_nl;
            const int tau = row_u / nh;
            const int rem_h = row_u - tau * nh;
            if (row_u < valid_kv && rem_h == nh - 1) {
                const int v_col0 = v_wave0_nl + g_nl * 4;
                auto* op = dev::gptr_mut<std::uint16_t>(p->o_ptr) +
                    ((tok0 + tau) * static_cast<std::int64_t>(nvh) + hv) * 128 + v_col0;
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
            if ((wave >> 1) == hp) {
                const int sub_w = wave & 1;
#pragma unroll
                for (int kt = 0; kt < kKTiles; ++kt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        lds.main_buf.f_buf[sub_w * 16 + dev::mmac_raw_col16(g, i)][kt * 16 + r] =
                            h_reg[kt][i];
                    }
                    if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int base = 0; base < 32 * 128; base += 256) {
                const int idx = base + tid;
                const int v_loc = v_first ? (idx >> 7) : (idx & 31);
                const int k_idx = v_first ? (idx & 127) : (idx >> 5);
                const int v_idx = v_base + hp * 32 + v_loc;
                const std::int64_t off = v_first
                    ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                    : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
                const float val = lds.main_buf.f_buf[v_loc][k_idx];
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

std::size_t gdp_fwd_workspace_bytes(const HcuLaFwdParams* p) noexcept {
    if (p == nullptr || p->topo.num_tokens <= 0) {
        return 0u;
    }
    const HcuLaTopology& t = p->topo;
    const auto tok = static_cast<std::size_t>(t.num_tokens);
    const auto kv_tok = tok * static_cast<std::size_t>(t.householder_steps);
    const auto hq = static_cast<std::size_t>(t.num_query_heads);
    const auto hv = static_cast<std::size_t>(t.num_value_heads);
    const auto dk = static_cast<std::size_t>(t.head_dim_k);
    std::size_t total = 0u;
    if ((p->flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) {
        total += cprim::align_up(tok * hq * dk * 2u);
        total += cprim::align_up(kv_tok * hq * dk * 2u);
    }
    if (p->ckpt_mode == HCU_LA_CKPT_NONE_RECOMPUTE) {
        total += cprim::align_up(kv_tok * hv * HCU_LA_CHUNK_SIZE * 2u);
        total += cprim::align_up(kv_tok * hv * 4u);
    }
    return total;
}

HcuLaStatus launch_gdp_fwd(const HcuLaFwdParams* p, hipStream_t stream) {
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

    GdpFwdArgs args{};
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
    args.d_cu_seqlens = t.d_cu_seqlens;
    args.d_chunk_offsets = t.d_chunk_offsets;
    args.d_cache_indices = t.d_cache_indices;
    args.d_has_init = t.d_has_initial_state;
    args.o_ptr = p->o_ptr;
    args.final_state_ptr = p->final_state_ptr;
    args.saved_f0_ptr = (p->ckpt_mode != HCU_LA_CKPT_NONE_RECOMPUTE) ? p->saved_factor0_ptr : nullptr;
    args.saved_f1_ptr = (p->ckpt_mode != HCU_LA_CKPT_NONE_RECOMPUTE)
        ? static_cast<float*>(p->saved_factor1_ptr)
        : nullptr;
    args.saved_h_ptr = (p->ckpt_mode == HCU_LA_CKPT_FULL_WITH_H) ? p->saved_h_ptr : nullptr;

    const std::int64_t min_slot = static_cast<std::int64_t>(t.num_value_heads) * 16384LL;
    args.state_slot_stride = (t.state_slot_stride_elems > 0) ? t.state_slot_stride_elems : min_slot;
    args.num_state_slots = t.num_state_slots;
    args.nh = t.householder_steps;
    args.cq = kVirtualChunk / args.nh;
    args.per_seq_tokens = (t.is_varlen == 0 && t.batch_size > 0) ? (t.num_tokens / t.batch_size) : 0;
    args.num_sequences = t.num_sequences;
    args.total_chunks = cprim::derive_chunks(t, args.cq);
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
    hipLaunchKernelGGL(gdp_fwd_chunk32_kernel, grid, block, 0, stream, args);
    return (hipGetLastError() == hipSuccess) ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_HIP_ERROR;
}

}  // namespace hcu_la::ops::gdp::gfx938
