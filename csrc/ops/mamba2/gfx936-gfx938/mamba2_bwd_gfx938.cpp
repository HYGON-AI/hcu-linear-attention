// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Native Mamba-2 SSD Backward Engine (C=32, K in {64, 128}, V in {64, 128})
// for gfx936 (80 CU) and gfx938 (64 CU).
//
// 3-Stage Zero-Atomic Deterministic Pipeline (<= 21.0 KiB LDS -> 3 CTAs/CU; 0 spills; 0 scratch):
//   - Stage 1 (`mamba2_bwd_fwd_h_kernel`, launched when ckpt_mode != FULL_WITH_H):
//       Split-V forward state replay in full FP32 registers -> writes BF16 H_before to ws_h_ckpt.
//   - Stage 2 (`mamba2_bwd_rev_dh_kernel`, `V/16` waves/CTA = 16 V-cols/wave, 0 `vp` loop!):
//       Reverse state scan carrying full FP32 dH across chunks, computing exact dV, dBeta, dZ,
//       telescopic reverse-suffix dG, dH0, and per-value-head dQ_hv + dK_hv into workspace.
//   - Stage 3 (`mamba2_bwd_epilogue_qk_kernel`, 0 B LDS, 40 waves/CU + optional 0-LDS `dd_skip`):
//       Chunk-parallel GQA reduction across hv -> hq for dQ and dK with optional L2Norm VJP.

#include "ops/mamba2/gfx936-gfx938/mamba2_common_gfx938.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace hcu_la::ops::mamba2::gfx938 {
namespace {

namespace prim = ::flashqla::gfx938::prim;
namespace dev = cprim::dev;

struct Mamba2BwdArgs {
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
    const float* d_skip_ptr;
    const void* z_gate_ptr;
    const std::int64_t* d_cu_seqlens;
    const std::int64_t* d_chunk_offsets;

    void* h_ckpt_ptr;       // BF16 [chunks, Hv, K/V, V/K]
    void* qk_hv_ptr;        // 16,384 B per (chunk, hv): FP32 (K=64) or Q15 int16 (K=128) dq_hv + dk_hv
    float* qk_scale_ptr;    // 2 floats (dq_scale, dk_scale) per (chunk, hv) when K=128
    void* dq_ptr;
    void* dk_ptr;
    void* dv_ptr;
    float* dg_ptr;
    float* dbeta_ptr;
    void* dz_ptr;
    float* dd_skip_ptr;
    float* dh0_ptr;

    int per_seq_tokens;
    int num_sequences;
    int total_chunks;
    std::int16_t num_query_heads;
    std::int16_t num_value_heads;
    std::int16_t gva;
    std::uint8_t is_varlen;
    std::uint8_t dqkv_is_fp32;
    std::uint8_t dt_bias_is_bf16;
    std::uint8_t gating_fp32;
    std::uint8_t d_skip_per_channel;
    std::uint32_t flags;
    float scale;
    float l2norm_eps;
    float sp_beta;
    float inv_sp_beta;
    float sp_thresh;
    float lower_bound;
};

template <typename ArgsLdsPtr>
__device__ __forceinline__ void eval_mamba2_g_and_grad(
    ArgsLdsPtr p, std::int64_t tok_idx, int hv, float& g_l2_out, float& dg_mult_out) {
#pragma clang fp contract(off)
    const std::uint32_t fl = p->flags;
    const std::int64_t off = tok_idx * static_cast<std::int64_t>(p->num_value_heads) + hv;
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
__device__ __forceinline__ void eval_mamba2_beta_and_grad(
    ArgsLdsPtr p, std::int64_t tok_idx, int hv, float& beta_out, float& dbeta_mult_out) {
#pragma clang fp contract(off)
    const std::uint32_t fl = p->flags;
    const void* bsrc = ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u && p->raw_b_ptr != nullptr)
        ? p->raw_b_ptr
        : p->beta_ptr;
    if (bsrc == nullptr) {
        beta_out = 1.0F;
        dbeta_mult_out = 0.0F;
        return;
    }
    const std::int64_t off = tok_idx * static_cast<std::int64_t>(p->num_value_heads) + hv;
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

template <int HeadDimK>
__device__ __forceinline__ void load_qk_norm_lds_256(
    const void* src_ptr,
    std::int64_t tok0,
    int valid_rows,
    int num_heads,
    int head_idx,
    bool do_l2norm,
    float eps,
    std::uint16_t (&dst)[32][dev::kPadBf16<HeadDimK>],
    int tid_low256) {
#pragma clang fp contract(off)
    if (tid_low256 >= 256) return;
    const int row = tid_low256 >> 3;
    const int sub = tid_low256 & 7;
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
        for (int e = 0; e < kElems; ++e) vals[e] = 0.0F;
    }
    float mul = (row < valid_rows) ? 1.0F : 0.0F;
    if (do_l2norm) {
        sq += prim::dpp_quad_swap_1_f32(sq);
        sq += prim::dpp_quad_swap_2_f32(sq);
        sq += prim::shfl_swap_f32<4>(sq);
        prim::wait_lgkmcnt<0>();
        if (row < valid_rows) {
            mul = dev::rsqrt_exact(sq + eps);
        }
    }
    const int c0 = sub * kElems;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
        dst[row][c0 + e] = prim::f32_to_bf16_fast(vals[e] * mul);
        if (e == 7) prim::wait_lgkmcnt<0>();
    }
}

// ============================================================================
// Stage 1: Split-V Forward State Replay -> BF16 H_before in h_ckpt_ptr
// ============================================================================
template <int HeadDimK>
struct Mamba2BwdStage1Lds {
    static constexpr int kPadK = dev::kPadBf16<HeadDimK>;
    union {
        std::uint16_t k_rm[32][kPadK];
        struct {
            std::uint16_t kt[HeadDimK][36];
            std::uint16_t vt[64][36];
        } upd;
    } buf;
    float g_l2[32];
    float gamma_tail[32];
    float beta_val[32];
    float gamma_chunk;
    Mamba2BwdArgs args;
};

template <int HeadDimK, int HeadDimV>
__global__ __launch_bounds__(256, 3)
void mamba2_bwd_fwd_h_kernel(Mamba2BwdArgs args_in) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    constexpr int kKTiles = HeadDimK / 16;
    constexpr int kVSub = 64;
    constexpr int kKElemsPerThr = HeadDimK / 8;

    __shared__ Mamba2BwdStage1Lds<HeadDimK> lds;
    static_assert(sizeof(lds) <= 21504u, "Stage1 LDS <= 21,504 B");

    const int tid = static_cast<int>(threadIdx.x);
    const auto* p = dev::stage_args_lds(lds.args, args_in, tid);

    const int v_panel = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int seq_hv = prim::readfirstlane(static_cast<int>(blockIdx.y));
    const int nvh = prim::readfirstlane(static_cast<int>(p->num_value_heads));
    const int seq = prim::readfirstlane(seq_hv / nvh);
    const int hv = prim::readfirstlane(seq_hv - seq * nvh);
    const int hq = prim::readfirstlane(hv / static_cast<int>(p->gva));
    const int v_base = v_panel * kVSub;
    if (seq >= p->num_sequences || v_base >= HeadDimV) return;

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
    const bool do_l2norm = (fl & HCU_LA_FLAG_USE_QK_L2NORM) != 0u;

    prim::vec4_fp32 h_reg[kKTiles];
#pragma unroll
    for (int kt = 0; kt < kKTiles; ++kt) {
        h_reg[kt] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
    }
    if (p->init_state_ptr != nullptr) {
        const std::int64_t head_base =
            (static_cast<std::int64_t>(seq) * nvh + hv) * HeadDimK * HeadDimV;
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

        auto* hc = dev::gptr_mut<std::uint16_t>(p->h_ckpt_ptr) +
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
                hc[off] = prim::f32_to_bf16_fast(h_reg[kt][i]);
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        }

        if (tid_nl < 32) {
            float gl2 = 0.0F, dgm = 1.0F, bv = 0.0F, dbm = 0.0F;
            if (tid_nl < valid_rows) {
                eval_mamba2_g_and_grad(p, tok0 + tid_nl, hv, gl2, dgm);
                eval_mamba2_beta_and_grad(p, tok0 + tid_nl, hv, bv, dbm);
            }
            lds.g_l2[tid_nl] = gl2;
            lds.beta_val[tid_nl] = bv;
        }
        load_qk_norm_lds_256<HeadDimK>(
            p->k_ptr, tok0, valid_rows, p->num_query_heads, hq,
            do_l2norm, p->l2norm_eps, lds.buf.k_rm, tid_nl);
        __syncthreads();

        if (tid_nl < 32) {
            float acc_all = 0.0F;
            for (int m = 0; m < valid_rows; ++m) acc_all += lds.g_l2[m];
            lds.gamma_chunk = dev::hw_exp2(acc_all);
            float acc_tail = 0.0F;
            for (int m = tid_nl + 1; m < valid_rows; ++m) acc_tail += lds.g_l2[m];
            lds.gamma_tail[tid_nl] = (tid_nl < valid_rows) ? dev::hw_exp2(acc_tail) : 0.0F;
        }

        const int thr_row = tid_nl >> 3;
        const int thr_sub = tid_nl & 7;
        std::uint16_t k_saved[kKElemsPerThr];
#pragma unroll
        for (int e = 0; e < kKElemsPerThr; ++e) {
            k_saved[e] = lds.buf.k_rm[thr_row][thr_sub * kKElemsPerThr + e];
            if (e == 7) prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        const float gt = (thr_row < valid_rows) ? lds.gamma_tail[thr_row] : 0.0F;
        prim::wait_lgkmcnt<0>();
#pragma unroll
        for (int e = 0; e < kKElemsPerThr; ++e) {
            lds.buf.upd.kt[thr_sub * kKElemsPerThr + e][thr_row] =
                prim::f32_to_bf16_fast(prim::bf16_to_f32(k_saved[e]) * gt);
            if (e == 7) prim::wait_lgkmcnt<0>();
        }

        const int v_c0 = thr_sub * 8;
        const float bv = (thr_row < valid_rows) ? lds.beta_val[thr_row] : 0.0F;
        prim::wait_lgkmcnt<0>();
        if (thr_row < valid_rows) {
            const auto* vp = dev::gptr_const<std::uint16_t>(p->v_ptr) +
                ((tok0 + thr_row) * static_cast<std::int64_t>(nvh) + hv) * HeadDimV + v_base + v_c0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                lds.buf.upd.vt[v_c0 + e][thr_row] =
                    prim::f32_to_bf16_fast(prim::bf16_to_f32(vp[e]) * bv);
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) lds.buf.upd.vt[v_c0 + e][thr_row] = 0u;
        }
        __syncthreads();

        const float gc = lds.gamma_chunk;
        const prim::vec4_bf16 b_vt0 = dev::load_lds_bf16x4(lds.buf.upd.vt[wave_nl * 16 + r_nl], 0 + g_nl * 4);
        const prim::vec4_bf16 b_vt1 = dev::load_lds_bf16x4(lds.buf.upd.vt[wave_nl * 16 + r_nl], 16 + g_nl * 4);
        prim::wait_lgkmcnt<0>();
#pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            prim::vec4_fp32 h_cur{
                h_reg[kt][0] * gc, h_reg[kt][1] * gc, h_reg[kt][2] * gc, h_reg[kt][3] * gc};
            const prim::vec4_bf16 a_kt0 = dev::load_lds_bf16x4(lds.buf.upd.kt[kt * 16 + r_nl], 0 + g_nl * 4);
            const prim::vec4_bf16 a_kt1 = dev::load_lds_bf16x4(lds.buf.upd.kt[kt * 16 + r_nl], 16 + g_nl * 4);
            h_cur = dev::mmac_bf16(a_kt0, b_vt0, h_cur);
            h_cur = dev::mmac_bf16(a_kt1, b_vt1, h_cur);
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
// Stage 2: Reverse dH Scan (`V/16` waves/CTA = 16 V-cols/wave -> 0 `vp` loop!)
//   - V=128: 512 threads (8 waves), V=64: 256 threads (4 waves)
//   - Each lane holds ONLY `dh_reg[kKTiles]` (16 or 32 VGPRs) + 16-col V slice!
// ============================================================================
template <int HeadDimK>
struct Mamba2BwdStage2Lds {
    static constexpr int kPadK = dev::kPadBf16<HeadDimK>;
    union {
        struct {
            std::uint16_t q[32][kPadK];     // <= 8,448 B
            std::uint16_t k[32][kPadK];     // <= 8,448 B
        } qk;
        std::uint16_t h_t[64][kPadK];       // <= 16,896 B (64-col half-panel of H_before^T / dH_after^T)
        std::uint16_t h_k[HeadDimK][68];    // <= 17,408 B (64-col half-panel of H_before / dH_after or K/Q^T)
        struct {
            std::uint16_t dy[32][68];       //   4,352 B (64-col half-panel of dy)
            std::uint16_t vt[32][68];       //   4,352 B (64-col half-panel of v_tilde)
            std::uint16_t dy_t[64][36];     //   4,608 B (dy^T [64, 32])
            std::uint16_t vt_t[64][36];     //   4,608 B (vt^T [64, 32])
        } pv;                               //  17,920 B
        float f_buf[32][129];               //  16,512 B (FP32 staging for Q15/dG reduction)
    } main_buf;                             //  17,920 B
    std::uint16_t m_sq[32][36];             //   2,304 B
    float g_l2[32];                         //     128 B
    float dg_mult[32];                      //     128 B
    float gamma_init[32];                   //     128 B (reused for dg_diff at chunk end)
    float gamma_tail[32];                   //     128 B
    float beta_val[32];                     //     128 B
    float dbeta_mult[32];                   //     128 B
    float dbeta_acc[32];                    //     128 B
    float wave_red[8];                      //      32 B
    std::int64_t seq_tok0;                  //       8 B
    int seq_tokens;                         //       4 B
    int chunk0;                             //       4 B
    int seq;                                //       4 B
    int hv;                                 //       4 B
    float gamma_chunk;                      //       4 B
    Mamba2BwdArgs args;
};

template <int HeadDimK, int HeadDimV>
__global__ __launch_bounds__((HeadDimV == 128 ? 512 : 256), (HeadDimV == 128 ? 4 : 3))
void mamba2_bwd_rev_dh_kernel(Mamba2BwdArgs args_in) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    constexpr int kWaves = HeadDimV / 16;          // 4 or 8
    constexpr int kThreads = kWaves * 64;          // 256 or 512
    constexpr int kHalfPanels = HeadDimV / 64;     // 1 or 2
    constexpr int kKTiles = HeadDimK / 16;         // 4 or 8
    // Distribute K-tiles across waves for dq/dk accumulation (1 K-tile/wave when kWaves>=kKTiles; 2 when K=128,V=64)
    constexpr int kActiveKWaves = (kWaves < kKTiles) ? kWaves : kKTiles;
    constexpr int kKTilesPerWave = kKTiles / kActiveKWaves;  // 1 or 2
    constexpr int kQKElemsPerThr = (32 * HeadDimK) / kThreads;  // 4, 8, or 16

    __shared__ Mamba2BwdStage2Lds<HeadDimK> lds;
    static_assert(sizeof(lds) <= 21504u, "Stage2 LDS <= 21,504 B");

    const int tid = static_cast<int>(threadIdx.x);
    const auto* p = dev::stage_args_lds(lds.args, args_in, tid);

    const int seq_hv = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int nvh0 = prim::readfirstlane(static_cast<int>(p->num_value_heads));
    const int seq0 = prim::readfirstlane(seq_hv / nvh0);
    const int hv0 = prim::readfirstlane(seq_hv - seq0 * nvh0);
    if (seq0 >= p->num_sequences) return;

    std::int64_t seq_tok0_init = 0;
    int seq_tokens_init = 0, chunk0_init = 0, seq_chunks = 0;
    dev::locate_seq(
        p->is_varlen, kChunkSize, p->per_seq_tokens, p->num_sequences,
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

    // Each lane holds ONLY its own 16-col V strip of dH [HeadDimK, 16]: 16 or 32 VGPRs!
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
            (static_cast<std::int64_t>(seq0) * nvh0 + hv0) * HeadDimK * HeadDimV;
#pragma unroll 1
        for (int sp = 0; sp < kWaves / 2; ++sp) {
#pragma unroll 1
            for (int base = 0; base < 32 * HeadDimK; base += kThreads) {
                const int idx = base + tid;
                const int v_loc = vf0 ? (idx / HeadDimK) : (idx & 31);
                const int k_idx = vf0 ? (idx & (HeadDimK - 1)) : (idx >> 5);
                const int v_idx = sp * 32 + v_loc;
                const std::int64_t off = vf0
                    ? (static_cast<std::int64_t>(v_idx) * HeadDimK + k_idx)
                    : (static_cast<std::int64_t>(k_idx) * HeadDimV + v_idx);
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

    constexpr int qk_thr_per_row = kThreads / 32;  // 8 or 16

#pragma unroll 1
    for (int lc = seq_chunks - 1; lc >= 0; --lc) {
        int tid_nl = dev::no_licm(tid);
        int wave = prim::readfirstlane(tid_nl >> 6);
        int lane = tid_nl & 63;
        int r = lane & 15;
        int g = lane >> 4;
        int v_wave0 = wave * 16;
        int qk_row = tid_nl / qk_thr_per_row;
        int qk_c0 = (tid_nl & (qk_thr_per_row - 1)) * kQKElemsPerThr;

        const int nvh = prim::readfirstlane(static_cast<int>(p->num_value_heads));
        const int hv = prim::readfirstlane(lds.hv);
        const int chunk_id = prim::readfirstlane(lds.chunk0) + lc;
        const std::int64_t seq_tok0 =
            static_cast<std::int64_t>(prim::readfirstlane_u64(static_cast<std::uint64_t>(lds.seq_tok0)));
        const int seq_tokens = prim::readfirstlane(lds.seq_tokens);
        const std::int64_t tok0 = seq_tok0 + static_cast<std::int64_t>(lc) * kChunkSize;
        const int rem = seq_tokens - lc * kChunkSize;
        const int valid_rows = (rem < kChunkSize) ? rem : kChunkSize;
        const std::size_t slot_idx = static_cast<std::size_t>(chunk_id) * static_cast<std::size_t>(nvh) + hv;
        auto* slot_bytes = dev::gptr_mut<std::uint8_t>(p->qk_hv_ptr) + slot_idx * 16384u;
        auto* q_hat_slot = reinterpret_cast<__attribute__((address_space(1))) std::uint16_t*>(slot_bytes);
        auto* k_hat_slot = reinterpret_cast<__attribute__((address_space(1))) std::uint16_t*>(slot_bytes + 8192u);

        if (tid_nl < 32) {
            float gl2 = 0.0F, dgm = 1.0F, bv = 0.0F, dbm = 0.0F;
            if (tid_nl < valid_rows) {
                eval_mamba2_g_and_grad(p, tok0 + tid_nl, hv, gl2, dgm);
                eval_mamba2_beta_and_grad(p, tok0 + tid_nl, hv, bv, dbm);
            }
            lds.g_l2[tid_nl] = gl2;
            lds.dg_mult[tid_nl] = dgm;
            lds.beta_val[tid_nl] = bv;
            lds.dbeta_mult[tid_nl] = dbm;
            lds.dbeta_acc[tid_nl] = 0.0F;
        }
        {
            const int hq = hv / static_cast<int>(p->gva);
            const bool do_l2 = (p->flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u;
            load_qk_norm_lds_256<HeadDimK>(
                p->q_ptr, tok0, valid_rows, p->num_query_heads, hq,
                do_l2, p->l2norm_eps, lds.main_buf.qk.q, tid_nl);
            load_qk_norm_lds_256<HeadDimK>(
                p->k_ptr, tok0, valid_rows, p->num_query_heads, hq,
                do_l2, p->l2norm_eps, lds.main_buf.qk.k, tid_nl);
        }
        __syncthreads();

        if (tid_nl < 32) {
            float acc_i = 0.0F;
            for (int m = 0; m <= tid_nl; ++m) acc_i += lds.g_l2[m];
            lds.gamma_init[tid_nl] = (tid_nl < valid_rows) ? dev::hw_exp2(acc_i) : 0.0F;
            float acc_t = 0.0F;
            for (int m = tid_nl + 1; m < valid_rows; ++m) acc_t += lds.g_l2[m];
            lds.gamma_tail[tid_nl] = (tid_nl < valid_rows) ? dev::hw_exp2(acc_t) : 0.0F;
            if (tid_nl == valid_rows - 1) {
                lds.gamma_chunk = dev::hw_exp2(acc_i);
            }
        }

        // Stage Q_hat & K_hat into L2-hot per-chunk slot_bytes (0 q_pk/k_pk VGPRs live across chunk!)
#pragma unroll 1
        for (int e = 0; e < kQKElemsPerThr; ++e) {
            q_hat_slot[qk_row * HeadDimK + qk_c0 + e] = lds.main_buf.qk.q[qk_row][qk_c0 + e];
            k_hat_slot[qk_row * HeadDimK + qk_c0 + e] = lds.main_buf.qk.k[qk_row][qk_c0 + e];
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        // Compute causal M[i, j] = sc * Gamma[i, j] * (Q_hat @ K_hat^T)[i, j] directly from main_buf.qk!
        {
            const int sub_w = wave & 3;
            const int q_half = (sub_w == 1 || sub_w == 2) ? 1 : 0;
            const int k_half = (sub_w >= 2) ? 1 : 0;
            prim::vec4_fp32 s_acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const prim::vec4_bf16 a_q =
                    dev::load_lds_bf16x4(lds.main_buf.qk.q[q_half * 16 + r], kt * 16 + g * 4);
                const prim::vec4_bf16 b_k =
                    dev::load_lds_bf16x4(lds.main_buf.qk.k[k_half * 16 + r], kt * 16 + g * 4);
                if ((kt & 1) == 1) prim::wait_lgkmcnt<0>();
                s_acc = dev::mmac_bf16(a_q, b_k, s_acc);
            }
            s_acc = dev::mmac_to_contig(s_acc, r, g);
            prim::wait_lgkmcnt<0>();
            const int row_i = q_half * 16 + r;
            const int col_j0 = k_half * 16 + g * 4;
            const float sc_m = p->scale;
            prim::vec4_fp32 s_quad{0.0F, 0.0F, 0.0F, 0.0F};
            if (wave < 3 && row_i < valid_rows) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int col_j = col_j0 + i;
                    if (col_j <= row_i && col_j < valid_rows) {
                        float g_sum = 0.0F;
                        for (int m = col_j + 1; m <= row_i; ++m) g_sum += lds.g_l2[m];
                        s_quad[i] = sc_m * s_acc[i] * dev::hw_exp2(g_sum);
                    }
                }
            }
            if (wave < 4) {
                dev::store_lds_bf16x4(lds.m_sq[row_i], col_j0, dev::pack_bf16x4(s_quad));
            }
        }
        __syncthreads();

        const auto* hc_base = dev::gptr_const<std::uint16_t>(p->h_ckpt_ptr) +
            (static_cast<std::int64_t>(chunk_id) * nvh + hv) * HeadDimK * HeadDimV;
        prim::vec4_fp32 y_my[2];
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) y_my[mh] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};

        // Optional y_ssm reconstruction when z_gate is active (main_buf.qk.q still holds Q_hat!)
        if (prim::readfirstlane(p->z_gate_ptr != nullptr ? 1 : 0) != 0) {
#pragma unroll 1
            for (int wp2 = 0; wp2 < kWaves / 2; ++wp2) {
                const bool vf_z = (p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
                if ((wave >> 1) == wp2) {
                    const int w_loc = wave & 1;
#pragma unroll 1
                    for (int kt = 0; kt < kKTiles; ++kt) {
                        const int k_idx = kt * 16 + r;
#pragma unroll 1
                        for (int i = 0; i < 4; ++i) {
                            const int v_idx = v_wave0 + dev::mmac_raw_col16(g, i);
                            const std::int64_t off = vf_z
                                ? (static_cast<std::int64_t>(v_idx) * HeadDimK + k_idx)
                                : (static_cast<std::int64_t>(k_idx) * HeadDimV + v_idx);
                            lds.main_buf.qk.k[w_loc * 16 + dev::mmac_raw_col16(g, i)][k_idx] = hc_base[off];
                        }
                        prim::wait_lgkmcnt<0>();
                    }
                }
                __syncthreads();
                const int w_loc = wave & 1;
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
                        const float gi = ((mh * 16 + r) < valid_rows) ? (p->scale * lds.gamma_init[mh * 16 + r]) : 0.0F;
                        y_my[mh] = prim::vec4_fp32{acc[0] * gi, acc[1] * gi, acc[2] * gi, acc[3] * gi};
                    }
                }
                __syncthreads();
            }
        }

        // Compute dy_rm[2], vt_rm[2], dy_t_my[2], vt_t_my[2], write dZ (if has_z), and accumulate P = dy @ V_tilde^T!
        prim::vec4_bf16 dy_rm[2], vt_rm[2], dy_t_my[2], vt_t_my[2];
        prim::vec4_fp32 p_acc{0.0F, 0.0F, 0.0F, 0.0F};

#pragma unroll 1
        for (int hp = 0; hp < kHalfPanels; ++hp) {
            const int hp_my = wave >> 2;
            const int sub_w = wave & 3;
            if (hp_my == hp) {
#pragma unroll 1
                for (int mh = 0; mh < 2; ++mh) {
                    const int row_i = mh * 16 + r;
                    const int vc_loc = sub_w * 16 + g * 4;
                    const int vc_glob = v_wave0 + g * 4;
                    const float bv = (row_i < valid_rows) ? lds.beta_val[row_i] : 0.0F;
                    if (row_i < valid_rows) {
                        const auto* vp_g = dev::gptr_const<std::uint16_t>(p->v_ptr) +
                            ((tok0 + row_i) * static_cast<std::int64_t>(nvh) + hv) * HeadDimV + vc_glob;
#pragma unroll 1
                        for (int i = 0; i < 4; ++i) {
                            const std::uint16_t vb = prim::f32_to_bf16_fast(prim::bf16_to_f32(vp_g[i]) * bv);
                            lds.main_buf.pv.vt[row_i][vc_loc + i] = vb;
                            lds.main_buf.pv.vt_t[vc_loc + i][row_i] = vb;
                        }
                    } else {
#pragma unroll 1
                        for (int i = 0; i < 4; ++i) {
                            lds.main_buf.pv.vt[row_i][vc_loc + i] = 0u;
                            lds.main_buf.pv.vt_t[vc_loc + i][row_i] = 0u;
                        }
                    }
                    prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();

            if (prim::readfirstlane(p->z_gate_ptr != nullptr ? 1 : 0) != 0) {
#pragma unroll
                for (int mh = 0; mh < 2; ++mh) {
                    prim::vec4_fp32 intra{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                    for (int jh = 0; jh < 2; ++jh) {
                        intra = dev::mmac_bf16(
                            dev::load_lds_bf16x4(lds.m_sq[mh * 16 + r], jh * 16 + g * 4),
                            dev::load_lds_bf16x4(lds.main_buf.pv.vt_t[sub_w * 16 + r], jh * 16 + g * 4),
                            intra);
                    }
                    prim::wait_lgkmcnt<0>();
                    intra = dev::mmac_to_contig(intra, r, g);
                    prim::wait_lgkmcnt<0>();
                    if (hp_my == hp) {
                        y_my[mh][0] += intra[0];
                        y_my[mh][1] += intra[1];
                        y_my[mh][2] += intra[2];
                        y_my[mh][3] += intra[3];
                    }
                }
            }

            if (hp_my == hp) {
                const bool has_z_loc = (p->z_gate_ptr != nullptr);
                const bool has_d_loc = (p->d_skip_ptr != nullptr);
                const int d_per_ch_loc = static_cast<int>(p->d_skip_per_channel);
                const float d_head_scalar = (has_d_loc && d_per_ch_loc == 0)
                    ? dev::gptr_const<float>(p->d_skip_ptr)[hv]
                    : 0.0F;
#pragma unroll
                for (int mh = 0; mh < 2; ++mh) {
                    const int row_i = mh * 16 + r;
                    const int vc_loc = sub_w * 16 + g * 4;
                    const int vc_glob = v_wave0 + g * 4;
                    if (row_i < valid_rows) {
                        const std::int64_t off =
                            ((tok0 + row_i) * static_cast<std::int64_t>(nvh) + hv) * HeadDimV + vc_glob;
                        const auto* dop = dev::gptr_const<std::uint16_t>(p->dout_ptr) + off;
                        const auto* vp_g = dev::gptr_const<std::uint16_t>(p->v_ptr) + off;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float do_val = prim::bf16_to_f32(dop[i]);
                            float dy_val = do_val;
                            if (has_z_loc) {
                                const float z = prim::bf16_to_f32(
                                    dev::gptr_const<std::uint16_t>(p->z_gate_ptr)[off + i]);
                                float y_tot = y_my[mh][i];
                                if (has_d_loc) {
                                    const float dsk = (d_per_ch_loc != 0)
                                        ? dev::gptr_const<float>(p->d_skip_ptr)[static_cast<std::int64_t>(hv) * HeadDimV + vc_glob + i]
                                        : d_head_scalar;
                                    y_tot = fmaf(dsk, prim::bf16_to_f32(vp_g[i]), y_tot);
                                }
                                const float sig = dev::sigmoid_f32(z);
                                dy_val = do_val * (z * sig);
                                if (p->dz_ptr != nullptr) {
                                    dev::gptr_mut<std::uint16_t>(p->dz_ptr)[off + i] =
                                        prim::f32_to_bf16_fast(do_val * y_tot * sig * fmaf(z, 1.0F - sig, 1.0F));
                                }
                            }
                            const std::uint16_t dy_b = prim::f32_to_bf16_fast(dy_val);
                            lds.main_buf.pv.dy[row_i][vc_loc + i] = dy_b;
                            lds.main_buf.pv.dy_t[vc_loc + i][row_i] = dy_b;
                        }
                    } else {
#pragma unroll 1
                        for (int i = 0; i < 4; ++i) {
                            lds.main_buf.pv.dy[row_i][vc_loc + i] = 0u;
                            lds.main_buf.pv.dy_t[vc_loc + i][row_i] = 0u;
                        }
                    }
                    prim::wait_lgkmcnt<0>();
                }
            }
            __syncthreads();

            {
                const int rh = (sub_w == 1 || sub_w == 2) ? 1 : 0;
                const int ch = (sub_w >= 2) ? 1 : 0;
#pragma unroll
                for (int vt = 0; vt < 4; ++vt) {
                    p_acc = dev::mmac_bf16(
                        dev::load_lds_bf16x4(lds.main_buf.pv.dy[rh * 16 + r], vt * 16 + g * 4),
                        dev::load_lds_bf16x4(lds.main_buf.pv.vt[ch * 16 + r], vt * 16 + g * 4),
                        p_acc);
                }
                prim::wait_lgkmcnt<0>();
            }
            if (hp_my == hp) {
#pragma unroll
                for (int mh = 0; mh < 2; ++mh) {
                    dy_rm[mh] = dev::load_lds_bf16x4(lds.main_buf.pv.dy[mh * 16 + r], sub_w * 16 + g * 4);
                    vt_rm[mh] = dev::load_lds_bf16x4(lds.main_buf.pv.vt[mh * 16 + r], sub_w * 16 + g * 4);
                    dy_t_my[mh] = dev::load_lds_bf16x4(lds.main_buf.pv.dy_t[sub_w * 16 + r], mh * 16 + g * 4);
                    vt_t_my[mh] = dev::load_lds_bf16x4(lds.main_buf.pv.vt_t[sub_w * 16 + r], mh * 16 + g * 4);
                }
                prim::wait_lgkmcnt<0>();
            }
            __syncthreads();
        }

        // Transpose M -> M^T in lds.m_sq (reload M from m_sq first -> 0 s_quad_reg VGPRs!)
        {
            prim::vec4_bf16 s_bf{0u, 0u, 0u, 0u};
            if (wave < 3) {
                const int q_half = (wave == 1 || wave == 2) ? 1 : 0;
                const int k_half = (wave == 2) ? 1 : 0;
                s_bf = dev::load_lds_bf16x4(lds.m_sq[q_half * 16 + r], k_half * 16 + g * 4);
            }
            prim::wait_lgkmcnt<0>();
            __syncthreads();
            for (int idx = tid_nl; idx < 32 * 36; idx += kThreads) (&lds.m_sq[0][0])[idx] = 0u;
            __syncthreads();
            if (wave < 3) {
                const int q_half = (wave == 1 || wave == 2) ? 1 : 0;
                const int k_half = (wave == 2) ? 1 : 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lds.m_sq[k_half * 16 + g * 4 + i][q_half * 16 + r] = s_bf[i];
                }
            }
        }
        __syncthreads();

        prim::vec4_fp32 dv_my[2];
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int ih = 0; ih < 2; ++ih) {
                acc = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.m_sq[mh * 16 + r], ih * 16 + g * 4),
                    dy_t_my[ih],
                    acc);
            }
            prim::wait_lgkmcnt<0>();
            dv_my[mh] = dev::mmac_to_contig(acc, r, g);
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        // Restore K_hat into main_buf.qk.q, stream dH_after^T 32 V-cols at a time through main_buf.qk.k -> dv_my += gamma_tail * (K_hat @ dH_after)!
#pragma unroll 1
        for (int e = 0; e < kQKElemsPerThr; ++e) {
            lds.main_buf.qk.q[qk_row][qk_c0 + e] = k_hat_slot[qk_row * HeadDimK + qk_c0 + e];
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
                    const float gt = ((mh * 16 + r) < valid_rows) ? (lds.gamma_tail[mh * 16 + r] * dh_isc) : 0.0F;
                    dv_my[mh][0] = fmaf(acc[0], gt, dv_my[mh][0]);
                    dv_my[mh][1] = fmaf(acc[1], gt, dv_my[mh][1]);
                    dv_my[mh][2] = fmaf(acc[2], gt, dv_my[mh][2]);
                    dv_my[mh][3] = fmaf(acc[3], gt, dv_my[mh][3]);
                }
            }
            __syncthreads();
        }

        // Stage dv_my into f_buf so dV & dBeta writeback stays rolled (-1.5 KiB .text on gfx936!)
        __syncthreads();
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int row_i = mh * 16 + r;
            const int vc_glob = v_wave0 + g * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.main_buf.f_buf[row_i][vc_glob + i] = dv_my[mh][i];
            }
        }
        __syncthreads();
        {
            const bool has_d_loc = (p->d_skip_ptr != nullptr);
            const int d_per_ch_loc = static_cast<int>(p->d_skip_per_channel);
            const float d_head_scalar = (has_d_loc && d_per_ch_loc == 0)
                ? dev::gptr_const<float>(p->d_skip_ptr)[hv]
                : 0.0F;
#pragma unroll 1
            for (int mh = 0; mh < 2; ++mh) {
                const int row_i = mh * 16 + r;
                const int vc_glob = v_wave0 + g * 4;
                const std::uint64_t dy_bits = (mh == 0)
                    ? (static_cast<std::uint64_t>(dy_rm[0][0]) |
                       (static_cast<std::uint64_t>(dy_rm[0][1]) << 16) |
                       (static_cast<std::uint64_t>(dy_rm[0][2]) << 32) |
                       (static_cast<std::uint64_t>(dy_rm[0][3]) << 48))
                    : (static_cast<std::uint64_t>(dy_rm[1][0]) |
                       (static_cast<std::uint64_t>(dy_rm[1][1]) << 16) |
                       (static_cast<std::uint64_t>(dy_rm[1][2]) << 32) |
                       (static_cast<std::uint64_t>(dy_rm[1][3]) << 48));
                float db_part = 0.0F;
                if (row_i < valid_rows) {
                    const std::int64_t off =
                        ((tok0 + row_i) * static_cast<std::int64_t>(nvh) + hv) * HeadDimV + vc_glob;
                    const auto* vp_g = dev::gptr_const<std::uint16_t>(p->v_ptr) + off;
                    auto* dv_g = dev::gptr_mut<std::uint16_t>(p->dv_ptr) + off;
                    const float bv = lds.beta_val[row_i];
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        const float dv_v = lds.main_buf.f_buf[row_i][vc_glob + i];
                        const float vf = prim::bf16_to_f32(vp_g[i]);
                        db_part = fmaf(dv_v, vf, db_part);
                        float dv_out = bv * dv_v;
                        if (has_d_loc) {
                            const float dsk = (d_per_ch_loc != 0)
                                ? dev::gptr_const<float>(p->d_skip_ptr)[static_cast<std::int64_t>(hv) * HeadDimV + vc_glob + i]
                                : d_head_scalar;
                            const std::uint16_t dy_b =
                                static_cast<std::uint16_t>((dy_bits >> (i * 16)) & 0xFFFFu);
                            dv_out = fmaf(dsk, prim::bf16_to_f32(dy_b), dv_out);
                        }
                        dv_g[i] = prim::f32_to_bf16_fast(dv_out);
                        prim::wait_lgkmcnt<0>();
                    }
                }
                db_part += prim::bpermute_f32(db_part, r + 16 * (g ^ 1));
                db_part += prim::bpermute_f32(db_part, r + 16 * (g ^ 2));
                prim::wait_lgkmcnt<0>();
#pragma unroll 1
                for (int w_turn = 0; w_turn < kWaves; ++w_turn) {
                    if (wave == w_turn && g == 0 && row_i < valid_rows) {
                        lds.dbeta_acc[row_i] += db_part;
                    }
                    __syncthreads();
                }
            }
        }

        // Refresh tid_nl mid-chunk to bound SGPR/VGPR live ranges
        tid_nl = dev::no_licm(tid);
        wave = prim::readfirstlane(tid_nl >> 6);
        lane = tid_nl & 63;
        r = lane & 15;
        g = lane >> 4;
        v_wave0 = wave * 16;

        // Accumulate inter-chunk dk_acc first (before H_after frees vt_rm/vt_t_my/dy_t_my), then dq_acc after H_after!
        prim::vec4_fp32 dk_acc[2][kKTilesPerWave];
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
            for (int kw = 0; kw < kKTilesPerWave; ++kw) {
                dk_acc[mh][kw] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
            }
        }
        const int w_k = wave % kActiveKWaves;

#pragma unroll 1
        for (int hp = 0; hp < kHalfPanels; ++hp) {
            const int hp_my = wave >> 2;
            const int sub_w = wave & 3;

            // dH_after [HeadDimK, 64] -> dk_acc += gamma_tail * (V_tilde @ dH_after^T)
            if (hp_my == hp && lane == 0) {
                lds.wave_red[sub_w] = dh_wmax;
            }
            __syncthreads();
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
                    const int loc_c0 = (sub_w & 1) * 16 + g * 4;
                    dev::store_lds_bf16x4(lds.m_sq[0 * 16 + r], loc_c0, vt_rm[0]);
                    dev::store_lds_bf16x4(lds.m_sq[1 * 16 + r], loc_c0, vt_rm[1]);
                }
                __syncthreads();
#pragma unroll
                for (int kw = 0; kw < kKTilesPerWave; ++kw) {
                    const int kt_own = w_k * kKTilesPerWave + kw;
#pragma unroll
                    for (int mh = 0; mh < 2; ++mh) {
                        prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                        for (int vt = 0; vt < 2; ++vt) {
                            acc = dev::mmac_bf16(
                                dev::load_lds_bf16x4(lds.m_sq[mh * 16 + r], vt * 16 + g * 4),
                                dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], (sh * 2 + vt) * 16 + g * 4),
                                acc);
                        }
                        prim::wait_lgkmcnt<0>();
                        acc = dev::mmac_to_contig(acc, r, g);
                        prim::wait_lgkmcnt<0>();
                        if (wave < kActiveKWaves) {
                            const float gt = ((mh * 16 + r) < valid_rows)
                                ? (lds.gamma_tail[mh * 16 + r] * hp_isc)
                                : 0.0F;
                            dk_acc[mh][kw][0] = fmaf(acc[0], gt, dk_acc[mh][kw][0]);
                            dk_acc[mh][kw][1] = fmaf(acc[1], gt, dk_acc[mh][kw][1]);
                            dk_acc[mh][kw][2] = fmaf(acc[2], gt, dk_acc[mh][kw][2]);
                            dk_acc[mh][kw][3] = fmaf(acc[3], gt, dk_acc[mh][kw][3]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        // Refresh tid_nl before H_after + intra-chunk + Q15 epilogue
        tid_nl = dev::no_licm(tid);
        wave = prim::readfirstlane(tid_nl >> 6);
        lane = tid_nl & 63;
        r = lane & 15;
        g = lane >> 4;
        v_wave0 = wave * 16;
        qk_row = tid_nl / qk_thr_per_row;
        qk_c0 = (tid_nl & (qk_thr_per_row - 1)) * kQKElemsPerThr;

        // Compute H_after for each wave's 16-col V strip -> phi_after_lane = <dH_after, H_after>_F, then update dh_reg!
        {
            const float gt = (qk_row < valid_rows) ? lds.gamma_tail[qk_row] : 0.0F;
            const float gi = (qk_row < valid_rows) ? (p->scale * lds.gamma_init[qk_row]) : 0.0F;
            prim::wait_lgkmcnt<0>();
#pragma unroll 1
            for (int e = 0; e < kQKElemsPerThr; ++e) {
                const std::uint16_t kb = k_hat_slot[qk_row * HeadDimK + qk_c0 + e];
                const std::uint16_t qb = q_hat_slot[qk_row * HeadDimK + qk_c0 + e];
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
            const std::int64_t step_kt = vf_loc ? 16LL : (16LL * HeadDimV);
            const __attribute__((address_space(1))) std::uint16_t* hc_p[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int v_idx = v_wave0 + dev::mmac_raw_col16(g, i);
                hc_p[i] = hc_base + (vf_loc
                    ? (static_cast<std::int64_t>(v_idx) * HeadDimK + r)
                    : (static_cast<std::int64_t>(r) * HeadDimV + v_idx));
            }
#pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                const int k_idx = kt * 16 + r;
                prim::vec4_fp32 h_aft;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h_aft[i] = prim::bf16_to_f32(*hc_p[i]) * gc;
                    hc_p[i] += step_kt;
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                h_aft = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.main_buf.h_k[k_idx], 0 + g * 4), vt_t_my[0], h_aft);
                h_aft = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.main_buf.h_k[k_idx], 16 + g * 4), vt_t_my[1], h_aft);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    phi_after_lane = fmaf(dh_reg[kt][i], h_aft[i], phi_after_lane);
                }

                prim::vec4_fp32 dh_cur{
                    dh_reg[kt][0] * gc, dh_reg[kt][1] * gc, dh_reg[kt][2] * gc, dh_reg[kt][3] * gc};
                dh_cur = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.main_buf.h_k[k_idx], 32 + g * 4), dy_t_my[0], dh_cur);
                dh_cur = dev::mmac_bf16(
                    dev::load_lds_bf16x4(lds.main_buf.h_k[k_idx], 48 + g * 4), dy_t_my[1], dh_cur);
                prim::wait_lgkmcnt<0>();
                dh_reg[kt] = dh_cur;
            }
        }
        __syncthreads();

        // Now vt_t_my and dy_t_my are dead: accumulate inter-chunk dq_acc += sc * gamma_init * (dy @ H_before^T)!
        prim::vec4_fp32 dq_acc[2][kKTilesPerWave];
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
            for (int kw = 0; kw < kKTilesPerWave; ++kw) {
                dq_acc[mh][kw] = prim::vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
            }
        }
        {
            const int w_kq = wave % kActiveKWaves;
#pragma unroll 1
            for (int hp = 0; hp < kHalfPanels; ++hp) {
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
                                ? (static_cast<std::int64_t>(v_idx) * HeadDimK + k_idx)
                                : (static_cast<std::int64_t>(k_idx) * HeadDimV + v_idx);
                            lds.main_buf.h_k[k_idx][sub_w * 16 + dev::mmac_raw_col16(g, i)] = hc_base[off];
                        }
                        prim::wait_lgkmcnt<0>();
                    }
                }
                __syncthreads();
#pragma unroll 1
                for (int sh = 0; sh < 2; ++sh) {
                    if (hp_my == hp && (sub_w >> 1) == sh) {
                        const int loc_c0 = (sub_w & 1) * 16 + g * 4;
                        dev::store_lds_bf16x4(lds.m_sq[0 * 16 + r], loc_c0, dy_rm[0]);
                        dev::store_lds_bf16x4(lds.m_sq[1 * 16 + r], loc_c0, dy_rm[1]);
                    }
                    __syncthreads();
#pragma unroll
                    for (int kw = 0; kw < kKTilesPerWave; ++kw) {
                        const int kt_own = w_kq * kKTilesPerWave + kw;
#pragma unroll
                        for (int mh = 0; mh < 2; ++mh) {
                            prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                            for (int vt = 0; vt < 2; ++vt) {
                                acc = dev::mmac_bf16(
                                    dev::load_lds_bf16x4(lds.m_sq[mh * 16 + r], vt * 16 + g * 4),
                                    dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], (sh * 2 + vt) * 16 + g * 4),
                                    acc);
                            }
                            prim::wait_lgkmcnt<0>();
                            acc = dev::mmac_to_contig(acc, r, g);
                            prim::wait_lgkmcnt<0>();
                            if (wave < kActiveKWaves) {
                                const float gi = ((mh * 16 + r) < valid_rows) ? (p->scale * lds.gamma_init[mh * 16 + r]) : 0.0F;
                                dq_acc[mh][kw][0] = fmaf(acc[0], gi, dq_acc[mh][kw][0]);
                                dq_acc[mh][kw][1] = fmaf(acc[1], gi, dq_acc[mh][kw][1]);
                                dq_acc[mh][kw][2] = fmaf(acc[2], gi, dq_acc[mh][kw][2]);
                                dq_acc[mh][kw][3] = fmaf(acc[3], gi, dq_acc[mh][kw][3]);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // Intra-chunk dq_acc += GP @ K_hat and dk_acc += GP^T @ Q_hat!
        p_acc = dev::mmac_to_contig(p_acc, r, g);
        prim::wait_lgkmcnt<0>();
        prim::vec4_fp32 gp_val{0.0F, 0.0F, 0.0F, 0.0F};
        if (wave < 3) {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave == 2) ? 1 : 0;
            const int row_i = rh * 16 + r;
            const int col_j0 = ch * 16 + g * 4;
            const float sc_loc = p->scale;
            if (row_i < valid_rows) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int col_j = col_j0 + i;
                    if (col_j <= row_i && col_j < valid_rows) {
                        float gs = 0.0F;
                        for (int m = col_j + 1; m <= row_i; ++m) gs += lds.g_l2[m];
                        gp_val[i] = sc_loc * p_acc[i] * dev::hw_exp2(gs);
                    }
                }
            }
        }
        const prim::vec4_bf16 gp_bf = dev::pack_bf16x4(gp_val);
        if (wave < 4) {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave >= 2) ? 1 : 0;
            dev::store_lds_bf16x4(lds.m_sq[rh * 16 + r], ch * 16 + g * 4, gp_bf);
        }
#pragma unroll 1
        for (int e = 0; e < kQKElemsPerThr; ++e) {
            lds.main_buf.h_k[qk_c0 + e][qk_row] = k_hat_slot[qk_row * HeadDimK + qk_c0 + e];
            lds.main_buf.h_k[qk_c0 + e][32 + qk_row] = q_hat_slot[qk_row * HeadDimK + qk_c0 + e];
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();

        const int w_k2 = wave % kActiveKWaves;
#pragma unroll
        for (int kw = 0; kw < kKTilesPerWave; ++kw) {
            const int kt_own = w_k2 * kKTilesPerWave + kw;
            const prim::vec4_bf16 b_kt0 = dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], 0 + g * 4);
            const prim::vec4_bf16 b_kt1 = dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], 16 + g * 4);
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.m_sq[mh * 16 + r], 0 + g * 4), b_kt0, acc);
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.m_sq[mh * 16 + r], 16 + g * 4), b_kt1, acc);
                prim::wait_lgkmcnt<0>();
                acc = dev::mmac_to_contig(acc, r, g);
                prim::wait_lgkmcnt<0>();
                if (wave < kActiveKWaves) {
                    dq_acc[mh][kw][0] += acc[0];
                    dq_acc[mh][kw][1] += acc[1];
                    dq_acc[mh][kw][2] += acc[2];
                    dq_acc[mh][kw][3] += acc[3];
                }
            }
        }
        __syncthreads();

        for (int idx = tid_nl; idx < 32 * 36; idx += kThreads) (&lds.m_sq[0][0])[idx] = 0u;
        __syncthreads();
        if (wave < 3) {
            const int rh = (wave == 1 || wave == 2) ? 1 : 0;
            const int ch = (wave == 2) ? 1 : 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                lds.m_sq[ch * 16 + g * 4 + i][rh * 16 + r] = gp_bf[i];
            }
        }
        __syncthreads();

#pragma unroll
        for (int kw = 0; kw < kKTilesPerWave; ++kw) {
            const int kt_own = w_k2 * kKTilesPerWave + kw;
            const prim::vec4_bf16 b_qt0 = dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], 32 + g * 4);
            const prim::vec4_bf16 b_qt1 = dev::load_lds_bf16x4(lds.main_buf.h_k[kt_own * 16 + r], 48 + g * 4);
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.m_sq[mh * 16 + r], 0 + g * 4), b_qt0, acc);
                acc = dev::mmac_bf16(dev::load_lds_bf16x4(lds.m_sq[mh * 16 + r], 16 + g * 4), b_qt1, acc);
                prim::wait_lgkmcnt<0>();
                acc = dev::mmac_to_contig(acc, r, g);
                prim::wait_lgkmcnt<0>();
                if (wave < kActiveKWaves) {
                    dk_acc[mh][kw][0] += acc[0];
                    dk_acc[mh][kw][1] += acc[1];
                    dk_acc[mh][kw][2] += acc[2];
                    dk_acc[mh][kw][3] += acc[3];
                }
            }
        }
        __syncthreads();

        // Stage dq_acc [32, HeadDimK] into f_buf -> compute <dq_hv, q_hat> part of dG & write dq_hv to workspace!
        if (wave < kActiveKWaves) {
#pragma unroll
            for (int kw = 0; kw < kKTilesPerWave; ++kw) {
                const int kt_own = wave * kKTilesPerWave + kw;
                const int kc0 = kt_own * 16 + g * 4;
#pragma unroll
                for (int mh = 0; mh < 2; ++mh) {
                    const int row_i = mh * 16 + r;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        lds.main_buf.f_buf[row_i][kc0 + i] = (row_i < valid_rows) ? dq_acc[mh][kw][i] : 0.0F;
                    }
                }
                prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        // Compute per-thread <dq_hv, q_hat> before overwriting slot_bytes[0..8192) with dq_hv!
        float dg_thr_part = 0.0F;
        float dq_amax = 0.0F;
#pragma unroll 1
        for (int e = 0; e < kQKElemsPerThr; ++e) {
            const float dq_v = lds.main_buf.f_buf[qk_row][qk_c0 + e];
            const float q_v = prim::bf16_to_f32(q_hat_slot[qk_row * HeadDimK + qk_c0 + e]);
            dg_thr_part = fmaf(dq_v, q_v, dg_thr_part);
            dq_amax = fmaxf(dq_amax, fabsf(dq_v));
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();
        if constexpr (HeadDimK == 64) {
            auto* dq_out = reinterpret_cast<__attribute__((address_space(1))) float*>(slot_bytes);
#pragma unroll 1
            for (int e = 0; e < kQKElemsPerThr; ++e) {
                if (qk_row < valid_rows) {
                    dq_out[qk_row * 64 + qk_c0 + e] = lds.main_buf.f_buf[qk_row][qk_c0 + e];
                }
            }
        } else {
            float q_scale = 0.0F, q_inv = 0.0F;
            if (p->gva <= 20) {
                float rmax = dq_amax;
                rmax = fmaxf(rmax, prim::dpp_quad_swap_1_f32(rmax));
                rmax = fmaxf(rmax, prim::dpp_quad_swap_2_f32(rmax));
                rmax = fmaxf(rmax, prim::shfl_swap_f32<4>(rmax));
                if constexpr (kThreads == 512) {
                    rmax = fmaxf(rmax, prim::shfl_swap_f32<8>(rmax));
                }
                prim::wait_lgkmcnt<0>();
                q_scale = (rmax > 0.0F) ? (rmax * (1.0F / 32767.0F)) : 0.0F;
                q_inv = (rmax > 0.0F) ? (32767.0F * dev::rcp_exact(rmax)) : 0.0F;
                if ((tid_nl & (qk_thr_per_row - 1)) == 0) {
                    dev::gptr_mut<float>(p->qk_scale_ptr)[slot_idx * 64u + static_cast<std::size_t>(qk_row)] = q_scale;
                }
            } else {
                const float wmax = prim::warp_max_64(dq_amax);
                if (lane == 0) lds.wave_red[wave] = wmax;
                __syncthreads();
                float cmax = 0.0F;
#pragma unroll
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
            for (int e = 0; e < kQKElemsPerThr; ++e) {
                if (qk_row < valid_rows) {
                    const float sv = fminf(fmaxf(lds.main_buf.f_buf[qk_row][qk_c0 + e] * q_inv, -32767.0F), 32767.0F);
                    dq_i16[qk_row * 128 + qk_c0 + e] = static_cast<std::int16_t>(__float2int_rn(sv));
                }
            }
        }
        __syncthreads();

        // Stage dk_acc [32, HeadDimK] into f_buf -> subtract <dk_hv, k_hat> & write dk_hv to workspace!
        if (wave < kActiveKWaves) {
#pragma unroll
            for (int kw = 0; kw < kKTilesPerWave; ++kw) {
                const int kt_own = wave * kKTilesPerWave + kw;
                const int kc0 = kt_own * 16 + g * 4;
#pragma unroll
                for (int mh = 0; mh < 2; ++mh) {
                    const int row_i = mh * 16 + r;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        lds.main_buf.f_buf[row_i][kc0 + i] = (row_i < valid_rows) ? dk_acc[mh][kw][i] : 0.0F;
                    }
                }
                prim::wait_lgkmcnt<0>();
            }
        }
        __syncthreads();

        float dk_amax = 0.0F;
#pragma unroll 1
        for (int e = 0; e < kQKElemsPerThr; ++e) {
            const float dk_v = lds.main_buf.f_buf[qk_row][qk_c0 + e];
            const float k_v = prim::bf16_to_f32(k_hat_slot[qk_row * HeadDimK + qk_c0 + e]);
            dg_thr_part = fmaf(-dk_v, k_v, dg_thr_part);
            dk_amax = fmaxf(dk_amax, fabsf(dk_v));
            prim::wait_lgkmcnt<0>();
        }
        __syncthreads();
        if constexpr (HeadDimK == 64) {
            auto* dk_out = reinterpret_cast<__attribute__((address_space(1))) float*>(slot_bytes + 8192u);
#pragma unroll 1
            for (int e = 0; e < kQKElemsPerThr; ++e) {
                if (qk_row < valid_rows) {
                    dk_out[qk_row * 64 + qk_c0 + e] = lds.main_buf.f_buf[qk_row][qk_c0 + e];
                }
            }
        } else {
            float k_scale = 0.0F, k_inv = 0.0F;
            if (p->gva <= 20) {
                float rmax = dk_amax;
                rmax = fmaxf(rmax, prim::dpp_quad_swap_1_f32(rmax));
                rmax = fmaxf(rmax, prim::dpp_quad_swap_2_f32(rmax));
                rmax = fmaxf(rmax, prim::shfl_swap_f32<4>(rmax));
                if constexpr (kThreads == 512) {
                    rmax = fmaxf(rmax, prim::shfl_swap_f32<8>(rmax));
                }
                prim::wait_lgkmcnt<0>();
                k_scale = (rmax > 0.0F) ? (rmax * (1.0F / 32767.0F)) : 0.0F;
                k_inv = (rmax > 0.0F) ? (32767.0F * dev::rcp_exact(rmax)) : 0.0F;
                if ((tid_nl & (qk_thr_per_row - 1)) == 0) {
                    dev::gptr_mut<float>(p->qk_scale_ptr)[slot_idx * 64u + 32u + static_cast<std::size_t>(qk_row)] = k_scale;
                }
            } else {
                const float wmax = prim::warp_max_64(dk_amax);
                if (lane == 0) lds.wave_red[wave] = wmax;
                __syncthreads();
                float cmax = 0.0F;
#pragma unroll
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
            for (int e = 0; e < kQKElemsPerThr; ++e) {
                if (qk_row < valid_rows) {
                    const float sv = fminf(fmaxf(lds.main_buf.f_buf[qk_row][qk_c0 + e] * k_inv, -32767.0F), 32767.0F);
                    dk_i16[qk_row * 128 + qk_c0 + e] = static_cast<std::int16_t>(__float2int_rn(sv));
                }
            }
        }
        // Barrier prevents WAR race on lds.wave_red (gva > 20 reads wave_red above before wave_phi overwrites it!)
        __syncthreads();

        // Reduce dg_thr_part across `qk_thr_per_row` (8 or 16 consecutive threads!) + wave_phi across kWaves!
        dg_thr_part += prim::dpp_quad_swap_1_f32(dg_thr_part);
        dg_thr_part += prim::dpp_quad_swap_2_f32(dg_thr_part);
        dg_thr_part += prim::shfl_swap_f32<4>(dg_thr_part);
        if constexpr (kThreads == 512) {
            dg_thr_part += prim::shfl_swap_f32<8>(dg_thr_part);
        }
        prim::wait_lgkmcnt<0>();
        if ((tid_nl & (qk_thr_per_row - 1)) == 0) {
            lds.gamma_init[qk_row] = (qk_row < valid_rows) ? dg_thr_part : 0.0F;
        }
        const float wave_phi = prim::warp_sum_64(phi_after_lane);
        if (lane == 0) {
            lds.wave_red[wave] = wave_phi;
        }
        __syncthreads();

        if (tid_nl < 32 && tid_nl < valid_rows) {
            float phi_tot = 0.0F;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) phi_tot += lds.wave_red[w];
            float suf = 0.0F;
            for (int m = tid_nl; m < valid_rows; ++m) suf += lds.gamma_init[m];
            const std::int64_t s_off = (tok0 + tid_nl) * static_cast<std::int64_t>(nvh) + hv;
            dev::gptr_mut<float>(p->dg_ptr)[s_off] = (phi_tot + suf) * lds.dg_mult[tid_nl];
            if (p->dbeta_ptr != nullptr) {
                dev::gptr_mut<float>(p->dbeta_ptr)[s_off] = lds.dbeta_acc[tid_nl] * lds.dbeta_mult[tid_nl];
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
        const int nvh_e = prim::readfirstlane(static_cast<int>(p->num_value_heads));
        const int seq_e = prim::readfirstlane(lds.seq);
        const int hv_e = prim::readfirstlane(lds.hv);
        const bool vf0 = (p->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u;
        auto* dh0_h = dev::gptr_mut<float>(p->dh0_ptr) +
            (static_cast<std::int64_t>(seq_e) * nvh_e + hv_e) * HeadDimK * HeadDimV;
#pragma unroll 1
        for (int sp = 0; sp < kWaves / 2; ++sp) {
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
            for (int base = 0; base < 32 * HeadDimK; base += kThreads) {
                const int idx = base + tid_e;
                const int v_loc = vf0 ? (idx / HeadDimK) : (idx & 31);
                const int k_idx = vf0 ? (idx & (HeadDimK - 1)) : (idx >> 5);
                const int v_idx = sp * 32 + v_loc;
                const std::int64_t off = vf0
                    ? (static_cast<std::int64_t>(v_idx) * HeadDimK + k_idx)
                    : (static_cast<std::int64_t>(k_idx) * HeadDimV + v_idx);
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
// Stage 3: 0-LDS Chunk-Parallel GQA Reduction + Optional USE_QK_L2NORM VJP
// Grid: (Hq, total_chunks), Block: 64 (1 wave64, 40 waves/CU, 0 B LDS!)
// ============================================================================
template <int HeadDimK>
__global__ __launch_bounds__(64, 8)
void mamba2_bwd_epilogue_qk_kernel(Mamba2BwdArgs p) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    constexpr int kElemsPerLane = HeadDimK / 64;  // 1 or 2
    const int hq = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int chunk_id = prim::readfirstlane(static_cast<int>(blockIdx.y));
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const int d_base = lane * kElemsPerLane;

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
    const auto* qk_base = dev::gptr_const<std::uint8_t>(dev::keep_in_vgpr(p.qk_hv_ptr));
    const auto* sc_base = dev::gptr_const<float>(dev::keep_in_vgpr(p.qk_scale_ptr));

#pragma unroll 1
    for (int row = 0; row < valid_rows; ++row) {
        float dq[kElemsPerLane];
        float dk[kElemsPerLane];
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
            dq[e] = 0.0F;
            dk[e] = 0.0F;
        }

#pragma unroll 1
        for (int gi = 0; gi < p.gva; ++gi) {
            const int hv = hq * p.gva + gi;
            const std::size_t slot_idx =
                static_cast<std::size_t>(chunk_id) * static_cast<std::size_t>(p.num_value_heads) + hv;
            const auto* slot = qk_base + slot_idx * 16384u;
            if constexpr (HeadDimK == 64) {
                const auto* tdq = reinterpret_cast<const __attribute__((address_space(1))) float*>(slot);
                const auto* tdk = reinterpret_cast<const __attribute__((address_space(1))) float*>(slot + 8192u);
                dq[0] += tdq[row * 64 + d_base];
                dk[0] += tdk[row * 64 + d_base];
            } else {
                const float qs = (p.gva <= 20)
                    ? sc_base[slot_idx * 64u + static_cast<std::size_t>(row)]
                    : sc_base[slot_idx * 2u + 0u];
                const float ks = (p.gva <= 20)
                    ? sc_base[slot_idx * 64u + 32u + static_cast<std::size_t>(row)]
                    : sc_base[slot_idx * 2u + 1u];
                const auto* tdq = reinterpret_cast<const __attribute__((address_space(1))) std::int16_t*>(slot);
                const auto* tdk = reinterpret_cast<const __attribute__((address_space(1))) std::int16_t*>(slot + 8192u);
                dq[0] = fmaf(static_cast<float>(tdq[row * 128 + d_base + 0]), qs, dq[0]);
                dq[1] = fmaf(static_cast<float>(tdq[row * 128 + d_base + 1]), qs, dq[1]);
                dk[0] = fmaf(static_cast<float>(tdk[row * 128 + d_base + 0]), ks, dk[0]);
                dk[1] = fmaf(static_cast<float>(tdk[row * 128 + d_base + 1]), ks, dk[1]);
            }
        }

        const std::int64_t qk_off =
            ((tok0 + row) * static_cast<std::int64_t>(p.num_query_heads) + hq) * HeadDimK;
        if (do_l2norm) {
            float q_raw[kElemsPerLane], k_raw[kElemsPerLane];
            float q_sq = 0.0F, k_sq = 0.0F;
#pragma unroll
            for (int e = 0; e < kElemsPerLane; ++e) {
                q_raw[e] = prim::bf16_to_f32(qp[qk_off + d_base + e]);
                k_raw[e] = prim::bf16_to_f32(kp[qk_off + d_base + e]);
                q_sq = fmaf(q_raw[e], q_raw[e], q_sq);
                k_sq = fmaf(k_raw[e], k_raw[e], k_sq);
            }
            const float qr = dev::rsqrt_exact(prim::warp_sum_64(q_sq) + p.l2norm_eps);
            const float kr = dev::rsqrt_exact(prim::warp_sum_64(k_sq) + p.l2norm_eps);
            float q_dot = 0.0F, k_dot = 0.0F;
#pragma unroll
            for (int e = 0; e < kElemsPerLane; ++e) {
                q_dot = fmaf(dq[e], q_raw[e] * qr, q_dot);
                k_dot = fmaf(dk[e], k_raw[e] * kr, k_dot);
            }
            q_dot = prim::warp_sum_64(q_dot);
            k_dot = prim::warp_sum_64(k_dot);
#pragma unroll
            for (int e = 0; e < kElemsPerLane; ++e) {
                dq[e] = qr * fmaf(-q_dot, q_raw[e] * qr, dq[e]);
                dk[e] = kr * fmaf(-k_dot, k_raw[e] * kr, dk[e]);
            }
        }

        if (p.dqkv_is_fp32 != 0) {
            auto* dqo = dev::gptr_mut<float>(dev::keep_in_vgpr(p.dq_ptr)) + qk_off;
            auto* dko = dev::gptr_mut<float>(dev::keep_in_vgpr(p.dk_ptr)) + qk_off;
#pragma unroll
            for (int e = 0; e < kElemsPerLane; ++e) {
                dqo[d_base + e] = dq[e];
                dko[d_base + e] = dk[e];
            }
        } else {
            auto* dqo = dev::gptr_mut<std::uint16_t>(dev::keep_in_vgpr(p.dq_ptr)) + qk_off;
            auto* dko = dev::gptr_mut<std::uint16_t>(dev::keep_in_vgpr(p.dk_ptr)) + qk_off;
#pragma unroll
            for (int e = 0; e < kElemsPerLane; ++e) {
                dqo[d_base + e] = prim::f32_to_bf16_fast(dq[e]);
                dko[d_base + e] = prim::f32_to_bf16_fast(dk[e]);
            }
        }
    }
#else
    (void)p;
#endif
}

// ============================================================================
// Optional 0-LDS, 0-Atomic Deterministic dD (`dd_skip`) Reduction Kernel
// ============================================================================
template <int HeadDimV>
__global__ __launch_bounds__(128, 4)
void mamba2_bwd_dd_skip_kernel(
    const void* dout_ptr,
    const void* v_ptr,
    const void* z_gate_ptr,
    float* dd_skip_ptr,
    int num_tokens,
    int num_value_heads,
    int d_skip_per_channel,
    int is_varlen,
    int num_sequences,
    const std::int64_t* d_cu_seqlens) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    const int hv = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int tid = static_cast<int>(threadIdx.x);
    if (hv >= num_value_heads) return;

    const auto* dop = dev::gptr_const<std::uint16_t>(dev::keep_in_vgpr(dout_ptr));
    const auto* vp = dev::gptr_const<std::uint16_t>(dev::keep_in_vgpr(v_ptr));
    const auto* zp = (z_gate_ptr != nullptr)
        ? dev::gptr_const<std::uint16_t>(dev::keep_in_vgpr(z_gate_ptr))
        : nullptr;
    auto* ddp = dev::gptr_mut<float>(dev::keep_in_vgpr(dd_skip_ptr));
    const auto* cu = (is_varlen != 0 && d_cu_seqlens != nullptr)
        ? dev::gptr_const<std::int64_t>(dev::keep_in_vgpr(d_cu_seqlens))
        : nullptr;
    const int n_ranges = (cu != nullptr) ? num_sequences : 1;

    if (d_skip_per_channel != 0) {
        float acc = 0.0F;
        if (tid < HeadDimV) {
#pragma unroll 1
            for (int s = 0; s < n_ranges; ++s) {
                const std::int64_t t0 = (cu != nullptr) ? cu[s] : 0LL;
                const std::int64_t t1 = (cu != nullptr) ? cu[s + 1] : static_cast<std::int64_t>(num_tokens);
#pragma unroll 1
                for (std::int64_t t = t0; t < t1; ++t) {
                    const std::int64_t off = (t * num_value_heads + hv) * HeadDimV + tid;
                    float dy = prim::bf16_to_f32(dop[off]);
                    if (zp != nullptr) {
                        dy *= dev::silu_f32(prim::bf16_to_f32(zp[off]));
                    }
                    acc = fmaf(dy, prim::bf16_to_f32(vp[off]), acc);
                }
            }
            ddp[static_cast<std::int64_t>(hv) * HeadDimV + tid] = acc;
        }
    } else {
        if constexpr (HeadDimV == 64) {
            float acc = 0.0F;
            if (tid < 64) {
#pragma unroll 1
                for (int s = 0; s < n_ranges; ++s) {
                    const std::int64_t t0 = (cu != nullptr) ? cu[s] : 0LL;
                    const std::int64_t t1 = (cu != nullptr) ? cu[s + 1] : static_cast<std::int64_t>(num_tokens);
#pragma unroll 1
                    for (std::int64_t t = t0; t < t1; ++t) {
                        const std::int64_t off = (t * num_value_heads + hv) * 64 + tid;
                        float dy = prim::bf16_to_f32(dop[off]);
                        if (zp != nullptr) dy *= dev::silu_f32(prim::bf16_to_f32(zp[off]));
                        acc = fmaf(dy, prim::bf16_to_f32(vp[off]), acc);
                    }
                }
                const float s = prim::warp_sum_64(acc);
                if (tid == 0) ddp[hv] = s;
            }
        } else {
            float acc2 = 0.0F;
            if (tid < 64) {
                const int c0 = tid * 2;
#pragma unroll 1
                for (int s = 0; s < n_ranges; ++s) {
                    const std::int64_t t0 = (cu != nullptr) ? cu[s] : 0LL;
                    const std::int64_t t1 = (cu != nullptr) ? cu[s + 1] : static_cast<std::int64_t>(num_tokens);
#pragma unroll 1
                    for (std::int64_t t = t0; t < t1; ++t) {
                        const std::int64_t base = (t * num_value_heads + hv) * 128 + c0;
                        float dy0 = prim::bf16_to_f32(dop[base + 0]);
                        float dy1 = prim::bf16_to_f32(dop[base + 1]);
                        if (zp != nullptr) {
                            dy0 *= dev::silu_f32(prim::bf16_to_f32(zp[base + 0]));
                            dy1 *= dev::silu_f32(prim::bf16_to_f32(zp[base + 1]));
                        }
                        acc2 = fmaf(dy0, prim::bf16_to_f32(vp[base + 0]), acc2);
                        acc2 = fmaf(dy1, prim::bf16_to_f32(vp[base + 1]), acc2);
                    }
                }
                const float s = prim::warp_sum_64(acc2);
                if (tid == 0) ddp[hv] = s;
            }
        }
    }
#else
    (void)dout_ptr; (void)v_ptr; (void)z_gate_ptr; (void)dd_skip_ptr;
    (void)num_tokens; (void)num_value_heads; (void)d_skip_per_channel;
    (void)is_varlen; (void)num_sequences; (void)d_cu_seqlens;
#endif
}

}  // namespace

std::size_t mamba2_bwd_workspace_bytes(const HcuLaBwdParams* p) noexcept {
    return plan_mamba2_bwd_workspace(p).total_bytes;
}

HcuLaStatus launch_mamba2_bwd(const HcuLaBwdParams* p, hipStream_t stream) {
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

    const Mamba2BwdWorkspace ws = plan_mamba2_bwd_workspace(p);
    if (ws.total_bytes > 0 && (p->workspace_ptr == nullptr || p->workspace_bytes < ws.total_bytes)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    auto* ws_base = static_cast<std::uint8_t*>(p->workspace_ptr);

    Mamba2BwdArgs args{};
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
    args.d_skip_ptr = static_cast<const float*>(p->fusion.d_skip_ptr);
    args.z_gate_ptr = p->fusion.z_gate_ptr;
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
    args.dz_ptr = p->dz_ptr;
    args.dd_skip_ptr = p->dd_skip_ptr;
    args.dh0_ptr = p->dh0_ptr;

    args.per_seq_tokens = (t.is_varlen == 0 && t.batch_size > 0) ? (t.num_tokens / t.batch_size) : 0;
    args.num_sequences = t.num_sequences;
    args.total_chunks = cprim::derive_chunks(t, kChunkSize);
    args.num_query_heads = static_cast<std::int16_t>(t.num_query_heads);
    args.num_value_heads = static_cast<std::int16_t>(t.num_value_heads);
    args.gva = static_cast<std::int16_t>(t.num_value_heads / t.num_query_heads);
    args.is_varlen = static_cast<std::uint8_t>(t.is_varlen != 0);
    args.dqkv_is_fp32 = static_cast<std::uint8_t>(p->dqkv_is_fp32 != 0);
    args.dt_bias_is_bf16 = static_cast<std::uint8_t>(p->fusion.dt_bias_is_bf16 != 0);
    args.gating_fp32 = static_cast<std::uint8_t>(p->fusion.gating_input_is_fp32 != 0);
    args.d_skip_per_channel = static_cast<std::uint8_t>(p->fusion.d_skip_per_channel != 0);
    args.flags = p->flags;
    args.scale = cprim::resolve_scale(p->fusion.scale, p->flags, dk);
    args.l2norm_eps = p->fusion.l2norm_eps;
    args.sp_beta = (p->fusion.softplus_beta > 0.0F) ? p->fusion.softplus_beta : 1.0F;
    args.inv_sp_beta = 1.0F / args.sp_beta;
    args.sp_thresh = p->fusion.softplus_threshold;
    args.lower_bound = p->fusion.lower_bound;

    const dim3 g_s1(static_cast<unsigned>(dv / 64),
                    static_cast<unsigned>(t.num_sequences * t.num_value_heads));
    const dim3 g_s2(static_cast<unsigned>(t.num_sequences * t.num_value_heads));
    const dim3 g_s3(static_cast<unsigned>(t.num_query_heads),
                    static_cast<unsigned>(args.total_chunks));

    auto run_for = [&](auto tag_k, auto tag_v) {
        constexpr int K = decltype(tag_k)::value;
        constexpr int V = decltype(tag_v)::value;
        if (p->ckpt_mode != HCU_LA_CKPT_FULL_WITH_H) {
            hipLaunchKernelGGL((mamba2_bwd_fwd_h_kernel<K, V>), g_s1, dim3(256u), 0, stream, args);
        }
        hipLaunchKernelGGL(
            (mamba2_bwd_rev_dh_kernel<K, V>), g_s2, dim3(V == 128 ? 512u : 256u), 0, stream, args);
        hipLaunchKernelGGL((mamba2_bwd_epilogue_qk_kernel<K>), g_s3, dim3(64u), 0, stream, args);
        if (p->dd_skip_ptr != nullptr && p->fusion.d_skip_ptr != nullptr) {
            const dim3 g_dd(static_cast<unsigned>(t.num_value_heads));
            const dim3 b_dd((V == 128 && p->fusion.d_skip_per_channel != 0) ? 128u : 64u);
            hipLaunchKernelGGL(
                (mamba2_bwd_dd_skip_kernel<V>), g_dd, b_dd, 0, stream,
                p->dout_ptr, p->v_ptr, p->fusion.z_gate_ptr, p->dd_skip_ptr,
                t.num_tokens, t.num_value_heads, p->fusion.d_skip_per_channel,
                t.is_varlen, t.num_sequences, t.d_cu_seqlens);
        }
    };

    if (dk == 64 && dv == 64) {
        run_for(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{});
    } else if (dk == 64 && dv == 128) {
        run_for(std::integral_constant<int, 64>{}, std::integral_constant<int, 128>{});
    } else if (dk == 128 && dv == 64) {
        run_for(std::integral_constant<int, 128>{}, std::integral_constant<int, 64>{});
    } else {
        run_for(std::integral_constant<int, 128>{}, std::integral_constant<int, 128>{});
    }
    return (hipGetLastError() == hipSuccess) ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_HIP_ERROR;
}

}  // namespace hcu_la::ops::mamba2::gfx938
