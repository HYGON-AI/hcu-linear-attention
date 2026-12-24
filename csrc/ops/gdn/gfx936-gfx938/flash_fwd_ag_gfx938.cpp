// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// FlashQLA gfx938/gfx936 Chunk-32 Prefill Stage 1:
//   - Chunk-local prefix sum `g` (FP32)
//   - 2-term BF16-split (hi + lo, 14-bit mantissa) 32x32 lower-triangular inverse `A`
//   - Causal `S_qk = Q @ K^T` export ([total_chunks, Hq, 32, 32] BF16, shared across GQA & V-split)
//
// Architecture target: 4 waves/CTA (256 threads), 16 KiB LDS (4 CTAs/CU = 16 waves/CU),
// 0 VGPR/SGPR spill, 0 private scratch, portable across gfx936 & gfx938.

#include "ops/gdn/gfx936-gfx938/prefill_gfx938.h"

#include <cstdint>

namespace flashqla::gfx938::prefill {
namespace {

using prim::Bf16x8;
using prim::vec4_bf16;
using prim::vec4_fp32;
using prim::vec4_uint;

struct alignas(16) AgPhaseALds {
    std::uint16_t k_lds[32 * 128];  // 8,192 B (XOR bank-swizzled 16B blocks)
    std::uint16_t q_lds[32 * 128];  // 8,192 B (XOR bank-swizzled 16B blocks)
};

inline constexpr int kAgWaveMmacStride = 40;  // 80 B (16B-aligned, 20 banks -> 2-way vs 8-way BC on ds_write_b64!)
inline constexpr int kAgWaveMmacElems = 16 * kAgWaveMmacStride;  // 640 BF16 = 1,280 B

struct alignas(16) AgPhaseBLds {
    float gram[3 * 256];                     // 3,072 B: G00, G10, G11 in 0%-conflict XOR-swizzled [16, 16]
    std::uint16_t wave_mmac[4 * kAgWaveMmacElems];  // 5,120 B: 4 x [16, 40] BF16 (hi | lo)
};

struct alignas(16) AgPhaseBPairLds {
    float gram[2][3 * 256];                  // 6,144 B: 2 heads x (G00, G10, G11) for GQA=1 paired CTA
    std::uint16_t wave_mmac[4 * kAgWaveMmacElems];  // 5,120 B: 4 x [16, 40] BF16 (hi | lo)
};

union alignas(16) AgLdsStorage {
    AgPhaseALds a;
    AgPhaseBLds b;
    AgPhaseBPairLds bp;
};
static_assert(sizeof(AgLdsStorage) == 16384u, "Stage 1 AG LDS must stay <= 16 KiB (4 CTAs/CU)");

// 0.00%-bank-conflict XOR swizzle for [16, 16] FP32 gram tiles (16B ds_read_b128 / ds_write_b128).
__device__ __forceinline__ int gram_idx4(int r, int g) {
    return r * 16 + ((g ^ ((r >> 1) & 3)) << 2);
}

__device__ __forceinline__ unsigned qk_lds_blk8_idx(int row, int col_blk8) {
    return static_cast<unsigned>(row) * 16u + (static_cast<unsigned>(col_blk8) ^ static_cast<unsigned>(row & 7));
}

__device__ __forceinline__ unsigned qk_lds_blk4_idx(int row, int col_blk4) {
    const unsigned blk8 = static_cast<unsigned>(col_blk4) >> 1;
    const unsigned half = static_cast<unsigned>(col_blk4) & 1u;
    const unsigned swiz_blk8 = blk8 ^ static_cast<unsigned>(row & 7);
    return (static_cast<unsigned>(row) * 32u) + (swiz_blk8 << 1) + half;
}

__device__ __forceinline__ vec4_bf16 load_qk_lds_bf16x4(
    const std::uint16_t* base, int row, int k_step, int g) {
    const unsigned idx4 = qk_lds_blk4_idx(row, (k_step >> 2) + g);
    vec4_bf16 out{};
    __builtin_memcpy(&out, base + idx4 * 4u, 8u);
    return out;
}

template <bool FuseL2Norm>
__device__ __forceinline__ void load_32x128_to_lds(
    std::uint16_t* dst_lds,
    const std::uint16_t* src_base,
    int row_stride_elems,
    int valid_rows,
    float l2norm_eps,
    int wave,
    int lane) {
    // 4 waves x 8 rows = 32 rows; 2 iterations of 4 rows/wave (64 lanes = 4 rows x 16 blk8).
    const int r_in_iter = lane >> 4;   // 0..3
    const int blk8 = lane & 15;        // 0..15 (16 x 8 BF16 = 128)
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int row = wave * 8 + iter * 4 + r_in_iter;
        vec4_uint v{0u, 0u, 0u, 0u};
        if (row < valid_rows) {
            const std::uint16_t* ptr =
                src_base + static_cast<std::int64_t>(row) * row_stride_elems + blk8 * 8;
            if (FuseL2Norm ||
                (((reinterpret_cast<std::uintptr_t>(src_base) & 15u) == 0u) &&
                 ((row_stride_elems & 7) == 0))) {
                v = *detail::as_global_const<vec4_uint>(ptr);
            } else {
                const auto* gptr = detail::as_global_const<std::uint16_t>(ptr);
                std::uint16_t tmp[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) tmp[i] = gptr[i];
                __builtin_memcpy(&v, tmp, 16u);
            }
        }
        if constexpr (FuseL2Norm) {
            v = detail::l2norm_bf16x8_row16(v, l2norm_eps);
        } else {
            (void)l2norm_eps;
        }
        const unsigned dst_blk8 = qk_lds_blk8_idx(row, blk8);
        __builtin_memcpy(dst_lds + dst_blk8 * 8u, &v, 16u);
    }
}

__device__ __forceinline__ vec4_fp32 ag_diag4_inv_dpp(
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
#endif
    return vec4_fp32{
        detail::f32_mask(m_diag4, detail::f32_sel(detail::mask_eq_i32(r4, 0), 1.0F, a0)),
        detail::f32_mask(m_diag4, detail::f32_sel(detail::mask_eq_i32(r4, 1), 1.0F, detail::f32_mask(m_gt1, a1))),
        detail::f32_mask(m_diag4, detail::f32_sel(detail::mask_eq_i32(r4, 2), 1.0F, detail::f32_mask(m_gt2, a2))),
        detail::f32_mask(m_diag4, detail::f32_mask(detail::mask_eq_i32(r4, 3), 1.0F))};
}

// 16x16 matmul C = A @ B in 2-term BF16-split (hi + lo, ~14-bit mantissa) using 1024 B wave-private LDS.
// Input A, B and output C are all in contiguous (row = r, col = g*4 + 0..3) FP32 layout.
__device__ __forceinline__ vec4_fp32 ag_matmul_16x16_split_bf16(
    vec4_fp32 lhs,
    vec4_fp32 rhs,
    std::uint16_t* wave_lds,
    int lane,
    int r,
    int g) {
#pragma clang fp contract(off)
    vec4_bf16 a_hi, a_lo, b_hi, b_lo;
    detail::split_f32x4_bf16(lhs, a_hi, a_lo);
    detail::split_f32x4_bf16(rhs, b_hi, b_lo);
    // Stage [16, 32] row-major tile with stride 40 (80B, 16B aligned): cols 0..15 = b_hi, cols 16..31 = b_lo.
    __builtin_memcpy(wave_lds + r * kAgWaveMmacStride + g * 4, &b_hi, 8u);
    __builtin_memcpy(wave_lds + r * kAgWaveMmacStride + 16 + g * 4, &b_lo, 8u);
    prim::wait_lgkmcnt<0>();
    const Bf16x8 b_frag = prim::ds_read_m32x16_bf16(
        wave_lds + (lane >> 2) * kAgWaveMmacStride + (lane & 3) * 8);
    prim::wait_lgkmcnt<0>();
    vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
    acc = detail::prefill_mmac_bf16(a_hi, b_frag.b16x4[0], acc);
    acc = detail::prefill_mmac_bf16(a_hi, b_frag.b16x4[1], acc);
    acc = detail::prefill_mmac_bf16(a_lo, b_frag.b16x4[0], acc);
    return detail::jump_to_contig_f32x4(acc, r, g);
}

// Block-Schur expansion: T = A @ (-L_off), A_next = A + T @ A.
__device__ __forceinline__ vec4_fp32 ag_block_expand_split_bf16(
    vec4_fp32 a_cur,
    vec4_fp32 nl_off,
    std::uint16_t* wave_lds,
    int lane,
    int r,
    int g) {
#pragma clang fp contract(off)
    vec4_bf16 a_hi, a_lo, nl_hi, nl_lo;
    detail::split_f32x4_bf16(a_cur, a_hi, a_lo);
    detail::split_f32x4_bf16(nl_off, nl_hi, nl_lo);

    // T = a_cur @ nl_off
    __builtin_memcpy(wave_lds + r * kAgWaveMmacStride + g * 4, &nl_hi, 8u);
    __builtin_memcpy(wave_lds + r * kAgWaveMmacStride + 16 + g * 4, &nl_lo, 8u);
    prim::wait_lgkmcnt<0>();
    const Bf16x8 nl_frag = prim::ds_read_m32x16_bf16(
        wave_lds + (lane >> 2) * kAgWaveMmacStride + (lane & 3) * 8);
    prim::wait_lgkmcnt<0>();
    vec4_fp32 t_acc{0.0F, 0.0F, 0.0F, 0.0F};
    t_acc = detail::prefill_mmac_bf16(a_hi, nl_frag.b16x4[0], t_acc);
    t_acc = detail::prefill_mmac_bf16(a_hi, nl_frag.b16x4[1], t_acc);
    t_acc = detail::prefill_mmac_bf16(a_lo, nl_frag.b16x4[0], t_acc);
    const vec4_fp32 t_contig = detail::jump_to_contig_f32x4(t_acc, r, g);

    // D = T @ a_cur
    vec4_bf16 t_hi, t_lo;
    detail::split_f32x4_bf16(t_contig, t_hi, t_lo);
    __builtin_memcpy(wave_lds + r * kAgWaveMmacStride + g * 4, &a_hi, 8u);
    __builtin_memcpy(wave_lds + r * kAgWaveMmacStride + 16 + g * 4, &a_lo, 8u);
    prim::wait_lgkmcnt<0>();
    const Bf16x8 a_frag = prim::ds_read_m32x16_bf16(
        wave_lds + (lane >> 2) * kAgWaveMmacStride + (lane & 3) * 8);
    prim::wait_lgkmcnt<0>();
    vec4_fp32 d_acc{0.0F, 0.0F, 0.0F, 0.0F};
    d_acc = detail::prefill_mmac_bf16(t_hi, a_frag.b16x4[0], d_acc);
    d_acc = detail::prefill_mmac_bf16(t_hi, a_frag.b16x4[1], d_acc);
    d_acc = detail::prefill_mmac_bf16(t_lo, a_frag.b16x4[0], d_acc);
    const vec4_fp32 d_contig = detail::jump_to_contig_f32x4(d_acc, r, g);
    return vec4_fp32{
        a_cur[0] + d_contig[0], a_cur[1] + d_contig[1],
        a_cur[2] + d_contig[2], a_cur[3] + d_contig[3]};
}

// Enforce bit-exact unit diagonal (0x3f80) and strict-upper zero (0x0000) on a diagonal 16x16 block.
__device__ __forceinline__ vec4_bf16 enforce_unit_lower_diag16(
    vec4_bf16 v, int r, int g) {
    constexpr std::uint32_t kBf16One = 0x3F80u;
    const int col0 = g * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = col0 + j;
        const std::uint32_t m_lt = detail::mask_gt_i32(r, c);
        const std::uint32_t m_eq = detail::mask_eq_i32(r, c);
        const std::uint32_t val =
            detail::bfi_u32(m_eq, kBf16One, m_lt & static_cast<std::uint32_t>(v[j]));
        v[j] = static_cast<unsigned short>(val);
    }
    return v;
}

__device__ __forceinline__ vec4_fp32 invert_16x16_diag_block(
    vec4_fp32 g_diag,
    float b_row,
    std::uint16_t* wave_lds,
    int lane,
    int r,
    int g) {
#pragma clang fp contract(off)
    const int r4 = r & 3;
    const int rb4 = r >> 2;
    const int cb4 = g;
    const float neg_b = -b_row;
    const vec4_fp32 neg_l{
        g_diag[0] * neg_b, g_diag[1] * neg_b,
        g_diag[2] * neg_b, g_diag[3] * neg_b};
    const vec4_fp32 a4 = ag_diag4_inv_dpp(r4, detail::mask_eq_i32(rb4, cb4), neg_l);

    const std::uint32_t m_l48 = detail::mask_eq_i32(((rb4 & 1) << 2) | (rb4 - cb4), 5);
    const vec4_fp32 nl48{
        detail::f32_mask(m_l48, neg_l[0]), detail::f32_mask(m_l48, neg_l[1]),
        detail::f32_mask(m_l48, neg_l[2]), detail::f32_mask(m_l48, neg_l[3])};
    const vec4_fp32 a8 = ag_block_expand_split_bf16(a4, nl48, wave_lds, lane, r, g);

    const std::uint32_t m_l816 = detail::mask_eq_i32(((rb4 >> 1) << 1) | (cb4 >> 1), 2);
    const vec4_fp32 nl816{
        detail::f32_mask(m_l816, neg_l[0]), detail::f32_mask(m_l816, neg_l[1]),
        detail::f32_mask(m_l816, neg_l[2]), detail::f32_mask(m_l816, neg_l[3])};
    return ag_block_expand_split_bf16(a8, nl816, wave_lds, lane, r, g);
}

struct FwdAgKernelArgs {
    const std::uint16_t* q_ptr;
    const std::uint16_t* k_ptr;
    const float* raw_g_ptr;
    const float* beta_ptr;
    const std::int64_t* cu_seqlens_ptr;
    const std::int64_t* chunk_offsets_ptr;
    std::uint16_t* a_out_ptr;
    float* g_out_ptr;
    std::uint16_t* s_qk_out_ptr;  // [total_chunks, Hq, 32, 32] BF16
    int num_tokens;
    int num_sequences;
    int num_query_heads;
    int num_value_heads;
    int total_chunks;
    int is_varlen;
    int q_stride_elems;
    int k_stride_elems;
    float l2norm_eps;
};

// Phase A helper: load K[32,128] & Q[32,128] for one query head into 16 KiB LDS,
// export causal S_qk = Q @ K^T, and return contiguous FP32 Gram block (waves 0, 1, 2).
template <bool FuseL2Norm>
__device__ __forceinline__ vec4_fp32 ag_phase_a_one_head(
    AgPhaseALds& phase_a,
    const FwdAgKernelArgs& args,
    std::int64_t tok0,
    int valid_rows,
    int chunk_id,
    int hq,
    int nqh,
    int wave,
    int lane,
    int r,
    int g) {
    const std::uint16_t* k_chunk =
        args.k_ptr + tok0 * static_cast<std::int64_t>(args.k_stride_elems) +
        static_cast<std::int64_t>(hq) * 128LL;
    const bool compute_s = (args.s_qk_out_ptr != nullptr);
    const std::uint16_t* q_chunk = compute_s
        ? (args.q_ptr + tok0 * static_cast<std::int64_t>(args.q_stride_elems) +
           static_cast<std::int64_t>(hq) * 128LL)
        : nullptr;

    vec4_fp32 g_acc{0.0F, 0.0F, 0.0F, 0.0F};
    vec4_fp32 s_acc{0.0F, 0.0F, 0.0F, 0.0F};

#if defined(__gfx938__)
    const bool use_mls =
        (!FuseL2Norm) && (valid_rows == 32) &&
        ((args.k_stride_elems & 7) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(k_chunk) & 15u) == 0u) &&
        (!compute_s || (((args.q_stride_elems & 7) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(q_chunk) & 15u) == 0u)));
    if (use_mls) {
        // Direct global -> LDS 32x32 hardware matrix load (0 VGPR round-trip, 0 ds_write, 0 bank conflict!).
        prim::publish_32x32_bf16_matrix_gfx938(
            phase_a.k_lds + wave * 1024, k_chunk + wave * 32, args.k_stride_elems);
        if (compute_s) {
            prim::publish_32x32_bf16_matrix_gfx938(
                phase_a.q_lds + wave * 1024, q_chunk + wave * 32, args.q_stride_elems);
        }
        prim::wait_vmcnt<0, true>();

        if (wave == 0) {
            Bf16x8 k_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<0>(phase_a.k_lds);
            Bf16x8 q_cur{};
            if (compute_s) {
                q_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<0>(phase_a.q_lds);
            }
#pragma unroll
            for (int wt = 0; wt < 4; ++wt) {
                Bf16x8 k_nxt{}, q_nxt{};
                if (wt + 1 < 4) {
                    k_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<0>(phase_a.k_lds + (wt + 1) * 1024);
                    if (compute_s) {
                        q_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<0>(phase_a.q_lds + (wt + 1) * 1024);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<1>();
                    }
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                g_acc = detail::prefill_mmac_bf16(k_cur.b16x4[0], k_cur.b16x4[0], g_acc);
                g_acc = detail::prefill_mmac_bf16(k_cur.b16x4[1], k_cur.b16x4[1], g_acc);
                if (compute_s) {
                    s_acc = detail::prefill_mmac_bf16(q_cur.b16x4[0], k_cur.b16x4[0], s_acc);
                    s_acc = detail::prefill_mmac_bf16(q_cur.b16x4[1], k_cur.b16x4[1], s_acc);
                }
                k_cur = k_nxt;
                q_cur = q_nxt;
            }
        } else if (wave == 1) {
            Bf16x8 k1_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(phase_a.k_lds);
            Bf16x8 k0_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<0>(phase_a.k_lds);
            Bf16x8 q1_cur{};
            if (compute_s) {
                q1_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(phase_a.q_lds);
            }
#pragma unroll
            for (int wt = 0; wt < 4; ++wt) {
                Bf16x8 k1_nxt{}, k0_nxt{}, q1_nxt{};
                if (wt + 1 < 4) {
                    k1_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(phase_a.k_lds + (wt + 1) * 1024);
                    k0_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<0>(phase_a.k_lds + (wt + 1) * 1024);
                    if (compute_s) {
                        q1_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(phase_a.q_lds + (wt + 1) * 1024);
                        prim::wait_lgkmcnt<3>();
                    } else {
                        prim::wait_lgkmcnt<2>();
                    }
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                g_acc = detail::prefill_mmac_bf16(k1_cur.b16x4[0], k0_cur.b16x4[0], g_acc);
                g_acc = detail::prefill_mmac_bf16(k1_cur.b16x4[1], k0_cur.b16x4[1], g_acc);
                if (compute_s) {
                    s_acc = detail::prefill_mmac_bf16(q1_cur.b16x4[0], k0_cur.b16x4[0], s_acc);
                    s_acc = detail::prefill_mmac_bf16(q1_cur.b16x4[1], k0_cur.b16x4[1], s_acc);
                }
                k1_cur = k1_nxt;
                k0_cur = k0_nxt;
                q1_cur = q1_nxt;
            }
        } else if (wave == 2) {
            Bf16x8 k1_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(phase_a.k_lds);
#pragma unroll
            for (int wt = 0; wt < 4; ++wt) {
                Bf16x8 k1_nxt{};
                if (wt + 1 < 4) {
                    k1_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(phase_a.k_lds + (wt + 1) * 1024);
                    prim::wait_lgkmcnt<1>();
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                g_acc = detail::prefill_mmac_bf16(k1_cur.b16x4[0], k1_cur.b16x4[0], g_acc);
                g_acc = detail::prefill_mmac_bf16(k1_cur.b16x4[1], k1_cur.b16x4[1], g_acc);
                k1_cur = k1_nxt;
            }
        } else if (compute_s) {
            Bf16x8 q1_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(phase_a.q_lds);
            Bf16x8 k1_cur = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(phase_a.k_lds);
#pragma unroll
            for (int wt = 0; wt < 4; ++wt) {
                Bf16x8 q1_nxt{}, k1_nxt{};
                if (wt + 1 < 4) {
                    q1_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(phase_a.q_lds + (wt + 1) * 1024);
                    k1_nxt = prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(phase_a.k_lds + (wt + 1) * 1024);
                    prim::wait_lgkmcnt<2>();
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                s_acc = detail::prefill_mmac_bf16(q1_cur.b16x4[0], k1_cur.b16x4[0], s_acc);
                s_acc = detail::prefill_mmac_bf16(q1_cur.b16x4[1], k1_cur.b16x4[1], s_acc);
                q1_cur = q1_nxt;
                k1_cur = k1_nxt;
            }
        }
    } else
#endif
    {
        load_32x128_to_lds<FuseL2Norm>(
            phase_a.k_lds, k_chunk, args.k_stride_elems, valid_rows, args.l2norm_eps, wave, lane);
        if (compute_s) {
            load_32x128_to_lds<FuseL2Norm>(
                phase_a.q_lds, q_chunk, args.q_stride_elems, valid_rows, args.l2norm_eps, wave, lane);
        }
        prim::wait_vmcnt<0>();
        prim::wait_lgkmcnt<0, true>();

        if (wave == 0) {
#pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                const vec4_bf16 k0 = load_qk_lds_bf16x4(phase_a.k_lds, r, ks, g);
                g_acc = detail::prefill_mmac_bf16(k0, k0, g_acc);
                if (compute_s) {
                    const vec4_bf16 q0 = load_qk_lds_bf16x4(phase_a.q_lds, r, ks, g);
                    s_acc = detail::prefill_mmac_bf16(q0, k0, s_acc);
                }
            }
        } else if (wave == 1) {
#pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                const vec4_bf16 k1 = load_qk_lds_bf16x4(phase_a.k_lds, 16 + r, ks, g);
                const vec4_bf16 k0 = load_qk_lds_bf16x4(phase_a.k_lds, r, ks, g);
                g_acc = detail::prefill_mmac_bf16(k1, k0, g_acc);
                if (compute_s) {
                    const vec4_bf16 q1 = load_qk_lds_bf16x4(phase_a.q_lds, 16 + r, ks, g);
                    s_acc = detail::prefill_mmac_bf16(q1, k0, s_acc);
                }
            }
        } else if (wave == 2) {
#pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                const vec4_bf16 k1 = load_qk_lds_bf16x4(phase_a.k_lds, 16 + r, ks, g);
                g_acc = detail::prefill_mmac_bf16(k1, k1, g_acc);
            }
        } else if (compute_s) {
#pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                const vec4_bf16 q1 = load_qk_lds_bf16x4(phase_a.q_lds, 16 + r, ks, g);
                const vec4_bf16 k1 = load_qk_lds_bf16x4(phase_a.k_lds, 16 + r, ks, g);
                s_acc = detail::prefill_mmac_bf16(q1, k1, s_acc);
            }
        }
    }

    if (compute_s) {
        std::uint16_t* s_dst =
            args.s_qk_out_ptr +
            (static_cast<std::int64_t>(chunk_id) * static_cast<std::int64_t>(nqh) +
             static_cast<std::int64_t>(hq)) * 1024LL;
        if (wave == 0) {
            vec4_bf16 s00 = detail::jump_f32x4_to_contig_bf16x4(s_acc, r, g);
            const int col0 = g * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (r >= valid_rows || (col0 + j) > r) s00[j] = 0u;
            }
            *detail::as_global_mut<vec4_bf16>(s_dst + r * 32 + col0) = s00;
            // Upper-right block (01) of workspace S_qk is strictly non-causal and never read by Stage 2.
        } else if (wave == 1) {
            vec4_bf16 s10 = detail::jump_f32x4_to_contig_bf16x4(s_acc, r, g);
            if (16 + r >= valid_rows) s10 = vec4_bf16{0u, 0u, 0u, 0u};
            *detail::as_global_mut<vec4_bf16>(s_dst + (16 + r) * 32 + g * 4) = s10;
        } else if (wave == 3) {
            vec4_bf16 s11 = detail::jump_f32x4_to_contig_bf16x4(s_acc, r, g);
            const int col0 = g * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((16 + r) >= valid_rows || (col0 + j) > r) s11[j] = 0u;
            }
            *detail::as_global_mut<vec4_bf16>(s_dst + (16 + r) * 32 + 16 + col0) = s11;
        }
    }

    vec4_fp32 g_contig{0.0F, 0.0F, 0.0F, 0.0F};
    if (wave < 3) {
        g_contig = detail::jump_to_contig_f32x4(g_acc, r, g);
    }
    return g_contig;
}

// GQA=1 2-Head Paired Stage 1 kernel: processes (hq0 = 2*pair, hq1 = 2*pair + 1) in one 16 KiB CTA
// so ALL 4 waves run Phase B in parallel (2.0x Phase B utilization, 2x fewer CTAs, contiguous head strip!).
template <bool FuseL2Norm>
__global__ __launch_bounds__(256, 4)
void fwd_ag_qk_gqa1_pair_gfx938_kernel(FwdAgKernelArgs args) {
#pragma clang fp contract(off)
#if defined(__gfx936__) || defined(__gfx938__)
    __shared__ AgLdsStorage lds;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = prim::readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;

    const int nqh = prim::readfirstlane(args.num_query_heads);
    const int nvh = prim::readfirstlane(args.num_value_heads);
    const int pair_idx = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int chunk_id = prim::readfirstlane(static_cast<int>(blockIdx.y));
    const int hq0 = pair_idx * 2;
    if (chunk_id >= args.total_chunks || hq0 + 1 >= nqh) return;

    std::int64_t tok0 = 0;
    int valid_rows = 0;
    bool exact32 = false;
    if (args.is_varlen == 0) {
        if ((args.num_tokens & 31) == 0) {
            exact32 = true;
            tok0 = static_cast<std::int64_t>(chunk_id) * 32LL;
            valid_rows = 32;
        }
    } else if (args.cu_seqlens_ptr != nullptr && args.num_sequences > 0) {
        const auto* cu_p = detail::as_global_const<std::int64_t>(args.cu_seqlens_ptr);
        const std::int64_t cu0 = detail::readfirstlane_i64(cu_p[0]);
        const std::int64_t cuN = detail::readfirstlane_i64(cu_p[args.num_sequences]);
        if ((cuN - cu0) == static_cast<std::int64_t>(args.total_chunks) * 32LL) {
            exact32 = true;
            tok0 = cu0 + static_cast<std::int64_t>(chunk_id) * 32LL;
            valid_rows = 32;
        }
    }
    if (!exact32) {
        const bool active = detail::locate_chunk_span(
            args.is_varlen, args.num_tokens, args.num_sequences, args.total_chunks,
            args.cu_seqlens_ptr, args.chunk_offsets_ptr, chunk_id, tok0, valid_rows);
        tok0 = detail::readfirstlane_i64(tok0);
        valid_rows = prim::readfirstlane(valid_rows);
        if (!active || valid_rows <= 0) return;
    }

    const vec4_fp32 g_contig0 = ag_phase_a_one_head<FuseL2Norm>(
        lds.a, args, tok0, valid_rows, chunk_id, hq0, nqh, wave, lane, r, g);
    prim::s_barrier();
    const vec4_fp32 g_contig1 = ag_phase_a_one_head<FuseL2Norm>(
        lds.a, args, tok0, valid_rows, chunk_id, hq0 + 1, nqh, wave, lane, r, g);
    prim::s_barrier();

    const int g_off = gram_idx4(r, g);
    if (wave < 3) {
        __builtin_memcpy(lds.bp.gram[0] + wave * 256 + g_off, &g_contig0, 16u);
        __builtin_memcpy(lds.bp.gram[1] + wave * 256 + g_off, &g_contig1, 16u);
    }
    prim::wait_lgkmcnt<0, true>();

    // Phase B: ALL 4 waves active (wave 0/2 -> hq0, wave 1/3 -> hq1)!
    const int h_sub = wave & 1;
    const bool is_blk1 = (wave >= 2);
    const int hv = hq0 + h_sub;

    float my_beta = 0.0F;
    float my_g = 0.0F;
    if (lane < valid_rows) {
        const std::int64_t bg_idx =
            (tok0 + static_cast<std::int64_t>(lane)) * static_cast<std::int64_t>(nvh) +
            static_cast<std::int64_t>(hv);
        my_beta = args.beta_ptr[bg_idx];
        if (!is_blk1) {
            my_g = args.raw_g_ptr[bg_idx];
        }
    }
    if (!is_blk1) {
        const float g_pref = detail::scan_prefix_32(my_g, lane);
        if (lane < valid_rows) {
            const std::int64_t g_idx =
                (tok0 + static_cast<std::int64_t>(lane)) * static_cast<std::int64_t>(nvh) +
                static_cast<std::int64_t>(hv);
            args.g_out_ptr[g_idx] = g_pref;
        }
    }
    const float b_row = prim::bpermute_f32(my_beta, (is_blk1 ? 16 : 0) + r);
    vec4_fp32 g_diag{};
    __builtin_memcpy(&g_diag, lds.bp.gram[h_sub] + (is_blk1 ? 512 : 0) + g_off, 16u);
    prim::wait_lgkmcnt<0>();

    std::uint16_t* my_lds = lds.bp.wave_mmac + wave * kAgWaveMmacElems;
    const vec4_fp32 a16 = invert_16x16_diag_block(g_diag, b_row, my_lds, lane, r, g);

    vec4_bf16 a16_hi, a16_lo;
    detail::split_f32x4_bf16(a16, a16_hi, a16_lo);
    const vec4_bf16 a16_out = enforce_unit_lower_diag16(a16_hi, r, g);

    vec4_fp32 t10{0.0F, 0.0F, 0.0F, 0.0F};
    vec4_bf16 a11_bf16{0u, 0u, 0u, 0u};

    if (!is_blk1) {
        std::uint16_t* handoff_lds = lds.bp.wave_mmac + h_sub * kAgWaveMmacElems;
        __builtin_memcpy(handoff_lds + r * kAgWaveMmacStride + g * 4, &a16_hi, 8u);
        __builtin_memcpy(handoff_lds + r * kAgWaveMmacStride + 16 + g * 4, &a16_lo, 8u);

        if (r < valid_rows) {
            const std::int64_t a_row_off =
                ((tok0 + static_cast<std::int64_t>(r)) * static_cast<std::int64_t>(nvh) +
                 static_cast<std::int64_t>(hv)) * 32LL;
            auto* a_row = detail::as_global_mut<vec4_bf16>(args.a_out_ptr + a_row_off);
            a_row[g] = a16_out;
            a_row[4 + g] = vec4_bf16{0u, 0u, 0u, 0u};
        }
    } else {
        a11_bf16 = a16_out;
        vec4_fp32 g10{};
        __builtin_memcpy(&g10, lds.bp.gram[h_sub] + 256 + g_off, 16u);
        prim::wait_lgkmcnt<0>();
        const float neg_b = -b_row;
        const vec4_fp32 nl10{
            g10[0] * neg_b, g10[1] * neg_b, g10[2] * neg_b, g10[3] * neg_b};
        t10 = ag_matmul_16x16_split_bf16(a16, nl10, my_lds, lane, r, g);
    }
    prim::wait_lgkmcnt<0, true>();

    if (is_blk1) {
        std::uint16_t* handoff_lds = lds.bp.wave_mmac + h_sub * kAgWaveMmacElems;
        const Bf16x8 a00_frag = prim::ds_read_m32x16_bf16(
            handoff_lds + (lane >> 2) * kAgWaveMmacStride + (lane & 3) * 8);
        prim::wait_lgkmcnt<0>();
        vec4_bf16 t10_hi, t10_lo;
        detail::split_f32x4_bf16(t10, t10_hi, t10_lo);
        vec4_fp32 a10_acc{0.0F, 0.0F, 0.0F, 0.0F};
        a10_acc = detail::prefill_mmac_bf16(t10_hi, a00_frag.b16x4[0], a10_acc);
        a10_acc = detail::prefill_mmac_bf16(t10_hi, a00_frag.b16x4[1], a10_acc);
        a10_acc = detail::prefill_mmac_bf16(t10_lo, a00_frag.b16x4[0], a10_acc);
        const vec4_bf16 a10_bf16 = detail::jump_f32x4_to_contig_bf16x4(a10_acc, r, g);
        if ((16 + r) < valid_rows) {
            const std::int64_t a_row_off =
                ((tok0 + static_cast<std::int64_t>(16 + r)) * static_cast<std::int64_t>(nvh) +
                 static_cast<std::int64_t>(hv)) * 32LL;
            auto* a_row = detail::as_global_mut<vec4_bf16>(args.a_out_ptr + a_row_off);
            a_row[g] = a10_bf16;
            a_row[4 + g] = a11_bf16;
        }
    }
#else
    (void)args;
#endif
}

template <bool SplitQuad, bool FuseL2Norm>
__global__ __launch_bounds__(256, 4)
void fwd_ag_qk_gfx938_kernel(FwdAgKernelArgs args) {
#pragma clang fp contract(off)
#if defined(__gfx936__) || defined(__gfx938__)
    __shared__ AgLdsStorage lds;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = prim::readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;

    const int nqh = prim::readfirstlane(args.num_query_heads);
    const int nvh = prim::readfirstlane(args.num_value_heads);
    const int gqa_ratio = prim::readfirstlane(nvh / nqh);
    const int hq = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int chunk_id = prim::readfirstlane(static_cast<int>(blockIdx.y));
    if (chunk_id >= args.total_chunks || hq >= nqh) return;

    std::int64_t tok0 = 0;
    int valid_rows = 0;
    bool exact32 = false;
    if (args.is_varlen == 0) {
        if ((args.num_tokens & 31) == 0) {
            exact32 = true;
            tok0 = static_cast<std::int64_t>(chunk_id) * 32LL;
            valid_rows = 32;
        }
    } else if (args.cu_seqlens_ptr != nullptr && args.num_sequences > 0) {
        const auto* cu_p = detail::as_global_const<std::int64_t>(args.cu_seqlens_ptr);
        const std::int64_t cu0 = detail::readfirstlane_i64(cu_p[0]);
        const std::int64_t cuN = detail::readfirstlane_i64(cu_p[args.num_sequences]);
        if ((cuN - cu0) == static_cast<std::int64_t>(args.total_chunks) * 32LL) {
            exact32 = true;
            tok0 = cu0 + static_cast<std::int64_t>(chunk_id) * 32LL;
            valid_rows = 32;
        }
    }
    if (!exact32) {
        const bool active = detail::locate_chunk_span(
            args.is_varlen, args.num_tokens, args.num_sequences, args.total_chunks,
            args.cu_seqlens_ptr, args.chunk_offsets_ptr, chunk_id, tok0, valid_rows);
        tok0 = detail::readfirstlane_i64(tok0);
        valid_rows = prim::readfirstlane(valid_rows);
        if (!active || valid_rows <= 0) return;
    }

        // --------------------------------------------------------------------
        // Phase A: Load K[32,128] & Q[32,128] into 16 KiB LDS -> K@K^T & Q@K^T
        // --------------------------------------------------------------------
        const vec4_fp32 g_contig = ag_phase_a_one_head<FuseL2Norm>(
            lds.a, args, tok0, valid_rows, chunk_id, hq, nqh, wave, lane, r, g);
        prim::s_barrier();

        const int g_off = gram_idx4(r, g);
        if (wave < 3) {
            __builtin_memcpy(lds.b.gram + wave * 256 + g_off, &g_contig, 16u);
        }
        prim::wait_lgkmcnt<0, true>();

        // --------------------------------------------------------------------
        // Phase B: Per-hv prefix sum `g` + 2-term BF16-split 32x32 inverse `A`
        // --------------------------------------------------------------------
        if constexpr (SplitQuad) {
            // GQA in {1, 2}: parallelize A00 (waves 0/1) and A11+T10 (waves 2/3) across all 4 waves!
            const int hv_sub = (gqa_ratio == 2) ? (wave & 1) : 0;
            const bool is_blk1 = (wave >= 2);
            const bool wave_active = (gqa_ratio == 2) || (wave == 0 || wave == 2);
            const int hv = hq * gqa_ratio + hv_sub;

            vec4_fp32 t10{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_bf16 a11_bf16{0u, 0u, 0u, 0u};

            if (wave_active) {
                float my_beta = 0.0F;
                float my_g = 0.0F;
                if (lane < valid_rows) {
                    const std::int64_t bg_idx =
                        (tok0 + static_cast<std::int64_t>(lane)) * static_cast<std::int64_t>(nvh) +
                        static_cast<std::int64_t>(hv);
                    my_beta = args.beta_ptr[bg_idx];
                    if (!is_blk1) {
                        my_g = args.raw_g_ptr[bg_idx];
                    }
                }
                if (!is_blk1) {
                    const float g_pref = detail::scan_prefix_32(my_g, lane);
                    if (lane < valid_rows) {
                        const std::int64_t g_idx =
                            (tok0 + static_cast<std::int64_t>(lane)) * static_cast<std::int64_t>(nvh) +
                            static_cast<std::int64_t>(hv);
                        args.g_out_ptr[g_idx] = g_pref;
                    }
                }
                const float b_row = prim::bpermute_f32(my_beta, (is_blk1 ? 16 : 0) + r);
                vec4_fp32 g_diag{};
                __builtin_memcpy(
                    &g_diag, lds.b.gram + (is_blk1 ? 512 : 0) + g_off, 16u);
                prim::wait_lgkmcnt<0>();

                std::uint16_t* my_lds = lds.b.wave_mmac + wave * kAgWaveMmacElems;
                const vec4_fp32 a16 = invert_16x16_diag_block(g_diag, b_row, my_lds, lane, r, g);

                vec4_bf16 a16_hi, a16_lo;
                detail::split_f32x4_bf16(a16, a16_hi, a16_lo);
                const vec4_bf16 a16_out = enforce_unit_lower_diag16(a16_hi, r, g);

                if (!is_blk1) {
                    std::uint16_t* handoff_lds = lds.b.wave_mmac + hv_sub * kAgWaveMmacElems;
                    __builtin_memcpy(handoff_lds + r * kAgWaveMmacStride + g * 4, &a16_hi, 8u);
                    __builtin_memcpy(handoff_lds + r * kAgWaveMmacStride + 16 + g * 4, &a16_lo, 8u);

                    if (r < valid_rows) {
                        const std::int64_t a_row_off =
                            ((tok0 + static_cast<std::int64_t>(r)) * static_cast<std::int64_t>(nvh) +
                             static_cast<std::int64_t>(hv)) * 32LL;
                        __builtin_memcpy(args.a_out_ptr + a_row_off + g * 4, &a16_out, 8u);
                        const vec4_bf16 zero4{0u, 0u, 0u, 0u};
                        __builtin_memcpy(args.a_out_ptr + a_row_off + 16 + g * 4, &zero4, 8u);
                    }
                } else {
                    a11_bf16 = a16_out;
                    vec4_fp32 g10{};
                    __builtin_memcpy(&g10, lds.b.gram + 256 + g_off, 16u);
                    prim::wait_lgkmcnt<0>();
                    const float neg_b = -b_row;
                    const vec4_fp32 nl10{
                        g10[0] * neg_b, g10[1] * neg_b, g10[2] * neg_b, g10[3] * neg_b};
                    t10 = ag_matmul_16x16_split_bf16(a16, nl10, my_lds, lane, r, g);
                }
            }
            prim::wait_lgkmcnt<0, true>();

            if (wave_active && is_blk1) {
                std::uint16_t* handoff_lds = lds.b.wave_mmac + hv_sub * kAgWaveMmacElems;
                const Bf16x8 a00_frag = prim::ds_read_m32x16_bf16(
            handoff_lds + (lane >> 2) * kAgWaveMmacStride + (lane & 3) * 8);
                prim::wait_lgkmcnt<0>();
                vec4_bf16 t10_hi, t10_lo;
                detail::split_f32x4_bf16(t10, t10_hi, t10_lo);
                vec4_fp32 a10_acc{0.0F, 0.0F, 0.0F, 0.0F};
                a10_acc = detail::prefill_mmac_bf16(t10_hi, a00_frag.b16x4[0], a10_acc);
                a10_acc = detail::prefill_mmac_bf16(t10_hi, a00_frag.b16x4[1], a10_acc);
                a10_acc = detail::prefill_mmac_bf16(t10_lo, a00_frag.b16x4[0], a10_acc);
                const vec4_bf16 a10_bf16 =
                    detail::jump_f32x4_to_contig_bf16x4(a10_acc, r, g);
                if ((16 + r) < valid_rows) {
                    const std::int64_t a_row_off =
                        ((tok0 + static_cast<std::int64_t>(16 + r)) * static_cast<std::int64_t>(nvh) +
                         static_cast<std::int64_t>(hv)) * 32LL;
                    __builtin_memcpy(args.a_out_ptr + a_row_off + g * 4, &a10_bf16, 8u);
                    __builtin_memcpy(args.a_out_ptr + a_row_off + 16 + g * 4, &a11_bf16, 8u);
                }
            }
        } else {
            // GQA >= 3: each wave handles one full hv independently (looping by 4 for GQA > 4).
#pragma unroll 1
            for (int hv_base = 0; hv_base < gqa_ratio; hv_base += 4) {
                const int hv_sub = hv_base + wave;
                if (hv_sub < gqa_ratio) {
                    const int hv = hq * gqa_ratio + hv_sub;
                    float my_beta = 0.0F;
                    float my_g = 0.0F;
                    if (lane < valid_rows) {
                        const std::int64_t bg_idx =
                            (tok0 + static_cast<std::int64_t>(lane)) * static_cast<std::int64_t>(nvh) +
                            static_cast<std::int64_t>(hv);
                        my_beta = args.beta_ptr[bg_idx];
                        my_g = args.raw_g_ptr[bg_idx];
                    }
                    const float g_pref = detail::scan_prefix_32(my_g, lane);
                    if (lane < valid_rows) {
                        const std::int64_t g_idx =
                            (tok0 + static_cast<std::int64_t>(lane)) * static_cast<std::int64_t>(nvh) +
                            static_cast<std::int64_t>(hv);
                        args.g_out_ptr[g_idx] = g_pref;
                    }
                    const float b_lo = prim::bpermute_f32(my_beta, r);
                    const float b_hi = prim::bpermute_f32(my_beta, 16 + r);

                    vec4_fp32 g00{}, g10{}, g11{};
                    __builtin_memcpy(&g00, lds.b.gram + 0 + g_off, 16u);
                    __builtin_memcpy(&g10, lds.b.gram + 256 + g_off, 16u);
                    __builtin_memcpy(&g11, lds.b.gram + 512 + g_off, 16u);
                    prim::wait_lgkmcnt<0>();

                    std::uint16_t* my_lds = lds.b.wave_mmac + wave * kAgWaveMmacElems;
                    const vec4_fp32 a00 = invert_16x16_diag_block(g00, b_lo, my_lds, lane, r, g);
                    const vec4_fp32 a11 = invert_16x16_diag_block(g11, b_hi, my_lds, lane, r, g);

                    const float neg_b_hi = -b_hi;
                    const vec4_fp32 nl10{
                        g10[0] * neg_b_hi, g10[1] * neg_b_hi,
                        g10[2] * neg_b_hi, g10[3] * neg_b_hi};
                    const vec4_fp32 t10 = ag_matmul_16x16_split_bf16(a11, nl10, my_lds, lane, r, g);
                    const vec4_fp32 a10 = ag_matmul_16x16_split_bf16(t10, a00, my_lds, lane, r, g);

                    const vec4_bf16 a00_out =
                        enforce_unit_lower_diag16(detail::pack_f32x4_bf16_rne(a00), r, g);
                    const vec4_bf16 a11_out =
                        enforce_unit_lower_diag16(detail::pack_f32x4_bf16_rne(a11), r, g);
                    const vec4_bf16 a10_out = detail::pack_f32x4_bf16_rne(a10);
                    const vec4_bf16 zero4{0u, 0u, 0u, 0u};

                    if (r < valid_rows) {
                        const std::int64_t a_row_off =
                            ((tok0 + static_cast<std::int64_t>(r)) * static_cast<std::int64_t>(nvh) +
                             static_cast<std::int64_t>(hv)) * 32LL;
                        __builtin_memcpy(args.a_out_ptr + a_row_off + g * 4, &a00_out, 8u);
                        __builtin_memcpy(args.a_out_ptr + a_row_off + 16 + g * 4, &zero4, 8u);
                    }
                    if ((16 + r) < valid_rows) {
                        const std::int64_t a_row_off =
                            ((tok0 + static_cast<std::int64_t>(16 + r)) * static_cast<std::int64_t>(nvh) +
                             static_cast<std::int64_t>(hv)) * 32LL;
                        __builtin_memcpy(args.a_out_ptr + a_row_off + g * 4, &a10_out, 8u);
                        __builtin_memcpy(args.a_out_ptr + a_row_off + 16 + g * 4, &a11_out, 8u);
                    }
                }
            }
        }
#else
    (void)args;
#endif
}

}  // namespace

int launch_fwd_ag(
    const FwdProblem& p,
    const FwdInputs& in,
    const FwdOutputs& out,
    const FwdWorkspaceSlices& ws,
    const FwdAutoCpDevice& cp,
    hipStream_t stream) {
    (void)cp;
    if (!in.q_ptr || !in.k_ptr || !in.raw_g_ptr || !in.beta_ptr ||
        !out.a_ptr || !out.g_ptr) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const int nqh = p.num_query_heads;
    const int nvh = p.num_value_heads;
    if (nqh <= 0 || nvh <= 0 || (nvh % nqh) != 0 || p.total_chunks <= 0) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }

    const std::size_t s_qk_req = query_prefill_extra_workspace_bytes(p);
    std::uint16_t* s_qk_out =
        (s_qk_req > 0u && ws.prefill_extra_ptr != nullptr && ws.prefill_extra_bytes >= s_qk_req)
            ? static_cast<std::uint16_t*>(ws.prefill_extra_ptr)
            : nullptr;

    FwdAgKernelArgs args{};
    args.q_ptr = static_cast<const std::uint16_t*>(in.q_ptr);
    args.k_ptr = static_cast<const std::uint16_t*>(in.k_ptr);
    args.raw_g_ptr = in.raw_g_ptr;
    args.beta_ptr = in.beta_ptr;
    args.cu_seqlens_ptr = in.cu_seqlens_ptr;
    args.chunk_offsets_ptr = in.chunk_offsets_ptr;
    args.a_out_ptr = static_cast<std::uint16_t*>(out.a_ptr);
    args.g_out_ptr = out.g_ptr;
    args.s_qk_out_ptr = s_qk_out;
    args.num_tokens = p.num_tokens;
    args.num_sequences = p.num_sequences;
    args.num_query_heads = nqh;
    args.num_value_heads = nvh;
    args.total_chunks = p.total_chunks;
    args.is_varlen = p.is_varlen;
    args.q_stride_elems = (p.q_row_stride_elems > 0) ? p.q_row_stride_elems : (nqh * 128);
    args.k_stride_elems = (p.k_row_stride_elems > 0) ? p.k_row_stride_elems : (nqh * 128);
    args.l2norm_eps = p.l2norm_eps;

    const int gqa_ratio = nvh / nqh;
    const bool fuse_l2 = (p.use_qk_l2norm != 0);
    if (gqa_ratio == 1 && (nqh & 1) == 0) {
        const dim3 grid(static_cast<unsigned>(nqh >> 1), static_cast<unsigned>(p.total_chunks));
        if (fuse_l2) {
            hipLaunchKernelGGL(
                (fwd_ag_qk_gqa1_pair_gfx938_kernel<true>),
                grid, dim3(256u), 0, stream, args);
        } else {
            hipLaunchKernelGGL(
                (fwd_ag_qk_gqa1_pair_gfx938_kernel<false>),
                grid, dim3(256u), 0, stream, args);
        }
    } else if (gqa_ratio <= 2) {
        const dim3 grid(static_cast<unsigned>(nqh), static_cast<unsigned>(p.total_chunks));
        if (fuse_l2) {
            hipLaunchKernelGGL(
                (fwd_ag_qk_gfx938_kernel<true, true>),
                grid, dim3(256u), 0, stream, args);
        } else {
            hipLaunchKernelGGL(
                (fwd_ag_qk_gfx938_kernel<true, false>),
                grid, dim3(256u), 0, stream, args);
        }
    } else {
        const dim3 grid(static_cast<unsigned>(nqh), static_cast<unsigned>(p.total_chunks));
        if (fuse_l2) {
            hipLaunchKernelGGL(
                (fwd_ag_qk_gfx938_kernel<false, true>),
                grid, dim3(256u), 0, stream, args);
        } else {
            hipLaunchKernelGGL(
                (fwd_ag_qk_gfx938_kernel<false, false>),
                grid, dim3(256u), 0, stream, args);
        }
    }
    return (hipGetLastError() == hipSuccess) ? FLASH_QLA_STATUS_SUCCESS : FLASH_QLA_STATUS_HIP_ERROR;
}

}  // namespace flashqla::gfx938::prefill
