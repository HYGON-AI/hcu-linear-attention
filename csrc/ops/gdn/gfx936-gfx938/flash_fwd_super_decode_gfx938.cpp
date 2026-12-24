// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// FlashQLA gfx938/gfx936 4-in-1 Fused Super Decode:
//   (1) Direct strided read from in_proj (qkvzba / mixed_qkvz+mixed_ba / mixed_qkv+z+a+b)
//   (2) In-place causal_conv1d_update (d_conv in {2,3,4}) + optional SiLU (zero GQA conv_state race)
//   (3) Native BF16 / FP32 V-first GDN recurrent update (nontemporal load + slc store)
//   (4) In-register RMSNormGated (norm_before_gate=T/F, shared/full BF16/FP32 weight, optional z)

#define FLASHQLA_GFX938_DECODE_IMPL
#include "ops/gdn/gfx936-gfx938/decode_gfx938.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace flashqla::gfx938::decode {
namespace {

using namespace flashqla::gfx938::decode::detail;

#if defined(__gfx936__) || defined(__gfx938__)

__device__ __forceinline__ float sdec_load_scalar_bf16_or_f32(const void* ptr, std::int64_t idx, bool is_fp32) {
    if (is_fp32) {
        return ((DecConstGlobalF32*)ptr)[idx];
    }
    return dec_bf16_bits_to_f32(((DecConstGlobalU16*)ptr)[idx]);
}

__device__ __forceinline__ void sdec_store_scalar_bf16_or_f32(void* ptr, std::int64_t idx, float val, bool is_fp32) {
    if (is_fp32) {
        ((DecGlobalF32*)ptr)[idx] = val;
    } else {
        ((DecGlobalU16*)ptr)[idx] = dec_f32_to_bf16_fast(val);
    }
}

__device__ __forceinline__ std::int64_t sdec_resolve_slot(const void* idx_ptr, int b, bool idx_is_i32) {
    if (idx_ptr == nullptr) return static_cast<std::int64_t>(b);
    if (idx_is_i32) {
        return static_cast<std::int64_t>(dec_readfirstlane_i32(
            ((DecConstGlobalI32*)idx_ptr)[b]));
    }
    const std::int64_t v = ((DecConstGlobalI64*)idx_ptr)[b];
    const std::uint32_t lo = static_cast<std::uint32_t>(
        dec_readfirstlane_i32(static_cast<int>(static_cast<std::uint64_t>(v) & 0xffffffffULL)));
    const std::uint32_t hi = static_cast<std::uint32_t>(
        dec_readfirstlane_i32(static_cast<int>(static_cast<std::uint64_t>(v) >> 32)));
    return static_cast<std::int64_t>((static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo));
}

// Single-channel causal_conv1d_update (d_conv in {2, 3, 4}, vectorized fast path for
// BF16 d_conv == 4 with contiguous weight [conv_dim, 4]) + optional SiLU.
template <typename ParamsPtr>
__device__ __forceinline__ float sdec_conv1d_channel(
    std::uint16_t x_raw_u16,
    std::int64_t slot_idx,
    std::int64_t ch,
    ParamsPtr p,
    int uflags) {
    const float x_new = dec_bf16_bits_to_f32(x_raw_u16);
    if ((uflags & FLASH_QLA_SUPER_DECODE_FLAG_SKIP_CONV) != 0 || p->conv_state_ptr == nullptr) {
        return x_new;
    }
    const bool cs_f32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_CONV_STATE_IS_FP32) != 0;
    const bool cw_f32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_CONV_W_IS_FP32) != 0;
    const bool cb_f32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_CONV_BIAS_IS_FP32) != 0;
    const bool do_silu = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_CONV_SILU) != 0;
    const int d_conv = dec_readfirstlane_i32(p->conv_width);

    const std::int64_t cs_base = slot_idx * p->conv_state_slot_stride_elems + ch * p->conv_state_dim_stride_elems;
    const std::int64_t cs_t = p->conv_state_tok_stride_elems;
    const std::int64_t cw_base = ch * p->conv_w_dim_stride_elems;
    const std::int64_t cw_t = p->conv_w_tok_stride_elems;

    float acc = (p->conv_bias_ptr != nullptr)
        ? sdec_load_scalar_bf16_or_f32(p->conv_bias_ptr, ch, cb_f32)
        : 0.0F;

    if (__builtin_expect(
            d_conv == 4 && !cs_f32 && !cw_f32 && cw_t == 1 && p->conv_w_dim_stride_elems == 4 &&
                ((reinterpret_cast<std::uintptr_t>(p->conv_weight_ptr) & 7u) == 0u),
            1)) {
        auto* const cs_u16 = (DecGlobalU16*)(p->conv_state_ptr);
        const std::uint16_t s0_u = cs_u16[cs_base + 0 * cs_t];
        const std::uint16_t s1_u = cs_u16[cs_base + 1 * cs_t];
        const std::uint16_t s2_u = cs_u16[cs_base + 2 * cs_t];
        const std::uint64_t w_pack = ((DecConstGlobalU64*)(p->conv_weight_ptr))[ch];
        const float w0 = dec_bf16_bits_to_f32(static_cast<std::uint16_t>(w_pack & 0xffffULL));
        const float w1 = dec_bf16_bits_to_f32(static_cast<std::uint16_t>((w_pack >> 16) & 0xffffULL));
        const float w2 = dec_bf16_bits_to_f32(static_cast<std::uint16_t>((w_pack >> 32) & 0xffffULL));
        const float w3 = dec_bf16_bits_to_f32(static_cast<std::uint16_t>((w_pack >> 48) & 0xffffULL));
        cs_u16[cs_base + 0 * cs_t] = s1_u;
        cs_u16[cs_base + 1 * cs_t] = s2_u;
        cs_u16[cs_base + 2 * cs_t] = x_raw_u16;
        acc = fmaf(dec_bf16_bits_to_f32(s0_u), w0, acc);
        acc = fmaf(dec_bf16_bits_to_f32(s1_u), w1, acc);
        acc = fmaf(dec_bf16_bits_to_f32(s2_u), w2, acc);
        acc = fmaf(x_new, w3, acc);
    } else if (__builtin_expect(d_conv == 4, 1)) {
        const float s0 = sdec_load_scalar_bf16_or_f32(p->conv_state_ptr, cs_base + 0 * cs_t, cs_f32);
        const float s1 = sdec_load_scalar_bf16_or_f32(p->conv_state_ptr, cs_base + 1 * cs_t, cs_f32);
        const float s2 = sdec_load_scalar_bf16_or_f32(p->conv_state_ptr, cs_base + 2 * cs_t, cs_f32);
        const float w0 = sdec_load_scalar_bf16_or_f32(p->conv_weight_ptr, cw_base + 0 * cw_t, cw_f32);
        const float w1 = sdec_load_scalar_bf16_or_f32(p->conv_weight_ptr, cw_base + 1 * cw_t, cw_f32);
        const float w2 = sdec_load_scalar_bf16_or_f32(p->conv_weight_ptr, cw_base + 2 * cw_t, cw_f32);
        const float w3 = sdec_load_scalar_bf16_or_f32(p->conv_weight_ptr, cw_base + 3 * cw_t, cw_f32);
        acc = fmaf(s0, w0, acc);
        acc = fmaf(s1, w1, acc);
        acc = fmaf(s2, w2, acc);
        acc = fmaf(x_new, w3, acc);
        sdec_store_scalar_bf16_or_f32(p->conv_state_ptr, cs_base + 0 * cs_t, s1, cs_f32);
        sdec_store_scalar_bf16_or_f32(p->conv_state_ptr, cs_base + 1 * cs_t, s2, cs_f32);
        sdec_store_scalar_bf16_or_f32(p->conv_state_ptr, cs_base + 2 * cs_t, x_new, cs_f32);
    } else {
        const int slen = d_conv - 1;
        float s_prev = sdec_load_scalar_bf16_or_f32(p->conv_state_ptr, cs_base, cs_f32);
#pragma unroll 1
        for (int t = 0; t < slen; ++t) {
            const float wt = sdec_load_scalar_bf16_or_f32(p->conv_weight_ptr, cw_base + t * cw_t, cw_f32);
            acc = fmaf(s_prev, wt, acc);
            const float s_next = (t + 1 < slen)
                ? sdec_load_scalar_bf16_or_f32(p->conv_state_ptr, cs_base + (t + 1) * cs_t, cs_f32)
                : x_new;
            sdec_store_scalar_bf16_or_f32(p->conv_state_ptr, cs_base + t * cs_t, s_next, cs_f32);
            s_prev = s_next;
        }
        const float w_last = sdec_load_scalar_bf16_or_f32(p->conv_weight_ptr, cw_base + slen * cw_t, cw_f32);
        acc = fmaf(x_new, w_last, acc);
    }
    return do_silu ? dec_silu_f32(acc) : acc;
}

// Direct un-staged VecMode == 1|2 helper (used in single-kernel gqa2 and 1head prologues).
// When DeferWrite == true, the shifted conv_state write-back payload is returned in `defer_out[3]`
// (without touching global conv_state yet) so multi-CTA GQA consumers can synchronize via
// lock-free last-man-standing atomic before committing the in-place Q/K conv_state shift.
template <int VecMode, bool DeferWrite = false>
__device__ __forceinline__ void sdec_vec4_conv_head128_direct(
    const void* raw_ptr,
    std::int64_t row_off,
    std::int64_t ch_base,
    std::int64_t slot_idx,
    int lane,
    const FlashQlaSuperDecodeParams& p,
    int uflags,
    float (&y4)[4],
    std::uint64_t* defer_out = nullptr) {
    static_assert(VecMode == 1 || VecMode == 2);
    const std::int64_t ch0 = ch_base + static_cast<std::int64_t>(lane) * 4LL;
    DecConstGlobalU16* const src_u16 = ((DecConstGlobalU16*)raw_ptr) + row_off + lane * 4;
    const std::uint64_t x_pack = *((DecConstGlobalU64*)src_u16);
    DecConstGlobalU4* const cw_u4 = (DecConstGlobalU4*)(((DecConstGlobalU16*)p.conv_weight_ptr) + ch0 * 4LL);
    const DecU4Aligned4 w01 = cw_u4[0];
    const DecU4Aligned4 w23 = cw_u4[1];
    const std::uint64_t cb_pack = (p.conv_bias_ptr != nullptr)
        ? *((DecConstGlobalU64*)(((DecConstGlobalU16*)p.conv_bias_ptr) + ch0))
        : 0ULL;

    std::uint16_t s0_u[4], s1_u[4], s2_u[4];
    if constexpr (VecMode == 1) {
        DecGlobalU16* const cs_u16 = (DecGlobalU16*)p.conv_state_ptr;
        const std::int64_t cs_base = slot_idx * p.conv_state_slot_stride_elems + ch0;
        const std::int64_t cs_t = p.conv_state_tok_stride_elems;
        const std::uint64_t s0_pack = __builtin_nontemporal_load((DecConstGlobalU64*)(cs_u16 + cs_base + 0 * cs_t));
        const std::uint64_t s1_pack = __builtin_nontemporal_load((DecConstGlobalU64*)(cs_u16 + cs_base + 1 * cs_t));
        const std::uint64_t s2_pack = __builtin_nontemporal_load((DecConstGlobalU64*)(cs_u16 + cs_base + 2 * cs_t));
        if constexpr (DeferWrite) {
            defer_out[0] = s1_pack;
            defer_out[1] = s2_pack;
            defer_out[2] = x_pack;
        } else {
            *((DecGlobalU64*)(cs_u16 + cs_base + 0 * cs_t)) = s1_pack;
            *((DecGlobalU64*)(cs_u16 + cs_base + 1 * cs_t)) = s2_pack;
            *((DecGlobalU64*)(cs_u16 + cs_base + 2 * cs_t)) = x_pack;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int sh = i * 16;
            s0_u[i] = static_cast<std::uint16_t>((s0_pack >> sh) & 0xffffULL);
            s1_u[i] = static_cast<std::uint16_t>((s1_pack >> sh) & 0xffffULL);
            s2_u[i] = static_cast<std::uint16_t>((s2_pack >> sh) & 0xffffULL);
        }
    } else {
        DecGlobalU64* const cs_u64 = (DecGlobalU64*)(
            ((DecGlobalU16*)p.conv_state_ptr) +
            slot_idx * p.conv_state_slot_stride_elems + ch0 * 3LL);
        const std::uint64_t c0 = __builtin_nontemporal_load((DecConstGlobalU64*)(cs_u64 + 0));
        const std::uint64_t c1 = __builtin_nontemporal_load((DecConstGlobalU64*)(cs_u64 + 1));
        const std::uint64_t c2 = __builtin_nontemporal_load((DecConstGlobalU64*)(cs_u64 + 2));
        s0_u[0] = static_cast<std::uint16_t>(c0 & 0xffffULL);
        s1_u[0] = static_cast<std::uint16_t>((c0 >> 16) & 0xffffULL);
        s2_u[0] = static_cast<std::uint16_t>((c0 >> 32) & 0xffffULL);
        s0_u[1] = static_cast<std::uint16_t>((c0 >> 48) & 0xffffULL);
        s1_u[1] = static_cast<std::uint16_t>(c1 & 0xffffULL);
        s2_u[1] = static_cast<std::uint16_t>((c1 >> 16) & 0xffffULL);
        s0_u[2] = static_cast<std::uint16_t>((c1 >> 32) & 0xffffULL);
        s1_u[2] = static_cast<std::uint16_t>((c1 >> 48) & 0xffffULL);
        s2_u[2] = static_cast<std::uint16_t>(c2 & 0xffffULL);
        s0_u[3] = static_cast<std::uint16_t>((c2 >> 16) & 0xffffULL);
        s1_u[3] = static_cast<std::uint16_t>((c2 >> 32) & 0xffffULL);
        s2_u[3] = static_cast<std::uint16_t>((c2 >> 48) & 0xffffULL);
        const std::uint64_t x0 = x_pack & 0xffffULL;
        const std::uint64_t x1 = (x_pack >> 16) & 0xffffULL;
        const std::uint64_t x2 = (x_pack >> 32) & 0xffffULL;
        const std::uint64_t x3 = (x_pack >> 48) & 0xffffULL;
        const std::uint64_t o0 = static_cast<std::uint64_t>(s1_u[0]) |
                                 (static_cast<std::uint64_t>(s2_u[0]) << 16) |
                                 (x0 << 32) |
                                 (static_cast<std::uint64_t>(s1_u[1]) << 48);
        const std::uint64_t o1 = static_cast<std::uint64_t>(s2_u[1]) |
                                 (x1 << 16) |
                                 (static_cast<std::uint64_t>(s1_u[2]) << 32) |
                                 (static_cast<std::uint64_t>(s2_u[2]) << 48);
        const std::uint64_t o2 = x2 |
                                 (static_cast<std::uint64_t>(s1_u[3]) << 16) |
                                 (static_cast<std::uint64_t>(s2_u[3]) << 32) |
                                 (x3 << 48);
        if constexpr (DeferWrite) {
            defer_out[0] = o0;
            defer_out[1] = o1;
            defer_out[2] = o2;
        } else {
            cs_u64[0] = o0;
            cs_u64[1] = o1;
            cs_u64[2] = o2;
        }
    }

    const bool do_silu = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_CONV_SILU) != 0;
    const std::uint32_t w_lo[4] = {w01[0], w01[2], w23[0], w23[2]};
    const std::uint32_t w_hi[4] = {w01[1], w01[3], w23[1], w23[3]};
    float acc4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int sh = i * 16;
        float acc = (p.conv_bias_ptr != nullptr)
            ? dec_bf16_bits_to_f32(static_cast<std::uint16_t>((cb_pack >> sh) & 0xffffULL))
            : 0.0F;
        const float s0 = dec_bf16_bits_to_f32(s0_u[i]);
        const float s1 = dec_bf16_bits_to_f32(s1_u[i]);
        const float s2 = dec_bf16_bits_to_f32(s2_u[i]);
        const float xv = dec_bf16_bits_to_f32(static_cast<std::uint16_t>((x_pack >> sh) & 0xffffULL));
        const DecF2 wa = dec_decode_bf16x2(w_lo[i]);
        const DecF2 wb = dec_decode_bf16x2(w_hi[i]);
        acc = fmaf(s0, wa[0], acc);
        acc = fmaf(s1, wa[1], acc);
        acc = fmaf(s2, wb[0], acc);
        acc = fmaf(xv, wb[1], acc);
        acc4[i] = acc;
    }
    if (do_silu) {
        const DecF2 s01 = dec_silu_f32x2(DecF2{acc4[0], acc4[1]});
        const DecF2 s23 = dec_silu_f32x2(DecF2{acc4[2], acc4[3]});
        y4[0] = s01[0]; y4[1] = s01[1]; y4[2] = s23[0]; y4[3] = s23[1];
    } else {
        y4[0] = acc4[0]; y4[1] = acc4[1]; y4[2] = acc4[2]; y4[3] = acc4[3];
    }
}

template <int VecMode>
__device__ __forceinline__ void sdec_commit_deferred_conv_state(
    std::int64_t ch_base,
    std::int64_t slot_idx,
    int lane,
    const FlashQlaSuperDecodeParams& p,
    const std::uint64_t (&defer_out)[3]) {
    const std::int64_t ch0 = ch_base + static_cast<std::int64_t>(lane) * 4LL;
    if constexpr (VecMode == 1) {
        DecGlobalU16* const cs_u16 = (DecGlobalU16*)p.conv_state_ptr;
        const std::int64_t cs_base = slot_idx * p.conv_state_slot_stride_elems + ch0;
        const std::int64_t cs_t = p.conv_state_tok_stride_elems;
        const std::uint64_t a0 = reinterpret_cast<std::uint64_t>(cs_u16 + cs_base + 0 * cs_t);
        const std::uint64_t a1 = reinterpret_cast<std::uint64_t>(cs_u16 + cs_base + 1 * cs_t);
        const std::uint64_t a2 = reinterpret_cast<std::uint64_t>(cs_u16 + cs_base + 2 * cs_t);
        asm volatile("global_store_dwordx2 %0, %1, off slc" :: "v"(a0), "v"(defer_out[0]) : "memory");
        asm volatile("global_store_dwordx2 %0, %1, off slc" :: "v"(a1), "v"(defer_out[1]) : "memory");
        asm volatile("global_store_dwordx2 %0, %1, off slc" :: "v"(a2), "v"(defer_out[2]) : "memory");
    } else {
        DecGlobalU64* const cs_u64 = (DecGlobalU64*)(
            ((DecGlobalU16*)p.conv_state_ptr) +
            slot_idx * p.conv_state_slot_stride_elems + ch0 * 3LL);
        const std::uint64_t a0 = reinterpret_cast<std::uint64_t>(cs_u64);
        asm volatile("global_store_dwordx2 %0, %1, off offset:0 slc" :: "v"(a0), "v"(defer_out[0]) : "memory");
        asm volatile("global_store_dwordx2 %0, %1, off offset:8 slc" :: "v"(a0), "v"(defer_out[1]) : "memory");
        asm volatile("global_store_dwordx2 %0, %1, off offset:16 slc" :: "v"(a0), "v"(defer_out[2]) : "memory");
    }
}

template <typename ParamsPtr>
__device__ __forceinline__ void sdec_wave_conv_l2norm_qk(
    const void* raw_ptr,
    std::int64_t row_off,
    std::int64_t ch_base,
    std::int64_t slot_idx,
    int lane,
    ParamsPtr p,
    int uflags,
    float mul_scale,
    float* lds_dst) {
    const int d0 = lane * 2;
    const int d1 = d0 + 1;
    DecConstGlobalU16* const raw_u16 = (DecConstGlobalU16*)raw_ptr;
    float y0 = sdec_conv1d_channel(raw_u16[row_off + d0], slot_idx, ch_base + d0, p, uflags);
    float y1 = sdec_conv1d_channel(raw_u16[row_off + d1], slot_idx, ch_base + d1, p, uflags);

    if ((uflags & FLASH_QLA_SUPER_DECODE_FLAG_USE_QK_L2NORM) != 0) {
        const float ss = dec_sum64_lanes(fmaf(y0, y0, y1 * y1), lane);
        const float rstd = dec_rsqrt_exact(ss + p->l2norm_eps);
        y0 *= rstd;
        y1 *= rstd;
    }
    lds_dst[d0] = y0 * mul_scale;
    lds_dst[d1] = y1 * mul_scale;
}

template <typename ParamsPtr>
__device__ __forceinline__ void sdec_eval_gating(
    ParamsPtr p,
    int uflags,
    int b,
    int hv,
    float& alpha_out,
    float& beta_out) {
    constexpr float kLog2E = 1.4426950408889634F;
    constexpr float kLn2 = 0.6931471805599453F;
    const bool ab_f32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_AB_IS_FP32) != 0;
    const bool dt_f32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_DT_BIAS_IS_FP32) != 0;
    const float a_val = sdec_load_scalar_bf16_or_f32(
        p->a_ptr, static_cast<std::int64_t>(b) * p->a_row_stride_elems + hv, ab_f32);
    const float b_val = sdec_load_scalar_bf16_or_f32(
        p->b_ptr, static_cast<std::int64_t>(b) * p->b_row_stride_elems + hv, ab_f32);
    const float a_log = ((DecConstGlobalF32*)p->a_log_ptr)[hv];
    const float dt_b = sdec_load_scalar_bf16_or_f32(p->dt_bias_ptr, hv, dt_f32);

    const float x = a_val + dt_b;
    const float sp = (x > 20.0F) ? x : (dec_log2f(1.0F + dec_exp2f(x * kLog2E)) * kLn2);
    const float g = -dec_exp2f(a_log * kLog2E) * sp;
    alpha_out = dec_exp2f(g * kLog2E);
    beta_out = __builtin_amdgcn_rcpf(1.0F + dec_exp2f(-b_val * kLog2E));
}

__device__ __forceinline__ float sdec_pick_lane_o16(
    const float (&out0)[4], const float (&out1)[4],
    const float (&out2)[4], const float (&out3)[4],
    int idx16) {
    float r = 0.0F;
    const int q = idx16 >> 2;
    const int m = idx16 & 3;
    if (q == 0) r = (m == 0) ? out0[0] : (m == 1) ? out1[0] : (m == 2) ? out2[0] : out3[0];
    else if (q == 1) r = (m == 0) ? out0[1] : (m == 1) ? out1[1] : (m == 2) ? out2[1] : out3[1];
    else if (q == 2) r = (m == 0) ? out0[2] : (m == 1) ? out1[2] : (m == 2) ? out2[2] : out3[2];
    else r = (m == 0) ? out0[3] : (m == 1) ? out1[3] : (m == 2) ? out2[3] : out3[3];
    return r;
}

// Shared prologue for GQA=2 BF16 single-kernel 4-in-1 Super Decode (both 1024-thr & 512-thr).
// VecMode == 1|2: Waves 0..3 execute vectorized 32-lane x 4-ch Conv1D + fused intra-wave L2Norm
//                 + pre-packed BF16x2 V in LDS, while Waves 4..5 evaluate gating in parallel!
template <int VecMode>
__device__ __forceinline__ void sdec_gqa2_prologue(
    const FlashQlaSuperDecodeParams& p,
    int uflags,
    int b,
    int hq,
    int nqh,
    int hv0,
    int hv1,
    std::int64_t slot_idx,
    int wave,
    int lane,
    float (&lds_q)[128],
    float (&lds_k)[128],
    std::uint32_t (&lds_vp)[2][64],
    float (&lds_qk_sq)[4],
    float (&lds_ab)[2][2]) {
    const bool use_l2norm = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_USE_QK_L2NORM) != 0;
    if constexpr (VecMode == 1 || VecMode == 2) {
        if (wave == 0) {
            if (lane < 32) {
                float y4[4];
                sdec_vec4_conv_head128_direct<VecMode>(
                    p.q_ptr,
                    static_cast<std::int64_t>(b) * p.q_row_stride_elems + static_cast<std::int64_t>(hq) * 128LL,
                    static_cast<std::int64_t>(hq) * 128LL,
                    slot_idx, lane, p, uflags, y4);
                float q_mul = dec_readfirstlane_f32(p.scale);
                if (use_l2norm) {
                    float sq = fmaf(y4[0], y4[0], fmaf(y4[1], y4[1], fmaf(y4[2], y4[2], y4[3] * y4[3])));
                    sq = dec_sum16_lanes(sq, lane);
                    sq += __int_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 16) << 2, __float_as_int(sq)));
                    q_mul *= dec_rsqrt_exact(sq + p.l2norm_eps);
                }
                *reinterpret_cast<DecF4*>(&lds_q[lane * 4]) =
                    DecF4{y4[0] * q_mul, y4[1] * q_mul, y4[2] * q_mul, y4[3] * q_mul};
            }
        } else if (wave == 1) {
            if (lane < 32) {
                float y4[4];
                sdec_vec4_conv_head128_direct<VecMode>(
                    p.k_ptr,
                    static_cast<std::int64_t>(b) * p.k_row_stride_elems + static_cast<std::int64_t>(hq) * 128LL,
                    static_cast<std::int64_t>(nqh + hq) * 128LL,
                    slot_idx, lane, p, uflags, y4);
                float k_mul = 1.0F;
                if (use_l2norm) {
                    float sq = fmaf(y4[0], y4[0], fmaf(y4[1], y4[1], fmaf(y4[2], y4[2], y4[3] * y4[3])));
                    sq = dec_sum16_lanes(sq, lane);
                    sq += __int_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 16) << 2, __float_as_int(sq)));
                    k_mul = dec_rsqrt_exact(sq + p.l2norm_eps);
                }
                *reinterpret_cast<DecF4*>(&lds_k[lane * 4]) =
                    DecF4{y4[0] * k_mul, y4[1] * k_mul, y4[2] * k_mul, y4[3] * k_mul};
            }
        } else if (wave == 2) {
            if (lane < 32) {
                float y4[4];
                sdec_vec4_conv_head128_direct<VecMode>(
                    p.v_ptr,
                    static_cast<std::int64_t>(b) * p.v_row_stride_elems + static_cast<std::int64_t>(hv0) * 128LL,
                    static_cast<std::int64_t>(2 * nqh + hv0) * 128LL,
                    slot_idx, lane, p, uflags, y4);
                *reinterpret_cast<DecU2Aligned4*>(&lds_vp[0][lane * 2]) =
                    DecU2Aligned4{dec_pack_bf16x2_rne(y4[0], y4[1]), dec_pack_bf16x2_rne(y4[2], y4[3])};
            }
        } else if (wave == 3) {
            if (lane < 32) {
                float y4[4];
                sdec_vec4_conv_head128_direct<VecMode>(
                    p.v_ptr,
                    static_cast<std::int64_t>(b) * p.v_row_stride_elems + static_cast<std::int64_t>(hv1) * 128LL,
                    static_cast<std::int64_t>(2 * nqh + hv1) * 128LL,
                    slot_idx, lane, p, uflags, y4);
                *reinterpret_cast<DecU2Aligned4*>(&lds_vp[1][lane * 2]) =
                    DecU2Aligned4{dec_pack_bf16x2_rne(y4[0], y4[1]), dec_pack_bf16x2_rne(y4[2], y4[3])};
            }
        } else if (wave == 4) {
            if (lane == 0) {
                float a0 = 1.0F, b0 = 0.0F;
                sdec_eval_gating(&p, uflags, b, hv0, a0, b0);
                lds_ab[0][0] = a0;
                lds_ab[0][1] = b0;
            }
        } else if (wave == 5) {
            if (lane == 0) {
                float a1 = 1.0F, b1 = 0.0F;
                sdec_eval_gating(&p, uflags, b, hv1, a1, b1);
                lds_ab[1][0] = a1;
                lds_ab[1][1] = b1;
            }
        }
    } else {
        const int half64 = (wave & 1) * 64 + lane;
        if (wave < 2) {
            DecConstGlobalU16* const q_u16 = (DecConstGlobalU16*)p.q_ptr;
            const std::int64_t q_off = static_cast<std::int64_t>(b) * p.q_row_stride_elems +
                                       static_cast<std::int64_t>(hq) * 128LL + half64;
            const std::int64_t ch = static_cast<std::int64_t>(hq) * 128LL + half64;
            const float y = sdec_conv1d_channel(q_u16[q_off], slot_idx, ch, &p, uflags);
            lds_q[half64] = y;
            if (use_l2norm) {
                const float sq = dec_sum64_lanes(y * y, lane);
                if (lane == 0) lds_qk_sq[wave] = sq;
            }
        } else if (wave < 4) {
            DecConstGlobalU16* const k_u16 = (DecConstGlobalU16*)p.k_ptr;
            const std::int64_t k_off = static_cast<std::int64_t>(b) * p.k_row_stride_elems +
                                       static_cast<std::int64_t>(hq) * 128LL + half64;
            const std::int64_t ch = static_cast<std::int64_t>(nqh + hq) * 128LL + half64;
            const float y = sdec_conv1d_channel(k_u16[k_off], slot_idx, ch, &p, uflags);
            lds_k[half64] = y;
            if (use_l2norm) {
                const float sq = dec_sum64_lanes(y * y, lane);
                if (lane == 0) lds_qk_sq[wave] = sq;
            }
        } else if (wave < 6) {
            DecConstGlobalU16* const v_u16 = (DecConstGlobalU16*)p.v_ptr;
            const std::int64_t v_off = static_cast<std::int64_t>(b) * p.v_row_stride_elems +
                                       static_cast<std::int64_t>(hv0) * 128LL + half64;
            const std::int64_t ch = static_cast<std::int64_t>(2 * nqh + hv0) * 128LL + half64;
            const float y = sdec_conv1d_channel(v_u16[v_off], slot_idx, ch, &p, uflags);
            const float y_odd = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(y), 0xB1, 15, 15, true));
            if ((lane & 1) == 0) {
                lds_vp[0][half64 >> 1] = dec_pack_bf16x2_rne(y, y_odd);
            }
            if (wave == 4 && lane == 0) {
                float a0 = 1.0F, b0 = 0.0F;
                sdec_eval_gating(&p, uflags, b, hv0, a0, b0);
                lds_ab[0][0] = a0;
                lds_ab[0][1] = b0;
            } else if (wave == 5 && lane == 0) {
                float a1 = 1.0F, b1 = 0.0F;
                sdec_eval_gating(&p, uflags, b, hv1, a1, b1);
                lds_ab[1][0] = a1;
                lds_ab[1][1] = b1;
            }
        } else if (wave < 8) {
            DecConstGlobalU16* const v_u16 = (DecConstGlobalU16*)p.v_ptr;
            const std::int64_t v_off = static_cast<std::int64_t>(b) * p.v_row_stride_elems +
                                       static_cast<std::int64_t>(hv1) * 128LL + half64;
            const std::int64_t ch = static_cast<std::int64_t>(2 * nqh + hv1) * 128LL + half64;
            const float y = sdec_conv1d_channel(v_u16[v_off], slot_idx, ch, &p, uflags);
            const float y_odd = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(y), 0xB1, 15, 15, true));
            if ((lane & 1) == 0) {
                lds_vp[1][half64 >> 1] = dec_pack_bf16x2_rne(y, y_odd);
            }
        }
    }
}

// ============================================================================
// 1. Zero-Workspace Single-Kernel 4-in-1 1024-Thread SINGLE-PASS Super Decode
//    GQA=2 (Hq=16, Hv=32), BF16 V-first SSM, 2 CTAs/CU (32 waves/CU), ~1.6 KiB LDS.
// ============================================================================
template <int VecMode>
__global__ __launch_bounds__(1024, 2)
void super_decode_vfirst_bf16_gqa2_kernel(FlashQlaSuperDecodeParams p) {
#pragma clang fp contract(off)
    const unsigned bidx = static_cast<unsigned>(dec_readfirstlane_i32(static_cast<int>(blockIdx.x)));
    const int nqh = dec_readfirstlane_i32(p.num_query_heads);
    const int bsz = dec_readfirstlane_i32(p.batch_size);
    const int uflags = dec_readfirstlane_i32(p.flags);

    int b = 0, hq = 0;
    if (__builtin_expect((nqh & (nqh - 1)) == 0, 1)) {
        const int nqh_shift = __builtin_ctz(static_cast<unsigned>(nqh));
        b = dec_readfirstlane_i32(static_cast<int>(bidx) >> nqh_shift);
        if (b >= bsz) return;
        hq = dec_readfirstlane_i32(static_cast<int>(bidx) & (nqh - 1));
    } else {
        b = dec_readfirstlane_i32(static_cast<int>(bidx) / nqh);
        if (b >= bsz) return;
        hq = dec_readfirstlane_i32(static_cast<int>(bidx) - b * nqh);
    }

    const int wave = dec_readfirstlane_i32(static_cast<int>(threadIdx.x) >> 6);
    const int g_idx = wave >> 3;   // 0 (hv0) or 1 (hv1)
    const int sub_w = wave & 7;    // 0..7 (8 waves/head x 16 rows/wave = 128 V-rows)
    const int hv = dec_readfirstlane_i32(hq * 2 + g_idx);
    const int lane = prim::lane_id();
    const int qwave = lane >> 4;
    const int lane16 = lane & 15;
    const int row_base = sub_w * 16;

    const bool idx_is_i32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_IDX_IS_I32) != 0;
    const std::int64_t slot_idx = sdec_resolve_slot(p.cache_indices_ptr, b, idx_is_i32);
    const bool invalid_slot =
        (slot_idx < 0) || (p.num_state_slots > 0 && slot_idx >= p.num_state_slots);

    DecGlobalU16* const out_bf16 = (DecGlobalU16*)p.out_ptr;
    const std::int64_t o_base = static_cast<std::int64_t>(b) * p.out_row_stride_elems + static_cast<std::int64_t>(hv) * 128LL;
    if (invalid_slot) {
        if (lane < 16) {
            out_bf16[o_base + row_base + lane] = 0u;
        }
        return;
    }

    alignas(16) __shared__ float lds_q[128];
    alignas(16) __shared__ float lds_k[128];
    alignas(16) __shared__ std::uint32_t lds_vp[2][64];
    __shared__ float lds_qk_sq[4];
    __shared__ float lds_ab[2][2];
    __shared__ float lds_sq[2][8];

    // 1. Issue our ONLY SSM state prefetch AT t=0 across ALL 16 waves simultaneously!
    const std::int64_t st_base =
        slot_idx * p.ssm_slot_stride_elems + static_cast<std::int64_t>(hv) * 16384LL;
    const auto* const st_bf16 = static_cast<const std::uint16_t*>(p.ssm_state_ptr);
    auto* const dst_bf16 = static_cast<std::uint16_t*>(p.ssm_state_ptr);
    const std::uint32_t* const st_u32 = reinterpret_cast<const std::uint32_t*>(
        st_bf16 + st_base + static_cast<std::int64_t>(row_base + qwave) * 128LL + lane16 * 8);
    std::uint32_t* const dst_u32 = reinterpret_cast<std::uint32_t*>(
        dst_bf16 + st_base + static_cast<std::int64_t>(row_base + qwave) * 128LL + lane16 * 8);

    DecU4Aligned4 h_raw[4];
    dec_load_bf16_pass<4, true>(st_u32, h_raw);

    // 2. Prologue in parallel with SSM state HBM latency: Conv1D + L2Norm + Gating!
    const int hv0 = dec_readfirstlane_i32(hq * 2);
    const int hv1 = dec_readfirstlane_i32(hq * 2 + 1);
    sdec_gqa2_prologue<VecMode>(
        p, uflags, b, hq, nqh, hv0, hv1, slot_idx, wave, lane,
        lds_q, lds_k, lds_vp, lds_qk_sq, lds_ab);

    float gate_val = 1.0F;
    float nw_elem = 1.0F;
    const bool has_norm = (p.norm_weight_ptr != nullptr);
    const bool has_z = (p.z_ptr != nullptr);
    const bool nw_f32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_IS_FP32) != 0;
    const bool nw_shared = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_SHARED) != 0;
    if (has_norm && lane < 16) {
        if (has_z) {
            DecConstGlobalU16* const z_bf16 = (DecConstGlobalU16*)p.z_ptr;
            const std::int64_t z_off = static_cast<std::int64_t>(b) * p.z_row_stride_elems +
                                       static_cast<std::int64_t>(hv) * 128LL + row_base + lane;
            gate_val = dec_silu_f32(dec_bf16_bits_to_f32(z_bf16[z_off]));
        }
        const std::int64_t nw_off = nw_shared
            ? static_cast<std::int64_t>(row_base + lane)
            : (static_cast<std::int64_t>(hv) * 128LL + row_base + lane);
        nw_elem = sdec_load_scalar_bf16_or_f32(p.norm_weight_ptr, nw_off, nw_f32);
    }

    __syncthreads();

    const float alpha = lds_ab[g_idx][0];
    const float beta = lds_ab[g_idx][1];
    const int k_off = lane16 * 8;
    DecF4 q0 = *reinterpret_cast<const DecF4*>(&lds_q[k_off + 0]);
    DecF4 q1 = *reinterpret_cast<const DecF4*>(&lds_q[k_off + 4]);
    DecF4 k0 = *reinterpret_cast<const DecF4*>(&lds_k[k_off + 0]);
    DecF4 k1 = *reinterpret_cast<const DecF4*>(&lds_k[k_off + 4]);
    if constexpr (VecMode == 0) {
        const bool use_l2norm = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_USE_QK_L2NORM) != 0;
        const float u_scale = dec_readfirstlane_f32(p.scale);
        const float q_mul = use_l2norm
            ? (u_scale * dec_rsqrt_exact((lds_qk_sq[0] + lds_qk_sq[1]) + p.l2norm_eps))
            : u_scale;
        const float k_mul = use_l2norm
            ? dec_rsqrt_exact((lds_qk_sq[2] + lds_qk_sq[3]) + p.l2norm_eps)
            : 1.0F;
        q0 = dec_pk_mul_f32x4(q0, q_mul);
        q1 = dec_pk_mul_f32x4(q1, q_mul);
        k0 = dec_pk_mul_f32x4(k0, k_mul);
        k1 = dec_pk_mul_f32x4(k1, k_mul);
    }

    const DecU4Aligned4 vp_a = *reinterpret_cast<const DecU4Aligned4*>(&lds_vp[g_idx][sub_w * 8 + 0]);
    const DecU4Aligned4 vp_b = *reinterpret_cast<const DecU4Aligned4*>(&lds_vp[g_idx][sub_w * 8 + 4]);
    const std::uint32_t vp0[8] = {
        vp_a[0], vp_a[1], vp_a[2], vp_a[3],
        vp_b[0], vp_b[1], vp_b[2], vp_b[3]
    };

    float pq0[4];
    fwd_decode_vfirst_bf16_compute_store<4>(h_raw, vp0, dst_u32, q0, q1, k0, k1, alpha, beta, pq0);

    float out0_p0[4], out1_p0[4], out2_p0[4], out3_p0[4];
    dec_quad16_sum_batch<4>(pq0, out0_p0, out1_p0, out2_p0, out3_p0);

    float o_elem = 0.0F;
    if (lane < 16) {
        o_elem = sdec_pick_lane_o16(out0_p0, out1_p0, out2_p0, out3_p0, lane);
    }

    if (!has_norm) {
        if (lane < 16) {
            const float o_odd = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(o_elem), 0xB1, 15, 15, true));
            if ((lane & 1) == 0) {
                *((DecGlobalU32*)(out_bf16 + o_base + row_base + lane)) = dec_pack_bf16x2_rne(o_elem, o_odd);
            }
        }
        return;
    }

    const bool norm_before_gate = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE) != 0;
    if (has_z && !norm_before_gate && lane < 16) {
        o_elem *= gate_val;
    }
    const float lane_sq = (lane < 16) ? (o_elem * o_elem) : 0.0F;
    const float wave_sq = dec_sum16_lanes(lane_sq, lane);
    if (lane == 0) {
        lds_sq[g_idx][sub_w] = wave_sq;
    }
    __syncthreads();

    const float total_sq =
        ((lds_sq[g_idx][0] + lds_sq[g_idx][1]) + (lds_sq[g_idx][2] + lds_sq[g_idx][3])) +
        ((lds_sq[g_idx][4] + lds_sq[g_idx][5]) + (lds_sq[g_idx][6] + lds_sq[g_idx][7]));
    const float rstd = dec_rsqrt_exact(fmaf(total_sq, 1.0F / 128.0F, p.rms_eps));

    if (lane < 16) {
        float y = (o_elem * rstd) * nw_elem;
        if (has_z && norm_before_gate) {
            y *= gate_val;
        }
        const float y_odd = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(y), 0xB1, 15, 15, true));
        if ((lane & 1) == 0) {
            *((DecGlobalU32*)(out_bf16 + o_base + row_base + lane)) = dec_pack_bf16x2_rne(y, y_odd);
        }
    }
}

// ============================================================================
// 1b. Low-Batch Single-Kernel 1-Head-Per-CTA 4-in-1 Super Decode (512 thr, 1.3 KiB LDS)
//     Launches grid = B * Hv (2x more CUs on GQA=2, 4x more CUs on GQA=4 397B!).
//     Lock-free, 0-spin, deadlock-free Last-Man-Standing atomic ensures Q/K conv_state
//     is shifted in-place ONLY by the final CTA sharing (b, hq) after all readers retire.
// ============================================================================
template <int VecMode>
__global__ __launch_bounds__(512, 4)
void super_decode_vfirst_bf16_1head_kernel(
    FlashQlaSuperDecodeParams p,
    int* __restrict__ done_cnt) {
#pragma clang fp contract(off)
    static_assert(VecMode == 1 || VecMode == 2);
    const unsigned bidx = static_cast<unsigned>(dec_readfirstlane_i32(static_cast<int>(blockIdx.x)));
    const int nqh = dec_readfirstlane_i32(p.num_query_heads);
    const int nvh = dec_readfirstlane_i32(p.num_value_heads);
    const int bsz = dec_readfirstlane_i32(p.batch_size);
    const int uflags = dec_readfirstlane_i32(p.flags);
    const int gqa_ratio = dec_readfirstlane_i32(nvh / nqh);

    int b = 0, hv = 0, hq = 0;
    if (__builtin_expect(((nvh & (nvh - 1)) == 0) && ((gqa_ratio & (gqa_ratio - 1)) == 0), 1)) {
        const int nvh_shift = __builtin_ctz(static_cast<unsigned>(nvh));
        const int gqa_shift = __builtin_ctz(static_cast<unsigned>(gqa_ratio));
        b = dec_readfirstlane_i32(static_cast<int>(bidx) >> nvh_shift);
        if (b >= bsz) return;
        hv = dec_readfirstlane_i32(static_cast<int>(bidx) & (nvh - 1));
        hq = dec_readfirstlane_i32(hv >> gqa_shift);
    } else {
        b = dec_readfirstlane_i32(static_cast<int>(bidx) / nvh);
        if (b >= bsz) return;
        hv = dec_readfirstlane_i32(static_cast<int>(bidx) - b * nvh);
        hq = dec_readfirstlane_i32(hv / gqa_ratio);
    }

    const int wave = dec_readfirstlane_i32(static_cast<int>(threadIdx.x) >> 6);
    const int lane = prim::lane_id();
    const int qwave = lane >> 4;
    const int lane16 = lane & 15;
    const int row_base = wave * 16;

    const bool idx_is_i32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_IDX_IS_I32) != 0;
    const std::int64_t slot_idx = sdec_resolve_slot(p.cache_indices_ptr, b, idx_is_i32);
    const bool invalid_slot =
        (slot_idx < 0) || (p.num_state_slots > 0 && slot_idx >= p.num_state_slots);

    DecGlobalU16* const out_bf16 = (DecGlobalU16*)p.out_ptr;
    const std::int64_t o_base =
        static_cast<std::int64_t>(b) * p.out_row_stride_elems + static_cast<std::int64_t>(hv) * 128LL;
    if (invalid_slot) {
        if (lane < 16) {
            out_bf16[o_base + row_base + lane] = 0u;
        }
        return;
    }

    alignas(16) __shared__ float lds_q[128];
    alignas(16) __shared__ float lds_k[128];
    alignas(16) __shared__ std::uint32_t lds_vp[64];
    __shared__ float lds_ab[2];
    __shared__ float lds_sq[8];
    __shared__ int lds_is_last;

    // 1. Issue our ONLY SSM state prefetch (32 KiB/CTA = 1 pass of 4 quads/wave) AT t=0!
    const std::int64_t st_base =
        slot_idx * p.ssm_slot_stride_elems + static_cast<std::int64_t>(hv) * 16384LL;
    const auto* const st_bf16 = static_cast<const std::uint16_t*>(p.ssm_state_ptr);
    auto* const dst_bf16 = static_cast<std::uint16_t*>(p.ssm_state_ptr);
    const std::uint32_t* const st_u32 = reinterpret_cast<const std::uint32_t*>(
        st_bf16 + st_base + static_cast<std::int64_t>(row_base + qwave) * 128LL + lane16 * 8);
    std::uint32_t* const dst_u32 = reinterpret_cast<std::uint32_t*>(
        dst_bf16 + st_base + static_cast<std::int64_t>(row_base + qwave) * 128LL + lane16 * 8);

    DecU4Aligned4 h_raw[4];
    dec_load_bf16_pass<4, true>(st_u32, h_raw);

    // 2. Parallel prologue overlapping SSM state HBM latency:
    //    Wave 0: Q Conv1D (deferred write) + L2Norm
    //    Wave 1: K Conv1D (deferred write) + L2Norm
    //    Wave 2: V[hv] Conv1D (immediate private write — zero sharing!)
    //    Wave 3: Gating (alpha, beta) for hv
    const bool use_l2norm = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_USE_QK_L2NORM) != 0;
    std::uint64_t qk_defer[3]{0ULL, 0ULL, 0ULL};
    if (wave == 0) {
        if (lane < 32) {
            float y4[4];
            sdec_vec4_conv_head128_direct<VecMode, true>(
                p.q_ptr,
                static_cast<std::int64_t>(b) * p.q_row_stride_elems + static_cast<std::int64_t>(hq) * 128LL,
                static_cast<std::int64_t>(hq) * 128LL,
                slot_idx, lane, p, uflags, y4, qk_defer);
            float q_mul = dec_readfirstlane_f32(p.scale);
            if (use_l2norm) {
                float sq = fmaf(y4[0], y4[0], fmaf(y4[1], y4[1], fmaf(y4[2], y4[2], y4[3] * y4[3])));
                sq = dec_sum16_lanes(sq, lane);
                sq += __int_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 16) << 2, __float_as_int(sq)));
                q_mul *= dec_rsqrt_exact(sq + p.l2norm_eps);
            }
            *reinterpret_cast<DecF4*>(&lds_q[lane * 4]) =
                DecF4{y4[0] * q_mul, y4[1] * q_mul, y4[2] * q_mul, y4[3] * q_mul};
        }
    } else if (wave == 1) {
        if (lane < 32) {
            float y4[4];
            sdec_vec4_conv_head128_direct<VecMode, true>(
                p.k_ptr,
                static_cast<std::int64_t>(b) * p.k_row_stride_elems + static_cast<std::int64_t>(hq) * 128LL,
                static_cast<std::int64_t>(nqh + hq) * 128LL,
                slot_idx, lane, p, uflags, y4, qk_defer);
            float k_mul = 1.0F;
            if (use_l2norm) {
                float sq = fmaf(y4[0], y4[0], fmaf(y4[1], y4[1], fmaf(y4[2], y4[2], y4[3] * y4[3])));
                sq = dec_sum16_lanes(sq, lane);
                sq += __int_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 16) << 2, __float_as_int(sq)));
                k_mul = dec_rsqrt_exact(sq + p.l2norm_eps);
            }
            *reinterpret_cast<DecF4*>(&lds_k[lane * 4]) =
                DecF4{y4[0] * k_mul, y4[1] * k_mul, y4[2] * k_mul, y4[3] * k_mul};
        }
    } else if (wave == 2) {
        if (lane < 32) {
            float y4[4];
            sdec_vec4_conv_head128_direct<VecMode, false>(
                p.v_ptr,
                static_cast<std::int64_t>(b) * p.v_row_stride_elems + static_cast<std::int64_t>(hv) * 128LL,
                static_cast<std::int64_t>(2 * nqh + hv) * 128LL,
                slot_idx, lane, p, uflags, y4);
            *reinterpret_cast<DecU2Aligned4*>(&lds_vp[lane * 2]) =
                DecU2Aligned4{dec_pack_bf16x2_rne(y4[0], y4[1]), dec_pack_bf16x2_rne(y4[2], y4[3])};
        }
    } else if (wave == 3) {
        if (lane == 0) {
            float a0 = 1.0F, b0 = 0.0F;
            sdec_eval_gating(&p, uflags, b, hv, a0, b0);
            lds_ab[0] = a0;
            lds_ab[1] = b0;
        }
    }

    float gate_val = 1.0F;
    float nw_elem = 1.0F;
    const bool has_z = (p.z_ptr != nullptr);
    const bool nw_f32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_IS_FP32) != 0;
    const bool nw_shared = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_SHARED) != 0;
    if (lane < 16) {
        if (has_z) {
            DecConstGlobalU16* const z_bf16 = (DecConstGlobalU16*)p.z_ptr;
            const std::int64_t z_off = static_cast<std::int64_t>(b) * p.z_row_stride_elems +
                                       static_cast<std::int64_t>(hv) * 128LL + row_base + lane;
            gate_val = dec_silu_f32(dec_bf16_bits_to_f32(z_bf16[z_off]));
        }
        const std::int64_t nw_off = nw_shared
            ? static_cast<std::int64_t>(row_base + lane)
            : (static_cast<std::int64_t>(hv) * 128LL + row_base + lane);
        nw_elem = sdec_load_scalar_bf16_or_f32(p.norm_weight_ptr, nw_off, nw_f32);
    }

    // Barrier #1: guarantees Wave 0 & Wave 1 have finished READING old Q/K conv_state into VGPRs
    // and lds_q/lds_k/lds_vp/lds_ab are ready for all 8 waves!
    __syncthreads();

    const float alpha = lds_ab[0];
    const float beta = lds_ab[1];
    const int k_off = lane16 * 8;
    const DecF4 q0 = *reinterpret_cast<const DecF4*>(&lds_q[k_off + 0]);
    const DecF4 q1 = *reinterpret_cast<const DecF4*>(&lds_q[k_off + 4]);
    const DecF4 k0 = *reinterpret_cast<const DecF4*>(&lds_k[k_off + 0]);
    const DecF4 k1 = *reinterpret_cast<const DecF4*>(&lds_k[k_off + 4]);

    const DecU4Aligned4 vp_a = *reinterpret_cast<const DecU4Aligned4*>(&lds_vp[wave * 8 + 0]);
    const DecU4Aligned4 vp_b = *reinterpret_cast<const DecU4Aligned4*>(&lds_vp[wave * 8 + 4]);
    const std::uint32_t vp0[8] = {
        vp_a[0], vp_a[1], vp_a[2], vp_a[3],
        vp_b[0], vp_b[1], vp_b[2], vp_b[3]
    };

    float pq0[4];
    fwd_decode_vfirst_bf16_compute_store<4>(h_raw, vp0, dst_u32, q0, q1, k0, k1, alpha, beta, pq0);

    float out0_p0[4], out1_p0[4], out2_p0[4], out3_p0[4];
    dec_quad16_sum_batch<4>(pq0, out0_p0, out1_p0, out2_p0, out3_p0);

    float o_elem = 0.0F;
    if (lane < 16) {
        o_elem = sdec_pick_lane_o16(out0_p0, out1_p0, out2_p0, out3_p0, lane);
    }

    const bool norm_before_gate = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE) != 0;
    if (has_z && !norm_before_gate && lane < 16) {
        o_elem *= gate_val;
    }
    const float lane_sq = (lane < 16) ? (o_elem * o_elem) : 0.0F;
    const float wave_sq = dec_sum16_lanes(lane_sq, lane);
    if (lane == 0) {
        lds_sq[wave] = wave_sq;
        // Lock-free Last-Man-Standing atomic (ZERO spin-wait, ZERO extra barrier, off Pass-0 critical path!):
        // Barrier #1 already guaranteed Waves 0 & 1 finished reading old Q/K conv_state;
        // Barrier #2 immediately below publishes lds_is_last to Waves 0 & 1!
        if (wave == 0) {
            if (gqa_ratio == 1) {
                lds_is_last = 1;
            } else {
                int* const cnt_ptr = done_cnt + b * nqh + hq;
                const int prev = __hip_atomic_fetch_add(
                    cnt_ptr, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                const int is_last = (prev == gqa_ratio - 1) ? 1 : 0;
                lds_is_last = is_last;
                if (is_last != 0) {
                    // All gqa_ratio CTAs have already incremented cnt_ptr; self-reset to 0 immediately!
                    __hip_atomic_store(cnt_ptr, 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }
    }

    // Barrier #2: completes RMSNorm reduction AND publishes lds_is_last to Waves 0 & 1!
    __syncthreads();

    const float total_sq =
        ((lds_sq[0] + lds_sq[1]) + (lds_sq[2] + lds_sq[3])) +
        ((lds_sq[4] + lds_sq[5]) + (lds_sq[6] + lds_sq[7]));
    const float rstd = dec_rsqrt_exact(fmaf(total_sq, 1.0F / 128.0F, p.rms_eps));

    if (lane < 16) {
        float y = (o_elem * rstd) * nw_elem;
        if (has_z && norm_before_gate) {
            y *= gate_val;
        }
        const float y_odd = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(y), 0xB1, 15, 15, true));
        if ((lane & 1) == 0) {
            *((DecGlobalU32*)(out_bf16 + o_base + row_base + lane)) = dec_pack_bf16x2_rne(y, y_odd);
        }
    }

    // Last-Man-Standing Q/K conv_state commit (only the final CTA writes shifted Q/K conv_state).
    if (lds_is_last != 0) {
        if (wave == 0) {
            if (lane < 32) {
                sdec_commit_deferred_conv_state<VecMode>(
                    static_cast<std::int64_t>(hq) * 128LL, slot_idx, lane, p, qk_defer);
            }
        } else if (wave == 1) {
            if (lane < 32) {
                sdec_commit_deferred_conv_state<VecMode>(
                    static_cast<std::int64_t>(nqh + hq) * 128LL, slot_idx, lane, p, qk_defer);
            }
        }
    }
}

// ============================================================================
// 2. Zero-Workspace 512-Thread 2-Pass Super Decode (up to 4 CTAs/CU!)
// ============================================================================
template <int VecMode>
__global__ __launch_bounds__(512, 2)
void super_decode_vfirst_bf16_gqa2_2pass_kernel(FlashQlaSuperDecodeParams p) {
#pragma clang fp contract(off)
    const unsigned bidx = static_cast<unsigned>(dec_readfirstlane_i32(static_cast<int>(blockIdx.x)));
    const int nqh = dec_readfirstlane_i32(p.num_query_heads);
    const int bsz = dec_readfirstlane_i32(p.batch_size);
    const int uflags = dec_readfirstlane_i32(p.flags);

    int b = 0, hq = 0;
    if (__builtin_expect((nqh & (nqh - 1)) == 0, 1)) {
        const int nqh_shift = __builtin_ctz(static_cast<unsigned>(nqh));
        b = dec_readfirstlane_i32(static_cast<int>(bidx) >> nqh_shift);
        if (b >= bsz) return;
        hq = dec_readfirstlane_i32(static_cast<int>(bidx) & (nqh - 1));
    } else {
        b = dec_readfirstlane_i32(static_cast<int>(bidx) / nqh);
        if (b >= bsz) return;
        hq = dec_readfirstlane_i32(static_cast<int>(bidx) - b * nqh);
    }

    const int wave = dec_readfirstlane_i32(static_cast<int>(threadIdx.x) >> 6);
    const int g_idx = wave >> 2;   // 0 or 1
    const int sub_w = wave & 3;    // 0..3
    const int hv = dec_readfirstlane_i32(hq * 2 + g_idx);
    const int lane = prim::lane_id();
    const int qwave = lane >> 4;
    const int lane16 = lane & 15;
    const int row_base = sub_w * 32;

    const bool idx_is_i32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_IDX_IS_I32) != 0;
    const std::int64_t slot_idx = sdec_resolve_slot(p.cache_indices_ptr, b, idx_is_i32);
    const bool invalid_slot =
        (slot_idx < 0) || (p.num_state_slots > 0 && slot_idx >= p.num_state_slots);

    DecGlobalU16* const out_bf16 = (DecGlobalU16*)p.out_ptr;
    const std::int64_t o_base = static_cast<std::int64_t>(b) * p.out_row_stride_elems + static_cast<std::int64_t>(hv) * 128LL;
    if (invalid_slot) {
        if (lane < 32) {
            out_bf16[o_base + row_base + lane] = 0u;
        }
        return;
    }

    alignas(16) __shared__ float lds_q[128];
    alignas(16) __shared__ float lds_k[128];
    alignas(16) __shared__ std::uint32_t lds_vp[2][64];
    __shared__ float lds_qk_sq[4];
    __shared__ float lds_ab[2][2];
    __shared__ float lds_sq[2][4];

    const std::int64_t st_base =
        slot_idx * p.ssm_slot_stride_elems + static_cast<std::int64_t>(hv) * 16384LL;
    const auto* const st_bf16 = static_cast<const std::uint16_t*>(p.ssm_state_ptr);
    auto* const dst_bf16 = static_cast<std::uint16_t*>(p.ssm_state_ptr);
    const std::uint32_t* const st_u32 = reinterpret_cast<const std::uint32_t*>(
        st_bf16 + st_base + static_cast<std::int64_t>(row_base + qwave) * 128LL + lane16 * 8);
    std::uint32_t* const dst_u32 = reinterpret_cast<std::uint32_t*>(
        dst_bf16 + st_base + static_cast<std::int64_t>(row_base + qwave) * 128LL + lane16 * 8);

    DecU4Aligned4 h_raw[4];
    dec_load_bf16_pass<4, true>(st_u32, h_raw);

    const int hv0 = dec_readfirstlane_i32(hq * 2);
    const int hv1 = dec_readfirstlane_i32(hq * 2 + 1);
    sdec_gqa2_prologue<VecMode>(
        p, uflags, b, hq, nqh, hv0, hv1, slot_idx, wave, lane,
        lds_q, lds_k, lds_vp, lds_qk_sq, lds_ab);

    float z_elem = 0.0F;
    float nw_elem = 1.0F;
    const bool has_norm = (p.norm_weight_ptr != nullptr);
    const bool has_z = (p.z_ptr != nullptr);
    const bool nw_f32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_IS_FP32) != 0;
    const bool nw_shared = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_SHARED) != 0;
    if (has_norm && lane < 32) {
        if (has_z) {
            DecConstGlobalU16* const z_bf16 = (DecConstGlobalU16*)p.z_ptr;
            const std::int64_t z_off = static_cast<std::int64_t>(b) * p.z_row_stride_elems +
                                       static_cast<std::int64_t>(hv) * 128LL + row_base + lane;
            z_elem = dec_bf16_bits_to_f32(z_bf16[z_off]);
        }
        const std::int64_t nw_off = nw_shared
            ? static_cast<std::int64_t>(row_base + lane)
            : (static_cast<std::int64_t>(hv) * 128LL + row_base + lane);
        nw_elem = sdec_load_scalar_bf16_or_f32(p.norm_weight_ptr, nw_off, nw_f32);
    }

    __syncthreads();

    const float alpha = lds_ab[g_idx][0];
    const float beta = lds_ab[g_idx][1];
    const int k_off = lane16 * 8;
    DecF4 q0 = *reinterpret_cast<const DecF4*>(&lds_q[k_off + 0]);
    DecF4 q1 = *reinterpret_cast<const DecF4*>(&lds_q[k_off + 4]);
    DecF4 k0 = *reinterpret_cast<const DecF4*>(&lds_k[k_off + 0]);
    DecF4 k1 = *reinterpret_cast<const DecF4*>(&lds_k[k_off + 4]);
    if constexpr (VecMode == 0) {
        const bool use_l2norm = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_USE_QK_L2NORM) != 0;
        const float u_scale = dec_readfirstlane_f32(p.scale);
        const float q_mul = use_l2norm
            ? (u_scale * dec_rsqrt_exact((lds_qk_sq[0] + lds_qk_sq[1]) + p.l2norm_eps))
            : u_scale;
        const float k_mul = use_l2norm
            ? dec_rsqrt_exact((lds_qk_sq[2] + lds_qk_sq[3]) + p.l2norm_eps)
            : 1.0F;
        q0 = dec_pk_mul_f32x4(q0, q_mul);
        q1 = dec_pk_mul_f32x4(q1, q_mul);
        k0 = dec_pk_mul_f32x4(k0, k_mul);
        k1 = dec_pk_mul_f32x4(k1, k_mul);
    }

    const DecU4Aligned4 vp0_a = *reinterpret_cast<const DecU4Aligned4*>(&lds_vp[g_idx][sub_w * 16 + 0]);
    const DecU4Aligned4 vp0_b = *reinterpret_cast<const DecU4Aligned4*>(&lds_vp[g_idx][sub_w * 16 + 4]);
    const std::uint32_t vp0[8] = {
        vp0_a[0], vp0_a[1], vp0_a[2], vp0_a[3],
        vp0_b[0], vp0_b[1], vp0_b[2], vp0_b[3]
    };

    float pq0[4];
    fwd_decode_vfirst_bf16_compute_store<4>(h_raw, vp0, dst_u32, q0, q1, k0, k1, alpha, beta, pq0);
    dec_load_bf16_pass<4, true>(st_u32 + 1024, h_raw);

    const DecU4Aligned4 vp1_a = *reinterpret_cast<const DecU4Aligned4*>(&lds_vp[g_idx][sub_w * 16 + 8]);
    const DecU4Aligned4 vp1_b = *reinterpret_cast<const DecU4Aligned4*>(&lds_vp[g_idx][sub_w * 16 + 12]);
    const std::uint32_t vp1[8] = {
        vp1_a[0], vp1_a[1], vp1_a[2], vp1_a[3],
        vp1_b[0], vp1_b[1], vp1_b[2], vp1_b[3]
    };

    float out0_p0[4], out1_p0[4], out2_p0[4], out3_p0[4];
    dec_quad16_sum_batch<4>(pq0, out0_p0, out1_p0, out2_p0, out3_p0);

    float gate_val = 1.0F;
    if (has_norm && has_z && lane < 32) {
        gate_val = dec_silu_f32(z_elem);
    }

    float pq1[4];
    fwd_decode_vfirst_bf16_compute_store<4>(h_raw, vp1, dst_u32 + 1024, q0, q1, k0, k1, alpha, beta, pq1);

    float out0_p1[4], out1_p1[4], out2_p1[4], out3_p1[4];
    dec_quad16_sum_batch<4>(pq1, out0_p1, out1_p1, out2_p1, out3_p1);

    float o_elem = 0.0F;
    if (lane < 16) {
        o_elem = sdec_pick_lane_o16(out0_p0, out1_p0, out2_p0, out3_p0, lane);
    } else if (lane < 32) {
        o_elem = sdec_pick_lane_o16(out0_p1, out1_p1, out2_p1, out3_p1, lane - 16);
    }

    if (!has_norm) {
        if (lane < 32) {
            const float o_odd = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(o_elem), 0xB1, 15, 15, true));
            if ((lane & 1) == 0) {
                *((DecGlobalU32*)(out_bf16 + o_base + row_base + lane)) = dec_pack_bf16x2_rne(o_elem, o_odd);
            }
        }
        return;
    }

    const bool norm_before_gate = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE) != 0;
    if (has_z && !norm_before_gate && lane < 32) {
        o_elem *= gate_val;
    }
    const float lane_sq = (lane < 32) ? (o_elem * o_elem) : 0.0F;
    const float wave_sq = dec_sum32_lanes(lane_sq, lane);
    if (lane == 0) {
        lds_sq[g_idx][sub_w] = wave_sq;
    }
    __syncthreads();

    const float total_sq = (lds_sq[g_idx][0] + lds_sq[g_idx][1]) + (lds_sq[g_idx][2] + lds_sq[g_idx][3]);
    const float rstd = dec_rsqrt_exact(fmaf(total_sq, 1.0F / 128.0F, p.rms_eps));

    if (lane < 32) {
        float y = (o_elem * rstd) * nw_elem;
        if (has_z && norm_before_gate) {
            y *= gate_val;
        }
        const float y_odd = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(y), 0xB1, 15, 15, true));
        if ((lane & 1) == 0) {
            *((DecGlobalU32*)(out_bf16 + o_base + row_base + lane)) = dec_pack_bf16x2_rne(y, y_odd);
        }
    }
}

// ============================================================================
// 3. General GQA >= 1 4-in-1 Super Decode (BF16 or FP32 V-first SSM, 0 ws)
// ============================================================================
template <bool SsmBf16>
__global__ __launch_bounds__(256, 2)
void super_decode_vfirst_generic_kernel(FlashQlaSuperDecodeParams k_p) {
#pragma clang fp contract(off)
    // Stage the 272-byte param struct into LDS via explicit address_space(3) pointer so the GQA
    // loop emits pure ds_read_b32/b64 + global_* ops (0 flat_* ops, 0 SGPR spill).
    using DecSharedSuperParams = const __attribute__((address_space(3))) FlashQlaSuperDecodeParams;
    using DecSharedU32 = __attribute__((address_space(3))) std::uint32_t;
    __shared__ FlashQlaSuperDecodeParams sp;
    {
        const int tid = static_cast<int>(threadIdx.x);
        constexpr int kWords = static_cast<int>(sizeof(FlashQlaSuperDecodeParams) / sizeof(std::uint32_t));
        if (tid < kWords) {
            ((DecSharedU32*)&sp)[tid] =
                reinterpret_cast<const std::uint32_t*>(&k_p)[tid];
        }
    }
    __syncthreads();
    DecSharedSuperParams* p = (DecSharedSuperParams*)&sp;
    asm volatile("" : "+v"(p) : : "memory");

    const unsigned bidx = static_cast<unsigned>(dec_readfirstlane_i32(static_cast<int>(blockIdx.x)));
    const int nqh = dec_readfirstlane_i32(p->num_query_heads);
    const int nvh = dec_readfirstlane_i32(p->num_value_heads);
    const int bsz = dec_readfirstlane_i32(p->batch_size);
    const int uflags = dec_readfirstlane_i32(p->flags);
    const int gqa_ratio = dec_readfirstlane_i32(nvh / nqh);

    int b = 0, hq = 0;
    if (__builtin_expect((nqh & (nqh - 1)) == 0, 1)) {
        const int nqh_shift = __builtin_ctz(static_cast<unsigned>(nqh));
        b = dec_readfirstlane_i32(static_cast<int>(bidx) >> nqh_shift);
        if (b >= bsz) return;
        hq = dec_readfirstlane_i32(static_cast<int>(bidx) & (nqh - 1));
    } else {
        b = dec_readfirstlane_i32(static_cast<int>(bidx) / nqh);
        if (b >= bsz) return;
        hq = dec_readfirstlane_i32(static_cast<int>(bidx) - b * nqh);
    }

    const int wave = dec_readfirstlane_i32(static_cast<int>(threadIdx.x) >> 6);
    const int lane = prim::lane_id();
    const int qwave = lane >> 4;
    const int lane16 = lane & 15;
    const int row_base = wave * 32;

    const bool idx_is_i32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_IDX_IS_I32) != 0;
    const std::int64_t slot_idx = sdec_resolve_slot(p->cache_indices_ptr, b, idx_is_i32);
    const bool invalid_slot =
        (slot_idx < 0) || (p->num_state_slots > 0 && slot_idx >= p->num_state_slots);

    DecGlobalU16* const out_bf16 = (DecGlobalU16*)p->out_ptr;
    if (invalid_slot) {
#pragma unroll 1
        for (int g = 0; g < gqa_ratio; ++g) {
            const int hv = hq * gqa_ratio + g;
            const std::int64_t o_base =
                static_cast<std::int64_t>(b) * p->out_row_stride_elems + static_cast<std::int64_t>(hv) * 128LL;
            if (lane < 32) {
                out_bf16[o_base + row_base + lane] = 0u;
            }
        }
        return;
    }

    __shared__ float lds_q[128];
    __shared__ float lds_k[128];
    __shared__ float lds_sq[4];
    __shared__ float lds_v_f32[128];

    const float u_scale = dec_readfirstlane_f32(p->scale);
    if (wave == 0) {
        sdec_wave_conv_l2norm_qk(
            p->q_ptr,
            static_cast<std::int64_t>(b) * p->q_row_stride_elems + static_cast<std::int64_t>(hq) * 128LL,
            static_cast<std::int64_t>(hq) * 128LL,
            slot_idx, lane, p, uflags, u_scale, lds_q);
    } else if (wave == 1) {
        sdec_wave_conv_l2norm_qk(
            p->k_ptr,
            static_cast<std::int64_t>(b) * p->k_row_stride_elems + static_cast<std::int64_t>(hq) * 128LL,
            static_cast<std::int64_t>(nqh + hq) * 128LL,
            slot_idx, lane, p, uflags, 1.0F, lds_k);
    }
    __syncthreads();

    const int k_off = lane16 * 8;
    const DecF4 q0{lds_q[k_off + 0], lds_q[k_off + 1], lds_q[k_off + 2], lds_q[k_off + 3]};
    const DecF4 q1{lds_q[k_off + 4], lds_q[k_off + 5], lds_q[k_off + 6], lds_q[k_off + 7]};
    const DecF4 k0{lds_k[k_off + 0], lds_k[k_off + 1], lds_k[k_off + 2], lds_k[k_off + 3]};
    const DecF4 k1{lds_k[k_off + 4], lds_k[k_off + 5], lds_k[k_off + 6], lds_k[k_off + 7]};

    const bool has_norm = (p->norm_weight_ptr != nullptr);
    const bool has_z = (p->z_ptr != nullptr);
    const bool norm_before_gate = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE) != 0;
    const bool nw_f32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_IS_FP32) != 0;
    const bool nw_shared = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_SHARED) != 0;

#pragma unroll 1
    for (int g = 0; g < gqa_ratio; ++g) {
        const int hv = hq * gqa_ratio + g;
        const std::int64_t o_base =
            static_cast<std::int64_t>(b) * p->out_row_stride_elems + static_cast<std::int64_t>(hv) * 128LL;
        const std::int64_t st_base =
            slot_idx * p->ssm_slot_stride_elems + static_cast<std::int64_t>(hv) * 16384LL;

        if (lane < 32) {
            DecConstGlobalU16* const v_u16 = (DecConstGlobalU16*)p->v_ptr;
            const std::int64_t v_base =
                static_cast<std::int64_t>(b) * p->v_row_stride_elems + static_cast<std::int64_t>(hv) * 128LL;
            const std::int64_t ch_v = static_cast<std::int64_t>(2 * nqh + hv) * 128LL + row_base + lane;
            lds_v_f32[row_base + lane] =
                sdec_conv1d_channel(v_u16[v_base + row_base + lane], slot_idx, ch_v, p, uflags);
        }
        prim::wait_lgkmcnt<0>();

        float alpha = 1.0F, beta = 0.0F;
        sdec_eval_gating(p, uflags, b, hv, alpha, beta);

        float o_elem = 0.0F;
        if constexpr (SsmBf16) {
            const auto* const st_bf16 = static_cast<const std::uint16_t*>(p->ssm_state_ptr);
            auto* const dst_bf16 = static_cast<std::uint16_t*>(p->ssm_state_ptr);
            const std::uint32_t* const st_u32 = reinterpret_cast<const std::uint32_t*>(
                st_bf16 + st_base + static_cast<std::int64_t>(row_base + qwave) * 128LL + lane16 * 8);
            std::uint32_t* const dst_u32 = reinterpret_cast<std::uint32_t*>(
                dst_bf16 + st_base + static_cast<std::int64_t>(row_base + qwave) * 128LL + lane16 * 8);

#pragma unroll 1
            for (int pass = 0; pass < 4; ++pass) {
                std::uint32_t vp_p[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r0 = row_base + pass * 8 + 2 * i;
                    vp_p[i] = dec_pack_bf16x2_rne(lds_v_f32[r0], lds_v_f32[r0 + 1]);
                }
                DecU4Aligned4 h_raw[2];
                dec_load_bf16_pass<2, true>(st_u32 + pass * 512, h_raw);
                float pq[2];
                fwd_decode_vfirst_bf16_compute_store<2>(
                    h_raw, vp_p, dst_u32 + pass * 512, q0, q1, k0, k1, alpha, beta, pq);
                float out0[2], out1[2], out2[2], out3[2];
                dec_quad16_sum_batch<2>(pq, out0, out1, out2, out3);
                const int base_l = pass * 8;
                if (lane == base_l + 0) o_elem = out0[0];
                if (lane == base_l + 1) o_elem = out1[0];
                if (lane == base_l + 2) o_elem = out2[0];
                if (lane == base_l + 3) o_elem = out3[0];
                if (lane == base_l + 4) o_elem = out0[1];
                if (lane == base_l + 5) o_elem = out1[1];
                if (lane == base_l + 6) o_elem = out2[1];
                if (lane == base_l + 7) o_elem = out3[1];
            }
        } else {
            auto* const st_f32 = static_cast<float*>(p->ssm_state_ptr) + st_base;
#pragma unroll 1
            for (int q = 0; q < 8; ++q) {
                const int r = row_base + q * 4 + qwave;
                float* const rp = st_f32 + static_cast<std::int64_t>(r) * 128LL + lane16 * 8;
                DecF4 h0 = __builtin_nontemporal_load((DecConstGlobalF4*)(rp + 0));
                DecF4 h1 = __builtin_nontemporal_load((DecConstGlobalF4*)(rp + 4));
                float pk = 0.0F;
                pk = fmaf(h0[0], k0[0], pk); pk = fmaf(h0[1], k0[1], pk);
                pk = fmaf(h0[2], k0[2], pk); pk = fmaf(h0[3], k0[3], pk);
                pk = fmaf(h1[0], k1[0], pk); pk = fmaf(h1[1], k1[1], pk);
                pk = fmaf(h1[2], k1[2], pk); pk = fmaf(h1[3], k1[3], pk);
                float old0[1], old1[1], old2[1], old3[1];
                float pk1[1] = {pk};
                dec_quad16_sum_batch<1>(pk1, old0, old1, old2, old3);

                const float v_r = lds_v_f32[r];
                const float old_r = (qwave == 0) ? old0[0] : (qwave == 1) ? old1[0] : (qwave == 2) ? old2[0] : old3[0];
                const float delta = beta * (v_r - alpha * old_r);
                h0 = dec_pk_fma_f32x4(k0, delta, dec_pk_mul_f32x4(h0, alpha));
                h1 = dec_pk_fma_f32x4(k1, delta, dec_pk_mul_f32x4(h1, alpha));
                asm volatile("global_store_dwordx4 %0, %1, off slc" :: "v"(rp + 0), "v"(h0) : "memory");
                asm volatile("global_store_dwordx4 %0, %1, off slc" :: "v"(rp + 4), "v"(h1) : "memory");
                float pq = 0.0F;
                pq = fmaf(h0[0], q0[0], pq); pq = fmaf(h0[1], q0[1], pq);
                pq = fmaf(h0[2], q0[2], pq); pq = fmaf(h0[3], q0[3], pq);
                pq = fmaf(h1[0], q1[0], pq); pq = fmaf(h1[1], q1[1], pq);
                pq = fmaf(h1[2], q1[2], pq); pq = fmaf(h1[3], q1[3], pq);
                float pq1[1] = {pq};
                float o0[1], o1[1], o2[1], o3[1];
                dec_quad16_sum_batch<1>(pq1, o0, o1, o2, o3);
                if (lane == 4 * q + 0) o_elem = o0[0];
                if (lane == 4 * q + 1) o_elem = o1[0];
                if (lane == 4 * q + 2) o_elem = o2[0];
                if (lane == 4 * q + 3) o_elem = o3[0];
            }
        }

        if (!has_norm) {
            if (lane < 32) {
                out_bf16[o_base + row_base + lane] = dec_f32_to_bf16_fast(o_elem);
            }
            continue;
        }

        float gate_val = 1.0F;
        if (has_z && lane < 32) {
            DecConstGlobalU16* const z_bf16 = (DecConstGlobalU16*)p->z_ptr;
            const std::int64_t z_off =
                static_cast<std::int64_t>(b) * p->z_row_stride_elems + static_cast<std::int64_t>(hv) * 128LL + row_base + lane;
            gate_val = dec_silu_f32(dec_bf16_bits_to_f32(z_bf16[z_off]));
            if (!norm_before_gate) {
                o_elem *= gate_val;
            }
        }
        const float lane_sq = (lane < 32) ? (o_elem * o_elem) : 0.0F;
        const float wave_sq = dec_sum32_lanes(lane_sq, lane);
        if (lane == 0) {
            lds_sq[wave] = wave_sq;
        }
        __syncthreads();

        const float total_sq = (lds_sq[0] + lds_sq[1]) + (lds_sq[2] + lds_sq[3]);
        const float rstd = dec_rsqrt_exact(fmaf(total_sq, 1.0F / 128.0F, p->rms_eps));
        if (lane < 32) {
            const std::int64_t nw_off = nw_shared
                ? static_cast<std::int64_t>(row_base + lane)
                : (static_cast<std::int64_t>(hv) * 128LL + row_base + lane);
            const float nw = sdec_load_scalar_bf16_or_f32(p->norm_weight_ptr, nw_off, nw_f32);
            float y = (o_elem * rstd) * nw;
            if (has_z && norm_before_gate) {
                y *= gate_val;
            }
            out_bf16[o_base + row_base + lane] = dec_f32_to_bf16_fast(y);
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. L2-Pipelined 2-Stage & 3-Stage Super Decode Kernels
//    Single-wave (64 thr, 0 s_barrier!) Stage 1 Conv1D + L2Norm + Gating:
//    VecMode == 0: general scalar Conv1D + gating (64 ch/CTA)
//    VecMode == 1: Vec4RowFast ([slots, 3, conv_dim], dim_stride=1, 256 ch/CTA, 0 B LDS)
//    VecMode == 2: Vec4ColFast ([slots, conv_dim, 3], 256 ch/CTA, 1536 B LDS, 16B dwordx4 R/W, 0 s_barrier!)
// ============================================================================
template <int VecMode>
__global__ __launch_bounds__(64, 8)
void super_conv1d_gating_kernel(
    FlashQlaSuperDecodeParams p,
    std::uint16_t* __restrict__ scratch_qkv,
    float* __restrict__ scratch_g,
    float* __restrict__ scratch_beta,
    int num_ch_blocks) {
#pragma clang fp contract(off)
    const int bidx = dec_readfirstlane_i32(static_cast<int>(blockIdx.x));
    const int nb = dec_readfirstlane_i32(num_ch_blocks);
    const int bsz = dec_readfirstlane_i32(p.batch_size);
    int b = 0, ch_blk = 0;
    if (__builtin_expect((nb & (nb - 1)) == 0, 1)) {
        const int nb_shift = __builtin_ctz(static_cast<unsigned>(nb));
        b = dec_readfirstlane_i32(bidx >> nb_shift);
        if (b >= bsz) return;
        ch_blk = dec_readfirstlane_i32(bidx & (nb - 1));
    } else {
        b = dec_readfirstlane_i32(bidx / nb);
        if (b >= bsz) return;
        ch_blk = dec_readfirstlane_i32(bidx - b * nb);
    }
    const int tid = prim::lane_id();
    const int uflags = dec_readfirstlane_i32(p.flags);
    const bool idx_is_i32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_IDX_IS_I32) != 0;
    const std::int64_t slot_idx = sdec_resolve_slot(p.cache_indices_ptr, b, idx_is_i32);
    if (slot_idx < 0 || (p.num_state_slots > 0 && slot_idx >= p.num_state_slots)) {
        return;
    }

    const int nqh = dec_readfirstlane_i32(p.num_query_heads);
    const int nvh = dec_readfirstlane_i32(p.num_value_heads);
    const bool skip_conv = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_SKIP_CONV) != 0 ||
                           (p.conv_state_ptr == nullptr);

    if (!skip_conv) {
        const int q_dim = nqh * 128;
        const int conv_dim = 2 * q_dim + nvh * 128;
        if constexpr (VecMode == 1 || VecMode == 2) {
            const bool do_silu = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_CONV_SILU) != 0;
            const int ch0 = (ch_blk * 64 + tid) * 4;
            if (ch0 < conv_dim) {
                const std::uint16_t* src_ptr = nullptr;
                if (ch0 < q_dim) {
                    src_ptr = static_cast<const std::uint16_t*>(p.q_ptr) +
                              static_cast<std::int64_t>(b) * p.q_row_stride_elems + ch0;
                } else if (ch0 < 2 * q_dim) {
                    src_ptr = static_cast<const std::uint16_t*>(p.k_ptr) +
                              static_cast<std::int64_t>(b) * p.k_row_stride_elems + (ch0 - q_dim);
                } else {
                    src_ptr = static_cast<const std::uint16_t*>(p.v_ptr) +
                              static_cast<std::int64_t>(b) * p.v_row_stride_elems + (ch0 - 2 * q_dim);
                }

                // Issue ALL global loads (conv_state + x + conv_weight + conv_bias) concurrently at t=0!
                std::uint16_t s0_u[4], s1_u[4], s2_u[4];
                DecU4Aligned4 cs_v0{}, cs_v1{};
                DecGlobalU4* cs_blk_u4 = nullptr;
                std::uint64_t s0_pack_r = 0ULL, s1_pack_r = 0ULL, s2_pack_r = 0ULL;
                std::uint16_t *p0_r = nullptr, *p1_r = nullptr, *p2_r = nullptr;
                if constexpr (VecMode == 2) {
                    cs_blk_u4 = (DecGlobalU4*)(
                        static_cast<std::uint16_t*>(p.conv_state_ptr) +
                        slot_idx * p.conv_state_slot_stride_elems +
                        static_cast<std::int64_t>(ch_blk) * 256LL * 3LL);
                    cs_v0 = __builtin_nontemporal_load((DecConstGlobalU4*)(cs_blk_u4 + tid));
                    if (tid < 32) {
                        cs_v1 = __builtin_nontemporal_load((DecConstGlobalU4*)(cs_blk_u4 + 64 + tid));
                    }
                } else {
                    auto* const cs_u16 = static_cast<std::uint16_t*>(p.conv_state_ptr);
                    const std::int64_t cs_base = slot_idx * p.conv_state_slot_stride_elems + ch0;
                    const std::int64_t cs_t = p.conv_state_tok_stride_elems;
                    p0_r = cs_u16 + cs_base + 0 * cs_t;
                    p1_r = cs_u16 + cs_base + 1 * cs_t;
                    p2_r = cs_u16 + cs_base + 2 * cs_t;
                    s0_pack_r = __builtin_nontemporal_load((DecConstGlobalU64*)p0_r);
                    s1_pack_r = __builtin_nontemporal_load((DecConstGlobalU64*)p1_r);
                    s2_pack_r = __builtin_nontemporal_load((DecConstGlobalU64*)p2_r);
                }

                const std::uint64_t x_pack = *((DecConstGlobalU64*)src_ptr);
                const auto* const cw_u4 = (DecConstGlobalU4*)(
                    static_cast<const std::uint16_t*>(p.conv_weight_ptr) + static_cast<std::int64_t>(ch0) * 4LL);
                const DecU4Aligned4 w01 = cw_u4[0];
                const DecU4Aligned4 w23 = cw_u4[1];
                const std::uint64_t cb_pack = (p.conv_bias_ptr != nullptr)
                    ? *((DecConstGlobalU64*)(static_cast<const std::uint16_t*>(p.conv_bias_ptr) + ch0))
                    : 0ULL;

                if constexpr (VecMode == 1) {
                    const std::uint64_t a0 = reinterpret_cast<std::uint64_t>(p0_r);
                    const std::uint64_t a1 = reinterpret_cast<std::uint64_t>(p1_r);
                    const std::uint64_t a2 = reinterpret_cast<std::uint64_t>(p2_r);
                    asm volatile("global_store_dwordx2 %0, %1, off slc" :: "v"(a0), "v"(s1_pack_r) : "memory");
                    asm volatile("global_store_dwordx2 %0, %1, off slc" :: "v"(a1), "v"(s2_pack_r) : "memory");
                    asm volatile("global_store_dwordx2 %0, %1, off slc" :: "v"(a2), "v"(x_pack) : "memory");
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int sh = i * 16;
                        s0_u[i] = static_cast<std::uint16_t>((s0_pack_r >> sh) & 0xffffULL);
                        s1_u[i] = static_cast<std::uint16_t>((s1_pack_r >> sh) & 0xffffULL);
                        s2_u[i] = static_cast<std::uint16_t>((s2_pack_r >> sh) & 0xffffULL);
                    }
                } else {
                    // Single wave64 (lockstep!) + 1536 B LDS transpose -> 16 B dwordx4 coalesced R/W, 0 s_barrier!
                    alignas(16) __shared__ std::uint64_t lds_cs[192];
                    auto* const lds_u4 = reinterpret_cast<DecU4Aligned4*>(lds_cs);
                    lds_u4[tid] = cs_v0;
                    if (tid < 32) {
                        lds_u4[64 + tid] = cs_v1;
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    const std::uint64_t c0 = lds_cs[tid * 3 + 0];
                    const std::uint64_t c1 = lds_cs[tid * 3 + 1];
                    const std::uint64_t c2 = lds_cs[tid * 3 + 2];
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    s0_u[0] = static_cast<std::uint16_t>(c0 & 0xffffULL);
                    s1_u[0] = static_cast<std::uint16_t>((c0 >> 16) & 0xffffULL);
                    s2_u[0] = static_cast<std::uint16_t>((c0 >> 32) & 0xffffULL);
                    s0_u[1] = static_cast<std::uint16_t>((c0 >> 48) & 0xffffULL);
                    s1_u[1] = static_cast<std::uint16_t>(c1 & 0xffffULL);
                    s2_u[1] = static_cast<std::uint16_t>((c1 >> 16) & 0xffffULL);
                    s0_u[2] = static_cast<std::uint16_t>((c1 >> 32) & 0xffffULL);
                    s1_u[2] = static_cast<std::uint16_t>((c1 >> 48) & 0xffffULL);
                    s2_u[2] = static_cast<std::uint16_t>(c2 & 0xffffULL);
                    s0_u[3] = static_cast<std::uint16_t>((c2 >> 16) & 0xffffULL);
                    s1_u[3] = static_cast<std::uint16_t>((c2 >> 32) & 0xffffULL);
                    s2_u[3] = static_cast<std::uint16_t>((c2 >> 48) & 0xffffULL);
                    const std::uint64_t x0 = x_pack & 0xffffULL;
                    const std::uint64_t x1 = (x_pack >> 16) & 0xffffULL;
                    const std::uint64_t x2 = (x_pack >> 32) & 0xffffULL;
                    const std::uint64_t x3 = (x_pack >> 48) & 0xffffULL;
                    const std::uint64_t o0 = static_cast<std::uint64_t>(s1_u[0]) |
                                             (static_cast<std::uint64_t>(s2_u[0]) << 16) |
                                             (x0 << 32) |
                                             (static_cast<std::uint64_t>(s1_u[1]) << 48);
                    const std::uint64_t o1 = static_cast<std::uint64_t>(s2_u[1]) |
                                             (x1 << 16) |
                                             (static_cast<std::uint64_t>(s1_u[2]) << 32) |
                                             (static_cast<std::uint64_t>(s2_u[2]) << 48);
                    const std::uint64_t o2 = x2 |
                                             (static_cast<std::uint64_t>(s1_u[3]) << 16) |
                                             (static_cast<std::uint64_t>(s2_u[3]) << 32) |
                                             (x3 << 48);
                    lds_cs[tid * 3 + 0] = o0;
                    lds_cs[tid * 3 + 1] = o1;
                    lds_cs[tid * 3 + 2] = o2;
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    const DecU4Aligned4 wv0 = lds_u4[tid];
                    const std::uint64_t cs_addr0 = reinterpret_cast<std::uint64_t>(cs_blk_u4 + tid);
                    asm volatile("global_store_dwordx4 %0, %1, off slc" :: "v"(cs_addr0), "v"(wv0) : "memory");
                    if (tid < 32) {
                        const DecU4Aligned4 wv1 = lds_u4[64 + tid];
                        const std::uint64_t cs_addr1 = reinterpret_cast<std::uint64_t>(cs_blk_u4 + 64 + tid);
                        asm volatile("global_store_dwordx4 %0, %1, off slc" :: "v"(cs_addr1), "v"(wv1) : "memory");
                    }
                }

                const std::uint32_t w_lo[4] = {w01[0], w01[2], w23[0], w23[2]};
                const std::uint32_t w_hi[4] = {w01[1], w01[3], w23[1], w23[3]};
                float acc4[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int sh = i * 16;
                    float acc = (p.conv_bias_ptr != nullptr)
                        ? dec_bf16_bits_to_f32(static_cast<std::uint16_t>((cb_pack >> sh) & 0xffffULL))
                        : 0.0F;
                    const float s0 = dec_bf16_bits_to_f32(s0_u[i]);
                    const float s1 = dec_bf16_bits_to_f32(s1_u[i]);
                    const float s2 = dec_bf16_bits_to_f32(s2_u[i]);
                    const float xv = dec_bf16_bits_to_f32(static_cast<std::uint16_t>((x_pack >> sh) & 0xffffULL));
                    const DecF2 wa = dec_decode_bf16x2(w_lo[i]);
                    const DecF2 wb = dec_decode_bf16x2(w_hi[i]);
                    acc = fmaf(s0, wa[0], acc);
                    acc = fmaf(s1, wa[1], acc);
                    acc = fmaf(s2, wb[0], acc);
                    acc = fmaf(xv, wb[1], acc);
                    acc4[i] = acc;
                }
                float y4[4];
                if (do_silu) {
                    const DecF2 s01 = dec_silu_f32x2(DecF2{acc4[0], acc4[1]});
                    const DecF2 s23 = dec_silu_f32x2(DecF2{acc4[2], acc4[3]});
                    y4[0] = s01[0]; y4[1] = s01[1]; y4[2] = s23[0]; y4[3] = s23[1];
                } else {
                    y4[0] = acc4[0]; y4[1] = acc4[1]; y4[2] = acc4[2]; y4[3] = acc4[3];
                }
                // Fused half-wave (32 threads x 4 ch = 128 dims = exact Q/K head) L2Norm!
                const bool use_l2norm = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_USE_QK_L2NORM) != 0;
                if (use_l2norm && ch0 < 2 * q_dim) {
                    float sq = fmaf(y4[0], y4[0], fmaf(y4[1], y4[1], fmaf(y4[2], y4[2], y4[3] * y4[3])));
                    sq = dec_sum16_lanes(sq, tid);
                    sq += __int_as_float(__builtin_amdgcn_ds_bpermute((tid ^ 16) << 2, __float_as_int(sq)));
                    const float rstd = dec_rsqrt_exact(sq + p.l2norm_eps);
                    y4[0] *= rstd;
                    y4[1] *= rstd;
                    y4[2] *= rstd;
                    y4[3] *= rstd;
                }
                const std::uint32_t p0 = dec_pack_bf16x2_rne(y4[0], y4[1]);
                const std::uint32_t p1 = dec_pack_bf16x2_rne(y4[2], y4[3]);
                const std::uint64_t out_pack =
                    static_cast<std::uint64_t>(p0) | (static_cast<std::uint64_t>(p1) << 32);
                *((DecGlobalU64*)(scratch_qkv + static_cast<std::int64_t>(b) * conv_dim + ch0)) = out_pack;
            }
        } else {
            const int ch = ch_blk * 64 + tid;
            if (ch < conv_dim) {
                std::uint16_t raw_x = 0u;
                if (ch < q_dim) {
                    raw_x = static_cast<const std::uint16_t*>(p.q_ptr)[
                        static_cast<std::int64_t>(b) * p.q_row_stride_elems + ch];
                } else if (ch < 2 * q_dim) {
                    raw_x = static_cast<const std::uint16_t*>(p.k_ptr)[
                        static_cast<std::int64_t>(b) * p.k_row_stride_elems + (ch - q_dim)];
                } else {
                    raw_x = static_cast<const std::uint16_t*>(p.v_ptr)[
                        static_cast<std::int64_t>(b) * p.v_row_stride_elems + (ch - 2 * q_dim)];
                }
                const float y = sdec_conv1d_channel(raw_x, slot_idx, static_cast<std::int64_t>(ch), &p, uflags);
                scratch_qkv[static_cast<std::int64_t>(b) * conv_dim + ch] = dec_f32_to_bf16_fast(y);
            }
        }
    }

    if (ch_blk == 0) {
        const bool ab_f32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_AB_IS_FP32) != 0;
        const bool dt_f32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_DT_BIAS_IS_FP32) != 0;
        constexpr float kLog2E = 1.4426950408889634F;
        constexpr float kLn2 = 0.6931471805599453F;
        for (int hv = tid; hv < nvh; hv += 64) {
            const float a_val = sdec_load_scalar_bf16_or_f32(
                p.a_ptr, static_cast<std::int64_t>(b) * p.a_row_stride_elems + hv, ab_f32);
            const float b_val = sdec_load_scalar_bf16_or_f32(
                p.b_ptr, static_cast<std::int64_t>(b) * p.b_row_stride_elems + hv, ab_f32);
            const float a_log = p.a_log_ptr[hv];
            const float dt_b = sdec_load_scalar_bf16_or_f32(p.dt_bias_ptr, hv, dt_f32);
            const float x = a_val + dt_b;
            const float sp = (x > 20.0F)
                ? x
                : (dec_log2f(1.0F + dec_exp2f(x * kLog2E)) * kLn2);
            const float rg = -dec_exp2f(a_log * kLog2E) * sp;
            const float bt = __builtin_amdgcn_rcpf(1.0F + dec_exp2f(-b_val * kLog2E));
            const std::int64_t g_off = static_cast<std::int64_t>(b) * nvh + hv;
            scratch_g[g_off] = rg;
            scratch_beta[g_off] = bt;
        }
    }
}

__global__ __launch_bounds__(64, 4)
void super_rmsnorm_gated_epilogue_kernel(
    const std::uint16_t* __restrict__ core_o_ptr,
    const std::uint16_t* __restrict__ z_ptr,
    const void* __restrict__ norm_weight_ptr,
    const void* __restrict__ cache_indices_ptr,
    std::uint16_t* __restrict__ out_ptr,
    std::int64_t z_row_stride_elems,
    std::int64_t out_row_stride_elems,
    int batch_size,
    int num_value_heads,
    int num_state_slots,
    int flags,
    float rms_eps) {
#pragma clang fp contract(off)
    const int lane = prim::lane_id();
    const int sub_h = lane >> 4;
    const int lane16 = lane & 15;
    const int head_id = static_cast<int>(blockIdx.x) * 4 + sub_h;
    const int total_heads = batch_size * num_value_heads;
    if (head_id >= total_heads) return;

    const int b = head_id / num_value_heads;
    const int hv = head_id - b * num_value_heads;
    const bool idx_is_i32 = (flags & FLASH_QLA_SUPER_DECODE_FLAG_IDX_IS_I32) != 0;
    std::int64_t slot_idx = static_cast<std::int64_t>(b);
    if (cache_indices_ptr != nullptr) {
        slot_idx = idx_is_i32
            ? static_cast<std::int64_t>(static_cast<const std::int32_t*>(cache_indices_ptr)[b])
            : static_cast<const std::int64_t*>(cache_indices_ptr)[b];
    }
    const bool invalid_slot = (slot_idx < 0) || (num_state_slots > 0 && slot_idx >= num_state_slots);

    std::uint16_t* const out_h =
        out_ptr + static_cast<std::int64_t>(b) * out_row_stride_elems + static_cast<std::int64_t>(hv) * 128LL + lane16 * 8;
    const bool out_aligned16 = ((reinterpret_cast<std::uintptr_t>(out_h) & 15u) == 0u);
    if (invalid_slot) {
        if (out_aligned16) {
            *reinterpret_cast<DecU4Aligned4*>(out_h) = DecU4Aligned4{0u, 0u, 0u, 0u};
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) out_h[i] = 0u;
        }
        return;
    }

    const std::uint32_t* const co_u32 = reinterpret_cast<const std::uint32_t*>(
        core_o_ptr + static_cast<std::int64_t>(head_id) * 128LL + lane16 * 8);
    const DecU4Aligned4 co_v = *reinterpret_cast<const DecU4Aligned4*>(co_u32);
    float x[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const DecF2 f2 = dec_decode_bf16x2(co_v[i]);
        x[2 * i + 0] = f2[0];
        x[2 * i + 1] = f2[1];
    }

    const bool has_z = (z_ptr != nullptr);
    const bool norm_before_gate = (flags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE) != 0;
    float gv[8] = {1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F};
    if (has_z) {
        const std::uint16_t* const zh =
            z_ptr + static_cast<std::int64_t>(b) * z_row_stride_elems + static_cast<std::int64_t>(hv) * 128LL + lane16 * 8;
        if ((reinterpret_cast<std::uintptr_t>(zh) & 15u) == 0u) {
            const DecU4Aligned4 zv = *reinterpret_cast<const DecU4Aligned4*>(zh);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const DecF2 f2 = dec_decode_bf16x2(zv[i]);
                gv[2 * i + 0] = dec_silu_f32(f2[0]);
                gv[2 * i + 1] = dec_silu_f32(f2[1]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) gv[i] = dec_silu_f32(dec_bf16_bits_to_f32(zh[i]));
        }
        if (!norm_before_gate) {
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] *= gv[i];
        }
    }

    float sq = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) sq = fmaf(x[i], x[i], sq);
    sq = dec_sum16_lanes(sq, lane);
    const float rstd = dec_rsqrt_exact(fmaf(sq, 1.0F / 128.0F, rms_eps));

    const bool nw_f32 = (flags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_IS_FP32) != 0;
    const bool nw_shared = (flags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_SHARED) != 0;
    const std::int64_t nw_off = nw_shared
        ? static_cast<std::int64_t>(lane16 * 8)
        : (static_cast<std::int64_t>(hv) * 128LL + lane16 * 8);
    float nw[8];
    if (nw_f32) {
        const float* const wp = static_cast<const float*>(norm_weight_ptr) + nw_off;
#pragma unroll
        for (int i = 0; i < 8; ++i) nw[i] = wp[i];
    } else {
        const std::uint16_t* const wp = static_cast<const std::uint16_t*>(norm_weight_ptr) + nw_off;
        if ((reinterpret_cast<std::uintptr_t>(wp) & 15u) == 0u) {
            const DecU4Aligned4 wv = *reinterpret_cast<const DecU4Aligned4*>(wp);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const DecF2 f2 = dec_decode_bf16x2(wv[i]);
                nw[2 * i + 0] = f2[0];
                nw[2 * i + 1] = f2[1];
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) nw[i] = dec_bf16_bits_to_f32(wp[i]);
        }
    }

    float y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = (x[i] * rstd) * nw[i];
        if (has_z && norm_before_gate) v *= gv[i];
        y[i] = v;
    }

    DecU4Aligned4 packed;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        packed[i] = dec_pack_bf16x2_rne(y[2 * i + 0], y[2 * i + 1]);
    }
    if (out_aligned16) {
        *reinterpret_cast<DecU4Aligned4*>(out_h) = packed;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_h[2 * i + 0] = static_cast<std::uint16_t>(packed[i] & 0xffffu);
            out_h[2 * i + 1] = static_cast<std::uint16_t>(packed[i] >> 16);
        }
    }
}

// ============================================================================
// 5. Fused Stage 2 (Decode + In-Register RMSNormGated, 1 CTA per (b, hv)):
//    - Eliminates Stage 3 kernel launch & scratch_core_o traffic completely!
//    - Supports arbitrary GQA >= 1 (both 35B/122B Hq=16,Hv=32 and 397B Hq=16,Hv=64).
//    - W=8 (512 thr, 1-pass, 32B LDS) for small/mid batches; W=4 (256 thr, 2-pass, 16B LDS) for large batches.
// ============================================================================
template <int W, bool HasZ, bool NwIsFp32>
__global__ __launch_bounds__(W * 64, 4)
void super_decode_stage2_fused_bf16_kernel(
    const std::uint16_t* __restrict__ q_ptr,
    const std::uint16_t* __restrict__ k_ptr,
    const std::uint16_t* __restrict__ v_ptr,
    const float* __restrict__ raw_g_ptr,
    const float* __restrict__ beta_ptr,
    std::uint16_t* __restrict__ ssm_state_ptr,
    const std::uint16_t* __restrict__ z_ptr,
    const void* __restrict__ norm_weight_ptr,
    const void* __restrict__ cache_indices_ptr,
    std::uint16_t* __restrict__ out_ptr,
    std::int64_t qkv_row_stride_elems,
    std::int64_t ssm_slot_stride_elems,
    std::int64_t z_row_stride_elems,
    std::int64_t out_row_stride_elems,
    int batch_size,
    int num_value_heads,
    int gqa_ratio,
    int num_state_slots,
    int flags,
    int do_l2norm,
    float eff_scale,
    float l2norm_eps,
    float rms_eps) {
#pragma clang fp contract(off)
    static_assert(W == 4 || W == 8);
    constexpr int kRowsPerWave = 128 / W;  // 32 (W=4) or 16 (W=8)
    const int bidx = dec_readfirstlane_i32(static_cast<int>(blockIdx.x));
    const int nvh = dec_readfirstlane_i32(num_value_heads);
    const int gqa = dec_readfirstlane_i32(gqa_ratio);
    int b = 0, hv = 0, hq = 0;
    if (__builtin_expect(((nvh & (nvh - 1)) == 0) && ((gqa & (gqa - 1)) == 0), 1)) {
        const int nvh_shift = __builtin_ctz(static_cast<unsigned>(nvh));
        const int gqa_shift = __builtin_ctz(static_cast<unsigned>(gqa));
        b = dec_readfirstlane_i32(bidx >> nvh_shift);
        if (b >= dec_readfirstlane_i32(batch_size)) return;
        hv = dec_readfirstlane_i32(bidx & (nvh - 1));
        hq = dec_readfirstlane_i32(hv >> gqa_shift);
    } else {
        b = dec_readfirstlane_i32(bidx / nvh);
        if (b >= dec_readfirstlane_i32(batch_size)) return;
        hv = dec_readfirstlane_i32(bidx - b * nvh);
        hq = dec_readfirstlane_i32(hv / gqa);
    }
    const int uflags = dec_readfirstlane_i32(flags);

    const int wave = dec_readfirstlane_i32(static_cast<int>(threadIdx.x) >> 6);
    const int lane = prim::lane_id();
    const int qwave = lane >> 4;
    const int lane16 = lane & 15;
    const int row_base = wave * kRowsPerWave;

    const bool idx_is_i32 = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_IDX_IS_I32) != 0;
    const std::int64_t slot_idx = sdec_resolve_slot(cache_indices_ptr, b, idx_is_i32);
    const bool invalid_slot = (slot_idx < 0) || (num_state_slots > 0 && slot_idx >= num_state_slots);

    DecGlobalU16* const out_bf16 = (DecGlobalU16*)out_ptr;
    const std::int64_t o_base = static_cast<std::int64_t>(b) * out_row_stride_elems +
                                static_cast<std::int64_t>(hv) * 128LL;
    if (invalid_slot) {
        if (lane < kRowsPerWave) {
            out_bf16[o_base + row_base + lane] = 0u;
        }
        return;
    }

    __shared__ float lds_sq[W];

    // 1. Issue Pass 0 SSM state prefetch AT t=0!
    const std::int64_t st_base =
        slot_idx * ssm_slot_stride_elems + static_cast<std::int64_t>(hv) * 16384LL;
    const std::uint32_t* const st_u32 = reinterpret_cast<const std::uint32_t*>(
        ssm_state_ptr + st_base + static_cast<std::int64_t>(row_base + qwave) * 128LL + lane16 * 8);
    std::uint32_t* const dst_u32 = reinterpret_cast<std::uint32_t*>(
        ssm_state_ptr + st_base + static_cast<std::int64_t>(row_base + qwave) * 128LL + lane16 * 8);

    DecU4Aligned4 h_raw[4];
    dec_load_bf16_pass<4, true>(st_u32, h_raw);

    // 2. Overlapped L2-resident prologue: Q, K, V0, g, beta, z, norm_weight.
    const std::int64_t qk_off = static_cast<std::int64_t>(b) * qkv_row_stride_elems +
                                static_cast<std::int64_t>(hq) * 128LL + lane16 * 8;
    const DecU4Aligned4 q_pack = *((DecConstGlobalU4*)(q_ptr + qk_off));
    const DecU4Aligned4 k_pack = *((DecConstGlobalU4*)(k_ptr + qk_off));

    const std::int64_t v_row_off = static_cast<std::int64_t>(b) * qkv_row_stride_elems +
                                   static_cast<std::int64_t>(hv) * 128LL + row_base;
    const DecU4Aligned4 vp0_a = *((DecConstGlobalU4*)(v_ptr + v_row_off + 0));
    const DecU4Aligned4 vp0_b = *((DecConstGlobalU4*)(v_ptr + v_row_off + 8));
    const std::uint32_t vp0[8] = {
        vp0_a[0], vp0_a[1], vp0_a[2], vp0_a[3],
        vp0_b[0], vp0_b[1], vp0_b[2], vp0_b[3]
    };

    const std::int64_t gb_off = static_cast<std::int64_t>(b) * nvh + hv;
    constexpr float kLog2E = 1.4426950408889634F;
    const float raw_g = ((DecConstGlobalF32*)raw_g_ptr)[gb_off];
    const float beta = ((DecConstGlobalF32*)beta_ptr)[gb_off];
    const float alpha = dec_exp2f(raw_g * kLog2E);

    float z_elem = 0.0F;
    float nw_elem = 1.0F;
    const bool nw_shared = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_SHARED) != 0;
    if (lane < kRowsPerWave) {
        if constexpr (HasZ) {
            const std::int64_t z_off = static_cast<std::int64_t>(b) * z_row_stride_elems +
                                       static_cast<std::int64_t>(hv) * 128LL + row_base + lane;
            z_elem = dec_bf16_bits_to_f32(((DecConstGlobalU16*)z_ptr)[z_off]);
        }
        const std::int64_t nw_off = nw_shared
            ? static_cast<std::int64_t>(row_base + lane)
            : (static_cast<std::int64_t>(hv) * 128LL + row_base + lane);
        if constexpr (NwIsFp32) {
            nw_elem = ((DecConstGlobalF32*)norm_weight_ptr)[nw_off];
        } else {
            nw_elem = dec_bf16_bits_to_f32(((DecConstGlobalU16*)norm_weight_ptr)[nw_off]);
        }
    }

    const DecF2 qa = dec_decode_bf16x2(q_pack[0]);
    const DecF2 qb = dec_decode_bf16x2(q_pack[1]);
    const DecF2 qc = dec_decode_bf16x2(q_pack[2]);
    const DecF2 qd = dec_decode_bf16x2(q_pack[3]);
    DecF4 q0{qa[0], qa[1], qb[0], qb[1]};
    DecF4 q1{qc[0], qc[1], qd[0], qd[1]};

    const DecF2 ka = dec_decode_bf16x2(k_pack[0]);
    const DecF2 kb = dec_decode_bf16x2(k_pack[1]);
    const DecF2 kc = dec_decode_bf16x2(k_pack[2]);
    const DecF2 kd = dec_decode_bf16x2(k_pack[3]);
    DecF4 k0{ka[0], ka[1], kb[0], kb[1]};
    DecF4 k1{kc[0], kc[1], kd[0], kd[1]};

    float q_mul = eff_scale;
    if (__builtin_expect(dec_readfirstlane_i32(do_l2norm) != 0, 0)) {
        DecF2 qs = dec_pk_mul_f32(qa, qa);
        qs = dec_pk_fma_f32(qb, qb, qs);
        qs = dec_pk_fma_f32(qc, qc, qs);
        qs = dec_pk_fma_f32(qd, qd, qs);
        DecF2 ks = dec_pk_mul_f32(ka, ka);
        ks = dec_pk_fma_f32(kb, kb, ks);
        ks = dec_pk_fma_f32(kc, kc, ks);
        ks = dec_pk_fma_f32(kd, kd, ks);
        const float q_ss = dec_sum16_lanes(qs[0] + qs[1], lane);
        const float k_ss = dec_sum16_lanes(ks[0] + ks[1], lane);
        q_mul *= dec_rsqrt_exact(q_ss + l2norm_eps);
        const float k_mul = dec_rsqrt_exact(k_ss + l2norm_eps);
        k0 = dec_pk_mul_f32x4(k0, k_mul);
        k1 = dec_pk_mul_f32x4(k1, k_mul);
    }
    q0 = dec_pk_mul_f32x4(q0, q_mul);
    q1 = dec_pk_mul_f32x4(q1, q_mul);

    // 3. Pass 0 compute + streaming store!
    float pq0[4];
    fwd_decode_vfirst_bf16_compute_store<4>(h_raw, vp0, dst_u32, q0, q1, k0, k1, alpha, beta, pq0);

    float o_elem = 0.0F;
    float gate_val = 1.0F;
    if constexpr (W == 4) {
        // Issue Pass 1 HBM prefetch immediately so Pass 0 reduction + SiLU hide its latency!
        dec_load_bf16_pass<4, true>(st_u32 + 1024, h_raw);
        const DecU4Aligned4 vp1_a = *((DecConstGlobalU4*)(v_ptr + v_row_off + 16));
        const DecU4Aligned4 vp1_b = *((DecConstGlobalU4*)(v_ptr + v_row_off + 24));
        const std::uint32_t vp1[8] = {
            vp1_a[0], vp1_a[1], vp1_a[2], vp1_a[3],
            vp1_b[0], vp1_b[1], vp1_b[2], vp1_b[3]
        };
        float out0_p0[4], out1_p0[4], out2_p0[4], out3_p0[4];
        dec_quad16_sum_batch<4>(pq0, out0_p0, out1_p0, out2_p0, out3_p0);
        if constexpr (HasZ) {
            if (lane < 32) gate_val = dec_silu_f32(z_elem);
        }
        float pq1[4];
        fwd_decode_vfirst_bf16_compute_store<4>(h_raw, vp1, dst_u32 + 1024, q0, q1, k0, k1, alpha, beta, pq1);
        float out0_p1[4], out1_p1[4], out2_p1[4], out3_p1[4];
        dec_quad16_sum_batch<4>(pq1, out0_p1, out1_p1, out2_p1, out3_p1);
        if (lane < 16) {
            o_elem = sdec_pick_lane_o16(out0_p0, out1_p0, out2_p0, out3_p0, lane);
        } else if (lane < 32) {
            o_elem = sdec_pick_lane_o16(out0_p1, out1_p1, out2_p1, out3_p1, lane - 16);
        }
    } else {
        float out0_p0[4], out1_p0[4], out2_p0[4], out3_p0[4];
        dec_quad16_sum_batch<4>(pq0, out0_p0, out1_p0, out2_p0, out3_p0);
        if constexpr (HasZ) {
            if (lane < 16) gate_val = dec_silu_f32(z_elem);
        }
        if (lane < 16) {
            o_elem = sdec_pick_lane_o16(out0_p0, out1_p0, out2_p0, out3_p0, lane);
        }
    }

    // 4. Fused In-Register RMSNormGated Epilogue (16B/32B LDS, 0 Stage 3 launch!).
    const bool norm_before_gate = (uflags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE) != 0;
    if constexpr (HasZ) {
        if (!norm_before_gate && lane < kRowsPerWave) {
            o_elem *= gate_val;
        }
    }
    const float lane_sq = (lane < kRowsPerWave) ? (o_elem * o_elem) : 0.0F;
    const float wave_sq = (W == 8) ? dec_sum16_lanes(lane_sq, lane) : dec_sum32_lanes(lane_sq, lane);
    if (lane == 0) {
        lds_sq[wave] = wave_sq;
    }
    __syncthreads();

    float total_sq = (lds_sq[0] + lds_sq[1]) + (lds_sq[2] + lds_sq[3]);
    if constexpr (W == 8) {
        total_sq += (lds_sq[4] + lds_sq[5]) + (lds_sq[6] + lds_sq[7]);
    }
    const float rstd = dec_rsqrt_exact(fmaf(total_sq, 1.0F / 128.0F, rms_eps));

    if (lane < kRowsPerWave) {
        float y = (o_elem * rstd) * nw_elem;
        if constexpr (HasZ) {
            if (norm_before_gate) y *= gate_val;
        }
        // Coalesced BF16x2 32-bit store (halves global_store transactions: 16/8 stores vs 32/16!)
        const float y_odd = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(y), 0xB1, 15, 15, true));
        if ((lane & 1) == 0) {
            *((DecGlobalU32*)(out_bf16 + o_base + row_base + lane)) = dec_pack_bf16x2_rne(y, y_odd);
        }
    }
}

#else

template <int VecMode>
__global__ void super_decode_vfirst_bf16_gqa2_kernel(FlashQlaSuperDecodeParams) {}
template <int VecMode>
__global__ void super_decode_vfirst_bf16_1head_kernel(FlashQlaSuperDecodeParams, int*) {}
template <int VecMode>
__global__ void super_decode_vfirst_bf16_gqa2_2pass_kernel(FlashQlaSuperDecodeParams) {}
template <bool SsmBf16>
__global__ void super_decode_vfirst_generic_kernel(FlashQlaSuperDecodeParams) {}
template <int VecMode>
__global__ void super_conv1d_gating_kernel(
    FlashQlaSuperDecodeParams, std::uint16_t*, float*, float*, int) {}
__global__ void super_rmsnorm_gated_epilogue_kernel(
    const std::uint16_t*, const std::uint16_t*, const void*, const void*, std::uint16_t*,
    std::int64_t, std::int64_t, int, int, int, int, float) {}
template <int W, bool HasZ, bool NwIsFp32>
__global__ void super_decode_stage2_fused_bf16_kernel(
    const std::uint16_t*, const std::uint16_t*, const std::uint16_t*, const float*, const float*,
    std::uint16_t*, const std::uint16_t*, const void*, const void*, std::uint16_t*,
    std::int64_t, std::int64_t, std::int64_t, std::int64_t,
    int, int, int, int, int, int, float, float, float) {}

#endif  // defined(__gfx936__) || defined(__gfx938__)

bool sdec_is_gfx938_device() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int> cached[64]{};
    const int v = cached[dev].load(std::memory_order_relaxed);
    if (v != 0) return v == 2;
    hipDeviceProp_t prop{};
    bool is938 = false;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        is938 = (std::strncmp(prop.gcnArchName, "gfx938", 6) == 0);
    }
    cached[dev].store(is938 ? 2 : 1, std::memory_order_relaxed);
    return is938;
}

struct SdecDeviceScratch {
    void* ptr = nullptr;
    std::size_t bytes = 0u;
};

std::mutex g_sdec_scratch_mu;
SdecDeviceScratch g_sdec_scratch[64]{};

std::size_t align_up_256(std::size_t n) {
    return (n + 255u) & ~static_cast<std::size_t>(255u);
}

constexpr std::size_t kSdecAtomicBytes = 4096u;  // 1024 int32 self-resetting LMS counters at scratch[0..4095]

void* acquire_sdec_scratch(std::size_t needed_bytes, hipStream_t stream) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return nullptr;
    std::lock_guard<std::mutex> lk(g_sdec_scratch_mu);
    auto& slot = g_sdec_scratch[dev];
    const std::size_t req_bytes = kSdecAtomicBytes + needed_bytes;
    if (slot.ptr != nullptr && slot.bytes >= req_bytes) {
        return slot.ptr;
    }
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone) {
        return nullptr;
    }
    const std::size_t alloc_bytes = (req_bytes < (4u * 1024u * 1024u))
        ? (4u * 1024u * 1024u)
        : align_up_256(req_bytes);
    void* new_ptr = nullptr;
    if (hipMalloc(&new_ptr, alloc_bytes) != hipSuccess || !new_ptr) {
        return nullptr;
    }
    // Zero the 4 KiB Last-Man-Standing atomic counter header once at allocation time.
    if (hipMemset(new_ptr, 0, kSdecAtomicBytes) != hipSuccess) {
        (void)hipFree(new_ptr);
        return nullptr;
    }
    if (slot.ptr != nullptr) {
        (void)hipDeviceSynchronize();
        (void)hipFree(slot.ptr);
    }
    slot.ptr = new_ptr;
    slot.bytes = alloc_bytes;
    mark_hip_cache_touched();
    return slot.ptr;
}

}  // namespace

void release_super_decode_caches() {
    std::lock_guard<std::mutex> lk(g_sdec_scratch_mu);
    for (int d = 0; d < 64; ++d) {
        if (g_sdec_scratch[d].ptr != nullptr) {
            int cur_dev = 0;
            if (hipGetDevice(&cur_dev) == hipSuccess) {
                if (cur_dev != d) (void)hipSetDevice(d);
                (void)hipDeviceSynchronize();
                (void)hipFree(g_sdec_scratch[d].ptr);
                if (cur_dev != d) (void)hipSetDevice(cur_dev);
            } else {
                (void)hipDeviceSynchronize();
                (void)hipFree(g_sdec_scratch[d].ptr);
            }
            g_sdec_scratch[d].ptr = nullptr;
            g_sdec_scratch[d].bytes = 0u;
        }
    }
}

int launch_super_decode(
    const FlashQlaSuperDecodeParams& eff,
    hipStream_t stream) {
    const int hw_cus = resolve_device_cu_count();
    const bool ssm_bf16 = (eff.flags & FLASH_QLA_SUPER_DECODE_FLAG_SSM_IS_BF16) != 0;
    const int gqa_ratio = eff.num_value_heads / eff.num_query_heads;
    const bool skip_conv = (eff.flags & FLASH_QLA_SUPER_DECODE_FLAG_SKIP_CONV) != 0 ||
                           (eff.conv_state_ptr == nullptr);
    const bool has_norm = (eff.norm_weight_ptr != nullptr);
    const std::int64_t def_v = static_cast<std::int64_t>(eff.num_value_heads) * 128LL;
    const std::int64_t def_ab = static_cast<std::int64_t>(eff.num_value_heads);
    const bool contiguous_out = (eff.out_row_stride_elems == def_v);
    const bool contiguous_ab = (eff.a_row_stride_elems == def_ab) && (eff.b_row_stride_elems == def_ab);

    const bool cs_f32 = (eff.flags & FLASH_QLA_SUPER_DECODE_FLAG_CONV_STATE_IS_FP32) != 0;
    const bool cw_f32 = (eff.flags & FLASH_QLA_SUPER_DECODE_FLAG_CONV_W_IS_FP32) != 0;
    const bool cb_f32 = (eff.flags & FLASH_QLA_SUPER_DECODE_FLAG_CONV_BIAS_IS_FP32) != 0;
    const bool vec4_common = (!skip_conv) && (eff.conv_width == 4) &&
        !cs_f32 && !cw_f32 && (!cb_f32 || eff.conv_bias_ptr == nullptr) &&
        (eff.conv_w_tok_stride_elems == 1) && (eff.conv_w_dim_stride_elems == 4) &&
        ((eff.conv_state_slot_stride_elems & 3LL) == 0LL) &&
        ((eff.q_row_stride_elems & 3LL) == 0LL) &&
        ((eff.k_row_stride_elems & 3LL) == 0LL) &&
        ((eff.v_row_stride_elems & 3LL) == 0LL) &&
        ((reinterpret_cast<std::uintptr_t>(eff.conv_state_ptr) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(eff.conv_weight_ptr) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(eff.conv_bias_ptr) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(eff.q_ptr) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(eff.k_ptr) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(eff.v_ptr) & 7u) == 0u);
    const std::size_t conv_dim_chk = static_cast<std::size_t>(2 * eff.num_query_heads + eff.num_value_heads) * 128u;
    const bool vec4_row = vec4_common &&
        (eff.conv_state_dim_stride_elems == 1) && ((eff.conv_state_tok_stride_elems & 3LL) == 0LL);
    const bool vec4_col = vec4_common &&
        (eff.conv_state_dim_stride_elems == 3) && (eff.conv_state_tok_stride_elems == 1) &&
        ((conv_dim_chk & 255u) == 0u);

    const bool is_938 = sdec_is_gfx938_device();
    const bool can_2stage_fused = ssm_bf16 && has_norm && (!skip_conv);
    // Low-batch single-kernel 1-head-per-CTA path (grid = B * Hv, 512 thr, 1.3 KiB LDS):
    // Launches 2x more CTAs on GQA=2 (32/64/128 vs 16/32/64) and 4x more CTAs on GQA=4 397B
    // in a single kernel launch (0 inter-kernel gap, lock-free self-resetting LMS atomic!).
    const std::int64_t total_q_heads =
        static_cast<std::int64_t>(eff.batch_size) * static_cast<std::int64_t>(eff.num_query_heads);
    const std::int64_t total_v_heads =
        static_cast<std::int64_t>(eff.batch_size) * static_cast<std::int64_t>(eff.num_value_heads);
    const std::int64_t max_1head_v = (gqa_ratio == 2)
        ? (static_cast<std::int64_t>(hw_cus) * 2LL)
        : (static_cast<std::int64_t>(hw_cus) * 4LL);
    const bool can_1head = can_2stage_fused && (vec4_row || vec4_col) &&
        (total_q_heads <= 1024LL) && (total_v_heads <= max_1head_v);
    if (can_1head) {
        void* const scratch_hdr = acquire_sdec_scratch(0u, stream);
        if (scratch_hdr != nullptr) {
            auto* const done_cnt = static_cast<int*>(scratch_hdr);
            const unsigned grid_1h = static_cast<unsigned>(total_v_heads);
            if (vec4_row) {
                hipLaunchKernelGGL(
                    (super_decode_vfirst_bf16_1head_kernel<1>),
                    dim3(grid_1h), dim3(512), 0, stream, eff, done_cnt);
            } else {
                hipLaunchKernelGGL(
                    (super_decode_vfirst_bf16_1head_kernel<2>),
                    dim3(grid_1h), dim3(512), 0, stream, eff, done_cnt);
            }
            return (hipGetLastError() == hipSuccess) ? FLASH_QLA_STATUS_SUCCESS : FLASH_QLA_STATUS_HIP_ERROR;
        }
    }

    // Empirically verified on gfx938 (64 CU) & gfx936 (80 CU):
    // - Mid batch (GQA=2 BF16, B<=16): single-kernel 4-in-1 (1 launch, 0 workspace, 1584 B LDS)
    //   wins on BOTH silicons (gfx938 B=16: 36.8 us; gfx936 B=16: 42.6 us)!
    // - Large batch or general GQA (B>=32 or Hq=16,Hv=64):
    //   * gfx938: 2-Stage Fused (0-barrier 64-thr Stage 1 + Fused Stage 2) hits 109.6 us (1302 GB/s) on (16,32)
    //     and 194.3 us (1450 GB/s = 93.6% STREAM) on (16,64)!
    //   * gfx936: 3-Stage with SV=4 hits 130.1 us (1097 GB/s = 103.6% STREAM) on (16,32) and 237.0 us (1189 GB/s) on (16,64)!
    const bool prefer_single_kernel = ssm_bf16 && (gqa_ratio == 2) && (eff.batch_size <= 16);

    if (!prefer_single_kernel && (has_norm || contiguous_out)) {
        const std::size_t B_sz = static_cast<std::size_t>(eff.batch_size);
        const std::size_t conv_dim = static_cast<std::size_t>(2 * eff.num_query_heads + eff.num_value_heads) * 128u;
        const std::size_t qkv_bytes = skip_conv ? 0u : align_up_256(B_sz * conv_dim * sizeof(std::uint16_t));
        const bool need_stage1 = (!skip_conv) || (!contiguous_ab);
        const std::size_t g_bytes = need_stage1
            ? align_up_256(B_sz * static_cast<std::size_t>(eff.num_value_heads) * sizeof(float))
            : 0u;
        const std::size_t beta_bytes = g_bytes;
        const std::int64_t total_heads_s =
            static_cast<std::int64_t>(eff.batch_size) * static_cast<std::int64_t>(eff.num_value_heads);
        const bool use_2stage_fused = can_2stage_fused && need_stage1 && (is_938 || total_heads_s < 1024LL);
        const std::size_t core_o_bytes = (has_norm && !use_2stage_fused)
            ? align_up_256(B_sz * static_cast<std::size_t>(eff.num_value_heads) * 128u * sizeof(std::uint16_t))
            : 0u;
        const std::size_t total_scratch = qkv_bytes + g_bytes + beta_bytes + core_o_bytes;

        void* const scratch = (total_scratch == 0u)
            ? reinterpret_cast<void*>(1)
            : acquire_sdec_scratch(total_scratch, stream);
        if (scratch != nullptr) {
            auto* base_u8 = (total_scratch == 0u)
                ? static_cast<std::uint8_t*>(scratch)
                : (static_cast<std::uint8_t*>(scratch) + kSdecAtomicBytes);
            auto* const scratch_qkv = reinterpret_cast<std::uint16_t*>(base_u8);
            auto* const scratch_g = reinterpret_cast<float*>(base_u8 + qkv_bytes);
            auto* const scratch_beta = reinterpret_cast<float*>(base_u8 + qkv_bytes + g_bytes);
            auto* const scratch_core_o = reinterpret_cast<std::uint16_t*>(base_u8 + qkv_bytes + g_bytes + beta_bytes);

            bool stage1_fused_l2 = false;
            if (need_stage1) {
                if (vec4_row) {
                    const int num_ch_blocks = static_cast<int>((conv_dim + 255u) / 256u);
                    const unsigned s1_grid = static_cast<unsigned>(eff.batch_size * num_ch_blocks);
                    hipLaunchKernelGGL(
                        (super_conv1d_gating_kernel<1>),
                        dim3(s1_grid), dim3(64), 0, stream,
                        eff, scratch_qkv, scratch_g, scratch_beta, num_ch_blocks);
                    stage1_fused_l2 = true;
                } else if (vec4_col) {
                    const int num_ch_blocks = static_cast<int>((conv_dim + 255u) / 256u);
                    const unsigned s1_grid = static_cast<unsigned>(eff.batch_size * num_ch_blocks);
                    hipLaunchKernelGGL(
                        (super_conv1d_gating_kernel<2>),
                        dim3(s1_grid), dim3(64), 0, stream,
                        eff, scratch_qkv, scratch_g, scratch_beta, num_ch_blocks);
                    stage1_fused_l2 = true;
                } else {
                    const int num_ch_blocks = skip_conv ? 1 : static_cast<int>((conv_dim + 63u) / 64u);
                    const unsigned s1_grid = static_cast<unsigned>(eff.batch_size * num_ch_blocks);
                    hipLaunchKernelGGL(
                        (super_conv1d_gating_kernel<0>),
                        dim3(s1_grid), dim3(64), 0, stream,
                        eff, scratch_qkv, scratch_g, scratch_beta, num_ch_blocks);
                }
                if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
            }

            if (use_2stage_fused) {
                const std::int64_t q_dim = static_cast<std::int64_t>(eff.num_query_heads) * 128LL;
                const std::uint16_t* const s2_q = scratch_qkv;
                const std::uint16_t* const s2_k = scratch_qkv + q_dim;
                const std::uint16_t* const s2_v = scratch_qkv + 2 * q_dim;
                const std::int64_t total_heads =
                    static_cast<std::int64_t>(eff.batch_size) * static_cast<std::int64_t>(eff.num_value_heads);
                const unsigned s2_grid = static_cast<unsigned>(total_heads);
                const bool use_w8 = (total_heads <= static_cast<std::int64_t>(hw_cus) * 2LL);
                const bool has_z = (eff.z_ptr != nullptr);
                const bool nw_f32 = (eff.flags & FLASH_QLA_SUPER_DECODE_FLAG_NORM_W_IS_FP32) != 0;
                const bool want_l2 = (eff.flags & FLASH_QLA_SUPER_DECODE_FLAG_USE_QK_L2NORM) != 0;
                const int do_l2 = (want_l2 && !stage1_fused_l2) ? 1 : 0;

#define LAUNCH_S2_FUSED(W_VAL, HZ, NWF) \
    hipLaunchKernelGGL( \
        (super_decode_stage2_fused_bf16_kernel<W_VAL, HZ, NWF>), \
        dim3(s2_grid), dim3((W_VAL) * 64), 0, stream, \
        s2_q, s2_k, s2_v, scratch_g, scratch_beta, \
        static_cast<std::uint16_t*>(eff.ssm_state_ptr), \
        static_cast<const std::uint16_t*>(eff.z_ptr), \
        eff.norm_weight_ptr, eff.cache_indices_ptr, \
        static_cast<std::uint16_t*>(eff.out_ptr), \
        static_cast<std::int64_t>(conv_dim), eff.ssm_slot_stride_elems, \
        eff.z_row_stride_elems, eff.out_row_stride_elems, \
        eff.batch_size, eff.num_value_heads, gqa_ratio, eff.num_state_slots, \
        eff.flags, do_l2, eff.scale, eff.l2norm_eps, eff.rms_eps)

                if (use_w8) {
                    if (has_z) {
                        if (nw_f32) { LAUNCH_S2_FUSED(8, true, true); }
                        else        { LAUNCH_S2_FUSED(8, true, false); }
                    } else {
                        if (nw_f32) { LAUNCH_S2_FUSED(8, false, true); }
                        else        { LAUNCH_S2_FUSED(8, false, false); }
                    }
                } else {
                    if (has_z) {
                        if (nw_f32) { LAUNCH_S2_FUSED(4, true, true); }
                        else        { LAUNCH_S2_FUSED(4, true, false); }
                    } else {
                        if (nw_f32) { LAUNCH_S2_FUSED(4, false, true); }
                        else        { LAUNCH_S2_FUSED(4, false, false); }
                    }
                }
#undef LAUNCH_S2_FUSED
                return (hipGetLastError() == hipSuccess) ? FLASH_QLA_STATUS_SUCCESS : FLASH_QLA_STATUS_HIP_ERROR;
            }

            FlashQlaDecodePagedParams dp;
            flash_qla_decode_paged_params_init(&dp);
            if (!skip_conv) {
                const std::int64_t q_dim = static_cast<std::int64_t>(eff.num_query_heads) * 128LL;
                dp.base.base.q_ptr = scratch_qkv;
                dp.base.base.k_ptr = scratch_qkv + q_dim;
                dp.base.base.v_ptr = scratch_qkv + 2 * q_dim;
                dp.q_row_stride_elems = static_cast<std::int64_t>(conv_dim);
                dp.k_row_stride_elems = static_cast<std::int64_t>(conv_dim);
                dp.v_row_stride_elems = static_cast<std::int64_t>(conv_dim);
            } else {
                dp.base.base.q_ptr = eff.q_ptr;
                dp.base.base.k_ptr = eff.k_ptr;
                dp.base.base.v_ptr = eff.v_ptr;
                dp.q_row_stride_elems = eff.q_row_stride_elems;
                dp.k_row_stride_elems = eff.k_row_stride_elems;
                dp.v_row_stride_elems = eff.v_row_stride_elems;
            }
            if (need_stage1) {
                dp.base.base.raw_g_ptr = scratch_g;
                dp.base.base.beta_ptr = scratch_beta;
                dp.fuse_gating = 0;
            } else {
                dp.fuse_gating = 1;
                dp.gating_ab_is_fp32 = ((eff.flags & FLASH_QLA_SUPER_DECODE_FLAG_AB_IS_FP32) != 0) ? 1 : 0;
                dp.dt_bias_is_bf16 = ((eff.flags & FLASH_QLA_SUPER_DECODE_FLAG_DT_BIAS_IS_FP32) == 0) ? 1 : 0;
                dp.a_ptr = eff.a_ptr;
                dp.b_ptr = eff.b_ptr;
                dp.a_log_ptr = eff.a_log_ptr;
                dp.dt_bias_ptr = eff.dt_bias_ptr;
            }
            dp.base.base.state_ptr = static_cast<const float*>(eff.ssm_state_ptr);
            dp.base.base.new_state_ptr = static_cast<float*>(eff.ssm_state_ptr);
            dp.base.base.o_ptr = has_norm ? static_cast<void*>(scratch_core_o) : eff.out_ptr;
            dp.base.base.batch_size = eff.batch_size;
            dp.base.base.num_query_heads = eff.num_query_heads;
            dp.base.base.num_value_heads = eff.num_value_heads;
            dp.base.base.state_v_first = 1;
            dp.base.base.scale = eff.scale;
            dp.base.base.num_xcds = eff.num_xcds;
            const bool want_l2 = (eff.flags & FLASH_QLA_SUPER_DECODE_FLAG_USE_QK_L2NORM) != 0;
            dp.base.use_qk_l2norm = (want_l2 && !stage1_fused_l2) ? 1 : 0;
            dp.base.l2norm_eps = eff.l2norm_eps;
            dp.state_indices_ptr = eff.cache_indices_ptr;
            dp.state_indices_is_i32 = ((eff.flags & FLASH_QLA_SUPER_DECODE_FLAG_IDX_IS_I32) != 0) ? 1 : 0;
            dp.state_is_bf16 = ssm_bf16 ? 1 : 0;
            dp.state_slot_stride_elems = eff.ssm_slot_stride_elems;
            dp.num_state_slots = eff.num_state_slots;

            const int st_dec = launch_decode_paged(dp, eff.scale, stream);
            if (st_dec != FLASH_QLA_STATUS_SUCCESS) return st_dec;

            if (has_norm) {
                const unsigned s3_grid = static_cast<unsigned>((eff.batch_size * eff.num_value_heads + 3) / 4);
                hipLaunchKernelGGL(
                    super_rmsnorm_gated_epilogue_kernel,
                    dim3(s3_grid), dim3(64), 0, stream,
                    scratch_core_o,
                    static_cast<const std::uint16_t*>(eff.z_ptr),
                    eff.norm_weight_ptr,
                    eff.cache_indices_ptr,
                    static_cast<std::uint16_t*>(eff.out_ptr),
                    eff.z_row_stride_elems,
                    eff.out_row_stride_elems,
                    eff.batch_size,
                    eff.num_value_heads,
                    eff.num_state_slots,
                    eff.flags,
                    eff.rms_eps);
                if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
            }
            return FLASH_QLA_STATUS_SUCCESS;
        }
    }

    const unsigned grid = static_cast<unsigned>(
        static_cast<std::int64_t>(eff.batch_size) * static_cast<std::int64_t>(eff.num_query_heads));
    if (ssm_bf16 && gqa_ratio == 2) {
        if (static_cast<int>(grid) <= hw_cus) {
            if (vec4_row) {
                hipLaunchKernelGGL(
                    (super_decode_vfirst_bf16_gqa2_kernel<1>),
                    dim3(grid), dim3(1024), 0, stream, eff);
            } else if (vec4_col) {
                hipLaunchKernelGGL(
                    (super_decode_vfirst_bf16_gqa2_kernel<2>),
                    dim3(grid), dim3(1024), 0, stream, eff);
            } else {
                hipLaunchKernelGGL(
                    (super_decode_vfirst_bf16_gqa2_kernel<0>),
                    dim3(grid), dim3(1024), 0, stream, eff);
            }
        } else {
            if (vec4_row) {
                hipLaunchKernelGGL(
                    (super_decode_vfirst_bf16_gqa2_2pass_kernel<1>),
                    dim3(grid), dim3(512), 0, stream, eff);
            } else if (vec4_col) {
                hipLaunchKernelGGL(
                    (super_decode_vfirst_bf16_gqa2_2pass_kernel<2>),
                    dim3(grid), dim3(512), 0, stream, eff);
            } else {
                hipLaunchKernelGGL(
                    (super_decode_vfirst_bf16_gqa2_2pass_kernel<0>),
                    dim3(grid), dim3(512), 0, stream, eff);
            }
        }
    } else if (ssm_bf16) {
        hipLaunchKernelGGL(
            (super_decode_vfirst_generic_kernel<true>),
            dim3(grid), dim3(256), 0, stream, eff);
    } else {
        hipLaunchKernelGGL(
            (super_decode_vfirst_generic_kernel<false>),
            dim3(grid), dim3(256), 0, stream, eff);
    }
    return (hipGetLastError() == hipSuccess) ? FLASH_QLA_STATUS_SUCCESS : FLASH_QLA_STATUS_HIP_ERROR;
}

}  // namespace flashqla::gfx938::decode
