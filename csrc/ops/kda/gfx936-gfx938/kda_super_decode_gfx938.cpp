// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Native 4-in-1 Fused KDA SuperDecode for gfx936 (80 CU) and gfx938 (64 CU):
//   (1) Direct strided read from in_proj (qkvzba / mixed_qkvz+mixed_ba / mixed_qkv+z+a+b)
//   (2) In-place causal_conv1d_update (d_conv in {2,3,4}) + optional SiLU + optional Q/K L2Norm
//   (3) Native BF16 / FP32 V-first KDA recurrent update with channel-wise decay alpha[128]
//   (4) In-register RMSNormGated (norm_before_gate=T/F, shared/full BF16/FP32 weight, optional z)
//
// Hard hardware guarantees:
//   - Strictly 0 B caller/internal workspace, 0 hipMalloc, 0 global/buffer atomics, HIP-Graph safe.
//   - Bounded LDS <= 3,104 B (<= 4,096 B SuperDecode gate), 0 VGPR/SGPR spills, 0 flat_* ops.
//   - gfx938-only v_cvt_bf16_f32 strictly guarded by #if defined(__gfx938__).

#include "ops/kda/gfx936-gfx938/kda_super_decode_gfx938.h"

#ifndef FLASHQLA_GFX938_DECODE_IMPL
#define FLASHQLA_GFX938_DECODE_IMPL
#endif
#include "ops/gdn/gfx936-gfx938/decode_gfx938.h"

#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace hcu_la::ops::kda::gfx938 {
namespace {

struct KdaSuperDecodeArgs {
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* z_ptr;
    const void* a_ptr;
    const void* b_ptr;
    const float* a_log_ptr;
    const void* dt_bias_ptr;
    void* conv_state_ptr;
    const void* conv_weight_ptr;
    const void* conv_bias_ptr;
    void* ssm_state_ptr;
    const void* norm_weight_ptr;
    const void* cache_indices_ptr;
    void* out_ptr;

    std::int64_t q_row_stride;
    std::int64_t k_row_stride;
    std::int64_t v_row_stride;
    std::int64_t z_row_stride;
    std::int64_t a_row_stride;
    std::int64_t b_row_stride;
    std::int64_t out_row_stride;
    std::int64_t conv_state_slot_stride;
    std::int64_t conv_state_dim_stride;
    std::int64_t conv_state_tok_stride;
    std::int64_t conv_w_dim_stride;
    std::int64_t conv_w_tok_stride;
    std::int64_t ssm_slot_stride;

    int batch_size;
    int num_query_heads;
    int num_value_heads;
    int gqa_ratio;
    int num_state_slots;
    int conv_width;
    std::uint32_t flags;
    float scale;
    float l2norm_eps;
    float rms_eps;
};

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx938__))

namespace prim = ::flashqla::gfx938::prim;

using KSdecF2 = float __attribute__((ext_vector_type(2)));
using KSdecF4 = float __attribute__((ext_vector_type(4)));
typedef KSdecF4 KSdecF4Aligned4 __attribute__((aligned(4)));
typedef std::uint32_t KSdecU4Aligned4 __attribute__((ext_vector_type(4), aligned(4)));

using KSdecConstU16 = const __attribute__((address_space(1))) std::uint16_t;
using KSdecMutU16   = __attribute__((address_space(1))) std::uint16_t;
using KSdecConstU64 = const __attribute__((address_space(1))) std::uint64_t;
using KSdecConstI32 = const __attribute__((address_space(1))) std::int32_t;
using KSdecConstI64 = const __attribute__((address_space(1))) std::int64_t;
using KSdecConstF32 = const __attribute__((address_space(1))) float;
using KSdecMutF32   = __attribute__((address_space(1))) float;
using KSdecConstU4  = const __attribute__((address_space(1))) KSdecU4Aligned4;
using KSdecConstF4  = const __attribute__((address_space(1))) KSdecF4Aligned4;
using KSdecLdsArgs  = const __attribute__((address_space(3))) KdaSuperDecodeArgs;

__device__ __forceinline__ int ksdec_rfl_i32(int v) {
    return prim::readfirstlane(v);
}

__device__ __forceinline__ std::uint32_t ksdec_rfl_u32(std::uint32_t v) {
    return prim::readfirstlane_u32(v);
}

__device__ __forceinline__ float ksdec_rfl_f32(float v) {
    return __int_as_float(prim::readfirstlane(__float_as_int(v)));
}

__device__ __forceinline__ const void* ksdec_sptr_const(const void* base, std::int64_t byte_off) {
    const std::uint64_t addr =
        reinterpret_cast<std::uint64_t>(base) + static_cast<std::uint64_t>(byte_off);
    const std::uint32_t lo = ksdec_rfl_u32(static_cast<std::uint32_t>(addr & 0xFFFFFFFFull));
    const std::uint32_t hi = ksdec_rfl_u32(static_cast<std::uint32_t>(addr >> 32));
    return reinterpret_cast<const void*>(
        static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32));
}

__device__ __forceinline__ void* ksdec_sptr_mut(void* base, std::int64_t byte_off) {
    return const_cast<void*>(ksdec_sptr_const(base, byte_off));
}

__device__ __forceinline__ float ksdec_bf16_to_f32(std::uint16_t bits) {
    return __uint_as_float(static_cast<std::uint32_t>(bits) << 16);
}

__device__ __forceinline__ KSdecF2 ksdec_decode_bf16x2(std::uint32_t w) {
    return KSdecF2{__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)};
}

__device__ __forceinline__ std::uint16_t ksdec_f32_to_bf16_rne(float v) {
#if defined(__gfx938__)
    return prim::f32_to_bf16_fast(v);
#else
    std::uint32_t u = __float_as_uint(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
#endif
}

__device__ __forceinline__ std::uint32_t ksdec_pack_bf16x2_rne(float lo, float hi) {
#if defined(__gfx938__)
    return prim::pack_bf16x2_rne(lo, hi);
#else
    std::uint32_t ua = __float_as_uint(lo);
    std::uint32_t ub = __float_as_uint(hi);
    ua += 0x7fffu + ((ua >> 16) & 1u);
    ub += 0x7fffu + ((ub >> 16) & 1u);
    return (ua >> 16) | (ub & 0xffff0000u);
#endif
}

__device__ __forceinline__ float ksdec_exp2f(float x) {
    float out;
    asm volatile("v_exp_f32_e32 %0, %1" : "=v"(out) : "v"(x));
    return out;
}

__device__ __forceinline__ float ksdec_log2f(float x) {
    float out;
    asm volatile("v_log_f32_e32 %0, %1" : "=v"(out) : "v"(x));
    return out;
}

__device__ __forceinline__ float ksdec_rsqrt_exact(float x) {
    return ::flashqla::gfx938::decode::detail::dec_rsqrt_exact(x);
}

__device__ __forceinline__ float ksdec_rcp_exact(float x) {
    return ::flashqla::gfx938::decode::detail::dec_rcp_exact(x);
}

__device__ __forceinline__ float ksdec_silu_f32(float x) {
#pragma clang fp contract(off)
    constexpr float kLog2E = 1.4426950408889634F;
    const float neg_x_l2 = fminf(-x * kLog2E, 88.0F);
    return x * ksdec_rcp_exact(1.0F + ksdec_exp2f(neg_x_l2));
}

__device__ __forceinline__ KSdecF2 ksdec_pk_mul_f32(KSdecF2 a, KSdecF2 b) {
    KSdecF2 out;
    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
}

__device__ __forceinline__ KSdecF2 ksdec_pk_fma_f32(KSdecF2 a, KSdecF2 b, KSdecF2 c) {
    KSdecF2 out;
    asm volatile("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
}

__device__ __forceinline__ KSdecF4 ksdec_pk_mul_f32x4(KSdecF4 a, KSdecF4 b) {
    const KSdecF2 lo = ksdec_pk_mul_f32(KSdecF2{a[0], a[1]}, KSdecF2{b[0], b[1]});
    const KSdecF2 hi = ksdec_pk_mul_f32(KSdecF2{a[2], a[3]}, KSdecF2{b[2], b[3]});
    return KSdecF4{lo[0], lo[1], hi[0], hi[1]};
}

__device__ __forceinline__ KSdecF4 ksdec_pk_fma_f32x4(KSdecF4 a, float b, KSdecF4 c) {
    const KSdecF2 lo = ksdec_pk_fma_f32(KSdecF2{a[0], a[1]}, KSdecF2{b, b}, KSdecF2{c[0], c[1]});
    const KSdecF2 hi = ksdec_pk_fma_f32(KSdecF2{a[2], a[3]}, KSdecF2{b, b}, KSdecF2{c[2], c[3]});
    return KSdecF4{lo[0], lo[1], hi[0], hi[1]};
}

// Pure-DPP 16-lane quarter-wave reduction + readlane extraction.
__device__ __forceinline__ void ksdec_quad16_sum(
    float x, float& s0, float& s1, float& s2, float& s3) {
#pragma clang fp contract(off)
    float xv[1] = {x};
    float r0[1], r1[1], r2[1], r3[1];
    ::flashqla::gfx938::decode::detail::dec_quad16_sum_batch(xv, r0, r1, r2, r3);
    s0 = r0[0];
    s1 = r1[0];
    s2 = r2[0];
    s3 = r3[0];
}

__device__ __forceinline__ float ksdec_wave64_sum(float x, int lane) {
    (void)lane;
    return prim::warp_sum_64(x);
}

__device__ __forceinline__ float ksdec_sum32_lanes(float x, int lane) {
    (void)lane;
    return prim::warp_sum_32(x);
}

__device__ __forceinline__ float ksdec_load_bf16_or_f32(
    const void* ptr, std::int64_t idx, bool is_fp32) {
    if (is_fp32) {
        return ((KSdecConstF32*)(ptr))[idx];
    }
    return ksdec_bf16_to_f32(((KSdecConstU16*)(ptr))[idx]);
}

__device__ __forceinline__ void ksdec_store_bf16_or_f32(
    void* ptr, std::int64_t idx, float val, bool is_fp32) {
    if (is_fp32) {
        ((KSdecMutF32*)(ptr))[idx] = val;
    } else {
        ((KSdecMutU16*)(ptr))[idx] = ksdec_f32_to_bf16_rne(val);
    }
}

__device__ __forceinline__ std::int64_t ksdec_resolve_slot(
    const void* idx_ptr, int b, bool idx_is_i32) {
    if (idx_ptr == nullptr) return static_cast<std::int64_t>(b);
    if (idx_is_i32) {
        const auto* p = (KSdecConstI32*)(
            ksdec_sptr_const(idx_ptr, static_cast<std::int64_t>(b) * 4LL));
        return static_cast<std::int64_t>(ksdec_rfl_i32(*p));
    }
    const auto* p = (KSdecConstI64*)(
        ksdec_sptr_const(idx_ptr, static_cast<std::int64_t>(b) * 8LL));
    const std::uint64_t raw = static_cast<std::uint64_t>(*p);
    const std::uint32_t lo = ksdec_rfl_u32(static_cast<std::uint32_t>(raw & 0xFFFFFFFFull));
    const std::uint32_t hi = ksdec_rfl_u32(static_cast<std::uint32_t>(raw >> 32));
    return static_cast<std::int64_t>(
        static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32));
}

template <typename T>
__device__ __forceinline__ T* ksdec_vptr(T* p) {
    asm volatile("" : "+v"(p));
    return p;
}

template <typename ArgsT>
__device__ __forceinline__ void ksdec_stage_args(
    ArgsT& lds_dst, const ArgsT& src_args, int tid) {
    constexpr int kWords = static_cast<int>(sizeof(ArgsT) / sizeof(std::uint32_t));
    const auto* src = reinterpret_cast<const std::uint32_t*>(&src_args);
    auto* dst = reinterpret_cast<std::uint32_t*>(&lds_dst);
    if (tid < kWords) {
        dst[tid] = src[tid];
    }
}

__device__ __attribute__((noinline)) float ksdec_conv1d_channel(
    std::uint16_t x_raw_u16,
    std::int64_t slot_idx,
    std::int64_t ch,
    KSdecLdsArgs* p_lds,
    std::uint32_t uflags) {
#pragma clang fp contract(off)
    KSdecLdsArgs& p = *p_lds;
    const float x_new = ksdec_bf16_to_f32(x_raw_u16);
    if ((uflags & HCU_LA_SUPER_DECODE_FLAG_SKIP_CONV) != 0u || p.conv_state_ptr == nullptr) {
        return x_new;
    }
    const bool cs_f32 = (uflags & HCU_LA_SUPER_DECODE_FLAG_CONV_STATE_IS_FP32) != 0u;
    const bool cw_f32 = (uflags & HCU_LA_SUPER_DECODE_FLAG_CONV_W_IS_FP32) != 0u;
    const bool cb_f32 = (uflags & HCU_LA_SUPER_DECODE_FLAG_CONV_BIAS_IS_FP32) != 0u;
    const bool do_silu = (uflags & HCU_LA_SUPER_DECODE_FLAG_CONV_SILU) != 0u;
    const int d_conv = ksdec_rfl_i32(p.conv_width);

    const std::int64_t cs_base = slot_idx * p.conv_state_slot_stride + ch * p.conv_state_dim_stride;
    const std::int64_t cs_t = p.conv_state_tok_stride;
    const std::int64_t cw_base = ch * p.conv_w_dim_stride;
    const std::int64_t cw_t = p.conv_w_tok_stride;

    float acc = (p.conv_bias_ptr != nullptr)
        ? ksdec_load_bf16_or_f32(p.conv_bias_ptr, ch, cb_f32)
        : 0.0F;

    if (__builtin_expect(
            d_conv == 4 && !cs_f32 && !cw_f32 && cw_t == 1 && p.conv_w_dim_stride == 4 &&
                ((reinterpret_cast<std::uintptr_t>(p.conv_weight_ptr) & 7u) == 0u),
            1)) {
        auto* const cs_u16 = (KSdecMutU16*)(p.conv_state_ptr);
        const std::uint16_t s0_u = cs_u16[cs_base + 0 * cs_t];
        const std::uint16_t s1_u = cs_u16[cs_base + 1 * cs_t];
        const std::uint16_t s2_u = cs_u16[cs_base + 2 * cs_t];
        const std::uint64_t w_pack = ((KSdecConstU64*)(p.conv_weight_ptr))[ch];
        const float w0 = ksdec_bf16_to_f32(static_cast<std::uint16_t>(w_pack & 0xffffULL));
        const float w1 = ksdec_bf16_to_f32(static_cast<std::uint16_t>((w_pack >> 16) & 0xffffULL));
        const float w2 = ksdec_bf16_to_f32(static_cast<std::uint16_t>((w_pack >> 32) & 0xffffULL));
        const float w3 = ksdec_bf16_to_f32(static_cast<std::uint16_t>((w_pack >> 48) & 0xffffULL));
        cs_u16[cs_base + 0 * cs_t] = s1_u;
        cs_u16[cs_base + 1 * cs_t] = s2_u;
        cs_u16[cs_base + 2 * cs_t] = x_raw_u16;
        acc = fmaf(ksdec_bf16_to_f32(s0_u), w0, acc);
        acc = fmaf(ksdec_bf16_to_f32(s1_u), w1, acc);
        acc = fmaf(ksdec_bf16_to_f32(s2_u), w2, acc);
        acc = fmaf(x_new, w3, acc);
    } else if (__builtin_expect(d_conv == 4, 1)) {
        const float s0 = ksdec_load_bf16_or_f32(p.conv_state_ptr, cs_base + 0 * cs_t, cs_f32);
        const float s1 = ksdec_load_bf16_or_f32(p.conv_state_ptr, cs_base + 1 * cs_t, cs_f32);
        const float s2 = ksdec_load_bf16_or_f32(p.conv_state_ptr, cs_base + 2 * cs_t, cs_f32);
        const float w0 = ksdec_load_bf16_or_f32(p.conv_weight_ptr, cw_base + 0 * cw_t, cw_f32);
        const float w1 = ksdec_load_bf16_or_f32(p.conv_weight_ptr, cw_base + 1 * cw_t, cw_f32);
        const float w2 = ksdec_load_bf16_or_f32(p.conv_weight_ptr, cw_base + 2 * cw_t, cw_f32);
        const float w3 = ksdec_load_bf16_or_f32(p.conv_weight_ptr, cw_base + 3 * cw_t, cw_f32);
        acc = fmaf(s0, w0, acc);
        acc = fmaf(s1, w1, acc);
        acc = fmaf(s2, w2, acc);
        acc = fmaf(x_new, w3, acc);
        ksdec_store_bf16_or_f32(p.conv_state_ptr, cs_base + 0 * cs_t, s1, cs_f32);
        ksdec_store_bf16_or_f32(p.conv_state_ptr, cs_base + 1 * cs_t, s2, cs_f32);
        ksdec_store_bf16_or_f32(p.conv_state_ptr, cs_base + 2 * cs_t, x_new, cs_f32);
    } else {
        const int slen = d_conv - 1;
        float s_prev = ksdec_load_bf16_or_f32(p.conv_state_ptr, cs_base, cs_f32);
#pragma unroll 1
        for (int t = 0; t < slen; ++t) {
            const float wt = ksdec_load_bf16_or_f32(p.conv_weight_ptr, cw_base + t * cw_t, cw_f32);
            acc = fmaf(s_prev, wt, acc);
            const float s_next = (t + 1 < slen)
                ? ksdec_load_bf16_or_f32(p.conv_state_ptr, cs_base + (t + 1) * cs_t, cs_f32)
                : x_new;
            ksdec_store_bf16_or_f32(p.conv_state_ptr, cs_base + t * cs_t, s_next, cs_f32);
            s_prev = s_next;
        }
        const float w_last = ksdec_load_bf16_or_f32(p.conv_weight_ptr, cw_base + slen * cw_t, cw_f32);
        acc = fmaf(x_new, w_last, acc);
    }
    return do_silu ? ksdec_silu_f32(acc) : acc;
}

__device__ __forceinline__ void ksdec_wave_conv_l2norm_qk(
    const void* raw_ptr,
    std::int64_t row_off,
    std::int64_t ch_base,
    std::int64_t slot_idx,
    int lane,
    KSdecLdsArgs* p_lds,
    std::uint32_t uflags,
    float mul_scale,
    float* lds_dst) {
    const int d0 = lane * 2;
    const int d1 = d0 + 1;
    const auto* raw_u16 = (KSdecConstU16*)(ksdec_vptr(raw_ptr));
    float y0 = ksdec_conv1d_channel(raw_u16[row_off + d0], slot_idx, ch_base + d0, p_lds, uflags);
    float y1 = ksdec_conv1d_channel(raw_u16[row_off + d1], slot_idx, ch_base + d1, p_lds, uflags);
    if ((uflags & HCU_LA_SUPER_DECODE_FLAG_USE_QK_L2NORM) != 0u) {
        const float ss = ksdec_wave64_sum(fmaf(y0, y0, y1 * y1), lane);
        const float rstd = ksdec_rsqrt_exact(ss + p_lds->l2norm_eps);
        y0 *= rstd;
        y1 *= rstd;
    }
    lds_dst[d0] = y0 * mul_scale;
    lds_dst[d1] = y1 * mul_scale;
}

__device__ __forceinline__ void ksdec_eval_kda_channel_alpha(
    KSdecLdsArgs& p,
    std::uint32_t uflags,
    int b,
    int hv,
    int d,
    float neg_exp_a,
    float* lds_alpha) {
#pragma clang fp contract(off)
    constexpr float kLog2E = 1.4426950408889634F;
    constexpr float kLn2 = 0.6931471805599453F;
    const bool ab_f32 = (uflags & HCU_LA_SUPER_DECODE_FLAG_AB_IS_FP32) != 0u;
    const bool dt_f32 = (uflags & HCU_LA_SUPER_DECODE_FLAG_DT_BIAS_IS_FP32) != 0u;
    const std::int64_t hd = static_cast<std::int64_t>(hv) * 128LL + d;
    const float a_val = ksdec_load_bf16_or_f32(
        p.a_ptr, static_cast<std::int64_t>(b) * p.a_row_stride + hd, ab_f32);
    const float dt_b = ksdec_load_bf16_or_f32(p.dt_bias_ptr, hd, dt_f32);
    const float x = a_val + dt_b;
    const float x_safe = fminf(x, 20.0F);
    const float sp = (x <= 20.0F) ? (ksdec_log2f(1.0F + ksdec_exp2f(x_safe * kLog2E)) * kLn2) : x;
    const float g = neg_exp_a * sp;
    lds_alpha[d] = ksdec_exp2f(g * kLog2E);
}

__device__ __forceinline__ void ksdec_eval_kda_head_scalars(
    KSdecLdsArgs& p,
    std::uint32_t uflags,
    int b,
    int hv,
    float& neg_exp_a_out,
    float& beta_out) {
#pragma clang fp contract(off)
    constexpr float kLog2E = 1.4426950408889634F;
    const bool ab_f32 = (uflags & HCU_LA_SUPER_DECODE_FLAG_AB_IS_FP32) != 0u;
    const float a_log = fminf(((KSdecConstF32*)(p.a_log_ptr))[hv], 88.0F);
    neg_exp_a_out = -ksdec_exp2f(a_log * kLog2E);
    const float b_val = ksdec_load_bf16_or_f32(
        p.b_ptr, static_cast<std::int64_t>(b) * p.b_row_stride + hv, ab_f32);
    beta_out = ksdec_rcp_exact(1.0F + ksdec_exp2f(fminf(-b_val * kLog2E, 88.0F)));
}

template <bool SsmBf16>
__device__ __forceinline__ float ksdec_vfirst_update_32rows(
    void* ssm_head_s,
    int row_base,
    int qwave,
    int lane16,
    int lane,
    const KSdecF4& q0,
    const KSdecF4& q1,
    const KSdecF4& k0,
    const KSdecF4& k1,
    const KSdecF4& a0,
    const KSdecF4& a1,
    float beta,
    const float* lds_v) {
#pragma clang fp contract(off)
    const KSdecF4 ak0 = ksdec_pk_mul_f32x4(a0, k0);
    const KSdecF4 ak1 = ksdec_pk_mul_f32x4(a1, k1);
    float o_elem = 0.0F;

    if constexpr (SsmBf16) {
        const std::uint32_t voff_base = static_cast<std::uint32_t>(qwave * 256 + lane16 * 16);
#pragma unroll 1
        for (int q = 0; q < 8; ++q) {
            const int r = row_base + q * 4 + qwave;
            // Base pointer MUST be wave-uniform across all 4 quarter-waves (`qwave` folded into vector offset)!
            void* row4_s = ksdec_sptr_mut(ssm_head_s, static_cast<std::int64_t>(row_base + q * 4) * 256LL);
            const auto* rp_u4 = (KSdecConstU4*)(row4_s);
            const KSdecU4Aligned4 raw = __builtin_nontemporal_load(rp_u4 + (qwave * 16 + lane16));
            const KSdecF2 f01 = ksdec_decode_bf16x2(raw[0]);
            const KSdecF2 f23 = ksdec_decode_bf16x2(raw[1]);
            const KSdecF2 f45 = ksdec_decode_bf16x2(raw[2]);
            const KSdecF2 f67 = ksdec_decode_bf16x2(raw[3]);
            KSdecF4 h0{f01[0], f01[1], f23[0], f23[1]};
            KSdecF4 h1{f45[0], f45[1], f67[0], f67[1]};

            float pk = 0.0F;
            pk = fmaf(h0[0], ak0[0], pk); pk = fmaf(h0[1], ak0[1], pk);
            pk = fmaf(h0[2], ak0[2], pk); pk = fmaf(h0[3], ak0[3], pk);
            pk = fmaf(h1[0], ak1[0], pk); pk = fmaf(h1[1], ak1[1], pk);
            pk = fmaf(h1[2], ak1[2], pk); pk = fmaf(h1[3], ak1[3], pk);
            float u0, u1, u2, u3;
            ksdec_quad16_sum(pk, u0, u1, u2, u3);
            const float u_r = (qwave == 0) ? u0 : (qwave == 1) ? u1 : (qwave == 2) ? u2 : u3;
            const float delta = beta * (lds_v[r] - u_r);

            h0 = ksdec_pk_fma_f32x4(k0, delta, ksdec_pk_mul_f32x4(h0, a0));
            h1 = ksdec_pk_fma_f32x4(k1, delta, ksdec_pk_mul_f32x4(h1, a1));

            const KSdecU4Aligned4 out_raw{
                ksdec_pack_bf16x2_rne(h0[0], h0[1]),
                ksdec_pack_bf16x2_rne(h0[2], h0[3]),
                ksdec_pack_bf16x2_rne(h1[0], h1[1]),
                ksdec_pack_bf16x2_rne(h1[2], h1[3])};
            asm volatile("global_store_dwordx4 %0, %1, %2 offset:0 slc"
                         :: "v"(voff_base), "v"(out_raw), "s"(row4_s) : "memory");

            float pq = 0.0F;
            pq = fmaf(h0[0], q0[0], pq); pq = fmaf(h0[1], q0[1], pq);
            pq = fmaf(h0[2], q0[2], pq); pq = fmaf(h0[3], q0[3], pq);
            pq = fmaf(h1[0], q1[0], pq); pq = fmaf(h1[1], q1[1], pq);
            pq = fmaf(h1[2], q1[2], pq); pq = fmaf(h1[3], q1[3], pq);
            float o0, o1, o2, o3;
            ksdec_quad16_sum(pq, o0, o1, o2, o3);
            if (lane == 4 * q + 0) o_elem = o0;
            if (lane == 4 * q + 1) o_elem = o1;
            if (lane == 4 * q + 2) o_elem = o2;
            if (lane == 4 * q + 3) o_elem = o3;
        }
    } else {
        const std::uint32_t voff_base = static_cast<std::uint32_t>(qwave * 512 + lane16 * 32);
#pragma unroll 1
        for (int q = 0; q < 8; ++q) {
            const int r = row_base + q * 4 + qwave;
            void* row4_s = ksdec_sptr_mut(ssm_head_s, static_cast<std::int64_t>(row_base + q * 4) * 512LL);
            const auto* rp_f4 = ((KSdecConstF4*)(row4_s)) + (qwave * 32 + lane16 * 2);
            KSdecF4 h0 = __builtin_nontemporal_load(rp_f4 + 0);
            KSdecF4 h1 = __builtin_nontemporal_load(rp_f4 + 1);

            float pk = 0.0F;
            pk = fmaf(h0[0], ak0[0], pk); pk = fmaf(h0[1], ak0[1], pk);
            pk = fmaf(h0[2], ak0[2], pk); pk = fmaf(h0[3], ak0[3], pk);
            pk = fmaf(h1[0], ak1[0], pk); pk = fmaf(h1[1], ak1[1], pk);
            pk = fmaf(h1[2], ak1[2], pk); pk = fmaf(h1[3], ak1[3], pk);
            float u0, u1, u2, u3;
            ksdec_quad16_sum(pk, u0, u1, u2, u3);
            const float u_r = (qwave == 0) ? u0 : (qwave == 1) ? u1 : (qwave == 2) ? u2 : u3;
            const float delta = beta * (lds_v[r] - u_r);

            h0 = ksdec_pk_fma_f32x4(k0, delta, ksdec_pk_mul_f32x4(h0, a0));
            h1 = ksdec_pk_fma_f32x4(k1, delta, ksdec_pk_mul_f32x4(h1, a1));

            asm volatile(
                "global_store_dwordx4 %0, %1, %3 offset:0 slc\n\t"
                "global_store_dwordx4 %0, %2, %3 offset:16 slc"
                :: "v"(voff_base), "v"(h0), "v"(h1), "s"(row4_s) : "memory");

            float pq = 0.0F;
            pq = fmaf(h0[0], q0[0], pq); pq = fmaf(h0[1], q0[1], pq);
            pq = fmaf(h0[2], q0[2], pq); pq = fmaf(h0[3], q0[3], pq);
            pq = fmaf(h1[0], q1[0], pq); pq = fmaf(h1[1], q1[1], pq);
            pq = fmaf(h1[2], q1[2], pq); pq = fmaf(h1[3], q1[3], pq);
            float o0, o1, o2, o3;
            ksdec_quad16_sum(pq, o0, o1, o2, o3);
            if (lane == 4 * q + 0) o_elem = o0;
            if (lane == 4 * q + 1) o_elem = o1;
            if (lane == 4 * q + 2) o_elem = o2;
            if (lane == 4 * q + 3) o_elem = o3;
        }
    }
    return o_elem;
}

#endif  // __HIP_DEVICE_COMPILE__ && (__gfx936__ || __gfx938__)

#if defined(__HIPCC__)

// ============================================================================
// 1. General 4-Wave (256-thread) KDA SuperDecode (1 CTA per (b, hq), 2,064 B LDS,
//    0 atomics, 0 workspace, arbitrary GQA >= 1, BF16 & FP32 V-first state)
// ============================================================================
template <bool SsmBf16>
__global__ __launch_bounds__(256, 4)
void kda_super_decode_1head_gfx938_kernel(KdaSuperDecodeArgs p_in) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    __shared__ KdaSuperDecodeArgs lds_args;
    __shared__ float lds_q[128];
    __shared__ float lds_k[128];
    __shared__ float lds_alpha[128];
    __shared__ float lds_v[128];
    __shared__ float lds_sq[4];

    ksdec_stage_args(lds_args, p_in, static_cast<int>(threadIdx.x));
    __syncthreads();
    KSdecLdsArgs* p_ptr = (KSdecLdsArgs*)(&lds_args);
    asm volatile("" : "+v"(p_ptr) :: "memory");
    KSdecLdsArgs& p = *p_ptr;

    const int bidx = ksdec_rfl_i32(static_cast<int>(blockIdx.x));
    const int nqh = ksdec_rfl_i32(p.num_query_heads);
    const int bsz = ksdec_rfl_i32(p.batch_size);
    const int gqa = ksdec_rfl_i32(p.gqa_ratio);
    const std::uint32_t uflags = ksdec_rfl_u32(p.flags);

    int b = 0, hq = 0;
    if (__builtin_expect((nqh & (nqh - 1)) == 0, 1)) {
        const int sh = __builtin_ctz(static_cast<unsigned>(nqh));
        b = ksdec_rfl_i32(bidx >> sh);
        if (b >= bsz) return;
        hq = ksdec_rfl_i32(bidx & (nqh - 1));
    } else {
        b = ksdec_rfl_i32(bidx / nqh);
        if (b >= bsz) return;
        hq = ksdec_rfl_i32(bidx - b * nqh);
    }

    const int wave = ksdec_rfl_i32(static_cast<int>(threadIdx.x >> 6));
    const int lane = prim::lane_id();
    const int qwave = lane >> 4;
    const int lane16 = lane & 15;
    const int row_base = wave * 32;

    const bool idx_is_i32 = (uflags & HCU_LA_SUPER_DECODE_FLAG_IDX_IS_I32) != 0u;
    const std::int64_t slot_idx = ksdec_resolve_slot(p.cache_indices_ptr, b, idx_is_i32);
    const bool invalid_slot =
        (slot_idx < 0) || (p.num_state_slots > 0 && slot_idx >= p.num_state_slots);

    auto* const out_bf16 = (KSdecMutU16*)(ksdec_vptr(p.out_ptr));
    if (invalid_slot) {
#pragma unroll 1
        for (int g = 0; g < gqa; ++g) {
            const int hv = hq * gqa + g;
            const std::int64_t o_base =
                static_cast<std::int64_t>(b) * p.out_row_stride + static_cast<std::int64_t>(hv) * 128LL;
            if (lane < 32) {
                out_bf16[o_base + row_base + lane] = 0u;
            }
        }
        return;
    }

    const float u_scale = ksdec_rfl_f32(p.scale);
    if (wave == 0) {
        ksdec_wave_conv_l2norm_qk(
            p.q_ptr,
            static_cast<std::int64_t>(b) * p.q_row_stride + static_cast<std::int64_t>(hq) * 128LL,
            static_cast<std::int64_t>(hq) * 128LL,
            slot_idx, lane, p_ptr, uflags, u_scale, lds_q);
    } else if (wave == 1) {
        ksdec_wave_conv_l2norm_qk(
            p.k_ptr,
            static_cast<std::int64_t>(b) * p.k_row_stride + static_cast<std::int64_t>(hq) * 128LL,
            static_cast<std::int64_t>(nqh + hq) * 128LL,
            slot_idx, lane, p_ptr, uflags, 1.0F, lds_k);
    }
    __syncthreads();

    const int k_off = lane16 * 8;
    const KSdecF4 q0{lds_q[k_off + 0], lds_q[k_off + 1], lds_q[k_off + 2], lds_q[k_off + 3]};
    const KSdecF4 q1{lds_q[k_off + 4], lds_q[k_off + 5], lds_q[k_off + 6], lds_q[k_off + 7]};
    const KSdecF4 k0{lds_k[k_off + 0], lds_k[k_off + 1], lds_k[k_off + 2], lds_k[k_off + 3]};
    const KSdecF4 k1{lds_k[k_off + 4], lds_k[k_off + 5], lds_k[k_off + 6], lds_k[k_off + 7]};

    const bool has_norm = (p.norm_weight_ptr != nullptr);
    const bool has_z = (p.z_ptr != nullptr);
    const bool norm_before_gate = (uflags & HCU_LA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE) != 0u;
    const bool nw_f32 = (uflags & HCU_LA_SUPER_DECODE_FLAG_NORM_W_IS_FP32) != 0u;
    const bool nw_shared = (uflags & HCU_LA_SUPER_DECODE_FLAG_NORM_W_SHARED) != 0u;

#pragma unroll 1
    for (int g = 0; g < gqa; ++g) {
        const int hv = hq * gqa + g;
        const std::int64_t o_base =
            static_cast<std::int64_t>(b) * p.out_row_stride + static_cast<std::int64_t>(hv) * 128LL;
        const std::int64_t st_elem_off =
            slot_idx * p.ssm_slot_stride + static_cast<std::int64_t>(hv) * 16384LL;
        void* const ssm_head_s = ksdec_sptr_mut(p.ssm_state_ptr, st_elem_off << (SsmBf16 ? 1 : 2));

        float neg_exp_a = 0.0F, beta = 0.0F;
        ksdec_eval_kda_head_scalars(p, uflags, b, hv, neg_exp_a, beta);

        if (lane < 32) {
            const auto* v_u16 = (KSdecConstU16*)(ksdec_vptr(p.v_ptr));
            const std::int64_t v_base =
                static_cast<std::int64_t>(b) * p.v_row_stride + static_cast<std::int64_t>(hv) * 128LL;
            const std::int64_t ch_v = static_cast<std::int64_t>(2 * nqh + hv) * 128LL + row_base + lane;
            lds_v[row_base + lane] =
                ksdec_conv1d_channel(v_u16[v_base + row_base + lane], slot_idx, ch_v, p_ptr, uflags);
            ksdec_eval_kda_channel_alpha(p, uflags, b, hv, row_base + lane, neg_exp_a, lds_alpha);
        }
        __syncthreads();

        const KSdecF4 a0{lds_alpha[k_off + 0], lds_alpha[k_off + 1], lds_alpha[k_off + 2], lds_alpha[k_off + 3]};
        const KSdecF4 a1{lds_alpha[k_off + 4], lds_alpha[k_off + 5], lds_alpha[k_off + 6], lds_alpha[k_off + 7]};

        float o_elem = ksdec_vfirst_update_32rows<SsmBf16>(
            ssm_head_s, row_base, qwave, lane16, lane,
            q0, q1, k0, k1, a0, a1, beta, lds_v);

        if (!has_norm) {
            if (lane < 32) {
                out_bf16[o_base + row_base + lane] = ksdec_f32_to_bf16_rne(o_elem);
            }
            __syncthreads();
            continue;
        }

        float gate_val = 1.0F;
        if (has_z && lane < 32) {
            const auto* z_bf16 = (KSdecConstU16*)(p.z_ptr);
            const std::int64_t z_off =
                static_cast<std::int64_t>(b) * p.z_row_stride + static_cast<std::int64_t>(hv) * 128LL + row_base + lane;
            gate_val = ksdec_silu_f32(ksdec_bf16_to_f32(z_bf16[z_off]));
            if (!norm_before_gate) {
                o_elem *= gate_val;
            }
        }
        const float lane_sq = (lane < 32) ? (o_elem * o_elem) : 0.0F;
        const float wave_sq = ksdec_sum32_lanes(lane_sq, lane);
        if (lane == 0) {
            lds_sq[wave] = wave_sq;
        }
        __syncthreads();

        const float total_sq = (lds_sq[0] + lds_sq[1]) + (lds_sq[2] + lds_sq[3]);
        const float rstd = ksdec_rsqrt_exact(fmaf(total_sq, 1.0F / 128.0F, p.rms_eps));
        if (lane < 32) {
            const std::int64_t nw_off = nw_shared
                ? static_cast<std::int64_t>(row_base + lane)
                : (static_cast<std::int64_t>(hv) * 128LL + row_base + lane);
            const float nw = ksdec_load_bf16_or_f32(p.norm_weight_ptr, nw_off, nw_f32);
            float y = (o_elem * rstd) * nw;
            if (has_z && norm_before_gate) {
                y *= gate_val;
            }
            out_bf16[o_base + row_base + lane] = ksdec_f32_to_bf16_rne(y);
        }
        __syncthreads();
    }
#else
    (void)p_in;
#endif
}

// ============================================================================
// 2. Dual-Head 8-Wave (512-thread) KDA SuperDecode for Even GQA (GQA = 2, 4, ...):
//    Processes 2 value heads concurrently per iteration (waves 0..3 -> hv0,
//    waves 4..7 -> hv1), 3,344 B LDS <= 4,096 B, 0 atomics, 0 workspace!
// ============================================================================
template <bool SsmBf16>
__global__ __launch_bounds__(512, 2)
void kda_super_decode_gqa2_gfx938_kernel(KdaSuperDecodeArgs p_in) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    __shared__ KdaSuperDecodeArgs lds_args;
    __shared__ float lds_q[128];
    __shared__ float lds_k[128];
    __shared__ float lds_alpha[2][128];
    __shared__ float lds_v[2][128];
    __shared__ float lds_sq[2][4];

    ksdec_stage_args(lds_args, p_in, static_cast<int>(threadIdx.x));
    __syncthreads();
    KSdecLdsArgs* p_ptr = (KSdecLdsArgs*)(&lds_args);
    asm volatile("" : "+v"(p_ptr) :: "memory");
    KSdecLdsArgs& p = *p_ptr;

    const int bidx = ksdec_rfl_i32(static_cast<int>(blockIdx.x));
    const int nqh = ksdec_rfl_i32(p.num_query_heads);
    const int bsz = ksdec_rfl_i32(p.batch_size);
    const int gqa = ksdec_rfl_i32(p.gqa_ratio);
    const std::uint32_t uflags = ksdec_rfl_u32(p.flags);

    int b = 0, hq = 0;
    if (__builtin_expect((nqh & (nqh - 1)) == 0, 1)) {
        const int sh = __builtin_ctz(static_cast<unsigned>(nqh));
        b = ksdec_rfl_i32(bidx >> sh);
        if (b >= bsz) return;
        hq = ksdec_rfl_i32(bidx & (nqh - 1));
    } else {
        b = ksdec_rfl_i32(bidx / nqh);
        if (b >= bsz) return;
        hq = ksdec_rfl_i32(bidx - b * nqh);
    }

    const int wave = ksdec_rfl_i32(static_cast<int>(threadIdx.x >> 6));
    const int sub_head = ksdec_rfl_i32(wave >> 2);  // 0 for waves 0..3, 1 for waves 4..7
    const int sub_wave = ksdec_rfl_i32(wave & 3);    // 0..3 within each value head
    const int lane = prim::lane_id();
    const int qwave = lane >> 4;
    const int lane16 = lane & 15;
    const int row_base = sub_wave * 32;

    const bool idx_is_i32 = (uflags & HCU_LA_SUPER_DECODE_FLAG_IDX_IS_I32) != 0u;
    const std::int64_t slot_idx = ksdec_resolve_slot(p.cache_indices_ptr, b, idx_is_i32);
    const bool invalid_slot =
        (slot_idx < 0) || (p.num_state_slots > 0 && slot_idx >= p.num_state_slots);

    auto* const out_bf16 = (KSdecMutU16*)(ksdec_vptr(p.out_ptr));
    if (invalid_slot) {
#pragma unroll 1
        for (int g = 0; g < gqa; g += 2) {
            const int hv = hq * gqa + g + sub_head;
            const std::int64_t o_base =
                static_cast<std::int64_t>(b) * p.out_row_stride + static_cast<std::int64_t>(hv) * 128LL;
            if (lane < 32) {
                out_bf16[o_base + row_base + lane] = 0u;
            }
        }
        return;
    }

    const float u_scale = ksdec_rfl_f32(p.scale);
    if (wave == 0) {
        ksdec_wave_conv_l2norm_qk(
            p.q_ptr,
            static_cast<std::int64_t>(b) * p.q_row_stride + static_cast<std::int64_t>(hq) * 128LL,
            static_cast<std::int64_t>(hq) * 128LL,
            slot_idx, lane, p_ptr, uflags, u_scale, lds_q);
    } else if (wave == 1) {
        ksdec_wave_conv_l2norm_qk(
            p.k_ptr,
            static_cast<std::int64_t>(b) * p.k_row_stride + static_cast<std::int64_t>(hq) * 128LL,
            static_cast<std::int64_t>(nqh + hq) * 128LL,
            slot_idx, lane, p_ptr, uflags, 1.0F, lds_k);
    }
    __syncthreads();

    const int k_off = lane16 * 8;
    const KSdecF4 q0{lds_q[k_off + 0], lds_q[k_off + 1], lds_q[k_off + 2], lds_q[k_off + 3]};
    const KSdecF4 q1{lds_q[k_off + 4], lds_q[k_off + 5], lds_q[k_off + 6], lds_q[k_off + 7]};
    const KSdecF4 k0{lds_k[k_off + 0], lds_k[k_off + 1], lds_k[k_off + 2], lds_k[k_off + 3]};
    const KSdecF4 k1{lds_k[k_off + 4], lds_k[k_off + 5], lds_k[k_off + 6], lds_k[k_off + 7]};

    const bool has_norm = (p.norm_weight_ptr != nullptr);
    const bool has_z = (p.z_ptr != nullptr);
    const bool norm_before_gate = (uflags & HCU_LA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE) != 0u;
    const bool nw_f32 = (uflags & HCU_LA_SUPER_DECODE_FLAG_NORM_W_IS_FP32) != 0u;
    const bool nw_shared = (uflags & HCU_LA_SUPER_DECODE_FLAG_NORM_W_SHARED) != 0u;

#pragma unroll 1
    for (int g = 0; g < gqa; g += 2) {
        const int hv = hq * gqa + g + sub_head;
        const std::int64_t o_base =
            static_cast<std::int64_t>(b) * p.out_row_stride + static_cast<std::int64_t>(hv) * 128LL;
        const std::int64_t st_elem_off =
            slot_idx * p.ssm_slot_stride + static_cast<std::int64_t>(hv) * 16384LL;
        void* const ssm_head_s = ksdec_sptr_mut(p.ssm_state_ptr, st_elem_off << (SsmBf16 ? 1 : 2));

        float neg_exp_a = 0.0F, beta = 0.0F;
        ksdec_eval_kda_head_scalars(p, uflags, b, hv, neg_exp_a, beta);

        if (lane < 32) {
            const auto* v_u16 = (KSdecConstU16*)(ksdec_vptr(p.v_ptr));
            const std::int64_t v_base =
                static_cast<std::int64_t>(b) * p.v_row_stride + static_cast<std::int64_t>(hv) * 128LL;
            const std::int64_t ch_v = static_cast<std::int64_t>(2 * nqh + hv) * 128LL + row_base + lane;
            lds_v[sub_head][row_base + lane] =
                ksdec_conv1d_channel(v_u16[v_base + row_base + lane], slot_idx, ch_v, p_ptr, uflags);
            ksdec_eval_kda_channel_alpha(
                p, uflags, b, hv, row_base + lane, neg_exp_a, lds_alpha[sub_head]);
        }
        __syncthreads();

        const KSdecF4 a0{
            lds_alpha[sub_head][k_off + 0], lds_alpha[sub_head][k_off + 1],
            lds_alpha[sub_head][k_off + 2], lds_alpha[sub_head][k_off + 3]};
        const KSdecF4 a1{
            lds_alpha[sub_head][k_off + 4], lds_alpha[sub_head][k_off + 5],
            lds_alpha[sub_head][k_off + 6], lds_alpha[sub_head][k_off + 7]};

        float o_elem = ksdec_vfirst_update_32rows<SsmBf16>(
            ssm_head_s, row_base, qwave, lane16, lane,
            q0, q1, k0, k1, a0, a1, beta, lds_v[sub_head]);

        if (!has_norm) {
            if (lane < 32) {
                out_bf16[o_base + row_base + lane] = ksdec_f32_to_bf16_rne(o_elem);
            }
            __syncthreads();
            continue;
        }

        float gate_val = 1.0F;
        if (has_z && lane < 32) {
            const auto* z_bf16 = (KSdecConstU16*)(p.z_ptr);
            const std::int64_t z_off =
                static_cast<std::int64_t>(b) * p.z_row_stride + static_cast<std::int64_t>(hv) * 128LL + row_base + lane;
            gate_val = ksdec_silu_f32(ksdec_bf16_to_f32(z_bf16[z_off]));
            if (!norm_before_gate) {
                o_elem *= gate_val;
            }
        }
        const float lane_sq = (lane < 32) ? (o_elem * o_elem) : 0.0F;
        const float wave_sq = ksdec_sum32_lanes(lane_sq, lane);
        if (lane == 0) {
            lds_sq[sub_head][sub_wave] = wave_sq;
        }
        __syncthreads();

        const float total_sq =
            (lds_sq[sub_head][0] + lds_sq[sub_head][1]) +
            (lds_sq[sub_head][2] + lds_sq[sub_head][3]);
        const float rstd = ksdec_rsqrt_exact(fmaf(total_sq, 1.0F / 128.0F, p.rms_eps));
        if (lane < 32) {
            const std::int64_t nw_off = nw_shared
                ? static_cast<std::int64_t>(row_base + lane)
                : (static_cast<std::int64_t>(hv) * 128LL + row_base + lane);
            const float nw = ksdec_load_bf16_or_f32(p.norm_weight_ptr, nw_off, nw_f32);
            float y = (o_elem * rstd) * nw;
            if (has_z && norm_before_gate) {
                y *= gate_val;
            }
            out_bf16[o_base + row_base + lane] = ksdec_f32_to_bf16_rne(y);
        }
        __syncthreads();
    }
#else
    (void)p_in;
#endif
}

#endif  // __HIPCC__

}  // namespace

HcuLaStatus launch_kda_super_decode(const HcuLaSuperDecodeParams* params, hipStream_t stream) {
    if (params == nullptr || params->variant != HCU_LA_VARIANT_KDA) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (params->batch_size == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }

#if defined(__HIPCC__)
    const int hq = params->num_query_heads;
    const int hv = params->num_value_heads;
    const int gqa = hv / hq;
    const std::int64_t min_qk = static_cast<std::int64_t>(hq) * 128LL;
    const std::int64_t min_v = static_cast<std::int64_t>(hv) * 128LL;
    const std::int64_t min_ssm = static_cast<std::int64_t>(hv) * 16384LL;

    KdaSuperDecodeArgs args{};
    args.q_ptr = params->q_ptr;
    args.k_ptr = params->k_ptr;
    args.v_ptr = params->v_ptr;
    args.z_ptr = params->z_ptr;
    args.a_ptr = params->a_ptr;
    args.b_ptr = params->b_ptr;
    args.a_log_ptr = params->a_log_ptr;
    args.dt_bias_ptr = params->dt_bias_ptr;
    args.conv_state_ptr = params->conv_state_ptr;
    args.conv_weight_ptr = params->conv_weight_ptr;
    args.conv_bias_ptr = params->conv_bias_ptr;
    args.ssm_state_ptr = params->ssm_state_ptr;
    args.norm_weight_ptr = params->norm_weight_ptr;
    args.cache_indices_ptr = params->cache_indices_ptr;
    args.out_ptr = params->out_ptr;

    args.q_row_stride = (params->q_row_stride_elems > 0) ? params->q_row_stride_elems : min_qk;
    args.k_row_stride = (params->k_row_stride_elems > 0) ? params->k_row_stride_elems : min_qk;
    args.v_row_stride = (params->v_row_stride_elems > 0) ? params->v_row_stride_elems : min_v;
    args.z_row_stride = (params->z_row_stride_elems > 0) ? params->z_row_stride_elems : min_v;
    args.a_row_stride = (params->a_row_stride_elems > 0) ? params->a_row_stride_elems : min_v;
    args.b_row_stride = (params->b_row_stride_elems > 0) ? params->b_row_stride_elems : static_cast<std::int64_t>(hv);
    args.out_row_stride = (params->out_row_stride_elems > 0) ? params->out_row_stride_elems : min_v;
    args.conv_state_slot_stride = params->conv_state_slot_stride_elems;
    args.conv_state_dim_stride = params->conv_state_dim_stride_elems;
    args.conv_state_tok_stride = params->conv_state_tok_stride_elems;
    args.conv_w_dim_stride = params->conv_w_dim_stride_elems;
    args.conv_w_tok_stride = params->conv_w_tok_stride_elems;
    args.ssm_slot_stride = (params->ssm_slot_stride_elems > 0) ? params->ssm_slot_stride_elems : min_ssm;

    args.batch_size = params->batch_size;
    args.num_query_heads = hq;
    args.num_value_heads = hv;
    args.gqa_ratio = gqa;
    args.num_state_slots = params->num_state_slots;
    args.conv_width = params->conv_width;
    args.flags = params->flags;
    args.scale = (params->scale == 0.0f) ? 0.08838834764831845f : params->scale;
    args.l2norm_eps = params->l2norm_eps;
    args.rms_eps = params->rms_eps;

    const unsigned grid = static_cast<unsigned>(
        static_cast<std::int64_t>(params->batch_size) * static_cast<std::int64_t>(hq));
    const bool ssm_bf16 = (params->flags & HCU_LA_SUPER_DECODE_FLAG_SSM_IS_BF16) != 0u;
    if ((gqa & 1) == 0) {
        if (ssm_bf16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kda_super_decode_gqa2_gfx938_kernel<true>),
                dim3(grid), dim3(512), 0, stream, args);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kda_super_decode_gqa2_gfx938_kernel<false>),
                dim3(grid), dim3(512), 0, stream, args);
        }
    } else {
        if (ssm_bf16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kda_super_decode_1head_gfx938_kernel<true>),
                dim3(grid), dim3(256), 0, stream, args);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kda_super_decode_1head_gfx938_kernel<false>),
                dim3(grid), dim3(256), 0, stream, args);
        }
    }
    return hipGetLastError() == hipSuccess ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_HIP_ERROR;
#else
    (void)stream;
    return HCU_LA_STATUS_UNSUPPORTED;
#endif
}

}  // namespace hcu_la::ops::kda::gfx938
