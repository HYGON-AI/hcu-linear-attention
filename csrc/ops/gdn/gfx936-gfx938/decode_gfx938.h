// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// FlashQLA gfx938/gfx936 Decode, 4-in-1 Super Decode, and Pointwise module contract.

#pragma once

#include "ops/gdn/gfx936-gfx938/gdn_internal_api.h"

#include <cstdint>

namespace flashqla::gfx938::decode {

// T=1 recurrent decode (legacy flash_qla_decode & flash_qla_decode_ex).
// All pointers, alignment, overlap, and scalar arguments are pre-validated by flash_gfx938_api.cpp.
// `eff_scale` is already resolved (literal for legacy, 0.0f -> 1/sqrt(128) for _ex).
int launch_decode(
    const FlashQlaDecodeParams& params,
    float eff_scale,
    bool use_qk_l2norm,
    float l2norm_eps,
    hipStream_t stream);

// T=1 paged recurrent decode (FP32 or BF16 state pool, optional fused gating, strided Q/K/V).
// All fields are pre-validated by flash_gfx938_api.cpp; `eff_scale` is resolved.
int launch_decode_paged(
    const FlashQlaDecodePagedParams& params,
    float eff_scale,
    hipStream_t stream);

// Standalone Q/K L2 normalization forward (D=128 BF16).
// `q_row_stride_elems == 0` / `k_row_stride_elems == 0` denote contiguous `num_query_heads * 128`.
// `q_rstd_ptr` and `k_rstd_ptr` are optional (may be null).
int launch_qk_l2norm_fwd(
    const void* q_ptr,
    const void* k_ptr,
    void* q_norm_ptr,
    void* k_norm_ptr,
    float* q_rstd_ptr,
    float* k_rstd_ptr,
    std::int64_t num_rows,
    int num_query_heads,
    std::int64_t q_row_stride_elems,
    std::int64_t k_row_stride_elems,
    float eps,
    hipStream_t stream);

// Standalone Q/K L2 normalization backward (D=128 BF16).
int launch_qk_l2norm_bwd(
    const void* q_norm_ptr,
    const void* k_norm_ptr,
    const float* q_rstd_ptr,
    const float* k_rstd_ptr,
    const void* dq_norm_ptr,
    const void* dk_norm_ptr,
    void* dq_ptr,
    void* dk_ptr,
    std::int64_t num_rows,
    int num_query_heads,
    hipStream_t stream);

// 4-in-1 Super Decode (strided split + causal_conv1d_update + paged GDN decode + RMSNormGated).
// `eff_params` has all default strides, scale, and num_xcds already resolved.
int launch_super_decode(
    const FlashQlaSuperDecodeParams& eff_params,
    hipStream_t stream);

// Release any internal device scratch cached by Super Decode (called from flash_qla_release_caches).
void release_super_decode_caches();

// Fused per-head RMSNormGated (y = RMSNorm(x, w, eps) * SiLU(z)) on BF16 [M, Hv, 128].
// Strides are already resolved to >= num_heads * 128.
int launch_rmsnorm_gated_bf16(
    const void* x_ptr,
    const void* z_ptr,
    const void* w_ptr,
    void* y_ptr,
    std::int64_t num_rows,
    int num_heads,
    int head_dim,
    int w_is_fp32,
    int w_per_head_shared,
    int norm_before_gate,
    float eps,
    std::int64_t x_row_stride_elems,
    std::int64_t z_row_stride_elems,
    std::int64_t y_row_stride_elems,
    hipStream_t stream);

// Fused per-head RMSNormGated + per-token dynamic FP8 quantization (`e4m3fn` or `e4m3fnuz`).
int launch_rmsnorm_gated_quant_fp8(
    const void* x_ptr,
    const void* z_ptr,
    const void* w_ptr,
    void* q_out_ptr,
    float* scale_out_ptr,
    std::int64_t num_rows,
    int num_heads,
    int head_dim,
    int w_is_fp32,
    int w_per_head_shared,
    int norm_before_gate,
    int fp8_is_fnuz,
    float eps,
    float eff_fp8_max,
    float eff_min_scale,
    std::int64_t x_row_stride_elems,
    std::int64_t z_row_stride_elems,
    std::int64_t q_row_stride_elems,
    hipStream_t stream);

}  // namespace flashqla::gfx938::decode

#ifdef FLASHQLA_GFX938_DECODE_IMPL

#include "ops/gdn/gfx936-gfx938/arch_dispatch.h"
#include "ops/gdn/gfx936-gfx938/primitives_gfx938.h"

#include <type_traits>

namespace flashqla::gfx938::decode::detail {

using DecF2 = float __attribute__((ext_vector_type(2)));
using DecF4 = float __attribute__((ext_vector_type(4)));
// Word-aligned vector packets safe for 4B-aligned BF16 / 8B-aligned FP32 inputs.
typedef DecF4 DecF4Aligned4 __attribute__((aligned(4)));
typedef std::uint32_t DecU2Aligned4 __attribute__((ext_vector_type(2), aligned(4)));
typedef std::uint32_t DecU4Aligned4 __attribute__((ext_vector_type(4), aligned(4)));
static_assert(alignof(DecF4Aligned4) == alignof(float));
static_assert(alignof(DecU2Aligned4) == alignof(std::uint32_t));
static_assert(alignof(DecU4Aligned4) == alignof(std::uint32_t));

struct DecodePagedArgs {
    const void* state_indices_ptr;
    std::int64_t state_slot_stride_elems;
    std::int64_t num_state_slots;
    std::int64_t q_row_stride_elems;
    std::int64_t k_row_stride_elems;
    std::int64_t v_row_stride_elems;
    const void* a_ptr;
    const void* b_ptr;
    const float* a_log_ptr;
    const void* dt_bias_ptr;
    float softplus_beta;
    float inv_softplus_beta;
    float softplus_threshold;
    int state_indices_is_i32;
    int fuse_gating;
    int gating_ab_is_fp32;
    int dt_bias_is_bf16;
};

#if defined(__gfx936__) || defined(__gfx938__)

using DecConstGlobalF2 = const __attribute__((address_space(1))) DecF2;
using DecGlobalF2 = __attribute__((address_space(1))) DecF2;
using DecConstGlobalF4 = const __attribute__((address_space(1))) DecF4Aligned4;
using DecGlobalF4 = __attribute__((address_space(1))) DecF4Aligned4;
using DecConstGlobalU2 = const __attribute__((address_space(1))) DecU2Aligned4;
using DecGlobalU2 = __attribute__((address_space(1))) DecU2Aligned4;
using DecConstGlobalU4 = const __attribute__((address_space(1))) DecU4Aligned4;
using DecGlobalU4 = __attribute__((address_space(1))) DecU4Aligned4;
using DecConstGlobalU32 = const __attribute__((address_space(1))) std::uint32_t;
using DecGlobalU32 = __attribute__((address_space(1))) std::uint32_t;
using DecConstGlobalU64 = const __attribute__((address_space(1))) std::uint64_t;
using DecGlobalU64 = __attribute__((address_space(1))) std::uint64_t;
using DecConstGlobalU16 = const __attribute__((address_space(1))) std::uint16_t;
using DecGlobalU16 = __attribute__((address_space(1))) std::uint16_t;
using DecConstGlobalF32 = const __attribute__((address_space(1))) float;
using DecGlobalF32 = __attribute__((address_space(1))) float;
using DecConstGlobalI32 = const __attribute__((address_space(1))) std::int32_t;
using DecConstGlobalI64 = const __attribute__((address_space(1))) std::int64_t;

using DecSqcI32 = const __attribute__((address_space(4))) std::int32_t;
using DecSqcI64 = const __attribute__((address_space(4))) std::int64_t;
using DecSqcU32 = const __attribute__((address_space(4))) std::uint32_t;
using DecSqcF32 = const __attribute__((address_space(4))) float;

__device__ __forceinline__ int dec_readfirstlane_i32(int v) {
    return __builtin_amdgcn_readfirstlane(v);
}

__device__ __forceinline__ float dec_readfirstlane_f32(float v) {
    return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(v)));
}

__device__ __forceinline__ DecF2 dec_pk_mul_f32(DecF2 a, DecF2 b) {
    DecF2 out;
    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
}

__device__ __forceinline__ DecF2 dec_pk_add_f32(DecF2 a, DecF2 b) {
    DecF2 out;
    asm volatile("v_pk_add_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
}

__device__ __forceinline__ DecF2 dec_pk_fma_f32(DecF2 a, DecF2 b, DecF2 c) {
    DecF2 out;
    asm volatile("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
}

__device__ __forceinline__ float dec_sum4_f32(DecF4 x) {
    const DecF2 s = dec_pk_add_f32(DecF2{x[0], x[1]}, DecF2{x[2], x[3]});
    return s[0] + s[1];
}

__device__ __forceinline__ DecF4 dec_pk_mul_f32x4(DecF4 a, float b) {
    const DecF2 lo = dec_pk_mul_f32(DecF2{a[0], a[1]}, DecF2{b, b});
    const DecF2 hi = dec_pk_mul_f32(DecF2{a[2], a[3]}, DecF2{b, b});
    return DecF4{lo[0], lo[1], hi[0], hi[1]};
}

__device__ __forceinline__ DecF4 dec_pk_mul_f32x4_vec(DecF4 a, DecF4 b) {
    const DecF2 lo = dec_pk_mul_f32(DecF2{a[0], a[1]}, DecF2{b[0], b[1]});
    const DecF2 hi = dec_pk_mul_f32(DecF2{a[2], a[3]}, DecF2{b[2], b[3]});
    return DecF4{lo[0], lo[1], hi[0], hi[1]};
}

__device__ __forceinline__ DecF4 dec_pk_fma_f32x4(DecF4 a, float b, DecF4 c) {
    const DecF2 lo = dec_pk_fma_f32(DecF2{a[0], a[1]}, DecF2{b, b}, DecF2{c[0], c[1]});
    const DecF2 hi = dec_pk_fma_f32(DecF2{a[2], a[3]}, DecF2{b, b}, DecF2{c[2], c[3]});
    return DecF4{lo[0], lo[1], hi[0], hi[1]};
}

__device__ __forceinline__ float dec_bf16_bits_to_f32(std::uint16_t bits) {
    return __uint_as_float(static_cast<std::uint32_t>(bits) << 16);
}

__device__ __forceinline__ DecF2 dec_decode_bf16x2(std::uint32_t packed) {
    return DecF2{__uint_as_float(packed << 16), __uint_as_float(packed & 0xffff0000u)};
}

// Branchless exact RNE pack for finite FP32 pairs (matches IEEE RNE bit-for-bit on all finite values).
__device__ __forceinline__ std::uint32_t dec_pack_bf16x2_rne(float lo, float hi) {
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

__device__ __forceinline__ std::uint16_t dec_f32_to_bf16_rne(float v) {
    return prim::f32_to_bf16_rne(v);
}

__device__ __forceinline__ std::uint16_t dec_f32_to_bf16_fast(float v) {
    return prim::f32_to_bf16_fast(v);
}

// High-accuracy Newton-Raphson rsqrt (~23-bit FP32 accuracy, exact for L2Norm & RMSNorm).
__device__ __forceinline__ float dec_rsqrt_exact(float x) {
#pragma clang fp contract(off)
    const float y0 = __builtin_amdgcn_rsqf(x);
    const float y1 = fmaf(y0, fmaf(-0.5F * x, y0 * y0, 0.5F), y0);
    return (x > 1.0e-36F && x < 1.0e36F) ? y1 : y0;
}

__device__ __forceinline__ float dec_rcp_exact(float x) {
#pragma clang fp contract(off)
    const float r = __builtin_amdgcn_rcpf(x);
    return r * fmaf(-x, r, 2.0F);
}

// Single-instruction hardware exp2/log2 (avoids LLVM's 8-op subnormal expansion).
// Safe for SiLU (1 + 2^-126 == 1.0 in FP32), Softplus (arg >= 1.0), and GDN decay exp(g).
__device__ __forceinline__ float dec_exp2f(float x) {
    float out;
    asm volatile("v_exp_f32_e32 %0, %1" : "=v"(out) : "v"(x));
    return out;
}

__device__ __forceinline__ float dec_log2f(float x) {
    float out;
    asm volatile("v_log_f32_e32 %0, %1" : "=v"(out) : "v"(x));
    return out;
}

__device__ __forceinline__ float dec_silu_f32(float x) {
    constexpr float kLog2E = 1.4426950408889634F;
    const float neg_x_l2 = fminf(-x * kLog2E, 88.0F);
    return x * __builtin_amdgcn_rcpf(1.0F + dec_exp2f(neg_x_l2));
}

__device__ __forceinline__ DecF2 dec_silu_f32x2(DecF2 x) {
    constexpr float kNegLog2E = -1.4426950408889634F;
    const DecF2 nx = dec_pk_mul_f32(x, DecF2{kNegLog2E, kNegLog2E});
    const DecF2 e{dec_exp2f(fminf(nx[0], 88.0F)), dec_exp2f(fminf(nx[1], 88.0F))};
    const DecF2 d = dec_pk_add_f32(e, DecF2{1.0F, 1.0F});
    const DecF2 r{__builtin_amdgcn_rcpf(d[0]), __builtin_amdgcn_rcpf(d[1])};
    return dec_pk_mul_f32(x, r);
}

__device__ __forceinline__ float dec_select_half(float s0, float s1) {
    float out;
    const std::uint64_t mask = 0xffffffff00000000ull;
    asm volatile("v_cndmask_b32_e64 %0, %1, %2, %3"
                 : "=v"(out) : "v"(s0), "v"(s1), "s"(mask));
    return out;
}

__device__ __forceinline__ float dec_select_quad(float s0, float s1, float s2, float s3) {
    float d01, d23, out;
    const std::uint64_t m01 = 0x00000000ffff0000ull;
    const std::uint64_t m23 = 0xffff000000000000ull;
    const std::uint64_t mhi = 0xffffffff00000000ull;
    asm volatile("v_cndmask_b32_e64 %0, %1, %2, %3" : "=v"(d01) : "v"(s0), "v"(s1), "s"(m01));
    asm volatile("v_cndmask_b32_e64 %0, %1, %2, %3" : "=v"(d23) : "v"(s2), "v"(s3), "s"(m23));
    asm volatile("v_cndmask_b32_e64 %0, %1, %2, %3" : "=v"(out) : "v"(d01), "v"(d23), "s"(mhi));
    return out;
}

template <int N>
__device__ __forceinline__ void dec_quad16_sum_batch(
    float (&x)[N], float (&s0)[N], float (&s1)[N], float (&s2)[N], float (&s3)[N]) {
#pragma clang fp contract(off)
#pragma unroll
    for (int i = 0; i < N; ++i)
        x[i] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x[i]), 0x111, 15, 15, true));
#pragma unroll
    for (int i = 0; i < N; ++i)
        x[i] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x[i]), 0x112, 15, 15, true));
#pragma unroll
    for (int i = 0; i < N; ++i)
        x[i] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x[i]), 0x114, 15, 15, true));
#pragma unroll
    for (int i = 0; i < N; ++i)
        x[i] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x[i]), 0x118, 15, 15, true));
#pragma unroll
    for (int i = 0; i < N; ++i) {
        s0[i] = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[i]), 15));
        s1[i] = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[i]), 31));
        s2[i] = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[i]), 47));
        s3[i] = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[i]), 63));
    }
}

template <int N>
__device__ __forceinline__ void dec_halfwave32_sum_batch(
    float (&x)[N], float (&s0)[N], float (&s1)[N]) {
#pragma clang fp contract(off)
#pragma unroll
    for (int i = 0; i < N; ++i)
        x[i] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x[i]), 0x111, 15, 15, true));
#pragma unroll
    for (int i = 0; i < N; ++i)
        x[i] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x[i]), 0x112, 15, 15, true));
#pragma unroll
    for (int i = 0; i < N; ++i)
        x[i] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x[i]), 0x114, 15, 15, true));
#pragma unroll
    for (int i = 0; i < N; ++i)
        x[i] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x[i]), 0x118, 15, 15, true));
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float r0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[i]), 15));
        const float r1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[i]), 31));
        const float r2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[i]), 47));
        const float r3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[i]), 63));
        s0[i] = r0 + r1;
        s1[i] = r2 + r3;
    }
}

__device__ __forceinline__ float dec_wave64_sum_uniform(float x) {
#pragma clang fp contract(off)
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x111, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x112, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x114, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x118, 15, 15, true));
    const float r0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 15));
    const float r1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 31));
    const float r2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 47));
    const float r3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 63));
    return (r0 + r1) + (r2 + r3);
}

__device__ __forceinline__ float dec_sum8_lanes(float v, int lane) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 15, 15, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 15, 15, true));
    v += __int_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 4) << 2, __float_as_int(v)));
    return v;
}

__device__ __forceinline__ float dec_sum16_lanes(float v, int lane) {
    (void)lane;
    // Pure 4-op DPP reduction within each 16-lane row (0 ds_bpermute, 0 lgkmcnt stalls):
    // 0xB1 = quad_perm[1,0,3,2], 0x4E = quad_perm[2,3,0,1], 0x124 = row_ror:4, 0x128 = row_ror:8.
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 15, 15, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 15, 15, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x124, 15, 15, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, true));
    return v;
}

__device__ __forceinline__ float dec_sum32_lanes(float v, int lane) {
    v = dec_sum16_lanes(v, lane);
    const float s0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
    const float s1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
    return s0 + s1;
}

__device__ __forceinline__ float dec_sum64_lanes(float v, int lane) {
    v = dec_sum16_lanes(v, lane);
    const float s0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
    const float s1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
    const float s2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 32));
    const float s3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 48));
    return (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ float dec_max64_lanes(float v, int lane) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 15, 15, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 15, 15, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 4) << 2, __float_as_int(v))));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 8) << 2, __float_as_int(v))));
    const float m0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
    const float m1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
    const float m2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 32));
    const float m3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 48));
    return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
}

template <int ByteOff, bool SlcLoad = true>
__device__ __forceinline__ DecU4Aligned4 dec_load_bf16_quad_off(const std::uint32_t* ptr) {
    static_assert(ByteOff >= 0 && ByteOff <= 4095);
    DecConstGlobalU4* const p = (DecConstGlobalU4*)(reinterpret_cast<const char*>(ptr) + ByteOff);
    if constexpr (SlcLoad) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

template <int ByteOff>
__device__ __forceinline__ void dec_store_bf16_quad_slc_off(std::uint32_t* ptr, DecU4Aligned4 val) {
    static_assert(ByteOff >= 0 && ByteOff <= 4095);
    const std::uint64_t addr = reinterpret_cast<std::uint64_t>(ptr);
    asm volatile("global_store_dwordx4 %0, %1, off offset:%2 slc"
                 :: "v"(addr), "v"(val), "n"(ByteOff) : "memory");
}

template <int kQuads, bool SlcLoad = true>
__device__ __forceinline__ void dec_load_bf16_pass(
    const std::uint32_t* st_u32, DecU4Aligned4 (&h_raw)[kQuads]) {
    static_assert(kQuads == 1 || kQuads == 2 || kQuads == 4);
    if constexpr (kQuads >= 1) h_raw[0] = dec_load_bf16_quad_off<0, SlcLoad>(st_u32);
    if constexpr (kQuads >= 2) h_raw[1] = dec_load_bf16_quad_off<1024, SlcLoad>(st_u32);
    if constexpr (kQuads >= 4) {
        h_raw[2] = dec_load_bf16_quad_off<2048, SlcLoad>(st_u32);
        h_raw[3] = dec_load_bf16_quad_off<3072, SlcLoad>(st_u32);
    }
}

template <int kGroup>
__device__ __forceinline__ void fwd_decode_vfirst_bf16_group_inplace(
    DecU4Aligned4* h_grp,
    const std::uint32_t* vp,
    DecF4 q0, DecF4 q1,
    DecF4 k0, DecF4 k1,
    DecF2 a2, float alpha, float beta,
    float (&pq_sum)[kGroup]) {
#pragma clang fp contract(off)
    const DecF2 k0_lo{k0[0], k0[1]};
    const DecF2 k0_hi{k0[2], k0[3]};
    const DecF2 k1_lo{k1[0], k1[1]};
    const DecF2 k1_hi{k1[2], k1[3]};
    float pk_sum[kGroup];
#pragma unroll
    for (int q = 0; q < kGroup; ++q) {
        DecF2 acc = dec_pk_mul_f32(dec_decode_bf16x2(h_grp[q][0]), k0_lo);
        acc = dec_pk_fma_f32(dec_decode_bf16x2(h_grp[q][1]), k0_hi, acc);
        acc = dec_pk_fma_f32(dec_decode_bf16x2(h_grp[q][2]), k1_lo, acc);
        acc = dec_pk_fma_f32(dec_decode_bf16x2(h_grp[q][3]), k1_hi, acc);
        pk_sum[q] = acc[0] + acc[1];
    }
    float old0[kGroup], old1[kGroup], old2[kGroup], old3[kGroup];
    dec_quad16_sum_batch<kGroup>(pk_sum, old0, old1, old2, old3);

#pragma unroll
    for (int q = 0; q < kGroup; ++q) {
        const std::uint32_t vp0 = static_cast<std::uint32_t>(dec_readfirstlane_i32(static_cast<int>(vp[2 * q])));
        const std::uint32_t vp1 = static_cast<std::uint32_t>(dec_readfirstlane_i32(static_cast<int>(vp[2 * q + 1])));
        const DecF2 v01 = dec_decode_bf16x2(vp0);
        const DecF2 v23 = dec_decode_bf16x2(vp1);
        const float d0 = beta * (v01[0] - alpha * old0[q]);
        const float d1 = beta * (v01[1] - alpha * old1[q]);
        const float d2 = beta * (v23[0] - alpha * old2[q]);
        const float d3 = beta * (v23[1] - alpha * old3[q]);
        const float delta = dec_select_quad(d0, d1, d2, d3);
        const DecF2 dl2{delta, delta};
        const DecF2 dk0 = dec_pk_mul_f32(k0_lo, dl2);
        const DecF2 dk1 = dec_pk_mul_f32(k0_hi, dl2);
        const DecF2 dk2 = dec_pk_mul_f32(k1_lo, dl2);
        const DecF2 dk3 = dec_pk_mul_f32(k1_hi, dl2);
        const DecF2 n0 = dec_pk_fma_f32(dec_decode_bf16x2(h_grp[q][0]), a2, dk0);
        const DecF2 n1 = dec_pk_fma_f32(dec_decode_bf16x2(h_grp[q][1]), a2, dk1);
        const DecF2 n2 = dec_pk_fma_f32(dec_decode_bf16x2(h_grp[q][2]), a2, dk2);
        const DecF2 n3 = dec_pk_fma_f32(dec_decode_bf16x2(h_grp[q][3]), a2, dk3);
        h_grp[q][0] = dec_pack_bf16x2_rne(n0[0], n0[1]);
        h_grp[q][1] = dec_pack_bf16x2_rne(n1[0], n1[1]);
        h_grp[q][2] = dec_pack_bf16x2_rne(n2[0], n2[1]);
        h_grp[q][3] = dec_pack_bf16x2_rne(n3[0], n3[1]);
        DecF2 acc = dec_pk_mul_f32(n0, DecF2{q0[0], q0[1]});
        acc = dec_pk_fma_f32(n1, DecF2{q0[2], q0[3]}, acc);
        acc = dec_pk_fma_f32(n2, DecF2{q1[0], q1[1]}, acc);
        acc = dec_pk_fma_f32(n3, DecF2{q1[2], q1[3]}, acc);
        pq_sum[q] = acc[0] + acc[1];
    }
}

template <int kQuads>
__device__ __forceinline__ void fwd_decode_vfirst_bf16_compute_store(
    DecU4Aligned4 (&h_raw)[kQuads],
    const std::uint32_t* vp,
    std::uint32_t* dst_u32,
    DecF4 q0, DecF4 q1,
    DecF4 k0, DecF4 k1,
    float alpha, float beta,
    float (&pq_out)[kQuads]) {
#pragma clang fp contract(off)
    static_assert(kQuads == 1 || kQuads == 2 || kQuads == 4);
    const DecF2 a2{alpha, alpha};
    if constexpr (kQuads == 4) {
        float pq0[2], pq1[2];
        fwd_decode_vfirst_bf16_group_inplace<2>(
            h_raw + 0, vp + 0, q0, q1, k0, k1, a2, alpha, beta, pq0);
        dec_store_bf16_quad_slc_off<0>(dst_u32, h_raw[0]);
        dec_store_bf16_quad_slc_off<1024>(dst_u32, h_raw[1]);
        fwd_decode_vfirst_bf16_group_inplace<2>(
            h_raw + 2, vp + 4, q0, q1, k0, k1, a2, alpha, beta, pq1);
        dec_store_bf16_quad_slc_off<2048>(dst_u32, h_raw[2]);
        dec_store_bf16_quad_slc_off<3072>(dst_u32, h_raw[3]);
        pq_out[0] = pq0[0];
        pq_out[1] = pq0[1];
        pq_out[2] = pq1[0];
        pq_out[3] = pq1[1];
    } else {
        fwd_decode_vfirst_bf16_group_inplace<kQuads>(
            h_raw, vp, q0, q1, k0, k1, a2, alpha, beta, pq_out);
        if constexpr (kQuads >= 1) dec_store_bf16_quad_slc_off<0>(dst_u32, h_raw[0]);
        if constexpr (kQuads >= 2) dec_store_bf16_quad_slc_off<1024>(dst_u32, h_raw[1]);
    }
}

#endif  // defined(__gfx936__) || defined(__gfx938__)

}  // namespace flashqla::gfx938::decode::detail

#endif  // FLASHQLA_GFX938_DECODE_IMPL
