// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// FlashQLA gfx938/gfx936 Chunk-32 Backward module contract & shared device helpers.
//
// Architecture target: wave64, 4 SIMD/CU, 64 KiB LDS/CU, 768 VGPR/SIMD,
// LDS <= 32 KiB/block (>= 2 CTAs/CU), 0 VGPR/SGPR spill, 0 private scratch,
// 0 unsupported ISA, portable gfx936 with #if defined(__gfx938__) native fast paths.

#pragma once

#include "ops/gdn/gfx936-gfx938/gdn_internal_api.h"
#include "ops/gdn/gfx936-gfx938/arch_dispatch.h"
#include "ops/gdn/gfx936-gfx938/primitives_gfx938.h"

#include <cstddef>
#include <cstdint>

namespace flashqla::gfx938::bwd {

// ============================================================================
// Public Module Entrypoints (called by src/gfx938/flash_gfx938_api.cpp)
// ============================================================================

std::size_t query_bwd_workspace_bytes(
    const FlashQlaBwdParams& params,
    const FlashQlaBwdCkpt* ckpt,
    int use_qk_l2norm,
    const float* cp_h0_ptr,
    std::size_t cp_h0_bytes);

int validate_bwd(
    const FlashQlaBwdParams& params,
    const FlashQlaBwdCkpt* ckpt,
    int use_qk_l2norm,
    float l2norm_eps,
    const float* cp_h0_ptr,
    std::size_t cp_h0_bytes);

int launch_bwd(
    const FlashQlaBwdParams& params,
    const FlashQlaBwdCkpt* ckpt,
    int use_qk_l2norm,
    float l2norm_eps,
    const float* cp_h0_ptr,
    std::size_t cp_h0_bytes,
    bool default_zero_scale,
    hipStream_t stream);

// ============================================================================
// Shared Device Helpers for Backward Kernels (portable gfx936 & gfx938)
// ============================================================================
namespace detail {

inline constexpr float kLog2E = 1.4426950408889634F;

// Pure VALU bit-mask helpers (1-op v_bfi_b32, 0 v_cmp, 0 SGPR VCC masks).
__device__ __forceinline__ std::uint32_t bfi_u32(
    std::uint32_t m, std::uint32_t t, std::uint32_t f) {
#if defined(__HIP_DEVICE_COMPILE__)
    std::uint32_t out;
    asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(out) : "v"(m), "v"(t), "v"(f));
    return out;
#else
    return (m & t) | (~m & f);
#endif
}

__device__ __forceinline__ std::uint32_t mask_gt_i32(int a, int b) {
    return static_cast<std::uint32_t>(static_cast<std::int32_t>(b - a) >> 31);
}

__device__ __forceinline__ std::uint32_t mask_eq_i32(int a, int b) {
    const std::uint32_t d = static_cast<std::uint32_t>(a ^ b);
    return ~static_cast<std::uint32_t>(static_cast<std::int32_t>(d | (0u - d)) >> 31);
}

__device__ __forceinline__ float f32_mask(std::uint32_t m, float x) {
    return __uint_as_float(m & __float_as_uint(x));
}

__device__ __forceinline__ float f32_sel(std::uint32_t m, float t, float f) {
    return __uint_as_float(bfi_u32(m, __float_as_uint(t), __float_as_uint(f)));
}

// Wave-uniform 64-bit value broadcast.
__device__ __forceinline__ std::int64_t readfirstlane_i64(std::int64_t v) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::uint64_t u = static_cast<std::uint64_t>(v);
    const std::uint32_t lo = static_cast<std::uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<int>(u & 0xFFFFFFFFull)));
    const std::uint32_t hi = static_cast<std::uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32)));
    return static_cast<std::int64_t>((static_cast<std::uint64_t>(hi) << 32) | lo);
#else
    return v;
#endif
}

// Convert 4 values between plain gfx936 MMAC C jump layout (col = j*4 + g)
// and contiguous layout (col = g*4 + k) via 2-stage butterfly (12 v_bfi + 2 ds_swizzle + 2 ds_bpermute, 1 addr VGPR).
__device__ __forceinline__ void jump_to_contig_u32x4(
    std::uint32_t u0, std::uint32_t u1, std::uint32_t u2, std::uint32_t u3,
    int r, int g,
    std::uint32_t& q0, std::uint32_t& q1, std::uint32_t& q2, std::uint32_t& q3) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t ug = static_cast<std::uint32_t>(g);
    const std::uint32_t m0 = 0u - (ug & 1u);
    const std::uint32_t m1 = 0u - ((ug >> 1) & 1u);
    // Stage 1: swap bit 0 of g via 0-addr ds_swizzle(lane ^ 16)
    const std::uint32_t s0 = bfi_u32(m0, u0, u1);
    const std::uint32_t s1 = bfi_u32(m0, u2, u3);
    const std::uint32_t t0 = static_cast<std::uint32_t>(
        __builtin_amdgcn_ds_swizzle(static_cast<int>(s0), 0x401F));
    const std::uint32_t t1 = static_cast<std::uint32_t>(
        __builtin_amdgcn_ds_swizzle(static_cast<int>(s1), 0x401F));
    const std::uint32_t a0 = bfi_u32(m0, t0, u0);
    const std::uint32_t a1 = bfi_u32(m0, u1, t0);
    const std::uint32_t a2 = bfi_u32(m0, t1, u2);
    const std::uint32_t a3 = bfi_u32(m0, u3, t1);
    // Stage 2: swap bit 1 of g via ds_bpermute(lane ^ 32)
    const int addr2 = (((g ^ 2) << 4) | r) << 2;
    const std::uint32_t p0 = bfi_u32(m1, a0, a2);
    const std::uint32_t p1 = bfi_u32(m1, a1, a3);
    const std::uint32_t w0 = static_cast<std::uint32_t>(
        __builtin_amdgcn_ds_bpermute(addr2, static_cast<int>(p0)));
    const std::uint32_t w1 = static_cast<std::uint32_t>(
        __builtin_amdgcn_ds_bpermute(addr2, static_cast<int>(p1)));
    q0 = bfi_u32(m1, w0, a0);
    q1 = bfi_u32(m1, w1, a1);
    q2 = bfi_u32(m1, a2, w0);
    q3 = bfi_u32(m1, a3, w1);
#else
    (void)r; (void)g;
    q0 = u0; q1 = u1; q2 = u2; q3 = u3;
#endif
}

__device__ __forceinline__ prim::vec4_fp32 jump_to_contig_f32x4(
    prim::vec4_fp32 c, int r, int g) {
    std::uint32_t q0, q1, q2, q3;
    jump_to_contig_u32x4(
        __float_as_uint(c[0]), __float_as_uint(c[1]),
        __float_as_uint(c[2]), __float_as_uint(c[3]),
        r, g, q0, q1, q2, q3);
    return prim::vec4_fp32{
        __uint_as_float(q0), __uint_as_float(q1),
        __uint_as_float(q2), __uint_as_float(q3)};
}

// Branchless exact IEEE-754 RNE FP32 -> BF16 (1-op v_cvt_bf16_f32 on gfx938, branchless bit RNE on gfx936).
__device__ __forceinline__ std::uint16_t bf16_rne(float f) {
#if defined(__gfx938__)
    return prim::f32_to_bf16_rne(f);
#else
    const std::uint32_t u = __float_as_uint(f);
    const std::uint32_t is_nan_m =
        static_cast<std::uint32_t>(static_cast<std::int32_t>(0x7F800000u - (u & 0x7FFFFFFFu)) >> 31);
    const std::uint32_t rne = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    const std::uint32_t qnan = (u >> 16) | 0x0040u;
    return static_cast<std::uint16_t>(bfi_u32(is_nan_m, qnan, rne));
#endif
}

__device__ __forceinline__ std::uint16_t bf16_rne_fast(float f) {
#if defined(__gfx938__)
    return prim::f32_to_bf16_fast(f);
#else
    const std::uint32_t u = __float_as_uint(f);
    return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
#endif
}

__device__ __forceinline__ std::uint32_t bf16_rne_hi16(float f) {
    const std::uint32_t u = __float_as_uint(f);
    return u + 0x7FFFu + ((u >> 16) & 1u);
}

__device__ __forceinline__ prim::vec4_bf16 pack_f32x4_bf16(prim::vec4_fp32 x) {
#if defined(__gfx938__)
    return prim::vec4_bf16{
        bf16_rne_fast(x[0]), bf16_rne_fast(x[1]),
        bf16_rne_fast(x[2]), bf16_rne_fast(x[3])};
#elif defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t p0 = __builtin_amdgcn_perm(bf16_rne_hi16(x[1]), bf16_rne_hi16(x[0]), 0x07060302u);
    const std::uint32_t p1 = __builtin_amdgcn_perm(bf16_rne_hi16(x[3]), bf16_rne_hi16(x[2]), 0x07060302u);
    prim::vec4_bf16 out{};
    const prim::vec2_uint uv{p0, p1};
    __builtin_memcpy(&out, &uv, 8u);
    return out;
#else
    return prim::vec4_bf16{
        bf16_rne_fast(x[0]), bf16_rne_fast(x[1]),
        bf16_rne_fast(x[2]), bf16_rne_fast(x[3])};
#endif
}

__device__ __forceinline__ prim::vec4_fp32 unpack_bf16x4_f32(prim::vec4_bf16 x) {
    prim::vec2_uint uv{};
    __builtin_memcpy(&uv, &x, 8u);
    return prim::vec4_fp32{
        __uint_as_float(uv[0] << 16),
        __uint_as_float(uv[0] & 0xFFFF0000u),
        __uint_as_float(uv[1] << 16),
        __uint_as_float(uv[1] & 0xFFFF0000u)};
}

// Hardware packed FP32x2 VALU helpers (2x FP32 throughput on both gfx936 and gfx938).
__device__ __forceinline__ prim::vec2_fp32 pk_mul_f32(prim::vec2_fp32 a, prim::vec2_fp32 b) {
#if defined(__gfx936__) || defined(__gfx938__)
    prim::vec2_fp32 out;
    asm("v_pk_mul_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
#else
    return prim::vec2_fp32{a[0] * b[0], a[1] * b[1]};
#endif
}

__device__ __forceinline__ prim::vec2_fp32 pk_fma_f32(
    prim::vec2_fp32 a, prim::vec2_fp32 b, prim::vec2_fp32 c) {
#if defined(__gfx936__) || defined(__gfx938__)
    prim::vec2_fp32 out;
    asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
#else
    return prim::vec2_fp32{fmaf(a[0], b[0], c[0]), fmaf(a[1], b[1], c[1])};
#endif
}

__device__ __forceinline__ prim::vec2_fp32 pk_add_f32(
    prim::vec2_fp32 a, prim::vec2_fp32 b) {
#if defined(__gfx936__) || defined(__gfx938__)
    prim::vec2_fp32 out;
    asm("v_pk_add_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
#else
    return prim::vec2_fp32{a[0] + b[0], a[1] + b[1]};
#endif
}

__device__ __forceinline__ prim::vec4_fp32 pk_mul4_s(prim::vec4_fp32 a, prim::vec2_fp32 s2) {
    const prim::vec2_fp32 lo = pk_mul_f32(prim::vec2_fp32{a[0], a[1]}, s2);
    const prim::vec2_fp32 hi = pk_mul_f32(prim::vec2_fp32{a[2], a[3]}, s2);
    return prim::vec4_fp32{lo[0], lo[1], hi[0], hi[1]};
}

__device__ __forceinline__ prim::vec4_fp32 pk_fma4_s(
    prim::vec4_fp32 a, prim::vec2_fp32 s2, prim::vec4_fp32 c) {
    const prim::vec2_fp32 lo = pk_fma_f32(prim::vec2_fp32{a[0], a[1]}, s2, prim::vec2_fp32{c[0], c[1]});
    const prim::vec2_fp32 hi = pk_fma_f32(prim::vec2_fp32{a[2], a[3]}, s2, prim::vec2_fp32{c[2], c[3]});
    return prim::vec4_fp32{lo[0], lo[1], hi[0], hi[1]};
}

__device__ __forceinline__ prim::vec4_fp32 pk_add4(prim::vec4_fp32 a, prim::vec4_fp32 b) {
    const prim::vec2_fp32 lo = pk_add_f32(prim::vec2_fp32{a[0], a[1]}, prim::vec2_fp32{b[0], b[1]});
    const prim::vec2_fp32 hi = pk_add_f32(prim::vec2_fp32{a[2], a[3]}, prim::vec2_fp32{b[2], b[3]});
    return prim::vec4_fp32{lo[0], lo[1], hi[0], hi[1]};
}

__device__ __forceinline__ prim::vec4_fp32 pk_sub4(prim::vec4_fp32 a, prim::vec4_fp32 b) {
    const prim::vec2_fp32 neg1{-1.0F, -1.0F};
    return pk_fma4_s(b, neg1, a);
}

// Arch-specialized MMAC 16x16x16 BF16:
//   - gfx938: native Lit=1 outputs contiguous C[i] = (r, g*4 + i) -> ZERO shuffles!
//   - gfx936: standard jump C[i] = (r, g + 4*i) -> finalized by mmac_to_contig_f32x4.
__device__ __forceinline__ prim::vec4_fp32 mmac_bf16(
    prim::vec4_bf16 a, prim::vec4_bf16 b, prim::vec4_fp32 c) {
#if defined(__gfx938__)
    prim::vec4_fp32 out = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(a, b, c);
#else
    prim::vec4_fp32 out = prim::mmac_f32_16x16x16_bf16(a, b, c);
#endif
#if defined(__HIP_DEVICE_COMPILE__)
    // Cross-lane MMAC must never be sunk by LLVM into subsequent divergent EXEC branches.
    asm volatile("" : "+v"(out));
#endif
    return out;
}

__device__ __forceinline__ prim::vec4_fp32 mmac_to_contig_f32x4(
    prim::vec4_fp32 c, int r, int g) {
#if defined(__gfx938__)
    (void)r; (void)g;
    return c;
#else
    return jump_to_contig_f32x4(c, r, g);
#endif
}

__device__ __forceinline__ int mmac_col_in_tile16(int g, int j) {
#if defined(__gfx938__)
    return g * 4 + j;
#else
    return j * 4 + g;
#endif
}

__device__ __forceinline__ void mmac_2x_f32x4_to_contig_bf16x4(
    prim::vec4_fp32 a,
    prim::vec4_fp32 b,
    int r,
    int g,
    prim::vec4_bf16& out_a,
    prim::vec4_bf16& out_b) {
#if defined(__gfx938__)
    (void)r; (void)g;
    out_a = pack_f32x4_bf16(a);
    out_b = pack_f32x4_bf16(b);
#elif defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t u0 = __builtin_amdgcn_perm(bf16_rne_hi16(b[0]), bf16_rne_hi16(a[0]), 0x07060302u);
    const std::uint32_t u1 = __builtin_amdgcn_perm(bf16_rne_hi16(b[1]), bf16_rne_hi16(a[1]), 0x07060302u);
    const std::uint32_t u2 = __builtin_amdgcn_perm(bf16_rne_hi16(b[2]), bf16_rne_hi16(a[2]), 0x07060302u);
    const std::uint32_t u3 = __builtin_amdgcn_perm(bf16_rne_hi16(b[3]), bf16_rne_hi16(a[3]), 0x07060302u);
    std::uint32_t q0, q1, q2, q3;
    jump_to_contig_u32x4(u0, u1, u2, u3, r, g, q0, q1, q2, q3);
    const prim::vec2_uint au{
        __builtin_amdgcn_perm(q1, q0, 0x05040100u),
        __builtin_amdgcn_perm(q3, q2, 0x05040100u)};
    const prim::vec2_uint bu{
        __builtin_amdgcn_perm(q1, q0, 0x07060302u),
        __builtin_amdgcn_perm(q3, q2, 0x07060302u)};
    __builtin_memcpy(&out_a, &au, 8u);
    __builtin_memcpy(&out_b, &bu, 8u);
#else
    const std::uint32_t u0 = static_cast<std::uint32_t>(bf16_rne_fast(a[0])) |
                             (static_cast<std::uint32_t>(bf16_rne_fast(b[0])) << 16);
    const std::uint32_t u1 = static_cast<std::uint32_t>(bf16_rne_fast(a[1])) |
                             (static_cast<std::uint32_t>(bf16_rne_fast(b[1])) << 16);
    const std::uint32_t u2 = static_cast<std::uint32_t>(bf16_rne_fast(a[2])) |
                             (static_cast<std::uint32_t>(bf16_rne_fast(b[2])) << 16);
    const std::uint32_t u3 = static_cast<std::uint32_t>(bf16_rne_fast(a[3])) |
                             (static_cast<std::uint32_t>(bf16_rne_fast(b[3])) << 16);
    std::uint32_t q0, q1, q2, q3;
    jump_to_contig_u32x4(u0, u1, u2, u3, r, g, q0, q1, q2, q3);
    out_a = prim::vec4_bf16{
        static_cast<unsigned short>(q0 & 0xFFFFu),
        static_cast<unsigned short>(q1 & 0xFFFFu),
        static_cast<unsigned short>(q2 & 0xFFFFu),
        static_cast<unsigned short>(q3 & 0xFFFFu)};
    out_b = prim::vec4_bf16{
        static_cast<unsigned short>(q0 >> 16),
        static_cast<unsigned short>(q1 >> 16),
        static_cast<unsigned short>(q2 >> 16),
        static_cast<unsigned short>(q3 >> 16)};
#endif
}

// 2-term BF16 split (hi + lo, ~14-bit mantissa) for accurate ill-conditioned triangular solve.
__device__ __forceinline__ void split_f32x4_bf16(
    prim::vec4_fp32 x, prim::vec4_bf16& hi, prim::vec4_bf16& lo) {
#pragma clang fp contract(off)
    const std::uint16_t h0 = bf16_rne(x[0]);
    const std::uint16_t h1 = bf16_rne(x[1]);
    const std::uint16_t h2 = bf16_rne(x[2]);
    const std::uint16_t h3 = bf16_rne(x[3]);
    hi = prim::vec4_bf16{h0, h1, h2, h3};
    const float d0 = ((h0 & 0x7FFFu) < 0x7F80u) ? (x[0] - prim::bf16_to_f32(h0)) : 0.0F;
    const float d1 = ((h1 & 0x7FFFu) < 0x7F80u) ? (x[1] - prim::bf16_to_f32(h1)) : 0.0F;
    const float d2 = ((h2 & 0x7FFFu) < 0x7F80u) ? (x[2] - prim::bf16_to_f32(h2)) : 0.0F;
    const float d3 = ((h3 & 0x7FFFu) < 0x7F80u) ? (x[3] - prim::bf16_to_f32(h3)) : 0.0F;
    lo = prim::vec4_bf16{bf16_rne(d0), bf16_rne(d1), bf16_rne(d2), bf16_rne(d3)};
}

// Inclusive prefix sum across lanes 0..31 in wave64.
__device__ __forceinline__ float scan_prefix_32(float x, int lane) {
#pragma clang fp contract(off)
#if defined(__HIP_DEVICE_COMPILE__)
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x111, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x112, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x114, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x118, 15, 15, true));
    const float row0_sum = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 15));
    return x + f32_mask(mask_gt_i32(lane, 15), row0_sum);
#else
    (void)lane;
    return x;
#endif
}

// Inclusive reverse suffix sum across lanes 0..31 in wave64: out[t] = sum_{i=t}^{31} x[i].
__device__ __forceinline__ float scan_suffix_32(float x, int lane) {
#pragma clang fp contract(off)
#if defined(__HIP_DEVICE_COMPILE__)
    // Reverse lanes 0..31 via bpermute, run prefix scan, reverse back (exact FP32 order).
    const int rev_lane = 31 - (lane & 31);
    const float xr = prim::bpermute_f32(x, rev_lane);
    const float ps = scan_prefix_32(xr, lane);
    return prim::bpermute_f32(ps, rev_lane);
#else
    (void)lane;
    return x;
#endif
}

}  // namespace detail
}  // namespace flashqla::gfx938::bwd
