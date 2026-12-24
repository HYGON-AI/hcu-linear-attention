// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// FlashQLA gfx938/gfx936 RMSNormGated (BF16 + per-token dynamic FP8) module.

#define FLASHQLA_GFX938_DECODE_IMPL
#include "ops/gdn/gfx936-gfx938/decode_gfx938.h"

#include <cmath>
#include <cstdint>

namespace flashqla::gfx938::decode {
namespace {

using namespace flashqla::gfx938::decode::detail;

#if defined(__gfx936__) || defined(__gfx938__)

using U4Vec = std::uint32_t __attribute__((ext_vector_type(4)));
using F4Vec = float __attribute__((ext_vector_type(4)));
using ConstGlobalU4 = const __attribute__((address_space(1))) U4Vec;
using GlobalU4 = __attribute__((address_space(1))) U4Vec;
using ConstGlobalF4 = const __attribute__((address_space(1))) F4Vec;
using GlobalF32 = __attribute__((address_space(1))) float;

__device__ __forceinline__ float decode_bf16_lo(std::uint32_t packed) {
    return __uint_as_float(packed << 16);
}

__device__ __forceinline__ float decode_bf16_hi(std::uint32_t packed) {
    return __uint_as_float(packed & 0xffff0000u);
}

// Fast exact FP8 RNE conversion for values already clamped to [-fp8_max, +fp8_max].
template <bool IsFnuz>
__device__ __forceinline__ std::uint32_t f32_clamped_to_fp8_rne(float v) {
    const std::uint32_t u = __float_as_uint(v);
    const std::uint32_t sign = (u >> 24) & 0x80u;
    const std::uint32_t au = u & 0x7fffffffu;
    if constexpr (!IsFnuz) {
        // IEEE OCP float8_e4m3fn: bias=7, max=448.0 (0x7e)
        const std::uint32_t sub_mag = __float_as_uint(__uint_as_float(au) + 16384.0F) - 0x46800000u;
        const std::uint32_t rounded = au + 0x0007ffffu + ((au >> 20) & 1u);
        const std::uint32_t norm_mag = (rounded - (120u << 23)) >> 20;
        const std::uint32_t mag = (au < 0x3c800000u) ? sub_mag : norm_mag;
        return sign | mag;
    } else {
        // float8_e4m3fnuz: bias=8, max=240.0 (0x7f), no -0.0
        const std::uint32_t sub_mag = __float_as_uint(__uint_as_float(au) + 8192.0F) - 0x46000000u;
        const std::uint32_t rounded = au + 0x0007ffffu + ((au >> 20) & 1u);
        const std::uint32_t norm_mag = (rounded - (119u << 23)) >> 20;
        const std::uint32_t mag = (au < 0x3c000000u) ? sub_mag : norm_mag;
        return (mag == 0u) ? 0u : (sign | mag);
    }
}

__device__ __forceinline__ void load_weight8_rt(
    const void* w_ptr, std::int64_t w_off, bool w_is_fp32, float (&w)[8]) {
    if (w_is_fp32) {
        const auto* wf = static_cast<const float*>(w_ptr) + w_off;
        const F4Vec w0 = *((ConstGlobalF4*)(wf + 0));
        const F4Vec w1 = *((ConstGlobalF4*)(wf + 4));
        w[0] = w0[0]; w[1] = w0[1]; w[2] = w0[2]; w[3] = w0[3];
        w[4] = w1[0]; w[5] = w1[1]; w[6] = w1[2]; w[7] = w1[3];
    } else {
        const auto* wb = static_cast<const std::uint16_t*>(w_ptr) + w_off;
        const U4Vec v0 = *((ConstGlobalU4*)(wb));
        w[0] = decode_bf16_lo(v0[0]); w[1] = decode_bf16_hi(v0[0]);
        w[2] = decode_bf16_lo(v0[1]); w[3] = decode_bf16_hi(v0[1]);
        w[4] = decode_bf16_lo(v0[2]); w[5] = decode_bf16_hi(v0[2]);
        w[6] = decode_bf16_lo(v0[3]); w[7] = decode_bf16_hi(v0[3]);
    }
}

// 16 lanes/head (8 BF16/lane) for BF16 output: streaming 16B loads + slc 16B stores, 0 LDS, 0 barriers.
template <bool HasZ, bool WIsFp32, bool NormBeforeGate>
__device__ __forceinline__ void compute_head128_8elems(
    const std::uint16_t* x_ptr,
    const std::uint16_t* z_ptr,
    const void* w_ptr,
    int h,
    int sl,
    int lane,
    bool w_shared,
    float eps,
    float (&y)[8]) {
    const std::int64_t off = static_cast<std::int64_t>(h) * 128LL + static_cast<std::int64_t>(sl) * 8LL;
    const std::int64_t w_off = w_shared ? (static_cast<std::int64_t>(sl) * 8LL) : off;

    const U4Vec xv = __builtin_nontemporal_load((ConstGlobalU4*)(x_ptr + off));
    F4Vec wf0{}, wf1{};
    U4Vec wb0{};
    if constexpr (WIsFp32) {
        const auto* wf = static_cast<const float*>(w_ptr) + w_off;
        wf0 = *((ConstGlobalF4*)(wf + 0));
        wf1 = *((ConstGlobalF4*)(wf + 4));
    } else {
        const auto* wb = static_cast<const std::uint16_t*>(w_ptr) + w_off;
        wb0 = *((ConstGlobalU4*)(wb));
    }
    U4Vec zv{};
    if constexpr (HasZ) {
        zv = __builtin_nontemporal_load((ConstGlobalU4*)(z_ptr + off));
    }

    const DecF2 x0 = dec_decode_bf16x2(xv[0]);
    const DecF2 x1 = dec_decode_bf16x2(xv[1]);
    const DecF2 x2 = dec_decode_bf16x2(xv[2]);
    const DecF2 x3 = dec_decode_bf16x2(xv[3]);

    DecF2 w0, w1, w2, w3;
    if constexpr (WIsFp32) {
        w0 = DecF2{wf0[0], wf0[1]};
        w1 = DecF2{wf0[2], wf0[3]};
        w2 = DecF2{wf1[0], wf1[1]};
        w3 = DecF2{wf1[2], wf1[3]};
    } else {
        w0 = dec_decode_bf16x2(wb0[0]);
        w1 = dec_decode_bf16x2(wb0[1]);
        w2 = dec_decode_bf16x2(wb0[2]);
        w3 = dec_decode_bf16x2(wb0[3]);
    }

    if constexpr (HasZ && NormBeforeGate) {
        // Compute RMSNorm(x) FIRST while zv is still in flight from HBM!
        DecF2 sq = dec_pk_mul_f32(x0, x0);
        sq = dec_pk_fma_f32(x1, x1, sq);
        sq = dec_pk_fma_f32(x2, x2, sq);
        sq = dec_pk_fma_f32(x3, x3, sq);
        const float sum_sq = dec_sum16_lanes(sq[0] + sq[1], lane);
        const float rstd = dec_rsqrt_exact(fmaf(sum_sq, 1.0F / 128.0F, eps));
        const DecF2 r2{rstd, rstd};
        const DecF2 xw0 = dec_pk_mul_f32(dec_pk_mul_f32(x0, r2), w0);
        const DecF2 xw1 = dec_pk_mul_f32(dec_pk_mul_f32(x1, r2), w1);
        const DecF2 xw2 = dec_pk_mul_f32(dec_pk_mul_f32(x2, r2), w2);
        const DecF2 xw3 = dec_pk_mul_f32(dec_pk_mul_f32(x3, r2), w3);
        const DecF2 g0 = dec_silu_f32x2(dec_decode_bf16x2(zv[0]));
        const DecF2 g1 = dec_silu_f32x2(dec_decode_bf16x2(zv[1]));
        const DecF2 g2 = dec_silu_f32x2(dec_decode_bf16x2(zv[2]));
        const DecF2 g3 = dec_silu_f32x2(dec_decode_bf16x2(zv[3]));
        const DecF2 y0 = dec_pk_mul_f32(xw0, g0);
        const DecF2 y1 = dec_pk_mul_f32(xw1, g1);
        const DecF2 y2 = dec_pk_mul_f32(xw2, g2);
        const DecF2 y3 = dec_pk_mul_f32(xw3, g3);
        y[0] = y0[0]; y[1] = y0[1]; y[2] = y1[0]; y[3] = y1[1];
        y[4] = y2[0]; y[5] = y2[1]; y[6] = y3[0]; y[7] = y3[1];
    } else if constexpr (HasZ && !NormBeforeGate) {
        const DecF2 g0 = dec_silu_f32x2(dec_decode_bf16x2(zv[0]));
        const DecF2 g1 = dec_silu_f32x2(dec_decode_bf16x2(zv[1]));
        const DecF2 g2 = dec_silu_f32x2(dec_decode_bf16x2(zv[2]));
        const DecF2 g3 = dec_silu_f32x2(dec_decode_bf16x2(zv[3]));
        const DecF2 xg0 = dec_pk_mul_f32(x0, g0);
        const DecF2 xg1 = dec_pk_mul_f32(x1, g1);
        const DecF2 xg2 = dec_pk_mul_f32(x2, g2);
        const DecF2 xg3 = dec_pk_mul_f32(x3, g3);
        DecF2 sq = dec_pk_mul_f32(xg0, xg0);
        sq = dec_pk_fma_f32(xg1, xg1, sq);
        sq = dec_pk_fma_f32(xg2, xg2, sq);
        sq = dec_pk_fma_f32(xg3, xg3, sq);
        const float sum_sq = dec_sum16_lanes(sq[0] + sq[1], lane);
        const float rstd = dec_rsqrt_exact(fmaf(sum_sq, 1.0F / 128.0F, eps));
        const DecF2 r2{rstd, rstd};
        const DecF2 y0 = dec_pk_mul_f32(dec_pk_mul_f32(xg0, r2), w0);
        const DecF2 y1 = dec_pk_mul_f32(dec_pk_mul_f32(xg1, r2), w1);
        const DecF2 y2 = dec_pk_mul_f32(dec_pk_mul_f32(xg2, r2), w2);
        const DecF2 y3 = dec_pk_mul_f32(dec_pk_mul_f32(xg3, r2), w3);
        y[0] = y0[0]; y[1] = y0[1]; y[2] = y1[0]; y[3] = y1[1];
        y[4] = y2[0]; y[5] = y2[1]; y[6] = y3[0]; y[7] = y3[1];
    } else {
        DecF2 sq = dec_pk_mul_f32(x0, x0);
        sq = dec_pk_fma_f32(x1, x1, sq);
        sq = dec_pk_fma_f32(x2, x2, sq);
        sq = dec_pk_fma_f32(x3, x3, sq);
        const float sum_sq = dec_sum16_lanes(sq[0] + sq[1], lane);
        const float rstd = dec_rsqrt_exact(fmaf(sum_sq, 1.0F / 128.0F, eps));
        const DecF2 r2{rstd, rstd};
        const DecF2 y0 = dec_pk_mul_f32(dec_pk_mul_f32(x0, r2), w0);
        const DecF2 y1 = dec_pk_mul_f32(dec_pk_mul_f32(x1, r2), w1);
        const DecF2 y2 = dec_pk_mul_f32(dec_pk_mul_f32(x2, r2), w2);
        const DecF2 y3 = dec_pk_mul_f32(dec_pk_mul_f32(x3, r2), w3);
        y[0] = y0[0]; y[1] = y0[1]; y[2] = y1[0]; y[3] = y1[1];
        y[4] = y2[0]; y[5] = y2[1]; y[6] = y3[0]; y[7] = y3[1];
    }
}

template <bool HasZ, bool WIsFp32, bool NormBeforeGate>
__global__ __launch_bounds__(256, 8)
void rmsnorm_gated_bf16_d128_kernel(
    const std::uint16_t* __restrict__ x_base,
    const std::uint16_t* __restrict__ z_base,
    const void* __restrict__ w_ptr,
    std::uint16_t* __restrict__ y_base,
    std::int64_t num_rows,
    int num_heads,
    int flags,
    float eps,
    std::int64_t x_stride,
    std::int64_t z_stride,
    std::int64_t y_stride) {
#pragma clang fp contract(off)
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= num_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 63;
    const int sg = tid >> 4;  // 0..15 heads per CTA
    const int sl = tid & 15;  // 0..15 lanes per head (8 BF16 each)
    const int h = static_cast<int>(blockIdx.y) * 16 + sg;
    if (h >= num_heads) return;

    const int uflags = dec_readfirstlane_i32(flags);
    const bool w_shared = (uflags & 2) != 0;
    const std::uint16_t* const x_row = x_base + row * x_stride;
    const std::uint16_t* const z_row = HasZ ? (z_base + row * z_stride) : nullptr;
    std::uint16_t* const y_row = y_base + row * y_stride;

    float y[8];
    compute_head128_8elems<HasZ, WIsFp32, NormBeforeGate>(
        x_row, z_row, w_ptr, h, sl, lane, w_shared, eps, y);
    const U4Vec out0{
        dec_pack_bf16x2_rne(y[0], y[1]),
        dec_pack_bf16x2_rne(y[2], y[3]),
        dec_pack_bf16x2_rne(y[4], y[5]),
        dec_pack_bf16x2_rne(y[6], y[7]),
    };
    const std::int64_t off = static_cast<std::int64_t>(h) * 128LL + static_cast<std::int64_t>(sl) * 8LL;
    const std::uint64_t y_addr = reinterpret_cast<std::uint64_t>(y_row + off);
    asm volatile("global_store_dwordx4 %0, %1, off slc" :: "v"(y_addr), "v"(out0) : "memory");
}

// 2-head software-pipelined kernel for num_heads % 32 == 0:
// Issues HBM loads for BOTH h0 and h1 before computing RMSNorm + SiLU(z) on h0, hiding
// HBM RTT behind the 16 quarter-rate transcendentals while halving CTA launch overhead!
template <bool HasZ, bool WIsFp32, bool NormBeforeGate>
__global__ __launch_bounds__(256, 8)
void rmsnorm_gated_bf16_d128_2h_kernel(
    const std::uint16_t* __restrict__ x_base,
    const std::uint16_t* __restrict__ z_base,
    const void* __restrict__ w_ptr,
    std::uint16_t* __restrict__ y_base,
    std::int64_t num_rows,
    int num_heads,
    int flags,
    float eps,
    std::int64_t x_stride,
    std::int64_t z_stride,
    std::int64_t y_stride) {
#pragma clang fp contract(off)
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= num_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 63;
    const int sg = tid >> 4;
    const int sl = tid & 15;
    const int h0 = static_cast<int>(blockIdx.y) * 32 + sg;
    const int h1 = h0 + 16;
    if (h1 >= num_heads) return;

    const int uflags = dec_readfirstlane_i32(flags);
    const bool w_shared = (uflags & 2) != 0;
    const std::uint16_t* const x_row = x_base + row * x_stride;
    const std::uint16_t* const z_row = HasZ ? (z_base + row * z_stride) : nullptr;
    std::uint16_t* const y_row = y_base + row * y_stride;

    const std::int64_t off0 = static_cast<std::int64_t>(h0) * 128LL + static_cast<std::int64_t>(sl) * 8LL;
    const std::int64_t off1 = off0 + 16LL * 128LL;
    const std::int64_t w_off0 = w_shared ? (static_cast<std::int64_t>(sl) * 8LL) : off0;
    const std::int64_t w_off1 = w_shared ? w_off0 : off1;

    // Issue BOTH heads' HBM loads concurrently!
    const U4Vec xv0 = __builtin_nontemporal_load((ConstGlobalU4*)(x_row + off0));
    const U4Vec xv1 = __builtin_nontemporal_load((ConstGlobalU4*)(x_row + off1));
    U4Vec zv0{}, zv1{};
    if constexpr (HasZ) {
        zv0 = __builtin_nontemporal_load((ConstGlobalU4*)(z_row + off0));
        zv1 = __builtin_nontemporal_load((ConstGlobalU4*)(z_row + off1));
    }

    auto eval_store = [&](U4Vec xv, U4Vec zv, std::int64_t w_off, std::int64_t y_off) {
        F4Vec wf0{}, wf1{};
        U4Vec wb0{};
        if constexpr (WIsFp32) {
            const auto* wf = static_cast<const float*>(w_ptr) + w_off;
            wf0 = *((ConstGlobalF4*)(wf + 0));
            wf1 = *((ConstGlobalF4*)(wf + 4));
        } else {
            const auto* wb = static_cast<const std::uint16_t*>(w_ptr) + w_off;
            wb0 = *((ConstGlobalU4*)(wb));
        }
        const DecF2 x0 = dec_decode_bf16x2(xv[0]);
        const DecF2 x1 = dec_decode_bf16x2(xv[1]);
        const DecF2 x2 = dec_decode_bf16x2(xv[2]);
        const DecF2 x3 = dec_decode_bf16x2(xv[3]);
        DecF2 w0, w1, w2, w3;
        if constexpr (WIsFp32) {
            w0 = DecF2{wf0[0], wf0[1]}; w1 = DecF2{wf0[2], wf0[3]};
            w2 = DecF2{wf1[0], wf1[1]}; w3 = DecF2{wf1[2], wf1[3]};
        } else {
            w0 = dec_decode_bf16x2(wb0[0]); w1 = dec_decode_bf16x2(wb0[1]);
            w2 = dec_decode_bf16x2(wb0[2]); w3 = dec_decode_bf16x2(wb0[3]);
        }
        DecF2 y0, y1, y2, y3;
        if constexpr (HasZ && NormBeforeGate) {
            DecF2 sq = dec_pk_mul_f32(x0, x0);
            sq = dec_pk_fma_f32(x1, x1, sq);
            sq = dec_pk_fma_f32(x2, x2, sq);
            sq = dec_pk_fma_f32(x3, x3, sq);
            const float sum_sq = dec_sum16_lanes(sq[0] + sq[1], lane);
            const float rstd = dec_rsqrt_exact(fmaf(sum_sq, 1.0F / 128.0F, eps));
            const DecF2 r2{rstd, rstd};
            const DecF2 xw0 = dec_pk_mul_f32(dec_pk_mul_f32(x0, r2), w0);
            const DecF2 xw1 = dec_pk_mul_f32(dec_pk_mul_f32(x1, r2), w1);
            const DecF2 xw2 = dec_pk_mul_f32(dec_pk_mul_f32(x2, r2), w2);
            const DecF2 xw3 = dec_pk_mul_f32(dec_pk_mul_f32(x3, r2), w3);
            const DecF2 g0 = dec_silu_f32x2(dec_decode_bf16x2(zv[0]));
            const DecF2 g1 = dec_silu_f32x2(dec_decode_bf16x2(zv[1]));
            const DecF2 g2 = dec_silu_f32x2(dec_decode_bf16x2(zv[2]));
            const DecF2 g3 = dec_silu_f32x2(dec_decode_bf16x2(zv[3]));
            y0 = dec_pk_mul_f32(xw0, g0); y1 = dec_pk_mul_f32(xw1, g1);
            y2 = dec_pk_mul_f32(xw2, g2); y3 = dec_pk_mul_f32(xw3, g3);
        } else if constexpr (HasZ && !NormBeforeGate) {
            const DecF2 g0 = dec_silu_f32x2(dec_decode_bf16x2(zv[0]));
            const DecF2 g1 = dec_silu_f32x2(dec_decode_bf16x2(zv[1]));
            const DecF2 g2 = dec_silu_f32x2(dec_decode_bf16x2(zv[2]));
            const DecF2 g3 = dec_silu_f32x2(dec_decode_bf16x2(zv[3]));
            const DecF2 xg0 = dec_pk_mul_f32(x0, g0); const DecF2 xg1 = dec_pk_mul_f32(x1, g1);
            const DecF2 xg2 = dec_pk_mul_f32(x2, g2); const DecF2 xg3 = dec_pk_mul_f32(x3, g3);
            DecF2 sq = dec_pk_mul_f32(xg0, xg0);
            sq = dec_pk_fma_f32(xg1, xg1, sq);
            sq = dec_pk_fma_f32(xg2, xg2, sq);
            sq = dec_pk_fma_f32(xg3, xg3, sq);
            const float sum_sq = dec_sum16_lanes(sq[0] + sq[1], lane);
            const float rstd = dec_rsqrt_exact(fmaf(sum_sq, 1.0F / 128.0F, eps));
            const DecF2 r2{rstd, rstd};
            y0 = dec_pk_mul_f32(dec_pk_mul_f32(xg0, r2), w0);
            y1 = dec_pk_mul_f32(dec_pk_mul_f32(xg1, r2), w1);
            y2 = dec_pk_mul_f32(dec_pk_mul_f32(xg2, r2), w2);
            y3 = dec_pk_mul_f32(dec_pk_mul_f32(xg3, r2), w3);
        } else {
            DecF2 sq = dec_pk_mul_f32(x0, x0);
            sq = dec_pk_fma_f32(x1, x1, sq);
            sq = dec_pk_fma_f32(x2, x2, sq);
            sq = dec_pk_fma_f32(x3, x3, sq);
            const float sum_sq = dec_sum16_lanes(sq[0] + sq[1], lane);
            const float rstd = dec_rsqrt_exact(fmaf(sum_sq, 1.0F / 128.0F, eps));
            const DecF2 r2{rstd, rstd};
            y0 = dec_pk_mul_f32(dec_pk_mul_f32(x0, r2), w0);
            y1 = dec_pk_mul_f32(dec_pk_mul_f32(x1, r2), w1);
            y2 = dec_pk_mul_f32(dec_pk_mul_f32(x2, r2), w2);
            y3 = dec_pk_mul_f32(dec_pk_mul_f32(x3, r2), w3);
        }
        const U4Vec out0{
            dec_pack_bf16x2_rne(y0[0], y0[1]),
            dec_pack_bf16x2_rne(y1[0], y1[1]),
            dec_pack_bf16x2_rne(y2[0], y2[1]),
            dec_pack_bf16x2_rne(y3[0], y3[1]),
        };
        const std::uint64_t y_addr = reinterpret_cast<std::uint64_t>(y_row + y_off);
        asm volatile("global_store_dwordx4 %0, %1, off slc" :: "v"(y_addr), "v"(out0) : "memory");
    };

    eval_store(xv0, zv0, w_off0, off0);
    eval_store(xv1, zv1, w_off1, off1);
}

template <bool HasZ>
__device__ __forceinline__ void compute_head128_16elems_fast(
    const std::uint16_t* x_ptr,
    const std::uint16_t* z_ptr,
    const void* w_ptr,
    int h,
    int sl,
    int lane,
    bool w_is_fp32,
    bool w_shared,
    bool norm_before_gate,
    float eps,
    float (&y)[16]) {
    const std::int64_t off = static_cast<std::int64_t>(h) * 128LL + static_cast<std::int64_t>(sl) * 16LL;
    const std::int64_t w_off0 = w_shared ? (static_cast<std::int64_t>(sl) * 16LL) : off;

    const U4Vec xv0 = *((ConstGlobalU4*)(x_ptr + off + 0));
    const U4Vec xv1 = *((ConstGlobalU4*)(x_ptr + off + 8));
    U4Vec zv0{}, zv1{};
    if constexpr (HasZ) {
        zv0 = *((ConstGlobalU4*)(z_ptr + off + 0));
        zv1 = *((ConstGlobalU4*)(z_ptr + off + 8));
    }

    if constexpr (HasZ) {
        if (__builtin_expect(!norm_before_gate, 0)) {
            float sq0 = 0.0F, sq1 = 0.0F;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = decode_bf16_lo(xv0[i]) * dec_silu_f32(decode_bf16_lo(zv0[i]));
                const float b = decode_bf16_hi(xv0[i]) * dec_silu_f32(decode_bf16_hi(zv0[i]));
                y[2 * i + 0] = a;
                y[2 * i + 1] = b;
                sq0 = fmaf(a, a, sq0);
                sq1 = fmaf(b, b, sq1);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = decode_bf16_lo(xv1[i]) * dec_silu_f32(decode_bf16_lo(zv1[i]));
                const float b = decode_bf16_hi(xv1[i]) * dec_silu_f32(decode_bf16_hi(zv1[i]));
                y[8 + 2 * i + 0] = a;
                y[8 + 2 * i + 1] = b;
                sq0 = fmaf(a, a, sq0);
                sq1 = fmaf(b, b, sq1);
            }
            const float sum_sq = dec_sum8_lanes(sq0 + sq1, lane);
            const float rstd = dec_rsqrt_exact(fmaf(sum_sq, 1.0F / 128.0F, eps));
            float w8[8];
            load_weight8_rt(w_ptr, w_off0, w_is_fp32, w8);
#pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = (y[i] * rstd) * w8[i];
            load_weight8_rt(w_ptr, w_off0 + 8LL, w_is_fp32, w8);
#pragma unroll
            for (int i = 0; i < 8; ++i) y[8 + i] = (y[8 + i] * rstd) * w8[i];
            return;
        }
    }

    float sq0 = 0.0F, sq1 = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a0 = decode_bf16_lo(xv0[i]);
        const float b0 = decode_bf16_hi(xv0[i]);
        sq0 = fmaf(a0, a0, sq0);
        sq1 = fmaf(b0, b0, sq1);
        const float a1 = decode_bf16_lo(xv1[i]);
        const float b1 = decode_bf16_hi(xv1[i]);
        sq0 = fmaf(a1, a1, sq0);
        sq1 = fmaf(b1, b1, sq1);
    }
    const float sum_sq = dec_sum8_lanes(sq0 + sq1, lane);
    const float rstd = dec_rsqrt_exact(fmaf(sum_sq, 1.0F / 128.0F, eps));

    {
        float w8[8];
        load_weight8_rt(w_ptr, w_off0, w_is_fp32, w8);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v0 = (decode_bf16_lo(xv0[i]) * rstd) * w8[2 * i + 0];
            float v1 = (decode_bf16_hi(xv0[i]) * rstd) * w8[2 * i + 1];
            if constexpr (HasZ) {
                v0 *= dec_silu_f32(decode_bf16_lo(zv0[i]));
                v1 *= dec_silu_f32(decode_bf16_hi(zv0[i]));
            }
            y[2 * i + 0] = v0;
            y[2 * i + 1] = v1;
        }
    }
    {
        float w8[8];
        load_weight8_rt(w_ptr, w_off0 + 8LL, w_is_fp32, w8);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v0 = (decode_bf16_lo(xv1[i]) * rstd) * w8[2 * i + 0];
            float v1 = (decode_bf16_hi(xv1[i]) * rstd) * w8[2 * i + 1];
            if constexpr (HasZ) {
                v0 *= dec_silu_f32(decode_bf16_lo(zv1[i]));
                v1 *= dec_silu_f32(decode_bf16_hi(zv1[i]));
            }
            y[8 + 2 * i + 0] = v0;
            y[8 + 2 * i + 1] = v1;
        }
    }
}

template <bool IsFnuz>
__device__ __forceinline__ U4Vec quant16_to_fp8_u4(const float (&y)[16], float inv_scale, float fp8_max) {
    std::uint32_t w[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float v0 = fminf(fmaxf(y[g * 4 + 0] * inv_scale, -fp8_max), fp8_max);
        const float v1 = fminf(fmaxf(y[g * 4 + 1] * inv_scale, -fp8_max), fp8_max);
        const float v2 = fminf(fmaxf(y[g * 4 + 2] * inv_scale, -fp8_max), fp8_max);
        const float v3 = fminf(fmaxf(y[g * 4 + 3] * inv_scale, -fp8_max), fp8_max);
        const std::uint32_t b0 = f32_clamped_to_fp8_rne<IsFnuz>(v0);
        const std::uint32_t b1 = f32_clamped_to_fp8_rne<IsFnuz>(v1);
        const std::uint32_t b2 = f32_clamped_to_fp8_rne<IsFnuz>(v2);
        const std::uint32_t b3 = f32_clamped_to_fp8_rne<IsFnuz>(v3);
        w[g] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    return U4Vec{w[0], w[1], w[2], w[3]};
}

template <bool HasZ, bool IsFnuz, bool SinglePass32>
__global__ __launch_bounds__(256, 3)
void rmsnorm_gated_quant_fp8_d128_kernel(
    const std::uint16_t* __restrict__ x_base,
    const std::uint16_t* __restrict__ z_base,
    const void* __restrict__ w_ptr,
    std::uint8_t* __restrict__ q_base,
    float* __restrict__ scale_out,
    std::int64_t num_rows,
    int num_heads,
    int flags,
    float eps,
    float fp8_max,
    float min_scale,
    std::int64_t x_stride,
    std::int64_t z_stride,
    std::int64_t q_stride) {
#pragma clang fp contract(off)
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= num_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 63;
    const int wave = dec_readfirstlane_i32(tid >> 6);
    const int sg = tid >> 3;  // 0..31 heads per CTA
    const int sl = tid & 7;   // 0..7 lanes per head (16 elems/thread)
    const int uflags = dec_readfirstlane_i32(flags);
    const bool w_is_fp32 = (uflags & 1) != 0;
    const bool w_shared = (uflags & 2) != 0;
    const bool norm_before_gate = (uflags & 4) != 0;
    const std::uint16_t* const x_row = x_base + row * x_stride;
    const std::uint16_t* const z_row = HasZ ? (z_base + row * z_stride) : nullptr;
    std::uint8_t* const q_row = q_base + row * q_stride;

    __shared__ float wave_amax[4];
    float local_amax = 0.0F;

    if constexpr (SinglePass32) {
        float y_buf[16];
        if (sg < num_heads) {
            compute_head128_16elems_fast<HasZ>(
                x_row, z_row, w_ptr, sg, sl, lane, w_is_fp32, w_shared, norm_before_gate, eps, y_buf);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                local_amax = fmaxf(local_amax, fabsf(y_buf[i]));
            }
        }
        const float wmax = dec_max64_lanes(local_amax, lane);
        if (lane == 0) {
            wave_amax[wave] = wmax;
        }
        __syncthreads();
        const float row_amax = fmaxf(fmaxf(wave_amax[0], wave_amax[1]), fmaxf(wave_amax[2], wave_amax[3]));
        const float scale = fmaxf(row_amax * dec_rcp_exact(fp8_max), min_scale);
        const float inv_scale = dec_rcp_exact(scale);
        if (tid == 0) {
            *((GlobalF32*)(scale_out + row)) = scale;
        }
        if (sg < num_heads) {
            const U4Vec q4 = quant16_to_fp8_u4<IsFnuz>(y_buf, inv_scale, fp8_max);
            const std::int64_t off = static_cast<std::int64_t>(sg) * 128LL + static_cast<std::int64_t>(sl) * 16LL;
            *((GlobalU4*)(q_row + off)) = q4;
        }
    } else {
#pragma unroll 1
        for (int h = sg; h < num_heads; h += 32) {
            float y[16];
            compute_head128_16elems_fast<HasZ>(
                x_row, z_row, w_ptr, h, sl, lane, w_is_fp32, w_shared, norm_before_gate, eps, y);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                local_amax = fmaxf(local_amax, fabsf(y[i]));
            }
        }
        const float wmax = dec_max64_lanes(local_amax, lane);
        if (lane == 0) {
            wave_amax[wave] = wmax;
        }
        __syncthreads();
        const float row_amax = fmaxf(fmaxf(wave_amax[0], wave_amax[1]), fmaxf(wave_amax[2], wave_amax[3]));
        const float scale = fmaxf(row_amax * dec_rcp_exact(fp8_max), min_scale);
        const float inv_scale = dec_rcp_exact(scale);
        if (tid == 0) {
            *((GlobalF32*)(scale_out + row)) = scale;
        }
#pragma unroll 1
        for (int h = sg; h < num_heads; h += 32) {
            float y[16];
            compute_head128_16elems_fast<HasZ>(
                x_row, z_row, w_ptr, h, sl, lane, w_is_fp32, w_shared, norm_before_gate, eps, y);
            const U4Vec q4 = quant16_to_fp8_u4<IsFnuz>(y, inv_scale, fp8_max);
            const std::int64_t off = static_cast<std::int64_t>(h) * 128LL + static_cast<std::int64_t>(sl) * 16LL;
            *((GlobalU4*)(q_row + off)) = q4;
        }
    }
}

#else

template <bool HasZ, bool WIsFp32, bool NormBeforeGate>
__global__ void rmsnorm_gated_bf16_d128_kernel(
    const std::uint16_t*, const std::uint16_t*, const void*, std::uint16_t*,
    std::int64_t, int, int, float, std::int64_t, std::int64_t, std::int64_t) {}

template <bool HasZ, bool WIsFp32, bool NormBeforeGate>
__global__ void rmsnorm_gated_bf16_d128_2h_kernel(
    const std::uint16_t*, const std::uint16_t*, const void*, std::uint16_t*,
    std::int64_t, int, int, float, std::int64_t, std::int64_t, std::int64_t) {}

template <bool HasZ, bool IsFnuz, bool SinglePass32>
__global__ void rmsnorm_gated_quant_fp8_d128_kernel(
    const std::uint16_t*, const std::uint16_t*, const void*, std::uint8_t*, float*,
    std::int64_t, int, int, float, float, float, std::int64_t, std::int64_t, std::int64_t) {}

#endif  // defined(__gfx936__) || defined(__gfx938__)

}  // namespace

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
    hipStream_t stream) {
    (void)head_dim;
    const auto* x = static_cast<const std::uint16_t*>(x_ptr);
    const auto* z = static_cast<const std::uint16_t*>(z_ptr);
    auto* y = static_cast<std::uint16_t*>(y_ptr);
    const int flags = ((w_is_fp32 != 0) ? 1 : 0) |
                      ((w_per_head_shared != 0) ? 2 : 0) |
                      ((norm_before_gate != 0) ? 4 : 0);
    const bool use_2h = ((num_heads & 31) == 0) && (num_rows >= 256LL);
    const unsigned grid_y = use_2h
        ? static_cast<unsigned>(num_heads / 32)
        : static_cast<unsigned>((num_heads + 15) / 16);

    const bool wf32 = (w_is_fp32 != 0);
    const bool nbg = (norm_before_gate != 0);
#define LAUNCH_RMS_BF16(HZ, WF, NBG) \
    if (use_2h) { \
        hipLaunchKernelGGL( \
            (rmsnorm_gated_bf16_d128_2h_kernel<HZ, WF, NBG>), \
            dim3(static_cast<unsigned>(num_rows), grid_y, 1u), dim3(256), 0, stream, \
            x, z, w_ptr, y, num_rows, num_heads, flags, eps, \
            x_row_stride_elems, z_row_stride_elems, y_row_stride_elems); \
    } else { \
        hipLaunchKernelGGL( \
            (rmsnorm_gated_bf16_d128_kernel<HZ, WF, NBG>), \
            dim3(static_cast<unsigned>(num_rows), grid_y, 1u), dim3(256), 0, stream, \
            x, z, w_ptr, y, num_rows, num_heads, flags, eps, \
            x_row_stride_elems, z_row_stride_elems, y_row_stride_elems); \
    }

    if (z_ptr != nullptr) {
        if (nbg) {
            if (wf32) { LAUNCH_RMS_BF16(true, true, true); }
            else      { LAUNCH_RMS_BF16(true, false, true); }
        } else {
            if (wf32) { LAUNCH_RMS_BF16(true, true, false); }
            else      { LAUNCH_RMS_BF16(true, false, false); }
        }
    } else {
        if (wf32) { LAUNCH_RMS_BF16(false, true, true); }
        else      { LAUNCH_RMS_BF16(false, false, true); }
    }
#undef LAUNCH_RMS_BF16
    return (hipGetLastError() == hipSuccess) ? FLASH_QLA_STATUS_SUCCESS : FLASH_QLA_STATUS_HIP_ERROR;
}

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
    hipStream_t stream) {
    (void)head_dim;
    const auto* x = static_cast<const std::uint16_t*>(x_ptr);
    const auto* z = static_cast<const std::uint16_t*>(z_ptr);
    auto* q_out = static_cast<std::uint8_t*>(q_out_ptr);
    const int flags = ((w_is_fp32 != 0) ? 1 : 0) |
                      ((w_per_head_shared != 0) ? 2 : 0) |
                      ((norm_before_gate != 0) ? 4 : 0);
    const bool is_fnuz = (fp8_is_fnuz != 0);
    const bool sp32 = (num_heads <= 32);

#define LAUNCH_FP8(HZ, FZ, SP) \
    hipLaunchKernelGGL( \
        (rmsnorm_gated_quant_fp8_d128_kernel<HZ, FZ, SP>), \
        dim3(static_cast<unsigned>(num_rows)), dim3(256), 0, stream, \
        x, z, w_ptr, q_out, scale_out_ptr, num_rows, num_heads, flags, \
        eps, eff_fp8_max, eff_min_scale, x_row_stride_elems, z_row_stride_elems, q_row_stride_elems)

    if (z_ptr != nullptr) {
        if (!is_fnuz) {
            if (sp32) { LAUNCH_FP8(true, false, true); }
            else      { LAUNCH_FP8(true, false, false); }
        } else {
            if (sp32) { LAUNCH_FP8(true, true, true); }
            else      { LAUNCH_FP8(true, true, false); }
        }
    } else {
        if (!is_fnuz) {
            if (sp32) { LAUNCH_FP8(false, false, true); }
            else      { LAUNCH_FP8(false, false, false); }
        } else {
            if (sp32) { LAUNCH_FP8(false, true, true); }
            else      { LAUNCH_FP8(false, true, false); }
        }
    }
#undef LAUNCH_FP8
    return (hipGetLastError() == hipSuccess) ? FLASH_QLA_STATUS_SUCCESS : FLASH_QLA_STATUS_HIP_ERROR;
}

}  // namespace flashqla::gfx938::decode
