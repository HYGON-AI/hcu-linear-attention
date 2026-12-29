// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// FlashQLA gfx938/gfx936 Chunk-32 Prefill (AG + Fused H/O + Auto-CP) module contract
// and shared device primitives/helpers.

#pragma once

#include "ops/gdn/gfx936-gfx938/arch_dispatch.h"
#include "ops/gdn/gfx936-gfx938/primitives_gfx938.h"

#include <cstddef>
#include <cstdint>

namespace flashqla::gfx938::prefill {

// ============================================================================
// Public Module Entrypoints (called by src/gfx938/flash_gfx938_api.cpp)
// ============================================================================

// Extra workspace bytes for compact causal S_qk = Q @ K^T ([total_chunks, Hq, 32, 32] BF16,
// 2 KiB per (chunk, hq)) shared across GQA value heads and Stage 2 V-splits.
std::size_t query_prefill_extra_workspace_bytes(const FwdProblem& p);

// Returns true when Prefill Stage 1 + Stage 2 can fuse Q/K L2Norm directly in-register
// (requires 16B alignment on Q/K base pointers and row strides; misaligned callers fall back
// cleanly to standalone qk_l2norm_fwd).
bool supports_fused_qk_l2norm(const FwdProblem& p, const void* q_ptr, const void* k_ptr);

// Stage 1: Chunk-32 AG + causal S_qk = Q @ K^T export.
// Implemented in src/gfx938/flash_fwd_ag_gfx938.cpp.
int launch_fwd_ag(
    const FwdProblem& p,
    const FwdInputs& in,
    const FwdOutputs& out,
    const FwdWorkspaceSlices& ws,
    const FwdAutoCpDevice& cp,
    hipStream_t stream);

// Stage 2: Auto-CP segment seeding (when cp.enabled != 0) + Fused H + O recurrence.
// Implemented in src/gfx938/flash_fwd_chunk_gfx938.cpp.
int launch_fwd_chunk(
    const FwdProblem& p,
    const FwdInputs& in,
    const FwdOutputs& out,
    const FwdPagedState& paged,
    const FwdWorkspaceSlices& ws,
    const FwdAutoCpDevice& cp,
    hipStream_t stream);

// Top-level Prefill pipeline entry point.
// Implemented in src/gfx938/flash_fwd_chunk_gfx938.cpp.
int launch_fwd_prefill(
    const FwdProblem& p,
    const FwdInputs& in,
    const FwdOutputs& out,
    const FwdPagedState& paged,
    const FwdWorkspaceSlices& ws,
    const FwdAutoCpDevice& cp,
    hipStream_t stream);

// ============================================================================
// Shared Device Helpers for Stage 1 & Stage 2 (portable gfx936 & gfx938)
// ============================================================================
namespace detail {

inline constexpr float kLog2E = 1.4426950408889634F;

// 1-instruction hardware exp2(x) via compiler builtin (emits v_exp_f32_e32 without
// 8-op subnormal expansion while preserving GCNHazardRecognizer visibility for VALU -> TRANS).
__device__ __forceinline__ float hw_exp2_f32(float x) {
#if defined(__gfx936__) || defined(__gfx938__)
    return __builtin_amdgcn_exp2f(x);
#else
    return prim::fast_exp2f(x);
#endif
}

// Explicit global address_space(1) pointer helpers (guarantees 0 generic flat_* instructions).
template <typename T>
__device__ __forceinline__ const __attribute__((address_space(1))) T* as_global_const(const void* p) {
    return (const __attribute__((address_space(1))) T*)(reinterpret_cast<std::uintptr_t>(p));
}

template <typename T>
__device__ __forceinline__ __attribute__((address_space(1))) T* as_global_mut(void* p) {
    return (__attribute__((address_space(1))) T*)(reinterpret_cast<std::uintptr_t>(p));
}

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

// Architecture-adaptive 16x16x16 BF16 MMAC:
//   - gfx938: hardware lit=1, lts=0 outputs contiguous C[i] = (row=r, col=g*4 + i) (0 ds_bpermute!).
//   - gfx936: standard jump layout C[i] = (row=r, col=g + 4*i).
__device__ __forceinline__ prim::vec4_fp32 prefill_mmac_bf16(
    prim::vec4_bf16 a, prim::vec4_bf16 b, prim::vec4_fp32 c) {
#if defined(__gfx938__)
    return prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(a, b, c);
#else
    return prim::mmac_f32_16x16x16_bf16(a, b, c);
#endif
}

__device__ __forceinline__ int hreg_col_in_tile(int g, int j) {
#if defined(__gfx938__)
    return g * 4 + j;
#else
    return g + j * 4;
#endif
}

// Convert 4 values from MMAC C layout to contiguous layout (col = g*4 + k).
// On gfx938 (lit=1), MMAC output is already contiguous -> 0 instructions!
// On gfx936, uses 3 ds_bpermute instructions (0 LDS, 0 SGPR masks).
__device__ __forceinline__ void jump_to_contig_u32x4(
    std::uint32_t u0, std::uint32_t u1, std::uint32_t u2, std::uint32_t u3,
    int r, int g,
    std::uint32_t& q0, std::uint32_t& q1, std::uint32_t& q2, std::uint32_t& q3) {
#if defined(__gfx938__)
    (void)r; (void)g;
    q0 = u0; q1 = u1; q2 = u2; q3 = u3;
#elif defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t ug = static_cast<std::uint32_t>(g);
    const std::uint32_t m0 = 0u - (ug & 1u);
    const std::uint32_t m1 = 0u - ((ug >> 1) & 1u);
    const std::uint32_t u01_sw = bfi_u32(m0, u0, u1);
    const std::uint32_t u23_sw = bfi_u32(m0, u2, u3);
    const std::uint32_t s1 = bfi_u32(m1, u23_sw, u01_sw);
    const std::uint32_t s3 = bfi_u32(m1, u01_sw, u23_sw);
    const std::uint32_t u01_id = bfi_u32(m0, u1, u0);
    const std::uint32_t u23_id = bfi_u32(m0, u3, u2);
    const std::uint32_t s2 = bfi_u32(m1, u01_id, u23_id);
    const std::uint32_t v1 = static_cast<std::uint32_t>(
        __builtin_amdgcn_ds_bpermute((((g ^ 1) << 4) | r) << 2, static_cast<int>(s1)));
    const std::uint32_t v2 = static_cast<std::uint32_t>(
        __builtin_amdgcn_ds_bpermute((((g ^ 2) << 4) | r) << 2, static_cast<int>(s2)));
    const std::uint32_t v3 = static_cast<std::uint32_t>(
        __builtin_amdgcn_ds_bpermute((((g ^ 3) << 4) | r) << 2, static_cast<int>(s3)));
    const std::uint32_t v23_id = bfi_u32(m0, v3, v2);
    const std::uint32_t v23_sw = bfi_u32(m0, v2, v3);
    q0 = bfi_u32(m1, v23_id, bfi_u32(m0, v1, u0));
    q1 = bfi_u32(m1, v23_sw, bfi_u32(m0, u1, v1));
    q2 = bfi_u32(m1, bfi_u32(m0, v1, u2), v23_id);
    q3 = bfi_u32(m1, bfi_u32(m0, u3, v1), v23_sw);
#else
    (void)r; (void)g;
    q0 = u0; q1 = u1; q2 = u2; q3 = u3;
#endif
}

__device__ __forceinline__ prim::vec4_fp32 jump_to_contig_f32x4(
    prim::vec4_fp32 c, int r, int g) {
#if defined(__gfx938__)
    (void)r; (void)g;
    return c;
#else
    std::uint32_t u0 = __float_as_uint(c[0]);
    std::uint32_t u1 = __float_as_uint(c[1]);
    std::uint32_t u2 = __float_as_uint(c[2]);
    std::uint32_t u3 = __float_as_uint(c[3]);
    std::uint32_t q0, q1, q2, q3;
    jump_to_contig_u32x4(u0, u1, u2, u3, r, g, q0, q1, q2, q3);
    return prim::vec4_fp32{
        __uint_as_float(q0), __uint_as_float(q1),
        __uint_as_float(q2), __uint_as_float(q3)};
#endif
}

// Branchless exact IEEE-754 Round-to-Nearest-Even FP32 -> BF16 (NaN/Inf safe, 0 branches, 0 EXEC saves).
// Uses single-instruction v_cvt_bf16_f32 on gfx938, branchless bit RNE on gfx936.
__device__ __forceinline__ std::uint16_t bf16_rne_branchless(float f) {
#if defined(__gfx938__)
    return prim::f32_to_bf16_fast(f);
#else
    std::uint32_t u = __float_as_uint(f);
    const bool is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    const std::uint32_t rne = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    const std::uint32_t qnan = (u >> 16) | 0x0040u;
    return static_cast<std::uint16_t>(is_nan ? qnan : rne);
#endif
}

// Fast exact IEEE-754 RNE FP32 -> BF16 (3 VALU on gfx936, 1 op on gfx938; preserves canonical qNaN).
__device__ __forceinline__ std::uint16_t bf16_rne_fast(float f) {
#if defined(__gfx938__)
    return prim::f32_to_bf16_fast(f);
#else
    const std::uint32_t u = __float_as_uint(f);
    return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
#endif
}

__device__ __forceinline__ prim::vec4_bf16 pack_f32x4_bf16_rne(prim::vec4_fp32 x) {
    return prim::vec4_bf16{
        bf16_rne_fast(x[0]),
        bf16_rne_fast(x[1]),
        bf16_rne_fast(x[2]),
        bf16_rne_fast(x[3])};
}

__device__ __forceinline__ prim::vec4_fp32 unpack_bf16x4_f32(prim::vec4_bf16 x) {
    return prim::vec4_fp32{
        prim::bf16_to_f32(x[0]),
        prim::bf16_to_f32(x[1]),
        prim::bf16_to_f32(x[2]),
        prim::bf16_to_f32(x[3])};
}

// In-register row-wise L2Norm across 16 consecutive lanes (lane & 15 = 0..15, 8 BF16/lane = 128).
// Must be called unconditionally across all 64 lanes (0 EXEC divergence, 0 LDS, 0 barriers).
__device__ __forceinline__ prim::vec4_uint l2norm_bf16x8_row16(
    prim::vec4_uint v, float eps) {
    const prim::vec2_fp32 p0 = prim::bf16x2_to_f32x2(v[0]);
    const prim::vec2_fp32 p1 = prim::bf16x2_to_f32x2(v[1]);
    const prim::vec2_fp32 p2 = prim::bf16x2_to_f32x2(v[2]);
    const prim::vec2_fp32 p3 = prim::bf16x2_to_f32x2(v[3]);
    float ss = p0[0] * p0[0] + p0[1] * p0[1] + p1[0] * p1[0] + p1[1] * p1[1] +
               p2[0] * p2[0] + p2[1] * p2[1] + p3[0] * p3[0] + p3[1] * p3[1];
    ss = prim::warp_sum_16(ss);
    const float inv = prim::fast_rsqrtf(ss + eps);
    return prim::vec4_uint{
        static_cast<std::uint32_t>(bf16_rne_fast(p0[0] * inv)) |
            (static_cast<std::uint32_t>(bf16_rne_fast(p0[1] * inv)) << 16),
        static_cast<std::uint32_t>(bf16_rne_fast(p1[0] * inv)) |
            (static_cast<std::uint32_t>(bf16_rne_fast(p1[1] * inv)) << 16),
        static_cast<std::uint32_t>(bf16_rne_fast(p2[0] * inv)) |
            (static_cast<std::uint32_t>(bf16_rne_fast(p2[1] * inv)) << 16),
        static_cast<std::uint32_t>(bf16_rne_fast(p3[0] * inv)) |
            (static_cast<std::uint32_t>(bf16_rne_fast(p3[1] * inv)) << 16)};
}

// Convert TWO MMAC C FP32x4 tiles -> TWO contiguous BF16x4 tiles.
// On gfx938 (lit=1): direct 1-op v_cvt_bf16_f32 (0 ds_bpermute, 0 v_bfi_b32).
// On gfx936: ONE 3-bpermute pass.
__device__ __forceinline__ void jump_2x_f32x4_to_contig_bf16x4(
    prim::vec4_fp32 a,
    prim::vec4_fp32 b,
    int r,
    int g,
    prim::vec4_bf16& out_a,
    prim::vec4_bf16& out_b) {
#if defined(__gfx938__)
    (void)r; (void)g;
    out_a = pack_f32x4_bf16_rne(a);
    out_b = pack_f32x4_bf16_rne(b);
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

// Convert MMAC C FP32x4 -> contiguous BF16x4 (exact MMAC A operand / 8 B store).
__device__ __forceinline__ prim::vec4_bf16 jump_f32x4_to_contig_bf16x4(
    prim::vec4_fp32 c, int r, int g) {
#if defined(__gfx938__)
    (void)r; (void)g;
    return pack_f32x4_bf16_rne(c);
#else
    const std::uint32_t u0 = static_cast<std::uint32_t>(bf16_rne_fast(c[0]));
    const std::uint32_t u1 = static_cast<std::uint32_t>(bf16_rne_fast(c[1]));
    const std::uint32_t u2 = static_cast<std::uint32_t>(bf16_rne_fast(c[2]));
    const std::uint32_t u3 = static_cast<std::uint32_t>(bf16_rne_fast(c[3]));
    std::uint32_t q0, q1, q2, q3;
    jump_to_contig_u32x4(u0, u1, u2, u3, r, g, q0, q1, q2, q3);
    return prim::vec4_bf16{
        static_cast<unsigned short>(q0),
        static_cast<unsigned short>(q1),
        static_cast<unsigned short>(q2),
        static_cast<unsigned short>(q3)};
#endif
}

// 2-term BF16 split (hi + lo, ~14-bit mantissa) for accurate ill-conditioned triangular solve.
__device__ __forceinline__ void split_f32x4_bf16(
    prim::vec4_fp32 x, prim::vec4_bf16& hi, prim::vec4_bf16& lo) {
#pragma clang fp contract(off)
    const std::uint16_t h0 = bf16_rne_branchless(x[0]);
    const std::uint16_t h1 = bf16_rne_branchless(x[1]);
    const std::uint16_t h2 = bf16_rne_branchless(x[2]);
    const std::uint16_t h3 = bf16_rne_branchless(x[3]);
    hi = prim::vec4_bf16{h0, h1, h2, h3};
    const float f0 = prim::bf16_to_f32(h0);
    const float f1 = prim::bf16_to_f32(h1);
    const float f2 = prim::bf16_to_f32(h2);
    const float f3 = prim::bf16_to_f32(h3);
    const float d0 = ((h0 & 0x7FFFu) < 0x7F80u) ? (x[0] - f0) : 0.0F;
    const float d1 = ((h1 & 0x7FFFu) < 0x7F80u) ? (x[1] - f1) : 0.0F;
    const float d2 = ((h2 & 0x7FFFu) < 0x7F80u) ? (x[2] - f2) : 0.0F;
    const float d3 = ((h3 & 0x7FFFu) < 0x7F80u) ? (x[3] - f3) : 0.0F;
    lo = prim::vec4_bf16{
        bf16_rne_branchless(d0),
        bf16_rne_branchless(d1),
        bf16_rne_branchless(d2),
        bf16_rne_branchless(d3)};
}

// Inclusive prefix sum across lanes 0..31 in wave64 (exact FP32 order).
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

// Inclusive prefix sum across all 64 lanes in wave64 (exact row-16 DPP + 3 readlane broadcasts).
__device__ __forceinline__ float scan_prefix_64(float x, int lane) {
#pragma clang fp contract(off)
#if defined(__HIP_DEVICE_COMPILE__)
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x111, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x112, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x114, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x118, 15, 15, true));
    const float s0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 15));
    const float s1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 31));
    const float s2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 47));
    const float p1 = s0;
    const float p2 = s0 + s1;
    const float p3 = p2 + s2;
    const float add = (lane < 16) ? 0.0F : ((lane < 32) ? p1 : ((lane < 48) ? p2 : p3));
    return x + add;
#else
    (void)lane;
    return x;
#endif
}

// Wave-uniform 64-bit metadata load.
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

// Resolve paged/non-paged per-(seq, hv) state element offset (returns -1 if out-of-range or null base).
// Using element offset + as_global_const/mut eliminates all generic flat_* instructions!
__device__ __forceinline__ std::int64_t resolve_state_elem_offset(
    const void* base,
    int seq,
    int hv,
    int nvh,
    const FwdPagedState& paged,
    int paged_bit) {
    if (base == nullptr) return -1LL;
    if ((paged.state_flags & paged_bit) == 0) {
        return (static_cast<std::int64_t>(seq) * static_cast<std::int64_t>(nvh) +
                static_cast<std::int64_t>(hv)) * 16384LL;
    }
    std::int64_t slot = static_cast<std::int64_t>(seq);
    if (paged.state_indices_ptr != nullptr) {
        if ((paged.state_flags & kFwdStateFlagIdxI32) != 0) {
            slot = static_cast<std::int64_t>(
                as_global_const<std::int32_t>(paged.state_indices_ptr)[seq]);
        } else {
            slot = as_global_const<std::int64_t>(paged.state_indices_ptr)[seq];
        }
    }
    if (slot < 0 || slot >= paged.slot_limit) {
        return -1LL;
    }
    return slot * paged.state_slot_stride_elems + static_cast<std::int64_t>(hv) * 16384LL;
}

// Compute chunk metadata (tok0, valid_rows) for global chunk_id in [0, total_chunks).
// Returns false if chunk_id is out of valid range.
__device__ __forceinline__ bool locate_chunk_span(
    int is_varlen,
    int num_tokens,
    int num_sequences,
    int total_chunks,
    const std::int64_t* cu_seqlens,
    const std::int64_t* chunk_offsets,
    int chunk_id,
    std::int64_t& tok0_out,
    int& valid_rows_out) {
    if (chunk_id < 0 || chunk_id >= total_chunks) return false;
    if (is_varlen == 0) {
        const int c_per_seq = (num_tokens + 31) >> 5;
        const int seq = chunk_id / c_per_seq;
        const int lc = chunk_id - seq * c_per_seq;
        tok0_out = static_cast<std::int64_t>(seq) * static_cast<std::int64_t>(num_tokens) +
                   static_cast<std::int64_t>(lc) * 32LL;
        const int rem = num_tokens - lc * 32;
        if (rem <= 0) return false;
        valid_rows_out = (rem < 32) ? rem : 32;
        return true;
    }
    if (cu_seqlens == nullptr || chunk_offsets == nullptr || num_sequences <= 0) return false;
    const std::int64_t valid_total_chunks = chunk_offsets[num_sequences];
    if (static_cast<std::int64_t>(chunk_id) >= valid_total_chunks) return false;
    int lo = 0;
    int hi = num_sequences - 1;
    while (lo < hi) {
        const int mid = lo + ((hi - lo + 1) >> 1);
        if (chunk_offsets[mid] <= static_cast<std::int64_t>(chunk_id)) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    const std::int64_t c0 = chunk_offsets[lo];
    if (static_cast<std::int64_t>(chunk_id) < c0) return false;
    const std::int64_t t_beg = cu_seqlens[lo];
    const std::int64_t t_end = cu_seqlens[lo + 1];
    tok0_out = t_beg + (static_cast<std::int64_t>(chunk_id) - c0) * 32LL;
    const std::int64_t rem = t_end - tok0_out;
    if (rem <= 0) return false;
    valid_rows_out = (rem < 32LL) ? static_cast<int>(rem) : 32;
    return true;
}

}  // namespace detail
}  // namespace flashqla::gfx938::prefill
