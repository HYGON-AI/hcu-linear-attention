// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// FlashQLA gfx938/gfx936 T=1 Recurrent Decode (legacy + paged, V-first & K-first, FP32 & BF16)
// and Standalone Q/K L2Norm (fwd + bwd, contiguous & strided).

#define FLASHQLA_GFX938_DECODE_IMPL
#include "ops/gdn/gfx936-gfx938/decode_gfx938.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace flashqla::gfx938::decode {
namespace {

using namespace flashqla::gfx938::decode::detail;

#if defined(__gfx936__) || defined(__gfx938__)

__device__ __forceinline__ std::uint32_t dec_rfl_u32(std::uint32_t v) {
    return static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
}

// Unsigned 64-bit SGPR pointer arithmetic (strictly 0 [ISA-RFL-SEXT] on Clang 18 & Clang 22).
__device__ __forceinline__ const void* dec_sptr_const(const void* base, std::int64_t byte_off) {
    const std::uint64_t addr =
        reinterpret_cast<std::uint64_t>(base) + static_cast<std::uint64_t>(byte_off);
    const std::uint32_t lo = dec_rfl_u32(static_cast<std::uint32_t>(addr & 0xFFFFFFFFull));
    const std::uint32_t hi = dec_rfl_u32(static_cast<std::uint32_t>(addr >> 32));
    return reinterpret_cast<const void*>(
        static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32));
}

__device__ __forceinline__ void* dec_sptr_mut(void* base, std::int64_t byte_off) {
    return const_cast<void*>(dec_sptr_const(base, byte_off));
}

__device__ __forceinline__ DecF2 dec_decode_bf16x2_nocse(std::uint32_t w) {
    asm volatile("" : "+v"(w));
    return DecF2{__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)};
}

__device__ __forceinline__ void dec_pk_mul_f32_inplace(DecF2& dst, DecF2 b) {
    asm volatile("v_pk_mul_f32 %0, %0, %1" : "+v"(dst) : "v"(b));
}

__device__ __forceinline__ void dec_pk_fma_f32_inplace(DecF2 a, DecF2 b, DecF2& acc) {
    asm volatile("v_pk_fma_f32 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
}

// Pure 4-op VALU DPP 16-lane reduction within each quarter-wave (0 ds_bpermute, 0 lgkmcnt, 0 readlane).
__device__ __forceinline__ float dec_sum16_dpp(float v) {
#pragma clang fp contract(off)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 15, 15, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 15, 15, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x124, 15, 15, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, true));
    return v;
}

template <int N>
__device__ __forceinline__ void dec_sum16_dpp_batch(float (&v)[N]) {
#pragma clang fp contract(off)
#pragma unroll
    for (int i = 0; i < N; ++i)
        v[i] += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v[i]), 0xB1, 15, 15, true));
#pragma unroll
    for (int i = 0; i < N; ++i)
        v[i] += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v[i]), 0x4E, 15, 15, true));
#pragma unroll
    for (int i = 0; i < N; ++i)
        v[i] += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v[i]), 0x124, 15, 15, true));
#pragma unroll
    for (int i = 0; i < N; ++i)
        v[i] += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v[i]), 0x128, 15, 15, true));
}

// Quarter-wave 16-lane Q/K L2Norm (pure DPP, zero ds_bpermute, zero readlane).
__device__ __forceinline__ void dec_l2norm_qk_16_f32(
    DecF4& q0, DecF4& q1, DecF4& k0, DecF4& k1, float eps) {
#pragma clang fp contract(off)
    DecF2 pq = dec_pk_mul_f32(DecF2{q0[0], q0[1]}, DecF2{q0[0], q0[1]});
    DecF2 pk = dec_pk_mul_f32(DecF2{k0[0], k0[1]}, DecF2{k0[0], k0[1]});
    pq = dec_pk_fma_f32(DecF2{q0[2], q0[3]}, DecF2{q0[2], q0[3]}, pq);
    pk = dec_pk_fma_f32(DecF2{k0[2], k0[3]}, DecF2{k0[2], k0[3]}, pk);
    pq = dec_pk_fma_f32(DecF2{q1[0], q1[1]}, DecF2{q1[0], q1[1]}, pq);
    pk = dec_pk_fma_f32(DecF2{k1[0], k1[1]}, DecF2{k1[0], k1[1]}, pk);
    pq = dec_pk_fma_f32(DecF2{q1[2], q1[3]}, DecF2{q1[2], q1[3]}, pq);
    pk = dec_pk_fma_f32(DecF2{k1[2], k1[3]}, DecF2{k1[2], k1[3]}, pk);
    float acc[2] = {pq[0] + pq[1], pk[0] + pk[1]};
    dec_sum16_dpp_batch<2>(acc);
    const float q_rstd = dec_rsqrt_exact(acc[0] + eps);
    const float k_rstd = dec_rsqrt_exact(acc[1] + eps);
    q0 = dec_pk_mul_f32x4(q0, q_rstd);
    q1 = dec_pk_mul_f32x4(q1, q_rstd);
    k0 = dec_pk_mul_f32x4(k0, k_rstd);
    k1 = dec_pk_mul_f32x4(k1, k_rstd);
}

// Wave64 pure-DPP Q/K L2Norm for K-first (2 elements/lane, full FP32 precision, 0 ds_bpermute).
__device__ __forceinline__ void dec_l2norm_qk_wave64_f32(DecF2& q2, DecF2& k2, float eps) {
#pragma clang fp contract(off)
    const DecF2 pq = dec_pk_mul_f32(q2, q2);
    const DecF2 pk = dec_pk_mul_f32(k2, k2);
    float acc[2] = {pq[0] + pq[1], pk[0] + pk[1]};
    dec_sum16_dpp_batch<2>(acc);
    const float q0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(acc[0]), 0));
    const float q1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(acc[0]), 16));
    const float q2s = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(acc[0]), 32));
    const float q3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(acc[0]), 48));
    const float k0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(acc[1]), 0));
    const float k1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(acc[1]), 16));
    const float k2s = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(acc[1]), 32));
    const float k3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(acc[1]), 48));
    const float q_rstd = dec_rsqrt_exact(((q0 + q1) + (q2s + q3)) + eps);
    const float k_rstd = dec_rsqrt_exact(((k0 + k1) + (k2s + k3)) + eps);
    q2 = dec_pk_mul_f32(q2, DecF2{q_rstd, q_rstd});
    k2 = dec_pk_mul_f32(k2, DecF2{k_rstd, k_rstd});
}

// Batched K-reduction across 16 K-lanes (mask = 4, 8, 16, 32) for 4 V-cols (max_lgkm = 4 <= 14).
__device__ __forceinline__ void dec_k16_sum_f4(DecF2& lo, DecF2& hi, int lane) {
#pragma clang fp contract(off)
#pragma unroll
    for (int mask = 4; mask <= 32; mask <<= 1) {
        const std::uint32_t addr = static_cast<std::uint32_t>(lane ^ mask) << 2;
        float p0, p1, p2, p3;
        asm volatile(
            "ds_bpermute_b32 %0, %4, %5\n\t"
            "ds_bpermute_b32 %1, %4, %6\n\t"
            "ds_bpermute_b32 %2, %4, %7\n\t"
            "ds_bpermute_b32 %3, %4, %8\n\t"
            "s_waitcnt lgkmcnt(0)"
            : "=&v"(p0), "=&v"(p1), "=&v"(p2), "=&v"(p3)
            : "v"(addr), "v"(lo[0]), "v"(lo[1]), "v"(hi[0]), "v"(hi[1]));
        lo = dec_pk_add_f32(lo, DecF2{p0, p1});
        hi = dec_pk_add_f32(hi, DecF2{p2, p3});
    }
}

// Batched K-reduction across 4 K-lanes (mask = 16, 32) for 4 V-cols (ONLY 2 waitcnts, max_lgkm = 4).
// Inline addr computation prevents LLVM from keeping 2 persistent permute-address VGPRs live!
__device__ __forceinline__ void dec_k4_sum_f4(DecF2& lo, DecF2& hi, int lane) {
#pragma clang fp contract(off)
#pragma unroll
    for (int mask = 16; mask <= 32; mask <<= 1) {
        std::uint32_t addr;
        float p0, p1, p2, p3;
        asm volatile(
            "v_xor_b32 %4, %9, %10\n\t"
            "v_lshlrev_b32 %4, 2, %4\n\t"
            "ds_bpermute_b32 %0, %4, %5\n\t"
            "ds_bpermute_b32 %1, %4, %6\n\t"
            "ds_bpermute_b32 %2, %4, %7\n\t"
            "ds_bpermute_b32 %3, %4, %8\n\t"
            "s_waitcnt lgkmcnt(0)"
            : "=&v"(p0), "=&v"(p1), "=&v"(p2), "=&v"(p3), "=&v"(addr)
            : "v"(lo[0]), "v"(lo[1]), "v"(hi[0]), "v"(hi[1]), "n"(mask), "v"(lane));
        lo = dec_pk_add_f32(lo, DecF2{p0, p1});
        hi = dec_pk_add_f32(hi, DecF2{p2, p3});
    }
}

// Batched K-reduction across 8 K-lanes (mask = 8, 16, 32) for 4 V-cols (only 3 waitcnts, max_lgkm = 4).
__device__ __forceinline__ void dec_k8_sum_f4(DecF2& lo, DecF2& hi, int lane) {
#pragma clang fp contract(off)
#pragma unroll
    for (int mask = 8; mask <= 32; mask <<= 1) {
        std::uint32_t addr;
        float p0, p1, p2, p3;
        asm volatile(
            "v_xor_b32 %4, %9, %10\n\t"
            "v_lshlrev_b32 %4, 2, %4\n\t"
            "ds_bpermute_b32 %0, %4, %5\n\t"
            "ds_bpermute_b32 %1, %4, %6\n\t"
            "ds_bpermute_b32 %2, %4, %7\n\t"
            "ds_bpermute_b32 %3, %4, %8\n\t"
            "s_waitcnt lgkmcnt(0)"
            : "=&v"(p0), "=&v"(p1), "=&v"(p2), "=&v"(p3), "=&v"(addr)
            : "v"(lo[0]), "v"(lo[1]), "v"(hi[0]), "v"(hi[1]), "n"(mask), "v"(lane));
        lo = dec_pk_add_f32(lo, DecF2{p0, p1});
        hi = dec_pk_add_f32(hi, DecF2{p2, p3});
    }
}

template <int NPairs>
__device__ __forceinline__ void dec_load_v_packed(
    const std::uint32_t* v_u32, std::uint32_t (&vp)[NPairs]) {
    if constexpr (NPairs == 1) {
        vp[0] = *(DecConstGlobalU32*)v_u32;
    } else if constexpr (NPairs == 2) {
        const DecU2Aligned4 w = *(DecConstGlobalU2*)v_u32;
        vp[0] = w[0]; vp[1] = w[1];
    } else if constexpr (NPairs == 4) {
        const DecU4Aligned4 w = *(DecConstGlobalU4*)v_u32;
        vp[0] = w[0]; vp[1] = w[1]; vp[2] = w[2]; vp[3] = w[3];
    } else if constexpr (NPairs == 8) {
        const DecU4Aligned4 w0 = *(DecConstGlobalU4*)v_u32;
        const DecU4Aligned4 w1 = *(DecConstGlobalU4*)(v_u32 + 4);
        vp[0] = w0[0]; vp[1] = w0[1]; vp[2] = w0[2]; vp[3] = w0[3];
        vp[4] = w1[0]; vp[5] = w1[1]; vp[6] = w1[2]; vp[7] = w1[3];
    } else if constexpr (NPairs == 16) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const DecU4Aligned4 w = *(DecConstGlobalU4*)(v_u32 + g * 4);
            vp[g * 4 + 0] = w[0]; vp[g * 4 + 1] = w[1]; vp[g * 4 + 2] = w[2]; vp[g * 4 + 3] = w[3];
        }
    } else {
#pragma unroll
        for (int p = 0; p < NPairs; ++p) vp[p] = *(DecConstGlobalU32*)(v_u32 + p);
    }
}

template <int NPairs>
__device__ __forceinline__ void dec_store_o_packed(
    std::uint32_t* __restrict__ o_u32, const std::uint32_t (&op)[NPairs]) {
    if constexpr (NPairs == 1) {
        *(DecGlobalU32*)o_u32 = op[0];
    } else if constexpr (NPairs == 2) {
        *(DecGlobalU2*)o_u32 = DecU2Aligned4{op[0], op[1]};
    } else if constexpr (NPairs == 4) {
        *(DecGlobalU4*)o_u32 = DecU4Aligned4{op[0], op[1], op[2], op[3]};
    } else if constexpr (NPairs == 8) {
        *(DecGlobalU4*)o_u32 = DecU4Aligned4{op[0], op[1], op[2], op[3]};
        *(DecGlobalU4*)(o_u32 + 4) = DecU4Aligned4{op[4], op[5], op[6], op[7]};
    } else if constexpr (NPairs == 16) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            *(DecGlobalU4*)(o_u32 + g * 4) =
                DecU4Aligned4{op[g * 4 + 0], op[g * 4 + 1], op[g * 4 + 2], op[g * 4 + 3]};
        }
    } else {
#pragma unroll
        for (int p = 0; p < NPairs; ++p) *(DecGlobalU32*)(o_u32 + p) = op[p];
    }
}

template <typename PtrT>
__device__ __forceinline__ PtrT dec_sqc_addr(const void* p) {
    const std::uint64_t a = reinterpret_cast<std::uint64_t>(p);
    const std::uint32_t lo = dec_rfl_u32(static_cast<std::uint32_t>(a));
    const std::uint32_t hi = dec_rfl_u32(static_cast<std::uint32_t>(a >> 32));
    const std::uint64_t u = static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32);
    return reinterpret_cast<PtrT>(u);
}

__device__ __forceinline__ std::uint32_t dec_sqc_load_u16(const std::uint16_t* p) {
    const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(p);
    const std::uint32_t w = *dec_sqc_addr<DecSqcU32*>(
        reinterpret_cast<const void*>(a & ~static_cast<std::uintptr_t>(3u)));
    const unsigned shift = static_cast<unsigned>((a & 2u) << 3);
    return (w >> shift) & 0xffffu;
}

__device__ __forceinline__ std::int64_t dec_resolve_slot_idx_sqc(
    const DecodePagedArgs& args, int b) {
    if (args.state_indices_ptr == nullptr) {
        return static_cast<std::int64_t>(b);
    }
    if (args.state_indices_is_i32 != 0) {
        const std::int32_t idx = *dec_sqc_addr<DecSqcI32*>(
            reinterpret_cast<const std::int32_t*>(args.state_indices_ptr) + b);
        return static_cast<std::int64_t>(idx);
    }
    return *dec_sqc_addr<DecSqcI64*>(
        reinterpret_cast<const std::int64_t*>(args.state_indices_ptr) + b);
}

__device__ __forceinline__ bool dec_decode_head_block(
    int head_block, int bsz, int nqh, int nvh, int& b_out, int& hv_out, int& hq_out) {
    if (__builtin_expect(((nvh & (nvh - 1)) == 0) && ((nqh & (nqh - 1)) == 0), 1)) {
        const int nvh_shift = __builtin_ctz(static_cast<unsigned>(nvh));
        const int gqa_shift = nvh_shift - __builtin_ctz(static_cast<unsigned>(nqh));
        const int b = dec_readfirstlane_i32(
            static_cast<int>(static_cast<unsigned>(head_block) >> static_cast<unsigned>(nvh_shift)));
        if (b >= bsz) return false;
        const int hv = dec_readfirstlane_i32(head_block & (nvh - 1));
        const int hq = dec_readfirstlane_i32(
            static_cast<int>(static_cast<unsigned>(hv) >> static_cast<unsigned>(gqa_shift)));
        b_out = b;
        hv_out = hv;
        hq_out = hq;
        return true;
    }
    const int b = dec_readfirstlane_i32(head_block / nvh);
    if (b >= bsz) return false;
    const int hv = dec_readfirstlane_i32(head_block - b * nvh);
    const int gqa_ratio = dec_readfirstlane_i32(nvh / nqh);
    const int hq = dec_readfirstlane_i32(hv / gqa_ratio);
    b_out = b;
    hv_out = hv;
    hq_out = hq;
    return true;
}

struct DecRawGating {
    std::uint32_t raw0;
    std::uint32_t raw1;
    float a_log_f32;
    std::uint32_t dt_bias_bits;
    std::uint32_t shift_a;
    std::uint32_t shift_b;
    std::uint32_t shift_d;
};

template <bool UseSqcTables>
__device__ __forceinline__ DecRawGating dec_load_gating_raw(
    const DecodePagedArgs& args,
    const float* raw_g_ptr,
    const float* beta_ptr,
    std::int64_t g_slot,
    int hv) {
    std::uint32_t raw0 = 0u;
    std::uint32_t raw1 = 0u;
    float a_log_f32 = 0.0F;
    std::uint32_t dt_bias_bits = 0u;
    if (args.fuse_gating == 0) {
        raw0 = __float_as_uint(*(DecConstGlobalF32*)(raw_g_ptr + g_slot));
        raw1 = __float_as_uint(*(DecConstGlobalF32*)(beta_ptr + g_slot));
    } else {
        if (args.gating_ab_is_fp32 != 0) {
            raw0 = __float_as_uint(*(DecConstGlobalF32*)(reinterpret_cast<const float*>(args.a_ptr) + g_slot));
            raw1 = __float_as_uint(*(DecConstGlobalF32*)(reinterpret_cast<const float*>(args.b_ptr) + g_slot));
        } else {
            raw0 = *(DecConstGlobalU16*)(reinterpret_cast<const std::uint16_t*>(args.a_ptr) + g_slot);
            raw1 = *(DecConstGlobalU16*)(reinterpret_cast<const std::uint16_t*>(args.b_ptr) + g_slot);
        }
        if constexpr (UseSqcTables) {
            a_log_f32 = *dec_sqc_addr<DecSqcF32*>(args.a_log_ptr + hv);
            dt_bias_bits = (args.dt_bias_is_bf16 != 0)
                ? dec_sqc_load_u16(reinterpret_cast<const std::uint16_t*>(args.dt_bias_ptr) + hv)
                : __float_as_uint(*dec_sqc_addr<DecSqcF32*>(reinterpret_cast<const float*>(args.dt_bias_ptr) + hv));
        } else {
            a_log_f32 = *(DecConstGlobalF32*)(args.a_log_ptr + hv);
            dt_bias_bits = (args.dt_bias_is_bf16 != 0)
                ? static_cast<std::uint32_t>(*(DecConstGlobalU16*)(reinterpret_cast<const std::uint16_t*>(args.dt_bias_ptr) + hv))
                : __float_as_uint(*(DecConstGlobalF32*)(reinterpret_cast<const float*>(args.dt_bias_ptr) + hv));
        }
    }
    return DecRawGating{raw0, raw1, a_log_f32, dt_bias_bits, 0u, 0u, 0u};
}

__device__ __forceinline__ DecF2 dec_eval_gating(
    const DecodePagedArgs& args,
    const DecRawGating& in) {
#pragma clang fp contract(off)
    if (args.fuse_gating == 0) {
        return DecF2{
            dec_readfirstlane_f32(__uint_as_float(in.raw0)),
            dec_readfirstlane_f32(__uint_as_float(in.raw1))};
    }
    const float a_f32 = (args.gating_ab_is_fp32 != 0)
        ? __uint_as_float(in.raw0)
        : dec_bf16_bits_to_f32(static_cast<std::uint16_t>(in.raw0));
    const float b_f32 = (args.gating_ab_is_fp32 != 0)
        ? __uint_as_float(in.raw1)
        : dec_bf16_bits_to_f32(static_cast<std::uint16_t>(in.raw1));
    const float dt_bias_f32 = (args.dt_bias_is_bf16 != 0)
        ? dec_bf16_bits_to_f32(static_cast<std::uint16_t>(in.dt_bias_bits))
        : __uint_as_float(in.dt_bias_bits);
    constexpr float kLog2E = 1.4426950408889634F;
    constexpr float kLn2 = 0.6931471805599453F;
    const float x = a_f32 + dt_bias_f32;
    const float bx = args.softplus_beta * x;
    const float softplus_x = (bx <= args.softplus_threshold)
        ? args.inv_softplus_beta * (dec_log2f(1.0F + dec_exp2f(bx * kLog2E)) * kLn2)
        : x;
    const float rg = -dec_exp2f(in.a_log_f32 * kLog2E) * softplus_x;
    const float bt = __builtin_amdgcn_rcpf(1.0F + dec_exp2f(fminf(-b_f32 * kLog2E, 88.0F)));
    return DecF2{dec_readfirstlane_f32(rg), dec_readfirstlane_f32(bt)};
}

// Compile-time FuseGating-specialized, BRANCHLESS 1-RTT parallel pure-SQC gating loader + evaluator.
// Issues all 4 SQC s_load_dword ops (a, b, a_log, dt_bias) back-to-back with ZERO runtime branches
// (eliminates 4 serialized lgkmcnt stalls on cold L2!) and overlaps 100% with H HBM RTT!
template <bool FuseGating>
__device__ __forceinline__ DecRawGating dec_start_gating_typed(
    const DecodePagedArgs& args,
    const float* raw_g_ptr,
    const float* beta_ptr,
    std::int64_t g_slot,
    int hv) {
    DecRawGating out{0u, 0u, 0.0F, 0u, 0u, 0u, 0u};
    if constexpr (!FuseGating) {
        out.raw0 = __float_as_uint(*dec_sqc_addr<DecSqcF32*>(raw_g_ptr + g_slot));
        out.raw1 = __float_as_uint(*dec_sqc_addr<DecSqcF32*>(beta_ptr + g_slot));
    } else {
        const unsigned ab_shift = (args.gating_ab_is_fp32 != 0) ? 2u : 1u;
        const unsigned dt_shift = (args.dt_bias_is_bf16 != 0) ? 1u : 2u;
        const std::uintptr_t a_raw = reinterpret_cast<std::uintptr_t>(args.a_ptr) +
            (static_cast<std::uintptr_t>(g_slot) << ab_shift);
        const std::uintptr_t b_raw = reinterpret_cast<std::uintptr_t>(args.b_ptr) +
            (static_cast<std::uintptr_t>(g_slot) << ab_shift);
        const std::uintptr_t d_raw = reinterpret_cast<std::uintptr_t>(args.dt_bias_ptr) +
            (static_cast<std::uintptr_t>(static_cast<std::int64_t>(hv)) << dt_shift);
        out.shift_a = static_cast<std::uint32_t>((a_raw & 2u) << 3);
        out.shift_b = static_cast<std::uint32_t>((b_raw & 2u) << 3);
        out.shift_d = static_cast<std::uint32_t>((d_raw & 2u) << 3);
        // Issue ALL 4 SQC loads unconditionally back-to-back (1 parallel RTT, 0 branch waits!).
        out.a_log_f32 = *dec_sqc_addr<DecSqcF32*>(args.a_log_ptr + hv);
        out.raw0 = *dec_sqc_addr<DecSqcU32*>(
            reinterpret_cast<const void*>(a_raw & ~static_cast<std::uintptr_t>(3u)));
        out.raw1 = *dec_sqc_addr<DecSqcU32*>(
            reinterpret_cast<const void*>(b_raw & ~static_cast<std::uintptr_t>(3u)));
        out.dt_bias_bits = *dec_sqc_addr<DecSqcU32*>(
            reinterpret_cast<const void*>(d_raw & ~static_cast<std::uintptr_t>(3u)));
    }
    return out;
}

template <bool FuseGating>
__device__ __forceinline__ DecF2 dec_eval_gating_typed(
    const DecodePagedArgs& args,
    const DecRawGating& in) {
#pragma clang fp contract(off)
    constexpr float kLog2E = 1.4426950408889634F;
    if constexpr (!FuseGating) {
        const float rg = dec_readfirstlane_f32(__uint_as_float(in.raw0));
        const float bt = dec_readfirstlane_f32(__uint_as_float(in.raw1));
        return DecF2{dec_readfirstlane_f32(dec_exp2f(rg * kLog2E)), bt};
    } else {
        const float a_f32 = (args.gating_ab_is_fp32 != 0)
            ? __uint_as_float(in.raw0)
            : dec_bf16_bits_to_f32(static_cast<std::uint16_t>((in.raw0 >> in.shift_a) & 0xffffu));
        const float b_f32 = (args.gating_ab_is_fp32 != 0)
            ? __uint_as_float(in.raw1)
            : dec_bf16_bits_to_f32(static_cast<std::uint16_t>((in.raw1 >> in.shift_b) & 0xffffu));
        const float dt_bias_f32 = (args.dt_bias_is_bf16 != 0)
            ? dec_bf16_bits_to_f32(static_cast<std::uint16_t>((in.dt_bias_bits >> in.shift_d) & 0xffffu))
            : __uint_as_float(in.dt_bias_bits);
        constexpr float kLn2 = 0.6931471805599453F;
        const float x = a_f32 + dt_bias_f32;
        const float bx = args.softplus_beta * x;
        const float softplus_x = (bx <= args.softplus_threshold)
            ? args.inv_softplus_beta * (dec_log2f(1.0F + dec_exp2f(bx * kLog2E)) * kLn2)
            : x;
        const float rg = -dec_exp2f(in.a_log_f32 * kLog2E) * softplus_x;
        const float bt = __builtin_amdgcn_rcpf(1.0F + dec_exp2f(fminf(-b_f32 * kLog2E, 88.0F)));
        return DecF2{dec_readfirstlane_f32(dec_exp2f(rg * kLog2E)), dec_readfirstlane_f32(bt)};
    }
}

template <bool L2Norm>
__device__ __forceinline__ void dec_prepare_qk_vec(
    DecU4Aligned4 qp,
    DecU4Aligned4 kp,
    float scale,
    float l2norm_eps,
    DecF4& q0, DecF4& q1,
    DecF4& k0, DecF4& k1) {
#pragma clang fp contract(off)
    const float u_scale = dec_readfirstlane_f32(scale);
    const DecF2 qa = dec_decode_bf16x2(qp[0]);
    const DecF2 qb = dec_decode_bf16x2(qp[1]);
    const DecF2 qc = dec_decode_bf16x2(qp[2]);
    const DecF2 qd = dec_decode_bf16x2(qp[3]);
    const DecF2 ka = dec_decode_bf16x2(kp[0]);
    const DecF2 kb = dec_decode_bf16x2(kp[1]);
    const DecF2 kc = dec_decode_bf16x2(kp[2]);
    const DecF2 kd = dec_decode_bf16x2(kp[3]);
    q0 = DecF4{qa[0], qa[1], qb[0], qb[1]};
    q1 = DecF4{qc[0], qc[1], qd[0], qd[1]};
    k0 = DecF4{ka[0], ka[1], kb[0], kb[1]};
    k1 = DecF4{kc[0], kc[1], kd[0], kd[1]};
    if constexpr (L2Norm) {
        const float u_eps = dec_readfirstlane_f32(l2norm_eps);
        dec_l2norm_qk_16_f32(q0, q1, k0, k1, u_eps);
    }
    q0 = dec_pk_mul_f32x4(q0, u_scale);
    q1 = dec_pk_mul_f32x4(q1, u_scale);
}

template <int kQuads>
__device__ __forceinline__ void fwd_decode_vfirst_bf16_reduce_store_o(
    float (&pq_sum)[kQuads],
    std::uint32_t* __restrict__ o_u32,
    int lane) {
#pragma clang fp contract(off)
    float out0[kQuads], out1[kQuads], out2[kQuads], out3[kQuads];
    dec_quad16_sum_batch<kQuads>(pq_sum, out0, out1, out2, out3);
    if (lane == 0) {
        std::uint32_t op[kQuads * 2];
#pragma unroll
        for (int q = 0; q < kQuads; ++q) {
            op[2 * q] = dec_pack_bf16x2_rne(out0[q], out1[q]);
            op[2 * q + 1] = dec_pack_bf16x2_rne(out2[q], out3[q]);
        }
        dec_store_o_packed<kQuads * 2>(o_u32, op);
    }
}

// ============================================================================
// Quarter-Wave FP32 V-first Core Helpers (Single-Pass 2/4-Quad + 2-Pass 8-Quad)
//   - 16 lanes/row (qwave = lane>>4 selects 4 V-rows, lane16 = lane&15 selects K):
//       h0 = row[lane16*4 + 0..3]       (offset: 0,    256 B contiguous/quarter-wave)
//       h1 = row[64 + lane16*4 + 0..3]  (offset: 256,  256 B contiguous/quarter-wave)
//   - `glc slc` on streaming state loads (bypasses L1 & L2 LRU -> keeps Q/K/V L1-hot!)
//   - `slc` on streaming state stores (zero L2 write-allocate thrashing!)
//   - Strict single `s_waitcnt vmcnt(0)` after issuing Q/K/gating/H -> 100% deterministic!
//   - Zero mid-kernel store waits on single-pass SV=2 (4-quad=16 rows) & SV=4/8/16 (2-quad=8 rows)!
// ============================================================================
struct DecQWaveQuadF32 {
    DecF4 h0;
    DecF4 h1;
};

template <int BaseByteOff>
__device__ __forceinline__ void dec_qw_load_quad_f32(
    const void* st_row_s, std::uint32_t voff_h, DecQWaveQuadF32& q) {
    static_assert(BaseByteOff >= 0 && BaseByteOff + 256 <= 4095);
    DecF4 a0, a1;
    asm volatile(
        "global_load_dwordx4 %0, %2, %3 offset:%4 glc slc\n\t"
        "global_load_dwordx4 %1, %2, %3 offset:%5 glc slc"
        : "=&v"(a0), "=&v"(a1)
        : "v"(voff_h), "s"(st_row_s), "n"(BaseByteOff), "n"(BaseByteOff + 256)
        : "memory");
    q.h0 = a0;
    q.h1 = a1;
}

template <int BaseByteOff>
__device__ __forceinline__ void dec_qw_store_quad_f32(
    void* dst_row_s, std::uint32_t voff_h, const DecQWaveQuadF32& q) {
    static_assert(BaseByteOff >= 0 && BaseByteOff + 256 <= 4095);
    asm volatile(
        "global_store_dwordx4 %0, %1, %3 offset:%4 slc\n\t"
        "global_store_dwordx4 %0, %2, %3 offset:%5 slc"
        :: "v"(voff_h), "v"(q.h0), "v"(q.h1), "s"(dst_row_s),
           "n"(BaseByteOff), "n"(BaseByteOff + 256)
        : "memory");
}

// Compute 1 quad (4 V-rows = 4 KiB R+W), emit 2x slc state stores early, and return reduced pq_sum.
__device__ __forceinline__ float dec_qw_compute_store_1quad_inplace(
    DecQWaveQuadF32& hq0,
    std::uint32_t vp0,
    std::uint32_t vp1,
    void* dst_row_s,
    std::uint32_t voff_h,
    DecF2 q0_lo, DecF2 q0_hi, DecF2 q1_lo, DecF2 q1_hi,
    DecF2 k0_lo, DecF2 k0_hi, DecF2 k1_lo, DecF2 k1_hi,
    DecF2 a2, float beta) {
#pragma clang fp contract(off)
    DecF2 h0_lo{hq0.h0[0], hq0.h0[1]};
    DecF2 h0_hi{hq0.h0[2], hq0.h0[3]};
    DecF2 h1_lo{hq0.h1[0], hq0.h1[1]};
    DecF2 h1_hi{hq0.h1[2], hq0.h1[3]};
    dec_pk_mul_f32_inplace(h0_lo, a2);
    dec_pk_mul_f32_inplace(h0_hi, a2);
    dec_pk_mul_f32_inplace(h1_lo, a2);
    dec_pk_mul_f32_inplace(h1_hi, a2);
    DecF2 acc = dec_pk_mul_f32(h0_lo, k0_lo);
    dec_pk_fma_f32_inplace(h0_hi, k0_hi, acc);
    dec_pk_fma_f32_inplace(h1_lo, k1_lo, acc);
    dec_pk_fma_f32_inplace(h1_hi, k1_hi, acc);
    const float pk_sum = dec_sum16_dpp(acc[0] + acc[1]);

    const DecF2 v01 = dec_decode_bf16x2(vp0);
    const DecF2 v23 = dec_decode_bf16x2(vp1);
    const float v_lane = dec_select_quad(v01[0], v01[1], v23[0], v23[1]);
    const float delta = beta * (v_lane - pk_sum);
    const DecF2 dl2{delta, delta};
    dec_pk_fma_f32_inplace(k0_lo, dl2, h0_lo);
    dec_pk_fma_f32_inplace(k0_hi, dl2, h0_hi);
    dec_pk_fma_f32_inplace(k1_lo, dl2, h1_lo);
    dec_pk_fma_f32_inplace(k1_hi, dl2, h1_hi);
    hq0.h0 = DecF4{h0_lo[0], h0_lo[1], h0_hi[0], h0_hi[1]};
    hq0.h1 = DecF4{h1_lo[0], h1_lo[1], h1_hi[0], h1_hi[1]};
    dec_qw_store_quad_f32<0>(dst_row_s, voff_h, hq0);

    DecF2 oacc = dec_pk_mul_f32(h0_lo, q0_lo);
    dec_pk_fma_f32_inplace(h0_hi, q0_hi, oacc);
    dec_pk_fma_f32_inplace(h1_lo, q1_lo, oacc);
    dec_pk_fma_f32_inplace(h1_hi, q1_hi, oacc);
    return dec_sum16_dpp(oacc[0] + oacc[1]);
}

// Compute 2 quads (8 V-rows = 8 KiB R+W), emit slc state stores IMMEDIATELY after each quad update
// to smooth HBM write bandwidth, and return reduced pq_sum[2].
__device__ __forceinline__ void dec_qw_compute_store_2quads_inplace(
    DecQWaveQuadF32& hq0,
    DecQWaveQuadF32& hq1,
    std::uint32_t vp0,
    std::uint32_t vp1,
    std::uint32_t vp2,
    std::uint32_t vp3,
    void* dst_row_s,
    std::uint32_t voff_h,
    DecF2 q0_lo, DecF2 q0_hi, DecF2 q1_lo, DecF2 q1_hi,
    DecF2 k0_lo, DecF2 k0_hi, DecF2 k1_lo, DecF2 k1_hi,
    DecF2 a2, float beta,
    float (&pq_sum)[2]) {
#pragma clang fp contract(off)
    DecF2 h0_lo[2], h0_hi[2], h1_lo[2], h1_hi[2];
    float pk_sum[2];

    {
        h0_lo[0] = DecF2{hq0.h0[0], hq0.h0[1]};
        h0_hi[0] = DecF2{hq0.h0[2], hq0.h0[3]};
        h1_lo[0] = DecF2{hq0.h1[0], hq0.h1[1]};
        h1_hi[0] = DecF2{hq0.h1[2], hq0.h1[3]};
        dec_pk_mul_f32_inplace(h0_lo[0], a2);
        dec_pk_mul_f32_inplace(h0_hi[0], a2);
        dec_pk_mul_f32_inplace(h1_lo[0], a2);
        dec_pk_mul_f32_inplace(h1_hi[0], a2);
        DecF2 acc = dec_pk_mul_f32(h0_lo[0], k0_lo);
        dec_pk_fma_f32_inplace(h0_hi[0], k0_hi, acc);
        dec_pk_fma_f32_inplace(h1_lo[0], k1_lo, acc);
        dec_pk_fma_f32_inplace(h1_hi[0], k1_hi, acc);
        pk_sum[0] = acc[0] + acc[1];
    }
    {
        h0_lo[1] = DecF2{hq1.h0[0], hq1.h0[1]};
        h0_hi[1] = DecF2{hq1.h0[2], hq1.h0[3]};
        h1_lo[1] = DecF2{hq1.h1[0], hq1.h1[1]};
        h1_hi[1] = DecF2{hq1.h1[2], hq1.h1[3]};
        dec_pk_mul_f32_inplace(h0_lo[1], a2);
        dec_pk_mul_f32_inplace(h0_hi[1], a2);
        dec_pk_mul_f32_inplace(h1_lo[1], a2);
        dec_pk_mul_f32_inplace(h1_hi[1], a2);
        DecF2 acc = dec_pk_mul_f32(h0_lo[1], k0_lo);
        dec_pk_fma_f32_inplace(h0_hi[1], k0_hi, acc);
        dec_pk_fma_f32_inplace(h1_lo[1], k1_lo, acc);
        dec_pk_fma_f32_inplace(h1_hi[1], k1_hi, acc);
        pk_sum[1] = acc[0] + acc[1];
    }
    dec_sum16_dpp_batch<2>(pk_sum);

    {
        const DecF2 v01 = dec_decode_bf16x2(vp0);
        const DecF2 v23 = dec_decode_bf16x2(vp1);
        const float v_lane = dec_select_quad(v01[0], v01[1], v23[0], v23[1]);
        const float delta = beta * (v_lane - pk_sum[0]);
        const DecF2 dl2{delta, delta};
        dec_pk_fma_f32_inplace(k0_lo, dl2, h0_lo[0]);
        dec_pk_fma_f32_inplace(k0_hi, dl2, h0_hi[0]);
        dec_pk_fma_f32_inplace(k1_lo, dl2, h1_lo[0]);
        dec_pk_fma_f32_inplace(k1_hi, dl2, h1_hi[0]);
        DecF2 acc = dec_pk_mul_f32(h0_lo[0], q0_lo);
        dec_pk_fma_f32_inplace(h0_hi[0], q0_hi, acc);
        dec_pk_fma_f32_inplace(h1_lo[0], q1_lo, acc);
        dec_pk_fma_f32_inplace(h1_hi[0], q1_hi, acc);
        pq_sum[0] = acc[0] + acc[1];
    }
    {
        const DecF2 v01 = dec_decode_bf16x2(vp2);
        const DecF2 v23 = dec_decode_bf16x2(vp3);
        const float v_lane = dec_select_quad(v01[0], v01[1], v23[0], v23[1]);
        const float delta = beta * (v_lane - pk_sum[1]);
        const DecF2 dl2{delta, delta};
        dec_pk_fma_f32_inplace(k0_lo, dl2, h0_lo[1]);
        dec_pk_fma_f32_inplace(k0_hi, dl2, h0_hi[1]);
        dec_pk_fma_f32_inplace(k1_lo, dl2, h1_lo[1]);
        dec_pk_fma_f32_inplace(k1_hi, dl2, h1_hi[1]);
        DecF2 acc = dec_pk_mul_f32(h0_lo[1], q0_lo);
        dec_pk_fma_f32_inplace(h0_hi[1], q0_hi, acc);
        dec_pk_fma_f32_inplace(h1_lo[1], q1_lo, acc);
        dec_pk_fma_f32_inplace(h1_hi[1], q1_hi, acc);
        pq_sum[1] = acc[0] + acc[1];
    }
    hq0.h0 = DecF4{h0_lo[0][0], h0_lo[0][1], h0_hi[0][0], h0_hi[0][1]};
    hq0.h1 = DecF4{h1_lo[0][0], h1_lo[0][1], h1_hi[0][0], h1_hi[0][1]};
    hq1.h0 = DecF4{h0_lo[1][0], h0_lo[1][1], h0_hi[1][0], h0_hi[1][1]};
    hq1.h1 = DecF4{h1_lo[1][0], h1_lo[1][1], h1_hi[1][0], h1_hi[1][1]};
    dec_qw_store_quad_f32<0>(dst_row_s, voff_h, hq0);
    dec_qw_store_quad_f32<2048>(dst_row_s, voff_h, hq1);
    dec_sum16_dpp_batch<2>(pq_sum);
}

template <int OByteOff>
__device__ __forceinline__ void dec_qw_store_o_1quad(
    float pq_sum, void* o_row_s, int lane) {
    const float o0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum), 0));
    const float o1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum), 16));
    const float o2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum), 32));
    const float o3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum), 48));
    if (lane == 0) {
        const DecU2Aligned4 ow{
            dec_pack_bf16x2_rne(o0, o1),
            dec_pack_bf16x2_rne(o2, o3)};
        const std::uint32_t vzero = 0u;
        asm volatile("global_store_dwordx2 %0, %1, %2 offset:%3"
                     :: "v"(vzero), "v"(ow), "s"(o_row_s), "n"(OByteOff) : "memory");
    }
}

template <int OByteOff>
__device__ __forceinline__ void dec_qw_store_o_2quads(
    const float (&pq_sum)[2], void* o_row_s, int lane) {
    const float o0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum[0]), 0));
    const float o1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum[0]), 16));
    const float o2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum[0]), 32));
    const float o3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum[0]), 48));
    const float o4 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum[1]), 0));
    const float o5 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum[1]), 16));
    const float o6 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum[1]), 32));
    const float o7 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum[1]), 48));
    if (lane == 0) {
        const DecU4Aligned4 ow{
            dec_pack_bf16x2_rne(o0, o1),
            dec_pack_bf16x2_rne(o2, o3),
            dec_pack_bf16x2_rne(o4, o5),
            dec_pack_bf16x2_rne(o6, o7)};
        const std::uint32_t vzero = 0u;
        asm volatile("global_store_dwordx4 %0, %1, %2 offset:%3"
                     :: "v"(vzero), "v"(ow), "s"(o_row_s), "n"(OByteOff) : "memory");
    }
}

template <int kQuadsPerWave>
__device__ __forceinline__ void dec_qw_compute_all_f32(
    const void* st_row_s,
    void* dst_row_s,
    const std::uint32_t* vp_all,
    const void* v_row_s,
    void* o_row_s,
    DecQWaveQuadF32* h_reg,
    DecF4 q0, DecF4 q1,
    DecF4 k0, DecF4 k1,
    float alpha, float beta,
    std::uint32_t voff_h,
    int lane) {
#pragma clang fp contract(off)
    const DecF2 q0_lo{q0[0], q0[1]};
    const DecF2 q0_hi{q0[2], q0[3]};
    const DecF2 q1_lo{q1[0], q1[1]};
    const DecF2 q1_hi{q1[2], q1[3]};
    const DecF2 k0_lo{k0[0], k0[1]};
    const DecF2 k0_hi{k0[2], k0[3]};
    const DecF2 k1_lo{k1[0], k1[1]};
    const DecF2 k1_hi{k1[2], k1[3]};
    const DecF2 a2{alpha, alpha};

    if constexpr (kQuadsPerWave == 1) {
        // Ultra-low-latency single-pass 1-quad (4 rows/wave = 2x dwordx4 upfront, tiny B!).
        const float pq = dec_qw_compute_store_1quad_inplace(
            h_reg[0], vp_all[0], vp_all[1],
            dst_row_s, voff_h, q0_lo, q0_hi, q1_lo, q1_hi, k0_lo, k0_hi, k1_lo, k1_hi, a2, beta);
        dec_qw_store_o_1quad<0>(pq, o_row_s, lane);
    } else if constexpr (kQuadsPerWave == 2) {
        // Single-pass 2-quad (8 rows/wave = 4x dwordx4 upfront, ZERO mid-kernel waits!).
        float pq[2];
        dec_qw_compute_store_2quads_inplace(
            h_reg[0], h_reg[1], vp_all[0], vp_all[1], vp_all[2], vp_all[3],
            dst_row_s, voff_h, q0_lo, q0_hi, q1_lo, q1_hi, k0_lo, k0_hi, k1_lo, k1_hi, a2, beta, pq);
        dec_qw_store_o_2quads<0>(pq, o_row_s, lane);
    } else if constexpr (kQuadsPerWave == 4) {
        // Flagship Single-Pass 4-quad (16 rows/wave = 8x dwordx4 upfront, ZERO mid-kernel waits!).
        float pq0[2], pq1[2];
        dec_qw_compute_store_2quads_inplace(
            h_reg[0], h_reg[1], vp_all[0], vp_all[1], vp_all[2], vp_all[3],
            dst_row_s, voff_h, q0_lo, q0_hi, q1_lo, q1_hi, k0_lo, k0_hi, k1_lo, k1_hi, a2, beta, pq0);
        __builtin_amdgcn_sched_barrier(0);
        void* const dst1_s = dec_sptr_mut(dst_row_s, 4096LL);
        dec_qw_compute_store_2quads_inplace(
            h_reg[2], h_reg[3], vp_all[4], vp_all[5], vp_all[6], vp_all[7],
            dst1_s, voff_h, q0_lo, q0_hi, q1_lo, q1_hi, k0_lo, k0_hi, k1_lo, k1_hi, a2, beta, pq1);
        dec_qw_store_o_2quads<0>(pq0, o_row_s, lane);
        dec_qw_store_o_2quads<16>(pq1, o_row_s, lane);
    } else {
        // 2-Pass 4-quad streaming (32 rows/wave = 8 quads, ONLY 1 mid-kernel wait!).
        static_assert(kQuadsPerWave == 8);
        float pq0[2], pq1[2];
        dec_qw_compute_store_2quads_inplace(
            h_reg[0], h_reg[1], vp_all[0], vp_all[1], vp_all[2], vp_all[3],
            dst_row_s, voff_h, q0_lo, q0_hi, q1_lo, q1_hi, k0_lo, k0_hi, k1_lo, k1_hi, a2, beta, pq0);
        __builtin_amdgcn_sched_barrier(0);
        void* const dst1_s = dec_sptr_mut(dst_row_s, 4096LL);
        dec_qw_compute_store_2quads_inplace(
            h_reg[2], h_reg[3], vp_all[4], vp_all[5], vp_all[6], vp_all[7],
            dst1_s, voff_h, q0_lo, q0_hi, q1_lo, q1_hi, k0_lo, k0_hi, k1_lo, k1_hi, a2, beta, pq1);

        // Issue Pass-1 4-quad (8x dwordx4) + V[8..15] BEFORE storing Pass-0 O!
        const void* const st2_s = dec_sptr_const(st_row_s, 8192LL);
        const void* const st3_s = dec_sptr_const(st_row_s, 12288LL);
        dec_qw_load_quad_f32<0>(st2_s, voff_h, h_reg[0]);
        dec_qw_load_quad_f32<2048>(st2_s, voff_h, h_reg[1]);
        dec_qw_load_quad_f32<0>(st3_s, voff_h, h_reg[2]);
        dec_qw_load_quad_f32<2048>(st3_s, voff_h, h_reg[3]);
        DecSqcU32* const vs = dec_sqc_addr<DecSqcU32*>(v_row_s);
        const std::uint32_t vp1[8] = {
            vs[8], vs[9], vs[10], vs[11], vs[12], vs[13], vs[14], vs[15]};

        dec_qw_store_o_2quads<0>(pq0, o_row_s, lane);
        dec_qw_store_o_2quads<16>(pq1, o_row_s, lane);

        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        asm volatile(""
                     : "+v"(h_reg[0].h0), "+v"(h_reg[0].h1), "+v"(h_reg[1].h0), "+v"(h_reg[1].h1),
                       "+v"(h_reg[2].h0), "+v"(h_reg[2].h1), "+v"(h_reg[3].h0), "+v"(h_reg[3].h1)
                     :: "memory");

        void* const dst2_s = dec_sptr_mut(dst_row_s, 8192LL);
        void* const dst3_s = dec_sptr_mut(dst_row_s, 12288LL);
        float pq2[2], pq3[2];
        dec_qw_compute_store_2quads_inplace(
            h_reg[0], h_reg[1], vp1[0], vp1[1], vp1[2], vp1[3],
            dst2_s, voff_h, q0_lo, q0_hi, q1_lo, q1_hi, k0_lo, k0_hi, k1_lo, k1_hi, a2, beta, pq2);
        __builtin_amdgcn_sched_barrier(0);
        dec_qw_compute_store_2quads_inplace(
            h_reg[2], h_reg[3], vp1[4], vp1[5], vp1[6], vp1[7],
            dst3_s, voff_h, q0_lo, q0_hi, q1_lo, q1_hi, k0_lo, k0_hi, k1_lo, k1_hi, a2, beta, pq3);
        dec_qw_store_o_2quads<32>(pq2, o_row_s, lane);
        dec_qw_store_o_2quads<48>(pq3, o_row_s, lane);
    }
}

// ============================================================================
// 1. Legacy & Ex V-first FP32 Decode Kernel (Quarter-Wave Single-Pass, 0 B LDS, 0 spill)
// ============================================================================
template <int SplitV, int WavesPerWg, bool L2Norm = false>
__global__ __launch_bounds__(64 * WavesPerWg, 2)
void fwd_decode_vfirst_kernel(
    const __hip_bfloat16* q_ptr,
    const __hip_bfloat16* k_ptr,
    const __hip_bfloat16* v_ptr,
    const float* raw_g_ptr,
    const float* beta_ptr,
    const float* state_ptr,
    __hip_bfloat16* __restrict__ o_ptr,
    float* new_state_ptr,
    int batch_size,
    int num_query_heads,
    int num_value_heads,
    float scale,
    float l2norm_eps) {
#pragma clang fp contract(off)
    static_assert(SplitV == 1 || SplitV == 2 || SplitV == 4 || SplitV == 8 || SplitV == 16);
    static_assert(WavesPerWg == 1 || WavesPerWg == 2 || WavesPerWg == 4);
    constexpr int kRowsPerWg = 128 / SplitV;
    constexpr int kRowsPerWave = kRowsPerWg / WavesPerWg;
    constexpr int kQuadsPerWave = kRowsPerWave / 4;
    static_assert(kQuadsPerWave == 1 || kQuadsPerWave == 2 || kQuadsPerWave == 4 || kQuadsPerWave == 8);
    constexpr int kInitQuads = (kQuadsPerWave == 1) ? 1 : ((kQuadsPerWave == 2) ? 2 : 4);

    const unsigned bidx = dec_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = dec_readfirstlane_i32(num_query_heads);
    const int nvh = dec_readfirstlane_i32(num_value_heads);
    const int bsz = dec_readfirstlane_i32(batch_size);

    int split_idx = 0, head_block = 0;
    if constexpr (SplitV == 1) {
        head_block = static_cast<int>(bidx);
    } else {
        split_idx = dec_readfirstlane_i32(static_cast<int>(bidx & static_cast<unsigned>(SplitV - 1)));
        head_block = dec_readfirstlane_i32(static_cast<int>(bidx / static_cast<unsigned>(SplitV)));
    }
    int b = 0, hv = 0, hq = 0;
    if (!dec_decode_head_block(head_block, bsz, nqh, nvh, b, hv, hq)) return;

    int wave = 0;
    if constexpr (WavesPerWg > 1) {
        wave = dec_readfirstlane_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    }
    const int lane = prim::lane_id();
    const int qwave = lane >> 4;
    const int lane16 = lane & 15;
    const int row_base = dec_readfirstlane_i32(split_idx * kRowsPerWg + wave * kRowsPerWave);

    const std::int64_t qk_base = (static_cast<std::int64_t>(b) * nqh + hq) * 128LL;
    const std::int64_t v_base = (static_cast<std::int64_t>(b) * nvh + hv) * 128LL;
    const std::int64_t slot = static_cast<std::int64_t>(b) * nvh + hv;
    const std::int64_t st_base = slot * 16384LL + static_cast<std::int64_t>(row_base) * 128LL;

    const void* const q_row_s = dec_sptr_const(q_ptr, qk_base * 2LL);
    const void* const k_row_s = dec_sptr_const(k_ptr, qk_base * 2LL);
    const void* const st_row_s = dec_sptr_const(state_ptr, st_base * 4LL);

    const std::uint32_t voff_qk = static_cast<std::uint32_t>(lane16) * 8u;
    const std::uint32_t voff_h = static_cast<std::uint32_t>(qwave * 512 + lane16 * 16);

    // Issue Q, K, AND ALL Pass-0 State H loads FIRST with ZERO SQC stall beforehand!
    DecU2Aligned4 q_lo_p, q_hi_p, k_lo_p, k_hi_p;
    asm volatile(
        "global_load_dwordx2 %0, %4, %5 offset:0\n\t"
        "global_load_dwordx2 %1, %4, %5 offset:128\n\t"
        "global_load_dwordx2 %2, %4, %6 offset:0\n\t"
        "global_load_dwordx2 %3, %4, %6 offset:128"
        : "=&v"(q_lo_p), "=&v"(q_hi_p), "=&v"(k_lo_p), "=&v"(k_hi_p)
        : "v"(voff_qk), "s"(q_row_s), "s"(k_row_s)
        : "memory");

    DecQWaveQuadF32 h_reg[kInitQuads];
    dec_qw_load_quad_f32<0>(st_row_s, voff_h, h_reg[0]);
    if constexpr (kInitQuads >= 2) {
        dec_qw_load_quad_f32<2048>(st_row_s, voff_h, h_reg[1]);
    }
    if constexpr (kInitQuads == 4) {
        const void* const st1_s = dec_sptr_const(st_row_s, 4096LL);
        dec_qw_load_quad_f32<0>(st1_s, voff_h, h_reg[2]);
        dec_qw_load_quad_f32<2048>(st1_s, voff_h, h_reg[3]);
    }
    __builtin_amdgcn_sched_barrier(0);

    // Overlap SQC V, raw_g, beta, dst_row_s, and exp2f(raw_g) with HBM RTT of Q/K/H!
    const void* const v_row_s = dec_sptr_const(v_ptr, (v_base + row_base) * 2LL);
    void* const o_row_s = dec_sptr_mut(o_ptr, (v_base + row_base) * 2LL);
    void* const dst_row_s = dec_sptr_mut(new_state_ptr, st_base * 4LL);
    const float raw_g = *dec_sqc_addr<DecSqcF32*>(raw_g_ptr + slot);
    const float beta = *dec_sqc_addr<DecSqcF32*>(beta_ptr + slot);
    DecSqcU32* const vs = dec_sqc_addr<DecSqcU32*>(v_row_s);
    std::uint32_t vp_init[kInitQuads * 2];
#pragma unroll
    for (int i = 0; i < kInitQuads * 2; ++i) vp_init[i] = vs[i];
    const float alpha = dec_exp2f(dec_readfirstlane_f32(raw_g) * 1.4426950408889634F);
    const float u_beta = dec_readfirstlane_f32(beta);
    __builtin_amdgcn_sched_barrier(0);

    // Single deterministic wait for ALL VMEM loads (Q, K, H).
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    asm volatile(""
                 : "+v"(q_lo_p), "+v"(q_hi_p), "+v"(k_lo_p), "+v"(k_hi_p) :: "memory");
#pragma unroll
    for (int i = 0; i < kInitQuads; ++i) {
        asm volatile("" : "+v"(h_reg[i].h0), "+v"(h_reg[i].h1) :: "memory");
    }

    DecF4 q0, q1, k0, k1;
    dec_prepare_qk_vec<L2Norm>(
        DecU4Aligned4{q_lo_p[0], q_lo_p[1], q_hi_p[0], q_hi_p[1]},
        DecU4Aligned4{k_lo_p[0], k_lo_p[1], k_hi_p[0], k_hi_p[1]},
        scale, l2norm_eps, q0, q1, k0, k1);

    dec_qw_compute_all_f32<kQuadsPerWave>(
        st_row_s, dst_row_s, vp_init, v_row_s, o_row_s, h_reg,
        q0, q1, k0, k1, alpha, u_beta, voff_h, lane);
}

// ============================================================================
// 2. Flagship Paged V-first FP32 Decode Kernel (Quarter-Wave Single-Pass, 0 B LDS, 0 spill)
//    - FuseGating compile-time specialized (0 runtime gating branches)
//    - t=0 parallel Q/K (VMEM) + slot_idx (SQC) -> immediate Pass-0 H loads (glc slc, 0 SQC stall!)
//    - Pure-SQC V + gating (softplus + exp2f + rcpf) overlapped 100% with H HBM RTT!
//    - Strict single s_waitcnt vmcnt(0) (+ drain on invalid_slot) -> 100% bit-exact deterministic!
// ============================================================================
template <int SplitV, int WavesPerWg, bool L2Norm = false, bool FuseGating = true>
__global__ __launch_bounds__(64 * WavesPerWg, 2)
void fwd_decode_paged_vfirst_kernel(
    const __hip_bfloat16* q_ptr,
    const __hip_bfloat16* k_ptr,
    const __hip_bfloat16* v_ptr,
    const float* raw_g_ptr,
    const float* beta_ptr,
    const float* state_ptr,
    __hip_bfloat16* __restrict__ o_ptr,
    float* new_state_ptr,
    int batch_size,
    int num_query_heads,
    int num_value_heads,
    float scale,
    float l2norm_eps,
    DecodePagedArgs args) {
#pragma clang fp contract(off)
    static_assert(SplitV == 1 || SplitV == 2 || SplitV == 4 || SplitV == 8 || SplitV == 16);
    static_assert(WavesPerWg == 1 || WavesPerWg == 2 || WavesPerWg == 4);
    constexpr int kRowsPerWg = 128 / SplitV;
    constexpr int kRowsPerWave = kRowsPerWg / WavesPerWg;
    constexpr int kQuadsPerWave = kRowsPerWave / 4;
    static_assert(kQuadsPerWave == 1 || kQuadsPerWave == 2 || kQuadsPerWave == 4 || kQuadsPerWave == 8);
    constexpr int kInitQuads = (kQuadsPerWave == 1) ? 1 : ((kQuadsPerWave == 2) ? 2 : 4);

    const unsigned bidx = dec_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = dec_readfirstlane_i32(num_query_heads);
    const int nvh = dec_readfirstlane_i32(num_value_heads);
    const int bsz = dec_readfirstlane_i32(batch_size);

    int split_idx = 0, head_block = 0;
    if constexpr (SplitV == 1) {
        head_block = static_cast<int>(bidx);
    } else {
        split_idx = dec_readfirstlane_i32(static_cast<int>(bidx & static_cast<unsigned>(SplitV - 1)));
        head_block = dec_readfirstlane_i32(static_cast<int>(bidx / static_cast<unsigned>(SplitV)));
    }
    int b = 0, hv = 0, hq = 0;
    if (!dec_decode_head_block(head_block, bsz, nqh, nvh, b, hv, hq)) return;

    int wave = 0;
    if constexpr (WavesPerWg > 1) {
        wave = dec_readfirstlane_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    }
    const int lane = prim::lane_id();
    const int qwave = lane >> 4;
    const int lane16 = lane & 15;
    const int row_base = dec_readfirstlane_i32(split_idx * kRowsPerWg + wave * kRowsPerWave);

    const std::int64_t o_base = (static_cast<std::int64_t>(b) * nvh + hv) * 128LL;
    const std::int64_t q_base =
        static_cast<std::int64_t>(b) * args.q_row_stride_elems + static_cast<std::int64_t>(hq) * 128LL;
    const std::int64_t k_base =
        static_cast<std::int64_t>(b) * args.k_row_stride_elems + static_cast<std::int64_t>(hq) * 128LL;
    const std::int64_t v_base =
        static_cast<std::int64_t>(b) * args.v_row_stride_elems + static_cast<std::int64_t>(hv) * 128LL;
    const std::int64_t g_slot = static_cast<std::int64_t>(b) * nvh + hv;

    const void* const q_row_s = dec_sptr_const(q_ptr, q_base * 2LL);
    const void* const k_row_s = dec_sptr_const(k_ptr, k_base * 2LL);
    const void* const v_row_s = dec_sptr_const(v_ptr, (v_base + row_base) * 2LL);
    void* const o_row_s = dec_sptr_mut(o_ptr, (o_base + row_base) * 2LL);

    // Issue Q, K (VMEM) + slot_idx (SQC) + branchless 1-RTT gating (SQC) + V (SQC) ALL AT t=0!
    // Eliminates the 2nd SQC RTT on cold L2 while keeping 100% deterministic vmcnt(0) on invalid_slot!
    const std::uint32_t voff_qk = static_cast<std::uint32_t>(lane16) * 8u;
    DecU2Aligned4 q_lo_p, q_hi_p, k_lo_p, k_hi_p;
    asm volatile(
        "global_load_dwordx2 %0, %4, %5 offset:0\n\t"
        "global_load_dwordx2 %1, %4, %5 offset:128\n\t"
        "global_load_dwordx2 %2, %4, %6 offset:0\n\t"
        "global_load_dwordx2 %3, %4, %6 offset:128"
        : "=&v"(q_lo_p), "=&v"(q_hi_p), "=&v"(k_lo_p), "=&v"(k_hi_p)
        : "v"(voff_qk), "s"(q_row_s), "s"(k_row_s)
        : "memory");

    const std::int64_t slot_idx = dec_resolve_slot_idx_sqc(args, b);
    const DecRawGating raw_gate = dec_start_gating_typed<FuseGating>(args, raw_g_ptr, beta_ptr, g_slot, hv);
    DecSqcU32* const vs = dec_sqc_addr<DecSqcU32*>(v_row_s);
    std::uint32_t vp_init[kInitQuads * 2];
#pragma unroll
    for (int i = 0; i < kInitQuads * 2; ++i) vp_init[i] = vs[i];

    const bool invalid_slot =
        (slot_idx < 0) || (args.num_state_slots > 0 && slot_idx >= args.num_state_slots);
    if (__builtin_expect(invalid_slot, 0)) {
        // Drain in-flight Q/K VMEM loads before zero-storing o_row_s so they cannot race on v[0:3]!
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane == 0) {
            std::uint32_t zp[kRowsPerWave / 2]{};
            dec_store_o_packed<kRowsPerWave / 2>(reinterpret_cast<std::uint32_t*>(o_row_s), zp);
        }
        return;
    }

    const std::int64_t st_base =
        slot_idx * args.state_slot_stride_elems +
        static_cast<std::int64_t>(hv) * 16384LL +
        static_cast<std::int64_t>(row_base) * 128LL;
    const void* const st_row_s = dec_sptr_const(state_ptr, st_base * 4LL);
    const std::uint32_t voff_h = static_cast<std::uint32_t>(qwave * 512 + lane16 * 16);

    // Issue ALL Pass-0 State H loads (glc slc) immediately!
    DecQWaveQuadF32 h_reg[kInitQuads];
    dec_qw_load_quad_f32<0>(st_row_s, voff_h, h_reg[0]);
    if constexpr (kInitQuads >= 2) {
        dec_qw_load_quad_f32<2048>(st_row_s, voff_h, h_reg[1]);
    }
    if constexpr (kInitQuads == 4) {
        const void* const st1_s = dec_sptr_const(st_row_s, 4096LL);
        dec_qw_load_quad_f32<0>(st1_s, voff_h, h_reg[2]);
        dec_qw_load_quad_f32<2048>(st1_s, voff_h, h_reg[3]);
    }
    __builtin_amdgcn_sched_barrier(0);

    // Evaluate softplus/exp2f/rcpf (inputs ALREADY in SGPRs!) + dst_row_s while H flies from HBM!
    void* const dst_row_s = dec_sptr_mut(new_state_ptr, st_base * 4LL);
    const DecF2 ab = dec_eval_gating_typed<FuseGating>(args, raw_gate);
    __builtin_amdgcn_sched_barrier(0);

    // Single deterministic wait for ALL VMEM loads (Q, K, H).
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    asm volatile(""
                 : "+v"(q_lo_p), "+v"(q_hi_p), "+v"(k_lo_p), "+v"(k_hi_p) :: "memory");
#pragma unroll
    for (int i = 0; i < kInitQuads; ++i) {
        asm volatile("" : "+v"(h_reg[i].h0), "+v"(h_reg[i].h1) :: "memory");
    }

    DecF4 q0, q1, k0, k1;
    dec_prepare_qk_vec<L2Norm>(
        DecU4Aligned4{q_lo_p[0], q_lo_p[1], q_hi_p[0], q_hi_p[1]},
        DecU4Aligned4{k_lo_p[0], k_lo_p[1], k_hi_p[0], k_hi_p[1]},
        scale, l2norm_eps, q0, q1, k0, k1);

    dec_qw_compute_all_f32<kQuadsPerWave>(
        st_row_s, dst_row_s, vp_init, v_row_s, o_row_s, h_reg,
        q0, q1, k0, k1, ab[0], ab[1], voff_h, lane);
}

// ============================================================================
// 3. Flagship Paged V-first BF16 Decode Kernel (zero LDS, zero barrier, 0 spill)
//    Quarter-wave (16 lanes x 8 BF16 = 16 B dwordx4), multi-packet preload,
//    streaming slc state R/W, wave64 DPP quad16 reductions.
// ============================================================================
template <int SplitV, int WavesPerWg, bool L2Norm = false, bool UseSqc = false, bool SlcLoad = true>
__global__ __launch_bounds__(64 * WavesPerWg)
void fwd_decode_paged_vfirst_bf16_kernel(
    const __hip_bfloat16* q_ptr,
    const __hip_bfloat16* k_ptr,
    const __hip_bfloat16* v_ptr,
    const float* raw_g_ptr,
    const float* beta_ptr,
    const void* state_ptr,
    __hip_bfloat16* __restrict__ o_ptr,
    void* new_state_ptr,
    int batch_size,
    int num_query_heads,
    int num_value_heads,
    float scale,
    float l2norm_eps,
    DecodePagedArgs args) {
#pragma clang fp contract(off)
    static_assert(SplitV == 1 || SplitV == 2 || SplitV == 4 || SplitV == 8 || SplitV == 16);
    static_assert(WavesPerWg == 2 || WavesPerWg == 4);
    constexpr int kRowsPerWg = 128 / SplitV;
    constexpr int kRowsPerWave = kRowsPerWg / WavesPerWg;
    constexpr int kQuadsPerWave = kRowsPerWave / 4;
    constexpr int kPairsPerWave = kRowsPerWave / 2;
    static_assert((kRowsPerWave & 3) == 0 && kQuadsPerWave >= 1 && kQuadsPerWave <= 8);

    const unsigned bidx = dec_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = dec_readfirstlane_i32(num_query_heads);
    const int nvh = dec_readfirstlane_i32(num_value_heads);
    const int bsz = dec_readfirstlane_i32(batch_size);

    int split_idx = 0;
    int head_block = 0;
    if constexpr (SplitV == 1) {
        head_block = static_cast<int>(bidx);
    } else {
        split_idx = dec_readfirstlane_i32(static_cast<int>(bidx & static_cast<unsigned>(SplitV - 1)));
        head_block = dec_readfirstlane_i32(static_cast<int>(bidx / static_cast<unsigned>(SplitV)));
    }

    int b = 0, hv = 0, hq = 0;
    if (!dec_decode_head_block(head_block, bsz, nqh, nvh, b, hv, hq)) return;

    const int wave = dec_readfirstlane_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    const int lane = prim::lane_id();
    const int qwave = lane >> 4;
    const int lane16 = lane & 15;
    const int row_base = dec_readfirstlane_i32(split_idx * kRowsPerWg + wave * kRowsPerWave);

    const std::int64_t o_base = (static_cast<std::int64_t>(b) * nvh + hv) * 128LL;
    const std::int64_t q_base =
        static_cast<std::int64_t>(b) * args.q_row_stride_elems + static_cast<std::int64_t>(hq) * 128LL;
    const std::int64_t k_base =
        static_cast<std::int64_t>(b) * args.k_row_stride_elems + static_cast<std::int64_t>(hq) * 128LL;
    const std::int64_t v_base =
        static_cast<std::int64_t>(b) * args.v_row_stride_elems + static_cast<std::int64_t>(hv) * 128LL;
    const std::int64_t g_slot = static_cast<std::int64_t>(b) * nvh + hv;

    // Issue Q, K, V, and gating concurrently at t=0 to overlap with slot_idx lookup!
    const DecU4Aligned4 qp =
        *(DecConstGlobalU4*)(reinterpret_cast<const std::uint32_t*>(q_ptr + q_base) + lane16 * 4);
    const DecU4Aligned4 kp =
        *(DecConstGlobalU4*)(reinterpret_cast<const std::uint32_t*>(k_ptr + k_base) + lane16 * 4);
    constexpr int kPassQuads = (kQuadsPerWave == 8) ? 4 : kQuadsPerWave;
    std::uint32_t vp[kPassQuads * 2];
    const std::uint32_t* const v_u32 = reinterpret_cast<const std::uint32_t*>(v_ptr + v_base + row_base);
    dec_load_v_packed<kPassQuads * 2>(v_u32, vp);
    const DecRawGating raw_gate = dec_load_gating_raw<UseSqc>(args, raw_g_ptr, beta_ptr, g_slot, hv);

    const std::int64_t slot_idx = dec_resolve_slot_idx_sqc(args, b);
    const bool invalid_slot =
        (slot_idx < 0) || (args.num_state_slots > 0 && slot_idx >= args.num_state_slots);
    std::uint32_t* const o_u32 = reinterpret_cast<std::uint32_t*>(o_ptr + o_base + row_base);
    if (invalid_slot) {
        if (lane == 0) {
            std::uint32_t zp[kPairsPerWave]{};
            dec_store_o_packed<kPairsPerWave>(o_u32, zp);
        }
        return;
    }

    const std::int64_t st_base =
        slot_idx * args.state_slot_stride_elems + static_cast<std::int64_t>(hv) * 16384LL;
    const auto* const st_bf16 = static_cast<const std::uint16_t*>(state_ptr);
    auto* const dst_bf16 = static_cast<std::uint16_t*>(new_state_ptr);
    const std::uint32_t* const st_u32 = reinterpret_cast<const std::uint32_t*>(
        st_bf16 + st_base + static_cast<std::int64_t>(row_base + qwave) * 128LL + lane16 * 8);
    std::uint32_t* const dst_u32 = reinterpret_cast<std::uint32_t*>(
        dst_bf16 + st_base + static_cast<std::int64_t>(row_base + qwave) * 128LL + lane16 * 8);

    // Issue pass-0 state loads FIRST so HBM RTT overlaps Q/K L2Norm & gating math!
    DecU4Aligned4 h_raw[kPassQuads];
    dec_load_bf16_pass<kPassQuads, SlcLoad>(st_u32, h_raw);

    DecF4 q0, q1, k0, k1;
    dec_prepare_qk_vec<L2Norm>(qp, kp, scale, l2norm_eps, q0, q1, k0, k1);
    const DecF2 gb = dec_eval_gating(args, raw_gate);
    const float alpha = dec_exp2f(gb[0] * 1.4426950408889634F);
    const float beta = gb[1];

    if constexpr (kQuadsPerWave == 8) {
        float pq0[4];
        fwd_decode_vfirst_bf16_compute_store<4>(
            h_raw, vp, dst_u32, q0, q1, k0, k1, alpha, beta, pq0);
        dec_load_bf16_pass<4, SlcLoad>(st_u32 + 1024, h_raw);
        dec_load_v_packed<8>(v_u32 + 8, vp);
        fwd_decode_vfirst_bf16_reduce_store_o<4>(pq0, o_u32, lane);

        float pq1[4];
        fwd_decode_vfirst_bf16_compute_store<4>(
            h_raw, vp, dst_u32 + 1024, q0, q1, k0, k1, alpha, beta, pq1);
        fwd_decode_vfirst_bf16_reduce_store_o<4>(pq1, o_u32 + 8, lane);
    } else {
        float pq[kPassQuads];
        fwd_decode_vfirst_bf16_compute_store<kPassQuads>(
            h_raw, vp, dst_u32, q0, q1, k0, k1, alpha, beta, pq);
        fwd_decode_vfirst_bf16_reduce_store_o<kPassQuads>(pq, o_u32, lane);
    }
}

// ============================================================================
// 4. High-Bandwidth K-first Decode Kernels (Legacy + Paged, FP32 & BF16, 0 B LDS, 0 spill)
//    - Interleaved K-row mapping (`1024 B` stride for FP32 VG=4, `512 B` stride for BF16!)
//      eliminates 4 KiB / 8 KiB power-of-2 L2/HBM bank aliasing!
//    - Pass-1/Pass-2 CSE barrier on k_lo/k_hi cuts VGPR bloat by -32 VGPRs -> 40 w/CU (VG=4 & BF16)!
//    - Pure-SQC gating evaluated WHILE H loads fly in from HBM (glc slc loads, slc stores)!
// ============================================================================
__device__ __forceinline__ float dec_quad_bcast_f32(float v, int quad_lane) {
    switch (quad_lane) {
        case 0: return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x00, 15, 15, true));
        case 1: return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x55, 15, 15, true));
        case 2: return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xAA, 15, 15, true));
        default: return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xFF, 15, 15, true));
    }
}

__device__ __forceinline__ float dec_cndmask_hi4_f32(float lo4_val, float hi4_val) {
    float out;
    const std::uint64_t m_hi4 = 0xf0f0f0f0f0f0f0f0ull;
    asm volatile("v_cndmask_b32_e64 %0, %1, %2, %3"
                 : "=v"(out) : "v"(lo4_val), "v"(hi4_val), "s"(m_hi4));
    return out;
}

template <bool L2Norm, int VGroups, bool HasPagedGate, bool FuseGating>
__device__ __forceinline__ void fwd_decode_kfirst_f32_body(
    const void* q_row_s,
    const void* k_row_s,
    const void* v_row_s,
    void* o_row_s,
    const void* st_head_s,
    void* dst_head_s,
    const DecodePagedArgs* paged_args,
    const float* raw_g_ptr,
    const float* beta_ptr,
    std::int64_t g_slot,
    int hv,
    float pre_alpha,
    float pre_beta,
    float u_scale,
    float l2norm_eps,
    int split_wave,
    int lane) {
#pragma clang fp contract(off)
    static_assert(VGroups == 4 || VGroups == 8);
    constexpr int kRowsPerLane = (VGroups == 8) ? 16 : 8;
    const int klane = (VGroups == 8) ? (lane >> 3) : (lane >> 2);
    const int vlane = lane & (VGroups - 1);
    const int vcol = split_wave * (VGroups * 4) + vlane * 4;

    // Interleaved K-row bijection:
    //   VG=4: row = j*32 + klane*2 + {0,1}  -> 1,024 B klane stride (ZERO 4 KiB aliasing!)
    //   VG=8: row = blk*32 + klane*4 + 0..3 -> 2,048 B klane stride (ZERO 8 KiB aliasing!)
    const std::uint32_t qk_idx = (VGroups == 8)
        ? static_cast<std::uint32_t>((vlane >> 1) * 16 + klane * 2 + (vlane & 1))
        : static_cast<std::uint32_t>(vlane * 16 + klane);
    const std::uint32_t voff_qk = qk_idx * 4u;
    const std::uint32_t voff_vo = static_cast<std::uint32_t>(vcol) * 2u;
    const std::uint32_t voff_h = (VGroups == 8)
        ? static_cast<std::uint32_t>((klane * 4) * 128 + vcol) * 4u
        : static_cast<std::uint32_t>((klane * 2) * 128 + vcol) * 4u;

    // Issue Q, K, V, AND ALL State H loads (glc slc) IMMEDIATELY with ZERO SQC stall beforehand!
    std::uint32_t qw = 0u, kw = 0u;
    DecU2Aligned4 vw{0u, 0u};
    asm volatile(
        "global_load_dword %0, %3, %5 offset:0\n\t"
        "global_load_dword %1, %3, %6 offset:0\n\t"
        "global_load_dwordx2 %2, %4, %7 offset:0"
        : "=&v"(qw), "=&v"(kw), "=&v"(vw)
        : "v"(voff_qk), "v"(voff_vo), "s"(q_row_s), "s"(k_row_s), "s"(v_row_s)
        : "memory");

    const void* const st_s[4] = {
        st_head_s,
        dec_sptr_const(st_head_s, 16384LL),
        dec_sptr_const(st_head_s, 32768LL),
        dec_sptr_const(st_head_s, 49152LL)};
    DecF4 h[kRowsPerLane];
    if constexpr (VGroups == 4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            asm volatile("global_load_dwordx4 %0, %1, %2 offset:0 glc slc"
                         : "=&v"(h[2 * j + 0]) : "v"(voff_h), "s"(st_s[j]) : "memory");
            asm volatile("global_load_dwordx4 %0, %1, %2 offset:512 glc slc"
                         : "=&v"(h[2 * j + 1]) : "v"(voff_h), "s"(st_s[j]) : "memory");
        }
    } else {
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                asm volatile("global_load_dwordx4 %0, %1, %2 offset:%3 glc slc"
                             : "=&v"(h[blk * 4 + r])
                             : "v"(voff_h), "s"(st_s[blk]), "n"(r * 512)
                             : "memory");
            }
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    // Overlap pure-SQC gating loads + softplus/exp2f/rcpf AND dst SGPR pointers 100% with H HBM RTT!
    float alpha = pre_alpha;
    float beta = pre_beta;
    if constexpr (HasPagedGate) {
        const DecRawGating raw_gate =
            dec_start_gating_typed<FuseGating>(*paged_args, raw_g_ptr, beta_ptr, g_slot, hv);
        const DecF2 ab = dec_eval_gating_typed<FuseGating>(*paged_args, raw_gate);
        alpha = ab[0];
        beta = ab[1];
    }
    void* const dst_s[4] = {
        dst_head_s,
        dec_sptr_mut(dst_head_s, 16384LL),
        dec_sptr_mut(dst_head_s, 32768LL),
        dec_sptr_mut(dst_head_s, 49152LL)};
    __builtin_amdgcn_sched_barrier(0);

    // Single deterministic wait for ALL VMEM loads (Q, K, V, H).
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" : "+v"(qw), "+v"(kw), "+v"(vw) :: "memory");
#pragma unroll
    for (int r = 0; r < kRowsPerLane; ++r) {
        asm volatile("" : "+v"(h[r]) :: "memory");
    }

    DecF2 q_f2 = dec_decode_bf16x2(qw);
    DecF2 k_f2 = dec_decode_bf16x2(kw);
    if constexpr (L2Norm) {
        const float u_eps = dec_readfirstlane_f32(l2norm_eps);
        dec_l2norm_qk_wave64_f32(q_f2, k_f2, u_eps);
    }
    q_f2 = dec_pk_mul_f32(q_f2, DecF2{u_scale, u_scale});

    DecF2 k_lo = k_f2, k_hi = k_f2;
    if constexpr (VGroups == 8) {
        float kp0, kp1;
        asm volatile(
            "ds_swizzle_b32 %0, %2 offset:0x101F\n\t"
            "ds_swizzle_b32 %1, %3 offset:0x101F\n\t"
            "s_waitcnt lgkmcnt(0)"
            : "=&v"(kp0), "=&v"(kp1)
            : "v"(k_f2[0]), "v"(k_f2[1]));
        k_lo = DecF2{dec_cndmask_hi4_f32(k_f2[0], kp0), dec_cndmask_hi4_f32(k_f2[1], kp1)};
        k_hi = DecF2{dec_cndmask_hi4_f32(kp0, k_f2[0]), dec_cndmask_hi4_f32(kp1, k_f2[1])};
    }

    const DecF2 a2{alpha, alpha};
    DecF2 old_lo{0.0F, 0.0F}, old_hi{0.0F, 0.0F};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float k0 = dec_quad_bcast_f32(k_lo[0], j);
        const float k1 = dec_quad_bcast_f32(k_lo[1], j);
        const DecF2 k0v{k0, k0};
        const DecF2 k1v{k1, k1};
        {
            const int r = 2 * j;
            DecF2 lo{h[r][0], h[r][1]};
            DecF2 hi{h[r][2], h[r][3]};
            dec_pk_mul_f32_inplace(lo, a2);
            dec_pk_mul_f32_inplace(hi, a2);
            h[r] = DecF4{lo[0], lo[1], hi[0], hi[1]};
            dec_pk_fma_f32_inplace(lo, k0v, old_lo);
            dec_pk_fma_f32_inplace(hi, k0v, old_hi);
        }
        {
            const int r = 2 * j + 1;
            DecF2 lo{h[r][0], h[r][1]};
            DecF2 hi{h[r][2], h[r][3]};
            dec_pk_mul_f32_inplace(lo, a2);
            dec_pk_mul_f32_inplace(hi, a2);
            h[r] = DecF4{lo[0], lo[1], hi[0], hi[1]};
            dec_pk_fma_f32_inplace(lo, k1v, old_lo);
            dec_pk_fma_f32_inplace(hi, k1v, old_hi);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    if constexpr (VGroups == 8) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float k0 = dec_quad_bcast_f32(k_hi[0], j);
            const float k1 = dec_quad_bcast_f32(k_hi[1], j);
            const DecF2 k0v{k0, k0};
            const DecF2 k1v{k1, k1};
            {
                const int r = 8 + 2 * j;
                DecF2 lo{h[r][0], h[r][1]};
                DecF2 hi{h[r][2], h[r][3]};
                dec_pk_mul_f32_inplace(lo, a2);
                dec_pk_mul_f32_inplace(hi, a2);
                h[r] = DecF4{lo[0], lo[1], hi[0], hi[1]};
                dec_pk_fma_f32_inplace(lo, k0v, old_lo);
                dec_pk_fma_f32_inplace(hi, k0v, old_hi);
            }
            {
                const int r = 8 + 2 * j + 1;
                DecF2 lo{h[r][0], h[r][1]};
                DecF2 hi{h[r][2], h[r][3]};
                dec_pk_mul_f32_inplace(lo, a2);
                dec_pk_mul_f32_inplace(hi, a2);
                h[r] = DecF4{lo[0], lo[1], hi[0], hi[1]};
                dec_pk_fma_f32_inplace(lo, k1v, old_lo);
                dec_pk_fma_f32_inplace(hi, k1v, old_hi);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        dec_k8_sum_f4(old_lo, old_hi, lane);
    } else {
        dec_k16_sum_f4(old_lo, old_hi, lane);
    }

    // Break LLVM Pass-1 -> Pass-2 CSE of quad_bcast(k) (saves up to 32 VGPRs -> 40 w/CU!).
    asm volatile("" : "+v"(k_lo));
    if constexpr (VGroups == 8) {
        asm volatile("" : "+v"(k_hi));
    }

    DecF2 q_lo = q_f2, q_hi = q_f2;
    if constexpr (VGroups == 8) {
        float qp0, qp1;
        asm volatile(
            "ds_swizzle_b32 %0, %2 offset:0x101F\n\t"
            "ds_swizzle_b32 %1, %3 offset:0x101F\n\t"
            "s_waitcnt lgkmcnt(0)"
            : "=&v"(qp0), "=&v"(qp1)
            : "v"(q_f2[0]), "v"(q_f2[1]));
        q_lo = DecF2{dec_cndmask_hi4_f32(q_f2[0], qp0), dec_cndmask_hi4_f32(q_f2[1], qp1)};
        q_hi = DecF2{dec_cndmask_hi4_f32(qp0, q_f2[0]), dec_cndmask_hi4_f32(qp1, q_f2[1])};
    }

    const DecF2 v0 = dec_decode_bf16x2(vw[0]);
    const DecF2 v1 = dec_decode_bf16x2(vw[1]);
    const DecF2 d_lo{beta * (v0[0] - old_lo[0]), beta * (v0[1] - old_lo[1])};
    const DecF2 d_hi{beta * (v1[0] - old_hi[0]), beta * (v1[1] - old_hi[1])};

    DecF2 out_lo{0.0F, 0.0F}, out_hi{0.0F, 0.0F};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float k0 = dec_quad_bcast_f32(k_lo[0], j);
        const float k1 = dec_quad_bcast_f32(k_lo[1], j);
        const float q0 = dec_quad_bcast_f32(q_lo[0], j);
        const float q1 = dec_quad_bcast_f32(q_lo[1], j);
        const int blk = (VGroups == 8) ? (j >> 1) : j;
        {
            const int r = 2 * j;
            DecF2 lo{h[r][0], h[r][1]};
            DecF2 hi{h[r][2], h[r][3]};
            dec_pk_fma_f32_inplace(d_lo, DecF2{k0, k0}, lo);
            dec_pk_fma_f32_inplace(d_hi, DecF2{k0, k0}, hi);
            const DecF4 hw{lo[0], lo[1], hi[0], hi[1]};
            if constexpr (VGroups == 4) {
                asm volatile("global_store_dwordx4 %0, %1, %2 offset:0 slc"
                             :: "v"(voff_h), "v"(hw), "s"(dst_s[blk]) : "memory");
            } else {
                asm volatile("global_store_dwordx4 %0, %1, %2 offset:%3 slc"
                             :: "v"(voff_h), "v"(hw), "s"(dst_s[blk]), "n"((j & 1) * 1024) : "memory");
            }
            dec_pk_fma_f32_inplace(lo, DecF2{q0, q0}, out_lo);
            dec_pk_fma_f32_inplace(hi, DecF2{q0, q0}, out_hi);
        }
        {
            const int r = 2 * j + 1;
            DecF2 lo{h[r][0], h[r][1]};
            DecF2 hi{h[r][2], h[r][3]};
            dec_pk_fma_f32_inplace(d_lo, DecF2{k1, k1}, lo);
            dec_pk_fma_f32_inplace(d_hi, DecF2{k1, k1}, hi);
            const DecF4 hw{lo[0], lo[1], hi[0], hi[1]};
            if constexpr (VGroups == 4) {
                asm volatile("global_store_dwordx4 %0, %1, %2 offset:512 slc"
                             :: "v"(voff_h), "v"(hw), "s"(dst_s[blk]) : "memory");
            } else {
                asm volatile("global_store_dwordx4 %0, %1, %2 offset:%3 slc"
                             :: "v"(voff_h), "v"(hw), "s"(dst_s[blk]), "n"((j & 1) * 1024 + 512) : "memory");
            }
            dec_pk_fma_f32_inplace(lo, DecF2{q1, q1}, out_lo);
            dec_pk_fma_f32_inplace(hi, DecF2{q1, q1}, out_hi);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    if constexpr (VGroups == 8) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float k0 = dec_quad_bcast_f32(k_hi[0], j);
            const float k1 = dec_quad_bcast_f32(k_hi[1], j);
            const float q0 = dec_quad_bcast_f32(q_hi[0], j);
            const float q1 = dec_quad_bcast_f32(q_hi[1], j);
            const int blk = 2 + (j >> 1);
            {
                const int r = 2 * j;
                DecF2 lo{h[8 + r][0], h[8 + r][1]};
                DecF2 hi{h[8 + r][2], h[8 + r][3]};
                dec_pk_fma_f32_inplace(d_lo, DecF2{k0, k0}, lo);
                dec_pk_fma_f32_inplace(d_hi, DecF2{k0, k0}, hi);
                const DecF4 hw{lo[0], lo[1], hi[0], hi[1]};
                asm volatile("global_store_dwordx4 %0, %1, %2 offset:%3 slc"
                             :: "v"(voff_h), "v"(hw), "s"(dst_s[blk]), "n"((j & 1) * 1024) : "memory");
                dec_pk_fma_f32_inplace(lo, DecF2{q0, q0}, out_lo);
                dec_pk_fma_f32_inplace(hi, DecF2{q0, q0}, out_hi);
            }
            {
                const int r = 2 * j + 1;
                DecF2 lo{h[8 + r][0], h[8 + r][1]};
                DecF2 hi{h[8 + r][2], h[8 + r][3]};
                dec_pk_fma_f32_inplace(d_lo, DecF2{k1, k1}, lo);
                dec_pk_fma_f32_inplace(d_hi, DecF2{k1, k1}, hi);
                const DecF4 hw{lo[0], lo[1], hi[0], hi[1]};
                asm volatile("global_store_dwordx4 %0, %1, %2 offset:%3 slc"
                             :: "v"(voff_h), "v"(hw), "s"(dst_s[blk]), "n"((j & 1) * 1024 + 512) : "memory");
                dec_pk_fma_f32_inplace(lo, DecF2{q1, q1}, out_lo);
                dec_pk_fma_f32_inplace(hi, DecF2{q1, q1}, out_hi);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        dec_k8_sum_f4(out_lo, out_hi, lane);
    } else {
        dec_k16_sum_f4(out_lo, out_hi, lane);
    }

    if (klane == 0) {
        const DecU2Aligned4 ow{
            dec_pack_bf16x2_rne(out_lo[0], out_lo[1]),
            dec_pack_bf16x2_rne(out_hi[0], out_hi[1])};
        asm volatile("global_store_dwordx2 %0, %1, %2 offset:0"
                     :: "v"(voff_vo), "v"(ow), "s"(o_row_s) : "memory");
    }
}

// K-first BF16-Native (Values=8 -> 16 B dwordx4 = 64 B/row/wave, 4 waves/head, 40 w/CU).
// Interleaved K-row mapping (`512 B` klane stride -> ZERO 2 KiB aliasing!) + overlapped SQC gating!
template <bool L2Norm, bool FuseGating>
__device__ __forceinline__ void fwd_decode_kfirst_bf16_body(
    const void* q_row_s,
    const void* k_row_s,
    const void* v_row_s,
    void* o_row_s,
    const void* st_head_s,
    void* dst_head_s,
    const DecodePagedArgs& args,
    const float* raw_g_ptr,
    const float* beta_ptr,
    std::int64_t g_slot,
    int hv,
    float u_scale,
    float l2norm_eps,
    int split_wave,
    int lane) {
#pragma clang fp contract(off)
    const int klane = lane >> 2;
    const int vlane = lane & 3;
    const int vcol = split_wave * 32 + vlane * 8;

    const std::uint32_t voff_qk = static_cast<std::uint32_t>(vlane * 16 + klane) * 4u;
    const std::uint32_t voff_vo = static_cast<std::uint32_t>(vcol) * 2u;
    const std::uint32_t voff_h = static_cast<std::uint32_t>((klane * 2) * 128 + vcol) * 2u;

    std::uint32_t qw = 0u, kw = 0u;
    DecU4Aligned4 vw{0u, 0u, 0u, 0u};
    asm volatile(
        "global_load_dword %0, %3, %5 offset:0\n\t"
        "global_load_dword %1, %3, %6 offset:0\n\t"
        "global_load_dwordx4 %2, %4, %7 offset:0"
        : "=&v"(qw), "=&v"(kw), "=&v"(vw)
        : "v"(voff_qk), "v"(voff_vo), "s"(q_row_s), "s"(k_row_s), "s"(v_row_s)
        : "memory");

    const void* const st_s[4] = {
        st_head_s,
        dec_sptr_const(st_head_s, 8192LL),
        dec_sptr_const(st_head_s, 16384LL),
        dec_sptr_const(st_head_s, 24576LL)};
    DecU4Aligned4 u[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        asm volatile("global_load_dwordx4 %0, %1, %2 offset:0 glc slc"
                     : "=&v"(u[2 * j + 0]) : "v"(voff_h), "s"(st_s[j]) : "memory");
        asm volatile("global_load_dwordx4 %0, %1, %2 offset:256 glc slc"
                     : "=&v"(u[2 * j + 1]) : "v"(voff_h), "s"(st_s[j]) : "memory");
    }
    __builtin_amdgcn_sched_barrier(0);

    // Overlap pure-SQC gating + dst SGPR pointers 100% with H HBM RTT!
    const DecRawGating raw_gate = dec_start_gating_typed<FuseGating>(args, raw_g_ptr, beta_ptr, g_slot, hv);
    const DecF2 ab = dec_eval_gating_typed<FuseGating>(args, raw_gate);
    const float alpha = ab[0];
    const float beta = ab[1];
    void* const dst_s[4] = {
        dst_head_s,
        dec_sptr_mut(dst_head_s, 8192LL),
        dec_sptr_mut(dst_head_s, 16384LL),
        dec_sptr_mut(dst_head_s, 24576LL)};
    __builtin_amdgcn_sched_barrier(0);

    // Single deterministic wait for ALL VMEM loads (Q, K, V, H).
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" : "+v"(qw), "+v"(kw), "+v"(vw) :: "memory");
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        asm volatile("" : "+v"(u[r]) :: "memory");
    }

    DecF2 q_f2 = dec_decode_bf16x2(qw);
    DecF2 k_f2 = dec_decode_bf16x2(kw);
    if constexpr (L2Norm) {
        const float u_eps = dec_readfirstlane_f32(l2norm_eps);
        dec_l2norm_qk_wave64_f32(q_f2, k_f2, u_eps);
    }
    q_f2 = dec_pk_mul_f32(q_f2, DecF2{u_scale, u_scale});

    const DecF2 a2{alpha, alpha};
    DecF2 old0{0.0F, 0.0F}, old1{0.0F, 0.0F}, old2{0.0F, 0.0F}, old3{0.0F, 0.0F};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float k0 = dec_quad_bcast_f32(k_f2[0], j);
        const float k1 = dec_quad_bcast_f32(k_f2[1], j);
        const DecF2 k0v{k0, k0};
        const DecF2 k1v{k1, k1};
        {
            const int r = 2 * j;
            dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][0]), a2), k0v, old0);
            dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][1]), a2), k0v, old1);
            dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][2]), a2), k0v, old2);
            dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][3]), a2), k0v, old3);
        }
        {
            const int r = 2 * j + 1;
            dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][0]), a2), k1v, old0);
            dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][1]), a2), k1v, old1);
            dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][2]), a2), k1v, old2);
            dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][3]), a2), k1v, old3);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    dec_k16_sum_f4(old0, old1, lane);
    dec_k16_sum_f4(old2, old3, lane);

    // Break LLVM Pass-1 -> Pass-2 CSE of quad_bcast(k) (keeps <= 64 VGPRs -> 40 w/CU!).
    asm volatile("" : "+v"(k_f2));

    const DecF2 v0 = dec_decode_bf16x2(vw[0]);
    const DecF2 v1 = dec_decode_bf16x2(vw[1]);
    const DecF2 v2 = dec_decode_bf16x2(vw[2]);
    const DecF2 v3 = dec_decode_bf16x2(vw[3]);
    const DecF2 d0{beta * (v0[0] - old0[0]), beta * (v0[1] - old0[1])};
    const DecF2 d1{beta * (v1[0] - old1[0]), beta * (v1[1] - old1[1])};
    const DecF2 d2{beta * (v2[0] - old2[0]), beta * (v2[1] - old2[1])};
    const DecF2 d3{beta * (v3[0] - old3[0]), beta * (v3[1] - old3[1])};

    DecF2 out0{0.0F, 0.0F}, out1{0.0F, 0.0F}, out2{0.0F, 0.0F}, out3{0.0F, 0.0F};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float k0 = dec_quad_bcast_f32(k_f2[0], j);
        const float k1 = dec_quad_bcast_f32(k_f2[1], j);
        const float q0 = dec_quad_bcast_f32(q_f2[0], j);
        const float q1 = dec_quad_bcast_f32(q_f2[1], j);
        {
            const int r = 2 * j;
            const DecF2 kv{k0, k0}, qv{q0, q0};
            const DecF2 h0 = dec_pk_fma_f32(d0, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][0]), a2));
            const DecF2 h1 = dec_pk_fma_f32(d1, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][1]), a2));
            const DecF2 h2 = dec_pk_fma_f32(d2, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][2]), a2));
            const DecF2 h3 = dec_pk_fma_f32(d3, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][3]), a2));
            const DecU4Aligned4 hw{
                dec_pack_bf16x2_rne(h0[0], h0[1]),
                dec_pack_bf16x2_rne(h1[0], h1[1]),
                dec_pack_bf16x2_rne(h2[0], h2[1]),
                dec_pack_bf16x2_rne(h3[0], h3[1])};
            asm volatile("global_store_dwordx4 %0, %1, %2 offset:0 slc"
                         :: "v"(voff_h), "v"(hw), "s"(dst_s[j]) : "memory");
            dec_pk_fma_f32_inplace(h0, qv, out0);
            dec_pk_fma_f32_inplace(h1, qv, out1);
            dec_pk_fma_f32_inplace(h2, qv, out2);
            dec_pk_fma_f32_inplace(h3, qv, out3);
        }
        {
            const int r = 2 * j + 1;
            const DecF2 kv{k1, k1}, qv{q1, q1};
            const DecF2 h0 = dec_pk_fma_f32(d0, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][0]), a2));
            const DecF2 h1 = dec_pk_fma_f32(d1, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][1]), a2));
            const DecF2 h2 = dec_pk_fma_f32(d2, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][2]), a2));
            const DecF2 h3 = dec_pk_fma_f32(d3, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][3]), a2));
            const DecU4Aligned4 hw{
                dec_pack_bf16x2_rne(h0[0], h0[1]),
                dec_pack_bf16x2_rne(h1[0], h1[1]),
                dec_pack_bf16x2_rne(h2[0], h2[1]),
                dec_pack_bf16x2_rne(h3[0], h3[1])};
            asm volatile("global_store_dwordx4 %0, %1, %2 offset:256 slc"
                         :: "v"(voff_h), "v"(hw), "s"(dst_s[j]) : "memory");
            dec_pk_fma_f32_inplace(h0, qv, out0);
            dec_pk_fma_f32_inplace(h1, qv, out1);
            dec_pk_fma_f32_inplace(h2, qv, out2);
            dec_pk_fma_f32_inplace(h3, qv, out3);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    dec_k16_sum_f4(out0, out1, lane);
    dec_k16_sum_f4(out2, out3, lane);

    if (klane == 0) {
        const DecU4Aligned4 ow{
            dec_pack_bf16x2_rne(out0[0], out0[1]),
            dec_pack_bf16x2_rne(out1[0], out1[1]),
            dec_pack_bf16x2_rne(out2[0], out2[1]),
            dec_pack_bf16x2_rne(out3[0], out3[1])};
        asm volatile("global_store_dwordx4 %0, %1, %2 offset:0"
                     :: "v"(voff_vo), "v"(ow), "s"(o_row_s) : "memory");
    }
}

// Flagship K-first FP32 VG=16 (256 B/row CONTIGUOUS! 16 V-lanes x 16 B, 4 K-lanes x 32 rows/lane,
// 2 waves/head -> ~850 VALU/head on 600 MHz gfx936, <= 152 VGPRs -> 20 w/CU (+25% occ!),
// 2-stage pipelined 16+16 H loads avoiding 32-load VMEM FIFO stall, ONLY 2 K-red steps!).
template <bool L2Norm, bool HasPagedGate, bool FuseGating>
__device__ __forceinline__ void fwd_decode_kfirst_f32_vg16_body(
    const void* q_row_s,
    const void* k_row_s,
    const void* v_row_s,
    void* o_row_s,
    const void* st_head_s,
    void* dst_head_s,
    const DecodePagedArgs* paged_args,
    const float* raw_g_ptr,
    const float* beta_ptr,
    std::int64_t g_slot,
    int hv,
    float u_scale,
    float l2norm_eps,
    int split_wave,
    int lane) {
#pragma clang fp contract(off)
    const int klane = lane >> 4;
    const int vlane = lane & 15;
    const int vcol = split_wave * 64 + vlane * 4;

    // 4-row block interleaving: row = blk*16 + klane*4 + (0..3) -> 2,048 B klane stride!
    const std::uint32_t qk_idx =
        static_cast<std::uint32_t>((vlane >> 1) * 8 + klane * 2 + (vlane & 1));
    const std::uint32_t voff_qk = qk_idx * 4u;
    const std::uint32_t voff_h = static_cast<std::uint32_t>((klane * 4) * 128 + vcol) * 4u;

    std::uint32_t qw = 0u, kw = 0u;
    DecU2Aligned4 vw{0u, 0u};
    {
        const std::uint32_t voff_v = static_cast<std::uint32_t>(vcol) * 2u;
        asm volatile(
            "global_load_dword %0, %3, %5 offset:0\n\t"
            "global_load_dword %1, %3, %6 offset:0\n\t"
            "global_load_dwordx2 %2, %4, %7 offset:0"
            : "=&v"(qw), "=&v"(kw), "=&v"(vw)
            : "v"(voff_qk), "v"(voff_v), "s"(q_row_s), "s"(k_row_s), "s"(v_row_s)
            : "memory");
    }

    // Stage 0: Issue ONLY first 16x dwordx4 (blk = 0..3) upfront -> avoids 32-load VMEM FIFO stall!
    DecF4 h[32];
    const void* st_blk = st_head_s;
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        asm volatile(
            "global_load_dwordx4 %0, %4, %5 offset:0 glc slc\n\t"
            "global_load_dwordx4 %1, %4, %5 offset:512 glc slc\n\t"
            "global_load_dwordx4 %2, %4, %5 offset:1024 glc slc\n\t"
            "global_load_dwordx4 %3, %4, %5 offset:1536 glc slc"
            : "=&v"(h[blk * 4 + 0]), "=&v"(h[blk * 4 + 1]),
              "=&v"(h[blk * 4 + 2]), "=&v"(h[blk * 4 + 3])
            : "v"(voff_h), "s"(st_blk)
            : "memory");
        st_blk = dec_sptr_const(st_blk, 8192LL);
        asm volatile("" : "+s"(st_blk));
    }
    __builtin_amdgcn_sched_barrier(0);

    // Overlap branchless 1-RTT SQC gating + softplus/exp2f/rcpf 100% with Stage-0 HBM RTT!
    const DecRawGating raw_gate =
        dec_start_gating_typed<FuseGating>(*paged_args, raw_g_ptr, beta_ptr, g_slot, hv);
    const DecF2 ab = dec_eval_gating_typed<FuseGating>(*paged_args, raw_gate);
    const float alpha = ab[0];
    const float beta = ab[1];
    __builtin_amdgcn_sched_barrier(0);

    // Strict deterministic wait for Stage 0 (Q, K, V, h[0..15]: 19 loads!).
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" : "+v"(qw), "+v"(kw), "+v"(vw) :: "memory");
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        asm volatile("" : "+v"(h[r]) :: "memory");
    }

    // Stage 1: Issue second 16x dwordx4 (blk = 4..7) IMMEDIATELY -> hidden behind L2Norm + Pass-1 h[0..15]!
#pragma unroll
    for (int blk = 4; blk < 8; ++blk) {
        asm volatile(
            "global_load_dwordx4 %0, %4, %5 offset:0 glc slc\n\t"
            "global_load_dwordx4 %1, %4, %5 offset:512 glc slc\n\t"
            "global_load_dwordx4 %2, %4, %5 offset:1024 glc slc\n\t"
            "global_load_dwordx4 %3, %4, %5 offset:1536 glc slc"
            : "=&v"(h[blk * 4 + 0]), "=&v"(h[blk * 4 + 1]),
              "=&v"(h[blk * 4 + 2]), "=&v"(h[blk * 4 + 3])
            : "v"(voff_h), "s"(st_blk)
            : "memory");
        if (blk < 7) {
            st_blk = dec_sptr_const(st_blk, 8192LL);
            asm volatile("" : "+s"(st_blk));
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    DecF2 q_f2 = dec_decode_bf16x2(qw);
    DecF2 k_f2 = dec_decode_bf16x2(kw);
    if constexpr (L2Norm) {
        const float u_eps = dec_readfirstlane_f32(l2norm_eps);
        dec_l2norm_qk_wave64_f32(q_f2, k_f2, u_eps);
    }
    q_f2 = dec_pk_mul_f32(q_f2, DecF2{u_scale, u_scale});

    DecF2 old_lo{0.0F, 0.0F}, old_hi{0.0F, 0.0F};
    {
        const DecF2 a2{alpha, alpha};
        // Pass-1 Stage 0 (h[0..15]): runs 100% overlapped with Stage-1 h[16..31] HBM RTT!
        // Compute addr_q inline from lane so LLVM keeps 0 persistent permute-address VGPRs live!
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            std::uint32_t addr_q;
            float kq0, kq1;
            asm volatile(
                "v_and_b32 %2, 51, %5\n\t"
                "v_add_u32 %2, %6, %2\n\t"
                "v_lshlrev_b32 %2, 2, %2\n\t"
                "ds_bpermute_b32 %0, %2, %3\n\t"
                "ds_bpermute_b32 %1, %2, %4\n\t"
                "s_waitcnt lgkmcnt(0)"
                : "=&v"(kq0), "=&v"(kq1), "=&v"(addr_q)
                : "v"(k_f2[0]), "v"(k_f2[1]), "v"(lane), "n"(q * 4));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                {
                    const float k0 = dec_quad_bcast_f32(kq0, j);
                    const DecF2 k0v{k0, k0};
                    const int r = q * 8 + 2 * j;
                    DecF2 lo{h[r][0], h[r][1]};
                    DecF2 hi{h[r][2], h[r][3]};
                    dec_pk_mul_f32_inplace(lo, a2);
                    dec_pk_mul_f32_inplace(hi, a2);
                    h[r] = DecF4{lo[0], lo[1], hi[0], hi[1]};
                    dec_pk_fma_f32_inplace(lo, k0v, old_lo);
                    dec_pk_fma_f32_inplace(hi, k0v, old_hi);
                }
                {
                    const float k1 = dec_quad_bcast_f32(kq1, j);
                    const DecF2 k1v{k1, k1};
                    const int r = q * 8 + 2 * j + 1;
                    DecF2 lo{h[r][0], h[r][1]};
                    DecF2 hi{h[r][2], h[r][3]};
                    dec_pk_mul_f32_inplace(lo, a2);
                    dec_pk_mul_f32_inplace(hi, a2);
                    h[r] = DecF4{lo[0], lo[1], hi[0], hi[1]};
                    dec_pk_fma_f32_inplace(lo, k1v, old_lo);
                    dec_pk_fma_f32_inplace(hi, k1v, old_hi);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        // Strict deterministic wait for Stage 1 (h[16..31]).
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int r = 16; r < 32; ++r) {
            asm volatile("" : "+v"(h[r]) :: "memory");
        }

        // Pass-1 Stage 1 (h[16..31]).
#pragma unroll
        for (int q = 2; q < 4; ++q) {
            std::uint32_t addr_q;
            float kq0, kq1;
            asm volatile(
                "v_and_b32 %2, 51, %5\n\t"
                "v_add_u32 %2, %6, %2\n\t"
                "v_lshlrev_b32 %2, 2, %2\n\t"
                "ds_bpermute_b32 %0, %2, %3\n\t"
                "ds_bpermute_b32 %1, %2, %4\n\t"
                "s_waitcnt lgkmcnt(0)"
                : "=&v"(kq0), "=&v"(kq1), "=&v"(addr_q)
                : "v"(k_f2[0]), "v"(k_f2[1]), "v"(lane), "n"(q * 4));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                {
                    const float k0 = dec_quad_bcast_f32(kq0, j);
                    const DecF2 k0v{k0, k0};
                    const int r = q * 8 + 2 * j;
                    DecF2 lo{h[r][0], h[r][1]};
                    DecF2 hi{h[r][2], h[r][3]};
                    dec_pk_mul_f32_inplace(lo, a2);
                    dec_pk_mul_f32_inplace(hi, a2);
                    h[r] = DecF4{lo[0], lo[1], hi[0], hi[1]};
                    dec_pk_fma_f32_inplace(lo, k0v, old_lo);
                    dec_pk_fma_f32_inplace(hi, k0v, old_hi);
                }
                {
                    const float k1 = dec_quad_bcast_f32(kq1, j);
                    const DecF2 k1v{k1, k1};
                    const int r = q * 8 + 2 * j + 1;
                    DecF2 lo{h[r][0], h[r][1]};
                    DecF2 hi{h[r][2], h[r][3]};
                    dec_pk_mul_f32_inplace(lo, a2);
                    dec_pk_mul_f32_inplace(hi, a2);
                    h[r] = DecF4{lo[0], lo[1], hi[0], hi[1]};
                    dec_pk_fma_f32_inplace(lo, k1v, old_lo);
                    dec_pk_fma_f32_inplace(hi, k1v, old_hi);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
    // ONLY 2 K-reduction steps (mask = 16, 32)!
    dec_k4_sum_f4(old_lo, old_hi, lane);
    asm volatile("" : "+v"(k_f2));

    const DecF2 v0 = dec_decode_bf16x2(vw[0]);
    const DecF2 v1 = dec_decode_bf16x2(vw[1]);
    const DecF2 d_lo{beta * (v0[0] - old_lo[0]), beta * (v0[1] - old_lo[1])};
    const DecF2 d_hi{beta * (v1[0] - old_hi[0]), beta * (v1[1] - old_hi[1])};

    void* dst_blk = dst_head_s;
    DecF2 out_lo{0.0F, 0.0F}, out_hi{0.0F, 0.0F};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        std::uint32_t addr_q;
        float kq0, kq1, qq0, qq1;
        asm volatile(
            "v_and_b32 %4, 51, %9\n\t"
            "v_add_u32 %4, %10, %4\n\t"
            "v_lshlrev_b32 %4, 2, %4\n\t"
            "ds_bpermute_b32 %0, %4, %5\n\t"
            "ds_bpermute_b32 %1, %4, %6\n\t"
            "ds_bpermute_b32 %2, %4, %7\n\t"
            "ds_bpermute_b32 %3, %4, %8\n\t"
            "s_waitcnt lgkmcnt(0)"
            : "=&v"(kq0), "=&v"(kq1), "=&v"(qq0), "=&v"(qq1), "=&v"(addr_q)
            : "v"(k_f2[0]), "v"(k_f2[1]), "v"(q_f2[0]), "v"(q_f2[1]), "v"(lane), "n"(q * 4));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j == 2) {
                dst_blk = dec_sptr_mut(dst_blk, 8192LL);
                asm volatile("" : "+s"(dst_blk));
            }
            {
                const float k0 = dec_quad_bcast_f32(kq0, j);
                const float q0 = dec_quad_bcast_f32(qq0, j);
                const int r = q * 8 + 2 * j;
                DecF2 lo{h[r][0], h[r][1]};
                DecF2 hi{h[r][2], h[r][3]};
                dec_pk_fma_f32_inplace(d_lo, DecF2{k0, k0}, lo);
                dec_pk_fma_f32_inplace(d_hi, DecF2{k0, k0}, hi);
                const DecF4 hw{lo[0], lo[1], hi[0], hi[1]};
                asm volatile("global_store_dwordx4 %0, %1, %2 offset:%3 slc"
                             :: "v"(voff_h), "v"(hw), "s"(dst_blk), "n"((j & 1) * 1024) : "memory");
                dec_pk_fma_f32_inplace(lo, DecF2{q0, q0}, out_lo);
                dec_pk_fma_f32_inplace(hi, DecF2{q0, q0}, out_hi);
            }
            {
                const float k1 = dec_quad_bcast_f32(kq1, j);
                const float q1 = dec_quad_bcast_f32(qq1, j);
                const int r = q * 8 + 2 * j + 1;
                DecF2 lo{h[r][0], h[r][1]};
                DecF2 hi{h[r][2], h[r][3]};
                dec_pk_fma_f32_inplace(d_lo, DecF2{k1, k1}, lo);
                dec_pk_fma_f32_inplace(d_hi, DecF2{k1, k1}, hi);
                const DecF4 hw{lo[0], lo[1], hi[0], hi[1]};
                asm volatile("global_store_dwordx4 %0, %1, %2 offset:%3 slc"
                             :: "v"(voff_h), "v"(hw), "s"(dst_blk), "n"((j & 1) * 1024 + 512) : "memory");
                dec_pk_fma_f32_inplace(lo, DecF2{q1, q1}, out_lo);
                dec_pk_fma_f32_inplace(hi, DecF2{q1, q1}, out_hi);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (q < 3) {
            dst_blk = dec_sptr_mut(dst_blk, 8192LL);
            asm volatile("" : "+s"(dst_blk));
        }
    }
    dec_k4_sum_f4(out_lo, out_hi, lane);

    if (klane == 0) {
        const std::uint32_t voff_o = static_cast<std::uint32_t>(split_wave * 64 + (lane & 15) * 4) * 2u;
        const DecU2Aligned4 ow{
            dec_pack_bf16x2_rne(out_lo[0], out_lo[1]),
            dec_pack_bf16x2_rne(out_hi[0], out_hi[1])};
        asm volatile("global_store_dwordx2 %0, %1, %2 offset:0"
                     :: "v"(voff_o), "v"(ow), "s"(o_row_s) : "memory");
    }
}

// K-first BF16-Native VG=8 (128 B/row! 8 V-lanes x 16 B, 8 K-lanes x 16 packed rows/lane,
// 2 waves/head, 1,024 B klane stride, <= 96 VGPRs -> 32 w/CU, 3 K-red steps!).
template <bool L2Norm, bool FuseGating>
__device__ __forceinline__ void fwd_decode_kfirst_bf16_vg8_body(
    const void* q_row_s,
    const void* k_row_s,
    const void* v_row_s,
    void* o_row_s,
    const void* st_head_s,
    void* dst_head_s,
    const DecodePagedArgs& args,
    const float* raw_g_ptr,
    const float* beta_ptr,
    std::int64_t g_slot,
    int hv,
    float u_scale,
    float l2norm_eps,
    int split_wave,
    int lane) {
#pragma clang fp contract(off)
    const int klane = lane >> 3;
    const int vlane = lane & 7;
    const int vcol = split_wave * 64 + vlane * 8;

    const std::uint32_t qk_idx =
        static_cast<std::uint32_t>((vlane >> 1) * 16 + klane * 2 + (vlane & 1));
    const std::uint32_t voff_qk = qk_idx * 4u;
    const std::uint32_t voff_vo = static_cast<std::uint32_t>(vcol) * 2u;
    const std::uint32_t voff_h = static_cast<std::uint32_t>((klane * 4) * 128 + vcol) * 2u;

    std::uint32_t qw = 0u, kw = 0u;
    DecU4Aligned4 vw{0u, 0u, 0u, 0u};
    asm volatile(
        "global_load_dword %0, %3, %5 offset:0\n\t"
        "global_load_dword %1, %3, %6 offset:0\n\t"
        "global_load_dwordx4 %2, %4, %7 offset:0"
        : "=&v"(qw), "=&v"(kw), "=&v"(vw)
        : "v"(voff_qk), "v"(voff_vo), "s"(q_row_s), "s"(k_row_s), "s"(v_row_s)
        : "memory");

    DecU4Aligned4 u[16];
    const void* st_blk = st_head_s;
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        asm volatile(
            "global_load_dwordx4 %0, %4, %5 offset:0 glc slc\n\t"
            "global_load_dwordx4 %1, %4, %5 offset:256 glc slc\n\t"
            "global_load_dwordx4 %2, %4, %5 offset:512 glc slc\n\t"
            "global_load_dwordx4 %3, %4, %5 offset:768 glc slc"
            : "=&v"(u[blk * 4 + 0]), "=&v"(u[blk * 4 + 1]),
              "=&v"(u[blk * 4 + 2]), "=&v"(u[blk * 4 + 3])
            : "v"(voff_h), "s"(st_blk)
            : "memory");
        if (blk < 3) {
            st_blk = dec_sptr_const(st_blk, 8192LL);
            asm volatile("" : "+s"(st_blk));
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    const DecRawGating raw_gate = dec_start_gating_typed<FuseGating>(args, raw_g_ptr, beta_ptr, g_slot, hv);
    const DecF2 ab = dec_eval_gating_typed<FuseGating>(args, raw_gate);
    const float alpha = ab[0];
    const float beta = ab[1];
    __builtin_amdgcn_sched_barrier(0);

    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" : "+v"(qw), "+v"(kw), "+v"(vw) :: "memory");
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        asm volatile("" : "+v"(u[r]) :: "memory");
    }

    DecF2 q_f2 = dec_decode_bf16x2(qw);
    DecF2 k_f2 = dec_decode_bf16x2(kw);
    if constexpr (L2Norm) {
        const float u_eps = dec_readfirstlane_f32(l2norm_eps);
        dec_l2norm_qk_wave64_f32(q_f2, k_f2, u_eps);
    }
    q_f2 = dec_pk_mul_f32(q_f2, DecF2{u_scale, u_scale});

    float kp0, kp1;
    asm volatile(
        "ds_swizzle_b32 %0, %2 offset:0x101F\n\t"
        "ds_swizzle_b32 %1, %3 offset:0x101F\n\t"
        "s_waitcnt lgkmcnt(0)"
        : "=&v"(kp0), "=&v"(kp1)
        : "v"(k_f2[0]), "v"(k_f2[1]));
    DecF2 k_lo{dec_cndmask_hi4_f32(k_f2[0], kp0), dec_cndmask_hi4_f32(k_f2[1], kp1)};
    DecF2 k_hi{dec_cndmask_hi4_f32(kp0, k_f2[0]), dec_cndmask_hi4_f32(kp1, k_f2[1])};

    const DecF2 a2{alpha, alpha};
    DecF2 old0{0.0F, 0.0F}, old1{0.0F, 0.0F}, old2{0.0F, 0.0F}, old3{0.0F, 0.0F};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const DecF2 kh = (half == 0) ? k_lo : k_hi;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float k0 = dec_quad_bcast_f32(kh[0], j);
            const float k1 = dec_quad_bcast_f32(kh[1], j);
            const DecF2 k0v{k0, k0};
            const DecF2 k1v{k1, k1};
            {
                const int r = half * 8 + 2 * j;
                dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][0]), a2), k0v, old0);
                dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][1]), a2), k0v, old1);
                dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][2]), a2), k0v, old2);
                dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][3]), a2), k0v, old3);
            }
            {
                const int r = half * 8 + 2 * j + 1;
                dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][0]), a2), k1v, old0);
                dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][1]), a2), k1v, old1);
                dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][2]), a2), k1v, old2);
                dec_pk_fma_f32_inplace(dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][3]), a2), k1v, old3);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    dec_k8_sum_f4(old0, old1, lane);
    dec_k8_sum_f4(old2, old3, lane);
    asm volatile("" : "+v"(k_lo), "+v"(k_hi));

    float qp0, qp1;
    asm volatile(
        "ds_swizzle_b32 %0, %2 offset:0x101F\n\t"
        "ds_swizzle_b32 %1, %3 offset:0x101F\n\t"
        "s_waitcnt lgkmcnt(0)"
        : "=&v"(qp0), "=&v"(qp1)
        : "v"(q_f2[0]), "v"(q_f2[1]));
    const DecF2 q_lo{dec_cndmask_hi4_f32(q_f2[0], qp0), dec_cndmask_hi4_f32(q_f2[1], qp1)};
    const DecF2 q_hi{dec_cndmask_hi4_f32(qp0, q_f2[0]), dec_cndmask_hi4_f32(qp1, q_f2[1])};

    const DecF2 v0 = dec_decode_bf16x2(vw[0]);
    const DecF2 v1 = dec_decode_bf16x2(vw[1]);
    const DecF2 v2 = dec_decode_bf16x2(vw[2]);
    const DecF2 v3 = dec_decode_bf16x2(vw[3]);
    const DecF2 d0{beta * (v0[0] - old0[0]), beta * (v0[1] - old0[1])};
    const DecF2 d1{beta * (v1[0] - old1[0]), beta * (v1[1] - old1[1])};
    const DecF2 d2{beta * (v2[0] - old2[0]), beta * (v2[1] - old2[1])};
    const DecF2 d3{beta * (v3[0] - old3[0]), beta * (v3[1] - old3[1])};

    void* dst_blk = dst_head_s;
    DecF2 out0{0.0F, 0.0F}, out1{0.0F, 0.0F}, out2{0.0F, 0.0F}, out3{0.0F, 0.0F};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const DecF2 kh = (half == 0) ? k_lo : k_hi;
        const DecF2 qh = (half == 0) ? q_lo : q_hi;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j == 2) {
                dst_blk = dec_sptr_mut(dst_blk, 8192LL);
                asm volatile("" : "+s"(dst_blk));
            }
            const float k0 = dec_quad_bcast_f32(kh[0], j);
            const float k1 = dec_quad_bcast_f32(kh[1], j);
            const float q0 = dec_quad_bcast_f32(qh[0], j);
            const float q1 = dec_quad_bcast_f32(qh[1], j);
            {
                const int r = half * 8 + 2 * j;
                const DecF2 kv{k0, k0}, qv{q0, q0};
                const DecF2 h0 = dec_pk_fma_f32(d0, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][0]), a2));
                const DecF2 h1 = dec_pk_fma_f32(d1, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][1]), a2));
                const DecF2 h2 = dec_pk_fma_f32(d2, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][2]), a2));
                const DecF2 h3 = dec_pk_fma_f32(d3, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][3]), a2));
                const DecU4Aligned4 hw{
                    dec_pack_bf16x2_rne(h0[0], h0[1]),
                    dec_pack_bf16x2_rne(h1[0], h1[1]),
                    dec_pack_bf16x2_rne(h2[0], h2[1]),
                    dec_pack_bf16x2_rne(h3[0], h3[1])};
                asm volatile("global_store_dwordx4 %0, %1, %2 offset:%3 slc"
                             :: "v"(voff_h), "v"(hw), "s"(dst_blk), "n"((j & 1) * 512) : "memory");
                dec_pk_fma_f32_inplace(h0, qv, out0);
                dec_pk_fma_f32_inplace(h1, qv, out1);
                dec_pk_fma_f32_inplace(h2, qv, out2);
                dec_pk_fma_f32_inplace(h3, qv, out3);
            }
            {
                const int r = half * 8 + 2 * j + 1;
                const DecF2 kv{k1, k1}, qv{q1, q1};
                const DecF2 h0 = dec_pk_fma_f32(d0, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][0]), a2));
                const DecF2 h1 = dec_pk_fma_f32(d1, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][1]), a2));
                const DecF2 h2 = dec_pk_fma_f32(d2, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][2]), a2));
                const DecF2 h3 = dec_pk_fma_f32(d3, kv, dec_pk_mul_f32(dec_decode_bf16x2_nocse(u[r][3]), a2));
                const DecU4Aligned4 hw{
                    dec_pack_bf16x2_rne(h0[0], h0[1]),
                    dec_pack_bf16x2_rne(h1[0], h1[1]),
                    dec_pack_bf16x2_rne(h2[0], h2[1]),
                    dec_pack_bf16x2_rne(h3[0], h3[1])};
                asm volatile("global_store_dwordx4 %0, %1, %2 offset:%3 slc"
                             :: "v"(voff_h), "v"(hw), "s"(dst_blk), "n"((j & 1) * 512 + 256) : "memory");
                dec_pk_fma_f32_inplace(h0, qv, out0);
                dec_pk_fma_f32_inplace(h1, qv, out1);
                dec_pk_fma_f32_inplace(h2, qv, out2);
                dec_pk_fma_f32_inplace(h3, qv, out3);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (half == 0) {
            dst_blk = dec_sptr_mut(dst_blk, 8192LL);
            asm volatile("" : "+s"(dst_blk));
        }
    }
    dec_k8_sum_f4(out0, out1, lane);
    dec_k8_sum_f4(out2, out3, lane);

    if (klane == 0) {
        const DecU4Aligned4 ow{
            dec_pack_bf16x2_rne(out0[0], out0[1]),
            dec_pack_bf16x2_rne(out1[0], out1[1]),
            dec_pack_bf16x2_rne(out2[0], out2[1]),
            dec_pack_bf16x2_rne(out3[0], out3[1])};
        asm volatile("global_store_dwordx4 %0, %1, %2 offset:0"
                     :: "v"(voff_vo), "v"(ow), "s"(o_row_s) : "memory");
    }
}

template <bool L2Norm = false, int WavesPerWg = 1, int VGroups = 4>
__global__ __launch_bounds__(64 * WavesPerWg, 2)
void fwd_decode_kfirst_kernel(
    const __hip_bfloat16* q_ptr,
    const __hip_bfloat16* k_ptr,
    const __hip_bfloat16* v_ptr,
    const float* raw_g_ptr,
    const float* beta_ptr,
    const float* state_ptr,
    __hip_bfloat16* __restrict__ o_ptr,
    float* new_state_ptr,
    int batch_size,
    int num_query_heads,
    int num_value_heads,
    float scale,
    float l2norm_eps) {
#pragma clang fp contract(off)
    static_assert(VGroups == 4 || VGroups == 8 || VGroups == 16);
    static_assert(WavesPerWg == 1 || WavesPerWg == 2 || WavesPerWg == 4);
    constexpr int kWavesPerHead = (VGroups == 16) ? 2 : ((VGroups == 8) ? 4 : 8);
    constexpr int kSplitsPerHead = kWavesPerHead / WavesPerWg;

    const unsigned bidx = dec_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = dec_readfirstlane_i32(num_query_heads);
    const int nvh = dec_readfirstlane_i32(num_value_heads);
    const int bsz = dec_readfirstlane_i32(batch_size);
    int wave = 0;
    if constexpr (WavesPerWg > 1) {
        wave = dec_readfirstlane_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    }
    int split_wg = 0, head_block = 0;
    if constexpr (kSplitsPerHead == 1) {
        head_block = static_cast<int>(bidx);
    } else {
        split_wg = dec_readfirstlane_i32(static_cast<int>(bidx & static_cast<unsigned>(kSplitsPerHead - 1)));
        head_block = dec_readfirstlane_i32(static_cast<int>(bidx / static_cast<unsigned>(kSplitsPerHead)));
    }
    int b = 0, hv = 0, hq = 0;
    if (!dec_decode_head_block(head_block, bsz, nqh, nvh, b, hv, hq)) return;

    const int split_wave = dec_readfirstlane_i32(split_wg * WavesPerWg + wave);
    const int lane = prim::lane_id();
    const std::int64_t qk_base = (static_cast<std::int64_t>(b) * nqh + hq) * 128LL;
    const std::int64_t v_base = (static_cast<std::int64_t>(b) * nvh + hv) * 128LL;
    const std::int64_t slot = static_cast<std::int64_t>(b) * nvh + hv;
    const std::int64_t st_base = slot * 16384LL;

    const float u_scale = dec_readfirstlane_f32(scale);
    const DecodePagedArgs empty_args{};

    if constexpr (VGroups == 16) {
        fwd_decode_kfirst_f32_vg16_body<L2Norm, true, false>(
            dec_sptr_const(q_ptr, qk_base * 2LL),
            dec_sptr_const(k_ptr, qk_base * 2LL),
            dec_sptr_const(v_ptr, v_base * 2LL),
            dec_sptr_mut(o_ptr, v_base * 2LL),
            dec_sptr_const(state_ptr, st_base * 4LL),
            dec_sptr_mut(new_state_ptr, st_base * 4LL),
            &empty_args, raw_g_ptr, beta_ptr, slot, hv, u_scale, l2norm_eps, split_wave, lane);
    } else {
        fwd_decode_kfirst_f32_body<L2Norm, VGroups, true, false>(
            dec_sptr_const(q_ptr, qk_base * 2LL),
            dec_sptr_const(k_ptr, qk_base * 2LL),
            dec_sptr_const(v_ptr, v_base * 2LL),
            dec_sptr_mut(o_ptr, v_base * 2LL),
            dec_sptr_const(state_ptr, st_base * 4LL),
            dec_sptr_mut(new_state_ptr, st_base * 4LL),
            &empty_args, raw_g_ptr, beta_ptr, slot, hv, 0.0F, 0.0F, u_scale, l2norm_eps, split_wave, lane);
    }
}

template <bool L2Norm = false, int WavesPerWg = 1, int VGroups = 4, bool StateBf16 = false, bool FuseGating = true>
__global__ __launch_bounds__(64 * WavesPerWg, 2)
void fwd_decode_paged_kfirst_kernel(
    const __hip_bfloat16* q_ptr,
    const __hip_bfloat16* k_ptr,
    const __hip_bfloat16* v_ptr,
    const float* raw_g_ptr,
    const float* beta_ptr,
    const void* state_ptr,
    __hip_bfloat16* __restrict__ o_ptr,
    void* new_state_ptr,
    int batch_size,
    int num_query_heads,
    int num_value_heads,
    float scale,
    float l2norm_eps,
    DecodePagedArgs args) {
#pragma clang fp contract(off)
    static_assert(VGroups == 4 || VGroups == 8 || VGroups == 16);
    static_assert(WavesPerWg == 1 || WavesPerWg == 2 || WavesPerWg == 4);
    constexpr int kWavesPerHead = StateBf16
        ? ((VGroups == 8) ? 2 : 4)
        : ((VGroups == 16) ? 2 : ((VGroups == 8) ? 4 : 8));
    constexpr int kSplitsPerHead = kWavesPerHead / WavesPerWg;

    const unsigned bidx = dec_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = dec_readfirstlane_i32(num_query_heads);
    const int nvh = dec_readfirstlane_i32(num_value_heads);
    const int bsz = dec_readfirstlane_i32(batch_size);
    int wave = 0;
    if constexpr (WavesPerWg > 1) {
        wave = dec_readfirstlane_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    }
    int split_wg = 0, head_block = 0;
    if constexpr (kSplitsPerHead == 1) {
        head_block = static_cast<int>(bidx);
    } else {
        split_wg = dec_readfirstlane_i32(static_cast<int>(bidx & static_cast<unsigned>(kSplitsPerHead - 1)));
        head_block = dec_readfirstlane_i32(static_cast<int>(bidx / static_cast<unsigned>(kSplitsPerHead)));
    }
    int b = 0, hv = 0, hq = 0;
    if (!dec_decode_head_block(head_block, bsz, nqh, nvh, b, hv, hq)) return;

    const int split_wave = dec_readfirstlane_i32(split_wg * WavesPerWg + wave);
    const int lane = prim::lane_id();
    const std::int64_t o_base = (static_cast<std::int64_t>(b) * nvh + hv) * 128LL;
    const std::int64_t q_base =
        static_cast<std::int64_t>(b) * args.q_row_stride_elems + static_cast<std::int64_t>(hq) * 128LL;
    const std::int64_t k_base =
        static_cast<std::int64_t>(b) * args.k_row_stride_elems + static_cast<std::int64_t>(hq) * 128LL;
    const std::int64_t v_base =
        static_cast<std::int64_t>(b) * args.v_row_stride_elems + static_cast<std::int64_t>(hv) * 128LL;
    const std::int64_t g_slot = static_cast<std::int64_t>(b) * nvh + hv;

    // Resolve slot_idx via SQC FIRST (0 pending VMEM loads -> 100% race-free invalid_slot return!).
    const std::int64_t slot_idx = dec_resolve_slot_idx_sqc(args, b);
    const bool invalid_slot =
        (slot_idx < 0) || (args.num_state_slots > 0 && slot_idx >= args.num_state_slots);
    void* const o_row_s = dec_sptr_mut(o_ptr, o_base * 2LL);
    if (__builtin_expect(invalid_slot, 0)) {
        if constexpr (StateBf16) {
            const int klane = (VGroups == 8) ? (lane >> 3) : (lane >> 2);
            const int vcol = split_wave * (VGroups * 8) + (lane & (VGroups - 1)) * 8;
            if (klane == 0) {
                const DecU4Aligned4 z4{0u, 0u, 0u, 0u};
                const std::uint32_t voff_o = static_cast<std::uint32_t>(vcol) * 2u;
                asm volatile("global_store_dwordx4 %0, %1, %2 offset:0"
                             :: "v"(voff_o), "v"(z4), "s"(o_row_s) : "memory");
            }
        } else {
            const int klane = (VGroups == 16) ? (lane >> 4) : ((VGroups == 8) ? (lane >> 3) : (lane >> 2));
            const int vcol = split_wave * (VGroups * 4) + (lane & (VGroups - 1)) * 4;
            if (klane == 0) {
                const DecU2Aligned4 z2{0u, 0u};
                const std::uint32_t voff_o = static_cast<std::uint32_t>(vcol) * 2u;
                asm volatile("global_store_dwordx2 %0, %1, %2 offset:0"
                             :: "v"(voff_o), "v"(z2), "s"(o_row_s) : "memory");
            }
        }
        return;
    }

    const std::int64_t st_base =
        slot_idx * args.state_slot_stride_elems + static_cast<std::int64_t>(hv) * 16384LL;
    const void* const q_row_s = dec_sptr_const(q_ptr, q_base * 2LL);
    const void* const k_row_s = dec_sptr_const(k_ptr, k_base * 2LL);
    const void* const v_row_s = dec_sptr_const(v_ptr, v_base * 2LL);
    const void* const st_head_s = dec_sptr_const(state_ptr, st_base << (StateBf16 ? 1 : 2));
    void* const dst_head_s = dec_sptr_mut(new_state_ptr, st_base << (StateBf16 ? 1 : 2));
    const float u_scale = dec_readfirstlane_f32(scale);

    if constexpr (StateBf16) {
        if constexpr (VGroups == 8) {
            fwd_decode_kfirst_bf16_vg8_body<L2Norm, FuseGating>(
                q_row_s, k_row_s, v_row_s, o_row_s, st_head_s, dst_head_s,
                args, raw_g_ptr, beta_ptr, g_slot, hv, u_scale, l2norm_eps, split_wave, lane);
        } else {
            fwd_decode_kfirst_bf16_body<L2Norm, FuseGating>(
                q_row_s, k_row_s, v_row_s, o_row_s, st_head_s, dst_head_s,
                args, raw_g_ptr, beta_ptr, g_slot, hv, u_scale, l2norm_eps, split_wave, lane);
        }
    } else {
        if constexpr (VGroups == 16) {
            fwd_decode_kfirst_f32_vg16_body<L2Norm, true, FuseGating>(
                q_row_s, k_row_s, v_row_s, o_row_s, st_head_s, dst_head_s,
                &args, raw_g_ptr, beta_ptr, g_slot, hv, u_scale, l2norm_eps, split_wave, lane);
        } else {
            fwd_decode_kfirst_f32_body<L2Norm, VGroups, true, FuseGating>(
                q_row_s, k_row_s, v_row_s, o_row_s, st_head_s, dst_head_s,
                &args, raw_g_ptr, beta_ptr, g_slot, hv, 0.0F, 0.0F, u_scale, l2norm_eps, split_wave, lane);
        }
    }
}

// ============================================================================
// 5. Standalone Q/K L2Norm Forward & Backward Kernels (zero LDS, 0 spill)
//    16 lanes/vector (8 BF16 = 16 B dwordx4/lane), 4 vectors/wave, 16 vectors/CTA.
// ============================================================================
template <bool Strided>
__global__ __launch_bounds__(256, 4)
void qk_l2norm_fwd_kernel(
    const __hip_bfloat16* q_ptr,
    const __hip_bfloat16* k_ptr,
    __hip_bfloat16* q_norm_ptr,
    __hip_bfloat16* k_norm_ptr,
    float* q_rstd_ptr,
    float* k_rstd_ptr,
    std::int64_t num_rows,
    int num_query_heads,
    std::int64_t q_row_stride_elems,
    std::int64_t k_row_stride_elems,
    float eps) {
#pragma clang fp contract(off)
    const int wave = dec_readfirstlane_i32(static_cast<int>(threadIdx.x) >> 6);
    const int lane = prim::lane_id();
    const int sg = lane >> 4;
    const int sl = lane & 15;
    const int is_k = dec_readfirstlane_i32(static_cast<int>(blockIdx.y));
    const std::int64_t bidx = static_cast<std::int64_t>(dec_readfirstlane_i32(static_cast<int>(blockIdx.x)));
    const std::int64_t gdim = static_cast<std::int64_t>(dec_readfirstlane_i32(static_cast<int>(gridDim.x)));
    const int nqh = dec_readfirstlane_i32(num_query_heads);

    const __hip_bfloat16* const base_src = is_k ? k_ptr : q_ptr;
    __hip_bfloat16* const base_dst = is_k ? k_norm_ptr : q_norm_ptr;
    float* const rstd_dst = is_k ? k_rstd_ptr : q_rstd_ptr;
    const float u_eps = dec_readfirstlane_f32(eps);

    const std::int64_t total_vecs = num_rows * static_cast<std::int64_t>(nqh);
    const std::int64_t out_rstride = static_cast<std::int64_t>(nqh) * 128LL;
    const std::int64_t in_rstride = is_k
        ? (k_row_stride_elems > 0 ? k_row_stride_elems : out_rstride)
        : (q_row_stride_elems > 0 ? q_row_stride_elems : out_rstride);

    const std::int64_t stride = gdim * 16LL;
#pragma unroll 1
    for (std::int64_t vec_idx = bidx * 16LL + static_cast<std::int64_t>(wave) * 4LL + static_cast<std::int64_t>(sg);
         vec_idx < total_vecs;
         vec_idx += stride) {
        std::int64_t in_off = 0;
        std::int64_t out_off = vec_idx * 128LL + static_cast<std::int64_t>(sl) * 8LL;
        if constexpr (Strided) {
            const std::int64_t row = vec_idx / nqh;
            const int h = static_cast<int>(vec_idx - row * nqh);
            in_off = row * in_rstride + static_cast<std::int64_t>(h) * 128LL + static_cast<std::int64_t>(sl) * 8LL;
        } else {
            in_off = out_off;
        }

        const std::uint32_t* const src_u32 = reinterpret_cast<const std::uint32_t*>(base_src + in_off);
        const DecU4Aligned4 in_w = *(DecConstGlobalU4*)src_u32;
        const DecF2 x0 = dec_decode_bf16x2(in_w[0]);
        const DecF2 x1 = dec_decode_bf16x2(in_w[1]);
        const DecF2 x2 = dec_decode_bf16x2(in_w[2]);
        const DecF2 x3 = dec_decode_bf16x2(in_w[3]);
        DecF2 acc = dec_pk_mul_f32(x0, x0);
        acc = dec_pk_fma_f32(x1, x1, acc);
        acc = dec_pk_fma_f32(x2, x2, acc);
        acc = dec_pk_fma_f32(x3, x3, acc);
        const float sum_sq = dec_sum16_lanes(acc[0] + acc[1], lane);
        const float rstd = dec_rsqrt_exact(sum_sq + u_eps);
        const DecF2 r2{rstd, rstd};
        const DecF2 y0 = dec_pk_mul_f32(x0, r2);
        const DecF2 y1 = dec_pk_mul_f32(x1, r2);
        const DecF2 y2 = dec_pk_mul_f32(x2, r2);
        const DecF2 y3 = dec_pk_mul_f32(x3, r2);
        const DecU4Aligned4 out_w{
            dec_pack_bf16x2_rne(y0[0], y0[1]),
            dec_pack_bf16x2_rne(y1[0], y1[1]),
            dec_pack_bf16x2_rne(y2[0], y2[1]),
            dec_pack_bf16x2_rne(y3[0], y3[1]),
        };

        std::uint32_t* const dst_u32 = reinterpret_cast<std::uint32_t*>(base_dst + out_off);
        *(DecGlobalU4*)dst_u32 = out_w;
        if (rstd_dst != nullptr && sl == 0) {
            *(DecGlobalF32*)(rstd_dst + vec_idx) = rstd;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void qk_l2norm_bwd_kernel(
    const __hip_bfloat16* q_norm_ptr,
    const __hip_bfloat16* k_norm_ptr,
    const float* q_rstd_ptr,
    const float* k_rstd_ptr,
    const __hip_bfloat16* dq_norm_ptr,
    const __hip_bfloat16* dk_norm_ptr,
    __hip_bfloat16* dq_ptr,
    __hip_bfloat16* dk_ptr,
    std::int64_t total_vecs) {
#pragma clang fp contract(off)
    const int wave = dec_readfirstlane_i32(static_cast<int>(threadIdx.x) >> 6);
    const int lane = prim::lane_id();
    const int sg = lane >> 4;
    const int sl = lane & 15;
    const int is_k = dec_readfirstlane_i32(static_cast<int>(blockIdx.y));
    const std::int64_t bidx = static_cast<std::int64_t>(dec_readfirstlane_i32(static_cast<int>(blockIdx.x)));
    const std::int64_t gdim = static_cast<std::int64_t>(dec_readfirstlane_i32(static_cast<int>(gridDim.x)));

    const __hip_bfloat16* const y_base = is_k ? k_norm_ptr : q_norm_ptr;
    const __hip_bfloat16* const dy_base = is_k ? dk_norm_ptr : dq_norm_ptr;
    const float* const rstd_base = is_k ? k_rstd_ptr : q_rstd_ptr;
    __hip_bfloat16* const dx_base = is_k ? dk_ptr : dq_ptr;

    const std::int64_t stride = gdim * 16LL;
#pragma unroll 1
    for (std::int64_t vec_idx = bidx * 16LL + static_cast<std::int64_t>(wave) * 4LL + static_cast<std::int64_t>(sg);
         vec_idx < total_vecs;
         vec_idx += stride) {
        const std::int64_t elem_off = vec_idx * 128LL + static_cast<std::int64_t>(sl) * 8LL;
        const DecU4Aligned4 yw = *(DecConstGlobalU4*)(reinterpret_cast<const std::uint32_t*>(y_base + elem_off));
        const DecU4Aligned4 dyw = *(DecConstGlobalU4*)(reinterpret_cast<const std::uint32_t*>(dy_base + elem_off));
        const float rstd = *(DecConstGlobalF32*)(rstd_base + vec_idx);

        const DecF2 y0 = dec_decode_bf16x2(yw[0]);
        const DecF2 y1 = dec_decode_bf16x2(yw[1]);
        const DecF2 y2 = dec_decode_bf16x2(yw[2]);
        const DecF2 y3 = dec_decode_bf16x2(yw[3]);
        const DecF2 dy0 = dec_decode_bf16x2(dyw[0]);
        const DecF2 dy1 = dec_decode_bf16x2(dyw[1]);
        const DecF2 dy2 = dec_decode_bf16x2(dyw[2]);
        const DecF2 dy3 = dec_decode_bf16x2(dyw[3]);

        DecF2 acc = dec_pk_mul_f32(dy0, y0);
        acc = dec_pk_fma_f32(dy1, y1, acc);
        acc = dec_pk_fma_f32(dy2, y2, acc);
        acc = dec_pk_fma_f32(dy3, y3, acc);
        const float dot = dec_sum16_lanes(acc[0] + acc[1], lane);

        const DecF2 neg_dot{-dot, -dot};
        const DecF2 r2{rstd, rstd};
        const DecF2 dx0 = dec_pk_mul_f32(dec_pk_fma_f32(neg_dot, y0, dy0), r2);
        const DecF2 dx1 = dec_pk_mul_f32(dec_pk_fma_f32(neg_dot, y1, dy1), r2);
        const DecF2 dx2 = dec_pk_mul_f32(dec_pk_fma_f32(neg_dot, y2, dy2), r2);
        const DecF2 dx3 = dec_pk_mul_f32(dec_pk_fma_f32(neg_dot, y3, dy3), r2);

        const DecU4Aligned4 out_w{
            dec_pack_bf16x2_rne(dx0[0], dx0[1]),
            dec_pack_bf16x2_rne(dx1[0], dx1[1]),
            dec_pack_bf16x2_rne(dx2[0], dx2[1]),
            dec_pack_bf16x2_rne(dx3[0], dx3[1]),
        };
        *(DecGlobalU4*)(reinterpret_cast<std::uint32_t*>(dx_base + elem_off)) = out_w;
    }
}

#else

template <int SplitV, int WavesPerWg, bool L2Norm = false>
__global__ void fwd_decode_vfirst_kernel(
    const __hip_bfloat16*, const __hip_bfloat16*, const __hip_bfloat16*,
    const float*, const float*, const float*, __hip_bfloat16*, float*,
    int, int, int, float, float) {}

template <int SplitV, int WavesPerWg, bool L2Norm = false, bool FuseGating = true>
__global__ void fwd_decode_paged_vfirst_kernel(
    const __hip_bfloat16*, const __hip_bfloat16*, const __hip_bfloat16*,
    const float*, const float*, const float*, __hip_bfloat16*, float*,
    int, int, int, float, float, DecodePagedArgs) {}

template <int SplitV, int WavesPerWg, bool L2Norm = false, bool UseSqc = false, bool SlcLoad = true>
__global__ void fwd_decode_paged_vfirst_bf16_kernel(
    const __hip_bfloat16*, const __hip_bfloat16*, const __hip_bfloat16*,
    const float*, const float*, const void*, __hip_bfloat16*, void*,
    int, int, int, float, float, DecodePagedArgs) {}

template <bool L2Norm = false, int WavesPerWg = 1, int VGroups = 4>
__global__ void fwd_decode_kfirst_kernel(
    const __hip_bfloat16*, const __hip_bfloat16*, const __hip_bfloat16*,
    const float*, const float*, const float*, __hip_bfloat16*, float*,
    int, int, int, float, float) {}

template <bool L2Norm = false, int WavesPerWg = 1, int VGroups = 4, bool StateBf16 = false, bool FuseGating = true>
__global__ void fwd_decode_paged_kfirst_kernel(
    const __hip_bfloat16*, const __hip_bfloat16*, const __hip_bfloat16*,
    const float*, const float*, const void*, __hip_bfloat16*, void*,
    int, int, int, float, float, DecodePagedArgs) {}

template <bool Strided>
__global__ void qk_l2norm_fwd_kernel(
    const __hip_bfloat16*, const __hip_bfloat16*, __hip_bfloat16*, __hip_bfloat16*,
    float*, float*, std::int64_t, int, std::int64_t, std::int64_t, float) {}

__global__ void qk_l2norm_bwd_kernel(
    const __hip_bfloat16*, const __hip_bfloat16*, const float*, const float*,
    const __hip_bfloat16*, const __hip_bfloat16*, __hip_bfloat16*, __hip_bfloat16*,
    std::int64_t) {}

#endif  // defined(__gfx936__) || defined(__gfx938__)

// ============================================================================
// Host Dispatch Heuristics (calibrated for 80-CU gfx936 @ 600+ MHz & 64-CU gfx938)
// ============================================================================
bool is_gfx938_device() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        return false;
    }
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

// Returns packed `(sv << 4) | waves_per_wg` for V-first FP32 Quarter-Wave decode.
// - Single-pass SV=2, W=4 (16 rows/wave, 8 waves/head, 0 mid-kernel waits, 40 w/CU, glc slc):
//   only ~2,100 VALU/head (<37% of 600 MHz 1100 GB/s cycle budget!) and >= 128 CTAs at total_heads >= 64.
// - Single-pass SV=4, W=4 (8 rows/wave, 16 waves/head, 40 w/CU) for small-medium B.
// - Single-pass 1-quad (4 rows/wave, 2x dwordx4/wave): SV=8, W=4 (64 CTAs on 64-CU gfx938) &
//   SV=16, W=2 (128 CTAs -> fills ALL 80 CUs on gfx936) for tiny B (`total_heads < 16`).
int choose_decode_vfirst_fp32_cfg(std::int64_t total_heads, int hw_cus) {
    (void)hw_cus;
    if (is_gfx938_device()) {
        // gfx938 (64 CU @ 1350 MHz):
        //   >= 2048 heads -> SV=4, W=4 (39 VGPRs, 40 w/CU, 1660+ GB/s on 397B B=32..128!)
        //   64..2047      -> SV=2, W=4 (60 VGPRs, 40 w/CU, beats baseline 1.01x-1.03x!)
        //   16..63        -> SV=4, W=4 (39 VGPRs, 40 w/CU)
        //   < 16          -> SV=8, W=4 (30 VGPRs, 40 w/CU, 1-quad 64 CTAs)
        if (total_heads >= 2048LL) return (4 << 4) | 4;
        if (total_heads >= 64LL) return (2 << 4) | 4;
        if (total_heads >= 16LL) return (4 << 4) | 4;
        return (8 << 4) | 4;
    }
    // 80 CUs on gfx936:
    //   >= 64 -> SV=2, W=4 (60 VGPRs, 40 w/CU, 8 waves/head -> ~3,000 GB/s 600 MHz VALU ceiling!)
    if (total_heads >= 64LL) return (2 << 4) | 4;
    if (total_heads >= 32LL) return (4 << 4) | 4;
    if (total_heads >= 16LL) return (8 << 4) | 2;
    return (16 << 4) | 2;
}

template <bool L2Norm>
int choose_decode_split_v_bf16(std::int64_t total_heads, int hw_cus) {
    (void)hw_cus;
    if (is_gfx938_device()) {
        if (total_heads >= 512LL) return 1;
        if (total_heads >= 32LL) return 2;
        if (total_heads >= 16LL) return 4;
        return 8;
    }
    if (total_heads >= 256LL) return 1;
    if (total_heads >= 64LL) return 2;
    if (total_heads >= 32LL) return 4;
    return 16;
}

template <bool L2Norm>
void launch_decode_vfirst_f32_legacy(
    const FlashQlaDecodeParams& params,
    float eff_scale,
    float l2norm_eps,
    std::int64_t total_heads,
    int hw_cus,
    hipStream_t stream) {
    const auto* q = static_cast<const __hip_bfloat16*>(params.q_ptr);
    const auto* k = static_cast<const __hip_bfloat16*>(params.k_ptr);
    const auto* vv = static_cast<const __hip_bfloat16*>(params.v_ptr);
    auto* o = static_cast<__hip_bfloat16*>(params.o_ptr);

    const int cfg = choose_decode_vfirst_fp32_cfg(total_heads, hw_cus);
    const int sv = cfg >> 4;
    const int w = cfg & 15;
    const unsigned grid = static_cast<unsigned>(total_heads * static_cast<std::int64_t>(sv));

#define LAUNCH_LEGACY_VF(SV, W)                                                       \
    hipLaunchKernelGGL(                                                               \
        (fwd_decode_vfirst_kernel<SV, W, L2Norm>), dim3(grid), dim3(64 * W), 0, stream, \
        q, k, vv, params.raw_g_ptr, params.beta_ptr, params.state_ptr,                \
        o, params.new_state_ptr,                                                      \
        params.batch_size, params.num_query_heads, params.num_value_heads,            \
        eff_scale, l2norm_eps)

    if (sv == 2 && w == 4) { LAUNCH_LEGACY_VF(2, 4); }
    else if (sv == 4 && w == 4) { LAUNCH_LEGACY_VF(4, 4); }
    else if (sv == 8 && w == 4) { LAUNCH_LEGACY_VF(8, 4); }
    else if (sv == 8 && w == 2) { LAUNCH_LEGACY_VF(8, 2); }
    else { LAUNCH_LEGACY_VF(16, 2); }
#undef LAUNCH_LEGACY_VF
}

template <bool L2Norm, bool FuseGating>
void launch_decode_paged_vfirst_f32_typed(
    const FlashQlaDecodeParams& params,
    const DecodePagedArgs& args,
    float eff_scale,
    float l2norm_eps,
    std::int64_t total_heads,
    int hw_cus,
    hipStream_t stream) {
    const auto* q = static_cast<const __hip_bfloat16*>(params.q_ptr);
    const auto* k = static_cast<const __hip_bfloat16*>(params.k_ptr);
    const auto* vv = static_cast<const __hip_bfloat16*>(params.v_ptr);
    auto* o = static_cast<__hip_bfloat16*>(params.o_ptr);

    const int cfg = choose_decode_vfirst_fp32_cfg(total_heads, hw_cus);
    const int sv = cfg >> 4;
    const int w = cfg & 15;
    const unsigned grid = static_cast<unsigned>(total_heads * static_cast<std::int64_t>(sv));

#define LAUNCH_PAGED_VF(SV, W)                                                                      \
    hipLaunchKernelGGL(                                                                             \
        (fwd_decode_paged_vfirst_kernel<SV, W, L2Norm, FuseGating>), dim3(grid), dim3(64 * W), 0, stream, \
        q, k, vv, params.raw_g_ptr, params.beta_ptr, params.state_ptr,                              \
        o, params.new_state_ptr,                                                                    \
        params.batch_size, params.num_query_heads, params.num_value_heads,                          \
        eff_scale, l2norm_eps, args)

    if (sv == 2 && w == 4) { LAUNCH_PAGED_VF(2, 4); }
    else if (sv == 4 && w == 4) { LAUNCH_PAGED_VF(4, 4); }
    else if (sv == 8 && w == 4) { LAUNCH_PAGED_VF(8, 4); }
    else if (sv == 8 && w == 2) { LAUNCH_PAGED_VF(8, 2); }
    else { LAUNCH_PAGED_VF(16, 2); }
#undef LAUNCH_PAGED_VF
}

template <bool L2Norm>
void dispatch_decode_kfirst_legacy(
    const FlashQlaDecodeParams& params,
    float eff_scale,
    float eps,
    int hw_cus,
    std::int64_t total_heads,
    hipStream_t stream) {
    (void)hw_cus;
    const auto* q = static_cast<const __hip_bfloat16*>(params.q_ptr);
    const auto* k = static_cast<const __hip_bfloat16*>(params.k_ptr);
    const auto* vv = static_cast<const __hip_bfloat16*>(params.v_ptr);
    auto* o = static_cast<__hip_bfloat16*>(params.o_ptr);

#define LAUNCH_KF_LEG(W, VG, GRID)                                                            \
    hipLaunchKernelGGL(                                                                       \
        (fwd_decode_kfirst_kernel<L2Norm, W, VG>), dim3(static_cast<unsigned>(GRID)),         \
        dim3(64 * W), 0, stream,                                                              \
        q, k, vv, params.raw_g_ptr, params.beta_ptr, params.state_ptr,                        \
        o, params.new_state_ptr,                                                              \
        params.batch_size, params.num_query_heads, params.num_value_heads, eff_scale, eps)

    // Flagship VG=16 (256 B/row CONTIGUOUS!, 2 waves/head, 20 w/CU, pipelined 16+16 loads) for
    // total_heads >= 256; VG=4 (40 w/CU, 8 waves/head) for small B (<= 128) to maximize wave/CU & latency.
    if (total_heads >= 256LL) {
        LAUNCH_KF_LEG(2, 16, total_heads);
    } else if (total_heads >= 64LL) {
        LAUNCH_KF_LEG(4, 4, total_heads * 2LL);
    } else if (total_heads >= 16LL) {
        LAUNCH_KF_LEG(2, 4, total_heads * 4LL);
    } else {
        LAUNCH_KF_LEG(1, 4, total_heads * 8LL);
    }
#undef LAUNCH_KF_LEG
}

template <bool L2Norm, bool StateBf16, bool FuseGating>
void dispatch_decode_paged_kfirst_typed(
    const FlashQlaDecodeParams& params,
    const DecodePagedArgs& args,
    float eff_scale,
    float eps,
    int hw_cus,
    std::int64_t total_heads,
    hipStream_t stream) {
    (void)hw_cus;
    const auto* q = static_cast<const __hip_bfloat16*>(params.q_ptr);
    const auto* k = static_cast<const __hip_bfloat16*>(params.k_ptr);
    const auto* vv = static_cast<const __hip_bfloat16*>(params.v_ptr);
    auto* o = static_cast<__hip_bfloat16*>(params.o_ptr);

#define LAUNCH_KF_PG(W, VG, GRID)                                                                            \
    hipLaunchKernelGGL(                                                                                      \
        (fwd_decode_paged_kfirst_kernel<L2Norm, W, VG, StateBf16, FuseGating>),                              \
        dim3(static_cast<unsigned>(GRID)), dim3(64 * W), 0, stream,                                          \
        q, k, vv, params.raw_g_ptr, params.beta_ptr,                                                         \
        static_cast<const void*>(params.state_ptr), o, static_cast<void*>(params.new_state_ptr),             \
        params.batch_size, params.num_query_heads, params.num_value_heads, eff_scale, eps, args)

    if constexpr (StateBf16) {
        // VG=8 (128 B/row, 2 waves/head) for large B (>= 256); VG=4 (40 w/CU) for small/med B.
        if (total_heads >= 256LL) {
            LAUNCH_KF_PG(2, 8, total_heads);
        } else if (total_heads >= 128LL) {
            LAUNCH_KF_PG(4, 4, total_heads);
        } else if (total_heads >= 32LL) {
            LAUNCH_KF_PG(2, 4, total_heads * 2LL);
        } else {
            LAUNCH_KF_PG(1, 4, total_heads * 4LL);
        }
    } else {
        // Flagship VG=16 (256 B/row CONTIGUOUS!, 2 waves/head, 20 w/CU, pipelined 16+16 loads) for
        // total_heads >= 256; VG=4 (40 w/CU, 8 waves/head) for small B (<= 128).
        if (total_heads >= 256LL) {
            LAUNCH_KF_PG(2, 16, total_heads);
        } else if (total_heads >= 64LL) {
            LAUNCH_KF_PG(4, 4, total_heads * 2LL);
        } else if (total_heads >= 16LL) {
            LAUNCH_KF_PG(2, 4, total_heads * 4LL);
        } else {
            LAUNCH_KF_PG(1, 4, total_heads * 8LL);
        }
    }
#undef LAUNCH_KF_PG
}

template <bool L2Norm>
int launch_decode_impl(
    const FlashQlaDecodeParams& params,
    float eff_scale,
    float l2norm_eps,
    hipStream_t stream) {
    const int hw_cus = resolve_device_cu_count();
    const std::int64_t total_heads =
        static_cast<std::int64_t>(params.batch_size) * static_cast<std::int64_t>(params.num_value_heads);

    if (params.state_v_first != 0) {
        launch_decode_vfirst_f32_legacy<L2Norm>(params, eff_scale, l2norm_eps, total_heads, hw_cus, stream);
    } else {
        dispatch_decode_kfirst_legacy<L2Norm>(params, eff_scale, l2norm_eps, hw_cus, total_heads, stream);
    }
    return hipGetLastError() == hipSuccess ? FLASH_QLA_STATUS_SUCCESS : FLASH_QLA_STATUS_HIP_ERROR;
}

template <bool L2Norm, bool StateBf16>
int launch_decode_paged_impl(
    const FlashQlaDecodePagedParams& p,
    float eff_scale,
    float l2norm_eps,
    hipStream_t stream) {
    const FlashQlaDecodeParams& params = p.base.base;
    const int hw_cus = resolve_device_cu_count();
    const std::int64_t total_heads =
        static_cast<std::int64_t>(params.batch_size) * static_cast<std::int64_t>(params.num_value_heads);

    DecodePagedArgs args{};
    args.state_indices_ptr = p.state_indices_ptr;
    args.state_slot_stride_elems = (p.state_slot_stride_elems > 0)
        ? p.state_slot_stride_elems
        : static_cast<std::int64_t>(params.num_value_heads) * 16384LL;
    args.num_state_slots = p.num_state_slots;
    args.q_row_stride_elems = (p.q_row_stride_elems > 0)
        ? p.q_row_stride_elems
        : static_cast<std::int64_t>(params.num_query_heads) * 128LL;
    args.k_row_stride_elems = (p.k_row_stride_elems > 0)
        ? p.k_row_stride_elems
        : static_cast<std::int64_t>(params.num_query_heads) * 128LL;
    args.v_row_stride_elems = (p.v_row_stride_elems > 0)
        ? p.v_row_stride_elems
        : static_cast<std::int64_t>(params.num_value_heads) * 128LL;
    args.a_ptr = p.a_ptr;
    args.b_ptr = p.b_ptr;
    args.a_log_ptr = p.a_log_ptr;
    args.dt_bias_ptr = p.dt_bias_ptr;
    args.softplus_beta = p.softplus_beta;
    args.inv_softplus_beta = (p.fuse_gating != 0) ? (1.0F / p.softplus_beta) : 1.0F;
    args.softplus_threshold = p.softplus_threshold;
    args.state_indices_is_i32 = p.state_indices_is_i32;
    args.fuse_gating = p.fuse_gating;
    args.gating_ab_is_fp32 = p.gating_ab_is_fp32;
    args.dt_bias_is_bf16 = p.dt_bias_is_bf16;

    const auto* q = static_cast<const __hip_bfloat16*>(params.q_ptr);
    const auto* k = static_cast<const __hip_bfloat16*>(params.k_ptr);
    const auto* vv = static_cast<const __hip_bfloat16*>(params.v_ptr);
    auto* o = static_cast<__hip_bfloat16*>(params.o_ptr);

    if (params.state_v_first != 0) {
        if constexpr (StateBf16) {
            const void* st = static_cast<const void*>(params.state_ptr);
            void* dst = static_cast<void*>(params.new_state_ptr);
            const int sv = choose_decode_split_v_bf16<L2Norm>(total_heads, hw_cus);
            const unsigned grid = static_cast<unsigned>(total_heads * static_cast<std::int64_t>(sv));
            const bool can_sqc = (args.fuse_gating != 0) &&
                (((reinterpret_cast<std::uintptr_t>(args.a_log_ptr) |
                   reinterpret_cast<std::uintptr_t>(args.dt_bias_ptr)) & 3u) == 0u);
            switch (sv) {
                case 1:
                    if (can_sqc) {
                        hipLaunchKernelGGL(
                            (fwd_decode_paged_vfirst_bf16_kernel<1, 4, L2Norm, true, true>),
                            dim3(grid), dim3(256), 0, stream,
                            q, k, vv, params.raw_g_ptr, params.beta_ptr, st, o, dst,
                            params.batch_size, params.num_query_heads, params.num_value_heads,
                            eff_scale, l2norm_eps, args);
                    } else {
                        hipLaunchKernelGGL(
                            (fwd_decode_paged_vfirst_bf16_kernel<1, 4, L2Norm, false, true>),
                            dim3(grid), dim3(256), 0, stream,
                            q, k, vv, params.raw_g_ptr, params.beta_ptr, st, o, dst,
                            params.batch_size, params.num_query_heads, params.num_value_heads,
                            eff_scale, l2norm_eps, args);
                    }
                    break;
                case 2:
                    if (can_sqc) {
                        hipLaunchKernelGGL(
                            (fwd_decode_paged_vfirst_bf16_kernel<2, 4, L2Norm, true, true>),
                            dim3(grid), dim3(256), 0, stream,
                            q, k, vv, params.raw_g_ptr, params.beta_ptr, st, o, dst,
                            params.batch_size, params.num_query_heads, params.num_value_heads,
                            eff_scale, l2norm_eps, args);
                    } else {
                        hipLaunchKernelGGL(
                            (fwd_decode_paged_vfirst_bf16_kernel<2, 4, L2Norm, false, true>),
                            dim3(grid), dim3(256), 0, stream,
                            q, k, vv, params.raw_g_ptr, params.beta_ptr, st, o, dst,
                            params.batch_size, params.num_query_heads, params.num_value_heads,
                            eff_scale, l2norm_eps, args);
                    }
                    break;
                case 4:
                    if (can_sqc) {
                        hipLaunchKernelGGL(
                            (fwd_decode_paged_vfirst_bf16_kernel<4, 4, L2Norm, true, true>),
                            dim3(grid), dim3(256), 0, stream,
                            q, k, vv, params.raw_g_ptr, params.beta_ptr, st, o, dst,
                            params.batch_size, params.num_query_heads, params.num_value_heads,
                            eff_scale, l2norm_eps, args);
                    } else {
                        hipLaunchKernelGGL(
                            (fwd_decode_paged_vfirst_bf16_kernel<4, 4, L2Norm, false, true>),
                            dim3(grid), dim3(256), 0, stream,
                            q, k, vv, params.raw_g_ptr, params.beta_ptr, st, o, dst,
                            params.batch_size, params.num_query_heads, params.num_value_heads,
                            eff_scale, l2norm_eps, args);
                    }
                    break;
                case 8:
                    if (can_sqc) {
                        hipLaunchKernelGGL(
                            (fwd_decode_paged_vfirst_bf16_kernel<8, 4, L2Norm, true, true>),
                            dim3(grid), dim3(256), 0, stream,
                            q, k, vv, params.raw_g_ptr, params.beta_ptr, st, o, dst,
                            params.batch_size, params.num_query_heads, params.num_value_heads,
                            eff_scale, l2norm_eps, args);
                    } else {
                        hipLaunchKernelGGL(
                            (fwd_decode_paged_vfirst_bf16_kernel<8, 4, L2Norm, false, true>),
                            dim3(grid), dim3(256), 0, stream,
                            q, k, vv, params.raw_g_ptr, params.beta_ptr, st, o, dst,
                            params.batch_size, params.num_query_heads, params.num_value_heads,
                            eff_scale, l2norm_eps, args);
                    }
                    break;
                default:
                    hipLaunchKernelGGL(
                        (fwd_decode_paged_vfirst_bf16_kernel<16, 2, L2Norm, false, true>),
                        dim3(grid), dim3(128), 0, stream,
                        q, k, vv, params.raw_g_ptr, params.beta_ptr, st, o, dst,
                        params.batch_size, params.num_query_heads, params.num_value_heads,
                        eff_scale, l2norm_eps, args);
                    break;
            }
        } else {
            if (args.fuse_gating != 0) {
                launch_decode_paged_vfirst_f32_typed<L2Norm, true>(
                    params, args, eff_scale, l2norm_eps, total_heads, hw_cus, stream);
            } else {
                launch_decode_paged_vfirst_f32_typed<L2Norm, false>(
                    params, args, eff_scale, l2norm_eps, total_heads, hw_cus, stream);
            }
        }
    } else {
        if (args.fuse_gating != 0) {
            dispatch_decode_paged_kfirst_typed<L2Norm, StateBf16, true>(
                params, args, eff_scale, l2norm_eps, hw_cus, total_heads, stream);
        } else {
            dispatch_decode_paged_kfirst_typed<L2Norm, StateBf16, false>(
                params, args, eff_scale, l2norm_eps, hw_cus, total_heads, stream);
        }
    }
    return hipGetLastError() == hipSuccess ? FLASH_QLA_STATUS_SUCCESS : FLASH_QLA_STATUS_HIP_ERROR;
}

}  // namespace

// ============================================================================
// Public Module Entrypoints (declared in include/gfx938/decode_gfx938.h)
// ============================================================================
int launch_decode(
    const FlashQlaDecodeParams& params,
    float eff_scale,
    bool use_qk_l2norm,
    float l2norm_eps,
    hipStream_t stream) {
    if (use_qk_l2norm) {
        return launch_decode_impl<true>(params, eff_scale, l2norm_eps, stream);
    }
    return launch_decode_impl<false>(params, eff_scale, l2norm_eps, stream);
}

int launch_decode_paged(
    const FlashQlaDecodePagedParams& params,
    float eff_scale,
    hipStream_t stream) {
    if (params.state_is_bf16 != 0) {
        if (params.base.use_qk_l2norm != 0) {
            return launch_decode_paged_impl<true, true>(params, eff_scale, params.base.l2norm_eps, stream);
        }
        return launch_decode_paged_impl<false, true>(params, eff_scale, params.base.l2norm_eps, stream);
    }
    if (params.base.use_qk_l2norm != 0) {
        return launch_decode_paged_impl<true, false>(params, eff_scale, params.base.l2norm_eps, stream);
    }
    return launch_decode_paged_impl<false, false>(params, eff_scale, params.base.l2norm_eps, stream);
}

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
    hipStream_t stream) {
    const std::int64_t total_vecs = num_rows * static_cast<std::int64_t>(num_query_heads);
    const std::int64_t wg_needed = (total_vecs + 15LL) / 16LL;
    if (wg_needed <= 0) return FLASH_QLA_STATUS_INVALID_VALUE;
    const int hw_cus = resolve_device_cu_count();
    const std::int64_t max_wgs = static_cast<std::int64_t>(hw_cus) * 8LL;
    const unsigned grid_x = static_cast<unsigned>(std::min<std::int64_t>(wg_needed, max_wgs));
    const std::int64_t def_stride = static_cast<std::int64_t>(num_query_heads) * 128LL;
    const bool is_strided =
        (q_row_stride_elems > 0 && q_row_stride_elems != def_stride) ||
        (k_row_stride_elems > 0 && k_row_stride_elems != def_stride);

    if (is_strided) {
        hipLaunchKernelGGL(
            (qk_l2norm_fwd_kernel<true>),
            dim3(grid_x, 2u, 1u), dim3(256), 0, stream,
            static_cast<const __hip_bfloat16*>(q_ptr),
            static_cast<const __hip_bfloat16*>(k_ptr),
            static_cast<__hip_bfloat16*>(q_norm_ptr),
            static_cast<__hip_bfloat16*>(k_norm_ptr),
            q_rstd_ptr, k_rstd_ptr,
            num_rows, num_query_heads, q_row_stride_elems, k_row_stride_elems, eps);
    } else {
        hipLaunchKernelGGL(
            (qk_l2norm_fwd_kernel<false>),
            dim3(grid_x, 2u, 1u), dim3(256), 0, stream,
            static_cast<const __hip_bfloat16*>(q_ptr),
            static_cast<const __hip_bfloat16*>(k_ptr),
            static_cast<__hip_bfloat16*>(q_norm_ptr),
            static_cast<__hip_bfloat16*>(k_norm_ptr),
            q_rstd_ptr, k_rstd_ptr,
            num_rows, num_query_heads, 0LL, 0LL, eps);
    }
    return hipGetLastError() == hipSuccess ? FLASH_QLA_STATUS_SUCCESS : FLASH_QLA_STATUS_HIP_ERROR;
}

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
    hipStream_t stream) {
    const std::int64_t total_vecs = num_rows * static_cast<std::int64_t>(num_query_heads);
    const std::int64_t wg_needed = (total_vecs + 15LL) / 16LL;
    if (wg_needed <= 0) return FLASH_QLA_STATUS_INVALID_VALUE;
    const int hw_cus = resolve_device_cu_count();
    const std::int64_t max_wgs = static_cast<std::int64_t>(hw_cus) * 8LL;
    const unsigned grid_x = static_cast<unsigned>(std::min<std::int64_t>(wg_needed, max_wgs));
    hipLaunchKernelGGL(
        qk_l2norm_bwd_kernel,
        dim3(grid_x, 2u, 1u), dim3(256), 0, stream,
        static_cast<const __hip_bfloat16*>(q_norm_ptr),
        static_cast<const __hip_bfloat16*>(k_norm_ptr),
        q_rstd_ptr, k_rstd_ptr,
        static_cast<const __hip_bfloat16*>(dq_norm_ptr),
        static_cast<const __hip_bfloat16*>(dk_norm_ptr),
        static_cast<__hip_bfloat16*>(dq_ptr),
        static_cast<__hip_bfloat16*>(dk_ptr),
        total_vecs);
    return hipGetLastError() == hipSuccess ? FLASH_QLA_STATUS_SUCCESS : FLASH_QLA_STATUS_HIP_ERROR;
}

}  // namespace flashqla::gfx938::decode
