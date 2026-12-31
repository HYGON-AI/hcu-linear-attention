// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Native KDA Recurrent Inference (T_q=1 DECODE & T_q=1..16 TARGET_VERIFY chain + EAGLE tree)
// for gfx936 (80 CU) and gfx938 (64 CU).
//
// Hard hardware guarantees:
//   - Strictly 0 B workspace, 0 B LDS, zero hipMalloc, zero stream sync, 100% HIP-Graph safe.
//   - Zero unsupported ISA; gfx938-only v_cvt_bf16_f32 strictly guarded by #if defined(__gfx938__).
//   - Zero VGPR/SGPR spills, zero private scratch, zero global atomics, zero flat_* memory ops.
//   - 64-bit SGPR base + 32-bit VGPR offset global_load/store_dwordx4/x2 for near-roofline HBM BW.

#include "ops/kda/gfx936-gfx938/kda_infer_gfx938.h"

#include <atomic>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#endif

namespace hcu_la::ops::kda::gfx938 {
namespace {

enum KdaInferFlagBit : std::uint32_t {
    kInfIdxI32          = 1u << 0,
    kInfCommitFinal     = 1u << 1,
    kInfInitBf16        = 1u << 2,
    kInfFinalBf16       = 1u << 3,
    kInfInterBf16       = 1u << 4,
    kInfUseL2Norm       = 1u << 5,
    kInfFuseBetaSigmoid = 1u << 6,
    kInfAllowNegEigval  = 1u << 7,
    kInfSafeGate        = 1u << 8,
    kInfDtBiasBf16      = 1u << 9,
    kInfBetaFp32        = 1u << 10,
    kInfRawGateBf16     = 1u << 11,
    kInfPagedInit       = 1u << 12,
    kInfPagedFinal      = 1u << 13,
};

// Compact by-value argument bundle (avoids keeping 25+ args live in SGPRs -> 0 SGPR spills).
struct KdaInferArgs {
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* g_ptr;
    const void* beta_ptr;
    const void* state_in_ptr;
    void* o_ptr;
    void* state_out_ptr;
    void* inter_state_ptr;
    const void* cache_indices_ptr;
    const void* write_cache_indices_ptr;
    const std::uint8_t* has_initial_state_ptr;
    const std::int32_t* parent_token_idx_ptr;
    const float* a_log_ptr;
    const void* dt_bias_ptr;

    std::int64_t state_slot_stride;
    std::int64_t num_state_slots;
    std::int64_t q_row_stride;
    std::int64_t k_row_stride;
    std::int64_t v_row_stride;

    int batch_size;
    int query_tokens;
    int num_query_heads;
    int num_value_heads;
    int gqa_ratio;
    std::uint32_t flags;

    float scale;
    float l2norm_eps;
    float softplus_beta;
    float inv_softplus_beta;
    float softplus_threshold;
    float lower_bound;
};

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx938__))

namespace prim = ::flashqla::gfx938::prim;

using InfF2 = float __attribute__((ext_vector_type(2)));
using InfF4 = float __attribute__((ext_vector_type(4)));
typedef InfF4 InfF4Aligned4 __attribute__((aligned(4)));
typedef std::uint32_t InfU2Aligned4 __attribute__((ext_vector_type(2), aligned(4)));
typedef std::uint32_t InfU4Aligned4 __attribute__((ext_vector_type(4), aligned(4)));
static_assert(alignof(InfF4Aligned4) == 4u);
static_assert(alignof(InfU2Aligned4) == 4u);
static_assert(alignof(InfU4Aligned4) == 4u);

__device__ __forceinline__ int inf_lane() {
    return static_cast<int>(threadIdx.x & 63u);
}

__device__ __forceinline__ int inf_rfl_i32(int v) {
    return __builtin_amdgcn_readfirstlane(v);
}

__device__ __forceinline__ std::uint32_t inf_rfl_u32(std::uint32_t v) {
    return static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
}

__device__ __forceinline__ float inf_rfl_f32(float v) {
    return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(v)));
}

__device__ __forceinline__ float inf_vflt(float v) {
    asm volatile("" : "+v"(v));
    return v;
}

struct KdaStepScalars {
    float scale;
    float l2norm_eps;
    float sp_beta;
    float inv_sp_beta;
    float sp_thresh;
    float lower_bound;
};

__device__ __forceinline__ KdaStepScalars inf_make_step_scalars_s(const KdaInferArgs& args) {
    return KdaStepScalars{
        inf_rfl_f32(args.scale),
        inf_rfl_f32(args.l2norm_eps),
        inf_rfl_f32(args.softplus_beta),
        inf_rfl_f32(args.inv_softplus_beta),
        inf_rfl_f32(args.softplus_threshold),
        inf_rfl_f32(args.lower_bound)};
}

template <bool FuseGate>
__device__ __forceinline__ KdaStepScalars inf_make_step_scalars_v(const KdaInferArgs& args) {
    return KdaStepScalars{
        inf_vflt(args.scale),
        inf_vflt(args.l2norm_eps),
        FuseGate ? inf_vflt(args.softplus_beta) : 0.0f,
        FuseGate ? inf_vflt(args.inv_softplus_beta) : 0.0f,
        FuseGate ? inf_vflt(args.softplus_threshold) : 0.0f,
        inf_vflt(args.lower_bound)};
}

// Uniform 64-bit SGPR pointer arithmetic with strictly unsigned halves (0 [ISA-RFL-SEXT]).
__device__ __forceinline__ const void* inf_sptr_const(const void* base, std::int64_t byte_off) {
    const std::uint64_t addr = reinterpret_cast<std::uint64_t>(base) +
                               static_cast<std::uint64_t>(byte_off);
    const std::uint32_t lo = inf_rfl_u32(static_cast<std::uint32_t>(addr & 0xFFFFFFFFull));
    const std::uint32_t hi = inf_rfl_u32(static_cast<std::uint32_t>(addr >> 32));
    return reinterpret_cast<const void*>(
        static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32));
}

__device__ __forceinline__ void* inf_sptr_mut(void* base, std::int64_t byte_off) {
    return const_cast<void*>(inf_sptr_const(base, byte_off));
}

__device__ __forceinline__ InfF2 inf_pk_mul_f32(InfF2 a, InfF2 b) {
    InfF2 out;
    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
}

__device__ __forceinline__ InfF2 inf_pk_add_f32(InfF2 a, InfF2 b) {
    InfF2 out;
    asm volatile("v_pk_add_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
}

__device__ __forceinline__ InfF2 inf_pk_fma_f32(InfF2 a, InfF2 b, InfF2 c) {
    InfF2 out;
    asm volatile("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
}

__device__ __forceinline__ void inf_pk_mul_f32_inplace(InfF2& a, InfF2 b) {
    asm volatile("v_pk_mul_f32 %0, %0, %1" : "+v"(a) : "v"(b));
}

__device__ __forceinline__ void inf_pk_fma_f32_inplace(InfF2 a, InfF2 b, InfF2& c) {
    asm volatile("v_pk_fma_f32 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b));
}

// Splat scalar `x` into a fresh 2-VGPR pair without forcing `x` into an aligned 64-bit pair!
// Prevents LLVM from reserving 8 dead buddy VGPRs for cur/nxt ds_bpermute outputs -> unlocks 20 w/CU!
__device__ __forceinline__ InfF2 inf_splat_f2(float x) {
    float a, b;
    asm volatile("v_mov_b32 %0, %2\n\tv_mov_b32 %1, %2" : "=&v"(a), "=&v"(b) : "v"(x));
    return InfF2{a, b};
}

// Mark InfF4 registers initialized (0 instructions) and zero-fill strictly inside cold !has_init branch
// so LLVM StructurizeCFG cannot hoist 64 wasted v_mov_b64 zero-fills onto the hot has_init==true path!
template <int StartR, int CountR>
__device__ __forceinline__ void inf_undef_f4_slice(InfF4* h) {
#pragma unroll
    for (int i = 0; i < CountR; ++i) {
        asm volatile("" : "=v"(h[StartR + i]));
    }
}

template <int StartR, int CountR>
__device__ __forceinline__ void inf_zero_f4_slice_cold(InfF4* h) {
    const InfF4 z{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < CountR; ++i) {
        asm volatile("v_mov_b32 %0, 0" : "=v"(h[StartR + i][0]));
        asm volatile("v_mov_b32 %0, 0" : "=v"(h[StartR + i][1]));
        asm volatile("v_mov_b32 %0, 0" : "=v"(h[StartR + i][2]));
        asm volatile("v_mov_b32 %0, 0" : "=v"(h[StartR + i][3]));
    }
    (void)z;
}

template <int StartR, int CountR>
__device__ __forceinline__ void inf_undef_u4_slice(InfU4Aligned4* u) {
#pragma unroll
    for (int i = 0; i < CountR; ++i) {
        asm volatile("" : "=v"(u[StartR + i]));
    }
}

template <int StartR, int CountR>
__device__ __forceinline__ void inf_zero_u4_slice_cold(InfU4Aligned4* u) {
#pragma unroll
    for (int i = 0; i < CountR; ++i) {
        asm volatile("v_mov_b32 %0, 0" : "=v"(u[StartR + i][0]));
        asm volatile("v_mov_b32 %0, 0" : "=v"(u[StartR + i][1]));
        asm volatile("v_mov_b32 %0, 0" : "=v"(u[StartR + i][2]));
        asm volatile("v_mov_b32 %0, 0" : "=v"(u[StartR + i][3]));
    }
}

// Uniform read-only SQC (Scalar L1 Cache, address_space(4)) helpers (0 TCP/vL1D pollution!).
using InfSqcU32 = const __attribute__((address_space(4))) std::uint32_t;
using InfSqcI32 = const __attribute__((address_space(4))) std::int32_t;
using InfSqcI64 = const __attribute__((address_space(4))) std::int64_t;
using InfSqcF32 = const __attribute__((address_space(4))) float;

template <typename SqcPtrT>
__device__ __forceinline__ SqcPtrT inf_sqc_ptr(const void* base, std::int64_t byte_off) {
    return reinterpret_cast<SqcPtrT>(
        reinterpret_cast<std::uint64_t>(inf_sptr_const(base, byte_off)));
}

__device__ __forceinline__ std::uint32_t inf_sqc_load_u16(const void* base, std::int64_t byte_off) {
    const std::uint64_t addr = reinterpret_cast<std::uint64_t>(inf_sptr_const(base, byte_off));
    const std::uint32_t w = *reinterpret_cast<InfSqcU32*>(addr & ~static_cast<std::uint64_t>(3ull));
    const unsigned shift = static_cast<unsigned>((addr & 2ull) << 3);
    return (w >> shift) & 0xffffu;
}

__device__ __forceinline__ std::int64_t inf_sqc_load_slot_idx(
    const void* indices_ptr, bool idx_i32, int b) {
    if (idx_i32) {
        return static_cast<std::int64_t>(
            *inf_sqc_ptr<InfSqcI32*>(indices_ptr, static_cast<std::int64_t>(b) * 4LL));
    }
    return *inf_sqc_ptr<InfSqcI64*>(indices_ptr, static_cast<std::int64_t>(b) * 8LL);
}

__device__ __forceinline__ InfF2 inf_decode_bf16x2(std::uint32_t w) {
    return InfF2{__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)};
}

// Prevent LLVM CSE from holding 64 decoded FP32 VGPRs live across 2-pass BF16 decode.
__device__ __forceinline__ InfF2 inf_decode_bf16x2_nocse(std::uint32_t w) {
    asm volatile("" : "+v"(w));
    return InfF2{__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)};
}

// Hardware v_cvt_bf16_f32 on gfx938 (strictly guarded), branchless exact IEEE RNE on gfx936.
__device__ __forceinline__ std::uint32_t inf_pack_bf16x2_rne(float lo, float hi) {
#if defined(__gfx938__)
    return prim::pack_bf16x2_fast(lo, hi);
#else
    std::uint32_t ua = __float_as_uint(lo);
    std::uint32_t ub = __float_as_uint(hi);
    ua += 0x7fffu + ((ua >> 16) & 1u);
    ub += 0x7fffu + ((ub >> 16) & 1u);
    return (ua >> 16) | (ub & 0xffff0000u);
#endif
}

__device__ __forceinline__ float inf_exp2f(float x) {
    return __builtin_amdgcn_exp2f(x);
}

__device__ __forceinline__ float inf_log2f(float x) {
    return __builtin_amdgcn_logf(x);
}

__device__ __forceinline__ float inf_rsqrt_exact(float x) {
#pragma clang fp contract(off)
    const float y0 = __builtin_amdgcn_rsqf(x);
    const float y1 = fmaf(y0, fmaf(-0.5f * x, y0 * y0, 0.5f), y0);
    return (x > 1.0e-36f && x < 1.0e36f) ? y1 : y0;
}

__device__ __forceinline__ float inf_rcp_exact(float x) {
#pragma clang fp contract(off)
    const float r = __builtin_amdgcn_rcpf(x);
    return r * fmaf(-x, r, 2.0f);
}

__device__ __forceinline__ float inf_softplus(float x, float sp_beta, float inv_sp_beta, float thresh) {
#pragma clang fp contract(off)
    constexpr float kLog2E_ = 1.4426950408889634f;
    constexpr float kLn2_   = 0.6931471805599453f;
    const float bx = sp_beta * x;
    const float bx_safe = fminf(bx, thresh);
    const float sp = inv_sp_beta * (inf_log2f(1.0f + inf_exp2f(bx_safe * kLog2E_)) * kLn2_);
    return (bx <= thresh) ? sp : x;
}

__device__ __forceinline__ float inf_sigmoid(float x) {
#pragma clang fp contract(off)
    constexpr float kLog2E_ = 1.4426950408889634f;
    const float neg_x_l2 = fminf(-x * kLog2E_, 88.0f);
    return inf_rcp_exact(1.0f + inf_exp2f(neg_x_l2));
}

// Pure 4-op VALU DPP 16-lane reduction within each quarter-wave (0 ds_bpermute, 0 lgkmcnt!).
// All 16 lanes of each quarter-wave receive the complete 16-lane sum.
__device__ __forceinline__ float inf_sum16_dpp(float v) {
#pragma clang fp contract(off)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 15, 15, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 15, 15, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x124, 15, 15, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, true));
    return v;
}

template <int N>
__device__ __forceinline__ void inf_sum16_dpp_batch(float (&v)[N]) {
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

// Pure-DPP wave64 uniform sum (0 ds_bpermute, 0 lgkmcnt!).
__device__ __forceinline__ float inf_wave64_sum(float v) {
#pragma clang fp contract(off)
    v = inf_sum16_dpp(v);
    const float s0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
    const float s1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
    const float s2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 32));
    const float s3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 48));
    return (s0 + s1) + (s2 + s3);
}

// Zero-branch quarter-wave scalar select (qwave 0 -> s0, 1 -> s1, 2 -> s2, 3 -> s3).
__device__ __forceinline__ float inf_select_quad(float s0, float s1, float s2, float s3) {
    float d01, d23, out;
    const std::uint64_t m01 = 0x00000000ffff0000ull;
    const std::uint64_t m23 = 0xffff000000000000ull;
    const std::uint64_t mhi = 0xffffffff00000000ull;
    asm volatile("v_cndmask_b32_e64 %0, %1, %2, %3" : "=v"(d01) : "v"(s0), "v"(s1), "s"(m01));
    asm volatile("v_cndmask_b32_e64 %0, %1, %2, %3" : "=v"(d23) : "v"(s2), "v"(s3), "s"(m23));
    asm volatile("v_cndmask_b32_e64 %0, %1, %2, %3" : "=v"(out) : "v"(d01), "v"(d23), "s"(mhi));
    return out;
}

// Zero-branch half-wave scalar select (half 0 -> s0, half 1 -> s1).
__device__ __forceinline__ float inf_select_half(float s0, float s1) {
    float out;
    const std::uint64_t mask = 0xffffffff00000000ull;
    asm volatile("v_cndmask_b32_e64 %0, %1, %2, %3"
                 : "=v"(out) : "v"(s0), "v"(s1), "s"(mask));
    return out;
}

// Pure-DPP batched 32-lane half-wave reduction (0 ds_bpermute, 0 lgkmcnt, 0 DPP hazard!).
template <int N>
__device__ __forceinline__ void inf_halfwave32_sum_batch(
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

// Zero-LDS K-lane reduction for 4 V-columns across klane = lane >> ctz(VGroups) (VGroups in {4, 8, 16}).
template <int VGroups>
__device__ __forceinline__ void inf_k_sum_f4(InfF2& lo, InfF2& hi, int lane) {
#pragma clang fp contract(off)
    static_assert(VGroups == 4 || VGroups == 8 || VGroups == 16);
#pragma unroll
    for (int mask = VGroups; mask <= 32; mask <<= 1) {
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
        lo = inf_pk_add_f32(lo, InfF2{p0, p1});
        hi = inf_pk_add_f32(hi, InfF2{p2, p3});
    }
}

// Zero-LDS 16-K-lane reduction for 4 V-columns (max_lgkm = 4 <= 14, bit-identical across klane).
__device__ __forceinline__ void inf_k16_sum_f4(InfF2& lo, InfF2& hi, int lane) {
    inf_k_sum_f4<4>(lo, hi, lane);
}

// Uniform SGPR-base scalar global loads (zero flat_*, safe for any alignment & 64-bit GPUVM).
__device__ __forceinline__ std::uint32_t inf_gload_u32_s(const void* sptr) {
    const std::uint32_t vzero = 0u;
    std::uint32_t out = 0u;
    asm volatile("global_load_dword %0, %1, %2 offset:0\n\ts_waitcnt vmcnt(0)"
                 : "=&v"(out) : "v"(vzero), "s"(sptr) : "memory");
    return inf_rfl_u32(out);
}

__device__ __forceinline__ std::uint32_t inf_gload_u16_s(const void* sptr) {
    const std::uint32_t vzero = 0u;
    std::uint32_t out = 0u;
    asm volatile("global_load_ushort %0, %1, %2 offset:0\n\ts_waitcnt vmcnt(0)"
                 : "=&v"(out) : "v"(vzero), "s"(sptr) : "memory");
    return inf_rfl_u32(out);
}

__device__ __forceinline__ std::uint32_t inf_gload_u8_s(const void* sptr) {
    const std::uint32_t vzero = 0u;
    std::uint32_t out = 0u;
    asm volatile("global_load_ubyte %0, %1, %2 offset:0\n\ts_waitcnt vmcnt(0)"
                 : "=&v"(out) : "v"(vzero), "s"(sptr) : "memory");
    return inf_rfl_u32(out);
}

__device__ __forceinline__ std::int64_t inf_gload_i64_s(const void* sptr) {
    const std::uint32_t vzero = 0u;
    InfU2Aligned4 out{0u, 0u};
    asm volatile("global_load_dwordx2 %0, %1, %2 offset:0\n\ts_waitcnt vmcnt(0)"
                 : "=&v"(out) : "v"(vzero), "s"(sptr) : "memory");
    const std::uint32_t lo = inf_rfl_u32(out[0]);
    const std::uint32_t hi = inf_rfl_u32(out[1]);
    return static_cast<std::int64_t>(
        static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(hi) << 32));
}

__device__ __forceinline__ std::int64_t inf_resolve_slot_idx(
    const void* indices_ptr, std::uint32_t uflags, int b) {
    if (indices_ptr == nullptr) {
        return static_cast<std::int64_t>(b);
    }
    if ((uflags & kInfIdxI32) != 0u) {
        const void* p = inf_sptr_const(indices_ptr, static_cast<std::int64_t>(b) * 4LL);
        return static_cast<std::int64_t>(static_cast<std::int32_t>(inf_gload_u32_s(p)));
    }
    const void* p = inf_sptr_const(indices_ptr, static_cast<std::int64_t>(b) * 8LL);
    return inf_gload_i64_s(p);
}

__device__ __forceinline__ bool inf_slot_valid(std::int64_t slot, std::int64_t num_slots) {
    return slot >= 0 && (num_slots <= 0 || slot < num_slots);
}

__device__ __forceinline__ bool inf_has_init_seq(const std::uint8_t* has_init_ptr, int b) {
    if (has_init_ptr == nullptr) return true;
    const void* p = inf_sptr_const(has_init_ptr, static_cast<std::int64_t>(b));
    return inf_gload_u8_s(p) != 0u;
}

__device__ __forceinline__ bool inf_resolve_read_slot(
    const KdaInferArgs& args,
    std::uint32_t uflags,
    int b,
    std::int64_t& pool_slot_out,
    std::int64_t& read_slot_out,
    bool& read_is_paged_out) {
    const std::int64_t pool_slot = inf_resolve_slot_idx(args.cache_indices_ptr, uflags, b);
    pool_slot_out = pool_slot;
    if (!inf_slot_valid(pool_slot, args.num_state_slots)) {
        read_slot_out = -1;
        read_is_paged_out = false;
        return false;
    }
    const bool paged_init = ((uflags & kInfPagedInit) != 0u) ||
                            ((uflags & (kInfPagedInit | kInfPagedFinal)) == 0u);
    read_is_paged_out = paged_init;
    read_slot_out = paged_init ? pool_slot : static_cast<std::int64_t>(b);
    return true;
}

__device__ __forceinline__ void* inf_resolve_write_head_s(
    const KdaInferArgs& args,
    std::uint32_t uflags,
    int b,
    int hv,
    int nvh,
    std::int64_t pool_slot,
    bool final_bf16) {
    if ((uflags & kInfCommitFinal) == 0u || args.state_out_ptr == nullptr) {
        return nullptr;
    }
    bool write_is_paged = true;
    std::int64_t write_slot = pool_slot;
    if (args.write_cache_indices_ptr != nullptr) {
        write_slot = inf_resolve_slot_idx(args.write_cache_indices_ptr, uflags, b);
    } else {
        write_is_paged = ((uflags & kInfPagedFinal) != 0u) ||
                         ((uflags & (kInfPagedInit | kInfPagedFinal)) == 0u);
        write_slot = write_is_paged ? pool_slot : static_cast<std::int64_t>(b);
    }
    if (write_is_paged && !inf_slot_valid(write_slot, args.num_state_slots)) {
        return nullptr;
    }
    const std::int64_t contig_stride = static_cast<std::int64_t>(nvh) * 16384LL;
    const std::int64_t write_stride = write_is_paged ? args.state_slot_stride : contig_stride;
    const std::int64_t elem_off =
        write_slot * write_stride + static_cast<std::int64_t>(hv) * 16384LL;
    return inf_sptr_mut(args.state_out_ptr, elem_off << (final_bf16 ? 1 : 2));
}

__device__ __forceinline__ bool inf_decode_head_block(
    int head_block,
    int bsz,
    int nqh,
    int nvh,
    int gqa_ratio,
    int& b_out,
    int& hv_out,
    int& hq_out) {
    if (__builtin_expect(((nvh & (nvh - 1)) == 0) && ((nqh & (nqh - 1)) == 0), 1)) {
        const int nvh_shift = __builtin_ctz(static_cast<unsigned>(nvh));
        const int gqa_shift = nvh_shift - __builtin_ctz(static_cast<unsigned>(nqh));
        const int b = inf_rfl_i32(static_cast<int>(static_cast<unsigned>(head_block) >> static_cast<unsigned>(nvh_shift)));
        if (b >= bsz) return false;
        const int hv = inf_rfl_i32(head_block & (nvh - 1));
        const int hq = inf_rfl_i32(static_cast<int>(static_cast<unsigned>(hv) >> static_cast<unsigned>(gqa_shift)));
        b_out = b;
        hv_out = hv;
        hq_out = hq;
        return true;
    }
    int b = 0;
    if (__builtin_expect(nvh == 24, 1)) {
        // Exact unsigned /24 via (hb>>3) * ceil(2^33/3) >> 33 for all hb < 2^31 (0 v_rcp_iflag!).
        const std::uint32_t q8 = static_cast<std::uint32_t>(head_block) >> 3u;
        const std::uint64_t prod = static_cast<std::uint64_t>(q8) * 0xAAAAAAABull;
        b = inf_rfl_i32(static_cast<int>(prod >> 33u));
    } else {
        b = inf_rfl_i32(head_block / nvh);
    }
    if (b >= bsz) return false;
    const int hv = inf_rfl_i32(head_block - b * nvh);
    const int hq = __builtin_expect(gqa_ratio == 1, 1) ? hv : inf_rfl_i32(hv / gqa_ratio);
    b_out = b;
    hv_out = hv;
    hq_out = hq;
    return true;
}

// ============================================================================
// K-First Tile Load / Store Helpers (SGPR base + 32-bit VGPR offset, 0 flat_*)
// ============================================================================
// Values == 4: 4 V-cols/lane -> dwordx4 (16 B, 64 B/row/wave) for FP32, dwordx2 (8 B) for BF16.
template <bool UseGlc, bool UseSlc, bool ForceFp32 = false>
__device__ __forceinline__ bool inf_kf4_start_load_s(
    const void* head_s, bool is_bf16, std::uint32_t voff_elem, InfF4 (&h)[8]) {
    if (!ForceFp32 && is_bf16) {
        const std::uint32_t voff = voff_elem << 1;
        InfU2Aligned4 u[8];
        const char* sb = static_cast<const char*>(head_s);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p > 0) sb = static_cast<const char*>(inf_sptr_const(sb, 8192LL));
            if constexpr (UseGlc) {
                asm volatile(
                    "global_load_dwordx2 %0, %2, %3 offset:0 glc\n\t"
                    "global_load_dwordx2 %1, %2, %3 offset:256 glc"
                    : "=&v"(u[2 * p]), "=&v"(u[2 * p + 1])
                    : "v"(voff), "s"(sb) : "memory");
            } else if constexpr (UseSlc) {
                asm volatile(
                    "global_load_dwordx2 %0, %2, %3 offset:0 slc\n\t"
                    "global_load_dwordx2 %1, %2, %3 offset:256 slc"
                    : "=&v"(u[2 * p]), "=&v"(u[2 * p + 1])
                    : "v"(voff), "s"(sb) : "memory");
            } else {
                asm volatile(
                    "global_load_dwordx2 %0, %2, %3 offset:0\n\t"
                    "global_load_dwordx2 %1, %2, %3 offset:256"
                    : "=&v"(u[2 * p]), "=&v"(u[2 * p + 1])
                    : "v"(voff), "s"(sb) : "memory");
            }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        asm volatile(""
                     : "+v"(u[0]), "+v"(u[1]), "+v"(u[2]), "+v"(u[3]),
                       "+v"(u[4]), "+v"(u[5]), "+v"(u[6]), "+v"(u[7])
                     :: "memory");
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const InfF2 lo = inf_decode_bf16x2(u[r][0]);
            const InfF2 hi = inf_decode_bf16x2(u[r][1]);
            h[r] = InfF4{lo[0], lo[1], hi[0], hi[1]};
        }
        return false;
    }
    const std::uint32_t voff = voff_elem << 2;
    const char* sb = static_cast<const char*>(head_s);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (p > 0) sb = static_cast<const char*>(inf_sptr_const(sb, 16384LL));
        if constexpr (UseGlc) {
            asm volatile(
                "global_load_dwordx4 %0, %2, %3 offset:0 glc\n\t"
                "global_load_dwordx4 %1, %2, %3 offset:512 glc"
                : "=&v"(h[2 * p]), "=&v"(h[2 * p + 1])
                : "v"(voff), "s"(sb) : "memory");
        } else if constexpr (UseSlc) {
            asm volatile(
                "global_load_dwordx4 %0, %2, %3 offset:0 slc\n\t"
                "global_load_dwordx4 %1, %2, %3 offset:512 slc"
                : "=&v"(h[2 * p]), "=&v"(h[2 * p + 1])
                : "v"(voff), "s"(sb) : "memory");
        } else {
            asm volatile(
                "global_load_dwordx4 %0, %2, %3 offset:0\n\t"
                "global_load_dwordx4 %1, %2, %3 offset:512"
                : "=&v"(h[2 * p]), "=&v"(h[2 * p + 1])
                : "v"(voff), "s"(sb) : "memory");
        }
    }
    return true;
}

__device__ __forceinline__ void inf_wait_h8_f4(InfF4 (&h)[8]) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    asm volatile(""
                 : "+v"(h[0]), "+v"(h[1]), "+v"(h[2]), "+v"(h[3]),
                   "+v"(h[4]), "+v"(h[5]), "+v"(h[6]), "+v"(h[7])
                 :: "memory");
}

template <bool UseSlc, bool WaitAfter, bool ForceFp32 = false>
__device__ __forceinline__ void inf_kf4_store_s(
    void* head_s, bool is_bf16, std::uint32_t voff_elem, const InfF4 (&h)[8]) {
    if (!ForceFp32 && is_bf16) {
        const std::uint32_t voff = voff_elem << 1;
        char* sb = static_cast<char*>(head_s);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p > 0) sb = static_cast<char*>(inf_sptr_mut(sb, 8192LL));
            const int r0 = 2 * p;
            const int r1 = 2 * p + 1;
            const InfU2Aligned4 w0{
                inf_pack_bf16x2_rne(h[r0][0], h[r0][1]),
                inf_pack_bf16x2_rne(h[r0][2], h[r0][3])};
            const InfU2Aligned4 w1{
                inf_pack_bf16x2_rne(h[r1][0], h[r1][1]),
                inf_pack_bf16x2_rne(h[r1][2], h[r1][3])};
            if constexpr (UseSlc) {
                asm volatile(
                    "global_store_dwordx2 %0, %1, %3 offset:0 slc\n\t"
                    "global_store_dwordx2 %0, %2, %3 offset:256 slc"
                    :: "v"(voff), "v"(w0), "v"(w1), "s"(sb) : "memory");
            } else {
                asm volatile(
                    "global_store_dwordx2 %0, %1, %3 offset:0\n\t"
                    "global_store_dwordx2 %0, %2, %3 offset:256"
                    :: "v"(voff), "v"(w0), "v"(w1), "s"(sb) : "memory");
            }
        }
    } else {
        const std::uint32_t voff = voff_elem << 2;
        char* sb = static_cast<char*>(head_s);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p > 0) sb = static_cast<char*>(inf_sptr_mut(sb, 16384LL));
            const int r0 = 2 * p;
            const int r1 = 2 * p + 1;
            if constexpr (UseSlc) {
                asm volatile(
                    "global_store_dwordx4 %0, %1, %3 offset:0 slc\n\t"
                    "global_store_dwordx4 %0, %2, %3 offset:512 slc"
                    :: "v"(voff), "v"(h[r0]), "v"(h[r1]), "s"(sb) : "memory");
            } else {
                asm volatile(
                    "global_store_dwordx4 %0, %1, %3 offset:0\n\t"
                    "global_store_dwordx4 %0, %2, %3 offset:512"
                    :: "v"(voff), "v"(h[r0]), "v"(h[r1]), "s"(sb) : "memory");
            }
        }
    }
    if constexpr (WaitAfter) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }
}

// Values == 8 (BF16-native): 8 V-cols/lane -> 16 B dwordx4 = FULL 64 B L1 cache line per K-row/wave!
template <bool UseGlc, bool UseSlc>
__device__ __forceinline__ void inf_kf8_bf16_start_load_s(
    const void* head_s, std::uint32_t voff_elem, InfU4Aligned4 (&u)[8]) {
    const std::uint32_t voff = voff_elem << 1;
    const char* sb = static_cast<const char*>(head_s);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (p > 0) sb = static_cast<const char*>(inf_sptr_const(sb, 8192LL));
        if constexpr (UseGlc) {
            asm volatile(
                "global_load_dwordx4 %0, %2, %3 offset:0 glc\n\t"
                "global_load_dwordx4 %1, %2, %3 offset:256 glc"
                : "=&v"(u[2 * p]), "=&v"(u[2 * p + 1])
                : "v"(voff), "s"(sb) : "memory");
        } else if constexpr (UseSlc) {
            asm volatile(
                "global_load_dwordx4 %0, %2, %3 offset:0 slc\n\t"
                "global_load_dwordx4 %1, %2, %3 offset:256 slc"
                : "=&v"(u[2 * p]), "=&v"(u[2 * p + 1])
                : "v"(voff), "s"(sb) : "memory");
        } else {
            asm volatile(
                "global_load_dwordx4 %0, %2, %3 offset:0\n\t"
                "global_load_dwordx4 %1, %2, %3 offset:256"
                : "=&v"(u[2 * p]), "=&v"(u[2 * p + 1])
                : "v"(voff), "s"(sb) : "memory");
        }
    }
}

__device__ __forceinline__ void inf_wait_u8_u4(InfU4Aligned4 (&u)[8]) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    asm volatile(""
                 : "+v"(u[0]), "+v"(u[1]), "+v"(u[2]), "+v"(u[3]),
                   "+v"(u[4]), "+v"(u[5]), "+v"(u[6]), "+v"(u[7])
                 :: "memory");
}

template <bool UseSlc, bool WaitAfter>
__device__ __forceinline__ void inf_kf8_bf16_store_u4_s(
    void* head_s, std::uint32_t voff_elem, const InfU4Aligned4 (&u)[8]) {
    const std::uint32_t voff = voff_elem << 1;
    char* sb = static_cast<char*>(head_s);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (p > 0) sb = static_cast<char*>(inf_sptr_mut(sb, 8192LL));
        const int r0 = 2 * p;
        const int r1 = 2 * p + 1;
        if constexpr (UseSlc) {
            asm volatile(
                "global_store_dwordx4 %0, %1, %3 offset:0 slc\n\t"
                "global_store_dwordx4 %0, %2, %3 offset:256 slc"
                :: "v"(voff), "v"(u[r0]), "v"(u[r1]), "s"(sb) : "memory");
        } else {
            asm volatile(
                "global_store_dwordx4 %0, %1, %3 offset:0\n\t"
                "global_store_dwordx4 %0, %2, %3 offset:256"
                :: "v"(voff), "v"(u[r0]), "v"(u[r1]), "s"(sb) : "memory");
        }
    }
    if constexpr (WaitAfter) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }
}

template <bool UseSlc, bool WaitAfter>
__device__ __forceinline__ void inf_kf8_bf16_store_f4_s(
    void* head_s, std::uint32_t voff_elem, const InfF4 (&h_lo)[8], const InfF4 (&h_hi)[8]) {
    const std::uint32_t voff = voff_elem << 1;
    char* sb = static_cast<char*>(head_s);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (p > 0) sb = static_cast<char*>(inf_sptr_mut(sb, 8192LL));
        const int r0 = 2 * p;
        const int r1 = 2 * p + 1;
        const InfU4Aligned4 w0{
            inf_pack_bf16x2_rne(h_lo[r0][0], h_lo[r0][1]),
            inf_pack_bf16x2_rne(h_lo[r0][2], h_lo[r0][3]),
            inf_pack_bf16x2_rne(h_hi[r0][0], h_hi[r0][1]),
            inf_pack_bf16x2_rne(h_hi[r0][2], h_hi[r0][3])};
        const InfU4Aligned4 w1{
            inf_pack_bf16x2_rne(h_lo[r1][0], h_lo[r1][1]),
            inf_pack_bf16x2_rne(h_lo[r1][2], h_lo[r1][3]),
            inf_pack_bf16x2_rne(h_hi[r1][0], h_hi[r1][1]),
            inf_pack_bf16x2_rne(h_hi[r1][2], h_hi[r1][3])};
        if constexpr (UseSlc) {
            asm volatile(
                "global_store_dwordx4 %0, %1, %3 offset:0 slc\n\t"
                "global_store_dwordx4 %0, %2, %3 offset:256 slc"
                :: "v"(voff), "v"(w0), "v"(w1), "s"(sb) : "memory");
        } else {
            asm volatile(
                "global_store_dwordx4 %0, %1, %3 offset:0\n\t"
                "global_store_dwordx4 %0, %2, %3 offset:256"
                :: "v"(voff), "v"(w0), "v"(w1), "s"(sb) : "memory");
        }
    }
    if constexpr (WaitAfter) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }
}

// ============================================================================
// K-First Step Input Loader & Overlapped Prep (L2-hot loads -> async H -> VALU/bpermute)
// ============================================================================
struct KdaKfStepRaw {
    std::uint32_t qw;
    std::uint32_t kw;
    std::uint32_t beta_bits;
    InfF2 g2;
    std::uint32_t v_x1;
    InfU2Aligned4 v_x2;
};

template <bool FuseGate, int VLoadMode = 0>
__device__ __forceinline__ void inf_kf_load_step_raw(
    const char* q_row_s,
    const char* k_row_s,
    const char* g_row_s,
    const char* b_s,
    int lane,
    std::uint32_t uflags,
    KdaKfStepRaw& raw,
    const char* v_row_s = nullptr,
    std::uint32_t voff_v = 0u) {
#pragma clang fp contract(off)
    const std::uint32_t voff_qk = static_cast<std::uint32_t>(lane) << 2;
    const std::uint32_t voff_g  = static_cast<std::uint32_t>(lane) << 3;

    std::uint32_t qw = 0u, kw = 0u;
    asm volatile("global_load_dword %0, %1, %2 offset:0"
                 : "=&v"(qw) : "v"(voff_qk), "s"(q_row_s) : "memory");
    asm volatile("global_load_dword %0, %1, %2 offset:0"
                 : "=&v"(kw) : "v"(voff_qk), "s"(k_row_s) : "memory");

    InfF2 g2{0.0f, 0.0f};
    std::uint32_t gw_bf16 = 0u;
    const bool g_bf16 = FuseGate && ((uflags & kInfRawGateBf16) != 0u);
    if (g_bf16) {
        asm volatile("global_load_dword %0, %1, %2 offset:0"
                     : "=&v"(gw_bf16) : "v"(voff_qk), "s"(g_row_s) : "memory");
    } else {
        asm volatile("global_load_dwordx2 %0, %1, %2 offset:0"
                     : "=&v"(g2) : "v"(voff_g), "s"(g_row_s) : "memory");
    }

    std::uint32_t beta_bits = 0u;
    if ((uflags & kInfBetaFp32) != 0u) {
        beta_bits = *inf_sqc_ptr<InfSqcU32*>(b_s, 0LL);
    } else {
        beta_bits = inf_sqc_load_u16(b_s, 0LL);
    }

    std::uint32_t v_x1 = 0u;
    InfU2Aligned4 v_x2{0u, 0u};
    if constexpr (VLoadMode == 1) {
        asm volatile("global_load_dword %0, %1, %2 offset:0"
                     : "=&v"(v_x1) : "v"(voff_v), "s"(v_row_s) : "memory");
    } else if constexpr (VLoadMode == 2) {
        asm volatile("global_load_dwordx2 %0, %1, %2 offset:0"
                     : "=&v"(v_x2) : "v"(voff_v), "s"(v_row_s) : "memory");
    }

    // Drain tiny L2-hot Q/K/G/V loads (and any prior inter_state stores in verify) before async H!
    // Emit s_waitcnt vmcnt(0) BEFORE any tied "+v" operands so LLVM cannot insert v_mov before the wait!
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (VLoadMode == 1) {
        asm volatile(""
                     : "+v"(qw), "+v"(kw), "+v"(g2), "+v"(gw_bf16), "+v"(v_x1)
                     :: "memory");
    } else if constexpr (VLoadMode == 2) {
        asm volatile(""
                     : "+v"(qw), "+v"(kw), "+v"(g2), "+v"(gw_bf16), "+v"(v_x2)
                     :: "memory");
    } else {
        asm volatile(""
                     : "+v"(qw), "+v"(kw), "+v"(g2), "+v"(gw_bf16)
                     :: "memory");
    }
    if (g_bf16) {
        g2 = inf_decode_bf16x2(gw_bf16);
    }
    raw.qw = qw;
    raw.kw = kw;
    raw.beta_bits = beta_bits;
    raw.g2 = g2;
    raw.v_x1 = v_x1;
    raw.v_x2 = v_x2;
}

template <bool FuseGate>
__device__ __forceinline__ void inf_kf_load_head_gate_const(
    const KdaInferArgs& args,
    int hv,
    int lane,
    std::uint32_t uflags,
    float& neg_exp_a_out,
    InfF2& dt2_out) {
#pragma clang fp contract(off)
    neg_exp_a_out = 0.0f;
    dt2_out = InfF2{0.0f, 0.0f};
    if constexpr (FuseGate) {
        constexpr float kLog2E_ = 1.4426950408889634f;
        const void* alog_s = inf_sptr_const(args.a_log_ptr, static_cast<std::int64_t>(hv) * 4LL);
        const float a_log = fminf(__uint_as_float(inf_gload_u32_s(alog_s)), 88.0f);
        neg_exp_a_out = -inf_exp2f(a_log * kLog2E_);
        if (args.dt_bias_ptr != nullptr) {
            if ((uflags & kInfDtBiasBf16) != 0u) {
                const void* dt_s = inf_sptr_const(args.dt_bias_ptr, static_cast<std::int64_t>(hv) * 256LL);
                const std::uint32_t voff_d = static_cast<std::uint32_t>(lane) << 2;
                std::uint32_t dw = 0u;
                asm volatile("global_load_dword %0, %1, %2 offset:0\n\ts_waitcnt vmcnt(0)"
                             : "=&v"(dw) : "v"(voff_d), "s"(dt_s) : "memory");
                dt2_out = inf_decode_bf16x2(dw);
            } else {
                const void* dt_s = inf_sptr_const(args.dt_bias_ptr, static_cast<std::int64_t>(hv) * 512LL);
                const std::uint32_t voff_d = static_cast<std::uint32_t>(lane) << 3;
                InfF2 d2{0.0f, 0.0f};
                asm volatile("global_load_dwordx2 %0, %1, %2 offset:0\n\ts_waitcnt vmcnt(0)"
                             : "=&v"(d2) : "v"(voff_d), "s"(dt_s) : "memory");
                dt2_out = d2;
            }
        }
    }
}

template <bool FuseGate>
__device__ __forceinline__ void inf_kf_finish_step_inputs(
    const KdaKfStepRaw& raw,
    float neg_exp_a,
    InfF2 dt2,
    int klane,
    std::uint32_t uflags,
    const KdaStepScalars& sc,
    float (&q_k)[8],
    float (&k_k)[8],
    float (&a_k)[8],
    float& beta_out) {
#pragma clang fp contract(off)
    constexpr float kLog2E_ = 1.4426950408889634f;
    InfF2 q2 = inf_decode_bf16x2(raw.qw);
    InfF2 k2 = inf_decode_bf16x2(raw.kw);
    InfF2 g2 = raw.g2;

    const float u_scale = sc.scale;
    if ((uflags & kInfUseL2Norm) != 0u) {
        const float u_eps = sc.l2norm_eps;
        const float q_ss = inf_wave64_sum(q2[0] * q2[0] + q2[1] * q2[1]);
        const float k_ss = inf_wave64_sum(k2[0] * k2[0] + k2[1] * k2[1]);
        const float q_rstd = inf_rsqrt_exact(q_ss + u_eps) * u_scale;
        const float k_rstd = inf_rsqrt_exact(k_ss + u_eps);
        q2 = inf_pk_mul_f32(q2, InfF2{q_rstd, q_rstd});
        k2 = inf_pk_mul_f32(k2, InfF2{k_rstd, k_rstd});
    } else {
        q2 = inf_pk_mul_f32(q2, InfF2{u_scale, u_scale});
    }

    if constexpr (FuseGate) {
        g2[0] = neg_exp_a * inf_softplus(g2[0] + dt2[0], sc.sp_beta, sc.inv_sp_beta, sc.sp_thresh);
        g2[1] = neg_exp_a * inf_softplus(g2[1] + dt2[1], sc.sp_beta, sc.inv_sp_beta, sc.sp_thresh);
    }
    if ((uflags & kInfSafeGate) != 0u) {
        g2[0] = fmaxf(g2[0], sc.lower_bound);
        g2[1] = fmaxf(g2[1], sc.lower_bound);
    }
    const InfF2 a2{inf_exp2f(g2[0] * kLog2E_), inf_exp2f(g2[1] * kLog2E_)};

    float beta = ((uflags & kInfBetaFp32) != 0u)
                     ? __uint_as_float(raw.beta_bits)
                     : __uint_as_float(raw.beta_bits << 16);
    if ((uflags & kInfFuseBetaSigmoid) != 0u) {
        beta = inf_sigmoid(beta);
    }
    if ((uflags & kInfAllowNegEigval) != 0u) {
        beta *= 2.0f;
    }
    beta_out = inf_rfl_f32(beta);

    // 4 batched ds_bpermute waves overlapped 100% with in-flight H tile loads (max_lgkm = 6 <= 14).
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const std::uint32_t addr = static_cast<std::uint32_t>(klane + 16 * p) << 2;
        asm volatile(
            "ds_bpermute_b32 %0, %6, %7\n\t"
            "ds_bpermute_b32 %1, %6, %8\n\t"
            "ds_bpermute_b32 %2, %6, %9\n\t"
            "ds_bpermute_b32 %3, %6, %10\n\t"
            "ds_bpermute_b32 %4, %6, %11\n\t"
            "ds_bpermute_b32 %5, %6, %12\n\t"
            "s_waitcnt lgkmcnt(0)"
            : "=&v"(q_k[2 * p + 0]), "=&v"(q_k[2 * p + 1]),
              "=&v"(k_k[2 * p + 0]), "=&v"(k_k[2 * p + 1]),
              "=&v"(a_k[2 * p + 0]), "=&v"(a_k[2 * p + 1])
            : "v"(addr),
              "v"(q2[0]), "v"(q2[1]),
              "v"(k2[0]), "v"(k2[1]),
              "v"(a2[0]), "v"(a2[1]));
    }
}

// Dual-accumulator K-first (Values=4) step compute directly on InfF4 h[8]
// (V-load overlapped across Pass-1 FMAs!).
__device__ __forceinline__ void inf_kf4_step_compute(
    InfF4 (&h)[8],
    const float (&q_k)[8],
    const float (&k_k)[8],
    const float (&a_k)[8],
    float beta,
    const char* v_row_s,
    char* o_row_s,
    int vcol,
    int klane,
    int lane) {
#pragma clang fp contract(off)
    const std::uint32_t voff_vo = static_cast<std::uint32_t>(vcol) << 1;
    InfU2Aligned4 vw{0u, 0u};
    asm volatile("global_load_dwordx2 %0, %1, %2 offset:0"
                 : "=&v"(vw) : "v"(voff_vo), "s"(v_row_s) : "memory");

    InfF2 old_lo0{0.0f, 0.0f}, old_lo1{0.0f, 0.0f};
    InfF2 old_hi0{0.0f, 0.0f}, old_hi1{0.0f, 0.0f};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r0 = 2 * p;
        const int r1 = 2 * p + 1;
        const InfF2 a0{a_k[r0], a_k[r0]};
        const InfF2 a1{a_k[r1], a_k[r1]};
        const InfF2 k0{k_k[r0], k_k[r0]};
        const InfF2 k1{k_k[r1], k_k[r1]};
        const InfF2 h0_lo = inf_pk_mul_f32(InfF2{h[r0][0], h[r0][1]}, a0);
        const InfF2 h0_hi = inf_pk_mul_f32(InfF2{h[r0][2], h[r0][3]}, a0);
        const InfF2 h1_lo = inf_pk_mul_f32(InfF2{h[r1][0], h[r1][1]}, a1);
        const InfF2 h1_hi = inf_pk_mul_f32(InfF2{h[r1][2], h[r1][3]}, a1);
        old_lo0 = inf_pk_fma_f32(h0_lo, k0, old_lo0);
        old_hi0 = inf_pk_fma_f32(h0_hi, k0, old_hi0);
        old_lo1 = inf_pk_fma_f32(h1_lo, k1, old_lo1);
        old_hi1 = inf_pk_fma_f32(h1_hi, k1, old_hi1);
        h[r0] = InfF4{h0_lo[0], h0_lo[1], h0_hi[0], h0_hi[1]};
        h[r1] = InfF4{h1_lo[0], h1_lo[1], h1_hi[0], h1_hi[1]};
    }
    InfF2 old_lo = inf_pk_add_f32(old_lo0, old_lo1);
    InfF2 old_hi = inf_pk_add_f32(old_hi0, old_hi1);
    inf_k16_sum_f4(old_lo, old_hi, lane);

    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" : "+v"(vw) :: "memory");
    const InfF2 v_lo = inf_decode_bf16x2(vw[0]);
    const InfF2 v_hi = inf_decode_bf16x2(vw[1]);
    const InfF2 delta_lo{beta * (v_lo[0] - old_lo[0]), beta * (v_lo[1] - old_lo[1])};
    const InfF2 delta_hi{beta * (v_hi[0] - old_hi[0]), beta * (v_hi[1] - old_hi[1])};

    InfF2 out_lo0{0.0f, 0.0f}, out_lo1{0.0f, 0.0f};
    InfF2 out_hi0{0.0f, 0.0f}, out_hi1{0.0f, 0.0f};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r0 = 2 * p;
        const int r1 = 2 * p + 1;
        const InfF2 k0{k_k[r0], k_k[r0]};
        const InfF2 k1{k_k[r1], k_k[r1]};
        const InfF2 q0{q_k[r0], q_k[r0]};
        const InfF2 q1{q_k[r1], q_k[r1]};
        const InfF2 h0_lo = inf_pk_fma_f32(k0, delta_lo, InfF2{h[r0][0], h[r0][1]});
        const InfF2 h0_hi = inf_pk_fma_f32(k0, delta_hi, InfF2{h[r0][2], h[r0][3]});
        const InfF2 h1_lo = inf_pk_fma_f32(k1, delta_lo, InfF2{h[r1][0], h[r1][1]});
        const InfF2 h1_hi = inf_pk_fma_f32(k1, delta_hi, InfF2{h[r1][2], h[r1][3]});
        out_lo0 = inf_pk_fma_f32(h0_lo, q0, out_lo0);
        out_hi0 = inf_pk_fma_f32(h0_hi, q0, out_hi0);
        out_lo1 = inf_pk_fma_f32(h1_lo, q1, out_lo1);
        out_hi1 = inf_pk_fma_f32(h1_hi, q1, out_hi1);
        h[r0] = InfF4{h0_lo[0], h0_lo[1], h0_hi[0], h0_hi[1]};
        h[r1] = InfF4{h1_lo[0], h1_lo[1], h1_hi[0], h1_hi[1]};
    }
    InfF2 out_lo = inf_pk_add_f32(out_lo0, out_lo1);
    InfF2 out_hi = inf_pk_add_f32(out_hi0, out_hi1);
    inf_k16_sum_f4(out_lo, out_hi, lane);

    if (klane == 0) {
        const InfU2Aligned4 ow{
            inf_pack_bf16x2_rne(out_lo[0], out_lo[1]),
            inf_pack_bf16x2_rne(out_hi[0], out_hi[1])};
        asm volatile("global_store_dwordx2 %0, %1, %2 offset:0"
                     :: "v"(voff_vo), "v"(ow), "s"(o_row_s) : "memory");
    }
}

// ============================================================================
// V-First Helpers (Quarter-wave: 16 K-lanes x 8 K-cols = 256 B/row, 0 ds_bpermute!)
// ============================================================================
struct KdaVfStepRaw {
    InfU4Aligned4 qw;
    InfU4Aligned4 kw;
    std::uint32_t beta_bits;
    InfF2 g_v[4];
};

template <bool FuseGate>
__device__ __forceinline__ void inf_vf_load_head_gate_const(
    const KdaInferArgs& args,
    int hv,
    int lane16,
    std::uint32_t uflags,
    float& neg_exp_a_out,
    InfF2 (&dt_v)[4]) {
#pragma clang fp contract(off)
    neg_exp_a_out = 0.0f;
#pragma unroll
    for (int m = 0; m < 4; ++m) dt_v[m] = InfF2{0.0f, 0.0f};
    if constexpr (FuseGate) {
        constexpr float kLog2E_ = 1.4426950408889634f;
        const void* alog_s = inf_sptr_const(args.a_log_ptr, static_cast<std::int64_t>(hv) * 4LL);
        const float a_log = fminf(__uint_as_float(inf_gload_u32_s(alog_s)), 88.0f);
        neg_exp_a_out = -inf_exp2f(a_log * kLog2E_);
        if (args.dt_bias_ptr != nullptr) {
            if ((uflags & kInfDtBiasBf16) != 0u) {
                const void* dt_s = inf_sptr_const(args.dt_bias_ptr, static_cast<std::int64_t>(hv) * 256LL);
                const std::uint32_t voff = static_cast<std::uint32_t>(lane16) << 4;
                InfU4Aligned4 dw{0u, 0u, 0u, 0u};
                asm volatile("global_load_dwordx4 %0, %1, %2 offset:0\n\ts_waitcnt vmcnt(0)"
                             : "=&v"(dw) : "v"(voff), "s"(dt_s) : "memory");
#pragma unroll
                for (int m = 0; m < 4; ++m) dt_v[m] = inf_decode_bf16x2(dw[m]);
            } else {
                const void* dt_s = inf_sptr_const(args.dt_bias_ptr, static_cast<std::int64_t>(hv) * 512LL);
                const std::uint32_t voff = static_cast<std::uint32_t>(lane16) << 5;
                InfF4 d0{0.0f, 0.0f, 0.0f, 0.0f}, d1{0.0f, 0.0f, 0.0f, 0.0f};
                asm volatile(
                    "global_load_dwordx4 %0, %2, %3 offset:0\n\t"
                    "global_load_dwordx4 %1, %2, %3 offset:16\n\t"
                    "s_waitcnt vmcnt(0)"
                    : "=&v"(d0), "=&v"(d1) : "v"(voff), "s"(dt_s) : "memory");
                dt_v[0] = InfF2{d0[0], d0[1]};
                dt_v[1] = InfF2{d0[2], d0[3]};
                dt_v[2] = InfF2{d1[0], d1[1]};
                dt_v[3] = InfF2{d1[2], d1[3]};
            }
        }
    }
}

template <bool FuseGate>
__device__ __forceinline__ void inf_vf_load_step_raw(
    const char* q_row_s,
    const char* k_row_s,
    const char* g_row_s,
    const char* b_s,
    int lane16,
    std::uint32_t uflags,
    KdaVfStepRaw& raw) {
#pragma clang fp contract(off)
    const std::uint32_t voff_bf16 = static_cast<std::uint32_t>(lane16) << 4;  // 16 B/lane
    const std::uint32_t voff_fp32 = static_cast<std::uint32_t>(lane16) << 5;  // 32 B/lane

    InfU4Aligned4 qw{0u, 0u, 0u, 0u}, kw{0u, 0u, 0u, 0u};
    asm volatile("global_load_dwordx4 %0, %1, %2 offset:0"
                 : "=&v"(qw) : "v"(voff_bf16), "s"(q_row_s) : "memory");
    asm volatile("global_load_dwordx4 %0, %1, %2 offset:0"
                 : "=&v"(kw) : "v"(voff_bf16), "s"(k_row_s) : "memory");

    InfU4Aligned4 gw_bf16{};
    InfF4 g0{}, g1{};
    const bool g_is_bf16 = FuseGate && ((uflags & kInfRawGateBf16) != 0u);
    if constexpr (FuseGate) {
        asm volatile("" : "=v"(gw_bf16), "=v"(g0), "=v"(g1));
    } else {
        asm volatile("" : "=v"(g0), "=v"(g1));
    }
    if (g_is_bf16) {
        asm volatile("global_load_dwordx4 %0, %1, %2 offset:0"
                     : "=&v"(gw_bf16) : "v"(voff_bf16), "s"(g_row_s) : "memory");
    } else {
        asm volatile(
            "global_load_dwordx4 %0, %2, %3 offset:0\n\t"
            "global_load_dwordx4 %1, %2, %3 offset:16"
            : "=&v"(g0), "=&v"(g1) : "v"(voff_fp32), "s"(g_row_s) : "memory");
    }

    std::uint32_t beta_bits = 0u;
    if ((uflags & kInfBetaFp32) != 0u) {
        beta_bits = *inf_sqc_ptr<InfSqcU32*>(b_s, 0LL);
    } else {
        beta_bits = inf_sqc_load_u16(b_s, 0LL);
    }

    // Emit s_waitcnt vmcnt(0) BEFORE any tied "+v" anchors so LLVM cannot insert v_mov before the wait!
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" : "+v"(qw), "+v"(kw) :: "memory");
    raw.qw = qw;
    raw.kw = kw;
    raw.beta_bits = beta_bits;
    if (g_is_bf16) {
        asm volatile("" : "+v"(gw_bf16) :: "memory");
#pragma unroll
        for (int m = 0; m < 4; ++m) raw.g_v[m] = inf_decode_bf16x2(gw_bf16[m]);
    } else {
        asm volatile("" : "+v"(g0), "+v"(g1) :: "memory");
        raw.g_v[0] = InfF2{g0[0], g0[1]};
        raw.g_v[1] = InfF2{g0[2], g0[3]};
        raw.g_v[2] = InfF2{g1[0], g1[1]};
        raw.g_v[3] = InfF2{g1[2], g1[3]};
    }
}

template <bool FuseGate>
__device__ __forceinline__ void inf_vf_finish_step_inputs(
    const KdaVfStepRaw& raw,
    float neg_exp_a,
    const InfF2 (&dt_v)[4],
    std::uint32_t uflags,
    const KdaStepScalars& sc,
    InfF2 (&q_v)[4],
    InfF2 (&k_v)[4],
    InfF2 (&a_v)[4],
    float& beta_out) {
#pragma clang fp contract(off)
    constexpr float kLog2E_ = 1.4426950408889634f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        q_v[m] = inf_decode_bf16x2(raw.qw[m]);
        k_v[m] = inf_decode_bf16x2(raw.kw[m]);
    }
    const float u_scale = sc.scale;
    if ((uflags & kInfUseL2Norm) != 0u) {
        InfF2 qa = inf_pk_mul_f32(q_v[0], q_v[0]);
        InfF2 ka = inf_pk_mul_f32(k_v[0], k_v[0]);
#pragma unroll
        for (int m = 1; m < 4; ++m) {
            qa = inf_pk_fma_f32(q_v[m], q_v[m], qa);
            ka = inf_pk_fma_f32(k_v[m], k_v[m], ka);
        }
        float ss[2] = {qa[0] + qa[1], ka[0] + ka[1]};
        inf_sum16_dpp_batch<2>(ss);
        const float q_sum = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(ss[0]), 0));
        const float k_sum = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(ss[1]), 0));
        const float u_eps = sc.l2norm_eps;
        const float q_rstd = inf_rsqrt_exact(q_sum + u_eps) * u_scale;
        const float k_rstd = inf_rsqrt_exact(k_sum + u_eps);
        const InfF2 qr2{q_rstd, q_rstd};
        const InfF2 kr2{k_rstd, k_rstd};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            q_v[m] = inf_pk_mul_f32(q_v[m], qr2);
            k_v[m] = inf_pk_mul_f32(k_v[m], kr2);
        }
    } else {
        const InfF2 sc2{u_scale, u_scale};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            q_v[m] = inf_pk_mul_f32(q_v[m], sc2);
        }
    }

    InfF2 g_v[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) g_v[m] = raw.g_v[m];

    if constexpr (FuseGate) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            g_v[m][0] = neg_exp_a * inf_softplus(g_v[m][0] + dt_v[m][0], sc.sp_beta, sc.inv_sp_beta, sc.sp_thresh);
            g_v[m][1] = neg_exp_a * inf_softplus(g_v[m][1] + dt_v[m][1], sc.sp_beta, sc.inv_sp_beta, sc.sp_thresh);
        }
    }
    if ((uflags & kInfSafeGate) != 0u) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            g_v[m][0] = fmaxf(g_v[m][0], sc.lower_bound);
            g_v[m][1] = fmaxf(g_v[m][1], sc.lower_bound);
        }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        a_v[m] = InfF2{inf_exp2f(g_v[m][0] * kLog2E_), inf_exp2f(g_v[m][1] * kLog2E_)};
    }

    float beta = ((uflags & kInfBetaFp32) != 0u)
                     ? __uint_as_float(raw.beta_bits)
                     : __uint_as_float(raw.beta_bits << 16);
    if ((uflags & kInfFuseBetaSigmoid) != 0u) {
        beta = inf_sigmoid(beta);
    }
    if ((uflags & kInfAllowNegEigval) != 0u) {
        beta *= 2.0f;
    }
    beta_out = inf_rfl_f32(beta);
}

template <int kPairs>
__device__ __forceinline__ void inf_load_v_pairs_s(const char* v_row_s, std::uint32_t (&vp)[kPairs]) {
    const std::uint32_t vzero = 0u;
    if constexpr (kPairs == 2) {
        InfU2Aligned4 w{0u, 0u};
        asm volatile("global_load_dwordx2 %0, %1, %2 offset:0\n\ts_waitcnt vmcnt(0)"
                     : "=&v"(w) : "v"(vzero), "s"(v_row_s) : "memory");
        vp[0] = inf_rfl_u32(w[0]);
        vp[1] = inf_rfl_u32(w[1]);
    } else if constexpr (kPairs == 4) {
        InfU4Aligned4 w{0u, 0u, 0u, 0u};
        asm volatile("global_load_dwordx4 %0, %1, %2 offset:0\n\ts_waitcnt vmcnt(0)"
                     : "=&v"(w) : "v"(vzero), "s"(v_row_s) : "memory");
        vp[0] = inf_rfl_u32(w[0]);
        vp[1] = inf_rfl_u32(w[1]);
        vp[2] = inf_rfl_u32(w[2]);
        vp[3] = inf_rfl_u32(w[3]);
    } else if constexpr (kPairs == 8) {
        InfU4Aligned4 w0{0u, 0u, 0u, 0u}, w1{0u, 0u, 0u, 0u};
        asm volatile(
            "global_load_dwordx4 %0, %2, %3 offset:0\n\t"
            "global_load_dwordx4 %1, %2, %3 offset:16\n\t"
            "s_waitcnt vmcnt(0)"
            : "=&v"(w0), "=&v"(w1) : "v"(vzero), "s"(v_row_s) : "memory");
        vp[0] = inf_rfl_u32(w0[0]); vp[1] = inf_rfl_u32(w0[1]);
        vp[2] = inf_rfl_u32(w0[2]); vp[3] = inf_rfl_u32(w0[3]);
        vp[4] = inf_rfl_u32(w1[0]); vp[5] = inf_rfl_u32(w1[1]);
        vp[6] = inf_rfl_u32(w1[2]); vp[7] = inf_rfl_u32(w1[3]);
    }
}

template <int kPairs>
__device__ __forceinline__ void inf_store_o_pairs_s(char* o_row_s, const std::uint32_t (&op)[kPairs]) {
    const std::uint32_t vzero = 0u;
    if constexpr (kPairs == 2) {
        const InfU2Aligned4 w{op[0], op[1]};
        asm volatile("global_store_dwordx2 %0, %1, %2 offset:0"
                     :: "v"(vzero), "v"(w), "s"(o_row_s) : "memory");
    } else if constexpr (kPairs == 4) {
        const InfU4Aligned4 w{op[0], op[1], op[2], op[3]};
        asm volatile("global_store_dwordx4 %0, %1, %2 offset:0"
                     :: "v"(vzero), "v"(w), "s"(o_row_s) : "memory");
    } else if constexpr (kPairs == 8) {
        const InfU4Aligned4 w0{op[0], op[1], op[2], op[3]};
        const InfU4Aligned4 w1{op[4], op[5], op[6], op[7]};
        asm volatile(
            "global_store_dwordx4 %0, %1, %3 offset:0\n\t"
            "global_store_dwordx4 %0, %2, %3 offset:16"
            :: "v"(vzero), "v"(w0), "v"(w1), "s"(o_row_s) : "memory");
    } else if constexpr (kPairs == 16) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const InfU4Aligned4 w{op[g * 4 + 0], op[g * 4 + 1], op[g * 4 + 2], op[g * 4 + 3]};
            char* dst = static_cast<char*>(inf_sptr_mut(o_row_s, static_cast<std::int64_t>(g) * 16LL));
            asm volatile("global_store_dwordx4 %0, %1, %2 offset:0"
                         :: "v"(vzero), "v"(w), "s"(dst) : "memory");
        }
    }
}

template <int kQuads>
__device__ __forceinline__ void inf_vf_reduce_store_o(
    float (&pq_sum)[kQuads], char* o_row_s, int lane) {
#pragma clang fp contract(off)
    inf_sum16_dpp_batch<kQuads>(pq_sum);
    std::uint32_t op[kQuads * 2];
#pragma unroll
    for (int q = 0; q < kQuads; ++q) {
        const float o0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum[q]), 0));
        const float o1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum[q]), 16));
        const float o2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum[q]), 32));
        const float o3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pq_sum[q]), 48));
        op[2 * q + 0] = inf_pack_bf16x2_rne(o0, o1);
        op[2 * q + 1] = inf_pack_bf16x2_rne(o2, o3);
    }
    if (lane == 0) {
        inf_store_o_pairs_s<kQuads * 2>(o_row_s, op);
    }
}

template <int kQuads, bool UseSlc>
__device__ __forceinline__ void inf_vf_bf16_start_load_s(
    const void* row_s, std::uint32_t voff_bf16, InfU4Aligned4 (&h_raw)[kQuads]) {
    static_assert(kQuads == 1 || kQuads == 2 || kQuads == 4);
    if constexpr (UseSlc) {
        if constexpr (kQuads >= 1)
            asm volatile("global_load_dwordx4 %0, %1, %2 offset:0 slc" : "=&v"(h_raw[0]) : "v"(voff_bf16), "s"(row_s) : "memory");
        if constexpr (kQuads >= 2)
            asm volatile("global_load_dwordx4 %0, %1, %2 offset:1024 slc" : "=&v"(h_raw[1]) : "v"(voff_bf16), "s"(row_s) : "memory");
        if constexpr (kQuads >= 4) {
            asm volatile("global_load_dwordx4 %0, %1, %2 offset:2048 slc" : "=&v"(h_raw[2]) : "v"(voff_bf16), "s"(row_s) : "memory");
            asm volatile("global_load_dwordx4 %0, %1, %2 offset:3072 slc" : "=&v"(h_raw[3]) : "v"(voff_bf16), "s"(row_s) : "memory");
        }
    } else {
        if constexpr (kQuads >= 1)
            asm volatile("global_load_dwordx4 %0, %1, %2 offset:0" : "=&v"(h_raw[0]) : "v"(voff_bf16), "s"(row_s) : "memory");
        if constexpr (kQuads >= 2)
            asm volatile("global_load_dwordx4 %0, %1, %2 offset:1024" : "=&v"(h_raw[1]) : "v"(voff_bf16), "s"(row_s) : "memory");
        if constexpr (kQuads >= 4) {
            asm volatile("global_load_dwordx4 %0, %1, %2 offset:2048" : "=&v"(h_raw[2]) : "v"(voff_bf16), "s"(row_s) : "memory");
            asm volatile("global_load_dwordx4 %0, %1, %2 offset:3072" : "=&v"(h_raw[3]) : "v"(voff_bf16), "s"(row_s) : "memory");
        }
    }
}

template <int kQuads>
__device__ __forceinline__ void inf_vf_bf16_wait(InfU4Aligned4 (&h_raw)[kQuads]) {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (kQuads == 1) {
        asm volatile("" : "+v"(h_raw[0]) :: "memory");
    } else if constexpr (kQuads == 2) {
        asm volatile("" : "+v"(h_raw[0]), "+v"(h_raw[1]) :: "memory");
    } else if constexpr (kQuads == 4) {
        asm volatile(""
                     : "+v"(h_raw[0]), "+v"(h_raw[1]), "+v"(h_raw[2]), "+v"(h_raw[3]) :: "memory");
    }
}

template <int ByteOff>
__device__ __forceinline__ void inf_vf_bf16_store_quad_slc_s(
    void* dst_s, std::uint32_t voff_bf16, InfU4Aligned4 val) {
    static_assert(ByteOff >= 0 && ByteOff <= 4095);
    asm volatile("global_store_dwordx4 %0, %1, %2 offset:%3 slc"
                 :: "v"(voff_bf16), "v"(val), "s"(dst_s), "n"(ByteOff) : "memory");
}

template <int kGroup>
__device__ __forceinline__ void inf_vf_bf16_group_inplace(
    InfU4Aligned4* h_grp,
    const std::uint32_t* vp,
    const InfF2 (&q_v)[4],
    const InfF2 (&k_v)[4],
    const InfF2 (&a_v)[4],
    float beta,
    float (&pq_sum)[kGroup]) {
#pragma clang fp contract(off)
    float pk_sum[kGroup];
#pragma unroll
    for (int q = 0; q < kGroup; ++q) {
        InfF2 acc{0.0f, 0.0f};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const InfF2 hm = inf_pk_mul_f32(inf_decode_bf16x2(h_grp[q][m]), a_v[m]);
            acc = inf_pk_fma_f32(hm, k_v[m], acc);
        }
        pk_sum[q] = acc[0] + acc[1];
    }
    inf_sum16_dpp_batch<kGroup>(pk_sum);

#pragma unroll
    for (int q = 0; q < kGroup; ++q) {
        const InfF2 v01 = inf_decode_bf16x2(vp[2 * q + 0]);
        const InfF2 v23 = inf_decode_bf16x2(vp[2 * q + 1]);
        const float v_lane = inf_select_quad(v01[0], v01[1], v23[0], v23[1]);
        const float delta = beta * (v_lane - pk_sum[q]);
        const InfF2 dl2{delta, delta};
        InfF2 oacc{0.0f, 0.0f};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const InfF2 hm = inf_pk_mul_f32(inf_decode_bf16x2(h_grp[q][m]), a_v[m]);
            const InfF2 hn = inf_pk_fma_f32(k_v[m], dl2, hm);
            h_grp[q][m] = inf_pack_bf16x2_rne(hn[0], hn[1]);
            oacc = inf_pk_fma_f32(hn, q_v[m], oacc);
        }
        pq_sum[q] = oacc[0] + oacc[1];
    }
}

template <int kQuads>
__device__ __forceinline__ void inf_vf_bf16_compute_store(
    InfU4Aligned4 (&h_raw)[kQuads],
    const std::uint32_t* vp,
    void* dst_s,
    std::uint32_t voff_bf16,
    const InfF2 (&q_v)[4],
    const InfF2 (&k_v)[4],
    const InfF2 (&a_v)[4],
    float beta,
    float (&pq_out)[kQuads]) {
#pragma clang fp contract(off)
    static_assert(kQuads == 1 || kQuads == 2 || kQuads == 4);
    if constexpr (kQuads == 4) {
        float pq0[2], pq1[2];
        inf_vf_bf16_group_inplace<2>(h_raw + 0, vp + 0, q_v, k_v, a_v, beta, pq0);
        if (dst_s != nullptr) {
            inf_vf_bf16_store_quad_slc_s<0>(dst_s, voff_bf16, h_raw[0]);
            inf_vf_bf16_store_quad_slc_s<1024>(dst_s, voff_bf16, h_raw[1]);
        }
        inf_vf_bf16_group_inplace<2>(h_raw + 2, vp + 4, q_v, k_v, a_v, beta, pq1);
        if (dst_s != nullptr) {
            inf_vf_bf16_store_quad_slc_s<2048>(dst_s, voff_bf16, h_raw[2]);
            inf_vf_bf16_store_quad_slc_s<3072>(dst_s, voff_bf16, h_raw[3]);
        }
        pq_out[0] = pq0[0];
        pq_out[1] = pq0[1];
        pq_out[2] = pq1[0];
        pq_out[3] = pq1[1];
    } else {
        inf_vf_bf16_group_inplace<kQuads>(h_raw, vp, q_v, k_v, a_v, beta, pq_out);
        if (dst_s != nullptr) {
            if constexpr (kQuads >= 1) inf_vf_bf16_store_quad_slc_s<0>(dst_s, voff_bf16, h_raw[0]);
            if constexpr (kQuads >= 2) inf_vf_bf16_store_quad_slc_s<1024>(dst_s, voff_bf16, h_raw[1]);
        }
    }
}

// V-first general (FP32 / BF16) 2-quad (8 V-rows/wave) tile loader & storer (for F32 decode & verify).
template <bool UseGlc, bool UseSlc>
__device__ __forceinline__ void inf_vf2_load_tile_s(
    const void* head_s, bool is_bf16, int v_base, int qwave, int lane16,
    InfF2 (&h0)[4], InfF2 (&h1)[4]) {
    if (is_bf16) {
        const void* row_s = inf_sptr_const(head_s, static_cast<std::int64_t>(v_base) * 256LL);
        const std::uint32_t voff = static_cast<std::uint32_t>(qwave * 256 + lane16 * 16);
        InfU4Aligned4 w0{0u, 0u, 0u, 0u}, w1{0u, 0u, 0u, 0u};
        if constexpr (UseGlc) {
            asm volatile(
                "global_load_dwordx4 %0, %2, %3 offset:0 glc\n\t"
                "global_load_dwordx4 %1, %2, %3 offset:1024 glc\n\t"
                "s_waitcnt vmcnt(0)"
                : "=&v"(w0), "=&v"(w1) : "v"(voff), "s"(row_s) : "memory");
        } else if constexpr (UseSlc) {
            asm volatile(
                "global_load_dwordx4 %0, %2, %3 offset:0 slc\n\t"
                "global_load_dwordx4 %1, %2, %3 offset:1024 slc\n\t"
                "s_waitcnt vmcnt(0)"
                : "=&v"(w0), "=&v"(w1) : "v"(voff), "s"(row_s) : "memory");
        } else {
            asm volatile(
                "global_load_dwordx4 %0, %2, %3 offset:0\n\t"
                "global_load_dwordx4 %1, %2, %3 offset:1024\n\t"
                "s_waitcnt vmcnt(0)"
                : "=&v"(w0), "=&v"(w1) : "v"(voff), "s"(row_s) : "memory");
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            h0[m] = inf_decode_bf16x2(w0[m]);
            h1[m] = inf_decode_bf16x2(w1[m]);
        }
    } else {
        const void* row_s = inf_sptr_const(head_s, static_cast<std::int64_t>(v_base) * 512LL);
        const std::uint32_t voff = static_cast<std::uint32_t>(qwave * 512 + lane16 * 32);
        InfF4 a0, a1, b0, b1;
        if constexpr (UseGlc) {
            asm volatile(
                "global_load_dwordx4 %0, %4, %5 offset:0 glc\n\t"
                "global_load_dwordx4 %1, %4, %5 offset:16 glc\n\t"
                "global_load_dwordx4 %2, %4, %5 offset:2048 glc\n\t"
                "global_load_dwordx4 %3, %4, %5 offset:2064 glc\n\t"
                "s_waitcnt vmcnt(0)"
                : "=&v"(a0), "=&v"(a1), "=&v"(b0), "=&v"(b1)
                : "v"(voff), "s"(row_s) : "memory");
        } else if constexpr (UseSlc) {
            asm volatile(
                "global_load_dwordx4 %0, %4, %5 offset:0 slc\n\t"
                "global_load_dwordx4 %1, %4, %5 offset:16 slc\n\t"
                "global_load_dwordx4 %2, %4, %5 offset:2048 slc\n\t"
                "global_load_dwordx4 %3, %4, %5 offset:2064 slc\n\t"
                "s_waitcnt vmcnt(0)"
                : "=&v"(a0), "=&v"(a1), "=&v"(b0), "=&v"(b1)
                : "v"(voff), "s"(row_s) : "memory");
        } else {
            asm volatile(
                "global_load_dwordx4 %0, %4, %5 offset:0\n\t"
                "global_load_dwordx4 %1, %4, %5 offset:16\n\t"
                "global_load_dwordx4 %2, %4, %5 offset:2048\n\t"
                "global_load_dwordx4 %3, %4, %5 offset:2064\n\t"
                "s_waitcnt vmcnt(0)"
                : "=&v"(a0), "=&v"(a1), "=&v"(b0), "=&v"(b1)
                : "v"(voff), "s"(row_s) : "memory");
        }
        h0[0] = InfF2{a0[0], a0[1]}; h0[1] = InfF2{a0[2], a0[3]};
        h0[2] = InfF2{a1[0], a1[1]}; h0[3] = InfF2{a1[2], a1[3]};
        h1[0] = InfF2{b0[0], b0[1]}; h1[1] = InfF2{b0[2], b0[3]};
        h1[2] = InfF2{b1[0], b1[1]}; h1[3] = InfF2{b1[2], b1[3]};
    }
}

template <bool UseSlc, bool WaitAfter>
__device__ __forceinline__ void inf_vf2_store_tile_s(
    void* head_s, bool is_bf16, int v_base, int qwave, int lane16,
    const InfF2 (&h0)[4], const InfF2 (&h1)[4]) {
    if (is_bf16) {
        void* row_s = inf_sptr_mut(head_s, static_cast<std::int64_t>(v_base) * 256LL);
        const std::uint32_t voff = static_cast<std::uint32_t>(qwave * 256 + lane16 * 16);
        const InfU4Aligned4 w0{
            inf_pack_bf16x2_rne(h0[0][0], h0[0][1]),
            inf_pack_bf16x2_rne(h0[1][0], h0[1][1]),
            inf_pack_bf16x2_rne(h0[2][0], h0[2][1]),
            inf_pack_bf16x2_rne(h0[3][0], h0[3][1])};
        const InfU4Aligned4 w1{
            inf_pack_bf16x2_rne(h1[0][0], h1[0][1]),
            inf_pack_bf16x2_rne(h1[1][0], h1[1][1]),
            inf_pack_bf16x2_rne(h1[2][0], h1[2][1]),
            inf_pack_bf16x2_rne(h1[3][0], h1[3][1])};
        if constexpr (UseSlc) {
            asm volatile(
                "global_store_dwordx4 %0, %1, %3 offset:0 slc\n\t"
                "global_store_dwordx4 %0, %2, %3 offset:1024 slc"
                :: "v"(voff), "v"(w0), "v"(w1), "s"(row_s) : "memory");
        } else {
            asm volatile(
                "global_store_dwordx4 %0, %1, %3 offset:0\n\t"
                "global_store_dwordx4 %0, %2, %3 offset:1024"
                :: "v"(voff), "v"(w0), "v"(w1), "s"(row_s) : "memory");
        }
    } else {
        void* row_s = inf_sptr_mut(head_s, static_cast<std::int64_t>(v_base) * 512LL);
        const std::uint32_t voff = static_cast<std::uint32_t>(qwave * 512 + lane16 * 32);
        const InfF4 a0{h0[0][0], h0[0][1], h0[1][0], h0[1][1]};
        const InfF4 a1{h0[2][0], h0[2][1], h0[3][0], h0[3][1]};
        const InfF4 b0{h1[0][0], h1[0][1], h1[1][0], h1[1][1]};
        const InfF4 b1{h1[2][0], h1[2][1], h1[3][0], h1[3][1]};
        if constexpr (UseSlc) {
            asm volatile(
                "global_store_dwordx4 %0, %1, %5 offset:0 slc\n\t"
                "global_store_dwordx4 %0, %2, %5 offset:16 slc\n\t"
                "global_store_dwordx4 %0, %3, %5 offset:2048 slc\n\t"
                "global_store_dwordx4 %0, %4, %5 offset:2064 slc"
                :: "v"(voff), "v"(a0), "v"(a1), "v"(b0), "v"(b1), "s"(row_s) : "memory");
        } else {
            asm volatile(
                "global_store_dwordx4 %0, %1, %5 offset:0\n\t"
                "global_store_dwordx4 %0, %2, %5 offset:16\n\t"
                "global_store_dwordx4 %0, %3, %5 offset:2048\n\t"
                "global_store_dwordx4 %0, %4, %5 offset:2064"
                :: "v"(voff), "v"(a0), "v"(a1), "v"(b0), "v"(b1), "s"(row_s) : "memory");
        }
    }
    if constexpr (WaitAfter) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }
}

__device__ __forceinline__ void inf_vf2_step_compute(
    InfF2 (&h0)[4],
    InfF2 (&h1)[4],
    const InfF2 (&q_v)[4],
    const InfF2 (&k_v)[4],
    const InfF2 (&a_v)[4],
    float beta,
    const char* v_row_s,
    char* o_row_s,
    int qwave,
    int lane) {
#pragma clang fp contract(off)
    // Load this quarter-wave's 2 V rows via 2-byte L1-broadcast loads (0 select_quad SGPR masks!).
    const std::uint32_t voff_v = static_cast<std::uint32_t>(qwave) << 1;
    std::uint32_t vb0 = 0u, vb1 = 0u;
    asm volatile(
        "global_load_ushort %0, %2, %3 offset:0\n\t"
        "global_load_ushort %1, %2, %3 offset:8"
        : "=&v"(vb0), "=&v"(vb1) : "v"(voff_v), "s"(v_row_s) : "memory");

    InfF2 acc0{0.0f, 0.0f};
    InfF2 acc1{0.0f, 0.0f};
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        h0[m] = inf_pk_mul_f32(h0[m], a_v[m]);
        h1[m] = inf_pk_mul_f32(h1[m], a_v[m]);
        acc0 = inf_pk_fma_f32(h0[m], k_v[m], acc0);
        acc1 = inf_pk_fma_f32(h1[m], k_v[m], acc1);
    }
    float pk[2] = {acc0[0] + acc0[1], acc1[0] + acc1[1]};
    inf_sum16_dpp_batch<2>(pk);

    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" : "+v"(vb0), "+v"(vb1) :: "memory");
    const float v0 = __uint_as_float(vb0 << 16);
    const float v1 = __uint_as_float(vb1 << 16);

    const float d0 = beta * (v0 - pk[0]);
    const float d1 = beta * (v1 - pk[1]);
    const InfF2 d0_2{d0, d0};
    const InfF2 d1_2{d1, d1};

    InfF2 oacc0{0.0f, 0.0f};
    InfF2 oacc1{0.0f, 0.0f};
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        h0[m] = inf_pk_fma_f32(k_v[m], d0_2, h0[m]);
        h1[m] = inf_pk_fma_f32(k_v[m], d1_2, h1[m]);
        oacc0 = inf_pk_fma_f32(h0[m], q_v[m], oacc0);
        oacc1 = inf_pk_fma_f32(h1[m], q_v[m], oacc1);
    }
    float pq[2] = {oacc0[0] + oacc0[1], oacc1[0] + oacc1[1]};
    inf_vf_reduce_store_o<2>(pq, o_row_s, lane);
}

// ============================================================================
// High-BW Pure-FP32 Unified 64-Lane Startup, Half-Wave V-First & Wide-Row K-First Helpers
// ============================================================================
struct Kda64StartupOut {
    std::int64_t pool_slot;
    std::int64_t read_slot;
    void* state_out_head_s;
    bool slot_valid;
    bool has_init;
    bool read_is_paged;
    float neg_exp_a;
    InfF2 dt2;
    KdaKfStepRaw step0;
};

// Collapse startup metadata + step-0 inputs into ONE parallel SQC+VMEM batch + 1 s_waitcnt vmcnt(0)!
// Uniform read-only tables (cache_indices, write_cache_indices, a_log, beta) go through SQC
// (Scalar L1 Cache, 0 TCP/vL1D contention, 0 readfirstlane!).
// When DeferWriteAndExpA is true (Decode), defers a_log + write_cache_indices SQC loads, -exp(a_log),
// and write-slot 64b mul until AFTER streaming glc+slc H loads are issued -> hides 100% under RTT!
template <bool FuseGate, int VLoadMode = 0, bool DeferWriteAndExpA = false>
__device__ __forceinline__ void inf_64_load_startup_and_step0(
    const KdaInferArgs& args,
    int b,
    int hv,
    int nvh,
    int lane,
    std::uint32_t uflags,
    const char* q_row_s,
    const char* k_row_s,
    const char* g_row_s,
    const char* b_s,
    Kda64StartupOut& out,
    const char* v_row_s = nullptr,
    std::uint32_t voff_v = 0u) {
#pragma clang fp contract(off)
    const std::uint32_t vzero   = 0u;
    const std::uint32_t voff_qk = static_cast<std::uint32_t>(lane) << 2;
    const std::uint32_t voff_g  = static_cast<std::uint32_t>(lane) << 3;
    const bool idx_i32 = (uflags & kInfIdxI32) != 0u;

    // 1. Uniform SQC loads (Scalar L1 Cache — runs in parallel with VMEM below!)
    const std::int64_t pool_slot = (args.cache_indices_ptr != nullptr)
        ? inf_sqc_load_slot_idx(args.cache_indices_ptr, idx_i32, b)
        : static_cast<std::int64_t>(b);

    const bool want_write = ((uflags & kInfCommitFinal) != 0u) && (args.state_out_ptr != nullptr);
    std::int64_t write_slot_pre = pool_slot;
    if constexpr (!DeferWriteAndExpA) {
        if (want_write && args.write_cache_indices_ptr != nullptr) {
            write_slot_pre = inf_sqc_load_slot_idx(args.write_cache_indices_ptr, idx_i32, b);
        }
    }

    float a_log_pre = 0.0f;
    if constexpr (FuseGate && !DeferWriteAndExpA) {
        a_log_pre = *inf_sqc_ptr<InfSqcF32*>(args.a_log_ptr, static_cast<std::int64_t>(hv) * 4LL);
    }

    const std::uint32_t beta_bits = ((uflags & kInfBetaFp32) != 0u)
        ? *inf_sqc_ptr<InfSqcU32*>(b_s, 0LL)
        : inf_sqc_load_u16(b_s, 0LL);

    // 2. Optional has_initial_state (VMEM ubyte — skipped on nullptr fast path)
    std::uint32_t hinit_u8 = 1u;
    if (args.state_in_ptr != nullptr && args.has_initial_state_ptr != nullptr) {
        const void* p = inf_sptr_const(args.has_initial_state_ptr, static_cast<std::int64_t>(b));
        asm volatile("global_load_ubyte %0, %1, %2 offset:0"
                     : "=&v"(hinit_u8) : "v"(vzero), "s"(p) : "memory");
    }

    // 3. Per-lane dt_bias (VMEM)
    std::uint32_t dt_bf16 = 0u;
    InfF2 dt_f32{0.0f, 0.0f};
    const bool dt_is_bf16 = FuseGate && ((uflags & kInfDtBiasBf16) != 0u);
    if constexpr (FuseGate) {
        if (args.dt_bias_ptr != nullptr) {
            if (dt_is_bf16) {
                const void* dt_s = inf_sptr_const(args.dt_bias_ptr, static_cast<std::int64_t>(hv) * 256LL);
                asm volatile("global_load_dword %0, %1, %2 offset:0"
                             : "=&v"(dt_bf16) : "v"(voff_qk), "s"(dt_s) : "memory");
            } else {
                const void* dt_s = inf_sptr_const(args.dt_bias_ptr, static_cast<std::int64_t>(hv) * 512LL);
                asm volatile("global_load_dwordx2 %0, %1, %2 offset:0"
                             : "=&v"(dt_f32) : "v"(voff_g), "s"(dt_s) : "memory");
            }
        }
    }

    // 4. Step-0 Q, K, G, V (64-lane VMEM: 2 K-elements/lane!)
    std::uint32_t qw = 0u, kw = 0u;
    asm volatile("global_load_dword %0, %1, %2 offset:0"
                 : "=&v"(qw) : "v"(voff_qk), "s"(q_row_s) : "memory");
    asm volatile("global_load_dword %0, %1, %2 offset:0"
                 : "=&v"(kw) : "v"(voff_qk), "s"(k_row_s) : "memory");
    InfF2 g2{0.0f, 0.0f};
    std::uint32_t gw_bf16 = 0u;
    const bool g_bf16 = FuseGate && ((uflags & kInfRawGateBf16) != 0u);
    if (g_bf16) {
        asm volatile("global_load_dword %0, %1, %2 offset:0"
                     : "=&v"(gw_bf16) : "v"(voff_qk), "s"(g_row_s) : "memory");
    } else {
        asm volatile("global_load_dwordx2 %0, %1, %2 offset:0"
                     : "=&v"(g2) : "v"(voff_g), "s"(g_row_s) : "memory");
    }

    std::uint32_t v_x1 = 0u;
    InfU2Aligned4 v_x2{0u, 0u};
    if constexpr (VLoadMode == 1) {
        asm volatile("global_load_dword %0, %1, %2 offset:0"
                     : "=&v"(v_x1) : "v"(voff_v), "s"(v_row_s) : "memory");
    } else if constexpr (VLoadMode == 2) {
        asm volatile("global_load_dwordx2 %0, %1, %2 offset:0"
                     : "=&v"(v_x2) : "v"(voff_v), "s"(v_row_s) : "memory");
    }

    // ONE single vmcnt(0) wait for ALL startup VMEM loads (SQC waits tracked automatically by LLVM)!
    // Separate the wait from tied "+v" anchors so LLVM can never hoist a v_mov copy above s_waitcnt!
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    asm volatile(""
                 : "+v"(hinit_u8), "+v"(dt_bf16), "+v"(dt_f32),
                   "+v"(qw), "+v"(kw), "+v"(g2), "+v"(gw_bf16)
                 :: "memory");
    if constexpr (VLoadMode == 1) {
        asm volatile("" : "+v"(v_x1) :: "memory");
    } else if constexpr (VLoadMode == 2) {
        asm volatile("" : "+v"(v_x2) :: "memory");
    }

    out.pool_slot = pool_slot;
    out.slot_valid = inf_slot_valid(pool_slot, args.num_state_slots);
    const bool paged_init = ((uflags & kInfPagedInit) != 0u) ||
                            ((uflags & (kInfPagedInit | kInfPagedFinal)) == 0u);
    out.read_is_paged = paged_init;
    out.read_slot = out.slot_valid ? (paged_init ? pool_slot : static_cast<std::int64_t>(b)) : -1LL;
    out.has_init = out.slot_valid && (args.state_in_ptr != nullptr) &&
                   (args.has_initial_state_ptr == nullptr || inf_rfl_u32(hinit_u8) != 0u);

    out.state_out_head_s = nullptr;
    out.neg_exp_a = 0.0f;
    if constexpr (!DeferWriteAndExpA) {
        if (out.slot_valid && want_write) {
            bool write_is_paged = true;
            std::int64_t write_slot = write_slot_pre;
            if (args.write_cache_indices_ptr == nullptr) {
                write_is_paged = ((uflags & kInfPagedFinal) != 0u) ||
                                 ((uflags & (kInfPagedInit | kInfPagedFinal)) == 0u);
                write_slot = write_is_paged ? pool_slot : static_cast<std::int64_t>(b);
            }
            if (!write_is_paged || inf_slot_valid(write_slot, args.num_state_slots)) {
                const std::int64_t contig_stride = static_cast<std::int64_t>(nvh) * 16384LL;
                const std::int64_t write_stride = write_is_paged ? args.state_slot_stride : contig_stride;
                const std::int64_t elem_off =
                    write_slot * write_stride + static_cast<std::int64_t>(hv) * 16384LL;
                out.state_out_head_s = inf_sptr_mut(args.state_out_ptr, elem_off << 2);
            }
        }
        if constexpr (FuseGate) {
            constexpr float kLog2E_ = 1.4426950408889634f;
            out.neg_exp_a = -inf_exp2f(fminf(a_log_pre, 88.0f) * kLog2E_);
        }
    }

    if constexpr (FuseGate) {
        if (args.dt_bias_ptr != nullptr) {
            out.dt2 = dt_is_bf16 ? inf_decode_bf16x2(dt_bf16) : dt_f32;
        } else {
            out.dt2 = InfF2{0.0f, 0.0f};
        }
    } else {
        out.dt2 = InfF2{0.0f, 0.0f};
    }

    if (g_bf16) g2 = inf_decode_bf16x2(gw_bf16);
    out.step0.qw = qw;
    out.step0.kw = kw;
    out.step0.beta_bits = beta_bits;
    out.step0.g2 = g2;
    out.step0.v_x1 = v_x1;
    out.step0.v_x2 = v_x2;
}

template <bool FuseGate>
__device__ __forceinline__ void inf_64_finish_deferred_meta(
    const KdaInferArgs& args,
    int b,
    int hv,
    int nvh,
    std::uint32_t uflags,
    Kda64StartupOut& st) {
#pragma clang fp contract(off)
    if constexpr (FuseGate) {
        constexpr float kLog2E_ = 1.4426950408889634f;
        const float a_log = *inf_sqc_ptr<InfSqcF32*>(args.a_log_ptr, static_cast<std::int64_t>(hv) * 4LL);
        st.neg_exp_a = -inf_exp2f(fminf(a_log, 88.0f) * kLog2E_);
    }
    const bool want_write = ((uflags & kInfCommitFinal) != 0u) && (args.state_out_ptr != nullptr);
    void* state_out_head_s = nullptr;
    if (want_write) {
        const bool idx_i32 = (uflags & kInfIdxI32) != 0u;
        bool write_is_paged = true;
        std::int64_t write_slot = st.pool_slot;
        if (args.write_cache_indices_ptr != nullptr) {
            write_slot = inf_sqc_load_slot_idx(args.write_cache_indices_ptr, idx_i32, b);
        } else {
            write_is_paged = ((uflags & kInfPagedFinal) != 0u) ||
                             ((uflags & (kInfPagedInit | kInfPagedFinal)) == 0u);
            write_slot = write_is_paged ? st.pool_slot : static_cast<std::int64_t>(b);
        }
        if (!write_is_paged || inf_slot_valid(write_slot, args.num_state_slots)) {
            const std::int64_t contig_stride = static_cast<std::int64_t>(nvh) * 16384LL;
            const std::int64_t write_stride = write_is_paged ? args.state_slot_stride : contig_stride;
            const std::int64_t elem_off =
                write_slot * write_stride + static_cast<std::int64_t>(hv) * 16384LL;
            state_out_head_s = inf_sptr_mut(args.state_out_ptr, elem_off << 2);
        }
    }
    st.state_out_head_s = state_out_head_s;
}

// Unified 64-lane Q/K/G/beta compute (only 2 K-elements/lane = 6 transcendentals/wave,
// interleaved 2-way DPP L2Norm with 0 forwarding bubbles!).
template <bool FuseGate>
__device__ __forceinline__ void inf_64_compute_qka(
    const KdaKfStepRaw& raw,
    float neg_exp_a,
    InfF2 dt2,
    std::uint32_t uflags,
    const KdaStepScalars& sc,
    InfF2& q2_out,
    InfF2& k2_out,
    InfF2& a2_out,
    float& beta_out) {
#pragma clang fp contract(off)
    constexpr float kLog2E_ = 1.4426950408889634f;
    InfF2 q2 = inf_decode_bf16x2(raw.qw);
    InfF2 k2 = inf_decode_bf16x2(raw.kw);
    InfF2 g2 = raw.g2;

    const float u_scale = sc.scale;
    if ((uflags & kInfUseL2Norm) != 0u) {
        const float u_eps = sc.l2norm_eps;
        const InfF2 qsq = inf_pk_mul_f32(q2, q2);
        const InfF2 ksq = inf_pk_mul_f32(k2, k2);
        float ss[2] = {qsq[0] + qsq[1], ksq[0] + ksq[1]};
        inf_sum16_dpp_batch<2>(ss);
        const float q_ss =
            (__int_as_float(__builtin_amdgcn_readlane(__float_as_int(ss[0]), 0)) +
             __int_as_float(__builtin_amdgcn_readlane(__float_as_int(ss[0]), 16))) +
            (__int_as_float(__builtin_amdgcn_readlane(__float_as_int(ss[0]), 32)) +
             __int_as_float(__builtin_amdgcn_readlane(__float_as_int(ss[0]), 48)));
        const float k_ss =
            (__int_as_float(__builtin_amdgcn_readlane(__float_as_int(ss[1]), 0)) +
             __int_as_float(__builtin_amdgcn_readlane(__float_as_int(ss[1]), 16))) +
            (__int_as_float(__builtin_amdgcn_readlane(__float_as_int(ss[1]), 32)) +
             __int_as_float(__builtin_amdgcn_readlane(__float_as_int(ss[1]), 48)));
        const float q_rstd = inf_rsqrt_exact(q_ss + u_eps) * u_scale;
        const float k_rstd = inf_rsqrt_exact(k_ss + u_eps);
        q2 = inf_pk_mul_f32(q2, InfF2{q_rstd, q_rstd});
        k2 = inf_pk_mul_f32(k2, InfF2{k_rstd, k_rstd});
    } else {
        q2 = inf_pk_mul_f32(q2, InfF2{u_scale, u_scale});
    }

    if constexpr (FuseGate) {
        g2[0] = neg_exp_a * inf_softplus(g2[0] + dt2[0], sc.sp_beta, sc.inv_sp_beta, sc.sp_thresh);
        g2[1] = neg_exp_a * inf_softplus(g2[1] + dt2[1], sc.sp_beta, sc.inv_sp_beta, sc.sp_thresh);
    }
    if ((uflags & kInfSafeGate) != 0u) {
        g2[0] = fmaxf(g2[0], sc.lower_bound);
        g2[1] = fmaxf(g2[1], sc.lower_bound);
    }
    a2_out = InfF2{inf_exp2f(g2[0] * kLog2E_), inf_exp2f(g2[1] * kLog2E_)};
    q2_out = q2;
    k2_out = k2;

    float beta = ((uflags & kInfBetaFp32) != 0u)
                     ? __uint_as_float(raw.beta_bits)
                     : __uint_as_float(raw.beta_bits << 16);
    if ((uflags & kInfFuseBetaSigmoid) != 0u) {
        beta = inf_sigmoid(beta);
    }
    if ((uflags & kInfAllowNegEigval) != 0u) {
        beta *= 2.0f;
    }
    beta_out = inf_rfl_f32(beta);
}

// Broadcast 64-lane (q2, k2, a2) -> 32-lane half-wave (4 K-elems/lane), 1 wait (max_lgkm = 12 <= 14).
__device__ __forceinline__ void inf_64_to_hw32_qka(
    InfF2 q2, InfF2 k2, InfF2 a2, int lane32,
    InfF2& q_lo, InfF2& q_hi,
    InfF2& k_lo, InfF2& k_hi,
    InfF2& a_lo, InfF2& a_hi) {
    const std::uint32_t addr0 = static_cast<std::uint32_t>(lane32) << 3;
    const std::uint32_t addr1 = addr0 + 4u;
    float q0, q1, k0, k1, a0, a1;
    float q2v, q3v, k2v, k3v, a2v, a3v;
    asm volatile(
        "ds_bpermute_b32 %0, %12, %14\n\t"
        "ds_bpermute_b32 %1, %12, %15\n\t"
        "ds_bpermute_b32 %2, %12, %16\n\t"
        "ds_bpermute_b32 %3, %12, %17\n\t"
        "ds_bpermute_b32 %4, %12, %18\n\t"
        "ds_bpermute_b32 %5, %12, %19\n\t"
        "ds_bpermute_b32 %6, %13, %14\n\t"
        "ds_bpermute_b32 %7, %13, %15\n\t"
        "ds_bpermute_b32 %8, %13, %16\n\t"
        "ds_bpermute_b32 %9, %13, %17\n\t"
        "ds_bpermute_b32 %10, %13, %18\n\t"
        "ds_bpermute_b32 %11, %13, %19\n\t"
        "s_waitcnt lgkmcnt(0)"
        : "=&v"(q0), "=&v"(q1), "=&v"(k0), "=&v"(k1), "=&v"(a0), "=&v"(a1),
          "=&v"(q2v), "=&v"(q3v), "=&v"(k2v), "=&v"(k3v), "=&v"(a2v), "=&v"(a3v)
        : "v"(addr0), "v"(addr1),
          "v"(q2[0]), "v"(q2[1]), "v"(k2[0]), "v"(k2[1]), "v"(a2[0]), "v"(a2[1]));
    q_lo = InfF2{q0, q1}; q_hi = InfF2{q2v, q3v};
    k_lo = InfF2{k0, k1}; k_hi = InfF2{k2v, k3v};
    a_lo = InfF2{a0, a1}; a_hi = InfF2{a2v, a3v};
}

// Wait on vmcnt(0) for an InfF4 array of length kRows (<= 16 asm operands per stmt).
// Emit s_waitcnt vmcnt(0) BEFORE "+v" anchors so LLVM never emits register copies prior to wait.
template <int kRows>
__device__ __forceinline__ void inf_wait_f4_arr(InfF4 (&h)[kRows]) {
    static_assert(kRows == 2 || kRows == 4 || kRows == 8 || kRows == 16 || kRows == 32);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (kRows == 2) {
        asm volatile("" : "+v"(h[0]), "+v"(h[1]) :: "memory");
    } else if constexpr (kRows == 4) {
        asm volatile("" : "+v"(h[0]), "+v"(h[1]), "+v"(h[2]), "+v"(h[3]) :: "memory");
    } else if constexpr (kRows == 8) {
        asm volatile(""
                     : "+v"(h[0]), "+v"(h[1]), "+v"(h[2]), "+v"(h[3]),
                       "+v"(h[4]), "+v"(h[5]), "+v"(h[6]), "+v"(h[7]) :: "memory");
    } else if constexpr (kRows == 16) {
        asm volatile(""
                     : "+v"(h[0]), "+v"(h[1]), "+v"(h[2]), "+v"(h[3]),
                       "+v"(h[4]), "+v"(h[5]), "+v"(h[6]), "+v"(h[7]),
                       "+v"(h[8]), "+v"(h[9]), "+v"(h[10]), "+v"(h[11]),
                       "+v"(h[12]), "+v"(h[13]), "+v"(h[14]), "+v"(h[15]) :: "memory");
    } else if constexpr (kRows == 32) {
        asm volatile(""
                     : "+v"(h[0]), "+v"(h[1]), "+v"(h[2]), "+v"(h[3]),
                       "+v"(h[4]), "+v"(h[5]), "+v"(h[6]), "+v"(h[7]),
                       "+v"(h[8]), "+v"(h[9]), "+v"(h[10]), "+v"(h[11]),
                       "+v"(h[12]), "+v"(h[13]), "+v"(h[14]), "+v"(h[15]) :: "memory");
        asm volatile(""
                     : "+v"(h[16]), "+v"(h[17]), "+v"(h[18]), "+v"(h[19]),
                       "+v"(h[20]), "+v"(h[21]), "+v"(h[22]), "+v"(h[23]),
                       "+v"(h[24]), "+v"(h[25]), "+v"(h[26]), "+v"(h[27]),
                       "+v"(h[28]), "+v"(h[29]), "+v"(h[30]), "+v"(h[31]) :: "memory");
    }
}

template <int StartR, int CountR>
__device__ __forceinline__ void inf_wait_f4_slice(InfF4* h) {
    static_assert(CountR == 8 || CountR == 12 || CountR == 16);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (CountR == 8) {
        asm volatile(""
                     : "+v"(h[StartR + 0]), "+v"(h[StartR + 1]), "+v"(h[StartR + 2]), "+v"(h[StartR + 3]),
                       "+v"(h[StartR + 4]), "+v"(h[StartR + 5]), "+v"(h[StartR + 6]), "+v"(h[StartR + 7])
                     :: "memory");
    } else if constexpr (CountR == 12) {
        asm volatile(""
                     : "+v"(h[StartR + 0]), "+v"(h[StartR + 1]), "+v"(h[StartR + 2]), "+v"(h[StartR + 3]),
                       "+v"(h[StartR + 4]), "+v"(h[StartR + 5]), "+v"(h[StartR + 6]), "+v"(h[StartR + 7]),
                       "+v"(h[StartR + 8]), "+v"(h[StartR + 9]), "+v"(h[StartR + 10]), "+v"(h[StartR + 11])
                     :: "memory");
    } else if constexpr (CountR == 16) {
        asm volatile(""
                     : "+v"(h[StartR + 0]), "+v"(h[StartR + 1]), "+v"(h[StartR + 2]), "+v"(h[StartR + 3]),
                       "+v"(h[StartR + 4]), "+v"(h[StartR + 5]), "+v"(h[StartR + 6]), "+v"(h[StartR + 7]),
                       "+v"(h[StartR + 8]), "+v"(h[StartR + 9]), "+v"(h[StartR + 10]), "+v"(h[StartR + 11]),
                       "+v"(h[StartR + 12]), "+v"(h[StartR + 13]), "+v"(h[StartR + 14]), "+v"(h[StartR + 15])
                     :: "memory");
    }
}

// ============================================================================
// Half-Wave V-First Pure-FP32 Tile Load/Store & Compute (1024 B contiguous bursts!)
// ============================================================================
template <int kPairs, bool UseGlc, bool UseSlc>
__device__ __forceinline__ void inf_vf_hw_start_load_f32(
    const void* row_s, std::uint32_t voff_bytes, InfF4 (&h)[kPairs]) {
    static_assert(kPairs == 2 || kPairs == 4 || kPairs == 8 || kPairs == 16);
    const char* sb = static_cast<const char*>(row_s);
#pragma unroll
    for (int g = 0; g < kPairs; g += 4) {
        if (g > 0) sb = static_cast<const char*>(inf_sptr_const(sb, 4096LL));
        if constexpr (kPairs == 2) {
            if constexpr (UseGlc && UseSlc) {
                asm volatile(
                    "global_load_dwordx4 %0, %2, %3 offset:0 glc slc\n\t"
                    "global_load_dwordx4 %1, %2, %3 offset:1024 glc slc"
                    : "=&v"(h[0]), "=&v"(h[1]) : "v"(voff_bytes), "s"(sb) : "memory");
            } else if constexpr (UseGlc) {
                asm volatile(
                    "global_load_dwordx4 %0, %2, %3 offset:0 glc\n\t"
                    "global_load_dwordx4 %1, %2, %3 offset:1024 glc"
                    : "=&v"(h[0]), "=&v"(h[1]) : "v"(voff_bytes), "s"(sb) : "memory");
            } else if constexpr (UseSlc) {
                asm volatile(
                    "global_load_dwordx4 %0, %2, %3 offset:0 slc\n\t"
                    "global_load_dwordx4 %1, %2, %3 offset:1024 slc"
                    : "=&v"(h[0]), "=&v"(h[1]) : "v"(voff_bytes), "s"(sb) : "memory");
            } else {
                asm volatile(
                    "global_load_dwordx4 %0, %2, %3 offset:0\n\t"
                    "global_load_dwordx4 %1, %2, %3 offset:1024"
                    : "=&v"(h[0]), "=&v"(h[1]) : "v"(voff_bytes), "s"(sb) : "memory");
            }
        } else {
            if constexpr (UseGlc && UseSlc) {
                asm volatile(
                    "global_load_dwordx4 %0, %4, %5 offset:0 glc slc\n\t"
                    "global_load_dwordx4 %1, %4, %5 offset:1024 glc slc\n\t"
                    "global_load_dwordx4 %2, %4, %5 offset:2048 glc slc\n\t"
                    "global_load_dwordx4 %3, %4, %5 offset:3072 glc slc"
                    : "=&v"(h[g + 0]), "=&v"(h[g + 1]), "=&v"(h[g + 2]), "=&v"(h[g + 3])
                    : "v"(voff_bytes), "s"(sb) : "memory");
            } else if constexpr (UseGlc) {
                asm volatile(
                    "global_load_dwordx4 %0, %4, %5 offset:0 glc\n\t"
                    "global_load_dwordx4 %1, %4, %5 offset:1024 glc\n\t"
                    "global_load_dwordx4 %2, %4, %5 offset:2048 glc\n\t"
                    "global_load_dwordx4 %3, %4, %5 offset:3072 glc"
                    : "=&v"(h[g + 0]), "=&v"(h[g + 1]), "=&v"(h[g + 2]), "=&v"(h[g + 3])
                    : "v"(voff_bytes), "s"(sb) : "memory");
            } else if constexpr (UseSlc) {
                asm volatile(
                    "global_load_dwordx4 %0, %4, %5 offset:0 slc\n\t"
                    "global_load_dwordx4 %1, %4, %5 offset:1024 slc\n\t"
                    "global_load_dwordx4 %2, %4, %5 offset:2048 slc\n\t"
                    "global_load_dwordx4 %3, %4, %5 offset:3072 slc"
                    : "=&v"(h[g + 0]), "=&v"(h[g + 1]), "=&v"(h[g + 2]), "=&v"(h[g + 3])
                    : "v"(voff_bytes), "s"(sb) : "memory");
            } else {
                asm volatile(
                    "global_load_dwordx4 %0, %4, %5 offset:0\n\t"
                    "global_load_dwordx4 %1, %4, %5 offset:1024\n\t"
                    "global_load_dwordx4 %2, %4, %5 offset:2048\n\t"
                    "global_load_dwordx4 %3, %4, %5 offset:3072"
                    : "=&v"(h[g + 0]), "=&v"(h[g + 1]), "=&v"(h[g + 2]), "=&v"(h[g + 3])
                    : "v"(voff_bytes), "s"(sb) : "memory");
            }
        }
    }
}

template <int kPairs, bool UseSlc>
__device__ __forceinline__ void inf_vf_hw_store_f32_slice(
    void* row_s, std::uint32_t voff_bytes, const InfF4* h_ptr) {
    static_assert(kPairs == 2 || kPairs == 4 || kPairs == 8 || kPairs == 16);
    char* sb = static_cast<char*>(row_s);
#pragma unroll
    for (int g = 0; g < kPairs; g += 4) {
        if (g > 0) sb = static_cast<char*>(inf_sptr_mut(sb, 4096LL));
        if constexpr (kPairs == 2) {
            if constexpr (UseSlc) {
                asm volatile(
                    "global_store_dwordx4 %0, %1, %3 offset:0 slc\n\t"
                    "global_store_dwordx4 %0, %2, %3 offset:1024 slc"
                    :: "v"(voff_bytes), "v"(h_ptr[0]), "v"(h_ptr[1]), "s"(sb) : "memory");
            } else {
                asm volatile(
                    "global_store_dwordx4 %0, %1, %3 offset:0\n\t"
                    "global_store_dwordx4 %0, %2, %3 offset:1024"
                    :: "v"(voff_bytes), "v"(h_ptr[0]), "v"(h_ptr[1]), "s"(sb) : "memory");
            }
        } else {
            if constexpr (UseSlc) {
                asm volatile(
                    "global_store_dwordx4 %0, %1, %5 offset:0 slc\n\t"
                    "global_store_dwordx4 %0, %2, %5 offset:1024 slc\n\t"
                    "global_store_dwordx4 %0, %3, %5 offset:2048 slc\n\t"
                    "global_store_dwordx4 %0, %4, %5 offset:3072 slc"
                    :: "v"(voff_bytes),
                       "v"(h_ptr[g + 0]), "v"(h_ptr[g + 1]), "v"(h_ptr[g + 2]), "v"(h_ptr[g + 3]),
                       "s"(sb) : "memory");
            } else {
                asm volatile(
                    "global_store_dwordx4 %0, %1, %5 offset:0\n\t"
                    "global_store_dwordx4 %0, %2, %5 offset:1024\n\t"
                    "global_store_dwordx4 %0, %3, %5 offset:2048\n\t"
                    "global_store_dwordx4 %0, %4, %5 offset:3072"
                    :: "v"(voff_bytes),
                       "v"(h_ptr[g + 0]), "v"(h_ptr[g + 1]), "v"(h_ptr[g + 2]), "v"(h_ptr[g + 3]),
                       "s"(sb) : "memory");
            }
        }
    }
}

// Compute + optional immediate contiguous SLC store + O pack/store for a group of kGroup pairs (2, 4, or 8).
// `v_word` holds packed BF16 V pair `p` in lane `v_lane_base + p` (loaded in 1 VGPR via global_load_dword!).
template <int kGroup, int kVLaneBase, bool StoreDirect>
__device__ __forceinline__ void inf_vf_hw_compute_group(
    InfF4* h_grp,
    std::uint32_t v_word,
    void* dst_row_s,
    std::uint32_t voff_bytes,
    char* o_row_s,
    InfF2 q_lo, InfF2 q_hi,
    InfF2 k_lo, InfF2 k_hi,
    InfF2 a_lo, InfF2 a_hi,
    float beta,
    int lane) {
#pragma clang fp contract(off)
    static_assert(kGroup == 2 || kGroup == 4 || kGroup == 8);
    float pk_sum[kGroup];
#pragma unroll
    for (int p = 0; p < kGroup; ++p) {
        const InfF2 lo = inf_pk_mul_f32(InfF2{h_grp[p][0], h_grp[p][1]}, a_lo);
        const InfF2 hi = inf_pk_mul_f32(InfF2{h_grp[p][2], h_grp[p][3]}, a_hi);
        h_grp[p] = InfF4{lo[0], lo[1], hi[0], hi[1]};
        const InfF2 dot = inf_pk_fma_f32(hi, k_hi, inf_pk_mul_f32(lo, k_lo));
        pk_sum[p] = dot[0] + dot[1];
    }
    float old0[kGroup], old1[kGroup];
    inf_halfwave32_sum_batch<kGroup>(pk_sum, old0, old1);

    float pq_sum[kGroup];
#pragma unroll
    for (int p = 0; p < kGroup; ++p) {
        const std::uint32_t vp = static_cast<std::uint32_t>(
            __builtin_amdgcn_readlane(static_cast<int>(v_word), kVLaneBase + p));
        const InfF2 v2 = inf_decode_bf16x2(vp);
        const float d0 = beta * (v2[0] - old0[p]);
        const float d1 = beta * (v2[1] - old1[p]);
        const float delta = inf_select_half(d0, d1);
        const InfF2 dl2{delta, delta};
        const InfF2 lo = inf_pk_fma_f32(k_lo, dl2, InfF2{h_grp[p][0], h_grp[p][1]});
        const InfF2 hi = inf_pk_fma_f32(k_hi, dl2, InfF2{h_grp[p][2], h_grp[p][3]});
        h_grp[p] = InfF4{lo[0], lo[1], hi[0], hi[1]};
        const InfF2 odot = inf_pk_fma_f32(hi, q_hi, inf_pk_mul_f32(lo, q_lo));
        pq_sum[p] = odot[0] + odot[1];
    }

    if constexpr (StoreDirect) {
        if (dst_row_s != nullptr) {
            inf_vf_hw_store_f32_slice<kGroup, true>(dst_row_s, voff_bytes, h_grp);
        }
    }

    float out0[kGroup], out1[kGroup];
    inf_halfwave32_sum_batch<kGroup>(pq_sum, out0, out1);
    std::uint32_t op[kGroup];
#pragma unroll
    for (int p = 0; p < kGroup; ++p) {
        op[p] = inf_pack_bf16x2_rne(out0[p], out1[p]);
    }
    if (lane == 0) {
        inf_store_o_pairs_s<kGroup>(o_row_s, op);
    }
}

// ============================================================================
// Wide-Row K-First Pure-FP32 Tile Load/Store & Compute (VGroups = 4/8/16 -> 64/128/256 B/row)
// ============================================================================
template <int VGroups, int StartP, int EndP, bool UseGlc, bool UseSlc>
__device__ __forceinline__ void inf_kf_wide_start_load_slice_f32(
    const void* head_s, std::uint32_t voff_bytes, InfF4* h) {
    static_assert(VGroups == 4 || VGroups == 8 || VGroups == 16);
    static_assert(StartP >= 0 && EndP <= VGroups && StartP < EndP);
    constexpr int kKLanes = 64 / VGroups;
    constexpr std::int64_t kPairStepBytes = static_cast<std::int64_t>(2 * kKLanes) * 512LL;
    const char* sb = (StartP == 0)
        ? static_cast<const char*>(head_s)
        : static_cast<const char*>(inf_sptr_const(head_s, static_cast<std::int64_t>(StartP) * kPairStepBytes));
#pragma unroll
    for (int p = StartP; p < EndP; ++p) {
        if (p > StartP) sb = static_cast<const char*>(inf_sptr_const(sb, kPairStepBytes));
        if constexpr (UseGlc && UseSlc) {
            asm volatile(
                "global_load_dwordx4 %0, %2, %3 offset:0 glc slc\n\t"
                "global_load_dwordx4 %1, %2, %3 offset:512 glc slc"
                : "=&v"(h[2 * p]), "=&v"(h[2 * p + 1])
                : "v"(voff_bytes), "s"(sb) : "memory");
        } else if constexpr (UseGlc) {
            asm volatile(
                "global_load_dwordx4 %0, %2, %3 offset:0 glc\n\t"
                "global_load_dwordx4 %1, %2, %3 offset:512 glc"
                : "=&v"(h[2 * p]), "=&v"(h[2 * p + 1])
                : "v"(voff_bytes), "s"(sb) : "memory");
        } else if constexpr (UseSlc) {
            asm volatile(
                "global_load_dwordx4 %0, %2, %3 offset:0 slc\n\t"
                "global_load_dwordx4 %1, %2, %3 offset:512 slc"
                : "=&v"(h[2 * p]), "=&v"(h[2 * p + 1])
                : "v"(voff_bytes), "s"(sb) : "memory");
        } else {
            asm volatile(
                "global_load_dwordx4 %0, %2, %3 offset:0\n\t"
                "global_load_dwordx4 %1, %2, %3 offset:512"
                : "=&v"(h[2 * p]), "=&v"(h[2 * p + 1])
                : "v"(voff_bytes), "s"(sb) : "memory");
        }
    }
}

template <int VGroups, bool UseGlc, bool UseSlc>
__device__ __forceinline__ void inf_kf_wide_start_load_f32(
    const void* head_s, std::uint32_t voff_bytes, InfF4 (&h)[2 * VGroups]) {
    inf_kf_wide_start_load_slice_f32<VGroups, 0, VGroups, UseGlc, UseSlc>(head_s, voff_bytes, h);
}

template <int VGroups, bool UseSlc>
__device__ __forceinline__ void inf_kf_wide_store_f32(
    void* head_s, std::uint32_t voff_bytes, const InfF4 (&h)[2 * VGroups]) {
    static_assert(VGroups == 4 || VGroups == 8 || VGroups == 16);
    constexpr int kKLanes = 64 / VGroups;
    constexpr int kPairsK = VGroups;
    constexpr std::int64_t kPairStepBytes = static_cast<std::int64_t>(2 * kKLanes) * 512LL;
    char* sb = static_cast<char*>(head_s);
#pragma unroll
    for (int p = 0; p < kPairsK; ++p) {
        if (p > 0) sb = static_cast<char*>(inf_sptr_mut(sb, kPairStepBytes));
        if constexpr (UseSlc) {
            asm volatile(
                "global_store_dwordx4 %0, %1, %3 offset:0 slc\n\t"
                "global_store_dwordx4 %0, %2, %3 offset:512 slc"
                :: "v"(voff_bytes), "v"(h[2 * p]), "v"(h[2 * p + 1]), "s"(sb) : "memory");
        } else {
            asm volatile(
                "global_store_dwordx4 %0, %1, %3 offset:0\n\t"
                "global_store_dwordx4 %0, %2, %3 offset:512"
                :: "v"(voff_bytes), "v"(h[2 * p]), "v"(h[2 * p + 1]), "s"(sb) : "memory");
        }
    }
}

// Pass-1 slice [StartP, EndP) using VOP3P op_sel broadcast (0 v_mov, -50% bpermute VGPRs!).
template <int VGroups, int StartP, int EndP, bool DoubleBufBperm>
__device__ __forceinline__ void inf_kf_wide_pass1_slice(
    InfF4 (&h)[2 * VGroups],
    InfF2 k2,
    InfF2 a2,
    std::uint32_t& addr,
    InfF2& old_lo,
    InfF2& old_hi) {
#pragma clang fp contract(off)
    static_assert(VGroups == 4 || VGroups == 8 || VGroups == 16);
    static_assert(StartP >= 0 && EndP <= VGroups && StartP < EndP);
    constexpr int kKLanes = 64 / VGroups;
    constexpr std::uint32_t kAddrStep = static_cast<std::uint32_t>(kKLanes) << 2;

    float cur_k0 = 0.0f, cur_k1 = 0.0f, cur_a0 = 0.0f, cur_a1 = 0.0f;
    if constexpr (DoubleBufBperm) {
        asm volatile(
            "ds_bpermute_b32 %0, %4, %5\n\t"
            "ds_bpermute_b32 %1, %4, %6\n\t"
            "ds_bpermute_b32 %2, %4, %7\n\t"
            "ds_bpermute_b32 %3, %4, %8"
            : "=&v"(cur_k0), "=&v"(cur_k1), "=&v"(cur_a0), "=&v"(cur_a1)
            : "v"(addr), "v"(k2[0]), "v"(k2[1]), "v"(a2[0]), "v"(a2[1]));
    }

#pragma unroll
    for (int p = StartP; p < EndP; ++p) {
        float k0, k1, a0, a1;
        float nxt_k0 = 0.0f, nxt_k1 = 0.0f, nxt_a0 = 0.0f, nxt_a1 = 0.0f;
        if constexpr (DoubleBufBperm) {
            if (p + 1 < EndP) {
                addr += kAddrStep;
                asm volatile("" : "+v"(addr));
                asm volatile(
                    "ds_bpermute_b32 %0, %4, %5\n\t"
                    "ds_bpermute_b32 %1, %4, %6\n\t"
                    "ds_bpermute_b32 %2, %4, %7\n\t"
                    "ds_bpermute_b32 %3, %4, %8\n\t"
                    "s_waitcnt lgkmcnt(4)"
                    : "=&v"(nxt_k0), "=&v"(nxt_k1), "=&v"(nxt_a0), "=&v"(nxt_a1)
                    : "v"(addr), "v"(k2[0]), "v"(k2[1]), "v"(a2[0]), "v"(a2[1])
                    : "memory");
                asm volatile("" : "+v"(cur_k0), "+v"(cur_k1), "+v"(cur_a0), "+v"(cur_a1) :: "memory");
            } else {
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                asm volatile("" : "+v"(cur_k0), "+v"(cur_k1), "+v"(cur_a0), "+v"(cur_a1) :: "memory");
            }
            k0 = cur_k0; k1 = cur_k1; a0 = cur_a0; a1 = cur_a1;
        } else {
            if (p > StartP) {
                addr += kAddrStep;
                asm volatile("" : "+v"(addr));
            }
            asm volatile(
                "ds_bpermute_b32 %0, %4, %5\n\t"
                "ds_bpermute_b32 %1, %4, %6\n\t"
                "ds_bpermute_b32 %2, %4, %7\n\t"
                "ds_bpermute_b32 %3, %4, %8\n\t"
                "s_waitcnt lgkmcnt(0)"
                : "=&v"(k0), "=&v"(k1), "=&v"(a0), "=&v"(a1)
                : "v"(addr), "v"(k2[0]), "v"(k2[1]), "v"(a2[0]), "v"(a2[1]));
        }
        const int r0 = 2 * p;
        const int r1 = 2 * p + 1;
        // In-place v_pk_mul_f32 + inf_splat_f2 -> 0 dead buddy VGPRs, 0 temp h VGPRs, 0 RAW stalls!
        InfF2 lo0{h[r0][0], h[r0][1]}, hi0{h[r0][2], h[r0][3]};
        InfF2 lo1{h[r1][0], h[r1][1]}, hi1{h[r1][2], h[r1][3]};
        const InfF2 av0 = inf_splat_f2(a0);
        inf_pk_mul_f32_inplace(lo0, av0);
        inf_pk_mul_f32_inplace(hi0, av0);
        const InfF2 av1 = inf_splat_f2(a1);
        inf_pk_mul_f32_inplace(lo1, av1);
        inf_pk_mul_f32_inplace(hi1, av1);
        const InfF2 kv0 = inf_splat_f2(k0);
        if (p == 0) {
            old_lo = inf_pk_mul_f32(lo0, kv0);
            old_hi = inf_pk_mul_f32(hi0, kv0);
        } else {
            inf_pk_fma_f32_inplace(lo0, kv0, old_lo);
            inf_pk_fma_f32_inplace(hi0, kv0, old_hi);
        }
        const InfF2 kv1 = inf_splat_f2(k1);
        inf_pk_fma_f32_inplace(lo1, kv1, old_lo);
        inf_pk_fma_f32_inplace(hi1, kv1, old_hi);
        h[r0] = InfF4{lo0[0], lo0[1], hi0[0], hi0[1]};
        h[r1] = InfF4{lo1[0], lo1[1], hi1[0], hi1[1]};
        if constexpr (DoubleBufBperm) {
            cur_k0 = nxt_k0; cur_k1 = nxt_k1; cur_a0 = nxt_a0; cur_a1 = nxt_a1;
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    if constexpr (EndP < VGroups) {
        addr += kAddrStep;
        asm volatile("" : "+v"(addr));
    }
}

// K-reduce + delta + Pass-2 (op_sel broadcast, 0 v_mov!) + optional immediate SLC store + O store.
template <int VGroups, bool StoreInPass2, bool DoubleBufBperm = (VGroups == 16)>
__device__ __forceinline__ void inf_kf_wide_finish_step(
    InfF4 (&h)[2 * VGroups],
    InfF2 q2,
    InfF2 k2,
    float beta,
    InfF2 old_lo,
    InfF2 old_hi,
    InfU2Aligned4 vw_preloaded,
    bool v_already_loaded,
    const char* v_row_s,
    char* o_row_s,
    void* state_out_head_s,
    std::uint32_t voff_state_bytes,
    int vcol,
    int klane,
    int lane) {
#pragma clang fp contract(off)
    static_assert(VGroups == 4 || VGroups == 8 || VGroups == 16);
    constexpr int kKLanes = 64 / VGroups;
    constexpr int kPairsK = VGroups;
    constexpr std::uint32_t kAddrStep = static_cast<std::uint32_t>(kKLanes) << 2;
    constexpr std::int64_t kPairStepBytes = static_cast<std::int64_t>(2 * kKLanes) * 512LL;
    const std::uint32_t voff_vo = static_cast<std::uint32_t>(vcol) << 1;

    InfU2Aligned4 vw = vw_preloaded;
    if (!v_already_loaded) {
        asm volatile("global_load_dwordx2 %0, %1, %2 offset:0"
                     : "=&v"(vw) : "v"(voff_vo), "s"(v_row_s) : "memory");
    }

    __builtin_amdgcn_sched_barrier(0);
    inf_k_sum_f4<VGroups>(old_lo, old_hi, lane);

    if (!v_already_loaded) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("" : "+v"(vw) :: "memory");
    }
    const InfF2 v_lo = inf_decode_bf16x2(vw[0]);
    const InfF2 v_hi = inf_decode_bf16x2(vw[1]);
    const InfF2 delta_lo{beta * (v_lo[0] - old_lo[0]), beta * (v_lo[1] - old_lo[1])};
    const InfF2 delta_hi{beta * (v_hi[0] - old_hi[0]), beta * (v_hi[1] - old_hi[1])};

    // Pass 2: opaque in-place addr increment + in-place FMAs + optional immediate SLC store!
    // For VGroups==16 && StoreInPass2, derive addr/lane/klane/voff_vo from voff_state_bytes AFTER Pass 2
    // so lane, klane, and voff_vo (3 VGPRs!) are NOT live across Pass 2 -> <= 149 VGPR = 20 w/CU!
    std::uint32_t voff_sb_p2 = voff_state_bytes;
    std::uint32_t addr = 0u;
    if constexpr (VGroups == 16 && StoreInPass2) {
        asm volatile("" : "+v"(voff_sb_p2));
        addr = (voff_sb_p2 >> 10u) << 2u;
    } else {
        addr = static_cast<std::uint32_t>(klane) << 2;
    }
    asm volatile("" : "+v"(addr));
    float cur_k0 = 0.0f, cur_k1 = 0.0f, cur_q0 = 0.0f, cur_q1 = 0.0f;
    if constexpr (DoubleBufBperm) {
        asm volatile(
            "ds_bpermute_b32 %0, %4, %5\n\t"
            "ds_bpermute_b32 %1, %4, %6\n\t"
            "ds_bpermute_b32 %2, %4, %7\n\t"
            "ds_bpermute_b32 %3, %4, %8"
            : "=&v"(cur_k0), "=&v"(cur_k1), "=&v"(cur_q0), "=&v"(cur_q1)
            : "v"(addr), "v"(k2[0]), "v"(k2[1]), "v"(q2[0]), "v"(q2[1]));
    }

    char* sb = static_cast<char*>(state_out_head_s);
    InfF2 out_lo{0.0f, 0.0f}, out_hi{0.0f, 0.0f};
#pragma unroll
    for (int p = 0; p < kPairsK; ++p) {
        float k0, k1, q0, q1;
        float nxt_k0 = 0.0f, nxt_k1 = 0.0f, nxt_q0 = 0.0f, nxt_q1 = 0.0f;
        if constexpr (DoubleBufBperm) {
            if (p + 1 < kPairsK) {
                addr += kAddrStep;
                asm volatile("" : "+v"(addr));
                asm volatile(
                    "ds_bpermute_b32 %0, %4, %5\n\t"
                    "ds_bpermute_b32 %1, %4, %6\n\t"
                    "ds_bpermute_b32 %2, %4, %7\n\t"
                    "ds_bpermute_b32 %3, %4, %8\n\t"
                    "s_waitcnt lgkmcnt(4)"
                    : "=&v"(nxt_k0), "=&v"(nxt_k1), "=&v"(nxt_q0), "=&v"(nxt_q1)
                    : "v"(addr), "v"(k2[0]), "v"(k2[1]), "v"(q2[0]), "v"(q2[1])
                    : "memory");
                asm volatile("" : "+v"(cur_k0), "+v"(cur_k1), "+v"(cur_q0), "+v"(cur_q1) :: "memory");
            } else {
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                asm volatile("" : "+v"(cur_k0), "+v"(cur_k1), "+v"(cur_q0), "+v"(cur_q1) :: "memory");
            }
            k0 = cur_k0; k1 = cur_k1; q0 = cur_q0; q1 = cur_q1;
        } else {
            if (p > 0) {
                addr += kAddrStep;
                asm volatile("" : "+v"(addr));
            }
            asm volatile(
                "ds_bpermute_b32 %0, %4, %5\n\t"
                "ds_bpermute_b32 %1, %4, %6\n\t"
                "ds_bpermute_b32 %2, %4, %7\n\t"
                "ds_bpermute_b32 %3, %4, %8\n\t"
                "s_waitcnt lgkmcnt(0)"
                : "=&v"(k0), "=&v"(k1), "=&v"(q0), "=&v"(q1)
                : "v"(addr), "v"(k2[0]), "v"(k2[1]), "v"(q2[0]), "v"(q2[1]));
        }
        const int r0 = 2 * p;
        const int r1 = 2 * p + 1;
        // In-place Pass-2 FMAs + inf_splat_f2 -> 0 dead buddy VGPRs, 0 temp VGPRs, 0 RAW stalls!
        InfF2 lo0{h[r0][0], h[r0][1]}, hi0{h[r0][2], h[r0][3]};
        InfF2 lo1{h[r1][0], h[r1][1]}, hi1{h[r1][2], h[r1][3]};
        const InfF2 kv0 = inf_splat_f2(k0);
        inf_pk_fma_f32_inplace(kv0, delta_lo, lo0);
        inf_pk_fma_f32_inplace(kv0, delta_hi, hi0);
        const InfF2 kv1 = inf_splat_f2(k1);
        inf_pk_fma_f32_inplace(kv1, delta_lo, lo1);
        inf_pk_fma_f32_inplace(kv1, delta_hi, hi1);
        const InfF4 nh0{lo0[0], lo0[1], hi0[0], hi0[1]};
        const InfF4 nh1{lo1[0], lo1[1], hi1[0], hi1[1]};
        if constexpr (StoreInPass2) {
            if (state_out_head_s != nullptr) {
                if (p > 0) sb = static_cast<char*>(inf_sptr_mut(sb, kPairStepBytes));
                asm volatile(
                    "global_store_dwordx4 %0, %1, %3 offset:0 slc\n\t"
                    "global_store_dwordx4 %0, %2, %3 offset:512 slc"
                    :: "v"(voff_sb_p2), "v"(nh0), "v"(nh1), "s"(sb) : "memory");
            }
        } else {
            h[r0] = nh0;
            h[r1] = nh1;
        }
        const InfF2 qv0 = inf_splat_f2(q0);
        if (p == 0) {
            out_lo = inf_pk_mul_f32(lo0, qv0);
            out_hi = inf_pk_mul_f32(hi0, qv0);
        } else {
            inf_pk_fma_f32_inplace(lo0, qv0, out_lo);
            inf_pk_fma_f32_inplace(hi0, qv0, out_hi);
        }
        const InfF2 qv1 = inf_splat_f2(q1);
        inf_pk_fma_f32_inplace(lo1, qv1, out_lo);
        inf_pk_fma_f32_inplace(hi1, qv1, out_hi);
        if constexpr (DoubleBufBperm) {
            cur_k0 = nxt_k0; cur_k1 = nxt_k1; cur_q0 = nxt_q0; cur_q1 = nxt_q1;
        }
        __builtin_amdgcn_sched_barrier(0);
    }

    __builtin_amdgcn_sched_barrier(0);
    int lane_out = lane;
    int klane_out = klane;
    std::uint32_t voff_o_out = voff_vo;
    if constexpr (VGroups == 16 && StoreInPass2) {
        asm volatile("" : "+v"(voff_sb_p2));
        klane_out = static_cast<int>(voff_sb_p2 >> 10u);
        lane_out = (klane_out << 4) | static_cast<int>((voff_sb_p2 >> 4u) & 15u);
        voff_o_out = (voff_sb_p2 & 511u) >> 1u;
    }
    inf_k_sum_f4<VGroups>(out_lo, out_hi, lane_out);

    if (klane_out == 0) {
        const InfU2Aligned4 ow{
            inf_pack_bf16x2_rne(out_lo[0], out_lo[1]),
            inf_pack_bf16x2_rne(out_hi[0], out_hi[1])};
        asm volatile("global_store_dwordx2 %0, %1, %2 offset:0"
                     :: "v"(voff_o_out), "v"(ow), "s"(o_row_s) : "memory");
    }
}

// Wide-row K-first step compute using lean 6-VGPR (q2, k2, a2) + opaque in-place addr increment
// + VOP3P op_sel broadcast (0 v_mov!) + interleaved Pass-1/Pass-2 FMAs!
template <int VGroups, bool StoreInPass2, bool DoubleBufBperm = (VGroups == 16)>
__device__ __forceinline__ void inf_kf_wide_step_compute(
    InfF4 (&h)[2 * VGroups],
    InfF2 q2,
    InfF2 k2,
    InfF2 a2,
    float beta,
    InfU2Aligned4 vw_preloaded,
    bool v_already_loaded,
    const char* v_row_s,
    char* o_row_s,
    void* state_out_head_s,
    std::uint32_t voff_state_bytes,
    int vcol,
    int klane,
    int lane) {
#pragma clang fp contract(off)
    std::uint32_t addr = static_cast<std::uint32_t>(klane) << 2;
    asm volatile("" : "+v"(addr));
    InfF2 old_lo{0.0f, 0.0f}, old_hi{0.0f, 0.0f};
    inf_kf_wide_pass1_slice<VGroups, 0, VGroups, DoubleBufBperm>(h, k2, a2, addr, old_lo, old_hi);
    inf_kf_wide_finish_step<VGroups, StoreInPass2, DoubleBufBperm>(
        h, q2, k2, beta, old_lo, old_hi, vw_preloaded, v_already_loaded,
        v_row_s, o_row_s, state_out_head_s, voff_state_bytes, vcol, klane, lane);
}

#endif  // defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx938__))

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

// ============================================================================
// 1. K-First DECODE (FP32 & Mixed, Values=4 -> 16 B dwordx4 FP32 = 64 B/wave, 0 B LDS)
// ============================================================================
template <int WavesPerWg, bool FuseGate>
__global__ __launch_bounds__(64 * WavesPerWg, 2)
void kda_decode_kfirst_f32_kernel(KdaInferArgs args) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    static_assert(WavesPerWg == 1 || WavesPerWg == 2 || WavesPerWg == 4);
    constexpr int kSplitsPerHead = 8 / WavesPerWg;
    const unsigned bidx = inf_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = inf_rfl_i32(args.num_query_heads);
    const int nvh = inf_rfl_i32(args.num_value_heads);
    const int bsz = inf_rfl_i32(args.batch_size);
    const int gqa = inf_rfl_i32(args.gqa_ratio);

    const int split_wg = inf_rfl_i32(static_cast<int>(bidx & static_cast<unsigned>(kSplitsPerHead - 1)));
    const int head_block = inf_rfl_i32(static_cast<int>(bidx / static_cast<unsigned>(kSplitsPerHead)));
    int b = 0, hv = 0, hq = 0;
    if (!inf_decode_head_block(head_block, bsz, nqh, nvh, gqa, b, hv, hq)) return;

    int wave = 0;
    if constexpr (WavesPerWg > 1) {
        wave = inf_rfl_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    }
    const int lane = inf_lane();
    const int klane = lane >> 2;
    const int vlane = lane & 3;
    const int split_wave = inf_rfl_i32(split_wg * WavesPerWg + wave);
    const int vcol = split_wave * 16 + vlane * 4;
    const std::uint32_t voff_state_elem = static_cast<std::uint32_t>((klane * 2) * 128 + vcol);
    const std::uint32_t uflags = inf_rfl_u32(args.flags);

    const std::int64_t g_slot = static_cast<std::int64_t>(b) * nvh + hv;
    char* const o_row_s = static_cast<char*>(inf_sptr_mut(args.o_ptr, g_slot * 256LL));

    std::int64_t pool_slot = -1, read_slot = -1;
    bool read_is_paged = true;
    if (!inf_resolve_read_slot(args, uflags, b, pool_slot, read_slot, read_is_paged)) {
        if (klane == 0) {
            const std::uint32_t voff_o = static_cast<std::uint32_t>(vcol) << 1;
            const InfU2Aligned4 z2{0u, 0u};
            asm volatile("global_store_dwordx2 %0, %1, %2 offset:0"
                         :: "v"(voff_o), "v"(z2), "s"(o_row_s) : "memory");
        }
        return;
    }

    const bool has_init = (args.state_in_ptr != nullptr) && inf_has_init_seq(args.has_initial_state_ptr, b);
    const bool init_bf16 = (uflags & kInfInitBf16) != 0u;
    const std::int64_t contig_stride = static_cast<std::int64_t>(nvh) * 16384LL;
    const std::int64_t read_stride = read_is_paged ? args.state_slot_stride : contig_stride;
    const std::int64_t read_head_off = read_slot * read_stride + static_cast<std::int64_t>(hv) * 16384LL;

    const char* const q_row_s = static_cast<const char*>(inf_sptr_const(
        args.q_ptr, (static_cast<std::int64_t>(b) * args.q_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* const k_row_s = static_cast<const char*>(inf_sptr_const(
        args.k_ptr, (static_cast<std::int64_t>(b) * args.k_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* const v_row_s = static_cast<const char*>(inf_sptr_const(
        args.v_ptr, (static_cast<std::int64_t>(b) * args.v_row_stride + static_cast<std::int64_t>(hv) * 128LL) * 2LL));
    const bool g_is_bf16 = FuseGate && ((uflags & kInfRawGateBf16) != 0u);
    const bool b_is_fp32 = (uflags & kInfBetaFp32) != 0u;
    const char* const g_row_s = static_cast<const char*>(inf_sptr_const(args.g_ptr, g_slot << (g_is_bf16 ? 8 : 9)));
    const char* const b_s = static_cast<const char*>(inf_sptr_const(args.beta_ptr, g_slot << (b_is_fp32 ? 2 : 1)));

    float neg_exp_a = 0.0f;
    InfF2 dt2{0.0f, 0.0f};
    inf_kf_load_head_gate_const<FuseGate>(args, hv, lane, uflags, neg_exp_a, dt2);

    KdaKfStepRaw step_raw;
    inf_kf_load_step_raw<FuseGate>(q_row_s, k_row_s, g_row_s, b_s, lane, uflags, step_raw);

    // Issue async H loads BEFORE Q/K/G L2Norm + exp2f + ds_bpermute to overlap HBM RTT!
    InfF4 h[8];
    bool pending_h = false;
    if (has_init) {
        const void* const state_in_head_s = inf_sptr_const(
            args.state_in_ptr, read_head_off << (init_bf16 ? 1 : 2));
        pending_h = inf_kf4_start_load_s<false, true, false>(
            state_in_head_s, init_bf16, voff_state_elem, h);
    } else {
#pragma unroll
        for (int r = 0; r < 8; ++r) h[r] = InfF4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    float q_k[8], k_k[8], a_k[8];
    float beta = 0.0f;
    const std::uint32_t uflags_step =
        (args.lower_bound < 0.0f) ? uflags : (uflags & ~kInfSafeGate);
    const KdaStepScalars step_sc = inf_make_step_scalars_s(args);
    inf_kf_finish_step_inputs<FuseGate>(
        step_raw, neg_exp_a, dt2, klane, uflags_step, step_sc, q_k, k_k, a_k, beta);

    if (pending_h) {
        inf_wait_h8_f4(h);
    }

    inf_kf4_step_compute(h, q_k, k_k, a_k, beta, v_row_s, o_row_s, vcol, klane, lane);

    const bool final_bf16 = (uflags & kInfFinalBf16) != 0u;
    void* const state_out_head_s =
        inf_resolve_write_head_s(args, uflags, b, hv, nvh, pool_slot, final_bf16);
    if (state_out_head_s != nullptr) {
        inf_kf4_store_s<true, false, false>(state_out_head_s, final_bf16, voff_state_elem, h);
    }
#else
    (void)args;
#endif
}

// ============================================================================
// 2. K-First DECODE BF16-Native (Values=8 -> 16 B dwordx4 = FULL 64 B/row/wave, 0 B LDS)
//    Keeps u[8] packed (32 VGPRs -> ~72 VGPRs total -> 40 waves/CU max occupancy!).
// ============================================================================
template <int WavesPerWg, bool FuseGate>
__global__ __launch_bounds__(64 * WavesPerWg, 2)
void kda_decode_kfirst_bf16_kernel(KdaInferArgs args) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    static_assert(WavesPerWg == 1 || WavesPerWg == 2 || WavesPerWg == 4);
    constexpr int kSplitsPerHead = 4 / WavesPerWg;
    const unsigned bidx = inf_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = inf_rfl_i32(args.num_query_heads);
    const int nvh = inf_rfl_i32(args.num_value_heads);
    const int bsz = inf_rfl_i32(args.batch_size);
    const int gqa = inf_rfl_i32(args.gqa_ratio);

    int split_wg = 0, head_block = 0;
    if constexpr (kSplitsPerHead == 1) {
        head_block = static_cast<int>(bidx);
    } else {
        split_wg = inf_rfl_i32(static_cast<int>(bidx & static_cast<unsigned>(kSplitsPerHead - 1)));
        head_block = inf_rfl_i32(static_cast<int>(bidx / static_cast<unsigned>(kSplitsPerHead)));
    }
    int b = 0, hv = 0, hq = 0;
    if (!inf_decode_head_block(head_block, bsz, nqh, nvh, gqa, b, hv, hq)) return;

    int wave = 0;
    if constexpr (WavesPerWg > 1) {
        wave = inf_rfl_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    }
    const int lane = inf_lane();
    const int klane = lane >> 2;
    const int vlane = lane & 3;
    const int split_wave = inf_rfl_i32(split_wg * WavesPerWg + wave);
    const int vcol = split_wave * 32 + vlane * 8;
    const std::uint32_t voff_state_elem = static_cast<std::uint32_t>((klane * 2) * 128 + vcol);
    const std::uint32_t uflags = inf_rfl_u32(args.flags);

    const std::int64_t g_slot = static_cast<std::int64_t>(b) * nvh + hv;
    char* const o_row_s = static_cast<char*>(inf_sptr_mut(args.o_ptr, g_slot * 256LL));

    std::int64_t pool_slot = -1, read_slot = -1;
    bool read_is_paged = true;
    if (!inf_resolve_read_slot(args, uflags, b, pool_slot, read_slot, read_is_paged)) {
        if (klane == 0) {
            const std::uint32_t voff_o = static_cast<std::uint32_t>(vcol) << 1;
            const InfU4Aligned4 z4{0u, 0u, 0u, 0u};
            asm volatile("global_store_dwordx4 %0, %1, %2 offset:0"
                         :: "v"(voff_o), "v"(z4), "s"(o_row_s) : "memory");
        }
        return;
    }

    const bool has_init = (args.state_in_ptr != nullptr) && inf_has_init_seq(args.has_initial_state_ptr, b);
    const std::int64_t contig_stride = static_cast<std::int64_t>(nvh) * 16384LL;
    const std::int64_t read_stride = read_is_paged ? args.state_slot_stride : contig_stride;
    const std::int64_t read_head_off = read_slot * read_stride + static_cast<std::int64_t>(hv) * 16384LL;

    const char* const q_row_s = static_cast<const char*>(inf_sptr_const(
        args.q_ptr, (static_cast<std::int64_t>(b) * args.q_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* const k_row_s = static_cast<const char*>(inf_sptr_const(
        args.k_ptr, (static_cast<std::int64_t>(b) * args.k_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* const v_row_s = static_cast<const char*>(inf_sptr_const(
        args.v_ptr, (static_cast<std::int64_t>(b) * args.v_row_stride + static_cast<std::int64_t>(hv) * 128LL) * 2LL));
    const bool g_is_bf16 = FuseGate && ((uflags & kInfRawGateBf16) != 0u);
    const bool b_is_fp32 = (uflags & kInfBetaFp32) != 0u;
    const char* const g_row_s = static_cast<const char*>(inf_sptr_const(args.g_ptr, g_slot << (g_is_bf16 ? 8 : 9)));
    const char* const b_s = static_cast<const char*>(inf_sptr_const(args.beta_ptr, g_slot << (b_is_fp32 ? 2 : 1)));

    float neg_exp_a = 0.0f;
    InfF2 dt2{0.0f, 0.0f};
    inf_kf_load_head_gate_const<FuseGate>(args, hv, lane, uflags, neg_exp_a, dt2);

    KdaKfStepRaw step_raw;
    inf_kf_load_step_raw<FuseGate>(q_row_s, k_row_s, g_row_s, b_s, lane, uflags, step_raw);

    // Issue 8 x 128-bit dwordx4 BF16 H loads (64 B/K-row/wave, 256 B/K-row/WG) overlapped with prep!
    // Pre-anchor VReg_128 storage and defer cold zero-fill past wait so LLVM cannot emit pre-wait v_mov PHI copies.
    InfU4Aligned4 u[8];
    inf_undef_u4_slice<0, 8>(u);
    if (__builtin_expect(has_init, 1)) {
        const void* const state_in_head_s = inf_sptr_const(args.state_in_ptr, read_head_off << 1);
        inf_kf8_bf16_start_load_s<false, true>(state_in_head_s, voff_state_elem, u);
    }

    float q_k[8], k_k[8], a_k[8];
    float beta = 0.0f;
    const std::uint32_t uflags_step =
        (args.lower_bound < 0.0f) ? uflags : (uflags & ~kInfSafeGate);
    const KdaStepScalars step_sc = inf_make_step_scalars_s(args);
    inf_kf_finish_step_inputs<FuseGate>(
        step_raw, neg_exp_a, dt2, klane, uflags_step, step_sc, q_k, k_k, a_k, beta);

    if (__builtin_expect(has_init, 1)) {
        inf_wait_u8_u4(u);
    } else {
#pragma unroll
        for (int r = 0; r < 8; ++r) u[r] = InfU4Aligned4{0u, 0u, 0u, 0u};
    }

    // Issue V load (128-bit dwordx4 = 8 BF16s) overlapped with Pass-1 FMAs!
    const std::uint32_t voff_vo = static_cast<std::uint32_t>(vcol) << 1;
    InfU4Aligned4 vw{0u, 0u, 0u, 0u};
    asm volatile("global_load_dwordx4 %0, %1, %2 offset:0"
                 : "=&v"(vw) : "v"(voff_vo), "s"(v_row_s) : "memory");

    InfF2 old0{0.0f, 0.0f}, old1{0.0f, 0.0f}, old2{0.0f, 0.0f}, old3{0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const InfF2 ar{a_k[r], a_k[r]};
        const InfF2 kr{k_k[r], k_k[r]};
        const InfF2 h0 = inf_pk_mul_f32(inf_decode_bf16x2_nocse(u[r][0]), ar);
        const InfF2 h1 = inf_pk_mul_f32(inf_decode_bf16x2_nocse(u[r][1]), ar);
        const InfF2 h2 = inf_pk_mul_f32(inf_decode_bf16x2_nocse(u[r][2]), ar);
        const InfF2 h3 = inf_pk_mul_f32(inf_decode_bf16x2_nocse(u[r][3]), ar);
        old0 = inf_pk_fma_f32(h0, kr, old0);
        old1 = inf_pk_fma_f32(h1, kr, old1);
        old2 = inf_pk_fma_f32(h2, kr, old2);
        old3 = inf_pk_fma_f32(h3, kr, old3);
        __builtin_amdgcn_sched_barrier(0);
    }
    inf_k16_sum_f4(old0, old1, lane);
    inf_k16_sum_f4(old2, old3, lane);

    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" : "+v"(vw) :: "memory");
    const InfF2 v0 = inf_decode_bf16x2(vw[0]);
    const InfF2 v1 = inf_decode_bf16x2(vw[1]);
    const InfF2 v2 = inf_decode_bf16x2(vw[2]);
    const InfF2 v3 = inf_decode_bf16x2(vw[3]);
    const InfF2 d0{beta * (v0[0] - old0[0]), beta * (v0[1] - old0[1])};
    const InfF2 d1{beta * (v1[0] - old1[0]), beta * (v1[1] - old1[1])};
    const InfF2 d2{beta * (v2[0] - old2[0]), beta * (v2[1] - old2[1])};
    const InfF2 d3{beta * (v3[0] - old3[0]), beta * (v3[1] - old3[1])};

    void* const state_out_head_s =
        inf_resolve_write_head_s(args, uflags, b, hv, nvh, pool_slot, true);
    const std::uint32_t voff_st = voff_state_elem << 1;
    char* sb = static_cast<char*>(state_out_head_s);

    InfF2 out0{0.0f, 0.0f}, out1{0.0f, 0.0f}, out2{0.0f, 0.0f}, out3{0.0f, 0.0f};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (state_out_head_s != nullptr && p > 0) {
            sb = static_cast<char*>(inf_sptr_mut(sb, 8192LL));
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = 2 * p + j;
            const InfF2 ar{a_k[r], a_k[r]};
            const InfF2 kr{k_k[r], k_k[r]};
            const InfF2 qr{q_k[r], q_k[r]};
            const InfF2 h0 = inf_pk_fma_f32(kr, d0, inf_pk_mul_f32(inf_decode_bf16x2_nocse(u[r][0]), ar));
            const InfF2 h1 = inf_pk_fma_f32(kr, d1, inf_pk_mul_f32(inf_decode_bf16x2_nocse(u[r][1]), ar));
            const InfF2 h2 = inf_pk_fma_f32(kr, d2, inf_pk_mul_f32(inf_decode_bf16x2_nocse(u[r][2]), ar));
            const InfF2 h3 = inf_pk_fma_f32(kr, d3, inf_pk_mul_f32(inf_decode_bf16x2_nocse(u[r][3]), ar));
            out0 = inf_pk_fma_f32(h0, qr, out0);
            out1 = inf_pk_fma_f32(h1, qr, out1);
            out2 = inf_pk_fma_f32(h2, qr, out2);
            out3 = inf_pk_fma_f32(h3, qr, out3);
            if (state_out_head_s != nullptr) {
                const InfU4Aligned4 w{
                    inf_pack_bf16x2_rne(h0[0], h0[1]),
                    inf_pack_bf16x2_rne(h1[0], h1[1]),
                    inf_pack_bf16x2_rne(h2[0], h2[1]),
                    inf_pack_bf16x2_rne(h3[0], h3[1])};
                if (j == 0) {
                    asm volatile("global_store_dwordx4 %0, %1, %2 offset:0 slc"
                                 :: "v"(voff_st), "v"(w), "s"(sb) : "memory");
                } else {
                    asm volatile("global_store_dwordx4 %0, %1, %2 offset:256 slc"
                                 :: "v"(voff_st), "v"(w), "s"(sb) : "memory");
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    }

    inf_k16_sum_f4(out0, out1, lane);
    inf_k16_sum_f4(out2, out3, lane);

    if (klane == 0) {
        const InfU4Aligned4 ow{
            inf_pack_bf16x2_rne(out0[0], out0[1]),
            inf_pack_bf16x2_rne(out1[0], out1[1]),
            inf_pack_bf16x2_rne(out2[0], out2[1]),
            inf_pack_bf16x2_rne(out3[0], out3[1])};
        asm volatile("global_store_dwordx4 %0, %1, %2 offset:0"
                     :: "v"(voff_vo), "v"(ow), "s"(o_row_s) : "memory");
    }
#else
    (void)args;
#endif
}

// ============================================================================
// 3. V-First DECODE BF16-Native (Quarter-wave 256 B/load, 0 ds_bpermute, 0 B LDS)
// ============================================================================
template <int SplitV, bool FuseGate>
__global__ __launch_bounds__(256, 2)
void kda_decode_vfirst_bf16_kernel(KdaInferArgs args) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    static_assert(SplitV == 1 || SplitV == 2 || SplitV == 4 || SplitV == 8);
    constexpr int kRowsPerWg = 128 / SplitV;
    constexpr int kRowsPerWave = kRowsPerWg / 4;
    constexpr int kQuadsPerWave = kRowsPerWave / 4;
    constexpr int kPassQuads = (kQuadsPerWave == 8) ? 4 : kQuadsPerWave;

    const unsigned bidx = inf_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = inf_rfl_i32(args.num_query_heads);
    const int nvh = inf_rfl_i32(args.num_value_heads);
    const int bsz = inf_rfl_i32(args.batch_size);
    const int gqa = inf_rfl_i32(args.gqa_ratio);

    int split_idx = 0, head_block = 0;
    if constexpr (SplitV == 1) {
        head_block = static_cast<int>(bidx);
    } else {
        split_idx = inf_rfl_i32(static_cast<int>(bidx & static_cast<unsigned>(SplitV - 1)));
        head_block = inf_rfl_i32(static_cast<int>(bidx / static_cast<unsigned>(SplitV)));
    }
    int b = 0, hv = 0, hq = 0;
    if (!inf_decode_head_block(head_block, bsz, nqh, nvh, gqa, b, hv, hq)) return;

    const int wave = inf_rfl_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    const int lane = inf_lane();
    const int qwave = lane >> 4;
    const int lane16 = lane & 15;
    const int row_base = inf_rfl_i32(split_idx * kRowsPerWg + wave * kRowsPerWave);
    const std::uint32_t uflags = inf_rfl_u32(args.flags);

    const std::int64_t g_slot = static_cast<std::int64_t>(b) * nvh + hv;
    char* const o_row_s = static_cast<char*>(inf_sptr_mut(args.o_ptr, (g_slot * 128LL + row_base) * 2LL));

    std::int64_t pool_slot = -1, read_slot = -1;
    bool read_is_paged = true;
    if (!inf_resolve_read_slot(args, uflags, b, pool_slot, read_slot, read_is_paged)) {
        if (lane == 0) {
            std::uint32_t zp[kQuadsPerWave * 2]{};
            inf_store_o_pairs_s<kQuadsPerWave * 2>(o_row_s, zp);
        }
        return;
    }

    const bool has_init = (args.state_in_ptr != nullptr) && inf_has_init_seq(args.has_initial_state_ptr, b);
    const std::int64_t contig_stride = static_cast<std::int64_t>(nvh) * 16384LL;
    const std::int64_t read_stride = read_is_paged ? args.state_slot_stride : contig_stride;
    const std::int64_t read_head_off = read_slot * read_stride + static_cast<std::int64_t>(hv) * 16384LL;

    const char* const q_row_s = static_cast<const char*>(inf_sptr_const(
        args.q_ptr, (static_cast<std::int64_t>(b) * args.q_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* const k_row_s = static_cast<const char*>(inf_sptr_const(
        args.k_ptr, (static_cast<std::int64_t>(b) * args.k_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* const v_row_s = static_cast<const char*>(inf_sptr_const(
        args.v_ptr, (static_cast<std::int64_t>(b) * args.v_row_stride + static_cast<std::int64_t>(hv) * 128LL + row_base) * 2LL));
    const bool g_is_bf16 = FuseGate && ((uflags & kInfRawGateBf16) != 0u);
    const bool b_is_fp32 = (uflags & kInfBetaFp32) != 0u;
    const char* const g_row_s = static_cast<const char*>(inf_sptr_const(args.g_ptr, g_slot << (g_is_bf16 ? 8 : 9)));
    const char* const b_s = static_cast<const char*>(inf_sptr_const(args.beta_ptr, g_slot << (b_is_fp32 ? 2 : 1)));

    float neg_exp_a = 0.0f;
    InfF2 dt_v[4];
    inf_vf_load_head_gate_const<FuseGate>(args, hv, lane16, uflags, neg_exp_a, dt_v);

    KdaVfStepRaw step_raw;
    inf_vf_load_step_raw<FuseGate>(q_row_s, k_row_s, g_row_s, b_s, lane16, uflags, step_raw);
    std::uint32_t vp[kPassQuads * 2];
    inf_load_v_pairs_s<kPassQuads * 2>(v_row_s, vp);

    const std::uint32_t voff_bf16 = static_cast<std::uint32_t>(qwave * 256 + lane16 * 16);
    const void* const st_row_s = has_init
        ? inf_sptr_const(args.state_in_ptr, (read_head_off + static_cast<std::int64_t>(row_base) * 128LL) * 2LL)
        : nullptr;
    void* const state_out_head_s =
        inf_resolve_write_head_s(args, uflags, b, hv, nvh, pool_slot, true);
    void* const dst_row_s = (state_out_head_s != nullptr)
        ? inf_sptr_mut(state_out_head_s, static_cast<std::int64_t>(row_base) * 256LL)
        : nullptr;

    // Issue pass-0 state loads FIRST so HBM RTT overlaps L2Norm + softplus + exp2f!
    // Pre-anchor VReg_128 storage and defer cold zero-fill past wait so LLVM cannot emit pre-wait v_mov PHI copies.
    InfU4Aligned4 h_raw[kPassQuads];
    inf_undef_u4_slice<0, kPassQuads>(h_raw);
    if (__builtin_expect(has_init, 1)) {
        inf_vf_bf16_start_load_s<kPassQuads, true>(st_row_s, voff_bf16, h_raw);
    }

    InfF2 q_v[4], k_v[4], a_v[4];
    float beta = 0.0f;
    const std::uint32_t uflags_step =
        (args.lower_bound < 0.0f) ? uflags : (uflags & ~kInfSafeGate);
    const KdaStepScalars step_sc = inf_make_step_scalars_s(args);
    inf_vf_finish_step_inputs<FuseGate>(step_raw, neg_exp_a, dt_v, uflags_step, step_sc, q_v, k_v, a_v, beta);

    if (__builtin_expect(has_init, 1)) {
        inf_vf_bf16_wait<kPassQuads>(h_raw);
    } else {
        inf_zero_u4_slice_cold<0, kPassQuads>(h_raw);
    }

    if constexpr (kQuadsPerWave == 8) {
        float pq0[4];
        inf_vf_bf16_compute_store<4>(h_raw, vp, dst_row_s, voff_bf16, q_v, k_v, a_v, beta, pq0);

        inf_undef_u4_slice<0, 4>(h_raw);
        if (__builtin_expect(has_init, 1)) {
            const void* const st_row1_s = inf_sptr_const(st_row_s, 4096LL);
            inf_vf_bf16_start_load_s<4, true>(st_row1_s, voff_bf16, h_raw);
        }
        inf_vf_reduce_store_o<4>(pq0, o_row_s, lane);
        // inf_load_v_pairs_s<8> executes s_waitcnt vmcnt(0), draining both vp1 and Pass-1 H loads.
        inf_load_v_pairs_s<8>(static_cast<const char*>(inf_sptr_const(v_row_s, 32LL)), vp);
        if (__builtin_expect(has_init, 1)) {
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("" : "+v"(h_raw[0]), "+v"(h_raw[1]), "+v"(h_raw[2]), "+v"(h_raw[3]) :: "memory");
        } else {
            inf_zero_u4_slice_cold<0, 4>(h_raw);
        }

        void* const dst_row1_s = (dst_row_s != nullptr) ? inf_sptr_mut(dst_row_s, 4096LL) : nullptr;
        float pq1[4];
        inf_vf_bf16_compute_store<4>(h_raw, vp, dst_row1_s, voff_bf16, q_v, k_v, a_v, beta, pq1);
        inf_vf_reduce_store_o<4>(pq1, static_cast<char*>(inf_sptr_mut(o_row_s, 32LL)), lane);
    } else {
        float pq[kPassQuads];
        inf_vf_bf16_compute_store<kPassQuads>(h_raw, vp, dst_row_s, voff_bf16, q_v, k_v, a_v, beta, pq);
        inf_vf_reduce_store_o<kPassQuads>(pq, o_row_s, lane);
    }
#else
    (void)args;
#endif
}

// ============================================================================
// 4. V-First DECODE FP32 & Mixed (Quarter-wave, 0 ds_bpermute, 0 B LDS)
// ============================================================================
template <int SplitV, bool FuseGate>
__global__ __launch_bounds__(256, 2)
void kda_decode_vfirst_f32_kernel(KdaInferArgs args) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    static_assert(SplitV == 2 || SplitV == 4 || SplitV == 8);
    constexpr int kRowsPerWg = 128 / SplitV;
    constexpr int kRowsPerWave = kRowsPerWg / 4;  // 16 (SV=2), 8 (SV=4), 4 (SV=8)

    const unsigned bidx = inf_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = inf_rfl_i32(args.num_query_heads);
    const int nvh = inf_rfl_i32(args.num_value_heads);
    const int bsz = inf_rfl_i32(args.batch_size);
    const int gqa = inf_rfl_i32(args.gqa_ratio);

    const int split_idx = inf_rfl_i32(static_cast<int>(bidx & static_cast<unsigned>(SplitV - 1)));
    const int head_block = inf_rfl_i32(static_cast<int>(bidx / static_cast<unsigned>(SplitV)));
    int b = 0, hv = 0, hq = 0;
    if (!inf_decode_head_block(head_block, bsz, nqh, nvh, gqa, b, hv, hq)) return;

    const int wave = inf_rfl_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    const int lane = inf_lane();
    const int qwave = lane >> 4;
    const int lane16 = lane & 15;
    const int row_base = inf_rfl_i32(split_idx * kRowsPerWg + wave * kRowsPerWave);
    const std::uint32_t uflags = inf_rfl_u32(args.flags);

    const std::int64_t g_slot = static_cast<std::int64_t>(b) * nvh + hv;
    char* const o_row_s = static_cast<char*>(inf_sptr_mut(args.o_ptr, (g_slot * 128LL + row_base) * 2LL));

    std::int64_t pool_slot = -1, read_slot = -1;
    bool read_is_paged = true;
    if (!inf_resolve_read_slot(args, uflags, b, pool_slot, read_slot, read_is_paged)) {
        if (lane == 0) {
            std::uint32_t zp[kRowsPerWave / 2]{};
            inf_store_o_pairs_s<kRowsPerWave / 2>(o_row_s, zp);
        }
        return;
    }

    const bool has_init = (args.state_in_ptr != nullptr) && inf_has_init_seq(args.has_initial_state_ptr, b);
    const bool init_bf16 = (uflags & kInfInitBf16) != 0u;
    const bool final_bf16 = (uflags & kInfFinalBf16) != 0u;
    const std::int64_t contig_stride = static_cast<std::int64_t>(nvh) * 16384LL;
    const std::int64_t read_stride = read_is_paged ? args.state_slot_stride : contig_stride;
    const std::int64_t read_head_off = read_slot * read_stride + static_cast<std::int64_t>(hv) * 16384LL;
    const void* const state_in_head_s = has_init
        ? inf_sptr_const(args.state_in_ptr, read_head_off << (init_bf16 ? 1 : 2))
        : nullptr;
    void* const state_out_head_s =
        inf_resolve_write_head_s(args, uflags, b, hv, nvh, pool_slot, final_bf16);

    const char* const q_row_s = static_cast<const char*>(inf_sptr_const(
        args.q_ptr, (static_cast<std::int64_t>(b) * args.q_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* const k_row_s = static_cast<const char*>(inf_sptr_const(
        args.k_ptr, (static_cast<std::int64_t>(b) * args.k_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* const v_row_s = static_cast<const char*>(inf_sptr_const(
        args.v_ptr, (static_cast<std::int64_t>(b) * args.v_row_stride + static_cast<std::int64_t>(hv) * 128LL + row_base) * 2LL));
    const bool g_is_bf16 = FuseGate && ((uflags & kInfRawGateBf16) != 0u);
    const bool b_is_fp32 = (uflags & kInfBetaFp32) != 0u;
    const char* const g_row_s = static_cast<const char*>(inf_sptr_const(args.g_ptr, g_slot << (g_is_bf16 ? 8 : 9)));
    const char* const b_s = static_cast<const char*>(inf_sptr_const(args.beta_ptr, g_slot << (b_is_fp32 ? 2 : 1)));

    float neg_exp_a = 0.0f;
    InfF2 dt_v[4];
    inf_vf_load_head_gate_const<FuseGate>(args, hv, lane16, uflags, neg_exp_a, dt_v);

    KdaVfStepRaw step_raw;
    inf_vf_load_step_raw<FuseGate>(q_row_s, k_row_s, g_row_s, b_s, lane16, uflags, step_raw);

    InfF2 q_v[4], k_v[4], a_v[4];
    float beta = 0.0f;
    const std::uint32_t uflags_step =
        (args.lower_bound < 0.0f) ? uflags : (uflags & ~kInfSafeGate);
    const KdaStepScalars step_sc = inf_make_step_scalars_s(args);
    inf_vf_finish_step_inputs<FuseGate>(step_raw, neg_exp_a, dt_v, uflags_step, step_sc, q_v, k_v, a_v, beta);

    if constexpr (kRowsPerWave == 4) {
        // 1 quad (4 V-rows/wave)
        InfF2 h0[4];
        if (has_init) {
            if (init_bf16) {
                const void* rs = inf_sptr_const(state_in_head_s, static_cast<std::int64_t>(row_base) * 256LL);
                const std::uint32_t voff = static_cast<std::uint32_t>(qwave * 256 + lane16 * 16);
                InfU4Aligned4 w0{0u, 0u, 0u, 0u};
                asm volatile("global_load_dwordx4 %0, %1, %2 offset:0 slc\n\ts_waitcnt vmcnt(0)"
                             : "=&v"(w0) : "v"(voff), "s"(rs) : "memory");
#pragma unroll
                for (int m = 0; m < 4; ++m) h0[m] = inf_decode_bf16x2(w0[m]);
            } else {
                const void* rs = inf_sptr_const(state_in_head_s, static_cast<std::int64_t>(row_base) * 512LL);
                const std::uint32_t voff = static_cast<std::uint32_t>(qwave * 512 + lane16 * 32);
                InfF4 a0, a1;
                asm volatile(
                    "global_load_dwordx4 %0, %2, %3 offset:0 slc\n\t"
                    "global_load_dwordx4 %1, %2, %3 offset:16 slc\n\t"
                    "s_waitcnt vmcnt(0)"
                    : "=&v"(a0), "=&v"(a1) : "v"(voff), "s"(rs) : "memory");
                h0[0] = InfF2{a0[0], a0[1]}; h0[1] = InfF2{a0[2], a0[3]};
                h0[2] = InfF2{a1[0], a1[1]}; h0[3] = InfF2{a1[2], a1[3]};
            }
        } else {
#pragma unroll
            for (int m = 0; m < 4; ++m) h0[m] = InfF2{0.0f, 0.0f};
        }
        std::uint32_t vp[2];
        inf_load_v_pairs_s<2>(v_row_s, vp);
        InfF2 acc{0.0f, 0.0f};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            h0[m] = inf_pk_mul_f32(h0[m], a_v[m]);
            acc = inf_pk_fma_f32(h0[m], k_v[m], acc);
        }
        const float pk = inf_sum16_dpp(acc[0] + acc[1]);
        const InfF2 v01 = inf_decode_bf16x2(vp[0]);
        const InfF2 v23 = inf_decode_bf16x2(vp[1]);
        const float v_lane = inf_select_quad(v01[0], v01[1], v23[0], v23[1]);
        const float delta = beta * (v_lane - pk);
        const InfF2 dl2{delta, delta};
        InfF2 oacc{0.0f, 0.0f};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            h0[m] = inf_pk_fma_f32(k_v[m], dl2, h0[m]);
            oacc = inf_pk_fma_f32(h0[m], q_v[m], oacc);
        }
        if (state_out_head_s != nullptr) {
            if (final_bf16) {
                void* rs = inf_sptr_mut(state_out_head_s, static_cast<std::int64_t>(row_base) * 256LL);
                const std::uint32_t voff = static_cast<std::uint32_t>(qwave * 256 + lane16 * 16);
                const InfU4Aligned4 w0{
                    inf_pack_bf16x2_rne(h0[0][0], h0[0][1]),
                    inf_pack_bf16x2_rne(h0[1][0], h0[1][1]),
                    inf_pack_bf16x2_rne(h0[2][0], h0[2][1]),
                    inf_pack_bf16x2_rne(h0[3][0], h0[3][1])};
                asm volatile("global_store_dwordx4 %0, %1, %2 offset:0 slc"
                             :: "v"(voff), "v"(w0), "s"(rs) : "memory");
            } else {
                void* rs = inf_sptr_mut(state_out_head_s, static_cast<std::int64_t>(row_base) * 512LL);
                const std::uint32_t voff = static_cast<std::uint32_t>(qwave * 512 + lane16 * 32);
                const InfF4 a0{h0[0][0], h0[0][1], h0[1][0], h0[1][1]};
                const InfF4 a1{h0[2][0], h0[2][1], h0[3][0], h0[3][1]};
                asm volatile(
                    "global_store_dwordx4 %0, %1, %3 offset:0 slc\n\t"
                    "global_store_dwordx4 %0, %2, %3 offset:16 slc"
                    :: "v"(voff), "v"(a0), "v"(a1), "s"(rs) : "memory");
            }
        }
        float pq[1] = {oacc[0] + oacc[1]};
        inf_vf_reduce_store_o<1>(pq, o_row_s, lane);
    } else {
        // 1 pass (8 rows, SV=4) or 2 passes (16 rows, SV=2), keeping VGPRs <= 80 -> 36-40 w/CU!
        constexpr int kPasses = kRowsPerWave / 8;
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            const int rb = row_base + pass * 8;
            InfF2 h0[4], h1[4];
            if (has_init) {
                inf_vf2_load_tile_s<false, true>(state_in_head_s, init_bf16, rb, qwave, lane16, h0, h1);
            } else {
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    h0[m] = InfF2{0.0f, 0.0f};
                    h1[m] = InfF2{0.0f, 0.0f};
                }
            }
            const char* vp_s = static_cast<const char*>(inf_sptr_const(v_row_s, static_cast<std::int64_t>(pass) * 16LL));
            char* op_s = static_cast<char*>(inf_sptr_mut(o_row_s, static_cast<std::int64_t>(pass) * 16LL));
            inf_vf2_step_compute(h0, h1, q_v, k_v, a_v, beta, vp_s, op_s, qwave, lane);
            if (state_out_head_s != nullptr) {
                inf_vf2_store_tile_s<true, false>(state_out_head_s, final_bf16, rb, qwave, lane16, h0, h1);
            }
        }
    }
#else
    (void)args;
#endif
}

// ============================================================================
// 5. K-First TARGET_VERIFY (T_q=1..16, Chain + EAGLE Tree, Values=4, 0 B LDS)
//    - 4 waves/WG (2 WGs/head) -> s_barrier before inter_state gives 256 B TCC burst coalescing!
//    - Linear chain writes inter_state with slc (0 L2 pollution); EAGLE tree keeps inter_state
//      in L2 (no slc) and reloads non-linear parent edges via vmcnt(0) + glc (L2 hit!).
// ============================================================================
template <bool FuseGate, bool FastFp32>
__global__ __launch_bounds__(256, 2)
void kda_verify_kfirst_kernel(KdaInferArgs args) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    const unsigned bidx = inf_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = inf_rfl_i32(args.num_query_heads);
    const int nvh = inf_rfl_i32(args.num_value_heads);
    const int bsz = inf_rfl_i32(args.batch_size);
    const int gqa = inf_rfl_i32(args.gqa_ratio);

    const int split_wg = inf_rfl_i32(static_cast<int>(bidx & 1u));
    const int head_block = inf_rfl_i32(static_cast<int>(bidx >> 1u));
    int b = 0, hv = 0, hq = 0;
    if (!inf_decode_head_block(head_block, bsz, nqh, nvh, gqa, b, hv, hq)) return;

    const int wave = inf_rfl_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    const int lane = inf_lane();
    const int klane = lane >> 2;
    const int vlane = lane & 3;
    const int split_wave = inf_rfl_i32(split_wg * 4 + wave);
    const int vcol = split_wave * 16 + vlane * 4;
    const std::uint32_t voff_state_elem = static_cast<std::uint32_t>((klane * 2) * 128 + vcol);
    const int tq = inf_rfl_i32(args.query_tokens);
    const std::uint32_t uflags = inf_rfl_u32(args.flags);
    const bool inter_is_bf16 = !FastFp32 && ((uflags & kInfInterBf16) != 0u);

    std::int64_t pool_slot = -1, read_slot = -1;
    bool read_is_paged = true;
    if (!inf_resolve_read_slot(args, uflags, b, pool_slot, read_slot, read_is_paged)) {
        const InfF4 z4f{0.0f, 0.0f, 0.0f, 0.0f};
        const InfF4 z_h[8] = {z4f, z4f, z4f, z4f, z4f, z4f, z4f, z4f};
#pragma unroll 1
        for (int step = 0; step < tq; ++step) {
            const std::int64_t row = static_cast<std::int64_t>(b) * tq + step;
            const std::int64_t gh = row * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv);
            if (klane == 0) {
                void* const o_row_s = inf_sptr_mut(args.o_ptr, gh * 256LL);
                const std::uint32_t voff_o = static_cast<std::uint32_t>(vcol) << 1;
                const InfU2Aligned4 z2{0u, 0u};
                asm volatile("global_store_dwordx2 %0, %1, %2 offset:0"
                             :: "v"(voff_o), "v"(z2), "s"(o_row_s) : "memory");
            }
            if (args.inter_state_ptr != nullptr) {
                void* const inter_s = inf_sptr_mut(
                    args.inter_state_ptr, (gh * 16384LL) << (inter_is_bf16 ? 1 : 2));
                inf_kf4_store_s<true, false, FastFp32>(inter_s, inter_is_bf16, voff_state_elem, z_h);
            }
        }
        return;
    }

    const bool has_init = (args.state_in_ptr != nullptr) && inf_has_init_seq(args.has_initial_state_ptr, b);
    const bool init_bf16 = !FastFp32 && ((uflags & kInfInitBf16) != 0u);
    const bool final_bf16 = !FastFp32 && ((uflags & kInfFinalBf16) != 0u);
    const std::int64_t contig_stride = static_cast<std::int64_t>(nvh) * 16384LL;
    const std::int64_t read_stride = read_is_paged ? args.state_slot_stride : contig_stride;
    const std::int64_t read_head_off = read_slot * read_stride + static_cast<std::int64_t>(hv) * 16384LL;
    const void* const state_in_head_s = has_init
        ? inf_sptr_const(args.state_in_ptr, read_head_off << (init_bf16 ? 1 : 2))
        : nullptr;
    void* const state_out_head_s =
        inf_resolve_write_head_s(args, uflags, b, hv, nvh, pool_slot, final_bf16);

    float neg_exp_a = 0.0f;
    InfF2 dt2{0.0f, 0.0f};
    inf_kf_load_head_gate_const<FuseGate>(args, hv, lane, uflags, neg_exp_a, dt2);
    if constexpr (FuseGate) {
        neg_exp_a = inf_vflt(neg_exp_a);
    }
    const std::uint32_t uflags_step =
        (args.lower_bound < 0.0f) ? uflags : (uflags & ~kInfSafeGate);
    const KdaStepScalars step_sc = inf_make_step_scalars_v<FuseGate>(args);

    const std::int64_t row_base = static_cast<std::int64_t>(b) * tq;
    const bool is_eagle = (args.parent_token_idx_ptr != nullptr);
    int parent_lane = -1;
    if (is_eagle && lane < tq) {
        const void* const p_s = inf_sptr_const(args.parent_token_idx_ptr, row_base * 4LL);
        const std::uint32_t voff_p = static_cast<std::uint32_t>(lane) << 2;
        int raw_p = -1;
        asm volatile("global_load_dword %0, %1, %2 offset:0\n\ts_waitcnt vmcnt(0)"
                     : "=&v"(raw_p) : "v"(voff_p), "s"(p_s) : "memory");
        parent_lane = (lane == 0 || raw_p < 0) ? -1 : raw_p;
    }

    // Pre-advance all head-base SGPR pointers ONCE outside the step loop so `args` is 100% dead!
    const std::int64_t g_slot0 = row_base * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv);
    const char* q_cur = static_cast<const char*>(inf_sptr_const(
        args.q_ptr, (row_base * args.q_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* k_cur = static_cast<const char*>(inf_sptr_const(
        args.k_ptr, (row_base * args.k_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* v_cur = static_cast<const char*>(inf_sptr_const(
        args.v_ptr, (row_base * args.v_row_stride + static_cast<std::int64_t>(hv) * 128LL) * 2LL));
    const bool g_is_bf16 = FuseGate && ((uflags & kInfRawGateBf16) != 0u);
    const bool b_is_fp32 = (uflags & kInfBetaFp32) != 0u;
    const char* g_cur = static_cast<const char*>(inf_sptr_const(args.g_ptr, g_slot0 << (g_is_bf16 ? 8 : 9)));
    const char* b_cur = static_cast<const char*>(inf_sptr_const(args.beta_ptr, g_slot0 << (b_is_fp32 ? 2 : 1)));
    char* o_cur = static_cast<char*>(inf_sptr_mut(args.o_ptr, g_slot0 << 8));
    char* const inter_base = (args.inter_state_ptr != nullptr)
        ? static_cast<char*>(inf_sptr_mut(args.inter_state_ptr, g_slot0 << (inter_is_bf16 ? 15 : 16)))
        : nullptr;
    const std::uint32_t q_step_b = inf_rfl_u32(static_cast<std::uint32_t>(args.q_row_stride << 1));
    const std::uint32_t k_step_b = inf_rfl_u32(static_cast<std::uint32_t>(args.k_row_stride << 1));
    const std::uint32_t v_step_b = inf_rfl_u32(static_cast<std::uint32_t>(args.v_row_stride << 1));
    const std::uint32_t inter_step_b =
        inf_rfl_u32(static_cast<std::uint32_t>(nvh) << (inter_is_bf16 ? 15u : 16u));

    InfF4 h[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) h[r] = InfF4{0.0f, 0.0f, 0.0f, 0.0f};

    int cur_state_token = -2;
#pragma unroll 1
    for (int step = 0; step < tq; ++step) {
        int parent_id = step - 1;
        if (is_eagle) {
            parent_id = __builtin_amdgcn_readlane(parent_lane, step);
        }

        // 1. Load tiny L2-hot Q/K/G/beta + drain any prior inter_state stores!
        KdaKfStepRaw step_raw;
        inf_kf_load_step_raw<FuseGate>(q_cur, k_cur, g_cur, b_cur, lane, uflags_step, step_raw);

        // 2. Load H only on root or non-linear EAGLE branch (0 reloads along linear edges!).
        bool pending_h = false;
        if (parent_id != cur_state_token) {
            if (parent_id < 0) {
                if (state_in_head_s != nullptr) {
                    pending_h = inf_kf4_start_load_s<false, false, FastFp32>(
                        state_in_head_s, init_bf16, voff_state_elem, h);
                } else {
#pragma unroll
                    for (int r = 0; r < 8; ++r) h[r] = InfF4{0.0f, 0.0f, 0.0f, 0.0f};
                }
            } else if (inter_base != nullptr && parent_id < step) {
                const void* const p_src_s = inf_sptr_const(
                    inter_base, static_cast<std::int64_t>(parent_id) * static_cast<std::int64_t>(inter_step_b));
                pending_h = inf_kf4_start_load_s<true, false, FastFp32>(
                    p_src_s, inter_is_bf16, voff_state_elem, h);
            }
        }

        // 3. Overlapped L2Norm + softplus + exp2f + 4x ds_bpermute while H is in flight!
        float q_k[8], k_k[8], a_k[8];
        float beta = 0.0f;
        inf_kf_finish_step_inputs<FuseGate>(
            step_raw, neg_exp_a, dt2, klane, uflags_step, step_sc, q_k, k_k, a_k, beta);

        if (pending_h) {
            inf_wait_h8_f4(h);
        }

        inf_kf4_step_compute(h, q_k, k_k, a_k, beta, v_cur, o_cur, vcol, klane, lane);

        if (inter_base != nullptr) {
            void* const inter_dst_s = inf_sptr_mut(
                inter_base, static_cast<std::int64_t>(step) * static_cast<std::int64_t>(inter_step_b));
            // Lock all 4 waves in phase for 256 B TCC burst coalescing!
            asm volatile("s_barrier" ::: "memory");
            if (is_eagle) {
                // Keep L2-hot for parent branch reloads!
                inf_kf4_store_s<false, false, FastFp32>(inter_dst_s, inter_is_bf16, voff_state_elem, h);
            } else {
                // Linear chain is write-only -> stream slc to preserve L2!
                inf_kf4_store_s<true, false, FastFp32>(inter_dst_s, inter_is_bf16, voff_state_elem, h);
            }
        }

        q_cur = static_cast<const char*>(inf_sptr_const(q_cur, static_cast<std::int64_t>(q_step_b)));
        k_cur = static_cast<const char*>(inf_sptr_const(k_cur, static_cast<std::int64_t>(k_step_b)));
        v_cur = static_cast<const char*>(inf_sptr_const(v_cur, static_cast<std::int64_t>(v_step_b)));
        g_cur = static_cast<const char*>(inf_sptr_const(
            g_cur, static_cast<std::int64_t>(nvh) << (g_is_bf16 ? 8 : 9)));
        b_cur = static_cast<const char*>(inf_sptr_const(
            b_cur, static_cast<std::int64_t>(nvh) << (b_is_fp32 ? 2 : 1)));
        o_cur = static_cast<char*>(inf_sptr_mut(o_cur, static_cast<std::int64_t>(nvh) << 8));
        cur_state_token = step;
    }

    if (state_out_head_s != nullptr) {
        asm volatile("s_barrier" ::: "memory");
        inf_kf4_store_s<true, false, FastFp32>(state_out_head_s, final_bf16, voff_state_elem, h);
    }
#else
    (void)args;
#endif
}

// ============================================================================
// 6. K-First TARGET_VERIFY All-BF16 (Values=8 -> 16 B dwordx4 = 64 B/row/wave, 0 B LDS)
//    Halves memory instruction count & Q/K/G overhead vs Values=4 on BF16 pools!
// ============================================================================
template <int WavesPerWg, bool FuseGate>
__global__ __launch_bounds__(64 * WavesPerWg, 2)
void kda_verify_kfirst_bf16_kernel(KdaInferArgs args) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    static_assert(WavesPerWg == 2 || WavesPerWg == 4);
    constexpr int kSplitsPerHead = 4 / WavesPerWg;
    const unsigned bidx = inf_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = inf_rfl_i32(args.num_query_heads);
    const int nvh = inf_rfl_i32(args.num_value_heads);
    const int bsz = inf_rfl_i32(args.batch_size);
    const int gqa = inf_rfl_i32(args.gqa_ratio);

    int split_wg = 0, head_block = 0;
    if constexpr (kSplitsPerHead == 1) {
        head_block = static_cast<int>(bidx);
    } else {
        split_wg = inf_rfl_i32(static_cast<int>(bidx & 1u));
        head_block = inf_rfl_i32(static_cast<int>(bidx >> 1u));
    }
    int b = 0, hv = 0, hq = 0;
    if (!inf_decode_head_block(head_block, bsz, nqh, nvh, gqa, b, hv, hq)) return;

    const int wave = inf_rfl_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    const int lane = inf_lane();
    const int klane = lane >> 2;
    const int vlane = lane & 3;
    const int split_wave = inf_rfl_i32(split_wg * WavesPerWg + wave);
    const int vcol = split_wave * 32 + vlane * 8;
    const std::uint32_t voff_state_elem = static_cast<std::uint32_t>((klane * 2) * 128 + vcol);
    const int tq = inf_rfl_i32(args.query_tokens);
    const std::uint32_t uflags = inf_rfl_u32(args.flags);

    std::int64_t pool_slot = -1, read_slot = -1;
    bool read_is_paged = true;
    if (!inf_resolve_read_slot(args, uflags, b, pool_slot, read_slot, read_is_paged)) {
        const InfU4Aligned4 z4u{0u, 0u, 0u, 0u};
        const InfU4Aligned4 z_u[8] = {z4u, z4u, z4u, z4u, z4u, z4u, z4u, z4u};
#pragma unroll 1
        for (int step = 0; step < tq; ++step) {
            const std::int64_t row = static_cast<std::int64_t>(b) * tq + step;
            const std::int64_t gh = row * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv);
            if (klane == 0) {
                void* const o_row_s = inf_sptr_mut(args.o_ptr, gh * 256LL);
                const std::uint32_t voff_o = static_cast<std::uint32_t>(vcol) << 1;
                asm volatile("global_store_dwordx4 %0, %1, %2 offset:0"
                             :: "v"(voff_o), "v"(z4u), "s"(o_row_s) : "memory");
            }
            if (args.inter_state_ptr != nullptr) {
                void* const inter_s = inf_sptr_mut(args.inter_state_ptr, (gh * 16384LL) << 1);
                inf_kf8_bf16_store_u4_s<true, false>(inter_s, voff_state_elem, z_u);
            }
        }
        return;
    }

    const bool has_init = (args.state_in_ptr != nullptr) && inf_has_init_seq(args.has_initial_state_ptr, b);
    const std::int64_t contig_stride = static_cast<std::int64_t>(nvh) * 16384LL;
    const std::int64_t read_stride = read_is_paged ? args.state_slot_stride : contig_stride;
    const std::int64_t read_head_off = read_slot * read_stride + static_cast<std::int64_t>(hv) * 16384LL;
    const void* const state_in_head_s = has_init
        ? inf_sptr_const(args.state_in_ptr, read_head_off << 1)
        : nullptr;
    void* const state_out_head_s =
        inf_resolve_write_head_s(args, uflags, b, hv, nvh, pool_slot, true);

    float neg_exp_a = 0.0f;
    InfF2 dt2{0.0f, 0.0f};
    inf_kf_load_head_gate_const<FuseGate>(args, hv, lane, uflags, neg_exp_a, dt2);
    if constexpr (FuseGate) {
        neg_exp_a = inf_vflt(neg_exp_a);
    }
    const std::uint32_t uflags_step =
        (args.lower_bound < 0.0f) ? uflags : (uflags & ~kInfSafeGate);
    const KdaStepScalars step_sc = inf_make_step_scalars_v<FuseGate>(args);

    const std::int64_t row_base = static_cast<std::int64_t>(b) * tq;
    const bool is_eagle = (args.parent_token_idx_ptr != nullptr);
    int parent_lane = -1;
    if (is_eagle && lane < tq) {
        const void* const p_s = inf_sptr_const(args.parent_token_idx_ptr, row_base * 4LL);
        const std::uint32_t voff_p = static_cast<std::uint32_t>(lane) << 2;
        int raw_p = -1;
        asm volatile("global_load_dword %0, %1, %2 offset:0\n\ts_waitcnt vmcnt(0)"
                     : "=&v"(raw_p) : "v"(voff_p), "s"(p_s) : "memory");
        parent_lane = (lane == 0 || raw_p < 0) ? -1 : raw_p;
    }

    const std::int64_t g_slot0 = row_base * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv);
    const char* q_cur = static_cast<const char*>(inf_sptr_const(
        args.q_ptr, (row_base * args.q_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* k_cur = static_cast<const char*>(inf_sptr_const(
        args.k_ptr, (row_base * args.k_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* v_cur = static_cast<const char*>(inf_sptr_const(
        args.v_ptr, (row_base * args.v_row_stride + static_cast<std::int64_t>(hv) * 128LL) * 2LL));
    const bool g_is_bf16 = FuseGate && ((uflags & kInfRawGateBf16) != 0u);
    const bool b_is_fp32 = (uflags & kInfBetaFp32) != 0u;
    const char* g_cur = static_cast<const char*>(inf_sptr_const(args.g_ptr, g_slot0 << (g_is_bf16 ? 8 : 9)));
    const char* b_cur = static_cast<const char*>(inf_sptr_const(args.beta_ptr, g_slot0 << (b_is_fp32 ? 2 : 1)));
    char* o_cur = static_cast<char*>(inf_sptr_mut(args.o_ptr, g_slot0 << 8));
    char* const inter_base = (args.inter_state_ptr != nullptr)
        ? static_cast<char*>(inf_sptr_mut(args.inter_state_ptr, g_slot0 << 15))
        : nullptr;
    const std::uint32_t q_step_b = inf_rfl_u32(static_cast<std::uint32_t>(args.q_row_stride << 1));
    const std::uint32_t k_step_b = inf_rfl_u32(static_cast<std::uint32_t>(args.k_row_stride << 1));
    const std::uint32_t v_step_b = inf_rfl_u32(static_cast<std::uint32_t>(args.v_row_stride << 1));
    const std::uint32_t inter_step_b = inf_rfl_u32(static_cast<std::uint32_t>(nvh) << 15u);

    InfF4 h_lo[8], h_hi[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        h_lo[r] = InfF4{0.0f, 0.0f, 0.0f, 0.0f};
        h_hi[r] = InfF4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    KdaKfStepRaw step_raw{};
    if (!is_eagle) {
        inf_kf_load_step_raw<FuseGate>(q_cur, k_cur, g_cur, b_cur, lane, uflags_step, step_raw);
    }

    int cur_state_token = -2;
#pragma unroll 1
    for (int step = 0; step < tq; ++step) {
        int parent_id = step - 1;
        if (is_eagle) {
            parent_id = __builtin_amdgcn_readlane(parent_lane, step);
            inf_kf_load_step_raw<FuseGate>(q_cur, k_cur, g_cur, b_cur, lane, uflags_step, step_raw);
        }

        // Unified BF16 state load (initial state or EAGLE parent branch): drain vmcnt(0) inside
        // the loading block before any SSA PHI copy at block exit, while keeping BF16 unpack after
        // inf_kf_finish_step_inputs (matching baseline 20w/CU VGPR peak).
        const void* load_src_s = nullptr;
        bool zero_h = false;
        if (parent_id != cur_state_token) {
            if (parent_id < 0) {
                if (state_in_head_s != nullptr) {
                    load_src_s = state_in_head_s;
                } else {
                    zero_h = true;
                }
            } else if (inter_base != nullptr && parent_id < step) {
                load_src_s = inf_sptr_const(
                    inter_base, static_cast<std::int64_t>(parent_id) * static_cast<std::int64_t>(inter_step_b));
            }
        }
        bool pending_u = false;
        if (load_src_s != nullptr) {
            const std::uint32_t voff = voff_state_elem << 1;
            const char* sb = static_cast<const char*>(load_src_s);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (p > 0) sb = static_cast<const char*>(inf_sptr_const(sb, 8192LL));
                asm volatile(
                    "global_load_dwordx4 %0, %2, %3 offset:0 glc\n\t"
                    "global_load_dwordx4 %1, %2, %3 offset:256 glc"
                    : "=&v"(h_lo[2 * p]), "=&v"(h_lo[2 * p + 1])
                    : "v"(voff), "s"(sb) : "memory");
            }
            inf_wait_h8_f4(h_lo);
            pending_u = true;
        } else if (__builtin_expect(zero_h, 0)) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                h_lo[r] = InfF4{0.0f, 0.0f, 0.0f, 0.0f};
                h_hi[r] = InfF4{0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        float q_k[8], k_k[8], a_k[8];
        float beta = 0.0f;
        inf_kf_finish_step_inputs<FuseGate>(
            step_raw, neg_exp_a, dt2, klane, uflags_step, step_sc, q_k, k_k, a_k, beta);

        if (pending_u) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const std::uint32_t w0 = __float_as_uint(h_lo[r][0]);
                const std::uint32_t w1 = __float_as_uint(h_lo[r][1]);
                const std::uint32_t w2 = __float_as_uint(h_lo[r][2]);
                const std::uint32_t w3 = __float_as_uint(h_lo[r][3]);
                const InfF2 x0 = inf_decode_bf16x2(w0);
                const InfF2 x1 = inf_decode_bf16x2(w1);
                const InfF2 x2 = inf_decode_bf16x2(w2);
                const InfF2 x3 = inf_decode_bf16x2(w3);
                h_lo[r] = InfF4{x0[0], x0[1], x1[0], x1[1]};
                h_hi[r] = InfF4{x2[0], x2[1], x3[0], x3[1]};
            }
        }

        const std::uint32_t voff_vo = static_cast<std::uint32_t>(vcol) << 1;
        InfU4Aligned4 vw{0u, 0u, 0u, 0u};
        asm volatile("global_load_dwordx4 %0, %1, %2 offset:0"
                     : "=&v"(vw) : "v"(voff_vo), "s"(v_cur) : "memory");

        InfF2 old0{0.0f, 0.0f}, old1{0.0f, 0.0f}, old2{0.0f, 0.0f}, old3{0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const InfF2 ar{a_k[r], a_k[r]};
            const InfF2 kr{k_k[r], k_k[r]};
            const InfF2 x0 = inf_pk_mul_f32(InfF2{h_lo[r][0], h_lo[r][1]}, ar);
            const InfF2 x1 = inf_pk_mul_f32(InfF2{h_lo[r][2], h_lo[r][3]}, ar);
            const InfF2 x2 = inf_pk_mul_f32(InfF2{h_hi[r][0], h_hi[r][1]}, ar);
            const InfF2 x3 = inf_pk_mul_f32(InfF2{h_hi[r][2], h_hi[r][3]}, ar);
            old0 = inf_pk_fma_f32(x0, kr, old0);
            old1 = inf_pk_fma_f32(x1, kr, old1);
            old2 = inf_pk_fma_f32(x2, kr, old2);
            old3 = inf_pk_fma_f32(x3, kr, old3);
            h_lo[r] = InfF4{x0[0], x0[1], x1[0], x1[1]};
            h_hi[r] = InfF4{x2[0], x2[1], x3[0], x3[1]};
        }
        inf_k16_sum_f4(old0, old1, lane);
        inf_k16_sum_f4(old2, old3, lane);

        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("" : "+v"(vw) :: "memory");
        const InfF2 v0 = inf_decode_bf16x2(vw[0]);
        const InfF2 v1 = inf_decode_bf16x2(vw[1]);
        const InfF2 v2 = inf_decode_bf16x2(vw[2]);
        const InfF2 v3 = inf_decode_bf16x2(vw[3]);
        const InfF2 d0{beta * (v0[0] - old0[0]), beta * (v0[1] - old0[1])};
        const InfF2 d1{beta * (v1[0] - old1[0]), beta * (v1[1] - old1[1])};
        const InfF2 d2{beta * (v2[0] - old2[0]), beta * (v2[1] - old2[1])};
        const InfF2 d3{beta * (v3[0] - old3[0]), beta * (v3[1] - old3[1])};

        InfF2 out0{0.0f, 0.0f}, out1{0.0f, 0.0f}, out2{0.0f, 0.0f}, out3{0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const InfF2 kr{k_k[r], k_k[r]};
            const InfF2 qr{q_k[r], q_k[r]};
            const InfF2 x0 = inf_pk_fma_f32(kr, d0, InfF2{h_lo[r][0], h_lo[r][1]});
            const InfF2 x1 = inf_pk_fma_f32(kr, d1, InfF2{h_lo[r][2], h_lo[r][3]});
            const InfF2 x2 = inf_pk_fma_f32(kr, d2, InfF2{h_hi[r][0], h_hi[r][1]});
            const InfF2 x3 = inf_pk_fma_f32(kr, d3, InfF2{h_hi[r][2], h_hi[r][3]});
            out0 = inf_pk_fma_f32(x0, qr, out0);
            out1 = inf_pk_fma_f32(x1, qr, out1);
            out2 = inf_pk_fma_f32(x2, qr, out2);
            out3 = inf_pk_fma_f32(x3, qr, out3);
            h_lo[r] = InfF4{x0[0], x0[1], x1[0], x1[1]};
            h_hi[r] = InfF4{x2[0], x2[1], x3[0], x3[1]};
        }
        inf_k16_sum_f4(out0, out1, lane);
        inf_k16_sum_f4(out2, out3, lane);

        if (klane == 0) {
            const InfU4Aligned4 ow{
                inf_pack_bf16x2_rne(out0[0], out0[1]),
                inf_pack_bf16x2_rne(out1[0], out1[1]),
                inf_pack_bf16x2_rne(out2[0], out2[1]),
                inf_pack_bf16x2_rne(out3[0], out3[1])};
            asm volatile("global_store_dwordx4 %0, %1, %2 offset:0"
                         :: "v"(voff_vo), "v"(ow), "s"(o_cur) : "memory");
        }

        q_cur = static_cast<const char*>(inf_sptr_const(q_cur, static_cast<std::int64_t>(q_step_b)));
        k_cur = static_cast<const char*>(inf_sptr_const(k_cur, static_cast<std::int64_t>(k_step_b)));
        v_cur = static_cast<const char*>(inf_sptr_const(v_cur, static_cast<std::int64_t>(v_step_b)));
        g_cur = static_cast<const char*>(inf_sptr_const(
            g_cur, static_cast<std::int64_t>(nvh) << (g_is_bf16 ? 8 : 9)));
        b_cur = static_cast<const char*>(inf_sptr_const(
            b_cur, static_cast<std::int64_t>(nvh) << (b_is_fp32 ? 2 : 1)));
        o_cur = static_cast<char*>(inf_sptr_mut(o_cur, static_cast<std::int64_t>(nvh) << 8));

        if (!is_eagle && (step + 1 < tq)) {
            inf_kf_load_step_raw<FuseGate>(q_cur, k_cur, g_cur, b_cur, lane, uflags_step, step_raw);
        }

        if (inter_base != nullptr) {
            void* const inter_dst_s = inf_sptr_mut(
                inter_base, static_cast<std::int64_t>(step) * static_cast<std::int64_t>(inter_step_b));
            if (is_eagle) {
                inf_kf8_bf16_store_f4_s<false, false>(inter_dst_s, voff_state_elem, h_lo, h_hi);
            } else {
                inf_kf8_bf16_store_f4_s<true, false>(inter_dst_s, voff_state_elem, h_lo, h_hi);
            }
        }
        cur_state_token = step;
    }

    if (state_out_head_s != nullptr) {
        inf_kf8_bf16_store_f4_s<true, false>(state_out_head_s, voff_state_elem, h_lo, h_hi);
    }
#else
    (void)args;
#endif
}

// ============================================================================
// 7. V-First TARGET_VERIFY (T_q=1..16, Chain + EAGLE Tree, 256 B native, 0 ds_bpermute, 0 B LDS)
// ============================================================================
template <bool FuseGate>
__global__ __launch_bounds__(256, 2)
void kda_verify_vfirst_kernel(KdaInferArgs args) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    const unsigned bidx = inf_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = inf_rfl_i32(args.num_query_heads);
    const int nvh = inf_rfl_i32(args.num_value_heads);
    const int bsz = inf_rfl_i32(args.batch_size);
    const int gqa = inf_rfl_i32(args.gqa_ratio);

    const int split = inf_rfl_i32(static_cast<int>(bidx & 3u));
    const int head_block = inf_rfl_i32(static_cast<int>(bidx >> 2u));
    int b = 0, hv = 0, hq = 0;
    if (!inf_decode_head_block(head_block, bsz, nqh, nvh, gqa, b, hv, hq)) return;

    const int wave = inf_rfl_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    const int lane = inf_lane();
    const int qwave = lane >> 4;
    const int lane16 = lane & 15;
    const int v_base = inf_rfl_i32(split * 32 + wave * 8);
    const int tq = inf_rfl_i32(args.query_tokens);
    const std::uint32_t uflags = inf_rfl_u32(args.flags);
    const bool inter_is_bf16 = (uflags & kInfInterBf16) != 0u;

    InfF2 h0[4], h1[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        h0[m] = InfF2{0.0f, 0.0f};
        h1[m] = InfF2{0.0f, 0.0f};
    }

    std::int64_t pool_slot = -1, read_slot = -1;
    bool read_is_paged = true;
    if (!inf_resolve_read_slot(args, uflags, b, pool_slot, read_slot, read_is_paged)) {
#pragma unroll 1
        for (int step = 0; step < tq; ++step) {
            const std::int64_t row = static_cast<std::int64_t>(b) * tq + step;
            const std::int64_t gh = row * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv);
            if (lane == 0) {
                char* const o_s = static_cast<char*>(inf_sptr_mut(args.o_ptr, (gh * 128LL + v_base) * 2LL));
                const std::uint32_t zp[4]{0u, 0u, 0u, 0u};
                inf_store_o_pairs_s<4>(o_s, zp);
            }
            if (args.inter_state_ptr != nullptr) {
                void* const inter_s = inf_sptr_mut(
                    args.inter_state_ptr, (gh * 16384LL) << (inter_is_bf16 ? 1 : 2));
                inf_vf2_store_tile_s<true, false>(inter_s, inter_is_bf16, v_base, qwave, lane16, h0, h1);
            }
        }
        return;
    }

    const bool has_init = (args.state_in_ptr != nullptr) && inf_has_init_seq(args.has_initial_state_ptr, b);
    const bool init_bf16 = (uflags & kInfInitBf16) != 0u;
    const bool final_bf16 = (uflags & kInfFinalBf16) != 0u;
    const std::int64_t contig_stride = static_cast<std::int64_t>(nvh) * 16384LL;
    const std::int64_t read_stride = read_is_paged ? args.state_slot_stride : contig_stride;
    const std::int64_t read_head_off = read_slot * read_stride + static_cast<std::int64_t>(hv) * 16384LL;
    const void* const state_in_head_s = has_init
        ? inf_sptr_const(args.state_in_ptr, read_head_off << (init_bf16 ? 1 : 2))
        : nullptr;
    void* const state_out_head_s =
        inf_resolve_write_head_s(args, uflags, b, hv, nvh, pool_slot, final_bf16);

    float neg_exp_a = 0.0f;
    InfF2 dt_v[4];
    inf_vf_load_head_gate_const<FuseGate>(args, hv, lane16, uflags, neg_exp_a, dt_v);
    if constexpr (FuseGate) {
        neg_exp_a = inf_vflt(neg_exp_a);
    }
    const std::uint32_t uflags_step =
        (args.lower_bound < 0.0f) ? uflags : (uflags & ~kInfSafeGate);
    const KdaStepScalars step_sc = inf_make_step_scalars_v<FuseGate>(args);

    const std::int64_t row_base = static_cast<std::int64_t>(b) * tq;
    const bool is_eagle = (args.parent_token_idx_ptr != nullptr);
    int parent_lane = -1;
    if (is_eagle && lane < tq) {
        const void* const p_s = inf_sptr_const(args.parent_token_idx_ptr, row_base * 4LL);
        const std::uint32_t voff_p = static_cast<std::uint32_t>(lane) << 2;
        int raw_p = -1;
        asm volatile("global_load_dword %0, %1, %2 offset:0\n\ts_waitcnt vmcnt(0)"
                     : "=&v"(raw_p) : "v"(voff_p), "s"(p_s) : "memory");
        parent_lane = (lane == 0 || raw_p < 0) ? -1 : raw_p;
    }

    // Pre-advance all head-base SGPR pointers ONCE outside the step loop so `args` is 100% dead!
    const bool g_is_bf16 = FuseGate && ((uflags & kInfRawGateBf16) != 0u);
    const bool b_is_fp32 = (uflags & kInfBetaFp32) != 0u;
    const std::int64_t g_slot0 = row_base * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv);
    const char* q_cur = static_cast<const char*>(inf_sptr_const(
        args.q_ptr, (row_base * args.q_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* k_cur = static_cast<const char*>(inf_sptr_const(
        args.k_ptr, (row_base * args.k_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* v_cur = static_cast<const char*>(inf_sptr_const(
        args.v_ptr, (row_base * args.v_row_stride + static_cast<std::int64_t>(hv) * 128LL + v_base) * 2LL));
    const char* g_cur = static_cast<const char*>(inf_sptr_const(args.g_ptr, g_slot0 << (g_is_bf16 ? 8 : 9)));
    const char* b_cur = static_cast<const char*>(inf_sptr_const(args.beta_ptr, g_slot0 << (b_is_fp32 ? 2 : 1)));
    char* o_cur = static_cast<char*>(inf_sptr_mut(args.o_ptr, (g_slot0 * 128LL + v_base) * 2LL));
    char* const inter_base = (args.inter_state_ptr != nullptr)
        ? static_cast<char*>(inf_sptr_mut(args.inter_state_ptr, g_slot0 << (inter_is_bf16 ? 15 : 16)))
        : nullptr;
    const std::uint32_t q_step_b = inf_rfl_u32(static_cast<std::uint32_t>(args.q_row_stride << 1));
    const std::uint32_t k_step_b = inf_rfl_u32(static_cast<std::uint32_t>(args.k_row_stride << 1));
    const std::uint32_t v_step_b = inf_rfl_u32(static_cast<std::uint32_t>(args.v_row_stride << 1));
    const std::uint32_t inter_step_b =
        inf_rfl_u32(static_cast<std::uint32_t>(nvh) << (inter_is_bf16 ? 15u : 16u));

    int cur_state_token = -2;
#pragma unroll 1
    for (int step = 0; step < tq; ++step) {
        int parent_id = step - 1;
        if (is_eagle) {
            parent_id = __builtin_amdgcn_readlane(parent_lane, step);
        }

        // Load tiny Q/K/G/beta + drain any prior inter_state stores before branch reload.
        KdaVfStepRaw step_raw;
        inf_vf_load_step_raw<FuseGate>(q_cur, k_cur, g_cur, b_cur, lane16, uflags_step, step_raw);

        if (parent_id != cur_state_token) {
            if (parent_id < 0) {
                if (state_in_head_s != nullptr) {
                    inf_vf2_load_tile_s<false, false>(state_in_head_s, init_bf16, v_base, qwave, lane16, h0, h1);
                } else {
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        h0[m] = InfF2{0.0f, 0.0f};
                        h1[m] = InfF2{0.0f, 0.0f};
                    }
                }
            } else if (inter_base != nullptr && parent_id < step) {
                const void* const p_src_s = inf_sptr_const(
                    inter_base, static_cast<std::int64_t>(parent_id) * static_cast<std::int64_t>(inter_step_b));
                inf_vf2_load_tile_s<true, false>(p_src_s, inter_is_bf16, v_base, qwave, lane16, h0, h1);
            }
        }

        InfF2 q_v[4], k_v[4], a_v[4];
        float beta = 0.0f;
        inf_vf_finish_step_inputs<FuseGate>(step_raw, neg_exp_a, dt_v, uflags_step, step_sc, q_v, k_v, a_v, beta);

        inf_vf2_step_compute(h0, h1, q_v, k_v, a_v, beta, v_cur, o_cur, qwave, lane);

        if (inter_base != nullptr) {
            void* const inter_dst_s = inf_sptr_mut(
                inter_base, static_cast<std::int64_t>(step) * static_cast<std::int64_t>(inter_step_b));
            if (is_eagle) {
                inf_vf2_store_tile_s<false, false>(inter_dst_s, inter_is_bf16, v_base, qwave, lane16, h0, h1);
            } else {
                inf_vf2_store_tile_s<true, false>(inter_dst_s, inter_is_bf16, v_base, qwave, lane16, h0, h1);
            }
        }

        q_cur = static_cast<const char*>(inf_sptr_const(q_cur, static_cast<std::int64_t>(q_step_b)));
        k_cur = static_cast<const char*>(inf_sptr_const(k_cur, static_cast<std::int64_t>(k_step_b)));
        v_cur = static_cast<const char*>(inf_sptr_const(v_cur, static_cast<std::int64_t>(v_step_b)));
        g_cur = static_cast<const char*>(inf_sptr_const(
            g_cur, static_cast<std::int64_t>(nvh) << (g_is_bf16 ? 8 : 9)));
        b_cur = static_cast<const char*>(inf_sptr_const(
            b_cur, static_cast<std::int64_t>(nvh) << (b_is_fp32 ? 2 : 1)));
        o_cur = static_cast<char*>(inf_sptr_mut(o_cur, static_cast<std::int64_t>(nvh) << 8));
        cur_state_token = step;
    }

    if (state_out_head_s != nullptr) {
        inf_vf2_store_tile_s<true, false>(state_out_head_s, final_bf16, v_base, qwave, lane16, h0, h1);
    }
#else
    (void)args;
#endif
}

// ============================================================================
// 8. Flagship Pure-FP32 Wide-Row K-First DECODE (VGroups = 4/8/16 -> 64/128/256 B/row)
//    - 1-wait startup batch, async H+V loads overlapped with 64-lane Q/K/G prep
//    - Double-buffered ds_bpermute (6 VGPRs for q2/k2/a2), streamed Pass-2 SLC stores
// ============================================================================
template <int VGroups, int WavesPerWg, bool FuseGate>
__global__ __launch_bounds__(64 * WavesPerWg, 2)
void kda_decode_kfirst_f32_wide_kernel(KdaInferArgs args) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    static_assert(VGroups == 4 || VGroups == 8 || VGroups == 16);
    constexpr int kWavesPerHead = 32 / VGroups;  // 8 (VG=4), 4 (VG=8), 2 (VG=16)
    static_assert(WavesPerWg >= 1 && WavesPerWg <= kWavesPerHead && (kWavesPerHead % WavesPerWg) == 0);
    constexpr int kSplitsPerHead = kWavesPerHead / WavesPerWg;
    constexpr int kVShift = (VGroups == 4) ? 2 : ((VGroups == 8) ? 3 : 4);
    constexpr int kVColsPerWave = VGroups * 4;

    const unsigned bidx = inf_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = inf_rfl_i32(args.num_query_heads);
    const int nvh = inf_rfl_i32(args.num_value_heads);
    const int bsz = inf_rfl_i32(args.batch_size);
    const int gqa = inf_rfl_i32(args.gqa_ratio);

    int split_wg = 0, head_block = 0;
    if constexpr (kSplitsPerHead == 1) {
        head_block = static_cast<int>(bidx);
    } else {
        split_wg = inf_rfl_i32(static_cast<int>(bidx & static_cast<unsigned>(kSplitsPerHead - 1)));
        head_block = inf_rfl_i32(static_cast<int>(bidx / static_cast<unsigned>(kSplitsPerHead)));
    }
    int b = 0, hv = 0, hq = 0;
    if (!inf_decode_head_block(head_block, bsz, nqh, nvh, gqa, b, hv, hq)) return;

    int wave = 0;
    if constexpr (WavesPerWg > 1) {
        wave = inf_rfl_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    }
    const int lane = inf_lane();
    const int klane = lane >> kVShift;
    const int vlane = lane & (VGroups - 1);
    const int split_wave = inf_rfl_i32(split_wg * WavesPerWg + wave);
    const int vcol = split_wave * kVColsPerWave + vlane * 4;
    const std::uint32_t voff_state_bytes = static_cast<std::uint32_t>(((klane * 2) * 128 + vcol) << 2);
    const std::uint32_t uflags = inf_rfl_u32(args.flags);

    const std::int64_t g_slot = static_cast<std::int64_t>(b) * nvh + hv;
    char* const o_row_s = static_cast<char*>(inf_sptr_mut(args.o_ptr, g_slot * 256LL));
    const char* const q_row_s = static_cast<const char*>(inf_sptr_const(
        args.q_ptr, (static_cast<std::int64_t>(b) * args.q_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* const k_row_s = static_cast<const char*>(inf_sptr_const(
        args.k_ptr, (static_cast<std::int64_t>(b) * args.k_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* const v_row_s = static_cast<const char*>(inf_sptr_const(
        args.v_ptr, (static_cast<std::int64_t>(b) * args.v_row_stride + static_cast<std::int64_t>(hv) * 128LL) * 2LL));
    const bool g_is_bf16 = FuseGate && ((uflags & kInfRawGateBf16) != 0u);
    const bool b_is_fp32 = (uflags & kInfBetaFp32) != 0u;
    const char* const g_row_s = static_cast<const char*>(inf_sptr_const(args.g_ptr, g_slot << (g_is_bf16 ? 8 : 9)));
    const char* const b_s = static_cast<const char*>(inf_sptr_const(args.beta_ptr, g_slot << (b_is_fp32 ? 2 : 1)));

    const std::uint32_t voff_vo = static_cast<std::uint32_t>(vcol) << 1;
    Kda64StartupOut st{};
    // For VG=16, defer tiny L2-hot V load to right before K-reduction (0 VGPR overlap with Pass-1!).
    constexpr int kStartupVMode = (VGroups == 16) ? 0 : 2;
    inf_64_load_startup_and_step0<FuseGate, kStartupVMode, true>(
        args, b, hv, nvh, lane, uflags, q_row_s, k_row_s, g_row_s, b_s, st, v_row_s, voff_vo);
    if (!st.slot_valid) {
        if (klane == 0) {
            const InfU2Aligned4 z2{0u, 0u};
            asm volatile("global_store_dwordx2 %0, %1, %2 offset:0"
                         :: "v"(voff_vo), "v"(z2), "s"(o_row_s) : "memory");
        }
        return;
    }

    // Issue async streaming glc+slc H loads IMMEDIATELY (2-stage pipelined 16+16 on VG=16 to avoid
    // VMEM FIFO stall & overlap Stage-1 RTT with Pass-1 p=0..7!). Separate cold !has_init branch
    // eliminates 64 hoisted v_mov_b64 zero-fills on the hot has_init==true path!
    InfF4 h[2 * VGroups];
    constexpr int kZeroInit0 = (VGroups == 16) ? 16 : (2 * VGroups);
    inf_undef_f4_slice<0, kZeroInit0>(h);
    const void* state_in_head_s = nullptr;
    if (__builtin_expect(st.has_init, 1)) {
        const std::int64_t contig_stride = static_cast<std::int64_t>(nvh) * 16384LL;
        const std::int64_t read_stride = st.read_is_paged ? args.state_slot_stride : contig_stride;
        const std::int64_t read_head_off = st.read_slot * read_stride + static_cast<std::int64_t>(hv) * 16384LL;
        state_in_head_s = inf_sptr_const(args.state_in_ptr, read_head_off << 2);
        if constexpr (VGroups == 16) {
            inf_kf_wide_start_load_slice_f32<16, 0, 8, true, true>(state_in_head_s, voff_state_bytes, h);
        } else {
            inf_kf_wide_start_load_f32<VGroups, true, true>(state_in_head_s, voff_state_bytes, h);
        }
    }
    if (__builtin_expect(!st.has_init, 0)) {
        inf_zero_f4_slice_cold<0, kZeroInit0>(h);
    }

    inf_64_finish_deferred_meta<FuseGate>(args, b, hv, nvh, uflags, st);

    InfF2 q2, k2, a2;
    float beta = 0.0f;
    const std::uint32_t uflags_step =
        (args.lower_bound < 0.0f) ? uflags : (uflags & ~kInfSafeGate);
    const KdaStepScalars step_sc = inf_make_step_scalars_s(args);
    inf_64_compute_qka<FuseGate>(st.step0, st.neg_exp_a, st.dt2, uflags_step, step_sc, q2, k2, a2, beta);

    if constexpr (VGroups == 16) {
        inf_undef_f4_slice<16, 16>(h);
        if (__builtin_expect(st.has_init, 1)) {
            inf_wait_f4_slice<0, 16>(h);
            // Stage 1: issue h[16..31] (16 loads, p=8..15) overlapped with Pass-1 p=0..7!
            inf_kf_wide_start_load_slice_f32<16, 8, 16, true, true>(state_in_head_s, voff_state_bytes, h);
        }
        if (__builtin_expect(!st.has_init, 0)) {
            inf_zero_f4_slice_cold<16, 16>(h);
        }
        // Derive addr, lane, klane, vcol purely from voff_state_bytes (bits [11:10]=klane, [8:4]=vcol/4)
        // so ZERO extra index VGPRs stay live across Pass 1 -> <= 152 VGPR (20 w/CU, +25% occupancy!).
        std::uint32_t voff_sb = voff_state_bytes;
        asm volatile("" : "+v"(voff_sb));
        std::uint32_t addr = (voff_sb >> 10u) << 2u;
        asm volatile("" : "+v"(addr));
        InfF2 old_lo{0.0f, 0.0f}, old_hi{0.0f, 0.0f};
        inf_kf_wide_pass1_slice<16, 0, 8, true>(h, k2, a2, addr, old_lo, old_hi);
        if (__builtin_expect(st.has_init, 1)) {
            inf_wait_f4_slice<16, 16>(h);
        }
        inf_kf_wide_pass1_slice<16, 8, 16, true>(h, k2, a2, addr, old_lo, old_hi);
        asm volatile("" : "+v"(voff_sb));
        const int klane_p2 = static_cast<int>(voff_sb >> 10u);
        const int vlane_p2 = static_cast<int>((voff_sb >> 4u) & 15u);
        const int lane_p2 = (klane_p2 << 4) | vlane_p2;
        const int vcol_p2 = static_cast<int>((voff_sb & 511u) >> 2u);
        inf_kf_wide_finish_step<16, true, true>(
            h, q2, k2, beta, old_lo, old_hi, InfU2Aligned4{0u, 0u}, false,
            v_row_s, o_row_s, st.state_out_head_s, voff_sb, vcol_p2, klane_p2, lane_p2);
    } else {
        if (__builtin_expect(st.has_init, 1)) {
            inf_wait_f4_arr<2 * VGroups>(h);
        }
        inf_kf_wide_step_compute<VGroups, true>(
            h, q2, k2, a2, beta, st.step0.v_x2, true, v_row_s, o_row_s,
            st.state_out_head_s, voff_state_bytes, vcol, klane, lane);
    }
#else
    (void)args;
#endif
}

// ============================================================================
// 9. Flagship Pure-FP32 Half-Wave V-First DECODE (1024 B contiguous bursts, 0 B LDS!)
//    - 32 lanes/V-row (lane32*16 = 512 B/row, 0 cache-line holes!)
//    - 64-lane Q/K/G compute (4x fewer transcendentals/wave) + SV=1..8 (up to 16x fewer/head!)
//    - 1-wait startup batch, 1-VGPR coalesced V-load, async H+V overlapped with prep
// ============================================================================
template <int SplitV, bool FuseGate>
__global__ __launch_bounds__(256, 2)
void kda_decode_vfirst_f32_fast_kernel(KdaInferArgs args) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    static_assert(SplitV == 1 || SplitV == 2 || SplitV == 4 || SplitV == 8);
    constexpr int kRowsPerWg = 128 / SplitV;
    constexpr int kRowsPerWave = kRowsPerWg / 4;   // 32 (SV=1), 16 (SV=2), 8 (SV=4), 4 (SV=8)
    constexpr int kPairs = kRowsPerWave / 2;       // 16 (SV=1),  8 (SV=2), 4 (SV=4), 2 (SV=8)

    const unsigned bidx = inf_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = inf_rfl_i32(args.num_query_heads);
    const int nvh = inf_rfl_i32(args.num_value_heads);
    const int bsz = inf_rfl_i32(args.batch_size);
    const int gqa = inf_rfl_i32(args.gqa_ratio);

    int split_idx = 0, head_block = 0;
    if constexpr (SplitV == 1) {
        head_block = static_cast<int>(bidx);
    } else {
        split_idx = inf_rfl_i32(static_cast<int>(bidx & static_cast<unsigned>(SplitV - 1)));
        head_block = inf_rfl_i32(static_cast<int>(bidx / static_cast<unsigned>(SplitV)));
    }
    int b = 0, hv = 0, hq = 0;
    if (!inf_decode_head_block(head_block, bsz, nqh, nvh, gqa, b, hv, hq)) return;

    const int wave = inf_rfl_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    const int lane = inf_lane();
    const int half = lane >> 5;
    const int lane32 = lane & 31;
    const int row_base = inf_rfl_i32(split_idx * kRowsPerWg + wave * kRowsPerWave);
    const std::uint32_t voff_h = static_cast<std::uint32_t>(half * 512 + lane32 * 16);
    const std::uint32_t uflags = inf_rfl_u32(args.flags);

    const std::int64_t g_slot = static_cast<std::int64_t>(b) * nvh + hv;
    char* const o_row_s = static_cast<char*>(inf_sptr_mut(args.o_ptr, (g_slot * 128LL + row_base) * 2LL));
    const char* const q_row_s = static_cast<const char*>(inf_sptr_const(
        args.q_ptr, (static_cast<std::int64_t>(b) * args.q_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* const k_row_s = static_cast<const char*>(inf_sptr_const(
        args.k_ptr, (static_cast<std::int64_t>(b) * args.k_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* const v_row_s = static_cast<const char*>(inf_sptr_const(
        args.v_ptr, (static_cast<std::int64_t>(b) * args.v_row_stride + static_cast<std::int64_t>(hv) * 128LL + row_base) * 2LL));
    const bool g_is_bf16 = FuseGate && ((uflags & kInfRawGateBf16) != 0u);
    const bool b_is_fp32 = (uflags & kInfBetaFp32) != 0u;
    const char* const g_row_s = static_cast<const char*>(inf_sptr_const(args.g_ptr, g_slot << (g_is_bf16 ? 8 : 9)));
    const char* const b_s = static_cast<const char*>(inf_sptr_const(args.beta_ptr, g_slot << (b_is_fp32 ? 2 : 1)));

    const std::uint32_t voff_v = static_cast<std::uint32_t>(lane & (kPairs - 1)) << 2;
    Kda64StartupOut st{};
    inf_64_load_startup_and_step0<FuseGate, 1, true>(
        args, b, hv, nvh, lane, uflags, q_row_s, k_row_s, g_row_s, b_s, st, v_row_s, voff_v);
    if (!st.slot_valid) {
        if (lane == 0) {
            std::uint32_t zp[kPairs]{};
            inf_store_o_pairs_s<kPairs>(o_row_s, zp);
        }
        return;
    }

    // Issue ALL contiguous 1024 B streaming glc+slc H loads IMMEDIATELY (cold !has_init branch
    // eliminates hoisted v_mov_b64 zero-fills on the hot has_init==true path!).
    InfF4 h[kPairs];
    inf_undef_f4_slice<0, kPairs>(h);
    if (__builtin_expect(st.has_init, 1)) {
        const std::int64_t contig_stride = static_cast<std::int64_t>(nvh) * 16384LL;
        const std::int64_t read_stride = st.read_is_paged ? args.state_slot_stride : contig_stride;
        const std::int64_t read_row_off =
            st.read_slot * read_stride + static_cast<std::int64_t>(hv) * 16384LL +
            static_cast<std::int64_t>(row_base) * 128LL;
        const void* const st_row_s = inf_sptr_const(args.state_in_ptr, read_row_off << 2);
        inf_vf_hw_start_load_f32<kPairs, true, true>(st_row_s, voff_h, h);
    }
    if (__builtin_expect(!st.has_init, 0)) {
        inf_zero_f4_slice_cold<0, kPairs>(h);
    }

    inf_64_finish_deferred_meta<FuseGate>(args, b, hv, nvh, uflags, st);

    InfF2 q2, k2, a2;
    float beta = 0.0f;
    const std::uint32_t uflags_step =
        (args.lower_bound < 0.0f) ? uflags : (uflags & ~kInfSafeGate);
    const KdaStepScalars step_sc = inf_make_step_scalars_s(args);
    inf_64_compute_qka<FuseGate>(st.step0, st.neg_exp_a, st.dt2, uflags_step, step_sc, q2, k2, a2, beta);

    InfF2 q_lo, q_hi, k_lo, k_hi, a_lo, a_hi;
    inf_64_to_hw32_qka(q2, k2, a2, lane32, q_lo, q_hi, k_lo, k_hi, a_lo, a_hi);

    if (st.has_init) {
        inf_wait_f4_arr<kPairs>(h);
    }

    const std::uint32_t v_word = st.step0.v_x1;
    void* const dst_row_s = (st.state_out_head_s != nullptr)
        ? inf_sptr_mut(st.state_out_head_s, static_cast<std::int64_t>(row_base) * 512LL)
        : nullptr;

    if constexpr (kPairs == 16) {
        inf_vf_hw_compute_group<4, 0, true>(
            h + 0, v_word, dst_row_s, voff_h, o_row_s,
            q_lo, q_hi, k_lo, k_hi, a_lo, a_hi, beta, lane);
        __builtin_amdgcn_sched_barrier(0);
        inf_vf_hw_compute_group<4, 4, true>(
            h + 4, v_word, (dst_row_s != nullptr) ? inf_sptr_mut(dst_row_s, 4096LL) : nullptr, voff_h,
            static_cast<char*>(inf_sptr_mut(o_row_s, 16LL)),
            q_lo, q_hi, k_lo, k_hi, a_lo, a_hi, beta, lane);
        __builtin_amdgcn_sched_barrier(0);
        inf_vf_hw_compute_group<4, 8, true>(
            h + 8, v_word, (dst_row_s != nullptr) ? inf_sptr_mut(dst_row_s, 8192LL) : nullptr, voff_h,
            static_cast<char*>(inf_sptr_mut(o_row_s, 32LL)),
            q_lo, q_hi, k_lo, k_hi, a_lo, a_hi, beta, lane);
        __builtin_amdgcn_sched_barrier(0);
        inf_vf_hw_compute_group<4, 12, true>(
            h + 12, v_word, (dst_row_s != nullptr) ? inf_sptr_mut(dst_row_s, 12288LL) : nullptr, voff_h,
            static_cast<char*>(inf_sptr_mut(o_row_s, 48LL)),
            q_lo, q_hi, k_lo, k_hi, a_lo, a_hi, beta, lane);
    } else if constexpr (kPairs == 8) {
        // 2 x 4-pair groups -> keeps VGPRs <= 60 (40 w/CU!) & overlaps first 4 slc stores with group 1!
        inf_vf_hw_compute_group<4, 0, true>(
            h + 0, v_word, dst_row_s, voff_h, o_row_s,
            q_lo, q_hi, k_lo, k_hi, a_lo, a_hi, beta, lane);
        __builtin_amdgcn_sched_barrier(0);
        void* const dst_row1_s = (dst_row_s != nullptr) ? inf_sptr_mut(dst_row_s, 4096LL) : nullptr;
        char* const o_row1_s = static_cast<char*>(inf_sptr_mut(o_row_s, 16LL));
        inf_vf_hw_compute_group<4, 4, true>(
            h + 4, v_word, dst_row1_s, voff_h, o_row1_s,
            q_lo, q_hi, k_lo, k_hi, a_lo, a_hi, beta, lane);
    } else {
        inf_vf_hw_compute_group<kPairs, 0, true>(
            h, v_word, dst_row_s, voff_h, o_row_s,
            q_lo, q_hi, k_lo, k_hi, a_lo, a_hi, beta, lane);
    }
#else
    (void)args;
#endif
}

// ============================================================================
// 10. Flagship Pure-FP32 Wide-Row K-First TARGET_VERIFY (Chain + EAGLE, 0 B LDS!)
//     - Pre-loads step+1 Q/K/G/beta BEFORE inter_state[step] slc stores on linear chain
//       -> eliminates vmcnt(0) store-drain stall between steps!
// ============================================================================
template <int VGroups, int WavesPerWg, bool FuseGate>
__global__ __launch_bounds__(64 * WavesPerWg, 2)
void kda_verify_kfirst_f32_wide_kernel(KdaInferArgs args) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    static_assert(VGroups == 4 || VGroups == 8 || VGroups == 16);
    constexpr int kWavesPerHead = 32 / VGroups;
    static_assert(WavesPerWg >= 1 && WavesPerWg <= kWavesPerHead && (kWavesPerHead % WavesPerWg) == 0);
    constexpr int kSplitsPerHead = kWavesPerHead / WavesPerWg;
    constexpr int kVShift = (VGroups == 4) ? 2 : ((VGroups == 8) ? 3 : 4);
    constexpr int kVColsPerWave = VGroups * 4;

    const unsigned bidx = inf_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = inf_rfl_i32(args.num_query_heads);
    const int nvh = inf_rfl_i32(args.num_value_heads);
    const int bsz = inf_rfl_i32(args.batch_size);
    const int gqa = inf_rfl_i32(args.gqa_ratio);

    int split_wg = 0, head_block = 0;
    if constexpr (kSplitsPerHead == 1) {
        head_block = static_cast<int>(bidx);
    } else {
        split_wg = inf_rfl_i32(static_cast<int>(bidx & static_cast<unsigned>(kSplitsPerHead - 1)));
        head_block = inf_rfl_i32(static_cast<int>(bidx / static_cast<unsigned>(kSplitsPerHead)));
    }
    int b = 0, hv = 0, hq = 0;
    if (!inf_decode_head_block(head_block, bsz, nqh, nvh, gqa, b, hv, hq)) return;

    int wave = 0;
    if constexpr (WavesPerWg > 1) {
        wave = inf_rfl_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    }
    const int lane = inf_lane();
    const int klane = lane >> kVShift;
    const int vlane = lane & (VGroups - 1);
    const int split_wave = inf_rfl_i32(split_wg * WavesPerWg + wave);
    const int vcol = split_wave * kVColsPerWave + vlane * 4;
    const std::uint32_t voff_state_bytes = static_cast<std::uint32_t>(((klane * 2) * 128 + vcol) << 2);
    const int tq = inf_rfl_i32(args.query_tokens);
    const std::uint32_t uflags = inf_rfl_u32(args.flags);

    const std::int64_t row_base = static_cast<std::int64_t>(b) * tq;
    const std::int64_t g_slot0 = row_base * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv);
    const char* q_cur = static_cast<const char*>(inf_sptr_const(
        args.q_ptr, (row_base * args.q_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* k_cur = static_cast<const char*>(inf_sptr_const(
        args.k_ptr, (row_base * args.k_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* v_cur = static_cast<const char*>(inf_sptr_const(
        args.v_ptr, (row_base * args.v_row_stride + static_cast<std::int64_t>(hv) * 128LL) * 2LL));
    const bool g_is_bf16 = FuseGate && ((uflags & kInfRawGateBf16) != 0u);
    const bool b_is_fp32 = (uflags & kInfBetaFp32) != 0u;
    const char* g_cur = static_cast<const char*>(inf_sptr_const(args.g_ptr, g_slot0 << (g_is_bf16 ? 8 : 9)));
    const char* b_cur = static_cast<const char*>(inf_sptr_const(args.beta_ptr, g_slot0 << (b_is_fp32 ? 2 : 1)));
    char* o_cur = static_cast<char*>(inf_sptr_mut(args.o_ptr, g_slot0 << 8));
    char* const inter_base = (args.inter_state_ptr != nullptr)
        ? static_cast<char*>(inf_sptr_mut(args.inter_state_ptr, g_slot0 << 16))
        : nullptr;

    const std::uint32_t voff_vo = static_cast<std::uint32_t>(vcol) << 1;
    Kda64StartupOut st{};
    inf_64_load_startup_and_step0<FuseGate, 2>(
        args, b, hv, nvh, lane, uflags, q_cur, k_cur, g_cur, b_cur, st, v_cur, voff_vo);

    InfF4 h[2 * VGroups];
#pragma unroll
    for (int r = 0; r < 2 * VGroups; ++r) h[r] = InfF4{0.0f, 0.0f, 0.0f, 0.0f};

    if (!st.slot_valid) {
        const std::uint32_t inter_step_b_z = inf_rfl_u32(static_cast<std::uint32_t>(nvh) << 16u);
#pragma unroll 1
        for (int step = 0; step < tq; ++step) {
            if (klane == 0) {
                const std::uint32_t voff_o = static_cast<std::uint32_t>(vcol) << 1;
                const InfU2Aligned4 z2{0u, 0u};
                asm volatile("global_store_dwordx2 %0, %1, %2 offset:0"
                             :: "v"(voff_o), "v"(z2), "s"(o_cur) : "memory");
            }
            if (inter_base != nullptr) {
                void* const inter_s = inf_sptr_mut(
                    inter_base, static_cast<std::int64_t>(step) * static_cast<std::int64_t>(inter_step_b_z));
                inf_kf_wide_store_f32<VGroups, true>(inter_s, voff_state_bytes, h);
            }
            o_cur = static_cast<char*>(inf_sptr_mut(o_cur, static_cast<std::int64_t>(nvh) << 8));
        }
        return;
    }

    const std::int64_t contig_stride = static_cast<std::int64_t>(nvh) * 16384LL;
    const std::int64_t read_stride = st.read_is_paged ? args.state_slot_stride : contig_stride;
    const std::int64_t read_head_off = st.read_slot * read_stride + static_cast<std::int64_t>(hv) * 16384LL;
    const void* const state_in_head_s = st.has_init
        ? inf_sptr_const(args.state_in_ptr, read_head_off << 2)
        : nullptr;
    void* const state_out_head_s = st.state_out_head_s;

    float neg_exp_a = st.neg_exp_a;
    const InfF2 dt2 = st.dt2;
    if constexpr (FuseGate) {
        neg_exp_a = inf_vflt(neg_exp_a);
    }
    const std::uint32_t uflags_step =
        (args.lower_bound < 0.0f) ? uflags : (uflags & ~kInfSafeGate);
    const KdaStepScalars step_sc = inf_make_step_scalars_v<FuseGate>(args);

    const bool is_eagle = (args.parent_token_idx_ptr != nullptr);
    int parent_lane = -1;
    if (is_eagle && lane < tq) {
        const void* const p_s = inf_sptr_const(args.parent_token_idx_ptr, row_base * 4LL);
        const std::uint32_t voff_p = static_cast<std::uint32_t>(lane) << 2;
        int raw_p = -1;
        asm volatile("global_load_dword %0, %1, %2 offset:0\n\ts_waitcnt vmcnt(0)"
                     : "=&v"(raw_p) : "v"(voff_p), "s"(p_s) : "memory");
        parent_lane = (lane == 0 || raw_p < 0) ? -1 : raw_p;
    }

    const std::uint32_t q_step_b = inf_rfl_u32(static_cast<std::uint32_t>(args.q_row_stride << 1));
    const std::uint32_t k_step_b = inf_rfl_u32(static_cast<std::uint32_t>(args.k_row_stride << 1));
    const std::uint32_t v_step_b = inf_rfl_u32(static_cast<std::uint32_t>(args.v_row_stride << 1));
    const std::uint32_t inter_step_b = inf_rfl_u32(static_cast<std::uint32_t>(nvh) << 16u);

    KdaKfStepRaw step_raw = st.step0;
    int cur_state_token = -2;
#pragma unroll 1
    for (int step = 0; step < tq; ++step) {
        int parent_id = step - 1;
        if (is_eagle) {
            parent_id = __builtin_amdgcn_readlane(parent_lane, step);
            if (step > 0) {
                inf_kf_load_step_raw<FuseGate, 2>(
                    q_cur, k_cur, g_cur, b_cur, lane, uflags_step, step_raw, v_cur, voff_vo);
            }
        }

        bool pending_h = false;
        if (parent_id != cur_state_token) {
            if (parent_id < 0) {
                if (state_in_head_s != nullptr) {
                    if (is_eagle) {
                        inf_kf_wide_start_load_f32<VGroups, false, false>(state_in_head_s, voff_state_bytes, h);
                    } else {
                        inf_kf_wide_start_load_f32<VGroups, true, true>(state_in_head_s, voff_state_bytes, h);
                    }
                    pending_h = true;
                } else {
#pragma unroll
                    for (int r = 0; r < 2 * VGroups; ++r) h[r] = InfF4{0.0f, 0.0f, 0.0f, 0.0f};
                }
            } else if (inter_base != nullptr && parent_id < step) {
                const void* const p_src_s = inf_sptr_const(
                    inter_base, static_cast<std::int64_t>(parent_id) * static_cast<std::int64_t>(inter_step_b));
                inf_kf_wide_start_load_f32<VGroups, true, false>(p_src_s, voff_state_bytes, h);
                pending_h = true;
            }
        }

        InfF2 q2, k2, a2;
        float beta = 0.0f;
        inf_64_compute_qka<FuseGate>(step_raw, neg_exp_a, dt2, uflags_step, step_sc, q2, k2, a2, beta);

        if (pending_h) {
            inf_wait_f4_arr<2 * VGroups>(h);
        }

        inf_kf_wide_step_compute<VGroups, false>(
            h, q2, k2, a2, beta, step_raw.v_x2, true,
            v_cur, o_cur, nullptr, voff_state_bytes, vcol, klane, lane);

        q_cur = static_cast<const char*>(inf_sptr_const(q_cur, static_cast<std::int64_t>(q_step_b)));
        k_cur = static_cast<const char*>(inf_sptr_const(k_cur, static_cast<std::int64_t>(k_step_b)));
        v_cur = static_cast<const char*>(inf_sptr_const(v_cur, static_cast<std::int64_t>(v_step_b)));
        g_cur = static_cast<const char*>(inf_sptr_const(
            g_cur, static_cast<std::int64_t>(nvh) << (g_is_bf16 ? 8 : 9)));
        b_cur = static_cast<const char*>(inf_sptr_const(
            b_cur, static_cast<std::int64_t>(nvh) << (b_is_fp32 ? 2 : 1)));
        o_cur = static_cast<char*>(inf_sptr_mut(o_cur, static_cast<std::int64_t>(nvh) << 8));

        // Linear chain: preload next step's tiny L2-hot Q/K/G/beta/V BEFORE issuing inter_state[step] slc stores!
        if (!is_eagle && (step + 1 < tq)) {
            inf_kf_load_step_raw<FuseGate, 2>(
                q_cur, k_cur, g_cur, b_cur, lane, uflags_step, step_raw, v_cur, voff_vo);
        }

        if (inter_base != nullptr) {
            void* const inter_dst_s = inf_sptr_mut(
                inter_base, static_cast<std::int64_t>(step) * static_cast<std::int64_t>(inter_step_b));
            if constexpr (WavesPerWg > 1) {
                asm volatile("s_barrier" ::: "memory");
            }
            if (is_eagle) {
                inf_kf_wide_store_f32<VGroups, false>(inter_dst_s, voff_state_bytes, h);
            } else {
                inf_kf_wide_store_f32<VGroups, true>(inter_dst_s, voff_state_bytes, h);
            }
        }
        cur_state_token = step;
    }

    if (state_out_head_s != nullptr) {
        if constexpr (WavesPerWg > 1) {
            asm volatile("s_barrier" ::: "memory");
        }
        inf_kf_wide_store_f32<VGroups, true>(state_out_head_s, voff_state_bytes, h);
    }
#else
    (void)args;
#endif
}

// ============================================================================
// 11. Flagship Pure-FP32 Half-Wave V-First TARGET_VERIFY (1024 B bursts, Chain + EAGLE!)
//     - 32 lanes/V-row (lane32*16 = 512 B/row, 0 cache-line holes!)
//     - 64-lane Q/K/G compute (4x fewer transcendentals/wave) + SV=1/2/4 (up to 16x fewer/head!)
//     - Linear chain preloads next step's Q/K/G/beta/V BEFORE inter_state[step] slc stores!
// ============================================================================
template <int SplitV, bool FuseGate>
__global__ __launch_bounds__(256, 2)
void kda_verify_vfirst_f32_fast_kernel(KdaInferArgs args) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    static_assert(SplitV == 1 || SplitV == 2 || SplitV == 4);
    constexpr int kRowsPerWg = 128 / SplitV;
    constexpr int kRowsPerWave = kRowsPerWg / 4;   // 32 (SV=1), 16 (SV=2), 8 (SV=4)
    constexpr int kPairs = kRowsPerWave / 2;       // 16 (SV=1),  8 (SV=2), 4 (SV=4)

    const unsigned bidx = inf_rfl_u32(static_cast<unsigned>(blockIdx.x));
    const int nqh = inf_rfl_i32(args.num_query_heads);
    const int nvh = inf_rfl_i32(args.num_value_heads);
    const int bsz = inf_rfl_i32(args.batch_size);
    const int gqa = inf_rfl_i32(args.gqa_ratio);

    int split_idx = 0, head_block = 0;
    if constexpr (SplitV == 1) {
        head_block = static_cast<int>(bidx);
    } else {
        split_idx = inf_rfl_i32(static_cast<int>(bidx & static_cast<unsigned>(SplitV - 1)));
        head_block = inf_rfl_i32(static_cast<int>(bidx / static_cast<unsigned>(SplitV)));
    }
    int b = 0, hv = 0, hq = 0;
    if (!inf_decode_head_block(head_block, bsz, nqh, nvh, gqa, b, hv, hq)) return;

    const int wave = inf_rfl_i32(static_cast<int>(static_cast<unsigned>(threadIdx.x) >> 6u));
    const int lane = inf_lane();
    const int half = lane >> 5;
    const int lane32 = lane & 31;
    const int row_base = inf_rfl_i32(split_idx * kRowsPerWg + wave * kRowsPerWave);
    const std::uint32_t voff_h = static_cast<std::uint32_t>(half * 512 + lane32 * 16);
    const std::uint32_t voff_v = static_cast<std::uint32_t>(lane & (kPairs - 1)) << 2;
    const int tq = inf_rfl_i32(args.query_tokens);
    const std::uint32_t uflags = inf_rfl_u32(args.flags);

    const std::int64_t tok_base = static_cast<std::int64_t>(b) * tq;
    const std::int64_t g_slot0 = tok_base * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv);
    const char* q_cur = static_cast<const char*>(inf_sptr_const(
        args.q_ptr, (tok_base * args.q_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* k_cur = static_cast<const char*>(inf_sptr_const(
        args.k_ptr, (tok_base * args.k_row_stride + static_cast<std::int64_t>(hq) * 128LL) * 2LL));
    const char* v_cur = static_cast<const char*>(inf_sptr_const(
        args.v_ptr, (tok_base * args.v_row_stride + static_cast<std::int64_t>(hv) * 128LL + row_base) * 2LL));
    const bool g_is_bf16 = FuseGate && ((uflags & kInfRawGateBf16) != 0u);
    const bool b_is_fp32 = (uflags & kInfBetaFp32) != 0u;
    const char* g_cur = static_cast<const char*>(inf_sptr_const(args.g_ptr, g_slot0 << (g_is_bf16 ? 8 : 9)));
    const char* b_cur = static_cast<const char*>(inf_sptr_const(args.beta_ptr, g_slot0 << (b_is_fp32 ? 2 : 1)));
    char* o_cur = static_cast<char*>(inf_sptr_mut(args.o_ptr, (g_slot0 * 128LL + row_base) * 2LL));
    char* const inter_row_base = (args.inter_state_ptr != nullptr)
        ? static_cast<char*>(inf_sptr_mut(
              args.inter_state_ptr, (g_slot0 * 16384LL + static_cast<std::int64_t>(row_base) * 128LL) << 2))
        : nullptr;

    Kda64StartupOut st{};
    inf_64_load_startup_and_step0<FuseGate, 1>(
        args, b, hv, nvh, lane, uflags, q_cur, k_cur, g_cur, b_cur, st, v_cur, voff_v);

    InfF4 h[kPairs];
#pragma unroll
    for (int p = 0; p < kPairs; ++p) h[p] = InfF4{0.0f, 0.0f, 0.0f, 0.0f};

    if (!st.slot_valid) {
        const std::uint32_t inter_step_b_z = inf_rfl_u32(static_cast<std::uint32_t>(nvh) << 16u);
#pragma unroll 1
        for (int step = 0; step < tq; ++step) {
            if (lane == 0) {
                std::uint32_t zp[kPairs]{};
                inf_store_o_pairs_s<kPairs>(o_cur, zp);
            }
            if (inter_row_base != nullptr) {
                void* const inter_s = inf_sptr_mut(
                    inter_row_base, static_cast<std::int64_t>(step) * static_cast<std::int64_t>(inter_step_b_z));
                inf_vf_hw_store_f32_slice<kPairs, true>(inter_s, voff_h, h);
            }
            o_cur = static_cast<char*>(inf_sptr_mut(o_cur, static_cast<std::int64_t>(nvh) << 8));
        }
        return;
    }

    const std::int64_t contig_stride = static_cast<std::int64_t>(nvh) * 16384LL;
    const std::int64_t read_stride = st.read_is_paged ? args.state_slot_stride : contig_stride;
    const std::int64_t read_row_off =
        st.read_slot * read_stride + static_cast<std::int64_t>(hv) * 16384LL +
        static_cast<std::int64_t>(row_base) * 128LL;
    const void* const st_in_row_s = st.has_init
        ? inf_sptr_const(args.state_in_ptr, read_row_off << 2)
        : nullptr;
    void* const st_out_row_s = (st.state_out_head_s != nullptr)
        ? inf_sptr_mut(st.state_out_head_s, static_cast<std::int64_t>(row_base) * 512LL)
        : nullptr;

    float neg_exp_a = st.neg_exp_a;
    const InfF2 dt2 = st.dt2;
    if constexpr (FuseGate) {
        neg_exp_a = inf_vflt(neg_exp_a);
    }
    const std::uint32_t uflags_step =
        (args.lower_bound < 0.0f) ? uflags : (uflags & ~kInfSafeGate);
    const KdaStepScalars step_sc = inf_make_step_scalars_v<FuseGate>(args);

    const bool is_eagle = (args.parent_token_idx_ptr != nullptr);
    int parent_lane = -1;
    if (is_eagle && lane < tq) {
        const void* const p_s = inf_sptr_const(args.parent_token_idx_ptr, tok_base * 4LL);
        const std::uint32_t voff_p = static_cast<std::uint32_t>(lane) << 2;
        int raw_p = -1;
        asm volatile("global_load_dword %0, %1, %2 offset:0\n\ts_waitcnt vmcnt(0)"
                     : "=&v"(raw_p) : "v"(voff_p), "s"(p_s) : "memory");
        parent_lane = (lane == 0 || raw_p < 0) ? -1 : raw_p;
    }

    const std::uint32_t q_step_b = inf_rfl_u32(static_cast<std::uint32_t>(args.q_row_stride << 1));
    const std::uint32_t k_step_b = inf_rfl_u32(static_cast<std::uint32_t>(args.k_row_stride << 1));
    const std::uint32_t v_step_b = inf_rfl_u32(static_cast<std::uint32_t>(args.v_row_stride << 1));
    const std::uint32_t inter_step_b = inf_rfl_u32(static_cast<std::uint32_t>(nvh) << 16u);

    KdaKfStepRaw step_raw = st.step0;
    int cur_state_token = -2;
#pragma unroll 1
    for (int step = 0; step < tq; ++step) {
        int parent_id = step - 1;
        if (is_eagle) {
            parent_id = __builtin_amdgcn_readlane(parent_lane, step);
            if (step > 0) {
                inf_kf_load_step_raw<FuseGate, 1>(
                    q_cur, k_cur, g_cur, b_cur, lane, uflags_step, step_raw, v_cur, voff_v);
            }
        }

        bool pending_h = false;
        if (parent_id != cur_state_token) {
            if (parent_id < 0) {
                if (st_in_row_s != nullptr) {
                    if (is_eagle) {
                        inf_vf_hw_start_load_f32<kPairs, false, false>(st_in_row_s, voff_h, h);
                    } else {
                        inf_vf_hw_start_load_f32<kPairs, true, true>(st_in_row_s, voff_h, h);
                    }
                    pending_h = true;
                } else {
#pragma unroll
                    for (int p = 0; p < kPairs; ++p) h[p] = InfF4{0.0f, 0.0f, 0.0f, 0.0f};
                }
            } else if (inter_row_base != nullptr && parent_id < step) {
                const void* const p_src_s = inf_sptr_const(
                    inter_row_base, static_cast<std::int64_t>(parent_id) * static_cast<std::int64_t>(inter_step_b));
                inf_vf_hw_start_load_f32<kPairs, true, false>(p_src_s, voff_h, h);
                pending_h = true;
            }
        }

        InfF2 q2, k2, a2;
        float beta = 0.0f;
        inf_64_compute_qka<FuseGate>(step_raw, neg_exp_a, dt2, uflags_step, step_sc, q2, k2, a2, beta);

        InfF2 q_lo, q_hi, k_lo, k_hi, a_lo, a_hi;
        inf_64_to_hw32_qka(q2, k2, a2, lane32, q_lo, q_hi, k_lo, k_hi, a_lo, a_hi);

        if (pending_h) {
            inf_wait_f4_arr<kPairs>(h);
        }
        const std::uint32_t v_word = step_raw.v_x1;

        // Process in 4-pair groups so SGPRs stay <= 88 (0 SGPR spills on Clang 18 & Clang 22!).
        if constexpr (kPairs == 16) {
            inf_vf_hw_compute_group<4, 0, false>(
                h + 0, v_word, nullptr, voff_h, o_cur,
                q_lo, q_hi, k_lo, k_hi, a_lo, a_hi, beta, lane);
            __builtin_amdgcn_sched_barrier(0);
            inf_vf_hw_compute_group<4, 4, false>(
                h + 4, v_word, nullptr, voff_h, static_cast<char*>(inf_sptr_mut(o_cur, 16LL)),
                q_lo, q_hi, k_lo, k_hi, a_lo, a_hi, beta, lane);
            __builtin_amdgcn_sched_barrier(0);
            inf_vf_hw_compute_group<4, 8, false>(
                h + 8, v_word, nullptr, voff_h, static_cast<char*>(inf_sptr_mut(o_cur, 32LL)),
                q_lo, q_hi, k_lo, k_hi, a_lo, a_hi, beta, lane);
            __builtin_amdgcn_sched_barrier(0);
            inf_vf_hw_compute_group<4, 12, false>(
                h + 12, v_word, nullptr, voff_h, static_cast<char*>(inf_sptr_mut(o_cur, 48LL)),
                q_lo, q_hi, k_lo, k_hi, a_lo, a_hi, beta, lane);
        } else if constexpr (kPairs == 8) {
            inf_vf_hw_compute_group<4, 0, false>(
                h + 0, v_word, nullptr, voff_h, o_cur,
                q_lo, q_hi, k_lo, k_hi, a_lo, a_hi, beta, lane);
            __builtin_amdgcn_sched_barrier(0);
            inf_vf_hw_compute_group<4, 4, false>(
                h + 4, v_word, nullptr, voff_h, static_cast<char*>(inf_sptr_mut(o_cur, 16LL)),
                q_lo, q_hi, k_lo, k_hi, a_lo, a_hi, beta, lane);
        } else {
            inf_vf_hw_compute_group<kPairs, 0, false>(
                h, v_word, nullptr, voff_h, o_cur,
                q_lo, q_hi, k_lo, k_hi, a_lo, a_hi, beta, lane);
        }

        q_cur = static_cast<const char*>(inf_sptr_const(q_cur, static_cast<std::int64_t>(q_step_b)));
        k_cur = static_cast<const char*>(inf_sptr_const(k_cur, static_cast<std::int64_t>(k_step_b)));
        v_cur = static_cast<const char*>(inf_sptr_const(v_cur, static_cast<std::int64_t>(v_step_b)));
        g_cur = static_cast<const char*>(inf_sptr_const(
            g_cur, static_cast<std::int64_t>(nvh) << (g_is_bf16 ? 8 : 9)));
        b_cur = static_cast<const char*>(inf_sptr_const(
            b_cur, static_cast<std::int64_t>(nvh) << (b_is_fp32 ? 2 : 1)));
        o_cur = static_cast<char*>(inf_sptr_mut(o_cur, static_cast<std::int64_t>(nvh) << 8));

        // Linear chain: preload next step's tiny L2-hot Q/K/G/beta/V BEFORE issuing inter_state[step] slc stores!
        if (!is_eagle && (step + 1 < tq)) {
            inf_kf_load_step_raw<FuseGate, 1>(
                q_cur, k_cur, g_cur, b_cur, lane, uflags_step, step_raw, v_cur, voff_v);
        }

        if (inter_row_base != nullptr) {
            void* const inter_dst_s = inf_sptr_mut(
                inter_row_base, static_cast<std::int64_t>(step) * static_cast<std::int64_t>(inter_step_b));
            if (is_eagle) {
                inf_vf_hw_store_f32_slice<kPairs, false>(inter_dst_s, voff_h, h);
            } else {
                inf_vf_hw_store_f32_slice<kPairs, true>(inter_dst_s, voff_h, h);
            }
        }
        cur_state_token = step;
    }

    if (st_out_row_s != nullptr) {
        inf_vf_hw_store_f32_slice<kPairs, true>(st_out_row_s, voff_h, h);
    }
#else
    (void)args;
#endif
}

// ============================================================================
// Host Device Properties Cache (zero sync, 100% HIP-Graph capture safe)
// ============================================================================
struct KdaDeviceInfo {
    int cus = 64;
    bool is_gfx938 = true;
};

KdaDeviceInfo query_device_info() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        return KdaDeviceInfo{64, true};
    }
    static std::atomic<int> cached_cus[64]{};
    static std::atomic<int> cached_arch[64]{};
    const int c = cached_cus[dev].load(std::memory_order_relaxed);
    const int a = cached_arch[dev].load(std::memory_order_relaxed);
    if (c > 0 && a != 0) {
        return KdaDeviceInfo{c, a == 2};
    }
    hipDeviceProp_t prop{};
    int cus = 64;
    bool is938 = true;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        if (prop.multiProcessorCount > 0) cus = prop.multiProcessorCount;
        is938 = (std::strncmp(prop.gcnArchName, "gfx938", 6) == 0);
    }
    cached_cus[dev].store(cus, std::memory_order_relaxed);
    cached_arch[dev].store(is938 ? 2 : 1, std::memory_order_relaxed);
    return KdaDeviceInfo{cus, is938};
}

template <bool FuseGate>
HcuLaStatus launch_kda_infer_typed(const KdaInferArgs& args, bool v_first, hipStream_t stream) {
    const KdaDeviceInfo dev = query_device_info();
    const std::int64_t total_heads =
        static_cast<std::int64_t>(args.batch_size) * static_cast<std::int64_t>(args.num_value_heads);

    const bool is_fast_decode =
        (args.query_tokens == 1) &&
        (args.inter_state_ptr == nullptr) &&
        (args.parent_token_idx_ptr == nullptr);
    const bool init_bf16 = (args.flags & kInfInitBf16) != 0u;
    const bool final_bf16 = (args.flags & kInfFinalBf16) != 0u;
    const bool inter_bf16 = (args.flags & kInfInterBf16) != 0u;
    const bool pure_fp32_decode = (!init_bf16) && (!final_bf16);
    const bool pure_fp32_verify =
        (!init_bf16) && (!final_bf16) && (args.inter_state_ptr == nullptr || !inter_bf16);

    if (!v_first) {
        if (is_fast_decode) {
            const bool both_bf16 = init_bf16 && final_bf16;
            if (pure_fp32_decode) {
                // Flagship Pure-FP32 Wide-Row K-First DECODE (glc+slc, SQC startup, 2-stage pipelined VG=16!)
                // VG=16, W=1 (256 B/row full 16-lane TA burst + 2 waves/head + 20 1-wave WGs/CU, 0 tail drag!)
                if (total_heads >= 512LL) {
                    const unsigned grid = static_cast<unsigned>(total_heads * 2LL);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kda_decode_kfirst_f32_wide_kernel<16, 1, FuseGate>),
                        dim3(grid), dim3(64), 0, stream, args);
                } else if (total_heads >= 192LL) {
                    const unsigned grid = static_cast<unsigned>(total_heads);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kda_decode_kfirst_f32_wide_kernel<8, 4, FuseGate>),
                        dim3(grid), dim3(256), 0, stream, args);
                } else if (total_heads >= 64LL) {
                    const unsigned grid = static_cast<unsigned>(total_heads * 2LL);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kda_decode_kfirst_f32_wide_kernel<8, 2, FuseGate>),
                        dim3(grid), dim3(128), 0, stream, args);
                } else {
                    const unsigned grid = static_cast<unsigned>(total_heads * 8LL);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kda_decode_kfirst_f32_wide_kernel<4, 1, FuseGate>),
                        dim3(grid), dim3(64), 0, stream, args);
                }
            } else if (both_bf16 && total_heads * 4LL >= static_cast<std::int64_t>(dev.cus)) {
                // Dedicated 128-bit dwordx4 K-first BF16 path (64 B/row/wave, 40 waves/CU!)
                if (total_heads >= static_cast<std::int64_t>(dev.cus) * 2LL) {
                    const unsigned grid = static_cast<unsigned>(total_heads);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kda_decode_kfirst_bf16_kernel<4, FuseGate>),
                        dim3(grid), dim3(256), 0, stream, args);
                } else if (total_heads * 2LL >= static_cast<std::int64_t>(dev.cus) * 2LL) {
                    const unsigned grid = static_cast<unsigned>(total_heads * 2LL);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kda_decode_kfirst_bf16_kernel<2, FuseGate>),
                        dim3(grid), dim3(128), 0, stream, args);
                } else {
                    const unsigned grid = static_cast<unsigned>(total_heads * 4LL);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kda_decode_kfirst_bf16_kernel<1, FuseGate>),
                        dim3(grid), dim3(64), 0, stream, args);
                }
            } else {
                // Mixed FP32/BF16 or tiny-batch BF16 K-first fallback
                if (total_heads * 2LL >= static_cast<std::int64_t>(dev.cus) * 2LL) {
                    const unsigned grid = static_cast<unsigned>(total_heads * 2LL);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kda_decode_kfirst_f32_kernel<4, FuseGate>),
                        dim3(grid), dim3(256), 0, stream, args);
                } else if (total_heads * 4LL >= static_cast<std::int64_t>(dev.cus) * 2LL) {
                    const unsigned grid = static_cast<unsigned>(total_heads * 4LL);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kda_decode_kfirst_f32_kernel<2, FuseGate>),
                        dim3(grid), dim3(128), 0, stream, args);
                } else {
                    const unsigned grid = static_cast<unsigned>(total_heads * 8LL);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kda_decode_kfirst_f32_kernel<1, FuseGate>),
                        dim3(grid), dim3(64), 0, stream, args);
                }
            }
        } else {
            // K-first TARGET_VERIFY (chain + EAGLE tree)
            const bool all_bf16 =
                init_bf16 && final_bf16 && (args.inter_state_ptr == nullptr || inter_bf16);
            if (pure_fp32_verify) {
                if (total_heads >= 512LL) {
                    const unsigned grid = static_cast<unsigned>(total_heads);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kda_verify_kfirst_f32_wide_kernel<16, 2, FuseGate>),
                        dim3(grid), dim3(128), 0, stream, args);
                } else if (total_heads >= 128LL) {
                    const unsigned grid = static_cast<unsigned>(total_heads);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kda_verify_kfirst_f32_wide_kernel<8, 4, FuseGate>),
                        dim3(grid), dim3(256), 0, stream, args);
                } else {
                    const unsigned grid = static_cast<unsigned>(total_heads * 4LL);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kda_verify_kfirst_f32_wide_kernel<4, 2, FuseGate>),
                        dim3(grid), dim3(128), 0, stream, args);
                }
            } else if (all_bf16 && total_heads >= 16LL) {
                if (total_heads >= static_cast<std::int64_t>(dev.cus) * 4LL) {
                    const unsigned grid = static_cast<unsigned>(total_heads);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kda_verify_kfirst_bf16_kernel<4, FuseGate>),
                        dim3(grid), dim3(256), 0, stream, args);
                } else {
                    const unsigned grid = static_cast<unsigned>(total_heads * 2LL);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(kda_verify_kfirst_bf16_kernel<2, FuseGate>),
                        dim3(grid), dim3(128), 0, stream, args);
                }
            } else {
                const unsigned grid = static_cast<unsigned>(total_heads * 2LL);
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kda_verify_kfirst_kernel<FuseGate, false>),
                    dim3(grid), dim3(256), 0, stream, args);
            }
        }
    } else {
        if (is_fast_decode) {
            if (pure_fp32_decode) {
                // Flagship Pure-FP32 Half-Wave V-First DECODE (glc+slc, 1024 B bursts, 40 w/CU!)
                int sv = 4;
                if (dev.is_gfx938) {
                    // SV=4 (42 VGPR, 40 w/CU, 4 glc+slc loads/wave — exact GDN 1630 GB/s geometry!)
                    if (total_heads >= 32LL) sv = 4;
                    else sv = 8;
                } else {
                    // gfx936 (80 CU @ 600 MHz): SV=2 (62 VGPR, 40 w/CU, 8 waves/head = 48 trans/head)
                    if (total_heads >= 128LL) sv = 2;
                    else if (total_heads >= 48LL) sv = 4;
                    else sv = 8;
                }
                const unsigned grid = static_cast<unsigned>(total_heads * static_cast<std::int64_t>(sv));
                switch (sv) {
                    case 1:
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(kda_decode_vfirst_f32_fast_kernel<1, FuseGate>),
                                           dim3(grid), dim3(256), 0, stream, args);
                        break;
                    case 2:
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(kda_decode_vfirst_f32_fast_kernel<2, FuseGate>),
                                           dim3(grid), dim3(256), 0, stream, args);
                        break;
                    case 4:
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(kda_decode_vfirst_f32_fast_kernel<4, FuseGate>),
                                           dim3(grid), dim3(256), 0, stream, args);
                        break;
                    default:
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(kda_decode_vfirst_f32_fast_kernel<8, FuseGate>),
                                           dim3(grid), dim3(256), 0, stream, args);
                        break;
                }
            } else if (init_bf16 && final_bf16) {
                // Dedicated 256 B/load V-first BF16 path (pure-DPP 16-lane, 0 ds_bpermute)
                int sv = 4;
                if (dev.is_gfx938) {
                    if (total_heads >= 512LL) sv = 1;
                    else if (total_heads >= 32LL) sv = 2;
                    else if (total_heads >= 16LL) sv = 4;
                    else sv = 8;
                } else {
                    if (total_heads >= 1024LL) sv = 1;
                    else if (total_heads >= 64LL) sv = 2;
                    else if (total_heads >= 32LL) sv = 4;
                    else sv = 8;
                }
                const unsigned grid = static_cast<unsigned>(total_heads * static_cast<std::int64_t>(sv));
                switch (sv) {
                    case 1:
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(kda_decode_vfirst_bf16_kernel<1, FuseGate>),
                                           dim3(grid), dim3(256), 0, stream, args);
                        break;
                    case 2:
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(kda_decode_vfirst_bf16_kernel<2, FuseGate>),
                                           dim3(grid), dim3(256), 0, stream, args);
                        break;
                    case 4:
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(kda_decode_vfirst_bf16_kernel<4, FuseGate>),
                                           dim3(grid), dim3(256), 0, stream, args);
                        break;
                    default:
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(kda_decode_vfirst_bf16_kernel<8, FuseGate>),
                                           dim3(grid), dim3(256), 0, stream, args);
                        break;
                }
            } else {
                // Mixed FP32/BF16 V-first fallback
                const unsigned grid = static_cast<unsigned>(total_heads * 4LL);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(kda_decode_vfirst_f32_kernel<4, FuseGate>),
                                   dim3(grid), dim3(256), 0, stream, args);
            }
        } else {
            if (pure_fp32_verify) {
                // Flagship Pure-FP32 Half-Wave V-First TARGET_VERIFY (1024 B contiguous bursts!)
                int sv = 1;
                if (total_heads >= 256LL) sv = 1;
                else if (total_heads >= 96LL) sv = 2;
                else sv = 4;
                const unsigned grid = static_cast<unsigned>(total_heads * static_cast<std::int64_t>(sv));
                switch (sv) {
                    case 1:
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(kda_verify_vfirst_f32_fast_kernel<1, FuseGate>),
                                           dim3(grid), dim3(256), 0, stream, args);
                        break;
                    case 2:
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(kda_verify_vfirst_f32_fast_kernel<2, FuseGate>),
                                           dim3(grid), dim3(256), 0, stream, args);
                        break;
                    default:
                        hipLaunchKernelGGL(HIP_KERNEL_NAME(kda_verify_vfirst_f32_fast_kernel<4, FuseGate>),
                                           dim3(grid), dim3(256), 0, stream, args);
                        break;
                }
            } else {
                // Mixed / BF16 V-first TARGET_VERIFY fallback
                const unsigned grid = static_cast<unsigned>(total_heads * 4LL);
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(kda_verify_vfirst_kernel<FuseGate>),
                    dim3(grid), dim3(256), 0, stream, args);
            }
        }
    }

    return hipGetLastError() == hipSuccess ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_HIP_ERROR;
}

#endif  // defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

}  // namespace

HcuLaStatus launch_kda_recurrent(const KdaRecurrentParams& params, hipStream_t stream) {
    if (params.common.batch_size <= 0 ||
        params.query_tokens_per_seq < 1 ||
        params.query_tokens_per_seq > HCU_LA_MAX_VERIFY_TOKENS ||
        params.common.num_query_heads <= 0 ||
        params.common.num_value_heads <= 0 ||
        (params.common.num_value_heads % params.common.num_query_heads) != 0) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    const bool fuse = params.common.fuse_raw_gate();
    if (fuse && params.a_log_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (params.d_parent_token_idx != nullptr &&
        params.query_tokens_per_seq > 1 &&
        params.intermediate_states_out_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    const void* g_ptr = (fuse && params.raw_a_ptr != nullptr)
                            ? params.raw_a_ptr
                            : params.decay_g_ptr;
    const void* b_ptr = (params.beta_ptr != nullptr) ? params.beta_ptr : params.raw_b_ptr;
    if (g_ptr == nullptr || b_ptr == nullptr ||
        params.q_ptr == nullptr || params.k_ptr == nullptr ||
        params.v_ptr == nullptr || params.o_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    std::uint32_t uflags = 0u;
    if (params.common.cache_indices_is_i64 == 0) uflags |= kInfIdxI32;
    if (params.commit_final_to_pool != 0) uflags |= kInfCommitFinal;
    if (params.common.init_state_bf16()) uflags |= kInfInitBf16;
    if (params.common.final_state_bf16()) uflags |= kInfFinalBf16;
    if (params.common.inter_state_bf16()) uflags |= kInfInterBf16;
    if (params.common.use_qk_l2norm()) uflags |= kInfUseL2Norm;
    if (params.common.fuse_beta_sigmoid()) uflags |= kInfFuseBetaSigmoid;
    if (params.common.allow_neg_eigval()) uflags |= kInfAllowNegEigval;
    if (params.common.safe_gate()) uflags |= kInfSafeGate;
    if (params.common.dt_bias_is_bf16 != 0) uflags |= kInfDtBiasBf16;
    if (params.common.gating_input_is_fp32 != 0) uflags |= kInfBetaFp32;
    if (fuse && params.raw_a_ptr != nullptr && params.common.gating_input_is_fp32 == 0) {
        uflags |= kInfRawGateBf16;
    }
    if (params.common.paged_init_state()) uflags |= kInfPagedInit;
    if (params.common.paged_final_state()) uflags |= kInfPagedFinal;

    const float sp_beta = (params.common.softplus_beta > 0.0f) ? params.common.softplus_beta : 1.0f;

    KdaInferArgs args{};
    args.q_ptr = params.q_ptr;
    args.k_ptr = params.k_ptr;
    args.v_ptr = params.v_ptr;
    args.g_ptr = g_ptr;
    args.beta_ptr = b_ptr;
    args.state_in_ptr = params.state_in_ptr;
    args.o_ptr = params.o_ptr;
    args.state_out_ptr = params.state_out_ptr;
    args.inter_state_ptr = params.intermediate_states_out_ptr;
    args.cache_indices_ptr = params.d_cache_indices;
    args.write_cache_indices_ptr = params.d_write_cache_indices;
    args.has_initial_state_ptr = params.d_has_initial_state;
    args.parent_token_idx_ptr = params.d_parent_token_idx;
    args.a_log_ptr = params.a_log_ptr;
    args.dt_bias_ptr = params.dt_bias_ptr;

    args.state_slot_stride = params.common.state_slot_stride_elems;
    args.num_state_slots = params.common.num_state_slots;
    args.q_row_stride = params.q_row_stride_elems;
    args.k_row_stride = params.k_row_stride_elems;
    args.v_row_stride = params.v_row_stride_elems;

    args.batch_size = params.common.batch_size;
    args.query_tokens = params.query_tokens_per_seq;
    args.num_query_heads = params.common.num_query_heads;
    args.num_value_heads = params.common.num_value_heads;
    args.gqa_ratio = params.common.gva;
    args.flags = uflags;

    args.scale = params.common.eff_scale;
    args.l2norm_eps = params.common.l2norm_eps;
    args.softplus_beta = sp_beta;
    args.inv_softplus_beta = 1.0f / sp_beta;
    args.softplus_threshold = params.common.softplus_threshold;
    args.lower_bound = params.common.lower_bound;

    const bool v_first = params.common.state_v_first();
    return fuse ? launch_kda_infer_typed<true>(args, v_first, stream)
                : launch_kda_infer_typed<false>(args, v_first, stream);
#else
    (void)stream;
    return HCU_LA_STATUS_UNSUPPORTED;
#endif
}

}  // namespace hcu_la::ops::kda::gfx938
