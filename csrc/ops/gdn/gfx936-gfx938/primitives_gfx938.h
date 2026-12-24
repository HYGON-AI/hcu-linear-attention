// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// FlashQLA gfx938/gfx936 ISA, MMAC, LDS, Buffer SRD, BF16-RNE & Wave64 Primitive Layer.
//
// Strictly grounded in verified ROCm 6.3.3 (clang 18.0.0) HCU builtins for gfx936 & gfx938:
//   - Hardware envelope: wave64, 4 SIMD/CU, 64 KiB LDS/CU, 768 VGPR/SIMD (no separate AGPR file),
//     1024 SGPR/SIMD, 0 VGPR/SGPR spill & 0 private scratch gate.
//   - Zero unsupported instructions (no s_abarrier*, no s_set_vgpr_size, no bps,
//     no mmac_f32_32x32*).
//   - Strict gfx936 vs gfx938 split: gfx938-only builtins (v_cvt_bf16_f32, matrix_load_32x32_b16,
//     ds_read_mt16x32_bf16_alt2, ds_read_matrix_trans_format_bf16, mmac_f32_16x16x16_bf16_lit_lts)
//     are strictly guarded by `#if defined(__gfx938__)`.

#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__)
extern __device__ __attribute__((const)) float __llvm_exp2_f32(float) __asm("llvm.exp2.f32");
extern __device__ __attribute__((const)) float __llvm_log2_f32(float) __asm("llvm.log2.f32");
extern __device__ __attribute__((const)) float __llvm_fma_f32(float, float, float) __asm("llvm.fma.f32");
#endif

namespace flashqla::gfx938::prim {

// ============================================================================
// Hardware Envelope Constants (verified via KFD on gfx936 & gfx938)
// ============================================================================
inline constexpr int kWaveSize = 64;
inline constexpr int kSimdsPerCu = 4;
inline constexpr int kLdsPerCuBytes = 65536;
inline constexpr int kVgprsPerSimd = 768;
inline constexpr int kMaxVgprsPerWave = 256;
inline constexpr int kSgprsPerSimd = 1024;
inline constexpr int kMmacM = 16;
inline constexpr int kMmacN = 16;
inline constexpr int kMmacK = 16;
#if defined(__gfx938__)
inline constexpr bool kIsGfx938Native = true;
#else
inline constexpr bool kIsGfx938Native = false;
#endif

// ============================================================================
// Vector & Fragment Types
// ============================================================================
using vec2_bf16 = unsigned short __attribute__((__vector_size__(2 * sizeof(unsigned short))));
using vec4_bf16 = unsigned short __attribute__((__vector_size__(4 * sizeof(unsigned short))));
using vec2_fp32 = float __attribute__((__vector_size__(2 * sizeof(float))));
using vec4_fp32 = float __attribute__((__vector_size__(4 * sizeof(float))));
using vec2_uint = std::uint32_t __attribute__((__vector_size__(2 * sizeof(std::uint32_t))));
using vec4_uint = std::uint32_t __attribute__((__vector_size__(4 * sizeof(std::uint32_t))));
using short8_t  = short __attribute__((__vector_size__(8 * sizeof(short))));

// 128-bit BF16 fragment returned by __builtin_hcu_ds_read_m32x16_bf16[_alt].
// Layout for wave64:
//   f16x4[0]: 4 BF16s for N cols 0..15  (or first 16x16 operand)
//   f16x4[1]: 4 BF16s for N cols 16..31 (or second 16x16 operand)
union Bf16x8 {
    short8_t i16x8;
    vec4_bf16 b16x4[2];
    std::uint16_t u16[8];
    std::uint32_t u32[4];
    vec4_uint v4u32;
};

union Fp32x4 {
    vec4_fp32 v4;
    float f32[4];
    vec2_fp32 v2[2];
    std::uint32_t u32[4];
};

// ============================================================================
// Lane, Scalar Broadcast & Math Helpers
// ============================================================================
__device__ __forceinline__ int lane_id() {
    return static_cast<int>(threadIdx.x & 63u);
}

__device__ __forceinline__ int mmac_row_id() {
    return static_cast<int>(threadIdx.x & 15u);
}

__device__ __forceinline__ int mmac_col_group() {
    return static_cast<int>((threadIdx.x >> 4) & 3u);
}

__device__ __forceinline__ int readfirstlane(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

// Unsigned scalar broadcast helpers: prevent Clang/ROCm 7 from emitting signed
// `s_ashr_i32 ..., 31` / `s_bfe_i64 ..., 0x200000` when widening unsigned offsets
// or pointer halves to 64-bit.
__device__ __forceinline__ std::uint32_t readfirstlane_u32(std::uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
#else
    return v;
#endif
}

__device__ __forceinline__ std::uint64_t readfirstlane_u64(std::uint64_t v) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t lo = readfirstlane_u32(static_cast<std::uint32_t>(v & 0xFFFFFFFFull));
    const std::uint32_t hi = readfirstlane_u32(static_cast<std::uint32_t>(v >> 32));
    return (static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo);
#else
    return v;
#endif
}

__device__ __forceinline__ float fast_exp2f(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __llvm_exp2_f32(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float fast_log2f(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __llvm_log2_f32(x);
#else
    return log2f(x);
#endif
}

__device__ __forceinline__ float fast_expf(float x) {
    constexpr float kLog2E = 1.4426950408889634F;
    return fast_exp2f(x * kLog2E);
}

__device__ __forceinline__ float fast_rcpf(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_rcpf(x);
#else
    return 1.0F / x;
#endif
}

__device__ __forceinline__ float fast_rsqrtf(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_rsqf(x);
#else
    return rsqrtf(x);
#endif
}

__device__ __forceinline__ float silu_f32(float x) {
    return x * fast_rcpf(1.0F + fast_expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x, float beta = 1.0F, float threshold = 20.0F) {
    constexpr float kLn2 = 0.6931471805599453F;
    const float bx = beta * x;
    if (bx > threshold) return x;
    return (fast_log2f(1.0F + fast_expf(bx)) * kLn2) * fast_rcpf(beta);
}

// ============================================================================
// Exact IEEE BF16 <-> FP32 RNE Conversions (portable gfx936 & gfx938)
// ============================================================================
__host__ __device__ __forceinline__ float bf16_to_f32(std::uint16_t raw) {
    const std::uint32_t bits = static_cast<std::uint32_t>(raw) << 16;
    float out = 0.0F;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

__host__ __device__ __forceinline__ vec2_fp32 bf16x2_to_f32x2(std::uint32_t packed) {
    return vec2_fp32{
        bf16_to_f32(static_cast<std::uint16_t>(packed & 0xFFFFu)),
        bf16_to_f32(static_cast<std::uint16_t>(packed >> 16)),
    };
}

// Exact IEEE-754 Round-to-Nearest-Even FP32 -> BF16 (NaN/Inf safe, portable gfx936/gfx938/host).
// Silicon-verified on gfx938: __builtin_hcu_cvt_bf16_f32(f, false, false) is 18/18
// bit-exact IEEE-754 RNE (ties-to-even, +/-0, subnormals, overflow, +/-Inf, qNaN/sNaN->0x7fc0).
__host__ __device__ __forceinline__ std::uint16_t f32_to_bf16_rne(float f) {
#if defined(__gfx938__)
    return static_cast<std::uint16_t>(__builtin_hcu_cvt_bf16_f32(f, false, false));
#else
    std::uint32_t u = 0u;
    __builtin_memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        // Quiet NaN
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    const std::uint32_t lsb = (u >> 16) & 1u;
    const std::uint32_t rounding_bias = 0x7FFFu + lsb;
    u += rounding_bias;
    return static_cast<std::uint16_t>(u >> 16);
#endif
}

// Fast non-NaN FP32 -> BF16 RNE: uses hardware v_cvt_bf16_f32 on gfx938, branchless RNE on gfx936.
__device__ __forceinline__ std::uint16_t f32_to_bf16_fast(float f) {
#if defined(__gfx938__)
    return static_cast<std::uint16_t>(__builtin_hcu_cvt_bf16_f32(f, false, false));
#else
    std::uint32_t u = 0u;
    __builtin_memcpy(&u, &f, sizeof(u));
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
#endif
}

__host__ __device__ __forceinline__ std::uint32_t pack_bf16x2_rne(float lo, float hi) {
    const std::uint32_t b0 = static_cast<std::uint32_t>(f32_to_bf16_rne(lo));
    const std::uint32_t b1 = static_cast<std::uint32_t>(f32_to_bf16_rne(hi));
    return b0 | (b1 << 16);
}

__device__ __forceinline__ std::uint32_t pack_bf16x2_fast(float lo, float hi) {
    const std::uint32_t b0 = static_cast<std::uint32_t>(f32_to_bf16_fast(lo));
    const std::uint32_t b1 = static_cast<std::uint32_t>(f32_to_bf16_fast(hi));
    return b0 | (b1 << 16);
}

// ============================================================================
// Wave64 Shuffle / Swizzle / DPP Reductions (zero LDS, portable gfx936 & gfx938)
// ============================================================================
__device__ __forceinline__ float bpermute_f32(float x, int src_lane) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int res = __builtin_amdgcn_ds_bpermute(src_lane << 2, __float_as_int(x));
    return __int_as_float(res);
#else
    (void)src_lane;
    return x;
#endif
}

__device__ __forceinline__ float shfl_xor_f32(float x, int lane_mask) {
    return bpermute_f32(x, lane_id() ^ lane_mask);
}

template <int LaneMask>
__device__ __forceinline__ float shfl_swap_f32(float x) {
    static_assert(LaneMask == 1 || LaneMask == 2 || LaneMask == 4 || LaneMask == 8 || LaneMask == 16);
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int kSwizzleCtrl =
        (LaneMask == 16) ? 0x401F :
        (LaneMask == 8)  ? 0x201F :
        (LaneMask == 4)  ? 0x101F :
        (LaneMask == 2)  ? 0x081F : 0x041F;
    const int res = __builtin_amdgcn_ds_swizzle(__float_as_int(x), kSwizzleCtrl);
    return __int_as_float(res);
#else
    return x;
#endif
}

__device__ __forceinline__ float dpp_quad_swap_1_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xB1, 15, 15, true));
#else
    return x;
#endif
}

__device__ __forceinline__ float dpp_quad_swap_2_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4E, 15, 15, true));
#else
    return x;
#endif
}

__device__ __forceinline__ float warp_sum_16(float x) {
    x += dpp_quad_swap_1_f32(x);
    x += dpp_quad_swap_2_f32(x);
    x += shfl_swap_f32<4>(x);
    x += shfl_swap_f32<8>(x);
    return x;
}

__device__ __forceinline__ float warp_sum_32(float x) {
    x = warp_sum_16(x);
    x += shfl_swap_f32<16>(x);
    return x;
}

__device__ __forceinline__ float warp_sum_64(float x) {
    x = warp_sum_32(x);
    x += shfl_xor_f32(x, 32);
    return x;
}

__device__ __forceinline__ float warp_max_64(float x) {
    x = fmaxf(x, dpp_quad_swap_1_f32(x));
    x = fmaxf(x, dpp_quad_swap_2_f32(x));
    x = fmaxf(x, shfl_swap_f32<4>(x));
    x = fmaxf(x, shfl_swap_f32<8>(x));
    x = fmaxf(x, shfl_swap_f32<16>(x));
    x = fmaxf(x, shfl_xor_f32(x, 32));
    return x;
}

// ============================================================================
// Waitcnt & Barrier Primitives (portable gfx936 & gfx938)
// ============================================================================
__device__ __forceinline__ void sched_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

__device__ __forceinline__ void s_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_barrier\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
#endif
}

template <int Count, bool SyncBarrier = false>
__device__ __forceinline__ void wait_vmcnt() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (SyncBarrier) {
        asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier\n" :: "n"(Count) : "memory");
    } else {
        asm volatile("s_waitcnt vmcnt(%0)\n" :: "n"(Count) : "memory");
    }
    __builtin_amdgcn_sched_barrier(0);
#endif
}

template <int Count, bool SyncBarrier = false>
__device__ __forceinline__ void wait_lgkmcnt() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (SyncBarrier) {
        asm volatile("s_waitcnt lgkmcnt(%0)\n\ts_barrier\n" :: "n"(Count) : "memory");
    } else {
        asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"(Count) : "memory");
    }
    __builtin_amdgcn_sched_barrier(0);
#endif
}

// ============================================================================
// Buffer SRD & Vectorized Memory Operations (portable gfx936 & gfx938)
// ============================================================================
// Wave-uniform 128-bit Buffer Resource Descriptor (SRD).
// Caller must ensure `ptr` is wave-uniform (or pass readfirstlane-broadcast pointer).
template <int CacheSwizzleHeadDim = 0>
__device__ __forceinline__ vec4_uint make_buffer_srd(
    const void* ptr,
    std::uint32_t num_records = 0x80000000u) {
    const std::uint64_t addr = reinterpret_cast<std::uint64_t>(ptr);
    std::uint32_t lo = readfirstlane_u32(static_cast<std::uint32_t>(addr & 0xFFFFFFFFull));
    std::uint32_t hi = readfirstlane_u32(static_cast<std::uint32_t>(addr >> 32));
    if constexpr (CacheSwizzleHeadDim == 128) {
        hi += 0x41000000u;  // bit 62: cache swizzle, bits 48..61: 256 B stride
    } else if constexpr (CacheSwizzleHeadDim == 64) {
        hi += 0x40800000u;  // bit 62: cache swizzle, bits 48..61: 128 B stride
    }
    vec4_uint srd{lo, hi, num_records, 0x00020000u};
    return srd;
}

// Direct global -> LDS async 16 B/lane buffer load via M0 (`buffer_load_dwordx4 ... offen lds`).
// `lds_ptr` + `lds_byte_off` must be wave-uniform LDS byte address.
__device__ __forceinline__ void buffer_load_dwordx4_lds(
    void* lds_base_ptr,
    vec4_uint srd,
    int lds_byte_off,
    int soff_bytes,
    int voff_bytes) {
#if defined(__gfx936__) || defined(__gfx938__)
    const int lds_addr = readfirstlane(static_cast<int>(reinterpret_cast<std::uintptr_t>(lds_base_ptr)) + lds_byte_off);
    const int soff_u = readfirstlane(soff_bytes);
    __builtin_amdgcn_sched_barrier(0);
    asm volatile(
        "s_mov_b32 m0, %1\n\t"
        "buffer_load_dwordx4 %0, %2, %3, offen offset:0, lds\n"
        :
        : "v"(voff_bytes), "s"(lds_addr), "s"(srd), "s"(soff_u)
        : "memory");
#else
    (void)lds_base_ptr; (void)srd; (void)lds_byte_off; (void)soff_bytes; (void)voff_bytes;
#endif
}

// Builtin variant of buffer->LDS (`Bytes` in {4, 8, 16}; `Aux` bit0=glc, bit1=slc, bit2=dlc).
template <int Bytes = 16, int Aux = 0>
__device__ __forceinline__ void raw_buffer_load_lds(
    vec4_uint srd,
    void* lds_ptr,
    int voff_bytes,
    int soff_bytes) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16);
#if defined(__gfx936__) || defined(__gfx938__)
    __builtin_hcu_raw_buffer_load_lds(srd, lds_ptr, Bytes, voff_bytes, soff_bytes, 0, Aux);
#else
    (void)srd; (void)lds_ptr; (void)voff_bytes; (void)soff_bytes;
#endif
}

template <bool BypassCache = false>
__device__ __forceinline__ vec4_uint buffer_load_dwordx4(
    vec4_uint srd,
    int voff_bytes,
    int soff_bytes = 0) {
    vec4_uint out{0u, 0u, 0u, 0u};
#if defined(__gfx936__) || defined(__gfx938__)
    const int soff_u = readfirstlane(soff_bytes);
    if constexpr (BypassCache) {
        asm volatile(
            "buffer_load_dwordx4 %0, %1, %2, %3, offen offset:0 glc slc\n"
            : "=&v"(out)
            : "v"(voff_bytes), "s"(srd), "s"(soff_u)
            : "memory");
    } else {
        asm volatile(
            "buffer_load_dwordx4 %0, %1, %2, %3, offen offset:0\n"
            : "=&v"(out)
            : "v"(voff_bytes), "s"(srd), "s"(soff_u)
            : "memory");
    }
#else
    (void)srd; (void)voff_bytes; (void)soff_bytes;
#endif
    return out;
}

template <bool BypassCache = false>
__device__ __forceinline__ vec2_uint buffer_load_dwordx2(
    vec4_uint srd,
    int voff_bytes,
    int soff_bytes = 0) {
    vec2_uint out{0u, 0u};
#if defined(__gfx936__) || defined(__gfx938__)
    const int soff_u = readfirstlane(soff_bytes);
    if constexpr (BypassCache) {
        asm volatile(
            "buffer_load_dwordx2 %0, %1, %2, %3, offen offset:0 glc slc\n"
            : "=&v"(out)
            : "v"(voff_bytes), "s"(srd), "s"(soff_u)
            : "memory");
    } else {
        asm volatile(
            "buffer_load_dwordx2 %0, %1, %2, %3, offen offset:0\n"
            : "=&v"(out)
            : "v"(voff_bytes), "s"(srd), "s"(soff_u)
            : "memory");
    }
#else
    (void)srd; (void)voff_bytes; (void)soff_bytes;
#endif
    return out;
}

template <bool BypassCache = false>
__device__ __forceinline__ void buffer_store_dwordx4(
    vec4_uint data,
    vec4_uint srd,
    int voff_bytes,
    int soff_bytes = 0) {
#if defined(__gfx936__) || defined(__gfx938__)
    const int soff_u = readfirstlane(soff_bytes);
    if constexpr (BypassCache) {
        asm volatile(
            "buffer_store_dwordx4 %0, %1, %2, %3, offen offset:0 glc slc\n"
            :
            : "v"(data), "v"(voff_bytes), "s"(srd), "s"(soff_u)
            : "memory");
    } else {
        asm volatile(
            "buffer_store_dwordx4 %0, %1, %2, %3, offen offset:0\n"
            :
            : "v"(data), "v"(voff_bytes), "s"(srd), "s"(soff_u)
            : "memory");
    }
#else
    (void)data; (void)srd; (void)voff_bytes; (void)soff_bytes;
#endif
}

template <bool BypassCache = false>
__device__ __forceinline__ void buffer_store_dwordx2(
    vec2_uint data,
    vec4_uint srd,
    int voff_bytes,
    int soff_bytes = 0) {
#if defined(__gfx936__) || defined(__gfx938__)
    const int soff_u = readfirstlane(soff_bytes);
    if constexpr (BypassCache) {
        asm volatile(
            "buffer_store_dwordx2 %0, %1, %2, %3, offen offset:0 glc slc\n"
            :
            : "v"(data), "v"(voff_bytes), "s"(srd), "s"(soff_u)
            : "memory");
    } else {
        asm volatile(
            "buffer_store_dwordx2 %0, %1, %2, %3, offen offset:0\n"
            :
            : "v"(data), "v"(voff_bytes), "s"(srd), "s"(soff_u)
            : "memory");
    }
#else
    (void)data; (void)srd; (void)voff_bytes; (void)soff_bytes;
#endif
}

// ============================================================================
// Explicit 64-bit Global Loads/Stores (eliminates generic flat_* latency)
// ============================================================================
template <bool BypassCache = false>
__device__ __forceinline__ vec4_uint global_load_dwordx4(const void* ptr) {
    vec4_uint out{0u, 0u, 0u, 0u};
#if defined(__gfx936__) || defined(__gfx938__)
    if constexpr (BypassCache) {
        asm volatile("global_load_dwordx4 %0, %1, off glc slc\n"
                     : "=&v"(out) : "v"(ptr) : "memory");
    } else {
        asm volatile("global_load_dwordx4 %0, %1, off\n"
                     : "=&v"(out) : "v"(ptr) : "memory");
    }
#else
    (void)ptr;
#endif
    return out;
}

template <bool BypassCache = false>
__device__ __forceinline__ vec2_uint global_load_dwordx2(const void* ptr) {
    vec2_uint out{0u, 0u};
#if defined(__gfx936__) || defined(__gfx938__)
    if constexpr (BypassCache) {
        asm volatile("global_load_dwordx2 %0, %1, off glc slc\n"
                     : "=&v"(out) : "v"(ptr) : "memory");
    } else {
        asm volatile("global_load_dwordx2 %0, %1, off\n"
                     : "=&v"(out) : "v"(ptr) : "memory");
    }
#else
    (void)ptr;
#endif
    return out;
}

template <bool BypassCache = false>
__device__ __forceinline__ void global_store_dwordx4(void* ptr, vec4_uint data) {
#if defined(__gfx936__) || defined(__gfx938__)
    if constexpr (BypassCache) {
        asm volatile("global_store_dwordx4 %0, %1, off glc slc\n"
                     :: "v"(ptr), "v"(data) : "memory");
    } else {
        asm volatile("global_store_dwordx4 %0, %1, off\n"
                     :: "v"(ptr), "v"(data) : "memory");
    }
#else
    (void)ptr; (void)data;
#endif
}

template <bool BypassCache = false>
__device__ __forceinline__ void global_store_dwordx2(void* ptr, vec2_uint data) {
#if defined(__gfx936__) || defined(__gfx938__)
    if constexpr (BypassCache) {
        asm volatile("global_store_dwordx2 %0, %1, off glc slc\n"
                     :: "v"(ptr), "v"(data) : "memory");
    } else {
        asm volatile("global_store_dwordx2 %0, %1, off\n"
                     :: "v"(ptr), "v"(data) : "memory");
    }
#else
    (void)ptr; (void)data;
#endif
}

// ============================================================================
// LDS Matrix Reads (verified compiler builtins — NEVER raw inline asm)
// ============================================================================
// Reads 16x32 row-major BF16 tile from LDS (`lds_lane_ptr` = tile_base + lane * 8 shorts),
// with `r = lane & 15`, `g = lane >> 4`:
//   - ds_read_m32x16_bf16 (NON-alt):
//       b16x4[0] = (k = g*4 + 0..3, n = r)      [cols 0..15]
//       b16x4[1] = (k = g*4 + 0..3, n = 16 + r) [cols 16..31]
//   - ds_read_m32x16_bf16_alt (ALT):
//       b16x4[0] = (k = g*4 + 0..3, n = 2*r)     [EVEN cols 0,2,...,30]
//       b16x4[1] = (k = g*4 + 0..3, n = 2*r + 1) [ODD  cols 1,3,...,31]
__device__ __forceinline__ Bf16x8 ds_read_m32x16_bf16(const void* lds_lane_ptr) {
    Bf16x8 out{};
#if defined(__gfx936__) || defined(__gfx938__)
    auto* ptr = (__attribute__((address_space(3))) short*)const_cast<void*>(lds_lane_ptr);
    out.i16x8 = __builtin_hcu_ds_read_m32x16_bf16(ptr);
#else
    (void)lds_lane_ptr;
#endif
    return out;
}

__device__ __forceinline__ Bf16x8 ds_read_m32x16_bf16_alt(const void* lds_lane_ptr) {
    Bf16x8 out{};
#if defined(__gfx936__) || defined(__gfx938__)
    auto* ptr = (__attribute__((address_space(3))) short*)const_cast<void*>(lds_lane_ptr);
    out.i16x8 = __builtin_hcu_ds_read_m32x16_bf16_alt(ptr);
#else
    (void)lds_lane_ptr;
#endif
    return out;
}

// ============================================================================
// MMAC 16x16x16 BF16 & 16x16x8 FP32 (portable gfx936 & gfx938)
// ============================================================================
// Silicon-verified fragment layout for wave64 (`r = lane & 15`, `g = lane >> 4`, `i in 0..3`):
//   A [16, 16]: 4 BF16s at (row = r, k = g * 4 + i)
//   B [16, 16]: 4 BF16s at (k = g * 4 + i, col = r)  [matches ds_read_m32x16_bf16]
//   C [16, 16] (portable std / lit=0, lts=0):
//       C[i] = (row = r, col = g + 4 * i)  (4-strided: {0,4,8,12}, {1,5,9,13}, ...)
__device__ __forceinline__ vec4_fp32 mmac_f32_16x16x16_bf16(
    vec4_bf16 a, vec4_bf16 b, vec4_fp32 c) {
#if defined(__gfx936__) || defined(__gfx938__)
    vec4_fp32 out = __builtin_hcu_mmac_f32_16x16x16_bf16(a, b, c);
    // 0-instruction convergence anchor: Clang 18 omits `convergent` on HCU MMAC builtins,
    // which otherwise lets LLVM sink v_mmac under divergent EXEC masks on partial chunks.
    asm volatile("" : "+v"(out));
    return out;
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ vec4_fp32 mmac_f32_16x16x8_f32(
    vec2_fp32 a, vec2_fp32 b, vec4_fp32 c) {
#if defined(__gfx936__) || defined(__gfx938__)
    vec4_fp32 out = __builtin_hcu_mmac_16x16x8_f32(a, b, c);
    asm volatile("" : "+v"(out));
    return out;
#else
    (void)a; (void)b;
    return c;
#endif
}

// ============================================================================
// Strictly gfx938-ONLY Fast Primitives (compiler rejects on gfx936!)
// Verified on gfx938.
// ============================================================================
#if defined(__gfx938__)
// MMAC 16x16x16 BF16 with lit/lts output layout modifiers (gfx938-only):
//   - (Lit=1, Lts=0): C[i] = (row = r, col = g * 4 + i)  [4 contiguous cols -> 0-shuffle chained A or vec4 store]
//   - (Lit=0, Lts=1): C[i] = (row = g + 4 * i, col = r)  [transposed 4-strided]
//   - (Lit=1, Lts=1): C[i] = (row = g * 4 + i, col = r)  [transposed 4 contiguous rows]
template <int Lit = 1, int Lts = 0>
__device__ __forceinline__ vec4_fp32 mmac_f32_16x16x16_bf16_lit_lts_gfx938(
    vec4_bf16 a, vec4_bf16 b, vec4_fp32 c) {
    vec4_fp32 out = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, Lit, Lts);
    // 0-instruction convergence anchor (prevents LLVM sinking v_mmac under s_and_saveexec_b64).
    asm volatile("" : "+v"(out));
    return out;
}

__device__ __forceinline__ vec4_uint make_row_strided_resource_gfx938(
    const void* ptr, int row_stride_elems) {
    const std::uint64_t addr = reinterpret_cast<std::uint64_t>(ptr);
    const std::uint32_t lo = static_cast<std::uint32_t>(readfirstlane(static_cast<int>(addr & 0xFFFFFFFFull)));
    const std::uint32_t hi = static_cast<std::uint32_t>(readfirstlane(static_cast<int>(addr >> 32)));
    const std::uint32_t stride = static_cast<std::uint32_t>(readfirstlane(row_stride_elems));
    return vec4_uint{lo, hi, stride, 0u};
}

// MLS transposed 32x32 BF16 load to LDS (`s_nop 4` + `matrix_load_32x32_b16 %rsrc, %lds t lds`).
// Pair with `ds_read_mt16x32_bf16_alt2_gfx938(lds + lane*8)` (rows 0..15) and `+ 512 + lane*8` (rows 16..31).
__device__ __forceinline__ void publish_32x32_bf16_t_gfx938(
    void* lds_ptr, const void* src_ptr, int row_stride_elems) {
    const int lds_addr = readfirstlane(static_cast<int>(reinterpret_cast<std::uintptr_t>(lds_ptr)));
    const vec4_uint rsrc = make_row_strided_resource_gfx938(src_ptr, row_stride_elems);
    asm volatile(
        "s_nop 4\n\t"
        "matrix_load_32x32_b16 %0, %1 t lds\n"
        :
        : "s"(rsrc), "s"(lds_addr)
        : "memory");
}

// Reads transposed 16x32 BF16 tile published by `publish_32x32_bf16_t_gfx938`:
//   b16x4[0] = src[r, g*4 + 0..3], b16x4[1] = src[r, 16 + g*4 + 0..3].
__device__ __forceinline__ Bf16x8 ds_read_mt16x32_bf16_alt2_gfx938(const void* lds_lane_ptr) {
    Bf16x8 out{};
    auto* ptr = (__attribute__((address_space(3))) short*)const_cast<void*>(lds_lane_ptr);
    out.i16x8 = __builtin_hcu_ds_read_mt16x32_bf16_alt2(ptr);
    return out;
}

// MLS non-transposed 32x32 BF16 load to LDS (`lds_addr | 0x80000000`, no `t` modifier).
// Pair with `ds_read_matrix_trans_format_bf16_gfx938<0>(lds)` (rows 0..15) and `<1024>(lds)` (rows 16..31).
// Uses M0 + imm offset with zero per-lane VGPR address arithmetic.
__device__ __forceinline__ void publish_32x32_bf16_matrix_gfx938(
    void* lds_ptr, const void* src_ptr, int row_stride_elems) {
    const unsigned lds_addr =
        static_cast<unsigned>(readfirstlane(static_cast<int>(reinterpret_cast<std::uintptr_t>(lds_ptr)))) |
        0x80000000u;
    const vec4_uint rsrc = make_row_strided_resource_gfx938(src_ptr, row_stride_elems);
    asm volatile(
        "matrix_load_32x32_b16 %0, %1 lds\n"
        :
        : "s"(rsrc), "s"(lds_addr)
        : "memory");
}

template <int ImmByteOff = 0>
__device__ __forceinline__ Bf16x8 ds_read_matrix_trans_format_bf16_gfx938(const void* lds_base_ptr) {
    Bf16x8 out{};
    auto* ptr = (__attribute__((address_space(3))) short*)const_cast<void*>(lds_base_ptr);
    out.i16x8 = __builtin_hcu_ds_read_matrix_trans_format_bf16(ptr, ImmByteOff, 2, 1, 0);
    return out;
}
#endif  // defined(__gfx938__)

}  // namespace flashqla::gfx938::prim
