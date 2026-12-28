// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Shared Chunk-32 & Recurrent Device Primitives for Mamba-2, GDP, and GDN-2
// on gfx936 (80 CU) and gfx938 (64 CU).
//
// Hardware invariants:
//   - wave64, 64 KiB LDS/CU, <= 21.3 KiB LDS/CTA on chunk pipelines (3 CTAs/CU = 24 waves/CU),
//     0 B LDS on DECODE & TARGET_VERIFY recurrent kernels.
//   - 0 VGPR/SGPR spills, 0 private scratch, 0 global/buffer/flat atomics, 0 flat_* ops.
//   - All gfx938-only builtins strictly guarded by `#if defined(__gfx938__)`, with
//     exact 4g+i <-> g+4i involution & branchless IEEE-754 RNE on gfx936.

#pragma once

#include "hcu_la_c_api.h"

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#ifndef FLASHQLA_GFX938_DECODE_IMPL
#define FLASHQLA_GFX938_DECODE_IMPL
#endif
#include "ops/gdn/gfx936-gfx938/decode_gfx938.h"
#endif

namespace hcu_la::ops::common::gfx938 {

inline constexpr float kLog2E = 1.4426950408889634F;
inline constexpr float kLn2 = 0.6931471805599453F;
inline constexpr std::size_t kAlignBytes = 256u;

inline constexpr std::size_t align_up(std::size_t x, std::size_t a = kAlignBytes) noexcept {
    const std::size_t r = x % a;
    return r == 0u ? x : (x + (a - r));
}

inline float resolve_scale(float scale, std::uint32_t flags, int head_dim_k) noexcept {
    if ((flags & HCU_LA_FLAG_LITERAL_ZERO_SCALE) != 0u) {
        return 0.0F;
    }
    if (scale != 0.0F) {
        return scale;
    }
    return (head_dim_k == 64) ? 0.125F : 0.08838834764831845F;
}

inline int derive_chunks(const HcuLaTopology& t, int cq) noexcept {
    if (t.total_chunks > 0) {
        return t.total_chunks;
    }
    if (t.num_tokens <= 0 || cq <= 0) {
        return 0;
    }
    if (t.is_varlen == 0) {
        if (t.batch_size <= 0) return 0;
        const int per_seq = t.num_tokens / t.batch_size;
        return t.batch_size * ((per_seq + cq - 1) / cq);
    }
    if (t.host_cu_seqlens != nullptr && t.num_sequences > 0) {
        int acc = 0;
        for (int s = 0; s < t.num_sequences; ++s) {
            const std::int64_t len = t.host_cu_seqlens[s + 1] - t.host_cu_seqlens[s];
            if (len < 0) return 0;
            if (len > 0) {
                acc += static_cast<int>((len + cq - 1) / cq);
            }
        }
        return acc;
    }
    return (t.num_tokens + cq - 1) / cq + t.num_sequences;
}

#if defined(__HIPCC__)
namespace dev {

namespace prim = ::flashqla::gfx938::prim;

// Bank-conflict-free BF16 row stride for ds_read_b64 across 16x4 wave64 tiles:
// (Dim + 4) uint16_t = (Dim/2 + 2) dwords, mod 32 == 2 -> 0% bank conflict in all 4 phases.
template <int Dim>
inline constexpr int kPadBf16 = Dim + 4;

template <typename T>
__device__ __forceinline__ const __attribute__((address_space(1))) T* gptr_const(const void* p) {
    return (const __attribute__((address_space(1))) T*)(reinterpret_cast<std::uintptr_t>(p));
}

template <typename T>
__device__ __forceinline__ __attribute__((address_space(1))) T* gptr_mut(void* p) {
    return (__attribute__((address_space(1))) T*)(reinterpret_cast<std::uintptr_t>(p));
}

template <typename T>
__device__ __forceinline__ T* keep_in_vgpr(T* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(p));
#endif
    return p;
}

__device__ __forceinline__ int no_licm(int x) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(x));
#endif
    return x;
}

template <typename T>
__device__ __forceinline__ T keep_vgpr_val(T x) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(x));
#endif
    return x;
}

template <typename ArgsT>
__device__ __forceinline__ const __attribute__((address_space(3))) ArgsT* stage_args_lds(
    ArgsT& lds_dst, const ArgsT& src_args, int tid) {
    constexpr int kWords = static_cast<int>(sizeof(ArgsT) / sizeof(std::uint32_t));
    const auto* src = reinterpret_cast<const std::uint32_t*>(&src_args);
    auto* dst = (__attribute__((address_space(3))) std::uint32_t*)(&lds_dst);
    if (tid < kWords) {
        dst[tid] = src[tid];
    }
    __syncthreads();
    auto* p = (const __attribute__((address_space(3))) ArgsT*)(&lds_dst);
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(p) :: "memory");
#endif
    return p;
}

__device__ __forceinline__ float hw_exp2(float x) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx938__))
    float out;
    asm("v_exp_f32_e32 %0, %1" : "=v"(out) : "v"(x));
    return out;
#else
    return prim::fast_exp2f(x);
#endif
}

__device__ __forceinline__ float hw_log2(float x) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx938__))
    float out;
    asm("v_log_f32_e32 %0, %1" : "=v"(out) : "v"(x));
    return out;
#else
    return prim::fast_log2f(x);
#endif
}

__device__ __forceinline__ float hw_exp(float x) {
    return hw_exp2(x * kLog2E);
}

__device__ __forceinline__ float rcp_exact(float x) {
#pragma clang fp contract(off)
    const float r = prim::fast_rcpf(x);
    return r * fmaf(-x, r, 2.0F);
}

__device__ __forceinline__ float rsqrt_exact(float x) {
#pragma clang fp contract(off)
    const float y0 = prim::fast_rsqrtf(x);
    const float y1 = fmaf(y0, fmaf(-0.5F * x, y0 * y0, 0.5F), y0);
    return (x > 1.0e-36F && x < 1.0e36F) ? y1 : y0;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
#pragma clang fp contract(off)
    return rcp_exact(1.0F + hw_exp2(fminf(-x * kLog2E, 88.0F)));
}

__device__ __forceinline__ float silu_f32(float x) {
#pragma clang fp contract(off)
    return x * sigmoid_f32(x);
}

__device__ __forceinline__ float softplus_f32(float x, float beta, float inv_beta, float thresh) {
#pragma clang fp contract(off)
    const float bx = beta * x;
    if (bx > thresh) return x;
    return (hw_log2(1.0F + hw_exp2(bx * kLog2E)) * kLn2) * inv_beta;
}

__device__ __forceinline__ float softplus_grad_f32(float x, float beta, float thresh) {
#pragma clang fp contract(off)
    const float bx = beta * x;
    if (bx > thresh) return 1.0F;
    return sigmoid_f32(bx);
}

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

// Architecture-adaptive 16x16x16 BF16 MMAC (lit=1 contiguous on gfx938, jump on gfx936).
__device__ __forceinline__ prim::vec4_fp32 mmac_bf16(
    prim::vec4_bf16 a, prim::vec4_bf16 b, prim::vec4_fp32 c) {
#if defined(__gfx938__)
    return prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(a, b, c);
#else
    return prim::mmac_f32_16x16x16_bf16(a, b, c);
#endif
}

// Applies the exact 4g+i <-> g+4i involution on gfx936 (0 instructions on gfx938).
__device__ __forceinline__ prim::vec4_fp32 mmac_to_contig(prim::vec4_fp32 c, int r, int g) {
#if defined(__gfx938__)
    (void)r;
    (void)g;
    return c;
#elif defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t u0 = __float_as_uint(c[0]);
    const std::uint32_t u1 = __float_as_uint(c[1]);
    const std::uint32_t u2 = __float_as_uint(c[2]);
    const std::uint32_t u3 = __float_as_uint(c[3]);
    const std::uint32_t ug = static_cast<std::uint32_t>(g);
    const std::uint32_t m0 = 0u - (ug & 1u);
    const std::uint32_t m1 = 0u - ((ug >> 1) & 1u);
    const std::uint32_t s0 = bfi_u32(m0, u0, u1);
    const std::uint32_t s1 = bfi_u32(m0, u2, u3);
    const std::uint32_t t0 =
        __float_as_uint(prim::shfl_swap_f32<16>(__uint_as_float(s0)));
    const std::uint32_t t1 =
        __float_as_uint(prim::shfl_swap_f32<16>(__uint_as_float(s1)));
    const std::uint32_t a0 = bfi_u32(m0, t0, u0);
    const std::uint32_t a1 = bfi_u32(m0, u1, t0);
    const std::uint32_t a2 = bfi_u32(m0, t1, u2);
    const std::uint32_t a3 = bfi_u32(m0, u3, t1);
    const int src_lane2 = ((g ^ 2) << 4) | r;
    const std::uint32_t p0 = bfi_u32(m1, a0, a2);
    const std::uint32_t p1 = bfi_u32(m1, a1, a3);
    const std::uint32_t w0 =
        __float_as_uint(prim::bpermute_f32(__uint_as_float(p0), src_lane2));
    const std::uint32_t w1 =
        __float_as_uint(prim::bpermute_f32(__uint_as_float(p1), src_lane2));
    return prim::vec4_fp32{
        __uint_as_float(bfi_u32(m1, w0, a0)),
        __uint_as_float(bfi_u32(m1, w1, a1)),
        __uint_as_float(bfi_u32(m1, a2, w0)),
        __uint_as_float(bfi_u32(m1, a3, w1))};
#else
    (void)r;
    (void)g;
    return c;
#endif
}

// Column index inside a 16-column tile held by component i (0..3) of raw MMAC accumulator
// (col = 4*g + i on gfx938 with lit=1; col = g + 4*i on gfx936).
__device__ __forceinline__ int mmac_raw_col16(int g, int i) {
#if defined(__gfx938__)
    return g * 4 + i;
#else
    return g + i * 4;
#endif
}

__device__ __forceinline__ prim::vec4_bf16 pack_bf16x4(prim::vec4_fp32 x) {
    return prim::vec4_bf16{
        prim::f32_to_bf16_fast(x[0]),
        prim::f32_to_bf16_fast(x[1]),
        prim::f32_to_bf16_fast(x[2]),
        prim::f32_to_bf16_fast(x[3])};
}

__device__ __forceinline__ prim::vec4_bf16 load_lds_bf16x4(
    const std::uint16_t* row_ptr, int col_off) {
    const auto* p = (const __attribute__((address_space(3))) std::uint64_t*)(row_ptr + col_off);
    const std::uint64_t raw = *p;
    prim::vec4_bf16 out;
    __builtin_memcpy(&out, &raw, sizeof(out));
    return out;
}

__device__ __forceinline__ void store_lds_bf16x4(
    std::uint16_t* row_ptr, int col_off, prim::vec4_bf16 v) {
    std::uint64_t raw = 0ULL;
    __builtin_memcpy(&raw, &v, sizeof(raw));
    auto* p = (__attribute__((address_space(3))) std::uint64_t*)(row_ptr + col_off);
    *p = raw;
}

// Safe synchronous column-parallel exact FP32 forward substitution for A = (I + L)^{-1}:
// Column `j = tid` (for `tid < 32`) reads `L[i][k]` from `mat[i][k]` (`i > k`) BEFORE overwriting?
// Notice: in forward substitution for column `j`, `A[i, j] = -sum_{k=j}^{i-1} L[i, k] * A[k, j]`!
// Thread `j` ONLY writes `A[i, j]` in its OWN column `j`, while reading `L[i, k]` for `k >= j`!
// Wait: for `k > j`, thread `k` writes `A[i, k]` into `mat[i][k]`!
// If we step `i = 0 .. 31` with wave64 lockstep (`tid < 32` is ALL inside wave 0!!):
// At step `i`, EVERY lane `j < i` in wave 0 first reads `L[i][j..i-1]` (via `mat[i][k]`) BEFORE ANY lane writes `mat[i][col]`!!
__device__ __forceinline__ void invert_unit_lower_32x32_wave0(
    float (&mat)[32][33], int valid_rows, int tid) {
#pragma clang fp contract(off)
    if (tid < 64) {
        const int col = tid & 31;
        const bool active_lane = (tid < 32);
#pragma unroll 1
        for (int i = 0; i < 32; ++i) {
            float a_ij = 0.0F;
            if (active_lane && i < valid_rows && col < valid_rows) {
                if (i == col) {
                    a_ij = 1.0F;
                } else if (col < i) {
                    float acc = 0.0F;
                    for (int k = col; k < i; ++k) {
                        acc = fmaf(-mat[i][k], mat[k][col], acc);
                    }
                    a_ij = acc;
                }
            }
            // Wave64 SIMD lockstep + wait_lgkmcnt<0>() guarantees all lanes 0..31 finish reading
            // row `i` of `mat` before any lane writes `mat[i][col]`!
            prim::wait_lgkmcnt<0>();
            if (active_lane) {
                mat[i][col] = a_ij;
            }
            prim::wait_lgkmcnt<0>();
        }
    }
}

__device__ __forceinline__ std::int64_t load_i64_uniform(const std::int64_t* ptr, int idx) {
    const std::uint64_t raw = gptr_const<std::uint64_t>(ptr)[idx];
    return static_cast<std::int64_t>(prim::readfirstlane_u64(raw));
}

__device__ __forceinline__ std::int64_t resolve_slot_uniform(
    const void* idx_ptr, int seq_idx, int is_i64) {
    if (idx_ptr == nullptr) {
        return static_cast<std::int64_t>(seq_idx);
    }
    if (is_i64 != 0) {
        const std::uint64_t raw = gptr_const<std::uint64_t>(idx_ptr)[seq_idx];
        return static_cast<std::int64_t>(prim::readfirstlane_u64(raw));
    }
    const int v = gptr_const<std::int32_t>(idx_ptr)[seq_idx];
    return static_cast<std::int64_t>(prim::readfirstlane(v));
}

__device__ __forceinline__ bool slot_valid(std::int64_t slot, std::int64_t num_slots) {
    if (slot < 0) return false;
    if (num_slots > 0 && slot >= num_slots) return false;
    return true;
}

__device__ __forceinline__ bool seq_has_init_state(
    const std::uint8_t* d_has_init, int seq_idx) {
    if (d_has_init == nullptr) return true;
    const int v = static_cast<int>(gptr_const<std::uint8_t>(d_has_init)[seq_idx]);
    return prim::readfirstlane(v) != 0;
}

// Workspace-free varlen & dense chunk locator (works both with d_chunk_offsets != nullptr
// and with d_chunk_offsets == nullptr via O(num_sequences) uniform scalar scan).
__device__ __forceinline__ bool locate_chunk(
    int is_varlen,
    int cq,
    int per_seq_tokens,
    int num_sequences,
    int total_chunks,
    const std::int64_t* d_cu_seqlens,
    const std::int64_t* d_chunk_offsets,
    int chunk_id,
    std::int64_t& tok0_out,
    int& valid_rows_out,
    int& seq_out,
    int& local_chunk_out,
    int& seq_num_chunks_out) {
    if (chunk_id < 0 || chunk_id >= total_chunks || cq <= 0) return false;
    if (is_varlen == 0) {
        if (per_seq_tokens <= 0) return false;
        const int c_per_seq = (per_seq_tokens + cq - 1) / cq;
        const int seq = chunk_id / c_per_seq;
        if (seq >= num_sequences) return false;
        const int lc = chunk_id - seq * c_per_seq;
        tok0_out = static_cast<std::int64_t>(seq) * static_cast<std::int64_t>(per_seq_tokens) +
                   static_cast<std::int64_t>(lc) * static_cast<std::int64_t>(cq);
        const int rem = per_seq_tokens - lc * cq;
        if (rem <= 0) return false;
        valid_rows_out = (rem < cq) ? rem : cq;
        seq_out = seq;
        local_chunk_out = lc;
        seq_num_chunks_out = c_per_seq;
        return true;
    }
    if (d_cu_seqlens == nullptr || num_sequences <= 0) return false;
    if (d_chunk_offsets != nullptr) {
        const std::int64_t valid_total = load_i64_uniform(d_chunk_offsets, num_sequences);
        if (static_cast<std::int64_t>(chunk_id) >= valid_total) return false;
        int lo = 0;
        int hi = num_sequences - 1;
        while (lo < hi) {
            const int mid = lo + ((hi - lo + 1) >> 1);
            if (load_i64_uniform(d_chunk_offsets, mid) <= static_cast<std::int64_t>(chunk_id)) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        const std::int64_t c0 = load_i64_uniform(d_chunk_offsets, lo);
        const std::int64_t c1 = load_i64_uniform(d_chunk_offsets, lo + 1);
        if (static_cast<std::int64_t>(chunk_id) < c0 || static_cast<std::int64_t>(chunk_id) >= c1) {
            return false;
        }
        const std::int64_t t_beg = load_i64_uniform(d_cu_seqlens, lo);
        const std::int64_t t_end = load_i64_uniform(d_cu_seqlens, lo + 1);
        const int lc = static_cast<int>(static_cast<std::int64_t>(chunk_id) - c0);
        tok0_out = t_beg + static_cast<std::int64_t>(lc) * static_cast<std::int64_t>(cq);
        const std::int64_t rem = t_end - tok0_out;
        if (rem <= 0) return false;
        valid_rows_out = (rem < static_cast<std::int64_t>(cq)) ? static_cast<int>(rem) : cq;
        seq_out = lo;
        local_chunk_out = lc;
        seq_num_chunks_out = static_cast<int>(c1 - c0);
        return true;
    }

    // Fallback when d_chunk_offsets == nullptr (0 B workspace varlen):
    std::int64_t acc_c = 0;
    std::int64_t t_prev = load_i64_uniform(d_cu_seqlens, 0);
    for (int s = 0; s < num_sequences; ++s) {
        const std::int64_t t_next = load_i64_uniform(d_cu_seqlens, s + 1);
        const std::int64_t len = t_next - t_prev;
        if (len > 0) {
            const std::int64_t sc = (len + static_cast<std::int64_t>(cq) - 1) / static_cast<std::int64_t>(cq);
            if (static_cast<std::int64_t>(chunk_id) < acc_c + sc) {
                const int lc = static_cast<int>(static_cast<std::int64_t>(chunk_id) - acc_c);
                tok0_out = t_prev + static_cast<std::int64_t>(lc) * static_cast<std::int64_t>(cq);
                const std::int64_t rem = t_next - tok0_out;
                valid_rows_out = (rem < static_cast<std::int64_t>(cq)) ? static_cast<int>(rem) : cq;
                seq_out = s;
                local_chunk_out = lc;
                seq_num_chunks_out = static_cast<int>(sc);
                return true;
            }
            acc_c += sc;
        }
        t_prev = t_next;
    }
    return false;
}

__device__ __forceinline__ void locate_seq(
    int is_varlen,
    int cq,
    int per_seq_tokens,
    int num_sequences,
    const std::int64_t* d_cu_seqlens,
    const std::int64_t* d_chunk_offsets,
    int seq_idx,
    std::int64_t& tok0_out,
    int& seq_tokens_out,
    int& chunk0_out,
    int& seq_chunks_out) {
    tok0_out = 0;
    seq_tokens_out = 0;
    chunk0_out = 0;
    seq_chunks_out = 0;
    if (seq_idx < 0 || seq_idx >= num_sequences || cq <= 0) return;
    if (is_varlen == 0) {
        const int sc = (per_seq_tokens > 0) ? ((per_seq_tokens + cq - 1) / cq) : 0;
        tok0_out = static_cast<std::int64_t>(seq_idx) * static_cast<std::int64_t>(per_seq_tokens);
        seq_tokens_out = per_seq_tokens;
        chunk0_out = seq_idx * sc;
        seq_chunks_out = sc;
        return;
    }
    if (d_cu_seqlens == nullptr) return;
    if (d_chunk_offsets != nullptr) {
        const std::int64_t t0 = load_i64_uniform(d_cu_seqlens, seq_idx);
        const std::int64_t t1 = load_i64_uniform(d_cu_seqlens, seq_idx + 1);
        const std::int64_t c0 = load_i64_uniform(d_chunk_offsets, seq_idx);
        const std::int64_t c1 = load_i64_uniform(d_chunk_offsets, seq_idx + 1);
        tok0_out = t0;
        seq_tokens_out = (t1 > t0) ? static_cast<int>(t1 - t0) : 0;
        chunk0_out = static_cast<int>(c0);
        seq_chunks_out = (c1 > c0) ? static_cast<int>(c1 - c0) : 0;
        return;
    }
    std::int64_t acc_c = 0;
    std::int64_t t_prev = load_i64_uniform(d_cu_seqlens, 0);
    for (int s = 0; s <= seq_idx; ++s) {
        const std::int64_t t_next = load_i64_uniform(d_cu_seqlens, s + 1);
        const std::int64_t len = (t_next > t_prev) ? (t_next - t_prev) : 0;
        const int sc = (len > 0) ? static_cast<int>((len + cq - 1) / cq) : 0;
        if (s == seq_idx) {
            tok0_out = t_prev;
            seq_tokens_out = static_cast<int>(len);
            chunk0_out = static_cast<int>(acc_c);
            seq_chunks_out = sc;
            return;
        }
        acc_c += sc;
        t_prev = t_next;
    }
}

// Pure-DPP 16-lane quarter-wave reduction + readlane extraction.
__device__ __forceinline__ void quad16_sum(
    float x, float& s0, float& s1, float& s2, float& s3) {
#pragma clang fp contract(off)
#if defined(__gfx936__) || defined(__gfx938__)
    float xv[1] = {x};
    float r0[1], r1[1], r2[1], r3[1];
    ::flashqla::gfx938::decode::detail::dec_quad16_sum_batch(xv, r0, r1, r2, r3);
    s0 = r0[0];
    s1 = r1[0];
    s2 = r2[0];
    s3 = r3[0];
#else
    s0 = s1 = s2 = s3 = x;
#endif
}

// Pure 4-op VALU DPP 16-lane all-reduce within each quarter-wave (0 SGPRs, 0 readlane, 0 lgkmcnt).
__device__ __forceinline__ float row16_sum_dpp(float x) {
#pragma clang fp contract(off)
#if defined(__gfx936__) || defined(__gfx938__)
    return ::flashqla::gfx938::decode::detail::dec_sum16_lanes(x, 0);
#else
    return x;
#endif
}

}  // namespace dev
#endif  // __HIPCC__

}  // namespace hcu_la::ops::common::gfx938
