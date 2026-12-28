// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Zero-LDS, zero-workspace GDN Recurrent & Speculative TARGET_VERIFY (T_q in [1..16],
// linear MTP chain + EAGLE tree, K-first & V-first, mixed FP32/BF16 states) for gfx936/gfx938.

#define FLASHQLA_GFX938_DECODE_IMPL
#include "ops/gdn/gfx936-gfx938/decode_gfx938.h"

#include <cmath>
#include <cstdint>

namespace flashqla::gfx938::decode {
namespace {

using namespace flashqla::gfx938::decode::detail;

enum GdnVerifyFlagBit : std::uint32_t {
    kGvIdxI32          = 1u << 0,
    kGvCommitFinal     = 1u << 1,
    kGvInitBf16        = 1u << 2,
    kGvFinalBf16       = 1u << 3,
    kGvInterBf16       = 1u << 4,
    kGvUseL2Norm       = 1u << 5,
    kGvFuseBetaSigmoid = 1u << 6,
    kGvAllowNegEigval  = 1u << 7,
    kGvSafeGate        = 1u << 8,
    kGvDtBiasBf16      = 1u << 9,
    kGvGatingFp32      = 1u << 10,
    kGvPagedInit       = 1u << 11,
    kGvPagedFinal      = 1u << 12,
};

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx938__))

using GvConstU8  = const __attribute__((address_space(1))) std::uint8_t;
using GvConstU16 = const __attribute__((address_space(1))) std::uint16_t;
using GvMutU16   = __attribute__((address_space(1))) std::uint16_t;
using GvConstU32 = const __attribute__((address_space(1))) std::uint32_t;
using GvMutU32   = __attribute__((address_space(1))) std::uint32_t;
using GvConstI32 = const __attribute__((address_space(1))) std::int32_t;
using GvConstI64 = const __attribute__((address_space(1))) std::int64_t;
using GvConstF32 = const __attribute__((address_space(1))) float;
using GvConstU2  = const __attribute__((address_space(1))) DecU2Aligned4;
using GvMutU2    = __attribute__((address_space(1))) DecU2Aligned4;
using GvConstU4  = const __attribute__((address_space(1))) DecU4Aligned4;
using GvConstF4  = const __attribute__((address_space(1))) DecF4Aligned4;
using GvMutF4    = __attribute__((address_space(1))) DecF4Aligned4;
typedef DecF2 GvF2Aligned4 __attribute__((aligned(4)));
using GvConstF2  = const __attribute__((address_space(1))) GvF2Aligned4;
using GvMutF2    = __attribute__((address_space(1))) GvF2Aligned4;

// Keep 64-bit pointers & strides in VGPRs so LLVM never hoists 20+ pointers into SGPRs
// across the T_q loop (guarantees SGPR < 60, 0 SGPR spills, 0 v_writelane_b32, 0 flat_*!).
template <typename T>
__device__ __forceinline__ T* gv_vptr(T* p) {
    asm volatile("" : "+v"(p));
    return p;
}

__device__ __forceinline__ std::int64_t gv_vi64(std::int64_t x) {
    asm volatile("" : "+v"(x));
    return x;
}

__device__ __forceinline__ int gv_vi32(int x) {
    asm volatile("" : "+v"(x));
    return x;
}

__device__ __forceinline__ float gv_vflt(float x) {
    asm volatile("" : "+v"(x));
    return x;
}

__device__ __forceinline__ int gv_rfl_i32(int v) {
    return prim::readfirstlane(v);
}

__device__ __forceinline__ float gv_softplus(float x, float sp_beta, float inv_sp_beta, float thresh) {
#pragma clang fp contract(off)
    constexpr float kLog2E = 1.4426950408889634F;
    constexpr float kLn2 = 0.6931471805599453F;
    const float bx = sp_beta * x;
    const float bx_safe = fminf(bx, thresh);
    const float sp = inv_sp_beta * (dec_log2f(1.0F + dec_exp2f(bx_safe * kLog2E)) * kLn2);
    return (bx <= thresh) ? sp : x;
}

__device__ __forceinline__ float gv_sigmoid(float x) {
#pragma clang fp contract(off)
    constexpr float kLog2E = 1.4426950408889634F;
    const float neg_x_l2 = fminf(-x * kLog2E, 88.0F);
    return dec_rcp_exact(1.0F + dec_exp2f(neg_x_l2));
}

// Zero-LDS, zero-readlane wave64 reduction (2 DPP ops + 4 ds_bpermute ops, max_lgkm = 1).
__device__ __forceinline__ float gv_wave64_sum(float x, int lane) {
    (void)lane;
    return prim::warp_sum_64(x);
}

__device__ __forceinline__ void gv_k16_sum_f4(DecF2& lo, DecF2& hi, int lane) {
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

__device__ __forceinline__ void gv_k16_sum_pair(float& a, float& b, int lane) {
#pragma clang fp contract(off)
#pragma unroll
    for (int mask = 4; mask <= 32; mask <<= 1) {
        const std::uint32_t addr = static_cast<std::uint32_t>(lane ^ mask) << 2;
        float pa, pb;
        asm volatile(
            "ds_bpermute_b32 %0, %2, %3\n\t"
            "ds_bpermute_b32 %1, %2, %4\n\t"
            "s_waitcnt lgkmcnt(0)"
            : "=&v"(pa), "=&v"(pb)
            : "v"(addr), "v"(a), "v"(b));
        a += pa;
        b += pb;
    }
}

__device__ __forceinline__ std::int64_t gv_resolve_slot(
    const void* idx_ptr, std::uint32_t uflags, int b) {
    if (idx_ptr == nullptr) return static_cast<std::int64_t>(b);
    if ((uflags & kGvIdxI32) != 0u) {
        const auto* p = ((GvConstI32*)(gv_vptr(idx_ptr))) + b;
        return static_cast<std::int64_t>(*p);
    }
    const auto* p = ((GvConstI64*)(gv_vptr(idx_ptr))) + b;
    return *p;
}

__device__ __forceinline__ bool gv_slot_valid(std::int64_t slot, std::int64_t num_slots) {
    return slot >= 0 && (num_slots <= 0 || slot < num_slots);
}

__device__ __forceinline__ bool gv_has_init(const std::uint8_t* ptr, int b) {
    if (ptr == nullptr) return true;
    const auto* p = ((GvConstU8*)(gv_vptr(ptr))) + b;
    return (*p) != 0u;
}

__device__ __forceinline__ void gv_vfirst_load_8rows(
    const void* base_ptr, std::int64_t head_elem_off, bool is_bf16, int v_base, int lane, DecF2 (&h)[8]) {
    const std::int64_t row0_elem = head_elem_off + static_cast<std::int64_t>(v_base) * 128LL;
    if (is_bf16) {
        const auto* base_u32 = (GvConstU32*)(((GvConstU16*)(gv_vptr(base_ptr))) + row0_elem);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            h[j] = dec_decode_bf16x2(base_u32[j * 64 + lane]);
        }
    } else {
        const auto* base_f2 = (GvConstF2*)(((GvConstF32*)(gv_vptr(base_ptr))) + row0_elem);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            h[j] = base_f2[j * 64 + lane];
        }
    }
}

__device__ __forceinline__ void gv_vfirst_store_8rows(
    void* base_ptr, std::int64_t head_elem_off, bool is_bf16, int v_base, int lane, const DecF2 (&h)[8]) {
    const std::int64_t row0_elem = head_elem_off + static_cast<std::int64_t>(v_base) * 128LL;
    if (is_bf16) {
        auto* base_u32 = (GvMutU32*)(((GvMutU16*)(gv_vptr(base_ptr))) + row0_elem);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            base_u32[j * 64 + lane] = dec_pack_bf16x2_rne(h[j][0], h[j][1]);
        }
    } else {
        auto* base_f2 = (GvMutF2*)(((GvMutU32*)(gv_vptr(base_ptr))) + row0_elem);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            base_f2[j * 64 + lane] = h[j];
        }
    }
}

__device__ __forceinline__ void gv_kfirst_load_8rows(
    const void* base_ptr, std::int64_t head_elem_off, bool is_bf16, int klane, int v_col, DecF4 (&h)[8]) {
    const std::int64_t off0 = head_elem_off + static_cast<std::int64_t>(klane) * 1024LL + v_col;
    if (is_bf16) {
        const auto* p_u2 = (GvConstU2*)(((GvConstU16*)(gv_vptr(base_ptr))) + off0);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const DecU2Aligned4 u = p_u2[r * 32];
            const DecF2 lo = dec_decode_bf16x2(u[0]);
            const DecF2 hi = dec_decode_bf16x2(u[1]);
            h[r] = DecF4{lo[0], lo[1], hi[0], hi[1]};
        }
    } else {
        const auto* p_f4 = (GvConstF4*)(((GvConstF32*)(gv_vptr(base_ptr))) + off0);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            h[r] = p_f4[r * 32];
        }
    }
}

__device__ __forceinline__ void gv_kfirst_store_8rows(
    void* base_ptr, std::int64_t head_elem_off, bool is_bf16, int klane, int v_col, const DecF4 (&h)[8]) {
    const std::int64_t off0 = head_elem_off + static_cast<std::int64_t>(klane) * 1024LL + v_col;
    if (is_bf16) {
        auto* p_u2 = (GvMutU2*)(((GvMutU16*)(gv_vptr(base_ptr))) + off0);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            p_u2[r * 32] = DecU2Aligned4{
                dec_pack_bf16x2_rne(h[r][0], h[r][1]),
                dec_pack_bf16x2_rne(h[r][2], h[r][3])};
        }
    } else {
        auto* p_f4 = (GvMutF4*)(((GvMutU32*)(gv_vptr(base_ptr))) + off0);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            p_f4[r * 32] = h[r];
        }
    }
}

#endif  // __HIP_DEVICE_COMPILE__ && (__gfx936__ || __gfx938__)

#if defined(__HIPCC__)

// ============================================================================
// 1. V-First Zero-LDS GDN TARGET_VERIFY (SplitV = 4, 256 thr, 8 V-rows/wave,
//    0 B LDS, 0 s_barrier, 0 v_writelane_b32!)
// ============================================================================
template <bool FuseGate>
__global__ __launch_bounds__(256, 4)
void fwd_decode_verify_vfirst_gfx938_kernel(
    const void* q_ptr,
    const void* k_ptr,
    const void* v_ptr,
    const void* g_ptr,
    const void* beta_ptr,
    const void* state_in_ptr,
    void* o_ptr,
    void* state_out_ptr,
    void* inter_state_ptr,
    const void* cache_indices_ptr,
    const void* write_cache_indices_ptr,
    const std::uint8_t* has_initial_state_ptr,
    const std::int32_t* parent_token_idx_ptr,
    const float* a_log_ptr,
    const void* dt_bias_ptr,
    std::int64_t state_slot_stride,
    std::int64_t num_state_slots,
    int q_row_stride,
    int k_row_stride,
    int v_row_stride,
    int batch_size,
    int query_tokens,
    int gqa_ratio,
    int num_value_heads,
    std::uint32_t flags,
    float scale,
    float l2norm_eps,
    float softplus_beta,
    float softplus_threshold,
    float lower_bound) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    const int bidx = gv_rfl_i32(static_cast<int>(blockIdx.x));
    const int split = bidx & 3;
    const int bh = bidx >> 2;
    const int nvh = gv_rfl_i32(num_value_heads);
    const int b = gv_rfl_i32(bh / nvh);
    if (b >= batch_size) return;
    const int hv = gv_rfl_i32(bh - b * nvh);
    const int hq = gv_rfl_i32(hv / gqa_ratio);
    const int wave = gv_rfl_i32(static_cast<int>(threadIdx.x >> 6));
    const int lane = prim::lane_id();
    const int v_base = gv_rfl_i32(split * 32 + wave * 8);
    const int tq = gv_rfl_i32(query_tokens);
    const std::uint32_t uflags = static_cast<std::uint32_t>(gv_rfl_i32(static_cast<int>(flags)));

    const std::int64_t pool_slot = gv_resolve_slot(cache_indices_ptr, uflags, b);
    const bool valid_read = gv_slot_valid(pool_slot, gv_vi64(num_state_slots));
    const bool inter_bf16 = (uflags & kGvInterBf16) != 0u;

    DecF2 h[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) h[j] = DecF2{0.0F, 0.0F};

    if (!valid_read) {
#pragma unroll 1
        for (int step = 0; step < tq; ++step) {
            const std::int64_t row = gv_vi64(static_cast<std::int64_t>(b) * tq + step);
            const std::int64_t head_slot = row * nvh + hv;
            if (lane < 4) {
                auto* o_u32 = (GvMutU32*)(((GvMutU16*)(gv_vptr(o_ptr))) + head_slot * 128LL + v_base);
                o_u32[lane] = 0u;
            }
            if (inter_state_ptr != nullptr) {
                gv_vfirst_store_8rows(inter_state_ptr, head_slot * 16384LL, inter_bf16, v_base, lane, h);
            }
        }
        return;
    }

    const bool has_init = (state_in_ptr != nullptr) && gv_has_init(has_initial_state_ptr, b);
    const bool init_bf16 = (uflags & kGvInitBf16) != 0u;
    const bool final_bf16 = (uflags & kGvFinalBf16) != 0u;
    const bool paged_init = ((uflags & kGvPagedInit) != 0u) ||
                            ((uflags & (kGvPagedInit | kGvPagedFinal)) == 0u);
    const std::int64_t contig_stride = gv_vi64(static_cast<std::int64_t>(nvh) * 16384LL);
    const std::int64_t read_stride = paged_init ? gv_vi64(state_slot_stride) : contig_stride;
    const std::int64_t read_slot = paged_init ? pool_slot : static_cast<std::int64_t>(b);
    const std::int64_t read_head_off = gv_vi64(read_slot * read_stride + static_cast<std::int64_t>(hv) * 16384LL);

    constexpr float kLog2E = 1.4426950408889634F;
    const float u_scale = gv_vflt(scale);
    const float u_eps = gv_vflt(l2norm_eps);
    const float u_sp_beta = gv_vflt(softplus_beta);
    const float u_inv_sp_beta = dec_rcp_exact(u_sp_beta);
    const float u_sp_thresh = gv_vflt(softplus_threshold);
    const float u_lb = gv_vflt(lower_bound);

    int cur_state_token = -2;
#pragma unroll 1
    for (int step = 0; step < tq; ++step) {
        const std::int64_t row = gv_vi64(static_cast<std::int64_t>(b) * tq + step);
        const std::int64_t head_slot = row * nvh + hv;
        int parent_id = step - 1;
        if (parent_token_idx_ptr != nullptr) {
            const int raw_p = gv_rfl_i32(((GvConstI32*)(gv_vptr(parent_token_idx_ptr)))[row]);
            parent_id = (step == 0 || raw_p < 0) ? -1 : raw_p;
        }
        if (parent_id != cur_state_token) {
            if (parent_id < 0) {
                if (has_init) {
                    gv_vfirst_load_8rows(state_in_ptr, read_head_off, init_bf16, v_base, lane, h);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) h[j] = DecF2{0.0F, 0.0F};
                }
            } else if (inter_state_ptr != nullptr && parent_id < step) {
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                const std::int64_t p_head = gv_vi64((static_cast<std::int64_t>(b) * tq + parent_id) * nvh + hv);
                gv_vfirst_load_8rows(inter_state_ptr, p_head * 16384LL, inter_bf16, v_base, lane, h);
            }
        }

        const auto* q_u32 = (GvConstU32*)(
            ((GvConstU16*)(gv_vptr(q_ptr))) + row * static_cast<std::int64_t>(gv_vi32(q_row_stride)) + hq * 128);
        const auto* k_u32 = (GvConstU32*)(
            ((GvConstU16*)(gv_vptr(k_ptr))) + row * static_cast<std::int64_t>(gv_vi32(k_row_stride)) + hq * 128);
        DecF2 q2 = dec_decode_bf16x2(q_u32[lane]);
        DecF2 k2 = dec_decode_bf16x2(k_u32[lane]);
        if ((uflags & kGvUseL2Norm) != 0u) {
            const float q_ss = gv_wave64_sum(fmaf(q2[0], q2[0], q2[1] * q2[1]), lane);
            const float k_ss = gv_wave64_sum(fmaf(k2[0], k2[0], k2[1] * k2[1]), lane);
            const float q_rstd = dec_rsqrt_exact(q_ss + u_eps);
            const float k_rstd = dec_rsqrt_exact(k_ss + u_eps);
            q2 = dec_pk_mul_f32(q2, DecF2{q_rstd, q_rstd});
            k2 = dec_pk_mul_f32(k2, DecF2{k_rstd, k_rstd});
        }
        q2 = dec_pk_mul_f32(q2, DecF2{u_scale, u_scale});

        float raw_g = 0.0F, beta = 0.0F;
        if constexpr (FuseGate) {
            float a_val = 0.0F, b_val = 0.0F;
            if ((uflags & kGvGatingFp32) != 0u) {
                a_val = ((GvConstF32*)(gv_vptr(g_ptr)))[head_slot];
                b_val = ((GvConstF32*)(gv_vptr(beta_ptr)))[head_slot];
            } else {
                a_val = dec_bf16_bits_to_f32(((GvConstU16*)(gv_vptr(g_ptr)))[head_slot]);
                b_val = dec_bf16_bits_to_f32(((GvConstU16*)(gv_vptr(beta_ptr)))[head_slot]);
            }
            const float a_log = fminf(((GvConstF32*)(gv_vptr(a_log_ptr)))[hv], 88.0F);
            float dt_b = 0.0F;
            if (dt_bias_ptr != nullptr) {
                dt_b = ((uflags & kGvDtBiasBf16) != 0u)
                    ? dec_bf16_bits_to_f32(((GvConstU16*)(gv_vptr(dt_bias_ptr)))[hv])
                    : ((GvConstF32*)(gv_vptr(dt_bias_ptr)))[hv];
            }
            raw_g = -dec_exp2f(a_log * kLog2E) *
                    gv_softplus(a_val + dt_b, u_sp_beta, u_inv_sp_beta, u_sp_thresh);
            beta = gv_sigmoid(b_val);
        } else {
            raw_g = ((GvConstF32*)(gv_vptr(g_ptr)))[head_slot];
            beta = ((GvConstF32*)(gv_vptr(beta_ptr)))[head_slot];
            if ((uflags & kGvFuseBetaSigmoid) != 0u) beta = gv_sigmoid(beta);
        }
        if ((uflags & kGvSafeGate) != 0u && u_lb < 0.0F) raw_g = fmaxf(raw_g, u_lb);
        if ((uflags & kGvAllowNegEigval) != 0u) beta *= 2.0F;
        const float alpha = dec_exp2f(raw_g * kLog2E);

        const auto* v_u32 = (GvConstU32*)(
            ((GvConstU16*)(gv_vptr(v_ptr))) + row * static_cast<std::int64_t>(gv_vi32(v_row_stride)) + hv * 128 + v_base);
        float v_vals[8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const DecF2 v2 = dec_decode_bf16x2(v_u32[p]);
            v_vals[2 * p + 0] = v2[0];
            v_vals[2 * p + 1] = v2[1];
        }

        const DecF2 alpha2{alpha, alpha};
        float o_vals[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            h[j] = dec_pk_mul_f32(h[j], alpha2);
            const float u_j = gv_wave64_sum(fmaf(k2[0], h[j][0], k2[1] * h[j][1]), lane);
            const float delta_j = beta * (v_vals[j] - u_j);
            h[j] = dec_pk_fma_f32(k2, DecF2{delta_j, delta_j}, h[j]);
            o_vals[j] = gv_wave64_sum(fmaf(q2[0], h[j][0], q2[1] * h[j][1]), lane);
        }

        if (lane == 0) {
            auto* o_u32 = (GvMutU32*)(((GvMutU16*)(gv_vptr(o_ptr))) + head_slot * 128LL + v_base);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                o_u32[p] = dec_pack_bf16x2_rne(o_vals[2 * p + 0], o_vals[2 * p + 1]);
            }
        }
        if (inter_state_ptr != nullptr) {
            gv_vfirst_store_8rows(inter_state_ptr, head_slot * 16384LL, inter_bf16, v_base, lane, h);
        }
        cur_state_token = step;
    }

    if ((uflags & kGvCommitFinal) != 0u && state_out_ptr != nullptr) {
        bool write_paged = true;
        std::int64_t write_slot = pool_slot;
        if (write_cache_indices_ptr != nullptr) {
            write_slot = gv_resolve_slot(write_cache_indices_ptr, uflags, b);
        } else {
            write_paged = ((uflags & kGvPagedFinal) != 0u) ||
                          ((uflags & (kGvPagedInit | kGvPagedFinal)) == 0u);
            write_slot = write_paged ? pool_slot : static_cast<std::int64_t>(b);
        }
        if (!write_paged || gv_slot_valid(write_slot, gv_vi64(num_state_slots))) {
            const std::int64_t write_stride = write_paged ? gv_vi64(state_slot_stride) : contig_stride;
            const std::int64_t write_off = gv_vi64(write_slot * write_stride + static_cast<std::int64_t>(hv) * 16384LL);
            gv_vfirst_store_8rows(state_out_ptr, write_off, final_bf16, v_base, lane, h);
        }
    }
#else
    (void)q_ptr; (void)k_ptr; (void)v_ptr; (void)g_ptr; (void)beta_ptr;
    (void)state_in_ptr; (void)o_ptr; (void)state_out_ptr; (void)inter_state_ptr;
    (void)cache_indices_ptr; (void)write_cache_indices_ptr; (void)has_initial_state_ptr;
    (void)parent_token_idx_ptr; (void)a_log_ptr; (void)dt_bias_ptr;
    (void)state_slot_stride; (void)num_state_slots; (void)q_row_stride;
    (void)k_row_stride; (void)v_row_stride; (void)batch_size; (void)query_tokens;
    (void)gqa_ratio; (void)num_value_heads; (void)flags; (void)scale;
    (void)l2norm_eps; (void)softplus_beta; (void)softplus_threshold; (void)lower_bound;
#endif
}

// ============================================================================
// 2. K-First Zero-LDS GDN TARGET_VERIFY (16 V-cols/wave, 16 K-lanes x 8 K-rows,
//    0 B LDS, 0 s_barrier, 0 v_writelane_b32!)
// ============================================================================
template <int WavesPerWg, bool FuseGate>
__global__ __launch_bounds__(WavesPerWg * 64, 4)
void fwd_decode_verify_kfirst_gfx938_kernel(
    const void* q_ptr,
    const void* k_ptr,
    const void* v_ptr,
    const void* g_ptr,
    const void* beta_ptr,
    const void* state_in_ptr,
    void* o_ptr,
    void* state_out_ptr,
    void* inter_state_ptr,
    const void* cache_indices_ptr,
    const void* write_cache_indices_ptr,
    const std::uint8_t* has_initial_state_ptr,
    const std::int32_t* parent_token_idx_ptr,
    const float* a_log_ptr,
    const void* dt_bias_ptr,
    std::int64_t state_slot_stride,
    std::int64_t num_state_slots,
    int q_row_stride,
    int k_row_stride,
    int v_row_stride,
    int batch_size,
    int query_tokens,
    int gqa_ratio,
    int num_value_heads,
    std::uint32_t flags,
    float scale,
    float l2norm_eps,
    float softplus_beta,
    float softplus_threshold,
    float lower_bound) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    static_assert(WavesPerWg == 2 || WavesPerWg == 4);
    constexpr int SplitV = 128 / (WavesPerWg * 16);
    const int bidx = gv_rfl_i32(static_cast<int>(blockIdx.x));
    const int split = bidx & (SplitV - 1);
    const int bh = bidx >> (SplitV == 4 ? 2 : 1);
    const int nvh = gv_rfl_i32(num_value_heads);
    const int b = gv_rfl_i32(bh / nvh);
    if (b >= batch_size) return;
    const int hv = gv_rfl_i32(bh - b * nvh);
    const int hq = gv_rfl_i32(hv / gqa_ratio);

    const int wave = gv_rfl_i32(static_cast<int>(threadIdx.x >> 6));
    const int lane = prim::lane_id();
    const int vgroup = lane & 3;
    const int klane = lane >> 2;
    const int v_col = split * (WavesPerWg * 16) + wave * 16 + vgroup * 4;
    const int tq = gv_rfl_i32(query_tokens);
    const std::uint32_t uflags = static_cast<std::uint32_t>(gv_rfl_i32(static_cast<int>(flags)));

    const std::int64_t pool_slot = gv_resolve_slot(cache_indices_ptr, uflags, b);
    const bool valid_read = gv_slot_valid(pool_slot, gv_vi64(num_state_slots));
    const bool inter_bf16 = (uflags & kGvInterBf16) != 0u;

    DecF4 h[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) h[r] = DecF4{0.0F, 0.0F, 0.0F, 0.0F};

    if (!valid_read) {
#pragma unroll 1
        for (int step = 0; step < tq; ++step) {
            const std::int64_t row = gv_vi64(static_cast<std::int64_t>(b) * tq + step);
            const std::int64_t head_slot = row * nvh + hv;
            if (klane == 0) {
                auto* o_u2 = (GvMutU2*)(((GvMutU16*)(gv_vptr(o_ptr))) + head_slot * 128LL);
                o_u2[v_col >> 2] = DecU2Aligned4{0u, 0u};
            }
            if (inter_state_ptr != nullptr) {
                gv_kfirst_store_8rows(inter_state_ptr, head_slot * 16384LL, inter_bf16, klane, v_col, h);
            }
        }
        return;
    }

    const bool has_init = (state_in_ptr != nullptr) && gv_has_init(has_initial_state_ptr, b);
    const bool init_bf16 = (uflags & kGvInitBf16) != 0u;
    const bool final_bf16 = (uflags & kGvFinalBf16) != 0u;
    const bool paged_init = ((uflags & kGvPagedInit) != 0u) ||
                            ((uflags & (kGvPagedInit | kGvPagedFinal)) == 0u);
    const std::int64_t contig_stride = gv_vi64(static_cast<std::int64_t>(nvh) * 16384LL);
    const std::int64_t read_stride = paged_init ? gv_vi64(state_slot_stride) : contig_stride;
    const std::int64_t read_slot = paged_init ? pool_slot : static_cast<std::int64_t>(b);
    const std::int64_t read_head_off = gv_vi64(read_slot * read_stride + static_cast<std::int64_t>(hv) * 16384LL);

    constexpr float kLog2E = 1.4426950408889634F;
    const float u_scale = gv_vflt(scale);
    const float u_eps = gv_vflt(l2norm_eps);
    const float u_sp_beta = gv_vflt(softplus_beta);
    const float u_inv_sp_beta = dec_rcp_exact(u_sp_beta);
    const float u_sp_thresh = gv_vflt(softplus_threshold);
    const float u_lb = gv_vflt(lower_bound);

    int cur_state_token = -2;
#pragma unroll 1
    for (int step = 0; step < tq; ++step) {
        const std::int64_t row = gv_vi64(static_cast<std::int64_t>(b) * tq + step);
        const std::int64_t head_slot = row * nvh + hv;
        int parent_id = step - 1;
        if (parent_token_idx_ptr != nullptr) {
            const int raw_p = gv_rfl_i32(((GvConstI32*)(gv_vptr(parent_token_idx_ptr)))[row]);
            parent_id = (step == 0 || raw_p < 0) ? -1 : raw_p;
        }
        if (parent_id != cur_state_token) {
            if (parent_id < 0) {
                if (has_init) {
                    gv_kfirst_load_8rows(state_in_ptr, read_head_off, init_bf16, klane, v_col, h);
                } else {
#pragma unroll
                    for (int r = 0; r < 8; ++r) h[r] = DecF4{0.0F, 0.0F, 0.0F, 0.0F};
                }
            } else if (inter_state_ptr != nullptr && parent_id < step) {
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                const std::int64_t p_head = gv_vi64((static_cast<std::int64_t>(b) * tq + parent_id) * nvh + hv);
                gv_kfirst_load_8rows(inter_state_ptr, p_head * 16384LL, inter_bf16, klane, v_col, h);
            }
        }

        const auto* q_u4 = (GvConstU4*)(
            ((GvConstU16*)(gv_vptr(q_ptr))) + row * static_cast<std::int64_t>(gv_vi32(q_row_stride)) + hq * 128);
        const auto* k_u4 = (GvConstU4*)(
            ((GvConstU16*)(gv_vptr(k_ptr))) + row * static_cast<std::int64_t>(gv_vi32(k_row_stride)) + hq * 128);
        const DecU4Aligned4 qw = q_u4[klane];
        const DecU4Aligned4 kw = k_u4[klane];
        float q_k[8], k_k[8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const DecF2 q2 = dec_decode_bf16x2(qw[p]);
            const DecF2 k2 = dec_decode_bf16x2(kw[p]);
            q_k[2 * p + 0] = q2[0]; q_k[2 * p + 1] = q2[1];
            k_k[2 * p + 0] = k2[0]; k_k[2 * p + 1] = k2[1];
        }
        if ((uflags & kGvUseL2Norm) != 0u) {
            float sq_q = 0.0F, sq_k = 0.0F;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                sq_q = fmaf(q_k[r], q_k[r], sq_q);
                sq_k = fmaf(k_k[r], k_k[r], sq_k);
            }
            gv_k16_sum_pair(sq_q, sq_k, lane);
            const float q_rstd = dec_rsqrt_exact(sq_q + u_eps);
            const float k_rstd = dec_rsqrt_exact(sq_k + u_eps);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                q_k[r] *= q_rstd;
                k_k[r] *= k_rstd;
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) q_k[r] *= u_scale;

        float raw_g = 0.0F, beta = 0.0F;
        if constexpr (FuseGate) {
            float a_val = 0.0F, b_val = 0.0F;
            if ((uflags & kGvGatingFp32) != 0u) {
                a_val = ((GvConstF32*)(gv_vptr(g_ptr)))[head_slot];
                b_val = ((GvConstF32*)(gv_vptr(beta_ptr)))[head_slot];
            } else {
                a_val = dec_bf16_bits_to_f32(((GvConstU16*)(gv_vptr(g_ptr)))[head_slot]);
                b_val = dec_bf16_bits_to_f32(((GvConstU16*)(gv_vptr(beta_ptr)))[head_slot]);
            }
            const float a_log = fminf(((GvConstF32*)(gv_vptr(a_log_ptr)))[hv], 88.0F);
            float dt_b = 0.0F;
            if (dt_bias_ptr != nullptr) {
                dt_b = ((uflags & kGvDtBiasBf16) != 0u)
                    ? dec_bf16_bits_to_f32(((GvConstU16*)(gv_vptr(dt_bias_ptr)))[hv])
                    : ((GvConstF32*)(gv_vptr(dt_bias_ptr)))[hv];
            }
            raw_g = -dec_exp2f(a_log * kLog2E) *
                    gv_softplus(a_val + dt_b, u_sp_beta, u_inv_sp_beta, u_sp_thresh);
            beta = gv_sigmoid(b_val);
        } else {
            raw_g = ((GvConstF32*)(gv_vptr(g_ptr)))[head_slot];
            beta = ((GvConstF32*)(gv_vptr(beta_ptr)))[head_slot];
            if ((uflags & kGvFuseBetaSigmoid) != 0u) beta = gv_sigmoid(beta);
        }
        if ((uflags & kGvSafeGate) != 0u && u_lb < 0.0F) raw_g = fmaxf(raw_g, u_lb);
        if ((uflags & kGvAllowNegEigval) != 0u) beta *= 2.0F;
        const float alpha = dec_exp2f(raw_g * kLog2E);

        const auto* v_u2 = (GvConstU2*)(
            ((GvConstU16*)(gv_vptr(v_ptr))) + row * static_cast<std::int64_t>(gv_vi32(v_row_stride)) + hv * 128);
        const DecU2Aligned4 vw = v_u2[v_col >> 2];
        const DecF2 vlo = dec_decode_bf16x2(vw[0]);
        const DecF2 vhi = dec_decode_bf16x2(vw[1]);

        DecF2 u_lo{0.0F, 0.0F}, u_hi{0.0F, 0.0F};
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            h[r] = dec_pk_mul_f32x4(h[r], alpha);
            const DecF2 kk{k_k[r], k_k[r]};
            u_lo = dec_pk_fma_f32(DecF2{h[r][0], h[r][1]}, kk, u_lo);
            u_hi = dec_pk_fma_f32(DecF2{h[r][2], h[r][3]}, kk, u_hi);
        }
        gv_k16_sum_f4(u_lo, u_hi, lane);

        const DecF4 delta4{
            beta * (vlo[0] - u_lo[0]),
            beta * (vlo[1] - u_lo[1]),
            beta * (vhi[0] - u_hi[0]),
            beta * (vhi[1] - u_hi[1])};

        DecF2 o_lo{0.0F, 0.0F}, o_hi{0.0F, 0.0F};
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            h[r] = dec_pk_fma_f32x4(delta4, k_k[r], h[r]);
            const DecF2 qq{q_k[r], q_k[r]};
            o_lo = dec_pk_fma_f32(DecF2{h[r][0], h[r][1]}, qq, o_lo);
            o_hi = dec_pk_fma_f32(DecF2{h[r][2], h[r][3]}, qq, o_hi);
        }
        gv_k16_sum_f4(o_lo, o_hi, lane);

        if (klane == 0) {
            auto* o_u2 = (GvMutU2*)(((GvMutU16*)(gv_vptr(o_ptr))) + head_slot * 128LL);
            o_u2[v_col >> 2] = DecU2Aligned4{
                dec_pack_bf16x2_rne(o_lo[0], o_lo[1]),
                dec_pack_bf16x2_rne(o_hi[0], o_hi[1])};
        }
        if (inter_state_ptr != nullptr) {
            gv_kfirst_store_8rows(inter_state_ptr, head_slot * 16384LL, inter_bf16, klane, v_col, h);
        }
        cur_state_token = step;
    }

    if ((uflags & kGvCommitFinal) != 0u && state_out_ptr != nullptr) {
        bool write_paged = true;
        std::int64_t write_slot = pool_slot;
        if (write_cache_indices_ptr != nullptr) {
            write_slot = gv_resolve_slot(write_cache_indices_ptr, uflags, b);
        } else {
            write_paged = ((uflags & kGvPagedFinal) != 0u) ||
                          ((uflags & (kGvPagedInit | kGvPagedFinal)) == 0u);
            write_slot = write_paged ? pool_slot : static_cast<std::int64_t>(b);
        }
        if (!write_paged || gv_slot_valid(write_slot, gv_vi64(num_state_slots))) {
            const std::int64_t write_stride = write_paged ? gv_vi64(state_slot_stride) : contig_stride;
            const std::int64_t write_off = gv_vi64(write_slot * write_stride + static_cast<std::int64_t>(hv) * 16384LL);
            gv_kfirst_store_8rows(state_out_ptr, write_off, final_bf16, klane, v_col, h);
        }
    }
#else
    (void)q_ptr; (void)k_ptr; (void)v_ptr; (void)g_ptr; (void)beta_ptr;
    (void)state_in_ptr; (void)o_ptr; (void)state_out_ptr; (void)inter_state_ptr;
    (void)cache_indices_ptr; (void)write_cache_indices_ptr; (void)has_initial_state_ptr;
    (void)parent_token_idx_ptr; (void)a_log_ptr; (void)dt_bias_ptr;
    (void)state_slot_stride; (void)num_state_slots; (void)q_row_stride;
    (void)k_row_stride; (void)v_row_stride; (void)batch_size; (void)query_tokens;
    (void)gqa_ratio; (void)num_value_heads; (void)flags; (void)scale;
    (void)l2norm_eps; (void)softplus_beta; (void)softplus_threshold; (void)lower_bound;
#endif
}

template <bool FuseGate>
HcuLaStatus launch_gdn_verify_typed(
    const HcuLaRecurrentParams* params,
    const void* g_ptr,
    const void* b_ptr,
    std::uint32_t uflags,
    float eff_scale,
    float sp_beta,
    hipStream_t stream) {
    const int def_qk = params->num_query_heads * 128;
    const int def_v = params->num_value_heads * 128;
    const std::int64_t def_slot = static_cast<std::int64_t>(params->num_value_heads) * 16384LL;
    const int q_stride = (params->q_row_stride_elems > 0) ? static_cast<int>(params->q_row_stride_elems) : def_qk;
    const int k_stride = (params->k_row_stride_elems > 0) ? static_cast<int>(params->k_row_stride_elems) : def_qk;
    const int v_stride = (params->v_row_stride_elems > 0) ? static_cast<int>(params->v_row_stride_elems) : def_v;
    const std::int64_t slot_stride =
        (params->state_slot_stride_elems > 0) ? params->state_slot_stride_elems : def_slot;
    const int gqa = params->num_value_heads / params->num_query_heads;
    const std::int64_t total_heads =
        static_cast<std::int64_t>(params->batch_size) * static_cast<std::int64_t>(params->num_value_heads);
    const bool v_first = (params->flags & HCU_LA_FLAG_STATE_V_FIRST) != 0u;

    if (v_first) {
        const unsigned grid = static_cast<unsigned>(total_heads * 4LL);
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(fwd_decode_verify_vfirst_gfx938_kernel<FuseGate>),
            dim3(grid), dim3(256), 0, stream,
            params->q_ptr, params->k_ptr, params->v_ptr, g_ptr, b_ptr,
            params->state_in_ptr, params->o_ptr, params->state_out_ptr,
            params->intermediate_states_out_ptr, params->d_cache_indices,
            params->d_write_cache_indices, params->d_has_initial_state,
            params->d_parent_token_idx, params->fusion.a_log_ptr, params->fusion.dt_bias_ptr,
            slot_stride, params->num_state_slots, q_stride, k_stride, v_stride,
            params->batch_size, params->query_tokens_per_seq, gqa, params->num_value_heads,
            uflags, eff_scale, params->fusion.l2norm_eps, sp_beta,
            params->fusion.softplus_threshold, params->fusion.lower_bound);
    } else if (total_heads >= 32LL) {
        const unsigned grid = static_cast<unsigned>(total_heads * 2LL);
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(fwd_decode_verify_kfirst_gfx938_kernel<4, FuseGate>),
            dim3(grid), dim3(256), 0, stream,
            params->q_ptr, params->k_ptr, params->v_ptr, g_ptr, b_ptr,
            params->state_in_ptr, params->o_ptr, params->state_out_ptr,
            params->intermediate_states_out_ptr, params->d_cache_indices,
            params->d_write_cache_indices, params->d_has_initial_state,
            params->d_parent_token_idx, params->fusion.a_log_ptr, params->fusion.dt_bias_ptr,
            slot_stride, params->num_state_slots, q_stride, k_stride, v_stride,
            params->batch_size, params->query_tokens_per_seq, gqa, params->num_value_heads,
            uflags, eff_scale, params->fusion.l2norm_eps, sp_beta,
            params->fusion.softplus_threshold, params->fusion.lower_bound);
    } else {
        const unsigned grid = static_cast<unsigned>(total_heads * 4LL);
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(fwd_decode_verify_kfirst_gfx938_kernel<2, FuseGate>),
            dim3(grid), dim3(128), 0, stream,
            params->q_ptr, params->k_ptr, params->v_ptr, g_ptr, b_ptr,
            params->state_in_ptr, params->o_ptr, params->state_out_ptr,
            params->intermediate_states_out_ptr, params->d_cache_indices,
            params->d_write_cache_indices, params->d_has_initial_state,
            params->d_parent_token_idx, params->fusion.a_log_ptr, params->fusion.dt_bias_ptr,
            slot_stride, params->num_state_slots, q_stride, k_stride, v_stride,
            params->batch_size, params->query_tokens_per_seq, gqa, params->num_value_heads,
            uflags, eff_scale, params->fusion.l2norm_eps, sp_beta,
            params->fusion.softplus_threshold, params->fusion.lower_bound);
    }
    return hipGetLastError() == hipSuccess ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_HIP_ERROR;
}

#endif  // __HIPCC__

}  // namespace

HcuLaStatus launch_recurrent_verify(const HcuLaRecurrentParams* params, hipStream_t stream) {
    if (params == nullptr || params->variant != HCU_LA_VARIANT_GDN) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (params->head_dim_k != 128 || params->head_dim_v != 128 || params->householder_steps != 1) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }
    const bool fuse = (params->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u;
    if (fuse && params->fusion.a_log_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const void* g_ptr = (fuse && params->fusion.raw_a_ptr != nullptr)
        ? params->fusion.raw_a_ptr
        : params->decay_g_ptr;
    const void* b_ptr = (fuse && params->fusion.raw_b_ptr != nullptr)
        ? params->fusion.raw_b_ptr
        : params->beta_ptr;
    if (g_ptr == nullptr || b_ptr == nullptr ||
        params->q_ptr == nullptr || params->k_ptr == nullptr ||
        params->v_ptr == nullptr || params->o_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

#if defined(__HIPCC__)
    std::uint32_t uflags = 0u;
    if (params->cache_indices_is_i64 == 0) uflags |= kGvIdxI32;
    if (params->commit_final_to_pool != 0) uflags |= kGvCommitFinal;
    if ((params->flags & HCU_LA_FLAG_INIT_STATE_BF16) != 0u) uflags |= kGvInitBf16;
    if ((params->flags & HCU_LA_FLAG_FINAL_STATE_BF16) != 0u) uflags |= kGvFinalBf16;
    if ((params->flags & HCU_LA_FLAG_INTERMEDIATE_STATE_BF16) != 0u) uflags |= kGvInterBf16;
    if ((params->flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) uflags |= kGvUseL2Norm;
    if ((params->flags & HCU_LA_FLAG_FUSE_BETA_SIGMOID) != 0u) uflags |= kGvFuseBetaSigmoid;
    if ((params->flags & HCU_LA_FLAG_ALLOW_NEG_EIGVAL) != 0u) uflags |= kGvAllowNegEigval;
    if ((params->flags & HCU_LA_FLAG_SAFE_GATE) != 0u) uflags |= kGvSafeGate;
    if (params->fusion.dt_bias_is_bf16 != 0) uflags |= kGvDtBiasBf16;
    if (params->fusion.gating_input_is_fp32 != 0) uflags |= kGvGatingFp32;
    if ((params->flags & HCU_LA_FLAG_PAGED_INIT_STATE) != 0u) uflags |= kGvPagedInit;
    if ((params->flags & HCU_LA_FLAG_PAGED_FINAL_STATE) != 0u) uflags |= kGvPagedFinal;

    const bool lit_zero = (params->flags & HCU_LA_FLAG_LITERAL_ZERO_SCALE) != 0u;
    const float eff_scale = (!lit_zero && params->fusion.scale == 0.0f)
        ? 0.08838834764831845f
        : params->fusion.scale;
    const float sp_beta = (params->fusion.softplus_beta > 0.0f) ? params->fusion.softplus_beta : 1.0f;

    return fuse ? launch_gdn_verify_typed<true>(params, g_ptr, b_ptr, uflags, eff_scale, sp_beta, stream)
                : launch_gdn_verify_typed<false>(params, g_ptr, b_ptr, uflags, eff_scale, sp_beta, stream);
#else
    (void)stream;
    return HCU_LA_STATUS_UNSUPPORTED;
#endif
}

}  // namespace flashqla::gfx938::decode
