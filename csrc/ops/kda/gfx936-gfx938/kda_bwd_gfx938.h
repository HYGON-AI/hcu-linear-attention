// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// KDA Backward (Chunk-32 Reverse-Mode VJP, I3 / FACTORS_ONLY / FULL_WITH_H)
// module contract & internal device primitives for gfx936 and gfx938.
//
//
// Architecture contract:
//   - Zero-Extra-VRAM 56 KiB (57,344 B) C32Tape per (chunk, hv) using channel-isolated
//     9-bit offset-binary BFP9 for H_before and dH_end (19 KiB each) + panel-major Y/dZ/W/Akk.
//   - 4-stage Split-V pipeline (<= 21.3 KiB LDS -> 3 CTAs/CU on all hot kernels, 0 global atomics,
//     bit-exact repeat=2 determinism including GQA > 1).
//   - Zero unsupported ISA; strict #if defined(__gfx938__) guards for gfx938-only ops;
//     0 VGPR/SGPR spills, 0 scratch, 0 flat_* in hot paths, hot .text <= 32 KiB.

#pragma once

#include "ops/kda/gfx936-gfx938/kda_common_gfx938.h"

#include <cstddef>
#include <cstdint>

namespace hcu_la::ops::kda::gfx938 {

// Declarations live in kda_common_gfx938.h:
//   std::size_t kda_bwd_workspace_bytes(const HcuLaBwdParams* params) noexcept;
//   HcuLaStatus launch_kda_bwd(const KdaBwdParams& params, hipStream_t stream);

namespace bwd_detail {

// ============================================================================
// Exact 56 KiB (57,344 B) Zero-Race C32Tape Bridge Layout
// ============================================================================
// Per (chunk, hv) tape slot (57,344 B exact):
//   [ 0, 16) KiB: H_before mant8  [4 vp][2 vh][128 k][16 v] uint8  (4096 B/vp, 2048 B/vh)
//   [16, 32) KiB: dH_end   mant8  [4 vp][2 vh][128 k][16 v] uint8  (4096 B/vp, 2048 B/vh)
//   [32, 40) KiB: Stage 0->1: W   [32 r][128 k] BF16 (row-major, read-only in Stage 1)
//                 Stage 2->3: dZ  [4 vp][32 r][32 v] BF16 (2048 B/vp, disjoint per vp)
//   [40, 42) KiB: Akk             [32 r][32 c] BF16 (Stage 0->2 read-only, row-major)
//   [42, 45) KiB: H_before meta   [4 vp]{ bit9[2 vh][128 k] u16 (512 B) + sexp[2 vh][128 k] u8 (256 B) }
//   [45, 48) KiB: dH_end   meta   [4 vp]{ bit9[2 vh][128 k] u16 (512 B) + sexp[2 vh][128 k] u8 (256 B) }
//   [48, 56) KiB: Stage 0->1: U   [4 vp][32 r][32 v] BF16 (2048 B/vp)
//                 Stage 1->3: Y   [4 vp][32 r][32 v] BF16 (overwrites U in-place per vp)
struct KdaBwdTapeLayout {
    static constexpr std::size_t kKiB = 1024u;
    static constexpr std::size_t kStrideBytes = kKdaBwdTapeBytesPerChunkHead;  // 57344 B

    static constexpr std::size_t kHMantOff  =  0u * kKiB;
    static constexpr std::size_t kDhMantOff = 16u * kKiB;
    static constexpr std::size_t kWOrDzOff  = 32u * kKiB;
    static constexpr std::size_t kAkkOff    = 40u * kKiB;
    static constexpr std::size_t kHMetaOff  = 42u * kKiB;
    static constexpr std::size_t kDhMetaOff = 45u * kKiB;
    static constexpr std::size_t kUOrYOff   = 48u * kKiB;

    static constexpr std::size_t kMantVpBytes    = 4096u;  // 2 * 128 * 16
    static constexpr std::size_t kMantVhBytes    = 2048u;  // 128 * 16
    static constexpr std::size_t kMetaVpBytes    =  768u;  // 512 + 256
    static constexpr std::size_t kMetaBit9Rel    =    0u;  // [2 vh][128 k] u16
    static constexpr std::size_t kMetaBit9VhOff  =  256u;  // 128 * 2 B
    static constexpr std::size_t kMetaSexpRel    =  512u;  // [2 vh][128 k] u8
    static constexpr std::size_t kMetaSexpVhOff  =  128u;  // 128 * 1 B
    static constexpr std::size_t kPanel32x32Bytes = 2048u; // 32 * 32 * 2 B
};

static_assert(KdaBwdTapeLayout::kUOrYOff + 4u * KdaBwdTapeLayout::kPanel32x32Bytes ==
              KdaBwdTapeLayout::kStrideBytes,
              "KdaBwdTapeLayout must equal 57,344 B exactly");

#if defined(__HIPCC__)

namespace prim = ::flashqla::gfx938::prim;

// Explicit address_space(1) vector/scalar load & store helpers accepting BOTH
// generic pointers and already-qualified address_space(1) pointers (guarantees 0 flat_*).
template <typename Dst>
__device__ __forceinline__ Dst gload(const void* p) {
    return *dev::as_global_const<Dst>(p);
}

template <typename Dst, typename Src>
__device__ __forceinline__ Dst gload(const __attribute__((address_space(1))) Src* p) {
    return *reinterpret_cast<const __attribute__((address_space(1))) Dst*>(p);
}

template <typename Dst>
__device__ __forceinline__ void gstore(void* p, Dst v) {
    *dev::as_global_mut<Dst>(p) = v;
}

template <typename Dst, typename Src>
__device__ __forceinline__ void gstore(__attribute__((address_space(1))) Src* p, Dst v) {
    *reinterpret_cast<__attribute__((address_space(1))) Dst*>(p) = v;
}

// Reload a uniform scalar/pointer directly from LDS address_space(3) (0 flat_*, 0 SGPR LICM hoist,
// unsigned readfirstlane -> 0 ISA-RFL-SEXT).
template <typename T>
__device__ __forceinline__ T lds_read_arg(const T& field) {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* p = (const volatile __attribute__((address_space(3))) std::uint32_t*)(&field);
    if constexpr (sizeof(T) == 8u) {
        const std::uint32_t lo = prim::readfirstlane_u32(p[0]);
        const std::uint32_t hi = prim::readfirstlane_u32(p[1]);
        const std::uint64_t u = (static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo);
        T out{};
        __builtin_memcpy(&out, &u, 8u);
        return out;
    } else {
        const std::uint32_t u = prim::readfirstlane_u32(p[0]);
        T out{};
        __builtin_memcpy(&out, &u, 4u);
        return out;
    }
#else
    return field;
#endif
}

template <typename TArgs>
__device__ __forceinline__ void stage_args_to_lds(TArgs& lds_dst, const TArgs& src, int tid) {
    if (tid == 0) {
        TArgs tmp = src;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
        lds_dst = tmp;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
    }
}

__device__ __forceinline__ prim::vec4_bf16 select_bf16x4_half(const prim::Bf16x8& x, int half_idx) {
    return (half_idx == 0) ? x.b16x4[0] : x.b16x4[1];
}

// ============================================================================
// Low-Level Wave64 & 0%-BC LDS Helpers (portable gfx936 & gfx938)
// ============================================================================
__device__ __forceinline__ int no_licm_i32(int x) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(x));
#endif
    return x;
}

__device__ __forceinline__ float rcp_f32_hw(float x) {
#if defined(__gfx936__) || defined(__gfx938__)
    return __builtin_amdgcn_rcpf(x);
#else
    return 1.0F / x;
#endif
}

__device__ __forceinline__ void warp_max_16x4(
    float& a0, float& a1, float& a2, float& a3) {
#if defined(__gfx936__) || defined(__gfx938__)
    // Interleaved 4-channel DPP 16-lane all-reduce max:
    // 16 single-cycle v_max_f32_dpp instructions with ZERO s_nop DPP hazards and ZERO LDS!
    asm("v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %2, %2, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %3, %3, %3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %1, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %2, %2, %2 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %3, %3, %3 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %0, %0, %0 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %1, %1, %1 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %2, %2, %2 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
        "v_max_f32_dpp %3, %3, %3 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
        : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3));
#else
    auto r16 = [](float x) {
        x = fmaxf(x, prim::dpp_quad_swap_1_f32(x));
        x = fmaxf(x, prim::dpp_quad_swap_2_f32(x));
        x = fmaxf(x, prim::shfl_swap_f32<4>(x));
        x = fmaxf(x, prim::shfl_swap_f32<8>(x));
        return x;
    };
    a0 = r16(a0); a1 = r16(a1); a2 = r16(a2); a3 = r16(a3);
#endif
}

__device__ __forceinline__ float load_eff_beta_scalar(
    const void* beta_ptr,
    std::int64_t idx,
    int gating_fp32,
    int fuse_sigmoid,
    int allow_neg_eigval) {
    float b = 0.0F;
    if (gating_fp32 != 0) {
        b = dev::as_global_const<float>(beta_ptr)[idx];
    } else {
        b = prim::bf16_to_f32(dev::as_global_const<std::uint16_t>(beta_ptr)[idx]);
    }
    if (fuse_sigmoid != 0) {
        b = dev::kda_sigmoid_f32(b);
    }
    if (allow_neg_eigval != 0) {
        b *= 2.0F;
    }
    return b;
}

// Fast BF16x4 <-> FP32x4 conversion (v_cvt_bf16_f32 on gfx938, v_perm RNE on gfx936).
__device__ __forceinline__ std::uint32_t f32_rne_hi16(float f) {
    const std::uint32_t u = __float_as_uint(f);
    return u + 0x7FFFu + ((u >> 16) & 1u);
}

__device__ __forceinline__ prim::vec4_bf16 pack_f32x4_bf16_fast(prim::vec4_fp32 x) {
#if defined(__gfx938__)
    return prim::vec4_bf16{
        prim::f32_to_bf16_fast(x[0]),
        prim::f32_to_bf16_fast(x[1]),
        prim::f32_to_bf16_fast(x[2]),
        prim::f32_to_bf16_fast(x[3])};
#elif defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t p0 = __builtin_amdgcn_perm(f32_rne_hi16(x[1]), f32_rne_hi16(x[0]), 0x07060302u);
    const std::uint32_t p1 = __builtin_amdgcn_perm(f32_rne_hi16(x[3]), f32_rne_hi16(x[2]), 0x07060302u);
    prim::vec4_bf16 out{};
    const prim::vec2_uint uv{p0, p1};
    __builtin_memcpy(&out, &uv, 8u);
    return out;
#else
    return dev::pack_f32x4_bf16_rne(x);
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

__device__ __forceinline__ std::uint64_t bf16x4_to_u64(prim::vec4_bf16 x) {
    std::uint64_t u = 0ull;
    __builtin_memcpy(&u, &x, 8u);
    return u;
}

__device__ __forceinline__ prim::vec4_bf16 u64_to_bf16x4(std::uint64_t u) {
    prim::vec4_bf16 x{};
    __builtin_memcpy(&x, &u, 8u);
    return x;
}

// Convert two MMAC accumulators (jump layout on gfx936, contiguous on gfx938) into
// two contiguous vec4_bf16 fragments in half the shuffle cost on gfx936.
__device__ __forceinline__ void mmac_pair_to_contig_bf16x4(
    prim::vec4_fp32 a,
    prim::vec4_fp32 b,
    int r,
    int g,
    prim::vec4_bf16& out_a,
    prim::vec4_bf16& out_b) {
#if defined(__gfx938__)
    (void)r;
    (void)g;
    out_a = pack_f32x4_bf16_fast(a);
    out_b = pack_f32x4_bf16_fast(b);
#elif defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t u0 = __builtin_amdgcn_perm(f32_rne_hi16(b[0]), f32_rne_hi16(a[0]), 0x07060302u);
    const std::uint32_t u1 = __builtin_amdgcn_perm(f32_rne_hi16(b[1]), f32_rne_hi16(a[1]), 0x07060302u);
    const std::uint32_t u2 = __builtin_amdgcn_perm(f32_rne_hi16(b[2]), f32_rne_hi16(a[2]), 0x07060302u);
    const std::uint32_t u3 = __builtin_amdgcn_perm(f32_rne_hi16(b[3]), f32_rne_hi16(a[3]), 0x07060302u);
    std::uint32_t q0, q1, q2, q3;
    dev::jump_to_contig_u32x4(u0, u1, u2, u3, r, g, q0, q1, q2, q3);
    const prim::vec2_uint au{
        __builtin_amdgcn_perm(q1, q0, 0x05040100u),
        __builtin_amdgcn_perm(q3, q2, 0x05040100u)};
    const prim::vec2_uint bu{
        __builtin_amdgcn_perm(q1, q0, 0x07060302u),
        __builtin_amdgcn_perm(q3, q2, 0x07060302u)};
    __builtin_memcpy(&out_a, &au, 8u);
    __builtin_memcpy(&out_b, &bu, 8u);
#else
    out_a = dev::pack_f32x4_bf16_rne(dev::mmac_to_contig_f32x4(a, r, g));
    out_b = dev::pack_f32x4_bf16_rne(dev::mmac_to_contig_f32x4(b, r, g));
#endif
}

// Packed FP32x2 helpers over vec4_fp32.
__device__ __forceinline__ prim::vec4_fp32 pk_mul4_v(prim::vec4_fp32 a, prim::vec4_fp32 b) {
    const prim::vec2_fp32 lo = dev::pk_mul_f32(prim::vec2_fp32{a[0], a[1]}, prim::vec2_fp32{b[0], b[1]});
    const prim::vec2_fp32 hi = dev::pk_mul_f32(prim::vec2_fp32{a[2], a[3]}, prim::vec2_fp32{b[2], b[3]});
    return prim::vec4_fp32{lo[0], lo[1], hi[0], hi[1]};
}

__device__ __forceinline__ prim::vec4_fp32 pk_add4_v(prim::vec4_fp32 a, prim::vec4_fp32 b) {
    const prim::vec2_fp32 lo = dev::pk_add_f32(prim::vec2_fp32{a[0], a[1]}, prim::vec2_fp32{b[0], b[1]});
    const prim::vec2_fp32 hi = dev::pk_add_f32(prim::vec2_fp32{a[2], a[3]}, prim::vec2_fp32{b[2], b[3]});
    return prim::vec4_fp32{lo[0], lo[1], hi[0], hi[1]};
}

__device__ __forceinline__ prim::vec4_fp32 pk_fma4_v(
    prim::vec4_fp32 a, prim::vec4_fp32 b, prim::vec4_fp32 c) {
    const prim::vec2_fp32 lo = dev::pk_fma_f32(
        prim::vec2_fp32{a[0], a[1]}, prim::vec2_fp32{b[0], b[1]}, prim::vec2_fp32{c[0], c[1]});
    const prim::vec2_fp32 hi = dev::pk_fma_f32(
        prim::vec2_fp32{a[2], a[3]}, prim::vec2_fp32{b[2], b[3]}, prim::vec2_fp32{c[2], c[3]});
    return prim::vec4_fp32{lo[0], lo[1], hi[0], hi[1]};
}

// 0%-bank-conflict XOR swizzles (in units of uint64_t = 4 BF16 = 2 LDS banks):
//   Bit 4 of r (r >= 16) flips bit 0 of c4 so (r, 16+r) ALWAYS land on distinct banks
//   and LLVM never fuses them into self-conflicting ds_read2st64_b64!
__device__ __forceinline__ int swiz128_u64(int r, int c4) {
    return (r << 5) | (c4 ^ ((r & 15) ^ (r >> 4)));
}

__device__ __forceinline__ int swiz32_u64(int r, int c4) {
    return (r << 3) | (c4 ^ (((r >> 1) ^ (r >> 4)) & 7));
}

// ============================================================================
// Channel-Isolated 9-Bit Offset-Binary BFP9 Pack & Unpack (ZERO LDS!)
// ============================================================================
// Packs one 16_V x 16_K tile of H^T (or dH^T), writes 256 B mant8 immediately,
// and captures wave-uniform (bit9_pack, sexp_pack) into lane (r == kt) so all
// kKTiles metadata writes flush in 2 coalesced stores instead of 2*kKTiles
// divergent r==0 stores!
__device__ __forceinline__ void bfp9_pack_ht_tile16x16_accum(
    prim::vec4_fp32 ht_mmac,
    std::uint8_t* tape_base,
    std::size_t mant_base_off,
    int vp,
    int vh,
    int k_base,
    int r,
    int g,
    int kt,
    std::uint64_t& bit9_my,
    std::uint32_t& sexp_my) {
#pragma clang fp contract(off)
    const prim::vec4_fp32 ht_c = dev::mmac_to_contig_f32x4(ht_mmac, r, g);

    // Lockstep 4-channel 16-lane max reduction (0 s_nop DPP hazards, 0 ds_bpermute!)
    float am0 = fabsf(ht_c[0]);
    float am1 = fabsf(ht_c[1]);
    float am2 = fabsf(ht_c[2]);
    float am3 = fabsf(ht_c[3]);
    warp_max_16x4(am0, am1, am2, am3);
    const float amax_arr[4] = {am0, am1, am2, am3};

    std::uint32_t raw_u[4];
    std::uint32_t sexp_j[4];
    std::uint16_t bit9_j[4];

    constexpr float kBfp9Magic = 12583168.0F;  // 12582912.0f + 256.0f = 0x4B400100
    const int g_shift = g << 4;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const std::uint32_t u_max = __float_as_uint(amax_arr[j]);
        // Exact bump-if-(mant>=0x7E0000) in 2 ALU ops: carry into bit 23 iff mant >= 0x7E0000!
        std::uint32_t sexp_sh = (u_max + 0x00020000u) & 0x7F800000u;
        if (sexp_sh > 0x7F000000u) sexp_sh = 0x7F000000u;
        sexp_j[j] = sexp_sh >> 23;

        // Branchless inv_scale = 2^(134 - sexp) when sexp >= 8 else 0.0F.
        // Guaranteed |ht_c[j] * inv_scale| < 254.0 for all |ht_c| < 3.37e38 -> single v_fma_f32!
        const float inv_scale =
            (sexp_sh >= 0x04000000u) ? __uint_as_float(0x82800000u - sexp_sh) : 0.0F;
        const std::uint32_t u = __float_as_uint(fmaf(ht_c[j], inv_scale, kBfp9Magic));
        raw_u[j] = u;
        const std::uint64_t bmask = __ballot((u & 0x100u) != 0u);
        bit9_j[j] = static_cast<std::uint16_t>((bmask >> g_shift) & 0xFFFFull);
    }

    // Compact 11-op v_perm_b32 + DPP 4x4 in-quad transpose across r_sub = r & 3 (0 LDS, 0 ds_bpermute!):
    const std::uint32_t r_sub = static_cast<std::uint32_t>(r & 3);
    const std::uint32_t is_odd = r_sub & 1u;
    const std::uint32_t is_hi2 = (r_sub >> 1) & 1u;
    const std::uint32_t m_odd = 0u - is_odd;
    const std::uint32_t m_hi2 = 0u - is_hi2;

#if defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t b01 = __builtin_amdgcn_perm(raw_u[1], raw_u[0], 0x0C0C0400u);
    const std::uint32_t b23 = __builtin_amdgcn_perm(raw_u[3], raw_u[2], 0x0C0C0400u);
    const std::uint32_t s0 = dev::bfi_u32(m_odd, raw_u[0], raw_u[1]);
    const std::uint32_t s1 = dev::bfi_u32(m_odd, raw_u[2], raw_u[3]);
    const std::uint32_t p0 = static_cast<std::uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(s0), 0xB1, 15, 15, true));
    const std::uint32_t p1 = static_cast<std::uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(s1), 0xB1, 15, 15, true));
    const std::uint32_t sel_pair = is_odd ? 0x0C0C0104u : 0x0C0C0400u;
    const std::uint32_t w_lo = __builtin_amdgcn_perm(p0, b01, sel_pair);
    const std::uint32_t w_hi = __builtin_amdgcn_perm(p1, b23, sel_pair);
    const std::uint32_t t_send = dev::bfi_u32(m_hi2, w_lo, w_hi);
    const std::uint32_t t_peer = static_cast<std::uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(t_send), 0x4E, 15, 15, true));
    const std::uint32_t w_both = __builtin_amdgcn_perm(w_hi, w_lo, 0x05040100u);
    const std::uint32_t sel_quad = is_hi2 ? 0x03020504u : 0x05040100u;
    const std::uint32_t mant4 = __builtin_amdgcn_perm(t_peer, w_both, sel_quad);
#else
    const std::uint32_t b0 = raw_u[0] & 0xFFu;
    const std::uint32_t b1 = raw_u[1] & 0xFFu;
    const std::uint32_t b2 = raw_u[2] & 0xFFu;
    const std::uint32_t b3 = raw_u[3] & 0xFFu;
    const std::uint32_t mant4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    (void)m_odd; (void)m_hi2;
#endif

    // Coalesced 256 B burst store of mant8[vp][vh][k_base + g*4 + j][q*4 .. q*4+3]:
    const int q_v = r >> 2;
    const int k_row = k_base + g * 4 + static_cast<int>(r_sub);
    const std::size_t mant_off =
        mant_base_off +
        static_cast<std::size_t>(vp) * KdaBwdTapeLayout::kMantVpBytes +
        static_cast<std::size_t>(vh) * KdaBwdTapeLayout::kMantVhBytes +
        static_cast<std::size_t>(k_row) * 16u +
        static_cast<std::size_t>(q_v) * 4u;
    *dev::as_global_mut<std::uint32_t>(tape_base + mant_off) = mant4;

    // Capture wave-uniform metadata into lane (r == kt) (0 branches, 0 LDS!)
    const std::uint64_t bit9_pack =
        static_cast<std::uint64_t>(bit9_j[0]) |
        (static_cast<std::uint64_t>(bit9_j[1]) << 16) |
        (static_cast<std::uint64_t>(bit9_j[2]) << 32) |
        (static_cast<std::uint64_t>(bit9_j[3]) << 48);
    const std::uint32_t sexp_pack =
        (sexp_j[0] & 0xFFu) |
        ((sexp_j[1] & 0xFFu) << 8) |
        ((sexp_j[2] & 0xFFu) << 16) |
        ((sexp_j[3] & 0xFFu) << 24);
    if (r == kt) {
        bit9_my = bit9_pack;
        sexp_my = sexp_pack;
    }
}

template <int KTiles>
__device__ __forceinline__ void bfp9_flush_meta_tiles(
    std::uint8_t* tape_base,
    std::size_t meta_base_off,
    int vp,
    int vh,
    int k_base_w,
    int r,
    int g,
    std::uint64_t bit9_my,
    std::uint32_t sexp_my) {
    if (r < KTiles) {
        const std::size_t meta_vp =
            meta_base_off + static_cast<std::size_t>(vp) * KdaBwdTapeLayout::kMetaVpBytes;
        const int k_row0 = k_base_w + r * 16 + g * 4;
        const std::size_t bit9_off =
            meta_vp + KdaBwdTapeLayout::kMetaBit9Rel +
            static_cast<std::size_t>(vh) * KdaBwdTapeLayout::kMetaBit9VhOff +
            static_cast<std::size_t>(k_row0) * 2u;
        const std::size_t sexp_off =
            meta_vp + KdaBwdTapeLayout::kMetaSexpRel +
            static_cast<std::size_t>(vh) * KdaBwdTapeLayout::kMetaSexpVhOff +
            static_cast<std::size_t>(k_row0);
        *dev::as_global_mut<std::uint64_t>(tape_base + bit9_off) = bit9_my;
        *dev::as_global_mut<std::uint32_t>(tape_base + sexp_off) = sexp_my;
    }
}

// Fast 1-instruction mant4 load for cooperative-LDS-meta epilogue (0 u8/u16 VMEM loads!)
__device__ __forceinline__ std::uint32_t bfp9_load_mant4_tile16x16(
    const std::uint8_t* tape_base,
    std::size_t mant_base_off,
    int vp,
    int vh,
    int k_base,
    int r,
    int g) {
    const int k_row = k_base + r;
    const std::size_t mant_off =
        mant_base_off +
        static_cast<std::size_t>(vp) * KdaBwdTapeLayout::kMantVpBytes +
        static_cast<std::size_t>(vh) * KdaBwdTapeLayout::kMantVhBytes +
        static_cast<std::size_t>(k_row) * 16u +
        static_cast<std::size_t>(g) * 4u;
    return *dev::as_global_const<std::uint32_t>(tape_base + mant_off);
}

// Zero-v_ldexp, zero-v_cvt_f32_i32 bit-exact BFP9 decode (17 VALU ops vs 36!):
//   u_j = 0x4B400000 | (bit9_j << 8) | mant_j  == float(12582912 + u_9bit)
//   q_j = u_j - 12583168.0F                    == float(int(u_9bit) - 256)
//   out = q_j * (2^(sexp - 127) * 2^-7)        == q_j * 2^(sexp - 134)
__device__ __forceinline__ prim::vec4_fp32 bfp9_decode_mant_meta16x16(
    std::uint32_t mant4,
    std::uint32_t b16,
    std::uint32_t sexp,
    int g) {
#pragma clang fp contract(off)
    const float s_eff = __uint_as_float(sexp << 23) * 0.0078125F;
#if defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t b0 = (b16 << 8) >> (g * 4);
    const std::uint32_t f0 = __builtin_amdgcn_perm(0x4B400000u, mant4, 0x07060500u);
    const std::uint32_t f1 = __builtin_amdgcn_perm(0x4B400000u, mant4, 0x07060501u);
    const std::uint32_t f2 = __builtin_amdgcn_perm(0x4B400000u, mant4, 0x07060502u);
    const std::uint32_t f3 = __builtin_amdgcn_perm(0x4B400000u, mant4, 0x07060503u);
    const prim::vec4_fp32 mf{
        __uint_as_float(dev::bfi_u32(0x100u, b0,      f0)),
        __uint_as_float(dev::bfi_u32(0x100u, b0 >> 1, f1)),
        __uint_as_float(dev::bfi_u32(0x100u, b0 >> 2, f2)),
        __uint_as_float(dev::bfi_u32(0x100u, b0 >> 3, f3))};
    const prim::vec4_fp32 q = pk_add4_v(mf, prim::vec4_fp32{-12583168.0F, -12583168.0F, -12583168.0F, -12583168.0F});
    return pk_mul4_v(q, prim::vec4_fp32{s_eff, s_eff, s_eff, s_eff});
#else
    const std::uint32_t b4 = (b16 >> (g * 4)) & 0xFu;
    const prim::vec4_fp32 q{
        static_cast<float>(static_cast<int>((mant4 & 0xFFu) | ((b4 & 1u) << 8)) - 256),
        static_cast<float>(static_cast<int>(((mant4 >> 8) & 0xFFu) | (((b4 >> 1) & 1u) << 8)) - 256),
        static_cast<float>(static_cast<int>(((mant4 >> 16) & 0xFFu) | (((b4 >> 2) & 1u) << 8)) - 256),
        static_cast<float>(static_cast<int>(((mant4 >> 24) & 0xFFu) | (((b4 >> 3) & 1u) << 8)) - 256)};
    return pk_mul4_v(q, prim::vec4_fp32{s_eff, s_eff, s_eff, s_eff});
#endif
}

// ============================================================================
// State Load / Store Helpers for H^T / dH^T (K-first and V-first, FP32 & BF16)
// ============================================================================
// Loads one 16_V x 16_K tile into MMAC accumulator layout (contiguous on gfx938, jump on gfx936).
__device__ __forceinline__ prim::vec4_fp32 load_state_ht_tile16x16(
    const void* state_head_ptr,
    int state_v_first,
    int state_is_bf16,
    int v_base,
    int k_base,
    int r,
    int g) {
    prim::vec4_fp32 c{0.0F, 0.0F, 0.0F, 0.0F};
    if (state_head_ptr == nullptr) {
        return c;
    }
    const int v_idx = v_base + r;
    if (state_v_first != 0) {
        // Memory layout [V=128, K=128] -> contiguous 4 elems at (v_idx, k_base + g*4 + 0..3)
        const std::size_t off = static_cast<std::size_t>(v_idx) * 128u + static_cast<std::size_t>(k_base + g * 4);
        if (state_is_bf16 != 0) {
            const std::uint64_t raw = *dev::as_global_const<std::uint64_t>(
                static_cast<const std::uint16_t*>(state_head_ptr) + off);
            c = unpack_bf16x4_f32(u64_to_bf16x4(raw));
        } else {
            const prim::vec4_uint raw = *dev::as_global_const<prim::vec4_uint>(
                static_cast<const float*>(state_head_ptr) + off);
            __builtin_memcpy(&c, &raw, 16u);
        }
    } else {
        // Memory layout [K=128, V=128] -> across r=0..15 accesses 16 contiguous V elems (1 cache line!)
        if (state_is_bf16 != 0) {
            const auto* p = dev::as_global_const<std::uint16_t>(state_head_ptr);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const std::size_t off =
                    static_cast<std::size_t>(k_base + g * 4 + j) * 128u + static_cast<std::size_t>(v_idx);
                c[j] = prim::bf16_to_f32(p[off]);
            }
        } else {
            const auto* p = dev::as_global_const<float>(state_head_ptr);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const std::size_t off =
                    static_cast<std::size_t>(k_base + g * 4 + j) * 128u + static_cast<std::size_t>(v_idx);
                c[j] = p[off];
            }
        }
    }
    // Convert contiguous -> jump on gfx936 (involution! 0 ops on gfx938):
    return dev::mmac_to_contig_f32x4(c, r, g);
}

// Stores one 16_V x 16_K FP32 tile from MMAC layout to dh0_ptr (K-first or V-first).
__device__ __forceinline__ void store_state_ht_tile16x16_f32(
    float* state_head_ptr,
    prim::vec4_fp32 ht_mmac,
    int state_v_first,
    int v_base,
    int k_base,
    int r,
    int g) {
    if (state_head_ptr == nullptr) return;
    const prim::vec4_fp32 c = dev::mmac_to_contig_f32x4(ht_mmac, r, g);
    const int v_idx = v_base + r;
    if (state_v_first != 0) {
        const std::size_t off = static_cast<std::size_t>(v_idx) * 128u + static_cast<std::size_t>(k_base + g * 4);
        prim::vec4_uint raw{};
        __builtin_memcpy(&raw, &c, 16u);
        *dev::as_global_mut<prim::vec4_uint>(state_head_ptr + off) = raw;
    } else {
        auto* p = dev::as_global_mut<float>(state_head_ptr);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::size_t off =
                static_cast<std::size_t>(k_base + g * 4 + j) * 128u + static_cast<std::size_t>(v_idx);
            p[off] = c[j];
        }
    }
}

#endif  // defined(__HIPCC__)

}  // namespace bwd_detail
}  // namespace hcu_la::ops::kda::gfx938
