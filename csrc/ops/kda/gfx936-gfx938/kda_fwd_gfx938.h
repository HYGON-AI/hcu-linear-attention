// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// KDA Forward (Training Chunk-32 Prefill + Paged SGLang EXTEND + Auto-CP)
// Device Primitives, Bank-Conflict-Free LDS Layout & 16x16 Triangular Inversion
// for gfx936 and gfx938.
//
// Architecture envelope:
//   - Single-pass fused Chunk-32 engine with 0 B workspace on dense flags == 0
//     (and 0 B extra HBM round-trips even with USE_QK_L2NORM / FUSE_RAW_GATE /
//     SAFE_GATE / FUSE_BETA_SIGMOID / ALLOW_NEG_EIGVAL).
//   - Exact <= 21,504 B LDS (42 x 512 B SPI granules -> 3 CTAs/CU on BOTH
//     gfx938 64-CU and gfx936 80-CU silicon).
//   - Kernel args staged into LDS -> 0 SGPR spills; compact unified inversion
//     & row-wise FP32 cold rescue -> 0 VGPR spills, 0 scratch, hot .text <= 24 KiB.
//   - Zero unsupported ISA; strict `#if defined(__gfx938__)` guards; 0 generic flat_*.

#pragma once

#include "ops/kda/gfx936-gfx938/kda_common_gfx938.h"

#include <cstdint>

namespace hcu_la::ops::kda::gfx938 {

// Declarations live in kda_common_gfx938.h:
//   std::size_t kda_fwd_workspace_bytes(const HcuLaFwdParams* params) noexcept;
//   std::size_t kda_fwd_cp_cache_bytes(const HcuLaFwdParams* params) noexcept;
//   HcuLaStatus launch_kda_fwd(const KdaFwdParams& params, hipStream_t stream);

#if defined(__HIPCC__)
namespace fwd_detail {

namespace prim = ::flashqla::gfx938::prim;
using prim::Bf16x8;
using prim::vec2_fp32;
using prim::vec4_bf16;
using prim::vec4_fp32;
using prim::vec4_uint;

inline constexpr int kSwiz128Elems = 2048;   // 16 x 128 BF16 = 4,096 B
inline constexpr float kFastPathGMax = 36.0F;
inline constexpr float kFastPathKnegMax = 1.1258999e15F;  // 2^50

// Per-(chunk, hv) compact workspace record for Exact 2-Stage Chunk-Parallel KDA FWD.
// Total = 34,816 B (136 x 256 B, 256-byte aligned; 1,088 B/token/head).
// Head-major chunk-inner indexing ((seq * Hv + hv) * per_seq_chunks + lc) so
// Stage 2 streams sequentially with constant +34,816 B stride per chunk.
inline constexpr std::size_t kStage1RecOffQg   = 0u;      //  8,192 B: [kt=0..7][lane=0..63] vec4_uint
inline constexpr std::size_t kStage1RecOffW    = 8192u;   //  8,192 B: [kt=0..7][lane=0..63] vec4_uint
inline constexpr std::size_t kStage1RecOffKdec = 16384u;  //  8,192 B: [kt=0..7][lane=0..63] vec4_uint
inline constexpr std::size_t kStage1RecOffUt   = 24576u;  //  8,192 B: [vt=0..7][lane=0..63] vec4_uint
inline constexpr std::size_t kStage1RecOffAqk  = 32768u;  //  1,536 B: [blk=0..2][lane=0..63] vec2_uint
inline constexpr std::size_t kStage1RecOffExp2 = 34304u;  //    512 B: [128] float in ht_reg col order
inline constexpr std::size_t kStage1RecBytes   = 34816u;

// Kernel uniform bitflags (passed in 1 SGPR)
inline constexpr std::uint32_t kFwdFlagStateVFirst     = 1u << 0;
inline constexpr std::uint32_t kFwdFlagUseQkL2Norm     = 1u << 1;
inline constexpr std::uint32_t kFwdFlagFuseRawGate     = 1u << 2;
inline constexpr std::uint32_t kFwdFlagFuseProjAlog    = 1u << 3;
inline constexpr std::uint32_t kFwdFlagRawABf16        = 1u << 4;
inline constexpr std::uint32_t kFwdFlagDtBiasBf16      = 1u << 5;
inline constexpr std::uint32_t kFwdFlagSafeGate        = 1u << 6;
inline constexpr std::uint32_t kFwdFlagFuseBetaSig     = 1u << 7;
inline constexpr std::uint32_t kFwdFlagAllowNegEig     = 1u << 8;
inline constexpr std::uint32_t kFwdFlagBetaFp32        = 1u << 9;
inline constexpr std::uint32_t kFwdFlagPagedInit       = 1u << 10;
inline constexpr std::uint32_t kFwdFlagPagedFinal      = 1u << 11;
inline constexpr std::uint32_t kFwdFlagInitBf16        = 1u << 12;
inline constexpr std::uint32_t kFwdFlagFinalBf16       = 1u << 13;
inline constexpr std::uint32_t kFwdFlagCacheIdxI64     = 1u << 14;
inline constexpr std::uint32_t kFwdFlagIsVarlen        = 1u << 15;
inline constexpr std::uint32_t kFwdFlagAutoCp          = 1u << 16;

// ============================================================================
// Compact POD Kernel Argument Descriptor (staged into LDS -> 0 SGPR spill!)
// ============================================================================
struct alignas(16) KdaFwdKernelArgs {
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* g_in_ptr;
    const void* beta_ptr;
    const void* initial_state_ptr;
    const float* a_log_ptr;
    const void* dt_bias_ptr;
    const std::int64_t* d_cu_seqlens;
    const std::int64_t* d_chunk_offsets;
    const void* d_cache_indices;
    const std::uint8_t* d_has_initial_state;
    void* o_ptr;
    void* final_state_ptr;
    void* saved_factor0_ptr;
    void* saved_factor1_ptr;
    void* saved_h_ptr;
    void* stage1_ws_ptr;
    std::int64_t state_slot_stride_elems;
    std::int64_t num_state_slots;
    int num_sequences;
    int per_seq_tokens;
    int num_query_heads;
    int num_value_heads;
    int gva;
    int per_seq_chunks;
    std::uint32_t uflags;
    float eff_scale;
    float l2norm_eps;
    float softplus_beta;
    float inv_softplus_beta;
    float softplus_threshold;
    float lower_bound;
};
static_assert(sizeof(KdaFwdKernelArgs) <= 240u, "KdaFwdKernelArgs must stay compact for LDS staging");

// Compact POD args for Stage 2 Direct-MMAC Recurrence-Output kernel (staged into LDS).
struct alignas(16) KdaStage2KernelArgs {
    const void* stage1_ws_ptr;
    const void* initial_state_ptr;
    const void* d_cache_indices;
    const std::uint8_t* d_has_initial_state;
    void* o_ptr;
    void* final_state_ptr;
    std::int64_t state_slot_stride_elems;
    std::int64_t num_state_slots;
    int num_sequences;
    int per_seq_tokens;
    int per_seq_chunks;
    int num_value_heads;
    std::uint32_t uflags;
    std::uint32_t pad0;
};
static_assert(sizeof(KdaStage2KernelArgs) <= 112u, "KdaStage2KernelArgs must stay compact");

// Prevent LLVM LICM from hoisting lane/thread/wave expressions into persistent VGPRs/SGPRs.
__device__ __forceinline__ int no_licm_i32(int x) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(x));
#endif
    return x;
}

__device__ __forceinline__ int no_licm_s32(int x) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(x));
#endif
    return x;
}

// Read wave-uniform 64-bit pointer or scalar from LDS on demand (volatile asm defeats LICM hoisting!).
template <typename PtrT>
__device__ __forceinline__ PtrT lds_load_ptr_uniform(const PtrT& lds_field) {
    std::uint64_t raw = prim::readfirstlane_u64(reinterpret_cast<std::uint64_t>(lds_field));
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(raw));
#endif
    return reinterpret_cast<PtrT>(raw);
}

__device__ __forceinline__ std::int64_t lds_load_i64_uniform(const std::int64_t& lds_field) {
    std::uint64_t raw = prim::readfirstlane_u64(static_cast<std::uint64_t>(lds_field));
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(raw));
#endif
    return static_cast<std::int64_t>(raw);
}

__device__ __forceinline__ int lds_load_i32_uniform(const int& lds_field) {
    return no_licm_s32(prim::readfirstlane(lds_field));
}

__device__ __forceinline__ std::uint32_t lds_load_u32_uniform(const std::uint32_t& lds_field) {
    std::uint32_t v = prim::readfirstlane_u32(lds_field);
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(v));
#endif
    return v;
}

__device__ __forceinline__ float lds_load_f32_uniform(const float& lds_field) {
    int bits = no_licm_s32(prim::readfirstlane(__float_as_int(lds_field)));
    return __int_as_float(bits);
}

// ============================================================================
// Exact Bank-Conflict-Free LDS XOR Swizzles (0 B overhead, portable 936 & 938)
// ============================================================================
__device__ __forceinline__ unsigned swiz_row_mask(int row) {
    return ((static_cast<unsigned>(row) & 1u) << 2) | ((static_cast<unsigned>(row) >> 1) & 3u);
}

__device__ __forceinline__ unsigned swiz128_elem_blk8(int row, int blk8) {
    return static_cast<unsigned>(row) * 128u +
           ((static_cast<unsigned>(blk8) ^ swiz_row_mask(row)) << 3);
}

__device__ __forceinline__ unsigned swiz128_blk4(int row, int col_blk4) {
    const unsigned blk8 = static_cast<unsigned>(col_blk4) >> 1;
    const unsigned half = static_cast<unsigned>(col_blk4) & 1u;
    return static_cast<unsigned>(row) * 32u + ((blk8 ^ swiz_row_mask(row)) << 1) + half;
}

__device__ __forceinline__ Bf16x8 read_m32x16_swiz128(
    const std::uint16_t* tile16x128, int vt, int lane) {
    const int r = lane >> 2;
    const int blk8 = lane & 3;
    return prim::ds_read_m32x16_bf16(tile16x128 + swiz128_elem_blk8(r, vt * 4 + blk8));
}

// 0.00% BC on ds_write_b128, ds_write_b64, ds_read_b64 across r=0..15.
__device__ __forceinline__ unsigned swiz128_b64_elem_blk4(int row, int col4) {
    const unsigned blk8 = static_cast<unsigned>(col4) >> 1;
    const unsigned half = static_cast<unsigned>(col4) & 1u;
    const unsigned p_blk8 = blk8 ^ (static_cast<unsigned>(row) & 15u);
    const unsigned p_half = half ^ ((static_cast<unsigned>(row) >> 3) & 1u);
    return static_cast<unsigned>(row) * 128u + (p_blk8 << 3) + (p_half << 2);
}

__device__ __forceinline__ unsigned swiz128_b64_elem_blk8(int row, int blk8) {
    return static_cast<unsigned>(row) * 128u +
           ((static_cast<unsigned>(blk8) ^ (static_cast<unsigned>(row) & 15u)) << 3);
}

__device__ __forceinline__ void write_b128_swiz128_b64(
    std::uint16_t* tile16x128, int row, int blk8, vec4_uint v) {
    if ((row & 8) != 0) {
        v = vec4_uint{v[2], v[3], v[0], v[1]};
    }
    __builtin_memcpy(tile16x128 + swiz128_b64_elem_blk8(row, blk8), &v, 16u);
}

// 0.00% BC [16, 16] BF16 layout for Aqk & Akk blocks on ds_read/write_b64.
__device__ __forceinline__ unsigned fz_blk4(int r, int g) {
    return static_cast<unsigned>(r) * 4u + (static_cast<unsigned>(g) ^ (static_cast<unsigned>(r) >> 2));
}

// ============================================================================
// Exact <= 21,504 B LDS Union (42 x 512 B SPI granules -> 3 CTAs/CU!)
// ============================================================================
struct alignas(16) KdaFwdLds {
    union {
        struct {
            std::uint16_t kneg[2][kSwiz128Elems];    // 8,192 B: K_neg (or K_decay in cold rescue)
            std::uint16_t work8k[2][kSwiz128Elems];  // 8,192 B: Q_g -> K_b -> W -> V_b -> O staging
        } mat;
        float g_f32[32][128];                        // 16,384 B: Step 0 FUSE_RAW_GATE & Cold Rescue
    } main;                                          // 16,384 B

    union {
        std::uint16_t aqk[3][256];                   // 1,536 B: Aqk blocks (0,0), (1,0), (1,1)
        float gscan_seg_sum[3][128];                 // 1,536 B: Cold rescue FUSE_RAW_GATE scratch
        float g_last[128];                           //   512 B: Step 0 g_cum[valid_rows-1][0..127]
    } f0;                                            // 1,536 B

    union {
        struct {
            std::uint16_t akk[3][256];               // 1,536 B: Akk blocks (0,0), (1,0), (1,1)
            std::uint16_t inv_b[2][256];             // 1,024 B: 2x [16, 16] BF16 disjoint wave scratch!
        } fast;                                      // 2,560 B (akk & inv_b COMPLETELY DISJOINT!)
        struct {
            float a_tri[528];                        // 2,112 B: exact FP32 lower-tri (32*33/2)
            float l_row[32];                         //   128 B: current strict-lower row L[i, 0..i-1]
            float rq[32];                            //   128 B: row L2Norm inverse norm for Q
            float rk[32];                            //   128 B: row L2Norm inverse norm for K
        } cold;                                      // 2,496 B (<= 2,560 B!)
    } f1;                                            // 2,560 B

    float exp2_glast[128];                           //   512 B: exp2(g_last[k]) in ht_reg col order
    float beta[32];                                  //   128 B: prepared effective beta[0..31]
    KdaFwdKernelArgs args;                           //   224 B: staged kernel args (0 SGPR spill!)
    std::int64_t epi_slot;                           //     8 B
    std::int64_t seq_tok_beg;                        //     8 B
    std::int64_t seq_tok_end;                        //     8 B
    std::int64_t chunk_beg;                          //     8 B
    std::uint32_t cold_flag;                         //     4 B
    int epi_write_ht;                                //     4 B
    int seq_id;                                      //     4 B
    int hq_id;                                       //     4 B
    int hv_id;                                       //     4 B
    int v_split_id;                                  //     4 B
    int num_chunks;                                  //     4 B
    float neg_exp_alog;                              //     4 B
};
static_assert(sizeof(KdaFwdLds) <= 21504u,
              "KDA FWD LDS must stay <= 21,504 B (42 x 512 B SPI granules -> 3 CTAs/CU)");

// ============================================================================
// Portable BF16 Pack / Unpack / Jump-to-Contig / 2-Term Split / L2Norm Helpers
// ============================================================================
__device__ __forceinline__ vec4_fp32 unpack_bf16x4_f32(vec4_bf16 v) {
    return vec4_fp32{
        prim::bf16_to_f32(v[0]),
        prim::bf16_to_f32(v[1]),
        prim::bf16_to_f32(v[2]),
        prim::bf16_to_f32(v[3])};
}

__device__ __forceinline__ void unpack_bf16x8_f32(
    vec4_uint packed, float (&out)[8]) {
    const vec2_fp32 p0 = prim::bf16x2_to_f32x2(packed[0]);
    const vec2_fp32 p1 = prim::bf16x2_to_f32x2(packed[1]);
    const vec2_fp32 p2 = prim::bf16x2_to_f32x2(packed[2]);
    const vec2_fp32 p3 = prim::bf16x2_to_f32x2(packed[3]);
    out[0] = p0[0]; out[1] = p0[1];
    out[2] = p1[0]; out[3] = p1[1];
    out[4] = p2[0]; out[5] = p2[1];
    out[6] = p3[0]; out[7] = p3[1];
}

__device__ __forceinline__ vec4_uint pack_f32x8_bf16_fast(const float (&in)[8]) {
    return vec4_uint{
        prim::pack_bf16x2_fast(in[0], in[1]),
        prim::pack_bf16x2_fast(in[2], in[3]),
        prim::pack_bf16x2_fast(in[4], in[5]),
        prim::pack_bf16x2_fast(in[6], in[7])};
}

__device__ __forceinline__ vec4_uint pack_2x_bf16x4_to_u32x4(vec4_bf16 lo, vec4_bf16 hi) {
    Bf16x8 tmp{};
    tmp.b16x4[0] = lo;
    tmp.b16x4[1] = hi;
    return tmp.v4u32;
}

__device__ __forceinline__ void unpack_u32x4_to_2x_bf16x4(
    vec4_uint in, vec4_bf16& lo, vec4_bf16& hi) {
    Bf16x8 tmp{};
    tmp.v4u32 = in;
    lo = tmp.b16x4[0];
    hi = tmp.b16x4[1];
}

// Involution (4*g + i <-> g + 4*i) on gfx936; 0-instruction no-op on gfx938.
__device__ __forceinline__ void contig_to_jump_2x_bf16x4(
    vec4_bf16 lo_c, vec4_bf16 hi_c, int r, int g,
    vec4_bf16& lo_j, vec4_bf16& hi_j) {
#if defined(__gfx938__)
    (void)r; (void)g;
    lo_j = lo_c;
    hi_j = hi_c;
#else
    const std::uint32_t u0 = static_cast<std::uint32_t>(lo_c[0]) | (static_cast<std::uint32_t>(hi_c[0]) << 16);
    const std::uint32_t u1 = static_cast<std::uint32_t>(lo_c[1]) | (static_cast<std::uint32_t>(hi_c[1]) << 16);
    const std::uint32_t u2 = static_cast<std::uint32_t>(lo_c[2]) | (static_cast<std::uint32_t>(hi_c[2]) << 16);
    const std::uint32_t u3 = static_cast<std::uint32_t>(lo_c[3]) | (static_cast<std::uint32_t>(hi_c[3]) << 16);
    std::uint32_t q0, q1, q2, q3;
    dev::jump_to_contig_u32x4(u0, u1, u2, u3, r, g, q0, q1, q2, q3);
    lo_j = vec4_bf16{
        static_cast<unsigned short>(q0 & 0xFFFFu),
        static_cast<unsigned short>(q1 & 0xFFFFu),
        static_cast<unsigned short>(q2 & 0xFFFFu),
        static_cast<unsigned short>(q3 & 0xFFFFu)};
    hi_j = vec4_bf16{
        static_cast<unsigned short>(q0 >> 16),
        static_cast<unsigned short>(q1 >> 16),
        static_cast<unsigned short>(q2 >> 16),
        static_cast<unsigned short>(q3 >> 16)};
#endif
}

// 32-lane row L2Norm (lanes 0..31 and 32..63 are two independent 128-dim rows, 4 elems/lane).
__device__ __forceinline__ void l2norm_f32x4_row32(vec4_fp32& v, float eps) {
#pragma clang fp contract(off)
    const vec2_fp32 p0 = dev::pk_mul_f32(vec2_fp32{v[0], v[1]}, vec2_fp32{v[0], v[1]});
    const vec2_fp32 p1 = dev::pk_fma_f32(vec2_fp32{v[2], v[3]}, vec2_fp32{v[2], v[3]}, p0);
    const float sq = prim::warp_sum_32(p1[0] + p1[1]);
    const float inv = dev::kda_rsqrt_exact(sq + eps);
    const vec2_fp32 inv2{inv, inv};
    const vec2_fp32 r0 = dev::pk_mul_f32(vec2_fp32{v[0], v[1]}, inv2);
    const vec2_fp32 r1 = dev::pk_mul_f32(vec2_fp32{v[2], v[3]}, inv2);
    v = vec4_fp32{r0[0], r0[1], r1[0], r1[1]};
}

// 0.00%-BC row permutation for per-wave private 1 KiB o_lds[32][16] in Stage 2 (0 s_barrier!).
__device__ __forceinline__ int stage2_o_phys_row(int row) {
#if defined(__gfx938__)
    return ((row & 3) << 3) | ((row & 8) >> 1) | ((row & 16) >> 3) | ((row & 4) >> 2);
#else
    return ((row & 12) << 1) | ((row & 2) << 1) | ((row & 16) >> 3) | (row & 1);
#endif
}

__device__ __forceinline__ int stage2_o_inv_phys_row(int phys) {
#if defined(__gfx938__)
    return ((phys & 2) << 3) | ((phys & 4) << 1) | ((phys & 1) << 2) | ((phys >> 3) & 3);
#else
    return ((phys & 2) << 3) | ((phys & 24) >> 1) | ((phys & 4) >> 1) | (phys & 1);
#endif
}

__device__ __forceinline__ vec4_bf16 load_bf16x4_global_u32(
    const std::uint16_t* base, std::uint32_t elem_off) {
    return *dev::as_global_const<vec4_bf16>(base + static_cast<std::size_t>(elem_off));
}

__device__ __forceinline__ vec4_fp32 load_f32x4_global_u32(
    const float* base, std::uint32_t elem_off) {
    return *dev::as_global_const<vec4_fp32>(base + static_cast<std::size_t>(elem_off));
}

__device__ __forceinline__ void jump_2x_f32x4_to_contig_bf16x4(
    vec4_fp32 a,
    vec4_fp32 b,
    int r,
    int g,
    vec4_bf16& out_a,
    vec4_bf16& out_b) {
#if defined(__gfx938__)
    (void)r; (void)g;
    out_a = dev::pack_f32x4_bf16_rne(a);
    out_b = dev::pack_f32x4_bf16_rne(b);
#else
    const std::uint32_t u0 = static_cast<std::uint32_t>(prim::f32_to_bf16_fast(a[0])) |
                             (static_cast<std::uint32_t>(prim::f32_to_bf16_fast(b[0])) << 16);
    const std::uint32_t u1 = static_cast<std::uint32_t>(prim::f32_to_bf16_fast(a[1])) |
                             (static_cast<std::uint32_t>(prim::f32_to_bf16_fast(b[1])) << 16);
    const std::uint32_t u2 = static_cast<std::uint32_t>(prim::f32_to_bf16_fast(a[2])) |
                             (static_cast<std::uint32_t>(prim::f32_to_bf16_fast(b[2])) << 16);
    const std::uint32_t u3 = static_cast<std::uint32_t>(prim::f32_to_bf16_fast(a[3])) |
                             (static_cast<std::uint32_t>(prim::f32_to_bf16_fast(b[3])) << 16);
    std::uint32_t q0, q1, q2, q3;
    dev::jump_to_contig_u32x4(u0, u1, u2, u3, r, g, q0, q1, q2, q3);
    out_a = vec4_bf16{
        static_cast<unsigned short>(q0 & 0xFFFFu),
        static_cast<unsigned short>(q1 & 0xFFFFu),
        static_cast<unsigned short>(q2 & 0xFFFFu),
        static_cast<unsigned short>(q3 & 0xFFFFu)};
    out_b = vec4_bf16{
        static_cast<unsigned short>(q0 >> 16),
        static_cast<unsigned short>(q1 >> 16),
        static_cast<unsigned short>(q2 >> 16),
        static_cast<unsigned short>(q3 >> 16)};
#endif
}

// Compact 0%-BC [16, 16] BF16 in-place transpose in 512 B disjoint inv_b scratch:
//   - DPP 0xB1 pairs adjacent r lanes -> 2x ds_write_b32 + wait_lgkmcnt<0> + 1x ds_read_b64.
//   - Drains ds_read_b64 before return so back-to-back hi/lo calls stay WAR-free.
__device__ __forceinline__ vec4_bf16 transpose_16x16_bf16_t512(
    vec4_bf16 b_b,
    std::uint16_t* inv_b_512,
    int r,
    int g) {
#pragma clang fp contract(off)
    const bool is_odd = ((r & 1) != 0);
    const std::uint32_t s0 = static_cast<std::uint32_t>(is_odd ? b_b[0] : b_b[2]);
    const std::uint32_t s1 = static_cast<std::uint32_t>(is_odd ? b_b[1] : b_b[3]);
#if defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t r0 = static_cast<std::uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(s0), 0xB1, 15, 15, true));
    const std::uint32_t r1 = static_cast<std::uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(s1), 0xB1, 15, 15, true));
#else
    const std::uint32_t r0 = s0;
    const std::uint32_t r1 = s1;
#endif
    const std::uint32_t w0 = is_odd
        ? (r0 | (static_cast<std::uint32_t>(b_b[2]) << 16))
        : (static_cast<std::uint32_t>(b_b[0]) | (r0 << 16));
    const std::uint32_t w1 = is_odd
        ? (r1 | (static_cast<std::uint32_t>(b_b[3]) << 16))
        : (static_cast<std::uint32_t>(b_b[1]) | (r1 << 16));
    auto* dst32 = reinterpret_cast<std::uint32_t*>(inv_b_512);
    const int row0 = 4 * g + (is_odd ? 2 : 0);
    const int col4 = r >> 2;
    const unsigned half = static_cast<unsigned>((r >> 1) & 1);
    dst32[fz_blk4(row0,     col4) * 2u + half] = w0;
    dst32[fz_blk4(row0 + 1, col4) * 2u + half] = w1;
    prim::wait_lgkmcnt<0>();  // Intra-wave cross-lane RAW
    vec4_bf16 b_t{};
    __builtin_memcpy(&b_t, &inv_b_512[fz_blk4(r, g) * 4u], 8u);
    prim::wait_lgkmcnt<0>();
    return b_t;
}

// 2-term BF16 split (hi + lo, ~14-bit mantissa) for ill-conditioned Schur inversion.
__device__ __forceinline__ void split_f32x4_bf16_rne(
    vec4_fp32 x, vec4_bf16& hi, vec4_bf16& lo) {
#pragma clang fp contract(off)
    hi = dev::pack_f32x4_bf16_rne(x);
    const vec4_fp32 hi_f = unpack_bf16x4_f32(hi);
    lo = dev::pack_f32x4_bf16_rne(vec4_fp32{
        x[0] - hi_f[0], x[1] - hi_f[1], x[2] - hi_f[2], x[3] - hi_f[3]});
}

// Rolled 2-part 3-MMAC 16x16 matmul in 2-term BF16-split using 512 B disjoint inv_b scratch (0 B extra LDS).
__device__ __forceinline__ vec4_fp32 matmul_16x16_presplit_bf16_t512(
    vec4_bf16 a_hi,
    vec4_bf16 a_lo,
    vec4_bf16 b_hi,
    vec4_bf16 b_lo,
    std::uint16_t* inv_b_512,
    int r,
    int g) {
#pragma clang fp contract(off)
    vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
        const vec4_bf16 bt = transpose_16x16_bf16_t512(
            (part == 0) ? b_hi : b_lo, inv_b_512, r, g);
        acc = dev::mmac_bf16(a_hi, bt, acc);
        if (part == 0) {
            acc = dev::mmac_bf16(a_lo, bt, acc);
        }
    }
    return dev::mmac_to_contig_f32x4(acc, r, g);
}

// ============================================================================
// Hybrid Exact 16x16 Triangular Inversion:
//   - Step 1 (4x4): exact 24-bit FP32 DPP (0 LDS, 0 MMAC)
//   - Step 2 (4x4->8x8): exact 24-bit FP32 DPP + shfl_swap + 6 bpermute (0 LDS)
//   - Step 3 (8x8->16x16): rolled 2-iter 2-term BF16-split 3-MMAC Schur (512 B disjoint LDS!)
// ============================================================================
__device__ __forceinline__ vec4_fp32 diag4_inv_dpp(
    int r4, std::uint32_t m_diag4, vec4_fp32 neg_l) {
#pragma clang fp contract(off)
    const std::uint32_t m_gt0 = dev::mask_gt_i32(r4, 0);
    const std::uint32_t m_gt1 = dev::mask_gt_i32(r4, 1);
    const std::uint32_t m_gt2 = dev::mask_gt_i32(r4, 2);
    const float nl0 = dev::f32_mask(m_gt0, neg_l[0]);
    const float nl1 = dev::f32_mask(m_gt1, neg_l[1]);
    const float nl2 = dev::f32_mask(m_gt2, neg_l[2]);
    float a0 = nl0;
    float a1 = nl1;
    const float a2 = nl2;
#if defined(__HIP_DEVICE_COMPILE__)
    const float a10 = __int_as_float(
        __builtin_amdgcn_update_dpp(0, __float_as_int(a0), 0x55, 15, 15, true));
    a0 = fmaf(nl1, a10, a0);
    const float a20 = __int_as_float(
        __builtin_amdgcn_update_dpp(0, __float_as_int(a0), 0xAA, 15, 15, true));
    const float a21 = __int_as_float(
        __builtin_amdgcn_update_dpp(0, __float_as_int(a1), 0xAA, 15, 15, true));
    a0 = fmaf(nl2, a20, a0);
    a1 = fmaf(nl2, a21, a1);
#endif
    return vec4_fp32{
        dev::f32_mask(m_diag4, dev::f32_sel(dev::mask_eq_i32(r4, 0), 1.0F, a0)),
        dev::f32_mask(m_diag4, dev::f32_sel(dev::mask_eq_i32(r4, 1), 1.0F, dev::f32_mask(m_gt1, a1))),
        dev::f32_mask(m_diag4, dev::f32_sel(dev::mask_eq_i32(r4, 2), 1.0F, dev::f32_mask(m_gt2, a2))),
        dev::f32_mask(m_diag4, dev::f32_mask(dev::mask_eq_i32(r4, 3), 1.0F))};
}

__device__ __forceinline__ vec4_fp32 invert_16x16_diag_block_kda(
    vec4_fp32 neg_l,
    std::uint16_t* inv_b_512,
    int lane_in) {
#pragma clang fp contract(off)
    const int lane = no_licm_i32(lane_in);
    const int r = lane & 15;
    const int g = lane >> 4;
    const int r4 = r & 3;
    const int rb4 = r >> 2;
    const int cb4 = g;

    // Step 1: exact 4x4 diagonal blocks via DPP (0 LDS)
    vec4_fp32 a = diag4_inv_dpp(r4, dev::mask_eq_i32(rb4, cb4), neg_l);

    // Step 2: 4x4 -> 8x8 off-diag blocks (rb4=1,g=0) and (rb4=3,g=2) via DPP + bpermute (0 LDS)
    {
        const float a11_0 = dev::f32_mask(dev::mask_gt_i32(r4, 0), prim::shfl_swap_f32<16>(a[0]));
        const float a11_1 = dev::f32_mask(dev::mask_gt_i32(r4, 1), prim::shfl_swap_f32<16>(a[1]));
        const float a11_2 = dev::f32_mask(dev::mask_gt_i32(r4, 2), prim::shfl_swap_f32<16>(a[2]));
        float t[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float acc = neg_l[j];
#if defined(__HIP_DEVICE_COMPILE__)
            const float q0 = __int_as_float(
                __builtin_amdgcn_update_dpp(0, __float_as_int(neg_l[j]), 0x00, 15, 15, true));
            const float q1 = __int_as_float(
                __builtin_amdgcn_update_dpp(0, __float_as_int(neg_l[j]), 0x55, 15, 15, true));
            const float q2 = __int_as_float(
                __builtin_amdgcn_update_dpp(0, __float_as_int(neg_l[j]), 0xAA, 15, 15, true));
            acc = fmaf(a11_0, q0, acc);
            acc = fmaf(a11_1, q1, acc);
            acc = fmaf(a11_2, q2, acc);
#endif
            t[j] = acc;
        }
        const int base_a00 = (g << 4) | (((rb4 - 1) & 3) << 2);
        const float a00_10 = prim::bpermute_f32(a[0], base_a00 + 1);
        const float a00_20 = prim::bpermute_f32(a[0], base_a00 + 2);
        const float a00_21 = prim::bpermute_f32(a[1], base_a00 + 2);
        const float a00_30 = prim::bpermute_f32(a[0], base_a00 + 3);
        const float a00_31 = prim::bpermute_f32(a[1], base_a00 + 3);
        const float a00_32 = prim::bpermute_f32(a[2], base_a00 + 3);
        const float b3 = t[3];
        const float b2 = fmaf(t[3], a00_32, t[2]);
        const float b1 = fmaf(t[3], a00_31, fmaf(t[2], a00_21, t[1]));
        const float b0 = fmaf(t[3], a00_30, fmaf(t[2], a00_20, fmaf(t[1], a00_10, t[0])));
        const std::uint32_t m_off8 = dev::mask_eq_i32(((rb4 & 1) << 2) | (rb4 - cb4), 5);
        a[0] = dev::f32_sel(m_off8, b0, a[0]);
        a[1] = dev::f32_sel(m_off8, b1, a[1]);
        a[2] = dev::f32_sel(m_off8, b2, a[2]);
        a[3] = dev::f32_sel(m_off8, b3, a[3]);
    }

    // Step 3: 8x8 -> 16x16 off-diag block via rolled 2-iter 2-term BF16-split Schur (512 B disjoint!)
    const std::uint32_t m_off16 = dev::mask_eq_i32(((r >> 3) << 1) | (g >> 1), 2);
    vec4_bf16 a8_hi, a8_lo;
    split_f32x4_bf16_rne(a, a8_hi, a8_lo);
    vec4_fp32 d16{
        dev::f32_mask(m_off16, neg_l[0]), dev::f32_mask(m_off16, neg_l[1]),
        dev::f32_mask(m_off16, neg_l[2]), dev::f32_mask(m_off16, neg_l[3])};
#pragma unroll 1
    for (int step = 0; step < 2; ++step) {
        vec4_bf16 d_hi, d_lo;
        split_f32x4_bf16_rne(d16, d_hi, d_lo);
        const vec4_bf16 lhs_hi = (step == 0) ? a8_hi : d_hi;
        const vec4_bf16 lhs_lo = (step == 0) ? a8_lo : d_lo;
        const vec4_bf16 rhs_hi = (step == 0) ? d_hi : a8_hi;
        const vec4_bf16 rhs_lo = (step == 0) ? d_lo : a8_lo;
        d16 = matmul_16x16_presplit_bf16_t512(lhs_hi, lhs_lo, rhs_hi, rhs_lo, inv_b_512, r, g);
    }
    return vec4_fp32{a[0] + d16[0], a[1] + d16[1], a[2] + d16[2], a[3] + d16[3]};
}

__device__ __forceinline__ vec4_fp32 mask_unit_lower_diag16_valid_f32(
    vec4_fp32 v_f32, int row_base, int r, int g, int valid_rows) {
    const int row_g = row_base + r;
    const std::uint32_t m_valid = dev::mask_gt_i32(valid_rows, row_g);
    const int col0 = g * 4;
    vec4_fp32 out{};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = col0 + j;
        const std::uint32_t m_lt = dev::mask_gt_i32(r, c);
        const std::uint32_t m_eq = dev::mask_eq_i32(r, c);
        out[j] = dev::f32_mask(m_valid, dev::f32_sel(m_eq, 1.0F, dev::f32_mask(m_lt, v_f32[j])));
    }
    return out;
}

// ============================================================================
// Global State Load / Store for H^T Register Layout (compact, branch-minimal, 0 flat_*)
// ============================================================================
__device__ __forceinline__ void load_state_to_htreg(
    vec4_fp32 (&ht_reg)[8],
    const void* base_ptr,
    std::int64_t elem_off,
    bool is_bf16,
    bool state_v_first,
    int v_base,
    int wave,
    int r,
    int g) {
    if (base_ptr == nullptr || elem_off < 0LL) {
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            ht_reg[kt] = vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
        }
        return;
    }
    const int v = v_base + wave * 16 + r;
    const int k_stride = state_v_first ? 1 : 128;
    const int v_offset = state_v_first ? (v * 128) : v;
    if (is_bf16) {
        const auto* bf16_p = dev::as_global_const<std::uint16_t>(base_ptr) + elem_off + v_offset;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            vec4_fp32 vals{};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = kt * 16 + dev::mmac_col_in_tile16(g, j);
                vals[j] = prim::bf16_to_f32(bf16_p[k * k_stride]);
            }
            ht_reg[kt] = vals;
            if ((kt & 1) == 1) prim::sched_barrier();
        }
    } else {
        const auto* f32_p = dev::as_global_const<float>(base_ptr) + elem_off + v_offset;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            vec4_fp32 vals{};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = kt * 16 + dev::mmac_col_in_tile16(g, j);
                vals[j] = f32_p[k * k_stride];
            }
            ht_reg[kt] = vals;
            if ((kt & 1) == 1) prim::sched_barrier();
        }
    }
}

__device__ __forceinline__ void store_htreg_to_state(
    const vec4_fp32 (&ht_reg)[8],
    void* base_ptr,
    std::int64_t elem_off,
    bool is_bf16,
    bool state_v_first,
    int v_base,
    int wave,
    int r,
    int g) {
    if (base_ptr == nullptr || elem_off < 0LL) return;
    const int v = v_base + wave * 16 + r;
    const int k_stride = state_v_first ? 1 : 128;
    const int v_offset = state_v_first ? (v * 128) : v;
    if (is_bf16) {
        auto* bf16_p = dev::as_global_mut<std::uint16_t>(base_ptr) + elem_off + v_offset;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const vec4_fp32 vals = ht_reg[kt];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = kt * 16 + dev::mmac_col_in_tile16(g, j);
                bf16_p[k * k_stride] = prim::f32_to_bf16_fast(vals[j]);
            }
        }
    } else {
        auto* f32_p = dev::as_global_mut<float>(base_ptr) + elem_off + v_offset;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const vec4_fp32 vals = ht_reg[kt];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = kt * 16 + dev::mmac_col_in_tile16(g, j);
                f32_p[k * k_stride] = vals[j];
            }
        }
    }
}

__device__ __forceinline__ int exp2_glast_lds_idx(int d) {
#if defined(__gfx938__)
    return d;
#else
    const int kt = d >> 4;
    const int in_t = d & 15;
    const int g_of_d = in_t & 3;
    const int j_of_d = in_t >> 2;
    return (kt << 4) | (g_of_d << 2) | j_of_d;
#endif
}

// Split beta into async raw load (0 vmcnt stall during prefetch!) + compute prep!
__device__ __forceinline__ std::uint32_t load_raw_beta_async(
    const void* beta_ptr,
    std::int64_t tok,
    int hv,
    int nvh,
    std::uint32_t uflags) {
    const std::int64_t off = tok * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv);
    if ((uflags & kFwdFlagBetaFp32) != 0u) {
        return dev::as_global_const<std::uint32_t>(beta_ptr)[off];
    }
    return static_cast<std::uint32_t>(dev::as_global_const<std::uint16_t>(beta_ptr)[off]);
}

__device__ __forceinline__ float decode_prepared_beta(
    std::uint32_t raw_bits,
    std::uint32_t uflags) {
#pragma clang fp contract(off)
    float b = ((uflags & kFwdFlagBetaFp32) != 0u)
        ? __uint_as_float(raw_bits)
        : prim::bf16_to_f32(static_cast<std::uint16_t>(raw_bits));
    if ((uflags & kFwdFlagFuseBetaSig) != 0u) {
        b = dev::kda_sigmoid_f32(b);
    }
    if ((uflags & kFwdFlagAllowNegEig) != 0u) {
        b *= 2.0F;
    }
    return b;
}

// Direct 16B-coalesced global loads/stores (KDA Q/K/V/O stride = H*256 B, g stride = Hv*512 B -> always 16B aligned).
// Unsigned 32-bit element offsets zero-extend cleanly -> hardware SADDR + VOFFSET (0 [ISA-RFL-SEXT], 0 64-bit VALU ptr math!).
__device__ __forceinline__ vec4_uint load_bf16x8_global_u32(
    const std::uint16_t* base, std::uint32_t elem_off) {
    return *dev::as_global_const<vec4_uint>(base + static_cast<std::size_t>(elem_off));
}

__device__ __forceinline__ void store_bf16x8_global_stream_u32(
    std::uint16_t* base, std::uint32_t elem_off, vec4_uint val) {
    prim::global_store_dwordx4<true>(base + static_cast<std::size_t>(elem_off), val);
}

__device__ __forceinline__ vec4_uint load_bf16x8_global(
    const std::uint16_t* base, std::int64_t elem_off) {
    return *dev::as_global_const<vec4_uint>(base + elem_off);
}

__device__ __forceinline__ void load_f32x8_global(
    const float* base, std::int64_t elem_off, float (&out)[8]) {
    const float* ptr = base + elem_off;
    const vec4_fp32 v0 = *dev::as_global_const<vec4_fp32>(ptr);
    const vec4_fp32 v1 = *dev::as_global_const<vec4_fp32>(ptr + 4);
    out[0] = v0[0]; out[1] = v0[1]; out[2] = v0[2]; out[3] = v0[3];
    out[4] = v1[0]; out[5] = v1[1]; out[6] = v1[2]; out[7] = v1[3];
}

}  // namespace fwd_detail
#endif  // defined(__HIPCC__)

}  // namespace hcu_la::ops::kda::gfx938
