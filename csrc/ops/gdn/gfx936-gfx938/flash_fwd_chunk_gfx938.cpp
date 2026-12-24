// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// FlashQLA gfx938/gfx936 Chunk-32 Prefill Stage 2:
//   - Auto-CP Segment Seeding (fast-decay parallel + exact slow-decay chaining)
//   - Fused H + O Chunk-32 Recurrence (zero per-chunk H HBM spill)
//
// Architecture target: 4-wave homogeneous BV=64 (256 threads), 20.5 KiB LDS
// (3 CTAs/CU = 12 waves/CU), register-resident FP32 H (32 VGPR/thread),
// 0 VGPR/SGPR spill, 0 private scratch, portable across gfx936 & gfx938.

#include "ops/gdn/gfx936-gfx938/prefill_gfx938.h"

#include <cmath>
#include <cstdint>
#include <limits>

namespace flashqla::gfx938::prefill {
namespace {

using prim::Bf16x8;
using prim::vec4_bf16;
using prim::vec4_fp32;
using prim::vec4_uint;

inline constexpr int kBV = 64;
inline constexpr int kVSplits = 128 / kBV;  // 2
inline constexpr int kVSubTiles = kBV / 16; // 4

// ============================================================================
// Kernel Argument Structs (staged into LDS to guarantee 0 SGPR spill)
// ============================================================================
struct FwdCpSeedArgs {
    const std::uint16_t* k_ptr;
    const std::uint16_t* v_ptr;
    const std::uint16_t* a_ptr;
    const float* g_ptr;
    const float* beta_ptr;
    const void* initial_state_ptr;
    FwdPagedState paged;
    FwdAutoCpDevice cp;
    int num_tokens;
    int num_sequences;
    int num_query_heads;
    int num_value_heads;
    int is_varlen;
    int state_v_first;
    int k_stride_elems;
    int v_stride_elems;
    float l2norm_eps;
};

struct FwdChunkHoArgs {
    const std::uint16_t* q_ptr;
    const std::uint16_t* k_ptr;
    const std::uint16_t* v_ptr;
    const std::uint16_t* a_ptr;
    const float* g_ptr;
    const float* beta_ptr;
    const std::uint16_t* s_qk_ptr;  // [total_chunks, Hq, 32, 32] BF16
    const void* initial_state_ptr;
    const std::int64_t* cu_seqlens_ptr;
    const std::int64_t* chunk_offsets_ptr;
    const std::int32_t* doc_order_ptr;
    std::uint16_t* o_ptr;
    std::uint16_t* h_ptr;           // Optional [total_chunks, Hv, 128, 128] BF16
    void* ht_ptr;                   // Optional FP32 or BF16
    FwdPagedState paged;
    FwdAutoCpDevice cp;
    int num_tokens;
    int num_sequences;
    int num_query_heads;
    int num_value_heads;
    int is_varlen;
    int state_v_first;
    float scale;
    float l2norm_eps;
    int q_stride_elems;
    int k_stride_elems;
    int v_stride_elems;
};

// Compact <= 21 KiB LDS layout -> 3 CTAs/CU (12 waves/CU) on 64 KiB LDS/CU.
struct alignas(16) ChunkCtrlLds {
    float g_l2[32];    // 128 B
    float gamma[32];   // 128 B
    float delta[32];   // 128 B
    float beta[32];    // 128 B
};
static_assert(sizeof(ChunkCtrlLds) == 512u);

// Zero-byte-overhead XOR bank-swizzle helpers (silicon-verified swiz_diff=0 with ds_read_m32x16_bf16).
// Bit-rotated row mask `((row & 1) << 2) | ((row >> 1) & 3)` flips bit 2 on odd rows so consecutive
// rows inside ds_read_m32x16_bf16 hit opposite 16-bank halves -> 0% bank conflict on matrix reads!
__device__ __forceinline__ unsigned swiz_row_mask(int row) {
    return ((static_cast<unsigned>(row) & 1u) << 2) | ((static_cast<unsigned>(row) >> 1) & 3u);
}
inline constexpr int kSwiz128TileElems = 2048;  // 16*128 BF16 = 4,096 B (16B-aligned XOR swizzle for ds_read_m32x16_bf16)

__device__ __forceinline__ unsigned swiz128_elem_blk8(int row, int blk8) {
    return static_cast<unsigned>(row) * 128u +
           ((static_cast<unsigned>(blk8) ^ swiz_row_mask(row)) << 3);
}
__device__ __forceinline__ unsigned swiz128_blk4(int row, int col_blk4) {
    const unsigned blk8 = static_cast<unsigned>(col_blk4) >> 1;
    const unsigned half = static_cast<unsigned>(col_blk4) & 1u;
    return static_cast<unsigned>(row) * 32u + ((blk8 ^ swiz_row_mask(row)) << 1) + half;
}
__device__ __forceinline__ unsigned swiz64_blk8(int row, int blk8) {
    return static_cast<unsigned>(row) * 8u + (static_cast<unsigned>(blk8) ^ swiz_row_mask(row));
}
__device__ __forceinline__ unsigned swiz64_blk4(int row, int col_blk4) {
    const unsigned blk8 = static_cast<unsigned>(col_blk4) >> 1;
    const unsigned half = static_cast<unsigned>(col_blk4) & 1u;
    return static_cast<unsigned>(row) * 16u + ((blk8 ^ swiz_row_mask(row)) << 1) + half;
}
__device__ __forceinline__ Bf16x8 read_m32x16_swiz128(const std::uint16_t* tile16x128, int vt, int lane) {
    const int r = lane >> 2;
    const int blk8 = lane & 3;
    return prim::ds_read_m32x16_bf16(tile16x128 + swiz128_elem_blk8(r, vt * 4 + blk8));
}
__device__ __forceinline__ Bf16x8 read_m32x16_swiz64(const std::uint16_t* tile16x64, int vt, int lane) {
    const int r = lane >> 2;
    const int blk8 = lane & 3;
    return prim::ds_read_m32x16_bf16(tile16x64 + swiz64_blk8(r, vt * 4 + blk8) * 8u);
}

// 0.00%-BC XOR swizzle for 256B/128B-coalesced Q/O staging on gfx938 & gfx936.
// Writer/reader: ds_write_b64/ds_read_b64 at (row, col4); ds_read_b128/ds_write_b128 at (row, blk8)
// with wave-uniform half-swap when ((row >> 3) & 1) != 0.
__device__ __forceinline__ unsigned swiz128_o938_elem_blk4(int row, int col4) {
    const unsigned blk8 = static_cast<unsigned>(col4) >> 1;
    const unsigned half = static_cast<unsigned>(col4) & 1u;
    const unsigned p_blk8 = blk8 ^ (static_cast<unsigned>(row) & 15u);
    const unsigned p_half = half ^ ((static_cast<unsigned>(row) >> 3) & 1u);
    return (p_blk8 << 3) + (p_half << 2);
}
__device__ __forceinline__ unsigned swiz128_o938_elem_blk8(int row, int blk8) {
    return (static_cast<unsigned>(blk8) ^ (static_cast<unsigned>(row) & 15u)) << 3;
}
__device__ __forceinline__ unsigned swiz64_o938_elem_blk4(int row, int col4) {
    const unsigned blk8 = static_cast<unsigned>(col4) >> 1;
    const unsigned half = static_cast<unsigned>(col4) & 1u;
    const unsigned p_blk8 = blk8 ^ (static_cast<unsigned>(row) & 7u);
    const unsigned p_half = half ^ ((static_cast<unsigned>(row) >> 3) & 1u);
    return (p_blk8 << 3) + (p_half << 2);
}
__device__ __forceinline__ unsigned swiz64_o938_elem_blk8(int row, int blk8) {
    return (static_cast<unsigned>(blk8) ^ (static_cast<unsigned>(row) & 7u)) << 3;
}

#if defined(__gfx938__)
__device__ __forceinline__ Bf16x8 read_mls_a_gfx938(const std::uint16_t* tile32x32, int wr) {
    return (wr == 0)
        ? prim::ds_read_matrix_trans_format_bf16_gfx938<0>(tile32x32)
        : prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(tile32x32);
}

__device__ __forceinline__ Bf16x8 read_mls_t_a_gfx938(const std::uint16_t* tile32x32, int wr, int lane) {
    return prim::ds_read_mt16x32_bf16_alt2_gfx938(tile32x32 + wr * 512 + lane * 8);
}

template <int ImmByteOff = 0>
__device__ __forceinline__ Bf16x8 ds_read_matrix_format_bf16_gfx938(const void* lds_base_ptr) {
    Bf16x8 out{};
    auto* ptr = (__attribute__((address_space(3))) short*)const_cast<void*>(lds_base_ptr);
    out.i16x8 = __builtin_hcu_ds_read_matrix_format_bf16(ptr, ImmByteOff, 2, 1, 0);
    return out;
}

struct alignas(16) ChunkHoLds128Mls938 {
    std::uint16_t k_lds[4][1024];  //  8,192 B (4 x [32, 32] linear BF16)
    union {
        std::uint16_t q_lds[4][1024];  //  8,192 B (Phase 1-2: 4 x [32, 32] linear BF16)
        std::uint16_t v_lds[4][1024];  //  8,192 B (Phase 2b-3: 4 x [32, 32] linear BF16)
        std::uint16_t o_lds[32][128];  //  8,192 B (Phase 3b-4: 0%-BC 256B-coalesced O staging, BV=128)
        std::uint16_t o_lds64[32][64]; //  4,096 B (Phase 3b-4: 0%-BC 128B-coalesced O staging, BV=64)
    } qv;                              //  8,192 B
    std::uint16_t f_lds[3][256];   //  1,536 B (00, 10, 11 blocks, 0.00% BC)
    std::uint16_t z_lds[3][256];   //  1,536 B (00, 10, 11 blocks, 0.00% BC)
    float g_l2[32];                //    128 B
    float gamma[32];               //    128 B
    float delta[32];               //    128 B
    float beta[32];                //    128 B
    int epilogue_meta[8];          //     32 B
};
static_assert(sizeof(ChunkHoLds128Mls938) <= 21504u, "MLS938 Stage 2 LDS must stay <= 21,504 B (3 CTAs/CU = 24w/CU)");

__device__ __forceinline__ void load_state_to_htreg_8w_938(
    vec4_fp32 (&ht_reg)[8],
    const void* base_ptr,
    std::int64_t elem_off,
    bool is_bf16,
    int state_v_first,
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
    const auto* f32_p = detail::as_global_const<float>(base_ptr) + elem_off;
    const auto* bf16_p = detail::as_global_const<std::uint16_t>(base_ptr) + elem_off;
    const int v = v_base + wave * 16 + r;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        vec4_fp32 vals{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = kt * 16 + g * 4 + j;
            const int idx = state_v_first ? (v * 128 + k) : (k * 128 + v);
            vals[j] = is_bf16 ? prim::bf16_to_f32(bf16_p[idx]) : f32_p[idx];
        }
        ht_reg[kt] = vals;
        if ((kt & 1) == 1) prim::sched_barrier();
    }
}

__device__ __forceinline__ void store_htreg_to_state_8w_938(
    const vec4_fp32 (&ht_reg)[8],
    void* base_ptr,
    std::int64_t elem_off,
    bool is_bf16,
    int state_v_first,
    int v_base,
    int wave,
    int r,
    int g) {
    if (base_ptr == nullptr || elem_off < 0LL) return;
    auto* f32_p = detail::as_global_mut<float>(base_ptr) + elem_off;
    auto* bf16_p = detail::as_global_mut<std::uint16_t>(base_ptr) + elem_off;
    const int v = v_base + wave * 16 + r;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const vec4_fp32 vals = ht_reg[kt];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = kt * 16 + g * 4 + j;
            const int idx = state_v_first ? (v * 128 + k) : (k * 128 + v);
            if (is_bf16) {
                bf16_p[idx] = detail::bf16_rne_branchless(vals[j]);
            } else {
                f32_p[idx] = vals[j];
            }
        }
    }
}
#elif defined(__gfx936__)
// ============================================================================
// gfx936 3-CTA/CU (24w/CU BV=128, 12w/CU BV=64) H^T-Resident Stage-2 Engine
// Uses <= 20,000 B LDS (ceil_512 = 20,480 B <= 21,504 B), 0 MLS/lit_lts,
// swiz32 K^T/Q^T (0%-BC ds_read_m32x16 + direct ds_read_b64 K), direct-to-VGPR V,
// software-pipelined K/Q/ctrl/V/A/S_qk, and 0%-BC 256B/128B-coalesced O stores.
// ============================================================================
struct alignas(16) ChunkHoLds128Gfx936 {
    union {
        std::uint16_t k_t[8][512];                  //  8,192 B (BV=64 swiz32)
        std::uint16_t k_lds[2][kSwiz128TileElems];  //  8,192 B (BV=128 untransposed 0%-BC swiz128)
    };
    union {
        std::uint16_t q_t[8][512];                  //  8,192 B (BV=64 swiz32)
        std::uint16_t v_t[8][512];                  //  8,192 B (BV=64 swiz32)
        std::uint16_t q_lds[2][kSwiz128TileElems];  //  8,192 B (BV=128 untransposed 0%-BC swiz128_o938)
        std::uint16_t v_lds[2][kSwiz128TileElems];  //  8,192 B (BV=128 untransposed 0%-BC swiz128)
        std::uint16_t o_lds[32][128];               //  8,192 B (0%-BC 256B-coalesced O staging)
    } qvo;                                          //  8,192 B
    std::uint16_t f_lds[3][256];   //  1,536 B (00, 10, 11 blocks, 0.00% BC)
    std::uint16_t z_lds[3][256];   //  1,536 B (00, 10, 11 blocks, 0.00% BC)
    float g_l2[32];                //    128 B
    float gamma[32];               //    128 B
    float gamma_j[32];             //    128 B (pre-scaled scale*gamma in jump order -> 1 ds_read_b128!)
    float delta[32];               //    128 B (jump order in BV=128 -> 1 ds_read_b128!)
    float beta[32];                //    128 B
    int epilogue_meta[8];          //     32 B
};
static_assert(sizeof(ChunkHoLds128Gfx936) <= 21504u, "gfx936 H^T Stage 2 LDS must stay <= 21,504 B (3 CTAs/CU)");

__device__ __forceinline__ unsigned swiz32_blk8(int kt, int row, int blk8) {
    return static_cast<unsigned>(row) * 4u +
           (static_cast<unsigned>(blk8) ^ ((static_cast<unsigned>(kt) ^ (static_cast<unsigned>(row) >> 1)) & 3u));
}
__device__ __forceinline__ unsigned swiz32_blk4(int kt, int row, int col4) {
    const unsigned blk8 = static_cast<unsigned>(col4) >> 1;
    const unsigned half = static_cast<unsigned>(col4) & 1u;
    return (swiz32_blk8(kt, row, static_cast<int>(blk8)) << 1) + half;
}
__device__ __forceinline__ Bf16x8 read_m32x16_swiz32(const std::uint16_t* tile16x32, int kt, int lane) {
    const int r_rd = lane >> 2;
    const int blk8 = lane & 3;
    return prim::ds_read_m32x16_bf16(tile16x32 + swiz32_blk8(kt, r_rd, blk8) * 8u);
}
__device__ __forceinline__ vec4_bf16 read_b64_swiz32(const std::uint16_t* tile16x32, int kt, int row, int col4) {
    vec4_bf16 out{};
    __builtin_memcpy(&out, tile16x32 + swiz32_blk4(kt, row, col4) * 4u, 8u);
    return out;
}

// Transpose 4 consecutive token rows (g = 0..3) x 128 K cols (r = blk8 in 0..15, 8 BF16/lane)
// into swiz32 [8][16_K, 32_T] using 3 ds_bpermute (jump_to_contig_u32x4) + 2 ds_write_b64.
__device__ __forceinline__ void write_kqt_4rows_to_swiz32(
    std::uint16_t (&dst_t)[8][512],
    vec4_uint v,
    int col4,
    int r,
    int g) {
    std::uint32_t q0, q1, q2, q3;
    detail::jump_to_contig_u32x4(v[0], v[1], v[2], v[3], r, g, q0, q1, q2, q3);
    const vec4_bf16 row_even{
        static_cast<unsigned short>(q0 & 0xFFFFu),
        static_cast<unsigned short>(q1 & 0xFFFFu),
        static_cast<unsigned short>(q2 & 0xFFFFu),
        static_cast<unsigned short>(q3 & 0xFFFFu)};
    const vec4_bf16 row_odd{
        static_cast<unsigned short>(q0 >> 16),
        static_cast<unsigned short>(q1 >> 16),
        static_cast<unsigned short>(q2 >> 16),
        static_cast<unsigned short>(q3 >> 16)};
    const int kt = r >> 1;
    const int k_even = ((r & 1) << 3) + (g << 1);
    __builtin_memcpy(&dst_t[kt][swiz32_blk4(kt, k_even, col4) * 4u], &row_even, 8u);
    __builtin_memcpy(&dst_t[kt][swiz32_blk4(kt, k_even + 1, col4) * 4u], &row_odd, 8u);
}

__device__ __forceinline__ void write_vt64_4rows_to_swiz32(
    std::uint16_t (&dst_t)[8][512],
    vec4_uint v,
    int col4,
    int r,
    int g) {
    std::uint32_t q0, q1, q2, q3;
    detail::jump_to_contig_u32x4(v[0], v[1], v[2], v[3], r, g, q0, q1, q2, q3);
    if (r < 8) {
        const vec4_bf16 row_even{
            static_cast<unsigned short>(q0 & 0xFFFFu),
            static_cast<unsigned short>(q1 & 0xFFFFu),
            static_cast<unsigned short>(q2 & 0xFFFFu),
            static_cast<unsigned short>(q3 & 0xFFFFu)};
        const vec4_bf16 row_odd{
            static_cast<unsigned short>(q0 >> 16),
            static_cast<unsigned short>(q1 >> 16),
            static_cast<unsigned short>(q2 >> 16),
            static_cast<unsigned short>(q3 >> 16)};
        const int kt = r >> 1;  // 0..3
        const int k_even = ((r & 1) << 3) + (g << 1);
        __builtin_memcpy(&dst_t[kt][swiz32_blk4(kt, k_even, col4) * 4u], &row_even, 8u);
        __builtin_memcpy(&dst_t[kt][swiz32_blk4(kt, k_even + 1, col4) * 4u], &row_odd, 8u);
    }
}

// State load/store for gfx936 H^T-resident jump FP32 layout:
// ht_reg[kt][j] = H^T[v = v_base + wave*16 + r, k = kt*16 + g + 4*j].
__device__ __forceinline__ void load_state_to_htreg_936(
    vec4_fp32 (&ht_reg)[8],
    const void* base_ptr,
    std::int64_t elem_off,
    bool is_bf16,
    int state_v_first,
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
    const auto* f32_p = detail::as_global_const<float>(base_ptr) + elem_off;
    const auto* bf16_p = detail::as_global_const<std::uint16_t>(base_ptr) + elem_off;
    const int v = v_base + wave * 16 + r;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        vec4_fp32 vals{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = kt * 16 + g + j * 4;
            const int idx = state_v_first ? (v * 128 + k) : (k * 128 + v);
            vals[j] = is_bf16 ? prim::bf16_to_f32(bf16_p[idx]) : f32_p[idx];
        }
        ht_reg[kt] = vals;
        if ((kt & 1) == 1) prim::sched_barrier();
    }
}

__device__ __forceinline__ void store_htreg_to_state_936(
    const vec4_fp32 (&ht_reg)[8],
    void* base_ptr,
    std::int64_t elem_off,
    bool is_bf16,
    int state_v_first,
    int v_base,
    int wave,
    int r,
    int g) {
    if (base_ptr == nullptr || elem_off < 0LL) return;
    auto* f32_p = detail::as_global_mut<float>(base_ptr) + elem_off;
    auto* bf16_p = detail::as_global_mut<std::uint16_t>(base_ptr) + elem_off;
    const int v = v_base + wave * 16 + r;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const vec4_fp32 vals = ht_reg[kt];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = kt * 16 + g + j * 4;
            const int idx = state_v_first ? (v * 128 + k) : (k * 128 + v);
            if (is_bf16) {
                bf16_p[idx] = detail::bf16_rne_branchless(vals[j]);
            } else {
                f32_p[idx] = vals[j];
            }
        }
    }
}
#endif

// 0.00%-bank-conflict XOR swizzle for [16, 64] Q_half (ONLY ds_read_b64/ds_write_b64, never m32x16!).
// XORs all 4 bits of row into c4 (0..15), mapping all 16 lanes r=0..15 to all 16 distinct 2-bank pairs.
__device__ __forceinline__ unsigned q64_blk4(int row, int c4) {
    return static_cast<unsigned>(row) * 16u + (static_cast<unsigned>(c4) ^ static_cast<unsigned>(row));
}

// Zero-byte 0.00%-bank-conflict XOR swizzle for [16, 16] BF16 F/Z blocks (512 B/block, 8B aligned).
// Every 16-lane ds_read_b64/ds_write_b64 across r=0..15 maps to all 16 distinct bank pairs (0..31).
__device__ __forceinline__ unsigned fz_blk4(int r, int g) {
    return static_cast<unsigned>(r) * 4u + (static_cast<unsigned>(g) ^ (static_cast<unsigned>(r) >> 2));
}

struct alignas(16) ChunkHoLds {
    // 2 x [16, 128] XOR-swizzled BF16 K tiles: [t_half in 0..1][16*128]
    std::uint16_t k_lds[2][kSwiz128TileElems]; //  8,192 B
    union {
        // Full [128, 64] XOR-swizzled BF16 H tile: [k_tile16 in 0..7][16*64]
        std::uint16_t h_full[8][1024];         // 16,384 B
        struct {
            std::uint16_t y_lds[2][1024];      //  4,096 B
            std::uint16_t w_vn_lds[2][1024];   //  4,096 B
        } yw;                                  //  8,192 B
    } work;                                    // 16,384 B
    ChunkCtrlLds ctrl;                         //    512 B
    int epilogue_meta[8];                      //     32 B
};
static_assert(sizeof(ChunkHoLds) <= 25600u, "Stage 2 LDS must stay <= 25 KiB (2 CTAs/CU = 8w/CU)");

struct alignas(16) SeedLds128 {
    std::uint16_t k_lds[2][kSwiz128TileElems];         //  8,224 B (0%-conflict XOR-swizzled [16, 128])
    union {
        std::uint16_t h_half[4][kSwiz128TileElems];    // 16,448 B (0%-conflict XOR-swizzled [16, 128])
        std::uint16_t w_vn_lds[2][kSwiz128TileElems];  //  8,224 B (0%-conflict XOR-swizzled [16, 128])
    } work;                                            // 16,448 B
    std::uint16_t f_lds[3][256];               //  1,536 B (00, 10, 11 blocks, 0.00% bank conflict)
    ChunkCtrlLds ctrl;                         //    512 B
    float wave_max[8];                         //     32 B
    std::int64_t saved_i64[4];                 //     32 B: [raw_h0_off, left, right, first_c]
    int plan_ctrl[4];                          //     16 B: [start, target, flags, chain_len]
    int seed_meta[8];                          //     32 B: [first_seg, my_k, svf, k_stride, v_stride, hq, chain_len, 0]
    int chain_targets[64];                     //    256 B
};
static_assert(sizeof(SeedLds128) <= 28672u, "Seed BV=128 LDS must stay <= 28 KiB (2 CTAs/CU = 16w/CU)");

template <typename Ptr>
__device__ __forceinline__ Ptr lds_read_uniform_ptr(Ptr field) {
    return field;
}

// Load [32, 128] K chunk into XOR-swizzled k_lds[2][2048] (4 waves, 16 lanes/row -> fused K L2Norm!).
template <bool FuseL2Norm>
__device__ __forceinline__ void load_k_chunk_to_lds(
    std::uint16_t (&k_lds)[2][kSwiz128TileElems],
    const std::uint16_t* k_chunk_ptr,
    int k_stride_elems,
    int valid_rows,
    float l2norm_eps,
    int wave,
    int lane) {
    const int r_in_iter = lane >> 4;      // 0..3
    const int blk8 = lane & 15;           // 0..15 (16 lanes x 8 BF16 = 128)
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int row = wave * 8 + iter * 4 + r_in_iter;
        vec4_uint v{0u, 0u, 0u, 0u};
        if (row < valid_rows) {
            __builtin_memcpy(
                &v, k_chunk_ptr + static_cast<std::int64_t>(row) * k_stride_elems + blk8 * 8, 16u);
        }
        if constexpr (FuseL2Norm) {
            v = detail::l2norm_bf16x8_row16(v, l2norm_eps);
        } else {
            (void)l2norm_eps;
        }
        __builtin_memcpy(&k_lds[row >> 4][swiz128_elem_blk8(row & 15, blk8)], &v, 16u);
    }
}

__device__ __forceinline__ void load_ctrl_to_lds(
    ChunkCtrlLds& ctrl,
    const float* g_chunk_ptr,
    const float* beta_chunk_ptr,
    int nvh,
    int valid_rows,
    int lane) {
    float g_val = 0.0F;
    float b_val = 0.0F;
    if (lane < valid_rows) {
        const std::int64_t off = static_cast<std::int64_t>(lane) * static_cast<std::int64_t>(nvh);
        g_val = g_chunk_ptr[off];
        b_val = beta_chunk_ptr[off];
    }
    const float g_l2 = g_val * detail::kLog2E;
#if defined(__HIP_DEVICE_COMPILE__)
    const float last_l2 = __int_as_float(
        __builtin_amdgcn_readlane(__float_as_int(g_l2), valid_rows - 1));
#else
    const float last_l2 = g_l2;
#endif
    if (lane < 32) {
        const bool in_b = (lane < valid_rows);
        const float eff_l2 = in_b ? g_l2 : last_l2;
        ctrl.g_l2[lane] = eff_l2;
        ctrl.gamma[lane] = in_b ? detail::hw_exp2_f32(eff_l2) : 0.0F;
        ctrl.delta[lane] = in_b ? detail::hw_exp2_f32(last_l2 - eff_l2) : 0.0F;
        ctrl.beta[lane] = in_b ? b_val : 0.0F;
    }
}

// Load [32, 128] K chunk into XOR-swizzled k_lds[2][2048] (8 waves, 4 rows/wave, 16 lanes/row -> fused K L2Norm!).
template <bool FuseL2Norm>
__device__ __forceinline__ void load_k_chunk_to_lds_8w(
    std::uint16_t (&k_lds)[2][kSwiz128TileElems],
    const std::uint16_t* k_chunk_ptr,
    int k_stride_elems,
    int valid_rows,
    float l2norm_eps,
    int wave,
    int lane) {
    const int r_in_w = lane >> 4;         // 0..3
    const int blk8 = lane & 15;           // 0..15 (16 lanes x 8 BF16 = 128 = 256 B coalesced!)
    const int row = wave * 4 + r_in_w;    // 0..31
    vec4_uint v{0u, 0u, 0u, 0u};
    if (row < valid_rows) {
        __builtin_memcpy(
            &v, k_chunk_ptr + static_cast<std::int64_t>(row) * k_stride_elems + blk8 * 8, 16u);
    }
    if constexpr (FuseL2Norm) {
        v = detail::l2norm_bf16x8_row16(v, l2norm_eps);
    } else {
        (void)l2norm_eps;
    }
    __builtin_memcpy(&k_lds[row >> 4][swiz128_elem_blk8(row & 15, blk8)], &v, 16u);
}

// Coalesced [32, 64] Q_half load into 0%-conflict q_half[2][1024] (128B cache-line loads) + fused Q L2Norm!
template <int Half, bool FuseL2Norm>
__device__ __forceinline__ void load_q_half_to_lds_8w(
    std::uint16_t (&q_half)[2][1024],
    float (&q_ss)[32],
    const std::uint16_t* q_chunk_ptr,
    int q_stride_elems,
    int valid_rows,
    float l2norm_eps,
    int wave,
    int lane) {
    const int r_in_w = lane >> 4;         // 0..3
    const int c4 = lane & 15;             // 0..15 (16 lanes x 4 BF16 = 64 = 128 B coalesced!)
    const int row = wave * 4 + r_in_w;    // 0..31
    vec4_bf16 v{0u, 0u, 0u, 0u};
    if (row < valid_rows) {
        __builtin_memcpy(
            &v, q_chunk_ptr + static_cast<std::int64_t>(row) * q_stride_elems + Half * 64 + c4 * 4, 8u);
    }
    if constexpr (FuseL2Norm) {
        const vec4_fp32 vf = detail::unpack_bf16x4_f32(v);
        float ss = vf[0] * vf[0] + vf[1] * vf[1] + vf[2] * vf[2] + vf[3] * vf[3];
        ss = prim::warp_sum_16(ss);
        if (c4 == 0) {
            if constexpr (Half == 0) {
                q_ss[row] = ss;
            } else {
                q_ss[row] = prim::fast_rsqrtf(q_ss[row] + ss + l2norm_eps);
            }
        }
    } else {
        (void)q_ss; (void)l2norm_eps;
    }
    __builtin_memcpy(&q_half[row >> 4][q64_blk4(row & 15, c4) * 4u], &v, 8u);
}

template <int Half>
__device__ __forceinline__ void stage_h_half_8w(
    std::uint16_t (&h_half)[4][kSwiz128TileElems],
    const vec4_fp32 (&h_reg)[8],
    int wave,
    int r,
    int g) {
    const int w_lo = Half * 4;
    if (wave < w_lo || wave >= w_lo + 4) return;
    const int kt = wave - w_lo;  // 0..3
#if defined(__gfx938__)
#pragma unroll
    for (int vs = 0; vs < 8; ++vs) {
        const vec4_bf16 b = detail::pack_f32x4_bf16_rne(h_reg[vs]);
        __builtin_memcpy(&h_half[kt][swiz128_blk4(r, vs * 4 + g) * 4u], &b, 8u);
    }
#else
#pragma unroll
    for (int vt = 0; vt < 4; ++vt) {
        vec4_bf16 b0, b1;
        detail::jump_2x_f32x4_to_contig_bf16x4(h_reg[vt * 2], h_reg[vt * 2 + 1], r, g, b0, b1);
        __builtin_memcpy(&h_half[kt][swiz128_blk4(r, vt * 8 + g) * 4u], &b0, 8u);
        __builtin_memcpy(&h_half[kt][swiz128_blk4(r, vt * 8 + 4 + g) * 4u], &b1, 8u);
    }
#endif
}

// Explicit global address_space(1) load/store for 8-wave BV=128 H_reg[8] (0 generic flat_* ops!).
template <bool AllowBf16 = true>
__device__ __forceinline__ void load_state_to_hreg_8w(
    vec4_fp32 (&h_reg)[8],
    const void* base_ptr,
    std::int64_t elem_off,
    bool is_bf16,
    int state_v_first,
    int wave,
    int r,
    int g) {
    if (base_ptr == nullptr || elem_off < 0LL) {
#pragma unroll
        for (int vs = 0; vs < 8; ++vs) {
            h_reg[vs] = vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
        }
        return;
    }
    const auto* f32_p = detail::as_global_const<float>(base_ptr) + elem_off;
    const auto* bf16_p = detail::as_global_const<std::uint16_t>(base_ptr) + elem_off;
    const int k = wave * 16 + r;
#pragma unroll
    for (int vs = 0; vs < 8; ++vs) {
        const int v0 = vs * 16;
        vec4_fp32 vals{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v = v0 + detail::hreg_col_in_tile(g, j);
            const int idx = state_v_first ? (v * 128 + k) : (k * 128 + v);
            if constexpr (AllowBf16) {
                vals[j] = is_bf16 ? prim::bf16_to_f32(bf16_p[idx]) : f32_p[idx];
            } else {
                (void)bf16_p; (void)is_bf16;
                vals[j] = f32_p[idx];
            }
        }
        h_reg[vs] = vals;
        if ((vs & 1) == 1) prim::sched_barrier();
    }
}

template <bool AllowBf16 = true>
__device__ __forceinline__ void store_hreg_to_state_8w(
    const vec4_fp32 (&h_reg)[8],
    void* base_ptr,
    std::int64_t elem_off,
    bool is_bf16,
    int state_v_first,
    int wave,
    int r,
    int g) {
    if (base_ptr == nullptr || elem_off < 0LL) return;
    auto* f32_p = detail::as_global_mut<float>(base_ptr) + elem_off;
    auto* bf16_p = detail::as_global_mut<std::uint16_t>(base_ptr) + elem_off;
    const int k = wave * 16 + r;
#pragma unroll
    for (int vs = 0; vs < 8; ++vs) {
        const int v0 = vs * 16;
        const vec4_fp32 vals = h_reg[vs];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v = v0 + detail::hreg_col_in_tile(g, j);
            const int idx = state_v_first ? (v * 128 + k) : (k * 128 + v);
            if constexpr (AllowBf16) {
                if (is_bf16) bf16_p[idx] = detail::bf16_rne_branchless(vals[j]);
                else f32_p[idx] = vals[j];
            } else {
                (void)bf16_p; (void)is_bf16;
                f32_p[idx] = vals[j];
            }
        }
        if ((vs & 1) == 1) prim::sched_barrier();
    }
}

// Load initial state tile [128, BV] into H_reg[2][4] using explicit address_space(1) (0 flat_* ops!).
__device__ __forceinline__ void load_state_to_hreg(
    vec4_fp32 (&h_reg)[2][kVSubTiles],
    const void* base_ptr,
    std::int64_t elem_off,
    bool is_bf16,
    int state_v_first,
    int v_base,
    int wave,
    int r,
    int g) {
    if (base_ptr == nullptr || elem_off < 0LL) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int vs = 0; vs < kVSubTiles; ++vs) {
                h_reg[ks][vs] = vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
            }
        }
        return;
    }
    const auto* f32_ptr = detail::as_global_const<float>(base_ptr) + elem_off;
    const auto* bf16_ptr = detail::as_global_const<std::uint16_t>(base_ptr) + elem_off;
#pragma unroll 1
    for (int ks = 0; ks < 2; ++ks) {
        const int k = wave * 32 + ks * 16 + r;
#pragma unroll
        for (int vs = 0; vs < kVSubTiles; ++vs) {
            const int v0 = v_base + vs * 16;
            vec4_fp32 vals{};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = v0 + detail::hreg_col_in_tile(g, j);
                const int idx = state_v_first ? (v * 128 + k) : (k * 128 + v);
                vals[j] = is_bf16 ? prim::bf16_to_f32(bf16_ptr[idx]) : f32_ptr[idx];
            }
            if (ks == 0) h_reg[0][vs] = vals;
            else h_reg[1][vs] = vals;
        }
    }
}

// Store H_reg[2][4] to state tile [128, BV] using explicit address_space(1) (0 flat_* ops!).
__device__ __forceinline__ void store_hreg_to_state(
    const vec4_fp32 (&h_reg)[2][kVSubTiles],
    void* base_ptr,
    std::int64_t elem_off,
    bool is_bf16,
    int state_v_first,
    int v_base,
    int wave,
    int r,
    int g) {
    if (base_ptr == nullptr || elem_off < 0LL) return;
    auto* f32_ptr = detail::as_global_mut<float>(base_ptr) + elem_off;
    auto* bf16_ptr = detail::as_global_mut<std::uint16_t>(base_ptr) + elem_off;
#pragma unroll 1
    for (int ks = 0; ks < 2; ++ks) {
        const int k = wave * 32 + ks * 16 + r;
#pragma unroll
        for (int vs = 0; vs < kVSubTiles; ++vs) {
            const int v0 = v_base + vs * 16;
            const vec4_fp32 vals = (ks == 0) ? h_reg[0][vs] : h_reg[1][vs];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = v0 + detail::hreg_col_in_tile(g, j);
                const int idx = state_v_first ? (v * 128 + k) : (k * 128 + v);
                if (is_bf16) {
                    bf16_ptr[idx] = detail::bf16_rne_branchless(vals[j]);
                } else {
                    f32_ptr[idx] = vals[j];
                }
            }
        }
    }
}

// Stage FULL 128x64 BF16 H_reg across ALL 4 waves in parallel into XOR-swizzled h_full[8][1024].
__device__ __forceinline__ void stage_h_full(
    std::uint16_t (&h_full)[8][1024],
    const vec4_fp32 (&h_reg)[2][kVSubTiles],
    int wave,
    int r,
    int g) {
    const unsigned o0 = swiz64_blk4(r, g) * 4u;
    const unsigned o1 = swiz64_blk4(r, 4 + g) * 4u;
    const unsigned o2 = swiz64_blk4(r, 8 + g) * 4u;
    const unsigned o3 = swiz64_blk4(r, 12 + g) * 4u;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int kt = wave * 2 + ks;  // 0..7
        vec4_bf16 b0, b1, b2, b3;
        detail::jump_2x_f32x4_to_contig_bf16x4(h_reg[ks][0], h_reg[ks][1], r, g, b0, b1);
        detail::jump_2x_f32x4_to_contig_bf16x4(h_reg[ks][2], h_reg[ks][3], r, g, b2, b3);
        __builtin_memcpy(&h_full[kt][o0], &b0, 8u);
        __builtin_memcpy(&h_full[kt][o1], &b1, 8u);
        __builtin_memcpy(&h_full[kt][o2], &b2, 8u);
        __builtin_memcpy(&h_full[kt][o3], &b3, 8u);
    }
}

// Cooperatively export FULL 128x64 BF16 H from XOR-swizzled LDS to global out_h_chunk (256 threads).
__device__ __forceinline__ void export_h_full_from_lds(
    const std::uint16_t (&h_full)[8][1024],
    std::uint16_t* out_h_chunk_ptr,
    int state_v_first,
    int v_base,
    int tid) {
    if (state_v_first == 0) {
        const int k_base = tid >> 2;         // 0..63
        const int blk8_base = (tid & 3) * 2; // 0, 2, 4, 6
        const int v_blk = blk8_base * 8;     // 0, 16, 32, 48
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            const int k_loc = h * 64 + k_base;
            const int r16 = k_loc & 15;
            const std::uint16_t* tile = h_full[k_loc >> 4];
            std::uint16_t* dst = out_h_chunk_ptr + k_loc * 128 + v_base + v_blk;
            vec4_uint d0{}, d1{};
            __builtin_memcpy(&d0, tile + swiz64_blk8(r16, blk8_base) * 8u, 16u);
            __builtin_memcpy(&d1, tile + swiz64_blk8(r16, blk8_base + 1) * 8u, 16u);
            __builtin_memcpy(dst, &d0, 16u);
            __builtin_memcpy(dst + 8, &d1, 16u);
        }
    } else {
        const int v_loc = tid >> 2;          // 0..63
        const int blk8 = v_loc >> 3;         // 0..7
        const int off8 = v_loc & 7;          // 0..7
        const int kt_base = tid & 3;         // 0..3
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            const int kt = h * 4 + kt_base;
            const std::uint16_t* tile = h_full[kt];
            std::uint16_t* dst = out_h_chunk_ptr + (v_base + v_loc) * 128 + kt * 16;
#pragma unroll 1
            for (int kk = 0; kk < 16; ++kk) {
                dst[kk] = tile[swiz64_blk8(kk, blk8) * 8u + off8];
            }
        }
    }
}

// Update H_reg = gamma_last * H_reg + K^T @ Vn using pipelined XOR-swizzled ds_read_m32x16_bf16.
__device__ __forceinline__ void update_hreg_kt_vn(
    vec4_fp32 (&h_reg)[2][kVSubTiles],
    const std::uint16_t (&k_lds)[2][kSwiz128TileElems],
    const std::uint16_t (&vn_lds)[2][1024],
    float gamma_last,
    int wave,
    int lane) {
    const Bf16x8 kt0 = read_m32x16_swiz128(k_lds[0], wave, lane);
    const Bf16x8 vn0_0 = read_m32x16_swiz64(vn_lds[0], 0, lane);
    const Bf16x8 vn1_0 = read_m32x16_swiz64(vn_lds[0], 1, lane);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
        for (int vs = 0; vs < kVSubTiles; ++vs) {
            h_reg[ks][vs] = vec4_fp32{
                h_reg[ks][vs][0] * gamma_last,
                h_reg[ks][vs][1] * gamma_last,
                h_reg[ks][vs][2] * gamma_last,
                h_reg[ks][vs][3] * gamma_last};
        }
    }
    const Bf16x8 kt1 = read_m32x16_swiz128(k_lds[1], wave, lane);
    const Bf16x8 vn0_1 = read_m32x16_swiz64(vn_lds[1], 0, lane);
    const Bf16x8 vn1_1 = read_m32x16_swiz64(vn_lds[1], 1, lane);
    prim::wait_lgkmcnt<3>();
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        h_reg[ks][0] = detail::prefill_mmac_bf16(kt0.b16x4[ks], vn0_0.b16x4[0], h_reg[ks][0]);
        h_reg[ks][1] = detail::prefill_mmac_bf16(kt0.b16x4[ks], vn0_0.b16x4[1], h_reg[ks][1]);
        h_reg[ks][2] = detail::prefill_mmac_bf16(kt0.b16x4[ks], vn1_0.b16x4[0], h_reg[ks][2]);
        h_reg[ks][3] = detail::prefill_mmac_bf16(kt0.b16x4[ks], vn1_0.b16x4[1], h_reg[ks][3]);
    }
    prim::wait_lgkmcnt<0>();
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        h_reg[ks][0] = detail::prefill_mmac_bf16(kt1.b16x4[ks], vn0_1.b16x4[0], h_reg[ks][0]);
        h_reg[ks][1] = detail::prefill_mmac_bf16(kt1.b16x4[ks], vn0_1.b16x4[1], h_reg[ks][1]);
        h_reg[ks][2] = detail::prefill_mmac_bf16(kt1.b16x4[ks], vn1_1.b16x4[0], h_reg[ks][2]);
        h_reg[ks][3] = detail::prefill_mmac_bf16(kt1.b16x4[ks], vn1_1.b16x4[1], h_reg[ks][3]);
    }
}

// Zero-instruction barrier preventing LLVM LICM from hoisting 30+ LDS address VGPRs out of loops.
__device__ __forceinline__ int no_licm_i32(int x) {
#if defined(__gfx936__) || defined(__gfx938__)
    asm("" : "+v"(x));
#endif
    return x;
}

// ============================================================================
// Kernel 1: Auto-CP Segment Seeding (BV=128, 8-wave/512 thr, 26.7 KiB LDS, 2 CTAs/CU = 16w/CU)
// Zero V-split duplication of K/ctrl/A/exp2; waves 0..2 compute shared F hidden behind H_half1!
// ============================================================================
__device__ __forceinline__ void copy_state_tile_to_seed_8w(
    float* seg_h0_base,
    const void* raw_init_base,
    std::int64_t init_elem_off,
    bool init_bf16,
    int dst_seg,
    int hv,
    int nvh,
    int tid) {
    auto* dst = detail::as_global_mut<float>(seg_h0_base) +
        (static_cast<std::int64_t>(dst_seg) * static_cast<std::int64_t>(nvh) +
         static_cast<std::int64_t>(hv)) * 16384LL;
    const bool has_src = (raw_init_base != nullptr && init_elem_off >= 0LL);
    const auto* f32_src = has_src ? (detail::as_global_const<float>(raw_init_base) + init_elem_off) : nullptr;
    const auto* bf16_src = has_src ? (detail::as_global_const<std::uint16_t>(raw_init_base) + init_elem_off) : nullptr;
#pragma unroll 1
    for (int elem = tid; elem < 16384; elem += 512) {
        float val = 0.0F;
        if (has_src) {
            val = init_bf16 ? prim::bf16_to_f32(bf16_src[elem]) : f32_src[elem];
        }
        dst[elem] = val;
    }
}

template <bool FuseL2Norm>
__global__ __launch_bounds__(512, 2)
void fwd_cp_seed_gfx938_kernel(FwdCpSeedArgs in_args) {
#pragma clang fp contract(off)
#if defined(__gfx936__) || defined(__gfx938__)
    __shared__ SeedLds128 lds;
    const int tid = static_cast<int>(threadIdx.x);
    const FwdCpSeedArgs& args = in_args;

    const int wave = prim::readfirstlane(tid >> 6);  // 0..7
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;
    const int wr = wave >> 2;  // 0..1
    const int wc = wave & 3;   // 0..3

    const int nqh = prim::readfirstlane(args.num_query_heads);
    const int nvh = prim::readfirstlane(args.num_value_heads);
    const int nseq = prim::readfirstlane(args.num_sequences);
    const int active_total = prim::readfirstlane(args.cp.num_segments - nseq);

    const int hv = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int a_rank = prim::readfirstlane(static_cast<int>(blockIdx.y));
    if (hv >= nvh || a_rank >= active_total || nseq <= 0) return;

    const std::int64_t* raw_to_seg_ptr = lds_read_uniform_ptr(args.cp.raw_to_seg);
    int lo = 0;
    int hi = nseq - 1;
    while (lo < hi) {
        const int mid = lo + ((hi - lo + 1) >> 1);
        if (raw_to_seg_ptr[mid] - mid <= a_rank) lo = mid;
        else hi = mid - 1;
    }
    const int seq = prim::readfirstlane(lo);
    const int first_seg = prim::readfirstlane(static_cast<int>(raw_to_seg_ptr[seq]));
    const int last_seg = prim::readfirstlane(static_cast<int>(raw_to_seg_ptr[seq + 1]) - 1);
    const int my_k = prim::readfirstlane(a_rank - (first_seg - seq));
    const int num_out = prim::readfirstlane(last_seg - first_seg);
    const int hq = prim::readfirstlane(hv / (nvh / nqh));
    const bool init_bf16 = (args.paged.state_flags & kFwdStateFlagInitBf16) != 0;

    const std::int64_t raw_h0_off = detail::readfirstlane_i64(
        detail::resolve_state_elem_offset(
            args.initial_state_ptr, seq, hv, nvh, args.paged, kFwdStateFlagPagedInit));
    const bool has_raw_h0 = (args.initial_state_ptr != nullptr && raw_h0_off >= 0LL);
    if (tid == 0) {
        lds.saved_i64[0] = raw_h0_off;
    }

    if (my_k == 0) {
        const int u_beg = (nseq > 1 && a_rank == 0) ? 0 : seq;
        const int u_end = (nseq > 1 && a_rank == 0) ? nseq : (seq + 1);
#pragma unroll 1
        for (int u = u_beg; u < u_end; ++u) {
            const int seg0 = static_cast<int>(raw_to_seg_ptr[u]);
            const int seg1 = static_cast<int>(raw_to_seg_ptr[u + 1]);
            if (u == seq || (seg1 - seg0 == 1)) {
                const std::int64_t u_off = (u == seq)
                    ? raw_h0_off
                    : detail::resolve_state_elem_offset(
                          args.initial_state_ptr, u, hv, nvh, args.paged, kFwdStateFlagPagedInit);
                copy_state_tile_to_seed_8w(
                    args.cp.segment_h0, args.initial_state_ptr, u_off, init_bf16,
                    seg0, hv, nvh, tid);
            }
        }
    }

    float h0_slice_max = 0.0F;
    if (has_raw_h0) {
        float tmax = 0.0F;
        bool tbad = false;
        const auto* f32_src = detail::as_global_const<float>(args.initial_state_ptr) + raw_h0_off;
        const auto* bf16_src = detail::as_global_const<std::uint16_t>(args.initial_state_ptr) + raw_h0_off;
#pragma unroll 1
        for (int elem = tid; elem < 16384; elem += 512) {
            const float val = init_bf16 ? prim::bf16_to_f32(bf16_src[elem]) : f32_src[elem];
            const float ax = fabsf(val);
            if (!(ax < 3.4e38F)) tbad = true;
            tmax = fmaxf(tmax, ax);
        }
        const float wmax = prim::warp_max_64(tbad ? __int_as_float(0x7F800000) : tmax);
        if (lane == 0) lds.wave_max[wave] = wmax;
        prim::wait_lgkmcnt<0, true>();
        float sm = 0.0F;
        bool any_bad = false;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float wm = lds.wave_max[w];
            if (!(wm < 3.4e38F)) any_bad = true;
            sm = fmaxf(sm, wm);
        }
        h0_slice_max = any_bad ? __int_as_float(0x7F800000) : sm;
        prim::s_barrier();
    }

    const std::int64_t left = detail::readfirstlane_i64(args.cp.raw_cu_seqlens[seq]);
    const std::int64_t right = detail::readfirstlane_i64(args.cp.raw_cu_seqlens[seq + 1]);
    const std::int64_t first_c = detail::readfirstlane_i64(args.cp.raw_chunk_offsets[seq]);

    // Parallel 64-lane backward scan + 512-thread [0, found_start) reduction.
    const bool need_full = has_raw_h0;
    int plan_exit = 0;
    int plan_start = 0;
    int plan_target = 0;
    int plan_use_h0 = 1;
    int chain_len = 0;

#pragma unroll 1
    for (int k = my_k; k < num_out; ++k) {
        const int prev_c = (k == 0) ? 0
            : prim::readfirstlane(static_cast<int>(args.cp.seg_chunk_offsets[first_seg + k] - first_c));
        const int cur_t = prim::readfirstlane(
            static_cast<int>(args.cp.seg_chunk_offsets[first_seg + 1 + k] - first_c));
        int cand = prev_c;
        int kindep = 0;
        if (cur_t > prev_c) {
            if (wave == 0) {
                float running = 0.0F;
                int found_start = -1;
                int force_exact = 0;
#pragma unroll 1
                for (int blk_end = cur_t; blk_end > prev_c + 1; blk_end -= 64) {
                    const int c = blk_end - 1 - lane;
                    const bool active = (c > prev_c);
                    float gc = 0.0F;
                    bool bad = false;
                    if (active) {
                        const std::int64_t raw_c = left + static_cast<std::int64_t>(c) * 32LL;
                        const int vc = static_cast<int>((right - raw_c < 32LL) ? (right - raw_c) : 32LL);
                        gc = args.g_ptr[(raw_c + vc - 1) * static_cast<std::int64_t>(nvh) + hv];
                        bad = !(gc <= 0.0F) || !isfinite(gc);
                    }
                    const std::uint64_t bad_mask = __ballot(bad);
                    const float pref = running + detail::scan_prefix_64(active && !bad ? gc : 0.0F, lane);
                    const std::uint64_t hit_mask = __ballot(active && (pref * detail::kLog2E <= -27.5F));
                    if (bad_mask != 0ULL &&
                        (hit_mask == 0ULL || __ffsll(static_cast<long long>(bad_mask)) <=
                                                 __ffsll(static_cast<long long>(hit_mask)))) {
                        force_exact = 1;
                        break;
                    }
                    if (hit_mask != 0ULL) {
                        const int fl = __ffsll(static_cast<long long>(hit_mask)) - 1;
                        found_start = blk_end - 1 - fl;
                        running = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pref), fl));
                        break;
                    }
                    running = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pref), 63));
                }
                if (lane == 0) {
                    lds.plan_ctrl[0] = found_start;
                    lds.plan_ctrl[1] = force_exact;
                    lds.wave_max[0] = running;
                }
            }
            prim::wait_lgkmcnt<0, true>();
            const int found_start = prim::readfirstlane(lds.plan_ctrl[0]);
            int force_exact = prim::readfirstlane(lds.plan_ctrl[1]);
            float running = __int_as_float(prim::readfirstlane(__float_as_int(lds.wave_max[0])));
            prim::s_barrier();

            if (force_exact == 0 && found_start > prev_c && need_full) {
                float lsum = 0.0F;
                bool lbad = false;
#pragma unroll 1
                for (int c = tid; c < found_start; c += 512) {
                    const std::int64_t raw_c = left + static_cast<std::int64_t>(c) * 32LL;
                    const int vc = static_cast<int>((right - raw_c < 32LL) ? (right - raw_c) : 32LL);
                    const float gc = args.g_ptr[(raw_c + vc - 1) * static_cast<std::int64_t>(nvh) + hv];
                    if (!(gc <= 0.0F) || !isfinite(gc)) {
                        lbad = true;
                    } else {
                        lsum += gc;
                    }
                }
                const float wsum = prim::warp_sum_64(lsum);
                const bool wbad = (__ballot(lbad) != 0ULL);
                if (lane == 0) {
                    lds.wave_max[wave] = wbad ? __int_as_float(0x7F800000) : wsum;
                }
                prim::wait_lgkmcnt<0, true>();
                float tot = 0.0F;
                bool any_bad = false;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const float ws = lds.wave_max[w];
                    if (!isfinite(ws)) any_bad = true;
                    else tot += ws;
                }
                if (any_bad) force_exact = 1;
                else running += tot;
                prim::s_barrier();
            }

            if (force_exact == 0 && found_start > prev_c) {
                cand = found_start;
                const bool ok = !need_full ||
                    ((h0_slice_max < 3.4e38F) &&
                     (h0_slice_max == 0.0F ||
                      (running * detail::kLog2E + prim::fast_log2f(h0_slice_max) <= -27.5F)));
                kindep = ok ? 1 : 0;
            }
        }
        if (k == my_k) {
            if (my_k > 0 && kindep == 0) {
                plan_exit = 1;
                break;
            }
            plan_target = cur_t;
            plan_start = (kindep != 0) ? cand : 0;
            plan_use_h0 = (kindep != 0) ? 0 : 1;
        } else if (kindep != 0) {
            break;
        }
        if (chain_len < 64 && tid == 0) {
            lds.chain_targets[chain_len] = cur_t;
        }
        ++chain_len;
    }
    if (tid == 0) {
        lds.seed_meta[0] = first_seg;
        lds.seed_meta[1] = my_k;
        lds.seed_meta[2] = prim::readfirstlane(args.state_v_first);
        lds.seed_meta[3] = prim::readfirstlane(args.k_stride_elems);
        lds.seed_meta[4] = prim::readfirstlane(args.v_stride_elems);
        lds.seed_meta[5] = hq;
        lds.seed_meta[6] = chain_len;
        lds.seed_meta[7] = static_cast<int>(first_c);
    }
    prim::wait_lgkmcnt<0, true>();
    if (plan_exit != 0) return;

    int seg_start = prim::readfirstlane(plan_start);
    const int seg_target = prim::readfirstlane(plan_target);
    const bool use_raw_h0 = (prim::readfirstlane(plan_use_h0) != 0);

    vec4_fp32 h_reg[8];
    {
        const std::int64_t h0_off_reloaded = detail::readfirstlane_i64(lds.saved_i64[0]);
        load_state_to_hreg_8w<true>(
            h_reg, use_raw_h0 ? args.initial_state_ptr : nullptr,
            use_raw_h0 ? h0_off_reloaded : -1LL, init_bf16,
            prim::readfirstlane(lds.seed_meta[2]), wave, r, g);
    }

    const std::int64_t seq_rem_total = right - left;
    const int chain_cnt = prim::readfirstlane(lds.seed_meta[6]);

#pragma unroll 1
    for (int chain_j = 0; chain_j < chain_cnt; ++chain_j) {
        const int target_c = (chain_j == 0)
            ? seg_target
            : ((chain_j < 64)
                   ? prim::readfirstlane(lds.chain_targets[chain_j])
                   : prim::readfirstlane(static_cast<int>(
                         lds_read_uniform_ptr(args.cp.seg_chunk_offsets)[
                             prim::readfirstlane(lds.seed_meta[0]) + 1 +
                             prim::readfirstlane(lds.seed_meta[1]) + chain_j] -
                         first_c)));

#pragma unroll 1
        for (int lc = seg_start; lc < target_c; ++lc) {
            const int l_loc = no_licm_i32(lane);
            const int r_loc = l_loc & 15;
            const int g_loc = l_loc >> 4;
            const std::int64_t tok0 = left + static_cast<std::int64_t>(lc) * 32LL;
            const std::int64_t rem = seq_rem_total - static_cast<std::int64_t>(lc) * 32LL;
            const int valid_rows = (rem < 32LL) ? static_cast<int>(rem) : 32;

            const int row = wr * 16 + r_loc;
            const bool row_valid = (row < valid_rows);
            const int k_stride = prim::readfirstlane(lds.seed_meta[3]);
            const int hq_loc = prim::readfirstlane(lds.seed_meta[5]);

            // Step 1: Load K_lds (8w, 1 op/wave), Ctrl (wave 4), stage H_half0 (waves 0..3).
            const std::uint16_t* k_chunk =
                args.k_ptr + tok0 * static_cast<std::int64_t>(k_stride) +
                static_cast<std::int64_t>(hq_loc) * 128LL;
            load_k_chunk_to_lds_8w<FuseL2Norm>(
                lds.k_lds, k_chunk, k_stride, valid_rows, args.l2norm_eps, wave, l_loc);
            if (wave == 4) {
                load_ctrl_to_lds(
                    lds.ctrl,
                    args.g_ptr + tok0 * static_cast<std::int64_t>(nvh) + hv,
                    args.beta_ptr + tok0 * static_cast<std::int64_t>(nvh) + hv,
                    nvh, valid_rows, l_loc);
            }
            stage_h_half_8w<0>(lds.work.h_half, h_reg, wave, r_loc, g_loc);
            prim::wait_vmcnt<0>();
            prim::wait_lgkmcnt<0, true>();

            // Step 2: Phase 1a (k = 0..63): U = K @ H_half0.
            vec4_fp32 u0{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 u1{0.0F, 0.0F, 0.0F, 0.0F};
            {
                vec4_bf16 k_cur{};
                __builtin_memcpy(&k_cur, &lds.k_lds[wr][swiz128_blk4(r_loc, g_loc) * 4u], 8u);
                Bf16x8 h_cur = read_m32x16_swiz128(lds.work.h_half[0], wc, l_loc);
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    vec4_bf16 k_nxt{};
                    Bf16x8 h_nxt{};
                    if (kt + 1 < 4) {
                        __builtin_memcpy(
                            &k_nxt, &lds.k_lds[wr][swiz128_blk4(r_loc, (kt + 1) * 4 + g_loc) * 4u], 8u);
                        h_nxt = read_m32x16_swiz128(lds.work.h_half[kt + 1], wc, l_loc);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    u0 = detail::prefill_mmac_bf16(k_cur, h_cur.b16x4[0], u0);
                    u1 = detail::prefill_mmac_bf16(k_cur, h_cur.b16x4[1], u1);
                    k_cur = k_nxt;
                    h_cur = h_nxt;
                }
            }
            prim::s_barrier();

            // Step 3: Prefetch V; waves 4..7 stage H_half1 WHILE waves 0..2 compute F!
            vec4_bf16 v0_b{0u, 0u, 0u, 0u};
            vec4_bf16 v1_b{0u, 0u, 0u, 0u};
            if (row_valid) {
                const int v_stride = prim::readfirstlane(lds.seed_meta[4]);
                const std::uint16_t* v_row =
                    args.v_ptr + (tok0 + row) * static_cast<std::int64_t>(v_stride) +
                    static_cast<std::int64_t>(hv) * 128LL + wc * 32;
                __builtin_memcpy(&v0_b, v_row + g_loc * 4, 8u);
                __builtin_memcpy(&v1_b, v_row + 16 + g_loc * 4, 8u);
            }
            if (wave >= 4) {
                stage_h_half_8w<1>(lds.work.h_half, h_reg, wave, r_loc, g_loc);
            } else if (wave < 3) {
                const int row_f = ((wave == 0) ? 0 : 16) + r_loc;
                const int col_base = (wave == 2) ? 16 : 0;
                vec4_bf16 fb{0u, 0u, 0u, 0u};
                if (row_f < valid_rows) {
                    const std::uint16_t* a_row =
                        args.a_ptr +
                        ((tok0 + row_f) * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv)) * 32LL;
                    vec4_bf16 ab{};
                    __builtin_memcpy(&ab, a_row + col_base + g_loc * 4, 8u);
                    const float g_rf = lds.ctrl.g_l2[row_f];
                    vec4_fp32 g_c{}, b_c{};
                    __builtin_memcpy(&g_c, &lds.ctrl.g_l2[col_base + g_loc * 4], 16u);
                    __builtin_memcpy(&b_c, &lds.ctrl.beta[col_base + g_loc * 4], 16u);
                    const vec4_fp32 af = detail::unpack_bf16x4_f32(ab);
                    vec4_fp32 ff{};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = col_base + g_loc * 4 + j;
                        const float e = (row_f >= col) ? detail::hw_exp2_f32(g_rf - g_c[j]) : 0.0F;
                        ff[j] = af[j] * e * b_c[j];
                    }
                    fb = detail::pack_f32x4_bf16_rne(ff);
                }
                __builtin_memcpy(&lds.f_lds[wave][fz_blk4(r_loc, g_loc) * 4u], &fb, 8u);
            }
            prim::wait_lgkmcnt<0, true>();

            // Step 4: Phase 1b (k = 64..127), then compute W -> w_vn_lds.
            {
                vec4_bf16 k_cur{};
                __builtin_memcpy(&k_cur, &lds.k_lds[wr][swiz128_blk4(r_loc, 16 + g_loc) * 4u], 8u);
                Bf16x8 h_cur = read_m32x16_swiz128(lds.work.h_half[0], wc, l_loc);
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    vec4_bf16 k_nxt{};
                    Bf16x8 h_nxt{};
                    if (kt + 1 < 4) {
                        __builtin_memcpy(
                            &k_nxt, &lds.k_lds[wr][swiz128_blk4(r_loc, 16 + (kt + 1) * 4 + g_loc) * 4u], 8u);
                        h_nxt = read_m32x16_swiz128(lds.work.h_half[kt + 1], wc, l_loc);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    u0 = detail::prefill_mmac_bf16(k_cur, h_cur.b16x4[0], u0);
                    u1 = detail::prefill_mmac_bf16(k_cur, h_cur.b16x4[1], u1);
                    k_cur = k_nxt;
                    h_cur = h_nxt;
                }
            }

            const vec4_fp32 u0_c = detail::jump_to_contig_f32x4(u0, r_loc, g_loc);
            const vec4_fp32 u1_c = detail::jump_to_contig_f32x4(u1, r_loc, g_loc);
            const float gam_r = lds.ctrl.gamma[row];
            const vec4_fp32 v0_f = detail::unpack_bf16x4_f32(v0_b);
            const vec4_fp32 v1_f = detail::unpack_bf16x4_f32(v1_b);
            vec4_bf16 w0_b{0u, 0u, 0u, 0u};
            vec4_bf16 w1_b{0u, 0u, 0u, 0u};
            if (row_valid) {
                w0_b = detail::pack_f32x4_bf16_rne(vec4_fp32{
                    v0_f[0] - gam_r * u0_c[0], v0_f[1] - gam_r * u0_c[1],
                    v0_f[2] - gam_r * u0_c[2], v0_f[3] - gam_r * u0_c[3]});
                w1_b = detail::pack_f32x4_bf16_rne(vec4_fp32{
                    v1_f[0] - gam_r * u1_c[0], v1_f[1] - gam_r * u1_c[1],
                    v1_f[2] - gam_r * u1_c[2], v1_f[3] - gam_r * u1_c[3]});
            }
            const unsigned yw_o0 = swiz128_blk4(r_loc, wc * 8 + g_loc) * 4u;
            const unsigned yw_o1 = swiz128_blk4(r_loc, wc * 8 + 4 + g_loc) * 4u;
            prim::s_barrier();
            __builtin_memcpy(&lds.work.w_vn_lds[wr][yw_o0], &w0_b, 8u);
            __builtin_memcpy(&lds.work.w_vn_lds[wr][yw_o1], &w1_b, 8u);
            prim::wait_lgkmcnt<0, true>();

            // Step 5: Y = F @ W -> Vn = delta * Y -> w_vn_lds.
            vec4_bf16 f0_b{};
            __builtin_memcpy(&f0_b, &lds.f_lds[wr][fz_blk4(r_loc, g_loc) * 4u], 8u);
            const Bf16x8 wt0 = read_m32x16_swiz128(lds.work.w_vn_lds[0], wc, l_loc);
            vec4_bf16 f1_b{};
            Bf16x8 wt1{};
            if (wr == 1) {
                __builtin_memcpy(&f1_b, &lds.f_lds[2][fz_blk4(r_loc, g_loc) * 4u], 8u);
                wt1 = read_m32x16_swiz128(lds.work.w_vn_lds[1], wc, l_loc);
            }
            prim::wait_lgkmcnt<0>();
            vec4_fp32 y0 = detail::prefill_mmac_bf16(f0_b, wt0.b16x4[0], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
            vec4_fp32 y1 = detail::prefill_mmac_bf16(f0_b, wt0.b16x4[1], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
            if (wr == 1) {
                y0 = detail::prefill_mmac_bf16(f1_b, wt1.b16x4[0], y0);
                y1 = detail::prefill_mmac_bf16(f1_b, wt1.b16x4[1], y1);
            }
            const float del_r = lds.ctrl.delta[row];
            vec4_bf16 vn0_b, vn1_b;
            detail::jump_2x_f32x4_to_contig_bf16x4(
                vec4_fp32{y0[0] * del_r, y0[1] * del_r, y0[2] * del_r, y0[3] * del_r},
                vec4_fp32{y1[0] * del_r, y1[1] * del_r, y1[2] * del_r, y1[3] * del_r},
                r_loc, g_loc, vn0_b, vn1_b);
            prim::s_barrier();
            __builtin_memcpy(&lds.work.w_vn_lds[wr][yw_o0], &vn0_b, 8u);
            __builtin_memcpy(&lds.work.w_vn_lds[wr][yw_o1], &vn1_b, 8u);
            prim::wait_lgkmcnt<0, true>();

            // Step 6: H = gamma_last * H + K^T @ Vn (16 MMACs/wave, pipelined t=0/1).
            const float gamma_last = lds.ctrl.gamma[valid_rows - 1];
            const int kb_h = wave >> 1;
            const int ks_h = wave & 1;
            const Bf16x8 kt0 = read_m32x16_swiz128(lds.k_lds[0], kb_h, l_loc);
            const Bf16x8 vn0_0 = read_m32x16_swiz128(lds.work.w_vn_lds[0], 0, l_loc);
            const Bf16x8 vn1_0 = read_m32x16_swiz128(lds.work.w_vn_lds[0], 1, l_loc);
            const Bf16x8 vn2_0 = read_m32x16_swiz128(lds.work.w_vn_lds[0], 2, l_loc);
            const Bf16x8 vn3_0 = read_m32x16_swiz128(lds.work.w_vn_lds[0], 3, l_loc);
#pragma unroll
            for (int vs = 0; vs < 8; ++vs) {
                h_reg[vs] = vec4_fp32{
                    h_reg[vs][0] * gamma_last, h_reg[vs][1] * gamma_last,
                    h_reg[vs][2] * gamma_last, h_reg[vs][3] * gamma_last};
            }
            const Bf16x8 kt1 = read_m32x16_swiz128(lds.k_lds[1], kb_h, l_loc);
            const Bf16x8 vn0_1 = read_m32x16_swiz128(lds.work.w_vn_lds[1], 0, l_loc);
            const Bf16x8 vn1_1 = read_m32x16_swiz128(lds.work.w_vn_lds[1], 1, l_loc);
            const Bf16x8 vn2_1 = read_m32x16_swiz128(lds.work.w_vn_lds[1], 2, l_loc);
            const Bf16x8 vn3_1 = read_m32x16_swiz128(lds.work.w_vn_lds[1], 3, l_loc);
            prim::wait_lgkmcnt<5>();
            const vec4_bf16 k0_sel = (ks_h == 0) ? kt0.b16x4[0] : kt0.b16x4[1];
            h_reg[0] = detail::prefill_mmac_bf16(k0_sel, vn0_0.b16x4[0], h_reg[0]);
            h_reg[1] = detail::prefill_mmac_bf16(k0_sel, vn0_0.b16x4[1], h_reg[1]);
            h_reg[2] = detail::prefill_mmac_bf16(k0_sel, vn1_0.b16x4[0], h_reg[2]);
            h_reg[3] = detail::prefill_mmac_bf16(k0_sel, vn1_0.b16x4[1], h_reg[3]);
            h_reg[4] = detail::prefill_mmac_bf16(k0_sel, vn2_0.b16x4[0], h_reg[4]);
            h_reg[5] = detail::prefill_mmac_bf16(k0_sel, vn2_0.b16x4[1], h_reg[5]);
            h_reg[6] = detail::prefill_mmac_bf16(k0_sel, vn3_0.b16x4[0], h_reg[6]);
            h_reg[7] = detail::prefill_mmac_bf16(k0_sel, vn3_0.b16x4[1], h_reg[7]);
            prim::wait_lgkmcnt<0>();
            const vec4_bf16 k1_sel = (ks_h == 0) ? kt1.b16x4[0] : kt1.b16x4[1];
            h_reg[0] = detail::prefill_mmac_bf16(k1_sel, vn0_1.b16x4[0], h_reg[0]);
            h_reg[1] = detail::prefill_mmac_bf16(k1_sel, vn0_1.b16x4[1], h_reg[1]);
            h_reg[2] = detail::prefill_mmac_bf16(k1_sel, vn1_1.b16x4[0], h_reg[2]);
            h_reg[3] = detail::prefill_mmac_bf16(k1_sel, vn1_1.b16x4[1], h_reg[3]);
            h_reg[4] = detail::prefill_mmac_bf16(k1_sel, vn2_1.b16x4[0], h_reg[4]);
            h_reg[5] = detail::prefill_mmac_bf16(k1_sel, vn2_1.b16x4[1], h_reg[5]);
            h_reg[6] = detail::prefill_mmac_bf16(k1_sel, vn3_1.b16x4[0], h_reg[6]);
            h_reg[7] = detail::prefill_mmac_bf16(k1_sel, vn3_1.b16x4[1], h_reg[7]);
            prim::s_barrier();
        }

        const int dst_seg = prim::readfirstlane(lds.seed_meta[0]) + 1 +
                            prim::readfirstlane(lds.seed_meta[1]) + chain_j;
        const std::int64_t dst_off =
            (static_cast<std::int64_t>(dst_seg) * static_cast<std::int64_t>(nvh) +
             static_cast<std::int64_t>(hv)) * 16384LL;
        store_hreg_to_state_8w<false>(
            h_reg, args.cp.segment_h0, dst_off, false,
            prim::readfirstlane(lds.seed_meta[2]), wave, r, g);
        seg_start = target_c;
    }
#else
    (void)in_args;
#endif
}

// ============================================================================
// Kernel 2: Stage 2 Fused H + O Recurrence (BV=64, 4-wave, 24.5 KiB / 20 KiB LDS)
// ============================================================================
template <bool HasOutH, bool FuseL2Norm, bool UseHt938 = false>
__global__ __launch_bounds__(256, ((!HasOutH) && UseHt938) ? 3 : 2)
void fwd_chunk_fused_ho_gfx938_kernel(FwdChunkHoArgs in_args) {
#pragma clang fp contract(off)
#if defined(__gfx936__) || defined(__gfx938__)
    constexpr bool kHt4w = (!HasOutH) && UseHt938;
    const int tid = static_cast<int>(threadIdx.x);
    const FwdChunkHoArgs& args = in_args;

    const int wave = prim::readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;
    const int wr = wave >> 1;
    const int wc = wave & 1;

    const int nqh = prim::readfirstlane(args.num_query_heads);
    const int nvh = prim::readfirstlane(args.num_value_heads);
    const int gqa_ratio = prim::readfirstlane(nvh / nqh);
    const int cp_en = prim::readfirstlane(args.cp.enabled);
    const int num_owners = prim::readfirstlane(
        (cp_en != 0) ? args.cp.num_segments : args.num_sequences);
    const int hv_vs = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int hv = prim::readfirstlane(hv_vs >> 1);
    const int v_split = prim::readfirstlane(hv_vs & 1);
    const int owner_rank = prim::readfirstlane(static_cast<int>(blockIdx.y));
    if (hv >= nvh || owner_rank >= num_owners) return;
    const int owner = (cp_en == 0 && args.doc_order_ptr != nullptr)
        ? prim::readfirstlane(static_cast<int>(args.doc_order_ptr[owner_rank]))
        : owner_rank;
    const int hq = prim::readfirstlane(hv / gqa_ratio);
    const int v_base = v_split * kBV;

        std::int64_t tok_beg = 0;
        std::int64_t tok_end = 0;
        std::int64_t chunk_beg = 0;
        std::int64_t chunk_end = 0;
        int raw_seq = owner;
        bool write_ht = true;

        if (cp_en != 0) {
            tok_beg = detail::readfirstlane_i64(lds_read_uniform_ptr(args.cp.seg_cu_seqlens)[owner]);
            tok_end = detail::readfirstlane_i64(lds_read_uniform_ptr(args.cp.seg_cu_seqlens)[owner + 1]);
            chunk_beg = detail::readfirstlane_i64(lds_read_uniform_ptr(args.cp.seg_chunk_offsets)[owner]);
            chunk_end = detail::readfirstlane_i64(lds_read_uniform_ptr(args.cp.seg_chunk_offsets)[owner + 1]);
            raw_seq = prim::readfirstlane(static_cast<int>(lds_read_uniform_ptr(args.cp.seg_to_raw)[owner]));
            const int end_seg = prim::readfirstlane(
                static_cast<int>(lds_read_uniform_ptr(args.cp.raw_to_seg)[raw_seq + 1]));
            write_ht = (owner + 1 == end_seg);
        } else if (prim::readfirstlane(args.is_varlen) != 0) {
            const std::int64_t* cu_p = lds_read_uniform_ptr(args.cu_seqlens_ptr);
            const std::int64_t* co_p = lds_read_uniform_ptr(args.chunk_offsets_ptr);
            tok_beg = detail::readfirstlane_i64(cu_p[owner]);
            tok_end = detail::readfirstlane_i64(cu_p[owner + 1]);
            chunk_beg = detail::readfirstlane_i64(co_p[owner]);
            chunk_end = detail::readfirstlane_i64(co_p[owner + 1]);
        } else {
            const int nt = prim::readfirstlane(args.num_tokens);
            const std::int64_t c_per_seq = (static_cast<std::int64_t>(nt) + 31LL) >> 5;
            tok_beg = static_cast<std::int64_t>(owner) * static_cast<std::int64_t>(nt);
            tok_end = tok_beg + static_cast<std::int64_t>(nt);
            chunk_beg = static_cast<std::int64_t>(owner) * c_per_seq;
            chunk_end = chunk_beg + c_per_seq;
        }

#if defined(__gfx938__)
    if constexpr (kHt4w) {
        // gfx938-native 4-wave Software-Pipelined H^T-resident BV=64 engine
        // (20,000 B LDS -> 3 CTAs/CU = 12w/CU, pipelined K/Q/ctrl/V/A/S_qk, 128B-coalesced O).
        __shared__ ChunkHoLds128Mls938 lds;
        if (tid == 0) {
            lds.epilogue_meta[0] = raw_seq;
            lds.epilogue_meta[1] = write_ht ? 1 : 0;
            lds.epilogue_meta[2] = prim::readfirstlane(args.state_v_first);
            lds.epilogue_meta[3] = prim::readfirstlane(args.k_stride_elems);
            lds.epilogue_meta[4] = prim::readfirstlane(args.q_stride_elems);
            lds.epilogue_meta[5] = prim::readfirstlane(args.v_stride_elems);
            lds.epilogue_meta[6] = hq;
            lds.epilogue_meta[7] = nqh;
        }
        prim::wait_lgkmcnt<0, true>();

        vec4_fp32 ht_reg[8];
        {
            const int svf = prim::readfirstlane(lds.epilogue_meta[2]);
            if (cp_en != 0) {
                const std::int64_t seg_h0_off =
                    (static_cast<std::int64_t>(owner) * static_cast<std::int64_t>(nvh) +
                     static_cast<std::int64_t>(hv)) * 16384LL;
                load_state_to_htreg_8w_938(ht_reg, args.cp.segment_h0, seg_h0_off, false, svf, v_base, wave, r, g);
            } else {
                const bool is_bf16 = (args.paged.state_flags & kFwdStateFlagInitBf16) != 0;
                const std::int64_t init_off = detail::resolve_state_elem_offset(
                    args.initial_state_ptr, prim::readfirstlane(lds.epilogue_meta[0]),
                    hv, nvh, args.paged, kFwdStateFlagPagedInit);
                load_state_to_htreg_8w_938(ht_reg, args.initial_state_ptr, init_off, is_bf16, svf, v_base, wave, r, g);
            }
        }

        const int num_chunks = prim::readfirstlane(static_cast<int>(chunk_end - chunk_beg));
        const unsigned fz_off = fz_blk4(r, g) * 4u;

        // Prologue: prefetch chunk 0's K, Q (2x4 rows/wave), g, beta into VGPRs.
        vec4_uint k_pref0{0u, 0u, 0u, 0u}, k_pref1{0u, 0u, 0u, 0u};
        vec4_uint q_pref0{0u, 0u, 0u, 0u}, q_pref1{0u, 0u, 0u, 0u};
        float g_raw_pref = 0.0F;
        float b_raw_pref = 0.0F;
        if (num_chunks > 0) {
            const int l0 = no_licm_i32(lane);
            const int blk8_0 = l0 & 15;
            const int r_in_4 = l0 >> 4;
            const std::int64_t rem0 = tok_end - tok_beg;
            const int valid0 = (rem0 < 32LL) ? static_cast<int>(rem0) : 32;
            const int hq_p = prim::readfirstlane(lds.epilogue_meta[6]);
            const int k_stride = prim::readfirstlane(lds.epilogue_meta[3]);
            const int q_stride = prim::readfirstlane(lds.epilogue_meta[4]);
            const int row0 = wave * 8 + r_in_4;
            const int row1 = wave * 8 + 4 + r_in_4;
            if (row0 < valid0) {
                k_pref0 = *detail::as_global_const<vec4_uint>(
                    args.k_ptr + (tok_beg + row0) * static_cast<std::int64_t>(k_stride) +
                    static_cast<std::int64_t>(hq_p) * 128LL + blk8_0 * 8);
                q_pref0 = *detail::as_global_const<vec4_uint>(
                    args.q_ptr + (tok_beg + row0) * static_cast<std::int64_t>(q_stride) +
                    static_cast<std::int64_t>(hq_p) * 128LL + blk8_0 * 8);
            }
            if (row1 < valid0) {
                k_pref1 = *detail::as_global_const<vec4_uint>(
                    args.k_ptr + (tok_beg + row1) * static_cast<std::int64_t>(k_stride) +
                    static_cast<std::int64_t>(hq_p) * 128LL + blk8_0 * 8);
                q_pref1 = *detail::as_global_const<vec4_uint>(
                    args.q_ptr + (tok_beg + row1) * static_cast<std::int64_t>(q_stride) +
                    static_cast<std::int64_t>(hq_p) * 128LL + blk8_0 * 8);
            }
            if (wave == 0 && l0 < valid0) {
                const std::int64_t off = static_cast<std::int64_t>(l0) * static_cast<std::int64_t>(nvh);
                g_raw_pref = detail::as_global_const<float>(
                    args.g_ptr + tok_beg * static_cast<std::int64_t>(nvh) + hv)[off];
                b_raw_pref = detail::as_global_const<float>(
                    args.beta_ptr + tok_beg * static_cast<std::int64_t>(nvh) + hv)[off];
            }
        }

#pragma unroll 1
        for (int lc = 0; lc < num_chunks; ++lc) {
            const std::int64_t chunk_id = chunk_beg + static_cast<std::int64_t>(lc);
            const std::int64_t tok0 = tok_beg + static_cast<std::int64_t>(lc) * 32LL;
            const std::int64_t rem = tok_end - tok0;
            const int valid_rows = (rem < 32LL) ? static_cast<int>(rem) : 32;

            {
                const int l1 = no_licm_i32(lane);
                const int blk8 = l1 & 15;
                const int r_in_4 = l1 >> 4;
                const int tile_idx = blk8 >> 2;
                const int col_in_tile = (blk8 & 3) * 8;
                const int row0 = wave * 8 + r_in_4;
                const int row1 = wave * 8 + 4 + r_in_4;
                prim::wait_vmcnt<0>();
                if constexpr (FuseL2Norm) {
                    if (row0 < valid_rows) {
                        k_pref0 = detail::l2norm_bf16x8_row16(k_pref0, args.l2norm_eps);
                        q_pref0 = detail::l2norm_bf16x8_row16(q_pref0, args.l2norm_eps);
                    }
                    if (row1 < valid_rows) {
                        k_pref1 = detail::l2norm_bf16x8_row16(k_pref1, args.l2norm_eps);
                        q_pref1 = detail::l2norm_bf16x8_row16(q_pref1, args.l2norm_eps);
                    }
                }
                __builtin_memcpy(&lds.k_lds[tile_idx][row0 * 32 + col_in_tile], &k_pref0, 16u);
                __builtin_memcpy(&lds.k_lds[tile_idx][row1 * 32 + col_in_tile], &k_pref1, 16u);
                __builtin_memcpy(&lds.qv.q_lds[tile_idx][row0 * 32 + col_in_tile], &q_pref0, 16u);
                __builtin_memcpy(&lds.qv.q_lds[tile_idx][row1 * 32 + col_in_tile], &q_pref1, 16u);
                if (wave == 0) {
                    const float g_l2_lane = (l1 < valid_rows) ? (g_raw_pref * detail::kLog2E) : 0.0F;
                    const float last_l2 = __int_as_float(
                        __builtin_amdgcn_readlane(__float_as_int(g_l2_lane), valid_rows - 1));
                    if (l1 < 32) {
                        lds.g_l2[l1] = g_l2_lane;
                        lds.gamma[l1] = (l1 < valid_rows) ? detail::hw_exp2_f32(g_l2_lane) : 0.0F;
                        lds.delta[l1] = (l1 < valid_rows) ? detail::hw_exp2_f32(last_l2 - g_l2_lane) : 0.0F;
                        lds.beta[l1] = (l1 < valid_rows) ? b_raw_pref : 0.0F;
                    }
                }
            }
            prim::wait_lgkmcnt<0, true>();

            vec4_uint v_pref{0u, 0u, 0u, 0u};
            {
                const int lv = no_licm_i32(lane);
                const int row_v = wave * 8 + (lv >> 3);
                const int blk8_v = lv & 7;
                if (row_v < valid_rows) {
                    const int v_stride = prim::readfirstlane(lds.epilogue_meta[5]);
                    v_pref = *detail::as_global_const<vec4_uint>(
                        args.v_ptr + (tok0 + row_v) * static_cast<std::int64_t>(v_stride) +
                        static_cast<std::int64_t>(hv) * 128LL + v_base + blk8_v * 8);
                }
            }

            vec4_bf16 ab_pref{0u, 0u, 0u, 0u};
            vec4_bf16 sb_pref{0u, 0u, 0u, 0u};
            if (wave < 3) {
                const int row_f = ((wave == 0) ? 0 : 16) + r;
                const int col_base = (wave == 2) ? 16 : 0;
                if (row_f < valid_rows) {
                    const int hq_fz = prim::readfirstlane(lds.epilogue_meta[6]);
                    const int nqh_loc = prim::readfirstlane(lds.epilogue_meta[7]);
                    const std::uint16_t* a_row =
                        args.a_ptr +
                        ((tok0 + row_f) * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv)) * 32LL;
                    const std::uint16_t* s_row =
                        args.s_qk_ptr +
                        (chunk_id * static_cast<std::int64_t>(nqh_loc) + static_cast<std::int64_t>(hq_fz)) * 1024LL +
                        row_f * 32;
                    ab_pref = *detail::as_global_const<vec4_bf16>(a_row + col_base + g * 4);
                    sb_pref = *detail::as_global_const<vec4_bf16>(s_row + col_base + g * 4);
                }
            }

            vec4_fp32 u_lo{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 u_hi{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 oh_lo{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 oh_hi{0.0F, 0.0F, 0.0F, 0.0F};
            {
                const int l2 = no_licm_i32(lane);
                Bf16x8 k0 = read_mls_t_a_gfx938(lds.k_lds[0], 0, l2);
                Bf16x8 k1 = read_mls_t_a_gfx938(lds.k_lds[0], 1, l2);
#pragma unroll
                for (int wt = 0; wt < 4; ++wt) {
                    const vec4_bf16 h0_b = detail::pack_f32x4_bf16_rne(ht_reg[wt * 2]);
                    const vec4_bf16 h1_b = detail::pack_f32x4_bf16_rne(ht_reg[wt * 2 + 1]);
                    const Bf16x8 q0 = read_mls_t_a_gfx938(lds.qv.q_lds[wt], 0, l2);
                    const Bf16x8 q1 = read_mls_t_a_gfx938(lds.qv.q_lds[wt], 1, l2);
                    prim::wait_lgkmcnt<2>();
                    u_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k0.b16x4[0], h0_b, u_lo);
                    u_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k0.b16x4[1], h1_b, u_lo);
                    u_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k1.b16x4[0], h0_b, u_hi);
                    u_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k1.b16x4[1], h1_b, u_hi);
                    if (wt + 1 < 4) {
                        k0 = read_mls_t_a_gfx938(lds.k_lds[wt + 1], 0, l2);
                        k1 = read_mls_t_a_gfx938(lds.k_lds[wt + 1], 1, l2);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    oh_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(q0.b16x4[0], h0_b, oh_lo);
                    oh_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(q0.b16x4[1], h1_b, oh_lo);
                    oh_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(q1.b16x4[0], h0_b, oh_hi);
                    oh_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(q1.b16x4[1], h1_b, oh_hi);
                }
            }
            prim::wait_vmcnt<0>();
            prim::s_barrier();
            {
                const int lv = no_licm_i32(lane);
                const int row_v = wave * 8 + (lv >> 3);
                const int blk8_v = lv & 7;
                __builtin_memcpy(&lds.qv.v_lds[blk8_v >> 2][row_v * 32 + (blk8_v & 3) * 8], &v_pref, 16u);
            }
            if (wave < 3) {
                const int row_f = ((wave == 0) ? 0 : 16) + r;
                const int col_base = (wave == 2) ? 16 : 0;
                vec4_bf16 fb{0u, 0u, 0u, 0u};
                vec4_bf16 zb{0u, 0u, 0u, 0u};
                if (row_f < valid_rows) {
                    const float g_rf = lds.g_l2[row_f];
                    const float sc = args.scale;
                    vec4_fp32 g_c{}, b_c{};
                    __builtin_memcpy(&g_c, &lds.g_l2[col_base + g * 4], 16u);
                    __builtin_memcpy(&b_c, &lds.beta[col_base + g * 4], 16u);
                    const vec4_fp32 af = detail::unpack_bf16x4_f32(ab_pref);
                    const vec4_fp32 sf = detail::unpack_bf16x4_f32(sb_pref);
                    vec4_fp32 ff{}, zf{};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = col_base + g * 4 + j;
                        const std::uint32_t m_ge = detail::mask_gt_i32(row_f, col - 1);
                        const float d = detail::f32_mask(m_ge, g_rf - g_c[j]);
                        const float e = detail::f32_mask(m_ge, detail::hw_exp2_f32(d));
                        ff[j] = af[j] * e * b_c[j];
                        zf[j] = sc * sf[j] * e;
                    }
                    fb = detail::pack_f32x4_bf16_rne(ff);
                    zb = detail::pack_f32x4_bf16_rne(zf);
                }
                __builtin_memcpy(&lds.f_lds[wave][fz_off], &fb, 8u);
                __builtin_memcpy(&lds.z_lds[wave][fz_off], &zb, 8u);
            }
            prim::wait_lgkmcnt<0, true>();

            const int v_tile_idx = wave >> 1;
            const int v_tile_sub = wave & 1;
            const Bf16x8 vt0 = ds_read_matrix_format_bf16_gfx938<0>(lds.qv.v_lds[v_tile_idx]);
            const Bf16x8 vt1 = ds_read_matrix_format_bf16_gfx938<1024>(lds.qv.v_lds[v_tile_idx]);
            vec4_fp32 gam_lo{}, gam_hi{};
            __builtin_memcpy(&gam_lo, &lds.gamma[g * 4], 16u);
            __builtin_memcpy(&gam_hi, &lds.gamma[16 + g * 4], 16u);
            vec4_bf16 f00{}, f10{}, f11{};
            __builtin_memcpy(&f00, &lds.f_lds[0][fz_off], 8u);
            __builtin_memcpy(&f10, &lds.f_lds[1][fz_off], 8u);
            __builtin_memcpy(&f11, &lds.f_lds[2][fz_off], 8u);
            prim::wait_lgkmcnt<0>();

            const vec4_fp32 v0_f = detail::unpack_bf16x4_f32(
                (v_tile_sub == 0) ? vt0.b16x4[0] : vt0.b16x4[1]);
            const vec4_fp32 v1_f = detail::unpack_bf16x4_f32(
                (v_tile_sub == 0) ? vt1.b16x4[0] : vt1.b16x4[1]);
            const vec4_bf16 w_lo = detail::pack_f32x4_bf16_rne(vec4_fp32{
                v0_f[0] - gam_lo[0] * u_lo[0], v0_f[1] - gam_lo[1] * u_lo[1],
                v0_f[2] - gam_lo[2] * u_lo[2], v0_f[3] - gam_lo[3] * u_lo[3]});
            const vec4_bf16 w_hi = detail::pack_f32x4_bf16_rne(vec4_fp32{
                v1_f[0] - gam_hi[0] * u_hi[0], v1_f[1] - gam_hi[1] * u_hi[1],
                v1_f[2] - gam_hi[2] * u_hi[2], v1_f[3] - gam_hi[3] * u_hi[3]});

            vec4_bf16 z00{}, z10{}, z11{};
            __builtin_memcpy(&z00, &lds.z_lds[0][fz_off], 8u);
            __builtin_memcpy(&z10, &lds.z_lds[1][fz_off], 8u);
            __builtin_memcpy(&z11, &lds.z_lds[2][fz_off], 8u);
            vec4_fp32 del_lo{}, del_hi{};
            __builtin_memcpy(&del_lo, &lds.delta[g * 4], 16u);
            __builtin_memcpy(&del_hi, &lds.delta[16 + g * 4], 16u);
            const float sg_lo = args.scale * lds.gamma[r];
            const float sg_hi = args.scale * lds.gamma[16 + r];

            const vec4_fp32 y_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(
                f00, w_lo, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
            vec4_fp32 y_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(
                f10, w_lo, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
            y_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(f11, w_hi, y_hi);

            const vec4_bf16 y_lo_b = detail::pack_f32x4_bf16_rne(y_lo);
            const vec4_bf16 y_hi_b = detail::pack_f32x4_bf16_rne(y_hi);
            prim::wait_lgkmcnt<0>();

            const vec4_bf16 vn_lo_b = detail::pack_f32x4_bf16_rne(vec4_fp32{
                y_lo[0] * del_lo[0], y_lo[1] * del_lo[1],
                y_lo[2] * del_lo[2], y_lo[3] * del_lo[3]});
            const vec4_bf16 vn_hi_b = detail::pack_f32x4_bf16_rne(vec4_fp32{
                y_hi[0] * del_hi[0], y_hi[1] * del_hi[1],
                y_hi[2] * del_hi[2], y_hi[3] * del_hi[3]});

            oh_lo = vec4_fp32{oh_lo[0] * sg_lo, oh_lo[1] * sg_lo, oh_lo[2] * sg_lo, oh_lo[3] * sg_lo};
            oh_hi = vec4_fp32{oh_hi[0] * sg_hi, oh_hi[1] * sg_hi, oh_hi[2] * sg_hi, oh_hi[3] * sg_hi};
            oh_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(z00, y_lo_b, oh_lo);
            oh_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(z10, y_lo_b, oh_hi);
            oh_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(z11, y_hi_b, oh_hi);

            const vec4_bf16 o_lo_b = detail::pack_f32x4_bf16_rne(oh_lo);
            const vec4_bf16 o_hi_b = detail::pack_f32x4_bf16_rne(oh_hi);
            prim::s_barrier();
            const int o_col4 = wave * 4 + g;
            __builtin_memcpy(&lds.qv.o_lds64[r][swiz64_o938_elem_blk4(r, o_col4)], &o_lo_b, 8u);
            __builtin_memcpy(&lds.qv.o_lds64[16 + r][swiz64_o938_elem_blk4(16 + r, o_col4)], &o_hi_b, 8u);
            prim::wait_lgkmcnt<0, true>();

            {
                const int l4 = no_licm_i32(lane);
                const int row_o = wave * 8 + (l4 >> 3);
                const int blk8_o = l4 & 7;
                vec4_uint ov{};
                __builtin_memcpy(&ov, &lds.qv.o_lds64[row_o][swiz64_o938_elem_blk8(row_o, blk8_o)], 16u);
                prim::wait_lgkmcnt<0>();
                if ((wave & 1) != 0) {
                    ov = vec4_uint{ov[2], ov[3], ov[0], ov[1]};
                }
                if (row_o < valid_rows) {
                    const std::int64_t o_off =
                        ((tok0 + row_o) * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv)) * 128LL +
                        v_base + blk8_o * 8;
                    *detail::as_global_mut<vec4_uint>(args.o_ptr + o_off) = ov;
                }
                if (lc + 1 < num_chunks) {
                    const std::int64_t tok_nxt = tok0 + 32LL;
                    const std::int64_t rem_nxt = tok_end - tok_nxt;
                    const int valid_nxt = (rem_nxt < 32LL) ? static_cast<int>(rem_nxt) : 32;
                    const int blk8_n = l4 & 15;
                    const int r_in_4 = l4 >> 4;
                    const int row0_n = wave * 8 + r_in_4;
                    const int row1_n = wave * 8 + 4 + r_in_4;
                    const int hq_n = prim::readfirstlane(lds.epilogue_meta[6]);
                    const int k_stride = prim::readfirstlane(lds.epilogue_meta[3]);
                    const int q_stride = prim::readfirstlane(lds.epilogue_meta[4]);
                    k_pref0 = vec4_uint{0u, 0u, 0u, 0u};
                    k_pref1 = vec4_uint{0u, 0u, 0u, 0u};
                    q_pref0 = vec4_uint{0u, 0u, 0u, 0u};
                    q_pref1 = vec4_uint{0u, 0u, 0u, 0u};
                    if (row0_n < valid_nxt) {
                        k_pref0 = *detail::as_global_const<vec4_uint>(
                            args.k_ptr + (tok_nxt + row0_n) * static_cast<std::int64_t>(k_stride) +
                            static_cast<std::int64_t>(hq_n) * 128LL + blk8_n * 8);
                        q_pref0 = *detail::as_global_const<vec4_uint>(
                            args.q_ptr + (tok_nxt + row0_n) * static_cast<std::int64_t>(q_stride) +
                            static_cast<std::int64_t>(hq_n) * 128LL + blk8_n * 8);
                    }
                    if (row1_n < valid_nxt) {
                        k_pref1 = *detail::as_global_const<vec4_uint>(
                            args.k_ptr + (tok_nxt + row1_n) * static_cast<std::int64_t>(k_stride) +
                            static_cast<std::int64_t>(hq_n) * 128LL + blk8_n * 8);
                        q_pref1 = *detail::as_global_const<vec4_uint>(
                            args.q_ptr + (tok_nxt + row1_n) * static_cast<std::int64_t>(q_stride) +
                            static_cast<std::int64_t>(hq_n) * 128LL + blk8_n * 8);
                    }
                    if (wave == 0) {
                        g_raw_pref = 0.0F;
                        b_raw_pref = 0.0F;
                        if (l4 < valid_nxt) {
                            const std::int64_t off = static_cast<std::int64_t>(l4) * static_cast<std::int64_t>(nvh);
                            g_raw_pref = detail::as_global_const<float>(
                                args.g_ptr + tok_nxt * static_cast<std::int64_t>(nvh) + hv)[off];
                            b_raw_pref = detail::as_global_const<float>(
                                args.beta_ptr + tok_nxt * static_cast<std::int64_t>(nvh) + hv)[off];
                        }
                    }
                }
            }

            const float gamma_last = lds.gamma[valid_rows - 1];
            Bf16x8 kt0_cur = ds_read_matrix_format_bf16_gfx938<0>(lds.k_lds[0]);
            Bf16x8 kt1_cur = ds_read_matrix_format_bf16_gfx938<1024>(lds.k_lds[0]);
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                ht_reg[kt] = vec4_fp32{
                    ht_reg[kt][0] * gamma_last, ht_reg[kt][1] * gamma_last,
                    ht_reg[kt][2] * gamma_last, ht_reg[kt][3] * gamma_last};
            }
#pragma unroll
            for (int wt = 0; wt < 4; ++wt) {
                Bf16x8 kt0_nxt{}, kt1_nxt{};
                if (wt + 1 < 4) {
                    kt0_nxt = ds_read_matrix_format_bf16_gfx938<0>(lds.k_lds[wt + 1]);
                    kt1_nxt = ds_read_matrix_format_bf16_gfx938<1024>(lds.k_lds[wt + 1]);
                    prim::wait_lgkmcnt<2>();
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                ht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(vn_lo_b, kt0_cur.b16x4[0], ht_reg[wt * 2]);
                ht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(vn_lo_b, kt0_cur.b16x4[1], ht_reg[wt * 2 + 1]);
                ht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(vn_hi_b, kt1_cur.b16x4[0], ht_reg[wt * 2]);
                ht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(vn_hi_b, kt1_cur.b16x4[1], ht_reg[wt * 2 + 1]);
                kt0_cur = kt0_nxt;
                kt1_cur = kt1_nxt;
            }
            prim::s_barrier();
        }

        const int epi_write_ht = prim::readfirstlane(lds.epilogue_meta[1]);
        if (epi_write_ht != 0 && args.ht_ptr != nullptr) {
            const int epi_raw_seq = prim::readfirstlane(lds.epilogue_meta[0]);
            const int epi_svf = prim::readfirstlane(lds.epilogue_meta[2]);
            const bool ht_bf16 = (args.paged.state_flags & kFwdStateFlagHtBf16) != 0;
            const std::int64_t ht_off = detail::resolve_state_elem_offset(
                args.ht_ptr, epi_raw_seq, hv, nvh, args.paged, kFwdStateFlagPagedHt);
            store_htreg_to_state_8w_938(ht_reg, args.ht_ptr, ht_off, ht_bf16, epi_svf, v_base, wave, r, g);
        }
        return;
    } else
#elif defined(__gfx936__)
    if constexpr (kHt4w) {
        // gfx936 4-wave Software-Pipelined 3-CTA/CU (12w/CU) H^T-resident BV=64 engine
        // (20,000 B LDS, swiz32 K^T/Q^T, direct-to-VGPR V, 128B-coalesced O).
        __shared__ ChunkHoLds128Gfx936 lds;
        if (tid == 0) {
            lds.epilogue_meta[0] = raw_seq;
            lds.epilogue_meta[1] = write_ht ? 1 : 0;
            lds.epilogue_meta[2] = prim::readfirstlane(args.state_v_first);
            lds.epilogue_meta[3] = prim::readfirstlane(args.k_stride_elems);
            lds.epilogue_meta[4] = prim::readfirstlane(args.q_stride_elems);
            lds.epilogue_meta[5] = prim::readfirstlane(args.v_stride_elems);
            lds.epilogue_meta[6] = hq;
            lds.epilogue_meta[7] = nqh;
        }
        prim::wait_lgkmcnt<0, true>();

        vec4_fp32 ht_reg[8];
        {
            const int svf = prim::readfirstlane(lds.epilogue_meta[2]);
            if (cp_en != 0) {
                const std::int64_t seg_h0_off =
                    (static_cast<std::int64_t>(owner) * static_cast<std::int64_t>(nvh) +
                     static_cast<std::int64_t>(hv)) * 16384LL;
                load_state_to_htreg_936(ht_reg, args.cp.segment_h0, seg_h0_off, false, svf, v_base, wave, r, g);
            } else {
                const bool is_bf16 = (args.paged.state_flags & kFwdStateFlagInitBf16) != 0;
                const std::int64_t init_off = detail::resolve_state_elem_offset(
                    args.initial_state_ptr, prim::readfirstlane(lds.epilogue_meta[0]),
                    hv, nvh, args.paged, kFwdStateFlagPagedInit);
                load_state_to_htreg_936(ht_reg, args.initial_state_ptr, init_off, is_bf16, svf, v_base, wave, r, g);
            }
        }

        const int num_chunks = prim::readfirstlane(static_cast<int>(chunk_end - chunk_beg));
        const unsigned fz_off = fz_blk4(r, g) * 4u;

        vec4_uint k_pref0{0u, 0u, 0u, 0u}, k_pref1{0u, 0u, 0u, 0u};
        vec4_uint q_pref0{0u, 0u, 0u, 0u}, q_pref1{0u, 0u, 0u, 0u};
        float g_raw_pref = 0.0F;
        float b_raw_pref = 0.0F;
        if (num_chunks > 0) {
            const int l0 = no_licm_i32(lane);
            const int blk8_0 = l0 & 15;
            const int r_in_4 = l0 >> 4;
            const std::int64_t rem0 = tok_end - tok_beg;
            const int valid0 = (rem0 < 32LL) ? static_cast<int>(rem0) : 32;
            const int hq_p = prim::readfirstlane(lds.epilogue_meta[6]);
            const int k_stride = prim::readfirstlane(lds.epilogue_meta[3]);
            const int q_stride = prim::readfirstlane(lds.epilogue_meta[4]);
            const int row0 = wave * 8 + r_in_4;
            const int row1 = wave * 8 + 4 + r_in_4;
            if (row0 < valid0) {
                k_pref0 = *detail::as_global_const<vec4_uint>(
                    args.k_ptr + (tok_beg + row0) * static_cast<std::int64_t>(k_stride) +
                    static_cast<std::int64_t>(hq_p) * 128LL + blk8_0 * 8);
                q_pref0 = *detail::as_global_const<vec4_uint>(
                    args.q_ptr + (tok_beg + row0) * static_cast<std::int64_t>(q_stride) +
                    static_cast<std::int64_t>(hq_p) * 128LL + blk8_0 * 8);
            }
            if (row1 < valid0) {
                k_pref1 = *detail::as_global_const<vec4_uint>(
                    args.k_ptr + (tok_beg + row1) * static_cast<std::int64_t>(k_stride) +
                    static_cast<std::int64_t>(hq_p) * 128LL + blk8_0 * 8);
                q_pref1 = *detail::as_global_const<vec4_uint>(
                    args.q_ptr + (tok_beg + row1) * static_cast<std::int64_t>(q_stride) +
                    static_cast<std::int64_t>(hq_p) * 128LL + blk8_0 * 8);
            }
            if (wave == 0 && l0 < valid0) {
                const std::int64_t off = static_cast<std::int64_t>(l0) * static_cast<std::int64_t>(nvh);
                g_raw_pref = detail::as_global_const<float>(
                    args.g_ptr + tok_beg * static_cast<std::int64_t>(nvh) + hv)[off];
                b_raw_pref = detail::as_global_const<float>(
                    args.beta_ptr + tok_beg * static_cast<std::int64_t>(nvh) + hv)[off];
            }
        }

#pragma unroll 1
        for (int lc = 0; lc < num_chunks; ++lc) {
            const std::int64_t chunk_id = chunk_beg + static_cast<std::int64_t>(lc);
            const std::int64_t tok0 = tok_beg + static_cast<std::int64_t>(lc) * 32LL;
            const std::int64_t rem = tok_end - tok0;
            const int valid_rows = (rem < 32LL) ? static_cast<int>(rem) : 32;

            {
                const int l1 = no_licm_i32(lane);
                const int r1 = l1 & 15;
                const int g1 = l1 >> 4;
                const int row0 = wave * 8 + g1;
                const int row1 = wave * 8 + 4 + g1;
                prim::wait_vmcnt<0>();
                if constexpr (FuseL2Norm) {
                    if (row0 < valid_rows) {
                        k_pref0 = detail::l2norm_bf16x8_row16(k_pref0, args.l2norm_eps);
                        q_pref0 = detail::l2norm_bf16x8_row16(q_pref0, args.l2norm_eps);
                    }
                    if (row1 < valid_rows) {
                        k_pref1 = detail::l2norm_bf16x8_row16(k_pref1, args.l2norm_eps);
                        q_pref1 = detail::l2norm_bf16x8_row16(q_pref1, args.l2norm_eps);
                    }
                }
                write_kqt_4rows_to_swiz32(lds.k_t, k_pref0, wave * 2, r1, g1);
                write_kqt_4rows_to_swiz32(lds.k_t, k_pref1, wave * 2 + 1, r1, g1);
                write_kqt_4rows_to_swiz32(lds.qvo.q_t, q_pref0, wave * 2, r1, g1);
                write_kqt_4rows_to_swiz32(lds.qvo.q_t, q_pref1, wave * 2 + 1, r1, g1);
                if (wave == 0) {
                    const float g_l2_lane = (l1 < valid_rows) ? (g_raw_pref * detail::kLog2E) : 0.0F;
                    const float last_l2 = __int_as_float(
                        __builtin_amdgcn_readlane(__float_as_int(g_l2_lane), valid_rows - 1));
                    if (l1 < 32) {
                        lds.g_l2[l1] = g_l2_lane;
                        lds.gamma[l1] = (l1 < valid_rows) ? detail::hw_exp2_f32(g_l2_lane) : 0.0F;
                        lds.delta[l1] = (l1 < valid_rows) ? detail::hw_exp2_f32(last_l2 - g_l2_lane) : 0.0F;
                        lds.beta[l1] = (l1 < valid_rows) ? b_raw_pref : 0.0F;
                    }
                }
            }
            prim::wait_lgkmcnt<0, true>();

            vec4_uint v_pref0{0u, 0u, 0u, 0u};
            vec4_uint v_pref1{0u, 0u, 0u, 0u};
            {
                const int lv = no_licm_i32(lane);
                const int rv = lv & 15;
                const int gv = lv >> 4;
                const int row0_v = wave * 8 + gv;
                const int row1_v = wave * 8 + 4 + gv;
                if (rv < 8) {
                    const int v_stride = prim::readfirstlane(lds.epilogue_meta[5]);
                    if (row0_v < valid_rows) {
                        v_pref0 = *detail::as_global_const<vec4_uint>(
                            args.v_ptr + (tok0 + row0_v) * static_cast<std::int64_t>(v_stride) +
                            static_cast<std::int64_t>(hv) * 128LL + v_base + rv * 8);
                    }
                    if (row1_v < valid_rows) {
                        v_pref1 = *detail::as_global_const<vec4_uint>(
                            args.v_ptr + (tok0 + row1_v) * static_cast<std::int64_t>(v_stride) +
                            static_cast<std::int64_t>(hv) * 128LL + v_base + rv * 8);
                    }
                }
            }

            vec4_bf16 ab_pref{0u, 0u, 0u, 0u};
            vec4_bf16 sb_pref{0u, 0u, 0u, 0u};
            if (wave < 3) {
                const int row_f = ((wave == 0) ? 0 : 16) + r;
                const int col_base = (wave == 2) ? 16 : 0;
                if (row_f < valid_rows) {
                    const int hq_fz = prim::readfirstlane(lds.epilogue_meta[6]);
                    const int nqh_loc = prim::readfirstlane(lds.epilogue_meta[7]);
                    const std::uint16_t* a_row =
                        args.a_ptr +
                        ((tok0 + row_f) * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv)) * 32LL;
                    const std::uint16_t* s_row =
                        args.s_qk_ptr +
                        (chunk_id * static_cast<std::int64_t>(nqh_loc) + static_cast<std::int64_t>(hq_fz)) * 1024LL +
                        row_f * 32;
                    ab_pref = *detail::as_global_const<vec4_bf16>(a_row + col_base + g * 4);
                    sb_pref = *detail::as_global_const<vec4_bf16>(s_row + col_base + g * 4);
                }
            }

            vec4_fp32 ut_lo{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 ut_hi{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 oht_lo{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 oht_hi{0.0F, 0.0F, 0.0F, 0.0F};
            {
                const int l2 = no_licm_i32(lane);
                Bf16x8 kt0 = read_m32x16_swiz32(lds.k_t[0], 0, l2);
                Bf16x8 kt1 = read_m32x16_swiz32(lds.k_t[1], 1, l2);
#pragma unroll
                for (int wt = 0; wt < 4; ++wt) {
                    vec4_bf16 h0_b, h1_b;
                    detail::jump_2x_f32x4_to_contig_bf16x4(
                        ht_reg[wt * 2], ht_reg[wt * 2 + 1], r, g, h0_b, h1_b);
                    const int k0_i = wt * 2;
                    const int k1_i = k0_i + 1;
                    const Bf16x8 qt0 = read_m32x16_swiz32(lds.qvo.q_t[k0_i], k0_i, l2);
                    const Bf16x8 qt1 = read_m32x16_swiz32(lds.qvo.q_t[k1_i], k1_i, l2);
                    prim::wait_lgkmcnt<2>();
                    ut_lo = prim::mmac_f32_16x16x16_bf16(h0_b, kt0.b16x4[0], ut_lo);
                    ut_lo = prim::mmac_f32_16x16x16_bf16(h1_b, kt1.b16x4[0], ut_lo);
                    ut_hi = prim::mmac_f32_16x16x16_bf16(h0_b, kt0.b16x4[1], ut_hi);
                    ut_hi = prim::mmac_f32_16x16x16_bf16(h1_b, kt1.b16x4[1], ut_hi);
                    if (wt + 1 < 4) {
                        const int kn0 = (wt + 1) * 2;
                        const int kn1 = kn0 + 1;
                        kt0 = read_m32x16_swiz32(lds.k_t[kn0], kn0, l2);
                        kt1 = read_m32x16_swiz32(lds.k_t[kn1], kn1, l2);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    oht_lo = prim::mmac_f32_16x16x16_bf16(h0_b, qt0.b16x4[0], oht_lo);
                    oht_lo = prim::mmac_f32_16x16x16_bf16(h1_b, qt1.b16x4[0], oht_lo);
                    oht_hi = prim::mmac_f32_16x16x16_bf16(h0_b, qt0.b16x4[1], oht_hi);
                    oht_hi = prim::mmac_f32_16x16x16_bf16(h1_b, qt1.b16x4[1], oht_hi);
                }
            }
            prim::wait_vmcnt<0>();
            prim::s_barrier();
            {
                const int lv = no_licm_i32(lane);
                const int rv = lv & 15;
                const int gv = lv >> 4;
                write_vt64_4rows_to_swiz32(lds.qvo.v_t, v_pref0, wave * 2, rv, gv);
                write_vt64_4rows_to_swiz32(lds.qvo.v_t, v_pref1, wave * 2 + 1, rv, gv);
            }
            if (wave < 3) {
                const int row_f = ((wave == 0) ? 0 : 16) + r;
                const int col_base = (wave == 2) ? 16 : 0;
                vec4_bf16 fb{0u, 0u, 0u, 0u};
                vec4_bf16 zb{0u, 0u, 0u, 0u};
                if (row_f < valid_rows) {
                    const float g_rf = lds.g_l2[row_f];
                    const float sc = args.scale;
                    vec4_fp32 g_c{}, b_c{};
                    __builtin_memcpy(&g_c, &lds.g_l2[col_base + g * 4], 16u);
                    __builtin_memcpy(&b_c, &lds.beta[col_base + g * 4], 16u);
                    const vec4_fp32 af = detail::unpack_bf16x4_f32(ab_pref);
                    const vec4_fp32 sf = detail::unpack_bf16x4_f32(sb_pref);
                    vec4_fp32 ff{}, zf{};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = col_base + g * 4 + j;
                        const std::uint32_t m_ge = detail::mask_gt_i32(row_f, col - 1);
                        const float d = detail::f32_mask(m_ge, g_rf - g_c[j]);
                        const float e = detail::f32_mask(m_ge, detail::hw_exp2_f32(d));
                        ff[j] = af[j] * e * b_c[j];
                        zf[j] = sc * sf[j] * e;
                    }
                    fb = detail::pack_f32x4_bf16_rne(ff);
                    zb = detail::pack_f32x4_bf16_rne(zf);
                }
                __builtin_memcpy(&lds.f_lds[wave][fz_off], &fb, 8u);
                __builtin_memcpy(&lds.z_lds[wave][fz_off], &zb, 8u);
            }
            prim::wait_lgkmcnt<0, true>();

            const vec4_bf16 v_lo_b = read_b64_swiz32(lds.qvo.v_t[wave], wave, r, g);
            const vec4_bf16 v_hi_b = read_b64_swiz32(lds.qvo.v_t[wave], wave, r, 4 + g);
            vec4_fp32 gam_lo{}, gam_hi{};
            __builtin_memcpy(&gam_lo, &lds.gamma[g * 4], 16u);
            __builtin_memcpy(&gam_hi, &lds.gamma[16 + g * 4], 16u);
            vec4_bf16 f00{}, f10{}, f11{};
            __builtin_memcpy(&f00, &lds.f_lds[0][fz_off], 8u);
            __builtin_memcpy(&f10, &lds.f_lds[1][fz_off], 8u);
            __builtin_memcpy(&f11, &lds.f_lds[2][fz_off], 8u);
            const vec4_fp32 u_lo_c = detail::jump_to_contig_f32x4(ut_lo, r, g);
            const vec4_fp32 u_hi_c = detail::jump_to_contig_f32x4(ut_hi, r, g);
            prim::wait_lgkmcnt<0>();

            const vec4_fp32 v0_f = detail::unpack_bf16x4_f32(v_lo_b);
            const vec4_fp32 v1_f = detail::unpack_bf16x4_f32(v_hi_b);
            const vec4_bf16 w_lo_b = detail::pack_f32x4_bf16_rne(vec4_fp32{
                v0_f[0] - gam_lo[0] * u_lo_c[0], v0_f[1] - gam_lo[1] * u_lo_c[1],
                v0_f[2] - gam_lo[2] * u_lo_c[2], v0_f[3] - gam_lo[3] * u_lo_c[3]});
            const vec4_bf16 w_hi_b = detail::pack_f32x4_bf16_rne(vec4_fp32{
                v1_f[0] - gam_hi[0] * u_hi_c[0], v1_f[1] - gam_hi[1] * u_hi_c[1],
                v1_f[2] - gam_hi[2] * u_hi_c[2], v1_f[3] - gam_hi[3] * u_hi_c[3]});

            vec4_bf16 z00{}, z10{}, z11{};
            __builtin_memcpy(&z00, &lds.z_lds[0][fz_off], 8u);
            __builtin_memcpy(&z10, &lds.z_lds[1][fz_off], 8u);
            __builtin_memcpy(&z11, &lds.z_lds[2][fz_off], 8u);
            const vec4_fp32 del_lo_j{
                lds.delta[g], lds.delta[g + 4], lds.delta[g + 8], lds.delta[g + 12]};
            const vec4_fp32 del_hi_j{
                lds.delta[16 + g], lds.delta[20 + g], lds.delta[24 + g], lds.delta[28 + g]};
            const float sc = args.scale;
            const vec4_fp32 sg_lo_j{
                sc * lds.gamma[g], sc * lds.gamma[g + 4], sc * lds.gamma[g + 8], sc * lds.gamma[g + 12]};
            const vec4_fp32 sg_hi_j{
                sc * lds.gamma[16 + g], sc * lds.gamma[20 + g], sc * lds.gamma[24 + g], sc * lds.gamma[28 + g]};

            const vec4_fp32 yt_lo = prim::mmac_f32_16x16x16_bf16(
                w_lo_b, f00, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
            vec4_fp32 yt_hi = prim::mmac_f32_16x16x16_bf16(
                w_lo_b, f10, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
            yt_hi = prim::mmac_f32_16x16x16_bf16(w_hi_b, f11, yt_hi);

            vec4_bf16 yt_lo_b, yt_hi_b, vn_lo_b, vn_hi_b;
            detail::jump_2x_f32x4_to_contig_bf16x4(yt_lo, yt_hi, r, g, yt_lo_b, yt_hi_b);
            prim::wait_lgkmcnt<0>();
            detail::jump_2x_f32x4_to_contig_bf16x4(
                vec4_fp32{yt_lo[0] * del_lo_j[0], yt_lo[1] * del_lo_j[1], yt_lo[2] * del_lo_j[2], yt_lo[3] * del_lo_j[3]},
                vec4_fp32{yt_hi[0] * del_hi_j[0], yt_hi[1] * del_hi_j[1], yt_hi[2] * del_hi_j[2], yt_hi[3] * del_hi_j[3]},
                r, g, vn_lo_b, vn_hi_b);

            oht_lo = vec4_fp32{
                oht_lo[0] * sg_lo_j[0], oht_lo[1] * sg_lo_j[1],
                oht_lo[2] * sg_lo_j[2], oht_lo[3] * sg_lo_j[3]};
            oht_hi = vec4_fp32{
                oht_hi[0] * sg_hi_j[0], oht_hi[1] * sg_hi_j[1],
                oht_hi[2] * sg_hi_j[2], oht_hi[3] * sg_hi_j[3]};
            oht_lo = prim::mmac_f32_16x16x16_bf16(yt_lo_b, z00, oht_lo);
            oht_hi = prim::mmac_f32_16x16x16_bf16(yt_lo_b, z10, oht_hi);
            oht_hi = prim::mmac_f32_16x16x16_bf16(yt_hi_b, z11, oht_hi);

            vec4_bf16 ot_lo_b, ot_hi_b;
            detail::jump_2x_f32x4_to_contig_bf16x4(oht_lo, oht_hi, r, g, ot_lo_b, ot_hi_b);
            {
                std::uint16_t* o_priv = lds.qvo.v_t[wave];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int t_p0 = (j << 2) | g;
                    o_priv[t_p0 * 16 + r] = ot_lo_b[j];
                    o_priv[(16 + t_p0) * 16 + r] = ot_hi_b[j];
                }
                prim::wait_lgkmcnt<0>();
                const int l4 = no_licm_i32(lane);
                const int p_row = l4 >> 1;
                const int half_o = l4 & 1;
                vec4_uint ov{};
                __builtin_memcpy(&ov, &o_priv[p_row * 16 + half_o * 8], 16u);
                prim::wait_lgkmcnt<0>();
                const int row_o = (p_row & 16) | ((p_row & 3) << 2) | ((p_row >> 2) & 3);
                if (row_o < valid_rows) {
                    const std::int64_t o_off =
                        ((tok0 + row_o) * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv)) * 128LL +
                        v_base + wave * 16 + half_o * 8;
                    *detail::as_global_mut<vec4_uint>(args.o_ptr + o_off) = ov;
                }
            }

            if (lc + 1 < num_chunks) {
                const int l4 = no_licm_i32(lane);
                const std::int64_t tok_nxt = tok0 + 32LL;
                const std::int64_t rem_nxt = tok_end - tok_nxt;
                const int valid_nxt = (rem_nxt < 32LL) ? static_cast<int>(rem_nxt) : 32;
                const int blk8_n = l4 & 15;
                const int r_in_4 = l4 >> 4;
                const int row0_n = wave * 8 + r_in_4;
                const int row1_n = wave * 8 + 4 + r_in_4;
                const int hq_n = prim::readfirstlane(lds.epilogue_meta[6]);
                const int k_stride = prim::readfirstlane(lds.epilogue_meta[3]);
                const int q_stride = prim::readfirstlane(lds.epilogue_meta[4]);
                k_pref0 = vec4_uint{0u, 0u, 0u, 0u};
                k_pref1 = vec4_uint{0u, 0u, 0u, 0u};
                q_pref0 = vec4_uint{0u, 0u, 0u, 0u};
                q_pref1 = vec4_uint{0u, 0u, 0u, 0u};
                if (row0_n < valid_nxt) {
                    k_pref0 = *detail::as_global_const<vec4_uint>(
                        args.k_ptr + (tok_nxt + row0_n) * static_cast<std::int64_t>(k_stride) +
                        static_cast<std::int64_t>(hq_n) * 128LL + blk8_n * 8);
                    q_pref0 = *detail::as_global_const<vec4_uint>(
                        args.q_ptr + (tok_nxt + row0_n) * static_cast<std::int64_t>(q_stride) +
                        static_cast<std::int64_t>(hq_n) * 128LL + blk8_n * 8);
                }
                if (row1_n < valid_nxt) {
                    k_pref1 = *detail::as_global_const<vec4_uint>(
                        args.k_ptr + (tok_nxt + row1_n) * static_cast<std::int64_t>(k_stride) +
                        static_cast<std::int64_t>(hq_n) * 128LL + blk8_n * 8);
                    q_pref1 = *detail::as_global_const<vec4_uint>(
                        args.q_ptr + (tok_nxt + row1_n) * static_cast<std::int64_t>(q_stride) +
                        static_cast<std::int64_t>(hq_n) * 128LL + blk8_n * 8);
                }
                if (wave == 0) {
                    g_raw_pref = 0.0F;
                    b_raw_pref = 0.0F;
                    if (l4 < valid_nxt) {
                        const std::int64_t off = static_cast<std::int64_t>(l4) * static_cast<std::int64_t>(nvh);
                        g_raw_pref = detail::as_global_const<float>(
                            args.g_ptr + tok_nxt * static_cast<std::int64_t>(nvh) + hv)[off];
                        b_raw_pref = detail::as_global_const<float>(
                            args.beta_ptr + tok_nxt * static_cast<std::int64_t>(nvh) + hv)[off];
                    }
                }
            }

            const float gamma_last = lds.gamma[valid_rows - 1];
            vec4_bf16 k_lo_cur = read_b64_swiz32(lds.k_t[0], 0, r, g);
            vec4_bf16 k_hi_cur = read_b64_swiz32(lds.k_t[0], 0, r, 4 + g);
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                ht_reg[kt] = vec4_fp32{
                    ht_reg[kt][0] * gamma_last, ht_reg[kt][1] * gamma_last,
                    ht_reg[kt][2] * gamma_last, ht_reg[kt][3] * gamma_last};
            }
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                vec4_bf16 k_lo_nxt{}, k_hi_nxt{};
                if (kt + 1 < 8) {
                    k_lo_nxt = read_b64_swiz32(lds.k_t[kt + 1], kt + 1, r, g);
                    k_hi_nxt = read_b64_swiz32(lds.k_t[kt + 1], kt + 1, r, 4 + g);
                    prim::wait_lgkmcnt<2>();
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                ht_reg[kt] = prim::mmac_f32_16x16x16_bf16(vn_lo_b, k_lo_cur, ht_reg[kt]);
                ht_reg[kt] = prim::mmac_f32_16x16x16_bf16(vn_hi_b, k_hi_cur, ht_reg[kt]);
                k_lo_cur = k_lo_nxt;
                k_hi_cur = k_hi_nxt;
            }
            prim::s_barrier();
        }

        const int epi_write_ht = prim::readfirstlane(lds.epilogue_meta[1]);
        if (epi_write_ht != 0 && args.ht_ptr != nullptr) {
            const int epi_raw_seq = prim::readfirstlane(lds.epilogue_meta[0]);
            const int epi_svf = prim::readfirstlane(lds.epilogue_meta[2]);
            const bool ht_bf16 = (args.paged.state_flags & kFwdStateFlagHtBf16) != 0;
            const std::int64_t ht_off = detail::resolve_state_elem_offset(
                args.ht_ptr, epi_raw_seq, hv, nvh, args.paged, kFwdStateFlagPagedHt);
            store_htreg_to_state_936(ht_reg, args.ht_ptr, ht_off, ht_bf16, epi_svf, v_base, wave, r, g);
        }
        return;
    } else
#endif
    {
    __shared__ ChunkHoLds lds;

        if (tid == 0) {
            lds.epilogue_meta[0] = raw_seq;
            lds.epilogue_meta[1] = write_ht ? 1 : 0;
            lds.epilogue_meta[2] = prim::readfirstlane(args.state_v_first);
            lds.epilogue_meta[3] = v_base;
            lds.epilogue_meta[4] = prim::readfirstlane(args.k_stride_elems);
            lds.epilogue_meta[5] = prim::readfirstlane(args.q_stride_elems);
            lds.epilogue_meta[6] = prim::readfirstlane(args.v_stride_elems);
            lds.epilogue_meta[7] = hq;
        }
        prim::wait_lgkmcnt<0, true>();

        // Load initial state into register-resident FP32 H_reg[2][4] (32 VGPRs/thread).
        vec4_fp32 h_reg[2][kVSubTiles];
        {
            const int svf = prim::readfirstlane(lds.epilogue_meta[2]);
            if (cp_en != 0) {
                const std::int64_t seg_h0_off =
                    (static_cast<std::int64_t>(owner) * static_cast<std::int64_t>(nvh) +
                     static_cast<std::int64_t>(hv)) * 16384LL;
                load_state_to_hreg(h_reg, args.cp.segment_h0, seg_h0_off, false, svf, v_base, wave, r, g);
            } else {
                const bool init_bf16 = (args.paged.state_flags & kFwdStateFlagInitBf16) != 0;
                const std::int64_t init_off = detail::resolve_state_elem_offset(
                    args.initial_state_ptr, prim::readfirstlane(lds.epilogue_meta[0]),
                    hv, nvh, args.paged, kFwdStateFlagPagedInit);
                load_state_to_hreg(h_reg, args.initial_state_ptr, init_off, init_bf16, svf, v_base, wave, r, g);
            }
        }

        const int num_chunks = prim::readfirstlane(static_cast<int>(chunk_end - chunk_beg));

#pragma unroll 1
        for (int lc = 0; lc < num_chunks; ++lc) {
            const std::int64_t chunk_id = chunk_beg + static_cast<std::int64_t>(lc);
            const std::int64_t tok0 = tok_beg + static_cast<std::int64_t>(lc) * 32LL;
            const std::int64_t rem = tok_end - tok0;
            const int valid_rows = (rem < 32LL) ? static_cast<int>(rem) : 32;

            std::uint16_t* h_out_chunk = nullptr;
            int svf_h = 0;
            if constexpr (HasOutH) {
                svf_h = prim::readfirstlane(lds.epilogue_meta[2]);
                std::uint16_t* hp = lds_read_uniform_ptr(args.h_ptr);
                h_out_chunk = hp + (chunk_id * static_cast<std::int64_t>(nvh) + hv) * 16384LL;
            }

            // ----------------------------------------------------------------
            // Step 1: Load K_lds, Ctrl_lds, prefetch Q_half0, and stage FULL H (all 4 waves!)
            // ----------------------------------------------------------------
            const int hq_loc = prim::readfirstlane(lds.epilogue_meta[7]);
            const int row = wr * 16 + r;
            const bool row_valid = (row < valid_rows);
            {
                const int k_stride = prim::readfirstlane(lds.epilogue_meta[4]);
                const std::uint16_t* k_chunk =
                    lds_read_uniform_ptr(args.k_ptr) + tok0 * static_cast<std::int64_t>(k_stride) +
                    static_cast<std::int64_t>(hq_loc) * 128LL;
                load_k_chunk_to_lds<FuseL2Norm>(
                    lds.k_lds, k_chunk, k_stride, valid_rows, args.l2norm_eps, wave, lane);
            }
            if (wave == 0) {
                load_ctrl_to_lds(
                    lds.ctrl,
                    lds_read_uniform_ptr(args.g_ptr) + tok0 * static_cast<std::int64_t>(nvh) + hv,
                    lds_read_uniform_ptr(args.beta_ptr) + tok0 * static_cast<std::int64_t>(nvh) + hv,
                    nvh, valid_rows, lane);
            }
            const int q_stride = prim::readfirstlane(lds.epilogue_meta[5]);
            const std::uint16_t* q_row_ptr =
                lds_read_uniform_ptr(args.q_ptr) + (tok0 + row) * static_cast<std::int64_t>(q_stride) +
                static_cast<std::int64_t>(hq_loc) * 128LL;
            vec4_bf16 q_lo[4] = {
                vec4_bf16{0u, 0u, 0u, 0u}, vec4_bf16{0u, 0u, 0u, 0u},
                vec4_bf16{0u, 0u, 0u, 0u}, vec4_bf16{0u, 0u, 0u, 0u}};
            if (row_valid) {
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    __builtin_memcpy(&q_lo[kt], q_row_ptr + kt * 16 + g * 4, 8u);
                }
            }
            stage_h_full(lds.work.h_full, h_reg, wave, r, g);
            prim::wait_vmcnt<0>();
            prim::wait_lgkmcnt<0, true>();
            if constexpr (HasOutH) {
                export_h_full_from_lds(lds.work.h_full, h_out_chunk, svf_h, v_base, tid);
            }

            // ----------------------------------------------------------------
            // Step 2: Fused Phase 1 (k = 0..127, 0 barriers!): U = K @ H AND OH = Q @ H
            // ----------------------------------------------------------------
            vec4_bf16 q_hi[4] = {
                vec4_bf16{0u, 0u, 0u, 0u}, vec4_bf16{0u, 0u, 0u, 0u},
                vec4_bf16{0u, 0u, 0u, 0u}, vec4_bf16{0u, 0u, 0u, 0u}};
            vec4_bf16 v0_b{0u, 0u, 0u, 0u};
            vec4_bf16 v1_b{0u, 0u, 0u, 0u};
            if (row_valid) {
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    __builtin_memcpy(&q_hi[kt], q_row_ptr + 64 + kt * 16 + g * 4, 8u);
                }
                const int v_stride = prim::readfirstlane(lds.epilogue_meta[6]);
                const std::uint16_t* v_row =
                    lds_read_uniform_ptr(args.v_ptr) + (tok0 + row) * static_cast<std::int64_t>(v_stride) +
                    static_cast<std::int64_t>(hv) * 128LL + v_base + wc * 32;
                __builtin_memcpy(&v0_b, v_row + g * 4, 8u);
                __builtin_memcpy(&v1_b, v_row + 16 + g * 4, 8u);
            }

            vec4_fp32 u0{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 u1{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 oh0{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 oh1{0.0F, 0.0F, 0.0F, 0.0F};

            {
                vec4_bf16 k_cur{};
                __builtin_memcpy(&k_cur, &lds.k_lds[wr][swiz128_blk4(r, g) * 4u], 8u);
                Bf16x8 h_cur = read_m32x16_swiz64(lds.work.h_full[0], wc, lane);
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    vec4_bf16 k_nxt{};
                    Bf16x8 h_nxt{};
                    if (kt + 1 < 8) {
                        __builtin_memcpy(
                            &k_nxt, &lds.k_lds[wr][swiz128_blk4(r, (kt + 1) * 4 + g) * 4u], 8u);
                        h_nxt = read_m32x16_swiz64(lds.work.h_full[kt + 1], wc, lane);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    const vec4_bf16 q_cur = (kt < 4) ? q_lo[kt] : q_hi[kt - 4];
                    u0 = detail::prefill_mmac_bf16(k_cur, h_cur.b16x4[0], u0);
                    u1 = detail::prefill_mmac_bf16(k_cur, h_cur.b16x4[1], u1);
                    oh0 = detail::prefill_mmac_bf16(q_cur, h_cur.b16x4[0], oh0);
                    oh1 = detail::prefill_mmac_bf16(q_cur, h_cur.b16x4[1], oh1);
                    k_cur = k_nxt;
                    h_cur = h_nxt;
                }
            }

            float q_inv = 1.0F;
            if constexpr (FuseL2Norm) {
                float q_ss = 0.0F;
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    const vec4_fp32 ql = detail::unpack_bf16x4_f32(q_lo[kt]);
                    const vec4_fp32 qh = detail::unpack_bf16x4_f32(q_hi[kt]);
                    q_ss += ql[0] * ql[0] + ql[1] * ql[1] + ql[2] * ql[2] + ql[3] * ql[3] +
                            qh[0] * qh[0] + qh[1] * qh[1] + qh[2] * qh[2] + qh[3] * qh[3];
                }
                q_ss += prim::shfl_swap_f32<16>(q_ss);
                q_ss += prim::shfl_xor_f32(q_ss, 32);
                q_inv = prim::fast_rsqrtf(q_ss + args.l2norm_eps);
            }

            const vec4_fp32 u0_c = detail::jump_to_contig_f32x4(u0, r, g);
            const vec4_fp32 u1_c = detail::jump_to_contig_f32x4(u1, r, g);
            const float gam_r = lds.ctrl.gamma[row];
            const vec4_fp32 v0_f = detail::unpack_bf16x4_f32(v0_b);
            const vec4_fp32 v1_f = detail::unpack_bf16x4_f32(v1_b);
            vec4_bf16 w0_b{0u, 0u, 0u, 0u};
            vec4_bf16 w1_b{0u, 0u, 0u, 0u};
            if (row_valid) {
                w0_b = detail::pack_f32x4_bf16_rne(vec4_fp32{
                    v0_f[0] - gam_r * u0_c[0], v0_f[1] - gam_r * u0_c[1],
                    v0_f[2] - gam_r * u0_c[2], v0_f[3] - gam_r * u0_c[3]});
                w1_b = detail::pack_f32x4_bf16_rne(vec4_fp32{
                    v1_f[0] - gam_r * u1_c[0], v1_f[1] - gam_r * u1_c[1],
                    v1_f[2] - gam_r * u1_c[2], v1_f[3] - gam_r * u1_c[3]});
            }
            const unsigned yw_o0 = swiz64_blk4(r, wc * 8 + g) * 4u;
            const unsigned yw_o1 = swiz64_blk4(r, wc * 8 + 4 + g) * 4u;
            // Wait until all waves finish reading h_full before writing aliased yw.w_vn_lds.
            prim::s_barrier();
            __builtin_memcpy(&lds.work.yw.w_vn_lds[wr][yw_o0], &w0_b, 8u);
            __builtin_memcpy(&lds.work.yw.w_vn_lds[wr][yw_o1], &w1_b, 8u);
            prim::wait_lgkmcnt<0, true>();

            // ----------------------------------------------------------------
            // Step 5: Compute F and Z sharing ONE exp2f(g_r - g_c) pass, then Y = F @ W -> y_lds
            // ----------------------------------------------------------------
            const float g_r = lds.ctrl.g_l2[row];
            const float scale = args.scale;
            vec4_bf16 f0_b{0u, 0u, 0u, 0u};
            vec4_bf16 f1_b{0u, 0u, 0u, 0u};
            vec4_bf16 z0_b{0u, 0u, 0u, 0u};
            vec4_bf16 z1_b{0u, 0u, 0u, 0u};
            if (row_valid) {
                const std::uint16_t* a_row =
                    lds_read_uniform_ptr(args.a_ptr) +
                    ((tok0 + row) * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv)) * 32LL;
                const std::uint16_t* s_row =
                    lds_read_uniform_ptr(args.s_qk_ptr) +
                    (chunk_id * static_cast<std::int64_t>(nqh) + static_cast<std::int64_t>(hq_loc)) * 1024LL +
                    row * 32;
                vec4_bf16 a0_b{}, s0_b{};
                __builtin_memcpy(&a0_b, a_row + g * 4, 8u);
                __builtin_memcpy(&s0_b, s_row + g * 4, 8u);
                vec4_fp32 g_c0{}, b_c0{};
                __builtin_memcpy(&g_c0, &lds.ctrl.g_l2[g * 4], 16u);
                __builtin_memcpy(&b_c0, &lds.ctrl.beta[g * 4], 16u);
                const vec4_fp32 a0_f = detail::unpack_bf16x4_f32(a0_b);
                const vec4_fp32 s0_f = detail::unpack_bf16x4_f32(s0_b);
                vec4_fp32 f0_f{}, z0_f{};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = g * 4 + j;
                    const float e = (row >= col) ? detail::hw_exp2_f32(g_r - g_c0[j]) : 0.0F;
                    f0_f[j] = a0_f[j] * e * b_c0[j];
                    z0_f[j] = scale * s0_f[j] * e;
                }
                f0_b = detail::pack_f32x4_bf16_rne(f0_f);
                z0_b = detail::pack_f32x4_bf16_rne(z0_f);
                if (wr == 1) {
                    vec4_bf16 a1_b{}, s1_b{};
                    __builtin_memcpy(&a1_b, a_row + 16 + g * 4, 8u);
                    __builtin_memcpy(&s1_b, s_row + 16 + g * 4, 8u);
                    vec4_fp32 g_c1{}, b_c1{};
                    __builtin_memcpy(&g_c1, &lds.ctrl.g_l2[16 + g * 4], 16u);
                    __builtin_memcpy(&b_c1, &lds.ctrl.beta[16 + g * 4], 16u);
                    const vec4_fp32 a1_f = detail::unpack_bf16x4_f32(a1_b);
                    const vec4_fp32 s1_f = detail::unpack_bf16x4_f32(s1_b);
                    vec4_fp32 f1_f{}, z1_f{};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = 16 + g * 4 + j;
                        const float e = (row >= col) ? detail::hw_exp2_f32(g_r - g_c1[j]) : 0.0F;
                        f1_f[j] = a1_f[j] * e * b_c1[j];
                        z1_f[j] = scale * s1_f[j] * e;
                    }
                    f1_b = detail::pack_f32x4_bf16_rne(f1_f);
                    z1_b = detail::pack_f32x4_bf16_rne(z1_f);
                }
            }

            const Bf16x8 wt0 = read_m32x16_swiz64(lds.work.yw.w_vn_lds[0], wc, lane);
            Bf16x8 wt1{};
            if (wr == 1) {
                wt1 = read_m32x16_swiz64(lds.work.yw.w_vn_lds[1], wc, lane);
            }
            prim::wait_lgkmcnt<0>();
            vec4_fp32 y0 = detail::prefill_mmac_bf16(f0_b, wt0.b16x4[0], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
            vec4_fp32 y1 = detail::prefill_mmac_bf16(f0_b, wt0.b16x4[1], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
            if (wr == 1) {
                y0 = detail::prefill_mmac_bf16(f1_b, wt1.b16x4[0], y0);
                y1 = detail::prefill_mmac_bf16(f1_b, wt1.b16x4[1], y1);
            }

            const float del_r = lds.ctrl.delta[row];
            vec4_bf16 y0_b, y1_b, vn0_b, vn1_b;
            detail::jump_2x_f32x4_to_contig_bf16x4(y0, y1, r, g, y0_b, y1_b);
            detail::jump_2x_f32x4_to_contig_bf16x4(
                vec4_fp32{y0[0] * del_r, y0[1] * del_r, y0[2] * del_r, y0[3] * del_r},
                vec4_fp32{y1[0] * del_r, y1[1] * del_r, y1[2] * del_r, y1[3] * del_r},
                r, g, vn0_b, vn1_b);
            __builtin_memcpy(&lds.work.yw.y_lds[wr][yw_o0], &y0_b, 8u);
            __builtin_memcpy(&lds.work.yw.y_lds[wr][yw_o1], &y1_b, 8u);
            prim::wait_lgkmcnt<0, true>();

            // ----------------------------------------------------------------
            // Step 6: Store Vn -> w_vn_lds, AND O = scale*gamma*OH + Z @ Y -> global O
            // ----------------------------------------------------------------
            __builtin_memcpy(&lds.work.yw.w_vn_lds[wr][yw_o0], &vn0_b, 8u);
            __builtin_memcpy(&lds.work.yw.w_vn_lds[wr][yw_o1], &vn1_b, 8u);

            const float sg = scale * gam_r * q_inv;
            oh0 = vec4_fp32{oh0[0] * sg, oh0[1] * sg, oh0[2] * sg, oh0[3] * sg};
            oh1 = vec4_fp32{oh1[0] * sg, oh1[1] * sg, oh1[2] * sg, oh1[3] * sg};

            const Bf16x8 yt0 = read_m32x16_swiz64(lds.work.yw.y_lds[0], wc, lane);
            Bf16x8 yt1{};
            if (wr == 1) {
                yt1 = read_m32x16_swiz64(lds.work.yw.y_lds[1], wc, lane);
            }
            prim::wait_lgkmcnt<0>();
            oh0 = detail::prefill_mmac_bf16(z0_b, yt0.b16x4[0], oh0);
            oh1 = detail::prefill_mmac_bf16(z0_b, yt0.b16x4[1], oh1);
            if (wr == 1) {
                oh0 = detail::prefill_mmac_bf16(z1_b, yt1.b16x4[0], oh0);
                oh1 = detail::prefill_mmac_bf16(z1_b, yt1.b16x4[1], oh1);
            }

            vec4_bf16 o0_b, o1_b;
            detail::jump_2x_f32x4_to_contig_bf16x4(oh0, oh1, r, g, o0_b, o1_b);
            if (row_valid) {
                std::uint16_t* o_row =
                    lds_read_uniform_ptr(args.o_ptr) +
                    ((tok0 + row) * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv)) * 128LL +
                    v_base + wc * 32;
                __builtin_memcpy(o_row + g * 4, &o0_b, 8u);
                __builtin_memcpy(o_row + 16 + g * 4, &o1_b, 8u);
            }
            prim::wait_lgkmcnt<0, true>();

            // ----------------------------------------------------------------
            // Step 7: H = gamma_last * H + K^T @ Vn
            // ----------------------------------------------------------------
            const float gamma_last = lds.ctrl.gamma[valid_rows - 1];
            update_hreg_kt_vn(h_reg, lds.k_lds, lds.work.yw.w_vn_lds, gamma_last, wave, lane);
            prim::s_barrier();
        }

        // Store final state ht (only last segment of raw sequence when Auto-CP is active).
        const int epi_write_ht = prim::readfirstlane(lds.epilogue_meta[1]);
        if (epi_write_ht != 0 && args.ht_ptr != nullptr) {
            const int epi_raw_seq = prim::readfirstlane(lds.epilogue_meta[0]);
            const int epi_svf = prim::readfirstlane(lds.epilogue_meta[2]);
            const int epi_v_base = prim::readfirstlane(lds.epilogue_meta[3]);
            const bool ht_bf16 = (args.paged.state_flags & kFwdStateFlagHtBf16) != 0;
            const std::int64_t ht_off = detail::resolve_state_elem_offset(
                args.ht_ptr, epi_raw_seq, hv, nvh, args.paged, kFwdStateFlagPagedHt);
            store_hreg_to_state(
                h_reg, args.ht_ptr, ht_off, ht_bf16, epi_svf, epi_v_base, wave, r, g);
        }
    }
#else
    (void)in_args;
#endif
}

// ============================================================================
// Kernel 2b: Stage 2 Fused H + O Recurrence (BV=128, 8-wave/512 thr, 31.7 KiB LDS, 2 CTAs/CU = 16w/CU)
// Zero V-split duplication of K/ctrl/A/S_qk/exp2; 100% coalesced Q/K/V/O; 0.00%-conflict q_half/F/Z;
// fused in-register Q/K L2Norm; pipelined lgkmcnt<3>; O global store overlapped with Step 7 MMACs!
// ============================================================================
struct alignas(16) ChunkHoLds128 {
    std::uint16_t k_lds[2][kSwiz128TileElems];             //  8,224 B (0%-conflict XOR-swizzled [16, 128])
    union {
        std::uint16_t h_half[4][kSwiz128TileElems];        // 16,448 B (0%-conflict XOR-swizzled [16, 128])
        struct {
            std::uint16_t y_lds[2][kSwiz128TileElems];     //  8,224 B (0%-conflict XOR-swizzled [16, 128])
            std::uint16_t w_vn_lds[2][kSwiz128TileElems];  //  8,224 B (0%-conflict XOR-swizzled [16, 128])
        } yw;                                              // 16,448 B
    } work;                                                // 16,448 B
    std::uint16_t q_half[2][1024];             //  4,096 B (0.00%-conflict XOR-swizzled [16, 64] Q)
    std::uint16_t f_lds[3][256];               //  1,536 B (00, 10, 11 blocks, 0.00% bank conflict)
    std::uint16_t z_lds[3][256];               //  1,536 B (00, 10, 11 blocks, 0.00% bank conflict)
    ChunkCtrlLds ctrl;                         //    512 B
    float q_ss[32];                            //    128 B (fused Q L2Norm partial sum -> q_inv_norm)
    int epilogue_meta[8];                      //     32 B
};
static_assert(sizeof(ChunkHoLds128) <= 32768u, "Stage 2 BV=128 LDS must stay <= 32 KiB (2 CTAs/CU = 16w/CU)");

template <bool FuseL2Norm, bool UseMls938 = false>
__global__ __launch_bounds__(512, UseMls938 ? 3 : 2)
void fwd_chunk_fused_ho_bv128_gfx938_kernel(FwdChunkHoArgs in_args) {
#pragma clang fp contract(off)
#if defined(__gfx936__) || defined(__gfx938__)
    constexpr bool kFastHt = UseMls938;
    const int tid = static_cast<int>(threadIdx.x);
    const FwdChunkHoArgs& args = in_args;

    const int wave = prim::readfirstlane(tid >> 6);  // 0..7
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;
    const int wr = wave >> 2;  // 0..1 (16 token rows)
    const int wc = wave & 3;   // 0..3 (32 V cols each -> 128 total)

    const int nqh = prim::readfirstlane(args.num_query_heads);
    const int nvh = prim::readfirstlane(args.num_value_heads);
    const int gqa_ratio = prim::readfirstlane(nvh / nqh);
    const int cp_en = prim::readfirstlane(args.cp.enabled);
    const int num_owners = prim::readfirstlane(
        (cp_en != 0) ? args.cp.num_segments : args.num_sequences);
    const int hv = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int owner_rank = prim::readfirstlane(static_cast<int>(blockIdx.y));
    if (hv >= nvh || owner_rank >= num_owners) return;
    const int owner = (cp_en == 0 && args.doc_order_ptr != nullptr)
        ? prim::readfirstlane(static_cast<int>(args.doc_order_ptr[owner_rank]))
        : owner_rank;
    const int hq = prim::readfirstlane(hv / gqa_ratio);

    std::int64_t tok_beg = 0;
    std::int64_t tok_end = 0;
    std::int64_t chunk_beg = 0;
    std::int64_t chunk_end = 0;
    int raw_seq = owner;
    bool write_ht = true;

    if (cp_en != 0) {
        tok_beg = detail::readfirstlane_i64(args.cp.seg_cu_seqlens[owner]);
        tok_end = detail::readfirstlane_i64(args.cp.seg_cu_seqlens[owner + 1]);
        chunk_beg = detail::readfirstlane_i64(args.cp.seg_chunk_offsets[owner]);
        chunk_end = detail::readfirstlane_i64(args.cp.seg_chunk_offsets[owner + 1]);
        raw_seq = prim::readfirstlane(static_cast<int>(args.cp.seg_to_raw[owner]));
        const int end_seg = prim::readfirstlane(static_cast<int>(args.cp.raw_to_seg[raw_seq + 1]));
        write_ht = (owner + 1 == end_seg);
    } else if (prim::readfirstlane(args.is_varlen) != 0) {
        tok_beg = detail::readfirstlane_i64(args.cu_seqlens_ptr[owner]);
        tok_end = detail::readfirstlane_i64(args.cu_seqlens_ptr[owner + 1]);
        chunk_beg = detail::readfirstlane_i64(args.chunk_offsets_ptr[owner]);
        chunk_end = detail::readfirstlane_i64(args.chunk_offsets_ptr[owner + 1]);
    } else {
        const int nt = prim::readfirstlane(args.num_tokens);
        const std::int64_t c_per_seq = (static_cast<std::int64_t>(nt) + 31LL) >> 5;
        tok_beg = static_cast<std::int64_t>(owner) * static_cast<std::int64_t>(nt);
        tok_end = tok_beg + static_cast<std::int64_t>(nt);
        chunk_beg = static_cast<std::int64_t>(owner) * c_per_seq;
        chunk_end = chunk_beg + c_per_seq;
    }

#if defined(__gfx938__)
    if constexpr (kFastHt) {
        // ====================================================================
        // gfx938-native Software-Pipelined, 3-CTA/CU (24w/CU), H^T-Resident Engine:
        // - 20,000 B LDS (ceil_512 = 20,480 B <= 21,504 B -> 3 CTAs/CU = 24w/CU)
        // - K, Q, g, beta prefetched behind Phase 4's 16 MMACs + O stores
        // - V (direct-to-VGPR, 32B-coalesced) & A/S_qk prefetched behind Phase 2's 32 MMACs
        // - O transposed via dead 8 KiB qv.o_lds -> 0%-BC 256B-coalesced global_store_dwordx4
        // ====================================================================
        __shared__ ChunkHoLds128Mls938 lds;
        if (tid == 0) {
            lds.epilogue_meta[0] = raw_seq;
            lds.epilogue_meta[1] = write_ht ? 1 : 0;
            lds.epilogue_meta[2] = prim::readfirstlane(args.state_v_first);
            lds.epilogue_meta[3] = prim::readfirstlane(args.k_stride_elems);
            lds.epilogue_meta[4] = prim::readfirstlane(args.q_stride_elems);
            lds.epilogue_meta[5] = prim::readfirstlane(args.v_stride_elems);
            lds.epilogue_meta[6] = hq;
            lds.epilogue_meta[7] = nqh;
        }
        prim::wait_lgkmcnt<0, true>();

        vec4_fp32 ht_reg[8];
        {
            const int svf = prim::readfirstlane(lds.epilogue_meta[2]);
            if (cp_en != 0) {
                const std::int64_t seg_h0_off =
                    (static_cast<std::int64_t>(owner) * static_cast<std::int64_t>(nvh) +
                     static_cast<std::int64_t>(hv)) * 16384LL;
                load_state_to_htreg_8w_938(ht_reg, args.cp.segment_h0, seg_h0_off, false, svf, 0, wave, r, g);
            } else {
                const bool is_bf16 = (args.paged.state_flags & kFwdStateFlagInitBf16) != 0;
                const std::int64_t init_off = detail::resolve_state_elem_offset(
                    args.initial_state_ptr, prim::readfirstlane(lds.epilogue_meta[0]),
                    hv, nvh, args.paged, kFwdStateFlagPagedInit);
                load_state_to_htreg_8w_938(ht_reg, args.initial_state_ptr, init_off, is_bf16, svf, 0, wave, r, g);
            }
        }

        const int num_chunks = prim::readfirstlane(static_cast<int>(chunk_end - chunk_beg));

        // Prologue: prefetch chunk 0's g, beta (and K, Q for FuseL2Norm=true).
        // - FuseL2Norm=false: 100% hardware MLS K & Q in Phase 1 + software-pipelined 256B-coalesced V & A/S_qk
        //   hidden behind straight-line (0-branch) Phase 2's 32 MMACs + 0-barrier bpermute-coalesced O store!
        // - FuseL2Norm=true:  row-16 vec4_uint K & Q for in-register L2Norm.
        vec4_uint k_pref{0u, 0u, 0u, 0u};
        vec4_uint q_pref{0u, 0u, 0u, 0u};
        float g_raw_pref = 0.0F;
        float b_raw_pref = 0.0F;
        if (num_chunks > 0) {
            const std::int64_t rem0 = tok_end - tok_beg;
            const int valid0 = prim::readfirstlane((rem0 < 32LL) ? static_cast<int>(rem0) : 32);
            const int l0 = no_licm_i32(lane);
            if constexpr (FuseL2Norm) {
                const int hq_p = prim::readfirstlane(lds.epilogue_meta[6]);
                const int k_stride = prim::readfirstlane(lds.epilogue_meta[3]);
                const int q_stride = prim::readfirstlane(lds.epilogue_meta[4]);
                const int row0 = wave * 4 + (l0 >> 4);
                const int blk8_0 = l0 & 15;
                if (row0 < valid0) {
                    k_pref = *detail::as_global_const<vec4_uint>(
                        args.k_ptr + (tok_beg + row0) * static_cast<std::int64_t>(k_stride) +
                        static_cast<std::int64_t>(hq_p) * 128LL + blk8_0 * 8);
                    q_pref = *detail::as_global_const<vec4_uint>(
                        args.q_ptr + (tok_beg + row0) * static_cast<std::int64_t>(q_stride) +
                        static_cast<std::int64_t>(hq_p) * 128LL + blk8_0 * 8);
                }
            }
            if (wave == 0 && l0 < valid0) {
                const std::int64_t off = static_cast<std::int64_t>(l0) * static_cast<std::int64_t>(nvh);
                g_raw_pref = detail::as_global_const<float>(
                    args.g_ptr + tok_beg * static_cast<std::int64_t>(nvh) + hv)[off];
                b_raw_pref = detail::as_global_const<float>(
                    args.beta_ptr + tok_beg * static_cast<std::int64_t>(nvh) + hv)[off];
            }
        }

#pragma unroll 1
        for (int lc = 0; lc < num_chunks; ++lc) {
            const std::int64_t chunk_id = chunk_beg + static_cast<std::int64_t>(lc);
            const std::int64_t tok0 = tok_beg + static_cast<std::int64_t>(lc) * 32LL;
            const std::int64_t rem = tok_end - tok0;
            const int valid_rows = prim::readfirstlane((rem < 32LL) ? static_cast<int>(rem) : 32);

            // ----------------------------------------------------------------
            // Phase 1: K, Q, ctrl into LDS (Hardware MLS K+Q for l2=0; pipelined vec4_uint for l2=1).
            // ----------------------------------------------------------------
            {
                const int l1 = no_licm_i32(lane);
                if constexpr (!FuseL2Norm) {
                    const int hq_s1 = prim::readfirstlane(lds.epilogue_meta[6]);
                    const int k_stride = prim::readfirstlane(lds.epilogue_meta[3]);
                    const int q_stride = prim::readfirstlane(lds.epilogue_meta[4]);
                    if (valid_rows == 32) {
                        if (wave < 4) {
                            const std::uint16_t* k_tile =
                                args.k_ptr + tok0 * static_cast<std::int64_t>(k_stride) +
                                static_cast<std::int64_t>(hq_s1) * 128LL + wave * 32;
                            prim::publish_32x32_bf16_t_gfx938(lds.k_lds[wave], k_tile, k_stride);
                        } else {
                            const int qt_w = wave - 4;
                            const std::uint16_t* q_tile =
                                args.q_ptr + tok0 * static_cast<std::int64_t>(q_stride) +
                                static_cast<std::int64_t>(hq_s1) * 128LL + qt_w * 32;
                            prim::publish_32x32_bf16_matrix_gfx938(lds.qv.q_lds[qt_w], q_tile, q_stride);
                        }
                        prim::wait_vmcnt<0>();
                    } else {
                        const int row_kq = wave * 4 + (l1 >> 4);
                        const int blk8 = l1 & 15;
                        vec4_uint kv{0u, 0u, 0u, 0u}, qv{0u, 0u, 0u, 0u};
                        if (row_kq < valid_rows) {
                            kv = *detail::as_global_const<vec4_uint>(
                                args.k_ptr + (tok0 + row_kq) * static_cast<std::int64_t>(k_stride) +
                                static_cast<std::int64_t>(hq_s1) * 128LL + blk8 * 8);
                            qv = *detail::as_global_const<vec4_uint>(
                                args.q_ptr + (tok0 + row_kq) * static_cast<std::int64_t>(q_stride) +
                                static_cast<std::int64_t>(hq_s1) * 128LL + blk8 * 8);
                        }
                        prim::wait_vmcnt<0>();
                        __builtin_memcpy(&lds.k_lds[blk8 >> 2][row_kq * 32 + (blk8 & 3) * 8], &kv, 16u);
                        __builtin_memcpy(&lds.qv.q_lds[blk8 >> 2][row_kq * 32 + (blk8 & 3) * 8], &qv, 16u);
                    }
                } else {
                    const int row_kq = wave * 4 + (l1 >> 4);
                    const int blk8 = l1 & 15;
                    const int tile_idx = blk8 >> 2;
                    const int col_in_tile = (blk8 & 3) * 8;
                    prim::wait_vmcnt<0>();
                    if (row_kq < valid_rows) {
                        k_pref = detail::l2norm_bf16x8_row16(k_pref, args.l2norm_eps);
                        q_pref = detail::l2norm_bf16x8_row16(q_pref, args.l2norm_eps);
                    }
                    __builtin_memcpy(&lds.k_lds[tile_idx][row_kq * 32 + col_in_tile], &k_pref, 16u);
                    __builtin_memcpy(&lds.qv.q_lds[tile_idx][row_kq * 32 + col_in_tile], &q_pref, 16u);
                }
                if (wave == 0) {
                    const float g_l2_lane = (l1 < valid_rows) ? (g_raw_pref * detail::kLog2E) : 0.0F;
                    const float last_l2 = __int_as_float(
                        __builtin_amdgcn_readlane(__float_as_int(g_l2_lane), valid_rows - 1));
                    if (l1 < 32) {
                        lds.g_l2[l1] = g_l2_lane;
                        lds.gamma[l1] = (l1 < valid_rows) ? detail::hw_exp2_f32(g_l2_lane) : 0.0F;
                        lds.delta[l1] = (l1 < valid_rows) ? detail::hw_exp2_f32(last_l2 - g_l2_lane) : 0.0F;
                        lds.beta[l1] = (l1 < valid_rows) ? b_raw_pref : 0.0F;
                    }
                }
            }
            // Barrier #1: K, Q, ctrl are in LDS.
            prim::wait_lgkmcnt<0, true>();

            // ----------------------------------------------------------------
            // Phase 2: U = K @ H & OH = Q @ H (32 MMACs) with overlapped A/S_qk (+ V for l2=1)!
            // ----------------------------------------------------------------
            vec4_uint v_pref{0u, 0u, 0u, 0u};
            if constexpr (FuseL2Norm) {
                const int lv = no_licm_i32(lane);
                const int row_v = wave * 4 + (lv >> 4);
                const int blk8_v = lv & 15;
                if (row_v < valid_rows) {
                    const int v_stride = prim::readfirstlane(lds.epilogue_meta[5]);
                    v_pref = *detail::as_global_const<vec4_uint>(
                        args.v_ptr + (tok0 + row_v) * static_cast<std::int64_t>(v_stride) +
                        static_cast<std::int64_t>(hv) * 128LL + blk8_v * 8);
                }
            }
            vec4_bf16 ab_pref{0u, 0u, 0u, 0u};
            vec4_bf16 sb_pref{0u, 0u, 0u, 0u};
            if (wave < 3) {
                const int lf = no_licm_i32(lane);
                const int rf = lf & 15;
                const int gf = lf >> 4;
                const int row_f = ((wave == 0) ? 0 : 16) + rf;
                const int col_base = (wave == 2) ? 16 : 0;
                if (row_f < valid_rows) {
                    const int hq_fz = prim::readfirstlane(lds.epilogue_meta[6]);
                    const int nqh_loc = prim::readfirstlane(lds.epilogue_meta[7]);
                    const std::uint16_t* a_row =
                        args.a_ptr +
                        ((tok0 + row_f) * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv)) * 32LL;
                    const std::uint16_t* s_row =
                        args.s_qk_ptr +
                        (chunk_id * static_cast<std::int64_t>(nqh_loc) + static_cast<std::int64_t>(hq_fz)) * 1024LL +
                        row_f * 32;
                    ab_pref = *detail::as_global_const<vec4_bf16>(a_row + col_base + gf * 4);
                    sb_pref = *detail::as_global_const<vec4_bf16>(s_row + col_base + gf * 4);
                }
            }

            vec4_fp32 u_lo{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 u_hi{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 oh_lo{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 oh_hi{0.0F, 0.0F, 0.0F, 0.0F};
            {
                const int l2 = no_licm_i32(lane);
                const bool q_linear = FuseL2Norm || (valid_rows < 32);
                Bf16x8 k0 = read_mls_t_a_gfx938(lds.k_lds[0], 0, l2);
                Bf16x8 k1 = read_mls_t_a_gfx938(lds.k_lds[0], 1, l2);
#pragma unroll
                for (int wt = 0; wt < 4; ++wt) {
                    const vec4_bf16 h0_b = detail::pack_f32x4_bf16_rne(ht_reg[wt * 2]);
                    const vec4_bf16 h1_b = detail::pack_f32x4_bf16_rne(ht_reg[wt * 2 + 1]);
                    const Bf16x8 q0 = q_linear
                        ? read_mls_t_a_gfx938(lds.qv.q_lds[wt], 0, l2)
                        : prim::ds_read_matrix_trans_format_bf16_gfx938<0>(lds.qv.q_lds[wt]);
                    const Bf16x8 q1 = q_linear
                        ? read_mls_t_a_gfx938(lds.qv.q_lds[wt], 1, l2)
                        : prim::ds_read_matrix_trans_format_bf16_gfx938<1024>(lds.qv.q_lds[wt]);
                    prim::wait_lgkmcnt<2>();
                    u_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k0.b16x4[0], h0_b, u_lo);
                    u_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k0.b16x4[1], h1_b, u_lo);
                    u_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k1.b16x4[0], h0_b, u_hi);
                    u_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(k1.b16x4[1], h1_b, u_hi);
                    if (wt + 1 < 4) {
                        k0 = read_mls_t_a_gfx938(lds.k_lds[wt + 1], 0, l2);
                        k1 = read_mls_t_a_gfx938(lds.k_lds[wt + 1], 1, l2);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    oh_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(q0.b16x4[0], h0_b, oh_lo);
                    oh_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(q0.b16x4[1], h1_b, oh_lo);
                    oh_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(q1.b16x4[0], h0_b, oh_hi);
                    oh_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(q1.b16x4[1], h1_b, oh_hi);
                }
            }
            // Barrier #2: all waves done reading qv.q_lds; Waves 4..7 load V MLS while Waves 0..2 build F/Z!
            prim::s_barrier();
            if constexpr (!FuseL2Norm) {
                if (valid_rows == 32) {
                    if (wave >= 4) {
                        const int vt_w = wave - 4;
                        const int v_stride = prim::readfirstlane(lds.epilogue_meta[5]);
                        const std::uint16_t* v_tile =
                            args.v_ptr + tok0 * static_cast<std::int64_t>(v_stride) +
                            static_cast<std::int64_t>(hv) * 128LL + vt_w * 32;
                        prim::publish_32x32_bf16_t_gfx938(lds.qv.v_lds[vt_w], v_tile, v_stride);
                        prim::wait_vmcnt<0>();
                    }
                } else {
                    const int lv = no_licm_i32(lane);
                    const int row_v = wave * 4 + (lv >> 4);
                    const int blk8_v = lv & 15;
                    vec4_uint vv{0u, 0u, 0u, 0u};
                    if (row_v < valid_rows) {
                        const int v_stride = prim::readfirstlane(lds.epilogue_meta[5]);
                        vv = *detail::as_global_const<vec4_uint>(
                            args.v_ptr + (tok0 + row_v) * static_cast<std::int64_t>(v_stride) +
                            static_cast<std::int64_t>(hv) * 128LL + blk8_v * 8);
                    }
                    prim::wait_vmcnt<0>();
                    __builtin_memcpy(&lds.qv.v_lds[blk8_v >> 2][row_v * 32 + (blk8_v & 3) * 8], &vv, 16u);
                }
            } else {
                const int lv = no_licm_i32(lane);
                const int row_v = wave * 4 + (lv >> 4);
                const int blk8_v = lv & 15;
                prim::wait_vmcnt<0>();
                __builtin_memcpy(&lds.qv.v_lds[blk8_v >> 2][row_v * 32 + (blk8_v & 3) * 8], &v_pref, 16u);
            }
            if (wave < 3) {
                const int lf = no_licm_i32(lane);
                const int rf = lf & 15;
                const int gf = lf >> 4;
                const unsigned fz_off_w = fz_blk4(rf, gf) * 4u;
                const int row_f = ((wave == 0) ? 0 : 16) + rf;
                const int col_base = (wave == 2) ? 16 : 0;
                vec4_bf16 fb{0u, 0u, 0u, 0u};
                vec4_bf16 zb{0u, 0u, 0u, 0u};
                if constexpr (!FuseL2Norm) {
                    prim::wait_vmcnt<0>();
                }
                if (row_f < valid_rows) {
                    const float g_rf = lds.g_l2[row_f];
                    const float sc = args.scale;
                    vec4_fp32 g_c{}, b_c{};
                    __builtin_memcpy(&g_c, &lds.g_l2[col_base + gf * 4], 16u);
                    __builtin_memcpy(&b_c, &lds.beta[col_base + gf * 4], 16u);
                    const vec4_fp32 af = detail::unpack_bf16x4_f32(ab_pref);
                    const vec4_fp32 sf = detail::unpack_bf16x4_f32(sb_pref);
                    vec4_fp32 ff{}, zf{};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = col_base + gf * 4 + j;
                        const std::uint32_t m_ge = detail::mask_gt_i32(row_f, col - 1);
                        const float d = detail::f32_mask(m_ge, g_rf - g_c[j]);
                        const float e = detail::f32_mask(m_ge, detail::hw_exp2_f32(d));
                        ff[j] = af[j] * e * b_c[j];
                        zf[j] = sc * sf[j] * e;
                    }
                    fb = detail::pack_f32x4_bf16_rne(ff);
                    zb = detail::pack_f32x4_bf16_rne(zf);
                }
                __builtin_memcpy(&lds.f_lds[wave][fz_off_w], &fb, 8u);
                __builtin_memcpy(&lds.z_lds[wave][fz_off_w], &zb, 8u);
            }
            // Barrier #3: V, F, Z are in LDS!
            prim::wait_lgkmcnt<0, true>();

            // ----------------------------------------------------------------
            // Phase 3: W = V - gamma * U -> Y = F @ W -> O = scale*gamma*OH + Z @ Y
            // - FuseL2Norm=false: 0-barrier direct O store (ONLY 4 barriers/chunk, vgpr ~ 90!).
            // - FuseL2Norm=true:  256B-coalesced streaming o_lds O store overlapped with Phase 4.
            // ----------------------------------------------------------------
            vec4_bf16 vn_lo_b{}, vn_hi_b{};
            {
                const int l3 = no_licm_i32(lane);
                const int r3 = l3 & 15;
                const int g3 = l3 >> 4;
                const unsigned fz_off3 = fz_blk4(r3, g3) * 4u;
                const int v_tile_idx = wave >> 1;
                const int v_tile_sub = wave & 1;
                const Bf16x8 vt0 = ds_read_matrix_format_bf16_gfx938<0>(lds.qv.v_lds[v_tile_idx]);
                const Bf16x8 vt1 = ds_read_matrix_format_bf16_gfx938<1024>(lds.qv.v_lds[v_tile_idx]);
                vec4_fp32 gam_lo{}, gam_hi{};
                __builtin_memcpy(&gam_lo, &lds.gamma[g3 * 4], 16u);
                __builtin_memcpy(&gam_hi, &lds.gamma[16 + g3 * 4], 16u);
                vec4_bf16 f00{}, f10{}, f11{};
                __builtin_memcpy(&f00, &lds.f_lds[0][fz_off3], 8u);
                __builtin_memcpy(&f10, &lds.f_lds[1][fz_off3], 8u);
                __builtin_memcpy(&f11, &lds.f_lds[2][fz_off3], 8u);
                prim::wait_lgkmcnt<0>();

                const vec4_fp32 v0_f = detail::unpack_bf16x4_f32(
                    (v_tile_sub == 0) ? vt0.b16x4[0] : vt0.b16x4[1]);
                const vec4_fp32 v1_f = detail::unpack_bf16x4_f32(
                    (v_tile_sub == 0) ? vt1.b16x4[0] : vt1.b16x4[1]);
                const vec4_bf16 w_lo = detail::pack_f32x4_bf16_rne(vec4_fp32{
                    v0_f[0] - gam_lo[0] * u_lo[0], v0_f[1] - gam_lo[1] * u_lo[1],
                    v0_f[2] - gam_lo[2] * u_lo[2], v0_f[3] - gam_lo[3] * u_lo[3]});
                const vec4_bf16 w_hi = detail::pack_f32x4_bf16_rne(vec4_fp32{
                    v1_f[0] - gam_hi[0] * u_hi[0], v1_f[1] - gam_hi[1] * u_hi[1],
                    v1_f[2] - gam_hi[2] * u_hi[2], v1_f[3] - gam_hi[3] * u_hi[3]});

                vec4_bf16 z00{}, z10{}, z11{};
                __builtin_memcpy(&z00, &lds.z_lds[0][fz_off3], 8u);
                __builtin_memcpy(&z10, &lds.z_lds[1][fz_off3], 8u);
                __builtin_memcpy(&z11, &lds.z_lds[2][fz_off3], 8u);
                vec4_fp32 del_lo{}, del_hi{};
                __builtin_memcpy(&del_lo, &lds.delta[g3 * 4], 16u);
                __builtin_memcpy(&del_hi, &lds.delta[16 + g3 * 4], 16u);
                const float sg_lo = args.scale * lds.gamma[r3];
                const float sg_hi = args.scale * lds.gamma[16 + r3];

                const vec4_fp32 y_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(
                    f00, w_lo, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
                vec4_fp32 y_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(
                    f10, w_lo, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
                y_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 1>(f11, w_hi, y_hi);

                const vec4_bf16 y_lo_b = detail::pack_f32x4_bf16_rne(y_lo);
                const vec4_bf16 y_hi_b = detail::pack_f32x4_bf16_rne(y_hi);
                prim::wait_lgkmcnt<0>();

                vn_lo_b = detail::pack_f32x4_bf16_rne(vec4_fp32{
                    y_lo[0] * del_lo[0], y_lo[1] * del_lo[1],
                    y_lo[2] * del_lo[2], y_lo[3] * del_lo[3]});
                vn_hi_b = detail::pack_f32x4_bf16_rne(vec4_fp32{
                    y_hi[0] * del_hi[0], y_hi[1] * del_hi[1],
                    y_hi[2] * del_hi[2], y_hi[3] * del_hi[3]});

                oh_lo = vec4_fp32{oh_lo[0] * sg_lo, oh_lo[1] * sg_lo, oh_lo[2] * sg_lo, oh_lo[3] * sg_lo};
                oh_hi = vec4_fp32{oh_hi[0] * sg_hi, oh_hi[1] * sg_hi, oh_hi[2] * sg_hi, oh_hi[3] * sg_hi};
                oh_lo = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(z00, y_lo_b, oh_lo);
                oh_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(z10, y_lo_b, oh_hi);
                oh_hi = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(z11, y_hi_b, oh_hi);

                const vec4_bf16 o_lo_b = detail::pack_f32x4_bf16_rne(oh_lo);
                const vec4_bf16 o_hi_b = detail::pack_f32x4_bf16_rne(oh_hi);
                if constexpr (!FuseL2Norm) {
                    const std::int64_t o_off =
                        ((tok0 + r3) * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv)) * 128LL +
                        wave * 16 + g3 * 4;
                    if (r3 < valid_rows) {
                        *detail::as_global_mut<vec4_bf16>(args.o_ptr + o_off) = o_lo_b;
                    }
                    if (16 + r3 < valid_rows) {
                        *detail::as_global_mut<vec4_bf16>(
                            args.o_ptr + o_off + static_cast<std::int64_t>(16) * static_cast<std::int64_t>(nvh) * 128LL) = o_hi_b;
                    }
                } else {
                    prim::s_barrier();
                    const int o_col4 = wave * 4 + g3;
                    __builtin_memcpy(&lds.qv.o_lds[r3][swiz128_o938_elem_blk4(r3, o_col4)], &o_lo_b, 8u);
                    __builtin_memcpy(&lds.qv.o_lds[16 + r3][swiz128_o938_elem_blk4(16 + r3, o_col4)], &o_hi_b, 8u);
                    prim::wait_lgkmcnt<0, true>();
                }
            }

            // ----------------------------------------------------------------
            // Phase 4: Prefetch next-chunk ctrl (+ K/Q & 256B streaming O store for l2=1)
            // OVERLAPPED with 16 MMACs of H^T = gamma_last * H^T + Vn^T @ K!
            // ----------------------------------------------------------------
            {
                const int l4 = no_licm_i32(lane);
                if constexpr (FuseL2Norm) {
                    const int row_o = wave * 4 + (l4 >> 4);
                    const int blk8_o = l4 & 15;
                    vec4_uint ov{};
                    __builtin_memcpy(&ov, &lds.qv.o_lds[row_o][swiz128_o938_elem_blk8(row_o, blk8_o)], 16u);
                    prim::wait_lgkmcnt<0>();
                    if ((wave & 2) != 0) {
                        ov = vec4_uint{ov[2], ov[3], ov[0], ov[1]};
                    }
                    if (row_o < valid_rows) {
                        const std::int64_t o_off =
                            ((tok0 + row_o) * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv)) * 128LL +
                            blk8_o * 8;
                        prim::global_store_dwordx4<true>(args.o_ptr + o_off, ov);
                    }
                }
                if (lc + 1 < num_chunks) {
                    const std::int64_t tok_nxt = tok0 + 32LL;
                    const std::int64_t rem_nxt = tok_end - tok_nxt;
                    const int valid_nxt = prim::readfirstlane((rem_nxt < 32LL) ? static_cast<int>(rem_nxt) : 32);
                    if constexpr (FuseL2Norm) {
                        const int row_o = wave * 4 + (l4 >> 4);
                        const int blk8_o = l4 & 15;
                        k_pref = vec4_uint{0u, 0u, 0u, 0u};
                        q_pref = vec4_uint{0u, 0u, 0u, 0u};
                        if (row_o < valid_nxt) {
                            const int hq_n = prim::readfirstlane(lds.epilogue_meta[6]);
                            const int k_stride = prim::readfirstlane(lds.epilogue_meta[3]);
                            const int q_stride = prim::readfirstlane(lds.epilogue_meta[4]);
                            k_pref = *detail::as_global_const<vec4_uint>(
                                args.k_ptr + (tok_nxt + row_o) * static_cast<std::int64_t>(k_stride) +
                                static_cast<std::int64_t>(hq_n) * 128LL + blk8_o * 8);
                            q_pref = *detail::as_global_const<vec4_uint>(
                                args.q_ptr + (tok_nxt + row_o) * static_cast<std::int64_t>(q_stride) +
                                static_cast<std::int64_t>(hq_n) * 128LL + blk8_o * 8);
                        }
                    }
                    if (wave == 0) {
                        g_raw_pref = 0.0F;
                        b_raw_pref = 0.0F;
                        if (l4 < valid_nxt) {
                            const std::int64_t off = static_cast<std::int64_t>(l4) * static_cast<std::int64_t>(nvh);
                            g_raw_pref = detail::as_global_const<float>(
                                args.g_ptr + tok_nxt * static_cast<std::int64_t>(nvh) + hv)[off];
                            b_raw_pref = detail::as_global_const<float>(
                                args.beta_ptr + tok_nxt * static_cast<std::int64_t>(nvh) + hv)[off];
                        }
                    }
                }
            }

            const float gamma_last = lds.gamma[valid_rows - 1];
            Bf16x8 kt0_cur = ds_read_matrix_format_bf16_gfx938<0>(lds.k_lds[0]);
            Bf16x8 kt1_cur = ds_read_matrix_format_bf16_gfx938<1024>(lds.k_lds[0]);
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                ht_reg[kt] = vec4_fp32{
                    ht_reg[kt][0] * gamma_last, ht_reg[kt][1] * gamma_last,
                    ht_reg[kt][2] * gamma_last, ht_reg[kt][3] * gamma_last};
            }
#pragma unroll
            for (int wt = 0; wt < 4; ++wt) {
                Bf16x8 kt0_nxt{}, kt1_nxt{};
                if (wt + 1 < 4) {
                    kt0_nxt = ds_read_matrix_format_bf16_gfx938<0>(lds.k_lds[wt + 1]);
                    kt1_nxt = ds_read_matrix_format_bf16_gfx938<1024>(lds.k_lds[wt + 1]);
                    prim::wait_lgkmcnt<2>();
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                ht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(vn_lo_b, kt0_cur.b16x4[0], ht_reg[wt * 2]);
                ht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(vn_lo_b, kt0_cur.b16x4[1], ht_reg[wt * 2 + 1]);
                ht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(vn_hi_b, kt1_cur.b16x4[0], ht_reg[wt * 2]);
                ht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16_lit_lts_gfx938<1, 0>(vn_hi_b, kt1_cur.b16x4[1], ht_reg[wt * 2 + 1]);
                kt0_cur = kt0_nxt;
                kt1_cur = kt1_nxt;
            }
            // Barrier #4: end of chunk (all waves finished reading k_lds, o_lds, ctrl).
            prim::s_barrier();
        }

        const int epi_write_ht = prim::readfirstlane(lds.epilogue_meta[1]);
        if (epi_write_ht != 0 && args.ht_ptr != nullptr) {
            const int epi_raw_seq = prim::readfirstlane(lds.epilogue_meta[0]);
            const int epi_svf = prim::readfirstlane(lds.epilogue_meta[2]);
            const bool ht_bf16 = (args.paged.state_flags & kFwdStateFlagHtBf16) != 0;
            const std::int64_t ht_off = detail::resolve_state_elem_offset(
                args.ht_ptr, epi_raw_seq, hv, nvh, args.paged, kFwdStateFlagPagedHt);
            store_htreg_to_state_8w_938(ht_reg, args.ht_ptr, ht_off, ht_bf16, epi_svf, 0, wave, r, g);
        }
        return;
    } else
#elif defined(__gfx936__)
    if constexpr (kFastHt) {
        // ====================================================================
        // gfx936 3-CTA/CU (24w/CU) Software-Pipelined H^T-Resident Engine:
        // - 20,000 B LDS (ceil_512 = 20,480 B <= 21,504 B -> 3 CTAs/CU = 24w/CU)
        // - Zero MLS/lit_lts: swiz32 K^T/Q^T + ds_read_m32x16 + direct ds_read_b64 K
        // - ht_reg[8] stays in native jump FP32 layout (0 shuffles in Phase 4!)
        // - K, Q, g, beta prefetched behind Phase 4's 16 MMACs + O stores
        // - V (direct-to-VGPR, 32B-coalesced) & A/S_qk prefetched behind Phase 2's 32 MMACs
        // - O transposed via 0%-BC qvo.o_lds -> 256B-coalesced global_store_dwordx4
        // ====================================================================
        __shared__ ChunkHoLds128Gfx936 lds;
        if (tid == 0) {
            lds.epilogue_meta[0] = raw_seq;
            lds.epilogue_meta[1] = write_ht ? 1 : 0;
            lds.epilogue_meta[2] = prim::readfirstlane(args.state_v_first);
            lds.epilogue_meta[3] = prim::readfirstlane(args.k_stride_elems);
            lds.epilogue_meta[4] = prim::readfirstlane(args.q_stride_elems);
            lds.epilogue_meta[5] = prim::readfirstlane(args.v_stride_elems);
            lds.epilogue_meta[6] = hq;
            lds.epilogue_meta[7] = nqh;
        }
        prim::wait_lgkmcnt<0, true>();

        vec4_fp32 ht_reg[8];
        {
            const int svf = prim::readfirstlane(lds.epilogue_meta[2]);
            if (cp_en != 0) {
                const std::int64_t seg_h0_off =
                    (static_cast<std::int64_t>(owner) * static_cast<std::int64_t>(nvh) +
                     static_cast<std::int64_t>(hv)) * 16384LL;
                load_state_to_htreg_936(ht_reg, args.cp.segment_h0, seg_h0_off, false, svf, 0, wave, r, g);
            } else {
                const bool is_bf16 = (args.paged.state_flags & kFwdStateFlagInitBf16) != 0;
                const std::int64_t init_off = detail::resolve_state_elem_offset(
                    args.initial_state_ptr, prim::readfirstlane(lds.epilogue_meta[0]),
                    hv, nvh, args.paged, kFwdStateFlagPagedInit);
                load_state_to_htreg_936(ht_reg, args.initial_state_ptr, init_off, is_bf16, svf, 0, wave, r, g);
            }
        }

        const int num_chunks = prim::readfirstlane(static_cast<int>(chunk_end - chunk_beg));

        // Prologue: prefetch chunk 0's K, Q, g, beta into VGPRs.
        vec4_uint k_pref{0u, 0u, 0u, 0u};
        vec4_uint q_pref{0u, 0u, 0u, 0u};
        float g_raw_pref = 0.0F;
        float b_raw_pref = 0.0F;
        if (num_chunks > 0) {
            const int l0 = no_licm_i32(lane);
            const int row0 = wave * 4 + (l0 >> 4);
            const int blk8_0 = l0 & 15;
            const std::int64_t rem0 = tok_end - tok_beg;
            const int valid0 = (rem0 < 32LL) ? static_cast<int>(rem0) : 32;
            const int hq_p = prim::readfirstlane(lds.epilogue_meta[6]);
            if (row0 < valid0) {
                const int k_stride = prim::readfirstlane(lds.epilogue_meta[3]);
                const int q_stride = prim::readfirstlane(lds.epilogue_meta[4]);
                k_pref = *detail::as_global_const<vec4_uint>(
                    args.k_ptr + (tok_beg + row0) * static_cast<std::int64_t>(k_stride) +
                    static_cast<std::int64_t>(hq_p) * 128LL + blk8_0 * 8);
                q_pref = *detail::as_global_const<vec4_uint>(
                    args.q_ptr + (tok_beg + row0) * static_cast<std::int64_t>(q_stride) +
                    static_cast<std::int64_t>(hq_p) * 128LL + blk8_0 * 8);
            }
            if (wave == 0 && l0 < valid0) {
                const std::int64_t off = static_cast<std::int64_t>(l0) * static_cast<std::int64_t>(nvh);
                g_raw_pref = detail::as_global_const<float>(
                    args.g_ptr + tok_beg * static_cast<std::int64_t>(nvh) + hv)[off];
                b_raw_pref = detail::as_global_const<float>(
                    args.beta_ptr + tok_beg * static_cast<std::int64_t>(nvh) + hv)[off];
            }
        }

#pragma unroll 1
        for (int lc = 0; lc < num_chunks; ++lc) {
            const std::int64_t chunk_id = chunk_beg + static_cast<std::int64_t>(lc);
            const std::int64_t tok0 = tok_beg + static_cast<std::int64_t>(lc) * 32LL;
            const std::int64_t rem = tok_end - tok0;
            const int valid_rows = (rem < 32LL) ? static_cast<int>(rem) : 32;

            // ----------------------------------------------------------------
            // Phase 1: Commit prefetched K, Q UNTRANSPOSED into 0%-BC swiz128 LDS
            // (ZERO ds_bpermute transpose, ZERO bank conflicts!) + jump-order ctrl.
            // ----------------------------------------------------------------
            {
                const int l1 = no_licm_i32(lane);
                const int blk8 = l1 & 15;
                const int row_kq = wave * 4 + (l1 >> 4);
                const int t_half = row_kq >> 4;
                const int row_loc = row_kq & 15;
                prim::wait_vmcnt<0>();
                if constexpr (FuseL2Norm) {
                    if (row_kq < valid_rows) {
                        k_pref = detail::l2norm_bf16x8_row16(k_pref, args.l2norm_eps);
                        q_pref = detail::l2norm_bf16x8_row16(q_pref, args.l2norm_eps);
                    }
                }
                __builtin_memcpy(&lds.k_lds[t_half][swiz128_elem_blk8(row_loc, blk8)], &k_pref, 16u);
                if ((wave & 2) != 0) {
                    q_pref = vec4_uint{q_pref[2], q_pref[3], q_pref[0], q_pref[1]};
                }
                __builtin_memcpy(&lds.qvo.q_lds[t_half][row_loc * 128 + swiz128_o938_elem_blk8(row_loc, blk8)], &q_pref, 16u);
                if (wave == 0) {
                    const float g_l2_lane = (l1 < valid_rows) ? (g_raw_pref * detail::kLog2E) : 0.0F;
                    const float last_l2 = __int_as_float(
                        __builtin_amdgcn_readlane(__float_as_int(g_l2_lane), valid_rows - 1));
                    if (l1 < 32) {
                        const int t_j = (l1 & 16) | ((l1 & 3) << 2) | ((l1 >> 2) & 3);
                        const float gam_v = (l1 < valid_rows) ? detail::hw_exp2_f32(g_l2_lane) : 0.0F;
                        const float del_v = (l1 < valid_rows) ? detail::hw_exp2_f32(last_l2 - g_l2_lane) : 0.0F;
                        lds.g_l2[l1] = g_l2_lane;
                        lds.gamma[l1] = gam_v;
                        lds.gamma_j[t_j] = args.scale * gam_v;
                        lds.delta[t_j] = del_v;
                        lds.beta[l1] = (l1 < valid_rows) ? b_raw_pref : 0.0F;
                    }
                }
            }
            // Barrier #1: K, Q, ctrl are in LDS.
            prim::wait_lgkmcnt<0, true>();

            // ----------------------------------------------------------------
            // Phase 2: Prefetch 256B-coalesced V & A/S_qk behind 32 MMACs of
            // U^T = H^T @ K^T & OH^T = H^T @ Q^T (direct ds_read_b64, 0%-BC Q!).
            // ----------------------------------------------------------------
            vec4_uint v_pref{0u, 0u, 0u, 0u};
            {
                const int lv = no_licm_i32(lane);
                const int row_v = wave * 4 + (lv >> 4);
                const int blk8_v = lv & 15;
                if (row_v < valid_rows) {
                    const int v_stride = prim::readfirstlane(lds.epilogue_meta[5]);
                    v_pref = *detail::as_global_const<vec4_uint>(
                        args.v_ptr + (tok0 + row_v) * static_cast<std::int64_t>(v_stride) +
                        static_cast<std::int64_t>(hv) * 128LL + blk8_v * 8);
                }
            }

            vec4_bf16 ab_pref{0u, 0u, 0u, 0u};
            vec4_bf16 sb_pref{0u, 0u, 0u, 0u};
            if (wave < 3) {
                const int lf = no_licm_i32(lane);
                const int rf = lf & 15;
                const int gf = lf >> 4;
                const int row_f = ((wave == 0) ? 0 : 16) + rf;
                const int col_base = (wave == 2) ? 16 : 0;
                if (row_f < valid_rows) {
                    const int hq_fz = prim::readfirstlane(lds.epilogue_meta[6]);
                    const int nqh_loc = prim::readfirstlane(lds.epilogue_meta[7]);
                    const std::uint16_t* a_row =
                        args.a_ptr +
                        ((tok0 + row_f) * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv)) * 32LL;
                    const std::uint16_t* s_row =
                        args.s_qk_ptr +
                        (chunk_id * static_cast<std::int64_t>(nqh_loc) + static_cast<std::int64_t>(hq_fz)) * 1024LL +
                        row_f * 32;
                    ab_pref = *detail::as_global_const<vec4_bf16>(a_row + col_base + gf * 4);
                    sb_pref = *detail::as_global_const<vec4_bf16>(s_row + col_base + gf * 4);
                }
            }

            vec4_fp32 ut_lo{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 ut_hi{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 oht_lo{0.0F, 0.0F, 0.0F, 0.0F};
            vec4_fp32 oht_hi{0.0F, 0.0F, 0.0F, 0.0F};
            {
                const int l2 = no_licm_i32(lane);
                const int r2 = l2 & 15;
                const int g2 = l2 >> 4;
                vec4_bf16 k0_lo{}, k0_hi{}, k1_lo{}, k1_hi{};
                __builtin_memcpy(&k0_lo, &lds.k_lds[0][swiz128_blk4(r2, g2) * 4u], 8u);
                __builtin_memcpy(&k0_hi, &lds.k_lds[1][swiz128_blk4(r2, g2) * 4u], 8u);
                __builtin_memcpy(&k1_lo, &lds.k_lds[0][swiz128_blk4(r2, 4 + g2) * 4u], 8u);
                __builtin_memcpy(&k1_hi, &lds.k_lds[1][swiz128_blk4(r2, 4 + g2) * 4u], 8u);
#pragma unroll
                for (int wt = 0; wt < 4; ++wt) {
                    vec4_bf16 h0_b, h1_b;
                    detail::jump_2x_f32x4_to_contig_bf16x4(
                        ht_reg[wt * 2], ht_reg[wt * 2 + 1], r2, g2, h0_b, h1_b);
                    const int c0 = (wt * 2) * 4 + g2;
                    const int c1 = (wt * 2 + 1) * 4 + g2;
                    vec4_bf16 q0_lo{}, q0_hi{}, q1_lo{}, q1_hi{};
                    __builtin_memcpy(&q0_lo, &lds.qvo.q_lds[0][r2 * 128 + swiz128_o938_elem_blk4(r2, c0)], 8u);
                    __builtin_memcpy(&q0_hi, &lds.qvo.q_lds[1][r2 * 128 + swiz128_o938_elem_blk4(r2, c0)], 8u);
                    __builtin_memcpy(&q1_lo, &lds.qvo.q_lds[0][r2 * 128 + swiz128_o938_elem_blk4(r2, c1)], 8u);
                    __builtin_memcpy(&q1_hi, &lds.qvo.q_lds[1][r2 * 128 + swiz128_o938_elem_blk4(r2, c1)], 8u);
                    prim::wait_lgkmcnt<4>();
                    ut_lo = prim::mmac_f32_16x16x16_bf16(h0_b, k0_lo, ut_lo);
                    ut_lo = prim::mmac_f32_16x16x16_bf16(h1_b, k1_lo, ut_lo);
                    ut_hi = prim::mmac_f32_16x16x16_bf16(h0_b, k0_hi, ut_hi);
                    ut_hi = prim::mmac_f32_16x16x16_bf16(h1_b, k1_hi, ut_hi);
                    if (wt + 1 < 4) {
                        const int cn0 = ((wt + 1) * 2) * 4 + g2;
                        const int cn1 = ((wt + 1) * 2 + 1) * 4 + g2;
                        __builtin_memcpy(&k0_lo, &lds.k_lds[0][swiz128_blk4(r2, cn0) * 4u], 8u);
                        __builtin_memcpy(&k0_hi, &lds.k_lds[1][swiz128_blk4(r2, cn0) * 4u], 8u);
                        __builtin_memcpy(&k1_lo, &lds.k_lds[0][swiz128_blk4(r2, cn1) * 4u], 8u);
                        __builtin_memcpy(&k1_hi, &lds.k_lds[1][swiz128_blk4(r2, cn1) * 4u], 8u);
                        prim::wait_lgkmcnt<4>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    oht_lo = prim::mmac_f32_16x16x16_bf16(h0_b, q0_lo, oht_lo);
                    oht_lo = prim::mmac_f32_16x16x16_bf16(h1_b, q1_lo, oht_lo);
                    oht_hi = prim::mmac_f32_16x16x16_bf16(h0_b, q0_hi, oht_hi);
                    oht_hi = prim::mmac_f32_16x16x16_bf16(h1_b, q1_hi, oht_hi);
                }
            }
            // Barrier #2: all waves done reading qvo.q_lds; commit untransposed 0%-BC V + F/Z!
            prim::wait_vmcnt<0>();
            prim::s_barrier();
            {
                const int lv = no_licm_i32(lane);
                const int row_v = wave * 4 + (lv >> 4);
                const int blk8_v = lv & 15;
                __builtin_memcpy(&lds.qvo.v_lds[row_v >> 4][swiz128_elem_blk8(row_v & 15, blk8_v)], &v_pref, 16u);
            }
            if (wave < 3) {
                const int lf = no_licm_i32(lane);
                const int rf = lf & 15;
                const int gf = lf >> 4;
                const unsigned fz_off_w = fz_blk4(rf, gf) * 4u;
                const int row_f = ((wave == 0) ? 0 : 16) + rf;
                const int col_base = (wave == 2) ? 16 : 0;
                vec4_bf16 fb{0u, 0u, 0u, 0u};
                vec4_bf16 zb{0u, 0u, 0u, 0u};
                if (row_f < valid_rows) {
                    const float g_rf = lds.g_l2[row_f];
                    const float sc = args.scale;
                    vec4_fp32 g_c{}, b_c{};
                    __builtin_memcpy(&g_c, &lds.g_l2[col_base + gf * 4], 16u);
                    __builtin_memcpy(&b_c, &lds.beta[col_base + gf * 4], 16u);
                    const vec4_fp32 af = detail::unpack_bf16x4_f32(ab_pref);
                    const vec4_fp32 sf = detail::unpack_bf16x4_f32(sb_pref);
                    vec4_fp32 ff{}, zf{};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = col_base + gf * 4 + j;
                        const std::uint32_t m_ge = detail::mask_gt_i32(row_f, col - 1);
                        const float d = detail::f32_mask(m_ge, g_rf - g_c[j]);
                        const float e = detail::f32_mask(m_ge, detail::hw_exp2_f32(d));
                        ff[j] = af[j] * e * b_c[j];
                        zf[j] = sc * sf[j] * e;
                    }
                    fb = detail::pack_f32x4_bf16_rne(ff);
                    zb = detail::pack_f32x4_bf16_rne(zf);
                }
                __builtin_memcpy(&lds.f_lds[wave][fz_off_w], &fb, 8u);
                __builtin_memcpy(&lds.z_lds[wave][fz_off_w], &zb, 8u);
            }
            // Barrier #3: V, F, Z are in LDS!
            prim::wait_lgkmcnt<0, true>();

            // ----------------------------------------------------------------
            // Phase 3: 0%-BC ds_read_m32x16 V -> W^T -> Y^T -> O^T
            // -> 0%-BC ds_write_b32 into qvo.o_lds (256B-coalesced O store)!
            // ----------------------------------------------------------------
            vec4_bf16 vn_lo_b{}, vn_hi_b{};
            {
                const int l3 = no_licm_i32(lane);
                const int r3 = l3 & 15;
                const int g3 = l3 >> 4;
                const unsigned fz_off3 = fz_blk4(r3, g3) * 4u;
                const int v_tile_idx = wave >> 1;
                const int v_tile_sub = wave & 1;
                const Bf16x8 vt0 = read_m32x16_swiz128(lds.qvo.v_lds[0], v_tile_idx, l3);
                const Bf16x8 vt1 = read_m32x16_swiz128(lds.qvo.v_lds[1], v_tile_idx, l3);
                vec4_fp32 gam_lo{}, gam_hi{};
                __builtin_memcpy(&gam_lo, &lds.gamma[g3 * 4], 16u);
                __builtin_memcpy(&gam_hi, &lds.gamma[16 + g3 * 4], 16u);
                vec4_bf16 f00{}, f10{}, f11{};
                __builtin_memcpy(&f00, &lds.f_lds[0][fz_off3], 8u);
                __builtin_memcpy(&f10, &lds.f_lds[1][fz_off3], 8u);
                __builtin_memcpy(&f11, &lds.f_lds[2][fz_off3], 8u);
                const vec4_fp32 u_lo_c = detail::jump_to_contig_f32x4(ut_lo, r3, g3);
                const vec4_fp32 u_hi_c = detail::jump_to_contig_f32x4(ut_hi, r3, g3);
                prim::wait_lgkmcnt<0>();

                const vec4_fp32 v0_f = detail::unpack_bf16x4_f32(
                    (v_tile_sub == 0) ? vt0.b16x4[0] : vt0.b16x4[1]);
                const vec4_fp32 v1_f = detail::unpack_bf16x4_f32(
                    (v_tile_sub == 0) ? vt1.b16x4[0] : vt1.b16x4[1]);
                const vec4_bf16 w_lo_b = detail::pack_f32x4_bf16_rne(vec4_fp32{
                    v0_f[0] - gam_lo[0] * u_lo_c[0], v0_f[1] - gam_lo[1] * u_lo_c[1],
                    v0_f[2] - gam_lo[2] * u_lo_c[2], v0_f[3] - gam_lo[3] * u_lo_c[3]});
                const vec4_bf16 w_hi_b = detail::pack_f32x4_bf16_rne(vec4_fp32{
                    v1_f[0] - gam_hi[0] * u_hi_c[0], v1_f[1] - gam_hi[1] * u_hi_c[1],
                    v1_f[2] - gam_hi[2] * u_hi_c[2], v1_f[3] - gam_hi[3] * u_hi_c[3]});

                vec4_bf16 z00{}, z10{}, z11{};
                __builtin_memcpy(&z00, &lds.z_lds[0][fz_off3], 8u);
                __builtin_memcpy(&z10, &lds.z_lds[1][fz_off3], 8u);
                __builtin_memcpy(&z11, &lds.z_lds[2][fz_off3], 8u);
                vec4_fp32 del_lo_j{}, del_hi_j{}, sg_lo_j{}, sg_hi_j{};
                __builtin_memcpy(&del_lo_j, &lds.delta[g3 * 4], 16u);
                __builtin_memcpy(&del_hi_j, &lds.delta[16 + g3 * 4], 16u);
                __builtin_memcpy(&sg_lo_j, &lds.gamma_j[g3 * 4], 16u);
                __builtin_memcpy(&sg_hi_j, &lds.gamma_j[16 + g3 * 4], 16u);

                const vec4_fp32 yt_lo = prim::mmac_f32_16x16x16_bf16(
                    w_lo_b, f00, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
                vec4_fp32 yt_hi = prim::mmac_f32_16x16x16_bf16(
                    w_lo_b, f10, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
                yt_hi = prim::mmac_f32_16x16x16_bf16(w_hi_b, f11, yt_hi);

                vec4_bf16 yt_lo_b, yt_hi_b;
                detail::jump_2x_f32x4_to_contig_bf16x4(yt_lo, yt_hi, r3, g3, yt_lo_b, yt_hi_b);
                prim::wait_lgkmcnt<0>();
                detail::jump_2x_f32x4_to_contig_bf16x4(
                    vec4_fp32{yt_lo[0] * del_lo_j[0], yt_lo[1] * del_lo_j[1], yt_lo[2] * del_lo_j[2], yt_lo[3] * del_lo_j[3]},
                    vec4_fp32{yt_hi[0] * del_hi_j[0], yt_hi[1] * del_hi_j[1], yt_hi[2] * del_hi_j[2], yt_hi[3] * del_hi_j[3]},
                    r3, g3, vn_lo_b, vn_hi_b);

                oht_lo = vec4_fp32{
                    oht_lo[0] * sg_lo_j[0], oht_lo[1] * sg_lo_j[1],
                    oht_lo[2] * sg_lo_j[2], oht_lo[3] * sg_lo_j[3]};
                oht_hi = vec4_fp32{
                    oht_hi[0] * sg_hi_j[0], oht_hi[1] * sg_hi_j[1],
                    oht_hi[2] * sg_hi_j[2], oht_hi[3] * sg_hi_j[3]};
                oht_lo = prim::mmac_f32_16x16x16_bf16(yt_lo_b, z00, oht_lo);
                oht_hi = prim::mmac_f32_16x16x16_bf16(yt_lo_b, z10, oht_hi);
                oht_hi = prim::mmac_f32_16x16x16_bf16(yt_hi_b, z11, oht_hi);

                vec4_bf16 ot_lo_b, ot_hi_b;
                detail::jump_2x_f32x4_to_contig_bf16x4(oht_lo, oht_hi, r3, g3, ot_lo_b, ot_hi_b);
                prim::s_barrier();
                const int v_blk8_p = (wave * 2 + (r3 >> 3)) ^ (g3 << 1);
                const int v_pair = r3 & 6;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const std::uint32_t lo_my = static_cast<std::uint32_t>(ot_lo_b[j]);
                    const std::uint32_t lo_nb = __float_as_uint(prim::dpp_quad_swap_1_f32(__uint_as_float(lo_my)));
                    const std::uint32_t hi_my = static_cast<std::uint32_t>(ot_hi_b[j]);
                    const std::uint32_t hi_nb = __float_as_uint(prim::dpp_quad_swap_1_f32(__uint_as_float(hi_my)));
                    if ((r3 & 1) == 0) {
                        const std::uint32_t p_lo = lo_my | (lo_nb << 16);
                        const std::uint32_t p_hi = hi_my | (hi_nb << 16);
                        __builtin_memcpy(&lds.qvo.o_lds[g3 * 4 + j][v_blk8_p * 8 + v_pair], &p_lo, 4u);
                        __builtin_memcpy(&lds.qvo.o_lds[16 + g3 * 4 + j][v_blk8_p * 8 + v_pair], &p_hi, 4u);
                    }
                }
                prim::wait_lgkmcnt<0, true>();
            }

            // ----------------------------------------------------------------
            // Phase 4: 256B-coalesced O store + next-chunk K/Q/ctrl prefetch
            // OVERLAPPED with 0%-BC ds_read_m32x16 16 MMACs of H^T += Vn^T @ K!
            // ----------------------------------------------------------------
            {
                const int l4 = no_licm_i32(lane);
                const int row_o = wave * 4 + (l4 >> 4);
                const int blk8_o = l4 & 15;
                const int p_blk8 = blk8_o ^ ((wave & 3) << 1);
                vec4_uint ov{};
                __builtin_memcpy(&ov, &lds.qvo.o_lds[row_o][p_blk8 * 8], 16u);
                prim::wait_lgkmcnt<0>();
                if (row_o < valid_rows) {
                    const std::int64_t o_off =
                        ((tok0 + row_o) * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv)) * 128LL +
                        blk8_o * 8;
                    *detail::as_global_mut<vec4_uint>(args.o_ptr + o_off) = ov;
                }
                if (lc + 1 < num_chunks) {
                    const std::int64_t tok_nxt = tok0 + 32LL;
                    const std::int64_t rem_nxt = tok_end - tok_nxt;
                    const int valid_nxt = (rem_nxt < 32LL) ? static_cast<int>(rem_nxt) : 32;
                    k_pref = vec4_uint{0u, 0u, 0u, 0u};
                    q_pref = vec4_uint{0u, 0u, 0u, 0u};
                    if (row_o < valid_nxt) {
                        const int hq_n = prim::readfirstlane(lds.epilogue_meta[6]);
                        const int k_stride = prim::readfirstlane(lds.epilogue_meta[3]);
                        const int q_stride = prim::readfirstlane(lds.epilogue_meta[4]);
                        k_pref = *detail::as_global_const<vec4_uint>(
                            args.k_ptr + (tok_nxt + row_o) * static_cast<std::int64_t>(k_stride) +
                            static_cast<std::int64_t>(hq_n) * 128LL + blk8_o * 8);
                        q_pref = *detail::as_global_const<vec4_uint>(
                            args.q_ptr + (tok_nxt + row_o) * static_cast<std::int64_t>(q_stride) +
                            static_cast<std::int64_t>(hq_n) * 128LL + blk8_o * 8);
                    }
                    if (wave == 0) {
                        g_raw_pref = 0.0F;
                        b_raw_pref = 0.0F;
                        if (l4 < valid_nxt) {
                            const std::int64_t off = static_cast<std::int64_t>(l4) * static_cast<std::int64_t>(nvh);
                            g_raw_pref = detail::as_global_const<float>(
                                args.g_ptr + tok_nxt * static_cast<std::int64_t>(nvh) + hv)[off];
                            b_raw_pref = detail::as_global_const<float>(
                                args.beta_ptr + tok_nxt * static_cast<std::int64_t>(nvh) + hv)[off];
                        }
                    }
                }
            }

            {
                const int l5 = no_licm_i32(lane);
                const float gamma_last = lds.gamma[valid_rows - 1];
                Bf16x8 kt0 = read_m32x16_swiz128(lds.k_lds[0], 0, l5);
                Bf16x8 kt1 = read_m32x16_swiz128(lds.k_lds[1], 0, l5);
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    ht_reg[kt] = vec4_fp32{
                        ht_reg[kt][0] * gamma_last, ht_reg[kt][1] * gamma_last,
                        ht_reg[kt][2] * gamma_last, ht_reg[kt][3] * gamma_last};
                }
#pragma unroll
                for (int wt = 0; wt < 4; ++wt) {
                    Bf16x8 kt0_nxt{}, kt1_nxt{};
                    if (wt + 1 < 4) {
                        kt0_nxt = read_m32x16_swiz128(lds.k_lds[0], wt + 1, l5);
                        kt1_nxt = read_m32x16_swiz128(lds.k_lds[1], wt + 1, l5);
                        prim::wait_lgkmcnt<2>();
                    } else {
                        prim::wait_lgkmcnt<0>();
                    }
                    ht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16(vn_lo_b, kt0.b16x4[0], ht_reg[wt * 2]);
                    ht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16(vn_lo_b, kt0.b16x4[1], ht_reg[wt * 2 + 1]);
                    ht_reg[wt * 2]     = prim::mmac_f32_16x16x16_bf16(vn_hi_b, kt1.b16x4[0], ht_reg[wt * 2]);
                    ht_reg[wt * 2 + 1] = prim::mmac_f32_16x16x16_bf16(vn_hi_b, kt1.b16x4[1], ht_reg[wt * 2 + 1]);
                    kt0 = kt0_nxt;
                    kt1 = kt1_nxt;
                }
            }
            // Barrier #4: end of chunk (all waves finished reading k_lds, o_lds, ctrl).
            prim::s_barrier();
        }

        const int epi_write_ht = prim::readfirstlane(lds.epilogue_meta[1]);
        if (epi_write_ht != 0 && args.ht_ptr != nullptr) {
            const int epi_raw_seq = prim::readfirstlane(lds.epilogue_meta[0]);
            const int epi_svf = prim::readfirstlane(lds.epilogue_meta[2]);
            const bool ht_bf16 = (args.paged.state_flags & kFwdStateFlagHtBf16) != 0;
            const std::int64_t ht_off = detail::resolve_state_elem_offset(
                args.ht_ptr, epi_raw_seq, hv, nvh, args.paged, kFwdStateFlagPagedHt);
            store_htreg_to_state_936(ht_reg, args.ht_ptr, ht_off, ht_bf16, epi_svf, 0, wave, r, g);
        }
        return;
    } else
#endif
    {
    constexpr bool kMls = false;
    __shared__ ChunkHoLds128 lds;

    if (tid == 0) {
        lds.epilogue_meta[0] = raw_seq;
        lds.epilogue_meta[1] = write_ht ? 1 : 0;
        lds.epilogue_meta[2] = prim::readfirstlane(args.state_v_first);
        lds.epilogue_meta[3] = prim::readfirstlane(args.k_stride_elems);
        lds.epilogue_meta[4] = prim::readfirstlane(args.q_stride_elems);
        lds.epilogue_meta[5] = prim::readfirstlane(args.v_stride_elems);
        lds.epilogue_meta[6] = hq;
        lds.epilogue_meta[7] = nqh;
    }
    prim::wait_lgkmcnt<0, true>();

    // Register-resident FP32 H_reg[8] = 32 VGPRs/thread (wave owns 16 K-rows x 128 V-cols).
    vec4_fp32 h_reg[8];
    {
        const int svf = prim::readfirstlane(lds.epilogue_meta[2]);
        if (cp_en != 0) {
            const std::int64_t seg_h0_off =
                (static_cast<std::int64_t>(owner) * static_cast<std::int64_t>(nvh) +
                 static_cast<std::int64_t>(hv)) * 16384LL;
            load_state_to_hreg_8w(h_reg, args.cp.segment_h0, seg_h0_off, false, svf, wave, r, g);
        } else {
            const bool is_bf16 = (args.paged.state_flags & kFwdStateFlagInitBf16) != 0;
            const std::int64_t init_off = detail::resolve_state_elem_offset(
                args.initial_state_ptr, prim::readfirstlane(lds.epilogue_meta[0]),
                hv, nvh, args.paged, kFwdStateFlagPagedInit);
            load_state_to_hreg_8w(h_reg, args.initial_state_ptr, init_off, is_bf16, svf, wave, r, g);
        }
    }

    const int num_chunks = prim::readfirstlane(static_cast<int>(chunk_end - chunk_beg));
    const int kv_row_idx = wave * 4 + (lane >> 4);  // 0..31 (4 rows/wave)
    const int k_blk8 = lane & 15;                   // 0..15 (16 lanes x 16B = 256B coalesced!)
    const int q_c4 = lane & 15;                     // 0..15 (16 lanes x 8B = 128B coalesced!)

    // Prologue: prefetch chunk 0's K and Q_lo for non-MLS path; for kMls prefetch chunk 0's Q_lo via MLS!
    vec4_uint k_pref{0u, 0u, 0u, 0u};
    vec4_bf16 q_lo_pref{0u, 0u, 0u, 0u};
#if defined(__gfx938__)
    if constexpr (kMls) {
        if (num_chunks > 0 && (wave == 2 || wave == 3)) {
            const int qt_w = wave - 2;
            const int q_stride = prim::readfirstlane(lds.epilogue_meta[4]);
            const int hq_p = prim::readfirstlane(lds.epilogue_meta[6]);
            const std::uint16_t* q_tile =
                args.q_ptr + tok_beg * static_cast<std::int64_t>(q_stride) +
                static_cast<std::int64_t>(hq_p) * 128LL + qt_w * 32;
            prim::publish_32x32_bf16_matrix_gfx938(lds.q_half[qt_w], q_tile, q_stride);
        }
    } else
#endif
    {
        if (num_chunks > 0) {
            const int k_stride_u = prim::readfirstlane(lds.epilogue_meta[3]);
            const int q_stride_u = prim::readfirstlane(lds.epilogue_meta[4]);
            const int hq_u = prim::readfirstlane(lds.epilogue_meta[6]);
            const std::int64_t rem0 = tok_end - tok_beg;
            const int vr0 = (rem0 < 32LL) ? static_cast<int>(rem0) : 32;
            if (kv_row_idx < vr0) {
                const std::uint16_t* k0_ptr =
                    args.k_ptr + (tok_beg + kv_row_idx) * static_cast<std::int64_t>(k_stride_u) +
                    static_cast<std::int64_t>(hq_u) * 128LL + k_blk8 * 8;
                const std::uint16_t* q0_ptr =
                    args.q_ptr + (tok_beg + kv_row_idx) * static_cast<std::int64_t>(q_stride_u) +
                    static_cast<std::int64_t>(hq_u) * 128LL + q_c4 * 4;
                __builtin_memcpy(&k_pref, k0_ptr, 16u);
                __builtin_memcpy(&q_lo_pref, q0_ptr, 8u);
            }
        }
    }

    // Step 1..7 hot loop. When kMls==true, host launch strictly guarantees every chunk has 32 valid rows.
#pragma unroll 1
    for (int lc = 0; lc < num_chunks; ++lc) {
        const std::int64_t chunk_id = chunk_beg + static_cast<std::int64_t>(lc);
        const std::int64_t tok0 = tok_beg + static_cast<std::int64_t>(lc) * 32LL;
        const int valid_rows = [&]() -> int {
            if constexpr (kMls) {
                return 32;
            } else {
                const std::int64_t rem = tok_end - tok0;
                return (rem < 32LL) ? static_cast<int>(rem) : 32;
            }
        }();

        const int row = wr * 16 + r;
        const bool row_valid = kMls ? true : (row < valid_rows);

        // --------------------------------------------------------------------
        // Step 1: K_lds + Q_lo + Ctrl + stage H_half0
        // --------------------------------------------------------------------
#if defined(__gfx938__)
        if constexpr (kMls) {
            // Issue 4 parallel 32x32 BF16 MLS loads for K across waves 4..7 (Q_lo already prefetched
            // in prologue / previous chunk Step 5!) while wave 0 loads ctrl and waves 0..3 stage H_half0.
            if (wave >= 4) {
                const int kt_w = wave - 4;  // 0..3
                const int hq_s1 = prim::readfirstlane(lds.epilogue_meta[6]);
                const int k_stride = prim::readfirstlane(lds.epilogue_meta[3]);
                const std::uint16_t* k_tile =
                    args.k_ptr + tok0 * static_cast<std::int64_t>(k_stride) +
                    static_cast<std::int64_t>(hq_s1) * 128LL + kt_w * 32;
                prim::publish_32x32_bf16_t_gfx938(
                    &lds.k_lds[0][0] + kt_w * 1024, k_tile, k_stride);
            }
            if (wave == 0) {
                load_ctrl_to_lds(
                    lds.ctrl,
                    args.g_ptr + tok0 * static_cast<std::int64_t>(nvh) + hv,
                    args.beta_ptr + tok0 * static_cast<std::int64_t>(nvh) + hv,
                    nvh, 32, lane);
            }
            stage_h_half_8w<0>(lds.work.h_half, h_reg, wave, r, g);
            if (wave >= 2) {
                prim::wait_vmcnt<0>();
            }
        } else
#endif
        {
            if (wave == 4) {
                // Run ctrl on wave 4 (idle during stage_h_half_8w<0>)!
                load_ctrl_to_lds(
                    lds.ctrl,
                    args.g_ptr + tok0 * static_cast<std::int64_t>(nvh) + hv,
                    args.beta_ptr + tok0 * static_cast<std::int64_t>(nvh) + hv,
                    nvh, valid_rows, lane);
            }
            stage_h_half_8w<0>(lds.work.h_half, h_reg, wave, r, g);
            {
                vec4_uint kv = k_pref;
                if constexpr (FuseL2Norm) {
                    kv = detail::l2norm_bf16x8_row16(kv, args.l2norm_eps);
                }
                __builtin_memcpy(
                    &lds.k_lds[kv_row_idx >> 4][swiz128_elem_blk8(kv_row_idx & 15, k_blk8)],
                    &kv, 16u);
            }
            {
                vec4_bf16 qv = q_lo_pref;
                if constexpr (FuseL2Norm) {
                    const vec4_fp32 vf = detail::unpack_bf16x4_f32(qv);
                    float ss = vf[0] * vf[0] + vf[1] * vf[1] + vf[2] * vf[2] + vf[3] * vf[3];
                    ss = prim::warp_sum_16(ss);
                    if (q_c4 == 0) {
                        lds.q_ss[kv_row_idx] = ss;
                    }
                }
                __builtin_memcpy(
                    &lds.q_half[kv_row_idx >> 4][q64_blk4(kv_row_idx & 15, q_c4) * 4u],
                    &qv, 8u);
            }
        }
        prim::wait_lgkmcnt<0, true>();

        // --------------------------------------------------------------------
        // Step 2: Phase 1a (k = 0..63): pipelined U = K @ H AND OH = Q @ H
        // --------------------------------------------------------------------
        vec4_bf16 q_hi_pref{0u, 0u, 0u, 0u};
        if constexpr (!kMls) {
            if (kv_row_idx < valid_rows) {
                const int q_stride = prim::readfirstlane(lds.epilogue_meta[4]);
                const int hq_s2 = prim::readfirstlane(lds.epilogue_meta[6]);
                const std::uint16_t* q_hi_ptr =
                    args.q_ptr + (tok0 + kv_row_idx) * static_cast<std::int64_t>(q_stride) +
                    static_cast<std::int64_t>(hq_s2) * 128LL + 64 + q_c4 * 4;
                __builtin_memcpy(&q_hi_pref, q_hi_ptr, 8u);
            }
        }
        vec4_fp32 u0{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 u1{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 oh0{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 oh1{0.0F, 0.0F, 0.0F, 0.0F};
#if defined(__gfx938__)
        if constexpr (kMls) {
            const Bf16x8 kt0 = read_mls_t_a_gfx938(&lds.k_lds[0][0] + 0, wr, lane);
            const Bf16x8 qt0 = read_mls_a_gfx938(lds.q_half[0], wr);
            const Bf16x8 h0 = read_m32x16_swiz128(lds.work.h_half[0], wc, lane);
            const Bf16x8 h1 = read_m32x16_swiz128(lds.work.h_half[1], wc, lane);
            prim::wait_lgkmcnt<1>();
            u0 = detail::prefill_mmac_bf16(kt0.b16x4[0], h0.b16x4[0], u0);
            u1 = detail::prefill_mmac_bf16(kt0.b16x4[0], h0.b16x4[1], u1);
            oh0 = detail::prefill_mmac_bf16(qt0.b16x4[0], h0.b16x4[0], oh0);
            oh1 = detail::prefill_mmac_bf16(qt0.b16x4[0], h0.b16x4[1], oh1);

            const Bf16x8 kt1 = read_mls_t_a_gfx938(&lds.k_lds[0][0] + 1024, wr, lane);
            const Bf16x8 qt1 = read_mls_a_gfx938(lds.q_half[1], wr);
            const Bf16x8 h2 = read_m32x16_swiz128(lds.work.h_half[2], wc, lane);
            prim::wait_lgkmcnt<3>();
            u0 = detail::prefill_mmac_bf16(kt0.b16x4[1], h1.b16x4[0], u0);
            u1 = detail::prefill_mmac_bf16(kt0.b16x4[1], h1.b16x4[1], u1);
            oh0 = detail::prefill_mmac_bf16(qt0.b16x4[1], h1.b16x4[0], oh0);
            oh1 = detail::prefill_mmac_bf16(qt0.b16x4[1], h1.b16x4[1], oh1);

            const Bf16x8 h3 = read_m32x16_swiz128(lds.work.h_half[3], wc, lane);
            prim::wait_lgkmcnt<1>();
            u0 = detail::prefill_mmac_bf16(kt1.b16x4[0], h2.b16x4[0], u0);
            u1 = detail::prefill_mmac_bf16(kt1.b16x4[0], h2.b16x4[1], u1);
            oh0 = detail::prefill_mmac_bf16(qt1.b16x4[0], h2.b16x4[0], oh0);
            oh1 = detail::prefill_mmac_bf16(qt1.b16x4[0], h2.b16x4[1], oh1);

            prim::wait_lgkmcnt<0>();
            u0 = detail::prefill_mmac_bf16(kt1.b16x4[1], h3.b16x4[0], u0);
            u1 = detail::prefill_mmac_bf16(kt1.b16x4[1], h3.b16x4[1], u1);
            oh0 = detail::prefill_mmac_bf16(qt1.b16x4[1], h3.b16x4[0], oh0);
            oh1 = detail::prefill_mmac_bf16(qt1.b16x4[1], h3.b16x4[1], oh1);
        } else
#endif
        {
            vec4_bf16 k_cur{}, q_cur{};
            __builtin_memcpy(&k_cur, &lds.k_lds[wr][swiz128_blk4(r, g) * 4u], 8u);
            __builtin_memcpy(&q_cur, &lds.q_half[wr][q64_blk4(r, g) * 4u], 8u);
            Bf16x8 h_cur = read_m32x16_swiz128(lds.work.h_half[0], wc, lane);
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                vec4_bf16 k_nxt{}, q_nxt{};
                Bf16x8 h_nxt{};
                if (kt + 1 < 4) {
                    __builtin_memcpy(
                        &k_nxt, &lds.k_lds[wr][swiz128_blk4(r, (kt + 1) * 4 + g) * 4u], 8u);
                    __builtin_memcpy(
                        &q_nxt, &lds.q_half[wr][q64_blk4(r, (kt + 1) * 4 + g) * 4u], 8u);
                    h_nxt = read_m32x16_swiz128(lds.work.h_half[kt + 1], wc, lane);
                    prim::wait_lgkmcnt<3>();
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                u0 = detail::prefill_mmac_bf16(k_cur, h_cur.b16x4[0], u0);
                u1 = detail::prefill_mmac_bf16(k_cur, h_cur.b16x4[1], u1);
                oh0 = detail::prefill_mmac_bf16(q_cur, h_cur.b16x4[0], oh0);
                oh1 = detail::prefill_mmac_bf16(q_cur, h_cur.b16x4[1], oh1);
                k_cur = k_nxt;
                q_cur = q_nxt;
                h_cur = h_nxt;
            }
        }
        prim::s_barrier();

        // --------------------------------------------------------------------
        // Step 3: Q_hi + V prefetch; waves 4..7 stage H_half1 WHILE waves 0..2 compute F & Z!
        // --------------------------------------------------------------------
        const int v_row_idx = kv_row_idx;
        const int v_blk8 = k_blk8;
        vec4_uint v_coal{0u, 0u, 0u, 0u};
#if defined(__gfx938__)
        if constexpr (kMls) {
            if (wave == 3 || wave == 7) {
                const int qt_w = (wave == 3) ? 0 : 1;
                const int hq_s3 = prim::readfirstlane(lds.epilogue_meta[6]);
                const int q_stride = prim::readfirstlane(lds.epilogue_meta[4]);
                const std::uint16_t* q_hi_tile =
                    args.q_ptr + tok0 * static_cast<std::int64_t>(q_stride) +
                    static_cast<std::int64_t>(hq_s3) * 128LL + 64 + qt_w * 32;
                prim::publish_32x32_bf16_matrix_gfx938(lds.q_half[qt_w], q_hi_tile, q_stride);
            }
        } else
#endif
        {
            {
                vec4_bf16 qv = q_hi_pref;
                if constexpr (FuseL2Norm) {
                    const vec4_fp32 vf = detail::unpack_bf16x4_f32(qv);
                    float ss = vf[0] * vf[0] + vf[1] * vf[1] + vf[2] * vf[2] + vf[3] * vf[3];
                    ss = prim::warp_sum_16(ss);
                    if (q_c4 == 0) {
                        lds.q_ss[kv_row_idx] = prim::fast_rsqrtf(lds.q_ss[kv_row_idx] + ss + args.l2norm_eps);
                    }
                }
                __builtin_memcpy(
                    &lds.q_half[kv_row_idx >> 4][q64_blk4(kv_row_idx & 15, q_c4) * 4u],
                    &qv, 8u);
            }
            if (v_row_idx < valid_rows) {
                const int v_stride = prim::readfirstlane(lds.epilogue_meta[5]);
                const std::uint16_t* v_src =
                    args.v_ptr + (tok0 + v_row_idx) * static_cast<std::int64_t>(v_stride) +
                    static_cast<std::int64_t>(hv) * 128LL + v_blk8 * 8;
                __builtin_memcpy(&v_coal, v_src, 16u);
            }
        }
        if (wave >= 4) {
            stage_h_half_8w<1>(lds.work.h_half, h_reg, wave, r, g);
        } else if (wave < 3) {
            // Wave 0 -> (00), Wave 1 -> (10), Wave 2 -> (11): 1 block each, 0 critical-path cost!
            const int row_f = ((wave == 0) ? 0 : 16) + r;
            const int col_base = (wave == 2) ? 16 : 0;
            vec4_bf16 fb{0u, 0u, 0u, 0u};
            vec4_bf16 zb{0u, 0u, 0u, 0u};
            if (kMls || row_f < valid_rows) {
                const int hq_fz = prim::readfirstlane(lds.epilogue_meta[6]);
                const int nqh_loc = prim::readfirstlane(lds.epilogue_meta[7]);
                const std::uint16_t* a_row =
                    args.a_ptr +
                    ((tok0 + row_f) * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv)) * 32LL;
                const std::uint16_t* s_row =
                    args.s_qk_ptr +
                    (chunk_id * static_cast<std::int64_t>(nqh_loc) + static_cast<std::int64_t>(hq_fz)) * 1024LL +
                    row_f * 32;
                vec4_bf16 ab{}, sb{};
                __builtin_memcpy(&ab, a_row + col_base + g * 4, 8u);
                __builtin_memcpy(&sb, s_row + col_base + g * 4, 8u);
                const float g_rf = lds.ctrl.g_l2[row_f];
                const float sc = args.scale;
                vec4_fp32 g_c{}, b_c{};
                __builtin_memcpy(&g_c, &lds.ctrl.g_l2[col_base + g * 4], 16u);
                __builtin_memcpy(&b_c, &lds.ctrl.beta[col_base + g * 4], 16u);
                const vec4_fp32 af = detail::unpack_bf16x4_f32(ab);
                const vec4_fp32 sf = detail::unpack_bf16x4_f32(sb);
                vec4_fp32 ff{}, zf{};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = col_base + g * 4 + j;
                    const float e = (row_f >= col) ? detail::hw_exp2_f32(g_rf - g_c[j]) : 0.0F;
                    ff[j] = af[j] * e * b_c[j];
                    zf[j] = sc * sf[j] * e;
                }
                fb = detail::pack_f32x4_bf16_rne(ff);
                zb = detail::pack_f32x4_bf16_rne(zf);
            }
            const unsigned fz_off = fz_blk4(r, g) * 4u;
            __builtin_memcpy(&lds.f_lds[wave][fz_off], &fb, 8u);
            __builtin_memcpy(&lds.z_lds[wave][fz_off], &zb, 8u);
        }
#if defined(__gfx938__)
        if constexpr (kMls) {
            if (wave == 3 || wave == 7) {
                prim::wait_vmcnt<0>();
            }
        }
#endif
        prim::wait_lgkmcnt<0, true>();

        // --------------------------------------------------------------------
        // Step 4: Phase 1b (k = 64..127), coalesce V via y_lds, compute W -> yw.w_vn_lds
        // --------------------------------------------------------------------
#if defined(__gfx938__)
        if constexpr (kMls) {
            // Issue coalesced V load at start of Step 4 so it hides completely behind 16 MMACs!
            const int v_stride = prim::readfirstlane(lds.epilogue_meta[5]);
            const std::uint16_t* v_src =
                args.v_ptr + (tok0 + v_row_idx) * static_cast<std::int64_t>(v_stride) +
                static_cast<std::int64_t>(hv) * 128LL + v_blk8 * 8;
            __builtin_memcpy(&v_coal, v_src, 16u);

            const Bf16x8 kt2 = read_mls_t_a_gfx938(&lds.k_lds[0][0] + 2048, wr, lane);
            const Bf16x8 qt0 = read_mls_a_gfx938(lds.q_half[0], wr);
            const Bf16x8 h0 = read_m32x16_swiz128(lds.work.h_half[0], wc, lane);
            const Bf16x8 h1 = read_m32x16_swiz128(lds.work.h_half[1], wc, lane);
            prim::wait_lgkmcnt<1>();
            u0 = detail::prefill_mmac_bf16(kt2.b16x4[0], h0.b16x4[0], u0);
            u1 = detail::prefill_mmac_bf16(kt2.b16x4[0], h0.b16x4[1], u1);
            oh0 = detail::prefill_mmac_bf16(qt0.b16x4[0], h0.b16x4[0], oh0);
            oh1 = detail::prefill_mmac_bf16(qt0.b16x4[0], h0.b16x4[1], oh1);

            const Bf16x8 kt3 = read_mls_t_a_gfx938(&lds.k_lds[0][0] + 3072, wr, lane);
            const Bf16x8 qt1 = read_mls_a_gfx938(lds.q_half[1], wr);
            const Bf16x8 h2 = read_m32x16_swiz128(lds.work.h_half[2], wc, lane);
            prim::wait_lgkmcnt<3>();
            u0 = detail::prefill_mmac_bf16(kt2.b16x4[1], h1.b16x4[0], u0);
            u1 = detail::prefill_mmac_bf16(kt2.b16x4[1], h1.b16x4[1], u1);
            oh0 = detail::prefill_mmac_bf16(qt0.b16x4[1], h1.b16x4[0], oh0);
            oh1 = detail::prefill_mmac_bf16(qt0.b16x4[1], h1.b16x4[1], oh1);

            const Bf16x8 h3 = read_m32x16_swiz128(lds.work.h_half[3], wc, lane);
            prim::wait_lgkmcnt<1>();
            u0 = detail::prefill_mmac_bf16(kt3.b16x4[0], h2.b16x4[0], u0);
            u1 = detail::prefill_mmac_bf16(kt3.b16x4[0], h2.b16x4[1], u1);
            oh0 = detail::prefill_mmac_bf16(qt1.b16x4[0], h2.b16x4[0], oh0);
            oh1 = detail::prefill_mmac_bf16(qt1.b16x4[0], h2.b16x4[1], oh1);

            prim::wait_lgkmcnt<0>();
            u0 = detail::prefill_mmac_bf16(kt3.b16x4[1], h3.b16x4[0], u0);
            u1 = detail::prefill_mmac_bf16(kt3.b16x4[1], h3.b16x4[1], u1);
            oh0 = detail::prefill_mmac_bf16(qt1.b16x4[1], h3.b16x4[0], oh0);
            oh1 = detail::prefill_mmac_bf16(qt1.b16x4[1], h3.b16x4[1], oh1);
        } else
#endif
        {
            vec4_bf16 k_cur{}, q_cur{};
            __builtin_memcpy(&k_cur, &lds.k_lds[wr][swiz128_blk4(r, 16 + g) * 4u], 8u);
            __builtin_memcpy(&q_cur, &lds.q_half[wr][q64_blk4(r, g) * 4u], 8u);
            Bf16x8 h_cur = read_m32x16_swiz128(lds.work.h_half[0], wc, lane);
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                vec4_bf16 k_nxt{}, q_nxt{};
                Bf16x8 h_nxt{};
                if (kt + 1 < 4) {
                    __builtin_memcpy(
                        &k_nxt, &lds.k_lds[wr][swiz128_blk4(r, 16 + (kt + 1) * 4 + g) * 4u], 8u);
                    __builtin_memcpy(
                        &q_nxt, &lds.q_half[wr][q64_blk4(r, (kt + 1) * 4 + g) * 4u], 8u);
                    h_nxt = read_m32x16_swiz128(lds.work.h_half[kt + 1], wc, lane);
                    prim::wait_lgkmcnt<3>();
                } else {
                    prim::wait_lgkmcnt<0>();
                }
                u0 = detail::prefill_mmac_bf16(k_cur, h_cur.b16x4[0], u0);
                u1 = detail::prefill_mmac_bf16(k_cur, h_cur.b16x4[1], u1);
                oh0 = detail::prefill_mmac_bf16(q_cur, h_cur.b16x4[0], oh0);
                oh1 = detail::prefill_mmac_bf16(q_cur, h_cur.b16x4[1], oh1);
                k_cur = k_nxt;
                q_cur = q_nxt;
                h_cur = h_nxt;
            }
        }

        const vec4_fp32 u0_c = detail::jump_to_contig_f32x4(u0, r, g);
        const vec4_fp32 u1_c = detail::jump_to_contig_f32x4(u1, r, g);
        const float gam_r = lds.ctrl.gamma[row];
        const unsigned yw_o0 = swiz128_blk4(r, wc * 8 + g) * 4u;
        const unsigned yw_o1 = swiz128_blk4(r, wc * 8 + 4 + g) * 4u;
        prim::s_barrier();
        __builtin_memcpy(
            &lds.work.yw.y_lds[v_row_idx >> 4][swiz128_elem_blk8(v_row_idx & 15, v_blk8)],
            &v_coal, 16u);
        prim::wait_lgkmcnt<0, true>();

        vec4_bf16 v0_b{}, v1_b{};
        __builtin_memcpy(&v0_b, &lds.work.yw.y_lds[wr][yw_o0], 8u);
        __builtin_memcpy(&v1_b, &lds.work.yw.y_lds[wr][yw_o1], 8u);
        const vec4_fp32 v0_f = detail::unpack_bf16x4_f32(v0_b);
        const vec4_fp32 v1_f = detail::unpack_bf16x4_f32(v1_b);
        vec4_bf16 w0_b{0u, 0u, 0u, 0u};
        vec4_bf16 w1_b{0u, 0u, 0u, 0u};
        if (row_valid) {
            w0_b = detail::pack_f32x4_bf16_rne(vec4_fp32{
                v0_f[0] - gam_r * u0_c[0], v0_f[1] - gam_r * u0_c[1],
                v0_f[2] - gam_r * u0_c[2], v0_f[3] - gam_r * u0_c[3]});
            w1_b = detail::pack_f32x4_bf16_rne(vec4_fp32{
                v1_f[0] - gam_r * u1_c[0], v1_f[1] - gam_r * u1_c[1],
                v1_f[2] - gam_r * u1_c[2], v1_f[3] - gam_r * u1_c[3]});
        }
        __builtin_memcpy(&lds.work.yw.w_vn_lds[wr][yw_o0], &w0_b, 8u);
        __builtin_memcpy(&lds.work.yw.w_vn_lds[wr][yw_o1], &w1_b, 8u);
        prim::wait_lgkmcnt<0, true>();

        // --------------------------------------------------------------------
        // Step 5: Y = F @ W -> y_lds (reads precomputed F from 0.00%-conflict f_lds!)
        // --------------------------------------------------------------------
#if defined(__gfx938__)
        if constexpr (kMls) {
            // lds.q_half is 100% idle across Steps 5, 6, 7 -> prefetch NEXT chunk's Q_lo directly into LDS!
            if ((lc + 1 < num_chunks) && (wave == 2 || wave == 3)) {
                const int qt_w = wave - 2;
                const int hq_n = prim::readfirstlane(lds.epilogue_meta[6]);
                const int qs_n = prim::readfirstlane(lds.epilogue_meta[4]);
                const std::uint16_t* q_nxt =
                    args.q_ptr + (tok0 + 32LL) * static_cast<std::int64_t>(qs_n) +
                    static_cast<std::int64_t>(hq_n) * 128LL + qt_w * 32;
                prim::publish_32x32_bf16_matrix_gfx938(lds.q_half[qt_w], q_nxt, qs_n);
            }
        }
#endif
        const unsigned fz_off = fz_blk4(r, g) * 4u;
        vec4_bf16 f0_b{};
        __builtin_memcpy(&f0_b, &lds.f_lds[wr][fz_off], 8u);
        const Bf16x8 wt0 = read_m32x16_swiz128(lds.work.yw.w_vn_lds[0], wc, lane);
        vec4_bf16 f1_b{};
        Bf16x8 wt1{};
        if (wr == 1) {
            __builtin_memcpy(&f1_b, &lds.f_lds[2][fz_off], 8u);
            wt1 = read_m32x16_swiz128(lds.work.yw.w_vn_lds[1], wc, lane);
        }
        prim::wait_lgkmcnt<0>();
        vec4_fp32 y0 = detail::prefill_mmac_bf16(f0_b, wt0.b16x4[0], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
        vec4_fp32 y1 = detail::prefill_mmac_bf16(f0_b, wt0.b16x4[1], vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
        if (wr == 1) {
            y0 = detail::prefill_mmac_bf16(f1_b, wt1.b16x4[0], y0);
            y1 = detail::prefill_mmac_bf16(f1_b, wt1.b16x4[1], y1);
        }

        const float del_r = lds.ctrl.delta[row];
        vec4_bf16 y0_b, y1_b, vn0_b, vn1_b;
        detail::jump_2x_f32x4_to_contig_bf16x4(y0, y1, r, g, y0_b, y1_b);
        detail::jump_2x_f32x4_to_contig_bf16x4(
            vec4_fp32{y0[0] * del_r, y0[1] * del_r, y0[2] * del_r, y0[3] * del_r},
            vec4_fp32{y1[0] * del_r, y1[1] * del_r, y1[2] * del_r, y1[3] * del_r},
            r, g, vn0_b, vn1_b);
        __builtin_memcpy(&lds.work.yw.y_lds[wr][yw_o0], &y0_b, 8u);
        __builtin_memcpy(&lds.work.yw.y_lds[wr][yw_o1], &y1_b, 8u);
        prim::wait_lgkmcnt<0, true>();

        // --------------------------------------------------------------------
        // Step 6: Vn -> w_vn_lds, AND O = scale*gamma*q_inv*OH + Z @ Y -> overlap O store w/ Step 7!
        // --------------------------------------------------------------------
        __builtin_memcpy(&lds.work.yw.w_vn_lds[wr][yw_o0], &vn0_b, 8u);
        __builtin_memcpy(&lds.work.yw.w_vn_lds[wr][yw_o1], &vn1_b, 8u);

        const float q_inv = FuseL2Norm ? lds.q_ss[row] : 1.0F;
        const float sg = args.scale * gam_r * q_inv;
        oh0 = vec4_fp32{oh0[0] * sg, oh0[1] * sg, oh0[2] * sg, oh0[3] * sg};
        oh1 = vec4_fp32{oh1[0] * sg, oh1[1] * sg, oh1[2] * sg, oh1[3] * sg};

        vec4_bf16 z0_b{};
        __builtin_memcpy(&z0_b, &lds.z_lds[wr][fz_off], 8u);
        const Bf16x8 yt0 = read_m32x16_swiz128(lds.work.yw.y_lds[0], wc, lane);
        vec4_bf16 z1_b{};
        Bf16x8 yt1{};
        if (wr == 1) {
            __builtin_memcpy(&z1_b, &lds.z_lds[2][fz_off], 8u);
            yt1 = read_m32x16_swiz128(lds.work.yw.y_lds[1], wc, lane);
        }
        prim::wait_lgkmcnt<0>();
        oh0 = detail::prefill_mmac_bf16(z0_b, yt0.b16x4[0], oh0);
        oh1 = detail::prefill_mmac_bf16(z0_b, yt0.b16x4[1], oh1);
        if (wr == 1) {
            oh0 = detail::prefill_mmac_bf16(z1_b, yt1.b16x4[0], oh0);
            oh1 = detail::prefill_mmac_bf16(z1_b, yt1.b16x4[1], oh1);
        }

        vec4_bf16 o0_b, o1_b;
        detail::jump_2x_f32x4_to_contig_bf16x4(oh0, oh1, r, g, o0_b, o1_b);
        // Barrier drains y_lds reads AND w_vn_lds Vn writes so Step 7 can start immediately!
        prim::wait_lgkmcnt<0, true>();

        // --------------------------------------------------------------------
        // Step 7: H = gamma_last * H + K^T @ Vn, overlapping coalesced O staging + global store!
        // --------------------------------------------------------------------
        __builtin_memcpy(&lds.work.yw.y_lds[wr][yw_o0], &o0_b, 8u);
        __builtin_memcpy(&lds.work.yw.y_lds[wr][yw_o1], &o1_b, 8u);

        const float gamma_last = lds.ctrl.gamma[valid_rows - 1];
        const int kb_h = wave >> 1;   // 0..3
        const int ks_h = wave & 1;    // 0..1
#if defined(__gfx938__)
        Bf16x8 kt0{};
        if constexpr (kMls) {
            kt0 = ds_read_matrix_format_bf16_gfx938<0>(&lds.k_lds[0][0] + kb_h * 1024);
        } else {
            kt0 = read_m32x16_swiz128(lds.k_lds[0], kb_h, lane);
        }
#else
        const Bf16x8 kt0 = read_m32x16_swiz128(lds.k_lds[0], kb_h, lane);
#endif
        const Bf16x8 vn0_0 = read_m32x16_swiz128(lds.work.yw.w_vn_lds[0], 0, lane);
        const Bf16x8 vn1_0 = read_m32x16_swiz128(lds.work.yw.w_vn_lds[0], 1, lane);
        const Bf16x8 vn2_0 = read_m32x16_swiz128(lds.work.yw.w_vn_lds[0], 2, lane);
        const Bf16x8 vn3_0 = read_m32x16_swiz128(lds.work.yw.w_vn_lds[0], 3, lane);
#pragma unroll
        for (int vs = 0; vs < 8; ++vs) {
            h_reg[vs] = vec4_fp32{
                h_reg[vs][0] * gamma_last, h_reg[vs][1] * gamma_last,
                h_reg[vs][2] * gamma_last, h_reg[vs][3] * gamma_last};
        }
#if defined(__gfx938__)
        Bf16x8 kt1{};
        if constexpr (kMls) {
            kt1 = ds_read_matrix_format_bf16_gfx938<1024>(&lds.k_lds[0][0] + kb_h * 1024);
        } else {
            kt1 = read_m32x16_swiz128(lds.k_lds[1], kb_h, lane);
        }
#else
        const Bf16x8 kt1 = read_m32x16_swiz128(lds.k_lds[1], kb_h, lane);
#endif
        const Bf16x8 vn0_1 = read_m32x16_swiz128(lds.work.yw.w_vn_lds[1], 0, lane);
        const Bf16x8 vn1_1 = read_m32x16_swiz128(lds.work.yw.w_vn_lds[1], 1, lane);
        const Bf16x8 vn2_1 = read_m32x16_swiz128(lds.work.yw.w_vn_lds[1], 2, lane);
        const Bf16x8 vn3_1 = read_m32x16_swiz128(lds.work.yw.w_vn_lds[1], 3, lane);
        prim::wait_lgkmcnt<5>();
        const vec4_bf16 k0_sel = (ks_h == 0) ? kt0.b16x4[0] : kt0.b16x4[1];
        h_reg[0] = detail::prefill_mmac_bf16(k0_sel, vn0_0.b16x4[0], h_reg[0]);
        h_reg[1] = detail::prefill_mmac_bf16(k0_sel, vn0_0.b16x4[1], h_reg[1]);
        h_reg[2] = detail::prefill_mmac_bf16(k0_sel, vn1_0.b16x4[0], h_reg[2]);
        h_reg[3] = detail::prefill_mmac_bf16(k0_sel, vn1_0.b16x4[1], h_reg[3]);
        h_reg[4] = detail::prefill_mmac_bf16(k0_sel, vn2_0.b16x4[0], h_reg[4]);
        h_reg[5] = detail::prefill_mmac_bf16(k0_sel, vn2_0.b16x4[1], h_reg[5]);
        h_reg[6] = detail::prefill_mmac_bf16(k0_sel, vn3_0.b16x4[0], h_reg[6]);
        h_reg[7] = detail::prefill_mmac_bf16(k0_sel, vn3_0.b16x4[1], h_reg[7]);
        prim::wait_lgkmcnt<0, true>();
        if (v_row_idx < valid_rows) {
            vec4_uint o_coal{};
            __builtin_memcpy(
                &o_coal,
                &lds.work.yw.y_lds[v_row_idx >> 4][swiz128_elem_blk8(v_row_idx & 15, v_blk8)],
                16u);
            std::uint16_t* o_dst =
                args.o_ptr +
                ((tok0 + v_row_idx) * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv)) * 128LL +
                v_blk8 * 8;
            __builtin_memcpy(o_dst, &o_coal, 16u);
        }
        // Prefetch next chunk's K and Q_lo behind the final 8 MMACs for non-MLS path!
        if constexpr (!kMls) {
            k_pref = vec4_uint{0u, 0u, 0u, 0u};
            q_lo_pref = vec4_bf16{0u, 0u, 0u, 0u};
            if (lc + 1 < num_chunks) {
                const std::int64_t nxt_tok0 = tok0 + 32LL;
                const std::int64_t nxt_rem = tok_end - nxt_tok0;
                const int nxt_vr = (nxt_rem < 32LL) ? static_cast<int>(nxt_rem) : 32;
                if (kv_row_idx < nxt_vr) {
                    const int ks_n = prim::readfirstlane(lds.epilogue_meta[3]);
                    const int qs_n = prim::readfirstlane(lds.epilogue_meta[4]);
                    const int hq_n = prim::readfirstlane(lds.epilogue_meta[6]);
                    const std::uint16_t* kn_ptr =
                        args.k_ptr + (nxt_tok0 + kv_row_idx) * static_cast<std::int64_t>(ks_n) +
                        static_cast<std::int64_t>(hq_n) * 128LL + k_blk8 * 8;
                    const std::uint16_t* qn_ptr =
                        args.q_ptr + (nxt_tok0 + kv_row_idx) * static_cast<std::int64_t>(qs_n) +
                        static_cast<std::int64_t>(hq_n) * 128LL + q_c4 * 4;
                    __builtin_memcpy(&k_pref, kn_ptr, 16u);
                    __builtin_memcpy(&q_lo_pref, qn_ptr, 8u);
                }
            }
        }
        const vec4_bf16 k1_sel = (ks_h == 0) ? kt1.b16x4[0] : kt1.b16x4[1];
        h_reg[0] = detail::prefill_mmac_bf16(k1_sel, vn0_1.b16x4[0], h_reg[0]);
        h_reg[1] = detail::prefill_mmac_bf16(k1_sel, vn0_1.b16x4[1], h_reg[1]);
        h_reg[2] = detail::prefill_mmac_bf16(k1_sel, vn1_1.b16x4[0], h_reg[2]);
        h_reg[3] = detail::prefill_mmac_bf16(k1_sel, vn1_1.b16x4[1], h_reg[3]);
        h_reg[4] = detail::prefill_mmac_bf16(k1_sel, vn2_1.b16x4[0], h_reg[4]);
        h_reg[5] = detail::prefill_mmac_bf16(k1_sel, vn2_1.b16x4[1], h_reg[5]);
        h_reg[6] = detail::prefill_mmac_bf16(k1_sel, vn3_1.b16x4[0], h_reg[6]);
        h_reg[7] = detail::prefill_mmac_bf16(k1_sel, vn3_1.b16x4[1], h_reg[7]);
        prim::s_barrier();
    }

    const int epi_write_ht = prim::readfirstlane(lds.epilogue_meta[1]);
    if (epi_write_ht != 0 && args.ht_ptr != nullptr) {
        const int epi_raw_seq = prim::readfirstlane(lds.epilogue_meta[0]);
        const int epi_svf = prim::readfirstlane(lds.epilogue_meta[2]);
        const bool ht_bf16 = (args.paged.state_flags & kFwdStateFlagHtBf16) != 0;
        const std::int64_t ht_off = detail::resolve_state_elem_offset(
            args.ht_ptr, epi_raw_seq, hv, nvh, args.paged, kFwdStateFlagPagedHt);
        store_hreg_to_state_8w(h_reg, args.ht_ptr, ht_off, ht_bf16, epi_svf, wave, r, g);
    }
    }
#else
    (void)in_args;
#endif
}

}  // namespace

std::size_t query_prefill_extra_workspace_bytes(const FwdProblem& p) {
    if (p.total_chunks <= 0 || p.num_query_heads <= 0) return 0u;
    const std::size_t chunks = static_cast<std::size_t>(p.total_chunks);
    const std::size_t nqh = static_cast<std::size_t>(p.num_query_heads);
    constexpr std::size_t kBytesPerChunkHead = 32u * 32u * 2u;  // 2,048 B
    if (chunks > std::numeric_limits<std::size_t>::max() / nqh) return 0u;
    const std::size_t items = chunks * nqh;
    if (items > std::numeric_limits<std::size_t>::max() / kBytesPerChunkHead) return 0u;
    return items * kBytesPerChunkHead;
}

bool supports_fused_qk_l2norm(const FwdProblem& p, const void* q_ptr, const void* k_ptr) {
    if (q_ptr == nullptr || k_ptr == nullptr) return false;
    if ((reinterpret_cast<std::uintptr_t>(q_ptr) & 15u) != 0u) return false;
    if ((reinterpret_cast<std::uintptr_t>(k_ptr) & 15u) != 0u) return false;
    if (p.q_row_stride_elems > 0 && (p.q_row_stride_elems & 7) != 0) return false;
    if (p.k_row_stride_elems > 0 && (p.k_row_stride_elems & 7) != 0) return false;
    return true;
}

int launch_fwd_chunk(
    const FwdProblem& p,
    const FwdInputs& in,
    const FwdOutputs& out,
    const FwdPagedState& paged,
    const FwdWorkspaceSlices& ws,
    const FwdAutoCpDevice& cp,
    hipStream_t stream) {
    if (!in.q_ptr || !in.k_ptr || !in.v_ptr || !in.beta_ptr ||
        !out.a_ptr || !out.g_ptr || !out.o_ptr) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const std::size_t s_qk_req = query_prefill_extra_workspace_bytes(p);
    if (s_qk_req == 0u || ws.prefill_extra_ptr == nullptr || ws.prefill_extra_bytes < s_qk_req) {
        return FLASH_QLA_STATUS_INVALID_VALUE;
    }
    const int nqh = p.num_query_heads;
    const int nvh = p.num_value_heads;
    const int q_stride = (p.q_row_stride_elems > 0) ? p.q_row_stride_elems : (nqh * 128);
    const int k_stride = (p.k_row_stride_elems > 0) ? p.k_row_stride_elems : (nqh * 128);
    const int v_stride = (p.v_row_stride_elems > 0) ? p.v_row_stride_elems : (nvh * 128);
    const bool fuse_l2 = (p.use_qk_l2norm != 0);

    // Step 1.5: Auto-CP Segment Seeding when cp.enabled != 0.
    if (cp.enabled != 0) {
        const int active_segs = cp.num_segments - p.num_sequences;
        if (active_segs > 0) {
            if (!cp.segment_h0 || !cp.seg_cu_seqlens || !cp.seg_chunk_offsets ||
                !cp.seg_to_raw || !cp.raw_to_seg || !cp.raw_cu_seqlens || !cp.raw_chunk_offsets) {
                return FLASH_QLA_STATUS_INVALID_VALUE;
            }
            FwdCpSeedArgs sargs{};
            sargs.k_ptr = static_cast<const std::uint16_t*>(in.k_ptr);
            sargs.v_ptr = static_cast<const std::uint16_t*>(in.v_ptr);
            sargs.a_ptr = static_cast<const std::uint16_t*>(out.a_ptr);
            sargs.g_ptr = out.g_ptr;
            sargs.beta_ptr = in.beta_ptr;
            sargs.initial_state_ptr = in.initial_state_ptr;
            sargs.paged = paged;
            sargs.cp = cp;
            sargs.num_tokens = p.num_tokens;
            sargs.num_sequences = p.num_sequences;
            sargs.num_query_heads = nqh;
            sargs.num_value_heads = nvh;
            sargs.is_varlen = p.is_varlen;
            sargs.state_v_first = p.state_v_first;
            sargs.k_stride_elems = k_stride;
            sargs.v_stride_elems = v_stride;
            sargs.l2norm_eps = p.l2norm_eps;

            const dim3 sgrid(static_cast<unsigned>(nvh), static_cast<unsigned>(active_segs));
            if (fuse_l2) {
                hipLaunchKernelGGL(
                    (fwd_cp_seed_gfx938_kernel<true>),
                    sgrid, dim3(512u), 0, stream, sargs);
            } else {
                hipLaunchKernelGGL(
                    (fwd_cp_seed_gfx938_kernel<false>),
                    sgrid, dim3(512u), 0, stream, sargs);
            }
            if (hipGetLastError() != hipSuccess) return FLASH_QLA_STATUS_HIP_ERROR;
        }
    }

    // Step 2: Fused H + O chunk recurrence.
    FwdChunkHoArgs args{};
    args.q_ptr = static_cast<const std::uint16_t*>(in.q_ptr);
    args.k_ptr = static_cast<const std::uint16_t*>(in.k_ptr);
    args.v_ptr = static_cast<const std::uint16_t*>(in.v_ptr);
    args.a_ptr = static_cast<const std::uint16_t*>(out.a_ptr);
    args.g_ptr = out.g_ptr;
    args.beta_ptr = in.beta_ptr;
    args.s_qk_ptr = static_cast<const std::uint16_t*>(ws.prefill_extra_ptr);
    args.initial_state_ptr = in.initial_state_ptr;
    args.cu_seqlens_ptr = in.cu_seqlens_ptr;
    args.chunk_offsets_ptr = in.chunk_offsets_ptr;
    args.doc_order_ptr = in.doc_order_ptr;
    args.o_ptr = static_cast<std::uint16_t*>(out.o_ptr);
    args.h_ptr = static_cast<std::uint16_t*>(out.h_ptr);
    args.ht_ptr = out.ht_ptr;
    args.paged = paged;
    args.cp = cp;
    args.num_tokens = p.num_tokens;
    args.num_sequences = p.num_sequences;
    args.num_query_heads = nqh;
    args.num_value_heads = nvh;
    args.is_varlen = p.is_varlen;
    args.state_v_first = p.state_v_first;
    args.scale = p.scale;
    args.l2norm_eps = p.l2norm_eps;
    args.q_stride_elems = q_stride;
    args.k_stride_elems = k_stride;
    args.v_stride_elems = v_stride;

    const int num_owners = (cp.enabled != 0) ? cp.num_segments : p.num_sequences;
    const int hw_cus = resolve_device_cu_count();
    const bool can_mls =
        ((k_stride & 7) == 0) && ((q_stride & 7) == 0) && ((v_stride & 7) == 0) &&
        (((reinterpret_cast<std::uintptr_t>(in.k_ptr) |
           reinterpret_cast<std::uintptr_t>(in.q_ptr) |
           reinterpret_cast<std::uintptr_t>(in.v_ptr)) & 15u) == 0u);
    if (out.h_ptr != nullptr) {
        const dim3 grid(static_cast<unsigned>(nvh * kVSplits), static_cast<unsigned>(num_owners));
        if (fuse_l2) {
            hipLaunchKernelGGL(
                (fwd_chunk_fused_ho_gfx938_kernel<true, true, false>),
                grid, dim3(256u), 0, stream, args);
        } else {
            hipLaunchKernelGGL(
                (fwd_chunk_fused_ho_gfx938_kernel<true, false, false>),
                grid, dim3(256u), 0, stream, args);
        }
    } else if (num_owners * nvh >= 64) {
        const dim3 grid(static_cast<unsigned>(nvh), static_cast<unsigned>(num_owners));
        if (fuse_l2) {
            if (can_mls) {
                hipLaunchKernelGGL(
                    (fwd_chunk_fused_ho_bv128_gfx938_kernel<true, true>),
                    grid, dim3(512u), 0, stream, args);
            } else {
                hipLaunchKernelGGL(
                    (fwd_chunk_fused_ho_bv128_gfx938_kernel<true, false>),
                    grid, dim3(512u), 0, stream, args);
            }
        } else {
            if (can_mls) {
                hipLaunchKernelGGL(
                    (fwd_chunk_fused_ho_bv128_gfx938_kernel<false, true>),
                    grid, dim3(512u), 0, stream, args);
            } else {
                hipLaunchKernelGGL(
                    (fwd_chunk_fused_ho_bv128_gfx938_kernel<false, false>),
                    grid, dim3(512u), 0, stream, args);
            }
        }
    } else {
        const dim3 grid(static_cast<unsigned>(nvh * kVSplits), static_cast<unsigned>(num_owners));
        if (fuse_l2) {
            if (can_mls) {
                hipLaunchKernelGGL(
                    (fwd_chunk_fused_ho_gfx938_kernel<false, true, true>),
                    grid, dim3(256u), 0, stream, args);
            } else {
                hipLaunchKernelGGL(
                    (fwd_chunk_fused_ho_gfx938_kernel<false, true, false>),
                    grid, dim3(256u), 0, stream, args);
            }
        } else {
            if (can_mls) {
                hipLaunchKernelGGL(
                    (fwd_chunk_fused_ho_gfx938_kernel<false, false, true>),
                    grid, dim3(256u), 0, stream, args);
            } else {
                hipLaunchKernelGGL(
                    (fwd_chunk_fused_ho_gfx938_kernel<false, false, false>),
                    grid, dim3(256u), 0, stream, args);
            }
        }
    }
    return (hipGetLastError() == hipSuccess) ? FLASH_QLA_STATUS_SUCCESS : FLASH_QLA_STATUS_HIP_ERROR;
}

int launch_fwd_prefill(
    const FwdProblem& p,
    const FwdInputs& in,
    const FwdOutputs& out,
    const FwdPagedState& paged,
    const FwdWorkspaceSlices& ws,
    const FwdAutoCpDevice& cp,
    hipStream_t stream) {
    const int st_ag = launch_fwd_ag(p, in, out, ws, cp, stream);
    if (st_ag != FLASH_QLA_STATUS_SUCCESS) return st_ag;
    return launch_fwd_chunk(p, in, out, paged, ws, cp, stream);
}


}  // namespace flashqla::gfx938::prefill
