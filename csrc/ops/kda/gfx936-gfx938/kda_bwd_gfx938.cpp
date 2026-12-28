// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// KDA (Kimi Delta Attention, C=32, K=128, V=128) Backward Engine
// for gfx936 and gfx938.
//
//
// Pipeline (Zero Extra VRAM, 0 Global Atomics, <= 21.3 KiB LDS -> 3 CTAs/CU):
//   Pre-pass  (0 B LDS, device varlen only when d_chunk_offsets omitted):
//     - kda_bwd_build_chunk_offsets_kernel   (device varlen chunk_offsets)
//   Stage 0   (chunk-parallel, 21.4 KiB LDS, fused L2Norm FWD + raw-gate base-2 cumsum):
//     - kda_bwd_prep_wu_kernel               (optional L2Norm + g_cumsum + Akk/Aqk + W, U -> C32Tape)
//   Stage 1   (CU-aware Split-V forward replay or chunk-parallel FULL_WITH_H, <= 21.3 KiB LDS):
//     - kda_bwd_fullh_y_kernel               (FULL_WITH_H chunk-parallel from saved_h_ptr)
//     - kda_bwd_replay_state_kernel<VSub>    (SV=8/4/2/1 [VSub=16/32/64/128] -> BFP9 H, Y)
//   Stage 2   (CU-aware Split-V reverse dH scan, <= 19.0 KiB LDS):
//     - kda_bwd_rev_state_kernel<VSub>       (Aqk, dY, dZ, dV, dH_prev, dH0 -> BFP9 dH, dZ)
//   Stage 3   (chunk-parallel GQA-fused epilogue, 18.7 KiB LDS, 0 atomics, fused L2Norm/Beta VJP):
//     - kda_bwd_epilogue_kernel              (dq0/dk0/dkg/dP/dF/hb_k + midpoint/cold qv/rv/tv
//                                             + exact reverse-suffix dG + dBeta VJP + dQ/dK L2Norm VJP)

#include "ops/kda/gfx936-gfx938/kda_bwd_gfx938.h"
#include "ops/kda/gfx936-gfx938/kda_common_gfx938.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace hcu_la::ops::kda::gfx938 {
namespace {

using namespace bwd_detail;
namespace prim = ::flashqla::gfx938::prim;

// ============================================================================
// Compact Kernel Argument Descriptors (keeps SGPRs well below 96)
// ============================================================================
struct KdaBwdSeqSpan {
    std::int64_t tok0;
    std::int64_t seq_tokens;
    std::int64_t chunk0;
    int seq_chunks;
};

__device__ __forceinline__ int bwd_no_licm_v32(int x) {
    asm volatile("" : "+v"(x));
    return x;
}

__device__ __forceinline__ KdaBwdSeqSpan locate_seq_span(
    int is_varlen,
    int per_seq_tokens,
    const std::int64_t* d_cu_seqlens,
    const std::int64_t* d_chunk_offsets,
    int seq) {
    KdaBwdSeqSpan sp{};
    if (is_varlen == 0) {
        const int c_per_seq = (per_seq_tokens + kChunkSize - 1) / kChunkSize;
        sp.tok0 = static_cast<std::int64_t>(seq) * static_cast<std::int64_t>(per_seq_tokens);
        sp.seq_tokens = static_cast<std::int64_t>(per_seq_tokens);
        sp.chunk0 = static_cast<std::int64_t>(seq) * static_cast<std::int64_t>(c_per_seq);
        sp.seq_chunks = c_per_seq;
    } else {
        const std::int64_t t0 = dev::load_i64_uniform(d_cu_seqlens, seq);
        const std::int64_t t1 = dev::load_i64_uniform(d_cu_seqlens, seq + 1);
        const std::int64_t c0 = dev::load_i64_uniform(d_chunk_offsets, seq);
        const std::int64_t c1 = dev::load_i64_uniform(d_chunk_offsets, seq + 1);
        sp.tok0 = t0;
        sp.seq_tokens = (t1 > t0) ? (t1 - t0) : 0;
        sp.chunk0 = c0;
        sp.seq_chunks = (c1 > c0) ? static_cast<int>(c1 - c0) : 0;
    }
    return sp;
}

// ============================================================================
// Pre-Pass 0: Device Varlen Chunk Offsets Builder (0 B LDS)
// ============================================================================
__global__ __launch_bounds__(64, 4)
void kda_bwd_build_chunk_offsets_kernel(
    const std::int64_t* d_cu_seqlens,
    std::int64_t* d_chunk_offsets,
    int num_sequences) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const auto* cu = dev::as_global_const<std::int64_t>(d_cu_seqlens);
    auto* co = dev::as_global_mut<std::int64_t>(d_chunk_offsets);
    std::int64_t acc = 0;
    co[0] = 0;
    for (int s = 0; s < num_sequences; ++s) {
        const std::int64_t len = cu[s + 1] - cu[s];
        if (len > 0) {
            acc += (len + kChunkSize - 1) / kChunkSize;
        }
        co[s + 1] = acc;
    }
}

template <bool Pad>
struct Panel32x32 {
    std::uint16_t d[32][32];
};
template <>
struct Panel32x32<true> {
    std::uint16_t d[32][32];
    std::uint16_t pad[8];  // +16 B shifts adjacent panels by +4 banks -> 0% cross-panel BC!
};

// ============================================================================
// Stage 0: 8-Wave Chunk-Parallel Fused L2Norm + g_cumsum + Akk + Aqk + W + U
// Grid: (Hv, total_chunks), Block: 512 (8 waves), LDS <= 21,504 B (3blk/24w!)
// ============================================================================
struct KdaBwdPrepArgs {
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* g_in_ptr;
    const float* a_log_ptr;
    const void* dt_bias_ptr;
    const void* beta_ptr;
    const void* saved_aqk_ptr;
    const void* saved_akk_ptr;
    void* q_norm_out;
    void* k_norm_out;
    float* q_rstd_out;
    float* k_rstd_out;
    float* g_cum_out;
    std::uint8_t* tape_base;
    const std::int64_t* d_cu_seqlens;
    const std::int64_t* d_chunk_offsets;
    int is_varlen;
    int per_seq_tokens;
    int num_sequences;
    int total_chunks;
    int Hq;
    int Hv;
    int gva;
    float scale;
    float l2norm_eps;
    float sp_beta;
    float inv_sp_beta;
    float sp_thresh;
    float lower_bound;
    int use_qk_l2norm;
    int fuse_raw_gate;
    int g_src_is_bf16;
    int dt_bias_is_bf16;
    int safe_gate;
    int gating_fp32;
    int fuse_beta_sig;
    int allow_neg_eig;
};

struct Stage0Lds {
    union {
        struct {
            std::uint64_t kpos_u64[32 * 32];  // 8,192 B (swiz128_u64)
            std::uint64_t kneg_u64[32 * 32];  // 8,192 B (swiz128_u64)
        } l_in;
        struct {
            Panel32x32<true> kbg_p[4];        // 8,256 B (4 padded 32x32 panels)
            Panel32x32<true> vb_p[4];         // 8,256 B (4 padded 32x32 panels)
        } wu_in;
        float g_f32[32][129];                 // 16,512 B (0% BC fused raw-gate cumsum!)
    } mat16k;                                 // 16,512 B
    union {
        float l_f32[32][33];                  // 4,224 B (+1 float pad: 0% col bank conflict)
        std::uint16_t akk_bf16[32][32];       // 2,048 B (row-major BF16 Akk)
        float g_mid[128];                     //   512 B (dead before l_f32/akk_bf16!)
    } sq4k;
    float beta[32];                           //   128 B
    float q_rstd[32];                         //   128 B
    float k_rstd[32];                         //   128 B
    std::uint32_t cold_w[8];                  //    32 B
    KdaBwdPrepArgs kargs;                     //   216 B
};
static_assert(sizeof(Stage0Lds) <= 21504u, "Stage0Lds must stay <= 21,504 B for 3 CTAs/CU");

// Wave64 exact FP32 forward substitution for 16x16 unit lower-triangular L -> A = L^{-1}.
// `r = lane & 15`, `g = lane >> 4`: returns contiguous A[r, g*4 + 0..3].
__device__ __forceinline__ prim::vec4_fp32 invert_unit_lower_16x16_f32(
    const float (*l_block)[33], int row_off, int col_off, int r, int g) {
#pragma clang fp contract(off)
    const int c0 = g * 4;
    prim::vec4_fp32 a{
        (r == c0 + 0) ? 1.0F : 0.0F,
        (r == c0 + 1) ? 1.0F : 0.0F,
        (r == c0 + 2) ? 1.0F : 0.0F,
        (r == c0 + 3) ? 1.0F : 0.0F};
#pragma unroll 1
    for (int k = 0; k < 15; ++k) {
        const int src = (g << 4) | k;
        const float ak0 = prim::bpermute_f32(a[0], src);
        const float ak1 = prim::bpermute_f32(a[1], src);
        const float ak2 = prim::bpermute_f32(a[2], src);
        const float ak3 = prim::bpermute_f32(a[3], src);
        const float lrk = (r > k) ? l_block[row_off + r][col_off + k] : 0.0F;
        a[0] = fmaf(-lrk, ak0, a[0]);
        a[1] = fmaf(-lrk, ak1, a[1]);
        a[2] = fmaf(-lrk, ak2, a[2]);
        a[3] = fmaf(-lrk, ak3, a[3]);
    }
    return a;
}

__global__ __launch_bounds__(512, 4)
void kda_bwd_prep_wu_kernel(KdaBwdPrepArgs args) {
#pragma clang fp contract(off)
    __shared__ Stage0Lds lds;

    const int tid = static_cast<int>(threadIdx.x);
    stage_args_to_lds(lds.kargs, args, tid);

    const int hv = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int chunk_id = prim::readfirstlane(static_cast<int>(blockIdx.y));
    std::int64_t tok0 = 0;
    int rows = 0, seq = 0, lc = 0, seq_chunks = 0;
    if (!dev::locate_chunk_span(args.is_varlen, args.per_seq_tokens, args.num_sequences, args.total_chunks,
                                args.d_cu_seqlens, args.d_chunk_offsets, chunk_id,
                                tok0, rows, seq, lc, seq_chunks)) {
        return;
    }

    const int wave_id = prim::readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;
    const int Hv = args.Hv;
    const int Hq = args.Hq;
    const int gva = args.gva;
    const int hq = prim::readfirstlane(hv / gva);
    const bool is_lead_hv = (hv == hq * gva);

    const std::size_t tape_slot =
        (static_cast<std::size_t>(chunk_id) * static_cast<std::size_t>(Hv) +
         static_cast<std::size_t>(hv)) * KdaBwdTapeLayout::kStrideBytes;
    std::uint8_t* tape = args.tape_base + tape_slot;

    const std::size_t qk_tok_stride = static_cast<std::size_t>(Hq) * 128u;
    const std::size_t hv_tok_stride = static_cast<std::size_t>(Hv) * 128u;
    const std::size_t k_head_off = static_cast<std::size_t>(hq) * 128u;
    const std::size_t hv_head_off = static_cast<std::size_t>(hv) * 128u;

    const auto* q_g = dev::as_global_const<std::uint16_t>(args.q_ptr);
    const auto* k_g = dev::as_global_const<std::uint16_t>(args.k_ptr);
    const auto* v_g = dev::as_global_const<std::uint16_t>(args.v_ptr);

    // Load beta[0..31] early; if raw gate is NOT fused, cache g_mid[0..127] in parallel.
    if (tid < 32) {
        float b = 0.0F;
        if (tid < rows) {
            const std::int64_t b_idx = (tok0 + static_cast<std::int64_t>(tid)) * static_cast<std::int64_t>(Hv) + hv;
            b = load_eff_beta_scalar(
                args.beta_ptr, b_idx, args.gating_fp32, args.fuse_beta_sig, args.allow_neg_eig);
        }
        lds.beta[tid] = b;
        lds.q_rstd[tid] = 1.0F;
        lds.k_rstd[tid] = 1.0F;
    } else if (args.fuse_raw_gate == 0 && args.saved_akk_ptr == nullptr && tid >= 64 && tid < 192) {
        const auto* gc_in = dev::as_global_const<float>(args.g_in_ptr);
        const std::size_t g_first_base = static_cast<std::size_t>(tok0) * hv_tok_stride + hv_head_off;
        const std::size_t g_last_base =
            static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(rows - 1)) * hv_tok_stride + hv_head_off;
        const int d = tid - 64;
        lds.sq4k.g_mid[d] = 0.5F * (gc_in[g_first_base + static_cast<std::size_t>(d)] +
                                    gc_in[g_last_base + static_cast<std::size_t>(d)]);
    }
    prim::wait_lgkmcnt<0, true>();

    // Optional inlined coalesced raw-gate projection + chunk-local base-2 cumsum (0 extra LDS!):
    // Keeps gv_cached[0..1] directly in registers for Step 1 while burst-writing g_cum_out for Stages 1-3!
    prim::vec4_fp32 gv_cached[2] = {};
    const auto* gc_g = dev::as_global_const<float>(
        (lds_read_arg(lds.kargs.fuse_raw_gate) != 0) ? lds_read_arg(lds.kargs.g_cum_out)
                                                     : lds_read_arg(lds.kargs.g_in_ptr));
    if (lds_read_arg(lds.kargs.fuse_raw_gate) != 0) {
        const void* g_src_p = lds_read_arg(lds.kargs.g_in_ptr);
        const float* alog_p = lds_read_arg(lds.kargs.a_log_ptr);
        const void* dt_p = lds_read_arg(lds.kargs.dt_bias_ptr);
        const bool use_proj = (alog_p != nullptr);
        const float neg_exp_a =
            use_proj ? -dev::hw_expf(fminf(dev::as_global_const<float>(alog_p)[hv], 88.0F)) : 0.0F;
        const int src_bf16 = lds_read_arg(lds.kargs.g_src_is_bf16);
        const int dt_bf16 = lds_read_arg(lds.kargs.dt_bias_is_bf16);
        const bool apply_lb =
            (lds_read_arg(lds.kargs.safe_gate) != 0) && (lds_read_arg(lds.kargs.lower_bound) < 0.0F);
        const float sp_b = lds_read_arg(lds.kargs.sp_beta);
        const float inv_sp_b = lds_read_arg(lds.kargs.inv_sp_beta);
        const float sp_th = lds_read_arg(lds.kargs.sp_thresh);
        const float lb_val = lds_read_arg(lds.kargs.lower_bound);

        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 512;
            const int row = idx >> 5;
            const int c4 = idx & 31;
            const int d0 = c4 * 4;
            prim::vec4_fp32 gl2{0.0F, 0.0F, 0.0F, 0.0F};
            if (row < rows) {
                const std::size_t g_off =
                    static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(row)) * hv_tok_stride +
                    hv_head_off + static_cast<std::size_t>(d0);
                prim::vec4_fp32 gr{};
                if (src_bf16 != 0) {
                    gr = unpack_bf16x4_f32(u64_to_bf16x4(
                        gload<std::uint64_t>(dev::as_global_const<std::uint16_t>(g_src_p) + g_off)));
                } else {
                    const prim::vec4_uint gu =
                        gload<prim::vec4_uint>(dev::as_global_const<float>(g_src_p) + g_off);
                    __builtin_memcpy(&gr, &gu, 16u);
                }
                prim::vec4_fp32 dt_v{0.0F, 0.0F, 0.0F, 0.0F};
                if (use_proj && dt_p != nullptr) {
                    const std::size_t dt_off = hv_head_off + static_cast<std::size_t>(d0);
                    if (dt_bf16 != 0) {
                        dt_v = unpack_bf16x4_f32(u64_to_bf16x4(
                            gload<std::uint64_t>(dev::as_global_const<std::uint16_t>(dt_p) + dt_off)));
                    } else {
                        const prim::vec4_uint du =
                            gload<prim::vec4_uint>(dev::as_global_const<float>(dt_p) + dt_off);
                        __builtin_memcpy(&dt_v, &du, 16u);
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float gv = gr[j];
                    if (use_proj) {
                        gv = neg_exp_a * dev::kda_softplus_f32(gv + dt_v[j], sp_b, inv_sp_b, sp_th);
                    }
                    if (apply_lb) {
                        gv = fmaxf(gv, lb_val);
                    }
                    gl2[j] = fmaxf(gv * kLog2E, -320.0F);
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                lds.mat16k.g_f32[row][d0 + j] = gl2[j];
            }
            prim::wait_lgkmcnt<0>();
        }
        prim::wait_lgkmcnt<0, true>();

        const int t_scan = lane & 31;
        const int half_scan = lane >> 5;
        const int col_base = wave_id * 16;
        const bool need_gmid = (lds_read_arg(lds.kargs.saved_akk_ptr) == nullptr);
        #pragma unroll 2
        for (int p = 0; p < 8; ++p) {
            const int col = col_base + p * 2 + half_scan;
            const float gc = dev::scan_prefix_32(lds.mat16k.g_f32[t_scan][col], lane);
            lds.mat16k.g_f32[t_scan][col] = gc;
            if (need_gmid) {
                const float gf = prim::bpermute_f32(gc, half_scan * 32);
                const float gl = prim::bpermute_f32(gc, half_scan * 32 + (rows - 1));
                if (t_scan == 0) {
                    lds.sq4k.g_mid[col] = 0.5F * (gf + gl);
                }
            }
            prim::wait_lgkmcnt<0>();
        }
        prim::wait_lgkmcnt<0, true>();

        float* g_out_p = lds_read_arg(lds.kargs.g_cum_out);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 512;
            const int row = idx >> 5;
            const int c4 = idx & 31;
            const int d0 = c4 * 4;
            const prim::vec4_fp32 gv{
                lds.mat16k.g_f32[row][d0 + 0], lds.mat16k.g_f32[row][d0 + 1],
                lds.mat16k.g_f32[row][d0 + 2], lds.mat16k.g_f32[row][d0 + 3]};
            gv_cached[it] = gv;
            if (row < rows) {
                const std::size_t g_off =
                    static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(row)) * hv_tok_stride +
                    hv_head_off + static_cast<std::size_t>(d0);
                prim::vec4_uint gu{};
                __builtin_memcpy(&gu, &gv, 16u);
                *dev::as_global_mut<prim::vec4_uint>(g_out_p + g_off) = gu;
            }
        }
        prim::wait_lgkmcnt<0, true>();
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }

    const int do_l2 = lds_read_arg(lds.kargs.use_qk_l2norm);
    const float l2_eps = lds_read_arg(lds.kargs.l2norm_eps);
    const int has_raw_gate = lds_read_arg(lds.kargs.fuse_raw_gate);
    std::uint64_t kbg_u[2] = {0ull, 0ull};

    // ------------------------------------------------------------------------
    // Step 1: Load saved Akk/Aqk OR single-pass I3 compute of Akk, Aqk, & kbg_u
    //         (inlines Q/K L2Norm FWD & consumes gv_cached in-register!)
    // ------------------------------------------------------------------------
    const void* saved_akk_ptr = lds_read_arg(lds.kargs.saved_akk_ptr);
    const void* saved_aqk_ptr = lds_read_arg(lds.kargs.saved_aqk_ptr);
    if (saved_akk_ptr != nullptr && saved_aqk_ptr != nullptr) {
        std::uint64_t raw_aqk = 0ull;
        if (tid < 256) {
            const int row_a = tid >> 3;
            const int c0_a = (tid & 7) * 4;
            std::uint64_t raw_akk = 0ull;
            if (row_a < rows) {
                const std::size_t off =
                    ((static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(row_a)) *
                      static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv)) * 32u) +
                    static_cast<std::size_t>(c0_a);
                raw_akk = gload<std::uint64_t>(static_cast<const std::uint16_t*>(saved_akk_ptr) + off);
                raw_aqk = gload<std::uint64_t>(static_cast<const std::uint16_t*>(saved_aqk_ptr) + off);
            } else {
                prim::vec4_bf16 id{0u, 0u, 0u, 0u};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row_a == c0_a + j) id[j] = 0x3F80u;
                }
                raw_akk = bf16x4_to_u64(id);
            }
            *reinterpret_cast<std::uint64_t*>(&lds.sq4k.akk_bf16[row_a][c0_a]) = raw_akk;
        }
        prim::wait_lgkmcnt<0, true>();

        if (tid < 256) {
            const int row_a = tid >> 3;
            const int c0_a = (tid & 7) * 4;
            prim::vec4_bf16 pk_comb = u64_to_bf16x4(raw_aqk);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = c0_a + j;
                if (row_a < col) {
                    pk_comb[j] = lds.sq4k.akk_bf16[col][row_a];
                }
            }
            *dev::as_global_mut<std::uint64_t>(
                tape + KdaBwdTapeLayout::kAkkOff + static_cast<std::size_t>(tid) * 8u) = bf16x4_to_u64(pk_comb);
        }
        // Load K (and Q on lead hv when USE_QK_L2NORM) + g_cum -> kbg_u[0..1]
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 512;
            const int row = idx >> 5;
            const int c4 = idx & 31;
            const int d0 = c4 * 4;
            const bool valid_r = (row < rows);
            const std::size_t r_tok = static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(valid_r ? row : 0));
            const std::size_t k_off_e = r_tok * qk_tok_stride + k_head_off + static_cast<std::size_t>(d0);
            prim::vec4_fp32 kv{0.0F, 0.0F, 0.0F, 0.0F};
            prim::vec4_fp32 qv{0.0F, 0.0F, 0.0F, 0.0F};
            if (valid_r) {
                kv = unpack_bf16x4_f32(u64_to_bf16x4(gload<std::uint64_t>(k_g + k_off_e)));
                if (do_l2 != 0 && is_lead_hv) {
                    qv = unpack_bf16x4_f32(u64_to_bf16x4(gload<std::uint64_t>(q_g + k_off_e)));
                }
            }
            if (do_l2 != 0) {
                const float sk = prim::warp_sum_32(
                    fmaf(kv[0], kv[0], fmaf(kv[1], kv[1], fmaf(kv[2], kv[2], kv[3] * kv[3]))));
                const float rk = dev::kda_rsqrt_exact(sk + l2_eps);
                const prim::vec4_bf16 kb = pack_f32x4_bf16_fast(
                    prim::vec4_fp32{kv[0] * rk, kv[1] * rk, kv[2] * rk, kv[3] * rk});
                kv = unpack_bf16x4_f32(kb);
                if (is_lead_hv) {
                    const float sq = prim::warp_sum_32(
                        fmaf(qv[0], qv[0], fmaf(qv[1], qv[1], fmaf(qv[2], qv[2], qv[3] * qv[3]))));
                    const float rq = dev::kda_rsqrt_exact(sq + l2_eps);
                    const prim::vec4_bf16 qb = pack_f32x4_bf16_fast(
                        prim::vec4_fp32{qv[0] * rq, qv[1] * rq, qv[2] * rq, qv[3] * rq});
                    if (valid_r) {
                        *dev::as_global_mut<std::uint64_t>(
                            static_cast<std::uint16_t*>(lds_read_arg(lds.kargs.q_norm_out)) + k_off_e) =
                            bf16x4_to_u64(qb);
                        *dev::as_global_mut<std::uint64_t>(
                            static_cast<std::uint16_t*>(lds_read_arg(lds.kargs.k_norm_out)) + k_off_e) =
                            bf16x4_to_u64(kb);
                        if (c4 == 0) {
                            const std::size_t rstd_idx = r_tok * static_cast<std::size_t>(Hq) + static_cast<std::size_t>(hq);
                            dev::as_global_mut<float>(lds_read_arg(lds.kargs.q_rstd_out))[rstd_idx] = rq;
                            dev::as_global_mut<float>(lds_read_arg(lds.kargs.k_rstd_out))[rstd_idx] = rk;
                        }
                    }
                }
            }
            if (valid_r) {
                const float beta_r = lds.beta[row];
                prim::vec4_fp32 gv = gv_cached[it];
                if (has_raw_gate == 0) {
                    const std::size_t g_off_e = r_tok * hv_tok_stride + hv_head_off + static_cast<std::size_t>(d0);
                    const prim::vec4_uint gv_u = gload<prim::vec4_uint>(gc_g + g_off_e);
                    __builtin_memcpy(&gv, &gv_u, 16u);
                }
                prim::vec4_fp32 kbg_f{};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    kbg_f[j] = (beta_r * kv[j]) * dev::hw_exp2_f32(gv[j]);
                }
                kbg_u[it] = bf16x4_to_u64(pack_f32x4_bf16_fast(kbg_f));
            }
            prim::wait_lgkmcnt<0>();
        }
        prim::wait_lgkmcnt<0, true>();
    } else {
        // I3 single-pass load of K, Q (+ optional inlined L2Norm FWD & cached g_cum) -> K_pos, K_neg, qp_u[2], kbg_u[2]!
        const float scale = lds_read_arg(lds.kargs.scale);
        std::uint64_t qp_u[2] = {0ull, 0ull};
        std::uint32_t local_cold = 0u;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 512;
            const int row = idx >> 5;
            const int c4 = idx & 31;
            const int d0 = c4 * 4;
            const bool valid_r = (row < rows);
            const std::size_t r_tok = static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(valid_r ? row : 0));
            const std::size_t qk_off_e = r_tok * qk_tok_stride + k_head_off + static_cast<std::size_t>(d0);
            prim::vec4_bf16 kp_b{0u, 0u, 0u, 0u};
            prim::vec4_bf16 kn_b{0u, 0u, 0u, 0u};
            prim::vec4_fp32 kv{0.0F, 0.0F, 0.0F, 0.0F};
            prim::vec4_fp32 qv{0.0F, 0.0F, 0.0F, 0.0F};
            if (valid_r) {
                kv = unpack_bf16x4_f32(u64_to_bf16x4(gload<std::uint64_t>(k_g + qk_off_e)));
                qv = unpack_bf16x4_f32(u64_to_bf16x4(gload<std::uint64_t>(q_g + qk_off_e)));
            }
            if (do_l2 != 0) {
                const float sq = prim::warp_sum_32(
                    fmaf(qv[0], qv[0], fmaf(qv[1], qv[1], fmaf(qv[2], qv[2], qv[3] * qv[3]))));
                const float sk = prim::warp_sum_32(
                    fmaf(kv[0], kv[0], fmaf(kv[1], kv[1], fmaf(kv[2], kv[2], kv[3] * kv[3]))));
                const float rq = dev::kda_rsqrt_exact(sq + l2_eps);
                const float rk = dev::kda_rsqrt_exact(sk + l2_eps);
                const prim::vec4_bf16 qb = pack_f32x4_bf16_fast(
                    prim::vec4_fp32{qv[0] * rq, qv[1] * rq, qv[2] * rq, qv[3] * rq});
                const prim::vec4_bf16 kb = pack_f32x4_bf16_fast(
                    prim::vec4_fp32{kv[0] * rk, kv[1] * rk, kv[2] * rk, kv[3] * rk});
                qv = unpack_bf16x4_f32(qb);
                kv = unpack_bf16x4_f32(kb);
                if (valid_r) {
                    if (c4 == 0) {
                        lds.q_rstd[row] = rq;
                        lds.k_rstd[row] = rk;
                    }
                    if (is_lead_hv) {
                        *dev::as_global_mut<std::uint64_t>(
                            static_cast<std::uint16_t*>(lds_read_arg(lds.kargs.q_norm_out)) + qk_off_e) =
                            bf16x4_to_u64(qb);
                        *dev::as_global_mut<std::uint64_t>(
                            static_cast<std::uint16_t*>(lds_read_arg(lds.kargs.k_norm_out)) + qk_off_e) =
                            bf16x4_to_u64(kb);
                        if (c4 == 0) {
                            const std::size_t rstd_idx = r_tok * static_cast<std::size_t>(Hq) + static_cast<std::size_t>(hq);
                            dev::as_global_mut<float>(lds_read_arg(lds.kargs.q_rstd_out))[rstd_idx] = rq;
                            dev::as_global_mut<float>(lds_read_arg(lds.kargs.k_rstd_out))[rstd_idx] = rk;
                        }
                    }
                }
            }
            if (valid_r) {
                const float beta_r = lds.beta[row];
                prim::vec4_fp32 gv = gv_cached[it];
                if (has_raw_gate == 0) {
                    const std::size_t g_off_e = r_tok * hv_tok_stride + hv_head_off + static_cast<std::size_t>(d0);
                    const prim::vec4_uint gv_u = gload<prim::vec4_uint>(gc_g + g_off_e);
                    __builtin_memcpy(&gv, &gv_u, 16u);
                }
                prim::vec4_fp32 kp_f{}, kn_f{}, qp_f{}, kbg_f{};

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float mid = lds.sq4k.g_mid[d0 + j];
                    const float dg = gv[j] - mid;
                    const float ep = dev::hw_exp2_f32(dg);
                    const float em = rcp_f32_hw(ep);
                    const float eg = dev::hw_exp2_f32(gv[j]);
                    const float p = (beta_r * kv[j]) * ep;
                    const float n = kv[j] * em;
                    const float q = (scale * qv[j]) * ep;
                    kp_f[j] = p;
                    kn_f[j] = n;
                    qp_f[j] = q;
                    kbg_f[j] = (beta_r * kv[j]) * eg;
                    if (fabsf(dg) > 7.0F || fabsf(p) > 64.0F || fabsf(n) > 64.0F || fabsf(q) > 64.0F) {
                        local_cold = 1u;
                    }
                }
                kp_b = pack_f32x4_bf16_fast(kp_f);
                kn_b = pack_f32x4_bf16_fast(kn_f);
                qp_u[it] = bf16x4_to_u64(pack_f32x4_bf16_fast(qp_f));
                kbg_u[it] = bf16x4_to_u64(pack_f32x4_bf16_fast(kbg_f));
            }
            const int sw = swiz128_u64(row, c4);
            lds.mat16k.l_in.kpos_u64[sw] = bf16x4_to_u64(kp_b);
            lds.mat16k.l_in.kneg_u64[sw] = bf16x4_to_u64(kn_b);
            prim::wait_lgkmcnt<0>();
        }

        const std::uint32_t w_cold = (__ballot(local_cold != 0u) != 0ull) ? 1u : 0u;
        if (lane == 0) lds.cold_w[wave_id] = w_cold;
        prim::wait_lgkmcnt<0, true>();
        const int is_cold = prim::readfirstlane(
            ((lds.cold_w[0] | lds.cold_w[1] | lds.cold_w[2] | lds.cold_w[3] |
              lds.cold_w[4] | lds.cold_w[5] | lds.cold_w[6] | lds.cold_w[7]) != 0u) ? 1 : 0);

        if (is_cold == 0) {
            // Fast path: Waves 0..3 compute L = K_pos @ K_neg^T
            if (wave_id < 4) {
                const int rb = (wave_id == 0 || wave_id == 3) ? 0 : 16;
                const int cb = (wave_id == 0 || wave_id == 2) ? 0 : 16;
                prim::vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
                for (int kt = 0; kt < 8; ++kt) {
                    const int c4 = kt * 4 + g;
                    const prim::vec4_bf16 a = u64_to_bf16x4(lds.mat16k.l_in.kpos_u64[swiz128_u64(rb + r, c4)]);
                    const prim::vec4_bf16 b = u64_to_bf16x4(lds.mat16k.l_in.kneg_u64[swiz128_u64(cb + r, c4)]);
                    if (kt == 3) prim::wait_lgkmcnt<0>();
                    acc = dev::mmac_bf16(a, b, acc);
                }
                const prim::vec4_fp32 lc_f = dev::mmac_to_contig_f32x4(acc, r, g);
                const int row = rb + r;
                const int c0 = cb + g * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = c0 + j;
                    float val = 0.0F;
                    if (row == col) {
                        val = 1.0F;
                    } else if (row > col && row < rows) {
                        val = lc_f[j];
                    }
                    lds.sq4k.l_f32[row][col] = val;
                }
            }
            prim::wait_lgkmcnt<0, true>();

            // Overlapped: ALL 512 threads write qp_u -> kpos_u64 while Waves 0..1 invert L00, L11!
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 512;
                lds.mat16k.l_in.kpos_u64[swiz128_u64(idx >> 5, idx & 31)] = qp_u[it];
            }
            prim::vec4_fp32 a_diag{0.0F, 0.0F, 0.0F, 0.0F};
            if (wave_id == 0) {
                a_diag = invert_unit_lower_16x16_f32(lds.sq4k.l_f32, 0, 0, r, g);
                #pragma unroll
                for (int j = 0; j < 4; ++j) lds.sq4k.l_f32[r][g * 4 + j] = a_diag[j];
            } else if (wave_id == 1) {
                a_diag = invert_unit_lower_16x16_f32(lds.sq4k.l_f32, 16, 16, r, g);
                #pragma unroll
                for (int j = 0; j < 4; ++j) lds.sq4k.l_f32[16 + r][16 + g * 4 + j] = a_diag[j];
            }
            prim::wait_lgkmcnt<0, true>();

            // Overlapped: Waves 0..3 compute Schur T = L10 @ A00 WHILE Waves 4..7 compute Aqk = Q_pos @ K_neg^T!
            prim::vec4_bf16 aqk_b{0u, 0u, 0u, 0u};
            if (wave_id < 4) {
                const int sr = tid >> 4;
                const int sc = tid & 15;
                float t_val = 0.0F;
                #pragma unroll 4
                for (int m = 0; m < 16; ++m) {
                    t_val = fmaf(lds.sq4k.l_f32[16 + sr][m], lds.sq4k.l_f32[m][sc], t_val);
                }
                lds.sq4k.l_f32[sr][16 + sc] = t_val;
            } else {
                const int qw = wave_id - 4;
                const int rb_q = ((qw & 1) ^ (qw >> 1)) * 16;
                const int cb_q = (qw & 1) * 16;
                prim::vec4_fp32 qk_acc{0.0F, 0.0F, 0.0F, 0.0F};
                for (int kt = 0; kt < 8; ++kt) {
                    const int c4 = kt * 4 + g;
                    const prim::vec4_bf16 a = u64_to_bf16x4(lds.mat16k.l_in.kpos_u64[swiz128_u64(rb_q + r, c4)]);
                    const prim::vec4_bf16 b = u64_to_bf16x4(lds.mat16k.l_in.kneg_u64[swiz128_u64(cb_q + r, c4)]);
                    if (kt == 3) prim::wait_lgkmcnt<0>();
                    qk_acc = dev::mmac_bf16(a, b, qk_acc);
                }
                aqk_b = pack_f32x4_bf16_fast(dev::mmac_to_contig_f32x4(qk_acc, r, g));
            }
            prim::wait_lgkmcnt<0, true>();

            // Waves 0..3 compute A10 = -A11 @ T (#pragma unroll 4 -> lgkm <= 8!)
            float a10_val = 0.0F;
            if (wave_id < 4) {
                const int sr = tid >> 4;
                const int sc = tid & 15;
                #pragma unroll 4
                for (int m = 0; m < 16; ++m) {
                    a10_val = fmaf(-lds.sq4k.l_f32[16 + sr][16 + m], lds.sq4k.l_f32[m][16 + sc], a10_val);
                }
            }
            prim::wait_lgkmcnt<0, true>();

            // Waves 0..3 pack full 32x32 BF16 Akk -> lds.sq4k.akk_bf16
            if (wave_id < 4) {
                const int rb_o = ((wave_id & 1) ^ (wave_id >> 1)) * 16;
                const int cb_o = (wave_id & 1) * 16;
                if (wave_id == 0 || wave_id == 1) {
                    *reinterpret_cast<std::uint64_t*>(&lds.sq4k.akk_bf16[rb_o + r][cb_o + g * 4]) =
                        bf16x4_to_u64(pack_f32x4_bf16_fast(a_diag));
                } else if (wave_id == 3) {
                    *reinterpret_cast<std::uint64_t*>(&lds.sq4k.akk_bf16[rb_o + r][cb_o + g * 4]) = 0ull;
                }
                lds.sq4k.akk_bf16[16 + (tid >> 4)][tid & 15] = prim::f32_to_bf16_fast(a10_val);
            }
            prim::wait_lgkmcnt<0, true>();

            // Waves 4..7 combine Aqk (lower-tri) | Akk^T (upper-tri) -> store tape + kAkkOff!
            if (wave_id >= 4) {
                const int qw = wave_id - 4;
                const int out_row = ((qw & 1) ^ (qw >> 1)) * 16 + r;
                const int out_col = (qw & 1) * 16 + g * 4;
                prim::vec4_bf16 comb{};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = out_col + j;
                    if (out_row >= col) {
                        comb[j] = (out_row < rows) ? aqk_b[j] : 0u;
                    } else {
                        comb[j] = lds.sq4k.akk_bf16[col][out_row];
                    }
                }
                *dev::as_global_mut<std::uint64_t>(
                    tape + KdaBwdTapeLayout::kAkkOff +
                    (static_cast<std::size_t>(out_row) * 32u + static_cast<std::size_t>(out_col)) * 2u) =
                    bf16x4_to_u64(comb);
            }
        } else {
            // Cold exact FP32 direct exp2(g_cum[i, d] - g_cum[j, d]) (512 threads = 2x faster!)
            for (int idx = tid; idx < 1024; idx += 512) {
                const int i = idx >> 5;
                const int j = idx & 31;
                float val = 0.0F;
                if (i == j) {
                    val = 1.0F;
                } else if (i > j && i < rows) {
                    const std::size_t ki_off =
                        static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(i)) * qk_tok_stride + k_head_off;
                    const std::size_t kj_off =
                        static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(j)) * qk_tok_stride + k_head_off;
                    const std::size_t gi_off =
                        static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(i)) * hv_tok_stride + hv_head_off;
                    const std::size_t gj_off =
                        static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(j)) * hv_tok_stride + hv_head_off;
                    float s = 0.0F;
                    const float rk_i = lds.k_rstd[i];
                    const float rk_j = lds.k_rstd[j];
                    for (int d = 0; d < 128; ++d) {
                        float ki = prim::bf16_to_f32(k_g[ki_off + static_cast<std::size_t>(d)]);
                        float kj = prim::bf16_to_f32(k_g[kj_off + static_cast<std::size_t>(d)]);
                        if (do_l2 != 0) {
                            ki = prim::bf16_to_f32(prim::f32_to_bf16_fast(ki * rk_i));
                            kj = prim::bf16_to_f32(prim::f32_to_bf16_fast(kj * rk_j));
                        }
                        const float dg = gc_g[gi_off + static_cast<std::size_t>(d)] -
                                         gc_g[gj_off + static_cast<std::size_t>(d)];
                        s = fmaf(ki * kj, dev::hw_exp2_f32(dg), s);
                    }
                    val = lds.beta[i] * s;
                }
                lds.sq4k.l_f32[i][j] = val;
            }
            prim::wait_lgkmcnt<0, true>();

            prim::vec4_fp32 a_diag{0.0F, 0.0F, 0.0F, 0.0F};
            if (wave_id == 0) {
                a_diag = invert_unit_lower_16x16_f32(lds.sq4k.l_f32, 0, 0, r, g);
                #pragma unroll
                for (int j = 0; j < 4; ++j) lds.sq4k.l_f32[r][g * 4 + j] = a_diag[j];
            } else if (wave_id == 1) {
                a_diag = invert_unit_lower_16x16_f32(lds.sq4k.l_f32, 16, 16, r, g);
                #pragma unroll
                for (int j = 0; j < 4; ++j) lds.sq4k.l_f32[16 + r][16 + g * 4 + j] = a_diag[j];
            }
            prim::wait_lgkmcnt<0, true>();

            if (wave_id < 4) {
                const int sr = tid >> 4;
                const int sc = tid & 15;
                float t_val = 0.0F;
                #pragma unroll 4
                for (int m = 0; m < 16; ++m) {
                    t_val = fmaf(lds.sq4k.l_f32[16 + sr][m], lds.sq4k.l_f32[m][sc], t_val);
                }
                lds.sq4k.l_f32[sr][16 + sc] = t_val;
            }
            prim::wait_lgkmcnt<0, true>();

            float a10_val = 0.0F;
            if (wave_id < 4) {
                const int sr = tid >> 4;
                const int sc = tid & 15;
                #pragma unroll 4
                for (int m = 0; m < 16; ++m) {
                    a10_val = fmaf(-lds.sq4k.l_f32[16 + sr][16 + m], lds.sq4k.l_f32[m][16 + sc], a10_val);
                }
            }
            prim::wait_lgkmcnt<0, true>();

            if (wave_id < 4) {
                const int rb_o = ((wave_id & 1) ^ (wave_id >> 1)) * 16;
                const int cb_o = (wave_id & 1) * 16;
                if (wave_id == 0 || wave_id == 1) {
                    *reinterpret_cast<std::uint64_t*>(&lds.sq4k.akk_bf16[rb_o + r][cb_o + g * 4]) =
                        bf16x4_to_u64(pack_f32x4_bf16_fast(a_diag));
                } else if (wave_id == 3) {
                    *reinterpret_cast<std::uint64_t*>(&lds.sq4k.akk_bf16[rb_o + r][cb_o + g * 4]) = 0ull;
                }
                lds.sq4k.akk_bf16[16 + (tid >> 4)][tid & 15] = prim::f32_to_bf16_fast(a10_val);
            }
            prim::wait_lgkmcnt<0, true>();

            for (int idx = tid; idx < 1024; idx += 512) {
                const int i = idx >> 5;
                const int j = idx & 31;
                std::uint16_t out_u = 0u;
                if (i >= j) {
                    if (i < rows) {
                        const std::size_t qi_off =
                            static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(i)) * qk_tok_stride + k_head_off;
                        const std::size_t kj_off =
                            static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(j)) * qk_tok_stride + k_head_off;
                        const std::size_t gi_off =
                            static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(i)) * hv_tok_stride + hv_head_off;
                        const std::size_t gj_off =
                            static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(j)) * hv_tok_stride + hv_head_off;
                        float s = 0.0F;
                        const float rq_i = lds.q_rstd[i];
                        const float rk_j = lds.k_rstd[j];
                        for (int d = 0; d < 128; ++d) {
                            float qi = prim::bf16_to_f32(q_g[qi_off + static_cast<std::size_t>(d)]);
                            float kj = prim::bf16_to_f32(k_g[kj_off + static_cast<std::size_t>(d)]);
                            if (do_l2 != 0) {
                                qi = prim::bf16_to_f32(prim::f32_to_bf16_fast(qi * rq_i));
                                kj = prim::bf16_to_f32(prim::f32_to_bf16_fast(kj * rk_j));
                            }
                            const float dg = gc_g[gi_off + static_cast<std::size_t>(d)] -
                                             gc_g[gj_off + static_cast<std::size_t>(d)];
                            s = fmaf(qi * kj, dev::hw_exp2_f32(dg), s);
                        }
                        out_u = prim::f32_to_bf16_fast(scale * s);
                    }
                } else {
                    out_u = lds.sq4k.akk_bf16[j][i];
                }
                *dev::as_global_mut<std::uint16_t>(
                    tape + KdaBwdTapeLayout::kAkkOff + static_cast<std::size_t>(idx) * 2u) = out_u;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Step 2: Write cached kbg_u[0..1] + load ONLY V -> vb_p (0 K/g_cum reload!)
    //         Overlapped directly after Step 1 (kpos/kneg already dead!)
    // ------------------------------------------------------------------------
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 512;
        const int row = idx >> 5;
        const int c4 = idx & 31;
        const int panel = c4 >> 3;
        const int col_in_p = (c4 & 7) * 4;
        const int d0 = c4 * 4;

        std::uint64_t vb_u = 0ull;
        if (row < rows) {
            const float beta_r = lds.beta[row];
            const std::size_t hv_off_e =
                static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(row)) * hv_tok_stride +
                hv_head_off + static_cast<std::size_t>(d0);
            const prim::vec4_fp32 vv = unpack_bf16x4_f32(u64_to_bf16x4(gload<std::uint64_t>(v_g + hv_off_e)));
            prim::vec4_fp32 vb_f{};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                vb_f[j] = beta_r * vv[j];
            }
            vb_u = bf16x4_to_u64(pack_f32x4_bf16_fast(vb_f));
        }
        *reinterpret_cast<std::uint64_t*>(&lds.mat16k.wu_in.kbg_p[panel].d[row][col_in_p]) = kbg_u[it];
        *reinterpret_cast<std::uint64_t*>(&lds.mat16k.wu_in.vb_p[panel].d[row][col_in_p]) = vb_u;
        prim::wait_lgkmcnt<0>();
    }
    prim::wait_lgkmcnt<0, true>();

    // ------------------------------------------------------------------------
    // Step 3: ALL 8 WAVES IN PARALLEL!
    //         Waves 0..3 -> W = Akk @ K_bg (4 panels)
    //         Waves 4..7 -> U = Akk @ V_b  (4 panels)
    // ------------------------------------------------------------------------
    const int is_u = wave_id >> 2;
    const int p = wave_id & 3;
    const prim::vec4_bf16 akk_00 = u64_to_bf16x4(
        *reinterpret_cast<const std::uint64_t*>(&lds.sq4k.akk_bf16[r][g * 4]));
    const prim::vec4_bf16 akk_10 = u64_to_bf16x4(
        *reinterpret_cast<const std::uint64_t*>(&lds.sq4k.akk_bf16[16 + r][g * 4]));
    const prim::vec4_bf16 akk_11 = u64_to_bf16x4(
        *reinterpret_cast<const std::uint64_t*>(&lds.sq4k.akk_bf16[16 + r][16 + g * 4]));

    const auto* rhs_panel = (is_u == 0) ? &lds.mat16k.wu_in.kbg_p[p].d[0][0] : &lds.mat16k.wu_in.vb_p[p].d[0][0];
    const prim::Bf16x8 rhs0 = prim::ds_read_m32x16_bf16(rhs_panel + lane * 8);
    const prim::Bf16x8 rhs1 = prim::ds_read_m32x16_bf16(rhs_panel + 512 + lane * 8);
    const prim::vec4_fp32 z4{0.0F, 0.0F, 0.0F, 0.0F};
    const prim::vec4_fp32 out00 = dev::mmac_bf16(akk_00, rhs0.b16x4[0], z4);
    const prim::vec4_fp32 out01 = dev::mmac_bf16(akk_00, rhs0.b16x4[1], z4);
    prim::vec4_fp32 out10 = dev::mmac_bf16(akk_10, rhs0.b16x4[0], z4);
    prim::vec4_fp32 out11 = dev::mmac_bf16(akk_10, rhs0.b16x4[1], z4);
    out10 = dev::mmac_bf16(akk_11, rhs1.b16x4[0], out10);
    out11 = dev::mmac_bf16(akk_11, rhs1.b16x4[1], out11);

    prim::vec4_bf16 ob00, ob01, ob10, ob11;
    mmac_pair_to_contig_bf16x4(out00, out01, r, g, ob00, ob01);
    mmac_pair_to_contig_bf16x4(out10, out11, r, g, ob10, ob11);

    // Stage W & U through dead lds.mat16k (0 extra LDS!) -> 512-thread 100% contiguous burst stores!
    prim::wait_lgkmcnt<0, true>();
    if (is_u == 0) {
        const int c4_0 = p * 8 + g;
        lds.mat16k.l_in.kpos_u64[swiz128_u64(r, c4_0)] = bf16x4_to_u64(ob00);
        lds.mat16k.l_in.kpos_u64[swiz128_u64(r, c4_0 + 4)] = bf16x4_to_u64(ob01);
        lds.mat16k.l_in.kpos_u64[swiz128_u64(16 + r, c4_0)] = bf16x4_to_u64(ob10);
        lds.mat16k.l_in.kpos_u64[swiz128_u64(16 + r, c4_0 + 4)] = bf16x4_to_u64(ob11);
    } else {
        const int c4_0 = p * 8 + g;
        lds.mat16k.l_in.kneg_u64[swiz128_u64(r, c4_0)] = bf16x4_to_u64(ob00);
        lds.mat16k.l_in.kneg_u64[swiz128_u64(r, c4_0 + 4)] = bf16x4_to_u64(ob01);
        lds.mat16k.l_in.kneg_u64[swiz128_u64(16 + r, c4_0)] = bf16x4_to_u64(ob10);
        lds.mat16k.l_in.kneg_u64[swiz128_u64(16 + r, c4_0 + 4)] = bf16x4_to_u64(ob11);
    }
    prim::wait_lgkmcnt<0, true>();

    auto* w_dst_u64 = dev::as_global_mut<std::uint64_t>(tape + KdaBwdTapeLayout::kWOrDzOff);
    auto* u_dst_u64 = dev::as_global_mut<std::uint64_t>(tape + KdaBwdTapeLayout::kUOrYOff);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 512;
        const int row = idx >> 5;
        const int c4 = idx & 31;
        w_dst_u64[idx] = lds.mat16k.l_in.kpos_u64[swiz128_u64(row, c4)];
        const int u_p = idx >> 8;          // 0..3 (panel-major: 256 u64 per panel!)
        const int u_in = idx & 255;        // 0..255
        const int u_row = u_in >> 3;       // 0..31
        const int u_c4 = (u_p << 3) | (u_in & 7);
        u_dst_u64[idx] = lds.mat16k.l_in.kneg_u64[swiz128_u64(u_row, u_c4)];
    }
}

// ============================================================================
// Stage 1a: FULL_WITH_H Chunk-Parallel BFP9 Pack + Y = U - W @ H_saved
// Grid: (total_chunks, Hv), Block: 256 (4 waves), LDS: 8,192 B (3+ CTAs/CU!)
// ============================================================================
__global__ __launch_bounds__(256, 3)
void kda_bwd_fullh_y_kernel(
    const void* saved_h_ptr,
    std::uint8_t* tape_base,
    const std::int64_t* d_cu_seqlens,
    const std::int64_t* d_chunk_offsets,
    int is_varlen,
    int per_seq_tokens,
    int num_sequences,
    int total_chunks,
    int Hv) {
#pragma clang fp contract(off)
    __shared__ std::uint64_t w_lds[32 * 32];  // 8 KiB (swiz128_u64)

    const int hv = static_cast<int>(blockIdx.x);
    const int chunk_id = static_cast<int>(blockIdx.y);
    std::int64_t tok0 = 0;
    int rows = 0, seq = 0, lc = 0, seq_chunks = 0;
    if (!dev::locate_chunk_span(is_varlen, per_seq_tokens, num_sequences, total_chunks,
                                d_cu_seqlens, d_chunk_offsets, chunk_id,
                                tok0, rows, seq, lc, seq_chunks)) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;

    const std::size_t ch_hv =
        static_cast<std::size_t>(chunk_id) * static_cast<std::size_t>(Hv) + static_cast<std::size_t>(hv);
    std::uint8_t* tape = tape_base + ch_hv * KdaBwdTapeLayout::kStrideBytes;
    const std::uint16_t* h_saved_head =
        static_cast<const std::uint16_t*>(saved_h_ptr) + ch_hv * static_cast<std::size_t>(kStateElems);

    // Load W [32, 128] into swizzled LDS
    const auto* w_src = dev::as_global_const<std::uint64_t>(tape + KdaBwdTapeLayout::kWOrDzOff);
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        const int row = idx >> 5;
        const int c4 = idx & 31;
        w_lds[swiz128_u64(row, c4)] = w_src[idx];
    }
    prim::wait_lgkmcnt<0, true>();

    // 2 passes of 64 V-cols (4 waves x 16 V-cols each)
    for (int half_v = 0; half_v < 2; ++half_v) {
        const int v_tile_idx = half_v * 4 + wave_id;  // 0..7 (each = 16 V-cols)
        const int vp = v_tile_idx >> 1;
        const int vh = v_tile_idx & 1;
        const int v_base = v_tile_idx * 16;

        // Load canonical K-first BF16 saved_h_ptr -> H^T tiles & pack BFP9 + compute W @ H
        prim::vec4_fp32 wh0{0.0F, 0.0F, 0.0F, 0.0F};
        prim::vec4_fp32 wh1{0.0F, 0.0F, 0.0F, 0.0F};

        std::uint64_t bit9_my = 0ull;
        std::uint32_t sexp_my = 0u;
        for (int kt = 0; kt < 8; ++kt) {
            const prim::vec4_fp32 ht_k = load_state_ht_tile16x16(
                h_saved_head, /*state_v_first=*/0, /*state_is_bf16=*/1, v_base, kt * 16, r, g);
            bfp9_pack_ht_tile16x16_accum(
                ht_k, tape, KdaBwdTapeLayout::kHMantOff,
                vp, vh, kt * 16, r, g, kt, bit9_my, sexp_my);

            const prim::vec4_bf16 hb = pack_f32x4_bf16_fast(dev::mmac_to_contig_f32x4(ht_k, r, g));
            const int c4 = kt * 4 + g;
            const prim::vec4_bf16 w0 = u64_to_bf16x4(w_lds[swiz128_u64(r, c4)]);
            const prim::vec4_bf16 w1 = u64_to_bf16x4(w_lds[swiz128_u64(16 + r, c4)]);
            wh0 = dev::mmac_bf16(w0, hb, wh0);
            wh1 = dev::mmac_bf16(w1, hb, wh1);
        }
        bfp9_flush_meta_tiles<8>(
            tape, KdaBwdTapeLayout::kHMetaOff, vp, vh, 0, r, g, bit9_my, sexp_my);

        const prim::vec4_fp32 wh0_c = dev::mmac_to_contig_f32x4(wh0, r, g);
        const prim::vec4_fp32 wh1_c = dev::mmac_to_contig_f32x4(wh1, r, g);

        std::uint8_t* y_panel =
            tape + KdaBwdTapeLayout::kUOrYOff + static_cast<std::size_t>(vp) * KdaBwdTapeLayout::kPanel32x32Bytes;
        const std::size_t off0 = (static_cast<std::size_t>(r) * 32u + static_cast<std::size_t>(vh * 16 + g * 4)) * 2u;
        const std::size_t off1 =
            (static_cast<std::size_t>(16 + r) * 32u + static_cast<std::size_t>(vh * 16 + g * 4)) * 2u;

        const prim::vec4_fp32 u0 = unpack_bf16x4_f32(u64_to_bf16x4(*dev::as_global_const<std::uint64_t>(y_panel + off0)));
        const prim::vec4_fp32 u1 = unpack_bf16x4_f32(u64_to_bf16x4(*dev::as_global_const<std::uint64_t>(y_panel + off1)));

        const std::uint32_t m0 = dev::mask_gt_i32(rows, r);
        const std::uint32_t m1 = dev::mask_gt_i32(rows, 16 + r);
        prim::vec4_fp32 y0{}, y1{};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            y0[j] = dev::f32_mask(m0, u0[j] - wh0_c[j]);
            y1[j] = dev::f32_mask(m1, u1[j] - wh1_c[j]);
        }
        *dev::as_global_mut<std::uint64_t>(y_panel + off0) = bf16x4_to_u64(pack_f32x4_bf16_fast(y0));
        *dev::as_global_mut<std::uint64_t>(y_panel + off1) = bf16x4_to_u64(pack_f32x4_bf16_fast(y1));
    }
}

// ============================================================================
// Stage 1b: CU-Aware Split-V Forward Replay State Scan (SV=8/4/2/1 [16/32/64/128])
// Grid: (S * Hv, 128 / VSub), Block: 256 (VSub<=64) or 512 (VSub=128)
// ============================================================================
template <int VSub>
struct Stage1Lds {
    static_assert(VSub == 16 || VSub == 32 || VSub == 64 || VSub == 128);
    union {
        std::uint64_t w_u64[32 * 32];             // 8 KiB (swiz128_u64)
        Panel32x32<VSub == 128> kg_p[4];          // 8,192 B (VSub<=64) or 8,256 B (VSub=128)
    } work8k;
    union {
        float y_part[VSub <= 32 ? 32 : 1][VSub == 16 ? 49 : 32]; // 6,272 B (VSub=16) or 4 KiB (VSub=32)
        Panel32x32<VSub == 128> y_p[VSub < 32 ? 1 : (VSub / 32)];
    } y4k;
    float exp_g_last[128];                        // 512 B
};
static_assert(sizeof(Stage1Lds<16>) <= 16384u && sizeof(Stage1Lds<32>) <= 12800u &&
              sizeof(Stage1Lds<64>) <= 12800u && sizeof(Stage1Lds<128>) <= 21504u);

template <int VSub>
__global__ __launch_bounds__((VSub == 128 ? 512 : 256), (VSub == 128 ? 4 : 3))
void kda_bwd_replay_state_kernel(
    const void* k_ptr,
    const float* g_cum_ptr,
    const void* initial_state_ptr,
    std::uint8_t* tape_base,
    const std::int64_t* d_cu_seqlens,
    const std::int64_t* d_chunk_offsets,
    int is_varlen,
    int per_seq_tokens,
    int Hq,
    int Hv,
    int gva,
    int state_v_first,
    int init_state_bf16) {
#pragma clang fp contract(off)
    __shared__ Stage1Lds<VSub> lds;
    constexpr int kThreads = (VSub == 128) ? 512 : 256;
    constexpr int kLoadIters = 1024 / kThreads;  // 2 for VSub=128, 4 for VSub<=64

    const std::uint32_t seq_hv_u = prim::readfirstlane_u32(static_cast<std::uint32_t>(blockIdx.x));
    const std::uint32_t vs_u = prim::readfirstlane_u32(static_cast<std::uint32_t>(blockIdx.y));
    const int seq_hv = static_cast<int>(seq_hv_u);
    const int seq = static_cast<int>(prim::readfirstlane_u32(seq_hv_u / static_cast<std::uint32_t>(Hv)));
    const int hv = prim::readfirstlane(seq_hv - seq * Hv);
    const int hq = static_cast<int>(prim::readfirstlane_u32(
        static_cast<std::uint32_t>(hv) / static_cast<std::uint32_t>(gva)));

    const KdaBwdSeqSpan sp = locate_seq_span(is_varlen, per_seq_tokens, d_cu_seqlens, d_chunk_offsets, seq);
    if (sp.seq_chunks <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const std::uint32_t wave_u = prim::readfirstlane_u32(static_cast<std::uint32_t>(tid) >> 6u);
    const int wave_id = static_cast<int>(wave_u);
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;
    //   VSub=128: 8 waves own 8x16_V cols x ALL 128_K (KTiles=8, k_off=0)
    //   VSub=64:  4 waves own 4x16_V cols x ALL 128_K (KTiles=8, k_off=0)
    //   VSub=32:  w_v=wave_id&1 owns 16_V cols, w_k=wave_id>>1 owns 64_K (KTiles=4, k_off=w_k*64)
    //   VSub=16:  w_v=0 owns 16_V cols, w_k=wave_id owns 32_K (KTiles=2, k_off=w_k*32)
    constexpr int kKTiles = (VSub == 16) ? 2 : ((VSub == 32) ? 4 : 8);
    const std::uint32_t w_v_u = (VSub == 16) ? 0u : ((VSub == 32) ? (wave_u & 1u) : wave_u);
    const std::uint32_t w_k_u = (VSub == 16) ? wave_u : ((VSub == 32) ? (wave_u >> 1u) : 0u);
    const int w_v = static_cast<int>(w_v_u);
    const int w_k = static_cast<int>(w_k_u);
    const int k_tile_off = w_k * kKTiles;
    const int k_base_w = k_tile_off * 16;
    const std::uint32_t v_base_cta_u = vs_u * static_cast<std::uint32_t>(VSub);
    const std::uint32_t v_base_w_u = v_base_cta_u + w_v_u * 16u;
    const int v_base_w = static_cast<int>(v_base_w_u);
    const int vp_w = static_cast<int>(prim::readfirstlane_u32(v_base_w_u >> 5u));
    const int vh_w = static_cast<int>(prim::readfirstlane_u32((v_base_w_u >> 4u) & 1u));
    const int lds_vh_w = (VSub == 16) ? 0 : vh_w;
    const int lp_w = static_cast<int>((VSub <= 32) ? 0u : (w_v_u >> 1u));

    // Load initial H^T into FP32 registers
    const void* h0_head = nullptr;
    if (initial_state_ptr != nullptr) {
        const std::size_t elem_sz = (init_state_bf16 != 0) ? 2u : 4u;
        h0_head = static_cast<const std::uint8_t*>(initial_state_ptr) +
                  static_cast<std::size_t>(seq_hv) * static_cast<std::size_t>(kStateElems) * elem_sz;
    }

    prim::vec4_fp32 ht[kKTiles];
    #pragma unroll
    for (int kt = 0; kt < kKTiles; ++kt) {
        ht[kt] = load_state_ht_tile16x16(
            h0_head, state_v_first, init_state_bf16, v_base_w, k_base_w + kt * 16, r, g);
    }

    const std::size_t qk_tok_stride = static_cast<std::size_t>(Hq) * 128u;
    const std::size_t hv_tok_stride = static_cast<std::size_t>(Hv) * 128u;
    const std::size_t k_head_off = static_cast<std::size_t>(hq) * 128u;
    const std::size_t hv_head_off = static_cast<std::size_t>(hv) * 128u;
    const std::size_t tape_chunk_step = static_cast<std::size_t>(Hv) * KdaBwdTapeLayout::kStrideBytes;
    const auto* k_g = dev::as_global_const<std::uint16_t>(k_ptr);
    const auto* gc_g = dev::as_global_const<float>(g_cum_ptr);

    std::uint8_t* tape = tape_base +
        (static_cast<std::size_t>(sp.chunk0) * static_cast<std::size_t>(Hv) +
         static_cast<std::size_t>(hv)) * KdaBwdTapeLayout::kStrideBytes;
    std::int64_t tok0 = sp.tok0;
    std::int64_t rem = sp.seq_tokens;

    for (int lc = 0; lc < sp.seq_chunks; ++lc, tape += tape_chunk_step, tok0 += kChunkSize, rem -= kChunkSize) {
        const int rows = (rem < kChunkSize) ? static_cast<int>(rem) : kChunkSize;

        // 1. Pack current H_before (BFP9, batched 2-store metadata!) + load W [32, 128] into LDS
        const auto* w_src = dev::as_global_const<std::uint64_t>(tape + KdaBwdTapeLayout::kWOrDzOff);
        #pragma unroll
        for (int it = 0; it < kLoadIters; ++it) {
            const int idx = tid + it * kThreads;
            const int row = idx >> 5;
            const int c4 = idx & 31;
            lds.work8k.w_u64[swiz128_u64(row, c4)] = w_src[idx];
        }
        {
            std::uint64_t bit9_my = 0ull;
            std::uint32_t sexp_my = 0u;
            #pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                bfp9_pack_ht_tile16x16_accum(
                    ht[kt], tape, KdaBwdTapeLayout::kHMantOff,
                    vp_w, vh_w, k_base_w + kt * 16, r, g, kt, bit9_my, sexp_my);
            }
            bfp9_flush_meta_tiles<kKTiles>(
                tape, KdaBwdTapeLayout::kHMetaOff, vp_w, vh_w, k_base_w, r, g, bit9_my, sexp_my);
        }
        prim::wait_lgkmcnt<0, true>();

        // 2. Compute Y[:, v_slice] = U[:, v_slice] - W @ H[:, v_slice]
        prim::vec4_fp32 wh0{0.0F, 0.0F, 0.0F, 0.0F};
        prim::vec4_fp32 wh1{0.0F, 0.0F, 0.0F, 0.0F};
        #pragma unroll
        for (int kt = 0; kt < kKTiles; kt += 2) {
            prim::vec4_bf16 hb0, hb1;
            mmac_pair_to_contig_bf16x4(ht[kt], ht[kt + 1], r, g, hb0, hb1);
            const int c4_0 = (k_tile_off + kt) * 4 + g;
            const int c4_1 = (k_tile_off + kt + 1) * 4 + g;
            wh0 = dev::mmac_bf16(u64_to_bf16x4(lds.work8k.w_u64[swiz128_u64(r, c4_0)]), hb0, wh0);
            wh1 = dev::mmac_bf16(u64_to_bf16x4(lds.work8k.w_u64[swiz128_u64(16 + r, c4_0)]), hb0, wh1);
            wh0 = dev::mmac_bf16(u64_to_bf16x4(lds.work8k.w_u64[swiz128_u64(r, c4_1)]), hb1, wh0);
            wh1 = dev::mmac_bf16(u64_to_bf16x4(lds.work8k.w_u64[swiz128_u64(16 + r, c4_1)]), hb1, wh1);
        }

        prim::vec4_fp32 wh0_c = dev::mmac_to_contig_f32x4(wh0, r, g);
        prim::vec4_fp32 wh1_c = dev::mmac_to_contig_f32x4(wh1, r, g);

        if constexpr (VSub == 16) {
            if (w_k != 0) {
                const int col0 = (w_k - 1) * 16 + g * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lds.y4k.y_part[r][col0 + j] = wh0_c[j];
                    lds.y4k.y_part[16 + r][col0 + j] = wh1_c[j];
                }
            }
            prim::wait_lgkmcnt<0, true>();
            if (w_k == 0) {
                const int c0 = g * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wh0_c[j] = (wh0_c[j] + lds.y4k.y_part[r][c0 + j]) +
                               (lds.y4k.y_part[r][16 + c0 + j] + lds.y4k.y_part[r][32 + c0 + j]);
                    wh1_c[j] = (wh1_c[j] + lds.y4k.y_part[16 + r][c0 + j]) +
                               (lds.y4k.y_part[16 + r][16 + c0 + j] + lds.y4k.y_part[16 + r][32 + c0 + j]);
                }
            }
            prim::wait_lgkmcnt<0, true>();
        } else if constexpr (VSub == 32) {
            // 2-wave K-split reduction via zero-byte XOR-swizzled y_part [32, 32] FP32 (0% BC, 5blk/20w!)
            if (w_k != 0) {
                const int col0 = w_v * 16 + g * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lds.y4k.y_part[r][(col0 + j) ^ (r & 15)] = wh0_c[j];
                    lds.y4k.y_part[16 + r][(col0 + j) ^ ((16 + r) & 15)] = wh1_c[j];
                }
            }
            prim::wait_lgkmcnt<0, true>();
            if (w_k == 0) {
                const int col0 = w_v * 16 + g * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wh0_c[j] += lds.y4k.y_part[r][(col0 + j) ^ (r & 15)];
                    wh1_c[j] += lds.y4k.y_part[16 + r][(col0 + j) ^ ((16 + r) & 15)];
                }
            }
            prim::wait_lgkmcnt<0, true>();
        }

        if (w_k == 0) {
            std::uint8_t* y_panel =
                tape + KdaBwdTapeLayout::kUOrYOff +
                static_cast<std::size_t>(vp_w) * KdaBwdTapeLayout::kPanel32x32Bytes;
            const std::size_t off0 =
                (static_cast<std::size_t>(r) * 32u + static_cast<std::size_t>(vh_w * 16 + g * 4)) * 2u;
            const std::size_t off1 =
                (static_cast<std::size_t>(16 + r) * 32u + static_cast<std::size_t>(vh_w * 16 + g * 4)) * 2u;

            const prim::vec4_fp32 u0 = unpack_bf16x4_f32(u64_to_bf16x4(
                *dev::as_global_const<std::uint64_t>(y_panel + off0)));
            const prim::vec4_fp32 u1 = unpack_bf16x4_f32(u64_to_bf16x4(
                *dev::as_global_const<std::uint64_t>(y_panel + off1)));

            const std::uint32_t m0 = dev::mask_gt_i32(rows, r);
            const std::uint32_t m1 = dev::mask_gt_i32(rows, 16 + r);
            prim::vec4_fp32 y0{}, y1{};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                y0[j] = dev::f32_mask(m0, u0[j] - wh0_c[j]);
                y1[j] = dev::f32_mask(m1, u1[j] - wh1_c[j]);
            }
            const std::uint64_t y0_u = bf16x4_to_u64(pack_f32x4_bf16_fast(y0));
            const std::uint64_t y1_u = bf16x4_to_u64(pack_f32x4_bf16_fast(y1));
            *dev::as_global_mut<std::uint64_t>(y_panel + off0) = y0_u;
            *dev::as_global_mut<std::uint64_t>(y_panel + off1) = y1_u;

            *reinterpret_cast<std::uint64_t*>(&lds.y4k.y_p[lp_w].d[r][lds_vh_w * 16 + g * 4]) = y0_u;
            *reinterpret_cast<std::uint64_t*>(&lds.y4k.y_p[lp_w].d[16 + r][lds_vh_w * 16 + g * 4]) = y1_u;
        }

        // 3. Advance H^T = exp2(g_last) * H^T + Y^T @ Kg (skip on final chunk!)
        if (lc + 1 < sp.seq_chunks) {
            prim::wait_lgkmcnt<0, true>();
            const std::size_t g_last_base =
                static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(rows - 1)) * hv_tok_stride + hv_head_off;
            if (tid < 128) {
                lds.exp_g_last[tid] = dev::hw_exp2_f32(gc_g[g_last_base + static_cast<std::size_t>(tid)]);
            }

            // Build Kg = K * exp2(g_last - g_cum) into 4 panels
            #pragma unroll
            for (int it = 0; it < kLoadIters; ++it) {
                const int idx = tid + it * kThreads;
                const int row = idx >> 5;
                const int c4 = idx & 31;
                const int panel = c4 >> 3;
                const int col_in_p = (c4 & 7) * 4;
                const int d0 = c4 * 4;
                std::uint64_t kg_u = 0ull;
                if (row < rows) {
                    const std::size_t k_off_e =
                        static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(row)) * qk_tok_stride +
                        k_head_off + static_cast<std::size_t>(d0);
                    const std::size_t g_off_e =
                        static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(row)) * hv_tok_stride +
                        hv_head_off + static_cast<std::size_t>(d0);
                    const prim::vec4_fp32 kv = unpack_bf16x4_f32(u64_to_bf16x4(
                        gload<std::uint64_t>(k_g + k_off_e)));
                    const prim::vec4_uint gv_u = gload<prim::vec4_uint>(gc_g + g_off_e);
                    const prim::vec4_uint gl_u = gload<prim::vec4_uint>(gc_g + g_last_base + d0);
                    prim::vec4_fp32 gv{}, gl{}, kg_f{};
                    __builtin_memcpy(&gv, &gv_u, 16u);
                    __builtin_memcpy(&gl, &gl_u, 16u);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        kg_f[j] = kv[j] * dev::hw_exp2_f32(gl[j] - gv[j]);
                    }
                    kg_u = bf16x4_to_u64(pack_f32x4_bf16_fast(kg_f));
                }
                *reinterpret_cast<std::uint64_t*>(&lds.work8k.kg_p[panel].d[row][col_in_p]) = kg_u;
            }
            prim::wait_lgkmcnt<0, true>();

            // Read Y^T (2x16_T slices) via ds_read_m32x16_bf16
            const prim::Bf16x8 yt0 = prim::ds_read_m32x16_bf16(&lds.y4k.y_p[lp_w].d[0][0] + lane * 8);
            const prim::Bf16x8 yt1 = prim::ds_read_m32x16_bf16(&lds.y4k.y_p[lp_w].d[16][0] + lane * 8);
            const prim::vec4_bf16 ya0 = select_bf16x4_half(yt0, lds_vh_w);
            const prim::vec4_bf16 ya1 = select_bf16x4_half(yt1, lds_vh_w);

            // Decay H^T and accumulate Y^T @ Kg
            #pragma unroll
            for (int kp_loc = 0; kp_loc < kKTiles / 2; ++kp_loc) {
                const int kp = (k_tile_off >> 1) + kp_loc;
                const int kt0 = kp_loc * 2;
                const int kt1 = kt0 + 1;
                const prim::vec4_fp32 dec0{
                    lds.exp_g_last[kp * 32 + dev::mmac_col_in_tile16(g, 0)],
                    lds.exp_g_last[kp * 32 + dev::mmac_col_in_tile16(g, 1)],
                    lds.exp_g_last[kp * 32 + dev::mmac_col_in_tile16(g, 2)],
                    lds.exp_g_last[kp * 32 + dev::mmac_col_in_tile16(g, 3)]};
                const prim::vec4_fp32 dec1{
                    lds.exp_g_last[kp * 32 + 16 + dev::mmac_col_in_tile16(g, 0)],
                    lds.exp_g_last[kp * 32 + 16 + dev::mmac_col_in_tile16(g, 1)],
                    lds.exp_g_last[kp * 32 + 16 + dev::mmac_col_in_tile16(g, 2)],
                    lds.exp_g_last[kp * 32 + 16 + dev::mmac_col_in_tile16(g, 3)]};
                ht[kt0] = pk_mul4_v(ht[kt0], dec0);
                ht[kt1] = pk_mul4_v(ht[kt1], dec1);

                const prim::Bf16x8 kg0 = prim::ds_read_m32x16_bf16(&lds.work8k.kg_p[kp].d[0][0] + lane * 8);
                const prim::Bf16x8 kg1 = prim::ds_read_m32x16_bf16(&lds.work8k.kg_p[kp].d[16][0] + lane * 8);
                ht[kt0] = dev::mmac_bf16(ya0, kg0.b16x4[0], ht[kt0]);
                ht[kt1] = dev::mmac_bf16(ya0, kg0.b16x4[1], ht[kt1]);
                ht[kt0] = dev::mmac_bf16(ya1, kg1.b16x4[0], ht[kt0]);
                ht[kt1] = dev::mmac_bf16(ya1, kg1.b16x4[1], ht[kt1]);
            }
            prim::wait_lgkmcnt<0, true>();
        }
    }
}

// ============================================================================
// Stage 2: Split-V Reverse dH Scan (SV=4 [32], SV=2 [64], SV=1 [128])
// Aqk|Akk^T pre-packed by Stage 0 in tape.akk -> 0 Aqk recompute, 8 barriers,
// LDS <= 19,264 B <= 21,504 B for ALL VSub in {32, 64, 128}!
// ============================================================================
struct KdaBwdRevArgs {
    const void* q_ptr;
    const void* k_ptr;
    const float* g_cum_ptr;
    const void* beta_ptr;
    const void* dout_ptr;
    const float* dht_ptr;
    void* dv_ptr;
    float* dh0_ptr;
    std::uint8_t* tape_base;
    const std::int64_t* d_cu_seqlens;
    const std::int64_t* d_chunk_offsets;
    int is_varlen;
    int per_seq_tokens;
    int Hq;
    int Hv;
    int gva;
    float scale;
    int state_v_first;
    int gating_fp32;
    int fuse_beta_sig;
    int allow_neg_eig;
};

struct Stage2Meta {
    std::int64_t tok0;
    std::int64_t seq_tokens;
    std::int64_t chunk0;
    int seq_chunks;
    int seq_hv;
    int vs;
    int hv;
    int hq;
};

template <int VSub>
struct Stage2Lds {
    static_assert(VSub == 16 || VSub == 32 || VSub == 64 || VSub == 128);
    union {
        std::uint64_t mat_u64[32 * 32];             // 8 KiB (swiz128_u64: Kg)
        Panel32x32<VSub == 128> mat_p[4];           // 8,192 B or 8,256 B (-K_bg / Qg)
    } k8k;
    union {
        float dy_part[VSub <= 32 ? 32 : 1][VSub == 16 ? 49 : 33]; // 6,272 B (VSub=16) or 4,224 B (VSub=32)
        Panel32x32<VSub == 128> v_p[VSub < 32 ? 1 : (VSub / 32)];
    } v8k;
    std::uint16_t sq32[32][32];                     // 2 KiB (Aqk -> Akk, row-major BF16)
    float exp_g_last[128];                          // 512 B
    float beta[32];                                 // 128 B
    KdaBwdRevArgs kargs;                            // 136 B
    Stage2Meta meta;                                //  48 B
};
static_assert(sizeof(Stage2Lds<16>) <= 21504u && sizeof(Stage2Lds<32>) <= 21504u &&
              sizeof(Stage2Lds<64>) <= 21504u && sizeof(Stage2Lds<128>) <= 21504u);

template <int VSub>
__global__ __launch_bounds__((VSub == 128 ? 512 : 256), (VSub == 128 ? 4 : 3))
void kda_bwd_rev_state_kernel(KdaBwdRevArgs args) {
#pragma clang fp contract(off)
    __shared__ Stage2Lds<VSub> lds;
    constexpr int kThreads = (VSub == 128) ? 512 : 256;
    constexpr int kLoadIters = 1024 / kThreads;  // 2 for VSub=128, 4 for VSub<=64

    const int tid = static_cast<int>(threadIdx.x);
    stage_args_to_lds(lds.kargs, args, tid);
    prim::wait_lgkmcnt<0, true>();

    {
        const int Hv_i = lds_read_arg(lds.kargs.Hv);
        const int gva_i = lds_read_arg(lds.kargs.gva);
        const int seq_hv_i = prim::readfirstlane(static_cast<int>(blockIdx.x));
        const int vs_i = prim::readfirstlane(static_cast<int>(blockIdx.y));
        const int seq_i = prim::readfirstlane(seq_hv_i / Hv_i);
        const int hv_i = prim::readfirstlane(seq_hv_i - seq_i * Hv_i);
        const int hq_i = prim::readfirstlane(hv_i / gva_i);
        const KdaBwdSeqSpan sp_i = locate_seq_span(
            lds_read_arg(lds.kargs.is_varlen),
            lds_read_arg(lds.kargs.per_seq_tokens),
            lds_read_arg(lds.kargs.d_cu_seqlens),
            lds_read_arg(lds.kargs.d_chunk_offsets),
            seq_i);
        if (tid == 0) {
            lds.meta.tok0 = sp_i.tok0;
            lds.meta.seq_tokens = sp_i.seq_tokens;
            lds.meta.chunk0 = sp_i.chunk0;
            lds.meta.seq_chunks = sp_i.seq_chunks;
            lds.meta.seq_hv = seq_hv_i;
            lds.meta.vs = vs_i;
            lds.meta.hv = hv_i;
            lds.meta.hq = hq_i;
        }
    }
    prim::wait_lgkmcnt<0, true>();

    const int wave_id = prim::readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;

    constexpr int kKTiles = (VSub == 16) ? 2 : ((VSub == 32) ? 4 : 8);
    const int w_v = prim::readfirstlane((VSub == 16) ? 0 : ((VSub == 32) ? (wave_id & 1) : wave_id));
    const int w_k = prim::readfirstlane((VSub == 16) ? wave_id : ((VSub == 32) ? (wave_id >> 1) : 0));
    const int k_tile_off = w_k * kKTiles;
    const int k_base_w = k_tile_off * 16;
    const int v_base_cta = lds_read_arg(lds.meta.vs) * VSub;
    const int v_base_w = v_base_cta + w_v * 16;
    const int vp_w = prim::readfirstlane(v_base_w >> 5);
    const int vh_w = prim::readfirstlane((v_base_w >> 4) & 1);
    const int lds_vh_w = prim::readfirstlane((VSub == 16) ? 0 : vh_w);
    const int lp_w = prim::readfirstlane((VSub <= 32) ? 0 : (w_v >> 1));

    // Initialize dH^T from dht_ptr or 0
    prim::vec4_fp32 dht[kKTiles];
    {
        const float* dht_ptr_init = lds_read_arg(lds.kargs.dht_ptr);
        const int svf_init = lds_read_arg(lds.kargs.state_v_first);
        const int seq_hv_i = lds_read_arg(lds.meta.seq_hv);
        const float* dht_head = (dht_ptr_init != nullptr)
            ? (dht_ptr_init + static_cast<std::size_t>(seq_hv_i) * static_cast<std::size_t>(kStateElems))
            : nullptr;
        #pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            dht[kt] = load_state_ht_tile16x16(
                dht_head, svf_init, /*state_is_bf16=*/0, v_base_w, k_base_w + kt * 16, r, g);
        }
    }

    const int num_chunks_seq = lds_read_arg(lds.meta.seq_chunks);
    std::uint8_t* tape = lds_read_arg(lds.kargs.tape_base) +
        ((static_cast<std::size_t>(lds_read_arg(lds.meta.chunk0) + static_cast<std::int64_t>(num_chunks_seq - 1)) *
          static_cast<std::size_t>(static_cast<std::uint32_t>(lds_read_arg(lds.kargs.Hv))) +
          static_cast<std::size_t>(static_cast<std::uint32_t>(lds_read_arg(lds.meta.hv)))) *
         KdaBwdTapeLayout::kStrideBytes);

    for (int lc = num_chunks_seq - 1; lc >= 0; --lc) {
        const std::uint32_t Hv_now_u = static_cast<std::uint32_t>(lds_read_arg(lds.kargs.Hv));
        const std::uint32_t hv_now_u = static_cast<std::uint32_t>(lds_read_arg(lds.meta.hv));
        const std::int64_t lc_tok_off = static_cast<std::int64_t>(lc) * kChunkSize;
        const std::int64_t tok0 = lds_read_arg(lds.meta.tok0) + lc_tok_off;
        const std::int64_t rem = lds_read_arg(lds.meta.seq_tokens) - lc_tok_off;
        const std::uint32_t qk_tok_stride = static_cast<std::uint32_t>(lds_read_arg(lds.kargs.Hq)) << 7;
        const std::uint32_t qk_head_off = static_cast<std::uint32_t>(lds_read_arg(lds.meta.hq)) << 7;
        const std::uint32_t hv_tok_stride = Hv_now_u << 7;
        const std::uint32_t hv_head_off = hv_now_u << 7;
        const int rows = (rem < kChunkSize) ? static_cast<int>(rem) : kChunkSize;

        // 1. Pack current dH_end (BFP9, batched 2-store metadata!) + load exp_g_last, beta, Aqk, dO, Kg
        {
            std::uint64_t bit9_my = 0ull;
            std::uint32_t sexp_my = 0u;
            #pragma unroll
            for (int kt = 0; kt < kKTiles; ++kt) {
                bfp9_pack_ht_tile16x16_accum(
                    dht[kt], tape, KdaBwdTapeLayout::kDhMantOff,
                    vp_w, vh_w, k_base_w + kt * 16, r, g, kt, bit9_my, sexp_my);
            }
            bfp9_flush_meta_tiles<kKTiles>(
                tape, KdaBwdTapeLayout::kDhMetaOff, vp_w, vh_w, k_base_w, r, g, bit9_my, sexp_my);
        }
        const std::size_t g_last_base =
            static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(rows - 1)) * static_cast<std::size_t>(hv_tok_stride) +
            static_cast<std::size_t>(hv_head_off);
        {
            const auto* gc_g = dev::as_global_const<float>(lds_read_arg(lds.kargs.g_cum_ptr));
            if (tid < 128) {
                lds.exp_g_last[tid] = dev::hw_exp2_f32(gc_g[g_last_base + static_cast<std::size_t>(tid)]);
            }
        }
        if (tid < 32) {
            float b = 0.0F;
            if (tid < rows) {
                const std::int64_t b_idx = static_cast<std::int64_t>(
                    static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(tid)) *
                        static_cast<std::size_t>(Hv_now_u) +
                    static_cast<std::size_t>(hv_now_u));
                b = load_eff_beta_scalar(
                    lds_read_arg(lds.kargs.beta_ptr), b_idx,
                    lds_read_arg(lds.kargs.gating_fp32),
                    lds_read_arg(lds.kargs.fuse_beta_sig),
                    lds_read_arg(lds.kargs.allow_neg_eig));
            }
            lds.beta[tid] = b;
        }
        // Load Stage-0 combined tape.akk ONCE into comb_u (reused in Step 3 -> 0 global reload!)
        std::uint64_t comb_u = 0ull;
        if (tid < 256) {
            const auto* comb_src = dev::as_global_const<std::uint64_t>(tape + KdaBwdTapeLayout::kAkkOff);
            comb_u = comb_src[tid];
            const int r_a = tid >> 3;
            const int c0_a = (tid & 7) * 4;
            prim::vec4_bf16 v = u64_to_bf16x4(comb_u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const std::uint32_t keep = ~static_cast<std::uint32_t>((r_a - (c0_a + j)) >> 31);
                v[j] = static_cast<std::uint16_t>(v[j] & keep);
            }
            *reinterpret_cast<std::uint64_t*>(&lds.sq32[r_a][c0_a]) = bf16x4_to_u64(v);
        }
        // Load dO[:, v_slice] -> lds.v8k.v_p (loaded ONCE per chunk; kept in doa0/doa1 for Step 5!)
        {
            const auto* do_g = dev::as_global_const<std::uint16_t>(lds_read_arg(lds.kargs.dout_ptr));
            constexpr int kDoU64Count = (32 * VSub) / 4;
            for (int idx = tid; idx < kDoU64Count; idx += kThreads) {
                const int row = idx / (VSub / 4);
                const int c4 = idx - row * (VSub / 4);
                const int lp = c4 >> 3;
                const int col_in_p = (c4 & 7) * 4;
                std::uint64_t raw = 0ull;
                if (row < rows) {
                    const std::size_t off =
                        static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(row)) * static_cast<std::size_t>(hv_tok_stride) +
                        static_cast<std::size_t>(hv_head_off) + static_cast<std::size_t>(v_base_cta + c4 * 4);
                    raw = gload<std::uint64_t>(do_g + off);
                }
                *reinterpret_cast<std::uint64_t*>(&lds.v8k.v_p[lp].d[row][col_in_p]) = raw;
            }
        }
        // Build Kg = K * exp2(g_last - g_cum) -> lds.k8k.mat_u64;
        // For VSub == 128, ALSO retain k_saved[2] & eg_saved[2] = exp2(g_cum) for Step 5
        // -> KILLS 100% of Step 5 K reload, 100% of Step 5 g_cum reloads (3x -> 1x!), and 100% of Step 5 v_exp!
        std::uint64_t k_saved[VSub == 128 ? 2 : 1] = {};
        prim::vec4_fp32 eg_saved[VSub == 128 ? 2 : 1] = {};
        {
            const auto* k_g = dev::as_global_const<std::uint16_t>(lds_read_arg(lds.kargs.k_ptr));
            const auto* gc_g = dev::as_global_const<float>(lds_read_arg(lds.kargs.g_cum_ptr));
            #pragma unroll
            for (int it = 0; it < kLoadIters; ++it) {
                const int idx = tid + it * kThreads;
                const int row = idx >> 5;
                const int c4 = idx & 31;
                const int d0 = c4 * 4;
                std::uint64_t kg_u = 0ull;
                if (row < rows) {
                    const std::size_t k_off_e =
                        static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(row)) * static_cast<std::size_t>(qk_tok_stride) +
                        static_cast<std::size_t>(qk_head_off) + static_cast<std::size_t>(d0);
                    const std::size_t g_off_e =
                        static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(row)) * static_cast<std::size_t>(hv_tok_stride) +
                        static_cast<std::size_t>(hv_head_off) + static_cast<std::size_t>(d0);
                    const std::uint64_t ku = gload<std::uint64_t>(k_g + k_off_e);
                    const prim::vec4_fp32 kv = unpack_bf16x4_f32(u64_to_bf16x4(ku));
                    const prim::vec4_uint gv_u = gload<prim::vec4_uint>(gc_g + g_off_e);
                    const prim::vec4_uint gl_u = gload<prim::vec4_uint>(gc_g + g_last_base + d0);
                    prim::vec4_fp32 gv{}, gl{}, kg_f{};
                    __builtin_memcpy(&gv, &gv_u, 16u);
                    __builtin_memcpy(&gl, &gl_u, 16u);
                    if constexpr (VSub == 128) {
                        k_saved[it] = ku;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            kg_f[j] = kv[j] * dev::hw_exp2_f32(gl[j] - gv[j]);
                            eg_saved[it][j] = dev::hw_exp2_f32(gv[j]);
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            kg_f[j] = kv[j] * dev::hw_exp2_f32(gl[j] - gv[j]);
                        }
                    }
                    kg_u = bf16x4_to_u64(pack_f32x4_bf16_fast(kg_f));
                }
                lds.k8k.mat_u64[swiz128_u64(row, c4)] = kg_u;
            }
        }
        prim::wait_lgkmcnt<0, true>();

        // 2. dY = Aqk^T @ dO + Kg @ dH (retain doa0, doa1 = dO^T in 4 VGPRs for Step 5b!)
        const prim::Bf16x8 do0_all = prim::ds_read_m32x16_bf16(&lds.v8k.v_p[lp_w].d[0][0] + lane * 8);
        const prim::Bf16x8 do1_all = prim::ds_read_m32x16_bf16(&lds.v8k.v_p[lp_w].d[16][0] + lane * 8);
        const prim::vec4_bf16 doa0 = select_bf16x4_half(do0_all, lds_vh_w);
        const prim::vec4_bf16 doa1 = select_bf16x4_half(do1_all, lds_vh_w);

        prim::vec4_fp32 dy0{0.0F, 0.0F, 0.0F, 0.0F};
        prim::vec4_fp32 dy1{0.0F, 0.0F, 0.0F, 0.0F};
        if (w_k == 0) {
            const prim::Bf16x8 aqk_t0 = prim::ds_read_m32x16_bf16(&lds.sq32[0][0] + lane * 8);
            const prim::Bf16x8 aqk_t1 = prim::ds_read_m32x16_bf16(&lds.sq32[16][0] + lane * 8);
            dy0 = dev::mmac_bf16(aqk_t0.b16x4[0], doa0, dy0);
            dy0 = dev::mmac_bf16(aqk_t1.b16x4[0], doa1, dy0);
            dy1 = dev::mmac_bf16(aqk_t1.b16x4[1], doa1, dy1);
        }
        #pragma unroll
        for (int kt = 0; kt < kKTiles; kt += 2) {
            prim::vec4_bf16 dhb0, dhb1;
            mmac_pair_to_contig_bf16x4(dht[kt], dht[kt + 1], r, g, dhb0, dhb1);
            const int c4_0 = (k_tile_off + kt) * 4 + g;
            const int c4_1 = (k_tile_off + kt + 1) * 4 + g;
            dy0 = dev::mmac_bf16(u64_to_bf16x4(lds.k8k.mat_u64[swiz128_u64(r, c4_0)]), dhb0, dy0);
            dy1 = dev::mmac_bf16(u64_to_bf16x4(lds.k8k.mat_u64[swiz128_u64(16 + r, c4_0)]), dhb0, dy1);
            dy0 = dev::mmac_bf16(u64_to_bf16x4(lds.k8k.mat_u64[swiz128_u64(r, c4_1)]), dhb1, dy0);
            dy1 = dev::mmac_bf16(u64_to_bf16x4(lds.k8k.mat_u64[swiz128_u64(16 + r, c4_1)]), dhb1, dy1);
        }

        prim::vec4_fp32 dy0_c = dev::mmac_to_contig_f32x4(dy0, r, g);
        prim::vec4_fp32 dy1_c = dev::mmac_to_contig_f32x4(dy1, r, g);

        // Barrier so all waves finish reading Aqk (sq32) & dO (v8k) before overwriting!
        prim::wait_lgkmcnt<0, true>();
        if constexpr (VSub == 16) {
            if (w_k != 0) {
                const int col0 = (w_k - 1) * 16 + g * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lds.v8k.dy_part[r][col0 + j] = dy0_c[j];
                    lds.v8k.dy_part[16 + r][col0 + j] = dy1_c[j];
                }
            }
            prim::wait_lgkmcnt<0, true>();
            if (w_k == 0) {
                const int c0 = g * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dy0_c[j] = (dy0_c[j] + lds.v8k.dy_part[r][c0 + j]) +
                               (lds.v8k.dy_part[r][16 + c0 + j] + lds.v8k.dy_part[r][32 + c0 + j]);
                    dy1_c[j] = (dy1_c[j] + lds.v8k.dy_part[16 + r][c0 + j]) +
                               (lds.v8k.dy_part[16 + r][16 + c0 + j] + lds.v8k.dy_part[16 + r][32 + c0 + j]);
                }
            }
            prim::wait_lgkmcnt<0, true>();
        } else if constexpr (VSub == 32) {
            if (w_k != 0) {
                const int col0 = w_v * 16 + g * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lds.v8k.dy_part[r][col0 + j] = dy0_c[j];
                    lds.v8k.dy_part[16 + r][col0 + j] = dy1_c[j];
                }
            }
            prim::wait_lgkmcnt<0, true>();
            if (w_k == 0) {
                const int col0 = w_v * 16 + g * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dy0_c[j] += lds.v8k.dy_part[r][col0 + j];
                    dy1_c[j] += lds.v8k.dy_part[16 + r][col0 + j];
                }
            }
            prim::wait_lgkmcnt<0, true>();
        }

        // 3. Unpack Akk directly from register comb_u (0 global reads, 0 global_load_ushort!) + store dY -> v8k
        if (tid < 256) {
            // Anchor tid_s3 so Clang 22 LICM does not hoist r_a<c0_a / r_a<=c0_a+3 SGPR masks across the lc loop.
            const int tid_s3 = bwd_no_licm_v32(tid);
            const int r_a = tid_s3 >> 3;
            const int c0_a = (tid_s3 & 7) * 4;
            const prim::vec4_bf16 v = u64_to_bf16x4(comb_u);
            if (r_a < c0_a) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lds.sq32[c0_a + j][r_a] = v[j];
                    lds.sq32[r_a][c0_a + j] = 0u;
                }
            } else if (r_a <= c0_a + 3) {
                #pragma nounroll
                for (int j = 0; j < 4; ++j) {
                    const int c_a = c0_a + j;
                    if (r_a < c_a) {
                        lds.sq32[c_a][r_a] = v[j];
                        lds.sq32[r_a][c_a] = 0u;
                    } else if (r_a == c_a) {
                        lds.sq32[r_a][r_a] = 0x3F80u;
                    }
                }
            }
        }
        if (w_k == 0) {
            const std::uint32_t m0 = dev::mask_gt_i32(rows, r);
            const std::uint32_t m1 = dev::mask_gt_i32(rows, 16 + r);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dy0_c[j] = dev::f32_mask(m0, dy0_c[j]);
                dy1_c[j] = dev::f32_mask(m1, dy1_c[j]);
            }
            *reinterpret_cast<std::uint64_t*>(&lds.v8k.v_p[lp_w].d[r][lds_vh_w * 16 + g * 4]) =
                bf16x4_to_u64(pack_f32x4_bf16_fast(dy0_c));
            *reinterpret_cast<std::uint64_t*>(&lds.v8k.v_p[lp_w].d[16 + r][lds_vh_w * 16 + g * 4]) =
                bf16x4_to_u64(pack_f32x4_bf16_fast(dy1_c));
        }
        prim::wait_lgkmcnt<0, true>();

        // 4. dZ = Akk^T @ dY -> store dZ to tape & dV = beta * dZ to global!
        std::uint64_t dz0_u = 0ull, dz1_u = 0ull;
        if (w_k == 0) {
            const prim::Bf16x8 akk_t0 = prim::ds_read_m32x16_bf16(&lds.sq32[0][0] + lane * 8);
            const prim::Bf16x8 akk_t1 = prim::ds_read_m32x16_bf16(&lds.sq32[16][0] + lane * 8);
            const prim::Bf16x8 dym0 = prim::ds_read_m32x16_bf16(&lds.v8k.v_p[lp_w].d[0][0] + lane * 8);
            const prim::Bf16x8 dym1 = prim::ds_read_m32x16_bf16(&lds.v8k.v_p[lp_w].d[16][0] + lane * 8);
            const prim::vec4_bf16 dy0_h = select_bf16x4_half(dym0, lds_vh_w);
            const prim::vec4_bf16 dy1_h = select_bf16x4_half(dym1, lds_vh_w);
            const prim::vec4_fp32 z4{0.0F, 0.0F, 0.0F, 0.0F};
            prim::vec4_fp32 dz0 = dev::mmac_bf16(akk_t0.b16x4[0], dy0_h, z4);
            dz0 = dev::mmac_bf16(akk_t1.b16x4[0], dy1_h, dz0);
            const prim::vec4_fp32 dz1 = dev::mmac_bf16(akk_t1.b16x4[1], dy1_h, z4);

            const prim::vec4_fp32 dz0_c = dev::mmac_to_contig_f32x4(dz0, r, g);
            const prim::vec4_fp32 dz1_c = dev::mmac_to_contig_f32x4(dz1, r, g);

            const std::uint32_t m0 = dev::mask_gt_i32(rows, r);
            const std::uint32_t m1 = dev::mask_gt_i32(rows, 16 + r);
            const float b0 = lds.beta[r];
            const float b1 = lds.beta[16 + r];
            prim::vec4_fp32 dz0_m{}, dz1_m{}, dv0_f{}, dv1_f{};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dz0_m[j] = dev::f32_mask(m0, dz0_c[j]);
                dz1_m[j] = dev::f32_mask(m1, dz1_c[j]);
                dv0_f[j] = dz0_m[j] * b0;
                dv1_f[j] = dz1_m[j] * b1;
            }
            dz0_u = bf16x4_to_u64(pack_f32x4_bf16_fast(dz0_m));
            dz1_u = bf16x4_to_u64(pack_f32x4_bf16_fast(dz1_m));

            std::uint8_t* dz_panel =
                tape + KdaBwdTapeLayout::kWOrDzOff +
                static_cast<std::size_t>(vp_w) * KdaBwdTapeLayout::kPanel32x32Bytes;
            const std::size_t p_off0 =
                (static_cast<std::size_t>(r) * 32u + static_cast<std::size_t>(vh_w * 16 + g * 4)) * 2u;
            const std::size_t p_off1 =
                (static_cast<std::size_t>(16 + r) * 32u + static_cast<std::size_t>(vh_w * 16 + g * 4)) * 2u;
            *dev::as_global_mut<std::uint64_t>(dz_panel + p_off0) = dz0_u;
            *dev::as_global_mut<std::uint64_t>(dz_panel + p_off1) = dz1_u;

            auto* dv_g = dev::as_global_mut<std::uint16_t>(lds_read_arg(lds.kargs.dv_ptr));
            if (r < rows) {
                const std::size_t dv_off0 =
                    static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(r)) * hv_tok_stride +
                    hv_head_off + static_cast<std::size_t>(v_base_w + g * 4);
                gstore<std::uint64_t>(dv_g + dv_off0, bf16x4_to_u64(pack_f32x4_bf16_fast(dv0_f)));
            }
            if (16 + r < rows) {
                const std::size_t dv_off1 =
                    static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(16 + r)) * hv_tok_stride +
                    hv_head_off + static_cast<std::size_t>(v_base_w + g * 4);
                gstore<std::uint64_t>(dv_g + dv_off1, bf16x4_to_u64(pack_f32x4_bf16_fast(dv1_f)));
            }
        }
        prim::wait_lgkmcnt<0, true>();

        // 5. Update dH^T_prev = exp2(g_last) * dH^T - dZ^T @ K_bg + dO^T @ Qg
        if (lc > 0 || lds_read_arg(lds.kargs.dh0_ptr) != nullptr) {
            if (w_k == 0) {
                *reinterpret_cast<std::uint64_t*>(&lds.v8k.v_p[lp_w].d[r][lds_vh_w * 16 + g * 4]) = dz0_u;
                *reinterpret_cast<std::uint64_t*>(&lds.v8k.v_p[lp_w].d[16 + r][lds_vh_w * 16 + g * 4]) = dz1_u;
            }
            std::uint64_t qg_saved[kLoadIters] = {};
            if constexpr (VSub == 128) {
                const auto* q_g = dev::as_global_const<std::uint16_t>(lds_read_arg(lds.kargs.q_ptr));
                const float scale_now = lds_read_arg(lds.kargs.scale);
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int idx = tid + it * 512;
                    const int row = idx >> 5;
                    const int c4 = idx & 31;
                    const int panel = c4 >> 3;
                    const int col_in_p = (c4 & 7) * 4;
                    const int d0 = c4 * 4;
                    std::uint64_t nkbg_u = 0ull;
                    if (row < rows) {
                        const float nb = -lds.beta[row];
                        const std::size_t q_off_e =
                            static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(row)) * qk_tok_stride +
                            qk_head_off + static_cast<std::size_t>(d0);
                        const prim::vec4_fp32 qv = unpack_bf16x4_f32(u64_to_bf16x4(gload<std::uint64_t>(q_g + q_off_e)));
                        const prim::vec4_fp32 kv = unpack_bf16x4_f32(u64_to_bf16x4(k_saved[it]));
                        const prim::vec4_fp32 nk_f = pk_mul4_v(pk_mul4_v(kv, prim::vec4_fp32{nb, nb, nb, nb}), eg_saved[it]);
                        const prim::vec4_fp32 qg_f = pk_mul4_v(pk_mul4_v(qv, prim::vec4_fp32{scale_now, scale_now, scale_now, scale_now}), eg_saved[it]);
                        nkbg_u = bf16x4_to_u64(pack_f32x4_bf16_fast(nk_f));
                        qg_saved[it] = bf16x4_to_u64(pack_f32x4_bf16_fast(qg_f));
                    }
                    *reinterpret_cast<std::uint64_t*>(&lds.k8k.mat_p[panel].d[row][col_in_p]) = nkbg_u;
                }
            } else {
                // Fused Step 5 for VSub<=64: load K, Q, g_cum ONCE -> compute BOTH -K_bg & qg_saved (kills 1/3 g_cum & v_exp!)
                #pragma nounroll
                for (int it = 0; it < kLoadIters; ++it) {
                    const int idx = tid + it * kThreads;
                    const int row = idx >> 5;
                    const int c4 = idx & 31;
                    const int panel = c4 >> 3;
                    const int col_in_p = (c4 & 7) * 4;
                    const int d0 = c4 * 4;
                    std::uint64_t nkbg_u = 0ull;
                    if (row < rows) {
                        const float nb = -lds.beta[row];
                        const std::size_t qk_off_e =
                            static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(row)) * static_cast<std::size_t>(qk_tok_stride) +
                            static_cast<std::size_t>(qk_head_off) + static_cast<std::size_t>(d0);
                        const std::size_t g_off_e =
                            static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(row)) * static_cast<std::size_t>(hv_tok_stride) +
                            static_cast<std::size_t>(hv_head_off) + static_cast<std::size_t>(d0);
                        const prim::vec4_fp32 kv = unpack_bf16x4_f32(u64_to_bf16x4(
                            gload<std::uint64_t>(dev::as_global_const<std::uint16_t>(lds_read_arg(lds.kargs.k_ptr)) + qk_off_e)));
                        const prim::vec4_fp32 qv = unpack_bf16x4_f32(u64_to_bf16x4(
                            gload<std::uint64_t>(dev::as_global_const<std::uint16_t>(lds_read_arg(lds.kargs.q_ptr)) + qk_off_e)));
                        const prim::vec4_uint gv_u = gload<prim::vec4_uint>(
                            dev::as_global_const<float>(lds_read_arg(lds.kargs.g_cum_ptr)) + g_off_e);
                        const float scale_now = lds_read_arg(lds.kargs.scale);
                        prim::vec4_fp32 gv{}, eg{};
                        __builtin_memcpy(&gv, &gv_u, 16u);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            eg[j] = dev::hw_exp2_f32(gv[j]);
                        }
                        const prim::vec4_fp32 nk_f = pk_mul4_v(pk_mul4_v(kv, prim::vec4_fp32{nb, nb, nb, nb}), eg);
                        const prim::vec4_fp32 qg_f = pk_mul4_v(pk_mul4_v(qv, prim::vec4_fp32{scale_now, scale_now, scale_now, scale_now}), eg);
                        nkbg_u = bf16x4_to_u64(pack_f32x4_bf16_fast(nk_f));
                        qg_saved[it] = bf16x4_to_u64(pack_f32x4_bf16_fast(qg_f));
                    }
                    *reinterpret_cast<std::uint64_t*>(&lds.k8k.mat_p[panel].d[row][col_in_p]) = nkbg_u;
                }
            }
            prim::wait_lgkmcnt<0, true>();

            const prim::Bf16x8 dzt0 = prim::ds_read_m32x16_bf16(&lds.v8k.v_p[lp_w].d[0][0] + lane * 8);
            const prim::Bf16x8 dzt1 = prim::ds_read_m32x16_bf16(&lds.v8k.v_p[lp_w].d[16][0] + lane * 8);
            const prim::vec4_bf16 dza0 = select_bf16x4_half(dzt0, lds_vh_w);
            const prim::vec4_bf16 dza1 = select_bf16x4_half(dzt1, lds_vh_w);

            #pragma unroll
            for (int kp_loc = 0; kp_loc < kKTiles / 2; ++kp_loc) {
                const int kp = (k_tile_off >> 1) + kp_loc;
                const int kt0 = kp_loc * 2;
                const int kt1 = kt0 + 1;
                const prim::vec4_fp32 dec0{
                    lds.exp_g_last[kp * 32 + dev::mmac_col_in_tile16(g, 0)],
                    lds.exp_g_last[kp * 32 + dev::mmac_col_in_tile16(g, 1)],
                    lds.exp_g_last[kp * 32 + dev::mmac_col_in_tile16(g, 2)],
                    lds.exp_g_last[kp * 32 + dev::mmac_col_in_tile16(g, 3)]};
                const prim::vec4_fp32 dec1{
                    lds.exp_g_last[kp * 32 + 16 + dev::mmac_col_in_tile16(g, 0)],
                    lds.exp_g_last[kp * 32 + 16 + dev::mmac_col_in_tile16(g, 1)],
                    lds.exp_g_last[kp * 32 + 16 + dev::mmac_col_in_tile16(g, 2)],
                    lds.exp_g_last[kp * 32 + 16 + dev::mmac_col_in_tile16(g, 3)]};
                dht[kt0] = pk_mul4_v(dht[kt0], dec0);
                dht[kt1] = pk_mul4_v(dht[kt1], dec1);

                const prim::Bf16x8 nk0 = prim::ds_read_m32x16_bf16(&lds.k8k.mat_p[kp].d[0][0] + lane * 8);
                const prim::Bf16x8 nk1 = prim::ds_read_m32x16_bf16(&lds.k8k.mat_p[kp].d[16][0] + lane * 8);
                dht[kt0] = dev::mmac_bf16(dza0, nk0.b16x4[0], dht[kt0]);
                dht[kt1] = dev::mmac_bf16(dza0, nk0.b16x4[1], dht[kt1]);
                dht[kt0] = dev::mmac_bf16(dza1, nk1.b16x4[0], dht[kt0]);
                dht[kt1] = dev::mmac_bf16(dza1, nk1.b16x4[1], dht[kt1]);
            }
            prim::wait_lgkmcnt<0, true>();

            // 5b: ZERO dO/Q/g_cum reload & ZERO v_exp for ALL VSub! Write qg_saved -> lds.k8k.mat_p!
            #pragma unroll
            for (int it = 0; it < kLoadIters; ++it) {
                const int idx = tid + it * kThreads;
                const int row = idx >> 5;
                const int c4 = idx & 31;
                *reinterpret_cast<std::uint64_t*>(&lds.k8k.mat_p[c4 >> 3].d[row][(c4 & 7) * 4]) = qg_saved[it];
            }
            prim::wait_lgkmcnt<0, true>();

            #pragma unroll
            for (int kp_loc = 0; kp_loc < kKTiles / 2; ++kp_loc) {
                const int kp = (k_tile_off >> 1) + kp_loc;
                const int kt0 = kp_loc * 2;
                const int kt1 = kt0 + 1;
                const prim::Bf16x8 qg0 = prim::ds_read_m32x16_bf16(&lds.k8k.mat_p[kp].d[0][0] + lane * 8);
                const prim::Bf16x8 qg1 = prim::ds_read_m32x16_bf16(&lds.k8k.mat_p[kp].d[16][0] + lane * 8);
                dht[kt0] = dev::mmac_bf16(doa0, qg0.b16x4[0], dht[kt0]);
                dht[kt1] = dev::mmac_bf16(doa0, qg0.b16x4[1], dht[kt1]);
                dht[kt0] = dev::mmac_bf16(doa1, qg1.b16x4[0], dht[kt0]);
                dht[kt1] = dev::mmac_bf16(doa1, qg1.b16x4[1], dht[kt1]);
            }
            prim::wait_lgkmcnt<0, true>();
        }
        tape -= static_cast<std::size_t>(static_cast<std::uint32_t>(lds_read_arg(lds.kargs.Hv))) *
                KdaBwdTapeLayout::kStrideBytes;
    }

    // Store dH0 if requested
    float* dh0_out = lds_read_arg(lds.kargs.dh0_ptr);
    if (dh0_out != nullptr) {
        const int svf = lds_read_arg(lds.kargs.state_v_first);
        const int seq_hv_o = lds_read_arg(lds.meta.seq_hv);
        float* dh0_head = dh0_out + static_cast<std::size_t>(seq_hv_o) * static_cast<std::size_t>(kStateElems);
        #pragma unroll
        for (int kt = 0; kt < kKTiles; ++kt) {
            store_state_ht_tile16x16_f32(
                dh0_head, dht[kt], svf, v_base_w, k_base_w + kt * 16, r, g);
        }
    }
}

// ============================================================================
// Stage 3: 8-Wave Chunk-Parallel GQA-Fused Epilogue
// Grid: (total_chunks, Hq), Block: 512 (8 waves, wave kw owns 16 K-dims!),
// LDS: 18,400 B <= 21,504 B -> 3 CTAs/CU = 24 waves/CU, 0 spills, 0 atomics!
// ============================================================================
struct KdaBwdEpiArgs {
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const float* g_cum_ptr;
    const void* beta_ptr;
    const void* dout_ptr;
    const float* q_rstd_ptr;
    const float* k_rstd_ptr;
    const std::uint8_t* tape_base;
    void* dq_ptr;
    void* dk_ptr;
    float* dg_ptr;
    float* dbeta_ptr;
    const std::int64_t* d_cu_seqlens;
    const std::int64_t* d_chunk_offsets;
    int is_varlen;
    int per_seq_tokens;
    int num_sequences;
    int total_chunks;
    int Hq;
    int Hv;
    int gva;
    float scale;
    int dqkv_is_fp32;
    int gating_fp32;
    int fuse_beta_sig;
    int allow_neg_eig;
};

struct Stage3Meta {
    std::int64_t tok0;
    int rows;
    int chunk_id;
    int hq;
};

struct Stage3Lds {
    union {
        struct {
            std::uint64_t do_u64[32 * 8];        // 0..2 KiB (swiz32_u64, 0% BC!)
            std::uint64_t y_u64[32 * 8];         // 2..4 KiB (swiz32_u64, 0% BC!)
            std::uint64_t dz_u64[32 * 8];        // 4..6 KiB (swiz32_u64, 0% BC!)
            std::uint32_t h_meta_u32[192];       // 768 B cooperative BFP9 H_before meta
            std::uint32_t dh_meta_u32[192];      // 768 B cooperative BFP9 dH_end   meta
        } p3a[2];                                // 2 * 7,680 = 15,360 B <= 16,512 B (0 extra LDS!)
        struct {
            std::uint16_t dp_bf16[32][32];       // 0..2 KiB (row-major BF16)
            std::uint16_t df_bf16[32][32];       // 2..4 KiB (row-major BF16)
            union {
                std::uint16_t pair_tile[4][32][32]; // 4..12 KiB (fast path only)
                struct {
                    float dp_f32[32][33];        // 4..8.125 KiB (exact FP32 dP, 0% BC)
                    float df_f32[32][33];        // 8.125..12.25 KiB (exact FP32 dF, 0% BC)
                } cold;
            } ext;
        } p3b;
        float scan_f32[32][129];                 // 16,512 B (stride 129 = +1 bank/row -> 0% scan BC!)
    } main;
    float dbeta_v[32];                           // 128 B
    float dbeta_k[8][32];                        // 1024 B
    float beta[32];                              // 128 B
    float beta_mult[32];                         // 128 B (inlined FUSE_BETA_SIGMOID / ALLOW_NEG_EIGVAL VJP!)
    float lt_k[128];                             // 512 B
    std::uint32_t cold_w[8];                     //  32 B
    KdaBwdEpiArgs kargs;                         // 176 B
    Stage3Meta meta;                             //  24 B
};
static_assert(sizeof(Stage3Lds) <= 21504u, "Stage3Lds must stay <= 21,504 B for 3 CTAs/CU");

// Exact single-pass 32-row FP32 suffix scan on 16 columns [k_off .. k_off+15] into lds.main.scan_f32[32][129]:
// Algebraic identity:
//   lt_k + sum_{m=0}^{t-1} kkj[m] + sum_{m=t}^{31} dg_base[m]
//   == (lt_k + sum_{m=0}^{31} kkj[m]) + sum_{m=t}^{31} (dg_base[m] - kkj[m])
// Cuts scan VALU, LDS traffic, and ds_bpermute in HALF (only 1 suffix scan instead of prefix + suffix)!
__device__ __forceinline__ void stage3_scan_dg_to_lds(
    float (&lds_scan)[32][129],
    int k_off,
    prim::vec4_fp32 dg_diff_0,
    prim::vec4_fp32 dg_diff_1,
    const float* lt_k_plus_skkj,
    int lane,
    int r,
    int g) {
#pragma clang fp contract(off)
    const int c0 = k_off + g * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        lds_scan[r][c0 + j] = dg_diff_0[j];
        lds_scan[16 + r][c0 + j] = dg_diff_1[j];
    }
    prim::wait_lgkmcnt<0>();

    const int t = lane & 31;
    const int half = lane >> 5;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int col = p * 2 + half;
        const float x = lds_scan[t][k_off + col];
        const float suf = dev::scan_suffix_32(x, lane);
        lds_scan[t][k_off + col] = lt_k_plus_skkj[col] + suf;
    }
}

__global__ __launch_bounds__(512, 4)
void kda_bwd_epilogue_kernel(KdaBwdEpiArgs args) {
#pragma clang fp contract(off)
    __shared__ Stage3Lds lds;

    const int tid_init = static_cast<int>(threadIdx.x);
    stage_args_to_lds(lds.kargs, args, tid_init);
    const int hq = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int chunk_id = prim::readfirstlane(static_cast<int>(blockIdx.y));
    std::int64_t tok0 = 0;
    int rows = 0, seq_i = 0, lc_i = 0, seq_chunks_i = 0;
    if (!dev::locate_chunk_span(
            args.is_varlen, args.per_seq_tokens, args.num_sequences, args.total_chunks,
            args.d_cu_seqlens, args.d_chunk_offsets, chunk_id,
            tok0, rows, seq_i, lc_i, seq_chunks_i)) {
        return;
    }
    prim::wait_lgkmcnt<0, true>();

    // Deterministic GQA accumulators in registers (only 16 VGPRs across 8 waves, 0 atomics!)
    prim::vec4_fp32 dq_acc0{0.0F, 0.0F, 0.0F, 0.0F};
    prim::vec4_fp32 dq_acc1{0.0F, 0.0F, 0.0F, 0.0F};
    prim::vec4_fp32 dk_acc0{0.0F, 0.0F, 0.0F, 0.0F};
    prim::vec4_fp32 dk_acc1{0.0F, 0.0F, 0.0F, 0.0F};

    const int gva_total = args.gva;
    const int Hv_now = args.Hv;
    const int Hq_now = args.Hq;
    const std::size_t qk_tok_stride = static_cast<std::size_t>(Hq_now) * 128u;
    const std::size_t hv_tok_stride = static_cast<std::size_t>(Hv_now) * 128u;
    const std::size_t qk_head_off = static_cast<std::size_t>(hq) * 128u;

    #pragma nounroll
    for (int lh = 0; lh < gva_total; ++lh) {
        // Prevent LLVM LICM from hoisting cheap tid-derived address VGPRs out of lh loop!
        int tid = tid_init;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(tid));
#endif
        const int kw = prim::readfirstlane(tid >> 6);   // 0..7 -> owns 16 K-dims [kw*16 .. kw*16+15]
        const int pair_id = prim::readfirstlane(kw >> 1);
        const int half_p = prim::readfirstlane(kw & 1);
        const int lane = tid & 63;
        const int r = lane & 15;
        const int g = lane >> 4;
        const int k_off = kw * 16;
        const int dp_rb = ((kw & 1) ^ ((kw >> 1) & 1)) * 16;
        const int dp_cb = (kw & 1) * 16;

        const int hv = hq * gva_total + lh;
        const std::size_t hv_head_off = static_cast<std::size_t>(hv) * 128u;

        const std::uint8_t* tape = args.tape_base +
            (static_cast<std::size_t>(chunk_id) * static_cast<std::size_t>(Hv_now) +
             static_cast<std::size_t>(hv)) * KdaBwdTapeLayout::kStrideBytes;

        if (tid < 32) {
            lds.dbeta_v[tid] = 0.0F;
            float b = 0.0F;
            float b_mult = 1.0F;
            if (tid < rows) {
                const std::int64_t b_idx =
                    (tok0 + static_cast<std::int64_t>(tid)) * static_cast<std::int64_t>(Hv_now) + hv;
                const void* bp = lds_read_arg(lds.kargs.beta_ptr);
                const int g_fp32 = lds_read_arg(lds.kargs.gating_fp32);
                const int f_sig = lds_read_arg(lds.kargs.fuse_beta_sig);
                const int a_neg = lds_read_arg(lds.kargs.allow_neg_eig);
                const float raw = (g_fp32 != 0)
                    ? dev::as_global_const<float>(bp)[b_idx]
                    : prim::bf16_to_f32(dev::as_global_const<std::uint16_t>(bp)[b_idx]);
                b_mult = (a_neg != 0) ? 2.0F : 1.0F;
                if (f_sig != 0) {
                    const float s = dev::kda_sigmoid_f32(raw);
                    b = s * b_mult;
                    b_mult *= s * (1.0F - s);
                } else {
                    b = raw * b_mult;
                }
            }
            lds.beta[tid] = b;
            lds.beta_mult[tid] = b_mult;
        }
        prim::wait_lgkmcnt<0, true>();

        // --------------------------------------------------------------------
        // Phase 3a: Stream 4 x 32_V slices (cooperative 32-bit BFP9 meta in LDS!)
        // --------------------------------------------------------------------
        prim::vec4_fp32 dq0_m0{0.0F, 0.0F, 0.0F, 0.0F}, dq0_m1{0.0F, 0.0F, 0.0F, 0.0F};
        prim::vec4_fp32 dk0_m0{0.0F, 0.0F, 0.0F, 0.0F}, dk0_m1{0.0F, 0.0F, 0.0F, 0.0F};
        prim::vec4_fp32 dkg_m0{0.0F, 0.0F, 0.0F, 0.0F}, dkg_m1{0.0F, 0.0F, 0.0F, 0.0F};
        prim::vec4_fp32 dp_m{0.0F, 0.0F, 0.0F, 0.0F};
        prim::vec4_fp32 df_m{0.0F, 0.0F, 0.0F, 0.0F};
        float hb_k = 0.0F;

        {
            // Double-buffered p3a[2] software pipeline: hides vp+1 cold HBM reads behind vp MMACs & halves barriers!
            // kw < 4 is wave-uniform: unify dout/v + tape panel/meta pointers to cut live SGPRs & .text!
            const auto* dov_g = dev::as_global_const<std::uint16_t>(
                (kw < 4) ? lds_read_arg(lds.kargs.dout_ptr) : lds_read_arg(lds.kargs.v_ptr));
            const std::uint8_t* tape_panel_base =
                tape + ((kw < 4) ? KdaBwdTapeLayout::kUOrYOff : KdaBwdTapeLayout::kWOrDzOff);
            const std::uint8_t* tape_meta_base =
                tape + ((kw < 4) ? KdaBwdTapeLayout::kHMetaOff : KdaBwdTapeLayout::kDhMetaOff);
            const int tid256 = tid & 255;
            const int l_row = tid256 >> 3;
            const int l_c4 = tid256 & 7;
            const int l_sw = swiz32_u64(l_row, l_c4);
            const int safe_row = (l_row < rows) ? l_row : 0;
            const std::size_t hv_row_off =
                static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(safe_row)) * hv_tok_stride +
                hv_head_off + static_cast<std::size_t>(l_c4 * 4);
            const int k_row = k_off + r;

            // Prologue: fetch & stage vp = 0 into p3a[0]
            std::uint32_t h_mant0 = bfp9_load_mant4_tile16x16(
                tape, KdaBwdTapeLayout::kHMantOff, 0, 0, k_off, r, g);
            std::uint32_t dh_mant0 = bfp9_load_mant4_tile16x16(
                tape, KdaBwdTapeLayout::kDhMantOff, 0, 0, k_off, r, g);
            {
                const std::uint64_t a0 = *dev::as_global_const<std::uint64_t>(
                    tape_panel_base + static_cast<std::size_t>(tid256) * 8u);
                const std::uint64_t b0_raw = gload<std::uint64_t>(dov_g + hv_row_off);
                std::uint32_t meta0 = 0u;
                if (tid256 < 192) {
                    meta0 = *dev::as_global_const<std::uint32_t>(
                        tape_meta_base + static_cast<std::size_t>(tid256) * 4u);
                }
                if (kw < 4) {
                    if (tid256 < 192) lds.main.p3a[0].h_meta_u32[tid256] = meta0;
                    lds.main.p3a[0].do_u64[l_sw] = (l_row < rows) ? b0_raw : 0ull;
                    lds.main.p3a[0].y_u64[l_sw] = a0;
                } else {
                    if (tid256 < 192) lds.main.p3a[0].dh_meta_u32[tid256] = meta0;
                    const prim::vec4_fp32 dz_f = unpack_bf16x4_f32(u64_to_bf16x4(a0));
                    const prim::vec4_fp32 v_f = unpack_bf16x4_f32(u64_to_bf16x4((l_row < rows) ? b0_raw : 0ull));
                    float db_part = fmaf(dz_f[0], v_f[0], fmaf(dz_f[1], v_f[1], fmaf(dz_f[2], v_f[2], dz_f[3] * v_f[3])));
                    db_part += prim::dpp_quad_swap_1_f32(db_part);
                    db_part += prim::dpp_quad_swap_2_f32(db_part);
                    db_part += prim::shfl_swap_f32<4>(db_part);
                    if (l_c4 == 0) {
                        lds.dbeta_v[l_row] = db_part;
                    }
                    lds.main.p3a[0].dz_u64[l_sw] = a0;
                }
            }
            prim::wait_lgkmcnt<0, true>();

            #pragma nounroll
            for (int vp = 0; vp < 4; ++vp) {
                const int cur = vp & 1;
                const int nxt = cur ^ 1;

                // Issue vh=1 mant4 for current vp AND ALL global loads for vp+1 concurrently before MMACs!
                const std::uint32_t h_mant1 = bfp9_load_mant4_tile16x16(
                    tape, KdaBwdTapeLayout::kHMantOff, vp, 1, k_off, r, g);
                const std::uint32_t dh_mant1 = bfp9_load_mant4_tile16x16(
                    tape, KdaBwdTapeLayout::kDhMantOff, vp, 1, k_off, r, g);

                std::uint32_t h_mant0_nxt = 0u, dh_mant0_nxt = 0u, meta_nxt = 0u;
                std::uint64_t a_nxt = 0ull, b_nxt = 0ull;
                if (vp < 3) {
                    const int vpn = vp + 1;
                    h_mant0_nxt = bfp9_load_mant4_tile16x16(
                        tape, KdaBwdTapeLayout::kHMantOff, vpn, 0, k_off, r, g);
                    dh_mant0_nxt = bfp9_load_mant4_tile16x16(
                        tape, KdaBwdTapeLayout::kDhMantOff, vpn, 0, k_off, r, g);
                    const std::size_t p_off_n = static_cast<std::size_t>(vpn) * KdaBwdTapeLayout::kPanel32x32Bytes +
                                                static_cast<std::size_t>(tid256) * 8u;
                    const std::size_t hv_off_n = hv_row_off + static_cast<std::size_t>(vpn * 32);
                    a_nxt = *dev::as_global_const<std::uint64_t>(tape_panel_base + p_off_n);
                    b_nxt = gload<std::uint64_t>(dov_g + hv_off_n);
                    if (tid256 < 192) {
                        meta_nxt = *dev::as_global_const<std::uint32_t>(
                            tape_meta_base +
                            static_cast<std::size_t>(vpn) * KdaBwdTapeLayout::kMetaVpBytes +
                            static_cast<std::size_t>(tid256) * 4u);
                    }
                }

                #pragma unroll
                for (int vh = 0; vh < 2; ++vh) {
                    const int c4 = vh * 4 + g;
                    if (kw < 4) {
                        const prim::vec4_bf16 do_dp = u64_to_bf16x4(lds.main.p3a[cur].do_u64[swiz32_u64(dp_rb + r, c4)]);
                        const prim::vec4_bf16 dz_df = u64_to_bf16x4(lds.main.p3a[cur].dz_u64[swiz32_u64(dp_rb + r, c4)]);
                        const prim::vec4_bf16 y_dp = u64_to_bf16x4(lds.main.p3a[cur].y_u64[swiz32_u64(dp_cb + r, c4)]);
                        dp_m = dev::mmac_bf16(do_dp, y_dp, dp_m);
                        df_m = dev::mmac_bf16(dz_df, y_dp, df_m);
                    }

                    const prim::vec4_bf16 do0 = u64_to_bf16x4(lds.main.p3a[cur].do_u64[swiz32_u64(r, c4)]);
                    const prim::vec4_bf16 do1 = u64_to_bf16x4(lds.main.p3a[cur].do_u64[swiz32_u64(16 + r, c4)]);
                    const prim::vec4_bf16 y0  = u64_to_bf16x4(lds.main.p3a[cur].y_u64[swiz32_u64(r, c4)]);
                    const prim::vec4_bf16 y1  = u64_to_bf16x4(lds.main.p3a[cur].y_u64[swiz32_u64(16 + r, c4)]);
                    const prim::vec4_bf16 dz0 = u64_to_bf16x4(lds.main.p3a[cur].dz_u64[swiz32_u64(r, c4)]);
                    const prim::vec4_bf16 dz1 = u64_to_bf16x4(lds.main.p3a[cur].dz_u64[swiz32_u64(16 + r, c4)]);

                    const int b16_w = (vh * 128 + k_row) >> 1;
                    const int b16_sh = ((k_row & 1) << 4);
                    const int sx_w = 128 + ((vh * 128 + k_row) >> 2);
                    const int sx_sh = ((k_row & 3) << 3);
                    const std::uint32_t h_b16 = (lds.main.p3a[cur].h_meta_u32[b16_w] >> b16_sh) & 0xFFFFu;
                    const std::uint32_t h_sx  = (lds.main.p3a[cur].h_meta_u32[sx_w] >> sx_sh) & 0xFFu;
                    const std::uint32_t dh_b16 = (lds.main.p3a[cur].dh_meta_u32[b16_w] >> b16_sh) & 0xFFFFu;
                    const std::uint32_t dh_sx  = (lds.main.p3a[cur].dh_meta_u32[sx_w] >> sx_sh) & 0xFFu;

                    const prim::vec4_fp32 h_f = bfp9_decode_mant_meta16x16((vh == 0) ? h_mant0 : h_mant1, h_b16, h_sx, g);
                    const prim::vec4_fp32 dh_f = bfp9_decode_mant_meta16x16((vh == 0) ? dh_mant0 : dh_mant1, dh_b16, dh_sx, g);
                    hb_k = fmaf(h_f[0], dh_f[0], fmaf(h_f[1], dh_f[1], fmaf(h_f[2], dh_f[2], fmaf(h_f[3], dh_f[3], hb_k))));
                    const prim::vec4_bf16 hb = pack_f32x4_bf16_fast(h_f);
                    const prim::vec4_bf16 dhb = pack_f32x4_bf16_fast(dh_f);
                    dq0_m0 = dev::mmac_bf16(do0, hb, dq0_m0);
                    dq0_m1 = dev::mmac_bf16(do1, hb, dq0_m1);
                    dk0_m0 = dev::mmac_bf16(y0, dhb, dk0_m0);
                    dk0_m1 = dev::mmac_bf16(y1, dhb, dk0_m1);
                    dkg_m0 = dev::mmac_bf16(dz0, hb, dkg_m0);
                    dkg_m1 = dev::mmac_bf16(dz1, hb, dkg_m1);
                }

                // Commit already-fetched vp+1 data into p3a[nxt] (disjoint from p3a[cur] -> 1 barrier/vp!)
                if (vp < 3) {
                    if (kw < 4) {
                        if (tid256 < 192) lds.main.p3a[nxt].h_meta_u32[tid256] = meta_nxt;
                        lds.main.p3a[nxt].do_u64[l_sw] = (l_row < rows) ? b_nxt : 0ull;
                        lds.main.p3a[nxt].y_u64[l_sw] = a_nxt;
                    } else {
                        if (tid256 < 192) lds.main.p3a[nxt].dh_meta_u32[tid256] = meta_nxt;
                        const prim::vec4_fp32 dz_f = unpack_bf16x4_f32(u64_to_bf16x4(a_nxt));
                        const prim::vec4_fp32 v_f = unpack_bf16x4_f32(u64_to_bf16x4((l_row < rows) ? b_nxt : 0ull));
                        float db_part = fmaf(dz_f[0], v_f[0], fmaf(dz_f[1], v_f[1], fmaf(dz_f[2], v_f[2], dz_f[3] * v_f[3])));
                        db_part += prim::dpp_quad_swap_1_f32(db_part);
                        db_part += prim::dpp_quad_swap_2_f32(db_part);
                        db_part += prim::shfl_swap_f32<4>(db_part);
                        if (l_c4 == 0) {
                            lds.dbeta_v[l_row] += db_part;
                        }
                        lds.main.p3a[nxt].dz_u64[l_sw] = a_nxt;
                    }
                    h_mant0 = h_mant0_nxt;
                    dh_mant0 = dh_mant0_nxt;
                }
                prim::wait_lgkmcnt<0, true>();
            }
        }

        // Store dp & df to non-overlapping LDS regions immediately so dp_m/df_m die (-8 VGPRs!)
        const float scale_now = lds_read_arg(lds.kargs.scale);
        if (kw < 4) {
            const prim::vec4_fp32 dp_c = dev::mmac_to_contig_f32x4(dp_m, r, g);
            const prim::vec4_fp32 df_c = dev::mmac_to_contig_f32x4(df_m, r, g);
            const int dp_row = dp_rb + r;
            const int dp_c0 = dp_cb + g * 4;
            const int eff_dp_row = (dp_row < rows) ? dp_row : -1;
            prim::vec4_fp32 dp_msk{}, df_msk{};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = dp_c0 + j;
                const float dpv = (eff_dp_row >= col) ? (scale_now * dp_c[j]) : 0.0F;
                const float dfv = (eff_dp_row > col) ? (-df_c[j]) : 0.0F;
                dp_msk[j] = dpv;
                df_msk[j] = dfv;
                lds.main.p3b.ext.cold.dp_f32[dp_row][col] = dpv;
                lds.main.p3b.ext.cold.df_f32[dp_row][col] = dfv;
            }
            *reinterpret_cast<std::uint64_t*>(&lds.main.p3b.dp_bf16[dp_row][dp_c0]) =
                bf16x4_to_u64(pack_f32x4_bf16_fast(dp_msk));
            *reinterpret_cast<std::uint64_t*>(&lds.main.p3b.df_bf16[dp_row][dp_c0]) =
                bf16x4_to_u64(pack_f32x4_bf16_fast(df_msk));
        }

        // Reduce hb_k across g = 0..3 -> lds.lt_k[k_off + r]
        hb_k += prim::shfl_swap_f32<16>(hb_k);
        hb_k += prim::shfl_xor_f32(hb_k, 32);

        const auto* gc_g = dev::as_global_const<float>(lds_read_arg(lds.kargs.g_cum_ptr));
        const std::size_t g_first_base = static_cast<std::size_t>(tok0) * hv_tok_stride + hv_head_off;
        const std::size_t g_last_base =
            static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(rows - 1)) * hv_tok_stride + hv_head_off;
        if (g == 0) {
            lds.lt_k[k_off + r] = dev::hw_exp2_f32(gc_g[g_last_base + static_cast<std::size_t>(k_off + r)]) * hb_k;
        }

        // --------------------------------------------------------------------
        // Phase 3b: Reload Q/K (packed BF16 u64 -> -8 VGPRs), fold inter-chunk
        // terms BEFORE cold/fast branch (-24 VGPRs!), check midpoint cold guard
        // --------------------------------------------------------------------
        const int d0 = k_off + g * 4;
        const auto* q_g = dev::as_global_const<std::uint16_t>(lds_read_arg(lds.kargs.q_ptr));
        const auto* k_g = dev::as_global_const<std::uint16_t>(lds_read_arg(lds.kargs.k_ptr));

        std::uint64_t q0_u = 0ull, q1_u = 0ull, k0_u = 0ull, k1_u = 0ull;
        prim::vec4_fp32 ep0_v{1.0F, 1.0F, 1.0F, 1.0F}, ep1_v{1.0F, 1.0F, 1.0F, 1.0F};
        prim::vec4_fp32 em0_v{1.0F, 1.0F, 1.0F, 1.0F}, em1_v{1.0F, 1.0F, 1.0F, 1.0F};
        prim::vec4_fp32 dg_base0{0.0F, 0.0F, 0.0F, 0.0F}, dg_base1{0.0F, 0.0F, 0.0F, 0.0F};
        float dbeta_k0 = 0.0F, dbeta_k1 = 0.0F;
        std::uint32_t local_cold = 0u;

        const std::uint32_t m_v0 = dev::mask_gt_i32(rows, r);
        const std::uint32_t m_v1 = dev::mask_gt_i32(rows, 16 + r);
        const float b_r0 = lds.beta[r];
        const float b_r1 = lds.beta[16 + r];

        {
            // Branchless overlapped global loads for Q, K, g_cum, g_first, g_last (1 VMEM burst, 0 serialized vm0!)
            const int sr0 = (r < rows) ? r : 0;
            const int sr1 = (16 + r < rows) ? (16 + r) : 0;
            const std::size_t qk_o0 =
                static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(sr0)) * qk_tok_stride + qk_head_off + d0;
            const std::size_t g_o0 =
                static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(sr0)) * hv_tok_stride + hv_head_off + d0;
            const std::size_t qk_o1 =
                static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(sr1)) * qk_tok_stride + qk_head_off + d0;
            const std::size_t g_o1 =
                static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(sr1)) * hv_tok_stride + hv_head_off + d0;

            const std::uint64_t q0_raw = gload<std::uint64_t>(q_g + qk_o0);
            const std::uint64_t k0_raw = gload<std::uint64_t>(k_g + qk_o0);
            const prim::vec4_uint gu0 = gload<prim::vec4_uint>(gc_g + g_o0);
            const std::uint64_t q1_raw = gload<std::uint64_t>(q_g + qk_o1);
            const std::uint64_t k1_raw = gload<std::uint64_t>(k_g + qk_o1);
            const prim::vec4_uint gu1 = gload<prim::vec4_uint>(gc_g + g_o1);
            const prim::vec4_uint gf_u = gload<prim::vec4_uint>(gc_g + g_first_base + d0);
            const prim::vec4_uint gl_u = gload<prim::vec4_uint>(gc_g + g_last_base + d0);

            q0_u = (r < rows) ? q0_raw : 0ull;
            k0_u = (r < rows) ? k0_raw : 0ull;
            q1_u = (16 + r < rows) ? q1_raw : 0ull;
            k1_u = (16 + r < rows) ? k1_raw : 0ull;
            prim::vec4_fp32 gv0{}, gv1{}, g_first_v{}, g_last_v{};
            __builtin_memcpy(&gv0, &gu0, 16u);
            __builtin_memcpy(&gv1, &gu1, 16u);
            __builtin_memcpy(&g_first_v, &gf_u, 16u);
            __builtin_memcpy(&g_last_v, &gl_u, 16u);
            if (r >= rows) gv0 = g_last_v;
            if (16 + r >= rows) gv1 = g_last_v;

            const prim::vec4_fp32 dq0_0 = dev::mmac_to_contig_f32x4(dq0_m0, r, g);
            const prim::vec4_fp32 dq0_1 = dev::mmac_to_contig_f32x4(dq0_m1, r, g);
            const prim::vec4_fp32 dk0_0 = dev::mmac_to_contig_f32x4(dk0_m0, r, g);
            const prim::vec4_fp32 dk0_1 = dev::mmac_to_contig_f32x4(dk0_m1, r, g);
            const prim::vec4_fp32 dke_0 = dev::mmac_to_contig_f32x4(dkg_m0, r, g);
            const prim::vec4_fp32 dke_1 = dev::mmac_to_contig_f32x4(dkg_m1, r, g);
            const prim::vec4_fp32 q0_f = unpack_bf16x4_f32(u64_to_bf16x4(q0_u));
            const prim::vec4_fp32 q1_f = unpack_bf16x4_f32(u64_to_bf16x4(q1_u));
            const prim::vec4_fp32 k0_f = unpack_bf16x4_f32(u64_to_bf16x4(k0_u));
            const prim::vec4_fp32 k1_f = unpack_bf16x4_f32(u64_to_bf16x4(k1_u));

            prim::vec4_fp32 p0_v{}, s0_v{}, p1_v{}, s1_v{}, kkj_sum{};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float mid = 0.5F * (g_first_v[j] + g_last_v[j]);
                p0_v[j] = dev::f32_mask(m_v0, dev::hw_exp2_f32(gv0[j]));
                s0_v[j] = dev::f32_mask(m_v0, dev::hw_exp2_f32(g_last_v[j] - gv0[j]));
                const float d0_m = gv0[j] - mid;
                const float ep0 = dev::hw_exp2_f32(d0_m);
                const float em0 = rcp_f32_hw(ep0);
                ep0_v[j] = ep0;
                em0_v[j] = em0;

                p1_v[j] = dev::f32_mask(m_v1, dev::hw_exp2_f32(gv1[j]));
                s1_v[j] = dev::f32_mask(m_v1, dev::hw_exp2_f32(g_last_v[j] - gv1[j]));
                const float d1_m = gv1[j] - mid;
                const float ep1 = dev::hw_exp2_f32(d1_m);
                const float em1 = rcp_f32_hw(ep1);
                ep1_v[j] = ep1;
                em1_v[j] = em1;

                if (r < rows) {
                    if (fabsf(d0_m) > 7.0F || fabsf(k0_f[j] * em0) > 64.0F ||
                        fabsf(q0_f[j] * ep0) > 64.0F || fabsf(b_r0 * k0_f[j] * ep0) > 64.0F) {
                        local_cold = 1u;
                    }
                }
                if (16 + r < rows) {
                    if (fabsf(d1_m) > 7.0F || fabsf(k1_f[j] * em1) > 64.0F ||
                        fabsf(q1_f[j] * ep1) > 64.0F || fabsf(b_r1 * k1_f[j] * ep1) > 64.0F) {
                        local_cold = 1u;
                    }
                }
            }
            const prim::vec4_fp32 sc_v{scale_now, scale_now, scale_now, scale_now};
            const prim::vec4_fp32 b0_v{b_r0, b_r0, b_r0, b_r0};
            const prim::vec4_fp32 b1_v{b_r1, b_r1, b_r1, b_r1};
            const prim::vec4_fp32 dq_i0 = pk_mul4_v(pk_mul4_v(sc_v, p0_v), dq0_0);
            const prim::vec4_fp32 dq_i1 = pk_mul4_v(pk_mul4_v(sc_v, p1_v), dq0_1);
            const prim::vec4_fp32 dk_i0 = pk_mul4_v(s0_v, dk0_0);
            const prim::vec4_fp32 dk_i1 = pk_mul4_v(s1_v, dk0_1);
            const prim::vec4_fp32 neg_p0{-p0_v[0], -p0_v[1], -p0_v[2], -p0_v[3]};
            const prim::vec4_fp32 neg_p1{-p1_v[0], -p1_v[1], -p1_v[2], -p1_v[3]};
            const prim::vec4_fp32 dke_i0 = pk_mul4_v(neg_p0, dke_0);
            const prim::vec4_fp32 dke_i1 = pk_mul4_v(neg_p1, dke_1);

            dq_acc0 = pk_add4_v(dq_acc0, dq_i0);
            dq_acc1 = pk_add4_v(dq_acc1, dq_i1);
            dk_acc0 = pk_add4_v(dk_acc0, pk_fma4_v(b0_v, dke_i0, dk_i0));
            dk_acc1 = pk_add4_v(dk_acc1, pk_fma4_v(b1_v, dke_i1, dk_i1));
            dbeta_k0 = fmaf(k0_f[0], dke_i0[0], fmaf(k0_f[1], dke_i0[1], fmaf(k0_f[2], dke_i0[2], k0_f[3] * dke_i0[3])));
            dbeta_k1 = fmaf(k1_f[0], dke_i1[0], fmaf(k1_f[1], dke_i1[1], fmaf(k1_f[2], dke_i1[2], k1_f[3] * dke_i1[3])));

            // Fold kkj directly into dg_base (= dg_base - kkj) AND reduce sum(kkj) -> lds.lt_k[d0 + j]
            // (eliminates kkj_0/1 live registers (-8 VGPRs!) and halves stage3_scan_dg_to_lds!)
            const prim::vec4_fp32 kkj0 = pk_mul4_v(k0_f, dk_i0);
            const prim::vec4_fp32 kkj1 = pk_mul4_v(k1_f, dk_i1);
            const prim::vec4_fp32 neg_kkj0{-kkj0[0], -kkj0[1], -kkj0[2], -kkj0[3]};
            const prim::vec4_fp32 neg_kkj1{-kkj1[0], -kkj1[1], -kkj1[2], -kkj1[3]};
            dg_base0 = pk_fma4_v(q0_f, dq_i0, pk_fma4_v(pk_mul4_v(k0_f, b0_v), dke_i0, neg_kkj0));
            dg_base1 = pk_fma4_v(q1_f, dq_i1, pk_fma4_v(pk_mul4_v(k1_f, b1_v), dke_i1, neg_kkj1));

            kkj_sum = pk_add4_v(kkj0, kkj1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                kkj_sum[j] = prim::warp_sum_16(kkj_sum[j]);
            }
            // Wait for g==0 lt_k write (same wave -> lgkmcnt(0)), then add sum(kkj) into lt_k[d0 + j]!
            prim::wait_lgkmcnt<0>();
            if (r == 0) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lds.lt_k[d0 + j] += kkj_sum[j];
                }
            }
        }

        const std::uint32_t w_cold = (__ballot(local_cold != 0u) != 0ull) ? 1u : 0u;
        if (lane == 0) lds.cold_w[kw] = w_cold;
        prim::wait_lgkmcnt<0, true>();
        const int is_cold = prim::readfirstlane(
            ((lds.cold_w[0] | lds.cold_w[1] | lds.cold_w[2] | lds.cold_w[3] |
              lds.cold_w[4] | lds.cold_w[5] | lds.cold_w[6] | lds.cold_w[7]) != 0u) ? 1 : 0);

        if (is_cold == 0) {
            // Packed FP32x2 fast path reusing em0_v/em1_v ALREADY computed above (-8 v_rcp!)
            auto& ptile = lds.main.p3b.ext.pair_tile[pair_id];
            const prim::vec4_fp32 q0_f = unpack_bf16x4_f32(u64_to_bf16x4(q0_u));
            const prim::vec4_fp32 q1_f = unpack_bf16x4_f32(u64_to_bf16x4(q1_u));
            const prim::vec4_fp32 k0_f = unpack_bf16x4_f32(u64_to_bf16x4(k0_u));
            const prim::vec4_fp32 k1_f = unpack_bf16x4_f32(u64_to_bf16x4(k1_u));
            const prim::vec4_fp32 b0_v{b_r0, b_r0, b_r0, b_r0};
            const prim::vec4_fp32 b1_v{b_r1, b_r1, b_r1, b_r1};
            const prim::vec4_fp32 kb0_f = pk_mul4_v(k0_f, b0_v);
            const prim::vec4_fp32 kb1_f = pk_mul4_v(k1_f, b1_v);

            // 1. Write K_em = K * em -> ptile (k0_f/k1_f already 0 for r>=rows -> 0 f32_mask!)
            *reinterpret_cast<std::uint64_t*>(&ptile[r][half_p * 16 + g * 4]) =
                bf16x4_to_u64(pack_f32x4_bf16_fast(pk_mul4_v(k0_f, em0_v)));
            *reinterpret_cast<std::uint64_t*>(&ptile[16 + r][half_p * 16 + g * 4]) =
                bf16x4_to_u64(pack_f32x4_bf16_fast(pk_mul4_v(k1_f, em1_v)));
            prim::wait_lgkmcnt<0>();

            const prim::Bf16x8 kem_t0 = prim::ds_read_m32x16_bf16(&ptile[0][0] + lane * 8);
            const prim::Bf16x8 kem_t1 = prim::ds_read_m32x16_bf16(&ptile[16][0] + lane * 8);
            const prim::vec4_bf16 kem_b0 = select_bf16x4_half(kem_t0, half_p);
            const prim::vec4_bf16 kem_b1 = select_bf16x4_half(kem_t1, half_p);
            const prim::vec4_fp32 z4{0.0F, 0.0F, 0.0F, 0.0F};

            // qv = ep * (dP @ K_em) -> fold into dq_acc, dg_base
            {
                const prim::vec4_bf16 dp_00 = u64_to_bf16x4(
                    *reinterpret_cast<const std::uint64_t*>(&lds.main.p3b.dp_bf16[r][g * 4]));
                const prim::vec4_bf16 dp_10 = u64_to_bf16x4(
                    *reinterpret_cast<const std::uint64_t*>(&lds.main.p3b.dp_bf16[16 + r][g * 4]));
                const prim::vec4_bf16 dp_11 = u64_to_bf16x4(
                    *reinterpret_cast<const std::uint64_t*>(&lds.main.p3b.dp_bf16[16 + r][16 + g * 4]));
                const prim::vec4_fp32 qv_m0 = dev::mmac_bf16(dp_00, kem_b0, z4);
                prim::vec4_fp32 qv_m1 = dev::mmac_bf16(dp_10, kem_b0, z4);
                qv_m1 = dev::mmac_bf16(dp_11, kem_b1, qv_m1);
                // dp_bf16 rows >= rows are already 0.0F -> qv is already 0 for r >= rows!
                const prim::vec4_fp32 qv0 = pk_mul4_v(ep0_v, dev::mmac_to_contig_f32x4(qv_m0, r, g));
                const prim::vec4_fp32 qv1 = pk_mul4_v(ep1_v, dev::mmac_to_contig_f32x4(qv_m1, r, g));
                dq_acc0 = pk_add4_v(dq_acc0, qv0);
                dq_acc1 = pk_add4_v(dq_acc1, qv1);
                dg_base0 = pk_fma4_v(q0_f, qv0, dg_base0);
                dg_base1 = pk_fma4_v(q1_f, qv1, dg_base1);
            }

            // rv = ep * (dF @ K_em) -> fold into dk_acc, dbeta_k, dg_base
            {
                const prim::vec4_bf16 df_00 = u64_to_bf16x4(
                    *reinterpret_cast<const std::uint64_t*>(&lds.main.p3b.df_bf16[r][g * 4]));
                const prim::vec4_bf16 df_10 = u64_to_bf16x4(
                    *reinterpret_cast<const std::uint64_t*>(&lds.main.p3b.df_bf16[16 + r][g * 4]));
                const prim::vec4_bf16 df_11 = u64_to_bf16x4(
                    *reinterpret_cast<const std::uint64_t*>(&lds.main.p3b.df_bf16[16 + r][16 + g * 4]));
                const prim::vec4_fp32 rv_m0 = dev::mmac_bf16(df_00, kem_b0, z4);
                prim::vec4_fp32 rv_m1 = dev::mmac_bf16(df_10, kem_b0, z4);
                rv_m1 = dev::mmac_bf16(df_11, kem_b1, rv_m1);
                const prim::vec4_fp32 rv0 = pk_mul4_v(ep0_v, dev::mmac_to_contig_f32x4(rv_m0, r, g));
                const prim::vec4_fp32 rv1 = pk_mul4_v(ep1_v, dev::mmac_to_contig_f32x4(rv_m1, r, g));
                dk_acc0 = pk_fma4_v(b0_v, rv0, dk_acc0);
                dk_acc1 = pk_fma4_v(b1_v, rv1, dk_acc1);
                dg_base0 = pk_fma4_v(kb0_f, rv0, dg_base0);
                dg_base1 = pk_fma4_v(kb1_f, rv1, dg_base1);
                dbeta_k0 = fmaf(k0_f[0], rv0[0], fmaf(k0_f[1], rv0[1], fmaf(k0_f[2], rv0[2], fmaf(k0_f[3], rv0[3], dbeta_k0))));
                dbeta_k1 = fmaf(k1_f[0], rv1[0], fmaf(k1_f[1], rv1[1], fmaf(k1_f[2], rv1[2], fmaf(k1_f[3], rv1[3], dbeta_k1))));
            }

            // 2. Q_ep -> tv_raw = dP^T @ Q_ep
            prim::wait_lgkmcnt<0>();
            *reinterpret_cast<std::uint64_t*>(&ptile[r][half_p * 16 + g * 4]) =
                bf16x4_to_u64(pack_f32x4_bf16_fast(pk_mul4_v(q0_f, ep0_v)));
            *reinterpret_cast<std::uint64_t*>(&ptile[16 + r][half_p * 16 + g * 4]) =
                bf16x4_to_u64(pack_f32x4_bf16_fast(pk_mul4_v(q1_f, ep1_v)));
            prim::wait_lgkmcnt<0>();

            prim::vec4_fp32 tv_m0 = z4;
            prim::vec4_fp32 tv_m1 = z4;
            {
                const prim::Bf16x8 dpt0 = prim::ds_read_m32x16_bf16(&lds.main.p3b.dp_bf16[0][0] + lane * 8);
                const prim::Bf16x8 qep_t0 = prim::ds_read_m32x16_bf16(&ptile[0][0] + lane * 8);
                tv_m0 = dev::mmac_bf16(dpt0.b16x4[0], select_bf16x4_half(qep_t0, half_p), tv_m0);
            }
            {
                const prim::Bf16x8 dpt1 = prim::ds_read_m32x16_bf16(&lds.main.p3b.dp_bf16[16][0] + lane * 8);
                const prim::Bf16x8 qep_t1 = prim::ds_read_m32x16_bf16(&ptile[16][0] + lane * 8);
                const prim::vec4_bf16 qep_b1 = select_bf16x4_half(qep_t1, half_p);
                tv_m0 = dev::mmac_bf16(dpt1.b16x4[0], qep_b1, tv_m0);
                tv_m1 = dev::mmac_bf16(dpt1.b16x4[1], qep_b1, tv_m1);
            }

            // 3. beta * K_ep -> tv_raw += dF^T @ (beta * K_ep)
            prim::wait_lgkmcnt<0>();
            *reinterpret_cast<std::uint64_t*>(&ptile[r][half_p * 16 + g * 4]) =
                bf16x4_to_u64(pack_f32x4_bf16_fast(pk_mul4_v(kb0_f, ep0_v)));
            *reinterpret_cast<std::uint64_t*>(&ptile[16 + r][half_p * 16 + g * 4]) =
                bf16x4_to_u64(pack_f32x4_bf16_fast(pk_mul4_v(kb1_f, ep1_v)));
            prim::wait_lgkmcnt<0>();

            {
                const prim::Bf16x8 dft0 = prim::ds_read_m32x16_bf16(&lds.main.p3b.df_bf16[0][0] + lane * 8);
                const prim::Bf16x8 kb_t0 = prim::ds_read_m32x16_bf16(&ptile[0][0] + lane * 8);
                tv_m0 = dev::mmac_bf16(dft0.b16x4[0], select_bf16x4_half(kb_t0, half_p), tv_m0);
            }
            {
                const prim::Bf16x8 dft1 = prim::ds_read_m32x16_bf16(&lds.main.p3b.df_bf16[16][0] + lane * 8);
                const prim::Bf16x8 kb_t1 = prim::ds_read_m32x16_bf16(&ptile[16][0] + lane * 8);
                const prim::vec4_bf16 kb_b1 = select_bf16x4_half(kb_t1, half_p);
                tv_m0 = dev::mmac_bf16(dft1.b16x4[0], kb_b1, tv_m0);
                tv_m1 = dev::mmac_bf16(dft1.b16x4[1], kb_b1, tv_m1);
            }

            const prim::vec4_fp32 tv_c0 = dev::mmac_to_contig_f32x4(tv_m0, r, g);
            const prim::vec4_fp32 tv_c1 = dev::mmac_to_contig_f32x4(tv_m1, r, g);
            const prim::vec4_fp32 tv0 = pk_mul4_v(em0_v, prim::vec4_fp32{
                dev::f32_mask(m_v0, tv_c0[0]), dev::f32_mask(m_v0, tv_c0[1]),
                dev::f32_mask(m_v0, tv_c0[2]), dev::f32_mask(m_v0, tv_c0[3])});
            const prim::vec4_fp32 tv1 = pk_mul4_v(em1_v, prim::vec4_fp32{
                dev::f32_mask(m_v1, tv_c1[0]), dev::f32_mask(m_v1, tv_c1[1]),
                dev::f32_mask(m_v1, tv_c1[2]), dev::f32_mask(m_v1, tv_c1[3])});
            dk_acc0 = pk_add4_v(dk_acc0, tv0);
            dk_acc1 = pk_add4_v(dk_acc1, tv1);
            dg_base0 = pk_fma4_v(prim::vec4_fp32{-k0_f[0], -k0_f[1], -k0_f[2], -k0_f[3]}, tv0, dg_base0);
            dg_base1 = pk_fma4_v(prim::vec4_fp32{-k1_f[0], -k1_f[1], -k1_f[2], -k1_f[3]}, tv1, dg_base1);
        } else {
            // Cold exact FP32 direct exp2(g_cum[i, d] - g_cum[j, d]) (sequential jj -> ii fold!)
            #pragma nounroll
            for (int rt = 0; rt < 2; ++rt) {
                const int row = rt * 16 + r;
                if (row >= rows) continue;
                const std::size_t gi_o =
                    static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(row)) * hv_tok_stride + hv_head_off + d0;
                const prim::vec4_uint gi_u = gload<prim::vec4_uint>(gc_g + gi_o);
                prim::vec4_fp32 gi{};
                __builtin_memcpy(&gi, &gi_u, 16u);
                const float br = lds.beta[row];

                {
                    prim::vec4_fp32 qv_s{0.0F, 0.0F, 0.0F, 0.0F};
                    prim::vec4_fp32 rv_s{0.0F, 0.0F, 0.0F, 0.0F};
                    #pragma nounroll
                    for (int jj = 0; jj <= row; ++jj) {
                        const float dp_ij = lds.main.p3b.ext.cold.dp_f32[row][jj];
                        const float df_ij = lds.main.p3b.ext.cold.df_f32[row][jj];
                        const std::size_t kj_o =
                            static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(jj)) * qk_tok_stride + qk_head_off + d0;
                        const std::size_t gj_o =
                            static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(jj)) * hv_tok_stride + hv_head_off + d0;
                        const prim::vec4_fp32 kj = unpack_bf16x4_f32(u64_to_bf16x4(gload<std::uint64_t>(k_g + kj_o)));
                        const prim::vec4_uint gju = gload<prim::vec4_uint>(gc_g + gj_o);
                        prim::vec4_fp32 gj{};
                        __builtin_memcpy(&gj, &gju, 16u);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float k_rho = kj[c] * dev::hw_exp2_f32(gi[c] - gj[c]);
                            qv_s[c] = fmaf(dp_ij, k_rho, qv_s[c]);
                            rv_s[c] = fmaf(df_ij, k_rho, rv_s[c]);
                        }
                    }
                    const prim::vec4_fp32 qv_in = unpack_bf16x4_f32(u64_to_bf16x4((rt == 0) ? q0_u : q1_u));
                    const prim::vec4_fp32 kv_in = unpack_bf16x4_f32(u64_to_bf16x4((rt == 0) ? k0_u : k1_u));
                    prim::vec4_fp32 dk_add{}, dg_add{};
                    float db_add = 0.0F;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        dk_add[c] = br * rv_s[c];
                        db_add = fmaf(kv_in[c], rv_s[c], db_add);
                        dg_add[c] = fmaf(qv_in[c], qv_s[c], (kv_in[c] * br) * rv_s[c]);
                    }
                    if (rt == 0) {
                        dq_acc0 = pk_add4_v(dq_acc0, qv_s);
                        dk_acc0 = pk_add4_v(dk_acc0, dk_add);
                        dg_base0 = pk_add4_v(dg_base0, dg_add);
                        dbeta_k0 += db_add;
                    } else {
                        dq_acc1 = pk_add4_v(dq_acc1, qv_s);
                        dk_acc1 = pk_add4_v(dk_acc1, dk_add);
                        dg_base1 = pk_add4_v(dg_base1, dg_add);
                        dbeta_k1 += db_add;
                    }
                }

                {
                    prim::vec4_fp32 tv_s{0.0F, 0.0F, 0.0F, 0.0F};
                    #pragma nounroll
                    for (int ii = row; ii < rows; ++ii) {
                        const float dp_ir = lds.main.p3b.ext.cold.dp_f32[ii][row];
                        const float df_ir_b = lds.main.p3b.ext.cold.df_f32[ii][row] * lds.beta[ii];
                        const std::size_t qki_o =
                            static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(ii)) * qk_tok_stride + qk_head_off + d0;
                        const std::size_t gi2_o =
                            static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(ii)) * hv_tok_stride + hv_head_off + d0;
                        const prim::vec4_fp32 qi = unpack_bf16x4_f32(u64_to_bf16x4(gload<std::uint64_t>(q_g + qki_o)));
                        const prim::vec4_fp32 ki = unpack_bf16x4_f32(u64_to_bf16x4(gload<std::uint64_t>(k_g + qki_o)));
                        const prim::vec4_uint g2u = gload<prim::vec4_uint>(gc_g + gi2_o);
                        prim::vec4_fp32 gi2{};
                        __builtin_memcpy(&gi2, &g2u, 16u);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float rho = dev::hw_exp2_f32(gi2[c] - gi[c]);
                            tv_s[c] = fmaf(fmaf(dp_ir, qi[c], df_ir_b * ki[c]), rho, tv_s[c]);
                        }
                    }
                    const prim::vec4_fp32 kv_in = unpack_bf16x4_f32(u64_to_bf16x4((rt == 0) ? k0_u : k1_u));
                    prim::vec4_fp32 dg_sub{};
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        dg_sub[c] = -(kv_in[c] * tv_s[c]);
                    }
                    if (rt == 0) {
                        dk_acc0 = pk_add4_v(dk_acc0, tv_s);
                        dg_base0 = pk_add4_v(dg_base0, dg_sub);
                    } else {
                        dk_acc1 = pk_add4_v(dk_acc1, tv_s);
                        dg_base1 = pk_add4_v(dg_base1, dg_sub);
                    }
                }
            }
        }

        // Reduce dbeta_k across g = 0..3 -> lds.dbeta_k[kw][32]
        dbeta_k0 += prim::shfl_swap_f32<16>(dbeta_k0);
        dbeta_k0 += prim::shfl_xor_f32(dbeta_k0, 32);
        dbeta_k1 += prim::shfl_swap_f32<16>(dbeta_k1);
        dbeta_k1 += prim::shfl_xor_f32(dbeta_k1, 32);
        if (g == 0) {
            lds.dbeta_k[kw][r] = dbeta_k0;
            lds.dbeta_k[kw][16 + r] = dbeta_k1;
        }
        // Barrier BEFORE overlaying lds.main.scan_f32[8][32][16] over p3b_fast / p3b_cold!
        prim::wait_lgkmcnt<0, true>();

        if (tid < rows) {
            const float db_tot = (lds.dbeta_v[tid] +
                                  lds.dbeta_k[0][tid] + lds.dbeta_k[1][tid] +
                                  lds.dbeta_k[2][tid] + lds.dbeta_k[3][tid] +
                                  lds.dbeta_k[4][tid] + lds.dbeta_k[5][tid] +
                                  lds.dbeta_k[6][tid] + lds.dbeta_k[7][tid]) * lds.beta_mult[tid];
            const std::size_t b_off =
                static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(tid)) * static_cast<std::size_t>(Hv_now) +
                static_cast<std::size_t>(hv);
            dev::as_global_mut<float>(lds_read_arg(lds.kargs.dbeta_ptr))[b_off] = db_tot;
        }

        stage3_scan_dg_to_lds(
            lds.main.scan_f32, k_off, dg_base0, dg_base1,
            &lds.lt_k[k_off], lane, r, g);
        prim::wait_lgkmcnt<0, true>();

        // 512-thread 100% contiguous 512 B burst store of dG[32, 128] FP32 (2 rows/wave!)
        {
            float* dg_p = lds_read_arg(lds.kargs.dg_ptr);
            const int sr = tid >> 5;   // 0..15
            const int sc4 = tid & 31;  // 0..31 -> contiguous 128 floats!
            const int sc0 = sc4 * 4;
            const std::size_t col_off = hv_head_off + static_cast<std::size_t>(sc0);
            if (sr < rows) {
                prim::vec4_fp32 out0{
                    lds.main.scan_f32[sr][sc0 + 0], lds.main.scan_f32[sr][sc0 + 1],
                    lds.main.scan_f32[sr][sc0 + 2], lds.main.scan_f32[sr][sc0 + 3]};
                prim::vec4_uint raw0{};
                __builtin_memcpy(&raw0, &out0, 16u);
                *dev::as_global_mut<prim::vec4_uint>(
                    dg_p + static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(sr)) * hv_tok_stride + col_off) = raw0;
            }
            if (16 + sr < rows) {
                prim::vec4_fp32 out1{
                    lds.main.scan_f32[16 + sr][sc0 + 0], lds.main.scan_f32[16 + sr][sc0 + 1],
                    lds.main.scan_f32[16 + sr][sc0 + 2], lds.main.scan_f32[16 + sr][sc0 + 3]};
                prim::vec4_uint raw1{};
                __builtin_memcpy(&raw1, &out1, 16u);
                *dev::as_global_mut<prim::vec4_uint>(
                    dg_p + static_cast<std::size_t>(tok0 + static_cast<std::int64_t>(16 + sr)) * hv_tok_stride + col_off) = raw1;
            }
        }
        prim::wait_lgkmcnt<0, true>();
    }

    // Store deterministic GQA-accumulated dQ and dK via 512-thread contiguous 512 B bursts!
    const int kw_out = prim::readfirstlane(tid_init >> 6);
    const int lane_out = tid_init & 63;
    const int r_out = lane_out & 15;
    const int g_out = lane_out >> 4;
    const int c0_out = kw_out * 16 + g_out * 4;
    const int sr_o = tid_init >> 5;
    const int sc4_o = tid_init & 31;
    const int sc0_o = sc4_o * 4;
    const std::size_t qk_head_off_out = qk_head_off + static_cast<std::size_t>(sc0_o);
    const int dqkv_f32 = lds_read_arg(lds.kargs.dqkv_is_fp32);

    auto store_staged_qk = [&](void* dst_p, const void* norm_p, const float* rstd_p,
                               prim::vec4_fp32 v0, prim::vec4_fp32 v1) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            lds.main.scan_f32[r_out][c0_out + j] = v0[j];
            lds.main.scan_f32[16 + r_out][c0_out + j] = v1[j];
        }
        prim::wait_lgkmcnt<0, true>();
        #pragma unroll
        for (int half_r = 0; half_r < 2; ++half_r) {
            const int row_i = half_r * 16 + sr_o;
            const bool valid_r = (row_i < rows);
            const std::int64_t tok_i = tok0 + static_cast<std::int64_t>(valid_r ? row_i : 0);
            const std::size_t off_i =
                static_cast<std::size_t>(tok_i) * qk_tok_stride + qk_head_off_out;
            prim::vec4_fp32 out_v{
                lds.main.scan_f32[row_i][sc0_o + 0], lds.main.scan_f32[row_i][sc0_o + 1],
                lds.main.scan_f32[row_i][sc0_o + 2], lds.main.scan_f32[row_i][sc0_o + 3]};
            if (rstd_p != nullptr) {
                prim::vec4_fp32 nh{0.0F, 0.0F, 0.0F, 0.0F};
                float rstd = 0.0F;
                if (valid_r) {
                    nh = unpack_bf16x4_f32(u64_to_bf16x4(
                        gload<std::uint64_t>(dev::as_global_const<std::uint16_t>(norm_p) + off_i)));
                    rstd = dev::as_global_const<float>(rstd_p)[
                        static_cast<std::size_t>(tok_i) * static_cast<std::size_t>(Hq_now) +
                        static_cast<std::size_t>(hq)];
                }
                const float dot = prim::warp_sum_32(
                    fmaf(nh[0], out_v[0], fmaf(nh[1], out_v[1], fmaf(nh[2], out_v[2], nh[3] * out_v[3]))));
                if (valid_r) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        out_v[j] = rstd * fmaf(-nh[j], dot, out_v[j]);
                    }
                }
            }
            if (valid_r) {
                if (dqkv_f32 != 0) {
                    prim::vec4_uint raw_u{};
                    __builtin_memcpy(&raw_u, &out_v, 16u);
                    *dev::as_global_mut<prim::vec4_uint>(static_cast<float*>(dst_p) + off_i) = raw_u;
                } else {
                    *dev::as_global_mut<std::uint64_t>(static_cast<std::uint16_t*>(dst_p) + off_i) =
                        bf16x4_to_u64(pack_f32x4_bf16_fast(out_v));
                }
            }
        }
        prim::wait_lgkmcnt<0, true>();
    };
    store_staged_qk(
        lds_read_arg(lds.kargs.dq_ptr),
        lds_read_arg(lds.kargs.q_ptr),
        lds_read_arg(lds.kargs.q_rstd_ptr),
        dq_acc0, dq_acc1);
    store_staged_qk(
        lds_read_arg(lds.kargs.dk_ptr),
        lds_read_arg(lds.kargs.k_ptr),
        lds_read_arg(lds.kargs.k_rstd_ptr),
        dk_acc0, dk_acc1);
}

int resolve_kda_bwd_cu_count(int limit) noexcept {
    if (limit > 0) {
        return limit;
    }
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        return 64;
    }
    static std::atomic<int> cached_cus[64]{};
    const int c = cached_cus[dev].load(std::memory_order_relaxed);
    if (c > 0) {
        return c;
    }
    hipDeviceProp_t prop{};
    int cus = 64;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.multiProcessorCount > 0) {
        cus = prop.multiProcessorCount;
    }
    cached_cus[dev].store(cus, std::memory_order_relaxed);
    return cus;
}

}  // namespace

// ============================================================================
// Public Module Entrypoints
// ============================================================================
std::size_t kda_bwd_workspace_bytes(const HcuLaBwdParams* params) noexcept {
    return plan_kda_bwd_workspace(params).total_bytes;
}

HcuLaStatus launch_kda_bwd(const KdaBwdParams& params, hipStream_t stream) {
    const KdaParams& c = params.common;
    if (c.num_tokens <= 0 || c.total_chunks <= 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
    if (params.workspace_ptr == nullptr || params.workspace_bytes < params.ws.total_bytes) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    const int is_varlen = c.is_varlen;
    const int S = (is_varlen != 0) ? c.num_sequences : c.batch_size;
    const int per_seq_tokens = (is_varlen == 0 && S > 0) ? (c.num_tokens / S) : 0;
    const int Hq = c.num_query_heads;
    const int Hv = c.num_value_heads;
    const int gva = c.gva;
    const int total_chunks = c.total_chunks;

    const int state_v_first = c.state_v_first() ? 1 : 0;
    const int init_state_bf16 = c.init_state_bf16() ? 1 : 0;
    const int gating_fp32 = c.gating_input_is_fp32;
    const int fuse_beta_sig = c.fuse_beta_sigmoid() ? 1 : 0;
    const int allow_neg_eig = c.allow_neg_eigval() ? 1 : 0;

    std::uint8_t* tape_base = params.ws.slice_ptr<std::uint8_t>(
        params.workspace_ptr, params.ws.bwd_tape_off, params.ws.bwd_tape_bytes);
    if (tape_base == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    // 1. Optional device varlen chunk_offsets
    const std::int64_t* d_chunk_offsets = params.d_chunk_offsets;
    if (is_varlen != 0 && d_chunk_offsets == nullptr) {
        std::int64_t* co_ws = params.ws.slice_ptr<std::int64_t>(
            params.workspace_ptr, params.ws.chunk_offsets_off, params.ws.chunk_offsets_bytes);
        if (co_ws == nullptr || params.d_cu_seqlens == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        hipLaunchKernelGGL(
            kda_bwd_build_chunk_offsets_kernel, dim3(1), dim3(64), 0, stream,
            params.d_cu_seqlens, co_ws, S);
        d_chunk_offsets = co_ws;
    }

    // 2. Resolve Q/K L2Norm & Raw-Gate workspace slices (both fused inside Stage 0 prep_wu_kernel!)
    void* q_norm = nullptr;
    void* k_norm = nullptr;
    float* q_rstd = nullptr;
    float* k_rstd = nullptr;
    const void* q_eff = params.q_ptr;
    const void* k_eff = params.k_ptr;
    if (c.use_qk_l2norm()) {
        q_norm = params.ws.slice_ptr<void>(
            params.workspace_ptr, params.ws.q_norm_off, params.ws.q_norm_bytes);
        k_norm = params.ws.slice_ptr<void>(
            params.workspace_ptr, params.ws.k_norm_off, params.ws.k_norm_bytes);
        q_rstd = params.ws.slice_ptr<float>(
            params.workspace_ptr, params.ws.q_rstd_off, params.ws.q_rstd_bytes);
        k_rstd = params.ws.slice_ptr<float>(
            params.workspace_ptr, params.ws.k_rstd_off, params.ws.k_rstd_bytes);
        q_eff = q_norm;
        k_eff = k_norm;
    }

    const void* g_prep_in = params.decay_g_ptr;
    float* g_cum_ws = nullptr;
    const float* g_cum_eff = static_cast<const float*>(params.decay_g_ptr);
    int g_src_is_bf16 = 0;
    if (c.fuse_raw_gate()) {
        g_cum_ws = params.ws.slice_ptr<float>(
            params.workspace_ptr, params.ws.g_cum_off, params.ws.g_cum_bytes);
        const bool use_proj = (params.a_log_ptr != nullptr);
        g_prep_in = (use_proj && params.raw_a_ptr != nullptr) ? params.raw_a_ptr : params.decay_g_ptr;
        g_src_is_bf16 = (use_proj && params.raw_a_ptr != nullptr && gating_fp32 == 0) ? 1 : 0;
        g_cum_eff = g_cum_ws;
    }

    const bool has_factors =
        (c.ckpt_mode != HCU_LA_CKPT_NONE_RECOMPUTE) &&
        (params.saved_factor0_ptr != nullptr) &&
        (params.saved_factor1_ptr != nullptr);
    const bool has_full_h =
        (c.ckpt_mode == HCU_LA_CKPT_FULL_WITH_H) &&
        (params.saved_h_ptr != nullptr);

    // 3. Stage 0: 8-Wave Chunk-Parallel Fused L2Norm + g_cumsum + Akk/Aqk + W + U (3blk/24w!)
    KdaBwdPrepArgs prep_args{};
    prep_args.q_ptr = params.q_ptr;
    prep_args.k_ptr = params.k_ptr;
    prep_args.v_ptr = params.v_ptr;
    prep_args.g_in_ptr = g_prep_in;
    prep_args.a_log_ptr = params.a_log_ptr;
    prep_args.dt_bias_ptr = params.dt_bias_ptr;
    prep_args.beta_ptr = params.beta_ptr;
    prep_args.saved_aqk_ptr = has_factors ? params.saved_factor0_ptr : nullptr;
    prep_args.saved_akk_ptr = has_factors ? params.saved_factor1_ptr : nullptr;
    prep_args.q_norm_out = q_norm;
    prep_args.k_norm_out = k_norm;
    prep_args.q_rstd_out = q_rstd;
    prep_args.k_rstd_out = k_rstd;
    prep_args.g_cum_out = g_cum_ws;
    prep_args.tape_base = tape_base;
    prep_args.d_cu_seqlens = params.d_cu_seqlens;
    prep_args.d_chunk_offsets = d_chunk_offsets;
    prep_args.is_varlen = is_varlen;
    prep_args.per_seq_tokens = per_seq_tokens;
    prep_args.num_sequences = S;
    prep_args.total_chunks = total_chunks;
    prep_args.Hq = Hq;
    prep_args.Hv = Hv;
    prep_args.gva = gva;
    prep_args.scale = c.eff_scale;
    prep_args.l2norm_eps = c.l2norm_eps;
    prep_args.sp_beta = c.softplus_beta;
    prep_args.inv_sp_beta = 1.0F / c.softplus_beta;
    prep_args.sp_thresh = c.softplus_threshold;
    prep_args.lower_bound = c.lower_bound;
    prep_args.use_qk_l2norm = c.use_qk_l2norm() ? 1 : 0;
    prep_args.fuse_raw_gate = c.fuse_raw_gate() ? 1 : 0;
    prep_args.g_src_is_bf16 = g_src_is_bf16;
    prep_args.dt_bias_is_bf16 = c.dt_bias_is_bf16;
    prep_args.safe_gate = c.safe_gate() ? 1 : 0;
    prep_args.gating_fp32 = gating_fp32;
    prep_args.fuse_beta_sig = fuse_beta_sig;
    prep_args.allow_neg_eig = allow_neg_eig;
    hipLaunchKernelGGL(
        kda_bwd_prep_wu_kernel,
        dim3(static_cast<unsigned>(Hv), static_cast<unsigned>(total_chunks)),
        dim3(512), 0, stream, prep_args);

    // 4. Stage 1: FULL_WITH_H chunk-parallel OR CU-aware Split-V forward state replay (SV in {1,2,4,8}).
    // Only split V when total CTAs fill < 75% of device CUs (4*shv*SV < 3*hw_cus); beyond 75% fill
    // (e.g., shv=64 on 80-CU gfx936), doubling SV creates a partial 2nd wave and 2x redundant Q/K/g reads.
    const std::int64_t hw_cus_3 = static_cast<std::int64_t>(resolve_kda_bwd_cu_count(c.execution_cu_limit)) * 3;
    const std::int64_t shv64 = static_cast<std::int64_t>(S) * static_cast<std::int64_t>(Hv);
    const int shv = S * Hv;
    const int bwd_vsub = (shv64 * 4 >= hw_cus_3) ? 128
                       : (shv64 * 8 >= hw_cus_3) ? 64
                       : (shv64 * 16 >= hw_cus_3) ? 32
                       : 16;
    if (has_full_h) {
        hipLaunchKernelGGL(
            kda_bwd_fullh_y_kernel,
            dim3(static_cast<unsigned>(Hv), static_cast<unsigned>(total_chunks)),
            dim3(256), 0, stream,
            params.saved_h_ptr, tape_base,
            params.d_cu_seqlens, d_chunk_offsets,
            is_varlen, per_seq_tokens, S, total_chunks, Hv);
    } else if (bwd_vsub == 128) {
        hipLaunchKernelGGL(
            (kda_bwd_replay_state_kernel<128>),
            dim3(static_cast<unsigned>(shv), 1u),
            dim3(512), 0, stream,
            k_eff, g_cum_eff, params.initial_state_ptr, tape_base,
            params.d_cu_seqlens, d_chunk_offsets,
            is_varlen, per_seq_tokens, Hq, Hv, gva,
            state_v_first, init_state_bf16);
    } else if (bwd_vsub == 64) {
        hipLaunchKernelGGL(
            (kda_bwd_replay_state_kernel<64>),
            dim3(static_cast<unsigned>(shv), 2u),
            dim3(256), 0, stream,
            k_eff, g_cum_eff, params.initial_state_ptr, tape_base,
            params.d_cu_seqlens, d_chunk_offsets,
            is_varlen, per_seq_tokens, Hq, Hv, gva,
            state_v_first, init_state_bf16);
    } else if (bwd_vsub == 32) {
        hipLaunchKernelGGL(
            (kda_bwd_replay_state_kernel<32>),
            dim3(static_cast<unsigned>(shv), 4u),
            dim3(256), 0, stream,
            k_eff, g_cum_eff, params.initial_state_ptr, tape_base,
            params.d_cu_seqlens, d_chunk_offsets,
            is_varlen, per_seq_tokens, Hq, Hv, gva,
            state_v_first, init_state_bf16);
    } else {
        hipLaunchKernelGGL(
            (kda_bwd_replay_state_kernel<16>),
            dim3(static_cast<unsigned>(shv), 8u),
            dim3(256), 0, stream,
            k_eff, g_cum_eff, params.initial_state_ptr, tape_base,
            params.d_cu_seqlens, d_chunk_offsets,
            is_varlen, per_seq_tokens, Hq, Hv, gva,
            state_v_first, init_state_bf16);
    }

    // 5. Stage 2: CU-aware Split-V reverse dH scan -> dH_end (BFP9), dZ, dV, dH0 (SV in {1,2,4,8})
    KdaBwdRevArgs rev_args{};
    rev_args.q_ptr = q_eff;
    rev_args.k_ptr = k_eff;
    rev_args.g_cum_ptr = g_cum_eff;
    rev_args.beta_ptr = params.beta_ptr;
    rev_args.dout_ptr = params.dout_ptr;
    rev_args.dht_ptr = params.dht_ptr;
    rev_args.dv_ptr = params.dv_ptr;
    rev_args.dh0_ptr = params.dh0_ptr;
    rev_args.tape_base = tape_base;
    rev_args.d_cu_seqlens = params.d_cu_seqlens;
    rev_args.d_chunk_offsets = d_chunk_offsets;
    rev_args.is_varlen = is_varlen;
    rev_args.per_seq_tokens = per_seq_tokens;
    rev_args.Hq = Hq;
    rev_args.Hv = Hv;
    rev_args.gva = gva;
    rev_args.scale = c.eff_scale;
    rev_args.state_v_first = state_v_first;
    rev_args.gating_fp32 = gating_fp32;
    rev_args.fuse_beta_sig = fuse_beta_sig;
    rev_args.allow_neg_eig = allow_neg_eig;
    if (bwd_vsub == 128) {
        hipLaunchKernelGGL(
            (kda_bwd_rev_state_kernel<128>),
            dim3(static_cast<unsigned>(shv), 1u),
            dim3(512), 0, stream, rev_args);
    } else if (bwd_vsub == 64) {
        hipLaunchKernelGGL(
            (kda_bwd_rev_state_kernel<64>),
            dim3(static_cast<unsigned>(shv), 2u),
            dim3(256), 0, stream, rev_args);
    } else if (bwd_vsub == 32) {
        hipLaunchKernelGGL(
            (kda_bwd_rev_state_kernel<32>),
            dim3(static_cast<unsigned>(shv), 4u),
            dim3(256), 0, stream, rev_args);
    } else {
        hipLaunchKernelGGL(
            (kda_bwd_rev_state_kernel<16>),
            dim3(static_cast<unsigned>(shv), 8u),
            dim3(256), 0, stream, rev_args);
    }

    // 6. Stage 3: 8-Wave Chunk-parallel GQA-fused epilogue (with inlined L2Norm & Beta VJPs!)
    KdaBwdEpiArgs epi_args{};
    epi_args.q_ptr = q_eff;
    epi_args.k_ptr = k_eff;
    epi_args.v_ptr = params.v_ptr;
    epi_args.g_cum_ptr = g_cum_eff;
    epi_args.beta_ptr = params.beta_ptr;
    epi_args.dout_ptr = params.dout_ptr;
    epi_args.q_rstd_ptr = q_rstd;
    epi_args.k_rstd_ptr = k_rstd;
    epi_args.tape_base = tape_base;
    epi_args.dq_ptr = params.dq_ptr;
    epi_args.dk_ptr = params.dk_ptr;
    epi_args.dg_ptr = params.dg_ptr;
    epi_args.dbeta_ptr = params.dbeta_ptr;
    epi_args.d_cu_seqlens = params.d_cu_seqlens;
    epi_args.d_chunk_offsets = d_chunk_offsets;
    epi_args.is_varlen = is_varlen;
    epi_args.per_seq_tokens = per_seq_tokens;
    epi_args.num_sequences = S;
    epi_args.total_chunks = total_chunks;
    epi_args.Hq = Hq;
    epi_args.Hv = Hv;
    epi_args.gva = gva;
    epi_args.scale = c.eff_scale;
    epi_args.dqkv_is_fp32 = params.dqkv_is_fp32;
    epi_args.gating_fp32 = gating_fp32;
    epi_args.fuse_beta_sig = fuse_beta_sig;
    epi_args.allow_neg_eig = allow_neg_eig;
    hipLaunchKernelGGL(
        kda_bwd_epilogue_kernel,
        dim3(static_cast<unsigned>(Hq), static_cast<unsigned>(total_chunks)),
        dim3(512), 0, stream, epi_args);

    const hipError_t err = hipGetLastError();
    return (err == hipSuccess) ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_HIP_ERROR;
}

}  // namespace hcu_la::ops::kda::gfx938
