// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// KDA Forward (Training Chunk-32 Prefill + Paged SGLang EXTEND + Exact 2-Stage Chunk-Parallel)
// Engine for gfx936 and gfx938.
//
//
// Dual-path architecture:
//   - Path A (Exact 2-Stage Chunk-Parallel, activated under AUTO_CP + I3 + dense + B*Hv <= 128):
//       * Stage 1 (`kda_fwd_stage1_prep_kernel`, grid=(Hv, total_chunks), 8 waves, <= 21.5 KiB LDS):
//           Fused 16B vectorized DPP g-cumsum + overlapped Q/K L2Norm + parallel Aqk/Akk
//           (with exact FP32 cold rescue) + W/U_T/K_dec exported directly from MMAC registers
//           into a compact 34,816 B/(chunk, hv) record (1,088 B/tok/h), pre-permuted on gfx936
//           by the exact 4g+i <-> g+4i involution.
//       * Stage 2 (`kda_fwd_stage2_recur_kernel<kWaves>`, kWaves in {1,2,4,8}, BV=16..128):
//           Zero s_barrier, zero ds_swizzle/ds_bpermute (even on gfx936), zero exp2/cold-path,
//           single ht_reg BF16 conversion shared across OH^T + WH^T, private 1 KiB/wave o_lds,
//           cross-chunk software-pipelined 16B global loads.
//   - Path B (Upgraded 0 B-Workspace Single-Pass Fused `kda_fwd_chunk32_kernel`):
//       * Used for large B*Hv (> 128), !AUTO_CP, flags == 0, SGLang EXTEND, FACTORS_ONLY/FULL_WITH_H,
//         and as safe fallback if workspace == nullptr.
//       * Shares the 16B vectorized DPP g-cumsum + overlapped Q/K L2Norm Step-0 engine and enables
//         Split-V=2 even with FUSE_RAW_GATE.

#include "ops/kda/gfx936-gfx938/kda_fwd_gfx938.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace hcu_la::ops::kda::gfx938 {
namespace {

using namespace fwd_detail;

// ============================================================================
// Exact 2-Stage Chunk-Parallel Planner (0 B Cross-Layer Saved in I3)
// ============================================================================
struct KdaTwoStagePlan {
    int enabled = 0;
    int per_seq_chunks = 0;
    int total_chunks = 0;
    std::size_t ws_bytes = 0u;
};

inline KdaTwoStagePlan plan_kda_two_stage(const HcuLaFwdParams* p) noexcept {
    KdaTwoStagePlan plan{};
    if (p == nullptr || p->topo.num_tokens <= 0) {
        return plan;
    }
    if ((p->flags & HCU_LA_FLAG_AUTO_CP) == 0u) {
        return plan;
    }
    if (p->ckpt_mode != HCU_LA_CKPT_NONE_RECOMPUTE) {
        return plan;
    }
    if ((p->flags & (HCU_LA_FLAG_PAGED_INIT_STATE | HCU_LA_FLAG_PAGED_FINAL_STATE)) != 0u) {
        return plan;
    }
    const HcuLaTopology& t = p->topo;
    if (t.is_varlen != 0 || t.d_cache_indices != nullptr || t.d_has_initial_state != nullptr) {
        return plan;
    }
    if (t.batch_size <= 0 || t.num_value_heads <= 0) {
        return plan;
    }
    const int per_seq_tokens = t.num_tokens / t.batch_size;
    if (per_seq_tokens <= 0) {
        return plan;
    }
    const int per_seq_chunks = (per_seq_tokens + kChunkSize - 1) / kChunkSize;
    const int total_chunks = t.batch_size * per_seq_chunks;
    const int bh = t.batch_size * t.num_value_heads;
    // Engage when sequence has >= 8 chunks (T >= 256), B*Hv <= 96 (above 96, 0-WS Fused wins!),
    // and grid.y fits in 65535.
    if (per_seq_chunks < 8 || bh > 96 || total_chunks > 65535) {
        return plan;
    }
    plan.enabled = 1;
    plan.per_seq_chunks = per_seq_chunks;
    plan.total_chunks = total_chunks;
    plan.ws_bytes = align_up(
        static_cast<std::size_t>(total_chunks) *
        static_cast<std::size_t>(t.num_value_heads) *
        kStage1RecBytes);
    return plan;
}

inline std::size_t kda_fwd_internal_varlen_ws_bytes(const HcuLaFwdParams* p) noexcept {
    if (p == nullptr || p->topo.num_tokens <= 0) return 0u;
    const HcuLaTopology& t = p->topo;
    if (t.is_varlen != 0 && p->ckpt_mode == HCU_LA_CKPT_FULL_WITH_H &&
        t.num_sequences > 0 && t.d_chunk_offsets == nullptr) {
        return align_up(static_cast<std::size_t>(t.num_sequences + 1) * sizeof(std::int64_t));
    }
    return 0u;
}

// ============================================================================
// Helper Kernel: Device-Side Varlen Chunk Offsets (0 B LDS, HIP-Graph safe)
// ============================================================================
__global__ __launch_bounds__(64, 4)
void kda_fwd_varlen_chunk_offsets_kernel(
    const std::int64_t* cu_seqlens,
    std::int64_t* chunk_offsets,
    int num_sequences) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    const auto* cu = dev::as_global_const<std::int64_t>(cu_seqlens);
    auto* co = dev::as_global_mut<std::int64_t>(chunk_offsets);
    std::int64_t acc = 0LL;
    co[0] = 0LL;
#pragma unroll 1
    for (int s = 0; s < num_sequences; ++s) {
        const std::int64_t len = cu[s + 1] - cu[s];
        if (len > 0LL) {
            acc += (len + static_cast<std::int64_t>(kChunkSize - 1)) /
                   static_cast<std::int64_t>(kChunkSize);
        }
        co[s + 1] = acc;
    }
}

// ============================================================================
// Shared Device Helpers (reading args from lds.args on demand -> 0 SGPR spill!)
// ============================================================================
template <typename ArgsT>
__device__ __forceinline__ void stage_pod_to_lds(
    ArgsT& lds_dst, const ArgsT& src_args, int tid) {
    constexpr int kWords = static_cast<int>(sizeof(ArgsT) / sizeof(std::uint32_t));
    const auto* src = reinterpret_cast<const std::uint32_t*>(&src_args);
    auto* dst = reinterpret_cast<std::uint32_t*>(&lds_dst);
    if (tid < kWords) {
        dst[tid] = src[tid];
    }
}

__device__ __forceinline__ void stage_args_to_lds(
    KdaFwdLds& lds, const KdaFwdKernelArgs& args, int tid) {
    stage_pod_to_lds(lds.args, args, tid);
}

// Compact 1-row rolled FUSE_RAW_GATE cumsum for Cold Rescue only (~250 B .text!).
template <int kWaves>
__device__ __forceinline__ void compute_fused_raw_g_cumsum_to_lds_cold(
    KdaFwdLds& lds,
    std::int64_t tok0,
    int valid_rows,
    int tid) {
#pragma clang fp contract(off)
    const int d = tid & 127;
    const std::uint32_t hv_u = static_cast<std::uint32_t>(lds_load_i32_uniform(lds.hv_id));
    const std::uint32_t nvh_u = static_cast<std::uint32_t>(lds_load_i32_uniform(lds.args.num_value_heads));
    const std::uint32_t uflags = lds_load_u32_uniform(lds.args.uflags);
    const float neg_exp_alog = lds_load_f32_uniform(lds.neg_exp_alog);
    const void* g_in_ptr = lds_load_ptr_uniform(lds.args.g_in_ptr);
    const bool raw_bf16 = (uflags & kFwdFlagRawABf16) != 0u;
    const bool fuse_proj = (uflags & kFwdFlagFuseProjAlog) != 0u;
    const bool safe_gate = (uflags & kFwdFlagSafeGate) != 0u;
    const float sp_b = fuse_proj ? lds_load_f32_uniform(lds.args.softplus_beta) : 0.0F;
    const float sp_ib = fuse_proj ? lds_load_f32_uniform(lds.args.inv_softplus_beta) : 0.0F;
    const float sp_t = fuse_proj ? lds_load_f32_uniform(lds.args.softplus_threshold) : 0.0F;
    const float lb = safe_gate ? lds_load_f32_uniform(lds.args.lower_bound) : 0.0F;
    float dt_bias_d = 0.0F;
    if (fuse_proj) {
        const void* dt_ptr = lds_load_ptr_uniform(lds.args.dt_bias_ptr);
        if (dt_ptr != nullptr) {
            const std::size_t doff = static_cast<std::size_t>(hv_u) * 128u + static_cast<std::size_t>(d);
            dt_bias_d = ((uflags & kFwdFlagDtBiasBf16) != 0u)
                ? prim::bf16_to_f32(dev::as_global_const<std::uint16_t>(dt_ptr)[doff])
                : dev::as_global_const<float>(dt_ptr)[doff];
        }
    }

    constexpr int kSegRows = (kWaves == 8) ? 8 : 16;
    const int seg = tid >> 7;
    const int r0 = seg * kSegRows;
    float acc = 0.0F;
#pragma unroll 1
    for (int j = 0; j < kSegRows; ++j) {
        const int rt = r0 + j;
        float gv = 0.0F;
        if (rt < valid_rows) {
            const std::size_t goff =
                (static_cast<std::size_t>(tok0 + rt) * static_cast<std::size_t>(nvh_u) +
                 static_cast<std::size_t>(hv_u)) * 128u + static_cast<std::size_t>(d);
            gv = raw_bf16
                ? prim::bf16_to_f32(dev::as_global_const<std::uint16_t>(g_in_ptr)[goff])
                : dev::as_global_const<float>(g_in_ptr)[goff];
            if (fuse_proj) {
                gv = neg_exp_alog * dev::kda_softplus_f32(gv + dt_bias_d, sp_b, sp_ib, sp_t);
            }
            if (safe_gate && lb < 0.0F) {
                gv = fmaxf(gv, lb);
            }
            // Clamp single-step log2 decay at -320 (0.5 * -320 = -160 < -149 -> exp2 == +0.0f in FP32)
            // so 32-token g_cum stays finite (>= -10240) and never triggers (-Inf) - (-Inf) = NaN.
            gv = fmaxf(gv * kLog2E, -320.0F);
        }
        acc += gv;
        lds.main.g_f32[rt][d] = acc;
    }
    if (seg < ((kWaves == 8) ? 3 : 1)) {
        lds.f0.gscan_seg_sum[seg][d] = acc;
    }
    prim::wait_lgkmcnt<0, true>();

    float pref = 0.0F;
    if (seg >= 1) pref += lds.f0.gscan_seg_sum[0][d];
    if constexpr (kWaves == 8) {
        if (seg >= 2) pref += lds.f0.gscan_seg_sum[1][d];
        if (seg >= 3) pref += lds.f0.gscan_seg_sum[2][d];
    }
#pragma unroll 1
    for (int j = 0; j < kSegRows; ++j) {
        const int r_tok = r0 + j;
        const float val = (r_tok < valid_rows) ? (lds.main.g_f32[r_tok][d] + pref) : 0.0F;
        lds.main.g_f32[r_tok][d] = val;
        if (r_tok == valid_rows - 1) {
            lds.exp2_glast[exp2_glast_lds_idx(d)] = dev::hw_exp2_f32(val);
        }
    }
    prim::wait_lgkmcnt<0, true>();
}

// ============================================================================
// Vectorized Register-Resident Step-0 Engine (shared by Stage 1 & Path B Fused):
//   - 32 lanes per row (col4 = tid & 31, 4 consecutive channels/lane) ->
//     100% coalesced 16B float4 g loads & 8B BF16x4 Q/K loads.
//   - Fused 16-lane (kWaves=8) or 8-lane (kWaves=4) DPP prefix sum in 8 KiB
//     0%-BC seg_sum (0 lds.main.g_f32 round-trip!), overlapping Q/K L2Norm!
//   - Leaves Q_g in lds.main.mat.work8k (swiz128_b64), K_neg in lds.main.mat.kneg
//     (swiz128_blk4), lds.exp2_glast, lds.beta, lds.cold_flag, kb_out in regs,
//     and (when kExportKdec) kd_out in regs!
// ============================================================================
template <int kWaves, bool kExportKdec, bool kScaleQg>
__device__ __forceinline__ void prepare_step0_vec4(
    KdaFwdLds& lds,
    std::int64_t tok0,
    std::int64_t qk_chk_off,
    std::int64_t vg_chk_off,
    int valid_rows,
    int tid_in,
    vec4_bf16 (&kb_out)[(kWaves == 8) ? 2 : 4],
    vec4_bf16 (&kd_out)[(kWaves == 8) ? 2 : 4]) {
#pragma clang fp contract(off)
    constexpr int kRowsPerSeg = (kWaves == 8) ? 2 : 4;
    const int t0 = no_licm_i32(tid_in);
    const int col4 = t0 & 31;
    const int seg = t0 >> 5;
    const int r0 = seg * kRowsPerSeg;
    const std::uint32_t col4_elem = static_cast<std::uint32_t>(col4) << 2;

    const std::uint32_t uflags = lds_load_u32_uniform(lds.args.uflags);
    const std::uint32_t nqh_u = static_cast<std::uint32_t>(lds_load_i32_uniform(lds.args.num_query_heads));
    const std::uint32_t nvh_u = static_cast<std::uint32_t>(lds_load_i32_uniform(lds.args.num_value_heads));
    const int hv = lds_load_i32_uniform(lds.hv_id);
    const bool fuse_raw = (uflags & kFwdFlagFuseRawGate) != 0u;
    const bool fuse_proj = fuse_raw && ((uflags & kFwdFlagFuseProjAlog) != 0u);
    const bool raw_bf16 = fuse_proj && ((uflags & kFwdFlagRawABf16) != 0u);
    const bool safe_gate = fuse_raw && ((uflags & kFwdFlagSafeGate) != 0u);
    const bool use_l2norm = (uflags & kFwdFlagUseQkL2Norm) != 0u;

    const std::uint16_t* q_cur =
        static_cast<const std::uint16_t*>(lds_load_ptr_uniform(lds.args.q_ptr)) + qk_chk_off;
    const std::uint16_t* k_cur =
        static_cast<const std::uint16_t*>(lds_load_ptr_uniform(lds.args.k_ptr)) + qk_chk_off;
    const void* g_base_void = lds_load_ptr_uniform(lds.args.g_in_ptr);
    const void* beta_ptr = lds_load_ptr_uniform(lds.args.beta_ptr);

    // 1. Burst-issue ALL global loads for all kRowsPerSeg rows (100% coalesced!)
    vec4_bf16 q_raw0{0u, 0u, 0u, 0u}, q_raw1{0u, 0u, 0u, 0u}, q_raw2{0u, 0u, 0u, 0u}, q_raw3{0u, 0u, 0u, 0u};
    vec4_bf16 k_raw0{0u, 0u, 0u, 0u}, k_raw1{0u, 0u, 0u, 0u}, k_raw2{0u, 0u, 0u, 0u}, k_raw3{0u, 0u, 0u, 0u};
    vec4_fp32 g_val0{0.0F, 0.0F, 0.0F, 0.0F}, g_val1{0.0F, 0.0F, 0.0F, 0.0F};
    vec4_fp32 g_val2{0.0F, 0.0F, 0.0F, 0.0F}, g_val3{0.0F, 0.0F, 0.0F, 0.0F};
    std::uint32_t b_raw0 = 0u, b_raw1 = 0u, b_raw2 = 0u, b_raw3 = 0u;

    auto load_one_row = [&](int row, vec4_bf16& qr, vec4_bf16& kr, vec4_fp32& gv, std::uint32_t& br) {
        if (row < valid_rows) {
            const std::uint32_t ru = static_cast<std::uint32_t>(row);
            const std::uint32_t qk_off = ((ru * nqh_u) << 7) + col4_elem;
            const std::uint32_t g_off = ((ru * nvh_u) << 7) + col4_elem;
            qr = load_bf16x4_global_u32(q_cur, qk_off);
            kr = load_bf16x4_global_u32(k_cur, qk_off);
            if (raw_bf16) {
                const auto* g16 = static_cast<const std::uint16_t*>(g_base_void) + vg_chk_off;
                gv = unpack_bf16x4_f32(load_bf16x4_global_u32(g16, g_off));
            } else {
                const auto* g32 = static_cast<const float*>(g_base_void) + vg_chk_off;
                gv = load_f32x4_global_u32(g32, g_off);
            }
            br = load_raw_beta_async(beta_ptr, tok0 + row, hv, static_cast<int>(nvh_u), uflags);
        }
    };
    if constexpr (kRowsPerSeg == 2) {
        load_one_row(r0 + 0, q_raw0, k_raw0, g_val0, b_raw0);
        load_one_row(r0 + 1, q_raw1, k_raw1, g_val1, b_raw1);
    } else {
#pragma unroll 1
        for (int ir = 0; ir < 4; ++ir) {
            vec4_bf16 qr{0u, 0u, 0u, 0u}, kr{0u, 0u, 0u, 0u};
            vec4_fp32 gv{0.0F, 0.0F, 0.0F, 0.0F};
            std::uint32_t br = 0u;
            load_one_row(r0 + ir, qr, kr, gv, br);
            if (ir == 0)      { q_raw0 = qr; k_raw0 = kr; g_val0 = gv; b_raw0 = br; }
            else if (ir == 1) { q_raw1 = qr; k_raw1 = kr; g_val1 = gv; b_raw1 = br; }
            else if (ir == 2) { q_raw2 = qr; k_raw2 = kr; g_val2 = gv; b_raw2 = br; }
            else              { q_raw3 = qr; k_raw3 = kr; g_val3 = gv; b_raw3 = br; }
        }
    }

    // 2. Fused raw-gate transform + local segment cumsum -> write 8 KiB seg_sum to work8k
    auto* seg_lds = reinterpret_cast<vec4_fp32*>(&lds.main.mat.work8k[0][0]);
    if (fuse_raw) {
        vec4_fp32 dt_b{0.0F, 0.0F, 0.0F, 0.0F};
        float neg_exp_alog = 0.0F;
        float sp_b = 0.0F, sp_ib = 0.0F, sp_t = 0.0F;
        if (__builtin_expect(fuse_proj, 0)) {
            neg_exp_alog = lds_load_f32_uniform(lds.neg_exp_alog);
            sp_b = lds_load_f32_uniform(lds.args.softplus_beta);
            sp_ib = lds_load_f32_uniform(lds.args.inv_softplus_beta);
            sp_t = lds_load_f32_uniform(lds.args.softplus_threshold);
            const void* dt_ptr = lds_load_ptr_uniform(lds.args.dt_bias_ptr);
            if (dt_ptr != nullptr) {
                const std::size_t doff =
                    static_cast<std::size_t>(hv) * 128u + static_cast<std::size_t>(col4_elem);
                if ((uflags & kFwdFlagDtBiasBf16) != 0u) {
                    dt_b = unpack_bf16x4_f32(*dev::as_global_const<vec4_bf16>(
                        static_cast<const std::uint16_t*>(dt_ptr) + doff));
                } else {
                    dt_b = *dev::as_global_const<vec4_fp32>(
                        static_cast<const float*>(dt_ptr) + doff);
                }
            }
        }
        const float lb = safe_gate ? lds_load_f32_uniform(lds.args.lower_bound) : 0.0F;
        const vec2_fp32 l2e2{kLog2E, kLog2E};
        vec4_fp32 acc{0.0F, 0.0F, 0.0F, 0.0F};
        auto accum_g_row = [&](int row, vec4_fp32& gv) {
            if (row < valid_rows) {
                if (__builtin_expect(fuse_proj, 0)) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        gv[i] = neg_exp_alog * dev::kda_softplus_f32(gv[i] + dt_b[i], sp_b, sp_ib, sp_t);
                    }
                }
                if (__builtin_expect(safe_gate && lb < 0.0F, 0)) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) gv[i] = fmaxf(gv[i], lb);
                }
                const vec2_fp32 m0 = dev::pk_mul_f32(vec2_fp32{gv[0], gv[1]}, l2e2);
                const vec2_fp32 m1 = dev::pk_mul_f32(vec2_fp32{gv[2], gv[3]}, l2e2);
                const vec2_fp32 c0{fmaxf(m0[0], -320.0F), fmaxf(m0[1], -320.0F)};
                const vec2_fp32 c1{fmaxf(m1[0], -320.0F), fmaxf(m1[1], -320.0F)};
                const vec2_fp32 a0 = dev::pk_add_f32(vec2_fp32{acc[0], acc[1]}, c0);
                const vec2_fp32 a1 = dev::pk_add_f32(vec2_fp32{acc[2], acc[3]}, c1);
                acc = vec4_fp32{a0[0], a0[1], a1[0], a1[1]};
            }
            gv = acc;
        };
        if constexpr (kRowsPerSeg == 2) {
            accum_g_row(r0 + 0, g_val0);
            accum_g_row(r0 + 1, g_val1);
        } else {
#pragma unroll 1
            for (int ir = 0; ir < 4; ++ir) {
                vec4_fp32 gv = (ir == 0) ? g_val0 : ((ir == 1) ? g_val1 : ((ir == 2) ? g_val2 : g_val3));
                accum_g_row(r0 + ir, gv);
                if (ir == 0)      g_val0 = gv;
                else if (ir == 1) g_val1 = gv;
                else if (ir == 2) g_val2 = gv;
                else              g_val3 = gv;
            }
        }
        seg_lds[seg * 32 + (col4 ^ (seg & 7))] = acc;
    }

    // 3. Unpack Q/K & run 32-lane Q/K L2Norm OVERLAPPED with seg_sum LDS write!
    vec4_fp32 qf0{}, qf1{}, qf2{}, qf3{};
    vec4_fp32 kf0{}, kf1{}, kf2{}, kf3{};
    float bv0 = 0.0F, bv1 = 0.0F, bv2 = 0.0F, bv3 = 0.0F;
    const float eps = use_l2norm ? lds_load_f32_uniform(lds.args.l2norm_eps) : 0.0F;
    const float eff_scale = kScaleQg ? lds_load_f32_uniform(lds.args.eff_scale) : 1.0F;
    const vec2_fp32 sc2{eff_scale, eff_scale};

    auto unpack_norm_row = [&](int row, vec4_bf16 qr, vec4_bf16 kr, std::uint32_t br,
                               vec4_fp32& q_out, vec4_fp32& k_out, float& b_out) {
        vec4_fp32 qv = unpack_bf16x4_f32(qr);
        vec4_fp32 kv = unpack_bf16x4_f32(kr);
        const float b_dec = (row < valid_rows) ? decode_prepared_beta(br, uflags) : 0.0F;
        if (col4 == 0) {
            lds.beta[row] = b_dec;
        }
        if (use_l2norm) {
            l2norm_f32x4_row32(qv, eps);
            l2norm_f32x4_row32(kv, eps);
        }
        if constexpr (kScaleQg) {
            const vec2_fp32 qs0 = dev::pk_mul_f32(vec2_fp32{qv[0], qv[1]}, sc2);
            const vec2_fp32 qs1 = dev::pk_mul_f32(vec2_fp32{qv[2], qv[3]}, sc2);
            qv = vec4_fp32{qs0[0], qs0[1], qs1[0], qs1[1]};
        }
        q_out = qv; k_out = kv; b_out = b_dec;
    };
    if constexpr (kRowsPerSeg == 2) {
        unpack_norm_row(r0 + 0, q_raw0, k_raw0, b_raw0, qf0, kf0, bv0);
        unpack_norm_row(r0 + 1, q_raw1, k_raw1, b_raw1, qf1, kf1, bv1);
    } else {
#pragma unroll 1
        for (int ir = 0; ir < 4; ++ir) {
            const vec4_bf16 qr = (ir == 0) ? q_raw0 : ((ir == 1) ? q_raw1 : ((ir == 2) ? q_raw2 : q_raw3));
            const vec4_bf16 kr = (ir == 0) ? k_raw0 : ((ir == 1) ? k_raw1 : ((ir == 2) ? k_raw2 : k_raw3));
            const std::uint32_t br = (ir == 0) ? b_raw0 : ((ir == 1) ? b_raw1 : ((ir == 2) ? b_raw2 : b_raw3));
            vec4_fp32 qv{}, kv{};
            float bv = 0.0F;
            unpack_norm_row(r0 + ir, qr, kr, br, qv, kv, bv);
            if (ir == 0)      { qf0 = qv; kf0 = kv; bv0 = bv; }
            else if (ir == 1) { qf1 = qv; kf1 = kv; bv1 = bv; }
            else if (ir == 2) { qf2 = qv; kf2 = kv; bv2 = bv; }
            else              { qf3 = qv; kf3 = kv; bv3 = bv; }
        }
    }

    // 4. Finish parallel DPP segment prefix sum (or publish g_last for !fuse_raw + kExportKdec)
    vec4_fp32 g_last_v4{0.0F, 0.0F, 0.0F, 0.0F};
    if (fuse_raw) {
        prim::wait_lgkmcnt<0, true>();  // seg_sum live in work8k!
        if constexpr (kWaves == 8) {
            const int s_idx = t0 & 15;
            const int c_idx = t0 >> 4;
            const int slot = s_idx * 32 + (c_idx ^ (s_idx & 7));
            vec4_fp32 inc = seg_lds[slot];
            vec4_fp32 excl{};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float x = inc[i];
#if defined(__HIP_DEVICE_COMPILE__)
                x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x111, 15, 15, true));
                x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x112, 15, 15, true));
                x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x114, 15, 15, true));
                x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x118, 15, 15, true));
                excl[i] = __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x111, 15, 15, true));
#else
                excl[i] = 0.0F;
#endif
                inc[i] = x;
            }
            seg_lds[slot] = excl;
            if (s_idx == 15) {
                if constexpr (kExportKdec) {
                    __builtin_memcpy(&lds.f0.g_last[c_idx * 4], &inc, 16u);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lds.exp2_glast[exp2_glast_lds_idx(c_idx * 4 + i)] = dev::hw_exp2_f32(inc[i]);
                }
            }
        } else {
            const int s_idx = t0 & 7;
            const int c_idx = t0 >> 3;
            const int slot = s_idx * 32 + (c_idx ^ s_idx);
            vec4_fp32 inc = seg_lds[slot];
            vec4_fp32 excl{};
            const std::uint32_t m1 = dev::mask_gt_i32(s_idx, 0);
            const std::uint32_t m2 = dev::mask_gt_i32(s_idx, 1);
            const std::uint32_t m4 = dev::mask_gt_i32(s_idx, 3);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float x = inc[i];
#if defined(__HIP_DEVICE_COMPILE__)
                x += dev::f32_mask(m1, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x111, 15, 15, true)));
                x += dev::f32_mask(m2, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x112, 15, 15, true)));
                x += dev::f32_mask(m4, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x114, 15, 15, true)));
                excl[i] = dev::f32_mask(m1, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x111, 15, 15, true)));
#else
                excl[i] = 0.0F;
#endif
                inc[i] = x;
            }
            seg_lds[slot] = excl;
            if (s_idx == 7) {
                if constexpr (kExportKdec) {
                    __builtin_memcpy(&lds.f0.g_last[c_idx * 4], &inc, 16u);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    lds.exp2_glast[exp2_glast_lds_idx(c_idx * 4 + i)] = dev::hw_exp2_f32(inc[i]);
                }
            }
        }
        prim::wait_lgkmcnt<0, true>();  // excl & g_last/exp2_glast live!

        const vec4_fp32 pref = seg_lds[seg * 32 + (col4 ^ (seg & 7))];
        if constexpr (kExportKdec) {
            __builtin_memcpy(&g_last_v4, &lds.f0.g_last[col4 * 4], 16u);
        }
        // Drain pref read from work8k before any wave overwrites work8k with Q_g!
        prim::wait_lgkmcnt<0, true>();
        auto add_pref = [&](vec4_fp32& gv) {
            const vec2_fp32 p0 = dev::pk_add_f32(vec2_fp32{gv[0], gv[1]}, vec2_fp32{pref[0], pref[1]});
            const vec2_fp32 p1 = dev::pk_add_f32(vec2_fp32{gv[2], gv[3]}, vec2_fp32{pref[2], pref[3]});
            gv = vec4_fp32{p0[0], p0[1], p1[0], p1[1]};
        };
        add_pref(g_val0);
        add_pref(g_val1);
        if constexpr (kRowsPerSeg == 4) {
            add_pref(g_val2);
            add_pref(g_val3);
        }
    } else if constexpr (kExportKdec) {
        if (r0 + 0 == valid_rows - 1) {
            __builtin_memcpy(&lds.f0.g_last[col4 * 4], &g_val0, 16u);
#pragma unroll
            for (int i = 0; i < 4; ++i) lds.exp2_glast[exp2_glast_lds_idx(col4 * 4 + i)] = dev::hw_exp2_f32(g_val0[i]);
        }
        if (r0 + 1 == valid_rows - 1) {
            __builtin_memcpy(&lds.f0.g_last[col4 * 4], &g_val1, 16u);
#pragma unroll
            for (int i = 0; i < 4; ++i) lds.exp2_glast[exp2_glast_lds_idx(col4 * 4 + i)] = dev::hw_exp2_f32(g_val1[i]);
        }
        prim::wait_lgkmcnt<0, true>();
        __builtin_memcpy(&g_last_v4, &lds.f0.g_last[col4 * 4], 16u);
    }

    // 5. Compute Q_g, K_neg, K_b (+ K_dec if kExportKdec) + cold-check & write LDS
    std::uint32_t lane_cold = 0u;
    vec4_bf16 kb_s0{0u, 0u, 0u, 0u}, kb_s1{0u, 0u, 0u, 0u}, kb_s2{0u, 0u, 0u, 0u}, kb_s3{0u, 0u, 0u, 0u};
    vec4_bf16 kd_s0{0u, 0u, 0u, 0u}, kd_s1{0u, 0u, 0u, 0u};
    auto emit_step5_row = [&](int row, const vec4_fp32& qv, const vec4_fp32& kv_v,
                              const vec4_fp32& gv_v, float b_r,
                              vec4_bf16& kb_res, vec4_bf16& kd_res) {
        vec4_bf16 qg_b{0u, 0u, 0u, 0u}, kn_b{0u, 0u, 0u, 0u}, kb_b{0u, 0u, 0u, 0u}, kd_b{0u, 0u, 0u, 0u};
        if (row < valid_rows) {
            float max_abs_g = 0.0F, max_abs_kn = 0.0F, nan_acc = 0.0F;
            vec4_fp32 qg_f{}, kn_f{}, kb_f{}, kd_f{};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float gv = gv_v[i];
                const float e_pos = dev::hw_exp2_f32(gv);
                const float e_neg = dev::hw_exp2_f32(-gv);
                if (!fuse_raw && !kExportKdec && row == valid_rows - 1) {
                    lds.exp2_glast[exp2_glast_lds_idx(col4 * 4 + i)] = e_pos;
                }
                const float kv = kv_v[i];
                const float knv = kv * e_neg;
                max_abs_g = fmaxf(max_abs_g, fabsf(gv));
                max_abs_kn = fmaxf(max_abs_kn, fabsf(knv));
                nan_acc += gv + knv;
                qg_f[i] = qv[i] * e_pos;
                kn_f[i] = knv;
                kb_f[i] = (b_r * kv) * e_pos;
                if constexpr (kExportKdec) {
                    kd_f[i] = kv * dev::hw_exp2_f32(g_last_v4[i] - gv);
                }
            }
            if (!(max_abs_g <= kFastPathGMax) || !(max_abs_kn < kFastPathKnegMax) || !(nan_acc == nan_acc)) {
                lane_cold = 1u;
            }
            qg_b = dev::pack_f32x4_bf16_rne(qg_f);
            kn_b = dev::pack_f32x4_bf16_rne(kn_f);
            kb_b = dev::pack_f32x4_bf16_rne(kb_f);
            if constexpr (kExportKdec) {
                kd_b = dev::pack_f32x4_bf16_rne(kd_f);
            }
        }
        kb_res = kb_b;
        kd_res = kd_b;
        __builtin_memcpy(&lds.main.mat.kneg[row >> 4][swiz128_blk4(row & 15, col4) * 4u], &kn_b, 8u);
        __builtin_memcpy(&lds.main.mat.work8k[row >> 4][swiz128_b64_elem_blk4(row & 15, col4)], &qg_b, 8u);
    };
    if constexpr (kRowsPerSeg == 2) {
        emit_step5_row(r0 + 0, qf0, kf0, g_val0, bv0, kb_s0, kd_s0);
        emit_step5_row(r0 + 1, qf1, kf1, g_val1, bv1, kb_s1, kd_s1);
    } else {
#pragma unroll 1
        for (int ir = 0; ir < 4; ++ir) {
            const vec4_fp32 qv = (ir == 0) ? qf0 : ((ir == 1) ? qf1 : ((ir == 2) ? qf2 : qf3));
            const vec4_fp32 kv_v = (ir == 0) ? kf0 : ((ir == 1) ? kf1 : ((ir == 2) ? kf2 : kf3));
            const vec4_fp32 gv_v = (ir == 0) ? g_val0 : ((ir == 1) ? g_val1 : ((ir == 2) ? g_val2 : g_val3));
            const float b_r = (ir == 0) ? bv0 : ((ir == 1) ? bv1 : ((ir == 2) ? bv2 : bv3));
            vec4_bf16 kb_b{}, kd_b{};
            emit_step5_row(r0 + ir, qv, kv_v, gv_v, b_r, kb_b, kd_b);
            if (ir == 0)      kb_s0 = kb_b;
            else if (ir == 1) kb_s1 = kb_b;
            else if (ir == 2) kb_s2 = kb_b;
            else              kb_s3 = kb_b;
        }
    }
    kb_out[0] = kb_s0;
    kb_out[1] = kb_s1;
    if constexpr (kExportKdec) {
        kd_out[0] = kd_s0;
        kd_out[1] = kd_s1;
    }
    if constexpr (kRowsPerSeg == 4) {
        kb_out[2] = kb_s2;
        kb_out[3] = kb_s3;
    }
    if (lane_cold != 0u) lds.cold_flag = 1u;
    prim::wait_lgkmcnt<0, true>();
}

// ============================================================================
// Compact Exact 24-bit FP32 Cold Rescue (~140 insns, 0 MMAC duplication, 0 VGPR bloat!).
// Leaves lds.f0.aqk, lds.f1.fast.akk, lds.main.mat.kneg (K_decay),
// lds.main.mat.work8k (Q_g, scaled by eff_scale when kScaleQg), and kb_out ready!
// ============================================================================
template <int kWaves, bool kFastSimple = false, bool kScaleQg = false>
__device__ __forceinline__ void cold_rescue_prepare_chunk(
    KdaFwdLds& lds,
    std::int64_t tok0,
    int valid_rows,
    vec4_uint& kb_fast0,
    vec4_uint& kb_fast1,
    vec4_bf16 (&kb_vec4)[(kWaves == 8) ? 2 : 4],
    int tid,
    int wave,
    int lane,
    int r,
    int g) {
#pragma clang fp contract(off)
    constexpr int kIters = (kWaves == 8) ? 1 : 2;
    constexpr int kRowsPerSeg = (kWaves == 8) ? 2 : 4;
    const std::uint32_t uflags = kFastSimple ? 0u : lds_load_u32_uniform(lds.args.uflags);
    const bool use_l2norm = (!kFastSimple) && ((uflags & kFwdFlagUseQkL2Norm) != 0u);
    const bool fuse_raw = (!kFastSimple) && ((uflags & kFwdFlagFuseRawGate) != 0u);

    // 1. Populate lds.main.g_f32[32][128]
    prim::s_barrier();
    if (!kFastSimple && fuse_raw) {
        if constexpr (!kFastSimple) {
            compute_fused_raw_g_cumsum_to_lds_cold<kWaves>(lds, tok0, valid_rows, tid);
        }
    } else {
        const auto* g_base = static_cast<const float*>(lds_load_ptr_uniform(lds.args.g_in_ptr));
        const std::uint32_t hv_u = static_cast<std::uint32_t>(lds_load_i32_uniform(lds.hv_id));
        const std::uint32_t nvh_u = static_cast<std::uint32_t>(lds_load_i32_uniform(lds.args.num_value_heads));
        const int r_in_4 = lane >> 4;
        const int blk8 = lane & 15;
#pragma unroll 1
        for (int it = 0; it < kIters; ++it) {
            const int row = wave * (4 * kIters) + it * 4 + r_in_4;
            float gf[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
            if (row < valid_rows) {
                const std::int64_t goff = static_cast<std::int64_t>(
                    (static_cast<std::size_t>(tok0 + row) * static_cast<std::size_t>(nvh_u) +
                     static_cast<std::size_t>(hv_u)) * 128u +
                    static_cast<std::size_t>(blk8 * 8));
                load_f32x8_global(g_base, goff, gf);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                lds.main.g_f32[row][blk8 * 8 + i] = gf[i];
                if (row == valid_rows - 1) {
                    lds.exp2_glast[exp2_glast_lds_idx(blk8 * 8 + i)] = dev::hw_exp2_f32(gf[i]);
                }
            }
        }
        prim::wait_lgkmcnt<0, true>();
    }

    // 2. Precompute per-row Q/K inverse L2Norms into lds.f1.cold.rq/rk (32 threads in wave 0)
    if (wave == 0 && lane < 32) {
        float rq = 1.0F;
        float rk = 1.0F;
        if constexpr (!kFastSimple) {
            if (use_l2norm && lane < valid_rows) {
                const auto* q_base = static_cast<const std::uint16_t*>(lds_load_ptr_uniform(lds.args.q_ptr));
                const auto* k_base = static_cast<const std::uint16_t*>(lds_load_ptr_uniform(lds.args.k_ptr));
                const std::uint32_t hq_u = static_cast<std::uint32_t>(lds_load_i32_uniform(lds.hq_id));
                const std::uint32_t nqh_u = static_cast<std::uint32_t>(lds_load_i32_uniform(lds.args.num_query_heads));
                const float eps = lds_load_f32_uniform(lds.args.l2norm_eps);
                const std::size_t roff =
                    (static_cast<std::size_t>(tok0 + lane) * static_cast<std::size_t>(nqh_u) +
                     static_cast<std::size_t>(hq_u)) * 128u;
                float sq = 0.0F, sk = 0.0F;
#pragma unroll 1
                for (int d = 0; d < 128; ++d) {
                    const float qv = prim::bf16_to_f32(dev::as_global_const<std::uint16_t>(q_base)[roff + d]);
                    const float kv = prim::bf16_to_f32(dev::as_global_const<std::uint16_t>(k_base)[roff + d]);
                    sq = fmaf(qv, qv, sq);
                    sk = fmaf(kv, kv, sk);
                }
                rq = dev::kda_rsqrt_exact(sq + eps);
                rk = dev::kda_rsqrt_exact(sk + eps);
            }
        }
        lds.f1.cold.rq[lane] = rq;
        lds.f1.cold.rk[lane] = rk;
    }
    if (no_licm_s32(wave) < 3) {
        const vec4_bf16 z{0u, 0u, 0u, 0u};
        __builtin_memcpy(&lds.f0.aqk[wave][fz_blk4(r, g) * 4u], &z, 8u);
    }
    prim::wait_lgkmcnt<0, true>();

    // 3. Wave 0 (lanes j=0..31): exact row-by-row FP32 split-half Aqk & forward-sub (I + L)^{-1}
    if (wave == 0) {
        const auto* q_base = static_cast<const std::uint16_t*>(lds_load_ptr_uniform(lds.args.q_ptr));
        const auto* k_base = static_cast<const std::uint16_t*>(lds_load_ptr_uniform(lds.args.k_ptr));
        const std::uint32_t hq_u = static_cast<std::uint32_t>(lds_load_i32_uniform(lds.hq_id));
        const std::uint32_t nqh_u = static_cast<std::uint32_t>(lds_load_i32_uniform(lds.args.num_query_heads));
        const float eff_scale = lds_load_f32_uniform(lds.args.eff_scale);
        const std::size_t qk_row_stride = static_cast<std::size_t>(nqh_u) << 7;
        const std::size_t qk_tok0 =
            (static_cast<std::size_t>(tok0) * static_cast<std::size_t>(nqh_u) +
             static_cast<std::size_t>(hq_u)) << 7;
        const int j = lane;
        const bool j_active = (j < 32);
        const std::size_t kj_off = qk_tok0 + static_cast<std::size_t>(j) * qk_row_stride;
#pragma unroll 1
        for (int i = 0; i < valid_rows; ++i) {
            float l_ij = 0.0F;
            float aqk_ij = 0.0F;
            if (j_active && j <= i) {
                const std::size_t qi_off = qk_tok0 + static_cast<std::size_t>(i) * qk_row_stride;
                const float rq_i = lds.f1.cold.rq[i];
                const float rk_i = lds.f1.cold.rk[i];
                const float rk_j = lds.f1.cold.rk[j];
                float acc_qk = 0.0F;
                float acc_kk = 0.0F;
#pragma unroll 1
                for (int d = 0; d < 128; ++d) {
                    const float qid = prim::bf16_to_f32(dev::as_global_const<std::uint16_t>(q_base)[qi_off + d]) * rq_i;
                    const float kid = prim::bf16_to_f32(dev::as_global_const<std::uint16_t>(k_base)[qi_off + d]) * rk_i;
                    const float kjd = prim::bf16_to_f32(dev::as_global_const<std::uint16_t>(k_base)[kj_off + d]) * rk_j;
                    const float eh = dev::hw_exp2_f32(0.5F * (lds.main.g_f32[i][d] - lds.main.g_f32[j][d]));
                    const float kjd_e = kjd * eh;
                    acc_qk = fmaf(qid * eh, kjd_e, acc_qk);
                    if (j < i) acc_kk = fmaf(kid * eh, kjd_e, acc_kk);
                }
                aqk_ij = acc_qk * eff_scale;
                if (j < i) l_ij = lds.beta[i] * acc_kk;
            }
            if (j_active) {
                lds.f1.cold.l_row[j] = l_ij;
                if (j <= i) {
                    const int blk = (i < 16) ? 0 : ((j < 16) ? 1 : 2);
                    const int r_loc = i & 15;
                    const int c_loc = j & 15;
                    lds.f0.aqk[blk][fz_blk4(r_loc, c_loc >> 2) * 4u + (c_loc & 3)] =
                        prim::f32_to_bf16_fast(aqk_ij);
                }
            }
            prim::wait_lgkmcnt<0>();
            if (j_active && j <= i) {
                float a_ij = (j == i) ? 1.0F : 0.0F;
                if (j < i) {
                    float sum = 0.0F;
#pragma unroll 1
                    for (int m = j; m < i; ++m) {
                        sum = fmaf(lds.f1.cold.l_row[m], lds.f1.cold.a_tri[(m * (m + 1)) / 2 + j], sum);
                    }
                    a_ij = -sum;
                }
                lds.f1.cold.a_tri[(i * (i + 1)) / 2 + j] = a_ij;
            }
            prim::wait_lgkmcnt<0>();
        }
    }
    prim::wait_lgkmcnt<0, true>();

    // 4. Snapshot FP32 a_tri -> BF16 lds.f1.fast.akk[0..2] (disjoint from lds.f1.cold.rq/rk!)
    vec4_bf16 akk_b{0u, 0u, 0u, 0u};
    const int w4 = no_licm_s32(wave);
    if (w4 < 3) {
        const int rb = (w4 == 0) ? 0 : 16;
        const int cb = (w4 == 2) ? 16 : 0;
        const int row_g = rb + r;
        if (row_g < valid_rows) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col_g = cb + g * 4 + j;
                const float av = (col_g <= row_g)
                    ? lds.f1.cold.a_tri[(row_g * (row_g + 1)) / 2 + col_g]
                    : 0.0F;
                akk_b[j] = prim::f32_to_bf16_fast(av);
            }
        }
    }
    prim::s_barrier();
    if (w4 < 3) {
        __builtin_memcpy(&lds.f1.fast.akk[w4][fz_blk4(r, g) * 4u], &akk_b, 8u);
    }

    // 5. Build Q_g, K_b, K_decay (matching either kFastSimple (blk8, row) or vec4 (col4, seg))
    const auto* q_base5 = static_cast<const std::uint16_t*>(lds_load_ptr_uniform(lds.args.q_ptr));
    const auto* k_base5 = static_cast<const std::uint16_t*>(lds_load_ptr_uniform(lds.args.k_ptr));
    const std::uint32_t hq_u5 = static_cast<std::uint32_t>(lds_load_i32_uniform(lds.hq_id));
    const std::uint32_t nqh_u5 = static_cast<std::uint32_t>(lds_load_i32_uniform(lds.args.num_query_heads));
    const float q_scale = kScaleQg ? lds_load_f32_uniform(lds.args.eff_scale) : 1.0F;

    if constexpr (kFastSimple) {
        const int r_in_4 = lane >> 4;
        const int blk8 = lane & 15;
        vec4_uint qg_0{0u, 0u, 0u, 0u}, qg_1{0u, 0u, 0u, 0u};
        vec4_uint kd_0{0u, 0u, 0u, 0u}, kd_1{0u, 0u, 0u, 0u};
        kb_fast0 = vec4_uint{0u, 0u, 0u, 0u};
        kb_fast1 = vec4_uint{0u, 0u, 0u, 0u};
#pragma unroll 1
        for (int it = 0; it < kIters; ++it) {
            const int row = wave * (4 * kIters) + it * 4 + r_in_4;
            vec4_uint qg_v{0u, 0u, 0u, 0u}, kd_v{0u, 0u, 0u, 0u}, kb_v{0u, 0u, 0u, 0u};
            if (row < valid_rows) {
                const std::int64_t qk_off = static_cast<std::int64_t>(
                    (static_cast<std::size_t>(tok0 + row) * static_cast<std::size_t>(nqh_u5) +
                     static_cast<std::size_t>(hq_u5)) * 128u + static_cast<std::size_t>(blk8 * 8));
                float qf[8], kf[8];
                unpack_bf16x8_f32(load_bf16x8_global(q_base5, qk_off), qf);
                unpack_bf16x8_f32(load_bf16x8_global(k_base5, qk_off), kf);
                const float rq_r = lds.f1.cold.rq[row] * q_scale;
                const float rk_r = lds.f1.cold.rk[row];
                const float b_row = lds.beta[row];
                float qg_f[8], kb_f[8], kd_f[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d_idx = blk8 * 8 + i;
                    const float g_val = lds.main.g_f32[row][d_idx];
                    const float g_last = lds.main.g_f32[valid_rows - 1][d_idx];
                    const float e_pos = dev::hw_exp2_f32(g_val);
                    const float e_dec = dev::hw_exp2_f32(g_last - g_val);
                    const float kv = kf[i] * rk_r;
                    qg_f[i] = (qf[i] * rq_r) * e_pos;
                    kb_f[i] = (b_row * kv) * e_pos;
                    kd_f[i] = kv * e_dec;
                }
                qg_v = pack_f32x8_bf16_fast(qg_f);
                kb_v = pack_f32x8_bf16_fast(kb_f);
                kd_v = pack_f32x8_bf16_fast(kd_f);
            }
            if constexpr (kIters == 1) {
                qg_0 = qg_v; kd_0 = kd_v; kb_fast0 = kb_v;
            } else {
                if (it == 0) { qg_0 = qg_v; kd_0 = kd_v; kb_fast0 = kb_v; }
                else         { qg_1 = qg_v; kd_1 = kd_v; kb_fast1 = kb_v; }
            }
        }
        prim::s_barrier();
        const int row0 = wave * (4 * kIters) + r_in_4;
        __builtin_memcpy(&lds.main.mat.kneg[row0 >> 4][swiz128_elem_blk8(row0 & 15, blk8)], &kd_0, 16u);
        write_b128_swiz128_b64(lds.main.mat.work8k[row0 >> 4], row0 & 15, blk8, qg_0);
        if constexpr (kIters == 2) {
            const int row1 = row0 + 4;
            __builtin_memcpy(&lds.main.mat.kneg[row1 >> 4][swiz128_elem_blk8(row1 & 15, blk8)], &kd_1, 16u);
            write_b128_swiz128_b64(lds.main.mat.work8k[row1 >> 4], row1 & 15, blk8, qg_1);
        }
    } else {
        const int col4 = tid & 31;
        const int seg = tid >> 5;
        const int r0 = seg * kRowsPerSeg;
        vec4_bf16 qg0{0u, 0u, 0u, 0u}, qg1{0u, 0u, 0u, 0u}, qg2{0u, 0u, 0u, 0u}, qg3{0u, 0u, 0u, 0u};
        vec4_bf16 kd0{0u, 0u, 0u, 0u}, kd1{0u, 0u, 0u, 0u}, kd2{0u, 0u, 0u, 0u}, kd3{0u, 0u, 0u, 0u};
        vec4_bf16 kb0_s{0u, 0u, 0u, 0u}, kb1_s{0u, 0u, 0u, 0u}, kb2_s{0u, 0u, 0u, 0u}, kb3_s{0u, 0u, 0u, 0u};
#pragma unroll 1
        for (int ir = 0; ir < kRowsPerSeg; ++ir) {
            const int row = r0 + ir;
            vec4_bf16 qg_b{0u, 0u, 0u, 0u}, kb_b{0u, 0u, 0u, 0u}, kd_b{0u, 0u, 0u, 0u};
            if (row < valid_rows) {
                const std::size_t qk_off =
                    (static_cast<std::size_t>(tok0 + row) * static_cast<std::size_t>(nqh_u5) +
                     static_cast<std::size_t>(hq_u5)) * 128u + static_cast<std::size_t>(col4 * 4);
                const vec4_fp32 qf = unpack_bf16x4_f32(*dev::as_global_const<vec4_bf16>(q_base5 + qk_off));
                const vec4_fp32 kf = unpack_bf16x4_f32(*dev::as_global_const<vec4_bf16>(k_base5 + qk_off));
                const float rq_r = lds.f1.cold.rq[row] * q_scale;
                const float rk_r = lds.f1.cold.rk[row];
                const float b_row = lds.beta[row];
                vec4_fp32 qg_f{}, kb_f{}, kd_f{};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int d_idx = col4 * 4 + i;
                    const float g_val = lds.main.g_f32[row][d_idx];
                    const float g_last = lds.main.g_f32[valid_rows - 1][d_idx];
                    const float e_pos = dev::hw_exp2_f32(g_val);
                    const float e_dec = dev::hw_exp2_f32(g_last - g_val);
                    const float kv = kf[i] * rk_r;
                    qg_f[i] = (qf[i] * rq_r) * e_pos;
                    kb_f[i] = (b_row * kv) * e_pos;
                    kd_f[i] = kv * e_dec;
                }
                qg_b = dev::pack_f32x4_bf16_rne(qg_f);
                kb_b = dev::pack_f32x4_bf16_rne(kb_f);
                kd_b = dev::pack_f32x4_bf16_rne(kd_f);
            }
            if (ir == 0) { qg0 = qg_b; kb0_s = kb_b; kd0 = kd_b; }
            else if (ir == 1) { qg1 = qg_b; kb1_s = kb_b; kd1 = kd_b; }
            else if constexpr (kRowsPerSeg == 4) {
                if (ir == 2) { qg2 = qg_b; kb2_s = kb_b; kd2 = kd_b; }
                else         { qg3 = qg_b; kb3_s = kb_b; kd3 = kd_b; }
            }
        }
        kb_vec4[0] = kb0_s;
        kb_vec4[1] = kb1_s;
        if constexpr (kRowsPerSeg == 4) {
            kb_vec4[2] = kb2_s;
            kb_vec4[3] = kb3_s;
        }
        prim::s_barrier();
        __builtin_memcpy(&lds.main.mat.kneg[(r0 + 0) >> 4][swiz128_blk4((r0 + 0) & 15, col4) * 4u], &kd0, 8u);
        __builtin_memcpy(&lds.main.mat.work8k[(r0 + 0) >> 4][swiz128_b64_elem_blk4((r0 + 0) & 15, col4)], &qg0, 8u);
        __builtin_memcpy(&lds.main.mat.kneg[(r0 + 1) >> 4][swiz128_blk4((r0 + 1) & 15, col4) * 4u], &kd1, 8u);
        __builtin_memcpy(&lds.main.mat.work8k[(r0 + 1) >> 4][swiz128_b64_elem_blk4((r0 + 1) & 15, col4)], &qg1, 8u);
        if constexpr (kRowsPerSeg == 4) {
            __builtin_memcpy(&lds.main.mat.kneg[(r0 + 2) >> 4][swiz128_blk4((r0 + 2) & 15, col4) * 4u], &kd2, 8u);
            __builtin_memcpy(&lds.main.mat.work8k[(r0 + 2) >> 4][swiz128_b64_elem_blk4((r0 + 2) & 15, col4)], &qg2, 8u);
            __builtin_memcpy(&lds.main.mat.kneg[(r0 + 3) >> 4][swiz128_blk4((r0 + 3) & 15, col4) * 4u], &kd3, 8u);
            __builtin_memcpy(&lds.main.mat.work8k[(r0 + 3) >> 4][swiz128_b64_elem_blk4((r0 + 3) & 15, col4)], &qg3, 8u);
        }
    }
    prim::wait_lgkmcnt<0, true>();
}

// Single-copy fast-path L = K_b @ K_neg^T & exact FP32 Akk = (I + L)^{-1}.
__device__ __forceinline__ void fast_compute_akk_to_lds(
    KdaFwdLds& lds,
    int valid_rows,
    int tid_in) {
#pragma clang fp contract(off)
    const int tid_l = no_licm_i32(tid_in);
    const int wave = no_licm_s32(prim::readfirstlane(tid_l >> 6));
    const int lane = tid_l & 63;
    const int r = lane & 15;
    const int g = lane >> 4;
    vec4_fp32 l_acc{0.0F, 0.0F, 0.0F, 0.0F};
    if (wave < 3) {
        const int kb_blk = (wave == 0) ? 0 : 1;
        const int kn_blk = (wave == 2) ? 1 : 0;
        const std::uint16_t* kb_tile = lds.main.mat.work8k[kb_blk];
        const std::uint16_t* kn_tile = lds.main.mat.kneg[kn_blk];
        vec4_fp32 l_acc1{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_bf16 kba0{}, knb0{}, kba1{}, knb1{};
        __builtin_memcpy(&kba0, &kb_tile[swiz128_blk4(r, 0 * 4 + g) * 4u], 8u);
        __builtin_memcpy(&knb0, &kn_tile[swiz128_blk4(r, 0 * 4 + g) * 4u], 8u);
        __builtin_memcpy(&kba1, &kb_tile[swiz128_blk4(r, 1 * 4 + g) * 4u], 8u);
        __builtin_memcpy(&knb1, &kn_tile[swiz128_blk4(r, 1 * 4 + g) * 4u], 8u);
#pragma unroll
        for (int kt = 0; kt < 8; kt += 2) {
            vec4_bf16 kba0_n{}, knb0_n{}, kba1_n{}, knb1_n{};
            if (kt + 2 < 8) {
                __builtin_memcpy(&kba0_n, &kb_tile[swiz128_blk4(r, (kt + 2) * 4 + g) * 4u], 8u);
                __builtin_memcpy(&knb0_n, &kn_tile[swiz128_blk4(r, (kt + 2) * 4 + g) * 4u], 8u);
                __builtin_memcpy(&kba1_n, &kb_tile[swiz128_blk4(r, (kt + 3) * 4 + g) * 4u], 8u);
                __builtin_memcpy(&knb1_n, &kn_tile[swiz128_blk4(r, (kt + 3) * 4 + g) * 4u], 8u);
            }
            l_acc  = dev::mmac_bf16(kba0, knb0, l_acc);
            l_acc1 = dev::mmac_bf16(kba1, knb1, l_acc1);
            kba0 = kba0_n; knb0 = knb0_n;
            kba1 = kba1_n; knb1 = knb1_n;
        }
        l_acc = vec4_fp32{l_acc[0] + l_acc1[0], l_acc[1] + l_acc1[1],
                          l_acc[2] + l_acc1[2], l_acc[3] + l_acc1[3]};
    }

    vec4_fp32 neg_l10_f{0.0F, 0.0F, 0.0F, 0.0F};
    if (wave == 0 || wave == 2) {
        const int ll = no_licm_i32(lane);
        const int rl = ll & 15;
        const int gl = ll >> 4;
        const int rb = (wave == 0) ? 0 : 16;
        const vec4_fp32 lc = dev::mmac_to_contig_f32x4(l_acc, rl, gl);
        const std::uint32_t m_row = dev::mask_gt_i32(valid_rows, rb + rl);
        vec4_fp32 nl{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            nl[j] = dev::f32_mask(m_row & dev::mask_gt_i32(rl, gl * 4 + j), -lc[j]);
        }
        std::uint16_t* inv_lds = (wave == 0) ? lds.f1.fast.inv_b[0] : lds.f1.fast.inv_b[1];
        const vec4_fp32 a_diag_f = mask_unit_lower_diag16_valid_f32(
            invert_16x16_diag_block_kda(nl, inv_lds, ll), rb, rl, gl, valid_rows);
        vec4_bf16 out_hi, out_lo;
        split_f32x4_bf16_rne(a_diag_f, out_hi, out_lo);
        const unsigned fz_off = fz_blk4(rl, gl) * 4u;
        std::uint16_t* lo_lds = (wave == 0) ? lds.f1.fast.akk[1] : lds.f1.fast.inv_b[1];
        __builtin_memcpy(&lds.f1.fast.akk[wave][fz_off], &out_hi, 8u);
        __builtin_memcpy(&lo_lds[fz_off], &out_lo, 8u);
    } else if (wave == 1) {
        const int ll = no_licm_i32(lane);
        const int rl = ll & 15;
        const int gl = ll >> 4;
        const vec4_fp32 lc1 = dev::mmac_to_contig_f32x4(l_acc, rl, gl);
        const std::uint32_t m_row = dev::mask_gt_i32(valid_rows, 16 + rl);
        neg_l10_f = vec4_fp32{
            dev::f32_mask(m_row, -lc1[0]), dev::f32_mask(m_row, -lc1[1]),
            dev::f32_mask(m_row, -lc1[2]), dev::f32_mask(m_row, -lc1[3])};
    }
    prim::wait_lgkmcnt<0, true>();  // Barrier #1: akk[0,2] (hi) & akk[1]/inv_b[1] (lo) live

    if (wave == 1) {
        const int ll = no_licm_i32(lane);
        const int rl = ll & 15;
        const int gl = ll >> 4;
        const unsigned fz_off = fz_blk4(rl, gl) * 4u;
        vec4_bf16 a00_hi{}, a00_lo{}, a11_hi{}, a11_lo{};
        __builtin_memcpy(&a00_hi, &lds.f1.fast.akk[0][fz_off], 8u);
        __builtin_memcpy(&a00_lo, &lds.f1.fast.akk[1][fz_off], 8u);
        __builtin_memcpy(&a11_hi, &lds.f1.fast.akk[2][fz_off], 8u);
        __builtin_memcpy(&a11_lo, &lds.f1.fast.inv_b[1][fz_off], 8u);
        vec4_fp32 a10_f = neg_l10_f;
#pragma unroll 1
        for (int step = 0; step < 2; ++step) {
            vec4_bf16 d_hi, d_lo;
            split_f32x4_bf16_rne(a10_f, d_hi, d_lo);
            const vec4_bf16 lhs_hi = (step == 0) ? a11_hi : d_hi;
            const vec4_bf16 lhs_lo = (step == 0) ? a11_lo : d_lo;
            const vec4_bf16 rhs_hi = (step == 0) ? d_hi : a00_hi;
            const vec4_bf16 rhs_lo = (step == 0) ? d_lo : a00_lo;
            a10_f = matmul_16x16_presplit_bf16_t512(
                lhs_hi, lhs_lo, rhs_hi, rhs_lo, lds.f1.fast.inv_b[0], rl, gl);
        }
        const std::uint32_t mv = dev::mask_gt_i32(valid_rows, 16 + rl);
        const vec4_bf16 raw10 = dev::pack_f32x4_bf16_rne(a10_f);
        const vec4_bf16 out10{
            static_cast<unsigned short>(mv & raw10[0]), static_cast<unsigned short>(mv & raw10[1]),
            static_cast<unsigned short>(mv & raw10[2]), static_cast<unsigned short>(mv & raw10[3])};
        __builtin_memcpy(&lds.f1.fast.akk[1][fz_off], &out10, 8u);
    }
    prim::wait_lgkmcnt<0, true>();  // Barrier #2: all akk[0..2] live
}

// ============================================================================
// PATH A — STAGE 1: Chunk-Parallel Fused Prep (L2Norm + RawGate + Aqk + Akk + W + U_T + K_dec)
//   grid = (Hv, total_chunks, 1) — head-fast L2 locality across [32, Hv*128] slabs!
//   block = 512 threads (8 waves), <= 21,504 B LDS -> 3 CTAs/CU = 24 waves/CU.
// ============================================================================
__global__ __launch_bounds__(512, 3)
void kda_fwd_stage1_prep_kernel(KdaFwdKernelArgs args_in) {
#pragma clang fp contract(off)
    __shared__ KdaFwdLds lds;

    const int tid = static_cast<int>(threadIdx.x);
    stage_args_to_lds(lds, args_in, tid);
    prim::wait_lgkmcnt<0, true>();

    const int wave = prim::readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;

    if (wave == 0 && lane == 0) {
        const int hv = static_cast<int>(blockIdx.x);
        const int gchunk = static_cast<int>(blockIdx.y);
        const int c_per_seq = lds.args.per_seq_chunks;
        const int seq = gchunk / c_per_seq;
        const int lc = gchunk - seq * c_per_seq;
        const std::int64_t pt = static_cast<std::int64_t>(lds.args.per_seq_tokens);
        const std::int64_t tok0 = static_cast<std::int64_t>(seq) * pt + static_cast<std::int64_t>(lc) * 32LL;
        const std::int64_t rem = (static_cast<std::int64_t>(seq + 1) * pt) - tok0;
        const int vr = (rem < 32LL) ? static_cast<int>(rem) : 32;

        lds.seq_tok_beg = tok0;
        lds.seq_id = seq;
        lds.hv_id = hv;
        lds.hq_id = hv / lds.args.gva;
        lds.v_split_id = lc;
        lds.num_chunks = vr;
        const std::uint32_t uf = lds.args.uflags;
        if ((uf & (kFwdFlagFuseRawGate | kFwdFlagFuseProjAlog)) ==
            (kFwdFlagFuseRawGate | kFwdFlagFuseProjAlog)) {
            lds.neg_exp_alog = -dev::hw_expf(fminf(dev::as_global_const<float>(lds.args.a_log_ptr)[hv], 88.0F));
        } else {
            lds.neg_exp_alog = 0.0F;
        }
        lds.cold_flag = 0u;
    }
    prim::wait_lgkmcnt<0, true>();

    const int valid_rows = lds_load_i32_uniform(lds.num_chunks);
    if (valid_rows <= 0) return;

    const std::int64_t tok0 = lds_load_i64_uniform(lds.seq_tok_beg);
    const int seq = lds_load_i32_uniform(lds.seq_id);
    const int hv = lds_load_i32_uniform(lds.hv_id);
    const int hq = lds_load_i32_uniform(lds.hq_id);
    const int lc = lds_load_i32_uniform(lds.v_split_id);
    const int nqh = lds_load_i32_uniform(lds.args.num_query_heads);
    const int nvh = lds_load_i32_uniform(lds.args.num_value_heads);
    const int c_per_seq = lds_load_i32_uniform(lds.args.per_seq_chunks);

    const std::int64_t qk_chk_off =
        (tok0 * static_cast<std::int64_t>(nqh) + static_cast<std::int64_t>(hq)) * 128LL;
    const std::int64_t vg_chk_off =
        (tok0 * static_cast<std::int64_t>(nvh) + static_cast<std::int64_t>(hv)) * 128LL;

    // Head-major chunk-inner record address -> Stage 2 streams with constant +34,816 B stride!
    const std::size_t rec_idx =
        (static_cast<std::size_t>(seq) * static_cast<std::size_t>(nvh) + static_cast<std::size_t>(hv)) *
        static_cast<std::size_t>(c_per_seq) + static_cast<std::size_t>(lc);
    std::uint8_t* rec_base =
        static_cast<std::uint8_t*>(lds_load_ptr_uniform(lds.args.stage1_ws_ptr)) +
        rec_idx * kStage1RecBytes;

    // Step 0: Vectorized fused L2Norm + RawGate DPP cumsum + Q_g (scaled), K_neg, K_b, K_dec
    vec4_bf16 kb_r[2];
    vec4_bf16 kd_r[2];
    prepare_step0_vec4<8, true, true>(
        lds, tok0, qk_chk_off, vg_chk_off, valid_rows, tid, kb_r, kd_r);

    const int is_cold = no_licm_s32(prim::readfirstlane(static_cast<int>(lds.cold_flag)));
    if (__builtin_expect(is_cold != 0, 0)) {
        vec4_uint unused0{0u, 0u, 0u, 0u}, unused1{0u, 0u, 0u, 0u};
        cold_rescue_prepare_chunk<8, false, true>(
            lds, tok0, valid_rows, unused0, unused1, kb_r, tid, wave, lane, r, g);
    }

    // Step 1a: Export rec.qg (all 8 waves) AND compute/export rec.aqk (waves 0..2) in parallel!
    {
        const int l1 = no_licm_i32(lane);
        const int r1 = l1 & 15;
        const int g1 = l1 >> 4;
        vec4_bf16 q_lo_c{}, q_hi_c{};
        __builtin_memcpy(&q_lo_c, &lds.main.mat.work8k[0][swiz128_b64_elem_blk4(r1, wave * 4 + g1)], 8u);
        __builtin_memcpy(&q_hi_c, &lds.main.mat.work8k[1][swiz128_b64_elem_blk4(r1, wave * 4 + g1)], 8u);
        vec4_bf16 q_lo_j, q_hi_j;
        contig_to_jump_2x_bf16x4(q_lo_c, q_hi_c, r1, g1, q_lo_j, q_hi_j);
        const vec4_uint qg_pack = pack_2x_bf16x4_to_u32x4(q_lo_j, q_hi_j);
        const std::size_t qg_off =
            kStage1RecOffQg + (static_cast<std::size_t>(wave) * 64u + static_cast<std::size_t>(l1)) * 16u;
        *dev::as_global_mut<vec4_uint>(rec_base + qg_off) = qg_pack;

        if (no_licm_s32(wave) < 3) {
            vec4_bf16 aqk_out{};
            if (__builtin_expect(is_cold == 0, 1)) {
                const int q_blk = (wave == 0) ? 0 : 1;
                const int kn_blk = (wave == 2) ? 1 : 0;
                const std::uint16_t* q_tile = lds.main.mat.work8k[q_blk];
                const std::uint16_t* kn_tile = lds.main.mat.kneg[kn_blk];
                vec4_fp32 acc0{0.0F, 0.0F, 0.0F, 0.0F};
                vec4_fp32 acc1{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int kt = 0; kt < 8; kt += 2) {
                    vec4_bf16 qa0{}, kn0{}, qa1{}, kn1{};
                    __builtin_memcpy(&qa0, &q_tile[swiz128_b64_elem_blk4(r1, kt * 4 + g1)], 8u);
                    __builtin_memcpy(&kn0, &kn_tile[swiz128_blk4(r1, kt * 4 + g1) * 4u], 8u);
                    __builtin_memcpy(&qa1, &q_tile[swiz128_b64_elem_blk4(r1, (kt + 1) * 4 + g1)], 8u);
                    __builtin_memcpy(&kn1, &kn_tile[swiz128_blk4(r1, (kt + 1) * 4 + g1) * 4u], 8u);
                    acc0 = dev::mmac_bf16(qa0, kn0, acc0);
                    acc1 = dev::mmac_bf16(qa1, kn1, acc1);
                }
                const vec4_fp32 aqk_f{acc0[0] + acc1[0], acc0[1] + acc1[1],
                                      acc0[2] + acc1[2], acc0[3] + acc1[3]};
                const int rb = (wave == 0) ? 0 : 16;
                const int cb = (wave == 2) ? 16 : 0;
                const int row_g = rb + r1;
                const std::uint32_t m_row = dev::mask_gt_i32(valid_rows, row_g);
                vec4_fp32 masked{};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col_g = cb + dev::mmac_col_in_tile16(g1, j);
                    const std::uint32_t m_ge = m_row & dev::mask_gt_i32(row_g, col_g - 1);
                    masked[j] = dev::f32_mask(m_ge, aqk_f[j]);
                }
                aqk_out = dev::pack_f32x4_bf16_rne(masked);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c_loc = dev::mmac_col_in_tile16(g1, j);
                    aqk_out[j] = lds.f0.aqk[wave][fz_blk4(r1, c_loc >> 2) * 4u + (c_loc & 3)];
                }
            }
            const std::size_t aqk_off =
                kStage1RecOffAqk + (static_cast<std::size_t>(wave) * 64u + static_cast<std::size_t>(l1)) * 8u;
            *dev::as_global_mut<vec4_bf16>(rec_base + aqk_off) = aqk_out;
        }
    }
    prim::s_barrier();

    // Step 1b: Write K_b -> work8k + prefetch V (overlaps Akk + W!) + compute Akk
    {
        const int t1 = no_licm_i32(tid);
        const int col4 = t1 & 31;
        const int r0 = (t1 >> 5) * 2;
        __builtin_memcpy(&lds.main.mat.work8k[r0 >> 4][swiz128_blk4(r0 & 15, col4) * 4u], &kb_r[0], 8u);
        __builtin_memcpy(&lds.main.mat.work8k[(r0 + 1) >> 4][swiz128_blk4((r0 + 1) & 15, col4) * 4u], &kb_r[1], 8u);
        prim::wait_lgkmcnt<0, true>();
    }

    vec4_uint v_pref{0u, 0u, 0u, 0u};
    {
        const int lv = no_licm_i32(lane);
        const int row_v = wave * 4 + (lv >> 4);
        const std::uint32_t blk8_v = static_cast<std::uint32_t>(lv & 15);
        if (row_v < valid_rows) {
            const std::uint16_t* v_cur =
                static_cast<const std::uint16_t*>(lds_load_ptr_uniform(lds.args.v_ptr)) + vg_chk_off;
            const std::uint32_t v_off =
                ((static_cast<std::uint32_t>(row_v) * static_cast<std::uint32_t>(nvh)) << 7) + (blk8_v << 3);
            v_pref = load_bf16x8_global_u32(v_cur, v_off);
        }
    }
    prim::sched_barrier();

    if (__builtin_expect(is_cold == 0, 1)) {
        fast_compute_akk_to_lds(lds, valid_rows, tid);
    }

    // Step 2a: W = Akk @ K_b -> export DIRECTLY from MMAC registers to rec.w (0 LDS, 0 shuffle!)
    {
        const int l2a = no_licm_i32(lane);
        const int r2a = l2a & 15;
        const int g2a = l2a >> 4;
        const unsigned fz_2a = fz_blk4(r2a, g2a) * 4u;
        vec4_bf16 akk00{}, akk10{}, akk11{};
        __builtin_memcpy(&akk00, &lds.f1.fast.akk[0][fz_2a], 8u);
        __builtin_memcpy(&akk10, &lds.f1.fast.akk[1][fz_2a], 8u);
        __builtin_memcpy(&akk11, &lds.f1.fast.akk[2][fz_2a], 8u);

        const Bf16x8 kb0 = read_m32x16_swiz128(lds.main.mat.work8k[0], wave >> 1, l2a);
        const Bf16x8 kb1 = read_m32x16_swiz128(lds.main.mat.work8k[1], wave >> 1, l2a);
        const vec4_bf16 kb0_s = ((wave & 1) == 0) ? kb0.b16x4[0] : kb0.b16x4[1];
        const vec4_bf16 kb1_s = ((wave & 1) == 0) ? kb1.b16x4[0] : kb1.b16x4[1];

        vec4_fp32 w_hi = dev::mmac_bf16(akk10, kb0_s, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
        const vec4_fp32 w_lo = dev::mmac_bf16(akk00, kb0_s, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
        w_hi = dev::mmac_bf16(akk11, kb1_s, w_hi);
        const vec4_uint w_pack = pack_2x_bf16x4_to_u32x4(
            dev::pack_f32x4_bf16_rne(w_lo), dev::pack_f32x4_bf16_rne(w_hi));
        const std::size_t w_off =
            kStage1RecOffW + (static_cast<std::size_t>(wave) * 64u + static_cast<std::size_t>(l2a)) * 16u;
        *dev::as_global_mut<vec4_uint>(rec_base + w_off) = w_pack;
    }

    // Step 2b: Scale V_pref -> V_b in work8k AND (fast path) write K_dec -> kneg
    {
        const int lv = no_licm_i32(lane);
        const int row_v = wave * 4 + (lv >> 4);
        const int blk8_v = lv & 15;
        const float bv = lds.beta[row_v];
        float vf[8];
        unpack_bf16x8_f32(v_pref, vf);
#pragma unroll
        for (int i = 0; i < 8; ++i) vf[i] *= bv;
        const vec4_uint vb_pack = pack_f32x8_bf16_fast(vf);
        prim::s_barrier();
        __builtin_memcpy(&lds.main.mat.work8k[row_v >> 4][swiz128_elem_blk8(row_v & 15, blk8_v)], &vb_pack, 16u);
        if (__builtin_expect(is_cold == 0, 1)) {
            const int t2 = no_licm_i32(tid);
            const int col4 = t2 & 31;
            const int r0 = (t2 >> 5) * 2;
            __builtin_memcpy(&lds.main.mat.kneg[r0 >> 4][swiz128_blk4(r0 & 15, col4) * 4u], &kd_r[0], 8u);
            __builtin_memcpy(&lds.main.mat.kneg[(r0 + 1) >> 4][swiz128_blk4((r0 + 1) & 15, col4) * 4u], &kd_r[1], 8u);
        }
        prim::wait_lgkmcnt<0, true>();
    }

    // Step 2c: Compute U^T = V_b^T @ Akk^T -> rec.ut, export K_dec -> rec.kdec, exp2_glast -> rec.exp2
    {
        const int l2c = no_licm_i32(lane);
        const int r2c = l2c & 15;
        const int g2c = l2c >> 4;
        const unsigned fz_2c = fz_blk4(r2c, g2c) * 4u;
        const Bf16x8 vb0 = read_m32x16_swiz128(lds.main.mat.work8k[0], wave >> 1, l2c);
        const Bf16x8 vb1 = read_m32x16_swiz128(lds.main.mat.work8k[1], wave >> 1, l2c);
        const Bf16x8 kd0 = read_m32x16_swiz128(lds.main.mat.kneg[0], wave >> 1, l2c);
        const Bf16x8 kd1 = read_m32x16_swiz128(lds.main.mat.kneg[1], wave >> 1, l2c);
        vec4_bf16 akk00{}, akk10{}, akk11{};
        __builtin_memcpy(&akk00, &lds.f1.fast.akk[0][fz_2c], 8u);
        __builtin_memcpy(&akk10, &lds.f1.fast.akk[1][fz_2c], 8u);
        __builtin_memcpy(&akk11, &lds.f1.fast.akk[2][fz_2c], 8u);

        const vec4_bf16 vbt_lo = ((wave & 1) == 0) ? vb0.b16x4[0] : vb0.b16x4[1];
        const vec4_bf16 vbt_hi = ((wave & 1) == 0) ? vb1.b16x4[0] : vb1.b16x4[1];
        vec4_fp32 ut_hi = dev::mmac_bf16(vbt_lo, akk10, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
        const vec4_fp32 ut_lo = dev::mmac_bf16(vbt_lo, akk00, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
        ut_hi = dev::mmac_bf16(vbt_hi, akk11, ut_hi);
        const vec4_uint ut_pack = pack_2x_bf16x4_to_u32x4(
            dev::pack_f32x4_bf16_rne(ut_lo), dev::pack_f32x4_bf16_rne(ut_hi));
        const std::size_t lane_off16 =
            (static_cast<std::size_t>(wave) * 64u + static_cast<std::size_t>(l2c)) * 16u;
        *dev::as_global_mut<vec4_uint>(rec_base + kStage1RecOffUt + lane_off16) = ut_pack;

        const vec4_bf16 kd_lo_c = ((wave & 1) == 0) ? kd0.b16x4[0] : kd0.b16x4[1];
        const vec4_bf16 kd_hi_c = ((wave & 1) == 0) ? kd1.b16x4[0] : kd1.b16x4[1];
        vec4_bf16 kd_lo_j, kd_hi_j;
        contig_to_jump_2x_bf16x4(kd_lo_c, kd_hi_c, r2c, g2c, kd_lo_j, kd_hi_j);
        const vec4_uint kd_pack = pack_2x_bf16x4_to_u32x4(kd_lo_j, kd_hi_j);
        *dev::as_global_mut<vec4_uint>(rec_base + kStage1RecOffKdec + lane_off16) = kd_pack;

        if (wave == 0 && l2c < 32) {
            vec4_fp32 eg{};
            __builtin_memcpy(&eg, &lds.exp2_glast[l2c * 4], 16u);
            *dev::as_global_mut<vec4_fp32>(rec_base + kStage1RecOffExp2 + static_cast<std::size_t>(l2c) * 16u) = eg;
        }
    }
}

// ============================================================================
// PATH A — STAGE 2: Zero-Barrier, Zero-Shuffle, Deep-Pipelined Direct-MMAC Recurrence
//   kWaves in {1, 2, 4} -> BV in {16, 32, 64}, Split-V in {8, 4, 2}.
//   - Scalar SGPR base pointers per 4 KiB slab -> 0 64-bit VGPR address pairs!
//   - Deep 4-tile + 8-tile burst prefetching (192 VGPR budget = 16 w/CU -> full occupancy
//     for all bh <= 96!) hides L2/HBM latency behind 16-MMAC blocks.
//   - ht_reg decayed immediately after BF16 convert inside OH^T/WH^T; O streaming store
//     deferred to chunk bottom so O store NEVER stalls vmcnt(0)!
// ============================================================================
template <int kWaves>
__global__ __launch_bounds__(kWaves * 64, 3)
void kda_fwd_stage2_recur_kernel(KdaStage2KernelArgs args_in) {
#pragma clang fp contract(off)
    static_assert(kWaves == 1 || kWaves == 2 || kWaves == 4);
    constexpr int kBV = kWaves * 16;

    __shared__ struct alignas(16) {
        std::uint16_t o_lds[kWaves][512];  // Private 1 KiB/wave (0 s_barrier, 0% BC!)
        KdaStage2KernelArgs args;
    } lds;

    const int tid = static_cast<int>(threadIdx.x);
    stage_pod_to_lds(lds.args, args_in, tid);
    if constexpr (kWaves > 1) {
        prim::wait_lgkmcnt<0, true>();
    } else {
        prim::wait_lgkmcnt<0>();
    }

    const int wave = (kWaves == 1) ? 0 : prim::readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;

    const int v_split = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int sh_id = prim::readfirstlane(static_cast<int>(blockIdx.y));
    const int nvh = lds_load_i32_uniform(lds.args.num_value_heads);
    const int seq = sh_id / nvh;
    const int hv = sh_id - seq * nvh;
    const int num_chunks = lds_load_i32_uniform(lds.args.per_seq_chunks);
    const int per_seq_tokens = lds_load_i32_uniform(lds.args.per_seq_tokens);
    if (num_chunks <= 0) return;

    const int v_base = v_split * kBV;
    const int vt = v_split * kWaves + wave;  // 0..7
    const std::uint32_t uflags = lds_load_u32_uniform(lds.args.uflags);
    const bool state_v_first = (uflags & kFwdFlagStateVFirst) != 0u;

    // Load initial state H^T into 32 VGPRs
    vec4_fp32 ht_reg[8];
    {
        const void* init_ptr = lds_load_ptr_uniform(lds.args.initial_state_ptr);
        const std::int64_t init_off = (init_ptr != nullptr)
            ? (static_cast<std::int64_t>(sh_id) * static_cast<std::int64_t>(kStateElems))
            : -1LL;
        load_state_to_htreg(
            ht_reg, init_ptr, init_off, (uflags & kFwdFlagInitBf16) != 0u,
            state_v_first, v_base, wave, r, g);
    }

    const std::uint32_t nvh_u32 = static_cast<std::uint32_t>(nvh);
    const std::size_t vgo_step = static_cast<std::size_t>(nvh_u32) << 12;
    const std::uint8_t* rec_base0 =
        static_cast<const std::uint8_t*>(lds_load_ptr_uniform(lds.args.stage1_ws_ptr)) +
        (static_cast<std::size_t>(sh_id) * static_cast<std::size_t>(num_chunks)) * kStage1RecBytes;

    // 5 SGPR-pinned slab bases covering all <= 8 KiB slabs via signed 13-bit offsets [-4096, +3072]!
    auto pin_sptr = [](const std::uint8_t* p) -> const std::uint8_t* {
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+s"(p));
#endif
        return p;
    };
    const std::uint8_t* s_qg   = pin_sptr(rec_base0 + kStage1RecOffQg + 4096u);
    const std::uint8_t* s_w    = pin_sptr(rec_base0 + kStage1RecOffW + 4096u);
    const std::uint8_t* s_kd   = pin_sptr(rec_base0 + kStage1RecOffKdec + 4096u);
    const std::uint8_t* s_ut   = pin_sptr(rec_base0 + kStage1RecOffUt + static_cast<std::size_t>(vt) * 1024u);
    const std::uint8_t* s_misc = pin_sptr(rec_base0 + kStage1RecOffAqk);

    std::uint16_t* o_wave_chk =
        static_cast<std::uint16_t*>(lds_load_ptr_uniform(lds.args.o_ptr)) +
        (static_cast<std::size_t>(seq) * static_cast<std::size_t>(per_seq_tokens) *
         static_cast<std::size_t>(nvh_u32) + static_cast<std::size_t>(hv)) * 128u +
        static_cast<std::size_t>(v_base + wave * 16);

    const std::uint32_t lane16 = static_cast<std::uint32_t>(lane) << 4;
    const std::uint32_t lane8  = static_cast<std::uint32_t>(lane) << 3;
    const std::uint32_t g16    = static_cast<std::uint32_t>(g) << 4;

    auto ld16 = [](const std::uint8_t* base, std::uint32_t voff, std::ptrdiff_t imm) -> vec4_uint {
        return *dev::as_global_const<vec4_uint>((base + static_cast<std::size_t>(voff)) + imm);
    };
    auto ld8 = [](const std::uint8_t* base, std::uint32_t voff, std::ptrdiff_t imm) -> vec4_bf16 {
        return *dev::as_global_const<vec4_bf16>((base + static_cast<std::size_t>(voff)) + imm);
    };
    auto ldf4 = [](const std::uint8_t* base, std::uint32_t voff, std::ptrdiff_t imm) -> vec4_fp32 {
        return *dev::as_global_const<vec4_fp32>((base + static_cast<std::size_t>(voff)) + imm);
    };
    constexpr std::ptrdiff_t kEgRel = static_cast<std::ptrdiff_t>(kStage1RecOffExp2 - kStage1RecOffAqk);

    // Deep burst prefetch of first half of chunk 0 (qg[0..3], w[0..3], ut, aqk[0..2])
    vec4_uint qg_lo[4], w_lo[4];
    vec4_uint u_raw = ld16(s_ut, lane16, 0);
    vec4_bf16 aqk00 = ld8(s_misc, lane8, 0);
    vec4_bf16 aqk10 = ld8(s_misc, lane8, 512);
    vec4_bf16 aqk11 = ld8(s_misc, lane8, 1024);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        qg_lo[i] = ld16(s_qg, lane16, -4096 + static_cast<std::ptrdiff_t>(i) * 1024);
        w_lo[i]  = ld16(s_w,  lane16, -4096 + static_cast<std::ptrdiff_t>(i) * 1024);
    }

    int rem_toks = per_seq_tokens;

#pragma unroll 1
    for (int lc = 0; lc < num_chunks; ++lc) {
        const int valid_rows = (rem_toks < 32) ? rem_toks : 32;
        s_qg   = pin_sptr(s_qg);
        s_w    = pin_sptr(s_w);
        s_kd   = pin_sptr(s_kd);
        s_ut   = pin_sptr(s_ut);
        s_misc = pin_sptr(s_misc);

        // Burst-issue second half (qg[4..7], w[4..7]) + eg_lo[0..3] BEFORE consuming first half!
        vec4_uint qg_hi[4], w_hi[4];
        vec4_fp32 eg_lo[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qg_hi[i] = ld16(s_qg,   lane16, static_cast<std::ptrdiff_t>(i) * 1024);
            w_hi[i]  = ld16(s_w,    lane16, static_cast<std::ptrdiff_t>(i) * 1024);
            eg_lo[i] = ldf4(s_misc, g16,    kEgRel + static_cast<std::ptrdiff_t>(i) * 64);
        }

        vec4_fp32 oht_lo{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 oht_hi{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 wht_lo{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 wht_hi{0.0F, 0.0F, 0.0F, 0.0F};

        // First half (kt = 0..3): 16 MMACs (zero dependency on eg_lo -> hides eg_lo + qg_hi/w_hi!)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const vec4_bf16 h_b = dev::pack_f32x4_bf16_rne(ht_reg[i]);
            vec4_bf16 ql, qh, wl, wh;
            unpack_u32x4_to_2x_bf16x4(qg_lo[i], ql, qh);
            unpack_u32x4_to_2x_bf16x4(w_lo[i],  wl, wh);
            oht_lo = dev::mmac_bf16(h_b, ql, oht_lo);
            oht_hi = dev::mmac_bf16(h_b, qh, oht_hi);
            wht_lo = dev::mmac_bf16(h_b, wl, wht_lo);
            wht_hi = dev::mmac_bf16(h_b, wh, wht_hi);
        }

        // qg_lo/w_lo are DEAD -> burst-issue ALL 8 kd[0..7] + eg_hi[0..3] loads!
        vec4_uint kd[8];
        vec4_fp32 eg_hi[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kd[i]     = ld16(s_kd,   lane16, -4096 + static_cast<std::ptrdiff_t>(i) * 1024);
            kd[4 + i] = ld16(s_kd,   lane16,         static_cast<std::ptrdiff_t>(i) * 1024);
            eg_hi[i]  = ldf4(s_misc, g16,    kEgRel + static_cast<std::ptrdiff_t>(4 + i) * 64);
        }

        // Decay ht_reg[0..3] now so eg_lo[0..3] dies immediately!
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const vec2_fp32 p0 = dev::pk_mul_f32(vec2_fp32{ht_reg[i][0], ht_reg[i][1]}, vec2_fp32{eg_lo[i][0], eg_lo[i][1]});
            const vec2_fp32 p1 = dev::pk_mul_f32(vec2_fp32{ht_reg[i][2], ht_reg[i][3]}, vec2_fp32{eg_lo[i][2], eg_lo[i][3]});
            ht_reg[i] = vec4_fp32{p0[0], p0[1], p1[0], p1[1]};
        }

        // Second half (kt = 4..7): 16 MMACs (zero dependency on eg_hi or kd!)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const vec4_bf16 h_b = dev::pack_f32x4_bf16_rne(ht_reg[4 + i]);
            vec4_bf16 ql, qh, wl, wh;
            unpack_u32x4_to_2x_bf16x4(qg_hi[i], ql, qh);
            unpack_u32x4_to_2x_bf16x4(w_hi[i],  wl, wh);
            oht_lo = dev::mmac_bf16(h_b, ql, oht_lo);
            oht_hi = dev::mmac_bf16(h_b, qh, oht_hi);
            wht_lo = dev::mmac_bf16(h_b, wl, wht_lo);
            wht_hi = dev::mmac_bf16(h_b, wh, wht_hi);
        }

        // U_new^T = U^T - WH^T + O^T = OH^T + U_new^T @ Aqk^T + private 1 KiB o_lds transpose!
        vec4_bf16 u_lo_b, u_hi_b;
        unpack_u32x4_to_2x_bf16x4(u_raw, u_lo_b, u_hi_b);
        const vec4_fp32 u_lo_f = unpack_bf16x4_f32(u_lo_b);
        const vec4_fp32 u_hi_f = unpack_bf16x4_f32(u_hi_b);
        const vec4_bf16 unew_lo_b = dev::pack_f32x4_bf16_rne(vec4_fp32{
            u_lo_f[0] - wht_lo[0], u_lo_f[1] - wht_lo[1],
            u_lo_f[2] - wht_lo[2], u_lo_f[3] - wht_lo[3]});
        const vec4_bf16 unew_hi_b = dev::pack_f32x4_bf16_rne(vec4_fp32{
            u_hi_f[0] - wht_hi[0], u_hi_f[1] - wht_hi[1],
            u_hi_f[2] - wht_hi[2], u_hi_f[3] - wht_hi[3]});

        oht_hi = dev::mmac_bf16(unew_lo_b, aqk10, oht_hi);
        oht_lo = dev::mmac_bf16(unew_lo_b, aqk00, oht_lo);
        oht_hi = dev::mmac_bf16(unew_hi_b, aqk11, oht_hi);
        const vec4_bf16 ot_lo_b = dev::pack_f32x4_bf16_rne(oht_lo);
        const vec4_bf16 ot_hi_b = dev::pack_f32x4_bf16_rne(oht_hi);

        vec4_uint ov{};
        int row_o = 0;
        int half_v = 0;
        {
            const bool is_odd = ((r & 1) != 0);
            std::uint32_t o_pair[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const std::uint32_t lo_u = static_cast<std::uint32_t>(ot_lo_b[j]);
                const std::uint32_t hi_u = static_cast<std::uint32_t>(ot_hi_b[j]);
                const std::uint32_t send_u = is_odd ? lo_u : hi_u;
#if defined(__HIP_DEVICE_COMPILE__)
                const std::uint32_t recv_u = static_cast<std::uint32_t>(
                    __builtin_amdgcn_mov_dpp(static_cast<int>(send_u), 0xB1, 15, 15, true));
#else
                const std::uint32_t recv_u = send_u;
#endif
                o_pair[j] = is_odd ? (recv_u | (hi_u << 16)) : (lo_u | (recv_u << 16));
            }
            auto* o_lds32 = reinterpret_cast<std::uint32_t*>(&lds.o_lds[wave][0]);
            const int p_col = r >> 1;
            const int row_half = is_odd ? 16 : 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row_ph = stage2_o_phys_row(row_half + dev::mmac_col_in_tile16(g, j));
                o_lds32[row_ph * 8 + p_col] = o_pair[j];
            }
            prim::wait_lgkmcnt<0>();  // Intra-wave RAW ONLY — ZERO s_barrier!

            const int phys_r = lane >> 1;
            half_v = lane & 1;
            __builtin_memcpy(&ov, &lds.o_lds[wave][phys_r * 16 + half_v * 8], 16u);
            row_o = stage2_o_inv_phys_row(phys_r);
        }

        // Decay ht_reg[4..7] now (eg_hi was issued 400+ cycles ago!) so eg_hi dies BEFORE next prefetch!
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const vec2_fp32 p0 = dev::pk_mul_f32(vec2_fp32{ht_reg[4 + i][0], ht_reg[4 + i][1]}, vec2_fp32{eg_hi[i][0], eg_hi[i][1]});
            const vec2_fp32 p1 = dev::pk_mul_f32(vec2_fp32{ht_reg[4 + i][2], ht_reg[4 + i][3]}, vec2_fp32{eg_hi[i][2], eg_hi[i][3]});
            ht_reg[4 + i] = vec4_fp32{p0[0], p0[1], p1[0], p1[1]};
        }

        // Advance SGPR slab bases & burst-issue chunk lc+1 first-half prefetch BEFORE H^T MMACs!
        s_qg   = pin_sptr(s_qg   + kStage1RecBytes);
        s_w    = pin_sptr(s_w    + kStage1RecBytes);
        s_kd   = pin_sptr(s_kd   + kStage1RecBytes);
        s_ut   = pin_sptr(s_ut   + kStage1RecBytes);
        s_misc = pin_sptr(s_misc + kStage1RecBytes);

        if (lc + 1 < num_chunks) {
            u_raw = ld16(s_ut, lane16, 0);
            aqk00 = ld8(s_misc, lane8, 0);
            aqk10 = ld8(s_misc, lane8, 512);
            aqk11 = ld8(s_misc, lane8, 1024);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qg_lo[i] = ld16(s_qg, lane16, -4096 + static_cast<std::ptrdiff_t>(i) * 1024);
                w_lo[i]  = ld16(s_w,  lane16, -4096 + static_cast<std::ptrdiff_t>(i) * 1024);
            }
        }

        // H^T += U_new^T @ K_dec (ALL 16 MMACs back-to-back, kd[0..7] already arrived!)
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            vec4_bf16 kl, kh;
            unpack_u32x4_to_2x_bf16x4(kd[kt], kl, kh);
            ht_reg[kt] = dev::mmac_bf16(unew_lo_b, kl, ht_reg[kt]);
            ht_reg[kt] = dev::mmac_bf16(unew_hi_b, kh, ht_reg[kt]);
        }

        // Streaming O store at very end -> NEVER blocks any vmcnt load dependency!
        if (row_o < valid_rows) {
            const std::uint32_t o_off =
                ((static_cast<std::uint32_t>(row_o) * nvh_u32) << 7) +
                static_cast<std::uint32_t>(half_v * 8);
            store_bf16x8_global_stream_u32(o_wave_chk, o_off, ov);
        }
        o_wave_chk += vgo_step;
        rem_toks -= 32;
    }

    // Epilogue: store terminal state H_T
    void* final_ptr = lds_load_ptr_uniform(lds.args.final_state_ptr);
    if (final_ptr != nullptr) {
        const std::int64_t final_off = static_cast<std::int64_t>(sh_id) * static_cast<std::int64_t>(kStateElems);
        store_htreg_to_state(
            ht_reg, final_ptr, final_off, (uflags & kFwdFlagFinalBf16) != 0u,
            state_v_first, v_base, wave, r, g);
    }
}

// ============================================================================
// PATH B: Upgraded Single-Pass 0-WS Fused KDA Chunk-32 Engine
//   kWaves == 8: BV=128 (512 thr, <= 21,504 B LDS -> 3 CTAs/CU = 24 waves/CU)
//   kWaves == 4: BV=64  (256 thr, <= 21,504 B LDS -> 3 CTAs/CU = 12 waves/CU, Split-V=2)
//   kFastSimple == true:  branchless cross-chunk prefetched fast path
//   kFastSimple == false: vectorized DPP g-cumsum + overlapped Q/K L2Norm general path
// ============================================================================
template <int kWaves, bool kFastSimple>
__global__ __launch_bounds__(kWaves * 64, 3)
void kda_fwd_chunk32_kernel(KdaFwdKernelArgs args_in) {
#pragma clang fp contract(off)
    static_assert(kWaves == 8 || kWaves == 4);
    constexpr int kIters = (kWaves == 8) ? 1 : 2;
    constexpr int kRowsPerSeg = (kWaves == 8) ? 2 : 4;
    constexpr int kBV = kWaves * 16;

    __shared__ KdaFwdLds lds;

    const int tid = static_cast<int>(threadIdx.x);
    stage_args_to_lds(lds, args_in, tid);
    prim::wait_lgkmcnt<0, true>();

    const int wave = prim::readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;

    if (wave == 0 && lane == 0) {
        const int seq = static_cast<int>(blockIdx.x);
        const int hv = static_cast<int>(blockIdx.y);
        const int v_split = (kWaves == 8) ? 0 : static_cast<int>(blockIdx.z);
        const std::uint32_t uf = lds.args.uflags;
        const bool is_varlen = (uf & kFwdFlagIsVarlen) != 0u;

        std::int64_t sb = 0LL, se = 0LL, scb = 0LL;
        if (is_varlen) {
            const auto* cu = dev::as_global_const<std::int64_t>(lds.args.d_cu_seqlens);
            sb = cu[seq];
            se = cu[seq + 1];
            if (lds.args.d_chunk_offsets != nullptr) {
                scb = dev::as_global_const<std::int64_t>(lds.args.d_chunk_offsets)[seq];
            }
        } else {
            const std::int64_t pt = static_cast<std::int64_t>(lds.args.per_seq_tokens);
            sb = static_cast<std::int64_t>(seq) * pt;
            se = sb + pt;
            scb = static_cast<std::int64_t>(seq) * ((pt + 31LL) >> 5);
        }

        const std::int64_t slen = se - sb;
        const int nchunks = (slen > 0LL) ? static_cast<int>((slen + 31LL) >> 5) : 0;

        const bool paged_init = (uf & kFwdFlagPagedInit) != 0u;
        const bool paged_final = (uf & kFwdFlagPagedFinal) != 0u;
        std::int64_t slot = static_cast<std::int64_t>(seq);
        if ((paged_init || paged_final) && lds.args.d_cache_indices != nullptr) {
            if ((uf & kFwdFlagCacheIdxI64) != 0u) {
                slot = dev::as_global_const<std::int64_t>(lds.args.d_cache_indices)[seq];
            } else {
                slot = static_cast<std::int64_t>(
                    dev::as_global_const<std::int32_t>(lds.args.d_cache_indices)[seq]);
            }
        }
        const bool slot_valid = (!paged_init && !paged_final)
            ? true : dev::slot_is_valid(slot, lds.args.num_state_slots);

        lds.seq_tok_beg = sb;
        lds.seq_tok_end = se;
        lds.chunk_beg = scb;
        lds.epi_slot = slot;
        lds.epi_write_ht = (lds.args.final_state_ptr != nullptr && (!paged_final || slot_valid)) ? 1 : 0;
        lds.seq_id = seq;
        lds.hv_id = hv;
        lds.hq_id = hv / lds.args.gva;
        lds.v_split_id = v_split;
        lds.num_chunks = nchunks;
        if ((uf & (kFwdFlagFuseRawGate | kFwdFlagFuseProjAlog)) ==
            (kFwdFlagFuseRawGate | kFwdFlagFuseProjAlog)) {
            lds.neg_exp_alog = -dev::hw_expf(fminf(dev::as_global_const<float>(lds.args.a_log_ptr)[hv], 88.0F));
        } else {
            lds.neg_exp_alog = 0.0F;
        }
        lds.cold_flag = 0u;
    }
    prim::wait_lgkmcnt<0, true>();

    const int num_chunks = lds_load_i32_uniform(lds.num_chunks);
    if (num_chunks <= 0) return;

    const int v_base = (kWaves == 8) ? 0 : (lds_load_i32_uniform(lds.v_split_id) * kBV);
    const std::uint32_t uflags = lds_load_u32_uniform(lds.args.uflags);

    // Load initial H^T into 32 VGPRs
    vec4_fp32 ht_reg[8];
    {
        const bool state_v_first = (uflags & kFwdFlagStateVFirst) != 0u;
        const int hv = lds_load_i32_uniform(lds.hv_id);
        const int nvh = lds_load_i32_uniform(lds.args.num_value_heads);
        const void* init_ptr = lds_load_ptr_uniform(lds.args.initial_state_ptr);
        const int seq = lds_load_i32_uniform(lds.seq_id);
        const bool paged_init = (uflags & kFwdFlagPagedInit) != 0u;
        const std::int64_t slot = lds_load_i64_uniform(lds.epi_slot);
        const std::int64_t num_slots = lds_load_i64_uniform(lds.args.num_state_slots);
        const bool slot_valid = (!paged_init) ? true : dev::slot_is_valid(slot, num_slots);
        const auto* d_has = lds_load_ptr_uniform(lds.args.d_has_initial_state);
        const void* src_ptr = nullptr;
        std::int64_t src_off = -1LL;
        bool src_bf16 = false;
        if (init_ptr != nullptr && slot_valid && dev::has_initial_state_for_seq(d_has, seq)) {
            const std::int64_t stride = lds_load_i64_uniform(lds.args.state_slot_stride_elems);
            src_ptr = init_ptr;
            src_off = paged_init
                ? (slot * stride + static_cast<std::int64_t>(hv) * static_cast<std::int64_t>(kStateElems))
                : ((static_cast<std::int64_t>(seq) * static_cast<std::int64_t>(nvh) +
                    static_cast<std::int64_t>(hv)) * static_cast<std::int64_t>(kStateElems));
            src_bf16 = (uflags & kFwdFlagInitBf16) != 0u;
        }
        load_state_to_htreg(ht_reg, src_ptr, src_off, src_bf16, state_v_first, v_base, wave, r, g);
    }

    const int nvh_u = lds_load_i32_uniform(lds.args.num_value_heads);
    const int nqh_u = lds_load_i32_uniform(lds.args.num_query_heads);
    const std::uint32_t nvh_u32 = static_cast<std::uint32_t>(nvh_u);
    const std::uint32_t nqh_u32 = static_cast<std::uint32_t>(nqh_u);

    const std::int64_t seq_tok_beg_init = lds_load_i64_uniform(lds.seq_tok_beg);
    std::int64_t rem_toks = lds_load_i64_uniform(lds.seq_tok_end) - seq_tok_beg_init;
    const int hv_init = lds_load_i32_uniform(lds.hv_id);
    const int hq_init = lds_load_i32_uniform(lds.hq_id);
    const std::int64_t qk_tok0_base =
        (seq_tok_beg_init * static_cast<std::int64_t>(nqh_u) + static_cast<std::int64_t>(hq_init)) * 128LL;
    const std::int64_t vgo_tok0_base =
        (seq_tok_beg_init * static_cast<std::int64_t>(nvh_u) + static_cast<std::int64_t>(hv_init)) * 128LL;

    const std::uint16_t* q_chk = kFastSimple
        ? (static_cast<const std::uint16_t*>(lds_load_ptr_uniform(lds.args.q_ptr)) + qk_tok0_base)
        : nullptr;
    const std::uint16_t* k_chk = kFastSimple
        ? (static_cast<const std::uint16_t*>(lds_load_ptr_uniform(lds.args.k_ptr)) + qk_tok0_base)
        : nullptr;
    const float* g_chk = kFastSimple
        ? (static_cast<const float*>(lds_load_ptr_uniform(lds.args.g_in_ptr)) + vgo_tok0_base)
        : nullptr;
    const std::uint16_t* v_chk = kFastSimple
        ? (static_cast<const std::uint16_t*>(lds_load_ptr_uniform(lds.args.v_ptr)) + vgo_tok0_base +
           static_cast<std::int64_t>(v_base))
        : nullptr;
    std::uint16_t* o_chk = kFastSimple
        ? (static_cast<std::uint16_t*>(lds_load_ptr_uniform(lds.args.o_ptr)) + vgo_tok0_base +
           static_cast<std::int64_t>(v_base))
        : nullptr;
    const std::uint16_t* b16_chk = kFastSimple
        ? (static_cast<const std::uint16_t*>(lds_load_ptr_uniform(lds.args.beta_ptr)) +
           (seq_tok_beg_init * static_cast<std::int64_t>(nvh_u) + static_cast<std::int64_t>(hv_init)))
        : nullptr;
    std::int64_t qk_chk_off = kFastSimple ? 0LL : qk_tok0_base;
    std::int64_t vgo_chk_off = kFastSimple ? 0LL : (vgo_tok0_base + static_cast<std::int64_t>(v_base));

    vec4_uint pf_q0{0u, 0u, 0u, 0u}, pf_k0{0u, 0u, 0u, 0u};
    vec4_fp32 pf_g0a{0.0F, 0.0F, 0.0F, 0.0F}, pf_g0b{0.0F, 0.0F, 0.0F, 0.0F};
    std::uint16_t pf_b0 = 0u;
    vec4_uint pf_q1{0u, 0u, 0u, 0u}, pf_k1{0u, 0u, 0u, 0u};
    vec4_fp32 pf_g1a{0.0F, 0.0F, 0.0F, 0.0F}, pf_g1b{0.0F, 0.0F, 0.0F, 0.0F};
    std::uint16_t pf_b1 = 0u;

    auto issue_fast_prefetch = [&](int vr_p, int w_p, int l_p) {
        if constexpr (kFastSimple) {
            const int r_in_4 = l_p >> 4;
            const std::uint32_t blk8_u = static_cast<std::uint32_t>(l_p & 15);
            const int row0 = w_p * (4 * kIters) + r_in_4;
            pf_q0 = vec4_uint{0u, 0u, 0u, 0u}; pf_k0 = vec4_uint{0u, 0u, 0u, 0u};
            pf_g0a = vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F}; pf_g0b = vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
            pf_b0 = 0u;
            if (row0 < vr_p) {
                const std::uint32_t r0_u = static_cast<std::uint32_t>(row0);
                const std::uint32_t qk_off0 = ((r0_u * nqh_u32) << 7) + (blk8_u << 3);
                const std::uint32_t g_off0 = ((r0_u * nvh_u32) << 7) + (blk8_u << 3);
                pf_q0 = load_bf16x8_global_u32(q_chk, qk_off0);
                pf_k0 = load_bf16x8_global_u32(k_chk, qk_off0);
                pf_g0a = *dev::as_global_const<vec4_fp32>(g_chk + static_cast<std::size_t>(g_off0));
                pf_g0b = *dev::as_global_const<vec4_fp32>(g_chk + static_cast<std::size_t>(g_off0 + 4u));
                pf_b0 = *dev::as_global_const<std::uint16_t>(b16_chk + static_cast<std::size_t>(r0_u * nvh_u32));
            }
            if constexpr (kIters == 2) {
                const int row1 = row0 + 4;
                pf_q1 = vec4_uint{0u, 0u, 0u, 0u}; pf_k1 = vec4_uint{0u, 0u, 0u, 0u};
                pf_g1a = vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F}; pf_g1b = vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F};
                pf_b1 = 0u;
                if (row1 < vr_p) {
                    const std::uint32_t r1_u = static_cast<std::uint32_t>(row1);
                    const std::uint32_t qk_off1 = ((r1_u * nqh_u32) << 7) + (blk8_u << 3);
                    const std::uint32_t g_off1 = ((r1_u * nvh_u32) << 7) + (blk8_u << 3);
                    pf_q1 = load_bf16x8_global_u32(q_chk, qk_off1);
                    pf_k1 = load_bf16x8_global_u32(k_chk, qk_off1);
                    pf_g1a = *dev::as_global_const<vec4_fp32>(g_chk + static_cast<std::size_t>(g_off1));
                    pf_g1b = *dev::as_global_const<vec4_fp32>(g_chk + static_cast<std::size_t>(g_off1 + 4u));
                    pf_b1 = *dev::as_global_const<std::uint16_t>(b16_chk + static_cast<std::size_t>(r1_u * nvh_u32));
                }
            }
        }
    };

    if constexpr (kFastSimple) {
        const int vr0 = no_licm_s32(prim::readfirstlane((rem_toks < 32LL) ? static_cast<int>(rem_toks) : 32));
        issue_fast_prefetch(vr0, wave, no_licm_i32(lane));
    }

#pragma unroll 1
    for (int lc = 0; lc < num_chunks; ++lc) {
        const int t_lc = no_licm_i32(tid);
        const int w_lc = no_licm_s32(prim::readfirstlane(t_lc >> 6));
        const int l_lc = t_lc & 63;
        const int r_lc = l_lc & 15;
        const int g_lc = l_lc >> 4;
        const int valid_rows = no_licm_s32(prim::readfirstlane((rem_toks < 32LL) ? static_cast<int>(rem_toks) : 32));

        // Optional CKPT_FULL_WITH_H
        if constexpr (!kFastSimple) {
            void* shp = lds_load_ptr_uniform(lds.args.saved_h_ptr);
            if (__builtin_expect(shp != nullptr, 0)) {
                const int hv_sh = lds_load_i32_uniform(lds.hv_id);
                const std::int64_t chunk_id = lds_load_i64_uniform(lds.chunk_beg) + static_cast<std::int64_t>(lc);
                const std::int64_t sh_off =
                    (chunk_id * static_cast<std::int64_t>(nvh_u) + static_cast<std::int64_t>(hv_sh)) *
                    static_cast<std::int64_t>(kStateElems);
                store_htreg_to_state(ht_reg, shp, sh_off, true, false, v_base, w_lc, r_lc, g_lc);
            }
        }

        // Step 0: Prefetched fast path (kFastSimple) OR vectorized DPP Step-0 (general)
        vec4_uint kb0{0u, 0u, 0u, 0u};
        vec4_uint kb1{0u, 0u, 0u, 0u};
        vec4_bf16 kb_v4[kRowsPerSeg];
        vec4_bf16 kd_unused[kRowsPerSeg];

        if constexpr (kFastSimple) {
            const int l0 = no_licm_i32(l_lc);
            const int r_in_4 = l0 >> 4;
            const int blk8 = l0 & 15;
            std::uint32_t lane_cold = 0u;
            vec4_uint qg0{0u, 0u, 0u, 0u}, qg1{0u, 0u, 0u, 0u};
            vec4_uint kn0{0u, 0u, 0u, 0u}, kn1{0u, 0u, 0u, 0u};
            const int row0 = w_lc * (4 * kIters) + r_in_4;
#pragma unroll 1
            for (int it = 0; it < kIters; ++it) {
                const int row = row0 + it * 4;
                vec4_uint qg_v{0u, 0u, 0u, 0u}, kn_v{0u, 0u, 0u, 0u}, kb_v{0u, 0u, 0u, 0u};
                if (row < valid_rows) {
                    const vec4_uint qr = (kIters == 1 || it == 0) ? pf_q0 : pf_q1;
                    const vec4_uint kr = (kIters == 1 || it == 0) ? pf_k0 : pf_k1;
                    const vec4_fp32 ga = (kIters == 1 || it == 0) ? pf_g0a : pf_g1a;
                    const vec4_fp32 gb = (kIters == 1 || it == 0) ? pf_g0b : pf_g1b;
                    const float bv = prim::bf16_to_f32((kIters == 1 || it == 0) ? pf_b0 : pf_b1);
                    float qf[8], kf[8], gf[8];
                    unpack_bf16x8_f32(qr, qf);
                    unpack_bf16x8_f32(kr, kf);
                    gf[0] = ga[0]; gf[1] = ga[1]; gf[2] = ga[2]; gf[3] = ga[3];
                    gf[4] = gb[0]; gf[5] = gb[1]; gf[6] = gb[2]; gf[7] = gb[3];
                    if (blk8 == 0) lds.beta[row] = bv;
                    float qg_f[8], kn_f[8], kb_f[8], ep_f[8];
                    float max_abs_g = 0.0F, max_abs_kn = 0.0F, nan_acc = 0.0F;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float gv = gf[i];
                        const float e_pos = dev::hw_exp2_f32(gv);
                        const float e_neg = dev::hw_exp2_f32(-gv);
                        ep_f[i] = e_pos;
                        const float knv = kf[i] * e_neg;
                        max_abs_g = fmaxf(max_abs_g, fabsf(gv));
                        max_abs_kn = fmaxf(max_abs_kn, fabsf(knv));
                        nan_acc += gv + knv;
                        qg_f[i] = qf[i] * e_pos;
                        kn_f[i] = knv;
                        kb_f[i] = (bv * kf[i]) * e_pos;
                    }
                    if (!(max_abs_g <= kFastPathGMax) || !(max_abs_kn < kFastPathKnegMax) || !(nan_acc == nan_acc)) {
                        lane_cold = 1u;
                    }
                    if (row == valid_rows - 1) {
#if defined(__gfx938__)
                        const vec4_fp32 ep0{ep_f[0], ep_f[1], ep_f[2], ep_f[3]};
                        const vec4_fp32 ep1{ep_f[4], ep_f[5], ep_f[6], ep_f[7]};
                        __builtin_memcpy(&lds.exp2_glast[blk8 * 8], &ep0, 16u);
                        __builtin_memcpy(&lds.exp2_glast[blk8 * 8 + 4], &ep1, 16u);
#else
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            lds.exp2_glast[exp2_glast_lds_idx(blk8 * 8 + i)] = ep_f[i];
                        }
#endif
                    }
                    qg_v = pack_f32x8_bf16_fast(qg_f);
                    kn_v = pack_f32x8_bf16_fast(kn_f);
                    kb_v = pack_f32x8_bf16_fast(kb_f);
                } else if (blk8 == 0) {
                    lds.beta[row] = 0.0F;
                }
                if constexpr (kIters == 1) {
                    qg0 = qg_v; kn0 = kn_v; kb0 = kb_v;
                } else {
                    if (it == 0) { qg0 = qg_v; kn0 = kn_v; kb0 = kb_v; }
                    else         { qg1 = qg_v; kn1 = kn_v; kb1 = kb_v; }
                }
            }
            if (lane_cold != 0u) lds.cold_flag = 1u;
            __builtin_memcpy(&lds.main.mat.kneg[row0 >> 4][swiz128_elem_blk8(row0 & 15, blk8)], &kn0, 16u);
            write_b128_swiz128_b64(lds.main.mat.work8k[row0 >> 4], row0 & 15, blk8, qg0);
            if constexpr (kIters == 2) {
                const int row1 = row0 + 4;
                __builtin_memcpy(&lds.main.mat.kneg[row1 >> 4][swiz128_elem_blk8(row1 & 15, blk8)], &kn1, 16u);
                write_b128_swiz128_b64(lds.main.mat.work8k[row1 >> 4], row1 & 15, blk8, qg1);
            }
            prim::wait_lgkmcnt<0, true>();
        } else {
            const std::int64_t tok0_lc =
                lds_load_i64_uniform(lds.seq_tok_beg) + static_cast<std::int64_t>(lc) * 32LL;
            prepare_step0_vec4<kWaves, false, false>(
                lds, tok0_lc, qk_chk_off, vgo_chk_off - static_cast<std::int64_t>(v_base),
                valid_rows, t_lc, kb_v4, kd_unused);
        }

        const int is_cold = no_licm_s32(prim::readfirstlane(static_cast<int>(lds.cold_flag)));
        if (__builtin_expect(is_cold != 0, 0)) {
            const std::int64_t tok0_cold =
                lds_load_i64_uniform(lds.seq_tok_beg) + static_cast<std::int64_t>(lc) * 32LL;
            cold_rescue_prepare_chunk<kWaves, kFastSimple, false>(
                lds, tok0_cold, valid_rows, kb0, kb1, kb_v4, t_lc, w_lc, l_lc, r_lc, g_lc);
        }

        // Phase 1a: OH^T = scale * (H^T @ Q_g^T) + Aqk = scale * tril(Q_g @ K_neg^T)
        vec4_fp32 oht_lo{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 oht_hi{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 aqk_acc{0.0F, 0.0F, 0.0F, 0.0F};
        {
            const int l1a = no_licm_i32(l_lc);
            const int r1a = l1a & 15;
            const int g1a = l1a >> 4;
            const bool do_aqk = (is_cold == 0 && no_licm_s32(w_lc) < 3);
            const int kn_blk = (w_lc == 2) ? 1 : 0;
            vec4_bf16 q0_lo{}, q0_hi{}, q1_lo{}, q1_hi{};
            __builtin_memcpy(&q0_lo, &lds.main.mat.work8k[0][swiz128_b64_elem_blk4(r1a, 0 * 4 + g1a)], 8u);
            __builtin_memcpy(&q0_hi, &lds.main.mat.work8k[1][swiz128_b64_elem_blk4(r1a, 0 * 4 + g1a)], 8u);
            __builtin_memcpy(&q1_lo, &lds.main.mat.work8k[0][swiz128_b64_elem_blk4(r1a, 1 * 4 + g1a)], 8u);
            __builtin_memcpy(&q1_hi, &lds.main.mat.work8k[1][swiz128_b64_elem_blk4(r1a, 1 * 4 + g1a)], 8u);
            if constexpr (kFastSimple) {
                if (do_aqk) {
                    const std::uint16_t* kn_tile = lds.main.mat.kneg[kn_blk];
#pragma unroll
                    for (int wt = 0; wt < 4; ++wt) {
                        const int k0 = wt * 2;
                        const int k1 = k0 + 1;
                        vec4_bf16 kn0{}, kn1{};
                        __builtin_memcpy(&kn0, &kn_tile[swiz128_blk4(r1a, k0 * 4 + g1a) * 4u], 8u);
                        __builtin_memcpy(&kn1, &kn_tile[swiz128_blk4(r1a, k1 * 4 + g1a) * 4u], 8u);
                        vec4_bf16 h0_b, h1_b;
                        jump_2x_f32x4_to_contig_bf16x4(ht_reg[wt * 2], ht_reg[wt * 2 + 1], r1a, g1a, h0_b, h1_b);
                        vec4_bf16 nq0_lo{}, nq0_hi{}, nq1_lo{}, nq1_hi{};
                        if (wt + 1 < 4) {
                            const int nk0 = (wt + 1) * 2;
                            const int nk1 = nk0 + 1;
                            __builtin_memcpy(&nq0_lo, &lds.main.mat.work8k[0][swiz128_b64_elem_blk4(r1a, nk0 * 4 + g1a)], 8u);
                            __builtin_memcpy(&nq0_hi, &lds.main.mat.work8k[1][swiz128_b64_elem_blk4(r1a, nk0 * 4 + g1a)], 8u);
                            __builtin_memcpy(&nq1_lo, &lds.main.mat.work8k[0][swiz128_b64_elem_blk4(r1a, nk1 * 4 + g1a)], 8u);
                            __builtin_memcpy(&nq1_hi, &lds.main.mat.work8k[1][swiz128_b64_elem_blk4(r1a, nk1 * 4 + g1a)], 8u);
                        }
                        const vec4_bf16 qa0 = (w_lc == 0) ? q0_lo : q0_hi;
                        const vec4_bf16 qa1 = (w_lc == 0) ? q1_lo : q1_hi;
                        oht_lo  = dev::mmac_bf16(h0_b, q0_lo, oht_lo);
                        oht_hi  = dev::mmac_bf16(h0_b, q0_hi, oht_hi);
                        aqk_acc = dev::mmac_bf16(qa0, kn0, aqk_acc);
                        oht_lo  = dev::mmac_bf16(h1_b, q1_lo, oht_lo);
                        oht_hi  = dev::mmac_bf16(h1_b, q1_hi, oht_hi);
                        aqk_acc = dev::mmac_bf16(qa1, kn1, aqk_acc);
                        q0_lo = nq0_lo; q0_hi = nq0_hi;
                        q1_lo = nq1_lo; q1_hi = nq1_hi;
                    }
                } else {
#pragma unroll
                    for (int wt = 0; wt < 4; ++wt) {
                        vec4_bf16 h0_b, h1_b;
                        jump_2x_f32x4_to_contig_bf16x4(ht_reg[wt * 2], ht_reg[wt * 2 + 1], r1a, g1a, h0_b, h1_b);
                        vec4_bf16 nq0_lo{}, nq0_hi{}, nq1_lo{}, nq1_hi{};
                        if (wt + 1 < 4) {
                            const int nk0 = (wt + 1) * 2;
                            const int nk1 = nk0 + 1;
                            __builtin_memcpy(&nq0_lo, &lds.main.mat.work8k[0][swiz128_b64_elem_blk4(r1a, nk0 * 4 + g1a)], 8u);
                            __builtin_memcpy(&nq0_hi, &lds.main.mat.work8k[1][swiz128_b64_elem_blk4(r1a, nk0 * 4 + g1a)], 8u);
                            __builtin_memcpy(&nq1_lo, &lds.main.mat.work8k[0][swiz128_b64_elem_blk4(r1a, nk1 * 4 + g1a)], 8u);
                            __builtin_memcpy(&nq1_hi, &lds.main.mat.work8k[1][swiz128_b64_elem_blk4(r1a, nk1 * 4 + g1a)], 8u);
                        }
                        oht_lo = dev::mmac_bf16(h0_b, q0_lo, oht_lo);
                        oht_hi = dev::mmac_bf16(h0_b, q0_hi, oht_hi);
                        oht_lo = dev::mmac_bf16(h1_b, q1_lo, oht_lo);
                        oht_hi = dev::mmac_bf16(h1_b, q1_hi, oht_hi);
                        q0_lo = nq0_lo; q0_hi = nq0_hi;
                        q1_lo = nq1_lo; q1_hi = nq1_hi;
                    }
                }
            } else {
#pragma unroll
                for (int wt = 0; wt < 4; ++wt) {
                    const int k0 = wt * 2;
                    const int k1 = k0 + 1;
                    vec4_bf16 kn0{}, kn1{};
                    if (do_aqk) {
                        __builtin_memcpy(&kn0, &lds.main.mat.kneg[kn_blk][swiz128_blk4(r1a, k0 * 4 + g1a) * 4u], 8u);
                        __builtin_memcpy(&kn1, &lds.main.mat.kneg[kn_blk][swiz128_blk4(r1a, k1 * 4 + g1a) * 4u], 8u);
                    }
                    vec4_bf16 h0_b, h1_b;
                    jump_2x_f32x4_to_contig_bf16x4(ht_reg[wt * 2], ht_reg[wt * 2 + 1], r1a, g1a, h0_b, h1_b);
                    vec4_bf16 nq0_lo{}, nq0_hi{}, nq1_lo{}, nq1_hi{};
                    if (wt + 1 < 4) {
                        const int nk0 = (wt + 1) * 2;
                        const int nk1 = nk0 + 1;
                        __builtin_memcpy(&nq0_lo, &lds.main.mat.work8k[0][swiz128_b64_elem_blk4(r1a, nk0 * 4 + g1a)], 8u);
                        __builtin_memcpy(&nq0_hi, &lds.main.mat.work8k[1][swiz128_b64_elem_blk4(r1a, nk0 * 4 + g1a)], 8u);
                        __builtin_memcpy(&nq1_lo, &lds.main.mat.work8k[0][swiz128_b64_elem_blk4(r1a, nk1 * 4 + g1a)], 8u);
                        __builtin_memcpy(&nq1_hi, &lds.main.mat.work8k[1][swiz128_b64_elem_blk4(r1a, nk1 * 4 + g1a)], 8u);
                    }
                    oht_lo = dev::mmac_bf16(h0_b, q0_lo, oht_lo);
                    oht_hi = dev::mmac_bf16(h0_b, q0_hi, oht_hi);
                    if (do_aqk) {
                        const vec4_bf16 qa0 = (w_lc == 0) ? q0_lo : q0_hi;
                        aqk_acc = dev::mmac_bf16(qa0, kn0, aqk_acc);
                    }
                    oht_lo = dev::mmac_bf16(h1_b, q1_lo, oht_lo);
                    oht_hi = dev::mmac_bf16(h1_b, q1_hi, oht_hi);
                    if (do_aqk) {
                        const vec4_bf16 qa1 = (w_lc == 0) ? q1_lo : q1_hi;
                        aqk_acc = dev::mmac_bf16(qa1, kn1, aqk_acc);
                    }
                    q0_lo = nq0_lo; q0_hi = nq0_hi;
                    q1_lo = nq1_lo; q1_hi = nq1_hi;
                }
            }
            const float eff_scale_1a = lds_load_f32_uniform(lds.args.eff_scale);
            const vec2_fp32 sc2{eff_scale_1a, eff_scale_1a};
            const vec2_fp32 ol0 = dev::pk_mul_f32(vec2_fp32{oht_lo[0], oht_lo[1]}, sc2);
            const vec2_fp32 ol1 = dev::pk_mul_f32(vec2_fp32{oht_lo[2], oht_lo[3]}, sc2);
            const vec2_fp32 oh0 = dev::pk_mul_f32(vec2_fp32{oht_hi[0], oht_hi[1]}, sc2);
            const vec2_fp32 oh1 = dev::pk_mul_f32(vec2_fp32{oht_hi[2], oht_hi[3]}, sc2);
            oht_lo = vec4_fp32{ol0[0], ol0[1], ol1[0], ol1[1]};
            oht_hi = vec4_fp32{oh0[0], oh0[1], oh1[0], oh1[1]};
        }

        if (is_cold == 0 && no_licm_s32(w_lc) < 3) {
            const float eff_scale_s = lds_load_f32_uniform(lds.args.eff_scale);
            const int l1s = no_licm_i32(l_lc);
            const int r1s = l1s & 15;
            const int g1s = l1s >> 4;
            const unsigned fz_s = fz_blk4(r1s, g1s) * 4u;
            const int rb = (w_lc == 0) ? 0 : 16;
            const int cb = (w_lc == 2) ? 16 : 0;
            const int row_g = rb + r1s;
            const vec4_fp32 aqk_c = dev::mmac_to_contig_f32x4(aqk_acc, r1s, g1s);
            vec4_fp32 masked{};
            const std::uint32_t m_row = dev::mask_gt_i32(valid_rows, row_g);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col_g = cb + g1s * 4 + j;
                const std::uint32_t m_ge = m_row & dev::mask_gt_i32(row_g, col_g - 1);
                masked[j] = dev::f32_mask(m_ge, aqk_c[j] * eff_scale_s);
            }
            const vec4_bf16 aqk_b = dev::pack_f32x4_bf16_rne(masked);
            __builtin_memcpy(&lds.f0.aqk[w_lc][fz_s], &aqk_b, 8u);
        }
        prim::s_barrier();

        // Phase 1b: Write K_b -> work8k + prefetch V + compute Akk
        if constexpr (kFastSimple) {
            const int l1 = no_licm_i32(l_lc);
            const int r_in_4 = l1 >> 4;
            const int blk8 = l1 & 15;
            const int row0 = w_lc * (4 * kIters) + r_in_4;
            __builtin_memcpy(&lds.main.mat.work8k[row0 >> 4][swiz128_elem_blk8(row0 & 15, blk8)], &kb0, 16u);
            if constexpr (kIters == 2) {
                const int row1 = row0 + 4;
                __builtin_memcpy(&lds.main.mat.work8k[row1 >> 4][swiz128_elem_blk8(row1 & 15, blk8)], &kb1, 16u);
            }
        } else {
            const int col4 = t_lc & 31;
            const int r0 = (t_lc >> 5) * kRowsPerSeg;
#pragma unroll
            for (int ir = 0; ir < kRowsPerSeg; ++ir) {
                const int row = r0 + ir;
                __builtin_memcpy(&lds.main.mat.work8k[row >> 4][swiz128_blk4(row & 15, col4) * 4u], &kb_v4[ir], 8u);
            }
        }
        prim::wait_lgkmcnt<0, true>();

        vec4_uint v_pref{0u, 0u, 0u, 0u};
        {
            const int lv = no_licm_i32(l_lc);
            const int row_v = (kWaves == 8) ? (w_lc * 4 + (lv >> 4)) : (w_lc * 8 + (lv >> 3));
            const std::uint32_t blk8_v = static_cast<std::uint32_t>((kWaves == 8) ? (lv & 15) : (lv & 7));
            if (row_v < valid_rows) {
                const std::uint32_t v_off = ((static_cast<std::uint32_t>(row_v) * nvh_u32) << 7) + (blk8_v << 3);
                const std::uint16_t* vp_cur = kFastSimple
                    ? v_chk
                    : (static_cast<const std::uint16_t*>(lds_load_ptr_uniform(lds.args.v_ptr)) + vgo_chk_off);
                v_pref = load_bf16x8_global_u32(vp_cur, v_off);
            }
        }
        prim::sched_barrier();
        if (is_cold == 0) {
            fast_compute_akk_to_lds(lds, valid_rows, t_lc);
        }

        // Unified CKPT_FACTORS_ONLY / CKPT_FULL_WITH_H export
        if constexpr (!kFastSimple) {
            const bool emit_factors = (kWaves == 8) || (lds_load_i32_uniform(lds.v_split_id) == 0);
            void* f0p = lds_load_ptr_uniform(lds.args.saved_factor0_ptr);
            void* f1p = lds_load_ptr_uniform(lds.args.saved_factor1_ptr);
            if (__builtin_expect(emit_factors && (f0p != nullptr || f1p != nullptr) && w_lc < 4, 0)) {
                const int lf = no_licm_i32(l_lc);
                const int rf = lf & 15;
                const int gf = lf >> 4;
                const int rb = (w_lc == 0 || w_lc == 3) ? 0 : 16;
                const int cb = (w_lc == 2 || w_lc == 3) ? 16 : 0;
                const int row_g = rb + rf;
                if (row_g < valid_rows) {
                    const std::int64_t tok0_f = lds_load_i64_uniform(lds.seq_tok_beg) + static_cast<std::int64_t>(lc) * 32LL;
                    const int hv_f = lds_load_i32_uniform(lds.hv_id);
                    const std::int64_t foff =
                        ((tok0_f + row_g) * static_cast<std::int64_t>(nvh_u) + static_cast<std::int64_t>(hv_f)) * 32LL +
                        static_cast<std::int64_t>(cb + gf * 4);
                    vec4_bf16 v0{0u, 0u, 0u, 0u}, v1{0u, 0u, 0u, 0u};
                    if (w_lc < 3) {
                        const unsigned fzf = fz_blk4(rf, gf) * 4u;
                        __builtin_memcpy(&v0, &lds.f0.aqk[w_lc][fzf], 8u);
                        __builtin_memcpy(&v1, &lds.f1.fast.akk[w_lc][fzf], 8u);
                    }
                    if (f0p != nullptr) *dev::as_global_mut<vec4_bf16>(static_cast<std::uint16_t*>(f0p) + foff) = v0;
                    if (f1p != nullptr) *dev::as_global_mut<vec4_bf16>(static_cast<std::uint16_t*>(f1p) + foff) = v1;
                }
            }
        }

        // Phase 2a: W = Akk @ K_b
        {
            const int l2a = no_licm_i32(l_lc);
            const int r2a = l2a & 15;
            const int g2a = l2a >> 4;
            const unsigned fz_2a = fz_blk4(r2a, g2a) * 4u;
            vec4_bf16 akk00{}, akk10{}, akk11{};
            __builtin_memcpy(&akk00, &lds.f1.fast.akk[0][fz_2a], 8u);
            __builtin_memcpy(&akk10, &lds.f1.fast.akk[1][fz_2a], 8u);
            __builtin_memcpy(&akk11, &lds.f1.fast.akk[2][fz_2a], 8u);

            if constexpr (kWaves == 8) {
                const Bf16x8 kb0_r = read_m32x16_swiz128(lds.main.mat.work8k[0], w_lc >> 1, l2a);
                const Bf16x8 kb1_r = read_m32x16_swiz128(lds.main.mat.work8k[1], w_lc >> 1, l2a);
                const vec4_bf16 kb0_s = ((w_lc & 1) == 0) ? kb0_r.b16x4[0] : kb0_r.b16x4[1];
                const vec4_bf16 kb1_s = ((w_lc & 1) == 0) ? kb1_r.b16x4[0] : kb1_r.b16x4[1];
                vec4_fp32 w_hi = dev::mmac_bf16(akk10, kb0_s, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
                const vec4_fp32 w_lo = dev::mmac_bf16(akk00, kb0_s, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
                w_hi = dev::mmac_bf16(akk11, kb1_s, w_hi);
                vec4_bf16 w_lo_b, w_hi_b;
                jump_2x_f32x4_to_contig_bf16x4(w_lo, w_hi, r2a, g2a, w_lo_b, w_hi_b);
                prim::s_barrier();
                const unsigned wo = swiz128_b64_elem_blk4(r2a, w_lc * 4 + g2a);
                __builtin_memcpy(&lds.main.mat.work8k[0][wo], &w_lo_b, 8u);
                __builtin_memcpy(&lds.main.mat.work8k[1][wo], &w_hi_b, 8u);
            } else {
                const Bf16x8 kb0_f = read_m32x16_swiz128(lds.main.mat.work8k[0], w_lc, l2a);
                const Bf16x8 kb1_f = read_m32x16_swiz128(lds.main.mat.work8k[1], w_lc, l2a);
                vec4_bf16 w0_lo_b{}, w0_hi_b{}, w1_lo_b{}, w1_hi_b{};
#pragma unroll 1
                for (int sub = 0; sub < 2; ++sub) {
                    const vec4_bf16 k0_s = (sub == 0) ? kb0_f.b16x4[0] : kb0_f.b16x4[1];
                    const vec4_bf16 k1_s = (sub == 0) ? kb1_f.b16x4[0] : kb1_f.b16x4[1];
                    vec4_fp32 w_hi = dev::mmac_bf16(akk10, k0_s, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
                    const vec4_fp32 w_lo = dev::mmac_bf16(akk00, k0_s, vec4_fp32{0.0F, 0.0F, 0.0F, 0.0F});
                    w_hi = dev::mmac_bf16(akk11, k1_s, w_hi);
                    vec4_bf16 lo_b, hi_b;
                    jump_2x_f32x4_to_contig_bf16x4(w_lo, w_hi, r2a, g2a, lo_b, hi_b);
                    if (sub == 0) { w0_lo_b = lo_b; w0_hi_b = hi_b; }
                    else          { w1_lo_b = lo_b; w1_hi_b = hi_b; }
                }
                prim::s_barrier();
                const unsigned wo0 = swiz128_b64_elem_blk4(r2a, (w_lc * 2) * 4 + g2a);
                const unsigned wo1 = swiz128_b64_elem_blk4(r2a, (w_lc * 2 + 1) * 4 + g2a);
                __builtin_memcpy(&lds.main.mat.work8k[0][wo0], &w0_lo_b, 8u);
                __builtin_memcpy(&lds.main.mat.work8k[1][wo0], &w0_hi_b, 8u);
                __builtin_memcpy(&lds.main.mat.work8k[0][wo1], &w1_lo_b, 8u);
                __builtin_memcpy(&lds.main.mat.work8k[1][wo1], &w1_hi_b, 8u);
            }
            prim::wait_lgkmcnt<0, true>();
        }

        // Phase 2b: WH^T = H^T @ W^T + consume V_pref -> V_b in work8k
        vec4_fp32 wht_lo{0.0F, 0.0F, 0.0F, 0.0F};
        vec4_fp32 wht_hi{0.0F, 0.0F, 0.0F, 0.0F};
        {
            const int l2b = no_licm_i32(l_lc);
            const int r2b = l2b & 15;
            const int g2b = l2b >> 4;
            vec4_bf16 w0_lo{}, w0_hi{}, w1_lo{}, w1_hi{};
            __builtin_memcpy(&w0_lo, &lds.main.mat.work8k[0][swiz128_b64_elem_blk4(r2b, 0 * 4 + g2b)], 8u);
            __builtin_memcpy(&w0_hi, &lds.main.mat.work8k[1][swiz128_b64_elem_blk4(r2b, 0 * 4 + g2b)], 8u);
            __builtin_memcpy(&w1_lo, &lds.main.mat.work8k[0][swiz128_b64_elem_blk4(r2b, 1 * 4 + g2b)], 8u);
            __builtin_memcpy(&w1_hi, &lds.main.mat.work8k[1][swiz128_b64_elem_blk4(r2b, 1 * 4 + g2b)], 8u);
#pragma unroll
            for (int wt = 0; wt < 4; ++wt) {
                vec4_bf16 h0_b, h1_b;
                jump_2x_f32x4_to_contig_bf16x4(ht_reg[wt * 2], ht_reg[wt * 2 + 1], r2b, g2b, h0_b, h1_b);
                vec4_bf16 nw0_lo{}, nw0_hi{}, nw1_lo{}, nw1_hi{};
                if (wt + 1 < 4) {
                    const int nk0 = (wt + 1) * 2;
                    const int nk1 = nk0 + 1;
                    __builtin_memcpy(&nw0_lo, &lds.main.mat.work8k[0][swiz128_b64_elem_blk4(r2b, nk0 * 4 + g2b)], 8u);
                    __builtin_memcpy(&nw0_hi, &lds.main.mat.work8k[1][swiz128_b64_elem_blk4(r2b, nk0 * 4 + g2b)], 8u);
                    __builtin_memcpy(&nw1_lo, &lds.main.mat.work8k[0][swiz128_b64_elem_blk4(r2b, nk1 * 4 + g2b)], 8u);
                    __builtin_memcpy(&nw1_hi, &lds.main.mat.work8k[1][swiz128_b64_elem_blk4(r2b, nk1 * 4 + g2b)], 8u);
                }
                wht_lo = dev::mmac_bf16(h0_b, w0_lo, wht_lo);
                wht_hi = dev::mmac_bf16(h0_b, w0_hi, wht_hi);
                wht_lo = dev::mmac_bf16(h1_b, w1_lo, wht_lo);
                wht_hi = dev::mmac_bf16(h1_b, w1_hi, wht_hi);
                w0_lo = nw0_lo; w0_hi = nw0_hi;
                w1_lo = nw1_lo; w1_hi = nw1_hi;
            }
        }

        prim::sched_barrier();
        {
            const int lv = no_licm_i32(l_lc);
            const int row_v = (kWaves == 8) ? (w_lc * 4 + (lv >> 4)) : (w_lc * 8 + (lv >> 3));
            const int blk8_v = (kWaves == 8) ? (lv & 15) : (lv & 7);
            const float bv = lds.beta[row_v];
            float vf[8];
            unpack_bf16x8_f32(v_pref, vf);
#pragma unroll
            for (int i = 0; i < 8; ++i) vf[i] *= bv;
            const vec4_uint vb_pack = pack_f32x8_bf16_fast(vf);
            prim::s_barrier();
            __builtin_memcpy(
                &lds.main.mat.work8k[row_v >> 4][swiz128_elem_blk8(row_v & 15, blk8_v)],
                &vb_pack, 16u);
            prim::wait_lgkmcnt<0, true>();
        }

        // Phase 3: Y^T = V_b^T @ Akk^T - WH^T; O^T = OH^T + Y^T @ Aqk^T + O store
        vec4_bf16 yt_lo_b, yt_hi_b;
        {
            const int l3 = no_licm_i32(l_lc);
            const int r3 = l3 & 15;
            const int g3 = l3 >> 4;
            const unsigned fz_3 = fz_blk4(r3, g3) * 4u;
            const Bf16x8 vb0 = read_m32x16_swiz128(lds.main.mat.work8k[0], w_lc >> 1, l3);
            const Bf16x8 vb1 = read_m32x16_swiz128(lds.main.mat.work8k[1], w_lc >> 1, l3);
            vec4_bf16 akk00{}, akk10{}, akk11{};
            __builtin_memcpy(&akk00, &lds.f1.fast.akk[0][fz_3], 8u);
            __builtin_memcpy(&akk10, &lds.f1.fast.akk[1][fz_3], 8u);
            __builtin_memcpy(&akk11, &lds.f1.fast.akk[2][fz_3], 8u);
            const vec4_bf16 vbt_lo = ((w_lc & 1) == 0) ? vb0.b16x4[0] : vb0.b16x4[1];
            const vec4_bf16 vbt_hi = ((w_lc & 1) == 0) ? vb1.b16x4[0] : vb1.b16x4[1];

            vec4_fp32 yt_hi = dev::mmac_bf16(
                vbt_lo, akk10, vec4_fp32{-wht_hi[0], -wht_hi[1], -wht_hi[2], -wht_hi[3]});
            const vec4_fp32 yt_lo = dev::mmac_bf16(
                vbt_lo, akk00, vec4_fp32{-wht_lo[0], -wht_lo[1], -wht_lo[2], -wht_lo[3]});
            yt_hi = dev::mmac_bf16(vbt_hi, akk11, yt_hi);

            vec4_bf16 aqk00{}, aqk10{}, aqk11{};
            __builtin_memcpy(&aqk00, &lds.f0.aqk[0][fz_3], 8u);
            __builtin_memcpy(&aqk10, &lds.f0.aqk[1][fz_3], 8u);
            __builtin_memcpy(&aqk11, &lds.f0.aqk[2][fz_3], 8u);
            jump_2x_f32x4_to_contig_bf16x4(yt_lo, yt_hi, r3, g3, yt_lo_b, yt_hi_b);

            oht_hi = dev::mmac_bf16(yt_lo_b, aqk10, oht_hi);
            oht_lo = dev::mmac_bf16(yt_lo_b, aqk00, oht_lo);
            oht_hi = dev::mmac_bf16(yt_hi_b, aqk11, oht_hi);
            vec4_bf16 ot_lo_b, ot_hi_b;
            jump_2x_f32x4_to_contig_bf16x4(oht_lo, oht_hi, r3, g3, ot_lo_b, ot_hi_b);

            const bool is_odd = ((r3 & 1) != 0);
            std::uint32_t o_pair[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const std::uint32_t lo_u = static_cast<std::uint32_t>(ot_lo_b[j]);
                const std::uint32_t hi_u = static_cast<std::uint32_t>(ot_hi_b[j]);
                const std::uint32_t send_u = is_odd ? lo_u : hi_u;
#if defined(__HIP_DEVICE_COMPILE__)
                const std::uint32_t recv_u = static_cast<std::uint32_t>(
                    __builtin_amdgcn_mov_dpp(static_cast<int>(send_u), 0xB1, 15, 15, true));
#else
                const std::uint32_t recv_u = send_u;
#endif
                o_pair[j] = is_odd ? (recv_u | (hi_u << 16)) : (lo_u | (recv_u << 16));
            }
            prim::s_barrier();
            auto* o_lds32 = reinterpret_cast<std::uint32_t*>(&lds.main.mat.work8k[0][0]);
            const int w_swz = w_lc ^ g3 ^ (is_odd ? 2 : 0);
            const int row_base_o = (is_odd ? 16 : 0) + 4 * g3;
            const int col32_o = (w_swz << 3) | (r3 >> 1);
            constexpr int kBV32 = kBV >> 1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o_lds32[(row_base_o + j) * kBV32 + col32_o] = o_pair[j];
            }
            prim::wait_lgkmcnt<0, true>();

            const int lo_idx = no_licm_i32(l_lc);
            const int row_o = (kWaves == 8) ? (w_lc * 4 + (lo_idx >> 4)) : (w_lc * 8 + (lo_idx >> 3));
            const int blk8_o = (kWaves == 8) ? (lo_idx & 15) : (lo_idx & 7);
            const int w_phys = (blk8_o >> 1) ^ ((row_o >> 2) & 3) ^ ((row_o >> 4) << 1);
            const int phys_col = (w_phys << 4) | ((blk8_o & 1) << 3);
            vec4_uint ov{};
            __builtin_memcpy(&ov, &lds.main.mat.work8k[0][0] + row_o * kBV + phys_col, 16u);
            if (row_o < valid_rows) {
                const std::uint32_t o_off =
                    ((static_cast<std::uint32_t>(row_o) * nvh_u32) << 7) +
                    (static_cast<std::uint32_t>(blk8_o) << 3);
                std::uint16_t* op_cur = kFastSimple
                    ? o_chk
                    : (static_cast<std::uint16_t*>(lds_load_ptr_uniform(lds.args.o_ptr)) + vgo_chk_off);
                store_bf16x8_global_stream_u32(op_cur, o_off, ov);
            }
        }

        // Phase 4: Advance pointers + prefetch chunk lc+1 (kFastSimple) + H^T update & decay
        rem_toks -= 32LL;
        const std::size_t qk_step = static_cast<std::size_t>(nqh_u32) << 12;
        const std::size_t vgo_step = static_cast<std::size_t>(nvh_u32) << 12;
        if constexpr (kFastSimple) {
            q_chk += qk_step;
            k_chk += qk_step;
            g_chk += vgo_step;
            v_chk += vgo_step;
            o_chk += vgo_step;
            b16_chk += static_cast<std::size_t>(nvh_u32) << 5;
            if (lc + 1 < num_chunks) {
                const int vr_nxt = no_licm_s32(prim::readfirstlane((rem_toks < 32LL) ? static_cast<int>(rem_toks) : 32));
                issue_fast_prefetch(vr_nxt, w_lc, no_licm_i32(l_lc));
            }
        } else {
            qk_chk_off += static_cast<std::int64_t>(qk_step);
            vgo_chk_off += static_cast<std::int64_t>(vgo_step);
        }
        prim::sched_barrier();

        auto apply_exp2_decay = [&](int g4) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                vec4_fp32 eg0{}, eg1{}, eg2{}, eg3{};
                const int base = half * 64 + g4 * 4;
                __builtin_memcpy(&eg0, &lds.exp2_glast[base +  0], 16u);
                __builtin_memcpy(&eg1, &lds.exp2_glast[base + 16], 16u);
                __builtin_memcpy(&eg2, &lds.exp2_glast[base + 32], 16u);
                __builtin_memcpy(&eg3, &lds.exp2_glast[base + 48], 16u);
                const int k0 = half * 4;
                auto mul4 = [](vec4_fp32 h, vec4_fp32 e) {
                    const vec2_fp32 p0 = dev::pk_mul_f32(vec2_fp32{h[0], h[1]}, vec2_fp32{e[0], e[1]});
                    const vec2_fp32 p1 = dev::pk_mul_f32(vec2_fp32{h[2], h[3]}, vec2_fp32{e[2], e[3]});
                    return vec4_fp32{p0[0], p0[1], p1[0], p1[1]};
                };
                ht_reg[k0 + 0] = mul4(ht_reg[k0 + 0], eg0);
                ht_reg[k0 + 1] = mul4(ht_reg[k0 + 1], eg1);
                ht_reg[k0 + 2] = mul4(ht_reg[k0 + 2], eg2);
                ht_reg[k0 + 3] = mul4(ht_reg[k0 + 3], eg3);
            }
        };

        if (__builtin_expect(is_cold != 0, 0)) {
            apply_exp2_decay(no_licm_i32(l_lc) >> 4);
        }

        {
            const int l4 = no_licm_i32(l_lc);
            Bf16x8 kn0_cur = read_m32x16_swiz128(lds.main.mat.kneg[0], 0, l4);
            Bf16x8 kn1_cur = read_m32x16_swiz128(lds.main.mat.kneg[1], 0, l4);
#pragma unroll
            for (int wt = 0; wt < 4; ++wt) {
                Bf16x8 kn0_nxt{}, kn1_nxt{};
                if (wt + 1 < 4) {
                    kn0_nxt = read_m32x16_swiz128(lds.main.mat.kneg[0], wt + 1, l4);
                    kn1_nxt = read_m32x16_swiz128(lds.main.mat.kneg[1], wt + 1, l4);
                }
                ht_reg[wt * 2]     = dev::mmac_bf16(yt_lo_b, kn0_cur.b16x4[0], ht_reg[wt * 2]);
                ht_reg[wt * 2 + 1] = dev::mmac_bf16(yt_lo_b, kn0_cur.b16x4[1], ht_reg[wt * 2 + 1]);
                ht_reg[wt * 2]     = dev::mmac_bf16(yt_hi_b, kn1_cur.b16x4[0], ht_reg[wt * 2]);
                ht_reg[wt * 2 + 1] = dev::mmac_bf16(yt_hi_b, kn1_cur.b16x4[1], ht_reg[wt * 2 + 1]);
                kn0_cur = kn0_nxt;
                kn1_cur = kn1_nxt;
            }
        }

        if (__builtin_expect(is_cold == 0, 1)) {
            apply_exp2_decay(no_licm_i32(l_lc) >> 4);
        }
        if (t_lc == 0) lds.cold_flag = 0u;
        prim::wait_lgkmcnt<0, true>();
    }

    // Epilogue: store terminal state H_T
    if (lds_load_i32_uniform(lds.epi_write_ht) != 0) {
        const std::uint32_t uf = lds_load_u32_uniform(lds.args.uflags);
        const bool paged_final = (uf & kFwdFlagPagedFinal) != 0u;
        const bool state_v_first = (uf & kFwdFlagStateVFirst) != 0u;
        const int hv = lds_load_i32_uniform(lds.hv_id);
        const int nvh = lds_load_i32_uniform(lds.args.num_value_heads);
        const std::int64_t final_off = paged_final
            ? (lds_load_i64_uniform(lds.epi_slot) * lds_load_i64_uniform(lds.args.state_slot_stride_elems) +
               static_cast<std::int64_t>(hv) * static_cast<std::int64_t>(kStateElems))
            : ((static_cast<std::int64_t>(lds_load_i32_uniform(lds.seq_id)) * static_cast<std::int64_t>(nvh) +
                static_cast<std::int64_t>(hv)) * static_cast<std::int64_t>(kStateElems));
        store_htreg_to_state(ht_reg, lds_load_ptr_uniform(lds.args.final_state_ptr), final_off,
                             (uf & kFwdFlagFinalBf16) != 0u, state_v_first, v_base, wave, r, g);
    }
}

}  // namespace

// ============================================================================
// Public Entrypoints (declared in kda_common_gfx938.h)
// ============================================================================
std::size_t kda_fwd_workspace_bytes(const HcuLaFwdParams* params) noexcept {
    if (params == nullptr || params->topo.num_tokens <= 0) {
        return 0u;
    }
    std::size_t bytes = kda_fwd_internal_varlen_ws_bytes(params);
    const KdaTwoStagePlan ts = plan_kda_two_stage(params);
    if (ts.enabled != 0) {
        bytes += ts.ws_bytes;
    }
    return bytes;
}

std::size_t kda_fwd_cp_cache_bytes(const HcuLaFwdParams* params) noexcept {
    (void)params;
    // Exact 2-Stage Chunk-Parallel retains 0 B cross-layer saved buffers in I3!
    return 0u;
}

HcuLaStatus launch_kda_fwd(const KdaFwdParams& params, hipStream_t stream) {
    const KdaParams& c = params.common;
    if (c.num_tokens <= 0 || c.num_sequences <= 0 || c.num_query_heads <= 0 || c.num_value_heads <= 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
    if (params.q_ptr == nullptr || params.k_ptr == nullptr || params.v_ptr == nullptr ||
        params.beta_ptr == nullptr || params.o_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (c.is_varlen != 0 && params.d_cu_seqlens == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    const bool fuse_raw = c.fuse_raw_gate();
    const bool fuse_proj = fuse_raw && (params.a_log_ptr != nullptr);
    const void* g_in_ptr = (fuse_proj && params.raw_a_ptr != nullptr) ? params.raw_a_ptr : params.decay_g_ptr;
    if (g_in_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const bool raw_bf16 = fuse_proj && (params.raw_a_ptr != nullptr) && (c.gating_input_is_fp32 == 0);

    const bool want_saved_h = (c.ckpt_mode == HCU_LA_CKPT_FULL_WITH_H);
    const std::size_t co_bytes =
        (c.is_varlen != 0 && want_saved_h && params.d_chunk_offsets == nullptr)
            ? align_up(static_cast<std::size_t>(c.num_sequences + 1) * sizeof(std::int64_t))
            : 0u;

    const KdaTwoStagePlan ts = plan_kda_two_stage(params.raw);
    const bool use_two_stage =
        (ts.enabled != 0) &&
        (params.workspace_ptr != nullptr) &&
        (params.workspace_bytes >= co_bytes + ts.ws_bytes);

    if (co_bytes > 0u && (params.workspace_ptr == nullptr || params.workspace_bytes < co_bytes)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    const std::int64_t* chunk_offsets_ptr = params.d_chunk_offsets;
    if (co_bytes > 0u) {
        auto* co_mut = reinterpret_cast<std::int64_t*>(params.workspace_ptr);
        hipLaunchKernelGGL(
            kda_fwd_varlen_chunk_offsets_kernel,
            dim3(1u), dim3(64u), 0u, stream,
            params.d_cu_seqlens, co_mut, c.num_sequences);
        if (hipGetLastError() != hipSuccess) return HCU_LA_STATUS_HIP_ERROR;
        chunk_offsets_ptr = co_mut;
    }

    std::uint32_t uflags = 0u;
    if (c.state_v_first()) uflags |= kFwdFlagStateVFirst;
    if (c.use_qk_l2norm()) uflags |= kFwdFlagUseQkL2Norm;
    if (fuse_raw) uflags |= kFwdFlagFuseRawGate;
    if (fuse_proj) uflags |= kFwdFlagFuseProjAlog;
    if (raw_bf16) uflags |= kFwdFlagRawABf16;
    if (c.dt_bias_is_bf16 != 0) uflags |= kFwdFlagDtBiasBf16;
    if (c.safe_gate()) uflags |= kFwdFlagSafeGate;
    if (c.fuse_beta_sigmoid()) uflags |= kFwdFlagFuseBetaSig;
    if (c.allow_neg_eigval()) uflags |= kFwdFlagAllowNegEig;
    if (c.gating_input_is_fp32 != 0) uflags |= kFwdFlagBetaFp32;
    const bool has_explicit_paged = c.paged_init_state() || c.paged_final_state();
    const bool auto_paged = (!has_explicit_paged) && (params.d_cache_indices != nullptr);
    if (c.paged_init_state() || auto_paged) uflags |= kFwdFlagPagedInit;
    if (c.paged_final_state() || auto_paged) uflags |= kFwdFlagPagedFinal;
    if (c.init_state_bf16()) uflags |= kFwdFlagInitBf16;
    if (c.final_state_bf16()) uflags |= kFwdFlagFinalBf16;
    if (c.cache_indices_is_i64 != 0) uflags |= kFwdFlagCacheIdxI64;
    if (c.is_varlen != 0) uflags |= kFwdFlagIsVarlen;

    const bool want_factors = (c.ckpt_mode != HCU_LA_CKPT_NONE_RECOMPUTE);
    const int per_seq_tokens = (c.is_varlen == 0) ? (c.num_tokens / c.num_sequences) : 0;

    KdaFwdKernelArgs args{};
    args.q_ptr = params.q_ptr;
    args.k_ptr = params.k_ptr;
    args.v_ptr = params.v_ptr;
    args.g_in_ptr = g_in_ptr;
    args.beta_ptr = params.beta_ptr;
    args.initial_state_ptr = params.initial_state_ptr;
    args.a_log_ptr = params.a_log_ptr;
    args.dt_bias_ptr = params.dt_bias_ptr;
    args.d_cu_seqlens = params.d_cu_seqlens;
    args.d_chunk_offsets = chunk_offsets_ptr;
    args.d_cache_indices = params.d_cache_indices;
    args.d_has_initial_state = params.d_has_initial_state;
    args.o_ptr = params.o_ptr;
    args.final_state_ptr = params.final_state_ptr;
    args.saved_factor0_ptr = want_factors ? params.saved_factor0_ptr : nullptr;
    args.saved_factor1_ptr = want_factors ? params.saved_factor1_ptr : nullptr;
    args.saved_h_ptr = want_saved_h ? params.saved_h_ptr : nullptr;
    args.stage1_ws_ptr = use_two_stage
        ? static_cast<void*>(static_cast<std::uint8_t*>(params.workspace_ptr) + co_bytes)
        : nullptr;
    args.state_slot_stride_elems = c.state_slot_stride_elems;
    args.num_state_slots = c.num_state_slots;
    args.num_sequences = c.num_sequences;
    args.per_seq_tokens = per_seq_tokens;
    args.num_query_heads = c.num_query_heads;
    args.num_value_heads = c.num_value_heads;
    args.gva = c.gva;
    args.per_seq_chunks = ts.per_seq_chunks;
    args.uflags = uflags;
    args.eff_scale = c.eff_scale;
    args.l2norm_eps = c.l2norm_eps;
    args.softplus_beta = c.softplus_beta;
    args.inv_softplus_beta = (c.softplus_beta != 0.0F) ? (1.0F / c.softplus_beta) : 1.0F;
    args.softplus_threshold = c.softplus_threshold;
    args.lower_bound = c.lower_bound;

    // Path A: Exact 2-Stage Chunk-Parallel (low/medium B*Hv under AUTO_CP)
    if (use_two_stage) {
        hipLaunchKernelGGL(
            kda_fwd_stage1_prep_kernel,
            dim3(static_cast<unsigned>(c.num_value_heads), static_cast<unsigned>(ts.total_chunks), 1u),
            dim3(512u), 0u, stream, args);
        if (hipGetLastError() != hipSuccess) return HCU_LA_STATUS_HIP_ERROR;

        KdaStage2KernelArgs s2{};
        s2.stage1_ws_ptr = args.stage1_ws_ptr;
        s2.initial_state_ptr = params.initial_state_ptr;
        s2.d_cache_indices = nullptr;
        s2.d_has_initial_state = nullptr;
        s2.o_ptr = params.o_ptr;
        s2.final_state_ptr = params.final_state_ptr;
        s2.state_slot_stride_elems = c.state_slot_stride_elems;
        s2.num_state_slots = c.num_state_slots;
        s2.num_sequences = c.num_sequences;
        s2.per_seq_tokens = per_seq_tokens;
        s2.per_seq_chunks = ts.per_seq_chunks;
        s2.num_value_heads = c.num_value_heads;
        s2.uflags = uflags;
        s2.pad0 = 0u;

        const int bh = c.num_sequences * c.num_value_heads;
        if (bh <= 16) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kda_fwd_stage2_recur_kernel<1>),
                dim3(8u, static_cast<unsigned>(bh), 1u),
                dim3(64u), 0u, stream, s2);
        } else if (bh <= 32) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kda_fwd_stage2_recur_kernel<2>),
                dim3(4u, static_cast<unsigned>(bh), 1u),
                dim3(128u), 0u, stream, s2);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kda_fwd_stage2_recur_kernel<4>),
                dim3(2u, static_cast<unsigned>(bh), 1u),
                dim3(256u), 0u, stream, s2);
        }
        if (hipGetLastError() != hipSuccess) return HCU_LA_STATUS_HIP_ERROR;
        return HCU_LA_STATUS_SUCCESS;
    }

    // Path B: Zero-Workspace Single-Pass Fused Chunk-32 Engine
    const bool use_split_v2 = (c.num_sequences * c.num_value_heads) < 64;
    const bool fast_simple = !fuse_raw && !c.use_qk_l2norm() && !want_saved_h && !want_factors &&
                             !c.fuse_beta_sigmoid() && !c.allow_neg_eigval() &&
                             (c.gating_input_is_fp32 == 0);
    if (use_split_v2) {
        if (fast_simple) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kda_fwd_chunk32_kernel<4, true>),
                dim3(static_cast<unsigned>(c.num_sequences), static_cast<unsigned>(c.num_value_heads), 2u),
                dim3(256u), 0u, stream, args);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kda_fwd_chunk32_kernel<4, false>),
                dim3(static_cast<unsigned>(c.num_sequences), static_cast<unsigned>(c.num_value_heads), 2u),
                dim3(256u), 0u, stream, args);
        }
    } else {
        if (fast_simple) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kda_fwd_chunk32_kernel<8, true>),
                dim3(static_cast<unsigned>(c.num_sequences), static_cast<unsigned>(c.num_value_heads), 1u),
                dim3(512u), 0u, stream, args);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(kda_fwd_chunk32_kernel<8, false>),
                dim3(static_cast<unsigned>(c.num_sequences), static_cast<unsigned>(c.num_value_heads), 1u),
                dim3(512u), 0u, stream, args);
        }
    }
    if (hipGetLastError() != hipSuccess) return HCU_LA_STATUS_HIP_ERROR;
    return HCU_LA_STATUS_SUCCESS;
}

}  // namespace hcu_la::ops::kda::gfx938
