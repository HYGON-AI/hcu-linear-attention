// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Zero-Workspace, Zero-LDS Mamba-2 Recurrent Engine (DECODE T_q=1 & TARGET_VERIFY T_q in [2..16])
// for gfx936 (80 CU) and gfx938 (64 CU).
//
// Supports linear MTP chain & EAGLE tree (`d_parent_token_idx`), `intermediate_states_out_ptr`,
// mixed FP32/BF16 states, K-first & V-first, custom strides, d_skip (1D/2D), z_gate SiLU,
// optional beta, USE_QK_L2NORM, FUSE_RAW_GATE, FUSE_BETA_SIGMOID, ALLOW_NEG_EIGVAL, SAFE_GATE.

#include "ops/mamba2/gfx936-gfx938/mamba2_common_gfx938.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace hcu_la::ops::mamba2::gfx938 {
namespace {

namespace prim = ::flashqla::gfx938::prim;
namespace dev = cprim::dev;

struct Mamba2RecArgs {
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* g_ptr;
    const void* beta_ptr;
    const void* state_in_ptr;
    const float* a_log_ptr;
    const void* dt_bias_ptr;
    const void* raw_a_ptr;
    const void* raw_b_ptr;
    const float* d_skip_ptr;
    const void* z_gate_ptr;
    const void* d_cache_indices;
    const void* d_write_cache_indices;
    const std::uint8_t* d_has_init;
    const std::int32_t* d_parent_token_idx;
    void* o_ptr;
    void* state_out_ptr;
    void* inter_states_out_ptr;

    std::int64_t q_row_stride;
    std::int64_t k_row_stride;
    std::int64_t v_row_stride;
    std::int64_t state_slot_stride;
    std::int64_t num_state_slots;

    int batch_size;
    int tq;
    int nqh;
    int nvh;
    int gva;
    int cache_idx_is_i64;
    int commit_final;
    int dt_bias_is_bf16;
    int gating_fp32;
    int d_skip_per_channel;
    std::uint32_t flags;
    float scale;
    float l2norm_eps;
    float sp_beta;
    float inv_sp_beta;
    float sp_thresh;
    float lower_bound;
};

// Strictly 0 B LDS, 0-readlane, 0-writelane Split-V recurrent kernel:
// Pins all loop-invariant pointers/strides/scalars in idle VGPRs before `for (t)` so all kernarg
// SGPRs die at kernel entry (~36 SGPRs total, 0 SGPR/VGPR spills, 0 scratch).
template <int HeadDimK, int HeadDimV>
__global__ __launch_bounds__(256, 3)
void mamba2_recurrent_gfx938_kernel(Mamba2RecArgs p) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    constexpr int kSplitV = HeadDimV / 32;            // 2 or 4
    constexpr int kKPerLane = HeadDimK / 16;          // 4 or 8
    constexpr int kVPerWave = 8;
    constexpr int kVRounds = 2;

    const int b = prim::readfirstlane(static_cast<int>(blockIdx.y));
    const int hv_sp = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int v_split = hv_sp & (kSplitV - 1);
    const int hv = prim::readfirstlane(hv_sp >> (kSplitV == 4 ? 2 : 1));
    if (b >= p.batch_size || hv >= p.nvh) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int qwave = lane >> 4;
    const int lane16 = lane & 15;
    const int hq = hv / p.gva;
    const int k_base = lane16 * kKPerLane;
    const int v_wave0 = v_split * 32 + wave * kVPerWave;
    const int tq = prim::readfirstlane(p.tq);
    if (tq <= 0) return;

    const std::uint32_t fl = p.flags;
    const std::int64_t rslot = dev::resolve_slot_uniform(
        dev::keep_in_vgpr(p.d_cache_indices), b, p.cache_idx_is_i64);
    const void* widx_ptr = (p.d_write_cache_indices != nullptr)
        ? p.d_write_cache_indices
        : p.d_cache_indices;
    const std::int64_t wslot = dev::resolve_slot_uniform(
        dev::keep_in_vgpr(widx_ptr), b, p.cache_idx_is_i64);
    const bool invalid_read = (p.d_cache_indices != nullptr) && !dev::slot_valid(rslot, p.num_state_slots);
    const bool invalid_write = (widx_ptr != nullptr) && !dev::slot_valid(wslot, p.num_state_slots);

    if (invalid_read || (p.commit_final != 0 && invalid_write)) {
        auto* o_g = dev::gptr_mut<std::uint16_t>(dev::keep_in_vgpr(p.o_ptr));
        const std::int64_t b_v = dev::keep_vgpr_val(static_cast<std::int64_t>(b));
        const std::int64_t nvh_v = dev::keep_vgpr_val(static_cast<std::int64_t>(p.nvh));
        const std::int64_t hv_v = dev::keep_vgpr_val(static_cast<std::int64_t>(hv));
#pragma unroll 1
        for (int t = 0; t < tq; ++t) {
            const std::int64_t o_base = ((b_v * tq + t) * nvh_v + hv_v) * HeadDimV;
            if (lane < kVPerWave) o_g[o_base + v_wave0 + lane] = 0u;
        }
        return;
    }

    const bool has_init = (p.state_in_ptr != nullptr) &&
                          dev::slot_valid(rslot, p.num_state_slots) &&
                          dev::seq_has_init_state(dev::keep_in_vgpr(p.d_has_init), b);

    // Precompute scalar gate terms and pack all boolean config flags into 1 VGPR (`cfg_v`)
    // so zero fields of `p` stay live in SGPRs across the token loop!
    float neg_exp_a = 0.0F;
    float dt_b_pre = 0.0F;
    if ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) {
        const float a_log = fminf(dev::gptr_const<float>(dev::keep_in_vgpr(p.a_log_ptr))[hv], 88.0F);
        neg_exp_a = -dev::hw_exp2(a_log * cprim::kLog2E);
        if (p.dt_bias_ptr != nullptr) {
            const void* db_p = dev::keep_in_vgpr(p.dt_bias_ptr);
            dt_b_pre = (p.dt_bias_is_bf16 != 0)
                ? prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(db_p)[hv])
                : dev::gptr_const<float>(db_p)[hv];
        }
    }
    const void* bsrc_raw = ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u && p.raw_b_ptr != nullptr)
        ? p.raw_b_ptr
        : p.beta_ptr;

    std::uint32_t cfg_bits = 0u;
    if ((fl & HCU_LA_FLAG_STATE_V_FIRST) != 0u)           cfg_bits |= (1u << 0);
    if ((fl & HCU_LA_FLAG_INIT_STATE_BF16) != 0u)         cfg_bits |= (1u << 1);
    if ((fl & HCU_LA_FLAG_FINAL_STATE_BF16) != 0u)        cfg_bits |= (1u << 2);
    if ((fl & HCU_LA_FLAG_INTERMEDIATE_STATE_BF16) != 0u) cfg_bits |= (1u << 3);
    if ((fl & HCU_LA_FLAG_USE_QK_L2NORM) != 0u)           cfg_bits |= (1u << 4);
    if ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u)           cfg_bits |= (1u << 5);
    if ((fl & HCU_LA_FLAG_FUSE_BETA_SIGMOID) != 0u)       cfg_bits |= (1u << 6);
    if ((fl & HCU_LA_FLAG_ALLOW_NEG_EIGVAL) != 0u)        cfg_bits |= (1u << 7);
    if ((fl & HCU_LA_FLAG_SAFE_GATE) != 0u)               cfg_bits |= (1u << 8);
    if (p.gating_fp32 != 0)                               cfg_bits |= (1u << 9);
    if (p.d_skip_per_channel != 0)                        cfg_bits |= (1u << 10);
    if (p.commit_final != 0)                              cfg_bits |= (1u << 11);
    if (has_init)                                         cfg_bits |= (1u << 12);

    const std::uint32_t cfg_v = dev::keep_vgpr_val(cfg_bits);
    const void* q_v = dev::keep_in_vgpr(p.q_ptr);
    const void* k_v = dev::keep_in_vgpr(p.k_ptr);
    const void* v_v = dev::keep_in_vgpr(p.v_ptr);
    const void* g_v = dev::keep_in_vgpr(p.g_ptr);
    const void* ra_v = dev::keep_in_vgpr(p.raw_a_ptr);
    const void* bs_v = dev::keep_in_vgpr(bsrc_raw);
    const float* d_v = dev::keep_in_vgpr(p.d_skip_ptr);
    const void* z_v = dev::keep_in_vgpr(p.z_gate_ptr);
    void* o_v = dev::keep_in_vgpr(p.o_ptr);
    const void* sin_v = dev::keep_in_vgpr(p.state_in_ptr);
    void* sout_v = dev::keep_in_vgpr(p.state_out_ptr);
    void* inter_v = dev::keep_in_vgpr(p.inter_states_out_ptr);
    const std::int32_t* par_v = dev::keep_in_vgpr(p.d_parent_token_idx);

    const std::int64_t q_str_v = dev::keep_vgpr_val(p.q_row_stride);
    const std::int64_t k_str_v = dev::keep_vgpr_val(p.k_row_stride);
    const std::int64_t v_str_v = dev::keep_vgpr_val(p.v_row_stride);
    const std::int64_t init_head_off_v = dev::keep_vgpr_val(
        rslot * p.state_slot_stride + static_cast<std::int64_t>(hv) * HeadDimK * HeadDimV);
    const std::int64_t out_head_off_v = dev::keep_vgpr_val(
        wslot * p.state_slot_stride + static_cast<std::int64_t>(hv) * HeadDimK * HeadDimV);
    const int b_v = dev::no_licm(b);
    const int hv_v = dev::no_licm(hv);
    const int hq_v = dev::no_licm(hq);
    const int nvh_v = dev::no_licm(p.nvh);

    const float scale_v = dev::keep_vgpr_val(p.scale);
    const float eps_v = dev::keep_vgpr_val(p.l2norm_eps);
    const float sp_b_v = dev::keep_vgpr_val(p.sp_beta);
    const float inv_sp_b_v = dev::keep_vgpr_val(p.inv_sp_beta);
    const float sp_th_v = dev::keep_vgpr_val(p.sp_thresh);
    const float lb_v = dev::keep_vgpr_val(p.lower_bound);
    const float neg_exp_a_v = dev::keep_vgpr_val(neg_exp_a);
    const float dt_b_v = dev::keep_vgpr_val(dt_b_pre);

    float h_state[kVRounds][kKPerLane];
    auto load_state_from = [&](const void* base_ptr, std::int64_t head_off, bool is_bf16) {
        const bool vf_flag = (cfg_v & (1u << 0)) != 0u;
        if (prim::readfirstlane(is_bf16 ? 1 : 0) != 0) {
            const auto* bp = dev::gptr_const<std::uint16_t>(base_ptr) + head_off;
#pragma unroll
            for (int vr = 0; vr < kVRounds; ++vr) {
                const int v_idx = dev::no_licm(v_wave0 + vr * 4 + qwave);
#pragma unroll
                for (int ke = 0; ke < kKPerLane; ++ke) {
                    const int k_idx = dev::no_licm(k_base) + ke;
                    const std::int64_t idx = vf_flag
                        ? (static_cast<std::int64_t>(v_idx) * HeadDimK + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * HeadDimV + v_idx);
                    h_state[vr][ke] = prim::bf16_to_f32(bp[idx]);
                    if (ke == 3) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
        } else {
            const auto* fp = dev::gptr_const<float>(base_ptr) + head_off;
#pragma unroll
            for (int vr = 0; vr < kVRounds; ++vr) {
                const int v_idx = dev::no_licm(v_wave0 + vr * 4 + qwave);
#pragma unroll
                for (int ke = 0; ke < kKPerLane; ++ke) {
                    const int k_idx = dev::no_licm(k_base) + ke;
                    const std::int64_t idx = vf_flag
                        ? (static_cast<std::int64_t>(v_idx) * HeadDimK + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * HeadDimV + v_idx);
                    h_state[vr][ke] = fp[idx];
                    if (ke == 3) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
        }
    };
    auto zero_state = [&]() {
#pragma unroll
        for (int vr = 0; vr < kVRounds; ++vr) {
#pragma unroll
            for (int ke = 0; ke < kKPerLane; ++ke) h_state[vr][ke] = 0.0F;
        }
    };

    zero_state();
    int cur_state_tok = -2;
#pragma unroll 1
    for (int t = 0; t < tq; ++t) {
        int parent = t - 1;
        if (par_v != nullptr) {
            const int raw_p = dev::gptr_const<std::int32_t>(par_v)[b_v * tq + t];
            parent = (t == 0 || raw_p < 0) ? -1 : raw_p;
        }
        if (parent != cur_state_tok) {
            if (parent < 0) {
                if ((cfg_v & (1u << 12)) != 0u) {
                    load_state_from(sin_v, init_head_off_v, (cfg_v & (1u << 1)) != 0u);
                } else {
                    zero_state();
                }
            } else if (parent < t && inter_v != nullptr) {
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                const std::int64_t p_off =
                    ((static_cast<std::int64_t>(b_v) * tq + parent) * nvh_v + hv_v) * HeadDimK * HeadDimV;
                load_state_from(inter_v, p_off, (cfg_v & (1u << 3)) != 0u);
            }
        }

        const std::int64_t row_idx = static_cast<std::int64_t>(b_v) * tq + t;
        const std::int64_t gh_off = row_idx * nvh_v + hv_v;
        float g_nat = 0.0F;
        if ((cfg_v & (1u << 5)) != 0u) {
            float raw_x = 0.0F;
            if (ra_v != nullptr) {
                raw_x = ((cfg_v & (1u << 9)) != 0u)
                    ? dev::gptr_const<float>(ra_v)[gh_off]
                    : prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(ra_v)[gh_off]);
            } else {
                raw_x = dev::gptr_const<float>(g_v)[gh_off];
            }
            g_nat = neg_exp_a_v * dev::softplus_f32(raw_x + dt_b_v, sp_b_v, inv_sp_b_v, sp_th_v);
        } else {
            g_nat = dev::gptr_const<float>(g_v)[gh_off];
        }
        if ((cfg_v & (1u << 8)) != 0u && lb_v < 0.0F) {
            g_nat = fmaxf(g_nat, lb_v);
        }
        const float alpha = dev::hw_exp(g_nat);

        float beta_v = 1.0F;
        if (bs_v != nullptr) {
            const bool b_bf16 = ((cfg_v & (1u << 5)) != 0u) && ((cfg_v & (1u << 9)) == 0u);
            beta_v = b_bf16
                ? prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(bs_v)[gh_off])
                : dev::gptr_const<float>(bs_v)[gh_off];
            if ((cfg_v & (1u << 6)) != 0u) beta_v = dev::sigmoid_f32(beta_v);
            if ((cfg_v & (1u << 7)) != 0u) beta_v *= 2.0F;
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

        float vf_cache[kVRounds];
        {
            const auto* k_g = dev::gptr_const<std::uint16_t>(k_v) +
                row_idx * k_str_v + static_cast<std::int64_t>(hq_v) * HeadDimK + dev::no_licm(k_base);
            float k_loc[kKPerLane];
            float k_sq = 0.0F;
#pragma unroll
            for (int ke = 0; ke < kKPerLane; ++ke) {
                const float kf = prim::bf16_to_f32(k_g[ke]);
                k_loc[ke] = kf;
                k_sq = fmaf(kf, kf, k_sq);
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            if ((cfg_v & (1u << 4)) != 0u) {
                const float km = dev::rsqrt_exact(dev::row16_sum_dpp(k_sq) + eps_v);
#pragma unroll
                for (int ke = 0; ke < kKPerLane; ++ke) k_loc[ke] *= km;
            }
            const auto* v_g = dev::gptr_const<std::uint16_t>(v_v) +
                row_idx * v_str_v + static_cast<std::int64_t>(hv_v) * HeadDimV;
#pragma unroll
            for (int vr = 0; vr < kVRounds; ++vr) {
                const int v_idx = dev::no_licm(v_wave0 + vr * 4 + qwave);
                const float vf = prim::bf16_to_f32(v_g[v_idx]);
                vf_cache[vr] = vf;
                const float vt = beta_v * vf;
#pragma unroll
                for (int ke = 0; ke < kKPerLane; ++ke) {
                    h_state[vr][ke] = fmaf(alpha, h_state[vr][ke], k_loc[ke] * vt);
                }
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        }

        {
            const auto* q_g = dev::gptr_const<std::uint16_t>(q_v) +
                row_idx * q_str_v + static_cast<std::int64_t>(hq_v) * HeadDimK + dev::no_licm(k_base);
            float q_loc[kKPerLane];
            float q_sq = 0.0F;
#pragma unroll
            for (int ke = 0; ke < kKPerLane; ++ke) {
                const float qf = prim::bf16_to_f32(q_g[ke]);
                q_loc[ke] = qf;
                q_sq = fmaf(qf, qf, q_sq);
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            float q_mul = scale_v;
            if ((cfg_v & (1u << 4)) != 0u) {
                q_mul *= dev::rsqrt_exact(dev::row16_sum_dpp(q_sq) + eps_v);
            }
#pragma unroll
            for (int ke = 0; ke < kKPerLane; ++ke) q_loc[ke] *= q_mul;

            const std::int64_t o_row_base = (row_idx * nvh_v + hv_v) * HeadDimV;
            auto* o_g = dev::gptr_mut<std::uint16_t>(o_v) + o_row_base;
#pragma unroll
            for (int vr = 0; vr < kVRounds; ++vr) {
                const int v_idx = dev::no_licm(v_wave0 + vr * 4 + qwave);
                float pq = 0.0F;
#pragma unroll
                for (int ke = 0; ke < kKPerLane; ++ke) {
                    pq = fmaf(h_state[vr][ke], q_loc[ke], pq);
                }
                const float y_sum = dev::row16_sum_dpp(pq);
                if (lane16 == 0) {
                    float y = y_sum;
                    if (d_v != nullptr) {
                        const auto* d_g = dev::gptr_const<float>(d_v);
                        const float dsk = ((cfg_v & (1u << 10)) != 0u)
                            ? d_g[static_cast<std::int64_t>(hv_v) * HeadDimV + v_idx]
                            : d_g[hv_v];
                        y = fmaf(dsk, vf_cache[vr], y);
                    }
                    if (z_v != nullptr) {
                        const auto* z_g = dev::gptr_const<std::uint16_t>(z_v);
                        y *= dev::silu_f32(prim::bf16_to_f32(z_g[o_row_base + v_idx]));
                    }
                    o_g[v_idx] = prim::f32_to_bf16_fast(y);
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
        }

        if (inter_v != nullptr) {
            const std::int64_t inter_off = (row_idx * nvh_v + hv_v) * HeadDimK * HeadDimV;
            const bool vf_flag = (cfg_v & (1u << 0)) != 0u;
            if (prim::readfirstlane(((cfg_v & (1u << 3)) != 0u) ? 1 : 0) != 0) {
                auto* ibp = dev::gptr_mut<std::uint16_t>(inter_v) + inter_off;
#pragma unroll
                for (int vr = 0; vr < kVRounds; ++vr) {
                    const int v_idx = dev::no_licm(v_wave0 + vr * 4 + qwave);
#pragma unroll
                    for (int ke = 0; ke < kKPerLane; ++ke) {
                        const int k_idx = dev::no_licm(k_base) + ke;
                        const std::int64_t idx = vf_flag
                            ? (static_cast<std::int64_t>(v_idx) * HeadDimK + k_idx)
                            : (static_cast<std::int64_t>(k_idx) * HeadDimV + v_idx);
                        ibp[idx] = prim::f32_to_bf16_fast(h_state[vr][ke]);
                        if (ke == 3) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                    }
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                }
            } else {
                auto* ifp = dev::gptr_mut<float>(inter_v) + inter_off;
#pragma unroll
                for (int vr = 0; vr < kVRounds; ++vr) {
                    const int v_idx = dev::no_licm(v_wave0 + vr * 4 + qwave);
#pragma unroll
                    for (int ke = 0; ke < kKPerLane; ++ke) {
                        const int k_idx = dev::no_licm(k_base) + ke;
                        const std::int64_t idx = vf_flag
                            ? (static_cast<std::int64_t>(v_idx) * HeadDimK + k_idx)
                            : (static_cast<std::int64_t>(k_idx) * HeadDimV + v_idx);
                        ifp[idx] = h_state[vr][ke];
                        if (ke == 3) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                    }
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                }
            }
        }
        cur_state_tok = t;
    }

    if ((cfg_v & (1u << 11)) != 0u && sout_v != nullptr) {
        const bool vf_flag = (cfg_v & (1u << 0)) != 0u;
        if (prim::readfirstlane(((cfg_v & (1u << 2)) != 0u) ? 1 : 0) != 0) {
            auto* obp = dev::gptr_mut<std::uint16_t>(sout_v) + out_head_off_v;
#pragma unroll
            for (int vr = 0; vr < kVRounds; ++vr) {
                const int v_idx = dev::no_licm(v_wave0 + vr * 4 + qwave);
#pragma unroll
                for (int ke = 0; ke < kKPerLane; ++ke) {
                    const int k_idx = dev::no_licm(k_base) + ke;
                    const std::int64_t idx = vf_flag
                        ? (static_cast<std::int64_t>(v_idx) * HeadDimK + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * HeadDimV + v_idx);
                    obp[idx] = prim::f32_to_bf16_fast(h_state[vr][ke]);
                    if (ke == 3) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
        } else {
            auto* ofp = dev::gptr_mut<float>(sout_v) + out_head_off_v;
#pragma unroll
            for (int vr = 0; vr < kVRounds; ++vr) {
                const int v_idx = dev::no_licm(v_wave0 + vr * 4 + qwave);
#pragma unroll
                for (int ke = 0; ke < kKPerLane; ++ke) {
                    const int k_idx = dev::no_licm(k_base) + ke;
                    const std::int64_t idx = vf_flag
                        ? (static_cast<std::int64_t>(v_idx) * HeadDimK + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * HeadDimV + v_idx);
                    ofp[idx] = h_state[vr][ke];
                    if (ke == 3) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
        }
    }
#else
    (void)p;
#endif
}

}  // namespace

HcuLaStatus launch_mamba2_recurrent(const HcuLaRecurrentParams* p, hipStream_t stream) {
    if (p == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const int dk = p->head_dim_k;
    const int dv = p->head_dim_v;
    if ((dk != 64 && dk != 128) || (dv != 64 && dv != 128) || p->householder_steps != 1) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }

    Mamba2RecArgs args{};
    args.q_ptr = p->q_ptr;
    args.k_ptr = p->k_ptr;
    args.v_ptr = p->v_ptr;
    args.g_ptr = p->decay_g_ptr;
    args.beta_ptr = p->beta_ptr;
    args.state_in_ptr = p->state_in_ptr;
    args.a_log_ptr = p->fusion.a_log_ptr;
    args.dt_bias_ptr = p->fusion.dt_bias_ptr;
    args.raw_a_ptr = p->fusion.raw_a_ptr;
    args.raw_b_ptr = p->fusion.raw_b_ptr;
    args.d_skip_ptr = static_cast<const float*>(p->fusion.d_skip_ptr);
    args.z_gate_ptr = p->fusion.z_gate_ptr;
    args.d_cache_indices = p->d_cache_indices;
    args.d_write_cache_indices = p->d_write_cache_indices;
    args.d_has_init = p->d_has_initial_state;
    args.d_parent_token_idx = p->d_parent_token_idx;
    args.o_ptr = p->o_ptr;
    args.state_out_ptr = p->state_out_ptr;
    args.inter_states_out_ptr = p->intermediate_states_out_ptr;

    const std::int64_t min_qk = static_cast<std::int64_t>(p->num_query_heads) * dk;
    const std::int64_t min_v = static_cast<std::int64_t>(p->num_value_heads) * dv;
    const std::int64_t min_slot = static_cast<std::int64_t>(p->num_value_heads) * dk * dv;
    args.q_row_stride = (p->q_row_stride_elems > 0) ? p->q_row_stride_elems : min_qk;
    args.k_row_stride = (p->k_row_stride_elems > 0) ? p->k_row_stride_elems : min_qk;
    args.v_row_stride = (p->v_row_stride_elems > 0) ? p->v_row_stride_elems : min_v;
    args.state_slot_stride = (p->state_slot_stride_elems > 0) ? p->state_slot_stride_elems : min_slot;
    args.num_state_slots = p->num_state_slots;

    args.batch_size = p->batch_size;
    args.tq = p->query_tokens_per_seq;
    args.nqh = p->num_query_heads;
    args.nvh = p->num_value_heads;
    args.gva = p->num_value_heads / p->num_query_heads;
    args.cache_idx_is_i64 = p->cache_indices_is_i64;
    args.commit_final = p->commit_final_to_pool;
    args.dt_bias_is_bf16 = p->fusion.dt_bias_is_bf16;
    args.gating_fp32 = p->fusion.gating_input_is_fp32;
    args.d_skip_per_channel = p->fusion.d_skip_per_channel;
    args.flags = p->flags;
    args.scale = cprim::resolve_scale(p->fusion.scale, p->flags, dk);
    args.l2norm_eps = p->fusion.l2norm_eps;
    args.sp_beta = (p->fusion.softplus_beta > 0.0F) ? p->fusion.softplus_beta : 1.0F;
    args.inv_sp_beta = 1.0F / args.sp_beta;
    args.sp_thresh = p->fusion.softplus_threshold;
    args.lower_bound = p->fusion.lower_bound;

    const unsigned split_v = static_cast<unsigned>(dv / 32);
    const dim3 grid(static_cast<unsigned>(p->num_value_heads) * split_v,
                    static_cast<unsigned>(p->batch_size));
    const dim3 block(256u);
    if (dk == 64 && dv == 64) {
        hipLaunchKernelGGL((mamba2_recurrent_gfx938_kernel<64, 64>), grid, block, 0, stream, args);
    } else if (dk == 64 && dv == 128) {
        hipLaunchKernelGGL((mamba2_recurrent_gfx938_kernel<64, 128>), grid, block, 0, stream, args);
    } else if (dk == 128 && dv == 64) {
        hipLaunchKernelGGL((mamba2_recurrent_gfx938_kernel<128, 64>), grid, block, 0, stream, args);
    } else {
        hipLaunchKernelGGL((mamba2_recurrent_gfx938_kernel<128, 128>), grid, block, 0, stream, args);
    }
    return (hipGetLastError() == hipSuccess) ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_HIP_ERROR;
}

}  // namespace hcu_la::ops::mamba2::gfx938
