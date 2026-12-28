// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Zero-Workspace, Zero-LDS GDN-2 Recurrent Engine (DECODE T_q=1 & TARGET_VERIFY T_q in [2..16])
// for gfx936 (80 CU) and gfx938 (64 CU).
//
// Supports linear MTP chain & EAGLE tree (`d_parent_token_idx`), `intermediate_states_out_ptr`,
// mixed FP32/BF16 states, K-first & V-first, custom strides, channel-wise g/beta/write_w,
// USE_QK_L2NORM, FUSE_RAW_GATE, FUSE_BETA_SIGMOID, ALLOW_NEG_EIGVAL, and kkt_frob SAFE_GATE.

#include "ops/gdn2/gfx936-gfx938/gdn2_common_gfx938.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace hcu_la::ops::gdn2::gfx938 {
namespace {

namespace prim = ::flashqla::gfx938::prim;
namespace dev = cprim::dev;

struct Gdn2RecArgs {
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* g_ptr;
    const void* beta_ptr;
    const float* write_w_ptr;
    const void* state_in_ptr;
    const float* a_log_ptr;
    const void* dt_bias_ptr;
    const void* raw_a_ptr;
    const void* raw_b_ptr;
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
    std::uint32_t flags;
    float scale;
    float l2norm_eps;
    float sp_beta;
    float inv_sp_beta;
    float sp_thresh;
    float lower_bound;
};

__global__ __launch_bounds__(256, 3)
void gdn2_recurrent_gfx938_kernel(Gdn2RecArgs p) {
#if defined(__gfx936__) || defined(__gfx938__)
#pragma clang fp contract(off)
    constexpr int kKPerLane = 8;
    constexpr int kVPerWave = 8;
    constexpr int kVRounds = 2;

    const int b = prim::readfirstlane(static_cast<int>(blockIdx.y));
    const int hv_sp = prim::readfirstlane(static_cast<int>(blockIdx.x));
    const int v_split = hv_sp & 3;
    const int hv = prim::readfirstlane(hv_sp >> 2);
    if (b >= p.batch_size || hv >= p.nvh) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int qwave = lane >> 4;
    const int lane16 = lane & 15;
    const int hq = hv / p.gva;
    const int tq = prim::readfirstlane(p.tq);
    if (tq <= 0) return;
    const int k_base = lane16 * kKPerLane;
    const int v_wave0 = v_split * 32 + wave * kVPerWave;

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
            const std::int64_t o_base = ((b_v * tq + t) * nvh_v + hv_v) * 128;
            if (lane < kVPerWave) o_g[o_base + v_wave0 + lane] = 0u;
        }
        return;
    }

    const bool has_init = (p.state_in_ptr != nullptr) &&
                          dev::slot_valid(rslot, p.num_state_slots) &&
                          dev::seq_has_init_state(dev::keep_in_vgpr(p.d_has_init), b);

    float neg_exp_a = 0.0F;
    if ((fl & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) {
        const float al = fminf(dev::gptr_const<float>(dev::keep_in_vgpr(p.a_log_ptr))[hv], 88.0F);
        neg_exp_a = -dev::hw_exp2(al * cprim::kLog2E);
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
    if (p.dt_bias_is_bf16 != 0)                           cfg_bits |= (1u << 10);
    if (p.commit_final != 0)                              cfg_bits |= (1u << 11);
    if (has_init)                                         cfg_bits |= (1u << 12);

    const std::uint32_t cfg_v = dev::keep_vgpr_val(cfg_bits);
    const void* q_v = dev::keep_in_vgpr(p.q_ptr);
    const void* k_v = dev::keep_in_vgpr(p.k_ptr);
    const void* v_v = dev::keep_in_vgpr(p.v_ptr);
    const void* g_v = dev::keep_in_vgpr(p.g_ptr);
    const float* w_v = dev::keep_in_vgpr(p.write_w_ptr);
    const void* ra_v = dev::keep_in_vgpr(p.raw_a_ptr);
    const void* db_v = dev::keep_in_vgpr(p.dt_bias_ptr);
    const void* bs_v = dev::keep_in_vgpr(bsrc_raw);
    void* o_v = dev::keep_in_vgpr(p.o_ptr);
    const void* sin_v = dev::keep_in_vgpr(p.state_in_ptr);
    void* sout_v = dev::keep_in_vgpr(p.state_out_ptr);
    void* inter_v = dev::keep_in_vgpr(p.inter_states_out_ptr);
    const std::int32_t* par_v = dev::keep_in_vgpr(p.d_parent_token_idx);

    const std::int64_t q_str_v = dev::keep_vgpr_val(p.q_row_stride);
    const std::int64_t k_str_v = dev::keep_vgpr_val(p.k_row_stride);
    const std::int64_t v_str_v = dev::keep_vgpr_val(p.v_row_stride);
    const std::int64_t init_head_off_v = dev::keep_vgpr_val(
        rslot * p.state_slot_stride + static_cast<std::int64_t>(hv) * 16384LL);
    const std::int64_t out_head_off_v = dev::keep_vgpr_val(
        wslot * p.state_slot_stride + static_cast<std::int64_t>(hv) * 16384LL);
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
                        ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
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
                        ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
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
                if ((cfg_v & (1u << 12)) != 0u) load_state_from(sin_v, init_head_off_v, (cfg_v & (1u << 1)) != 0u);
                else zero_state();
            } else if (parent < t && inter_v != nullptr) {
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                const std::int64_t p_off =
                    ((static_cast<std::int64_t>(b_v) * tq + parent) * nvh_v + hv_v) * 16384LL;
                load_state_from(inter_v, p_off, (cfg_v & (1u << 3)) != 0u);
            }
        }

        const std::int64_t row_idx = static_cast<std::int64_t>(b_v) * tq + t;
        const std::int64_t wo_row_base = (row_idx * nvh_v + hv_v) * 128;

        // Phase 1: Load & normalize K, decay h_state in-place, apply kkt_frob SAFE_GATE + delta update (then k_loc & b_eff_k die!)
        {
            const auto* k_g = dev::gptr_const<std::uint16_t>(k_v) +
                row_idx * k_str_v + static_cast<std::int64_t>(hq_v) * 128 + dev::no_licm(k_base);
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

            const bool b_bf16 = ((cfg_v & (1u << 5)) != 0u) && ((cfg_v & (1u << 9)) == 0u);
            float b_eff_k[kKPerLane];
            float s_frob_part = 0.0F;
#pragma unroll
            for (int ke = 0; ke < kKPerLane; ++ke) {
                const int k_ch = dev::no_licm(k_base) + ke;
                const std::int64_t ch_off = wo_row_base + k_ch;
                float g_nat = 0.0F;
                if ((cfg_v & (1u << 5)) != 0u) {
                    float rx = (ra_v != nullptr)
                        ? (((cfg_v & (1u << 9)) != 0u)
                            ? dev::gptr_const<float>(ra_v)[ch_off]
                            : prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(ra_v)[ch_off]))
                        : dev::gptr_const<float>(g_v)[ch_off];
                    float dt_b = 0.0F;
                    if (db_v != nullptr) {
                        const std::int64_t doff = static_cast<std::int64_t>(hv_v) * 128 + k_ch;
                        dt_b = ((cfg_v & (1u << 10)) != 0u)
                            ? prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(db_v)[doff])
                            : dev::gptr_const<float>(db_v)[doff];
                    }
                    g_nat = neg_exp_a_v * dev::softplus_f32(rx + dt_b, sp_b_v, inv_sp_b_v, sp_th_v);
                } else {
                    g_nat = dev::gptr_const<float>(g_v)[ch_off];
                }
                if ((cfg_v & (1u << 8)) != 0u && lb_v < 0.0F) g_nat = fmaxf(g_nat, lb_v);
                const float alpha = dev::hw_exp(g_nat);
                h_state[0][ke] *= alpha;
                h_state[1][ke] *= alpha;

                float bv = b_bf16
                    ? prim::bf16_to_f32(dev::gptr_const<std::uint16_t>(bs_v)[ch_off])
                    : dev::gptr_const<float>(bs_v)[ch_off];
                if ((cfg_v & (1u << 6)) != 0u) bv = dev::sigmoid_f32(bv);
                if ((cfg_v & (1u << 7)) != 0u) bv *= 2.0F;
                b_eff_k[ke] = bv;
                s_frob_part = fmaf(bv, k_loc[ke] * k_loc[ke], s_frob_part);
                if ((ke & 1) == 1) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }

            float alpha_frob = 1.0F;
            if ((cfg_v & (1u << 8)) != 0u) {
                const float sf = dev::row16_sum_dpp(s_frob_part);
                const float tau_frob = ((cfg_v & (1u << 7)) != 0u) ? 2.0F : 1.0F;
                if (sf > tau_frob) alpha_frob = tau_frob * dev::rcp_exact(sf);
            }
#pragma unroll
            for (int ke = 0; ke < kKPerLane; ++ke) {
                b_eff_k[ke] = (alpha_frob * b_eff_k[ke]) * k_loc[ke];
            }

            const auto* v_g = dev::gptr_const<std::uint16_t>(v_v) +
                row_idx * v_str_v + static_cast<std::int64_t>(hv_v) * 128;
            const auto* w_g = dev::gptr_const<float>(w_v) + wo_row_base;
#pragma unroll
            for (int vr = 0; vr < kVRounds; ++vr) {
                const int v_idx = dev::no_licm(v_wave0 + vr * 4 + qwave);
                float pk = 0.0F;
#pragma unroll
                for (int ke = 0; ke < kKPerLane; ++ke) {
                    pk = fmaf(h_state[vr][ke], b_eff_k[ke], pk);
                }
                const float u_val = dev::row16_sum_dpp(pk);
                float wv = w_g[v_idx];
                if ((cfg_v & (1u << 6)) != 0u) wv = dev::sigmoid_f32(wv);
                const float delta = wv * prim::bf16_to_f32(v_g[v_idx]) - u_val;
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#pragma unroll
                for (int ke = 0; ke < kKPerLane; ++ke) {
                    h_state[vr][ke] = fmaf(k_loc[ke], delta, h_state[vr][ke]);
                }
            }
        }

        // Phase 2: Load & normalize Q -> emit O
        {
            const auto* q_g = dev::gptr_const<std::uint16_t>(q_v) +
                row_idx * q_str_v + static_cast<std::int64_t>(hq_v) * 128 + dev::no_licm(k_base);
            float q_loc[kKPerLane];
            float q_sq = 0.0F;
#pragma unroll
            for (int ke = 0; ke < kKPerLane; ++ke) {
                const float qf = prim::bf16_to_f32(q_g[ke]);
                q_loc[ke] = qf;
                q_sq = fmaf(qf, qf, q_sq);
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            float qm = scale_v;
            if ((cfg_v & (1u << 4)) != 0u) {
                qm *= dev::rsqrt_exact(dev::row16_sum_dpp(q_sq) + eps_v);
            }
#pragma unroll
            for (int ke = 0; ke < kKPerLane; ++ke) q_loc[ke] *= qm;

            auto* o_g = dev::gptr_mut<std::uint16_t>(o_v) + wo_row_base;
#pragma unroll
            for (int vr = 0; vr < kVRounds; ++vr) {
                const int v_idx = dev::no_licm(v_wave0 + vr * 4 + qwave);
                float pq = 0.0F;
#pragma unroll
                for (int ke = 0; ke < kKPerLane; ++ke) {
                    pq = fmaf(h_state[vr][ke], q_loc[ke], pq);
                }
                const float y = dev::row16_sum_dpp(pq);
                if (lane16 == 0) {
                    o_g[v_idx] = prim::f32_to_bf16_fast(y);
                }
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        }

        if (inter_v != nullptr) {
            const std::int64_t inter_off = (row_idx * nvh_v + hv_v) * 16384LL;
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
                            ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                            : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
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
                            ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                            : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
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
                        ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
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
                        ? (static_cast<std::int64_t>(v_idx) * 128 + k_idx)
                        : (static_cast<std::int64_t>(k_idx) * 128 + v_idx);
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

HcuLaStatus launch_gdn2_recurrent(const HcuLaRecurrentParams* p, hipStream_t stream) {
    if (p == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (p->head_dim_k != 128 || p->head_dim_v != 128 || p->householder_steps != 1 || p->write_w_ptr == nullptr) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }

    Gdn2RecArgs args{};
    args.q_ptr = p->q_ptr;
    args.k_ptr = p->k_ptr;
    args.v_ptr = p->v_ptr;
    args.g_ptr = p->decay_g_ptr;
    args.beta_ptr = p->beta_ptr;
    args.write_w_ptr = static_cast<const float*>(p->write_w_ptr);
    args.state_in_ptr = p->state_in_ptr;
    args.a_log_ptr = p->fusion.a_log_ptr;
    args.dt_bias_ptr = p->fusion.dt_bias_ptr;
    args.raw_a_ptr = p->fusion.raw_a_ptr;
    args.raw_b_ptr = p->fusion.raw_b_ptr;
    args.d_cache_indices = p->d_cache_indices;
    args.d_write_cache_indices = p->d_write_cache_indices;
    args.d_has_init = p->d_has_initial_state;
    args.d_parent_token_idx = p->d_parent_token_idx;
    args.o_ptr = p->o_ptr;
    args.state_out_ptr = p->state_out_ptr;
    args.inter_states_out_ptr = p->intermediate_states_out_ptr;

    const std::int64_t min_qk = static_cast<std::int64_t>(p->num_query_heads) * 128;
    const std::int64_t min_v = static_cast<std::int64_t>(p->num_value_heads) * 128;
    const std::int64_t min_slot = static_cast<std::int64_t>(p->num_value_heads) * 16384LL;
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
    args.flags = p->flags;
    args.scale = cprim::resolve_scale(p->fusion.scale, p->flags, 128);
    args.l2norm_eps = p->fusion.l2norm_eps;
    args.sp_beta = (p->fusion.softplus_beta > 0.0F) ? p->fusion.softplus_beta : 1.0F;
    args.inv_sp_beta = 1.0F / args.sp_beta;
    args.sp_thresh = p->fusion.softplus_threshold;
    args.lower_bound = p->fusion.lower_bound;

    const dim3 grid(static_cast<unsigned>(p->num_value_heads) * 4u,
                    static_cast<unsigned>(p->batch_size));
    hipLaunchKernelGGL(gdn2_recurrent_gfx938_kernel, grid, dim3(256u), 0, stream, args);
    return (hipGetLastError() == hipSuccess) ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_HIP_ERROR;
}

}  // namespace hcu_la::ops::gdn2::gfx938
