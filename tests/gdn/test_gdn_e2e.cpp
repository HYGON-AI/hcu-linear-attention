// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Standalone Torch-free GDN verification & Roofline benchmark driver.

#include "ops/gdn/gfx936-gfx938/gdn_internal_api.h"
#include "common/token_anchor.h"

#ifndef FLASHQLA_MLS_ALIGN_BYTES
#define FLASHQLA_MLS_ALIGN_BYTES 16u
#endif

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void check_hip(hipError_t st, const char* msg) {
    if (st != hipSuccess) {
        std::fprintf(stderr, "HIP FAIL (%s): %s\n", msg, hipGetErrorString(st));
        std::exit(1);
    }
}

std::uint16_t f32_to_bf16_rne(float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

struct GuardedDevBuf {
    unsigned char* raw = nullptr;
    std::size_t payload_bytes = 0;
    static constexpr std::size_t kGuard = 4096;

    void allocate(std::size_t n, const void* init_host = nullptr) {
        payload_bytes = n;
        const std::size_t total = n + 2 * kGuard;
        std::vector<unsigned char> host(total, 0x5Au);
        if (init_host && n > 0) {
            std::memcpy(host.data() + kGuard, init_host, n);
        } else if (n > 0) {
            std::memset(host.data() + kGuard, 0xFF, n);
        }
        check_hip(hipMalloc(reinterpret_cast<void**>(&raw), total), "hipMalloc");
        check_hip(hipMemcpy(raw, host.data(), total, hipMemcpyHostToDevice), "hipMemcpy H2D");
    }

    void poison_payload() {
        if (payload_bytes > 0) {
            check_hip(hipMemset(raw + kGuard, 0xFF, payload_bytes), "hipMemset poison");
        }
    }

    void* ptr() const { return raw ? (raw + kGuard) : nullptr; }

    std::vector<unsigned char> readback_and_verify_guards(const char* name) const {
        const std::size_t total = payload_bytes + 2 * kGuard;
        std::vector<unsigned char> host(total);
        check_hip(hipMemcpy(host.data(), raw, total, hipMemcpyDeviceToHost), "hipMemcpy D2H");
        for (std::size_t i = 0; i < kGuard; ++i) {
            if (host[i] != 0x5Au || host[kGuard + payload_bytes + i] != 0x5Au) {
                std::fprintf(stderr, "GUARD CORRUPTION in %s at byte %zu\n", name, i);
                std::exit(1);
            }
        }
        return std::vector<unsigned char>(host.begin() + kGuard, host.begin() + kGuard + payload_bytes);
    }

    ~GuardedDevBuf() {
        if (raw) (void)hipFree(raw);
    }
};

double rel_l2_bf16(const std::vector<unsigned char>& wire, const std::vector<double>& ref) {
    check(wire.size() == ref.size() * 2, "bf16 wire size");
    const auto* u16 = reinterpret_cast<const std::uint16_t*>(wire.data());
    double err2 = 0.0, ref2 = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double got = gdn_token::bf16_bits_to_f64(u16[i]);
        if (!std::isfinite(got)) {
            std::fprintf(stderr, "NON-FINITE bf16 at idx=%zu bits=0x%04x\n", i, unsigned(u16[i]));
        }
        check(std::isfinite(got), "non-finite bf16 output");
        const double d = got - ref[i];
        err2 += d * d;
        ref2 += ref[i] * ref[i];
    }
    return ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
}

double rel_l2_fp32(const std::vector<unsigned char>& wire, const std::vector<double>& ref) {
    check(wire.size() == ref.size() * 4, "fp32 wire size");
    const auto* f32 = reinterpret_cast<const float*>(wire.data());
    double err2 = 0.0, ref2 = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double got = static_cast<double>(f32[i]);
        if (!std::isfinite(got)) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &f32[i], 4);
            std::fprintf(stderr, "NON-FINITE fp32 at idx=%zu bits=0x%08x\n", i, bits);
        }
        check(std::isfinite(got), "non-finite fp32 output");
        const double d = got - ref[i];
        err2 += d * d;
        ref2 += ref[i] * ref[i];
    }
    return ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
}

size_t query_cp_cache_bytes(const FlashQlaFwdParams& p) {
    return flash_qla_cp_cache_bytes(
        p.batch_size, p.num_tokens, p.num_sequences, p.total_chunks,
        p.is_varlen, p.num_query_heads, p.num_value_heads, p.state_v_first,
        p.persistent_blocks, p.auto_cp, p.num_xcds);
}

void run_api_checks() {
    check(flash_qla_fwd_validate(nullptr) == FLASH_QLA_STATUS_INVALID_VALUE, "fwd null");
    check(flash_qla_bwd_validate(nullptr) == FLASH_QLA_STATUS_INVALID_VALUE, "bwd null");

    FlashQlaFwdParams fp{};
    flash_qla_fwd_params_init(&fp);
    check(fp.scale == 1.0F && fp.auto_cp == 0 && fp.num_xcds == 0, "fwd init defaults");
    check(flash_qla_fwd_validate(&fp) == FLASH_QLA_STATUS_INVALID_VALUE, "fwd empty invalid");

    FlashQlaBwdParams bp{};
    flash_qla_bwd_params_init(&bp);
    check(bp.scale == 1.0F && bp.auto_cp == 0 && bp.num_xcds == 0, "bwd init defaults");
    check(flash_qla_bwd_workspace_bytes(&bp) == 0, "bwd empty ws 0");

    bp.batch_size = 1;
    bp.num_tokens = 128;
    bp.num_sequences = 1;
    bp.num_query_heads = 1;
    bp.num_value_heads = 4;
    bp.total_chunks = 4;
    bp.is_varlen = 1;
    bp.state_v_first = 1;
    bp.has_initial_state = 1;
    bp.has_dht = 1;
    bp.persistent_blocks = 4;
    bp.scale = 0.088388346F;
    const size_t ws_bytes = flash_qla_bwd_workspace_bytes(&bp);
    check(ws_bytes > 0 && (ws_bytes % 256) == 0, "bwd workspace aligned > 0");

    bp.num_tokens = 1024;
    bp.total_chunks = 32;
    bp.auto_cp = 1;
    bp.persistent_blocks = 16;
    const size_t cp_ws_bytes = flash_qla_bwd_workspace_bytes(&bp);
    check(cp_ws_bytes > ws_bytes && (cp_ws_bytes % 256) == 0, "bwd autocp workspace > non-cp");

    alignas(256) unsigned char dummy[512]{};
    auto mock_ptr = [](std::size_t slot) -> unsigned char* {
        return reinterpret_cast<unsigned char*>((slot + 1u) << 30);
    };
    check(flash_qla_bwd_bind_workspace(&bp, mock_ptr(30) + 8, cp_ws_bytes) == FLASH_QLA_STATUS_INVALID_VALUE,
          "bwd unaligned workspace rejected");
    {
        // Build a fully valid baseline descriptor with disjoint aligned ranges so validation is non-vacuous.
        FlashQlaBwdParams vbp = bp;
        vbp.q_ptr = mock_ptr(0); vbp.k_ptr = mock_ptr(1); vbp.v_ptr = mock_ptr(2);
        vbp.raw_g_ptr = reinterpret_cast<const float*>(mock_ptr(3));
        vbp.beta_ptr = reinterpret_cast<const float*>(mock_ptr(4));
        vbp.dout_ptr = mock_ptr(5);
        vbp.initial_state_ptr = reinterpret_cast<const float*>(mock_ptr(6));
        vbp.dht_ptr = reinterpret_cast<const float*>(mock_ptr(7));
        vbp.cu_seqlens_ptr = reinterpret_cast<const int64_t*>(mock_ptr(8));
        vbp.chunk_offsets_ptr = reinterpret_cast<const int64_t*>(mock_ptr(9));
        vbp.dq_ptr = mock_ptr(10); vbp.dk_ptr = mock_ptr(11); vbp.dv_ptr = mock_ptr(12);
        vbp.dg_ptr = reinterpret_cast<float*>(mock_ptr(13));
        vbp.dbeta_ptr = reinterpret_cast<float*>(mock_ptr(14));
        vbp.dh0_ptr = reinterpret_cast<float*>(mock_ptr(15));
        check(flash_qla_bwd_bind_workspace(&vbp, mock_ptr(16), cp_ws_bytes) == FLASH_QLA_STATUS_SUCCESS,
              "valid bwd bind");
        check(flash_qla_bwd_validate_ckpt(&vbp, nullptr) == FLASH_QLA_STATUS_SUCCESS,
              "bwd null ckpt valid");
        FlashQlaBwdCkpt all_null{nullptr, nullptr, nullptr};
        check(flash_qla_bwd_validate_ckpt(&vbp, &all_null) == FLASH_QLA_STATUS_SUCCESS,
              "bwd empty ckpt valid");
        FlashQlaBwdCkpt ag_only{nullptr, mock_ptr(17), reinterpret_cast<const float*>(mock_ptr(18))};
        check(flash_qla_bwd_validate_ckpt(&vbp, &ag_only) == FLASH_QLA_STATUS_SUCCESS,
              "bwd A+g-only ckpt valid");
        FlashQlaBwdCkpt all_set{mock_ptr(19), mock_ptr(17), reinterpret_cast<const float*>(mock_ptr(18))};
        check(flash_qla_bwd_validate_ckpt(&vbp, &all_set) == FLASH_QLA_STATUS_SUCCESS,
              "bwd full ckpt valid");
        for (int mask = 1; mask < 7; ++mask) {
            if (mask == 6) continue;  // mask 6 = (h=null, a!=null, g!=null) is valid A+g-only mode
            FlashQlaBwdCkpt partial{
                (mask & 1) ? mock_ptr(19) : nullptr,
                (mask & 2) ? mock_ptr(17) : nullptr,
                (mask & 4) ? reinterpret_cast<const float*>(mock_ptr(18)) : nullptr,
            };
            check(flash_qla_bwd_validate_ckpt(&vbp, &partial) == FLASH_QLA_STATUS_INVALID_VALUE,
                  "bwd invalid partial ckpt pointers rejected");
        }
        // Verify shrunk workspace sizing with ckpt:
        // V-major A+g-only omits internal saved_a32 + saved_g32;
        // K-major full A+g+H additionally omits core.h_checkpoint + Auto-CP corrected_segment_h0.
        const size_t cp_ws_ag = flash_qla_bwd_workspace_bytes_with_ckpt(&vbp, &ag_only);
        check(cp_ws_ag > 0 && cp_ws_ag < cp_ws_bytes && (cp_ws_ag % 256) == 0,
              "bwd ckpt A+g-only shrinks workspace");
        FlashQlaBwdParams kvbp = vbp;
        kvbp.state_v_first = 0;
        const size_t cp_ws_kfull = flash_qla_bwd_workspace_bytes_with_ckpt(&kvbp, &all_set);
        check(cp_ws_kfull > 0 && cp_ws_kfull < cp_ws_ag && (cp_ws_kfull % 256) == 0,
              "bwd K-major full ckpt shrinks workspace further");
        check(flash_qla_bwd_bind_workspace_with_ckpt(&kvbp, &all_set, mock_ptr(16), cp_ws_kfull) == FLASH_QLA_STATUS_SUCCESS,
              "bind shrunk ckpt workspace");
        check(flash_qla_bwd_validate_ckpt(&kvbp, &all_set) == FLASH_QLA_STATUS_SUCCESS,
              "validate shrunk ckpt workspace");
        // Passing misaligned ckpt pointers (< FLASHQLA_MLS_ALIGN_BYTES) with a shrunk workspace must fail cleanly (no silent OOB fallback).
        constexpr std::size_t kMisalignOff = static_cast<std::size_t>(FLASHQLA_MLS_ALIGN_BYTES) / 2u;
        FlashQlaBwdCkpt mis_ckpt{mock_ptr(19) + kMisalignOff, mock_ptr(17) + kMisalignOff, reinterpret_cast<const float*>(mock_ptr(18))};
        check(flash_qla_bwd_validate_ckpt(&kvbp, &mis_ckpt) == FLASH_QLA_STATUS_INVALID_VALUE,
              "misaligned ckpt rejected when workspace shrunk");
    }
    {
        // Decode C API host contract checks
        check(flash_qla_decode_validate(nullptr) == FLASH_QLA_STATUS_INVALID_VALUE, "decode null");
        FlashQlaDecodeParams dp{};
        flash_qla_decode_params_init(&dp);
        check(dp.scale == 1.0F && dp.state_v_first == 1 && dp.num_xcds == 0, "decode init defaults");
        check(flash_qla_decode_validate(&dp) == FLASH_QLA_STATUS_INVALID_VALUE, "decode empty invalid");
        dp.q_ptr = mock_ptr(0); dp.k_ptr = mock_ptr(1); dp.v_ptr = mock_ptr(2);
        dp.raw_g_ptr = reinterpret_cast<const float*>(mock_ptr(3));
        dp.beta_ptr = reinterpret_cast<const float*>(mock_ptr(4));
        dp.state_ptr = reinterpret_cast<const float*>(mock_ptr(5));
        dp.o_ptr = mock_ptr(6);
        dp.new_state_ptr = reinterpret_cast<float*>(mock_ptr(5));
        dp.batch_size = 4; dp.num_query_heads = 4; dp.num_value_heads = 8;
        dp.state_v_first = 1; dp.scale = 0.088388346F;
        check(flash_qla_decode_validate(&dp) == FLASH_QLA_STATUS_SUCCESS, "decode valid in-place");
        dp.new_state_ptr = reinterpret_cast<float*>(mock_ptr(5) + 64);
        check(flash_qla_decode_validate(&dp) == FLASH_QLA_STATUS_INVALID_VALUE,
              "decode partially overlapping state rejected");
        dp.new_state_ptr = reinterpret_cast<float*>(mock_ptr(5));
        dp.state_ptr = reinterpret_cast<const float*>(mock_ptr(5) + 4);
        check(flash_qla_decode_validate(&dp) == FLASH_QLA_STATUS_INVALID_VALUE, "decode misaligned state rejected");
        dp.state_ptr = reinterpret_cast<const float*>(mock_ptr(5));
        dp.raw_g_ptr = reinterpret_cast<const float*>(mock_ptr(3) + 2);
        check(flash_qla_decode_validate(&dp) == FLASH_QLA_STATUS_INVALID_VALUE, "decode misaligned gate rejected");
        dp.raw_g_ptr = reinterpret_cast<const float*>(mock_ptr(3));
        dp.scale = 0.0F;
        check(flash_qla_decode_validate(&dp) == FLASH_QLA_STATUS_SUCCESS, "decode scale=0 valid");
        dp.scale = INFINITY;
        check(flash_qla_decode_validate(&dp) == FLASH_QLA_STATUS_INVALID_VALUE, "decode non-finite scale rejected");
        dp.scale = 0.0F;
        dp.batch_size = 3; dp.num_query_heads = 8; dp.num_value_heads = 24; dp.state_v_first = 0;
        check(flash_qla_decode_validate(&dp) == FLASH_QLA_STATUS_SUCCESS, "decode gqa=3 non-pow2 batch vk=0 valid");
        FlashQlaDecodeExParams dexp{};
        flash_qla_decode_ex_params_init(&dexp);
        dexp.base = dp;
        dexp.use_qk_l2norm = 1;
        check(flash_qla_decode_ex_validate(&dexp) == FLASH_QLA_STATUS_SUCCESS, "decode_ex l2norm valid");
        dexp.l2norm_eps = 0.0F;
        check(flash_qla_decode_ex_validate(&dexp) == FLASH_QLA_STATUS_SUCCESS, "decode_ex eps=0 valid");
        dexp.use_qk_l2norm = 2;
        check(flash_qla_decode_ex_validate(&dexp) == FLASH_QLA_STATUS_INVALID_VALUE, "decode_ex bad flag rejected");

        // Paged decode C API host contract checks
        check(flash_qla_decode_paged_validate(nullptr) == FLASH_QLA_STATUS_INVALID_VALUE, "decode_paged null");
        FlashQlaDecodePagedParams pp{};
        flash_qla_decode_paged_params_init(&pp);
        check(pp.base.base.state_v_first == 1 && pp.base.base.scale == 0.0F &&
              pp.base.l2norm_eps == 1.0e-6F && pp.softplus_beta == 1.0F &&
              pp.softplus_threshold == 20.0F,
              "decode_paged init defaults");
        pp.base.base = dp;
        pp.base.use_qk_l2norm = 1;
        pp.base.l2norm_eps = 1.0e-6F;
        pp.num_state_slots = 8;
        pp.state_indices_ptr = mock_ptr(7);
        pp.state_indices_is_i32 = 1;
        pp.state_slot_stride_elems = 24 * 16384 + 256;
        pp.q_row_stride_elems = 8 * 128 + 256;
        pp.k_row_stride_elems = 8 * 128 + 256;
        pp.v_row_stride_elems = 24 * 128 + 256;
        check(flash_qla_decode_paged_validate(&pp) == FLASH_QLA_STATUS_SUCCESS, "decode_paged non-fused valid");

        // Fused gating ignores raw_g_ptr / beta_ptr
        pp.fuse_gating = 1;
        pp.base.base.raw_g_ptr = nullptr;
        pp.base.base.beta_ptr = nullptr;
        pp.a_ptr = mock_ptr(8);
        pp.b_ptr = mock_ptr(9);
        pp.a_log_ptr = reinterpret_cast<const float*>(mock_ptr(10));
        pp.dt_bias_ptr = mock_ptr(11);
        pp.gating_ab_is_fp32 = 0;
        pp.dt_bias_is_bf16 = 1;
        check(flash_qla_decode_paged_validate(&pp) == FLASH_QLA_STATUS_SUCCESS, "decode_paged fused valid");

        // Rejection cases: missing gating ptrs, non-positive softplus_beta, odd strides, bad align, state overlap
        pp.a_ptr = nullptr;
        check(flash_qla_decode_paged_validate(&pp) == FLASH_QLA_STATUS_INVALID_VALUE, "decode_paged missing a_ptr rejected");
        pp.a_ptr = mock_ptr(8);
        pp.softplus_beta = 0.0F;
        check(flash_qla_decode_paged_validate(&pp) == FLASH_QLA_STATUS_INVALID_VALUE, "decode_paged zero softplus_beta rejected");
        pp.softplus_beta = 1.0F;
        pp.q_row_stride_elems = 8 * 128 + 1;
        check(flash_qla_decode_paged_validate(&pp) == FLASH_QLA_STATUS_INVALID_VALUE, "decode_paged odd q_row_stride rejected");
        pp.q_row_stride_elems = 8 * 128 - 2;
        check(flash_qla_decode_paged_validate(&pp) == FLASH_QLA_STATUS_INVALID_VALUE, "decode_paged small q_row_stride rejected");
        pp.q_row_stride_elems = 8 * 128 + 256;
        pp.state_slot_stride_elems = 24 * 16384 + 1;
        check(flash_qla_decode_paged_validate(&pp) == FLASH_QLA_STATUS_INVALID_VALUE, "decode_paged odd slot_stride rejected");
        pp.state_slot_stride_elems = 24 * 16384;
        pp.state_indices_ptr = mock_ptr(7) + 2;
        check(flash_qla_decode_paged_validate(&pp) == FLASH_QLA_STATUS_INVALID_VALUE, "decode_paged unaligned i32 idx rejected");
        pp.state_indices_ptr = mock_ptr(7);
        pp.dt_bias_is_bf16 = 0;
        pp.dt_bias_ptr = mock_ptr(11) + 2;
        check(flash_qla_decode_paged_validate(&pp) == FLASH_QLA_STATUS_INVALID_VALUE, "decode_paged unaligned fp32 dt_bias rejected");
        pp.dt_bias_ptr = mock_ptr(11);
        pp.base.base.new_state_ptr = reinterpret_cast<float*>(mock_ptr(5) + 65536);
        check(flash_qla_decode_paged_validate(&pp) == FLASH_QLA_STATUS_INVALID_VALUE, "decode_paged overlapping pool rejected");
        pp.base.base.new_state_ptr = reinterpret_cast<float*>(mock_ptr(12));
        check(flash_qla_decode_paged_validate(&pp) == FLASH_QLA_STATUS_SUCCESS, "decode_paged disjoint pool valid");
    }
    {
        // Paged forward C API host contract checks
        check(flash_qla_fwd_paged_validate(nullptr) == FLASH_QLA_STATUS_INVALID_VALUE, "fwd_paged null");
        FlashQlaFwdPagedParams fpp{};
        flash_qla_fwd_paged_params_init(&fpp);
        check(fpp.base.base.scale == 0.0F && fpp.base.l2norm_eps == 1.0e-6F && fpp.paged_state_flags == 0,
              "fwd_paged init defaults");

        fpp.base.base.q_ptr = mock_ptr(0);
        fpp.base.base.k_ptr = mock_ptr(1);
        fpp.base.base.v_ptr = mock_ptr(2);
        fpp.base.base.raw_g_ptr = reinterpret_cast<const float*>(mock_ptr(3));
        fpp.base.base.beta_ptr = reinterpret_cast<const float*>(mock_ptr(4));
        fpp.base.base.cu_seqlens_ptr = reinterpret_cast<const int64_t*>(mock_ptr(5));
        fpp.base.base.initial_state_ptr = reinterpret_cast<const float*>(mock_ptr(6));
        fpp.base.base.o_ptr = mock_ptr(7);
        fpp.base.base.ht_ptr = reinterpret_cast<float*>(mock_ptr(6));  // exact in-place
        fpp.base.base.batch_size = 1;
        fpp.base.base.num_tokens = 128;
        fpp.base.base.num_sequences = 2;
        fpp.base.base.num_query_heads = 2;
        fpp.base.base.num_value_heads = 6;
        fpp.base.base.total_chunks = 4;
        fpp.base.base.is_varlen = 1;
        fpp.base.base.state_v_first = 0;
        fpp.base.base.persistent_blocks = 4;
        fpp.base.base.auto_cp = 1;
        fpp.base.use_qk_l2norm = 1;
        fpp.state_indices_ptr = mock_ptr(8);
        fpp.state_indices_is_i32 = 1;
        fpp.paged_state_flags = 3;
        fpp.state_slot_stride_elems = 8 * 16384;
        fpp.num_state_slots = 8;

        const size_t fp_ws = flash_qla_fwd_paged_workspace_bytes(&fpp);
        check(fp_ws == flash_qla_fwd_ex_workspace_bytes(&fpp.base), "fwd_paged workspace matches fwd_ex");
        check(flash_qla_fwd_paged_bind_workspace(&fpp, mock_ptr(15), fp_ws) == FLASH_QLA_STATUS_SUCCESS,
              "fwd_paged bind workspace");
        for (int pf : {0, 1, 2, 3}) {
            fpp.paged_state_flags = pf;
            check(flash_qla_fwd_paged_validate(&fpp) == FLASH_QLA_STATUS_SUCCESS, "fwd_paged valid flags");
        }
        fpp.paged_state_flags = -1;
        check(flash_qla_fwd_paged_validate(&fpp) == FLASH_QLA_STATUS_INVALID_VALUE, "fwd_paged negative flags rejected");
        fpp.paged_state_flags = 4;
        check(flash_qla_fwd_paged_validate(&fpp) == FLASH_QLA_STATUS_INVALID_VALUE, "fwd_paged flags=4 rejected");
        fpp.paged_state_flags = 3;
        fpp.state_indices_is_i32 = 2;
        check(flash_qla_fwd_paged_validate(&fpp) == FLASH_QLA_STATUS_INVALID_VALUE, "fwd_paged bad idx_is_i32 rejected");
        fpp.state_indices_is_i32 = 1;
        fpp.num_state_slots = -1;
        check(flash_qla_fwd_paged_validate(&fpp) == FLASH_QLA_STATUS_INVALID_VALUE, "fwd_paged negative slots rejected");
        fpp.num_state_slots = 8;
        fpp.state_slot_stride_elems = 6 * 16384 + 1;
        check(flash_qla_fwd_paged_validate(&fpp) == FLASH_QLA_STATUS_INVALID_VALUE, "fwd_paged odd stride rejected");
        fpp.state_slot_stride_elems = 6 * 16384 - 2;
        check(flash_qla_fwd_paged_validate(&fpp) == FLASH_QLA_STATUS_INVALID_VALUE, "fwd_paged small stride rejected");
        fpp.state_slot_stride_elems = 8 * 16384;
        fpp.state_indices_ptr = mock_ptr(8) + 2;
        check(flash_qla_fwd_paged_validate(&fpp) == FLASH_QLA_STATUS_INVALID_VALUE, "fwd_paged unaligned i32 idx rejected");
        fpp.state_indices_is_i32 = 0;
        fpp.state_indices_ptr = mock_ptr(8) + 4;
        check(flash_qla_fwd_paged_validate(&fpp) == FLASH_QLA_STATUS_INVALID_VALUE, "fwd_paged unaligned i64 idx rejected");
        fpp.state_indices_ptr = mock_ptr(8);
        fpp.base.base.ht_ptr = reinterpret_cast<float*>(mock_ptr(6) + 65536);
        check(flash_qla_fwd_paged_validate(&fpp) == FLASH_QLA_STATUS_INVALID_VALUE, "fwd_paged overlapping pools rejected");
        fpp.base.base.ht_ptr = reinterpret_cast<float*>(mock_ptr(16));
        check(flash_qla_fwd_paged_validate(&fpp) == FLASH_QLA_STATUS_SUCCESS, "fwd_paged disjoint pools valid");
    }
    {
        // Parity & workspace optimization contract checks
        FlashQlaFwdParams pre_fp{};
        flash_qla_fwd_params_init(&pre_fp);
        pre_fp.batch_size = 1; pre_fp.num_tokens = 128; pre_fp.num_sequences = 2;
        pre_fp.num_query_heads = 2; pre_fp.num_value_heads = 6; pre_fp.total_chunks = 4;
        pre_fp.is_varlen = 1; pre_fp.state_v_first = 0; pre_fp.persistent_blocks = 4; pre_fp.scale = 0.0F;
        const size_t fws_pre = flash_qla_fwd_workspace_bytes(&pre_fp);

        FlashQlaFwdParams vfp{};
        flash_qla_fwd_params_init(&vfp);
        vfp.q_ptr = mock_ptr(0); vfp.k_ptr = mock_ptr(1); vfp.v_ptr = mock_ptr(2);
        vfp.raw_g_ptr = reinterpret_cast<const float*>(mock_ptr(3));
        vfp.beta_ptr = reinterpret_cast<const float*>(mock_ptr(4));
        vfp.initial_state_ptr = reinterpret_cast<const float*>(mock_ptr(5));
        vfp.o_ptr = mock_ptr(6);
        vfp.ht_ptr = reinterpret_cast<float*>(mock_ptr(5));  // exact in-place ht == initial_state valid
        vfp.a_ptr = nullptr; vfp.g_ptr = nullptr;
        vfp.batch_size = 1; vfp.num_tokens = 128; vfp.num_sequences = 2;
        vfp.num_query_heads = 2; vfp.num_value_heads = 6; vfp.total_chunks = 4;
        vfp.is_varlen = 1; vfp.cu_seqlens_ptr = reinterpret_cast<const int64_t*>(mock_ptr(7));
        vfp.chunk_offsets_ptr = nullptr;
        vfp.state_v_first = 0; vfp.persistent_blocks = 4; vfp.scale = 0.0F;
        const size_t fws_inf = flash_qla_fwd_workspace_bytes(&vfp);
        check(fws_inf > 0 && fws_pre == fws_inf && (fws_inf % 256) == 0,
              "fwd pre-bind & post-bind null a+g & null chunk_offsets workspace match");
        check(flash_qla_fwd_bind_workspace(&vfp, mock_ptr(8), fws_inf) == FLASH_QLA_STATUS_SUCCESS, "bind fwd inf ws");
        check(flash_qla_fwd_validate(&vfp) == FLASH_QLA_STATUS_SUCCESS, "fwd null a+g & null co & in-place ht==h0 valid");
        // P1-4: partial overlap ht_ptr = initial_state_ptr + 16384 rejected across both state_v_first layouts
        for (int vk_chk = 0; vk_chk <= 1; ++vk_chk) {
            FlashQlaFwdParams bad_ht = vfp;
            bad_ht.state_v_first = vk_chk;
            bad_ht.ht_ptr = reinterpret_cast<float*>(mock_ptr(5)) + 16384;
            check(flash_qla_fwd_validate(&bad_ht) == FLASH_QLA_STATUS_INVALID_VALUE,
                  "fwd partial ht/initial_state overlap rejected");
        }
        vfp.a_ptr = mock_ptr(9); vfp.g_ptr = nullptr;
        check(flash_qla_fwd_workspace_bytes(&vfp) == 0, "fwd partial null g workspace_bytes == 0");
        check(flash_qla_fwd_bind_workspace(&vfp, mock_ptr(8), fws_inf) == FLASH_QLA_STATUS_INVALID_VALUE,
              "fwd bind_workspace rejects partial null g");
        check(flash_qla_fwd_validate(&vfp) == FLASH_QLA_STATUS_INVALID_VALUE, "fwd partial null g rejected");

        // P1-3: pure-host varlen impossible chunk count & flash_qla_prepare_varlen_chunk_offsets helper
        {
            FlashQlaFwdParams bad_var = pre_fp;
            bad_var.num_tokens = 32; bad_var.num_sequences = 2; bad_var.total_chunks = 3;  // 32*3 - 31*2 = 34 > 32
            check(flash_qla_fwd_workspace_bytes(&bad_var) == 0, "varlen impossible total_chunks rejected in fwd ws");
            const std::int64_t h_cu[3]{0, 1, 64};
            std::int64_t h_co[3]{-1, -1, -1};
            int tot_c = 0;
            check(flash_qla_prepare_varlen_chunk_offsets(h_cu, 2, 64, h_co, &tot_c) == FLASH_QLA_STATUS_SUCCESS,
                  "prepare_varlen_chunk_offsets valid");
            check(tot_c == 3 && h_co[0] == 0 && h_co[1] == 1 && h_co[2] == 3,
                  "prepare_varlen_chunk_offsets [0,1,64] -> [0,1,3], total=3");
            const std::int64_t bad_cu[3]{0, 40, 32};
            check(flash_qla_prepare_varlen_chunk_offsets(bad_cu, 2, 64, h_co, &tot_c) == FLASH_QLA_STATUS_INVALID_VALUE,
                  "prepare_varlen_chunk_offsets non-increasing rejected");
            check(flash_qla_prepare_varlen_chunk_offsets(h_cu, 2, 63, h_co, &tot_c) == FLASH_QLA_STATUS_INVALID_VALUE,
                  "prepare_varlen_chunk_offsets cu > num_tokens rejected");
        }

        // P3-1: Ex bind_workspace rejects invalid configs even when workspace_bytes query returns 0
        {
            FlashQlaFwdExParams bad_fex{};
            flash_qla_fwd_ex_params_init(&bad_fex);
            bad_fex.base = vfp;
            bad_fex.base.a_ptr = mock_ptr(9); bad_fex.base.g_ptr = reinterpret_cast<float*>(mock_ptr(10));
            bad_fex.l2norm_eps = -1.0F;
            check(flash_qla_fwd_ex_workspace_bytes(&bad_fex) == 0, "fwd_ex negative eps ws == 0");
            check(flash_qla_fwd_ex_bind_workspace(&bad_fex, nullptr, 0) == FLASH_QLA_STATUS_INVALID_VALUE,
                  "fwd_ex bind_workspace rejects negative eps");
        }

        FlashQlaBwdParams pre_bp{};
        flash_qla_bwd_params_init(&pre_bp);
        pre_bp.batch_size = 1; pre_bp.num_tokens = 128; pre_bp.num_sequences = 2;
        pre_bp.num_query_heads = 2; pre_bp.num_value_heads = 6; pre_bp.total_chunks = 4;
        pre_bp.is_varlen = 1; pre_bp.persistent_blocks = 4;
        const size_t bws_pre_co = flash_qla_bwd_workspace_bytes(&pre_bp);
        pre_bp.cu_seqlens_ptr = reinterpret_cast<const int64_t*>(mock_ptr(7));
        check(bws_pre_co > 0 && bws_pre_co == flash_qla_bwd_workspace_bytes(&pre_bp),
              "bwd varlen pre-bind cu_seqlens workspace matches post-bind");

        FlashQlaBwdParams opt_bp{};
        flash_qla_bwd_params_init(&opt_bp);
        opt_bp.q_ptr = mock_ptr(0); opt_bp.k_ptr = mock_ptr(1); opt_bp.v_ptr = mock_ptr(2);
        opt_bp.raw_g_ptr = reinterpret_cast<const float*>(mock_ptr(3));
        opt_bp.beta_ptr = reinterpret_cast<const float*>(mock_ptr(4));
        opt_bp.dout_ptr = mock_ptr(5);
        opt_bp.dq_ptr = mock_ptr(10); opt_bp.dk_ptr = mock_ptr(11); opt_bp.dv_ptr = mock_ptr(12);
        opt_bp.dg_ptr = reinterpret_cast<float*>(mock_ptr(13));
        opt_bp.dbeta_ptr = reinterpret_cast<float*>(mock_ptr(14));
        opt_bp.dh0_ptr = nullptr;
        opt_bp.has_initial_state = 0; opt_bp.has_dht = 0;
        opt_bp.batch_size = 1; opt_bp.num_tokens = 4096; opt_bp.num_sequences = 1;
        opt_bp.num_query_heads = 16; opt_bp.num_value_heads = 64; opt_bp.total_chunks = 128;
        opt_bp.is_varlen = 0; opt_bp.state_v_first = 0;
        opt_bp.persistent_blocks = 48; opt_bp.scale = 0.0F; opt_bp.auto_cp = 0;
        const size_t opt_ws = flash_qla_bwd_workspace_bytes(&opt_bp);
        // Pre-opt workspace for 1x4096 (16,64) auto_cp=0 was >600 MiB; optimized Fast32 is ~415 MiB (<460 MiB).
        check(opt_ws > 0 && opt_ws < (460ULL << 20), "bwd Fast32 single-layer workspace shrunk");
        check(flash_qla_bwd_bind_workspace(&opt_bp, mock_ptr(20), opt_ws) == FLASH_QLA_STATUS_SUCCESS, "bind opt_bp");
        check(flash_qla_bwd_validate(&opt_bp) == FLASH_QLA_STATUS_SUCCESS, "bwd dh0=nullptr (has_h0=0) & scale=0 valid");
        opt_bp.has_initial_state = 1; opt_bp.initial_state_ptr = reinterpret_cast<const float*>(mock_ptr(6));
        check(flash_qla_bwd_validate(&opt_bp) == FLASH_QLA_STATUS_SUCCESS,
              "bwd detached initial_state (has_h0=1, dh0=nullptr) valid");
        opt_bp.initial_state_ptr = nullptr;
        check(flash_qla_bwd_validate(&opt_bp) == FLASH_QLA_STATUS_INVALID_VALUE,
              "bwd has_h0=1 with null initial_state_ptr rejected");

        // P2-2: packed 1-seq varlen (1x8192, Hq=16, Hv=64) full K-major ckpt matches dense zero-copy workspace
        {
            FlashQlaBwdParams dense_8k = opt_bp;
            dense_8k.has_initial_state = 0; dense_8k.initial_state_ptr = nullptr;
            dense_8k.num_tokens = 8192; dense_8k.total_chunks = 256; dense_8k.is_varlen = 0;
            FlashQlaBwdCkpt full_ck{mock_ptr(19), mock_ptr(17), reinterpret_cast<const float*>(mock_ptr(18))};
            const size_t ws_dense_ck = flash_qla_bwd_workspace_bytes_with_ckpt(&dense_8k, &full_ck);
            FlashQlaBwdParams var_8k = dense_8k;
            var_8k.is_varlen = 1;
            var_8k.cu_seqlens_ptr = reinterpret_cast<const int64_t*>(mock_ptr(7));
            var_8k.chunk_offsets_ptr = nullptr;
            const size_t ws_var_ck = flash_qla_bwd_workspace_bytes_with_ckpt(&var_8k, &full_ck);
            // Only difference allowed is 256-byte aligned varlen_co_bytes (256 B), NOT 768 MiB!
            check(ws_dense_ck > 0 && ws_var_ck >= ws_dense_ck && (ws_var_ck - ws_dense_ck) <= 256u,
                  "packed 1-seq varlen K-major full ckpt omits duplicate H and expanded dQ/dK");
        }

        // P2-3: BWD with GQA > 4 (1x8192, Hq=1, Hv=8) does not reserve unused Auto-CP segment buffers
        {
            FlashQlaBwdParams gqa8_bp = opt_bp;
            gqa8_bp.has_initial_state = 0; gqa8_bp.initial_state_ptr = nullptr;
            gqa8_bp.num_tokens = 8192; gqa8_bp.num_query_heads = 1; gqa8_bp.num_value_heads = 8;
            gqa8_bp.total_chunks = 256; gqa8_bp.persistent_blocks = 48;
            gqa8_bp.auto_cp = 0;
            const size_t ws_gqa8_nocp = flash_qla_bwd_workspace_bytes(&gqa8_bp);
            gqa8_bp.auto_cp = 1;
            const size_t ws_gqa8_cp = flash_qla_bwd_workspace_bytes(&gqa8_bp);
            check(ws_gqa8_nocp > 0 && ws_gqa8_cp == ws_gqa8_nocp,
                  "bwd GQA=8 auto_cp=1 reserves zero unused Auto-CP state");
            check(flash_qla_cp_cache_bytes(1, 8192, 1, 256, 0, 1, 8, 0, 48, 1, 0) == 0,
                  "cp_cache_bytes returns 0 for GQA > 4");
        }

        // P2-5: exact 64-bit GQA=3 division at large head indices (hv = 98,304 -> 32,768, 0xFFFFFFFF)
        {
            auto div_u32_by_3_exact = [](std::uint32_t x) -> std::uint32_t {
                return static_cast<std::uint32_t>((static_cast<std::uint64_t>(x) * 0xAAAAAAABULL) >> 33);
            };
            for (std::uint32_t hv_test : {0u, 1u, 2u, 3u, 98303u, 98304u, 98306u, 98307u, 98310u,
                                          1000000u, 0xFFFFFFFCu, 0xFFFFFFFFu}) {
                check(div_u32_by_3_exact(hv_test) == (hv_test / 3u),
                      "div_u32_by_3 exact across full uint32_t range");
            }
        }

        // Overlap rejection checks on qk_l2norm & BwdEx
        alignas(256) unsigned char ov_buf[8192]{};
        check(flash_qla_qk_l2norm_fwd(ov_buf, ov_buf + 2048, ov_buf + 256, ov_buf + 2048,
                                      nullptr, nullptr, 4, 1, 1.0e-6F, nullptr) == FLASH_QLA_STATUS_INVALID_VALUE,
              "qk_l2norm_fwd partial overlap rejected");
        check(flash_qla_qk_l2norm_fwd(ov_buf, ov_buf + 2048, ov_buf + 2048, ov_buf + 4096,
                                      nullptr, nullptr, 4, 1, 1.0e-6F, nullptr) == FLASH_QLA_STATUS_INVALID_VALUE,
              "qk_l2norm_fwd q_norm overlapping k rejected");
        FlashQlaBwdExParams ov_bex{};
        flash_qla_bwd_ex_params_init(&ov_bex);
        ov_bex.base.batch_size = 1; ov_bex.base.num_tokens = 64; ov_bex.base.num_sequences = 1;
        ov_bex.base.num_query_heads = 2; ov_bex.base.num_value_heads = 4; ov_bex.base.total_chunks = 2;
        ov_bex.base.persistent_blocks = 4; ov_bex.use_qk_l2norm = 1;
        ov_bex.base.dq_ptr = ov_buf; ov_bex.base.dk_ptr = ov_buf + 256;
        const size_t ws_ov = flash_qla_bwd_ex_workspace_bytes(&ov_bex);
        ov_bex.base.dq_ptr = nullptr; ov_bex.base.dk_ptr = nullptr;
        const size_t ws_oop = flash_qla_bwd_ex_workspace_bytes(&ov_bex);
        check(ws_ov == ws_oop && ws_ov > 0, "bwd_ex partial dq/dk overlap disables unsafe in-place l2norm");
        ov_bex.base.q_ptr = mock_ptr(0); ov_bex.base.k_ptr = mock_ptr(1); ov_bex.base.v_ptr = mock_ptr(2);
        ov_bex.base.raw_g_ptr = reinterpret_cast<const float*>(mock_ptr(3));
        ov_bex.base.beta_ptr = reinterpret_cast<const float*>(mock_ptr(4));
        ov_bex.base.dout_ptr = mock_ptr(5);
        ov_bex.base.dq_ptr = mock_ptr(10); ov_bex.base.dk_ptr = mock_ptr(10) + 256; ov_bex.base.dv_ptr = mock_ptr(12);
        ov_bex.base.dg_ptr = reinterpret_cast<float*>(mock_ptr(13));
        ov_bex.base.dbeta_ptr = reinterpret_cast<float*>(mock_ptr(14));
        check(flash_qla_bwd_ex_bind_workspace(&ov_bex, mock_ptr(20), ws_ov) == FLASH_QLA_STATUS_SUCCESS, "bind ov_bex");
        check(flash_qla_bwd_ex_validate(&ov_bex) == FLASH_QLA_STATUS_INVALID_VALUE,
              "bwd_ex validate rejects partial dq/dk overlap before launch");
        ov_bex.base.num_query_heads = 4; ov_bex.base.num_value_heads = 4;
        ov_bex.base.dk_ptr = mock_ptr(11);
        ov_bex.base.dq_ptr = ov_bex.base.dv_ptr;
        const size_t ws_dqdv = flash_qla_bwd_ex_workspace_bytes(&ov_bex);
        check(flash_qla_bwd_ex_bind_workspace(&ov_bex, mock_ptr(20), ws_dqdv) == FLASH_QLA_STATUS_SUCCESS, "bind dqdv");
        check(flash_qla_bwd_ex_validate(&ov_bex) == FLASH_QLA_STATUS_INVALID_VALUE,
              "bwd_ex validate rejects dq==dv overlap before launch");
        ov_bex.base.dq_ptr = ov_bex.base.dg_ptr;
        check(flash_qla_bwd_ex_validate(&ov_bex) == FLASH_QLA_STATUS_INVALID_VALUE,
              "bwd_ex validate rejects dq==dg overlap before launch");
        ov_bex.base.dq_ptr = mock_ptr(10);
        ov_bex.base.dk_ptr = ov_bex.base.dbeta_ptr;
        check(flash_qla_bwd_ex_validate(&ov_bex) == FLASH_QLA_STATUS_INVALID_VALUE,
              "bwd_ex validate rejects dk==dbeta overlap before launch");
        ov_bex.base.dk_ptr = mock_ptr(11);
        ov_bex.base.has_initial_state = 1;
        ov_bex.base.initial_state_ptr = reinterpret_cast<const float*>(mock_ptr(15));
        ov_bex.base.dh0_ptr = reinterpret_cast<float*>(mock_ptr(16));
        ov_bex.base.dq_ptr = ov_bex.base.dh0_ptr;
        check(flash_qla_bwd_ex_validate(&ov_bex) == FLASH_QLA_STATUS_INVALID_VALUE,
              "bwd_ex validate rejects dq==dh0 overlap before launch");
        // Input-vs-output buffer reuse (dq_ptr == raw_g_ptr) stays valid while routing dq_norm out-of-place
        ov_bex.base.dq_ptr = const_cast<float*>(ov_bex.base.raw_g_ptr);
        const size_t ws_in_reuse = flash_qla_bwd_ex_workspace_bytes(&ov_bex);
        ov_bex.base.dq_ptr = nullptr;
        const size_t ws_h4_oop = flash_qla_bwd_ex_workspace_bytes(&ov_bex);
        ov_bex.base.dq_ptr = const_cast<float*>(ov_bex.base.raw_g_ptr);
        check(ws_in_reuse == ws_h4_oop && ws_in_reuse > 0 &&
              flash_qla_bwd_ex_bind_workspace(&ov_bex, mock_ptr(20), ws_in_reuse) == FLASH_QLA_STATUS_SUCCESS &&
              flash_qla_bwd_ex_validate(&ov_bex) == FLASH_QLA_STATUS_SUCCESS,
              "bwd_ex input-output reuse routes dq_norm out-of-place without false rejection");

        // Single-pointer 4B alignment check on initial_state_ptr / ht_ptr
        {
            FlashQlaFwdParams mis_fp = vfp;
            mis_fp.a_ptr = nullptr;
            mis_fp.g_ptr = nullptr;
            const size_t mis_ws = flash_qla_fwd_workspace_bytes(&mis_fp);
            check(flash_qla_fwd_bind_workspace(&mis_fp, mock_ptr(22), mis_ws) == FLASH_QLA_STATUS_SUCCESS, "bind mis_fp");
            mis_fp.initial_state_ptr = reinterpret_cast<const float*>(mock_ptr(18) + 2);
            mis_fp.ht_ptr = nullptr;
            check(flash_qla_fwd_validate(&mis_fp) == FLASH_QLA_STATUS_INVALID_VALUE,
                  "fwd_validate rejects misaligned initial_state_ptr when ht_ptr is null");
            mis_fp.initial_state_ptr = nullptr;
            mis_fp.ht_ptr = reinterpret_cast<float*>(mock_ptr(18) + 2);
            check(flash_qla_fwd_validate(&mis_fp) == FLASH_QLA_STATUS_INVALID_VALUE,
                  "fwd_validate rejects misaligned ht_ptr when initial_state_ptr is null");
        }

        // GQA > 4 cp_cache_bytes == 0 contract consistency with fwd_ex (non-null cp_h0_ptr + cp_h0_bytes=0)
        {
            const size_t gqa8_cp = flash_qla_cp_cache_bytes(1, 8192, 1, 256, 0, 1, 8, 0, 48, 1, 1);
            check(gqa8_cp == 0, "GQA=8 cp_cache_bytes returns 0");
            check(flash_qla_cp_cache_bytes(1, 8192, 1, 256, 2, 1, 4, 0, 48, 1, 1) == 0,
                  "invalid is_varlen=2 cp_cache_bytes returns 0");
            FlashQlaFwdExParams gqa8_fex{};
            flash_qla_fwd_ex_params_init(&gqa8_fex);
            gqa8_fex.base.batch_size = 1; gqa8_fex.base.num_tokens = 8192; gqa8_fex.base.num_sequences = 1;
            gqa8_fex.base.total_chunks = 256; gqa8_fex.base.num_query_heads = 1; gqa8_fex.base.num_value_heads = 8;
            gqa8_fex.base.persistent_blocks = 48; gqa8_fex.base.auto_cp = 1; gqa8_fex.base.num_xcds = 1;
            const size_t ws_gqa8_null = flash_qla_fwd_ex_workspace_bytes(&gqa8_fex);
            gqa8_fex.cp_h0_ptr = reinterpret_cast<float*>(mock_ptr(23));
            gqa8_fex.cp_h0_bytes = gqa8_cp;  // 0 bytes returned by flash_qla_cp_cache_bytes
            check(ws_gqa8_null > 0 && flash_qla_fwd_ex_workspace_bytes(&gqa8_fex) == ws_gqa8_null,
                  "GQA>4 fwd_ex ignores unused external cp_h0_ptr matching cp_cache_bytes==0");
        }

        // External cp_h0 fallthrough to LEVEL_PLAN when Auto-CP is inactive
        FlashQlaFwdExParams lvl_fex{};
        flash_qla_fwd_ex_params_init(&lvl_fex);
        lvl_fex.base.batch_size = 1; lvl_fex.base.num_tokens = 128; lvl_fex.base.num_sequences = 1;
        lvl_fex.base.num_query_heads = 2; lvl_fex.base.num_value_heads = 8; lvl_fex.base.total_chunks = 4;
        lvl_fex.base.persistent_blocks = 6; lvl_fex.base.auto_cp = 1; lvl_fex.base.num_xcds = 1;
        const size_t lvl_ws_no_cp = flash_qla_fwd_ex_workspace_bytes(&lvl_fex);
        lvl_fex.cp_h0_ptr = reinterpret_cast<float*>(mock_ptr(21));
        lvl_fex.cp_h0_bytes = 4096;
        check(lvl_ws_no_cp > 0 && flash_qla_fwd_ex_workspace_bytes(&lvl_fex) == lvl_ws_no_cp,
              "fwd_ex unused external cp_h0 preserves LEVEL_PLAN workspace");

        // Shared cp_h0 cache contract check
        FlashQlaFwdParams cp_fp{};
        flash_qla_fwd_params_init(&cp_fp);
        cp_fp.batch_size = 1; cp_fp.num_tokens = 1024; cp_fp.num_sequences = 1;
        cp_fp.num_query_heads = 1; cp_fp.num_value_heads = 4; cp_fp.total_chunks = 32;
        cp_fp.is_varlen = 0; cp_fp.state_v_first = 0; cp_fp.persistent_blocks = 12; cp_fp.auto_cp = 1;
        const size_t cp_cache_sz = query_cp_cache_bytes(cp_fp);
        check(cp_cache_sz > 0 && (cp_cache_sz % 256) == 0, "cp_cache_bytes > 0 aligned");
        FlashQlaBwdExParams bex{};
        flash_qla_bwd_ex_params_init(&bex);
        bex.base = opt_bp;
        bex.base.has_initial_state = 0; bex.base.initial_state_ptr = nullptr; bex.base.dh0_ptr = nullptr;
        bex.base.num_tokens = 1024; bex.base.num_query_heads = 1; bex.base.num_value_heads = 4;
        bex.base.total_chunks = 32; bex.base.persistent_blocks = 12; bex.base.auto_cp = 1;
        const size_t ws_no_cache = flash_qla_bwd_ex_workspace_bytes(&bex);
        bex.cp_h0_ptr = reinterpret_cast<const float*>(mock_ptr(21));
        bex.cp_h0_bytes = cp_cache_sz;
        const size_t ws_with_cache = flash_qla_bwd_ex_workspace_bytes(&bex);
        check(ws_with_cache > 0 && ws_with_cache < ws_no_cache, "external cp_h0 shrinks bwd_ex workspace");
        bex.cp_h0_bytes = cp_cache_sz - 256;
        check(flash_qla_bwd_ex_workspace_bytes(&bex) == 0, "undersized cp_h0_bytes rejected");
        (void)dummy;
    }
    check(std::string(flash_qla_status_string(FLASH_QLA_STATUS_SUCCESS)) == "FLASH_QLA_STATUS_SUCCESS",
          "status string");
    std::printf("[PASS] gdn internal backend host contract checks (ws=%zu, cp_ws=%zu bytes)\n",
                ws_bytes, cp_ws_bytes);
}

void run_case(
    const char* label, const std::vector<int>& lengths,
    int hq, int hv, int vk, int persistent_blocks,
    int auto_cp, int num_xcds, std::uint32_t seed, int repeats = 2,
    bool null_h = false, bool reuse_ckpt = false, bool dense_mode = false,
    bool ckpt_ag_only = false, int stress_mode = 0, bool omit_chunk_offsets = false) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> qkdist(-0.08F, 0.08F);
    std::uniform_real_distribution<float> vdist(-0.2F, 0.2F);
    std::uniform_real_distribution<float> hdist(-0.05F, 0.05F);
    std::uniform_real_distribution<float> gdist(-0.08F, -0.005F);
    std::uniform_real_distribution<float> bdist(0.15F, 0.45F);

    std::vector<std::int64_t> cu{0}, co{0};
    for (int n : lengths) {
        cu.push_back(cu.back() + n);
        co.push_back(co.back() + (n + 31) / 32);
    }
    const int seq = static_cast<int>(lengths.size());
    const int tokens = static_cast<int>(cu.back());
    const int chunks = static_cast<int>(co.back());
    const float scale = 0.0883883461356163F;

    std::vector<std::uint16_t> h_q(size_t(tokens) * hq * 128);
    std::vector<std::uint16_t> h_k(size_t(tokens) * hq * 128);
    std::vector<std::uint16_t> h_v(size_t(tokens) * hv * 128);
    std::vector<std::uint16_t> h_do(size_t(tokens) * hv * 128);
    std::vector<float> h_g(size_t(tokens) * hv), h_b(size_t(tokens) * hv);
    std::vector<float> h_h0(size_t(seq) * hv * 16384), h_dht(size_t(seq) * hv * 16384);

    auto fill_norm128 = [&](std::vector<std::uint16_t>& dst) {
        for (size_t base = 0; base < dst.size(); base += 128) {
            float tmp[128];
            double sq = 0.0;
            for (int d = 0; d < 128; ++d) {
                tmp[d] = qkdist(rng);
                sq += double(tmp[d]) * double(tmp[d]);
            }
            const float inv = (sq > 1e-12) ? float(0.7 / std::sqrt(sq)) : 0.0F;
            for (int d = 0; d < 128; ++d) {
                dst[base + d] = f32_to_bf16_rne(tmp[d] * inv);
            }
        }
    };
    fill_norm128(h_q);
    if (stress_mode == 1) {
        // High-correlation K=(1,1,0,...,0), beta=511/512, raw_g=0 (strict-lower c=511/256, |1-c|<1).
        // Tests saved_a32 inversion accuracy against exact FP64 floor (~0.00149 vs 0.04335 pre-fix).
        std::fill(h_k.begin(), h_k.end(), std::uint16_t{0});
        const std::uint16_t bf1 = f32_to_bf16_rne(1.0F);
        for (size_t base = 0; base < h_k.size(); base += 128) {
            h_k[base] = bf1;
            h_k[base + 1] = bf1;
        }
        std::fill(h_g.begin(), h_g.end(), 0.0F);
        std::fill(h_b.begin(), h_b.end(), 511.0F / 512.0F);
    } else if (stress_mode == 2) {
        // Correlated unit-norm K (0.75*shared + 0.25*rand, ||K||=1.0), beta=0.9, g=-0.03:
        // Stress-tests both Split-BF16 inversion AND full 11-tensor FWD+BWD end-to-end accuracy.
        float shared[128];
        for (int d = 0; d < 128; ++d) shared[d] = qkdist(rng);
        for (size_t base = 0; base < h_k.size(); base += 128) {
            float tmp[128];
            double sq = 0.0;
            for (int d = 0; d < 128; ++d) {
                tmp[d] = 0.75F * shared[d] + 0.25F * qkdist(rng);
                sq += double(tmp[d]) * double(tmp[d]);
            }
            const float inv = (sq > 1e-12) ? float(1.0 / std::sqrt(sq)) : 0.0F;
            for (int d = 0; d < 128; ++d) {
                h_k[base + d] = f32_to_bf16_rne(tmp[d] * inv);
            }
        }
        std::fill(h_g.begin(), h_g.end(), -0.03F);
        std::fill(h_b.begin(), h_b.end(), 0.9F);
    } else {
        fill_norm128(h_k);
        for (auto& x : h_g) x = gdist(rng);
        for (auto& x : h_b) x = bdist(rng);
    }
    for (auto& x : h_v) x = f32_to_bf16_rne(vdist(rng));
    for (auto& x : h_do) x = f32_to_bf16_rne(vdist(rng));
    for (auto& x : h_h0) x = hdist(rng);
    for (auto& x : h_dht) x = hdist(rng);

    const gdn_token::Shape shape{hq, hv, seq, vk, tokens, chunks, static_cast<double>(scale)};
    std::vector<double> ref_a, ref_g, ref_o, ref_h, ref_ht;
    gdn_token::cpu_forward_all(
        shape, h_q.data(), h_k.data(), h_v.data(), h_b.data(), h_g.data(), h_h0.data(),
        cu.data(), co.data(), ref_a, ref_g, ref_o, ref_h, ref_ht);

    std::vector<double> ref_dq, ref_dk, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh;
    gdn_token::cpu_backward_all(
        shape, h_q.data(), h_k.data(), h_v.data(), h_do.data(), h_b.data(), h_g.data(),
        h_h0.data(), h_dht.data(), cu.data(), co.data(),
        ref_dq, ref_dk, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh);

    GuardedDevBuf d_q, d_k, d_v, d_do, d_g, d_b, d_h0, d_dht, d_cu, d_co;
    d_q.allocate(h_q.size() * 2, h_q.data());
    d_k.allocate(h_k.size() * 2, h_k.data());
    d_v.allocate(h_v.size() * 2, h_v.data());
    d_do.allocate(h_do.size() * 2, h_do.data());
    d_g.allocate(h_g.size() * 4, h_g.data());
    d_b.allocate(h_b.size() * 4, h_b.data());
    d_h0.allocate(h_h0.size() * 4, h_h0.data());
    d_dht.allocate(h_dht.size() * 4, h_dht.data());
    d_cu.allocate(cu.size() * 8, cu.data());
    d_co.allocate(co.size() * 8, co.data());

    // 1. Test FWD (repeat=2 bit-exact + guard check)
    GuardedDevBuf d_fa, d_fg, d_fo, d_fh, d_fht, d_fws;
    d_fa.allocate(ref_a.size() * 2);
    d_fg.allocate(ref_g.size() * 4);
    d_fo.allocate(ref_o.size() * 2);
    d_fh.allocate(ref_h.size() * 2);
    d_fht.allocate(ref_ht.size() * 4);

    FlashQlaFwdParams fp{};
    flash_qla_fwd_params_init(&fp);
    fp.q_ptr = d_q.ptr();
    fp.k_ptr = d_k.ptr();
    fp.v_ptr = d_v.ptr();
    fp.raw_g_ptr = static_cast<const float*>(d_g.ptr());
    fp.beta_ptr = static_cast<const float*>(d_b.ptr());
    fp.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
    fp.cu_seqlens_ptr = static_cast<const int64_t*>(d_cu.ptr());
    fp.chunk_offsets_ptr = static_cast<const int64_t*>(d_co.ptr());
    fp.a_ptr = d_fa.ptr();
    fp.g_ptr = static_cast<float*>(d_fg.ptr());
    fp.o_ptr = d_fo.ptr();
    fp.h_ptr = null_h ? nullptr : d_fh.ptr();
    fp.ht_ptr = static_cast<float*>(d_fht.ptr());
    fp.batch_size = dense_mode ? seq : 1;
    fp.num_tokens = dense_mode ? lengths[0] : tokens;
    fp.num_sequences = seq;
    fp.num_query_heads = hq;
    fp.num_value_heads = hv;
    fp.total_chunks = chunks;
    fp.is_varlen = (dense_mode || (null_h && seq == 1)) ? 0 : 1;
    if (fp.is_varlen == 0) {
        fp.cu_seqlens_ptr = nullptr;
        fp.chunk_offsets_ptr = nullptr;
    } else if (omit_chunk_offsets) {
        fp.chunk_offsets_ptr = nullptr;
    }
    fp.state_v_first = vk;
    fp.persistent_blocks = persistent_blocks;
    fp.scale = scale;
    fp.auto_cp = auto_cp;
    fp.num_xcds = num_xcds;

    const size_t fwd_ws_bytes = flash_qla_fwd_workspace_bytes(&fp);
    if (fwd_ws_bytes > 0) {
        d_fws.allocate(fwd_ws_bytes);
        check(flash_qla_fwd_bind_workspace(&fp, d_fws.ptr(), fwd_ws_bytes) == FLASH_QLA_STATUS_SUCCESS,
              "bind fwd ws");
    }

    check(flash_qla_fwd(&fp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "flash_qla_fwd r0");
    check_hip(hipDeviceSynchronize(), "fwd sync r0");
    auto fo0 = d_fo.readback_and_verify_guards("fwd_o_r0");
    auto fa_bytes = d_fa.readback_and_verify_guards("fwd_a_r0");
    auto fg_bytes = d_fg.readback_and_verify_guards("fwd_g_r0");
    auto fht_bytes = d_fht.readback_and_verify_guards("fwd_ht_r0");
    std::vector<unsigned char> fh_bytes;
    if (!null_h) fh_bytes = d_fh.readback_and_verify_guards("fwd_h_r0");
    if (fwd_ws_bytes > 0) (void)d_fws.readback_and_verify_guards("fwd_ws_r0");
    if (repeats >= 2) {
        d_fa.poison_payload(); d_fg.poison_payload(); d_fo.poison_payload();
        d_fh.poison_payload(); d_fht.poison_payload(); d_fws.poison_payload();
        check(flash_qla_fwd(&fp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "flash_qla_fwd r1");
        check_hip(hipDeviceSynchronize(), "fwd sync r1");
        auto fo1 = d_fo.readback_and_verify_guards("fwd_o_r1");
        auto fa1 = d_fa.readback_and_verify_guards("fwd_a_r1");
        auto fg1 = d_fg.readback_and_verify_guards("fwd_g_r1");
        auto fht1 = d_fht.readback_and_verify_guards("fwd_ht_r1");
        if (fwd_ws_bytes > 0) (void)d_fws.readback_and_verify_guards("fwd_ws_r1");
        if (fo0 != fo1) {
            const auto* u0 = reinterpret_cast<const std::uint16_t*>(fo0.data());
            const auto* u1 = reinterpret_cast<const std::uint16_t*>(fo1.data());
            std::size_t diff_cnt = 0;
            for (std::size_t i = 0; i < ref_o.size(); ++i) {
                if (u0[i] != u1[i]) {
                    if (diff_cnt < 8) {
                        std::fprintf(stderr, "DIFF[%s] i=%zu (tok=%zu,hv=%zu,d=%zu) r0=0x%04x(%.6f) r1=0x%04x(%.6f) ref=%.6f\n",
                                     label, i, i / size_t(hv * 128), (i / 128u) % size_t(hv), i & 127u,
                                     unsigned(u0[i]), gdn_token::bf16_bits_to_f64(u0[i]),
                                     unsigned(u1[i]), gdn_token::bf16_bits_to_f64(u1[i]),
                                     ref_o[i]);
                    }
                    ++diff_cnt;
                }
            }
            std::fprintf(stderr, "TOTAL DIFFS[%s]: %zu / %zu (eo0=%.6f eo1=%.6f)\n",
                         label, diff_cnt, ref_o.size(), rel_l2_bf16(fo0, ref_o), rel_l2_bf16(fo1, ref_o));
        }
        check(fo0 == fo1, "fwd repeat=2 bit-exact o");
        check(fa_bytes == fa1, "fwd repeat=2 bit-exact a");
        check(fg_bytes == fg1, "fwd repeat=2 bit-exact g");
        check(fht_bytes == fht1, "fwd repeat=2 bit-exact ht");
        if (!null_h) {
            check(fh_bytes == d_fh.readback_and_verify_guards("fwd_h_r1"), "fwd repeat=2 bit-exact h");
        }
    }
    const double eo = rel_l2_bf16(fo0, ref_o);
    const double eht = rel_l2_fp32(fht_bytes, ref_ht);
    const double eh_ckp = null_h ? 0.0 : rel_l2_bf16(fh_bytes, ref_h);
    const double ea = rel_l2_bf16(fa_bytes, ref_a);
    const double eg_fwd = rel_l2_fp32(fg_bytes, ref_g);
    if (stress_mode == 1) {
        // Verify exact bit-level diagonal 1.0, strict-upper-triangle 0.0, and tight A rel_l2 <= 0.005
        // (matching FP64-to-BF16 quantization floor ~0.00149 on c=511/256).
        const auto* a_u16 = reinterpret_cast<const std::uint16_t*>(fa_bytes.data());
        const std::uint16_t bf1 = f32_to_bf16_rne(1.0F);
        double res_sq = 0.0;
        const double c_val = 511.0 / 256.0;
        for (int t = 0; t < tokens; ++t) {
            const int r = t & 31;
            for (int h = 0; h < hv; ++h) {
                const size_t row_off = (size_t(t) * hv + h) * 32;
                check(a_u16[row_off + r] == bf1, "stress_511 saved_a32 diag == 1.0");
                for (int c = r + 1; c < 32; ++c) {
                    check(a_u16[row_off + c] == 0u, "stress_511 saved_a32 upper == 0.0");
                }
                if (t < 32 && h == 0) {
                    auto bf16_d = [](std::uint16_t b) -> double {
                        float f = 0.0F;
                        const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
                        std::memcpy(&f, &u, 4);
                        return static_cast<double>(f);
                    };
                    for (int c = 0; c <= r; ++c) {
                        double v = bf16_d(a_u16[row_off + c]);
                        for (int m = c; m < r; ++m) {
                            const size_t m_off = (size_t(m) * hv + h) * 32;
                            v += c_val * bf16_d(a_u16[m_off + c]);
                        }
                        const double diff = v - (r == c ? 1.0 : 0.0);
                        res_sq += diff * diff;
                    }
                }
            }
        }
        const double res_rel = std::sqrt(res_sq / 32.0);
        check(ea <= 0.005 && eg_fwd <= 1e-6 && res_rel <= 0.10, "stress_511 A rel_l2 & residual");
        std::printf("[PASS] %-28s a=%.6f g=%.6f res=%.6f (diag=1, upper=0 bit-exact)\n",
                    label, ea, eg_fwd, res_rel);
        return;
    }
    if (!(eo <= 0.02 && eht <= 0.02 && eh_ckp <= 0.02 && ea <= 0.02 && eg_fwd <= 0.02)) {
        std::fprintf(stderr, "[DIAG %s] fwd a=%.6f g=%.6f o=%.6f h=%.6f ht=%.6f\n",
                     label, ea, eg_fwd, eo, eh_ckp, eht);
    }
    check(eo <= 0.02 && eht <= 0.02 && eh_ckp <= 0.02 && ea <= 0.02 && eg_fwd <= 0.02, "fwd a/g/o/h/ht rel_l2");
    if (null_h && !reuse_ckpt) {
        std::printf("[PASS] %-28s o=%.4f ht=%.4f a=%.4f g=%.4f (fwd-only null_h)\n",
                    label, eo, eht, ea, eg_fwd);
        return;
    }

    // 2. Test BWD (repeat=2 bit-exact + guard check)
    GuardedDevBuf d_dq, d_dk, d_dv, d_dg, d_db, d_dh0, d_ws;
    d_dq.allocate(ref_dq.size() * 2);
    d_dk.allocate(ref_dk.size() * 2);
    d_dv.allocate(ref_dv.size() * 2);
    d_dg.allocate(ref_dg.size() * 4);
    d_db.allocate(ref_db.size() * 4);
    d_dh0.allocate(ref_dh0.size() * 4);

    FlashQlaBwdParams bp{};
    flash_qla_bwd_params_init(&bp);
    bp.q_ptr = d_q.ptr();
    bp.k_ptr = d_k.ptr();
    bp.v_ptr = d_v.ptr();
    bp.raw_g_ptr = static_cast<const float*>(d_g.ptr());
    bp.beta_ptr = static_cast<const float*>(d_b.ptr());
    bp.dout_ptr = d_do.ptr();
    bp.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
    bp.dht_ptr = static_cast<const float*>(d_dht.ptr());
    bp.cu_seqlens_ptr = static_cast<const int64_t*>(d_cu.ptr());
    bp.chunk_offsets_ptr = static_cast<const int64_t*>(d_co.ptr());
    bp.dq_ptr = d_dq.ptr();
    bp.dk_ptr = d_dk.ptr();
    bp.dv_ptr = d_dv.ptr();
    bp.dg_ptr = static_cast<float*>(d_dg.ptr());
    bp.dbeta_ptr = static_cast<float*>(d_db.ptr());
    bp.dh0_ptr = static_cast<float*>(d_dh0.ptr());
    bp.batch_size = dense_mode ? seq : 1;
    bp.num_tokens = dense_mode ? lengths[0] : tokens;
    bp.num_sequences = seq;
    bp.num_query_heads = hq;
    bp.num_value_heads = hv;
    bp.total_chunks = chunks;
    bp.is_varlen = dense_mode ? 0 : 1;
    if (dense_mode) {
        bp.cu_seqlens_ptr = nullptr;
        bp.chunk_offsets_ptr = nullptr;
    } else if (omit_chunk_offsets) {
        bp.chunk_offsets_ptr = nullptr;
    }
    bp.state_v_first = vk;
    bp.has_initial_state = 1;
    bp.has_dht = 1;
    bp.persistent_blocks = persistent_blocks;
    bp.scale = scale;
    bp.auto_cp = auto_cp;
    bp.num_xcds = num_xcds;
    FlashQlaBwdCkpt bckpt{};
    const FlashQlaBwdCkpt* bckpt_ptr = nullptr;
    if (reuse_ckpt) {
        bckpt.saved_h_ptr = ckpt_ag_only ? nullptr : d_fh.ptr();
        bckpt.saved_a_ptr = d_fa.ptr();
        bckpt.saved_g_ptr = static_cast<const float*>(d_fg.ptr());
        bckpt_ptr = &bckpt;
    }

    const size_t ws_bytes = flash_qla_bwd_workspace_bytes_with_ckpt(&bp, bckpt_ptr);
    d_ws.allocate(ws_bytes);
    check(flash_qla_bwd_bind_workspace_with_ckpt(&bp, bckpt_ptr, d_ws.ptr(), ws_bytes) == FLASH_QLA_STATUS_SUCCESS,
          "bind ws");

    check(flash_qla_bwd_with_ckpt(&bp, bckpt_ptr, nullptr) == FLASH_QLA_STATUS_SUCCESS, "flash_qla_bwd r0");
    check_hip(hipDeviceSynchronize(), "bwd sync r0");
    auto dq0 = d_dq.readback_and_verify_guards("bwd_dq_r0");
    auto dk0 = d_dk.readback_and_verify_guards("bwd_dk_r0");
    auto dv0 = d_dv.readback_and_verify_guards("bwd_dv_r0");
    auto db0 = d_db.readback_and_verify_guards("bwd_db_r0");
    auto dg0 = d_dg.readback_and_verify_guards("bwd_dg_r0");
    auto dh0 = d_dh0.readback_and_verify_guards("bwd_dh0_r0");
    (void)d_ws.readback_and_verify_guards("bwd_ws_r0");

    if (repeats >= 2) {
        d_dq.poison_payload(); d_dk.poison_payload(); d_dv.poison_payload();
        d_db.poison_payload(); d_dg.poison_payload(); d_dh0.poison_payload(); d_ws.poison_payload();
        check(flash_qla_bwd_with_ckpt(&bp, bckpt_ptr, nullptr) == FLASH_QLA_STATUS_SUCCESS, "flash_qla_bwd r1");
        check_hip(hipDeviceSynchronize(), "bwd sync r1");
        check(dq0 == d_dq.readback_and_verify_guards("bwd_dq_r1"), "bwd repeat2 dq");
        check(dk0 == d_dk.readback_and_verify_guards("bwd_dk_r1"), "bwd repeat2 dk");
        check(dv0 == d_dv.readback_and_verify_guards("bwd_dv_r1"), "bwd repeat2 dv");
        check(db0 == d_db.readback_and_verify_guards("bwd_db_r1"), "bwd repeat2 dbeta");
        check(dg0 == d_dg.readback_and_verify_guards("bwd_dg_r1"), "bwd repeat2 dg");
        check(dh0 == d_dh0.readback_and_verify_guards("bwd_dh0_r1"), "bwd repeat2 dh0");
        (void)d_ws.readback_and_verify_guards("bwd_ws_r1");
    }

    const double eq = rel_l2_bf16(dq0, ref_dq);
    const double ek = rel_l2_bf16(dk0, ref_dk);
    const double ev = rel_l2_bf16(dv0, ref_dv);
    const double eb = rel_l2_fp32(db0, ref_db);
    const double eg = rel_l2_fp32(dg0, ref_dg);
    const double eh = rel_l2_fp32(dh0, ref_dh0);
    if (!(eq <= 0.02 && ek <= 0.02 && ev <= 0.02 && eb <= 0.02 && eg <= 0.02 && eh <= 0.02)) {
        std::fprintf(stderr, "[DIAG %s] bwd dq=%.6f dk=%.6f dv=%.6f db=%.6f dg=%.6f dh0=%.6f\n",
                     label, eq, ek, ev, eb, eg, eh);
    }
    check(eq <= 0.02 && ek <= 0.02 && ev <= 0.02 && eb <= 0.02 && eg <= 0.02 && eh <= 0.02,
          "bwd rel_l2 <= 0.02");
    std::printf("[PASS] %-28s o=%.4f dq=%.4f dk=%.4f dv=%.4f db=%.4f dg=%.4f dh0=%.4f\n",
                label, eo, eq, ek, ev, eb, eg, eh);
}

struct GpuDiffStats {
    double err2;
    double ref2;
    float max_abs;
    std::uint32_t non_finite_cnt;
    std::uint32_t first_bad_idx;
    std::uint32_t first_bad_bits;
    std::uint32_t max_idx;
    float max_cand;
    float max_ref;
    std::uint32_t pad;
};
static_assert(sizeof(GpuDiffStats) == 48);

__device__ __forceinline__ float gpu_u01(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return static_cast<float>(x & 0x00ffffffu) * (1.0F / 16777216.0F);
}

__device__ __forceinline__ std::uint16_t gpu_f32_to_bf16_rne(float v) {
    std::uint32_t bits = 0u;
    __builtin_memcpy(&bits, &v, 4);
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

__device__ __forceinline__ float gpu_bf16_to_f32(std::uint16_t h) {
    const std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
    float f = 0.0F;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

__device__ __forceinline__ bool gpu_f32_isfinite_bits(std::uint32_t u) {
    return (u & 0x7f800000u) != 0x7f800000u;
}

__global__ __launch_bounds__(256, 1)
void gpu_fill_uniform_fp32_kernel(float* dst, std::size_t n, float lo, float hi, std::uint32_t seed) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const float span = hi - lo;
    for (std::size_t i = tid; i < n; i += stride) {
        dst[i] = lo + gpu_u01(static_cast<std::uint32_t>(i) ^ seed) * span;
    }
}

__global__ __launch_bounds__(128, 1)
void gpu_fill_all_inputs_kernel(
    std::uint16_t* q, std::uint16_t* k, std::size_t q_rows,
    std::uint16_t* v, std::uint16_t* dout, std::size_t v_elems,
    float* g, float* b, std::size_t g_elems,
    float* h0, float* dht, std::size_t st_elems,
    std::uint32_t seed) {
    __shared__ float smem_sq[128];
    const int d = static_cast<int>(threadIdx.x);
    for (std::size_t row = blockIdx.x; row < q_rows; row += gridDim.x) {
        const std::uint32_t idx = static_cast<std::uint32_t>(row * 128u + static_cast<std::size_t>(d));
        const float vq = (gpu_u01(idx ^ (seed + 1u)) * 2.0F - 1.0F) * 0.08F;
        smem_sq[d] = vq * vq;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (d < s) smem_sq[d] += smem_sq[d + s];
            __syncthreads();
        }
        const float inv_q = (smem_sq[0] > 1e-12F) ? (0.7F / sqrtf(smem_sq[0])) : 0.0F;
        q[row * 128u + static_cast<std::size_t>(d)] = gpu_f32_to_bf16_rne(vq * inv_q);
        __syncthreads();

        const float vk = (gpu_u01(idx ^ (seed + 2u)) * 2.0F - 1.0F) * 0.08F;
        smem_sq[d] = vk * vk;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (d < s) smem_sq[d] += smem_sq[d + s];
            __syncthreads();
        }
        const float inv_k = (smem_sq[0] > 1e-12F) ? (0.7F / sqrtf(smem_sq[0])) : 0.0F;
        k[row * 128u + static_cast<std::size_t>(d)] = gpu_f32_to_bf16_rne(vk * inv_k);
        __syncthreads();
    }

    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * 128u + static_cast<std::size_t>(d);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 128u;
    for (std::size_t i = tid; i < v_elems; i += stride) {
        v[i] = gpu_f32_to_bf16_rne(-0.2F + gpu_u01(static_cast<std::uint32_t>(i) ^ (seed + 3u)) * 0.4F);
        if (dout) {
            dout[i] = gpu_f32_to_bf16_rne(-0.2F + gpu_u01(static_cast<std::uint32_t>(i) ^ (seed + 4u)) * 0.4F);
        }
    }
    for (std::size_t i = tid; i < g_elems; i += stride) {
        g[i] = -0.08F + gpu_u01(static_cast<std::uint32_t>(i) ^ (seed + 5u)) * 0.075F;
        b[i] = 0.15F + gpu_u01(static_cast<std::uint32_t>(i) ^ (seed + 6u)) * 0.30F;
    }
    if (h0 && dht) {
        for (std::size_t i = tid; i < st_elems; i += stride) {
            h0[i] = -0.05F + gpu_u01(static_cast<std::uint32_t>(i) ^ (seed + 7u)) * 0.10F;
            dht[i] = -0.05F + gpu_u01(static_cast<std::uint32_t>(i) ^ (seed + 8u)) * 0.10F;
        }
    }
}

struct CompareItem {
    const void* cand;
    const void* ref;
    std::uint64_t count;
    std::uint32_t is_bf16;
    std::uint32_t pad;
};
struct ComparePack9 {
    CompareItem items[9];
};

__global__ __launch_bounds__(256, 1)
void gpu_compare_9_kernel(ComparePack9 pack, GpuDiffStats* out9) {
    __shared__ double s_err2[256];
    __shared__ double s_ref2[256];
    __shared__ float s_max[256];
    __shared__ float s_max_cand[256];
    __shared__ float s_max_ref[256];
    __shared__ std::uint32_t s_max_idx[256];
    __shared__ std::uint32_t s_bad[256];
    __shared__ std::uint32_t s_idx[256];
    __shared__ std::uint32_t s_bits[256];

    const CompareItem it = pack.items[blockIdx.x];
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t n = static_cast<std::size_t>(it.count);
    double err2 = 0.0;
    double ref2 = 0.0;
    float max_abs = 0.0F;
    float max_cand = 0.0F;
    float max_ref = 0.0F;
    std::uint32_t max_idx = 0xffffffffu;
    std::uint32_t bad = 0u;
    std::uint32_t first_idx = 0xffffffffu;
    std::uint32_t first_bits = 0u;

    if (it.is_bf16 != 0u) {
        const auto* cand = static_cast<const std::uint16_t*>(it.cand);
        const auto* ref = static_cast<const std::uint16_t*>(it.ref);
        for (std::size_t i = static_cast<std::size_t>(tid); i < n; i += 256u) {
            const std::uint16_t cb = cand[i];
            const std::uint16_t rb = ref[i];
            const std::uint32_t cu = static_cast<std::uint32_t>(cb) << 16;
            const std::uint32_t ru = static_cast<std::uint32_t>(rb) << 16;
            if (!gpu_f32_isfinite_bits(cu) || !gpu_f32_isfinite_bits(ru)) {
                ++bad;
                const std::uint32_t cur_idx = static_cast<std::uint32_t>(i);
                if (cur_idx < first_idx) {
                    first_idx = cur_idx;
                    first_bits = !gpu_f32_isfinite_bits(cu) ? static_cast<std::uint32_t>(cb) : static_cast<std::uint32_t>(rb);
                }
                continue;
            }
            const float cf = gpu_bf16_to_f32(cb);
            const float rf = gpu_bf16_to_f32(rb);
            const double d = static_cast<double>(cf) - static_cast<double>(rf);
            err2 += d * d;
            ref2 += static_cast<double>(rf) * static_cast<double>(rf);
            const float ad = fabsf(cf - rf);
            if (ad > max_abs) {
                max_abs = ad;
                max_idx = static_cast<std::uint32_t>(i);
                max_cand = cf;
                max_ref = rf;
            }
        }
    } else {
        const auto* cand = static_cast<const float*>(it.cand);
        const auto* ref = static_cast<const float*>(it.ref);
        for (std::size_t i = static_cast<std::size_t>(tid); i < n; i += 256u) {
            const float cf = cand[i];
            const float rf = ref[i];
            std::uint32_t cu = 0u, ru = 0u;
            __builtin_memcpy(&cu, &cf, 4);
            __builtin_memcpy(&ru, &rf, 4);
            if (!gpu_f32_isfinite_bits(cu) || !gpu_f32_isfinite_bits(ru)) {
                ++bad;
                const std::uint32_t cur_idx = static_cast<std::uint32_t>(i);
                if (cur_idx < first_idx) {
                    first_idx = cur_idx;
                    first_bits = !gpu_f32_isfinite_bits(cu) ? cu : ru;
                }
                continue;
            }
            const double d = static_cast<double>(cf) - static_cast<double>(rf);
            err2 += d * d;
            ref2 += static_cast<double>(rf) * static_cast<double>(rf);
            const float ad = fabsf(cf - rf);
            if (ad > max_abs) {
                max_abs = ad;
                max_idx = static_cast<std::uint32_t>(i);
                max_cand = cf;
                max_ref = rf;
            }
        }
    }

    s_err2[tid] = err2;
    s_ref2[tid] = ref2;
    s_max[tid] = max_abs;
    s_max_idx[tid] = max_idx;
    s_max_cand[tid] = max_cand;
    s_max_ref[tid] = max_ref;
    s_bad[tid] = bad;
    s_idx[tid] = first_idx;
    s_bits[tid] = first_bits;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_err2[tid] += s_err2[tid + s];
            s_ref2[tid] += s_ref2[tid + s];
            if (s_max[tid + s] > s_max[tid]) {
                s_max[tid] = s_max[tid + s];
                s_max_idx[tid] = s_max_idx[tid + s];
                s_max_cand[tid] = s_max_cand[tid + s];
                s_max_ref[tid] = s_max_ref[tid + s];
            }
            s_bad[tid] += s_bad[tid + s];
            if (s_idx[tid + s] < s_idx[tid]) {
                s_idx[tid] = s_idx[tid + s];
                s_bits[tid] = s_bits[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        GpuDiffStats& out = out9[blockIdx.x];
        out.err2 = s_err2[0];
        out.ref2 = s_ref2[0];
        out.max_abs = s_max[0];
        out.non_finite_cnt = s_bad[0];
        out.first_bad_idx = s_idx[0];
        out.first_bad_bits = s_bits[0];
        out.max_idx = s_max_idx[0];
        out.max_cand = s_max_cand[0];
        out.max_ref = s_max_ref[0];
        out.pad = 0u;
    }
}

void gpu_blit_fill_inputs(
    void* d_q, void* d_k, void* d_v, void* d_do, float* d_g, float* d_b,
    float* d_h0, float* d_dht, int batch, int tokens, int hq, int hv, std::uint32_t seed) {
    const std::size_t q_rows = std::size_t(batch) * tokens * hq;
    const std::size_t v_elems = std::size_t(batch) * tokens * hv * 128u;
    const std::size_t g_elems = std::size_t(batch) * tokens * hv;
    const std::size_t st_elems = std::size_t(batch) * hv * 16384u;

    hipLaunchKernelGGL(
        gpu_fill_all_inputs_kernel, dim3(1024), dim3(128), 0, nullptr,
        static_cast<std::uint16_t*>(d_q), static_cast<std::uint16_t*>(d_k), q_rows,
        static_cast<std::uint16_t*>(d_v), static_cast<std::uint16_t*>(d_do), v_elems,
        d_g, d_b, g_elems, d_h0, d_dht, st_elems, seed);
    check_hip(hipGetLastError(), "gpu_blit_fill_inputs launch");
    check_hip(hipDeviceSynchronize(), "gpu_blit_fill_inputs sync");
}

void gpu_compare_pack9(
    const char* label, const char* const (&names)[9],
    const ComparePack9& pack, GpuDiffStats* d_stats9, GpuDiffStats (&out9)[9]) {
    hipLaunchKernelGGL(gpu_compare_9_kernel, dim3(9), dim3(256), 0, nullptr, pack, d_stats9);
    check_hip(hipGetLastError(), "gpu_compare_9 launch");
    check_hip(hipDeviceSynchronize(), "gpu_compare_9 sync");
    check_hip(hipMemcpy(out9, d_stats9, sizeof(GpuDiffStats) * 9u, hipMemcpyDeviceToHost), "copy GpuDiffStats9");
    for (int i = 0; i < 9; ++i) {
        if (out9[i].non_finite_cnt != 0u) {
            std::fprintf(stderr,
                         "[FAIL_GPU_BLIT] %s %s non_finite_cnt=%u first_bad_idx=%u first_bad_bits=0x%x\n",
                         label, names[i], out9[i].non_finite_cnt, out9[i].first_bad_idx, out9[i].first_bad_bits);
            std::exit(1);
        }
    }
}

double gpu_rel_l2(const GpuDiffStats& s) {
    return s.ref2 > 0.0 ? std::sqrt(s.err2 / s.ref2) : std::sqrt(s.err2);
}

void verify_cand_outputs(
    const char* label, bool check_repeat,
    std::size_t q_elems, std::size_t v_elems, std::size_t g_elems, std::size_t h_elems, std::size_t st_elems,
    const void* r_fo, const void* r_fh, const void* r_fht,
    const void* r_dq, const void* r_dk, const void* r_dv,
    const void* r_db, const void* r_dg, const void* r_dh0,
    const void* c0_fo, const void* c0_fh, const void* c0_fht,
    const void* c0_dq, const void* c0_dk, const void* c0_dv,
    const void* c0_db, const void* c0_dg, const void* c0_dh0,
    const void* c1_fo, const void* c1_fh, const void* c1_fht,
    const void* c1_dq, const void* c1_dk, const void* c1_dv,
    const void* c1_db, const void* c1_dg, const void* c1_dh0,
    GpuDiffStats* d_stats9) {
    static const char* const kRefNames[9] = {"o", "h", "ht", "dq", "dk", "dv", "db", "dg", "dh0"};
    static const char* const kRepNames[9] = {"r0r1_o", "r0r1_h", "r0r1_ht", "r0r1_dq", "r0r1_dk", "r0r1_dv", "r0r1_db", "r0r1_dg", "r0r1_dh0"};

    if (check_repeat) {
        const ComparePack9 rep_pack{{
            {c0_fo,  c1_fo,  v_elems,  1u, 0u},
            {c0_fh,  c1_fh,  h_elems,  1u, 0u},
            {c0_fht, c1_fht, st_elems, 0u, 0u},
            {c0_dq,  c1_dq,  q_elems,  1u, 0u},
            {c0_dk,  c1_dk,  q_elems,  1u, 0u},
            {c0_dv,  c1_dv,  v_elems,  1u, 0u},
            {c0_db,  c1_db,  g_elems,  0u, 0u},
            {c0_dg,  c1_dg,  g_elems,  0u, 0u},
            {c0_dh0, c1_dh0, st_elems, 0u, 0u},
        }};
        GpuDiffStats rep[9]{};
        gpu_compare_pack9(label, kRepNames, rep_pack, d_stats9, rep);
        for (int i = 0; i < 9; ++i) {
            if (rep[i].max_abs != 0.0F) {
                std::fprintf(stderr, "[FAIL_GPU_BLIT] %s %s repeat_mismatch max_abs=%g\n",
                             label, kRepNames[i], double(rep[i].max_abs));
                std::exit(1);
            }
        }
    }

    const ComparePack9 ref_pack{{
        {c0_fo,  r_fo,  v_elems,  1u, 0u},
        {c0_fh,  r_fh,  h_elems,  1u, 0u},
        {c0_fht, r_fht, st_elems, 0u, 0u},
        {c0_dq,  r_dq,  q_elems,  1u, 0u},
        {c0_dk,  r_dk,  q_elems,  1u, 0u},
        {c0_dv,  r_dv,  v_elems,  1u, 0u},
        {c0_db,  r_db,  g_elems,  0u, 0u},
        {c0_dg,  r_dg,  g_elems,  0u, 0u},
        {c0_dh0, r_dh0, st_elems, 0u, 0u},
    }};
    GpuDiffStats ref_st[9]{};
    gpu_compare_pack9(label, kRefNames, ref_pack, d_stats9, ref_st);
    double rel[9]{};
    bool any_fail = false;
    for (int i = 0; i < 9; ++i) {
        rel[i] = gpu_rel_l2(ref_st[i]);
        if (!(rel[i] <= 0.015)) any_fail = true;
    }
    if (any_fail) {
        std::fprintf(
            stderr,
            "[FAIL_GPU_BLIT] %-24s o=%.6f h=%.6f ht=%.6f dq=%.6f dk=%.6f dv=%.6f db=%.6f dg=%.6f dh0=%.6f\n",
            label, rel[0], rel[1], rel[2], rel[3], rel[4], rel[5], rel[6], rel[7], rel[8]);
        for (int i = 0; i < 9; ++i) {
            if (!(rel[i] <= 0.015)) {
                std::fprintf(
                    stderr,
                    "[FAIL_GPU_BLIT_DETAIL] %s %s rel_l2=%.6f max_abs=%.6f max_idx=%u cand=%.6f ref=%.6f\n",
                    label, kRefNames[i], rel[i], double(ref_st[i].max_abs),
                    ref_st[i].max_idx, double(ref_st[i].max_cand), double(ref_st[i].max_ref));
            }
        }
        std::fflush(stderr);
        std::exit(1);
    }

    std::printf(
        "[PASS_GPU_BLIT] %-24s o=%.4f h=%.4f ht=%.4f dq=%.4f dk=%.4f dv=%.4f db=%.4f dg=%.4f dh0=%.4f\n",
        label, rel[0], rel[1], rel[2], rel[3], rel[4], rel[5], rel[6], rel[7], rel[8]);
    std::fflush(stdout);
}

__global__ __launch_bounds__(128, 1)
void gpu_naive_fwd_bwd_head_kernel(
    const std::uint16_t* q,
    const std::uint16_t* k,
    const std::uint16_t* v,
    const std::uint16_t* dout,
    const float* raw_g,
    const float* beta,
    const float* h0,
    const float* dht,
    int tokens,
    int hq,
    int hv,
    int vk,
    float scale,
    std::uint16_t* o_out,
    std::uint16_t* h_chk_out,
    float* ht_out,
    std::uint16_t* dv_out,
    float* dbeta_out,
    float* dg_out,
    float* dh0_out,
    float* g_H_hist,
    float* g_D,
    float* g_res,
    float* g_dq_head,
    float* g_dk_head) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_do[128];
    __shared__ float s_res[128];
    __shared__ float s_dv[128];
    __shared__ float s_red1[128];
    __shared__ float s_dg16[16];
    __shared__ float s_wave_red[2][16][4];

    const int head = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int qh = head / (hv / hq);
    const std::size_t h_hist_base = static_cast<std::size_t>(head) * static_cast<std::size_t>(tokens + 1) * 16384u;
    const std::size_t d_base = static_cast<std::size_t>(head) * 16384u;

    for (int dk = 0; dk < 128; ++dk) {
        const int j = vk ? (tid * 128 + dk) : (dk * 128 + tid);
        g_H_hist[h_hist_base + static_cast<std::size_t>(dk) * 128u + tid] = h0[d_base + j];
    }
    __syncthreads();

    for (int t = 0; t < tokens; ++t) {
        const std::size_t slot = static_cast<std::size_t>(t) * hv + head;
        const std::size_t qs = (static_cast<std::size_t>(t) * hq + qh) * 128u;
        const std::size_t h_cur = h_hist_base + static_cast<std::size_t>(t) * 16384u;
        const std::size_t h_nxt = h_cur + 16384u;
        const float alpha = expf(raw_g[slot]);
        const float bval = beta[slot];
        s_q[tid] = gpu_bf16_to_f32(q[qs + tid]);
        s_k[tid] = gpu_bf16_to_f32(k[qs + tid]);
        s_v[tid] = gpu_bf16_to_f32(v[slot * 128u + tid]);
        __syncthreads();

        if ((t & 31) == 0) {
            const std::size_t ck = (static_cast<std::size_t>(t >> 5) * hv + head) * 16384u;
            for (int dk = 0; dk < 128; ++dk) {
                const int j = vk ? (tid * 128 + dk) : (dk * 128 + tid);
                h_chk_out[ck + j] = gpu_f32_to_bf16_rne(g_H_hist[h_cur + static_cast<std::size_t>(dk) * 128u + tid]);
            }
        }

        float dot = 0.0F;
        for (int dk = 0; dk < 128; ++dk) {
            dot += s_k[dk] * (alpha * g_H_hist[h_cur + static_cast<std::size_t>(dk) * 128u + tid]);
        }
        const float r_dv = s_v[tid] - dot;
        g_res[slot * 128u + tid] = r_dv;
        const float yv = bval * r_dv;

        float od = 0.0F;
        for (int dk = 0; dk < 128; ++dk) {
            const std::size_t off = static_cast<std::size_t>(dk) * 128u + tid;
            const float h_new = alpha * g_H_hist[h_cur + off] + s_k[dk] * yv;
            g_H_hist[h_nxt + off] = h_new;
            od += s_q[dk] * h_new;
        }
        o_out[slot * 128u + tid] = gpu_f32_to_bf16_rne(scale * od);
        __syncthreads();
    }

    {
        const std::size_t h_fin = h_hist_base + static_cast<std::size_t>(tokens) * 16384u;
        for (int dk = 0; dk < 128; ++dk) {
            const int j = vk ? (tid * 128 + dk) : (dk * 128 + tid);
            ht_out[d_base + j] = g_H_hist[h_fin + static_cast<std::size_t>(dk) * 128u + tid];
            g_D[d_base + static_cast<std::size_t>(dk) * 128u + tid] = dht[d_base + j];
        }
    }
    __syncthreads();

    for (int t = tokens - 1; t >= 0; --t) {
        const std::size_t slot = static_cast<std::size_t>(t) * hv + head;
        const std::size_t qs = (static_cast<std::size_t>(t) * hq + qh) * 128u;
        const std::size_t h_pre = h_hist_base + static_cast<std::size_t>(t) * 16384u;
        const std::size_t h_old = h_pre + 16384u;
        const float alpha = expf(raw_g[slot]);
        const float bval = beta[slot];

        s_q[tid] = gpu_bf16_to_f32(q[qs + tid]);
        s_k[tid] = gpu_bf16_to_f32(k[qs + tid]);
        s_do[tid] = gpu_bf16_to_f32(dout[slot * 128u + tid]);
        s_res[tid] = g_res[slot * 128u + tid];
        __syncthreads();

        float dy = 0.0F;
        const float do_dv = s_do[tid];
        for (int dk = 0; dk < 128; ++dk) {
            const std::size_t off = d_base + static_cast<std::size_t>(dk) * 128u + tid;
            const float d_cur = g_D[off] + scale * s_q[dk] * do_dv;
            g_D[off] = d_cur;
            dy += s_k[dk] * d_cur;
        }
        const float dvv_cur = bval * dy;
        s_dv[tid] = dvv_cur;
        dv_out[slot * 128u + tid] = gpu_f32_to_bf16_rne(dvv_cur);
        s_red1[tid] = dy * s_res[tid];
        __syncthreads();

        const float yv = bval * s_res[tid];
        float dg_tok = 0.0F;
        for (int dk0 = 0; dk0 < 128; dk0 += 16) {
#pragma unroll
            for (int u = 0; u < 16; ++u) {
                const int dk = dk0 + u;
                const std::size_t off = static_cast<std::size_t>(dk) * 128u + tid;
                const float p = alpha * g_H_hist[h_pre + off];
                const float old = g_H_hist[h_old + off];
                const float dh = g_D[d_base + off];
                const float key = s_k[dk];
                const float dp = dh - key * dvv_cur;
                g_D[d_base + off] = alpha * dp;

                float r_dq = do_dv * old;
                float r_dk1 = dh * yv;
                float r_dk2 = p * dvv_cur;
                float r_dg = dp * p;
#pragma unroll
                for (int sh = 32; sh > 0; sh >>= 1) {
                    r_dq += __shfl_xor(r_dq, sh);
                    r_dk1 += __shfl_xor(r_dk1, sh);
                    r_dk2 += __shfl_xor(r_dk2, sh);
                    r_dg += __shfl_xor(r_dg, sh);
                }
                if (lane == 0) {
                    s_wave_red[wave][u][0] = r_dq;
                    s_wave_red[wave][u][1] = r_dk1;
                    s_wave_red[wave][u][2] = r_dk2;
                    s_wave_red[wave][u][3] = r_dg;
                }
            }
            __syncthreads();
            if (tid < 16) {
                const int dk = dk0 + tid;
                const float dq = s_wave_red[0][tid][0] + s_wave_red[1][tid][0];
                const float dk1 = s_wave_red[0][tid][1] + s_wave_red[1][tid][1];
                const float dk2 = s_wave_red[0][tid][2] + s_wave_red[1][tid][2];
                const float dg = s_wave_red[0][tid][3] + s_wave_red[1][tid][3];
                g_dq_head[slot * 128u + dk] = scale * dq;
                g_dk_head[slot * 128u + dk] = dk1 - dk2;
                dg_tok += dg;
            }
            __syncthreads();
        }
        if (tid < 16) s_dg16[tid] = dg_tok;
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) s_red1[tid] += s_red1[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            dbeta_out[slot] = s_red1[0];
            float dg_sum = 0.0F;
            for (int u = 0; u < 16; ++u) dg_sum += s_dg16[u];
            dg_out[slot] = dg_sum;
        }
        __syncthreads();
    }

    for (int dk = 0; dk < 128; ++dk) {
        const int j = vk ? (tid * 128 + dk) : (dk * 128 + tid);
        dh0_out[d_base + j] = g_D[d_base + static_cast<std::size_t>(dk) * 128u + tid];
    }
}

__global__ __launch_bounds__(256, 1)
void gpu_naive_gqa_reduce_bf16_kernel(
    const float* dq_head,
    const float* dk_head,
    std::size_t q_elems,
    int hq,
    int hv,
    std::uint16_t* dq_out,
    std::uint16_t* dk_out) {
    const int group = hv / hq;
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < q_elems; i += stride) {
        const std::size_t dk = i & 127u;
        const std::size_t qh = (i >> 7) % static_cast<std::size_t>(hq);
        const std::size_t t = i / (static_cast<std::size_t>(hq) * 128u);
        float sq = 0.0F, sk = 0.0F;
        for (int g = 0; g < group; ++g) {
            const std::size_t at = (t * hv + qh * group + g) * 128u + dk;
            sq += dq_head[at];
            sk += dk_head[at];
        }
        dq_out[i] = gpu_f32_to_bf16_rne(sq);
        dk_out[i] = gpu_f32_to_bf16_rne(sk);
    }
}

void run_gpu_naive_oracle_one(
    const char* label, int tokens, int hq, int hv, int vk, int cap, int auto_cp, int xcds,
    std::uint32_t seed, bool check_repeat) {
    const int batch = 1;
    const int chunks = (tokens + 31) / 32;
    const float scale = 0.0883883461356163F;
    const std::size_t q_elems = std::size_t(tokens) * hq * 128u;
    const std::size_t v_elems = std::size_t(tokens) * hv * 128u;
    const std::size_t g_elems = std::size_t(tokens) * hv;
    const std::size_t a_elems = std::size_t(tokens) * hv * 32u;
    const std::size_t h_elems = std::size_t(chunks) * hv * 16384u;
    const std::size_t st_elems = std::size_t(hv) * 16384u;

    void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_do = nullptr;
    void *d_g = nullptr, *d_b = nullptr, *d_h0 = nullptr, *d_dht = nullptr;
    void *d_fa = nullptr, *d_fg = nullptr;
    void *d_ref_fo = nullptr, *d_ref_fh = nullptr, *d_ref_fht = nullptr;
    void *d_ref_dq = nullptr, *d_ref_dk = nullptr, *d_ref_dv = nullptr, *d_ref_db = nullptr, *d_ref_dg = nullptr, *d_ref_dh0 = nullptr;
    void *d_c0_fo = nullptr, *d_c0_fh = nullptr, *d_c0_fht = nullptr;
    void *d_c0_dq = nullptr, *d_c0_dk = nullptr, *d_c0_dv = nullptr, *d_c0_db = nullptr, *d_c0_dg = nullptr, *d_c0_dh0 = nullptr;
    void *d_c1_fo = nullptr, *d_c1_fh = nullptr, *d_c1_fht = nullptr;
    void *d_c1_dq = nullptr, *d_c1_dk = nullptr, *d_c1_dv = nullptr, *d_c1_db = nullptr, *d_c1_dg = nullptr, *d_c1_dh0 = nullptr;
    void *d_c_fws = nullptr, *d_c_bws = nullptr;
    float *d_n_h_hist = nullptr, *d_n_D = nullptr, *d_n_res = nullptr, *d_n_dqh = nullptr, *d_n_dkh = nullptr;
    GpuDiffStats* d_stats9 = nullptr;

    check_hip(hipMalloc(&d_q, q_elems * 2u), "q");
    check_hip(hipMalloc(&d_k, q_elems * 2u), "k");
    check_hip(hipMalloc(&d_v, v_elems * 2u), "v");
    check_hip(hipMalloc(&d_do, v_elems * 2u), "do");
    check_hip(hipMalloc(&d_g, g_elems * 4u), "g");
    check_hip(hipMalloc(&d_b, g_elems * 4u), "b");
    check_hip(hipMalloc(&d_h0, st_elems * 4u), "h0");
    check_hip(hipMalloc(&d_dht, st_elems * 4u), "dht");
    check_hip(hipMalloc(&d_fa, a_elems * 2u), "fa");
    check_hip(hipMalloc(&d_fg, g_elems * 4u), "fg");

    check_hip(hipMalloc(&d_ref_fo, v_elems * 2u), "ref_fo");
    check_hip(hipMalloc(&d_ref_fh, h_elems * 2u), "ref_fh");
    check_hip(hipMalloc(&d_ref_fht, st_elems * 4u), "ref_fht");
    check_hip(hipMalloc(&d_ref_dq, q_elems * 2u), "ref_dq");
    check_hip(hipMalloc(&d_ref_dk, q_elems * 2u), "ref_dk");
    check_hip(hipMalloc(&d_ref_dv, v_elems * 2u), "ref_dv");
    check_hip(hipMalloc(&d_ref_db, g_elems * 4u), "ref_db");
    check_hip(hipMalloc(&d_ref_dg, g_elems * 4u), "ref_dg");
    check_hip(hipMalloc(&d_ref_dh0, st_elems * 4u), "ref_dh0");

    check_hip(hipMalloc(&d_c0_fo, v_elems * 2u), "c0_fo");
    check_hip(hipMalloc(&d_c0_fh, h_elems * 2u), "c0_fh");
    check_hip(hipMalloc(&d_c0_fht, st_elems * 4u), "c0_fht");
    check_hip(hipMalloc(&d_c0_dq, q_elems * 2u), "c0_dq");
    check_hip(hipMalloc(&d_c0_dk, q_elems * 2u), "c0_dk");
    check_hip(hipMalloc(&d_c0_dv, v_elems * 2u), "c0_dv");
    check_hip(hipMalloc(&d_c0_db, g_elems * 4u), "c0_db");
    check_hip(hipMalloc(&d_c0_dg, g_elems * 4u), "c0_dg");
    check_hip(hipMalloc(&d_c0_dh0, st_elems * 4u), "c0_dh0");

    if (check_repeat) {
        check_hip(hipMalloc(&d_c1_fo, v_elems * 2u), "c1_fo");
        check_hip(hipMalloc(&d_c1_fh, h_elems * 2u), "c1_fh");
        check_hip(hipMalloc(&d_c1_fht, st_elems * 4u), "c1_fht");
        check_hip(hipMalloc(&d_c1_dq, q_elems * 2u), "c1_dq");
        check_hip(hipMalloc(&d_c1_dk, q_elems * 2u), "c1_dk");
        check_hip(hipMalloc(&d_c1_dv, v_elems * 2u), "c1_dv");
        check_hip(hipMalloc(&d_c1_db, g_elems * 4u), "c1_db");
        check_hip(hipMalloc(&d_c1_dg, g_elems * 4u), "c1_dg");
        check_hip(hipMalloc(&d_c1_dh0, st_elems * 4u), "c1_dh0");
    }

    check_hip(hipMalloc(&d_n_h_hist, std::size_t(hv) * (tokens + 1) * 16384u * 4u), "n_h_hist");
    check_hip(hipMalloc(&d_n_D, st_elems * 4u), "n_D");
    check_hip(hipMalloc(&d_n_res, v_elems * 4u), "n_res");
    check_hip(hipMalloc(&d_n_dqh, v_elems * 4u), "n_dqh");
    check_hip(hipMalloc(&d_n_dkh, v_elems * 4u), "n_dkh");
    check_hip(hipMalloc(&d_stats9, sizeof(GpuDiffStats) * 9u), "d_stats9");

    gpu_blit_fill_inputs(
        d_q, d_k, d_v, d_do, static_cast<float*>(d_g), static_cast<float*>(d_b),
        static_cast<float*>(d_h0), static_cast<float*>(d_dht), batch, tokens, hq, hv, seed);

    hipLaunchKernelGGL(
        gpu_naive_fwd_bwd_head_kernel, dim3(hv), dim3(128), 0, nullptr,
        static_cast<const std::uint16_t*>(d_q),
        static_cast<const std::uint16_t*>(d_k),
        static_cast<const std::uint16_t*>(d_v),
        static_cast<const std::uint16_t*>(d_do),
        static_cast<const float*>(d_g),
        static_cast<const float*>(d_b),
        static_cast<const float*>(d_h0),
        static_cast<const float*>(d_dht),
        tokens, hq, hv, vk, scale,
        static_cast<std::uint16_t*>(d_ref_fo),
        static_cast<std::uint16_t*>(d_ref_fh),
        static_cast<float*>(d_ref_fht),
        static_cast<std::uint16_t*>(d_ref_dv),
        static_cast<float*>(d_ref_db),
        static_cast<float*>(d_ref_dg),
        static_cast<float*>(d_ref_dh0),
        d_n_h_hist, d_n_D, d_n_res, d_n_dqh, d_n_dkh);
    check_hip(hipGetLastError(), "gpu_naive_fwd_bwd_head launch");

    const unsigned red_blocks = static_cast<unsigned>(std::min<std::size_t>((q_elems + 255u) / 256u, 4096u));
    hipLaunchKernelGGL(
        gpu_naive_gqa_reduce_bf16_kernel, dim3(red_blocks), dim3(256), 0, nullptr,
        d_n_dqh, d_n_dkh, q_elems, hq, hv,
        static_cast<std::uint16_t*>(d_ref_dq),
        static_cast<std::uint16_t*>(d_ref_dk));
    check_hip(hipGetLastError(), "gpu_naive_gqa_reduce launch");
    check_hip(hipDeviceSynchronize(), "gpu_naive oracle sync");

    auto make_fp = [&](void* fo, void* fh, void* fht) {
        FlashQlaFwdParams fp{};
        flash_qla_fwd_params_init(&fp);
        fp.q_ptr = d_q; fp.k_ptr = d_k; fp.v_ptr = d_v;
        fp.raw_g_ptr = static_cast<const float*>(d_g);
        fp.beta_ptr = static_cast<const float*>(d_b);
        fp.initial_state_ptr = static_cast<const float*>(d_h0);
        fp.a_ptr = d_fa; fp.g_ptr = static_cast<float*>(d_fg);
        fp.o_ptr = fo; fp.h_ptr = fh; fp.ht_ptr = static_cast<float*>(fht);
        fp.batch_size = batch; fp.num_tokens = tokens; fp.num_sequences = 1;
        fp.num_query_heads = hq; fp.num_value_heads = hv; fp.total_chunks = chunks;
        fp.is_varlen = 0; fp.state_v_first = vk;
        fp.persistent_blocks = cap; fp.scale = scale;
        fp.auto_cp = auto_cp; fp.num_xcds = xcds;
        return fp;
    };

    auto make_bp = [&](void* dq, void* dk, void* dv, void* db, void* dg, void* dh0) {
        FlashQlaBwdParams bp{};
        flash_qla_bwd_params_init(&bp);
        bp.q_ptr = d_q; bp.k_ptr = d_k; bp.v_ptr = d_v;
        bp.raw_g_ptr = static_cast<const float*>(d_g);
        bp.beta_ptr = static_cast<const float*>(d_b);
        bp.dout_ptr = d_do;
        bp.initial_state_ptr = static_cast<const float*>(d_h0);
        bp.dht_ptr = static_cast<const float*>(d_dht);
        bp.dq_ptr = dq; bp.dk_ptr = dk; bp.dv_ptr = dv;
        bp.dg_ptr = static_cast<float*>(dg);
        bp.dbeta_ptr = static_cast<float*>(db);
        bp.dh0_ptr = static_cast<float*>(dh0);
        bp.batch_size = batch; bp.num_tokens = tokens; bp.num_sequences = 1;
        bp.num_query_heads = hq; bp.num_value_heads = hv;
        bp.total_chunks = chunks;
        bp.is_varlen = 0; bp.state_v_first = vk;
        bp.has_initial_state = 1; bp.has_dht = 1;
        bp.persistent_blocks = cap; bp.scale = scale;
        bp.auto_cp = auto_cp; bp.num_xcds = xcds;
        return bp;
    };

    FlashQlaFwdParams c0_fp = make_fp(d_c0_fo, d_c0_fh, d_c0_fht);
    const size_t c_fws_bytes = flash_qla_fwd_workspace_bytes(&c0_fp);
    if (c_fws_bytes > 0) {
        check_hip(hipMalloc(&d_c_fws, c_fws_bytes), "oracle c_fws");
        check(flash_qla_fwd_bind_workspace(&c0_fp, d_c_fws, c_fws_bytes) == FLASH_QLA_STATUS_SUCCESS, "oracle fws0 bind");
    }
    check(flash_qla_fwd(&c0_fp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "oracle cand fwd r0");
    check_hip(hipDeviceSynchronize(), "oracle cand fwd r0 sync");

    if (check_repeat) {
        FlashQlaFwdParams c1_fp = make_fp(d_c1_fo, d_c1_fh, d_c1_fht);
        if (c_fws_bytes > 0) {
            check(flash_qla_fwd_bind_workspace(&c1_fp, d_c_fws, c_fws_bytes) == FLASH_QLA_STATUS_SUCCESS, "oracle fws1 bind");
        }
        check(flash_qla_fwd(&c1_fp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "oracle cand fwd r1");
        check_hip(hipDeviceSynchronize(), "oracle cand fwd r1 sync");
    }

    FlashQlaBwdParams c0_bp = make_bp(d_c0_dq, d_c0_dk, d_c0_dv, d_c0_db, d_c0_dg, d_c0_dh0);
    const size_t c_bws_bytes = flash_qla_bwd_workspace_bytes(&c0_bp);
    check_hip(hipMalloc(&d_c_bws, c_bws_bytes), "oracle c_bws");
    check(flash_qla_bwd_bind_workspace(&c0_bp, d_c_bws, c_bws_bytes) == FLASH_QLA_STATUS_SUCCESS, "oracle bws0 bind");
    check(flash_qla_bwd(&c0_bp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "oracle cand bwd r0");
    check_hip(hipDeviceSynchronize(), "oracle cand bwd r0 sync");

    if (check_repeat) {
        FlashQlaBwdParams c1_bp = make_bp(d_c1_dq, d_c1_dk, d_c1_dv, d_c1_db, d_c1_dg, d_c1_dh0);
        check(flash_qla_bwd_bind_workspace(&c1_bp, d_c_bws, c_bws_bytes) == FLASH_QLA_STATUS_SUCCESS, "oracle bws1 bind");
        check(flash_qla_bwd(&c1_bp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "oracle cand bwd r1");
        check_hip(hipDeviceSynchronize(), "oracle cand bwd r1 sync");
    }

    verify_cand_outputs(
        label, check_repeat, q_elems, v_elems, g_elems, h_elems, st_elems,
        d_ref_fo, d_ref_fh, d_ref_fht, d_ref_dq, d_ref_dk, d_ref_dv, d_ref_db, d_ref_dg, d_ref_dh0,
        d_c0_fo,  d_c0_fh,  d_c0_fht,  d_c0_dq,  d_c0_dk,  d_c0_dv,  d_c0_db,  d_c0_dg,  d_c0_dh0,
        d_c1_fo,  d_c1_fh,  d_c1_fht,  d_c1_dq,  d_c1_dk,  d_c1_dv,  d_c1_db,  d_c1_dg,  d_c1_dh0,
        d_stats9);

    for (void* p : {d_q, d_k, d_v, d_do, d_g, d_b, d_h0, d_dht, d_fa, d_fg,
                    d_ref_fo, d_ref_fh, d_ref_fht, d_ref_dq, d_ref_dk, d_ref_dv, d_ref_db, d_ref_dg, d_ref_dh0,
                    d_c0_fo, d_c0_fh, d_c0_fht, d_c0_dq, d_c0_dk, d_c0_dv, d_c0_db, d_c0_dg, d_c0_dh0,
                    d_c1_fo, d_c1_fh, d_c1_fht, d_c1_dq, d_c1_dk, d_c1_dv, d_c1_db, d_c1_dg, d_c1_dh0,
                    d_c_fws, d_c_bws,
                    static_cast<void*>(d_n_h_hist), static_cast<void*>(d_n_D),
                    static_cast<void*>(d_n_res), static_cast<void*>(d_n_dqh),
                    static_cast<void*>(d_n_dkh), static_cast<void*>(d_stats9)}) {
        if (p) (void)hipFree(p);
    }
}

void run_gpu_blit_one(
    const char* label, int tokens, int hq, int hv, int vk, int cap,
    std::uint32_t seed, bool check_repeat, int num_xcds = 2) {
    const int batch = 1;
    const int chunks = (tokens + 31) / 32;
    const float scale = 0.0883883461356163F;
    const std::size_t q_elems = std::size_t(tokens) * hq * 128u;
    const std::size_t v_elems = std::size_t(tokens) * hv * 128u;
    const std::size_t g_elems = std::size_t(tokens) * hv;
    const std::size_t a_elems = std::size_t(tokens) * hv * 32u;
    const std::size_t h_elems = std::size_t(chunks) * hv * 16384u;
    const std::size_t st_elems = std::size_t(batch) * hv * 16384u;

    void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_do = nullptr;
    void *d_g = nullptr, *d_b = nullptr, *d_h0 = nullptr, *d_dht = nullptr;
    void *d_fa = nullptr, *d_fg = nullptr;
    void *d_ref_fo = nullptr, *d_ref_fh = nullptr, *d_ref_fht = nullptr;
    void *d_ref_dq = nullptr, *d_ref_dk = nullptr, *d_ref_dv = nullptr, *d_ref_db = nullptr, *d_ref_dg = nullptr, *d_ref_dh0 = nullptr;
    void *d_c0_fo = nullptr, *d_c0_fh = nullptr, *d_c0_fht = nullptr;
    void *d_c0_dq = nullptr, *d_c0_dk = nullptr, *d_c0_dv = nullptr, *d_c0_db = nullptr, *d_c0_dg = nullptr, *d_c0_dh0 = nullptr;
    void *d_c1_fo = nullptr, *d_c1_fh = nullptr, *d_c1_fht = nullptr;
    void *d_c1_dq = nullptr, *d_c1_dk = nullptr, *d_c1_dv = nullptr, *d_c1_db = nullptr, *d_c1_dg = nullptr, *d_c1_dh0 = nullptr;
    void *d_ref_bws = nullptr, *d_c_fws = nullptr, *d_c_bws = nullptr;
    GpuDiffStats* d_stats9 = nullptr;

    check_hip(hipMalloc(&d_q, q_elems * 2u), "q");
    check_hip(hipMalloc(&d_k, q_elems * 2u), "k");
    check_hip(hipMalloc(&d_v, v_elems * 2u), "v");
    check_hip(hipMalloc(&d_do, v_elems * 2u), "do");
    check_hip(hipMalloc(&d_g, g_elems * 4u), "g");
    check_hip(hipMalloc(&d_b, g_elems * 4u), "b");
    check_hip(hipMalloc(&d_h0, st_elems * 4u), "h0");
    check_hip(hipMalloc(&d_dht, st_elems * 4u), "dht");
    check_hip(hipMalloc(&d_fa, a_elems * 2u), "fa");
    check_hip(hipMalloc(&d_fg, g_elems * 4u), "fg");

    check_hip(hipMalloc(&d_ref_fo, v_elems * 2u), "ref_fo");
    check_hip(hipMalloc(&d_ref_fh, h_elems * 2u), "ref_fh");
    check_hip(hipMalloc(&d_ref_fht, st_elems * 4u), "ref_fht");
    check_hip(hipMalloc(&d_ref_dq, q_elems * 2u), "ref_dq");
    check_hip(hipMalloc(&d_ref_dk, q_elems * 2u), "ref_dk");
    check_hip(hipMalloc(&d_ref_dv, v_elems * 2u), "ref_dv");
    check_hip(hipMalloc(&d_ref_db, g_elems * 4u), "ref_db");
    check_hip(hipMalloc(&d_ref_dg, g_elems * 4u), "ref_dg");
    check_hip(hipMalloc(&d_ref_dh0, st_elems * 4u), "ref_dh0");

    check_hip(hipMalloc(&d_c0_fo, v_elems * 2u), "c0_fo");
    check_hip(hipMalloc(&d_c0_fh, h_elems * 2u), "c0_fh");
    check_hip(hipMalloc(&d_c0_fht, st_elems * 4u), "c0_fht");
    check_hip(hipMalloc(&d_c0_dq, q_elems * 2u), "c0_dq");
    check_hip(hipMalloc(&d_c0_dk, q_elems * 2u), "c0_dk");
    check_hip(hipMalloc(&d_c0_dv, v_elems * 2u), "c0_dv");
    check_hip(hipMalloc(&d_c0_db, g_elems * 4u), "c0_db");
    check_hip(hipMalloc(&d_c0_dg, g_elems * 4u), "c0_dg");
    check_hip(hipMalloc(&d_c0_dh0, st_elems * 4u), "c0_dh0");

    if (check_repeat) {
        check_hip(hipMalloc(&d_c1_fo, v_elems * 2u), "c1_fo");
        check_hip(hipMalloc(&d_c1_fh, h_elems * 2u), "c1_fh");
        check_hip(hipMalloc(&d_c1_fht, st_elems * 4u), "c1_fht");
        check_hip(hipMalloc(&d_c1_dq, q_elems * 2u), "c1_dq");
        check_hip(hipMalloc(&d_c1_dk, q_elems * 2u), "c1_dk");
        check_hip(hipMalloc(&d_c1_dv, v_elems * 2u), "c1_dv");
        check_hip(hipMalloc(&d_c1_db, g_elems * 4u), "c1_db");
        check_hip(hipMalloc(&d_c1_dg, g_elems * 4u), "c1_dg");
        check_hip(hipMalloc(&d_c1_dh0, st_elems * 4u), "c1_dh0");
    }
    check_hip(hipMalloc(&d_stats9, sizeof(GpuDiffStats) * 9u), "d_stats9");

    gpu_blit_fill_inputs(
        d_q, d_k, d_v, d_do, static_cast<float*>(d_g), static_cast<float*>(d_b),
        static_cast<float*>(d_h0), static_cast<float*>(d_dht), batch, tokens, hq, hv, seed);

    auto make_fp = [&](void* fo, void* fh, void* fht, int auto_cp, int xcds) {
        FlashQlaFwdParams fp{};
        flash_qla_fwd_params_init(&fp);
        fp.q_ptr = d_q; fp.k_ptr = d_k; fp.v_ptr = d_v;
        fp.raw_g_ptr = static_cast<const float*>(d_g);
        fp.beta_ptr = static_cast<const float*>(d_b);
        fp.initial_state_ptr = static_cast<const float*>(d_h0);
        fp.a_ptr = d_fa; fp.g_ptr = static_cast<float*>(d_fg);
        fp.o_ptr = fo; fp.h_ptr = fh; fp.ht_ptr = static_cast<float*>(fht);
        fp.batch_size = batch; fp.num_tokens = tokens; fp.num_sequences = 1;
        fp.num_query_heads = hq; fp.num_value_heads = hv; fp.total_chunks = chunks;
        fp.is_varlen = 0; fp.state_v_first = vk;
        fp.persistent_blocks = cap; fp.scale = scale;
        fp.auto_cp = auto_cp; fp.num_xcds = xcds;
        return fp;
    };

    auto make_bp = [&](void* dq, void* dk, void* dv, void* db, void* dg, void* dh0, int auto_cp, int xcds) {
        FlashQlaBwdParams bp{};
        flash_qla_bwd_params_init(&bp);
        bp.q_ptr = d_q; bp.k_ptr = d_k; bp.v_ptr = d_v;
        bp.raw_g_ptr = static_cast<const float*>(d_g);
        bp.beta_ptr = static_cast<const float*>(d_b);
        bp.dout_ptr = d_do;
        bp.initial_state_ptr = static_cast<const float*>(d_h0);
        bp.dht_ptr = static_cast<const float*>(d_dht);
        bp.dq_ptr = dq; bp.dk_ptr = dk; bp.dv_ptr = dv;
        bp.dg_ptr = static_cast<float*>(dg);
        bp.dbeta_ptr = static_cast<float*>(db);
        bp.dh0_ptr = static_cast<float*>(dh0);
        bp.batch_size = batch; bp.num_tokens = tokens; bp.num_sequences = 1;
        bp.num_query_heads = hq; bp.num_value_heads = hv; bp.total_chunks = chunks;
        bp.is_varlen = 0; bp.state_v_first = vk;
        bp.has_initial_state = 1; bp.has_dht = 1;
        bp.persistent_blocks = cap; bp.scale = scale;
        bp.auto_cp = auto_cp; bp.num_xcds = xcds;
        return bp;
    };

    FlashQlaFwdParams ref_fp = make_fp(d_ref_fo, d_ref_fh, d_ref_fht, 0, 1);
    check(flash_qla_fwd(&ref_fp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "blit ref fwd");
    check_hip(hipDeviceSynchronize(), "blit ref fwd sync");

    FlashQlaBwdParams ref_bp = make_bp(d_ref_dq, d_ref_dk, d_ref_dv, d_ref_db, d_ref_dg, d_ref_dh0, 0, 1);
    const size_t ref_bws_bytes = flash_qla_bwd_workspace_bytes(&ref_bp);
    check_hip(hipMalloc(&d_ref_bws, ref_bws_bytes), "ref_bws");
    check(flash_qla_bwd_bind_workspace(&ref_bp, d_ref_bws, ref_bws_bytes) == FLASH_QLA_STATUS_SUCCESS, "ref bind");
    check(flash_qla_bwd(&ref_bp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "blit ref bwd");
    check_hip(hipDeviceSynchronize(), "blit ref bwd sync");

    FlashQlaFwdParams c_fp = make_fp(d_c0_fo, d_c0_fh, d_c0_fht, 1, num_xcds);
    const size_t c_fws_bytes = flash_qla_fwd_workspace_bytes(&c_fp);
    if (c_fws_bytes > 0) {
        check_hip(hipMalloc(&d_c_fws, c_fws_bytes), "c_fws");
        check(flash_qla_fwd_bind_workspace(&c_fp, d_c_fws, c_fws_bytes) == FLASH_QLA_STATUS_SUCCESS, "c fws bind");
    }
    check(flash_qla_fwd(&c_fp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "blit cand fwd r0");
    check_hip(hipDeviceSynchronize(), "blit cand fwd r0 sync");

    if (check_repeat) {
        FlashQlaFwdParams c1_fp = make_fp(d_c1_fo, d_c1_fh, d_c1_fht, 1, num_xcds);
        if (c_fws_bytes > 0) {
            check(flash_qla_fwd_bind_workspace(&c1_fp, d_c_fws, c_fws_bytes) == FLASH_QLA_STATUS_SUCCESS, "c1 fws bind");
        }
        check(flash_qla_fwd(&c1_fp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "blit cand fwd r1");
        check_hip(hipDeviceSynchronize(), "blit cand fwd r1 sync");
    }

    FlashQlaBwdParams c_bp = make_bp(d_c0_dq, d_c0_dk, d_c0_dv, d_c0_db, d_c0_dg, d_c0_dh0, 1, num_xcds);
    const size_t c_bws_bytes = flash_qla_bwd_workspace_bytes(&c_bp);
    check_hip(hipMalloc(&d_c_bws, c_bws_bytes), "c_bws");
    check(flash_qla_bwd_bind_workspace(&c_bp, d_c_bws, c_bws_bytes) == FLASH_QLA_STATUS_SUCCESS, "c bws bind");
    check(flash_qla_bwd(&c_bp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "blit cand bwd r0");
    check_hip(hipDeviceSynchronize(), "blit cand bwd r0 sync");

    if (check_repeat) {
        FlashQlaBwdParams c1_bp = make_bp(d_c1_dq, d_c1_dk, d_c1_dv, d_c1_db, d_c1_dg, d_c1_dh0, 1, num_xcds);
        check(flash_qla_bwd_bind_workspace(&c1_bp, d_c_bws, c_bws_bytes) == FLASH_QLA_STATUS_SUCCESS, "c1 bws bind");
        check(flash_qla_bwd(&c1_bp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "blit cand bwd r1");
        check_hip(hipDeviceSynchronize(), "blit cand bwd r1 sync");
    }

    verify_cand_outputs(
        label, check_repeat, q_elems, v_elems, g_elems, h_elems, st_elems,
        d_ref_fo, d_ref_fh, d_ref_fht, d_ref_dq, d_ref_dk, d_ref_dv, d_ref_db, d_ref_dg, d_ref_dh0,
        d_c0_fo,  d_c0_fh,  d_c0_fht,  d_c0_dq,  d_c0_dk,  d_c0_dv,  d_c0_db,  d_c0_dg,  d_c0_dh0,
        d_c1_fo,  d_c1_fh,  d_c1_fht,  d_c1_dq,  d_c1_dk,  d_c1_dv,  d_c1_db,  d_c1_dg,  d_c1_dh0,
        d_stats9);

    for (void* p : {d_q, d_k, d_v, d_do, d_g, d_b, d_h0, d_dht, d_fa, d_fg,
                    d_ref_fo, d_ref_fh, d_ref_fht, d_ref_dq, d_ref_dk, d_ref_dv, d_ref_db, d_ref_dg, d_ref_dh0,
                    d_c0_fo, d_c0_fh, d_c0_fht, d_c0_dq, d_c0_dk, d_c0_dv, d_c0_db, d_c0_dg, d_c0_dh0,
                    d_c1_fo, d_c1_fh, d_c1_fht, d_c1_dq, d_c1_dk, d_c1_dv, d_c1_db, d_c1_dg, d_c1_dh0,
                    d_ref_bws, d_c_fws, d_c_bws, static_cast<void*>(d_stats9)}) {
        if (p) (void)hipFree(p);
    }
}

void run_gpu_blit_check(int case_idx) {
    int dev = 0;
    int cu_count = 48;
    if (hipGetDevice(&dev) == hipSuccess) {
        int queried_cus = 0;
        if (hipDeviceGetAttribute(&queried_cus, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess &&
            queried_cus > 0) {
            cu_count = queried_cus;
        }
    }
    const int default_xcds = (cu_count <= 48) ? 1 : 2;
    if (case_idx < 0 || case_idx == 0)
        run_gpu_naive_oracle_one("oracle_t64_gqa4_vk1",     64,  1, 4, 1, 4, 0, default_xcds, 1101u, false);
    if (case_idx < 0 || case_idx == 1)
        run_gpu_naive_oracle_one("oracle_t64_gqa2_vk1",     64,  2, 4, 1, 4, 0, default_xcds, 1102u, false);
    if (case_idx < 0 || case_idx == 2)
        run_gpu_naive_oracle_one("oracle_t64_gqa1_vk0",     64,  4, 4, 0, 4, 0, default_xcds, 1103u, false);
    if (case_idx < 0 || case_idx == 3)
        run_gpu_naive_oracle_one("oracle_t1024_autocp_gqa2", 1024, 2, 4, 1, 16, 1, default_xcds, 1104u, true);
    if (case_idx < 0 || case_idx == 4)
        run_gpu_blit_one("blit_t1024_gqa2_cap8",  1024, 1,  2, 1,  8, 1001u, false, default_xcds);
    if (case_idx < 0 || case_idx == 5)
        run_gpu_blit_one("blit_t1024_gqa4_cap16", 1024, 1,  4, 1, 16, 1002u, false, default_xcds);
    if (case_idx < 0 || case_idx == 6)
        run_gpu_blit_one("blit_t2048_gqa4_cap48", 2048, 4, 16, 1, 48, 1003u, false, default_xcds);
    if (case_idx < 0 || case_idx == 7)
        run_gpu_blit_one("blit_t4096_gqa1_cap48", 4096, 8,  8, 1, 48, 1004u, true, default_xcds);
    if (case_idx == 8)
        run_gpu_blit_one("blit_t768_gqa4_cap8",  768,  1,  4, 1,  8, 1008u, false, 1);
    if (case_idx == 9)
        run_gpu_naive_oracle_one("oracle_t45_gqa4_odd_tail",  45,  1, 4, 1, 4, 0, default_xcds, 1109u, true);
    if (case_idx == 10)
        run_gpu_naive_oracle_one("oracle_t50_gqa2_even_tail", 50,  2, 4, 0, 4, 0, default_xcds, 1110u, true);
    if (case_idx == 11)
        run_gpu_blit_one("blit_t768_gqa2_xcd2_cap16", 768, 2, 4, 1, 16, 1011u, true, 2);
    if (case_idx == 12)
        run_gpu_naive_oracle_one("oracle_t64_v64_16w_vk1",   64,  1, 4, 1, 8,  0, default_xcds, 1112u, true);
    if (case_idx == 13)
        run_gpu_naive_oracle_one("oracle_t64_v64_8w_vk1",    64,  2, 8, 1, 6,  0, default_xcds, 1113u, true);
    if (case_idx == 14)
        run_gpu_naive_oracle_one("oracle_t64_v32_vk1",       64,  1, 4, 1, 16, 0, default_xcds, 1114u, true);
    if (case_idx == 15)
        run_gpu_naive_oracle_one("oracle_t128_level_vk1",   128,  2, 8, 1,  6, 1, default_xcds, 1115u, true);
    if (case_idx == 16)
        run_gpu_blit_one("blit_t128_level_cap6",            128,  2, 8, 1,  6, 1016u, true, default_xcds);
}

void run_gpu_warmup_only() {
    float* d_tmp = nullptr;
    check_hip(hipMalloc(reinterpret_cast<void**>(&d_tmp), 1024u), "warmup malloc");
    hipLaunchKernelGGL(gpu_fill_uniform_fp32_kernel, dim3(1), dim3(64), 0, nullptr, d_tmp, 256u, 0.0F, 1.0F, 1u);
    check_hip(hipGetLastError(), "warmup launch");
    check_hip(hipDeviceSynchronize(), "warmup sync");
    check_hip(hipFree(d_tmp), "warmup free");
    std::printf("WARMUP_OK\n");
    std::fflush(stdout);
}

long count_file_lines(const char* path) {
    if (!path || !path[0]) return -1;
    std::FILE* f = std::fopen(path, "r");
    if (!f) return -1;
    char buf[65536];
    long lines = 0;
    while (true) {
        const std::size_t n = std::fread(buf, 1, sizeof(buf), f);
        if (n == 0) break;
        for (std::size_t i = 0; i < n; ++i) {
            if (buf[i] == '\n') ++lines;
        }
    }
    std::fclose(f);
    return lines;
}

struct B200Spec {
    const char* config;
    const char* shape_str;
    int batch;
    int tokens;
    int hq;
    int hv;
    int auto_cp;
    // B200 SOTA baseline (2026-12-02 pod2-b200gpu54, cudnn-frontend 1.31.0 FROST ckpt=0 & flashinfer 0.7.1 cake_gdn,
    // normalized to 2250.0 TF/s nominal B200 peak under 165888/491520/657408 FLOPs contract):
    double b200_fwd_ms;
    double b200_fwd_mfu;      // best(FROST ckpt=0, cake_gdn, flashinfer) FWD MFU%
    double b200_bwd_ms;
    double b200_bwd_mfu;      // FROST ckpt=0 BWD MFU%
    double b200_tot_mfu;      // FROST ckpt=0 Total MFU%
    double b200_ckpt_tot_mfu; // FROST ckpt=64 Total MFU%
    // H200 Strongest Open-Source baseline (benchmark_results_H200.txt @ 989.4 TF/s):
    double h200_best_fwd_mfu; // best(H200 flash_qla, H200 FlashInfer) FWD MFU%, -1.0 if N/A
    double h200_bwd_mfu;      // H200 flash_qla BWD MFU%, -1.0 if N/A
};

static const B200Spec kB200Suite22[] = {
    {"397B/122B TP1 (16, 64)", "4x8192",  4,  8192, 16, 64, 1, 0.472, 32.78, 2.470, 18.55, 20.83, 23.47, 42.52, -1.00},
    {"397B/122B TP1 (16, 64)", "1x32768", 1, 32768, 16, 64, 1, 0.765, 20.21, 3.219, 14.23, 15.38, 17.32, 23.12, -1.00},
    {"397B/122B TP1 (16, 64)", "1x8192",  1,  8192, 16, 64, 1, 0.202, 19.16, 0.902, 12.70, 13.88, 15.83, 22.42, -1.00},
    {"397B/122B TP1 (16, 64)", "1x4096",  1,  4096, 16, 64, 1, 0.110, 17.62, 0.517, 11.07, 12.22, 14.27, 22.09, -1.00},
    {"35B/9B/4B TP1 (16, 32)", "4x8192",  4,  8192, 16, 32, 1, 0.246, 31.44, 1.426, 16.06, 18.32, 20.31, 41.37, -1.00},
    {"35B/9B/4B TP1 (16, 32)", "1x32768", 1, 32768, 16, 32, 1, 0.519, 14.89, 1.808, 12.67, 13.16, 14.09, 20.05, 20.71},
    {"35B/9B/4B TP1 (16, 32)", "1x16384", 1, 16384, 16, 32, 1, 0.295, 13.10, 0.969, 11.82, 12.12, 13.08, 18.62, -1.00},
    {"35B/9B/4B TP1 (16, 32)", "4x2048",  4,  2048, 16, 32, 1, 0.074, 26.08, 0.396, 14.45, 15.35, 18.08, 39.60, -1.00},
    {"35B/9B/4B TP1 (16, 32)", "1x8192",  1,  8192, 16, 32, 1, 0.182, 10.60, 0.548, 10.45, 10.49, 11.51, 15.70, 16.51},
    {"35B/9B/4B TP1 (16, 32)", "1x4096",  1,  4096, 16, 32, 1, 0.123,  7.84, 0.338,  8.47,  8.30,  9.31, 12.70, -1.00},
    {"Sym h32 (32, 32)",       "1x32768", 1, 32768, 32, 32, 1, 0.527, 14.67, 1.540, 14.87, 14.82, 15.97, 19.82, -1.00},
    {"Sym h32 (32, 32)",       "1x8192",  1,  8192, 32, 32, 1, 0.186, 10.37, 0.482, 11.88, 11.46, 12.71, 15.53, -1.00},
    {"397B/122B TP2 (8, 32)",  "1x32768", 1, 32768,  8, 32, 1, 0.518, 14.92, 1.664, 13.76, 14.04, 15.19, 19.87, -1.00},
    {"397B/122B TP2 (8, 32)",  "1x8192",  1,  8192,  8, 32, 1, 0.180, 10.73, 0.511, 11.20, 11.08, 12.28, 15.70, -1.00},
    {"397B/122B TP4 (4, 16)",  "1x32768", 1, 32768,  4, 16, 1, 0.293, 13.20, 0.920, 12.45, 12.63, 13.72, 17.72, -1.00},
    {"397B/122B TP4 (4, 16)",  "1x8192",  1,  8192,  4, 16, 1, 0.125,  7.72, 0.334,  8.56,  8.12,  8.98, 12.56, -1.00},
    {"Train hk8_hv16 (8, 16)", "1x32768", 1, 32768,  8, 16, 1, 0.295, 13.10, 0.990, 11.56, 11.92, 12.84, -1.00, 18.91},
    {"Train hk8_hv16 (8, 16)", "1x8192",  1,  8192,  8, 16, 1, 0.124,  7.76, 0.354,  8.08,  7.76,  8.74, -1.00, 14.41},
    {"Train hk4_hv8 (4, 8)",   "1x32768", 1, 32768,  4,  8, 1, 0.187, 10.35, 0.564, 10.15, 10.20, 11.25, -1.00, 14.68},
    {"Train hk4_hv8 (4, 8)",   "1x8192",  1,  8192,  4,  8, 1, 0.110,  4.40, 0.276,  5.20,  4.97,  4.73, -1.00, 10.14},
    {"397B/122B TP8 (2, 8)",   "1x32768", 1, 32768,  2,  8, 1, 0.186, 10.38, 0.528, 10.85, 10.73, 11.96, 13.74, -1.00},
    {"397B/122B TP8 (2, 8)",   "1x8192",  1,  8192,  2,  8, 1, 0.110,  4.41, 0.272,  5.27,  5.02,  4.90,  9.23, -1.00},
};

static const B200Spec kB200AutoCpCompare[] = {
    {"397B/122B TP1 (16, 64)", "1x32768", 1, 32768, 16, 64, 1, 0.765, 20.21, 3.219, 14.23, 15.38, 17.32, 23.12, -1.00},
    {"397B/122B TP1 (16, 64)", "1x32768", 1, 32768, 16, 64, 0, 1.463, 10.57, 6.140,  7.46,  8.06,  8.06, 23.12, -1.00},
    {"35B/9B/4B TP1 (16, 32)", "1x32768", 1, 32768, 16, 32, 1, 0.519, 14.89, 1.808, 12.67, 13.16, 14.09, 20.05, 20.71},
    {"35B/9B/4B TP1 (16, 32)", "1x32768", 1, 32768, 16, 32, 0, 1.260,  6.14, 6.057,  3.78,  4.19,  4.19, 20.05, 20.71},
    {"397B/122B TP8 (2, 8)",   "1x32768", 1, 32768,  2,  8, 1, 0.186, 10.38, 0.528, 10.85, 10.73, 11.96, 13.74, -1.00},
    {"397B/122B TP8 (2, 8)",   "1x32768", 1, 32768,  2,  8, 0, 1.092,  1.77, 5.724,  1.00,  1.12,  1.12, 13.74, -1.00},
};

static const B200Spec kQuickSmoke3[] = {
    {"QuickSmoke GQA2 (8, 16)",   "1x1024", 1, 1024,  8, 16, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
    {"QuickSmoke GQA4 (4, 16)",   "1x1536", 1, 1536,  4, 16, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
    {"QuickSmoke Sym  (16, 16)",  "1x1024", 1, 1024, 16, 16, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
};

static const B200Spec kQuickFast6[] = {
    {"QuickFast TP4  (4, 16)",    "1x512",  1,  512,  4, 16, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
    {"QuickFast TP8  (2, 8)",     "1x512",  1,  512,  2,  8, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
    {"QuickFast Sym  (32, 32)",   "1x512",  1,  512, 32, 32, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
    {"QuickFast TP1m (16, 32)",   "1x512",  1,  512, 16, 32, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
    {"QuickFast TP1w (16, 64)",   "1x256",  1,  256, 16, 64, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
    {"QuickFast TP1f (16, 64)",   "1x512",  1,  512, 16, 64, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
    {"QuickFast TP1m_s (16, 32)", "1x256",  1,  256, 16, 32, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
    {"QuickFast TP8_s  (2, 8)",   "1x256",  1,  256,  2,  8, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
    {"QuickFast MS32s (16, 32)",  "4x256",  4,  256, 16, 32, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
    {"QuickFast MS64s (16, 64)",  "4x256",  4,  256, 16, 64, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
    {"QuickFast MS32m (16, 32)",  "4x512",  4,  512, 16, 32, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
    {"QuickFast MS64m (16, 64)",  "4x512",  4,  512, 16, 64, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
    {"QuickFast GQA3s  (8, 24)",  "1x512",  1,  512,  8, 24, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
    {"QuickFast GQA3w (16, 48)",  "1x512",  1,  512, 16, 48, 1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0},
};

void run_b200_bench(
    int persistent_blocks, int num_xcds, int warmup, int iters,
    double peak_tflops_override, bool no_hip_event,
    const std::string& bench_select, const std::string& bench_row,
    const std::string& bench_op = "both", bool bwd_ckpt = false) {
    const bool run_fwd = (bench_op != "bwd");
    const bool run_bwd = (bench_op != "fwd");
    int cu_count = persistent_blocks;
    int clock_khz = 0;
    if (!(persistent_blocks > 0 && num_xcds > 0 && peak_tflops_override > 0.0)) {
        int dev = 0;
        check_hip(hipGetDevice(&dev), "hipGetDevice");
        check_hip(hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, dev), "cu_count");
        check_hip(hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeClockRate, dev), "clock_khz");
        if (persistent_blocks <= 0) persistent_blocks = cu_count;
        if (num_xcds <= 0) {
            num_xcds = (cu_count <= 48)
                ? 1
                : ((cu_count >= 128 && (cu_count % 4) == 0) ? 4 : ((cu_count % 2) == 0 ? 2 : 1));
        }
    }
    // BF16 matrix-core peak: 4 SIMDs/CU * 1024 BF16 FLOPs/clk/SIMD = 4096 FLOPs/clk/CU
    const double clock_ghz = clock_khz > 0 ? (double(clock_khz) * 1e-6) : 1.500000;
    const double peak_tflops = peak_tflops_override > 0.0
        ? peak_tflops_override
        : (double(cu_count) * clock_ghz * 4.096);
    const char* dbg_log_path = std::getenv("HCU_LA_DBGLOG");
    const bool use_dbglog = (dbg_log_path != nullptr && dbg_log_path[0] != '\0');
    const bool smoke_only = (bench_select == "smoke");
    const bool quicksmoke_only = (bench_select == "quicksmoke");
    const bool quickfast_only = (bench_select == "quickfast");
    std::string only_section;
    int only_row = -1;
    if (!bench_row.empty()) {
        const std::size_t colon = bench_row.find(':');
        if (colon != std::string::npos) {
            only_section = bench_row.substr(0, colon);
            only_row = std::stoi(bench_row.substr(colon + 1));
        }
    }

    std::printf("# Device CUs=%d, clock=%.4f GHz, peak_bf16=%.2f TFLOPS, persistent_blocks=%d, num_xcds=%d, warmup=%d, iters=%d, no_hip_event=%d, select=%s, row=%s\n",
                cu_count, clock_ghz, peak_tflops, persistent_blocks, num_xcds, warmup, iters,
                no_hip_event ? 1 : 0, bench_select.empty() ? "all" : bench_select.c_str(),
                bench_row.empty() ? "all" : bench_row.c_str());

    struct SliceRecord {
        int is_bwd;
        int iter;
        long L0;
        long L1;
    };
    struct CachedResult {
        bool ok = false;
        double fwd_ms = 0.0;
        double bwd_ms = 0.0;
        std::vector<SliceRecord> slices;
    };
    std::map<std::tuple<int, int, int, int, int>, CachedResult> cache;

    auto measure_one = [&](const char* section, int row_idx, const B200Spec& s, double& fwd_ms, double& bwd_ms) -> bool {
        const auto cache_key = std::make_tuple(s.batch, s.tokens, s.hq, s.hv, s.auto_cp);
        if (const auto cit = cache.find(cache_key); cit != cache.end()) {
            const auto& cr = cit->second;
            if (!cr.ok) {
                std::printf("[OOM_SKIP] section=%s row=%d config=\"%s\" shape=%s\n",
                            section, row_idx, s.config, s.shape_str);
                std::fflush(stdout);
                fwd_ms = 0.0;
                bwd_ms = 0.0;
                return false;
            }
            fwd_ms = cr.fwd_ms;
            bwd_ms = cr.bwd_ms;
            if (use_dbglog) {
                for (const auto& sr : cr.slices) {
                    std::printf(
                        "[BU_SLICE] section=%s row=%d op=%s iter=%d B=%d T=%d hq=%d hv=%d auto_cp=%d L0=%ld L1=%ld warmup=%d iters=%d b200_f=%.3f b200_b=%.3f b200_t=%.2f config=\"%s\" shape=\"%s\"\n",
                        section, row_idx, sr.is_bwd ? "bwd" : "fwd", sr.iter,
                        s.batch, s.tokens, s.hq, s.hv, s.auto_cp,
                        sr.L0, sr.L1, warmup, iters,
                        s.b200_fwd_mfu, s.b200_bwd_mfu, s.b200_tot_mfu,
                        s.config, s.shape_str);
                }
                std::fflush(stdout);
            }
            return true;
        }
        CachedResult rec{};
        const std::size_t bt = std::size_t(s.batch) * s.tokens;
        const int chunks = s.batch * (s.tokens / 32);
        const std::size_t q_bytes  = bt * s.hq * 128u * 2u;
        const std::size_t v_bytes  = bt * s.hv * 128u * 2u;
        const std::size_t g_bytes  = bt * s.hv * 4u;
        const std::size_t a_bytes  = bt * s.hv * 32u * 2u;
        const std::size_t st_bytes = std::size_t(s.batch) * s.hv * 16384u * 4u;

        void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_do = nullptr;
        void *d_g = nullptr, *d_b = nullptr, *d_a = nullptr, *d_fg = nullptr, *d_o = nullptr, *d_fh = nullptr, *d_ht = nullptr;
        void *d_dq = nullptr, *d_dk = nullptr, *d_dv = nullptr, *d_dg = nullptr, *d_db = nullptr, *d_dh0 = nullptr;
        void *d_fws = nullptr, *d_bws = nullptr;
        bool oom = false;
        auto try_alloc = [&](void** ptr, std::size_t n) {
            if (oom) return false;
            if (n == 0u) { *ptr = nullptr; return true; }
            if (hipMalloc(ptr, n) != hipSuccess) {
                (void)hipGetLastError();
                *ptr = nullptr;
                oom = true;
                return false;
            }
            return true;
        };
        auto release_fwd_only = [&]() {
            if (!bwd_ckpt) {
                for (void** pp : {&d_a, &d_fg}) {
                    if (*pp) { (void)hipFree(*pp); *pp = nullptr; }
                }
            }
            for (void** pp : {&d_o, &d_ht, &d_fws}) {
                if (*pp) {
                    (void)hipFree(*pp);
                    *pp = nullptr;
                }
            }
        };
        auto release_all = [&]() {
            release_fwd_only();
            for (void** pp : {&d_q, &d_k, &d_v, &d_do, &d_g, &d_b, &d_a, &d_fg, &d_fh,
                              &d_dq, &d_dk, &d_dv, &d_dg, &d_db, &d_dh0, &d_bws}) {
                if (*pp) {
                    (void)hipFree(*pp);
                    *pp = nullptr;
                }
            }
        };

        try_alloc(&d_q, q_bytes);   try_alloc(&d_k, q_bytes);
        try_alloc(&d_v, v_bytes);   try_alloc(&d_do, v_bytes);
        try_alloc(&d_g, g_bytes);   try_alloc(&d_b, g_bytes);
        try_alloc(&d_a, a_bytes);   try_alloc(&d_fg, g_bytes);
        try_alloc(&d_o, v_bytes);   try_alloc(&d_ht, st_bytes);
        // Benchmark runs state_v_first = 1 (V-major), where A+g-only reuse avoids holding external H.
        FlashQlaFwdParams fp{};
        flash_qla_fwd_params_init(&fp);
        fp.q_ptr = d_q; fp.k_ptr = d_k; fp.v_ptr = d_v;
        fp.raw_g_ptr = static_cast<const float*>(d_g);
        fp.beta_ptr = static_cast<const float*>(d_b);
        fp.a_ptr = d_a; fp.g_ptr = static_cast<float*>(d_fg);
        fp.o_ptr = d_o; fp.h_ptr = nullptr; fp.ht_ptr = static_cast<float*>(d_ht);
        fp.batch_size = s.batch; fp.num_tokens = s.tokens; fp.num_sequences = s.batch;
        fp.num_query_heads = s.hq; fp.num_value_heads = s.hv; fp.total_chunks = chunks;
        fp.is_varlen = 0; fp.state_v_first = 1;
        fp.persistent_blocks = persistent_blocks;
        fp.scale = 0.088388346F;
        fp.auto_cp = s.auto_cp;
        fp.num_xcds = num_xcds;
        const size_t fws_bytes = flash_qla_fwd_workspace_bytes(&fp);
        if (!oom && fws_bytes > 0) {
            try_alloc(&d_fws, fws_bytes);
            if (!oom) {
                check(flash_qla_fwd_bind_workspace(&fp, d_fws, fws_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind fws");
            }
        }

        if (oom) {
            std::printf("[OOM_SKIP] section=%s row=%d config=\"%s\" shape=%s\n",
                        section, row_idx, s.config, s.shape_str);
            std::fflush(stdout);
            release_all();
            fwd_ms = 0.0;
            bwd_ms = 0.0;
            cache[cache_key] = rec;
            return false;
        }

        gpu_blit_fill_inputs(
            d_q, d_k, d_v, d_do, static_cast<float*>(d_g), static_cast<float*>(d_b),
            nullptr, nullptr, s.batch, s.tokens, s.hq, s.hv, static_cast<std::uint32_t>(100u + row_idx));

        hipEvent_t ev0{}, ev1{};
        if (!no_hip_event) {
            check_hip(hipEventCreate(&ev0), "ev0");
            check_hip(hipEventCreate(&ev1), "ev1");
        }

        if (run_fwd) {
            for (int i = 0; i < warmup; ++i) check(flash_qla_fwd(&fp, nullptr) == 0, "fwd warmup");
            if (warmup > 0) check_hip(hipDeviceSynchronize(), "sync fwd warmup");
            if (!no_hip_event) check_hip(hipEventRecord(ev0, nullptr), "rec f0");
            if (use_dbglog) {
                for (int it = 0; it < iters; ++it) {
                    const long L0 = count_file_lines(dbg_log_path);
                    check(flash_qla_fwd(&fp, nullptr) == 0, "fwd iter");
                    check_hip(hipDeviceSynchronize(), "sync fwd iter");
                    const long L1 = count_file_lines(dbg_log_path);
                    rec.slices.push_back({0, it, L0, L1});
                    std::printf(
                        "[BU_SLICE] section=%s row=%d op=fwd iter=%d B=%d T=%d hq=%d hv=%d auto_cp=%d L0=%ld L1=%ld warmup=%d iters=%d b200_f=%.3f b200_b=%.3f b200_t=%.2f config=\"%s\" shape=\"%s\"\n",
                        section, row_idx, it, s.batch, s.tokens, s.hq, s.hv, s.auto_cp,
                        L0, L1, warmup, iters, s.b200_fwd_mfu, s.b200_bwd_mfu, s.b200_tot_mfu,
                        s.config, s.shape_str);
                    std::fflush(stdout);
                }
                fwd_ms = 1.0;
            } else {
                for (int i = 0; i < iters; ++i) check(flash_qla_fwd(&fp, nullptr) == 0, "fwd iter");
                if (!no_hip_event) {
                    check_hip(hipEventRecord(ev1, nullptr), "rec f1");
                    check_hip(hipEventSynchronize(ev1), "sync f1");
                    float f_tot = 0.0F;
                    check_hip(hipEventElapsedTime(&f_tot, ev0, ev1), "elapsed f");
                    fwd_ms = double(f_tot) / double(iters);
                } else {
                    check_hip(hipDeviceSynchronize(), "sync fwd no_hip_event");
                    fwd_ms = 1.0;
                }
            }
        } else {
            fwd_ms = 0.0;
            if (bwd_ckpt) {
                if (d_fh) check_hip(hipMemset(d_fh, 0, std::size_t(chunks) * s.hv * 16384u * 2u), "zero fh");
                check_hip(hipMemset(d_a, 0, a_bytes), "zero a");
                check_hip(hipMemset(d_fg, 0, g_bytes), "zero fg");
            }
        }

        release_fwd_only();

        if (!run_bwd) {
            bwd_ms = 0.0;
            if (!no_hip_event) {
                (void)hipEventDestroy(ev0);
                (void)hipEventDestroy(ev1);
            }
            release_all();
            rec.ok = true;
            rec.fwd_ms = fwd_ms;
            rec.bwd_ms = bwd_ms;
            cache[cache_key] = rec;
            return true;
        }

        try_alloc(&d_dq, q_bytes);  try_alloc(&d_dk, q_bytes);
        try_alloc(&d_dv, v_bytes);  try_alloc(&d_dg, g_bytes);
        try_alloc(&d_db, g_bytes);  try_alloc(&d_dh0, st_bytes);

        FlashQlaBwdParams bp{};
        flash_qla_bwd_params_init(&bp);
        bp.q_ptr = d_q; bp.k_ptr = d_k; bp.v_ptr = d_v;
        bp.raw_g_ptr = static_cast<const float*>(d_g);
        bp.beta_ptr = static_cast<const float*>(d_b);
        bp.dout_ptr = d_do;
        bp.dq_ptr = d_dq; bp.dk_ptr = d_dk; bp.dv_ptr = d_dv;
        bp.dg_ptr = static_cast<float*>(d_dg);
        bp.dbeta_ptr = static_cast<float*>(d_db);
        bp.dh0_ptr = static_cast<float*>(d_dh0);
        bp.batch_size = s.batch; bp.num_tokens = s.tokens; bp.num_sequences = s.batch;
        bp.num_query_heads = s.hq; bp.num_value_heads = s.hv; bp.total_chunks = chunks;
        bp.is_varlen = 0; bp.state_v_first = 1;
        bp.has_initial_state = 0; bp.has_dht = 0;
        bp.persistent_blocks = persistent_blocks;
        bp.scale = 0.088388346F;
        bp.auto_cp = s.auto_cp;
        bp.num_xcds = num_xcds;
        FlashQlaBwdCkpt bckpt{};
        const FlashQlaBwdCkpt* bckpt_ptr = nullptr;
        if (bwd_ckpt) {
            bckpt.saved_h_ptr = d_fh;
            bckpt.saved_a_ptr = d_a;
            bckpt.saved_g_ptr = static_cast<const float*>(d_fg);
            bckpt_ptr = &bckpt;
        }
        const size_t bws_bytes = flash_qla_bwd_workspace_bytes_with_ckpt(&bp, bckpt_ptr);
        if (!oom && bws_bytes > 0) {
            try_alloc(&d_bws, bws_bytes);
            if (!oom) {
                check(flash_qla_bwd_bind_workspace_with_ckpt(&bp, bckpt_ptr, d_bws, bws_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind bws");
            }
        }

        if (oom) {
            std::printf("[OOM_SKIP] section=%s row=%d config=\"%s\" shape=%s\n",
                        section, row_idx, s.config, s.shape_str);
            std::fflush(stdout);
            if (!no_hip_event) {
                (void)hipEventDestroy(ev0);
                (void)hipEventDestroy(ev1);
            }
            release_all();
            fwd_ms = 0.0;
            bwd_ms = 0.0;
            rec.ok = false;
            cache[cache_key] = rec;
            return false;
        }

        for (int i = 0; i < warmup; ++i) check(flash_qla_bwd_with_ckpt(&bp, bckpt_ptr, nullptr) == 0, "bwd warmup");
        if (warmup > 0) check_hip(hipDeviceSynchronize(), "sync bwd warmup");
        if (!no_hip_event) check_hip(hipEventRecord(ev0, nullptr), "rec b0");
        if (use_dbglog) {
            for (int it = 0; it < iters; ++it) {
                const long L0 = count_file_lines(dbg_log_path);
                check(flash_qla_bwd_with_ckpt(&bp, bckpt_ptr, nullptr) == 0, "bwd iter");
                check_hip(hipDeviceSynchronize(), "sync bwd iter");
                const long L1 = count_file_lines(dbg_log_path);
                rec.slices.push_back({1, it, L0, L1});
                std::printf(
                    "[BU_SLICE] section=%s row=%d op=bwd iter=%d B=%d T=%d hq=%d hv=%d auto_cp=%d L0=%ld L1=%ld warmup=%d iters=%d b200_f=%.3f b200_b=%.3f b200_t=%.2f config=\"%s\" shape=\"%s\"\n",
                    section, row_idx, it, s.batch, s.tokens, s.hq, s.hv, s.auto_cp,
                    L0, L1, warmup, iters, s.b200_fwd_mfu, s.b200_bwd_mfu, s.b200_tot_mfu,
                    s.config, s.shape_str);
                std::fflush(stdout);
            }
            bwd_ms = 1.0;
        } else {
            for (int i = 0; i < iters; ++i) check(flash_qla_bwd_with_ckpt(&bp, bckpt_ptr, nullptr) == 0, "bwd iter");
            if (!no_hip_event) {
                check_hip(hipEventRecord(ev1, nullptr), "rec b1");
                check_hip(hipEventSynchronize(ev1), "sync b1");
                float b_tot = 0.0F;
                check_hip(hipEventElapsedTime(&b_tot, ev0, ev1), "elapsed b");
                bwd_ms = double(b_tot) / double(iters);
            } else {
                check_hip(hipDeviceSynchronize(), "sync bwd no_hip_event");
                bwd_ms = 1.0;
            }
        }

        if (!no_hip_event) {
            (void)hipEventDestroy(ev0);
            (void)hipEventDestroy(ev1);
        }
        release_all();
        rec.ok = true;
        rec.fwd_ms = fwd_ms;
        rec.bwd_ms = bwd_ms;
        cache[cache_key] = rec;
        return true;
    };

    std::printf("\n=== 22 Production Shapes vs B200 SOTA (cuDNN FROST / cake_gdn) & H200 Best OSS (auto_cp=True) ===\n");
    std::printf("%-24s\t%-8s\t%8s\t%8s\t%8s\t%8s\t%8s\t%8s\t%8s\t%8s\t%8s\t%8s\t%8s\n",
                "Config", "Shape", "FWD_ms", "FWD_MFU%", "B200_F%", "H200_F%", "BWD_ms", "BWD_MFU%", "B200_B%", "H200_B%", "Tot_MFU%", "B200_T0%", "B200_T64%");
    int wins_fwd = 0, wins_bwd = 0, wins_tot = 0, wins_tot64 = 0;
    int h200_f_wins = 0, h200_f_cnt = 0, h200_b_wins = 0, h200_b_cnt = 0;
    for (int r = 0; r < int(sizeof(kB200Suite22) / sizeof(kB200Suite22[0])); ++r) {
        if ((quicksmoke_only || quickfast_only) && only_section.empty()) continue;
        if (!only_section.empty() && (only_section != "suite22" || r != only_row)) continue;
        if (only_section.empty() && smoke_only && r != 0 && r != 1 && r != 2 && r != 4 && r != 5 && r != 11 && r != 17 && r != 20) continue;
        const auto& s = kB200Suite22[r];
        double fwd_ms = 0.0, bwd_ms = 0.0;
        if (!measure_one("suite22", r, s, fwd_ms, bwd_ms)) continue;
        if (no_hip_event || use_dbglog) continue;
        const double th = double(s.batch) * double(s.tokens) * double(s.hv);
        const double fwd_flops = th * 165888.0;
        const double bwd_flops = th * 491520.0;
        const bool has_fwd = run_fwd && fwd_ms > 0.0;
        const bool has_bwd = run_bwd && bwd_ms > 0.0;
        const bool has_tot = has_fwd && has_bwd;
        const double fwd_mfu = has_fwd ? (100.0 * ((fwd_flops * 1e-9) / fwd_ms) / peak_tflops) : 0.0;
        const double bwd_mfu = has_bwd ? (100.0 * ((bwd_flops * 1e-9) / bwd_ms) / peak_tflops) : 0.0;
        const double tot_mfu = has_tot ? (100.0 * (((fwd_flops + bwd_flops) * 1e-9) / (fwd_ms + bwd_ms)) / peak_tflops) : 0.0;
        if (has_fwd) wins_fwd += (fwd_mfu > s.b200_fwd_mfu) ? 1 : 0;
        if (has_bwd) wins_bwd += (bwd_mfu > s.b200_bwd_mfu) ? 1 : 0;
        if (has_tot) {
            wins_tot += (tot_mfu > s.b200_tot_mfu) ? 1 : 0;
            wins_tot64 += (tot_mfu > s.b200_ckpt_tot_mfu) ? 1 : 0;
        }
        if (has_fwd && s.h200_best_fwd_mfu > 0.0) {
            ++h200_f_cnt;
            h200_f_wins += (fwd_mfu > s.h200_best_fwd_mfu) ? 1 : 0;
        }
        if (has_bwd && s.h200_bwd_mfu > 0.0) {
            ++h200_b_cnt;
            h200_b_wins += (bwd_mfu > s.h200_bwd_mfu) ? 1 : 0;
        }
        char fwd_ms_buf[16], fwd_mfu_buf[16], bwd_ms_buf[16], bwd_mfu_buf[16], tot_mfu_buf[16];
        char h200_f_buf[16], h200_b_buf[16];
        if (has_fwd) {
            std::snprintf(fwd_ms_buf, sizeof(fwd_ms_buf), "%7.3f", fwd_ms);
            std::snprintf(fwd_mfu_buf, sizeof(fwd_mfu_buf), "%7.2f%%", fwd_mfu);
        } else {
            std::snprintf(fwd_ms_buf, sizeof(fwd_ms_buf), "    N/A");
            std::snprintf(fwd_mfu_buf, sizeof(fwd_mfu_buf), "     N/A");
        }
        if (has_bwd) {
            std::snprintf(bwd_ms_buf, sizeof(bwd_ms_buf), "%7.3f", bwd_ms);
            std::snprintf(bwd_mfu_buf, sizeof(bwd_mfu_buf), "%7.2f%%", bwd_mfu);
        } else {
            std::snprintf(bwd_ms_buf, sizeof(bwd_ms_buf), "    N/A");
            std::snprintf(bwd_mfu_buf, sizeof(bwd_mfu_buf), "     N/A");
        }
        if (has_tot) std::snprintf(tot_mfu_buf, sizeof(tot_mfu_buf), "%7.2f%%", tot_mfu);
        else std::snprintf(tot_mfu_buf, sizeof(tot_mfu_buf), "     N/A");
        if (s.h200_best_fwd_mfu > 0.0) std::snprintf(h200_f_buf, sizeof(h200_f_buf), "%7.2f%%", s.h200_best_fwd_mfu);
        else std::snprintf(h200_f_buf, sizeof(h200_f_buf), "     N/A");
        if (s.h200_bwd_mfu > 0.0) std::snprintf(h200_b_buf, sizeof(h200_b_buf), "%7.2f%%", s.h200_bwd_mfu);
        else std::snprintf(h200_b_buf, sizeof(h200_b_buf), "     N/A");
        std::printf("%-24s\t%-8s\t%8s\t%8s\t%7.2f%%\t%8s\t%8s\t%8s\t%7.2f%%\t%8s\t%8s\t%7.2f%%\t%8.2f%%\n",
                    s.config, s.shape_str, fwd_ms_buf, fwd_mfu_buf, s.b200_fwd_mfu, h200_f_buf,
                    bwd_ms_buf, bwd_mfu_buf, s.b200_bwd_mfu, h200_b_buf, tot_mfu_buf, s.b200_tot_mfu, s.b200_ckpt_tot_mfu);
        std::fflush(stdout);
    }
    if (!no_hip_event && !use_dbglog) {
        std::printf("# Summary vs B200 SOTA: FWD wins=%s, BWD(ckpt0) wins=%s, Tot(ckpt0) wins=%s, Tot(ckpt64) wins=%s\n",
                    run_fwd ? (std::to_string(wins_fwd) + "/22").c_str() : "N/A",
                    run_bwd ? (std::to_string(wins_bwd) + "/22").c_str() : "N/A",
                    (run_fwd && run_bwd) ? (std::to_string(wins_tot) + "/22").c_str() : "N/A",
                    (run_fwd && run_bwd) ? (std::to_string(wins_tot64) + "/22").c_str() : "N/A");
        std::printf("# Summary vs H200 Best OSS: FWD wins=%s, BWD wins=%s\n",
                    run_fwd ? (std::to_string(h200_f_wins) + "/" + std::to_string(h200_f_cnt)).c_str() : "N/A",
                    run_bwd ? (std::to_string(h200_b_wins) + "/" + std::to_string(h200_b_cnt)).c_str() : "N/A");
    }

    std::printf("\n=== Intra-Card Auto-CP Comparison on 1x32768 ===\n");
    std::printf("%-24s\t%-12s\t%8s\t%8s\t%8s\t%8s\t%8s\t%8s\n",
                "Config", "Mode", "FWD_ms", "FWD_MFU%", "BWD_ms", "BWD_MFU%", "Tot_MFU%", "B200_T%");
    for (int r = 0; r < int(sizeof(kB200AutoCpCompare) / sizeof(kB200AutoCpCompare[0])); ++r) {
        if ((quicksmoke_only || quickfast_only) && only_section.empty()) continue;
        if (!only_section.empty() && (only_section != "autocp6" || r != only_row)) continue;
        const auto& s = kB200AutoCpCompare[r];
        double fwd_ms = 0.0, bwd_ms = 0.0;
        if (!measure_one("autocp6", r, s, fwd_ms, bwd_ms)) continue;
        if (no_hip_event || use_dbglog) continue;
        const double th = double(s.batch) * double(s.tokens) * double(s.hv);
        const double fwd_flops = th * 165888.0;
        const double bwd_flops = th * 491520.0;
        const bool has_fwd = run_fwd && fwd_ms > 0.0;
        const bool has_bwd = run_bwd && bwd_ms > 0.0;
        const bool has_tot = has_fwd && has_bwd;
        char f_ms[16], f_mfu[16], b_ms[16], b_mfu[16], t_mfu[16];
        if (has_fwd) { std::snprintf(f_ms, sizeof(f_ms), "%7.3f", fwd_ms); std::snprintf(f_mfu, sizeof(f_mfu), "%7.2f%%", 100.0 * ((fwd_flops * 1e-9) / fwd_ms) / peak_tflops); }
        else { std::snprintf(f_ms, sizeof(f_ms), "    N/A"); std::snprintf(f_mfu, sizeof(f_mfu), "     N/A"); }
        if (has_bwd) { std::snprintf(b_ms, sizeof(b_ms), "%7.3f", bwd_ms); std::snprintf(b_mfu, sizeof(b_mfu), "%7.2f%%", 100.0 * ((bwd_flops * 1e-9) / bwd_ms) / peak_tflops); }
        else { std::snprintf(b_ms, sizeof(b_ms), "    N/A"); std::snprintf(b_mfu, sizeof(b_mfu), "     N/A"); }
        if (has_tot) std::snprintf(t_mfu, sizeof(t_mfu), "%7.2f%%", 100.0 * (((fwd_flops + bwd_flops) * 1e-9) / (fwd_ms + bwd_ms)) / peak_tflops);
        else std::snprintf(t_mfu, sizeof(t_mfu), "     N/A");
        std::printf("%-24s\t%-12s\t%8s\t%8s\t%8s\t%8s\t%8s\t%7.2f%%\n",
                    s.config, s.auto_cp ? "auto_cp=True" : "auto_cp=False",
                    f_ms, f_mfu, b_ms, b_mfu, t_mfu, s.b200_tot_mfu);
        std::fflush(stdout);
    }
    auto run_pm_section = [&](const char* sec_name, const char* banner, const B200Spec* specs, int count) {
        std::printf("\n=== %s ===\n", banner);
        for (int r = 0; r < count; ++r) {
            if (!only_section.empty() && (only_section != sec_name || r != only_row)) continue;
            const auto& s = specs[r];
            double fwd_ms = 0.0, bwd_ms = 0.0;
            if (!measure_one(sec_name, r, s, fwd_ms, bwd_ms)) continue;
            if (no_hip_event || use_dbglog) continue;
            const double th = double(s.batch) * double(s.tokens) * double(s.hv);
            const double fwd_flops = th * 165888.0;
            const double bwd_flops = th * 491520.0;
            const bool has_fwd = run_fwd && fwd_ms > 0.0;
            const bool has_bwd = run_bwd && bwd_ms > 0.0;
            const bool has_tot = has_fwd && has_bwd;
            char f_ms[16], f_mfu[16], b_ms[16], b_mfu[16], t_mfu[16];
            if (has_fwd) { std::snprintf(f_ms, sizeof(f_ms), "%7.3f", fwd_ms); std::snprintf(f_mfu, sizeof(f_mfu), "%7.2f%%", 100.0 * ((fwd_flops * 1e-9) / fwd_ms) / peak_tflops); }
            else { std::snprintf(f_ms, sizeof(f_ms), "    N/A"); std::snprintf(f_mfu, sizeof(f_mfu), "     N/A"); }
            if (has_bwd) { std::snprintf(b_ms, sizeof(b_ms), "%7.3f", bwd_ms); std::snprintf(b_mfu, sizeof(b_mfu), "%7.2f%%", 100.0 * ((bwd_flops * 1e-9) / bwd_ms) / peak_tflops); }
            else { std::snprintf(b_ms, sizeof(b_ms), "    N/A"); std::snprintf(b_mfu, sizeof(b_mfu), "     N/A"); }
            if (has_tot) std::snprintf(t_mfu, sizeof(t_mfu), "%7.2f%%", 100.0 * (((fwd_flops + bwd_flops) * 1e-9) / (fwd_ms + bwd_ms)) / peak_tflops);
            else std::snprintf(t_mfu, sizeof(t_mfu), "     N/A");
            std::printf("%-24s\t%-8s\t%8s\t%8s\t%8s\t%8s\t%8s\n",
                        s.config, s.shape_str, f_ms, f_mfu, b_ms, b_mfu, t_mfu);
            std::fflush(stdout);
        }
    };
    if (quicksmoke_only || only_section == "quicksmoke") {
        run_pm_section("quicksmoke", "Representative Smoke Shapes (auto_cp=True)",
                       kQuickSmoke3, int(sizeof(kQuickSmoke3) / sizeof(kQuickSmoke3[0])));
    }
    if (quickfast_only || only_section == "quickfast") {
        run_pm_section("quickfast", "Fast Multi-Shape Proxy Shapes (auto_cp=True)",
                       kQuickFast6, int(sizeof(kQuickFast6) / sizeof(kQuickFast6[0])));
    }
    std::printf("BENCH_ALL_OK\n");
    std::fflush(stdout);
}

void run_decode_case(
    const char* label, int batch, int hq, int hv, int vk, bool in_place,
    int num_xcds, std::uint32_t seed, int repeats, bool correlated = false) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> qkdist(-0.08F, 0.08F);
    std::uniform_real_distribution<float> vdist(-0.2F, 0.2F);
    std::uniform_real_distribution<float> hdist(-0.05F, 0.05F);
    std::uniform_real_distribution<float> gdist(-0.08F, -0.005F);
    std::uniform_real_distribution<float> bdist(0.15F, 0.45F);

    const float scale = 0.0883883461356163F;
    std::vector<std::int64_t> cu{0}, co{0};
    for (int b = 0; b < batch; ++b) {
        cu.push_back(b + 1);
        co.push_back(b + 1);
    }

    std::vector<std::uint16_t> h_q(size_t(batch) * hq * 128);
    std::vector<std::uint16_t> h_k(size_t(batch) * hq * 128);
    std::vector<std::uint16_t> h_v(size_t(batch) * hv * 128);
    std::vector<float> h_g(size_t(batch) * hv), h_b(size_t(batch) * hv);
    std::vector<float> h_h0(size_t(batch) * hv * 16384);

    auto fill_norm128 = [&](std::vector<std::uint16_t>& dst) {
        for (size_t base = 0; base < dst.size(); base += 128) {
            float tmp[128];
            double sq = 0.0;
            for (int d = 0; d < 128; ++d) {
                tmp[d] = qkdist(rng);
                sq += double(tmp[d]) * double(tmp[d]);
            }
            const float inv = (sq > 1e-12) ? float(0.7 / std::sqrt(sq)) : 0.0F;
            for (int d = 0; d < 128; ++d) {
                dst[base + d] = f32_to_bf16_rne(tmp[d] * inv);
            }
        }
    };
    fill_norm128(h_q);
    fill_norm128(h_k);
    for (auto& x : h_v) x = f32_to_bf16_rne(vdist(rng));
    for (auto& x : h_g) x = gdist(rng);
    for (auto& x : h_b) x = bdist(rng);
    for (auto& x : h_h0) x = hdist(rng);

    if (correlated) {
        std::fill(h_q.begin(), h_q.end(), f32_to_bf16_rne(0.0625F));
        std::fill(h_k.begin(), h_k.end(), f32_to_bf16_rne(0.0625F));
        std::fill(h_h0.begin(), h_h0.end(), 0.0625F);
        std::fill(h_g.begin(), h_g.end(), 0.0F);
        std::fill(h_b.begin(), h_b.end(), 0.9F);
    }

    const gdn_token::Shape shape{hq, hv, batch, vk, batch, batch, static_cast<double>(scale)};
    std::vector<double> ref_a, ref_g, ref_o, ref_h, ref_ht;
    gdn_token::cpu_forward_all(
        shape, h_q.data(), h_k.data(), h_v.data(), h_b.data(), h_g.data(), h_h0.data(),
        cu.data(), co.data(), ref_a, ref_g, ref_o, ref_h, ref_ht);

    GuardedDevBuf d_q, d_k, d_v, d_g, d_b, d_st, d_o, d_nst;
    d_q.allocate(h_q.size() * 2, h_q.data());
    d_k.allocate(h_k.size() * 2, h_k.data());
    d_v.allocate(h_v.size() * 2, h_v.data());
    d_g.allocate(h_g.size() * 4, h_g.data());
    d_b.allocate(h_b.size() * 4, h_b.data());
    d_st.allocate(h_h0.size() * 4, h_h0.data());
    d_o.allocate(ref_o.size() * 2);
    if (!in_place) d_nst.allocate(h_h0.size() * 4);

    check((reinterpret_cast<std::uintptr_t>(d_st.ptr()) >> 32) != 0u, "decode high32 GPUVM");

    FlashQlaDecodeParams dp{};
    flash_qla_decode_params_init(&dp);
    dp.q_ptr = d_q.ptr();
    dp.k_ptr = d_k.ptr();
    dp.v_ptr = d_v.ptr();
    dp.raw_g_ptr = static_cast<const float*>(d_g.ptr());
    dp.beta_ptr = static_cast<const float*>(d_b.ptr());
    dp.state_ptr = static_cast<const float*>(d_st.ptr());
    dp.o_ptr = d_o.ptr();
    dp.new_state_ptr = static_cast<float*>(in_place ? d_st.ptr() : d_nst.ptr());
    dp.batch_size = batch;
    dp.num_query_heads = hq;
    dp.num_value_heads = hv;
    dp.state_v_first = vk;
    dp.scale = scale;
    dp.num_xcds = num_xcds;

    check(flash_qla_decode(&dp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "decode r0");
    check_hip(hipDeviceSynchronize(), "decode sync r0");
    auto o0 = d_o.readback_and_verify_guards("dec_o_r0");
    auto ht0 = (in_place ? d_st : d_nst).readback_and_verify_guards("dec_ht_r0");

    if (repeats >= 2) {
        d_o.poison_payload();
        if (in_place) {
            check_hip(hipMemcpy(d_st.ptr(), h_h0.data(), h_h0.size() * 4, hipMemcpyHostToDevice), "restore st");
        } else {
            d_nst.poison_payload();
        }
        check(flash_qla_decode(&dp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "decode r1");
        check_hip(hipDeviceSynchronize(), "decode sync r1");
        check(o0 == d_o.readback_and_verify_guards("dec_o_r1"), "decode repeat2 o");
        check(ht0 == (in_place ? d_st : d_nst).readback_and_verify_guards("dec_ht_r1"), "decode repeat2 ht");
    }

    const double eo = rel_l2_bf16(o0, ref_o);
    const double eht = rel_l2_fp32(ht0, ref_ht);
    if (!(eo <= 0.02 && eht <= 0.005)) {
        std::fprintf(stderr, "[DIAG %s] decode o=%.6f ht=%.6f\n", label, eo, eht);
    }
    check(eo <= 0.02 && eht <= 0.005, "decode rel_l2");
    std::printf("[PASS] %-30s o=%.4f ht=%.6f (%s, vk=%d, high32=1)\n",
                label, eo, eht, in_place ? "in-place" : "out-of-place", vk);
}

struct DecodeBenchSpec {
    const char* config;
    int batch;
    int hq;
    int hv;
    double b200_us;
    double b200_tbps;
};

static const DecodeBenchSpec kDecodeSuite14[] = {
    {"(4, 8)",    1,  4,  8, 28.06, 0.04},
    {"(4, 8)",    4,  4,  8, 27.68, 0.15},
    {"(4, 8)",    8,  4,  8, 27.84, 0.30},
    {"(4, 8)",   16,  4,  8, 27.73, 0.61},
    {"(4, 8)",   32,  4,  8, 27.57, 1.22},
    {"(4, 8)",   64,  4,  8, 30.80, 2.18},
    {"(4, 8)",  128,  4,  8, 31.06, 4.32},
    {"(16, 64)",  1, 16, 64, 27.81, 0.30},
    {"(16, 64)",  4, 16, 64, 27.98, 1.20},
    {"(16, 64)",  8, 16, 64, 30.90, 2.17},
    {"(16, 64)", 16, 16, 64, 30.78, 4.36},
    {"(16, 64)", 32, 16, 64, 50.30, 5.34},
    {"(16, 64)", 64, 16, 64, 91.30, 5.88},
    {"(16, 64)",128, 16, 64,171.39, 6.26},
};

void run_decode_bench(int num_xcds, int warmup, int iters, bool no_hip_event, int only_row,
                      bool qwen_suite, int only_vk, int only_l2, int only_inplace) {
    std::vector<DecodeBenchSpec> suite;
    if (qwen_suite) {
        for (const auto& heads : {std::pair<int, int>{16, 64}, {16, 48}, {8, 24}})
            for (int b : {1, 2, 4, 8, 16, 32})
                suite.push_back({"Qwen3.5", b, heads.first, heads.second, 0.0, 0.0});
    } else {
        suite.assign(std::begin(kDecodeSuite14), std::end(kDecodeSuite14));
    }
    const int num_rows = static_cast<int>(suite.size());
    check(warmup >= 0 && iters > 0, "decode bench requires warmup >= 0 and iters > 0");
    check(only_row < 0 || (only_row >= 0 && only_row < num_rows), "decode bench row out of range");
    check(only_vk >= -1 && only_vk <= 1 && only_l2 >= -1 && only_l2 <= 1 &&
          only_inplace >= -1 && only_inplace <= 1, "decode bench filters must be -1, 0 or 1");
    std::printf("\n=== T=1 Decode: identical useful bytes for vk=0/1 ===\n");
    for (int r = 0; r < num_rows; ++r) {
        if (only_row >= 0 && r != only_row) continue;
        const auto& s = suite[r];
      for (int vk : {0, 1}) for (int l2 : {0, 1}) for (int inplace : {0, 1}) {
        if ((only_vk >= 0 && vk != only_vk) || (only_l2 >= 0 && l2 != only_l2) ||
            (only_inplace >= 0 && inplace != only_inplace)) continue;
        const std::size_t q_bytes = std::size_t(s.batch) * s.hq * 128u * 2u;
        const std::size_t v_bytes = std::size_t(s.batch) * s.hv * 128u * 2u;
        const std::size_t g_bytes = std::size_t(s.batch) * s.hv * 4u;
        const std::size_t st_bytes = std::size_t(s.batch) * s.hv * 16384u * 4u;
        void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr, *d_b = nullptr, *d_st = nullptr, *d_o = nullptr;
        check_hip(hipMalloc(&d_q, q_bytes), "dec q");
        check_hip(hipMalloc(&d_k, q_bytes), "dec k");
        check_hip(hipMalloc(&d_v, v_bytes), "dec v");
        check_hip(hipMalloc(&d_g, g_bytes), "dec g");
        check_hip(hipMalloc(&d_b, g_bytes), "dec b");
        check_hip(hipMalloc(&d_st, st_bytes), "dec st");
        check_hip(hipMalloc(&d_o, v_bytes), "dec o");
        check_hip(hipMemset(d_q, 0, q_bytes), "z q");
        check_hip(hipMemset(d_k, 0, q_bytes), "z k");
        check_hip(hipMemset(d_v, 0, v_bytes), "z v");
        check_hip(hipMemset(d_g, 0, g_bytes), "z g");
        check_hip(hipMemset(d_b, 0, g_bytes), "z b");
        check_hip(hipMemset(d_st, 0, st_bytes), "z st");

        void* d_nst = nullptr;
        if (!inplace) check_hip(hipMalloc(&d_nst, st_bytes), "dec new state");
        FlashQlaDecodeExParams ex{};
        flash_qla_decode_ex_params_init(&ex);
        auto& dp = ex.base;
        dp.q_ptr = d_q; dp.k_ptr = d_k; dp.v_ptr = d_v;
        dp.raw_g_ptr = static_cast<const float*>(d_g);
        dp.beta_ptr = static_cast<const float*>(d_b);
        dp.state_ptr = static_cast<const float*>(d_st);
        dp.o_ptr = d_o;
        dp.new_state_ptr = static_cast<float*>(inplace ? d_st : d_nst);
        dp.batch_size = s.batch; dp.num_query_heads = s.hq; dp.num_value_heads = s.hv;
        dp.state_v_first = vk; dp.scale = 0.088388346F; dp.num_xcds = num_xcds;
        ex.use_qk_l2norm = l2;
        const std::size_t useful_bytes = 2u * st_bytes + 2u * q_bytes + 2u * v_bytes + 2u * g_bytes;
        std::printf("[DECODE_CASE] row=%d B=%d hq=%d hv=%d vk=%d l2=%d inplace=%d "
                    "state_rw_bytes=%zu useful_bytes=%zu workspace_bytes=0 warmup=%d iters=%d\n",
                    r, s.batch, s.hq, s.hv, vk, l2, inplace, 2u * st_bytes, useful_bytes, warmup, iters);
        std::fflush(stdout);

        for (int i = 0; i < warmup; ++i) check(flash_qla_decode_ex(&ex, nullptr) == 0, "dec warmup");
        if (warmup > 0) check_hip(hipDeviceSynchronize(), "dec warmup sync");
        if (!no_hip_event) {
            hipEvent_t ev0{}, ev1{};
            check_hip(hipEventCreate(&ev0), "dec ev0");
            check_hip(hipEventCreate(&ev1), "dec ev1");
            check_hip(hipEventRecord(ev0, nullptr), "dec rec0");
            for (int i = 0; i < iters; ++i) check(flash_qla_decode_ex(&ex, nullptr) == 0, "dec iter");
            check_hip(hipEventRecord(ev1, nullptr), "dec rec1");
            check_hip(hipEventSynchronize(ev1), "dec sync1");
            float ms = 0.0F;
            check_hip(hipEventElapsedTime(&ms, ev0, ev1), "dec elapsed");
            (void)hipEventDestroy(ev0);
            (void)hipEventDestroy(ev1);
            const double us = (double(ms) * 1000.0) / double(iters);
            const double rw_bytes = 2.0 * double(st_bytes);
            const double tbps = (rw_bytes * 1e-6) / us;
            std::printf("[DECODE_TIME] row=%d vk=%d l2=%d inplace=%d us=%.6f state_GBps=%.3f "
                        "useful_GBps=%.3f B200_us=%.2f B200_TBps=%.2f\n",
                        r, vk, l2, inplace, us, tbps * 1000.0,
                        static_cast<double>(useful_bytes) / (us * 1000.0), s.b200_us, s.b200_tbps);
        } else {
            for (int i = 0; i < iters; ++i) check(flash_qla_decode_ex(&ex, nullptr) == 0, "dec iter");
            check_hip(hipDeviceSynchronize(), "dec sync no_hip_event");
        }
        (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v);
        (void)hipFree(d_g); (void)hipFree(d_b); (void)hipFree(d_st); (void)hipFree(d_o);
        if (d_nst) (void)hipFree(d_nst);
      }
    }
    std::printf("DECODE_BENCH_OK\n");
    std::fflush(stdout);
}

void cpu_l2norm_fwd_bf16(
    const std::vector<std::uint16_t>& src,
    double eps,
    std::vector<std::uint16_t>& dst_bf16,
    std::vector<double>& rstd_out,
    std::vector<double>& y_f64_out) {
    const std::size_t rows = src.size() / 128u;
    dst_bf16.resize(src.size());
    rstd_out.resize(rows);
    y_f64_out.resize(src.size());
    for (std::size_t r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (int d = 0; d < 128; ++d) {
            const double x = gdn_token::bf16_bits_to_f64(src[r * 128u + d]);
            sq += x * x;
        }
        const double inv = 1.0 / std::sqrt(sq + eps);
        rstd_out[r] = inv;
        for (int d = 0; d < 128; ++d) {
            const double x = gdn_token::bf16_bits_to_f64(src[r * 128u + d]);
            const std::uint16_t yb = f32_to_bf16_rne(static_cast<float>(x * inv));
            dst_bf16[r * 128u + d] = yb;
            y_f64_out[r * 128u + d] = gdn_token::bf16_bits_to_f64(yb);
        }
    }
}

void cpu_l2norm_bwd_f64(
    const std::vector<double>& y_f64,
    const std::vector<double>& rstd,
    const std::vector<double>& dy_f64,
    std::vector<double>& dx_out) {
    const std::size_t rows = rstd.size();
    dx_out.resize(dy_f64.size());
    for (std::size_t r = 0; r < rows; ++r) {
        double dot = 0.0;
        for (int d = 0; d < 128; ++d) {
            dot += dy_f64[r * 128u + d] * y_f64[r * 128u + d];
        }
        const double inv = rstd[r];
        for (int d = 0; d < 128; ++d) {
            dx_out[r * 128u + d] = (dy_f64[r * 128u + d] - dot * y_f64[r * 128u + d]) * inv;
        }
    }
}

void run_decode_l2norm_case(
    const char* label, int batch, int hq, int hv, int vk, bool in_place,
    int num_xcds, float scale_arg, std::uint32_t seed, int repeats, float eps = 1.0e-6F,
    bool correlated = false) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> qkdist(-0.35F, 0.35F);
    std::uniform_real_distribution<float> norm_scale(0.35F, 2.2F);
    std::uniform_real_distribution<float> vdist(-0.2F, 0.2F);
    std::uniform_real_distribution<float> hdist(-0.05F, 0.05F);
    std::uniform_real_distribution<float> gdist(-0.08F, -0.005F);
    std::uniform_real_distribution<float> bdist(0.15F, 0.45F);

    const double eff_scale = (scale_arg == 0.0F) ? 0.08838834764831845 : static_cast<double>(scale_arg);
    std::vector<std::int64_t> cu{0}, co{0};
    for (int b = 0; b < batch; ++b) {
        cu.push_back(b + 1);
        co.push_back(b + 1);
    }

    std::vector<std::uint16_t> h_q(size_t(batch) * hq * 128);
    std::vector<std::uint16_t> h_k(size_t(batch) * hq * 128);
    std::vector<std::uint16_t> h_v(size_t(batch) * hv * 128);
    std::vector<float> h_g(size_t(batch) * hv), h_b(size_t(batch) * hv);
    std::vector<float> h_h0(size_t(batch) * hv * 16384);

    auto fill_unnorm = [&](std::vector<std::uint16_t>& dst) {
        for (size_t base = 0; base < dst.size(); base += 128) {
            const float row_gain = norm_scale(rng);
            for (int d = 0; d < 128; ++d) {
                dst[base + d] = f32_to_bf16_rne(qkdist(rng) * row_gain);
            }
        }
    };
    fill_unnorm(h_q);
    fill_unnorm(h_k);
    for (auto& x : h_v) x = f32_to_bf16_rne(vdist(rng));
    for (auto& x : h_g) x = gdist(rng);
    for (auto& x : h_b) x = bdist(rng);
    for (auto& x : h_h0) x = hdist(rng);
    if (correlated) {
        std::fill(h_q.begin(), h_q.end(), f32_to_bf16_rne(0.0625F));
        std::fill(h_k.begin(), h_k.end(), f32_to_bf16_rne(0.0625F));
        std::fill(h_h0.begin(), h_h0.end(), 0.0625F);
        std::fill(h_g.begin(), h_g.end(), 0.0F);
        std::fill(h_b.begin(), h_b.end(), 0.9F);
    }

    std::vector<std::uint16_t> h_qn, h_kn;
    std::vector<double> q_rstd, k_rstd, q_yf64, k_yf64;
    cpu_l2norm_fwd_bf16(h_q, static_cast<double>(eps), h_qn, q_rstd, q_yf64);
    cpu_l2norm_fwd_bf16(h_k, static_cast<double>(eps), h_kn, k_rstd, k_yf64);

    // Compare the fused FP32 normalization + BF16 RNE path to ideal FP64 normalization.
    std::vector<double> ref_o(size_t(batch) * hv * 128, 0.0);
    std::vector<double> ref_ht(size_t(batch) * hv * 16384, 0.0);
    const int gqa = hv / hq;
    for (int b = 0; b < batch; ++b) {
        for (int hv_i = 0; hv_i < hv; ++hv_i) {
            const int hq_i = hv_i / gqa;
            const std::size_t q_off = (size_t(b) * hq + hq_i) * 128u;
            const std::size_t v_off = (size_t(b) * hv + hv_i) * 128u;
            const std::size_t s_off = (size_t(b) * hv + hv_i) * 16384u;
            double qv[128], kv[128], sq_q = 0.0, sq_k = 0.0;
            for (int d = 0; d < 128; ++d) {
                qv[d] = gdn_token::bf16_bits_to_f64(h_q[q_off + d]);
                kv[d] = gdn_token::bf16_bits_to_f64(h_k[q_off + d]);
                sq_q += qv[d] * qv[d];
                sq_k += kv[d] * kv[d];
            }
            const double rq = 1.0 / std::sqrt(sq_q + static_cast<double>(eps));
            const double rk = 1.0 / std::sqrt(sq_k + static_cast<double>(eps));
            for (int d = 0; d < 128; ++d) {
                qv[d] *= rq;
                kv[d] *= rk;
            }
            const double alpha = std::exp(static_cast<double>(h_g[size_t(b) * hv + hv_i]));
            const double beta = static_cast<double>(h_b[size_t(b) * hv + hv_i]);
            for (int vd = 0; vd < 128; ++vd) {
                double dot = 0.0;
                for (int kd = 0; kd < 128; ++kd) {
                    const std::size_t idx = vk ? (size_t(vd) * 128u + kd) : (size_t(kd) * 128u + vd);
                    dot += kv[kd] * (alpha * static_cast<double>(h_h0[s_off + idx]));
                }
                const double v_val = gdn_token::bf16_bits_to_f64(h_v[v_off + vd]);
                const double y_val = beta * (v_val - dot);
                double o_val = 0.0;
                for (int kd = 0; kd < 128; ++kd) {
                    const std::size_t idx = vk ? (size_t(vd) * 128u + kd) : (size_t(kd) * 128u + vd);
                    const double h_new = alpha * static_cast<double>(h_h0[s_off + idx]) + kv[kd] * y_val;
                    ref_ht[s_off + idx] = h_new;
                    o_val += qv[kd] * h_new;
                }
                ref_o[v_off + vd] = eff_scale * o_val;
            }
        }
    }

    GuardedDevBuf d_q, d_k, d_v, d_g, d_b, d_st, d_o, d_nst;
    d_q.allocate(h_q.size() * 2, h_q.data());
    d_k.allocate(h_k.size() * 2, h_k.data());
    d_v.allocate(h_v.size() * 2, h_v.data());
    d_g.allocate(h_g.size() * 4, h_g.data());
    d_b.allocate(h_b.size() * 4, h_b.data());
    d_st.allocate(h_h0.size() * 4, h_h0.data());
    d_o.allocate(ref_o.size() * 2);
    if (!in_place) d_nst.allocate(h_h0.size() * 4);

    FlashQlaDecodeExParams dexp{};
    flash_qla_decode_ex_params_init(&dexp);
    dexp.base.q_ptr = d_q.ptr();
    dexp.base.k_ptr = d_k.ptr();
    dexp.base.v_ptr = d_v.ptr();
    dexp.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
    dexp.base.beta_ptr = static_cast<const float*>(d_b.ptr());
    dexp.base.state_ptr = static_cast<const float*>(d_st.ptr());
    dexp.base.o_ptr = d_o.ptr();
    dexp.base.new_state_ptr = static_cast<float*>(in_place ? d_st.ptr() : d_nst.ptr());
    dexp.base.batch_size = batch;
    dexp.base.num_query_heads = hq;
    dexp.base.num_value_heads = hv;
    dexp.base.state_v_first = vk;
    dexp.base.scale = scale_arg;
    dexp.base.num_xcds = num_xcds;
    dexp.use_qk_l2norm = 1;
    dexp.l2norm_eps = eps;
    check((reinterpret_cast<std::uintptr_t>(d_st.ptr()) >> 32) != 0u, "decode_ex high32 GPUVM");

    check(flash_qla_decode_ex(&dexp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "decode_ex r0");
    check_hip(hipDeviceSynchronize(), "decode_ex sync r0");
    auto o0 = d_o.readback_and_verify_guards("dec_ex_o_r0");
    auto ht0 = (in_place ? d_st : d_nst).readback_and_verify_guards("dec_ex_ht_r0");

    if (repeats >= 2) {
        d_o.poison_payload();
        if (in_place) {
            check_hip(hipMemcpy(d_st.ptr(), h_h0.data(), h_h0.size() * 4, hipMemcpyHostToDevice), "restore st ex");
        } else {
            d_nst.poison_payload();
        }
        check(flash_qla_decode_ex(&dexp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "decode_ex r1");
        check_hip(hipDeviceSynchronize(), "decode_ex sync r1");
        check(o0 == d_o.readback_and_verify_guards("dec_ex_o_r1"), "decode_ex repeat2 o");
        check(ht0 == (in_place ? d_st : d_nst).readback_and_verify_guards("dec_ex_ht_r1"), "decode_ex repeat2 ht");
    }

    const double eo = rel_l2_bf16(o0, ref_o);
    const double eht = rel_l2_fp32(ht0, ref_ht);
    check(eo <= 0.02 && eht <= 0.005, "decode_ex l2norm rel_l2");
    std::printf("[PASS] %-30s o=%.4f ht=%.6f (%s, vk=%d, l2norm=1, high32=1)\n",
                label, eo, eht, in_place ? "in-place" : "out-of-place", vk);
}

void run_decode_paged_case(
    const char* label,
    int batch,
    int hq,
    int hv,
    int vk,
    bool l2norm,
    bool in_place,
    bool fuse_gating,
    bool ab_fp32,
    bool bias_bf16,
    bool idx_is_i32,
    bool pack_qkv,
    int extra_slot_hv,
    int num_xcds,
    std::uint32_t seed,
    int repeats,
    bool null_indices_and_default_strides = false) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> qkdist(-0.35F, 0.35F);
    std::uniform_real_distribution<float> norm_scale(0.35F, 2.2F);
    std::uniform_real_distribution<float> vdist(-0.2F, 0.2F);
    std::uniform_real_distribution<float> hdist(-0.05F, 0.05F);
    std::uniform_real_distribution<float> gdist(-0.08F, -0.005F);
    std::uniform_real_distribution<float> bdist(0.15F, 0.45F);
    std::uniform_real_distribution<float> adist(-2.0F, 22.0F);
    std::uniform_real_distribution<float> b_gate_dist(-2.0F, 2.0F);
    std::uniform_real_distribution<float> alog_dist(-2.0F, 0.5F);
    std::uniform_real_distribution<float> bias_dist(-1.0F, 2.0F);

    const float scale_arg = l2norm ? 0.0F : 0.088388346F;
    const double eff_scale = (scale_arg == 0.0F) ? 0.08838834764831845 : static_cast<double>(scale_arg);
    const float sp_beta = 1.25F;
    const float sp_thresh = 20.0F;

    const int num_slots = null_indices_and_default_strides ? batch : (batch + 5);
    const std::int64_t slot_stride_elems = static_cast<std::int64_t>(hv + extra_slot_hv) * 16384LL;
    const std::int64_t qkv_dim = static_cast<std::int64_t>(hq * 128 + hq * 128 + hv * 128 + 256);

    // Build shuffled slot map with at least one -1 padding slot and (if batch >= 4) one OOB slot.
    std::vector<int> perm(static_cast<std::size_t>(num_slots));
    for (int i = 0; i < num_slots; ++i) perm[static_cast<std::size_t>(i)] = i;
    if (!null_indices_and_default_strides) {
        std::shuffle(perm.begin(), perm.end(), rng);
    }
    std::vector<std::int32_t> h_idx32(static_cast<std::size_t>(batch));
    std::vector<std::int64_t> h_idx64(static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b) {
        std::int64_t s = perm[static_cast<std::size_t>(b)];
        if (!null_indices_and_default_strides && batch >= 2 && b == 1) s = -1;
        if (!null_indices_and_default_strides && batch >= 4 && b == batch - 1) s = static_cast<std::int64_t>(num_slots + 1);
        h_idx32[static_cast<std::size_t>(b)] = static_cast<std::int32_t>(s);
        h_idx64[static_cast<std::size_t>(b)] = s;
    }

    std::vector<std::uint16_t> h_q(static_cast<std::size_t>(batch) * hq * 128);
    std::vector<std::uint16_t> h_k(static_cast<std::size_t>(batch) * hq * 128);
    std::vector<std::uint16_t> h_v(static_cast<std::size_t>(batch) * hv * 128);
    std::vector<std::uint16_t> h_mixed;

    auto fill_vec128 = [&](std::vector<std::uint16_t>& dst) {
        for (std::size_t base = 0; base < dst.size(); base += 128) {
            if (l2norm) {
                const float gain = norm_scale(rng);
                for (int d = 0; d < 128; ++d) {
                    dst[base + d] = f32_to_bf16_rne(qkdist(rng) * gain);
                }
            } else {
                float tmp[128];
                double sq = 0.0;
                for (int d = 0; d < 128; ++d) {
                    tmp[d] = qkdist(rng);
                    sq += static_cast<double>(tmp[d]) * static_cast<double>(tmp[d]);
                }
                const float inv = (sq > 1e-12) ? static_cast<float>(0.7 / std::sqrt(sq)) : 0.0F;
                for (int d = 0; d < 128; ++d) {
                    dst[base + d] = f32_to_bf16_rne(tmp[d] * inv);
                }
            }
        }
    };
    fill_vec128(h_q);
    fill_vec128(h_k);
    for (auto& x : h_v) x = f32_to_bf16_rne(vdist(rng));

    if (pack_qkv) {
        h_mixed.assign(static_cast<std::size_t>(batch) * static_cast<std::size_t>(qkv_dim), f32_to_bf16_rne(7.5F));
        for (int b = 0; b < batch; ++b) {
            const std::size_t row_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(qkv_dim);
            std::copy_n(h_q.data() + static_cast<std::size_t>(b) * hq * 128, hq * 128, h_mixed.data() + row_off);
            std::copy_n(h_k.data() + static_cast<std::size_t>(b) * hq * 128, hq * 128, h_mixed.data() + row_off + hq * 128);
            std::copy_n(h_v.data() + static_cast<std::size_t>(b) * hv * 128, hv * 128, h_mixed.data() + row_off + 2 * hq * 128);
        }
    }

    std::vector<float> h_raw_g(static_cast<std::size_t>(batch) * hv);
    std::vector<float> h_beta(static_cast<std::size_t>(batch) * hv);
    std::vector<float> h_a_f32(static_cast<std::size_t>(batch) * hv);
    std::vector<float> h_b_f32(static_cast<std::size_t>(batch) * hv);
    std::vector<std::uint16_t> h_a_bf16(static_cast<std::size_t>(batch) * hv);
    std::vector<std::uint16_t> h_b_bf16(static_cast<std::size_t>(batch) * hv);
    std::vector<float> h_alog(static_cast<std::size_t>(hv));
    std::vector<float> h_bias_f32(static_cast<std::size_t>(hv));
    std::vector<std::uint16_t> h_bias_bf16(static_cast<std::size_t>(hv));

    for (auto& x : h_raw_g) x = gdist(rng);
    for (auto& x : h_beta) x = bdist(rng);
    for (int i = 0; i < batch * hv; ++i) {
        const float af = adist(rng);
        const float bf = b_gate_dist(rng);
        h_a_f32[static_cast<std::size_t>(i)] = af;
        h_b_f32[static_cast<std::size_t>(i)] = bf;
        h_a_bf16[static_cast<std::size_t>(i)] = f32_to_bf16_rne(af);
        h_b_bf16[static_cast<std::size_t>(i)] = f32_to_bf16_rne(bf);
    }
    for (int h = 0; h < hv; ++h) {
        h_alog[static_cast<std::size_t>(h)] = alog_dist(rng);
        const float dtb = bias_dist(rng);
        h_bias_f32[static_cast<std::size_t>(h)] = dtb;
        h_bias_bf16[static_cast<std::size_t>(h)] = f32_to_bf16_rne(dtb);
    }

    std::vector<float> h_pool(static_cast<std::size_t>(num_slots) * static_cast<std::size_t>(slot_stride_elems));
    for (auto& x : h_pool) x = hdist(rng);

    // CPU FP64 reference oracle
    std::vector<double> ref_o(static_cast<std::size_t>(batch) * hv * 128, 0.0);
    std::vector<double> ref_pool(h_pool.size());
    for (std::size_t i = 0; i < h_pool.size(); ++i) ref_pool[i] = static_cast<double>(h_pool[i]);

    const int gqa = hv / hq;
    std::vector<bool> slot_touched(static_cast<std::size_t>(num_slots), false);
    for (int b = 0; b < batch; ++b) {
        const std::int64_t slot_idx = h_idx64[static_cast<std::size_t>(b)];
        if (slot_idx < 0 || slot_idx >= num_slots) {
            continue;  // ref_o stays 0.0
        }
        slot_touched[static_cast<std::size_t>(slot_idx)] = true;
        for (int hv_i = 0; hv_i < hv; ++hv_i) {
            const int hq_i = hv_i / gqa;
            const std::size_t q_off = (static_cast<std::size_t>(b) * hq + hq_i) * 128u;
            const std::size_t v_off = (static_cast<std::size_t>(b) * hv + hv_i) * 128u;
            const std::size_t s_off =
                static_cast<std::size_t>(slot_idx) * static_cast<std::size_t>(slot_stride_elems) +
                static_cast<std::size_t>(hv_i) * 16384u;

            double qv[128], kv[128], sq_q = 0.0, sq_k = 0.0;
            for (int d = 0; d < 128; ++d) {
                qv[d] = gdn_token::bf16_bits_to_f64(h_q[q_off + d]);
                kv[d] = gdn_token::bf16_bits_to_f64(h_k[q_off + d]);
                sq_q += qv[d] * qv[d];
                sq_k += kv[d] * kv[d];
            }
            if (l2norm) {
                const double rq = 1.0 / std::sqrt(sq_q + 1.0e-6);
                const double rk = 1.0 / std::sqrt(sq_k + 1.0e-6);
                for (int d = 0; d < 128; ++d) {
                    qv[d] *= rq;
                    kv[d] *= rk;
                }
            }

            double rg_val = 0.0, beta_val = 0.0;
            if (!fuse_gating) {
                rg_val = static_cast<double>(h_raw_g[static_cast<std::size_t>(b) * hv + hv_i]);
                beta_val = static_cast<double>(h_beta[static_cast<std::size_t>(b) * hv + hv_i]);
            } else {
                const std::size_t g_i = static_cast<std::size_t>(b) * hv + hv_i;
                const double a_val = ab_fp32
                    ? static_cast<double>(h_a_f32[g_i])
                    : gdn_token::bf16_bits_to_f64(h_a_bf16[g_i]);
                const double b_val = ab_fp32
                    ? static_cast<double>(h_b_f32[g_i])
                    : gdn_token::bf16_bits_to_f64(h_b_bf16[g_i]);
                const double alog_val = static_cast<double>(h_alog[static_cast<std::size_t>(hv_i)]);
                const double dtb_val = bias_bf16
                    ? gdn_token::bf16_bits_to_f64(h_bias_bf16[static_cast<std::size_t>(hv_i)])
                    : static_cast<double>(h_bias_f32[static_cast<std::size_t>(hv_i)]);
                const double x = a_val + dtb_val;
                const double bx = static_cast<double>(sp_beta) * x;
                const double softplus_x = (bx <= static_cast<double>(sp_thresh))
                    ? (1.0 / static_cast<double>(sp_beta)) * std::log(1.0 + std::exp(bx))
                    : x;
                rg_val = -std::exp(alog_val) * softplus_x;
                beta_val = 1.0 / (1.0 + std::exp(-b_val));
            }
            const double alpha = std::exp(rg_val);

            for (int vd = 0; vd < 128; ++vd) {
                double dot = 0.0;
                for (int kd = 0; kd < 128; ++kd) {
                    const std::size_t idx = vk ? (static_cast<std::size_t>(vd) * 128u + kd) : (static_cast<std::size_t>(kd) * 128u + vd);
                    dot += kv[kd] * (alpha * static_cast<double>(h_pool[s_off + idx]));
                }
                const double v_val = gdn_token::bf16_bits_to_f64(h_v[v_off + vd]);
                const double y_val = beta_val * (v_val - dot);
                double o_val = 0.0;
                for (int kd = 0; kd < 128; ++kd) {
                    const std::size_t idx = vk ? (static_cast<std::size_t>(vd) * 128u + kd) : (static_cast<std::size_t>(kd) * 128u + vd);
                    const double h_new = alpha * static_cast<double>(h_pool[s_off + idx]) + kv[kd] * y_val;
                    ref_pool[s_off + idx] = h_new;
                    o_val += qv[kd] * h_new;
                }
                ref_o[v_off + vd] = eff_scale * o_val;
            }
        }
    }

    GuardedDevBuf d_q, d_k, d_v, d_mixed, d_g, d_b, d_a, d_bg, d_alog, d_bias, d_idx, d_st, d_nst, d_o;
    if (pack_qkv) {
        d_mixed.allocate(h_mixed.size() * 2, h_mixed.data());
    } else {
        d_q.allocate(h_q.size() * 2, h_q.data());
        d_k.allocate(h_k.size() * 2, h_k.data());
        d_v.allocate(h_v.size() * 2, h_v.data());
    }
    if (!fuse_gating) {
        d_g.allocate(h_raw_g.size() * 4, h_raw_g.data());
        d_b.allocate(h_beta.size() * 4, h_beta.data());
    } else {
        if (ab_fp32) {
            d_a.allocate(h_a_f32.size() * 4, h_a_f32.data());
            d_bg.allocate(h_b_f32.size() * 4, h_b_f32.data());
        } else {
            d_a.allocate(h_a_bf16.size() * 2, h_a_bf16.data());
            d_bg.allocate(h_b_bf16.size() * 2, h_b_bf16.data());
        }
        d_alog.allocate(h_alog.size() * 4, h_alog.data());
        if (bias_bf16) d_bias.allocate(h_bias_bf16.size() * 2, h_bias_bf16.data());
        else d_bias.allocate(h_bias_f32.size() * 4, h_bias_f32.data());
    }
    if (idx_is_i32) d_idx.allocate(h_idx32.size() * 4, h_idx32.data());
    else d_idx.allocate(h_idx64.size() * 8, h_idx64.data());

    d_st.allocate(h_pool.size() * 4, h_pool.data());
    if (!in_place) d_nst.allocate(h_pool.size() * 4, h_pool.data());
    d_o.allocate(ref_o.size() * 2);

    check((reinterpret_cast<std::uintptr_t>(d_st.ptr()) >> 32) != 0u, "decode_paged high32 GPUVM");

    FlashQlaDecodePagedParams pp{};
    flash_qla_decode_paged_params_init(&pp);
    if (pack_qkv) {
        auto* base_u16 = static_cast<std::uint16_t*>(d_mixed.ptr());
        pp.base.base.q_ptr = base_u16;
        pp.base.base.k_ptr = base_u16 + hq * 128;
        pp.base.base.v_ptr = base_u16 + 2 * hq * 128;
        pp.q_row_stride_elems = qkv_dim;
        pp.k_row_stride_elems = qkv_dim;
        pp.v_row_stride_elems = qkv_dim;
    } else {
        pp.base.base.q_ptr = d_q.ptr();
        pp.base.base.k_ptr = d_k.ptr();
        pp.base.base.v_ptr = d_v.ptr();
    }
    pp.base.base.raw_g_ptr = fuse_gating ? nullptr : static_cast<const float*>(d_g.ptr());
    pp.base.base.beta_ptr = fuse_gating ? nullptr : static_cast<const float*>(d_b.ptr());
    pp.base.base.state_ptr = static_cast<const float*>(d_st.ptr());
    pp.base.base.o_ptr = d_o.ptr();
    pp.base.base.new_state_ptr = static_cast<float*>(in_place ? d_st.ptr() : d_nst.ptr());
    pp.base.base.batch_size = batch;
    pp.base.base.num_query_heads = hq;
    pp.base.base.num_value_heads = hv;
    pp.base.base.state_v_first = vk;
    pp.base.base.scale = scale_arg;
    pp.base.base.num_xcds = num_xcds;
    pp.base.use_qk_l2norm = l2norm ? 1 : 0;
    pp.base.l2norm_eps = 1.0e-6F;

    pp.state_indices_ptr = null_indices_and_default_strides ? nullptr : d_idx.ptr();
    pp.state_indices_is_i32 = idx_is_i32 ? 1 : 0;
    pp.state_slot_stride_elems = null_indices_and_default_strides ? 0 : slot_stride_elems;
    pp.num_state_slots = null_indices_and_default_strides ? 0 : num_slots;
    pp.fuse_gating = fuse_gating ? 1 : 0;
    pp.gating_ab_is_fp32 = ab_fp32 ? 1 : 0;
    pp.dt_bias_is_bf16 = bias_bf16 ? 1 : 0;
    pp.a_ptr = fuse_gating ? d_a.ptr() : nullptr;
    pp.b_ptr = fuse_gating ? d_bg.ptr() : nullptr;
    pp.a_log_ptr = fuse_gating ? static_cast<const float*>(d_alog.ptr()) : nullptr;
    pp.dt_bias_ptr = fuse_gating ? d_bias.ptr() : nullptr;
    pp.softplus_beta = sp_beta;
    pp.softplus_threshold = sp_thresh;

    check(flash_qla_decode_paged(&pp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "decode_paged r0");
    check_hip(hipDeviceSynchronize(), "decode_paged sync r0");
    auto o0 = d_o.readback_and_verify_guards("dec_paged_o_r0");
    auto ht0 = (in_place ? d_st : d_nst).readback_and_verify_guards("dec_paged_ht_r0");
    if (!in_place) (void)d_st.readback_and_verify_guards("dec_paged_src_guards");

    if (repeats >= 2) {
        d_o.poison_payload();
        if (in_place) {
            check_hip(hipMemcpy(d_st.ptr(), h_pool.data(), h_pool.size() * 4, hipMemcpyHostToDevice), "restore paged st");
        } else {
            check_hip(hipMemcpy(d_nst.ptr(), h_pool.data(), h_pool.size() * 4, hipMemcpyHostToDevice), "restore paged nst");
        }
        check(flash_qla_decode_paged(&pp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "decode_paged r1");
        check_hip(hipDeviceSynchronize(), "decode_paged sync r1");
        check(o0 == d_o.readback_and_verify_guards("dec_paged_o_r1"), "decode_paged repeat2 o");
        check(ht0 == (in_place ? d_st : d_nst).readback_and_verify_guards("dec_paged_ht_r1"), "decode_paged repeat2 ht");
    }

    // Verify padding / OOB slots produce exact zero BF16 output
    const auto* o_u16 = reinterpret_cast<const std::uint16_t*>(o0.data());
    for (int b = 0; b < batch; ++b) {
        const std::int64_t slot_idx = h_idx64[static_cast<std::size_t>(b)];
        if (slot_idx < 0 || slot_idx >= num_slots) {
            for (int i = 0; i < hv * 128; ++i) {
                check(o_u16[static_cast<std::size_t>(b) * hv * 128 + i] == 0u, "decode_paged pad/oob zero output");
            }
        }
    }
    // Verify untouched pool slots and extra slot heads were never modified
    const auto* ht_f32 = reinterpret_cast<const float*>(ht0.data());
    for (int s = 0; s < num_slots; ++s) {
        const std::size_t s_base = static_cast<std::size_t>(s) * static_cast<std::size_t>(slot_stride_elems);
        if (!slot_touched[static_cast<std::size_t>(s)]) {
            for (std::int64_t k = 0; k < slot_stride_elems; ++k) {
                check(ht_f32[s_base + k] == h_pool[s_base + k], "decode_paged untouched slot preserved");
            }
        } else if (extra_slot_hv > 0) {
            for (std::int64_t k = static_cast<std::int64_t>(hv) * 16384LL; k < slot_stride_elems; ++k) {
                check(ht_f32[s_base + k] == h_pool[s_base + k], "decode_paged extra slot heads preserved");
            }
        }
    }

    const double eo = rel_l2_bf16(o0, ref_o);
    const double eht = rel_l2_fp32(ht0, ref_pool);
    if (!(eo <= 0.02 && eht <= 0.005)) {
        std::fprintf(stderr, "[DIAG %s] decode_paged o=%.6f ht=%.6f\n", label, eo, eht);
    }
    check(eo <= 0.02 && eht <= 0.005, "decode_paged rel_l2");
    std::printf("[PASS] %-34s o=%.4f ht=%.6f (%s, vk=%d, l2=%d, fg=%d, pack=%d)\n",
                label, eo, eht, in_place ? "in-place" : "out-of-place",
                vk, l2norm ? 1 : 0, fuse_gating ? 1 : 0, pack_qkv ? 1 : 0);
}

void run_fwd_paged_case(
    const char* label,
    const std::vector<int>& seq_lens,
    int hq,
    int hv,
    int vk,
    bool l2norm,
    bool is_varlen,
    int paged_flags,
    bool idx_is_i32,
    bool include_pad_oob,
    int extra_stride_elems,
    int persistent_blocks,
    int auto_cp,
    int num_xcds,
    std::uint32_t seed,
    int repeats,
    bool null_indices = false,
    bool has_initial_state = true,
    bool in_place = true,
    bool save_h = false) {
    check(!seq_lens.empty(), "fwd_paged empty seq_lens");
    const int num_seq = static_cast<int>(seq_lens.size());
    int total_tokens = 0;
    std::vector<std::int64_t> cu(static_cast<std::size_t>(num_seq) + 1u, 0);
    for (int s = 0; s < num_seq; ++s) {
        total_tokens += seq_lens[static_cast<std::size_t>(s)];
        cu[static_cast<std::size_t>(s) + 1u] = static_cast<std::int64_t>(total_tokens);
    }
    const int batch_size = is_varlen ? 1 : num_seq;
    const int seq_tokens = is_varlen ? total_tokens : seq_lens[0];
    if (!is_varlen) {
        for (int len : seq_lens) check(len == seq_tokens, "fwd_paged dense requires uniform seq_lens");
    }

    int total_chunks = 0;
    std::vector<std::int64_t> chunk_offsets;
    if (is_varlen) {
        chunk_offsets.assign(static_cast<std::size_t>(num_seq) + 1u, 0);
        check(flash_qla_prepare_varlen_chunk_offsets(
                  cu.data(), num_seq, total_tokens, chunk_offsets.data(), &total_chunks) == FLASH_QLA_STATUS_SUCCESS,
              "fwd_paged prepare_varlen_chunk_offsets");
    } else {
        total_chunks = num_seq * ((seq_tokens + 31) / 32);
    }

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> qkdist(-0.35F, 0.35F);
    std::uniform_real_distribution<float> norm_scale(0.35F, 2.1F);
    std::uniform_real_distribution<float> vdist(-0.2F, 0.2F);
    std::uniform_real_distribution<float> hdist(-0.05F, 0.05F);
    std::uniform_real_distribution<float> gdist(-0.08F, -0.005F);
    std::uniform_real_distribution<float> bdist(0.15F, 0.45F);

    std::vector<std::uint16_t> h_q(static_cast<std::size_t>(total_tokens) * hq * 128);
    std::vector<std::uint16_t> h_k(static_cast<std::size_t>(total_tokens) * hq * 128);
    std::vector<std::uint16_t> h_v(static_cast<std::size_t>(total_tokens) * hv * 128);
    auto fill_vec128 = [&](std::vector<std::uint16_t>& dst) {
        for (std::size_t base = 0; base < dst.size(); base += 128) {
            if (l2norm) {
                const float gain = norm_scale(rng);
                for (int d = 0; d < 128; ++d) dst[base + d] = f32_to_bf16_rne(qkdist(rng) * gain);
            } else {
                float tmp[128];
                double sq = 0.0;
                for (int d = 0; d < 128; ++d) {
                    tmp[d] = qkdist(rng);
                    sq += static_cast<double>(tmp[d]) * static_cast<double>(tmp[d]);
                }
                const float inv = (sq > 1e-12) ? static_cast<float>(0.65 / std::sqrt(sq)) : 0.0F;
                for (int d = 0; d < 128; ++d) dst[base + d] = f32_to_bf16_rne(tmp[d] * inv);
            }
        }
    };
    fill_vec128(h_q);
    fill_vec128(h_k);
    for (auto& x : h_v) x = f32_to_bf16_rne(vdist(rng));

    std::vector<float> h_raw_g(static_cast<std::size_t>(total_tokens) * hv);
    std::vector<float> h_beta(static_cast<std::size_t>(total_tokens) * hv);
    for (auto& x : h_raw_g) x = gdist(rng);
    for (auto& x : h_beta) x = bdist(rng);

    const int num_slots = null_indices ? num_seq : (num_seq + 4);
    const std::int64_t slot_stride_elems = static_cast<std::int64_t>(hv) * 16384LL + extra_stride_elems;
    const std::size_t slot_head_elems = static_cast<std::size_t>(hv) * 16384u;

    std::vector<int> perm(static_cast<std::size_t>(num_slots));
    for (int i = 0; i < num_slots; ++i) perm[static_cast<std::size_t>(i)] = i;
    if (!null_indices) std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<std::int32_t> h_idx32(static_cast<std::size_t>(num_seq));
    std::vector<std::int64_t> h_idx64(static_cast<std::size_t>(num_seq));
    std::vector<bool> slot_touched(static_cast<std::size_t>(num_slots), false);
    for (int s = 0; s < num_seq; ++s) {
        std::int64_t slot = perm[static_cast<std::size_t>(s)];
        if (!null_indices && include_pad_oob) {
            if (num_seq >= 2 && s == 1) slot = -1;
            else if (num_seq >= 4 && s == num_seq - 1) slot = static_cast<std::int64_t>(num_slots + 1);
        }
        h_idx32[static_cast<std::size_t>(s)] = static_cast<std::int32_t>(slot);
        h_idx64[static_cast<std::size_t>(s)] = slot;
        if (slot >= 0 && slot < num_slots) slot_touched[static_cast<std::size_t>(slot)] = true;
    }

    std::vector<float> h_pool(static_cast<std::size_t>(num_slots) * static_cast<std::size_t>(slot_stride_elems), 0.0F);
    for (int sl = 0; sl < num_slots; ++sl) {
        const std::size_t base = static_cast<std::size_t>(sl) * static_cast<std::size_t>(slot_stride_elems);
        for (std::size_t i = 0; i < slot_head_elems; ++i) {
            h_pool[base + i] = hdist(rng);
        }
        for (std::int64_t i = static_cast<std::int64_t>(slot_head_elems); i < slot_stride_elems; ++i) {
            h_pool[base + static_cast<std::size_t>(i)] = 3.125F + 0.001F * static_cast<float>((sl * 17 + i) & 255);
        }
    }

    const bool auto_paged = (!null_indices) || (extra_stride_elems > 0) || (num_slots > 0);
    const bool paged_init = has_initial_state &&
        ((paged_flags == 0) ? auto_paged : ((paged_flags & 1) != 0));
    const bool paged_ht = (paged_flags == 0) ? auto_paged : ((paged_flags & 2) != 0);

    // Gathered contiguous initial state matching paged semantics (-1 / OOB -> zero).
    std::vector<float> h_contig_init(static_cast<std::size_t>(num_seq) * slot_head_elems, 0.0F);
    if (has_initial_state) {
        for (int s = 0; s < num_seq; ++s) {
            const std::int64_t slot = h_idx64[static_cast<std::size_t>(s)];
            if (paged_init) {
                if (slot >= 0 && slot < num_slots) {
                    const std::size_t src = static_cast<std::size_t>(slot) * static_cast<std::size_t>(slot_stride_elems);
                    std::copy_n(h_pool.data() + src, slot_head_elems,
                                h_contig_init.data() + static_cast<std::size_t>(s) * slot_head_elems);
                }
            } else {
                const std::size_t src = static_cast<std::size_t>(s) * static_cast<std::size_t>(slot_stride_elems);
                std::copy_n(h_pool.data() + src, slot_head_elems,
                            h_contig_init.data() + static_cast<std::size_t>(s) * slot_head_elems);
            }
        }
    }

    GuardedDevBuf d_q, d_k, d_v, d_g, d_b, d_cu, d_co;
    GuardedDevBuf d_ref_init, d_ref_o, d_ref_ht, d_ref_h, d_ref_ws;
    GuardedDevBuf d_pool, d_out_pool, d_contig_ht, d_idx, d_o, d_h, d_ws;

    d_q.allocate(h_q.size() * 2, h_q.data());
    d_k.allocate(h_k.size() * 2, h_k.data());
    d_v.allocate(h_v.size() * 2, h_v.data());
    d_g.allocate(h_raw_g.size() * 4, h_raw_g.data());
    d_b.allocate(h_beta.size() * 4, h_beta.data());
    if (is_varlen) {
        d_cu.allocate(cu.size() * 8, cu.data());
        d_co.allocate(chunk_offsets.size() * 8, chunk_offsets.data());
    }
    if (has_initial_state) {
        d_ref_init.allocate(h_contig_init.size() * 4, h_contig_init.data());
    }
    d_ref_o.allocate(h_v.size() * 2);
    d_ref_ht.allocate(static_cast<std::size_t>(num_seq) * slot_head_elems * 4);
    if (save_h) {
        d_ref_h.allocate(static_cast<std::size_t>(total_chunks) * slot_head_elems * 2);
        d_h.allocate(static_cast<std::size_t>(total_chunks) * slot_head_elems * 2);
    }

    // 1) Reference execution via flash_qla_fwd_ex
    FlashQlaFwdExParams ref_p{};
    flash_qla_fwd_ex_params_init(&ref_p);
    ref_p.base.q_ptr = d_q.ptr();
    ref_p.base.k_ptr = d_k.ptr();
    ref_p.base.v_ptr = d_v.ptr();
    ref_p.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
    ref_p.base.beta_ptr = static_cast<const float*>(d_b.ptr());
    ref_p.base.initial_state_ptr = has_initial_state ? static_cast<const float*>(d_ref_init.ptr()) : nullptr;
    ref_p.base.cu_seqlens_ptr = is_varlen ? static_cast<const std::int64_t*>(d_cu.ptr()) : nullptr;
    ref_p.base.chunk_offsets_ptr = is_varlen ? static_cast<const std::int64_t*>(d_co.ptr()) : nullptr;
    ref_p.base.o_ptr = d_ref_o.ptr();
    ref_p.base.h_ptr = save_h ? d_ref_h.ptr() : nullptr;
    ref_p.base.ht_ptr = static_cast<float*>(d_ref_ht.ptr());
    ref_p.base.batch_size = batch_size;
    ref_p.base.num_tokens = seq_tokens;
    ref_p.base.num_sequences = num_seq;
    ref_p.base.num_query_heads = hq;
    ref_p.base.num_value_heads = hv;
    ref_p.base.total_chunks = total_chunks;
    ref_p.base.is_varlen = is_varlen ? 1 : 0;
    ref_p.base.state_v_first = vk;
    ref_p.base.persistent_blocks = persistent_blocks;
    ref_p.base.auto_cp = auto_cp;
    ref_p.base.num_xcds = num_xcds;
    ref_p.use_qk_l2norm = l2norm ? 1 : 0;
    const size_t ref_ws_bytes = flash_qla_fwd_ex_workspace_bytes(&ref_p);
    d_ref_ws.allocate(ref_ws_bytes);
    check(flash_qla_fwd_ex_bind_workspace(&ref_p, d_ref_ws.ptr(), ref_ws_bytes) == FLASH_QLA_STATUS_SUCCESS,
          "fwd_paged ref bind");
    check(flash_qla_fwd_ex(&ref_p, nullptr) == FLASH_QLA_STATUS_SUCCESS, "fwd_paged ref launch");
    check_hip(hipDeviceSynchronize(), "fwd_paged ref sync");
    const auto ref_o_bytes = d_ref_o.readback_and_verify_guards("fwd_paged_ref_o");
    const auto ref_ht_bytes = d_ref_ht.readback_and_verify_guards("fwd_paged_ref_ht");
    std::vector<double> ref_o_f64(h_v.size(), 0.0);
    const auto* ref_o_u16 = reinterpret_cast<const std::uint16_t*>(ref_o_bytes.data());
    for (std::size_t i = 0; i < h_v.size(); ++i) ref_o_f64[i] = gdn_token::bf16_bits_to_f64(ref_o_u16[i]);
    const auto* ref_ht_f32 = reinterpret_cast<const float*>(ref_ht_bytes.data());

    // 2) Paged execution via flash_qla_fwd_paged
    d_pool.allocate(h_pool.size() * 4, h_pool.data());
    if (paged_ht && !in_place) d_out_pool.allocate(h_pool.size() * 4, h_pool.data());
    if (!paged_ht) d_contig_ht.allocate(static_cast<std::size_t>(num_seq) * slot_head_elems * 4);
    if (!null_indices) {
        if (idx_is_i32) d_idx.allocate(h_idx32.size() * 4, h_idx32.data());
        else d_idx.allocate(h_idx64.size() * 8, h_idx64.data());
    }
    d_o.allocate(h_v.size() * 2);

    FlashQlaFwdPagedParams pp{};
    flash_qla_fwd_paged_params_init(&pp);
    pp.base.base.q_ptr = d_q.ptr();
    pp.base.base.k_ptr = d_k.ptr();
    pp.base.base.v_ptr = d_v.ptr();
    pp.base.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
    pp.base.base.beta_ptr = static_cast<const float*>(d_b.ptr());
    pp.base.base.initial_state_ptr = has_initial_state
        ? static_cast<const float*>(paged_init ? d_pool.ptr() : d_ref_init.ptr())
        : nullptr;
    pp.base.base.cu_seqlens_ptr = is_varlen ? static_cast<const std::int64_t*>(d_cu.ptr()) : nullptr;
    pp.base.base.chunk_offsets_ptr = is_varlen ? static_cast<const std::int64_t*>(d_co.ptr()) : nullptr;
    pp.base.base.o_ptr = d_o.ptr();
    pp.base.base.h_ptr = save_h ? d_h.ptr() : nullptr;
    pp.base.base.ht_ptr = static_cast<float*>(
        paged_ht ? (in_place ? d_pool.ptr() : d_out_pool.ptr()) : d_contig_ht.ptr());
    pp.base.base.batch_size = batch_size;
    pp.base.base.num_tokens = seq_tokens;
    pp.base.base.num_sequences = num_seq;
    pp.base.base.num_query_heads = hq;
    pp.base.base.num_value_heads = hv;
    pp.base.base.total_chunks = total_chunks;
    pp.base.base.is_varlen = is_varlen ? 1 : 0;
    pp.base.base.state_v_first = vk;
    pp.base.base.persistent_blocks = persistent_blocks;
    pp.base.base.auto_cp = auto_cp;
    pp.base.base.num_xcds = num_xcds;
    pp.base.use_qk_l2norm = l2norm ? 1 : 0;
    pp.state_indices_ptr = null_indices ? nullptr : d_idx.ptr();
    pp.state_indices_is_i32 = idx_is_i32 ? 1 : 0;
    pp.paged_state_flags = paged_flags;
    pp.state_slot_stride_elems = (null_indices && extra_stride_elems == 0) ? 0 : slot_stride_elems;
    pp.num_state_slots = (null_indices && extra_stride_elems == 0) ? 0 : num_slots;

    const size_t p_ws_bytes = flash_qla_fwd_paged_workspace_bytes(&pp);
    d_ws.allocate(p_ws_bytes);
    check(flash_qla_fwd_paged_bind_workspace(&pp, d_ws.ptr(), p_ws_bytes) == FLASH_QLA_STATUS_SUCCESS,
          "fwd_paged bind");
    check(flash_qla_fwd_paged(&pp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "fwd_paged launch r0");
    check_hip(hipDeviceSynchronize(), "fwd_paged sync r0");

    GuardedDevBuf& ht_buf = paged_ht ? (in_place ? d_pool : d_out_pool) : d_contig_ht;
    const auto o0 = d_o.readback_and_verify_guards("fwd_paged_o0");
    const auto ht0 = ht_buf.readback_and_verify_guards("fwd_paged_ht0");
    if (!paged_ht || !in_place) {
        const auto src_after = d_pool.readback_and_verify_guards("fwd_paged_src_untouched");
        const auto* src_f = reinterpret_cast<const float*>(src_after.data());
        for (std::size_t i = 0; i < h_pool.size(); ++i) {
            check(src_f[i] == h_pool[i], "fwd_paged source pool mutated");
        }
    }

    if (repeats >= 2) {
        d_o.poison_payload();
        if (paged_ht) {
            check_hip(hipMemcpy(ht_buf.ptr(), h_pool.data(), h_pool.size() * 4, hipMemcpyHostToDevice),
                      "fwd_paged restore pool r1");
        } else {
            ht_buf.poison_payload();
        }
        check(flash_qla_fwd_paged(&pp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "fwd_paged launch r1");
        check_hip(hipDeviceSynchronize(), "fwd_paged sync r1");
        check(o0 == d_o.readback_and_verify_guards("fwd_paged_o1"), "fwd_paged repeat2 o");
        check(ht0 == ht_buf.readback_and_verify_guards("fwd_paged_ht1"), "fwd_paged repeat2 ht");
    }

    const double eo = rel_l2_bf16(o0, ref_o_f64);
    const auto* got_ht = reinterpret_cast<const float*>(ht0.data());
    double max_eht = 0.0;
    for (int s = 0; s < num_seq; ++s) {
        const std::int64_t slot = h_idx64[static_cast<std::size_t>(s)];
        const float* got_seq = nullptr;
        if (paged_ht) {
            if (slot < 0 || slot >= num_slots) continue;
            got_seq = got_ht + static_cast<std::size_t>(slot) * static_cast<std::size_t>(slot_stride_elems);
        } else {
            got_seq = got_ht + static_cast<std::size_t>(s) * slot_head_elems;
        }
        const float* ref_seq = ref_ht_f32 + static_cast<std::size_t>(s) * slot_head_elems;
        double err2 = 0.0, ref2 = 0.0;
        for (std::size_t i = 0; i < slot_head_elems; ++i) {
            const double gv = static_cast<double>(got_seq[i]);
            check(std::isfinite(gv), "fwd_paged non-finite ht");
            const double d = gv - static_cast<double>(ref_seq[i]);
            err2 += d * d;
            ref2 += static_cast<double>(ref_seq[i]) * static_cast<double>(ref_seq[i]);
        }
        const double es = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
        if (es > max_eht) max_eht = es;
    }

    if (paged_ht) {
        for (int sl = 0; sl < num_slots; ++sl) {
            const std::size_t base = static_cast<std::size_t>(sl) * static_cast<std::size_t>(slot_stride_elems);
            if (!slot_touched[static_cast<std::size_t>(sl)]) {
                for (std::int64_t i = 0; i < slot_stride_elems; ++i) {
                    check(got_ht[base + static_cast<std::size_t>(i)] == h_pool[base + static_cast<std::size_t>(i)],
                          "fwd_paged untouched slot mutated");
                }
            } else if (extra_stride_elems > 0) {
                for (std::int64_t i = static_cast<std::int64_t>(slot_head_elems); i < slot_stride_elems; ++i) {
                    check(got_ht[base + static_cast<std::size_t>(i)] == h_pool[base + static_cast<std::size_t>(i)],
                          "fwd_paged extra slot tail mutated");
                }
            }
        }
    }

    if (!(eo <= 0.01 && max_eht <= 0.005)) {
        std::fprintf(stderr, "[DIAG %s] fwd_paged eo=%.6f eht=%.6f\n", label, eo, max_eht);
    }
    check(eo <= 0.01 && max_eht <= 0.005, "fwd_paged rel_l2");
    std::printf("[PASS] %-34s o=%.6f ht=%.6f (flags=%d, h0=%d, ip=%d, vk=%d, l2=%d, cp=%d)\n",
                label, eo, max_eht, paged_flags, has_initial_state ? 1 : 0, in_place ? 1 : 0,
                vk, l2norm ? 1 : 0, auto_cp);
}

void run_decode_paged_bench(int num_xcds, int warmup, int iters, bool no_hip_event,
                            int batch = 32, int hq = 16, int hv = 32, int mode = 0) {
    const int vk = 1, l2 = 1;
    const std::size_t q_bytes = std::size_t(batch) * hq * 128u * 2u;
    const std::size_t v_bytes = std::size_t(batch) * hv * 128u * 2u;
    const std::size_t g_bytes = std::size_t(batch) * hv * 4u;
    const std::size_t st_bytes = std::size_t(batch) * hv * 16384u * 4u;
    const std::size_t ab_bytes = std::size_t(batch) * hv * 2u;
    const std::size_t hv_f32_bytes = std::size_t(hv) * 4u;
    const std::size_t idx_bytes = std::size_t(batch) * 4u;
    const std::int64_t qkv_dim = std::int64_t(hq * 128 + hq * 128 + hv * 128);
    const std::size_t mixed_bytes = std::size_t(batch) * std::size_t(qkv_dim) * 2u;

    void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_mixed = nullptr;
    void *d_g = nullptr, *d_b = nullptr, *d_st = nullptr, *d_o = nullptr;
    void *d_a = nullptr, *d_bg = nullptr, *d_alog = nullptr, *d_bias = nullptr, *d_idx = nullptr;
    check_hip(hipMalloc(&d_q, q_bytes), "bench q");
    check_hip(hipMalloc(&d_k, q_bytes), "bench k");
    check_hip(hipMalloc(&d_v, v_bytes), "bench v");
    check_hip(hipMalloc(&d_mixed, mixed_bytes), "bench mixed");
    check_hip(hipMalloc(&d_g, g_bytes), "bench g");
    check_hip(hipMalloc(&d_b, g_bytes), "bench b");
    check_hip(hipMalloc(&d_st, st_bytes), "bench st");
    check_hip(hipMalloc(&d_o, v_bytes), "bench o");
    check_hip(hipMalloc(&d_a, ab_bytes), "bench a");
    check_hip(hipMalloc(&d_bg, ab_bytes), "bench bg");
    check_hip(hipMalloc(&d_alog, hv_f32_bytes), "bench alog");
    check_hip(hipMalloc(&d_bias, hv_f32_bytes), "bench bias");
    check_hip(hipMalloc(&d_idx, idx_bytes), "bench idx");

    check_hip(hipMemset(d_q, 0, q_bytes), "z q");
    check_hip(hipMemset(d_k, 0, q_bytes), "z k");
    check_hip(hipMemset(d_v, 0, v_bytes), "z v");
    check_hip(hipMemset(d_mixed, 0, mixed_bytes), "z mixed");
    check_hip(hipMemset(d_g, 0, g_bytes), "z g");
    check_hip(hipMemset(d_b, 0, g_bytes), "z b");
    check_hip(hipMemset(d_st, 0, st_bytes), "z st");
    check_hip(hipMemset(d_a, 0, ab_bytes), "z a");
    check_hip(hipMemset(d_bg, 0, ab_bytes), "z bg");
    check_hip(hipMemset(d_alog, 0, hv_f32_bytes), "z alog");
    check_hip(hipMemset(d_bias, 0, hv_f32_bytes), "z bias");
    std::vector<std::int32_t> h_idx(batch);
    for (int i = 0; i < batch; ++i) h_idx[i] = (i * 7 + 3) % batch;
    check_hip(hipMemcpy(d_idx, h_idx.data(), idx_bytes, hipMemcpyHostToDevice), "cp idx");

    FlashQlaDecodeExParams ex{};
    flash_qla_decode_ex_params_init(&ex);
    ex.base.q_ptr = d_q; ex.base.k_ptr = d_k; ex.base.v_ptr = d_v;
    ex.base.raw_g_ptr = static_cast<const float*>(d_g);
    ex.base.beta_ptr = static_cast<const float*>(d_b);
    ex.base.state_ptr = static_cast<const float*>(d_st);
    ex.base.o_ptr = d_o;
    ex.base.new_state_ptr = static_cast<float*>(d_st);
    ex.base.batch_size = batch; ex.base.num_query_heads = hq; ex.base.num_value_heads = hv;
    ex.base.state_v_first = vk; ex.base.scale = 0.0F; ex.base.num_xcds = num_xcds;
    ex.use_qk_l2norm = l2;

    FlashQlaDecodePagedParams pp{};
    flash_qla_decode_paged_params_init(&pp);
    pp.base = ex;
    auto* m_u16 = static_cast<std::uint16_t*>(d_mixed);
    pp.base.base.q_ptr = m_u16;
    pp.base.base.k_ptr = m_u16 + hq * 128;
    pp.base.base.v_ptr = m_u16 + 2 * hq * 128;
    pp.base.base.raw_g_ptr = nullptr;
    pp.base.base.beta_ptr = nullptr;
    pp.q_row_stride_elems = qkv_dim;
    pp.k_row_stride_elems = qkv_dim;
    pp.v_row_stride_elems = qkv_dim;
    pp.state_indices_ptr = d_idx;
    pp.state_indices_is_i32 = 1;
    pp.num_state_slots = batch;
    pp.fuse_gating = 1;
    pp.gating_ab_is_fp32 = 0;
    pp.dt_bias_is_bf16 = 0;
    pp.a_ptr = d_a;
    pp.b_ptr = d_bg;
    pp.a_log_ptr = static_cast<const float*>(d_alog);
    pp.dt_bias_ptr = d_bias;

    std::printf("\n=== Decode Bench: Contiguous vs Paged+FusedGating+StridedQKV (B=%d Hq=%d Hv=%d vk=%d l2=%d xcds=%d mode=%d) ===\n",
                batch, hq, hv, vk, l2, num_xcds, mode);
    if (mode == 0 || mode == 1) {
        for (int i = 0; i < warmup; ++i) check(flash_qla_decode_ex(&ex, nullptr) == 0, "bench contig warmup");
        if (warmup > 0) check_hip(hipDeviceSynchronize(), "bench contig warmup sync");
        for (int i = 0; i < iters; ++i) check(flash_qla_decode_ex(&ex, nullptr) == 0, "bench contig iter");
        check_hip(hipDeviceSynchronize(), "bench contig sync");
    }

    if (mode == 0 || mode == 2) {
        for (int i = 0; i < warmup; ++i) check(flash_qla_decode_paged(&pp, nullptr) == 0, "bench paged warmup");
        if (warmup > 0) check_hip(hipDeviceSynchronize(), "bench paged warmup sync");
        for (int i = 0; i < iters; ++i) check(flash_qla_decode_paged(&pp, nullptr) == 0, "bench paged iter");
        check_hip(hipDeviceSynchronize(), "bench paged sync");
    }
    (void)no_hip_event;

    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v); (void)hipFree(d_mixed);
    (void)hipFree(d_g); (void)hipFree(d_b); (void)hipFree(d_st); (void)hipFree(d_o);
    (void)hipFree(d_a); (void)hipFree(d_bg); (void)hipFree(d_alog); (void)hipFree(d_bias); (void)hipFree(d_idx);
    std::printf("DECODE_PAGED_BENCH_OK\n");
    std::fflush(stdout);
}

void run_feature_parity_cases(int repeats, int subcase = -1) {
    // 1. Optional a_ptr=nullptr && g_ptr=nullptr in FWD + dh0_ptr=nullptr (has_initial_state=0) in BWD + scale=0.0F default
    if (subcase < 0 || subcase == 0) {
        std::mt19937 rng(901u);
        std::uniform_real_distribution<float> qkdist(-0.08F, 0.08F);
        std::uniform_real_distribution<float> vdist(-0.2F, 0.2F);
        std::uniform_real_distribution<float> gdist(-0.08F, -0.005F);
        std::uniform_real_distribution<float> bdist(0.15F, 0.45F);
        const int batch = 3, tokens = 128, hq = 2, hv = 6, vk = 0, chunks = batch * (tokens / 32);
        const double eff_scale = 0.08838834764831845;
        std::vector<std::int64_t> cu{0, 128, 256, 384}, co{0, 4, 8, 12};
        const int tot_tok = batch * tokens;
        std::vector<std::uint16_t> h_q(size_t(tot_tok) * hq * 128), h_k(size_t(tot_tok) * hq * 128);
        std::vector<std::uint16_t> h_v(size_t(tot_tok) * hv * 128), h_do(size_t(tot_tok) * hv * 128);
        std::vector<float> h_g(size_t(tot_tok) * hv), h_b(size_t(tot_tok) * hv);
        std::vector<float> zero_h0(size_t(batch) * hv * 16384, 0.0F);
        for (size_t base = 0; base < h_q.size(); base += 128) {
            float tq[128], tk[128];
            double sq = 0.0, sk = 0.0;
            for (int d = 0; d < 128; ++d) {
                tq[d] = qkdist(rng); tk[d] = qkdist(rng);
                sq += double(tq[d]) * double(tq[d]); sk += double(tk[d]) * double(tk[d]);
            }
            for (int d = 0; d < 128; ++d) {
                h_q[base + d] = f32_to_bf16_rne(tq[d] * float(0.7 / std::sqrt(sq)));
                h_k[base + d] = f32_to_bf16_rne(tk[d] * float(0.7 / std::sqrt(sk)));
            }
        }
        for (auto& x : h_v) x = f32_to_bf16_rne(vdist(rng));
        for (auto& x : h_do) x = f32_to_bf16_rne(vdist(rng));
        for (auto& x : h_g) x = gdist(rng);
        for (auto& x : h_b) x = bdist(rng);

        const gdn_token::Shape shape{hq, hv, batch, vk, tot_tok, chunks, eff_scale};
        std::vector<double> ref_a, ref_g, ref_o, ref_h, ref_ht;
        gdn_token::cpu_forward_all(shape, h_q.data(), h_k.data(), h_v.data(), h_b.data(), h_g.data(),
                                   zero_h0.data(), cu.data(), co.data(), ref_a, ref_g, ref_o, ref_h, ref_ht);
        std::vector<double> ref_dq, ref_dk, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh;
        gdn_token::cpu_backward_all(shape, h_q.data(), h_k.data(), h_v.data(), h_do.data(), h_b.data(), h_g.data(),
                                    zero_h0.data(), zero_h0.data(), cu.data(), co.data(),
                                    ref_dq, ref_dk, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh);

        GuardedDevBuf d_q, d_k, d_v, d_do, d_g, d_b, d_fo, d_fht, d_fws;
        d_q.allocate(h_q.size() * 2, h_q.data());
        d_k.allocate(h_k.size() * 2, h_k.data());
        d_v.allocate(h_v.size() * 2, h_v.data());
        d_do.allocate(h_do.size() * 2, h_do.data());
        d_g.allocate(h_g.size() * 4, h_g.data());
        d_b.allocate(h_b.size() * 4, h_b.data());
        d_fo.allocate(ref_o.size() * 2);
        d_fht.allocate(ref_ht.size() * 4);

        FlashQlaFwdExParams fex_ag{};
        flash_qla_fwd_ex_params_init(&fex_ag);
        fex_ag.base.q_ptr = d_q.ptr(); fex_ag.base.k_ptr = d_k.ptr(); fex_ag.base.v_ptr = d_v.ptr();
        fex_ag.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
        fex_ag.base.beta_ptr = static_cast<const float*>(d_b.ptr());
        fex_ag.base.initial_state_ptr = nullptr;
        fex_ag.base.a_ptr = nullptr; fex_ag.base.g_ptr = nullptr; fex_ag.base.h_ptr = nullptr;
        fex_ag.base.o_ptr = d_fo.ptr(); fex_ag.base.ht_ptr = static_cast<float*>(d_fht.ptr());
        fex_ag.base.batch_size = batch; fex_ag.base.num_tokens = tokens; fex_ag.base.num_sequences = batch;
        fex_ag.base.num_query_heads = hq; fex_ag.base.num_value_heads = hv; fex_ag.base.total_chunks = chunks;
        fex_ag.base.is_varlen = 0; fex_ag.base.state_v_first = vk;
        fex_ag.base.persistent_blocks = 12; fex_ag.base.scale = 0.0F; fex_ag.base.auto_cp = 1; fex_ag.base.num_xcds = 0;
        const size_t fws_bytes = flash_qla_fwd_ex_workspace_bytes(&fex_ag);
        check(fws_bytes > 0, "fwd_ex null a+g ws > 0");
        d_fws.allocate(fws_bytes);
        check(flash_qla_fwd_ex_bind_workspace(&fex_ag, d_fws.ptr(), fws_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind fwd_ex null ag");
        check(flash_qla_fwd_ex(&fex_ag, nullptr) == FLASH_QLA_STATUS_SUCCESS, "fwd_ex null ag r0");
        check_hip(hipDeviceSynchronize(), "fwd_ex null ag sync");
        auto fo0 = d_fo.readback_and_verify_guards("fwd_null_ag_o");
        auto fht0 = d_fht.readback_and_verify_guards("fwd_null_ag_ht");
        (void)d_fws.readback_and_verify_guards("fwd_null_ag_ws");
        if (repeats >= 2) {
            d_fo.poison_payload(); d_fht.poison_payload(); d_fws.poison_payload();
            check(flash_qla_fwd_ex(&fex_ag, nullptr) == FLASH_QLA_STATUS_SUCCESS, "fwd_ex null ag r1");
            check_hip(hipDeviceSynchronize(), "fwd_ex null ag sync r1");
            check(fo0 == d_fo.readback_and_verify_guards("fwd_null_ag_o1"), "fwd_ex null ag repeat2 o");
            check(fht0 == d_fht.readback_and_verify_guards("fwd_null_ag_ht1"), "fwd_ex null ag repeat2 ht");
        }
        const double eo = rel_l2_bf16(fo0, ref_o);
        const double eht = rel_l2_fp32(fht0, ref_ht);
        check(eo <= 0.02 && eht <= 0.02, "fwd_ex null a+g & scale=0 default rel_l2");

        GuardedDevBuf d_dq, d_dk, d_dv, d_dg, d_db, d_bws;
        d_dq.allocate(ref_dq.size() * 2); d_dk.allocate(ref_dk.size() * 2); d_dv.allocate(ref_dv.size() * 2);
        d_dg.allocate(ref_dg.size() * 4); d_db.allocate(ref_db.size() * 4);
        FlashQlaBwdExParams bex_ag{};
        flash_qla_bwd_ex_params_init(&bex_ag);
        bex_ag.base.q_ptr = d_q.ptr(); bex_ag.base.k_ptr = d_k.ptr(); bex_ag.base.v_ptr = d_v.ptr();
        bex_ag.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
        bex_ag.base.beta_ptr = static_cast<const float*>(d_b.ptr());
        bex_ag.base.dout_ptr = d_do.ptr();
        bex_ag.base.initial_state_ptr = nullptr; bex_ag.base.dht_ptr = nullptr;
        bex_ag.base.dq_ptr = d_dq.ptr(); bex_ag.base.dk_ptr = d_dk.ptr(); bex_ag.base.dv_ptr = d_dv.ptr();
        bex_ag.base.dg_ptr = static_cast<float*>(d_dg.ptr());
        bex_ag.base.dbeta_ptr = static_cast<float*>(d_db.ptr());
        bex_ag.base.dh0_ptr = nullptr;
        bex_ag.base.batch_size = batch; bex_ag.base.num_tokens = tokens; bex_ag.base.num_sequences = batch;
        bex_ag.base.num_query_heads = hq; bex_ag.base.num_value_heads = hv; bex_ag.base.total_chunks = chunks;
        bex_ag.base.is_varlen = 0; bex_ag.base.state_v_first = vk;
        bex_ag.base.has_initial_state = 0; bex_ag.base.has_dht = 0;
        bex_ag.base.persistent_blocks = 12; bex_ag.base.scale = 0.0F; bex_ag.base.auto_cp = 1; bex_ag.base.num_xcds = 0;
        const size_t bws_bytes = flash_qla_bwd_ex_workspace_bytes(&bex_ag);
        d_bws.allocate(bws_bytes);
        check(flash_qla_bwd_ex_bind_workspace(&bex_ag, d_bws.ptr(), bws_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind bwd_ex null dh0");
        check(flash_qla_bwd_ex(&bex_ag, nullptr) == FLASH_QLA_STATUS_SUCCESS, "bwd_ex null dh0 r0");
        check_hip(hipDeviceSynchronize(), "bwd_ex null dh0 sync");
        auto dq0 = d_dq.readback_and_verify_guards("bwd_null_dh0_dq");
        auto dk0 = d_dk.readback_and_verify_guards("bwd_null_dh0_dk");
        auto dv0 = d_dv.readback_and_verify_guards("bwd_null_dh0_dv");
        auto db0 = d_db.readback_and_verify_guards("bwd_null_dh0_db");
        auto dg0 = d_dg.readback_and_verify_guards("bwd_null_dh0_dg");
        (void)d_bws.readback_and_verify_guards("bwd_null_dh0_ws");
        if (repeats >= 2) {
            d_dq.poison_payload(); d_dk.poison_payload(); d_dv.poison_payload();
            d_db.poison_payload(); d_dg.poison_payload(); d_bws.poison_payload();
            check(flash_qla_bwd_ex(&bex_ag, nullptr) == FLASH_QLA_STATUS_SUCCESS, "bwd_ex null dh0 r1");
            check_hip(hipDeviceSynchronize(), "bwd_ex null dh0 sync r1");
            check(dq0 == d_dq.readback_and_verify_guards("bwd_null_dh0_dq1"), "bwd_ex null dh0 repeat2 dq");
            check(dk0 == d_dk.readback_and_verify_guards("bwd_null_dh0_dk1"), "bwd_ex null dh0 repeat2 dk");
            check(dv0 == d_dv.readback_and_verify_guards("bwd_null_dh0_dv1"), "bwd_ex null dh0 repeat2 dv");
            check(db0 == d_db.readback_and_verify_guards("bwd_null_dh0_db1"), "bwd_ex null dh0 repeat2 db");
            check(dg0 == d_dg.readback_and_verify_guards("bwd_null_dh0_dg1"), "bwd_ex null dh0 repeat2 dg");
        }
        const double eq = rel_l2_bf16(dq0, ref_dq);
        const double ek = rel_l2_bf16(dk0, ref_dk);
        const double ev = rel_l2_bf16(dv0, ref_dv);
        const double eb = rel_l2_fp32(db0, ref_db);
        const double eg = rel_l2_fp32(dg0, ref_dg);
        check(eq <= 0.02 && ek <= 0.02 && ev <= 0.02 && eb <= 0.02 && eg <= 0.02, "bwd_ex null dh0 & scale=0 rel_l2");

        // P2-6: legacy flash_qla_{fwd,bwd,decode} with explicit scale=0.0F must preserve literal zero scale!
        {
            std::uniform_real_distribution<float> hdist0(-0.05F, 0.05F);
            std::vector<float> h_h0_z(size_t(batch) * hv * 16384), h_dht_z(size_t(batch) * hv * 16384);
            for (auto& x : h_h0_z) x = hdist0(rng);
            for (auto& x : h_dht_z) x = hdist0(rng);
            const gdn_token::Shape zshape{hq, hv, batch, vk, tot_tok, chunks, 0.0};
            std::vector<double> z_a, z_g, z_o, z_h, z_ht;
            gdn_token::cpu_forward_all(zshape, h_q.data(), h_k.data(), h_v.data(), h_b.data(), h_g.data(),
                                       h_h0_z.data(), cu.data(), co.data(), z_a, z_g, z_o, z_h, z_ht);
            std::vector<double> z_dq, z_dk, z_dv, z_db, z_dg, z_dh0, z_ba, z_bg, z_bh;
            gdn_token::cpu_backward_all(zshape, h_q.data(), h_k.data(), h_v.data(), h_do.data(), h_b.data(), h_g.data(),
                                        h_h0_z.data(), h_dht_z.data(), cu.data(), co.data(),
                                        z_dq, z_dk, z_dv, z_db, z_dg, z_dh0, z_ba, z_bg, z_bh);
            GuardedDevBuf d_h0_z, d_dht_z, d_dh0_z;
            d_h0_z.allocate(h_h0_z.size() * 4, h_h0_z.data());
            d_dht_z.allocate(h_dht_z.size() * 4, h_dht_z.data());
            d_dh0_z.allocate(z_dh0.size() * 4);

            FlashQlaFwdParams leg_fp = fex_ag.base;
            leg_fp.initial_state_ptr = static_cast<const float*>(d_h0_z.ptr());
            leg_fp.scale = 0.0F;
            d_fo.poison_payload(); d_fht.poison_payload();
            check(flash_qla_fwd(&leg_fp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "legacy fwd scale=0");
            check_hip(hipDeviceSynchronize(), "legacy fwd scale=0 sync");
            auto zfo = d_fo.readback_and_verify_guards("leg_fo");
            for (size_t i = 0; i < zfo.size(); i += 2) {
                std::uint16_t u = 0;
                std::memcpy(&u, zfo.data() + i, 2);
                check((u & 0x7FFFu) == 0u, "legacy fwd scale=0 must emit exact zero O");
            }
            check(rel_l2_fp32(d_fht.readback_and_verify_guards("leg_fht"), z_ht) <= 0.01,
                  "legacy fwd scale=0 ht matches oracle");

            FlashQlaBwdParams leg_bp = bex_ag.base;
            leg_bp.has_initial_state = 1; leg_bp.initial_state_ptr = static_cast<const float*>(d_h0_z.ptr());
            leg_bp.has_dht = 1; leg_bp.dht_ptr = static_cast<const float*>(d_dht_z.ptr());
            leg_bp.dh0_ptr = static_cast<float*>(d_dh0_z.ptr());
            leg_bp.scale = 0.0F;
            d_dq.poison_payload(); d_dk.poison_payload(); d_dv.poison_payload();
            d_db.poison_payload(); d_dg.poison_payload(); d_dh0_z.poison_payload();
            check(flash_qla_bwd(&leg_bp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "legacy bwd scale=0");
            check_hip(hipDeviceSynchronize(), "legacy bwd scale=0 sync");
            auto zdq = d_dq.readback_and_verify_guards("leg_dq");
            for (size_t i = 0; i < zdq.size(); i += 2) {
                std::uint16_t u = 0;
                std::memcpy(&u, zdq.data() + i, 2);
                check((u & 0x7FFFu) == 0u, "legacy bwd scale=0 must emit exact zero dQ");
            }
            check(rel_l2_bf16(d_dk.readback_and_verify_guards("leg_dk"), z_dk) <= 0.02 &&
                  rel_l2_bf16(d_dv.readback_and_verify_guards("leg_dv"), z_dv) <= 0.02 &&
                  rel_l2_fp32(d_db.readback_and_verify_guards("leg_db"), z_db) <= 0.02 &&
                  rel_l2_fp32(d_dg.readback_and_verify_guards("leg_dg"), z_dg) <= 0.02 &&
                  rel_l2_fp32(d_dh0_z.readback_and_verify_guards("leg_dh0"), z_dh0) <= 0.02,
                  "legacy bwd scale=0 dht->dK/dV/db/dg/dh0 matches oracle");

            // Legacy decode scale=0.0F -> literal 0 output O
            GuardedDevBuf d_dec_o, d_dec_nst;
            d_dec_o.allocate(size_t(batch) * hv * 128 * 2);
            d_dec_nst.allocate(h_h0_z.size() * 4);
            FlashQlaDecodeParams leg_dp{};
            flash_qla_decode_params_init(&leg_dp);
            leg_dp.q_ptr = d_q.ptr(); leg_dp.k_ptr = d_k.ptr(); leg_dp.v_ptr = d_v.ptr();
            leg_dp.raw_g_ptr = static_cast<const float*>(d_g.ptr());
            leg_dp.beta_ptr = static_cast<const float*>(d_b.ptr());
            leg_dp.state_ptr = static_cast<const float*>(d_h0_z.ptr());
            leg_dp.o_ptr = d_dec_o.ptr();
            leg_dp.new_state_ptr = static_cast<float*>(d_dec_nst.ptr());
            leg_dp.batch_size = batch; leg_dp.num_query_heads = hq; leg_dp.num_value_heads = hv;
            leg_dp.state_v_first = vk; leg_dp.scale = 0.0F;
            check(flash_qla_decode(&leg_dp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "legacy decode scale=0");
            check_hip(hipDeviceSynchronize(), "legacy decode scale=0 sync");
            auto zdeco = d_dec_o.readback_and_verify_guards("leg_deco");
            for (size_t i = 0; i < zdeco.size(); i += 2) {
                std::uint16_t u = 0;
                std::memcpy(&u, zdeco.data() + i, 2);
                check((u & 0x7FFFu) == 0u, "legacy decode scale=0 must emit exact zero O");
            }
            (void)d_dec_nst.readback_and_verify_guards("leg_decnst");
        }
        std::printf("[PASS] %-28s o=%.4f dq=%.4f dk=%.4f dv=%.4f db=%.4f dg=%.4f (Ex scale=0 default + legacy scale=0 literal)\n",
                    "parity_null_ag_dh0_scale0", eo, eq, ek, ev, eb, eg);
    }

    // 2. enable_fwd_cp_cache (cp_h0_ptr) end-to-end across flash_qla_fwd_ex -> flash_qla_bwd_ex (non-divisible k=3, GQA=3, vk=0)
    if (subcase < 0 || subcase == 1) {
        std::mt19937 rng(902u);
        std::uniform_real_distribution<float> qkdist(-0.08F, 0.08F);
        std::uniform_real_distribution<float> vdist(-0.2F, 0.2F);
        std::uniform_real_distribution<float> hdist(-0.05F, 0.05F);
        std::uniform_real_distribution<float> gdist(-0.08F, -0.005F);
        std::uniform_real_distribution<float> bdist(0.15F, 0.45F);
        const int tokens = 800, hq = 1, hv = 3, vk = 0, chunks = tokens / 32;  // 25 chunks / 3 segs = {9, 8, 8}!
        const double eff_scale = 0.08838834764831845;
        std::vector<std::int64_t> cu{0, tokens}, co{0, chunks};
        std::vector<std::uint16_t> h_q(size_t(tokens) * hq * 128), h_k(size_t(tokens) * hq * 128);
        std::vector<std::uint16_t> h_v(size_t(tokens) * hv * 128), h_do(size_t(tokens) * hv * 128);
        std::vector<float> h_g(size_t(tokens) * hv), h_b(size_t(tokens) * hv);
        std::vector<float> h_h0(size_t(hv) * 16384), h_dht(size_t(hv) * 16384);
        for (size_t base = 0; base < h_q.size(); base += 128) {
            float tq[128], tk[128];
            double sq = 0.0, sk = 0.0;
            for (int d = 0; d < 128; ++d) {
                tq[d] = qkdist(rng); tk[d] = qkdist(rng);
                sq += double(tq[d]) * double(tq[d]); sk += double(tk[d]) * double(tk[d]);
            }
            for (int d = 0; d < 128; ++d) {
                h_q[base + d] = f32_to_bf16_rne(tq[d] * float(0.7 / std::sqrt(sq)));
                h_k[base + d] = f32_to_bf16_rne(tk[d] * float(0.7 / std::sqrt(sk)));
            }
        }
        for (auto& x : h_v) x = f32_to_bf16_rne(vdist(rng));
        for (auto& x : h_do) x = f32_to_bf16_rne(vdist(rng));
        for (auto& x : h_g) x = gdist(rng);
        for (auto& x : h_b) x = bdist(rng);
        for (auto& x : h_h0) x = hdist(rng);
        for (auto& x : h_dht) x = hdist(rng);

        const gdn_token::Shape shape{hq, hv, 1, vk, tokens, chunks, eff_scale};
        std::vector<double> ref_a, ref_g, ref_o, ref_h, ref_ht;
        gdn_token::cpu_forward_all(shape, h_q.data(), h_k.data(), h_v.data(), h_b.data(), h_g.data(),
                                   h_h0.data(), cu.data(), co.data(), ref_a, ref_g, ref_o, ref_h, ref_ht);
        std::vector<double> ref_dq, ref_dk, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh;
        gdn_token::cpu_backward_all(shape, h_q.data(), h_k.data(), h_v.data(), h_do.data(), h_b.data(), h_g.data(),
                                    h_h0.data(), h_dht.data(), cu.data(), co.data(),
                                    ref_dq, ref_dk, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh);

        GuardedDevBuf d_q, d_k, d_v, d_do, d_g, d_b, d_h0, d_dht, d_fa, d_fg, d_fo, d_fht, d_cph0, d_fws;
        d_q.allocate(h_q.size() * 2, h_q.data()); d_k.allocate(h_k.size() * 2, h_k.data());
        d_v.allocate(h_v.size() * 2, h_v.data()); d_do.allocate(h_do.size() * 2, h_do.data());
        d_g.allocate(h_g.size() * 4, h_g.data()); d_b.allocate(h_b.size() * 4, h_b.data());
        d_h0.allocate(h_h0.size() * 4, h_h0.data()); d_dht.allocate(h_dht.size() * 4, h_dht.data());
        d_fa.allocate(ref_a.size() * 2); d_fg.allocate(ref_g.size() * 4);
        d_fo.allocate(ref_o.size() * 2); d_fht.allocate(ref_ht.size() * 4);

        FlashQlaFwdExParams fex{};
        flash_qla_fwd_ex_params_init(&fex);
        fex.base.q_ptr = d_q.ptr(); fex.base.k_ptr = d_k.ptr(); fex.base.v_ptr = d_v.ptr();
        fex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
        fex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
        fex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
        fex.base.a_ptr = d_fa.ptr(); fex.base.g_ptr = static_cast<float*>(d_fg.ptr());
        fex.base.o_ptr = d_fo.ptr(); fex.base.h_ptr = nullptr; fex.base.ht_ptr = static_cast<float*>(d_fht.ptr());
        fex.base.batch_size = 1; fex.base.num_tokens = tokens; fex.base.num_sequences = 1;
        fex.base.num_query_heads = hq; fex.base.num_value_heads = hv; fex.base.total_chunks = chunks;
        fex.base.is_varlen = 0; fex.base.state_v_first = vk;
        fex.base.persistent_blocks = 9; fex.base.scale = 0.0F; fex.base.auto_cp = 1; fex.base.num_xcds = 0;

        const size_t cp_bytes = query_cp_cache_bytes(fex.base);
        check(cp_bytes > 0, "cp_cache_bytes active on 800 tok cap=9");
        d_cph0.allocate(cp_bytes);
        fex.cp_h0_ptr = static_cast<float*>(d_cph0.ptr());
        fex.cp_h0_bytes = cp_bytes;
        const size_t fws_bytes = flash_qla_fwd_ex_workspace_bytes(&fex);
        if (fws_bytes > 0) {
            d_fws.allocate(fws_bytes);
            check(flash_qla_fwd_ex_bind_workspace(&fex, d_fws.ptr(), fws_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind fex ws");
        }
        check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "fwd_ex cp_cache");
        check_hip(hipDeviceSynchronize(), "fwd_ex cp_cache sync");
        auto fa0 = d_fa.readback_and_verify_guards("fex_a");
        auto fg0 = d_fg.readback_and_verify_guards("fex_g");
        auto fo0 = d_fo.readback_and_verify_guards("fex_o");
        auto fht0 = d_fht.readback_and_verify_guards("fex_ht");
        auto cph0_0 = d_cph0.readback_and_verify_guards("fex_cph0");
        if (repeats >= 2) {
            d_fa.poison_payload(); d_fg.poison_payload(); d_fo.poison_payload();
            d_fht.poison_payload(); d_cph0.poison_payload();
            if (fws_bytes > 0) d_fws.poison_payload();
            check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "fwd_ex cp_cache r1");
            check_hip(hipDeviceSynchronize(), "fwd_ex cp_cache sync r1");
            check(fa0 == d_fa.readback_and_verify_guards("fex_a1"), "fex repeat2 a");
            check(fg0 == d_fg.readback_and_verify_guards("fex_g1"), "fex repeat2 g");
            check(fo0 == d_fo.readback_and_verify_guards("fex_o1"), "fex repeat2 o");
            check(fht0 == d_fht.readback_and_verify_guards("fex_ht1"), "fex repeat2 ht");
            check(cph0_0 == d_cph0.readback_and_verify_guards("fex_cph0_1"), "fex repeat2 cph0");
        }
        const double eo = rel_l2_bf16(fo0, ref_o);
        const double eht_f = rel_l2_fp32(fht0, ref_ht);
        check(eht_f <= 0.02, "fex cp_cache ht rel_l2 <= 0.02");

        GuardedDevBuf d_dq, d_dk, d_dv, d_dg, d_db, d_dh0, d_bws;
        d_dq.allocate(ref_dq.size() * 2); d_dk.allocate(ref_dk.size() * 2); d_dv.allocate(ref_dv.size() * 2);
        d_dg.allocate(ref_dg.size() * 4); d_db.allocate(ref_db.size() * 4); d_dh0.allocate(ref_dh0.size() * 4);
        FlashQlaBwdExParams bex{};
        flash_qla_bwd_ex_params_init(&bex);
        bex.base.q_ptr = d_q.ptr(); bex.base.k_ptr = d_k.ptr(); bex.base.v_ptr = d_v.ptr();
        bex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
        bex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
        bex.base.dout_ptr = d_do.ptr();
        bex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
        bex.base.dht_ptr = static_cast<const float*>(d_dht.ptr());
        bex.base.dq_ptr = d_dq.ptr(); bex.base.dk_ptr = d_dk.ptr(); bex.base.dv_ptr = d_dv.ptr();
        bex.base.dg_ptr = static_cast<float*>(d_dg.ptr());
        bex.base.dbeta_ptr = static_cast<float*>(d_db.ptr());
        bex.base.dh0_ptr = static_cast<float*>(d_dh0.ptr());
        bex.base.batch_size = 1; bex.base.num_tokens = tokens; bex.base.num_sequences = 1;
        bex.base.num_query_heads = hq; bex.base.num_value_heads = hv; bex.base.total_chunks = chunks;
        bex.base.is_varlen = 0; bex.base.state_v_first = vk;
        bex.base.has_initial_state = 1; bex.base.has_dht = 1;
        bex.base.persistent_blocks = 9; bex.base.scale = 0.0F; bex.base.auto_cp = 1; bex.base.num_xcds = 0;
        bex.ckpt.saved_h_ptr = nullptr;
        bex.ckpt.saved_a_ptr = d_fa.ptr();
        bex.ckpt.saved_g_ptr = static_cast<const float*>(d_fg.ptr());
        bex.cp_h0_ptr = static_cast<const float*>(d_cph0.ptr());
        bex.cp_h0_bytes = cp_bytes;

        const size_t bws_bytes = flash_qla_bwd_ex_workspace_bytes(&bex);
        d_bws.allocate(bws_bytes);
        check(flash_qla_bwd_ex_bind_workspace(&bex, d_bws.ptr(), bws_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind bex cp_cache");
        check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "bwd_ex cp_cache r0");
        check_hip(hipDeviceSynchronize(), "bwd_ex cp_cache sync");
        auto dq0 = d_dq.readback_and_verify_guards("bex_dq");
        auto dk0 = d_dk.readback_and_verify_guards("bex_dk");
        auto dv0 = d_dv.readback_and_verify_guards("bex_dv");
        auto db0 = d_db.readback_and_verify_guards("bex_db");
        auto dg0 = d_dg.readback_and_verify_guards("bex_dg");
        auto dh0 = d_dh0.readback_and_verify_guards("bex_dh0");
        (void)d_bws.readback_and_verify_guards("bex_ws");
        if (repeats >= 2) {
            d_dq.poison_payload(); d_dk.poison_payload(); d_dv.poison_payload();
            d_db.poison_payload(); d_dg.poison_payload(); d_dh0.poison_payload(); d_bws.poison_payload();
            check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "bwd_ex cp_cache r1");
            check_hip(hipDeviceSynchronize(), "bwd_ex cp_cache sync r1");
            check(dq0 == d_dq.readback_and_verify_guards("bex_dq1"), "bex repeat2 dq");
            check(dk0 == d_dk.readback_and_verify_guards("bex_dk1"), "bex repeat2 dk");
            check(dv0 == d_dv.readback_and_verify_guards("bex_dv1"), "bex repeat2 dv");
            check(db0 == d_db.readback_and_verify_guards("bex_db1"), "bex repeat2 db");
            check(dg0 == d_dg.readback_and_verify_guards("bex_dg1"), "bex repeat2 dg");
            check(dh0 == d_dh0.readback_and_verify_guards("bex_dh01"), "bex repeat2 dh0");
        }
        const double eq = rel_l2_bf16(dq0, ref_dq);
        const double ek = rel_l2_bf16(dk0, ref_dk);
        const double ev = rel_l2_bf16(dv0, ref_dv);
        const double eb = rel_l2_fp32(db0, ref_db);
        const double eg = rel_l2_fp32(dg0, ref_dg);
        const double eh = rel_l2_fp32(dh0, ref_dh0);
        check(eo <= 0.02 && eq <= 0.02 && ek <= 0.02 && ev <= 0.02 && eb <= 0.02 && eg <= 0.02 && eh <= 0.02,
              "cp_h0_ptr fwd_ex -> bwd_ex rel_l2 <= 0.02");
        std::printf("[PASS] %-28s o=%.4f dq=%.4f dk=%.4f dv=%.4f db=%.4f dg=%.4f dh0=%.4f\n",
                    "parity_fwd_cp_cache_t800", eo, eq, ek, ev, eb, eg, eh);
    }

    // 3. use_qk_l2norm=1 end-to-end FWD+BWD VJP (both 16B-aligned in-place dq/dk AND +8B misaligned out-of-place dq/dk)
    for (int misalign_dqk = 0; misalign_dqk < 2; ++misalign_dqk) {
        if (subcase >= 0 && subcase != (2 + misalign_dqk)) continue;
        std::mt19937 rng(903u + static_cast<unsigned>(misalign_dqk));
        std::uniform_real_distribution<float> qkdist(-0.35F, 0.35F);
        std::uniform_real_distribution<float> norm_gain(0.4F, 2.3F);
        std::uniform_real_distribution<float> vdist(-0.2F, 0.2F);
        std::uniform_real_distribution<float> hdist(-0.05F, 0.05F);
        std::uniform_real_distribution<float> gdist(-0.08F, -0.005F);
        std::uniform_real_distribution<float> bdist(0.15F, 0.45F);
        const int batch = 2, tokens = 64, hq = 2, hv = 6, vk = 0, chunks = batch * (tokens / 32);
        const int tot_tok = batch * tokens;
        const float eps = 1.0e-6F;
        const double eff_scale = 0.08838834764831845;
        std::vector<std::int64_t> cu{0, 64, 128}, co{0, 2, 4};

        std::vector<std::uint16_t> h_q(size_t(tot_tok) * hq * 128), h_k(size_t(tot_tok) * hq * 128);
        std::vector<std::uint16_t> h_v(size_t(tot_tok) * hv * 128), h_do(size_t(tot_tok) * hv * 128);
        std::vector<float> h_g(size_t(tot_tok) * hv), h_b(size_t(tot_tok) * hv);
        std::vector<float> h_h0(size_t(batch) * hv * 16384), h_dht(size_t(batch) * hv * 16384);
        for (size_t base = 0; base < h_q.size(); base += 128) {
            const float gq = norm_gain(rng), gk = norm_gain(rng);
            for (int d = 0; d < 128; ++d) {
                h_q[base + d] = f32_to_bf16_rne(qkdist(rng) * gq);
                h_k[base + d] = f32_to_bf16_rne(qkdist(rng) * gk);
            }
        }
        for (auto& x : h_v) x = f32_to_bf16_rne(vdist(rng));
        for (auto& x : h_do) x = f32_to_bf16_rne(vdist(rng));
        for (auto& x : h_g) x = gdist(rng);
        for (auto& x : h_b) x = bdist(rng);
        for (auto& x : h_h0) x = hdist(rng);
        for (auto& x : h_dht) x = hdist(rng);

        std::vector<std::uint16_t> h_qn, h_kn;
        std::vector<double> q_rstd, k_rstd, q_yf64, k_yf64;
        cpu_l2norm_fwd_bf16(h_q, static_cast<double>(eps), h_qn, q_rstd, q_yf64);
        cpu_l2norm_fwd_bf16(h_k, static_cast<double>(eps), h_kn, k_rstd, k_yf64);

        const gdn_token::Shape shape{hq, hv, batch, vk, tot_tok, chunks, eff_scale};
        std::vector<double> ref_a, ref_g, ref_o, ref_h, ref_ht;
        gdn_token::cpu_forward_all(shape, h_qn.data(), h_kn.data(), h_v.data(), h_b.data(), h_g.data(),
                                   h_h0.data(), cu.data(), co.data(), ref_a, ref_g, ref_o, ref_h, ref_ht);
        std::vector<double> ref_dq_n, ref_dk_n, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh;
        gdn_token::cpu_backward_all(shape, h_qn.data(), h_kn.data(), h_v.data(), h_do.data(), h_b.data(), h_g.data(),
                                    h_h0.data(), h_dht.data(), cu.data(), co.data(),
                                    ref_dq_n, ref_dk_n, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh);
        std::vector<double> ref_dq, ref_dk;
        cpu_l2norm_bwd_f64(q_yf64, q_rstd, ref_dq_n, ref_dq);
        cpu_l2norm_bwd_f64(k_yf64, k_rstd, ref_dk_n, ref_dk);

        const std::size_t off_bytes = misalign_dqk ? 8u : 0u;
        GuardedDevBuf d_q, d_k, d_v, d_do, d_g, d_b, d_h0, d_dht, d_fa, d_fg, d_fo, d_fht, d_fws;
        d_q.allocate(h_q.size() * 2, h_q.data()); d_k.allocate(h_k.size() * 2, h_k.data());
        d_v.allocate(h_v.size() * 2, h_v.data()); d_do.allocate(h_do.size() * 2, h_do.data());
        d_g.allocate(h_g.size() * 4, h_g.data()); d_b.allocate(h_b.size() * 4, h_b.data());
        d_h0.allocate(h_h0.size() * 4, h_h0.data()); d_dht.allocate(h_dht.size() * 4, h_dht.data());
        d_fa.allocate(ref_a.size() * 2); d_fg.allocate(ref_g.size() * 4);
        d_fo.allocate(ref_o.size() * 2); d_fht.allocate(ref_ht.size() * 4);

        FlashQlaFwdExParams fex{};
        flash_qla_fwd_ex_params_init(&fex);
        fex.base.q_ptr = d_q.ptr(); fex.base.k_ptr = d_k.ptr(); fex.base.v_ptr = d_v.ptr();
        fex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
        fex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
        fex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
        fex.base.a_ptr = d_fa.ptr(); fex.base.g_ptr = static_cast<float*>(d_fg.ptr());
        fex.base.o_ptr = d_fo.ptr(); fex.base.ht_ptr = static_cast<float*>(d_fht.ptr());
        fex.base.batch_size = batch; fex.base.num_tokens = tokens; fex.base.num_sequences = batch;
        fex.base.num_query_heads = hq; fex.base.num_value_heads = hv; fex.base.total_chunks = chunks;
        fex.base.is_varlen = 0; fex.base.state_v_first = vk;
        fex.base.persistent_blocks = 6; fex.base.scale = 0.0F; fex.base.auto_cp = 0;
        fex.use_qk_l2norm = 1; fex.l2norm_eps = eps;
        const size_t fws_bytes = flash_qla_fwd_ex_workspace_bytes(&fex);
        d_fws.allocate(fws_bytes);
        check(flash_qla_fwd_ex_bind_workspace(&fex, d_fws.ptr(), fws_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind fex l2");
        check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "fwd_ex l2");
        check_hip(hipDeviceSynchronize(), "fwd_ex l2 sync");
        auto l2_fa0 = d_fa.readback_and_verify_guards("fex_l2_a");
        auto l2_fg0 = d_fg.readback_and_verify_guards("fex_l2_g");
        auto l2_fo0 = d_fo.readback_and_verify_guards("fex_l2_o");
        auto l2_fht0 = d_fht.readback_and_verify_guards("fex_l2_ht");
        if (repeats >= 2) {
            d_fa.poison_payload(); d_fg.poison_payload(); d_fo.poison_payload();
            d_fht.poison_payload(); d_fws.poison_payload();
            check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "fwd_ex l2 r1");
            check_hip(hipDeviceSynchronize(), "fwd_ex l2 sync r1");
            check(l2_fa0 == d_fa.readback_and_verify_guards("fex_l2_a1"), "fex l2 repeat2 a");
            check(l2_fg0 == d_fg.readback_and_verify_guards("fex_l2_g1"), "fex l2 repeat2 g");
            check(l2_fo0 == d_fo.readback_and_verify_guards("fex_l2_o1"), "fex l2 repeat2 o");
            check(l2_fht0 == d_fht.readback_and_verify_guards("fex_l2_ht1"), "fex l2 repeat2 ht");
        }
        const double eo = rel_l2_bf16(l2_fo0, ref_o);
        check(rel_l2_fp32(l2_fht0, ref_ht) <= 0.02, "fex l2 ht rel_l2 <= 0.02");

        GuardedDevBuf d_dq_raw, d_dk_raw, d_dv, d_dg, d_db, d_dh0, d_bws;
        d_dq_raw.allocate(ref_dq.size() * 2 + off_bytes);
        d_dk_raw.allocate(ref_dk.size() * 2 + off_bytes);
        d_dv.allocate(ref_dv.size() * 2); d_dg.allocate(ref_dg.size() * 4);
        d_db.allocate(ref_db.size() * 4); d_dh0.allocate(ref_dh0.size() * 4);

        FlashQlaBwdExParams bex{};
        flash_qla_bwd_ex_params_init(&bex);
        bex.base.q_ptr = d_q.ptr(); bex.base.k_ptr = d_k.ptr(); bex.base.v_ptr = d_v.ptr();
        bex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
        bex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
        bex.base.dout_ptr = d_do.ptr();
        bex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
        bex.base.dht_ptr = static_cast<const float*>(d_dht.ptr());
        bex.base.dq_ptr = static_cast<unsigned char*>(d_dq_raw.ptr()) + off_bytes;
        bex.base.dk_ptr = static_cast<unsigned char*>(d_dk_raw.ptr()) + off_bytes;
        bex.base.dv_ptr = d_dv.ptr();
        bex.base.dg_ptr = static_cast<float*>(d_dg.ptr());
        bex.base.dbeta_ptr = static_cast<float*>(d_db.ptr());
        bex.base.dh0_ptr = static_cast<float*>(d_dh0.ptr());
        bex.base.batch_size = batch; bex.base.num_tokens = tokens; bex.base.num_sequences = batch;
        bex.base.num_query_heads = hq; bex.base.num_value_heads = hv; bex.base.total_chunks = chunks;
        bex.base.is_varlen = 0; bex.base.state_v_first = vk;
        bex.base.has_initial_state = 1; bex.base.has_dht = 1;
        bex.base.persistent_blocks = 6; bex.base.scale = 0.0F; bex.base.auto_cp = 0;
        bex.ckpt.saved_h_ptr = nullptr;
        bex.ckpt.saved_a_ptr = d_fa.ptr();
        bex.ckpt.saved_g_ptr = static_cast<const float*>(d_fg.ptr());
        bex.use_qk_l2norm = 1; bex.l2norm_eps = eps;

        const size_t bws_bytes = flash_qla_bwd_ex_workspace_bytes(&bex);
        d_bws.allocate(bws_bytes);
        check(flash_qla_bwd_ex_bind_workspace(&bex, d_bws.ptr(), bws_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind bex l2");
        check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "bwd_ex l2");
        check_hip(hipDeviceSynchronize(), "bwd_ex l2 sync");
        auto dq_all = d_dq_raw.readback_and_verify_guards("bex_l2_dq");
        auto dk_all = d_dk_raw.readback_and_verify_guards("bex_l2_dk");
        std::vector<unsigned char> dq0(dq_all.begin() + off_bytes, dq_all.end());
        std::vector<unsigned char> dk0(dk_all.begin() + off_bytes, dk_all.end());
        auto dv0 = d_dv.readback_and_verify_guards("bex_l2_dv");
        auto db0 = d_db.readback_and_verify_guards("bex_l2_db");
        auto dg0 = d_dg.readback_and_verify_guards("bex_l2_dg");
        auto dh0 = d_dh0.readback_and_verify_guards("bex_l2_dh0");
        (void)d_bws.readback_and_verify_guards("bex_l2_ws");
        if (repeats >= 2) {
            d_dq_raw.poison_payload(); d_dk_raw.poison_payload(); d_dv.poison_payload();
            d_db.poison_payload(); d_dg.poison_payload(); d_dh0.poison_payload(); d_bws.poison_payload();
            check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "bwd_ex l2 r1");
            check_hip(hipDeviceSynchronize(), "bwd_ex l2 sync r1");
            auto dq_all1 = d_dq_raw.readback_and_verify_guards("bex_l2_dq1");
            auto dk_all1 = d_dk_raw.readback_and_verify_guards("bex_l2_dk1");
            check(std::vector<unsigned char>(dq_all1.begin() + off_bytes, dq_all1.end()) == dq0, "bex l2 repeat2 dq");
            check(std::vector<unsigned char>(dk_all1.begin() + off_bytes, dk_all1.end()) == dk0, "bex l2 repeat2 dk");
            check(dv0 == d_dv.readback_and_verify_guards("bex_l2_dv1"), "bex l2 repeat2 dv");
            check(db0 == d_db.readback_and_verify_guards("bex_l2_db1"), "bex l2 repeat2 db");
            check(dg0 == d_dg.readback_and_verify_guards("bex_l2_dg1"), "bex l2 repeat2 dg");
            check(dh0 == d_dh0.readback_and_verify_guards("bex_l2_dh01"), "bex l2 repeat2 dh0");
        }
        const double eq = rel_l2_bf16(dq0, ref_dq);
        const double ek = rel_l2_bf16(dk0, ref_dk);
        const double ev = rel_l2_bf16(dv0, ref_dv);
        const double eb = rel_l2_fp32(db0, ref_db);
        const double eg = rel_l2_fp32(dg0, ref_dg);
        const double eh = rel_l2_fp32(dh0, ref_dh0);
        check(eo <= 0.02 && eq <= 0.02 && ek <= 0.02 && ev <= 0.02 && eb <= 0.02 && eg <= 0.02 && eh <= 0.02,
              "use_qk_l2norm fwd_ex+bwd_ex rel_l2 <= 0.02");
        std::printf("[PASS] %-28s o=%.4f dq=%.4f dk=%.4f dv=%.4f db=%.4f dg=%.4f dh0=%.4f\n",
                    misalign_dqk ? "parity_qk_l2norm_oop_dqk" : "parity_qk_l2norm_inplace",
                    eo, eq, ek, ev, eb, eg, eh);
    }
}

void run_adversarial_regression_cases(int repeats, int subcase = -1) {
    // 1. Bug 1 regression: GQA=8 (Hq=2, Hv=16) & GQA=6 (Hq=2, Hv=12) Fast32 FWD + general persistent BWD
    if (subcase < 0 || subcase == 0)
        run_case("reg_gqa8_fast32_vk0", {128}, 2, 16, 0, 6, 0, 0, 9101u, repeats, false, false, true);
    if (subcase < 0 || subcase == 1)
        run_case("reg_gqa6_fast32_vk1", {128}, 2, 12, 1, 6, 0, 0, 9102u, repeats, false, false, true);

    // Helper for padded varlen cases where num_tokens > cu.back() (including NaN in padded region)
    auto run_padded_varlen_one = [&](const char* label, const std::vector<int>& lengths,
                                     int alloc_tokens, int hq, int hv, int vk,
                                     int pblocks, int auto_cp, bool use_l2, bool detach_h0,
                                     std::uint32_t seed, bool emit_h_ckpt = false,
                                     bool use_zcopy_ckpt_bwd = false) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> qkdist(-0.08F, 0.08F);
        std::uniform_real_distribution<float> vdist(-0.2F, 0.2F);
        std::uniform_real_distribution<float> hdist(-0.05F, 0.05F);
        std::uniform_real_distribution<float> gdist(-0.08F, -0.005F);
        std::uniform_real_distribution<float> bdist(0.15F, 0.45F);
        std::vector<std::int64_t> cu{0}, co{0};
        for (int n : lengths) {
            cu.push_back(cu.back() + n);
            co.push_back(co.back() + (n + 31) / 32);
        }
        const int seq = static_cast<int>(lengths.size());
        const int valid_tok = static_cast<int>(cu.back());
        const int chunks = static_cast<int>(co.back());
        const float eps = 1.0e-6F;
        const double eff_scale = 0.08838834764831845;
        const std::uint16_t bf16_nan = 0x7FC1u;
        const float f32_nan = std::numeric_limits<float>::quiet_NaN();

        std::vector<std::uint16_t> h_q(size_t(alloc_tokens) * hq * 128, bf16_nan);
        std::vector<std::uint16_t> h_k(size_t(alloc_tokens) * hq * 128, bf16_nan);
        std::vector<std::uint16_t> h_v(size_t(alloc_tokens) * hv * 128, bf16_nan);
        std::vector<std::uint16_t> h_do(size_t(alloc_tokens) * hv * 128, bf16_nan);
        std::vector<float> h_g(size_t(alloc_tokens) * hv, f32_nan);
        std::vector<float> h_b(size_t(alloc_tokens) * hv, f32_nan);
        std::vector<float> h_h0(size_t(seq) * hv * 16384), h_dht(size_t(seq) * hv * 16384);

        for (size_t i = 0; i < size_t(valid_tok) * hq * 128; ++i) {
            h_q[i] = f32_to_bf16_rne(qkdist(rng));
            h_k[i] = f32_to_bf16_rne(qkdist(rng));
        }
        for (size_t i = 0; i < size_t(valid_tok) * hv * 128; ++i) {
            h_v[i] = f32_to_bf16_rne(vdist(rng));
            h_do[i] = f32_to_bf16_rne(vdist(rng));
        }
        for (size_t i = 0; i < size_t(valid_tok) * hv; ++i) {
            h_g[i] = gdist(rng);
            h_b[i] = bdist(rng);
        }
        for (auto& x : h_h0) x = hdist(rng);
        for (auto& x : h_dht) x = hdist(rng);

        std::vector<std::uint16_t> q_valid(h_q.begin(), h_q.begin() + size_t(valid_tok) * hq * 128);
        std::vector<std::uint16_t> k_valid(h_k.begin(), h_k.begin() + size_t(valid_tok) * hq * 128);
        std::vector<std::uint16_t> q_in = q_valid, k_in = k_valid;
        std::vector<double> q_rstd, k_rstd, q_yf64, k_yf64;
        if (use_l2) {
            cpu_l2norm_fwd_bf16(q_valid, static_cast<double>(eps), q_in, q_rstd, q_yf64);
            cpu_l2norm_fwd_bf16(k_valid, static_cast<double>(eps), k_in, k_rstd, k_yf64);
        }

        const gdn_token::Shape shape{hq, hv, seq, vk, valid_tok, chunks, eff_scale};
        std::vector<double> ref_a, ref_g, ref_o, ref_h, ref_ht;
        gdn_token::cpu_forward_all(shape, q_in.data(), k_in.data(), h_v.data(), h_b.data(), h_g.data(),
                                   h_h0.data(), cu.data(), co.data(), ref_a, ref_g, ref_o, ref_h, ref_ht);
        std::vector<double> ref_dq_n, ref_dk_n, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh;
        gdn_token::cpu_backward_all(shape, q_in.data(), k_in.data(), h_v.data(), h_do.data(), h_b.data(), h_g.data(),
                                    h_h0.data(), h_dht.data(), cu.data(), co.data(),
                                    ref_dq_n, ref_dk_n, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh);
        std::vector<double> ref_dq = ref_dq_n, ref_dk = ref_dk_n;
        if (use_l2) {
            cpu_l2norm_bwd_f64(q_yf64, q_rstd, ref_dq_n, ref_dq);
            cpu_l2norm_bwd_f64(k_yf64, k_rstd, ref_dk_n, ref_dk);
        }

        std::vector<std::uint16_t> init_o(size_t(alloc_tokens) * hv * 128, bf16_nan);
        std::vector<std::uint16_t> init_a(size_t(alloc_tokens) * hv * 32, bf16_nan);
        std::vector<float> init_fg(size_t(alloc_tokens) * hv, f32_nan);
        std::vector<std::uint16_t> init_h(size_t(chunks) * hv * 16384, bf16_nan);
        std::vector<float> init_ht(ref_ht.size(), f32_nan);
        std::vector<std::uint16_t> init_dq(size_t(alloc_tokens) * hq * 128, bf16_nan);
        std::vector<std::uint16_t> init_dv(size_t(alloc_tokens) * hv * 128, bf16_nan);
        std::vector<float> init_dg(size_t(alloc_tokens) * hv, f32_nan);

        const bool save_ag = use_zcopy_ckpt_bwd;
        const bool save_h = emit_h_ckpt || use_zcopy_ckpt_bwd;

        GuardedDevBuf d_q, d_k, d_v, d_do, d_g, d_b, d_h0, d_dht, d_cu, d_fa, d_fg, d_fh, d_fo, d_fht, d_fws;
        d_q.allocate(h_q.size() * 2, h_q.data()); d_k.allocate(h_k.size() * 2, h_k.data());
        d_v.allocate(h_v.size() * 2, h_v.data()); d_do.allocate(h_do.size() * 2, h_do.data());
        d_g.allocate(h_g.size() * 4, h_g.data()); d_b.allocate(h_b.size() * 4, h_b.data());
        d_h0.allocate(h_h0.size() * 4, h_h0.data()); d_dht.allocate(h_dht.size() * 4, h_dht.data());
        d_cu.allocate(cu.size() * 8, cu.data());
        if (save_ag) {
            d_fa.allocate(init_a.size() * 2, init_a.data());
            d_fg.allocate(init_fg.size() * 4, init_fg.data());
        }
        if (save_h) d_fh.allocate(init_h.size() * 2, init_h.data());
        d_fo.allocate(init_o.size() * 2, init_o.data());
        d_fht.allocate(init_ht.size() * 4, init_ht.data());

        FlashQlaFwdExParams fex{};
        flash_qla_fwd_ex_params_init(&fex);
        fex.base.q_ptr = d_q.ptr(); fex.base.k_ptr = d_k.ptr(); fex.base.v_ptr = d_v.ptr();
        fex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
        fex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
        fex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
        fex.base.cu_seqlens_ptr = static_cast<const std::int64_t*>(d_cu.ptr());
        fex.base.chunk_offsets_ptr = nullptr;
        fex.base.a_ptr = save_ag ? d_fa.ptr() : nullptr;
        fex.base.g_ptr = save_ag ? static_cast<float*>(d_fg.ptr()) : nullptr;
        fex.base.h_ptr = save_h ? d_fh.ptr() : nullptr;
        fex.base.o_ptr = d_fo.ptr(); fex.base.ht_ptr = static_cast<float*>(d_fht.ptr());
        fex.base.batch_size = 1; fex.base.num_tokens = alloc_tokens; fex.base.num_sequences = seq;
        fex.base.num_query_heads = hq; fex.base.num_value_heads = hv; fex.base.total_chunks = chunks;
        fex.base.is_varlen = 1; fex.base.state_v_first = vk;
        fex.base.persistent_blocks = pblocks; fex.base.scale = 0.0F; fex.base.auto_cp = auto_cp;
        fex.use_qk_l2norm = use_l2 ? 1 : 0; fex.l2norm_eps = eps;
        const size_t fws = flash_qla_fwd_ex_workspace_bytes(&fex);
        if (fws > 0) {
            d_fws.allocate(fws);
            check(flash_qla_fwd_ex_bind_workspace(&fex, d_fws.ptr(), fws) == FLASH_QLA_STATUS_SUCCESS, "bind reg fex");
        }
        check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run reg fex");
        check_hip(hipDeviceSynchronize(), "sync reg fex");
        auto raw_fo = d_fo.readback_and_verify_guards("reg_fo");
        auto raw_fht = d_fht.readback_and_verify_guards("reg_fht");
        std::vector<unsigned char> raw_fh, raw_fa, raw_fg;
        if (save_h) raw_fh = d_fh.readback_and_verify_guards("reg_fh");
        if (save_ag) {
            raw_fa = d_fa.readback_and_verify_guards("reg_fa");
            raw_fg = d_fg.readback_and_verify_guards("reg_fg");
        }
        if (repeats >= 2) {
            d_fo.poison_payload(); d_fht.poison_payload();
            if (save_h) d_fh.poison_payload();
            if (save_ag) { d_fa.poison_payload(); d_fg.poison_payload(); }
            if (fws > 0) d_fws.poison_payload();
            check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run reg fex r1");
            check_hip(hipDeviceSynchronize(), "sync reg fex r1");
            check(raw_fo == d_fo.readback_and_verify_guards("reg_fo_r1"), "reg fwd repeat2 o");
            check(raw_fht == d_fht.readback_and_verify_guards("reg_fht_r1"), "reg fwd repeat2 ht");
            if (save_h) {
                check(raw_fh == d_fh.readback_and_verify_guards("reg_fh_r1"), "reg fwd repeat2 h");
            }
            if (save_ag) {
                check(raw_fa == d_fa.readback_and_verify_guards("reg_fa_r1"), "reg fwd repeat2 a");
                check(raw_fg == d_fg.readback_and_verify_guards("reg_fg_r1"), "reg fwd repeat2 g");
            }
        }

        GuardedDevBuf d_dq, d_dk, d_dv, d_dg, d_db, d_dh0, d_bws;
        d_dq.allocate(init_dq.size() * 2, init_dq.data());
        d_dk.allocate(init_dq.size() * 2, init_dq.data());
        d_dv.allocate(init_dv.size() * 2, init_dv.data());
        d_dg.allocate(init_dg.size() * 4, init_dg.data());
        d_db.allocate(init_dg.size() * 4, init_dg.data());
        if (!detach_h0) d_dh0.allocate(ref_dh0.size() * 4);

        FlashQlaBwdExParams bex{};
        flash_qla_bwd_ex_params_init(&bex);
        bex.base.q_ptr = d_q.ptr(); bex.base.k_ptr = d_k.ptr(); bex.base.v_ptr = d_v.ptr();
        bex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
        bex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
        bex.base.dout_ptr = d_do.ptr();
        bex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
        bex.base.dht_ptr = static_cast<const float*>(d_dht.ptr());
        bex.base.cu_seqlens_ptr = static_cast<const std::int64_t*>(d_cu.ptr());
        bex.base.chunk_offsets_ptr = nullptr;
        bex.base.dq_ptr = d_dq.ptr(); bex.base.dk_ptr = d_dk.ptr(); bex.base.dv_ptr = d_dv.ptr();
        bex.base.dg_ptr = static_cast<float*>(d_dg.ptr());
        bex.base.dbeta_ptr = static_cast<float*>(d_db.ptr());
        bex.base.dh0_ptr = detach_h0 ? nullptr : static_cast<float*>(d_dh0.ptr());
        bex.base.batch_size = 1; bex.base.num_tokens = alloc_tokens; bex.base.num_sequences = seq;
        bex.base.num_query_heads = hq; bex.base.num_value_heads = hv; bex.base.total_chunks = chunks;
        bex.base.is_varlen = 1; bex.base.state_v_first = vk;
        bex.base.has_initial_state = 1; bex.base.has_dht = 1;
        bex.base.persistent_blocks = pblocks; bex.base.scale = 0.0F; bex.base.auto_cp = auto_cp;
        if (use_zcopy_ckpt_bwd) {
            bex.ckpt.saved_h_ptr = d_fh.ptr();
            bex.ckpt.saved_a_ptr = d_fa.ptr();
            bex.ckpt.saved_g_ptr = static_cast<const float*>(d_fg.ptr());
        }
        bex.use_qk_l2norm = use_l2 ? 1 : 0; bex.l2norm_eps = eps;
        const size_t bws = flash_qla_bwd_ex_workspace_bytes(&bex);
        d_bws.allocate(bws);
        check(flash_qla_bwd_ex_bind_workspace(&bex, d_bws.ptr(), bws) == FLASH_QLA_STATUS_SUCCESS, "bind reg bex");
        check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run reg bex");
        check_hip(hipDeviceSynchronize(), "sync reg bex");
        auto raw_dq = d_dq.readback_and_verify_guards("reg_dq");
        auto raw_dk = d_dk.readback_and_verify_guards("reg_dk");
        auto raw_dv = d_dv.readback_and_verify_guards("reg_dv");
        auto raw_dg = d_dg.readback_and_verify_guards("reg_dg");
        auto raw_db = d_db.readback_and_verify_guards("reg_db");
        std::vector<unsigned char> raw_dh0;
        if (!detach_h0) raw_dh0 = d_dh0.readback_and_verify_guards("reg_dh0");
        if (repeats >= 2) {
            d_dq.poison_payload(); d_dk.poison_payload(); d_dv.poison_payload();
            d_dg.poison_payload(); d_db.poison_payload();
            if (!detach_h0) d_dh0.poison_payload();
            d_bws.poison_payload();
            check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run reg bex r1");
            check_hip(hipDeviceSynchronize(), "sync reg bex r1");
            check(raw_dq == d_dq.readback_and_verify_guards("reg_dq_r1"), "reg bwd repeat2 dq");
            check(raw_dk == d_dk.readback_and_verify_guards("reg_dk_r1"), "reg bwd repeat2 dk");
            check(raw_dv == d_dv.readback_and_verify_guards("reg_dv_r1"), "reg bwd repeat2 dv");
            check(raw_dg == d_dg.readback_and_verify_guards("reg_dg_r1"), "reg bwd repeat2 dg");
            check(raw_db == d_db.readback_and_verify_guards("reg_db_r1"), "reg bwd repeat2 db");
            if (!detach_h0) {
                check(raw_dh0 == d_dh0.readback_and_verify_guards("reg_dh0_r1"), "reg bwd repeat2 dh0");
            }
        }

        auto check_no_pad_nan_bf16 = [&](const std::vector<unsigned char>& raw, size_t valid_elems, const char* nm) {
            for (size_t i = valid_elems; i < raw.size() / 2; ++i) {
                std::uint16_t u = 0;
                std::memcpy(&u, raw.data() + 2 * i, 2);
                check(u == 0u, (std::string(label) + ": padded bf16 non-zero/NaN in " + nm).c_str());
            }
        };
        auto check_no_pad_nan_f32 = [&](const std::vector<unsigned char>& raw, size_t valid_elems, const char* nm) {
            for (size_t i = valid_elems; i < raw.size() / 4; ++i) {
                float f = 0.0F;
                std::memcpy(&f, raw.data() + 4 * i, 4);
                check(std::isfinite(f) && f == 0.0F, (std::string(label) + ": padded f32 non-zero/NaN in " + nm).c_str());
            }
        };
        check_no_pad_nan_bf16(raw_fo, ref_o.size(), "o");
        check_no_pad_nan_bf16(raw_dq, ref_dq.size(), "dq");
        check_no_pad_nan_bf16(raw_dk, ref_dk.size(), "dk");
        check_no_pad_nan_bf16(raw_dv, ref_dv.size(), "dv");
        check_no_pad_nan_f32(raw_dg, ref_dg.size(), "dg");
        check_no_pad_nan_f32(raw_db, ref_db.size(), "dbeta");
        double efa = 0.0, efg = 0.0;
        if (save_ag) {
            check_no_pad_nan_bf16(raw_fa, ref_a.size(), "a");
            check_no_pad_nan_f32(raw_fg, ref_g.size(), "g");
            std::vector<unsigned char> v_fa(raw_fa.begin(), raw_fa.begin() + ref_a.size() * 2);
            std::vector<unsigned char> v_fg(raw_fg.begin(), raw_fg.begin() + ref_g.size() * 4);
            efa = rel_l2_bf16(v_fa, ref_a);
            efg = rel_l2_fp32(v_fg, ref_g);
        }

        std::vector<unsigned char> v_fo(raw_fo.begin(), raw_fo.begin() + ref_o.size() * 2);
        std::vector<unsigned char> v_dq(raw_dq.begin(), raw_dq.begin() + ref_dq.size() * 2);
        std::vector<unsigned char> v_dk(raw_dk.begin(), raw_dk.begin() + ref_dk.size() * 2);
        std::vector<unsigned char> v_dv(raw_dv.begin(), raw_dv.begin() + ref_dv.size() * 2);
        std::vector<unsigned char> v_dg(raw_dg.begin(), raw_dg.begin() + ref_dg.size() * 4);
        std::vector<unsigned char> v_db(raw_db.begin(), raw_db.begin() + ref_db.size() * 4);
        const double eo = rel_l2_bf16(v_fo, ref_o);
        const double eht = rel_l2_fp32(raw_fht, ref_ht);
        const double efh = save_h ? rel_l2_bf16(raw_fh, ref_h) : 0.0;
        const double eq = rel_l2_bf16(v_dq, ref_dq);
        const double ek = rel_l2_bf16(v_dk, ref_dk);
        const double ev = rel_l2_bf16(v_dv, ref_dv);
        const double eg = rel_l2_fp32(v_dg, ref_dg);
        const double eb = rel_l2_fp32(v_db, ref_db);
        const double eh = detach_h0 ? 0.0 : rel_l2_fp32(raw_dh0, ref_dh0);
        check(eo <= 0.02 && eht <= 0.02 && efh <= 0.02 && efa <= 0.02 && efg <= 0.02 &&
              eq <= 0.02 && ek <= 0.02 && ev <= 0.02 && eg <= 0.02 && eb <= 0.02 && eh <= 0.02,
              (std::string(label) + ": rel_l2 > 0.02").c_str());
        std::printf("[PASS] %-28s o=%.4f h=%.4f ht=%.4f dq=%.4f dk=%.4f dv=%.4f db=%.4f dg=%.4f dh0=%.4f\n",
                    label, eo, efh, eht, eq, ek, ev, eb, eg, eh);
    };

    // 2. Bug 2 regression: official flashQLA prod-mixed-pad ([0, 73, 115, 209] in T=256, chunks=8 -> 8*32==256)
    if (subcase < 0 || subcase == 2)
        run_padded_varlen_one("reg_prod_mixed_pad_t256", {73, 42, 94}, 256, 2, 8, 1, 6, 0, false, false, 9103u);
    // 3. Bug 3 regression: 1-seq padded varlen under LEVEL_PLAN (T=256, [0, 230], chunks=8) & Auto-CP (T=512, [0, 500], chunks=16)
    if (subcase < 0 || subcase == 3)
        run_padded_varlen_one("reg_1seq_pad_level_t256", {230}, 256, 2, 8, 0, 6, 1, false, false, 9104u);
    if (subcase < 0 || subcase == 4)
        run_padded_varlen_one("reg_1seq_pad_autocp_t512", {500}, 512, 1, 4, 0, 12, 1, false, true, 9105u);
    // 4. Bug 4 + Bug 6 + Bug 8 regression: unaligned multi-seq padded varlen + use_qk_l2norm + null co + detached h0 + GQA=3
    if (subcase < 0 || subcase == 5)
        run_padded_varlen_one("reg_pad_l2_detach_gqa3", {37, 51, 93}, 200, 2, 6, 0, 6, 0, true, true, 9106u);

    // 5. P1-1 edge-case regression: B=1, T=65, cu=[0,64], total_chunks=2, Hq=Hv=1, pblocks=1, auto_cp=0
    //    with poisoned O/H/ht across ALL 4 combinations (vk in {0,1} x use_qk_l2norm in {0,1}) + T=65/[0,50] & T=96/[0,64]
    if (subcase < 0 || subcase == 6) {
        run_padded_varlen_one("reg_p1_t65_c64_vk0_nol2", {64}, 65, 1, 1, 0, 1, 0, false, false, 9201u, true);
        run_padded_varlen_one("reg_p1_t65_c64_vk1_nol2", {64}, 65, 1, 1, 1, 1, 0, false, false, 9202u, true);
        run_padded_varlen_one("reg_p1_t65_c64_vk0_l2",   {64}, 65, 1, 1, 0, 1, 0, true,  false, 9203u, true);
        run_padded_varlen_one("reg_p1_t65_c64_vk1_l2",   {64}, 65, 1, 1, 1, 1, 0, true,  false, 9204u, true);
        run_padded_varlen_one("reg_p1_t65_c50_gqa3",     {50}, 65, 1, 3, 0, 2, 0, false, false, 9205u, true);
        run_padded_varlen_one("reg_p1_t96_c64_gqa2",     {64}, 96, 2, 4, 1, 2, 0, false, false, 9206u, true);
    }

    // 6. P1-2 & P1-4 real GPU pre-launch overlap rejection (no output mutation) + valid in-place ht_ptr == initial_state_ptr
    if (subcase < 0 || subcase == 7) {
        std::mt19937 rng(9301u);
        std::uniform_real_distribution<float> dist(-0.08F, 0.08F);
        std::uniform_real_distribution<float> gdist(-0.08F, -0.005F);
        std::uniform_real_distribution<float> bdist(0.15F, 0.45F);
        const int tok = 64, hq = 2, hv = 2, chunks = 2;
        std::vector<std::int64_t> cu{0, tok}, co{0, chunks};
        std::vector<std::uint16_t> h_q(size_t(tok) * hq * 128), h_k(size_t(tok) * hq * 128);
        std::vector<std::uint16_t> h_v(size_t(tok) * hv * 128), h_do(size_t(tok) * hv * 128);
        std::vector<float> h_g(size_t(tok) * hv), h_b(size_t(tok) * hv), h_h0(size_t(hv) * 16384);
        for (auto& x : h_q) x = f32_to_bf16_rne(dist(rng));
        for (auto& x : h_k) x = f32_to_bf16_rne(dist(rng));
        for (auto& x : h_v) x = f32_to_bf16_rne(dist(rng));
        for (auto& x : h_do) x = f32_to_bf16_rne(dist(rng));
        for (auto& x : h_g) x = gdist(rng);
        for (auto& x : h_b) x = bdist(rng);
        for (auto& x : h_h0) x = dist(rng);

        GuardedDevBuf d_q, d_k, d_v, d_do, d_g, d_b, d_h0, d_fo, d_dq, d_dk, d_dv, d_dg, d_db, d_fws, d_bws;
        d_q.allocate(h_q.size() * 2, h_q.data()); d_k.allocate(h_k.size() * 2, h_k.data());
        d_v.allocate(h_v.size() * 2, h_v.data()); d_do.allocate(h_do.size() * 2, h_do.data());
        d_g.allocate(h_g.size() * 4, h_g.data()); d_b.allocate(h_b.size() * 4, h_b.data());
        d_h0.allocate(h_h0.size() * 4, h_h0.data());
        d_fo.allocate(h_v.size() * 2);
        d_dq.allocate(h_q.size() * 2); d_dk.allocate(h_k.size() * 2); d_dv.allocate(h_v.size() * 2);
        d_dg.allocate(h_g.size() * 4); d_db.allocate(h_b.size() * 4);

        // P1-2: GQA=1 L2-norm BWD with dq_ptr == dv_ptr and partial dq/dk must fail BEFORE touching outputs
        FlashQlaBwdExParams bex{};
        flash_qla_bwd_ex_params_init(&bex);
        bex.base.q_ptr = d_q.ptr(); bex.base.k_ptr = d_k.ptr(); bex.base.v_ptr = d_v.ptr();
        bex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
        bex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
        bex.base.dout_ptr = d_do.ptr();
        bex.base.dq_ptr = d_dv.ptr();  // overlapping dq_ptr == dv_ptr!
        bex.base.dk_ptr = d_dk.ptr();
        bex.base.dv_ptr = d_dv.ptr();
        bex.base.dg_ptr = static_cast<float*>(d_dg.ptr());
        bex.base.dbeta_ptr = static_cast<float*>(d_db.ptr());
        bex.base.batch_size = 1; bex.base.num_tokens = tok; bex.base.num_sequences = 1;
        bex.base.num_query_heads = hq; bex.base.num_value_heads = hv; bex.base.total_chunks = chunks;
        bex.base.persistent_blocks = 2; bex.use_qk_l2norm = 1;
        const size_t bws_sz = flash_qla_bwd_ex_workspace_bytes(&bex);
        d_bws.allocate(bws_sz);
        check(flash_qla_bwd_ex_bind_workspace(&bex, d_bws.ptr(), bws_sz) == FLASH_QLA_STATUS_SUCCESS, "bind p1_2 bex");
        d_dv.poison_payload(); d_dg.poison_payload(); d_db.poison_payload();
        const auto dv_poison = d_dv.readback_and_verify_guards("dv_pre");
        const auto dg_poison = d_dg.readback_and_verify_guards("dg_pre");
        check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_INVALID_VALUE, "p1_2 dq==dv launch rejected");
        check_hip(hipDeviceSynchronize(), "p1_2 sync");
        check(d_dv.readback_and_verify_guards("dv_post") == dv_poison &&
              d_dg.readback_and_verify_guards("dg_post") == dg_poison,
              "p1_2 dq==dv left outputs completely untouched");
        bex.base.dq_ptr = d_dq.ptr();
        bex.base.dk_ptr = static_cast<unsigned char*>(d_dq.ptr()) + 256;
        d_dv.poison_payload();
        check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_INVALID_VALUE, "p1_2 partial dq/dk launch rejected");
        check_hip(hipDeviceSynchronize(), "p1_2 sync2");
        check(d_dv.readback_and_verify_guards("dv_post2") == dv_poison,
              "p1_2 partial dq/dk left outputs completely untouched");
        bex.base.dk_ptr = d_dk.ptr();
        bex.base.dq_ptr = d_dg.ptr();
        d_dg.poison_payload();
        check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_INVALID_VALUE, "p1_2 dq==dg launch rejected");
        check_hip(hipDeviceSynchronize(), "p1_2 sync3");
        check(d_dg.readback_and_verify_guards("dg_post3") == dg_poison,
              "p1_2 dq==dg left dg untouched");
        GuardedDevBuf d_dh0_ov;
        d_dh0_ov.allocate(h_h0.size() * 4);
        d_dh0_ov.poison_payload();
        const auto dh0_poison = d_dh0_ov.readback_and_verify_guards("dh0_pre");
        bex.base.has_initial_state = 1;
        bex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
        bex.base.dh0_ptr = static_cast<float*>(d_dh0_ov.ptr());
        bex.base.dq_ptr = d_dh0_ov.ptr();
        check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_INVALID_VALUE, "p1_2 dq==dh0 launch rejected");
        check_hip(hipDeviceSynchronize(), "p1_2 sync4");
        check(d_dh0_ov.readback_and_verify_guards("dh0_post4") == dh0_poison,
              "p1_2 dq==dh0 left dh0 untouched");

        // P1-4: partial ht_ptr = initial_state_ptr + 16384 rejected; exact ht_ptr == initial_state_ptr matches FP64 oracle
        for (int vk : {0, 1}) {
            const gdn_token::Shape shape{hq, hv, 1, vk, tok, chunks, 0.08838834764831845};
            std::vector<double> ref_a, ref_g, ref_o, ref_h, ref_ht;
            gdn_token::cpu_forward_all(shape, h_q.data(), h_k.data(), h_v.data(), h_b.data(), h_g.data(),
                                       h_h0.data(), cu.data(), co.data(), ref_a, ref_g, ref_o, ref_h, ref_ht);
            FlashQlaFwdExParams fex{};
            flash_qla_fwd_ex_params_init(&fex);
            fex.base.q_ptr = d_q.ptr(); fex.base.k_ptr = d_k.ptr(); fex.base.v_ptr = d_v.ptr();
            fex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
            fex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
            fex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
            fex.base.o_ptr = d_fo.ptr();
            fex.base.batch_size = 1; fex.base.num_tokens = tok; fex.base.num_sequences = 1;
            fex.base.num_query_heads = hq; fex.base.num_value_heads = hv; fex.base.total_chunks = chunks;
            fex.base.state_v_first = vk; fex.base.persistent_blocks = 2;
            const size_t fws_sz = flash_qla_fwd_ex_workspace_bytes(&fex);
            d_fws.allocate(fws_sz);
            check(flash_qla_fwd_ex_bind_workspace(&fex, d_fws.ptr(), fws_sz) == FLASH_QLA_STATUS_SUCCESS, "bind p1_4 fex");

            check_hip(hipMemcpy(d_h0.ptr(), h_h0.data(), h_h0.size() * 4, hipMemcpyHostToDevice), "restore h0");
            const auto h0_before = d_h0.readback_and_verify_guards("h0_pre");
            fex.base.ht_ptr = static_cast<float*>(d_h0.ptr()) + 16384;
            check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_INVALID_VALUE, "p1_4 partial ht/h0 launch rejected");
            check_hip(hipDeviceSynchronize(), "p1_4 sync bad");
            check(d_h0.readback_and_verify_guards("h0_post_bad") == h0_before, "p1_4 partial ht/h0 untouched");

            fex.base.ht_ptr = static_cast<float*>(d_h0.ptr());  // exact in-place!
            d_fo.poison_payload();
            check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "p1_4 exact in-place ht==h0 r0");
            check_hip(hipDeviceSynchronize(), "p1_4 sync ok");
            auto fo_ip = d_fo.readback_and_verify_guards("fo_ip");
            auto ht_ip = d_h0.readback_and_verify_guards("ht_ip");
            if (repeats >= 2) {
                d_fo.poison_payload();
                check_hip(hipMemcpy(d_h0.ptr(), h_h0.data(), h_h0.data() ? h_h0.size() * 4 : 0, hipMemcpyHostToDevice), "restore h0 r1");
                check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "p1_4 exact in-place ht==h0 r1");
                check_hip(hipDeviceSynchronize(), "p1_4 sync r1");
                check(fo_ip == d_fo.readback_and_verify_guards("fo_ip1") &&
                      ht_ip == d_h0.readback_and_verify_guards("ht_ip1"),
                      "p1_4 in-place ht==h0 repeat2");
            }
            check(rel_l2_bf16(fo_ip, ref_o) <= 0.02 && rel_l2_fp32(ht_ip, ref_ht) <= 0.01,
                  "p1_4 in-place ht==h0 matches FP64 oracle");
        }
        std::printf("[PASS] %-28s pre-launch overlap rejection + in-place ht==h0 (vk=0,1)\n", "reg_p1_2_p1_4_overlap_ip");
    }

    // 7. P1-3 async varlen chunk_offsets=nullptr clamp prevents OOB past guarded 2-chunk H & workspace,
    //    while flash_qla_prepare_varlen_chunk_offsets derives true total_chunks=3 matching FP64 oracle!
    if (subcase < 0 || subcase == 8) {
        const std::vector<std::int64_t> cu{0, 1, 64};
        int true_chunks = 0;
        std::vector<std::int64_t> co_host(3, 0);
        check(flash_qla_prepare_varlen_chunk_offsets(cu.data(), 2, 64, co_host.data(), &true_chunks) == FLASH_QLA_STATUS_SUCCESS &&
              true_chunks == 3, "p1_3 helper derives 3 chunks");
        std::mt19937 rng(9401u);
        std::uniform_real_distribution<float> dist(-0.08F, 0.08F);
        std::uniform_real_distribution<float> gdist(-0.08F, -0.005F);
        std::uniform_real_distribution<float> bdist(0.15F, 0.45F);
        const int tok = 64, hq = 1, hv = 2;
        std::vector<std::uint16_t> h_q(size_t(tok) * hq * 128), h_k(size_t(tok) * hq * 128), h_v(size_t(tok) * hv * 128);
        std::vector<float> h_g(size_t(tok) * hv), h_b(size_t(tok) * hv);
        for (auto& x : h_q) x = f32_to_bf16_rne(dist(rng));
        for (auto& x : h_k) x = f32_to_bf16_rne(dist(rng));
        for (auto& x : h_v) x = f32_to_bf16_rne(dist(rng));
        for (auto& x : h_g) x = gdist(rng);
        for (auto& x : h_b) x = bdist(rng);

        GuardedDevBuf d_q, d_k, d_v, d_g, d_b, d_cu, d_fo, d_fh2, d_fws, d_dq, d_dk, d_dv, d_dg, d_db, d_bws;
        d_q.allocate(h_q.size() * 2, h_q.data()); d_k.allocate(h_k.size() * 2, h_k.data());
        d_v.allocate(h_v.size() * 2, h_v.data());
        d_g.allocate(h_g.size() * 4, h_g.data()); d_b.allocate(h_b.size() * 4, h_b.data());
        d_cu.allocate(cu.size() * 8, cu.data());
        d_fo.allocate(h_v.size() * 2);
        d_fh2.allocate(size_t(2) * hv * 16384 * 2);  // guarded 2-checkpoint allocation!
        d_dq.allocate(h_q.size() * 2); d_dk.allocate(h_k.size() * 2); d_dv.allocate(h_v.size() * 2);
        d_dg.allocate(h_g.size() * 4); d_db.allocate(h_b.size() * 4);

        FlashQlaFwdExParams fex{};
        flash_qla_fwd_ex_params_init(&fex);
        fex.base.q_ptr = d_q.ptr(); fex.base.k_ptr = d_k.ptr(); fex.base.v_ptr = d_v.ptr();
        fex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
        fex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
        fex.base.cu_seqlens_ptr = static_cast<const std::int64_t*>(d_cu.ptr());
        fex.base.chunk_offsets_ptr = nullptr;
        fex.base.o_ptr = d_fo.ptr(); fex.base.h_ptr = d_fh2.ptr();
        fex.base.batch_size = 1; fex.base.num_tokens = 32; fex.base.num_sequences = 2;
        fex.base.num_query_heads = hq; fex.base.num_value_heads = hv;
        fex.base.total_chunks = 3;  // pure-host impossible: 32*3 - 31*2 = 34 > 32
        fex.base.is_varlen = 1; fex.base.persistent_blocks = 2;
        check(flash_qla_fwd_ex_validate(&fex) == FLASH_QLA_STATUS_INVALID_VALUE,
              "p1_3 pure-host impossible varlen bounds rejected");

        // Now pass num_tokens=64, total_chunks=2 (inconsistent with device cu=[0,1,64]) asynchronously:
        // device-side clamp caps generated chunk_offsets <= 2 so zero OOB writes hit d_fh2 or d_fws guard pages!
        fex.base.num_tokens = tok;
        fex.base.total_chunks = 2;
        d_fws.allocate(flash_qla_fwd_ex_workspace_bytes(&fex));
        check(flash_qla_fwd_ex_bind_workspace(&fex, d_fws.ptr(), d_fws.payload_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind p1_3");
        check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "p1_3 async fwd launch clamped");
        check_hip(hipDeviceSynchronize(), "p1_3 fwd sync");
        (void)d_fh2.readback_and_verify_guards("fh2_clamped_no_oob");
        (void)d_fo.readback_and_verify_guards("fo_clamped_no_oob");
        (void)d_fws.readback_and_verify_guards("fws_clamped_no_oob");

        FlashQlaBwdExParams bex{};
        flash_qla_bwd_ex_params_init(&bex);
        bex.base.q_ptr = d_q.ptr(); bex.base.k_ptr = d_k.ptr(); bex.base.v_ptr = d_v.ptr();
        bex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
        bex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
        bex.base.dout_ptr = d_v.ptr();
        bex.base.cu_seqlens_ptr = static_cast<const std::int64_t*>(d_cu.ptr());
        bex.base.chunk_offsets_ptr = nullptr;
        bex.base.dq_ptr = d_dq.ptr(); bex.base.dk_ptr = d_dk.ptr(); bex.base.dv_ptr = d_dv.ptr();
        bex.base.dg_ptr = static_cast<float*>(d_dg.ptr()); bex.base.dbeta_ptr = static_cast<float*>(d_db.ptr());
        bex.base.batch_size = 1; bex.base.num_tokens = tok; bex.base.num_sequences = 2;
        bex.base.num_query_heads = hq; bex.base.num_value_heads = hv;
        bex.base.total_chunks = 2; bex.base.is_varlen = 1; bex.base.persistent_blocks = 2;
        d_bws.allocate(flash_qla_bwd_ex_workspace_bytes(&bex));
        check(flash_qla_bwd_ex_bind_workspace(&bex, d_bws.ptr(), d_bws.payload_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind p1_3 bwd");
        check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "p1_3 async bwd launch clamped");
        check_hip(hipDeviceSynchronize(), "p1_3 bwd sync");
        (void)d_bws.readback_and_verify_guards("bws_clamped_no_oob");
        (void)d_dq.readback_and_verify_guards("dq_clamped_no_oob");
        (void)d_dv.readback_and_verify_guards("dv_clamped_no_oob");
        // Verify consistent total_chunks=3 (lengths={1,63}) passes full FP64 oracle!
        run_padded_varlen_one("reg_p1_3_c1_63_tot3", {1, 63}, 64, 1, 2, 0, 2, 0, false, false, 9402u, true);
    }

    // 8. P2-2 real GPU 1-seq varlen zero-copy K-major saved_h checkpoint reuse (both packed [0,64] & padded [0,50] in T=64)
    if (subcase < 0 || subcase == 9) {
        run_padded_varlen_one("reg_p2_2_zcopy_pack_t64", {64}, 64, 1, 4, 0, 4, 0, false, false, 9501u, true, true);
        run_padded_varlen_one("reg_p2_2_zcopy_pad_t64",  {50}, 64, 1, 4, 0, 4, 0, false, false, 9502u, true, true);
    }

    // 9. P2-4 real GPU explicit l2norm_eps=0.0F on tiny 2^-12 (0x3980) BF16 vector (y[0]==1.0, not ~0.237!)
    if (subcase < 0 || subcase == 10) {
        const int tok = 32, hq = 1, hv = 3, chunks = 1;
        const std::uint16_t bf16_2m12 = 0x3980u;  // exact 2^-12 = 1/4096
        std::vector<std::uint16_t> h_q(size_t(tok) * hq * 128, 0u), h_k(size_t(tok) * hq * 128, 0u);
        for (int t = 0; t < tok; ++t) {
            h_q[size_t(t) * 128] = bf16_2m12;
            h_k[size_t(t) * 128 + (t & 7)] = bf16_2m12;
        }
        std::mt19937 rng(9601u);
        std::uniform_real_distribution<float> vdist(-0.2F, 0.2F);
        std::uniform_real_distribution<float> gdist(-0.08F, -0.005F);
        std::uniform_real_distribution<float> bdist(0.15F, 0.45F);
        std::vector<std::uint16_t> h_v(size_t(tok) * hv * 128), h_do(size_t(tok) * hv * 128);
        std::vector<float> h_g(size_t(tok) * hv), h_b(size_t(tok) * hv), zero_h0(size_t(hv) * 16384, 0.0F);
        for (auto& x : h_v) x = f32_to_bf16_rne(vdist(rng));
        for (auto& x : h_do) x = f32_to_bf16_rne(vdist(rng));
        for (auto& x : h_g) x = gdist(rng);
        for (auto& x : h_b) x = bdist(rng);

        GuardedDevBuf d_q, d_k, d_qn, d_kn, d_qr, d_kr;
        d_q.allocate(h_q.size() * 2, h_q.data()); d_k.allocate(h_k.size() * 2, h_k.data());
        d_qn.allocate(h_q.size() * 2); d_kn.allocate(h_k.size() * 2);
        d_qr.allocate(size_t(tok) * hq * 4); d_kr.allocate(size_t(tok) * hq * 4);
        check(flash_qla_qk_l2norm_fwd(d_q.ptr(), d_k.ptr(), d_qn.ptr(), d_kn.ptr(),
                                      static_cast<float*>(d_qr.ptr()), static_cast<float*>(d_kr.ptr()),
                                      tok, hq, 0.0F, nullptr) == FLASH_QLA_STATUS_SUCCESS,
              "qk_l2norm_fwd eps=0");
        check_hip(hipDeviceSynchronize(), "qk_l2norm_fwd eps=0 sync");
        auto qn_raw = d_qn.readback_and_verify_guards("qn_eps0");
        auto kn_raw = d_kn.readback_and_verify_guards("kn_eps0");
        auto qr_raw = d_qr.readback_and_verify_guards("qr_eps0");
        auto kr_raw = d_kr.readback_and_verify_guards("kr_eps0");
        if (repeats >= 2) {
            d_qn.poison_payload(); d_kn.poison_payload(); d_qr.poison_payload(); d_kr.poison_payload();
            check(flash_qla_qk_l2norm_fwd(d_q.ptr(), d_k.ptr(), d_qn.ptr(), d_kn.ptr(),
                                          static_cast<float*>(d_qr.ptr()), static_cast<float*>(d_kr.ptr()),
                                          tok, hq, 0.0F, nullptr) == FLASH_QLA_STATUS_SUCCESS,
                  "qk_l2norm_fwd eps=0 r1");
            check_hip(hipDeviceSynchronize(), "qk_l2norm_fwd eps=0 r1 sync");
            check(qn_raw == d_qn.readback_and_verify_guards("qn_eps0_r1") &&
                  kn_raw == d_kn.readback_and_verify_guards("kn_eps0_r1") &&
                  qr_raw == d_qr.readback_and_verify_guards("qr_eps0_r1") &&
                  kr_raw == d_kr.readback_and_verify_guards("kr_eps0_r1"),
                  "qk_l2norm_fwd eps=0 repeat2");
        }
        std::uint16_t qn0 = 0; float qr0 = 0.0F;
        std::memcpy(&qn0, qn_raw.data(), 2);
        std::memcpy(&qr0, qr_raw.data(), 4);
        check(qn0 == 0x3F80u && qr0 == 4096.0F, "qk_l2norm_fwd eps=0 normalizes 2^-12 to exact 1.0 (rstd=4096)");

        // End-to-end fwd_ex + bwd_ex + decode_ex with l2norm_eps = 0.0F against eps=0.0 FP64 oracle
        std::vector<std::uint16_t> h_qn, h_kn;
        std::vector<double> q_rstd, k_rstd, q_yf64, k_yf64;
        cpu_l2norm_fwd_bf16(h_q, 0.0, h_qn, q_rstd, q_yf64);
        cpu_l2norm_fwd_bf16(h_k, 0.0, h_kn, k_rstd, k_yf64);
        std::vector<std::int64_t> cu{0, tok}, co{0, chunks};
        const gdn_token::Shape shape{hq, hv, 1, 0, tok, chunks, 0.08838834764831845};
        std::vector<double> ref_a, ref_g, ref_o, ref_h, ref_ht;
        gdn_token::cpu_forward_all(shape, h_qn.data(), h_kn.data(), h_v.data(), h_b.data(), h_g.data(),
                                   zero_h0.data(), cu.data(), co.data(), ref_a, ref_g, ref_o, ref_h, ref_ht);
        std::vector<double> ref_dq_n, ref_dk_n, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh;
        gdn_token::cpu_backward_all(shape, h_qn.data(), h_kn.data(), h_v.data(), h_do.data(), h_b.data(), h_g.data(),
                                    zero_h0.data(), zero_h0.data(), cu.data(), co.data(),
                                    ref_dq_n, ref_dk_n, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh);
        std::vector<double> ref_dq, ref_dk;
        cpu_l2norm_bwd_f64(q_yf64, q_rstd, ref_dq_n, ref_dq);
        cpu_l2norm_bwd_f64(k_yf64, k_rstd, ref_dk_n, ref_dk);

        GuardedDevBuf d_v, d_do, d_g, d_b, d_fo, d_fws, d_dq, d_dk, d_dv, d_dg, d_db, d_bws;
        d_v.allocate(h_v.size() * 2, h_v.data()); d_do.allocate(h_do.size() * 2, h_do.data());
        d_g.allocate(h_g.size() * 4, h_g.data()); d_b.allocate(h_b.size() * 4, h_b.data());
        d_fo.allocate(ref_o.size() * 2);
        d_dq.allocate(ref_dq.size() * 2); d_dk.allocate(ref_dk.size() * 2); d_dv.allocate(ref_dv.size() * 2);
        d_dg.allocate(ref_dg.size() * 4); d_db.allocate(ref_db.size() * 4);

        FlashQlaFwdExParams fex{};
        flash_qla_fwd_ex_params_init(&fex);
        fex.base.q_ptr = d_q.ptr(); fex.base.k_ptr = d_k.ptr(); fex.base.v_ptr = d_v.ptr();
        fex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
        fex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
        fex.base.o_ptr = d_fo.ptr();
        fex.base.batch_size = 1; fex.base.num_tokens = tok; fex.base.num_sequences = 1;
        fex.base.num_query_heads = hq; fex.base.num_value_heads = hv; fex.base.total_chunks = chunks;
        fex.base.persistent_blocks = 3; fex.use_qk_l2norm = 1; fex.l2norm_eps = 0.0F;
        d_fws.allocate(flash_qla_fwd_ex_workspace_bytes(&fex));
        check(flash_qla_fwd_ex_bind_workspace(&fex, d_fws.ptr(), d_fws.payload_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind eps0 fex");
        check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run eps0 fex");
        check_hip(hipDeviceSynchronize(), "sync eps0 fex");
        auto fo_eps0 = d_fo.readback_and_verify_guards("fo_eps0");
        if (repeats >= 2) {
            d_fo.poison_payload(); d_fws.poison_payload();
            check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run eps0 fex r1");
            check_hip(hipDeviceSynchronize(), "sync eps0 fex r1");
            check(fo_eps0 == d_fo.readback_and_verify_guards("fo_eps0_r1"), "eps0 fwd_ex repeat2");
        }
        const double eo = rel_l2_bf16(fo_eps0, ref_o);

        FlashQlaBwdExParams bex{};
        flash_qla_bwd_ex_params_init(&bex);
        bex.base.q_ptr = d_q.ptr(); bex.base.k_ptr = d_k.ptr(); bex.base.v_ptr = d_v.ptr();
        bex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
        bex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
        bex.base.dout_ptr = d_do.ptr();
        bex.base.dq_ptr = d_dq.ptr(); bex.base.dk_ptr = d_dk.ptr(); bex.base.dv_ptr = d_dv.ptr();
        bex.base.dg_ptr = static_cast<float*>(d_dg.ptr()); bex.base.dbeta_ptr = static_cast<float*>(d_db.ptr());
        bex.base.batch_size = 1; bex.base.num_tokens = tok; bex.base.num_sequences = 1;
        bex.base.num_query_heads = hq; bex.base.num_value_heads = hv; bex.base.total_chunks = chunks;
        bex.base.persistent_blocks = 3; bex.use_qk_l2norm = 1; bex.l2norm_eps = 0.0F;
        d_bws.allocate(flash_qla_bwd_ex_workspace_bytes(&bex));
        check(flash_qla_bwd_ex_bind_workspace(&bex, d_bws.ptr(), d_bws.payload_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind eps0 bex");
        check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run eps0 bex");
        check_hip(hipDeviceSynchronize(), "sync eps0 bex");
        auto dq_eps0 = d_dq.readback_and_verify_guards("dq_eps0");
        auto dk_eps0 = d_dk.readback_and_verify_guards("dk_eps0");
        auto dv_eps0 = d_dv.readback_and_verify_guards("dv_eps0");
        auto dg_eps0 = d_dg.readback_and_verify_guards("dg_eps0");
        auto db_eps0 = d_db.readback_and_verify_guards("db_eps0");
        if (repeats >= 2) {
            d_dq.poison_payload(); d_dk.poison_payload(); d_dv.poison_payload();
            d_dg.poison_payload(); d_db.poison_payload(); d_bws.poison_payload();
            check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run eps0 bex r1");
            check_hip(hipDeviceSynchronize(), "sync eps0 bex r1");
            check(dq_eps0 == d_dq.readback_and_verify_guards("dq_eps0_r1") &&
                  dk_eps0 == d_dk.readback_and_verify_guards("dk_eps0_r1") &&
                  dv_eps0 == d_dv.readback_and_verify_guards("dv_eps0_r1") &&
                  dg_eps0 == d_dg.readback_and_verify_guards("dg_eps0_r1") &&
                  db_eps0 == d_db.readback_and_verify_guards("db_eps0_r1"),
                  "eps0 bwd_ex repeat2 all 5 outputs");
        }
        const double eq = rel_l2_bf16(dq_eps0, ref_dq);
        const double ek = rel_l2_bf16(dk_eps0, ref_dk);
        const double ev = rel_l2_bf16(dv_eps0, ref_dv);
        const double eg = rel_l2_fp32(dg_eps0, ref_dg);
        const double eb = rel_l2_fp32(db_eps0, ref_db);

        // Also check decode_ex with l2norm_eps = 0.0F on token 0
        const gdn_token::Shape dshape{hq, hv, 1, 0, 1, 1, 0.08838834764831845};
        std::vector<std::int64_t> dec_cu{0, 1}, dco{0, 1};
        std::vector<double> da, dg1, do1, dh1, dht1;
        gdn_token::cpu_forward_all(dshape, h_qn.data(), h_kn.data(), h_v.data(), h_b.data(), h_g.data(),
                                   zero_h0.data(), dec_cu.data(), dco.data(), da, dg1, do1, dh1, dht1);
        GuardedDevBuf d_st0, d_deco, d_decnst;
        d_st0.allocate(zero_h0.size() * 4, zero_h0.data());
        d_deco.allocate(do1.size() * 2);
        d_decnst.allocate(dht1.size() * 4);
        FlashQlaDecodeExParams dexp{};
        flash_qla_decode_ex_params_init(&dexp);
        dexp.base.q_ptr = d_q.ptr(); dexp.base.k_ptr = d_k.ptr(); dexp.base.v_ptr = d_v.ptr();
        dexp.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
        dexp.base.beta_ptr = static_cast<const float*>(d_b.ptr());
        dexp.base.state_ptr = static_cast<const float*>(d_st0.ptr());
        dexp.base.o_ptr = d_deco.ptr(); dexp.base.new_state_ptr = static_cast<float*>(d_decnst.ptr());
        dexp.base.batch_size = 1; dexp.base.num_query_heads = hq; dexp.base.num_value_heads = hv;
        dexp.base.state_v_first = 0; dexp.base.scale = 0.0F;
        dexp.use_qk_l2norm = 1; dexp.l2norm_eps = 0.0F;
        check(flash_qla_decode_ex(&dexp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "decode_ex eps=0");
        check_hip(hipDeviceSynchronize(), "decode_ex eps=0 sync");
        auto deco_raw = d_deco.readback_and_verify_guards("deco_eps0");
        auto decnst_raw = d_decnst.readback_and_verify_guards("decnst_eps0");
        if (repeats >= 2) {
            d_deco.poison_payload(); d_decnst.poison_payload();
            check(flash_qla_decode_ex(&dexp, nullptr) == FLASH_QLA_STATUS_SUCCESS, "decode_ex eps=0 r1");
            check_hip(hipDeviceSynchronize(), "decode_ex eps=0 r1 sync");
            check(deco_raw == d_deco.readback_and_verify_guards("deco_eps0_r1") &&
                  decnst_raw == d_decnst.readback_and_verify_guards("decnst_eps0_r1"),
                  "eps0 decode_ex repeat2 o and new_state");
        }
        const double edec = rel_l2_bf16(deco_raw, do1);
        const double edec_st = rel_l2_fp32(decnst_raw, dht1);
        check(eo <= 0.02 && eq <= 0.02 && ek <= 0.02 && ev <= 0.02 &&
              eg <= 0.02 && eb <= 0.02 && edec <= 0.02 && edec_st <= 0.02,
              "l2norm_eps=0.0F fwd_ex/bwd_ex/decode_ex rel_l2 <= 0.02");
        std::printf("[PASS] %-28s o=%.4f dq=%.4f dk=%.4f dv=%.4f dg=%.4f db=%.4f dec_o=%.4f dec_st=%.4f (2^-12, eps=0)\n",
                    "reg_p2_4_l2norm_eps0", eo, eq, ek, ev, eg, eb, edec, edec_st);
    }

    // 10. Non-zero chunk_offsets[0] 1-seq padded varlen yw_scratch aliasing + HIP Graph Capture replay
    if (subcase < 0 || subcase == 11) {
        // Part A: 1-seq padded varlen with chunk_offsets = [1, 2], cu_seqlens = [0, 32] in T=64, total_chunks=2
        {
            const int alloc_tok = 64, valid_tok = 32, hq = 1, hv = 4, tot_chunks = 2;
            const std::vector<std::int64_t> cu{0, valid_tok}, co{1, 2}, ref_co{0, 1};
            std::mt19937 rng(9701u);
            std::uniform_real_distribution<float> qkdist(-0.08F, 0.08F);
            std::uniform_real_distribution<float> vdist(-0.2F, 0.2F);
            std::uniform_real_distribution<float> gdist(-0.08F, -0.005F);
            std::uniform_real_distribution<float> bdist(0.15F, 0.45F);
            std::vector<std::uint16_t> h_q(size_t(alloc_tok) * hq * 128), h_k(size_t(alloc_tok) * hq * 128);
            std::vector<std::uint16_t> h_v(size_t(alloc_tok) * hv * 128), h_do(size_t(alloc_tok) * hv * 128);
            std::vector<float> h_g(size_t(alloc_tok) * hv), h_b(size_t(alloc_tok) * hv);
            std::vector<float> h_h0(size_t(hv) * 16384), h_dht(size_t(hv) * 16384);
            for (auto& x : h_q) x = f32_to_bf16_rne(qkdist(rng));
            for (auto& x : h_k) x = f32_to_bf16_rne(qkdist(rng));
            for (auto& x : h_v) x = f32_to_bf16_rne(vdist(rng));
            for (auto& x : h_do) x = f32_to_bf16_rne(vdist(rng));
            for (auto& x : h_g) x = gdist(rng);
            for (auto& x : h_b) x = bdist(rng);
            for (auto& x : h_h0) x = 0.02F * vdist(rng);
            for (auto& x : h_dht) x = 0.02F * vdist(rng);

            const gdn_token::Shape shape{hq, hv, 1, 0, valid_tok, 1, 0.08838834764831845};
            std::vector<double> ref_a, ref_g, ref_o, ref_h, ref_ht;
            gdn_token::cpu_forward_all(shape, h_q.data(), h_k.data(), h_v.data(), h_b.data(), h_g.data(),
                                       h_h0.data(), cu.data(), ref_co.data(), ref_a, ref_g, ref_o, ref_h, ref_ht);
            std::vector<double> ref_dq, ref_dk, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh;
            gdn_token::cpu_backward_all(shape, h_q.data(), h_k.data(), h_v.data(), h_do.data(), h_b.data(), h_g.data(),
                                        h_h0.data(), h_dht.data(), cu.data(), ref_co.data(),
                                        ref_dq, ref_dk, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh);

            GuardedDevBuf d_q, d_k, d_v, d_do, d_g, d_b, d_h0, d_dht, d_cu, d_co;
            GuardedDevBuf d_fo, d_fh, d_fht, d_fws, d_dq, d_dk, d_dv, d_dg, d_db, d_dh0, d_bws;
            d_q.allocate(h_q.size() * 2, h_q.data()); d_k.allocate(h_k.size() * 2, h_k.data());
            d_v.allocate(h_v.size() * 2, h_v.data()); d_do.allocate(h_do.size() * 2, h_do.data());
            d_g.allocate(h_g.size() * 4, h_g.data()); d_b.allocate(h_b.size() * 4, h_b.data());
            d_h0.allocate(h_h0.size() * 4, h_h0.data()); d_dht.allocate(h_dht.size() * 4, h_dht.data());
            d_cu.allocate(cu.size() * 8, cu.data()); d_co.allocate(co.size() * 8, co.data());
            d_fo.allocate(h_v.size() * 2); d_fh.allocate(size_t(tot_chunks) * hv * 16384 * 2);
            d_fht.allocate(h_h0.size() * 4);
            d_dq.allocate(h_q.size() * 2); d_dk.allocate(h_k.size() * 2); d_dv.allocate(h_v.size() * 2);
            d_dg.allocate(h_g.size() * 4); d_db.allocate(h_b.size() * 4); d_dh0.allocate(h_h0.size() * 4);

            FlashQlaFwdExParams fex{};
            flash_qla_fwd_ex_params_init(&fex);
            fex.base.q_ptr = d_q.ptr(); fex.base.k_ptr = d_k.ptr(); fex.base.v_ptr = d_v.ptr();
            fex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
            fex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
            fex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
            fex.base.cu_seqlens_ptr = static_cast<const std::int64_t*>(d_cu.ptr());
            fex.base.chunk_offsets_ptr = static_cast<const std::int64_t*>(d_co.ptr());
            fex.base.o_ptr = d_fo.ptr(); fex.base.h_ptr = d_fh.ptr(); fex.base.ht_ptr = static_cast<float*>(d_fht.ptr());
            fex.base.batch_size = 1; fex.base.num_tokens = alloc_tok; fex.base.num_sequences = 1;
            fex.base.num_query_heads = hq; fex.base.num_value_heads = hv; fex.base.total_chunks = tot_chunks;
            fex.base.is_varlen = 1; fex.base.persistent_blocks = 4;
            d_fws.allocate(flash_qla_fwd_ex_workspace_bytes(&fex));
            check(flash_qla_fwd_ex_bind_workspace(&fex, d_fws.ptr(), d_fws.payload_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind co1 fex");
            check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run co1 fex");
            check_hip(hipDeviceSynchronize(), "sync co1 fex");
            auto fo0 = d_fo.readback_and_verify_guards("co1_fo");
            auto fh0 = d_fh.readback_and_verify_guards("co1_fh");
            auto fht0 = d_fht.readback_and_verify_guards("co1_fht");

            FlashQlaBwdExParams bex{};
            flash_qla_bwd_ex_params_init(&bex);
            bex.base.q_ptr = d_q.ptr(); bex.base.k_ptr = d_k.ptr(); bex.base.v_ptr = d_v.ptr();
            bex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
            bex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
            bex.base.dout_ptr = d_do.ptr();
            bex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
            bex.base.dht_ptr = static_cast<const float*>(d_dht.ptr());
            bex.base.cu_seqlens_ptr = static_cast<const std::int64_t*>(d_cu.ptr());
            bex.base.chunk_offsets_ptr = static_cast<const std::int64_t*>(d_co.ptr());
            bex.base.dq_ptr = d_dq.ptr(); bex.base.dk_ptr = d_dk.ptr(); bex.base.dv_ptr = d_dv.ptr();
            bex.base.dg_ptr = static_cast<float*>(d_dg.ptr()); bex.base.dbeta_ptr = static_cast<float*>(d_db.ptr());
            bex.base.dh0_ptr = static_cast<float*>(d_dh0.ptr());
            bex.base.batch_size = 1; bex.base.num_tokens = alloc_tok; bex.base.num_sequences = 1;
            bex.base.num_query_heads = hq; bex.base.num_value_heads = hv; bex.base.total_chunks = tot_chunks;
            bex.base.is_varlen = 1; bex.base.has_initial_state = 1; bex.base.has_dht = 1;
            bex.base.persistent_blocks = 4;
            d_bws.allocate(flash_qla_bwd_ex_workspace_bytes(&bex));
            check(flash_qla_bwd_ex_bind_workspace(&bex, d_bws.ptr(), d_bws.payload_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind co1 bex");
            check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run co1 bex");
            check_hip(hipDeviceSynchronize(), "sync co1 bex");
            auto dq0 = d_dq.readback_and_verify_guards("co1_dq");
            auto dk0 = d_dk.readback_and_verify_guards("co1_dk");
            auto dv0 = d_dv.readback_and_verify_guards("co1_dv");
            auto dg0 = d_dg.readback_and_verify_guards("co1_dg");
            auto db0 = d_db.readback_and_verify_guards("co1_db");
            auto dh0_0 = d_dh0.readback_and_verify_guards("co1_dh0");
            if (repeats >= 2) {
                d_dq.poison_payload(); d_dk.poison_payload(); d_dv.poison_payload();
                d_dg.poison_payload(); d_db.poison_payload(); d_dh0.poison_payload(); d_bws.poison_payload();
                check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run co1 bex r1");
                check_hip(hipDeviceSynchronize(), "sync co1 bex r1");
                check(dq0 == d_dq.readback_and_verify_guards("co1_dq_r1") &&
                      dk0 == d_dk.readback_and_verify_guards("co1_dk_r1") &&
                      dv0 == d_dv.readback_and_verify_guards("co1_dv_r1") &&
                      dg0 == d_dg.readback_and_verify_guards("co1_dg_r1") &&
                      db0 == d_db.readback_and_verify_guards("co1_db_r1") &&
                      dh0_0 == d_dh0.readback_and_verify_guards("co1_dh0_r1"),
                      "co1 bwd repeat2 all 6 outputs");
            }
            std::vector<unsigned char> v_fo(fo0.begin(), fo0.begin() + ref_o.size() * 2);
            std::vector<unsigned char> v_fh1(fh0.begin() + ref_h.size() * 2, fh0.end());
            std::vector<unsigned char> v_dq(dq0.begin(), dq0.begin() + ref_dq.size() * 2);
            std::vector<unsigned char> v_dk(dk0.begin(), dk0.begin() + ref_dk.size() * 2);
            std::vector<unsigned char> v_dv(dv0.begin(), dv0.begin() + ref_dv.size() * 2);
            std::vector<unsigned char> v_dg(dg0.begin(), dg0.begin() + ref_dg.size() * 4);
            std::vector<unsigned char> v_db(db0.begin(), db0.begin() + ref_db.size() * 4);
            const double eq = rel_l2_bf16(v_dq, ref_dq), ek = rel_l2_bf16(v_dk, ref_dk);
            const double ev = rel_l2_bf16(v_dv, ref_dv), eo = rel_l2_bf16(v_fo, ref_o);
            check(eo <= 0.02 && rel_l2_bf16(v_fh1, ref_h) <= 0.02 && rel_l2_fp32(fht0, ref_ht) <= 0.02 &&
                  eq <= 0.02 && ek <= 0.02 && ev <= 0.02 &&
                  rel_l2_fp32(v_dg, ref_dg) <= 0.02 && rel_l2_fp32(v_db, ref_db) <= 0.02 &&
                  rel_l2_fp32(dh0_0, ref_dh0) <= 0.02,
                  "co1=[1,2] 1-seq padded varlen yw_scratch aliasing matches FP64 oracle");
            std::printf("[PASS] %-28s o=%.4f dq=%.4f dk=%.4f dv=%.4f (co=[1,2])\n",
                        "reg_co_offset1_pad_varlen", eo, eq, ek, ev);
        }

        // Part B: HIP Graph Capture + stack/heap clobber + replay across Auto-CP (cp_h0_ptr) + L2Norm + Decode
        {
            const int tok = 640, hq = 1, hv = 2, chunks = 20, pblocks = 8;
            const std::vector<std::int64_t> cu{0, tok}, co{0, chunks};
            std::mt19937 rng(9702u);
            std::uniform_real_distribution<float> dist(-0.15F, 0.15F);
            std::uniform_real_distribution<float> gdist(-0.08F, -0.005F);
            std::uniform_real_distribution<float> bdist(0.15F, 0.45F);
            std::vector<std::uint16_t> h_q(size_t(tok) * hq * 128), h_k(size_t(tok) * hq * 128);
            std::vector<std::uint16_t> h_v(size_t(tok) * hv * 128), h_do(size_t(tok) * hv * 128);
            std::vector<float> h_g(size_t(tok) * hv), h_b(size_t(tok) * hv);
            std::vector<float> h_h0(size_t(hv) * 16384), h_dht(size_t(hv) * 16384);
            for (auto& x : h_q) x = f32_to_bf16_rne(dist(rng));
            for (auto& x : h_k) x = f32_to_bf16_rne(dist(rng));
            for (auto& x : h_v) x = f32_to_bf16_rne(dist(rng));
            for (auto& x : h_do) x = f32_to_bf16_rne(dist(rng));
            for (auto& x : h_g) x = gdist(rng);
            for (auto& x : h_b) x = bdist(rng);
            for (auto& x : h_h0) x = 0.02F * dist(rng);
            for (auto& x : h_dht) x = 0.02F * dist(rng);

            std::vector<std::uint16_t> h_qn, h_kn;
            std::vector<double> q_rstd, k_rstd, q_yf64, k_yf64;
            cpu_l2norm_fwd_bf16(h_q, 1.0e-6, h_qn, q_rstd, q_yf64);
            cpu_l2norm_fwd_bf16(h_k, 1.0e-6, h_kn, k_rstd, k_yf64);
            const gdn_token::Shape shape{hq, hv, 1, 0, tok, chunks, 0.08838834764831845};
            std::vector<double> ref_a, ref_g, ref_o, ref_h, ref_ht;
            gdn_token::cpu_forward_all(shape, h_qn.data(), h_kn.data(), h_v.data(), h_b.data(), h_g.data(),
                                       h_h0.data(), cu.data(), co.data(), ref_a, ref_g, ref_o, ref_h, ref_ht);
            std::vector<double> ref_dq_n, ref_dk_n, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh;
            gdn_token::cpu_backward_all(shape, h_qn.data(), h_kn.data(), h_v.data(), h_do.data(), h_b.data(), h_g.data(),
                                        h_h0.data(), h_dht.data(), cu.data(), co.data(),
                                        ref_dq_n, ref_dk_n, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh);
            std::vector<double> ref_dq, ref_dk;
            cpu_l2norm_bwd_f64(q_yf64, q_rstd, ref_dq_n, ref_dq);
            cpu_l2norm_bwd_f64(k_yf64, k_rstd, ref_dk_n, ref_dk);
            const gdn_token::Shape dshape{hq, hv, 1, 0, 1, 1, 0.08838834764831845};
            const std::vector<std::int64_t> dec_cu{0, 1}, dco{0, 1};
            std::vector<double> da1, dg1, ref_deco, dh1, ref_decnst;
            gdn_token::cpu_forward_all(dshape, h_qn.data(), h_kn.data(), h_v.data(), h_b.data(), h_g.data(),
                                       h_h0.data(), dec_cu.data(), dco.data(), da1, dg1, ref_deco, dh1, ref_decnst);

            GuardedDevBuf d_q, d_k, d_v, d_do, d_g, d_b, d_h0, d_dht, d_cu, d_cp;
            GuardedDevBuf d_fo, d_fht, d_fws, d_dq, d_dk, d_dv, d_dg, d_db, d_dh0, d_bws, d_deco, d_decnst;
            d_q.allocate(h_q.size() * 2, h_q.data()); d_k.allocate(h_k.size() * 2, h_k.data());
            d_v.allocate(h_v.size() * 2, h_v.data()); d_do.allocate(h_do.size() * 2, h_do.data());
            d_g.allocate(h_g.size() * 4, h_g.data()); d_b.allocate(h_b.size() * 4, h_b.data());
            d_h0.allocate(h_h0.size() * 4, h_h0.data()); d_dht.allocate(h_dht.size() * 4, h_dht.data());
            d_cu.allocate(cu.size() * 8, cu.data());
            const size_t cp_bytes = flash_qla_cp_cache_bytes(1, tok, 1, chunks, 1, hq, hv, 0, pblocks, 1, 0);
            check(cp_bytes > 0, "graph capture Auto-CP active");
            d_cp.allocate(cp_bytes);
            d_fo.allocate(ref_o.size() * 2); d_fht.allocate(ref_ht.size() * 4);
            d_dq.allocate(ref_dq.size() * 2); d_dk.allocate(ref_dk.size() * 2); d_dv.allocate(ref_dv.size() * 2);
            d_dg.allocate(ref_dg.size() * 4); d_db.allocate(ref_db.size() * 4); d_dh0.allocate(ref_dh0.size() * 4);
            d_deco.allocate(ref_deco.size() * 2); d_decnst.allocate(ref_decnst.size() * 4);

            FlashQlaFwdExParams fex{};
            flash_qla_fwd_ex_params_init(&fex);
            fex.base.q_ptr = d_q.ptr(); fex.base.k_ptr = d_k.ptr(); fex.base.v_ptr = d_v.ptr();
            fex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
            fex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
            fex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
            fex.base.cu_seqlens_ptr = static_cast<const std::int64_t*>(d_cu.ptr());
            fex.base.chunk_offsets_ptr = nullptr;
            fex.base.o_ptr = d_fo.ptr(); fex.base.ht_ptr = static_cast<float*>(d_fht.ptr());
            fex.base.batch_size = 1; fex.base.num_tokens = tok; fex.base.num_sequences = 1;
            fex.base.num_query_heads = hq; fex.base.num_value_heads = hv; fex.base.total_chunks = chunks;
            fex.base.is_varlen = 1; fex.base.persistent_blocks = pblocks; fex.base.auto_cp = 1;
            fex.use_qk_l2norm = 1; fex.cp_h0_ptr = static_cast<float*>(d_cp.ptr()); fex.cp_h0_bytes = cp_bytes;
            d_fws.allocate(flash_qla_fwd_ex_workspace_bytes(&fex));
            check(flash_qla_fwd_ex_bind_workspace(&fex, d_fws.ptr(), d_fws.payload_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind graph fex");

            FlashQlaBwdExParams bex{};
            flash_qla_bwd_ex_params_init(&bex);
            bex.base.q_ptr = d_q.ptr(); bex.base.k_ptr = d_k.ptr(); bex.base.v_ptr = d_v.ptr();
            bex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
            bex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
            bex.base.dout_ptr = d_do.ptr();
            bex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
            bex.base.dht_ptr = static_cast<const float*>(d_dht.ptr());
            bex.base.cu_seqlens_ptr = static_cast<const std::int64_t*>(d_cu.ptr());
            bex.base.chunk_offsets_ptr = nullptr;
            bex.base.dq_ptr = d_dq.ptr(); bex.base.dk_ptr = d_dk.ptr(); bex.base.dv_ptr = d_dv.ptr();
            bex.base.dg_ptr = static_cast<float*>(d_dg.ptr()); bex.base.dbeta_ptr = static_cast<float*>(d_db.ptr());
            bex.base.dh0_ptr = static_cast<float*>(d_dh0.ptr());
            bex.base.batch_size = 1; bex.base.num_tokens = tok; bex.base.num_sequences = 1;
            bex.base.num_query_heads = hq; bex.base.num_value_heads = hv; bex.base.total_chunks = chunks;
            bex.base.is_varlen = 1; bex.base.has_initial_state = 1; bex.base.has_dht = 1;
            bex.base.persistent_blocks = pblocks; bex.base.auto_cp = 1;
            bex.use_qk_l2norm = 1; bex.cp_h0_ptr = static_cast<const float*>(d_cp.ptr()); bex.cp_h0_bytes = cp_bytes;
            d_bws.allocate(flash_qla_bwd_ex_workspace_bytes(&bex));
            check(flash_qla_bwd_ex_bind_workspace(&bex, d_bws.ptr(), d_bws.payload_bytes) == FLASH_QLA_STATUS_SUCCESS, "bind graph bex");

            FlashQlaDecodeExParams dexp{};
            flash_qla_decode_ex_params_init(&dexp);
            dexp.base.q_ptr = d_q.ptr(); dexp.base.k_ptr = d_k.ptr(); dexp.base.v_ptr = d_v.ptr();
            dexp.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
            dexp.base.beta_ptr = static_cast<const float*>(d_b.ptr());
            dexp.base.state_ptr = static_cast<const float*>(d_h0.ptr());
            dexp.base.o_ptr = d_deco.ptr(); dexp.base.new_state_ptr = static_cast<float*>(d_decnst.ptr());
            dexp.base.batch_size = 1; dexp.base.num_query_heads = hq; dexp.base.num_value_heads = hv;
            dexp.base.state_v_first = 0; dexp.base.scale = 0.0F;
            dexp.use_qk_l2norm = 1;

            hipStream_t stream = nullptr;
            check_hip(hipStreamCreate(&stream), "create capture stream");
            hipGraph_t graph = nullptr;
            auto do_capture = [&]() __attribute__((noinline)) {
                check_hip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "begin graph capture");
                check(flash_qla_fwd_ex(&fex, stream) == FLASH_QLA_STATUS_SUCCESS, "capture fwd_ex");
                check(flash_qla_bwd_ex(&bex, stream) == FLASH_QLA_STATUS_SUCCESS, "capture bwd_ex");
                check(flash_qla_decode_ex(&dexp, stream) == FLASH_QLA_STATUS_SUCCESS, "capture decode_ex");
                check_hip(hipStreamEndCapture(stream, &graph), "end graph capture");
            };
            auto clobber_host = [&]() __attribute__((noinline)) {
                volatile unsigned char dead_stack[16384];
                for (size_t i = 0; i < sizeof(dead_stack); ++i) dead_stack[i] = 0xDEu;
                std::vector<std::int64_t> dead_heap(1024, -123456789LL);
                volatile std::int64_t sink = dead_heap[511] + static_cast<std::int64_t>(dead_stack[8191]);
                (void)sink;
            };
            do_capture();
            clobber_host();
            size_t num_nodes = 0;
            check_hip(hipGraphGetNodes(graph, nullptr, &num_nodes), "graph node count");
            check(num_nodes >= 1, "captured graph is non-empty");
            std::vector<hipGraphNode_t> nodes(num_nodes);
            check_hip(hipGraphGetNodes(graph, nodes.data(), &num_nodes), "graph get nodes");
            size_t memcpy_nodes = 0;
            size_t batched_nodes = 0;
            for (size_t ni = 0; ni < num_nodes; ++ni) {
                hipGraphNodeType ntype{};
                check_hip(hipGraphNodeGetType(nodes[ni], &ntype), "graph node type");
                if (ntype == hipGraphNodeTypeMemcpy) ++memcpy_nodes;
                if (static_cast<int>(ntype) >= static_cast<int>(hipGraphNodeTypeCount)) ++batched_nodes;
            }
            check(batched_nodes > 0 ? num_nodes >= 1 : num_nodes >= 18,
                  "captured graph has expected kernel nodes");
            check(memcpy_nodes == 0, "HIP Graph Capture has zero dangling host-memcpy nodes");

            const bool on_sim = (std::getenv("HCU_LA_SIM_MODE") != nullptr);
            hipGraphExec_t graph_exec = nullptr;
            if (!on_sim) {
                check_hip(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "instantiate graph");
            }
            auto run_stream_or_graph = [&](const char* tag) {
                if (!on_sim) {
                    clobber_host();
                    check_hip(hipGraphLaunch(graph_exec, stream), tag);
                } else {
                    check(flash_qla_fwd_ex(&fex, stream) == FLASH_QLA_STATUS_SUCCESS, "async stream fwd_ex");
                    check(flash_qla_bwd_ex(&bex, stream) == FLASH_QLA_STATUS_SUCCESS, "async stream bwd_ex");
                    check(flash_qla_decode_ex(&dexp, stream) == FLASH_QLA_STATUS_SUCCESS, "async stream decode_ex");
                    clobber_host();
                }
                check_hip(hipStreamSynchronize(stream), tag);
            };
            run_stream_or_graph("launch graph/stream r0");
            auto g_fo0 = d_fo.readback_and_verify_guards("graph_fo");
            auto g_fht0 = d_fht.readback_and_verify_guards("graph_fht");
            auto g_dq0 = d_dq.readback_and_verify_guards("graph_dq");
            auto g_dk0 = d_dk.readback_and_verify_guards("graph_dk");
            auto g_dv0 = d_dv.readback_and_verify_guards("graph_dv");
            auto g_dg0 = d_dg.readback_and_verify_guards("graph_dg");
            auto g_db0 = d_db.readback_and_verify_guards("graph_db");
            auto g_dh0 = d_dh0.readback_and_verify_guards("graph_dh0");
            auto g_deco0 = d_deco.readback_and_verify_guards("graph_deco");
            auto g_decnst0 = d_decnst.readback_and_verify_guards("graph_decnst");
            if (repeats >= 2) {
                d_fo.poison_payload(); d_fht.poison_payload(); d_cp.poison_payload(); d_fws.poison_payload();
                d_dq.poison_payload(); d_dk.poison_payload(); d_dv.poison_payload();
                d_dg.poison_payload(); d_db.poison_payload(); d_dh0.poison_payload(); d_bws.poison_payload();
                d_deco.poison_payload(); d_decnst.poison_payload();
                run_stream_or_graph("launch graph/stream r1");
                check(g_fo0 == d_fo.readback_and_verify_guards("graph_fo_r1") &&
                      g_fht0 == d_fht.readback_and_verify_guards("graph_fht_r1") &&
                      g_dq0 == d_dq.readback_and_verify_guards("graph_dq_r1") &&
                      g_dk0 == d_dk.readback_and_verify_guards("graph_dk_r1") &&
                      g_dv0 == d_dv.readback_and_verify_guards("graph_dv_r1") &&
                      g_dg0 == d_dg.readback_and_verify_guards("graph_dg_r1") &&
                      g_db0 == d_db.readback_and_verify_guards("graph_db_r1") &&
                      g_dh0 == d_dh0.readback_and_verify_guards("graph_dh0_r1") &&
                      g_deco0 == d_deco.readback_and_verify_guards("graph_deco_r1") &&
                      g_decnst0 == d_decnst.readback_and_verify_guards("graph_decnst_r1"),
                      "HIP Graph / async stream repeat=2 bit-exact across all 10 outputs");
            }
            if (graph_exec != nullptr) {
                check_hip(hipGraphExecDestroy(graph_exec), "destroy graph_exec");
            }
            check_hip(hipGraphDestroy(graph), "destroy graph");
            check_hip(hipStreamDestroy(stream), "destroy stream");

            const double eo = rel_l2_bf16(g_fo0, ref_o), eq = rel_l2_bf16(g_dq0, ref_dq);
            const double ek = rel_l2_bf16(g_dk0, ref_dk), ev = rel_l2_bf16(g_dv0, ref_dv);
            const double eg = rel_l2_fp32(g_dg0, ref_dg), eb = rel_l2_fp32(g_db0, ref_db);
            const double edec = rel_l2_bf16(g_deco0, ref_deco);
            check(eo <= 0.02 && rel_l2_fp32(g_fht0, ref_ht) <= 0.02 &&
                  eq <= 0.02 && ek <= 0.02 && ev <= 0.02 && eg <= 0.02 && eb <= 0.02 &&
                  rel_l2_fp32(g_dh0, ref_dh0) <= 0.02 &&
                  edec <= 0.02 && rel_l2_fp32(g_decnst0, ref_decnst) <= 0.02,
                  "HIP Graph Capture + async stream matches FP64 oracle across Auto-CP + L2Norm + Decode");
            std::printf("[PASS] %-28s nodes=%zu(memcpy=0) o=%.4f dq=%.4f dk=%.4f dv=%.4f dec_o=%.4f\n",
                        "reg_hip_graph_capture_cp", num_nodes, eo, eq, ek, ev, edec);
        }
    }

    // 12. Multi-seq varlen S=2 non-32 padded [0, 500, 1017] in T=1056 (l2 x vk x V128/V64_16w)
    if (subcase < 0 || subcase == 12) {
        run_padded_varlen_one("varlen_s2_1017_v128_vk1_l2",  {500, 517}, 1056, 2, 4, 1,  8, 0, true,  false, 9801u, true, true);
        run_padded_varlen_one("varlen_s2_1017_v64_vk0_nol2", {500, 517}, 1056, 2, 4, 0, 16, 0, false, false, 9802u, true, true);
    }

    // 13. Single-seq non-32 varlen T=1000 & T=542 (packed + padded, l2 in {0,1}, vk in {0,1})
    if (subcase < 0 || subcase == 13) {
        run_padded_varlen_one("varlen_s1_1000_v64_vk1_l2",   {1000}, 1000, 4, 8, 1, 16, 1, true,  false, 9811u, true, true);
        run_padded_varlen_one("varlen_s1_1000_v32_vk0_nol2", {1000}, 1024, 4, 8, 0, 32, 1, false, false, 9812u, false, false);
        run_padded_varlen_one("varlen_s1_542_v64_vk1_l2",    {542},   542, 4, 8, 1, 16, 1, true,  false, 9813u, true, true);
        run_padded_varlen_one("varlen_s1_542_v128_vk0_nol2", {542},   560, 4, 8, 0,  8, 1, false, false, 9814u, false, false);
    }

    // 14. Multi-seq varlen S=4 Qwen-tail [0, 542, 1084, 1626, 2168] across V32, V64_16w, V64_8w, V128
    if (subcase < 0 || subcase == 14) {
        run_padded_varlen_one("varlen_s4_2168_v32_vk1_l2",    {542, 542, 542, 542}, 2168, 2, 4, 1, 64, 0, true,  false, 9821u, false, false);
        run_padded_varlen_one("varlen_s4_2168_v64_16w_vk0",   {542, 542, 542, 542}, 2200, 2, 4, 0, 32, 0, false, false, 9822u, false, false);
        run_padded_varlen_one("varlen_s4_2168_v64_8w_vk1_l2", {542, 542, 542, 542}, 2168, 2, 4, 1, 12, 0, true,  false, 9823u, true,  true);
        run_padded_varlen_one("varlen_s4_2168_v128_vk0_l2",   {542, 542, 542, 542}, 2200, 2, 4, 0, 16, 0, true,  false, 9824u, false, false);
    }

    // 15. Empty sequences in varlen + non-zero cu[0] padded varlen
    if (subcase < 0 || subcase == 15) {
        run_padded_varlen_one("varlen_empty_head_v128",    {0, 45},     64, 2, 4, 1,  8, 0, true,  false, 9831u, false, false);
        run_padded_varlen_one("varlen_empty_tail_v32",     {45, 0},     64, 2, 4, 0, 32, 0, false, false, 9832u, false, false);
        run_padded_varlen_one("varlen_empty_mid_v64_16w",  {37, 0, 51},100, 2, 4, 1, 24, 0, true,  false, 9833u, false, false);

        // Non-zero cu[0]: cu = {7, 45, 110} in alloc_tokens = 128 across V64_16w, V32, V128
        for (int pblocks : {16, 32, 8}) {
            const int alloc_tokens = 128, hq = 2, hv = 4, seq = 2, vk = (pblocks == 32 ? 0 : 1);
            const bool use_l2 = (pblocks != 8);
            const std::vector<std::int64_t> cu{7, 45, 110}, co{0, 2, 5};
            const int chunks = static_cast<int>(co.back());
            const float eps = 1.0e-6F;
            const double eff_scale = 0.08838834764831845;
            const std::uint16_t bf16_nan = 0x7FC1u;
            const float f32_nan = std::numeric_limits<float>::quiet_NaN();
            std::mt19937 rng(9840u + static_cast<unsigned>(pblocks));
            std::uniform_real_distribution<float> qkdist(-0.08F, 0.08F), vdist(-0.2F, 0.2F),
                hdist(-0.05F, 0.05F), gdist(-0.08F, -0.005F), bdist(0.15F, 0.45F);
            std::vector<std::uint16_t> h_q(size_t(alloc_tokens) * hq * 128, bf16_nan);
            std::vector<std::uint16_t> h_k(size_t(alloc_tokens) * hq * 128, bf16_nan);
            std::vector<std::uint16_t> h_v(size_t(alloc_tokens) * hv * 128, bf16_nan);
            std::vector<std::uint16_t> h_do(size_t(alloc_tokens) * hv * 128, bf16_nan);
            std::vector<float> h_g(size_t(alloc_tokens) * hv, f32_nan), h_b(size_t(alloc_tokens) * hv, f32_nan);
            std::vector<float> h_h0(size_t(seq) * hv * 16384), h_dht(size_t(seq) * hv * 16384);
            for (int t = 7; t < 110; ++t) {
                for (int i = 0; i < hq * 128; ++i) {
                    h_q[size_t(t) * hq * 128 + i] = f32_to_bf16_rne(qkdist(rng));
                    h_k[size_t(t) * hq * 128 + i] = f32_to_bf16_rne(qkdist(rng));
                }
                for (int i = 0; i < hv * 128; ++i) {
                    h_v[size_t(t) * hv * 128 + i] = f32_to_bf16_rne(vdist(rng));
                    h_do[size_t(t) * hv * 128 + i] = f32_to_bf16_rne(vdist(rng));
                }
                for (int i = 0; i < hv; ++i) {
                    h_g[size_t(t) * hv + i] = gdist(rng);
                    h_b[size_t(t) * hv + i] = bdist(rng);
                }
            }
            for (auto& x : h_h0) x = hdist(rng);
            for (auto& x : h_dht) x = hdist(rng);

            std::vector<std::uint16_t> q_in = h_q, k_in = h_k;
            std::vector<double> q_rstd(size_t(alloc_tokens) * hq, 0.0), k_rstd(size_t(alloc_tokens) * hq, 0.0);
            std::vector<double> q_yf64(size_t(alloc_tokens) * hq * 128, 0.0), k_yf64(size_t(alloc_tokens) * hq * 128, 0.0);
            if (use_l2) {
                std::vector<std::uint16_t> q_sub(h_q.begin() + 7 * hq * 128, h_q.begin() + 110 * hq * 128);
                std::vector<std::uint16_t> k_sub(h_k.begin() + 7 * hq * 128, h_k.begin() + 110 * hq * 128);
                std::vector<std::uint16_t> qn_sub, kn_sub;
                std::vector<double> qr_sub, kr_sub, qy_sub, ky_sub;
                cpu_l2norm_fwd_bf16(q_sub, static_cast<double>(eps), qn_sub, qr_sub, qy_sub);
                cpu_l2norm_fwd_bf16(k_sub, static_cast<double>(eps), kn_sub, kr_sub, ky_sub);
                std::copy(qn_sub.begin(), qn_sub.end(), q_in.begin() + 7 * hq * 128);
                std::copy(kn_sub.begin(), kn_sub.end(), k_in.begin() + 7 * hq * 128);
                std::copy(qr_sub.begin(), qr_sub.end(), q_rstd.begin() + 7 * hq);
                std::copy(kr_sub.begin(), kr_sub.end(), k_rstd.begin() + 7 * hq);
                std::copy(qy_sub.begin(), qy_sub.end(), q_yf64.begin() + 7 * hq * 128);
                std::copy(ky_sub.begin(), ky_sub.end(), k_yf64.begin() + 7 * hq * 128);
            }
            const gdn_token::Shape shape{hq, hv, seq, vk, alloc_tokens, chunks, eff_scale};
            std::vector<double> ref_a, ref_g, ref_o, ref_h, ref_ht;
            gdn_token::cpu_forward_all(shape, q_in.data(), k_in.data(), h_v.data(), h_b.data(), h_g.data(),
                                       h_h0.data(), cu.data(), co.data(), ref_a, ref_g, ref_o, ref_h, ref_ht);
            std::vector<double> ref_dq_n, ref_dk_n, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh;
            gdn_token::cpu_backward_all(shape, q_in.data(), k_in.data(), h_v.data(), h_do.data(), h_b.data(), h_g.data(),
                                        h_h0.data(), h_dht.data(), cu.data(), co.data(),
                                        ref_dq_n, ref_dk_n, ref_dv, ref_db, ref_dg, ref_dh0, ref_ba, ref_bg, ref_bh);
            std::vector<double> ref_dq = ref_dq_n, ref_dk = ref_dk_n;
            if (use_l2) {
                cpu_l2norm_bwd_f64(q_yf64, q_rstd, ref_dq_n, ref_dq);
                cpu_l2norm_bwd_f64(k_yf64, k_rstd, ref_dk_n, ref_dk);
            }

            GuardedDevBuf d_q, d_k, d_v, d_do, d_g, d_b, d_h0, d_dht, d_cu;
            GuardedDevBuf d_fo, d_fht, d_fws, d_dq, d_dk, d_dv, d_dg, d_db, d_dh0, d_bws;
            d_q.allocate(h_q.size() * 2, h_q.data()); d_k.allocate(h_k.size() * 2, h_k.data());
            d_v.allocate(h_v.size() * 2, h_v.data()); d_do.allocate(h_do.size() * 2, h_do.data());
            d_g.allocate(h_g.size() * 4, h_g.data()); d_b.allocate(h_b.size() * 4, h_b.data());
            d_h0.allocate(h_h0.size() * 4, h_h0.data()); d_dht.allocate(h_dht.size() * 4, h_dht.data());
            d_cu.allocate(cu.size() * 8, cu.data());
            std::vector<std::uint16_t> init_vo(size_t(alloc_tokens) * hv * 128, bf16_nan);
            std::vector<std::uint16_t> init_qk(size_t(alloc_tokens) * hq * 128, bf16_nan);
            std::vector<float> init_gb(size_t(alloc_tokens) * hv, f32_nan);
            d_fo.allocate(init_vo.size() * 2, init_vo.data()); d_fht.allocate(ref_ht.size() * 4);
            d_dq.allocate(init_qk.size() * 2, init_qk.data()); d_dk.allocate(init_qk.size() * 2, init_qk.data());
            d_dv.allocate(init_vo.size() * 2, init_vo.data());
            d_dg.allocate(init_gb.size() * 4, init_gb.data()); d_db.allocate(init_gb.size() * 4, init_gb.data());
            d_dh0.allocate(ref_dh0.size() * 4);

            FlashQlaFwdExParams fex{};
            flash_qla_fwd_ex_params_init(&fex);
            fex.base.q_ptr = d_q.ptr(); fex.base.k_ptr = d_k.ptr(); fex.base.v_ptr = d_v.ptr();
            fex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
            fex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
            fex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
            fex.base.cu_seqlens_ptr = static_cast<const std::int64_t*>(d_cu.ptr());
            fex.base.o_ptr = d_fo.ptr(); fex.base.ht_ptr = static_cast<float*>(d_fht.ptr());
            fex.base.batch_size = 1; fex.base.num_tokens = alloc_tokens; fex.base.num_sequences = seq;
            fex.base.num_query_heads = hq; fex.base.num_value_heads = hv; fex.base.total_chunks = chunks;
            fex.base.is_varlen = 1; fex.base.state_v_first = vk; fex.base.persistent_blocks = pblocks;
            fex.use_qk_l2norm = use_l2 ? 1 : 0; fex.l2norm_eps = eps;
            const size_t fws = flash_qla_fwd_ex_workspace_bytes(&fex);
            if (fws > 0) { d_fws.allocate(fws); check(flash_qla_fwd_ex_bind_workspace(&fex, d_fws.ptr(), fws) == FLASH_QLA_STATUS_SUCCESS, "bind nzcu fex"); }
            check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run nzcu fex");
            check_hip(hipDeviceSynchronize(), "sync nzcu fex");
            auto raw_fo = d_fo.readback_and_verify_guards("nzcu_fo");
            auto raw_fht = d_fht.readback_and_verify_guards("nzcu_fht");

            FlashQlaBwdExParams bex{};
            flash_qla_bwd_ex_params_init(&bex);
            bex.base.q_ptr = d_q.ptr(); bex.base.k_ptr = d_k.ptr(); bex.base.v_ptr = d_v.ptr();
            bex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
            bex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
            bex.base.dout_ptr = d_do.ptr();
            bex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
            bex.base.dht_ptr = static_cast<const float*>(d_dht.ptr());
            bex.base.cu_seqlens_ptr = static_cast<const std::int64_t*>(d_cu.ptr());
            bex.base.dq_ptr = d_dq.ptr(); bex.base.dk_ptr = d_dk.ptr(); bex.base.dv_ptr = d_dv.ptr();
            bex.base.dg_ptr = static_cast<float*>(d_dg.ptr()); bex.base.dbeta_ptr = static_cast<float*>(d_db.ptr());
            bex.base.dh0_ptr = static_cast<float*>(d_dh0.ptr());
            bex.base.batch_size = 1; bex.base.num_tokens = alloc_tokens; bex.base.num_sequences = seq;
            bex.base.num_query_heads = hq; bex.base.num_value_heads = hv; bex.base.total_chunks = chunks;
            bex.base.is_varlen = 1; bex.base.state_v_first = vk;
            bex.base.has_initial_state = 1; bex.base.has_dht = 1; bex.base.persistent_blocks = pblocks;
            bex.use_qk_l2norm = use_l2 ? 1 : 0; bex.l2norm_eps = eps;
            const size_t bws = flash_qla_bwd_ex_workspace_bytes(&bex);
            d_bws.allocate(bws);
            check(flash_qla_bwd_ex_bind_workspace(&bex, d_bws.ptr(), bws) == FLASH_QLA_STATUS_SUCCESS, "bind nzcu bex");
            check(flash_qla_bwd_ex(&bex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run nzcu bex");
            check_hip(hipDeviceSynchronize(), "sync nzcu bex");
            auto raw_dq = d_dq.readback_and_verify_guards("nzcu_dq");
            auto raw_dk = d_dk.readback_and_verify_guards("nzcu_dk");
            auto raw_dv = d_dv.readback_and_verify_guards("nzcu_dv");
            auto raw_dg = d_dg.readback_and_verify_guards("nzcu_dg");
            auto raw_db = d_db.readback_and_verify_guards("nzcu_db");
            auto raw_dh0 = d_dh0.readback_and_verify_guards("nzcu_dh0");

            auto slice_bf16 = [](const std::vector<unsigned char>& raw, size_t r0, size_t r1, size_t row_elems) {
                return std::vector<unsigned char>(raw.begin() + r0 * row_elems * 2, raw.begin() + r1 * row_elems * 2);
            };
            auto slice_f32 = [](const std::vector<unsigned char>& raw, size_t r0, size_t r1, size_t row_elems) {
                return std::vector<unsigned char>(raw.begin() + r0 * row_elems * 4, raw.begin() + r1 * row_elems * 4);
            };
            auto slice_ref = [](const std::vector<double>& ref, size_t r0, size_t r1, size_t row_elems) {
                return std::vector<double>(ref.begin() + r0 * row_elems, ref.begin() + r1 * row_elems);
            };
            auto check_zero_pad_bf16 = [&](const std::vector<unsigned char>& raw, size_t row_elems, const char* nm) {
                for (size_t t = 0; t < size_t(alloc_tokens); ++t) {
                    if (t >= 7 && t < 110) continue;
                    for (size_t c = 0; c < row_elems; ++c) {
                        std::uint16_t u = 0;
                        std::memcpy(&u, raw.data() + (t * row_elems + c) * 2, 2);
                        check(u == 0u, (std::string("nzcu padded bf16 non-zero in ") + nm).c_str());
                    }
                }
            };
            auto check_zero_pad_f32 = [&](const std::vector<unsigned char>& raw, size_t row_elems, const char* nm) {
                for (size_t t = 0; t < size_t(alloc_tokens); ++t) {
                    if (t >= 7 && t < 110) continue;
                    for (size_t c = 0; c < row_elems; ++c) {
                        float f = 0.0F;
                        std::memcpy(&f, raw.data() + (t * row_elems + c) * 4, 4);
                        check(std::isfinite(f) && f == 0.0F, (std::string("nzcu padded f32 non-zero in ") + nm).c_str());
                    }
                }
            };
            check_zero_pad_bf16(raw_fo, size_t(hv) * 128, "o");
            check_zero_pad_bf16(raw_dq, size_t(hq) * 128, "dq");
            check_zero_pad_bf16(raw_dk, size_t(hq) * 128, "dk");
            check_zero_pad_bf16(raw_dv, size_t(hv) * 128, "dv");
            check_zero_pad_f32(raw_dg, size_t(hv), "dg");
            check_zero_pad_f32(raw_db, size_t(hv), "db");
            const double eo = rel_l2_bf16(slice_bf16(raw_fo, 7, 110, size_t(hv) * 128), slice_ref(ref_o, 7, 110, size_t(hv) * 128));
            const double eht = rel_l2_fp32(raw_fht, ref_ht);
            const double eq = rel_l2_bf16(slice_bf16(raw_dq, 7, 110, size_t(hq) * 128), slice_ref(ref_dq, 7, 110, size_t(hq) * 128));
            const double ek = rel_l2_bf16(slice_bf16(raw_dk, 7, 110, size_t(hq) * 128), slice_ref(ref_dk, 7, 110, size_t(hq) * 128));
            const double ev = rel_l2_bf16(slice_bf16(raw_dv, 7, 110, size_t(hv) * 128), slice_ref(ref_dv, 7, 110, size_t(hv) * 128));
            const double eg = rel_l2_fp32(slice_f32(raw_dg, 7, 110, size_t(hv)), slice_ref(ref_dg, 7, 110, size_t(hv)));
            const double eb = rel_l2_fp32(slice_f32(raw_db, 7, 110, size_t(hv)), slice_ref(ref_db, 7, 110, size_t(hv)));
            const double eh = rel_l2_fp32(raw_dh0, ref_dh0);
            check(eo <= 0.02 && eht <= 0.02 && eq <= 0.02 && ek <= 0.02 &&
                  ev <= 0.02 && eg <= 0.02 && eb <= 0.02 && eh <= 0.02,
                  "varlen_nzcu_7_45_110 rel_l2 > 0.02");
            std::printf("[PASS] varlen_nzcu_pb%-2d             o=%.4f ht=%.4f dq=%.4f dk=%.4f dv=%.4f db=%.4f dg=%.4f dh0=%.4f\n",
                        pblocks, eo, eht, eq, ek, ev, eb, eg, eh);
        }
    }

    // 16. Qwen3.5 full-head (Hq=16, Hv=32, vk=1, l2=1) FWD FP64-oracle check on S=1 T=542, S=2 T=1017 pad, S=4 T=2168
    if (subcase < 0 || subcase == 16) {
        auto run_qwen_fwd_oracle = [&](const char* label, const std::vector<int>& lengths,
                                       int alloc_tokens, int pblocks, std::uint32_t seed) {
            const int hq = 16, hv = 32, vk = 1, seq = static_cast<int>(lengths.size());
            std::vector<std::int64_t> cu{0}, co{0};
            for (int n : lengths) { cu.push_back(cu.back() + n); co.push_back(co.back() + (n + 31) / 32); }
            const int valid_tok = static_cast<int>(cu.back());
            const int chunks = static_cast<int>(co.back());
            const float eps = 1.0e-6F;
            const double eff_scale = 0.08838834764831845;
            const std::uint16_t bf16_nan = 0x7FC1u;
            const float f32_nan = std::numeric_limits<float>::quiet_NaN();
            std::mt19937 rng(seed);
            std::uniform_real_distribution<float> qkdist(-0.08F, 0.08F), vdist(-0.2F, 0.2F),
                hdist(-0.05F, 0.05F), gdist(-0.08F, -0.005F), bdist(0.15F, 0.45F);
            std::vector<std::uint16_t> h_q(size_t(alloc_tokens) * hq * 128, bf16_nan);
            std::vector<std::uint16_t> h_k(size_t(alloc_tokens) * hq * 128, bf16_nan);
            std::vector<std::uint16_t> h_v(size_t(alloc_tokens) * hv * 128, bf16_nan);
            std::vector<float> h_g(size_t(alloc_tokens) * hv, f32_nan), h_b(size_t(alloc_tokens) * hv, f32_nan);
            std::vector<float> h_h0(size_t(seq) * hv * 16384);
            for (size_t i = 0; i < size_t(valid_tok) * hq * 128; ++i) {
                h_q[i] = f32_to_bf16_rne(qkdist(rng));
                h_k[i] = f32_to_bf16_rne(qkdist(rng));
            }
            for (size_t i = 0; i < size_t(valid_tok) * hv * 128; ++i) h_v[i] = f32_to_bf16_rne(vdist(rng));
            for (size_t i = 0; i < size_t(valid_tok) * hv; ++i) { h_g[i] = gdist(rng); h_b[i] = bdist(rng); }
            for (auto& x : h_h0) x = hdist(rng);

            std::vector<std::uint16_t> q_valid(h_q.begin(), h_q.begin() + size_t(valid_tok) * hq * 128);
            std::vector<std::uint16_t> k_valid(h_k.begin(), h_k.begin() + size_t(valid_tok) * hq * 128);
            std::vector<std::uint16_t> q_in, k_in;
            std::vector<double> q_rstd, k_rstd, q_yf64, k_yf64;
            cpu_l2norm_fwd_bf16(q_valid, static_cast<double>(eps), q_in, q_rstd, q_yf64);
            cpu_l2norm_fwd_bf16(k_valid, static_cast<double>(eps), k_in, k_rstd, k_yf64);

            const gdn_token::Shape shape{hq, hv, seq, vk, valid_tok, chunks, eff_scale};
            std::vector<double> ref_a, ref_g, ref_o, ref_h, ref_ht;
            gdn_token::cpu_forward_all(shape, q_in.data(), k_in.data(), h_v.data(), h_b.data(), h_g.data(),
                                       h_h0.data(), cu.data(), co.data(), ref_a, ref_g, ref_o, ref_h, ref_ht);

            std::vector<std::uint16_t> init_o(size_t(alloc_tokens) * hv * 128, bf16_nan);
            std::vector<float> init_ht(ref_ht.size(), f32_nan);
            GuardedDevBuf d_q, d_k, d_v, d_g, d_b, d_h0, d_cu, d_fo, d_fht, d_fws;
            d_q.allocate(h_q.size() * 2, h_q.data()); d_k.allocate(h_k.size() * 2, h_k.data());
            d_v.allocate(h_v.size() * 2, h_v.data());
            d_g.allocate(h_g.size() * 4, h_g.data()); d_b.allocate(h_b.size() * 4, h_b.data());
            d_h0.allocate(h_h0.size() * 4, h_h0.data()); d_cu.allocate(cu.size() * 8, cu.data());
            d_fo.allocate(init_o.size() * 2, init_o.data()); d_fht.allocate(init_ht.size() * 4, init_ht.data());

            FlashQlaFwdExParams fex{};
            flash_qla_fwd_ex_params_init(&fex);
            fex.base.q_ptr = d_q.ptr(); fex.base.k_ptr = d_k.ptr(); fex.base.v_ptr = d_v.ptr();
            fex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
            fex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
            fex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
            fex.base.cu_seqlens_ptr = static_cast<const std::int64_t*>(d_cu.ptr());
            fex.base.o_ptr = d_fo.ptr(); fex.base.ht_ptr = static_cast<float*>(d_fht.ptr());
            fex.base.batch_size = 1; fex.base.num_tokens = alloc_tokens; fex.base.num_sequences = seq;
            fex.base.num_query_heads = hq; fex.base.num_value_heads = hv; fex.base.total_chunks = chunks;
            fex.base.is_varlen = 1; fex.base.state_v_first = vk; fex.base.persistent_blocks = pblocks;
            fex.base.auto_cp = 1; fex.use_qk_l2norm = 1; fex.l2norm_eps = eps;
            const size_t fws = flash_qla_fwd_ex_workspace_bytes(&fex);
            if (fws > 0) { d_fws.allocate(fws); check(flash_qla_fwd_ex_bind_workspace(&fex, d_fws.ptr(), fws) == FLASH_QLA_STATUS_SUCCESS, "bind qwen fex"); }
            check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run qwen fex");
            check_hip(hipDeviceSynchronize(), "sync qwen fex");
            auto raw_fo = d_fo.readback_and_verify_guards("qwen_fo");
            auto raw_fht = d_fht.readback_and_verify_guards("qwen_fht");
            if (repeats >= 2) {
                d_fo.poison_payload(); d_fht.poison_payload();
                if (fws > 0) d_fws.poison_payload();
                check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run qwen fex r1");
                check_hip(hipDeviceSynchronize(), "sync qwen fex r1");
                check(raw_fo == d_fo.readback_and_verify_guards("qwen_fo_r1"), "qwen fwd repeat2 o");
                check(raw_fht == d_fht.readback_and_verify_guards("qwen_fht_r1"), "qwen fwd repeat2 ht");
            }
            for (size_t i = ref_o.size(); i < raw_fo.size() / 2; ++i) {
                std::uint16_t u = 0; std::memcpy(&u, raw_fo.data() + 2 * i, 2);
                check(u == 0u, (std::string(label) + ": padded bf16 non-zero in o").c_str());
            }
            std::vector<unsigned char> v_fo(raw_fo.begin(), raw_fo.begin() + ref_o.size() * 2);
            const double eo = rel_l2_bf16(v_fo, ref_o);
            const double eht = rel_l2_fp32(raw_fht, ref_ht);
            check(eo <= 0.02 && eht <= 0.02, (std::string(label) + ": rel_l2 > 0.02").c_str());
            std::printf("[PASS] %-28s o=%.4f ht=%.4f\n", label, eo, eht);
        };
        run_qwen_fwd_oracle("qwen_fwd_s1_t542_pb96",      {542},                542,  96, 9851u);
        run_qwen_fwd_oracle("qwen_fwd_s2_t1017_pad_pb96", {500, 517},          1056,  96, 9852u);
        run_qwen_fwd_oracle("qwen_fwd_s4_t2168_pb96",     {542, 542, 542, 542},2168,  96, 9853u);
        run_qwen_fwd_oracle("qwen_fwd_s4_t2168_lvl_pb48", {542, 542, 542, 542},2168,  48, 9854u);
        run_qwen_fwd_oracle("qwen_fwd_s4_mismatch_pb48",  {500, 550, 542, 542},2168,  48, 9855u);

        // Guarded empty 1-seq padded varlen under Auto-CP (cu={0, 0}, num_tokens=512, total_chunks=16, pb=2)
        {
            const int alloc_tokens = 512, chunks = 16, hq = 1, hv = 4, vk = 1, pblocks = 2;
            const std::vector<std::int64_t> cu{0, 0};
            std::vector<std::uint16_t> h_q(size_t(alloc_tokens) * hq * 128, 0x7FC1u);
            std::vector<std::uint16_t> h_k(size_t(alloc_tokens) * hq * 128, 0x7FC1u);
            std::vector<std::uint16_t> h_v(size_t(alloc_tokens) * hv * 128, 0x7FC1u);
            std::vector<float> h_g(size_t(alloc_tokens) * hv, std::numeric_limits<float>::quiet_NaN());
            std::vector<float> h_b(size_t(alloc_tokens) * hv, std::numeric_limits<float>::quiet_NaN());
            std::mt19937 rng(9856u);
            std::uniform_real_distribution<float> hdist(-0.05F, 0.05F);
            std::vector<float> h_h0(size_t(hv) * 16384);
            for (auto& x : h_h0) x = hdist(rng);
            std::vector<double> ref_ht(h_h0.begin(), h_h0.end());
            GuardedDevBuf d_q, d_k, d_v, d_g, d_b, d_h0, d_cu, d_fo, d_fht, d_fws;
            d_q.allocate(h_q.size() * 2, h_q.data()); d_k.allocate(h_k.size() * 2, h_k.data());
            d_v.allocate(h_v.size() * 2, h_v.data());
            d_g.allocate(h_g.size() * 4, h_g.data()); d_b.allocate(h_b.size() * 4, h_b.data());
            d_h0.allocate(h_h0.size() * 4, h_h0.data()); d_cu.allocate(cu.size() * 8, cu.data());
            d_fo.allocate(size_t(alloc_tokens) * hv * 128 * 2);
            d_fht.allocate(h_h0.size() * 4);
            FlashQlaFwdExParams fex{};
            flash_qla_fwd_ex_params_init(&fex);
            fex.base.q_ptr = d_q.ptr(); fex.base.k_ptr = d_k.ptr(); fex.base.v_ptr = d_v.ptr();
            fex.base.raw_g_ptr = static_cast<const float*>(d_g.ptr());
            fex.base.beta_ptr = static_cast<const float*>(d_b.ptr());
            fex.base.initial_state_ptr = static_cast<const float*>(d_h0.ptr());
            fex.base.cu_seqlens_ptr = static_cast<const std::int64_t*>(d_cu.ptr());
            fex.base.o_ptr = d_fo.ptr(); fex.base.ht_ptr = static_cast<float*>(d_fht.ptr());
            fex.base.batch_size = 1; fex.base.num_tokens = alloc_tokens; fex.base.num_sequences = 1;
            fex.base.num_query_heads = hq; fex.base.num_value_heads = hv; fex.base.total_chunks = chunks;
            fex.base.is_varlen = 1; fex.base.state_v_first = vk; fex.base.persistent_blocks = pblocks;
            fex.base.auto_cp = 1; fex.use_qk_l2norm = 1; fex.l2norm_eps = 1.0e-6F;
            const size_t fws = flash_qla_fwd_ex_workspace_bytes(&fex);
            if (fws > 0) { d_fws.allocate(fws); check(flash_qla_fwd_ex_bind_workspace(&fex, d_fws.ptr(), fws) == FLASH_QLA_STATUS_SUCCESS, "bind empty_pad fex"); }
            check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run empty_pad fex");
            check_hip(hipDeviceSynchronize(), "sync empty_pad fex");
            auto raw_fo = d_fo.readback_and_verify_guards("empty_pad_fo");
            auto raw_fht = d_fht.readback_and_verify_guards("empty_pad_fht");
            if (repeats >= 2) {
                d_fo.poison_payload(); d_fht.poison_payload();
                if (fws > 0) d_fws.poison_payload();
                check(flash_qla_fwd_ex(&fex, nullptr) == FLASH_QLA_STATUS_SUCCESS, "run empty_pad fex r1");
                check_hip(hipDeviceSynchronize(), "sync empty_pad fex r1");
                check(raw_fo == d_fo.readback_and_verify_guards("empty_pad_fo_r1"), "empty_pad repeat2 o");
                check(raw_fht == d_fht.readback_and_verify_guards("empty_pad_fht_r1"), "empty_pad repeat2 ht");
            }
            for (size_t i = 0; i < raw_fo.size() / 2; ++i) {
                std::uint16_t u = 0; std::memcpy(&u, raw_fo.data() + 2 * i, 2);
                check(u == 0u, "empty_pad_autocp: padded bf16 non-zero in o");
            }
            const double eht = rel_l2_fp32(raw_fht, ref_ht);
            check(eht <= 1e-6, "empty_pad_autocp: ht mismatch");
            std::printf("[PASS] %-28s o=0(zeroed) ht=%.6f\n", "varlen_s1_empty_pad_autocp", eht);
        }
    }
}

std::size_t official_sm100_cp_segments(int b, int t, int hv, bool is_bwd) {
    // Exact formula from official flashQLA cp_context.py (_calc_cp_seqs on SM100, 148 SMs, chunk_size=64).
    if (b > 1 || t <= 0 || hv <= 0) return 0u;
    const int num_chunks = (t + 63) / 64;
    const double raw = std::sqrt(double(hv) * double(num_chunks) / 148.0) * 3.0;
    const int exp2 = static_cast<int>(std::llround(std::log2(raw)));
    const int max_local_chunks = std::max(4, exp2 >= 0 ? (1 << exp2) : 1);
    const int cp_segs = (num_chunks > max_local_chunks)
        ? ((num_chunks + max_local_chunks - 1) / max_local_chunks)
        : 1;
    const bool use_cp = is_bwd
        ? (hv <= 56 && num_chunks >= 16)
        : ((hv <= 56 && num_chunks >= 256) || (hv <= 32 && num_chunks >= 192));
    return (use_cp && cp_segs > 1) ? static_cast<std::size_t>(cp_segs) : 0u;
}

std::size_t parent_53c039_bwd_ws_bytes(int b, int t, int hq, int hv, int pblocks) {
    // Reference baseline workspace formula for parent commit 53c039d1.
    auto al256 = [](std::size_t n) -> std::size_t { return n == 0 ? 0u : ((n + 255u) / 256u) * 256u; };
    const int c_per_seq = t >> 5;
    const std::size_t batches = static_cast<std::size_t>(b);
    const std::size_t tokens = static_cast<std::size_t>(t);
    const std::size_t value_heads = static_cast<std::size_t>(hv);
    const std::size_t chunks = batches * static_cast<std::size_t>(c_per_seq);
    const std::size_t owners = batches;
    constexpr std::size_t kLaunchDescBytes = 344u;

    std::size_t total =
        al256(batches * tokens * value_heads * 32u * 2u) +
        al256(batches * tokens * value_heads * sizeof(float)) +
        al256(chunks * value_heads * 2u * 32u * 128u * 2u) +
        al256(chunks * value_heads * 1280u * sizeof(float)) +
        al256(chunks * value_heads * 16384u * 2u) +
        al256(owners * value_heads * 16384u * sizeof(float)) +
        al256(owners * value_heads * 16384u * 2u);
    if (hq != hv) {
        total += 2u * al256(batches * tokens * value_heads * 128u * 2u);
    }

    int best_k = 1;
    if (b > 0 && c_per_seq >= 16 && hv > 0 && pblocks > 0) {
        const std::int64_t cus = pblocks;
        const std::int64_t o_raw = std::int64_t(b) * hv;
        const std::int64_t w_raw = (o_raw + cus - 1LL) / cus;
        double best_cost = double(w_raw) * double(c_per_seq) * 0.97;
        const std::int64_t seed_slots = 6LL * cus;
        const std::int64_t cap_k = std::min<std::int64_t>(
            16LL, std::max<std::int64_t>(2LL, (8LL * cus) / std::max<std::int64_t>(o_raw, 1LL)));
        const int max_k = std::min(c_per_seq / 8, static_cast<int>(cap_k));
        for (int k = 2; k <= max_k; ++k) {
            const std::int64_t o_seg = o_raw * k;
            const std::int64_t w_seg = (o_seg + cus - 1LL) / cus;
            const int c_seg_max = (c_per_seq + k - 1) / k;
            const int c_warm = std::min(c_per_seq - (c_per_seq / k), 14);
            const std::int64_t active_segs = std::int64_t(b) * (k - 1);
            const std::int64_t seed_wgs = 8LL * active_segs * hv;
            const std::int64_t w_seed = (seed_wgs + seed_slots - 1LL) / seed_slots;
            const double cost = 0.21 * double(w_seed) * double(c_warm) +
                                double(w_seg) * double(c_seg_max) + 2.6 + 0.50 * double(w_seg);
            if (cost < best_cost) {
                best_cost = cost;
                best_k = k;
            }
        }
    }
    std::size_t cp_h0 = 0u, cp_dht = 0u, cp_meta = 0u;
    std::size_t desc_bytes = 4u * kLaunchDescBytes;
    if (best_k >= 2 && pblocks > 0) {
        desc_bytes = 2u * kLaunchDescBytes;
        const std::size_t num_seg = std::size_t(b) * static_cast<std::size_t>(best_k);
        cp_h0 = num_seg * static_cast<std::size_t>(hv) * 16384u * sizeof(float);
        cp_dht = cp_h0;
        const std::size_t words64 =
            2u * (num_seg + 1u) + 3u * (static_cast<std::size_t>(b) + 1u) +
            ((static_cast<std::size_t>(b) + 2u) / 2u);
        cp_meta = words64 * sizeof(std::int64_t);
    }
    return total + al256(desc_bytes) + al256(cp_h0) + al256(cp_dht) + al256(cp_meta);
}

void run_vram_audit() {
    struct VramShape {
        const char* name;
        int b, t, hq, hv, layers;
    };
    static const VramShape kShapes[] = {
        {"Qwen3.5-397B/122B TP1 (16,64)", 1,  4096, 16, 64, 60},
        {"Qwen3.5-397B/122B TP1 (16,64)", 1,  8192, 16, 64, 60},
        {"Qwen3.5-397B/122B TP1 (16,64)", 1, 32768, 16, 64, 60},
        {"Qwen3.5-397B/122B TP1 (16,64)", 4,  8192, 16, 64, 60},
        {"Qwen3.5-27B TP1 GQA3  (16,48)", 1,  8192, 16, 48, 48},
        {"Qwen3.5-27B TP2 GQA3   (8,24)", 1, 32768,  8, 24, 48},
    };
    const double mib = 1.0 / double(1ULL << 20);
    const double gib = 1.0 / double(1ULL << 30);
    auto mock_ptr = [](std::size_t slot) -> unsigned char* {
        return reinterpret_cast<unsigned char*>((slot + 1u) << 30);
    };
    int dev_cus = 96;
    if (hipDeviceGetAttribute(&dev_cus, hipDeviceAttributeMultiprocessorCount, 0) != hipSuccess || dev_cus <= 0) {
        dev_cus = 96;
    }
    const int pblocks = std::min(96, dev_cus);

    // Same saved-intermediate tensor basis across implementations: A + g_cumsum + cp_cache / saved_h
    // (original caller inputs q, k, v, beta, h0 excluded equally on both sides).
    std::printf("\n=== Extra VRAM Audit Table A: Cross-Layer Saved Intermediates (A + g_cumsum + cp_cache / H) ===\n");
    std::printf("%-30s %-8s %11s %11s %11s %12s %12s %12s %13s\n",
                "Model (Hq,Hv)", "BxT", "Off_1L(MiB)", "Opt_AG(MiB)", "Opt_0S(MiB)", "Opt_Full(MiB)",
                "Off_NL(GiB)", "Opt_AG_NL(GiB)", "Opt_Full_NL(GiB)");
    for (const auto& s : kShapes) {
        const std::size_t bt_hv = std::size_t(s.b) * s.t * s.hv;
        const std::size_t chunks32 = std::size_t(s.b) * (s.t / 32);
        // Official flashQLA (SM100, C=64): A64 (128 B/tok/hv) + g64 (4 B/tok/hv) + cp_cache (only when SM100 CP active: B==1, Hv<=56)
        const std::size_t off_cp_segs = official_sm100_cp_segments(s.b, s.t, s.hv, /*is_bwd=*/false);
        const std::size_t off_cp_cache = off_cp_segs * static_cast<std::size_t>(s.hv) * (65536u + 32768u + 5u);
        const std::size_t off_1l = bt_hv * (128u + 4u) + off_cp_cache;
        const std::size_t opt_ag_1l = bt_hv * (64u + 4u);                        // A32 (64 B) + g32 (4 B) = 68 B/tok/hv
        const std::size_t opt_0s_1l = 0u;                                        // Recompute mode (a=g=h=nullptr)
        const std::size_t opt_full_1l = opt_ag_1l + chunks32 * s.hv * 32768u;    // A32 + g32 + H (1024 B/tok/hv)
        std::printf("%-30s %dx%-6d %11.2f %11.2f %11.2f %12.2f %9.2f(%dL) %9.2f(%dL) %10.2f(%dL)\n",
                    s.name, s.b, s.t,
                    double(off_1l) * mib, double(opt_ag_1l) * mib,
                    double(opt_0s_1l) * mib, double(opt_full_1l) * mib,
                    double(off_1l) * s.layers * gib, s.layers,
                    double(opt_ag_1l) * s.layers * gib, s.layers,
                    double(opt_full_1l) * s.layers * gib, s.layers);
    }

    std::printf("\n=== Extra VRAM Audit Table B: Single-Layer BWD Temporary Workspace Peak (MiB, device_CUs=%d, P=%d) ===\n",
                dev_cus, pblocks);
    std::printf("%-30s %-8s %11s %11s %11s %11s %11s\n",
                "Model (Hq,Hv)", "BxT", "Off_flashQLA", "Base_53c039", "Opt_Recomp", "Opt_AG_Ckpt", "Opt_FullCkpt");
    for (const auto& s : kShapes) {
        const std::size_t bt_hv = std::size_t(s.b) * s.t * s.hv;
        const std::size_t chunks32 = std::size_t(s.b) * (s.t / 32);
        FlashQlaBwdParams bp{};
        flash_qla_bwd_params_init(&bp);
        bp.q_ptr = mock_ptr(0); bp.k_ptr = mock_ptr(1); bp.v_ptr = mock_ptr(2);
        bp.raw_g_ptr = reinterpret_cast<const float*>(mock_ptr(3));
        bp.beta_ptr = reinterpret_cast<const float*>(mock_ptr(4));
        bp.dout_ptr = mock_ptr(5);
        bp.dq_ptr = mock_ptr(6); bp.dk_ptr = mock_ptr(7); bp.dv_ptr = mock_ptr(8);
        bp.dg_ptr = reinterpret_cast<float*>(mock_ptr(9));
        bp.dbeta_ptr = reinterpret_cast<float*>(mock_ptr(10));
        bp.dh0_ptr = nullptr;
        bp.batch_size = s.b; bp.num_tokens = s.t; bp.num_sequences = s.b;
        bp.num_query_heads = s.hq; bp.num_value_heads = s.hv;
        bp.total_chunks = static_cast<int>(chunks32);
        bp.is_varlen = 0; bp.state_v_first = 0;
        bp.has_initial_state = 0; bp.has_dht = 0;
        bp.persistent_blocks = pblocks; bp.scale = 0.088388346F; bp.auto_cp = 1;
        FlashQlaBwdCkpt ck_ag{nullptr, mock_ptr(11), reinterpret_cast<const float*>(mock_ptr(12))};
        FlashQlaBwdCkpt ck_full{mock_ptr(13), mock_ptr(11), reinterpret_cast<const float*>(mock_ptr(12))};

        const std::size_t ws_recomp = flash_qla_bwd_workspace_bytes(&bp);
        const std::size_t ws_ag     = flash_qla_bwd_workspace_bytes_with_ckpt(&bp, &ck_ag);
        const std::size_t ws_full   = flash_qla_bwd_workspace_bytes_with_ckpt(&bp, &ck_full);

        // Official flashQLA (SM100, C=64) live BWD temps during fused_gdr_bwd:
        // h64 (512 B/tok/hv) + (Hq < Hv ? dq_exp(256) + dk_exp(256) : 0) + dht/cp_dht + dh0/cp_dh0
        const std::size_t off_bwd_cp_segs = official_sm100_cp_segments(s.b, s.t, s.hv, /*is_bwd=*/true);
        const std::size_t eff_b = (off_bwd_cp_segs > 0u) ? off_bwd_cp_segs : static_cast<std::size_t>(s.b);
        const std::size_t off_bwd_ws = bt_hv * (512u + (s.hq < s.hv ? 512u : 0u)) +
                                       2u * eff_b * static_cast<std::size_t>(s.hv) * 65536u;
        const std::size_t base_53c_ws = parent_53c039_bwd_ws_bytes(s.b, s.t, s.hq, s.hv, pblocks);

        std::printf("%-30s %dx%-6d %11.2f %11.2f %11.2f %11.2f %11.2f\n",
                    s.name, s.b, s.t,
                    double(off_bwd_ws) * mib, double(base_53c_ws) * mib,
                    double(ws_recomp) * mib, double(ws_ag) * mib, double(ws_full) * mib);
    }
    std::printf("VRAM_AUDIT_OK\n");
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    bool api_only = false;
    bool self_test = false;
    bool decode_test = false;
    bool decode_paged_test = false;
    bool fwd_paged_test = false;
    bool gpu_blit_check = false;
    bool gpu_warmup_only = false;
    bool vram_audit = false;
    bool no_hip_event = false;
    int case_idx = -1;
    std::vector<int> case_list;
    int parity_sub = -1;
    int decode_row = -1;
    bool decode_qwen = false;
    int decode_vk = -1, decode_l2 = -1, decode_inplace = -1;
    int repeats = 2;
    std::string bench_arg;
    std::string bench_decode_arg;
    std::string bench_decode_paged_arg;
    std::string bench_select;
    std::string bench_row;
    std::string bench_op = "both";
    bool bwd_ckpt = false;
    double peak_override = 0.0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--api-check-only=1") api_only = true;
        else if (a == "--self-test=1") self_test = true;
        else if (a == "--decode-test=1") decode_test = true;
        else if (a == "--decode-paged-test=1") decode_paged_test = true;
        else if (a == "--fwd-paged-test=1") fwd_paged_test = true;
        else if (a == "--gpu-blit-check=1") gpu_blit_check = true;
        else if (a == "--gpu-warmup-only=1") gpu_warmup_only = true;
        else if (a == "--vram-audit=1") vram_audit = true;
        else if (a == "--no-hip-event=1") no_hip_event = true;
        else if (a == "--bwd-ckpt=1") bwd_ckpt = true;
        else if (a.rfind("--case=", 0) == 0) {
            case_list.clear();
            const std::string spec = a.substr(7);
            std::size_t pos = 0;
            while (pos < spec.size()) {
                const std::size_t comma = spec.find(',', pos);
                const std::string tok = (comma == std::string::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
                if (!tok.empty()) case_list.push_back(std::stoi(tok));
                if (comma == std::string::npos) break;
                pos = comma + 1u;
            }
            case_idx = case_list.empty() ? -1 : case_list.front();
        }
        else if (a.rfind("--parity-sub=", 0) == 0) parity_sub = std::stoi(a.substr(13));
        else if (a.rfind("--decode-row=", 0) == 0) decode_row = std::stoi(a.substr(13));
        else if (a == "--decode-suite=qwen") decode_qwen = true;
        else if (a.rfind("--decode-vk=", 0) == 0) decode_vk = std::stoi(a.substr(12));
        else if (a.rfind("--decode-l2norm=", 0) == 0) decode_l2 = std::stoi(a.substr(16));
        else if (a.rfind("--decode-inplace=", 0) == 0) decode_inplace = std::stoi(a.substr(17));
        else if (a.rfind("--repeat=", 0) == 0) repeats = std::max(1, std::stoi(a.substr(9)));
        else if (a.rfind("--bench-b200=", 0) == 0) bench_arg = a.substr(13);
        else if (a.rfind("--bench-decode=", 0) == 0) bench_decode_arg = a.substr(15);
        else if (a.rfind("--bench-decode-paged=", 0) == 0) bench_decode_paged_arg = a.substr(21);
        else if (a.rfind("--bench-select=", 0) == 0) bench_select = a.substr(15);
        else if (a.rfind("--bench-row=", 0) == 0) bench_row = a.substr(12);
        else if (a.rfind("--bench-op=", 0) == 0) bench_op = a.substr(11);
        else if (a.rfind("--peak-tflops=", 0) == 0) peak_override = std::stod(a.substr(14));
    }
    auto want_case = [&](int c) -> bool {
        if (case_list.empty() || (case_list.size() == 1u && case_list[0] < 0)) return true;
        return std::find(case_list.begin(), case_list.end(), c) != case_list.end();
    };
    if (gpu_warmup_only) {
        run_gpu_warmup_only();
        return 0;
    }
    if (want_case(0)) {
        run_api_checks();
    }
    if (vram_audit) {
        run_vram_audit();
        return 0;
    }
    if (api_only) return 0;
    if (gpu_blit_check) {
        run_gpu_blit_check(case_idx);
        return 0;
    }
    if (!bench_decode_arg.empty()) {
        int xcds = 0, warmup = 3, iters = 10;
        (void)std::sscanf(bench_decode_arg.c_str(), "%d:%d:%d", &xcds, &warmup, &iters);
        run_decode_bench(xcds, warmup, iters, no_hip_event, decode_row,
                         decode_qwen, decode_vk, decode_l2, decode_inplace);
        return 0;
    }
    if (!bench_decode_paged_arg.empty()) {
        int xcds = 0, warmup = 1, iters = 1, batch = 32, hq = 16, hv = 32, mode = 0;
        (void)std::sscanf(bench_decode_paged_arg.c_str(), "%d:%d:%d:%d:%d:%d:%d",
                          &xcds, &warmup, &iters, &batch, &hq, &hv, &mode);
        run_decode_paged_bench(xcds, warmup, iters, no_hip_event, batch, hq, hv, mode);
        return 0;
    }
    if (decode_paged_test) {
        int pid = 0;
        for (int gqa : {1, 2, 3, 4}) {
            for (int vk : {0, 1}) {
                for (int l2 : {0, 1}) {
                    for (bool ip : {false, true}) {
                        const int id = pid++;
                        if (!want_case(id)) continue;
                        const bool fg = (id % 3) != 0;
                        const bool ab32 = (id % 2) == 0;
                        const bool bbf16 = (id % 4) >= 2;
                        const bool idx32 = (id % 2) == 0;
                        const bool pack = (id % 2) == 1 || fg;
                        const int extra_hv = (id % 3 == 1) ? 2 : 0;
                        const int batch = (id % 2 == 0) ? 4 : 5;
                        const int hq = (gqa == 3) ? 4 : 2;
                        const int hv = hq * gqa;
                        const std::string lbl = "paged_m" + std::to_string(id) + "_gqa" + std::to_string(gqa);
                        run_decode_paged_case(
                            lbl.c_str(), batch, hq, hv, vk, l2 != 0, ip,
                            fg, ab32, bbf16, idx32, pack, extra_hv,
                            (id % 3 == 0 ? 2 : 0), 800u + static_cast<std::uint32_t>(id), repeats);
                    }
                }
            }
        }
        if (want_case(pid)) {
            run_decode_paged_case(
                "paged_m32_nullidx_defstride", 4, 2, 4, 1, true, true,
                true, false, true, true, false, 0, 0, 832u, repeats, true);
        }
        std::printf("DECODE_PAGED_TEST_OK\n");
        return 0;
    }
    if (fwd_paged_test) {
        int dev_cus = 48;
        if (hipDeviceGetAttribute(&dev_cus, hipDeviceAttributeMultiprocessorCount, 0) != hipSuccess || dev_cus <= 0) {
            dev_cus = 48;
        }
        const int pb = dev_cus;
        const bool hi_cu = (pb >= 64);
        // Cover every FWD dispatch family (V32, V64_16w, V64_8w, V128 Square, Level, Auto-CP,
        // non-Fast32 stride fallback, non-persistent, and flags 0/1/2/3).
        if (want_case(0))
            run_fwd_paged_case("fwd_paged_v32_varlen_i32_pad",
                               {64, 64}, hi_cu ? 4 : 2, hi_cu ? 8 : 4, 0, true, true, 3, true, true, 2 * 16384, pb, 0, 0, 901u, repeats);
        if (want_case(1))
            run_fwd_paged_case("fwd_paged_v64_16w_dense_vk0",
                               {128, 128}, hi_cu ? 4 : 2, hi_cu ? 16 : 8, 0, true, false, 3, false, false, 16384, pb, 0, 0, 902u, repeats);
        if (want_case(2))
            run_fwd_paged_case("fwd_paged_v64_16w_dense_vk1_nol2",
                               {128, 128}, hi_cu ? 4 : 2, hi_cu ? 16 : 8, 1, false, false, 3, false, false, 0, pb, 0, 0, 903u, repeats);
        if (want_case(3))
            run_fwd_paged_case("fwd_paged_v64_8w_varlen_pad",
                               {64, 32, 96, 64}, hi_cu ? 8 : 4, hi_cu ? 32 : 16, 0, true, true, 3, true, true, 16384, pb, 0, 0, 904u, repeats);
        if (want_case(4))
            run_fwd_paged_case("fwd_paged_v64_8w_h0_0_flags2",
                               {64, 64, 64, 64}, hi_cu ? 8 : 4, hi_cu ? 32 : 16, 0, true, true, 2, true, true, 0, pb, 0, 0, 905u, repeats,
                               false, false, true);
        if (want_case(5))
            run_fwd_paged_case("fwd_paged_v128_sq_flags3",
                               {96, 160}, hi_cu ? 16 : 8, hi_cu ? 48 : 24, 0, true, true, 3, true, true, 2 * 16384, pb, 0, 0, 906u, repeats);
        if (want_case(6))
            run_fwd_paged_case("fwd_paged_v128_sq_flags1_contight",
                               {96, 160}, hi_cu ? 16 : 8, hi_cu ? 48 : 24, 0, true, true, 1, true, true, 16384, pb, 0, 0, 907u, repeats,
                               false, true, false);
        if (want_case(7))
            run_fwd_paged_case("fwd_paged_v128_sq_flags2_h0_0",
                               {128, 128}, hi_cu ? 16 : 8, hi_cu ? 48 : 24, 1, true, true, 2, false, true, 0, pb, 0, 0, 908u, repeats,
                               false, false, false);
        if (want_case(8))
            run_fwd_paged_case("fwd_paged_v64_16w_level_flags3",
                               {4096}, hi_cu ? 16 : 8, hi_cu ? 64 : 32, 0, true, false, 3, true, false, 16384, pb, 0, 0, 909u, repeats);
        if (want_case(9))
            run_fwd_paged_case("fwd_paged_v128_level_flags2_h0_0",
                               {4096}, hi_cu ? 16 : 8, hi_cu ? 48 : 24, 0, true, false, 2, true, false, 0, pb, 0, 0, 910u, repeats,
                               false, false, true);
        if (want_case(10))
            run_fwd_paged_case("fwd_paged_autocp_mixed_h0_1_pad",
                               {2048, 128, 64}, 4, 16, 0, true, true, 3, true, true, 16384, pb, 1, 0, 911u, repeats);
        if (want_case(11))
            run_fwd_paged_case("fwd_paged_autocp_mixed_h0_0_trunc",
                               {2048, 128, 64}, 4, 16, 1, true, true, 2, false, true, 0, pb, 1, 0, 912u, repeats,
                               false, false, true);
        if (want_case(12))
            run_fwd_paged_case("fwd_paged_nonfast32_stride_mod2",
                               {96, 64}, 4, 16, 0, true, true, 3, true, true, 2, pb, 0, 0, 913u, repeats);
        if (want_case(13))
            run_fwd_paged_case("fwd_paged_autocp_nonfast32_mod2",
                               {2048, 128}, 4, 16, 0, true, true, 3, true, true, 2, pb, 1, 0, 914u, repeats);
        if (want_case(14))
            run_fwd_paged_case("fwd_paged_nonpersistent_pb0",
                               {64, 96}, 4, 8, 0, true, true, 3, true, true, 16384, 0, 0, 0, 915u, repeats);
        if (want_case(15))
            run_fwd_paged_case("fwd_paged_nullidx_flags0_strided",
                               {64, 96}, 4, 8, 0, true, true, 0, true, false, 2 * 16384, pb, 0, 0, 916u, repeats,
                               true, true, true);
        if (want_case(16))
            run_fwd_paged_case("fwd_paged_level_saveh_fallback",
                               {4096}, 8, 24, 0, true, false, 3, true, false, 16384, pb, 0, 0, 917u, repeats,
                               false, true, true, true);
        std::printf("FWD_PAGED_TEST_OK\n");
        return 0;
    }
    if (decode_test) {
        if (want_case(0))
            run_decode_case("dec_b1_4_8_vk1_oop",    1,  4,  8, 1, false, 1, 501u, repeats);
        if (want_case(1))
            run_decode_case("dec_b4_4_8_vk1_ip",     4,  4,  8, 1, true,  1, 502u, repeats);
        if (want_case(2))
            run_decode_case("dec_b16_16_64_vk1_oop",16, 16, 64, 1, false, 1, 503u, repeats);
        if (want_case(3))
            run_decode_case("dec_b4_4_16_vk1_ip_x2", 4,  4, 16, 1, true,  2, 504u, repeats);
        if (want_case(4))
            run_decode_case("dec_b2_4_4_vk0_oop",    2,  4,  4, 0, false, 1, 505u, repeats);
        if (want_case(5))
            run_decode_case("dec_b2_4_8_vk0_ip",     2,  4,  8, 0, true,  1, 506u, repeats);
        if (want_case(6))
            run_decode_case("dec_b3_8_24_gqa3_vk0",  3,  8, 24, 0, false, 1, 507u, repeats);
        if (want_case(7))
            run_decode_case("dec_b5_4_12_gqa3_vk1",  5,  4, 12, 1, true,  2, 508u, repeats);
        if (want_case(8))
            run_decode_l2norm_case("dec_l2_b3_2_6_vk0_s0", 3, 2,  6, 0, false, 1, 0.0F, 509u, repeats);
        if (want_case(9))
            run_decode_l2norm_case("dec_l2_b4_4_16_vk1_ip",4, 4, 16, 1, true,  2, 0.088388346F, 510u, repeats);
        int dc = 10;
        for (int gqa : {1, 2, 3, 4, 6, 8})
            for (int vk : {0, 1}) for (bool ip : {false, true}) for (int norm : {0, 1, 2}) {
                const int id = dc++;
                if (!want_case(id)) continue;
                const std::string label = "decode_matrix_" + std::to_string(id) + "_gqa" + std::to_string(gqa);
                if (norm == 0)
                    run_decode_case(label.c_str(), 1, 1, gqa, vk, ip, 0, 600u + id, repeats);
                else
                    run_decode_l2norm_case(label.c_str(), 1, 1, gqa, vk, ip, 0, 0.0F,
                                          600u + id, repeats, norm == 1 ? 0.0F : 1.0e-6F);
            }
        for (int vk : {0, 1}) for (bool ip : {false, true}) for (bool norm : {false, true}) {
            const int id = dc++;
            if (!want_case(id)) continue;
            const std::string label = "decode_correlated_" + std::to_string(id);
            if (norm)
                run_decode_l2norm_case(label.c_str(), 1, 1, 3, vk, ip, 0, 0.0F,
                                      600u + id, repeats, 0.0F, true);
            else
                run_decode_case(label.c_str(), 1, 1, 3, vk, ip, 0, 600u + id, repeats, true);
        }
        // Exercise every K-first wave-group dispatch with both normalization and alias modes.
        for (const auto& s : {DecodeBenchSpec{"wg2", 1, 8, 24, 0.0, 0.0},
                              DecodeBenchSpec{"wg4", 1, 16, 48, 0.0, 0.0},
                              DecodeBenchSpec{"wg8", 4, 16, 64, 0.0, 0.0},
                              DecodeBenchSpec{"wg4_x2", 2, 16, 64, 0.0, 0.0}})
            for (bool ip : {false, true}) for (bool norm : {false, true}) {
                const int id = dc++;
                if (!want_case(id)) continue;
                const std::string label = "decode_wg_group_" + std::to_string(id);
                if (norm)
                    run_decode_l2norm_case(label.c_str(), s.batch, s.hq, s.hv, 0, ip, 0,
                                          0.0F, 600u + id, repeats, 0.0F);
                else
                    run_decode_case(label.c_str(), s.batch, s.hq, s.hv, 0, ip, 0, 600u + id, repeats);
            }
        std::printf("DECODE_TEST_OK\n");
        return 0;
    }
    if (!bench_arg.empty()) {
        int cap = 0, xcds = 0, warmup = 3, iters = 10;
        (void)std::sscanf(bench_arg.c_str(), "%d:%d:%d:%d", &cap, &xcds, &warmup, &iters);
        run_b200_bench(cap, xcds, warmup, iters, peak_override, no_hip_event, bench_select, bench_row, bench_op, bwd_ckpt);
        return 0;
    }
    if (self_test || argc == 1) {
        if (want_case(0))
            run_case("fast32_t128_gqa4_cap4",      {128},    1, 4, 1, 4, 0, 2, 101u, repeats);
        if (want_case(1))
            run_case("fast32_t128_gqa2_cap4",      {128},    2, 4, 1, 4, 0, 2, 102u, repeats);
        if (want_case(2))
            run_case("fast32_t128_gqa1_sym_cap4",  {128},    4, 4, 1, 4, 0, 2, 103u, repeats);
        if (want_case(3))
            run_case("autocp_t1024_gqa4_cap8",     {1024},   1, 2, 1, 8, 1, 2, 104u, repeats);
        if (want_case(4))
            run_case("general_varlen_gqa4_cap3",   {64, 45}, 1, 4, 0, 3, 0, 0, 202u, repeats);
        if (want_case(5))
            run_case("direct_varlen_gqa2",         {37, 64}, 2, 4, 1, 0, 0, 0, 303u, repeats);
        if (want_case(6))
            run_case("level_plan_t128_gqa4_cap6",  {128},    2, 8, 1, 6, 1, 2, 106u, repeats);
        if (want_case(7))
            run_case("level_plan_gqa2_t128_cap12", {128},    8, 16, 1, 12, 1, 2, 107u, repeats);
        if (want_case(8))
            run_case("c64_t128_gqa4_cap4",         {128},    1,  4, 1,  4, 0, 2, 108u, repeats, true);
        if (want_case(9))
            run_case("c64_level_t128_gqa4_cap6",   {128},    2,  8, 1,  6, 1, 2, 109u, repeats, true);
        if (want_case(10))
            run_case("c64_level_gqa2_t128_cap12",  {128},    8, 16, 1, 12, 1, 2, 110u, repeats, true);
        if (want_case(11))
            run_case("v64_level_t128_gqa2_cap6",   {128},    2,  4, 1,  6, 1, 1, 111u, repeats, false);
        if (want_case(12))
            run_case("v64_level_t128_gqa4_cap12",  {128},    2,  8, 1, 12, 1, 2, 112u, repeats, true);
        if (want_case(13))
            run_case("ckpt_dense_b2_t128_gqa4_vk1",{128,128},1,  4, 1,  4, 0, 1, 113u, repeats, false, true, true);
        if (want_case(14))
            run_case("ckpt_varlen_t128_gqa2_vk0",  {128},    2,  4, 0,  4, 0, 1, 114u, repeats, false, true, false);
        if (want_case(15))
            run_case("ckpt_autocp_t512_gqa4_vk0",  {512},    1,  4, 0, 12, 1, 1, 115u, repeats, false, true, false);
        if (want_case(16))
            run_case("ckpt_autocp_t512_gqa4_vk1",  {512},    1,  4, 1, 12, 1, 1, 116u, repeats, false, true, false);
        if (want_case(17))
            run_case("stress511_t32_gqa4_cap4",    {32},     1,  4, 1,  4, 0, 1, 117u, repeats, false, false, false, false, 1);
        if (want_case(18))
            run_case("stress511_t32_gqa2_cap4",    {32},     2,  4, 1,  4, 0, 1, 118u, repeats, false, false, false, false, 1);
        if (want_case(19))
            run_case("stress511_t32_gqa1_cap4",    {32},     4,  4, 1,  4, 0, 1, 119u, repeats, false, false, false, false, 1);
        if (want_case(20))
            run_case("ckpt_ag_b2_t128_gqa4_vk1",   {128,128},1,  4, 1,  4, 0, 1, 120u, repeats, true,  true,  true,  true,  0);
        if (want_case(21))
            run_case("ckpt_cp_ag_t512_gqa4_vk1",   {512},    1,  4, 1, 12, 1, 1, 121u, repeats, true,  true,  false, true,  0);
        if (want_case(22))
            run_case("corrK_b09_t128_gqa4_cap4",   {128},    1,  4, 1,  4, 0, 1, 122u, repeats, false, false, false, false, 2);
        if (want_case(23))
            run_case("fast32_gqa3_b3_t128_vk0",    {128,128,128}, 2, 6, 0, 6, 0, 0, 123u, repeats, false, false, true);
        if (want_case(24))
            run_case("stress511_t32_gqa3_vk0",     {32},     1,  3, 0,  3, 0, 0, 124u, repeats, false, false, false, false, 1);
        if (want_case(25))
            run_case("bwd_level_b3_gqa3_vk0_c12",  {128,128,128}, 2, 6, 0, 12, 1, 0, 125u, repeats, false, false, true);
        if (want_case(26))
            run_case("ckpt_zcopy_b3_gqa3_vk0_lvl", {128,128,128}, 2, 6, 0, 12, 1, 0, 126u, repeats, false, true,  true);
        if (want_case(27))
            run_case("fwd_v32_v64_gqa3_vk0_t128",  {128},    2,  6, 0, 10, 1, 0, 127u, repeats, false, false, true);
        if (want_case(28))
            run_case("varlen_mseq_noco_gqa3_vk0",  {64,96,64}, 2, 6, 0, 6, 0, 0, 128u, repeats, false, false, false, false, 0, true);
        if (want_case(29))
            run_case("autocp_t768_gqa3_vk0_cap9",  {768},    1,  3, 0,  9, 1, 0, 129u, repeats, false, false, true);
        if (want_case(30))
            run_feature_parity_cases(repeats, parity_sub);
        if (case_list.empty() || (case_list.size() == 1u && case_list[0] < 0)) {
            run_adversarial_regression_cases(repeats, -1);
        } else {
            for (int c = 31; c <= 47; ++c) {
                if (want_case(c)) run_adversarial_regression_cases(repeats, c - 31);
            }
        }
    }
    return 0;
}
