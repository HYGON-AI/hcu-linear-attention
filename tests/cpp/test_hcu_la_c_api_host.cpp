// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "hcu_la_c_api.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

void* fake_ptr(std::uintptr_t addr) {
    return reinterpret_cast<void*>(addr);
}

void test_all_five_variants_fwd_and_bwd() {
    struct VariantCase {
        HcuLaVariant var;
        int k;
        int v;
        int nh;
        bool need_w;
    };
    const VariantCase cases[] = {
        {HCU_LA_VARIANT_GDN, 128, 128, 1, false},
        {HCU_LA_VARIANT_KDA, 128, 128, 1, false},
        {HCU_LA_VARIANT_MAMBA2, 64, 64, 1, false},
        {HCU_LA_VARIANT_GDP, 128, 128, 2, false},
        {HCU_LA_VARIANT_GDN2, 128, 128, 1, true},
    };

    for (const auto& c : cases) {
        HcuLaFwdParams fwd;
        hcu_la_fwd_params_init(&fwd);
        fwd.variant = c.var;
        fwd.ckpt_mode = HCU_LA_CKPT_NONE_RECOMPUTE;  // I3 zero-saved mode
        fwd.topo.batch_size = 2;
        fwd.topo.num_sequences = 2;
        fwd.topo.num_tokens = 128;
        fwd.topo.num_query_heads = 4;
        fwd.topo.num_value_heads = 8;  // GVA = 2
        fwd.topo.head_dim_k = c.k;
        fwd.topo.head_dim_v = c.v;
        fwd.topo.householder_steps = c.nh;

        fwd.q_ptr = fake_ptr(0x10000000ULL);
        fwd.k_ptr = fake_ptr(0x20000000ULL);
        fwd.v_ptr = fake_ptr(0x30000000ULL);
        fwd.decay_g_ptr = fake_ptr(0x40000000ULL);
        fwd.beta_ptr = (c.var == HCU_LA_VARIANT_MAMBA2) ? nullptr : fake_ptr(0x50000000ULL);
        fwd.write_w_ptr = c.need_w ? fake_ptr(0x60000000ULL) : nullptr;
        fwd.o_ptr = fake_ptr(0x70000000ULL);

        const size_t fwd_ws = hcu_la_fwd_workspace_bytes(&fwd);
        if (c.var == HCU_LA_VARIANT_KDA || c.var == HCU_LA_VARIANT_MAMBA2) {
            assert(fwd_ws == 0u);
        } else if (c.var == HCU_LA_VARIANT_GDN2) {
            // GDN-2 I3 FWD uses 0 B (single-stage) or <= 2 * tok*hv*32*2 (2-stage chunk-parallel ledger ceiling).
            assert(fwd_ws <= 2u * 128u * 8u * 32u * 2u + 512u);
        } else {
            assert(fwd_ws > 0u);
        }
        assert(hcu_la_fwd_bind_workspace(&fwd, fwd_ws ? fake_ptr(0x80000000ULL) : nullptr, fwd_ws) ==
               HCU_LA_STATUS_SUCCESS);
        assert(hcu_la_fwd_validate(&fwd) == HCU_LA_STATUS_SUCCESS);

        // Reject overlapping output o_ptr with input q_ptr
        HcuLaFwdParams bad_overlap = fwd;
        bad_overlap.o_ptr = fake_ptr(0x10000010ULL);
        assert(hcu_la_fwd_validate(&bad_overlap) == HCU_LA_STATUS_INVALID_VALUE);

        // Reject 64-bit address wrap-around on output pointer
        HcuLaFwdParams bad_wrap = fwd;
        bad_wrap.o_ptr = fake_ptr(~static_cast<std::uintptr_t>(0) - 16u);
        assert(hcu_la_fwd_validate(&bad_wrap) == HCU_LA_STATUS_INVALID_VALUE);

        // Backward I3 contract check
        HcuLaBwdParams bwd;
        hcu_la_bwd_params_init(&bwd);
        bwd.variant = c.var;
        bwd.ckpt_mode = HCU_LA_CKPT_NONE_RECOMPUTE;
        bwd.topo = fwd.topo;
        bwd.q_ptr = fwd.q_ptr;
        bwd.k_ptr = fwd.k_ptr;
        bwd.v_ptr = fwd.v_ptr;
        bwd.decay_g_ptr = fwd.decay_g_ptr;
        bwd.beta_ptr = fwd.beta_ptr;
        bwd.write_w_ptr = fwd.write_w_ptr;
        bwd.dout_ptr = fake_ptr(0x90000000ULL);
        bwd.dq_ptr = fake_ptr(0xA0000000ULL);
        bwd.dk_ptr = fake_ptr(0xB0000000ULL);
        bwd.dv_ptr = fake_ptr(0xC0000000ULL);
        bwd.dg_ptr = static_cast<float*>(fake_ptr(0xD0000000ULL));
        bwd.dbeta_ptr = (c.var == HCU_LA_VARIANT_MAMBA2) ? nullptr : static_cast<float*>(fake_ptr(0xE0000000ULL));
        bwd.dw_ptr = c.need_w ? static_cast<float*>(fake_ptr(0xF0000000ULL)) : nullptr;

        const size_t bwd_ws = hcu_la_bwd_workspace_bytes(&bwd);
        assert(bwd_ws > 0u);
        if (c.var == HCU_LA_VARIANT_KDA) {
            // 4 chunks * 8 vheads * 57,344 B = 1,835,008 B (matches kda_bwd C32Tape exact byte budget)
            assert(bwd_ws == 4u * 8u * 57344u);
        } else if (c.var == HCU_LA_VARIANT_GDN2) {
            // Matches GDN2_BWD_I3 ledger ceiling: C32Tape + BF16 h_ckpt
            assert(bwd_ws <= 4u * 8u * 57344u + 4u * 8u * 128u * 128u * 2u + 1024u);
        }
        assert(hcu_la_bwd_bind_workspace(&bwd, fake_ptr(0x100000000ULL), bwd_ws) == HCU_LA_STATUS_SUCCESS);
        assert(hcu_la_bwd_validate(&bwd) == HCU_LA_STATUS_SUCCESS);

        // Reject in-place aliasing of writable gradient with read-only input gate on GDN-2
        if (c.var == HCU_LA_VARIANT_GDN2) {
            HcuLaBwdParams bad_alias_w = bwd;
            bad_alias_w.dw_ptr = static_cast<float*>(const_cast<void*>(bwd.write_w_ptr));
            assert(hcu_la_bwd_validate(&bad_alias_w) == HCU_LA_STATUS_INVALID_VALUE);

            HcuLaBwdParams bad_alias_b = bwd;
            bad_alias_b.dbeta_ptr = static_cast<float*>(const_cast<void*>(bwd.beta_ptr));
            assert(hcu_la_bwd_validate(&bad_alias_b) == HCU_LA_STATUS_INVALID_VALUE);
        }
    }
}

void test_sglang_extend_decode_and_target_verify() {
    // 1. SGLang EXTEND: mixed varlen batch with cache_indices + d_has_initial_state + in-place BF16 MambaPool
    HcuLaFwdParams ext;
    hcu_la_fwd_params_init(&ext);
    ext.variant = HCU_LA_VARIANT_KDA;
    ext.flags = HCU_LA_FLAG_PAGED_INIT_STATE | HCU_LA_FLAG_PAGED_FINAL_STATE |
                HCU_LA_FLAG_INIT_STATE_BF16 | HCU_LA_FLAG_FINAL_STATE_BF16 |
                HCU_LA_FLAG_USE_QK_L2NORM | HCU_LA_FLAG_FUSE_RAW_GATE;
    ext.topo.batch_size = 1;
    ext.topo.is_varlen = 1;
    ext.topo.num_sequences = 3;
    ext.topo.num_tokens = 96;
    ext.topo.num_query_heads = 4;
    ext.topo.num_value_heads = 8;
    ext.topo.num_state_slots = 64;
    ext.topo.d_cu_seqlens = static_cast<const int64_t*>(fake_ptr(0x11000000ULL));
    ext.topo.d_cache_indices = fake_ptr(0x12000000ULL);
    ext.topo.d_has_initial_state = static_cast<const uint8_t*>(fake_ptr(0x13000000ULL));
    ext.fusion.a_log_ptr = static_cast<const float*>(fake_ptr(0x14000000ULL));

    ext.q_ptr = fake_ptr(0x21000000ULL);
    ext.k_ptr = fake_ptr(0x22000000ULL);
    ext.v_ptr = fake_ptr(0x23000000ULL);
    ext.o_ptr = fake_ptr(0x24000000ULL);
    // Exact in-place BF16 MambaPool state update
    ext.initial_state_ptr = fake_ptr(0x30000000ULL);
    ext.final_state_ptr = fake_ptr(0x30000000ULL);

    const size_t ext_ws = hcu_la_fwd_workspace_bytes(&ext);
    // gfx936/gfx938 device KDA fuses Q/K L2Norm in-kernel (0 B EXTEND WS); host-only stub returns conservative bound.
    assert(hcu_la_fwd_bind_workspace(&ext, ext_ws > 0u ? fake_ptr(0x40000000ULL) : nullptr, ext_ws) ==
           HCU_LA_STATUS_SUCCESS);
    assert(hcu_la_fwd_validate(&ext) == HCU_LA_STATUS_SUCCESS);

    // Mismatched in-place BF16 vs FP32 state flags must be rejected
    HcuLaFwdParams bad_dtype_ip = ext;
    bad_dtype_ip.flags &= ~static_cast<uint32_t>(HCU_LA_FLAG_FINAL_STATE_BF16);
    assert(hcu_la_fwd_validate(&bad_dtype_ip) == HCU_LA_STATUS_INVALID_VALUE);

    // 2. SGLang DECODE (T=1, 0 B workspace, strided QKV, in-place state pool)
    HcuLaRecurrentParams dec;
    hcu_la_recurrent_params_init(&dec);
    dec.variant = HCU_LA_VARIANT_GDN;
    dec.flags = HCU_LA_FLAG_PAGED_INIT_STATE | HCU_LA_FLAG_PAGED_FINAL_STATE | HCU_LA_FLAG_USE_QK_L2NORM;
    dec.batch_size = 32;
    dec.query_tokens_per_seq = 1;
    dec.num_query_heads = 16;
    dec.num_value_heads = 64;
    dec.q_row_stride_elems = 16 * 128 + 64 * 128;  // Sliced directly from fused QKV projection
    dec.k_row_stride_elems = 16 * 128 + 64 * 128;
    dec.v_row_stride_elems = 64 * 128 + 32 * 128;
    dec.num_state_slots = 128;
    dec.d_cache_indices = fake_ptr(0x51000000ULL);
    dec.q_ptr = fake_ptr(0x52000000ULL);
    dec.k_ptr = fake_ptr(0x52001000ULL);
    dec.v_ptr = fake_ptr(0x52002000ULL);
    dec.decay_g_ptr = fake_ptr(0x53000000ULL);
    dec.beta_ptr = fake_ptr(0x54000000ULL);
    dec.state_in_ptr = fake_ptr(0x60000000ULL);
    dec.state_out_ptr = fake_ptr(0x60000000ULL);
    dec.o_ptr = fake_ptr(0x90000000ULL);  // [0x60000000, 0x80000000) is 512 MiB state pool
    assert(hcu_la_recurrent_validate(&dec) == HCU_LA_STATUS_SUCCESS);

    // Confirm overlapping o_ptr inside the 512 MiB state pool is caught
    HcuLaRecurrentParams bad_dec_overlap = dec;
    bad_dec_overlap.o_ptr = fake_ptr(0x70000000ULL);
    assert(hcu_la_recurrent_validate(&bad_dec_overlap) == HCU_LA_STATUS_INVALID_VALUE);

    // 3. SGLang TARGET_VERIFY (T_q = 5 EAGLE tree draft tokens, commit_final_to_pool = 0)
    HcuLaRecurrentParams ver = dec;
    ver.variant = HCU_LA_VARIANT_KDA;
    ver.query_tokens_per_seq = 5;
    ver.commit_final_to_pool = 0;  // Must not mutate MambaPool during draft verification
    ver.state_out_ptr = nullptr;
    ver.d_parent_token_idx = static_cast<const int32_t*>(fake_ptr(0x55000000ULL));
    ver.intermediate_states_out_ptr = fake_ptr(0xA0000000ULL);
    assert(hcu_la_recurrent_validate(&ver) == HCU_LA_STATUS_SUCCESS);

    // TARGET_VERIFY without intermediate_states_out AND commit_final_to_pool == 0 is meaningless -> reject
    HcuLaRecurrentParams bad_ver = ver;
    bad_ver.intermediate_states_out_ptr = nullptr;
    assert(hcu_la_recurrent_validate(&bad_ver) == HCU_LA_STATUS_INVALID_VALUE);

    // EAGLE tree (d_parent_token_idx != nullptr) without intermediate_states_out_ptr must be rejected even if commit_final_to_pool=1
    HcuLaRecurrentParams bad_tree = ver;
    bad_tree.commit_final_to_pool = 1;
    bad_tree.state_out_ptr = fake_ptr(0x60000000ULL);
    bad_tree.intermediate_states_out_ptr = nullptr;
    assert(hcu_la_recurrent_validate(&bad_tree) == HCU_LA_STATUS_INVALID_VALUE);

    // KDA recurrent with FUSE_RAW_GATE requires a_log_ptr != nullptr (prevent GPU NULL deref)
    HcuLaRecurrentParams bad_kda_fuse = ver;
    bad_kda_fuse.flags |= HCU_LA_FLAG_FUSE_RAW_GATE;
    bad_kda_fuse.fusion.a_log_ptr = nullptr;
    assert(hcu_la_recurrent_validate(&bad_kda_fuse) == HCU_LA_STATUS_INVALID_VALUE);
}

void test_varlen_chunk_offset_derivation() {
    const int64_t cu_seqlens[4] = {0, 33, 65, 129};
    int64_t offsets[4] = {-1, -1, -1, -1};
    int total_chunks = 0;
    assert(hcu_la_prepare_varlen_chunk_offsets(cu_seqlens, 3, 129, 32, offsets, &total_chunks) ==
           HCU_LA_STATUS_SUCCESS);
    // lengths = [33, 32, 64] -> chunks = [2, 1, 2], prefix = [0, 2, 3, 5]
    assert(total_chunks == 5);
    assert(offsets[0] == 0 && offsets[1] == 2 && offsets[2] == 3 && offsets[3] == 5);
}

}  // namespace

int main() {
    test_all_five_variants_fwd_and_bwd();
    test_sglang_extend_decode_and_target_verify();
    test_varlen_chunk_offset_derivation();
    std::printf("[PASS] test_hcu_la_c_api_host: all 5 variants + SGLang EXTEND/DECODE/TARGET_VERIFY contracts verified.\n");
    return 0;
}
