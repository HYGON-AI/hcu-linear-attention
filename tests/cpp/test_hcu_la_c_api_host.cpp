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
    // KDA fuses Q/K L2Norm and raw-gate cumsum in-kernel (strictly 0 B EXTEND workspace on both device & host stub).
    assert(ext_ws == 0u);
    assert(hcu_la_fwd_bind_workspace(&ext, nullptr, 0u) == HCU_LA_STATUS_SUCCESS);
    assert(hcu_la_fwd_validate(&ext) == HCU_LA_STATUS_SUCCESS);

    // KDA 2-stage AUTO_CP dense I3 workspace parity (per_seq_chunks >= 8, B*Hv <= 96 -> total_chunks * Hv * 34,816 B)
    HcuLaFwdParams kda_cp;
    hcu_la_fwd_params_init(&kda_cp);
    kda_cp.variant = HCU_LA_VARIANT_KDA;
    kda_cp.ckpt_mode = HCU_LA_CKPT_NONE_RECOMPUTE;
    kda_cp.flags = HCU_LA_FLAG_AUTO_CP | HCU_LA_FLAG_USE_QK_L2NORM | HCU_LA_FLAG_FUSE_RAW_GATE;
    kda_cp.topo.batch_size = 2;
    kda_cp.topo.num_sequences = 2;
    kda_cp.topo.num_tokens = 512;  // 256 tok/seq = 8 chunks/seq -> 16 total_chunks
    kda_cp.topo.num_query_heads = 4;
    kda_cp.topo.num_value_heads = 8;
    assert(hcu_la_fwd_workspace_bytes(&kda_cp) == 16u * 8u * 34816u);

    // KDA varlen FULL_WITH_H without caller d_chunk_offsets allocates 256-aligned int64[S+1]
    HcuLaFwdParams kda_vh = ext;
    kda_vh.ckpt_mode = HCU_LA_CKPT_FULL_WITH_H;
    kda_vh.topo.d_chunk_offsets = nullptr;
    assert(hcu_la_fwd_workspace_bytes(&kda_vh) == 256u);

    // KDA BWD with FUSE_RAW_GATE + varlen host_cu_seqlens without d_chunk_offsets matches device planner
    const int64_t kda_cu[4] = {0, 32, 64, 96};
    HcuLaBwdParams kda_bwd;
    hcu_la_bwd_params_init(&kda_bwd);
    kda_bwd.variant = HCU_LA_VARIANT_KDA;
    kda_bwd.flags = HCU_LA_FLAG_FUSE_RAW_GATE;
    kda_bwd.topo.batch_size = 1;
    kda_bwd.topo.is_varlen = 1;
    kda_bwd.topo.num_sequences = 3;
    kda_bwd.topo.num_tokens = 96;
    kda_bwd.topo.num_query_heads = 4;
    kda_bwd.topo.num_value_heads = 8;
    kda_bwd.topo.host_cu_seqlens = kda_cu;
    kda_bwd.topo.d_cu_seqlens = static_cast<const int64_t*>(fake_ptr(0x11000000ULL));
    assert(hcu_la_bwd_workspace_bytes(&kda_bwd) == 3u * 8u * 57344u + 96u * 8u * 128u * 4u + 256u);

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

void test_unified_gdn_extensions_host() {
    // 1. 4-in-1 SuperDecode host validation
    HcuLaSuperDecodeParams sup;
    hcu_la_super_decode_params_init(&sup);
    assert(sup.struct_size == sizeof(HcuLaSuperDecodeParams));
    assert(sup.abi_version == HCU_LA_ABI_VERSION);
    assert(sup.variant == HCU_LA_VARIANT_GDN);

    const int b = 4;
    const int hq = 4;
    const int hv = 8;
    const int num_slots = 16;
    const int conv_w = 4;
    const int conv_dim = 2 * hq * 128 + hv * 128;
    const int qkvzba_dim = conv_dim + hv * 128 + 2 * hv;
    const std::uintptr_t qkvzba_base = 0x10000000ULL;

    sup.batch_size = b;
    sup.num_query_heads = hq;
    sup.num_value_heads = hv;
    sup.num_state_slots = num_slots;
    sup.conv_width = conv_w;
    sup.q_ptr = fake_ptr(qkvzba_base);
    sup.k_ptr = fake_ptr(qkvzba_base + static_cast<std::uintptr_t>(hq * 128 * 2));
    sup.v_ptr = fake_ptr(qkvzba_base + static_cast<std::uintptr_t>(2 * hq * 128 * 2));
    sup.z_ptr = fake_ptr(qkvzba_base + static_cast<std::uintptr_t>(conv_dim * 2));
    sup.b_ptr = fake_ptr(qkvzba_base + static_cast<std::uintptr_t>((conv_dim + hv * 128) * 2));
    sup.a_ptr = fake_ptr(qkvzba_base + static_cast<std::uintptr_t>((conv_dim + hv * 128 + hv) * 2));
    sup.a_log_ptr = static_cast<const float*>(fake_ptr(0x20000000ULL));
    sup.dt_bias_ptr = fake_ptr(0x21000000ULL);
    sup.conv_state_ptr = fake_ptr(0x30000000ULL);
    sup.conv_weight_ptr = fake_ptr(0x31000000ULL);
    sup.conv_bias_ptr = fake_ptr(0x32000000ULL);
    sup.ssm_state_ptr = fake_ptr(0x40000000ULL);
    sup.norm_weight_ptr = fake_ptr(0x50000000ULL);
    sup.cache_indices_ptr = fake_ptr(0x51000000ULL);
    sup.out_ptr = fake_ptr(0x60000000ULL);
    sup.q_row_stride_elems = qkvzba_dim;
    sup.k_row_stride_elems = qkvzba_dim;
    sup.v_row_stride_elems = qkvzba_dim;
    sup.z_row_stride_elems = qkvzba_dim;
    sup.a_row_stride_elems = qkvzba_dim;
    sup.b_row_stride_elems = qkvzba_dim;
    sup.out_row_stride_elems = hv * 128;
    sup.conv_state_slot_stride_elems = conv_dim * (conv_w - 1);
    sup.conv_state_dim_stride_elems = conv_w - 1;
    sup.conv_state_tok_stride_elems = 1;
    sup.conv_w_dim_stride_elems = conv_w;
    sup.conv_w_tok_stride_elems = 1;
    sup.ssm_slot_stride_elems = hv * 128 * 128;
    assert(hcu_la_super_decode_validate(&sup) == HCU_LA_STATUS_SUCCESS);

    // Zero-batch run succeeds without touching device memory
    HcuLaSuperDecodeParams sup_zero = sup;
    sup_zero.batch_size = 0;
    assert(hcu_la_super_decode_run(&sup_zero, nullptr) == HCU_LA_STATUS_SUCCESS);

    // SKIP_CONV allows null conv_state and conv_weight
    HcuLaSuperDecodeParams sup_skip = sup;
    sup_skip.flags |= HCU_LA_SUPER_DECODE_FLAG_SKIP_CONV;
    sup_skip.conv_state_ptr = nullptr;
    sup_skip.conv_weight_ptr = nullptr;
    assert(hcu_la_super_decode_validate(&sup_skip) == HCU_LA_STATUS_SUCCESS);

    // KDA variant succeeds with channel-wise a_row_stride_elems >= hv * 128 and rejects hv-only stride
    HcuLaSuperDecodeParams sup_kda = sup;
    sup_kda.variant = HCU_LA_VARIANT_KDA;
    assert(hcu_la_super_decode_validate(&sup_kda) == HCU_LA_STATUS_SUCCESS);
    HcuLaSuperDecodeParams sup_kda_narrow = sup_kda;
    sup_kda_narrow.a_row_stride_elems = hv;
    assert(hcu_la_super_decode_validate(&sup_kda_narrow) == HCU_LA_STATUS_INVALID_VALUE);

    // Non-GDN/KDA variant returns UNSUPPORTED
    HcuLaSuperDecodeParams sup_m2 = sup;
    sup_m2.variant = HCU_LA_VARIANT_MAMBA2;
    assert(hcu_la_super_decode_validate(&sup_m2) == HCU_LA_STATUS_UNSUPPORTED);

    // Unsupported conv_width (5 -> UNSUPPORTED, 0 -> INVALID_VALUE) and overlapping out_ptr -> INVALID_VALUE
    HcuLaSuperDecodeParams sup_bad_w = sup;
    sup_bad_w.conv_width = 5;
    assert(hcu_la_super_decode_validate(&sup_bad_w) == HCU_LA_STATUS_UNSUPPORTED);
    sup_bad_w.conv_width = 0;
    assert(hcu_la_super_decode_validate(&sup_bad_w) == HCU_LA_STATUS_INVALID_VALUE);

    HcuLaSuperDecodeParams sup_overlap = sup;
    sup_overlap.out_ptr = fake_ptr(0x40000100ULL);
    assert(hcu_la_super_decode_validate(&sup_overlap) == HCU_LA_STATUS_INVALID_VALUE);

    // 2. Strided prefill validation (hcu_la_fwd_strided_run)
    HcuLaFwdParams fwd;
    hcu_la_fwd_params_init(&fwd);
    fwd.variant = HCU_LA_VARIANT_GDN;
    fwd.topo.batch_size = 1;
    fwd.topo.num_sequences = 1;
    fwd.topo.num_tokens = 0;  // 0-token no-op exercises full host validation without GPU launch
    fwd.topo.num_query_heads = 4;
    fwd.topo.num_value_heads = 8;
    const int64_t qkv_stride = 4 * 128 + 4 * 128 + 8 * 128;
    assert(hcu_la_fwd_strided_run(&fwd, qkv_stride, qkv_stride, qkv_stride, nullptr) ==
           HCU_LA_STATUS_SUCCESS);
    // Stride smaller than Hq * 128 -> INVALID_VALUE
    assert(hcu_la_fwd_strided_run(&fwd, 256, qkv_stride, qkv_stride, nullptr) ==
           HCU_LA_STATUS_INVALID_VALUE);
    // Stride not divisible by 8 -> UNSUPPORTED
    assert(hcu_la_fwd_strided_run(&fwd, qkv_stride + 2, qkv_stride, qkv_stride, nullptr) ==
           HCU_LA_STATUS_UNSUPPORTED);

    // 3. Standalone RMSNormGated (BF16 & FP8) and Q/K L2Norm validation
    assert(hcu_la_rmsnorm_gated_bf16(
               nullptr, nullptr, fake_ptr(0x70000000ULL), nullptr,
               0, 8, 128, 0, 1, 1, 1e-6f, 0, 0, 0, nullptr) == HCU_LA_STATUS_SUCCESS);
    assert(hcu_la_rmsnorm_gated_bf16(
               fake_ptr(0x71000000ULL), nullptr, fake_ptr(0x70000000ULL), fake_ptr(0x72000000ULL),
               4, 8, 64, 0, 1, 1, 1e-6f, 0, 0, 0, nullptr) == HCU_LA_STATUS_UNSUPPORTED);
    assert(hcu_la_rmsnorm_gated_bf16(
               fake_ptr(0x71000000ULL), nullptr, fake_ptr(0x70000000ULL), fake_ptr(0x71000000ULL),
               4, 8, 128, 0, 1, 1, 1e-6f, 0, 0, 0, nullptr) == HCU_LA_STATUS_INVALID_VALUE);

    assert(hcu_la_rmsnorm_gated_quant_fp8(
               nullptr, nullptr, fake_ptr(0x70000000ULL), nullptr, nullptr,
               0, 8, 128, 0, 1, 1, 0, 1e-6f, 448.0f, 1e-12f, 0, 0, 0, nullptr) ==
           HCU_LA_STATUS_SUCCESS);
    // Overlapping q_out_ptr with scale_out_ptr -> INVALID_VALUE
    assert(hcu_la_rmsnorm_gated_quant_fp8(
               fake_ptr(0x71000000ULL), nullptr, fake_ptr(0x70000000ULL),
               fake_ptr(0x73000000ULL), static_cast<float*>(fake_ptr(0x73000000ULL)),
               4, 8, 128, 0, 1, 1, 0, 1e-6f, 448.0f, 1e-12f, 0, 0, 0, nullptr) ==
           HCU_LA_STATUS_INVALID_VALUE);

    assert(hcu_la_qk_l2norm_fwd(
               nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
               0, 4, 1e-6f, nullptr) == HCU_LA_STATUS_SUCCESS);
    assert(hcu_la_qk_l2norm_fwd(
               fake_ptr(0x81000000ULL), fake_ptr(0x82000000ULL),
               fake_ptr(0x83000000ULL), fake_ptr(0x83000000ULL),  // aliasing q_norm & k_norm
               nullptr, nullptr, 4, 4, 1e-6f, nullptr) == HCU_LA_STATUS_INVALID_VALUE);

    assert(hcu_la_qk_l2norm_bwd(
               nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
               0, 4, nullptr) == HCU_LA_STATUS_SUCCESS);
    assert(hcu_la_qk_l2norm_bwd(
               fake_ptr(0x81000000ULL), fake_ptr(0x82000000ULL),
               static_cast<const float*>(fake_ptr(0x83000000ULL)),
               static_cast<const float*>(fake_ptr(0x84000000ULL)),
               fake_ptr(0x85000000ULL), fake_ptr(0x86000000ULL),
               fake_ptr(0x87000000ULL), fake_ptr(0x87000000ULL),  // aliasing dq & dk
               4, 4, nullptr) == HCU_LA_STATUS_INVALID_VALUE);

    // 4. 64-bit byte-span overflow guards on RMSNormGated, Q/K L2Norm, and SuperDecode
    const int64_t huge_rows = (1LL << 60);
    assert(hcu_la_rmsnorm_gated_bf16(
               fake_ptr(0x71000000ULL), nullptr, fake_ptr(0x70000000ULL), fake_ptr(0x72000000ULL),
               huge_rows, 8, 128, 0, 1, 1, 1e-6f, 0, 0, 0, nullptr) == HCU_LA_STATUS_INVALID_VALUE);
    assert(hcu_la_rmsnorm_gated_quant_fp8(
               fake_ptr(0x71000000ULL), nullptr, fake_ptr(0x70000000ULL),
               fake_ptr(0x72000000ULL), static_cast<float*>(fake_ptr(0x73000000ULL)),
               huge_rows, 8, 128, 0, 1, 1, 0, 1e-6f, 448.0f, 1e-12f, 0, 0, 0, nullptr) ==
           HCU_LA_STATUS_INVALID_VALUE);
    assert(hcu_la_qk_l2norm_fwd(
               fake_ptr(0x81000000ULL), fake_ptr(0x82000000ULL),
               fake_ptr(0x83000000ULL), fake_ptr(0x84000000ULL),
               nullptr, nullptr, huge_rows, 4, 1e-6f, nullptr) == HCU_LA_STATUS_INVALID_VALUE);
    assert(hcu_la_qk_l2norm_bwd(
               fake_ptr(0x81000000ULL), fake_ptr(0x82000000ULL),
               static_cast<const float*>(fake_ptr(0x83000000ULL)),
               static_cast<const float*>(fake_ptr(0x84000000ULL)),
               fake_ptr(0x85000000ULL), fake_ptr(0x86000000ULL),
               fake_ptr(0x87000000ULL), fake_ptr(0x88000000ULL),
               huge_rows, 4, nullptr) == HCU_LA_STATUS_INVALID_VALUE);
    HcuLaSuperDecodeParams sup_huge_stride = sup;
    sup_huge_stride.q_row_stride_elems = (1LL << 62);
    assert(hcu_la_super_decode_validate(&sup_huge_stride) == HCU_LA_STATUS_INVALID_VALUE);

    hcu_la_release_caches();
}

}  // namespace

int main() {
    test_all_five_variants_fwd_and_bwd();
    test_sglang_extend_decode_and_target_verify();
    test_varlen_chunk_offset_derivation();
    test_unified_gdn_extensions_host();
    std::printf("[PASS] test_hcu_la_c_api_host: all 5 variants + SGLang EXTEND/DECODE/TARGET_VERIFY/SuperDecode contracts verified.\n");
    return 0;
}
