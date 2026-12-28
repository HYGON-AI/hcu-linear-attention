// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "common/host_validate.h"

#include <cmath>
#include <limits>
#include <vector>

namespace hcu_la::common {

namespace {

constexpr uint32_t kAllValidFlags =
    HCU_LA_FLAG_STATE_V_FIRST |
    HCU_LA_FLAG_USE_QK_L2NORM |
    HCU_LA_FLAG_FUSE_RAW_GATE |
    HCU_LA_FLAG_FUSE_BETA_SIGMOID |
    HCU_LA_FLAG_ALLOW_NEG_EIGVAL |
    HCU_LA_FLAG_SAFE_GATE |
    HCU_LA_FLAG_PAGED_INIT_STATE |
    HCU_LA_FLAG_PAGED_FINAL_STATE |
    HCU_LA_FLAG_INIT_STATE_BF16 |
    HCU_LA_FLAG_FINAL_STATE_BF16 |
    HCU_LA_FLAG_INTERMEDIATE_STATE_BF16 |
    HCU_LA_FLAG_AUTO_CP |
    HCU_LA_FLAG_LITERAL_ZERO_SCALE;

bool mul_overflow(std::size_t a, std::size_t b, std::size_t* out) noexcept {
    if (a == 0 || b == 0) {
        *out = 0;
        return false;
    }
    if (a > std::numeric_limits<std::size_t>::max() / b) {
        return true;
    }
    *out = a * b;
    return false;
}

bool mul3_overflow(std::size_t a, std::size_t b, std::size_t c, std::size_t* out) noexcept {
    std::size_t t = 0;
    if (mul_overflow(a, b, &t)) {
        return true;
    }
    return mul_overflow(t, c, out);
}

bool strided_span_bytes(std::size_t rows,
                        std::size_t stride_elems,
                        std::size_t width_elems,
                        std::size_t elem_bytes,
                        std::size_t* out) noexcept {
    if (rows == 0 || width_elems == 0 || elem_bytes == 0) {
        *out = 0;
        return true;
    }
    std::size_t off = 0;
    if (mul_overflow(rows - 1u, stride_elems, &off) ||
        off > std::numeric_limits<std::size_t>::max() - width_elems) {
        return false;
    }
    return !mul_overflow(off + width_elems, elem_bytes, out);
}

std::size_t align_up(std::size_t x, std::size_t align) noexcept {
    const std::size_t rem = x % align;
    return rem == 0 ? x : (x + (align - rem));
}

bool valid_variant_dims(HcuLaVariant v, int k, int val, int nh) noexcept {
    switch (v) {
        case HCU_LA_VARIANT_GDN:
        case HCU_LA_VARIANT_KDA:
        case HCU_LA_VARIANT_GDN2:
            return k == 128 && val == 128 && nh == 1;
        case HCU_LA_VARIANT_MAMBA2:
            return (k == 64 || k == 128) && (val == 64 || val == 128) && nh == 1;
        case HCU_LA_VARIANT_GDP:
            return k == 128 && val == 128 && (nh >= 2 && nh <= 4);
        default:
            return false;
    }
}

bool validate_topology(const HcuLaTopology& t, HcuLaVariant v, uint32_t flags, HcuLaStatus* err) noexcept {
    if (t.batch_size <= 0 || t.num_tokens < 0 || t.num_sequences < 0 ||
        t.num_query_heads <= 0 || t.num_value_heads <= 0 ||
        (t.num_value_heads % t.num_query_heads) != 0) {
        *err = HCU_LA_STATUS_INVALID_VALUE;
        return false;
    }
    if (t.num_value_heads > 16384) {
        *err = HCU_LA_STATUS_INVALID_VALUE;
        return false;
    }
    if (!valid_variant_dims(v, t.head_dim_k, t.head_dim_v, t.householder_steps)) {
        *err = (v >= HCU_LA_VARIANT_GDN && v <= HCU_LA_VARIANT_GDN2)
                   ? HCU_LA_STATUS_UNSUPPORTED
                   : HCU_LA_STATUS_INVALID_VALUE;
        return false;
    }
    if (t.is_varlen != 0) {
        if (t.batch_size != 1 || (t.num_sequences > 0 && t.d_cu_seqlens == nullptr)) {
            *err = HCU_LA_STATUS_INVALID_VALUE;
            return false;
        }
    } else {
        if (t.num_sequences != t.batch_size || (t.num_tokens % t.batch_size) != 0) {
            *err = HCU_LA_STATUS_INVALID_VALUE;
            return false;
        }
    }
    const bool any_paged =
        (flags & (HCU_LA_FLAG_PAGED_INIT_STATE | HCU_LA_FLAG_PAGED_FINAL_STATE)) != 0u;
    if (any_paged && t.num_sequences > 0 && t.d_cache_indices == nullptr &&
        t.state_slot_stride_elems == 0 && t.num_state_slots == 0) {
        *err = HCU_LA_STATUS_INVALID_VALUE;
        return false;
    }
    const int64_t min_slot_elems =
        static_cast<int64_t>(t.num_value_heads) * t.head_dim_k * t.head_dim_v;
    if (t.state_slot_stride_elems < 0 ||
        (t.state_slot_stride_elems > 0 &&
         (t.state_slot_stride_elems < min_slot_elems || (t.state_slot_stride_elems & 1) != 0))) {
        *err = HCU_LA_STATUS_INVALID_VALUE;
        return false;
    }
    if (t.num_state_slots < 0 || t.num_xcds < 0 || t.execution_cu_limit < 0) {
        *err = HCU_LA_STATUS_INVALID_VALUE;
        return false;
    }
    return true;
}

bool validate_fusion(const HcuLaGateFusion& f, HcuLaVariant v, uint32_t flags, HcuLaStatus* err) noexcept {
    if (!std::isfinite(f.scale) || !std::isfinite(f.l2norm_eps) || f.l2norm_eps < 0.0f ||
        !std::isfinite(f.softplus_beta) || !std::isfinite(f.softplus_threshold) ||
        !std::isfinite(f.lower_bound)) {
        *err = HCU_LA_STATUS_INVALID_VALUE;
        return false;
    }
    if (v != HCU_LA_VARIANT_MAMBA2 && (f.d_skip_ptr != nullptr || f.z_gate_ptr != nullptr)) {
        *err = HCU_LA_STATUS_INVALID_VALUE;
        return false;
    }
    if ((flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u && v != HCU_LA_VARIANT_KDA && f.a_log_ptr == nullptr) {
        *err = HCU_LA_STATUS_INVALID_VALUE;
        return false;
    }
    return true;
}

int derive_total_chunks(const HcuLaTopology& t) noexcept {
    if (t.total_chunks > 0) {
        return t.total_chunks;
    }
    if (t.num_tokens == 0) {
        return 0;
    }
    const int cq = (t.householder_steps > 1) ? (HCU_LA_CHUNK_SIZE / t.householder_steps) : HCU_LA_CHUNK_SIZE;
    if (t.is_varlen == 0) {
        if (t.batch_size <= 0) {
            return 0;
        }
        const int per_seq = t.num_tokens / t.batch_size;
        const int ch_per_seq = (per_seq + cq - 1) / cq;
        return ch_per_seq * t.batch_size;
    }
    if (t.host_cu_seqlens != nullptr && t.num_sequences > 0) {
        int acc = 0;
        for (int s = 0; s < t.num_sequences; ++s) {
            const int64_t len = t.host_cu_seqlens[s + 1] - t.host_cu_seqlens[s];
            if (len < 0) return 0;
            if (len > 0) {
                acc += static_cast<int>((len + cq - 1) / cq);
            }
        }
        return acc;
    }
    // Conservative upper bound for packed varlen when host chunk count was not pre-supplied:
    return (t.num_tokens + cq - 1) / cq + t.num_sequences;
}

}  // namespace

bool make_span(const void* ptr, std::size_t bytes, bool writable, MemorySpan* out) noexcept {
    if (bytes == 0) {
        *out = MemorySpan{0, 0, writable};
        return true;
    }
    if (ptr == nullptr) {
        return false;
    }
    const auto base = reinterpret_cast<std::uintptr_t>(ptr);
    if (base > std::numeric_limits<std::uintptr_t>::max() - bytes) {
        return false;  // 64-bit address wrap-around
    }
    *out = MemorySpan{base, base + bytes, writable};
    return true;
}

bool check_disjoint_writable(const MemorySpan* spans, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        if (spans[i].begin == spans[i].end) {
            continue;
        }
        for (std::size_t j = i + 1; j < count; ++j) {
            if (spans[j].begin == spans[j].end) {
                continue;
            }
            if (!spans[i].writable && !spans[j].writable) {
                continue;  // Read-only inputs may alias each other
            }
            if (spans[i].begin < spans[j].end && spans[j].begin < spans[i].end) {
                return false;
            }
        }
    }
    return true;
}

HcuLaStatus validate_fwd_params(const HcuLaFwdParams* p) noexcept {
    if (p == nullptr || p->struct_size != sizeof(HcuLaFwdParams) || p->abi_version != HCU_LA_ABI_VERSION) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if ((p->flags & ~kAllValidFlags) != 0u) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (p->ckpt_mode < HCU_LA_CKPT_NONE_RECOMPUTE || p->ckpt_mode > HCU_LA_CKPT_FULL_WITH_H) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    HcuLaStatus st = HCU_LA_STATUS_SUCCESS;
    if (!validate_topology(p->topo, p->variant, p->flags, &st) ||
        !validate_fusion(p->fusion, p->variant, p->flags, &st)) {
        return st;
    }

    const HcuLaTopology& t = p->topo;
    if (t.num_tokens > 0) {
        if (p->q_ptr == nullptr || p->k_ptr == nullptr || p->v_ptr == nullptr || p->o_ptr == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if ((p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) == 0u && p->decay_g_ptr == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if (p->variant != HCU_LA_VARIANT_MAMBA2 &&
            (p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) == 0u && p->beta_ptr == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if (p->variant == HCU_LA_VARIANT_GDN2 && p->write_w_ptr == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    }
    if (p->variant != HCU_LA_VARIANT_GDN2 && p->write_w_ptr != nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    // Strict checkpoint pointer tuple validation (no half-null saved factors)
    if (p->ckpt_mode == HCU_LA_CKPT_NONE_RECOMPUTE) {
        if (p->saved_factor0_ptr != nullptr || p->saved_factor1_ptr != nullptr || p->saved_h_ptr != nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    } else if (p->ckpt_mode == HCU_LA_CKPT_FACTORS_ONLY) {
        if (p->variant == HCU_LA_VARIANT_MAMBA2) {
            return HCU_LA_STATUS_UNSUPPORTED;
        }
        if (t.num_tokens > 0 && (p->saved_factor0_ptr == nullptr || p->saved_factor1_ptr == nullptr)) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if (p->saved_h_ptr != nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    } else if (p->ckpt_mode == HCU_LA_CKPT_FULL_WITH_H) {
        if (t.num_tokens > 0 && p->saved_h_ptr == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if (p->variant != HCU_LA_VARIANT_MAMBA2 && t.num_tokens > 0 &&
            (p->saved_factor0_ptr == nullptr || p->saved_factor1_ptr == nullptr)) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    }

    const std::size_t need_ws = hcu_la_fwd_workspace_bytes(p);
    if (need_ws > 0 && (p->workspace_ptr == nullptr || p->workspace_bytes < need_ws)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    // 64-bit range-overlap check across inputs, outputs, and workspace
    std::vector<MemorySpan> spans;
    spans.reserve(16);
    auto push = [&](const void* ptr, std::size_t bytes, bool writable) -> bool {
        if (ptr == nullptr || bytes == 0) {
            return true;
        }
        MemorySpan s{};
        if (!make_span(ptr, bytes, writable, &s)) {
            return false;
        }
        spans.push_back(s);
        return true;
    };

    const auto tok = static_cast<std::size_t>(t.num_tokens);
    const auto kv_tok = tok * static_cast<std::size_t>(t.householder_steps);
    const auto hq = static_cast<std::size_t>(t.num_query_heads);
    const auto hv = static_cast<std::size_t>(t.num_value_heads);
    const auto dk = static_cast<std::size_t>(t.head_dim_k);
    const auto dv = static_cast<std::size_t>(t.head_dim_v);

    std::size_t q_bytes = 0, k_bytes = 0, v_bytes = 0, o_bytes = 0;
    std::size_t g_bytes = 0, beta_bytes = 0, w_bytes = 0;
    const bool raw_bf16 =
        ((p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) && (p->fusion.gating_input_is_fp32 == 0);
    const std::size_t g_elem = raw_bf16 ? 2u : 4u;
    const std::size_t beta_in_elem =
        ((p->variant == HCU_LA_VARIANT_KDA && p->fusion.gating_input_is_fp32 == 0) || raw_bf16) ? 2u : 4u;
    const std::size_t g_per_tok =
        (p->variant == HCU_LA_VARIANT_KDA || p->variant == HCU_LA_VARIANT_GDN2) ? (dk * g_elem) : g_elem;
    const std::size_t beta_per_tok = (p->variant == HCU_LA_VARIANT_GDN2) ? (dk * beta_in_elem) : beta_in_elem;
    if (mul3_overflow(tok, hq, dk * 2u, &q_bytes) ||
        mul3_overflow(kv_tok, hq, dk * 2u, &k_bytes) ||
        mul3_overflow(kv_tok, hv, dv * 2u, &v_bytes) ||
        mul3_overflow(tok, hv, dv * 2u, &o_bytes) ||
        mul3_overflow(tok, hv, g_per_tok, &g_bytes) ||
        mul3_overflow(kv_tok, hv, beta_per_tok, &beta_bytes) ||
        mul3_overflow(tok, hv, dv * 4u, &w_bytes)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    if (!push(p->q_ptr, q_bytes, false) ||
        !push(p->k_ptr, k_bytes, false) ||
        !push(p->v_ptr, v_bytes, false) ||
        !push(p->decay_g_ptr, g_bytes, false) ||
        !push(p->beta_ptr, beta_bytes, false) ||
        !push(p->write_w_ptr, w_bytes, false) ||
        !push(p->o_ptr, o_bytes, true) ||
        !push(p->workspace_ptr, p->workspace_bytes, true) ||
        !push(p->cp_h0_ptr, p->cp_h0_bytes, true)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    const std::size_t init_elem_sz = (p->flags & HCU_LA_FLAG_INIT_STATE_BF16) ? 2u : 4u;
    const std::size_t fin_elem_sz  = (p->flags & HCU_LA_FLAG_FINAL_STATE_BF16) ? 2u : 4u;
    const std::size_t slot_elems =
        t.state_slot_stride_elems > 0
            ? static_cast<std::size_t>(t.state_slot_stride_elems)
            : (hv * dk * dv);
    const std::size_t slot_count =
        t.num_state_slots > 0
            ? static_cast<std::size_t>(t.num_state_slots)
            : static_cast<std::size_t>(t.num_sequences);
    std::size_t init_bytes = 0, fin_bytes = 0;
    if (mul3_overflow(slot_count, slot_elems, init_elem_sz, &init_bytes) ||
        mul3_overflow(slot_count, slot_elems, fin_elem_sz, &fin_bytes)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    if (p->initial_state_ptr != nullptr && p->initial_state_ptr == p->final_state_ptr) {
        // Exact in-place state update requires matching FP32/BF16 dtype
        if (init_elem_sz != fin_elem_sz) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if (!push(p->final_state_ptr, fin_bytes, true)) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    } else {
        if (!push(p->initial_state_ptr, init_bytes, false) ||
            !push(p->final_state_ptr, fin_bytes, true)) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    }

    std::size_t f0_bytes = 0, f1_bytes = 0, saved_h_bytes = 0;
    const std::size_t f1_stride =
        (p->variant == HCU_LA_VARIANT_GDN || p->variant == HCU_LA_VARIANT_GDP)
            ? 4u
            : (HCU_LA_CHUNK_SIZE * 2u);
    const auto chunks = static_cast<std::size_t>(derive_total_chunks(t));
    if (mul3_overflow(kv_tok, hv, HCU_LA_CHUNK_SIZE * 2u, &f0_bytes) ||
        mul3_overflow(kv_tok, hv, f1_stride, &f1_bytes) ||
        mul3_overflow(chunks, hv, dk * dv * 2u, &saved_h_bytes)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if ((p->saved_factor0_ptr != nullptr && !push(p->saved_factor0_ptr, f0_bytes, true)) ||
        (p->saved_factor1_ptr != nullptr && !push(p->saved_factor1_ptr, f1_bytes, true)) ||
        (p->saved_h_ptr != nullptr && !push(p->saved_h_ptr, saved_h_bytes, true))) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    return check_disjoint_writable(spans.data(), spans.size())
               ? HCU_LA_STATUS_SUCCESS
               : HCU_LA_STATUS_INVALID_VALUE;
}

HcuLaStatus validate_bwd_params(const HcuLaBwdParams* p) noexcept {
    if (p == nullptr || p->struct_size != sizeof(HcuLaBwdParams) || p->abi_version != HCU_LA_ABI_VERSION) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if ((p->flags & ~kAllValidFlags) != 0u) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (p->ckpt_mode < HCU_LA_CKPT_NONE_RECOMPUTE || p->ckpt_mode > HCU_LA_CKPT_FULL_WITH_H) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    HcuLaStatus st = HCU_LA_STATUS_SUCCESS;
    if (!validate_topology(p->topo, p->variant, p->flags, &st) ||
        !validate_fusion(p->fusion, p->variant, p->flags, &st)) {
        return st;
    }

    const HcuLaTopology& t = p->topo;
    if (t.num_tokens > 0) {
        if (p->q_ptr == nullptr || p->k_ptr == nullptr || p->v_ptr == nullptr || p->dout_ptr == nullptr ||
            p->dq_ptr == nullptr || p->dk_ptr == nullptr || p->dv_ptr == nullptr || p->dg_ptr == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if ((p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) == 0u && p->decay_g_ptr == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if (p->variant != HCU_LA_VARIANT_MAMBA2 &&
            (p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) == 0u && p->beta_ptr == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if (p->variant != HCU_LA_VARIANT_MAMBA2 && p->dbeta_ptr == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if (p->variant == HCU_LA_VARIANT_GDN2 && (p->write_w_ptr == nullptr || p->dw_ptr == nullptr)) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    }
    if (p->variant != HCU_LA_VARIANT_GDN2 && (p->write_w_ptr != nullptr || p->dw_ptr != nullptr)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (p->variant != HCU_LA_VARIANT_MAMBA2 && (p->dz_ptr != nullptr || p->dd_skip_ptr != nullptr)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    if (p->ckpt_mode == HCU_LA_CKPT_NONE_RECOMPUTE) {
        if (p->saved_factor0_ptr != nullptr || p->saved_factor1_ptr != nullptr || p->saved_h_ptr != nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    } else if (p->ckpt_mode == HCU_LA_CKPT_FACTORS_ONLY) {
        if (p->variant == HCU_LA_VARIANT_MAMBA2) {
            return HCU_LA_STATUS_UNSUPPORTED;
        }
        if (t.num_tokens > 0 && (p->saved_factor0_ptr == nullptr || p->saved_factor1_ptr == nullptr)) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if (p->saved_h_ptr != nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    } else if (p->ckpt_mode == HCU_LA_CKPT_FULL_WITH_H) {
        if (t.num_tokens > 0 && p->saved_h_ptr == nullptr) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if (p->variant != HCU_LA_VARIANT_MAMBA2 &&
            ((p->saved_factor0_ptr == nullptr) != (p->saved_factor1_ptr == nullptr))) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    }

    const std::size_t need_ws = hcu_la_bwd_workspace_bytes(p);
    if (need_ws > 0 && (p->workspace_ptr == nullptr || p->workspace_bytes < need_ws)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    std::vector<MemorySpan> spans;
    spans.reserve(18);
    auto push = [&](const void* ptr, std::size_t bytes, bool writable) -> bool {
        if (ptr == nullptr || bytes == 0) {
            return true;
        }
        MemorySpan s{};
        if (!make_span(ptr, bytes, writable, &s)) {
            return false;
        }
        spans.push_back(s);
        return true;
    };

    const auto tok = static_cast<std::size_t>(t.num_tokens);
    const auto kv_tok = tok * static_cast<std::size_t>(t.householder_steps);
    const auto hq = static_cast<std::size_t>(t.num_query_heads);
    const auto hv = static_cast<std::size_t>(t.num_value_heads);
    const auto dk = static_cast<std::size_t>(t.head_dim_k);
    const auto dv = static_cast<std::size_t>(t.head_dim_v);
    const auto nseq = static_cast<std::size_t>(t.num_sequences);
    const auto chunks = static_cast<std::size_t>(derive_total_chunks(t));
    const std::size_t dqkv_elem = p->dqkv_is_fp32 != 0 ? 4u : 2u;
    const bool raw_bf16 =
        ((p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) && (p->fusion.gating_input_is_fp32 == 0);
    const std::size_t g_in_elem = raw_bf16 ? 2u : 4u;
    const std::size_t beta_in_elem =
        ((p->variant == HCU_LA_VARIANT_KDA && p->fusion.gating_input_is_fp32 == 0) || raw_bf16) ? 2u : 4u;
    const std::size_t g_in_stride =
        (p->variant == HCU_LA_VARIANT_KDA || p->variant == HCU_LA_VARIANT_GDN2) ? (dk * g_in_elem) : g_in_elem;
    const std::size_t dg_stride =
        (p->variant == HCU_LA_VARIANT_KDA || p->variant == HCU_LA_VARIANT_GDN2) ? (dk * 4u) : 4u;
    const std::size_t beta_in_stride = (p->variant == HCU_LA_VARIANT_GDN2) ? (dk * beta_in_elem) : beta_in_elem;
    const std::size_t dbeta_stride = (p->variant == HCU_LA_VARIANT_GDN2) ? (dk * 4u) : 4u;
    const std::size_t f1_stride =
        (p->variant == HCU_LA_VARIANT_GDN || p->variant == HCU_LA_VARIANT_GDP)
            ? 4u
            : (HCU_LA_CHUNK_SIZE * 2u);
    const std::size_t init_elem = (p->flags & HCU_LA_FLAG_INIT_STATE_BF16) ? 2u : 4u;

    std::size_t q_b = 0, k_b = 0, v_b = 0, do_b = 0, g_in_b = 0, beta_in_b = 0;
    std::size_t dq_b = 0, dk_b = 0, dv_b = 0, dg_b = 0, dbeta_b = 0, dw_b = 0, dz_b = 0;
    std::size_t dh0_b = 0, h0_b = 0, f0_b = 0, f1_b = 0, sh_b = 0;
    if (mul3_overflow(tok, hq, dk * 2u, &q_b) ||
        mul3_overflow(kv_tok, hq, dk * 2u, &k_b) ||
        mul3_overflow(kv_tok, hv, dv * 2u, &v_b) ||
        mul3_overflow(tok, hv, dv * 2u, &do_b) ||
        mul3_overflow(tok, hv, g_in_stride, &g_in_b) ||
        mul3_overflow(kv_tok, hv, beta_in_stride, &beta_in_b) ||
        mul3_overflow(tok, hq, dk * dqkv_elem, &dq_b) ||
        mul3_overflow(kv_tok, hq, dk * dqkv_elem, &dk_b) ||
        mul3_overflow(kv_tok, hv, dv * 2u, &dv_b) ||
        mul3_overflow(tok, hv, dg_stride, &dg_b) ||
        mul3_overflow(kv_tok, hv, dbeta_stride, &dbeta_b) ||
        mul3_overflow(tok, hv, dv * 4u, &dw_b) ||
        mul3_overflow(tok, hv, dv * 2u, &dz_b) ||
        mul3_overflow(nseq, hv, dk * dv * 4u, &dh0_b) ||
        mul3_overflow(nseq, hv, dk * dv * init_elem, &h0_b) ||
        mul3_overflow(kv_tok, hv, HCU_LA_CHUNK_SIZE * 2u, &f0_b) ||
        mul3_overflow(kv_tok, hv, f1_stride, &f1_b) ||
        mul3_overflow(chunks, hv, dk * dv * 2u, &sh_b)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    if (!push(p->q_ptr, q_b, false) ||
        !push(p->k_ptr, k_b, false) ||
        !push(p->v_ptr, v_b, false) ||
        !push(p->decay_g_ptr, g_in_b, false) ||
        !push(p->beta_ptr, beta_in_b, false) ||
        !push(p->write_w_ptr, dw_b, false) ||
        !push(p->dout_ptr, do_b, false) ||
        !push(p->initial_state_ptr, h0_b, false) ||
        !push(p->dht_ptr, dh0_b, false) ||
        !push(p->saved_factor0_ptr, f0_b, false) ||
        !push(p->saved_factor1_ptr, f1_b, false) ||
        !push(p->saved_h_ptr, sh_b, false) ||
        !push(p->dq_ptr, dq_b, true) ||
        !push(p->dk_ptr, dk_b, true) ||
        !push(p->dv_ptr, dv_b, true) ||
        !push(p->dg_ptr, dg_b, true) ||
        !push(p->dbeta_ptr, dbeta_b, true) ||
        !push(p->dw_ptr, dw_b, true) ||
        !push(p->dz_ptr, dz_b, true) ||
        !push(p->dd_skip_ptr, (p->fusion.d_skip_per_channel != 0 ? (hv * dv * 4u) : (hv * 4u)), true) ||
        !push(p->dh0_ptr, dh0_b, true) ||
        !push(p->workspace_ptr, p->workspace_bytes, true)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    return check_disjoint_writable(spans.data(), spans.size())
               ? HCU_LA_STATUS_SUCCESS
               : HCU_LA_STATUS_INVALID_VALUE;
}

HcuLaStatus validate_recurrent_params(const HcuLaRecurrentParams* p) noexcept {
    if (p == nullptr || p->struct_size != sizeof(HcuLaRecurrentParams) ||
        p->abi_version != HCU_LA_ABI_VERSION) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if ((p->flags & ~kAllValidFlags) != 0u) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (p->batch_size <= 0 || p->query_tokens_per_seq < 1 ||
        p->query_tokens_per_seq > HCU_LA_MAX_VERIFY_TOKENS ||
        p->num_query_heads <= 0 || p->num_value_heads <= 0 ||
        (p->num_value_heads % p->num_query_heads) != 0 || p->num_value_heads > 16384) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (!valid_variant_dims(p->variant, p->head_dim_k, p->head_dim_v, p->householder_steps)) {
        return (p->variant >= HCU_LA_VARIANT_GDN && p->variant <= HCU_LA_VARIANT_GDN2)
                   ? HCU_LA_STATUS_UNSUPPORTED
                   : HCU_LA_STATUS_INVALID_VALUE;
    }

    HcuLaStatus st = HCU_LA_STATUS_SUCCESS;
    if (!validate_fusion(p->fusion, p->variant, p->flags, &st)) {
        return st;
    }
    if ((p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u && p->fusion.a_log_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    if (p->q_ptr == nullptr || p->k_ptr == nullptr || p->v_ptr == nullptr || p->o_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if ((p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) == 0u && p->decay_g_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (p->variant != HCU_LA_VARIANT_MAMBA2 &&
        (p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) == 0u && p->beta_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (p->state_in_ptr == nullptr && p->d_has_initial_state == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (p->commit_final_to_pool != 0 && p->state_out_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    // TARGET_VERIFY (`query_tokens_per_seq > 1`) must write either intermediate_states_out or state_out
    if (p->query_tokens_per_seq > 1 &&
        p->intermediate_states_out_ptr == nullptr && p->commit_final_to_pool == 0) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    // EAGLE tree verification requires intermediate_states_out_ptr so non-linear parent states can be reloaded.
    if (p->d_parent_token_idx != nullptr && p->query_tokens_per_seq > 1 &&
        p->intermediate_states_out_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (p->variant == HCU_LA_VARIANT_GDN2 && p->write_w_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (p->variant != HCU_LA_VARIANT_GDN2 && p->write_w_ptr != nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    const int64_t min_q_stride = static_cast<int64_t>(p->num_query_heads) * p->head_dim_k;
    const int64_t min_k_stride = static_cast<int64_t>(p->num_query_heads) * p->head_dim_k;
    const int64_t min_v_stride = static_cast<int64_t>(p->num_value_heads) * p->head_dim_v;
    if (p->q_row_stride_elems < 0 ||
        (p->q_row_stride_elems > 0 && (p->q_row_stride_elems < min_q_stride || (p->q_row_stride_elems & 1) != 0)) ||
        p->k_row_stride_elems < 0 ||
        (p->k_row_stride_elems > 0 && (p->k_row_stride_elems < min_k_stride || (p->k_row_stride_elems & 1) != 0)) ||
        p->v_row_stride_elems < 0 ||
        (p->v_row_stride_elems > 0 && (p->v_row_stride_elems < min_v_stride || (p->v_row_stride_elems & 1) != 0))) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    const int64_t min_slot_elems =
        static_cast<int64_t>(p->num_value_heads) * p->head_dim_k * p->head_dim_v;
    if (p->state_slot_stride_elems < 0 ||
        (p->state_slot_stride_elems > 0 &&
         (p->state_slot_stride_elems < min_slot_elems || (p->state_slot_stride_elems & 1) != 0))) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    // Check disjointness between inputs and writable o_ptr / intermediate_states_out_ptr / state_out_ptr
    const auto b = static_cast<std::size_t>(p->batch_size);
    const auto tq = static_cast<std::size_t>(p->query_tokens_per_seq);
    const auto hq = static_cast<std::size_t>(p->num_query_heads);
    const auto hv = static_cast<std::size_t>(p->num_value_heads);
    const auto dk = static_cast<std::size_t>(p->head_dim_k);
    const auto dv = static_cast<std::size_t>(p->head_dim_v);
    const auto nh = static_cast<std::size_t>(p->householder_steps);
    const std::size_t btq = b * tq;
    const std::size_t kv_rows = btq * nh;
    const std::size_t q_row_w = hq * dk;
    const std::size_t k_row_w = hq * dk;
    const std::size_t v_row_w = hv * dv;
    const std::size_t q_row_elems =
        p->q_row_stride_elems > 0 ? static_cast<std::size_t>(p->q_row_stride_elems) : q_row_w;
    const std::size_t k_row_elems =
        p->k_row_stride_elems > 0 ? static_cast<std::size_t>(p->k_row_stride_elems) : k_row_w;
    const std::size_t v_row_elems =
        p->v_row_stride_elems > 0 ? static_cast<std::size_t>(p->v_row_stride_elems) : v_row_w;
    const bool raw_bf16 =
        ((p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) && (p->fusion.gating_input_is_fp32 == 0);
    const std::size_t g_in_elem = raw_bf16 ? 2u : 4u;
    const std::size_t beta_in_elem =
        ((p->variant == HCU_LA_VARIANT_KDA && p->fusion.gating_input_is_fp32 == 0) || raw_bf16) ? 2u : 4u;
    const std::size_t g_per_tok =
        (p->variant == HCU_LA_VARIANT_KDA || p->variant == HCU_LA_VARIANT_GDN2) ? (dk * g_in_elem) : g_in_elem;
    const std::size_t beta_per_tok = (p->variant == HCU_LA_VARIANT_GDN2) ? (dk * beta_in_elem) : beta_in_elem;

    std::size_t rq_b = 0, rk_b = 0, rv_b = 0, rg_b = 0, rbeta_b = 0, rw_b = 0, ro_b = 0;
    if (!strided_span_bytes(btq, q_row_elems, q_row_w, 2u, &rq_b) ||
        !strided_span_bytes(kv_rows, k_row_elems, k_row_w, 2u, &rk_b) ||
        !strided_span_bytes(kv_rows, v_row_elems, v_row_w, 2u, &rv_b) ||
        mul3_overflow(btq, hv, g_per_tok, &rg_b) ||
        mul3_overflow(kv_rows, hv, beta_per_tok, &rbeta_b) ||
        mul3_overflow(btq, hv, dv * 4u, &rw_b) ||
        mul3_overflow(btq, hv, dv * 2u, &ro_b)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    std::vector<MemorySpan> spans;
    spans.reserve(12);
    auto push = [&](const void* ptr, std::size_t bytes, bool writable) -> bool {
        if (ptr == nullptr || bytes == 0) {
            return true;
        }
        MemorySpan s{};
        if (!make_span(ptr, bytes, writable, &s)) {
            return false;
        }
        spans.push_back(s);
        return true;
    };

    if (!push(p->q_ptr, rq_b, false) ||
        !push(p->k_ptr, rk_b, false) ||
        !push(p->v_ptr, rv_b, false) ||
        !push(p->decay_g_ptr, rg_b, false) ||
        !push(p->beta_ptr, rbeta_b, false) ||
        !push(p->write_w_ptr, rw_b, false) ||
        !push(p->o_ptr, ro_b, true)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (p->intermediate_states_out_ptr != nullptr) {
        const std::size_t inter_elem =
            (p->flags & HCU_LA_FLAG_INTERMEDIATE_STATE_BF16) ? 2u : 4u;
        std::size_t inter_b = 0;
        if (mul3_overflow(btq, hv, dk * dv * inter_elem, &inter_b) ||
            !push(p->intermediate_states_out_ptr, inter_b, true)) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    }

    const std::size_t in_elem  = (p->flags & HCU_LA_FLAG_INIT_STATE_BF16) ? 2u : 4u;
    const std::size_t out_elem = (p->flags & HCU_LA_FLAG_FINAL_STATE_BF16) ? 2u : 4u;
    const std::size_t slot_elems =
        p->state_slot_stride_elems > 0
            ? static_cast<std::size_t>(p->state_slot_stride_elems)
            : (hv * dk * dv);
    const std::size_t slots =
        p->num_state_slots > 0 ? static_cast<std::size_t>(p->num_state_slots) : b;

    std::size_t state_in_b = 0, state_out_b = 0;
    if (mul3_overflow(slots, slot_elems, in_elem, &state_in_b) ||
        mul3_overflow(slots, slot_elems, out_elem, &state_out_b)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    if (p->commit_final_to_pool != 0) {
        if (p->state_in_ptr == p->state_out_ptr) {
            if (in_elem != out_elem || !push(p->state_out_ptr, state_out_b, true)) {
                return HCU_LA_STATUS_INVALID_VALUE;
            }
        } else {
            if (!push(p->state_in_ptr, state_in_b, false) ||
                !push(p->state_out_ptr, state_out_b, true)) {
                return HCU_LA_STATUS_INVALID_VALUE;
            }
        }
    } else if (p->state_in_ptr != nullptr) {
        if (!push(p->state_in_ptr, state_in_b, false)) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    }

    return check_disjoint_writable(spans.data(), spans.size())
               ? HCU_LA_STATUS_SUCCESS
               : HCU_LA_STATUS_INVALID_VALUE;
}

std::size_t compute_fwd_workspace_bytes(const HcuLaFwdParams* p) noexcept {
    if (p == nullptr || p->topo.num_tokens <= 0) {
        return 0;
    }
    const HcuLaTopology& t = p->topo;
    std::size_t total = 0;

    if (p->variant == HCU_LA_VARIANT_KDA) {
        // KDA fuses Q/K L2Norm and raw-gate cumsum in-kernel (0 B extra staging);
        // matches device kda_fwd_workspace_bytes across varlen FULL_WITH_H and 2-stage AUTO_CP.
        std::size_t bytes = 0;
        if (t.is_varlen != 0 && p->ckpt_mode == HCU_LA_CKPT_FULL_WITH_H &&
            t.num_sequences > 0 && t.d_chunk_offsets == nullptr) {
            bytes += align_up(static_cast<std::size_t>(t.num_sequences + 1) * sizeof(int64_t), 256u);
        }
        if ((p->flags & HCU_LA_FLAG_AUTO_CP) != 0u &&
            p->ckpt_mode == HCU_LA_CKPT_NONE_RECOMPUTE &&
            (p->flags & (HCU_LA_FLAG_PAGED_INIT_STATE | HCU_LA_FLAG_PAGED_FINAL_STATE)) == 0u &&
            t.is_varlen == 0 && t.d_cache_indices == nullptr && t.d_has_initial_state == nullptr &&
            t.batch_size > 0 && t.num_value_heads > 0) {
            const int per_seq_tokens = t.num_tokens / t.batch_size;
            if (per_seq_tokens > 0) {
                const int per_seq_chunks = (per_seq_tokens + HCU_LA_CHUNK_SIZE - 1) / HCU_LA_CHUNK_SIZE;
                const int total_chunks = t.batch_size * per_seq_chunks;
                const int bh = t.batch_size * t.num_value_heads;
                if (per_seq_chunks >= 8 && bh <= 96 && total_chunks <= 65535) {
                    bytes += align_up(
                        static_cast<std::size_t>(total_chunks) *
                            static_cast<std::size_t>(t.num_value_heads) * 34816u,
                        256u);
                }
            }
        }
        return bytes;
    }

    // GDN-2 uses 0 B workspace on dense/uniform without fused QK L2-norm;
    // GDN / GDP allocate temporary A+g scratch when caller omits saved_factor0/1.
    if ((p->flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) {
        const auto tok = static_cast<std::size_t>(t.num_tokens);
        const auto kv_tok = tok * static_cast<std::size_t>(t.householder_steps);
        const auto hq = static_cast<std::size_t>(t.num_query_heads);
        const auto dk = static_cast<std::size_t>(t.head_dim_k);
        total += align_up(tok * hq * dk * 2u, 256u);     // q_norm
        total += align_up(kv_tok * hq * dk * 2u, 256u);  // k_norm
    }
    if ((p->variant == HCU_LA_VARIANT_GDN || p->variant == HCU_LA_VARIANT_GDP) &&
        p->ckpt_mode == HCU_LA_CKPT_NONE_RECOMPUTE) {
        const auto kv_tok =
            static_cast<std::size_t>(t.num_tokens) * static_cast<std::size_t>(t.householder_steps);
        const auto hv = static_cast<std::size_t>(t.num_value_heads);
        total += align_up(kv_tok * hv * HCU_LA_CHUNK_SIZE * 2u, 256u);  // internal A32
        total += align_up(kv_tok * hv * 4u, 256u);                      // internal g32
    } else if (p->variant == HCU_LA_VARIANT_GDN2 &&
               p->ckpt_mode == HCU_LA_CKPT_NONE_RECOMPUTE) {
        const auto tok = static_cast<std::size_t>(t.num_tokens);
        const auto hv = static_cast<std::size_t>(t.num_value_heads);
        total += align_up(tok * hv * HCU_LA_CHUNK_SIZE * 2u, 256u);  // internal Aqk
        total += align_up(tok * hv * HCU_LA_CHUNK_SIZE * 2u, 256u);  // internal T (inv(I+L))
    }
    return total;
}

std::size_t compute_bwd_workspace_bytes(const HcuLaBwdParams* p) noexcept {
    if (p == nullptr || p->topo.num_tokens <= 0) {
        return 0;
    }
    const HcuLaTopology& t = p->topo;
    const auto chunks = static_cast<std::size_t>(derive_total_chunks(t));
    const auto hv = static_cast<std::size_t>(t.num_value_heads);
    const auto hq = static_cast<std::size_t>(t.num_query_heads);

    if (p->variant == HCU_LA_VARIANT_KDA || p->variant == HCU_LA_VARIANT_GDN2) {
        // Matches kda_bwd C32Tape: 57,344 B (56 KiB) per 32-token chunk per vhead
        std::size_t ws = align_up(chunks * hv * 57344u, 256u);
        if (p->variant == HCU_LA_VARIANT_GDN2 && p->ckpt_mode != HCU_LA_CKPT_FULL_WITH_H) {
            const auto dk = static_cast<std::size_t>(t.head_dim_k);
            const auto dv = static_cast<std::size_t>(t.head_dim_v);
            ws += align_up(chunks * hv * dk * dv * 2u, 256u);  // internal h_ckpt for chunk-parallel GDN-2 BWD
        }
        if ((p->flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) {
            const auto tok = static_cast<std::size_t>(t.num_tokens);
            const auto dk = static_cast<std::size_t>(t.head_dim_k);
            ws += align_up(tok * hq * dk * 2u, 256u) * 2u + align_up(tok * hq * 4u, 256u) * 2u;
        }
        if (p->variant == HCU_LA_VARIANT_KDA) {
            if ((p->flags & HCU_LA_FLAG_FUSE_RAW_GATE) != 0u) {
                const auto tok = static_cast<std::size_t>(t.num_tokens);
                const auto dk = static_cast<std::size_t>(t.head_dim_k);
                ws += align_up(tok * hv * dk * sizeof(float), 256u);
            }
            if (t.is_varlen != 0 && t.num_sequences > 0 && t.d_chunk_offsets == nullptr) {
                ws += align_up(static_cast<std::size_t>(t.num_sequences + 1) * sizeof(int64_t), 256u);
            }
        }
        return ws;
    }

    // Scalar-decay family (GDN / GDP / Mamba-2): matches shrunk yw_scratch + qk_tqm_scratch contract
    std::size_t ws = 0;
    ws += align_up(chunks * hv * 8192u * 2u, 256u);  // yw_scratch (aliased in-place for dq/dk_expanded)
    const std::size_t qk_sc_raw = (chunks * hq * 5120u >= chunks * hv * 8u)
        ? (chunks * hq * 5120u)
        : (chunks * hv * 8u);
    ws += align_up(qk_sc_raw, 256u);                 // qk_tqm_scratch (safe even for gva > 640)
    if (p->ckpt_mode != HCU_LA_CKPT_FULL_WITH_H) {
        const auto dk = static_cast<std::size_t>(t.head_dim_k);
        const auto dv = static_cast<std::size_t>(t.head_dim_v);
        ws += align_up(chunks * hv * dk * dv * 2u, 256u);  // internal h_checkpoint
    }
    if ((p->flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) {
        const auto tok = static_cast<std::size_t>(t.num_tokens);
        const auto kv_tok = tok * static_cast<std::size_t>(t.householder_steps);
        const auto dk = static_cast<std::size_t>(t.head_dim_k);
        ws += align_up(tok * hq * (dk * 2u + 4u), 256u);
        ws += align_up(kv_tok * hq * (dk * 2u + 4u), 256u);
    }
    return ws;
}

std::size_t compute_fwd_cp_cache_bytes(const HcuLaFwdParams* p) noexcept {
    if (p == nullptr || (p->flags & HCU_LA_FLAG_AUTO_CP) == 0u || p->topo.num_tokens <= 0) {
        return 0;
    }
    const HcuLaTopology& t = p->topo;
    // Upper bound on Auto-CP segments
    const std::size_t max_segs = 192u;
    return max_segs * static_cast<std::size_t>(t.num_value_heads) *
           static_cast<std::size_t>(t.head_dim_k) *
           static_cast<std::size_t>(t.head_dim_v) * sizeof(float);
}

HcuLaStatus validate_fwd_strided_params(
    const HcuLaFwdParams* p,
    std::int64_t q_row_stride_elems,
    std::int64_t k_row_stride_elems,
    std::int64_t v_row_stride_elems) noexcept {
    const HcuLaStatus base_st = validate_fwd_params(p);
    if (base_st != HCU_LA_STATUS_SUCCESS) {
        return base_st;
    }
    if (q_row_stride_elems < 0 || k_row_stride_elems < 0 || v_row_stride_elems < 0 ||
        q_row_stride_elems > std::numeric_limits<int>::max() ||
        k_row_stride_elems > std::numeric_limits<int>::max() ||
        v_row_stride_elems > std::numeric_limits<int>::max()) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const HcuLaTopology& t = p->topo;
    const std::int64_t min_qk = static_cast<std::int64_t>(t.num_query_heads) * t.head_dim_k;
    const std::int64_t min_v = static_cast<std::int64_t>(t.num_value_heads) * t.head_dim_v;
    const std::int64_t qs = (q_row_stride_elems == min_qk) ? 0 : q_row_stride_elems;
    const std::int64_t ks = (k_row_stride_elems == min_qk) ? 0 : k_row_stride_elems;
    const std::int64_t vs = (v_row_stride_elems == min_v) ? 0 : v_row_stride_elems;
    if (qs == 0 && ks == 0 && vs == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
    if ((qs > 0 && qs < min_qk) || (ks > 0 && ks < min_qk) || (vs > 0 && vs < min_v)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (p->variant != HCU_LA_VARIANT_GDN || t.batch_size != 1 ||
        ((qs & 7LL) != 0LL) || ((ks & 7LL) != 0LL) || ((vs & 7LL) != 0LL)) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }
    if (t.num_tokens > 0) {
        const std::uintptr_t align16 =
            reinterpret_cast<std::uintptr_t>(p->q_ptr) |
            reinterpret_cast<std::uintptr_t>(p->k_ptr) |
            reinterpret_cast<std::uintptr_t>(p->v_ptr);
        if ((align16 & 15u) != 0u) {
            return HCU_LA_STATUS_UNSUPPORTED;
        }

        const auto tok = static_cast<std::size_t>(t.num_tokens);
        const auto kv_tok = tok * static_cast<std::size_t>(t.householder_steps);
        const auto hv = static_cast<std::size_t>(t.num_value_heads);
        const auto dk = static_cast<std::size_t>(t.head_dim_k);
        const auto dv = static_cast<std::size_t>(t.head_dim_v);
        const auto qs_eff = static_cast<std::size_t>(qs > 0 ? qs : min_qk);
        const auto ks_eff = static_cast<std::size_t>(ks > 0 ? ks : min_qk);
        const auto vs_eff = static_cast<std::size_t>(vs > 0 ? vs : min_v);

        std::size_t sq_b = 0, sk_b = 0, sv_b = 0, so_b = 0;
        if (!strided_span_bytes(tok, qs_eff, static_cast<std::size_t>(min_qk), 2u, &sq_b) ||
            !strided_span_bytes(kv_tok, ks_eff, static_cast<std::size_t>(min_qk), 2u, &sk_b) ||
            !strided_span_bytes(kv_tok, vs_eff, static_cast<std::size_t>(min_v), 2u, &sv_b) ||
            mul3_overflow(tok, hv, dv * 2u, &so_b)) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }

        std::vector<MemorySpan> spans;
        spans.reserve(10);
        auto push = [&](const void* ptr, std::size_t bytes, bool writable) -> bool {
            if (ptr == nullptr || bytes == 0) {
                return true;
            }
            MemorySpan s{};
            if (!make_span(ptr, bytes, writable, &s)) {
                return false;
            }
            spans.push_back(s);
            return true;
        };

        const std::size_t fin_elem_sz = (p->flags & HCU_LA_FLAG_FINAL_STATE_BF16) ? 2u : 4u;
        const std::size_t slot_elems =
            t.state_slot_stride_elems > 0
                ? static_cast<std::size_t>(t.state_slot_stride_elems)
                : (hv * dk * dv);
        const std::size_t slot_count =
            t.num_state_slots > 0
                ? static_cast<std::size_t>(t.num_state_slots)
                : static_cast<std::size_t>(t.num_sequences);
        std::size_t fin_b = 0;
        if (mul3_overflow(slot_count, slot_elems, fin_elem_sz, &fin_b)) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }

        if (!push(p->q_ptr, sq_b, false) ||
            !push(p->k_ptr, sk_b, false) ||
            !push(p->v_ptr, sv_b, false) ||
            !push(p->o_ptr, so_b, true) ||
            !push(p->final_state_ptr, fin_b, true) ||
            !push(p->workspace_ptr, p->workspace_bytes, true) ||
            !push(p->cp_h0_ptr, p->cp_h0_bytes, true)) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if (!check_disjoint_writable(spans.data(), spans.size())) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    }
    return HCU_LA_STATUS_SUCCESS;
}

HcuLaStatus validate_super_decode_params(const HcuLaSuperDecodeParams* p) noexcept {
    constexpr uint32_t kAllSuperFlags =
        HCU_LA_SUPER_DECODE_FLAG_CONV_SILU |
        HCU_LA_SUPER_DECODE_FLAG_USE_QK_L2NORM |
        HCU_LA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE |
        HCU_LA_SUPER_DECODE_FLAG_SSM_IS_BF16 |
        HCU_LA_SUPER_DECODE_FLAG_CONV_STATE_IS_FP32 |
        HCU_LA_SUPER_DECODE_FLAG_CONV_W_IS_FP32 |
        HCU_LA_SUPER_DECODE_FLAG_CONV_BIAS_IS_FP32 |
        HCU_LA_SUPER_DECODE_FLAG_AB_IS_FP32 |
        HCU_LA_SUPER_DECODE_FLAG_DT_BIAS_IS_FP32 |
        HCU_LA_SUPER_DECODE_FLAG_NORM_W_IS_FP32 |
        HCU_LA_SUPER_DECODE_FLAG_NORM_W_SHARED |
        HCU_LA_SUPER_DECODE_FLAG_IDX_IS_I32 |
        HCU_LA_SUPER_DECODE_FLAG_SKIP_CONV;

    if (p == nullptr || p->struct_size != sizeof(HcuLaSuperDecodeParams) ||
        p->abi_version != HCU_LA_ABI_VERSION) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if ((p->flags & ~kAllSuperFlags) != 0u) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (p->variant < HCU_LA_VARIANT_GDN || p->variant > HCU_LA_VARIANT_GDN2) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (p->batch_size < 0 || p->num_query_heads <= 0 || p->num_value_heads <= 0 ||
        (p->num_value_heads % p->num_query_heads) != 0 || p->num_value_heads > 16384 ||
        p->num_state_slots < 0 || p->num_xcds < 0) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (!std::isfinite(p->scale) || !std::isfinite(p->l2norm_eps) || p->l2norm_eps < 0.0f ||
        !std::isfinite(p->rms_eps) || p->rms_eps < 0.0f) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (p->variant != HCU_LA_VARIANT_GDN && p->variant != HCU_LA_VARIANT_KDA) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }
    if (p->batch_size == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
    if (p->q_ptr == nullptr || p->k_ptr == nullptr || p->v_ptr == nullptr ||
        p->a_ptr == nullptr || p->b_ptr == nullptr || p->a_log_ptr == nullptr ||
        p->dt_bias_ptr == nullptr || p->ssm_state_ptr == nullptr || p->out_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const bool skip_conv =
        (p->flags & HCU_LA_SUPER_DECODE_FLAG_SKIP_CONV) != 0u || (p->conv_state_ptr == nullptr);
    if (!skip_conv) {
        if (p->conv_weight_ptr == nullptr || p->conv_width <= 0) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
        if (p->conv_width < 2 || p->conv_width > 4) {
            return HCU_LA_STATUS_UNSUPPORTED;
        }
        if (p->conv_state_slot_stride_elems <= 0 ||
            p->conv_state_dim_stride_elems <= 0 ||
            p->conv_state_tok_stride_elems <= 0 ||
            p->conv_w_dim_stride_elems <= 0 ||
            p->conv_w_tok_stride_elems <= 0) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    }
    const std::int64_t min_ssm_slot = static_cast<std::int64_t>(p->num_value_heads) * 16384LL;
    if (p->ssm_slot_stride_elems < 0 ||
        (p->ssm_slot_stride_elems > 0 && p->ssm_slot_stride_elems < min_ssm_slot)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if ((reinterpret_cast<std::uintptr_t>(p->ssm_state_ptr) & 15u) != 0u ||
        (p->ssm_slot_stride_elems > 0 && ((p->ssm_slot_stride_elems & 7LL) != 0LL))) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }

    if (p->q_row_stride_elems < 0 || p->k_row_stride_elems < 0 ||
        p->v_row_stride_elems < 0 || p->z_row_stride_elems < 0 ||
        p->a_row_stride_elems < 0 || p->b_row_stride_elems < 0 ||
        p->out_row_stride_elems < 0) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    const bool is_kda = (p->variant == HCU_LA_VARIANT_KDA);
    const auto b = static_cast<std::size_t>(p->batch_size);
    const auto hq = static_cast<std::size_t>(p->num_query_heads);
    const auto hv = static_cast<std::size_t>(p->num_value_heads);
    const std::size_t min_a_elems = is_kda ? (hv * 128u) : hv;
    const std::size_t dt_elems = is_kda ? (hv * 128u) : hv;
    const auto slots = static_cast<std::size_t>(p->num_state_slots > 0 ? p->num_state_slots : p->batch_size);
    const std::size_t ssm_elem = (p->flags & HCU_LA_SUPER_DECODE_FLAG_SSM_IS_BF16) ? 2u : 4u;
    const std::size_t ab_elem = (p->flags & HCU_LA_SUPER_DECODE_FLAG_AB_IS_FP32) ? 4u : 2u;
    const std::size_t ssm_slot_elems =
        p->ssm_slot_stride_elems > 0 ? static_cast<std::size_t>(p->ssm_slot_stride_elems) : (hv * 16384u);
    const std::size_t q_row_elems =
        p->q_row_stride_elems > 0 ? static_cast<std::size_t>(p->q_row_stride_elems) : (hq * 128u);
    const std::size_t k_row_elems =
        p->k_row_stride_elems > 0 ? static_cast<std::size_t>(p->k_row_stride_elems) : (hq * 128u);
    const std::size_t v_row_elems =
        p->v_row_stride_elems > 0 ? static_cast<std::size_t>(p->v_row_stride_elems) : (hv * 128u);
    const std::size_t z_row_elems =
        p->z_row_stride_elems > 0 ? static_cast<std::size_t>(p->z_row_stride_elems) : (hv * 128u);
    const std::size_t a_row_elems =
        p->a_row_stride_elems > 0 ? static_cast<std::size_t>(p->a_row_stride_elems) : min_a_elems;
    const std::size_t b_row_elems =
        p->b_row_stride_elems > 0 ? static_cast<std::size_t>(p->b_row_stride_elems) : hv;
    const std::size_t out_row_elems =
        p->out_row_stride_elems > 0 ? static_cast<std::size_t>(p->out_row_stride_elems) : (hv * 128u);
    if (q_row_elems < hq * 128u || k_row_elems < hq * 128u ||
        v_row_elems < hv * 128u || (p->z_ptr != nullptr && z_row_elems < hv * 128u) ||
        a_row_elems < min_a_elems || b_row_elems < hv || out_row_elems < hv * 128u) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    std::size_t q_b = 0, k_b = 0, v_b = 0, z_b = 0, a_b = 0, b_b = 0;
    std::size_t ssm_b = 0, out_b = 0;
    if (!strided_span_bytes(b, q_row_elems, hq * 128u, 2u, &q_b) ||
        !strided_span_bytes(b, k_row_elems, hq * 128u, 2u, &k_b) ||
        !strided_span_bytes(b, v_row_elems, hv * 128u, 2u, &v_b) ||
        (p->z_ptr != nullptr && !strided_span_bytes(b, z_row_elems, hv * 128u, 2u, &z_b)) ||
        !strided_span_bytes(b, a_row_elems, min_a_elems, ab_elem, &a_b) ||
        !strided_span_bytes(b, b_row_elems, hv, ab_elem, &b_b) ||
        mul3_overflow(slots, ssm_slot_elems, ssm_elem, &ssm_b) ||
        !strided_span_bytes(b, out_row_elems, hv * 128u, 2u, &out_b)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }

    std::vector<MemorySpan> spans;
    spans.reserve(14);
    auto push = [&](const void* ptr, std::size_t bytes, bool writable) -> bool {
        if (ptr == nullptr || bytes == 0) {
            return true;
        }
        MemorySpan s{};
        if (!make_span(ptr, bytes, writable, &s)) {
            return false;
        }
        spans.push_back(s);
        return true;
    };

    if (!push(p->q_ptr, q_b, false) ||
        !push(p->k_ptr, k_b, false) ||
        !push(p->v_ptr, v_b, false) ||
        !push(p->z_ptr, z_b, false) ||
        !push(p->a_ptr, a_b, false) ||
        !push(p->b_ptr, b_b, false) ||
        !push(p->a_log_ptr, hv * 4u, false) ||
        !push(p->dt_bias_ptr, dt_elems * ((p->flags & HCU_LA_SUPER_DECODE_FLAG_DT_BIAS_IS_FP32) ? 4u : 2u), false) ||
        !push(p->ssm_state_ptr, ssm_b, true) ||
        !push(p->out_ptr, out_b, true)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (!skip_conv) {
        const std::size_t cs_elem = (p->flags & HCU_LA_SUPER_DECODE_FLAG_CONV_STATE_IS_FP32) ? 4u : 2u;
        std::size_t cs_b = 0;
        if (mul3_overflow(slots, static_cast<std::size_t>(p->conv_state_slot_stride_elems), cs_elem, &cs_b) ||
            !push(p->conv_state_ptr, cs_b, true)) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    }
    return check_disjoint_writable(spans.data(), spans.size())
               ? HCU_LA_STATUS_SUCCESS
               : HCU_LA_STATUS_INVALID_VALUE;
}

HcuLaStatus validate_rmsnorm_gated_bf16_params(
    const void* x_ptr,
    const void* z_ptr,
    const void* w_ptr,
    void* y_ptr,
    std::int64_t num_rows,
    int num_heads,
    int head_dim,
    float eps,
    std::int64_t x_row_stride_elems,
    std::int64_t z_row_stride_elems,
    std::int64_t y_row_stride_elems) noexcept {
    if (num_rows < 0 || num_heads <= 0 || num_heads > 16384 || head_dim <= 0 ||
        !std::isfinite(eps) || eps < 0.0f ||
        x_row_stride_elems < 0 || z_row_stride_elems < 0 || y_row_stride_elems < 0) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (head_dim != 128) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }
    if (num_rows == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
    if (x_ptr == nullptr || w_ptr == nullptr || y_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const std::int64_t min_stride = static_cast<std::int64_t>(num_heads) * 128LL;
    const std::int64_t xs = (x_row_stride_elems > 0) ? x_row_stride_elems : min_stride;
    const std::int64_t zs = (z_row_stride_elems > 0) ? z_row_stride_elems : min_stride;
    const std::int64_t ys = (y_row_stride_elems > 0) ? y_row_stride_elems : min_stride;
    if (xs < min_stride || ys < min_stride || (z_ptr != nullptr && zs < min_stride)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const std::uintptr_t align16 =
        reinterpret_cast<std::uintptr_t>(x_ptr) |
        reinterpret_cast<std::uintptr_t>(w_ptr) |
        reinterpret_cast<std::uintptr_t>(y_ptr) |
        reinterpret_cast<std::uintptr_t>(z_ptr);
    if ((xs & 7LL) != 0LL || (ys & 7LL) != 0LL || (z_ptr != nullptr && (zs & 7LL) != 0LL) ||
        (align16 & 15u) != 0u) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }
    MemorySpan spans[4]{};
    std::size_t n = 0;
    const auto rows = static_cast<std::size_t>(num_rows);
    const auto row_w = static_cast<std::size_t>(min_stride);
    std::size_t xb = 0, yb = 0;
    if (!strided_span_bytes(rows, static_cast<std::size_t>(xs), row_w, 2u, &xb) ||
        !strided_span_bytes(rows, static_cast<std::size_t>(ys), row_w, 2u, &yb) ||
        !make_span(x_ptr, xb, false, &spans[n++]) ||
        !make_span(w_ptr, 256u, false, &spans[n++]) ||
        !make_span(y_ptr, yb, true, &spans[n++])) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (z_ptr != nullptr) {
        std::size_t zb = 0;
        if (!strided_span_bytes(rows, static_cast<std::size_t>(zs), row_w, 2u, &zb) ||
            !make_span(z_ptr, zb, false, &spans[n++])) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    }
    return check_disjoint_writable(spans, n) ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_INVALID_VALUE;
}

HcuLaStatus validate_rmsnorm_gated_quant_fp8_params(
    const void* x_ptr,
    const void* z_ptr,
    const void* w_ptr,
    void* q_out_ptr,
    float* scale_out_ptr,
    std::int64_t num_rows,
    int num_heads,
    int head_dim,
    float eps,
    std::int64_t x_row_stride_elems,
    std::int64_t z_row_stride_elems,
    std::int64_t q_row_stride_elems) noexcept {
    if (num_rows < 0 || num_heads <= 0 || num_heads > 16384 || head_dim <= 0 ||
        !std::isfinite(eps) || eps < 0.0f ||
        x_row_stride_elems < 0 || z_row_stride_elems < 0 || q_row_stride_elems < 0) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (head_dim != 128) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }
    if (num_rows == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
    if (x_ptr == nullptr || w_ptr == nullptr || q_out_ptr == nullptr || scale_out_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const std::int64_t min_stride = static_cast<std::int64_t>(num_heads) * 128LL;
    const std::int64_t xs = (x_row_stride_elems > 0) ? x_row_stride_elems : min_stride;
    const std::int64_t zs = (z_row_stride_elems > 0) ? z_row_stride_elems : min_stride;
    const std::int64_t qs = (q_row_stride_elems > 0) ? q_row_stride_elems : min_stride;
    if (xs < min_stride || qs < min_stride || (z_ptr != nullptr && zs < min_stride)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const std::uintptr_t align16 =
        reinterpret_cast<std::uintptr_t>(x_ptr) |
        reinterpret_cast<std::uintptr_t>(w_ptr) |
        reinterpret_cast<std::uintptr_t>(q_out_ptr) |
        reinterpret_cast<std::uintptr_t>(z_ptr);
    if ((xs & 7LL) != 0LL || (qs & 15LL) != 0LL || (z_ptr != nullptr && (zs & 7LL) != 0LL) ||
        (align16 & 15u) != 0u || (reinterpret_cast<std::uintptr_t>(scale_out_ptr) & 3u) != 0u) {
        return HCU_LA_STATUS_UNSUPPORTED;
    }
    MemorySpan spans[5]{};
    std::size_t n = 0;
    const auto rows = static_cast<std::size_t>(num_rows);
    const auto row_w = static_cast<std::size_t>(min_stride);
    std::size_t xb = 0, qb = 0, sb = 0;
    if (!strided_span_bytes(rows, static_cast<std::size_t>(xs), row_w, 2u, &xb) ||
        !strided_span_bytes(rows, static_cast<std::size_t>(qs), row_w, 1u, &qb) ||
        mul_overflow(rows, 4u, &sb) ||
        !make_span(x_ptr, xb, false, &spans[n++]) ||
        !make_span(w_ptr, 256u, false, &spans[n++]) ||
        !make_span(q_out_ptr, qb, true, &spans[n++]) ||
        !make_span(scale_out_ptr, sb, true, &spans[n++])) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (z_ptr != nullptr) {
        std::size_t zb = 0;
        if (!strided_span_bytes(rows, static_cast<std::size_t>(zs), row_w, 2u, &zb) ||
            !make_span(z_ptr, zb, false, &spans[n++])) {
            return HCU_LA_STATUS_INVALID_VALUE;
        }
    }
    return check_disjoint_writable(spans, n) ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_INVALID_VALUE;
}

HcuLaStatus validate_qk_l2norm_fwd_params(
    const void* q_ptr,
    const void* k_ptr,
    void* q_norm_ptr,
    void* k_norm_ptr,
    float* q_rstd_ptr,
    float* k_rstd_ptr,
    std::int64_t num_rows,
    int num_query_heads,
    float eps) noexcept {
    if (num_rows < 0 || num_query_heads <= 0 || num_query_heads > 16384 ||
        !std::isfinite(eps) || eps < 0.0f) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (num_rows == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
    if (q_ptr == nullptr || k_ptr == nullptr || q_norm_ptr == nullptr || k_norm_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const std::uintptr_t align4 =
        reinterpret_cast<std::uintptr_t>(q_ptr) |
        reinterpret_cast<std::uintptr_t>(k_ptr) |
        reinterpret_cast<std::uintptr_t>(q_norm_ptr) |
        reinterpret_cast<std::uintptr_t>(k_norm_ptr) |
        reinterpret_cast<std::uintptr_t>(q_rstd_ptr) |
        reinterpret_cast<std::uintptr_t>(k_rstd_ptr);
    if ((align4 & 3u) != 0u) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const auto rows = static_cast<std::size_t>(num_rows);
    const auto hq = static_cast<std::size_t>(num_query_heads);
    std::size_t qk_b = 0, rstd_b = 0;
    if (mul3_overflow(rows, hq, 256u, &qk_b) || mul3_overflow(rows, hq, 4u, &rstd_b)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    MemorySpan spans[6]{};
    std::size_t n = 0;
    if (!make_span(q_ptr, qk_b, false, &spans[n++]) ||
        !make_span(k_ptr, qk_b, false, &spans[n++]) ||
        !make_span(q_norm_ptr, qk_b, true, &spans[n++]) ||
        !make_span(k_norm_ptr, qk_b, true, &spans[n++])) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (q_rstd_ptr != nullptr && !make_span(q_rstd_ptr, rstd_b, true, &spans[n++])) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (k_rstd_ptr != nullptr && !make_span(k_rstd_ptr, rstd_b, true, &spans[n++])) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    return check_disjoint_writable(spans, n) ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_INVALID_VALUE;
}

HcuLaStatus validate_qk_l2norm_bwd_params(
    const void* q_norm_ptr,
    const void* k_norm_ptr,
    const float* q_rstd_ptr,
    const float* k_rstd_ptr,
    const void* dq_norm_ptr,
    const void* dk_norm_ptr,
    void* dq_ptr,
    void* dk_ptr,
    std::int64_t num_rows,
    int num_query_heads) noexcept {
    if (num_rows < 0 || num_query_heads <= 0 || num_query_heads > 16384) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    if (num_rows == 0) {
        return HCU_LA_STATUS_SUCCESS;
    }
    if (q_norm_ptr == nullptr || k_norm_ptr == nullptr || q_rstd_ptr == nullptr ||
        k_rstd_ptr == nullptr || dq_norm_ptr == nullptr || dk_norm_ptr == nullptr ||
        dq_ptr == nullptr || dk_ptr == nullptr) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const std::uintptr_t align4 =
        reinterpret_cast<std::uintptr_t>(q_norm_ptr) |
        reinterpret_cast<std::uintptr_t>(k_norm_ptr) |
        reinterpret_cast<std::uintptr_t>(q_rstd_ptr) |
        reinterpret_cast<std::uintptr_t>(k_rstd_ptr) |
        reinterpret_cast<std::uintptr_t>(dq_norm_ptr) |
        reinterpret_cast<std::uintptr_t>(dk_norm_ptr) |
        reinterpret_cast<std::uintptr_t>(dq_ptr) |
        reinterpret_cast<std::uintptr_t>(dk_ptr);
    if ((align4 & 3u) != 0u) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    const auto rows = static_cast<std::size_t>(num_rows);
    const auto hq = static_cast<std::size_t>(num_query_heads);
    std::size_t qk_b = 0, rstd_b = 0;
    if (mul3_overflow(rows, hq, 256u, &qk_b) || mul3_overflow(rows, hq, 4u, &rstd_b)) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    MemorySpan spans[8]{};
    std::size_t n = 0;
    if (!make_span(q_norm_ptr, qk_b, false, &spans[n++]) ||
        !make_span(k_norm_ptr, qk_b, false, &spans[n++]) ||
        !make_span(q_rstd_ptr, rstd_b, false, &spans[n++]) ||
        !make_span(k_rstd_ptr, rstd_b, false, &spans[n++]) ||
        !make_span(dq_norm_ptr, qk_b, false, &spans[n++]) ||
        !make_span(dk_norm_ptr, qk_b, false, &spans[n++]) ||
        !make_span(dq_ptr, qk_b, true, &spans[n++]) ||
        !make_span(dk_ptr, qk_b, true, &spans[n++])) {
        return HCU_LA_STATUS_INVALID_VALUE;
    }
    return check_disjoint_writable(spans, n) ? HCU_LA_STATUS_SUCCESS : HCU_LA_STATUS_INVALID_VALUE;
}

}  // namespace hcu_la::common
