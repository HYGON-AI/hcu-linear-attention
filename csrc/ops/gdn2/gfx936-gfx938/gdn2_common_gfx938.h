// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Shared GDN-2 (C=32, K=128, V=128, channel-wise g, erase b, write w, kkt_frob SAFE_GATE)
// contracts for gfx936 and gfx938.

#pragma once

#include "ops/common/gfx936-gfx938/chunk32_primitives_gfx938.h"

namespace hcu_la::ops::gdn2::gfx938 {

namespace cprim = ::hcu_la::ops::common::gfx938;

inline constexpr int kChunkSize = HCU_LA_CHUNK_SIZE;  // 32
inline constexpr int kHeadDim = 128;
inline constexpr std::size_t kGdn2TapeStrideBytes = 57344u;

struct Gdn2BwdWorkspace {
    std::size_t total_bytes = 0u;
    std::size_t tape_off = 0u;
    std::size_t tape_bytes = 0u;
    std::size_t h_ckpt_off = 0u;
    std::size_t h_ckpt_bytes = 0u;
};

inline Gdn2BwdWorkspace plan_gdn2_bwd_workspace(const HcuLaBwdParams* p) noexcept {
    Gdn2BwdWorkspace ws{};
    if (p == nullptr || p->topo.num_tokens <= 0) {
        return ws;
    }
    const HcuLaTopology& t = p->topo;
    const auto chunks = static_cast<std::size_t>(cprim::derive_chunks(t, kChunkSize));
    const auto hv = static_cast<std::size_t>(t.num_value_heads);
    const auto hq = static_cast<std::size_t>(t.num_query_heads);
    const auto dk = static_cast<std::size_t>(t.head_dim_k);
    const auto dv = static_cast<std::size_t>(t.head_dim_v);

    std::size_t cur = 0u;
    ws.tape_off = cur;
    ws.tape_bytes = cprim::align_up(chunks * hv * kGdn2TapeStrideBytes);
    cur += ws.tape_bytes;

    if (p->ckpt_mode != HCU_LA_CKPT_FULL_WITH_H) {
        ws.h_ckpt_off = cur;
        ws.h_ckpt_bytes = cprim::align_up(chunks * hv * dk * dv * 2u);
        cur += ws.h_ckpt_bytes;
    }
    if ((p->flags & HCU_LA_FLAG_USE_QK_L2NORM) != 0u) {
        const auto tok = static_cast<std::size_t>(t.num_tokens);
        cur += cprim::align_up(tok * hq * dk * 2u) * 2u + cprim::align_up(tok * hq * 4u) * 2u;
    }
    ws.total_bytes = cur;
    return ws;
}

std::size_t gdn2_fwd_workspace_bytes(const HcuLaFwdParams* p) noexcept;
HcuLaStatus launch_gdn2_fwd(const HcuLaFwdParams* p, hipStream_t stream);

std::size_t gdn2_bwd_workspace_bytes(const HcuLaBwdParams* p) noexcept;
HcuLaStatus launch_gdn2_bwd(const HcuLaBwdParams* p, hipStream_t stream);

HcuLaStatus launch_gdn2_recurrent(const HcuLaRecurrentParams* p, hipStream_t stream);

}  // namespace hcu_la::ops::gdn2::gfx938
