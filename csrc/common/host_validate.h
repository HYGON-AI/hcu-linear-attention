// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include "hcu_la_c_api.h"

namespace hcu_la::common {

struct MemorySpan {
    std::uintptr_t begin;
    std::uintptr_t end;
    bool writable;
};

// Returns false if [ptr, ptr + bytes) overflows 64-bit address space or is null with non-zero bytes.
bool make_span(const void* ptr, std::size_t bytes, bool writable, MemorySpan* out) noexcept;

// Checks all spans for:
//   1. No overlap between any two writable spans.
//   2. No overlap between any writable span and any read-only span.
bool check_disjoint_writable(const MemorySpan* spans, std::size_t count) noexcept;

HcuLaStatus validate_fwd_params(const HcuLaFwdParams* p) noexcept;
HcuLaStatus validate_bwd_params(const HcuLaBwdParams* p) noexcept;
HcuLaStatus validate_recurrent_params(const HcuLaRecurrentParams* p) noexcept;

std::size_t compute_fwd_workspace_bytes(const HcuLaFwdParams* p) noexcept;
std::size_t compute_bwd_workspace_bytes(const HcuLaBwdParams* p) noexcept;
std::size_t compute_fwd_cp_cache_bytes(const HcuLaFwdParams* p) noexcept;

}  // namespace hcu_la::common
