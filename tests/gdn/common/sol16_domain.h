// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

// Validation harness only. Production ABI and default small CHECK stay intact.
inline bool sol16_check_domain(int hq, int hv,
                               const std::vector<std::int64_t>& cu) {
#if defined(FLASHQLA_VALIDATE_SOL16)
    if (hq != 4 || hv != 16 || cu.size() < 2 || cu.front() != 0)
        return false;
    const auto n = cu[1];
    if (n <= 0) return false;
    for (std::size_t s = 1; s < cu.size(); ++s)
        if (cu[s] != std::int64_t(s) * n) return false;
    const auto sequences = cu.size() - 1;
#define SOL16_CASE(B, T) if (sequences == B && n == T) return true;
#include "sol16_domain.def"
#undef SOL16_CASE
#else
    (void)hq; (void)hv; (void)cu;
#endif
    return false;
}
