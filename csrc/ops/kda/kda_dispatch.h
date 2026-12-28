// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include "hcu_la_c_api.h"

namespace hcu_la::ops::kda {

std::size_t fwd_workspace_bytes(const HcuLaFwdParams* params) noexcept;
std::size_t fwd_cp_cache_bytes(const HcuLaFwdParams* params) noexcept;
HcuLaStatus fwd_run(const HcuLaFwdParams* params, hipStream_t stream);

std::size_t bwd_workspace_bytes(const HcuLaBwdParams* params) noexcept;
HcuLaStatus bwd_run(const HcuLaBwdParams* params, hipStream_t stream);

HcuLaStatus recurrent_run(const HcuLaRecurrentParams* params, hipStream_t stream);
HcuLaStatus super_decode_run(const HcuLaSuperDecodeParams* params, hipStream_t stream);

}  // namespace hcu_la::ops::kda
