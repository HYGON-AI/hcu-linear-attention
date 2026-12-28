// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "hcu_la_c_api.h"

namespace hcu_la::ops::kda::gfx938 {

// 4-in-1 fused KDA SuperDecode (strided split + causal_conv1d_update + V-first KDA decode
// with channel-wise decay + RMSNormGated; 0 B workspace, 0 atomics, HIP-Graph safe).
HcuLaStatus launch_kda_super_decode(const HcuLaSuperDecodeParams* params, hipStream_t stream);

}  // namespace hcu_la::ops::kda::gfx938
