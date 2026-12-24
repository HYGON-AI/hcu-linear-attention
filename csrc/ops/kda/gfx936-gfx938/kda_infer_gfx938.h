// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// KDA Recurrent Inference (SGLang DECODE T_q=1 & TARGET_VERIFY T_q=1..16
// linear MTP chain + EAGLE tree, strictly 0 B workspace & 0 B LDS)
// for gfx936 and gfx938.

#pragma once

#include "ops/kda/gfx936-gfx938/kda_common_gfx938.h"

namespace hcu_la::ops::kda::gfx938 {

// Declaration lives in kda_common_gfx938.h:
//   HcuLaStatus launch_kda_recurrent(const KdaRecurrentParams& params, hipStream_t stream);

}  // namespace hcu_la::ops::kda::gfx938
