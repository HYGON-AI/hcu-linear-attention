// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "ops/gdn2/gdn2_dispatch.h"
#include "ops/gdn2/gfx936-gfx938/gdn2_common_gfx938.h"

namespace hcu_la::ops::gdn2 {

std::size_t fwd_workspace_bytes(const HcuLaFwdParams* params) noexcept {
    return gfx938::gdn2_fwd_workspace_bytes(params);
}

HcuLaStatus fwd_run(const HcuLaFwdParams* params, hipStream_t stream) {
    return gfx938::launch_gdn2_fwd(params, stream);
}

std::size_t bwd_workspace_bytes(const HcuLaBwdParams* params) noexcept {
    return gfx938::gdn2_bwd_workspace_bytes(params);
}

HcuLaStatus bwd_run(const HcuLaBwdParams* params, hipStream_t stream) {
    return gfx938::launch_gdn2_bwd(params, stream);
}

HcuLaStatus recurrent_run(const HcuLaRecurrentParams* params, hipStream_t stream) {
    return gfx938::launch_gdn2_recurrent(params, stream);
}

}  // namespace hcu_la::ops::gdn2
