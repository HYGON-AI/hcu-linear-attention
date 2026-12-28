// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "ops/gdp/gdp_dispatch.h"
#include "ops/gdp/gfx936-gfx938/gdp_common_gfx938.h"

namespace hcu_la::ops::gdp {

std::size_t fwd_workspace_bytes(const HcuLaFwdParams* params) noexcept {
    return gfx938::gdp_fwd_workspace_bytes(params);
}

HcuLaStatus fwd_run(const HcuLaFwdParams* params, hipStream_t stream) {
    return gfx938::launch_gdp_fwd(params, stream);
}

std::size_t bwd_workspace_bytes(const HcuLaBwdParams* params) noexcept {
    return gfx938::gdp_bwd_workspace_bytes(params);
}

HcuLaStatus bwd_run(const HcuLaBwdParams* params, hipStream_t stream) {
    return gfx938::launch_gdp_bwd(params, stream);
}

HcuLaStatus recurrent_run(const HcuLaRecurrentParams* params, hipStream_t stream) {
    return gfx938::launch_gdp_recurrent(params, stream);
}

}  // namespace hcu_la::ops::gdp
