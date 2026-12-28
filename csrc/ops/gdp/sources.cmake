# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Gated DeltaProduct (GDP, K=128, V=128, n_h in {2, 3, 4}) sources for gfx936 / gfx938.

add_host_tu("gdp_dispatch" "${PROJECT_CSRC}/ops/gdp/gdp_dispatch.cpp")

add_hip_tu("gdp_fwd_gfx938"   "${PROJECT_CSRC}/ops/gdp/gfx936-gfx938/gdp_fwd_gfx938.cpp")
add_hip_tu("gdp_bwd_gfx938"   "${PROJECT_CSRC}/ops/gdp/gfx936-gfx938/gdp_bwd_gfx938.cpp")
add_hip_tu("gdp_infer_gfx938" "${PROJECT_CSRC}/ops/gdp/gfx936-gfx938/gdp_infer_gfx938.cpp")
