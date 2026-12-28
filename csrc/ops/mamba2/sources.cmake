# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Mamba-2 SSD (C=32, K,V in {64, 128}) sources for gfx936 / gfx938.

add_host_tu("mamba2_dispatch" "${PROJECT_CSRC}/ops/mamba2/mamba2_dispatch.cpp")

add_hip_tu("mamba2_fwd_gfx938"   "${PROJECT_CSRC}/ops/mamba2/gfx936-gfx938/mamba2_fwd_gfx938.cpp")
add_hip_tu("mamba2_bwd_gfx938"   "${PROJECT_CSRC}/ops/mamba2/gfx936-gfx938/mamba2_bwd_gfx938.cpp")
add_hip_tu("mamba2_infer_gfx938" "${PROJECT_CSRC}/ops/mamba2/gfx936-gfx938/mamba2_infer_gfx938.cpp")
