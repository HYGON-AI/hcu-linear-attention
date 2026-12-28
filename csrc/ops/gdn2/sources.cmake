# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# GDN-2 (C=32, K=128, V=128, channel-wise g, erase b, write w, kkt_frob SAFE_GATE) sources.

add_host_tu("gdn2_dispatch" "${PROJECT_CSRC}/ops/gdn2/gdn2_dispatch.cpp")

add_hip_tu("gdn2_fwd_gfx938"   "${PROJECT_CSRC}/ops/gdn2/gfx936-gfx938/gdn2_fwd_gfx938.cpp")
add_hip_tu("gdn2_bwd_gfx938"   "${PROJECT_CSRC}/ops/gdn2/gfx936-gfx938/gdn2_bwd_gfx938.cpp")
add_hip_tu("gdn2_infer_gfx938" "${PROJECT_CSRC}/ops/gdn2/gfx936-gfx938/gdn2_infer_gfx938.cpp")
