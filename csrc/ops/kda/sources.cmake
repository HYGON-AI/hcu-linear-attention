# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# KDA (Kimi Delta Attention, C=32, K=128, V=128) sources for gfx936 / gfx938.
# Included from root CMakeLists.txt after add_host_tu / add_hip_tu helpers are defined.

add_host_tu("kda_dispatch"    "${PROJECT_CSRC}/ops/kda/kda_dispatch.cpp")

add_hip_tu("kda_fwd_gfx938"          "${PROJECT_CSRC}/ops/kda/gfx936-gfx938/kda_fwd_gfx938.cpp")
add_hip_tu("kda_bwd_gfx938"          "${PROJECT_CSRC}/ops/kda/gfx936-gfx938/kda_bwd_gfx938.cpp")
add_hip_tu("kda_infer_gfx938"        "${PROJECT_CSRC}/ops/kda/gfx936-gfx938/kda_infer_gfx938.cpp")
add_hip_tu("kda_super_decode_gfx938" "${PROJECT_CSRC}/ops/kda/gfx936-gfx938/kda_super_decode_gfx938.cpp")
