#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"

GFX_VERSION="${GFX_VERSION:-938}"
CMAKE_ARGS=("$@")
HAS_GFX_ARG=0
IS_HOST_ONLY=0
for arg in "${CMAKE_ARGS[@]}"; do
    if [[ "$arg" == -DGFX_VERSION=* ]]; then
        HAS_GFX_ARG=1
    elif [[ "$arg" == -DHCU_LA_HOST_ONLY=ON* || "$arg" == -DHCU_LA_HOST_ONLY=1* ]]; then
        IS_HOST_ONLY=1
    fi
done
if [[ "$HAS_GFX_ARG" -eq 0 && "$IS_HOST_ONLY" -eq 0 ]]; then
    CMAKE_ARGS+=("-DGFX_VERSION=${GFX_VERSION}")
fi

JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)"
if command -v ninja >/dev/null 2>&1; then
    cmake -G Ninja -S "${ROOT_DIR}" -B "${BUILD_DIR}" "${CMAKE_ARGS[@]}"
else
    cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" "${CMAKE_ARGS[@]}"
fi
cmake --build "${BUILD_DIR}" -j"${JOBS}"
