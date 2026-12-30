#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

rm -rf wheel
mkdir -p wheel/packages
sha=$(git rev-parse HEAD)
src_root="${WHEEL_STAGING_DIR:-incoming}"

declare -A lib_sha rocm_ver clang_ver
for arch in gfx938 gfx936; do
  dir="$src_root/bundle-$arch"
  (
    cd "$dir"
    sha256sum --strict -c SHA256SUMS
    grep -Fx "git_sha=$sha" BUILD_INFO.txt
    grep -Fx "arch=$arch" BUILD_INFO.txt
  )
  lib_sha[$arch]=$(awk '/^lib_sha256=/{sub(/^[^=]*=/,""); print}' "$dir/BUILD_INFO.txt")
  rocm_ver[$arch]=$(awk '/^rocm_version=/{sub(/^[^=]*=/,""); print}' "$dir/BUILD_INFO.txt")
  clang_ver[$arch]=$(awk '/^clang_version=/{sub(/^[^=]*=/,""); print}' "$dir/BUILD_INFO.txt")
done

lib938="$(cd "$src_root/bundle-gfx938" && pwd)/libhcu_linear_attn.so"
lib936="$(cd "$src_root/bundle-gfx936" && pwd)/libhcu_linear_attn.so"
export HCU_LA_PREBUILT_LIBS="gfx938=$lib938,gfx936=$lib936"
export HCU_LA_BUILD_INFO="$PWD/wheel/BUILD_INFO.txt"
export HCU_LA_LOCAL_VERSION=rocm7
unset HCU_LA_PREBUILT_LIB HCU_LA_VERSION HCU_LA_EXPECT_TAG
if [[ -n "${EXPECT_TAG:-}" ]]; then
  export HCU_LA_EXPECT_TAG="$EXPECT_TAG"
else
  base=$(python3 -c 'import setup; print(setup.BASE_VERSION)')
  export HCU_LA_VERSION="$base.dev${DEV_DATE:-$(date -u +%Y%m%d)}"
  HCU_LA_LOCAL_VERSION+=.g${sha:0:7}
fi
version=$(python3 -c 'import setup; print(setup.resolve_package_version())')
git_ref=${GITHUB_REF_NAME:-$(git rev-parse --abbrev-ref HEAD)}

cat > "$HCU_LA_BUILD_INFO" <<EOF
version=$version
git_sha=$sha
git_ref=$git_ref
arches=gfx938,gfx936
rocm_version_gfx938=${rocm_ver[gfx938]}
rocm_version_gfx936=${rocm_ver[gfx936]}
clang_version_gfx938=${clang_ver[gfx938]}
clang_version_gfx936=${clang_ver[gfx936]}
code_object=6
lib_sha256_gfx938=${lib_sha[gfx938]}
lib_sha256_gfx936=${lib_sha[gfx936]}
EOF

python3 -m pip wheel . --no-deps --no-build-isolation --no-index -w wheel/packages
wheel="wheel/packages/hcu_linear_attention-$version-py3-none-linux_x86_64.whl"
unzip -p "$wheel" '*hcu_linear_attn/lib/gfx938/libhcu_linear_attn.so' | cmp "$lib938" -
unzip -p "$wheel" '*hcu_linear_attn/lib/gfx936/libhcu_linear_attn.so' | cmp "$lib936" -
unzip -p "$wheel" '*hcu_linear_attn/lib/BUILD_INFO.txt' | cmp "$HCU_LA_BUILD_INFO" -
unzip -p "$wheel" '*hcu_linear_attn/include/hcu_la_c_api.h' | cmp include/hcu_la_c_api.h -

(cd wheel && sha256sum BUILD_INFO.txt packages/* > SHA256SUMS)
if [[ -n "${WHEEL_STAGING_DIR:-}" ]]; then
  rm -rf "$WHEEL_STAGING_DIR/wheel-bundle"
  mkdir -p "$WHEEL_STAGING_DIR"
  cp -a wheel "$WHEEL_STAGING_DIR/wheel-bundle"
fi
