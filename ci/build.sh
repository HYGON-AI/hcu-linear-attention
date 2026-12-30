#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if [[ -f /opt/dtk/env.sh ]]; then
  # shellcheck disable=SC1091
  source /opt/dtk/env.sh
fi

[[ $1 == 938 || $1 == 936 ]]
arch=gfx$1
build=build_$1
mkdir -p "$build" reports bundle bundle/packages
cmake -S . -B "$build" -DGFX_VERSION="$1" -DCMAKE_BUILD_TYPE=Release

cmake --build "$build" -j "${HCU_LA_BUILD_JOBS:-8}"
python3 gates/check_asm_gates_gfx938.py --build-dir "$build" --arch "$arch" \
  --require-kernels kda-all  --json-out reports/isa.json

cp "$build"/{libhcu_linear_attn.so,test_hcu_la_c11_header,test_hcu_la_c_api_host,test_kda_e2e,test_gdn_e2e} bundle/
lib=$PWD/bundle/libhcu_linear_attn.so
nm -D --defined-only "$lib" | awk '{print $2, $3}' | LC_ALL=C sort > reports/exports.txt
grep -oE 'hcu_la_[a-z0-9_]+\(' include/hcu_la_c_api.h | sed 's/^/T /;s/($//' | LC_ALL=C sort > reports/api.txt
[[ $(wc -l < reports/api.txt) == 26 ]]
diff -u reports/api.txt reports/exports.txt

sha=$(git rev-parse HEAD)
build_info="$PWD/bundle/BUILD_INFO.txt"
export HCU_LA_LOCAL_VERSION=rocm7.$arch
unset HCU_LA_VERSION HCU_LA_EXPECT_TAG
if [[ -n "${EXPECT_TAG:-}" ]]; then
  export HCU_LA_EXPECT_TAG="$EXPECT_TAG"
else
  base=$(python3 -c 'import setup; print(setup.BASE_VERSION)')
  export HCU_LA_VERSION="$base.dev${DEV_DATE:-$(date -u +%Y%m%d)}"
  HCU_LA_LOCAL_VERSION+=.g${sha:0:7}
fi
version=$(python3 -c 'import setup; print(setup.resolve_package_version())')
rocm_root="${ROCM_PATH:-${DTK_ROOT:-}}"
if [[ -z "$rocm_root" ]]; then
  if [[ -d /opt/dtk ]]; then rocm_root=/opt/dtk; else rocm_root=/opt/rocm; fi
fi
rocm=unknown
for ver_file in "$rocm_root/.info/version" "$rocm_root/.info/rocm_version" "$rocm_root/.dtk_version"; do
  if [[ -f "$ver_file" ]]; then
    rocm=$(sed -n '1p' "$ver_file" | tr -d '\r')
    break
  fi
done
clang_bin=""
for cand in "$rocm_root/aillvm/bin/clang++" "$rocm_root/llvm/bin/clang++" "$(command -v clang++ 2>/dev/null || true)"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    clang_bin="$cand"
    break
  fi
done
clang=$(if [[ -n "$clang_bin" ]]; then "$clang_bin" --version | sed -n '1s/ (.*)$//p'; else echo unknown; fi)
git_ref=${GITHUB_REF_NAME:-$(git rev-parse --abbrev-ref HEAD)}

cat > "$build_info" <<EOF
version=$version
git_sha=$sha
git_ref=$git_ref
arch=$arch
rocm_path=$rocm_root
rocm_version=$rocm
clang_version=$clang
code_object=6
lib_sha256=$(sha256sum "$lib" | cut -d' ' -f1)
EOF

sdk="hcu-linear-attention-sdk-${version%+*}-rocm7-$arch-linux_x86_64"
mkdir -p "$sdk"/{include,lib}
cp include/hcu_la_c_api.h "$sdk/include/"
cp "$lib" "$build/libhcu_linear_attn.a" "$sdk/lib/"
cp LICENSE NOTICE "$build_info" "$sdk/"
tar -czf "bundle/packages/$sdk.tar.gz" "$sdk"
