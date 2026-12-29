#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
arch=$1
mode=$2
[[ $arch == gfx938 || $arch == gfx936 ]]
mkdir reports
unset PYTHONPATH HCU_LA_LIB_PATH PYTHONHOME

verify_bundle() (
  cd "$1"
  sha256sum --strict -c SHA256SUMS
  grep -Fx "git_sha=$2" BUILD_INFO.txt
  grep -Fx "arch=$arch" BUILD_INFO.txt
  chmod +x test_*
)
verify_wheel() (
  cd "$1"
  sha256sum --strict -c SHA256SUMS
  grep -Fx "git_sha=$2" BUILD_INFO.txt
)
verify_bundle candidate "${CANDIDATE_SHA:-$GITHUB_SHA}"
verify_wheel wheel "${CANDIDATE_SHA:-$GITHUB_SHA}"
if [[ $mode == compare ]]; then
  verify_bundle base "$BASE_SHA"
  verify_wheel base-wheel "$BASE_SHA"
fi
if [[ $mode != verify ]]; then
  # Keep the Python wrapper paired with its own native binary in each subprocess.
  python3 -I -m pip install --no-index --no-deps --target candidate/python wheel/packages/*.whl
  if [[ $mode == compare ]]; then
    python3 -I -m pip install --no-index --no-deps --target base/python base-wheel/packages/*.whl
  fi
fi

# All containers using a card share this host directory.
exec 9>"${HCU_LOCK_DIR:-/var/lock}/silicon-$arch.lock"
flock -w 300 9
start=$(date '+%Y-%m-%d %H:%M:%S.%6N')
dmesg --since "$start" >/dev/null
tmp=$(mktemp -d)
finish() {
  result=$?
  trap - EXIT
  rm -rf -- "$tmp"
  if ! dmesg --since "$start" | python3 ci/accept.py health > reports/health.txt; then
    cat reports/health.txt
    echo "::error::Driver fault or unreadable kernel log"
    exit 1
  fi
  cat reports/health.txt
  if [[ $result == 0 && $mode == verify ]]; then
    (cd candidate && sha256sum --strict -c SHA256SUMS && sha256sum SHA256SUMS > ../reports/verified.sha256)
    (cd wheel && sha256sum --strict -c SHA256SUMS && sha256sum SHA256SUMS > ../reports/verified_wheel.sha256)
  fi
  exit "$result"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
timeout -k 10 60 python3 -I ci/accept.py probe "$arch"

case "$mode" in
  verify)
    timeout -k 10 600 candidate/test_hcu_la_c11_header
    LD_LIBRARY_PATH="$PWD/candidate${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      timeout -k 10 600 candidate/test_hcu_la_c_api_host
    timeout -k 10 600 candidate/test_kda_e2e --mode=all --smoke=0
    # Each GDN mode returns early. Combining flags silently skips coverage.
    for suite in api-check-only vram-audit self-test decode-test decode-paged-test fwd-paged-test; do
      timeout -k 10 600 candidate/test_gdn_e2e "--$suite=1"
    done
    python3 -m venv --system-site-packages "$tmp/venv"
    py="$tmp/venv/bin/python"
    "$py" -I -m pip install --no-index --no-deps --force-reinstall "$PWD"/wheel/packages/*.whl
    root=$PWD
    (cd "$tmp" && HCU_LA_RUN_GPU_TESTS=1 timeout -k 10 900 "$py" -I "$root/ci/accept.py" wheel "$arch")
    ;;
  compare) timeout -k 10 180 python3 ci/perf.py compare "$arch" ;;
  nightly) timeout -k 10 6000 python3 ci/perf.py nightly "$arch" ;;
  *) exit 2 ;;
esac
