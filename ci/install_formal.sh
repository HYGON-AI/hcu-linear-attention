#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

repo="${HCU_ASM_VERIFY_REPO:-https://github.com/HYGON-AI/hcu-asm-verify.git}"
ref="${HCU_ASM_VERIFY_REF:-}"
tmp=$(mktemp -d "${RUNNER_TEMP:-/tmp}/hcu-asm-verify.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

clone_args=(--depth 1)
if [[ -n "$ref" ]]; then
  clone_args+=(--branch "$ref")
fi
git clone "${clone_args[@]}" "$repo" "$tmp/src"

if python3 -c 'import setuptools, wheel' 2>/dev/null; then
  python3 -m pip install --no-build-isolation "$tmp/src"
else
  python3 -m pip install "$tmp/src"
fi
PATH="$HOME/.local/bin:$PATH" command -v hcu-formal-accept >/dev/null
