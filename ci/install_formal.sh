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
token="${FETCH_FINGER:-}"
if [[ -n "$token" ]]; then
  auth=$(printf 'x-access-token:%s' "$token" | base64 | tr -d '\r\n')
  GIT_TERMINAL_PROMPT=0 \
  GIT_CONFIG_COUNT=1 \
  GIT_CONFIG_KEY_0="http.https://github.com/.extraheader" \
  GIT_CONFIG_VALUE_0="Authorization: Basic $auth" \
    git clone "${clone_args[@]}" "$repo" "$tmp/src"
  unset auth token FETCH_FINGER
else
  GIT_TERMINAL_PROMPT=0 git clone "${clone_args[@]}" "$repo" "$tmp/src"
fi

if python3 -c 'import setuptools, wheel' 2>/dev/null; then
  python3 -m pip install --no-build-isolation "$tmp/src"
else
  python3 -m pip install "$tmp/src"
fi
PATH="$HOME/.local/bin:$PATH" command -v hcu-formal-accept >/dev/null
