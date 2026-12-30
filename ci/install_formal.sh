#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

src="${1:-.ci-formal-src}"
test -d "$src"

if python3 -c 'import setuptools, wheel' 2>/dev/null; then
  python3 -m pip install --no-build-isolation "$src"
else
  python3 -m pip install "$src"
fi
PATH="$HOME/.local/bin:$PATH" command -v hcu-formal-accept >/dev/null
