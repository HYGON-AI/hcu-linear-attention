#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
mkdir -p reports
cmake -S . -B build_host -DHCU_LA_HOST_ONLY=ON
cmake --build build_host -j
ctest --test-dir build_host --output-on-failure --no-tests=error
ctest --test-dir build_host -N | grep -Fx 'Total Tests: 3'

export PYTHONPATH="$PWD/python" HCU_LA_LIB_PATH="$PWD/build_host/libhcu_linear_attn.so"
export HCU_LA_RUN_GPU_TESTS=0
python3 -c 'import torch, numpy'
python3 -m pytest tests/python -q --junitxml=reports/host.xml
python3 -m unittest discover -s tests/python -p 'test_*.py' -v
python3 gates/check_asm_gates_gfx938.py --self-test
python3 gates/audit_vram_ledger.py | tee reports/vram.json
python3 -c 'import json, sys; sys.exit(len(json.load(open("reports/vram.json"))["records"]) != 33)'
python3 -m unittest discover -s ci -p 'test_*.py' -v
