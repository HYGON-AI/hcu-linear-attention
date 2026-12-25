# `hcu-linear-attention` (`gfx936` / `gfx938`)

Native HIP/C++17 linear-attention operator library for **`gfx936`** and **`gfx938`** HCU architectures (`wave64`, `64 KiB` LDS/CU, `768` VGPRs/SIMD), with a unified pure-C11 ABI (`include/hcu_la_c_api.h`), zero Torch C++ extension dependencies, and unified PyTorch / FLA / SGLang integration (`hcu_linear_attn`).

## Operator Coverage

- **GDN (`HCU_LA_VARIANT_GDN`, `C=32, K=128, V=128`, BF16 I/O + FP32/BF16 state)**: Implemented under `csrc/ops/gdn/gfx936-gfx938/` — Chunk-32 Prefill & Paged `EXTEND` (`AG + QK`, 3-CTA/CU `H^T`-resident Stage-2, Auto-CP, device LPT varlen sort, fused Q/K L2Norm, zero-copy strided `mixed_qkv`), Backward (`AG`, `PrepareH`, 8-wave/3-CTA `Core`, `CP Seed`, `GQA Reduce`), `T=1` Decode / Paged Decode, 4-in-1 `SuperDecode`, `RMSNormGated` (`BF16` & `FP8`), and standalone `QK L2Norm` (`FWD`/`BWD`).
- **KDA (`HCU_LA_VARIANT_KDA`, `C=32, K=128, V=128`, BF16 I/O + FP32/BF16 state)**: Implemented under `csrc/ops/kda/gfx936-gfx938/` — Chunk-32 Prefill + SGLang Paged `EXTEND` (`0 B` workspace, in-kernel L2Norm & fused raw gate, Auto-CP, cold rescue), BFP9 `C32Tape` Backward (`I3` / `FACTORS_ONLY` / `FULL_WITH_H`, 0-atomic GQA), and `0 B`-LDS / `0 B`-workspace `DECODE` & `TARGET_VERIFY` (MTP chain + EAGLE tree).
- **Mamba-2, GDP, GDN-2**: Reserved empty directories (`csrc/ops/{mamba2,gdp,gdn2}/gfx936-gfx938/.gitkeep`); runtime calls return `HCU_LA_STATUS_UNSUPPORTED` on `gfx936`/`gfx938`.

## Repository Structure

```text
include/
  hcu_la_c_api.h                     # Pure-C11 unified ABI (Torch-free, explicit hipStream_t)
csrc/
  api/hcu_la_dispatch.cpp            # Unified C11 dispatcher (GDN & KDA active; others UNSUPPORTED)
  common/                            # Shared pure-host ABI validator & Auto-CP planner
  ops/
    gdn/
      gdn_dispatch.{h,cpp}           # Unified C11 GDN bridge
      gfx936-gfx938/                 # gfx936/gfx938 GDN kernels & internal backend
    kda/
      kda_dispatch.{h,cpp}           # Unified C11 KDA bridge
      gfx936-gfx938/                 # gfx936/gfx938 KDA FWD, BWD & Infer kernels
    mamba2/gfx936-gfx938/            # Reserved directory
    gdp/gfx936-gfx938/               # Reserved directory
    gdn2/gfx936-gfx938/              # Reserved directory
gates/
  check_asm_gates_gfx938.py          # gfx936/gfx938 ISA, 0-spill, LDS<=32KiB, occupancy & .text gate
  audit_vram_ledger.py               # 1L/48L/60L workspace & cross-layer VRAM ledger audit
python/
  hcu_linear_attn/                   # Unified PyTorch custom_op / FLA / SGLang / ctypes package
tests/
  cpp/                               # Pure C11 header, host ABI & KDA FP64 oracle/benchmark suite
  gdn/                               # GDN FP64 oracle & Roofline benchmark suite
  python/                            # Host contracts, ABI/FakeTensor, GPU autograd & SGLang/HIP-Graph tests
docs/
  api.md                             # Public C11 & Python API reference (English)
  api_zh.md                          # Public C11 & Python API reference (Chinese)
  overview.md                        # Architecture ceilings, operator coverage & verification
  operators/{gdn,kda}/design.md      # GDN & KDA mathematical contracts & kernel design
```

## Build, Packaging & Verification

```bash
# 1. Host-only ABI build + ctest + Python contract tests
cmake -S . -B build_host -DHCU_LA_HOST_ONLY=ON && cmake --build build_host -j
ctest --test-dir build_host --output-on-failure
PYTHONPATH=python python3 -m unittest discover -s tests/python -p "test_*.py" -v
PYTHONPATH=python python3 -m pytest tests/python/test_abi_and_fake.py -v
python3 gates/audit_vram_ledger.py

# 2. Device build for gfx938 (default) or gfx936 + wheel packaging
BUILD_DIR=build_938 ./build.sh -DGFX_VERSION=938
BUILD_DIR=build_936 ./build.sh -DGFX_VERSION=936
HCU_LA_PREBUILT_LIB=build_938/libhcu_linear_attn.so pip wheel . --no-build-isolation -w dist/

# 3. GPU FP64 token-oracle & Extra-VRAM self-tests
./build_938/test_hcu_la_c11_header
./build_938/test_hcu_la_c_api_host
./build_938/test_kda_e2e --mode=all --smoke=0
./build_938/test_gdn_e2e --api-check-only=1 --vram-audit=1 --self-test=1 --decode-test=1
HCU_LA_RUN_GPU_TESTS=1 HCU_LA_LIB_PATH=build_938/libhcu_linear_attn.so pytest tests/python/{test_abi_and_fake,test_python_wrapper,test_autograd_oracle,test_hip_graph_and_sglang}.py -v
```

## Documentation

- [API Reference (English)](docs/api.md) | [接口参考手册 (简体中文)](docs/api_zh.md)
- [Overview & Architecture Summary](docs/overview.md)
- [Operators Index](docs/operators/README.md)
- [GDN Design (`gfx936` / `gfx938`)](docs/operators/gdn/design.md)
- [KDA Design (`gfx936` / `gfx938`)](docs/operators/kda/design.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
