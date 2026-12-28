# `hcu-linear-attention` (`gfx936` / `gfx938`)

Native HIP/C++17 linear-attention operator library for **`gfx936`** and **`gfx938`** HCU architectures (`wave64`, `64 KiB` LDS/CU, `768` VGPRs/SIMD), with a unified pure-C11 ABI (`include/hcu_la_c_api.h`), zero Torch C++ extension dependencies, and unified PyTorch / FLA / SGLang integration (`hcu_linear_attn`).

## Operator Coverage

All 5 linear-attention variants are natively implemented for both `gfx936` and `gfx938` (`C=32`, unified C11 ABI + PyTorch/FLA/SGLang):

- **GDN (`HCU_LA_VARIANT_GDN`, `C=32, K=128, V=128`)**: Chunk-32 Prefill & Paged `EXTEND` (`AG + QK`, 3-CTA/CU `H^T`-resident Stage-2, Auto-CP, device LPT varlen sort, fused Q/K L2Norm, zero-copy strided `mixed_qkv`), Backward (inlined Q/K L2Norm VJP in GQA reduction, 3 checkpoint modes), `0 B`-WS/LDS `DECODE` & `TARGET_VERIFY` (linear MTP chain & EAGLE tree `d_parent_token_idx`, `intermediate_states_out`), 4-in-1 `SuperDecode`, `RMSNormGated` (`BF16` & `FP8`), and standalone `QK L2Norm`.
- **KDA (`HCU_LA_VARIANT_KDA`, `C=32, K=128, V=128`)**: Chunk-32 Prefill + SGLang Paged `EXTEND` (`0 B` workspace on dense `flags==0` & SGLang fused `EXTEND`, in-kernel L2Norm & fused raw gate, Auto-CP, 2-term BF16-split Schur inversion + cold rescue), BFP9 `C32Tape` Backward (inlined `g_cumsum` / `l2norm_fwd` / `l2norm_vjp` / `beta_vjp`, Split-V low-`B*Hv` scaling, 0-atomic GQA), `0 B`-WS/LDS `DECODE` & `TARGET_VERIFY` (MTP chain & EAGLE tree), and 4-in-1 `SuperDecode`.
- **Mamba-2 (`HCU_LA_VARIANT_MAMBA2`, `C=32, K,V in {64,128}`)**: `<= 21.5 KiB`-LDS Chunk-32 Prefill, Paged `EXTEND`, Backward (optional `d_skip` & `z_gate` SiLU fusion across dense/varlen), and `0 B`-WS/LDS `DECODE` & `TARGET_VERIFY`.
- **GDP (`HCU_LA_VARIANT_GDP`, `C=32, K=128, V=128, n_h in 2..4`)**: Multi-Householder (`n_h` updates/token) Chunk-32 Prefill (`19.5 KiB` LDS), Backward (`<= 23.1 KiB` LDS, 3 checkpoint modes), and `0 B`-WS/LDS `DECODE` & `TARGET_VERIFY`.
- **GDN-2 (`HCU_LA_VARIANT_GDN2`, `C=32, K=128, V=128`)**: Channel-wise erase `beta`, write `w`, and decay `g` with optional `SAFE_GATE` Frobenius bound (`<= 20.5 KiB` LDS FWD & cancellation-free BWD, `0 B`-WS/LDS `DECODE` & `TARGET_VERIFY`).

## Repository Structure

```text
include/
  hcu_la_c_api.h                     # Pure-C11 unified ABI (Torch-free, explicit hipStream_t)
csrc/
  api/hcu_la_dispatch.cpp            # Unified C11 dispatcher (all 5 variants active)
  common/                            # Shared pure-host ABI validator & Auto-CP planner
  ops/
    gdn/                             # GDN bridge + gfx936/gfx938 FWD/BWD/Decode/Verify/SuperDecode
    kda/                             # KDA bridge + gfx936/gfx938 FWD/BWD/Infer/SuperDecode
    mamba2/                          # Mamba-2 bridge + gfx936/gfx938 FWD/BWD/Infer
    gdp/                             # GDP bridge + gfx936/gfx938 FWD/BWD/Infer
    gdn2/                            # GDN-2 bridge + gfx936/gfx938 FWD/BWD/Infer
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
  operators/{gdn,kda,mamba2,gdp,gdn2}/design.md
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
- [Mamba-2 Design (`gfx936` / `gfx938`)](docs/operators/mamba2/design.md)
- [GDP Design (`gfx936` / `gfx938`)](docs/operators/gdp/design.md)
- [GDN-2 Design (`gfx936` / `gfx938`)](docs/operators/gdn2/design.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
