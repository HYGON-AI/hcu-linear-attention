# `hcu-linear-attention` (`gfx936` / `gfx938`) Overview

> Public API Reference: [English (`docs/api.md`)](api.md) | [简体中文 (`docs/api_zh.md`)](api_zh.md)

## Top-Level Engineering Invariants

1. **Zero Accuracy-for-Speed Tradeoff**: Never relax numerical accuracy for speed; all `gfx936` and `gfx938` paths across all 5 variants (`GDN`, `KDA`, `Mamba-2`, `GDP`, `GDN-2`) clear CPU FP64 token-oracle checks (including correlated `corrK` Schur stress, steep-decay cold rescue, 64-bit state strides, and pre-launch overlap validation).
2. **Extra-VRAM Discipline**: Defaults `chunk_*` training wrappers to `I3` (`0 B` cross-layer saved factors), and keeps `DECODE`, `TARGET_VERIFY`, and 4-in-1 `SuperDecode` at `0 B` caller workspace (`0 B` LDS on `DECODE`/`TARGET_VERIFY`).

## Hardware Ceilings (`gfx936` & `gfx938`)

| Resource | Specification | Kernel Design Consequence |
| --- | --- | --- |
| Wavefront / SIMD | `wave64`, `4 SIMDs/CU`, max `10` waves/SIMD (`40` waves/CU) | Uniform 4-wave (`256`-thread) & 8-wave (`512`-thread) CTAs |
| Architectural VGPR Pool | `768` VGPRs/SIMD (`-mllvm -support-768-vgprs=true`), max `256`/wave | `3 CTAs/CU` (`24` waves/CU) at `<= 128` VGPRs/wave or `2 CTAs/CU` (`16` waves/CU) at `<= 192` VGPRs/wave |
| SGPR Pool | `1024` SGPRs/SIMD, max `106`/wave (`8`-SGPR granule) | Zero SGPR spills (`sgpr_spill_count == 0`, `private_segment_fixed_size == 0`) |
| LDS Capacity | `64 KiB`/CU (`512 B` SPI allocation granule) | Hard gate `<= 32 KiB`/CTA (`>= 2 CTAs/CU`); `<= 21.3 KiB`/CTA enables `3 CTAs/CU` `H^T`/`dH^T` engines |
| SQ Instruction Cache (`sqci`) | `32 KiB`/CU | Hot kernel ELF `.text <= 32 KiB` enforced by `gates/check_asm_gates_gfx938.py` |
| Matrix & `gfx938`-Only ISA | `16x16x16` BF16->FP32 MMAC on both; `gfx938` adds MLS/BF16-RNE/trans-read | Guard `v_cvt_bf16_f32`, `matrix_load_32x32*`, `ds_read_mt16x32*`, `ds_read_matrix_trans_format*` under `#if defined(__gfx938__)`; `gfx936` uses `4g+i <-> g+4i` involution & branchless RNE fallback |

## Operator Coverage

| Variant | Status on `gfx936` / `gfx938` | Implementation Location |
| --- | --- | --- |
| **GDN** ([design](operators/gdn/design.md)) | **Implemented** (`C=32, K=128, V=128`: Prefill, Paged `EXTEND`, BWD w/ inlined Q/K L2Norm VJP, Auto-CP, `DECODE`, `TARGET_VERIFY` chain & EAGLE, 4-in-1 `SuperDecode`, `RMSNormGated`) | `csrc/ops/gdn/gfx936-gfx938/`, `csrc/ops/gdn/gdn_dispatch.{h,cpp}` |
| **KDA** ([design](operators/kda/design.md)) | **Implemented** (`C=32, K=128, V=128`: Prefill, Paged `EXTEND`, Auto-CP, BWD `I3`/`FACTORS_ONLY`/`FULL_WITH_H` w/ inlined pre/post kernels & Split-V, `DECODE`, `TARGET_VERIFY` chain & EAGLE, 4-in-1 `SuperDecode`) | `csrc/ops/kda/gfx936-gfx938/`, `csrc/ops/kda/kda_dispatch.{h,cpp}` |
| **Mamba-2** ([design](operators/mamba2/design.md)) | **Implemented** (`C=32, K,V in {64,128}`: Prefill, Paged `EXTEND`, BWD w/ optional `d_skip` & `z_gate`, `DECODE`, `TARGET_VERIFY` chain & EAGLE) | `csrc/ops/mamba2/gfx936-gfx938/`, `csrc/ops/mamba2/mamba2_dispatch.{h,cpp}` |
| **GDP** ([design](operators/gdp/design.md)) | **Implemented** (`C=32, K=128, V=128, n_h in 2..4`: Multi-Householder Prefill, Paged `EXTEND`, BWD, `DECODE`, `TARGET_VERIFY` chain & EAGLE) | `csrc/ops/gdp/gfx936-gfx938/`, `csrc/ops/gdp/gdp_dispatch.{h,cpp}` |
| **GDN-2** ([design](operators/gdn2/design.md)) | **Implemented** (`C=32, K=128, V=128`: Channel-wise `beta`/`w`/`g` + `SAFE_GATE` Prefill, Paged `EXTEND`, cancellation-free BWD, `DECODE`, `TARGET_VERIFY` chain & EAGLE) | `csrc/ops/gdn2/gfx936-gfx938/`, `csrc/ops/gdn2/gdn2_dispatch.{h,cpp}` |

## Verification

- **Build & Static Gates**: `HCU_LA_HOST_ONLY=ON` (`ctest`), `BUILD_DIR=build_938 ./build.sh -DGFX_VERSION=938`, `BUILD_DIR=build_936 ./build.sh -DGFX_VERSION=936` (each automatically runs `gates/check_asm_gates_gfx938.py --arch gfx{938,936}` supporting both ROCm 6.3.3 CoV5 and ROCm 7 CoV6), and `gates/audit_vram_ledger.py`.
- **Unit & GPU Verification**: `tests/python/{test_host_contracts,test_python_wrapper,test_abi_and_fake,test_autograd_oracle,test_hip_graph_and_sglang}.py`, `./test_hcu_la_c11_header`, `./test_hcu_la_c_api_host`, `./test_kda_e2e --mode=all --smoke=0 [--bench=1]`, `./test_gdn_e2e --api-check-only=1 --vram-audit=1 --self-test=1 --decode-test=1`, and `tests/gdn/bench_gfx938_roofline.py`.
