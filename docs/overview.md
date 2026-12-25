# `hcu-linear-attention` (`gfx936` / `gfx938`) Overview

> Public API Reference: [English (`docs/api.md`)](api.md) | [简体中文 (`docs/api_zh.md`)](api_zh.md)

## Top-Level Engineering Invariants

1. **Zero Accuracy-for-Speed Tradeoff**: Never relax numerical accuracy for speed; all `gfx936` and `gfx938` paths (GDN & KDA) clear CPU FP64 token-oracle checks (including correlated `st17..19` / `st22` `corrK`, 64-bit state strides, and pre-launch overlap validation).
2. **Extra-VRAM Discipline**: Defaults `chunk_gated_delta_rule` / `chunk_kda` to `I3` (`0 B` cross-layer saved factors), and keeps `DECODE` / `TARGET_VERIFY` at `0 B` workspace and `0 B` LDS.

## Hardware Ceilings (`gfx936` & `gfx938`)

| Resource | Specification | Kernel Design Consequence |
| --- | --- | --- |
| Wavefront / SIMD | `wave64`, `4 SIMDs/CU`, max `10` waves/SIMD (`40` waves/CU) | Uniform 4-wave (`256`-thread) & 8-wave (`512`-thread) CTAs |
| Architectural VGPR Pool | `768` VGPRs/SIMD (`-mllvm -support-768-vgprs=true`), max `256`/wave | `3 CTAs/CU` (`24` waves/CU) at `<= 128` VGPRs/wave or `2 CTAs/CU` (`16` waves/CU) at `<= 192` VGPRs/wave |
| SGPR Pool | `1024` SGPRs/SIMD, max `106`/wave (`8`-SGPR granule) | Zero SGPR spills (`sgpr_spill_count == 0`, `private_segment_fixed_size == 0`) |
| LDS Capacity | `64 KiB`/CU (`512 B` SPI allocation granule) | Hard gate `<= 32 KiB`/CTA (`>= 2 CTAs/CU`); `<= 21.3 KiB`/CTA enables `3 CTAs/CU` `H^T`/`dH^T` engines |
| SQ Instruction Cache (`sqci`) | `32 KiB`/CU | Hot kernel ELF `.text <= 32 KiB` enforced by `gates/check_asm_gates_gfx938.py` |
| Matrix & `gfx938`-Only ISA | `16x16x16` BF16->FP32 MMAC on both; `gfx938` adds MLS/BF16-RNE/trans-read | Guard `v_cvt_bf16_f32`, `matrix_load_32x32*`, `ds_read_mt16x32*`, `ds_read_matrix_trans_format*` under `#if defined(__gfx938__)` |

## Operator Coverage

| Variant | Status on `gfx936` / `gfx938` | Implementation / Reserved Location |
| --- | --- | --- |
| **GDN** ([design](operators/gdn/design.md)) | **Implemented** (`C=32, K=128, V=128`: Prefill, Paged `EXTEND`, BWD, Auto-CP, Decode, 4-in-1 `SuperDecode`, `RMSNormGated`) | `csrc/ops/gdn/gfx936-gfx938/`, `csrc/ops/gdn/gdn_dispatch.{h,cpp}`, `include/hcu_la_c_api.h` |
| **KDA** ([design](operators/kda/design.md)) | **Implemented** (`C=32, K=128, V=128`: Prefill, Paged `EXTEND`, Auto-CP, BWD `I3`/`FACTORS_ONLY`/`FULL_WITH_H`, `DECODE`, `TARGET_VERIFY` chain & EAGLE) | `csrc/ops/kda/gfx936-gfx938/`, `csrc/ops/kda/kda_dispatch.{h,cpp}`, `include/hcu_la_c_api.h` |
| **Mamba-2** | Reserved empty directory (`HCU_LA_STATUS_UNSUPPORTED`) | `csrc/ops/mamba2/gfx936-gfx938/` |
| **GDP** | Reserved empty directory (`HCU_LA_STATUS_UNSUPPORTED`) | `csrc/ops/gdp/gfx936-gfx938/` |
| **GDN-2** | Reserved empty directory (`HCU_LA_STATUS_UNSUPPORTED`) | `csrc/ops/gdn2/gfx936-gfx938/` |

## Verification

- **Build & Static Gates**: `HCU_LA_HOST_ONLY=ON` (`ctest`), `BUILD_DIR=build_938 ./build.sh -DGFX_VERSION=938`, `BUILD_DIR=build_936 ./build.sh -DGFX_VERSION=936` (each automatically runs `gates/check_asm_gates_gfx938.py --arch gfx{938,936}` supporting both ROCm 6.3.3 CoV5 and ROCm 7 CoV6), and `gates/audit_vram_ledger.py`.
- **Unit & GPU Verification**: `tests/python/{test_host_contracts,test_python_wrapper,test_abi_and_fake,test_autograd_oracle,test_hip_graph_and_sglang}.py`, `./test_hcu_la_c11_header`, `./test_hcu_la_c_api_host`, `./test_kda_e2e --mode=all --smoke=0 [--bench=1]`, `./test_gdn_e2e --api-check-only=1 --vram-audit=1 --self-test=1 --decode-test=1`, and `tests/gdn/bench_gfx938_roofline.py`.
