# `hcu-linear-attention` (`gfx936` / `gfx938`) API Reference

> Language: **English** | [简体中文 (Chinese API Reference)](api_zh.md)

This document specifies the unified public C11 ABI (`include/hcu_la_c_api.h`) and Python package (`hcu_linear_attn`) exported by `hcu-linear-attention` for `gfx936` and `gfx938` HCU targets.

---

## Table of Contents

1. [Architecture, Artifacts & Variant Support Matrix](#1-architecture-artifacts--variant-support-matrix)
2. [Build, Wheel Packaging & Runtime Library Discovery](#2-build-wheel-packaging--runtime-library-discovery)
3. [Layer 1: Unified Pure-C11 ABI (`include/hcu_la_c_api.h`)](#3-layer-1-unified-pure-c11-abi-includehcu_la_c_apih)
   - [3.1 Constants, Status Codes, Variants, Checkpoints & Bitflags](#31-constants-status-codes-variants-checkpoints--bitflags)
   - [3.2 Struct Binary Layouts (`LP64` Frozen ABI)](#32-struct-binary-layouts-lp64-frozen-abi)
   - [3.3 Tensor Shapes, Dtypes, Decay Semantics & Fused GDN Extensions](#33-tensor-shapes-dtypes-decay-semantics--fused-gdn-extensions)
   - [3.4 Unified C11 Entrypoints](#34-unified-c11-entrypoints)
   - [3.5 Minimal C/C++ Usage Examples](#35-minimal-cc-usage-examples)
4. [Layer 2: Unified Python Package (`hcu_linear_attn`)](#4-layer-2-unified-python-package-hcu_linear_attn)
   - [4.1 Library Loading, Packaging Helpers & ABI Inspection](#41-library-loading-packaging-helpers--abi-inspection)
   - [4.2 FLA-Compatible Training & Fused-Recurrent Entrypoints](#42-fla-compatible-training--fused-recurrent-entrypoints)
   - [4.3 SGLang Inference Entrypoints (`MambaPool` & `HybridLinearAttnAdapter`)](#43-sglang-inference-entrypoints-mambapool--hybridlinearattnadapter)
   - [4.4 Standalone Normalization & Low-Level `torch.library.custom_op` Operators](#44-standalone-normalization--low-level-torchlibrarycustom_op-operators)
5. [Memory Alignment, Aliasing, Extra-VRAM & HIP Graph Contracts](#5-memory-alignment-aliasing-extra-vram--hip-graph-contracts)

---

## 1. Architecture, Artifacts & Variant Support Matrix

`hcu-linear-attention` exposes a single unified interface stack backed by a Torch-free native HIP/C++17 library:

| Interface Layer | Header / Package | Linked Binary Artifact | Target Workloads |
| --- | --- | --- | --- |
| **Unified Pure-C11 ABI** | [`include/hcu_la_c_api.h`](../include/hcu_la_c_api.h) | `libhcu_linear_attn.so` / `libhcu_linear_attn.a` | Framework-agnostic training (`FWD`/`BWD`) & SGLang inference (`EXTEND`/`DECODE`/`TARGET_VERIFY`) across all 5 variants (`GDN`/`KDA`/`Mamba-2`/`GDP`/`GDN-2`), 4-in-1 `SuperDecode` (`GDN` & `KDA`), `RMSNormGated` (`BF16`/`FP8`), and `QK L2Norm` |
| **Unified Python Package** | `hcu_linear_attn` (`pip` wheel `hcu-linear-attention`) | `libhcu_linear_attn.so` (via `ctypes` + `torch.library.custom_op`) | PyTorch Autograd, `torch.compile` (`FakeTensor`), FLA (`chunk_gated_delta_rule`, `chunk_kda`, `chunk_mamba2`, `chunk_gdp`, `chunk_gdn2`, `fused_recurrent_*`), SGLang (`MambaPool`, `HybridLinearAttnAdapter`, `super_decode`), HIP Graph |

### `gfx936` / `gfx938` Operator Support Matrix

All 5 linear-attention variants are implemented at chunk size `C = 32` (`HCU_LA_CHUNK_SIZE`) with arbitrary Grouped-Value / Grouped-Query ratios (`Hv % Hq == 0`, `1 <= Hv <= 16384`).

| Variant Enum | Head Dims | Chunk `FWD` & Paged `EXTEND` | Chunk `BWD` (`I3` / `FACTORS_ONLY` / `FULL_WITH_H`) | Recurrent `DECODE` (`T_q = 1`) | Recurrent `TARGET_VERIFY` (`T_q in 2..16`) | Fused Extensions |
| --- | --- | --- | --- | --- | --- | --- |
| `HCU_LA_VARIANT_GDN` (`1`) | `K=128, V=128` | **Supported** (dense, varlen, paged FP32/BF16 state, `AUTO_CP`, `USE_QK_L2NORM`, zero-copy `hcu_la_fwd_strided_run`) | **Supported** (`dqkv_is_fp32 == 0`: BF16 `dQ, dK, dV`; FP32 `dg, dbeta, dh0`; inlined Q/K L2Norm VJP) | **Supported** (`0 B` WS/LDS, dense/paged FP32 or BF16, strided QKV, fused gating) | **Supported** (`0 B` WS/LDS, linear MTP chain & EAGLE tree `d_parent_token_idx`, `intermediate_states_out`, mixed FP32/BF16, `SAFE_GATE`) | `hcu_la_super_decode_run` (4-in-1), `hcu_la_rmsnorm_gated_{bf16,quant_fp8}`, `hcu_la_qk_l2norm_{fwd,bwd}` |
| `HCU_LA_VARIANT_KDA` (`2`) | `K=128, V=128` | **Supported** (`0 B` WS on dense `flags==0` & SGLang fused `EXTEND`; `AUTO_CP`, `L2Norm`, `FUSE_RAW_GATE`, `SAFE_GATE`, `-1` sentinel, `d_has_initial_state`) | **Supported** (`57,344 B/(chunk,Hv)` BFP9 `C32Tape`; inlined pre/post helpers & Split-V; `dqkv_is_fp32` `1` [FP32, default] or `0` [BF16]; BF16 `dV`; FP32 `dg, dbeta, dh0`) | **Supported** (`0 B` WS/LDS, K-first & V-first, FP32/BF16/mixed state, strided QKV, fused gating, separate read/write slots) | **Supported** (`0 B` WS/LDS, linear MTP chain & EAGLE tree `d_parent_token_idx`, `intermediate_states_out`) | `hcu_la_super_decode_run` (4-in-1), in-kernel fused Q/K L2Norm & raw gate projection |
| `HCU_LA_VARIANT_MAMBA2` (`3`) | `K,V in {64,128}` | **Supported** (`<= 19.5 KiB` LDS; dense/varlen/paged, optional `d_skip` & `z_gate` SiLU fusion) | **Supported** (`<= 21.0 KiB` LDS; all 3 ckpt modes, dense/varlen `dd_skip` & `dz`, `0`-atomic GQA) | **Supported** (`0 B` WS/LDS, all `(K,V) in {64,128}^2`, K/V-first, FP32/BF16) | **Supported** (`0 B` WS/LDS, MTP chain & EAGLE tree, `intermediate_states_out`) | Fused `d_skip` + `z_gate` SiLU |
| `HCU_LA_VARIANT_GDP` (`4`) | `K=V=128, n_h in 2..4` | **Supported** (`19.5 KiB` LDS; multi-Householder `n_h in 2..4`, dense/varlen/paged, `L2Norm`) | **Supported** (`<= 23.1 KiB` LDS; all 3 ckpt modes, `0`-atomic GQA) | **Supported** (`0 B` WS/LDS, `n_h in 2..4`, K/V-first, FP32/BF16) | **Supported** (`0 B` WS/LDS, MTP chain & EAGLE tree, `intermediate_states_out`) | In-kernel Q/K L2Norm & beta sigmoid |
| `HCU_LA_VARIANT_GDN2` (`5`) | `K=128, V=128` | **Supported** (`<= 20.5 KiB` LDS; channel-wise `beta`/`w`/`g`, `SAFE_GATE` Frobenius bound, dense/varlen/paged) | **Supported** (`<= 20.5 KiB` LDS; cancellation-free prefix+suffix `dG`, all 3 ckpt modes, `0`-atomic GQA) | **Supported** (`0 B` WS/LDS, K/V-first, FP32/BF16, `SAFE_GATE`) | **Supported** (`0 B` WS/LDS, MTP chain & EAGLE tree, `intermediate_states_out`) | In-kernel Q/K L2Norm, `SAFE_GATE`, beta sigmoid |

---

## 2. Build, Wheel Packaging & Runtime Library Discovery

### CMake Options

| Option / Variable | Default | Description |
| --- | --- | --- |
| `GFX_VERSION` | `"938"` | Target HCU architecture: `"938"` (`gfx938`) or `"936"` (`gfx936`). Any other value fails at configure time. |
| `ROCM_PATH` | Auto-detected | Toolkit root containing `include/hip/hip_runtime.h` (checks `ROCM_PATH`, `HIP_PATH`, `DTK_ROOT`, `/opt/rocm*`, `/opt/dtk*`). |
| `CLANG_TOOLCHAIN_DIR` | `""` | Optional explicit Clang++ toolchain directory override. |
| `HCU_LA_HOST_ONLY` | `OFF` | When `ON`, builds pure-host C11/C++17 ABI validators (`libhcu_linear_attn.so` with `HCU_LA_HOST_STUB=1`) and CPU contract tests without device compilation. |
| `HCU_LA_BUILD_ASM_GATES` | `ON` | Emits `.asm` per device TU and runs [`gates/check_asm_gates_gfx938.py`](../gates/check_asm_gates_gfx938.py) automatically during build. |
| `HCU_LA_BUILD_TESTS` | `ON` | Builds `test_hcu_la_c11_header`, `test_hcu_la_c_api_host`, `test_gdn_e2e`, and `test_kda_e2e`. |

### Python Wheel Packaging (`setup.py` / `pyproject.toml`)

```bash
# Build hcu-linear-attention wheel for gfx938 (default) or gfx936
# (bundles libhcu_linear_attn.so under hcu_linear_attn/lib/ and hcu_la_c_api.h under hcu_linear_attn/include/)
GFX_VERSION=938 pip wheel . --no-build-isolation -w dist/
GFX_VERSION=936 pip wheel . --no-build-isolation -w dist/

# Reuse an already-verified shared library without recompiling
HCU_LA_PREBUILT_LIB=/path/to/build_938/libhcu_linear_attn.so pip wheel . --no-build-isolation -w dist/
```

Supported wheel build environment variables: `GFX_VERSION` (`938` | `936`), `ROCM_PATH` / `HIP_PATH` / `DTK_ROOT`, `CLANG_TOOLCHAIN_DIR`, `HCU_LA_PREBUILT_LIB`, `HCU_LA_BUILD_JOBS`, `HCU_LA_VERSION`, `HCU_LA_LOCAL_VERSION`, `HCU_LA_EXPECT_TAG`, `HCU_LA_BUILD_INFO`.

### Runtime Shared Library Discovery Order (`hcu_linear_attn`)

1. Explicit path argument passed to `hcu_linear_attn.load_library(path)` or `get_library(path)`
2. Environment variable `HCU_LA_LIB_PATH=/path/to/libhcu_linear_attn.so`
3. Package-local directory (`hcu_linear_attn/` or bundled wheel `hcu_linear_attn/lib/libhcu_linear_attn.so`)
4. Repository / working-directory build folders (`build/`, `build_938/`, `build_936/`, `build_host/`, `build-release/`)
5. System dynamic loader search path (`LD_LIBRARY_PATH`)

---

## 3. Layer 1: Unified Pure-C11 ABI (`include/hcu_la_c_api.h`)

[`include/hcu_la_c_api.h`](../include/hcu_la_c_api.h) is a pure C11 header (`-std=c11 -pedantic` and `-std=c++17` clean) with zero C++ STL or PyTorch dependencies.

### 3.1 Constants, Status Codes, Variants, Checkpoints & Bitflags

```c
#define HCU_LA_ABI_VERSION       1u
#define HCU_LA_CHUNK_SIZE        32
#define HCU_LA_MAX_VERIFY_TOKENS 16
```

#### `HcuLaStatus`

| Enumerator | Value | Meaning |
| --- | --- | --- |
| `HCU_LA_STATUS_SUCCESS` | `0` | Validation or kernel launch succeeded. |
| `HCU_LA_STATUS_INVALID_VALUE` | `1` | Null required pointer, ABI/struct size mismatch, invalid shape/stride/alignment, invalid checkpoint pointer tuple, insufficient workspace, or illegal writable memory overlap. |
| `HCU_LA_STATUS_UNSUPPORTED` | `2` | Variant, head dimension, or feature combination is not implemented on `gfx936`/`gfx938` (or executed against a `HCU_LA_HOST_STUB=1` build). |
| `HCU_LA_STATUS_HIP_ERROR` | `4` | Underlying HIP runtime launch or stream error. |

#### `HcuLaCkptMode`

| Enumerator | Value | Saved Tensors (`saved_factor0`, `saved_factor1`, `saved_h`) | Cross-Layer Retention |
| --- | --- | --- | --- |
| `HCU_LA_CKPT_NONE_RECOMPUTE` | `0` | **All 3 pointers MUST be `NULL`** (non-null rejected with `INVALID_VALUE`). Used for inference (`EXTEND`) and `I3` training. | **`0 B`** |
| `HCU_LA_CKPT_FACTORS_ONLY` | `1` | `saved_factor0 != NULL`, `saved_factor1 != NULL`, **`saved_h == NULL`**. Saves intra-chunk factors (`A, g` for GDN; `Aqk, Akk` for KDA) without `H_before`. | GDN: `68 B / (tok, Hv)`<br>KDA: `128 B / (tok, Hv)` |
| `HCU_LA_CKPT_FULL_WITH_H` | `2` | `saved_factor0 != NULL`, `saved_factor1 != NULL`, `saved_h != NULL` (in BWD, `saved_factor0/1` may both be `NULL` if only `saved_h` is supplied). | Factors + `32 KiB / (chunk, Hv)` BF16 `H_before` |

#### `HcuLaFlags` Bitmask

| Flag | Bit / Value | Effect on `GDN` (`gfx936`/`gfx938`) | Effect on `KDA` (`gfx936`/`gfx938`) |
| --- | --- | --- | --- |
| `HCU_LA_FLAG_NONE` | `0u` | Default K-first (`[K, V]`) FP32 state, `scale = 1/sqrt(128)` when `fusion.scale == 0.0f`. | Default K-first (`[K, V]`) FP32 state, `decay_g_ptr` is chunk-local `log2` cumsum in FWD/BWD (or natural-log `g` in Recurrent). |
| `HCU_LA_FLAG_STATE_V_FIRST` | `1u << 0` | State tensors (`initial_state`, `final_state`, `saved_h`, `state_in/out`, `dh0`, `dht`) use V-major `[..., Hv, V=128, K=128]`. | Same (`[..., Hv, V=128, K=128]`); Note: KDA `saved_h` internal layout remains K-first `[total_chunks, Hv, 128, 128]`. |
| `HCU_LA_FLAG_USE_QK_L2NORM` | `1u << 1` | Fused FP32 Q/K L2-norm $\hat{x} = x / \sqrt{\|x\|_2^2 + \varepsilon}$ in FWD/Decode and exact VJP in BWD (does not mutate caller `q_ptr`/`k_ptr`). | Same; fused in-kernel (`0 B` extra workspace on SGLang `EXTEND` and `DECODE`/`TARGET_VERIFY`). |
| `HCU_LA_FLAG_FUSE_RAW_GATE` | `1u << 2` | Supported in `hcu_la_recurrent_run` (`DECODE`): computes `g, beta` from `raw_a_ptr`, `raw_b_ptr`, `a_log_ptr`, `dt_bias_ptr`. | In FWD/BWD: `a_log_ptr == NULL` treats `decay_g_ptr` as raw per-token natural-log $g_{\text{nat}} \le 0$; `a_log_ptr != NULL` fuses $-\exp(a_{\log})\operatorname{softplus}(x + \text{dt\_bias})$. In Recurrent: requires `a_log_ptr != NULL`. |
| `HCU_LA_FLAG_FUSE_BETA_SIGMOID` | `1u << 3` | Implied inside fused-gating `DECODE`; unsupported standalone in GDN `recurrent_run`. | Applies $\beta = \sigma(\text{beta\_in})$ (multiplied by `2` if `ALLOW_NEG_EIGVAL` is also set). |
| `HCU_LA_FLAG_ALLOW_NEG_EIGVAL` | `1u << 4` | Unsupported in GDN `recurrent_run`. | Scales effective $\beta \leftarrow 2\beta$, allowing Householder eigenvalues in $(-1, 1)$. |
| `HCU_LA_FLAG_SAFE_GATE` | `1u << 5` | Ignored on GDN. | Clamps per-channel natural-log gate $g \ge \text{fusion.lower\_bound}$ when `lower_bound < 0.0f`. |
| `HCU_LA_FLAG_PAGED_INIT_STATE` | `1u << 6` | Indexes `initial_state_ptr` / `state_in_ptr` via `d_cache_indices`. | Indexes `initial_state_ptr` / `state_in_ptr` via `d_cache_indices` (`slot < 0` or `>= num_state_slots` reads $H_0 = 0$). |
| `HCU_LA_FLAG_PAGED_FINAL_STATE` | `1u << 7` | Indexes `final_state_ptr` / `state_out_ptr` via `d_cache_indices`. | Indexes `final_state_ptr` / `state_out_ptr` via `d_cache_indices` (or `d_write_cache_indices` in Recurrent). |
| `HCU_LA_FLAG_INIT_STATE_BF16` | `1u << 8` | `initial_state_ptr` / `state_in_ptr` stores IEEE BF16 (`2 B/elem`). | `initial_state_ptr` / `state_in_ptr` stores IEEE BF16 (`2 B/elem`; may mix with FP32 `final_state` when out-of-place). |
| `HCU_LA_FLAG_FINAL_STATE_BF16` | `1u << 9` | `final_state_ptr` / `state_out_ptr` stores IEEE BF16 (`2 B/elem`). | `final_state_ptr` / `state_out_ptr` stores IEEE BF16 (`2 B/elem`). |
| `HCU_LA_FLAG_INTERMEDIATE_STATE_BF16` | `1u << 10` | `intermediate_states_out_ptr` `[B, T_q, Hv, 128, 128]` stores IEEE BF16 instead of FP32 in `TARGET_VERIFY`. | `intermediate_states_out_ptr` `[B, T_q, Hv, 128, 128]` stores IEEE BF16 instead of FP32. |
| `HCU_LA_FLAG_AUTO_CP` | `1u << 11` | Enables intra-device Auto-CP segment parallelism (`min_seg = 25` chunks) across long sequences. | Enables 2-Stage Chunk-Parallel FWD on dense non-paged `I3` shapes (`B * Hv <= 96`, `per_seq_chunks >= 8`). |
| `HCU_LA_FLAG_LITERAL_ZERO_SCALE` | `1u << 12` | Treats `fusion.scale == 0.0f` as literal `0.0f` instead of `1 / sqrt(128)`. | Treats `fusion.scale == 0.0f` as literal `0.0f` instead of `1 / sqrt(128)`. |

#### `HcuLaSuperDecodeFlags` Bitmask (`HcuLaSuperDecodeParams::flags`)

| Flag | Bit / Value | Meaning |
| --- | --- | --- |
| `HCU_LA_SUPER_DECODE_FLAG_NONE` | `0u` | FP32 V-first state, int64 `cache_indices`, no SiLU/L2Norm, per-head `[Hv, 128]` BF16 norm weight. |
| `HCU_LA_SUPER_DECODE_FLAG_CONV_SILU` | `1u << 0` | Apply SiLU activation after `causal_conv1d_update` (set by `hcu_la_super_decode_params_init`). |
| `HCU_LA_SUPER_DECODE_FLAG_USE_QK_L2NORM` | `1u << 1` | Apply FP32 L2-normalization (`l2norm_eps`) to post-conv `q` and `k` (set by `*_init`). |
| `HCU_LA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE` | `1u << 2` | `1`: `RMSNorm(x) * SiLU(z)` (set by `*_init`); `0`: `RMSNorm(x * SiLU(z))`. |
| `HCU_LA_SUPER_DECODE_FLAG_SSM_IS_BF16` | `1u << 3` | `ssm_state_ptr` `[num_slots, Hv, V=128, K=128]` is BF16 (set by `*_init`; `0` = FP32). |
| `HCU_LA_SUPER_DECODE_FLAG_CONV_STATE_IS_FP32` | `1u << 4` | `conv_state_ptr` is FP32 (`0` = BF16). |
| `HCU_LA_SUPER_DECODE_FLAG_CONV_W_IS_FP32` | `1u << 5` | `conv_weight_ptr` is FP32 (`0` = BF16). |
| `HCU_LA_SUPER_DECODE_FLAG_CONV_BIAS_IS_FP32` | `1u << 6` | `conv_bias_ptr` is FP32 (`0` = BF16). |
| `HCU_LA_SUPER_DECODE_FLAG_AB_IS_FP32` | `1u << 7` | `a_ptr` and `b_ptr` are FP32 (`0` = BF16). |
| `HCU_LA_SUPER_DECODE_FLAG_DT_BIAS_IS_FP32` | `1u << 8` | `dt_bias_ptr` is FP32 (`0` = BF16). |
| `HCU_LA_SUPER_DECODE_FLAG_NORM_W_IS_FP32` | `1u << 9` | `norm_weight_ptr` is FP32 (`0` = BF16). |
| `HCU_LA_SUPER_DECODE_FLAG_NORM_W_SHARED` | `1u << 10` | `norm_weight_ptr` is `[128]` shared across `Hv` heads (set by `*_init`; `0` = `[Hv, 128]`). |
| `HCU_LA_SUPER_DECODE_FLAG_IDX_IS_I32` | `1u << 11` | `cache_indices_ptr` is `int32_t[B]` (set by `*_init`; `0` = `int64_t[B]`). |
| `HCU_LA_SUPER_DECODE_FLAG_SKIP_CONV` | `1u << 12` | Bypass `causal_conv1d_update` (`conv_state_ptr` / `conv_weight_ptr` unused). |

---

### 3.2 Struct Binary Layouts (`LP64` Frozen ABI)

Every public struct is locked by compile-time `static_assert(sizeof(...))` in C11/C++17 and runtime `ctypes` size/offset checks in Python (`hcu_linear_attn.assert_abi_layout()`). Always initialize parameter structs via `hcu_la_*_params_init` before populating fields.

| Struct | Frozen Size (`LP64`) | Purpose |
| --- | --- | --- |
| `HcuLaTopology` | `112 B` | Batch/token/head counts, dense vs. packed-varlen metadata (`d_cu_seqlens`, `d_chunk_offsets`), and paged `MambaPool` addressing (`d_cache_indices`, `d_has_initial_state`, `state_slot_stride_elems`, `num_state_slots`). |
| `HcuLaGateFusion` | `80 B` | Attention scale, L2-norm $\varepsilon$, softplus/clamp scalars, gating input dtype flags, and fused gate parameter pointers (`a_log_ptr`, `dt_bias_ptr`, `raw_a_ptr`, `raw_b_ptr`). |
| `HcuLaFwdParams` | `344 B` | Forward training & SGLang `EXTEND` descriptor (`struct_size = 344`, `abi_version = 1`). |
| `HcuLaBwdParams` | `424 B` | Backward training descriptor (`struct_size = 424`, `abi_version = 1`). |
| `HcuLaRecurrentParams` | `288 B` | Zero-workspace `DECODE` (`T_q = 1`) & `TARGET_VERIFY` (`T_q in 2..16`) descriptor (`struct_size = 288`, `abi_version = 1`). |
| `HcuLaSuperDecodeParams` | `280 B` | 4-in-1 fused V-first GDN & KDA `SuperDecode` (`T = 1`, `0 B` caller workspace) descriptor (`struct_size = 280`, `abi_version = 1`). |

#### `HcuLaTopology` (`112 B`) Field Reference

| Field | C Type | Default (`*_init`) | Contract |
| --- | --- | --- | --- |
| `batch_size` | `int` | `1` | `> 0`. Must equal `1` when `is_varlen != 0`. |
| `num_tokens` | `int` | `0` | **Total tokens across the entire batch**: `B * T_seq` for dense (`num_tokens % batch_size == 0`), or `cu_seqlens[num_sequences]` for varlen. `num_tokens == 0` is a valid no-op (`SUCCESS`). |
| `num_sequences` | `int` | `1` | Must equal `batch_size` when `is_varlen == 0`; number of packed sequences `S >= 0` when `is_varlen != 0`. |
| `total_chunks` | `int` | `0` | Total 32-token chunks across all sequences. `0` auto-derives `B * ceil(T_seq / 32)` for dense, exact sum from `host_cu_seqlens` if supplied, or conservative `ceil(num_tokens / 32) + S` for device-only varlen. |
| `num_query_heads` | `int` | `0` | `Hq > 0`. |
| `num_value_heads` | `int` | `0` | `Hv > 0`, `Hv <= 16384`, and **`Hv % Hq == 0`** (`GQA / GVA = Hv / Hq`). |
| `head_dim_k`, `head_dim_v` | `int` | `128, 128` | Must both be `128` for `GDN` and `KDA`. |
| `householder_steps` | `int` | `1` | Must be `1` for `GDN` and `KDA`. |
| `is_varlen` | `int` | `0` | `0`: dense `[B, T_seq, ...]`; non-zero: packed varlen `[1, num_tokens, ...]` (`batch_size == 1`, `d_cu_seqlens != NULL` when `num_sequences > 0`). |
| `cache_indices_is_i64` | `int` | `0` | `0`: `d_cache_indices` is `int32_t[S]`; non-zero: `int64_t[S]`. |
| `num_xcds` | `int` | `0` | `>= 0` (`0` uses runtime default `1` on single-die `gfx936`/`gfx938`). |
| `execution_cu_limit` | `int` | `0` | `>= 0` (`0` uses full device CU count; `> 0` caps persistent block count). |
| `host_cu_seqlens` | `const int64_t*` | `NULL` | Optional host copy `int64_t[S + 1]` (`0 <= cu[0] <= ... <= cu[S] <= num_tokens`) enabling exact `total_chunks` derivation without D2H sync. |
| `d_cu_seqlens` | `const int64_t*` | `NULL` | Device cumulative sequence lengths `int64_t[S + 1]` (required when `is_varlen != 0 && S > 0`). |
| `d_chunk_offsets` | `const int64_t*` | `NULL` | Optional device 32-token chunk prefix offsets `int64_t[S + 1]` (computed via `hcu_la_prepare_varlen_chunk_offsets`; if `NULL`, derived on device automatically). |
| `d_cache_indices` | `const void*` | `NULL` | Device slot map `int32_t[S]` or `int64_t[S]`. Sentinel `< 0` (or `>= num_state_slots` when `num_state_slots > 0`) skips state pool R/W (`H_0 = 0`; in GDN Decode/Paged-Prefill and KDA Recurrent emits zero output for padded HIP-Graph slots, while KDA `EXTEND` computes prompt output from $H_0 = 0$ without writing `final_state`). |
| `d_has_initial_state` | `const uint8_t*` | `NULL` | Optional device mask `uint8_t[S]` (KDA `EXTEND` / `Recurrent`): `0` sets $H_0 = 0$ in-register without reading `initial_state_ptr`, while still writing terminal $H_T$ to `d_cache_indices[s]`. |
| `state_slot_stride_elems` | `int64_t` | `0` | Elements between consecutive slots in state pool (`0` defaults to contiguous `Hv * 16384`; if `> 0`, must be **even** and `>= Hv * 16384`). |
| `num_state_slots` | `int64_t` | `0` | Total slots in state pool (`0` falls back to `num_sequences` for span validation). Required when `num_slots > num_sequences` to validate full pool disjointness. |

#### `HcuLaGateFusion` (`80 B`) Field Reference

| Field | C Type | Default (`*_init`) | Contract |
| --- | --- | --- | --- |
| `scale` | `float` | `0.0f` | Must be finite. `0.0f` resolves to $1 / \sqrt{K} = 1/\sqrt{128} \approx 0.08838835$ unless `HCU_LA_FLAG_LITERAL_ZERO_SCALE` is set. |
| `l2norm_eps` | `float` | `1e-6f` | Finite and `>= 0.0f` (`0.0f` is honored literally). Used when `HCU_LA_FLAG_USE_QK_L2NORM` is set. |
| `softplus_beta` | `float` | `1.0f` | Finite (`<= 0.0f` falls back to `1.0f` in fused gate kernels): $\operatorname{softplus}(x) = \frac{1}{\beta}\ln(1 + e^{\beta x})$. |
| `softplus_threshold` | `float` | `20.0f` | Finite linear bypass threshold: returns $x$ directly when $\beta x > \text{threshold}$. |
| `lower_bound` | `float` | `0.0f` | Finite lower clamp (`< 0.0f`) applied to natural-log decay $g$ when `HCU_LA_FLAG_SAFE_GATE` is set on KDA. |
| `dt_bias_is_bf16` | `int` | `0` | `0`: `dt_bias_ptr` is `FP32`; non-zero: `BF16`. |
| `gating_input_is_fp32` | `int` | `0` | Controls gating input dtype: for fused gate projection (`FUSE_RAW_GATE`), `0` = `BF16` `raw_a_ptr`/`raw_b_ptr`, `1` = `FP32`. **On KDA, also selects `beta_ptr` dtype (`0` = `BF16` default, non-zero = `FP32`)**. |
| `d_skip_per_channel` | `int` | `0` | Reserved for `MAMBA2` (`0` on GDN/KDA). |
| `a_log_ptr` | `const float*` | `NULL` | `FP32 [Hv]` parameter `A_log` for `HCU_LA_FLAG_FUSE_RAW_GATE`. |
| `dt_bias_ptr` | `const void*` | `NULL` | Optional `FP32` or `BF16` (`dt_bias_is_bf16`) bias: `[Hv]` on GDN Decode, `[Hv, 128]` on KDA. |
| `raw_a_ptr` | `const void*` | `NULL` | Raw gate activation before `softplus`: `[B, Hv]` on GDN Decode, `[num_tokens, Hv, 128]` on KDA (`BF16` if `gating_input_is_fp32 == 0` else `FP32`). |
| `raw_b_ptr` | `const void*` | `NULL` | Raw $\beta$ pre-sigmoid activation `[..., Hv]` (`BF16` or `FP32`). |
| `d_skip_ptr`, `z_gate_ptr` | `const void*` | `NULL, NULL` | **Must be `NULL`** on `GDN` and `KDA` (non-null rejected with `INVALID_VALUE`). |

#### `HcuLaSuperDecodeParams` (`280 B`) Field Reference

| Field | C Type | Default (`*_init`) | Contract |
| --- | --- | --- | --- |
| `struct_size`, `abi_version` | `uint32_t` | `280, 1` | Validated by `hcu_la_super_decode_validate`. |
| `variant` | `HcuLaVariant` | `HCU_LA_VARIANT_GDN` | Supported for `HCU_LA_VARIANT_GDN` (`1`) and `HCU_LA_VARIANT_KDA` (`2`); other variants return `UNSUPPORTED`. |
| `flags` | `uint32_t` | `CONV_SILU \| USE_QK_L2NORM \| NORM_BEFORE_GATE \| SSM_IS_BF16 \| NORM_W_SHARED \| IDX_IS_I32` | Bitwise OR of `HcuLaSuperDecodeFlags`. |
| `q_ptr`, `k_ptr` | `const void*` | `NULL` | Required `BF16` `[B, Hq * 128]` (`4 B` aligned) with `q/k_row_stride_elems >= Hq * 128` (`0` -> `Hq * 128`). |
| `v_ptr`, `z_ptr` | `const void*` | `NULL` | `v_ptr` required `BF16` `[B, Hv * 128]`; `z_ptr` optional `BF16` `[B, Hv * 128]` (`NULL` disables SiLU gate). |
| `a_ptr`, `b_ptr` | `const void*` | `NULL` | Required `[B, Hv]` raw gate activations (`BF16` default, or `FP32` when `AB_IS_FP32` is set). |
| `a_log_ptr`, `dt_bias_ptr` | `const float*`, `const void*` | `NULL` | Required `[Hv]`: `a_log_ptr` is `FP32`; `dt_bias_ptr` is `BF16` (`FP32` when `DT_BIAS_IS_FP32` is set). |
| `conv_state_ptr` | `void*` | `NULL` | Required unless `SKIP_CONV` is set: in-place updated `[num_slots, conv_dim, W-1]` or `[num_slots, W-1, conv_dim]` (`conv_dim = 2*Hq*128 + Hv*128`), `BF16` or `FP32` (`CONV_STATE_IS_FP32`), described by `conv_state_{slot,dim,tok}_stride_elems`. |
| `conv_weight_ptr`, `conv_bias_ptr` | `const void*` | `NULL` | `conv_weight_ptr` required unless `SKIP_CONV` (`[conv_dim, W]`, `W = conv_width in {2, 3, 4}`, `conv_w_{dim,tok}_stride_elems`); `conv_bias_ptr` optional `[conv_dim]`. |
| `ssm_state_ptr` | `void*` | `NULL` | Required V-first paged state pool `[num_slots, Hv, V=128, K=128]`, `BF16` (`SSM_IS_BF16`) or `FP32`, `ssm_slot_stride_elems >= Hv * 16384` (`0` -> contiguous). |
| `norm_weight_ptr` | `const void*` | `NULL` | Optional RMSNorm weight: `[128]` when `NORM_W_SHARED` is set, else `[Hv, 128]` (`BF16` or `FP32` via `NORM_W_IS_FP32`); `NULL` skips RMSNorm. |
| `cache_indices_ptr` | `const void*` | `NULL` | Optional `int32_t[B]` (`IDX_IS_I32`) or `int64_t[B]` (`NULL` maps batch row `b` to slot `b`; `< 0` skips conv/SSM update and zeroes `out_ptr`). |
| `out_ptr` | `void*` | `NULL` | Required `BF16` `[B, Hv, 128]` (`out_row_stride_elems == 0` or `>= Hv * 128`). |
| `batch_size`, `num_query_heads`, `num_value_heads`, `num_state_slots`, `conv_width`, `num_xcds` | `int` | `0, 0, 0, 0, 4, 0` | `batch_size == 0` is a valid no-op; `Hv % Hq == 0`; `conv_width in {2, 3, 4}` unless `SKIP_CONV`. |
| `scale`, `l2norm_eps`, `rms_eps` | `float` | `0.0f, 1e-6f, 1e-6f` | `scale == 0.0f` resolves to `1 / sqrt(128)`. |

---

### 3.3 Tensor Shapes, Dtypes, Decay Semantics & Fused GDN Extensions

Let $N = \text{topo.num\_tokens}$ (`B * T_seq` for dense, `total_tokens` for varlen), $S = \text{topo.num\_sequences}$, $C_{\text{tot}} = \text{total\_chunks}$, and $N_{\text{slots}} = \text{num\_state\_slots} > 0 \ ? \ \text{num\_state\_slots} : S$.

#### Forward (`HcuLaFwdParams`) & Backward (`HcuLaBwdParams`) Tensors

| Pointer Field | Logical Shape (Contiguous Row-Major) | `GDN` Dtype | `KDA` Dtype | Notes |
| --- | --- | --- | --- | --- |
| `q_ptr`, `k_ptr` | `[N, Hq, 128]` | `BF16` | `BF16` | Required when `N > 0`. On `GDN` (`B == 1`), `hcu_la_fwd_strided_run` accepts 16B-aligned strided rows (`stride % 8 == 0`). |
| `v_ptr`, `o_ptr`, `dout_ptr` | `[N, Hv, 128]` | `BF16` | `BF16` | Required when `N > 0`. |
| `decay_g_ptr` | GDN: `[N, Hv]`<br>KDA: `[N, Hv, 128]` | `FP32` | `FP32` (or `BF16` when `FUSE_RAW_GATE && !gating_input_is_fp32 && a_log != NULL`) | Required unless `FUSE_RAW_GATE` supplies `raw_a_ptr`. See KDA decay modes below. |
| `beta_ptr` | `[N, Hv]` | `FP32` | **`BF16`** (`gating_input_is_fp32 == 0`, default) or **`FP32`** (`!= 0`) | Required unless `FUSE_RAW_GATE` supplies `raw_b_ptr`. |
| `write_w_ptr`, `dw_ptr` | N/A on GDN/KDA | Must be `NULL` | Must be `NULL` | Reserved for `GDN2` (non-null rejected on GDN/KDA). |
| `initial_state_ptr` | `[N_slots, Hv, 128, 128]` (`[K,V]` or `[V,K]`) | `FP32` or `BF16` (`INIT_STATE_BF16`) | `FP32` or `BF16` (`INIT_STATE_BF16`) | Optional (`NULL` -> $H_0 = 0$). Note: GDN BWD requires `FP32` `initial_state_ptr`. |
| `final_state_ptr` (FWD) | `[N_slots, Hv, 128, 128]` (`[K,V]` or `[V,K]`) | `FP32` or `BF16` (`FINAL_STATE_BF16`) | `FP32` or `BF16` (`FINAL_STATE_BF16`) | Optional. May equal `initial_state_ptr` for in-place update when init/final dtypes match. |
| `saved_factor0_ptr` | `[N, Hv, 32]` | `BF16` ($A = (I + \text{strictLower}(\beta K K^T \odot \Gamma))^{-1}$) | `BF16` ($A_{qk} \cdot \text{scale}$) | Non-null iff `ckpt_mode in {FACTORS_ONLY, FULL_WITH_H}`. |
| `saved_factor1_ptr` | GDN: `[N, Hv]`<br>KDA: `[N, Hv, 32]` | `FP32` (chunk-local log-decay cumsum) | `BF16` (unit lower-triangular $A_{kk}$) | Non-null iff `ckpt_mode in {FACTORS_ONLY, FULL_WITH_H}`. |
| `saved_h_ptr` | `[C_tot, Hv, 128, 128]` | `BF16` (matches `STATE_V_FIRST`) | `BF16` (K-first `H_before`) | Non-null iff `ckpt_mode == FULL_WITH_H`. |
| `cp_h0_ptr` | `[cp_h0_bytes / 4]` | `FP32` | `FP32` | Optional Auto-CP segment $H_0$ cache (`hcu_la_fwd_cp_cache_bytes`). |
| `dht_ptr`, `dh0_ptr` (BWD) | `[S, Hv, 128, 128]` (`[K,V]` or `[V,K]`) | `FP32` | `FP32` | Optional terminal state incoming gradient `dht_ptr` and initial state gradient `dh0_ptr`. |
| `dq_ptr`, `dk_ptr` (BWD) | `[N, Hq, 128]` | `BF16` (`dqkv_is_fp32` **must be `0`**) | `FP32` (`dqkv_is_fp32 != 0`) or `BF16` (`== 0`) | Note: `hcu_la_bwd_params_init` zeroes `dqkv_is_fp32 = 0`; set `dqkv_is_fp32 = 1` in C for FP32 KDA `dQ, dK` (`hcu_linear_attn.ops.bwd_op` defaults KDA to `1`). |
| `dv_ptr` (BWD) | `[N, Hv, 128]` | `BF16` | `BF16` | Always `BF16`. |
| `dg_ptr` (BWD) | GDN: `[N, Hv]`<br>KDA: `[N, Hv, 128]` | `FP32` | `FP32` ($\partial \mathcal{L} / \partial g_{\text{nat}}$) | Always `FP32` gradient w.r.t. per-token natural-log decay $g_{\text{nat}}$ (or raw pre-softplus input when `a_log_ptr != NULL`). |
| `dbeta_ptr` (BWD) | `[N, Hv]` | `FP32` | `FP32` | Always `FP32`. |
| `dz_ptr`, `dd_skip_ptr` (BWD) | N/A on GDN/KDA | Must be `NULL` | Must be `NULL` | Reserved for `MAMBA2`. |

#### KDA Decay Input Modes (`decay_g_ptr` vs. `HCU_LA_FLAG_FUSE_RAW_GATE`)

1. **Chunk-Local `log2` Cumsum Mode (`FUSE_RAW_GATE == 0`, FWD & BWD)**:
   - `decay_g_ptr` is `FP32 [N, Hv, 128]` containing chunk-local inclusive base-2 prefix sums $G_r = \sum_{u=0}^{r} g_{\text{nat}, u} \cdot \log_2 e$ within each 32-token chunk. Even in this mode, `BWD` outputs `dg_ptr` as $\partial \mathcal{L} / \partial g_{\text{nat}}$ (natural-log domain).
2. **Per-Token Natural-Log Mode (`FUSE_RAW_GATE != 0` and `fusion.a_log_ptr == NULL`, FWD & BWD)**:
   - `decay_g_ptr` is `FP32 [N, Hv, 128]` containing raw per-token natural-log decay $g_{\text{nat}} \le 0$ (matching `fla.ops.kda.chunk_kda`). The kernel computes chunk-local base-2 prefix sums internally.
3. **Fused Gate Projection Mode (`FUSE_RAW_GATE != 0` and `fusion.a_log_ptr != NULL`, FWD, BWD & Recurrent)**:
   - Computes $g_{\text{nat}} = -\exp(\text{a\_log}[h_v]) \cdot \operatorname{softplus}(x + \text{dt\_bias})$ on device, reading $x$ from `fusion.raw_a_ptr` if non-null (or `decay_g_ptr` on KDA when `raw_a_ptr == NULL`).
4. **Recurrent Unfused Mode (`FUSE_RAW_GATE == 0` in `HcuLaRecurrentParams`)**:
   - Both GDN (`[B, 1, Hv]`) and KDA (`[B, T_q, Hv, 128]`) consume per-token natural-log decay `decay_g_ptr` directly (`FP32`, no chunk cumsum exists in step-by-step recurrent execution). Setting `FUSE_RAW_GATE` in `HcuLaRecurrentParams` always requires `fusion.a_log_ptr != NULL`.

#### Recurrent Inference (`HcuLaRecurrentParams`) & Fused GDN Extensions

- **Zero-Workspace & Zero-LDS `DECODE` / `TARGET_VERIFY` (`hcu_la_recurrent_run`)**:
  - `q_ptr`, `k_ptr`: `BF16 [B, T_q, Hq, 128]` (optional even row stride `>= Hq * 128`); `v_ptr`: `BF16 [B, T_q, Hv, 128]` (optional even row stride `>= Hv * 128`); `o_ptr`: `BF16 [B, T_q, Hv, 128]`.
  - `state_in_ptr`, `state_out_ptr`: `[N_slots, Hv, 128, 128]` (`FP32` or `BF16`; `[K, V]` or `[V, K]`; optional even `state_slot_stride_elems >= Hv * 16384`).
  - **Speculative `TARGET_VERIFY` (`T_q in 2..16`, all 5 variants)**: `d_parent_token_idx == NULL` executes a linear MTP chain (`0 -> 1 -> ... -> T_q - 1`); `d_parent_token_idx != NULL` (`int32_t[B, T_q]`) executes an EAGLE draft tree (requires `intermediate_states_out_ptr != NULL`). Setting `commit_final_to_pool = 0` leaves the main `MambaPool` untouched during draft verification.
- **4-in-1 Fused GDN & KDA `SuperDecode` (`hcu_la_super_decode_run`)**:
  - Single-kernel launch (`0 B` caller workspace, HIP Graph capture-safe) fusing: (1) zero-copy strided read of `q, k, v, z, a, b` from `in_proj`; (2) in-place `causal_conv1d_update` ($W \in \{2, 3, 4\}$, optional SiLU) over `conv_dim = 2*Hq*128 + Hv*128`; (3) V-first (`[num_slots, Hv, V=128, K=128]`) paged GDN recurrent update (FP32 or BF16, optional Q/K L2Norm, fused gate projection); and (4) per-head `RMSNormGated`.
- **Fused Per-Head `RMSNormGated` (`hcu_la_rmsnorm_gated_bf16` & `hcu_la_rmsnorm_gated_quant_fp8`)**:
  - `head_dim == 128`, `0 B` LDS, optional 16B-aligned strided `x_ptr`/`z_ptr` (`stride % 8 == 0`), shared `[128]` or per-head `[num_heads, 128]` BF16/FP32 `w_ptr`.
  - `hcu_la_rmsnorm_gated_quant_fp8` dynamically quantizes each flattened token row `[num_heads * 128]` in one pass to `float8_e4m3fn` (`fp8_is_fnuz == 0`, default `fp8_max = 448.0f` when `<= 0.0f`) or `float8_e4m3fnuz` (`fp8_is_fnuz != 0`, default `fp8_max = 240.0f` when `<= 0.0f`), writing `q_out_ptr [num_rows, num_heads * 128]` and `FP32 scale_out_ptr [num_rows]` (`scale = max(row_amax / fp8_max, min_scale)`).

---

### 3.4 Unified C11 Entrypoints

```c
/* Forward (Training, SGLang EXTEND & Zero-Copy Strided GDN Prefill) */
void        hcu_la_fwd_params_init(HcuLaFwdParams* params);
HcuLaStatus hcu_la_fwd_validate(const HcuLaFwdParams* params);
size_t      hcu_la_fwd_workspace_bytes(const HcuLaFwdParams* params);
size_t      hcu_la_fwd_cp_cache_bytes(const HcuLaFwdParams* params);
HcuLaStatus hcu_la_fwd_bind_workspace(HcuLaFwdParams* params, void* workspace, size_t workspace_bytes);
HcuLaStatus hcu_la_fwd_run(const HcuLaFwdParams* params, hipStream_t stream);
HcuLaStatus hcu_la_fwd_strided_run(
                const HcuLaFwdParams* params,
                int64_t q_row_stride_elems,
                int64_t k_row_stride_elems,
                int64_t v_row_stride_elems,
                hipStream_t stream);

/* Backward (Training VJP) */
void        hcu_la_bwd_params_init(HcuLaBwdParams* params);
HcuLaStatus hcu_la_bwd_validate(const HcuLaBwdParams* params);
size_t      hcu_la_bwd_workspace_bytes(const HcuLaBwdParams* params);
HcuLaStatus hcu_la_bwd_bind_workspace(HcuLaBwdParams* params, void* workspace, size_t workspace_bytes);
HcuLaStatus hcu_la_bwd_run(const HcuLaBwdParams* params, hipStream_t stream);

/* Recurrent Inference (0 B workspace, 0 B LDS: DECODE & TARGET_VERIFY) */
void        hcu_la_recurrent_params_init(HcuLaRecurrentParams* params);
HcuLaStatus hcu_la_recurrent_validate(const HcuLaRecurrentParams* params);
HcuLaStatus hcu_la_recurrent_run(const HcuLaRecurrentParams* params, hipStream_t stream);

/* 4-in-1 Fused GDN SuperDecode (T = 1, 0 B caller workspace) */
void        hcu_la_super_decode_params_init(HcuLaSuperDecodeParams* params);
HcuLaStatus hcu_la_super_decode_validate(const HcuLaSuperDecodeParams* params);
HcuLaStatus hcu_la_super_decode_run(const HcuLaSuperDecodeParams* params, hipStream_t stream);

/* Standalone Fused Per-Head RMSNormGated (BF16 & Dynamic Per-Token FP8) & Q/K L2Norm */
HcuLaStatus hcu_la_rmsnorm_gated_bf16(
                const void* x_ptr, const void* z_ptr, const void* w_ptr, void* y_ptr,
                int64_t num_rows, int num_heads, int head_dim,
                int w_is_fp32, int w_per_head_shared, int norm_before_gate, float eps,
                int64_t x_row_stride_elems, int64_t z_row_stride_elems, int64_t y_row_stride_elems,
                hipStream_t stream);
HcuLaStatus hcu_la_rmsnorm_gated_quant_fp8(
                const void* x_ptr, const void* z_ptr, const void* w_ptr,
                void* q_out_ptr, float* scale_out_ptr,
                int64_t num_rows, int num_heads, int head_dim,
                int w_is_fp32, int w_per_head_shared, int norm_before_gate, int fp8_is_fnuz,
                float eps, float fp8_max, float min_scale,
                int64_t x_row_stride_elems, int64_t z_row_stride_elems, int64_t q_row_stride_elems,
                hipStream_t stream);
HcuLaStatus hcu_la_qk_l2norm_fwd(
                const void* q_ptr, const void* k_ptr, void* q_norm_ptr, void* k_norm_ptr,
                float* q_rstd_ptr, float* k_rstd_ptr,
                int64_t num_rows, int num_query_heads, float eps, hipStream_t stream);
HcuLaStatus hcu_la_qk_l2norm_bwd(
                const void* q_norm_ptr, const void* k_norm_ptr,
                const float* q_rstd_ptr, const float* k_rstd_ptr,
                const void* dq_norm_ptr, const void* dk_norm_ptr,
                void* dq_ptr, void* dk_ptr,
                int64_t num_rows, int num_query_heads, hipStream_t stream);

/* Varlen Metadata, Cache Lifecycle & Diagnostic Strings */
int         hcu_la_prepare_varlen_chunk_offsets(
                const int64_t* host_cu_seqlens, int num_sequences, int num_tokens,
                int chunk_size, int64_t* host_chunk_offsets_out, int* total_chunks_out);
void        hcu_la_release_caches(void);
const char* hcu_la_status_string(int status);
const char* hcu_la_variant_string(int variant);
```

---

### 3.5 Minimal C/C++ Usage Examples

#### Example A: KDA `I3` Zero-Saved-Factor Forward + Backward

```cpp
#include "hcu_la_c_api.h"
#include <cassert>

void launch_kda_train_step(
    const void* d_q, const void* d_k, const void* d_v,
    const float* d_g_nat, const void* d_beta_bf16, const void* d_dout,
    void* d_o, float* d_dq, float* d_dk, void* d_dv, float* d_dg, float* d_dbeta,
    void* (*arena_alloc)(size_t), int B, int T_seq, int Hq, int Hv, hipStream_t stream)
{
    HcuLaFwdParams fwd;
    hcu_la_fwd_params_init(&fwd);
    fwd.variant   = HCU_LA_VARIANT_KDA;
    fwd.ckpt_mode = HCU_LA_CKPT_NONE_RECOMPUTE;
    fwd.flags     = HCU_LA_FLAG_USE_QK_L2NORM | HCU_LA_FLAG_FUSE_RAW_GATE;
    fwd.topo.batch_size      = B;
    fwd.topo.num_sequences   = B;
    fwd.topo.num_tokens      = B * T_seq;
    fwd.topo.num_query_heads = Hq;
    fwd.topo.num_value_heads = Hv;

    fwd.q_ptr = d_q; fwd.k_ptr = d_k; fwd.v_ptr = d_v;
    fwd.decay_g_ptr = d_g_nat;
    fwd.beta_ptr    = d_beta_bf16;
    fwd.o_ptr       = d_o;

    const size_t fwd_ws_bytes = hcu_la_fwd_workspace_bytes(&fwd);
    void* d_fwd_ws = fwd_ws_bytes > 0 ? arena_alloc(fwd_ws_bytes) : nullptr;
    assert(hcu_la_fwd_bind_workspace(&fwd, d_fwd_ws, fwd_ws_bytes) == HCU_LA_STATUS_SUCCESS);
    assert(hcu_la_fwd_run(&fwd, stream) == HCU_LA_STATUS_SUCCESS);

    HcuLaBwdParams bwd;
    hcu_la_bwd_params_init(&bwd);
    bwd.variant      = HCU_LA_VARIANT_KDA;
    bwd.ckpt_mode    = HCU_LA_CKPT_NONE_RECOMPUTE;
    bwd.flags        = fwd.flags;
    bwd.topo         = fwd.topo;
    bwd.dqkv_is_fp32 = 1;

    bwd.q_ptr = d_q; bwd.k_ptr = d_k; bwd.v_ptr = d_v;
    bwd.decay_g_ptr = d_g_nat;
    bwd.beta_ptr    = d_beta_bf16;
    bwd.dout_ptr    = d_dout;
    bwd.dq_ptr = d_dq; bwd.dk_ptr = d_dk; bwd.dv_ptr = d_dv;
    bwd.dg_ptr = d_dg; bwd.dbeta_ptr = d_dbeta;

    const size_t bwd_ws_bytes = hcu_la_bwd_workspace_bytes(&bwd);
    void* d_bwd_ws = arena_alloc(bwd_ws_bytes);
    assert(hcu_la_bwd_bind_workspace(&bwd, d_bwd_ws, bwd_ws_bytes) == HCU_LA_STATUS_SUCCESS);
    assert(hcu_la_bwd_run(&bwd, stream) == HCU_LA_STATUS_SUCCESS);
}
```

#### Example B: Zero-Workspace SGLang EAGLE Tree `TARGET_VERIFY` (`KDA`) & 4-in-1 `SuperDecode` (`GDN`)

```cpp
#include "hcu_la_c_api.h"
#include <cassert>

void launch_kda_eagle_verify(
    const void* d_q, const void* d_k, const void* d_v,
    const float* d_g_nat, const void* d_beta_bf16,
    const void* d_mamba_pool_bf16, const int32_t* d_cache_indices,
    const int32_t* d_parent_token_idx,
    void* d_o, void* d_intermediate_states_bf16,
    int B, int T_q, int Hq, int Hv, int64_t num_pool_slots, hipStream_t stream)
{
    HcuLaRecurrentParams rec;
    hcu_la_recurrent_params_init(&rec);
    rec.variant = HCU_LA_VARIANT_KDA;
    rec.flags   = HCU_LA_FLAG_PAGED_INIT_STATE |
                  HCU_LA_FLAG_INIT_STATE_BF16 |
                  HCU_LA_FLAG_INTERMEDIATE_STATE_BF16 |
                  HCU_LA_FLAG_USE_QK_L2NORM;
    rec.batch_size            = B;
    rec.query_tokens_per_seq  = T_q;
    rec.num_query_heads       = Hq;
    rec.num_value_heads       = Hv;
    rec.commit_final_to_pool  = 0;
    rec.num_state_slots       = num_pool_slots;

    rec.d_cache_indices             = d_cache_indices;
    rec.d_parent_token_idx          = d_parent_token_idx;
    rec.q_ptr = d_q; rec.k_ptr = d_k; rec.v_ptr = d_v;
    rec.decay_g_ptr                 = d_g_nat;
    rec.beta_ptr                    = d_beta_bf16;
    rec.state_in_ptr                = d_mamba_pool_bf16;
    rec.o_ptr                       = d_o;
    rec.intermediate_states_out_ptr = d_intermediate_states_bf16;

    assert(hcu_la_recurrent_run(&rec, stream) == HCU_LA_STATUS_SUCCESS);
}

void launch_gdn_super_decode(
    const uint16_t* d_qkvzba, const float* d_a_log, const void* d_dt_bias_bf16,
    void* d_conv_state_bf16, const void* d_conv_w_bf16, const void* d_conv_b_bf16,
    void* d_ssm_pool_vfirst_bf16, const void* d_norm_w_shared_bf16,
    const int32_t* d_cache_indices, void* d_out_bf16,
    int B, int Hq, int Hv, int num_slots, hipStream_t stream)
{
    const int q_dim = Hq * 128;
    const int v_dim = Hv * 128;
    const int conv_dim = 2 * q_dim + v_dim;
    const int row_stride = conv_dim + v_dim + 2 * Hv;

    HcuLaSuperDecodeParams sup;
    hcu_la_super_decode_params_init(&sup);
    sup.batch_size      = B;
    sup.num_query_heads = Hq;
    sup.num_value_heads = Hv;
    sup.num_state_slots = num_slots;
    sup.conv_width      = 4;

    sup.q_ptr = d_qkvzba;
    sup.k_ptr = d_qkvzba + q_dim;
    sup.v_ptr = d_qkvzba + 2 * q_dim;
    sup.z_ptr = d_qkvzba + conv_dim;
    sup.b_ptr = d_qkvzba + conv_dim + v_dim;
    sup.a_ptr = d_qkvzba + conv_dim + v_dim + Hv;
    sup.a_log_ptr         = d_a_log;
    sup.dt_bias_ptr       = d_dt_bias_bf16;
    sup.conv_state_ptr    = d_conv_state_bf16;
    sup.conv_weight_ptr   = d_conv_w_bf16;
    sup.conv_bias_ptr     = d_conv_b_bf16;
    sup.ssm_state_ptr     = d_ssm_pool_vfirst_bf16;
    sup.norm_weight_ptr   = d_norm_w_shared_bf16;
    sup.cache_indices_ptr = d_cache_indices;
    sup.out_ptr           = d_out_bf16;

    sup.q_row_stride_elems = row_stride;
    sup.k_row_stride_elems = row_stride;
    sup.v_row_stride_elems = row_stride;
    sup.z_row_stride_elems = row_stride;
    sup.b_row_stride_elems = row_stride;
    sup.a_row_stride_elems = row_stride;
    sup.out_row_stride_elems        = v_dim;
    sup.conv_state_slot_stride_elems = static_cast<int64_t>(conv_dim) * 3;
    sup.conv_state_dim_stride_elems  = 3;
    sup.conv_state_tok_stride_elems  = 1;
    sup.conv_w_dim_stride_elems      = 4;
    sup.conv_w_tok_stride_elems      = 1;
    sup.ssm_slot_stride_elems        = static_cast<int64_t>(Hv) * 128 * 128;

    assert(hcu_la_super_decode_run(&sup, stream) == HCU_LA_STATUS_SUCCESS);
}
```

---

## 4. Layer 2: Unified Python Package (`hcu_linear_attn`)

`python/hcu_linear_attn/` binds directly to `libhcu_linear_attn.so` via `ctypes` and registers native `torch.library.custom_op` operators with `FakeTensor` (`torch.compile`) and PyTorch Autograd support. Importing `hcu_linear_attn` works even in CPU-only environments without PyTorch installed (exposing the pure `ctypes` C11 bindings).

### 4.1 Library Loading, Packaging Helpers & ABI Inspection

- `load_library(lib_path=None) -> HcuLaLibrary`: Resolves, loads, caches, and ABI-checks `libhcu_linear_attn.so` (`struct_size`, `HCU_LA_ABI_VERSION == 1`, and field offsets across all 6 C11 structs; registers `release_caches` via `atexit`).
- `get_library(lib_path=None) -> HcuLaLibrary`: Returns active override if set via `set_library`, else loads default library.
- `set_library(lib) -> Optional[Any]` / `clear_library_cache() -> None`: Override or reset cached library handle.
- `discover_library_path(lib_path=None) -> str` / `get_library_path(lib_path=None) -> Path`: Resolves `.so` path without loading.
- `get_include_dir() -> Path`: Returns the directory containing `hcu_la_c_api.h` (bundled wheel `hcu_linear_attn/include/` or source `include/`).
- `get_build_info() -> Optional[str]`: Returns bundled `BUILD_INFO.txt` metadata from wheel installs when present.
- `release_caches() -> None`: Releases any cached internal scratch buffers before device teardown.
- `assert_abi_layout() -> None`: Asserts 64-bit `LP64` runtime and exact byte sizes/offsets of all 6 C11 structs (`112, 80, 344, 424, 288, 280`).
- `resolve_variant(variant) -> HcuLaVariant`: Accepts enum, int, or string alias (`"gdn"`, `"gated_delta_net"`, `"gated_delta_rule"`, `"kda"`, `"kimi_delta_attention"`, `"mamba2"`, `"ssd"`, `"gdp"`, `"gdn2"`).
- `resolve_ckpt_mode(mode) -> HcuLaCkptMode`: Accepts enum, int, or string alias (`"none"` / `"none_recompute"` / `"recompute"` / `"i3"`, `"factors"` / `"factors_only"` / `"i0"`, `"full"` / `"full_with_h"`).
- `current_hip_stream(device=None) -> int`: Extracts raw `hipStream_t` integer from PyTorch without synchronizing (`0` on CPU).
- `HcuLaError(RuntimeError)`: Exception raised on non-zero `HcuLaStatus`, carrying `.status: int` and `.status_name: str`.

---

### 4.2 FLA-Compatible Training & Fused-Recurrent Entrypoints

`chunk_gated_delta_rule` and `chunk_kda` default to `checkpoint_mode=HcuLaCkptMode.NONE_RECOMPUTE` (`I3`, `0 B` cross-layer saved factor buffers) and differentiate with respect to `q`, `k`, `v`, `g`, `beta`, and `initial_state` (plus incoming `dht` when `output_final_state=True`). On GDN inference (`B == 1`, `no_grad`), 16B-aligned strided `[1, T, H, 128]` slices from `mixed_qkv` automatically route zero-copy through `hcu_la_fwd_strided_run`.

#### `hcu_linear_attn.chunk_gated_delta_rule` & `fused_recurrent_gated_delta_rule` (`GDN`)

```python
def chunk_gated_delta_rule(
    q: Tensor,                              # [B, T, Hq, 128] or varlen [T, Hq, 128] (BF16)
    k: Tensor,                              # [B, T, Hq, 128] or varlen [T, Hq, 128] (BF16)
    v: Tensor,                              # [B, T, Hv, 128] or varlen [T, Hv, 128] (BF16, Hv % Hq == 0)
    g: Tensor,                              # [B, T, Hv] or varlen [T, Hv] (FP32 natural-log decay)
    beta: Tensor,                           # [B, T, Hv] or varlen [T, Hv] (FP32 update rate)
    scale: Optional[float] = None,          # None -> 1 / sqrt(128); 0.0 -> literal 0.0
    initial_state: Optional[Tensor] = None, # [S, Hv, 128, 128] FP32 (or BF16 in inference/no-grad)
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[Tensor] = None,    # int64 [S + 1] device/CPU cumulative lengths for packed varlen
    *,
    use_qk_l2norm: Optional[bool] = None,   # Overrides use_qk_l2norm_in_kernel when not None
    l2norm_eps: float = 1e-6,
    checkpoint_mode: Union[int, str, HcuLaCkptMode] = HcuLaCkptMode.NONE_RECOMPUTE,
    state_v_first: bool = False,            # False: [S, Hv, K, V]; True: [S, Hv, V, K]
    auto_cp: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None, # Avoids D2H sync during HIP Graph capture
    chunk_offsets: Optional[Tensor] = None,          # Precomputed int64 [S + 1] chunk prefix offsets
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]: ...

def fused_recurrent_gated_delta_rule(
    q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = True,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    *,
    use_qk_l2norm: Optional[bool] = None,
    l2norm_eps: float = 1e-6,
    cu_seqlens: Optional[Tensor] = None,
    state_v_first: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    num_xcds: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]: ...
# Dense T == 1 inference (no_grad) dispatches directly to 0-WS hcu_linear_attn::recurrent;
# training, varlen, or T > 1 delegates seamlessly to chunk_gated_delta_rule.
```

#### `hcu_linear_attn.chunk_kda` & `fused_recurrent_kda` (`KDA`)

```python
def chunk_kda(
    q: Tensor,                              # [B, T, Hq, 128] or varlen [T, Hq, 128] (BF16)
    k: Tensor,                              # [B, T, Hq, 128] or varlen [T, Hq, 128] (BF16)
    v: Tensor,                              # [B, T, Hv, 128] or varlen [T, Hv, 128] (BF16, Hv % Hq == 0)
    g: Tensor,                              # [B, T, Hv, 128] or varlen [T, Hv, 128] (FP32 channel decay)
    beta: Tensor,                           # [B, T, Hv] or varlen [T, Hv] (BF16 or FP32)
    scale: Optional[float] = None,          # None -> 1 / sqrt(128); 0.0 -> literal 0.0
    initial_state: Optional[Tensor] = None, # [S, Hv, 128, 128] FP32 or BF16
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[Tensor] = None,
    *,
    use_qk_l2norm: Optional[bool] = None,
    l2norm_eps: float = 1e-6,
    safe_gate: bool = False,                # Sets HCU_LA_FLAG_SAFE_GATE
    g_is_cumsum_log2: bool = False,         # False (default): g is per-token natural-log g <= 0 (FLA standard);
                                            # True: g is already chunk-local log2 cumsum
    checkpoint_mode: Union[int, str, HcuLaCkptMode] = HcuLaCkptMode.NONE_RECOMPUTE,
    state_v_first: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    chunk_offsets: Optional[Tensor] = None,
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]: ...

def fused_recurrent_kda(
    q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = True,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    *,
    use_qk_l2norm: Optional[bool] = None,
    l2norm_eps: float = 1e-6,
    safe_gate: bool = False,
    cu_seqlens: Optional[Tensor] = None,
    state_v_first: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    num_xcds: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]: ...
# Dense 1 <= T <= 16 inference (no_grad) dispatches directly to 0-WS hcu_linear_attn::recurrent;
# training, varlen, or T > 16 delegates seamlessly to chunk_kda.
```

> **Note on `chunk_mamba2`, `chunk_gdp`, `chunk_gdn2`, `fused_recurrent_gdn2`**: All 5 linear-attention variants (`GDN`, `KDA`, `Mamba-2`, `GDP`, `GDN-2`) are natively supported on both `gfx936` and `gfx938` across PyTorch Autograd, `FakeTensor` / `torch.compile`, and SGLang `EXTEND` / `DECODE` / `TARGET_VERIFY` (`hcu_la_super_decode_run` supports `GDN` and `KDA`).

#### PyTorch Autograd Example

```python
import torch
from hcu_linear_attn import chunk_gated_delta_rule, chunk_kda

device = "cuda"
B, T, Hq, Hv, D = 2, 1024, 8, 16, 128

q = torch.randn(B, T, Hq, D, device=device, dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(B, T, Hq, D, device=device, dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(B, T, Hv, D, device=device, dtype=torch.bfloat16, requires_grad=True)
g_kda = (-torch.rand(B, T, Hv, D, device=device, dtype=torch.float32)).requires_grad_(True)
beta = torch.sigmoid(torch.randn(B, T, Hv, device=device, dtype=torch.bfloat16)).requires_grad_(True)

o, ht = chunk_kda(
    q, k, v, g_kda, beta,
    use_qk_l2norm_in_kernel=True,
    output_final_state=True,
    checkpoint_mode="i3",
)
loss = o.float().square().mean() + ht.square().mean()
loss.backward()
```

---

### 4.3 SGLang Inference Entrypoints (`MambaPool` & `HybridLinearAttnAdapter`)

#### `MambaPool`

```python
@dataclass
class MambaPool:
    ssm_states: Tensor          # [num_slots, Hv, K, V] or [num_slots, Hv, V, K], float32 or bfloat16
    state_v_first: bool = False

    @classmethod
    def allocate(
        cls,
        num_slots: int,
        num_value_heads: int,
        head_dim_k: int = 128,
        head_dim_v: int = 128,
        *,
        dtype: torch.dtype = torch.float32,
        state_v_first: bool = False,
        slot_stride_elems: Optional[int] = None, # Optional even stride >= Hv * 16384
        device: Optional[Union[str, torch.device]] = None,
        zero_init: bool = True,
    ) -> "MambaPool": ...
```

#### `HybridLinearAttnAdapter` & Functional Shortcuts (`extend`, `decode`, `target_verify`, `super_decode`)

```python
adapter = HybridLinearAttnAdapter(
    variant="kda",              # "gdn" / HcuLaVariant.GDN or "kda" / HcuLaVariant.KDA
    state_v_first=False,
    use_qk_l2norm=True,
    l2norm_eps=1e-6,
    scale=None,
    allow_neg_eigval=False,
    safe_gate=False,
    fuse_beta_sigmoid=False,
    lower_bound=0.0,
    softplus_beta=1.0,
    softplus_threshold=20.0,
    num_xcds=0,
    execution_cu_limit=0,
)
```

1. **`adapter.extend(...) -> Tensor` (Prefill / Mixed Prefix-Cached Chunked Prefill)**:
   - Accepts packed 3D `q, k: [T, Hq, 128]`, `v: [T, Hv, 128]` (or 4D `[1, T, ...]`, including zero-copy 16B-aligned strided `mixed_qkv` slices on GDN), returning matching BF16 output while updating `ssm_states` (`MambaPool` or 4D `Tensor`) **in-place** at `cache_indices` (`-1` skips pool R/W).
   - Sequence boundaries: `cu_seqlens` or alias `query_start_loc` (`int64 [S + 1]`), plus optional `host_cu_seqlens` and `chunk_offsets` for zero-D2H HIP Graph compatibility.
   - `has_initial_state`: Optional `bool` or `uint8` `[S]` device mask (`False`/`0` sets $H_0 = 0$ in-register on KDA without reading `ssm_states`).
2. **`adapter.decode(...) -> Tensor` (`T = 1`, `0 B` Workspace, `0 B` LDS, HIP Graph Safe)**:
   - Accepts 3D `[B, H, 128]` or 4D `[B, 1, H, 128]` (including zero-copy strided slices from fused QKV), with either `(g, beta)` or fused `(a=..., b=..., A_log=..., dt_bias=...)`.
3. **`adapter.target_verify(...) -> Tensor` (`T_q in 1..16`, `0 B` Workspace, `0 B` LDS, `KDA`)**:
   - Accepts 4D `[B, T_q, H, 128]` or flat 3D `[B * T_q, H, 128]` with `query_tokens_per_seq=T_q` (`cache_steps=T_q`). Supports linear MTP chain (`parent_token_idx=None`) and EAGLE tree (`parent_token_idx` / `retrieve_parent_token`, `intermediate_states_out` / `intermediate_states_buffer`, `commit_final_to_pool=False`).
4. **`adapter.super_decode(...)` / `hcu_linear_attn.super_decode(...) -> Tensor` (`T = 1`, 4-in-1 Fused V-First GDN Decode)**:
   - Accepts `ssm_states` as a V-first `MambaPool(..., state_v_first=True)` or 4D `Tensor` `[num_slots, Hv, V=128, K=128]` (BF16/FP32), `conv_state` (`[num_slots, conv_dim, W-1]` or `[num_slots, W-1, conv_dim]`), `conv_weight` (`[conv_dim, W]` or `[conv_dim, 1, W]`), optional `conv_bias`, `a_log` (`A_log`), `dt_bias`, optional `norm_weight` (`[128]` or `[Hv, 128]`), `cache_indices`, and any of 4 zero-copy input views: `qkvzba` (`[q|k|v|z|b|a]`), `mixed_qkvz` + `mixed_ba`, `mixed_qkv` + `z,a,b`, or explicit `q,k,v,z,a,b`. Returns `BF16 [B, Hv, 128]`.

Module-level convenience functions `hcu_linear_attn.extend`, `hcu_linear_attn.decode`, `hcu_linear_attn.target_verify`, and `hcu_linear_attn.super_decode` expose the same functionality directly.

#### SGLang + HIP Graph Capture Example

```python
import torch
from hcu_linear_attn import HybridLinearAttnAdapter, MambaPool

device = "cuda"
Hq, Hv, D = 8, 16, 128
pool = MambaPool.allocate(num_slots=64, num_value_heads=Hv, dtype=torch.bfloat16, state_v_first=True, device=device)
kda = HybridLinearAttnAdapter("kda", state_v_first=True, use_qk_l2norm=True)

cu_seqlens = torch.tensor([0, 64, 160], dtype=torch.int64, device=device)
slots_ext  = torch.tensor([3, 9], dtype=torch.int32, device=device)
has_init   = torch.tensor([0, 1], dtype=torch.uint8, device=device)
q_ext = torch.randn(160, Hq, D, device=device, dtype=torch.bfloat16)
k_ext = torch.randn(160, Hq, D, device=device, dtype=torch.bfloat16)
v_ext = torch.randn(160, Hv, D, device=device, dtype=torch.bfloat16)
g_ext = -torch.rand(160, Hv, D, device=device, dtype=torch.float32)
b_ext = torch.sigmoid(torch.randn(160, Hv, device=device, dtype=torch.bfloat16))

o_ext = kda.extend(
    q_ext, k_ext, v_ext, g_ext, b_ext,
    ssm_states=pool, cache_indices=slots_ext,
    query_start_loc=cu_seqlens, host_cu_seqlens=[0, 64, 160],
    has_initial_state=has_init,
)

B = 4
q_dec = torch.randn(B, Hq, D, device=device, dtype=torch.bfloat16)
k_dec = torch.randn(B, Hq, D, device=device, dtype=torch.bfloat16)
v_dec = torch.randn(B, Hv, D, device=device, dtype=torch.bfloat16)
g_dec = -torch.rand(B, Hv, D, device=device, dtype=torch.float32)
b_dec = torch.sigmoid(torch.randn(B, Hv, device=device, dtype=torch.bfloat16))
slots_dec = torch.tensor([3, 9, -1, -1], dtype=torch.int32, device=device)

graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    o_dec = kda.decode(q_dec, k_dec, v_dec, g_dec, b_dec, ssm_states=pool, cache_indices=slots_dec)
graph.replay()
```

---

### 4.4 Standalone Normalization & Low-Level `torch.library.custom_op` Operators

#### Standalone Fused Normalization & Quantization Helpers

- `hcu_linear_attn.rmsnorm_gated(x, weight, z=None, *, eps=1e-6, norm_before_gate=True, out=None, stream=None) -> Tensor`: Fused per-head `RMSNormGated` on `BF16 [..., Hv, 128]` with shared `[128]` or per-head `[Hv, 128]` BF16/FP32 `weight`.
- `hcu_linear_attn.rmsnorm_gated_quant_fp8(x, weight, z=None, *, eps=1e-6, norm_before_gate=True, fp8_dtype=None, fp8_max=None, min_scale=1e-12, out=None, scale_out=None, stream=None) -> Tuple[Tensor, Tensor]`: Fused per-head `RMSNormGated` + per-token dynamic FP8 quantization (`torch.float8_e4m3fn` or `torch.float8_e4m3fnuz`), returning `(q_out [M, Hv * 128], scale_out [M, 1] FP32)`.
- `hcu_linear_attn.qk_l2norm_fwd(q, k, *, eps=1e-6, output_rstd=False, stream=None)` & `hcu_linear_attn.qk_l2norm_bwd(q_norm, k_norm, q_rstd, k_rstd, dq_norm, dk_norm, *, stream=None)`: Standalone FP32 Q/K L2-normalization and VJP on `BF16 [..., Hq, 128]`.

#### Low-Level `torch.library.custom_op` Operators

| Custom Op Name | Python Symbol | Mutated Tensor Args | Return Signature |
| --- | --- | --- | --- |
| `hcu_linear_attn::fwd` | `fwd_op` | `()` (pure functional; autograd registered) | `(o, final_state, saved_factor0, saved_factor1, saved_h, cp_h0)` (unused optional outputs are 0-element tensors) |
| `hcu_linear_attn::bwd` | `bwd_op` | `()` | `(dq, dk, dv, dg, dbeta, dw, dz, dd_skip, dh0)` |
| `hcu_linear_attn::recurrent` | `recurrent_op` | `("state_in", "state_out", "intermediate_states_out")` | `o: BF16 [B, T_q, Hv, V]` (`0 B` workspace, HIP Graph safe) |
| `hcu_linear_attn::extend_inplace` | `extend_inplace_op` | `("ssm_states",)` | `o: BF16 [B, T_seq, Hv, V]` |

Helper `hcu_linear_attn.derive_total_chunks(variant, batch_size, num_tokens, num_sequences, householder_steps, is_varlen, total_chunks=0, host_cu_seqlens=None) -> int` computes the chunk count used for buffer sizing.

---

## 5. Memory Alignment, Aliasing, Extra-VRAM & HIP Graph Contracts

1. **Pointer & Stride Alignment**:
   - Standard PyTorch / `hipMalloc` allocations (`>= 256 B` aligned) satisfy all alignment constraints automatically.
   - Custom sub-allocators must respect:
     - `16 B` base alignment and row strides in multiples of `8` BF16 elements (`16 B`) for `hcu_la_fwd_strided_run` and strided `hcu_la_rmsnorm_gated_*`.
     - Even element strides (`4 B` aligned for BF16) for `HcuLaRecurrentParams::{q,k,v}_row_stride_elems` and `state_slot_stride_elems` (`8 B` base alignment for FP32 state pools, `4 B` for BF16 state pools).
     - `64 B` alignment on GDN `saved_factor0_ptr` / `saved_h_ptr` and `8 B` alignment on `saved_factor1_ptr` for zero-copy fast32 checkpoint reuse.
     - Workspace buffers passed to `*_bind_workspace` should be `256 B` aligned (all internal sub-buffers are padded to `256 B` boundaries).
2. **Disjoint Aliasing & In-Place State Update**:
   - Read-only input tensors (e.g., `q_ptr == k_ptr`) may alias freely.
   - Every writable buffer (`o_ptr`, `out_ptr`, `final_state_ptr`, `state_out_ptr`, `intermediate_states_out_ptr`, `saved_*`, `cp_h0_ptr`, `dq/dk/dv/dg/dbeta/dh0`, `workspace_ptr`) must be **strictly byte-disjoint** from all inputs and all other writable buffers, with **one explicit exception**:
     - Exact in-place state update (`initial_state_ptr == final_state_ptr` in `FWD`, `state_in_ptr == state_out_ptr` in `Recurrent`, or in-place `conv_state_ptr` / `ssm_state_ptr` in `SuperDecode`) is permitted if and only if input and output state element dtypes match (`INIT_STATE_BF16 == FINAL_STATE_BF16`) and active sequences in a batch map to **distinct** non-negative `cache_indices` slots.
   - Partial range overlaps or 64-bit pointer arithmetic wrap-arounds are rejected deterministically by `hcu_la_*_validate` with `HCU_LA_STATUS_INVALID_VALUE`.
3. **Extra-VRAM & HIP Graph Safety**:
   - Zero implicit `hipMalloc` / `hipFree` or stream/host synchronization occurs inside `hcu_la_{fwd,fwd_strided,bwd,recurrent,super_decode}_run`, `hcu_la_rmsnorm_gated_*`, or `hcu_la_qk_l2norm_*`.
   - For varlen calls inside a `torch.cuda.CUDAGraph` / `hipStreamBeginCapture` region, pre-supply `chunk_offsets` and `host_cu_seqlens` (or `total_chunks`) so Python wrappers do not copy `cu_seqlens` from device to host to compute chunk counts.
