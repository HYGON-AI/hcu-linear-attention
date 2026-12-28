# GDN — Gated DeltaNet (`gfx936` / `gfx938`, Chunk-32)

## 1. Mathematical Contract

Given dense or packed-varlen BF16 sequences $Q, K \in \mathbb{BF16}^{T \times H_q \times 128}$ (with optional fused FP32 L2-normalization $\hat{x} = x / \sqrt{\|x\|_2^2 + \varepsilon}$ for $\varepsilon \ge 0$), $V, dO \in \mathbb{BF16}^{T \times H_v \times 128}$, raw log-decay $g_{\text{raw}} \in \mathbb{R}^{T \times H_v}$, update rate $\beta \in \mathbb{R}^{T \times H_v}$, and optional dense or paged initial state $H_0 \in \mathbb{R}/\mathbb{BF16}^{S \times H_v \times 128 \times 128}$ (`state_v_first` $\in \{0, 1\}$, `Hv % Hq == 0`, zero-copy strided `mixed_qkv` supported via `hcu_la_fwd_strided_run`):

1. **Forward (Chunk-32)**: Prefix-accumulate $\ell_t = \sum_{u \le t} g_{\text{raw},u}$ and solve $(I + \operatorname{strictLower}(\operatorname{diag}(\beta) K K^T \odot \Gamma)) A = I$ in FP32, export compact causal $S_{qk} = Q K^T$, propagate $H_{\text{next}} = e^{\ell_{\text{last}}} H + K^T V_{\text{new}}$, and emit $O = \text{scale} \cdot (\operatorname{diag}(e^{\ell}) Q H + (Q K^T \odot \Gamma_{\ge}) Y)$ plus optional checkpoints (`A, g, H`, `cp_h0_ptr`, `H_T`).
2. **Backward (Chunk-32)**: Compute exact reverse-mode gradients $(dQ, dK, dV, d\beta, dg$, optional $dH_0)$ with 3 valid checkpoint modes (`0`-saved recompute, `A+g`-only, or full `A+g+H`) and inlined FP32 Q/K L2-norm VJP inside `bwd_gqa_reduce_dq_dk_gfx938_kernel` (eliminating standalone `qk_l2norm_bwd_kernel` HBM round-trips).
3. **Recurrent Decode, Speculative `TARGET_VERIFY` & Super Decode**: Zero-LDS, zero-workspace dense/paged V-first & K-first `DECODE` (`T_q=1`) and `TARGET_VERIFY` (`T_q in [1..16]`, linear MTP chains and EAGLE draft trees via `d_parent_token_idx`, `intermediate_states_out`, mixed FP32/BF16 states, optional `SAFE_GATE` / fused gating), 4-in-1 `SuperDecode` (`hcu_la_super_decode_run`: strided split + causal `conv1d` update + paged GDN decode + `RMSNormGated`), and standalone pure-DPP `RMSNormGated` (`BF16` & `FP8`).

## 2. Kernel Decomposition (`csrc/ops/gdn/gfx936-gfx938/`)

- **Unified Dispatch (`csrc/api/hcu_la_dispatch.cpp`, `csrc/ops/gdn/gdn_dispatch.cpp`, `csrc/ops/gdn/gfx936-gfx938/flash_gfx938_api.cpp`)**:
  - Exposes all GDN entrypoints strictly through the unified pure-C11 API (`include/hcu_la_c_api.h`) and unified Python package (`python/hcu_linear_attn/`), keeping internal backend helpers symbol-hidden (`-fvisibility=hidden` / `HCU_LA_GDN_INTERNAL`).
  - Generates varlen `chunk_offsets`, Auto-CP segment metadata (`build_fast_cp_meta_kernel`), and longest-document-first LPT order (`build_varlen_lpt_order_kernel`, up to `1024` docs) on device for zero-sync HIP Graph capture.
- **Forward Prefill (`flash_fwd_ag_gfx938.cpp`, `flash_fwd_chunk_gfx938.cpp`)**:
  - Stage 1: `fwd_ag_qk_gqa1_pair_gfx938_kernel` and `fwd_ag_qk_gfx938_kernel` (`256` threads, `4 CTAs/CU`, optional fused Q/K L2Norm, 0%-conflict `plain16x32`, native `#if defined(__gfx938__)` MLS fast path).
  - Stage 2: `fwd_cp_seed_gfx938_kernel` (`512` threads, `2 CTAs/CU`, calibrated `min_seg=25`) and 3-CTA/CU `H^T`-resident `fwd_chunk_fused_ho[_bv128]_gfx938_kernel` (`BV=64/128`, `<= 21.3 KiB` LDS/CTA).
- **Backward (`flash_bwd_gfx938.cpp`)**:
  - 4-stage pipeline: `bwd_ag_qk_kk_gfx938_kernel` -> `bwd_prepare_h[_ht_mls938]_kernel` (3-CTA/CU `H^T` + zero-recompute `WY`) -> `bwd_core_{8wave,ht_mls938}_kernel` (3-CTA/CU `dH^T`, `v_bfi_b32` pure-VALU masks) -> `bwd_gqa_reduce_dq_dk_gfx938_kernel` (with inlined Q/K L2Norm VJP, `+ bwd_cp_seed_{fwd,dht}_gfx938_kernel` for Auto-CP).
- **Decode, `TARGET_VERIFY`, Super Decode & `RMSNormGated` (`flash_fwd_{decode,verify,super_decode,rmsnorm_gated}_gfx938.cpp`)**:
  - `fwd_decode_[paged_]{vfirst,kfirst}[_bf16]_kernel`, `gdn_verify_{vfirst,kfirst}_*` (`6` kernels, `0 B` WS/LDS, MTP chain & EAGLE tree, mixed FP32/BF16, `SAFE_GATE`), `qk_l2norm_{fwd,bwd}_kernel`, 3-regime `super_decode_*_kernel` (lock-free 1-head low-batch, GQA-2 fused, 2-stage fused), and `rmsnorm_gated_{bf16,quant_fp8}_d128*_kernel`.

## 3. LDS, Register & ISA Envelope (`gfx936` vs `gfx938`)

- **Shared `gfx936`/`gfx938` limits**: `wave64`, `4 SIMDs/CU`, `64 KiB` LDS/CU (`512 B` SPI granule), hard `<= 32 KiB`/CTA (`<= 21.3 KiB`/CTA for 3-CTA/CU engines; `0 B` LDS on Decode), `768` VGPRs/SIMD (`-mllvm -support-768-vgprs=true`), `1024` SGPRs/SIMD, `0` spills, `0` private scratch, `0` generic `flat_*` on hot loops, hot `.text <= 32 KiB`.
- **Forbidden unsupported ISA**: Zero `s_abarrier*`, `s_ebarrier*`, `s_set_vgpr_size`, `matrix_load* bps`, or `mmac_f32_32x32*`.
- **Strict `gfx936` / `gfx938` split**: All `gfx938`-only instructions (`v_cvt_bf16_f32`, `matrix_load_32x32*`, `ds_read_mt16x32*`, `ds_read_matrix_trans_format*`, FP8 MMAC) are strictly guarded by `#if defined(__gfx938__)` in `csrc/ops/gdn/gfx936-gfx938/primitives_gfx938.h`.

## 4. Synchronization & Workspace Contract

- Uses standard workgroup `__syncthreads()` (`s_barrier`) and wave-level DPP/shuffle intrinsics; all `v_mmac` calls are convergent (`0` `[ISA-MMAC-DIVERGENT]`).
- `chunk_gated_delta_rule` defaults to `CKPT_NONE_RECOMPUTE` (`I3`, `0 B` cross-layer saved factors), BWD workspace sizing shares routing with launch, `T=1` Decode uses `0 B` workspace/LDS, and internal cached scratch is freed cleanly by `hcu_la_release_caches()`.

## 5. Verification & Admission Gates

- **Host & Python contracts**: `HCU_LA_HOST_ONLY=ON` (`ctest`), `tests/python/{test_host_contracts,test_python_wrapper,test_abi_and_fake}.py`, `gates/audit_vram_ledger.py`.
- **Static ISA/occupancy gate**: `gates/check_asm_gates_gfx938.py --build-dir build_938 --arch gfx938` and `--arch gfx936` (CoV5 ROCm 6.3.3 & CoV6 ROCm 7).
- **GPU numerical & Roofline suite**: `./test_gdn_e2e --api-check-only=1 --vram-audit=1 --self-test=1 --decode-test=1` and `tests/gdn/bench_gfx938_roofline.py`.
