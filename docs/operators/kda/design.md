# KDA — Kimi Delta Attention (`gfx936` / `gfx938`, Chunk-32)

## 1. Mathematical Contract

Given dense or packed-varlen BF16 sequences $Q, K \in \mathbb{BF16}^{T \times H_q \times 128}$ (with optional in-kernel FP32 L2-normalization $\hat{x} = x / \sqrt{\|x\|_2^2 + \varepsilon}$), $V, dO \in \mathbb{BF16}^{T \times H_v \times 128}$, channel-wise decay $g \in \mathbb{R}^{T \times H_v \times 128}$ (chunk-local base-2 cumsum $g_{\text{cum}}$ or raw natural-log $g_{\text{nat}} \le 0$ / fused $-\exp(a_{\log}) \cdot \operatorname{softplus}(x + \text{dt\_bias})$ under `HCU_LA_FLAG_FUSE_RAW_GATE`, optional `SAFE_GATE` `lower_bound < 0`), scalar update rate $\beta \in \mathbb{BF16}/\mathbb{R}^{T \times H_v}$ (optional `FUSE_BETA_SIGMOID` and `ALLOW_NEG_EIGVAL` $\times 2$), and optional dense or paged state $H_0 \in \mathbb{R}/\mathbb{BF16}^{S \times H_v \times 128 \times 128}$ (`state_v_first` $\in \{0, 1\}$, arbitrary `GQA` `Hv % Hq == 0`):

$$H_t = \operatorname{diag}(e^{g_t}) H_{t-1} + k_t \bigl(\beta_t (v_t - k_t^T \operatorname{diag}(e^{g_t}) H_{t-1})\bigr)^T, \qquad o_t = \text{scale} \cdot q_t^T H_t.$$

1. **Forward & Paged `EXTEND` (Chunk-32)**: Computes chunk-local log2 cumsum $G_r = \sum_{u \le r} \max(g_u \log_2 e, -320)$ (preventing FP32 `-Inf` cumsum underflow without `SAFE_GATE`), solves $(I + \operatorname{strictLower}(\operatorname{diag}(\beta) (K \odot 2^G)(K \odot 2^{-G})^T)) A_{kk} = I$ via 3-step 2-term BF16-split (`hi + lo`, 14-bit mantissa) Schur inversion (`16x16` forward sub + `16x16` 2-term BF16-split MMAC off-diagonal block using `0 B` extra LDS, with exact FP32 cold rescue when $|G| > 36$ or $|K_{\text{neg}}| \ge 2^{50}$), propagates $H_{\text{next}} = \operatorname{diag}(2^{G_{\text{last}}}) H + (K \odot 2^{G_{\text{last}}-G})^T U_{\text{new}}$, and emits $O$ plus optional checkpoints (`saved_factor0` = $A_{qk}\cdot\text{scale}$, `saved_factor1` = $A_{kk}$ unit lower-tri, `saved_h` = K-first BF16 $H_{\text{before}}$, `cp_h0_ptr` for Auto-CP). In paged `EXTEND`, `slot == -1` skips pool R/W (`H_0 = 0`) and still computes $O$ from $H_0 = 0$.
2. **Backward (Chunk-32)**: Computes exact reverse-mode gradients $(dQ, dK \in \mathbb{FP32}, dV \in \mathbb{BF16}, dG = \partial L / \partial g_{\text{nat}} \in \mathbb{FP32}, d\beta \in \mathbb{FP32}$, optional $dH_0 \in \mathbb{FP32}$) across all 3 checkpoint modes (`I3` 0-saved recompute, `FACTORS_ONLY`, `FULL_WITH_H`), optional Q/K L2Norm VJP, and single-scan FP32 $dG$ (`lt_k + sum(k*dk_Kg) + suffix(dg_base - k*dk_Kg)`).
3. **Recurrent Inference & 4-in-1 `SuperDecode`**: Strictly **`0 B` workspace** and **`0 B` LDS** across K-first/V-first `DECODE` (`T_q=1`) & `TARGET_VERIFY` (`T_q in [1..16]`), FP32/BF16/mixed states, strided fused-QKV, `d_write_cache_indices` (`int32`/`int64`), `d_has_initial_state`, `commit_final_to_pool` $\in \{0, 1\}$, linear MTP chains and EAGLE trees (`d_parent_token_idx`, `intermediate_states_out_ptr`). `hcu_la_super_decode_run` also supports `HCU_LA_VARIANT_KDA` (`0 B` caller workspace, `0` atomics, HIP-Graph safe: strided split + causal `conv1d` update + paged KDA decode + per-head `RMSNormGated`).

## 2. Kernel Decomposition (`csrc/ops/kda/`)

- **Host Bridge (`csrc/ops/kda/kda_dispatch.{h,cpp}`, `csrc/ops/kda/gfx936-gfx938/kda_common_gfx938.h`)**:
  - Wired into `csrc/api/hcu_la_dispatch.cpp` for all `hcu_la_{fwd,bwd,recurrent,super_decode}_*` entrypoints; reuses `csrc/ops/gdn/gfx936-gfx938/primitives_gfx938.h` (`0` external deps).
- **Forward (`kda_fwd_gfx938.{h,cpp}`)**:
  - **Path A (2-Stage Chunk-Parallel, `AUTO_CP && I3 && bh <= 96 && per_seq_chunks >= 8` dense non-paged)**: `kda_fwd_stage1_prep_kernel` (`grid=(Hv, total_chunks)`, `49-53 VGPR`, `3 blk/24w`, vectorized 16B DPP `g_cumsum` + overlapped Q/K L2Norm + parallel `Aqk`/`Akk`/cold-rescue + compact `34,816 B/(chunk,hv)` record pre-permuted via `4g+i <-> g+4i` on `gfx936`) -> `kda_fwd_stage2_recur_kernel<1|2|4>` (zero `s_barrier`, zero `ds_swizzle`/`ds_bpermute`, `v_add_co=0` scalar `SADDR+VOFFSET` streaming recurrence; `workspace==nullptr` falls back safely to 0-WS Path B).
  - **Path B (0-WS Fused `kda_fwd_chunk32_kernel<kWaves, kFastSimple>`)**: `BV=128` 8-wave (`512` thr) & `BV=64` 4-wave (`256` thr) Split-V=2 (`LDS = 21,408 B`, vectorized 16B DPP `step0`, `0 B` workspace on dense `flags==0`, `!AUTO_CP`, `FACTORS_ONLY`/`FULL_WITH_H`, and all SGLang `EXTEND`), plus `kda_fwd_varlen_chunk_offsets_kernel` (`0 B` LDS).
  - **2-Term BF16-Split Schur Precision Contract**: Full `hi + lo` 3-MMAC off-diagonal Schur inversion is retained unconditionally on both `gfx938` and `gfx936` (formal Z3 `QF_FP` analysis proves that no strict lower-triangular element threshold $\tau \ge 1/64$ can exclude scale-invariant 2-hop cancellation under 1-MMAC BF16 truncation).
- **Backward (`kda_bwd_gfx938.{h,cpp}`)**:
  - 4-stage BFP9 `C32Tape` (`57,344 B` per `(chunk, hv)`, `0 B` cross-layer saved buffers in `I3`): `kda_bwd_prep_wu_kernel` (`512` thr, `3 blk/24w`, inlined raw-gate `g_cumsum` & Q/K `l2norm_fwd` eliminating separate pre-pass HBM round-trips) -> `kda_bwd_replay_state_kernel<16|32|64|128>` (BFP9 `v_perm_b32` pack + Split-V low-`B*Hv` scaling) -> `kda_bwd_rev_state_kernel<16|32|64|128, HasSaved>` (`dY`/`dZ`/`dV`/`dH`, `W->dZ` & `U->Y` panel-disjoint overwrite) -> `kda_bwd_epilogue_kernel` (`512` thr, `p3a[2]` double-buffer, 0-atomic GQA reduction, single-scan `dG`, with inlined `l2norm_vjp` and `beta_vjp`), plus `fullh_y` and `chunk_offsets`.
- **Inference & SuperDecode (`kda_infer_gfx938.{h,cpp}`, `kda_super_decode_gfx938.{h,cpp}`)**:
  - 58 zero-LDS register-resident Decode/Verify kernels (flagship pure-FP32 half-wave `1024 B` burst V-first & wide-row `256 B/row` K-first plus full BF16/mixed/EAGLE/sentinel coverage, `0 B` WS/LDS) + 4 single-launch 4-in-1 `kda_super_decode_*_kernel` kernels (`<= 3,376 B` LDS, `0 B` WS, `0` atomics, HIP-Graph safe).

## 3. ISA, Register, LDS & Workspace Envelope (`gfx936` vs `gfx938`)

- **Dual-Toolchain, Dual-Arch Static Gate (`check_asm_gates_gfx938.py --require-kernels kda-all`)**:
  - Verified across both ROCm 7.2.1 (Clang 22, CoV6) and ROCm 6.3.3 (Clang 18, CoV5) on both `gfx938` and `gfx936`.
  - All 293 library kernels (including all 83 KDA kernels: `9` FWD + `12` BWD + `58` Infer + `4` SuperDecode) pass with `0` VGPR/SGPR spills, `0` scratch, `0` `v_writelane_b32`, `0` `flat_*`, `0` atomics, `0` `[ISA-RFL-SEXT]`, `0` `[ISA-MMAC-DIVERGENT]`, `0` unsupported ISA, and `0` `WARN-ICACHE` (`<= 32,768 B` SQ instruction-cache ceiling).
  - Strict `gfx936` portability: `v_cvt_bf16_f32* = 0`, `v_cvt_pk_bf16_f32* = 0`, `v_mmac* lit/lts = 0` on `gfx936` (branchless IEEE RNE BF16 fallback).

## 4. Synchronization & Workspace Contract

- All device kernels use explicit `prim::wait_lgkmcnt<0, true>()` (`s_waitcnt lgkmcnt(0)` + `s_barrier`) before consuming any shared LDS flag or overwritten overlay tile; all `v_mmac` calls are convergent (`0` `[ISA-MMAC-DIVERGENT]`), with `0` global/flat atomics (`GQA > 1` reduction runs in-register).
- `DECODE` and `TARGET_VERIFY` use `0 B` workspace and `0 B` LDS; dense `flags==0` FWD and all SGLang `EXTEND` calls use `0 B` workspace (in-kernel L2Norm + fused raw gate); `KDA_BWD_I3` retains `0 B` cross-layer saved buffers with an exact `57,344 B/(chunk, hv)` BFP9 `C32Tape`.
- **VRAM Ledger (`gates/audit_vram_ledger.py`)**: `PASS` (`0` failures across 1L/48L/60L).

## 5. Verification & Admission Gates

- **Host & Static Gates**: `HCU_LA_HOST_ONLY=ON` (`ctest`), `gates/check_asm_gates_gfx938.py --arch gfx{938,936} --require-kernels kda-all`, and `gates/audit_vram_ledger.py`.
- **Numerical Parity (`gfx938` & `gfx936`)**:
  - C++ `./test_kda_e2e --mode=all --smoke=0`: 32/32 PASS on both `gfx938` and `gfx936` (2-pass bit-exact, `4096 B` guard bands; FWD `O_rms <= 3.9e-3`, BWD `dQ/dK/dV <= 3.6e-3`, `dG/dB <= 4.7e-3`, `dH0 <= 2.4e-3`, DECODE/VERIFY `O_rms <= 1.8e-3`, plus Split-BF16 Schur `c -> 2.0` & extreme unclamped raw-gate stress).
  - PyTorch GPU (`HCU_LA_RUN_GPU_TESTS=1 pytest`): 85/85 PASS across `chunk_kda` autograd (`I3`/`FACTORS_ONLY`/`FULL_WITH_H`), varlen, `L2Norm`, `corrK`, `state_v_first`, SGLang `MambaPool` (`EXTEND`/`DECODE`/`TARGET_VERIFY` chain & EAGLE), HIP Graph capture/mutate/replay, and `0 B` saved-factor VRAM check.
