# GDP — Gated DeltaProduct (`gfx936` / `gfx938`, Chunk-32)

## 1. Mathematical Contract

Given dense or packed-varlen sequences with $n_h \in \{2, 3, 4\}$ Householder updates per token ($Q \in \mathbb{BF16}^{T \times H_q \times 128}$, $K \in \mathbb{BF16}^{(T \cdot n_h) \times H_q \times 128}$, $V \in \mathbb{BF16}^{(T \cdot n_h) \times H_v \times 128}$, $O, dO \in \mathbb{BF16}^{T \times H_v \times 128}$, per-token log-decay $g \in \mathbb{R}^{T \times H_v}$, per-step update rate $\beta \in \mathbb{R}^{(T \cdot n_h) \times H_v}$, optional Q/K L2-norm, `ALLOW_NEG_EIGVAL`, `FUSE_BETA_SIGMOID`, and dense/paged state $H_0 \in \mathbb{R}/\mathbb{BF16}^{S \times H_v \times 128 \times 128}$):

$$H_t^{(0)} = e^{g_t} H_{t-1}, \qquad H_t^{(r)} = H_t^{(r-1)} + k_{t,r} \bigl(\beta_{t,r} (v_{t,r} - (k_{t,r})^T H_t^{(r-1)})\bigr)^T \;\; (r = 1 \dots n_h), \qquad o_t = \text{scale} \cdot q_t^T H_t^{(n_h)}.$$

1. **Forward & Paged `EXTEND` (`C=32`, $n_h \in \{2, 3, 4\}$)**: Packs each 32-token chunk into sub-chunks of $32$ Householder steps (solving exact per-step WY triangular systems in FP32 with cold rescue when chunk decay exceeds BF16 midpoint bounds), propagates $H$, and emits $O$ plus optional checkpoints (`I3`, `FACTORS_ONLY`, `FULL_WITH_H`).
2. **Backward (`C=32`)**: Computes exact reverse-mode gradients $(dQ, dK, dV, dg, d\beta$, optional $dH_0)$ across all 3 checkpoint modes, dense and packed-varlen sequences, optional Q/K L2Norm VJP, and `0`-atomic GQA reduction.
3. **Recurrent Inference (`DECODE` $T_q=1$ & `TARGET_VERIFY` $T_q \in [1..16]$)**: Strictly `0 B` workspace and `0 B` LDS across K-first/V-first, FP32/BF16/mixed states, $n_h \in \{2, 3, 4\}$, linear MTP chains, and EAGLE draft trees (`d_parent_token_idx`, `intermediate_states_out_ptr`).

## 2. Kernel Decomposition (`csrc/ops/gdp/gfx936-gfx938/`)

- **Host Bridge (`csrc/ops/gdp/gdp_dispatch.{h,cpp}`, `gdp_common_gfx938.h`)**: Wired into `csrc/api/hcu_la_dispatch.cpp` across `hcu_la_{fwd,bwd,recurrent}_*`; shares `primitives_gfx938.h`.
- **Forward (`gdp_fwd_gfx938.cpp`)**: Single unified chunk-32 kernel (`19,968 B` LDS/CTA -> `3 CTAs/CU`, `<= 177 VGPR`, `0` spills) using `4g+i <-> g+4i` involution on `gfx936` and `#if defined(__gfx938__)` MLS/RNE fast paths.
- **Backward (`gdp_bwd_gfx938.cpp`)**: 3 kernels (`gdp_bwd_fwd_replay` + `gdp_bwd_rev_dh` `23,664 B <= 24 KiB` LDS -> `>= 2 CTAs/CU` + `gdp_bwd_chunk_dqk` `0`-atomic GQA reduction with rolled scalar accumulators keeping `.text <= 32,768 B` on both Clang 18 & Clang 22).
- **Inference (`gdp_infer_gfx938.cpp`)**: Register-resident `0 B`-LDS / `0 B`-WS kernel covering $n_h \in \{2, 3, 4\}$ `DECODE` & `TARGET_VERIFY`.

## 3. ISA, Register, LDS & Verification Envelope

- **4-Way Static Gate (`{Clang 18 CoV5, Clang 22 CoV6} x {gfx938, gfx936}`)**: All 5 GDP kernels pass `gates/check_asm_gates_gfx938.py` with `0` spills, `0` scratch, `0` `flat_*`, `0` atomics, `<= 23,664 B` LDS, `.text <= 32,768 B`, and `0` `gfx938`-only instructions in `gfx936` builds.
- **Verification**: Validated by `gates/audit_vram_ledger.py` (`0 B` cross-layer saved in `I3`, `0 B` WS/LDS in Infer) and dual-silicon (`gfx938` & `gfx936`) PyTorch FP64 Autograd ($n_h \in \{2, 3, 4\}$, `L2Norm`, varlen, high-`GQA`) and SGLang `EXTEND`/`DECODE`/`TARGET_VERIFY` + HIP-Graph suites.
