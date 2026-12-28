# GDN-2 — Channel-Wise Erase/Write Gated DeltaNet (`gfx936` / `gfx938`, Chunk-32)

## 1. Mathematical Contract

Given dense or packed-varlen sequences $Q, K \in \mathbb{BF16}^{T \times H_q \times 128}$, $V, dO \in \mathbb{BF16}^{T \times H_v \times 128}$ (`Hv % Hq == 0`), channel-wise natural-log decay $g \in \mathbb{R}^{T \times H_v \times 128}$, channel-wise erase rate $\beta \in \mathbb{R}^{T \times H_v \times 128}$ (optional `FUSE_BETA_SIGMOID` and `ALLOW_NEG_EIGVAL` $\times 2$, optional `SAFE_GATE` `kkt_frob` scaling), channel-wise write gain $w \in \mathbb{R}^{T \times H_v \times 128}$ (`write_w_ptr`), optional Q/K L2-norm, and dense/paged state $H_0 \in \mathbb{R}/\mathbb{BF16}^{S \times H_v \times 128 \times 128}$:

$$H_t = \operatorname{diag}(e^{g_t}) H_{t-1} + k_t \bigl(w_t \odot v_t - ((\beta_t \odot k_t)^T \operatorname{diag}(e^{g_t}) H_{t-1})\bigr)^T, \qquad o_t = \text{scale} \cdot q_t^T H_t.$$

1. **Forward & Paged `EXTEND` (`C=32`)**: Computes chunk-local log2 prefix sums with automatic FP32 cold rescue whenever $|G_t| > 14$ or $|G_0 - G_t| > 14$, solves the unit-lower-triangular WY system $(I + \operatorname{strictLower}((\beta \odot K) K^T \odot 2^{G_i - G_j})) A = I$ in FP32, propagates $H_{\text{next}}$, and emits $O$ plus optional checkpoints (`I3`, `FACTORS_ONLY`, `FULL_WITH_H`).
2. **Backward (`C=32`)**: Uses an exact cancellation-free `dG` formulation — storing pure-FP32 $\langle dH_{\text{after}}, \alpha H_{\text{before}} \rangle$ in the chunk tape and combining prefix $\sum_{m < t} k_m \cdot dk_{\text{dec}, m}$ with suffix intra-chunk terms — eliminating $O(\varepsilon_{\text{BF16}})$ cancellation on steep-decay chunks (`0 B` extra VRAM, `0`-atomic GQA reduction).
3. **Recurrent Inference (`DECODE` $T_q=1$ & `TARGET_VERIFY` $T_q \in [1..16]$)**: Strictly `0 B` workspace and `0 B` LDS across K-first/V-first, FP32/BF16/mixed states, `SAFE_GATE`, linear MTP chains, and EAGLE draft trees (`d_parent_token_idx`, `intermediate_states_out_ptr`).

## 2. Kernel Decomposition (`csrc/ops/gdn2/gfx936-gfx938/`)

- **Host Bridge (`csrc/ops/gdn2/gdn2_dispatch.{h,cpp}`, `gdn2_common_gfx938.h`)**: Wired into `csrc/api/hcu_la_dispatch.cpp` across `hcu_la_{fwd,bwd,recurrent}_*`; shares `primitives_gfx938.h`.
- **Forward (`gdn2_fwd_gfx938.cpp`)**: Single chunk-32 kernel (`20,992 B` LDS/CTA -> `3 CTAs/CU`, `<= 168 VGPR`, `0` spills) with `4g+i <-> g+4i` involution on `gfx936`, `#if defined(__gfx938__)` MLS/RNE fast paths, and `14.0F` log2 cold-rescue guard.
- **Backward (`gdn2_bwd_gfx938.cpp`)**: 4 kernels (`gdn2_bwd_fwd_replay`, `gdn2_bwd_rev_dh`, `gdn2_bwd_chunk_dqkg`, `gdn2_bwd_gqa_reduce_dq_dk`, max `21,008 B` LDS/CTA -> `3 CTAs/CU`, `<= 176 VGPR`, `0` spills, disjoint `g_f32` cold scratch, and cancellation-free prefix+suffix `dG`).
- **Inference (`gdn2_infer_gfx938.cpp`)**: Register-resident `0 B`-LDS / `0 B`-WS kernel (`<= 124 VGPR`) covering `DECODE` & `TARGET_VERIFY`.

## 3. ISA, Register, LDS & Verification Envelope

- **4-Way Static Gate (`{Clang 18 CoV5, Clang 22 CoV6} x {gfx938, gfx936}`)**: All 6 GDN-2 kernels pass `gates/check_asm_gates_gfx938.py` with `0` spills, `0` scratch, `0` `flat_*`, `0` atomics, `<= 21,008 B` LDS, `.text <= 32,768 B`, and `0` `gfx938`-only instructions in `gfx936` builds.
- **Verification**: Validated by `gates/audit_vram_ledger.py` (`0 B` cross-layer saved in `I3`, `0 B` WS/LDS in Infer) and dual-silicon (`gfx938` & `gfx936`) PyTorch FP64 Autograd (including steep-decay `is_cold` rescue, `SAFE_GATE`, `L2Norm`, varlen, `GQA`) and SGLang `EXTEND`/`DECODE`/`TARGET_VERIFY` + HIP-Graph suites.
