# Mamba-2 — State Space Duality (`gfx936` / `gfx938`, Chunk-32)

## 1. Mathematical Contract

Given dense or packed-varlen sequences $Q, K \in \mathbb{BF16}^{T \times H_q \times K}$, $V, dO \in \mathbb{BF16}^{T \times H_v \times V}$ with $K, V \in \{64, 128\}$ and arbitrary `Hv % Hq == 0`, per-token log-decay $g \in \mathbb{R}^{T \times H_v}$ (`decay_g_ptr`), step size $\beta \in \mathbb{R}^{T \times H_v}$ (`dt`), optional residual skip weight $D \in \mathbb{R}^{H_v}$ or $\mathbb{R}^{H_v \times V}$ (`d_skip_ptr`, controlled by `d_skip_per_channel`), optional SiLU output gate $Z \in \mathbb{BF16}^{T \times H_v \times V}$ (`z_gate_ptr`), and optional dense/paged state $H_0 \in \mathbb{R}/\mathbb{BF16}^{S \times H_v \times K \times V}$ (`state_v_first` $\in \{0, 1\}$):

$$H_t = e^{g_t} H_{t-1} + k_t (\beta_t v_t)^T, \qquad y_t = \text{scale} \cdot q_t^T H_t + D \odot v_t, \qquad o_t = y_t \odot \operatorname{SiLU}(z_t).$$

1. **Forward & Paged `EXTEND` (`C=32`)**: Computes chunk-local log2 prefix sums, intra-chunk causal $S_{qk} = \text{scale} \cdot (Q K^T) \odot 2^{G_i - G_j}$, exact FP32 state propagation $H_{\text{next}} = 2^{G_{\text{last}}} H + (K \odot 2^{G_{\text{last}}-G})^T (\beta V)$, and optional fused $D \cdot v_t$ skip + $\operatorname{SiLU}(z_t)$ gating (`0 B` workspace on dense non-varlen FWD & paged `EXTEND`).
2. **Backward (`C=32`)**: Computes exact reverse-mode gradients $(dQ, dK, dV, dg, d\beta$, optional $dH_0, dZ, dD)$ across all 3 checkpoint modes (`I3`, `FACTORS_ONLY`, `FULL_WITH_H`), dense and packed-varlen sequences, with `0`-atomic GQA accumulation (`dQ`/`dK` reduced via a dedicated non-atomic reduction pass).
3. **Recurrent Inference (`DECODE` $T_q=1$ & `TARGET_VERIFY` $T_q \in [1..16]$)**: Strictly `0 B` workspace and `0 B` LDS across all 4 $(K, V) \in \{64, 128\}^2$ shapes, K-first/V-first, FP32/BF16/mixed states, linear MTP chains, and EAGLE draft trees (`d_parent_token_idx`, `intermediate_states_out_ptr`).

## 2. Kernel Decomposition (`csrc/ops/mamba2/gfx936-gfx938/`)

- **Host Bridge (`csrc/ops/mamba2/mamba2_dispatch.{h,cpp}`, `mamba2_common_gfx938.h`)**: Wired into `csrc/api/hcu_la_dispatch.cpp` across all `hcu_la_{fwd,bwd,recurrent}_*` entrypoints; reuses `csrc/ops/gdn/gfx936-gfx938/primitives_gfx938.h`.
- **Forward (`mamba2_fwd_gfx938.cpp`)**: 4 template specializations for $(K, V) \in \{64, 128\}^2$ (`<= 19,960 B` LDS/CTA -> `3 CTAs/CU`, `<= 110 VGPR`, `0` spills), using `4g+i <-> g+4i` involution on `gfx936` and `#if defined(__gfx938__)` MLS/RNE fast paths.
- **Backward (`mamba2_bwd_gfx938.cpp`)**: 12 kernels across $(K, V) \in \{64, 128\}^2$ (`mamba2_bwd_rev_dh` `<= 21,456 B` LDS/CTA + `mamba2_bwd_chunk_dqk` `0`-atomic GQA reduction + varlen-aware `mamba2_bwd_dd_skip_kernel`), with `qk_scale_bytes = align_up(max(chunks * Hq * 5120, chunks * Hv * 8))` supporting arbitrary `GQA`.
- **Inference (`mamba2_infer_gfx938.cpp`)**: 4 register-resident `0 B`-LDS / `0 B`-WS kernels covering all $(K, V) \in \{64, 128\}^2$ shapes for both `DECODE` and `TARGET_VERIFY`.

## 3. ISA, Register, LDS & Verification Envelope

- **4-Way Static Gate (`{Clang 18 CoV5, Clang 22 CoV6} x {gfx938, gfx936}`)**: All 20 Mamba-2 kernels pass `gates/check_asm_gates_gfx938.py` with `0` spills, `0` scratch, `0` `flat_*`, `0` atomics, `<= 21,456 B` LDS, `.text <= 32,768 B`, and `0` `gfx938`-only instructions in `gfx936` builds.
- **Verification**: Validated by `gates/audit_vram_ledger.py` (`0 B` cross-layer saved in `I3`, `0 B` WS/LDS in Infer) and dual-silicon (`gfx938` & `gfx936`) PyTorch FP64 Autograd, varlen `d_skip`/`z_gate`, high-`GQA`, and SGLang `EXTEND`/`DECODE`/`TARGET_VERIFY` + HIP-Graph suites.
