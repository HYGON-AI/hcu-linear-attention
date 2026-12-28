# Operators (`gfx936` / `gfx938`)

| Operator | Status on `gfx936` / `gfx938` | Design |
| --- | --- | --- |
| `gdn` | Implemented (Prefill, BWD w/ inlined L2Norm VJP, Auto-CP, `DECODE`, `TARGET_VERIFY` chain & EAGLE, 4-in-1 `SuperDecode`, `RMSNormGated`, `C=32, K=128, V=128`) | [design.md](gdn/design.md) |
| `kda` | Implemented (Prefill, Paged `EXTEND`, Auto-CP, BWD w/ inlined pre/post kernels & Split-V, `DECODE`, `TARGET_VERIFY` chain & EAGLE, 4-in-1 `SuperDecode`, `C=32, K=128, V=128`) | [design.md](kda/design.md) |
| `mamba2` | Implemented (Prefill, Paged `EXTEND`, BWD w/ `d_skip` & `z_gate`, `DECODE`, `TARGET_VERIFY` chain & EAGLE, `C=32, K,V in {64,128}`) | [design.md](mamba2/design.md) |
| `gdp` | Implemented (Multi-Householder `n_h in 2..4` Prefill, Paged `EXTEND`, BWD, `DECODE`, `TARGET_VERIFY` chain & EAGLE, `C=32, K=128, V=128`) | [design.md](gdp/design.md) |
| `gdn2` | Implemented (Channel-wise `beta`/`w`/`g` + `SAFE_GATE` Prefill, Paged `EXTEND`, cancellation-free BWD, `DECODE`, `TARGET_VERIFY` chain & EAGLE, `C=32, K=128, V=128`) | [design.md](gdn2/design.md) |
