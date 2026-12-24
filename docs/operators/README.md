# Operators (`gfx936` / `gfx938`)

| Operator | Status on `gfx936` / `gfx938` | Design |
| --- | --- | --- |
| `gdn` | Implemented (Prefill, BWD, Auto-CP, Decode, Super Decode, `RMSNormGated`, `C=32, K=128, V=128`) | [design.md](gdn/design.md) |
| `kda` | Implemented (Prefill, Paged `EXTEND`, Auto-CP, BWD, `DECODE`, `TARGET_VERIFY` chain & EAGLE, `C=32, K=128, V=128`) | [design.md](kda/design.md) |

Reserved empty directories for unimplemented variants: `csrc/ops/{mamba2,gdp,gdn2}/gfx936-gfx938/` (return `HCU_LA_STATUS_UNSUPPORTED`).
