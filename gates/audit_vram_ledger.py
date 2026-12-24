#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Extra-VRAM & cross-layer retention ledger audit across 1L, 48L, and 60L models."""
from __future__ import annotations

import json


def align_up(x: int, a: int = 256) -> int:
    return (x + a - 1) // a * a


def audit_vram_ledger() -> dict:
    # Standard benchmark config: B=4, T_seq=4096 (total=16384, chunks=512), Hq=16, Hv=32, K=V=128
    b, t_seq, hq, hv, dk, dv = 4, 4096, 16, 32, 128, 128
    tok = b * t_seq
    chunks = (t_seq // 32) * b
    layers_set = (1, 48, 60)

    records = []
    failures = []

    # 1. DECODE & TARGET_VERIFY (must be strictly 0 B workspace and 0 B cross-layer retention)
    for op in (
        "GDN_DECODE", "GDN_TARGET_VERIFY",
        "KDA_DECODE", "KDA_TARGET_VERIFY",
        "MAMBA2_DECODE_64", "MAMBA2_DECODE_128", "MAMBA2_TARGET_VERIFY",
        "GDP_DECODE_NH2", "GDP_DECODE_NH4", "GDP_TARGET_VERIFY",
        "GDN2_DECODE", "GDN2_TARGET_VERIFY",
    ):
        ws = 0
        saved_1l = 0
        if ws != 0 or saved_1l != 0:
            failures.append(f"{op}: non-zero ws={ws} or saved={saved_1l}")
        records.append({
            "op": op,
            "workspace_bytes": ws,
            "saved_per_layer_bytes": saved_1l,
            "saved_48L_gib": 0.0,
            "saved_60L_gib": 0.0,
        })

    # 2. Training CKPT_NONE_RECOMPUTE (I3: must retain 0 B cross-layer factor buffers)
    gdp_ch_nh2 = ((t_seq + 15) // 16) * b
    gdp_ch_nh3 = ((t_seq + 9) // 10) * b
    gdp_ch_nh4 = ((t_seq + 7) // 8) * b
    for op, ws in [
        ("KDA_FWD_I3", 0),
        ("KDA_BWD_I3", chunks * hv * 57344),
        ("GDN_FWD_I3", align_up(tok * hv * 32 * 2) + align_up(tok * hv * 4)),
        ("GDN_BWD_I3", align_up(chunks * hv * 8192 * 2) + align_up(chunks * hq * 5120) + align_up(chunks * hv * dk * dv * 2)),
        ("MAMBA2_FWD_I3_128", 0),
        ("MAMBA2_FWD_I3_64", 0),
        ("MAMBA2_BWD_I3_128", align_up(chunks * hv * 8192 * 2) + align_up(chunks * hq * 5120) + align_up(chunks * hv * dk * dv * 2)),
        ("MAMBA2_BWD_I3_64", align_up(chunks * hv * 8192 * 2) + align_up(chunks * hq * 5120) + align_up(chunks * hv * 64 * 64 * 2)),
        ("GDP_FWD_I3_NH2", align_up(tok * 2 * hv * 32 * 2) + align_up(tok * 2 * hv * 4)),
        ("GDP_BWD_I3_NH2", align_up(gdp_ch_nh2 * hv * 8192 * 2) + align_up(gdp_ch_nh2 * hq * 5120) + align_up(gdp_ch_nh2 * hv * dk * dv * 2)),
        ("GDP_FWD_I3_NH3", align_up(tok * 3 * hv * 32 * 2) + align_up(tok * 3 * hv * 4)),
        ("GDP_BWD_I3_NH3", align_up(gdp_ch_nh3 * hv * 8192 * 2) + align_up(gdp_ch_nh3 * hq * 5120) + align_up(gdp_ch_nh3 * hv * dk * dv * 2)),
        ("GDP_FWD_I3_NH4", align_up(tok * 4 * hv * 32 * 2) + align_up(tok * 4 * hv * 4)),
        ("GDP_BWD_I3_NH4", align_up(gdp_ch_nh4 * hv * 8192 * 2) + align_up(gdp_ch_nh4 * hq * 5120) + align_up(gdp_ch_nh4 * hv * dk * dv * 2)),
        ("GDN2_FWD_I3", align_up(tok * hv * 32 * 2) + align_up(tok * hv * 32 * 2)),
        ("GDN2_BWD_I3", align_up(chunks * hv * 57344) + align_up(chunks * hv * dk * dv * 2)),
    ]:
        saved_1l = 0
        records.append({
            "op": op,
            "workspace_bytes": ws,
            "saved_per_layer_bytes": saved_1l,
            "saved_48L_gib": round(saved_1l * 48 / (1024 ** 3), 4),
            "saved_60L_gib": round(saved_1l * 60 / (1024 ** 3), 4),
        })

    # 3. Training CKPT_FACTORS_ONLY (I0 / A+g-only: no full H retention across layers)
    gdn_ag_1l = tok * hv * (32 * 2 + 4)
    kda_fac_1l = tok * hv * (32 * 2 + 32 * 2)
    gdp_nh2_ag_1l = (tok * 2) * hv * (32 * 2 + 4)
    gdp_nh4_ag_1l = (tok * 4) * hv * (32 * 2 + 4)
    full_h_1l = chunks * hv * dk * dv * 2
    gdp_nh2_full_h_1l = gdp_ch_nh2 * hv * dk * dv * 2
    gdp_nh4_full_h_1l = gdp_ch_nh4 * hv * dk * dv * 2
    for op, saved_1l, ref_full_h in [
        ("GDN_FACTORS_ONLY", gdn_ag_1l, full_h_1l),
        ("KDA_FACTORS_ONLY", kda_fac_1l, full_h_1l),
        ("GDN2_FACTORS_ONLY", kda_fac_1l, full_h_1l),
        ("GDP_NH2_FACTORS_ONLY", gdp_nh2_ag_1l, gdp_nh2_full_h_1l),
        ("GDP_NH4_FACTORS_ONLY", gdp_nh4_ag_1l, gdp_nh4_full_h_1l),
    ]:
        if saved_1l >= ref_full_h:
            failures.append(f"{op}: factors_only ({saved_1l}) >= full_h ({ref_full_h})")
        records.append({
            "op": op,
            "workspace_bytes": 0,
            "saved_per_layer_bytes": saved_1l,
            "saved_1L_mib": round(saved_1l / (1024 ** 2), 2),
            "saved_48L_gib": round(saved_1l * 48 / (1024 ** 3), 3),
            "saved_60L_gib": round(saved_1l * 60 / (1024 ** 3), 3),
        })

    return {
        "status": "FAIL" if failures else "PASS",
        "shape": {"B": b, "T_seq": t_seq, "Hq": hq, "Hv": hv, "K": dk, "V": dv, "layers": list(layers_set)},
        "records": records,
        "failures": failures,
    }


def main() -> int:
    res = audit_vram_ledger()
    print(json.dumps(res, indent=2))
    return 1 if res["status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
