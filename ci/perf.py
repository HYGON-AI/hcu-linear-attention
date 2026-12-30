# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Run each benchmark in a fresh process, preserving the raw timing receipts."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

REPORTS = Path("reports")
ROOFLINE = "tests/gdn/bench_gfx938_roofline.py"


def candidate_sha():
    return os.environ.get("CANDIDATE_SHA") or os.environ["GITHUB_SHA"]


def save(name, data):
    (REPORTS / name).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def roofline(side, prefix, arch, backend, suites, options):
    lib = Path(side, "libhcu_linear_attn.so")
    name = f"{prefix}-{backend}.json"
    path = REPORTS / name
    cmd = [sys.executable, ROOFLINE, "--lib-path", str(lib), "--backend", backend,
           "--suites", suites, "--mode", "both", "--receipt-out", str(path), *options]
    # Do not archive host names or local paths, including on benchmark failures.
    env = dict(os.environ, HCU_LA_BENCH_PYTHON=str(Path(side, "python").resolve()))
    result = subprocess.run(cmd, env=env)
    if not path.is_file():
        result.check_returncode()
        raise RuntimeError(f"Missing Roofline receipt {name}")
    receipt = json.loads(path.read_text())
    receipt["environment_id"] = arch
    receipt["library_path"] = lib.name
    receipt["git_sha"] = os.environ["BASE_SHA"] if side == "base" else candidate_sha()
    save(name, receipt)
    result.check_returncode()
    if receipt["binary_sha256"] != hashlib.sha256(lib.read_bytes()).hexdigest():
        raise RuntimeError(f"{prefix}: benchmark loaded a different library")
    rows = receipt["results"]
    if not receipt["flush_l2"] or not rows or any(row["status"] != "OK" for row in rows):
        raise RuntimeError(f"Incomplete Roofline receipt {name}")
    return rows


def kda(side, mode, cold=False):
    cmd = [f"./{side}/test_kda_e2e", "--bench=1", "--skip-oracle=1", f"--mode={mode}"]
    if cold:
        cmd.append("--cold=1")
    log = subprocess.check_output(cmd, text=True)
    print(log)
    rows = re.findall(r"^\[BENCH\]\s+(\S+)\s+med=\s*([\d.]+) us", log, re.M)
    if not rows:
        raise RuntimeError(f"No KDA {mode} timings")
    return {name: float(us) for name, us in rows}


def sample(side, prefix, arch):
    timings = {}
    for backend, suite in (("hip_ctypes", "decode"), ("torch", "super_decode")):
        rows = roofline(side, prefix, arch, backend, suite, ["--decode-batches", "1,8,32"])
        if sorted(row["batch"] for row in rows) != [1, 8, 32]:
            raise RuntimeError(f"Incomplete {suite} samples")
        for row in rows:
            key = f"{suite}/B{row['batch']}"
            timings[key + "/cold"] = row["cold_ms"] * 1000
            timings[key + "/steady"] = row["steady_median_ms"] * 1000
    for mode in ("decode", "verify"):
        for phase in ("cold", "steady"):
            rows = kda(side, mode, cold=phase == "cold")
            timings.update({f"{name}/{phase}": us for name, us in rows.items()})
    save(prefix + "-us.json", timings)
    return timings


def compare(samples):
    keys = samples[0].keys()
    if len(samples) != 4 or not keys or any(s.keys() != keys for s in samples):
        raise ValueError("A/B samples must include identical cases in both rounds")
    results = {}
    for key in sorted(keys):
        values = [s[key] for s in samples]
        if any(not math.isfinite(t) or t <= 0 for t in values):
            raise ValueError(f"Invalid timing for {key}")
        base = statistics.mean(values[::2])
        cand = statistics.mean(values[1::2])
        ratio = cand / base
        if key.endswith("/cold"):
            level = "warning" if ratio > 1.15 else "ok"
        else:
            level = "error" if ratio > 1.05 else "warning" if ratio > 1.03 else "ok"
        results[key] = dict(base_us=base, candidate_us=cand, ratio=ratio, level=level)
    return results


def main(mode, arch):
    if mode == "nightly":
        roofline("candidate", arch, arch, "torch", "all,autograd",
                 ["--prod-matrix", "--packed_varlen-suite", "--state-dtype", "both"])
        save("kda.json", dict(arch=arch, git_sha=candidate_sha(), median_us=kda("candidate", "all")))
        return 0
    samples = [sample(side, f"{side}-r{n}", arch)
               for n in (1, 2) for side in ("base", "candidate")]
    results = compare(samples)
    save("comparison.json", dict(arch=arch, base=os.environ["BASE_SHA"],
                                 candidate=candidate_sha(), results=results))
    for key, row in results.items():
        level = row["level"]
        if level != "ok":
            print(f"::{level}::{arch} {key} latency increased {row['ratio'] - 1:.2%}")
    return int(any(row["level"] == "error" for row in results.values()))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
