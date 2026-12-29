# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Validate the selected device, installed wheel and driver log delta."""

import hashlib
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAULT = re.compile(r"XID\s*[:=]?\s*81\b|page[ _-]*fault|VM_FAULT|GPU[ _-]+(?:hang|hung)", re.I)


def health(log):
    faults = len(FAULT.findall(log))
    if "UMC_RAS" in log.upper():
        print("::warning::Infrastructure event (UMC_RAS). Notify operations and retry on a healthy card.")
    print(f"Driver faults: {faults}")
    return int(faults > 0)


def probe(arch):
    import torch

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one HIP device")
    actual = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if actual != arch:
        raise RuntimeError(f"Expected {arch}, detected {actual}")


def check_skips(report, arch):
    for test in report.iter("testcase"):
        skip = test.find("skipped")
        if skip is None:
            continue
        if (arch == "gfx938" and test.get("name", "").startswith("test_gpu_gdn_bv64_matches_bv128[")
                and skip.get("message") == "gfx936 GDN tile layouts"):
            continue
        raise RuntimeError(f"Unexpected skip on {arch}: {test.get('name')} {skip.get('message')}")


def wheel(arch):
    # Preload before pytest collection, since the source tests add python/ to sys.path.
    import hcu_linear_attn as la
    import pytest

    package = Path(la.__file__).resolve().parent
    lib = la.get_library_path().resolve()
    info = (ROOT / "wheel/BUILD_INFO.txt").read_text()
    fields = dict(line.split("=", 1) for line in info.splitlines())
    expected_lib = package / "lib" / arch / "libhcu_linear_attn.so"
    expected_sha = fields[f"lib_sha256_{arch}"]
    if not package.is_relative_to(Path(sys.prefix)) or "site-packages" not in package.parts:
        raise RuntimeError(f"Unexpected package location {package}")
    if lib != expected_lib or hashlib.sha256(lib.read_bytes()).hexdigest() != expected_sha:
        raise RuntimeError(f"Wheel library {lib} differs from the gated {arch} binary")
    if (package / "include/hcu_la_c_api.h").read_bytes() != (ROOT / "include/hcu_la_c_api.h").read_bytes():
        raise RuntimeError("Bundled header differs from the public API")
    if la.get_build_info() != info or la.__version__ != fields["version"]:
        raise RuntimeError("Incorrect wheel version or build information")
    la.assert_abi_layout()
    la.load_library(lib)
    print("WHEEL_PACKAGING_OK", la.__version__, lib)
    report = ROOT / "reports" / f"pytest_{arch}.xml"
    result = pytest.main(["-v", str(ROOT / "tests/python"), f"--junitxml={report}"])
    if result:
        raise SystemExit(result)
    check_skips(ET.parse(report), arch)


if __name__ == "__main__":
    if sys.argv[1] == "health":
        sys.exit(health(sys.stdin.read()))
    elif sys.argv[1] == "probe":
        probe(sys.argv[2])
    else:
        wheel(sys.argv[2])
