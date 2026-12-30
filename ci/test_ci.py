# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from contextlib import redirect_stdout
import hashlib
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import accept
import perf


class TestCI(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "requires Linux flock and GNU timeout")
    def test_timeout_releases_lock_and_cleans_scratch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ci").symlink_to(Path(__file__).resolve().parent, target_is_directory=True)
            candidate = root / "candidate"
            candidate.mkdir()
            (candidate / "BUILD_INFO.txt").write_text("git_sha=fixture\narch=gfx936\n")
            (candidate / "test_probe").touch()
            files = sorted(candidate.iterdir())
            (candidate / "SHA256SUMS").write_text("".join(
                f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files
            ))
            wheel = root / "wheel"
            wheel.mkdir()
            (wheel / "BUILD_INFO.txt").write_text("git_sha=fixture\narches=gfx938,gfx936\n")
            (wheel / "SHA256SUMS").write_text(
                f"{hashlib.sha256((wheel / 'BUILD_INFO.txt').read_bytes()).hexdigest()}  BUILD_INFO.txt\n"
            )
            # Simulate a timeout at the first probe while checking util-linux dmesg --since format.
            dmesg_stub = root / "dmesg"
            dmesg_stub.write_text(
                "#!/bin/sh\n"
                "case \"$*\" in *.*) echo \"fractional seconds rejected\" >&2; exit 1;; esac\n"
                "exit 0\n"
            )
            dmesg_stub.chmod(0o755)
            timeout_stub = root / "timeout"
            timeout_stub.write_text("#!/bin/sh\nexit 124\n")
            timeout_stub.chmod(0o755)
            env = dict(os.environ, HCU_LOCK_DIR=tmp, TMPDIR=tmp, GITHUB_SHA="fixture",
                       PATH=tmp + os.pathsep + os.environ["PATH"])
            result = subprocess.run(["bash", "ci/silicon.sh", "gfx936", "verify"],
                                    env=env, cwd=root, timeout=10)
            self.assertEqual(result.returncode, 124)
            self.assertTrue((root / "reports/health.txt").is_file())
            self.assertFalse((root / "reports/verified.sha256").exists())
            self.assertFalse(list(root.glob("tmp.*")))
            subprocess.run(["flock", "-n", str(root / "silicon-gfx936.lock"), "true"], check=True)

    def test_driver_events(self):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(accept.health("UMC_RAS corrected ECC"), 0)
            self.assertIn("::warning::", output.getvalue())
            for event in ("XID:81", "UTCL2 page fault", "vm_fault", "GPU hang", "GPU hung"):
                self.assertEqual(accept.health(f"UMC_RAS\n{event}"), 1)

    def test_only_explicit_arch_skip(self):
        report = ET.fromstring(
            '<testsuite><testcase name="test_gpu_gdn_bv64_matches_bv128[0]">'
            '<skipped message="gfx936 GDN tile layouts"/></testcase></testsuite>'
        )
        accept.check_skips(report, "gfx938")
        with self.assertRaises(RuntimeError):
            accept.check_skips(report, "gfx936")
        report.find("testcase/skipped").set("message", "No GPU")
        with self.assertRaises(RuntimeError):
            accept.check_skips(report, "gfx938")

    def test_thresholds(self):
        for value, expected in [(103, "ok"), (104, "warning"), (105, "warning"), (106, "error")]:
            samples = [{"case": x} for x in (99, value - 1, 101, value + 1)]
            self.assertEqual(perf.compare(samples)["case"]["level"], expected)
        for value, expected in [(110, "ok"), (115, "ok"), (116, "warning"), (130, "warning")]:
            samples = [{"case/cold": x} for x in (100, value, 100, value)]
            self.assertEqual(perf.compare(samples)["case/cold"]["level"], expected)
        for value in (0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                perf.compare([{"case": value}] * 4)
        with self.assertRaises(ValueError):
            perf.compare([{"case": 1}] * 3 + [{}])

    @patch.dict("os.environ", BASE_SHA="base", GITHUB_SHA="main-sha", CANDIDATE_SHA="pr-head-sha")
    @patch("perf.save")
    @patch("perf.sample", return_value={"case": 1})
    def test_interleaved_order(self, sample, save):
        self.assertEqual(perf.main("compare", "gfx936"), 0)
        self.assertEqual([c.args[1] for c in sample.call_args_list],
                         ["base-r1", "candidate-r1", "base-r2", "candidate-r2"])
        self.assertEqual(save.call_args.args[0], "comparison.json")
        self.assertEqual(save.call_args.args[1]["candidate"], "pr-head-sha")
