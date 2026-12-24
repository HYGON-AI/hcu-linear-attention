#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fast pure-host contract tests (< 2s) for HCU Linear Attention (gfx936/gfx938 C32)."""

from pathlib import Path
import struct
import sys
import unittest
import zlib

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GDN_COMPAT_DIR = REPO_ROOT / "tests" / "compat" / "gdn"
sys.path.insert(0, str(REPO_ROOT / "gates"))
sys.path.insert(0, str(GDN_COMPAT_DIR / "common"))
sys.path.insert(0, str(GDN_COMPAT_DIR / "bwd"))
sys.path.insert(0, str(GDN_COMPAT_DIR / "fwd"))

import bwd_useful_ledger  # noqa: E402
import check_asm_gates_gfx938  # noqa: E402
import fp64_oracle  # noqa: E402
import fwd_useful_ledger  # noqa: E402
import sol16_domain  # noqa: E402


def _make_fake_device_elf(sym_name: str, code_bytes: int) -> bytes:
    strtab = b"\x00" + sym_name.encode("utf-8") + b"\x00"
    sym0 = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
    sym1 = struct.pack("<IBBHQQ", 1, 2, 0, 1, 0x1000, code_bytes)
    symtab = sym0 + sym1
    ehdr_sz = 64
    sh_off = ehdr_sz
    sh_cnt = 3
    str_off = sh_off + sh_cnt * 64
    sym_off = str_off + len(strtab)
    sh0 = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    sh_str = struct.pack("<IIQQQQIIQQ", 0, 3, 0, 0, str_off, len(strtab), 0, 0, 1, 0)
    sh_sym = struct.pack("<IIQQQQIIQQ", 0, 2, 0, 0, sym_off, len(symtab), 1, 1, 8, 24)
    ident = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        ident, 3, 224, 1, 0, 0, sh_off, 0, 64, 0, 0, 64, sh_cnt, 1,
    )
    return ehdr + sh0 + sh_str + sh_sym + strtab + symtab


class HcuGfx938HostContractsTest(unittest.TestCase):
    def test_sol16_domain_cases(self) -> None:
        cases = sol16_domain.cases()
        self.assertEqual(len(cases), 16)
        sol16_domain.validate_fixture_domain([384], 1, 4, "small")
        sol16_domain.validate_fixture_domain([512, 512], 4, 16, "sol16")
        with self.assertRaises(ValueError):
            sol16_domain.validate_fixture_domain([2048], 1, 4, "small")

    def test_bwd_and_fwd_useful_ledgers_positive(self) -> None:
        bwd = bwd_useful_ledger.raw_full6_ledger([384], 1, 4)
        self.assertGreater(bwd["canonical_useful_flops"], 0)
        fwd = fwd_useful_ledger.raw_full5_ledger([384], 1, 4)
        self.assertGreater(fwd["canonical_useful_flops"], 0)

    def test_fp64_oracle_module_loads(self) -> None:
        self.assertTrue(hasattr(fp64_oracle, "__file__"))

    def test_elf_device_symbol_size_extractor(self) -> None:
        elf = _make_fake_device_elf("fwd_chunk_fused_ho_bv128_gfx938_kernel", 23120)
        parsed: dict[str, int] = {}
        check_asm_gates_gfx938._extract_device_elf_func_sizes_from_blob(elf, parsed)
        self.assertEqual(parsed.get("fwd_chunk_fused_ho_bv128_gfx938_kernel"), 23120)
        self.assertLess(
            parsed["fwd_chunk_fused_ho_bv128_gfx938_kernel"],
            check_asm_gates_gfx938.ICACHE_LIMIT_BYTES,
        )

        comp = zlib.compress(_make_fake_device_elf("ccob_test_kernel.kd", 33000))
        ccob = struct.pack("<4sHHIIQ", b"CCOB", 2, 0, 24 + len(comp), len(elf), 0) + comp
        parsed_ccob: dict[str, int] = {}
        check_asm_gates_gfx938._extract_device_elf_func_sizes_from_blob(ccob, parsed_ccob)
        self.assertEqual(parsed_ccob.get("ccob_test_kernel"), 33000)
        self.assertGreaterEqual(parsed_ccob["ccob_test_kernel"], check_asm_gates_gfx938.ICACHE_LIMIT_BYTES)

    def test_no_32bit_0xaaab_div3_overflow_in_sources(self) -> None:
        for sub in ("include", "csrc"):
            for p in sorted((REPO_ROOT / sub).rglob("*")):
                if p.suffix not in {".h", ".hpp", ".cuh", ".cpp", ".cu"}:
                    continue
                txt = p.read_text(encoding="utf-8", errors="replace")
                self.assertNotIn("0xAAABu", txt, f"32-bit 0xAAABu overflow hazard in {p}")
                self.assertNotIn("0xaaabu", txt.lower(), f"32-bit 0xaaabu overflow hazard in {p}")

    def test_gfx936_gfx938_reserved_ops_layout(self) -> None:
        self.assertTrue(
            (REPO_ROOT / "csrc" / "ops" / "gdn" / "gfx936-gfx938" / "flash_gfx938_api.cpp").is_file(),
            "missing csrc/ops/gdn/gfx936-gfx938/ implementation",
        )
        for rel in (
            "csrc/ops/kda/kda_dispatch.h",
            "csrc/ops/kda/kda_dispatch.cpp",
            "csrc/ops/kda/sources.cmake",
            "csrc/ops/kda/gfx936-gfx938/kda_common_gfx938.h",
            "csrc/ops/kda/gfx936-gfx938/kda_fwd_gfx938.cpp",
            "csrc/ops/kda/gfx936-gfx938/kda_bwd_gfx938.cpp",
            "csrc/ops/kda/gfx936-gfx938/kda_infer_gfx938.cpp",
        ):
            self.assertTrue((REPO_ROOT / rel).is_file(), f"missing KDA scaffold file {rel}")
        for op in ("mamba2", "gdp", "gdn2"):
            self.assertTrue(
                (REPO_ROOT / "csrc" / "ops" / op / "gfx936-gfx938" / ".gitkeep").is_file(),
                f"missing reserved placeholder csrc/ops/{op}/gfx936-gfx938/.gitkeep",
            )


if __name__ == "__main__":
    unittest.main()
