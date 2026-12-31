#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fast pure-host contract tests (< 2s) for HCU Linear Attention (gfx936/gfx938 C32)."""

import importlib.util
from pathlib import Path
import re
import struct
import sys
import unittest
import zlib

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GDN_TESTS_DIR = REPO_ROOT / "tests" / "gdn"
sys.path.insert(0, str(REPO_ROOT / "gates"))
sys.path.insert(0, str(GDN_TESTS_DIR / "common"))
sys.path.insert(0, str(GDN_TESTS_DIR / "bwd"))
sys.path.insert(0, str(GDN_TESTS_DIR / "fwd"))

import bwd_useful_ledger  # noqa: E402
import check_asm_gates_gfx938  # noqa: E402
import fwd_useful_ledger  # noqa: E402
import sol16_domain  # noqa: E402

FP64_ORACLE_SPEC = importlib.util.find_spec("fp64_oracle")
FP64_ORACLE_SKIP_REASON = ""
fp64_oracle = None
if FP64_ORACLE_SPEC is not None:
    try:
        import fp64_oracle as _fp64_oracle  # noqa: E402

        fp64_oracle = _fp64_oracle
    except ModuleNotFoundError as exc:
        if exc.name == "numpy" or (exc.name or "").startswith("numpy."):
            FP64_ORACLE_SKIP_REASON = "numpy not installed on host"
        else:
            raise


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
        self.assertIsNotNone(
            FP64_ORACLE_SPEC,
            f"fp64_oracle module not found under {GDN_TESTS_DIR / 'common'}",
        )
        assert FP64_ORACLE_SPEC is not None
        self.assertIsNotNone(FP64_ORACLE_SPEC.origin)
        origin = Path(str(FP64_ORACLE_SPEC.origin))
        self.assertTrue(origin.is_file(), f"missing fp64_oracle file at {origin}")
        compile(origin.read_text(encoding="utf-8"), str(origin), "exec")
        if fp64_oracle is None:
            self.skipTest(FP64_ORACLE_SKIP_REASON or "optional dependency missing on host")
        self.assertTrue(hasattr(fp64_oracle, "__file__"))

    def test_parametrize_shim_skips_cleanly_without_pytest(self) -> None:
        saved_pytest = sys.modules.get("pytest", ...)
        sys.modules["pytest"] = None  # type: ignore[assignment]
        try:
            for mod_name in (
                "test_hip_graph_and_sglang",
                "test_autograd_oracle",
                "test_abi_and_fake",
            ):
                src_path = REPO_ROOT / "tests" / "python" / f"{mod_name}.py"
                spec = importlib.util.spec_from_file_location(f"_shim_{mod_name}", src_path)
                self.assertIsNotNone(spec)
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)

                @mod.pytest.mark.parametrize("a,b", [(1, 2)])
                def _sample(a: int, b: int) -> int:
                    return a + b

                self.assertTrue(getattr(_sample, "__unittest_skip__", False))
                with self.assertRaises(unittest.SkipTest):
                    _sample()  # type: ignore[call-arg]
        finally:
            if saved_pytest is ...:
                sys.modules.pop("pytest", None)
            else:
                sys.modules["pytest"] = saved_pytest  # type: ignore[assignment]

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

    def test_no_tied_operands_on_waitcnt_inline_asm(self) -> None:
        asm_re = re.compile(r"asm\s+volatile\s*\((.*?)\)\s*;", re.S)
        tied_re = re.compile(r'"\s*\+[vs]"')
        offenders: list[str] = []
        for p in sorted((REPO_ROOT / "csrc").rglob("*")):
            if p.suffix not in {".h", ".hpp", ".cuh", ".cpp", ".cu"}:
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            for m in asm_re.finditer(txt):
                blk = m.group(1)
                if "s_waitcnt" in blk and tied_re.search(blk):
                    lineno = txt.count("\n", 0, m.start()) + 1
                    offenders.append(f"{p.relative_to(REPO_ROOT)}:{lineno}")
        self.assertEqual(
            offenders,
            [],
            "Standalone s_waitcnt inline asm must not carry tied \"+v\"/\"+s\" operands "
            "(LLVM RA can emit v_mov before s_waitcnt); emit s_waitcnt with zero operands, "
            "__builtin_amdgcn_sched_barrier(0), then an empty asm(\"\" : \"+v\"(...)). "
            f"Offenders: {offenders}",
        )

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
            for rel in (
                f"csrc/ops/{op}/{op}_dispatch.h",
                f"csrc/ops/{op}/{op}_dispatch.cpp",
                f"csrc/ops/{op}/sources.cmake",
                f"csrc/ops/{op}/gfx936-gfx938/{op}_common_gfx938.h",
                f"csrc/ops/{op}/gfx936-gfx938/{op}_fwd_gfx938.cpp",
                f"csrc/ops/{op}/gfx936-gfx938/{op}_bwd_gfx938.cpp",
                f"csrc/ops/{op}/gfx936-gfx938/{op}_infer_gfx938.cpp",
            ):
                self.assertTrue((REPO_ROOT / rel).is_file(), f"missing {op} implementation file {rel}")


if __name__ == "__main__":
    unittest.main()
