#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Static ISA, spill, LDS, occupancy, and ELF .text gate checker for hcu-linear-attention gfx938/gfx936."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import unittest
import zlib

# Verified hardware envelope for gfx936 and gfx938
LDS_PER_CU_BYTES = 65536
LDS_GRANULE_BYTES = 512  # GFX9 SPI allocates LDS in 512 B granules (128 dwords)
HARD_LDS_LIMIT_BYTES = 32768
WARN_LDS_LIMIT_BYTES = 24576
SIMDS_PER_CU = 4
VGPRS_PER_SIMD = 768  # Requires -mllvm -support-768-vgprs=true
MAX_VGPRS_PER_WAVE = 256
VGPR_GRANULARITY = 4
SGPRS_PER_SIMD = 1024
MAX_SGPRS_PER_WAVE = 106
SGPR_GRANULARITY = 8
MAX_WAVES_PER_SIMD = 10
MAX_WAVES_PER_CU = SIMDS_PER_CU * MAX_WAVES_PER_SIMD
ICACHE_LIMIT_BYTES = 32768

# Always-forbidden instructions on gfx938/gfx936 (unsupported ISA or zero-spill violations)
FORBIDDEN_COMMON_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "ISA-UNSUPPORTED-ABARRIER",
        re.compile(r"\bs_abarrier\w*\b"),
        "unsupported s_abarrier* instruction is illegal on gfx938/gfx936",
    ),
    (
        "ISA-UNSUPPORTED-EBARRIER",
        re.compile(r"\bs_ebarrier\w*\b"),
        "unsupported s_ebarrier* instruction is illegal on gfx938/gfx936",
    ),
    (
        "ISA-UNSUPPORTED-WDRA",
        re.compile(r"\bs_set_vgpr_size\b"),
        "unsupported s_set_vgpr_size instruction is illegal on gfx938/gfx936",
    ),
    (
        "ISA-UNSUPPORTED-BPS",
        re.compile(r"\bmatrix_load_\w+.*\bbps\b"),
        "unsupported matrix_load* bps modifier is illegal on gfx938/gfx936",
    ),
    (
        "ISA-MMAC-32X32",
        re.compile(r"\bv?_?mmac_f32_32x32\w*\b"),
        "mmac_f32_32x32* does not exist on gfx938/gfx936 (only 16x16x* MMAC exists)",
    ),
    (
        "ISA-SCRATCH",
        re.compile(r"\bscratch_(?:load|store)\w*\b"),
        "explicit scratch memory spill violates zero-spill / zero-scratch gate",
    ),
    (
        "ISA-SBFE-I32",
        re.compile(r"^\s*s_bfe_i32\b"),
        "forbidden s_bfe_i32 instruction (64-bit sign-extension hazard)",
    ),
]

# Strictly gfx938-only instructions that must NEVER appear in gfx936 assembly
FORBIDDEN_GFX936_ONLY_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "ISA-GFX936-CVT-BF16",
        re.compile(r"\bv_cvt_bf16_f32\w*\b"),
        "v_cvt_bf16_f32 is gfx938-only; must be guarded by #if defined(__gfx938__)",
    ),
    (
        "ISA-GFX936-MLS32",
        re.compile(r"\bmatrix_load_32x32\w*\b"),
        "matrix_load_32x32* is gfx938-only; must be guarded by #if defined(__gfx938__)",
    ),
    (
        "ISA-GFX936-DS-MT16X32",
        re.compile(r"\bds_read_mt16x32\w*\b"),
        "ds_read_mt16x32* is gfx938-only; must be guarded by #if defined(__gfx938__)",
    ),
    (
        "ISA-GFX936-DS-TRANS-FMT",
        re.compile(r"\bds_read_matrix_trans_format\w*\b"),
        "ds_read_matrix_trans_format* is gfx938-only; must be guarded by #if defined(__gfx938__)",
    ),
    (
        "ISA-GFX936-MMAC-FP8",
        re.compile(r"\bv?_?mmac_f32_16x16x32_fp8\w*\b"),
        "FP8 MMAC is gfx938-only; must be guarded by #if defined(__gfx938__)",
    ),
    (
        "ISA-GFX936-MMAC-LIT-LTS",
        re.compile(r"\bv?_?mmac_\w+.*\b(?:lit|lts)\b"),
        "MMAC lit/lts modifier is gfx938-only; must be guarded by #if defined(__gfx938__)",
    ),
    (
        "ISA-GFX936-CVT-PK-BF16",
        re.compile(r"\bv_cvt_pk_bf16_f32\w*\b"),
        "v_cvt_pk_bf16_f32 is gfx938-only; must be guarded by #if defined(__gfx938__)",
    ),
]

ATOMIC_MEM_RE = re.compile(r"\b(?:global|buffer|flat)_atomic\w*\b")

TRANS_OP_RE = re.compile(r"^v_(?:exp|log|rcp|rsq|sqrt|sin|cos)_\S*")
MLOAD32_RE = re.compile(r"^matrix_load_32x32\w*\b")
SNOP_RE = re.compile(r"^s_nop\s+(\d+)\b")
VGPR_RANGE_RE = re.compile(r"\bv\[(\d+):(\d+)\]")
VGPR_SINGLE_RE = re.compile(r"(?<![a-zA-Z0-9_])v(\d+)\b")


def _parse_vgpr_set(tok: str) -> set[int]:
    m_rng = VGPR_RANGE_RE.search(tok)
    if m_rng:
        lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
        if hi >= lo and (hi - lo) <= 32:
            return set(range(lo, hi + 1))
        return set()
    m_one = VGPR_SINGLE_RE.search(tok)
    if m_one:
        return {int(m_one.group(1))}
    return set()

LGKM_OP_RE = re.compile(r"^\s*(?:ds_(?:read|write|swizzle|bpermute|permute|consume|append)|s_load)\S*")
WAIT_RE = re.compile(r"\bs_waitcnt\b(.*)$")
LGKMCNT_RE = re.compile(r"\blgkmcnt\((\d+)\)")
VMCNT_RE = re.compile(r"\bvmcnt\((\d+)\)")
VMEM_LOAD_RE = re.compile(r"^(?:global|buffer|flat)_load_\S*")
VMEM_STORE_RE = re.compile(r"^(?:global|buffer|flat)_store_\S*")
BRANCH_RE = re.compile(r"^\s*(?:s_c?branch\S*|s_setpc\S*|s_swappc\S*|s_barrier|s_endpgm)\b")
TARGET_RE = re.compile(r'\.amdgcn_target\s+"[^"]*--(gfx\d+)(?:[:][^"]*)?"')


def _extract_device_elf_func_sizes_from_blob(buf: bytes, out: dict[str, int]) -> None:
    """Extract STT_FUNC byte sizes from embedded device ELF64 and CCOB offload bundles."""
    ccob_pos = 0
    while True:
        cidx = buf.find(b"CCOB", ccob_pos)
        if cidx < 0:
            break
        ccob_pos = cidx + 4
        if cidx + 20 > len(buf):
            continue
        _, ver, method = struct.unpack_from("<4sHH", buf, cidx)
        hdr_len = 0
        comp_end = len(buf)
        if ver == 1:
            hdr_len = 20
        elif ver == 2 and cidx + 24 <= len(buf):
            total_sz, _, _ = struct.unpack_from("<IIQ", buf, cidx + 8)
            hdr_len = 24
            if total_sz > hdr_len and cidx + total_sz <= len(buf):
                comp_end = cidx + total_sz
        elif ver == 3 and cidx + 32 <= len(buf):
            total_sz, _, _ = struct.unpack_from("<QQQ", buf, cidx + 8)
            hdr_len = 32
            if total_sz > hdr_len and cidx + total_sz <= len(buf):
                comp_end = cidx + total_sz
        if hdr_len == 0 or cidx + hdr_len >= comp_end:
            continue
        payload = buf[cidx + hdr_len : comp_end]
        decomp = None
        if method == 0:
            try:
                decomp = zlib.decompress(payload)
            except zlib.error:
                decomp = None
        elif method == 1:
            try:
                import zstandard  # type: ignore

                decomp = zstandard.ZstdDecompressor().decompress(payload)
            except Exception:
                try:
                    proc = subprocess.run(
                        ["zstd", "-dc"], input=payload, capture_output=True, check=False
                    )
                    if proc.returncode == 0 and proc.stdout:
                        decomp = proc.stdout
                except Exception:
                    decomp = None
        if decomp:
            _extract_device_elf_func_sizes_from_blob(decomp, out)

    pos = 0
    while True:
        idx = buf.find(b"\x7fELF\x02\x01\x01", pos)
        if idx < 0:
            break
        pos = idx + 4
        if idx + 64 > len(buf):
            continue
        (
            _,
            _e_type,
            e_machine,
            _e_version,
            _e_entry,
            _e_phoff,
            e_shoff,
            _e_flags,
            e_ehsize,
            _e_phentsize,
            _e_phnum,
            e_shentsize,
            e_shnum,
            _e_shstrndx,
        ) = struct.unpack_from("<16sHHIQQQIHHHHHH", buf, idx)
        if e_machine != 224 or e_ehsize != 64 or e_shentsize < 64 or e_shnum == 0:
            continue
        if e_shoff == 0 or idx + e_shoff + e_shnum * e_shentsize > len(buf):
            continue
        shdrs = [
            struct.unpack_from("<IIQQQQIIQQ", buf, idx + e_shoff + i * e_shentsize)
            for i in range(e_shnum)
        ]
        for sh in shdrs:
            sh_type, sh_off, sh_sz, sh_link, sh_ent = sh[1], sh[4], sh[5], sh[6], sh[9]
            if sh_type not in (2, 11) or sh_ent < 24 or sh_link >= e_shnum:
                continue
            str_off, str_sz = shdrs[sh_link][4], shdrs[sh_link][5]
            if idx + sh_off + sh_sz > len(buf) or idx + str_off + str_sz > len(buf):
                continue
            strtab = buf[idx + str_off : idx + str_off + str_sz]
            limit = sh_sz - (sh_sz % sh_ent)
            for off in range(0, limit, sh_ent):
                st_name, st_info, _st_other, st_shndx, _st_val, st_size = struct.unpack_from(
                    "<IBBHQQ", buf, idx + sh_off + off
                )
                if (
                    (st_info & 0xF) == 2
                    and st_shndx != 0
                    and st_size > 0
                    and st_name < len(strtab)
                ):
                    end = strtab.find(b"\x00", st_name)
                    raw_sym = strtab[st_name : (end if end >= 0 else len(strtab))]
                    sym = raw_sym.decode("utf-8", errors="replace").removesuffix(".kd")
                    if sym:
                        out[sym] = max(out.get(sym, 0), int(st_size))


def _read_artifact_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise RuntimeError(f"Failed to read build artifact '{path.name}': {reason}") from None


def load_build_elf_code_sizes(build_dir: Path) -> dict[str, int]:
    sizes: dict[str, int] = {}
    so_path = build_dir / "libhcu_linear_attn.so"
    if so_path.is_file():
        _extract_device_elf_func_sizes_from_blob(_read_artifact_bytes(so_path), sizes)
    if not sizes:
        for obj_path in sorted(build_dir.glob("*.o")):
            _extract_device_elf_func_sizes_from_blob(_read_artifact_bytes(obj_path), sizes)
    return sizes


def compute_occupancy_gfx938(
    vgpr_count: int,
    sgpr_count: int,
    lds_bytes: int,
    max_flat_workgroup_size: int,
) -> dict[str, object]:
    """Compute theoretical CU occupancy (blocks/CU and waves/CU) for gfx936/gfx938."""
    wg_threads = max_flat_workgroup_size if max_flat_workgroup_size > 0 else 64
    waves_per_wg = max(1, (wg_threads + 63) // 64)

    vgpr_alloc = max(VGPR_GRANULARITY, ((vgpr_count + VGPR_GRANULARITY - 1) // VGPR_GRANULARITY) * VGPR_GRANULARITY)
    if vgpr_count > MAX_VGPRS_PER_WAVE:
        waves_per_simd_vgpr = 0
    else:
        waves_per_simd_vgpr = min(MAX_WAVES_PER_SIMD, VGPRS_PER_SIMD // vgpr_alloc)
    blocks_vgpr = (SIMDS_PER_CU * waves_per_simd_vgpr) // waves_per_wg

    sgpr_alloc = max(SGPR_GRANULARITY, ((sgpr_count + SGPR_GRANULARITY - 1) // SGPR_GRANULARITY) * SGPR_GRANULARITY)
    if sgpr_count > MAX_SGPRS_PER_WAVE:
        waves_per_simd_sgpr = 0
    else:
        waves_per_simd_sgpr = min(MAX_WAVES_PER_SIMD, SGPRS_PER_SIMD // sgpr_alloc)
    blocks_sgpr = (SIMDS_PER_CU * waves_per_simd_sgpr) // waves_per_wg

    lds_alloc = ((lds_bytes + LDS_GRANULE_BYTES - 1) // LDS_GRANULE_BYTES) * LDS_GRANULE_BYTES if lds_bytes > 0 else 0
    blocks_lds = (LDS_PER_CU_BYTES // lds_alloc) if lds_alloc > 0 else MAX_WAVES_PER_CU
    blocks_wave = MAX_WAVES_PER_CU // waves_per_wg

    limits = {
        "vgpr": blocks_vgpr,
        "sgpr": blocks_sgpr,
        "lds": blocks_lds,
        "wave": blocks_wave,
    }
    blocks_per_cu = min(limits.values())
    limiting = [k for k, v in limits.items() if v == blocks_per_cu]
    return {
        "waves_per_wg": waves_per_wg,
        "blocks_per_cu": blocks_per_cu,
        "waves_per_cu": blocks_per_cu * waves_per_wg,
        "lds_alloc_bytes": lds_alloc,
        "blocks_vgpr": blocks_vgpr,
        "blocks_sgpr": blocks_sgpr,
        "blocks_lds": blocks_lds,
        "blocks_wave": blocks_wave,
        "limiter": "+".join(limiting),
    }


def detect_asm_arch(asm_text: str) -> str | None:
    m = TARGET_RE.search(asm_text)
    return m.group(1).lower() if m else None


def parse_asm_kernels(asm_text: str, arch: str = "gfx938") -> dict[str, dict]:
    """Parse AMDHSA metadata and device instruction bodies from a single .asm translation unit."""
    kernels: dict[str, dict] = {}
    meta_match = re.search(
        r"\.amdgpu_metadata\s*\n---\n(.*?)\.\.\.\s*\n\s*\.end_amdgpu_metadata",
        asm_text,
        re.S,
    )
    if not meta_match:
        return kernels
    meta_block = meta_match.group(1)

    # Extract only the amdhsa.kernels list, splitting each kernel entry at `  - .<field>:`
    ksec = re.search(r"amdhsa\.kernels:\s*\n(.*)", meta_block, re.S)
    if not ksec:
        return kernels
    kbody = ksec.group(1)
    # Stop at next top-level YAML key (no leading spaces) if any
    next_top = re.search(r"\n[a-zA-Z0-9_.\-]+:", kbody)
    if next_top:
        kbody = kbody[: next_top.start()]

    # Split strictly on kernel-entry indentation (`  - .`), NOT nested `.args:` items (`      - .offset:`)!
    entries = re.split(r"(?:^|\n)  - (?=\.)", kbody)
    for chunk in entries:
        if not chunk.strip():
            continue
        sym_m = re.search(r"\.symbol:\s*([^\s\n]+)", chunk)
        if not sym_m:
            continue
        sym = sym_m.group(1).strip("'\"").removesuffix(".kd")

        def get_int(key: str) -> int:
            m = re.search(rf"\.{key}:\s*(0x[0-9a-fA-F]+|\d+)", chunk)
            return int(m.group(1), 0) if m else 0

        vgpr_count = get_int("vgpr_count")
        sgpr_count = get_int("sgpr_count")
        agpr_count = get_int("agpr_count")
        lds_bytes = get_int("group_segment_fixed_size")
        max_wg = get_int("max_flat_workgroup_size")
        occ = compute_occupancy_gfx938(vgpr_count, sgpr_count, lds_bytes, max_wg)

        kernels[sym] = {
            "arch": arch,
            "vgpr_count": vgpr_count,
            "sgpr_count": sgpr_count,
            "agpr_count": agpr_count,
            "vgpr_spill_count": get_int("vgpr_spill_count"),
            "sgpr_spill_count": get_int("sgpr_spill_count"),
            "private_segment_fixed_size": get_int("private_segment_fixed_size"),
            "group_segment_fixed_size": lds_bytes,
            "max_flat_workgroup_size": max_wg,
            "uses_dynamic_stack": bool(re.search(r"\.uses_dynamic_stack:\s*true\b", chunk)),
            "occupancy": occ,
            "ins_count": 0,
            "code_bytes": 0,
            "forbidden_hits": [],
            "bad_lgkmcnt": [],
            "max_queued_lgkm": 0,
            "rfl_sext_hits": [],
            "mmac_divergent_hits": [],
            "valu_trans_hits": [],
            "mload_nop_hits": [],
            "vmem_raw_hits": [],
            "atomic_hits": [],
            "v_writelane_b32": 0,
            "v_readlane_b32": 0,
            "flat_mem_ops": 0,
            "mmac_bf16_ops": 0,
            "mmac_f32_ops": 0,
            "ds_read_matrix_ops": 0,
            "buffer_lds_ops": 0,
        }

    patterns = list(FORBIDDEN_COMMON_PATTERNS)
    if arch == "gfx936":
        patterns.extend(FORBIDDEN_GFX936_ONLY_PATTERNS)

    for fn_name in list(kernels):
        start_m = re.search(rf"^{re.escape(fn_name)}:\s*(?:[;#].*)?$", asm_text, re.M)
        if not start_m:
            continue
        tail = asm_text[start_m.end() :]
        end_m = re.search(rf"^\s*\.size\s+{re.escape(fn_name)},", tail, re.M)
        body = tail[: end_m.start()] if end_m else tail

        info = kernels[fn_name]
        queued_lgkm = 0
        unknown_entry = False
        max_queued_lgkm = 0
        inst_count = 0
        in_divergent_exec = False
        prev_code = ""
        rfl_regs: dict[str, int] = {}
        pending_sext: dict[str, tuple[int, str, int]] = {}
        vmem_fifo: list[tuple[str, set[int]]] = []

        for rel_lineno, raw in enumerate(body.splitlines(), 1):
            code = raw.split("//", 1)[0].split(";", 1)[0].strip()
            if not code:
                continue
            if code.endswith(":"):
                queued_lgkm = 0
                unknown_entry = True
                in_divergent_exec = False
                prev_code = ""
                rfl_regs.clear()
                pending_sext.clear()
                vmem_fifo.clear()
                continue
            if code.startswith("."):
                continue

            inst_count += 1

            # Check 0-wait-state VALU -> TRANS (v_exp/v_log/v_rcp/v_rsq/v_sqrt/v_sin/v_cos) hazard
            # (catches raw inline asm trans ops bypassing GCNHazardRecognizer).
            if prev_code and TRANS_OP_RE.match(code):
                cur_parts = [t for t in re.split(r"[,\s]+", code) if t]
                prev_parts = [t for t in re.split(r"[,\s]+", prev_code) if t]
                if (
                    len(cur_parts) >= 3
                    and len(prev_parts) >= 2
                    and prev_parts[0].startswith("v_")
                ):
                    prev_dst = _parse_vgpr_set(prev_parts[1])
                    if prev_dst:
                        cur_src: set[int] = set()
                        for tok in cur_parts[2:]:
                            cur_src |= _parse_vgpr_set(tok)
                        if prev_dst & cur_src:
                            if len(info["valu_trans_hits"]) < 8:
                                info["valu_trans_hits"].append(f"{prev_code} -> {code}")

            # Check matrix_load_32x32_* explicit `s_nop 4` SALU wait-state guard
            if MLOAD32_RE.match(code):
                m_snop = SNOP_RE.match(prev_code)
                if not m_snop or int(m_snop.group(1)) < 4:
                    if len(info["mload_nop_hits"]) < 8:
                        info["mload_nop_hits"].append(f"{prev_code or '<entry>'} -> {code}")

            # Check forbidden instructions
            for rule_id, pat, msg in patterns:
                if pat.search(code):
                    if len(info["forbidden_hits"]) < 8:
                        info["forbidden_hits"].append(f"[{rule_id}] {msg}: {code}")

            if ATOMIC_MEM_RE.search(code):
                if len(info["atomic_hits"]) < 5:
                    info["atomic_hits"].append(code)

            # Track divergent EXEC mask (s_and_saveexec_b64 .. exec restore) and catch sunken v_mmac_*
            if re.match(r"^s_and_saveexec_b64\b", code):
                in_divergent_exec = True
            elif re.match(r"^s_(?:or|mov|xor|andn2)_b64\s+exec\b", code):
                in_divergent_exec = False
            elif in_divergent_exec and re.match(r"^v_mmac_\w+", code):
                if len(info["mmac_divergent_hits"]) < 5:
                    info["mmac_divergent_hits"].append(code)

            # Check signed readfirstlane -> 64-bit widening OR bug (ROCm 6.3 & ROCm 7 CoV5)
            m_rfl = re.match(r"^v_readfirstlane_b32\s+(s\d+),", code)
            if m_rfl:
                rfl_regs[m_rfl.group(1)] = inst_count
            else:
                m_bfe = re.match(r"^s_bfe_i64\s+(s\[\d+:\d+\]),\s*s\[(\d+):(\d+)\],\s*(?:0x200000|2097152)\b", code)
                if m_bfe:
                    src_lo = f"s{m_bfe.group(2)}"
                    if src_lo in rfl_regs and (inst_count - rfl_regs[src_lo]) <= 10:
                        pending_sext[m_bfe.group(1)] = (rel_lineno, code, inst_count)
                else:
                    m_ashr = re.match(r"^s_ashr_i32\s+s(\d+),\s*s(\d+),\s*(?:31|0x1f)\b", code)
                    if m_ashr:
                        dst_n, src_n = int(m_ashr.group(1)), int(m_ashr.group(2))
                        src_reg = f"s{src_n}"
                        if (
                            src_reg in rfl_regs
                            and (inst_count - rfl_regs[src_reg]) <= 10
                            and dst_n == src_n + 1
                        ):
                            pending_sext[f"s[{src_n}:{dst_n}]"] = (rel_lineno, code, inst_count)
                    else:
                        m_or64 = re.match(
                            r"^s_or_b64\s+s\[\d+:\d+\],\s*(s\[\d+:\d+\]),\s*(s\[\d+:\d+\])", code
                        )
                        if m_or64 and pending_sext:
                            for op in (m_or64.group(1), m_or64.group(2)):
                                hit = pending_sext.pop(op, None)
                                if hit and (inst_count - hit[2]) <= 8:
                                    if len(info["rfl_sext_hits"]) < 5:
                                        info["rfl_sext_hits"].append(f"{hit[1]} -> {code}")
                                    break

            # Track useful metrics and warnings
            if re.search(r"\bv_writelane_b32\b", code):
                info["v_writelane_b32"] += 1
            if re.search(r"\bv_readlane_b32\b", code):
                info["v_readlane_b32"] += 1
            if re.search(r"\bflat_(?:load|store|atomic)\S*", code):
                info["flat_mem_ops"] += 1
            if re.search(r"\bv_mmac_f32_16x16x16_bf16\b", code):
                info["mmac_bf16_ops"] += 1
            if re.search(r"\bv_mmac_f32_16x16x8_f32\b", code):
                info["mmac_f32_ops"] += 1
            if re.search(r"\bds_read_m\w+", code):
                info["ds_read_matrix_ops"] += 1
            if re.search(r"\bbuffer_load_\w+.*\blds\b", code):
                info["buffer_lds_ops"] += 1

            # LGKM counter saturation & queue tracking
            for gm in LGKMCNT_RE.findall(code):
                if int(gm) > 14 and len(info["bad_lgkmcnt"]) < 5:
                    info["bad_lgkmcnt"].append(code)

            if BRANCH_RE.match(code):
                queued_lgkm = 0
                unknown_entry = not any(x in code for x in ("s_barrier", "s_endpgm"))
                prev_code = ""
                rfl_regs.clear()
                pending_sext.clear()
                vmem_fifo.clear()
                continue

            prev_code = code

            m_w = WAIT_RE.search(code)
            if m_w:
                m_v = VMCNT_RE.search(m_w.group(1))
                if m_v:
                    vk = int(m_v.group(1))
                    if vk == 0:
                        vmem_fifo.clear()
                    elif len(vmem_fifo) > vk:
                        vmem_fifo = vmem_fifo[-vk:]
                m_l = LGKMCNT_RE.search(m_w.group(1))
                if m_l:
                    k = int(m_l.group(1))
                    if k == 0:
                        queued_lgkm = 0
                        unknown_entry = False
                    elif unknown_entry:
                        queued_lgkm = k
                        unknown_entry = False
                    else:
                        queued_lgkm = min(queued_lgkm, k)
                continue

            # FIFO-tracked same-BB async VMEM load -> unwaited VGPR read hazard check
            # (catches LLVM PHI-copy v_mov or tied-waitcnt v_mov inserted before s_waitcnt vmcnt(k)).
            cur_parts_v = [t for t in re.split(r"[,\s]+", code) if t]
            if cur_parts_v:
                op_v = cur_parts_v[0]
                if VMEM_LOAD_RE.match(op_v):
                    reads_v: set[int] = set()
                    for tok in cur_parts_v[2:]:
                        reads_v |= _parse_vgpr_set(tok)
                    if vmem_fifo and reads_v:
                        for pcode, pdsts in vmem_fifo:
                            if reads_v & pdsts:
                                if len(info["vmem_raw_hits"]) < 8:
                                    info["vmem_raw_hits"].append(f"{pcode} -> {code}")
                                break
                    dsts_v = _parse_vgpr_set(cur_parts_v[1]) if len(cur_parts_v) > 1 else set()
                    vmem_fifo.append((code, dsts_v))
                elif VMEM_STORE_RE.match(op_v):
                    reads_v = set()
                    for tok in cur_parts_v[1:]:
                        reads_v |= _parse_vgpr_set(tok)
                    if vmem_fifo and reads_v:
                        for pcode, pdsts in vmem_fifo:
                            if reads_v & pdsts:
                                if len(info["vmem_raw_hits"]) < 8:
                                    info["vmem_raw_hits"].append(f"{pcode} -> {code}")
                                break
                    vmem_fifo.append((code, set()))
                elif vmem_fifo:
                    if op_v.startswith("ds_write"):
                        dst_toks_v: list[str] = []
                        src_toks_v = cur_parts_v[1:]
                    else:
                        dst_toks_v = cur_parts_v[1:2]
                        src_toks_v = cur_parts_v[2:]
                    reads_v = set()
                    for tok in src_toks_v:
                        reads_v |= _parse_vgpr_set(tok)
                    if reads_v:
                        for pcode, pdsts in vmem_fifo:
                            if reads_v & pdsts:
                                if len(info["vmem_raw_hits"]) < 8:
                                    info["vmem_raw_hits"].append(f"{pcode} -> {code}")
                                break
                    if dst_toks_v:
                        over_v: set[int] = set()
                        for tok in dst_toks_v:
                            over_v |= _parse_vgpr_set(tok)
                        if over_v:
                            vmem_fifo = [(pc, pd - over_v) for pc, pd in vmem_fifo]

            if LGKM_OP_RE.match(code):
                queued_lgkm += 1
                if queued_lgkm > max_queued_lgkm:
                    max_queued_lgkm = queued_lgkm

        info["ins_count"] = inst_count
        info["max_queued_lgkm"] = max_queued_lgkm

    return kernels


def audit_build_dir(
    build_dir: Path,
    *,
    arch: str = "auto",
    asm_only: bool = False,
    max_lds_bytes: int = HARD_LDS_LIMIT_BYTES,
    warn_lds_bytes: int = WARN_LDS_LIMIT_BYTES,
    strict_lds_24k: bool = False,
    allow_high_lds: tuple[str, ...] = (),
    min_occupancy_blocks: int = 2,
    max_icache_bytes: int = ICACHE_LIMIT_BYTES,
    require_kernels: str = "none",
) -> dict:
    asm_files = sorted(build_dir.glob("*.asm"))
    if not asm_files:
        return {
            "status": "FAIL",
            "build_dir": str(build_dir),
            "arch": arch,
            "failures": [f"No .asm files found in {build_dir}"],
            "warnings": [],
            "kernels": {},
        }

    failures: list[str] = []
    warnings: list[str] = []

    elf_sizes: dict[str, int] = {}
    if not asm_only:
        try:
            elf_sizes = load_build_elf_code_sizes(build_dir)
        except RuntimeError as exc:
            failures.append(str(exc))

    if not asm_only and not elf_sizes and not failures:
        failures.append(f"No device ELF64 STT_FUNC symbol sizes found in {build_dir}")

    detected_arches: set[str] = set()
    all_kernels: dict[str, dict] = {}

    for asm_path in asm_files:
        text = asm_path.read_text(encoding="utf-8", errors="replace")
        tu_arch = detect_asm_arch(text)
        if tu_arch:
            detected_arches.add(tu_arch)
        effective_arch = tu_arch if arch == "auto" else arch
        if effective_arch not in ("gfx936", "gfx938"):
            failures.append(
                f"{asm_path.name}: target arch '{effective_arch}' is not gfx936 or gfx938"
            )
            effective_arch = "gfx938"
        elif arch != "auto" and tu_arch and tu_arch != arch:
            failures.append(
                f"{asm_path.name}: expected --arch {arch}, but device target is {tu_arch}"
            )

        parsed = parse_asm_kernels(text, arch=effective_arch)
        for name, info in parsed.items():
            info["tu"] = asm_path.name
            info["code_bytes"] = elf_sizes.get(name, 0)
            all_kernels[name] = info

            if not asm_only and info["code_bytes"] <= 0:
                failures.append(f"{name}: missing ELF STT_FUNC symbol size in build artifacts")
            if not asm_only and info["code_bytes"] >= max_icache_bytes:
                warnings.append(
                    f"[WARN-ICACHE] {name}: ELF .text code_bytes={info['code_bytes']} >= {max_icache_bytes}"
                )

            # Hard Gate 1: Zero spill, zero scratch, zero dynamic stack, zero AGPR, non-zero VGPR parse guard
            if info["ins_count"] > 0 and info["vgpr_count"] <= 0:
                failures.append(
                    f"[META-PARSE] {name}: parsed vgpr_count=0 on non-empty kernel ({info['ins_count']} ins); "
                    "check device kernel YAML metadata format"
                )
            if info["vgpr_spill_count"] > 0:
                failures.append(f"[ISA-SPILL] {name}: vgpr_spill_count={info['vgpr_spill_count']} > 0")
            if info["sgpr_spill_count"] > 0:
                failures.append(f"[ISA-SPILL] {name}: sgpr_spill_count={info['sgpr_spill_count']} > 0")
            if info["private_segment_fixed_size"] > 0:
                failures.append(
                    f"[ISA-SCRATCH] {name}: private_segment_fixed_size={info['private_segment_fixed_size']} > 0"
                )
            if info["uses_dynamic_stack"]:
                failures.append(f"[ISA-STACK] {name}: uses_dynamic_stack=true")
            if info["agpr_count"] > 0:
                failures.append(
                    f"[ISA-AGPR] {name}: agpr_count={info['agpr_count']} > 0 (gfx938/gfx936 has no AGPR file)"
                )

            # Hard Gate 2: Forbidden ISA & signed readfirstlane widening
            for hit in info["forbidden_hits"]:
                failures.append(f"{name}: {hit}")
            if info["bad_lgkmcnt"]:
                failures.append(f"[ISA-LGKM] {name}: lgkmcnt > 14 hazard {info['bad_lgkmcnt'][:2]}")
            if info["rfl_sext_hits"]:
                failures.append(
                    f"[ISA-RFL-SEXT] {name}: signed readfirstlane 64-bit widening {info['rfl_sext_hits'][:2]}"
                )
            if info["mmac_divergent_hits"]:
                failures.append(
                    f"[ISA-MMAC-DIVERGENT] {name}: v_mmac_* sunken under divergent s_and_saveexec_b64 "
                    f"(missing convergent asm barrier) {info['mmac_divergent_hits'][:2]}"
                )
            if info["valu_trans_hits"]:
                failures.append(
                    f"[ISA-HAZARD-VALU-TRANS] {name}: 0-wait-state VALU -> TRANS hazard "
                    f"(use compiler exp2f/logf builtins instead of raw inline asm) {info['valu_trans_hits'][:2]}"
                )
            if info["mload_nop_hits"]:
                failures.append(
                    f"[ISA-HAZARD-MLOAD-NOP] {name}: matrix_load_32x32_* missing preceding `s_nop 4` "
                    f"{info['mload_nop_hits'][:2]}"
                )
            if info["vmem_raw_hits"]:
                failures.append(
                    f"[ISA-HAZARD-VMEM-RAW] {name}: same-BB unwaited VMEM load -> VGPR read RAW hazard "
                    f"(eliminate pre-wait PHI v_mov / tied-waitcnt operands) {info['vmem_raw_hits'][:2]}"
                )
            if info["atomic_hits"] and (
                asm_path.name.startswith(("kda_", "mamba2_", "gdp_", "gdn2_"))
                or any(p in name.lower() for p in ("kda_", "mamba2_", "gdp_", "gdn2_"))
            ):
                failures.append(
                    f"[ISA-ATOMIC] {name}: forbidden global/buffer/flat atomic in operator kernel {info['atomic_hits'][:2]}"
                )

            # Hard Gate 3: LDS ceiling & 24 KiB justification flag
            lds = info["group_segment_fixed_size"]
            if lds > max_lds_bytes:
                failures.append(f"[ISA-LDS] {name}: LDS={lds} B > hard limit {max_lds_bytes} B (32 KiB)")
            elif lds > warn_lds_bytes and not any(sub in name for sub in allow_high_lds):
                msg = (
                    f"[FLAG-LDS-24K] {name}: LDS={lds} B > {warn_lds_bytes} B (24 KiB) "
                    "requires profiling justification"
                )
                if strict_lds_24k:
                    failures.append(msg)
                else:
                    warnings.append(msg)

            # Zero-LDS contract on pure Decode / L2Norm / RMSNorm BF16 kernels;
            # tiny bounded LDS caps on quant_fp8 (<=64 B wave amax) and super_decode (<=4096 B).
            # Match on function stem (not C++ namespace `6decode`) so quant_fp8 is never misclassified.
            low_name = name.lower()
            is_quant_fp8 = "quant_fp8" in low_name
            is_super_decode = "super_decode" in low_name
            is_zero_lds_family = (
                ("fwd_decode" in low_name)
                or ("qk_l2norm" in low_name)
                or ("rmsnorm_gated" in low_name and not is_quant_fp8)
                or asm_path.name.endswith("_infer_gfx938.asm")
                or ("kda_decode" in low_name)
                or ("kda_verify" in low_name)
                or ("_recurrent" in low_name)
            )
            if is_zero_lds_family and lds != 0:
                failures.append(
                    f"[ISA-DECODE-LDS] {name}: decode/pointwise kernel must use 0 B LDS, got {lds} B"
                )
            elif is_quant_fp8 and lds > 64:
                failures.append(
                    f"[ISA-QUANT-FP8-LDS] {name}: quant_fp8 cross-wave amax LDS={lds} B > 64 B cap"
                )
            elif is_super_decode and lds > 4096:
                failures.append(
                    f"[ISA-SUPER-DECODE-LDS] {name}: super_decode LDS={lds} B > 4096 B cap"
                )

            # Hard Gate 4: Occupancy >= 2 blocks/CU
            occ = info["occupancy"]
            if occ["blocks_per_cu"] < min_occupancy_blocks:
                failures.append(
                    f"[ISA-OCC] {name}: occupancy={occ['blocks_per_cu']} blocks/CU < {min_occupancy_blocks} "
                    f"(limiter={occ['limiter']}, vgpr={info['vgpr_count']}, sgpr={info['sgpr_count']}, "
                    f"lds={lds}, wg={info['max_flat_workgroup_size']})"
                )

            # Informational / audit warnings
            if info["max_queued_lgkm"] > 14:
                warnings.append(
                    f"[WARN-LGKM-DEPTH] {name}: max_queued_lgkm={info['max_queued_lgkm']} > 14"
                )
            if info["v_writelane_b32"] > 0:
                warnings.append(
                    f"[WARN-LANE-SPILL] {name}: v_writelane_b32={info['v_writelane_b32']}, "
                    f"v_readlane_b32={info['v_readlane_b32']} (verify not SGPR spill)"
                )
            if info["flat_mem_ops"] > 0:
                warnings.append(
                    f"[WARN-FLAT] {name}: flat_mem_ops={info['flat_mem_ops']} (verify typed address space)"
                )

    if len(detected_arches) > 1:
        failures.append(f"Mixed device target architectures in {build_dir}: {sorted(detected_arches)}")

    # Optional milestone kernel-presence checks
    required_tus: list[tuple[str, str]] = []
    if require_kernels in ("decode", "full", "all", "kda-all"):
        required_tus.extend(
            [
                ("flash_fwd_decode_gfx938.asm", "decode"),
                ("flash_fwd_super_decode_gfx938.asm", "super_decode"),
                ("flash_fwd_rmsnorm_gated_gfx938.asm", "rmsnorm_gated"),
            ]
        )
    if require_kernels in ("prefill", "full", "all", "kda-all"):
        required_tus.extend(
            [
                ("flash_fwd_ag_gfx938.asm", "prefill AG"),
                ("flash_fwd_chunk_gfx938.asm", "prefill chunk H+O"),
            ]
        )
    if require_kernels in ("kda-fwd", "kda", "kda-all"):
        required_tus.append(("kda_fwd_gfx938.asm", "KDA forward/extend"))
    if require_kernels in ("kda-bwd", "kda", "kda-all"):
        required_tus.append(("kda_bwd_gfx938.asm", "KDA backward"))
    if require_kernels in ("kda-infer", "kda", "kda-all"):
        required_tus.append(("kda_infer_gfx938.asm", "KDA decode/verify"))
    for tu_name, label in required_tus:
        tu_kernels = [k for k, v in all_kernels.items() if v["tu"] == tu_name]
        if not tu_kernels:
            failures.append(f"[MISSING-KERNEL] {tu_name} ({label}) has 0 device kernels compiled")
    if require_kernels in ("bwd", "all", "kda-all"):
        bwd_kernels = [k for k, v in all_kernels.items() if v["tu"].startswith("flash_bwd")]
        if not bwd_kernels:
            failures.append("[MISSING-KERNEL] flash_bwd*_gfx938.asm (backward) has 0 device kernels compiled")

    resolved_arch = next(iter(detected_arches)) if len(detected_arches) == 1 else arch
    return {
        "status": "FAIL" if failures else "PASS",
        "build_dir": str(build_dir),
        "arch": resolved_arch,
        "asm_files": len(asm_files),
        "kernel_count": len(all_kernels),
        "failures": failures,
        "warnings": warnings,
        "kernels": all_kernels,
    }


class _SelfTest(unittest.TestCase):
    @staticmethod
    def _make_asm(
        arch: str,
        sym: str,
        body: str,
        *,
        vgpr: int = 64,
        sgpr: int = 48,
        lds: int = 16384,
        vgpr_spill: int = 0,
        sgpr_spill: int = 0,
        scratch: int = 0,
        wg: int = 256,
        agpr: int = 0,
    ) -> str:
        agpr_line = f"    .agpr_count: {agpr}\n" if agpr > 0 else ""
        return (
            f'\t.text\n\t.amdgcn_target "amdgcn-amd-amdhsa--{arch}"\n'
            f"{sym}:\n{body}\n\t.size {sym}, 64\n"
            ".amdgpu_metadata\n---\namdhsa.kernels:\n"
            f"  - .args: []\n"
            f"{agpr_line}"
            f"    .group_segment_fixed_size: {lds}\n"
            f"    .max_flat_workgroup_size: {wg}\n"
            f"    .private_segment_fixed_size: {scratch}\n"
            f"    .sgpr_count: {sgpr}\n"
            f"    .sgpr_spill_count: {sgpr_spill}\n"
            f"    .symbol: {sym}.kd\n"
            f"    .uses_dynamic_stack: false\n"
            f"    .vgpr_count: {vgpr}\n"
            f"    .vgpr_spill_count: {vgpr_spill}\n"
            "    .wavefront_size: 64\n"
            "...\n.end_amdgpu_metadata\n"
        )

    def test_occupancy_formula(self) -> None:
        occ = compute_occupancy_gfx938(vgpr_count=96, sgpr_count=64, lds_bytes=16384, max_flat_workgroup_size=256)
        self.assertEqual(occ["blocks_per_cu"], 4)
        self.assertEqual(occ["waves_per_cu"], 16)
        occ2 = compute_occupancy_gfx938(vgpr_count=128, sgpr_count=64, lds_bytes=32768, max_flat_workgroup_size=256)
        self.assertEqual(occ2["blocks_per_cu"], 2)
        occ_low = compute_occupancy_gfx938(vgpr_count=200, sgpr_count=64, lds_bytes=16384, max_flat_workgroup_size=256)
        self.assertEqual(occ_low["blocks_per_cu"], 3)  # 768//200=3 waves/SIMD -> 12 waves/CU -> 3 blocks/CU
        occ_fail = compute_occupancy_gfx938(vgpr_count=200, sgpr_count=64, lds_bytes=40960, max_flat_workgroup_size=256)
        self.assertEqual(occ_fail["blocks_per_cu"], 1)
        # GFX9 512 B SPI LDS granule cliff: 21,504 B = 42*512 B -> 3 blk; 21,505 B -> 22,016 B -> 2 blk
        occ_3blk = compute_occupancy_gfx938(vgpr_count=128, sgpr_count=64, lds_bytes=21504, max_flat_workgroup_size=512)
        self.assertEqual(occ_3blk["lds_alloc_bytes"], 21504)
        self.assertEqual(occ_3blk["blocks_lds"], 3)
        self.assertEqual(occ_3blk["blocks_per_cu"], 3)
        self.assertEqual(occ_3blk["waves_per_cu"], 24)
        occ_2blk = compute_occupancy_gfx938(vgpr_count=128, sgpr_count=64, lds_bytes=21505, max_flat_workgroup_size=512)
        self.assertEqual(occ_2blk["lds_alloc_bytes"], 22016)
        self.assertEqual(occ_2blk["blocks_lds"], 2)
        self.assertEqual(occ_2blk["blocks_per_cu"], 2)
        self.assertEqual(occ_2blk["waves_per_cu"], 16)

    def test_forbidden_instructions_caught(self) -> None:
        bad_unsupported = self._make_asm(
            "gfx938",
            "bad_kernel",
            "\ts_abarrier_init 1, 4\n\ts_set_vgpr_size 128\n\tmatrix_load_32x32_b16 s[0:3], s4 bps\n\tscratch_load_dword v0, v1, off\n",
        )
        parsed = parse_asm_kernels(bad_unsupported, arch="gfx938")
        hits = "\n".join(parsed["bad_kernel"]["forbidden_hits"])
        self.assertIn("ISA-UNSUPPORTED-ABARRIER", hits)
        self.assertIn("ISA-UNSUPPORTED-WDRA", hits)
        self.assertIn("ISA-UNSUPPORTED-BPS", hits)
        self.assertIn("ISA-SCRATCH", hits)

        bad_936 = self._make_asm(
            "gfx936",
            "leak_938_kernel",
            "\tv_cvt_bf16_f32_e32 v0, v1\n\tv_cvt_pk_bf16_f32 v0, v1, v2\n"
            "\tmatrix_load_32x32_b16 s[0:3], s4 t lds\n"
            "\tv_mmac_f32_16x16x16_bf16 v[0:3], v[4:5], v[6:7], v[0:3] lit\n",
        )
        p936 = parse_asm_kernels(bad_936, arch="gfx936")
        hits936 = "\n".join(p936["leak_938_kernel"]["forbidden_hits"])
        self.assertIn("ISA-GFX936-CVT-BF16", hits936)
        self.assertIn("ISA-GFX936-CVT-PK-BF16", hits936)
        self.assertIn("ISA-GFX936-MLS32", hits936)
        self.assertIn("ISA-GFX936-MMAC-LIT-LTS", hits936)

        bad_atomic = self._make_asm(
            "gfx938",
            "kda_bwd_bad_atomic",
            "\tglobal_atomic_add_f32 v[0:1], v2, off\n",
        )
        p_ato = parse_asm_kernels(bad_atomic, arch="gfx938")["kda_bwd_bad_atomic"]
        self.assertEqual(len(p_ato["atomic_hits"]), 1)

        ok_938 = self._make_asm(
            "gfx938",
            "good_938_kernel",
            "\tv_cvt_bf16_f32_e32 v0, v1\n\ts_nop 4\n\tmatrix_load_32x32_b16 s[0:3], s4 t lds\n\tv_mmac_f32_16x16x16_bf16 v[0:3], v[4:5], v[6:7], v[0:3]\n",
        )
        p938 = parse_asm_kernels(ok_938, arch="gfx938")
        self.assertEqual(p938["good_938_kernel"]["forbidden_hits"], [])
        self.assertEqual(p938["good_938_kernel"]["valu_trans_hits"], [])
        self.assertEqual(p938["good_938_kernel"]["mload_nop_hits"], [])
        self.assertEqual(p938["good_938_kernel"]["mmac_bf16_ops"], 1)

        bad_hazards = self._make_asm(
            "gfx938",
            "hazard_kernel",
            "\ts_and_saveexec_b64 s[0:1], vcc\n"
            "\tv_mmac_f32_16x16x16_bf16 v[0:3], v[4:5], v[6:7], v[0:3] lit\n"
            "\ts_or_b64 exec, exec, s[0:1]\n"
            "\tv_sub_f32_e32 v50, s5, v50\n"
            "\tv_exp_f32_e32 v53, v50\n"
            "\tv_pk_mul_f32 v[40:41], v[40:41], v[10:11]\n"
            "\tv_log_f32_e32 v42, v41\n"
            "\ts_or_b32 s8, s71, 0x80000000\n"
            "\tmatrix_load_32x32_b16 s[60:63], s8 lds\n",
        )
        ph = parse_asm_kernels(bad_hazards, arch="gfx938")["hazard_kernel"]
        self.assertEqual(len(ph["mmac_divergent_hits"]), 1)
        self.assertEqual(len(ph["valu_trans_hits"]), 2)
        self.assertEqual(len(ph["mload_nop_hits"]), 1)

        ok_trans = self._make_asm(
            "gfx938",
            "ok_trans_kernel",
            "\tv_sub_f32_e32 v50, s5, v50\n"
            "\ts_nop 0\n"
            "\tv_exp_f32_e32 v53, v50\n"
            "\tv_sub_f32_e32 v54, s5, v55\n"
            "\tv_exp_f32_e32 v56, v57\n"
            "\ts_nop 4\n"
            "\tmatrix_load_32x32_b16 s[60:63], s8 lds\n",
        )
        pt = parse_asm_kernels(ok_trans, arch="gfx938")["ok_trans_kernel"]
        self.assertEqual(pt["valu_trans_hits"], [])
        self.assertEqual(pt["mload_nop_hits"], [])

        bad_vmem_raw = self._make_asm(
            "gfx938",
            "bad_vmem_raw_kernel",
            "\tglobal_load_dwordx4 v[29:32], v90, s[0:1] offset:256 slc\n"
            "\tv_mov_b32_e32 v94, v29\n",
        )
        pvr = parse_asm_kernels(bad_vmem_raw, arch="gfx938")["bad_vmem_raw_kernel"]
        self.assertEqual(len(pvr["vmem_raw_hits"]), 1)

        ok_vmem_raw = self._make_asm(
            "gfx938",
            "ok_vmem_raw_kernel",
            "\tglobal_load_dwordx4 v[29:32], v90, s[0:1] offset:0 slc\n"
            "\tglobal_load_dwordx4 v[33:36], v90, s[0:1] offset:256 slc\n"
            "\ts_waitcnt vmcnt(1)\n"
            "\tv_mov_b32_e32 v94, v29\n"
            "\ts_waitcnt vmcnt(0)\n"
            "\tv_mov_b32_e32 v95, v33\n",
        )
        pvr_ok = parse_asm_kernels(ok_vmem_raw, arch="gfx938")["ok_vmem_raw_kernel"]
        self.assertEqual(pvr_ok["vmem_raw_hits"], [])

        # ROCm 7 CoV6 YAML regression test: nested `.args:` list items precede `.vgpr_count:`
        cov6_asm = (
            '\t.amdgcn_target "amdgcn-amd-amdhsa--gfx938:sramecc+:xnack-"\n'
            "cov6_kernel:\n\tv_nop\n\ts_endpgm\n.size cov6_kernel, 8\n"
            "\t.amdgpu_metadata\n---\namdhsa.kernels:\n"
            "  - .args:\n"
            "      - .offset: 0\n"
            "        .size: 8\n"
            "        .value_kind: global_buffer\n"
            "    .group_segment_fixed_size: 16384\n"
            "    .max_flat_workgroup_size: 256\n"
            "    .private_segment_fixed_size: 0\n"
            "    .sgpr_count: 64\n"
            "    .sgpr_spill_count: 0\n"
            "    .symbol: cov6_kernel.kd\n"
            "    .vgpr_count: 144\n"
            "    .vgpr_spill_count: 0\n"
            "...\n\t.end_amdgpu_metadata\n"
        )
        p_cov6 = parse_asm_kernels(cov6_asm, arch="gfx938")
        self.assertEqual(detect_asm_arch(cov6_asm), "gfx938")
        self.assertIn("cov6_kernel", p_cov6)
        self.assertEqual(p_cov6["cov6_kernel"]["vgpr_count"], 144)
        self.assertEqual(p_cov6["cov6_kernel"]["sgpr_count"], 64)
        self.assertEqual(p_cov6["cov6_kernel"]["group_segment_fixed_size"], 16384)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-dir", type=Path, help="Build directory containing *.asm and libhcu_linear_attn.so")
    ap.add_argument("--arch", choices=("auto", "gfx936", "gfx938"), default="auto")
    ap.add_argument("--asm-only", action="store_true", help="Skip ELF .symtab byte-size extraction")
    ap.add_argument("--max-lds-bytes", type=int, default=HARD_LDS_LIMIT_BYTES)
    ap.add_argument("--warn-lds-bytes", type=int, default=WARN_LDS_LIMIT_BYTES)
    ap.add_argument("--strict-lds-24k", action="store_true", help="Fail instead of warn when LDS > 24 KiB")
    ap.add_argument(
        "--allow-high-lds",
        type=str,
        default="",
        help="Comma-separated kernel substrings with profiling justification for LDS in (24 KiB, 32 KiB]",
    )
    ap.add_argument("--min-occupancy-blocks", type=int, default=2)
    ap.add_argument("--max-icache-bytes", type=int, default=ICACHE_LIMIT_BYTES)
    ap.add_argument(
        "--require-kernels",
        choices=("none", "decode", "prefill", "bwd", "full", "all", "kda-fwd", "kda-bwd", "kda-infer", "kda", "kda-all"),
        default="none",
        help="Require non-empty compiled kernels in milestone TUs (kda=kda_{fwd,bwd,infer}, kda-all=all+kda)",
    )
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit tests and exit")
    args = ap.parse_args()

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    if not args.build_dir:
        ap.error("--build-dir is required unless --self-test is specified")

    allow_high = tuple(s.strip() for s in args.allow_high_lds.split(",") if s.strip())
    report = audit_build_dir(
        args.build_dir,
        arch=args.arch,
        asm_only=args.asm_only,
        max_lds_bytes=args.max_lds_bytes,
        warn_lds_bytes=args.warn_lds_bytes,
        strict_lds_24k=args.strict_lds_24k,
        allow_high_lds=allow_high,
        min_occupancy_blocks=args.min_occupancy_blocks,
        max_icache_bytes=args.max_icache_bytes,
        require_kernels=args.require_kernels,
    )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"=== HCU Linear Attention gfx938/gfx936 ASM Gate ({report['arch']}) : "
        f"{report['kernel_count']} kernels across {report['asm_files']} TUs ==="
    )
    for name in sorted(report["kernels"]):
        k = report["kernels"][name]
        occ = k["occupancy"]
        short_name = name if len(name) <= 72 else (name[:32] + "..." + name[-37:])
        print(
            f"  [{k['tu']}] {short_name}: "
            f"vgpr={k['vgpr_count']} sgpr={k['sgpr_count']} spill={k['vgpr_spill_count']}/{k['sgpr_spill_count']} "
            f"scratch={k['private_segment_fixed_size']} lds={k['group_segment_fixed_size']} "
            f"wg={k['max_flat_workgroup_size']} occ={occ['blocks_per_cu']}blk/{occ['waves_per_cu']}w({occ['limiter']}) "
            f"ins={k['ins_count']} bytes={k['code_bytes']} mmac={k['mmac_bf16_ops']}/{k['mmac_f32_ops']}"
        )

    for w in report["warnings"]:
        print(f"WARN: {w}")

    if report["failures"]:
        for f in report["failures"]:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1

    print(
        f"[PASS] gfx938/gfx936 ISA/spill/LDS/occupancy gate verified "
        f"({report['arch']}, {report['kernel_count']} kernels, 0 spills, 0 scratch, >= {args.min_occupancy_blocks} blk/CU)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
