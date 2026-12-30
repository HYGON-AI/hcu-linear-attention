# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Build a py3-none-linux_x86_64 wheel bundling libhcu_linear_attn.so and hcu_la_c_api.h."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Mapping, Optional

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py as _build_py

try:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    _bdist_wheel = None

ROOT = Path(__file__).resolve().parent
_PEP440_PUBLIC_RE = re.compile(
    r"^(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?(?:\.dev[0-9]+)?$"
)
_PEP440_LOCAL_RE = re.compile(r"^[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*$")


def _read_default_version() -> str:
    init_py = ROOT / "python" / "hcu_linear_attn" / "__init__.py"
    text = init_py.read_text(encoding="utf-8")
    match = re.search(r'^_DEFAULT_VERSION\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not match:
        raise RuntimeError(f"Could not find _DEFAULT_VERSION in {init_py}")
    return match.group(1)


BASE_VERSION = _read_default_version()


def resolve_package_version(
    base_version: str = BASE_VERSION,
    env: Optional[Mapping[str, str]] = None,
) -> str:
    """Resolve and validate a PEP 440 package version from base version and CI env vars.

    Supported environment variables:
      - HCU_LA_VERSION: public version override (e.g. '0.2.0', 'v0.2.0', '0.2.0rc1', '0.2.0.dev20261228').
      - HCU_LA_LOCAL_VERSION: PEP 440 local identifier (e.g. 'rocm7.gfx938' or 'rocm7.gfx938.g9e1564d').
      - HCU_LA_EXPECT_TAG: optional release tag guard (e.g. 'v0.2.0'); fails if public version mismatches.
    """
    src_env = os.environ if env is None else env
    raw_ver = src_env.get("HCU_LA_VERSION", "").strip()
    local = src_env.get("HCU_LA_LOCAL_VERSION", "").strip()
    expect_tag = src_env.get("HCU_LA_EXPECT_TAG", "").strip()

    if raw_ver:
        if raw_ver.startswith(("v", "V")):
            raw_ver = raw_ver[1:]
        if "+" in raw_ver:
            if local:
                raise ValueError(
                    f"HCU_LA_VERSION='{raw_ver}' already contains a local suffix; "
                    f"do not also set HCU_LA_LOCAL_VERSION='{local}'"
                )
            public_ver, local = raw_ver.split("+", 1)
        else:
            public_ver = raw_ver
    else:
        public_ver = base_version.strip()

    if not _PEP440_PUBLIC_RE.fullmatch(public_ver):
        raise ValueError(f"Invalid PEP 440 public version: '{public_ver}'")
    if local and not _PEP440_LOCAL_RE.fullmatch(local):
        raise ValueError(f"Invalid PEP 440 local version identifier: '{local}'")

    if expect_tag:
        norm_tag = expect_tag[1:] if expect_tag.startswith(("v", "V")) else expect_tag
        if norm_tag != public_ver:
            raise ValueError(
                f"Release tag mismatch: HCU_LA_EXPECT_TAG='{expect_tag}' "
                f"does not match resolved public version '{public_ver}'"
            )

    return f"{public_ver}+{local}" if local else public_ver


def _package_version() -> str:
    return resolve_package_version(BASE_VERSION, os.environ)


def _detect_rocm_path() -> str:
    for env_key in ("ROCM_PATH", "HIP_PATH", "DTK_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val and (Path(val) / "include" / "hip" / "hip_runtime.h").is_file():
            return val
    candidates = ["/opt/rocm", "/opt/dtk"]
    opt_dir = Path("/opt")
    if opt_dir.is_dir():
        for pattern in ("rocm-7*", "dtk-*"):
            candidates.extend(str(p) for p in sorted(opt_dir.glob(pattern), reverse=True))
    candidates.append("/opt/rocm-6.3.3")
    for candidate in candidates:
        if (Path(candidate) / "include" / "hip" / "hip_runtime.h").is_file():
            return candidate
    return os.environ.get("ROCM_PATH", "/opt/rocm")


def _build_lib_with_cmake(build_dir: Path) -> Path:
    rocm_path = _detect_rocm_path()
    gfx_version = os.environ.get("GFX_VERSION", "938")
    cmake_args = [
        "cmake",
        "-S",
        str(ROOT),
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DROCM_PATH={rocm_path}",
        f"-DGFX_VERSION={gfx_version}",
        "-DHCU_LA_BUILD_ASM_GATES=OFF",
        "-DHCU_LA_BUILD_TESTS=OFF",
    ]
    clang_dir = os.environ.get("CLANG_TOOLCHAIN_DIR", "").strip()
    if clang_dir:
        cmake_args.append(f"-DCLANG_TOOLCHAIN_DIR={clang_dir}")
    subprocess.check_call(cmake_args)
    jobs = os.environ.get("HCU_LA_BUILD_JOBS", str(min(os.cpu_count() or 8, 32)))
    subprocess.check_call(
        ["cmake", "--build", str(build_dir), "--target", "hcu_linear_attn_all", f"-j{jobs}"]
    )
    lib_path = build_dir / "libhcu_linear_attn.so"
    if not lib_path.is_file():
        raise FileNotFoundError(f"CMake build succeeded but {lib_path} is missing")
    return lib_path


_SUPPORTED_ARCHES = ("gfx938", "gfx936")


def parse_prebuilt_libs(raw: str) -> dict[str, Path]:
    """Parse `HCU_LA_PREBUILT_LIBS` entries of the form `gfx938=/path/a.so,gfx936=/path/b.so`."""
    mapping: dict[str, Path] = {}
    for item in raw.split(","):
        entry = item.strip()
        if not entry:
            continue
        if "=" not in entry:
            raise ValueError(f"Invalid HCU_LA_PREBUILT_LIBS entry (expected arch=path): '{entry}'")
        arch_raw, path_raw = entry.split("=", 1)
        arch = arch_raw.strip().lower()
        if arch in ("938", "936"):
            arch = f"gfx{arch}"
        if arch not in _SUPPORTED_ARCHES:
            raise ValueError(f"Unsupported architecture '{arch_raw}' in HCU_LA_PREBUILT_LIBS (expected {_SUPPORTED_ARCHES})")
        if arch in mapping:
            raise ValueError(f"Duplicate architecture '{arch}' in HCU_LA_PREBUILT_LIBS")
        path = Path(path_raw.strip()).expanduser().resolve()
        mapping[arch] = path
    if not mapping:
        raise ValueError("HCU_LA_PREBUILT_LIBS is set but contains no entries")
    return mapping


class BuildPyWithLib(_build_py):
    def run(self) -> None:
        super().run()
        pkg_out = Path(self.build_lib) / "hcu_linear_attn"
        lib_dir = pkg_out / "lib"
        inc_dir = pkg_out / "include"
        lib_dir.mkdir(parents=True, exist_ok=True)
        inc_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(ROOT / "include" / "hcu_la_c_api.h", inc_dir / "hcu_la_c_api.h")

        prebuilt_multi = os.environ.get("HCU_LA_PREBUILT_LIBS", "").strip()
        prebuilt = os.environ.get("HCU_LA_PREBUILT_LIB", "").strip()
        if prebuilt_multi and prebuilt:
            raise ValueError("Set either HCU_LA_PREBUILT_LIBS or HCU_LA_PREBUILT_LIB, not both")

        if prebuilt_multi:
            for arch, src_lib in parse_prebuilt_libs(prebuilt_multi).items():
                if not src_lib.is_file():
                    raise FileNotFoundError(f"Prebuilt library for {arch} not found: {src_lib}")
                arch_dir = lib_dir / arch
                arch_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_lib, arch_dir / "libhcu_linear_attn.so")
        elif prebuilt:
            src_lib = Path(prebuilt).expanduser().resolve()
            if not src_lib.is_file():
                raise FileNotFoundError(f"Prebuilt library not found: {src_lib}")
            shutil.copy2(src_lib, lib_dir / "libhcu_linear_attn.so")
        else:
            with tempfile.TemporaryDirectory(prefix="hcu_la_wheel_build_") as tmp:
                built = _build_lib_with_cmake(Path(tmp))
                shutil.copy2(built, lib_dir / "libhcu_linear_attn.so")

        build_info = os.environ.get("HCU_LA_BUILD_INFO", "").strip()
        if build_info:
            info_path = Path(build_info).expanduser().resolve()
            if info_path.is_file():
                shutil.copy2(info_path, lib_dir / "BUILD_INFO.txt")


cmdclass = {"build_py": BuildPyWithLib}

if _bdist_wheel is not None:
    class BdistWheelPlatform(_bdist_wheel):
        def finalize_options(self) -> None:
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self):
            return ("py3", "none", "linux_x86_64")

    cmdclass["bdist_wheel"] = BdistWheelPlatform


if __name__ == "__main__":
    setup(
        name="hcu-linear-attention",
        version=_package_version(),
        description="HCU Linear Attention (gfx936/gfx938) native BF16 GDN, KDA, Mamba-2, GDP & GDN-2 operator library (C11 ABI + PyTorch/FLA/SGLang)",
        long_description=(ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").is_file() else "",
        long_description_content_type="text/markdown",
        license="Apache-2.0",
        python_requires=">=3.8",
        package_dir={"": "python"},
        packages=find_packages(where="python"),
        include_package_data=False,
        cmdclass=cmdclass,
    )
