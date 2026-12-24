# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Build a py3-none-linux_x86_64 wheel bundling libflash_qla.so and flash_qla_c_api.h."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py as _build_py

try:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    _bdist_wheel = None

ROOT = Path(__file__).resolve().parent
BASE_VERSION = "0.1.0"


def _package_version() -> str:
    local = os.environ.get("FLASH_QLA_LOCAL_VERSION", "").strip()
    return f"{BASE_VERSION}+{local}" if local else BASE_VERSION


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
        "-DBUILD_ASM=OFF",
        "-DBUILD_TESTS=OFF",
    ]
    clang_dir = os.environ.get("CLANG_TOOLCHAIN_DIR", "").strip()
    if clang_dir:
        cmake_args.append(f"-DCLANG_TOOLCHAIN_DIR={clang_dir}")
    subprocess.check_call(cmake_args)
    jobs = os.environ.get("FLASH_QLA_BUILD_JOBS", str(min(os.cpu_count() or 8, 32)))
    subprocess.check_call(["cmake", "--build", str(build_dir), "--target", "hcu_linear_attn_all", f"-j{jobs}"])
    lib_path = build_dir / "libhcu_linear_attn.so"
    if not lib_path.is_file():
        raise FileNotFoundError(f"CMake build succeeded but {lib_path} is missing")
    return lib_path


class BuildPyWithLib(_build_py):
    def run(self) -> None:
        super().run()
        pkg_out = Path(self.build_lib) / "flash_qla"
        lib_dir = pkg_out / "_lib"
        inc_dir = pkg_out / "_include"
        lib_dir.mkdir(parents=True, exist_ok=True)
        inc_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(ROOT / "include" / "compat" / "flash_qla_c_api.h", inc_dir / "flash_qla_c_api.h")
        if (ROOT / "include" / "hcu_la_c_api.h").is_file():
            shutil.copy2(ROOT / "include" / "hcu_la_c_api.h", inc_dir / "hcu_la_c_api.h")

        prebuilt = os.environ.get("FLASH_QLA_PREBUILT_LIB", "").strip() or os.environ.get("HCU_LA_PREBUILT_LIB", "").strip()
        if prebuilt:
            src_lib = Path(prebuilt).expanduser().resolve()
            if not src_lib.is_file():
                raise FileNotFoundError(f"Prebuilt library not found: {src_lib}")
            shutil.copy2(src_lib, lib_dir / "libflash_qla.so")
            shutil.copy2(src_lib, lib_dir / "libhcu_linear_attn.so")
        else:
            with tempfile.TemporaryDirectory(prefix="hcu_la_wheel_build_") as tmp:
                built = _build_lib_with_cmake(Path(tmp))
                shutil.copy2(built, lib_dir / "libflash_qla.so")
                shutil.copy2(built, lib_dir / "libhcu_linear_attn.so")

        build_info = os.environ.get("FLASH_QLA_BUILD_INFO", "").strip()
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


setup(
    name="flash-qla",
    version=_package_version(),
    description="HCU Linear Attention (gfx936/gfx938) native BF16 GDN & KDA operator library (ctypes + PyTorch Tensor wrapper)",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").is_file() else "",
    long_description_content_type="text/markdown",
    license="Apache-2.0",
    python_requires=">=3.8",
    package_dir={"": "python"},
    packages=find_packages(where="python"),
    include_package_data=False,
    cmdclass=cmdclass,
)
