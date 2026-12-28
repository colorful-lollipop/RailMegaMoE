from __future__ import annotations

import glob
import os
from pathlib import Path
import setuptools


CURRENT_DIR = Path(__file__).resolve().parent
SKIP_EXT_BUILD = os.getenv("RAIL_MEGAMOE_SKIP_EXT_BUILD", "0") == "1"


def discover_ascend_home() -> str:
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        cand = os.environ.get(env_key, "")
        if cand and os.path.isdir(os.path.join(cand, "include")):
            return cand
    for pattern in ("/usr/local/Ascend/cann-*", "/usr/local/Ascend/ascend-toolkit/latest"):
        for path in sorted(glob.glob(pattern), reverse=True):
            if os.path.isdir(os.path.join(path, "include")):
                return path
    raise RuntimeError(
        "Cannot locate CANN toolkit include directory. Set ASCEND_HOME_PATH (requires CANN 9.2.0+), "
        "or set RAIL_MEGAMOE_SKIP_EXT_BUILD=1 for pure-Python packaging."
    )


def build_ext_modules():
    if SKIP_EXT_BUILD:
        return [], {}

    import torch
    import torch_npu
    from torch.utils.cpp_extension import BuildExtension, CppExtension

    ascend_home = discover_ascend_home()
    torch_dir = os.path.dirname(torch.__file__)
    torch_npu_dir = os.path.dirname(torch_npu.__file__)
    cxx11_abi = int(bool(torch.compiled_with_cxx11_abi()))

    include_dirs = [
        str(CURRENT_DIR / "rail_megamoe" / "include"),
        str(CURRENT_DIR / "csrc"),
        str(CURRENT_DIR / "third-party" / "deep-jit" / "include"),
        str(CURRENT_DIR / "third-party" / "magic_enum" / "include"),
        os.path.join(ascend_home, "include"),
        os.path.join(torch_npu_dir, "include"),
        os.path.join(torch_npu_dir, "include", "third_party", "acl", "inc"),
        os.path.join(torch_npu_dir, "include", "third_party", "hccl", "inc"),
    ]
    library_dirs = [
        os.path.join(ascend_home, "lib64"),
        os.path.join(torch_npu_dir, "lib"),
        os.path.join(torch_dir, "lib"),
    ]
    libraries = ["ascendcl", "hccl", "hccl_fwk", "hcomm", "torch_npu", "dl"]
    cxx_flags = [
        "-std=c++20",
        "-O3",
        "-g0",
        "-fPIC",
        "-fvisibility=hidden",
        "-DFMT_HEADER_ONLY",
        "-Wno-psabi",
        f"-D_GLIBCXX_USE_CXX11_ABI={cxx11_abi}",
    ]
    rpath = ":".join(library_dirs)
    link_flags = [
        "-Wl,-Bsymbolic-functions",
        f"-Wl,-rpath,{rpath}",
    ]

    ext = CppExtension(
        name="rail_megamoe._C",
        sources=["csrc/python_api.cpp"],
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        libraries=libraries,
        extra_compile_args=cxx_flags,
        extra_link_args=link_flags,
    )
    return [ext], {"build_ext": BuildExtension.with_options(use_ninja=False)}


ext_modules, cmdclass = build_ext_modules()

setuptools.setup(
    name="rail-megamoe",
    version="0.1.0",
    packages=setuptools.find_packages(include=["rail_megamoe", "rail_megamoe.*"]),
    package_data={
        "rail_megamoe": [
            "include/deep_gemm/*.hpp",
            "include/deep_gemm/**/*.hpp",
        ],
    },
    include_package_data=True,
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    zip_safe=False,
)
