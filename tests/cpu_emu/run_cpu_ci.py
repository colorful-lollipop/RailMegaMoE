#!/usr/bin/env python3
"""Zero-NPU CI runner for RailMegaMoE:
1. Compiles & executes the 16-thread C++20 bit-exact concurrency & NPUGraph emulator (`180` cases, `500M+` BF16 elements).
2. Optionally compiles all 17 Ascend 950PR (`dav-3510`) device ELF variants via CANN 9.2+ `bisheng` + `ld.lld`
   directly from `rail_megamoe/include/` and asserts `0` errors AND `0` compiler warnings!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


REPO_ROOT = Path(__file__).resolve().parents[2]
INC_DIR = REPO_ROOT / "rail_megamoe" / "include"
EMU_CPP = Path(__file__).resolve().parent / "emu_generic_megamoe.cpp"

# All 17 device ELF variants covering W4A8 (384e Top-6 + 128e Top-3 + hot replicas) and W4A4 (EP16/EP8/EP4, INT8 & BF16 return)
VARIANTS = [
    ("w4a8_ep16_b6_fast", 4, 96, 0, 24, 6, 5120, 2304, "kW4A8MXFP", "kInt8Group64", 0, 384),
    ("w4a8_ep16_b16_precise", 4, 96, 0, 64, 6, 5120, 2304, "kW4A8MXFP", "kInt8Group64", 1, 384),
    ("w4a8_ep16_b96_precise", 4, 96, 0, 384, 6, 5120, 2304, "kW4A8MXFP", "kInt8Group64", 1, 384),
    ("w4a8_ep16_b96_shared1", 4, 96, 1, 384, 6, 5120, 2304, "kW4A8MXFP", "kInt8Group64", 1, 384),
    ("w4a8_ep16_b96_slots25_replica", 4, 100, 1, 384, 6, 5120, 2304, "kW4A8MXFP", "kInt8Group64", 1, 384),
    ("w4a8_ep16_b96_slots26_replica", 4, 104, 1, 384, 6, 5120, 2304, "kW4A8MXFP", "kInt8Group64", 1, 384),
    ("w4a8_ep16_b96_slots28_mirror", 4, 112, 1, 384, 6, 5120, 2304, "kW4A8MXFP", "kInt8Group64", 1, 384),
    ("w4a8_ep16_draft128_top3_b80", 4, 32, 1, 320, 3, 5120, 2304, "kW4A8MXFP", "kInt8Group64", 1, 128),
    ("w4a4_ep16_b16_int8ret", 4, 64, 0, 64, 8, 6144, 2048, "kW4A4MXFP4", "kInt8Group64", 1, 256),
    ("w4a4_ep16_b64_int8ret", 4, 64, 0, 256, 8, 6144, 2048, "kW4A4MXFP4", "kInt8Group64", 1, 256),
    ("w4a4_ep16_b64_int8ret_shared1", 4, 64, 1, 256, 8, 6144, 2048, "kW4A4MXFP4", "kInt8Group64", 1, 256),
    ("w4a4_ep16_b64_bf16ret", 4, 64, 0, 256, 8, 6144, 2048, "kW4A4MXFP4", "kBf16Exact", 1, 256),
    ("w4a4_ep16_b64_bf16ret_shared1", 4, 64, 1, 256, 8, 6144, 2048, "kW4A4MXFP4", "kBf16Exact", 1, 256),
    ("w4a4_ep8_b64_int8ret", 2, 128, 0, 128, 8, 6144, 2048, "kW4A4MXFP4", "kInt8Group64", 1, 256),
    ("w4a4_ep8_b64_bf16ret", 2, 128, 0, 128, 8, 6144, 2048, "kW4A4MXFP4", "kBf16Exact", 1, 256),
    ("w4a4_ep4_b64_ubonly_shared1", 1, 256, 1, 64, 8, 6144, 2048, "kW4A4MXFP4", "kBf16Exact", 1, 256),
    ("w4a4_ep4_b128_ubonly", 1, 256, 0, 128, 8, 6144, 2048, "kW4A4MXFP4", "kBf16Exact", 1, 256),
    ("w8a8_ep16_b64_int8ret_shared1", 4, 64, 1, 256, 8, 6144, 2048, "kW8A8MXFP8", "kInt8Group64", 1, 256),
    ("w8a8_ep16_b64_bf16ret_shared1", 4, 64, 1, 256, 8, 6144, 2048, "kW8A8MXFP8", "kBf16Exact", 1, 256),
    ("w8a8_ep8_b64_int8ret", 2, 128, 0, 128, 8, 6144, 2048, "kW8A8MXFP8", "kInt8Group64", 1, 256),
    ("w8a8_ep4_b64_ubonly_shared1", 1, 256, 1, 64, 8, 6144, 2048, "kW8A8MXFP8", "kBf16Exact", 1, 256),
]


def compute_header_revision() -> str:
    digest = hashlib.sha256()
    for h in sorted(INC_DIR.rglob("*.hpp")):
        digest.update(h.relative_to(INC_DIR).as_posix().encode("utf-8"))
        digest.update(h.read_bytes())
    return digest.hexdigest()


def run_bisheng_17_variants(cann_home: Path, jobs: int = 4) -> dict:
    bisheng = cann_home / "bin" / "bisheng"
    linker = cann_home / "bin" / "ld.lld"
    assert bisheng.is_file() and linker.is_file(), f"Missing bisheng/ld.lld under {cann_home}/bin"

    adv_candidates = [
        cann_home / "asc" / "include" / "adv_api",
        cann_home / "x86_64-linux" / "asc" / "include" / "adv_api",
        cann_home / "aarch64-linux" / "asc" / "include" / "adv_api",
    ]
    adv_inc = next((p for p in adv_candidates if p.is_dir()), None)
    assert adv_inc is not None, f"Cannot locate asc/include/adv_api under {cann_home}"

    env = os.environ.copy()
    env["ASCEND_HOME_PATH"] = str(cann_home)
    env["PATH"] = f"{cann_home / 'bin'}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{cann_home / 'lib64'}:{cann_home / 'compiler/lib64'}:{env.get('LD_LIBRARY_PATH', '')}"

    ver_out = subprocess.check_output([str(bisheng), "--version"], env=env, text=True).strip()

    with tempfile.TemporaryDirectory(prefix="megamoe_bisheng_ci_") as tmp_s:
        tmp = Path(tmp_s)

        def _compile_one(spec: tuple) -> dict:
            (
                name,
                ndom,
                dom_exp,
                n_shared,
                max_tok,
                topk,
                hidden,
                inter,
                qmode,
                rmode,
                comp,
                gate_exp,
            ) = spec
            vdir = tmp / name
            vdir.mkdir(parents=True, exist_ok=True)
            src = vdir / "kernel.asc"
            obj = vdir / "kernel.o"
            elf = vdir / "kernel.elf"
            src.write_text(
                f"""#define DG_NUM_AI_CORES 28
#define EP16_COMPENSATED_SWIGLU {comp}
#define MEGAMOE_PROFILE_CYCLES 0
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(
        &deep_gemm::mega_moe::mega_moe_impl<
            4, {dom_exp}, {n_shared}, {max_tok}, {topk}, {hidden}, {inter},
            {ndom},
            deep_gemm::mega_moe::MoEQuantMode::{qmode},
            deep_gemm::mega_moe::RailReturnMode::{rmode},
            {gate_exp}>);
    (void)p;
}}
""",
                encoding="utf-8",
            )
            t0 = time.monotonic()
            c_cmd = [
                str(bisheng),
                "-O2",
                "--npu-arch=dav-3510",
                "--cce-aicore-only",
                "-mllvm",
                "-enable-hiipu-vf-loop-unroll",
                "-mllvm",
                "-cce-aicore-dcpreload-args=false",
                "--cce-disable-vf-stack-reserved-ubuf",
                f"-I{INC_DIR}",
                f"-I{adv_inc}",
                str(src),
                "-o",
                str(obj),
            ]
            c_res = subprocess.run(c_cmd, env=env, capture_output=True, text=True)
            if c_res.returncode != 0:
                raise RuntimeError(f"Bisheng compile failed for {name}:\n{c_res.stderr}")
            l_cmd = [
                str(linker),
                "-m",
                "aicorelinux",
                "-Ttext",
                "0",
                "--no-mmap-output-file",
                str(obj),
                "-o",
                str(elf),
            ]
            l_res = subprocess.run(l_cmd, env=env, capture_output=True, text=True)
            if l_res.returncode != 0:
                raise RuntimeError(f"ld.lld failed for {name}:\n{l_res.stderr}")
            dt = time.monotonic() - t0
            diag = (c_res.stderr or "").strip()
            sha = hashlib.sha256(elf.read_bytes()).hexdigest()
            return {
                "variant": name,
                "ep_size": 4 * ndom,
                "quant_mode": qmode,
                "return_mode": rmode,
                "binary_bytes": elf.stat().st_size,
                "binary_sha256": sha,
                "compile_seconds": round(dt, 3),
                "warning_text": diag,
                "has_warnings": bool(diag),
            }

        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            items = list(pool.map(_compile_one, VARIANTS))

    warn_variants = [it["variant"] for it in items if it["has_warnings"]]
    if warn_variants:
        first_w = next(it["warning_text"] for it in items if it["has_warnings"])
        raise RuntimeError(
            f"Expected 0 compiler warnings across all {len(VARIANTS)} ELFs, got warnings in {warn_variants}:\n{first_w}"
        )

    return {
        "header_count": len(list(INC_DIR.rglob("*.hpp"))),
        "revision_sha256": compute_header_revision(),
        "cann_home": str(cann_home),
        "bisheng_version": ver_out,
        "npu_arch": "dav-3510",
        "variants_compiled": len(items),
        "total_warnings": 0,
        "all_compiled_zero_warnings": True,
        "variants": items,
    }


def run_cpu_emulator(frames_bin: str | None, out_report: Path | None) -> dict:
    cxx = shutil.which("g++-13") or shutil.which("g++") or shutil.which("c++")
    assert cxx is not None, "No C++20 compiler found"
    with tempfile.TemporaryDirectory(prefix="megamoe_emu_ci_") as tmp_s:
        bin_path = Path(tmp_s) / "emu_generic_megamoe"
        rep_path = out_report if out_report is not None else (Path(tmp_s) / "emu_report.json")
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [cxx, "-std=c++20", "-O3", "-Wall", "-Wextra", "-Wno-unused-parameter", "-pthread", str(EMU_CPP), "-o", str(bin_path)],
            check=True,
        )
        cmd = [str(bin_path), "--report", str(rep_path)]
        if frames_bin:
            cmd.extend(["--frames-bin", frames_bin])
        subprocess.run(cmd, check=True)
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        assert rep["all_passed"] is True and rep["multirank_end_to_end"]["total_bit_mismatches"] == 0
        return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compile-cann", type=Path, default=None, help="Optional CANN 9.2+ home for 17-ELF 0-warning check")
    ap.add_argument("--compile-report", type=Path, default=None)
    ap.add_argument("--emu-report", type=Path, default=None)
    ap.add_argument("--frames-bin", type=str, default=None)
    ap.add_argument("--skip-emu", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    if args.compile_cann is not None:
        print(f"[CI 1/2] Compiling all {len(VARIANTS)} dav-3510 ELF variants with 0-warning gate via {args.compile_cann}...")
        comp_rep = run_bisheng_17_variants(args.compile_cann, jobs=args.jobs)
        if args.compile_report is not None:
            args.compile_report.parent.mkdir(parents=True, exist_ok=True)
            args.compile_report.write_text(json.dumps(comp_rep, indent=2) + "\n", encoding="utf-8")
        print(
            f"[CI 1/2] PASS: {comp_rep['variants_compiled']}/{len(VARIANTS)} ELFs compiled, "
            f"warnings={comp_rep['total_warnings']}, rev={comp_rep['revision_sha256']}"
        )

    if not args.skip_emu:
        print("[CI 2/2] Building and running 16-thread C++20 bit-exact concurrency emulator...")
        emu_rep = run_cpu_emulator(args.frames_bin, args.emu_report)
        e2e = emu_rep["multirank_end_to_end"]
        print(
            f"[CI 2/2] PASS: All {e2e['total_cases']} C++20 multirank concurrency & NPUGraph bit-exact suites passed "
            f"({e2e['total_bf16_output_elements_checked']:,} BF16 elements, {e2e['total_bit_mismatches']} mismatches)!"
        )


if __name__ == "__main__":
    main()
