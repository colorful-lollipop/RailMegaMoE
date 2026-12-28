#!/usr/bin/env python3
"""16-NPU Low-to-High Concurrency Benchmark for `rail_megamoe` (`W4A4+W8A8` & `W4A8+W8A8`).

Usage:
    torchrun --nnodes=1 --nproc-per-node=16 benchmarks/bench_ep16_sublayer.py
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
import torch_npu

import rail_megamoe as rmm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    store = dist.distributed_c10d._get_default_store()

    ub4_group = None
    for first in range(0, 16, 4):
        members = list(range(first, first + 4))
        g = dist.new_group(members, backend="hccl", timeout=timedelta(seconds=180))
        if rank in members:
            ub4_group = g

    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, vector_num=56, cube_num=28)
    torch.npu.set_stream(stream)

    H, I, E_LOC, E_ALL = 6144, 2048, 16, 256
    pool = rmm.SharedRailWorkspace(rank, ub4_group, store, total_bytes=512 * 1024 * 1024)
    rail = rmm.RailAsync2LevelBuffer.for_w4a4_256e_top8(
        rank, 64, ub4_group, store, ep_size=16, return_mode="int8_group64", num_shared_experts=1, shared_pool=pool
    )
    rail.ensure_precompiled(precise=True)

    g = torch.Generator().manual_seed(2026 + rank * 37)
    w13_q = torch.randint(0, 256, (E_LOC, 2 * I, H // 2), generator=g, dtype=torch.int32).to(torch.uint8).npu()
    w13_s = torch.randint(124, 129, (E_LOC, 2 * I, H // 32), generator=g, dtype=torch.int32).to(torch.uint8).npu()
    w2_q = torch.randint(0, 256, (E_LOC, H, I // 2), generator=g, dtype=torch.int32).to(torch.uint8).npu()
    w2_s = torch.randint(124, 129, (E_LOC, H, I // 32), generator=g, dtype=torch.int32).to(torch.uint8).npu()
    routed_w = rmm.pack_w4a4_routed_weights(w13_q, w13_s.view(torch.int16), w2_q, w2_s.view(torch.int16))

    sh_g = torch.randint(0, 120, (I, H), generator=g, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).npu()
    sh_gs = torch.full((I, H // 32), 125, dtype=torch.uint8, device="npu")
    sh_u = torch.randint(0, 120, (I, H), generator=g, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).npu()
    sh_us = torch.full((I, H // 32), 125, dtype=torch.uint8, device="npu")
    sh_d = torch.randint(0, 120, (H, I), generator=g, dtype=torch.int32).to(torch.int8).view(torch.float8_e4m3fn).npu()
    sh_ds = torch.full((H, I // 32), 125, dtype=torch.uint8, device="npu")
    sh_w = rmm.pack_w8a8_shared_weights(sh_g, sh_gs, sh_u, sh_us, sh_d, sh_ds)

    gc = torch.Generator().manual_seed(9999)
    rms_w = (torch.rand((H,), generator=gc, dtype=torch.float32) * 0.5 + 0.75).bfloat16().npu()
    next_rms_w = (torch.rand((H,), generator=gc, dtype=torch.float32) * 0.5 + 0.75).bfloat16().npu()
    gate_w = (torch.randn((E_ALL, H), generator=gc, dtype=torch.float32) * 0.05).bfloat16().npu()
    gate_b = (torch.randn((E_ALL,), generator=gc, dtype=torch.float32) * 0.01).npu()
    mask = torch.ones((64,), dtype=torch.uint8, device="npu")

    results = {}
    for label, B, act_dp in (
        ("C1_B2_7idleDP", 2, 1),
        ("C2_B2_6idleDP", 2, 2),
        ("C4_B2_4idleDP", 2, 4),
        ("C8_B2_all8DP", 2, 8),
        ("C16_B4_all8DP", 4, 8),
        ("C32_B8_all8DP", 8, 8),
        ("C64_B16_all8DP", 16, 8),
        ("B32_all8DP", 32, 8),
        ("B64_all8DP", 64, 8),
    ):
        x = (torch.randn((B, H), dtype=torch.float32) * 0.3).bfloat16().npu()
        res = (torch.randn((B, H), dtype=torch.float32) * 0.2).bfloat16().npu()
        mid = torch.empty_like(res)
        nres = torch.empty_like(res)
        nag = torch.empty((2 * B, H), dtype=torch.bfloat16, device="npu")
        if (rank // 2) >= act_dp:
            mask.zero_()
        else:
            mask.fill_(1)

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            for _ in range(10):
                rail.run_sublayer_direct(
                    routed_w, x, nres, precise=True, shared_weights=sh_w,
                    rms_weight=rms_w, rms_eps=1e-5, residual_in=res, residual_out=mid,
                    gate_weight=gate_w, gate_bias=gate_b, scoring_func="sigmoid",
                    renormalize=True, routed_scaling_factor=2.5, exit_residual=mid,
                    shared_is_fp8=True, active_mask=mask[:B], runtime_rows=B,
                    next_rms_weight=next_rms_w, next_rms_eps=1e-5, next_ag_out=nag,
                    tp2_local_rows=B, skip_idle_local=True,
                )
        for _ in range(4):
            graph.replay()
        stream.synchronize()
        dist.barrier()

        ev0 = torch.npu.Event(enable_timing=True)
        ev1 = torch.npu.Event(enable_timing=True)
        ev0.record(stream)
        reps = max(1, args.iters // 10)
        for _ in range(reps):
            graph.replay()
        ev1.record(stream)
        stream.synchronize()
        dist.barrier()
        del graph

        us = (ev0.elapsed_time(ev1) * 1000.0) / (reps * 10.0)
        tv = torch.tensor([us], dtype=torch.float64)
        dist.all_reduce(tv, op=dist.ReduceOp.MAX)
        results[label] = {"rows_per_card": B, "active_dp": act_dp, "latency_us": round(float(tv.item()), 2)}

    pool.close()
    dist.barrier()
    if rank == 0:
        out = {"revision": rmm.get_kernel_revision(), "w4a4_256e_sublayer_ag": results}
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out, indent=2), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
