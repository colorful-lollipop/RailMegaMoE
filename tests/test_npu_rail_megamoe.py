#!/usr/bin/env python3
"""16-NPU End-to-End Bit-Exactness & NPUGraph Verification for `rail_megamoe`.

Usage (on a 16-NPU Ascend 950PR node after `pip install --no-build-isolation -e .`):
    torchrun --nnodes=1 --nproc-per-node=16 tests/test_npu_rail_megamoe.py --out-json npu_verify.json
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


def _rms_norm_ieee(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rstd = 1.0 / torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd).mul(gamma.float()).to(torch.bfloat16)


def verify_w4a4_256e_suite(rank: int, ub4_group, tp2_group, store, stream) -> dict:
    H, I, E_LOC, E_ALL = 6144, 2048, 16, 256
    pool = rmm.SharedRailWorkspace(
        rank, ub4_group, dist.PrefixStore("oss_w4a4_pool", store), total_bytes=512 * 1024 * 1024
    )
    rail = rmm.RailAsync2LevelBuffer.for_w4a4_256e_top8(
        rank, 64, ub4_group, store, ep_size=16, return_mode="int8_group64", num_shared_experts=1, shared_pool=pool
    )
    rail.ensure_precompiled(precise=True)

    g = torch.Generator().manual_seed(202612 + rank * 97)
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

    gc = torch.Generator().manual_seed(778899)
    rms_w = (torch.rand((H,), generator=gc, dtype=torch.float32) * 0.5 + 0.75).bfloat16().npu()
    next_rms_w = (torch.rand((H,), generator=gc, dtype=torch.float32) * 0.5 + 0.75).bfloat16().npu()
    gate_w = (torch.randn((E_ALL, H), generator=gc, dtype=torch.float32) * 0.05).bfloat16().npu()
    gate_b = (torch.randn((E_ALL,), generator=gc, dtype=torch.float32) * 0.01).npu()

    persistent_mask = torch.ones((64,), dtype=torch.uint8, device="npu")
    rmm.clear_registries()
    next_norm_id = rmm.register_next_layernorm(next_rms_w, eps=1e-5)
    mod = rmm.RailMegaMoESublayer(
        rmm.RegisteredSublayer(
            buffer=rail,
            routed_weights=routed_w,
            shared_weights=sh_w,
            rms_weight=rms_w,
            rms_eps=1e-5,
            gate_weight=gate_w,
            gate_bias=gate_b,
            scoring_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=2.5,
            shared_is_fp8=True,
            fuse_exit_residual=True,
            skip_idle_local=True,
            persistent_active_mask=persistent_mask,
        ),
        next_norm_id=next_norm_id,
    )

    latencies_us: dict[str, float] = {}
    for B in (2, 4, 8, 16, 32, 64):
        gx = torch.Generator().manual_seed(91000 + B * 131 + rank)
        x_shard = (torch.randn((B, H), generator=gx, dtype=torch.float32) * 0.35).bfloat16().npu()
        res_in = (torch.randn((B, H), generator=gx, dtype=torch.float32) * 0.25).bfloat16().npu()

        # Reference eager baseline (no exit AG, `skip_idle_local=False`)
        persistent_mask.fill_(1)
        ref_nres = torch.empty((B, H), dtype=torch.bfloat16, device="npu")
        ref_mid = torch.empty((B, H), dtype=torch.bfloat16, device="npu")
        rail.run_sublayer_direct(
            routed_w, x_shard, ref_nres, precise=True, shared_weights=sh_w,
            rms_weight=rms_w, rms_eps=1e-5, residual_in=res_in, residual_out=ref_mid,
            gate_weight=gate_w, gate_bias=gate_b, scoring_func="sigmoid",
            renormalize=True, routed_scaling_factor=2.5, exit_residual=ref_mid,
            shared_is_fp8=True, active_mask=persistent_mask[:B], runtime_rows=B,
            skip_idle_local=False,
        )
        stream.synchronize()
        exp_norm = _rms_norm_ieee(ref_nres, next_rms_w, 1e-5)
        exp_ag = torch.empty((2 * B, H), dtype=torch.bfloat16, device="npu")
        dist.all_gather_into_tensor(exp_ag, exp_norm, group=tp2_group)
        stream.synchronize()

        # Capture `RailMegaMoESublayer` (`torch.ops.rail_megamoe.sublayer_ag`) into `NPUGraph` and replay with dynamic idle DP!
        static_ag = torch.empty((2 * B, H), dtype=torch.bfloat16, device="npu")
        static_nres = torch.empty((B, H), dtype=torch.bfloat16, device="npu")
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            ag_out, nres_out = mod(x_shard, res_in)
            static_ag.copy_(ag_out)
            static_nres.copy_(nres_out)

        # Test full-active (8), partial-active idle DP (1, 4), asymmetric TP2 (TP0 active, TP1 all-padding idle: -1), and recovery (8)
        act_dps = (8, 1, 4, -1, 8) if B == 2 else (8,)
        for act_dp in act_dps:
            if act_dp == -1:
                is_idle = (rank // 2 >= 2) or ((rank & 1) == 1)
            else:
                is_idle = (rank // 2) >= act_dp
            if is_idle:
                persistent_mask.zero_()
            else:
                persistent_mask.fill_(1)
            # Pre-poison outputs with NaN to ensure idle ranks deterministically write exact zeros
            static_ag.fill_(float("nan"))
            static_nres.fill_(float("nan"))
            graph.replay()
            stream.synchronize()
            dist.barrier()
            if act_dp == 8:
                assert torch.equal(static_nres.cpu().view(torch.uint16), ref_nres.cpu().view(torch.uint16)), (
                    f"W4A4 B={B} rank={rank}: next_res bit mismatch"
                )
                ulp = int(
                    (static_ag.cpu().view(torch.int16).to(torch.int32) - exp_ag.cpu().view(torch.int16).to(torch.int32))
                    .abs()
                    .max()
                    .item()
                )
                assert ulp <= 1, f"W4A4 B={B} rank={rank}: exit AG ULP={ulp} > 1"
            if is_idle:
                assert torch.count_nonzero(static_nres.cpu().view(torch.uint16)).item() == 0, (
                    f"W4A4 B={B} act_dp={act_dp} rank={rank}: idle rank next_res not zeroed"
                )
            assert torch.isfinite(static_ag.cpu()).all().item(), (
                f"W4A4 B={B} act_dp={act_dp} rank={rank}: non-finite exit AG output"
            )
            peer_chk = torch.empty((4 * B, H), dtype=torch.bfloat16, device="npu")
            dist.all_gather_into_tensor(peer_chk, static_ag, group=tp2_group)
            stream.synchronize()
            p_cpu = peer_chk.cpu()
            assert torch.equal(p_cpu[: 2 * B].view(torch.uint16), p_cpu[2 * B :].view(torch.uint16)), (
                f"W4A4 B={B} act_dp={act_dp} rank={rank}: TP2 UB_MEM AG symmetry mismatch"
            )
        del graph

        # Timed 10-launch NPUGraph latency check for B in (2, 8, 16)
        if B in (2, 8, 16):
            persistent_mask.fill_(1)
            g_bench = torch.npu.NPUGraph()
            with torch.npu.graph(g_bench, stream=stream):
                for _ in range(10):
                    mod(x_shard, res_in)
            for _ in range(3):
                g_bench.replay()
            stream.synchronize()
            dist.barrier()
            ev0 = torch.npu.Event(enable_timing=True)
            ev1 = torch.npu.Event(enable_timing=True)
            ev0.record(stream)
            for _ in range(6):
                g_bench.replay()
            ev1.record(stream)
            stream.synchronize()
            dist.barrier()
            us = (ev0.elapsed_time(ev1) * 1000.0) / 60.0
            tv = torch.tensor([us], dtype=torch.float64)
            dist.all_reduce(tv, op=dist.ReduceOp.MAX)
            latencies_us[f"W4A4_256e_Top8_SublayerAG_B{B}"] = round(float(tv.item()), 2)
            del g_bench

    pool.close()
    dist.barrier()
    return {"w4a4_256e_passed": True, "latencies_us": latencies_us}


def verify_w4a8_384e_suite(rank: int, ub4_group, store, stream) -> dict:
    H, I = 5120, 2304
    pool = rmm.SharedRailWorkspace(
        rank, ub4_group, dist.PrefixStore("oss_w4a8_pool", store), total_bytes=512 * 1024 * 1024
    )
    buf_target = rmm.RailAsync2LevelBuffer.for_w4a8_384e_top6(
        rank, 48, ub4_group, store, slots_per_card=24, num_shared_experts=1, shared_pool=pool
    )
    buf_draft = rmm.RailAsync2LevelBuffer.for_w4a8_128e_top3(
        rank, 32, ub4_group, store, slots_per_card=8, num_shared_experts=1, shared_pool=pool
    )
    buf_target.ensure_precompiled(precise=True)
    buf_draft.ensure_precompiled(precise=True)

    for label, buf, slots, gate_e, B in (
        ("W4A8_384e_Top6_B6", buf_target, 24, 384, 6),
        ("W4A8_128e_Top3_B16", buf_draft, 8, 128, 16),
    ):
        g = torch.Generator().manual_seed(51200 + slots + rank * 71)
        w13_q = torch.randint(-120, 120, (slots, 2 * I, H // 2), generator=g, dtype=torch.int32).to(torch.int8).npu()
        w13_s = torch.full((slots, 2 * I, H // 32), 119, dtype=torch.uint8, device="npu")
        w2_q = torch.randint(-120, 120, (slots, H, I // 2), generator=g, dtype=torch.int32).to(torch.int8).npu()
        w2_s = torch.full((slots, H, I // 32), 119, dtype=torch.uint8, device="npu")
        routed_w = rmm.pack_w4a8_routed_weights(w13_q, w13_s, w2_q, w2_s)

        sh_g = torch.randint(0, 120, (I, H), generator=g, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).npu()
        sh_gs = torch.full((I // 32, H // 32), 125, dtype=torch.uint8, device="npu")
        sh_u = torch.randint(0, 120, (I, H), generator=g, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).npu()
        sh_us = torch.full((I // 32, H // 32), 125, dtype=torch.uint8, device="npu")
        sh_d = torch.randint(0, 120, (H, I), generator=g, dtype=torch.int32).to(torch.int8).view(torch.float8_e4m3fn).npu()
        sh_ds = torch.full((H // 32, I // 32), 125, dtype=torch.uint8, device="npu")
        sh_w = rmm.pack_w8a8_shared_weights(sh_g, sh_gs, sh_u, sh_us, sh_d, sh_ds)

        gc = torch.Generator().manual_seed(61200 + slots)
        rms_w = (torch.rand((H,), generator=gc, dtype=torch.float32) * 0.4 + 0.8).bfloat16().npu()
        gate_w = (torch.randn((gate_e, H), generator=gc, dtype=torch.float32) * 0.05).bfloat16().npu()
        gate_b = (torch.randn((gate_e,), generator=gc, dtype=torch.float32) * 0.01).npu()

        x = (torch.randn((B, H), generator=g, dtype=torch.float32) * 0.3).bfloat16().npu()
        res = (torch.randn((B, H), generator=g, dtype=torch.float32) * 0.2).bfloat16().npu()
        ref_out = torch.empty_like(x)
        ref_mid = torch.empty_like(res)
        buf.run_sublayer_direct(
            routed_w, x, ref_out, precise=True, shared_weights=sh_w,
            rms_weight=rms_w, rms_eps=1e-20, residual_in=res, residual_out=ref_mid,
            gate_weight=gate_w, gate_bias=gate_b, scoring_func="sqrtsoftplus",
            renormalize=True, routed_scaling_factor=1.5, exit_residual=ref_mid,
            runtime_rows=B,
        )
        stream.synchronize()

        g_out = torch.empty_like(x)
        g_mid = torch.empty_like(res)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            buf.run_sublayer_direct(
                routed_w, x, g_out, precise=True, shared_weights=sh_w,
                rms_weight=rms_w, rms_eps=1e-20, residual_in=res, residual_out=g_mid,
                gate_weight=gate_w, gate_bias=gate_b, scoring_func="sqrtsoftplus",
                renormalize=True, routed_scaling_factor=1.5, exit_residual=g_mid,
                runtime_rows=B,
            )
        for _ in range(4):
            graph.replay()
        stream.synchronize()
        dist.barrier()
        assert torch.equal(g_out.cpu().view(torch.uint16), ref_out.cpu().view(torch.uint16)), f"{label} rank={rank} mismatch"
        del graph

    pool_mib = round(pool.allocated_bytes / (1024.0 * 1024.0), 1)
    pool.close()
    dist.barrier()
    return {"w4a8_384e_and_128e_passed": True, "shared_pool_allocated_mib": pool_mib}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    assert world == 16, "test_npu_rail_megamoe.py requires 16 NPUs (EP16 = 4xUB4 + 3 Same-Lane IPC)"

    torch.npu.set_device(local_rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    store = dist.distributed_c10d._get_default_store()

    ub4_group = None
    for first in range(0, 16, 4):
        members = list(range(first, first + 4))
        g = dist.new_group(members, backend="hccl", timeout=timedelta(seconds=180))
        if rank in members:
            ub4_group = g
    tp2_group = None
    for first in range(0, 16, 2):
        members = list(range(first, first + 2))
        g = dist.new_group(members, backend="hccl", timeout=timedelta(seconds=180))
        if rank in members:
            tp2_group = g

    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, vector_num=56, cube_num=28)
    torch.npu.set_stream(stream)

    r_w4a4 = verify_w4a4_256e_suite(rank, ub4_group, tp2_group, store, stream)
    r_w4a8 = verify_w4a8_384e_suite(rank, ub4_group, store, stream)

    summary = {
        "package": "rail-megamoe",
        "version": rmm.__version__,
        "kernel_revision": rmm.get_kernel_revision(),
        "all_passed": True,
        "w4a4_256e_top8": r_w4a4,
        "w4a8_384e_top6_and_128e_top3": r_w4a8,
    }
    if rank == 0:
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
