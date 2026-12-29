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
                assert torch.equal(static_nres.cpu().view(torch.int16), ref_nres.cpu().view(torch.int16)), (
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
                assert torch.count_nonzero(static_nres.cpu().view(torch.int16)).item() == 0, (
                    f"W4A4 B={B} act_dp={act_dp} rank={rank}: idle rank next_res not zeroed"
                )
            assert torch.isfinite(static_ag.cpu()).all().item(), (
                f"W4A4 B={B} act_dp={act_dp} rank={rank}: non-finite exit AG output"
            )
            peer_chk = torch.empty((4 * B, H), dtype=torch.bfloat16, device="npu")
            dist.all_gather_into_tensor(peer_chk, static_ag, group=tp2_group)
            stream.synchronize()
            p_cpu = peer_chk.cpu()
            assert torch.equal(p_cpu[: 2 * B].view(torch.int16), p_cpu[2 * B :].view(torch.int16)), (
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
        assert torch.equal(g_out.cpu().view(torch.int16), ref_out.cpu().view(torch.int16)), f"{label} rank={rank} mismatch"
        del graph

    pool_mib = round(pool.allocated_bytes / (1024.0 * 1024.0), 1)
    pool.close()
    dist.barrier()
    return {"w4a8_384e_and_128e_passed": True, "shared_pool_allocated_mib": pool_mib}


def _npu_qmm_mxfp8(x_bf16: torch.Tensor, w_nk: torch.Tensor, s_nk32_u8: torch.Tensor) -> torch.Tensor:
    n_dim, k32 = s_nk32_u8.shape
    x_q, x_sf = torch_npu.npu_dynamic_mx_quant(x_bf16, dst_type=torch.float8_e4m3fn)
    w_kn = w_nk.transpose(0, 1).contiguous()
    s_t = s_nk32_u8.reshape(n_dim, k32 // 2, 2).transpose(0, 1).contiguous()
    return torch_npu.npu_quant_matmul(
        x_q,
        w_kn,
        s_t,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=x_sf,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[1, 1, 32],
    )


def verify_w8a8_256e_and_coexistence_suite(rank: int, ub4_group, tp2_group, store, stream) -> dict:
    H, I, E_LOC, E_ALL = 6144, 2048, 16, 256
    pool = rmm.SharedRailWorkspace(
        rank, ub4_group, dist.PrefixStore("oss_mixed_w4_w8_pool", store), total_bytes=512 * 1024 * 1024
    )
    rail_w4 = rmm.RailAsync2LevelBuffer.for_w4a4_256e_top8(
        rank, 64, ub4_group, store, ep_size=16, return_mode="int8_group64", num_shared_experts=1, shared_pool=pool
    )
    rail_w8 = rmm.RailAsync2LevelBuffer.for_w8a8_256e_top8(
        rank, 64, ub4_group, store, ep_size=16, return_mode="int8_group64", num_shared_experts=1, shared_pool=pool
    )
    rail_w4.ensure_precompiled(precise=True)
    rail_w8.ensure_precompiled(precise=True)
    coexist_pool_mib = round(pool.allocated_bytes / (1024.0 * 1024.0), 1)
    assert coexist_pool_mib <= 512.0, f"Expected W4A4+W8A8 pool <= 512 MiB, got {coexist_pool_mib} MiB"

    g = torch.Generator().manual_seed(808000 + rank * 101)
    w4_13 = torch.randint(0, 256, (E_LOC, 2 * I, H // 2), generator=g, dtype=torch.int32).to(torch.uint8).npu()
    w4_13s = torch.randint(124, 128, (E_LOC, 2 * I, H // 32), generator=g, dtype=torch.int32).to(torch.uint8).npu()
    w4_2 = torch.randint(0, 256, (E_LOC, H, I // 2), generator=g, dtype=torch.int32).to(torch.uint8).npu()
    w4_2s = torch.randint(124, 128, (E_LOC, H, I // 32), generator=g, dtype=torch.int32).to(torch.uint8).npu()
    routed_w4 = rmm.pack_w4a4_routed_weights(w4_13, w4_13s.view(torch.int16), w4_2, w4_2s.view(torch.int16))

    # Sample valid finite FP8 E4M3FN codes (magnitude 0..110 + sign bit -> zero NaNs)
    def _rand_fp8(shape: tuple[int, ...]) -> torch.Tensor:
        mag = torch.randint(0, 110, shape, generator=g, dtype=torch.int32)
        sgn = torch.randint(0, 2, shape, generator=g, dtype=torch.int32) * 0x80
        return (mag | sgn).to(torch.uint8).view(torch.float8_e4m3fn).npu()

    w8_13 = _rand_fp8((E_LOC, 2 * I, H))
    w8_13s = torch.randint(120, 124, (E_LOC, 2 * I, H // 32), generator=g, dtype=torch.int32).to(torch.uint8).npu()
    w8_2 = _rand_fp8((E_LOC, H, I))
    w8_2s = torch.randint(120, 124, (E_LOC, H, I // 32), generator=g, dtype=torch.int32).to(torch.uint8).npu()
    routed_w8 = rmm.pack_w8a8_routed_weights(w8_13, w8_13s, w8_2, w8_2s)

    sh_g = _rand_fp8((I, H))
    sh_gs = torch.full((I, H // 32), 121, dtype=torch.uint8, device="npu")
    sh_u = _rand_fp8((I, H))
    sh_us = torch.full((I, H // 32), 121, dtype=torch.uint8, device="npu")
    sh_d = _rand_fp8((H, I))
    sh_ds = torch.full((H, I // 32), 121, dtype=torch.uint8, device="npu")
    sh_w = rmm.pack_w8a8_shared_weights(sh_g, sh_gs, sh_u, sh_us, sh_d, sh_ds)

    # 1. Independent multi-op `torch_npu.npu_quant_matmul` numerical oracle check (including M=256 > 128 hotspot!)
    oracle_cosines: dict[str, float] = {}
    for case_tag, B, force_hot0 in (("uniform_B4", 4, False), ("hotspot_M256_B16", 16, True)):
        gx = torch.Generator().manual_seed(950888 + B * 37 + rank)
        x_loc = (torch.randn((B, H), generator=gx, dtype=torch.float32) * 0.35).bfloat16().npu()
        ids_loc = torch.empty((B, 8), dtype=torch.int32, device="npu")
        for r in range(B):
            perm = torch.randperm(E_ALL, generator=gx)[:8].to(torch.int32)
            if force_hot0:
                perm[0] = 0 if 0 not in perm else perm[0]
                if perm[0] != 0:
                    idx0 = int((perm == 0).nonzero(as_tuple=False)[0].item())
                    perm[idx0] = perm[0]
                    perm[0] = 0
            ids_loc[r] = perm.npu()
        gates_f = torch.rand((B, 8), generator=gx, dtype=torch.float32) + 0.1
        gates_f = (gates_f / gates_f.sum(dim=-1, keepdim=True)) * 2.5
        gates_loc = gates_f.npu()

        out_rail = torch.empty((B, H), dtype=torch.bfloat16, device="npu")
        rail_w8.run_direct(
            routed_w8, x_loc, None, ids_loc, gates_loc, out_rail,
            precise=True, shared_weights=sh_w, runtime_rows=B,
        )
        stream.synchronize()

        # Gather all 16 ranks' tokens & routes over Gloo (CPU), compute local 16 experts via `npu_quant_matmul`, and reduce
        all_x_cpu = torch.empty((16 * B, H), dtype=torch.bfloat16)
        all_ids_cpu = torch.empty((16 * B, 8), dtype=torch.int32)
        all_gates_cpu = torch.empty((16 * B, 8), dtype=torch.float32)
        dist.all_gather_into_tensor(all_x_cpu, x_loc.cpu())
        dist.all_gather_into_tensor(all_ids_cpu, ids_loc.cpu())
        dist.all_gather_into_tensor(all_gates_cpu, gates_loc.cpu())
        all_x = all_x_cpu.npu()
        all_ids = all_ids_cpu.npu()
        all_gates = all_gates_cpu.npu()
        stream.synchronize()

        partial_f32 = torch.zeros((16 * B, H), dtype=torch.float32, device="npu")
        e_base = rank * E_LOC
        for le in range(E_LOC):
            ge = e_base + le
            hit_mask = all_ids == ge
            if not bool(hit_mask.any().item()):
                continue
            tok_idx, slot_idx = hit_mask.nonzero(as_tuple=True)
            x_e = all_x.index_select(0, tok_idx)
            gu_bf16 = _npu_qmm_mxfp8(x_e, w8_13[le], w8_13s[le])
            g_f = gu_bf16[:, :I].float()
            u_f = gu_bf16[:, I:].float()
            sw_bf16 = (torch.nn.functional.silu(g_f) * u_f).to(torch.bfloat16)
            y_bf16 = _npu_qmm_mxfp8(sw_bf16, w8_2[le], w8_2s[le])
            w_scale = all_gates[tok_idx, slot_idx].unsqueeze(-1)
            partial_f32.index_add_(0, tok_idx, y_bf16.float() * w_scale)
        stream.synchronize()
        partial_cpu = partial_f32.cpu()
        dist.all_reduce(partial_cpu, op=dist.ReduceOp.SUM)
        partial_f32 = partial_cpu.npu()

        sh_gu = torch.cat([_npu_qmm_mxfp8(x_loc, sh_g, sh_gs), _npu_qmm_mxfp8(x_loc, sh_u, sh_us)], dim=-1)
        sh_sw = (torch.nn.functional.silu(sh_gu[:, :I].float()) * sh_gu[:, I:].float()).to(torch.bfloat16)
        sh_y = _npu_qmm_mxfp8(sh_sw, sh_d, sh_ds)
        ref_oracle = (partial_f32[rank * B : (rank + 1) * B] + sh_y.float()).to(torch.bfloat16)
        stream.synchronize()

        a = out_rail.float().flatten()
        b = ref_oracle.float().flatten()
        cos = float(torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
        assert cos > 0.9995, f"W8A8 oracle {case_tag} rank={rank} cosine={cos} <= 0.9995"
        cv = torch.tensor([cos], dtype=torch.float64)
        dist.all_reduce(cv, op=dist.ReduceOp.MIN)
        oracle_cosines[case_tag] = round(float(cv.item()), 6)

    # 2. Mixed W4A4 Target + W8A8 Draft back-to-back in ONE `NPUGraph` sharing `pool` + dynamic Idle-DP + latency bench
    gc = torch.Generator().manual_seed(889900)
    rms_w = (torch.rand((H,), generator=gc, dtype=torch.float32) * 0.5 + 0.75).bfloat16().npu()
    next_rms_w = (torch.rand((H,), generator=gc, dtype=torch.float32) * 0.5 + 0.75).bfloat16().npu()
    gate_w = (torch.randn((E_ALL, H), generator=gc, dtype=torch.float32) * 0.05).bfloat16().npu()
    gate_b = (torch.randn((E_ALL,), generator=gc, dtype=torch.float32) * 0.01).npu()

    persistent_mask = torch.ones((64,), dtype=torch.uint8, device="npu")
    rmm.clear_registries()
    next_norm_id = rmm.register_next_layernorm(next_rms_w, eps=1e-5)
    mod_w4 = rmm.RailMegaMoESublayer(
        rmm.RegisteredSublayer(
            buffer=rail_w4, routed_weights=routed_w4, shared_weights=sh_w,
            rms_weight=rms_w, rms_eps=1e-5, gate_weight=gate_w, gate_bias=gate_b,
            scoring_func="sigmoid", renormalize=True, routed_scaling_factor=2.5,
            shared_is_fp8=True, fuse_exit_residual=True, skip_idle_local=True,
            persistent_active_mask=persistent_mask,
        ),
        next_norm_id=next_norm_id,
    )
    mod_w8 = rmm.RailMegaMoESublayer(
        rmm.RegisteredSublayer(
            buffer=rail_w8, routed_weights=routed_w8, shared_weights=sh_w,
            rms_weight=rms_w, rms_eps=1e-5, gate_weight=gate_w, gate_bias=gate_b,
            scoring_func="sigmoid", renormalize=True, routed_scaling_factor=2.5,
            shared_is_fp8=True, fuse_exit_residual=True, skip_idle_local=True,
            persistent_active_mask=persistent_mask,
        ),
        next_norm_id=next_norm_id,
    )

    latencies_us: dict[str, float] = {}
    for B in (1, 2, 4, 8, 16, 32, 64):
        gx = torch.Generator().manual_seed(98000 + B * 137 + rank)
        x_shard = (torch.randn((B, H), generator=gx, dtype=torch.float32) * 0.35).bfloat16().npu()
        res_in = (torch.randn((B, H), generator=gx, dtype=torch.float32) * 0.25).bfloat16().npu()

        persistent_mask.fill_(1)
        ref_nres8 = torch.empty((B, H), dtype=torch.bfloat16, device="npu")
        ref_mid8 = torch.empty((B, H), dtype=torch.bfloat16, device="npu")
        rail_w8.run_sublayer_direct(
            routed_w8, x_shard, ref_nres8, precise=True, shared_weights=sh_w,
            rms_weight=rms_w, rms_eps=1e-5, residual_in=res_in, residual_out=ref_mid8,
            gate_weight=gate_w, gate_bias=gate_b, scoring_func="sigmoid",
            renormalize=True, routed_scaling_factor=2.5, exit_residual=ref_mid8,
            shared_is_fp8=True, active_mask=persistent_mask[:B], runtime_rows=B,
            skip_idle_local=False,
        )
        stream.synchronize()
        exp_norm8 = _rms_norm_ieee(ref_nres8, next_rms_w, 1e-5)
        exp_ag8 = torch.empty((2 * B, H), dtype=torch.bfloat16, device="npu")
        dist.all_gather_into_tensor(exp_ag8, exp_norm8, group=tp2_group)
        stream.synchronize()

        static_ag4 = torch.empty((2 * B, H), dtype=torch.bfloat16, device="npu")
        static_ag8 = torch.empty((2 * B, H), dtype=torch.bfloat16, device="npu")
        static_nres8 = torch.empty((B, H), dtype=torch.bfloat16, device="npu")
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            ag4, _ = mod_w4(x_shard, res_in)
            ag8, nres8 = mod_w8(x_shard, res_in)
            static_ag4.copy_(ag4)
            static_ag8.copy_(ag8)
            static_nres8.copy_(nres8)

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
            static_ag4.fill_(float("nan"))
            static_ag8.fill_(float("nan"))
            static_nres8.fill_(float("nan"))
            graph.replay()
            stream.synchronize()
            dist.barrier()
            if act_dp == 8:
                assert torch.equal(static_nres8.cpu().view(torch.int16), ref_nres8.cpu().view(torch.int16)), (
                    f"W8A8 B={B} rank={rank}: next_res bit mismatch"
                )
                ulp = int(
                    (static_ag8.cpu().view(torch.int16).to(torch.int32) - exp_ag8.cpu().view(torch.int16).to(torch.int32))
                    .abs()
                    .max()
                    .item()
                )
                assert ulp <= 1, f"W8A8 B={B} rank={rank}: exit AG ULP={ulp} > 1"
            if is_idle:
                assert torch.count_nonzero(static_nres8.cpu().view(torch.int16)).item() == 0, (
                    f"W8A8 B={B} act_dp={act_dp} rank={rank}: idle rank next_res not zeroed"
                )
            assert torch.isfinite(static_ag4.cpu()).all().item() and torch.isfinite(static_ag8.cpu()).all().item(), (
                f"Mixed W4+W8 B={B} act_dp={act_dp} rank={rank}: non-finite exit AG output"
            )
        del graph

        if B in (1, 2, 4, 8, 16):
            for act_dp, c_tag in (((1, "C1_Idle7DP"), (8, "C8_FullDP")) if B == 2 else ((8, f"B{B}_FullDP"),)):
                if (rank // 2) >= act_dp:
                    persistent_mask.zero_()
                else:
                    persistent_mask.fill_(1)
                g_bench = torch.npu.NPUGraph()
                with torch.npu.graph(g_bench, stream=stream):
                    for _ in range(10):
                        mod_w8(x_shard, res_in)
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
                latencies_us[f"W8A8_256e_Top8_SublayerAG_{c_tag}"] = round(float(tv.item()), 2)
                del g_bench

    pool.close()
    dist.barrier()
    return {
        "w8a8_256e_and_w4a4_coexistence_passed": True,
        "coexistence_pool_allocated_mib": coexist_pool_mib,
        "npu_qmm_oracle_min_cosine": oracle_cosines,
        "latencies_us": latencies_us,
    }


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
    r_w8a8 = verify_w8a8_256e_and_coexistence_suite(rank, ub4_group, tp2_group, store, stream)

    summary = {
        "package": "rail-megamoe",
        "version": rmm.__version__,
        "kernel_revision": rmm.get_kernel_revision(),
        "all_passed": True,
        "w4a4_256e_top8": r_w4a4,
        "w4a8_384e_top6_and_128e_top3": r_w4a8,
        "w8a8_256e_top8_and_coexistence": r_w8a8,
    }
    if rank == 0:
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
