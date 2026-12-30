#!/usr/bin/env python3
"""16-NPU Ascend 950PR Head-to-Head W8A8_MXFP8 Sublayer Benchmark (Single-Stream & Dual-Stream Overlap).

Compares RailMegaMoE native W8A8_MXFP8 single-kernel (`sublayer_ag` + `skip_idle_local=True`) against:
  1. hccl_ag_gmm_1stream      : 16-NPU HCCL AllGather/RS + W8A8 GroupedMatmul (Single-Stream)
  2. hccl_ag_gmm_2stream      : 16-NPU HCCL AllGather/RS + W8A8 GroupedMatmul (Dual-Stream SharedExpert Overlap)
  3. domain2l_hccl_ub4_1stream: 2-Level 4-NPU Island HCCL + CANN UB4 W8A8 MegaMoE (Single-Stream)
  4. domain2l_hccl_ub4_2stream: 2-Level 4-NPU Island HCCL + CANN UB4 W8A8 MegaMoE (Dual-Stream Overlap)
  5. ub4_single_island_2stream: 4-NPU Single UB4 Island CANN W8A8 MegaMoE (0 Cross-PCIe Lower-Bound Ref, Dual-Stream)
  6. rail_w8a8_single_kernel  : RailMegaMoE Native W8A8_MXFP8 Single-Kernel (Sublayer + UB2 TP2 AG + skip_idle_local)

All arms execute the exact same full sublayer boundary (`TP2 x DP8 x EP16`, `256e Top-8`, `H=6144, I=2048`):
  Entry AddRMSNorm -> Gate (256e Sigmoid + Bias Top-8, scale=2.5) -> W8A8 SharedExpert + W8A8 Routed MoE
  -> Exit AddRMSNorm -> Intra-UB2 TP2 AllGather ([B_local, 6144] -> [2 * B_local, 6144]),
captured inside NPUGraph (ACLGraph) and timed with 16-rank synchronized NPU hardware events.

Usage:
    torchrun --nnodes=1 --nproc-per-node=16 benchmarks/bench_w8a8_vs_hccl_multistream.py --out-json bench_w8a8.json
"""

from __future__ import annotations

import argparse
from importlib import import_module
import json
import math
import os
from pathlib import Path
import statistics
import torch
import torch.distributed as dist
import torch_npu

import rail_megamoe as rm

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

H = 6144
I = 2048
E_LOG = 256
E_DOM = 64
E_RANK = 16
K = 8
ACL_FORMAT_FRACTAL_NZ = 29
CANN_ACL_FLOAT8_E4M3FN = 24


def percentile(sorted_vals: list[float], p: float) -> float:
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(p * len(sorted_vals))) - 1))
    return float(sorted_vals[idx])


def summarize(samples: list[float]) -> dict[str, float]:
    s = sorted(float(x) for x in samples)
    return {
        "median_us": round(float(statistics.median(s)), 2),
        "p95_us": round(percentile(s, 0.95), 2),
        "mean_us": round(float(statistics.fmean(s)), 2),
        "min_us": round(float(s[0]), 2),
    }


def try_load_cann_mega_moe_ops():
    """Load CANN UB4 `mega_moe` ops directly from `cann_ops_transformer` if installed."""
    ops_module = import_module("cann_ops_transformer.ops")
    get_symm_buffer_for_mega_moe = ops_module.get_symm_buffer_for_mega_moe
    mega_moe = ops_module.mega_moe
    try:
        comm_context = import_module("cann_ops_transformer.ops.mc2.common.comm_context")
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "cann_ops_transformer.ops.mc2",
            "cann_ops_transformer.ops.mc2.common",
            "cann_ops_transformer.ops.mc2.common.comm_context",
        }:
            raise
        comm_context = import_module("cann_ops_transformer.ops.comm_context")
        comm_context.CommContextManager._ensure_loaded()
    else:
        comm_context.comm_context_op_builder.load()
    return get_symm_buffer_for_mega_moe, mega_moe


if triton is not None:

    @triton.jit
    def pack_domains_w8a8(
        Q, Scale, IDs, Weights, Active, Send,
        W: tl.constexpr, S: tl.constexpr, K: tl.constexpr, STRIDE: tl.constexpr,
        BW: tl.constexpr, BS: tl.constexpr, BK: tl.constexpr,
    ):
        row = tl.program_id(0)
        col = tl.arange(0, BW)
        sc = tl.arange(0, BS)
        slot = tl.arange(0, BK)
        active = tl.load(Active + row).to(tl.int1)
        ids = tl.load(IDs + row * K + slot, slot < K, other=-1)
        global_ids = tl.where(active, ids, -1)
        weights = tl.load(Weights + row * K + slot, slot < K, other=0.0)
        q = tl.load(Q + row * W + col, (col < W) & active, other=0)
        scale = tl.load(Scale + row * S + sc, (sc < S) & active, other=0)
        packet = Send + row * STRIDE
        tl.store(packet + col, q, col < W)
        tl.store(packet + W + sc, scale, sc < S)
        tl.store(packet + W + S + slot, global_ids, slot < K)
        tl.store(packet + W + S + K + slot, weights.to(tl.int32, bitcast=True), slot < K)

    @triton.jit
    def unpack_domains_w8a8(
        Recv, JoinedQ, JoinedS, JoinedID, JoinedWeight,
        M: tl.constexpr, W: tl.constexpr, S: tl.constexpr, K: tl.constexpr, STRIDE: tl.constexpr,
        E: tl.constexpr, LOCAL: tl.constexpr, BW: tl.constexpr, BS: tl.constexpr, BK: tl.constexpr,
    ):
        row = tl.program_id(0)
        peer = tl.program_id(1)
        packet = Recv + (peer * M + row) * STRIDE
        index = peer * M + row
        col = tl.arange(0, BW)
        sc = tl.arange(0, BS)
        slot = tl.arange(0, BK)
        ids = tl.load(packet + W + S + slot, slot < K, other=-1)
        weights = tl.load(packet + W + S + K + slot, slot < K, other=0)
        owned = (ids >= LOCAL * E) & (ids < (LOCAL + 1) * E)
        ids_loc = tl.where(owned, ids - LOCAL * E, -1)
        w_loc = tl.where(owned, weights, 0)
        routed = tl.sum(owned.to(tl.int32), 0) > 0
        q = tl.load(packet + col, (col < W) & routed, other=0)
        scale = tl.load(packet + W + sc, (sc < S) & routed, other=0)
        tl.store(JoinedQ + index * W + col, q, col < W)
        tl.store(JoinedS + index * S + sc, scale, sc < S)
        tl.store(JoinedID + index * K + slot, ids_loc, slot < K)
        tl.store(JoinedWeight + index * K + slot, w_loc.to(tl.float32, bitcast=True), slot < K)


def compute_gate_sigmoid_top8(
    h_norm: torch.Tensor,
    gate_w_t: torch.Tensor,
    gate_bias_f32: torch.Tensor,
    rsf: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = torch.matmul(h_norm.float(), gate_w_t)
    scores = torch.sigmoid(logits.float())
    _, topk_ids = torch.topk(scores + gate_bias_f32, k=K, dim=-1)
    topk_w = scores.gather(1, topk_ids)
    topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * rsf
    return topk_ids.to(torch.int32), topk_w


def run_shared_w8a8_from_quant(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    w_gu_nz: torch.Tensor,
    s_gu_t: torch.Tensor,
    w_dn_nz: torch.Tensor,
    s_dn_t: torch.Tensor,
) -> torch.Tensor:
    gu = torch_npu.npu_quant_matmul(
        x_fp8,
        w_gu_nz,
        s_gu_t,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=x_sf,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[1, 1, 32],
    )
    act = torch_npu.npu_swiglu(gu, dim=-1)
    a_fp8, a_sf = torch_npu.npu_dynamic_mx_quant(
        act, axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn, block_size=32
    )
    return torch_npu.npu_quant_matmul(
        a_fp8,
        w_dn_nz,
        s_dn_t,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=a_sf,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[1, 1, 32],
    )


def bench_graph_fn(fn, warmup: int = 6, iters: int = 20, replays: int = 4) -> dict[str, float]:
    fn()
    torch.npu.synchronize()
    dist.barrier()

    g = torch_npu.npu.NPUGraph()
    cap_s = torch_npu.npu.Stream()
    with torch_npu.npu.stream(cap_s):
        cap_s.wait_stream(torch.npu.current_stream())
        with torch_npu.npu.graph(g, stream=cap_s):
            fn()
    torch.npu.current_stream().wait_stream(cap_s)
    torch.npu.synchronize()
    dist.barrier()

    for _ in range(warmup):
        g.replay()
    torch.npu.synchronize()
    dist.barrier()

    samples: list[float] = []
    for _ in range(iters):
        dist.barrier()
        s_ev = torch_npu.npu.Event(enable_timing=True)
        e_ev = torch_npu.npu.Event(enable_timing=True)
        s_ev.record()
        for _ in range(replays):
            g.replay()
        e_ev.record()
        torch.npu.synchronize()
        local_us = (s_ev.elapsed_time(e_ev) * 1000.0) / replays
        t_cpu = torch.tensor([local_us], dtype=torch.float64)
        dist.all_reduce(t_cpu, op=dist.ReduceOp.MAX)
        samples.append(float(t_cpu.item()))
    return summarize(samples)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--replays", type=int, default=4)
    ap.add_argument("--skip-cann-ub4", action="store_true", help="Skip CANN UB4 MegaMoE baseline arms")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path("w8a8_vs_hccl_multistream_16npu.json"),
        help="Output JSON report path",
    )
    args = ap.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world = int(os.environ["WORLD_SIZE"])
    if world != 16:
        raise RuntimeError(f"bench_w8a8_vs_hccl_multistream requires WORLD_SIZE=16, got {world}")

    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    store = dist.distributed_c10d._get_default_store()

    ep16_pg = dist.new_group(ranks=list(range(16)), backend="hccl")
    ub4_pg = None
    for b in range(0, 16, 4):
        g = dist.new_group(ranks=list(range(b, b + 4)), backend="hccl")
        if b <= rank < b + 4:
            ub4_pg = g
    lane_pg = None
    for lane in range(4):
        ranks_lane = [lane, lane + 4, lane + 8, lane + 12]
        g = dist.new_group(ranks=ranks_lane, backend="hccl")
        if rank % 4 == lane:
            lane_pg = g
    tp2_pg = None
    for b in range(0, 16, 2):
        g = dist.new_group(ranks=[b, b + 1], backend="hccl")
        if b <= rank < b + 2:
            tp2_pg = g

    # Force HCCL communicator initialization prior to NPUGraph capture.
    dummy = torch.zeros((4,), dtype=torch.bfloat16, device="npu")
    for pg in (ep16_pg, ub4_pg, lane_pg, tp2_pg):
        dist.all_reduce(dummy, group=pg)
    torch.npu.synchronize()

    # Shared deterministic norm, gate, and W8A8 SharedExpert weights across all 16 ranks.
    g_common = torch.Generator(device="cpu").manual_seed(20261230)
    rms_w = (1.0 + 0.05 * torch.randn((H,), generator=g_common)).to(torch.bfloat16).npu()
    next_rms_w = (1.0 + 0.05 * torch.randn((H,), generator=g_common)).to(torch.bfloat16).npu()
    gate_w = (0.03 * torch.randn((E_LOG, H), generator=g_common)).to(torch.bfloat16).npu()
    gate_w_t = gate_w.float().t().contiguous()
    gate_bias = (0.01 * torch.randn((E_LOG,), generator=g_common)).to(torch.float32).npu()

    w_gu_fp8 = (
        torch.randn((2 * I, H), generator=g_common, dtype=torch.float32)
        .clamp(-2.0, 2.0)
        .to(torch.float8_e4m3fn)
        .npu()
    )
    s_gu_u8 = torch.randint(120, 123, (2 * I, H // 32), generator=g_common, dtype=torch.int32).to(torch.uint8).npu()
    w_dn_fp8 = (
        torch.randn((H, I), generator=g_common, dtype=torch.float32)
        .clamp(-2.0, 2.0)
        .to(torch.float8_e4m3fn)
        .npu()
    )
    s_dn_u8 = torch.randint(120, 123, (H, I // 32), generator=g_common, dtype=torch.int32).to(torch.uint8).npu()

    w_gu_nz = torch_npu.npu_format_cast(
        w_gu_fp8.t().contiguous(), ACL_FORMAT_FRACTAL_NZ, customize_dtype=torch.float8_e4m3fn
    )
    s_gu_t = s_gu_u8.reshape(2 * I, H // 64, 2).permute(1, 0, 2).contiguous()
    w_dn_nz = torch_npu.npu_format_cast(
        w_dn_fp8.t().contiguous(), ACL_FORMAT_FRACTAL_NZ, customize_dtype=torch.float8_e4m3fn
    )
    s_dn_t = s_dn_u8.reshape(H, I // 64, 2).permute(1, 0, 2).contiguous()

    # Rank-local 16 W8A8_MXFP8 routed experts (ND FP8 + ND [E, N, K//32] UE8M0 scales).
    g_rank = torch.Generator(device="cpu").manual_seed(7700 + rank)
    w13_fp8 = (
        torch.randn((E_RANK, 2 * I, H), generator=g_rank, dtype=torch.float32)
        .clamp(-2.0, 2.0)
        .to(torch.float8_e4m3fn)
        .npu()
    )
    s13_u8 = (
        torch.randint(120, 123, (E_RANK, 2 * I, H // 32), generator=g_rank, dtype=torch.int32).to(torch.uint8).npu()
    )
    w2_fp8 = (
        torch.randn((E_RANK, H, I), generator=g_rank, dtype=torch.float32)
        .clamp(-2.0, 2.0)
        .to(torch.float8_e4m3fn)
        .npu()
    )
    s2_u8 = torch.randint(120, 123, (E_RANK, H, I // 32), generator=g_rank, dtype=torch.int32).to(torch.uint8).npu()

    # 1) Batched FRACTAL_NZ weights for 16-NPU HCCL AllGather + GroupedMatmul.
    w13_gmm = torch_npu.npu_format_cast(
        w13_fp8.transpose(1, 2).contiguous(), ACL_FORMAT_FRACTAL_NZ, customize_dtype=torch.float8_e4m3fn
    )
    s13_gmm = s13_u8.reshape(E_RANK, 2 * I, H // 64, 2).transpose(1, 2).contiguous()
    w2_gmm = torch_npu.npu_format_cast(
        w2_fp8.transpose(1, 2).contiguous(), ACL_FORMAT_FRACTAL_NZ, customize_dtype=torch.float8_e4m3fn
    )
    s2_gmm = s2_u8.reshape(E_RANK, H, I // 64, 2).transpose(1, 2).contiguous()

    # 2) Optional CANN UB4 MegaMoE W8A8 weights (for 2-Level Island HCCL + UB4 MegaMoE & Single-Island UB4).
    enable_cann_ub4 = not args.skip_cann_ub4 and triton is not None
    mega_fn = None
    sym_ub4_m0 = None
    w1_cann: list[torch.Tensor] = []
    w2_cann: list[torch.Tensor] = []
    s1_cann: list[torch.Tensor] = []
    s2_cann: list[torch.Tensor] = []
    if enable_cann_ub4:
        try:
            alloc_fn, mega_fn = try_load_cann_mega_moe_ops()
            ub4_pg._get_backend(torch.device("npu")).get_hccl_comm_name(dist.get_rank(group=ub4_pg))
            w1_cann = [e.clone() for e in w13_fp8.unbind(dim=0)]
            w2_cann = [e.clone() for e in w2_fp8.unbind(dim=0)]
            s1_cann = [e.clone().view(torch.float8_e8m0fnu) for e in s13_u8.reshape(E_RANK, 2 * I, H // 64, 2).unbind(0)]
            s2_cann = [e.clone().view(torch.float8_e8m0fnu) for e in s2_u8.reshape(E_RANK, H, I // 64, 2).unbind(0)]
            sym_ub4_m0 = alloc_fn(
                ub4_pg,
                E_DOM,
                128,
                K,
                H,
                I,
                dispatch_quant_mode=0,
                dispatch_quant_out_dtype=CANN_ACL_FLOAT8_E4M3FN,
            )
        except Exception as exc:
            if rank == 0:
                print(f"[INFO] CANN UB4 MegaMoE unavailable ({exc}); running HCCL+GMM vs RailMegaMoE arms.", flush=True)
            enable_cann_ub4 = False

    # 3) RailMegaMoE native W8A8_MXFP8 weights & shared workspace.
    rail_routed_w = rm.pack_w8a8_routed_weights(w13_fp8, s13_u8, w2_fp8, s2_u8)
    rail_shared_w = rm.pack_w8a8_shared_weights(
        w_gu_fp8[:I], s_gu_u8[:I], w_gu_fp8[I:], s_gu_u8[I:], w_dn_fp8, s_dn_u8
    )
    pool = rm.SharedRailWorkspace(rank, ub4_pg, store, total_bytes=512 * 1024 * 1024, prefix="w8a8_bench_pool")
    rail_buf = rm.RailAsync2LevelBuffer.for_w8a8_256e_top8(
        rank, 64, ub4_pg, store, ep_size=16, return_mode="int8_group64", num_shared_experts=1, shared_pool=pool
    )
    rail_buf.ensure_precompiled(precise=True)

    aux_stream = torch_npu.npu.Stream()
    domain_id = rank // 4
    first_exp = rank * E_RANK
    last_exp = (rank + 1) * E_RANK

    def make_runners(B: int, active_dp_ranks: int):
        dp_idx = rank // 2
        is_active_rank = dp_idx < active_dp_ranks
        g_in = torch.Generator(device="cpu").manual_seed(99000 + B * 37 + rank)
        h_in = (0.12 * torch.randn((B, H), generator=g_in)).to(torch.bfloat16).npu()
        r_in = (0.12 * torch.randn((B, H), generator=g_in)).to(torch.bfloat16).npu()
        if is_active_rank:
            mask_u8 = torch.ones((B,), dtype=torch.uint8, device="npu")
            mask_bool = torch.ones((B,), dtype=torch.bool, device="npu")
            mask_bf16 = torch.ones((B, 1), dtype=torch.bfloat16, device="npu")
            mask_f32 = torch.ones((B, 1), dtype=torch.float32, device="npu")
        else:
            mask_u8 = torch.zeros((B,), dtype=torch.uint8, device="npu")
            mask_bool = torch.zeros((B,), dtype=torch.bool, device="npu")
            mask_bf16 = torch.zeros((B, 1), dtype=torch.bfloat16, device="npu")
            mask_f32 = torch.zeros((B, 1), dtype=torch.float32, device="npu")

        ag_x_fp8 = torch.empty((16 * B, H), dtype=torch.float8_e4m3fn, device="npu")
        ag_x_sf = torch.empty((16 * B, H // 64, 2), dtype=torch.uint8, device="npu")
        ag_ids = torch.empty((16 * B, K), dtype=torch.int32, device="npu")
        ag_w = torch.empty((16 * B, K), dtype=torch.float32, device="npu")
        routed_local_gmm = torch.empty((B, H), dtype=torch.bfloat16, device="npu")
        next_ag_gmm = torch.empty((2 * B, H), dtype=torch.bfloat16, device="npu")

        dom_send = torch.empty((B, 1600), dtype=torch.int32, device="npu")
        dom_recv = torch.empty((4 * B, 1600), dtype=torch.int32, device="npu")
        dom_jq = torch.empty((4 * B, H), dtype=torch.float8_e4m3fn, device="npu")
        dom_jsf = torch.empty((4 * B, H // 32), dtype=torch.uint8, device="npu")
        dom_jids = torch.empty((4 * B, K), dtype=torch.int32, device="npu")
        dom_jw = torch.empty((4 * B, K), dtype=torch.float32, device="npu")
        routed_local_dom = torch.empty((B, H), dtype=torch.bfloat16, device="npu")
        next_ag_dom = torch.empty((2 * B, H), dtype=torch.bfloat16, device="npu")

        rail_res_mid = torch.zeros((B, H), dtype=torch.bfloat16, device="npu")
        rail_next_res = torch.zeros((B, H), dtype=torch.bfloat16, device="npu")
        rail_next_ag = torch.zeros((2 * B, H), dtype=torch.bfloat16, device="npu")

        def run_hccl_ag_gmm(multistream: bool):
            h_norm, _, res_mid = torch_npu.npu_add_rms_norm(h_in, r_in, rms_w, 1e-5)
            x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(
                h_norm, axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn, block_size=32
            )
            if multistream:
                ev_s = torch_npu.npu.Event()
                ev_d = torch_npu.npu.Event()
                ev_s.record(torch.npu.current_stream())
                with torch_npu.npu.stream(aux_stream):
                    aux_stream.wait_event(ev_s)
                    sh_out = run_shared_w8a8_from_quant(x_fp8, x_sf, w_gu_nz, s_gu_t, w_dn_nz, s_dn_t)
                    ev_d.record(aux_stream)

            topk_ids, topk_w = compute_gate_sigmoid_top8(h_norm, gate_w_t, gate_bias, 2.5)
            topk_w_eff = topk_w * mask_f32
            dist.all_gather_into_tensor(ag_x_fp8, x_fp8, group=ep16_pg)
            dist.all_gather_into_tensor(ag_x_sf, x_sf, group=ep16_pg)
            dist.all_gather_into_tensor(ag_ids, topk_ids, group=ep16_pg)
            dist.all_gather_into_tensor(ag_w, topk_w_eff, group=ep16_pg)

            exp_fp8, exp_row_idx, exp_tokens, exp_sf = torch_npu.npu_moe_init_routing_v2(
                ag_x_fp8,
                ag_ids,
                scale=ag_x_sf,
                active_num=16 * B * K,
                expert_capacity=0,
                expert_num=E_LOG,
                drop_pad_mode=0,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                quant_mode=-1,
                active_expert_range=[first_exp, last_exp],
                row_idx_type=0,
            )
            csum = torch.cumsum(exp_tokens.to(torch.int64), dim=0)
            inter_fp8, inter_sf = torch_npu.npu_grouped_matmul_swiglu_quant_v2(
                x=exp_fp8,
                weight=[w13_gmm],
                group_list=csum,
                weight_scale=[s13_gmm],
                x_scale=exp_sf,
                dequant_mode=2,
                quant_mode=2,
                dequant_dtype=torch.float32,
                quant_dtype=torch.float8_e4m3fn,
                weight_scale_dtype=torch_npu.float8_e8m0fnu,
                x_scale_dtype=torch_npu.float8_e8m0fnu,
            )
            gmm2_out = torch_npu.npu_grouped_matmul(
                x=[inter_fp8],
                weight=[w2_gmm],
                scale=[s2_gmm],
                per_token_scale=[inter_sf],
                split_item=2,
                group_type=0,
                group_list_type=0,
                group_list=csum,
                output_dtype=torch.bfloat16,
                scale_dtype=torch_npu.float8_e8m0fnu,
                per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            )[0]
            loc_mask = ((ag_ids >= first_exp) & (ag_ids < last_exp)).to(torch.float32)
            probs_loc = (ag_w * loc_mask).to(torch.bfloat16)
            routed_global = torch_npu.npu_moe_token_unpermute(
                permuted_tokens=gmm2_out,
                sorted_indices=exp_row_idx,
                probs=probs_loc,
            )
            dist.reduce_scatter_tensor(routed_local_gmm, routed_global, op=dist.ReduceOp.SUM, group=ep16_pg)

            if multistream:
                torch.npu.current_stream().wait_event(ev_d)
            else:
                sh_out = run_shared_w8a8_from_quant(x_fp8, x_sf, w_gu_nz, s_gu_t, w_dn_nz, s_dn_t)

            moe_out = (routed_local_gmm + sh_out) * mask_bf16
            res_eff = res_mid * mask_bf16
            h_next, _, next_res = torch_npu.npu_add_rms_norm(moe_out, res_eff, next_rms_w, 1e-5)
            h_next = h_next * mask_bf16
            dist.all_gather_into_tensor(next_ag_gmm, h_next, group=tp2_pg)
            return next_ag_gmm, next_res

        def run_domain2l_hccl_ub4(multistream: bool):
            assert mega_fn is not None and sym_ub4_m0 is not None
            h_norm, _, res_mid = torch_npu.npu_add_rms_norm(h_in, r_in, rms_w, 1e-5)
            x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(
                h_norm, axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn, block_size=32
            )
            if multistream:
                ev_s = torch_npu.npu.Event()
                ev_d = torch_npu.npu.Event()
                ev_s.record(torch.npu.current_stream())
                with torch_npu.npu.stream(aux_stream):
                    aux_stream.wait_event(ev_s)
                    sh_out = run_shared_w8a8_from_quant(x_fp8, x_sf, w_gu_nz, s_gu_t, w_dn_nz, s_dn_t)
                    ev_d.record(aux_stream)

            topk_ids, topk_w = compute_gate_sigmoid_top8(h_norm, gate_w_t, gate_bias, 2.5)
            pack_domains_w8a8[(B, 1)](
                x_fp8.view(torch.int32),
                x_sf.reshape(B, -1).contiguous().view(torch.int32),
                topk_ids,
                topk_w,
                mask_bool,
                dom_send,
                1536, 48, K, 1600, 2048, 64, 8,
            )
            dist.all_gather_into_tensor(dom_recv, dom_send, group=lane_pg)
            unpack_domains_w8a8[(B, 4)](
                dom_recv,
                dom_jq.view(torch.int32),
                dom_jsf.view(torch.int32),
                dom_jids,
                dom_jw,
                B, 1536, 48, K, 1600, E_DOM, domain_id, 2048, 64, 8,
            )
            dom_partial, _ = mega_fn(
                dom_jq,
                dom_jids,
                dom_jw,
                w1_cann,
                w2_cann,
                sym_ub4_m0,
                scales=dom_jsf.view(torch.float8_e8m0fnu),
                l1_weights_sf=s1_cann,
                l2_weights_sf=s2_cann,
                weight1_type=CANN_ACL_FLOAT8_E4M3FN,
                weight2_type=CANN_ACL_FLOAT8_E4M3FN,
            )
            dist.reduce_scatter_tensor(routed_local_dom, dom_partial, op=dist.ReduceOp.SUM, group=lane_pg)

            if multistream:
                torch.npu.current_stream().wait_event(ev_d)
            else:
                sh_out = run_shared_w8a8_from_quant(x_fp8, x_sf, w_gu_nz, s_gu_t, w_dn_nz, s_dn_t)

            moe_out = (routed_local_dom + sh_out) * mask_bf16
            res_eff = res_mid * mask_bf16
            h_next, _, next_res = torch_npu.npu_add_rms_norm(moe_out, res_eff, next_rms_w, 1e-5)
            h_next = h_next * mask_bf16
            dist.all_gather_into_tensor(next_ag_dom, h_next, group=tp2_pg)
            return next_ag_dom, next_res

        def run_ub4_single_island_2stream():
            assert mega_fn is not None and sym_ub4_m0 is not None
            h_norm, _, res_mid = torch_npu.npu_add_rms_norm(h_in, r_in, rms_w, 1e-5)
            x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(
                h_norm, axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn, block_size=32
            )
            ev_s = torch_npu.npu.Event()
            ev_d = torch_npu.npu.Event()
            ev_s.record(torch.npu.current_stream())
            with torch_npu.npu.stream(aux_stream):
                aux_stream.wait_event(ev_s)
                sh_out = run_shared_w8a8_from_quant(x_fp8, x_sf, w_gu_nz, s_gu_t, w_dn_nz, s_dn_t)
                ev_d.record(aux_stream)

            topk_ids, topk_w = compute_gate_sigmoid_top8(h_norm, gate_w_t, gate_bias, 2.5)
            ids_ub4 = torch.where(mask_bool.unsqueeze(1), topk_ids % E_DOM, torch.full_like(topk_ids, -1))
            routed_ub4, _ = mega_fn(
                x_fp8,
                ids_ub4,
                topk_w,
                w1_cann,
                w2_cann,
                sym_ub4_m0,
                scales=x_sf.reshape(B, -1).view(torch.float8_e8m0fnu),
                l1_weights_sf=s1_cann,
                l2_weights_sf=s2_cann,
                weight1_type=CANN_ACL_FLOAT8_E4M3FN,
                weight2_type=CANN_ACL_FLOAT8_E4M3FN,
            )
            torch.npu.current_stream().wait_event(ev_d)
            moe_out = (routed_ub4 + sh_out) * mask_bf16
            res_eff = res_mid * mask_bf16
            h_next, _, next_res = torch_npu.npu_add_rms_norm(moe_out, res_eff, next_rms_w, 1e-5)
            h_next = h_next * mask_bf16
            dist.all_gather_into_tensor(next_ag_dom, h_next, group=tp2_pg)
            return next_ag_dom, next_res

        def run_rail_w8a8():
            rail_buf.run_sublayer_direct(
                rail_routed_w,
                h_in,
                rail_next_res,
                precise=True,
                shared_weights=rail_shared_w,
                rms_weight=rms_w,
                rms_eps=1e-5,
                residual_in=r_in,
                residual_out=rail_res_mid,
                gate_weight=gate_w,
                gate_bias=gate_bias,
                scoring_func="sigmoid",
                renormalize=True,
                routed_scaling_factor=2.5,
                exit_residual=rail_res_mid,
                shared_is_fp8=True,
                active_mask=mask_u8,
                runtime_rows=B,
                next_rms_weight=next_rms_w,
                next_rms_eps=1e-5,
                next_ag_out=rail_next_ag,
                tp2_local_rows=B,
                skip_idle_local=True,
            )
            return rail_next_ag, rail_next_res

        arms = {
            "hccl_ag_gmm_1stream": lambda: run_hccl_ag_gmm(False),
            "hccl_ag_gmm_2stream": lambda: run_hccl_ag_gmm(True),
        }
        if enable_cann_ub4:
            arms["domain2l_hccl_ub4_1stream"] = lambda: run_domain2l_hccl_ub4(False)
            arms["domain2l_hccl_ub4_2stream"] = lambda: run_domain2l_hccl_ub4(True)
            arms["ub4_single_island_2stream"] = run_ub4_single_island_2stream
        arms["rail_w8a8_single_kernel"] = run_rail_w8a8
        return arms

    # Step 1: End-to-end 6-stage numerical equivalence check across all EP16 arms.
    saved_bias = gate_bias.clone()
    tie_free = torch.zeros((E_LOG,), dtype=torch.float32)
    for idx_k, eid in enumerate([3, 21, 58, 77, 114, 149, 198, 243]):
        tie_free[eid] = 2.0 + 0.1 * idx_k
    gate_bias.copy_(tie_free.npu())

    accuracy_report = {}
    for check_tag, c_b, c_dp in (("C16_B4_FullDP", 4, 8), ("C1_B2_Idle7DP", 2, 1)):
        arms = make_runners(c_b, c_dp)
        ag_ref, _ = [t.detach().clone() for t in arms["hccl_ag_gmm_1stream"]()]
        torch.npu.synchronize()
        cos_dict = {}
        check_names = ["hccl_ag_gmm_2stream"]
        if enable_cann_ub4:
            check_names.extend(["domain2l_hccl_ub4_1stream", "domain2l_hccl_ub4_2stream"])
        check_names.append("rail_w8a8_single_kernel")
        for name in check_names:
            ag_cand, _ = [t.detach().clone() for t in arms[name]()]
            torch.npu.synchronize()
            if ag_ref.float().norm().item() == 0.0:
                cos = 1.0 if ag_cand.abs().max().item() == 0 else 0.0
            else:
                cos = float(
                    torch.nn.functional.cosine_similarity(
                        ag_ref.float().flatten(), ag_cand.float().flatten(), dim=0
                    ).item()
                )
            t_min = torch.tensor([cos], dtype=torch.float64)
            dist.all_reduce(t_min, op=dist.ReduceOp.MIN)
            min_cos = float(t_min.item())
            if min_cos < 0.999:
                raise AssertionError(f"{check_tag} {name} min_cos={min_cos} < 0.999")
            cos_dict[name] = round(min_cos, 6)
        accuracy_report[check_tag] = cos_dict

    gate_bias.copy_(saved_bias)
    torch.npu.synchronize()

    # Step 2: Paired NPUGraph Hardware Event Benchmark across 9 concurrency tiers.
    scenarios = [
        ("C1_Idle7DP_B2", 2, 1),
        ("C2_Idle6DP_B2", 2, 2),
        ("C4_Idle4DP_B2", 2, 4),
        ("B1_FullDP_16tok", 1, 8),
        ("C8_FullDP_B2", 2, 8),
        ("C16_FullDP_B4", 4, 8),
        ("C32_FullDP_B8", 8, 8),
        ("C64_FullDP_B16", 16, 8),
        ("C128_FullDP_B32", 32, 8),
    ]

    matrix = {}
    for sc_name, b_rows, act_dp in scenarios:
        arms = make_runners(b_rows, act_dp)
        sc_res: dict[str, object] = {
            "B_local": b_rows,
            "active_dp_ranks": act_dp,
            "global_tokens": act_dp * 2 * b_rows,
        }
        for arm_name, fn in arms.items():
            sc_res[arm_name] = bench_graph_fn(fn, warmup=args.warmup, iters=args.iters, replays=args.replays)
        rail_med = sc_res["rail_w8a8_single_kernel"]["median_us"]  # type: ignore[index]
        speedups = {
            "vs_hccl_ag_gmm_1stream": round(sc_res["hccl_ag_gmm_1stream"]["median_us"] / rail_med, 3),  # type: ignore[index]
            "vs_hccl_ag_gmm_2stream": round(sc_res["hccl_ag_gmm_2stream"]["median_us"] / rail_med, 3),  # type: ignore[index]
        }
        if enable_cann_ub4:
            speedups["vs_domain2l_hccl_ub4_1stream"] = round(
                sc_res["domain2l_hccl_ub4_1stream"]["median_us"] / rail_med, 3  # type: ignore[index]
            )
            speedups["vs_domain2l_hccl_ub4_2stream"] = round(
                sc_res["domain2l_hccl_ub4_2stream"]["median_us"] / rail_med, 3  # type: ignore[index]
            )
            speedups["vs_ub4_single_island_2stream"] = round(
                sc_res["ub4_single_island_2stream"]["median_us"] / rail_med, 3  # type: ignore[index]
            )
        sc_res["speedup_vs_rail"] = speedups
        matrix[sc_name] = sc_res
        if rank == 0:
            msg = (
                f"[{sc_name}] Rail={rail_med:.2f}us | "
                f"HCCL+GMM(1S/2S)={sc_res['hccl_ag_gmm_1stream']['median_us']:.2f}/"  # type: ignore[index]
                f"{sc_res['hccl_ag_gmm_2stream']['median_us']:.2f}us "  # type: ignore[index]
                f"({speedups['vs_hccl_ag_gmm_1stream']:.2f}x/{speedups['vs_hccl_ag_gmm_2stream']:.2f}x)"
            )
            if enable_cann_ub4:
                msg += (
                    f" | Domain2L+UB4(1S/2S)={sc_res['domain2l_hccl_ub4_1stream']['median_us']:.2f}/"  # type: ignore[index]
                    f"{sc_res['domain2l_hccl_ub4_2stream']['median_us']:.2f}us "  # type: ignore[index]
                    f"({speedups['vs_domain2l_hccl_ub4_1stream']:.2f}x/{speedups['vs_domain2l_hccl_ub4_2stream']:.2f}x)"
                    f" | UB4_4card_2S={sc_res['ub4_single_island_2stream']['median_us']:.2f}us"  # type: ignore[index]
                )
            print(msg, flush=True)

    pool.close()
    dist.barrier()
    if rank == 0:
        report = {
            "benchmark": "EP16 (TP2xDP8xEP16, 256e Top-8, H=6144, I=2048) W8A8_MXFP8 Full Sublayer + Exit Norm + TP2 AG",
            "hardware": "16 x Ascend 950PR (4x4 UB_MEM islands + PCIe 5.0 x16)",
            "rail_kernel_revision": rm.get_kernel_revision(),
            "timing_methodology": (
                f"NPUGraph (ACLGraph), {args.warmup} warmup + {args.iters} timed samples x "
                f"{args.replays} replays/sample, 16-rank MAX hardware event us"
            ),
            "accuracy_min_cosine_vs_hccl_gmm": accuracy_report,
            "results": matrix,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"SAVED {args.out_json}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
