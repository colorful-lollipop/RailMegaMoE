"""Example vLLM-Ascend Sequence-Parallel (`TP2 x DP8 x EP16`) Full MoE Sublayer Integration Plugin.

Demonstrates how to wire `rail_megamoe` into a `vllm-ascend` MoE decoder model:
  1. Single-layout in-place `FRACTAL_NZ` weight packing (`pack_w4a4_routed_weights`,
     `pack_w8a8_routed_weights`, and `pack_w8a8_shared_weights`) with immediate release
     of redundant GMM weight tensors (`0` duplicate HBM footprint).
  2. Multi-level quantization scheme unwrapping (`_resolve_moe_quant_type`) across
     `AscendRoutedExperts` / `AscendFusedMoEMethod` wrappers, plus lazy `W4A4` + `W8A8`
     buffer coexistence inside a single `512 MiB` `SharedRailWorkspace` (for mixed `W4A4`
     target layers + `W8A8` speculative draft / MTP layers).
  3. Single-kernel fusion of `post_attention_layernorm` + `MegaGate` + `SharedExpert` + `2-Level RoutedMoE`
     + `Exit ResidualAdd` + `Next-Layer input_layernorm` + `Intra-UB2 TP2 AllGather`, while preserving
     attention `o_proj` MC2 `npu_mm_reduce_scatter_base`.
  4. Dynamic `_PERSISTENT_ACTIVE_MASK` + `skip_idle_local=True` inside captured `FULL_DECODE_ONLY` `ACLGraph`
     replays so idle DP engines at low concurrency (`C = 1, 2, 4`) bypass local compute, `SharedExpert`, and `Exit AG`.
"""

from __future__ import annotations

import os
from typing import Any
import weakref
import torch
import torch.distributed as dist

import rail_megamoe as rmm

_ENABLED = os.environ.get("RAIL_MEGAMOE_VLLM_ENABLE", "1") == "1"
_POOL: rmm.SharedRailWorkspace | None = None
_BUFS: dict[str, rmm.RailAsync2LevelBuffer] = {}
_PERSISTENT_ACTIVE_MASK: torch.Tensor | None = None
_DP_IDLE_ACTIVE = False
_MASK_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}
_DECODER_LAYERS: dict[int, weakref.ReferenceType[torch.nn.Module]] = {}
_NORM_LAYERS: dict[int, weakref.ReferenceType[torch.nn.Module]] = {}
_PACKED_SUBLAYERS: dict[int, tuple] = {}
_PACKED_NORMS: dict[int, tuple[torch.Tensor, float]] = {}


def is_enabled() -> bool:
    return _ENABLED


def _resolve_moe_quant_type(sub: torch.nn.Module) -> Any:
    """Unwrap `AscendRoutedExperts` / `AscendFusedMoEMethod` adapter chains to find `QuantType`."""
    qt = getattr(sub, "quant_type", None)
    if qt is not None and getattr(qt, "name", "") != "NONE":
        return qt
    for attr in ("quant_method", "_quant_method"):
        qm = getattr(sub, attr, None)
        depth = 0
        while qm is not None and depth < 4:
            qt = getattr(qm, "quant_type", None)
            if qt is not None and getattr(qt, "name", "") != "NONE":
                return qt
            qm = getattr(qm, "quant_method", None)
            depth += 1
    return None


def set_dp_idle_active_mask(is_idle: bool) -> None:
    """Call around `Worker.execute_dummy_batch()` to toggle idle-DP full bypass inside captured ACLGraphs."""
    global _DP_IDLE_ACTIVE
    _DP_IDLE_ACTIVE = bool(is_idle)
    if _PERSISTENT_ACTIVE_MASK is not None:
        with torch.inference_mode():
            if is_idle:
                _PERSISTENT_ACTIVE_MASK.zero_()
            else:
                _PERSISTENT_ACTIVE_MASK.fill_(1)


def register_decoder_layer(decoder_layer: torch.nn.Module) -> int:
    layer_id = len(_DECODER_LAYERS)
    _DECODER_LAYERS[layer_id] = weakref.ref(decoder_layer)
    return layer_id


def register_norm_layer(decoder_layer: torch.nn.Module) -> int:
    norm_id = len(_NORM_LAYERS)
    _NORM_LAYERS[norm_id] = weakref.ref(decoder_layer)
    return norm_id


def _dispose_tensor_attr(mod: torch.nn.Module, attr: str) -> None:
    if not hasattr(mod, attr):
        return
    t = getattr(mod, attr)
    if isinstance(t, torch.nn.Parameter):
        t.data = torch.empty((0,), device=t.device, dtype=t.dtype)
    elif isinstance(t, torch.Tensor):
        setattr(mod, attr, torch.empty((0,), device=t.device, dtype=t.dtype))


def pack_routed_from_w4a4_layer(layer: torch.nn.Module) -> None:
    """Convert local W4A4 routed expert tensors into 950PR FRACTAL_NZ and release raw GMM storage."""
    if getattr(layer, "_rail_skip_routed_pack", False) or hasattr(layer, "_megamoe_routed_w"):
        return
    w13_u8 = layer.w13_weight.data.view(torch.uint8)
    w2_u8 = layer.w2_weight.data.view(torch.uint8)
    e_loc, two_i, h_half = w13_u8.shape
    h_dim = h_half * 2
    i_dim = two_i // 2
    s13_i16 = layer.w13_weight_scale.data.reshape(e_loc, two_i, h_dim // 32).contiguous().view(torch.int16)
    s2_i16 = layer.w2_weight_scale.data.reshape(e_loc, h_dim, i_dim // 32).contiguous().view(torch.int16)

    layer._megamoe_routed_w = rmm.pack_w4a4_routed_weights(w13_u8, s13_i16, w2_u8, s2_i16)
    layer._megamoe_routed_prec = "w4a4"
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        _dispose_tensor_attr(layer, name)


def pack_routed_from_w8a8_layer(layer: torch.nn.Module) -> None:
    """Convert local W8A8_MXFP8 routed expert tensors into direct-L1B FRACTAL_NZ and release raw GMM storage."""
    if getattr(layer, "_rail_skip_routed_pack", False) or hasattr(layer, "_megamoe_routed_w"):
        return
    w13_fp8 = layer.w13_weight.data
    w2_fp8 = layer.w2_weight.data
    e_loc, two_i, h_dim = w13_fp8.shape
    i_dim = two_i // 2
    s13_u8 = layer.w13_weight_scale.data.reshape(e_loc, two_i, h_dim // 32).contiguous().view(torch.uint8)
    s2_u8 = layer.w2_weight_scale.data.reshape(e_loc, h_dim, i_dim // 32).contiguous().view(torch.uint8)

    layer._megamoe_routed_w = rmm.pack_w8a8_routed_weights(w13_fp8, s13_u8, w2_fp8, s2_u8)
    layer._megamoe_routed_prec = "w8a8"
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        _dispose_tensor_attr(layer, name)


def capture_shared_raw_w8a8(layer: torch.nn.Module) -> None:
    """Hook before `AscendW8A8MXFPLinearMethod.process_weights_after_loading` on shared expert projections."""
    if (
        getattr(layer, "_rail_skip_shared_capture", False)
        or not hasattr(layer, "weight")
        or not hasattr(layer, "weight_scale")
        or hasattr(layer, "_megamoe_raw_fp8")
    ):
        return
    s = layer.weight_scale.data
    s_u8 = (
        ((s.view(torch.int32) >> 23) & 0xFF).to(torch.uint8).contiguous()
        if s.dtype == torch.float32
        else s.view(torch.uint8).contiguous()
    )
    layer._megamoe_raw_fp8 = (layer.weight.data.detach().clone(), s_u8.detach().clone())


def init_runtime(
    ub4_group: dist.ProcessGroup,
    max_rows: int = 64,
    precision: str = "w4a4",
) -> rmm.RailAsync2LevelBuffer:
    """Lazily allocate `w4a4` and/or `w8a8` execution buffers sharing one `512 MiB` `SharedRailWorkspace`."""
    global _POOL, _PERSISTENT_ACTIVE_MASK
    if precision in _BUFS:
        return _BUFS[precision]

    rank = dist.get_rank()
    store = dist.distributed_c10d._get_default_store()
    if _POOL is None:
        _POOL = rmm.SharedRailWorkspace(
            rank, ub4_group, store, total_bytes=512 * 1024 * 1024, prefix="vllm_megamoe_pool"
        )
    if _PERSISTENT_ACTIVE_MASK is None:
        _PERSISTENT_ACTIVE_MASK = torch.ones((max_rows,), dtype=torch.uint8, device="npu")
        if _DP_IDLE_ACTIVE:
            _PERSISTENT_ACTIVE_MASK.zero_()

    factory = (
        rmm.RailAsync2LevelBuffer.for_w8a8_256e_top8
        if precision == "w8a8"
        else rmm.RailAsync2LevelBuffer.for_w4a4_256e_top8
    )
    buf = factory(
        rank,
        max_rows,
        ub4_group,
        store,
        ep_size=dist.get_world_size(),
        return_mode="int8_group64",
        num_shared_experts=1,
        shared_pool=_POOL,
    )
    buf.ensure_precompiled(precise=True)
    _BUFS[precision] = buf
    return buf
