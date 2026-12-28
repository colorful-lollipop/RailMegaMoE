"""PyTorch `torch.library.custom_op` definitions and `RailMegaMoESublayer` module compatible with
`torch.compile` and `NPUGraph` / `ACLGraph` capture."""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn

from .runtime import RailAsync2LevelBuffer


@dataclass
class RegisteredSublayer:
    buffer: RailAsync2LevelBuffer
    routed_weights: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
    shared_weights: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None
    rms_weight: torch.Tensor | None = None
    rms_eps: float = 1e-6
    gate_weight: torch.Tensor | None = None
    gate_bias: torch.Tensor | None = None
    scoring_func: str = "sigmoid"
    renormalize: bool = True
    routed_scaling_factor: float = 1.0
    shared_is_fp8: bool = False
    fuse_exit_residual: bool = False
    expert_table: torch.Tensor | None = None
    table_period: int | None = None
    precise: bool = True
    skip_idle_local: bool = True
    persistent_active_mask: torch.Tensor | None = None


_SUBLAYER_REGISTRY: dict[int, RegisteredSublayer] = {}
_NEXT_NORM_REGISTRY: dict[int, tuple[torch.Tensor, float]] = {}


def register_sublayer(cfg: RegisteredSublayer) -> int:
    layer_id = len(_SUBLAYER_REGISTRY)
    _SUBLAYER_REGISTRY[layer_id] = cfg
    return layer_id


def register_next_layernorm(weight: torch.Tensor, eps: float = 1e-5) -> int:
    norm_id = len(_NEXT_NORM_REGISTRY)
    _NEXT_NORM_REGISTRY[norm_id] = (weight.contiguous(), float(eps))
    return norm_id


def clear_registries() -> None:
    _SUBLAYER_REGISTRY.clear()
    _NEXT_NORM_REGISTRY.clear()


@torch.library.custom_op("rail_megamoe::sublayer", mutates_args=())
def sublayer_op(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    layer_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel `[Add]RMSNorm + MegaGate + SharedExpert + 2-Level RoutedMoE (+ optional Exit ResidualAdd)`."""
    cfg = _SUBLAYER_REGISTRY[layer_id]
    rows = int(hidden_states.shape[0])
    h_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    r_c = residual if residual.is_contiguous() else residual.contiguous()
    out = torch.empty_like(h_c)
    res_mid = torch.empty_like(r_c)
    mask = cfg.persistent_active_mask[:rows] if cfg.persistent_active_mask is not None else None
    cfg.buffer.run_sublayer_direct(
        cfg.routed_weights,
        h_c,
        out,
        precise=cfg.precise,
        shared_weights=cfg.shared_weights,
        rms_weight=cfg.rms_weight,
        rms_eps=cfg.rms_eps,
        residual_in=r_c,
        residual_out=res_mid,
        gate_weight=cfg.gate_weight,
        gate_bias=cfg.gate_bias,
        scoring_func=cfg.scoring_func,
        renormalize=cfg.renormalize,
        routed_scaling_factor=cfg.routed_scaling_factor,
        exit_residual=res_mid if cfg.fuse_exit_residual else None,
        shared_is_fp8=cfg.shared_is_fp8,
        expert_table=cfg.expert_table,
        table_period=cfg.table_period,
        active_mask=mask,
        runtime_rows=rows,
        skip_idle_local=cfg.skip_idle_local,
    )
    return out, res_mid


@sublayer_op.register_fake
def _sublayer_op_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    layer_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(hidden_states), torch.empty_like(residual)


@torch.library.custom_op("rail_megamoe::sublayer_ag", mutates_args=())
def sublayer_ag_op(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    layer_id: int,
    next_norm_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel Full MoE Sublayer + Exit ResidualAdd + Next-Layer RMSNorm + Intra-UB2 TP2 AllGather."""
    cfg = _SUBLAYER_REGISTRY[layer_id]
    next_w, next_eps = _NEXT_NORM_REGISTRY[next_norm_id]
    rows, h_dim = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    h_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    r_c = residual if residual.is_contiguous() else residual.contiguous()
    res_mid = torch.empty_like(r_c)
    next_res = torch.empty_like(r_c)
    next_ag = torch.empty((2 * rows, h_dim), dtype=h_c.dtype, device=h_c.device)
    mask = cfg.persistent_active_mask[:rows] if cfg.persistent_active_mask is not None else None
    cfg.buffer.run_sublayer_direct(
        cfg.routed_weights,
        h_c,
        next_res,
        precise=cfg.precise,
        shared_weights=cfg.shared_weights,
        rms_weight=cfg.rms_weight,
        rms_eps=cfg.rms_eps,
        residual_in=r_c,
        residual_out=res_mid,
        gate_weight=cfg.gate_weight,
        gate_bias=cfg.gate_bias,
        scoring_func=cfg.scoring_func,
        renormalize=cfg.renormalize,
        routed_scaling_factor=cfg.routed_scaling_factor,
        exit_residual=res_mid,
        shared_is_fp8=cfg.shared_is_fp8,
        expert_table=cfg.expert_table,
        table_period=cfg.table_period,
        active_mask=mask,
        runtime_rows=rows,
        next_rms_weight=next_w,
        next_rms_eps=next_eps,
        next_ag_out=next_ag,
        tp2_local_rows=rows,
        skip_idle_local=cfg.skip_idle_local,
    )
    return next_ag, next_res


@sublayer_ag_op.register_fake
def _sublayer_ag_op_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    layer_id: int,
    next_norm_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, h_dim = hidden_states.shape
    return hidden_states.new_empty((2 * rows, h_dim)), torch.empty_like(residual)


@torch.library.custom_op("rail_megamoe::sublayer_rs", mutates_args=())
def sublayer_rs_op(
    full_hidden_states: torch.Tensor,
    residual: torch.Tensor,
    layer_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel Intra-UB2 TP2 ReduceScatter + Full MoE Sublayer."""
    cfg = _SUBLAYER_REGISTRY[layer_id]
    rows = int(residual.shape[0])
    assert int(full_hidden_states.shape[0]) == 2 * rows
    full_c = full_hidden_states if full_hidden_states.is_contiguous() else full_hidden_states.contiguous()
    r_c = residual if residual.is_contiguous() else residual.contiguous()
    out = torch.empty_like(r_c)
    res_mid = torch.empty_like(r_c)
    mask = cfg.persistent_active_mask[:rows] if cfg.persistent_active_mask is not None else None
    cfg.buffer.run_sublayer_direct(
        cfg.routed_weights,
        r_c,
        out,
        precise=cfg.precise,
        shared_weights=cfg.shared_weights,
        rms_weight=cfg.rms_weight,
        rms_eps=cfg.rms_eps,
        residual_in=r_c,
        residual_out=res_mid,
        gate_weight=cfg.gate_weight,
        gate_bias=cfg.gate_bias,
        scoring_func=cfg.scoring_func,
        renormalize=cfg.renormalize,
        routed_scaling_factor=cfg.routed_scaling_factor,
        exit_residual=res_mid if cfg.fuse_exit_residual else None,
        shared_is_fp8=cfg.shared_is_fp8,
        expert_table=cfg.expert_table,
        table_period=cfg.table_period,
        active_mask=mask,
        runtime_rows=rows,
        tp2_rs_full_x=full_c,
        tp2_local_rows=rows,
        skip_idle_local=cfg.skip_idle_local,
    )
    return out, res_mid


@sublayer_rs_op.register_fake
def _sublayer_rs_op_fake(
    full_hidden_states: torch.Tensor,
    residual: torch.Tensor,
    layer_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(residual), torch.empty_like(residual)


class RailMegaMoESublayer(nn.Module):
    """Drop-in `torch.compile` & `NPUGraph`-capturable fused MoE sublayer module."""

    def __init__(self, cfg: RegisteredSublayer, next_norm_id: int = -1):
        super().__init__()
        self.layer_id = register_sublayer(cfg)
        self.next_norm_id = next_norm_id

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        next_norm_id: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eff_next_norm = self.next_norm_id if next_norm_id is None else next_norm_id
        if eff_next_norm >= 0:
            return torch.ops.rail_megamoe.sublayer_ag(hidden_states, residual, self.layer_id, eff_next_norm)
        return torch.ops.rail_megamoe.sublayer(hidden_states, residual, self.layer_id)


MegaMoESublayer = RailMegaMoESublayer
