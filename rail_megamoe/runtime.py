"""Host-side runtime, symmetric UB_MEM + Same-Lane IPC workspace pool, and FRACTAL_NZ weight packers
for 2-Level Hierarchical Single-Kernel MegaMoE on Ascend 950PR (`dav-3510`)."""

from __future__ import annotations

import ctypes as _c
import hashlib
import os
from pathlib import Path
import struct
from typing import Any

try:
    import torch
    import torch.distributed as dist
except ImportError:  # pragma: no cover - allows zero-PyTorch CI / packaging metadata inspection
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]

kRailControlBytes = 8192
kRailSublayerDescOffsetBytes = 8000
kRailSublayerMagic = 0x5355424C41595231
kL2SectorBytes = 128
kBufferAlignBytes = 512

_ACL_READY = False
_NATIVE_INITIALIZED = False
_NATIVE_REVISION = ""
_WARMED_COMPILE_KEYS: set[tuple] = set()
_ptr, _size, _u32, _u64, _integer = _c.c_void_p, _c.c_size_t, _c.c_uint32, _c.c_uint64, _c.c_int32
_ref = _c.byref
_sdk = None


def get_package_root() -> Path:
    return Path(__file__).resolve().parent


def compute_kernel_revision(include_root: Path | None = None) -> str:
    inc = (include_root or (get_package_root() / "include")).resolve()
    digest = hashlib.sha256()
    for header in sorted(inc.rglob("*.hpp")):
        digest.update(header.relative_to(inc).as_posix().encode("utf-8"))
        digest.update(header.read_bytes())
    return digest.hexdigest()


def get_native_backend():
    """Lazily load and initialize `rail_megamoe._C` with the bundled C++20 device header tree."""
    global _NATIVE_INITIALIZED, _NATIVE_REVISION
    from . import _C  # type: ignore[attr-defined]

    if not _NATIVE_INITIALIZED:
        pkg_root = get_package_root()
        _NATIVE_REVISION = compute_kernel_revision(pkg_root / "include")
        if "DG_JIT_CACHE_DIR" not in os.environ and "RAIL_MEGAMOE_JIT_CACHE_DIR" in os.environ:
            os.environ["DG_JIT_CACHE_DIR"] = os.environ["RAIL_MEGAMOE_JIT_CACHE_DIR"]
        _C.init(_NATIVE_REVISION, str(pkg_root))
        _NATIVE_INITIALIZED = True
    return _C


def get_kernel_revision() -> str:
    if _NATIVE_REVISION:
        return _NATIVE_REVISION
    return compute_kernel_revision()


def _resolve_native_and_rank(first_arg: Any, rank: int | None):
    if isinstance(first_arg, int):
        return get_native_backend(), first_arg
    if first_arg is None:
        assert rank is not None, "rank must be provided"
        return get_native_backend(), int(rank)
    assert rank is not None, "rank must be provided when native_api is passed explicitly"
    return first_arg, int(rank)


def _get_acl_ipc():
    global _ACL_READY, _sdk
    if not _ACL_READY:
        _sdk = _c.CDLL("libascendcl.so")
        sigs = {
            "DeviceGetBareTgid": [_c.POINTER(_integer)],
            "IpcMemGetExportKey": [_ptr, _size, _c.c_char_p, _size, _u64],
            "IpcMemSetImportPid": [_c.c_char_p, _c.POINTER(_integer), _size],
            "IpcMemImportByKey": [_c.POINTER(_ptr), _c.c_char_p, _u64],
            "IpcMemClose": [_c.c_char_p],
        }
        for name, argtypes in sigs.items():
            fn = getattr(_sdk, "aclrt" + name)
            fn.argtypes = argtypes
            fn.restype = _integer
        _ACL_READY = True

    def call(name: str, *args):
        rc = getattr(_sdk, "aclrt" + name)(*args)
        if rc != 0:
            raise RuntimeError(f"aclrt{name} failed with rc={rc}")

    def key_for(name: str, *args) -> bytes:
        buf = _c.create_string_buffer(65)
        call(name, *args, buf, len(buf), 0)
        return buf.raw

    return call, _integer, key_for, _ptr, _ref


def _aligned(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


class SharedRailWorkspace:
    """Process-lifetime 4-rank UB_MEM symmetric buffer + <= 3 Same-Lane cross-PCIe IPC mappings.

    Multiple MoE configurations (e.g., 40-106 target layers + speculative draft layers) sub-allocate
    2 MiB-aligned slices from a single workspace pool without allocating extra IPC mappings or ATU entries.
    """

    def __init__(
        self,
        rank_or_native: Any,
        ub4_group_or_rank: Any,
        store_or_ub4_group: Any,
        store: dist.Store | None = None,
        *,
        total_bytes: int = 512 * 1024 * 1024,
        prefix: str = "megamoe_rail2l_pool",
    ):
        if isinstance(rank_or_native, int):
            native_api = get_native_backend()
            rank = rank_or_native
            ub4_group = ub4_group_or_rank
            kv_store = store_or_ub4_group
        else:
            native_api = rank_or_native if rank_or_native is not None else get_native_backend()
            rank = int(ub4_group_or_rank)
            ub4_group = store_or_ub4_group
            assert store is not None, "store is required when passing native_api explicitly"
            kv_store = store

        call, integer, key_for, ptr, ref = _get_acl_ipc()
        assert total_bytes % (2 * 1024 * 1024) == 0, "total_bytes must be a multiple of 2 MiB"

        self._call = call
        self.native = native_api
        self.rank = rank
        self.lane = rank % 4
        self.total_bytes = total_bytes

        comm_name = ub4_group._get_backend(torch.device("npu")).get_hccl_comm_name(self.lane)
        self.ub = native_api.SymmBuffer(self.lane, 4, comm_name, total_bytes)
        self.buffer = self.ub.buffer

        self.peer_addr_by_rank: dict[int, int] = {rank: self.buffer.data_ptr()}
        world = dist.get_world_size()
        partners = [rank ^ hop for hop in (4, 8, 12) if (rank ^ hop) < world]
        self.export_key = None
        self.imported_keys = []

        if partners:
            pid = integer()
            call("DeviceGetBareTgid", ref(pid))
            kv_store.set(f"{prefix}/pid/{rank}", str(pid.value))
            dist.barrier()
            pids = (integer * len(partners))(*(int(kv_store.get(f"{prefix}/pid/{p}")) for p in partners))

            self.export_key = key_for("IpcMemGetExportKey", ptr(self.buffer.data_ptr()), total_bytes)
            call("IpcMemSetImportPid", self.export_key, pids, len(partners))
            kv_store.set(f"{prefix}/mem/{rank}", self.export_key.hex())
            dist.barrier()

            for other in partners:
                key = bytes.fromhex(kv_store.get(f"{prefix}/mem/{other}").decode())
                address = ptr()
                call("IpcMemImportByKey", ref(address), key, 1)
                self.imported_keys.append(key)
                self.peer_addr_by_rank[other] = address.value

        self._l2_scrubber = torch.zeros((256 * 1024 * 1024,), dtype=torch.uint8, device="npu")
        self.active_layout_key = None
        self._slice_offsets: dict[tuple, tuple[int, int]] = {}
        self._next_slice_offset = 0
        self.buffer.zero_()
        self._l2_scrubber.add_(1)
        torch.npu.synchronize()
        dist.barrier()

    @property
    def allocated_bytes(self) -> int:
        return self._next_slice_offset

    def allocate_slice(self, layout_key: tuple, slice_bytes: int) -> int:
        aligned_bytes = _aligned(slice_bytes, 2 * 1024 * 1024)
        existing = self._slice_offsets.get(layout_key)
        if existing is not None:
            off, prev_bytes = existing
            assert aligned_bytes <= prev_bytes, (
                f"Layout {layout_key} requested {aligned_bytes} B > previous {prev_bytes} B"
            )
            return off
        off = self._next_slice_offset
        if off + aligned_bytes > self.total_bytes:
            raise RuntimeError(
                f"SharedRailWorkspace exhausted: requested {aligned_bytes} B at offset {off} "
                f"(pool total={self.total_bytes} B, allocated layouts={len(self._slice_offsets)})"
            )
        self._slice_offsets[layout_key] = (off, aligned_bytes)
        self._next_slice_offset = off + aligned_bytes
        torch.npu.synchronize()
        dist.barrier()
        self.buffer[off : off + aligned_bytes].zero_()
        self._l2_scrubber.add_(1)
        torch.npu.synchronize()
        dist.barrier()
        self.active_layout_key = layout_key
        return off

    def reset_for_layout(self, layout_key: tuple, used_bytes: int) -> None:
        if self.active_layout_key == layout_key:
            return
        torch.npu.synchronize()
        dist.barrier()
        self.buffer[:used_bytes].zero_()
        self._l2_scrubber.add_(1)
        torch.npu.synchronize()
        dist.barrier()
        self.active_layout_key = layout_key

    def close(self) -> None:
        torch.npu.synchronize()
        dist.barrier()
        for key in self.imported_keys:
            self._call("IpcMemClose", key)
        self.imported_keys.clear()
        dist.barrier()
        if self.export_key is not None:
            self._call("IpcMemClose", self.export_key)
            self.export_key = None


def pack_w4a4_routed_weights(
    w13_q_u8: torch.Tensor,
    w13_sf_i16: torch.Tensor,
    w2_q_u8: torch.Tensor,
    w2_sf_i16: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Pack routed (or homogeneous shared) MXFP4 weights into Ascend 950PR direct GM->L1B FRACTAL_NZ layout."""
    is_shared = w13_q_u8.dim() == 2
    if is_shared:
        w13_q_u8 = w13_q_u8.unsqueeze(0)
        w13_sf_i16 = w13_sf_i16.unsqueeze(0)
        w2_q_u8 = w2_q_u8.unsqueeze(0)
        w2_sf_i16 = w2_sf_i16.unsqueeze(0)

    if w13_sf_i16.dtype != torch.int16:
        w13_sf_i16 = w13_sf_i16.contiguous().view(torch.int16)
    if w2_sf_i16.dtype != torch.int16:
        w2_sf_i16 = w2_sf_i16.contiguous().view(torch.int16)

    e_loc, two_i, h_half = w13_q_u8.shape
    i_dim = two_i // 2
    h_dim = h_half * 2
    assert w2_q_u8.shape == (e_loc, h_dim, i_dim // 2)
    assert w13_sf_i16.shape == (e_loc, two_i, h_dim // 64)
    assert w2_sf_i16.shape == (e_loc, h_dim, i_dim // 64)

    num_n1 = i_dim // 128
    num_n2 = h_dim // 256

    w1_gate = w13_q_u8[:, :i_dim, :].reshape(e_loc, num_n1, 128, h_dim // 64, 32)
    w1_up = w13_q_u8[:, i_dim:, :].reshape(e_loc, num_n1, 128, h_dim // 64, 32)
    w1_intlv = torch.stack((w1_gate, w1_up), dim=2).reshape(e_loc, num_n1, 256, h_dim // 64, 32)
    l1_w_nz = w1_intlv.transpose(-2, -3).contiguous().view(torch.int8)

    s1_gate = w13_sf_i16[:, :i_dim, :].reshape(e_loc, num_n1, 128, h_dim // 64)
    s1_up = w13_sf_i16[:, i_dim:, :].reshape(e_loc, num_n1, 128, h_dim // 64)
    l1_sf = (
        torch.stack((s1_gate, s1_up), dim=2)
        .reshape(e_loc, num_n1, 256, h_dim // 64)
        .transpose(-1, -2)
        .contiguous()
    )

    l2_w_nz = (
        w2_q_u8.reshape(e_loc, num_n2, 256, i_dim // 64, 32)
        .transpose(-2, -3)
        .contiguous()
        .view(torch.int8)
    )
    l2_sf = w2_sf_i16.reshape(e_loc, num_n2, 256, i_dim // 64).transpose(-1, -2).contiguous()

    if is_shared:
        return (l1_w_nz.squeeze(0), l1_sf.squeeze(0)), (l2_w_nz.squeeze(0), l2_sf.squeeze(0))
    return (l1_w_nz, l1_sf), (l2_w_nz, l2_sf)


def pack_w4a8_routed_weights(
    w13_q: torch.Tensor,
    w13_sf: torch.Tensor,
    w2_q: torch.Tensor,
    w2_sf: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Pack routed W4A8 MXFP4 weights + UE8M0 scales (with +6 exponent compensation for AIV0 FP4->FP8 dequant)."""
    block_n = 256
    gran = block_n // 2

    def _norm_sf_i16(sf: torch.Tensor, exp_k32: int) -> torch.Tensor:
        if sf.dtype == torch.float32:
            su = ((sf.view(torch.int32) >> 23) & 0xFF).to(torch.uint8).contiguous()
        else:
            su = sf.contiguous().view(torch.uint8)
        if su.shape[-1] > exp_k32:
            su = su[..., :exp_k32].contiguous()
        return su.view(torch.int16)

    def _interleave(t: torch.Tensor) -> torch.Tensor:
        *batch, n, k = t.shape
        half = n // 2
        num_n_blocks = half // gran
        gate = t[..., :half, :].reshape(*batch, num_n_blocks, gran, k)
        up = t[..., half:, :].reshape(*batch, num_n_blocks, gran, k)
        return torch.stack((gate, up), dim=-3).reshape(*batch, num_n_blocks, block_n, k).contiguous()

    def _reshape_l2(t: torch.Tensor) -> torch.Tensor:
        *batch, n, k = t.shape
        return t.reshape(*batch, n // block_n, block_n, k).contiguous()

    def _bias_fp4_sf(sf_i16: torch.Tensor) -> torch.Tensor:
        exp = sf_i16.view(torch.uint8)
        valid = (exp <= 248) | (exp == 255)
        if not bool(valid.all().item()):
            raise ValueError("W4A8 FP4 weight scale exponent must be in [0..248] or 255")
        exp = torch.where(exp == 255, exp, exp + 6)
        return exp.contiguous().view(torch.int16)

    l1_w_i8 = w13_q.contiguous().view(torch.int8)
    l2_w_i8 = w2_q.contiguous().view(torch.int8)
    l1_sf_i16 = _norm_sf_i16(w13_sf, (l1_w_i8.size(-1) * 2) // 32)
    l2_sf_i16 = _norm_sf_i16(w2_sf, (l2_w_i8.size(-1) * 2) // 32)

    l1_w_out = _interleave(l1_w_i8)
    l1_sf_out = _bias_fp4_sf(_interleave(l1_sf_i16).transpose(-1, -2).contiguous())
    l2_w_out = _reshape_l2(l2_w_i8)
    l2_sf_out = _bias_fp4_sf(_reshape_l2(l2_sf_i16).transpose(-1, -2).contiguous())
    return (l1_w_out, l1_sf_out), (l2_w_out, l2_sf_out)


def pack_w8a8_shared_weights(
    w_gate_fp8: torch.Tensor,
    s_gate_u8: torch.Tensor,
    w_up_fp8: torch.Tensor,
    s_up_u8: torch.Tensor,
    w_down_fp8: torch.Tensor,
    s_down_u8: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Pack W8A8 MXFP8 SharedExpert weights (supporting both 1x32 row UE8M0 and 32x32 block UE8M0)
    into Ascend 950PR direct GM->L1B FRACTAL_NZ + K-major int16 SF layout."""
    i_dim, h_dim = w_gate_fp8.shape
    assert w_up_fp8.shape == (i_dim, h_dim)
    assert w_down_fp8.shape == (h_dim, i_dim)

    def _expand_scale_u8(s: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        if s.dtype == torch.float32:
            su = ((s.view(torch.int32) >> 23) & 0xFF).to(torch.uint8).contiguous()
        else:
            su = s.view(torch.uint8)
        if su.shape == (rows, cols // 32):
            return su.contiguous()
        if su.shape == (rows // 32, cols // 32):
            return su.repeat_interleave(32, dim=0).contiguous()
        raise ValueError(f"Unexpected FP8 scale shape {tuple(su.shape)} for ({rows}, {cols})")

    sg = _expand_scale_u8(s_gate_u8, i_dim, h_dim)
    su = _expand_scale_u8(s_up_u8, i_dim, h_dim)
    sd = _expand_scale_u8(s_down_u8, h_dim, i_dim)

    num_n1 = i_dim // 128
    num_n2 = h_dim // 256

    q1 = torch.stack((w_gate_fp8.view(torch.uint8), w_up_fp8.view(torch.uint8)), dim=0)
    w1_nz = (
        q1.reshape(2, num_n1, 128, h_dim // 32, 32)
        .permute(1, 3, 0, 2, 4)
        .contiguous()
        .view(torch.float8_e4m3fn)
    )
    s1 = torch.stack((sg, su), dim=0)
    s1_k = (
        s1.reshape(2, num_n1, 128, h_dim // 64, 2)
        .view(torch.int16)
        .squeeze(-1)
        .permute(1, 3, 0, 2)
        .contiguous()
    )

    w2_nz = (
        w_down_fp8.view(torch.uint8)
        .reshape(num_n2, 256, i_dim // 32, 32)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(torch.float8_e4m3fn)
    )
    s2_k = (
        sd.reshape(num_n2, 256, i_dim // 64, 2)
        .view(torch.int16)
        .squeeze(-1)
        .permute(0, 2, 1)
        .contiguous()
    )
    return (w1_nz, s1_k), (w2_nz, s2_k)


def pack_w8a8_routed_weights(
    w13_fp8: torch.Tensor,
    w13_sf: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_sf: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Pack routed (or homogeneous shared) W8A8 MXFP8 weights + UE8M0 scales into
    Ascend 950PR direct GM->L1B FRACTAL_NZ + K-major int16 SF layout."""
    is_shared = w13_fp8.dim() == 2
    if is_shared:
        w13_fp8 = w13_fp8.unsqueeze(0)
        w13_sf = w13_sf.unsqueeze(0)
        w2_fp8 = w2_fp8.unsqueeze(0)
        w2_sf = w2_sf.unsqueeze(0)

    w13_u8 = w13_fp8.contiguous().view(torch.uint8)
    w2_u8 = w2_fp8.contiguous().view(torch.uint8)
    e_loc, two_i, h_dim = w13_u8.shape
    i_dim = two_i // 2
    assert two_i == 2 * i_dim and i_dim % 128 == 0 and h_dim % 256 == 0, (
        f"Unexpected W8A8 w13 shape {tuple(w13_u8.shape)}"
    )
    assert w2_u8.shape == (e_loc, h_dim, i_dim), (
        f"Unexpected W8A8 w2 shape {tuple(w2_u8.shape)} for ({e_loc}, {h_dim}, {i_dim})"
    )

    def _expand_batch_scale_u8(s: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        if s.dtype == torch.float32:
            su = ((s.contiguous().view(torch.int32) >> 23) & 0xFF).to(torch.uint8).contiguous()
        else:
            su = s.contiguous().view(torch.uint8)
        if su.dim() == 4 and su.shape == (e_loc, rows, cols // 64, 2):
            return su.reshape(e_loc, rows, cols // 32).contiguous()
        if su.shape == (e_loc, rows, cols // 32):
            return su
        if su.shape == (e_loc, rows // 32, cols // 32):
            return su.repeat_interleave(32, dim=1).contiguous()
        raise ValueError(f"Unexpected routed FP8 scale shape {tuple(su.shape)} for ({e_loc}, {rows}, {cols})")

    s13_u8 = _expand_batch_scale_u8(w13_sf, two_i, h_dim)
    s2_u8 = _expand_batch_scale_u8(w2_sf, h_dim, i_dim)

    num_n1 = i_dim // 128
    num_n2 = h_dim // 256
    fp8_dtype = getattr(torch, "float8_e4m3fn", torch.uint8)

    q1 = torch.stack((w13_u8[:, :i_dim, :], w13_u8[:, i_dim:, :]), dim=1)
    w1_nz = (
        q1.reshape(e_loc, 2, num_n1, 128, h_dim // 32, 32)
        .permute(0, 2, 4, 1, 3, 5)
        .contiguous()
        .view(fp8_dtype)
    )
    s1 = torch.stack((s13_u8[:, :i_dim, :], s13_u8[:, i_dim:, :]), dim=1)
    s1_k = (
        s1.reshape(e_loc, 2, num_n1, 128, h_dim // 64, 2)
        .contiguous()
        .view(torch.int16)
        .squeeze(-1)
        .permute(0, 2, 4, 1, 3)
        .contiguous()
    )

    w2_nz = (
        w2_u8.reshape(e_loc, num_n2, 256, i_dim // 32, 32)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .view(fp8_dtype)
    )
    s2_k = (
        s2_u8.reshape(e_loc, num_n2, 256, i_dim // 64, 2)
        .contiguous()
        .view(torch.int16)
        .squeeze(-1)
        .permute(0, 1, 3, 2)
        .contiguous()
    )

    if is_shared:
        return (w1_nz.squeeze(0), s1_k.squeeze(0)), (w2_nz.squeeze(0), s2_k.squeeze(0))
    return (w1_nz, s1_k), (w2_nz, s2_k)


class RailAsync2LevelBuffer:
    """Single-kernel 2-level non-UB_MEM MegaMoE + Full Sublayer Fusion execution buffer
    (`EP4 / EP8 / EP16`, `W4A8` / `W4A4` / `W8A8` + mixed `W8A8` shared, 100% `NPUGraph / ACLGraph` capturable)."""

    SCORING_MODES = {
        "softmax": 0,
        "sigmoid": 1,
        "sqrtsoftplus": 2,
    }

    def __init__(
        self,
        rank_or_native: Any,
        max_rows_or_rank: int,
        ub4_group_or_max_rows: Any,
        store_or_ub4_group: Any,
        store: dist.Store | None = None,
        *,
        ep_size: int = 16,
        logical_experts: int = 384,
        topk: int = 6,
        hidden: int = 5120,
        intermediate_hidden: int = 2304,
        quant_mode: str = "w4a8_mxfp",
        return_mode: str = "int8_group64",
        activation_clamp: float = 10.0,
        num_shared_experts: int = 0,
        slots_per_card: int | None = None,
        shared_pool: SharedRailWorkspace | None = None,
    ):
        if isinstance(rank_or_native, int):
            native_api = get_native_backend()
            rank = rank_or_native
            max_rows = int(max_rows_or_rank)
            ub4_group = ub4_group_or_max_rows
            kv_store = store_or_ub4_group
        else:
            native_api = rank_or_native if rank_or_native is not None else get_native_backend()
            rank = int(max_rows_or_rank)
            max_rows = int(ub4_group_or_max_rows)
            ub4_group = store_or_ub4_group
            assert store is not None, "store is required when passing native_api explicitly"
            kv_store = store

        call, integer, key_for, ptr, ref = _get_acl_ipc()

        assert ep_size in (4, 8, 16), f"Unsupported ep_size={ep_size}; expected 4, 8, or 16"
        assert quant_mode in ("w4a8_mxfp", "w4a4_mxfp4", "w8a8_mxfp8"), f"Unsupported quant_mode={quant_mode}"
        assert return_mode in ("int8_group64", "bf16_exact"), f"Unsupported return_mode={return_mode}"
        assert 1 <= max_rows <= 128, f"max_rows={max_rows} must be in [1..128]"
        assert hidden % 512 == 0 and intermediate_hidden % 128 == 0

        self._call = call
        self.native = native_api
        self.rank = rank
        self.ep_size = ep_size
        self.num_domains = ep_size // 4
        self.local_ep_rank = rank % ep_size
        self.lane = self.local_ep_rank % 4
        self.domain = self.local_ep_rank // 4
        self.max_rows = max_rows
        self.logical_experts = logical_experts
        self.domain_experts = (
            4 * slots_per_card if slots_per_card is not None else (logical_experts // self.num_domains)
        )
        self.slots = self.domain_experts // 4
        self.topk = topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.quant_mode = quant_mode
        self.return_mode = return_mode
        self.activation_clamp = activation_clamp
        self.num_shared_experts = num_shared_experts

        is_fp4 = quant_mode == "w4a4_mxfp4"
        is_w8a8 = quant_mode == "w8a8_mxfp8"
        is_ret_bf16 = return_mode == "bf16_exact"
        panel_cols = hidden // 2
        wire_half_bytes = (panel_cols * 2) if is_ret_bf16 else (panel_cols + (panel_cols // 64) * 4)
        self.half_packet_bytes = _aligned(wire_half_bytes, kL2SectorBytes)
        self.packet_bytes = 2 * self.half_packet_bytes
        self.act_row_bytes = (hidden // 2) if is_fp4 else hidden
        self.sf_row_bytes = hidden // 32
        self.physical_experts = self.num_domains * self.domain_experts
        assert self.logical_experts <= self.physical_experts, (
            f"logical_experts={self.logical_experts} > physical_experts={self.physical_experts}"
        )
        gate_stride_elems = _aligned(self.logical_experts, 64)

        native_dtype_tag = "fp4xfp4" if is_fp4 else ("fp8xfp8" if is_w8a8 else "fp8xfp4")
        ws_bytes, _ = native_api.get_symm_buffer_size_for_mega_moe(
            4,
            self.domain_experts,
            self.num_domains * max_rows,
            topk,
            hidden,
            intermediate_hidden,
            native_dtype_tag,
            "swiglu",
            num_shared_experts,
        )
        inbox_bytes = _aligned(4 * self.num_domains * max_rows * self.packet_bytes, kBufferAlignBytes)
        entry_act_bytes = _aligned(max_rows * self.act_row_bytes, kBufferAlignBytes)
        entry_sf_bytes = _aligned(max_rows * self.sf_row_bytes, kBufferAlignBytes)
        norm_bf16_bytes = _aligned(max_rows * hidden * 2, kBufferAlignBytes)
        gate_logits_bytes = _aligned(max_rows * gate_stride_elems * 4, kBufferAlignBytes)
        sh_fp8_l1_act_bytes = _aligned(max_rows * hidden, kBufferAlignBytes)
        sh_fp8_l1_sf_bytes = _aligned(max_rows * (hidden // 32), kBufferAlignBytes)
        sh_fp8_l2_act_bytes = _aligned(256 * intermediate_hidden, kBufferAlignBytes)
        sh_fp8_l2_sf_bytes = _aligned(256 * (intermediate_hidden // 32), kBufferAlignBytes)
        tp2_inbox_bytes = _aligned(4 * max_rows * hidden * 2, kBufferAlignBytes)
        trailer_bytes = (
            kRailControlBytes
            + inbox_bytes
            + entry_act_bytes
            + entry_sf_bytes
            + norm_bf16_bytes
            + gate_logits_bytes
            + sh_fp8_l1_act_bytes
            + sh_fp8_l1_sf_bytes
            + sh_fp8_l2_act_bytes
            + sh_fp8_l2_sf_bytes
            + 2 * tp2_inbox_bytes
        )
        total_bytes = _aligned(ws_bytes + trailer_bytes, 2 * 1024 * 1024)

        self._owns_ipc = shared_pool is None
        if shared_pool is not None:
            layout_key = (
                ws_bytes,
                total_bytes,
                ep_size,
                self.logical_experts,
                self.domain_experts,
                max_rows,
                topk,
                hidden,
                intermediate_hidden,
                num_shared_experts,
                quant_mode,
                return_mode,
            )
            slice_off = shared_pool.allocate_slice(layout_key, total_bytes)
            self.ub = shared_pool.ub
            self.buffer = shared_pool.buffer[slice_off : slice_off + total_bytes]
            self.sym_buffer_ptrs = [p + slice_off for p in shared_pool.ub.buffer_ptrs]
            self.full_tensor = self.buffer
            self.ws_bytes = ws_bytes
            self.sym_bytes = ws_bytes
            self.abi_output = torch.empty(
                (self.num_domains * max_rows, hidden), device="npu", dtype=torch.bfloat16
            )
            self.ctl_words = self.buffer[ws_bytes : ws_bytes + 128].view(torch.int64)
            self.sublayer_words = self.buffer[
                ws_bytes + kRailSublayerDescOffsetBytes : ws_bytes + kRailSublayerDescOffsetBytes + 96
            ].view(torch.int64)
            self.rail_peers = [0] * 4
            self.rail_peers[self.domain] = self.buffer.data_ptr()
            hops = tuple(4 * h for h in range(1, self.num_domains))
            for hop in hops:
                other = rank ^ hop
                self.rail_peers[(other % ep_size) // 4] = shared_pool.peer_addr_by_rank[other] + slice_off
            self.export_key = None
            self.imported_keys = []
            init_desc = [*self.rail_peers, self.domain, 0, 0, 0, 0, 0, 0, 0, self.lane, 0, 0, 0]
            self.ctl_words[: len(init_desc)].copy_(torch.tensor(init_desc, dtype=torch.int64, device="npu"))
            torch.npu.synchronize()
            return

        comm_name = ub4_group._get_backend(torch.device("npu")).get_hccl_comm_name(self.lane)
        self.ub = native_api.SymmBuffer(self.lane, 4, comm_name, total_bytes)
        self.buffer = self.ub.buffer
        self.sym_buffer_ptrs = list(self.ub.buffer_ptrs)
        self.full_tensor = self.buffer
        self.ws_bytes = ws_bytes
        self.sym_bytes = ws_bytes

        self.abi_output = torch.empty((self.num_domains * max_rows, hidden), device="npu", dtype=torch.bfloat16)
        self.ctl_words = self.buffer[ws_bytes : ws_bytes + 128].view(torch.int64)
        self.sublayer_words = self.buffer[
            ws_bytes + kRailSublayerDescOffsetBytes : ws_bytes + kRailSublayerDescOffsetBytes + 96
        ].view(torch.int64)

        self.rail_peers = [0] * 4
        self.rail_peers[self.domain] = self.buffer.data_ptr()
        hops = tuple(4 * h for h in range(1, self.num_domains))
        partners = [rank ^ hop for hop in hops]

        self.export_key = None
        self.imported_keys = []
        if partners:
            pid = integer()
            call("DeviceGetBareTgid", ref(pid))
            kv_store.set(f"rail2l/pid/{rank}", str(pid.value))
            dist.barrier()
            pids = (integer * len(partners))(*(int(kv_store.get(f"rail2l/pid/{p}")) for p in partners))

            self.export_key = key_for("IpcMemGetExportKey", ptr(self.buffer.data_ptr()), total_bytes)
            call("IpcMemSetImportPid", self.export_key, pids, len(partners))
            kv_store.set(f"rail2l/mem/{rank}", self.export_key.hex())
            dist.barrier()

            for other in partners:
                key = bytes.fromhex(kv_store.get(f"rail2l/mem/{other}").decode())
                address = ptr()
                call("IpcMemImportByKey", ref(address), key, 1)
                self.imported_keys.append(key)
                self.rail_peers[(other % ep_size) // 4] = address.value

        self.buffer.zero_()
        init_desc = [*self.rail_peers, self.domain, 0, 0, 0, 0, 0, 0, 0, self.lane, 0, 0, 0]
        self.ctl_words[: len(init_desc)].copy_(torch.tensor(init_desc, dtype=torch.int64, device="npu"))
        scrubber = torch.zeros((256 * 1024 * 1024,), dtype=torch.uint8, device="npu")
        scrubber.add_(1)
        del scrubber
        torch.npu.synchronize()
        dist.barrier()

    @classmethod
    def for_w4a8_384e_top6(
        cls,
        rank_or_native: Any,
        max_rows_or_rank: int,
        ub4_group_or_max_rows: Any,
        store_or_ub4_group: Any,
        store: dist.Store | None = None,
        *,
        slots_per_card: int = 24,
        num_shared_experts: int = 0,
        return_mode: str = "int8_group64",
        ep_size: int = 16,
        shared_pool: SharedRailWorkspace | None = None,
    ) -> "RailAsync2LevelBuffer":
        return cls(
            rank_or_native,
            max_rows_or_rank,
            ub4_group_or_max_rows,
            store_or_ub4_group,
            store,
            ep_size=ep_size,
            logical_experts=24 * ep_size,
            topk=6,
            hidden=5120,
            intermediate_hidden=2304,
            quant_mode="w4a8_mxfp",
            return_mode=return_mode,
            activation_clamp=10.0,
            num_shared_experts=num_shared_experts,
            slots_per_card=slots_per_card,
            shared_pool=shared_pool,
        )

    @classmethod
    def for_w4a8_128e_top3(
        cls,
        rank_or_native: Any,
        max_rows_or_rank: int,
        ub4_group_or_max_rows: Any,
        store_or_ub4_group: Any,
        store: dist.Store | None = None,
        *,
        slots_per_card: int = 8,
        num_shared_experts: int = 1,
        return_mode: str = "int8_group64",
        ep_size: int = 16,
        shared_pool: SharedRailWorkspace | None = None,
    ) -> "RailAsync2LevelBuffer":
        return cls(
            rank_or_native,
            max_rows_or_rank,
            ub4_group_or_max_rows,
            store_or_ub4_group,
            store,
            ep_size=ep_size,
            logical_experts=8 * ep_size,
            topk=3,
            hidden=5120,
            intermediate_hidden=2304,
            quant_mode="w4a8_mxfp",
            return_mode=return_mode,
            activation_clamp=10.0,
            num_shared_experts=num_shared_experts,
            slots_per_card=slots_per_card,
            shared_pool=shared_pool,
        )

    @classmethod
    def for_w4a4_256e_top8(
        cls,
        rank_or_native: Any,
        max_rows_or_rank: int,
        ub4_group_or_max_rows: Any,
        store_or_ub4_group: Any,
        store: dist.Store | None = None,
        *,
        ep_size: int = 16,
        return_mode: str = "int8_group64",
        num_shared_experts: int = 0,
        slots_per_card: int | None = None,
        shared_pool: SharedRailWorkspace | None = None,
    ) -> "RailAsync2LevelBuffer":
        return cls(
            rank_or_native,
            max_rows_or_rank,
            ub4_group_or_max_rows,
            store_or_ub4_group,
            store,
            ep_size=ep_size,
            logical_experts=16 * ep_size,
            topk=8,
            hidden=6144,
            intermediate_hidden=2048,
            quant_mode="w4a4_mxfp4",
            return_mode=return_mode,
            activation_clamp=3.402823466e38,
            num_shared_experts=num_shared_experts,
            slots_per_card=slots_per_card,
            shared_pool=shared_pool,
        )

    @classmethod
    def for_w8a8_256e_top8(
        cls,
        rank_or_native: Any,
        max_rows_or_rank: int,
        ub4_group_or_max_rows: Any,
        store_or_ub4_group: Any,
        store: dist.Store | None = None,
        *,
        ep_size: int = 16,
        return_mode: str = "int8_group64",
        num_shared_experts: int = 0,
        slots_per_card: int | None = None,
        shared_pool: SharedRailWorkspace | None = None,
    ) -> "RailAsync2LevelBuffer":
        return cls(
            rank_or_native,
            max_rows_or_rank,
            ub4_group_or_max_rows,
            store_or_ub4_group,
            store,
            ep_size=ep_size,
            logical_experts=16 * ep_size,
            topk=8,
            hidden=6144,
            intermediate_hidden=2048,
            quant_mode="w8a8_mxfp8",
            return_mode=return_mode,
            activation_clamp=3.402823466e38,
            num_shared_experts=num_shared_experts,
            slots_per_card=slots_per_card,
            shared_pool=shared_pool,
        )

    def ensure_precompiled(self, precise: bool = True) -> None:
        compile_key = (
            self.num_domains,
            self.logical_experts,
            self.domain_experts,
            self.max_rows,
            self.topk,
            self.hidden,
            self.intermediate_hidden,
            self.num_shared_experts,
            self.quant_mode,
            self.return_mode,
            bool(precise),
        )
        if compile_key in _WARMED_COMPILE_KEYS:
            return
        torch.npu.synchronize()
        if dist.is_initialized():
            dist.barrier()
        if hasattr(self.native, "precompile_2level_mega_moe"):
            is_rank0 = (not dist.is_initialized()) or (dist.get_rank() == 0)
            pre_args = (
                self.num_domains * self.max_rows,
                self.domain_experts,
                self.topk,
                self.hidden,
                self.intermediate_hidden,
                self.num_shared_experts,
                self.num_domains,
                self.quant_mode,
                self.return_mode,
                not precise,
                self.logical_experts,
            )
            if is_rank0:
                self.native.precompile_2level_mega_moe(*pre_args)
            if dist.is_initialized():
                dist.barrier()
            if not is_rank0:
                self.native.precompile_2level_mega_moe(*pre_args)
            if dist.is_initialized():
                dist.barrier()
        _WARMED_COMPILE_KEYS.add(compile_key)

    def run_direct(
        self,
        routed_weights,
        x_or_q: torch.Tensor,
        sf: torch.Tensor | None,
        ids: torch.Tensor | None,
        gates: torch.Tensor | None,
        out: torch.Tensor,
        *,
        precise: bool = True,
        shared_weights=None,
        expert_table: torch.Tensor | None = None,
        table_period: int | None = None,
        mirror_lookup: torch.Tensor | None = None,
        shared_out: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
        runtime_rows: int | None = None,
    ) -> None:
        """Zero-copy, 100% ACLGraph-capturable direct Routed-MoE launch."""
        rows = int(out.shape[0] if runtime_rows is None else runtime_rows)
        tp = int((len(expert_table) if expert_table is not None else 0) if table_period is None else table_period)
        sh_l1, sh_l2 = (shared_weights if shared_weights is not None else (None, None))
        self.native.launch_2level_mega_moe(
            self.abi_output,
            *routed_weights,
            sh_l1,
            sh_l2,
            None,
            self.buffer,
            self.sym_buffer_ptrs,
            self.lane,
            self.num_domains * self.max_rows,
            self.domain_experts,
            self.topk,
            self.hidden,
            self.intermediate_hidden,
            self.num_shared_experts,
            self.num_domains,
            self.quant_mode,
            self.return_mode,
            self.activation_clamp,
            not precise,
            x_or_q,
            sf,
            ids,
            gates,
            out,
            expert_table,
            tp,
            mirror_lookup,
            rows,
            shared_out,
            active_mask,
            False,
            None,
            None,
            None,
            None,
            None,
            None,
            1e-6,
            1.0,
            0,
            self.logical_experts,
        )

    def run_sublayer_direct(
        self,
        routed_weights,
        x_bf16: torch.Tensor,
        out_bf16: torch.Tensor,
        *,
        precise: bool = True,
        shared_weights=None,
        rms_weight: torch.Tensor | None = None,
        rms_eps: float = 1e-6,
        residual_in: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
        gate_weight: torch.Tensor | None = None,
        gate_bias: torch.Tensor | None = None,
        scoring_func: str = "sigmoid",
        renormalize: bool = True,
        routed_scaling_factor: float = 1.0,
        exit_residual: torch.Tensor | None = None,
        shared_is_fp8: bool = False,
        ids: torch.Tensor | None = None,
        gates: torch.Tensor | None = None,
        export_routes: bool = False,
        expert_table: torch.Tensor | None = None,
        table_period: int | None = None,
        mirror_lookup: torch.Tensor | None = None,
        shared_out: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
        runtime_rows: int | None = None,
        tp2_rs_full_x: torch.Tensor | None = None,
        next_rms_weight: torch.Tensor | None = None,
        next_rms_eps: float = 1e-5,
        next_ag_out: torch.Tensor | None = None,
        tp2_local_rows: int | None = None,
        skip_idle_local: bool = False,
    ) -> None:
        """Zero-copy, 100% ACLGraph-capturable Full MoE Sublayer (+ optional TP2 UB2 RS/AG & Idle-DP bypass) launch."""
        rows = int(out_bf16.shape[0] if runtime_rows is None else runtime_rows)
        local_sp_rows = int(rows if tp2_local_rows is None else tp2_local_rows)
        tp = int((len(expert_table) if expert_table is not None else 0) if table_period is None else table_period)
        scoring_mode = self.SCORING_MODES[scoring_func]
        flags = (
            (scoring_mode & 0xF)
            | ((1 if renormalize else 0) << 4)
            | ((1 if shared_is_fp8 else 0) << 5)
            | ((1 if export_routes else 0) << 6)
            | ((1 if skip_idle_local else 0) << 7)
        )
        sh_l1, sh_l2 = (shared_weights if shared_weights is not None else (None, None))
        self.native.launch_2level_mega_moe(
            self.abi_output,
            *routed_weights,
            sh_l1,
            sh_l2,
            None,
            self.buffer,
            self.sym_buffer_ptrs,
            self.lane,
            self.num_domains * self.max_rows,
            self.domain_experts,
            self.topk,
            self.hidden,
            self.intermediate_hidden,
            self.num_shared_experts,
            self.num_domains,
            self.quant_mode,
            self.return_mode,
            self.activation_clamp,
            not precise,
            x_bf16,
            None,
            ids,
            gates,
            out_bf16,
            expert_table,
            tp,
            mirror_lookup,
            rows,
            shared_out,
            active_mask,
            True,
            rms_weight,
            residual_in,
            residual_out,
            gate_weight,
            gate_bias,
            exit_residual,
            float(rms_eps),
            float(routed_scaling_factor),
            int(flags),
            self.logical_experts,
            tp2_rs_full_x,
            next_rms_weight,
            next_ag_out,
            float(next_rms_eps),
            local_sp_rows,
        )

    def close(self) -> None:
        if not getattr(self, "_owns_ipc", True):
            return
        torch.npu.synchronize()
        dist.barrier()
        for key in self.imported_keys:
            self._call("IpcMemClose", key)
        dist.barrier()
        if self.export_key is not None:
            self._call("IpcMemClose", self.export_key)
