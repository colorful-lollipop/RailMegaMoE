# RailMegaMoE

**English** | [简体中文](README_CN.md)

RailMegaMoE is a single-kernel, hierarchical Mixture-of-Experts (MoE) and decoder sublayer fusion library for **Ascend 950PR (`dav-3510`)** NPUs. It scales MegaMoE across `EP4`, `EP8`, and `EP16` with `W4A4` / `W4A8` / `W8A8` routed experts and optional `W8A8` shared experts. All device kernels are compiled at runtime via DeepJIT from a lightweight 16-header C++20 codebase, requiring no kernel compilation during installation.

On 16-NPU Ascend 950PR servers, high-bandwidth `UB_MEM` symmetric memory spans 4-NPU physical islands. Flat 16-way PCIe IPC exhausts PCIe ATU entries, while splitting communication and compute across stages adds launch and synchronization overhead. RailMegaMoE bridges islands with a 2-level rail topology — each NPU maps only its 4-NPU `UB_MEM` domain plus at most 3 same-lane cross-island PCIe peers — fusing the entire MoE sublayer into a single `NPUGraph` / `ACLGraph`-capturable kernel launch.

Despite its compact design (zero warnings across all 21 `dav-3510` ELF variants on CANN 9.2+, backed by a zero-NPU 16-thread bit-exact C++20 emulator), RailMegaMoE delivers up to **2.25×** lower `W4A4` sublayer latency (`97.7 µs` vs `219.9 µs`), up to **3.87×** lower `W8A8` sublayer latency over 16-NPU `HCCL + GroupedMatmul` (**1.67×** median / **2.83×** `P95` over 2-level island `HCCL + UB4 MegaMoE` with dual-stream overlap), and up to **+17.8%** higher pure-decode throughput in `vllm-ascend`.

## Design

```mermaid
flowchart LR
    subgraph Entry
        E1["AddRMSNorm + MX Quant"] --> E2["MegaGate + Top-K"]
    end

    subgraph L1["Level-1 Rail (≤ 3 PCIe IPC)"]
        E2 --> P1["Domain-Deduplicated Push"]
    end

    subgraph L2["Level-2 Island (4-NPU UB_MEM)"]
        P1 --> I1["UB4 Dispatch || SharedExpert"]
        I1 --> I2["FC1 + SwiGLU + 2-Panel FC2"]
        I2 --> I3["Overlapped Return & Merge"]
    end

    subgraph Exit
        I3 --> X1["ResidualAdd (+ Next Norm & UB2 AG)"]
    end
```

- **Two-level rail topology (`4 × UB4 + ≤ 3 IPC`)**: Cross-island tokens are deduplicated and pushed once per destination 4-NPU domain over same-lane PCIe IPC (`rank ^ 4`, `rank ^ 8`, `rank ^ 12`), then fanned out locally over `UB_MEM`. A process-lifetime `SharedRailWorkspace` shares the same `≤ 3` IPC mappings across all model layers.
- **Single-kernel sublayer fusion**: Fuses optional entry `TP2 ReduceScatter`, `[Add]RMSNorm`, dynamic `MXFP4` / `MXFP8` quantization, in-kernel `MegaGate` routing, `SharedExpert` overlapped with dispatch, 2-panel pipelined `FC1 / SwiGLU / FC2` with overlapped return, and optional exit `ResidualAdd + Next-Layer RMSNorm + TP2 AllGather`.
- **Zero-overhead idle-rank bypass**: Under static `NPUGraph` / `ACLGraph` replay (`skip_idle_local=True`), idle DP ranks and all-padding TP2 halves skip local compute and deterministically zero their outputs in-kernel while keeping TP2 peers synchronized, adding zero overhead to active ranks.
- **Flexible return wire format**: Supports compressed `int8_group64` (`-46.9%` PCIe payload, `cos > 0.99998`) for high-batch throughput and lossless `bf16_exact` for maximum numerical fidelity.

## Quick Start

### Requirements

- Linux (`x86_64` or `aarch64`)
- Ascend 950PR (`dav-3510`) with 4-NPU `UB_MEM` islands (`4`, `8`, or `16` NPUs)
- CANN `9.2.0+` (`bisheng`, `ld.lld`, `libascendcl.so`, `libhccl.so`) with `ASCEND_HOME_PATH` set
- Python `>= 3.10`, `torch >= 2.4`, and matching `torch_npu`

> [!NOTE]
> The CPU concurrency emulator (`tests/cpu_emu/run_cpu_ci.py`) requires only `g++ >= 11` (or `clang++ >= 14`) and `python3` — no NPU hardware, CANN driver, or `torch_npu` needed.

### Installation

```bash
git clone https://github.com/colorful-lollipop/RailMegaMoE.git
cd RailMegaMoE

export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
pip install --no-build-isolation -e .
```

## Interfaces

### Minimal Example

```python
import torch
import torch.distributed as dist
import torch_npu
import rail_megamoe as rmm

# 1. Configure stream core limit (28 AIC / 56 AIV) and 4-NPU UB_MEM group
stream = torch.npu.current_stream()
torch.npu.set_stream_limit(stream, vector_num=56, cube_num=28)

rank = dist.get_rank()
store = dist.distributed_c10d._get_default_store()
ub4_group = ...  # 4-rank HCCL groups: [0..3], [4..7], [8..11], [12..15]

# 2. Allocate one process-lifetime workspace (<= 3 PCIe IPC mappings across all layers)
pool = rmm.SharedRailWorkspace(rank, ub4_group, store, total_bytes=512 * 1024 * 1024)
rail = rmm.RailAsync2LevelBuffer.for_w4a4_256e_top8(
    rank, 64, ub4_group, store,
    ep_size=16,
    return_mode="int8_group64",
    num_shared_experts=1,
    shared_pool=pool,
)
rail.ensure_precompiled(precise=True)

# 3. Pack local expert weights once into Ascend 950PR FRACTAL_NZ layout
routed_w = rmm.pack_w4a4_routed_weights(w13_q_u8, w13_sf_i16, w2_q_u8, w2_sf_i16)
shared_w = rmm.pack_w8a8_shared_weights(w_gate_fp8, s_gate_u8, w_up_fp8, s_up_u8, w_down_fp8, s_down_u8)

# 4. Wrap as a torch.compile / NPUGraph-capturable module
active_mask = torch.ones((64,), dtype=torch.uint8, device="npu")
next_norm_id = rmm.register_next_layernorm(next_input_norm_weight, eps=1e-5)

sublayer = rmm.RailMegaMoESublayer(
    rmm.RegisteredSublayer(
        buffer=rail,
        routed_weights=routed_w,
        shared_weights=shared_w,
        rms_weight=post_attn_norm_weight,
        rms_eps=1e-5,
        gate_weight=router_weight_bf16,
        gate_bias=router_bias_fp32,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=2.5,
        shared_is_fp8=True,
        fuse_exit_residual=True,
        skip_idle_local=True,
        persistent_active_mask=active_mask,
    ),
    next_norm_id=next_norm_id,
)

# 5. Execute eagerly or capture inside torch.npu.NPUGraph
next_ag_hidden, next_residual = sublayer(hidden_shard_bf16, residual_shard_bf16)
```

For production `vllm-ascend` integration (`TP2 × DP8 × EP16`, zero-duplicate-HBM weight release, Amdahl breakdown, and accuracy/PD troubleshooting), see [`examples/vllm_ascend/README.md`](examples/vllm_ascend/README.md).

### Core APIs

- **Workspace & Buffer**
  - `SharedRailWorkspace`: Process-lifetime 4-NPU `UB_MEM` pool and `≤ 3` same-lane PCIe IPC mappings shared across layers (including mixed `W4A4` target + `W8A8` speculative draft models).
  - `RailAsync2LevelBuffer`: Execution buffer supporting generic shapes plus presets `for_w4a4_256e_top8`, `for_w8a8_256e_top8`, `for_w4a8_384e_top6`, and `for_w4a8_128e_top3`; provides `ensure_precompiled`, `run_direct`, and `run_sublayer_direct`.
- **Weight Packing**
  - `pack_w4a4_routed_weights`: Pack routed (or homogeneous shared) `MXFP4` weights into `FRACTAL_NZ`.
  - `pack_w8a8_routed_weights`: Pack routed (or homogeneous shared) `W8A8` `MXFP8` weights and `UE8M0` scales into direct `GM -> L1B` `FRACTAL_NZ`.
  - `pack_w4a8_routed_weights`: Pack `W4A8` `MXFP4` weights and `UE8M0` scales.
  - `pack_w8a8_shared_weights`: Pack `W8A8` `MXFP8` shared expert weights (`1×32` row or `32×32` block `UE8M0` scales).
- **PyTorch Custom Ops & Module**
  - `torch.ops.rail_megamoe.sublayer`: Full MoE sublayer (`[Add]RMSNorm` + `MegaGate` + `SharedExpert` + `RoutedMoE` + optional exit `ResidualAdd`).
  - `torch.ops.rail_megamoe.sublayer_ag`: Full MoE sublayer + exit `ResidualAdd` + next-layer `RMSNorm` + intra-UB2 `TP2 AllGather`.
  - `torch.ops.rail_megamoe.sublayer_rs`: Intra-UB2 `TP2 ReduceScatter` + full MoE sublayer.
  - `RailMegaMoESublayer` / `RegisteredSublayer` / `register_sublayer` / `register_next_layernorm` / `clear_registries`: `nn.Module` wrapper and registry helpers for `torch.compile` and `NPUGraph` / `ACLGraph`.

### Supported Configurations

| Dimension | Supported Options |
| --- | --- |
| **Topologies** | `EP4` (`1 × UB4`), `EP8` (`2 × UB4 + 1 IPC`), `EP16` (`4 × UB4 + 3 IPC`) |
| **Precision** | `w4a4_mxfp4` (`FP4×FP4`), `w8a8_mxfp8` (`FP8×FP8` direct `GM -> L1B`), `w4a8_mxfp` (`FP8×FP4`), plus mixed `W8A8 MXFP8` `SharedExpert` |
| **Return Wire** | `int8_group64` (`-46.9%` PCIe traffic, `cos > 0.99998`), `bf16_exact` (lossless) |
| **Routing** | `softmax`, `sigmoid`, `sqrtsoftplus` (with `gate_bias`, `renormalize`, `routed_scaling_factor`) |
| **Placement** | Uniform (`E_phys == E_logical`) or hot-expert replicas (`expert_table` + `table_period`) |
| **Execution** | Eager, `torch.npu.NPUGraph` / `ACLGraph`, `torch.compile` |

### Environment Variables & Notices

- `RAIL_MEGAMOE_JIT_CACHE_DIR` (or `DG_JIT_CACHE_DIR`): Directory for cached JIT-compiled `dav-3510` kernel ELFs (default: `~/.cache/deep_gemm`).
- `DG_NUM_AI_CORES`: Override AI Cube core count (`4`–`64`, default: `28`).
- `ASCEND_LAUNCH_BLOCKING`: Set to `1` to synchronize after every launch for debugging.
- `MEGAMOE_PROFILE_CYCLES`: Set to `1` to enable in-kernel cycle profiling.
- `RAIL_MEGAMOE_SKIP_EXT_BUILD`: Set to `1` to skip building the C++ extension (for pure-Python packaging or CPU-only CI).

> [!IMPORTANT]
> 1. Call `torch.npu.set_stream_limit(stream, vector_num=56, cube_num=28)` on the execution stream so intra-kernel barriers match the `28 AIC / 56 AIV` launch geometry.
> 2. Always share a single `SharedRailWorkspace` across all `RailAsync2LevelBuffer` instances in a process to stay within `≤ 3` PCIe IPC mappings per NPU.

## Performance

Measured on a 16-NPU Ascend 950PR (`dav-3510`) node under `NPUGraph` replay, reporting the worst-case (`MAX`) latency across all 16 ranks.

### W4A4 Routed + W8A8 Shared

256 routed experts (`Top-8`) + 1 shared expert, `H = 6144`, `I = 2048`, `TP2 × DP8 × EP16`, full sublayer + next-layer `RMSNorm` + UB2 `AllGather` (MTP=3, 4 tokens/request):

| Concurrency | Rows / Rank | Active DP | Multi-Op Baseline (µs) | RailMegaMoE (µs) | Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `C = 1` | 2 | 1 / 8 | 219.9 | **97.7** | **2.25×** |
| `C = 2` | 2 | 2 / 8 | 220.4 | **101.8** | **2.17×** |
| `C = 4` | 2 | 4 / 8 | 221.6 | **104.7** | **2.12×** |
| `C = 8` | 2 | 8 / 8 | 224.2 | **125.9** | **1.78×** |
| `C = 16` | 4 | 8 / 8 | 233.5 | **132.4** | **1.76×** |
| `C = 32` | 8 | 8 / 8 | 258.4 | **146.1** | **1.77×** |
| `C = 64` | 16 | 8 / 8 | 308.6 | **172.6** | **1.79×** |

### W4A8 Routed + W8A8 Shared

`H = 5120`, `I = 2304`, `EP16`, full sublayer fusion:

| Workload | Rows / Rank | Multi-Op Baseline (µs) | RailMegaMoE (µs) | Speedup |
| --- | :---: | :---: | :---: | :---: |
| `384e Top-6` | 1 | 219.9 | **112.4** | **1.96×** |
| `384e Top-6` | 4 | 231.0 | **126.3** | **1.83×** |
| `384e Top-6` | 16 | 281.5 | **166.8** | **1.69×** |
| `128e Top-3` Draft | 4 | 168.0 | **79.6** | **2.11×** |

### W8A8 Routed + W8A8 Shared (Single-Stream & Dual-Stream Overlap)

256 routed experts (`Top-8`, native `W8A8_MXFP8` direct `GM -> L1B`) + 1 `W8A8` shared expert, `H = 6144`, `I = 2048`, `TP2 × DP8 × EP16`, full sublayer + exit `AddRMSNorm` + intra-UB2 `TP2 AllGather`:

| Concurrency | Rows / Rank | Active DP | 16-NPU `HCCL+GMM` 1S / 2S (µs) | 2-Level `HCCL+UB4` 1S / 2S (µs) | RailMegaMoE W8A8 (µs) | vs `HCCL+GMM` (2S) | vs `2-Level UB4` (2S) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C = 1` | 2 | 1 / 8 | 561.2 / 546.7 | 258.1 / 240.9 | **154.6** | **3.54×** | **1.56×** |
| `C = 2` | 2 | 2 / 8 | 558.7 / 545.6 | 297.6 / 282.0 | **198.3** | **2.75×** | **1.42×** |
| `C = 4` | 2 | 4 / 8 | 558.7 / 545.1 | 405.3 / 387.7 | **298.7** | **1.83×** | **1.30×** |
| `B = 1` | 1 | 8 / 8 | 499.5 / 480.3 | 409.3 / 395.2 | **328.0** | **1.46×** | **1.21×** |
| `C = 8` | 2 | 8 / 8 | 563.8 / 545.7 | 456.9 / 433.8 | **358.9** | **1.52×** | **1.21×** |
| `C = 16` | 4 | 8 / 8 | 679.4 / 672.3 | 505.9 / 489.1 | **431.6** | **1.56×** | **1.13×** |
| `C = 32` | 8 | 8 / 8 | 878.3 / 875.1 | 568.1 / 555.2 | **461.7** | **1.90×** | **1.20×** |
| `C = 64` | 16 | 8 / 8 | 1234.2 / 1222.4 | 629.0 / 614.5 | **501.7** | **2.44×** | **1.23×** |
| `C = 128` | 32 | 8 / 8 | 2028.0 / 1986.0 | 719.4 / 698.1 | **524.3** | **3.79×** | **1.33×** |

Running `SharedExpert` on an auxiliary NPU stream alongside `HCCL + GMM` or 2-level `HCCL + UB4 MegaMoE` contends for the same `28 AIC / 56 AIV` cores and HBM3 controllers, saving only `1%–5%` median latency while causing cross-stream tail spikes (`P95 = 1,494.4 µs` on 2-stream `2-Level UB4` and `2,928.1 µs` on 2-stream `HCCL+GMM` at `C = 128`, vs **`528.1 µs` (`2.83×`–`5.54×` lower `P95`)** on single-kernel `RailMegaMoE`).

### End-to-End `vllm-ascend` Decode

On a 78-layer MoE decoder (`75` MoE + `3` dense, `EP16 = DP8 × TP2`, `MTP5`, `FULL_DECODE_ONLY` `ACLGraph`, lossless `bf16_exact`), RailMegaMoE reduces step latency by **8.6%–11.9%** across `C = 1..48`, improves pure-decode throughput by up to **+17.8%** (`1,767.2 -> 2,081.2 tok/s` at `C = 48`), and cuts `ACLGraph` compile time by **42.8%**. See [`examples/vllm_ascend/README.md`](examples/vllm_ascend/README.md) for the full breakdown.

## Verification & Benchmarking

### Zero-NPU C++20 Emulator & 21-ELF Compile Gate

```bash
# Run 16-thread C++20 bit-exact concurrency & NPUGraph emulator (197 cases, 543M+ BF16 elements, 0 NPU required)
python3 tests/cpu_emu/run_cpu_ci.py

# With CANN 9.2+ installed, also verify all 21 dav-3510 ELF variants compile with 0 errors and 0 warnings
python3 tests/cpu_emu/run_cpu_ci.py --compile-cann "$ASCEND_HOME_PATH"
```

### 16-NPU Silicon Tests & Benchmarks

```bash
# End-to-end bit-exactness, NPUGraph replay, and dynamic idle-DP tests
torchrun --nnodes=1 --nproc-per-node=16 tests/test_npu_rail_megamoe.py --out-json npu_verify.json

# Low-to-high concurrency 16-NPU sublayer latency benchmark (W4A4 + W8A8)
torchrun --nnodes=1 --nproc-per-node=16 benchmarks/bench_ep16_sublayer.py --out-json bench_ep16.json

# 16-NPU W8A8_MXFP8 single-stream & dual-stream overlap benchmark vs HCCL+GMM & 2-level UB4 MegaMoE
torchrun --nnodes=1 --nproc-per-node=16 benchmarks/bench_w8a8_vs_hccl_multistream.py --out-json bench_w8a8.json
```

## Acknowledgements

RailMegaMoE is inspired by [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) and [DeepEP](https://github.com/deepseek-ai/DeepEP), and builds upon Ascend JIT and `UB_MEM` primitives from [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend) and [DeepJIT](https://github.com/deepseek-ai/DeepJIT), along with [magic_enum](https://github.com/Neargye/magic_enum). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for full notices.

## License

This repository is released under the [MIT License](LICENSE).
