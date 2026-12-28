# RailMegaMoE

**English** | [简体中文](README_CN.md)

**RailMegaMoE** is a single-kernel, 2-level hierarchical tile-pipelined Mixture-of-Experts (MoE) and full sublayer fusion library for **Ascend 950PR (`dav-3510`)** NPUs.

Inspired by [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [DeepEP](https://github.com/deepseek-ai/DeepEP), and [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend), `rail-megamoe` overcomes the 4-NPU `UB_MEM` (`HCCLSymmetricBuffer`) physical island boundary on 16-NPU Ascend 950PR servers **without** triggering PCIe ATU exhaustion or two-stage kernel splits. In a single `ACLGraph` / `NPUGraph`-capturable kernel launch, it fuses the entire MoE decoder sublayer across `EP4`, `EP8`, and `EP16` (`4 × UB4 + <= 3 Same-Lane PCIe IPC`).

---

## Key Highlights

- **2-Level Hierarchical Single-Kernel Architecture (`4 × UB4 + <= 3 Same-Lane IPC`)**:
  - **Why not flat 16-way IPC?** Overlaying 12 cross-island PCIe IPC mappings on top of 4-card `UB_MEM` exhausts PCIe Address Translation Unit (ATU) entries and triggers PCIe AER faults on 16-card 950PR systems.
  - **Hierarchical Rail Topology**: Every NPU maps only its 4-card intra-island `UB_MEM` domain (`rank & ~3 .. +3`) plus **at most 3 same-lane cross-PCIe peers** (`rank ^ 4`, `rank ^ 8`, `rank ^ 12`), deduplicating cross-domain token dispatch once per destination domain and keeping `<= 3` IPC mappings per device across all layers via `SharedRailWorkspace`.
- **Full Decoder Sublayer Fusion in One Launch**:
  - Optional Entry **Intra-UB2 `TP2 ReduceScatter`**
  - Zero-spill `[Add]RMSNorm` + `ResidualOut` + dynamic `MXFP4` / `MXFP8` quantization
  - In-kernel **`MegaGate`**: `t=0` `L1` gate weight prefetch + Cube `BF16 -> FP32` router GEMM + 56-AIV SIMD `softmax` / `sigmoid` / `sqrtsoftplus` + `e_score_correction_bias` + exact Top-K + renormalization
  - Homogeneous (`W4A8` or `W4A4`) and **Mixed-Precision (`W8A8 MXFP8` Shared + `W4A4 MXFP4` Routed)** `t=0` `SharedExpert` execution overlapped with cross-domain rail dispatch
  - Asymmetric **Dual-Subblock 2-Panel Tile Pipeline** (`28 AIC + 56 AIV`) overlapping `Panel 0` cross-PCIe return & merge with `Panel 1` `FC2` Cube GEMM
  - Optional Exit `0-ULP` `ResidualAdd` + **Next-Layer `input_layernorm` + Intra-UB2 `TP2 AllGather`**
- **Low- & High-Concurrency Co-Optimization (`C = 1 .. 64+`)**:
  - **Zero-Overhead Safe Idle-DP & Asymmetric-TP2 Bypass (`skip_idle_local=True`)**: Inside a captured `FULL_DECODE_ONLY` `ACLGraph`, idle ranks (`active_mask == 0` when `C < DP_SIZE` or on all-padding TP2 halves) bypass entry norm/quant, `MegaGate`, `SharedExpert`, local merge, and exit `RMSNorm`, while deterministically zeroing their own `empty_like` outputs in-kernel and exchanging a 1-bit skip-encoded UB2 tag `((epoch << 1) | local_skip)` (`0.00 µs` overhead on busy ranks, zero NaN leakage, zero asymmetric-TP2 deadlock).
  - **Register-Packed Adaptive `SIMT VF` Metadata & Return**: 16-core `AIV0` adaptive `dim3(32|128|256)` single-pass direct-`STG.NC` metadata builder + GPR nibble-packed `INT8-group64` (`-46.9%` PCIe payload) or lossless `BF16` wire return.
- **100% `torch.compile` & `NPUGraph` / `ACLGraph` Ready**:
  - Exposes `torch.ops.rail_megamoe.sublayer`, `torch.ops.rail_megamoe.sublayer_ag`, `torch.ops.rail_megamoe.sublayer_rs`, and `RailMegaMoESublayer(nn.Module)`.
  - Zero host-device synchronization, zero workspace reallocation during graph replay, and zero duplicate GMM weight HBM footprint.
- **Zero-Patch Header-Only JIT + Zero-NPU C++20 Bit-Exact CI**:
  - Pure 16-header C++20 device tree under [`rail_megamoe/include/deep_gemm/`](rail_megamoe/include/deep_gemm/) compiling all 17 `dav-3510` ELF variants with **`0` errors and `0` warnings** on CANN 9.2+.
  - Self-contained 16-thread C++20 concurrency & `NPUGraph` emulator ([`tests/cpu_emu/`](tests/cpu_emu/)) verifying `180` bit-exact test cases (`513M+` BF16 elements, `0` bit mismatches — including NaN-poisoned idle-rank zeroing & asymmetric TP2 pairs) on any x86_64/ARM64 Linux machine without an NPU.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Entry["In-Kernel Sublayer Entry (56 AIV + 28 AIC)"]
        RS["Optional UB2 TP2 RS"] --> Norm["0-Spill Add-RMSNorm + MX Quant"]
        Norm --> Gate["Cube BF16->FP32 MegaGate + SIMD Top-K"]
    end

    subgraph Level1["Level-1 Cross-Domain Same-Lane IPC (<=3 Peers)"]
        Gate --> Dedup["Domain-Deduplicated Rail Push + 16-AIV0 Direct-STG Metadata"]
    end

    subgraph Level2["Level-2 Intra-Island 4-Rank UB_MEM + 2-Panel Tile Pipeline"]
        Dedup --> Pull["SharedExpert (t=0) || UB4 Pull / AIV0 FP4->FP8 Dequant"]
        Pull --> FC1["28-AIC FC1 + SwiGLU + MX Re-Quant"]
        FC1 --> P0["FC2 Panel 0 -> UB4 Reduce -> AIV0 INT8-g64/BF16 Return & Merge"]
        FC1 --> P1["FC2 Panel 1 (Overlapped) -> Hybrid 56-AIV Return & Merge"]
    end

    subgraph Exit["In-Kernel Sublayer Exit"]
        P0 --> NextNorm["0-ULP Exit Residual + Next-Layer RMSNorm + UB2 TP2 AG"]
        P1 --> NextNorm
    end
```

---

## Supported Configurations & Matrix

| Feature | Supported Options |
| --- | --- |
| **Hardware Target** | Ascend 950PR (`dav-3510`, 28 AI Cube + 56 AI Vector cores/NPU, 4-card `UB_MEM` islands) |
| **EP Topologies** | `EP16` (`4 × UB4 + 3 Same-Lane IPC`), `EP8` (`2 × UB4 + 1 Same-Lane IPC`), `EP4` (`1 × UB4`) |
| **Quantization Modes** | `w4a4_mxfp4` (native FP4×FP4), `w4a8_mxfp` (FP8×FP4 with AIV0 striped dequant), plus mixed `W8A8 MXFP8` `SharedExpert` |
| **Wire Return Modes** | `int8_group64` (`INT8` group-64 + `FP32` scale, `cos > 0.99998`, `-46.9%` PCIe traffic) or `bf16_exact` (`0` bit mismatch vs tree `BF16`) |
| **Router Scoring** | `softmax`, `sigmoid`, `sqrtsoftplus` (`+ e_score_correction_bias`, `renormalize`, `routed_scaling_factor`) |
| **Expert Redundancy** | Uniform placement (`E_phys == E_logical`) and dynamic hot-expert replica tables (`expert_table` + `table_period`) |
| **Graph Execution** | Eager, `torch.npu.NPUGraph` / `ACLGraph`, `vllm-ascend` `FULL_DECODE_ONLY` |

---

## 16-NPU Ascend 950PR Performance Summary

Measured on a 16-NPU Ascend 950PR (`dav-3510`) node under `NPUGraph` replay (taking the worst-case `MAX` latency across all 16 ranks):

### 1. `W4A4` Routed + `W8A8` Shared (`256` Experts, `Top-8`, `H=6144, I=2048`, `TP2 × DP8 × EP16`, Fused Full Sublayer + Next-Layer Norm + UB2 AG)

| Concurrency Tier | Local Rows / Card (`B`) | Active DP Ranks | Baseline Multi-Op Sublayer (`µs`) | `RailMegaMoE` Single-Kernel (`µs`) | Speedup |
| --- | :---: | :---: | :---: | :---: | :---: |
| `C = 1` (MTP=3, 4 tok/req) | `2` | `1 / 8` (`7` idle DP) | `219.9` | **`97.7`** | **`2.25x` (`-55.6%`)** |
| `C = 2` (MTP=3, 4 tok/req) | `2` | `2 / 8` (`6` idle DP) | `220.4` | **`101.8`** | **`2.17x` (`-53.8%`)** |
| `C = 4` (MTP=3, 4 tok/req) | `2` | `4 / 8` (`4` idle DP) | `221.6` | **`104.7`** | **`2.12x` (`-52.8%`)** |
| `C = 8` (MTP=3, 4 tok/req) | `2` | `8 / 8` | `224.2` | **`125.9`** | **`1.78x` (`-43.8%`)** |
| `C = 16` (MTP=3, 4 tok/req) | `4` | `8 / 8` | `233.5` | **`132.4`** | **`1.76x` (`-43.3%`)** |
| `C = 32` (MTP=3, 4 tok/req) | `8` | `8 / 8` | `258.4` | **`146.1`** | **`1.77x` (`-43.5%`)** |
| `C = 64` (MTP=3, 4 tok/req) | `16` | `8 / 8` | `308.6` | **`172.6`** | **`1.79x` (`-44.1%`)** |

### 2. `W4A8` Routed + `W8A8` Shared (`384` Experts `Top-6` & `128` Experts `Top-3`, `H=5120, I=2304`, `EP16`, Fused Full Sublayer)

| Workload Profile | Local Rows / Card (`B`) | Baseline Multi-Op Sublayer (`µs`) | `RailMegaMoE` Single-Kernel (`µs`) | Speedup |
| --- | :---: | :---: | :---: | :---: |
| `384e Top-6` (`B = 1`) | `1` | `219.9` | **`112.4`** | **`1.96x` (`-48.9%`)** |
| `384e Top-6` (`B = 4`) | `4` | `231.0` | **`126.3`** | **`1.83x` (`-45.3%`)** |
| `384e Top-6` (`B = 16`) | `16` | `281.5` | **`166.8`** | **`1.69x` (`-40.7%`)** |
| `128e Top-3` Draft (`B = 4`) | `4` | `168.0` | **`79.6`** | **`2.11x` (`-52.6%`)** |

---

## Requirements & Installation

### Requirements

- **OS / Arch**: Linux (`x86_64` or `aarch64`)
- **NPU Toolkit**: CANN `9.2.0+` (`bisheng`, `ld.lld`, `libascendcl.so`, `libhccl.so`) with `ASCEND_HOME_PATH` set
- **Python**: `>= 3.10`, `torch >= 2.4`, `torch_npu` matching your CANN release
- **Hardware (for NPU execution)**: Ascend 950PR (`dav-3510`) with 4-NPU `UB_MEM` islands (`4`, `8`, or `16` NPUs)

> **Note for Zero-NPU Development**: Running the C++20 bit-exact concurrency emulator (`tests/cpu_emu/run_cpu_ci.py`) requires **only** `g++ >= 11` (or `clang++ >= 14`) and `python3` — no NPU hardware, driver, or `torch_npu` needed.

### Install via `pip`

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
pip install --no-build-isolation -e .
```

Optional environment variables at runtime:
- `RAIL_MEGAMOE_JIT_CACHE_DIR` (or `DG_JIT_CACHE_DIR`): Directory for cached JIT-compiled `dav-3510` kernel ELFs (defaults to `~/.cache/deep_gemm`).

---

## Quickstart (`PyTorch` & `NPUGraph`)

```python
import torch
import torch.distributed as dist
import torch_npu
import rail_megamoe as rmm

# 1. Initialize global distributed store + 4-rank intra-island UB_MEM HCCL groups (+ optional TP2 groups)
rank = dist.get_rank()
store = dist.distributed_c10d._get_default_store()
ub4_group = ...  # dist.new_group([0,1,2,3], backend="hccl"), [4,5,6,7], [8,9,10,11], [12,13,14,15]

# 2. Allocate ONE process-lifetime SharedRailWorkspace (<= 3 Same-Lane IPC mappings across all layers!)
pool = rmm.SharedRailWorkspace(rank, ub4_group, store, total_bytes=512 * 1024 * 1024)
rail = rmm.RailAsync2LevelBuffer.for_w4a4_256e_top8(
    rank,
    max_rows=64,
    ub4_group_or_max_rows=ub4_group,
    store_or_ub4_group=store,
    ep_size=16,
    return_mode="int8_group64",
    num_shared_experts=1,
    shared_pool=pool,
)
rail.ensure_precompiled(precise=True)

# 3. Pack local expert weights once at model load time into 950PR FRACTAL_NZ
routed_weights = rmm.pack_w4a4_routed_weights(w13_q_u8, w13_sf_i16, w2_q_u8, w2_sf_i16)
shared_weights = rmm.pack_w8a8_shared_weights(w_gate_fp8, s_gate_u8, w_up_fp8, s_up_u8, w_down_fp8, s_down_u8)

# 4. Wrap as an NPUGraph / torch.compile-ready RailMegaMoESublayer
persistent_mask = torch.ones((64,), dtype=torch.uint8, device="npu")
next_norm_id = rmm.register_next_layernorm(next_layer_input_norm_weight, eps=1e-5)

sublayer = rmm.RailMegaMoESublayer(
    rmm.RegisteredSublayer(
        buffer=rail,
        routed_weights=routed_weights,
        shared_weights=shared_weights,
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
        persistent_active_mask=persistent_mask,
    ),
    next_norm_id=next_norm_id,
)

# 5. Run eagerly or capture directly into torch.npu.NPUGraph!
next_full_ag_hidden, next_residual = sublayer(hidden_shard_bf16, residual_shard_bf16)
```

For production `vllm-ascend` integration (`TP2 × DP8 × EP16`, zero-duplicate-HBM weight disposal, end-to-end pure-decode `C=1..48` benchmark & Amdahl breakdown, plus accuracy audit & disaggregated PD KV-push troubleshooting), see [`examples/vllm_ascend/README.md`](examples/vllm_ascend/README.md).

---

## Testing & Verification

### 1. Zero-NPU C++20 Bit-Exact Concurrency CI (+ Optional 17-ELF `0`-Warning `bisheng` Check)

```bash
# Run the 16-thread C++20 bit-exact concurrency & NPUGraph emulator (180 cases, 0 NPU required)
python3 tests/cpu_emu/run_cpu_ci.py

# With local CANN 9.2+ toolkit installed, also verify all 17 dav-3510 ELF variants compile with 0 warnings:
python3 tests/cpu_emu/run_cpu_ci.py --compile-cann "$ASCEND_HOME_PATH"
```

### 2. 16-NPU Silicon End-to-End Verification & Benchmark

```bash
# Bit-exactness + NPUGraph replay + dynamic idle-DP verification across W4A4 (256e Top-8) & W4A8 (384e Top-6 + 128e Top-3)
torchrun --nnodes=1 --nproc-per-node=16 tests/test_npu_rail_megamoe.py --out-json npu_verify.json

# Low-to-high concurrency 16-NPU latency benchmark
torchrun --nnodes=1 --nproc-per-node=16 benchmarks/bench_ep16_sublayer.py --out-json bench_ep16.json
```

---

## Repository Structure

```text
RailMegaMoE/
├── csrc/                         # Host pybind11 extension, JIT launcher & HCCL SymmBuffer bindings
├── rail_megamoe/
│   ├── __init__.py               # Public Python package exports
│   ├── runtime.py                # SharedRailWorkspace, RailAsync2LevelBuffer & FRACTAL_NZ weight packers
│   ├── ops.py                    # torch.ops.rail_megamoe.{sublayer,sublayer_ag,sublayer_rs} & RailMegaMoESublayer
│   └── include/deep_gemm/        # 16 header-only C++20 dav-3510 device kernels (0 build-time patches, 0 warnings)
├── third-party/
│   ├── deep-jit/                 # MIT Ascend JIT compiler & kernel cache headers
│   └── magic_enum/               # MIT static enum reflection header
├── tests/
│   ├── cpu_emu/                  # Self-contained 16-thread C++20 bit-exact concurrency emulator & CI gate
│   └── test_npu_rail_megamoe.py       # 16-NPU silicon bit-exactness & NPUGraph test suite
├── benchmarks/
│   └── bench_ep16_sublayer.py    # 16-NPU C=1..64+ sublayer benchmark
├── examples/
│   └── vllm_ascend/              # Production vllm-ascend TP2xDP8xEP16 integration plugin
├── LICENSE                       # MIT License
└── THIRD_PARTY_NOTICES.md        # Upstream MIT attribution notices
```

---

## Hardware & Protocol Notes

1. **Stream Core Limit (`28 AIC / 56 AIV`)**: Set `torch.npu.set_stream_limit(stream, vector_num=56, cube_num=28)` on the execution stream so intra-kernel cross-core barriers match the 28-AIC / 56-AIV launch geometry.
2. **Process-Lifetime Workspace Reuse**: Always pass a shared `SharedRailWorkspace` (`512 MiB` default) when instantiating multiple `RailAsync2LevelBuffer` configurations in the same process so the entire model uses **at most 3 PCIe IPC mappings per NPU**.
3. **Host-Ordered Cross-PCIe Signaling**: Cross-domain payload readiness uses deterministic monotonic epoch counters over `LDG.NC` / `STG.NC` cache-bypassed global memory loads/stores rather than cross-island hardware events.

---

## License & Acknowledgments

`RailMegaMoE` is released under the [MIT License](LICENSE). It builds upon foundational Ascend JIT and `UB_MEM` primitives from [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend) and [DeepJIT](https://github.com/deepseek-ai/DeepJIT), as well as [magic_enum](https://github.com/Neargye/magic_enum); see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for full notices.
