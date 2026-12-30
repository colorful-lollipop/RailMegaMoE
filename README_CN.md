# RailMegaMoE

[English](README.md) | **简体中文**

RailMegaMoE 是面向 **昇腾 950PR (`dav-3510`)** NPU 的单内核分层混合专家（MoE）与完整 Decoder 子层融合算子库，支持 `EP4`、`EP8` 与 `EP16` 拓扑，覆盖 `W4A4` / `W4A8` / `W8A8` 路由专家及可选的 `W8A8` 共享专家。全部设备侧内核仅由 16 个 C++20 头文件组成，并在运行时通过 DeepJIT 动态编译，安装阶段无需预编译内核。

在 16 卡昇腾 950PR 服务器上，高带宽 `UB_MEM` 对称内存的物理域为 4 卡岛。直接叠加 16 卡扁平 PCIe IPC 会耗尽 PCIe ATU 表项，而将跨岛通信与计算拆成多阶段算子则会带来显著的核启动与同步开销。RailMegaMoE 采用两级分层轨道拓扑——每张 NPU 仅映射岛内 4 卡 `UB_MEM` 与最多 3 个同车道跨岛 PCIe Peer——将整个 MoE 子层融合进单次可被 `NPUGraph` / `ACLGraph` 捕获的 kernel 发射中。

在保持代码轻量的同时（CANN 9.2+ 下 21 个 `dav-3510` ELF 变体全部 0 告警编译，并配套无卡 16 线程逐比特 C++20 并发仿真器），RailMegaMoE 在 16 卡 950PR 真机上将 `W4A4` 单子层耗时最高降低 **2.25×**（`97.7 µs` vs `219.9 µs`），在 `W8A8` 场景相比 16 卡 `HCCL + GroupedMatmul` 最高提速 **3.87×**（相比双流重叠的二级四卡分组 `HCCL + UB4 MegaMoE` 中位数最高提速 **1.67×**、`P95` 尾延迟最高降低 **2.83×**），并在 `vllm-ascend` 中实现最高 **+17.8%** 的纯 Decode 吞吐提升。

## 架构设计

```mermaid
flowchart LR
    subgraph Entry["入口融合"]
        E1["AddRMSNorm + MX 量化"] --> E2["MegaGate + Top-K"]
    end

    subgraph L1["一级轨道 (≤ 3 PCIe IPC)"]
        E2 --> P1["按目标域去重推送"]
    end

    subgraph L2["二级 4 卡岛 (UB_MEM)"]
        P1 --> I1["UB4 分发 || SharedExpert"]
        I1 --> I2["FC1 + SwiGLU + 双面板 FC2"]
        I2 --> I3["回传与归并重叠"]
    end

    subgraph Exit["出口融合"]
        I3 --> X1["ResidualAdd (+ 下一层 Norm & UB2 AG)"]
    end
```

- **两级分层轨道（`4 × UB4 + ≤ 3 IPC`）**：跨岛 Token 按目标 4 卡域去重后经同车道 PCIe IPC（`rank ^ 4`、`rank ^ 8`、`rank ^ 12`）发送一次，到达目标岛后再通过高带宽 `UB_MEM` 分发。整网所有层复用同一个进程级 `SharedRailWorkspace`，每卡始终不超过 3 个 PCIe IPC 映射。
- **单内核全子层融合**：一次核发射可选融合入口 `TP2 ReduceScatter`、`[Add]RMSNorm`、动态 `MXFP4` / `MXFP8` 量化、核内 `MegaGate` 路由、与分发重叠执行的 `SharedExpert`、双面板流水的 `FC1 / SwiGLU / FC2` 与回传合并，以及出口 `ResidualAdd + 下一层 RMSNorm + TP2 AllGather`。
- **零开销空闲卡旁路**：在 `NPUGraph` / `ACLGraph` 静态图重放中（`skip_idle_local=True`），低并发空闲 DP 卡或全 padding 的 TP2 半区自动跳过本地计算并在核内确定性清零输出，同时保持与活跃 TP2 对端同步，对活跃卡无额外耗时。
- **可选回传精度**：支持压缩格式 `int8_group64`（减少 `46.9%` 跨 PCIe 回传数据量，`cos > 0.99998`）与无损 `bf16_exact` 两种模式。

## 快速开始

### 环境要求

- Linux（`x86_64` 或 `aarch64`）
- 昇腾 950PR (`dav-3510`)，具备 4 卡 `UB_MEM` 物理岛（支持 `4`、`8`、`16` 卡）
- CANN `9.2.0+`（包含 `bisheng`、`ld.lld`、`libascendcl.so`、`libhccl.so`），并设置 `ASCEND_HOME_PATH`
- Python `>= 3.10`，`torch >= 2.4` 及匹配版本的 `torch_npu`

> [!NOTE]
> 运行无卡 CPU 并发仿真器（`tests/cpu_emu/run_cpu_ci.py`）仅需 `g++ >= 11`（或 `clang++ >= 14`）与 `python3`，无需 NPU 硬件、驱动或 `torch_npu`。

### 安装

```bash
git clone https://github.com/colorful-lollipop/RailMegaMoE.git
cd RailMegaMoE

export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
pip install --no-build-isolation -e .
```

## 接口说明

### 最小示例

```python
import torch
import torch.distributed as dist
import torch_npu
import rail_megamoe as rmm

# 1. 设置执行流核数上限（28 AIC / 56 AIV）并建立 4 卡 UB_MEM 通信组
stream = torch.npu.current_stream()
torch.npu.set_stream_limit(stream, vector_num=56, cube_num=28)

rank = dist.get_rank()
store = dist.distributed_c10d._get_default_store()
ub4_group = ...  # 4 卡 HCCL 组：[0..3], [4..7], [8..11], [12..15]

# 2. 创建单个进程级共享工作区（全模型共享 <= 3 个跨岛 PCIe IPC 映射）
pool = rmm.SharedRailWorkspace(rank, ub4_group, store, total_bytes=512 * 1024 * 1024)
rail = rmm.RailAsync2LevelBuffer.for_w4a4_256e_top8(
    rank, 64, ub4_group, store,
    ep_size=16,
    return_mode="int8_group64",
    num_shared_experts=1,
    shared_pool=pool,
)
rail.ensure_precompiled(precise=True)

# 3. 模型加载时一次性将本地专家权重打包为 950PR FRACTAL_NZ 格式
routed_w = rmm.pack_w4a4_routed_weights(w13_q_u8, w13_sf_i16, w2_q_u8, w2_sf_i16)
shared_w = rmm.pack_w8a8_shared_weights(w_gate_fp8, s_gate_u8, w_up_fp8, s_up_u8, w_down_fp8, s_down_u8)

# 4. 封装为兼容 torch.compile 与 NPUGraph 的子层模块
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

# 5. 支持 Eager 直接运行或捕获进 torch.npu.NPUGraph
next_ag_hidden, next_residual = sublayer(hidden_shard_bf16, residual_shard_bf16)
```

生产环境 `vllm-ascend` 集成方式（`TP2 × DP8 × EP16`、零双份权重显存释放、Amdahl 拆解及精度/PD 排障指南）详见 [`examples/vllm_ascend/README.md`](examples/vllm_ascend/README.md)。

### 核心 API

- **工作区与执行缓冲**
  - `SharedRailWorkspace`：进程级 4 卡 `UB_MEM` 内存池与 `≤ 3` 个同车道 PCIe IPC 映射，供多层（含 `W4A4` 主干 + `W8A8` 投机草稿层混合精度模型）共享切片。
  - `RailAsync2LevelBuffer`：支持通用配置及 `for_w4a4_256e_top8`、`for_w8a8_256e_top8`、`for_w4a8_384e_top6`、`for_w4a8_128e_top3` 预设，提供 `ensure_precompiled`、`run_direct` 与 `run_sublayer_direct`。
- **权重打包**
  - `pack_w4a4_routed_weights`：将路由（或同精度共享）`MXFP4` 权重打包为 `FRACTAL_NZ` 布局。
  - `pack_w8a8_routed_weights`：将路由（或同精度共享）`W8A8` `MXFP8` 权重与 `UE8M0` 缩放因子打包为直通 `GM -> L1B` 的 `FRACTAL_NZ` 布局。
  - `pack_w4a8_routed_weights`：打包 `W4A8` `MXFP4` 权重与 `UE8M0` 缩放因子。
  - `pack_w8a8_shared_weights`：打包 `W8A8` `MXFP8` 共享专家权重（支持 `1×32` 行级与 `32×32` 块级 `UE8M0`）。
- **PyTorch 自定义算子与模块**
  - `torch.ops.rail_megamoe.sublayer`：完整 MoE 子层（`[Add]RMSNorm` + `MegaGate` + `SharedExpert` + `RoutedMoE` + 可选出口 `ResidualAdd`）。
  - `torch.ops.rail_megamoe.sublayer_ag`：完整 MoE 子层 + 出口 `ResidualAdd` + 下一层 `RMSNorm` + 岛内 UB2 `TP2 AllGather`。
  - `torch.ops.rail_megamoe.sublayer_rs`：岛内 UB2 `TP2 ReduceScatter` + 完整 MoE 子层。
  - `RailMegaMoESublayer` / `RegisteredSublayer` / `register_sublayer` / `register_next_layernorm` / `clear_registries`：兼容 `torch.compile` 与 `NPUGraph` / `ACLGraph` 的模块封装与注册接口。

### 支持矩阵

| 维度 | 支持选项 |
| --- | --- |
| **EP 拓扑** | `EP4`（`1 × UB4`）、`EP8`（`2 × UB4 + 1 IPC`）、`EP16`（`4 × UB4 + 3 IPC`） |
| **量化精度** | `w4a4_mxfp4`（`FP4×FP4`）、`w8a8_mxfp8`（`FP8×FP8` 直通 `GM -> L1B`）、`w4a8_mxfp`（`FP8×FP4`），支持混合 `W8A8 MXFP8` 共享专家 |
| **回传格式** | `int8_group64`（减少 `46.9%` PCIe 流量，`cos > 0.99998`）、`bf16_exact`（无损） |
| **路由函数** | `softmax`、`sigmoid`、`sqrtsoftplus`（支持 `gate_bias`、`renormalize`、`routed_scaling_factor`） |
| **专家排布** | 均匀分布（`E_phys == E_logical`）或热点专家冗余副本表（`expert_table` + `table_period`） |
| **执行模式** | Eager、`torch.npu.NPUGraph` / `ACLGraph`、`torch.compile` |

### 环境变量与使用须知

- `RAIL_MEGAMOE_JIT_CACHE_DIR`（或 `DG_JIT_CACHE_DIR`）：指定 JIT 编译产出的 `dav-3510` ELF 缓存目录（默认 `~/.cache/deep_gemm`）。
- `DG_NUM_AI_CORES`：覆盖 AI Cube 核数（`4`–`64`，默认 `28`）。
- `ASCEND_LAUNCH_BLOCKING`：设为 `1` 时每次发射后同步设备，便于定位异步错误。
- `MEGAMOE_PROFILE_CYCLES`：设为 `1` 时开启核内周期打点。
- `RAIL_MEGAMOE_SKIP_EXT_BUILD`：设为 `1` 时跳过 C++ 扩展编译（用于纯 Python 打包或无卡 CI）。

> [!IMPORTANT]
> 1. 执行流需设置 `torch.npu.set_stream_limit(stream, vector_num=56, cube_num=28)`，使核内同步与 `28 AIC / 56 AIV` 发射形态一致。
> 2. 同进程内创建多个 `RailAsync2LevelBuffer` 时请始终传入同一个 `SharedRailWorkspace`，确保单卡跨岛 PCIe IPC 映射数不超过 3 个。

## 性能表现

以下数据在单机 16 卡昇腾 950PR (`dav-3510`) 上通过 `NPUGraph` 重放实测，取 16 卡最慢 Rank 的 `MAX` 耗时。

### W4A4 路由 + W8A8 共享专家

256 路由专家（`Top-8`）+ 1 共享专家，`H = 6144`，`I = 2048`，`TP2 × DP8 × EP16`，全子层 + 下一层 `RMSNorm` + UB2 `AllGather`（MTP=3，每请求 4 token）：

| 并发档位 | 单卡行数 | 活跃 DP | 多算子基线 (µs) | RailMegaMoE (µs) | 加速比 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `C = 1` | 2 | 1 / 8 | 219.9 | **97.7** | **2.25×** |
| `C = 2` | 2 | 2 / 8 | 220.4 | **101.8** | **2.17×** |
| `C = 4` | 2 | 4 / 8 | 221.6 | **104.7** | **2.12×** |
| `C = 8` | 2 | 8 / 8 | 224.2 | **125.9** | **1.78×** |
| `C = 16` | 4 | 8 / 8 | 233.5 | **132.4** | **1.76×** |
| `C = 32` | 8 | 8 / 8 | 258.4 | **146.1** | **1.77×** |
| `C = 64` | 16 | 8 / 8 | 308.6 | **172.6** | **1.79×** |

### W4A8 路由 + W8A8 共享专家

`H = 5120`，`I = 2304`，`EP16`，全子层融合：

| 负载规格 | 单卡行数 | 多算子基线 (µs) | RailMegaMoE (µs) | 加速比 |
| --- | :---: | :---: | :---: | :---: |
| `384e Top-6` | 1 | 219.9 | **112.4** | **1.96×** |
| `384e Top-6` | 4 | 231.0 | **126.3** | **1.83×** |
| `384e Top-6` | 16 | 281.5 | **166.8** | **1.69×** |
| `128e Top-3` 投机草稿层 | 4 | 168.0 | **79.6** | **2.11×** |

### W8A8 路由 + W8A8 共享专家（单流与双流重叠对比）

256 路由专家（`Top-8`，原生 `W8A8_MXFP8` 直通 `GM -> L1B`）+ 1 个 `W8A8` 共享专家，`H = 6144`，`I = 2048`，`TP2 × DP8 × EP16`，全子层 + 出口 `AddRMSNorm` + 岛内 UB2 `TP2 AllGather`：

| 并发档位 | 单卡行数 | 活跃 DP | 16 卡 `HCCL+GMM` 单流 / 双流 (µs) | 二级四卡 `HCCL+UB4` 单流 / 双流 (µs) | RailMegaMoE W8A8 (µs) | 对比 `HCCL+GMM` (双流) | 对比 `二级 UB4` (双流) |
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

在昇腾 950PR 上将 `SharedExpert` 放到辅助流与主计算流的 `HCCL + GMM` 或二级 `HCCL + UB4 MegaMoE` 并行时，两条硬件流会争抢同一组 `28 AIC / 56 AIV` 核与 HBM3 带宽，中位数仅节省 `1%–5%`，却在高并发下引发跨流调度尾延迟尖峰（`C = 128` 时双流 `二级 UB4` 的 `P95` 升至 `1,494.4 µs`、双流 `HCCL+GMM` 升至 `2,928.1 µs`，而单内核确定性编排的 `RailMegaMoE` `P95` 仅为 **`528.1 µs`，尾延迟降低 `2.83×`–`5.54×`**）。

### `vllm-ascend` 端到端 Decode 收益

在 78 层 MoE 模型（`75` MoE 层 + `3` Dense 层，`EP16 = DP8 × TP2`，`MTP5`，`FULL_DECODE_ONLY` `ACLGraph`，无损 `bf16_exact`）上，RailMegaMoE 在 `C = 1..48` 并发区间将单步耗时降低 **8.6%–11.9%**，纯 Decode 吞吐最高提升 **+17.8%**（`C = 48` 时由 `1,767.2` 提升至 `2,081.2 tok/s`），并将 `ACLGraph` 编译时间缩短 **42.8%**。完整拆解见 [`examples/vllm_ascend/README.md`](examples/vllm_ascend/README.md)。

## 验证与基准测试

### 无卡 C++20 仿真与 21 变体零告警编译门禁

```bash
# 运行 16 线程 C++20 逐比特并发与 NPUGraph 仿真（197 个用例、5.43 亿+ BF16 元素，无需 NPU）
python3 tests/cpu_emu/run_cpu_ci.py

# 若本地已安装 CANN 9.2+，可同时校验全部 21 个 dav-3510 ELF 变体 0 Error / 0 Warning 编译
python3 tests/cpu_emu/run_cpu_ci.py --compile-cann "$ASCEND_HOME_PATH"
```

### 16 卡真机验证与压测

```bash
# 端到端逐比特精度、NPUGraph 重放与动态空闲 DP 测试
torchrun --nnodes=1 --nproc-per-node=16 tests/test_npu_rail_megamoe.py --out-json npu_verify.json

# 16 卡低至高并发子层延迟基准测试（W4A4 + W8A8）
torchrun --nnodes=1 --nproc-per-node=16 benchmarks/bench_ep16_sublayer.py --out-json bench_ep16.json

# 16 卡 W8A8_MXFP8 单流与双流重叠对标基准（对比 HCCL+GMM 与二级四卡 UB4 MegaMoE）
torchrun --nnodes=1 --nproc-per-node=16 benchmarks/bench_w8a8_vs_hccl_multistream.py --out-json bench_w8a8.json
```

## 致谢

RailMegaMoE 受 [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) 与 [DeepEP](https://github.com/deepseek-ai/DeepEP) 启发，底层昇腾 JIT 与 `UB_MEM` 基础结构基于 [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend) 和 [DeepJIT](https://github.com/deepseek-ai/DeepJIT)，枚举反射使用 [magic_enum](https://github.com/Neargye/magic_enum)。完整第三方声明见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
