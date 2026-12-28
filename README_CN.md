# RailMegaMoE（昇腾 950PR 两级分层流水单内核 MegaMoE 与全子层融合库）

[English](README.md) | **简体中文**

**RailMegaMoE** 是面向 **昇腾 950PR (`dav-3510`)** NPU 打造的单内核（Single-Kernel）、两级分层 Tile 级异步流水（2-Level Hierarchical Tile-Pipelined）混合专家（MoE）与完整 Decoder 子层融合推理算子库。

受 [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)、[DeepEP](https://github.com/deepseek-ai/DeepEP) 与 [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend) 启发，`rail-megamoe` 在不触发 16 卡扁平 IPC 的 PCIe ATU 地址转换表溢出、且不退化为“跨卡通信 + 计算”多阶段拆分的前提下，突破了单机 4 卡 `UB_MEM`（灵衢 `HCCLSymmetricBuffer`）物理岛边界：仅用 **一次可被 `NPUGraph` / `ACLGraph` 完整捕获的算子发射**，即可在 `EP4`、`EP8` 与 `EP16`（`4 × UB4 + <= 3 同车道跨岛 PCIe IPC`）拓扑下完成整个 MoE 子层计算与通信融合。

---

## 核心特性

- **两级分层单内核通信架构（`4 × UB4 + <= 3 同车道 PCIe IPC`）**：
  - **为什么不做 16 卡扁平全互联 IPC？** 在 4 卡 `UB_MEM` 对称内存之上叠加 12 个跨岛 PCIe IPC 映射会耗尽 PCIe ATU 表项并触发多端口 PCIe AER 硬件错误，同时未按域去重的跨 PCIe 传输会导致带宽放大。
  - **同车道分层轨道（Hierarchical Rail）**：每张 NPU 仅映射岛内 4 卡 `UB_MEM`（`rank & ~3 .. +3`）以及 **最多 3 个同车道跨岛 Peer**（`rank ^ 4, rank ^ 8, rank ^ 12`）。跨岛 Token 按目标 4 卡域先做一次域级去重发送，到达目标岛后再通过高带宽 `UB_MEM` 分发；配合 `SharedRailWorkspace` 池化切片，整网 40～100+ 层共享同一套 `<= 3` 个 IPC 映射。
- **单内核全子层端到端融合（Full Sublayer Fusion）**：
  - 可选入口 **岛内 UB2 `TP2 ReduceScatter`**
  - 零栈溢出（`0 B` VF stack）`[Add]RMSNorm` + 残差输出 + 动态 `MXFP4` / `MXFP8` 量化
  - 核内 **`MegaGate` 路由融合**：`t=0` `L1` 路由权重预取 + Cube `BF16 -> FP32` Gate GEMM + 56 核 AIV SIMD 精确 `softmax` / `sigmoid` / `sqrtsoftplus` + `bias` + 寄存器驻留 Top-K + 归一化缩放
  - 支持同精度（`W4A8` 或 `W4A4`）以及 **混合精度（`W8A8 MXFP8` 共享专家 + `W4A4 MXFP4` 路由专家）** 的 `t=0` `SharedExpert` 与跨岛分发完全重叠执行
  - **双子块双面板异步流水（28 AIC + 56 AIV）**：将 `Panel 0` 的岛内归约、跨岛回传与加权合并（`t12_t13`）完全隐藏在 `FC2 Panel 1` 的 Cube 矩阵乘计算阴影之下
  - 可选出口 `0-ULP` `ResidualAdd` + **下一层 `input_layernorm` + 岛内 UB2 `TP2 AllGather`**
- **低并发与高并发全档位协同极速优化（`C = 1 .. 64+`）**：
  - **零开销安全空闲 DP 与非对称 TP2 旁路（`skip_idle_local=True`）**：在 `FULL_DECODE_ONLY` `ACLGraph` 静态图重放中，当低并发（`C < DP_SIZE`）或非对称 TP2 分片（`TP0` 活跃、`TP1` 全 padding）出现 `active_mask == 0` 时，空闲卡自动跳过本卡入口量化、`MegaGate`、`SharedExpert`、本地归并与出口 `RMSNorm`，同时在设备侧核内确定性清零自身 `empty_like` 输出并通过 1-bit 编码单调 UB2 标签 `((epoch << 1) | local_skip)` 与 TP2 对端握手（活跃卡严格 **`0.00 µs`** 零开销，杜绝未初始化 `NaN` 与非对称 TP2 死锁）。
  - **寄存器打包自适应 `SIMT VF` 元数据与压缩回传**：16 核 `AIV0` 自适应 `dim3(32|128|256)` 单遍直写 `STG.NC` 元数据构建 + 通用寄存器 nibble 打包 `INT8-group64`（减少 `46.9%` 跨 PCIe 字节量）或无损 `BF16` 回传。
- **原生兼容 `torch.compile` 与 `NPUGraph` / `ACLGraph`**：
  - 提供标准 `torch.ops.rail_megamoe.sublayer`、`torch.ops.rail_megamoe.sublayer_ag`、`torch.ops.rail_megamoe.sublayer_rs` 与 `RailMegaMoESublayer(nn.Module)`。
  - 图重放零 Host 同步、零动态显存分配，权重原位转换 `FRACTAL_NZ` 后可立即释放原始 GMM 权重显存（零双份显存开销）。
- **零构建期 Patch 纯净头文件树 + 无 NPU C++20 逐比特并发仿真 CI**：
  - [`rail_megamoe/include/deep_gemm/`](rail_megamoe/include/deep_gemm/) 下仅 16 个纯净 C++20 设备侧头文件，在 CANN 9.2+ `bisheng` 下全量 17 种 `dav-3510` 内核变体 **`0 Error, 0 Warning`** 编译通过。
  - 自包含 16 线程 C++20 并发与 `NPUGraph` 仿真器（[`tests/cpu_emu/`](tests/cpu_emu/)），无需任何 NPU 硬件或外部二进制文件即可在普通 CPU 机器上完成 `180` 个逐比特一致性用例（`5.13 亿+` BF16 元素，`0` 比特差异，含 NaN 投毒空闲输出清零与非对称 TP2 握手验证）门禁验证。

---

## 16 卡昇腾 950PR 真机性能实测

以下数据在单机 16 卡昇腾 950PR (`dav-3510`) 上通过 `NPUGraph` 静态图重放实测（取 16 卡最慢 Rank 的 `MAX` 耗时）：

### 1. `W4A4` 路由专家 + `W8A8` 共享专家（`256` 专家 `Top-8`，`H=6144, I=2048`，`TP2 × DP8 × EP16`，全子层 + 下一层 Norm + UB2 AG 融合）

| 并发档位 | 单卡输入行数 (`B`) | 活跃 DP 数 | 传统多算子子层基线 (`µs`) | `RailMegaMoE` 单内核 (`µs`) | 加速比 |
| --- | :---: | :---: | :---: | :---: | :---: |
| `C = 1` (MTP=3, 4 tok/req) | `2` | `1 / 8`（`7` 个空闲 DP） | `219.9` | **`97.7`** | **`2.25x` (`-55.6%`)** |
| `C = 2` (MTP=3, 4 tok/req) | `2` | `2 / 8`（`6` 个空闲 DP） | `220.4` | **`101.8`** | **`2.17x` (`-53.8%`)** |
| `C = 4` (MTP=3, 4 tok/req) | `2` | `4 / 8`（`4` 个空闲 DP） | `221.6` | **`104.7`** | **`2.12x` (`-52.8%`)** |
| `C = 8` (MTP=3, 4 tok/req) | `2` | `8 / 8` | `224.2` | **`125.9`** | **`1.78x` (`-43.8%`)** |
| `C = 16` (MTP=3, 4 tok/req) | `4` | `8 / 8` | `233.5` | **`132.4`** | **`1.76x` (`-43.3%`)** |
| `C = 32` (MTP=3, 4 tok/req) | `8` | `8 / 8` | `258.4` | **`146.1`** | **`1.77x` (`-43.5%`)** |
| `C = 64` (MTP=3, 4 tok/req) | `16` | `8 / 8` | `308.6` | **`172.6`** | **`1.79x` (`-44.1%`)** |

### 2. `W4A8` 路由专家 + `W8A8` 共享专家（`384` 专家 `Top-6` & `128` 专家 `Top-3`，`H=5120, I=2304`，`EP16`，全子层融合）

| 负载规格 | 单卡输入行数 (`B`) | 传统多算子子层基线 (`µs`) | `RailMegaMoE` 单内核 (`µs`) | 加速比 |
| --- | :---: | :---: | :---: | :---: |
| `384e Top-6` (`B = 1`) | `1` | `219.9` | **`112.4`** | **`1.96x` (`-48.9%`)** |
| `384e Top-6` (`B = 4`) | `4` | `231.0` | **`126.3`** | **`1.83x` (`-45.3%`)** |
| `384e Top-6` (`B = 16`) | `16` | `281.5` | **`166.8`** | **`1.69x` (`-40.7%`)** |
| `128e Top-3` 投机草稿层 (`B = 4`) | `4` | `168.0` | **`79.6`** | **`2.11x` (`-52.6%`)** |

---

## 环境依赖与安装

### 环境要求

- **操作系统**：Linux（`x86_64` 或 `aarch64`）
- **昇腾工具链**：CANN `9.2.0+`（含 `bisheng`、`ld.lld`、`libascendcl.so`、`libhccl.so`），并设置 `ASCEND_HOME_PATH`
- **Python 环境**：Python `>= 3.10`，`torch >= 2.4` 及对应版本的 `torch_npu`
- **NPU 硬件（真机运行）**：昇腾 950PR (`dav-3510`)，具备 4 卡 `UB_MEM` 对称内存域（支持 `4`、`8`、`16` 卡）

> **无卡开发提示**：运行 `tests/cpu_emu/run_cpu_ci.py` 的 C++20 逐比特并发仿真测试仅需 `g++ >= 11`（或 `clang++ >= 14`）与 `python3`，无需安装 NPU 驱动或 `torch_npu`。

### 安装命令

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
pip install --no-build-isolation -e .
```

运行时可选环境变量：
- `RAIL_MEGAMOE_JIT_CACHE_DIR`（或 `DG_JIT_CACHE_DIR`）：指定 JIT 编译产出的 `dav-3510` 内核 ELF 缓存目录（默认 `~/.cache/deep_gemm`）。

---

## 快速上手

完整 PyTorch / `NPUGraph` 调用示例见英文版 [Quickstart](README.md#quickstart-pytorch--npugraph)；面向生产级 `vllm-ascend`（`TP2 × DP8 × EP16` 集成插件、端到端 `C=1..48` 纯 Decode 实测与 Amdahl 拆解、以及精度核验与 PD 分离排障指南）详见 [`examples/vllm_ascend/README.md`](examples/vllm_ascend/README.md)。

---

## 验证与基准测试命令

### 1. 无卡 C++20 逐比特并发仿真 CI（及全量 17 种 ELF 零告警编译门禁）

```bash
# 运行 16 线程 C++20 并发与 NPUGraph 逐比特仿真（180 个用例，无需 NPU）
python3 tests/cpu_emu/run_cpu_ci.py

# 若本地安装了 CANN 9.2+ 工具链，可同时验证全量 17 个 dav-3510 ELF 变体 0 Error / 0 Warning 编译：
python3 tests/cpu_emu/run_cpu_ci.py --compile-cann "$ASCEND_HOME_PATH"
```

### 2. 16 卡真机逐比特精度 + `NPUGraph` + 延迟基准测试

```bash
# 16 卡真机全量验证（W4A4 256e Top-8 + TP2 UB2 AG + 动态空闲 DP + W4A8 384e Top-6 & 128e Top-3）
torchrun --nnodes=1 --nproc-per-node=16 tests/test_npu_rail_megamoe.py --out-json npu_verify.json

# 16 卡 C=1..64+ 全并发档位子层延迟基准测试
torchrun --nnodes=1 --nproc-per-node=16 benchmarks/bench_ep16_sublayer.py --out-json bench_ep16.json
```

---

## 开源协议与致谢

本项目基于 [MIT License](LICENSE) 开源。底层昇腾 JIT 编译缓存框架与 `UB_MEM` 对称内存基础结构源自 MIT 开源项目 [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend) 与 [DeepJIT](https://github.com/deepseek-ai/DeepJIT)，枚举反射基于 [magic_enum](https://github.com/Neargye/magic_enum)；完整第三方声明详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
