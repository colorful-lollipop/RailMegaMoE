# Integrating `rail-megamoe` into `vllm-ascend`

[`sublayer_plugin.py`](sublayer_plugin.py) shows the production integration pattern for `vllm-ascend` under `FULL_DECODE_ONLY` `ACLGraph` capture (`TP2 × DP8 × EP16` or `DP16 × EP16`):

1. **Zero-Duplicate-HBM Weight Packing & Mixed `W4A4 + W8A8` Pool Coexistence**:
   - Intercept `process_weights_after_loading` on routed (`W4A4`, `W4A8`, or `W8A8`) and shared (`W8A8`) expert modules, unwrapping multi-level `AscendRoutedExperts` / `AscendFusedMoEMethod` quant-method adapters (`_resolve_moe_quant_type`) and guarding unfused fallback layers (`_rail_skip_routed_pack`).
   - Pack directly into 950PR `FRACTAL_NZ` (`rmm.pack_w4a4_routed_weights`, `rmm.pack_w8a8_routed_weights`, `rmm.pack_w4a8_routed_weights`, `rmm.pack_w8a8_shared_weights`) and release the original GMM parameter storages (`gmm_bytes = 0`).
   - For mixed-precision checkpoints (e.g., `W4A4` target MoE layers + `W8A8` speculative draft / `MTP` MoE layers), lazily allocate both `for_w4a4_256e_top8` and `for_w8a8_256e_top8` buffers from the **same** `512 MiB` `SharedRailWorkspace` (`350.0 MiB` combined slice footprint, `≤ 3` PCIe IPC mappings total).
2. **Preserve `o_proj` MC2 `ReduceScatter` + Fuse Exit `Next-Layer RMSNorm & UB2 AllGather`**:
   - Keep `o_proj + tensor_model_parallel_reduce_scatter` intact so `vllm-ascend`'s `MatmulReduceScatterFusionPass` lowers it to hardware MC2 `npu_mm_reduce_scatter_base`.
   - Replace `post_attention_layernorm + mlp + next_layer.input_layernorm + tensor_model_parallel_all_gather` with a single `torch.ops.rail_megamoe.sublayer_ag` launch (`192 B` `RailCallArgs` passed by value into `aclrtLaunchKernelWithHostArgs`, 100% `ACLGraph`-capturable across 40–106 layers sharing one `512 MiB` `SharedRailWorkspace`).
3. **Zero-Overhead Safe Idle-DP & Asymmetric-TP2 Bypass (`skip_idle_local=True`)**:
   - Wrap `Worker.execute_dummy_batch()` with `set_dp_idle_active_mask(True) ... finally: set_dp_idle_active_mask(False)`.
   - Inside the already-captured `ACLGraph`, `skip_idle_local=True` detects `active_mask == 0` on idle ranks and skips `Entry Norm/Quant`, `MegaGate`, `SharedExpert`, local `rail_merge`, and `Exit RMSNorm`, while deterministically zeroing its own `empty_like` outputs (`output`, `residual_out`, and its slice of `next_ag_out`) inside the device kernel and signaling a 1-bit skip-encoded UB2 tag `((epoch << 1) | local_skip)` to its TP2 peer.
   - Busy ranks (`local_skip == false && peer_skipped == false`) incur **`0.00 µs`** extra overhead, while both full-idle DPs and asymmetric TP2 pairs (`TP0` active, `TP1` all-padding idle) remain 100% deadlock-free, NaN-free, and bit-exact symmetric (`TP0 == TP1`).

---

## End-to-End `vLLM-Ascend` Production Benchmark & Amdahl Breakdown

### 1. Same-Node Pure-Decode Plateau Comparison (`16× Ascend 950PR`, `EP16 = DP8 × TP2`)

Measured on a single 16-NPU Ascend 950PR node running a 78-layer MoE decoder (`75` MoE layers + `3` dense layers, `256` routed experts `Top-8` `W4A4` + `1` `W8A8` shared expert, `H=6144, I=2048`) with `MTP5` speculative decoding (`Eager` draft), `FULL_DECODE_ONLY` `ACLGraph` (`[6..36]`), and lossless `bf16_exact` return mode (prefill isolated to measure pure steady-state decode):

| Concurrency (`C`) | Local Rows / Rank (`B`) | Active DPs | Stock Multi-Op EP16 (`ms/step`) | `RailMegaMoE` (`ms/step`) | Step Latency Gain | Pure-Decode TPS (`Stock -> Rail`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C = 1` | `3` | `1 / 8` (`7` idle) | `38.04` | **`33.52`** | **`-11.9%`** (`-4.52 ms`) | — |
| `C = 8` | `3` | `8 / 8` | `46.24` | **`42.26`** | **`-8.6%`** (`-3.98 ms`) | `442.0 -> 484.2` (**`+9.6%`**) |
| `C = 16` | `6` | `8 / 8` | `50.27` | **`45.91`** | **`-8.7%`** (`-4.36 ms`) | `788.2 -> 871.3` (**`+10.5%`**) |
| `C = 32` | `12` | `8 / 8` | `56.65` | **`50.78`** | **`-10.4%`** (`-5.87 ms`) | `1,392.6 -> 1,605.8` (**`+15.3%`**) |
| `C = 48` | `18` | `8 / 8` | `67.18` | **`59.30`** | **`-11.7%`** (`-7.88 ms`) | `1,767.2 -> 2,081.2` (**`+17.8%`**) |

- **Graph Compilation Speedup**: Replacing multi-op dispatch/GMM/combine/norm chains with a single `RailMegaMoE` launch reduces `ACLGraph` static compile time per batch size from **`~110.4 s`** down to **`~63.1 s` (`-42.8%`)**.

### 2. Amdahl's Law Step Breakdown (Why `25%–43%` MoE Speedup Maps to `~10%–12%` Step Gain)

At `C = 32` (`B = 12`, `56.65 ms -> 50.78 ms/step`, saving `5.87 ms/step`), the target decode step decomposes as:

| Component (`C = 32`, `EP16 = DP8 × TP2`) | Latency (`ms/step`) | Share of Rail Step | Notes |
| --- | :---: | :---: | --- |
| `75` Target MoE Sublayers (`RailMegaMoE`, `bf16_exact`) | **`17.17`** (`228.89 µs/layer`) | `33.8%` | Down from `~23.04 ms` (**`-25.5%`** MoE speedup; was `40.7%` of baseline step) |
| `78` Sparse Attention + KV Paging + `3` Dense Layers | `~17.5` | `34.5%` | Unchanged by MoE kernel; dominated by attention & KV cache access |
| `5` Sequential Un-Graphed `Eager` `MTP5` Draft Passes | `~14.2` | `28.0%` | Biggest remaining E2E bottleneck when `MTP` runs in Eager mode |
| `75` Unfused Exit `AddRMSNorm + TP2 AllGather` (`sublayer` mode) | `1.88` (`25.05 µs/layer`) | `3.7%` | Eliminated when fused via `sublayer_ag` (see trade-off below) |
| **Total Pure-Decode Step** | **`50.78`** | **`100%`** | **`-5.87 ms/step` (`-10.4%`), `+15.3%` pure-decode TPS** |

### 3. Production Tuning Guidelines (`bf16_exact` vs `int8_group64` & `sublayer_ag`)

1. **Return Wire Precision (`bf16_exact` vs `int8_group64`) & `sublayer_ag` Pairing**:
   - At low local batch (`B <= 6`, `C <= 16`), `bf16_exact` is slightly faster than `int8_group64` (`-2.4` to `-2.5 µs/layer`) because skipping INT8 pack/unpack outweighs PCIe transfer savings on tiny payloads.
   - At medium/high batch (`B >= 12`, `C >= 32`), pairing `sublayer_ag` with uncompressed `bf16_exact` can introduce cross-PCIe + intra-UB2 memory contention (`253.9 -> 293.0 µs/layer` in micro-ablation), whereas pairing `sublayer_ag` with `int8_group64` (`-46.9%` PCIe return traffic, `cos > 0.99998`) drops total sublayer+exit-AG latency to **`238.6 µs/layer`** (saving **`~1.15 ms/step`** over `bf16_exact` + unfused AG).
   - **Rule of thumb**: Use `bf16_exact` for maximum numerical fidelity and `B <= 6`; enable `int8_group64` + `sublayer_ag` when optimizing `C >= 32` throughput after verifying task accuracy.
2. **Capture `MTP` Draft Layers into `ACLGraph` + `RailMegaMoE`**:
   - When speculative draft passes (`MTP3` / `MTP5`) run eagerly outside `ACLGraph`, they account for `~28%` (`~14 ms/step`) of step latency and dilute target-model MoE gains by Amdahl's law. Capturing draft steps with `RailMegaMoE` unlocks the largest next end-to-end gain (`~5–7 ms/step`).

---

## Production Accuracy Audit & Disaggregated PD Troubleshooting Guide

### 1. Distinguishing Normal Floating-Point Continuation Drift from Real Corruption

Even with lossless `bf16_exact` return mode, comparing `RailMegaMoE` against a stock multi-op MoE stack on greedy (`temperature = 0`) free-form continuations typically shows **`0/10` exact SHA-256 text matches**, whereas two runs of the same binary match `10/10`. **This alone does NOT indicate an accuracy bug**:

- Fusing `AddRMSNorm` + `BF16` `MegaGate` GEMM and folding `routed_scaling_factor` prior to domain reduction alters floating-point rounding by `1–2` BF16 ULPs. On near-tie Top-8 router logits (~`0.5%–0.7%` of rows in a single layer), a 1-ULP difference can swap the 8th selected expert and gradually diverge free-form text across 75 autoregressive layers.
- **Recommended Deterministic Audit Protocol**:
  1. **Structured Exact-Match Checklist**: Run a fixed long-context (`~5.4K` tokens) retrieval & arithmetic suite (`32` items, `C = 8`, `temperature = 0`, `max_tokens = 1024`), checking exact final answer, natural `stop` reason, zero UTF-8 replacement characters (`\ufffd`), and healthy reasoning-token lengths (`49–151` tokens). Verified **`32/32` (`100%`)** with `RailMegaMoE`.
  2. **Cross-Concurrency Bit-Exact Check (`C = 1` vs `C = 8`)**: Send the same deterministic prompts at `C = 1` (`7/8` idle DPs) and `C = 8` (`8/8` active DPs). Outputs must be **100% bit-exact identical (matching SHA-256)** across concurrency tiers, proving zero cross-request interference, zero `active_mask` / `skip_idle_local` bugs, and zero `ACLGraph` replay drift.

### 2. Safe `skip_idle_local=True` Under Uninitialized `empty_like` & Asymmetric TP2 Splits

In `vllm-ascend` `EP16 = DP8 × TP2`, `torch.ops.rail_megamoe.{sublayer,sublayer_ag,sublayer_rs}` allocate output tensors via `torch.empty_like(...)` to keep busy-rank overhead at zero. Two subtle pitfalls can occur if an idle rank simply returns early:

1. **Uninitialized HBM Garbage (`NaN` / `Inf`)**: Leaving `output`, `residual_out`, or `next_ag_out` unwritten on idle padding ranks allows stale HBM `NaN`s to leak into subsequent `RMSNorm` / `AllGather` ops.
2. **Asymmetric TP2 Pair Deadlock**: When a DP engine receives `1 <= real_tokens <= local_rows` tokens, `TP0` has active tokens (`local_skip == false`) while `TP1` holds only padding (`local_skip == true`). Skipping `rail_tp2_entry_rs_exchange` or `rail_tp2_exit_norm_allgather` on `TP1` would deadlock `TP0` waiting on `ub_tp2_rs_ready` / `ub_tp2_ag_ready`.

`RailMegaMoE` resolves both cleanly inside the C++ device kernel at **`0.00 µs`** busy-rank cost:
- `rail_classify_and_push_meta` still executes `rail_tp2_entry_rs_exchange` when `has_tp2_rs && tp2_local_rows > 0`, even under `local_skip == true`.
- `rail_tp2_exit_norm_allgather` encodes `local_skip` into the LSB of the monotonic UB2 ready tag (`my_ag_tag = (epoch << 1) | (local_skip ? 1 : 0)`): idle ranks skip `RMSNorm` and remote UB2 writes, signal `my_ag_tag` immediately, zero their local outputs (`rail_zero_gm_bf16_rows`), and still pull an active TP peer's valid slice (while an active rank zeroes an idle peer's slice locally). Both full-idle DPs and asymmetric `(TP0 active, TP1 idle)` pairs are verified in `tests/cpu_emu/emu_generic_megamoe.cpp` (Suite `8D`/`8E`) with `0x7FC0` NaN-poisoned buffers.

### 3. Disaggregated PD Cold-Burst KV Push Race (Symptom, 1-Minute Isolation & Fix Pattern)

When deploying `RailMegaMoE` inside a **Disaggregated Prefill–Decode (PD)** cluster with **Chunked Prefill + Prefix Caching + Asynchronous Push KV Connector**, you may encounter a striking failure signature that can easily be misattributed to the MoE kernel:

- **Symptom**: On a cold-cache concurrent burst (`C >= 8`) sharing a long system/document prefix (`~5.4K` tokens), `2–3` out of `32` requests output short repetitive garbage (e.g., broken prefixes), record only `0–1` reasoning tokens, and run all the way to `max_tokens = 1024` (`finish_reason = "length"`). Because `RailMegaMoE` shifts Decode batch completion timing by `~10%`, it can change the arrival skew on Prefill and expose a latent PD race that a slower baseline happened to mask.
- **Fast 1-Minute Isolation**:
  1. Send **1 single-request warmup (`C = 1`)** carrying the shared prefix so the Prefill prefix cache is warm, then run the exact `C = 8` evaluation batch.
  2. If `C = 8` immediately recovers to **`32/32` (`100%`)** (and standalone Decode without Prefill pushes is `32/32` and bit-exact `C = 1 == C = 8`), the MoE kernel is verified clean and the root cause is a **Prefill-side KV push race**.
- **Root Cause**:
  - When multiple requests sharing an uncached long prefix arrive in the same cold chunked-prefill burst, prefix-cache block allocation registers the shared blocks for follower requests before the leader's forward pass has finished computing those KV pages.
  - If the Prefill KV push connector's `start_load_kv` hook schedules asynchronous RDMA pushes for all cached block IDs without excluding blocks currently being written in the active forward step, Decode receives **uninitialized/stale HBM KV pages** for the shared prefix (e.g., `10/42` stale blocks on a `~5.4K` prompt), causing immediate attention collapse and degenerate repetition.
- **Fix Pattern (in your `vllm-ascend` Prefill KV connector & scheduler)**:
  1. **Exclude In-Flight Prefix Blocks from Pre-Forward Push**: In the Prefill push connector's `start_load_kv` path, compute the exact range of already-computed prefix blocks (`computed_block_end = num_computed_tokens // block_size`) and exclude any block index `>= computed_block_end` (or being populated during the current forward pass) from immediate pre-forward RDMA push; defer pushing newly computed blocks until post-forward `wait_for_save` completes after the Prefill compute stream finishes.
  2. **Guard Zero-Token Chunked-Prefill / PCP Steps**: In chunked-prefill / parallel-context metadata builders, explicitly guard `num_scheduled_tokens == 0` so empty steps return early instead of indexing empty token/sequence arrays during burst drains.
