# Integrating `rail-megamoe` into `vllm-ascend`

[`sublayer_plugin.py`](sublayer_plugin.py) shows the production integration pattern for `vllm-ascend` under `FULL_DECODE_ONLY` `ACLGraph` capture (`TP2 x DP8 x EP16` or `DP16 x EP16`):

1. **Zero-Duplicate-HBM Weight Packing**:
   - Intercept `process_weights_after_loading` on routed (`W4A4` / `W4A8`) and shared (`W8A8`) expert modules.
   - Pack directly into 950PR `FRACTAL_NZ` (`rmm.pack_w4a4_routed_weights`, `rmm.pack_w4a8_routed_weights`, `rmm.pack_w8a8_shared_weights`) and release the original GMM parameter storages (`gmm_bytes = 0`).
2. **Preserve `o_proj` MC2 `ReduceScatter` + Fuse Exit `Next-Layer RMSNorm & UB2 AllGather`**:
   - Keep `o_proj + tensor_model_parallel_reduce_scatter` intact so `vllm-ascend`'s `MatmulReduceScatterFusionPass` lowers it to hardware MC2 `npu_mm_reduce_scatter_base`.
   - Replace `post_attention_layernorm + mlp + next_layer.input_layernorm + tensor_model_parallel_all_gather` with a single `torch.ops.rail_megamoe.sublayer_ag` launch (`192 B` `RailCallArgs` passed by value into `aclrtLaunchKernelWithHostArgs`, 100% `ACLGraph`-capturable across 40–106 layers sharing one `512 MiB` `SharedRailWorkspace`).
3. **Idle-DP Full Bypass (`C < DP_SIZE`)**:
   - Wrap `Worker.execute_dummy_batch()` with `set_dp_idle_active_mask(True) ... finally: set_dp_idle_active_mask(False)`.
   - Inside the already-captured `ACLGraph`, `skip_idle_local=True` detects `active_mask == 0` on idle DP cards and skips `Entry Norm/Quant`, `MegaGate`, `SharedExpert`, local `rail_merge`, and `Exit UB2 AllGather` while still servicing intra-UB4 and same-lane PCIe routed proxy tasks for active DP peers.
