#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/comm/mega_moe.hpp>
#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/scheduler/mega_moe.hpp>
#include <deep_gemm/simd/mega_moe.hpp>
#include <deep_gemm/wire64_fast.hpp>
#include <deep_gemm/mxfp4_quant_simd.hpp>
#include <deep_gemm/sublayer_fusion_simd.hpp>
#include <deep_gemm/rail_async_2level.hpp>
#include <deep_gemm/utils/math.hpp>

#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>

namespace deep_gemm::mega_moe {

using layout::BLOCK_M;
using layout::BLOCK_N;

// Pipeline choices: double-buffer L0A/B and keep three A / four routed B stages in L1
constexpr uint32_t kNumL0Stages = 2;
constexpr uint32_t kNumL1AStages = 3, kNumL1BStages = 4, kNumSFStages = 2;

// Split each logical M-block between two FIX/epilogue buffers
constexpr uint32_t kNumEpilogueStages = 2;
constexpr uint32_t STORE_BLOCK_M = BLOCK_M / kNumEpilogueStages;

// FP8 compute shapes
// BLOCK_M  BLOCK_N  BLOCK_K  MAD_M  MAD_N  MAD_K
//     256      256      512    128    128    256
//     256      256      256    256    256    128
template <uint32_t kMadM, MoEQuantMode kQuantMode = MoEQuantMode::kW4A8MXFP>
struct MMAConfig {
    static constexpr bool kIsFP4 = (kQuantMode == MoEQuantMode::kW4A4MXFP4);
    static constexpr uint32_t kPack = kIsFP4 ? 2u : 1u;
    static constexpr uint32_t BLOCK_M = layout::BLOCK_M;
    static constexpr uint32_t BLOCK_N = layout::BLOCK_N;
    // W4A4 uses BLOCK_K=512 (MAD_K=256, 16KiB L0A / 1KiB L0A_SF) at M<=128 and BLOCK_K=256 (MAD_K=128, 16KiB L0A / 1KiB L0A_SF) at M=256!
    static constexpr uint32_t BLOCK_K = kIsFP4 ? (kMadM == 256u ? 256u : 512u) : (L0ASizeBytes / kMadM);
    static constexpr uint32_t MAD_M = kMadM;
    static constexpr uint32_t MAD_K = BLOCK_K / kNumL0Stages;
    static constexpr uint32_t MAD_N = kIsFP4 ? 256u : (L0BSizeBytes / kNumL0Stages / MAD_K);
    static_assert(BLOCK_N % MAD_N == 0);
    static_assert(MAD_M * BLOCK_N * sizeof(float) <= L0CSizeBytes);

    // Shared B uses up to 3 L1B stages on W4A8 (events 5-7), and W4A4 unlocks all 4 L1B 64 KiB stages (256 KiB, events 4-7)!
    template <uint32_t kMaxEvents = 3>
    static constexpr __aicore__ uint32_t get_num_shared_l1b_stages() {
        constexpr uint32_t stage_bytes = (BLOCK_N * BLOCK_K) / kPack;
        constexpr uint32_t num_slots = (kNumL1BStages * L0BSizeBytes) / stage_bytes;
        return num_slots < kMaxEvents ? num_slots : kMaxEvents;
    }
};

// AIC layout (KiB); shared and routed B occupy the same L1 region
// Memory  Region       Offset  Stages x size
// L1      A                 0      3 x 64
//         routed B        192      4 x 64
//         shared B        192      2 x 128 (M=128), 3 x 64 (M=256)
//         A SF            448      2 x 16
//         B SF            480      2 x 16
// L0A     A                 0      2 x 32
// L0B     B                 0      2 x 32
// L0C     FP32 accum        0      2 x 64 (M=128), 1 x 256 (M=256)

// AIC: L1A 0–2, SF 3–4, shared L1B 5–6 or 5–7
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1AFull{0}, kSFFull{3}, kSharedL1BFull{5};
constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1AEmpty{0}, kSFEmpty{3}, kSharedL1BEmpty{5};

// AIC: A uses 0–1; split-N B uses 2–3, otherwise readiness shares A's events
constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0AFull{0}, kL0BFull{2};
constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0AEmpty{0}, kL0BEmpty{2};

// AIV0: FP4 has 3 stages at 0; NZ has 2 stages at 0
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kFP4Full{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kFP4Empty{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kNZFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kNZEmpty{0};
constexpr PipeEvent<PIPE_V, PIPE_S> kMetadataDone{0};

// AIV1: pull 0–1 and push 2–5, full forward and empty backward
constexpr uint32_t kNumPullStages = 2, kNumPushStages = 4;
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kPullFull{0}, kPushFull{2};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kPullEmpty{0}, kPushEmpty{2};

// AIV1: top-k weights, epilogue output, and store completion
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kTopkFull{1};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kTopkEmpty{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kQuantFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kPullDone{0}, kStoresDone{2};

// AIV0/AIV1: reduce stages 6–7 and the final communication drain
constexpr uint32_t kNumReduceStages = 2;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kReduceFull{6};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kReduceOutputFull{6};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kReduceEmpty{6};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kCommDone{3};

// AIC/AIV0: MTE3 -> MTE1 full, MTE1 -> MTE3 empty
// Metadata uses flag 2 before routed L1B stages 0–3
constexpr IntraBlockEvent<0> kMetadataFull{2};
constexpr IntraBlockEvent<0> kL1BFull{0}, kL1BEmpty{0};

// AIC/AIV1: FIX -> V/S full, MTE3/S -> FIX empty
// Linear1 and Linear2 share the same epilogue credits
constexpr IntraBlockEvent<1> kEpilogueFull{0}, kEpilogueEmpty{0};

// Block sync: both AIVs' MTE3 -> AIC Scalar after final output stores
constexpr uint32_t kCombineDoneID = 4;

// CANN 9.2 forwards mode 12 but does not name write-through-share in its C API enum
constexpr auto kWriteThroughShare = static_cast<asc_store_l2_cache_mode>(12);

template <const auto& workspace>
struct CombineReduceState {
    static constexpr uint32_t kNumBitsPerWord = sizeof(uint32_t) * 8;
    static constexpr uint32_t kUninitializedStage = ~0u;

    // Resume at a channel boundary
    uint32_t token_idx, channel_idx = 0, stage_idx = kUninitializedStage;
    uint32_t num_remaining_tokens;

    uint32_t valid_topk_mask = 0;
    bool shared_output_ready = false;
    uint32_t blocking_rank_idx = 0;
    uint64_t completed_blocks[workspace.config.num_ranks]{};

    // One bit per owned token, strided by the AIV count
    uint32_t reduced_token_mask[ceil_div(workspace.config.num_max_tokens_per_rank, kNumAIVs * kNumBitsPerWord)]{};
};

// Describe staged UB scratch without allocating memory
template <const auto& workspace>
__aicore__ constexpr auto make_reduce_buffer(uint32_t addr = 0) {
    constexpr auto& config = workspace.config;
    constexpr uint32_t kNumInputs = config.num_topk + (config.num_shared_experts > 0);
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const uint32_t num_channels = (UBSizeBytes - addr) / (kNumReduceStages * (kNumInputs + 1) * sizeof(bfloat16_t)) /
        kNumChannelsPerVector * kNumChannelsPerVector;
    return ub_ptr<bfloat16_t>(kNumInputs + 1, config.hidden < num_channels ? config.hidden : num_channels, addr);
}

// True when all tokens are processed; each step issues one output chunk
template <const auto& workspace, bool kOverlapReduce>
__aicore__ inline bool advance_combine_reduce(__gm__ uint8_t* buffer, __gm__ bfloat16_t* output,
                                      uint32_t num_tokens, CombineReduceState<workspace>& state,
                                      const ub_ptr<bfloat16_t>& ub_reduce_inputs, uint32_t num_steps = ~0u) {
    constexpr auto& config = workspace.config;
    constexpr uint32_t kNumLinear2NBlocks = config.hidden / BLOCK_N;
    constexpr uint32_t kNumExpertsPerRank = config.num_experts / config.num_ranks;
    constexpr bool kHasSharedExperts = config.num_shared_experts > 0;

    const uint32_t num_chunk_channels = ub_reduce_inputs.shape_n;

    const auto combine_input = workspace.combine_input.get_ptr(buffer);
    const auto topk_idx = workspace.input.topk_idx.template get_ptr<uint64_t>(buffer);
    auto& stage_idx = state.stage_idx;

    // Wait for all active shared Linear2 cores
    if (kOverlapReduce and kHasSharedExperts and state.num_remaining_tokens > 0 and not state.shared_output_ready) {
        state.shared_output_ready = comm::is_block_ready<workspace>(buffer, layout::kLinear2Ready, 0,
            min(ceil_div(num_tokens, BLOCK_M) * kNumLinear2NBlocks, kNumAICores));
        if (not state.shared_output_ready)
            return false;
    }

    while (state.num_remaining_tokens > 0) {
        const uint32_t token_idx = state.token_idx;
        const uint32_t next_token_idx = not kOverlapReduce ? token_idx + 1 :
            token_idx + kNumAIVs < num_tokens ? token_idx + kNumAIVs : token_idx % kNumAIVs;
        const uint32_t word_idx = token_idx / (kNumAIVs * state.kNumBitsPerWord);
        const uint32_t token_bit = 1u << (token_idx / kNumAIVs % state.kNumBitsPerWord);

        // Skip completed tokens
        if (kOverlapReduce and (state.reduced_token_mask[word_idx] & token_bit)) {
            state.token_idx = next_token_idx;
            continue;
        }

        // Check the actual producer block for each route before the first chunk
        if (kOverlapReduce and state.channel_idx == 0) {
            state.valid_topk_mask = 0;
            for (uint32_t topk_slot_idx = 0; topk_slot_idx < config.num_topk; ++ topk_slot_idx) {
                const uint32_t token_topk_idx = token_idx * config.num_topk + topk_slot_idx;
                const uint64_t expert_idx = asc_load_dev(topk_idx + token_topk_idx);
                if (expert_idx >= config.num_experts)
                    continue;
                const uint32_t peer_idx = expert_idx / kNumExpertsPerRank;
                const uint32_t pool_block_idx = asc_load_dev(workspace.route_m_blocks.get_ptr(buffer, token_topk_idx));
                // Completed prefixes only advance; refresh a peer when its cached value is insufficient
                auto& completed_blocks = state.completed_blocks[peer_idx];
                if (pool_block_idx >= completed_blocks) {
                    completed_blocks = asc_load_dev(workspace.metadata.combine_ready_prefix.get_ptr(buffer, peer_idx));
                    if (pool_block_idx >= completed_blocks) {
                        state.blocking_rank_idx = peer_idx;
                        state.token_idx = next_token_idx;
                        return false;
                    }
                }
                state.valid_topk_mask |= 1u << topk_slot_idx;
            }
        }

        // Initialize UB credits on first use
        if (stage_idx == state.kUninitializedStage) {
            notify<PIPE_MTE3, PIPE_MTE2, kNumReduceStages>(kReduceEmpty);
            stage_idx = 0;
        }

        for (uint32_t channel_base = state.channel_idx; channel_base < config.hidden; channel_base += num_chunk_channels) {
            const uint32_t num_channels = min(config.hidden - channel_base, num_chunk_channels);
            wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, stage_idx);

            // Pack valid routes, then shared output; keep the reserved stage stride
            constexpr uint32_t num_inputs = config.num_topk + kHasSharedExperts;
            static_assert(num_inputs <= 32);
            uint32_t active_mask = 0;
            auto gates = reinterpret_cast<__ubuf__ float*>(ub_reduce_inputs[stage_idx].ptr() + num_inputs * num_chunk_channels);
            copy_gm_to_ub(gates, workspace.input.topk_weights.get_ptr(buffer, static_cast<uint64_t>(token_idx) * config.num_topk),
                          1, config.num_topk, config.num_topk * sizeof(float), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            for (uint32_t topk_slot_idx = 0; topk_slot_idx < config.num_topk + kHasSharedExperts; ++ topk_slot_idx) {
                if (topk_slot_idx < config.num_topk and (kOverlapReduce ? (state.valid_topk_mask & (1u << topk_slot_idx)) == 0 :
                        asc_load_dev(topk_idx + static_cast<uint64_t>(token_idx) * config.num_topk + topk_slot_idx) >= config.num_experts))
                    continue;
                active_mask |= 1u << topk_slot_idx;
                const auto src = combine_input + workspace.get_combine_m_idx(topk_slot_idx, token_idx) * config.hidden + channel_base;
                copy_gm_to_ub(ub_reduce_inputs[stage_idx].ptr() + topk_slot_idx * num_channels,
                              src, 1, num_channels, num_channels * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
            }
            notify<PIPE_MTE2, PIPE_V>(kReduceFull, stage_idx);

            // Accumulate in FP32, then round once to BF16
            wait<PIPE_MTE2, PIPE_V>(kReduceFull, stage_idx);
            vf_combine_reduce(ub_reduce_inputs[stage_idx].ptr(), num_inputs, num_channels, gates, active_mask, config.num_topk);
            notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, stage_idx);

            // Store BF16 output
            wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, stage_idx);
            copy_ub_to_gm(output + static_cast<uint64_t>(token_idx) * config.hidden + channel_base,
                          ub_reduce_inputs[stage_idx].ptr(), 1, num_channels,
                          num_channels * sizeof(bfloat16_t), kWriteThroughShare);
            notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, stage_idx);
            stage_idx = (stage_idx + 1) % kNumReduceStages;

            // Save the resume position
            state.channel_idx = channel_base + num_channels;
            if (state.channel_idx == config.hidden) {
                state.channel_idx = 0;
                state.token_idx = next_token_idx;
                if constexpr (kOverlapReduce)
                    state.reduced_token_mask[word_idx] |= token_bit;
                -- state.num_remaining_tokens;
            }

            if (-- num_steps == 0)
                return state.num_remaining_tokens == 0;
        }
    }
    return true;
}

template <const auto& workspace, bool kOverlapReduce>
__aicore__ __forceinline__ void combine_reduce(__gm__ uint8_t* buffer, __gm__ bfloat16_t* output,
                                              uint32_t num_tokens, uint32_t rank_idx, uint32_t aiv_idx,
                                              CombineReduceState<workspace>& reduce, const layout::SymBuffer<>& sym_buffer) {
    constexpr auto& config = workspace.config;

    // Drain communication before reusing UB
    if constexpr (kOverlapReduce) {
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
    } else {
        comm::rank_barrier<workspace, 1>(buffer, sym_buffer, aiv_idx);
    }

    // Drain reduce stages before changing chunk width
    if (reduce.stage_idx != reduce.kUninitializedStage)
        wait<PIPE_MTE3, PIPE_MTE2, kNumReduceStages>(kReduceEmpty);
    reduce.stage_idx = reduce.kUninitializedStage;

    // Reduce remaining tokens
    // After draining, both AIVs reuse UB from offset 0 for two reduce stages
    constexpr auto ub_reduce_inputs = make_reduce_buffer<workspace>();
    comm::wait_until([&]() __aicore__ {
        return advance_combine_reduce<workspace, kOverlapReduce>(buffer, output, num_tokens, reduce, ub_reduce_inputs);
    }, [&]() __aicore__ {
        if (config.num_shared_experts > 0 and not reduce.shared_output_ready) {
            comm::print_local_timeout(rank_idx);
            return;
        }
        // This is the last observed blocker; token_idx already points to the next probe
        const uint32_t peer_idx = reduce.blocking_rank_idx;
        comm::print_peer_timeout(rank_idx, aiv_idx, peer_idx,
            asc_load_dev(workspace.metadata.combine_ready_prefix.get_ptr(buffer, peer_idx)), false);
    });

    // Empty ranks also wait for peer writes before the next invocation reuses scratch
    if constexpr (kOverlapReduce) {
        for (uint32_t peer_idx = aiv_idx; peer_idx < config.num_ranks; peer_idx += kNumAIVs) {
            const auto prefix_ptr = workspace.metadata.combine_ready_prefix.get_ptr(buffer, peer_idx);
            comm::wait_until([&]() __aicore__ { return asc_load_dev(prefix_ptr) == ~uint64_t{0}; }, [&]() __aicore__ {
                comm::print_peer_timeout(rank_idx, aiv_idx, peer_idx, asc_load_dev(prefix_ptr), true);
            });
        }
    }
}

// AIV0: FP4 weights -> 256B-striped batched FP8 NZ -> L1B (DeepGEMM-Ascend Low-Latency PR #36!)
template <const auto& workspace, bool kOverlapReduce>
__aicore__ inline void aiv0_weight_pipeline(__gm__ uint8_t* buffer, __gm__ bfloat16_t* output,
                                            uint32_t num_tokens, CombineReduceState<workspace>& reduce, uint32_t num_total_m_blocks,
                                            const layout::Weights& weights, uint32_t core_idx) {
    static_assert(!kOverlapReduce, "2-level MegaMoE reclaims full 256 KiB AIV0 UB (kOverlapReduce == false)");
    (void)output;
    (void)num_tokens;
    (void)reduce;
    constexpr auto& config = workspace.config;
    constexpr uint32_t kNumLinear1NBlocks = config.intermediate_hidden / (BLOCK_N / 2);
    constexpr uint32_t kNumLinear2NBlocks = config.hidden / BLOCK_N;

    // Reclaim full 256 KiB AIV0 UB:
    //   [0 .. 128 KiB)   : 2 x 64 KiB batched FP4 stages (1 single 64 KiB GM->UB burst per BLOCK_K=512!)
    //   [128 .. 256 KiB) : 2 x 64 KiB FP8 NZ slots interleaved in 256-byte stripes!
    constexpr uint32_t kNumFP4Stages = 2, kNumNZStages = 2;
    constexpr ub_ptr<uint8_t> ub_fp4(1, L0BSizeBytes, 0); // 64 KiB per batched FP4 stage
    constexpr uint32_t kUbNZBase = ub_fp4.offset(kNumFP4Stages); // 128 KiB
    static_assert(kUbNZBase + 2u * L0BSizeBytes <= UBSizeBytes, "AIV0 256B-striped UB overflow");

    notify<PIPE_V, PIPE_MTE2, kNumFP4Stages>(kFP4Empty);
    notify<PIPE_MTE3, PIPE_V, kNumNZStages>(kNZEmpty);

    sched::LinearTaskState schedule;
    sched::ExpertCursor<workspace> expert_cursors[2]{};
    uint32_t fp4_stage_idx = 0;
    uint32_t nz_stage_idx = 0;
    uint32_t l1b_stage_idx = 0;

    while (true) {
        sched::BlockPhase block_phase;
        const auto task_idx = sched::take_linear_task<workspace>(0, num_total_m_blocks, schedule, core_idx, block_phase, true, num_tokens);
        if (block_phase == sched::BlockPhase::kNone)
            break;

        const bool is_linear1 = block_phase == sched::BlockPhase::kLinear1;
        const uint32_t num_n_blocks = is_linear1 ? kNumLinear1NBlocks : kNumLinear2NBlocks;
        const uint32_t num_k = is_linear1 ? config.hidden : config.intermediate_hidden;
        const uint32_t pool_block_idx = task_idx / num_n_blocks;
        const uint32_t n_block_idx = task_idx % num_n_blocks;
        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        const uint32_t valid_m = expert_cursors[layer_idx].advance_to(buffer, pool_block_idx);
        const auto weight_l2_hint = expert_cursors[layer_idx].num_expert_tokens > BLOCK_M ?
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP;
        const uint64_t weight_block_idx =
            static_cast<uint64_t>(expert_cursors[layer_idx].local_expert_idx) * num_n_blocks + n_block_idx;
        const auto weight_data = (is_linear1 ? weights.l1.data : weights.l2.data) +
                                 weight_block_idx * BLOCK_N * (num_k / 2);

        if (valid_m <= 128) {
            constexpr uint32_t BLOCK_K = MMAConfig<128>::BLOCK_K; // 512
            constexpr uint32_t MAD_N = MMAConfig<128>::MAD_N;     // 128
            constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(MAD_N, BLOCK_K, kNumL1AStages * L0ASizeBytes);
            auto ub_nz_striped = reinterpret_cast<__ubuf__ uint8_t*>(kUbNZBase);

            for (uint32_t k_idx = 0; k_idx < num_k; k_idx += BLOCK_K) {
                const uint32_t valid_k = min(BLOCK_K, num_k - k_idx);
                const uint32_t total_fp4_bytes = BLOCK_N * valid_k / 2; // 64 KiB (or 32 KiB on 256-K tail)
                auto src = const_cast<__gm__ uint8_t*>(weight_data + static_cast<uint64_t>(k_idx) * (BLOCK_N / 2));

                // 1 single coalesced 64 KiB GM->UB load for BOTH N-halves!
                wait<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
                copy_gm_to_ub(ub_fp4[fp4_stage_idx], src, 1, total_fp4_bytes, total_fp4_bytes, total_fp4_bytes, weight_l2_hint);
                notify<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);

                // 1 single batched VF call dequantizing BOTH N-halves into even/odd 256-byte UB stripes!
                wait<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);
                wait<PIPE_MTE3, PIPE_V>(kNZEmpty, 0);
                wait<PIPE_MTE3, PIPE_V>(kNZEmpty, 1);
                vf_fp4_nz_to_fp8_nz_batched2_striped(ub_fp4[fp4_stage_idx].ptr(), ub_nz_striped, valid_k);
                notify<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
                notify<PIPE_V, PIPE_MTE3>(kNZFull, 0);
                notify<PIPE_V, PIPE_MTE3>(kNZFull, 1);

                const uint16_t num_stripes = static_cast<uint16_t>((MAD_N * valid_k) / 256u);
                // Publish even 256B stripes (n_mad = 0) immediately so AIC begins MAD 0 without waiting for MAD 1!
                wait<PIPE_V, PIPE_MTE3>(kNZFull, 0);
                wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, l1b_stage_idx);
                asc_copy_ub2l1(l1b[l1b_stage_idx].template ptr<uint8_t>(), ub_nz_striped, num_stripes, 8u, 8u, 0u);
                notify_intra_block<PIPE_MTE3, 0>(kL1BFull, l1b_stage_idx);
                notify<PIPE_MTE3, PIPE_V>(kNZEmpty, 0);
                l1b_stage_idx = (l1b_stage_idx + 1) % kNumL1BStages;

                // Publish odd 256B stripes (n_mad = 128)
                wait<PIPE_V, PIPE_MTE3>(kNZFull, 1);
                wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, l1b_stage_idx);
                asc_copy_ub2l1(l1b[l1b_stage_idx].template ptr<uint8_t>(), ub_nz_striped + 256u, num_stripes, 8u, 8u, 0u);
                notify_intra_block<PIPE_MTE3, 0>(kL1BFull, l1b_stage_idx);
                notify<PIPE_MTE3, PIPE_V>(kNZEmpty, 1);
                l1b_stage_idx = (l1b_stage_idx + 1) % kNumL1BStages;

                fp4_stage_idx = (fp4_stage_idx + 1) % kNumFP4Stages;
            }
        } else {
            constexpr uint32_t BLOCK_K = MMAConfig<256>::BLOCK_K; // 256
            constexpr uint32_t MAD_N = MMAConfig<256>::MAD_N;     // 256
            constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(MAD_N, BLOCK_K, kNumL1AStages * L0ASizeBytes);
            (void)nz_stage_idx;
            auto ub_nz_contig = reinterpret_cast<__ubuf__ uint8_t*>(kUbNZBase);

            for (uint32_t k_idx = 0; k_idx < num_k; k_idx += BLOCK_K) {
                const uint32_t valid_k = min(BLOCK_K, num_k - k_idx);
                constexpr uint32_t kKSlab = 512;
                const uint32_t slab_start = k_idx / kKSlab * kKSlab;
                const uint32_t slab_k = min(kKSlab, num_k - slab_start);
                constexpr uint32_t kHalf = BLOCK_N / 2;
                auto src = const_cast<__gm__ uint8_t*>(weight_data + static_cast<uint64_t>(slab_start) * BLOCK_N / 2 +
                                                      (k_idx - slab_start) * kHalf / 2);
                const uint32_t row_bytes = kHalf * valid_k / 2;

                wait<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
                copy_gm_to_ub(ub_fp4[fp4_stage_idx], src, MAD_N / kHalf, row_bytes,
                              kHalf * slab_k / 2, row_bytes, weight_l2_hint);
                notify<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);

                wait<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);
                wait<PIPE_MTE3, PIPE_V>(kNZEmpty, 0);
                vf_fp4_nz_to_fp8_nz<MAD_N>(ub_fp4[fp4_stage_idx].ptr(), ub_nz_contig, valid_k);
                notify<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
                notify<PIPE_V, PIPE_MTE3>(kNZFull, 0);

                wait<PIPE_V, PIPE_MTE3>(kNZFull, 0);
                wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, l1b_stage_idx);
                asc_copy_ub2l1(l1b[l1b_stage_idx].template ptr<uint8_t>(), ub_nz_contig,
                               valid_k / get_frac_k<uint8_t>(), MAD_N, 0, 0);
                notify_intra_block<PIPE_MTE3, 0>(kL1BFull, l1b_stage_idx);
                notify<PIPE_MTE3, PIPE_V>(kNZEmpty, 0);

                fp4_stage_idx = (fp4_stage_idx + 1) % kNumFP4Stages;
                l1b_stage_idx = (l1b_stage_idx + 1) % kNumL1BStages;
            }
        }
    }

    // Drain initial PipeEvent credits back to 0 so `rail_aiv0_panel0_return_and_merge` safely reuses full AIV0 UB!
    wait<PIPE_V, PIPE_MTE2, kNumFP4Stages>(kFP4Empty);
    wait<PIPE_MTE3, PIPE_V, kNumNZStages>(kNZEmpty);
    asc_sync_pipe(PIPE_ALL);
}

// Dedicated 28-Core AIV0 Intra-Island UB_MEM Dispatch Pull for Native W4A4:
//   - Unleashes the 28 idle AIV0 cores immediately after `wait_dispatch_metadata` (`t6`) with 4 pull stages
//     (`kNumW4A4PullStages = 4`) while the 28 AIV1 cores dedicate 100% of `PIPE_V`/`PIPE_MTE3` to SwiGLU & UB push!
template <const auto& workspace, bool kOverlapReduce, typename Spec>
__aicore__ inline void aiv0_w4a4_dispatch_pull(__gm__ uint8_t* buffer,
                                               uint32_t num_tokens,
                                               uint32_t num_total_m_blocks,
                                               uint32_t core_idx,
                                               const layout::SymBuffer<>& sym_buffer,
                                               const RailDesc& rdesc) {
    if (num_total_m_blocks == 0u)
        return;

    constexpr auto& config = workspace.config;
    constexpr uint32_t kNumLinear1NBlocks = config.intermediate_hidden / (BLOCK_N / 2);
    constexpr uint32_t kNumRingBlocks = workspace.get_num_ring_blocks();
    constexpr bool kHasSharedExperts = config.num_shared_experts > 0;
    constexpr uint32_t kNumUBAlignmentBytes = 32;
    constexpr uint32_t kNumW4A4PullStages = 4;
    constexpr uint32_t kActRowBytes = Spec::kActRowBytes;

    constexpr ub_ptr<uint8_t> ub_pull_token(1, kActRowBytes, 0);
    constexpr ub_ptr<int16_t> ub_pull_sf(
        1, aligned(config.num_input_sf_pairs * sizeof(int16_t), kNumUBAlignmentBytes) / sizeof(int16_t),
        ub_pull_token.offset(kNumW4A4PullStages));
    constexpr ub_ptr<uint32_t> ub_src_m_begin(1, config.num_ranks, aligned(ub_pull_sf.offset(kNumW4A4PullStages), kNumUBAlignmentBytes));
    constexpr ub_ptr<uint32_t> ub_src_m_end(1, config.num_ranks, ub_src_m_begin.offset(1));
    static_assert(ub_src_m_end.offset(1) <= UBSizeBytes - 256u, "AIV0 W4A4 dispatch pull UB overflow");

    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kA0PullFull{0};
    constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kA0PullEmpty{0};
    set_flags<PIPE_MTE3, PIPE_MTE2, kNumW4A4PullStages, 0>();

    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, BLOCK_M) : 0u;
    const uint32_t rail_my_domain = rdesc.my_domain;
    const auto src_metadata = workspace.routed.src_metadata.get_ptr(buffer);
    const auto src_token_metadata = workspace.metadata.src_token_metadata.get_ptr(buffer);
    const auto l1_acts = workspace.routed.l1_acts.data.get_ptr(buffer);
    const auto l1_acts_sf = workspace.routed.l1_acts.sf.get_ptr(buffer);

    struct Aiv0DispatchPullState {
        uint32_t pool_block_idx = 0;
        uint32_t m_idx_in_block;
        uint32_t valid_m = 0;
        uint32_t owner_base = 0;
        uint32_t logical_worker = 0;
        sched::ExpertCursor<workspace> expert;
        uint32_t src_m_idx = 0, src_m_stride = 0, src_m_step = 0;
        uint32_t src_rank_idx = 0;
    };
    Aiv0DispatchPullState pull{.m_idx_in_block = core_idx, .logical_worker = core_idx};

    while (pull.pool_block_idx < num_total_m_blocks) {
        if (pull.m_idx_in_block >= BLOCK_M) {
            if (pull.logical_worker < pull.valid_m) {
                notify<PIPE_MTE3, PIPE_S>(kPullDone);
                wait<PIPE_MTE3, PIPE_S>(kPullDone);
                asc_sync_data_barrier(DSB_DDR);
                asc_atomic_add(
                    workspace.progress.blocks.get_ptr(
                        buffer, workspace.get_progress_idx(layout::kDispatched, num_shared_m_blocks + pull.pool_block_idx)),
                    1u);
            }
            pull.owner_base = (pull.owner_base + pull.valid_m) % kNumAICores;
            pull.logical_worker = (core_idx + kNumAICores - pull.owner_base) % kNumAICores;
            ++pull.pool_block_idx;
            pull.m_idx_in_block = pull.logical_worker;
            continue;
        }

        if (pull.m_idx_in_block == pull.logical_worker) {
            if (pull.pool_block_idx >= kNumRingBlocks) {
                comm::wait_until([&]() __aicore__ {
                    return comm::is_block_ready<workspace>(
                        buffer, layout::kLinear1Ready,
                        num_shared_m_blocks + pull.pool_block_idx - kNumRingBlocks,
                        kNumLinear1NBlocks);
                }, [&]() __aicore__ { comm::print_local_timeout(rail_my_domain); });
            }

            while (pull.pool_block_idx >= pull.expert.pool_block_end) {
                const uint32_t next_expert_idx = pull.expert.local_expert_idx + 1;
                uint32_t num_expert_tokens = 0, num_sources = 0;
                for (uint32_t src_rank_idx = 0; src_rank_idx < config.num_ranks; ++src_rank_idx) {
                    const uint32_t count = asc_load_dev(workspace.metadata.expert_recv_count.get_ptr(
                        buffer, workspace.get_expert_recv_idx(src_rank_idx, next_expert_idx)));
                    ub_src_m_begin.ptr()[src_rank_idx] = num_expert_tokens;
                    num_expert_tokens += count;
                    ub_src_m_end.ptr()[src_rank_idx] = num_expert_tokens;
                    num_sources += count != 0;
                }
                pull.expert.next_expert(num_expert_tokens);
                pull.src_rank_idx = 0;
                if (num_expert_tokens != 0) {
                    pull.src_m_stride = next_coprime(ceil_div(num_expert_tokens, num_sources), num_expert_tokens) % num_expert_tokens;
                    pull.src_m_step = kNumAICores * pull.src_m_stride % num_expert_tokens;
                }
            }
            uint32_t expert_m_begin;
            pull.valid_m = pull.expert.get_m_block_range(pull.pool_block_idx, expert_m_begin);
            pull.src_m_idx = static_cast<uint64_t>(expert_m_begin + pull.logical_worker) * pull.src_m_stride % pull.expert.num_expert_tokens;
            if (pull.src_m_idx < ub_src_m_begin.ptr()[pull.src_rank_idx])
                pull.src_rank_idx = 0;
        }

        uint32_t batch_stages[kNumW4A4PullStages];
        uint64_t batch_pool_m[kNumW4A4PullStages];
        uint64_t batch_ring_m[kNumW4A4PullStages];
        uint32_t batch_meta[kNumW4A4PullStages];
        uint32_t batch_cnt = 0u;

        // Round-21: Issue up to 4 back-to-back intra-island UB4 `PIPE_MTE2` reads concurrently before `PIPE_MTE3` local ring writes!
        for (uint32_t step_idx = 0; step_idx < kNumW4A4PullStages and pull.m_idx_in_block < pull.valid_m; ++step_idx) {
            const uint32_t m_idx_in_block = pull.m_idx_in_block;
            pull.m_idx_in_block += kNumAICores;
            const uint32_t stage_idx = (m_idx_in_block / kNumAICores) % kNumW4A4PullStages;
            const uint64_t pool_m_idx = static_cast<uint64_t>(pull.pool_block_idx) * BLOCK_M + m_idx_in_block;
            const uint64_t ring_m_idx = layout::get_ring_m_idx<workspace>(pull.pool_block_idx, m_idx_in_block);
            while (pull.src_m_idx >= ub_src_m_end.ptr()[pull.src_rank_idx])
                ++pull.src_rank_idx;
            const uint32_t src_rank_idx = pull.src_rank_idx;
            const uint32_t src_slot_idx = pull.src_m_idx - ub_src_m_begin.ptr()[src_rank_idx];

            pull.src_m_idx += pull.src_m_step;
            if (pull.src_m_idx >= pull.expert.num_expert_tokens) {
                pull.src_m_idx -= pull.expert.num_expert_tokens;
                pull.src_rank_idx = 0;
            }
            const auto remote_base = sym_buffer.map(buffer, src_rank_idx);

            wait<PIPE_MTE3, PIPE_MTE2>(kA0PullEmpty, stage_idx);
            const uint64_t token_metadata = asc_load_dev(src_token_metadata +
                workspace.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx, src_slot_idx));
            const uint32_t token_topk_idx = static_cast<uint32_t>(token_metadata);
            const uint32_t src_token_idx = token_topk_idx / config.num_topk;
            const uint32_t src_domain_idx = src_token_idx / Spec::kMaxRows;
            const uint32_t src_topk_idx = token_topk_idx % config.num_topk;
            const auto remote_token = workspace.input.acts.data.template get_ptr<uint8_t>(
                remote_base, static_cast<uint64_t>(src_token_idx) * kActRowBytes);
            const auto remote_sf = workspace.input.acts.sf.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * config.num_input_sf_pairs);

            const auto pull_act_l2 = (src_domain_idx == rail_my_domain)
                ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
                : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
            const auto pull_sf_l2 = (src_domain_idx == rail_my_domain && Spec::kIsSfSectorAligned)
                ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
            copy_gm_to_ub(ub_pull_token[stage_idx].ptr(), remote_token,
                          1, kActRowBytes, kActRowBytes, pull_act_l2);
            copy_gm_to_ub(ub_pull_sf[stage_idx].ptr(), remote_sf, 1, config.num_input_sf_pairs,
                          config.num_input_sf_pairs * sizeof(int16_t), pull_sf_l2);
            notify<PIPE_MTE2, PIPE_MTE3>(kA0PullFull, stage_idx);

            if constexpr (kOverlapReduce)
                asc_store_dev(workspace.route_m_blocks.get_ptr(remote_base, token_topk_idx), pull.pool_block_idx);
            batch_stages[batch_cnt] = stage_idx;
            batch_pool_m[batch_cnt] = pool_m_idx;
            batch_ring_m[batch_cnt] = ring_m_idx;
            batch_meta[batch_cnt] = static_cast<uint32_t>(workspace.get_combine_m_idx(src_topk_idx, src_token_idx)) | (src_rank_idx << 24);
            ++batch_cnt;
        }

        for (uint32_t bi = 0u; bi < batch_cnt; ++bi) {
            const uint32_t stage_idx = batch_stages[bi];
            const uint64_t ring_m_idx = batch_ring_m[bi];
            wait<PIPE_MTE2, PIPE_MTE3>(kA0PullFull, stage_idx);
            copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(l1_acts) + ring_m_idx * kActRowBytes,
                          ub_pull_token[stage_idx].ptr(), 1, kActRowBytes,
                          kActRowBytes, kWriteThroughShare);
            copy_ub_to_gm(l1_acts_sf + ring_m_idx * config.num_input_sf_pairs,
                          ub_pull_sf[stage_idx].ptr(), 1, config.num_input_sf_pairs,
                          config.num_input_sf_pairs * sizeof(int16_t), kWriteThroughShare);
            notify<PIPE_MTE3, PIPE_MTE2>(kA0PullEmpty, stage_idx);
            asc_store_dev(src_metadata + batch_pool_m[bi], batch_meta[bi]);
        }

        if (pull.m_idx_in_block >= pull.valid_m) {
            pull.m_idx_in_block = BLOCK_M;
        }
    }

    wait_flags<PIPE_MTE3, PIPE_MTE2, kNumW4A4PullStages, 0>();
    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
}

// AIC: shared and routed GEMMs
template <const auto& workspace, typename Spec>
__aicore__ inline void aic_gemm_pipeline(__gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t rank_idx,
                                         const layout::Weights& weights, uint32_t core_idx, const RailDesc& rdesc, uint64_t rail_epoch) {
    constexpr auto& config = workspace.config;
    constexpr uint32_t kNumRingBlocks = workspace.get_num_ring_blocks();
    constexpr bool kHasSharedExperts = config.num_shared_experts > 0;
    constexpr uint32_t kNumSFPairsPerChunk = 32;
    constexpr l1_ptr<int16_t> l1_sfa(BLOCK_M, kNumSFPairsPerChunk,
                                   kNumL1AStages * L0ASizeBytes + kNumL1BStages * L0BSizeBytes);
    constexpr l1_ptr<int16_t> l1_sfb(BLOCK_N, kNumSFPairsPerChunk, l1_sfa.offset(kNumSFStages));
    constexpr ub_ptr<bfloat16_t> ub_accum(STORE_BLOCK_M, BLOCK_N);
    static_assert(l1_sfb.offset(kNumSFStages) <= L1SizeBytes, "L1 overflow");

    const auto num_issued_gemms_ptr = workspace.progress.num_issued_gemms.get_ptr(buffer, core_idx);
    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, BLOCK_M) : 0;
    const bool reuse_shared_weights = num_shared_m_blocks > 1;
    const auto routed_output = workspace.routed.output.get_ptr(buffer);
    const auto combine_input = workspace.combine_input.get_ptr(buffer);

    // Initialize reuse credits
    asc_set_mmad_direction_n();
    notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0AEmpty);
    notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0BEmpty);
    constexpr uint32_t kAicNumL1AStages = Spec::kIsActFP4 ? 2u : kNumL1AStages;
    constexpr uint32_t kAicMaxDirectL1BEvents = Spec::kIsActFP4 ? 4u : 3u;
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kAicL1AFull{0}, kAicSFFull{Spec::kIsActFP4 ? 2 : 3}, kAicDirectL1BFull{Spec::kIsActFP4 ? 4 : 5};
    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kAicL1AEmpty{0}, kAicSFEmpty{Spec::kIsActFP4 ? 2 : 3}, kAicDirectL1BEmpty{Spec::kIsActFP4 ? 4 : 5};
    notify<PIPE_MTE1, PIPE_MTE2, kAicNumL1AStages>(kAicL1AEmpty);
    notify<PIPE_MTE1, PIPE_MTE2, kNumSFStages>(kAicSFEmpty);
    if constexpr (Spec::kIsDirectL1B or kHasSharedExperts)
        notify<PIPE_MTE1, PIPE_MTE2, kAicMaxDirectL1BEvents>(kAicDirectL1BEmpty);

    sched::LinearTaskState schedule;
    sched::ExpertCursor<workspace> expert_cursors[2]{};
    uint32_t l1a_stage_idx = 0;
    uint32_t l1b_stage_idx = 0;
    uint32_t cur_direct_l1b_stages = 0;
    uint32_t sf_stage_idx = 0;
    uint8_t num_issued_gemms = 0;
    bool routed_l1b_initialized = false;
    uint32_t num_total_m_blocks = 0;  // Routed pool only; shared blocks are separate
    bool metadata_ready = false;
    const auto num_m_blocks_certificate = workspace.metadata.num_m_blocks_certificate.get_ptr(buffer);

    while (true) {
        sched::BlockPhase block_phase;
        const auto task_idx = sched::take_linear_task<workspace>(
            num_tokens, num_total_m_blocks, schedule, core_idx, block_phase, metadata_ready, rdesc.rows);
        if (block_phase == sched::BlockPhase::kNone) {
            if (metadata_ready)
                break;

            // Consume metadata before routed L1B reuses the same intra-block event
            wait_intra_block<PIPE_S, 0>(kMetadataFull);
            num_total_m_blocks = asc_load_dev(num_m_blocks_certificate) & layout::kCountValueMask;
            metadata_ready = true;
            continue;
        }

        // Decode the GEMM task
        const bool is_shared = block_phase == sched::BlockPhase::kSharedLinear1 or block_phase == sched::BlockPhase::kSharedLinear2;
        const bool is_linear1 = block_phase == sched::BlockPhase::kLinear1 or block_phase == sched::BlockPhase::kSharedLinear1;

        // Shared experts widen Linear1 N and Linear2 K
        const uint32_t intermediate_hidden = is_shared ? config.shared_intermediate_hidden : config.intermediate_hidden;
        const uint32_t num_linear1_n_blocks = intermediate_hidden / (BLOCK_N / 2);
        const uint32_t num_n_blocks = is_linear1 ? num_linear1_n_blocks : config.hidden / BLOCK_N;
        const uint32_t num_k = is_linear1 ? config.hidden : intermediate_hidden;
        const uint32_t num_sf_pairs = num_k / MX_SF_DIVISOR;
        const uint32_t pool_block_idx = task_idx / num_n_blocks;
        const uint32_t n_block_idx = task_idx % num_n_blocks;
        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        const uint32_t valid_m = is_shared ? min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M) :
            expert_cursors[layer_idx].advance_to(buffer, pool_block_idx);
        const auto weight_sf_l2_hint = (is_shared ? reuse_shared_weights : expert_cursors[layer_idx].num_expert_tokens > BLOCK_M) ?
            asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP;
        const uint32_t aligned_valid_m = aligned(valid_m, FRAC_MN);
        const uint64_t weight_block_idx = is_shared ? n_block_idx :
            static_cast<uint64_t>(expert_cursors[layer_idx].local_expert_idx) * num_n_blocks + n_block_idx;
        const uint64_t sf_offset = weight_block_idx * num_sf_pairs * BLOCK_N;
        const auto task_weights = is_linear1 ? (is_shared ? weights.shared_l1 : weights.l1) : (is_shared ? weights.shared_l2 : weights.l2);

        const bool task_is_fp4 = Spec::kIsActFP4 and (not (is_shared and rdesc.shared_is_fp8));

        // Hand L1B over to AIV0 after shared tasks ONLY in W4A8 routed mode (where AIV0 unpacks FP4->FP8 NZ)
        if constexpr (not Spec::kIsDirectL1B) {
            if (not is_shared and not routed_l1b_initialized) {
                l1b_stage_idx = 0;
                notify_intra_block<PIPE_MTE1, 0, kNumL1BStages>(kL1BEmpty);
                routed_l1b_initialized = true;
            }
        }

        const uint32_t input_block_idx = is_shared ? pool_block_idx : layout::get_ring_block_idx<workspace>(pool_block_idx);
        const auto input_layout = is_linear1 ?
            (is_shared ? workspace.input.acts : workspace.routed.l1_acts) :
            (is_shared ? workspace.shared_l2_acts : workspace.routed.l2_acts);
        const uint64_t input_m_idx = static_cast<uint64_t>(input_block_idx) * BLOCK_M;
        const uint64_t raw_bound_x = (is_shared and is_linear1) ? rdesc.raw_x_addr : 0ull;
        const uint64_t raw_bound_sf = (is_shared and is_linear1) ? rdesc.raw_sf_addr : 0ull;
        const bool wait_fused_entry_quant = (is_shared and is_linear1 and raw_bound_x != 0ull and raw_bound_sf == 0ull);

        const auto compute = [&](auto mad_m_tag, auto quant_tag) __aicore__ {
            constexpr uint32_t MAD_M = decltype(mad_m_tag)::value;
            constexpr MoEQuantMode kTaskQuant = decltype(quant_tag)::value;
            constexpr bool kCurFP4 = (kTaskQuant == MoEQuantMode::kW4A4MXFP4);
            constexpr bool kCurDirectFP8 = (kTaskQuant == MoEQuantMode::kW8A8MXFP8);
            const bool direct_fp8_b = kCurDirectFP8 or (is_shared and not kCurFP4);
            const bool use_direct_l1b = kCurFP4 or direct_fp8_b;
            using act_dtype_t = std::conditional_t<kCurFP4, float4_e2m1x2_t, float8_e4m3_t>;
            constexpr uint32_t kActPack = kCurFP4 ? 2u : 1u;
            const uint32_t num_k_bytes = num_k / kActPack;

            __gm__ act_dtype_t* input = nullptr;
            __gm__ int16_t* input_sf = nullptr;
            if (is_shared and Spec::kIsActFP4 and (not kCurFP4)) {
                // Mixed-precision W8A8 MXFP8 SharedExpert inside W4A4 MXFP4 Routed kernel!
                if (is_linear1) {
                    input = reinterpret_cast<__gm__ act_dtype_t*>(rail_shared_fp8_l1_act_base<Spec, workspace>(buffer)) + input_m_idx * num_k_bytes;
                    input_sf = rail_shared_fp8_l1_sf_base<Spec, workspace>(buffer) + input_m_idx * num_sf_pairs;
                } else {
                    input = reinterpret_cast<__gm__ act_dtype_t*>(rail_shared_fp8_l2_act_base<Spec, workspace>(buffer)) + input_m_idx * num_k_bytes;
                    input_sf = rail_shared_fp8_l2_sf_base<Spec, workspace>(buffer) + input_m_idx * num_sf_pairs;
                }
            } else if (is_shared and is_linear1 and raw_bound_x != 0ull) {
                if (raw_bound_sf != 0ull and rdesc.rms_weight == nullptr) {
                    input = reinterpret_cast<__gm__ act_dtype_t*>(raw_bound_x) + input_m_idx * num_k_bytes;
                    input_sf = reinterpret_cast<__gm__ int16_t*>(raw_bound_sf) + input_m_idx * num_sf_pairs;
                } else {
                    input = reinterpret_cast<__gm__ act_dtype_t*>(rail_entry_quant_act_base<Spec, workspace>(buffer)) + input_m_idx * num_k_bytes;
                    input_sf = reinterpret_cast<__gm__ int16_t*>(rail_entry_quant_sf_base<Spec, workspace>(buffer)) + input_m_idx * num_sf_pairs;
                }
            } else {
                input = reinterpret_cast<__gm__ act_dtype_t*>(input_layout.data.get_ptr(buffer, input_m_idx * num_k_bytes));
                input_sf = input_layout.sf.get_ptr(buffer, input_m_idx * num_sf_pairs);
            }

            using Cfg = MMAConfig<MAD_M, kTaskQuant>;
            constexpr uint32_t BLOCK_K = Cfg::BLOCK_K;
            constexpr uint32_t MAD_K = Cfg::MAD_K;
            constexpr uint32_t MAD_N = Cfg::MAD_N;
            constexpr auto l0_full = BLOCK_N == MAD_N ? kL0AFull : kL0BFull;
            constexpr uint32_t kNumSharedL1BStages = Cfg::template get_num_shared_l1b_stages<kAicMaxDirectL1BEvents>();
            constexpr l1_ptr<act_dtype_t, Major::K> l1a(MAD_M, BLOCK_K, 0);
            constexpr l1_ptr<act_dtype_t, Major::K> l1b(MAD_N, BLOCK_K, 3 * L0ASizeBytes);
            constexpr l1_ptr<act_dtype_t, Major::K> shared_l1b(BLOCK_N, BLOCK_K, l1b.addr);
            constexpr l0a_ptr<act_dtype_t> l0a(MAD_M, MAD_K);
            constexpr l0b_ptr<act_dtype_t> l0b(MAD_N, MAD_K);
            constexpr l0c_ptr<float> l0c(MAD_M, MAD_N);

            // Non-blocking PIPE_MTE1->PIPE_MTE2 hardware fence ONLY when direct-L1B stage geometry changes
            // (e.g. 128 KiB 2-stage W8A8 Shared -> 64 KiB 4-stage W4A4 Routed, or M<=128 2-stage <-> M=256 3-stage W8A8):
            if (use_direct_l1b and cur_direct_l1b_stages != kNumSharedL1BStages) {
                if (cur_direct_l1b_stages != 0u) {
                    for (uint32_t s = 0; s < kAicMaxDirectL1BEvents; ++s)
                        wait<PIPE_MTE1, PIPE_MTE2>(kAicDirectL1BEmpty, s);
                    notify<PIPE_MTE1, PIPE_MTE2, kAicMaxDirectL1BEvents>(kAicDirectL1BEmpty);
                }
                l1b_stage_idx = 0;
                cur_direct_l1b_stages = kNumSharedL1BStages;
            }

            for (uint32_t k_idx = 0; k_idx < num_k; k_idx += BLOCK_K) {
                const uint32_t valid_k = min(BLOCK_K, num_k - k_idx);
                const uint32_t sf_pair_idx = k_idx / MX_SF_DIVISOR;
                const uint32_t num_chunk_pairs = min(kNumSFPairsPerChunk, num_sf_pairs - sf_pair_idx);

                if constexpr (kCurFP4) {
                    // 1 single contiguous 64 KiB GM->L1B HBM3 burst per K-step across all 4 L1B stages (256 KiB queue,
                    // zero strided 8 KiB DRAM page misses, and zero head-of-line blocking on l1_sfb / l1a)!
                    wait<PIPE_MTE1, PIPE_MTE2>(kAicDirectL1BEmpty, l1b_stage_idx);
                    const uint64_t weight_offset = weight_block_idx * BLOCK_N * (num_k / 2);
                    const l1_ptr<act_dtype_t, Major::K> w4a4_l1b_slot(BLOCK_N, BLOCK_K, l1b.addr + l1b_stage_idx * L0BSizeBytes);
                    asc_set_gm2l1_loop_size(1, 1);
                    asc_set_gm2l1_loop1_stride(0, 0);
                    asc_set_gm2l1_loop2_stride(0, 0);
                    asc_copy_gm2l1_align(w4a4_l1b_slot.template ptr<uint8_t>(),
                                         const_cast<__gm__ uint8_t*>(task_weights.data + weight_offset + static_cast<uint64_t>(k_idx) * (BLOCK_N / 2)),
                                         1, (BLOCK_N * valid_k) / 2, 0, 0, false,
                                         weight_sf_l2_hint,
                                         (BLOCK_N * BLOCK_K) / 2, (BLOCK_N * BLOCK_K) / 2);
                    notify<PIPE_MTE2, PIPE_MTE1>(kAicDirectL1BFull, l1b_stage_idx);
                } else if (direct_fp8_b) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kAicDirectL1BEmpty, l1b_stage_idx);
                    const uint64_t weight_offset = weight_block_idx * BLOCK_N * num_k;
                    const auto b_l2_hint = is_shared
                        ? (reuse_shared_weights ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP)
                        : weight_sf_l2_hint;
                    asc_set_gm2l1_loop_size(1, 1);
                    asc_set_gm2l1_loop1_stride(0, 0);
                    asc_set_gm2l1_loop2_stride(0, 0);
                    asc_copy_gm2l1_align(shared_l1b[l1b_stage_idx].template ptr<uint8_t>(),
                                         const_cast<__gm__ uint8_t*>(task_weights.data + weight_offset + static_cast<uint64_t>(k_idx) * BLOCK_N),
                                         1, BLOCK_N * valid_k, 0, 0, false,
                                         b_l2_hint,
                                         BLOCK_N * BLOCK_K, BLOCK_N * BLOCK_K);
                    notify<PIPE_MTE2, PIPE_MTE1>(kAicDirectL1BFull, l1b_stage_idx);
                }

                if (sf_pair_idx % kNumSFPairsPerChunk == 0) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kAicSFEmpty, sf_stage_idx);
                    copy_gm_to_l1_mx(l1_sfb[sf_stage_idx],
                                     gm_ptr<int16_t, Major::MN>(BLOCK_N, reinterpret_cast<uintptr_t>(task_weights.sf + sf_offset + sf_pair_idx * BLOCK_N)),
                                     BLOCK_N, num_chunk_pairs, weight_sf_l2_hint);
                }

                if (k_idx == 0) {
                    if (wait_fused_entry_quant) {
                        auto ctl = rail_ctl<workspace>(buffer);
                        comm::wait_until([&]() __aicore__ {
                            return asc_load_dev(&ctl->local_entry_quant_done.value) >= rail_epoch;
                        }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
                    } else if (not is_shared or not is_linear1) {
                        comm::wait_for_block<workspace>(buffer, rank_idx,
                            is_linear1 ? layout::kDispatched : layout::kLinear1Ready,
                            (is_shared ? 0 : num_shared_m_blocks) + pool_block_idx,
                            is_linear1 ? min(valid_m, kNumAICores) : num_linear1_n_blocks);
                    }
                }

                wait<PIPE_MTE1, PIPE_MTE2>(kAicL1AEmpty, l1a_stage_idx);
                copy_gm_to_l1(l1a[l1a_stage_idx],
                              gm_ptr<act_dtype_t, Major::K>(num_k_bytes, reinterpret_cast<uintptr_t>(input + (k_idx / kActPack))),
                              valid_m, valid_k, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                notify<PIPE_MTE2, PIPE_MTE1>(kAicL1AFull, l1a_stage_idx);

                if (sf_pair_idx % kNumSFPairsPerChunk == 0) {
                    if (is_linear1) {
                        copy_gm_to_l1_mx(l1_sfa[sf_stage_idx],
                                         gm_ptr<int16_t, Major::K>(num_sf_pairs, reinterpret_cast<uintptr_t>(input_sf + sf_pair_idx)),
                                         valid_m, num_chunk_pairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    } else {
                        copy_gm_to_l1_mx(l1_sfa[sf_stage_idx],
                                         gm_ptr<int16_t, Major::MN>(BLOCK_M, reinterpret_cast<uintptr_t>(input_sf + sf_pair_idx * BLOCK_M)),
                                         valid_m, num_chunk_pairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    }
                    notify<PIPE_MTE2, PIPE_MTE1>(kAicSFFull, sf_stage_idx);
                }

                wait<PIPE_MTE2, PIPE_MTE1>(kAicL1AFull, l1a_stage_idx);
                if (use_direct_l1b) {
                    wait<PIPE_MTE2, PIPE_MTE1>(kAicDirectL1BFull, l1b_stage_idx);
                } else {
                    for (uint32_t n_mad_idx = 0; n_mad_idx < BLOCK_N; n_mad_idx += MAD_N)
                        wait_intra_block<PIPE_MTE1, 0>(kL1BFull, (l1b_stage_idx + n_mad_idx / MAD_N) % kNumL1BStages);
                }

                for (uint32_t k_mad_idx = 0; k_mad_idx < valid_k; k_mad_idx += MAD_K) {
                    const uint32_t l0a_stage_idx = k_mad_idx / MAD_K;
                    const uint32_t sf_pair_idx_in_chunk = (sf_pair_idx + k_mad_idx / MX_SF_DIVISOR) % kNumSFPairsPerChunk;
                    const auto l0a_mad = l0a[l0a_stage_idx].as_mad_aligned(aligned_valid_m, MAD_K);
                    wait<PIPE_M, PIPE_MTE1>(kL0AEmpty, l0a_stage_idx);
                    copy_l1_to_l0a(l0a_mad, l1a[l1a_stage_idx], 0, k_mad_idx);
                    if (sf_pair_idx % kNumSFPairsPerChunk == 0 and k_mad_idx == 0)
                        wait<PIPE_MTE2, PIPE_MTE1>(kAicSFFull, sf_stage_idx);
                    copy_l1_to_l0a_mx(l0a_mad, l1_sfa[sf_stage_idx], 0, sf_pair_idx_in_chunk, MAD_K);
                    const bool is_last_k = k_idx + k_mad_idx + MAD_K == num_k;

                    for (uint32_t n_mad_idx = 0; n_mad_idx < BLOCK_N; n_mad_idx += MAD_N) {
                        const uint32_t l0c_idx = n_mad_idx / MAD_N;
                        const uint32_t l0b_stage_idx = (l0a_stage_idx * (BLOCK_N / MAD_N) + l0c_idx) % kNumL0Stages;
                        const uint32_t cur_l1b_slot = (l1b_stage_idx + l0c_idx) % kNumL1BStages;
                        wait<PIPE_M, PIPE_MTE1>(kL0BEmpty, l0b_stage_idx);
                        const auto l0b_slot = kCurFP4 ? l0b_ptr<act_dtype_t>(MAD_N, MAD_K, l0b_stage_idx * (L0BSizeBytes / kNumL0Stages)) : l0b[l0b_stage_idx];
                        const auto l1b_src = kCurFP4 ? l1_ptr<act_dtype_t, Major::K>(BLOCK_N, BLOCK_K, l1b.addr + l1b_stage_idx * L0BSizeBytes) : (direct_fp8_b ? shared_l1b[l1b_stage_idx] : l1b[cur_l1b_slot]);
                        copy_l1_to_l0b(l0b_slot, l1b_src, use_direct_l1b ? n_mad_idx : 0, k_mad_idx);
                        copy_l1_to_l0b_mx(l0b_slot, l1_sfb[sf_stage_idx], n_mad_idx, sf_pair_idx_in_chunk, MAD_K);
                        notify<PIPE_MTE1, PIPE_M>(l0_full, l0b_stage_idx);

                        const auto l0c_mad = l0c[l0c_idx].as_mad_aligned(aligned_valid_m, MAD_N);
                        const bool split_m_fix = is_linear1 and (valid_m > STORE_BLOCK_M);
                        wait<PIPE_MTE1, PIPE_M>(l0_full, l0b_stage_idx);
                        if (split_m_fix and (k_idx + k_mad_idx == 0)) {
                            asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID0);
                            asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID0);
                        }
                        mad(l0c_mad, l0a_mad, l0b_slot, aligned_valid_m, MAD_N, MAD_K,
                            split_m_fix ? asc_unit_flag_mode::DISABLE
                                        : (is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP),
                            k_idx + k_mad_idx == 0);
                        if (n_mad_idx + MAD_N == BLOCK_N)
                            notify<PIPE_M, PIPE_MTE1>(kL0AEmpty, l0a_stage_idx);
                        notify<PIPE_M, PIPE_MTE1>(kL0BEmpty, l0b_stage_idx);
                        if (not is_last_k)
                            continue;

                        if (block_phase == sched::BlockPhase::kLinear2 and n_mad_idx == 0 and pool_block_idx >= kNumRingBlocks)
                            comm::wait_for_block<workspace>(buffer, rank_idx, layout::kCombineSent,
                                                            num_shared_m_blocks + pool_block_idx - kNumRingBlocks, kNumAICores);

                        if (split_m_fix) {
                            asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
                            asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
                        }
                        const uint32_t fix_step_m = is_linear1 ? STORE_BLOCK_M : valid_m;
                        for (uint32_t m_idx_in_block = 0; m_idx_in_block < valid_m; m_idx_in_block += fix_step_m) {
                            const uint32_t ub_stage_idx = m_idx_in_block / STORE_BLOCK_M;
                            if (n_mad_idx == 0)
                                wait_intra_block<PIPE_FIX, 1>(kEpilogueEmpty, ub_stage_idx);
                            if (is_linear1) {
                                const ub_ptr<bfloat16_t> ub_dst(STORE_BLOCK_M, BLOCK_N,
                                                                ub_accum[ub_stage_idx].addr + n_mad_idx * sizeof(bfloat16_t));
                                copy_l0c_to_ub(ub_dst, l0c_mad.offset_nz_m(m_idx_in_block),
                                               min(STORE_BLOCK_M, valid_m - m_idx_in_block),
                                               MAD_N, asc_dual_dst_mode::DUAL_DST_DISABLE, 1,
                                               infer_quant_mode<bfloat16_t, float>(), false, false,
                                               split_m_fix ? asc_unit_flag_mode::DISABLE : asc_unit_flag_mode::ENABLE_UPDATE);
                            } else {
                                const auto output_base = is_shared ? combine_input : routed_output;
                                const uint64_t output_m_idx = is_shared ?
                                    workspace.get_combine_m_idx(config.num_topk, static_cast<uint64_t>(pool_block_idx) * BLOCK_M) :
                                    layout::get_ring_m_idx<workspace>(pool_block_idx);
                                const auto l2_output = output_base + output_m_idx * config.hidden + n_block_idx * BLOCK_N + n_mad_idx;
                                copy_l0c_to_gm(l2_output, l0c_mad, valid_m, MAD_N, config.hidden, kWriteThroughShare);
                            }
                            if (n_mad_idx + MAD_N == BLOCK_N)
                                notify_intra_block<PIPE_FIX, 1>(kEpilogueFull, ub_stage_idx);
                        }
                        if (split_m_fix) {
                            asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID0);
                            asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID0);
                        }
                    }
                }

                if (use_direct_l1b) {
                    notify<PIPE_MTE1, PIPE_MTE2>(kAicDirectL1BEmpty, l1b_stage_idx);
                    l1b_stage_idx = (l1b_stage_idx + 1) % kNumSharedL1BStages;
                } else {
                    for (uint32_t n_mad_idx = 0; n_mad_idx < BLOCK_N; n_mad_idx += MAD_N)
                        notify_intra_block<PIPE_MTE1, 0>(kL1BEmpty, (l1b_stage_idx + n_mad_idx / MAD_N) % kNumL1BStages);
                    l1b_stage_idx = (l1b_stage_idx + (BLOCK_N / MAD_N)) % kNumL1BStages;
                }
                notify<PIPE_MTE1, PIPE_MTE2>(kAicL1AEmpty, l1a_stage_idx);
                l1a_stage_idx = (l1a_stage_idx + 1) % kAicNumL1AStages;

                if ((sf_pair_idx + BLOCK_K / MX_SF_DIVISOR) % kNumSFPairsPerChunk == 0 or k_idx + valid_k == num_k) {
                    notify<PIPE_MTE1, PIPE_MTE2>(kAicSFEmpty, sf_stage_idx);
                    sf_stage_idx = (sf_stage_idx + 1) % kNumSFStages;
                }
            }
        };

        if constexpr (Spec::kIsActFP4) {
            if (not task_is_fp4) {
                if ((is_shared ? num_tokens : valid_m) <= 128)
                    compute(std::integral_constant<uint32_t, 128u>{},
                            std::integral_constant<MoEQuantMode, MoEQuantMode::kW8A8MXFP8>{});
                else
                    compute(std::integral_constant<uint32_t, 256u>{},
                            std::integral_constant<MoEQuantMode, MoEQuantMode::kW8A8MXFP8>{});
            } else {
                if ((is_shared ? num_tokens : valid_m) <= 128)
                    compute(std::integral_constant<uint32_t, 128u>{},
                            std::integral_constant<MoEQuantMode, MoEQuantMode::kW4A4MXFP4>{});
                else
                    compute(std::integral_constant<uint32_t, 256u>{},
                            std::integral_constant<MoEQuantMode, MoEQuantMode::kW4A4MXFP4>{});
            }
        } else {
            if ((is_shared ? num_tokens : valid_m) <= 128)
                compute(std::integral_constant<uint32_t, 128u>{},
                        std::integral_constant<MoEQuantMode, Spec::kQuantMode>{});
            else
                compute(std::integral_constant<uint32_t, 256u>{},
                        std::integral_constant<MoEQuantMode, Spec::kQuantMode>{});
        }

        asc_store_dev(num_issued_gemms_ptr, ++ num_issued_gemms);
    }
    if constexpr (kHasSharedExperts) {
        asc_sync_pipe(PIPE_ALL);
        asc_sync_data_barrier(DSB_DDR);
    }
}

// AIV1: epilogue, dispatch, and combine
template <const auto& workspace, bool kOverlapReduce, typename Spec>
__aicore__ inline void aiv1_epilogue_comm(__gm__ uint8_t* buffer, __gm__ bfloat16_t* output,
                                          uint32_t num_tokens, uint32_t rank_idx,
                                          CombineReduceState<workspace>& reduce,
                                          float activation_clamp, uint32_t core_idx, const layout::SymBuffer<>& sym_buffer,
                                          const RailDesc& rdesc, uint64_t rail_epoch) {
    constexpr auto& config = workspace.config;
    constexpr uint32_t kNumLinear1NBlocks = config.intermediate_hidden / (BLOCK_N / 2);
    constexpr uint32_t kNumLinear2NBlocks = config.hidden / BLOCK_N;
    constexpr uint32_t kNumSharedLinear1NBlocks = config.shared_intermediate_hidden / (BLOCK_N / 2);
    constexpr uint32_t kNumRingBlocks = workspace.get_num_ring_blocks();
    constexpr bool kHasSharedExperts = config.num_shared_experts > 0;

    constexpr uint32_t kNumOutputSFPairs = 2;
    constexpr uint32_t kNumUBAlignmentBytes = 32;

    // AIV1 UB in address order (bytes); H=hidden, R=num_ranks
    // Region        Buffers  Bytes/buffer
    // FIX accum           2  STORE_BLOCK_M * BLOCK_N * 2
    // Route weights       1  STORE_BLOCK_M * 4
    // Output SF           2  STORE_BLOCK_M * 4
    // Pull tokens         2  H
    // Pull SF             2  align(H/32, 32)
    // Source begin/end    2  R * 4
    // Push tokens         4  H * 2
    // Reduce              2  Fits remaining UB, rounded down to whole vectors
    // Source begin and push tokens start at 32-byte boundaries
    constexpr ub_ptr<bfloat16_t> ub_accum(STORE_BLOCK_M, BLOCK_N);
    constexpr ub_ptr<float> ub_route_weights(1, STORE_BLOCK_M, ub_accum.offset(kNumEpilogueStages));
    constexpr ub_ptr<int16_t> ub_output_sf(kNumOutputSFPairs, STORE_BLOCK_M, ub_route_weights.offset(1));

    // Dispatch inputs and source ranges (W4A4 pulls packed FP4 = config.hidden / 2 bytes!)
    constexpr uint32_t kActRowBytes = Spec::kActRowBytes;
    constexpr uint32_t kPanelCols = Spec::kPanelCols;
    constexpr ub_ptr<uint8_t> ub_pull_token(1, kActRowBytes, ub_output_sf.offset(kNumEpilogueStages));
    constexpr ub_ptr<int16_t> ub_pull_sf(1, aligned(config.num_input_sf_pairs * sizeof(int16_t), kNumUBAlignmentBytes) / sizeof(int16_t),
                                         ub_pull_token.offset(kNumPullStages));
    constexpr ub_ptr<uint32_t> ub_src_m_begin(1, config.num_ranks, aligned(ub_pull_sf.offset(kNumPullStages), kNumUBAlignmentBytes));
    constexpr ub_ptr<uint32_t> ub_src_m_end(1, config.num_ranks, ub_src_m_begin.offset(1));

    // Combine sends (1 panel = kPanelCols BF16 per stage) and reduction
    constexpr ub_ptr<bfloat16_t> ub_push_token(1, kPanelCols, aligned(ub_src_m_end.offset(1), kNumUBAlignmentBytes));
    constexpr auto ub_reduce_inputs = make_reduce_buffer<workspace>(ub_push_token.offset(kNumPushStages));

    // Size the reduce window from local output tokens
    const uint32_t num_reduce_window_m_blocks = max(ceil_div(num_tokens, BLOCK_M), 1u);
    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, BLOCK_M) : 0;

    static_assert(ub_push_token.offset(kNumPushStages) <= UBSizeBytes - 256u, "AIV1 UB overflow");

    notify_intra_block<PIPE_MTE3, 1, kNumEpilogueStages>(kEpilogueEmpty);
    notify<PIPE_MTE3, PIPE_MTE2, kNumPushStages>(kPushEmpty);
    if constexpr (not Spec::kIsDirectL1B)
        notify<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);
    const uint32_t rail_my_domain = rdesc.my_domain;

    const auto routed_weights = workspace.routed.topk_weights.get_ptr(buffer);
    const auto src_metadata = workspace.routed.src_metadata.get_ptr(buffer);
    const auto src_token_metadata = workspace.metadata.src_token_metadata.get_ptr(buffer);

    uint32_t num_total_m_blocks = 0;  // Routed pool only; shared blocks are separate
    bool metadata_ready = false;
    const auto num_m_blocks_certificate = workspace.metadata.num_m_blocks_certificate.get_ptr(buffer);

    const auto publish_block_progress = [&](layout::ProgressStage stage,
                                            uint32_t slot_begin, uint32_t num_slots, uint32_t delta = 1u) __aicore__ {
        if (stage == layout::kLinear1Ready or stage == layout::kCombineSent) {
            notify<PIPE_MTE3, PIPE_S>(kStoresDone);
            wait<PIPE_MTE3, PIPE_S>(kStoresDone);
        }

        asc_sync_data_barrier(DSB_DDR);
        for (uint32_t slot_offset = 0; slot_offset < num_slots; ++ slot_offset)
            asc_atomic_add(workspace.progress.blocks.get_ptr(buffer, workspace.get_progress_idx(stage, slot_begin) + slot_offset), delta);
    };

    const auto num_issued_gemms_ptr = workspace.progress.num_issued_gemms.get_ptr(buffer, core_idx);

    const auto l1_acts = workspace.routed.l1_acts.data.get_ptr(buffer);
    const auto l1_acts_sf = workspace.routed.l1_acts.sf.get_ptr(buffer);
    (void)routed_weights;
    struct DispatchPullState {
        uint32_t pool_block_idx = 0;
        uint32_t m_idx_in_block;  // BLOCK_M marks pending stores
        uint32_t valid_m;
        uint32_t owner_base = 0;
        uint32_t logical_worker = 0;
        sched::ExpertCursor<workspace> expert;

        // Permute the concatenated source rows without changing their counts
        uint32_t src_m_idx = 0, src_m_stride = 0, src_m_step = 0;
        uint32_t src_rank_idx = 0;
    };
    DispatchPullState pull{.m_idx_in_block = core_idx, .logical_worker = core_idx};

    // Pull one batch of input rows with continuous prefix-row worker rotation across 28 AIV1s
    const auto advance_dispatch_pull = [&]() __aicore__ {
        if (pull.pool_block_idx == num_total_m_blocks)
            return;

        if (pull.m_idx_in_block >= BLOCK_M) {
            // Only owners of one or more rows in this M-block have outstanding stores (`min(valid_m, 28)` owners!)
            if (pull.logical_worker < pull.valid_m) {
                wait<PIPE_MTE3, PIPE_S>(kPullDone);
                publish_block_progress(layout::kDispatched, num_shared_m_blocks + pull.pool_block_idx, 1);
            }
            pull.owner_base = (pull.owner_base + pull.valid_m) % kNumAICores;
            pull.logical_worker = (core_idx + kNumAICores - pull.owner_base) % kNumAICores;
            ++ pull.pool_block_idx;
            pull.m_idx_in_block = pull.logical_worker;
            return;
        }

        if (pull.m_idx_in_block == pull.logical_worker) {
            // Reuse input rows after all Linear1 N-blocks finish
            if (pull.pool_block_idx >= kNumRingBlocks and
                    not comm::is_block_ready<workspace>(buffer, layout::kLinear1Ready,
                                                        num_shared_m_blocks + pull.pool_block_idx - kNumRingBlocks,
                                                        kNumLinear1NBlocks))
                return;

            // Load source counts and advance the expert
            while (pull.pool_block_idx >= pull.expert.pool_block_end) {
                const uint32_t next_expert_idx = pull.expert.local_expert_idx + 1;
                uint32_t num_expert_tokens = 0, num_sources = 0;
                for (uint32_t src_rank_idx = 0; src_rank_idx < config.num_ranks; ++ src_rank_idx) {
                    const uint32_t count = asc_load_dev(workspace.metadata.expert_recv_count.get_ptr(
                        buffer, workspace.get_expert_recv_idx(src_rank_idx, next_expert_idx)));
                    ub_src_m_begin.ptr()[src_rank_idx] = num_expert_tokens;
                    num_expert_tokens += count;
                    ub_src_m_end.ptr()[src_rank_idx] = num_expert_tokens;
                    num_sources += count != 0;
                }
                pull.expert.next_expert(num_expert_tokens);
                pull.src_rank_idx = 0;
                if (num_expert_tokens != 0) {
                    pull.src_m_stride = next_coprime(ceil_div(num_expert_tokens, num_sources), num_expert_tokens) % num_expert_tokens;
                    pull.src_m_step = kNumAICores * pull.src_m_stride % num_expert_tokens;
                }
            }
            uint32_t expert_m_begin;
            pull.valid_m = pull.expert.get_m_block_range(pull.pool_block_idx, expert_m_begin);
            pull.src_m_idx = static_cast<uint64_t>(expert_m_begin + pull.logical_worker) * pull.src_m_stride % pull.expert.num_expert_tokens;
            if (pull.src_m_idx < ub_src_m_begin.ptr()[pull.src_rank_idx])
                pull.src_rank_idx = 0;
        }

        for (uint32_t step_idx = 0; step_idx < kNumPullStages and pull.m_idx_in_block < pull.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = pull.m_idx_in_block;
            pull.m_idx_in_block += kNumAICores;
            const uint32_t stage_idx = m_idx_in_block / kNumAICores % kNumPullStages;
            const uint64_t pool_m_idx = static_cast<uint64_t>(pull.pool_block_idx) * BLOCK_M + m_idx_in_block;
            const uint64_t ring_m_idx = layout::get_ring_m_idx<workspace>(pull.pool_block_idx, m_idx_in_block);
            while (pull.src_m_idx >= ub_src_m_end.ptr()[pull.src_rank_idx])
                ++ pull.src_rank_idx;
            const uint32_t src_rank_idx = pull.src_rank_idx;
            const uint32_t src_slot_idx = pull.src_m_idx - ub_src_m_begin.ptr()[src_rank_idx];

            pull.src_m_idx += pull.src_m_step;
            if (pull.src_m_idx >= pull.expert.num_expert_tokens) {
                pull.src_m_idx -= pull.expert.num_expert_tokens;
                pull.src_rank_idx = 0;
            }
            const auto remote_base = sym_buffer.map(buffer, src_rank_idx);

            // Resolve the source token
            wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
            const uint64_t token_metadata = asc_load_dev(src_token_metadata +
                workspace.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx, src_slot_idx));
            const uint32_t token_topk_idx = static_cast<uint32_t>(token_metadata);
            const uint32_t src_token_idx = token_topk_idx / config.num_topk;
            const uint32_t src_domain_idx = src_token_idx / Spec::kMaxRows;
            const uint32_t src_topk_idx = token_topk_idx % config.num_topk;
            const auto remote_token = workspace.input.acts.data.template get_ptr<uint8_t>(
                remote_base, static_cast<uint64_t>(src_token_idx) * kActRowBytes);
            const auto remote_sf = workspace.input.acts.sf.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * config.num_input_sf_pairs);

            const auto pull_act_l2 = (src_domain_idx == rail_my_domain)
                ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
                : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
            const auto pull_sf_l2 = (src_domain_idx == rail_my_domain && Spec::kIsSfSectorAligned)
                ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
            copy_gm_to_ub(ub_pull_token[stage_idx].ptr(), remote_token,
                          1, kActRowBytes, kActRowBytes, pull_act_l2);
            copy_gm_to_ub(ub_pull_sf[stage_idx].ptr(), remote_sf, 1, config.num_input_sf_pairs,
                          config.num_input_sf_pairs * sizeof(int16_t), pull_sf_l2);
            notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);

            // Stage routed inputs
            wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
            copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(l1_acts) + ring_m_idx * kActRowBytes,
                          ub_pull_token[stage_idx].ptr(), 1, kActRowBytes,
                          kActRowBytes, kWriteThroughShare);
            copy_ub_to_gm(l1_acts_sf + ring_m_idx * config.num_input_sf_pairs,
                          ub_pull_sf[stage_idx].ptr(), 1, config.num_input_sf_pairs,
                          config.num_input_sf_pairs * sizeof(int16_t), kWriteThroughShare);
            notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);

            if constexpr (kOverlapReduce)
                asc_store_dev(workspace.route_m_blocks.get_ptr(remote_base, token_topk_idx), pull.pool_block_idx);
            // Source metadata: rank [31:24], combine M [23:0]
            asc_store_dev(src_metadata + pool_m_idx,
                static_cast<uint32_t>(workspace.get_combine_m_idx(src_topk_idx, src_token_idx)) | (src_rank_idx << 24));
        }

        if (pull.m_idx_in_block >= pull.valid_m) {
            // BLOCK_M marks pending stores; publish on the next step
            pull.m_idx_in_block = BLOCK_M;
            if (pull.logical_worker < pull.valid_m)
                notify<PIPE_MTE3, PIPE_S>(kPullDone);
        }
    };

    struct EpilogueState {
        sched::LinearTaskState schedule;
        sched::ExpertCursor<workspace> expert;
        uint32_t task_idx;
        uint32_t valid_m;
        sched::BlockPhase phase = sched::BlockPhase::kNone;
        uint32_t m_idx_in_block = 0;
        uint8_t num_completed_gemms = 0;  // Advanced by epilogue, paired with num_issued_gemms
    };
    EpilogueState epi{};

    // Process Linear1 rows or wait for Linear2 stores; return true on progress
    const auto advance_epilogue = [&]() __aicore__ -> bool {
        if (epi.phase == sched::BlockPhase::kNone)
            return false;

        // Issued tasks still need their FIX completion event
        if (epi.m_idx_in_block == 0 and asc_load_dev(num_issued_gemms_ptr) == epi.num_completed_gemms)
            return false;

        const bool is_shared = epi.phase == sched::BlockPhase::kSharedLinear1 or epi.phase == sched::BlockPhase::kSharedLinear2;
        const bool is_linear1 = epi.phase == sched::BlockPhase::kLinear1 or epi.phase == sched::BlockPhase::kSharedLinear1;
        const uint32_t num_n_blocks = is_linear1 ? (is_shared ? kNumSharedLinear1NBlocks : kNumLinear1NBlocks) : kNumLinear2NBlocks;
        const uint32_t pool_block_idx = epi.task_idx / num_n_blocks;

        if (not is_linear1) {
            // Wait for Linear2 stores and return FIX credit
            wait_intra_block<PIPE_S, 1>(kEpilogueFull);
            notify_intra_block<PIPE_S, 1>(kEpilogueEmpty);
        } else {
            // Reuse Linear2 inputs after all output N-blocks finish
            if (not is_shared and epi.m_idx_in_block == 0 and pool_block_idx >= kNumRingBlocks and
                    not comm::is_block_ready<workspace>(buffer, layout::kLinear2Ready,
                                                        num_shared_m_blocks + pool_block_idx - kNumRingBlocks,
                                                        kNumLinear2NBlocks))
                return false;

            if (epi.m_idx_in_block == 0)
                epi.valid_m = is_shared ? min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M) :
                    epi.expert.advance_to(buffer, pool_block_idx);
            const uint32_t stage_idx = epi.m_idx_in_block / STORE_BLOCK_M;
            const uint32_t m_idx_in_stage = epi.m_idx_in_block % STORE_BLOCK_M;
            const uint32_t stage_m_begin = stage_idx * STORE_BLOCK_M;
            const uint32_t stage_valid_m = min(STORE_BLOCK_M, epi.valid_m - stage_m_begin);
            // Yield after at most 32 rows
            const uint32_t step_m = min(32u, epi.valid_m - epi.m_idx_in_block);

            // Wait for FIX (deferred 2-level combine weights in wire64_fast -> 0 dead route_weights DMA!)
            if (m_idx_in_stage == 0)
                wait_intra_block<PIPE_V, 1>(kEpilogueFull, stage_idx);

            // Quantize one row group (supports homogeneous W4A4/W4A8 AND mixed W8A8-Shared + W4A4-Routed!)
            (void)ub_route_weights;
            const bool epi_is_fp4 = Spec::kIsActFP4 and (not (is_shared and rdesc.shared_is_fp8));
            const uint32_t tile_act_bytes = epi_is_fp4 ? ((BLOCK_N / 2) / 2u) : (BLOCK_N / 2);
            const auto input = ub_accum[stage_idx].ptr() + m_idx_in_stage * BLOCK_N;
            const auto output_sf = ub_output_sf[stage_idx].ptr() + m_idx_in_stage;
            if constexpr (Spec::kIsActFP4) {
                if (epi_is_fp4) {
                    const auto output_fp4 = reinterpret_cast<__ubuf__ float4_e2m1x2_t*>(ub_accum[stage_idx].ptr()) +
                                            m_idx_in_stage * ((BLOCK_N / 2) / 2u);
                    vf_swiglu_quant_mxfp4<false, STORE_BLOCK_M>(input, output_fp4, output_sf, nullptr, step_m, activation_clamp);
                } else {
                    const auto output_fp8 = reinterpret_cast<__ubuf__ float8_e4m3_t*>(ub_accum[stage_idx].ptr()) +
                                            m_idx_in_stage * (BLOCK_N / 2);
                    vf_swiglu_quant<false, STORE_BLOCK_M>(input, output_fp8, output_sf, nullptr, step_m, activation_clamp);
                }
            } else {
                const auto output_fp8 = reinterpret_cast<__ubuf__ float8_e4m3_t*>(ub_accum[stage_idx].ptr()) +
                                        m_idx_in_stage * (BLOCK_N / 2);
                vf_swiglu_quant<false, STORE_BLOCK_M>(input, output_fp8, output_sf, nullptr, step_m, activation_clamp);
            }
            epi.m_idx_in_block += step_m;

            // Finish GM stores before FIX reuses this UB stage
            if (m_idx_in_stage + step_m == stage_valid_m) {
                notify<PIPE_V, PIPE_MTE3>(kQuantFull);
                wait<PIPE_V, PIPE_MTE3>(kQuantFull);

                const uint32_t n_block_idx = epi.task_idx % num_n_blocks;
                const uint64_t output_m_idx = static_cast<uint64_t>(
                    is_shared ? pool_block_idx : layout::get_ring_block_idx<workspace>(pool_block_idx)) * BLOCK_M;
                const uint32_t num_cols = num_n_blocks * (BLOCK_N / 2);
                const uint32_t num_cols_bytes = epi_is_fp4 ? (num_cols / 2u) : num_cols;
                const uint32_t num_sf_pairs = num_cols / MX_SF_DIVISOR;

                __gm__ uint8_t* dst = nullptr;
                __gm__ int16_t* dst_sf = nullptr;
                if (is_shared and Spec::kIsActFP4 and (not epi_is_fp4)) {
                    dst = rail_shared_fp8_l2_act_base<Spec, workspace>(buffer) +
                          (output_m_idx + stage_m_begin) * num_cols_bytes + n_block_idx * tile_act_bytes;
                    dst_sf = rail_shared_fp8_l2_sf_base<Spec, workspace>(buffer) +
                             output_m_idx * num_sf_pairs + n_block_idx * kNumOutputSFPairs * BLOCK_M + stage_m_begin;
                } else {
                    const auto dst_layout = is_shared ? workspace.shared_l2_acts : workspace.routed.l2_acts;
                    dst = dst_layout.data.template get_ptr<uint8_t>(buffer,
                        (output_m_idx + stage_m_begin) * num_cols_bytes + n_block_idx * tile_act_bytes);
                    dst_sf = dst_layout.sf.get_ptr(buffer,
                        output_m_idx * num_sf_pairs + n_block_idx * kNumOutputSFPairs * BLOCK_M + stage_m_begin);
                }

                if (epi_is_fp4) {
                    copy_ub_to_gm(dst, ub_ptr<uint8_t>(STORE_BLOCK_M, (BLOCK_N / 2) / 2u, ub_accum[stage_idx].addr),
                                  stage_valid_m, (BLOCK_N / 2) / 2u, num_cols_bytes, kWriteThroughShare);
                } else {
                    copy_ub_to_gm(dst, ub_ptr<uint8_t>(STORE_BLOCK_M, BLOCK_N / 2, ub_accum[stage_idx].addr),
                                  stage_valid_m, BLOCK_N / 2, num_cols_bytes, kWriteThroughShare);
                }
                copy_ub_to_gm(dst_sf, ub_output_sf[stage_idx],
                              kNumOutputSFPairs, stage_valid_m, BLOCK_M * sizeof(int16_t), kWriteThroughShare);
                notify_intra_block<PIPE_MTE3, 1>(kEpilogueEmpty, stage_idx);
            }
            if (epi.m_idx_in_block != epi.valid_m)
                return true;
            epi.m_idx_in_block = 0;
        }

        ++ epi.num_completed_gemms;

        // Shared early reduce counts each active core once in slot 0
        if (is_linear1)
            publish_block_progress(layout::kLinear1Ready, (is_shared ? 0 : num_shared_m_blocks) + pool_block_idx, 1);
        else if (not is_shared or (kOverlapReduce and epi.task_idx + kNumAICores >= num_shared_m_blocks * kNumLinear2NBlocks)) {
            const uint32_t l2_delta = (not is_shared and (epi.task_idx % num_n_blocks) < (kNumLinear2NBlocks / 2)) ? 0x0101u : 1u;
            publish_block_progress(layout::kLinear2Ready, is_shared ? 0 : num_shared_m_blocks + pool_block_idx, 1, l2_delta);
        }
        epi.phase = sched::BlockPhase::kNone;
        return true;
    };

    const auto routed_output = workspace.routed.output.get_ptr(buffer);
    struct CombinePushState {
        sched::ExpertCursor<workspace> expert;
        uint32_t pool_block_idx = 0;
        uint32_t m_idx_in_block;
        uint32_t valid_m;
        uint32_t num_completed_m_blocks = 0;
        uint32_t owner_base = 0;
        uint32_t logical_worker = 0;
    };
    CombinePushState push_p0{.m_idx_in_block = core_idx, .logical_worker = core_idx};
    CombinePushState push{.m_idx_in_block = core_idx, .logical_worker = core_idx};
    uint32_t push_stage_cursor = 0;
    bool p0_local_registered = false;
    bool p0_announced = false;
    const bool use_unified_56aiv_ret = ((not Spec::kIsDirectL1B) or (rdesc.rows <= 24u)) and (rdesc.mirror_lut == nullptr);

    // Stream Panel-0 BF16 rows (cols 0 .. kPanelCols-1) over intra-island UB_MEM with continuous prefix-row AIV1 rotation!
    const auto advance_combine_push_p0 = [&]() __aicore__ -> bool {
        if (push_p0.pool_block_idx == num_total_m_blocks or (push_p0.m_idx_in_block == push_p0.logical_worker and
                not rail_is_panel0_ready<workspace>(buffer, num_shared_m_blocks + push_p0.pool_block_idx, kNumLinear2NBlocks / 2)))
            return false;

        const uint32_t pool_block_idx = push_p0.pool_block_idx;
        if (push_p0.m_idx_in_block == push_p0.logical_worker)
            push_p0.valid_m = push_p0.expert.advance_to(buffer, pool_block_idx);
        const auto src_metadata_base = src_metadata + static_cast<uint64_t>(pool_block_idx) * BLOCK_M;
        const auto src_block = routed_output + layout::get_ring_m_idx<workspace>(pool_block_idx) * config.hidden;

        for (uint32_t step_idx = 0; step_idx < kNumPushStages and push_p0.m_idx_in_block < push_p0.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = push_p0.m_idx_in_block;
            const uint32_t stage_idx = (push_stage_cursor++) % kNumPushStages;
            const uint32_t combine_metadata = asc_load_dev(src_metadata_base + m_idx_in_block);
            const uint32_t combine_m_idx = combine_metadata & 0x00ffffffu;
            const auto src = src_block + m_idx_in_block * config.hidden;

            wait<PIPE_MTE3, PIPE_MTE2>(kPushEmpty, stage_idx);
            copy_gm_to_ub(ub_push_token[stage_idx].ptr(), src, 1, kPanelCols,
                          kPanelCols * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
            notify<PIPE_MTE2, PIPE_MTE3>(kPushFull, stage_idx);

            const uint32_t dst_rank_idx = combine_metadata >> 24;
            const auto dst = sym_buffer.map(workspace.combine_input.get_ptr(buffer, static_cast<uint64_t>(combine_m_idx) * config.hidden), dst_rank_idx);

            wait<PIPE_MTE2, PIPE_MTE3>(kPushFull, stage_idx);
            copy_ub_to_gm(dst, ub_push_token[stage_idx].ptr(), 1, kPanelCols,
                          kPanelCols * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            notify<PIPE_MTE3, PIPE_MTE2>(kPushEmpty, stage_idx);
            push_p0.m_idx_in_block += kNumAICores;
        }

        if (push_p0.m_idx_in_block >= push_p0.valid_m) {
            push_p0.owner_base = (push_p0.owner_base + push_p0.valid_m) % kNumAICores;
            push_p0.logical_worker = (core_idx + kNumAICores - push_p0.owner_base) % kNumAICores;
            push_p0.m_idx_in_block = push_p0.logical_worker;
            ++ push_p0.pool_block_idx;
            push_p0.num_completed_m_blocks = push_p0.pool_block_idx;
        }
        return true;
    };

    // Stream Panel-1 BF16 rows (cols kPanelCols .. hidden-1) over intra-island UB_MEM with continuous prefix-row rotation!
    const auto advance_combine_push = [&]() __aicore__ -> bool {
        constexpr uint32_t kNumMBlocksPerWait = 32 * kNumAICores / BLOCK_M;
        if (push.pool_block_idx == num_total_m_blocks or push.pool_block_idx >= push_p0.pool_block_idx or
                (push.m_idx_in_block == push.logical_worker and
                 not comm::is_block_ready<workspace>(buffer, layout::kLinear2Ready,
                                                     num_shared_m_blocks + push.pool_block_idx,
                                                     kNumLinear2NBlocks)))
            return false;

        const uint32_t pool_block_idx = push.pool_block_idx;
        if (push.m_idx_in_block == push.logical_worker)
            push.valid_m = push.expert.advance_to(buffer, pool_block_idx);
        const auto src_metadata_base = src_metadata + static_cast<uint64_t>(pool_block_idx) * BLOCK_M;
        const auto src_block = routed_output + layout::get_ring_m_idx<workspace>(pool_block_idx) * config.hidden;

        for (uint32_t step_idx = 0; step_idx < kNumPushStages and push.m_idx_in_block < push.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = push.m_idx_in_block;
            const uint32_t stage_idx = (push_stage_cursor++) % kNumPushStages;
            const uint32_t combine_metadata = asc_load_dev(src_metadata_base + m_idx_in_block);
            const uint32_t combine_m_idx = combine_metadata & 0x00ffffffu;
            const auto src = src_block + m_idx_in_block * config.hidden + kPanelCols;

            wait<PIPE_MTE3, PIPE_MTE2>(kPushEmpty, stage_idx);
            copy_gm_to_ub(ub_push_token[stage_idx].ptr(), src, 1, kPanelCols,
                          kPanelCols * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
            notify<PIPE_MTE2, PIPE_MTE3>(kPushFull, stage_idx);

            const uint32_t dst_rank_idx = combine_metadata >> 24;
            const auto dst = sym_buffer.map(workspace.combine_input.get_ptr(buffer, static_cast<uint64_t>(combine_m_idx) * config.hidden + kPanelCols), dst_rank_idx);

            wait<PIPE_MTE2, PIPE_MTE3>(kPushFull, stage_idx);
            copy_ub_to_gm(dst, ub_push_token[stage_idx].ptr(), 1, kPanelCols,
                          kPanelCols * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            notify<PIPE_MTE3, PIPE_MTE2>(kPushEmpty, stage_idx);
            push.m_idx_in_block += kNumAICores;
        }

        if (push.m_idx_in_block >= push.valid_m) {
            push.owner_base = (push.owner_base + push.valid_m) % kNumAICores;
            push.logical_worker = (core_idx + kNumAICores - push.owner_base) % kNumAICores;
            push.m_idx_in_block = push.logical_worker;
            ++ push.pool_block_idx;

            if ((kOverlapReduce or num_total_m_blocks > kNumRingBlocks) and
                    (push.pool_block_idx % kNumMBlocksPerWait == 0 or
                     (kOverlapReduce ? push.expert.pool_block_end == num_total_m_blocks : push.pool_block_idx == num_total_m_blocks))) {
                publish_block_progress(layout::kCombineSent,
                                       num_shared_m_blocks + push.num_completed_m_blocks, push.pool_block_idx - push.num_completed_m_blocks);
                push.num_completed_m_blocks = push.pool_block_idx;
            }
        }
        return true;
    };

    // Publish the exact completed-block prefix shared by all source ranks
    struct CombinePrefixState {
        uint32_t num_published_m_blocks = 0;
        bool finished;
    };
    CombinePrefixState ready_prefix{.finished = not kOverlapReduce or core_idx >= config.num_ranks};

    const auto publish_combine_prefix = [&]() __aicore__ {
        const uint32_t pool_block_end = push.num_completed_m_blocks;
        if (ready_prefix.finished or (num_total_m_blocks != 0 and pool_block_end <= ready_prefix.num_published_m_blocks))
            return;
        if (pool_block_end != 0 and not comm::is_block_ready<workspace>(
                buffer, layout::kCombineSent, num_shared_m_blocks + pool_block_end - 1, kNumAICores))
            return;

        ready_prefix.num_published_m_blocks = pool_block_end;
        ready_prefix.finished = pool_block_end == num_total_m_blocks;
        const uint64_t prefix = ready_prefix.finished ? ~uint64_t{0} : pool_block_end;
        for (uint32_t src_rank_idx = core_idx; src_rank_idx < config.num_ranks; src_rank_idx += kNumAICores) {
            asc_sync_data_barrier(DSB_DDR);
            asc_store_dev(sym_buffer.map(workspace.metadata.combine_ready_prefix.get_ptr(buffer, rank_idx), src_rank_idx), prefix);
        }
    };

    bool prefer_push = false;
    comm::wait_until([&]() __aicore__ {
        // Service the reduce window; check token readiness inside
        const bool reduce_window_open = kOverlapReduce and metadata_ready and push.pool_block_idx + num_reduce_window_m_blocks >= num_total_m_blocks and
            asc_load_dev(num_issued_gemms_ptr) == epi.num_completed_gemms;

        if (reduce_window_open) {
            publish_combine_prefix();
            if (num_total_m_blocks > kNumRingBlocks)
                advance_combine_reduce<workspace, kOverlapReduce>(buffer, output, num_tokens, reduce, ub_reduce_inputs, 2);
        }

        // Fetch the next epilogue task
        if (epi.phase == sched::BlockPhase::kNone)
            epi.task_idx = sched::take_linear_task<workspace>(
                num_tokens, num_total_m_blocks, epi.schedule, core_idx, epi.phase, metadata_ready, rdesc.rows);

        // Poll metadata arrival
        if (not metadata_ready and epi.phase != sched::BlockPhase::kSharedLinear1 and
            asc_load_dev(workspace.progress.metadata_ready.get_ptr(buffer, core_idx)) != 0) {
            asc_sync_data_barrier(DSB_DDR);
            num_total_m_blocks = asc_load_dev(num_m_blocks_certificate) & layout::kCountValueMask;
            metadata_ready = true;
        }

        const bool pull_finished = metadata_ready and (Spec::kIsDirectL1B or pull.pool_block_idx == num_total_m_blocks);
        // Advance epilogue AND never starve `advance_combine_push_p0` once `pull_finished` is true!
        const bool epi_progressed = advance_epilogue();
        if (metadata_ready) {
            if (pull_finished) {
                (void)(advance_combine_push_p0() or advance_combine_push());
            } else if (prefer_push and (advance_combine_push_p0() or advance_combine_push())) {
                prefer_push = false;
            } else {
                if constexpr (not Spec::kIsDirectL1B)
                    advance_dispatch_pull();
                prefer_push = true;
            }
        } else if (not epi_progressed) {
            // Back off ~96 cycles when waiting for AIV0 `metadata_ready` so 28 AIV1s do not flood L2 during `t5_6_simt`!
            const uint64_t t_pause = static_cast<uint64_t>(asc_get_system_cycle());
            while (static_cast<uint64_t>(asc_get_system_cycle()) - t_pause < 96ull) {}
        }

        // Publish intra-island Panel-0 UB_MEM readiness immediately upon `push_p0` completion!
        if (metadata_ready and not p0_announced and push_p0.pool_block_idx == num_total_m_blocks) {
            if (use_unified_56aiv_ret) {
                p0_announced = true;
            } else {
                auto ctl = rail_ctl<workspace>(buffer);
                if (not p0_local_registered) {
                    asc_sync_pipe(PIPE_ALL);
                    asc_sync_data_barrier(DSB_DDR);
                    asc_atomic_add(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p0_push_done.value), 1u);
                    p0_local_registered = true;
                }
                if (asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p0_push_done.value)) >= kNumAICores) {
                    if (core_idx < config.num_ranks && core_idx != rank_idx) {
                        auto peer_ub = sym_buffer.map(buffer, core_idx);
                        rail_flush_one_peer<workspace>(peer_ub);
                        rail_store_remote_cl_uncached(&rail_ctl<workspace>(peer_ub)->ub_panel_done[0][rank_idx], rail_epoch);
                    }
                    p0_announced = true;
                }
            }
        }

        if (p0_announced and pull_finished and epi.phase == sched::BlockPhase::kNone and push.pool_block_idx == num_total_m_blocks and ready_prefix.finished)
            return true;
        return false;
    }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
    if constexpr (kHasSharedExperts)
        asc_sync_data_barrier(DSB_DDR);
}

template <uint32_t kNumRanks, uint32_t kNumExperts, uint32_t kNumSharedExperts,
          uint32_t kNumMaxTokensPerRank, uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediateHidden,
          uint32_t kNumDomains = 4,
          MoEQuantMode kQuantMode = MoEQuantMode::kW4A8MXFP,
          RailReturnMode kReturnMode = RailReturnMode::kInt8Group64,
          uint32_t kLogicalGateExperts = 0>
__global__ __mix__(1, 2) void mega_moe_impl(__gm__ bfloat16_t* output, __gm__ int32_t* cumulative_local_expert_recv_stats,
                                            __gm__ const uint8_t* l1_weights, __gm__ const int16_t* l1_weights_sf,
                                            __gm__ const uint8_t* l2_weights, __gm__ const int16_t* l2_weights_sf,
                                            __gm__ const uint8_t* shared_l1_weights, __gm__ const int16_t* shared_l1_weights_sf,
                                            __gm__ const uint8_t* shared_l2_weights, __gm__ const int16_t* shared_l2_weights_sf,
                                            uint32_t num_tokens, float activation_clamp,
                                            layout::SymBuffer<> sym_buffer,
                                            RailCallArgs call_args = RailCallArgs{}) {
    constexpr bool kPackActFP4 = (kQuantMode == MoEQuantMode::kW4A4MXFP4);
    constexpr auto& workspace = layout::kWorkspace<kNumRanks, kNumExperts, kNumSharedExperts,
                                                   kNumMaxTokensPerRank, kNumTopk, kHidden, kIntermediateHidden,
                                                   kPackActFP4>;
    using Spec = RailSpec<workspace, kNumDomains, kQuantMode, kReturnMode, kLogicalGateExperts>;
    constexpr auto& config = workspace.config;

    // 2-level pipelined return replaces combine_reduce directly (never uses kOverlapReduce)
    constexpr bool kOverlapReduce = false;

    constexpr uint32_t kNumExpertsPerRank = config.num_experts / config.num_ranks;

    // Block readiness reads the low byte of each completion counter
    static_assert(config.hidden / BLOCK_N <= UINT8_MAX and
                  config.intermediate_hidden / (BLOCK_N / 2) <= UINT8_MAX and
                  config.shared_intermediate_hidden / (BLOCK_N / 2) <= UINT8_MAX);

    asc_init();
    const uint32_t core_idx = static_cast<uint32_t>(block_idx);

    const auto buffer = sym_buffer.get_base_ptr<__gm__ uint8_t*>();
    const uint32_t rank_idx = sym_buffer.rank_idx;
    const auto topk_idx = workspace.input.topk_idx.get_ptr(buffer);
    const auto num_m_blocks_certificate = workspace.metadata.num_m_blocks_certificate.get_ptr(buffer);

    const layout::Weights weights{{l1_weights, l1_weights_sf}, {l2_weights, l2_weights_sf},
                                  {shared_l1_weights, shared_l1_weights_sf}, {shared_l2_weights, shared_l2_weights_sf}};

    // Load host-bound descriptor & monotonic launch epoch ONCE into L2-cached registers!
    const RailDesc rail_desc = rail_load_desc<Spec, workspace>(buffer, call_args);
    const uint64_t aic_rail_epoch = asc_load_dev(&rail_ctl<workspace>(buffer)->persistent_epoch.value) + 1ull;
    const bool local_skip = rail_is_local_idle_skip(rail_desc);
    num_tokens = local_skip ? 0u : rail_desc.rows;

    // AIC: Optional t=0 `mega_gate` BF16->FP32 GEMM (bypassed alongside 37.75 MB SharedExpert on idle DP cards!),
    // followed immediately by Shared & Routed MX GEMMs!
    if ASCEND_IS_AIC {
        if (not local_skip)
            aic_mega_gate_gemm<Spec, workspace>(buffer, rail_desc, core_idx, aic_rail_epoch);
        aic_gemm_pipeline<workspace, Spec>(buffer, num_tokens, rank_idx, weights, core_idx, rail_desc, aic_rail_epoch);
        asc_sync_block_wait(PIPE_S, kCombineDoneID);
        return;
    }

    // Partition tokens across AIVs
    const uint32_t subblock_idx = static_cast<uint32_t>(asc_get_sub_block_id());
    const uint32_t aiv_idx = 2 * core_idx + subblock_idx;

    // Overlap mode revisits round-robin tokens; the final-only path uses contiguous ranges
    const uint32_t first_token_idx = kOverlapReduce ? aiv_idx : min(aiv_idx * ceil_div(num_tokens, kNumAIVs), num_tokens);
    const uint32_t num_reduce_tokens = kOverlapReduce ?
        (num_tokens > aiv_idx ? ceil_div(num_tokens - aiv_idx, kNumAIVs) : 0) :
        min(ceil_div(num_tokens, kNumAIVs), num_tokens - first_token_idx);
    CombineReduceState<workspace> reduce{.token_idx = first_token_idx, .num_remaining_tokens = num_reduce_tokens};

    // Clear counts before metadata publication
    for (uint32_t expert_idx = aiv_idx; expert_idx < kNumExpertsPerRank; expert_idx += kNumAIVs)
        asc_store_dev(workspace.metadata.expert_recv_count_sum.get_ptr(buffer, expert_idx), uint32_t{0});
    if (aiv_idx == 0)
        asc_store_dev(num_m_blocks_certificate, uint32_t{0});
    if (aiv_idx < kNumExpertsPerRank)
        asc_sync_data_barrier(DSB_DDR);
    const uint64_t rail_epoch = rail_begin_epoch<Spec, workspace>(buffer, sym_buffer, rail_desc, aiv_idx);
    const uint32_t rail_rows = rail_classify_and_push_meta<Spec, workspace>(buffer, sym_buffer, rail_desc, aiv_idx, rail_epoch, local_skip);
    const uint32_t merge_rows = local_skip ? 0u : rail_rows;
    // Round-21B 3-Regime Silicon-Optimal Return:
    //   - `B <= 24` (`C = 1..64` & `B = 1..24`): single-handshake 56-AIV unified return (0 cross-subblock NOTALLOC_CLEAN contention!)
    //   - `B > 24`  (`B = 32..64`): 28-AIV0 Panel-0 overlap during long FC2 + 56-AIV cooperative Panel-1 return!
    const bool use_unified_56aiv_ret = ((not Spec::kIsDirectL1B) or (rail_rows <= 24u)) and (rail_desc.mirror_lut == nullptr);
    const bool use_hybrid_56aiv_p1_ret = Spec::kIsDirectL1B and (rail_rows > 24u) and (rail_desc.mirror_lut == nullptr);

    // AIV0: metadata and routed weights
    if (subblock_idx == 0) {
        rail_aiv0_wait_meta_and_ub_barrier<Spec, workspace>(buffer, sym_buffer, rail_desc, core_idx, rail_epoch);
        rail_aiv0_run_dispatch_metadata<Spec, workspace, kOverlapReduce>(
            buffer, topk_idx, rank_idx, core_idx, rail_desc.my_domain, sym_buffer);

        const uint32_t num_total_m_blocks = comm::wait_dispatch_metadata<workspace>(buffer, rank_idx, core_idx, cumulative_local_expert_recv_stats);

        // Notify AIV1 via GM and AIC via event
        asc_store_dev(workspace.progress.metadata_ready.get_ptr(buffer, core_idx), uint8_t{1});
        notify_intra_block<PIPE_S, 0>(kMetadataFull);

        if (core_idx == 0) {
            rail_record_cycle_probe<workspace, 6>(buffer);
            rail_record_cycle_probe<workspace, 7>(buffer);
        }

        if constexpr (not Spec::kIsDirectL1B) {
            aiv0_weight_pipeline<workspace, kOverlapReduce>(buffer, output, num_tokens, reduce, num_total_m_blocks, weights, core_idx);
        } else {
            aiv0_w4a4_dispatch_pull<workspace, kOverlapReduce, Spec>(buffer, num_tokens, num_total_m_blocks, core_idx, sym_buffer, rail_desc);
        }
        if (not use_unified_56aiv_ret)
            rail_aiv0_panel0_return_and_merge<Spec, workspace>(buffer, rail_desc, core_idx, merge_rows, rail_epoch);
    } else {
        // AIV1: epilogue, intra-island UB push, and decoupled/hybrid Panel-1 return & merge!
        aiv1_epilogue_comm<workspace, kOverlapReduce, Spec>(buffer, output, num_tokens, rank_idx, reduce, activation_clamp, core_idx, sym_buffer, rail_desc, rail_epoch);
        if (core_idx == 0)
            rail_record_cycle_probe<workspace, 10>(buffer);
        if (not use_unified_56aiv_ret and not use_hybrid_56aiv_p1_ret)
            rail_aiv1_panel1_return_and_merge<Spec, workspace>(buffer, sym_buffer, rail_desc, core_idx, merge_rows, rail_epoch);
    }
    if (use_hybrid_56aiv_p1_ret)
        rail_coop_56aiv_panel1_return_and_merge<Spec, workspace>(buffer, sym_buffer, rail_desc, aiv_idx, merge_rows, rail_epoch);
    else if (use_unified_56aiv_ret)
        rail_unified_56aiv_return_and_merge<Spec, workspace>(buffer, sym_buffer, rail_desc, aiv_idx, merge_rows, rail_epoch);

    static_assert(!kOverlapReduce && config.num_ranks == 4 && config.num_shared_experts <= 1,
                  "Generic 2-level non-UB_MEM MegaMoE requires 4-rank UB island + <=3 same-lane IPC peers");
    rail_tp2_exit_norm_allgather<Spec, workspace>(buffer, sym_buffer, rail_desc, aiv_idx, rail_epoch, local_skip);
    const uint32_t num_shared_m_blocks_fin = (config.num_shared_experts > 0) ? ceil_div(num_tokens, BLOCK_M) : 0u;
    const uint32_t active_routed_m_blocks_fin = asc_load_dev(num_m_blocks_certificate) & layout::kCountValueMask;
    const uint32_t active_progress_blocks = num_shared_m_blocks_fin + active_routed_m_blocks_fin;
    const bool early_credit_sent = (Spec::kNumDomains > 1) and (use_hybrid_56aiv_p1_ret or use_unified_56aiv_ret);
    rail_finalize_epoch<Spec, workspace>(buffer, sym_buffer, rail_desc, aiv_idx, rail_epoch, active_progress_blocks, early_credit_sent);

    // Notify AIC after final output stores
    asc_sync_block_arrive(PIPE_MTE3, kCombineDoneID);
}

} // namespace deep_gemm::mega_moe
