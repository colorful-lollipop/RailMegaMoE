#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

namespace deep_gemm::mega_moe::sched {

// kNone means no current task
enum class BlockPhase : uint32_t {kNone, kLinear1, kLinear2, kSharedLinear1, kSharedLinear2};

struct LinearTaskState {
    uint32_t shared_l1_task_base = 0;
    uint32_t l1_task_base = 0;
    uint32_t l2_task_base = 0;
    uint32_t shared_l2_task_base = 0;
};

// Map logical M-blocks to nonempty local experts
template <const auto& workspace>
struct ExpertCursor {
    uint32_t pool_block_end = 0;  // Exclusive M-block end
    uint32_t local_expert_idx = ~uint32_t{0};  // First increment wraps to expert 0
    uint32_t num_expert_tokens = 0;

    __aicore__ void next_expert(uint32_t num_tokens) {
        ++ local_expert_idx;
        num_expert_tokens = num_tokens;
        pool_block_end += ceil_div(num_tokens, layout::BLOCK_M);
    }

    // Balance FRAC_MN groups; expert M is compact, pool blocks keep the BLOCK_M stride
    // Return valid_m and write the expert-relative M start
    __aicore__ uint32_t get_m_block_range(uint32_t pool_block_idx, uint32_t& expert_m_begin) const {
        const uint32_t num_expert_m_blocks = ceil_div(num_expert_tokens, layout::BLOCK_M);
        const uint32_t expert_m_block_idx = pool_block_idx + num_expert_m_blocks - pool_block_end;
        const uint32_t num_m_groups = ceil_div(num_expert_tokens, FRAC_MN);
        const uint32_t num_groups_per_block = num_m_groups / num_expert_m_blocks;
        const uint32_t num_larger_m_blocks = num_m_groups % num_expert_m_blocks;

        expert_m_begin = (expert_m_block_idx * num_groups_per_block + min(expert_m_block_idx, num_larger_m_blocks)) * FRAC_MN;
        const uint32_t aligned_valid_m = (num_groups_per_block + (expert_m_block_idx < num_larger_m_blocks)) * FRAC_MN;
        return min(aligned_valid_m, num_expert_tokens - expert_m_begin);
    }

    // Advance (or rewind across Panel-0 -> Panel-1 boundary!) the expert cursor and return valid rows
    __aicore__ uint32_t advance_to(__gm__ uint8_t* buffer, uint32_t pool_block_idx) {
        const uint32_t cur_m_blocks = num_expert_tokens ? ceil_div(num_expert_tokens, layout::BLOCK_M) : 0u;
        if (pool_block_idx + cur_m_blocks < pool_block_end) {
            pool_block_end = 0;
            local_expert_idx = ~uint32_t{0};
            num_expert_tokens = 0;
        }
        while (pool_block_idx >= pool_block_end)
            next_expert(asc_load_dev(workspace.metadata.expert_recv_count_sum.get_ptr(buffer, local_expert_idx + 1)) &
                        layout::kCountValueMask);

        uint32_t expert_m_begin;
        return get_m_block_range(pool_block_idx, expert_m_begin);
    }
};

// Replay the same routed task order on AIC and AIVs
// With kNone, metadata_ready distinguishes a pending schedule from an exhausted one
template <const auto& workspace>
__aicore__ inline uint32_t take_linear_task(uint32_t num_shared_tokens, uint32_t num_total_m_blocks,
                                            LinearTaskState& state, uint32_t core_idx,
                                            BlockPhase& block_phase, bool metadata_ready = true,
                                            uint32_t active_rows = 0u) {
    constexpr auto& config = workspace.config;
    constexpr uint32_t kNumLinear1NBlocks = config.intermediate_hidden / (layout::BLOCK_N / 2);
    constexpr uint32_t kNumLinear2NBlocks = config.hidden / layout::BLOCK_N;
    constexpr uint32_t kNumSharedLinear1NBlocks = config.shared_intermediate_hidden / (layout::BLOCK_N / 2);
    constexpr bool kHasSharedExperts = config.num_shared_experts > 0;

    // Schedule shared Linear1 before shared Linear2
    if constexpr (kHasSharedExperts) {
        const uint32_t num_shared_m_blocks = ceil_div(num_shared_tokens, layout::BLOCK_M);
        #pragma unroll
        for (uint32_t layer_idx = 0; layer_idx < 2; ++ layer_idx) {
            auto& task_base = layer_idx == 0 ? state.shared_l1_task_base : state.shared_l2_task_base;
            const uint32_t num_tasks = num_shared_m_blocks * (layer_idx == 0 ? kNumSharedLinear1NBlocks : kNumLinear2NBlocks);
            if (task_base >= num_tasks)
                continue;

            // Rotate Shared FC1 (`27 - core_idx`) away from low-ID MegaGate cores; keep Shared FC2 on `core_idx`
            const uint32_t shared_worker = (layer_idx == 0) ? ((kNumAICores - 1u) - core_idx) : core_idx;
            while (task_base < num_tasks) {
                const uint32_t task_idx = task_base + shared_worker;
                task_base += kNumAICores;
                if (task_idx < num_tasks) {
                    block_phase = layer_idx == 0 ? BlockPhase::kSharedLinear1 : BlockPhase::kSharedLinear2;
                    return task_idx;
                }
            }
        }
    }

    // Routed tasks require metadata
    if (not metadata_ready) {
        block_phase = BlockPhase::kNone;
        return ~uint32_t{0};
    }

// Deadlock-free 2-Panel (2 x 2,560 col) Linear1/Linear2 task scheduler for 28 AICs.
// 1) Schedules Shared Expert tasks at t = 0 even before routed metadata_ready arrives.
// 2) For routed M-blocks: if num_total_m_blocks > kNumRingBlocks (28), drains the early
//    prefix (0 .. split_block - 1) across all 20 Linear2 N-blocks so ring slots recycle
//    cleanly without deadlock; on the active tail window (split_block .. num_total_m_blocks - 1,
//    at most 24 <= kNumRingBlocks blocks), schedules ALL Panel-0 Linear2 tasks (cols 0..2559,
//    N-blocks 0..9) BEFORE Panel-1 Linear2 tasks (cols 2560..5119, N-blocks 10..19).
//    This releases 100% of Panel-0 outputs ~50 us before FC2 completes, overlapping
//    cross-PCIe INT8 group64 return of Panel 0 with Cube computation of Panel 1.

    constexpr uint32_t kNumRingBlocks = workspace.get_num_ring_blocks();
    static_assert(kNumLinear2NBlocks % 2 == 0, "2-panel schedule requires even Linear2 N-blocks");
    constexpr uint32_t kHalfL2NBlocks = kNumLinear2NBlocks / 2;

    const bool use_2panel_tail = workspace.config.pack_act_fp4 or (active_rows < 48u);
    const uint32_t split_block = (not use_2panel_tail)
        ? num_total_m_blocks
        : (num_total_m_blocks > kNumRingBlocks
            ? (num_total_m_blocks - kNumRingBlocks + 4u)
            : 0u);
    const uint32_t tail_blocks = num_total_m_blocks - split_block;

    const uint32_t total_l1_tasks = num_total_m_blocks * kNumLinear1NBlocks;
    const uint32_t prefix_l2_tasks = split_block * kNumLinear2NBlocks;
    const uint32_t panel0_tail_tasks = tail_blocks * kHalfL2NBlocks;
    const uint32_t total_l2_tasks = num_total_m_blocks * kNumLinear2NBlocks;

    while (state.l1_task_base < total_l1_tasks or state.l2_task_base < total_l2_tasks) {
        bool is_linear1 = state.l2_task_base >= total_l2_tasks;
        if (not is_linear1 and state.l1_task_base < total_l1_tasks) {
            // Compute the highest M-block touched by the next wave of Linear2 tasks
            const uint32_t next_l2_end = min(state.l2_task_base + kNumAICores, total_l2_tasks);
            uint32_t max_needed_m_block = 0;
            if (next_l2_end <= prefix_l2_tasks) {
                max_needed_m_block = ceil_div(next_l2_end, kNumLinear2NBlocks);
            } else {
                // Any task in the 2-panel tail window can touch up to num_total_m_blocks
                const uint32_t tail_ord = next_l2_end - prefix_l2_tasks;
                if (tail_ord <= panel0_tail_tasks) {
                    max_needed_m_block = split_block + ceil_div(tail_ord, kHalfL2NBlocks);
                } else {
                    max_needed_m_block = num_total_m_blocks;
                }
            }
            const uint32_t required_l1_end = max_needed_m_block * kNumLinear1NBlocks;
            is_linear1 = state.l1_task_base < min(required_l1_end + kNumAICores, total_l1_tasks);
        }

        auto& task_base = is_linear1 ? state.l1_task_base : state.l2_task_base;
        const uint32_t limit = is_linear1 ? total_l1_tasks : total_l2_tasks;
        const uint32_t raw_idx = task_base + core_idx;
        task_base += kNumAICores;

        if (raw_idx < limit) {
            if (is_linear1) {
                block_phase = BlockPhase::kLinear1;
                return raw_idx;
            }
            block_phase = BlockPhase::kLinear2;
            if (raw_idx < prefix_l2_tasks) {
                return raw_idx;
            }
            // Remap logical tail index into physical (pool_block_idx * kNumLinear2NBlocks + n_block_idx)
            // First half of tail tasks -> Panel 0 (n_block 0 .. kHalfL2NBlocks - 1)
            // Second half of tail tasks -> Panel 1 (n_block kHalfL2NBlocks .. 2*kHalfL2NBlocks - 1)
            const uint32_t tail_idx = raw_idx - prefix_l2_tasks;
            const uint32_t panel = tail_idx >= panel0_tail_tasks ? 1u : 0u;
            const uint32_t in_panel = panel ? (tail_idx - panel0_tail_tasks) : tail_idx;
            const uint32_t m_block = split_block + (in_panel / kHalfL2NBlocks);
            const uint32_t n_block = panel * kHalfL2NBlocks + (in_panel % kHalfL2NBlocks);
            return m_block * kNumLinear2NBlocks + n_block;
        }
    }

    block_phase = BlockPhase::kNone;
    return ~uint32_t{0};

}

} // namespace deep_gemm::mega_moe::sched
