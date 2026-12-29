#pragma once

// Unified Generic 2-Level Hierarchical Non-UB_MEM Single-Kernel MegaMoE + Sublayer Fusion Engine
// for Ascend 950PR (dav-3510).
//
// Round-4 / Sublayer-Fusion Architecture:
//   1. Inline 56-AIV Coalesced Activation + Metadata Push in `t2_t3` (with Zero-GM-Bounce Inline
//      Entry Quantization when `!need_entry_pass`):
//      - All 56 AIVs push sparse activations, scales, topk_idx, and topk_weights together in
//        Latin-square ring order (`dest = (my_domain + 1 + d_ord) % kNumDomains`, local LAST).
//      - Eliminates `t3_t4` single-core scalar bucket sort (`9-22 us` -> `0 us`), eliminates 12
//        per-bucket `MRd` flushes, and eliminates ALL 1,344 `NOTALLOC_CLEAN` global cache-mode
//        serializations in `t6_t8` (`rail_wait_bucket_for_pull` deleted -> `0` stalls!).
//   2. True Decoupled Dual-Subblock Return Pipeline (`AIV0` Panel 0 || `AIV1` Panel 1):
//      - `subblock_idx == 0` (28 AIV0s) owns Panel 0 (`cols 0 .. H/2-1`) end-to-end:
//        `wait ub_panel_done[0] -> pack & PCIe send P0 -> wait return_panel_ready[0] -> merge P0`
//        immediately into `output[:, 0:H/2]` WITHOUT waiting for Panel 1!
//      - `subblock_idx == 1` (28 AIV1s) owns Panel 1 (`cols H/2 .. H-1`) end-to-end:
//        `announce/wait ub_panel_done[1] -> pack & PCIe send P1 -> wait return_panel_ready[1] -> merge P1`,
//        eliminating global 56-AIV `comm::rank_barrier<1>` (`t10_t11`) and completely overlapping
//        Panel-0 merge (`t12_t13`) with Panel-1 compute/send!
//   3. Full Production MoE Sublayer Single-Kernel Fusion (`sublayer_desc` optional pointers):
//      - Fused Entry `[Add]RMSNorm + ResidualOut + NormBF16 + MXFP4/MXFP8 (+ mixed SharedMXFP8)`
//      - Fused In-Kernel `mega_gate` (`t=0` L1 `W_gate` prefetch + Cube BF16->FP32 Gate GEMM +
//        56-AIV exact `softmax` / `sigmoid` / `sqrtsoftplus` + bias +
//        Top-K + `renormalize` + `routed_scaling_factor`)
//      - Homogeneous (`W4A8` or `W4A4`) AND Mixed-Precision (`W8A8 MXFP8` Shared + `W4A4 MXFP4`
//        Routed) `t=0` SharedExpert fusion
//      - Fused 0-ULP Exit `Residual Add` inside `rail_merge_single_panel` & EP4 direct reduce!

#include <deep_gemm/utils/math.hpp>
#include <deep_gemm/wire64_fast.hpp>
#include <deep_gemm/mxfp4_quant_simd.hpp>
#include <deep_gemm/sublayer_fusion_simd.hpp>

#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>

namespace deep_gemm::mega_moe {

inline constexpr uint32_t kRailMaxDomains = 4;
inline constexpr uint32_t kRailNumBuckets = 4;
inline constexpr uint32_t kRailNumPanels = 2;
inline constexpr uint32_t kRailMaxRowsCapacity = 128; // Matches full 128-bit active_row_bitmap!
inline constexpr auto kRailWriteThroughShare = static_cast<asc_store_l2_cache_mode>(12);

template <const auto& ws,
          uint32_t kDomains = 4,
          MoEQuantMode kQuant = MoEQuantMode::kW4A8MXFP,
          RailReturnMode kRet = RailReturnMode::kInt8Group64,
          uint32_t kGateExperts = 0>
struct RailSpec {
    static_assert(kDomains == 1 || kDomains == 2 || kDomains == 4, "kNumDomains must be 1, 2, or 4");
    static_assert(ws.config.num_ranks == 4, "Intra-island UB_MEM size must be 4 ranks");
    static_assert(ws.config.num_topk >= 1 && ws.config.num_topk <= 16, "kNumTopk must be in [1..16]");
    static_assert(ws.config.hidden % (2 * layout::BLOCK_N) == 0, "2-panel schedule requires even N-blocks");

    static constexpr uint32_t kNumDomains = kDomains;
    static constexpr MoEQuantMode kQuantMode = kQuant;
    static constexpr RailReturnMode kReturnMode = kRet;
    static constexpr bool kIsActFP4 = (kQuant == MoEQuantMode::kW4A4MXFP4);
    static constexpr bool kIsDirectL1B =
        (kQuant == MoEQuantMode::kW4A4MXFP4) || (kQuant == MoEQuantMode::kW8A8MXFP8);
    static constexpr bool kIsReturnBF16 = (kRet == RailReturnMode::kBf16Exact);

    static constexpr uint32_t kMaxRows = ws.config.num_max_tokens_per_rank / kNumDomains;
    static_assert(kMaxRows >= 1 && kMaxRows <= kRailMaxRowsCapacity,
                  "Per-rank max_rows exceeds 128-bit bitmap capacity");

    static constexpr uint32_t kHidden = ws.config.hidden;
    static constexpr uint32_t kIntermediateHidden = ws.config.intermediate_hidden;
    static constexpr uint32_t kPanelCols = kHidden / kRailNumPanels;
    static_assert(kPanelCols % 128 == 0, "Panel columns must be a multiple of 128");

    static constexpr uint32_t kTopK = ws.config.num_topk;
    static constexpr uint32_t kDomainExperts = ws.config.num_experts;
    static constexpr uint32_t kSlotsPerCard = kDomainExperts / ws.config.num_ranks;
    static constexpr uint32_t kPhysicalExperts = kNumDomains * kDomainExperts;
    static constexpr uint32_t kLogicalExperts = (kGateExperts > 0u) ? kGateExperts : kPhysicalExperts;
    static_assert(kLogicalExperts <= kPhysicalExperts, "kLogicalExperts cannot exceed physical expert capacity");
    static constexpr uint32_t kGateStrideElems = aligned(kLogicalExperts, 64u);

    // Activation & UE8M0 scale byte widths per token row
    static constexpr uint32_t kActRowBytes = kIsActFP4 ? (kHidden / 2) : kHidden;
    static constexpr uint32_t kSfPairsPerRow = kHidden / MX_SF_DIVISOR;
    static constexpr uint32_t kSfRowBytes = kSfPairsPerRow * sizeof(int16_t);
    static constexpr uint32_t kTxStageBytes = aligned(kActRowBytes + kSfRowBytes, 256u);

    // Per-domain slice 128B L2-sector isolation guards:
    // Prevents local L2 write-allocate (`kRailWriteThroughShare`) from clobbering adjacent remote PCIe MWr bytes
    // when `kMaxRows` is small (`(kMaxRows * row_bytes) % kL2SectorBytes != 0`).
    static constexpr bool kIsIdxSectorAligned = ((kMaxRows * kTopK * static_cast<uint32_t>(sizeof(int64_t))) % kL2SectorBytes) == 0u;
    static constexpr bool kIsWeightsSectorAligned = ((kMaxRows * kTopK * static_cast<uint32_t>(sizeof(uint32_t))) % kL2SectorBytes) == 0u;
    static constexpr bool kIsSfSectorAligned = ((kMaxRows * kSfRowBytes) % kL2SectorBytes) == 0u;
    static constexpr uint32_t kSimtDispatchThreads = 256u;

    // Return wire payload & 128B L2-sector-aligned half-packet slot stride
    static constexpr uint32_t kWireHalfBytes = kIsReturnBF16
        ? (kPanelCols * sizeof(bfloat16_t))
        : (kPanelCols + (kPanelCols / 64) * sizeof(float));
    static constexpr bool kCoalescedInt8Wire = (!kIsReturnBF16) && ((kWireHalfBytes % 32u) == 0u) && ((kPanelCols % 256u) == 0u);
    static constexpr uint32_t kHalfPacketBytes = aligned(kWireHalfBytes, kL2SectorBytes);
    static constexpr uint32_t kPacketBytes = kRailNumPanels * kHalfPacketBytes;

    // Trailer scratch region sizes (all 512B-aligned; 4-slot return & TP2 UB rings eliminate inter-layer backpressure!)
    static constexpr uint64_t kInboxBytes =
        aligned(4ull * kNumDomains * kMaxRows * kPacketBytes, layout::kNumBufferAlignmentBytes);
    static constexpr uint64_t kEntryQuantActBytes =
        aligned(static_cast<uint64_t>(kMaxRows) * kActRowBytes, layout::kNumBufferAlignmentBytes);
    static constexpr uint64_t kEntryQuantSfBytes =
        aligned(static_cast<uint64_t>(kMaxRows) * kSfRowBytes, layout::kNumBufferAlignmentBytes);
    static constexpr uint64_t kNormBf16Bytes =
        aligned(static_cast<uint64_t>(kMaxRows) * kHidden * sizeof(bfloat16_t), layout::kNumBufferAlignmentBytes);
    static constexpr uint64_t kGateLogitsBytes =
        aligned(static_cast<uint64_t>(kMaxRows) * kGateStrideElems * sizeof(float), layout::kNumBufferAlignmentBytes);
    static constexpr uint64_t kSharedFp8L1ActBytes =
        aligned(static_cast<uint64_t>(kMaxRows) * kHidden, layout::kNumBufferAlignmentBytes);
    static constexpr uint64_t kSharedFp8L1SfBytes =
        aligned(static_cast<uint64_t>(kMaxRows) * (kHidden / 32u), layout::kNumBufferAlignmentBytes);
    static constexpr uint64_t kSharedFp8L2ActBytes =
        aligned(static_cast<uint64_t>(layout::BLOCK_M) * kIntermediateHidden, layout::kNumBufferAlignmentBytes);
    static constexpr uint64_t kSharedFp8L2SfBytes =
        aligned(static_cast<uint64_t>(layout::BLOCK_M) * (kIntermediateHidden / 32u), layout::kNumBufferAlignmentBytes);
    static constexpr uint64_t kTp2SlotBytes =
        static_cast<uint64_t>(kMaxRows) * kHidden * sizeof(bfloat16_t);
    static constexpr uint64_t kTp2InboxBytes =
        aligned(4ull * kTp2SlotBytes, layout::kNumBufferAlignmentBytes);
};

template <typename T>
__aicore__ __forceinline__ T rail_load(__gm__ const T* addr) {
    return asc_load_dev(const_cast<__gm__ T*>(addr));
}

// Scoped-outer uncached wait ONLY for remote-written (cross-PCIe / remote-UB) epoch cells!
__aicore__ __forceinline__ uint64_t rail_wait_pcie_ge_ret(__gm__ const uint64_t* cell,
                                                          uint64_t target,
                                                          uint32_t domain_or_rank) {
    uint64_t observed = 0ull;
#ifdef __CCE__
    asc_set_scalar_cache_mode(asc_load_l2_cache_mode::NOTALLOC_CLEAN);
#endif
    comm::wait_until([&]() __aicore__ {
        observed = asc_load_dev(const_cast<__gm__ uint64_t*>(cell));
        return observed >= target;
    }, [&]() __aicore__ { comm::print_local_timeout(domain_or_rank); });
#ifdef __CCE__
    asc_set_scalar_cache_mode(asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
#endif
    return observed;
}

__aicore__ __forceinline__ void rail_wait_pcie_ge(__gm__ const uint64_t* cell,
                                                  uint64_t target,
                                                  uint32_t domain_or_rank) {
    (void)rail_wait_pcie_ge_ret(cell, target, domain_or_rank);
}

// 64-byte cacheline-isolated monotonic epoch cell (1 writer per cell)
struct alignas(64) RailCacheLine {
    uint64_t value;
    uint64_t pad[7];
};
static_assert(sizeof(RailCacheLine) == 64);

// 64-byte cacheline-isolated metadata arrival header from one source domain:
//   Beat 1 (`[0..32)`):  `[bitmap_lo, bitmap_hi, num_rows, bucket_counts, pad0]`
//   Beat 2 (`[32..64)`): `[epoch, reserved[3]]` published via uncached PIPE_MTE3 `NOTALLOC_CLEAN` AFTER Beat 1!
struct alignas(64) RailMetaHeader {
    uint64_t bitmap_lo;       // [0..8)   Active hit bitmap for rows 0..63
    uint64_t bitmap_hi;       // [8..16)  Active hit bitmap for rows 64..127
    uint32_t num_rows;        // [16..20) Dynamic runtime rows B (1..128)
    uint16_t bucket_counts[4];// [20..28)
    uint32_t pad0;            // [28..32)
    uint64_t epoch;           // [32..40) Monotonic epoch written AFTER metadata + activations + MRd flush
    uint64_t reserved[3];     // [40..64)
};
static_assert(sizeof(RailMetaHeader) == 64);
static_assert(__builtin_offsetof(RailMetaHeader, epoch) == 32);

// 64-byte cacheline-isolated local L2-cached metadata copy (1 writer per domain -> zero false sharing!)
struct alignas(64) RailCachedMeta {
    uint64_t bitmap_lo;
    uint64_t bitmap_hi;
    uint32_t num_rows;
    uint32_t pad[11];
};
static_assert(sizeof(RailCachedMeta) == 64);

// Trailer control region placed at (buffer + ws.get_num_bytes()), fixed 8192 bytes across all shapes
struct RailControlBlock {
    uint64_t desc[16];        // [0..128)   Host-bound primary descriptor (written via NPU TensorMove -> L2 coherent!)
    uint64_t pad_desc[16];    // [128..256) 16-stage hardware cycle probes (when MEGAMOE_PROFILE_CYCLES=1)

    // [256 .. 384 B): Device-side monotonic launch epoch
    RailCacheLine persistent_epoch;
    RailCacheLine current_epoch;

    // [384 .. 640 B): Cross-PCIe input buffer consumption credit ack [sender_domain]
    RailCacheLine credit_ack[kRailMaxDomains];

    // [640 .. 896 B): Cross-PCIe metadata header inbox [src_domain]
    RailMetaHeader meta_inbox[kRailMaxDomains];

    // [896 .. 1408 B): Intra-island UB4 panel completion [panel][island_lane]
    RailCacheLine ub_panel_done[kRailNumPanels][4];

    // [1408 .. 1920 B): Cross-PCIe return half-packet arrival [panel][compute_domain]
    RailCacheLine return_panel_ready[kRailNumPanels][kRailMaxDomains];

    // [1920 .. 2496 B): Decoupled Panel-0 (AIV0) & Panel-1 (AIV1) + Entry Quant local progress counters
    RailCacheLine local_p1_push_done;
    RailCacheLine local_p1_ub_done_cnt;
    RailCacheLine local_p1_pack_done;
    RailCacheLine local_p0_ret_ready_cnt;
    RailCacheLine local_p1_ret_ready_cnt;
    RailCacheLine local_p0_push_done;
    RailCacheLine local_p0_pack_done;
    RailCacheLine local_entry_quant_done;
    RailCacheLine local_p0_ub_done_cnt;

    // [2496 .. 2752 B): Cacheline-isolated local L2-cached metadata copies (1 writer per cacheline!)
    RailCachedMeta cached_meta[kRailMaxDomains];

    // [2752 .. 4544 B): Per-AIC dedicated 64B monotonic epoch cells for in-kernel `aic_mega_gate_gemm`
    // (1 writer AIC[i] + 1 reader AIV[i] per 64B cacheline, 0 cube atomics, 0 reset race!)
    RailCacheLine local_gate_aic_done[28];

    // [4544 .. 7104 B): Per-row active/mirror masks + SIMT topk masks
    uint32_t local_row_masks[kRailMaxRowsCapacity];                       // [4544 .. 5056) bits [0..7]=hit, [8..15]=mirror
    uint32_t local_row_topk_mask[kRailMaxDomains * kRailMaxRowsCapacity]; // [5056 .. 7104) written by SIMT L2-coherent

    // [7104 .. 8192 B): Early RMSNorm-to-AIC signal + AIV0-only metadata sync + Sublayer fusion descriptor at exact offset 8000!
    RailCacheLine local_norm_done;          // [7104 .. 7168) Wakes `aic_mega_gate_gemm` while AIVs run MXQuant in parallel!
    RailCacheLine local_meta_ready_cnt;     // [7168 .. 7232) AIV0-only metadata header counter (lets AIV1 overlap SharedExpert!)
    RailCacheLine ub_entry_ready[4];        // [7232 .. 7488) Uncached UB4 t4_5 sync (0 atomics, 0 stale L1D/L2!)
    RailCacheLine local_gate_ready_cnt;     // [7488 .. 7552) AIV0-only mega_gate completion counter (when AIV1 releases at t2!)
    RailCacheLine local_t3_aiv0_cnt;        // [7552 .. 7616) AIV0-only t3 push completion counter (when AIV1 releases at t2!)
    RailCacheLine local_mask_ready_cnt;     // [7616 .. 7680) Formal ordering certificate for `local_row_topk_mask` writers!
    RailCacheLine ub_tp2_rs_ready;          // [7680 .. 7744) Intra-UB2 TP2 ReduceScatter peer arrival epoch
    RailCacheLine ub_tp2_ag_ready;          // [7744 .. 7808) Intra-UB2 TP2 AllGather peer arrival tag ((epoch << 1) | local_skip)
    RailCacheLine local_tp2_peer_skipped;   // [7808 .. 7872) Local L2-cached peer-skip bit published by AIV 0
    uint8_t pad_before_sublayer[896 - 768]; // [7872 .. 8000)
    uint64_t sublayer_desc[12];             // [8000 .. 8096) Optional sublayer fusion pointers & config!
    uint8_t pad_to_8k[8192 - 8096];         // [8096 .. 8192)
};
static_assert(sizeof(RailControlBlock) == 8192, "RailControlBlock must be exactly 8192 bytes");
static_assert(__builtin_offsetof(RailControlBlock, sublayer_desc) == 8000, "sublayer_desc must sit at offset 8000");

inline constexpr uint32_t kRailSublayerDescOffsetBytes = 8000;

template <const auto& ws>
__aicore__ __forceinline__ __gm__ RailControlBlock* rail_ctl(__gm__ uint8_t* base) {
    return reinterpret_cast<__gm__ RailControlBlock*>(base + ws.get_num_bytes());
}

template <const auto& ws, uint32_t kProbeIdx>
__aicore__ __forceinline__ void rail_record_cycle_probe(__gm__ uint8_t* base) {
#if defined(MEGAMOE_PROFILE_CYCLES) && MEGAMOE_PROFILE_CYCLES
    static_assert(kProbeIdx < 16);
    asc_store_dev(&rail_ctl<ws>(base)->pad_desc[kProbeIdx], static_cast<uint64_t>(asc_get_system_cycle()));
#else
    (void)base;
#endif
}

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ __gm__ uint8_t* rail_return_slot(__gm__ uint8_t* base,
                                                            uint64_t epoch,
                                                            uint32_t compute_domain,
                                                            uint32_t row,
                                                            uint32_t panel) {
    const uint64_t buf_idx = epoch & 3ull;
    const uint64_t domain_stride = static_cast<uint64_t>(Spec::kMaxRows) * Spec::kPacketBytes;
    const uint64_t epoch_stride = Spec::kNumDomains * domain_stride;
    return base + ws.get_num_bytes() + sizeof(RailControlBlock) +
           buf_idx * epoch_stride +
           compute_domain * domain_stride +
           static_cast<uint64_t>(row) * Spec::kPacketBytes +
           panel * Spec::kHalfPacketBytes;
}

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ __gm__ uint8_t* rail_entry_quant_act_base(__gm__ uint8_t* base) {
    return base + ws.get_num_bytes() + sizeof(RailControlBlock) + Spec::kInboxBytes;
}

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ __gm__ uint8_t* rail_entry_quant_sf_base(__gm__ uint8_t* base) {
    return rail_entry_quant_act_base<Spec, ws>(base) + Spec::kEntryQuantActBytes;
}

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ __gm__ bfloat16_t* rail_norm_bf16_base(__gm__ uint8_t* base) {
    return reinterpret_cast<__gm__ bfloat16_t*>(
        rail_entry_quant_sf_base<Spec, ws>(base) + Spec::kEntryQuantSfBytes);
}

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ __gm__ float* rail_gate_logits_base(__gm__ uint8_t* base) {
    return reinterpret_cast<__gm__ float*>(
        reinterpret_cast<__gm__ uint8_t*>(rail_norm_bf16_base<Spec, ws>(base)) + Spec::kNormBf16Bytes);
}

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ __gm__ uint8_t* rail_shared_fp8_l1_act_base(__gm__ uint8_t* base) {
    return reinterpret_cast<__gm__ uint8_t*>(rail_gate_logits_base<Spec, ws>(base)) + Spec::kGateLogitsBytes;
}

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ __gm__ int16_t* rail_shared_fp8_l1_sf_base(__gm__ uint8_t* base) {
    return reinterpret_cast<__gm__ int16_t*>(
        rail_shared_fp8_l1_act_base<Spec, ws>(base) + Spec::kSharedFp8L1ActBytes);
}

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ __gm__ uint8_t* rail_shared_fp8_l2_act_base(__gm__ uint8_t* base) {
    return reinterpret_cast<__gm__ uint8_t*>(rail_shared_fp8_l1_sf_base<Spec, ws>(base)) + Spec::kSharedFp8L1SfBytes;
}

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ __gm__ int16_t* rail_shared_fp8_l2_sf_base(__gm__ uint8_t* base) {
    return reinterpret_cast<__gm__ int16_t*>(
        rail_shared_fp8_l2_act_base<Spec, ws>(base) + Spec::kSharedFp8L2ActBytes);
}

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ __gm__ uint8_t* rail_tp2_rs_inbox_base(__gm__ uint8_t* base) {
    return reinterpret_cast<__gm__ uint8_t*>(rail_shared_fp8_l2_sf_base<Spec, ws>(base)) + Spec::kSharedFp8L2SfBytes;
}

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ __gm__ uint8_t* rail_tp2_ag_inbox_base(__gm__ uint8_t* base) {
    return rail_tp2_rs_inbox_base<Spec, ws>(base) + Spec::kTp2InboxBytes;
}

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ __gm__ bfloat16_t* rail_tp2_rs_slot(__gm__ uint8_t* base, uint64_t epoch) {
    return reinterpret_cast<__gm__ bfloat16_t*>(
        rail_tp2_rs_inbox_base<Spec, ws>(base) + (epoch & 3ull) * Spec::kTp2SlotBytes);
}

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ __gm__ bfloat16_t* rail_tp2_ag_slot(__gm__ uint8_t* base, uint64_t epoch) {
    return reinterpret_cast<__gm__ bfloat16_t*>(
        rail_tp2_ag_inbox_base<Spec, ws>(base) + (epoch & 3ull) * Spec::kTp2SlotBytes);
}

// Optional direct host-to-kernel launch arguments (`aclrtLaunchKernelWithHostArgs`):
//   - Eliminates `ctl_words.copy_()` / `sublayer_words.copy_()` before every layer!
//   - 100% natively `ACLGraph`-capturable across 40..106 back-to-back MoE layers sharing ONE `SharedRailWorkspace`!
//   - Falls back to legacy `ctl->desc[]` + `ctl->sublayer_desc[]` when `direct_magic == 0`.
inline constexpr uint64_t kRailDirectArgsMagic = 0x5241494c41524731ull;

struct alignas(8) RailCallArgs {
    uint64_t direct_magic = 0ull;
    uint64_t raw_x_addr = 0ull;
    uint64_t raw_sf_addr = 0ull;
    uint64_t ids_addr = 0ull;
    uint64_t gates_addr = 0ull;
    uint64_t output_addr = 0ull;
    uint64_t expert_table_addr = 0ull;
    uint64_t mirror_lut_addr = 0ull;
    uint64_t shared_out_addr = 0ull;
    uint64_t active_mask_addr = 0ull;
    uint32_t rows = 0u;
    uint32_t table_period = 0u;
    uint64_t rms_weight_addr = 0ull;
    uint64_t residual_in_addr = 0ull;
    uint64_t residual_out_addr = 0ull;
    uint64_t gate_weight_addr = 0ull;
    uint64_t gate_bias_addr = 0ull;
    uint64_t exit_residual_addr = 0ull;
    uint64_t packed_f32 = 0ull;
    uint64_t sub_flags = 0ull;
    uint64_t sub_magic = 0ull;
    uint64_t tp2_rs_full_x_addr = 0ull;
    uint64_t next_rms_weight_addr = 0ull;
    uint64_t next_ag_out_addr = 0ull;
    uint32_t next_rms_eps_bits = 0u;
    uint32_t tp2_local_rows = 0u;
};
static_assert(sizeof(RailCallArgs) == 192, "RailCallArgs ABI size mismatch");

// Register-cached descriptor loaded ONCE per core in L2-coherent NORMAL_FIRST_VICTIM mode (0 sysreg stalls!).
struct RailDesc {
    __gm__ uint8_t* peer_ptrs[kRailMaxDomains];
    uint32_t my_domain;
    uint32_t my_lane;
    uint32_t rows;
    uint32_t table_period;
    uint64_t raw_x_addr;
    uint64_t raw_sf_addr;
    __gm__ uint8_t* x_quant;
    __gm__ uint8_t* sf_quant;
    __gm__ int32_t* ids;
    __gm__ uint32_t* gates;
    __gm__ bfloat16_t* output;
    __gm__ int32_t* expert_table;
    __gm__ int32_t* mirror_lut;
    __gm__ bfloat16_t* shared_out;
    __gm__ uint8_t* active_mask;

    // Optional Full-Sublayer Fusion fields (all 0/false when standalone `bind()` is used!)
    __gm__ const bfloat16_t* rms_weight;
    __gm__ const bfloat16_t* residual_in;
    __gm__ bfloat16_t* residual_out;
    __gm__ const bfloat16_t* gate_weight;
    __gm__ const float* gate_bias;
    __gm__ const bfloat16_t* exit_residual;
    __gm__ const bfloat16_t* tp2_rs_full_x;
    __gm__ const bfloat16_t* next_rms_weight;
    __gm__ bfloat16_t* next_ag_out;
    float rms_eps;
    float next_rms_eps;
    float routed_scaling_factor;
    uint32_t tp2_local_rows;
    uint32_t scoring_mode;
    bool gate_renorm;
    bool shared_is_fp8;
    bool export_routes;
    bool skip_idle_local;
};

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ RailDesc rail_load_desc(__gm__ uint8_t* buffer,
                                                   const RailCallArgs& call_args = RailCallArgs{}) {
    auto ctl = rail_ctl<ws>(buffer);
    RailDesc d{};
    for (uint32_t i = 0; i < Spec::kNumDomains; ++i)
        d.peer_ptrs[i] = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(&ctl->desc[i]));
    d.my_domain    = static_cast<uint32_t>(asc_load_dev(&ctl->desc[4]));
    d.my_lane      = static_cast<uint32_t>(asc_load_dev(&ctl->desc[12]));

    uint64_t sub_magic = 0ull;
    uint64_t packed_f32 = 0ull;
    uint64_t flags = 0ull;

    if (call_args.direct_magic == kRailDirectArgsMagic) {
        d.raw_x_addr   = call_args.raw_x_addr;
        d.raw_sf_addr  = call_args.raw_sf_addr;
        d.ids          = reinterpret_cast<__gm__ int32_t*>(call_args.ids_addr);
        d.gates        = reinterpret_cast<__gm__ uint32_t*>(call_args.gates_addr);
        d.output       = reinterpret_cast<__gm__ bfloat16_t*>(call_args.output_addr);
        d.expert_table = reinterpret_cast<__gm__ int32_t*>(call_args.expert_table_addr);
        d.table_period = call_args.table_period;
        d.mirror_lut   = reinterpret_cast<__gm__ int32_t*>(call_args.mirror_lut_addr);
        const uint32_t r = call_args.rows;
        d.rows         = (r == 0u || r > Spec::kMaxRows) ? Spec::kMaxRows : r;
        d.shared_out   = reinterpret_cast<__gm__ bfloat16_t*>(call_args.shared_out_addr);
        d.active_mask  = reinterpret_cast<__gm__ uint8_t*>(call_args.active_mask_addr);

        sub_magic = call_args.sub_magic;
        if (sub_magic == 0x5355424c41595231ull) {
            d.rms_weight      = reinterpret_cast<__gm__ const bfloat16_t*>(call_args.rms_weight_addr);
            d.residual_in     = reinterpret_cast<__gm__ const bfloat16_t*>(call_args.residual_in_addr);
            d.residual_out    = reinterpret_cast<__gm__ bfloat16_t*>(call_args.residual_out_addr);
            d.gate_weight     = reinterpret_cast<__gm__ const bfloat16_t*>(call_args.gate_weight_addr);
            d.gate_bias       = reinterpret_cast<__gm__ const float*>(call_args.gate_bias_addr);
            d.exit_residual   = reinterpret_cast<__gm__ const bfloat16_t*>(call_args.exit_residual_addr);
            d.tp2_rs_full_x   = reinterpret_cast<__gm__ const bfloat16_t*>(call_args.tp2_rs_full_x_addr);
            d.next_rms_weight = reinterpret_cast<__gm__ const bfloat16_t*>(call_args.next_rms_weight_addr);
            d.next_ag_out     = reinterpret_cast<__gm__ bfloat16_t*>(call_args.next_ag_out_addr);
            d.next_rms_eps    = (call_args.next_rms_eps_bits != 0u)
                ? __builtin_bit_cast(float, call_args.next_rms_eps_bits)
                : 1e-5f;
            d.tp2_local_rows  = (call_args.tp2_local_rows > d.rows) ? d.rows : call_args.tp2_local_rows;
            packed_f32        = call_args.packed_f32;
            flags             = call_args.sub_flags;
        }
    } else {
        d.raw_x_addr   = asc_load_dev(&ctl->desc[5]);
        d.raw_sf_addr  = asc_load_dev(&ctl->desc[6]);
        d.ids          = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(&ctl->desc[7]));
        d.gates        = reinterpret_cast<__gm__ uint32_t*>(asc_load_dev(&ctl->desc[8]));
        d.output       = reinterpret_cast<__gm__ bfloat16_t*>(asc_load_dev(&ctl->desc[9]));
        d.expert_table = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(&ctl->desc[10]));
        d.table_period = static_cast<uint32_t>(asc_load_dev(&ctl->desc[11]));
        d.mirror_lut   = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(&ctl->desc[13]));
        const uint32_t r = static_cast<uint32_t>(asc_load_dev(&ctl->desc[14]));
        d.rows         = (r == 0u || r > Spec::kMaxRows) ? Spec::kMaxRows : r;
        d.shared_out   = reinterpret_cast<__gm__ bfloat16_t*>(asc_load_dev(&ctl->desc[15]));

        sub_magic = asc_load_dev(&ctl->sublayer_desc[8]);
        if (sub_magic == 0x5355424c41595231ull) {
            d.rms_weight    = reinterpret_cast<__gm__ const bfloat16_t*>(asc_load_dev(&ctl->sublayer_desc[0]));
            d.residual_in   = reinterpret_cast<__gm__ const bfloat16_t*>(asc_load_dev(&ctl->sublayer_desc[1]));
            d.residual_out  = reinterpret_cast<__gm__ bfloat16_t*>(asc_load_dev(&ctl->sublayer_desc[2]));
            d.gate_weight   = reinterpret_cast<__gm__ const bfloat16_t*>(asc_load_dev(&ctl->sublayer_desc[3]));
            d.gate_bias     = reinterpret_cast<__gm__ const float*>(asc_load_dev(&ctl->sublayer_desc[4]));
            d.exit_residual = reinterpret_cast<__gm__ const bfloat16_t*>(asc_load_dev(&ctl->sublayer_desc[5]));
            packed_f32      = asc_load_dev(&ctl->sublayer_desc[6]);
            flags           = asc_load_dev(&ctl->sublayer_desc[7]);
            d.active_mask   = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(&ctl->sublayer_desc[9]));
        }
    }

    if (d.raw_sf_addr != 0ull) {
        d.x_quant = reinterpret_cast<__gm__ uint8_t*>(d.raw_x_addr);
        d.sf_quant = reinterpret_cast<__gm__ uint8_t*>(d.raw_sf_addr);
    } else {
        d.x_quant = rail_entry_quant_act_base<Spec, ws>(buffer);
        d.sf_quant = rail_entry_quant_sf_base<Spec, ws>(buffer);
    }
    if constexpr (ws.config.num_shared_experts > 0) {
        if (d.shared_out == nullptr)
            d.shared_out = ws.combine_input.get_ptr(buffer, ws.get_combine_m_idx(ws.config.num_topk, 0) * Spec::kHidden);
    }

    if (sub_magic == 0x5355424c41595231ull) {
        const uint32_t eps_bits = static_cast<uint32_t>(packed_f32 & 0xffffffffull);
        const uint32_t scale_bits = static_cast<uint32_t>(packed_f32 >> 32);
        d.rms_eps = __builtin_bit_cast(float, eps_bits);
        d.routed_scaling_factor = __builtin_bit_cast(float, scale_bits);
        d.scoring_mode    = static_cast<uint32_t>(flags & 0xfu);
        d.gate_renorm     = ((flags >> 4) & 1ull) != 0ull;
        d.shared_is_fp8   = ((flags >> 5) & 1ull) != 0ull;
        d.export_routes   = ((flags >> 6) & 1ull) != 0ull;
        d.skip_idle_local = ((flags >> 7) & 1ull) != 0ull;
    } else {
        d.rms_eps = 1e-6f;
        d.next_rms_eps = 1e-5f;
        d.routed_scaling_factor = 1.0f;
    }
    return d;
}

__aicore__ __forceinline__ bool rail_is_local_idle_skip(const RailDesc& rdesc) {
    if (!rdesc.skip_idle_local || rdesc.active_mask == nullptr || rdesc.rows == 0u)
        return false;
    for (uint32_t r = 0u; r < rdesc.rows; ++r) {
        if (asc_load_dev(const_cast<__gm__ uint8_t*>(rdesc.active_mask) + r) != 0u)
            return false;
    }
    return true;
}

__aicore__ __forceinline__ uint32_t rail_choose_pack_splits(uint32_t panel_cols,
                                                            bool is_bf16_ret,
                                                            bool has_mirror,
                                                            uint32_t active_items,
                                                            uint32_t num_workers) {
    if (has_mirror || (panel_cols % 512u != 0u) || active_items == 0u)
        return 1u;
    // On INT8 group-64 return, only split when `active_items` under-utilizes workers (`B <= 2` -> `C = 1..8`);
    // once `active_items > num_workers / 3` (`C = 16 B = 4` -> `26..32` items), 1-burst `3264B` `kCoalescedInt8Wire` wins!
    if (!is_bf16_ret && active_items > (num_workers / 3u))
        return 1u;
    const uint32_t max_subtiles = is_bf16_ret ? (2u * num_workers) : num_workers;
    const uint32_t max_div = panel_cols / 512u;
    for (uint32_t s = max_div; s >= 2u; --s) {
        if ((max_div % s) == 0u && active_items * s <= max_subtiles)
            return s;
    }
    return 1u;
}

__aicore__ __forceinline__ uint32_t rail_choose_merge_splits(uint32_t panel_cols,
                                                             bool is_bf16_ret,
                                                             uint32_t panel_rows,
                                                             uint32_t num_workers) {
    if ((panel_cols % 512u != 0u) || panel_rows == 0u)
        return 1u;
    if (!is_bf16_ret && panel_rows > 8u)
        return 1u; // `B >= 5`: 1-burst `3264B` `rail_merge64_packed_fast` (`~5.8 us` at `B=8, 16`)!
    const uint32_t max_subtiles = is_bf16_ret ? num_workers : 24u;
    const uint32_t max_div = panel_cols / 512u;
    for (uint32_t s = max_div; s >= 2u; --s) {
        if ((max_div % s) == 0u && panel_rows * s <= max_subtiles)
            return s;
    }
    return 1u;
}

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ void rail_wait_mask_ready(__gm__ uint8_t* buffer, uint32_t my_domain) {
    auto ctl = rail_ctl<ws>(buffer);
    comm::wait_until([&]() __aicore__ {
        return asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_mask_ready_cnt.value)) >= Spec::kNumDomains;
    }, [&]() __aicore__ { comm::print_local_timeout(my_domain); });
    asc_sync_data_barrier(DSB_DDR);
}

// Issue ONE PIPE_MTE2 Non-Posted Readback (MRd) to a single remote PCIe/UB peer on the signalling core
// after all local writers have drained PIPE_MTE3 via `PIPE_ALL + DSB_DDR` and passed a local barrier/counter.
template <const auto& ws>
__aicore__ __forceinline__ void rail_flush_one_peer(__gm__ uint8_t* peer) {
    auto ub_flush = reinterpret_cast<__ubuf__ uint8_t*>(UBSizeBytes - 256u);
    copy_gm_to_ub(ub_flush, reinterpret_cast<__gm__ uint8_t*>(&rail_ctl<ws>(peer)->desc[4]), 1, 32, 32,
                  asc_load_l2_cache_mode::NOTALLOC_CLEAN);
    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
}

// Immediate uncached PIPE_MTE3 `NOTALLOC_CLEAN` 32B remote flag store into reserved `[UBSizeBytes - 192 .. UBSizeBytes - 128)`.
// Bypasses sender L2 write-back cache allocation completely (eliminates 30..83 us dirty L2 eviction stalls over PCIe / UB_MEM!).
__aicore__ __forceinline__ void rail_store_remote_cl_uncached(__gm__ RailCacheLine* remote_cell,
                                                              uint64_t val) {
    auto ub_cl = reinterpret_cast<__ubuf__ uint64_t*>(UBSizeBytes - 192u);
    ub_cl[0] = val;
    ub_cl[1] = 0ull;
    ub_cl[2] = 0ull;
    ub_cl[3] = 0ull;
    asc_sync_data_barrier(DSB_UB);
    copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(remote_cell),
                  reinterpret_cast<__ubuf__ uint8_t*>(ub_cl),
                  1, 32, 32, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
}

// Two-beat ordered uncached PIPE_MTE3 `NOTALLOC_CLEAN` remote metadata header store:
// Beat 1 publishes `[bitmap_lo, bitmap_hi, num_rows]` (`[0..32)`); Beat 2 publishes `[epoch]` (`[32..64)`).
__aicore__ __forceinline__ void rail_store_remote_meta_uncached(__gm__ RailMetaHeader* remote_hdr,
                                                                uint64_t bm_lo,
                                                                uint64_t bm_hi,
                                                                uint32_t rows,
                                                                uint64_t epoch) {
    auto ub_b0 = reinterpret_cast<__ubuf__ uint64_t*>(UBSizeBytes - 192u);
    auto ub_b1 = reinterpret_cast<__ubuf__ uint64_t*>(UBSizeBytes - 160u);
    ub_b0[0] = bm_lo;
    ub_b0[1] = bm_hi;
    ub_b0[2] = static_cast<uint64_t>(rows);
    ub_b0[3] = 0ull;
    ub_b1[0] = epoch;
    ub_b1[1] = 0ull;
    ub_b1[2] = 0ull;
    ub_b1[3] = 0ull;
    asc_sync_data_barrier(DSB_UB);
    copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(remote_hdr),
                  reinterpret_cast<__ubuf__ uint8_t*>(ub_b0),
                  1, 32, 32, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
    copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(remote_hdr) + 32u,
                  reinterpret_cast<__ubuf__ uint8_t*>(ub_b1),
                  1, 32, 32, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
}

template <uint32_t kLogicalExperts>
__aicore__ __forceinline__ uint32_t rail_remap_expert(const RailDesc& rdesc,
                                                      uint32_t id,
                                                      uint32_t row) {
    if (rdesc.table_period == 0u || id >= kLogicalExperts)
        return id;
    return static_cast<uint32_t>(rail_load(rdesc.expert_table + ((row + rdesc.my_lane) % rdesc.table_period) * kLogicalExperts + id));
}

// In-Kernel AIC `mega_gate` BF16 -> FP32 Cube GEMM (`[rows, kHidden] x [kLogicalExperts, kHidden]^T`):
//   - Prefetches each AIC's 16-expert `W_gate` slice (`160-192 KiB`) from HBM into L1 AT `t = 0`
//     WHILE AIVs run `rail_begin_epoch` + `[Add]RMSNorm + MXQuant` (`0.0 us` exposed weight load!).
//   - Consumes L2-resident `x_norm_bf16` (or `raw_x_addr`), writes FP32 `gate_logits` to L2,
//     drains ALL PipeEvent credits back to 0 so `aic_gemm_pipeline` starts from a clean state!
template <typename Spec, const auto& ws>
__aicore__ inline void aic_mega_gate_gemm(__gm__ uint8_t* buffer,
                                          const RailDesc& rdesc,
                                          uint32_t core_idx,
                                          uint64_t rail_epoch) {
    if (rdesc.gate_weight == nullptr)
        return;

    constexpr uint32_t kHidden = Spec::kHidden;
    constexpr uint32_t kLogicalExperts = Spec::kLogicalExperts;
    constexpr uint32_t kGateStride = Spec::kGateStrideElems;
    constexpr uint32_t kGateTileN = 16;
    static_assert(kLogicalExperts % kGateTileN == 0, "kLogicalExperts must be a multiple of 16");
    constexpr uint32_t kTotalGateTiles = kLogicalExperts / kGateTileN;

    if (core_idx * kGateTileN >= kLogicalExperts)
        return;

    constexpr uint32_t kGateBlockK = 512;
    constexpr uint32_t kGateMadK = 128;
    constexpr uint32_t kNumGateL1AStages = 2;
    constexpr uint32_t kNumGateL0Stages = 2;
    static_assert(kHidden % kGateBlockK == 0, "kHidden must be a multiple of 512");

    // L1A: 2 x (128 x 512 x 2B) = 256 KiB at [0 .. 256 KiB)
    // L1B: full K preload (16 x kHidden x 2B <= 192 KiB) at [256 KiB .. 448 KiB)
    constexpr l1_ptr<bfloat16_t, Major::K> l1a(128, kGateBlockK, 0);
    constexpr l1_ptr<bfloat16_t, Major::K> l1b_full(kGateTileN, kHidden, 256 * 1024);
    constexpr l0a_ptr<bfloat16_t> l0a(128, kGateMadK);
    constexpr l0b_ptr<bfloat16_t> l0b(kGateTileN, kGateMadK);
    constexpr l0c_ptr<float> l0c(128, kGateTileN);

    const uint32_t rows = rdesc.rows;
    const uint32_t aligned_m = aligned(rows, FRAC_MN);
    const gm_ptr<bfloat16_t, Major::K> gm_b(kHidden, reinterpret_cast<uintptr_t>(rdesc.gate_weight));
    auto ctl = rail_ctl<ws>(buffer);
    auto gate_logits = rail_gate_logits_base<Spec, ws>(buffer);

    const bool wait_norm = (rdesc.rms_weight != nullptr || rdesc.tp2_rs_full_x != nullptr);
    const __gm__ bfloat16_t* act_ptr = wait_norm
        ? rail_norm_bf16_base<Spec, ws>(buffer)
        : reinterpret_cast<__gm__ const bfloat16_t*>(rdesc.raw_x_addr);
    const gm_ptr<bfloat16_t, Major::K> gm_a(kHidden, reinterpret_cast<uintptr_t>(act_ptr));

    set_flags<PIPE_MTE1, PIPE_MTE2, kNumGateL1AStages, 0>();
    set_flags<PIPE_M, PIPE_MTE1, kNumGateL0Stages, 0>();

    bool waited_entry = !wait_norm;
    for (uint32_t n_idx = core_idx * kGateTileN; n_idx < kLogicalExperts; n_idx += kNumAICores * kGateTileN) {
        // Prefetch entire [16, kHidden] Gate weight slice into L1B on Event 4 BEFORE waiting on AIV RMSNorm!
        copy_gm_to_l1(l1b_full, gm_b.index(n_idx, 0), kGateTileN, kHidden,
                      asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

        if (!waited_entry) {
            comm::wait_until([&]() __aicore__ {
                return asc_load_dev(&ctl->local_norm_done.value) >= rail_epoch;
            }, [&]() __aicore__ { comm::print_local_timeout(rdesc.my_domain); });
            waited_entry = true;
        }

        constexpr uint32_t kNumKBlocks = kHidden / kGateBlockK;
        auto l0c_tile = l0c[0].as_mad_aligned(aligned_m, kGateTileN);

        for (uint32_t kb = 0; kb < kNumKBlocks; ++kb) {
            const uint32_t s = kb % kNumGateL1AStages;
            const uint32_t k_idx = kb * kGateBlockK;

            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(s));
            copy_gm_to_l1(l1a[s], gm_a.index(0, k_idx), rows, kGateBlockK,
                          asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(s));

            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(s));
            #pragma unroll
            for (uint32_t km = 0; km < kGateBlockK; km += kGateMadK) {
                const uint32_t s_ab = (km / kGateMadK) % kNumGateL0Stages;
                const bool is_first = (kb == 0 && km == 0);
                const bool is_last = (kb + 1 == kNumKBlocks && km + kGateMadK == kGateBlockK);

                auto l0a_tile = l0a[s_ab].as_mad_aligned(aligned_m, kGateMadK);
                auto l0b_tile = l0b[s_ab].as_mad_aligned(kGateTileN, kGateMadK);

                asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(s_ab));
                copy_l1_to_l0a(l0a_tile, l1a[s], 0, km);
                copy_l1_to_l0b(l0b_tile, l1b_full, 0, k_idx + km);
                asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(s_ab));

                asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(s_ab));
                mad(l0c_tile, l0a_tile, l0b_tile, aligned_m, kGateTileN, kGateMadK,
                    is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                    is_first);
                asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(s_ab));
            }
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(s));
        }

        copy_l0c_to_gm(gate_logits + n_idx, l0c_tile, rows, kGateTileN, kGateStride, kRailWriteThroughShare);
    }

    // Drain initial credits back to 0 so `aic_gemm_pipeline` starts with an empty hardware event table,
    // flush L0C->GM stores, and publish monotonic `rail_epoch` on this AIC's dedicated 64B cacheline!
    wait_flags<PIPE_MTE1, PIPE_MTE2, kNumGateL1AStages, 0>();
    wait_flags<PIPE_M, PIPE_MTE1, kNumGateL0Stages, 0>();
    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_pipe(PIPE_ALL);
    asc_store_dev(&ctl->local_gate_aic_done[core_idx].value, rail_epoch);
    asc_sync_data_barrier(DSB_DDR);
    (void)kTotalGateTiles;
}

// Single-barrier monotonic epoch initialization (`t0_1` uses fast intra-chip 56-AIV sync;
// inter-card UB4 `rank_barrier<0>` runs at `t4_5` after cross-PCIe flight so early cards never stall before RMSNorm+MegaGate!)
template <typename Spec, const auto& ws>
__aicore__ inline uint64_t rail_begin_epoch(__gm__ uint8_t* buffer,
                                            const layout::SymBuffer<>& sym_buffer,
                                            const RailDesc& rdesc,
                                            uint32_t aiv_idx) {
    (void)sym_buffer;
    auto ctl = rail_ctl<ws>(buffer);
    const uint32_t my_domain = rdesc.my_domain;

    if (aiv_idx == 0)
        rail_record_cycle_probe<ws, 0>(buffer);

    const uint64_t prev_ep = asc_load_dev(&ctl->persistent_epoch.value);
    const uint64_t epoch = prev_ep + 1ull;

    if (aiv_idx == 0) {
        asc_store_dev(&ctl->current_epoch.value, epoch);
        asc_store_dev(&ctl->local_p1_push_done.value, uint64_t{0});
        asc_store_dev(&ctl->local_p1_ub_done_cnt.value, uint64_t{0});
        asc_store_dev(&ctl->local_p1_pack_done.value, uint64_t{0});
        asc_store_dev(&ctl->local_p0_ret_ready_cnt.value, uint64_t{0});
        asc_store_dev(&ctl->local_p1_ret_ready_cnt.value, uint64_t{0});
        asc_store_dev(&ctl->local_p0_push_done.value, uint64_t{0});
        asc_store_dev(&ctl->local_p0_pack_done.value, uint64_t{0});
        asc_store_dev(&ctl->local_p0_ub_done_cnt.value, uint64_t{0});
        asc_store_dev(&ctl->local_meta_ready_cnt.value, uint64_t{0});
        asc_store_dev(&ctl->local_gate_ready_cnt.value, uint64_t{0});
        asc_store_dev(&ctl->local_t3_aiv0_cnt.value, uint64_t{0});
        asc_store_dev(&ctl->local_mask_ready_cnt.value, uint64_t{0});
        asc_sync_data_barrier(DSB_DDR);
    }
    if (prev_ep > 0ull && rdesc.gate_weight == nullptr) {
        if constexpr (Spec::kNumDomains > 1) {
            if (aiv_idx < Spec::kNumDomains && aiv_idx != my_domain) {
                rail_wait_pcie_ge(&ctl->credit_ack[aiv_idx].value, prev_ep, my_domain);
            }
        }
    }
    asc_sync_pipe(PIPE_ALL);
    asc_sync_inter_arrive(PIPE_MTE3, 14);
    asc_sync_inter_wait(PIPE_S, 14);

    if (aiv_idx == 0)
        rail_record_cycle_probe<ws, 1>(buffer);
    return epoch;
}

// Phase 0 (`t1_t4`):
//   1. Optional Fused `[Add]RMSNorm + ResidualOut + NormBF16 + MXFP4/MXFP8 (+ mixed SharedMXFP8)`
//      when `need_separate_entry_pass` is true (`has_rmsnorm || has_gate || kNumSharedExperts > 0`).
//   2. Optional In-Kernel 56-AIV `mega_gate` (`softmax` / `sigmoid` / `sqrtsoftplus` + bias + Top-K)
//      consuming `gate_logits_f32` produced by `aic_mega_gate_gemm`.
//   3. Inline 56-AIV Coalesced Activation + Metadata Push in Latin-square ring order (with zero-GM-bounce
//      inline `BF16 -> MXFP4/MXFP8` quantization when `!need_separate_entry_pass && raw_sf_addr == 0`!),
//      followed by 3-core `MRd` flush & `meta_inbox` header publication (0 bucket sort, 0 `t6_t8` stalls!).
// Intra-UB2 TP2 (`my_ub_rank` <-> `my_ub_rank ^ 1`) ReduceScatter peer-half exchange (`0.15-0.3 us` over UB_MEM!).
template <typename Spec, const auto& ws>
__aicore__ inline void rail_tp2_entry_rs_exchange(__gm__ uint8_t* buffer,
                                                  const layout::SymBuffer<>& sym_buffer,
                                                  const RailDesc& rdesc,
                                                  uint32_t aiv_idx,
                                                  uint64_t epoch) {
    if (rdesc.tp2_rs_full_x == nullptr)
        return;
    const uint32_t rs_rows = rdesc.tp2_local_rows;
    if (rs_rows == 0u)
        return;

    auto ctl = rail_ctl<ws>(buffer);
    const uint32_t my_ub_rank = sym_buffer.rank_idx;
    const uint32_t tp_rank = my_ub_rank & 1u;
    const uint32_t peer_tp_rank = 1u - tp_rank;
    const uint32_t peer_ub_rank = my_ub_rank ^ 1u;
    auto peer_ub = sym_buffer.map(buffer, peer_ub_rank);
    auto remote_rs_dst = rail_tp2_rs_slot<Spec, ws>(peer_ub, epoch);
    auto peer_half_src = rdesc.tp2_rs_full_x + static_cast<uint64_t>(peer_tp_rank * rs_rows) * Spec::kHidden;

    constexpr uint32_t kChunkCols = 512u;
    static_assert(Spec::kHidden % kChunkCols == 0u, "TP2 RS chunk cols must divide kHidden");
    constexpr uint32_t kChunksPerRow = Spec::kHidden / kChunkCols;
    const uint32_t total_chunks = rs_rows * kChunksPerRow;

    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kRsLoadDone{6};
    constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kRsStoreDone{6};
    set_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
    uint32_t step = 0u;

    for (uint32_t cid = aiv_idx; cid < total_chunks; cid += kNumAIVs) {
        const uint32_t r = cid / kChunksPerRow;
        const uint32_t c_off = (cid % kChunksPerRow) * kChunkCols;
        const uint32_t stage = (step++) & 1u;
        auto ub_chunk = reinterpret_cast<__ubuf__ bfloat16_t*>(stage * 1024u);
        wait<PIPE_MTE3, PIPE_MTE2>(kRsStoreDone, stage);
        copy_gm_to_ub(ub_chunk, const_cast<__gm__ bfloat16_t*>(peer_half_src) + static_cast<uint64_t>(r) * Spec::kHidden + c_off,
                      1, kChunkCols, kChunkCols * sizeof(bfloat16_t),
                      asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        notify<PIPE_MTE2, PIPE_MTE3>(kRsLoadDone, stage);
        wait<PIPE_MTE2, PIPE_MTE3>(kRsLoadDone, stage);
        copy_ub_to_gm(remote_rs_dst + static_cast<uint64_t>(r) * Spec::kHidden + c_off, ub_chunk,
                      1, kChunkCols, kChunkCols * sizeof(bfloat16_t),
                      asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        notify<PIPE_MTE3, PIPE_MTE2>(kRsStoreDone, stage);
    }
    wait_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_inter_arrive(PIPE_MTE3, 14);
    asc_sync_inter_wait(PIPE_S, 14);

    if (aiv_idx == 0u) {
        rail_flush_one_peer<ws>(peer_ub);
        rail_store_remote_cl_uncached(&rail_ctl<ws>(peer_ub)->ub_tp2_rs_ready, epoch);
        rail_wait_pcie_ge(&ctl->ub_tp2_rs_ready.value, epoch, rdesc.my_domain);
    }
    asc_sync_inter_arrive(PIPE_MTE3, 14);
    asc_sync_inter_wait(PIPE_S, 14);
    asc_sync_data_barrier(DSB_DDR);
}

template <typename Spec, const auto& ws>
__aicore__ inline uint32_t rail_classify_and_push_meta(__gm__ uint8_t* buffer,
                                                       const layout::SymBuffer<>& sym_buffer,
                                                       const RailDesc& rdesc,
                                                       uint32_t aiv_idx,
                                                       uint64_t epoch,
                                                       bool local_skip = false) {
    constexpr uint32_t kMaxRows = Spec::kMaxRows;
    constexpr uint32_t kDomainExperts = Spec::kDomainExperts;
    constexpr uint32_t kLogicalExperts = Spec::kLogicalExperts;
    constexpr uint32_t kGateStride = Spec::kGateStrideElems;
    constexpr uint32_t kTopK = Spec::kTopK;
    constexpr uint32_t kActRowBytes = Spec::kActRowBytes;
    constexpr uint32_t kSfPairs = Spec::kSfPairsPerRow;
    constexpr uint32_t kSfRowBytes = Spec::kSfRowBytes;
    constexpr bool kHasShared = (ws.config.num_shared_experts > 0);
    auto ctl = rail_ctl<ws>(buffer);

    const uint32_t my_domain = rdesc.my_domain;
    const uint32_t rows = rdesc.rows;
    const bool has_tp2_rs = (rdesc.tp2_rs_full_x != nullptr);
    const bool has_rmsnorm = (rdesc.rms_weight != nullptr);
    const bool has_gate = (rdesc.gate_weight != nullptr);

    // Round-21 Low-Concurrency Idle-DP Fast Bypass (`C = 1, 2, 4`):
    // When all local rows on this rank are dummy (`local_skip == true`), bypass local Entry Norm/Quant,
    // AIC MegaGate, and 37.75 MB W8A8 SharedExpert completely, while still completing any asymmetric TP2
    // entry ReduceScatter peer exchange, honouring cross-PCIe `credit_ack`, and publishing `{bm=0, num_rows=rows, epoch}`!
    if (local_skip) {
        if (has_tp2_rs && rdesc.tp2_local_rows > 0u)
            rail_tp2_entry_rs_exchange<Spec, ws>(buffer, sym_buffer, rdesc, aiv_idx, epoch);
        if (aiv_idx == 0u)
            rail_record_cycle_probe<ws, 2>(buffer);
        for (uint32_t r = aiv_idx; r < rows; r += kNumAIVs)
            asc_store_dev(&ctl->local_row_masks[r], 0u);
        if constexpr (Spec::kNumDomains > 1) {
            if (epoch > 1ull && has_gate && aiv_idx < Spec::kNumDomains && aiv_idx != my_domain) {
                rail_wait_pcie_ge(&ctl->credit_ack[aiv_idx].value, epoch - 1ull, my_domain);
            }
        }
        asc_sync_pipe(PIPE_ALL);
        asc_sync_data_barrier(DSB_DDR);
        asc_sync_inter_arrive(PIPE_MTE3, 14);
        asc_sync_inter_wait(PIPE_S, 14);
        if (aiv_idx == 0u)
            rail_record_cycle_probe<ws, 3>(buffer);
        if ((aiv_idx & 1u) != 0u)
            return rows;

        const uint32_t idle_core_idx = aiv_idx >> 1u;
        if (idle_core_idx < Spec::kNumDomains) {
            if (idle_core_idx == my_domain) {
                asc_store_dev(&ctl->cached_meta[my_domain].bitmap_lo, 0ull);
                asc_store_dev(&ctl->cached_meta[my_domain].bitmap_hi, 0ull);
                asc_store_dev(&ctl->cached_meta[my_domain].num_rows, rows);
                asc_sync_data_barrier(DSB_DDR);
            } else {
                auto peer = rdesc.peer_ptrs[idle_core_idx];
                rail_flush_one_peer<ws>(peer);
                rail_store_remote_meta_uncached(&rail_ctl<ws>(peer)->meta_inbox[my_domain], 0ull, 0ull, rows, epoch);
            }
        }
        if (idle_core_idx == 0u)
            rail_record_cycle_probe<ws, 4>(buffer);
        return rows;
    }
    const bool also_shared_fp8 = (kHasShared && Spec::kIsActFP4 && rdesc.shared_is_fp8);
    const bool is_unquantized_input = (rdesc.raw_sf_addr == 0ull && (rdesc.raw_x_addr != 0ull || has_tp2_rs));
    const bool need_entry_pass = is_unquantized_input && (has_tp2_rs || has_rmsnorm || has_gate || kHasShared);
    const bool inline_quant_in_push = is_unquantized_input && (!need_entry_pass);
    const bool early_release_aiv1_at_t2 = need_entry_pass && has_gate && (rows <= kNumAICores);

    // Unified `t2_t3` double-buffered UB stage layout (hoisted so `t1_t2` `B <= 56` can deposit quantized
    // `ub_q` + `ub_sf` directly into `stage 0`'s `kActOffInStage` with ZERO HBM reload!):
    constexpr uint32_t kIdsPerDestBytes = 16u * sizeof(int64_t);   // 128 B
    constexpr uint32_t kWPerDestBytes   = 16u * sizeof(uint32_t);  // 64 B
    constexpr uint32_t kAllIdsBytes     = kRailMaxDomains * kIdsPerDestBytes; // 512 B
    constexpr uint32_t kAllWBytes       = kRailMaxDomains * kWPerDestBytes;   // 256 B
    constexpr uint32_t kActOffInStage   = aligned(kAllIdsBytes + kAllWBytes, 256u); // 768 B
    constexpr uint32_t kRawBf16OffInStage = aligned(kActOffInStage + Spec::kTxStageBytes, 256u);
    constexpr uint32_t kInBf16RowBytes  = aligned(Spec::kHidden * static_cast<uint32_t>(sizeof(bfloat16_t)), 256u);
    constexpr uint32_t kMetaStageBytes  = aligned(kRawBf16OffInStage + kInBf16RowBytes, 256u);
    constexpr uint32_t kGateUbBase      = 2u * kMetaStageBytes;
    constexpr uint32_t kGateVecBytes    = aligned(kGateStride * static_cast<uint32_t>(sizeof(float)), 256u);
    constexpr uint32_t kEntryFastUbBase = aligned(kGateUbBase + 5u * kGateVecBytes, 256u);
    static_assert(kGateUbBase + 5u * kGateVecBytes <= UBSizeBytes - 256u, "Meta push + mega_gate UB overflow");

    bool stage0_act_preloaded = false;

    // -------------------------------------------------------------------------
    // 1. Optional Entry Pass (`t1_t2`): Fused `[Add]RMSNorm + MXQuant` or Shared/Gate Entry Quant
    // -------------------------------------------------------------------------
    if (need_entry_pass) {
        if (has_tp2_rs)
            rail_tp2_entry_rs_exchange<Spec, ws>(buffer, sym_buffer, rdesc, aiv_idx, epoch);

        const uint32_t tp_rank = sym_buffer.rank_idx & 1u;
        const uint32_t rs_rows = rdesc.tp2_local_rows;
        auto raw_bf16 = has_tp2_rs
            ? const_cast<__gm__ bfloat16_t*>(rdesc.tp2_rs_full_x + static_cast<uint64_t>(tp_rank * rs_rows) * Spec::kHidden)
            : reinterpret_cast<__gm__ bfloat16_t*>(rdesc.raw_x_addr);
        auto rs_peer_bf16 = rail_tp2_rs_slot<Spec, ws>(buffer, epoch);
        auto q_dst = rdesc.x_quant;
        auto sf_dst = rdesc.sf_quant;
        auto norm_dst = rail_norm_bf16_base<Spec, ws>(buffer);
        auto sh_q8_dst = rail_shared_fp8_l1_act_base<Spec, ws>(buffer);
        auto sh_sf8_dst = reinterpret_cast<__gm__ uint8_t*>(rail_shared_fp8_l1_sf_base<Spec, ws>(buffer));

        constexpr uint32_t kBf16RowBytes = aligned(Spec::kHidden * static_cast<uint32_t>(sizeof(bfloat16_t)), 256u);
        constexpr uint32_t kQBytes = aligned(kActRowBytes, 256u);
        constexpr uint32_t kSfBytes = aligned(kSfRowBytes, 256u);
        constexpr uint32_t kQ8Bytes = aligned(Spec::kHidden, 256u);
        constexpr uint32_t kSf8Bytes = aligned(Spec::kHidden / 32u, 256u);
        // UB layout for large-batch double-buffered stages: [0 .. kBf16RowBytes) = gamma, followed by 2 stages
        constexpr uint32_t kGammaUbOff = 0u;
        constexpr uint32_t kStagesBaseOff = kBf16RowBytes;
        constexpr uint32_t kOffX = 0u;
        constexpr uint32_t kOffRes = kOffX + kBf16RowBytes;
        constexpr uint32_t kOffNorm = kOffRes + kBf16RowBytes;
        constexpr uint32_t kOffPeerX = kOffNorm + kBf16RowBytes;
        constexpr uint32_t kOffQ = kOffPeerX + kBf16RowBytes;
        constexpr uint32_t kOffSf = kOffQ + kQBytes;
        constexpr uint32_t kOffQ8 = kOffSf + kSfBytes;
        constexpr uint32_t kEntryStageBytes = kOffQ8 + (Spec::kIsActFP4 ? (kQ8Bytes + kSf8Bytes) : 0u);
        static_assert(kStagesBaseOff + 2 * kEntryStageBytes <= UBSizeBytes - 256u, "Fused Entry RMSNorm+Quant UB overflow");

        const bool has_res_in = has_rmsnorm && (rdesc.residual_in != nullptr);
        const bool write_res_out = has_res_in && (rdesc.residual_out != nullptr);
        const bool store_norm = (has_rmsnorm || has_tp2_rs) && has_gate;
        constexpr float kInvWidth = 1.0f / static_cast<float>(Spec::kHidden);

        if (has_gate && rows <= kNumAIVs) {
            // Fast 1-Row-Per-AIV Zero-GM-Reread Sublayer Path (`B <= 56`, covering `B = 1 .. 48`!):
            //   - Supports BOTH full `[Add]RMSNorm + MegaGate` (`has_rmsnorm == true`)
            //     AND pre-normalized `MegaGate` (`has_rmsnorm == false`)!
            //   - Quantized `ub_q` + `ub_sf` for `row = my_q_row` are deposited DIRECTLY into `stage 0`'s
            //     `kActOffInStage` UB slot, skipping GM reload in `t2_3`!
            constexpr uint32_t kFastPeerOff = kEntryFastUbBase + 4u * kBf16RowBytes + (Spec::kIsActFP4 ? (kQ8Bytes + kSf8Bytes) : 0u);
            constexpr uint32_t kFastScratchEnd = kFastPeerOff + kBf16RowBytes;
            static_assert(kFastScratchEnd <= UBSizeBytes - 256u, "Fast UB-resident Entry Quant UB overflow");

            auto ub_gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(kEntryFastUbBase);
            const uint32_t base_off = kEntryFastUbBase + kBf16RowBytes;
            auto ub_x = reinterpret_cast<__ubuf__ bfloat16_t*>(base_off + kOffX);
            auto ub_res = reinterpret_cast<__ubuf__ bfloat16_t*>(base_off + kOffRes);
            auto ub_norm = reinterpret_cast<__ubuf__ bfloat16_t*>(base_off + kOffNorm);
            auto ub_peer_x = reinterpret_cast<__ubuf__ bfloat16_t*>(kFastPeerOff);
            auto ub_q = reinterpret_cast<__ubuf__ uint8_t*>(kActOffInStage);
            auto ub_sf = ub_q + kActRowBytes;
            auto ub_q8 = reinterpret_cast<__ubuf__ uint8_t*>(base_off + 3u * kBf16RowBytes);
            auto ub_sf8 = ub_q8 + kQ8Bytes;

            const bool split_dual_quant = Spec::kIsActFP4 && also_shared_fp8 && (rows <= kNumAICores);
            const bool is_primary_row = early_release_aiv1_at_t2
                ? (((aiv_idx & 1u) == 0u) && ((aiv_idx >> 1u) < rows))
                : (aiv_idx < rows);
            const bool is_split_fp8_row = split_dual_quant && (
                early_release_aiv1_at_t2
                    ? (((aiv_idx & 1u) != 0u) && ((aiv_idx >> 1u) < rows))
                    : ((aiv_idx >= kNumAICores) && (aiv_idx < kNumAICores + rows)));
            const uint32_t my_q_row = early_release_aiv1_at_t2
                ? (aiv_idx >> 1u)
                : (is_primary_row ? aiv_idx : (aiv_idx - kNumAICores));

            if (has_rmsnorm) {
                if (is_primary_row || is_split_fp8_row) {
                    copy_gm_to_ub(ub_gamma, const_cast<__gm__ bfloat16_t*>(rdesc.rms_weight),
                                  1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t),
                                  asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                    asc_sync_pipe(PIPE_ALL);

                    if (!has_tp2_rs) {
                        copy_gm_to_ub(ub_x, raw_bf16 + static_cast<uint64_t>(my_q_row) * Spec::kHidden,
                                      1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t));
                    } else if (my_q_row < rs_rows) {
                        copy_gm_to_ub(ub_x, raw_bf16 + static_cast<uint64_t>(my_q_row) * Spec::kHidden,
                                      1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t));
                        copy_gm_to_ub(ub_peer_x, rs_peer_bf16 + static_cast<uint64_t>(my_q_row) * Spec::kHidden,
                                      1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t),
                                      asc_load_l2_cache_mode::NOTALLOC_CLEAN);
                    }
                    if (has_res_in) {
                        copy_gm_to_ub(ub_res, const_cast<__gm__ bfloat16_t*>(rdesc.residual_in) + static_cast<uint64_t>(my_q_row) * Spec::kHidden,
                                      1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t));
                    }
                    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID6);
                    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID6);

                    if (has_tp2_rs) {
                        if (my_q_row < rs_rows) {
                            vf_add_exit_residual_bf16(ub_x, ub_peer_x, Spec::kHidden);
                        } else {
                            vf_sub_self_zero_bf16(ub_x, Spec::kHidden);
                        }
                        asc_sync_pipe(PIPE_V);
                    }
                    vf_fused_rmsnorm_only_row(ub_x, ub_res, ub_gamma, ub_norm, Spec::kHidden, kInvWidth, rdesc.rms_eps, has_res_in);
                    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID6);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID6);

                    if (is_primary_row) {
                        if (write_res_out) {
                            copy_ub_to_gm(rdesc.residual_out + static_cast<uint64_t>(my_q_row) * Spec::kHidden,
                                          ub_res, 1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t), kRailWriteThroughShare);
                        }
                        copy_ub_to_gm(norm_dst + static_cast<uint64_t>(my_q_row) * Spec::kHidden,
                                      ub_norm, 1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t), kRailWriteThroughShare);
                    }
                }
                asc_sync_pipe(PIPE_ALL);
                asc_sync_data_barrier(DSB_DDR);
                asc_sync_inter_arrive(PIPE_MTE3, 14);
                asc_sync_inter_wait(PIPE_S, 14);
                if (aiv_idx == 0) {
                    asc_store_dev(&ctl->local_norm_done.value, epoch);
                    asc_sync_data_barrier(DSB_DDR);
                }
            } else if (has_tp2_rs) {
                if (is_primary_row || is_split_fp8_row) {
                    if (my_q_row < rs_rows) {
                        copy_gm_to_ub(ub_x, raw_bf16 + static_cast<uint64_t>(my_q_row) * Spec::kHidden,
                                      1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t));
                        copy_gm_to_ub(ub_peer_x, rs_peer_bf16 + static_cast<uint64_t>(my_q_row) * Spec::kHidden,
                                      1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t),
                                      asc_load_l2_cache_mode::NOTALLOC_CLEAN);
                    }
                    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID6);
                    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID6);
                    if (my_q_row < rs_rows)
                        vf_add_exit_residual_bf16(ub_x, ub_peer_x, Spec::kHidden);
                    else
                        vf_sub_self_zero_bf16(ub_x, Spec::kHidden);
                    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID6);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID6);
                    if (is_primary_row) {
                        copy_ub_to_gm(norm_dst + static_cast<uint64_t>(my_q_row) * Spec::kHidden,
                                      ub_x, 1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t), kRailWriteThroughShare);
                    }
                }
                asc_sync_pipe(PIPE_ALL);
                asc_sync_data_barrier(DSB_DDR);
                asc_sync_inter_arrive(PIPE_MTE3, 14);
                asc_sync_inter_wait(PIPE_S, 14);
                if (aiv_idx == 0) {
                    asc_store_dev(&ctl->local_norm_done.value, epoch);
                    asc_sync_data_barrier(DSB_DDR);
                }
            } else if (is_primary_row || is_split_fp8_row) {
                copy_gm_to_ub(ub_x, raw_bf16 + static_cast<uint64_t>(my_q_row) * Spec::kHidden,
                              1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t));
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID6);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID6);
            }

            // Now `aic_mega_gate_gemm` is running in parallel on AIC while BOTH AIV groups quantize their UB-resident row (0 GM reload!)!
            auto quant_src_ub = has_rmsnorm ? ub_norm : ub_x;
            const bool shared_needs_entry_gm = kHasShared && !(Spec::kIsActFP4 && also_shared_fp8);
            if (is_primary_row) {
                if constexpr (Spec::kIsActFP4) {
                    vf_quant_bf16_to_mxfp4_row(quant_src_ub, reinterpret_cast<__ubuf__ float4_e2m1x2_t*>(ub_q), ub_sf, Spec::kHidden);
                    if (also_shared_fp8 && !split_dual_quant) {
                        vf_quant_bf16_to_mxfp8_row(quant_src_ub, reinterpret_cast<__ubuf__ float8_e4m3_t*>(ub_q8), ub_sf8, Spec::kHidden);
                    }
                } else {
                    vf_quant_bf16_to_mxfp8_row(quant_src_ub, reinterpret_cast<__ubuf__ float8_e4m3_t*>(ub_q), ub_sf, Spec::kHidden);
                }
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID6);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID6);

                if (shared_needs_entry_gm) {
                    copy_ub_to_gm(q_dst + static_cast<uint64_t>(my_q_row) * kActRowBytes,
                                  ub_q, 1, kActRowBytes, kActRowBytes, kRailWriteThroughShare);
                    copy_ub_to_gm(sf_dst + static_cast<uint64_t>(my_q_row) * kSfRowBytes,
                                  ub_sf, 1, kSfRowBytes, kSfRowBytes, kRailWriteThroughShare);
                }
                if constexpr (Spec::kIsActFP4) {
                    if (also_shared_fp8 && !split_dual_quant) {
                        copy_ub_to_gm(sh_q8_dst + static_cast<uint64_t>(my_q_row) * Spec::kHidden,
                                      ub_q8, 1, Spec::kHidden, Spec::kHidden, kRailWriteThroughShare);
                        copy_ub_to_gm(sh_sf8_dst + static_cast<uint64_t>(my_q_row) * (Spec::kHidden / 32u),
                                      ub_sf8, 1, Spec::kHidden / 32u, Spec::kHidden / 32u, kRailWriteThroughShare);
                    }
                }
                stage0_act_preloaded = true;
            } else if (is_split_fp8_row) {
                if constexpr (Spec::kIsActFP4) {
                    vf_quant_bf16_to_mxfp8_row(quant_src_ub, reinterpret_cast<__ubuf__ float8_e4m3_t*>(ub_q8), ub_sf8, Spec::kHidden);
                    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID6);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID6);
                    copy_ub_to_gm(sh_q8_dst + static_cast<uint64_t>(my_q_row) * Spec::kHidden,
                                  ub_q8, 1, Spec::kHidden, Spec::kHidden, kRailWriteThroughShare);
                    copy_ub_to_gm(sh_sf8_dst + static_cast<uint64_t>(my_q_row) * (Spec::kHidden / 32u),
                                  ub_sf8, 1, Spec::kHidden / 32u, Spec::kHidden / 32u, kRailWriteThroughShare);
                }
            }
            asc_sync_pipe(PIPE_ALL);
            asc_sync_data_barrier(DSB_UB);
            asc_sync_data_barrier(DSB_DDR);
            if constexpr (kHasShared) {
                asc_sync_inter_arrive(PIPE_MTE3, 14);
                asc_sync_inter_wait(PIPE_S, 14);
                if (aiv_idx == 0) {
                    asc_store_dev(&ctl->local_entry_quant_done.value, epoch);
                    asc_sync_data_barrier(DSB_DDR);
                }
            }
        } else if (store_norm) {
            auto ub_gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(kGammaUbOff);
            if (has_rmsnorm && aiv_idx < rows) {
                copy_gm_to_ub(ub_gamma, const_cast<__gm__ bfloat16_t*>(rdesc.rms_weight),
                              1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t),
                              asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                asc_sync_pipe(PIPE_ALL);
            }
            // Large-Batch Overlapped Sublayer Path (`rows > 56`, e.g. `B = 64, 72, 96`):
            //   Step A: Double-buffered `[Add]RMSNorm` -> signal `local_norm_done` IMMEDIATELY!
            //   Step B: Double-buffered `MXQuant` from L2 `norm_dst` IN PARALLEL with `aic_mega_gate_gemm`!
            constexpr PipeEvent<PIPE_MTE2, PIPE_V> kEqLoadDone{6};
            constexpr PipeEvent<PIPE_V, PIPE_MTE3> kEqQuantDone{6};
            constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kEqStoreDone{6};
            set_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
            uint32_t eq_step = 0;

            for (uint32_t row = aiv_idx; row < rows; row += kNumAIVs) {
                const uint32_t stage = (eq_step++) & 1u;
                const uint32_t base_off = kStagesBaseOff + stage * kEntryStageBytes;
                auto ub_x = reinterpret_cast<__ubuf__ bfloat16_t*>(base_off + kOffX);
                auto ub_res = reinterpret_cast<__ubuf__ bfloat16_t*>(base_off + kOffRes);
                auto ub_norm = reinterpret_cast<__ubuf__ bfloat16_t*>(base_off + kOffNorm);
                auto ub_peer_x = reinterpret_cast<__ubuf__ bfloat16_t*>(base_off + kOffPeerX);

                wait<PIPE_MTE3, PIPE_MTE2>(kEqStoreDone, stage);
                if (!has_tp2_rs) {
                    copy_gm_to_ub(ub_x, raw_bf16 + static_cast<uint64_t>(row) * Spec::kHidden,
                                  1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t));
                } else if (row < rs_rows) {
                    copy_gm_to_ub(ub_x, raw_bf16 + static_cast<uint64_t>(row) * Spec::kHidden,
                                  1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t));
                    copy_gm_to_ub(ub_peer_x, rs_peer_bf16 + static_cast<uint64_t>(row) * Spec::kHidden,
                                  1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t),
                                  asc_load_l2_cache_mode::NOTALLOC_CLEAN);
                }
                if (has_res_in) {
                    copy_gm_to_ub(ub_res, const_cast<__gm__ bfloat16_t*>(rdesc.residual_in) + static_cast<uint64_t>(row) * Spec::kHidden,
                                  1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t));
                }
                notify<PIPE_MTE2, PIPE_V>(kEqLoadDone, stage);

                wait<PIPE_MTE2, PIPE_V>(kEqLoadDone, stage);
                if (has_tp2_rs) {
                    if (row < rs_rows)
                        vf_add_exit_residual_bf16(ub_x, ub_peer_x, Spec::kHidden);
                    else
                        vf_sub_self_zero_bf16(ub_x, Spec::kHidden);
                    asc_sync_pipe(PIPE_V);
                }
                if (has_rmsnorm) {
                    vf_fused_rmsnorm_only_row(ub_x, ub_res, ub_gamma, ub_norm, Spec::kHidden, kInvWidth, rdesc.rms_eps, has_res_in);
                }
                notify<PIPE_V, PIPE_MTE3>(kEqQuantDone, stage);

                wait<PIPE_V, PIPE_MTE3>(kEqQuantDone, stage);
                if (write_res_out) {
                    copy_ub_to_gm(rdesc.residual_out + static_cast<uint64_t>(row) * Spec::kHidden,
                                  ub_res, 1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t), kRailWriteThroughShare);
                }
                copy_ub_to_gm(norm_dst + static_cast<uint64_t>(row) * Spec::kHidden,
                              has_rmsnorm ? ub_norm : ub_x, 1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t), kRailWriteThroughShare);
                notify<PIPE_MTE3, PIPE_MTE2>(kEqStoreDone, stage);
            }
            wait_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
            asc_sync_pipe(PIPE_ALL);
            asc_sync_data_barrier(DSB_DDR);
            asc_sync_inter_arrive(PIPE_MTE3, 14);
            asc_sync_inter_wait(PIPE_S, 14);
            if (aiv_idx == 0) {
                asc_store_dev(&ctl->local_norm_done.value, epoch);
                asc_sync_data_barrier(DSB_DDR);
            }

            set_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
            eq_step = 0;
            if (Spec::kIsActFP4 && also_shared_fp8) {
                // Round-21 High-Batch (`B = 64`): stripe `2 * rows` single-quantization tasks (`MXFP4` || `MXFP8`)
                // evenly across all 56 AIVs (cutting max quants/AIV from 4 -> 3 and waking `SharedLinear1` earlier!).
                const uint32_t total_qtasks = 2u * rows;
                for (uint32_t qtask = aiv_idx; qtask < total_qtasks; qtask += kNumAIVs) {
                    const uint32_t row = qtask >> 1u;
                    const bool do_fp8 = (qtask & 1u) != 0u;
                    const uint32_t stage = (eq_step++) & 1u;
                    const uint32_t base_off = kStagesBaseOff + stage * kEntryStageBytes;
                    auto ub_norm = reinterpret_cast<__ubuf__ bfloat16_t*>(base_off + kOffNorm);
                    auto ub_q = reinterpret_cast<__ubuf__ uint8_t*>(base_off + kOffQ);
                    auto ub_sf = reinterpret_cast<__ubuf__ uint8_t*>(base_off + kOffSf);
                    auto ub_q8 = reinterpret_cast<__ubuf__ uint8_t*>(base_off + kOffQ8);
                    auto ub_sf8 = ub_q8 + kQ8Bytes;

                    wait<PIPE_MTE3, PIPE_MTE2>(kEqStoreDone, stage);
                    copy_gm_to_ub(ub_norm, norm_dst + static_cast<uint64_t>(row) * Spec::kHidden,
                                  1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t),
                                  asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                    notify<PIPE_MTE2, PIPE_V>(kEqLoadDone, stage);

                    wait<PIPE_MTE2, PIPE_V>(kEqLoadDone, stage);
                    if constexpr (Spec::kIsActFP4) {
                        if (!do_fp8) {
                            vf_quant_bf16_to_mxfp4_row(ub_norm, reinterpret_cast<__ubuf__ float4_e2m1x2_t*>(ub_q), ub_sf, Spec::kHidden);
                        } else {
                            vf_quant_bf16_to_mxfp8_row(ub_norm, reinterpret_cast<__ubuf__ float8_e4m3_t*>(ub_q8), ub_sf8, Spec::kHidden);
                        }
                    }
                    notify<PIPE_V, PIPE_MTE3>(kEqQuantDone, stage);

                    wait<PIPE_V, PIPE_MTE3>(kEqQuantDone, stage);
                    if (!do_fp8) {
                        copy_ub_to_gm(q_dst + static_cast<uint64_t>(row) * kActRowBytes,
                                      ub_q, 1, kActRowBytes, kActRowBytes, kRailWriteThroughShare);
                        copy_ub_to_gm(sf_dst + static_cast<uint64_t>(row) * kSfRowBytes,
                                      ub_sf, 1, kSfRowBytes, kSfRowBytes, kRailWriteThroughShare);
                    } else {
                        copy_ub_to_gm(sh_q8_dst + static_cast<uint64_t>(row) * Spec::kHidden,
                                      ub_q8, 1, Spec::kHidden, Spec::kHidden, kRailWriteThroughShare);
                        copy_ub_to_gm(sh_sf8_dst + static_cast<uint64_t>(row) * (Spec::kHidden / 32u),
                                      ub_sf8, 1, Spec::kHidden / 32u, Spec::kHidden / 32u, kRailWriteThroughShare);
                    }
                    notify<PIPE_MTE3, PIPE_MTE2>(kEqStoreDone, stage);
                }
            } else {
                for (uint32_t row = aiv_idx; row < rows; row += kNumAIVs) {
                    const uint32_t stage = (eq_step++) & 1u;
                    const uint32_t base_off = kStagesBaseOff + stage * kEntryStageBytes;
                    auto ub_norm = reinterpret_cast<__ubuf__ bfloat16_t*>(base_off + kOffNorm);
                    auto ub_q = reinterpret_cast<__ubuf__ uint8_t*>(base_off + kOffQ);
                    auto ub_sf = reinterpret_cast<__ubuf__ uint8_t*>(base_off + kOffSf);

                    wait<PIPE_MTE3, PIPE_MTE2>(kEqStoreDone, stage);
                    copy_gm_to_ub(ub_norm, norm_dst + static_cast<uint64_t>(row) * Spec::kHidden,
                                  1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t),
                                  asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                    notify<PIPE_MTE2, PIPE_V>(kEqLoadDone, stage);

                    wait<PIPE_MTE2, PIPE_V>(kEqLoadDone, stage);
                    if constexpr (Spec::kIsActFP4) {
                        vf_quant_bf16_to_mxfp4_row(ub_norm, reinterpret_cast<__ubuf__ float4_e2m1x2_t*>(ub_q), ub_sf, Spec::kHidden);
                    } else {
                        vf_quant_bf16_to_mxfp8_row(ub_norm, reinterpret_cast<__ubuf__ float8_e4m3_t*>(ub_q), ub_sf, Spec::kHidden);
                    }
                    notify<PIPE_V, PIPE_MTE3>(kEqQuantDone, stage);

                    wait<PIPE_V, PIPE_MTE3>(kEqQuantDone, stage);
                    copy_ub_to_gm(q_dst + static_cast<uint64_t>(row) * kActRowBytes,
                                  ub_q, 1, kActRowBytes, kActRowBytes, kRailWriteThroughShare);
                    copy_ub_to_gm(sf_dst + static_cast<uint64_t>(row) * kSfRowBytes,
                                  ub_sf, 1, kSfRowBytes, kSfRowBytes, kRailWriteThroughShare);
                    notify<PIPE_MTE3, PIPE_MTE2>(kEqStoreDone, stage);
                }
            }
            wait_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
            asc_sync_pipe(PIPE_ALL);
            asc_sync_data_barrier(DSB_DDR);
            if constexpr (kHasShared) {
                asc_sync_inter_arrive(PIPE_MTE3, 14);
                asc_sync_inter_wait(PIPE_S, 14);
                if (aiv_idx == 0) {
                    asc_store_dev(&ctl->local_entry_quant_done.value, epoch);
                    asc_sync_data_barrier(DSB_DDR);
                }
            }
        } else {
            auto ub_gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(kGammaUbOff);
            if (has_rmsnorm && aiv_idx < rows) {
                copy_gm_to_ub(ub_gamma, const_cast<__gm__ bfloat16_t*>(rdesc.rms_weight),
                              1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t),
                              asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                asc_sync_pipe(PIPE_ALL);
            }
            constexpr PipeEvent<PIPE_MTE2, PIPE_V> kEqLoadDone{6};
            constexpr PipeEvent<PIPE_V, PIPE_MTE3> kEqQuantDone{6};
            constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kEqStoreDone{6};
            set_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
            uint32_t eq_step = 0;

            for (uint32_t row = aiv_idx; row < rows; row += kNumAIVs) {
                const uint32_t stage = (eq_step++) & 1u;
                const uint32_t base_off = kStagesBaseOff + stage * kEntryStageBytes;
                auto ub_x = reinterpret_cast<__ubuf__ bfloat16_t*>(base_off + kOffX);
                auto ub_res = reinterpret_cast<__ubuf__ bfloat16_t*>(base_off + kOffRes);
                auto ub_norm = reinterpret_cast<__ubuf__ bfloat16_t*>(base_off + kOffNorm);
                auto ub_peer_x = reinterpret_cast<__ubuf__ bfloat16_t*>(base_off + kOffPeerX);
                auto ub_q = reinterpret_cast<__ubuf__ uint8_t*>(base_off + kOffQ);
                auto ub_sf = reinterpret_cast<__ubuf__ uint8_t*>(base_off + kOffSf);
                auto ub_q8 = reinterpret_cast<__ubuf__ uint8_t*>(base_off + kOffQ8);
                auto ub_sf8 = ub_q8 + kQ8Bytes;

                wait<PIPE_MTE3, PIPE_MTE2>(kEqStoreDone, stage);
                if (!has_tp2_rs) {
                    copy_gm_to_ub(ub_x, raw_bf16 + static_cast<uint64_t>(row) * Spec::kHidden,
                                  1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t));
                } else if (row < rs_rows) {
                    copy_gm_to_ub(ub_x, raw_bf16 + static_cast<uint64_t>(row) * Spec::kHidden,
                                  1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t));
                    copy_gm_to_ub(ub_peer_x, rs_peer_bf16 + static_cast<uint64_t>(row) * Spec::kHidden,
                                  1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t),
                                  asc_load_l2_cache_mode::NOTALLOC_CLEAN);
                }
                if (has_res_in) {
                    copy_gm_to_ub(ub_res, const_cast<__gm__ bfloat16_t*>(rdesc.residual_in) + static_cast<uint64_t>(row) * Spec::kHidden,
                                  1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t));
                }
                notify<PIPE_MTE2, PIPE_V>(kEqLoadDone, stage);

                wait<PIPE_MTE2, PIPE_V>(kEqLoadDone, stage);
                if (has_tp2_rs) {
                    if (row < rs_rows)
                        vf_add_exit_residual_bf16(ub_x, ub_peer_x, Spec::kHidden);
                    else
                        vf_sub_self_zero_bf16(ub_x, Spec::kHidden);
                    asc_sync_pipe(PIPE_V);
                }
                auto quant_src_ub = ub_x;
                if (has_rmsnorm) {
                    vf_fused_rmsnorm_only_row(ub_x, ub_res, ub_gamma, ub_norm, Spec::kHidden, kInvWidth, rdesc.rms_eps, has_res_in);
                    quant_src_ub = ub_norm;
                }
                if constexpr (Spec::kIsActFP4) {
                    vf_quant_bf16_to_mxfp4_row(quant_src_ub, reinterpret_cast<__ubuf__ float4_e2m1x2_t*>(ub_q), ub_sf, Spec::kHidden);
                    if (also_shared_fp8) {
                        vf_quant_bf16_to_mxfp8_row(quant_src_ub, reinterpret_cast<__ubuf__ float8_e4m3_t*>(ub_q8), ub_sf8, Spec::kHidden);
                    }
                } else {
                    vf_quant_bf16_to_mxfp8_row(quant_src_ub, reinterpret_cast<__ubuf__ float8_e4m3_t*>(ub_q), ub_sf, Spec::kHidden);
                }
                notify<PIPE_V, PIPE_MTE3>(kEqQuantDone, stage);

                wait<PIPE_V, PIPE_MTE3>(kEqQuantDone, stage);
                if (write_res_out) {
                    copy_ub_to_gm(rdesc.residual_out + static_cast<uint64_t>(row) * Spec::kHidden,
                                  ub_res, 1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t), kRailWriteThroughShare);
                }
                if (store_norm) {
                    copy_ub_to_gm(norm_dst + static_cast<uint64_t>(row) * Spec::kHidden,
                                  ub_norm, 1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t), kRailWriteThroughShare);
                }
                copy_ub_to_gm(q_dst + static_cast<uint64_t>(row) * kActRowBytes,
                              ub_q, 1, kActRowBytes, kActRowBytes, kRailWriteThroughShare);
                copy_ub_to_gm(sf_dst + static_cast<uint64_t>(row) * kSfRowBytes,
                              ub_sf, 1, kSfRowBytes, kSfRowBytes, kRailWriteThroughShare);
                if constexpr (Spec::kIsActFP4) {
                    if (also_shared_fp8) {
                        copy_ub_to_gm(sh_q8_dst + static_cast<uint64_t>(row) * Spec::kHidden,
                                      ub_q8, 1, Spec::kHidden, Spec::kHidden, kRailWriteThroughShare);
                        copy_ub_to_gm(sh_sf8_dst + static_cast<uint64_t>(row) * (Spec::kHidden / 32u),
                                      ub_sf8, 1, Spec::kHidden / 32u, Spec::kHidden / 32u, kRailWriteThroughShare);
                    }
                }
                notify<PIPE_MTE3, PIPE_MTE2>(kEqStoreDone, stage);
            }
            wait_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
            asc_sync_pipe(PIPE_ALL);
            asc_sync_data_barrier(DSB_DDR);
            if (kHasShared || store_norm) {
                asc_sync_inter_arrive(PIPE_MTE3, 14);
                asc_sync_inter_wait(PIPE_S, 14);
                if (aiv_idx == 0) {
                    if (store_norm)
                        asc_store_dev(&ctl->local_norm_done.value, epoch);
                    if constexpr (kHasShared)
                        asc_store_dev(&ctl->local_entry_quant_done.value, epoch);
                    asc_sync_data_barrier(DSB_DDR);
                }
            }
        }
    }
    if (aiv_idx == 0)
        rail_record_cycle_probe<ws, 2>(buffer);

    // For `rows <= 28` (`B = 1..24`), release ALL 28 `AIV1` cores RIGHT AT `t2` (~t=10 us!) so `SharedLinear1` + `SharedLinear2`
    // (`28.9 MiB` HBM3!) execute IMMEDIATELY during `t2_3` (`vf_mega_gate` + inline PCIe push) instead of colliding with `t4_5 + t5_6`!
    if (early_release_aiv1_at_t2 && ((aiv_idx & 1u) != 0u))
        return rows;

    const uint32_t push_worker_idx = early_release_aiv1_at_t2 ? (aiv_idx >> 1u) : aiv_idx;
    const uint32_t push_num_workers = early_release_aiv1_at_t2 ? kNumAICores : kNumAIVs;

    // -------------------------------------------------------------------------
    // 2. Prefetch `gate_bias` WHILE Cube executes `aic_mega_gate_gemm`, then wait on `local_gate_aic_done`
    // -------------------------------------------------------------------------
    auto ub_gate_bias   = reinterpret_cast<__ubuf__ float*>(kGateUbBase + 0u * kGateVecBytes);
    auto ub_gate_logits = reinterpret_cast<__ubuf__ float*>(kGateUbBase + 1u * kGateVecBytes);
    auto ub_gate_scores = reinterpret_cast<__ubuf__ float*>(kGateUbBase + 2u * kGateVecBytes);
    auto ub_gate_biased = reinterpret_cast<__ubuf__ float*>(kGateUbBase + 3u * kGateVecBytes);
    auto ub_gate_topids = reinterpret_cast<__ubuf__ int32_t*>(kGateUbBase + 4u * kGateVecBytes);
    const bool has_gate_bias = has_gate && (rdesc.gate_bias != nullptr);

    if (has_gate_bias && push_worker_idx < rows) {
        copy_gm_to_ub(ub_gate_bias, const_cast<__gm__ float*>(rdesc.gate_bias),
                      1, kLogicalExperts, kLogicalExperts * sizeof(float),
                      asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        asc_sync_pipe(PIPE_ALL);
    }

    constexpr uint32_t kTotalGateTiles = kLogicalExperts / 16u;
    constexpr uint32_t kActiveGateCores = (kTotalGateTiles < kNumAICores) ? kTotalGateTiles : kNumAICores;
    static_assert(kActiveGateCores >= Spec::kNumDomains, "MegaGate active cores must cover all domain credit checks");
    if (has_gate) {
        if (push_worker_idx < kActiveGateCores) {
            comm::wait_until([&]() __aicore__ {
                return asc_load_dev(&ctl->local_gate_aic_done[push_worker_idx].value) >= epoch;
            }, [&]() __aicore__ { comm::print_local_timeout(my_domain); });
            // Deferred `credit_ack` check (hidden completely behind ~15-20 us of local `[Add]RMSNorm + MXQuant + MegaGate`!)
            if constexpr (Spec::kNumDomains > 1) {
                if (epoch > 1ull && push_worker_idx < Spec::kNumDomains && push_worker_idx != my_domain) {
                    rail_wait_pcie_ge(&ctl->credit_ack[push_worker_idx].value, epoch - 1ull, my_domain);
                }
            }
            if (early_release_aiv1_at_t2)
                asc_atomic_add(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_gate_ready_cnt.value), 1u);
        }
        if (early_release_aiv1_at_t2) {
            comm::wait_until([&]() __aicore__ {
                return asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_gate_ready_cnt.value)) >= kActiveGateCores;
            }, [&]() __aicore__ { comm::print_local_timeout(my_domain); });
        } else {
            asc_sync_inter_arrive(PIPE_MTE3, 14);
            asc_sync_inter_wait(PIPE_S, 14);
        }
        asc_sync_data_barrier(DSB_DDR);
    }

    auto raw_bf16_src = reinterpret_cast<__gm__ bfloat16_t*>(rdesc.raw_x_addr);
    auto x_quant = rdesc.x_quant;
    auto sf_quant = rdesc.sf_quant;
    auto ids = rdesc.ids;
    auto gates = rdesc.gates;
    auto mirror_lut = rdesc.mirror_lut;
    auto gate_logits_gm = rail_gate_logits_base<Spec, ws>(buffer);

    // -------------------------------------------------------------------------
    // 3. Inline Router Top-K (if `has_gate`) + Coalesced Sparse Push (`t2_t3`)
    // -------------------------------------------------------------------------

    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kMetaActLoadDone{4};
    constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kMetaActStoreDone{4};
    constexpr PipeEvent<PIPE_MTE3, PIPE_S>    kMetaIdsDone{6};
    set_flags<PIPE_MTE3, PIPE_MTE2, 2, 4>();
    set_flags<PIPE_MTE3, PIPE_S, 2, 6>();

    constexpr uint32_t kAllDomainsMask = (1u << Spec::kNumDomains) - 1u;
    uint32_t row_step = 0u;

    for (uint32_t row = push_worker_idx; row < rows; row += push_num_workers) {
        const uint32_t stage = (row_step++) & 1u;
        const uint32_t stage_off = stage * kMetaStageBytes;
        auto ub_ids_base = reinterpret_cast<__ubuf__ int64_t*>(stage_off);
        auto ub_w_base = reinterpret_cast<__ubuf__ uint32_t*>(stage_off + kAllIdsBytes);
        auto ub_act = reinterpret_cast<__ubuf__ uint8_t*>(stage_off + kActOffInStage);
        auto ub_raw_bf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_off + kRawBf16OffInStage);
        const bool row_act_already_in_ub = stage0_act_preloaded && (stage == 0u);

        // Prefetch `x_quant + sf_quant` on PIPE_MTE2 BEFORE `vf_mega_gate` (`PIPE_V`) & Top-K packing (`PIPE_S`)!
        wait<PIPE_MTE3, PIPE_MTE2>(kMetaActStoreDone, stage);
        if (!row_act_already_in_ub && !inline_quant_in_push) {
            copy_gm_to_ub(ub_act, x_quant + static_cast<uint64_t>(row) * kActRowBytes, 1, kActRowBytes, kActRowBytes);
            copy_gm_to_ub(ub_act + kActRowBytes, sf_quant + static_cast<uint64_t>(row) * kSfRowBytes, 1, kSfRowBytes, kSfRowBytes);
            notify<PIPE_MTE2, PIPE_MTE3>(kMetaActLoadDone, stage);
        }

        int32_t row_raw_ids[Spec::kTopK];
        uint32_t w_bits[Spec::kTopK];
        const bool row_is_active = (rdesc.active_mask == nullptr) || (asc_load_dev(rdesc.active_mask + row) != 0u);

        if (!row_is_active) {
            #pragma unroll
            for (uint32_t k = 0; k < kTopK; ++k) {
                row_raw_ids[k] = -1;
                w_bits[k] = 0u;
                if (has_gate && rdesc.export_routes) {
                    if (ids != nullptr)
                        asc_store_dev(ids + row * kTopK + k, -1);
                    if (gates != nullptr)
                        asc_store_dev(gates + row * kTopK + k, 0u);
                }
            }
        } else if (has_gate) {
            // Load [1, kLogicalExperts] FP32 logits from L2, score & select exact Top-K in 0-spill 256B SIMD!
            copy_gm_to_ub(ub_gate_logits, gate_logits_gm + static_cast<uint64_t>(row) * kGateStride,
                          1, kLogicalExperts, kLogicalExperts * sizeof(float),
                          asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);

            vf_mega_gate_scores_only<kLogicalExperts>(
                ub_gate_logits, ub_gate_bias, ub_gate_scores, ub_gate_biased,
                kLogicalExperts, rdesc.scoring_mode, has_gate_bias);
            asc_sync_pipe(PIPE_V);
            vf_mega_gate_topk_only<kGateStride>(ub_gate_biased, ub_gate_topids, kTopK);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID2);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID2);

            float raw_w[Spec::kTopK];
            float sum_w = 0.0f;
            #pragma unroll
            for (uint32_t k = 0; k < kTopK; ++k) {
                const int32_t eid = ub_gate_topids[k];
                row_raw_ids[k] = eid;
                const float sc = (eid >= 0 && static_cast<uint32_t>(eid) < kLogicalExperts) ? ub_gate_scores[eid] : 0.0f;
                raw_w[k] = sc;
                sum_w += sc;
            }
            const float inv_norm = rdesc.gate_renorm
                ? (rdesc.routed_scaling_factor / (sum_w > 1.17549435e-38f ? sum_w : 1.17549435e-38f))
                : rdesc.routed_scaling_factor;
            #pragma unroll
            for (uint32_t k = 0; k < kTopK; ++k) {
                const float fw = (row_raw_ids[k] >= 0) ? (raw_w[k] * inv_norm) : 0.0f;
                w_bits[k] = __builtin_bit_cast(uint32_t, fw);
                if (rdesc.export_routes) {
                    if (ids != nullptr)
                        asc_store_dev(ids + row * kTopK + k, row_raw_ids[k]);
                    if (gates != nullptr)
                        asc_store_dev(gates + row * kTopK + k, w_bits[k]);
                }
            }
        } else {
            for (uint32_t k = 0; k < kTopK; ++k) {
                const int32_t raw_id = asc_load_dev(ids + row * kTopK + k);
                row_raw_ids[k] = raw_id;
                uint32_t wb = (raw_id >= 0) ? asc_load_dev(gates + row * kTopK + k) : 0u;
                if (raw_id >= 0 && rdesc.routed_scaling_factor != 1.0f) {
                    const float fw = __builtin_bit_cast(float, wb) * rdesc.routed_scaling_factor;
                    wb = __builtin_bit_cast(uint32_t, fw);
                }
                w_bits[k] = wb;
            }
        }

        uint32_t remapped[Spec::kTopK];
        uint32_t dom_hit_mask = 0;
        uint32_t dom_all_mirrored = kAllDomainsMask;

        for (uint32_t k = 0; k < kTopK; ++k) {
            const int32_t raw_id = row_raw_ids[k];
            if (raw_id >= 0 && static_cast<uint32_t>(raw_id) < kLogicalExperts) {
                const uint32_t eid = rail_remap_expert<kLogicalExperts>(rdesc, static_cast<uint32_t>(raw_id), row);
                remapped[k] = eid;
                const uint32_t d = eid / kDomainExperts;
                dom_hit_mask |= (1u << d);
                if (d != my_domain) {
                    if (mirror_lut == nullptr || asc_load_dev(mirror_lut + eid) < 0)
                        dom_all_mirrored &= ~(1u << d);
                }
            } else {
                remapped[k] = ~uint32_t{0};
            }
        }

        const uint32_t mirror_mask = (mirror_lut != nullptr)
            ? (dom_hit_mask & dom_all_mirrored & ~(1u << my_domain))
            : 0u;
        const uint32_t remote_send_mask = dom_hit_mask & ~(1u << my_domain) & ~mirror_mask;
        const bool local_active = (((dom_hit_mask & (1u << my_domain)) != 0u) || (mirror_mask != 0u));

        asc_store_dev(&ctl->local_row_masks[row], dom_hit_mask | (mirror_mask << 8));

        const uint32_t active_dest_mask = (local_active ? (1u << my_domain) : 0u) | remote_send_mask;
        if (active_dest_mask == 0u) {
            if (!row_act_already_in_ub && !inline_quant_in_push)
                wait<PIPE_MTE2, PIPE_MTE3>(kMetaActLoadDone, stage);
            notify<PIPE_MTE3, PIPE_MTE2>(kMetaActStoreDone, stage);
            continue;
        }

        if (inline_quant_in_push) {
            copy_gm_to_ub(ub_raw_bf16, raw_bf16_src + static_cast<uint64_t>(row) * Spec::kHidden,
                          1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t));
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(stage));
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(stage));
            if constexpr (Spec::kIsActFP4) {
                vf_quant_bf16_to_mxfp4_row(
                    ub_raw_bf16, reinterpret_cast<__ubuf__ float4_e2m1x2_t*>(ub_act),
                    ub_act + kActRowBytes, Spec::kHidden);
            } else {
                vf_quant_bf16_to_mxfp8_row(
                    ub_raw_bf16, reinterpret_cast<__ubuf__ float8_e4m3_t*>(ub_act),
                    ub_act + kActRowBytes, Spec::kHidden);
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(stage));
        }

        wait<PIPE_MTE3, PIPE_S>(kMetaIdsDone, stage);
        for (uint32_t dest = 0; dest < Spec::kNumDomains; ++dest) {
            if (!(active_dest_mask & (1u << dest)))
                continue;
            const bool is_local = (dest == my_domain);
            auto ub_ids = ub_ids_base + dest * 16u;
            auto ub_weights = ub_w_base + dest * 16u;
            for (uint32_t k = 0; k < kTopK; ++k) {
                const uint32_t eid = remapped[k];
                bool take = false;
                uint32_t local_eid = 0;
                if (eid < Spec::kPhysicalExperts) {
                    const uint32_t d = eid / kDomainExperts;
                    if (is_local && d == my_domain) {
                        take = true;
                        local_eid = eid % kDomainExperts;
                    } else if (is_local && ((mirror_mask & (1u << d)) != 0)) {
                        take = true;
                        local_eid = static_cast<uint32_t>(asc_load_dev(mirror_lut + eid));
                    } else if (!is_local && d == dest) {
                        take = true;
                        local_eid = eid % kDomainExperts;
                    }
                }
                ub_ids[k] = take ? static_cast<int64_t>(local_eid) : int64_t{-1};
                ub_weights[k] = take ? w_bits[k] : 0u;
            }
        }
        asc_sync_data_barrier(DSB_UB);

        if (inline_quant_in_push) {
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(stage));
        } else if (!row_act_already_in_ub) {
            wait<PIPE_MTE2, PIPE_MTE3>(kMetaActLoadDone, stage);
        }

        const uint32_t index = my_domain * kMaxRows + row;
        // Coalesced Latin-square ring push: remote peers FIRST (1-to-1 bijection across all 4 domains!),
        // local `my_domain` LAST (overlapping local HBM writes with in-flight remote PCIe MWr drain!).
        for (uint32_t d_ord = 0; d_ord < Spec::kNumDomains; ++d_ord) {
            const uint32_t dest = (my_domain + 1u + d_ord) % Spec::kNumDomains;
            if (!(active_dest_mask & (1u << dest)))
                continue;
            const bool is_local = (dest == my_domain);
            const auto st_act_mode = is_local ? kRailWriteThroughShare : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
            const auto st_idx_mode = (is_local && Spec::kIsIdxSectorAligned) ? kRailWriteThroughShare : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
            const auto st_w_mode   = (is_local && Spec::kIsWeightsSectorAligned) ? kRailWriteThroughShare : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
            const auto st_sf_mode  = (is_local && Spec::kIsSfSectorAligned) ? kRailWriteThroughShare : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
            auto peer = rdesc.peer_ptrs[dest];
            auto ub_ids = ub_ids_base + dest * 16u;
            auto ub_weights = ub_w_base + dest * 16u;

            copy_ub_to_gm(ws.input.topk_idx.template get_ptr<uint32_t>(peer, index * kTopK),
                          reinterpret_cast<__ubuf__ uint32_t*>(ub_ids), 1, 2 * kTopK, kTopK * sizeof(int64_t), st_idx_mode);
            copy_ub_to_gm(ws.input.topk_weights.template get_ptr<uint32_t>(peer, index * kTopK),
                          ub_weights, 1, kTopK, kTopK * sizeof(uint32_t), st_w_mode);
            copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(ws.input.acts.data.get_ptr(peer, static_cast<uint64_t>(index) * kActRowBytes)),
                          ub_act, 1, kActRowBytes, kActRowBytes, st_act_mode);
            copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(ws.input.acts.sf.get_ptr(peer, static_cast<uint64_t>(index) * kSfPairs)),
                          ub_act + kActRowBytes, 1, kSfRowBytes, kSfRowBytes, st_sf_mode);
        }
        notify<PIPE_MTE3, PIPE_S>(kMetaIdsDone, stage);
        notify<PIPE_MTE3, PIPE_MTE2>(kMetaActStoreDone, stage);
    }

    wait_flags<PIPE_MTE3, PIPE_MTE2, 2, 4>();
    wait_flags<PIPE_MTE3, PIPE_S, 2, 6>();
    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
    if (early_release_aiv1_at_t2) {
        asc_atomic_add(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_t3_aiv0_cnt.value), 1u);
        comm::wait_until([&]() __aicore__ {
            return asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_t3_aiv0_cnt.value)) >= kNumAICores;
        }, [&]() __aicore__ { comm::print_local_timeout(my_domain); });
        asc_sync_data_barrier(DSB_DDR);
    } else {
        asc_sync_inter_arrive(PIPE_MTE3, 14);
        asc_sync_inter_wait(PIPE_S, 14);
    }

    if (aiv_idx == 0)
        rail_record_cycle_probe<ws, 3>(buffer);

    if ((aiv_idx & 1u) != 0u)
        return rows;

    // 4 `AIV0` cores (`subblock_idx == 0`, `core_idx = 0..3`) build bitmaps, flush the 3 remote PCIe peers ONCE,
    // and publish `meta_inbox[my_domain]` via two-beat uncached `PIPE_MTE3` `NOTALLOC_CLEAN`!
    const uint32_t core_idx = aiv_idx >> 1u;
    if (core_idx < Spec::kNumDomains) {
        const uint32_t dest = core_idx;
        const bool is_local = (dest == my_domain);
        auto ub_masks = reinterpret_cast<__ubuf__ uint32_t*>(0);
        const uint32_t mask_bytes = aligned(rows * static_cast<uint32_t>(sizeof(uint32_t)), 32u);
        copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_masks),
                      reinterpret_cast<__gm__ uint8_t*>(&ctl->local_row_masks[0]),
                      1, mask_bytes, mask_bytes, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        asc_sync_pipe(PIPE_ALL);

        uint64_t bm_lo = 0, bm_hi = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t rm = ub_masks[r];
            const uint32_t hit = rm & 0xffu;
            const uint32_t mir = (rm >> 8) & 0xffu;
            const bool active = is_local
                ? (((hit & (1u << my_domain)) != 0) || (mir != 0))
                : (((hit & (1u << dest)) != 0) && ((mir & (1u << dest)) == 0));
            if (active) {
                if (r < 64) bm_lo |= (1ull << r);
                else bm_hi |= (1ull << (r - 64));
            }
        }
        if (is_local) {
            asc_store_dev(&ctl->cached_meta[my_domain].bitmap_lo, bm_lo);
            asc_store_dev(&ctl->cached_meta[my_domain].bitmap_hi, bm_hi);
            asc_store_dev(&ctl->cached_meta[my_domain].num_rows, rows);
            asc_sync_data_barrier(DSB_DDR);
        } else {
            auto peer = rdesc.peer_ptrs[dest];
            rail_flush_one_peer<ws>(peer);
            rail_store_remote_meta_uncached(&rail_ctl<ws>(peer)->meta_inbox[my_domain], bm_lo, bm_hi, rows, epoch);
        }
    }

    if (core_idx == 0)
        rail_record_cycle_probe<ws, 4>(buffer);
    return rows;
}

// `AIV0`-only (`subblock_idx == 0`, `core_idx = 0..27`) parallel cross-PCIe `meta_inbox` wait (`core_idx = 0..3`)
// || intra-island UB4 4-rank atomic barrier (`core_idx == 4`), while `AIV1` + `AIC` execute `SharedExpert` in parallel!
template <typename Spec, const auto& ws>
__aicore__ inline void rail_aiv0_wait_meta_and_ub_barrier(__gm__ uint8_t* buffer,
                                                          const layout::SymBuffer<>& sym_buffer,
                                                          const RailDesc& rdesc,
                                                          uint32_t core_idx,
                                                          uint64_t epoch) {
    constexpr auto& config = ws.config;
    auto ctl = rail_ctl<ws>(buffer);
    const uint32_t my_domain = rdesc.my_domain;

    if (core_idx < Spec::kNumDomains) {
        if (core_idx != my_domain) {
#ifdef __CCE__
            asc_set_scalar_cache_mode(asc_load_l2_cache_mode::NOTALLOC_CLEAN);
#endif
            comm::wait_until([&]() __aicore__ {
                return asc_load_dev(&ctl->meta_inbox[core_idx].epoch) >= epoch;
            }, [&]() __aicore__ { comm::print_local_timeout(my_domain); });
            const uint64_t bm_lo = asc_load_dev(&ctl->meta_inbox[core_idx].bitmap_lo);
            const uint64_t bm_hi = asc_load_dev(&ctl->meta_inbox[core_idx].bitmap_hi);
            const uint32_t nr = asc_load_dev(&ctl->meta_inbox[core_idx].num_rows);
#ifdef __CCE__
            asc_set_scalar_cache_mode(asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
#endif
            asc_store_dev(&ctl->cached_meta[core_idx].bitmap_lo, bm_lo);
            asc_store_dev(&ctl->cached_meta[core_idx].bitmap_hi, bm_hi);
            asc_store_dev(&ctl->cached_meta[core_idx].num_rows, nr);
            asc_sync_data_barrier(DSB_DDR);
        }
        asc_atomic_add(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_meta_ready_cnt.value), 1u);
    } else if (core_idx >= 4u && core_idx < 4u + config.num_ranks) {
        const uint32_t ub_peer = core_idx - 4u;
        const uint32_t my_ub_rank = sym_buffer.rank_idx;
        if (ub_peer != my_ub_rank) {
            auto peer_ub = sym_buffer.map(buffer, ub_peer);
            rail_store_remote_cl_uncached(&rail_ctl<ws>(peer_ub)->ub_entry_ready[my_ub_rank], epoch);
            rail_wait_pcie_ge(&ctl->ub_entry_ready[ub_peer].value, epoch, my_domain);
        }
        asc_sync_data_barrier(DSB_DDR);
        asc_atomic_add(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_meta_ready_cnt.value), 1u);
    }

    comm::wait_until([&]() __aicore__ {
        return asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_meta_ready_cnt.value)) >= (Spec::kNumDomains + config.num_ranks);
    }, [&]() __aicore__ { comm::print_local_timeout(my_domain); });
    asc_sync_data_barrier(DSB_DDR);
    if (core_idx == 0)
        rail_record_cycle_probe<ws, 5>(buffer);
}

template <typename Spec, const auto& ws>
__aicore__ __forceinline__ uint32_t rail_lane_max_rows(__gm__ uint8_t* buffer) {
    auto ctl = rail_ctl<ws>(buffer);
    uint32_t m = 0u;
    for (uint32_t sd = 0; sd < Spec::kNumDomains; ++sd) {
        const uint32_t r = asc_load_dev(&ctl->cached_meta[sd].num_rows);
        if (r > m)
            m = r;
    }
    return m;
}

__simt_callee__ __forceinline__ uint64_t rail_simt_ld_uncached_u64(__gm__ const uint64_t* p) {
#ifdef __CCE__
    return static_cast<uint64_t>(__ldg<LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN, L1CacheType::NON_CACHEABLE>(
        reinterpret_cast<__gm__ int64_t*>(const_cast<__gm__ uint64_t*>(p))));
#else
    return *p;
#endif
}

__simt_callee__ __forceinline__ uint32_t rail_simt_ld_uncached_u32(__gm__ const uint32_t* p) {
#ifdef __CCE__
    return static_cast<uint32_t>(__ldg<LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN, L1CacheType::NON_CACHEABLE>(
        reinterpret_cast<__gm__ int32_t*>(const_cast<__gm__ uint32_t*>(p))));
#else
    return *p;
#endif
}

__simt_callee__ __forceinline__ uint64_t rail_simt_ld_l2_u64(__gm__ const uint64_t* p) {
#ifdef __CCE__
    return static_cast<uint64_t>(__ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
        reinterpret_cast<__gm__ int64_t*>(const_cast<__gm__ uint64_t*>(p))));
#else
    return *p;
#endif
}

__simt_callee__ __forceinline__ uint32_t rail_simt_ld_l2_u32(__gm__ const uint32_t* p) {
#ifdef __CCE__
    return static_cast<uint32_t>(__ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
        reinterpret_cast<__gm__ int32_t*>(const_cast<__gm__ uint32_t*>(p))));
#else
    return *p;
#endif
}

__simt_callee__ __forceinline__ void rail_simt_st_l2_u32(__gm__ uint32_t* p, uint32_t v) {
#ifdef __CCE__
    __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(p, v);
#else
    *p = v;
#endif
}

__simt_callee__ __forceinline__ void rail_simt_st_uncached_u32(__gm__ uint32_t* p, uint32_t v) {
#ifdef __CCE__
    __stg<ST_L2CacheType::L2_CACHE_HINT_NOTALLOC_CI, L1CacheType::NON_CACHEABLE>(p, v);
#else
    *p = v;
#endif
}

__simt_callee__ __forceinline__ void rail_simt_st_uncached_u64(__gm__ uint64_t* p, uint64_t v) {
#ifdef __CCE__
    __stg<ST_L2CacheType::L2_CACHE_HINT_NOTALLOC_CI, L1CacheType::NON_CACHEABLE>(p, v);
#else
    *p = v;
#endif
}

// Zero-`grid_sync`, Zero-HBM-Gather (`PIPE_MTE2` UB-Preloaded!), Destination-Partitioned Level-2 SIMT metadata builder!
//   - `AIV0` `core_idx = 0..3` burst-preloads `topk_idx` (`<= 18 KiB`) via `PIPE_MTE2` into compiler-managed
//     low UB (`< 128 KiB` `VF_SIMT` `LDS` window!), eliminating ALL ~2,900 SIMT `LDG.NC` HBM memory transactions
//     AND omitting unused `topk_weights` preload (deferred 2-level combine applies weights in `wire64_fast`)!
//   - `AIV0` `core_idx = 4 .. 4 + kNumDomains - 1` computes `local_row_topk_mask[sd * max_rows + r]` in parallel!
template <typename Spec, const auto& workspace, bool kOverlapReduce>
__simt_vf__ __aicore__ __launch_bounds__(Spec::kSimtDispatchThreads)
void build_dispatch_metadata_2level(__gm__ uint8_t* buffer,
                                    __ubuf__ const int64_t* ub_preloaded_idx,
                                    uint32_t rank_idx,
                                    uint32_t worker_idx,
                                    __ubuf__ const int64_t* offsets) {
    constexpr auto& config = workspace.config;
    constexpr uint32_t kSimtThreads = Spec::kSimtDispatchThreads;
    constexpr uint32_t kNumExpertsPerRank = config.num_experts / config.num_ranks;
    constexpr uint32_t max_rows = Spec::kMaxRows;
    constexpr uint32_t kDomRoutesStride = max_rows * config.num_topk;
    constexpr uint32_t kUbDomStride = (kDomRoutesStride + 7u) & ~7u;
    constexpr uint32_t kTotalMaxRoutes = Spec::kNumDomains * kDomRoutesStride;
    constexpr uint32_t kInvalidEid = ~uint32_t{0};

    auto ctl = reinterpret_cast<__gm__ RailControlBlock*>(buffer + workspace.get_num_bytes());

    __ubuf__ uint32_t ub_count[kNumExpertsPerRank];
    __ubuf__ uint32_t ub_total[kNumExpertsPerRank];
    __ubuf__ uint32_t ub_base[kNumExpertsPerRank];
    __ubuf__ uint32_t ub_cursor[kNumExpertsPerRank];
    __ubuf__ uint32_t ub_dst_total[1];
    __ubuf__ uint64_t s_bm_lo[kRailMaxDomains];
    __ubuf__ uint64_t s_bm_hi[kRailMaxDomains];
    __ubuf__ uint32_t s_rows[kRailMaxDomains];
    __ubuf__ uint32_t s_cached_eid[kTotalMaxRoutes];
    __ubuf__ uint32_t s_staged_flat[kTotalMaxRoutes];

    const uint32_t thread_idx = threadIdx.x;
    const uint32_t dst_rank = (rank_idx + 1u + worker_idx) % config.num_ranks;
    const uint32_t e_begin = dst_rank * kNumExpertsPerRank;
    const uint32_t e_end = e_begin + kNumExpertsPerRank;

    for (uint32_t le = thread_idx; le < kNumExpertsPerRank; le += kSimtThreads)
        ub_count[le] = 0u;
    if (thread_idx < Spec::kNumDomains) {
        s_bm_lo[thread_idx] = rail_simt_ld_l2_u64(&ctl->cached_meta[thread_idx].bitmap_lo);
        s_bm_hi[thread_idx] = rail_simt_ld_l2_u64(&ctl->cached_meta[thread_idx].bitmap_hi);
        s_rows[thread_idx] = rail_simt_ld_l2_u32(&ctl->cached_meta[thread_idx].num_rows);
    }
    asc_syncthreads();

    // Pass 1 (100% UB-resident! 0 HBM loads!): Count routes for `dst_rank` from `ub_preloaded_idx`
    for (uint32_t sd = 0; sd < Spec::kNumDomains; ++sd) {
        const uint64_t bm_lo = s_bm_lo[sd];
        const uint64_t bm_hi = s_bm_hi[sd];
        const uint32_t sd_rows = s_rows[sd];
        const uint32_t total_routes = sd_rows * config.num_topk;
        const uint32_t sd_base_route = sd * kDomRoutesStride;
        const uint32_t sd_ub_base = sd * kUbDomStride;

        for (uint32_t idx = thread_idx; idx < total_routes; idx += kSimtThreads) {
            const uint32_t r = idx / config.num_topk;
            const bool row_active = (r < 64u) ? (((bm_lo >> r) & 1ull) != 0ull) : (((bm_hi >> (r - 64u)) & 1ull) != 0ull);
            uint32_t cached = kInvalidEid;
            if (row_active) {
                const uint64_t raw_eid = static_cast<uint64_t>(ub_preloaded_idx[sd_ub_base + idx]);
                if (raw_eid < config.num_experts) {
                    const uint32_t expert_idx = static_cast<uint32_t>(raw_eid);
                    cached = expert_idx;
                    if (expert_idx >= e_begin && expert_idx < e_end)
                        asc_atomic_add(&ub_count[expert_idx - e_begin], 1u);
                }
            }
            s_cached_eid[sd_base_route + idx] = cached;
        }
    }
    asc_syncthreads();

    if (thread_idx == 0) {
        uint32_t acc = 0u;
        for (uint32_t le = 0; le < kNumExpertsPerRank; ++le) {
            const uint32_t c = ub_count[le];
            ub_total[le] = c;
            ub_base[le] = acc;
            ub_cursor[le] = acc;
            acc += c;
        }
        ub_dst_total[0] = acc;
    }
    asc_syncthreads();

    const uint32_t dst_total_routes = ub_dst_total[0];
    const auto remote_base = layout::SymBuffer<>::map(buffer, dst_rank, offsets);

    if (dst_total_routes > 0u) {
        // Pass 2 (100% UB-resident!): Scatter matching `token_topk_idx` into flat UB buffer `s_staged_flat`
        for (uint32_t sd = 0; sd < Spec::kNumDomains; ++sd) {
            const uint32_t total_routes = s_rows[sd] * config.num_topk;
            const uint32_t sd_base_route = sd * kDomRoutesStride;
            for (uint32_t idx = thread_idx; idx < total_routes; idx += kSimtThreads) {
                const uint32_t expert_idx = s_cached_eid[sd_base_route + idx];
                if (expert_idx != kInvalidEid) {
                    if (expert_idx >= e_begin && expert_idx < e_end) {
                        const uint32_t pos = asc_atomic_add(&ub_cursor[expert_idx - e_begin], 1u);
                        s_staged_flat[pos] = sd_base_route + idx;
                    }
                }
            }
        }
        asc_syncthreads();

        // Push `src_token_metadata` across UB directly from UB (`s_staged_flat` -> 0 HBM loads, 0 unused weight_bits!)
        constexpr uint32_t kNumThreadsPerWarp = 32u;
        constexpr uint32_t kNumWarps = kSimtThreads / kNumThreadsPerWarp;
        const uint32_t warp_idx = thread_idx / kNumThreadsPerWarp;
        const uint32_t lane_idx = thread_idx % kNumThreadsPerWarp;

        for (uint32_t le = warp_idx; le < kNumExpertsPerRank; le += kNumWarps) {
            const uint32_t count = ub_total[le];
            if (count == 0u)
                continue;
            const uint32_t base_off = ub_base[le];
            const uint64_t dst_idx = workspace.get_src_metadata_idx(le, rank_idx, 0);
            const auto remote_metadata = workspace.metadata.src_token_metadata.get_ptr(remote_base, dst_idx);

            for (uint32_t slot_idx = lane_idx; slot_idx < count; slot_idx += kNumThreadsPerWarp) {
                const uint32_t token_topk_idx = static_cast<uint32_t>(s_staged_flat[base_off + slot_idx]);
                rail_simt_st_uncached_u64(remote_metadata + slot_idx, static_cast<uint64_t>(token_topk_idx));
            }
        }
    }

    for (uint32_t le = thread_idx; le < kNumExpertsPerRank; le += kSimtThreads) {
        const uint32_t count = ub_total[le];
        const uint64_t recv_count_idx = workspace.get_expert_recv_idx(rank_idx, le);
        rail_simt_st_uncached_u32(workspace.metadata.expert_recv_count.get_ptr(remote_base, recv_count_idx), count);
    }
    // Order all 8 warps' uncached metadata & count stores across the entire CTA before Warp 0 publishes arrival bits!
    asc_threadfence();
    asc_syncthreads();

    for (uint32_t le = thread_idx; le < kNumExpertsPerRank; le += kSimtThreads) {
        const uint32_t count = ub_total[le];
        const auto remote_count = workspace.metadata.expert_recv_count_sum.get_ptr(remote_base, le);
        asc_atomic_add(remote_count, layout::kCountArrivalBit | count);
    }
}

// Round-21 Single-Pass, Adaptive Multi-Warp (`dim3(32|128|256, 1, 1)`), 16-Core (`4` cores/dst_rank -> `4` experts/core GLM!)
// Direct-`STG.NC` Level-2 Metadata Builder covering `max_sd_rows <= 64` (ALL `C = 1..64` & `B = 1..64`!)!
//   - Launches 1 warp (`32` threads) at `num_active_rows <= 4` (`C=1..8`), 4 warps (`128` threads) at `<= 16` (`C=16`),
//     and 8 warps (`256` threads across 16 cores = 4,096 threads!) at `> 16` (`C=32, 64` & `B=8..64`)!
//   - Skips `NOTALLOC_CLEAN` `topk_idx` DMA completely for idle domains (`bm_lo == 0 && bm_hi == 0`)!
template <typename Spec, const auto& workspace, uint32_t kFastUbDomStride, uint32_t kNumThreads>
__simt_vf__ __aicore__ __launch_bounds__(kNumThreads)
void build_dispatch_metadata_fast(__gm__ uint8_t* buffer,
                                  __ubuf__ const int64_t* ub_preloaded_idx,
                                  __ubuf__ const uint16_t* ub_active_rows,
                                  uint32_t num_active_rows,
                                  uint32_t rank_idx,
                                  uint32_t dst_rank,
                                  uint32_t le_begin,
                                  uint32_t slice_len,
                                  __ubuf__ const int64_t* offsets) {
    constexpr auto& config = workspace.config;
    constexpr uint32_t kNumExpertsPerRank = config.num_experts / config.num_ranks;
    constexpr uint32_t kDomRoutesStride = Spec::kMaxRows * config.num_topk;

    __ubuf__ uint32_t ub_count[32];
    const uint32_t tid = threadIdx.x;
    if (slice_len == 0u)
        return;
    if (tid < slice_len)
        ub_count[tid] = 0u;
    asc_syncthreads();

    const auto remote_base = layout::SymBuffer<>::map(buffer, dst_rank, offsets);
    const uint32_t e_slice_begin = dst_rank * kNumExpertsPerRank + le_begin;
    const uint32_t total_active_routes = num_active_rows * config.num_topk;

    for (uint32_t idx = tid; idx < total_active_routes; idx += kNumThreads) {
        const uint32_t ar = idx / config.num_topk;
        const uint32_t k = idx % config.num_topk;
        const uint32_t sr = static_cast<uint32_t>(ub_active_rows[ar]);
        const uint32_t sd = sr >> 8u;
        const uint32_t r = sr & 0xffu;
        const uint64_t raw_eid = static_cast<uint64_t>(
            ub_preloaded_idx[sd * kFastUbDomStride + r * config.num_topk + k]);
        const uint64_t rel = raw_eid - static_cast<uint64_t>(e_slice_begin);
        if (rel < slice_len) {
            const uint32_t s = static_cast<uint32_t>(rel);
            const uint32_t slot_in_exp = asc_atomic_add(&ub_count[s], 1u);
            const uint64_t dst_idx = workspace.get_src_metadata_idx(le_begin + s, rank_idx, slot_in_exp);
            const uint32_t token_topk_idx = sd * kDomRoutesStride + r * config.num_topk + k;
            rail_simt_st_uncached_u64(
                workspace.metadata.src_token_metadata.get_ptr(remote_base, dst_idx),
                static_cast<uint64_t>(token_topk_idx));
        }
    }
    asc_syncthreads();

    uint32_t my_count = 0u;
    if (tid < slice_len) {
        my_count = ub_count[tid];
        const uint64_t recv_count_idx = workspace.get_expert_recv_idx(rank_idx, le_begin + tid);
        rail_simt_st_uncached_u32(
            workspace.metadata.expert_recv_count.get_ptr(remote_base, recv_count_idx),
            my_count);
    }
    asc_threadfence();
    asc_syncthreads();

    if (tid < slice_len) {
        const auto remote_count = workspace.metadata.expert_recv_count_sum.get_ptr(remote_base, le_begin + tid);
        asc_atomic_add(remote_count, layout::kCountArrivalBit | my_count);
    }
}

// Orchestrates `AIV0` `t5_6` metadata build (`Round-21`):
//   1. `max_sd_rows <= 64` (covering ALL `C = 1..64` & `B = 1..64` decode workloads):
//      - `16` `AIV0` cores (`4` cores per `dst_rank` when `kNumAICores >= 20`) + `4` mask cores (`core_idx = 16..19`)
//      - Adaptive `dim3(32|128|256, 1, 1)` single-pass direct-`STG.NC` + zero `topk_idx` DMA on idle domains!
//   2. `max_sd_rows > 64` (e.g. DeepSeek `B = 72..96`):
//      - `core_idx = 0..3` runs 256-thread warp-coalesced `build_dispatch_metadata_2level`; `core_idx = 4..7` builds `local_row_topk_mask`.
template <typename Spec, const auto& workspace, bool kOverlapReduce>
__aicore__ inline void rail_aiv0_run_dispatch_metadata(__gm__ uint8_t* buffer,
                                                       __gm__ const int64_t* topk_idx,
                                                       uint32_t rank_idx,
                                                       uint32_t core_idx,
                                                       uint32_t my_domain,
                                                       const layout::SymBuffer<>& sym_buffer) {
    constexpr auto& config = workspace.config;
    constexpr uint32_t kDomRoutesStride = Spec::kMaxRows * config.num_topk;
    constexpr uint32_t kUbDomStride = aligned(kDomRoutesStride, 8u);
    constexpr uint32_t kTotalUbRoutes = Spec::kNumDomains * kUbDomStride;
    // Ascend 950PR (`dav-3510`) `VF_SIMT` `LDS/STS` window is `[0 .. 128 KiB)` (`[128 .. 256 KiB)` is reserved for `WARP_STACK`!).
    static_assert(
        kTotalUbRoutes * sizeof(int64_t) +
        2u * Spec::kNumDomains * kDomRoutesStride * sizeof(uint32_t) + 2048u <= 128u * 1024u,
        "SIMT metadata UB exceeds 128 KiB dav-3510 LDS window"
    );

    constexpr uint32_t kNumExpertsPerRank = config.num_experts / config.num_ranks;
    constexpr uint32_t kFastMetaMaxRows = (Spec::kMaxRows < 8u) ? Spec::kMaxRows : 8u;
    constexpr uint32_t kFastMetaWorkersPerRank = 2u;
    constexpr uint32_t kFastMetaActiveCores = config.num_ranks * kFastMetaWorkersPerRank; // 8 cores (zero 16-core HBM read amplification!)
    constexpr uint32_t kFastMetaSliceExperts = ceil_div(kNumExpertsPerRank, kFastMetaWorkersPerRank);
    constexpr uint32_t kFastMetaUbDomStride = aligned(kFastMetaMaxRows * config.num_topk, 8u);
    constexpr uint32_t kFastMetaTotalUbRoutes = Spec::kNumDomains * kFastMetaUbDomStride;
    constexpr uint32_t kFastMetaMaxActiveRows = aligned(Spec::kNumDomains * kFastMetaMaxRows, 16u);
    constexpr bool kEnableFastMeta =
        (kFastMetaSliceExperts <= 32u) &&
        (kNumAICores >= kFastMetaActiveCores + Spec::kNumDomains) &&
        (kFastMetaTotalUbRoutes * sizeof(int64_t) + 4096u <= 128u * 1024u);

    auto ctl = rail_ctl<workspace>(buffer);

    uint32_t sd_rows_arr[kRailMaxDomains]{};
    uint64_t sd_bm_lo_arr[kRailMaxDomains]{};
    uint64_t sd_bm_hi_arr[kRailMaxDomains]{};
    uint32_t max_sd_rows = 0u;
    for (uint32_t sd = 0; sd < Spec::kNumDomains; ++sd) {
        const uint32_t r = asc_load_dev(&ctl->cached_meta[sd].num_rows);
        sd_rows_arr[sd] = r;
        sd_bm_lo_arr[sd] = asc_load_dev(&ctl->cached_meta[sd].bitmap_lo);
        sd_bm_hi_arr[sd] = asc_load_dev(&ctl->cached_meta[sd].bitmap_hi);
        if (r > max_sd_rows)
            max_sd_rows = r;
    }

    if (kEnableFastMeta && max_sd_rows <= kFastMetaMaxRows) {
        if (core_idx < kFastMetaActiveCores) {
            const uint32_t worker_grp = core_idx / kFastMetaWorkersPerRank;
            const uint32_t sub_worker = core_idx % kFastMetaWorkersPerRank;
            const uint32_t dst_rank = (rank_idx + 1u + worker_grp) % config.num_ranks;
            const uint32_t le_begin = min(sub_worker * kFastMetaSliceExperts, kNumExpertsPerRank);
            const uint32_t le_end = min(le_begin + kFastMetaSliceExperts, kNumExpertsPerRank);
            const uint32_t slice_len = (le_end > le_begin) ? (le_end - le_begin) : 0u;

            if (slice_len > 0u) {
                alignas(32) __ubuf__ int64_t offsets[config.num_ranks];
                alignas(32) __ubuf__ uint16_t ub_active_rows[kFastMetaMaxActiveRows];
                alignas(32) __ubuf__ int64_t ub_fast_idx[kFastMetaTotalUbRoutes];

                uint32_t num_active_rows = 0u;
                for (uint32_t sd = 0; sd < Spec::kNumDomains; ++sd) {
                    const uint32_t sd_rows = sd_rows_arr[sd];
                    const uint64_t bm_lo = sd_bm_lo_arr[sd];
                    if (sd_rows == 0u || bm_lo == 0ull)
                        continue;
                    const uint32_t idx_bytes = aligned(
                        sd_rows * config.num_topk * static_cast<uint32_t>(sizeof(int64_t)), 32u);
                    const auto idx_mode = (sd == my_domain && Spec::kIsIdxSectorAligned)
                        ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                        : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
                    copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_fast_idx + sd * kFastMetaUbDomStride),
                                  reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ int64_t*>(topk_idx + sd * kDomRoutesStride)),
                                  1, idx_bytes, idx_bytes, idx_mode);
                    for (uint32_t r = 0; r < sd_rows; ++r) {
                        if (((bm_lo >> r) & 1ull) != 0ull)
                            ub_active_rows[num_active_rows++] = static_cast<uint16_t>((sd << 8u) | r);
                    }
                }
                for (uint32_t i = 0; i < config.num_ranks; ++i)
                    offsets[i] = sym_buffer.offsets[i];
                asc_sync_pipe(PIPE_ALL);
                asc_sync_data_barrier(DSB_UB);

                if (num_active_rows <= 16u) {
                    asc_vf_call<build_dispatch_metadata_fast<Spec, workspace, kFastMetaUbDomStride, 32u>>(
                        dim3(32u, 1u, 1u), buffer, ub_fast_idx, ub_active_rows, num_active_rows,
                        rank_idx, dst_rank, le_begin, slice_len, offsets);
                } else {
                    asc_vf_call<build_dispatch_metadata_fast<Spec, workspace, kFastMetaUbDomStride, 64u>>(
                        dim3(64u, 1u, 1u), buffer, ub_fast_idx, ub_active_rows, num_active_rows,
                        rank_idx, dst_rank, le_begin, slice_len, offsets);
                }
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                asc_sync_pipe(PIPE_ALL);
            }
        } else if (core_idx >= kFastMetaActiveCores && core_idx < kFastMetaActiveCores + Spec::kNumDomains) {
            const uint32_t sd = core_idx - kFastMetaActiveCores;
            const uint64_t bm_lo = sd_bm_lo_arr[sd];
            const uint32_t sd_rows = sd_rows_arr[sd];
            if (sd_rows > 0u) {
                if (bm_lo == 0ull) {
                    for (uint32_t r = 0; r < sd_rows; ++r)
                        asc_store_dev(&ctl->local_row_topk_mask[sd * Spec::kMaxRows + r], 0u);
                } else {
                    alignas(32) __ubuf__ int64_t ub_sd_idx[kFastMetaUbDomStride];
                    const uint32_t idx_bytes = aligned(
                        sd_rows * config.num_topk * static_cast<uint32_t>(sizeof(int64_t)), 32u);
                    const auto idx_mode = (sd == my_domain && Spec::kIsIdxSectorAligned)
                        ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                        : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
                    copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_sd_idx),
                                  reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ int64_t*>(topk_idx + sd * kDomRoutesStride)),
                                  1, idx_bytes, idx_bytes, idx_mode);
                    asc_sync_pipe(PIPE_ALL);
                    asc_sync_data_barrier(DSB_UB);

                    for (uint32_t r = 0; r < sd_rows; ++r) {
                        uint32_t rmask = 0u;
                        if (((bm_lo >> r) & 1ull) != 0ull) {
                            const uint32_t base = r * config.num_topk;
                            #pragma unroll
                            for (uint32_t k = 0; k < config.num_topk; ++k) {
                                if (static_cast<uint64_t>(ub_sd_idx[base + k]) < config.num_experts)
                                    rmask |= (1u << k);
                            }
                        }
                        asc_store_dev(&ctl->local_row_topk_mask[sd * Spec::kMaxRows + r], rmask);
                    }
                }
                asc_sync_data_barrier(DSB_DDR);
            }
            asc_atomic_add(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_mask_ready_cnt.value), 1u);
        }
    } else {
        if (core_idx < config.num_ranks) {
            alignas(32) __ubuf__ int64_t offsets[config.num_ranks];
            alignas(32) __ubuf__ int64_t ub_idx[kTotalUbRoutes];

            for (uint32_t sd = 0; sd < Spec::kNumDomains; ++sd) {
                const uint32_t sd_rows = sd_rows_arr[sd];
                if (sd_rows == 0u || (sd_bm_lo_arr[sd] == 0ull && sd_bm_hi_arr[sd] == 0ull))
                    continue;
                const uint32_t idx_bytes = aligned(sd_rows * config.num_topk * static_cast<uint32_t>(sizeof(int64_t)), 32u);
                const auto idx_mode = (sd == my_domain && Spec::kIsIdxSectorAligned)
                    ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                    : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
                copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_idx + sd * kUbDomStride),
                              reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ int64_t*>(topk_idx + sd * kDomRoutesStride)),
                              1, idx_bytes, idx_bytes, idx_mode);
            }
            for (uint32_t i = 0; i < config.num_ranks; ++i)
                offsets[i] = sym_buffer.offsets[i];
            asc_sync_pipe(PIPE_ALL);
            asc_sync_data_barrier(DSB_UB);

            asc_vf_call<build_dispatch_metadata_2level<Spec, workspace, kOverlapReduce>>(
                dim3(Spec::kSimtDispatchThreads, 1, 1),
                buffer, ub_idx, rank_idx, core_idx, offsets);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_pipe(PIPE_ALL);
        } else if (core_idx < config.num_ranks + Spec::kNumDomains) {
            const uint32_t sd = core_idx - config.num_ranks;
            const uint64_t bm_lo = sd_bm_lo_arr[sd];
            const uint64_t bm_hi = sd_bm_hi_arr[sd];
            const uint32_t sd_rows = sd_rows_arr[sd];
            if (sd_rows > 0u) {
                if (bm_lo == 0ull && bm_hi == 0ull) {
                    for (uint32_t r = 0; r < sd_rows; ++r)
                        asc_store_dev(&ctl->local_row_topk_mask[sd * Spec::kMaxRows + r], 0u);
                } else {
                    alignas(32) __ubuf__ int64_t ub_sd_idx[kUbDomStride];
                    const uint32_t idx_bytes = aligned(sd_rows * config.num_topk * static_cast<uint32_t>(sizeof(int64_t)), 32u);
                    const auto idx_mode = (sd == my_domain && Spec::kIsIdxSectorAligned)
                        ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                        : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
                    copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_sd_idx),
                                  reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ int64_t*>(topk_idx + sd * kDomRoutesStride)),
                                  1, idx_bytes, idx_bytes, idx_mode);
                    asc_sync_pipe(PIPE_ALL);
                    asc_sync_data_barrier(DSB_UB);

                    for (uint32_t r = 0; r < sd_rows; ++r) {
                        const bool row_active = (r < 64u) ? (((bm_lo >> r) & 1ull) != 0ull) : (((bm_hi >> (r - 64u)) & 1ull) != 0ull);
                        uint32_t rmask = 0u;
                        if (row_active) {
                            const uint32_t base = r * config.num_topk;
                            for (uint32_t k = 0; k < config.num_topk; ++k) {
                                if (static_cast<uint64_t>(ub_sd_idx[base + k]) < config.num_experts)
                                    rmask |= (1u << k);
                            }
                        }
                        asc_store_dev(&ctl->local_row_topk_mask[sd * Spec::kMaxRows + r], rmask);
                    }
                }
                asc_sync_data_barrier(DSB_DDR);
            }
            asc_atomic_add(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_mask_ready_cnt.value), 1u);
        }
    }
    // Deferred wait: `local_row_topk_mask` is ONLY read at Return (`rail_pack_and_send_panel` /
    // `rail_unified_56aiv_return_and_merge` / `rail_ep4_direct_reduce_single_panel`), 50-170 us later!
}

template <const auto& ws>
__aicore__ __forceinline__ bool rail_is_panel0_ready(__gm__ uint8_t* buffer,
                                                     uint32_t progress_slot_idx,
                                                     uint32_t num_expected_panel0_blocks) {
    const auto completion = ws.progress.blocks.template get_ptr<uint8_t>(
        buffer, ws.get_progress_idx(layout::kLinear2Ready, progress_slot_idx));
    return asc_load_dev(completion + 1) >= num_expected_panel0_blocks;
}

// EP4 (`Spec::kNumDomains == 1 && rdesc.mirror_lut == nullptr`) zero-bounce direct-to-output single-panel reducer!
// Executed concurrently by 28 AIV0s on Panel 0 (during Panel-1 FC2!) and 28 AIV1s on Panel 1!
template <typename Spec, const auto& ws>
__aicore__ inline void rail_ep4_direct_reduce_single_panel(__gm__ uint8_t* buffer,
                                                           const RailDesc& rdesc,
                                                           uint32_t panel,
                                                           uint32_t worker_idx,
                                                           uint32_t num_workers,
                                                           uint32_t rows) {
    constexpr uint32_t kWidth = Spec::kHidden;
    constexpr uint32_t kPanelCols = Spec::kPanelCols;
    constexpr uint32_t kTopK = Spec::kTopK;
    constexpr uint32_t kMaxInputs = kTopK + 1u;
    constexpr uint32_t kWOff = aligned(kMaxInputs * kPanelCols * static_cast<uint32_t>(sizeof(bfloat16_t)), 256u);
    constexpr uint32_t kResOff = aligned(kWOff + kTopK * static_cast<uint32_t>(sizeof(float)), 256u);
    constexpr uint32_t kDirectStageBytes = aligned(kResOff + kPanelCols * static_cast<uint32_t>(sizeof(bfloat16_t)), 256u);
    static_assert(2 * kDirectStageBytes <= UBSizeBytes - 256u, "EP4 direct single-panel reduce UB overflow");

    constexpr PipeEvent<PIPE_MTE2, PIPE_V> kDirLoadDone{6};
    constexpr PipeEvent<PIPE_V, PIPE_MTE3> kDirRedDone{6};
    constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kDirStoreDone{6};
    set_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();

    auto ctl = rail_ctl<ws>(buffer);
    rail_wait_mask_ready<Spec, ws>(buffer, rdesc.my_domain);
    auto output = rdesc.output;
    auto shared_out = rdesc.shared_out;
    auto exit_res = rdesc.exit_residual;
    const bool has_shared = (shared_out != nullptr);
    const bool has_exit_res = (exit_res != nullptr);
    const uint32_t col = panel * kPanelCols;
    const uint32_t col_splits = ((kPanelCols % 512u == 0u) && (rows * (kPanelCols / 512u) <= num_workers))
        ? (kPanelCols / 512u)
        : 1u;
    const uint32_t slice_cols = kPanelCols / col_splits;
    const uint32_t total_ep4_tasks = rows * col_splits;
    uint32_t dstep = 0;

    for (uint32_t dtask = worker_idx; dtask < total_ep4_tasks; dtask += num_workers) {
        const uint32_t row = dtask / col_splits;
        const uint32_t col_eff = col + (dtask % col_splits) * slice_cols;
        const uint32_t stage = (dstep++) & 1u;
        auto stage_base = reinterpret_cast<__ubuf__ uint8_t*>(stage * kDirectStageBytes);
        auto tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_base);
        auto weights = reinterpret_cast<__ubuf__ float*>(stage_base + kWOff);
        auto res_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_base + kResOff);

        wait<PIPE_MTE3, PIPE_MTE2>(kDirStoreDone, stage);
        uint32_t mask = asc_load_dev(&ctl->local_row_topk_mask[row]);
        if (mask != 0u) {
            for (uint32_t k = 0; k < kTopK; ++k) {
                if (mask & (1u << k)) {
                    const uint64_t pos = ws.get_combine_m_idx(k, row) * kWidth + col_eff;
                    copy_gm_to_ub(tmp + k * slice_cols,
                                  ws.combine_input.get_ptr(buffer, pos),
                                  1, slice_cols, slice_cols * sizeof(bfloat16_t),
                                  asc_load_l2_cache_mode::NOTALLOC_CLEAN);
                }
            }
            copy_gm_to_ub(weights, ws.input.topk_weights.get_ptr(buffer, row * kTopK),
                          1, kTopK, kTopK * sizeof(float), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        }
        if (has_shared) {
            mask |= (1u << kTopK);
            copy_gm_to_ub(tmp + kTopK * slice_cols,
                          shared_out + static_cast<uint64_t>(row) * kWidth + col_eff,
                          1, slice_cols, slice_cols * sizeof(bfloat16_t));
        }
        if (has_exit_res) {
            copy_gm_to_ub(res_ub, const_cast<__gm__ bfloat16_t*>(exit_res) + static_cast<uint64_t>(row) * kWidth + col_eff,
                          1, slice_cols, slice_cols * sizeof(bfloat16_t));
        }
        notify<PIPE_MTE2, PIPE_V>(kDirLoadDone, stage);

        wait<PIPE_MTE2, PIPE_V>(kDirLoadDone, stage);
        vf_combine_reduce(tmp, has_shared ? (kTopK + 1u) : kTopK, slice_cols, weights, mask, kTopK);
        if (has_exit_res)
            vf_add_exit_residual_bf16(tmp, res_ub, slice_cols);
        notify<PIPE_V, PIPE_MTE3>(kDirRedDone, stage);

        wait<PIPE_V, PIPE_MTE3>(kDirRedDone, stage);
        copy_ub_to_gm(output + static_cast<uint64_t>(row) * kWidth + col_eff, tmp,
                      1, slice_cols, slice_cols * sizeof(bfloat16_t), kRailWriteThroughShare);
        notify<PIPE_MTE3, PIPE_MTE2>(kDirStoreDone, stage);
    }
    wait_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
    asc_sync_pipe(PIPE_ALL);
}

// Double-buffered 2-stage Ping-Pong intra-island BF16 reduction + Same-Lane PCIe return for ONE panel.
template <typename Spec, const auto& ws>
__aicore__ inline void rail_pack_and_send_panel(__gm__ uint8_t* buffer,
                                                const RailDesc& rdesc,
                                                uint32_t panel,
                                                uint32_t worker_idx,
                                                uint32_t num_workers,
                                                uint64_t epoch) {
    constexpr uint32_t kMaxRows = Spec::kMaxRows;
    constexpr uint32_t kWidth = Spec::kHidden;
    constexpr uint32_t kPanelCols = Spec::kPanelCols;
    constexpr uint32_t kTopK = Spec::kTopK;
    constexpr uint32_t kDomainExperts = Spec::kDomainExperts;
    constexpr uint32_t kLogicalExperts = Spec::kLogicalExperts;

    constexpr uint32_t kWeightsOffset = aligned(kTopK * kPanelCols * static_cast<uint32_t>(sizeof(bfloat16_t)), 256u);
    constexpr uint32_t kQuantOffset = aligned(kWeightsOffset + kTopK * static_cast<uint32_t>(sizeof(float)), 256u);
    constexpr uint32_t kScaleOffset = Spec::kCoalescedInt8Wire
        ? (kQuantOffset + kPanelCols)
        : aligned(kQuantOffset + kPanelCols, 256u);
    constexpr uint32_t kPackStageBytes = Spec::kIsReturnBF16
        ? kQuantOffset
        : aligned(kScaleOffset + (kPanelCols / 64) * static_cast<uint32_t>(sizeof(float)), 256u);
    static_assert(2 * kPackStageBytes <= UBSizeBytes - 256u, "Pack double-buffer UB overflow");

    constexpr PipeEvent<PIPE_MTE2, PIPE_V> kPackLoadDone{6};
    constexpr PipeEvent<PIPE_V, PIPE_MTE3> kPackQuantDone{6};
    constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kPackStoreDone{6};

    auto ctl = rail_ctl<ws>(buffer);
    const uint32_t my_domain = rdesc.my_domain;
    rail_wait_mask_ready<Spec, ws>(buffer, my_domain);
    auto original_ids = rdesc.ids;
    auto original_gates = rdesc.gates;
    auto mirror_lut = rdesc.mirror_lut;
    const uint32_t col = panel * kPanelCols;

    uint32_t dom_order[kRailMaxDomains]{};
    uint32_t sd_rows_arr[kRailMaxDomains]{};
    uint64_t bm_lo_arr[kRailMaxDomains]{};
    uint64_t bm_hi_arr[kRailMaxDomains]{};
    uint32_t max_sd_rows = 0u;
    for (uint32_t d_ord = 0; d_ord < Spec::kNumDomains; ++d_ord) {
        const uint32_t d = (my_domain + 1u + d_ord) % Spec::kNumDomains;
        dom_order[d_ord] = d;
        sd_rows_arr[d_ord] = asc_load_dev(&ctl->cached_meta[d].num_rows);
        if (sd_rows_arr[d_ord] > max_sd_rows)
            max_sd_rows = sd_rows_arr[d_ord];
        bm_lo_arr[d_ord] = asc_load_dev(&ctl->cached_meta[d].bitmap_lo);
        bm_hi_arr[d_ord] = asc_load_dev(&ctl->cached_meta[d].bitmap_hi);
    }

    // Zero-UB-stall register compaction for `max_sd_rows <= 4` (`<= 16` 4-bit `(src_dom<<2)|row` nibbles in 1 `uint64_t` GPR!);
    // zero-loop direct indexing with `pack_splits = 1` (`1`-burst `3264B` `kCoalescedInt8Wire`) for `max_sd_rows > 4` (`B >= 8`)!
    const bool use_reg_compact = (max_sd_rows <= 4u) && (Spec::kNumDomains <= 4u);
    uint64_t packed_active_nibbles = 0ull;
    uint32_t active_tasks = 0u;
    if (use_reg_compact) {
        for (uint32_t r = 0u; r < max_sd_rows; ++r) {
            for (uint32_t d_ord = 0u; d_ord < Spec::kNumDomains; ++d_ord) {
                const uint32_t doff = (d_ord + r) % Spec::kNumDomains;
                if (r < sd_rows_arr[doff] && (((bm_lo_arr[doff] >> r) & 1ull) != 0ull)) {
                    const uint64_t nib = static_cast<uint64_t>((dom_order[doff] << 2u) | r);
                    packed_active_nibbles |= (nib << (4u * active_tasks));
                    ++active_tasks;
                }
            }
        }
    } else {
        active_tasks = max_sd_rows * Spec::kNumDomains;
    }

    const uint32_t pack_splits = use_reg_compact
        ? rail_choose_pack_splits(kPanelCols, Spec::kIsReturnBF16, mirror_lut != nullptr, active_tasks, num_workers)
        : 1u;
    const uint32_t slice_cols = kPanelCols / pack_splits;
    const uint32_t total_pack_tasks = active_tasks * pack_splits;

    set_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
    uint32_t step = 0;

    for (uint32_t ptask = worker_idx; ptask < total_pack_tasks; ptask += num_workers) {
        uint32_t src_dom = 0u;
        uint32_t row = 0u;
        uint32_t c_sub = 0u;
        if (use_reg_compact) {
            const uint32_t task = ptask / pack_splits;
            c_sub = (ptask % pack_splits) * slice_cols;
            const uint32_t nib = static_cast<uint32_t>((packed_active_nibbles >> (4u * task)) & 0xfu);
            src_dom = nib >> 2u;
            row = nib & 3u;
        } else {
            row = ptask / Spec::kNumDomains;
            const uint32_t doff = ((ptask % Spec::kNumDomains) + row) % Spec::kNumDomains;
            if (row >= sd_rows_arr[doff])
                continue;
            const bool row_act = (row < 64u) ? (((bm_lo_arr[doff] >> row) & 1ull) != 0ull)
                                             : (((bm_hi_arr[doff] >> (row - 64u)) & 1ull) != 0ull);
            if (!row_act)
                continue;
            src_dom = dom_order[doff];
        }
        const uint32_t col_eff = col + c_sub;

        const uint32_t input_idx = src_dom * kMaxRows + row;
        if (src_dom == my_domain && mirror_lut != nullptr) {
            const uint32_t rm = asc_load_dev(&ctl->local_row_masks[row]);
            const uint32_t hit_mask = rm & 0xffu;
            const uint32_t mir_mask = (rm >> 8) & 0xffu;
            const uint32_t local_groups = (hit_mask & (1u << my_domain)) | mir_mask;
            for (uint32_t gdom = 0; gdom < Spec::kNumDomains; ++gdom) {
                if (!(local_groups & (1u << gdom)))
                    continue;
                const uint32_t stage = (step++) & 1u;
                auto stage_base = reinterpret_cast<__ubuf__ uint8_t*>(stage * kPackStageBytes);
                auto tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_base);
                auto weights = reinterpret_cast<__ubuf__ float*>(stage_base + kWeightsOffset);

                wait<PIPE_MTE3, PIPE_MTE2>(kPackStoreDone, stage);
                uint32_t slot_mask = 0;
                for (uint32_t k = 0; k < kTopK; ++k) {
                    const int32_t raw_id = asc_load_dev(original_ids + row * kTopK + k);
                    if (raw_id >= 0 && static_cast<uint32_t>(raw_id) < kLogicalExperts) {
                        const uint32_t eid = rail_remap_expert<kLogicalExperts>(rdesc, static_cast<uint32_t>(raw_id), row);
                        if (eid < Spec::kPhysicalExperts && eid / kDomainExperts == gdom) {
                            slot_mask |= (1u << k);
                            const uint64_t pos = ws.get_combine_m_idx(k, input_idx) * kWidth + col;
                            copy_gm_to_ub(tmp + k * kPanelCols,
                                          ws.combine_input.get_ptr(buffer, pos),
                                          1, kPanelCols, kPanelCols * sizeof(bfloat16_t),
                                          asc_load_l2_cache_mode::NOTALLOC_CLEAN);
                        }
                    }
                }
                copy_gm_to_ub(reinterpret_cast<__ubuf__ uint32_t*>(weights),
                              const_cast<__gm__ uint32_t*>(original_gates + row * kTopK), 1, kTopK, kTopK * sizeof(uint32_t));
                notify<PIPE_MTE2, PIPE_V>(kPackLoadDone, stage);

                wait<PIPE_MTE2, PIPE_V>(kPackLoadDone, stage);
                if constexpr (Spec::kIsReturnBF16) {
                    vf_combine_reduce(tmp, kTopK, kPanelCols, weights, slot_mask, kTopK);
                } else {
                    auto q = reinterpret_cast<__ubuf__ int8_t*>(stage_base + kQuantOffset);
                    auto sc = reinterpret_cast<__ubuf__ float*>(stage_base + kScaleOffset);
                    rail_reduce_and_pack64_fast(tmp, kTopK, kPanelCols, weights, slot_mask, q, sc);
                }
                notify<PIPE_V, PIPE_MTE3>(kPackQuantDone, stage);

                wait<PIPE_V, PIPE_MTE3>(kPackQuantDone, stage);
                auto pkt = rail_return_slot<Spec, ws>(buffer, epoch, gdom, row, panel);
                if constexpr (Spec::kIsReturnBF16) {
                    copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(pkt), tmp,
                                  1, kPanelCols, kPanelCols * sizeof(bfloat16_t), kRailWriteThroughShare);
                } else if constexpr (Spec::kCoalescedInt8Wire) {
                    copy_ub_to_gm(pkt, stage_base + kQuantOffset,
                                  1, Spec::kWireHalfBytes, Spec::kWireHalfBytes, kRailWriteThroughShare);
                } else {
                    auto q = reinterpret_cast<__ubuf__ int8_t*>(stage_base + kQuantOffset);
                    auto sc = reinterpret_cast<__ubuf__ float*>(stage_base + kScaleOffset);
                    copy_ub_to_gm(reinterpret_cast<__gm__ int8_t*>(pkt), q,
                                  1, kPanelCols, kPanelCols, kRailWriteThroughShare);
                    copy_ub_to_gm(reinterpret_cast<__gm__ float*>(pkt + kPanelCols), sc,
                                  1, kPanelCols / 64, (kPanelCols / 64) * sizeof(float), kRailWriteThroughShare);
                }
                notify<PIPE_MTE3, PIPE_MTE2>(kPackStoreDone, stage);
            }
            continue;
        }

        const uint32_t mask = asc_load_dev(&ctl->local_row_topk_mask[input_idx]);
        if (mask == 0u)
            continue;

        const uint32_t stage = (step++) & 1u;
        auto stage_base = reinterpret_cast<__ubuf__ uint8_t*>(stage * kPackStageBytes);
        auto tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_base);
        auto weights = reinterpret_cast<__ubuf__ float*>(stage_base + kWeightsOffset);

        wait<PIPE_MTE3, PIPE_MTE2>(kPackStoreDone, stage);
        for (uint32_t k = 0; k < kTopK; ++k) {
            if (mask & (1u << k)) {
                const uint64_t pos = ws.get_combine_m_idx(k, input_idx) * kWidth + col_eff;
                copy_gm_to_ub(tmp + k * slice_cols,
                              ws.combine_input.get_ptr(buffer, pos),
                              1, slice_cols, slice_cols * sizeof(bfloat16_t),
                              asc_load_l2_cache_mode::NOTALLOC_CLEAN);
            }
        }
        const auto w_load_mode = (src_dom == my_domain && Spec::kIsWeightsSectorAligned)
            ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
            : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
        copy_gm_to_ub(weights, ws.input.topk_weights.get_ptr(buffer, input_idx * kTopK),
                      1, kTopK, kTopK * sizeof(float), w_load_mode);
        notify<PIPE_MTE2, PIPE_V>(kPackLoadDone, stage);

        wait<PIPE_MTE2, PIPE_V>(kPackLoadDone, stage);
        if constexpr (Spec::kIsReturnBF16) {
            vf_combine_reduce(tmp, kTopK, slice_cols, weights, mask, kTopK);
        } else {
            auto q = reinterpret_cast<__ubuf__ int8_t*>(stage_base + kQuantOffset);
            auto sc = reinterpret_cast<__ubuf__ float*>(stage_base + kScaleOffset);
            rail_reduce_and_pack64_fast(tmp, kTopK, slice_cols, weights, mask, q, sc);
        }
        notify<PIPE_V, PIPE_MTE3>(kPackQuantDone, stage);

        wait<PIPE_V, PIPE_MTE3>(kPackQuantDone, stage);
        auto peer = rdesc.peer_ptrs[src_dom];
        auto pkt = rail_return_slot<Spec, ws>(peer, epoch, my_domain, row, panel);
        const auto cache_mode = (src_dom == my_domain)
            ? kRailWriteThroughShare
            : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
        if constexpr (Spec::kIsReturnBF16) {
            copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(pkt) + c_sub, tmp,
                          1, slice_cols, slice_cols * sizeof(bfloat16_t), cache_mode);
        } else if (Spec::kCoalescedInt8Wire && pack_splits == 1u) {
            copy_ub_to_gm(pkt, stage_base + kQuantOffset,
                          1, Spec::kWireHalfBytes, Spec::kWireHalfBytes, cache_mode);
        } else {
            auto q = reinterpret_cast<__ubuf__ int8_t*>(stage_base + kQuantOffset);
            auto sc = reinterpret_cast<__ubuf__ float*>(stage_base + kScaleOffset);
            copy_ub_to_gm(reinterpret_cast<__gm__ int8_t*>(pkt) + c_sub, q,
                          1, slice_cols, slice_cols, cache_mode);
            copy_ub_to_gm(reinterpret_cast<__gm__ float*>(pkt + kPanelCols) + (c_sub / 64u), sc,
                          1, slice_cols / 64u, (slice_cols / 64u) * sizeof(float), cache_mode);
        }
        notify<PIPE_MTE3, PIPE_MTE2>(kPackStoreDone, stage);
    }

    wait_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
}

// Double-buffered source-card FP32 merger (+ SharedExpert + optional 0-ULP Exit Residual Add) for ONE panel!
template <typename Spec, const auto& ws>
__aicore__ inline void rail_merge_single_panel(__gm__ uint8_t* buffer,
                                               const RailDesc& rdesc,
                                               uint32_t panel,
                                               uint32_t worker_idx,
                                               uint32_t num_workers,
                                               uint32_t rows,
                                               uint64_t epoch) {
    constexpr uint32_t kWidth = Spec::kHidden;
    constexpr uint32_t kPanelCols = Spec::kPanelCols;

    constexpr uint32_t kDomPayloadBytes = Spec::kIsReturnBF16
        ? aligned(Spec::kNumDomains * kPanelCols * static_cast<uint32_t>(sizeof(bfloat16_t)), 256u)
        : (Spec::kCoalescedInt8Wire
            ? aligned(Spec::kNumDomains * Spec::kHalfPacketBytes, 256u)
            : aligned(Spec::kNumDomains * kPanelCols, 256u));
    constexpr uint32_t kDomScaleBytes = (Spec::kIsReturnBF16 || Spec::kCoalescedInt8Wire)
        ? 0u
        : aligned(Spec::kNumDomains * (kPanelCols / 64) * static_cast<uint32_t>(sizeof(float)), 256u);
    constexpr uint32_t kSharedOffset = kDomPayloadBytes + kDomScaleBytes;
    constexpr uint32_t kResOffset = kSharedOffset + kPanelCols * static_cast<uint32_t>(sizeof(bfloat16_t));
    constexpr uint32_t kOutOffset = kResOffset + kPanelCols * static_cast<uint32_t>(sizeof(bfloat16_t));
    constexpr uint32_t kMergeStageBytes = aligned(kOutOffset + kPanelCols * static_cast<uint32_t>(sizeof(bfloat16_t)), 256u);
    static_assert(2 * kMergeStageBytes <= UBSizeBytes - 256u, "Single-panel merge + residual UB overflow");

    constexpr PipeEvent<PIPE_MTE2, PIPE_V> kMergeLoadDone{6};
    constexpr PipeEvent<PIPE_V, PIPE_MTE3> kMergeComputeDone{6};
    constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kMergeStoreDone{6};

    auto ctl = rail_ctl<ws>(buffer);
    const uint32_t my_domain = rdesc.my_domain;
    auto output = rdesc.output;
    auto shared_out = rdesc.shared_out;
    auto exit_res = rdesc.exit_residual;
    const bool has_shared = (shared_out != nullptr);
    const bool has_exit_res = (exit_res != nullptr);
    const uint32_t col = panel * kPanelCols;

    if (rows == 0u)
        return;

    // `rail_merge_single_panel` reads `pkt` from 100% LOCAL HBM (`buffer`) — zero PCIe `MRd`!
    // On INT8 group-64, splitting breaks 1-burst `kCoalescedInt8Wire` into dual `512B + 32B` `NOTALLOC_CLEAN` bursts,
    // so only split when `rows <= 2` (`rows * (kPanelCols / 512) <= 16`); for `rows >= 3` (`B = 4, 8, 12, 16..`),
    // 1-burst `kCoalescedInt8Wire` + `rail_merge64_packed_fast` is up to 3.6x faster (`26.9 us -> ~6.2 us` at `B=8`!).
    const uint32_t col_splits = rail_choose_merge_splits(kPanelCols, Spec::kIsReturnBF16, rows, num_workers);
    const uint32_t slice_cols = kPanelCols / col_splits;
    const uint32_t total_merge_tasks = rows * col_splits;

    set_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
    uint32_t mstep = 0;
    for (uint32_t mtask = worker_idx; mtask < total_merge_tasks; mtask += num_workers) {
        const uint32_t row = mtask / col_splits;
        const uint32_t c_sub = (mtask % col_splits) * slice_cols;
        const uint32_t col_eff = col + c_sub;
        const uint32_t stage = (mstep++) & 1u;
        auto stage_base = reinterpret_cast<__ubuf__ uint8_t*>(stage * kMergeStageBytes);
        auto sh_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_base + kSharedOffset);
        auto res_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_base + kResOffset);
        auto out_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_base + kOutOffset);

        const uint32_t active_doms = asc_load_dev(&ctl->local_row_masks[row]) & 0xffu;

        wait<PIPE_MTE3, PIPE_MTE2>(kMergeStoreDone, stage);
        if (has_shared) {
            copy_gm_to_ub(sh_ub, shared_out + static_cast<uint64_t>(row) * kWidth + col_eff,
                          1, slice_cols, slice_cols * sizeof(bfloat16_t));
        }
        if (has_exit_res) {
            copy_gm_to_ub(res_ub, const_cast<__gm__ bfloat16_t*>(exit_res) + static_cast<uint64_t>(row) * kWidth + col_eff,
                          1, slice_cols, slice_cols * sizeof(bfloat16_t));
        }
        if constexpr (Spec::kIsReturnBF16) {
            auto dom_bf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_base);
            for (uint32_t d = 0; d < Spec::kNumDomains; ++d) {
                if (!(active_doms & (1u << d)))
                    continue;
                const auto pkt_load_mode = (d == my_domain)
                    ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                    : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
                auto pkt = rail_return_slot<Spec, ws>(buffer, epoch, d, row, panel);
                copy_gm_to_ub(dom_bf16 + d * slice_cols, reinterpret_cast<__gm__ bfloat16_t*>(pkt) + c_sub,
                              1, slice_cols, slice_cols * sizeof(bfloat16_t), pkt_load_mode);
            }
            notify<PIPE_MTE2, PIPE_V>(kMergeLoadDone, stage);

            wait<PIPE_MTE2, PIPE_V>(kMergeLoadDone, stage);
            rail_merge_bf16_fast<Spec::kNumDomains>(
                dom_bf16, sh_ub, out_ub, slice_cols, active_doms, has_shared, res_ub, has_exit_res);
            notify<PIPE_V, PIPE_MTE3>(kMergeComputeDone, stage);
        } else if (Spec::kCoalescedInt8Wire && col_splits == 1u) {
            for (uint32_t d = 0; d < Spec::kNumDomains; ++d) {
                if (!(active_doms & (1u << d)))
                    continue;
                const auto pkt_load_mode = (d == my_domain)
                    ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                    : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
                auto pkt = rail_return_slot<Spec, ws>(buffer, epoch, d, row, panel);
                copy_gm_to_ub(stage_base + d * Spec::kHalfPacketBytes, pkt,
                              1, Spec::kWireHalfBytes, Spec::kWireHalfBytes, pkt_load_mode);
            }
            notify<PIPE_MTE2, PIPE_V>(kMergeLoadDone, stage);

            wait<PIPE_MTE2, PIPE_V>(kMergeLoadDone, stage);
            rail_merge64_packed_fast<Spec::kNumDomains, Spec::kHalfPacketBytes>(
                stage_base, sh_ub, out_ub, kPanelCols, active_doms, has_shared, res_ub, has_exit_res);
            notify<PIPE_V, PIPE_MTE3>(kMergeComputeDone, stage);
        } else {
            const uint32_t slice_payload_ub = aligned(Spec::kNumDomains * slice_cols, 256u);
            auto q = reinterpret_cast<__ubuf__ int8_t*>(stage_base);
            auto sc = reinterpret_cast<__ubuf__ float*>(stage_base + slice_payload_ub);
            for (uint32_t d = 0; d < Spec::kNumDomains; ++d) {
                if (!(active_doms & (1u << d)))
                    continue;
                const auto pkt_load_mode = (d == my_domain)
                    ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                    : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
                auto pkt = rail_return_slot<Spec, ws>(buffer, epoch, d, row, panel);
                copy_gm_to_ub(q + d * slice_cols, reinterpret_cast<__gm__ int8_t*>(pkt) + c_sub,
                              1, slice_cols, slice_cols, pkt_load_mode);
                copy_gm_to_ub(sc + d * (slice_cols / 64u),
                              reinterpret_cast<__gm__ float*>(pkt + kPanelCols) + (c_sub / 64u),
                              1, slice_cols / 64u, (slice_cols / 64u) * sizeof(float), pkt_load_mode);
            }
            notify<PIPE_MTE2, PIPE_V>(kMergeLoadDone, stage);

            wait<PIPE_MTE2, PIPE_V>(kMergeLoadDone, stage);
            rail_merge64_fast<Spec::kNumDomains>(
                q, sc, sh_ub, out_ub, slice_cols, active_doms, has_shared, res_ub, has_exit_res);
            notify<PIPE_V, PIPE_MTE3>(kMergeComputeDone, stage);
        }

        wait<PIPE_V, PIPE_MTE3>(kMergeComputeDone, stage);
        copy_ub_to_gm(output + static_cast<uint64_t>(row) * kWidth + col_eff, out_ub,
                      1, slice_cols, slice_cols * sizeof(bfloat16_t), kRailWriteThroughShare);
        notify<PIPE_MTE3, PIPE_MTE2>(kMergeStoreDone, stage);
    }
    wait_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
    asc_sync_pipe(PIPE_ALL);
}

// Decoupled Subblock-0 (`AIV0`, 28 cores): End-to-End Panel-0 Return + Immediate Source-Card Merge!
// Runs completely in parallel with AIC/AIV1 Panel-1 FC2 + UB push + Panel-1 pack/send/merge!
template <typename Spec, const auto& ws>
__aicore__ inline void rail_aiv0_panel0_return_and_merge(__gm__ uint8_t* buffer,
                                                         const RailDesc& rdesc,
                                                         uint32_t core_idx,
                                                         uint32_t rows,
                                                         uint64_t epoch) {
    auto ctl = rail_ctl<ws>(buffer);
    const uint32_t my_domain = rdesc.my_domain;
    const uint32_t my_lane = rdesc.my_lane;

    // Wait on purely LOCAL L2 `local_p0_push_done` FIRST in `NORMAL_FIRST_VICTIM` mode so `AIV0` NEVER activates
    // `NOTALLOC_CLEAN` global cache-mode serialization while local `AIC` + `AIV1` are computing `RoutedMoE`!
    comm::wait_until([&]() __aicore__ {
        return asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p0_push_done.value)) >= kNumAICores;
    }, [&]() __aicore__ { comm::print_local_timeout(my_domain); });

    if (core_idx < ws.config.num_ranks) {
        if (core_idx != my_lane) {
            rail_wait_pcie_ge(&ctl->ub_panel_done[0][core_idx].value, epoch, my_domain);
        }
        asc_atomic_add(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p0_ub_done_cnt.value), 1u);
    }
    comm::wait_until([&]() __aicore__ {
        return asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p0_ub_done_cnt.value)) >= ws.config.num_ranks;
    }, [&]() __aicore__ { comm::print_local_timeout(my_domain); });
    asc_sync_data_barrier(DSB_DDR);

    if (core_idx == 0)
        rail_record_cycle_probe<ws, 8>(buffer);

    if constexpr (Spec::kNumDomains == 1) {
        if (rdesc.mirror_lut == nullptr) {
            rail_ep4_direct_reduce_single_panel<Spec, ws>(buffer, rdesc, 0u, core_idx, kNumAICores, rows);
            if (core_idx == 0) {
                rail_record_cycle_probe<ws, 9>(buffer);
                rail_record_cycle_probe<ws, 13>(buffer);
            }
            return;
        }
    }

    rail_pack_and_send_panel<Spec, ws>(buffer, rdesc, 0u, core_idx, kNumAICores, epoch);

    asc_atomic_add(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p0_pack_done.value), 1u);
    comm::wait_until([&]() __aicore__ {
        return asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p0_pack_done.value)) >= kNumAICores;
    }, [&]() __aicore__ { comm::print_local_timeout(my_domain); });
    asc_sync_data_barrier(DSB_DDR);

    if (core_idx < Spec::kNumDomains && core_idx != my_domain) {
        auto peer = rdesc.peer_ptrs[core_idx];
        rail_flush_one_peer<ws>(peer);
        rail_store_remote_cl_uncached(&rail_ctl<ws>(peer)->return_panel_ready[0][my_domain], epoch);
    }
    if (core_idx == 0)
        rail_record_cycle_probe<ws, 9>(buffer);

    if (core_idx < Spec::kNumDomains) {
        if (core_idx != my_domain) {
            rail_wait_pcie_ge(&ctl->return_panel_ready[0][core_idx].value, epoch, my_domain);
        }
        asc_atomic_add(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p0_ret_ready_cnt.value), 1u);
    }
    comm::wait_until([&]() __aicore__ {
        return asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p0_ret_ready_cnt.value)) >= Spec::kNumDomains;
    }, [&]() __aicore__ { comm::print_local_timeout(my_domain); });
    asc_sync_data_barrier(DSB_DDR);

    rail_merge_single_panel<Spec, ws>(buffer, rdesc, 0u, core_idx, kNumAICores, rows, epoch);
    if (core_idx == 0)
        rail_record_cycle_probe<ws, 13>(buffer);
}

// Decoupled Subblock-1 (`AIV1`, 28 cores): Lightweight UB4 Panel-1 Sync + Panel-1 Return + Merge!
// Eliminates global 56-AIV `comm::rank_barrier<ws, 1>` so AIV0 and AIV1 never stall each other!
template <typename Spec, const auto& ws>
__aicore__ inline void rail_aiv1_panel1_return_and_merge(__gm__ uint8_t* buffer,
                                                         const layout::SymBuffer<>& sym_buffer,
                                                         const RailDesc& rdesc,
                                                         uint32_t core_idx,
                                                         uint32_t rows,
                                                         uint64_t epoch) {
    auto ctl = rail_ctl<ws>(buffer);
    const uint32_t my_domain = rdesc.my_domain;
    const uint32_t my_lane = rdesc.my_lane;

    // Drain all Panel-1 UB pushes from `aiv1_epilogue_comm` and announce `ub_panel_done[1][my_lane]`
    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
    asc_atomic_add(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p1_push_done.value), 1u);
    comm::wait_until([&]() __aicore__ {
        return asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p1_push_done.value)) >= kNumAICores;
    }, [&]() __aicore__ { comm::print_local_timeout(my_domain); });
    asc_sync_data_barrier(DSB_DDR);

    if (core_idx < ws.config.num_ranks && core_idx != my_lane) {
        auto peer_ub = sym_buffer.map(buffer, core_idx);
        rail_flush_one_peer<ws>(peer_ub);
        rail_store_remote_cl_uncached(&rail_ctl<ws>(peer_ub)->ub_panel_done[1][my_lane], epoch);
    }

    if (core_idx < ws.config.num_ranks) {
        if (core_idx != my_lane) {
            rail_wait_pcie_ge(&ctl->ub_panel_done[1][core_idx].value, epoch, my_domain);
        }
        asc_atomic_add(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p1_ub_done_cnt.value), 1u);
    }
    comm::wait_until([&]() __aicore__ {
        return asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p1_ub_done_cnt.value)) >= ws.config.num_ranks;
    }, [&]() __aicore__ { comm::print_local_timeout(my_domain); });
    asc_sync_data_barrier(DSB_DDR);

    if (core_idx == 0)
        rail_record_cycle_probe<ws, 11>(buffer);

    if constexpr (Spec::kNumDomains == 1) {
        if (rdesc.mirror_lut == nullptr) {
            rail_ep4_direct_reduce_single_panel<Spec, ws>(buffer, rdesc, 1u, core_idx, kNumAICores, rows);
            if (core_idx == 0) {
                rail_record_cycle_probe<ws, 12>(buffer);
                rail_record_cycle_probe<ws, 14>(buffer);
            }
            return;
        }
    }

    rail_pack_and_send_panel<Spec, ws>(buffer, rdesc, 1u, core_idx, kNumAICores, epoch);

    asc_atomic_add(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p1_pack_done.value), 1u);
    comm::wait_until([&]() __aicore__ {
        return asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p1_pack_done.value)) >= kNumAICores;
    }, [&]() __aicore__ { comm::print_local_timeout(my_domain); });
    asc_sync_data_barrier(DSB_DDR);

    if (core_idx < Spec::kNumDomains && core_idx != my_domain) {
        auto peer = rdesc.peer_ptrs[core_idx];
        rail_flush_one_peer<ws>(peer);
        rail_store_remote_cl_uncached(&rail_ctl<ws>(peer)->return_panel_ready[1][my_domain], epoch);
    }
    if (core_idx == 0)
        rail_record_cycle_probe<ws, 12>(buffer);

    if (core_idx < Spec::kNumDomains) {
        if (core_idx != my_domain) {
            rail_wait_pcie_ge(&ctl->return_panel_ready[1][core_idx].value, epoch, my_domain);
        }
        asc_atomic_add(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p1_ret_ready_cnt.value), 1u);
    }
    comm::wait_until([&]() __aicore__ {
        return asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(&ctl->local_p1_ret_ready_cnt.value)) >= Spec::kNumDomains;
    }, [&]() __aicore__ { comm::print_local_timeout(my_domain); });
    asc_sync_data_barrier(DSB_DDR);

    rail_merge_single_panel<Spec, ws>(buffer, rdesc, 1u, core_idx, kNumAICores, rows, epoch);
    if (core_idx == 0)
        rail_record_cycle_probe<ws, 14>(buffer);
}

// Hybrid Cooperative Panel-1 Return (`W4A4`): All 56 AIVs (`AIV0` after finishing `Panel 0` during `FC2 Panel 1`
// + `AIV1` after finishing `Panel-1` UB4 push) join to cooperatively Pack, PCIe-Send, and Merge `Panel 1` at 2x throughput!
template <typename Spec, const auto& ws>
__aicore__ inline void rail_coop_56aiv_panel1_return_and_merge(__gm__ uint8_t* buffer,
                                                               const layout::SymBuffer<>& sym_buffer,
                                                               const RailDesc& rdesc,
                                                               uint32_t aiv_idx,
                                                               uint32_t rows,
                                                               uint64_t epoch) {
    auto ctl = rail_ctl<ws>(buffer);
    const uint32_t my_domain = rdesc.my_domain;
    const uint32_t my_lane = rdesc.my_lane;

    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_inter_arrive(PIPE_MTE3, 14);
    asc_sync_inter_wait(PIPE_S, 14);

    if (aiv_idx < ws.config.num_ranks && aiv_idx != my_lane) {
        auto peer_ub = sym_buffer.map(buffer, aiv_idx);
        rail_flush_one_peer<ws>(peer_ub);
        rail_store_remote_cl_uncached(&rail_ctl<ws>(peer_ub)->ub_panel_done[1][my_lane], epoch);
    }
    if (aiv_idx < ws.config.num_ranks && aiv_idx != my_lane) {
        rail_wait_pcie_ge(&ctl->ub_panel_done[1][aiv_idx].value, epoch, my_domain);
    }
    asc_sync_pipe(PIPE_ALL);
    asc_sync_inter_arrive(PIPE_MTE3, 14);
    asc_sync_inter_wait(PIPE_S, 14);
    asc_sync_data_barrier(DSB_DDR);

    if (aiv_idx == 0)
        rail_record_cycle_probe<ws, 11>(buffer);

    if constexpr (Spec::kNumDomains == 1) {
        rail_ep4_direct_reduce_single_panel<Spec, ws>(buffer, rdesc, 1u, aiv_idx, kNumAIVs, rows);
        if (aiv_idx == 0) {
            rail_record_cycle_probe<ws, 12>(buffer);
            rail_record_cycle_probe<ws, 14>(buffer);
        }
        return;
    }

    rail_pack_and_send_panel<Spec, ws>(buffer, rdesc, 1u, aiv_idx, kNumAIVs, epoch);

    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_inter_arrive(PIPE_MTE3, 14);
    asc_sync_inter_wait(PIPE_S, 14);

    if (aiv_idx < Spec::kNumDomains && aiv_idx != my_domain) {
        auto peer = rdesc.peer_ptrs[aiv_idx];
        rail_flush_one_peer<ws>(peer);
        rail_store_remote_cl_uncached(&rail_ctl<ws>(peer)->return_panel_ready[1][my_domain], epoch);
        rail_store_remote_cl_uncached(&rail_ctl<ws>(peer)->credit_ack[my_domain], epoch);
    }
    if (aiv_idx == 0)
        rail_record_cycle_probe<ws, 12>(buffer);

    if (aiv_idx < Spec::kNumDomains && aiv_idx != my_domain) {
        rail_wait_pcie_ge(&ctl->return_panel_ready[1][aiv_idx].value, epoch, my_domain);
    }
    asc_sync_pipe(PIPE_ALL);
    asc_sync_inter_arrive(PIPE_MTE3, 14);
    asc_sync_inter_wait(PIPE_S, 14);
    asc_sync_data_barrier(DSB_DDR);

    rail_merge_single_panel<Spec, ws>(buffer, rdesc, 1u, aiv_idx, kNumAIVs, rows, epoch);
    if (aiv_idx == 0)
        rail_record_cycle_probe<ws, 14>(buffer);
}

// Unified 56-AIV Cooperative 2-Panel Return & Merge (`aiv_idx = 0..55`, `num_workers = 56`):
// Used for ALL `W4A8` batches (where `AIV0` `aiv0_weight_pipeline` finishes within ~3-6 us of `AIV1` `aiv1_epilogue_comm`)
// AND small-batch `W4A4` (`rows < 12`), harnessing 100% of the chip's 56 Vector/DMA engines across 512-col subtiles
// with a SINGLE UB4 handshake, a SINGLE PCIe MRd handshake, and ZERO cross-subblock `NOTALLOC_CLEAN` interference!
template <typename Spec, const auto& ws>
__aicore__ inline void rail_unified_56aiv_return_and_merge(__gm__ uint8_t* buffer,
                                                           const layout::SymBuffer<>& sym_buffer,
                                                           const RailDesc& rdesc,
                                                           uint32_t aiv_idx,
                                                           uint32_t rows,
                                                           uint64_t epoch) {
    constexpr uint32_t kMaxRows = Spec::kMaxRows;
    constexpr uint32_t kWidth = Spec::kHidden;
    constexpr uint32_t kPanelCols = Spec::kPanelCols;
    constexpr uint32_t kTopK = Spec::kTopK;

    auto ctl = rail_ctl<ws>(buffer);
    const uint32_t my_domain = rdesc.my_domain;
    const uint32_t my_lane = rdesc.my_lane;

    // 1. Join all 56 AIVs locally and complete ONE unified UB4 flush (publishing BOTH `[0]` & `[1]` for protocol parity!)
    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_inter_arrive(PIPE_MTE3, 14);
    asc_sync_inter_wait(PIPE_S, 14);

    if (aiv_idx < ws.config.num_ranks && aiv_idx != my_lane) {
        auto peer_ub = sym_buffer.map(buffer, aiv_idx);
        rail_flush_one_peer<ws>(peer_ub);
        rail_store_remote_cl_uncached(&rail_ctl<ws>(peer_ub)->ub_panel_done[1][my_lane], epoch);
    }
    if (aiv_idx < ws.config.num_ranks && aiv_idx != my_lane) {
        rail_wait_pcie_ge(&ctl->ub_panel_done[1][aiv_idx].value, epoch, my_domain);
    }
    asc_sync_pipe(PIPE_ALL);
    asc_sync_inter_arrive(PIPE_MTE3, 14);
    asc_sync_inter_wait(PIPE_S, 14);
    asc_sync_data_barrier(DSB_DDR);

    if (aiv_idx == 0) {
        rail_record_cycle_probe<ws, 8>(buffer);
        rail_record_cycle_probe<ws, 11>(buffer);
    }
    rail_wait_mask_ready<Spec, ws>(buffer, my_domain);

    // 2. EP4 (`Spec::kNumDomains == 1`) 56-AIV direct 2-panel 512-col subtile reducer
    if constexpr (Spec::kNumDomains == 1) {
        constexpr uint32_t kMaxInputs = kTopK + 1u;
        constexpr uint32_t kWOff = aligned(kMaxInputs * kPanelCols * static_cast<uint32_t>(sizeof(bfloat16_t)), 256u);
        constexpr uint32_t kResOff = aligned(kWOff + kTopK * static_cast<uint32_t>(sizeof(float)), 256u);
        constexpr uint32_t kDirectStageBytes = aligned(kResOff + kPanelCols * static_cast<uint32_t>(sizeof(bfloat16_t)), 256u);
        static_assert(2 * kDirectStageBytes <= UBSizeBytes - 256u, "EP4 56-AIV direct reduce UB overflow");

        constexpr PipeEvent<PIPE_MTE2, PIPE_V> kDirLoadDone{6};
        constexpr PipeEvent<PIPE_V, PIPE_MTE3> kDirRedDone{6};
        constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kDirStoreDone{6};
        set_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();

        auto output = rdesc.output;
        auto shared_out = rdesc.shared_out;
        auto exit_res = rdesc.exit_residual;
        const bool has_shared = (shared_out != nullptr);
        const bool has_exit_res = (exit_res != nullptr);
        const uint32_t col_splits = ((kPanelCols % 512u == 0u) && (2u * rows * (kPanelCols / 512u) <= 2u * kNumAIVs))
            ? (kPanelCols / 512u)
            : 1u;
        const uint32_t slice_cols = kPanelCols / col_splits;
        const uint32_t total_ep4_tasks = 2u * rows * col_splits;
        uint32_t dstep = 0;

        for (uint32_t dtask = aiv_idx; dtask < total_ep4_tasks; dtask += kNumAIVs) {
            const uint32_t pr = dtask / col_splits;
            const uint32_t panel = pr & 1u;
            const uint32_t row = pr >> 1u;
            const uint32_t col_eff = panel * kPanelCols + (dtask % col_splits) * slice_cols;
            const uint32_t stage = (dstep++) & 1u;
            auto stage_base = reinterpret_cast<__ubuf__ uint8_t*>(stage * kDirectStageBytes);
            auto tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_base);
            auto weights = reinterpret_cast<__ubuf__ float*>(stage_base + kWOff);
            auto res_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_base + kResOff);

            wait<PIPE_MTE3, PIPE_MTE2>(kDirStoreDone, stage);
            uint32_t mask = asc_load_dev(&ctl->local_row_topk_mask[row]);
            if (mask != 0u) {
                for (uint32_t k = 0; k < kTopK; ++k) {
                    if (mask & (1u << k)) {
                        const uint64_t pos = ws.get_combine_m_idx(k, row) * kWidth + col_eff;
                        copy_gm_to_ub(tmp + k * slice_cols, ws.combine_input.get_ptr(buffer, pos),
                                      1, slice_cols, slice_cols * sizeof(bfloat16_t),
                                      asc_load_l2_cache_mode::NOTALLOC_CLEAN);
                    }
                }
                copy_gm_to_ub(weights, ws.input.topk_weights.get_ptr(buffer, row * kTopK),
                              1, kTopK, kTopK * sizeof(float), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            }
            if (has_shared) {
                mask |= (1u << kTopK);
                copy_gm_to_ub(tmp + kTopK * slice_cols, shared_out + static_cast<uint64_t>(row) * kWidth + col_eff,
                              1, slice_cols, slice_cols * sizeof(bfloat16_t));
            }
            if (has_exit_res) {
                copy_gm_to_ub(res_ub, const_cast<__gm__ bfloat16_t*>(exit_res) + static_cast<uint64_t>(row) * kWidth + col_eff,
                              1, slice_cols, slice_cols * sizeof(bfloat16_t));
            }
            notify<PIPE_MTE2, PIPE_V>(kDirLoadDone, stage);

            wait<PIPE_MTE2, PIPE_V>(kDirLoadDone, stage);
            vf_combine_reduce(tmp, has_shared ? (kTopK + 1u) : kTopK, slice_cols, weights, mask, kTopK);
            if (has_exit_res)
                vf_add_exit_residual_bf16(tmp, res_ub, slice_cols);
            notify<PIPE_V, PIPE_MTE3>(kDirRedDone, stage);

            wait<PIPE_V, PIPE_MTE3>(kDirRedDone, stage);
            copy_ub_to_gm(output + static_cast<uint64_t>(row) * kWidth + col_eff, tmp,
                          1, slice_cols, slice_cols * sizeof(bfloat16_t), kRailWriteThroughShare);
            notify<PIPE_MTE3, PIPE_MTE2>(kDirStoreDone, stage);
        }
        wait_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
        asc_sync_pipe(PIPE_ALL);
        if (aiv_idx == 0) {
            rail_record_cycle_probe<ws, 9>(buffer);
            rail_record_cycle_probe<ws, 12>(buffer);
            rail_record_cycle_probe<ws, 13>(buffer);
            rail_record_cycle_probe<ws, 14>(buffer);
        }
        return;
    }

    // 3. 56-AIV Cooperative 2-Panel Pack & Same-Lane PCIe Send (Active-Row Compacted + `{6,3,2,1}` Subtile Divisors)!
    {
        constexpr uint32_t kWeightsOffset = aligned(kTopK * kPanelCols * static_cast<uint32_t>(sizeof(bfloat16_t)), 256u);
        constexpr uint32_t kQuantOffset = aligned(kWeightsOffset + kTopK * static_cast<uint32_t>(sizeof(float)), 256u);
        constexpr uint32_t kScaleOffset = Spec::kCoalescedInt8Wire
            ? (kQuantOffset + kPanelCols)
            : aligned(kQuantOffset + kPanelCols, 256u);
        constexpr uint32_t kPackStageBytes = Spec::kIsReturnBF16
            ? kQuantOffset
            : aligned(kScaleOffset + (kPanelCols / 64u) * static_cast<uint32_t>(sizeof(float)), 256u);
        static_assert(2 * kPackStageBytes <= UBSizeBytes - 256u, "56-AIV Pack UB overflow");

        constexpr PipeEvent<PIPE_MTE2, PIPE_V> kPackLoadDone{6};
        constexpr PipeEvent<PIPE_V, PIPE_MTE3> kPackQuantDone{6};
        constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kPackStoreDone{6};

        uint32_t dom_order[kRailMaxDomains]{};
        uint32_t sd_rows_arr[kRailMaxDomains]{};
        uint64_t bm_lo_arr[kRailMaxDomains]{};
        uint64_t bm_hi_arr[kRailMaxDomains]{};
        uint32_t max_sd_rows = 0u;
        for (uint32_t d_ord = 0; d_ord < Spec::kNumDomains; ++d_ord) {
            const uint32_t d = (my_domain + 1u + d_ord) % Spec::kNumDomains;
            dom_order[d_ord] = d;
            sd_rows_arr[d_ord] = asc_load_dev(&ctl->cached_meta[d].num_rows);
            if (sd_rows_arr[d_ord] > max_sd_rows)
                max_sd_rows = sd_rows_arr[d_ord];
            bm_lo_arr[d_ord] = asc_load_dev(&ctl->cached_meta[d].bitmap_lo);
            bm_hi_arr[d_ord] = asc_load_dev(&ctl->cached_meta[d].bitmap_hi);
        }

        // Zero-UB-stall single-`uint64_t`-GPR compaction for `max_sd_rows <= 4` (`C = 1..16`);
        // zero-loop direct indexing with `pack_splits = 1` (`1`-burst `3264B` `kCoalescedInt8Wire`) for `max_sd_rows > 4` (`B >= 8`)!
        const bool use_reg_compact = (max_sd_rows <= 4u) && (Spec::kNumDomains <= 4u);
        uint64_t packed_active_nibbles = 0ull;
        uint32_t active_1p = 0u;
        if (use_reg_compact) {
            for (uint32_t r = 0u; r < max_sd_rows; ++r) {
                for (uint32_t d_ord = 0u; d_ord < Spec::kNumDomains; ++d_ord) {
                    const uint32_t doff = (d_ord + r) % Spec::kNumDomains;
                    if (r < sd_rows_arr[doff] && (((bm_lo_arr[doff] >> r) & 1ull) != 0ull)) {
                        const uint64_t nib = static_cast<uint64_t>((dom_order[doff] << 2u) | r);
                        packed_active_nibbles |= (nib << (4u * active_1p));
                        ++active_1p;
                    }
                }
            }
        } else {
            active_1p = max_sd_rows * Spec::kNumDomains;
        }
        const uint32_t total_2p = 2u * active_1p;
        const uint32_t pack_splits = use_reg_compact
            ? rail_choose_pack_splits(kPanelCols, Spec::kIsReturnBF16, false, total_2p, kNumAIVs)
            : 1u;
        const uint32_t slice_cols = kPanelCols / pack_splits;
        const uint32_t total_pack_tasks = total_2p * pack_splits;

        set_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
        uint32_t step = 0;

        for (uint32_t ptask = aiv_idx; ptask < total_pack_tasks; ptask += kNumAIVs) {
            uint32_t panel = 0u;
            uint32_t src_dom = 0u;
            uint32_t row = 0u;
            uint32_t c_sub = 0u;
            if (use_reg_compact) {
                const uint32_t task2 = ptask / pack_splits;
                c_sub = (ptask % pack_splits) * slice_cols;
                panel = task2 & 1u;
                const uint32_t task = task2 >> 1u;
                const uint32_t nib = static_cast<uint32_t>((packed_active_nibbles >> (4u * task)) & 0xfu);
                src_dom = nib >> 2u;
                row = nib & 3u;
            } else {
                panel = ptask & 1u;
                const uint32_t item = ptask >> 1u;
                row = item / Spec::kNumDomains;
                const uint32_t doff = ((item % Spec::kNumDomains) + row) % Spec::kNumDomains;
                if (row >= sd_rows_arr[doff])
                    continue;
                const bool row_act = (row < 64u) ? (((bm_lo_arr[doff] >> row) & 1ull) != 0ull)
                                                 : (((bm_hi_arr[doff] >> (row - 64u)) & 1ull) != 0ull);
                if (!row_act)
                    continue;
                src_dom = dom_order[doff];
            }
            const uint32_t col_eff = panel * kPanelCols + c_sub;

            const uint32_t input_idx = src_dom * kMaxRows + row;
            const uint32_t mask = asc_load_dev(&ctl->local_row_topk_mask[input_idx]);
            if (mask == 0u)
                continue;

            const uint32_t stage = (step++) & 1u;
            auto stage_base = reinterpret_cast<__ubuf__ uint8_t*>(stage * kPackStageBytes);
            auto tmp = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_base);
            auto weights = reinterpret_cast<__ubuf__ float*>(stage_base + kWeightsOffset);

            wait<PIPE_MTE3, PIPE_MTE2>(kPackStoreDone, stage);
            for (uint32_t k = 0; k < kTopK; ++k) {
                if (mask & (1u << k)) {
                    const uint64_t pos = ws.get_combine_m_idx(k, input_idx) * kWidth + col_eff;
                    copy_gm_to_ub(tmp + k * slice_cols, ws.combine_input.get_ptr(buffer, pos),
                                  1, slice_cols, slice_cols * sizeof(bfloat16_t),
                                  asc_load_l2_cache_mode::NOTALLOC_CLEAN);
                }
            }
            const auto w_load_mode = (src_dom == my_domain && Spec::kIsWeightsSectorAligned)
                ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
            copy_gm_to_ub(weights, ws.input.topk_weights.get_ptr(buffer, input_idx * kTopK),
                          1, kTopK, kTopK * sizeof(float), w_load_mode);
            notify<PIPE_MTE2, PIPE_V>(kPackLoadDone, stage);

            wait<PIPE_MTE2, PIPE_V>(kPackLoadDone, stage);
            if constexpr (Spec::kIsReturnBF16) {
                vf_combine_reduce(tmp, kTopK, slice_cols, weights, mask, kTopK);
            } else {
                auto q = reinterpret_cast<__ubuf__ int8_t*>(stage_base + kQuantOffset);
                auto sc = reinterpret_cast<__ubuf__ float*>(stage_base + kScaleOffset);
                rail_reduce_and_pack64_fast(tmp, kTopK, slice_cols, weights, mask, q, sc);
            }
            notify<PIPE_V, PIPE_MTE3>(kPackQuantDone, stage);

            wait<PIPE_V, PIPE_MTE3>(kPackQuantDone, stage);
            auto peer = rdesc.peer_ptrs[src_dom];
            auto pkt = rail_return_slot<Spec, ws>(peer, epoch, my_domain, row, panel);
            const auto cache_mode = (src_dom == my_domain)
                ? kRailWriteThroughShare
                : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
            if constexpr (Spec::kIsReturnBF16) {
                copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(pkt) + c_sub, tmp,
                              1, slice_cols, slice_cols * sizeof(bfloat16_t), cache_mode);
            } else if (Spec::kCoalescedInt8Wire && pack_splits == 1u) {
                copy_ub_to_gm(pkt, stage_base + kQuantOffset,
                              1, Spec::kWireHalfBytes, Spec::kWireHalfBytes, cache_mode);
            } else {
                auto q = reinterpret_cast<__ubuf__ int8_t*>(stage_base + kQuantOffset);
                auto sc = reinterpret_cast<__ubuf__ float*>(stage_base + kScaleOffset);
                copy_ub_to_gm(reinterpret_cast<__gm__ int8_t*>(pkt) + c_sub, q,
                              1, slice_cols, slice_cols, cache_mode);
                copy_ub_to_gm(reinterpret_cast<__gm__ float*>(pkt + kPanelCols) + (c_sub / 64u), sc,
                              1, slice_cols / 64u, (slice_cols / 64u) * sizeof(float), cache_mode);
            }
            notify<PIPE_MTE3, PIPE_MTE2>(kPackStoreDone, stage);
        }
        wait_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
    }

    // 4. Single 3-core PCIe MRd flush + clean 56-AIV cross-PCIe wait (ZERO concurrent `NOTALLOC_CLEAN` contention!)
    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_inter_arrive(PIPE_MTE3, 14);
    asc_sync_inter_wait(PIPE_S, 14);

    if (aiv_idx < Spec::kNumDomains && aiv_idx != my_domain) {
        auto peer = rdesc.peer_ptrs[aiv_idx];
        rail_flush_one_peer<ws>(peer);
        rail_store_remote_cl_uncached(&rail_ctl<ws>(peer)->return_panel_ready[1][my_domain], epoch);
        rail_store_remote_cl_uncached(&rail_ctl<ws>(peer)->credit_ack[my_domain], epoch);
    }
    if (aiv_idx == 0) {
        rail_record_cycle_probe<ws, 9>(buffer);
        rail_record_cycle_probe<ws, 12>(buffer);
    }

    if (aiv_idx < Spec::kNumDomains && aiv_idx != my_domain) {
        rail_wait_pcie_ge(&ctl->return_panel_ready[1][aiv_idx].value, epoch, my_domain);
    }
    asc_sync_pipe(PIPE_ALL);
    asc_sync_inter_arrive(PIPE_MTE3, 14);
    asc_sync_inter_wait(PIPE_S, 14);
    asc_sync_data_barrier(DSB_DDR);

    // 5. 56-AIV Cooperative 2-Panel Merge (+ SharedExpert + 0-ULP Exit ResidualAdd)!
    if (rows > 0u) {
        constexpr uint32_t kDomPayloadBytes = Spec::kIsReturnBF16
            ? aligned(Spec::kNumDomains * kPanelCols * static_cast<uint32_t>(sizeof(bfloat16_t)), 256u)
            : (Spec::kCoalescedInt8Wire
                ? aligned(Spec::kNumDomains * Spec::kHalfPacketBytes, 256u)
                : aligned(Spec::kNumDomains * kPanelCols, 256u));
        constexpr uint32_t kDomScaleBytes = (Spec::kIsReturnBF16 || Spec::kCoalescedInt8Wire)
            ? 0u
            : aligned(Spec::kNumDomains * (kPanelCols / 64u) * static_cast<uint32_t>(sizeof(float)), 256u);
        constexpr uint32_t kSharedOffset = kDomPayloadBytes + kDomScaleBytes;
        constexpr uint32_t kResOffset = kSharedOffset + kPanelCols * static_cast<uint32_t>(sizeof(bfloat16_t));
        constexpr uint32_t kOutOffset = kResOffset + kPanelCols * static_cast<uint32_t>(sizeof(bfloat16_t));
        constexpr uint32_t kMergeStageBytes = aligned(kOutOffset + kPanelCols * static_cast<uint32_t>(sizeof(bfloat16_t)), 256u);
        static_assert(2 * kMergeStageBytes <= UBSizeBytes - 256u, "56-AIV Merge UB overflow");

        constexpr PipeEvent<PIPE_MTE2, PIPE_V> kMergeLoadDone{6};
        constexpr PipeEvent<PIPE_V, PIPE_MTE3> kMergeComputeDone{6};
        constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kMergeStoreDone{6};

        auto output = rdesc.output;
        auto shared_out = rdesc.shared_out;
        auto exit_res = rdesc.exit_residual;
        const bool has_shared = (shared_out != nullptr);
        const bool has_exit_res = (exit_res != nullptr);

        // `{6, 3, 2, 1}` subtile merge (`512` cols at `B<=2`, `1024` cols at `C=16 B=4`, `3072`-col 1-burst packed at `B>=5`)!
        const uint32_t col_splits = rail_choose_merge_splits(kPanelCols, Spec::kIsReturnBF16, 2u * rows, kNumAIVs);
        const uint32_t slice_cols = kPanelCols / col_splits;
        const uint32_t total_merge_tasks = 2u * rows * col_splits;

        set_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
        uint32_t mstep = 0;

        for (uint32_t mtask = aiv_idx; mtask < total_merge_tasks; mtask += kNumAIVs) {
            const uint32_t pr = mtask / col_splits;
            const uint32_t panel = pr & 1u;
            const uint32_t row = pr >> 1u;
            const uint32_t c_sub = (mtask % col_splits) * slice_cols;
            const uint32_t col_eff = panel * kPanelCols + c_sub;
            const uint32_t stage = (mstep++) & 1u;
            auto stage_base = reinterpret_cast<__ubuf__ uint8_t*>(stage * kMergeStageBytes);
            auto sh_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_base + kSharedOffset);
            auto res_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_base + kResOffset);
            auto out_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_base + kOutOffset);

            const uint32_t active_doms = asc_load_dev(&ctl->local_row_masks[row]) & 0xffu;

            wait<PIPE_MTE3, PIPE_MTE2>(kMergeStoreDone, stage);
            if (has_shared) {
                copy_gm_to_ub(sh_ub, shared_out + static_cast<uint64_t>(row) * kWidth + col_eff,
                              1, slice_cols, slice_cols * sizeof(bfloat16_t));
            }
            if (has_exit_res) {
                copy_gm_to_ub(res_ub, const_cast<__gm__ bfloat16_t*>(exit_res) + static_cast<uint64_t>(row) * kWidth + col_eff,
                              1, slice_cols, slice_cols * sizeof(bfloat16_t));
            }
            if constexpr (Spec::kIsReturnBF16) {
                auto dom_bf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(stage_base);
                for (uint32_t d = 0; d < Spec::kNumDomains; ++d) {
                    if (!(active_doms & (1u << d)))
                        continue;
                    const auto pkt_load_mode = (d == my_domain)
                        ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                        : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
                    auto pkt = rail_return_slot<Spec, ws>(buffer, epoch, d, row, panel);
                    copy_gm_to_ub(dom_bf16 + d * slice_cols, reinterpret_cast<__gm__ bfloat16_t*>(pkt) + c_sub,
                                  1, slice_cols, slice_cols * sizeof(bfloat16_t), pkt_load_mode);
                }
                notify<PIPE_MTE2, PIPE_V>(kMergeLoadDone, stage);
                wait<PIPE_MTE2, PIPE_V>(kMergeLoadDone, stage);
                rail_merge_bf16_fast<Spec::kNumDomains>(
                    dom_bf16, sh_ub, out_ub, slice_cols, active_doms, has_shared, res_ub, has_exit_res);
                notify<PIPE_V, PIPE_MTE3>(kMergeComputeDone, stage);
            } else if (Spec::kCoalescedInt8Wire && col_splits == 1u) {
                for (uint32_t d = 0; d < Spec::kNumDomains; ++d) {
                    if (!(active_doms & (1u << d)))
                        continue;
                    const auto pkt_load_mode = (d == my_domain)
                        ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                        : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
                    auto pkt = rail_return_slot<Spec, ws>(buffer, epoch, d, row, panel);
                    copy_gm_to_ub(stage_base + d * Spec::kHalfPacketBytes, pkt,
                                  1, Spec::kWireHalfBytes, Spec::kWireHalfBytes, pkt_load_mode);
                }
                notify<PIPE_MTE2, PIPE_V>(kMergeLoadDone, stage);
                wait<PIPE_MTE2, PIPE_V>(kMergeLoadDone, stage);
                rail_merge64_packed_fast<Spec::kNumDomains, Spec::kHalfPacketBytes>(
                    stage_base, sh_ub, out_ub, kPanelCols, active_doms, has_shared, res_ub, has_exit_res);
                notify<PIPE_V, PIPE_MTE3>(kMergeComputeDone, stage);
            } else {
                const uint32_t slice_payload_ub = aligned(Spec::kNumDomains * slice_cols, 256u);
                auto q = reinterpret_cast<__ubuf__ int8_t*>(stage_base);
                auto sc = reinterpret_cast<__ubuf__ float*>(stage_base + slice_payload_ub);
                for (uint32_t d = 0; d < Spec::kNumDomains; ++d) {
                    if (!(active_doms & (1u << d)))
                        continue;
                    const auto pkt_load_mode = (d == my_domain)
                        ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                        : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
                    auto pkt = rail_return_slot<Spec, ws>(buffer, epoch, d, row, panel);
                    copy_gm_to_ub(q + d * slice_cols, reinterpret_cast<__gm__ int8_t*>(pkt) + c_sub,
                                  1, slice_cols, slice_cols, pkt_load_mode);
                    copy_gm_to_ub(sc + d * (slice_cols / 64u),
                                  reinterpret_cast<__gm__ float*>(pkt + kPanelCols) + (c_sub / 64u),
                                  1, slice_cols / 64u, (slice_cols / 64u) * sizeof(float), pkt_load_mode);
                }
                notify<PIPE_MTE2, PIPE_V>(kMergeLoadDone, stage);
                wait<PIPE_MTE2, PIPE_V>(kMergeLoadDone, stage);
                rail_merge64_fast<Spec::kNumDomains>(
                    q, sc, sh_ub, out_ub, slice_cols, active_doms, has_shared, res_ub, has_exit_res);
                notify<PIPE_V, PIPE_MTE3>(kMergeComputeDone, stage);
            }

            wait<PIPE_V, PIPE_MTE3>(kMergeComputeDone, stage);
            copy_ub_to_gm(output + static_cast<uint64_t>(row) * kWidth + col_eff, out_ub,
                          1, slice_cols, slice_cols * sizeof(bfloat16_t), kRailWriteThroughShare);
            notify<PIPE_MTE3, PIPE_MTE2>(kMergeStoreDone, stage);
        }
        wait_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
        asc_sync_pipe(PIPE_ALL);
    }

    if (aiv_idx == 0) {
        rail_record_cycle_probe<ws, 13>(buffer);
        rail_record_cycle_probe<ws, 14>(buffer);
    }
}

// Round-21B Coalesced Full-Row Remote-First Overlapped Exit Next-Layer `input_layernorm`
// + Multi-KB Coalesced Intra-UB2 TP2 (`my_ub_rank` <-> `my_ub_rank ^ 1`) AllGather (`[2*ag_rows, kHidden]`)!
//   - Zero `partial_sq_gm` round-trip, 100% 0-ULP bit-exact `vf_fused_rmsnorm_only_row`, 12 KiB coalesced UB2 bursts!
//   - Pushes `remote_ag_dst` FIRST, signals `ub_tp2_ag_ready` immediately, and writes UB-resident `ub_norm_all` to local
//     `next_ag_out` IN OVERLAP with peer UB2 arrival!
//   - Uses adaptive coalesced burst width (`2 KiB` at `B<=4`, `6 KiB` half-row at `B=8..24`, `12 KiB` full-row at `B>=32`)
//     for `local_ag_inbox -> next_ag_out`, slashing `NOTALLOC_CLEAN` UB2 read transactions by 6x-12x!
// Zeroes `[0 .. num_rows) * Spec::kHidden` BF16 elements in GM across all 56 AIVs.
// Invoked only on idle ranks (`local_skip` or `peer_skipped`) so busy ranks pay strictly 0.00 us.
template <typename Spec>
__aicore__ inline void rail_zero_gm_bf16_rows(__gm__ bfloat16_t* dst,
                                              uint32_t num_rows,
                                              uint32_t aiv_idx) {
    if (dst == nullptr || num_rows == 0u)
        return;
    auto ub_zero = reinterpret_cast<__ubuf__ bfloat16_t*>(0u);
    vf_zero_bf16_row(ub_zero, Spec::kHidden);
    asc_sync_pipe(PIPE_ALL);
    for (uint32_t r = aiv_idx; r < num_rows; r += kNumAIVs) {
        copy_ub_to_gm(dst + static_cast<uint64_t>(r) * Spec::kHidden,
                      ub_zero, 1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t), kRailWriteThroughShare);
    }
    asc_sync_pipe(PIPE_ALL);
}

template <typename Spec, const auto& ws>
__aicore__ inline void rail_tp2_exit_norm_allgather(__gm__ uint8_t* buffer,
                                                    const layout::SymBuffer<>& sym_buffer,
                                                    const RailDesc& rdesc,
                                                    uint32_t aiv_idx,
                                                    uint64_t epoch,
                                                    bool local_skip = false) {
    const uint32_t ag_rows = rdesc.tp2_local_rows;
    const bool has_exit_ag = (rdesc.next_rms_weight != nullptr && rdesc.next_ag_out != nullptr && ag_rows > 0u);
    if (!has_exit_ag) {
        if (!local_skip)
            return;
        // Idle rank on `sublayer` / `sublayer_rs`: deterministically zero uninitialized `empty_like` outputs
        // so downstream layers never observe stale HBM NaN/Inf on padded slices, at 0.00 us cost on busy ranks.
        rail_zero_gm_bf16_rows<Spec>(rdesc.output, rdesc.rows, aiv_idx);
        if (rdesc.residual_out != nullptr && rdesc.residual_out != rdesc.output)
            rail_zero_gm_bf16_rows<Spec>(rdesc.residual_out, rdesc.rows, aiv_idx);
        asc_sync_data_barrier(DSB_DDR);
        return;
    }

    auto ctl = rail_ctl<ws>(buffer);
    const uint32_t my_ub_rank = sym_buffer.rank_idx;
    const uint32_t tp_rank = my_ub_rank & 1u;
    const uint32_t peer_tp_rank = 1u - tp_rank;
    const uint32_t peer_ub_rank = my_ub_rank ^ 1u;
    auto peer_ub = sym_buffer.map(buffer, peer_ub_rank);
    auto remote_ag_dst = rail_tp2_ag_slot<Spec, ws>(peer_ub, epoch);
    auto local_ag_inbox = rail_tp2_ag_slot<Spec, ws>(buffer, epoch);
    const uint64_t ag_epoch_base = epoch << 1u;
    const uint64_t my_ag_tag = ag_epoch_base | (local_skip ? 1ull : 0ull);

    // Wait for all 56 AIVs to finish `rail_merge` stores into `rdesc.output`
    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_inter_arrive(PIPE_MTE3, 14);
    asc_sync_inter_wait(PIPE_S, 14);

    constexpr uint32_t kBf16RowBytes = aligned(Spec::kHidden * static_cast<uint32_t>(sizeof(bfloat16_t)), 256u);
    constexpr uint32_t kMaxRowsPerAiv = ceil_div(Spec::kMaxRows, kNumAIVs);
    constexpr uint32_t kXStageOff = kBf16RowBytes;
    constexpr uint32_t kNormAllOff = kXStageOff + 2u * kBf16RowBytes;
    static_assert(kNormAllOff + kMaxRowsPerAiv * kBf16RowBytes <= UBSizeBytes - 256u,
                  "TP2 coalesced remote-first exit norm+AG UB overflow");

    if (local_skip) {
        // Idle rank on `sublayer_ag`: skip RMSNorm and remote UB2 payload write, immediately publish
        // skip-encoded UB2 tag `((epoch << 1) | 1)` so an active TP peer never deadlocks, and zero local
        // outputs in overlap with peer arrival.
        if (aiv_idx == 0u) {
            rail_store_remote_cl_uncached(&rail_ctl<ws>(peer_ub)->ub_tp2_ag_ready, my_ag_tag);
        }
        rail_zero_gm_bf16_rows<Spec>(rdesc.output, rdesc.rows, aiv_idx);
        if (rdesc.residual_out != nullptr && rdesc.residual_out != rdesc.output)
            rail_zero_gm_bf16_rows<Spec>(rdesc.residual_out, rdesc.rows, aiv_idx);
        rail_zero_gm_bf16_rows<Spec>(
            rdesc.next_ag_out + static_cast<uint64_t>(tp_rank * ag_rows) * Spec::kHidden, ag_rows, aiv_idx);
    } else {
        constexpr float kInvWidth = 1.0f / static_cast<float>(Spec::kHidden);
        auto ub_gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(0u);

        // Phase 1: Normalize owned rows into UB-resident `ub_norm_all` and push ONLY `remote_ag_dst` (12 KiB coalesced!) first!
        if (aiv_idx < ag_rows) {
            copy_gm_to_ub(ub_gamma, const_cast<__gm__ bfloat16_t*>(rdesc.next_rms_weight),
                          1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t),
                          asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            asc_sync_pipe(PIPE_ALL);

            constexpr PipeEvent<PIPE_MTE2, PIPE_V> kAgNormLoadDone{6};
            constexpr PipeEvent<PIPE_V, PIPE_MTE3> kAgNormComputeDone{6};
            constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kAgNormStoreDone{6};
            set_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
            uint32_t rstep = 0u;

            for (uint32_t r = aiv_idx; r < ag_rows; r += kNumAIVs) {
                const uint32_t slot = rstep++;
                const uint32_t stage = slot & 1u;
                auto ub_x = reinterpret_cast<__ubuf__ bfloat16_t*>(kXStageOff + stage * kBf16RowBytes);
                auto ub_norm = reinterpret_cast<__ubuf__ bfloat16_t*>(kNormAllOff + slot * kBf16RowBytes);

                wait<PIPE_MTE3, PIPE_MTE2>(kAgNormStoreDone, stage);
                copy_gm_to_ub(ub_x, rdesc.output + static_cast<uint64_t>(r) * Spec::kHidden,
                              1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t),
                              asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                notify<PIPE_MTE2, PIPE_V>(kAgNormLoadDone, stage);
                wait<PIPE_MTE2, PIPE_V>(kAgNormLoadDone, stage);

                vf_fused_rmsnorm_only_row(ub_x, ub_x, ub_gamma, ub_norm, Spec::kHidden, kInvWidth, rdesc.next_rms_eps, false);
                notify<PIPE_V, PIPE_MTE3>(kAgNormComputeDone, stage);
                wait<PIPE_V, PIPE_MTE3>(kAgNormComputeDone, stage);

                copy_ub_to_gm(remote_ag_dst + static_cast<uint64_t>(r) * Spec::kHidden,
                              ub_norm, 1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t),
                              asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                notify<PIPE_MTE3, PIPE_MTE2>(kAgNormStoreDone, stage);
            }
            wait_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
        }

        asc_sync_pipe(PIPE_ALL);
        asc_sync_data_barrier(DSB_DDR);
        asc_sync_inter_arrive(PIPE_MTE3, 14);
        asc_sync_inter_wait(PIPE_S, 14);

        // Phase 2: Flush & signal UB2 peer IMMEDIATELY on `aiv_idx == 0`, while writing UB-resident `ub_norm_all`
        //          to local `next_ag_out` (12 KiB coalesced!) in 100% overlap with peer UB2 arrival!
        if (aiv_idx == 0u) {
            rail_flush_one_peer<ws>(peer_ub);
            rail_store_remote_cl_uncached(&rail_ctl<ws>(peer_ub)->ub_tp2_ag_ready, my_ag_tag);
        }
        if (aiv_idx < ag_rows) {
            uint32_t slot = 0u;
            for (uint32_t r = aiv_idx; r < ag_rows; r += kNumAIVs, ++slot) {
                auto ub_norm = reinterpret_cast<__ubuf__ bfloat16_t*>(kNormAllOff + slot * kBf16RowBytes);
                copy_ub_to_gm(rdesc.next_ag_out + static_cast<uint64_t>(tp_rank * ag_rows + r) * Spec::kHidden,
                              ub_norm, 1, Spec::kHidden, Spec::kHidden * sizeof(bfloat16_t), kRailWriteThroughShare);
            }
        }
    }

    if (aiv_idx == 0u) {
        const uint64_t peer_tag = rail_wait_pcie_ge_ret(&ctl->ub_tp2_ag_ready.value, ag_epoch_base, rdesc.my_domain);
        asc_store_dev(&ctl->local_tp2_peer_skipped.value, peer_tag & 1ull);
    }
    asc_sync_pipe(PIPE_ALL);
    asc_sync_inter_arrive(PIPE_MTE3, 14);
    asc_sync_inter_wait(PIPE_S, 14);
    asc_sync_data_barrier(DSB_DDR);

    // Phase 3: If peer was idle (`peer_skipped`), zero peer's slice locally; otherwise run adaptive multi-KB
    //          coalesced 56-AIV copy (`local_ag_inbox` -> `next_ag_out[peer_tp_rank ...]`).
    if (asc_load_dev(&ctl->local_tp2_peer_skipped.value) != 0ull) {
        rail_zero_gm_bf16_rows<Spec>(
            rdesc.next_ag_out + static_cast<uint64_t>(peer_tp_rank * ag_rows) * Spec::kHidden, ag_rows, aiv_idx);
        asc_sync_data_barrier(DSB_DDR);
        return;
    }

    const uint32_t chunks_per_row = (ag_rows > kNumAICores)
        ? 1u
        : ((2u * ag_rows >= 16u) ? 2u : (Spec::kHidden / 1024u));
    const uint32_t chunk_cols = Spec::kHidden / chunks_per_row;
    const uint32_t chunk_bytes = chunk_cols * static_cast<uint32_t>(sizeof(bfloat16_t));
    const uint32_t total_chunks = ag_rows * chunks_per_row;
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kAgLoadDone{6};
    constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kAgStoreDone{6};
    set_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
    uint32_t cstep = 0u;
    for (uint32_t cid = aiv_idx; cid < total_chunks; cid += kNumAIVs) {
        const uint32_t r = cid / chunks_per_row;
        const uint32_t c_off = (cid % chunks_per_row) * chunk_cols;
        const uint32_t stage = (cstep++) & 1u;
        auto ub_chunk = reinterpret_cast<__ubuf__ bfloat16_t*>(kXStageOff + stage * kBf16RowBytes);
        wait<PIPE_MTE3, PIPE_MTE2>(kAgStoreDone, stage);
        copy_gm_to_ub(ub_chunk, local_ag_inbox + static_cast<uint64_t>(r) * Spec::kHidden + c_off,
                      1, chunk_cols, chunk_bytes,
                      asc_load_l2_cache_mode::NOTALLOC_CLEAN);
        notify<PIPE_MTE2, PIPE_MTE3>(kAgLoadDone, stage);
        wait<PIPE_MTE2, PIPE_MTE3>(kAgLoadDone, stage);
        copy_ub_to_gm(rdesc.next_ag_out + static_cast<uint64_t>(peer_tp_rank * ag_rows + r) * Spec::kHidden + c_off,
                      ub_chunk, 1, chunk_cols, chunk_bytes, kRailWriteThroughShare);
        notify<PIPE_MTE3, PIPE_MTE2>(kAgStoreDone, stage);
    }
    wait_flags<PIPE_MTE3, PIPE_MTE2, 2, 6>();
    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
}

// Rejoin all 56 AIVs, release cross-PCIe & intra-island UB4 epoch credits (if not early-acked),
// and clear only the active `[0 .. active_progress_blocks)` progress counters!
template <typename Spec, const auto& ws>
__aicore__ inline void rail_finalize_epoch(__gm__ uint8_t* buffer,
                                           const layout::SymBuffer<>& sym_buffer,
                                           const RailDesc& rdesc,
                                           uint32_t aiv_idx,
                                           uint64_t epoch,
                                           uint32_t active_progress_blocks = ws.num_progress_counters_per_stage,
                                           bool early_credit_sent = false) {
    (void)sym_buffer;
    auto ctl = rail_ctl<ws>(buffer);
    asc_sync_pipe(PIPE_ALL);
    asc_sync_inter_arrive(PIPE_MTE3, 14);
    asc_sync_inter_wait(PIPE_S, 14);

    if constexpr (Spec::kNumDomains > 1) {
        if (!early_credit_sent) {
            const uint32_t my_domain = rdesc.my_domain;
            if (aiv_idx < Spec::kNumDomains && aiv_idx != my_domain) {
                auto peer_ctl = rail_ctl<ws>(rdesc.peer_ptrs[aiv_idx]);
                rail_store_remote_cl_uncached(&peer_ctl->credit_ack[my_domain], epoch);
            }
        }
    }

    const uint32_t slots_to_clear = min(active_progress_blocks, static_cast<uint32_t>(ws.num_progress_counters_per_stage));
    if (slots_to_clear > 0u) {
        const uint32_t total_active_counters = static_cast<uint32_t>(layout::kNumProgressStages) * slots_to_clear;
        for (uint32_t i = aiv_idx; i < total_active_counters; i += kNumAIVs) {
            const uint32_t stg = i / slots_to_clear;
            const uint32_t off = i % slots_to_clear;
            asc_store_dev(ws.progress.blocks.get_ptr(buffer, stg * ws.num_progress_counters_per_stage + off), uint32_t{0});
        }
    }
    if (aiv_idx < kNumAICores) {
        asc_store_dev(ws.progress.num_issued_gemms.get_ptr(buffer, aiv_idx), uint8_t{0});
        asc_store_dev(ws.progress.metadata_ready.get_ptr(buffer, aiv_idx), uint8_t{0});
    }
    if (aiv_idx == 0) {
        asc_store_dev(&ctl->persistent_epoch.value, epoch);
        asc_store_dev(&ctl->current_epoch.value, uint64_t{0});
    }
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_pipe(PIPE_ALL);
    if (aiv_idx == 0)
        rail_record_cycle_probe<ws, 15>(buffer);
}

} // namespace deep_gemm::mega_moe
