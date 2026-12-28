#pragma once

// DeepGEMM-Ascend Low-Latency & Full MoE Sublayer Single-Kernel Fusion Primitives for Ascend 950PR (dav-3510):
//   1. `vf_fused_rmsnorm_only_row`:
//      0-spill (`0 B` VF stack on CANN 9.2 & CANN 9.3!) single-UB-pass `[Add]RMSNorm + ResidualOut -> ub_norm_bf16`.
//   2. `vf_mega_gate_scores_and_topk`:
//      0-spill (`0 B` VF stack, 0 `vector_store_unalign`) register-resident 256B SIMD router scoring
//      (`softmax` / `sigmoid` / `sqrtsoftplus`) + `e_score_correction_bias`
//      + exact register-resident SIMD Top-K with strict lower-index tie-breaking!

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/mxfp4_quant_simd.hpp>

#include <c_api/asc_simd.h>

namespace deep_gemm::mega_moe {

enum class RouterScoringMode : uint32_t {
    kSoftmax = 0,       // exp(x - max) / sum(exp(x - max))
    kSigmoid = 1,       // 1 / (1 + exp(-x))
    kSqrtSoftplus = 2,  // sqrt(log(1 + exp(x))) with x>20 & x<-15 asymptotics
};

__simd_vf__ inline void vf_sub_self_zero_bf16(__ubuf__ bfloat16_t* dst, uint32_t width) {
    const auto m16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    for (uint32_t col = 0; col < width; col += 128)
        asc_storealign(dst + col, zero_bf16, m16);
}

// Single-pass Fused `[Add]RMSNorm + ResidualOut -> ub_norm_bf16` (0 `vector_store_unalign`, 0 B VF stack on CANN 9.2 & 9.3!).
__simd_vf__ inline void vf_fused_rmsnorm_only_row(
    __ubuf__ bfloat16_t* x_bf16,
    __ubuf__ bfloat16_t* res_in_out_bf16, // input residual if has_res_in; receives bf16(x + res)
    __ubuf__ const bfloat16_t* gamma_bf16,
    __ubuf__ bfloat16_t* norm_out_bf16,   // receives normalized BF16 row in UB
    uint32_t width,
    float inv_width,
    float eps,
    bool has_res_in) {
    const auto m32 = asc_create_mask_b32(PAT_ALL);
    const auto m16 = asc_create_mask_b16(PAT_ALL);

    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_float acc0, acc1, one_f32;
    asc_duplicate_scalar(acc0, 0.0f);
    asc_duplicate_scalar(acc1, 0.0f);
    asc_duplicate_scalar(one_f32, 1.0f);

    // Pass 1 over UB (`10-12 KiB`): optional `r = bf16(x + res_in)` + exact FP32 sum-of-squares
    auto x_work = has_res_in ? res_in_out_bf16 : x_bf16;
    for (uint32_t col = 0; col < width; col += 128) {
        vector_bfloat16_t xv;
        vector_float f0, f1;
        asc_loadalign(xv, x_bf16 + col);
        if (has_res_in) {
            vector_bfloat16_t rv, r_lo, r_hi, r_packed, unused;
            vector_float rf0, rf1;
            asc_loadalign(rv, res_in_out_bf16 + col);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0),
                      reinterpret_cast<vector_bfloat16_t&>(f1), zero_bf16, xv);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(rf0),
                      reinterpret_cast<vector_bfloat16_t&>(rf1), zero_bf16, rv);
            asc_add(f0, f0, rf0, m32);
            asc_add(f1, f1, rf1, m32);
            asc_float2bfloat16_rn(r_lo, f0, m32, ASC_POSITION_EVEN);
            asc_float2bfloat16_rn(r_hi, f1, m32, ASC_POSITION_EVEN);
            asc_deintlv(r_packed, unused, r_lo, r_hi);
            asc_storealign(res_in_out_bf16 + col, r_packed, m16);
            // Match `npu_add_rms_norm` bit-for-bit: RMSNorm consumes the rounded BF16 residual_out!
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0),
                      reinterpret_cast<vector_bfloat16_t&>(f1), zero_bf16, r_packed);
        } else {
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0),
                      reinterpret_cast<vector_bfloat16_t&>(f1), zero_bf16, xv);
        }
        asc_mula(acc0, f0, f0, m32);
        asc_mula(acc1, f1, f1, m32);
    }

    vector_float sum_v, rstd_v;
    asc_add(acc0, acc0, acc1, m32);
    asc_reduce_sum(sum_v, acc0, m32);
    asc_duplicate(sum_v, sum_v, m32);
    asc_mul_scalar(sum_v, sum_v, inv_width, m32);
    asc_add_scalar(sum_v, sum_v, eps, m32);
    asc_sqrt(rstd_v, sum_v, m32);
    asc_div(rstd_v, one_f32, rstd_v, m32);

    // Pass 2 over UB: normalize, multiply by `gamma_bf16`, round to `y_bf16`, store in `norm_out_bf16`
    for (uint32_t col = 0; col < width; col += 128) {
        vector_bfloat16_t xv, gv, y_lo_disp, y_hi_disp, y_packed, unused;
        vector_float x0, x1, g0, g1;
        asc_loadalign(xv, x_work + col);
        asc_loadalign(gv, const_cast<__ubuf__ bfloat16_t*>(gamma_bf16 + col));
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(x0),
                  reinterpret_cast<vector_bfloat16_t&>(x1), zero_bf16, xv);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(g0),
                  reinterpret_cast<vector_bfloat16_t&>(g1), zero_bf16, gv);
        asc_mul(x0, x0, rstd_v, m32);
        asc_mul(x1, x1, rstd_v, m32);
        asc_mul(x0, x0, g0, m32);
        asc_mul(x1, x1, g1, m32);
        asc_float2bfloat16_rn(y_lo_disp, x0, m32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(y_hi_disp, x1, m32, ASC_POSITION_EVEN);
        asc_deintlv(y_packed, unused, y_lo_disp, y_hi_disp);
        asc_storealign(norm_out_bf16 + col, y_packed, m16);
    }
}

// 56-AIV Subtile-Parallel RMSNorm Pass 1: exact FP32 sum-of-squares for one 512-col BF16 chunk (0 B VF stack).
__simd_vf__ inline void vf_rmsnorm_chunk_sumsq_f32(
    __ubuf__ const bfloat16_t* x_chunk,
    __ubuf__ float* sum_out_ub,
    uint32_t slice_cols) {
    const auto m32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_float acc0, acc1, sum_v;
    asc_duplicate_scalar(acc0, 0.0f);
    asc_duplicate_scalar(acc1, 0.0f);

    for (uint32_t col = 0; col < slice_cols; col += 128) {
        vector_bfloat16_t xv;
        vector_float f0, f1;
        asc_loadalign(xv, const_cast<__ubuf__ bfloat16_t*>(x_chunk + col));
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0),
                  reinterpret_cast<vector_bfloat16_t&>(f1), zero_bf16, xv);
        asc_mula(acc0, f0, f0, m32);
        asc_mula(acc1, f1, f1, m32);
    }
    asc_add(acc0, acc0, acc1, m32);
    asc_reduce_sum(sum_v, acc0, m32);
    asc_storealign(sum_out_ub, sum_v, m32);
}

// 56-AIV Subtile-Parallel RMSNorm Pass 2: scale UB-resident 512-col BF16 chunk by `gamma * rstd` (0 B VF stack).
__simd_vf__ inline void vf_rmsnorm_scale_chunk_bf16(
    __ubuf__ const bfloat16_t* x_chunk,
    __ubuf__ const bfloat16_t* gamma_chunk,
    __ubuf__ bfloat16_t* norm_out_chunk,
    uint32_t slice_cols,
    float row_sum_sq,
    float inv_width,
    float eps) {
    const auto m32 = asc_create_mask_b32(PAT_ALL);
    const auto m16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_float sum_v, rstd_v, one_f32;
    asc_duplicate_scalar(one_f32, 1.0f);
    asc_duplicate_scalar(sum_v, row_sum_sq);
    asc_mul_scalar(sum_v, sum_v, inv_width, m32);
    asc_add_scalar(sum_v, sum_v, eps, m32);
    asc_sqrt(rstd_v, sum_v, m32);
    asc_div(rstd_v, one_f32, rstd_v, m32);

    for (uint32_t col = 0; col < slice_cols; col += 128) {
        vector_bfloat16_t xv, gv, y_lo_disp, y_hi_disp, y_packed, unused;
        vector_float x0, x1, g0, g1;
        asc_loadalign(xv, const_cast<__ubuf__ bfloat16_t*>(x_chunk + col));
        asc_loadalign(gv, const_cast<__ubuf__ bfloat16_t*>(gamma_chunk + col));
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(x0),
                  reinterpret_cast<vector_bfloat16_t&>(x1), zero_bf16, xv);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(g0),
                  reinterpret_cast<vector_bfloat16_t&>(g1), zero_bf16, gv);
        asc_mul(x0, x0, rstd_v, m32);
        asc_mul(x1, x1, rstd_v, m32);
        asc_mul(x0, x0, g0, m32);
        asc_mul(x1, x1, g1, m32);
        asc_float2bfloat16_rn(y_lo_disp, x0, m32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(y_hi_disp, x1, m32, ASC_POSITION_EVEN);
        asc_deintlv(y_packed, unused, y_lo_disp, y_hi_disp);
        asc_storealign(norm_out_chunk + col, y_packed, m16);
    }
}

// 1. Zero-spill (`0 B` VF stack under `--cce-disable-vf-stack-reserved-ubuf`) 256B SIMD router scoring!
// Uses runtime `num_experts` loop bound + `#pragma nounroll` so `-enable-hiipu-vf-loop-unroll` never
// blows the 8 `vector_bool` predicate registers on `dav-3510`.
template <uint32_t kLogicalExperts = 0u>
__simd_vf__ inline void vf_mega_gate_scores_only(
    __ubuf__ float* logits,
    __ubuf__ const float* bias,
    __ubuf__ float* out_scores,
    __ubuf__ float* ub_biased,
    uint32_t num_experts,
    uint32_t scoring_mode,
    bool has_bias) {
    constexpr bool kHasTailMask = (kLogicalExperts == 0u) || ((kLogicalExperts % 64u) != 0u);
    const auto m_all = asc_create_mask_b32(PAT_ALL);

    vector_float zero_f, one_f, neg_inf_v;
    asc_duplicate_scalar(zero_f, 0.0f);
    asc_duplicate_scalar(one_f, 1.0f);
    asc_duplicate_scalar(neg_inf_v, -3.402823466e38f);

    vector_int32_t base_arange;
    asc_arange(base_arange, 0);

    if (scoring_mode == static_cast<uint32_t>(RouterScoringMode::kSoftmax)) {
        vector_float vmax_acc = neg_inf_v;
        #pragma nounroll
        for (uint32_t col = 0; col < num_experts; col += 64u) {
            vector_float x;
            asc_loadalign(x, logits + col);
            if constexpr (kHasTailMask) {
                if (col + 64u > num_experts) {
                    vector_int32_t idx_v;
                    vector_bool valid_m;
                    asc_add_scalar(idx_v, base_arange, static_cast<int32_t>(col), m_all);
                    asc_lt_scalar(valid_m, idx_v, static_cast<int32_t>(num_experts), m_all);
                    asc_select(x, x, neg_inf_v, valid_m);
                }
            }
            asc_storealign(ub_biased + col, x, m_all);
            asc_max(vmax_acc, vmax_acc, x, m_all);
        }
        vector_float gmax, vsum_acc = zero_f;
        asc_reduce_max(gmax, vmax_acc, m_all);
        asc_duplicate(gmax, gmax, m_all);
        #pragma nounroll
        for (uint32_t col = 0; col < num_experts; col += 64u) {
            vector_float x, ex;
            asc_loadalign(x, ub_biased + col);
            asc_sub(x, x, gmax, m_all);
            asc_exp(ex, x, m_all);
            if constexpr (kHasTailMask) {
                if (col + 64u > num_experts) {
                    vector_int32_t idx_v;
                    vector_bool valid_m;
                    asc_add_scalar(idx_v, base_arange, static_cast<int32_t>(col), m_all);
                    asc_lt_scalar(valid_m, idx_v, static_cast<int32_t>(num_experts), m_all);
                    asc_select(ex, ex, zero_f, valid_m);
                }
            }
            asc_storealign(ub_biased + col, ex, m_all);
            asc_add(vsum_acc, vsum_acc, ex, m_all);
        }
        vector_float gsum;
        asc_reduce_sum(gsum, vsum_acc, m_all);
        asc_duplicate(gsum, gsum, m_all);
        #pragma nounroll
        for (uint32_t col = 0; col < num_experts; col += 64u) {
            vector_float ex, sc, bs_v;
            asc_loadalign(ex, ub_biased + col);
            asc_div(sc, ex, gsum, m_all);
            asc_storealign(out_scores + col, sc, m_all);
            if (has_bias) {
                vector_float bv;
                asc_loadalign(bv, const_cast<__ubuf__ float*>(bias + col));
                asc_add(bs_v, sc, bv, m_all);
            } else {
                bs_v = sc;
            }
            if constexpr (kHasTailMask) {
                if (col + 64u > num_experts) {
                    vector_int32_t idx_v;
                    vector_bool valid_m;
                    asc_add_scalar(idx_v, base_arange, static_cast<int32_t>(col), m_all);
                    asc_lt_scalar(valid_m, idx_v, static_cast<int32_t>(num_experts), m_all);
                    asc_select(bs_v, bs_v, neg_inf_v, valid_m);
                }
            }
            asc_storealign(ub_biased + col, bs_v, m_all);
        }
    } else if (scoring_mode == static_cast<uint32_t>(RouterScoringMode::kSigmoid)) {
        #pragma nounroll
        for (uint32_t col = 0; col < num_experts; col += 64u) {
            vector_float x, ex_neg, sc, bs_v;
            asc_loadalign(x, logits + col);
            asc_exp_sub(ex_neg, zero_f, x, m_all);
            asc_add_scalar(ex_neg, ex_neg, 1.0f, m_all);
            asc_div(sc, one_f, ex_neg, m_all);
            asc_storealign(out_scores + col, sc, m_all);
            if (has_bias) {
                vector_float bv;
                asc_loadalign(bv, const_cast<__ubuf__ float*>(bias + col));
                asc_add(bs_v, sc, bv, m_all);
            } else {
                bs_v = sc;
            }
            if constexpr (kHasTailMask) {
                if (col + 64u > num_experts) {
                    vector_int32_t idx_v;
                    vector_bool valid_m;
                    asc_add_scalar(idx_v, base_arange, static_cast<int32_t>(col), m_all);
                    asc_lt_scalar(valid_m, idx_v, static_cast<int32_t>(num_experts), m_all);
                    asc_select(bs_v, bs_v, neg_inf_v, valid_m);
                }
            }
            asc_storealign(ub_biased + col, bs_v, m_all);
        }
    } else {
        #pragma nounroll
        for (uint32_t col = 0; col < num_experts; col += 64u) {
            vector_float x, x_clamped, ex, sp, sp_sqrt, x_pos, x_pos_sqrt, half_x, exp_half, sc, bs_v;
            vector_bool gt_hi, lt_lo;
            asc_loadalign(x, logits + col);
            asc_gt_scalar(gt_hi, x, 20.0f, m_all);
            asc_lt_scalar(lt_lo, x, -15.0f, m_all);

            asc_min_scalar(x_clamped, x, 20.0f, m_all);
            asc_max_scalar(x_clamped, x_clamped, -20.0f, m_all);
            asc_exp(ex, x_clamped, m_all);
            asc_add_scalar(sp, ex, 1.0f, m_all);
            asc_ln(sp, sp, m_all);
            asc_max_scalar(sp, sp, 0.0f, m_all);
            asc_sqrt(sp_sqrt, sp, m_all);

            asc_max_scalar(x_pos, x, 0.0f, m_all);
            asc_sqrt(x_pos_sqrt, x_pos, m_all);

            asc_mul_scalar(half_x, x, 0.5f, m_all);
            asc_min_scalar(half_x, half_x, 0.0f, m_all);
            asc_exp(exp_half, half_x, m_all);

            asc_select(sc, x_pos_sqrt, sp_sqrt, gt_hi);
            asc_select(sc, exp_half, sc, lt_lo);
            asc_storealign(out_scores + col, sc, m_all);
            if (has_bias) {
                vector_float bv;
                asc_loadalign(bv, const_cast<__ubuf__ float*>(bias + col));
                asc_add(bs_v, sc, bv, m_all);
            } else {
                bs_v = sc;
            }
            if constexpr (kHasTailMask) {
                if (col + 64u > num_experts) {
                    vector_int32_t idx_v;
                    vector_bool valid_m;
                    asc_add_scalar(idx_v, base_arange, static_cast<int32_t>(col), m_all);
                    asc_lt_scalar(valid_m, idx_v, static_cast<int32_t>(num_experts), m_all);
                    asc_select(bs_v, bs_v, neg_inf_v, valid_m);
                }
            }
            asc_storealign(ub_biased + col, bs_v, m_all);
        }
    }
}

// 2. Pure Register-Resident, Zero-Spill (`0 B` VF stack under `--cce-disable-vf-stack-reserved-ubuf`),
//    Zero-UB-RAW-Hazard 256B SIMD Top-K selector!
// Loads `b0..b7` into named SSA vector registers ONCE before the `#pragma nounroll` `k` loop (zero C-array
// `alloca`, zero in-loop `VSTI -> VLDI` UB SRAM RAW hazard, single `VLOOPV2_V310` hardware loop)!
template <uint32_t kGateStride>
__simd_vf__ inline void vf_mega_gate_topk_only(
    __ubuf__ const float* ub_biased,
    __ubuf__ int32_t* out_topk_ids,
    uint32_t topk) {
    static_assert(kGateStride % 64u == 0u && kGateStride >= 64u && kGateStride <= 512u,
                  "kGateStride must be a multiple of 64 in [64 .. 512]");
    constexpr uint32_t kNumVecs = kGateStride / 64u;
    const auto m_all = asc_create_mask_b32(PAT_ALL);

    vector_float neg_inf_v;
    asc_duplicate_scalar(neg_inf_v, -3.402823466e38f);

    vector_int32_t base_arange, inf_idx_v, topk_vec;
    asc_arange(base_arange, 0);
    asc_duplicate_scalar(inf_idx_v, static_cast<int32_t>(0x7fffffff));
    asc_duplicate_scalar(topk_vec, static_cast<int32_t>(-1));

    // Load biased scores ONCE into named SSA vector registers (no C-array `alloca`, no in-loop UB VSTI->VLDI!)
    vector_float b0, b1, b2, b3, b4, b5, b6, b7;
    asc_loadalign(b0, const_cast<__ubuf__ float*>(ub_biased + 0u * 64u));
    if constexpr (kNumVecs > 1u) asc_loadalign(b1, const_cast<__ubuf__ float*>(ub_biased + 1u * 64u));
    if constexpr (kNumVecs > 2u) asc_loadalign(b2, const_cast<__ubuf__ float*>(ub_biased + 2u * 64u));
    if constexpr (kNumVecs > 3u) asc_loadalign(b3, const_cast<__ubuf__ float*>(ub_biased + 3u * 64u));
    if constexpr (kNumVecs > 4u) asc_loadalign(b4, const_cast<__ubuf__ float*>(ub_biased + 4u * 64u));
    if constexpr (kNumVecs > 5u) asc_loadalign(b5, const_cast<__ubuf__ float*>(ub_biased + 5u * 64u));
    if constexpr (kNumVecs > 6u) asc_loadalign(b6, const_cast<__ubuf__ float*>(ub_biased + 6u * 64u));
    if constexpr (kNumVecs > 7u) asc_loadalign(b7, const_cast<__ubuf__ float*>(ub_biased + 7u * 64u));

    #pragma nounroll
    for (uint32_t k = 0; k < topk; ++k) {
        vector_float vmax = b0;
        if constexpr (kNumVecs > 1u) asc_max(vmax, vmax, b1, m_all);
        if constexpr (kNumVecs > 2u) asc_max(vmax, vmax, b2, m_all);
        if constexpr (kNumVecs > 3u) asc_max(vmax, vmax, b3, m_all);
        if constexpr (kNumVecs > 4u) asc_max(vmax, vmax, b4, m_all);
        if constexpr (kNumVecs > 5u) asc_max(vmax, vmax, b5, m_all);
        if constexpr (kNumVecs > 6u) asc_max(vmax, vmax, b6, m_all);
        if constexpr (kNumVecs > 7u) asc_max(vmax, vmax, b7, m_all);

        vector_float gmax;
        asc_reduce_max(gmax, vmax, m_all);
        asc_duplicate(gmax, gmax, m_all);

        vector_int32_t min_idx = inf_idx_v;
        auto update_min_idx = [&](vector_float bv, int32_t base_off) __simd_callee__ {
            vector_int32_t idx_v, cand;
            vector_bool eq_m;
            asc_add_scalar(idx_v, base_arange, base_off, m_all);
            asc_eq(eq_m, bv, gmax, m_all);
            asc_select(cand, idx_v, inf_idx_v, eq_m);
            asc_min(min_idx, min_idx, cand, m_all);
        };
        update_min_idx(b0, 0 * 64);
        if constexpr (kNumVecs > 1u) update_min_idx(b1, 1 * 64);
        if constexpr (kNumVecs > 2u) update_min_idx(b2, 2 * 64);
        if constexpr (kNumVecs > 3u) update_min_idx(b3, 3 * 64);
        if constexpr (kNumVecs > 4u) update_min_idx(b4, 4 * 64);
        if constexpr (kNumVecs > 5u) update_min_idx(b5, 5 * 64);
        if constexpr (kNumVecs > 6u) update_min_idx(b6, 6 * 64);
        if constexpr (kNumVecs > 7u) update_min_idx(b7, 7 * 64);

        vector_int32_t best_idx_1st, best_idx_brc;
        vector_bool slot_m;
        asc_reduce_min(best_idx_1st, min_idx, m_all);
        asc_duplicate(best_idx_brc, best_idx_1st, m_all);
        asc_eq_scalar(slot_m, base_arange, static_cast<int32_t>(k), m_all);
        asc_select(topk_vec, best_idx_brc, topk_vec, slot_m);

        auto mask_winner = [&](vector_float& bv, int32_t base_off) __simd_callee__ {
            vector_int32_t idx_v;
            vector_bool win_m;
            asc_add_scalar(idx_v, base_arange, base_off, m_all);
            asc_eq(win_m, idx_v, best_idx_brc, m_all);
            asc_select(bv, neg_inf_v, bv, win_m);
        };
        mask_winner(b0, 0 * 64);
        if constexpr (kNumVecs > 1u) mask_winner(b1, 1 * 64);
        if constexpr (kNumVecs > 2u) mask_winner(b2, 2 * 64);
        if constexpr (kNumVecs > 3u) mask_winner(b3, 3 * 64);
        if constexpr (kNumVecs > 4u) mask_winner(b4, 4 * 64);
        if constexpr (kNumVecs > 5u) mask_winner(b5, 5 * 64);
        if constexpr (kNumVecs > 6u) mask_winner(b6, 6 * 64);
        if constexpr (kNumVecs > 7u) mask_winner(b7, 7 * 64);
    }
    asc_storealign(out_topk_ids, topk_vec, m_all);
}

} // namespace deep_gemm::mega_moe
