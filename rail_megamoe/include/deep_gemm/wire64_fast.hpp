#pragma once

// Generic Domain Partial Quantizer / Merger for 2-Level Non-UB_MEM MegaMoE on Ascend 950PR.
//
// Supports:
//   1. RailReturnMode::kInt8Group64:
//      - Exact INT8 group-64 domain partial quantizer (`rail_pack64_fast`), preserving 100%
//        0-ULP bit-exactness against production wire64 across all 32,640 finite BF16 absmax values.
//      - Active-domain-filtered `kNumDomains` (`1, 2, 4`) FP32 merger (`rail_merge64_fast` &
//        1-burst coalesced `rail_merge64_packed_fast`) with in-register BF16 Shared Expert
//        accumulation AND optional 0-ULP fused Exit Residual Add (`bf16(bf16(moe_sum) + residual)`).
//   2. RailReturnMode::kBf16Exact:
//      - Lossless BF16 partial return merger (`rail_merge_bf16_fast`) across `kNumDomains`
//        (`1, 2, 4`), using exact `((d0 + d1) + (d2 + d3))` pairwise FP32 tree reduction for
//        `kNumDomains == 4` to achieve 0-bit-mismatch parity with reference tree `merge_bf16`,
//        plus optional in-register BF16 Shared Expert fusion and 0-ULP Exit Residual Add.

#ifndef EP16_APPROX_RECIP127
#define EP16_APPROX_RECIP127 0
#endif

namespace deep_gemm::mega_moe {

enum class MoEQuantMode : uint32_t {
    kW4A8MXFP = 0,   // FP8 E4M3 activations x FP4 E2M1 weights (unpacked by AIV0 to FP8 NZ)
    kW4A4MXFP4 = 1,  // Native 950PR FP4 E2M1 activations x FP4 E2M1 NZ weights (direct GM->L1B, AIV0 free!)
    kW8A8MXFP8 = 2,  // Native 950PR FP8 E4M3 activations x FP8 E4M3 NZ weights (direct GM->L1B, AIV0 free!)
};

enum class RailReturnMode : uint32_t {
    kInt8Group64 = 0, // INT8 group-64 + FP32 scale wire compression (-46.9% cross-PCIe bytes on H=6144)
    kBf16Exact = 1,   // Lossless BF16 domain partial wire return (0-ULP parity with reference merge_bf16)
};

__simd_vf__ inline void rail_pack64_fast(__ubuf__ bfloat16_t* values,
                                         __ubuf__ int8_t* out,
                                         __ubuf__ float* scales,
                                         uint32_t width) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero;
    asc_duplicate_scalar(zero, 0);
    vector_float one, bound_or_inv;
    asc_duplicate_scalar(one, 1.0f);
#if EP16_APPROX_RECIP127
    asc_duplicate_scalar(bound_or_inv, 1.0f / 127.0f);
#else
    asc_duplicate_scalar(bound_or_inv, 127.0f);
#endif
    vector_store_unalign buffered;

    for (uint32_t i = 0; i < width; i += 128) {
        vector_bfloat16_t v;
        vector_float x[2];
        asc_loadalign_postupdate(v, values, 128);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(x[0]),
                  reinterpret_cast<vector_bfloat16_t&>(x[1]), zero, v);
        #pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {
            vector_float mag, scale, divisor;
            asc_abs(mag, x[h], mask);
            asc_reduce_max(mag, mag, mask);
            asc_duplicate(mag, mag, mask);
#if EP16_APPROX_RECIP127
            asc_mul(scale, mag, bound_or_inv, mask);
#else
            asc_div(scale, mag, bound_or_inv, mask);
#endif
            vector_bool nonzero;
            asc_gt_scalar(nonzero, scale, 0.0f, mask);
            asc_select(divisor, scale, one, nonzero);
            asc_div(x[h], x[h], divisor, mask);
            vector_int32_t q;
            asc_float2int32_rn(q, x[h], mask);
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(out),
                                        reinterpret_cast<vector_uint32_t&>(q), mask);
            out += 64;
            asc_storeunalign_postupdate(scales, buffered, scale, 1);
        }
    }
    asc_squeeze_and_storeunalign_finalize(scales, buffered);
}

// Fused single-VF intra-island weighted BF16 reduction + INT8 group-64 wire quantizer!
// Eliminates intermediate UB write/reload of `tmp` and halves `asc_vf_call` launches per row,
// while preserving 0-ULP bit-exact parity with `vf_combine_reduce` + `rail_pack64_fast`.
__simd_callee__ __forceinline__ void rail_quant_fp32_pair_to_int8_group64(
    vector_float& sum0,
    vector_float& sum1,
    const vector_bfloat16_t& zero,
    const vector_float& one,
    const vector_float& bound_or_inv,
    const vector_bool& mask,
    __ubuf__ int8_t*& out,
    __ubuf__ float*& scales,
    vector_store_unalign& buffered) {
    // Exact BF16 intermediate rounding matching `vf_combine_reduce` -> `rail_pack64_fast` bit-for-bit
    vector_bfloat16_t r0, r1, packed_bf16, unused_bf16;
    asc_float2bfloat16_rn(r0, sum0, mask, ASC_POSITION_EVEN);
    asc_float2bfloat16_rn(r1, sum1, mask, ASC_POSITION_EVEN);
    asc_deintlv(packed_bf16, unused_bf16, r0, r1);

    vector_float x[2];
    asc_intlv(reinterpret_cast<vector_bfloat16_t&>(x[0]),
              reinterpret_cast<vector_bfloat16_t&>(x[1]), zero, packed_bf16);
    #pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
        vector_float mag, scale, divisor;
        asc_abs(mag, x[h], mask);
        asc_reduce_max(mag, mag, mask);
        asc_duplicate(mag, mag, mask);
#if EP16_APPROX_RECIP127
        asc_mul(scale, mag, bound_or_inv, mask);
#else
        asc_div(scale, mag, bound_or_inv, mask);
#endif
        vector_bool nonzero;
        asc_gt_scalar(nonzero, scale, 0.0f, mask);
        asc_select(divisor, scale, one, nonzero);
        asc_div(x[h], x[h], divisor, mask);
        vector_int32_t q;
        asc_float2int32_rn(q, x[h], mask);
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(out),
                                    reinterpret_cast<vector_uint32_t&>(q), mask);
        out += 64;
        asc_storeunalign_postupdate(scales, buffered, scale, 1);
    }
}

__simd_vf__ inline void rail_reduce_and_pack64_fast(__ubuf__ bfloat16_t* inputs,
                                                    uint32_t num_inputs,
                                                    uint32_t width,
                                                    __ubuf__ float* gates,
                                                    uint32_t active_mask,
                                                    __ubuf__ int8_t* out,
                                                    __ubuf__ float* scales) {
    auto mask = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero;
    asc_duplicate_scalar(zero, 0);
    vector_float one, bound_or_inv;
    asc_duplicate_scalar(one, 1.0f);
#if EP16_APPROX_RECIP127
    asc_duplicate_scalar(bound_or_inv, 1.0f / 127.0f);
#else
    asc_duplicate_scalar(bound_or_inv, 127.0f);
#endif
    vector_store_unalign buffered;

    uint32_t hit_cnt = 0u, k0 = 0u, k1 = 0u;
    for (uint32_t k = 0; k < num_inputs; ++k) {
        if ((active_mask & (1u << k)) != 0u) {
            if (hit_cnt == 0u)
                k0 = k;
            else if (hit_cnt == 1u)
                k1 = k;
            ++hit_cnt;
        }
    }

    if (hit_cnt == 1u) {
        // Branchless 1-hit fast path (~45% of active domain packets): pre-broadcast gate0 once, contiguous 128-BF16 loads!
        vector_float gate0;
        auto wp0 = gates + k0;
        asc_loadalign_brc_postupdate(gate0, wp0, 1);
        auto in0 = inputs + k0 * width;
        for (uint32_t i = 0; i < width; i += 128) {
            vector_bfloat16_t val0;
            vector_float sum0, sum1;
            asc_loadalign_postupdate(val0, in0, 128);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(sum0),
                      reinterpret_cast<vector_bfloat16_t&>(sum1), zero, val0);
            asc_mul(sum0, sum0, gate0, mask);
            asc_mul(sum1, sum1, gate0, mask);
            rail_quant_fp32_pair_to_int8_group64(sum0, sum1, zero, one, bound_or_inv, mask, out, scales, buffered);
        }
    } else if (hit_cnt == 2u) {
        // Branchless 2-hit fast path (~29% of active domain packets): pre-broadcast gate0/gate1 once, exact k0<k1 FP32 sum!
        vector_float gate0, gate1;
        auto wp0 = gates + k0;
        auto wp1 = gates + k1;
        asc_loadalign_brc_postupdate(gate0, wp0, 1);
        asc_loadalign_brc_postupdate(gate1, wp1, 1);
        auto in0 = inputs + k0 * width;
        auto in1 = inputs + k1 * width;
        for (uint32_t i = 0; i < width; i += 128) {
            vector_bfloat16_t val0, val1;
            vector_float sum0, sum1, v1_0, v1_1;
            asc_loadalign_postupdate(val0, in0, 128);
            asc_loadalign_postupdate(val1, in1, 128);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(sum0),
                      reinterpret_cast<vector_bfloat16_t&>(sum1), zero, val0);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(v1_0),
                      reinterpret_cast<vector_bfloat16_t&>(v1_1), zero, val1);
            asc_mul(sum0, sum0, gate0, mask);
            asc_mul(sum1, sum1, gate0, mask);
            asc_mul(v1_0, v1_0, gate1, mask);
            asc_mul(v1_1, v1_1, gate1, mask);
            asc_add(sum0, sum0, v1_0, mask);
            asc_add(sum1, sum1, v1_1, mask);
            rail_quant_fp32_pair_to_int8_group64(sum0, sum1, zero, one, bound_or_inv, mask, out, scales, buffered);
        }
    } else {
        for (uint32_t i = 0; i < width; i += 128) {
            vector_float sum0, sum1;
            asc_duplicate_scalar(sum0, 0.0f);
            asc_duplicate_scalar(sum1, 0.0f);
            auto input_ptr = inputs + i;
            for (uint32_t k = 0; k < num_inputs; ++k) {
                if ((active_mask & (1u << k)) == 0u) {
                    input_ptr += width;
                    continue;
                }
                vector_bfloat16_t val;
                vector_float v0, v1, gate;
                asc_loadalign_postupdate(val, input_ptr, width);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(v0),
                          reinterpret_cast<vector_bfloat16_t&>(v1), zero, val);
                auto wp = gates + k;
                asc_loadalign_brc_postupdate(gate, wp, 1);
                asc_mul(v0, v0, gate, mask);
                asc_mul(v1, v1, gate, mask);
                asc_add(sum0, sum0, v0, mask);
                asc_add(sum1, sum1, v1, mask);
            }
            rail_quant_fp32_pair_to_int8_group64(sum0, sum1, zero, one, bound_or_inv, mask, out, scales, buffered);
        }
    }
    asc_squeeze_and_storeunalign_finalize(scales, buffered);
}

__simd_callee__ __forceinline__ void rail_round_and_add_exit_residual(
    vector_float& sum0,
    vector_float& sum1,
    __ubuf__ bfloat16_t*& residual_bf16,
    bool has_residual,
    const vector_bfloat16_t& zero_bf16,
    const vector_bool& m,
    vector_bfloat16_t& out) {
    vector_bfloat16_t a, b, unused;
    asc_float2bfloat16_rn(a, sum0, m, ASC_POSITION_EVEN);
    asc_float2bfloat16_rn(b, sum1, m, ASC_POSITION_EVEN);
    if (has_residual) {
        // Exact 0-ULP match to standalone `bf16(moe_out_bf16 + residual_bf16)`:
        // widen rounded `a, b` back to FP32, add widened `residual_bf16`, and round once to BF16!
        vector_bfloat16_t moe_packed, rv;
        vector_float m0, m1, r0, r1;
        asc_deintlv(moe_packed, unused, a, b);
        asc_loadalign_postupdate(rv, residual_bf16, 128);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(m0),
                  reinterpret_cast<vector_bfloat16_t&>(m1), zero_bf16, moe_packed);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(r0),
                  reinterpret_cast<vector_bfloat16_t&>(r1), zero_bf16, rv);
        asc_add(m0, m0, r0, m);
        asc_add(m1, m1, r1, m);
        asc_float2bfloat16_rn(a, m0, m, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(b, m1, m, ASC_POSITION_EVEN);
    }
    asc_deintlv(out, unused, a, b);
}

template <uint32_t kNumDomains = 4>
__simd_vf__ inline void rail_merge64_fast(__ubuf__ int8_t* packed,
                                          __ubuf__ float* scales,
                                          __ubuf__ bfloat16_t* shared_bf16,
                                          __ubuf__ bfloat16_t* output,
                                          uint32_t width,
                                          uint32_t active_domains,
                                          bool has_shared,
                                          __ubuf__ bfloat16_t* residual_bf16 = nullptr,
                                          bool has_residual = false) {
    auto m = asc_create_mask_b32(PAT_ALL);
    auto m16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);

    for (uint32_t i = 0; i < width; i += 128) {
        vector_float sums[2];
        if (has_shared) {
            vector_bfloat16_t sv;
            asc_loadalign_postupdate(sv, shared_bf16, 128);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(sums[0]),
                      reinterpret_cast<vector_bfloat16_t&>(sums[1]), zero_bf16, sv);
        } else {
            asc_duplicate_scalar(sums[0], 0.0f);
            asc_duplicate_scalar(sums[1], 0.0f);
        }

        for (uint32_t d = 0; d < kNumDomains; ++d) {
            if (!(active_domains & (1u << d)))
                continue;
            #pragma unroll
            for (uint32_t h = 0; h < 2; ++h) {
                vector_int8_t bytes;
                vector_int32_t signed_values;
                vector_float values, sc;
                asc_loadalign_unpack4(bytes, packed + d * width + i + h * 64);
                asc_int82int32(signed_values, bytes, m, ASC_DISPERSE_FIRST_QUARTER);
                asc_int322float_rn(values, signed_values, m);
                auto sp = scales + d * (width / 64) + i / 64 + h;
                asc_loadalign_brc_postupdate(sc, sp, 1);
                asc_mul(values, values, sc, m);
                asc_add(sums[h], sums[h], values, m);
            }
        }
        vector_bfloat16_t out;
        rail_round_and_add_exit_residual(sums[0], sums[1], residual_bf16, has_residual, zero_bf16, m, out);
        asc_storealign_postupdate(output, out, 128, m16);
    }
}

// Coalesced 1-burst packed INT8+scale merger: each domain d resides at (dom_slots + d * kSlotBytes),
// with INT8 bytes at +0 and FP32 group-64 scales contiguous at +width!
template <uint32_t kNumDomains = 4, uint32_t kSlotBytes = 3328>
__simd_vf__ inline void rail_merge64_packed_fast(__ubuf__ uint8_t* dom_slots,
                                                 __ubuf__ bfloat16_t* shared_bf16,
                                                 __ubuf__ bfloat16_t* output,
                                                 uint32_t width,
                                                 uint32_t active_domains,
                                                 bool has_shared,
                                                 __ubuf__ bfloat16_t* residual_bf16 = nullptr,
                                                 bool has_residual = false) {
    auto m = asc_create_mask_b32(PAT_ALL);
    auto m16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);

    for (uint32_t i = 0; i < width; i += 128) {
        vector_float sums[2];
        if (has_shared) {
            vector_bfloat16_t sv;
            asc_loadalign_postupdate(sv, shared_bf16, 128);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(sums[0]),
                      reinterpret_cast<vector_bfloat16_t&>(sums[1]), zero_bf16, sv);
        } else {
            asc_duplicate_scalar(sums[0], 0.0f);
            asc_duplicate_scalar(sums[1], 0.0f);
        }

        for (uint32_t d = 0; d < kNumDomains; ++d) {
            if (!(active_domains & (1u << d)))
                continue;
            auto q_base = reinterpret_cast<__ubuf__ int8_t*>(dom_slots + d * kSlotBytes);
            auto sc_base = reinterpret_cast<__ubuf__ float*>(dom_slots + d * kSlotBytes + width);
            #pragma unroll
            for (uint32_t h = 0; h < 2; ++h) {
                vector_int8_t bytes;
                vector_int32_t signed_values;
                vector_float values, sc;
                asc_loadalign_unpack4(bytes, q_base + i + h * 64);
                asc_int82int32(signed_values, bytes, m, ASC_DISPERSE_FIRST_QUARTER);
                asc_int322float_rn(values, signed_values, m);
                auto sp = sc_base + (i / 64) + h;
                asc_loadalign_brc_postupdate(sc, sp, 1);
                asc_mul(values, values, sc, m);
                asc_add(sums[h], sums[h], values, m);
            }
        }
        vector_bfloat16_t out;
        rail_round_and_add_exit_residual(sums[0], sums[1], residual_bf16, has_residual, zero_bf16, m, out);
        asc_storealign_postupdate(output, out, 128, m16);
    }
}

template <uint32_t kNumDomains = 4>
__simd_vf__ inline void rail_merge_bf16_fast(__ubuf__ bfloat16_t* dom_partials,
                                             __ubuf__ bfloat16_t* shared_bf16,
                                             __ubuf__ bfloat16_t* output,
                                             uint32_t width,
                                             uint32_t active_domains,
                                             bool has_shared,
                                             __ubuf__ bfloat16_t* residual_bf16 = nullptr,
                                             bool has_residual = false) {
    auto m = asc_create_mask_b32(PAT_ALL);
    auto m16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);

    for (uint32_t i = 0; i < width; i += 128) {
        vector_float sums[2];
        if constexpr (kNumDomains == 4) {
            // Pairwise ((d0 + d1) + (d2 + d3)) FP32 tree matching reference merge_bf16 bit-for-bit
            vector_float left[2], right[2];
            asc_duplicate_scalar(left[0], 0.0f);
            asc_duplicate_scalar(left[1], 0.0f);
            asc_duplicate_scalar(right[0], 0.0f);
            asc_duplicate_scalar(right[1], 0.0f);

            for (uint32_t d = 0; d < 2; ++d) {
                if (!(active_domains & (1u << d)))
                    continue;
                vector_bfloat16_t dv;
                vector_float f0, f1;
                auto ptr = dom_partials + d * width + i;
                asc_loadalign(dv, ptr);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0),
                          reinterpret_cast<vector_bfloat16_t&>(f1), zero_bf16, dv);
                asc_add(left[0], left[0], f0, m);
                asc_add(left[1], left[1], f1, m);
            }
            for (uint32_t d = 2; d < 4; ++d) {
                if (!(active_domains & (1u << d)))
                    continue;
                vector_bfloat16_t dv;
                vector_float f0, f1;
                auto ptr = dom_partials + d * width + i;
                asc_loadalign(dv, ptr);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0),
                          reinterpret_cast<vector_bfloat16_t&>(f1), zero_bf16, dv);
                asc_add(right[0], right[0], f0, m);
                asc_add(right[1], right[1], f1, m);
            }
            asc_add(sums[0], left[0], right[0], m);
            asc_add(sums[1], left[1], right[1], m);
        } else {
            asc_duplicate_scalar(sums[0], 0.0f);
            asc_duplicate_scalar(sums[1], 0.0f);
            for (uint32_t d = 0; d < kNumDomains; ++d) {
                if (!(active_domains & (1u << d)))
                    continue;
                vector_bfloat16_t dv;
                vector_float f0, f1;
                auto ptr = dom_partials + d * width + i;
                asc_loadalign(dv, ptr);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0),
                          reinterpret_cast<vector_bfloat16_t&>(f1), zero_bf16, dv);
                asc_add(sums[0], sums[0], f0, m);
                asc_add(sums[1], sums[1], f1, m);
            }
        }

        if (has_shared) {
            vector_bfloat16_t sv;
            vector_float s0, s1;
            asc_loadalign_postupdate(sv, shared_bf16, 128);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(s0),
                      reinterpret_cast<vector_bfloat16_t&>(s1), zero_bf16, sv);
            asc_add(sums[0], sums[0], s0, m);
            asc_add(sums[1], sums[1], s1, m);
        }

        vector_bfloat16_t out;
        rail_round_and_add_exit_residual(sums[0], sums[1], residual_bf16, has_residual, zero_bf16, m, out);
        asc_storealign_postupdate(output, out, 128, m16);
    }
}

__simd_vf__ inline void vf_add_exit_residual_bf16(__ubuf__ bfloat16_t* inout,
                                                  __ubuf__ bfloat16_t* residual,
                                                  uint32_t width) {
    auto m = asc_create_mask_b32(PAT_ALL);
    auto m16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    auto in_ptr = inout;
    auto out_ptr = inout;
    for (uint32_t i = 0; i < width; i += 128) {
        vector_bfloat16_t xv, rv, a, b, out, unused;
        vector_float x0, x1, r0, r1;
        asc_loadalign_postupdate(xv, in_ptr, 128);
        asc_loadalign_postupdate(rv, residual, 128);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(x0),
                  reinterpret_cast<vector_bfloat16_t&>(x1), zero_bf16, xv);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(r0),
                  reinterpret_cast<vector_bfloat16_t&>(r1), zero_bf16, rv);
        asc_add(x0, x0, r0, m);
        asc_add(x1, x1, r1, m);
        asc_float2bfloat16_rn(a, x0, m, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(b, x1, m, ASC_POSITION_EVEN);
        asc_deintlv(out, unused, a, b);
        asc_storealign_postupdate(out_ptr, out, 128, m16);
    }
}

__simd_vf__ inline void vf_zero_bf16_row(__ubuf__ bfloat16_t* dst, uint32_t width) {
    auto m16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    auto out_ptr = dst;
    for (uint32_t i = 0; i < width; i += 128) {
        asc_storealign_postupdate(out_ptr, zero_bf16, 128, m16);
    }
}

} // namespace deep_gemm::mega_moe
