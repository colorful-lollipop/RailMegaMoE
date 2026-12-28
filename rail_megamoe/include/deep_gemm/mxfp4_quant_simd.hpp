#pragma once

// Native Ascend 950PR (dav-3510) MXFP4 (E2M1x2 + UE8M0) & MXFP8 SIMD Vector Kernels:
//   1. vf_quant_bf16_to_mxfp4_row : Fused in-kernel entry BF16 -> MXFP4 dynamic quantizer
//      (eliminating standalone torch_npu.npu_dynamic_mx_quant kernel launch).
//   2. vf_quant_bf16_to_mxfp8_row : Fused in-kernel entry BF16 -> MXFP8 dynamic quantizer.
//   3. vf_swiglu_quant_mxfp4      : Linear1 SwiGLU epilogue quantizing directly to packed
//      float4_e2m1x2_t + K-major int16_t UE8M0 scale pairs for native FP4xFP4 Linear2.

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

#include <c_api/asc_simd.h>

namespace deep_gemm::mega_moe {

// Exact Ascend 950PR MXFP4 (E2M1) UE8M0 scale exponent & reciprocal helpers matching
// torch_npu.npu_dynamic_mx_quant(..., dst_type=float4_e2m1fn_x2) & OCP MX v1.0 floor(log2(amax)) - 2:
//   sf_u8 = (clamp(abs_bf16_bits, 2<<7, 254<<7) >> 7) - 2, inv_bf16_bits = (254 - sf_u8) << 7.
__simd_callee__ inline void mxfp4_get_ue8m0_sf_exp(vector_uint16_t& sf_exp) {
    constexpr uint16_t kMantissaBits = 7;
    constexpr uint16_t kQuantMaxExponent = 2;
    constexpr uint16_t kMinClamp = kQuantMaxExponent << kMantissaBits; // 256 (0x0100) -> sf_u8 >= 0
    constexpr uint16_t kMaxClamp = 254u << kMantissaBits;              // 0x7f00 -> sf_u8 <= 252
    const auto full_mask = asc_create_mask_b16(PAT_ALL);
    asc_max_scalar(sf_exp, sf_exp, kMinClamp, full_mask);
    asc_min_scalar(sf_exp, sf_exp, kMaxClamp, full_mask);
    asc_shiftright_scalar(sf_exp, sf_exp, kMantissaBits, full_mask);
    asc_add_scalar(sf_exp, sf_exp, static_cast<uint16_t>(-kQuantMaxExponent), full_mask);
}

__simd_callee__ inline void mxfp4_get_ue8m0_sf_inv(vector_bfloat16_t& sf_inv, vector_uint16_t sf_exp) {
    constexpr uint16_t kMantissaBits = 7;
    constexpr uint16_t kReciprocalExponentBias = 254;
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t inverse_bits;
    asc_duplicate_scalar(inverse_bits, kReciprocalExponentBias, mask);
    asc_sub(inverse_bits, inverse_bits, sf_exp, mask);
    asc_shiftleft_scalar(inverse_bits, inverse_bits, kMantissaBits, mask);
    sf_inv = reinterpret_cast<vector_bfloat16_t&>(inverse_bits);
}

// Quantize one BF16 row (`width` % 128 == 0) into packed FP4 E2M1x2 (`width / 2` bytes)
// and token-major UE8M0 scales (`width / 32` bytes).
// Uses exact MXFP4 UE8M0 formula from deep_gemm::math::get_ue8m0_sf_exp<float4_e2m1x2_t>:
//   sf_u8 = (max(amax_bf16_bits, 321) - 193) >> 7, inv_bf16 = (254 - sf_u8) << 7.
__simd_vf__ inline void vf_quant_bf16_to_mxfp4_row(__ubuf__ bfloat16_t* input_bf16,
                                                   __ubuf__ float4_e2m1x2_t* output_fp4,
                                                   __ubuf__ uint8_t* output_sf,
                                                   uint32_t width) {
    const auto mask_b16_64 = asc_create_mask_b16(PAT_VL64);
    const auto sf_lo_mask = asc_create_mask_b16(PAT_VL32);
    const auto mask_b32_32 = asc_create_mask_b32(PAT_VL32);
    vector_bool sf_hi_mask;
    asc_not(sf_hi_mask, sf_lo_mask, mask_b16_64);

    vector_uint16_t sign_mask, low_byte_mask, idx16, group_bit;
    asc_duplicate_scalar(sign_mask, static_cast<uint16_t>(0x7fffu), mask_b16_64);
    asc_duplicate_scalar(low_byte_mask, static_cast<uint16_t>(0x00ffu), mask_b16_64);
    asc_arange(reinterpret_cast<vector_int16_t&>(idx16), 0);
    asc_duplicate_scalar(group_bit, static_cast<uint16_t>(32u), mask_b16_64);
    asc_and(idx16, idx16, group_bit, mask_b16_64);
    vector_bool elem_lo32_mask;
    asc_eq_scalar(elem_lo32_mask, idx16, static_cast<uint16_t>(0u), mask_b16_64);

    auto out_bytes = reinterpret_cast<__ubuf__ uint8_t*>(output_fp4);
    auto out_sf16 = reinterpret_cast<__ubuf__ uint16_t*>(output_sf);
    vector_store_unalign sf_buf;

    // Process 64 BF16 elements (1 MX SF pair = 2 x 32 elements = 32 packed FP4 bytes) per step
    for (uint32_t col = 0; col < width; col += 64) {
        vector_bfloat16_t v_bf16;
        asc_loadalign(v_bf16, input_bf16 + col);

        vector_uint16_t abs_bits, amax_lo, amax_hi, unused, sf_exp;
        asc_and(abs_bits, reinterpret_cast<vector_uint16_t&>(v_bf16), sign_mask, mask_b16_64);
        asc_reduce_max(amax_lo, abs_bits, sf_lo_mask);
        asc_reduce_max(amax_hi, abs_bits, sf_hi_mask);
        asc_intlv(sf_exp, unused, amax_lo, amax_hi);
        mxfp4_get_ue8m0_sf_exp(sf_exp);

        vector_uint8_t sf_bytes;
        asc_pack_to_low(sf_bytes, sf_exp);
        vector_uint16_t sf_pair_brc;
        asc_duplicate(sf_pair_brc, reinterpret_cast<vector_uint16_t&>(sf_bytes), mask_b16_64);
        asc_storeunalign_postupdate(out_sf16, sf_buf, sf_pair_brc, 1);

        vector_uint16_t sf_exp_lo, sf_exp_hi, elem_sf_exp;
        asc_and(sf_exp_lo, sf_pair_brc, low_byte_mask, mask_b16_64);
        asc_shiftright_scalar(sf_exp_hi, sf_pair_brc, 8, mask_b16_64);
        asc_select(elem_sf_exp, sf_exp_lo, sf_exp_hi, elem_lo32_mask);

        vector_bfloat16_t sf_inv, scaled_bf16;
        mxfp4_get_ue8m0_sf_inv(sf_inv, elem_sf_exp);
        asc_mul(scaled_bf16, v_bf16, sf_inv, mask_b16_64);

        // Convert 64 BF16 (32 pairs = 32 x 32-bit lanes) -> 32 fp4x2_e2m1_t bytes in quarter 0
        vector_fp4x2_e2m1_t fp4_disp;
        asc_bfloat162e2m1x2_rn(fp4_disp, scaled_bf16, mask_b16_64, ASC_DISPERSE_FIRST_QUARTER);
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(out_bytes),
                                    reinterpret_cast<vector_uint32_t&>(fp4_disp), mask_b32_32);
        out_bytes += 32;
    }
    asc_squeeze_and_storeunalign_finalize(out_sf16, sf_buf);
}

// Quantize one BF16 row (`width` % 64 == 0) into FP8 E4M3 (`width` bytes) + UE8M0 (`width / 32` bytes).
// Uses exact Ascend 950PR / torch_npu.npu_dynamic_mx_quant UE8M0 rule (floor(log2(amax)) - 8):
//   sf_u8 = (clamp(abs_bf16_bits, 8<<7, 254<<7) >> 7) - 8, inv_bf16 = (254 - sf_u8) << 7.
__simd_callee__ inline void mxfp8_get_ue8m0_sf_exp(vector_uint16_t& sf_exp) {
    constexpr uint16_t kMantissaBits = 7;
    constexpr uint16_t kQuantMaxExponent = 8;
    constexpr uint16_t kMinClamp = kQuantMaxExponent << kMantissaBits; // 1024 (0x0400) -> sf_u8 >= 0
    constexpr uint16_t kMaxClamp = 254u << kMantissaBits;              // 0x7f00 -> sf_u8 <= 246
    const auto full_mask = asc_create_mask_b16(PAT_ALL);
    asc_max_scalar(sf_exp, sf_exp, kMinClamp, full_mask);
    asc_min_scalar(sf_exp, sf_exp, kMaxClamp, full_mask);
    asc_shiftright_scalar(sf_exp, sf_exp, kMantissaBits, full_mask);
    asc_add_scalar(sf_exp, sf_exp, static_cast<uint16_t>(-kQuantMaxExponent), full_mask);
}

__simd_vf__ inline void vf_quant_bf16_to_mxfp8_row(__ubuf__ bfloat16_t* input_bf16,
                                                   __ubuf__ float8_e4m3_t* output_fp8,
                                                   __ubuf__ uint8_t* output_sf,
                                                   uint32_t width) {
    const auto mask_b16_64 = asc_create_mask_b16(PAT_VL64);
    const auto sf_lo_mask = asc_create_mask_b16(PAT_VL32);
    const auto mask_b32_64 = asc_create_mask_b32(PAT_VL64);
    vector_bool sf_hi_mask;
    asc_not(sf_hi_mask, sf_lo_mask, mask_b16_64);

    vector_uint16_t sign_mask, low_byte_mask, idx16, group_bit;
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    asc_duplicate_scalar(sign_mask, static_cast<uint16_t>(0x7fffu), mask_b16_64);
    asc_duplicate_scalar(low_byte_mask, static_cast<uint16_t>(0x00ffu), mask_b16_64);
    asc_arange(reinterpret_cast<vector_int16_t&>(idx16), 0);
    asc_duplicate_scalar(group_bit, static_cast<uint16_t>(32u), mask_b16_64);
    asc_and(idx16, idx16, group_bit, mask_b16_64);
    vector_bool elem_lo32_mask;
    asc_eq_scalar(elem_lo32_mask, idx16, static_cast<uint16_t>(0u), mask_b16_64);

    auto out_ptr = reinterpret_cast<__ubuf__ uint8_t*>(output_fp8);
    auto out_sf16 = reinterpret_cast<__ubuf__ uint16_t*>(output_sf);
    vector_store_unalign sf_buf;

    for (uint32_t col = 0; col < width; col += 64) {
        vector_bfloat16_t v_bf16;
        asc_loadalign(v_bf16, input_bf16 + col);

        vector_uint16_t abs_bits, amax_lo, amax_hi, unused, sf_exp;
        asc_and(abs_bits, reinterpret_cast<vector_uint16_t&>(v_bf16), sign_mask, mask_b16_64);
        asc_reduce_max(amax_lo, abs_bits, sf_lo_mask);
        asc_reduce_max(amax_hi, abs_bits, sf_hi_mask);
        asc_intlv(sf_exp, unused, amax_lo, amax_hi);
        mxfp8_get_ue8m0_sf_exp(sf_exp);

        vector_uint8_t sf_bytes;
        asc_pack_to_low(sf_bytes, sf_exp);
        vector_uint16_t sf_pair_brc;
        asc_duplicate(sf_pair_brc, reinterpret_cast<vector_uint16_t&>(sf_bytes), mask_b16_64);
        asc_storeunalign_postupdate(out_sf16, sf_buf, sf_pair_brc, 1);

        vector_uint16_t sf_exp_lo, sf_exp_hi, elem_sf_exp;
        asc_and(sf_exp_lo, sf_pair_brc, low_byte_mask, mask_b16_64);
        asc_shiftright_scalar(sf_exp_hi, sf_pair_brc, 8, mask_b16_64);
        asc_select(elem_sf_exp, sf_exp_lo, sf_exp_hi, elem_lo32_mask);

        vector_bfloat16_t sf_inv, scaled_bf16;
        mxfp4_get_ue8m0_sf_inv(sf_inv, elem_sf_exp);
        asc_mul(scaled_bf16, v_bf16, sf_inv, mask_b16_64);

        vector_float scaled_f32_lo, scaled_f32_unused;
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(scaled_f32_lo),
                  reinterpret_cast<vector_bfloat16_t&>(scaled_f32_unused), zero_bf16, scaled_bf16);
        asc_min_scalar(scaled_f32_lo, scaled_f32_lo, 448.0f, mask_b32_64);
        asc_max_scalar(scaled_f32_lo, scaled_f32_lo, -448.0f, mask_b32_64);
        vector_fp8_e4m3fn_t fp8_disp;
        asc_float2e4m3_rn_sat(fp8_disp, scaled_f32_lo, mask_b32_64, ASC_DISPERSE_FIRST_QUARTER);
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(out_ptr),
                                    reinterpret_cast<vector_uint32_t&>(fp8_disp), mask_b32_64);
        out_ptr += 64;
    }
    asc_squeeze_and_storeunalign_finalize(out_sf16, sf_buf);
}

// Linear1 epilogue for W4A4 MXFP4: SwiGLU (optional clamp, e.g. FLT_MAX for unclamped or 10.0f for clamped)
// -> BF16 round -> UE8M0 + packed float4_e2m1x2_t (64 bytes = 128 FP4 elements per row per N-block).
template <bool kApplyRouteWeight, uint32_t STORE_BLOCK_M>
__simd_vf__ inline void vf_swiglu_quant_mxfp4(__ubuf__ bfloat16_t* input,
                                              __ubuf__ float4_e2m1x2_t* output,
                                              __ubuf__ int16_t* output_sf,
                                              __ubuf__ float* route_weights,
                                              uint32_t valid_m,
                                              float activation_clamp) {
    constexpr uint32_t kNumRowsPerIteration = 2;
    constexpr uint32_t kNumPairsPerRow = (layout::BLOCK_N / 2) / MX_SF_DIVISOR; // 128 / 64 = 2
    constexpr uint32_t kNumPairs = kNumRowsPerIteration * kNumPairsPerRow;      // 4
    static_assert(layout::BLOCK_N == 256);

    const vector_bool pair_mask_b32 = asc_create_mask_b32(PAT_VL64);
    const vector_bool pack_mask_b32 = asc_create_mask_b32(PAT_VL32);
    const vector_bool mask_b16_64 = asc_create_mask_b16(PAT_VL64);
    const vector_bool sf_lo_mask = asc_create_mask_b16(PAT_VL32);
    vector_bool sf_hi_mask;
    asc_not(sf_hi_mask, sf_lo_mask, mask_b16_64);

    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);

    vector_uint16_t sign_mask, low_byte_mask, idx16, group_bit;
    asc_duplicate_scalar(sign_mask, static_cast<uint16_t>(0x7fffu), mask_b16_64);
    asc_duplicate_scalar(low_byte_mask, static_cast<uint16_t>(0x00ffu), mask_b16_64);
    asc_arange(reinterpret_cast<vector_int16_t&>(idx16), 0);
    asc_duplicate_scalar(group_bit, static_cast<uint16_t>(32u), mask_b16_64);
    asc_and(idx16, idx16, group_bit, mask_b16_64);
    vector_bool elem_lo32_mask;
    asc_eq_scalar(elem_lo32_mask, idx16, static_cast<uint16_t>(0u), mask_b16_64);

    auto gate_ptr = input;
    auto up_ptr = input + layout::BLOCK_N / 2;
    auto output_ptr = reinterpret_cast<__ubuf__ uint8_t*>(output);

    for (uint32_t m_idx = 0; m_idx < valid_m; m_idx += kNumRowsPerIteration) {
        vector_float gate[kNumPairs], up[kNumPairs], value[kNumPairs];
        #pragma unroll
        for (uint32_t m_offset = 0; m_offset < kNumRowsPerIteration; ++m_offset) {
            const uint32_t pair_idx = m_offset * kNumPairsPerRow;
            vector_bfloat16_t gate_bf16, up_bf16;
            asc_loadalign_postupdate(gate_bf16, gate_ptr, layout::BLOCK_N);
            asc_loadalign_postupdate(up_bf16, up_ptr, layout::BLOCK_N);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(gate[pair_idx]),
                      reinterpret_cast<vector_bfloat16_t&>(gate[pair_idx + 1]), zero_bf16, gate_bf16);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(up[pair_idx]),
                      reinterpret_cast<vector_bfloat16_t&>(up[pair_idx + 1]), zero_bf16, up_bf16);
        }

        vector_float route_weight[kNumRowsPerIteration];
        if constexpr (kApplyRouteWeight) {
            asc_loadalign_brc_postupdate(route_weight[0], route_weights, 1);
            asc_loadalign_brc_postupdate(route_weight[1], route_weights, 1);
        }

        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++pair_idx) {
            asc_min_scalar(gate[pair_idx], gate[pair_idx], activation_clamp, pair_mask_b32);
            asc_min_scalar(up[pair_idx], up[pair_idx], activation_clamp, pair_mask_b32);
            asc_max_scalar(up[pair_idx], up[pair_idx], -activation_clamp, pair_mask_b32);
#if EP16_COMPENSATED_SWIGLU
            asc_exp_sub(value[pair_idx], reinterpret_cast<vector_float&>(zero_bf16), gate[pair_idx], pair_mask_b32);
        }

        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++pair_idx) {
            asc_add_scalar(value[pair_idx], value[pair_idx], 1.0f, pair_mask_b32);
            vector_float denom = value[pair_idx], neg_denom, quotient;
            vector_float residual = gate[pair_idx];
            asc_div(quotient, gate[pair_idx], denom, pair_mask_b32);
            asc_min_scalar(neg_denom, denom, 3.402823466e38f, pair_mask_b32);
            asc_mul_scalar(neg_denom, neg_denom, -1.0f, pair_mask_b32);
            asc_mula(residual, quotient, neg_denom, pair_mask_b32);
            asc_div(residual, residual, denom, pair_mask_b32);
            asc_add(value[pair_idx], quotient, residual, pair_mask_b32);
#else
            asc_exp_sub(value[pair_idx], reinterpret_cast<vector_float&>(zero_bf16), gate[pair_idx], pair_mask_b32);
        }

        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++pair_idx) {
            asc_add_scalar(value[pair_idx], value[pair_idx], 1.0f, pair_mask_b32);
            asc_div(value[pair_idx], gate[pair_idx], value[pair_idx], pair_mask_b32);
#endif
            asc_mul(value[pair_idx], value[pair_idx], up[pair_idx], pair_mask_b32);
            if constexpr (kApplyRouteWeight)
                asc_mul(value[pair_idx], value[pair_idx], route_weight[pair_idx / kNumPairsPerRow], pair_mask_b32);
        }

        // Pack each 64-float pair (EVEN lanes of 64 x 32-bit) into 64 contiguous BF16 elements (low half of vector_bfloat16_t),
        // compute exact MXFP4 UE8M0 scale pair, scale in BF16, and pack 32 bytes (64 FP4 elements)!
        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++pair_idx) {
            const uint32_t m_offset = pair_idx / kNumPairsPerRow;
            const uint32_t sf_pair_idx = pair_idx % kNumPairsPerRow;

            vector_bfloat16_t rounded_disp;
            vector_uint16_t rounded_packed;
            asc_float2bfloat16_rn(rounded_disp, value[pair_idx], pair_mask_b32, ASC_POSITION_EVEN);
            asc_pack_to_low(rounded_packed, reinterpret_cast<vector_uint32_t&>(rounded_disp));
            auto v_bf16 = reinterpret_cast<vector_bfloat16_t&>(rounded_packed);

            vector_uint16_t abs_bits, amax_lo, amax_hi, unused, sf_exp;
            asc_and(abs_bits, rounded_packed, sign_mask, mask_b16_64);
            asc_reduce_max(amax_lo, abs_bits, sf_lo_mask);
            asc_reduce_max(amax_hi, abs_bits, sf_hi_mask);
            asc_intlv(sf_exp, unused, amax_lo, amax_hi);
            mxfp4_get_ue8m0_sf_exp(sf_exp);

            vector_uint8_t sf_bytes;
            asc_pack_to_low(sf_bytes, sf_exp);
            vector_uint16_t sf_pair_brc;
            asc_duplicate(sf_pair_brc, reinterpret_cast<vector_uint16_t&>(sf_bytes), mask_b16_64);
            asc_storealign_1st(output_sf + sf_pair_idx * STORE_BLOCK_M,
                               reinterpret_cast<vector_int16_t&>(sf_pair_brc), m_idx + m_offset);

            vector_uint16_t sf_exp_lo, sf_exp_hi, elem_sf_exp;
            asc_and(sf_exp_lo, sf_pair_brc, low_byte_mask, mask_b16_64);
            asc_shiftright_scalar(sf_exp_hi, sf_pair_brc, 8, mask_b16_64);
            asc_select(elem_sf_exp, sf_exp_lo, sf_exp_hi, elem_lo32_mask);

            vector_bfloat16_t sf_inv, scaled_bf16;
            mxfp4_get_ue8m0_sf_inv(sf_inv, elem_sf_exp);
            asc_mul(scaled_bf16, v_bf16, sf_inv, mask_b16_64);

            vector_fp4x2_e2m1_t fp4_disp;
            asc_bfloat162e2m1x2_rn(fp4_disp, scaled_bf16, mask_b16_64, ASC_DISPERSE_FIRST_QUARTER);
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(output_ptr),
                                        reinterpret_cast<vector_uint32_t&>(fp4_disp), pack_mask_b32);
            output_ptr += MX_SF_DIVISOR / 2; // 32 packed FP4 bytes = 64 FP4 elements
        }
    }
}

} // namespace deep_gemm::mega_moe
