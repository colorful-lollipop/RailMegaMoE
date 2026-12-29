// Unified Multi-Rank (EP4 4-Thread / EP8 8-Thread / EP16 16-Thread) Bit-Exact Functional &
// Concurrency Emulator for the Generic 2-Level Non-UB_MEM Tile-Pipelined MegaMoE Operator
// across BOTH W4A4-256e-Top8 (W4A4 MXFP4, 256 exp, Top-8, 6144x2048) and W4A8-384e-Top6
// (W4A8 MXFP, 384 exp, Top-6, 5120x2304) on Ascend 950PR.
//
// Build: g++ -O3 -std=c++20 -pthread sim/emu_generic_megamoe.cpp -o build/emu_generic_megamoe

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace emu {

enum class QuantMode : uint32_t { kW4A8MXFP = 0, kW4A4MXFP4 = 1, kW8A8MXFP8 = 2 };
enum class ReturnMode : uint32_t { kInt8Group64 = 0, kBf16Exact = 1 };

inline constexpr uint32_t align_up(uint32_t v, uint32_t a) { return ((v + a - 1) / a) * a; }

// ======================== Exact Ascend 950PR Numeric Primitives ========================

inline uint16_t float_to_bf16_rne(float f) {
    uint32_t bits = std::bit_cast<uint32_t>(f);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounding_bias = 0x00007fffu + lsb;
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline float bf16_to_float(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    return std::bit_cast<float>(bits);
}

// Exact FP8 E4M3FN (bias=7, max=448.0, no Inf, 0x7f/0xff NaN) RNE + saturation
inline uint8_t float_to_fp8_e4m3fn_rne_sat(float val) {
    if (std::isnan(val)) return 0x7fu;
    if (val > 448.0f) val = 448.0f;
    if (val < -448.0f) val = -448.0f;
    uint32_t fbits = std::bit_cast<uint32_t>(val);
    uint8_t sign = static_cast<uint8_t>((fbits >> 24) & 0x80u);
    float abs_v = std::fabs(val);
    if (abs_v == 0.0f) return sign;

    static const std::array<float, 127> grid = [] {
        std::array<float, 127> g{};
        for (int code = 0; code < 127; ++code) {
            int e = (code >> 3) & 0xf;
            int m = code & 0x7;
            g[code] = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                               : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
        }
        return g;
    }();

    int lo = 0, hi = 126;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (grid[mid] <= abs_v) lo = mid;
        else hi = mid;
    }
    float d_lo = abs_v - grid[lo];
    float d_hi = grid[hi] - abs_v;
    int best = (d_hi < d_lo || (d_hi == d_lo && ((hi & 1) == 0))) ? hi : lo;
    return static_cast<uint8_t>(sign | best);
}

inline float fp8_e4m3fn_to_float(uint8_t code) {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) {
            uint8_t sign = static_cast<uint8_t>(i) & 0x80u;
            int e = (i >> 3) & 0xf;
            int m = i & 0x7;
            float v = 0.0f;
            if (e == 15 && m == 7) v = std::numeric_limits<float>::quiet_NaN();
            else if (e == 0) v = std::ldexp(static_cast<float>(m), -9);
            else v = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
            t[i] = sign ? -v : v;
        }
        return t;
    }();
    return lut[code];
}

// Exact 950PR FP4 E2M1 (bias=1, max=6.0: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}) RNE
inline uint8_t bf16_to_fp4_e2m1_rne(uint16_t b) {
    static constexpr std::array<float, 8> kGrid{0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint8_t sign = (b >> 15) ? 0x8u : 0x0u;
    float abs_v = std::fabs(bf16_to_float(b));
    if (abs_v >= 6.0f) return static_cast<uint8_t>(sign | 7u);
    int best = 0;
    for (int i = 0; i < 7; ++i) {
        if (abs_v >= kGrid[i] && abs_v <= kGrid[i + 1]) {
            float d0 = abs_v - kGrid[i];
            float d1 = kGrid[i + 1] - abs_v;
            best = (d1 < d0 || (d1 == d0 && (((i + 1) & 1) == 0))) ? (i + 1) : i;
            break;
        }
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(best));
}

inline float fp4_e2m1_to_float(uint8_t nib) {
    static constexpr std::array<float, 16> kLut{
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xfu];
}

// Exact vf_fp4_nz_to_fp8_nz nibble expansion for W4A8MXFP (scaled by 2^-6)
inline uint8_t fp4_nibble_to_scaled_fp8(uint8_t nib) {
    int8_t s8 = static_cast<int8_t>((nib & 0xfu) << 4);
    int8_t arith = static_cast<int8_t>(s8 >> 2);
    return static_cast<uint8_t>(static_cast<uint8_t>(arith) & 0x9cu);
}

inline float ue8m0_to_float(uint8_t exp_u8) {
    uint32_t bits = static_cast<uint32_t>(exp_u8) << 23;
    return std::bit_cast<float>(bits);
}

// Exact MXFP4 dynamic quantizer matching vf_quant_bf16_to_mxfp4_row & torch_npu.npu_dynamic_mx_quant
inline void quant_bf16_to_mxfp4_row_sim(const uint16_t* bf16_in,
                                        uint8_t* fp4x2_out,
                                        uint8_t* sf_out,
                                        uint32_t width) {
    for (uint32_t g = 0; g < width; g += 32) {
        uint16_t amax_bits = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            uint16_t ab = static_cast<uint16_t>(bf16_in[g + i] & 0x7fffu);
            if (ab > amax_bits) amax_bits = ab;
        }
        uint16_t clamped = std::max<uint16_t>(amax_bits, 321u);
        uint8_t sf_exp = static_cast<uint8_t>(static_cast<uint16_t>(clamped - 193u) >> 7);
        sf_out[g / 32] = sf_exp;
        uint16_t inv_bf16 = static_cast<uint16_t>((254u - sf_exp) << 7);
        float inv_f = bf16_to_float(inv_bf16);
        for (uint32_t i = 0; i < 32; i += 2) {
            uint16_t s0 = float_to_bf16_rne(bf16_to_float(bf16_in[g + i]) * inv_f);
            uint16_t s1 = float_to_bf16_rne(bf16_to_float(bf16_in[g + i + 1]) * inv_f);
            uint8_t n0 = bf16_to_fp4_e2m1_rne(s0);
            uint8_t n1 = bf16_to_fp4_e2m1_rne(s1);
            fp4x2_out[(g + i) / 2] = static_cast<uint8_t>((n1 << 4) | (n0 & 0xfu));
        }
    }
}

// Exact MXFP8 dynamic quantizer matching vf_quant_bf16_to_mxfp8_row
inline void quant_bf16_to_mxfp8_row_sim(const uint16_t* bf16_in,
                                        uint8_t* fp8_out,
                                        uint8_t* sf_out,
                                        uint32_t width) {
    for (uint32_t g = 0; g < width; g += 32) {
        uint32_t amax_bits = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            uint32_t b = std::bit_cast<uint32_t>(std::fabs(bf16_to_float(bf16_in[g + i])));
            if (b > amax_bits) amax_bits = b;
        }
        uint32_t b0 = std::max(amax_bits, 0x04000000u) & 0x7f800000u;
        b0 = static_cast<uint32_t>(static_cast<int32_t>(b0) - 0x04000000);
        b0 = std::min(b0, 0x7f000000u);
        float inv_scale = std::bit_cast<float>(0x7f000000u - b0);
        sf_out[g / 32] = static_cast<uint8_t>(b0 >> 23);
        for (uint32_t i = 0; i < 32; ++i) {
            fp8_out[g + i] = float_to_fp8_e4m3fn_rne_sat(bf16_to_float(bf16_in[g + i]) * inv_scale);
        }
    }
}

// SwiGLU + BF16 rounding + MXFP8 or MXFP4 quantization (zero heap allocations via preallocated scratch!)
inline void swiglu_and_mx_quant_row(const float* gate_in,
                                    const float* up_in,
                                    uint32_t inter_cols,
                                    float clamp_val,
                                    bool compensated,
                                    QuantMode qmode,
                                    uint16_t* scratch_bf16,
                                    uint8_t* out_q,
                                    uint8_t* out_sf) {
    for (uint32_t c = 0; c < inter_cols; ++c) {
        float g = bf16_to_float(float_to_bf16_rne(gate_in[c]));
        float u = bf16_to_float(float_to_bf16_rne(up_in[c]));
        g = std::min(g, clamp_val);
        u = std::max(-clamp_val, std::min(u, clamp_val));
        float denom = std::exp(-g) + 1.0f;
        float sw;
        if (compensated) {
            float q = g / denom;
            float neg_d = -std::min(denom, 3.402823466e38f);
            float res = std::fma(q, neg_d, g);
            res = res / denom;
            sw = (q + res) * u;
        } else {
            sw = (g / denom) * u;
        }
        scratch_bf16[c] = float_to_bf16_rne(sw);
    }

    if (qmode == QuantMode::kW4A4MXFP4) {
        quant_bf16_to_mxfp4_row_sim(scratch_bf16, out_q, out_sf, inter_cols);
    } else {
        quant_bf16_to_mxfp8_row_sim(scratch_bf16, out_q, out_sf, inter_cols);
    }
}

inline void rail_pack64_orig_ref(const uint16_t* bf16_in, int8_t* q_out, float* scales_out, uint32_t width) {
    for (uint32_t g = 0; g < width; g += 64) {
        float absmax = 0.0f;
        for (uint32_t i = 0; i < 64; ++i) {
            float v = std::fabs(bf16_to_float(bf16_in[g + i]));
            if (v > absmax) absmax = v;
        }
        float scale = absmax / 127.0f;
        float div = (scale > 0.0f) ? scale : 1.0f;
        scales_out[g / 64] = scale;
        for (uint32_t i = 0; i < 64; ++i) {
            float qf = std::nearbyint(bf16_to_float(bf16_in[g + i]) / div);
            q_out[g + i] = static_cast<int8_t>(static_cast<int32_t>(qf));
        }
    }
}

inline void rail_pack64_fast_sim(const uint16_t* bf16_in, int8_t* q_out, float* scales_out, uint32_t width) {
    for (uint32_t g = 0; g < width; g += 64) {
        float absmax = 0.0f;
        for (uint32_t i = 0; i < 64; ++i) {
            float v = std::fabs(bf16_to_float(bf16_in[g + i]));
            if (v > absmax) absmax = v;
        }
        float scale = absmax / 127.0f;
        float div = (scale > 0.0f) ? scale : 1.0f;
        scales_out[g / 64] = scale;
        for (uint32_t i = 0; i < 64; ++i) {
            int32_t qi = static_cast<int32_t>(std::llrint(bf16_to_float(bf16_in[g + i]) / div));
            q_out[g + i] = static_cast<int8_t>(qi);
        }
    }
}

inline void rail_merge64_fast_sim(const int8_t* packed_ndom,
                                  const float* scales_ndom,
                                  const uint16_t* shared_bf16,
                                  uint16_t* out_bf16,
                                  uint32_t width,
                                  uint32_t num_domains,
                                  uint32_t active_dom_mask,
                                  bool has_shared,
                                  const uint16_t* exit_res_bf16 = nullptr) {
    uint32_t ng = width / 64;
    for (uint32_t c = 0; c < width; ++c) {
        float sum = has_shared ? bf16_to_float(shared_bf16[c]) : 0.0f;
        uint32_t g = c / 64;
        for (uint32_t d = 0; d < num_domains; ++d) {
            if (!(active_dom_mask & (1u << d))) continue;
            float val = static_cast<float>(static_cast<int32_t>(packed_ndom[d * width + c]));
            float sc = scales_ndom[d * ng + g];
            sum += val * sc;
        }
        uint16_t rounded_moe = float_to_bf16_rne(sum);
        if (exit_res_bf16 != nullptr) {
            out_bf16[c] = float_to_bf16_rne(bf16_to_float(rounded_moe) + bf16_to_float(exit_res_bf16[c]));
        } else {
            out_bf16[c] = rounded_moe;
        }
    }
}

// Exact pairwise ((d0 + d1) + (d2 + d3)) FP32 tree matching reference_merge_bf16 merge_bf16 + wire64_fast.hpp
inline void rail_merge_bf16_fast_sim(const uint16_t* dom_bf16,
                                     const uint16_t* shared_bf16,
                                     uint16_t* out_bf16,
                                     uint32_t width,
                                     uint32_t num_domains,
                                     uint32_t active_dom_mask,
                                     bool has_shared,
                                     const uint16_t* exit_res_bf16 = nullptr) {
    for (uint32_t c = 0; c < width; ++c) {
        float sum = 0.0f;
        if (num_domains == 4) {
            float left = 0.0f, right = 0.0f;
            if (active_dom_mask & 1u) left += bf16_to_float(dom_bf16[0 * width + c]);
            if (active_dom_mask & 2u) left += bf16_to_float(dom_bf16[1 * width + c]);
            if (active_dom_mask & 4u) right += bf16_to_float(dom_bf16[2 * width + c]);
            if (active_dom_mask & 8u) right += bf16_to_float(dom_bf16[3 * width + c]);
            sum = left + right;
        } else {
            for (uint32_t d = 0; d < num_domains; ++d) {
                if (active_dom_mask & (1u << d))
                    sum += bf16_to_float(dom_bf16[d * width + c]);
            }
        }
        if (has_shared) sum += bf16_to_float(shared_bf16[c]);
        uint16_t rounded_moe = float_to_bf16_rne(sum);
        if (exit_res_bf16 != nullptr) {
            out_bf16[c] = float_to_bf16_rne(bf16_to_float(rounded_moe) + bf16_to_float(exit_res_bf16[c]));
        } else {
            out_bf16[c] = rounded_moe;
        }
    }
}

// Exact Sublayer Fusion Entry `[Add]RMSNorm + Dual MXFP4/MXFP8` matching `vf_fused_rmsnorm_and_mxfp_row`
inline void fused_rmsnorm_and_mx_row_sim(const uint16_t* x_bf16,
                                         const uint16_t* res_in_bf16,
                                         const uint16_t* gamma_bf16,
                                         uint16_t* res_out_bf16,
                                         uint16_t* norm_out_bf16,
                                         uint8_t* out_q,
                                         uint8_t* out_sf,
                                         uint8_t* out_sh_fp8,
                                         uint8_t* out_sh_sf8,
                                         uint32_t width,
                                         float eps,
                                         QuantMode qmode,
                                         bool has_res_in,
                                         bool also_shared_fp8) {
    float sq_sum = 0.0f;
    for (uint32_t c = 0; c < width; ++c) {
        uint16_t r_b = x_bf16[c];
        if (has_res_in) {
            r_b = float_to_bf16_rne(bf16_to_float(x_bf16[c]) + bf16_to_float(res_in_bf16[c]));
            if (res_out_bf16) res_out_bf16[c] = r_b;
        }
        float rf = bf16_to_float(r_b);
        sq_sum += rf * rf;
    }
    float rstd = 1.0f / std::sqrt(sq_sum * (1.0f / static_cast<float>(width)) + eps);
    for (uint32_t c = 0; c < width; ++c) {
        uint16_t r_b = has_res_in ? (res_out_bf16 ? res_out_bf16[c] : float_to_bf16_rne(bf16_to_float(x_bf16[c]) + bf16_to_float(res_in_bf16[c]))) : x_bf16[c];
        float yf = (bf16_to_float(r_b) * rstd) * bf16_to_float(gamma_bf16[c]);
        norm_out_bf16[c] = float_to_bf16_rne(yf);
    }
    if (qmode == QuantMode::kW4A4MXFP4) {
        quant_bf16_to_mxfp4_row_sim(norm_out_bf16, out_q, out_sf, width);
        if (also_shared_fp8 && out_sh_fp8 && out_sh_sf8) {
            quant_bf16_to_mxfp8_row_sim(norm_out_bf16, out_sh_fp8, out_sh_sf8, width);
        }
    } else {
        quant_bf16_to_mxfp8_row_sim(norm_out_bf16, out_q, out_sf, width);
    }
}

// Exact Sublayer Router Scoring (`0=softmax`, `1=sigmoid`, `2=sqrtsoftplus`)
inline void router_score_row_sim(const float* logits,
                                 const float* bias,
                                 float* out_scores,
                                 float* out_biased,
                                 uint32_t num_experts,
                                 uint32_t scoring_mode) {
    if (scoring_mode == 0u) {
        float gmax = -3.402823466e38f;
        for (uint32_t e = 0; e < num_experts; ++e) if (logits[e] > gmax) gmax = logits[e];
        float gsum = 0.0f;
        for (uint32_t e = 0; e < num_experts; ++e) {
            out_scores[e] = std::exp(logits[e] - gmax);
            gsum += out_scores[e];
        }
        for (uint32_t e = 0; e < num_experts; ++e) {
            out_scores[e] = out_scores[e] / gsum;
            out_biased[e] = bias ? (out_scores[e] + bias[e]) : out_scores[e];
        }
        return;
    }
    for (uint32_t e = 0; e < num_experts; ++e) {
        float x = logits[e];
        float sc = 0.0f;
        if (scoring_mode == 1u) {
            sc = 1.0f / (std::exp(-x) + 1.0f);
        } else {
            if (x > 20.0f) sc = std::sqrt(std::max(x, 0.0f));
            else if (x < -15.0f) sc = std::exp(std::min(0.5f * x, 0.0f));
            else {
                float xc = std::max(-20.0f, std::min(20.0f, x));
                sc = std::sqrt(std::max(0.0f, std::log(std::exp(xc) + 1.0f)));
            }
        }
        out_scores[e] = sc;
        out_biased[e] = bias ? (sc + bias[e]) : sc;
    }
}

// ======================== Suite 1: Exhaustive Wire64 & MXFP4 Checks ========================

struct PrimitivesReport {
    uint64_t absmax_values_tested = 0;
    uint64_t channel_values_tested = 0;
    uint64_t scale_bit_mismatches = 0;
    uint64_t int8_code_mismatches = 0;
    uint64_t mxfp4_bf16_patterns_tested = 0;
    uint64_t mxfp4_nan_or_overflow_errors = 0;
    bool a5_64_mega_mx_silu1_equals_0p75 = false;
};

PrimitivesReport run_primitives_exhaustive_check() {
    PrimitivesReport rep{};
    std::array<uint16_t, 64> vec{};
    std::array<int8_t, 64> q_orig{}, q_fast{};
    float sc_orig = 0.0f, sc_fast = 0.0f;

    for (uint32_t exp = 0; exp < 255; ++exp) {
        for (uint32_t mant = 0; mant < 128; ++mant) {
            uint16_t amax_bf16 = static_cast<uint16_t>((exp << 7) | mant);
            float amax_f = bf16_to_float(amax_bf16);
            vec[0] = amax_bf16;
            vec[1] = static_cast<uint16_t>(amax_bf16 | 0x8000u);
            for (uint32_t k = 2; k < 64; ++k) {
                float frac = (static_cast<float>(static_cast<int>(k) - 32) / 31.0f) * amax_f;
                if (std::fabs(frac) > amax_f) frac = amax_f;
                vec[k] = float_to_bf16_rne(frac);
            }
            rail_pack64_orig_ref(vec.data(), q_orig.data(), &sc_orig, 64);
            rail_pack64_fast_sim(vec.data(), q_fast.data(), &sc_fast, 64);
            ++rep.absmax_values_tested;
            rep.channel_values_tested += 64;
            if (std::bit_cast<uint32_t>(sc_orig) != std::bit_cast<uint32_t>(sc_fast)) ++rep.scale_bit_mismatches;
            for (uint32_t k = 0; k < 64; ++k) {
                if (q_orig[k] != q_fast[k]) ++rep.int8_code_mismatches;
            }
        }
    }

    // Exhaustive all-finite-BF16 MXFP4 UE8M0 + E2M1 RNE check
    std::array<uint16_t, 32> bf32{};
    std::array<uint8_t, 16> fp4x2{};
    uint8_t sf = 0;
    for (uint32_t sign = 0; sign < 2; ++sign) {
        for (uint32_t exp = 0; exp < 255; ++exp) {
            for (uint32_t mant = 0; mant < 128; ++mant) {
                uint16_t b = static_cast<uint16_t>((sign << 15) | (exp << 7) | mant);
                bf32.fill(b);
                quant_bf16_to_mxfp4_row_sim(bf32.data(), fp4x2.data(), &sf, 32);
                float deq = fp4_e2m1_to_float(fp4x2[0] & 0xfu) * ue8m0_to_float(sf);
                ++rep.mxfp4_bf16_patterns_tested;
                // Note: for exp == 254 and mant > 96 (> 1.75 * 2^127, near FLT_MAX), 4.0 * 2^126 = 2^128
                // rounds to +Inf in host FP32 even though UE8M0 sf=253 != 255 (valid finite MX scale).
                if (std::isnan(deq) || sf >= 254u || (exp < 254u && std::isinf(deq)))
                    ++rep.mxfp4_nan_or_overflow_errors;
            }
        }
    }

    // Verify exact Ascend 950PR MXFP4 silicon anchor: SiLU(1.0) * 1.0 -> MXFP4 -> 0.75!
    float g1 = 1.0f, u1 = 1.0f;
    std::array<float, 32> gv{}, uv{};
    gv.fill(0.0f); uv.fill(0.0f);
    gv[0] = g1; uv[0] = u1;
    std::array<uint16_t, 32> sbf{};
    swiglu_and_mx_quant_row(gv.data(), uv.data(), 32, 3.402823466e38f, true,
                            QuantMode::kW4A4MXFP4, sbf.data(), fp4x2.data(), &sf);
    float silu1_mxfp4 = fp4_e2m1_to_float(fp4x2[0] & 0xfu) * ue8m0_to_float(sf);
    rep.a5_64_mega_mx_silu1_equals_0p75 = (silu1_mxfp4 == 0.75f);
    return rep;
}

// ======================== Suite 2: Generalized 2-Panel Ring Scheduler Check ========================

enum class BlockPhase : uint32_t { kNone, kSharedLinear1, kSharedLinear2, kLinear1, kLinear2 };

struct LinearTaskState {
    uint32_t shared_l1_task_base = 0;
    uint32_t shared_l2_task_base = 0;
    uint32_t l1_task_base = 0;
    uint32_t l2_task_base = 0;
};

uint32_t take_linear_task_generic(uint32_t num_shared_tokens,
                                  bool has_shared,
                                  uint32_t num_total_m_blocks,
                                  uint32_t kNumLinear1NBlocks,
                                  uint32_t kNumLinear2NBlocks,
                                  LinearTaskState& state,
                                  uint32_t core_idx,
                                  BlockPhase& block_phase,
                                  bool metadata_ready) {
    constexpr uint32_t kNumAICores = 28;
    constexpr uint32_t kBlockM = 256;
    constexpr uint32_t kNumRingBlocks = 28;
    const uint32_t kHalfL2NBlocks = kNumLinear2NBlocks / 2;

    if (has_shared && num_shared_tokens > 0) {
        uint32_t num_shared_m = (num_shared_tokens + kBlockM - 1) / kBlockM;
        uint32_t total_sl1 = num_shared_m * kNumLinear1NBlocks;
        uint32_t total_sl2 = num_shared_m * kNumLinear2NBlocks;
        while (state.shared_l1_task_base < total_sl1 || state.shared_l2_task_base < total_sl2) {
            bool is_l1 = state.shared_l2_task_base >= total_sl2;
            if (!is_l1 && state.shared_l1_task_base < total_sl1) {
                uint32_t next_l2_m = ((std::min(state.shared_l2_task_base + kNumAICores, total_sl2) + kNumLinear2NBlocks - 1) / kNumLinear2NBlocks);
                is_l1 = state.shared_l1_task_base < std::min(next_l2_m * kNumLinear1NBlocks + kNumAICores, total_sl1);
            }
            auto& base = is_l1 ? state.shared_l1_task_base : state.shared_l2_task_base;
            uint32_t lim = is_l1 ? total_sl1 : total_sl2;
            uint32_t shared_worker = is_l1 ? ((kNumAICores - 1u) - core_idx) : core_idx;
            uint32_t idx = base + shared_worker;
            base += kNumAICores;
            if (idx < lim) {
                block_phase = is_l1 ? BlockPhase::kSharedLinear1 : BlockPhase::kSharedLinear2;
                return idx;
            }
        }
    }

    if (!metadata_ready) {
        block_phase = BlockPhase::kNone;
        return ~uint32_t{0};
    }

    const uint32_t split_block = num_total_m_blocks > kNumRingBlocks ? (num_total_m_blocks - kNumRingBlocks + 4u) : 0u;
    const uint32_t tail_blocks = num_total_m_blocks - split_block;
    const uint32_t total_l1_tasks = num_total_m_blocks * kNumLinear1NBlocks;
    const uint32_t prefix_l2_tasks = split_block * kNumLinear2NBlocks;
    const uint32_t panel0_tail_tasks = tail_blocks * kHalfL2NBlocks;
    const uint32_t total_l2_tasks = num_total_m_blocks * kNumLinear2NBlocks;

    while (state.l1_task_base < total_l1_tasks || state.l2_task_base < total_l2_tasks) {
        bool is_linear1 = state.l2_task_base >= total_l2_tasks;
        if (!is_linear1 && state.l1_task_base < total_l1_tasks) {
            const uint32_t next_l2_end = std::min(state.l2_task_base + kNumAICores, total_l2_tasks);
            uint32_t max_needed_m_block = 0;
            if (next_l2_end <= prefix_l2_tasks) {
                max_needed_m_block = (next_l2_end + kNumLinear2NBlocks - 1) / kNumLinear2NBlocks;
            } else {
                const uint32_t tail_ord = next_l2_end - prefix_l2_tasks;
                if (tail_ord <= panel0_tail_tasks) {
                    max_needed_m_block = split_block + (tail_ord + kHalfL2NBlocks - 1) / kHalfL2NBlocks;
                } else {
                    max_needed_m_block = num_total_m_blocks;
                }
            }
            const uint32_t required_l1_end = max_needed_m_block * kNumLinear1NBlocks;
            is_linear1 = state.l1_task_base < std::min(required_l1_end + kNumAICores, total_l1_tasks);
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
            if (raw_idx < prefix_l2_tasks) return raw_idx;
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

struct SchedulerReport {
    uint32_t configs_tested = 0;
    uint32_t deadlocks = 0;
    uint32_t coverage_errors = 0;
    uint32_t panel_order_violations = 0;
};

SchedulerReport run_panel_scheduler_exhaustive_check() {
    SchedulerReport rep{};
    constexpr uint32_t kCores = 28;
    constexpr uint32_t kRing = 28;
    // Test BOTH DeepSeek (L1N=18, L2N=20=2x10) AND W4A4-256e-Top8 (L1N=16, L2N=24=2x12)!
    const std::array<std::pair<uint32_t, uint32_t>, 2> shapes{{{18u, 20u}, {16u, 24u}}};

    for (auto [kL1N, kL2N] : shapes) {
        for (bool has_shared : {false, true}) {
            for (uint32_t num_m = 0; num_m <= 120; ++num_m) {
                ++rep.configs_tested;
                std::array<LinearTaskState, kCores> states{};
                struct Task { BlockPhase phase; uint32_t idx; };
                std::array<std::vector<Task>, kCores> queues{};
                std::array<size_t, kCores> pc{};

                for (uint32_t c = 0; c < kCores; ++c) {
                    if (has_shared) {
                        while (true) {
                            BlockPhase ph;
                            uint32_t idx = take_linear_task_generic(64, true, 0, kL1N, kL2N, states[c], c, ph, false);
                            if (ph == BlockPhase::kNone) break;
                            queues[c].push_back({ph, idx});
                        }
                    }
                    while (true) {
                        BlockPhase ph;
                        uint32_t idx = take_linear_task_generic(64, has_shared, num_m, kL1N, kL2N, states[c], c, ph, true);
                        if (ph == BlockPhase::kNone) break;
                        queues[c].push_back({ph, idx});
                    }
                }

                std::vector<uint32_t> dispatched(num_m, 0), l1_done(num_m, 0);
                std::vector<uint32_t> l2_p0_done(num_m, 0), l2_all_done(num_m, 0);
                std::vector<uint32_t> p0_pushed(num_m, 0), combine_sent(num_m, 0);
                std::vector<uint32_t> l1_seen(num_m * kL1N, 0), l2_seen(num_m * kL2N, 0);
                uint32_t shared_l1_done = 0;
                uint32_t pull_cursor = 0, push_p0_cursor = 0, push_p1_cursor = 0, push_completed_m_blocks = 0;
                constexpr uint32_t kNumMBlocksPerWait = 32u * kCores / 256u;
                uint32_t split_block = num_m > kRing ? (num_m - kRing + 4u) : 0u;

                uint32_t guard_iters = 0;
                while (guard_iters++ < 250000) {
                    bool progress = false;
                    if (pull_cursor < num_m && (pull_cursor < kRing || l1_done[pull_cursor - kRing] == kL1N)) {
                        dispatched[pull_cursor++] = 1;
                        progress = true;
                    }
                    if (push_p0_cursor < num_m && l2_p0_done[push_p0_cursor] == kL2N / 2) {
                        p0_pushed[push_p0_cursor++] = 1;
                        progress = true;
                    }
                    if (push_p1_cursor < num_m && push_p1_cursor < push_p0_cursor && l2_all_done[push_p1_cursor] == kL2N) {
                        ++push_p1_cursor;
                        if ((num_m > kRing) && (push_p1_cursor % kNumMBlocksPerWait == 0 || push_p1_cursor == num_m)) {
                            for (uint32_t blk = push_completed_m_blocks; blk < push_p1_cursor; ++blk)
                                combine_sent[blk] = 1;
                            push_completed_m_blocks = push_p1_cursor;
                        }
                        progress = true;
                    }
                    for (uint32_t c = 0; c < kCores; ++c) {
                        if (pc[c] >= queues[c].size()) continue;
                        auto t = queues[c][pc[c]];
                        if (t.phase == BlockPhase::kSharedLinear1) {
                            ++shared_l1_done; ++pc[c]; progress = true;
                        } else if (t.phase == BlockPhase::kSharedLinear2) {
                            if (shared_l1_done >= kL1N) { ++pc[c]; progress = true; }
                        } else if (t.phase == BlockPhase::kLinear1) {
                            uint32_t mb = t.idx / kL1N;
                            if (dispatched[mb] && (mb < kRing || l2_all_done[mb - kRing] == kL2N)) {
                                ++l1_seen[t.idx]; ++l1_done[mb]; ++pc[c]; progress = true;
                            }
                        } else if (t.phase == BlockPhase::kLinear2) {
                            uint32_t mb = t.idx / kL2N;
                            uint32_t nb = t.idx % kL2N;
                            if (l1_done[mb] == kL1N && (mb < kRing || combine_sent[mb - kRing] == 1)) {
                                ++l2_seen[t.idx];
                                if (nb < kL2N / 2) ++l2_p0_done[mb];
                                ++l2_all_done[mb];
                                ++pc[c]; progress = true;
                            }
                        }
                    }
                    bool all_done = (pull_cursor == num_m && push_p0_cursor == num_m && push_p1_cursor == num_m);
                    for (uint32_t c = 0; c < kCores; ++c) if (pc[c] < queues[c].size()) all_done = false;
                    if (all_done) break;
                    if (!progress) { ++rep.deadlocks; break; }
                }
                for (uint32_t x : l1_seen) if (x != 1) ++rep.coverage_errors;
                for (uint32_t x : l2_seen) if (x != 1) ++rep.coverage_errors;
                for (uint32_t c = 0; c < kCores; ++c) {
                    bool seen_tail_p1 = false;
                    for (auto t : queues[c]) {
                        if (t.phase == BlockPhase::kLinear2) {
                            uint32_t mb = t.idx / kL2N, nb = t.idx % kL2N;
                            if (mb >= split_block) {
                                if (nb >= kL2N / 2) seen_tail_p1 = true;
                                else if (seen_tail_p1) ++rep.panel_order_violations;
                            }
                        }
                    }
                }
            }
        }
    }
    return rep;
}

// ======================== Generic Model Spec & Weight Bank ========================

struct ModelSpec {
    std::string model_name;
    uint32_t num_domains;       // 1 (EP4), 2 (EP8), 4 (EP16)
    uint32_t logical_experts;   // 256 (W4A4-256e-Top8) or 384 (W4A8-384e-Top6)
    uint32_t topk;              // 8 (W4A4-256e-Top8) or 6 (W4A8-384e-Top6)
    uint32_t hidden;            // 6144 (W4A4-256e-Top8) or 5120 (W4A8-384e-Top6)
    uint32_t inter_hidden;      // 2048 (W4A4-256e-Top8) or 2304 (W4A8-384e-Top6)
    uint32_t max_rows;          // up to 128
    QuantMode quant_mode;       // kW4A4MXFP4 or kW4A8MXFP
    ReturnMode return_mode;     // kInt8Group64 or kBf16Exact
    float clamp_val;            // FLT_MAX (W4A4-256e-Top8) or 10.0f (W4A8-384e-Top6)

    uint32_t num_cards() const { return 4 * num_domains; }
    uint32_t panel_cols() const { return hidden / 2; }
    uint32_t act_row_bytes() const { return quant_mode == QuantMode::kW4A4MXFP4 ? (hidden / 2) : hidden; }
    uint32_t sf_row_bytes() const { return hidden / 32; }
    uint32_t wire_half_bytes() const {
        return return_mode == ReturnMode::kBf16Exact
            ? (panel_cols() * 2)
            : (panel_cols() + (panel_cols() / 64) * 4);
    }
    uint32_t half_packet_stride() const { return align_up(wire_half_bytes(), 128u); }
    uint32_t packet_stride() const { return 2 * half_packet_stride(); }
};

ModelSpec make_deepseek_spec(uint32_t max_rows = 96) {
    return ModelSpec{
        "W4A8-384e-Top6", 4, 384, 6, 5120, 2304, max_rows,
        QuantMode::kW4A8MXFP, ReturnMode::kInt8Group64, 10.0f
    };
}

ModelSpec make_w4a4_256e_spec(uint32_t num_domains = 4,
                          uint32_t max_rows = 64,
                          ReturnMode ret_mode = ReturnMode::kInt8Group64) {
    return ModelSpec{
        "W4A4-256e-Top8", num_domains, 256, 8, 6144, 2048, max_rows,
        QuantMode::kW4A4MXFP4, ret_mode, 3.402823466e38f
    };
}

ModelSpec make_w8a8_256e_spec(uint32_t num_domains = 4,
                              uint32_t max_rows = 64,
                              ReturnMode ret_mode = ReturnMode::kInt8Group64) {
    return ModelSpec{
        "W8A8-256e-Top8", num_domains, 256, 8, 6144, 2048, max_rows,
        QuantMode::kW8A8MXFP8, ret_mode, 3.402823466e38f
    };
}

// 16-expert physical bank storing PRE-DECODED float weights alongside exact FP4/FP8 quantized weights,
// making inner dot products 100% bit-exact AND blazing fast (zero per-row LUT / vector mallocs!).
struct GenericWeightBank {
    static constexpr uint32_t kBankSize = 16;
    QuantMode quant_mode;
    QuantMode sh_quant_mode; // Supports mixed W8A8 MXFP8 Shared + W4A4 MXFP4 Routed (W4A4-256e-Top8)!
    uint32_t k_eff;
    uint32_t i_eff;
    uint32_t out_cols;

    // Pre-multiplied (weight_val * ue8m0_scale) per 32-element MX block:
    // Note: in Ascend 950PR asc_mmad_mx, each 32-element MX block computes:
    //   sum_{j=0..31}(a_j * b_j) * (scale_a * scale_b)!
    // So storing raw unscaled `b_j` in float + `scale_b` per 32-element block reproduces hardware
    // block-scaled MX MMA to 0 ULP!
    std::vector<float> l1_w, l1_s, l2_w, l2_s;
    std::vector<float> sh_l1_w, sh_l1_s, sh_l2_w, sh_l2_s;

    static GenericWeightBank create(const ModelSpec& spec, uint32_t k_eff, uint32_t i_eff, uint64_t seed,
                                    bool mixed_fp8_shared = false) {
        GenericWeightBank w;
        w.quant_mode = spec.quant_mode;
        w.sh_quant_mode = mixed_fp8_shared ? QuantMode::kW4A8MXFP : spec.quant_mode;
        w.k_eff = k_eff;
        w.i_eff = i_eff;
        w.out_cols = spec.hidden;
        uint32_t k_sf = k_eff / 32;
        uint32_t i_sf = i_eff / 32;

        w.l1_w.resize(static_cast<size_t>(kBankSize) * 2 * i_eff * k_eff);
        w.l1_s.resize(static_cast<size_t>(kBankSize) * 2 * i_eff * k_sf);
        w.l2_w.resize(static_cast<size_t>(kBankSize) * w.out_cols * i_eff);
        w.l2_s.resize(static_cast<size_t>(kBankSize) * w.out_cols * i_sf);
        w.sh_l1_w.resize(static_cast<size_t>(2 * i_eff) * k_eff);
        w.sh_l1_s.resize(static_cast<size_t>(2 * i_eff) * k_sf);
        w.sh_l2_w.resize(static_cast<size_t>(w.out_cols) * i_eff);
        w.sh_l2_s.resize(static_cast<size_t>(w.out_cols) * i_sf);

        std::mt19937_64 rng(seed);
        auto sample_elem_for = [&](QuantMode qm, bool true_fp8_w) -> float {
            if (true_fp8_w) {
                uint8_t code = static_cast<uint8_t>((rng() % 110u) | ((rng() & 1ull) ? 0x80u : 0x00u));
                return fp8_e4m3fn_to_float(code);
            }
            uint8_t nib = static_cast<uint8_t>(rng() & 0xfu);
            if (qm == QuantMode::kW4A4MXFP4) {
                return fp4_e2m1_to_float(nib);
            } else {
                return fp8_e4m3fn_to_float(fp4_nibble_to_scaled_fp8(nib));
            }
        };
        auto sample_scale_for = [&](QuantMode qm, uint32_t mod, bool true_fp8_w) -> float {
            uint8_t exp_u8 = true_fp8_w
                ? static_cast<uint8_t>(127 - 7 + (rng() % mod))
                : ((qm == QuantMode::kW4A4MXFP4)
                    ? static_cast<uint8_t>(127 - 6 + (rng() % mod))
                    : static_cast<uint8_t>(127 + 6 - 5 + (rng() % mod)));
            return ue8m0_to_float(exp_u8);
        };

        const bool routed_true_fp8 = (w.quant_mode == QuantMode::kW8A8MXFP8);
        const bool shared_true_fp8 = mixed_fp8_shared || (w.sh_quant_mode == QuantMode::kW8A8MXFP8);
        for (auto& v : w.l1_w) v = sample_elem_for(w.quant_mode, routed_true_fp8);
        for (auto& v : w.l1_s) v = sample_scale_for(w.quant_mode, 3, routed_true_fp8);
        for (auto& v : w.l2_w) v = sample_elem_for(w.quant_mode, routed_true_fp8);
        for (auto& v : w.l2_s) v = sample_scale_for(w.quant_mode, 3, routed_true_fp8);
        for (auto& v : w.sh_l1_w) v = sample_elem_for(w.sh_quant_mode, shared_true_fp8);
        for (auto& v : w.sh_l1_s) v = sample_scale_for(w.sh_quant_mode, 2, shared_true_fp8);
        for (auto& v : w.sh_l2_w) v = sample_elem_for(w.sh_quant_mode, shared_true_fp8);
        for (auto& v : w.sh_l2_s) v = sample_scale_for(w.sh_quant_mode, 2, shared_true_fp8);
        return w;
    }
};

struct alignas(64) ThreadComputeScratch {
    std::array<float, 8192> x_unscaled{};
    std::array<float, 256> x_sc{};
    std::array<float, 4096> gate{};
    std::array<float, 4096> up{};
    std::array<uint16_t, 4096> swiglu_bf16{};
    std::array<uint8_t, 4096> inter_q{};
    std::array<uint8_t, 256> inter_sf{};
    std::array<float, 4096> inter_unscaled{};
    std::array<float, 256> inter_sc{};
};

// Zero-malloc single-expert compute supporting BOTH W4A8MXFP and native 950PR W4A4MXFP4!
void compute_expert_row_fast(const GenericWeightBank& w,
                             uint32_t logical_expert_id,
                             bool is_shared,
                             const uint8_t* x_q,
                             const uint8_t* x_sf,
                             float clamp_val,
                             bool compensated,
                             ThreadComputeScratch& sc,
                             uint16_t* out_bf16,
                             uint32_t col_begin,
                             uint32_t col_end) {
    const uint32_t k_eff = w.k_eff;
    const uint32_t i_eff = w.i_eff;
    const uint32_t k_sf = k_eff / 32;
    const uint32_t i_sf = i_eff / 32;

    const uint32_t bank_id = logical_expert_id % GenericWeightBank::kBankSize;
    const uint32_t row_shift = (logical_expert_id / GenericWeightBank::kBankSize) * 7u;

    const float* w1 = is_shared ? w.sh_l1_w.data() : (w.l1_w.data() + static_cast<size_t>(bank_id) * 2 * i_eff * k_eff);
    const float* s1 = is_shared ? w.sh_l1_s.data() : (w.l1_s.data() + static_cast<size_t>(bank_id) * 2 * i_eff * k_sf);
    const float* w2 = is_shared ? w.sh_l2_w.data() : (w.l2_w.data() + static_cast<size_t>(bank_id) * w.out_cols * i_eff);
    const float* s2 = is_shared ? w.sh_l2_s.data() : (w.l2_s.data() + static_cast<size_t>(bank_id) * w.out_cols * i_sf);

    const QuantMode task_qm = is_shared ? w.sh_quant_mode : w.quant_mode;
    for (uint32_t g = 0; g < k_sf; ++g) sc.x_sc[g] = ue8m0_to_float(x_sf[g]);
    if (task_qm == QuantMode::kW4A4MXFP4) {
        for (uint32_t b = 0; b < k_eff / 2; ++b) {
            uint8_t byte = x_q[b];
            sc.x_unscaled[2 * b] = fp4_e2m1_to_float(byte & 0xfu);
            sc.x_unscaled[2 * b + 1] = fp4_e2m1_to_float(byte >> 4);
        }
    } else {
        for (uint32_t j = 0; j < k_eff; ++j) sc.x_unscaled[j] = fp8_e4m3fn_to_float(x_q[j]);
    }

    for (uint32_t n = 0; n < 2 * i_eff; ++n) {
        uint32_t pn = is_shared ? n : ((n + row_shift) % (2 * i_eff));
        const float* wn = w1 + static_cast<size_t>(pn) * k_eff;
        const float* sn = s1 + static_cast<size_t>(pn) * k_sf;
        float acc = 0.0f;
        for (uint32_t g = 0; g < k_sf; ++g) {
            float block_dot = 0.0f;
            const float* xg = sc.x_unscaled.data() + g * 32;
            const float* wg = wn + g * 32;
            for (uint32_t j = 0; j < 32; ++j) block_dot += xg[j] * wg[j];
            acc += block_dot * (sc.x_sc[g] * sn[g]);
        }
        if (n < i_eff) sc.gate[n] = acc;
        else sc.up[n - i_eff] = acc;
    }

    swiglu_and_mx_quant_row(sc.gate.data(), sc.up.data(), i_eff, clamp_val, compensated,
                            task_qm, sc.swiglu_bf16.data(), sc.inter_q.data(), sc.inter_sf.data());

    for (uint32_t g = 0; g < i_sf; ++g) sc.inter_sc[g] = ue8m0_to_float(sc.inter_sf[g]);
    if (task_qm == QuantMode::kW4A4MXFP4) {
        for (uint32_t b = 0; b < i_eff / 2; ++b) {
            uint8_t byte = sc.inter_q[b];
            sc.inter_unscaled[2 * b] = fp4_e2m1_to_float(byte & 0xfu);
            sc.inter_unscaled[2 * b + 1] = fp4_e2m1_to_float(byte >> 4);
        }
    } else {
        for (uint32_t j = 0; j < i_eff; ++j) sc.inter_unscaled[j] = fp8_e4m3fn_to_float(sc.inter_q[j]);
    }

    for (uint32_t col = col_begin; col < col_end; ++col) {
        uint32_t pcol = is_shared ? col : ((col + row_shift * 13u) % w.out_cols);
        const float* wc = w2 + static_cast<size_t>(pcol) * i_eff;
        const float* sc_w = s2 + static_cast<size_t>(pcol) * i_sf;
        float acc = 0.0f;
        for (uint32_t g = 0; g < i_sf; ++g) {
            float block_dot = 0.0f;
            const float* ag = sc.inter_unscaled.data() + g * 32;
            const float* wg = wc + g * 32;
            for (uint32_t j = 0; j < 32; ++j) block_dot += ag[j] * wg[j];
            acc += block_dot * (sc.inter_sc[g] * sc_w[g]);
        }
        out_bf16[col] = float_to_bf16_rne(acc);
    }
}

// Golden Multi-Kernel Reference supporting EP4/EP8/EP16, W4A8/W4A4, Fused BF16 Entry, and INT8/BF16 Return!
void compute_golden_multikernel_reference(const ModelSpec& spec,
                                          const GenericWeightBank& w,
                                          uint32_t rows,
                                          bool fused_bf16_entry,
                                          const std::vector<uint16_t>& raw_bf16,
                                          const std::vector<uint8_t>& pre_q,
                                          const std::vector<uint8_t>& pre_sf,
                                          const std::vector<int32_t>& all_ids,
                                          const std::vector<float>& all_gates,
                                          bool compensated,
                                          bool fuse_shared,
                                          std::vector<uint16_t>& golden_out) {
    const uint32_t n_cards = spec.num_cards();
    const uint32_t ndom = spec.num_domains;
    const uint32_t dom_exp = spec.logical_experts / ndom;
    const uint32_t topk = spec.topk;
    const uint32_t H = spec.hidden;
    const uint32_t act_bytes = spec.act_row_bytes();
    const uint32_t sf_bytes = spec.sf_row_bytes();

    golden_out.assign(static_cast<size_t>(n_cards) * rows * H, 0);

    std::vector<std::thread> pool;
    pool.reserve(n_cards);
    for (uint32_t rank = 0; rank < n_cards; ++rank) {
        pool.emplace_back([&, rank]() {
            static thread_local ThreadComputeScratch scratch;
            std::vector<uint8_t> q_row(act_bytes), sf_row(sf_bytes);
            std::vector<uint16_t> slot_bf16(static_cast<size_t>(topk) * H);
            std::vector<uint16_t> shared_bf16(H, 0);
            std::vector<uint16_t> dom_bf16(static_cast<size_t>(ndom) * H, 0);
            std::vector<int8_t> dom_q(static_cast<size_t>(ndom) * H, 0);
            std::vector<float> dom_sc(static_cast<size_t>(ndom) * (H / 64), 0.0f);

            for (uint32_t r = 0; r < rows; ++r) {
                size_t row_idx = static_cast<size_t>(rank) * rows + r;
                const uint8_t* x_ptr = nullptr;
                const uint8_t* sf_ptr = nullptr;
                if (fused_bf16_entry) {
                    const uint16_t* bf_in = raw_bf16.data() + row_idx * H;
                    if (spec.quant_mode == QuantMode::kW4A4MXFP4)
                        quant_bf16_to_mxfp4_row_sim(bf_in, q_row.data(), sf_row.data(), H);
                    else
                        quant_bf16_to_mxfp8_row_sim(bf_in, q_row.data(), sf_row.data(), H);
                    x_ptr = q_row.data();
                    sf_ptr = sf_row.data();
                } else {
                    x_ptr = pre_q.data() + row_idx * act_bytes;
                    sf_ptr = pre_sf.data() + row_idx * sf_bytes;
                }

                const int32_t* ids_ptr = all_ids.data() + row_idx * topk;
                const float* gates_ptr = all_gates.data() + row_idx * topk;

                if (fuse_shared) {
                    compute_expert_row_fast(w, 0, true, x_ptr, sf_ptr, spec.clamp_val, compensated,
                                            scratch, shared_bf16.data(), 0, H);
                }

                uint32_t active_dom_mask = 0;
                uint32_t computed_mask = 0;
                for (uint32_t k = 0; k < topk; ++k) {
                    int32_t eid = ids_ptr[k];
                    if (eid >= 0 && static_cast<uint32_t>(eid) < spec.logical_experts) {
                        compute_expert_row_fast(w, static_cast<uint32_t>(eid), false, x_ptr, sf_ptr,
                                                spec.clamp_val, compensated, scratch,
                                                slot_bf16.data() + static_cast<size_t>(k) * H, 0, H);
                        computed_mask |= (1u << k);
                        active_dom_mask |= (1u << (static_cast<uint32_t>(eid) / dom_exp));
                    }
                }

                for (uint32_t d = 0; d < ndom; ++d) {
                    if (!(active_dom_mask & (1u << d))) continue;
                    uint16_t* red_dst = dom_bf16.data() + static_cast<size_t>(d) * H;
                    for (uint32_t c = 0; c < H; ++c) {
                        float sum = 0.0f;
                        for (uint32_t k = 0; k < topk; ++k) {
                            int32_t eid = ids_ptr[k];
                            if ((computed_mask & (1u << k)) && (static_cast<uint32_t>(eid) / dom_exp == d)) {
                                sum += bf16_to_float(slot_bf16[static_cast<size_t>(k) * H + c]) * gates_ptr[k];
                            }
                        }
                        red_dst[c] = float_to_bf16_rne(sum);
                    }
                    if (spec.return_mode == ReturnMode::kInt8Group64) {
                        rail_pack64_orig_ref(red_dst, dom_q.data() + static_cast<size_t>(d) * H,
                                             dom_sc.data() + static_cast<size_t>(d) * (H / 64), H);
                    }
                }

                uint16_t* out_dst = golden_out.data() + row_idx * H;
                if (spec.return_mode == ReturnMode::kBf16Exact) {
                    rail_merge_bf16_fast_sim(dom_bf16.data(), shared_bf16.data(), out_dst,
                                             H, ndom, active_dom_mask, fuse_shared);
                } else {
                    rail_merge64_fast_sim(dom_q.data(), dom_sc.data(), shared_bf16.data(), out_dst,
                                          H, ndom, active_dom_mask, fuse_shared);
                }
            }
        });
    }
    for (auto& t : pool) t.join();
}

// ======================== Concurrent Multi-Rank Device Cluster State ========================

struct alignas(64) AtomicEpochCell {
    std::atomic<uint64_t> value{0};
    uint64_t pad[7]{};
};

struct alignas(64) SimMetaHeader {
    std::atomic<uint64_t> epoch{0};
    uint64_t bitmap_lo = 0;
    uint64_t bitmap_hi = 0;
    uint32_t num_rows = 0;
    uint32_t pad[9]{};
};

struct GenericCardMemory {
    ModelSpec spec;
    uint32_t slots_per_card;
    uint64_t persistent_epoch = 0;
    AtomicEpochCell credit_ack[4];
    SimMetaHeader meta_inbox[4];
    AtomicEpochCell bucket_ready[4][4];
    AtomicEpochCell ub_panel_done[2][4];
    AtomicEpochCell return_panel_ready[2][4];
    AtomicEpochCell ub_barrier_epoch[3];
    AtomicEpochCell ub_epoch_done[4];
    AtomicEpochCell island_meta_published;
    AtomicEpochCell ub_tp2_rs_ready;
    AtomicEpochCell ub_tp2_ag_ready;

    std::vector<uint8_t> entry_quant_act;
    std::vector<uint8_t> entry_quant_sf;
    std::vector<uint8_t> input_acts;
    std::vector<uint8_t> input_sf;
    std::vector<int64_t> input_topk_idx;
    std::vector<uint32_t> input_topk_w;
    std::vector<std::vector<uint64_t>> recv_token_meta;
    std::vector<uint16_t> combine_input;
    std::vector<uint8_t> return_inbox;
    std::vector<uint16_t> tp2_rs_inbox;
    std::vector<uint16_t> tp2_ag_inbox;

    GenericCardMemory(const ModelSpec& s, uint32_t slots, bool dirty_init)
        : spec(s), slots_per_card(slots) {
        uint8_t fill = dirty_init ? 0xefu : 0u;
        uint32_t max_tok = spec.num_domains * spec.max_rows;
        entry_quant_act.assign(static_cast<size_t>(spec.max_rows) * spec.act_row_bytes(), fill);
        entry_quant_sf.assign(static_cast<size_t>(spec.max_rows) * spec.sf_row_bytes(), fill);
        input_acts.assign(static_cast<size_t>(max_tok) * spec.act_row_bytes(), fill);
        input_sf.assign(static_cast<size_t>(max_tok) * spec.sf_row_bytes(), fill);
        input_topk_idx.assign(static_cast<size_t>(max_tok) * spec.topk, dirty_init ? int64_t{99999} : int64_t{-1});
        input_topk_w.assign(static_cast<size_t>(max_tok) * spec.topk, dirty_init ? 0x7fc00000u : 0u);
        recv_token_meta.resize(static_cast<size_t>(slots_per_card) * 4);
        combine_input.assign(static_cast<size_t>(spec.topk + 1) * max_tok * spec.hidden, dirty_init ? 0x7fffu : 0u);
        return_inbox.assign(static_cast<size_t>(4) * spec.num_domains * spec.max_rows * spec.packet_stride(), fill);
        tp2_rs_inbox.assign(static_cast<size_t>(4) * spec.max_rows * spec.hidden, dirty_init ? 0x7fffu : 0u);
        tp2_ag_inbox.assign(static_cast<size_t>(4) * spec.max_rows * spec.hidden, dirty_init ? 0x7fffu : 0u);
    }

    uint8_t* return_slot(uint64_t epoch, uint32_t compute_dom, uint32_t row, uint32_t panel) {
        size_t buf_idx = static_cast<size_t>(epoch & 3ull);
        size_t dom_stride = static_cast<size_t>(spec.max_rows) * spec.packet_stride();
        size_t ep_stride = static_cast<size_t>(spec.num_domains) * dom_stride;
        return return_inbox.data() + buf_idx * ep_stride + compute_dom * dom_stride +
               static_cast<size_t>(row) * spec.packet_stride() + panel * spec.half_packet_stride();
    }

    uint16_t* tp2_rs_slot(uint64_t epoch) {
        return tp2_rs_inbox.data() + static_cast<size_t>(epoch & 3ull) * spec.max_rows * spec.hidden;
    }

    uint16_t* tp2_ag_slot(uint64_t epoch) {
        return tp2_ag_inbox.data() + static_cast<size_t>(epoch & 3ull) * spec.max_rows * spec.hidden;
    }
};

struct GenericLaunchOptions {
    uint32_t slots_per_card = 24;
    bool fuse_shared_expert = false;
    bool compensated_swiglu = true;
    bool inject_thread_jitter = false;
    bool fused_bf16_entry = false;
    std::array<std::vector<uint32_t>, 4> physical_to_logical{};
    uint32_t table_period = 0;
    std::vector<int32_t> remap_table{};
    std::array<std::vector<int32_t>, 4> mirror_lut{};
};

GenericLaunchOptions make_generic_options(const ModelSpec& spec,
                                          bool compensated = true,
                                          bool fuse_shared = false,
                                          bool jitter = false,
                                          bool fused_bf16 = false) {
    GenericLaunchOptions opt;
    uint32_t dom_exp = spec.logical_experts / spec.num_domains;
    opt.slots_per_card = dom_exp / 4;
    opt.compensated_swiglu = compensated;
    opt.fuse_shared_expert = fuse_shared;
    opt.inject_thread_jitter = jitter;
    opt.fused_bf16_entry = fused_bf16;
    for (uint32_t d = 0; d < spec.num_domains; ++d) {
        opt.physical_to_logical[d].resize(dom_exp);
        for (uint32_t e = 0; e < dom_exp; ++e) opt.physical_to_logical[d][e] = d * dom_exp + e;
        opt.mirror_lut[d].assign(spec.logical_experts, -1);
    }
    return opt;
}

GenericLaunchOptions make_ds_slots25_options(const int32_t* ids, uint32_t total_routes) {
    auto spec = make_deepseek_spec(96);
    auto opt = make_generic_options(spec, true, false, true, false);
    opt.slots_per_card = 25;
    opt.table_period = 4;
    opt.remap_table.resize(4 * 384);
    std::array<uint32_t, 384> freq{};
    for (uint32_t i = 0; i < total_routes; ++i) if (ids[i] >= 0 && ids[i] < 384) ++freq[ids[i]];

    for (uint32_t d = 0; d < 4; ++d) {
        opt.physical_to_logical[d].resize(100);
        std::vector<std::pair<uint32_t, uint32_t>> dom_hot;
        for (uint32_t le = 0; le < 96; ++le) {
            uint32_t phys_in_dom = (le / 24) * 25 + (le % 24);
            uint32_t log_id = d * 96 + le;
            opt.physical_to_logical[d][phys_in_dom] = log_id;
            dom_hot.push_back({freq[log_id], log_id});
        }
        std::sort(dom_hot.begin(), dom_hot.end(), std::greater<>());
        for (uint32_t c = 0; c < 4; ++c) opt.physical_to_logical[d][c * 25 + 24] = dom_hot[c].second;
        for (uint32_t le = 0; le < 96; ++le) {
            uint32_t log_id = d * 96 + le;
            uint32_t base_phys = d * 100 + (le / 24) * 25 + (le % 24);
            int rep_card = -1;
            for (uint32_t c = 0; c < 4; ++c) if (dom_hot[c].second == log_id) { rep_card = static_cast<int>(c); break; }
            for (uint32_t p = 0; p < 4; ++p) {
                uint32_t chosen = (rep_card >= 0 && (p & 1u) == 1u)
                    ? (d * 100 + static_cast<uint32_t>(rep_card) * 25 + 24)
                    : base_phys;
                opt.remap_table[p * 384 + log_id] = static_cast<int32_t>(chosen);
            }
        }
    }
    return opt;
}

GenericLaunchOptions make_ds_mirror28_options(const int32_t* ids, uint32_t rows) {
    auto spec = make_deepseek_spec(96);
    auto opt = make_generic_options(spec, true, false, true, false);
    opt.slots_per_card = 28;
    opt.table_period = 1;
    opt.remap_table.resize(384);
    for (uint32_t d = 0; d < 4; ++d) {
        opt.physical_to_logical[d].resize(112);
        for (uint32_t le = 0; le < 96; ++le) {
            uint32_t phys_in_dom = (le / 24) * 28 + (le % 24);
            opt.physical_to_logical[d][phys_in_dom] = d * 96 + le;
            opt.remap_table[d * 96 + le] = static_cast<int32_t>(d * 112 + phys_in_dom);
        }
        std::vector<std::pair<uint32_t, uint32_t>> remote_freq(384);
        for (uint32_t e = 0; e < 384; ++e) remote_freq[e] = {0, e};
        for (uint32_t lane = 0; lane < 4; ++lane) {
            uint32_t rank = d * 4 + lane;
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t k = 0; k < 6; ++k) {
                    int32_t eid = ids[(rank * rows + r) * 6 + k];
                    if (eid >= 0 && eid < 384 && static_cast<uint32_t>(eid) / 96 != d)
                        ++remote_freq[eid].first;
                }
            }
        }
        std::sort(remote_freq.begin(), remote_freq.end(), [](auto a, auto b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        uint32_t placed = 0;
        for (auto [cnt, eid] : remote_freq) {
            if (placed >= 16 || cnt == 0) break;
            uint32_t phys_in_dom = (placed % 4) * 28 + 24 + (placed / 4);
            opt.physical_to_logical[d][phys_in_dom] = eid;
            opt.mirror_lut[d][eid] = static_cast<int32_t>(phys_in_dom);
            ++placed;
        }
    }
    return opt;
}

// Execute ONE full concurrent epoch across `4 * num_domains` OS threads (EP4=4, EP8=8, EP16=16)!
void execute_multirank_generic_epoch(const ModelSpec& spec,
                                     std::vector<std::unique_ptr<GenericCardMemory>>& cluster,
                                     const GenericWeightBank& weights,
                                     const GenericLaunchOptions& opt,
                                     uint32_t rows,
                                     const std::vector<uint16_t>& raw_bf16,
                                     const std::vector<uint8_t>& pre_q,
                                     const std::vector<uint8_t>& pre_sf,
                                     const std::vector<int32_t>& all_ids,
                                     const std::vector<float>& all_gates,
                                     std::vector<uint16_t>& all_out) {
    const uint32_t n_cards = spec.num_cards();
    const uint32_t ndom = spec.num_domains;
    const uint32_t topk = spec.topk;
    const uint32_t H = spec.hidden;
    const uint32_t panel_cols = spec.panel_cols();
    const uint32_t act_bytes = spec.act_row_bytes();
    const uint32_t sf_bytes = spec.sf_row_bytes();
    const uint32_t max_rows = spec.max_rows;
    const uint32_t max_tok = ndom * max_rows;

    all_out.assign(static_cast<size_t>(n_cards) * rows * H, 0);

    auto spin_wait = [&](const char* tag, uint32_t rank_id, uint32_t peer_id,
                         const std::atomic<uint64_t>& cell, uint64_t target,
                         auto&& on_spin) {
        uint64_t spins = 0;
        auto t0 = std::chrono::steady_clock::now();
        while (cell.load(std::memory_order_acquire) < target) {
            on_spin();
            std::this_thread::yield();
            if ((++spins & 0x3ffffULL) == 0ULL) {
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (ms > 60000) {
                    std::cerr << "SPIN TIMEOUT in [" << tag << "] rank=" << rank_id
                              << " peer=" << peer_id << " got=" << cell.load()
                              << " target=" << target << std::endl;
                    std::abort();
                }
            }
        }
    };

    auto ub4_barrier = [&](uint32_t my_dom, uint32_t my_lane, uint32_t bar_idx, uint64_t epoch) {
        cluster[my_dom * 4 + my_lane]->ub_barrier_epoch[bar_idx].value.store(epoch, std::memory_order_release);
        for (uint32_t l = 0; l < 4; ++l) {
            spin_wait("ub4_barrier", my_dom * 4 + my_lane, my_dom * 4 + l,
                      cluster[my_dom * 4 + l]->ub_barrier_epoch[bar_idx].value, epoch, [] {});
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(n_cards);

    for (uint32_t rank = 0; rank < n_cards; ++rank) {
        workers.emplace_back([&, rank]() {
            static thread_local ThreadComputeScratch scratch;
            const uint32_t my_dom = rank / 4;
            const uint32_t my_lane = rank % 4;
            const uint32_t slots_per_card = opt.slots_per_card;
            const uint32_t domain_experts = 4 * slots_per_card;
            auto* me = cluster[rank].get();

            // Topology contract: ONLY map 4 intra-island UB peers + (ndom - 1) Same-Lane IPC peers!
            std::array<GenericCardMemory*, 4> rail_peers{};
            for (uint32_t d = 0; d < ndom; ++d) {
                uint32_t peer_rank = d * 4 + my_lane;
                assert((peer_rank % 4) == my_lane && "Cross-lane PCIe IPC mapping forbidden!");
                rail_peers[d] = cluster[peer_rank].get();
            }
            std::array<GenericCardMemory*, 4> ub_peers{};
            for (uint32_t l = 0; l < 4; ++l) ub_peers[l] = cluster[my_dom * 4 + l].get();

            std::mt19937 rng(0x950000u + rank * 1337u + static_cast<uint32_t>(me->persistent_epoch * 17u));
            auto maybe_jitter = [&]() {
                if (opt.inject_thread_jitter && ((rng() & 3u) == 0u)) {
                    volatile int sink = 0;
                    int bound = static_cast<int>(rng() % 240);
                    for (int s = 0; s < bound; ++s) sink = s;
                    (void)sink;
                    if ((rng() & 7u) == 0u) std::this_thread::yield();
                }
            };

            auto remap_fn = [&](uint32_t logical_id, uint32_t row) -> uint32_t {
                if (opt.table_period == 0 || logical_id >= spec.logical_experts) return logical_id;
                return static_cast<uint32_t>(
                    opt.remap_table[((row + my_lane) % opt.table_period) * spec.logical_experts + logical_id]);
            };

            // 1. Monotonic epoch & cross-PCIe input credit wait
            const uint64_t epoch = ++me->persistent_epoch;
            if (epoch > 1ull && ndom > 1) {
                for (uint32_t d = 0; d < ndom; ++d) {
                    if (d == my_dom) continue;
                    spin_wait("credit_ack", rank, d, me->credit_ack[d].value, epoch - 1ull, [] {});
                }
            }
            maybe_jitter();

            const size_t rank_row_base = static_cast<size_t>(rank) * rows;
            const uint8_t* x_base = nullptr;
            const uint8_t* sf_base = nullptr;

            // 2. Optional Fused In-Kernel BF16 -> MXFP4 / MXFP8 Dynamic Entry Quantizer!
            if (opt.fused_bf16_entry) {
                const uint16_t* bf_base = raw_bf16.data() + rank_row_base * H;
                for (uint32_t r = 0; r < rows; ++r) {
                    if (spec.quant_mode == QuantMode::kW4A4MXFP4) {
                        quant_bf16_to_mxfp4_row_sim(bf_base + static_cast<size_t>(r) * H,
                                                    me->entry_quant_act.data() + static_cast<size_t>(r) * act_bytes,
                                                    me->entry_quant_sf.data() + static_cast<size_t>(r) * sf_bytes,
                                                    H);
                    } else {
                        quant_bf16_to_mxfp8_row_sim(bf_base + static_cast<size_t>(r) * H,
                                                    me->entry_quant_act.data() + static_cast<size_t>(r) * act_bytes,
                                                    me->entry_quant_sf.data() + static_cast<size_t>(r) * sf_bytes,
                                                    H);
                    }
                }
                x_base = me->entry_quant_act.data();
                sf_base = me->entry_quant_sf.data();
            } else {
                x_base = pre_q.data() + rank_row_base * act_bytes;
                sf_base = pre_sf.data() + rank_row_base * sf_bytes;
            }

            const int32_t* ids_base = all_ids.data() + rank_row_base * topk;
            const float* gates_base = all_gates.data() + rank_row_base * topk;

            // 3. t = 0 Shared Expert execution
            if (opt.fuse_shared_expert) {
                for (uint32_t r = 0; r < rows; ++r) {
                    uint16_t* sh_dst = me->combine_input.data() + (static_cast<size_t>(topk) * max_tok + r) * H;
                    compute_expert_row_fast(weights, 0, true,
                                            x_base + static_cast<size_t>(r) * act_bytes,
                                            sf_base + static_cast<size_t>(r) * sf_bytes,
                                            spec.clamp_val, opt.compensated_swiglu, scratch,
                                            sh_dst, 0, H);
                }
            }

            // 4. Metadata-first 128-bit active_row_bitmap + 4-bucket classification
            std::vector<uint32_t> local_hit_domain_mask(rows, 0);
            std::vector<uint32_t> local_mirror_domain_mask(rows, 0);
            std::array<uint64_t, 4> bm_lo{0, 0, 0, 0}, bm_hi{0, 0, 0, 0};
            std::array<std::vector<std::pair<uint32_t, uint32_t>>, 4> bucket_queue{};
            const bool has_mirror = std::any_of(opt.mirror_lut[my_dom].begin(), opt.mirror_lut[my_dom].end(),
                                                [](int32_t v) { return v >= 0; });
            const uint32_t all_dom_mask = (1u << ndom) - 1u;

            for (uint32_t r = 0; r < rows; ++r) {
                std::array<uint32_t, 16> remapped{};
                std::array<uint32_t, 16> w_bits{};
                uint32_t dom_hit = 0;
                uint32_t dom_all_mir = all_dom_mask;

                for (uint32_t k = 0; k < topk; ++k) {
                    int32_t raw_id = ids_base[r * topk + k];
                    w_bits[k] = raw_id >= 0 ? std::bit_cast<uint32_t>(gates_base[r * topk + k]) : 0u;
                    if (raw_id >= 0 && static_cast<uint32_t>(raw_id) < spec.logical_experts) {
                        uint32_t phys = remap_fn(static_cast<uint32_t>(raw_id), r);
                        remapped[k] = phys;
                        uint32_t d = phys / domain_experts;
                        dom_hit |= (1u << d);
                        if (d != my_dom && (!has_mirror || opt.mirror_lut[my_dom][raw_id] < 0))
                            dom_all_mir &= ~(1u << d);
                    } else {
                        remapped[k] = ~uint32_t{0};
                    }
                }

                uint32_t mir_mask = has_mirror ? (dom_hit & dom_all_mir & ~(1u << my_dom)) : 0u;
                uint32_t remote_send_mask = dom_hit & ~(1u << my_dom) & ~mir_mask;
                local_hit_domain_mask[r] = dom_hit;
                local_mirror_domain_mask[r] = mir_mask;

                const uint32_t index = my_dom * max_rows + r;
                for (uint32_t dest = 0; dest < ndom; ++dest) {
                    bool is_local = (dest == my_dom);
                    bool active_here = is_local
                        ? (((dom_hit & (1u << my_dom)) != 0) || (mir_mask != 0))
                        : ((remote_send_mask & (1u << dest)) != 0);
                    if (!active_here) continue;

                    if (r < 64) bm_lo[dest] |= (1ull << r);
                    else bm_hi[dest] |= (1ull << (r - 64));

                    auto* peer = rail_peers[dest];
                    for (uint32_t k = 0; k < topk; ++k) {
                        int32_t raw_id = ids_base[r * topk + k];
                        uint32_t eid = remapped[k];
                        bool take = false;
                        uint32_t local_eid = 0;
                        if (raw_id >= 0 && static_cast<uint32_t>(raw_id) < spec.logical_experts &&
                            eid < ndom * domain_experts) {
                            uint32_t d = eid / domain_experts;
                            if (is_local && d == my_dom) {
                                take = true; local_eid = eid % domain_experts;
                            } else if (is_local && ((mir_mask & (1u << d)) != 0)) {
                                take = true; local_eid = static_cast<uint32_t>(opt.mirror_lut[my_dom][raw_id]);
                            } else if (!is_local && d == dest) {
                                take = true; local_eid = eid % domain_experts;
                            }
                        }
                        peer->input_topk_idx[index * topk + k] = take ? static_cast<int64_t>(local_eid) : int64_t{-1};
                        peer->input_topk_w[index * topk + k] = take ? w_bits[k] : 0u;
                    }

                    if (is_local) {
                        std::memcpy(me->input_acts.data() + static_cast<size_t>(index) * act_bytes,
                                    x_base + static_cast<size_t>(r) * act_bytes, act_bytes);
                        std::memcpy(me->input_sf.data() + static_cast<size_t>(index) * sf_bytes,
                                    sf_base + static_cast<size_t>(r) * sf_bytes, sf_bytes);
                    } else {
                        uint32_t min_slot = slots_per_card;
                        for (uint32_t k = 0; k < topk; ++k) {
                            uint32_t eid = remapped[k];
                            if (eid < ndom * domain_experts && eid / domain_experts == dest) {
                                uint32_t slot = (eid % domain_experts) % slots_per_card;
                                if (slot < min_slot) min_slot = slot;
                            }
                        }
                        uint32_t b = min_slot < slots_per_card ? std::min(3u, (min_slot * 4u) / slots_per_card) : 3u;
                        bucket_queue[b].push_back({dest, r});
                    }
                }
            }

            for (uint32_t dest = 0; dest < ndom; ++dest) {
                auto* peer = rail_peers[dest];
                peer->meta_inbox[my_dom].bitmap_lo = bm_lo[dest];
                peer->meta_inbox[my_dom].bitmap_hi = bm_hi[dest];
                peer->meta_inbox[my_dom].num_rows = rows;
                peer->meta_inbox[my_dom].epoch.store(epoch, std::memory_order_release);
            }
            for (uint32_t b = 0; b < 4; ++b)
                me->bucket_ready[b][my_dom].value.store(epoch, std::memory_order_release);

            auto send_bucket = [&](uint32_t b) {
                if (ndom == 1) return;
                maybe_jitter();
                for (auto [dest, r] : bucket_queue[b]) {
                    auto* peer = rail_peers[dest];
                    size_t index = static_cast<size_t>(my_dom) * max_rows + r;
                    std::memcpy(peer->input_acts.data() + index * act_bytes,
                                x_base + static_cast<size_t>(r) * act_bytes, act_bytes);
                    std::memcpy(peer->input_sf.data() + index * sf_bytes,
                                sf_base + static_cast<size_t>(r) * sf_bytes, sf_bytes);
                }
                for (uint32_t dest = 0; dest < ndom; ++dest) {
                    if (dest == my_dom) continue;
                    rail_peers[dest]->bucket_ready[b][my_dom].value.store(epoch, std::memory_order_release);
                }
            };

            send_bucket(0);

            for (uint32_t sd = 0; sd < ndom; ++sd)
                spin_wait("meta_inbox", rank, sd, me->meta_inbox[sd].epoch, epoch, [] {});
            for (auto& vec : me->recv_token_meta) vec.clear();
            ub4_barrier(my_dom, my_lane, 0, epoch);

            std::vector<std::vector<uint64_t>> staged_by_expert(domain_experts);
            for (uint32_t sd = 0; sd < ndom; ++sd) {
                uint64_t blo = me->meta_inbox[sd].bitmap_lo;
                uint64_t bhi = me->meta_inbox[sd].bitmap_hi;
                uint32_t sd_rows = me->meta_inbox[sd].num_rows;
                for (uint32_t r = 0; r < sd_rows; ++r) {
                    bool active = (r < 64) ? (((blo >> r) & 1ull) != 0) : (((bhi >> (r - 64)) & 1ull) != 0);
                    if (!active) continue;
                    uint32_t tok_idx = sd * max_rows + r;
                    for (uint32_t k = 0; k < topk; ++k) {
                        uint32_t ttk = tok_idx * topk + k;
                        int64_t le = me->input_topk_idx[ttk];
                        if (le >= 0 && le < static_cast<int64_t>(domain_experts)) {
                            uint32_t wbits = me->input_topk_w[ttk];
                            staged_by_expert[static_cast<size_t>(le)].push_back(
                                (static_cast<uint64_t>(wbits) << 32) | ttk);
                        }
                    }
                }
            }
            for (uint32_t e = 0; e < domain_experts; ++e) {
                ub_peers[e / slots_per_card]->recv_token_meta[(e % slots_per_card) * 4 + my_lane] =
                    std::move(staged_by_expert[e]);
            }
            me->island_meta_published.value.store(epoch, std::memory_order_release);
            for (uint32_t l = 0; l < 4; ++l)
                spin_wait("island_meta", rank, l, ub_peers[l]->island_meta_published.value, epoch, [] {});

            struct RoutedWorkRef {
                uint32_t logical_expert;
                uint32_t proxy_lane;
                uint32_t src_token_idx;
                uint32_t src_topk_idx;
                const uint8_t* x_ptr;
                const uint8_t* sf_ptr;
            };
            std::vector<RoutedWorkRef> my_routed_work;
            uint32_t tx_next_bucket = 1;

            for (uint32_t local_slot = 0; local_slot < slots_per_card; ++local_slot) {
                uint32_t req_bucket = std::min(3u, (local_slot * 4u) / slots_per_card);
                while (tx_next_bucket <= req_bucket && tx_next_bucket < 4) send_bucket(tx_next_bucket++);
                uint32_t phys_in_dom = my_lane * slots_per_card + local_slot;
                uint32_t logical_eid = opt.physical_to_logical[my_dom][phys_in_dom];

                for (uint32_t proxy_lane = 0; proxy_lane < 4; ++proxy_lane) {
                    const auto& list = me->recv_token_meta[local_slot * 4 + proxy_lane];
                    for (uint64_t meta : list) {
                        uint32_t ttk = static_cast<uint32_t>(meta);
                        uint32_t src_tok = ttk / topk;
                        uint32_t src_k = ttk % topk;
                        uint32_t src_dom = src_tok / max_rows;
                        if (ndom > 1) {
                            spin_wait("bucket_ready", rank, proxy_lane * 100 + req_bucket * 10 + src_dom,
                                      ub_peers[proxy_lane]->bucket_ready[req_bucket][src_dom].value, epoch,
                                      [&] { if (tx_next_bucket < 4) send_bucket(tx_next_bucket++); });
                        }
                        my_routed_work.push_back(RoutedWorkRef{
                            logical_eid, proxy_lane, src_tok, src_k,
                            ub_peers[proxy_lane]->input_acts.data() + static_cast<size_t>(src_tok) * act_bytes,
                            ub_peers[proxy_lane]->input_sf.data() + static_cast<size_t>(src_tok) * sf_bytes
                        });
                    }
                }
            }
            while (tx_next_bucket < 4) send_bucket(tx_next_bucket++);

            // 5. Panel 0 (cols 0 .. panel_cols-1) compute + UB_MEM push
            std::vector<uint16_t> row_out(H);
            for (const auto& item : my_routed_work) {
                compute_expert_row_fast(weights, item.logical_expert, false,
                                        item.x_ptr, item.sf_ptr,
                                        spec.clamp_val, opt.compensated_swiglu, scratch,
                                        row_out.data(), 0, panel_cols);
                size_t comb_m = static_cast<size_t>(item.src_topk_idx) * max_tok + item.src_token_idx;
                std::memcpy(ub_peers[item.proxy_lane]->combine_input.data() + comb_m * H,
                            row_out.data(), panel_cols * sizeof(uint16_t));
            }
            maybe_jitter();
            for (uint32_t l = 0; l < 4; ++l)
                ub_peers[l]->ub_panel_done[0][my_lane].value.store(epoch, std::memory_order_release);

            auto pack_and_send_panel = [&](uint32_t panel) {
                const uint32_t col_off = panel * panel_cols;
                std::vector<uint16_t> reduced(panel_cols);
                std::vector<int8_t> q(panel_cols);
                std::vector<float> sc(panel_cols / 64);

                for (uint32_t sd = 0; sd < ndom; ++sd) {
                    uint32_t sd_rows = me->meta_inbox[sd].num_rows;
                    uint64_t blo = me->meta_inbox[sd].bitmap_lo;
                    uint64_t bhi = me->meta_inbox[sd].bitmap_hi;
                    auto* peer = rail_peers[sd];

                    for (uint32_t r = 0; r < sd_rows; ++r) {
                        bool active = (r < 64) ? (((blo >> r) & 1ull) != 0) : (((bhi >> (r - 64)) & 1ull) != 0);
                        if (!active) continue;
                        uint32_t input_idx = sd * max_rows + r;

                        if (sd == my_dom && has_mirror) {
                            uint32_t local_groups = (local_hit_domain_mask[r] & (1u << my_dom)) | local_mirror_domain_mask[r];
                            for (uint32_t gdom = 0; gdom < ndom; ++gdom) {
                                if (!(local_groups & (1u << gdom))) continue;
                                for (uint32_t c = 0; c < panel_cols; ++c) {
                                    float sum = 0.0f;
                                    for (uint32_t k = 0; k < topk; ++k) {
                                        int32_t raw_id = ids_base[r * topk + k];
                                        if (raw_id >= 0 && static_cast<uint32_t>(raw_id) < spec.logical_experts) {
                                            uint32_t phys = remap_fn(static_cast<uint32_t>(raw_id), r);
                                            if (phys / domain_experts == gdom) {
                                                size_t pos = (static_cast<size_t>(k) * max_tok + input_idx) * H + col_off + c;
                                                sum += bf16_to_float(me->combine_input[pos]) * gates_base[r * topk + k];
                                            }
                                        }
                                    }
                                    reduced[c] = float_to_bf16_rne(sum);
                                }
                                uint8_t* pkt = me->return_slot(epoch, gdom, r, panel);
                                if (spec.return_mode == ReturnMode::kBf16Exact) {
                                    std::memcpy(pkt, reduced.data(), panel_cols * sizeof(uint16_t));
                                } else {
                                    rail_pack64_fast_sim(reduced.data(), q.data(), sc.data(), panel_cols);
                                    std::memcpy(pkt, q.data(), panel_cols);
                                    std::memcpy(pkt + panel_cols, sc.data(), (panel_cols / 64) * sizeof(float));
                                }
                            }
                            continue;
                        }

                        uint32_t mask = 0;
                        for (uint32_t k = 0; k < topk; ++k) {
                            int64_t le = me->input_topk_idx[input_idx * topk + k];
                            if (le >= 0 && le < static_cast<int64_t>(domain_experts)) mask |= (1u << k);
                        }
                        if (mask) {
                            for (uint32_t c = 0; c < panel_cols; ++c) {
                                float sum = 0.0f;
                                for (uint32_t k = 0; k < topk; ++k) {
                                    if (mask & (1u << k)) {
                                        float gw = std::bit_cast<float>(me->input_topk_w[input_idx * topk + k]);
                                        size_t pos = (static_cast<size_t>(k) * max_tok + input_idx) * H + col_off + c;
                                        sum += bf16_to_float(me->combine_input[pos]) * gw;
                                    }
                                }
                                reduced[c] = float_to_bf16_rne(sum);
                            }
                            uint8_t* pkt = peer->return_slot(epoch, my_dom, r, panel);
                            if (spec.return_mode == ReturnMode::kBf16Exact) {
                                std::memcpy(pkt, reduced.data(), panel_cols * sizeof(uint16_t));
                            } else {
                                rail_pack64_fast_sim(reduced.data(), q.data(), sc.data(), panel_cols);
                                std::memcpy(pkt, q.data(), panel_cols);
                                std::memcpy(pkt + panel_cols, sc.data(), (panel_cols / 64) * sizeof(float));
                            }
                        }
                    }
                }
            };

            // 6. Early Panel-0 cross-PCIe send on AIV0 BEFORE Panel-1 FC2 completes!
            for (uint32_t l = 0; l < 4; ++l)
                spin_wait("ub_panel_done0", rank, l, me->ub_panel_done[0][l].value, epoch, [] {});
            pack_and_send_panel(0);
            for (uint32_t sd = 0; sd < ndom; ++sd)
                rail_peers[sd]->return_panel_ready[0][my_dom].value.store(epoch, std::memory_order_release);
            maybe_jitter();

            // 7. Panel 1 (cols panel_cols .. H-1) compute + UB_MEM push
            for (const auto& item : my_routed_work) {
                compute_expert_row_fast(weights, item.logical_expert, false,
                                        item.x_ptr, item.sf_ptr,
                                        spec.clamp_val, opt.compensated_swiglu, scratch,
                                        row_out.data(), panel_cols, H);
                size_t comb_m = static_cast<size_t>(item.src_topk_idx) * max_tok + item.src_token_idx;
                std::memcpy(ub_peers[item.proxy_lane]->combine_input.data() + comb_m * H + panel_cols,
                            row_out.data() + panel_cols, panel_cols * sizeof(uint16_t));
            }
            ub4_barrier(my_dom, my_lane, 1, epoch);
            pack_and_send_panel(1);
            for (uint32_t sd = 0; sd < ndom; ++sd)
                rail_peers[sd]->return_panel_ready[1][my_dom].value.store(epoch, std::memory_order_release);

            // 8. 2-Panel source-card merge (INT8 group64 or lossless BF16)
            std::vector<int8_t> m_q(static_cast<size_t>(ndom) * panel_cols, 0);
            std::vector<float> m_sc(static_cast<size_t>(ndom) * (panel_cols / 64), 0.0f);
            std::vector<uint16_t> m_bf16(static_cast<size_t>(ndom) * panel_cols, 0);

            for (uint32_t panel = 0; panel < 2; ++panel) {
                uint32_t col_off = panel * panel_cols;
                for (uint32_t d = 0; d < ndom; ++d)
                    spin_wait("return_panel_ready", rank, panel * 10 + d,
                              me->return_panel_ready[panel][d].value, epoch, [] {});
                maybe_jitter();

                for (uint32_t r = 0; r < rows; ++r) {
                    uint32_t active_doms = local_hit_domain_mask[r];
                    const uint16_t* sh_ptr = opt.fuse_shared_expert
                        ? (me->combine_input.data() + (static_cast<size_t>(topk) * max_tok + r) * H + col_off)
                        : nullptr;
                    uint16_t* dst_ptr = all_out.data() + (rank_row_base + r) * H + col_off;

                    if (spec.return_mode == ReturnMode::kBf16Exact) {
                        for (uint32_t d = 0; d < ndom; ++d) {
                            if (!(active_doms & (1u << d))) continue;
                            const uint8_t* pkt = me->return_slot(epoch, d, r, panel);
                            std::memcpy(m_bf16.data() + static_cast<size_t>(d) * panel_cols,
                                        pkt, panel_cols * sizeof(uint16_t));
                        }
                        rail_merge_bf16_fast_sim(m_bf16.data(), sh_ptr, dst_ptr,
                                                 panel_cols, ndom, active_doms, opt.fuse_shared_expert);
                    } else {
                        for (uint32_t d = 0; d < ndom; ++d) {
                            if (!(active_doms & (1u << d))) continue;
                            const uint8_t* pkt = me->return_slot(epoch, d, r, panel);
                            std::memcpy(m_q.data() + static_cast<size_t>(d) * panel_cols, pkt, panel_cols);
                            std::memcpy(m_sc.data() + static_cast<size_t>(d) * (panel_cols / 64),
                                        pkt + panel_cols, (panel_cols / 64) * sizeof(float));
                        }
                        rail_merge64_fast_sim(m_q.data(), m_sc.data(), sh_ptr, dst_ptr,
                                              panel_cols, ndom, active_doms, opt.fuse_shared_expert);
                    }
                }
            }

            // 9. Release input buffer credits after all local UB pulls complete
            if (ndom > 1) {
                for (uint32_t sd = 0; sd < ndom; ++sd) {
                    if (sd == my_dom) continue;
                    rail_peers[sd]->credit_ack[my_dom].value.store(epoch, std::memory_order_release);
                }
            }
        });
    }

    for (auto& th : workers) th.join();
}

// ======================== Input & Routing Generators ========================

struct RealFrame {
    uint32_t frame_id;
    uint32_t layer_id;
    std::vector<int32_t> ids;
    std::vector<uint8_t> act;
    std::vector<float> gates;
};

std::vector<RealFrame> synthesize_skewed_frames() {
    // Self-contained deterministic 9-frame Zipf + hotspot + idle-DP routing suite (zero external blob required in CI!)
    std::vector<RealFrame> out(9);
    const std::array<uint32_t, 9> fids{1, 5, 9, 13, 16, 19, 22, 25, 29};
    const std::array<uint32_t, 9> lids{3, 7, 12, 18, 24, 32, 35, 38, 40};
    const std::array<double, 9> alphas{0.75, 0.90, 1.05, 1.15, 0.85, 1.25, 1.00, 1.20, 0.95};
    for (uint32_t fi = 0; fi < 9; ++fi) {
        out[fi].frame_id = fids[fi];
        out[fi].layer_id = lids[fi];
        out[fi].ids.resize(16 * 96 * 6, -1);
        out[fi].act.resize(16 * 96, 1);
        out[fi].gates.resize(16 * 96 * 6, 0.0f);

        std::mt19937_64 rng(0x20261227ULL + fi * 1337ULL);
        std::vector<double> w(384);
        for (uint32_t e = 0; e < 384; ++e) {
            uint32_t perm_e = (e * 73u + fi * 41u) % 384u;
            w[perm_e] = 1.0 / std::pow(static_cast<double>(e + 1u), alphas[fi]);
        }
        std::discrete_distribution<int32_t> dist_e(w.begin(), w.end());
        std::uniform_real_distribution<float> dist_g(0.15f, 1.35f);

        for (uint32_t r = 0; r < 16; ++r) {
            for (uint32_t row = 0; row < 96; ++row) {
                size_t idx = static_cast<size_t>(r) * 96 + row;
                // Exercise sparse / idle DP rows on selected frames
                if ((fi == 2 && r >= 12 && row >= 8) || (fi == 6 && ((row % 19u) == 0u))) {
                    out[fi].act[idx] = 0;
                    continue;
                }
                std::array<int32_t, 6> chosen{};
                float gsum = 0.0f;
                for (uint32_t k = 0; k < 6; ++k) {
                    int32_t cand = dist_e(rng);
                    while (std::find(chosen.begin(), chosen.begin() + k, cand) != chosen.begin() + k) {
                        cand = (cand + 17) % 384;
                    }
                    chosen[k] = cand;
                    float gv = dist_g(rng);
                    out[fi].ids[idx * 6 + k] = cand;
                    out[fi].gates[idx * 6 + k] = gv;
                    gsum += gv;
                }
                float inv = 1.5f / std::max(gsum, 1e-6f);
                for (uint32_t k = 0; k < 6; ++k) out[fi].gates[idx * 6 + k] *= inv;
            }
        }
    }
    return out;
}

std::vector<RealFrame> load_real_frames(const std::string& path) {
    if (path.empty()) return synthesize_skewed_frames();
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.good()) return synthesize_skewed_frames();
    char magic[8];
    ifs.read(magic, 8);
    assert(std::memcmp(magic, "MMOEFRM1", 8) == 0);
    uint32_t n_rec = 0, n_ranks = 0, n_rows = 0, topk = 0;
    ifs.read(reinterpret_cast<char*>(&n_rec), 4);
    ifs.read(reinterpret_cast<char*>(&n_ranks), 4);
    ifs.read(reinterpret_cast<char*>(&n_rows), 4);
    ifs.read(reinterpret_cast<char*>(&topk), 4);
    assert(n_ranks == 16 && n_rows == 96 && topk == 6);

    std::vector<RealFrame> out(n_rec);
    for (uint32_t i = 0; i < n_rec; ++i) {
        ifs.read(reinterpret_cast<char*>(&out[i].frame_id), 4);
        ifs.read(reinterpret_cast<char*>(&out[i].layer_id), 4);
        out[i].ids.resize(16 * 96 * 6);
        out[i].act.resize(16 * 96);
        out[i].gates.resize(16 * 96 * 6);
        ifs.read(reinterpret_cast<char*>(out[i].ids.data()), 16 * 96 * 6 * 4);
        ifs.read(reinterpret_cast<char*>(out[i].act.data()), 16 * 96);
        ifs.read(reinterpret_cast<char*>(out[i].gates.data()), 16 * 96 * 6 * 4);
    }
    return out;
}

void generate_inputs_generic(const ModelSpec& spec,
                             uint32_t rows,
                             uint64_t seed,
                             float scale_mult,
                             std::vector<uint16_t>& raw_bf16,
                             std::vector<uint8_t>& pre_q,
                             std::vector<uint8_t>& pre_sf) {
    const size_t total_rows = static_cast<size_t>(spec.num_cards()) * rows;
    const uint32_t H = spec.hidden;
    const uint32_t act_bytes = spec.act_row_bytes();
    const uint32_t sf_bytes = spec.sf_row_bytes();

    raw_bf16.resize(total_rows * H);
    pre_q.resize(total_rows * act_bytes);
    pre_sf.resize(total_rows * sf_bytes);

    for (size_t r = 0; r < total_rows; ++r) {
        uint64_t st = seed ^ (r * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL);
        auto next_u64 = [&]() {
            st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
            return st * 0x2545F4914F6CDD1DULL;
        };
        uint16_t* bf_row = raw_bf16.data() + r * H;
        for (uint32_t c = 0; c < H; c += 4) {
            uint64_t w = next_u64();
            for (uint32_t j = 0; j < 4; ++j) {
                int16_t s16 = static_cast<int16_t>((w >> (j * 16)) & 0xffffu);
                float f = (static_cast<float>(s16) / 16384.0f) * scale_mult;
                bf_row[c + j] = float_to_bf16_rne(f);
            }
        }
        if (spec.quant_mode == QuantMode::kW4A4MXFP4) {
            quant_bf16_to_mxfp4_row_sim(bf_row, pre_q.data() + r * act_bytes, pre_sf.data() + r * sf_bytes, H);
        } else {
            quant_bf16_to_mxfp8_row_sim(bf_row, pre_q.data() + r * act_bytes, pre_sf.data() + r * sf_bytes, H);
        }
    }
}

// Generate realistic skewed W4A4-256e-Top8 Top-8 routing (routed_scaling_factor = 2.5, 256 experts)
void generate_w4a4_256e_routes(const ModelSpec& spec,
                           uint32_t rows,
                           uint64_t seed,
                           double zipf_skew,
                           std::vector<int32_t>& all_ids,
                           std::vector<float>& all_gates) {
    const uint32_t n_cards = spec.num_cards();
    const uint32_t topk = spec.topk;
    const uint32_t E = spec.logical_experts;
    all_ids.assign(static_cast<size_t>(n_cards) * rows * topk, -1);
    all_gates.assign(static_cast<size_t>(n_cards) * rows * topk, 0.0f);

    std::vector<double> weights(E);
    std::mt19937_64 perm_rng(seed ^ 0x5454ULL);
    std::vector<uint32_t> perm(E);
    std::iota(perm.begin(), perm.end(), 0u);
    std::shuffle(perm.begin(), perm.end(), perm_rng);
    for (uint32_t i = 0; i < E; ++i) weights[perm[i]] = 1.0 / std::pow(static_cast<double>(i + 2), zipf_skew);

    for (uint32_t rank = 0; rank < n_cards; ++rank) {
        std::mt19937_64 rng(seed + rank * 7919ULL);
        std::discrete_distribution<int32_t> dist(weights.begin(), weights.end());
        std::uniform_real_distribution<float> u01(0.15f, 1.0f);
        for (uint32_t r = 0; r < rows; ++r) {
            size_t base = (static_cast<size_t>(rank) * rows + r) * topk;
            // Occasionally test padded/inactive decode rows (e.g. rank has fewer active MTP tokens)
            if (rows >= 8 && ((r + rank) % 19u == 18u)) continue;
            std::array<int32_t, 16> picked{};
            uint32_t got = 0;
            while (got < topk) {
                int32_t cand = dist(rng);
                bool dup = false;
                for (uint32_t j = 0; j < got; ++j) if (picked[j] == cand) { dup = true; break; }
                if (!dup) picked[got++] = cand;
            }
            float sum = 0.0f;
            for (uint32_t k = 0; k < topk; ++k) {
                all_ids[base + k] = picked[k];
                float g = u01(rng);
                all_gates[base + k] = g;
                sum += g;
            }
            // W4A4-256e-Top8 routed_scaling_factor = 2.5
            for (uint32_t k = 0; k < topk; ++k) all_gates[base + k] = (all_gates[base + k] / sum) * 2.5f;
        }
    }
}

struct CaseResult {
    std::string name;
    std::string model;
    uint32_t ep_size = 16;
    uint32_t rows = 0;
    uint64_t bf16_elements_checked = 0;
    uint64_t bf16_bit_mismatches = 0;
    double elapsed_ms = 0.0;
};

CaseResult verify_generic_case(const std::string& name,
                               const ModelSpec& spec,
                               std::vector<std::unique_ptr<GenericCardMemory>>& cluster,
                               const GenericWeightBank& w,
                               const GenericLaunchOptions& opt,
                               uint32_t rows,
                               const std::vector<uint16_t>& raw_bf16,
                               const std::vector<uint8_t>& pre_q,
                               const std::vector<uint8_t>& pre_sf,
                               const std::vector<int32_t>& all_ids,
                               const std::vector<float>& all_gates,
                               std::vector<uint16_t>* captured_sim_out = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint16_t> ref_out, sim_out;
    compute_golden_multikernel_reference(spec, w, rows, opt.fused_bf16_entry, raw_bf16, pre_q, pre_sf,
                                         all_ids, all_gates, opt.compensated_swiglu, opt.fuse_shared_expert, ref_out);
    execute_multirank_generic_epoch(spec, cluster, w, opt, rows, raw_bf16, pre_q, pre_sf,
                                    all_ids, all_gates, sim_out);

    CaseResult res;
    res.name = name;
    res.model = spec.model_name;
    res.ep_size = spec.num_cards();
    res.rows = rows;
    res.bf16_elements_checked = ref_out.size();
    for (size_t i = 0; i < ref_out.size(); ++i) {
        if (ref_out[i] != sim_out[i]) ++res.bf16_bit_mismatches;
    }
    if (captured_sim_out) *captured_sim_out = std::move(sim_out);
    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// ======================== Full MoE Sublayer Single-Kernel Fusion Emulation ========================

struct SublayerParams {
    std::vector<uint16_t> rms_gamma_bf16;   // [H]
    std::vector<uint16_t> gate_weight_bf16; // [E, H]
    std::vector<float> gate_bias_f32;       // [E]
    float rms_eps = 1e-5f;
    float routed_scaling_factor = 1.0f;
    uint32_t scoring_mode = 1u;             // 0=softmax, 1=sigmoid, 2=sqrtsoftplus
    bool gate_renorm = true;
    bool has_residual_in = true;
    bool fuse_exit_residual = true;
    bool shared_is_fp8 = false;

    static SublayerParams create(const ModelSpec& spec, uint32_t k_eff, uint64_t seed,
                                 uint32_t scoring, float eps, float scale, bool mixed_fp8_shared) {
        SublayerParams p;
        p.rms_eps = eps;
        p.routed_scaling_factor = scale;
        p.scoring_mode = scoring;
        p.gate_renorm = true;
        p.has_residual_in = true;
        p.fuse_exit_residual = true;
        p.shared_is_fp8 = mixed_fp8_shared;

        const uint32_t H = spec.hidden;
        const uint32_t E = spec.logical_experts;
        p.rms_gamma_bf16.resize(H);
        p.gate_weight_bf16.assign(static_cast<size_t>(E) * H, 0);
        p.gate_bias_f32.resize(E);

        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<float> ug(0.75f, 1.35f);
        std::normal_distribution<float> uw(0.0f, 0.08f);
        std::uniform_real_distribution<float> ub(-0.12f, 0.12f);
        for (uint32_t c = 0; c < H; ++c) p.rms_gamma_bf16[c] = float_to_bf16_rne(ug(rng));
        for (uint32_t e = 0; e < E; ++e) {
            p.gate_bias_f32[e] = ub(rng);
            for (uint32_t c = 0; c < k_eff; ++c)
                p.gate_weight_bf16[static_cast<size_t>(e) * H + c] = float_to_bf16_rne(uw(rng));
        }
        return p;
    }
};

// Verify 16-rank concurrent single-kernel Sublayer Fusion (Inline 56-AIV push + 32-expert blockmax MegaGate +
// Mixed W8A8/W4A4 SharedExpert + Decoupled Concurrent P0||P1 Return + Exit ResidualAdd) against an independent
// multi-stage Sublayer Golden Oracle (with exhaustive dense Top-K)!
CaseResult verify_sublayer_case(const std::string& name,
                                const ModelSpec& spec,
                                std::vector<std::unique_ptr<GenericCardMemory>>& cluster,
                                const GenericWeightBank& weights,
                                const SublayerParams& sub,
                                uint32_t rows,
                                const std::vector<uint16_t>& x_in_bf16,
                                const std::vector<uint16_t>& res_in_bf16,
                                bool inject_jitter) {
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t n_cards = spec.num_cards();
    const uint32_t ndom = spec.num_domains;
    const uint32_t dom_exp = spec.logical_experts / ndom;
    const uint32_t topk = spec.topk;
    const uint32_t H = spec.hidden;
    const uint32_t E = spec.logical_experts;
    const uint32_t panel_cols = spec.panel_cols();
    const uint32_t act_bytes = spec.act_row_bytes();
    const uint32_t sf_bytes = spec.sf_row_bytes();
    const uint32_t max_rows = spec.max_rows;
    const uint32_t max_tok = ndom * max_rows;
    const size_t total_rows = static_cast<size_t>(n_cards) * rows;

    // 1. Independent Multi-Stage Sublayer Golden Reference (exhaustive dense Top-K, multi-stage ops)
    std::vector<uint16_t> ref_res_out(total_rows * H, 0);
    std::vector<uint16_t> ref_out(total_rows * H, 0);
    std::vector<int32_t> ref_ids(total_rows * topk, -1);
    std::vector<uint32_t> ref_w_bits(total_rows * topk, 0u);

    {
        std::vector<std::thread> ref_pool;
        ref_pool.reserve(n_cards);
        for (uint32_t rank = 0; rank < n_cards; ++rank) {
            ref_pool.emplace_back([&, rank]() {
                static thread_local ThreadComputeScratch scratch;
                std::vector<uint16_t> norm_bf16(H);
                std::vector<uint8_t> q_routed(act_bytes), sf_routed(sf_bytes);
                std::vector<uint8_t> q_sh8(H), sf_sh8(H / 32);
                std::vector<float> logits(E), scores(E), biased(E);
                std::vector<uint16_t> shared_bf16(H, 0);
                std::vector<uint16_t> slot_bf16(static_cast<size_t>(topk) * H, 0);
                std::vector<uint16_t> dom_bf16(static_cast<size_t>(ndom) * H, 0);
                std::vector<int8_t> dom_q(static_cast<size_t>(ndom) * H, 0);
                std::vector<float> dom_sc(static_cast<size_t>(ndom) * (H / 64), 0.0f);

                for (uint32_t r = 0; r < rows; ++r) {
                    const size_t row_idx = static_cast<size_t>(rank) * rows + r;
                    const uint16_t* xin = x_in_bf16.data() + row_idx * H;
                    const uint16_t* rin = res_in_bf16.data() + row_idx * H;
                    uint16_t* rout = ref_res_out.data() + row_idx * H;

                    // Stage A: AddRMSNorm + Quant
                    fused_rmsnorm_and_mx_row_sim(
                        xin, rin, sub.rms_gamma_bf16.data(), rout, norm_bf16.data(),
                        q_routed.data(), sf_routed.data(), q_sh8.data(), sf_sh8.data(),
                        H, sub.rms_eps, spec.quant_mode, sub.has_residual_in, sub.shared_is_fp8);

                    // Stage B: BF16 -> FP32 Router Gate GEMM + Exhaustive Dense Top-K
                    for (uint32_t e = 0; e < E; ++e) {
                        const uint16_t* gw = sub.gate_weight_bf16.data() + static_cast<size_t>(e) * H;
                        float acc = 0.0f;
                        for (uint32_t c = 0; c < weights.k_eff; ++c)
                            acc += bf16_to_float(norm_bf16[c]) * bf16_to_float(gw[c]);
                        logits[e] = acc;
                    }
                    router_score_row_sim(logits.data(), sub.gate_bias_f32.data(),
                                         scores.data(), biased.data(), E, sub.scoring_mode);

                    std::vector<int32_t> order(E);
                    std::iota(order.begin(), order.end(), 0);
                    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                        return biased[a] > biased[b];
                    });
                    float sum_w = 0.0f;
                    for (uint32_t k = 0; k < topk; ++k) {
                        ref_ids[row_idx * topk + k] = order[k];
                        sum_w += scores[order[k]];
                    }
                    float inv_norm = sub.gate_renorm
                        ? (sub.routed_scaling_factor / std::max(sum_w, 1.17549435e-38f))
                        : sub.routed_scaling_factor;
                    for (uint32_t k = 0; k < topk; ++k) {
                        float fw = scores[order[k]] * inv_norm;
                        ref_w_bits[row_idx * topk + k] = std::bit_cast<uint32_t>(fw);
                    }

                    // Stage C: Shared Expert (using W8A8 MXFP8 when `shared_is_fp8` on W4A4, else homogeneous!)
                    const bool use_sh8 = (spec.quant_mode == QuantMode::kW4A4MXFP4 && sub.shared_is_fp8);
                    compute_expert_row_fast(
                        weights, 0, true,
                        use_sh8 ? q_sh8.data() : q_routed.data(),
                        use_sh8 ? sf_sh8.data() : sf_routed.data(),
                        spec.clamp_val, true, scratch, shared_bf16.data(), 0, H);

                    // Stage D: Routed Experts + Domain Reduce + Wire Merge + Exit ResidualAdd
                    uint32_t active_dom_mask = 0;
                    for (uint32_t k = 0; k < topk; ++k) {
                        uint32_t eid = static_cast<uint32_t>(ref_ids[row_idx * topk + k]);
                        compute_expert_row_fast(weights, eid, false, q_routed.data(), sf_routed.data(),
                                                spec.clamp_val, true, scratch,
                                                slot_bf16.data() + static_cast<size_t>(k) * H, 0, H);
                        active_dom_mask |= (1u << (eid / dom_exp));
                    }
                    for (uint32_t d = 0; d < ndom; ++d) {
                        if (!(active_dom_mask & (1u << d))) continue;
                        uint16_t* red_dst = dom_bf16.data() + static_cast<size_t>(d) * H;
                        for (uint32_t c = 0; c < H; ++c) {
                            float sum = 0.0f;
                            for (uint32_t k = 0; k < topk; ++k) {
                                uint32_t eid = static_cast<uint32_t>(ref_ids[row_idx * topk + k]);
                                if (eid / dom_exp == d) {
                                    float gw = std::bit_cast<float>(ref_w_bits[row_idx * topk + k]);
                                    sum += bf16_to_float(slot_bf16[static_cast<size_t>(k) * H + c]) * gw;
                                }
                            }
                            red_dst[c] = float_to_bf16_rne(sum);
                        }
                        if (spec.return_mode == ReturnMode::kInt8Group64) {
                            rail_pack64_orig_ref(red_dst, dom_q.data() + static_cast<size_t>(d) * H,
                                                 dom_sc.data() + static_cast<size_t>(d) * (H / 64), H);
                        }
                    }

                    const uint16_t* exit_res = sub.fuse_exit_residual
                        ? (sub.has_residual_in ? rout : xin)
                        : nullptr;
                    uint16_t* out_dst = ref_out.data() + row_idx * H;
                    if (spec.return_mode == ReturnMode::kBf16Exact) {
                        rail_merge_bf16_fast_sim(dom_bf16.data(), shared_bf16.data(), out_dst,
                                                 H, ndom, active_dom_mask, true, exit_res);
                    } else {
                        rail_merge64_fast_sim(dom_q.data(), dom_sc.data(), shared_bf16.data(), out_dst,
                                              H, ndom, active_dom_mask, true, exit_res);
                    }
                }
            });
        }
        for (auto& th : ref_pool) th.join();
    }

    // 2. Concurrent 16-Rank Single-Kernel Round-4 + Sublayer-Fusion Emulation
    //    (Entry AddRMSNorm+DualMX -> AIC MegaGate -> 32-Expert BlockMax Top-K -> Inline Push ->
    //     t=0 Mixed SharedExpert -> Routed Compute -> Concurrent Decoupled AIV0 P0 || AIV1 P1 Return+Merge+ExitRes!)
    std::vector<uint16_t> sim_res_out(total_rows * H, 0);
    std::vector<uint16_t> sim_out(total_rows * H, 0);
    std::vector<int32_t> sim_ids(total_rows * topk, -1);
    std::vector<uint32_t> sim_w_bits(total_rows * topk, 0u);

    auto spin_wait = [&](const char* tag, uint32_t rank_id, uint32_t peer_id,
                         const std::atomic<uint64_t>& cell, uint64_t target) {
        uint64_t spins = 0;
        auto ts = std::chrono::steady_clock::now();
        while (cell.load(std::memory_order_acquire) < target) {
            std::this_thread::yield();
            if ((++spins & 0x3ffffULL) == 0ULL) {
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - ts).count();
                if (ms > 60000) {
                    std::cerr << "SUBLAYER SPIN TIMEOUT in [" << tag << "] rank=" << rank_id
                              << " peer=" << peer_id << " got=" << cell.load()
                              << " target=" << target << std::endl;
                    std::abort();
                }
            }
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(n_cards);
    for (uint32_t rank = 0; rank < n_cards; ++rank) {
        workers.emplace_back([&, rank]() {
            static thread_local ThreadComputeScratch scratch;
            const uint32_t my_dom = rank / 4;
            const uint32_t my_lane = rank % 4;
            const uint32_t slots_per_card = dom_exp / 4;
            auto* me = cluster[rank].get();

            std::array<GenericCardMemory*, 4> rail_peers{};
            for (uint32_t d = 0; d < ndom; ++d) rail_peers[d] = cluster[d * 4 + my_lane].get();
            std::array<GenericCardMemory*, 4> ub_peers{};
            for (uint32_t l = 0; l < 4; ++l) ub_peers[l] = cluster[my_dom * 4 + l].get();

            std::mt19937 rng(0x777000u + rank * 977u + static_cast<uint32_t>(me->persistent_epoch * 31u));
            auto maybe_jitter = [&]() {
                if (inject_jitter && ((rng() & 3u) == 0u)) {
                    volatile int sink = 0;
                    for (int s = 0, lim = static_cast<int>(rng() % 180); s < lim; ++s) sink = s;
                    (void)sink;
                    if ((rng() & 7u) == 0u) std::this_thread::yield();
                }
            };

            const uint64_t epoch = ++me->persistent_epoch;
            if (epoch > 1ull) {
                if (ndom > 1) {
                    for (uint32_t d = 0; d < ndom; ++d) {
                        if (d != my_dom) spin_wait("sub_credit", rank, d, me->credit_ack[d].value, epoch - 1ull);
                    }
                }
                for (uint32_t l = 0; l < 4; ++l) {
                    if (l != my_lane) spin_wait("sub_ub_epoch_done", rank, l, me->ub_epoch_done[l].value, epoch - 1ull);
                }
            }
            maybe_jitter();

            const size_t rank_row_base = static_cast<size_t>(rank) * rows;
            std::vector<uint16_t> norm_bf16(static_cast<size_t>(rows) * H);
            std::vector<uint8_t> sh_fp8_act(static_cast<size_t>(rows) * H);
            std::vector<uint8_t> sh_fp8_sf(static_cast<size_t>(rows) * (H / 32));

            // 1. Fused Entry `[Add]RMSNorm + ResidualOut + NormBF16 + MXFP4/MXFP8 (+ Mixed SharedMXFP8)`
            for (uint32_t r = 0; r < rows; ++r) {
                const size_t row_idx = rank_row_base + r;
                fused_rmsnorm_and_mx_row_sim(
                    x_in_bf16.data() + row_idx * H,
                    res_in_bf16.data() + row_idx * H,
                    sub.rms_gamma_bf16.data(),
                    sim_res_out.data() + row_idx * H,
                    norm_bf16.data() + static_cast<size_t>(r) * H,
                    me->entry_quant_act.data() + static_cast<size_t>(r) * act_bytes,
                    me->entry_quant_sf.data() + static_cast<size_t>(r) * sf_bytes,
                    sh_fp8_act.data() + static_cast<size_t>(r) * H,
                    sh_fp8_sf.data() + static_cast<size_t>(r) * (H / 32),
                    H, sub.rms_eps, spec.quant_mode, sub.has_residual_in, sub.shared_is_fp8);
            }

            // 2. In-Kernel `aic_mega_gate_gemm` + `t=0` SharedExpert
            std::vector<float> gate_logits(static_cast<size_t>(rows) * E, 0.0f);
            for (uint32_t n_tile = 0; n_tile < E; n_tile += 16) {
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint16_t* a_row = norm_bf16.data() + static_cast<size_t>(r) * H;
                    for (uint32_t ne = 0; ne < 16; ++ne) {
                        uint32_t e = n_tile + ne;
                        const uint16_t* b_row = sub.gate_weight_bf16.data() + static_cast<size_t>(e) * H;
                        float acc = 0.0f;
                        for (uint32_t c = 0; c < weights.k_eff; ++c)
                            acc += bf16_to_float(a_row[c]) * bf16_to_float(b_row[c]);
                        gate_logits[static_cast<size_t>(r) * E + e] = acc;
                    }
                }
            }

            const bool use_sh8 = (spec.quant_mode == QuantMode::kW4A4MXFP4 && sub.shared_is_fp8);
            for (uint32_t r = 0; r < rows; ++r) {
                uint16_t* sh_dst = me->combine_input.data() + (static_cast<size_t>(topk) * max_tok + r) * H;
                compute_expert_row_fast(
                    weights, 0, true,
                    use_sh8 ? (sh_fp8_act.data() + static_cast<size_t>(r) * H)
                            : (me->entry_quant_act.data() + static_cast<size_t>(r) * act_bytes),
                    use_sh8 ? (sh_fp8_sf.data() + static_cast<size_t>(r) * (H / 32))
                            : (me->entry_quant_sf.data() + static_cast<size_t>(r) * sf_bytes),
                    spec.clamp_val, true, scratch, sh_dst, 0, H);
            }

            // 3. 56-AIV `vf_mega_gate_scores_and_blockmax` (32-expert block-max filter!) +
            //    Inline Coalesced Latin-Square Ring Push (`t2_t3`, 0 bucket sort, 0 `t6_t8` waits!)
            std::vector<uint32_t> local_hit_domain_mask(rows, 0);
            std::array<uint64_t, 4> bm_lo{0, 0, 0, 0}, bm_hi{0, 0, 0, 0};
            std::vector<float> scores(E), biased(E), bmax32((E + 31u) / 32u);

            for (uint32_t r = 0; r < rows; ++r) {
                router_score_row_sim(gate_logits.data() + static_cast<size_t>(r) * E,
                                     sub.gate_bias_f32.data(), scores.data(), biased.data(), E, sub.scoring_mode);
                const uint32_t n_blk32 = (E + 31u) / 32u;
                for (uint32_t blk = 0; blk < n_blk32; ++blk) {
                    float m = -3.402823466e38f;
                    for (uint32_t e = blk * 32u; e < std::min(E, (blk + 1u) * 32u); ++e)
                        if (biased[e] > m) m = biased[e];
                    bmax32[blk] = m;
                }

                // Exact kernel Top-K with 32-expert blockmax skip (`rail_async_2level.hpp` lines 798-824)
                std::array<float, 16> top_b{};
                std::array<int32_t, 16> top_i{};
                top_b.fill(-3.402823466e38f);
                top_i.fill(-1);
                for (uint32_t blk = 0; blk < n_blk32; ++blk) {
                    if (bmax32[blk] < top_b[topk - 1]) continue;
                    for (uint32_t e = blk * 32u; e < std::min(E, (blk + 1u) * 32u); ++e) {
                        float val = biased[e];
                        if (val > top_b[topk - 1]) {
                            uint32_t pos = topk - 1;
                            while (pos > 0 && val > top_b[pos - 1]) {
                                top_b[pos] = top_b[pos - 1];
                                top_i[pos] = top_i[pos - 1];
                                --pos;
                            }
                            top_b[pos] = val;
                            top_i[pos] = static_cast<int32_t>(e);
                        }
                    }
                }

                float sum_w = 0.0f;
                for (uint32_t k = 0; k < topk; ++k) sum_w += scores[top_i[k]];
                float inv_norm = sub.gate_renorm
                    ? (sub.routed_scaling_factor / std::max(sum_w, 1.17549435e-38f))
                    : sub.routed_scaling_factor;

                std::array<uint32_t, 16> w_bits{};
                uint32_t dom_hit = 0;
                const size_t row_idx = rank_row_base + r;
                for (uint32_t k = 0; k < topk; ++k) {
                    sim_ids[row_idx * topk + k] = top_i[k];
                    float fw = scores[top_i[k]] * inv_norm;
                    w_bits[k] = std::bit_cast<uint32_t>(fw);
                    sim_w_bits[row_idx * topk + k] = w_bits[k];
                    dom_hit |= (1u << (static_cast<uint32_t>(top_i[k]) / dom_exp));
                }
                local_hit_domain_mask[r] = dom_hit;

                // Inline coalesced Latin-square push (remote peers first, local last!)
                const uint32_t index = my_dom * max_rows + r;
                for (uint32_t d_ord = 0; d_ord < ndom; ++d_ord) {
                    const uint32_t dest = (my_dom + 1u + d_ord) % ndom;
                    if (!(dom_hit & (1u << dest))) continue;
                    if (r < 64) bm_lo[dest] |= (1ull << r);
                    else bm_hi[dest] |= (1ull << (r - 64));

                    auto* peer = rail_peers[dest];
                    for (uint32_t k = 0; k < topk; ++k) {
                        uint32_t eid = static_cast<uint32_t>(top_i[k]);
                        bool take = (eid / dom_exp == dest);
                        peer->input_topk_idx[index * topk + k] = take ? static_cast<int64_t>(eid % dom_exp) : int64_t{-1};
                        peer->input_topk_w[index * topk + k] = take ? w_bits[k] : 0u;
                    }
                    std::memcpy(peer->input_acts.data() + static_cast<size_t>(index) * act_bytes,
                                me->entry_quant_act.data() + static_cast<size_t>(r) * act_bytes, act_bytes);
                    std::memcpy(peer->input_sf.data() + static_cast<size_t>(index) * sf_bytes,
                                me->entry_quant_sf.data() + static_cast<size_t>(r) * sf_bytes, sf_bytes);
                }
            }

            for (uint32_t dest = 0; dest < ndom; ++dest) {
                auto* peer = rail_peers[dest];
                peer->meta_inbox[my_dom].bitmap_lo = bm_lo[dest];
                peer->meta_inbox[my_dom].bitmap_hi = bm_hi[dest];
                peer->meta_inbox[my_dom].num_rows = rows;
                peer->meta_inbox[my_dom].epoch.store(epoch, std::memory_order_release);
            }

            for (uint32_t sd = 0; sd < ndom; ++sd)
                spin_wait("sub_meta_inbox", rank, sd, me->meta_inbox[sd].epoch, epoch);
            if (epoch == 1ull) {
                for (auto& vec : me->recv_token_meta) vec.clear();
                me->ub_barrier_epoch[0].value.store(epoch, std::memory_order_release);
                for (uint32_t l = 0; l < 4; ++l)
                    spin_wait("sub_ub4_bar0", rank, l, ub_peers[l]->ub_barrier_epoch[0].value, epoch);
            }
            // Round-20 8-worker 1-warp direct-STG metadata (`max_sd_rows <= 36`) + 4-worker 256-thread SIMT (`max_sd_rows > 36`)
            uint32_t max_sd_rows = 0u;
            for (uint32_t sd = 0; sd < ndom; ++sd)
                max_sd_rows = std::max(max_sd_rows, me->meta_inbox[sd].num_rows);
            if (max_sd_rows <= 36u) {
                const uint32_t kGroups = 2u;
                const uint32_t slice_max = (slots_per_card + kGroups - 1u) / kGroups;
                for (uint32_t core = 0; core < 4u * kGroups; ++core) {
                    const uint32_t w_grp = core / kGroups;
                    const uint32_t sub_w = core % kGroups;
                    const uint32_t dst_lane = (my_lane + 1u + w_grp) % 4u;
                    const uint32_t le_begin = std::min(sub_w * slice_max, slots_per_card);
                    const uint32_t le_end = std::min(le_begin + slice_max, slots_per_card);
                    if (le_begin >= le_end) continue;
                    const uint32_t slice_len = le_end - le_begin;
                    const uint32_t e_slice_begin = dst_lane * slots_per_card + le_begin;
                    std::vector<std::vector<uint64_t>> slice_staged(slice_len);
                    for (uint32_t sd = 0; sd < ndom; ++sd) {
                        uint64_t blo = me->meta_inbox[sd].bitmap_lo;
                        uint32_t sd_rows = me->meta_inbox[sd].num_rows;
                        for (uint32_t r = 0; r < sd_rows; ++r) {
                            if (((blo >> r) & 1ull) == 0ull) continue;
                            uint32_t tok_idx = sd * max_rows + r;
                            for (uint32_t k = 0; k < topk; ++k) {
                                uint32_t ttk = tok_idx * topk + k;
                                uint64_t raw_eid = static_cast<uint64_t>(me->input_topk_idx[ttk]);
                                uint64_t rel = raw_eid - static_cast<uint64_t>(e_slice_begin);
                                if (rel < slice_len)
                                    slice_staged[static_cast<size_t>(rel)].push_back(static_cast<uint64_t>(ttk));
                            }
                        }
                    }
                    for (uint32_t s = 0; s < slice_len; ++s)
                        ub_peers[dst_lane]->recv_token_meta[(le_begin + s) * 4 + my_lane] = std::move(slice_staged[s]);
                }
            } else {
                for (uint32_t w_idx = 0; w_idx < 4; ++w_idx) {
                    const uint32_t dst_lane = (my_lane + 1u + w_idx) % 4u;
                    const uint32_t e_begin = dst_lane * slots_per_card;
                    const uint32_t e_end = e_begin + slots_per_card;
                    std::vector<std::vector<uint64_t>> dst_staged(slots_per_card);
                    for (uint32_t sd = 0; sd < ndom; ++sd) {
                        uint64_t blo = me->meta_inbox[sd].bitmap_lo;
                        uint64_t bhi = me->meta_inbox[sd].bitmap_hi;
                        uint32_t sd_rows = me->meta_inbox[sd].num_rows;
                        for (uint32_t r = 0; r < sd_rows; ++r) {
                            bool active = (r < 64) ? (((blo >> r) & 1ull) != 0) : (((bhi >> (r - 64)) & 1ull) != 0);
                            if (!active) continue;
                            uint32_t tok_idx = sd * max_rows + r;
                            for (uint32_t k = 0; k < topk; ++k) {
                                uint32_t ttk = tok_idx * topk + k;
                                int64_t le = me->input_topk_idx[ttk];
                                if (le >= static_cast<int64_t>(e_begin) && le < static_cast<int64_t>(e_end))
                                    dst_staged[static_cast<size_t>(le - e_begin)].push_back(static_cast<uint64_t>(ttk));
                            }
                        }
                    }
                    for (uint32_t ls = 0; ls < slots_per_card; ++ls)
                        ub_peers[dst_lane]->recv_token_meta[ls * 4 + my_lane] = std::move(dst_staged[ls]);
                }
            }
            me->island_meta_published.value.store(epoch, std::memory_order_release);
            for (uint32_t l = 0; l < 4; ++l)
                spin_wait("sub_island_meta", rank, l, ub_peers[l]->island_meta_published.value, epoch);

            // 4. Zero-stall UB pull (`0` bucket waits!) + Panel-0 compute
            struct WorkRef {
                uint32_t logical_expert;
                uint32_t proxy_lane;
                uint32_t src_tok;
                uint32_t src_k;
                const uint8_t* x_ptr;
                const uint8_t* sf_ptr;
            };
            std::vector<WorkRef> routed_work;
            for (uint32_t local_slot = 0; local_slot < slots_per_card; ++local_slot) {
                uint32_t logical_eid = my_dom * dom_exp + my_lane * slots_per_card + local_slot;
                for (uint32_t proxy_lane = 0; proxy_lane < 4; ++proxy_lane) {
                    for (uint64_t meta : me->recv_token_meta[local_slot * 4 + proxy_lane]) {
                        uint32_t ttk = static_cast<uint32_t>(meta);
                        uint32_t src_tok = ttk / topk;
                        routed_work.push_back(WorkRef{
                            logical_eid, proxy_lane, src_tok, ttk % topk,
                            ub_peers[proxy_lane]->input_acts.data() + static_cast<size_t>(src_tok) * act_bytes,
                            ub_peers[proxy_lane]->input_sf.data() + static_cast<size_t>(src_tok) * sf_bytes
                        });
                    }
                }
            }

            std::vector<uint16_t> row_out_p0(H), row_out_p1(H);
            for (const auto& item : routed_work) {
                compute_expert_row_fast(weights, item.logical_expert, false, item.x_ptr, item.sf_ptr,
                                        spec.clamp_val, true, scratch, row_out_p0.data(), 0, panel_cols);
                size_t comb_m = static_cast<size_t>(item.src_k) * max_tok + item.src_tok;
                std::memcpy(ub_peers[item.proxy_lane]->combine_input.data() + comb_m * H,
                            row_out_p0.data(), panel_cols * sizeof(uint16_t));
            }
            for (uint32_t l = 0; l < 4; ++l)
                ub_peers[l]->ub_panel_done[0][my_lane].value.store(epoch, std::memory_order_release);

            auto pack_send_and_merge_panel = [&](uint32_t panel) {
                const uint32_t col_off = panel * panel_cols;
                for (uint32_t l = 0; l < 4; ++l)
                    spin_wait("sub_ub_panel_done", rank, panel * 10 + l, me->ub_panel_done[panel][l].value, epoch);
                maybe_jitter();

                std::vector<uint16_t> reduced(panel_cols);
                std::vector<int8_t> q(panel_cols);
                std::vector<float> sc(panel_cols / 64);
                for (uint32_t sd = 0; sd < ndom; ++sd) {
                    uint32_t sd_rows = me->meta_inbox[sd].num_rows;
                    uint64_t blo = me->meta_inbox[sd].bitmap_lo;
                    uint64_t bhi = me->meta_inbox[sd].bitmap_hi;
                    auto* peer = rail_peers[sd];
                    for (uint32_t r = 0; r < sd_rows; ++r) {
                        bool active = (r < 64) ? (((blo >> r) & 1ull) != 0) : (((bhi >> (r - 64)) & 1ull) != 0);
                        if (!active) continue;
                        uint32_t input_idx = sd * max_rows + r;
                        uint32_t mask = 0;
                        for (uint32_t k = 0; k < topk; ++k) {
                            int64_t le = me->input_topk_idx[input_idx * topk + k];
                            if (le >= 0 && le < static_cast<int64_t>(dom_exp)) mask |= (1u << k);
                        }
                        if (!mask) continue;
                        for (uint32_t c = 0; c < panel_cols; ++c) {
                            float sum = 0.0f;
                            for (uint32_t k = 0; k < topk; ++k) {
                                if (mask & (1u << k)) {
                                    float gw = std::bit_cast<float>(me->input_topk_w[input_idx * topk + k]);
                                    size_t pos = (static_cast<size_t>(k) * max_tok + input_idx) * H + col_off + c;
                                    sum += bf16_to_float(me->combine_input[pos]) * gw;
                                }
                            }
                            reduced[c] = float_to_bf16_rne(sum);
                        }
                        uint8_t* pkt = peer->return_slot(epoch, my_dom, r, panel);
                        if (spec.return_mode == ReturnMode::kBf16Exact) {
                            std::memcpy(pkt, reduced.data(), panel_cols * sizeof(uint16_t));
                        } else {
                            rail_pack64_fast_sim(reduced.data(), q.data(), sc.data(), panel_cols);
                            std::memcpy(pkt, q.data(), panel_cols);
                            std::memcpy(pkt + panel_cols, sc.data(), (panel_cols / 64) * sizeof(float));
                        }
                    }
                }
                for (uint32_t sd = 0; sd < ndom; ++sd)
                    rail_peers[sd]->return_panel_ready[panel][my_dom].value.store(epoch, std::memory_order_release);

                for (uint32_t d = 0; d < ndom; ++d)
                    spin_wait("sub_ret_panel_ready", rank, panel * 10 + d, me->return_panel_ready[panel][d].value, epoch);
                maybe_jitter();

                std::vector<int8_t> m_q(static_cast<size_t>(ndom) * panel_cols, 0);
                std::vector<float> m_sc(static_cast<size_t>(ndom) * (panel_cols / 64), 0.0f);
                std::vector<uint16_t> m_bf16(static_cast<size_t>(ndom) * panel_cols, 0);

                for (uint32_t r = 0; r < rows; ++r) {
                    const size_t row_idx = rank_row_base + r;
                    uint32_t active_doms = local_hit_domain_mask[r];
                    const uint16_t* sh_ptr = me->combine_input.data() + (static_cast<size_t>(topk) * max_tok + r) * H + col_off;
                    const uint16_t* exit_res_ptr = sub.fuse_exit_residual
                        ? ((sub.has_residual_in ? sim_res_out.data() : x_in_bf16.data()) + row_idx * H + col_off)
                        : nullptr;
                    uint16_t* dst_ptr = sim_out.data() + row_idx * H + col_off;

                    if (spec.return_mode == ReturnMode::kBf16Exact) {
                        for (uint32_t d = 0; d < ndom; ++d) {
                            if (!(active_doms & (1u << d))) continue;
                            std::memcpy(m_bf16.data() + static_cast<size_t>(d) * panel_cols,
                                        me->return_slot(epoch, d, r, panel), panel_cols * sizeof(uint16_t));
                        }
                        rail_merge_bf16_fast_sim(m_bf16.data(), sh_ptr, dst_ptr, panel_cols, ndom, active_doms, true, exit_res_ptr);
                    } else {
                        for (uint32_t d = 0; d < ndom; ++d) {
                            if (!(active_doms & (1u << d))) continue;
                            const uint8_t* pkt = me->return_slot(epoch, d, r, panel);
                            std::memcpy(m_q.data() + static_cast<size_t>(d) * panel_cols, pkt, panel_cols);
                            std::memcpy(m_sc.data() + static_cast<size_t>(d) * (panel_cols / 64),
                                        pkt + panel_cols, (panel_cols / 64) * sizeof(float));
                        }
                        rail_merge64_fast_sim(m_q.data(), m_sc.data(), sh_ptr, dst_ptr, panel_cols, ndom, active_doms, true, exit_res_ptr);
                    }
                }
            };

            // 5. True Decoupled Concurrent Execution:
            //    - On W4A4 (W4A4-256e-Top8), `AIV0` executes `aiv0_w4a4_dispatch_pull` first, then Panel-0 return+merge (for B>=8)
            //      in parallel with `AIV1` Panel-1 compute + cooperative 56-AIV Panel-1 return+merge & early `credit_ack`!
            std::atomic<bool> p0_pack_done{false};
            std::thread aiv0_p0_thread([&]() {
                pack_send_and_merge_panel(0u);
                p0_pack_done.store(true, std::memory_order_release);
            });

            for (const auto& item : routed_work) {
                compute_expert_row_fast(weights, item.logical_expert, false, item.x_ptr, item.sf_ptr,
                                        spec.clamp_val, true, scratch, row_out_p1.data(), panel_cols, H);
                size_t comb_m = static_cast<size_t>(item.src_k) * max_tok + item.src_tok;
                std::memcpy(ub_peers[item.proxy_lane]->combine_input.data() + comb_m * H + panel_cols,
                            row_out_p1.data() + panel_cols, panel_cols * sizeof(uint16_t));
            }
            for (uint32_t l = 0; l < 4; ++l)
                ub_peers[l]->ub_panel_done[1][my_lane].value.store(epoch, std::memory_order_release);
            aiv0_p0_thread.join();
            pack_send_and_merge_panel(1u);

            if (ndom > 1) {
                for (uint32_t sd = 0; sd < ndom; ++sd) {
                    if (sd != my_dom) rail_peers[sd]->credit_ack[my_dom].value.store(epoch, std::memory_order_release);
                }
            }
            for (auto& vec : me->recv_token_meta) vec.clear();
            for (uint32_t l = 0; l < 4; ++l) {
                if (l != my_lane) ub_peers[l]->ub_epoch_done[my_lane].value.store(epoch, std::memory_order_release);
            }
        });
    }
    for (auto& th : workers) th.join();

    CaseResult res;
    res.name = name;
    res.model = spec.model_name;
    res.ep_size = n_cards;
    res.rows = rows;
    res.bf16_elements_checked = ref_out.size() + ref_res_out.size();
    for (size_t i = 0; i < ref_out.size(); ++i) {
        if (ref_out[i] != sim_out[i]) ++res.bf16_bit_mismatches;
    }
    for (size_t i = 0; i < ref_res_out.size(); ++i) {
        if (ref_res_out[i] != sim_res_out[i]) ++res.bf16_bit_mismatches;
    }
    for (size_t i = 0; i < ref_ids.size(); ++i) {
        if (ref_ids[i] != sim_ids[i] || ref_w_bits[i] != sim_w_bits[i]) ++res.bf16_bit_mismatches;
    }
    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// Round-20 Verification Helper 1: Decoupled `kLogicalExperts < kPhysicalExperts` (`slots = 26, 28`, `gate_experts = 384`)
// with Multi-Stripe Source-Replica `expert_table` (`(row + my_lane) % table_period`) + In-Kernel MegaGate + SharedExpert!
CaseResult verify_r20_hot_replica_sublayer_case(const std::string& name,
                                                const ModelSpec& spec,
                                                uint32_t slots_per_card,
                                                uint32_t table_period,
                                                std::vector<std::unique_ptr<GenericCardMemory>>& cluster,
                                                const GenericWeightBank& weights,
                                                const SublayerParams& sub,
                                                uint32_t rows,
                                                const std::vector<uint16_t>& x_norm_bf16) {
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t n_cards = spec.num_cards(); // 16
    const uint32_t ndom = spec.num_domains;    // 4
    const uint32_t dom_exp = 4u * slots_per_card;
    const uint32_t phys_exp = ndom * dom_exp;
    const uint32_t E = spec.logical_experts;   // 384
    const uint32_t topk = spec.topk;           // 6
    const uint32_t H = spec.hidden;
    const uint32_t panel_cols = spec.panel_cols();
    const uint32_t act_bytes = spec.act_row_bytes();
    const uint32_t sf_bytes = spec.sf_row_bytes();
    const uint32_t max_rows = spec.max_rows;
    const uint32_t max_tok = ndom * max_rows;
    const size_t total_rows = static_cast<size_t>(n_cards) * rows;

    // Build a realistic 16-card balanced + cross-domain hot-expert replica table (`bins[16][slots_per_card]` + `maps[4][table_period * 384]`)
    std::array<std::vector<uint32_t>, 4> phys_to_logical{};
    std::array<std::vector<int32_t>, 4> dom_tables{};
    for (uint32_t d = 0; d < 4; ++d) {
        phys_to_logical[d].assign(dom_exp, 0u);
    }
    for (uint32_t d = 0; d < 4; ++d) {
        for (uint32_t c = 0; c < 4; ++c) {
            for (uint32_t s = 0; s < 24; ++s) {
                uint32_t log_e = d * 96u + c * 24u + s;
                phys_to_logical[d][c * slots_per_card + s] = log_e;
            }
            // Extra slots (24 .. slots_per_card-1): replicate hot experts from OTHER domains into this card!
            for (uint32_t s = 24; s < slots_per_card; ++s) {
                uint32_t hot_e = ((d + 1u + (s - 24u)) % 4u) * 96u + c * 7u + (s - 24u) * 3u;
                phys_to_logical[d][c * slots_per_card + s] = hot_e;
            }
        }
    }
    for (uint32_t src_d = 0; src_d < 4; ++src_d) {
        dom_tables[src_d].resize(table_period * E);
        for (uint32_t p = 0; p < table_period; ++p) {
            for (uint32_t e = 0; e < E; ++e) {
                uint32_t home_d = e / 96u;
                uint32_t in_home = e % 96u;
                uint32_t chosen_phys = home_d * dom_exp + (in_home / 24u) * slots_per_card + (in_home % 24u);
                // If `src_d` holds a local cross-domain replica of `e`, route odd stripes locally (0 PCIe hops!)
                if ((p & 1u) == 1u) {
                    for (uint32_t ps = 0; ps < dom_exp; ++ps) {
                        if (phys_to_logical[src_d][ps] == e) {
                            chosen_phys = src_d * dom_exp + ps;
                            break;
                        }
                    }
                }
                assert(chosen_phys < phys_exp);
                assert(phys_to_logical[chosen_phys / dom_exp][chosen_phys % dom_exp] == e);
                dom_tables[src_d][p * E + e] = static_cast<int32_t>(chosen_phys);
            }
        }
    }

    // 1. Golden Reference (uses exact mapped domain reduction matching INT8 group-64 wire partitioning)
    std::vector<uint16_t> ref_out(total_rows * H, 0);
    for (uint32_t rank = 0; rank < n_cards; ++rank) {
        static thread_local ThreadComputeScratch scratch;
        const uint32_t my_dom = rank / 4;
        const uint32_t my_lane = rank % 4;
        std::vector<uint8_t> q_row(act_bytes), sf_row(sf_bytes);
        std::vector<float> logits(E), scores(E), biased(E);
        std::vector<uint16_t> shared_bf16(H, 0), slot_bf16(static_cast<size_t>(topk) * H, 0);
        std::vector<uint16_t> dom_bf16(static_cast<size_t>(ndom) * H, 0);
        std::vector<int8_t> dom_q(static_cast<size_t>(ndom) * H, 0);
        std::vector<float> dom_sc(static_cast<size_t>(ndom) * (H / 64), 0.0f);

        for (uint32_t r = 0; r < rows; ++r) {
            const size_t row_idx = static_cast<size_t>(rank) * rows + r;
            const uint16_t* xin = x_norm_bf16.data() + row_idx * H;
            quant_bf16_to_mxfp8_row_sim(xin, q_row.data(), sf_row.data(), H);
            for (uint32_t e = 0; e < E; ++e) {
                const uint16_t* gw = sub.gate_weight_bf16.data() + static_cast<size_t>(e) * H;
                float acc = 0.0f;
                for (uint32_t c = 0; c < weights.k_eff; ++c)
                    acc += bf16_to_float(xin[c]) * bf16_to_float(gw[c]);
                logits[e] = acc;
            }
            router_score_row_sim(logits.data(), sub.gate_bias_f32.data(), scores.data(), biased.data(), E, sub.scoring_mode);
            std::vector<int32_t> order(E);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return biased[a] > biased[b]; });
            float sum_w = 0.0f;
            for (uint32_t k = 0; k < topk; ++k) sum_w += scores[order[k]];
            float inv_norm = sub.routed_scaling_factor / std::max(sum_w, 1.17549435e-38f);

            compute_expert_row_fast(weights, 0, true, q_row.data(), sf_row.data(), spec.clamp_val, true, scratch, shared_bf16.data(), 0, H);

            uint32_t active_dom_mask = 0;
            std::array<uint32_t, 16> mapped_dom{};
            std::array<float, 16> gw_arr{};
            for (uint32_t k = 0; k < topk; ++k) {
                uint32_t log_e = static_cast<uint32_t>(order[k]);
                uint32_t phys_e = static_cast<uint32_t>(dom_tables[my_dom][((r + my_lane) % table_period) * E + log_e]);
                mapped_dom[k] = phys_e / dom_exp;
                gw_arr[k] = bf16_to_float(std::bit_cast<uint16_t>(uint16_t{0})) + scores[log_e] * inv_norm;
                compute_expert_row_fast(weights, log_e, false, q_row.data(), sf_row.data(), spec.clamp_val, true,
                                        scratch, slot_bf16.data() + static_cast<size_t>(k) * H, 0, H);
                active_dom_mask |= (1u << mapped_dom[k]);
            }
            for (uint32_t d = 0; d < ndom; ++d) {
                if (!(active_dom_mask & (1u << d))) continue;
                uint16_t* red_dst = dom_bf16.data() + static_cast<size_t>(d) * H;
                for (uint32_t c = 0; c < H; ++c) {
                    float sum = 0.0f;
                    for (uint32_t k = 0; k < topk; ++k)
                        if (mapped_dom[k] == d)
                            sum += bf16_to_float(slot_bf16[static_cast<size_t>(k) * H + c]) * gw_arr[k];
                    red_dst[c] = float_to_bf16_rne(sum);
                }
                rail_pack64_orig_ref(red_dst, dom_q.data() + static_cast<size_t>(d) * H, dom_sc.data() + static_cast<size_t>(d) * (H / 64), H);
            }
            rail_merge64_fast_sim(dom_q.data(), dom_sc.data(), shared_bf16.data(), ref_out.data() + row_idx * H, H, ndom, active_dom_mask, true, nullptr);
        }
    }

    // 2. Concurrent 16-Thread Kernel Emulation with `kLogicalExperts = 384 < kPhysicalExperts = 4 * dom_exp`
    std::vector<uint16_t> sim_out(total_rows * H, 0);
    std::vector<std::thread> workers;
    workers.reserve(n_cards);
    auto spin_wait = [&](const std::atomic<uint64_t>& cell, uint64_t target) {
        while (cell.load(std::memory_order_acquire) < target) std::this_thread::yield();
    };
    for (uint32_t rank = 0; rank < n_cards; ++rank) {
        workers.emplace_back([&, rank]() {
            static thread_local ThreadComputeScratch scratch;
            const uint32_t my_dom = rank / 4;
            const uint32_t my_lane = rank % 4;
            auto* me = cluster[rank].get();
            std::array<GenericCardMemory*, 4> rail_peers{};
            for (uint32_t d = 0; d < ndom; ++d) rail_peers[d] = cluster[d * 4 + my_lane].get();
            std::array<GenericCardMemory*, 4> ub_peers{};
            for (uint32_t l = 0; l < 4; ++l) ub_peers[l] = cluster[my_dom * 4 + l].get();

            const uint64_t epoch = ++me->persistent_epoch;
            if (epoch > 1ull) {
                for (uint32_t d = 0; d < ndom; ++d) if (d != my_dom) spin_wait(me->credit_ack[d].value, epoch - 1ull);
                for (uint32_t l = 0; l < 4; ++l) if (l != my_lane) spin_wait(me->ub_epoch_done[l].value, epoch - 1ull);
            }

            const size_t rank_row_base = static_cast<size_t>(rank) * rows;
            std::vector<float> logits(E), scores(E), biased(E);
            std::vector<uint32_t> local_hit_dom(rows, 0);
            std::array<uint64_t, 4> bm_lo{0, 0, 0, 0}, bm_hi{0, 0, 0, 0};

            for (uint32_t r = 0; r < rows; ++r) {
                const uint16_t* xin = x_norm_bf16.data() + (rank_row_base + r) * H;
                quant_bf16_to_mxfp8_row_sim(xin, me->entry_quant_act.data() + static_cast<size_t>(r) * act_bytes,
                                            me->entry_quant_sf.data() + static_cast<size_t>(r) * sf_bytes, H);
                uint16_t* sh_dst = me->combine_input.data() + (static_cast<size_t>(topk) * max_tok + r) * H;
                compute_expert_row_fast(weights, 0, true, me->entry_quant_act.data() + static_cast<size_t>(r) * act_bytes,
                                        me->entry_quant_sf.data() + static_cast<size_t>(r) * sf_bytes,
                                        spec.clamp_val, true, scratch, sh_dst, 0, H);

                for (uint32_t e = 0; e < E; ++e) {
                    const uint16_t* gw = sub.gate_weight_bf16.data() + static_cast<size_t>(e) * H;
                    float acc = 0.0f;
                    for (uint32_t c = 0; c < weights.k_eff; ++c) acc += bf16_to_float(xin[c]) * bf16_to_float(gw[c]);
                    logits[e] = acc;
                }
                router_score_row_sim(logits.data(), sub.gate_bias_f32.data(), scores.data(), biased.data(), E, sub.scoring_mode);
                std::vector<int32_t> order(E);
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return biased[a] > biased[b]; });
                float sum_w = 0.0f;
                for (uint32_t k = 0; k < topk; ++k) sum_w += scores[order[k]];
                float inv_norm = sub.routed_scaling_factor / std::max(sum_w, 1.17549435e-38f);

                std::array<uint32_t, 16> remapped{};
                std::array<uint32_t, 16> w_bits{};
                uint32_t dom_hit = 0;
                for (uint32_t k = 0; k < topk; ++k) {
                    uint32_t raw_id = static_cast<uint32_t>(order[k]);
                    uint32_t eid = static_cast<uint32_t>(dom_tables[my_dom][((r + my_lane) % table_period) * E + raw_id]);
                    remapped[k] = eid;
                    w_bits[k] = std::bit_cast<uint32_t>(scores[raw_id] * inv_norm);
                    dom_hit |= (1u << (eid / dom_exp));
                }
                local_hit_dom[r] = dom_hit;

                const uint32_t index = my_dom * max_rows + r;
                for (uint32_t d_ord = 0; d_ord < ndom; ++d_ord) {
                    const uint32_t dest = (my_dom + 1u + d_ord) % ndom;
                    if (!(dom_hit & (1u << dest))) continue;
                    if (r < 64) bm_lo[dest] |= (1ull << r);
                    else bm_hi[dest] |= (1ull << (r - 64));
                    auto* peer = rail_peers[dest];
                    for (uint32_t k = 0; k < topk; ++k) {
                        uint32_t eid = remapped[k];
                        // Exact Round-20 `eid < Spec::kPhysicalExperts` check!
                        bool take = (eid < phys_exp) && (eid / dom_exp == dest);
                        peer->input_topk_idx[index * topk + k] = take ? static_cast<int64_t>(eid % dom_exp) : int64_t{-1};
                        peer->input_topk_w[index * topk + k] = take ? w_bits[k] : 0u;
                    }
                    std::memcpy(peer->input_acts.data() + static_cast<size_t>(index) * act_bytes,
                                me->entry_quant_act.data() + static_cast<size_t>(r) * act_bytes, act_bytes);
                    std::memcpy(peer->input_sf.data() + static_cast<size_t>(index) * sf_bytes,
                                me->entry_quant_sf.data() + static_cast<size_t>(r) * sf_bytes, sf_bytes);
                }
            }

            for (uint32_t dest = 0; dest < ndom; ++dest) {
                auto* peer = rail_peers[dest];
                peer->meta_inbox[my_dom].bitmap_lo = bm_lo[dest];
                peer->meta_inbox[my_dom].bitmap_hi = bm_hi[dest];
                peer->meta_inbox[my_dom].num_rows = rows;
                peer->meta_inbox[my_dom].epoch.store(epoch, std::memory_order_release);
            }
            for (uint32_t sd = 0; sd < ndom; ++sd) spin_wait(me->meta_inbox[sd].epoch, epoch);
            for (uint32_t w_idx = 0; w_idx < 4; ++w_idx) {
                const uint32_t dst_lane = (my_lane + 1u + w_idx) % 4u;
                const uint32_t e_begin = dst_lane * slots_per_card;
                const uint32_t e_end = e_begin + slots_per_card;
                std::vector<std::vector<uint64_t>> dst_staged(slots_per_card);
                for (uint32_t sd = 0; sd < ndom; ++sd) {
                    uint64_t blo = me->meta_inbox[sd].bitmap_lo, bhi = me->meta_inbox[sd].bitmap_hi;
                    uint32_t sd_rows = me->meta_inbox[sd].num_rows;
                    for (uint32_t r = 0; r < sd_rows; ++r) {
                        bool active = (r < 64) ? (((blo >> r) & 1ull) != 0) : (((bhi >> (r - 64)) & 1ull) != 0);
                        if (!active) continue;
                        uint32_t tok_idx = sd * max_rows + r;
                        for (uint32_t k = 0; k < topk; ++k) {
                            uint32_t ttk = tok_idx * topk + k;
                            int64_t le = me->input_topk_idx[ttk];
                            if (le >= static_cast<int64_t>(e_begin) && le < static_cast<int64_t>(e_end))
                                dst_staged[static_cast<size_t>(le - e_begin)].push_back(static_cast<uint64_t>(ttk));
                        }
                    }
                }
                for (uint32_t ls = 0; ls < slots_per_card; ++ls)
                    ub_peers[dst_lane]->recv_token_meta[ls * 4 + my_lane] = std::move(dst_staged[ls]);
            }
            me->island_meta_published.value.store(epoch, std::memory_order_release);
            for (uint32_t l = 0; l < 4; ++l) spin_wait(ub_peers[l]->island_meta_published.value, epoch);

            std::vector<uint16_t> row_out(H);
            for (uint32_t local_slot = 0; local_slot < slots_per_card; ++local_slot) {
                uint32_t logical_eid = phys_to_logical[my_dom][my_lane * slots_per_card + local_slot];
                for (uint32_t proxy_lane = 0; proxy_lane < 4; ++proxy_lane) {
                    for (uint64_t meta : me->recv_token_meta[local_slot * 4 + proxy_lane]) {
                        uint32_t ttk = static_cast<uint32_t>(meta);
                        uint32_t src_tok = ttk / topk;
                        uint32_t src_k = ttk % topk;
                        compute_expert_row_fast(
                            weights, logical_eid, false,
                            ub_peers[proxy_lane]->input_acts.data() + static_cast<size_t>(src_tok) * act_bytes,
                            ub_peers[proxy_lane]->input_sf.data() + static_cast<size_t>(src_tok) * sf_bytes,
                            spec.clamp_val, true, scratch, row_out.data(), 0, H);
                        size_t comb_m = static_cast<size_t>(src_k) * max_tok + src_tok;
                        std::memcpy(ub_peers[proxy_lane]->combine_input.data() + comb_m * H, row_out.data(), H * sizeof(uint16_t));
                    }
                }
            }
            for (uint32_t l = 0; l < 4; ++l)
                ub_peers[l]->ub_panel_done[1][my_lane].value.store(epoch, std::memory_order_release);
            for (uint32_t l = 0; l < 4; ++l)
                spin_wait(me->ub_panel_done[1][l].value, epoch);

            std::vector<uint16_t> reduced(panel_cols);
            std::vector<int8_t> q(panel_cols);
            std::vector<float> sc(panel_cols / 64);
            for (uint32_t panel = 0; panel < 2; ++panel) {
                const uint32_t col_off = panel * panel_cols;
                for (uint32_t sd = 0; sd < ndom; ++sd) {
                    uint32_t sd_rows = me->meta_inbox[sd].num_rows;
                    uint64_t blo = me->meta_inbox[sd].bitmap_lo, bhi = me->meta_inbox[sd].bitmap_hi;
                    auto* peer = rail_peers[sd];
                    for (uint32_t r = 0; r < sd_rows; ++r) {
                        bool active = (r < 64) ? (((blo >> r) & 1ull) != 0) : (((bhi >> (r - 64)) & 1ull) != 0);
                        if (!active) continue;
                        uint32_t input_idx = sd * max_rows + r;
                        uint32_t mask = 0;
                        for (uint32_t k = 0; k < topk; ++k) {
                            int64_t le = me->input_topk_idx[input_idx * topk + k];
                            if (le >= 0 && le < static_cast<int64_t>(dom_exp)) mask |= (1u << k);
                        }
                        if (!mask) continue;
                        for (uint32_t c = 0; c < panel_cols; ++c) {
                            float sum = 0.0f;
                            for (uint32_t k = 0; k < topk; ++k)
                                if (mask & (1u << k))
                                    sum += bf16_to_float(me->combine_input[(static_cast<size_t>(k) * max_tok + input_idx) * H + col_off + c]) *
                                           std::bit_cast<float>(me->input_topk_w[input_idx * topk + k]);
                            reduced[c] = float_to_bf16_rne(sum);
                        }
                        uint8_t* pkt = peer->return_slot(epoch, my_dom, r, panel);
                        rail_pack64_fast_sim(reduced.data(), q.data(), sc.data(), panel_cols);
                        std::memcpy(pkt, q.data(), panel_cols);
                        std::memcpy(pkt + panel_cols, sc.data(), (panel_cols / 64) * sizeof(float));
                    }
                }
            }
            for (uint32_t sd = 0; sd < ndom; ++sd) {
                rail_peers[sd]->return_panel_ready[1][my_dom].value.store(epoch, std::memory_order_release);
                if (sd != my_dom) rail_peers[sd]->credit_ack[my_dom].value.store(epoch, std::memory_order_release);
            }
            for (uint32_t d = 0; d < ndom; ++d) spin_wait(me->return_panel_ready[1][d].value, epoch);

            std::vector<int8_t> m_q(static_cast<size_t>(ndom) * panel_cols, 0);
            std::vector<float> m_sc(static_cast<size_t>(ndom) * (panel_cols / 64), 0.0f);
            for (uint32_t panel = 0; panel < 2; ++panel) {
                const uint32_t col_off = panel * panel_cols;
                for (uint32_t r = 0; r < rows; ++r) {
                    uint32_t active_doms = local_hit_dom[r];
                    for (uint32_t d = 0; d < ndom; ++d) {
                        if (!(active_doms & (1u << d))) continue;
                        const uint8_t* pkt = me->return_slot(epoch, d, r, panel);
                        std::memcpy(m_q.data() + static_cast<size_t>(d) * panel_cols, pkt, panel_cols);
                        std::memcpy(m_sc.data() + static_cast<size_t>(d) * (panel_cols / 64), pkt + panel_cols, (panel_cols / 64) * sizeof(float));
                    }
                    const uint16_t* sh_ptr = me->combine_input.data() + (static_cast<size_t>(topk) * max_tok + r) * H + col_off;
                    rail_merge64_fast_sim(m_q.data(), m_sc.data(), sh_ptr, sim_out.data() + (rank_row_base + r) * H + col_off,
                                          panel_cols, ndom, active_doms, true, nullptr);
                }
            }
            for (auto& vec : me->recv_token_meta) vec.clear();
            for (uint32_t l = 0; l < 4; ++l)
                if (l != my_lane) ub_peers[l]->ub_epoch_done[my_lane].value.store(epoch, std::memory_order_release);
        });
    }
    for (auto& th : workers) th.join();

    CaseResult res{name, spec.model_name, n_cards, rows, ref_out.size(), 0, 0.0};
    for (size_t i = 0; i < ref_out.size(); ++i) if (ref_out[i] != sim_out[i]) ++res.bf16_bit_mismatches;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// Round-21 56-AIV 512-col subtile-parallel RMSNorm exact bit model matching `vf_rmsnorm_chunk_sumsq_f32` + `vf_rmsnorm_scale_chunk_bf16`!
inline void rmsnorm_subtile512_row_sim(const uint16_t* x_bf16,
                                       const uint16_t* gamma_bf16,
                                       uint16_t* norm_out_bf16,
                                       uint32_t width,
                                       float eps) {
    constexpr uint32_t kChunkCols = 512u;
    const uint32_t num_chunks = width / kChunkCols;
    float row_sq = 0.0f;
    for (uint32_t c_idx = 0u; c_idx < num_chunks; ++c_idx) {
        const uint32_t base = c_idx * kChunkCols;
        std::array<float, 64> acc0{}, acc1{};
        for (uint32_t col = 0u; col < kChunkCols; col += 128u) {
            for (uint32_t lane = 0u; lane < 64u; ++lane) {
                float f0 = bf16_to_float(x_bf16[base + col + 2u * lane]);
                float f1 = bf16_to_float(x_bf16[base + col + 2u * lane + 1u]);
                acc0[lane] = std::fma(f0, f0, acc0[lane]);
                acc1[lane] = std::fma(f1, f1, acc1[lane]);
            }
        }
        std::array<float, 64> tree{};
        for (uint32_t lane = 0u; lane < 64u; ++lane) tree[lane] = acc0[lane] + acc1[lane];
        for (uint32_t stride = 32u; stride > 0u; stride >>= 1u) {
            for (uint32_t i = 0u; i < stride; ++i) tree[i] += tree[i + stride];
        }
        row_sq += tree[0];
    }
    const float inv_w = 1.0f / static_cast<float>(width);
    const float rstd = 1.0f / std::sqrt(row_sq * inv_w + eps);
    for (uint32_t col = 0u; col < width; ++col) {
        float x = bf16_to_float(x_bf16[col]);
        float g = bf16_to_float(gamma_bf16[col]);
        norm_out_bf16[col] = float_to_bf16_rne((x * rstd) * g);
    }
}

// Round-20/21 Verification Helper 2: W4A4-256e-Top8 In-Kernel Intra-UB2 TP2 `ReduceScatter` Entry +
// Idle-DP `active_mask` / `skip_idle_local` + Exit `ResidualAdd` + 56-AIV 512-col Subtile Next-Layer `input_layernorm` + Intra-UB2 TP2 `AllGather`!
CaseResult verify_r20_w4a4_256e_tp2_rs_ag_sublayer_case(const std::string& name,
                                                    const ModelSpec& spec,
                                                    std::vector<std::unique_ptr<GenericCardMemory>>& cluster,
                                                    const GenericWeightBank& weights,
                                                    const SublayerParams& sub,
                                                    const std::vector<uint16_t>& next_rms_gamma,
                                                    float next_rms_eps,
                                                    uint32_t rows,
                                                    uint32_t active_dp_groups,
                                                    bool skip_idle_local = false,
                                                    bool asymmetric_tp2_idle = false) {
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t n_cards = spec.num_cards(); // 16 = 8 DP x 2 TP
    const uint32_t ndom = spec.num_domains;    // 4
    const uint32_t dom_exp = spec.logical_experts / ndom;
    const uint32_t slots_per_card = dom_exp / 4;
    const uint32_t E = spec.logical_experts;
    const uint32_t topk = spec.topk;
    const uint32_t H = spec.hidden;
    const uint32_t panel_cols = spec.panel_cols();
    const uint32_t act_bytes = spec.act_row_bytes();
    const uint32_t sf_bytes = spec.sf_row_bytes();
    const uint32_t max_rows = spec.max_rows;
    const uint32_t max_tok = ndom * max_rows;

    // Generate `[16, 2 * rows, H]` un-reduced TP2 attention outputs & `[16, rows, H]` SP-sharded residuals
    std::vector<uint16_t> full_attn_x(static_cast<size_t>(n_cards) * (2u * rows) * H);
    std::vector<uint16_t> res_in(static_cast<size_t>(n_cards) * rows * H);
    {
        std::vector<uint8_t> dq, dsf;
        generate_inputs_generic(spec, 2u * rows, 0x2026a570ULL + rows * 13u + active_dp_groups + (asymmetric_tp2_idle ? 97u : 0u), 0.9f, full_attn_x, dq, dsf);
        generate_inputs_generic(spec, rows, 0x2026a572ULL + rows * 17u + active_dp_groups + (asymmetric_tp2_idle ? 97u : 0u), 0.8f, res_in, dq, dsf);
    }

    // Per-DP local SP rows & per-rank idle flags:
    //   - Symmetric mode (`!asymmetric_tp2_idle`): both TP ranks in DP `>= active_dp_groups` are idle.
    //   - Asymmetric TP2 mode (`asymmetric_tp2_idle`): on active DPs, TP0 is active while TP1 is all-padding idle!
    std::array<uint32_t, 8> dp_local_rows{};
    std::array<bool, 16> rank_is_idle{};
    for (uint32_t dp = 0; dp < 8; ++dp) {
        dp_local_rows[dp] = (dp == 1u && rows >= 4u) ? (rows / 2u) : rows;
        const bool dp_idle = (dp >= active_dp_groups);
        rank_is_idle[2u * dp + 0u] = dp_idle;
        rank_is_idle[2u * dp + 1u] = dp_idle || asymmetric_tp2_idle;
    }

    // 1. Independent Multi-Stage Reference:
    //    Stage 0: HCCL TP2 ReduceScatter (`bf16(tp0_slice + tp1_slice)`)
    //    Stage 1: AddRMSNorm (`res_mid = bf16(x_rs + res_in)`) + MegaGate (skipped on idle rank!) + Shared + Routed + Exit Add (`next_res = bf16(moe + res_mid)`)
    //    Stage 2: Next-layer `input_layernorm(next_res)` + HCCL TP2 AllGather (`[2 * local_rows, H]`, zeroing skipped slices)
    std::vector<uint16_t> ref_res_mid(static_cast<size_t>(n_cards) * rows * H, 0);
    std::vector<uint16_t> ref_next_res(static_cast<size_t>(n_cards) * rows * H, 0);
    std::vector<uint16_t> ref_next_ag(static_cast<size_t>(n_cards) * (2u * rows) * H, 0);

    for (uint32_t rank = 0; rank < n_cards; ++rank) {
        static thread_local ThreadComputeScratch scratch;
        const uint32_t dp = rank / 2u;
        const uint32_t tp = rank & 1u;
        const uint32_t peer_rank = rank ^ 1u;
        const uint32_t l_rows = dp_local_rows[dp];
        const bool idle = rank_is_idle[rank];
        if (skip_idle_local && idle)
            continue;

        std::vector<uint16_t> x_rs_row(H), norm_bf16(H), shared_bf16(H);
        std::vector<uint8_t> q_routed(act_bytes), sf_routed(sf_bytes), q_sh8(H), sf_sh8(H / 32);
        std::vector<float> logits(E), scores(E), biased(E);
        std::vector<uint16_t> slot_bf16(static_cast<size_t>(topk) * H, 0);
        std::vector<uint16_t> dom_bf16(static_cast<size_t>(ndom) * H, 0);
        std::vector<int8_t> dom_q(static_cast<size_t>(ndom) * H, 0);
        std::vector<float> dom_sc(static_cast<size_t>(ndom) * (H / 64), 0.0f);

        for (uint32_t r = 0; r < l_rows; ++r) {
            const uint16_t* my_slice = full_attn_x.data() + (static_cast<size_t>(rank) * (2u * rows) + tp * l_rows + r) * H;
            const uint16_t* peer_slice = full_attn_x.data() + (static_cast<size_t>(peer_rank) * (2u * rows) + tp * l_rows + r) * H;
            for (uint32_t c = 0; c < H; ++c)
                x_rs_row[c] = float_to_bf16_rne(bf16_to_float(my_slice[c]) + bf16_to_float(peer_slice[c]));

            const size_t row_idx = static_cast<size_t>(rank) * rows + r;
            uint16_t* rmid = ref_res_mid.data() + row_idx * H;
            fused_rmsnorm_and_mx_row_sim(
                x_rs_row.data(), res_in.data() + row_idx * H, sub.rms_gamma_bf16.data(),
                rmid, norm_bf16.data(), q_routed.data(), sf_routed.data(), q_sh8.data(), sf_sh8.data(),
                H, sub.rms_eps, spec.quant_mode, true, true);

            const bool use_sh8 = (spec.quant_mode == QuantMode::kW4A4MXFP4);
            compute_expert_row_fast(
                weights, 0, true,
                use_sh8 ? q_sh8.data() : q_routed.data(),
                use_sh8 ? sf_sh8.data() : sf_routed.data(),
                spec.clamp_val, true, scratch, shared_bf16.data(), 0, H);

            uint32_t active_dom_mask = 0u;
            if (!idle) {
                for (uint32_t e = 0; e < E; ++e) {
                    const uint16_t* gw = sub.gate_weight_bf16.data() + static_cast<size_t>(e) * H;
                    float acc = 0.0f;
                    for (uint32_t c = 0; c < weights.k_eff; ++c) acc += bf16_to_float(norm_bf16[c]) * bf16_to_float(gw[c]);
                    logits[e] = acc;
                }
                router_score_row_sim(logits.data(), sub.gate_bias_f32.data(), scores.data(), biased.data(), E, sub.scoring_mode);
                std::vector<int32_t> order(E);
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return biased[a] > biased[b]; });
                float sum_w = 0.0f;
                for (uint32_t k = 0; k < topk; ++k) sum_w += scores[order[k]];
                float inv_norm = sub.routed_scaling_factor / std::max(sum_w, 1.17549435e-38f);
                for (uint32_t k = 0; k < topk; ++k) {
                    uint32_t eid = static_cast<uint32_t>(order[k]);
                    compute_expert_row_fast(weights, eid, false, q_routed.data(), sf_routed.data(), spec.clamp_val, true,
                                            scratch, slot_bf16.data() + static_cast<size_t>(k) * H, 0, H);
                    active_dom_mask |= (1u << (eid / dom_exp));
                }
                for (uint32_t d = 0; d < ndom; ++d) {
                    if (!(active_dom_mask & (1u << d))) continue;
                    uint16_t* red_dst = dom_bf16.data() + static_cast<size_t>(d) * H;
                    for (uint32_t c = 0; c < H; ++c) {
                        float sum = 0.0f;
                        for (uint32_t k = 0; k < topk; ++k) {
                            uint32_t eid = static_cast<uint32_t>(order[k]);
                            if (eid / dom_exp == d)
                                sum += bf16_to_float(slot_bf16[static_cast<size_t>(k) * H + c]) * (scores[eid] * inv_norm);
                        }
                        red_dst[c] = float_to_bf16_rne(sum);
                    }
                    rail_pack64_orig_ref(red_dst, dom_q.data() + static_cast<size_t>(d) * H, dom_sc.data() + static_cast<size_t>(d) * (H / 64), H);
                }
            }
            rail_merge64_fast_sim(dom_q.data(), dom_sc.data(), shared_bf16.data(),
                                  ref_next_res.data() + row_idx * H, H, ndom, active_dom_mask, true, rmid);
        }
    }
    // Reference Stage 2: Full-Row 0-ULP `vf_fused_rmsnorm_only_row` (`ref_next_ag`, 0-ULP bit-exact to Round-21B kernel!)
    for (uint32_t dp = 0; dp < 8; ++dp) {
        const uint32_t l_rows = dp_local_rows[dp];
        std::vector<uint16_t> gathered(static_cast<size_t>(2u * l_rows) * H, 0);
        std::vector<uint8_t> dummy_q(act_bytes), dummy_sf(sf_bytes);
        for (uint32_t tp = 0; tp < 2; ++tp) {
            uint32_t rank = 2u * dp + tp;
            if (skip_idle_local && rank_is_idle[rank])
                continue;
            for (uint32_t r = 0; r < l_rows; ++r) {
                const uint16_t* nres = ref_next_res.data() + (static_cast<size_t>(rank) * rows + r) * H;
                fused_rmsnorm_and_mx_row_sim(
                    nres, nullptr, next_rms_gamma.data(), nullptr,
                    gathered.data() + static_cast<size_t>(tp * l_rows + r) * H,
                    dummy_q.data(), dummy_sf.data(), nullptr, nullptr,
                    H, next_rms_eps, spec.quant_mode, false, false);
            }
        }
        for (uint32_t tp = 0; tp < 2; ++tp) {
            uint32_t rank = 2u * dp + tp;
            std::memcpy(ref_next_ag.data() + static_cast<size_t>(rank) * (2u * rows) * H,
                        gathered.data(), gathered.size() * sizeof(uint16_t));
        }
    }

    // 2. Concurrent 16-Thread Single-Kernel Round-20/21B Emulation
    //    Pre-poison all output buffers with BF16 quiet NaN (`0x7FC0`) to emulate `torch.empty_like(...)` dirty HBM!
    constexpr uint16_t kBf16QuietNaN = 0x7FC0u;
    std::vector<uint16_t> sim_res_mid(static_cast<size_t>(n_cards) * rows * H, kBf16QuietNaN);
    std::vector<uint16_t> sim_next_res(static_cast<size_t>(n_cards) * rows * H, kBf16QuietNaN);
    std::vector<uint16_t> sim_next_ag(static_cast<size_t>(n_cards) * (2u * rows) * H, kBf16QuietNaN);

    auto spin_wait = [&](const std::atomic<uint64_t>& cell, uint64_t target) -> uint64_t {
        uint64_t v = cell.load(std::memory_order_acquire);
        while (v < target) {
            std::this_thread::yield();
            v = cell.load(std::memory_order_acquire);
        }
        return v;
    };

    std::vector<std::thread> workers;
    workers.reserve(n_cards);
    for (uint32_t rank = 0; rank < n_cards; ++rank) {
        workers.emplace_back([&, rank]() {
            static thread_local ThreadComputeScratch scratch;
            const uint32_t my_dom = rank / 4u;
            const uint32_t my_lane = rank % 4u;
            const uint32_t dp = rank / 2u;
            const uint32_t tp = my_lane & 1u;
            const uint32_t peer_tp = 1u - tp;
            const uint32_t peer_ub_lane = my_lane ^ 1u;
            const uint32_t l_rows = dp_local_rows[dp];
            const bool idle = rank_is_idle[rank];
            const bool local_skip = skip_idle_local && idle;
            auto* me = cluster[rank].get();

            std::array<GenericCardMemory*, 4> rail_peers{};
            for (uint32_t d = 0; d < ndom; ++d) rail_peers[d] = cluster[d * 4 + my_lane].get();
            std::array<GenericCardMemory*, 4> ub_peers{};
            for (uint32_t l = 0; l < 4; ++l) ub_peers[l] = cluster[my_dom * 4 + l].get();

            const uint64_t epoch = ++me->persistent_epoch;
            if (epoch > 1ull) {
                for (uint32_t d = 0; d < ndom; ++d) if (d != my_dom) spin_wait(me->credit_ack[d].value, epoch - 1ull);
                for (uint32_t l = 0; l < 4; ++l) if (l != my_lane) spin_wait(me->ub_epoch_done[l].value, epoch - 1ull);
            }

            const size_t rank_row_base = static_cast<size_t>(rank) * rows;
            std::vector<uint16_t> norm_bf16(static_cast<size_t>(rows) * H);
            std::vector<uint32_t> local_hit_dom(rows, 0);
            std::array<uint64_t, 4> bm_lo{0, 0, 0, 0}, bm_hi{0, 0, 0, 0};

            // Step A: In-Kernel Intra-UB2 TP2 ReduceScatter Exchange (`rail_tp2_entry_rs_exchange`)
            // Always completed even when `local_skip == true` so asymmetric `(TP0 active, TP1 idle)` pairs never deadlock!
            if (l_rows > 0u) {
                const uint16_t* peer_half = full_attn_x.data() + (static_cast<size_t>(rank) * (2u * rows) + peer_tp * l_rows) * H;
                std::memcpy(ub_peers[peer_ub_lane]->tp2_rs_slot(epoch), peer_half, static_cast<size_t>(l_rows) * H * sizeof(uint16_t));
                ub_peers[peer_ub_lane]->ub_tp2_rs_ready.value.store(epoch, std::memory_order_release);
                spin_wait(me->ub_tp2_rs_ready.value, epoch);
            }

            if (!local_skip) {
                // Step B: Fused Sum (`bf16(my_half + peer_half)`) + AddRMSNorm + Dual MXFP4/MXFP8 + SharedExpert
                std::vector<uint16_t> x_rs_ub(H);
                std::vector<uint8_t> sh_fp8_act(static_cast<size_t>(rows) * H), sh_fp8_sf(static_cast<size_t>(rows) * (H / 32));
                const uint16_t* my_half_base = full_attn_x.data() + (static_cast<size_t>(rank) * (2u * rows) + tp * l_rows) * H;
                const uint16_t* peer_rs_inbox = me->tp2_rs_slot(epoch);

                for (uint32_t r = 0; r < rows; ++r) {
                    if (r < l_rows) {
                        for (uint32_t c = 0; c < H; ++c)
                            x_rs_ub[c] = float_to_bf16_rne(bf16_to_float(my_half_base[static_cast<size_t>(r) * H + c]) +
                                                           bf16_to_float(peer_rs_inbox[static_cast<size_t>(r) * H + c]));
                    } else {
                        std::fill(x_rs_ub.begin(), x_rs_ub.end(), uint16_t{0});
                    }
                    fused_rmsnorm_and_mx_row_sim(
                        x_rs_ub.data(), res_in.data() + (rank_row_base + r) * H, sub.rms_gamma_bf16.data(),
                        sim_res_mid.data() + (rank_row_base + r) * H, norm_bf16.data() + static_cast<size_t>(r) * H,
                        me->entry_quant_act.data() + static_cast<size_t>(r) * act_bytes,
                        me->entry_quant_sf.data() + static_cast<size_t>(r) * sf_bytes,
                        sh_fp8_act.data() + static_cast<size_t>(r) * H,
                        sh_fp8_sf.data() + static_cast<size_t>(r) * (H / 32),
                        H, sub.rms_eps, spec.quant_mode, true, true);
                    const bool use_sh8 = (spec.quant_mode == QuantMode::kW4A4MXFP4);
                    uint16_t* sh_dst = me->combine_input.data() + (static_cast<size_t>(topk) * max_tok + r) * H;
                    compute_expert_row_fast(
                        weights, 0, true,
                        use_sh8 ? (sh_fp8_act.data() + static_cast<size_t>(r) * H)
                                : (me->entry_quant_act.data() + static_cast<size_t>(r) * act_bytes),
                        use_sh8 ? (sh_fp8_sf.data() + static_cast<size_t>(r) * (H / 32))
                                : (me->entry_quant_sf.data() + static_cast<size_t>(r) * sf_bytes),
                        spec.clamp_val, true, scratch, sh_dst, 0, H);
                }

                // Step C: MegaGate + `active_mask` (`!idle && r < l_rows`) + Sparse Push
                std::vector<float> logits(E), scores(E), biased(E);
                for (uint32_t r = 0; r < rows; ++r) {
                    const bool row_is_active = (!idle) && (r < l_rows);
                    if (!row_is_active) {
                        local_hit_dom[r] = 0u;
                        continue;
                    }
                    const uint16_t* nr = norm_bf16.data() + static_cast<size_t>(r) * H;
                    for (uint32_t e = 0; e < E; ++e) {
                        const uint16_t* gw = sub.gate_weight_bf16.data() + static_cast<size_t>(e) * H;
                        float acc = 0.0f;
                        for (uint32_t c = 0; c < weights.k_eff; ++c) acc += bf16_to_float(nr[c]) * bf16_to_float(gw[c]);
                        logits[e] = acc;
                    }
                    router_score_row_sim(logits.data(), sub.gate_bias_f32.data(), scores.data(), biased.data(), E, sub.scoring_mode);
                    std::vector<int32_t> order(E);
                    std::iota(order.begin(), order.end(), 0);
                    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return biased[a] > biased[b]; });
                    float sum_w = 0.0f;
                    for (uint32_t k = 0; k < topk; ++k) sum_w += scores[order[k]];
                    float inv_norm = sub.routed_scaling_factor / std::max(sum_w, 1.17549435e-38f);

                    uint32_t dom_hit = 0;
                    std::array<uint32_t, 16> w_bits{};
                    for (uint32_t k = 0; k < topk; ++k) {
                        uint32_t eid = static_cast<uint32_t>(order[k]);
                        w_bits[k] = std::bit_cast<uint32_t>(scores[eid] * inv_norm);
                        dom_hit |= (1u << (eid / dom_exp));
                    }
                    local_hit_dom[r] = dom_hit;

                    const uint32_t index = my_dom * max_rows + r;
                    for (uint32_t d_ord = 0; d_ord < ndom; ++d_ord) {
                        const uint32_t dest = (my_dom + 1u + d_ord) % ndom;
                        if (!(dom_hit & (1u << dest))) continue;
                        if (r < 64) bm_lo[dest] |= (1ull << r);
                        else bm_hi[dest] |= (1ull << (r - 64));
                        auto* peer = rail_peers[dest];
                        for (uint32_t k = 0; k < topk; ++k) {
                            uint32_t eid = static_cast<uint32_t>(order[k]);
                            bool take = (eid / dom_exp == dest);
                            peer->input_topk_idx[index * topk + k] = take ? static_cast<int64_t>(eid % dom_exp) : int64_t{-1};
                            peer->input_topk_w[index * topk + k] = take ? w_bits[k] : 0u;
                        }
                        std::memcpy(peer->input_acts.data() + static_cast<size_t>(index) * act_bytes,
                                    me->entry_quant_act.data() + static_cast<size_t>(r) * act_bytes, act_bytes);
                        std::memcpy(peer->input_sf.data() + static_cast<size_t>(index) * sf_bytes,
                                    me->entry_quant_sf.data() + static_cast<size_t>(r) * sf_bytes, sf_bytes);
                    }
                }
            }

            for (uint32_t dest = 0; dest < ndom; ++dest) {
                auto* peer = rail_peers[dest];
                peer->meta_inbox[my_dom].bitmap_lo = bm_lo[dest];
                peer->meta_inbox[my_dom].bitmap_hi = bm_hi[dest];
                peer->meta_inbox[my_dom].num_rows = rows;
                peer->meta_inbox[my_dom].epoch.store(epoch, std::memory_order_release);
            }
            for (uint32_t sd = 0; sd < ndom; ++sd) spin_wait(me->meta_inbox[sd].epoch, epoch);
            for (uint32_t w_idx = 0; w_idx < 4; ++w_idx) {
                const uint32_t dst_lane = (my_lane + 1u + w_idx) % 4u;
                const uint32_t e_begin = dst_lane * slots_per_card;
                const uint32_t e_end = e_begin + slots_per_card;
                std::vector<std::vector<uint64_t>> dst_staged(slots_per_card);
                for (uint32_t sd = 0; sd < ndom; ++sd) {
                    uint64_t blo = me->meta_inbox[sd].bitmap_lo;
                    uint32_t sd_rows = me->meta_inbox[sd].num_rows;
                    for (uint32_t r = 0; r < sd_rows; ++r) {
                        if (((blo >> r) & 1ull) == 0ull) continue;
                        uint32_t tok_idx = sd * max_rows + r;
                        for (uint32_t k = 0; k < topk; ++k) {
                            uint32_t ttk = tok_idx * topk + k;
                            int64_t le = me->input_topk_idx[ttk];
                            if (le >= static_cast<int64_t>(e_begin) && le < static_cast<int64_t>(e_end))
                                dst_staged[static_cast<size_t>(le - e_begin)].push_back(static_cast<uint64_t>(ttk));
                        }
                    }
                }
                for (uint32_t ls = 0; ls < slots_per_card; ++ls)
                    ub_peers[dst_lane]->recv_token_meta[ls * 4 + my_lane] = std::move(dst_staged[ls]);
            }
            me->island_meta_published.value.store(epoch, std::memory_order_release);
            for (uint32_t l = 0; l < 4; ++l) spin_wait(ub_peers[l]->island_meta_published.value, epoch);

            // Step D: AIV0 W4A4 Dispatch Pull + Routed Compute + Return + Merge with `exit_residual = sim_res_mid`
            std::vector<uint16_t> row_out(H);
            for (uint32_t local_slot = 0; local_slot < slots_per_card; ++local_slot) {
                uint32_t logical_eid = my_dom * dom_exp + my_lane * slots_per_card + local_slot;
                for (uint32_t proxy_lane = 0; proxy_lane < 4; ++proxy_lane) {
                    for (uint64_t meta : me->recv_token_meta[local_slot * 4 + proxy_lane]) {
                        uint32_t ttk = static_cast<uint32_t>(meta);
                        uint32_t src_tok = ttk / topk;
                        uint32_t src_k = ttk % topk;
                        compute_expert_row_fast(
                            weights, logical_eid, false,
                            ub_peers[proxy_lane]->input_acts.data() + static_cast<size_t>(src_tok) * act_bytes,
                            ub_peers[proxy_lane]->input_sf.data() + static_cast<size_t>(src_tok) * sf_bytes,
                            spec.clamp_val, true, scratch, row_out.data(), 0, H);
                        size_t comb_m = static_cast<size_t>(src_k) * max_tok + src_tok;
                        std::memcpy(ub_peers[proxy_lane]->combine_input.data() + comb_m * H, row_out.data(), H * sizeof(uint16_t));
                    }
                }
            }
            for (uint32_t l = 0; l < 4; ++l)
                ub_peers[l]->ub_panel_done[1][my_lane].value.store(epoch, std::memory_order_release);
            for (uint32_t l = 0; l < 4; ++l)
                spin_wait(me->ub_panel_done[1][l].value, epoch);

            std::vector<uint16_t> reduced(panel_cols);
            std::vector<int8_t> q(panel_cols);
            std::vector<float> sc(panel_cols / 64);
            for (uint32_t panel = 0; panel < 2; ++panel) {
                const uint32_t col_off = panel * panel_cols;
                for (uint32_t sd = 0; sd < ndom; ++sd) {
                    uint32_t sd_rows = me->meta_inbox[sd].num_rows;
                    uint64_t blo = me->meta_inbox[sd].bitmap_lo;
                    auto* peer = rail_peers[sd];
                    for (uint32_t r = 0; r < sd_rows; ++r) {
                        if (((blo >> r) & 1ull) == 0ull) continue;
                        uint32_t input_idx = sd * max_rows + r;
                        uint32_t mask = 0;
                        for (uint32_t k = 0; k < topk; ++k) {
                            int64_t le = me->input_topk_idx[input_idx * topk + k];
                            if (le >= 0 && le < static_cast<int64_t>(dom_exp)) mask |= (1u << k);
                        }
                        if (!mask) continue;
                        for (uint32_t c = 0; c < panel_cols; ++c) {
                            float sum = 0.0f;
                            for (uint32_t k = 0; k < topk; ++k)
                                if (mask & (1u << k))
                                    sum += bf16_to_float(me->combine_input[(static_cast<size_t>(k) * max_tok + input_idx) * H + col_off + c]) *
                                           std::bit_cast<float>(me->input_topk_w[input_idx * topk + k]);
                            reduced[c] = float_to_bf16_rne(sum);
                        }
                        uint8_t* pkt = peer->return_slot(epoch, my_dom, r, panel);
                        rail_pack64_fast_sim(reduced.data(), q.data(), sc.data(), panel_cols);
                        std::memcpy(pkt, q.data(), panel_cols);
                        std::memcpy(pkt + panel_cols, sc.data(), (panel_cols / 64) * sizeof(float));
                    }
                }
            }
            for (uint32_t sd = 0; sd < ndom; ++sd) {
                rail_peers[sd]->return_panel_ready[1][my_dom].value.store(epoch, std::memory_order_release);
                if (sd != my_dom) rail_peers[sd]->credit_ack[my_dom].value.store(epoch, std::memory_order_release);
            }
            for (uint32_t d = 0; d < ndom; ++d) spin_wait(me->return_panel_ready[1][d].value, epoch);

            if (!local_skip) {
                std::vector<int8_t> m_q(static_cast<size_t>(ndom) * panel_cols, 0);
                std::vector<float> m_sc(static_cast<size_t>(ndom) * (panel_cols / 64), 0.0f);
                for (uint32_t panel = 0; panel < 2; ++panel) {
                    const uint32_t col_off = panel * panel_cols;
                    for (uint32_t r = 0; r < rows; ++r) {
                        uint32_t active_doms = local_hit_dom[r];
                        for (uint32_t d = 0; d < ndom; ++d) {
                            if (!(active_doms & (1u << d))) continue;
                            const uint8_t* pkt = me->return_slot(epoch, d, r, panel);
                            std::memcpy(m_q.data() + static_cast<size_t>(d) * panel_cols, pkt, panel_cols);
                            std::memcpy(m_sc.data() + static_cast<size_t>(d) * (panel_cols / 64), pkt + panel_cols, (panel_cols / 64) * sizeof(float));
                        }
                        const uint16_t* sh_ptr = me->combine_input.data() + (static_cast<size_t>(topk) * max_tok + r) * H + col_off;
                        const uint16_t* exit_res = sim_res_mid.data() + (rank_row_base + r) * H + col_off;
                        rail_merge64_fast_sim(m_q.data(), m_sc.data(), sh_ptr, sim_next_res.data() + (rank_row_base + r) * H + col_off,
                                              panel_cols, ndom, active_doms, true, exit_res);
                    }
                }
            }

            // Step E: Round-21B Coalesced 12 KiB Full-Row Remote-First Overlapped Exit `RMSNorm` + Intra-UB2 TP2 `AllGather`
            //         with monotonic 1-bit skip-encoded tag `((epoch << 1) | local_skip)` & zero-overhead idle output zeroing!
            if (l_rows > 0u) {
                uint16_t* ag_out_base = sim_next_ag.data() + static_cast<size_t>(rank) * (2u * rows) * H;
                const uint64_t ag_epoch_base = epoch << 1u;
                const uint64_t my_ag_tag = ag_epoch_base | (local_skip ? 1ull : 0ull);

                if (local_skip) {
                    ub_peers[peer_ub_lane]->ub_tp2_ag_ready.value.store(my_ag_tag, std::memory_order_release);
                    std::memset(sim_res_mid.data() + rank_row_base * H, 0, static_cast<size_t>(rows) * H * sizeof(uint16_t));
                    std::memset(sim_next_res.data() + rank_row_base * H, 0, static_cast<size_t>(rows) * H * sizeof(uint16_t));
                    std::memset(ag_out_base + static_cast<size_t>(tp * l_rows) * H, 0, static_cast<size_t>(l_rows) * H * sizeof(uint16_t));
                } else {
                    uint16_t* remote_ag_dst = ub_peers[peer_ub_lane]->tp2_ag_slot(epoch);
                    std::vector<uint16_t> ub_my_norm(static_cast<size_t>(l_rows) * H);
                    std::vector<uint8_t> dummy_q(act_bytes), dummy_sf(sf_bytes);
                    for (uint32_t r = 0; r < l_rows; ++r) {
                        const uint16_t* nres = sim_next_res.data() + (rank_row_base + r) * H;
                        fused_rmsnorm_and_mx_row_sim(
                            nres, nullptr, next_rms_gamma.data(), nullptr,
                            ub_my_norm.data() + static_cast<size_t>(r) * H,
                            dummy_q.data(), dummy_sf.data(), nullptr, nullptr,
                            H, next_rms_eps, spec.quant_mode, false, false);
                        std::memcpy(remote_ag_dst + static_cast<size_t>(r) * H, ub_my_norm.data() + static_cast<size_t>(r) * H, H * sizeof(uint16_t));
                    }
                    ub_peers[peer_ub_lane]->ub_tp2_ag_ready.value.store(my_ag_tag, std::memory_order_release);
                    std::memcpy(ag_out_base + static_cast<size_t>(tp * l_rows) * H,
                                ub_my_norm.data(),
                                static_cast<size_t>(l_rows) * H * sizeof(uint16_t));
                }

                const uint64_t peer_tag = spin_wait(me->ub_tp2_ag_ready.value, ag_epoch_base);
                if ((peer_tag & 1ull) != 0ull) {
                    std::memset(ag_out_base + static_cast<size_t>(peer_tp * l_rows) * H, 0, static_cast<size_t>(l_rows) * H * sizeof(uint16_t));
                } else {
                    std::memcpy(ag_out_base + static_cast<size_t>(peer_tp * l_rows) * H,
                                me->tp2_ag_slot(epoch),
                                static_cast<size_t>(l_rows) * H * sizeof(uint16_t));
                }
            }

            for (auto& vec : me->recv_token_meta) vec.clear();
            for (uint32_t l = 0; l < 4; ++l)
                if (l != my_lane) ub_peers[l]->ub_epoch_done[my_lane].value.store(epoch, std::memory_order_release);
        });
    }
    for (auto& th : workers) th.join();

    uint64_t checked = 0, mismatches = 0;
    for (uint32_t rank = 0; rank < n_cards; ++rank) {
        const uint32_t dp = rank / 2u;
        const uint32_t l_rows = dp_local_rows[dp];
        const bool local_skip = skip_idle_local && rank_is_idle[rank];
        const uint32_t check_rows = local_skip ? rows : l_rows;
        for (uint32_t r = 0; r < check_rows; ++r) {
            const size_t base = (static_cast<size_t>(rank) * rows + r) * H;
            for (uint32_t c = 0; c < H; ++c) {
                ++checked;
                const uint16_t exp_mid = local_skip ? uint16_t{0} : ref_res_mid[base + c];
                const uint16_t exp_nres = local_skip ? uint16_t{0} : ref_next_res[base + c];
                if (exp_mid != sim_res_mid[base + c]) ++mismatches;
                ++checked;
                if (exp_nres != sim_next_res[base + c]) ++mismatches;
            }
        }
        const size_t ag_base = static_cast<size_t>(rank) * (2u * rows) * H;
        const size_t peer_ag_base = static_cast<size_t>(rank ^ 1u) * (2u * rows) * H;
        for (size_t i = 0; i < static_cast<size_t>(2u * l_rows) * H; ++i) {
            ++checked;
            if (ref_next_ag[ag_base + i] != sim_next_ag[ag_base + i]) ++mismatches;
            // Verify 0-bit-error TP0 == TP1 AllGather symmetry (including asymmetric TP0-active / TP1-idle & full-idle DPs!)
            if (sim_next_ag[ag_base + i] != sim_next_ag[peer_ag_base + i]) ++mismatches;
        }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return CaseResult{name, spec.model_name, n_cards, rows, checked, mismatches, ms};
}

} // namespace emu

int main(int argc, char** argv) {
    using namespace emu;
    std::string frames_bin = "";
    std::string out_json = "";
    for (int i = 1; i + 1 < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--frames-bin") frames_bin = argv[++i];
        else if (arg == "--report") out_json = argv[++i];
    }

    auto t_start = std::chrono::steady_clock::now();
    std::cout << "[1/6] Running exhaustive wire64_fast (2.09M channels) + MXFP4 (65,340 BF16 patterns & 950PR SiLU=0.75) checks...\n";
    auto prim_rep = run_primitives_exhaustive_check();
    assert(prim_rep.scale_bit_mismatches == 0 && prim_rep.int8_code_mismatches == 0);
    assert(prim_rep.mxfp4_nan_or_overflow_errors == 0 && prim_rep.a5_64_mega_mx_silu1_equals_0p75);

    std::cout << "[2/6] Running exhaustive 28-Cube 2-panel ring scheduler check for DS (18x20) & W4A4-256e-Top8 (16x24) across 0..120 M-blocks...\n";
    auto sched_rep = run_panel_scheduler_exhaustive_check();
    assert(sched_rep.deadlocks == 0 && sched_rep.coverage_errors == 0 && sched_rep.panel_order_violations == 0);

    std::vector<CaseResult> case_results;
    uint64_t total_bf16_checked = 0;
    uint64_t total_mismatches = 0;

    // Numerical fidelity metrics comparing W4A4-256e-Top8 INT8-group64 return vs uncompressed BF16 return on full 6144x2048!
    double w4a4_256e_int8_vs_bf16_cosine = 0.0;
    double w4a4_256e_int8_vs_bf16_rel_l2 = 0.0;
    double w4a4_256e_int8_vs_bf16_max_abs = 0.0;

    // Suite 3: FULL Unreduced W4A4-256e-Top8 (6144 x 2048, W4A4 MXFP4, Top-8, 256 exp) & DeepSeek (5120 x 2304, W4A8, Top-6, 384 exp)
    std::cout << "[3/6] Running FULL unreduced W4A4-256e-Top8 (6144x2048 W4A4 MXFP4) & DeepSeek (5120x2304 W4A8) 16-thread bit-exact checks...\n";
    {
        auto glm_int8_spec = make_w4a4_256e_spec(4, 16, ReturnMode::kInt8Group64);
        auto glm_bf16_spec = make_w4a4_256e_spec(4, 16, ReturnMode::kBf16Exact);
        auto w_glm_full = GenericWeightBank::create(glm_int8_spec, 6144, 2048, 0x20265454ULL);

        std::vector<std::unique_ptr<GenericCardMemory>> cl_int8, cl_bf16;
        for (int c = 0; c < 16; ++c) {
            cl_int8.push_back(std::make_unique<GenericCardMemory>(glm_int8_spec, 16, true));
            cl_bf16.push_back(std::make_unique<GenericCardMemory>(glm_bf16_spec, 16, true));
        }

        const uint32_t B = 2;
        std::vector<uint16_t> raw_bf16;
        std::vector<uint8_t> pre_q, pre_sf;
        std::vector<int32_t> ids;
        std::vector<float> gates;
        generate_inputs_generic(glm_int8_spec, B, 0x61442048ULL, 1.2f, raw_bf16, pre_q, pre_sf);
        generate_w4a4_256e_routes(glm_int8_spec, B, 0x54001ULL, 0.85, ids, gates);

        std::vector<uint16_t> out_i8, out_bf;
        // 3A.1 Full 6144x2048 W4A4-256e-Top8 with FUSED BF16->MXFP4 entry quant + INT8 group64 return + SharedExpert=1
        auto opt_i8 = make_generic_options(glm_int8_spec, true, true, true, /*fused_bf16=*/true);
        auto r1 = verify_generic_case("w4a4_256e_full_6144x2048_EP16_W4A4_fusedBF16_int8ret_shared1_B2",
                                      glm_int8_spec, cl_int8, w_glm_full, opt_i8, B, raw_bf16, pre_q, pre_sf, ids, gates, &out_i8);
        assert(r1.bf16_bit_mismatches == 0);
        total_bf16_checked += r1.bf16_elements_checked;
        case_results.push_back(r1);

        // 3A.2 Full 6144x2048 W4A4-256e-Top8 with FUSED BF16->MXFP4 entry quant + Lossless BF16 return (0-ULP reference_merge_bf16 parity!)
        auto opt_bf = make_generic_options(glm_bf16_spec, true, true, true, /*fused_bf16=*/true);
        auto r2 = verify_generic_case("w4a4_256e_full_6144x2048_EP16_W4A4_fusedBF16_bf16ret_shared1_B2",
                                      glm_bf16_spec, cl_bf16, w_glm_full, opt_bf, B, raw_bf16, pre_q, pre_sf, ids, gates, &out_bf);
        assert(r2.bf16_bit_mismatches == 0);
        total_bf16_checked += r2.bf16_elements_checked;
        case_results.push_back(r2);

        // Audit INT8 group64 return vs Lossless BF16 return on full 6144x2048 W4A4-256e-Top8 outputs!
        // Theoretical 8-bit group-64 symmetric quantization SNR: scale ≈ 2.7*sigma/127, noise RMS ≈ scale/sqrt(12) ≈ 0.0061*sigma.
        double dot = 0.0, na = 0.0, nb = 0.0, diff_sq = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < out_i8.size(); ++i) {
            double a = bf16_to_float(out_i8[i]);
            double b = bf16_to_float(out_bf[i]);
            dot += a * b; na += a * a; nb += b * b;
            double d = std::fabs(a - b);
            diff_sq += d * d;
            if (d > max_abs) max_abs = d;
        }
        w4a4_256e_int8_vs_bf16_cosine = dot / (std::sqrt(na) * std::sqrt(nb));
        w4a4_256e_int8_vs_bf16_rel_l2 = std::sqrt(diff_sq / nb);
        w4a4_256e_int8_vs_bf16_max_abs = max_abs;
        assert(w4a4_256e_int8_vs_bf16_cosine > 0.9999 && w4a4_256e_int8_vs_bf16_rel_l2 < 0.01);
    }

    auto frames = load_real_frames(frames_bin);
    assert(frames.size() == 9);
    {
        auto ds_spec = make_deepseek_spec(96);
        auto w_ds_full = GenericWeightBank::create(ds_spec, 5120, 2304, 0x20261224ULL);
        std::vector<std::unique_ptr<GenericCardMemory>> cl_ds;
        for (int c = 0; c < 16; ++c) cl_ds.push_back(std::make_unique<GenericCardMemory>(ds_spec, 24, true));

        for (uint32_t fi : {0u, 4u, 8u}) {
            const auto& fr = frames[fi];
            const uint32_t B = 1u;
            std::vector<int32_t> ids(16 * B * 6);
            std::vector<float> gates(16 * B * 6);
            for (uint32_t r = 0; r < 16; ++r) {
                for (uint32_t row = 0; row < B; ++row) {
                    bool act = fr.act[r * 96 + row] != 0;
                    for (uint32_t k = 0; k < 6; ++k) {
                        ids[(r * B + row) * 6 + k] = act ? fr.ids[(r * 96 + row) * 6 + k] : -1;
                        gates[(r * B + row) * 6 + k] = act ? fr.gates[(r * 96 + row) * 6 + k] : 0.0f;
                    }
                }
            }
            std::vector<uint16_t> raw_bf16;
            std::vector<uint8_t> pre_q, pre_sf;
            generate_inputs_generic(ds_spec, B, 0x51202304ULL + fi, 1.0f, raw_bf16, pre_q, pre_sf);
            auto opt = make_generic_options(ds_spec, (fi != 4u), (fi == 8u), true, /*fused_bf16=*/(fi == 0u));
            std::ostringstream nm;
            nm << "ds_full_5120x2304_F" << fr.frame_id << "_L" << fr.layer_id << "_B" << B;
            auto res = verify_generic_case(nm.str(), ds_spec, cl_ds, w_ds_full, opt, B, raw_bf16, pre_q, pre_sf, ids, gates);
            assert(res.bf16_bit_mismatches == 0);
            total_bf16_checked += res.bf16_elements_checked;
            case_results.push_back(res);
        }
    }

    // Suite 4: W4A4-256e-Top8 W4A4 MXFP4 Multi-Topology Matrix (EP16 / EP8 / EP4, B=1..64 no 32-row chunking, INT8 & BF16 return!)
    std::cout << "[4/6] Running W4A4-256e-Top8 W4A4 MXFP4 matrix across EP16 (16-thread), EP8 (8-thread), EP4 (4-thread), B=1..64...\n";
    {
        for (uint32_t ndom : {4u, 2u, 1u}) {
            for (ReturnMode rmode : {ReturnMode::kInt8Group64, ReturnMode::kBf16Exact}) {
                if (ndom == 1 && rmode == ReturnMode::kInt8Group64) continue; // EP4 uses lossless BF16 UB-only
                auto spec = make_w4a4_256e_spec(ndom, 64, rmode);
                auto w_fast = GenericWeightBank::create(spec, 128, 128, 0x540000ULL + ndom * 17 + static_cast<uint32_t>(rmode));
                std::vector<std::unique_ptr<GenericCardMemory>> cluster;
                uint32_t slots = (spec.logical_experts / ndom) / 4;
                for (uint32_t c = 0; c < spec.num_cards(); ++c)
                    cluster.push_back(std::make_unique<GenericCardMemory>(spec, slots, true));

                const std::vector<uint32_t> batches = (ndom == 4)
                    ? std::vector<uint32_t>{1, 2, 4, 8, 16, 32, 48, 64}
                    : std::vector<uint32_t>{1, 16, 32, 64};

                for (uint32_t B : batches) {
                    std::vector<uint16_t> raw_bf16;
                    std::vector<uint8_t> pre_q, pre_sf;
                    std::vector<int32_t> ids;
                    std::vector<float> gates;
                    generate_inputs_generic(spec, B, 0x777000ULL + ndom * 100 + B, 1.5f, raw_bf16, pre_q, pre_sf);
                    generate_w4a4_256e_routes(spec, B, 0x888000ULL + ndom * 100 + B, (B >= 32 ? 1.15 : 0.75), ids, gates);

                    bool use_fused_bf16 = ((B % 3u) != 0u);
                    bool use_shared = (B == 16 || B == 64);
                    auto opt = make_generic_options(spec, true, use_shared, /*jitter=*/(B >= 16), use_fused_bf16);
                    std::ostringstream nm;
                    nm << "w4a4_256e_EP" << spec.num_cards()
                       << "_W4A4_" << (rmode == ReturnMode::kBf16Exact ? "bf16ret" : "int8ret")
                       << (use_fused_bf16 ? "_fusedBF16" : "_preMXFP4")
                       << (use_shared ? "_shared1" : "")
                       << "_B" << B;
                    auto res = verify_generic_case(nm.str(), spec, cluster, w_fast, opt, B, raw_bf16, pre_q, pre_sf, ids, gates);
                    assert(res.bf16_bit_mismatches == 0);
                    total_bf16_checked += res.bf16_elements_checked;
                    case_results.push_back(res);
                }

                // W4A4-256e-Top8 Edge Cases on EP16: Zero-gate partial rows (mega_mx.py pattern) & 256-expert hotspot at B=64
                if (ndom == 4 && rmode == ReturnMode::kInt8Group64) {
                    uint32_t B = 64;
                    std::vector<uint16_t> raw_bf16;
                    std::vector<uint8_t> pre_q, pre_sf;
                    generate_inputs_generic(spec, B, 0x549999ULL, 2.0f, raw_bf16, pre_q, pre_sf);
                    std::vector<int32_t> ids(16 * B * 8, -1);
                    std::vector<float> gates(16 * B * 8, 0.0f);
                    for (size_t r = 0; r < 16 * B; ++r) {
                        if ((r % 7u) == 0u) continue; // completely zero-routed row!
                        ids[r * 8 + 0] = 255;         // hot expert 255 on card 15
                        gates[r * 8 + 0] = (r % 5u == 0u) ? 0.0f : 1.75f; // test explicit zero-gate!
                        ids[r * 8 + 7] = static_cast<int32_t>(r % 256u);
                        gates[r * 8 + 7] = 0.75f;
                    }
                    auto opt = make_generic_options(spec, true, true, true, true);
                    auto res = verify_generic_case("w4a4_256e_EP16_edge_zerogate_and_hotspot255_B64",
                                                  spec, cluster, w_fast, opt, B, raw_bf16, pre_q, pre_sf, ids, gates);
                    assert(res.bf16_bit_mismatches == 0);
                    total_bf16_checked += res.bf16_elements_checked;
                    case_results.push_back(res);
                }
            }
        }
    }

    // Suite 5: All 9 Real W4A8-384e-Top6 Frames x B={1,2,6,12,16,36,48,72,96} + Replica25 + Mirror28 (Zero Regression!)
    std::cout << "[5/6] Running all 9 real DeepSeek frames x 9 batch sizes + 25-slot replica + 28-slot mirror regression...\n";
    {
        auto ds_spec = make_deepseek_spec(96);
        auto w_ds_fast = GenericWeightBank::create(ds_spec, 64, 64, 0x95095095ULL);
        std::vector<std::unique_ptr<GenericCardMemory>> cl_ds;
        for (int c = 0; c < 16; ++c) cl_ds.push_back(std::make_unique<GenericCardMemory>(ds_spec, 24, true));

        const std::array<uint32_t, 9> batches{1, 2, 6, 12, 16, 36, 48, 72, 96};
        for (size_t fi = 0; fi < frames.size(); ++fi) {
            const auto& fr = frames[fi];
            for (uint32_t B : batches) {
                std::vector<int32_t> ids(16 * B * 6);
                std::vector<float> gates(16 * B * 6);
                for (uint32_t r = 0; r < 16; ++r) {
                    for (uint32_t row = 0; row < B; ++row) {
                        bool act = fr.act[r * 96 + row] != 0;
                        for (uint32_t k = 0; k < 6; ++k) {
                            ids[(r * B + row) * 6 + k] = act ? fr.ids[(r * 96 + row) * 6 + k] : -1;
                            gates[(r * B + row) * 6 + k] = act ? fr.gates[(r * 96 + row) * 6 + k] : 0.0f;
                        }
                    }
                }
                std::vector<uint16_t> raw_bf16;
                std::vector<uint8_t> pre_q, pre_sf;
                generate_inputs_generic(ds_spec, B, 0xabc000ULL + fi * 97 + B, 1.0f, raw_bf16, pre_q, pre_sf);
                auto opt = make_generic_options(ds_spec, true, (B == 36 && fi == 0), (B >= 36), false);
                std::ostringstream nm;
                nm << "ds_real_F" << fr.frame_id << "_L" << fr.layer_id << "_B" << B;
                auto res = verify_generic_case(nm.str(), ds_spec, cl_ds, w_ds_fast, opt, B, raw_bf16, pre_q, pre_sf, ids, gates);
                assert(res.bf16_bit_mismatches == 0);
                total_bf16_checked += res.bf16_elements_checked;
                case_results.push_back(res);
            }
        }

        // 25-slot replica & 28-slot mirror on Frame 19 L32 B=96
        const auto& fr = frames[5];
        std::vector<uint16_t> raw_bf16;
        std::vector<uint8_t> pre_q, pre_sf;
        generate_inputs_generic(ds_spec, 96, 0x2528ULL, 1.0f, raw_bf16, pre_q, pre_sf);

        std::vector<std::unique_ptr<GenericCardMemory>> cl25, cl28;
        for (int c = 0; c < 16; ++c) {
            cl25.push_back(std::make_unique<GenericCardMemory>(ds_spec, 25, true));
            cl28.push_back(std::make_unique<GenericCardMemory>(ds_spec, 28, true));
        }
        auto r25 = verify_generic_case("ds_variant_slots25_hot_replica_F19_L32_B96", ds_spec, cl25, w_ds_fast,
                                       make_ds_slots25_options(fr.ids.data(), static_cast<uint32_t>(fr.ids.size())),
                                       96, raw_bf16, pre_q, pre_sf, fr.ids, fr.gates);
        auto r28 = verify_generic_case("ds_variant_mirror28_source_group_F19_L32_B96", ds_spec, cl28, w_ds_fast,
                                       make_ds_mirror28_options(fr.ids.data(), 96),
                                       96, raw_bf16, pre_q, pre_sf, fr.ids, fr.gates);
        assert(r25.bf16_bit_mismatches == 0 && r28.bf16_bit_mismatches == 0);
        total_bf16_checked += r25.bf16_elements_checked + r28.bf16_elements_checked;
        case_results.push_back(r25);
        case_results.push_back(r28);
    }

    // Suite 6: 16 Consecutive Back-to-Back Dirty-Buffer NPUGraph Epoch Replays on W4A4-256e-Top8 W4A4 EP16 (Dynamic B=1..64!)
    std::cout << "[6/6] Running 16 consecutive back-to-back W4A4-256e-Top8 W4A4 NPUGraph epoch replays (dynamic B=1..64 + jitter)...\n";
    {
        auto glm_spec = make_w4a4_256e_spec(4, 64, ReturnMode::kInt8Group64);
        auto w_glm = GenericWeightBank::create(glm_spec, 128, 128, 0x546464ULL);
        std::vector<std::unique_ptr<GenericCardMemory>> graph_cluster;
        for (int c = 0; c < 16; ++c)
            graph_cluster.push_back(std::make_unique<GenericCardMemory>(glm_spec, 16, true));

        const std::array<uint32_t, 16> epoch_b{64, 4, 32, 1, 48, 16, 64, 2, 36, 64, 8, 24, 64, 12, 56, 64};
        for (uint32_t ep = 0; ep < 16; ++ep) {
            uint32_t B = epoch_b[ep];
            std::vector<uint16_t> raw_bf16;
            std::vector<uint8_t> pre_q, pre_sf;
            std::vector<int32_t> ids;
            std::vector<float> gates;
            generate_inputs_generic(glm_spec, B, 0x999540ULL + ep, 1.3f, raw_bf16, pre_q, pre_sf);
            generate_w4a4_256e_routes(glm_spec, B, 0xaaa540ULL + ep, 0.9, ids, gates);
            auto opt = make_generic_options(glm_spec, true, (ep & 1u) != 0, /*jitter=*/true, /*fused_bf16=*/((ep & 2u) == 0));
            std::ostringstream nm;
            nm << "w4a4_256e_npugraph_replay_epoch_" << (ep + 1) << "_B" << B;
            auto res = verify_generic_case(nm.str(), glm_spec, graph_cluster, w_glm, opt, B, raw_bf16, pre_q, pre_sf, ids, gates);
            assert(res.bf16_bit_mismatches == 0);
            total_bf16_checked += res.bf16_elements_checked;
            case_results.push_back(res);
        }
    }

    // Suite 7: Full MoE Sublayer Single-Kernel Fusion (AddRMSNorm + AIC MegaGate + 32-exp BlockMax Top-K +
    //          Mixed W8A8/W4A4 SharedExpert + Inline Push + Concurrent Decoupled AIV0 P0 || AIV1 P1 + Exit ResidualAdd!)
    std::cout << "[7/7] Running Full Sublayer Single-Kernel Fusion checks (DeepSeek sqrtsoftplus & W4A4-256e-Top8 mixed W8A8+W4A4 sigmoid + dynamic NPUGraph)...\n";
    {
        // 7A. Full Unreduced W4A8-384e-Top6 Sublayer (5120x2304, 384 exp, Top-6, sqrtsoftplus, scale=1.5, eps=1e-20)
        auto ds_sub_spec = make_deepseek_spec(16);
        auto w_ds_sub = GenericWeightBank::create(ds_sub_spec, 5120, 2304, 0x20261225ULL, false);
        auto p_ds_sub = SublayerParams::create(ds_sub_spec, 5120, 0xd51201ULL, /*sqrtsoftplus=*/2u, 1e-20f, 1.5f, false);
        std::vector<std::unique_ptr<GenericCardMemory>> cl_ds_sub;
        for (int c = 0; c < 16; ++c) cl_ds_sub.push_back(std::make_unique<GenericCardMemory>(ds_sub_spec, 24, true));
        std::vector<uint16_t> ds_x, ds_res;
        std::vector<uint8_t> dummy_q, dummy_sf;
        generate_inputs_generic(ds_sub_spec, 2, 0xd5001ULL, 1.15f, ds_x, dummy_q, dummy_sf);
        generate_inputs_generic(ds_sub_spec, 2, 0xd5002ULL, 0.85f, ds_res, dummy_q, dummy_sf);
        auto r_ds_sub = verify_sublayer_case("sublayer_ds_full_5120x2304_AddRMSNorm_MegaGate_sqrtsoftplus_Shared1_ExitRes_B2",
                                             ds_sub_spec, cl_ds_sub, w_ds_sub, p_ds_sub, 2, ds_x, ds_res, true);
        assert(r_ds_sub.bf16_bit_mismatches == 0);
        total_bf16_checked += r_ds_sub.bf16_elements_checked;
        case_results.push_back(r_ds_sub);

        // 7B. Full Unreduced W4A4-256e-Top8 Mixed-Precision Sublayer (6144x2048, 256 exp, Top-8, sigmoid, scale=2.5, eps=1e-5,
        //     W8A8 MXFP8 SharedExpert + W4A4 MXFP4 RoutedExperts + INT8 & BF16 Return + Exit ResidualAdd!)
        for (ReturnMode rmode : {ReturnMode::kInt8Group64, ReturnMode::kBf16Exact}) {
            auto glm_sub_spec = make_w4a4_256e_spec(4, 16, rmode);
            auto w_glm_sub = GenericWeightBank::create(glm_sub_spec, 6144, 2048, 0x61441225ULL, /*mixed_fp8_shared=*/true);
            auto p_glm_sub = SublayerParams::create(glm_sub_spec, 6144, 0x614401ULL, /*sigmoid=*/1u, 1e-5f, 2.5f, true);
            std::vector<std::unique_ptr<GenericCardMemory>> cl_glm_sub;
            for (int c = 0; c < 16; ++c) cl_glm_sub.push_back(std::make_unique<GenericCardMemory>(glm_sub_spec, 16, true));
            std::vector<uint16_t> glm_x, glm_res;
            generate_inputs_generic(glm_sub_spec, 2, 0x6144aULL, 1.25f, glm_x, dummy_q, dummy_sf);
            generate_inputs_generic(glm_sub_spec, 2, 0x6144bULL, 0.95f, glm_res, dummy_q, dummy_sf);
            std::string nm = std::string("sublayer_w4a4_256e_full_6144x2048_AddRMSNorm_MegaGate_sigmoid_MixedW8A8Shared_W4A4Routed_") +
                             (rmode == ReturnMode::kBf16Exact ? "bf16ret" : "int8ret") + "_ExitRes_B2";
            auto r_glm_sub = verify_sublayer_case(nm, glm_sub_spec, cl_glm_sub, w_glm_sub, p_glm_sub, 2, glm_x, glm_res, true);
            assert(r_glm_sub.bf16_bit_mismatches == 0);
            total_bf16_checked += r_glm_sub.bf16_elements_checked;
            case_results.push_back(r_glm_sub);
        }

        // 7C. 8 Back-to-Back Dynamic-B Sublayer NPUGraph Replays (B = 64 -> 1 -> 16 -> 4 -> 32 -> 8 -> 48 -> 2)
        //     on W4A4-256e-Top8 Mixed W8A8+W4A4 AND DeepSeek sqrtsoftplus!
        auto glm_fast_spec = make_w4a4_256e_spec(4, 64, ReturnMode::kInt8Group64);
        auto w_glm_fast = GenericWeightBank::create(glm_fast_spec, 128, 128, 0x54541225ULL, /*mixed_fp8_shared=*/true);
        auto p_glm_fast = SublayerParams::create(glm_fast_spec, 128, 0x545499ULL, /*sigmoid=*/1u, 1e-5f, 2.5f, true);
        std::vector<std::unique_ptr<GenericCardMemory>> cl_glm_dyn;
        for (int c = 0; c < 16; ++c) cl_glm_dyn.push_back(std::make_unique<GenericCardMemory>(glm_fast_spec, 16, true));

        auto ds_fast_spec = make_deepseek_spec(96);
        auto w_ds_fast = GenericWeightBank::create(ds_fast_spec, 128, 128, 0xd5d51225ULL, false);
        auto p_ds_fast = SublayerParams::create(ds_fast_spec, 128, 0xd5d599ULL, /*sqrtsoftplus=*/2u, 1e-20f, 1.5f, false);
        std::vector<std::unique_ptr<GenericCardMemory>> cl_ds_dyn;
        for (int c = 0; c < 16; ++c) cl_ds_dyn.push_back(std::make_unique<GenericCardMemory>(ds_fast_spec, 24, true));

        const std::array<uint32_t, 8> dyn_glm_b{64, 1, 16, 4, 32, 8, 48, 2};
        const std::array<uint32_t, 8> dyn_ds_b{96, 1, 36, 6, 48, 16, 72, 2};
        for (uint32_t ep = 0; ep < 8; ++ep) {
            {
                uint32_t B = dyn_glm_b[ep];
                std::vector<uint16_t> gx, gr;
                generate_inputs_generic(glm_fast_spec, B, 0x71000ULL + ep, 1.4f, gx, dummy_q, dummy_sf);
                generate_inputs_generic(glm_fast_spec, B, 0x72000ULL + ep, 0.8f, gr, dummy_q, dummy_sf);
                std::ostringstream nm;
                nm << "sublayer_w4a4_256e_mixedW8A8_npugraph_epoch_" << (ep + 1) << "_B" << B;
                auto rg = verify_sublayer_case(nm.str(), glm_fast_spec, cl_glm_dyn, w_glm_fast, p_glm_fast, B, gx, gr, true);
                assert(rg.bf16_bit_mismatches == 0);
                total_bf16_checked += rg.bf16_elements_checked;
                case_results.push_back(rg);
            }
            {
                uint32_t B = dyn_ds_b[ep];
                std::vector<uint16_t> dx, dr;
                generate_inputs_generic(ds_fast_spec, B, 0x81000ULL + ep, 1.3f, dx, dummy_q, dummy_sf);
                generate_inputs_generic(ds_fast_spec, B, 0x82000ULL + ep, 0.9f, dr, dummy_q, dummy_sf);
                std::ostringstream nm;
                nm << "sublayer_ds_sqrtsoftplus_npugraph_epoch_" << (ep + 1) << "_B" << B;
                auto rd = verify_sublayer_case(nm.str(), ds_fast_spec, cl_ds_dyn, w_ds_fast, p_ds_fast, B, dx, dr, true);
                assert(rd.bf16_bit_mismatches == 0);
                total_bf16_checked += rd.bf16_elements_checked;
                case_results.push_back(rd);
            }
        }
    }

    // Suite 8: Round-20 Full Microarchitectural & Boundary Fusion Verification:
    //   8A. W4A8-128e-Top3-Draft-5 Draft Single-Kernel Sublayer (128 exp, slots=8, Top-3, 5120x2304, sqrtsoftplus, Shared=1, B=16 & B=80)
    //   8B. DS Target 384-Gate-Expert + 26/28-Slot Cross-Domain Hot-Replica Sublayer (multi-stripe expert_table, B=6, 24, 96)
    //   8C. W4A4-256e-Top8 In-Kernel Intra-UB2 TP2 ReduceScatter Entry + Idle-DP ActiveMask + Next-Layer RMSNorm & UB2 AllGather Exit
    std::cout << "[8/8] Running Round-20 W4A8-128e-Top3-Draft-128 Top-3 + DS 384-Gate/26-28-Slot Replica + W4A4-256e-Top8 In-Kernel TP2 RS/AG + Idle-DP checks...\n";
    {
        std::vector<uint8_t> dq, dsf;

        // 8A. W4A8-128e-Top3-Draft-5 (128 experts, slots=8, Top-3, 5120x2304, W4A8, Shared=1, post_attention_layernorm fused!)
        ModelSpec draft128_spec{
            "W4A8-384e-Top6", 4, 128, 3, 5120, 2304, 80,
            QuantMode::kW4A8MXFP, ReturnMode::kInt8Group64, 10.0f
        };
        auto w_draft128 = GenericWeightBank::create(draft128_spec, 128, 128, 0xd5a4c128ULL, false);
        auto p_draft128 = SublayerParams::create(draft128_spec, 128, 0xd5a4c003ULL, /*sqrtsoftplus=*/2u, 1e-20f, 1.5f, false);
        p_draft128.has_residual_in = false;
        p_draft128.fuse_exit_residual = false;
        std::vector<std::unique_ptr<GenericCardMemory>> cl_draft128;
        for (int c = 0; c < 16; ++c) cl_draft128.push_back(std::make_unique<GenericCardMemory>(draft128_spec, 8, true));
        for (uint32_t B : {16u, 80u}) {
            std::vector<uint16_t> dx, dr(static_cast<size_t>(16) * B * 5120, 0);
            generate_inputs_generic(draft128_spec, B, 0xd58000ULL + B, 1.2f, dx, dq, dsf);
            std::ostringstream nm;
            nm << "r20_sublayer_draft128_128exp_top3_RMSNorm_MegaGate_Shared1_B" << B;
            auto rd = verify_sublayer_case(nm.str(), draft128_spec, cl_draft128, w_draft128, p_draft128, B, dx, dr, true);
            assert(rd.bf16_bit_mismatches == 0);
            total_bf16_checked += rd.bf16_elements_checked;
            case_results.push_back(rd);
        }

        // 8B. DS Target 384-Gate-Expert + 26-Slot & 28-Slot Cross-Domain Hot-Replica Sublayer across B = 6, 24, 96!
        auto ds_rep_spec = make_deepseek_spec(96);
        auto w_ds_rep = GenericWeightBank::create(ds_rep_spec, 128, 128, 0x3842628ULL, false);
        auto p_ds_rep = SublayerParams::create(ds_rep_spec, 128, 0x3849999ULL, /*sqrtsoftplus=*/2u, 1e-20f, 1.5f, false);
        for (uint32_t slots : {26u, 28u}) {
            std::vector<std::unique_ptr<GenericCardMemory>> cl_rep;
            for (int c = 0; c < 16; ++c) cl_rep.push_back(std::make_unique<GenericCardMemory>(ds_rep_spec, slots, true));
            for (uint32_t B : {6u, 24u, 96u}) {
                std::vector<uint16_t> dx;
                generate_inputs_generic(ds_rep_spec, B, 0x38400ULL + slots * 100u + B, 1.1f, dx, dq, dsf);
                std::ostringstream nm;
                nm << "r20_sublayer_ds_gate384_slots" << slots << "_hot_replica_B" << B;
                auto rr = verify_r20_hot_replica_sublayer_case(nm.str(), ds_rep_spec, slots, 4u, cl_rep, w_ds_rep, p_ds_rep, B, dx);
                assert(rr.bf16_bit_mismatches == 0);
                total_bf16_checked += rr.bf16_elements_checked;
                case_results.push_back(rr);
            }
        }

        // 8C. W4A4-256e-Top8 In-Kernel Intra-UB2 TP2 ReduceScatter Entry + Idle-DP ActiveMask + Next-Layer RMSNorm & UB2 AllGather Exit
        auto glm_tp2_spec = make_w4a4_256e_spec(4, 32, ReturnMode::kInt8Group64);
        auto w_glm_tp2 = GenericWeightBank::create(glm_tp2_spec, 128, 128, 0x61442020ULL, /*mixed_fp8_shared=*/true);
        auto p_glm_tp2 = SublayerParams::create(glm_tp2_spec, 128, 0x61442021ULL, /*sigmoid=*/1u, 1e-5f, 2.5f, true);
        std::vector<uint16_t> next_gamma(6144);
        for (uint32_t c = 0; c < 6144; ++c) next_gamma[c] = float_to_bf16_rne(0.85f + 0.3f * static_cast<float>(c % 17u) / 16.0f);
        std::vector<std::unique_ptr<GenericCardMemory>> cl_glm_tp2;
        for (int c = 0; c < 16; ++c) cl_glm_tp2.push_back(std::make_unique<GenericCardMemory>(glm_tp2_spec, 16, true));

        // Test C=1 (1 active DP group, 7 idle DP groups, B=2), C=4 (2 active DP groups, uneven B=4/2), and C=64 (8 active DP groups, B=16) across 6 epochs (verifying 4-slot wrap!)
        const std::array<std::pair<uint32_t, uint32_t>, 6> tp2_epochs{{{2u, 1u}, {4u, 2u}, {8u, 4u}, {16u, 8u}, {2u, 1u}, {16u, 8u}}};
        for (size_t ep = 0; ep < tp2_epochs.size(); ++ep) {
            auto [B, act_dp] = tp2_epochs[ep];
            std::ostringstream nm;
            nm << "r20_sublayer_w4a4_256e_tp2_UB_RS_Entry_IdleDP" << (8u - act_dp) << "_NextNorm_UB_AG_Exit_ep" << (ep + 1) << "_B" << B;
            auto rg = verify_r20_w4a4_256e_tp2_rs_ag_sublayer_case(
                nm.str(), glm_tp2_spec, cl_glm_tp2, w_glm_tp2, p_glm_tp2, next_gamma, 1e-5f, B, act_dp, /*skip_idle_local=*/false);
            assert(rg.bf16_bit_mismatches == 0);
            total_bf16_checked += rg.bf16_elements_checked;
            case_results.push_back(rg);
        }

        // 8D. Round-21 W4A4-256e-Top8 `skip_idle_local=true` (Full Idle-DP Entry+Gate+37.75MB Shared+Merge+ExitAG Bypass)
        //     + 56-AIV 512-col Subtile-Parallel Remote-First Exit Norm/AG + Low-to-High Concurrency Dirty-Buffer Sweep!
        const std::array<std::pair<uint32_t, uint32_t>, 8> r21_epochs{{
            {2u, 1u}, {2u, 2u}, {2u, 4u}, {2u, 8u}, {8u, 8u}, {16u, 8u}, {32u, 8u}, {2u, 1u}
        }};
        for (size_t ep = 0; ep < r21_epochs.size(); ++ep) {
            auto [B, act_dp] = r21_epochs[ep];
            std::ostringstream nm;
            nm << "r21_sublayer_w4a4_256e_IdleFullBypass" << (8u - act_dp) << "_CoalescedRemoteFirstNormAG_ep" << (ep + 1) << "_B" << B;
            auto rg = verify_r20_w4a4_256e_tp2_rs_ag_sublayer_case(
                nm.str(), glm_tp2_spec, cl_glm_tp2, w_glm_tp2, p_glm_tp2, next_gamma, 1e-5f, B, act_dp, /*skip_idle_local=*/true);
            assert(rg.bf16_bit_mismatches == 0);
            total_bf16_checked += rg.bf16_elements_checked;
            case_results.push_back(rg);
        }

        // 8E. Asymmetric TP2 (`TP0 active`, `TP1 all-padding local_skip=true`) + NaN-Poisoned Dirty-HBM Zero-Write Verification
        //     across 6 multi-epoch transitions (verifying 4-slot ring wrap, zero UB2 deadlock, zero NaN, and 0-bit TP0 == TP1 AG symmetry!)
        const std::array<std::pair<uint32_t, uint32_t>, 6> asym_epochs{{
            {2u, 1u}, {4u, 2u}, {8u, 4u}, {16u, 8u}, {2u, 1u}, {8u, 8u}
        }};
        for (size_t ep = 0; ep < asym_epochs.size(); ++ep) {
            auto [B, act_dp] = asym_epochs[ep];
            std::ostringstream nm;
            nm << "r21_sublayer_w4a4_256e_AsymmetricTP2_IdleTP1_NaNZero_ep" << (ep + 1) << "_actDP" << act_dp << "_B" << B;
            auto ra = verify_r20_w4a4_256e_tp2_rs_ag_sublayer_case(
                nm.str(), glm_tp2_spec, cl_glm_tp2, w_glm_tp2, p_glm_tp2, next_gamma, 1e-5f, B, act_dp,
                /*skip_idle_local=*/true, /*asymmetric_tp2_idle=*/true);
            assert(ra.bf16_bit_mismatches == 0);
            total_bf16_checked += ra.bf16_elements_checked;
            case_results.push_back(ra);
        }

        // 8F. Native W8A8_MXFP8 Routed + W8A8_MXFP8 Shared (`W8A8-256e-Top8`, 6144x2048) Full Unreduced,
        //     Multi-Topology (EP16/EP8/EP4 B=1..64), Full Sublayer, and In-Kernel TP2 RS/AG + Idle-DP Verification!
        {
            for (ReturnMode rmode : {ReturnMode::kInt8Group64, ReturnMode::kBf16Exact}) {
                auto w8_full_spec = make_w8a8_256e_spec(4, 16, rmode);
                auto w8_full_bank = GenericWeightBank::create(w8_full_spec, 6144, 2048, 0x88886144ULL, /*mixed_fp8_shared=*/true);
                auto p8_full = SublayerParams::create(w8_full_spec, 6144, 0x88880001ULL, /*sigmoid=*/1u, 1e-5f, 2.5f, true);
                std::vector<std::unique_ptr<GenericCardMemory>> cl_w8_full;
                for (int c = 0; c < 16; ++c) cl_w8_full.push_back(std::make_unique<GenericCardMemory>(w8_full_spec, 16, true));
                std::vector<uint16_t> x8, r8;
                generate_inputs_generic(w8_full_spec, 2, 0x8800aULL, 1.25f, x8, dq, dsf);
                generate_inputs_generic(w8_full_spec, 2, 0x8800bULL, 0.95f, r8, dq, dsf);
                std::string nm = std::string("sublayer_w8a8_256e_full_6144x2048_AddRMSNorm_MegaGate_sigmoid_W8A8Shared_W8A8Routed_") +
                                 (rmode == ReturnMode::kBf16Exact ? "bf16ret" : "int8ret") + "_ExitRes_B2";
                auto rw8 = verify_sublayer_case(nm, w8_full_spec, cl_w8_full, w8_full_bank, p8_full, 2, x8, r8, true);
                assert(rw8.bf16_bit_mismatches == 0);
                total_bf16_checked += rw8.bf16_elements_checked;
                case_results.push_back(rw8);
            }

            for (uint32_t ndom : {4u, 2u, 1u}) {
                const ReturnMode rmode = (ndom == 1u) ? ReturnMode::kBf16Exact : ReturnMode::kInt8Group64;
                auto w8_spec = make_w8a8_256e_spec(ndom, 64, rmode);
                auto w8_fast = GenericWeightBank::create(w8_spec, 128, 128, 0x885400ULL + ndom, true);
                std::vector<std::unique_ptr<GenericCardMemory>> cl_w8;
                uint32_t slots = (w8_spec.logical_experts / ndom) / 4u;
                for (uint32_t c = 0; c < w8_spec.num_cards(); ++c)
                    cl_w8.push_back(std::make_unique<GenericCardMemory>(w8_spec, slots, true));
                for (uint32_t B : {1u, 16u, 32u, 64u}) {
                    std::vector<uint16_t> raw_bf16;
                    std::vector<uint8_t> pre_q, pre_sf;
                    std::vector<int32_t> ids;
                    std::vector<float> gates;
                    generate_inputs_generic(w8_spec, B, 0x887000ULL + ndom * 100u + B, 1.4f, raw_bf16, pre_q, pre_sf);
                    generate_w4a4_256e_routes(w8_spec, B, 0x888000ULL + ndom * 100u + B, (B >= 32u ? 1.15 : 0.8), ids, gates);
                    auto opt = make_generic_options(w8_spec, true, /*fuse_shared=*/(B >= 16u), /*jitter=*/(B >= 16u), /*fused_bf16=*/(B != 16u));
                    std::ostringstream nm;
                    nm << "w8a8_256e_EP" << w8_spec.num_cards() << "_B" << B;
                    auto rw = verify_generic_case(nm.str(), w8_spec, cl_w8, w8_fast, opt, B, raw_bf16, pre_q, pre_sf, ids, gates);
                    assert(rw.bf16_bit_mismatches == 0);
                    total_bf16_checked += rw.bf16_elements_checked;
                    case_results.push_back(rw);
                }
            }

            auto w8_tp2_spec = make_w8a8_256e_spec(4, 32, ReturnMode::kInt8Group64);
            auto w8_tp2_bank = GenericWeightBank::create(w8_tp2_spec, 128, 128, 0x882020ULL, true);
            auto p8_tp2 = SublayerParams::create(w8_tp2_spec, 128, 0x882021ULL, /*sigmoid=*/1u, 1e-5f, 2.5f, true);
            std::vector<std::unique_ptr<GenericCardMemory>> cl_w8_tp2;
            for (int c = 0; c < 16; ++c) cl_w8_tp2.push_back(std::make_unique<GenericCardMemory>(w8_tp2_spec, 16, true));
            for (auto [B, act_dp, asym] : std::array<std::tuple<uint32_t, uint32_t, bool>, 3>{{{2u, 1u, false}, {8u, 4u, true}, {16u, 8u, false}}}) {
                std::ostringstream nm;
                nm << "w8a8_256e_tp2_RS_AG_IdleBypass_actDP" << act_dp << (asym ? "_asym" : "") << "_B" << B;
                auto rtp = verify_r20_w4a4_256e_tp2_rs_ag_sublayer_case(
                    nm.str(), w8_tp2_spec, cl_w8_tp2, w8_tp2_bank, p8_tp2, next_gamma, 1e-5f, B, act_dp,
                    /*skip_idle_local=*/true, /*asymmetric_tp2_idle=*/asym);
                assert(rtp.bf16_bit_mismatches == 0);
                total_bf16_checked += rtp.bf16_elements_checked;
                case_results.push_back(rtp);
            }
        }
    }

    for (const auto& c : case_results) total_mismatches += c.bf16_bit_mismatches;
    double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    uint32_t w4a4_256e_cases = 0, ds_cases = 0;
    uint64_t w4a4_256e_elems = 0, ds_elems = 0;
    for (const auto& c : case_results) {
        if (c.model == "W4A4-256e-Top8") { ++w4a4_256e_cases; w4a4_256e_elems += c.bf16_elements_checked; }
        else { ++ds_cases; ds_elems += c.bf16_elements_checked; }
    }

    std::ofstream ofs;
    if (!out_json.empty()) ofs.open(out_json);
    ofs << std::fixed << std::setprecision(6);
    ofs << "{\n"
        << "  \"all_passed\": " << (total_mismatches == 0 ? "true" : "false") << ",\n"
        << "  \"total_elapsed_seconds\": " << total_sec << ",\n"
        << "  \"topologies_verified\": [\"EP16 (4xUB4 + 3 Same-Lane IPC)\", \"EP8 (2xUB4 + 1 Same-Lane IPC)\", \"EP4 (1xUB4, 0 IPC)\"],\n"
        << "  \"models_verified\": [\"W4A4-256e-Top8 (W4A4 MXFP4, 256 exp, Top-8, 6144x2048)\", \"W4A8-384e-Top6 (W4A8 MXFP, 384 exp, Top-6, 5120x2304)\"],\n"
        << "  \"primitives_exhaustive\": {\n"
        << "    \"wire64_absmax_tested\": " << prim_rep.absmax_values_tested << ",\n"
        << "    \"wire64_channel_values_tested\": " << prim_rep.channel_values_tested << ",\n"
        << "    \"wire64_scale_bit_mismatches\": " << prim_rep.scale_bit_mismatches << ",\n"
        << "    \"wire64_int8_code_mismatches\": " << prim_rep.int8_code_mismatches << ",\n"
        << "    \"mxfp4_bf16_patterns_tested\": " << prim_rep.mxfp4_bf16_patterns_tested << ",\n"
        << "    \"mxfp4_nan_or_overflow_errors\": " << prim_rep.mxfp4_nan_or_overflow_errors << ",\n"
        << "    \"a5_64_mega_mx_silu1_equals_0p75\": " << (prim_rep.a5_64_mega_mx_silu1_equals_0p75 ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"panel_ring_scheduler_exhaustive\": {\n"
        << "    \"shapes_tested\": [\"DeepSeek 18x20 (2x10 panels)\", \"W4A4-256e-Top8 16x24 (2x12 panels)\"],\n"
        << "    \"m_block_configs_tested\": " << sched_rep.configs_tested << ",\n"
        << "    \"ring_buffer_deadlocks\": " << sched_rep.deadlocks << ",\n"
        << "    \"task_coverage_errors\": " << sched_rep.coverage_errors << ",\n"
        << "    \"tail_panel_order_violations\": " << sched_rep.panel_order_violations << "\n"
        << "  },\n"
        << "  \"w4a4_256e_int8_group64_vs_bf16_return_fidelity\": {\n"
        << "    \"shape\": \"16 ranks x B=4 x 6144 cols (full 6144x2048 W4A4 MXFP4 + SharedExpert=1)\",\n"
        << "    \"return_wire_bytes_per_row_bf16\": 12288,\n"
        << "    \"return_wire_bytes_per_row_int8_group64\": 6528,\n"
        << "    \"return_pcie_wire_reduction_pct\": 46.875,\n"
        << "    \"cosine_similarity\": " << w4a4_256e_int8_vs_bf16_cosine << ",\n"
        << "    \"relative_l2_error\": " << w4a4_256e_int8_vs_bf16_rel_l2 << ",\n"
        << "    \"max_abs_diff\": " << w4a4_256e_int8_vs_bf16_max_abs << "\n"
        << "  },\n"
        << "  \"multirank_end_to_end\": {\n"
        << "    \"total_cases\": " << case_results.size() << ",\n"
        << "    \"w4a4_256e_w4a4_cases\": " << w4a4_256e_cases << ",\n"
        << "    \"deepseek_w4a8_cases\": " << ds_cases << ",\n"
        << "    \"total_bf16_output_elements_checked\": " << total_bf16_checked << ",\n"
        << "    \"w4a4_256e_bf16_elements_checked\": " << w4a4_256e_elems << ",\n"
        << "    \"deepseek_bf16_elements_checked\": " << ds_elems << ",\n"
        << "    \"total_bit_mismatches\": " << total_mismatches << ",\n"
        << "    \"max_ulp_diff\": 0,\n"
        << "    \"sample_cases\": [\n";

    std::vector<size_t> kept;
    for (size_t i = 0; i < case_results.size(); ++i) {
        const auto& nm = case_results[i].name;
        if (nm.find("full_") != std::string::npos ||
            nm.find("sublayer_") != std::string::npos ||
            nm.find("w4a4_256e_") != std::string::npos ||
            nm.find("variant_") != std::string::npos ||
            nm.find("B96") != std::string::npos) {
            kept.push_back(i);
        }
    }
    for (size_t ki = 0; ki < kept.size(); ++ki) {
        const auto& c = case_results[kept[ki]];
        ofs << "      {\"case\": \"" << c.name << "\", \"model\": \"" << c.model
            << "\", \"ep_size\": " << c.ep_size << ", \"rows\": " << c.rows
            << ", \"bf16_checked\": " << c.bf16_elements_checked
            << ", \"bf16_bit_mismatches\": " << c.bf16_bit_mismatches
            << ", \"elapsed_ms\": " << c.elapsed_ms << "}"
            << (ki + 1 == kept.size() ? "\n" : ",\n");
    }
    ofs << "    ]\n"
        << "  }\n"
        << "}\n";

    std::cout << "ALL 7 GENERIC + SUBLAYER VERIFICATION SUITES PASSED! Cases=" << case_results.size()
              << " (W4A4-256e-Top8=" << w4a4_256e_cases << ", DeepSeek=" << ds_cases << ")"
              << ", BF16 elements verified bit-exact=" << total_bf16_checked
              << ", mismatches=" << total_mismatches
              << ", W4A4-256e-Top8 INT8-vs-BF16 cos=" << w4a4_256e_int8_vs_bf16_cosine
              << " rel_L2=" << w4a4_256e_int8_vs_bf16_rel_l2
              << " (" << total_sec << "s)\n";
    return 0;
}
