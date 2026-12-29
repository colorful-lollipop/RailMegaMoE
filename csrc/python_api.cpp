#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <c10/core/DeviceGuard.h>
#include <hccl/hccl.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/python.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <deep_gemm/layout/mega_moe.hpp>

#include "backends/hccl.hpp"
#include "jit/jit.hpp"

aclrtStream deep_gemm::get_current_npu_stream() {
    return c10_npu::getCurrentNPUStream();
}

namespace deep_gemm::mega_moe_generic {

namespace py = pybind11;
namespace layout = deep_gemm::mega_moe::layout;

inline constexpr uint64_t kRailDirectArgsMagic = 0x5241494c41524731ull;
inline constexpr uint64_t kRailSublayerMagic = 0x5355424c41595231ull;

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

static inline uint64_t opt_tensor_ptr(const std::optional<torch::Tensor>& t) {
    return t.has_value() ? reinterpret_cast<uint64_t>(t->data_ptr()) : 0ull;
}

static deep_jit::LazyInit<AscendJIT> g_generic_jit(nullptr);

static void init_generic_jit(const std::string& version, const std::string& library_root_path) {
    const auto library_root = std::filesystem::absolute(library_root_path).lexically_normal();
    const auto include_dir = library_root / "include";
    const deep_jit::Config config(library_root, "DG", version, {include_dir}, {"deep_gemm/"});

    g_generic_jit = deep_jit::LazyInit<AscendJIT>([config] {
        auto jit_runtime = std::make_shared<AscendJIT>(config);
        jit_runtime->default_compiler_options.extra_bisheng_flags.emplace_back(
            "--cce-disable-vf-stack-reserved-ubuf");
        return jit_runtime;
    });
}

static layout::Workspace make_workspace(
    uint32_t num_ranks,
    uint32_t num_experts,
    uint32_t num_max_tokens_per_rank,
    uint32_t num_topk,
    uint32_t hidden,
    uint32_t intermediate_hidden,
    uint32_t num_shared_experts,
    bool pack_act_fp4) {
    DJ_HOST_ASSERT(num_ranks == 4);
    DJ_HOST_ASSERT(num_experts > 0 and num_experts % num_ranks == 0);
    DJ_HOST_ASSERT(num_max_tokens_per_rank > 0);
    DJ_HOST_ASSERT(num_topk >= 1 and num_topk <= 16);
    DJ_HOST_ASSERT(num_shared_experts <= 1);
    DJ_HOST_ASSERT(hidden > 0 and hidden % (2 * layout::BLOCK_N) == 0);
    DJ_HOST_ASSERT(intermediate_hidden >= 256 and intermediate_hidden % (layout::BLOCK_N / 2) == 0);
    DJ_HOST_ASSERT(static_cast<uint64_t>(num_ranks) * num_max_tokens_per_rank * num_topk <
                   layout::kCountArrivalBit);
    return layout::Workspace{{
        num_ranks,
        num_experts,
        num_shared_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        pack_act_fp4}};
}

struct SymmBuffer {
    torch::Tensor buffer;
    std::vector<int64_t> buffer_ptrs;

    SymmBuffer(uint32_t rank_idx, uint32_t num_ranks, const std::string& hccl_group_name, int64_t num_bytes) {
        DJ_HOST_ASSERT(num_bytes > 0 and num_ranks > 0 and rank_idx < num_ranks);
        auto allocation = HCCLSymmetricBuffer::acquire(hccl_group_name, rank_idx, num_ranks, num_bytes);
        int32_t device_idx = 0;
        DJ_ACL_CHECK(aclrtGetDevice(&device_idx));
        const c10::Device device(c10::DeviceType::PrivateUse1, device_idx);
        buffer_ptrs.assign(allocation->peer_ptrs.begin(), allocation->peer_ptrs.end());
        buffer = torch::from_blob(
            allocation->buffer,
            {num_bytes},
            [allocation, device](void*) {
                const c10::DeviceGuard guard(device);
                DJ_ACL_CHECK(aclrtSynchronizeDevice());
            },
            torch::TensorOptions().dtype(torch::kInt8).device(device));
    }
};

static std::tuple<uint64_t, py::object> get_symm_buffer_size_for_mega_moe(
    uint32_t num_ranks,
    uint32_t num_experts,
    uint32_t num_max_tokens_per_rank,
    uint32_t num_topk,
    uint32_t hidden,
    uint32_t intermediate_hidden,
    const std::string& mma_type,
    const std::string& activation,
    uint32_t num_shared_experts = 0) {
    DJ_HOST_ASSERT((mma_type == "fp8xfp4" or mma_type == "fp4xfp4" or mma_type == "fp8xfp8") and activation == "swiglu");
    const bool pack_act_fp4 = (mma_type == "fp4xfp4");
    const auto ws = make_workspace(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, num_shared_experts, pack_act_fp4);
    return std::make_tuple(ws.get_num_bytes(), py::none());
}

static uint32_t get_runtime_num_ai_cores() {
    const char* env = std::getenv("DG_NUM_AI_CORES");
    if (env != nullptr) {
        const int v = std::atoi(env);
        if (v >= 4 and v <= 64)
            return static_cast<uint32_t>(v);
    }
    return kNumAICores;
}

static layout::LinearWeights check_weights_generic(
    const std::tuple<torch::Tensor, torch::Tensor>& weights_tuple,
    uint32_t num_n_blocks,
    uint32_t num_k,
    uint32_t num_experts_per_rank,
    bool routed_is_fp8) {
    const auto& [weights, weights_sf] = weights_tuple;
    const bool is_shared = (num_experts_per_rank == 0);
    const uint64_t batch_experts = is_shared ? 1ull : static_cast<uint64_t>(num_experts_per_rank);
    const uint64_t expected_w_fp4 = batch_experts * num_n_blocks * layout::BLOCK_N * (num_k / 2ull);
    const uint64_t expected_w_fp8 = batch_experts * num_n_blocks * layout::BLOCK_N * num_k;
    const uint64_t expected_sf_elems = batch_experts * num_n_blocks * (num_k / MX_SF_DIVISOR) * layout::BLOCK_N;

    DJ_HOST_ASSERT(weights.is_contiguous() and weights.device().type() == c10::DeviceType::PrivateUse1);
    DJ_HOST_ASSERT(weights_sf.is_contiguous() and weights_sf.device().type() == c10::DeviceType::PrivateUse1);
    if (is_shared) {
        if (routed_is_fp8) {
            DJ_HOST_ASSERT(weights.nbytes() == expected_w_fp8,
                           "shared FP8 weight byte mismatch: got {} expected {}",
                           weights.nbytes(), expected_w_fp8);
        } else {
            DJ_HOST_ASSERT(weights.nbytes() == expected_w_fp4 or weights.nbytes() == expected_w_fp8,
                           "shared weight byte mismatch: got {} expected {} (or {} for FP8)",
                           weights.nbytes(), expected_w_fp4, expected_w_fp8);
        }
    } else {
        const uint64_t expected_routed = routed_is_fp8 ? expected_w_fp8 : expected_w_fp4;
        DJ_HOST_ASSERT(weights.nbytes() == expected_routed,
                       "routed weight byte mismatch: got {} expected {}", weights.nbytes(), expected_routed);
    }
    DJ_HOST_ASSERT(weights_sf.scalar_type() == torch::kInt16 and
                   static_cast<uint64_t>(weights_sf.numel()) == expected_sf_elems,
                   "weight_sf elem mismatch: got {} expected {}", weights_sf.numel(), expected_sf_elems);
    return {
        static_cast<const uint8_t*>(weights.data_ptr()),
        static_cast<const int16_t*>(weights_sf.data_ptr())};
}

static std::string make_generic_2level_code(
    uint32_t num_ranks,
    int num_experts,
    int num_shared_experts,
    int num_max_tokens_per_rank,
    int num_topk,
    int hidden,
    int intermediate_hidden,
    int num_domains,
    const std::string& quant_mode,
    const std::string& return_mode,
    bool fast_math,
    int logical_gate_experts = 0) {
    const std::string quant_enum = (quant_mode == "w4a4_mxfp4")
        ? "kW4A4MXFP4"
        : ((quant_mode == "w8a8_mxfp8") ? "kW8A8MXFP8" : "kW4A8MXFP");
    const std::string ret_enum = (return_mode == "bf16_exact") ? "kBf16Exact" : "kInt8Group64";
    const char* prof_env = std::getenv("MEGAMOE_PROFILE_CYCLES");
    const int prof_cycles = (prof_env != nullptr and std::string(prof_env) == "1") ? 1 : 0;
    const uint32_t num_ai_cores = get_runtime_num_ai_cores();
    const int eff_gate_experts = (logical_gate_experts > 0) ? logical_gate_experts : (num_domains * num_experts);
    return fmt::format(R"(
#define DG_NUM_AI_CORES {}
#define EP16_COMPENSATED_SWIGLU {}
#define MEGAMOE_PROFILE_CYCLES {}
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(
        &deep_gemm::mega_moe::mega_moe_impl<
            {}, {}, {}, {}, {}, {}, {},
            {},
            deep_gemm::mega_moe::MoEQuantMode::{},
            deep_gemm::mega_moe::RailReturnMode::{},
            {}>);
    (void)p;
}}
)",
        num_ai_cores,
        int(!fast_math),
        prof_cycles,
        num_ranks,
        num_experts,
        num_shared_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        num_domains,
        quant_enum,
        ret_enum,
        eff_gate_experts);
}

static void precompile_2level_mega_moe(
    int num_max_tokens_per_rank,
    int num_experts,
    int num_topk,
    int hidden,
    int intermediate_hidden,
    int num_shared_experts,
    int num_domains,
    const std::string& quant_mode,
    const std::string& return_mode,
    bool fast_math,
    int logical_gate_experts = 0) {
    DJ_HOST_ASSERT(num_domains == 1 or num_domains == 2 or num_domains == 4);
    DJ_HOST_ASSERT(quant_mode == "w4a8_mxfp" or quant_mode == "w4a4_mxfp4" or quant_mode == "w8a8_mxfp8");
    DJ_HOST_ASSERT(return_mode == "int8_group64" or return_mode == "bf16_exact");
    const auto code = make_generic_2level_code(
        4u, num_experts, num_shared_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, num_domains, quant_mode, return_mode, fast_math, logical_gate_experts);
    (void)g_generic_jit->compile("mega_moe", code);
}

static void generic_2level_mega_moe(
    const torch::Tensor& y,
    const std::tuple<torch::Tensor, torch::Tensor>& l1_weights_tuple,
    const std::tuple<torch::Tensor, torch::Tensor>& l2_weights_tuple,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l1_weights_tuple_opt,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l2_weights_tuple_opt,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    int rank_idx,
    int num_max_tokens_per_rank,
    int num_experts,
    int num_topk,
    int hidden,
    int intermediate_hidden,
    int num_shared_experts,
    int num_domains,
    const std::string& quant_mode,
    const std::string& return_mode,
    std::optional<float> activation_clamp_opt,
    bool fast_math) {
    DJ_HOST_ASSERT(num_domains == 1 or num_domains == 2 or num_domains == 4);
    DJ_HOST_ASSERT(quant_mode == "w4a8_mxfp" or quant_mode == "w4a4_mxfp4" or quant_mode == "w8a8_mxfp8");
    DJ_HOST_ASSERT(return_mode == "int8_group64" or return_mode == "bf16_exact");
    const bool pack_act_fp4 = (quant_mode == "w4a4_mxfp4");
    const bool routed_is_fp8 = (quant_mode == "w8a8_mxfp8");

    const uint32_t num_ranks = static_cast<uint32_t>(sym_buffer_ptrs.size());
    DJ_HOST_ASSERT(num_ranks == 4 and rank_idx >= 0 and static_cast<uint32_t>(rank_idx) < num_ranks);
    const auto ws = make_workspace(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, num_shared_experts, pack_act_fp4);

    DJ_HOST_ASSERT(sym_buffer.dim() == 1 and sym_buffer.scalar_type() == torch::kInt8 and sym_buffer.is_contiguous());
    DJ_HOST_ASSERT(static_cast<uint64_t>(sym_buffer.nbytes()) >= ws.get_num_bytes());
    DJ_HOST_ASSERT(sym_buffer_ptrs[rank_idx] == reinterpret_cast<int64_t>(sym_buffer.data_ptr()));
    DJ_HOST_ASSERT(y.dim() == 2 and y.size(0) <= num_max_tokens_per_rank and y.size(1) == hidden);
    DJ_HOST_ASSERT(y.scalar_type() == torch::kBFloat16 and y.is_contiguous());
    DJ_HOST_ASSERT(y.device().type() == c10::DeviceType::PrivateUse1 and sym_buffer.device() == y.device());
    DJ_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == (num_shared_experts > 0) and
                   shared_l2_weights_tuple_opt.has_value() == (num_shared_experts > 0));
    const uint32_t num_ai_cores = get_runtime_num_ai_cores();
    DJ_HOST_ASSERT(g_generic_jit->device.get_num_sms() >= static_cast<int>(num_ai_cores));

    const uint32_t num_experts_per_rank = static_cast<uint32_t>(num_experts) / num_ranks;
    int32_t* stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value()) {
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt32 and
                       cumulative_local_expert_recv_stats->numel() == num_experts_per_rank and
                       cumulative_local_expert_recv_stats->is_contiguous());
        stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int32_t>();
    }

    const auto l1 = check_weights_generic(
        l1_weights_tuple, intermediate_hidden / (layout::BLOCK_N / 2), hidden, num_experts_per_rank, routed_is_fp8);
    const auto l2 = check_weights_generic(
        l2_weights_tuple, hidden / layout::BLOCK_N, intermediate_hidden, num_experts_per_rank, routed_is_fp8);
    layout::LinearWeights sh_l1{nullptr, nullptr}, sh_l2{nullptr, nullptr};
    if (num_shared_experts > 0) {
        sh_l1 = check_weights_generic(
            shared_l1_weights_tuple_opt.value(),
            ws.config.shared_intermediate_hidden / (layout::BLOCK_N / 2), hidden, 0, routed_is_fp8);
        sh_l2 = check_weights_generic(
            shared_l2_weights_tuple_opt.value(),
            hidden / layout::BLOCK_N, ws.config.shared_intermediate_hidden, 0, routed_is_fp8);
    }

    float clamp_val = activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DJ_HOST_ASSERT(clamp_val >= 0.0f);
    if (std::isfinite(clamp_val) and clamp_val <= 65504.0f) {
        clamp_val = static_cast<float>(c10::BFloat16(clamp_val));
    } else {
        clamp_val = 3.402823466e38f;
    }

    const auto code = make_generic_2level_code(
        num_ranks, num_experts, num_shared_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, num_domains, quant_mode, return_mode, fast_math);

    const auto kernel = g_generic_jit->compile("mega_moe", code);
    const auto stream = get_current_npu_stream();
    const layout::SymBuffer<> dev_sym_buf(sym_buffer_ptrs, static_cast<uint32_t>(rank_idx));
    const uint32_t num_tokens = static_cast<uint32_t>(y.size(0));
    const RailCallArgs empty_call_args{};

    g_generic_jit->launch(
        kernel,
        {.stream = stream, .num_blocks = static_cast<int>(num_ai_cores)},
        y.data_ptr(),
        stats_ptr,
        l1.data,
        l1.sf,
        l2.data,
        l2.sf,
        sh_l1.data,
        sh_l1.sf,
        sh_l2.data,
        sh_l2.sf,
        num_tokens,
        clamp_val,
        dev_sym_buf,
        empty_call_args);
}

static void launch_2level_mega_moe(
    const torch::Tensor& y,
    const std::tuple<torch::Tensor, torch::Tensor>& l1_weights_tuple,
    const std::tuple<torch::Tensor, torch::Tensor>& l2_weights_tuple,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l1_weights_tuple_opt,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l2_weights_tuple_opt,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    int rank_idx,
    int num_max_tokens_per_rank,
    int num_experts,
    int num_topk,
    int hidden,
    int intermediate_hidden,
    int num_shared_experts,
    int num_domains,
    const std::string& quant_mode,
    const std::string& return_mode,
    std::optional<float> activation_clamp_opt,
    bool fast_math,
    const torch::Tensor& x_or_q,
    const std::optional<torch::Tensor>& sf_opt,
    const std::optional<torch::Tensor>& ids_opt,
    const std::optional<torch::Tensor>& gates_opt,
    const torch::Tensor& out_tensor,
    const std::optional<torch::Tensor>& expert_table_opt,
    int table_period,
    const std::optional<torch::Tensor>& mirror_lut_opt,
    int runtime_rows,
    const std::optional<torch::Tensor>& shared_out_opt,
    const std::optional<torch::Tensor>& active_mask_opt,
    bool sublayer_active,
    const std::optional<torch::Tensor>& rms_weight_opt,
    const std::optional<torch::Tensor>& residual_in_opt,
    const std::optional<torch::Tensor>& residual_out_opt,
    const std::optional<torch::Tensor>& gate_weight_opt,
    const std::optional<torch::Tensor>& gate_bias_opt,
    const std::optional<torch::Tensor>& exit_residual_opt,
    float rms_eps,
    float routed_scaling_factor,
    uint64_t sub_flags,
    int logical_gate_experts = 0,
    const std::optional<torch::Tensor>& tp2_rs_full_x_opt = std::nullopt,
    const std::optional<torch::Tensor>& next_rms_weight_opt = std::nullopt,
    const std::optional<torch::Tensor>& next_ag_out_opt = std::nullopt,
    float next_rms_eps = 1e-5f,
    int tp2_local_rows = 0) {
    DJ_HOST_ASSERT(num_domains == 1 or num_domains == 2 or num_domains == 4);
    DJ_HOST_ASSERT(quant_mode == "w4a8_mxfp" or quant_mode == "w4a4_mxfp4" or quant_mode == "w8a8_mxfp8");
    DJ_HOST_ASSERT(return_mode == "int8_group64" or return_mode == "bf16_exact");
    const bool pack_act_fp4 = (quant_mode == "w4a4_mxfp4");
    const bool routed_is_fp8 = (quant_mode == "w8a8_mxfp8");

    const uint32_t num_ranks = static_cast<uint32_t>(sym_buffer_ptrs.size());
    DJ_HOST_ASSERT(num_ranks == 4 and rank_idx >= 0 and static_cast<uint32_t>(rank_idx) < num_ranks);
    const auto ws = make_workspace(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, num_shared_experts, pack_act_fp4);

    DJ_HOST_ASSERT(sym_buffer.dim() == 1 and sym_buffer.scalar_type() == torch::kInt8 and sym_buffer.is_contiguous());
    DJ_HOST_ASSERT(static_cast<uint64_t>(sym_buffer.nbytes()) >= ws.get_num_bytes());
    DJ_HOST_ASSERT(sym_buffer_ptrs[rank_idx] == reinterpret_cast<int64_t>(sym_buffer.data_ptr()));
    DJ_HOST_ASSERT(out_tensor.dim() == 2 and out_tensor.size(1) == hidden and
                   out_tensor.scalar_type() == torch::kBFloat16 and out_tensor.is_contiguous());
    DJ_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == (num_shared_experts > 0) and
                   shared_l2_weights_tuple_opt.has_value() == (num_shared_experts > 0));
    const uint32_t num_ai_cores = get_runtime_num_ai_cores();
    DJ_HOST_ASSERT(g_generic_jit->device.get_num_sms() >= static_cast<int>(num_ai_cores));

    const uint32_t num_experts_per_rank = static_cast<uint32_t>(num_experts) / num_ranks;
    int32_t* stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value()) {
        stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int32_t>();
    }

    const auto l1 = check_weights_generic(
        l1_weights_tuple, intermediate_hidden / (layout::BLOCK_N / 2), hidden, num_experts_per_rank, routed_is_fp8);
    const auto l2 = check_weights_generic(
        l2_weights_tuple, hidden / layout::BLOCK_N, intermediate_hidden, num_experts_per_rank, routed_is_fp8);
    layout::LinearWeights sh_l1{nullptr, nullptr}, sh_l2{nullptr, nullptr};
    if (num_shared_experts > 0) {
        sh_l1 = check_weights_generic(
            shared_l1_weights_tuple_opt.value(),
            ws.config.shared_intermediate_hidden / (layout::BLOCK_N / 2), hidden, 0, routed_is_fp8);
        sh_l2 = check_weights_generic(
            shared_l2_weights_tuple_opt.value(),
            hidden / layout::BLOCK_N, ws.config.shared_intermediate_hidden, 0, routed_is_fp8);
    }

    float clamp_val = activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DJ_HOST_ASSERT(clamp_val >= 0.0f);
    if (std::isfinite(clamp_val) and clamp_val <= 65504.0f) {
        clamp_val = static_cast<float>(c10::BFloat16(clamp_val));
    } else {
        clamp_val = 3.402823466e38f;
    }

    RailCallArgs call_args{};
    call_args.direct_magic = kRailDirectArgsMagic;
    call_args.raw_x_addr = reinterpret_cast<uint64_t>(x_or_q.data_ptr());
    call_args.raw_sf_addr = opt_tensor_ptr(sf_opt);
    call_args.ids_addr = opt_tensor_ptr(ids_opt);
    call_args.gates_addr = opt_tensor_ptr(gates_opt);
    call_args.output_addr = reinterpret_cast<uint64_t>(out_tensor.data_ptr());
    call_args.expert_table_addr = opt_tensor_ptr(expert_table_opt);
    call_args.mirror_lut_addr = opt_tensor_ptr(mirror_lut_opt);
    call_args.shared_out_addr = opt_tensor_ptr(shared_out_opt);
    call_args.active_mask_addr = opt_tensor_ptr(active_mask_opt);
    call_args.rows = static_cast<uint32_t>(runtime_rows);
    call_args.table_period = static_cast<uint32_t>(table_period);
    if (sublayer_active) {
        uint32_t eps_bits = 0u, scale_bits = 0u;
        std::memcpy(&eps_bits, &rms_eps, sizeof(uint32_t));
        std::memcpy(&scale_bits, &routed_scaling_factor, sizeof(uint32_t));
        call_args.rms_weight_addr = opt_tensor_ptr(rms_weight_opt);
        call_args.residual_in_addr = opt_tensor_ptr(residual_in_opt);
        call_args.residual_out_addr = opt_tensor_ptr(residual_out_opt);
        call_args.gate_weight_addr = opt_tensor_ptr(gate_weight_opt);
        call_args.gate_bias_addr = opt_tensor_ptr(gate_bias_opt);
        call_args.exit_residual_addr = opt_tensor_ptr(exit_residual_opt);
        call_args.packed_f32 = static_cast<uint64_t>(eps_bits) | (static_cast<uint64_t>(scale_bits) << 32);
        call_args.sub_flags = sub_flags;
        call_args.sub_magic = kRailSublayerMagic;
        call_args.tp2_rs_full_x_addr = opt_tensor_ptr(tp2_rs_full_x_opt);
        call_args.next_rms_weight_addr = opt_tensor_ptr(next_rms_weight_opt);
        call_args.next_ag_out_addr = opt_tensor_ptr(next_ag_out_opt);
        uint32_t next_eps_bits = 0u;
        std::memcpy(&next_eps_bits, &next_rms_eps, sizeof(uint32_t));
        call_args.next_rms_eps_bits = next_eps_bits;
        call_args.tp2_local_rows = static_cast<uint32_t>(tp2_local_rows > 0 ? tp2_local_rows : 0);
    }

    const auto code = make_generic_2level_code(
        num_ranks, num_experts, num_shared_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, num_domains, quant_mode, return_mode, fast_math, logical_gate_experts);

    const auto kernel = g_generic_jit->compile("mega_moe", code);
    const auto stream = get_current_npu_stream();
    const layout::SymBuffer<> dev_sym_buf(sym_buffer_ptrs, static_cast<uint32_t>(rank_idx));
    const uint32_t num_tokens = static_cast<uint32_t>(runtime_rows);

    g_generic_jit->launch(
        kernel,
        {.stream = stream, .num_blocks = static_cast<int>(num_ai_cores)},
        y.data_ptr(),
        stats_ptr,
        l1.data,
        l1.sf,
        l2.data,
        l2.sf,
        sh_l1.data,
        sh_l1.sf,
        sh_l2.data,
        sh_l2.sf,
        num_tokens,
        clamp_val,
        dev_sym_buf,
        call_args);
}

static void fp8_fp4_mega_moe_compat(
    const torch::Tensor& y,
    const std::tuple<torch::Tensor, torch::Tensor>& l1_weights_tuple,
    const std::tuple<torch::Tensor, torch::Tensor>& l2_weights_tuple,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l1_weights_tuple_opt,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l2_weights_tuple_opt,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    int rank_idx,
    int num_max_tokens_per_rank,
    int num_experts,
    int num_topk,
    int hidden,
    int intermediate_hidden,
    int num_shared_experts,
    const std::tuple<int, int, int>& recipe,
    const std::string& activation,
    std::optional<float> activation_clamp_opt,
    bool fast_math) {
    const auto [rm, rn, rk] = recipe;
    DJ_HOST_ASSERT(rm == 1 and rn == 1 and rk == 32 and activation == "swiglu");
    generic_2level_mega_moe(
        y, l1_weights_tuple, l2_weights_tuple,
        shared_l1_weights_tuple_opt, shared_l2_weights_tuple_opt,
        cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs,
        rank_idx, num_max_tokens_per_rank, num_experts, num_topk,
        hidden, intermediate_hidden, num_shared_experts,
        4, "w4a8_mxfp", "int8_group64", activation_clamp_opt, fast_math);
}

}  // namespace deep_gemm::mega_moe_generic

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace mg = deep_gemm::mega_moe_generic;
    m.attr("_mega_moe_block_n") = deep_gemm::mega_moe::layout::BLOCK_N;
    m.def("init", &mg::init_generic_jit);
    pybind11::class_<mg::SymmBuffer>(m, "SymmBuffer")
        .def(pybind11::init<uint32_t, uint32_t, const std::string&, int64_t>(),
             pybind11::arg("rank_idx"),
             pybind11::arg("num_ranks"),
             pybind11::arg("hccl_group_name"),
             pybind11::arg("num_bytes"))
        .def_readonly("buffer", &mg::SymmBuffer::buffer)
        .def_readonly("buffer_ptrs", &mg::SymmBuffer::buffer_ptrs);
    m.def("get_symm_buffer_size_for_mega_moe", &mg::get_symm_buffer_size_for_mega_moe,
          pybind11::arg("num_ranks"),
          pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"),
          pybind11::arg("num_topk"),
          pybind11::arg("hidden"),
          pybind11::arg("intermediate_hidden"),
          pybind11::arg("mma_type"),
          pybind11::arg("activation"),
          pybind11::arg("num_shared_experts") = 0);
    m.def("precompile_2level_mega_moe", &mg::precompile_2level_mega_moe,
          pybind11::arg("num_max_tokens_per_rank"),
          pybind11::arg("num_experts"),
          pybind11::arg("num_topk"),
          pybind11::arg("hidden"),
          pybind11::arg("intermediate_hidden"),
          pybind11::arg("num_shared_experts"),
          pybind11::arg("num_domains"),
          pybind11::arg("quant_mode"),
          pybind11::arg("return_mode"),
          pybind11::arg("fast_math"),
          pybind11::arg("logical_gate_experts") = 0);
    m.def("generic_2level_mega_moe", &mg::generic_2level_mega_moe,
          pybind11::arg("y"),
          pybind11::arg("l1_weights_tuple"),
          pybind11::arg("l2_weights_tuple"),
          pybind11::arg("shared_l1_weights_tuple_opt"),
          pybind11::arg("shared_l2_weights_tuple_opt"),
          pybind11::arg("cumulative_local_expert_recv_stats"),
          pybind11::arg("sym_buffer"),
          pybind11::arg("sym_buffer_ptrs"),
          pybind11::arg("rank_idx"),
          pybind11::arg("num_max_tokens_per_rank"),
          pybind11::arg("num_experts"),
          pybind11::arg("num_topk"),
          pybind11::arg("hidden"),
          pybind11::arg("intermediate_hidden"),
          pybind11::arg("num_shared_experts"),
          pybind11::arg("num_domains"),
          pybind11::arg("quant_mode"),
          pybind11::arg("return_mode"),
          pybind11::arg("activation_clamp_opt"),
          pybind11::arg("fast_math"));
    m.def("launch_2level_mega_moe", &mg::launch_2level_mega_moe,
          pybind11::arg("y"),
          pybind11::arg("l1_weights_tuple"),
          pybind11::arg("l2_weights_tuple"),
          pybind11::arg("shared_l1_weights_tuple_opt"),
          pybind11::arg("shared_l2_weights_tuple_opt"),
          pybind11::arg("cumulative_local_expert_recv_stats"),
          pybind11::arg("sym_buffer"),
          pybind11::arg("sym_buffer_ptrs"),
          pybind11::arg("rank_idx"),
          pybind11::arg("num_max_tokens_per_rank"),
          pybind11::arg("num_experts"),
          pybind11::arg("num_topk"),
          pybind11::arg("hidden"),
          pybind11::arg("intermediate_hidden"),
          pybind11::arg("num_shared_experts"),
          pybind11::arg("num_domains"),
          pybind11::arg("quant_mode"),
          pybind11::arg("return_mode"),
          pybind11::arg("activation_clamp_opt"),
          pybind11::arg("fast_math"),
          pybind11::arg("x_or_q"),
          pybind11::arg("sf_opt"),
          pybind11::arg("ids_opt"),
          pybind11::arg("gates_opt"),
          pybind11::arg("out_tensor"),
          pybind11::arg("expert_table_opt"),
          pybind11::arg("table_period"),
          pybind11::arg("mirror_lut_opt"),
          pybind11::arg("runtime_rows"),
          pybind11::arg("shared_out_opt"),
          pybind11::arg("active_mask_opt"),
          pybind11::arg("sublayer_active"),
          pybind11::arg("rms_weight_opt"),
          pybind11::arg("residual_in_opt"),
          pybind11::arg("residual_out_opt"),
          pybind11::arg("gate_weight_opt"),
          pybind11::arg("gate_bias_opt"),
          pybind11::arg("exit_residual_opt"),
          pybind11::arg("rms_eps"),
          pybind11::arg("routed_scaling_factor"),
          pybind11::arg("sub_flags"),
          pybind11::arg("logical_gate_experts") = 0,
          pybind11::arg("tp2_rs_full_x_opt") = std::nullopt,
          pybind11::arg("next_rms_weight_opt") = std::nullopt,
          pybind11::arg("next_ag_out_opt") = std::nullopt,
          pybind11::arg("next_rms_eps") = 1e-5f,
          pybind11::arg("tp2_local_rows") = 0);
    m.def("fp8_fp4_mega_moe", &mg::fp8_fp4_mega_moe_compat);
}
