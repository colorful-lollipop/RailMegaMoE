#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include <deep_jit/backend/ascend/backend.hpp>
#include <deep_jit/runtime/runtime.hpp>
#include <deep_jit/utils/lazy.hpp>

namespace deep_gemm {

using AscendJIT = deep_jit::Runtime<deep_jit::Ascend>;

aclrtStream get_current_npu_stream();

}  // namespace deep_gemm
