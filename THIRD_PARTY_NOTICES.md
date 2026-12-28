# Third-Party Notices

`RailMegaMoE` builds upon the following open-source projects under permissive MIT licenses:

1. **DeepGEMM-Ascend** (`https://github.com/deepseek-ai/DeepGEMM-Ascend`)
   - License: MIT License (`Copyright (c) 2026 DeepSeek`)
   - Used for foundational Ascend 950PR (`dav-3510`) Cube/Vector tile pointer abstractions, `HCCLSymmetricBuffer` 4-rank `UB_MEM` allocation, and base intra-island `MegaMoE` workspace primitives (`rail_megamoe/include/deep_gemm/` and `csrc/backends/hccl.hpp`).

2. **DeepJIT** (`https://github.com/deepseek-ai/DeepJIT`)
   - License: MIT License (`Copyright (c) 2026 DeepSeek`)
   - Included under `third-party/deep-jit/include/` for header-only C++20 runtime Bisheng compilation, FNV-1a dependency hashing, disk/memory kernel caching, and AscendCL kernel launch.

3. **magic_enum** (`https://github.com/Neargye/magic_enum`)
   - License: MIT License (`Copyright (c) 2019 - 2024 Daniil Goncharov`)
   - Included under `third-party/magic_enum/include/` (`third-party/magic_enum/LICENSE`).
