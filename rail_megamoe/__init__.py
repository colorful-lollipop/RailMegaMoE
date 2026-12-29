"""RailMegaMoE: Single-kernel MegaMoE and sublayer fusion library for Ascend 950PR NPUs."""

from __future__ import annotations

__version__ = "0.1.0"

from .runtime import (
    RailAsync2LevelBuffer,
    SharedRailWorkspace,
    compute_kernel_revision,
    get_kernel_revision,
    get_native_backend,
    get_package_root,
    pack_w4a4_routed_weights,
    pack_w4a8_routed_weights,
    pack_w8a8_routed_weights,
    pack_w8a8_shared_weights,
)

try:
    from .ops import (
        MegaMoESublayer,
        RailMegaMoESublayer,
        RegisteredSublayer,
        clear_registries,
        register_next_layernorm,
        register_sublayer,
    )
except Exception:
    # Allow importing pure-Python metadata / revision helpers in environments without torch installed.
    RailMegaMoESublayer = None  # type: ignore[assignment,misc]
    MegaMoESublayer = None  # type: ignore[assignment,misc]
    RegisteredSublayer = None  # type: ignore[assignment,misc]
    clear_registries = None  # type: ignore[assignment]
    register_next_layernorm = None  # type: ignore[assignment]
    register_sublayer = None  # type: ignore[assignment]

__all__ = [
    "__version__",
    "MegaMoESublayer",
    "RailMegaMoESublayer",
    "RailAsync2LevelBuffer",
    "RegisteredSublayer",
    "SharedRailWorkspace",
    "clear_registries",
    "compute_kernel_revision",
    "get_kernel_revision",
    "get_native_backend",
    "get_package_root",
    "pack_w4a4_routed_weights",
    "pack_w4a8_routed_weights",
    "pack_w8a8_routed_weights",
    "pack_w8a8_shared_weights",
    "register_next_layernorm",
    "register_sublayer",
]
