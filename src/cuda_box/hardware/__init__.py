# SPDX-License-Identifier: Apache-2.0
"""Verified NVIDIA Hopper & Blackwell hardware profiles and 8-slot MIG solver."""

from __future__ import annotations

from cuda_box.hardware.mig import (
    MigProfileSpec,
    MigSliceRequest,
    MigSolveResult,
    solve_mig_placement,
)
from cuda_box.hardware.profiles import (
    HARDWARE_PROFILES,
    HardwareProfile,
    get_hardware_profile,
    resolve_sku,
)

__all__ = [
    "HARDWARE_PROFILES",
    "HardwareProfile",
    "MigProfileSpec",
    "MigSliceRequest",
    "MigSolveResult",
    "get_hardware_profile",
    "resolve_sku",
    "solve_mig_placement",
]
