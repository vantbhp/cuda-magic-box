# SPDX-License-Identifier: Apache-2.0
"""Exact 8-slot NVIDIA Hopper/Blackwell MIG hardware placement solver (RT-05).

Hardware geometry for H100 / H100 NVL / H200 / B200 / B300:
  - 8 memory slices (slots 0..7)
  - 7 compute slices (slots 0..6; Half-0 = {0,1,2,3} has 4 compute + 4 memory;
    Half-1 = {4,5,6,7} has 3 compute + 4 memory; slot 7 is memory-only).

Legal placement rules:
  - 7g     : width=8, valid starts=(0,)          [7 compute, 8 memory]
  - 4g     : width=4, valid starts=(0,)          [4 compute, 4 memory, Half-0 ONLY]
  - 3g     : width=4, valid starts=(0, 4)        [3 compute, 4 memory]
  - 2g     : width=2, valid starts=(0, 2, 4)     [2 compute, 2 memory, max 3]
  - 1g_2x  : width=2, valid starts=(0, 2, 4, 6)  [1 compute, 2 memory, max 4]
  - 1g     : width=1, valid starts=(0..6)        [1 compute, 1 memory, max 7]

The solver uses exact backtracking bitmask placement (never greedy lowest-start)
so layouts like `3g + 2g + 2x1g` and `3g + 4x1g` place `3g` on Half-1 (start=4)
and emit `nvidia-smi mig -cgi ... -C` sorted strictly by ascending placement_start.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from cuda_box.planner.schema import MigPlacement, StrictModel

ProfileClass = Literal["1g", "1g_2x", "2g", "3g", "4g", "7g"]

VALID_STARTS_BY_CLASS: dict[ProfileClass, tuple[int, ...]] = {
    "7g": (0,),
    "4g": (0,),
    "3g": (0, 4),
    "2g": (0, 2, 4),
    "1g_2x": (0, 2, 4, 6),
    "1g": (0, 1, 2, 3, 4, 5, 6),
}

SLOT_WIDTH_BY_CLASS: dict[ProfileClass, int] = {
    "7g": 8,
    "4g": 4,
    "3g": 4,
    "2g": 2,
    "1g_2x": 2,
    "1g": 1,
}

MAX_MPS_CLIENTS_BY_COMPUTE: dict[int, int] = {
    1: 6,
    2: 12,
    3: 18,
    4: 24,
    7: 48,
}


class MigProfileSpec(StrictModel):
    """Frozen architectural specification of one NVIDIA MIG GPU Instance profile."""

    name: str
    profile_class: ProfileClass
    compute_slices: Literal[1, 2, 3, 4, 7]
    memory_slices: Literal[1, 2, 4, 8]
    usable_hbm_gib: float
    max_mps_clients: int
    valid_starts: tuple[int, ...]

    @property
    def slot_width(self) -> int:
        return SLOT_WIDTH_BY_CLASS[self.profile_class]


class MigSliceRequest(StrictModel):
    """Single MIG slice placement request on one physical GPU."""

    slice_id: str
    profile_name: str
    preferred_start: int | None = None


class MigSolveResult(StrictModel):
    """Exact result of 8-slot MIG hardware placement solving."""

    valid: bool
    placements: tuple[MigPlacement, ...] = ()
    cgi_profiles_ordered: tuple[str, ...] = ()
    total_compute_slices: int = 0
    total_memory_slices: int = 0
    error: str | None = None


def _slot_mask(start: int, width: int) -> int:
    """Return 8-bit occupancy mask covering memory slots [start, start + width)."""
    return ((1 << width) - 1) << start


def solve_mig_placement(
    sku_profiles: Mapping[str, MigProfileSpec],
    requests: Sequence[MigSliceRequest],
) -> MigSolveResult:
    """Solve exact non-overlapping 8-slot MIG placement via backtracking.

    Returns placements sorted strictly by ascending `placement_start` so
    `nvidia-smi mig -cgi <profiles> -C` creates instances left-to-right
    without Half-0 fragmentation.
    """
    if not requests:
        return MigSolveResult(valid=True)

    resolved: list[tuple[MigSliceRequest, MigProfileSpec]] = []
    total_compute = 0
    total_memory = 0
    seen_slice_ids: set[str] = set()

    for req in requests:
        if req.slice_id in seen_slice_ids:
            return MigSolveResult(
                valid=False,
                error=f"Duplicate MIG slice_id {req.slice_id!r} on the same GPU.",
            )
        seen_slice_ids.add(req.slice_id)

        spec = sku_profiles.get(req.profile_name)
        if spec is None:
            valid_names = ", ".join(sorted(sku_profiles.keys()))
            return MigSolveResult(
                valid=False,
                error=(
                    f"Unsupported MIG profile {req.profile_name!r} for slice {req.slice_id!r}; "
                    f"supported profiles: [{valid_names}]."
                ),
            )
        if req.preferred_start is not None and req.preferred_start not in spec.valid_starts:
            return MigSolveResult(
                valid=False,
                error=(
                    f"MIG profile {spec.name!r} (slice {req.slice_id!r}) cannot start at slot "
                    f"{req.preferred_start}; valid hardware starts: {spec.valid_starts}."
                ),
            )
        resolved.append((req, spec))
        total_compute += spec.compute_slices
        total_memory += spec.memory_slices

    if total_compute > 7:
        return MigSolveResult(
            valid=False,
            total_compute_slices=total_compute,
            total_memory_slices=total_memory,
            error=(
                f"MIG compute slice overflow: requested {total_compute}/7 compute slices "
                f"(memory {total_memory}/8)."
            ),
        )
    if total_memory > 8:
        return MigSolveResult(
            valid=False,
            total_compute_slices=total_compute,
            total_memory_slices=total_memory,
            error=(
                f"MIG memory slice overflow: requested {total_memory}/8 memory slices "
                f"(compute {total_compute}/7); e.g. 3g+3g+1g requires 9/8 memory slices."
            ),
        )

    # Order most-constrained slices first for fast deterministic backtracking:
    # pinned starts first, then largest slot_width, then largest compute_slices.
    ordered_items = sorted(
        resolved,
        key=lambda item: (
            0 if item[0].preferred_start is not None else 1,
            -item[1].slot_width,
            -item[1].compute_slices,
            item[0].slice_id,
        ),
    )

    chosen: list[MigPlacement] = []

    def _backtrack(idx: int, used_mask: int) -> bool:
        if idx == len(ordered_items):
            return True
        req, spec = ordered_items[idx]
        candidate_starts = (
            (req.preferred_start,) if req.preferred_start is not None else spec.valid_starts
        )
        width = spec.slot_width
        for start in candidate_starts:
            mask = _slot_mask(start, width)
            if (used_mask & mask) != 0:
                continue
            chosen.append(
                MigPlacement(
                    slice_id=req.slice_id,
                    profile_name=spec.name,
                    compute_slices=spec.compute_slices,
                    memory_slices=spec.memory_slices,
                    placement_start=start,
                    slot_width=width,
                    usable_hbm_gib=spec.usable_hbm_gib,
                    max_mps_clients=spec.max_mps_clients,
                )
            )
            if _backtrack(idx + 1, used_mask | mask):
                return True
            chosen.pop()
        return False

    if not _backtrack(0, 0):
        req_desc = "+".join(req.profile_name for req in requests)
        return MigSolveResult(
            valid=False,
            total_compute_slices=total_compute,
            total_memory_slices=total_memory,
            error=(
                f"No valid 8-slot MIG hardware placement exists for [{req_desc}] "
                f"(compute {total_compute}/7, memory {total_memory}/8)."
            ),
        )

    placements_sorted = tuple(sorted(chosen, key=lambda p: (p.placement_start, p.slice_id)))
    cgi_ordered = tuple(p.profile_name for p in placements_sorted)
    return MigSolveResult(
        valid=True,
        placements=placements_sorted,
        cgi_profiles_ordered=cgi_ordered,
        total_compute_slices=total_compute,
        total_memory_slices=total_memory,
        error=None,
    )
