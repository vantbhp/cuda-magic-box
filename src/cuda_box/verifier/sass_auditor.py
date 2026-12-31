# SPDX-License-Identifier: Apache-2.0
"""Static PTX/SASS binary auditor for NVIDIA Hopper & Blackwell (Gate 1, RT-06).

Implements the five canonical Gate-1 verification rules (SASS-01 through SASS-05):
  - SASS-01: Target architecture (sm_90a / sm_100a / sm_103a), Warp32, non-empty SASS.
  - SASS-02: Zero local-memory spills (stack_frame == spill_stores == spill_loads ==
             lmem == 0 and STL == LDL == 0).
  - SASS-03: Register budget (<= max_regs, default 128) and theoretical occupancy floor
             (>= min_occupancy, default 25.0%) using the exact Hopper/Blackwell
             4-subpartition register-file allocation formula.
  - SASS-04: Static shared memory budget (<= 49152 B default, <= 232448 B arch cap).
  - SASS-05: 128-bit vectorized global loads (^LDG(?:\\.[A-Z0-9]+)*\\.128\\b >= 1 unless
             --allow-no-vec) AND zero generic LD/ST instructions.
"""

from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field

from cuda_box.hardware.profiles import HARDWARE_PROFILES, HardwareProfile
from cuda_box.planner.schema import Severity, SmArch, StrictModel

# ---------------------------------------------------------------------------
# Locked Pydantic v2 Contracts (Red-Team §2.4)
# ---------------------------------------------------------------------------


class OpcodeStats(StrictModel):
    """Per-kernel SASS opcode histogram produced by the token-based parser."""

    total_instructions: int = 0
    ldg_128_ops: int = 0
    stg_128_ops: int = 0
    ldg_other_ops: int = 0
    stg_other_ops: int = 0
    ldgsts_ops: int = 0
    generic_ld_ops: int = 0
    generic_st_ops: int = 0
    stl_ops: int = 0
    ldl_ops: int = 0
    bar_sync_ops: int = 0
    shfl_ops: int = 0
    fp4_cvt_ops: int = 0
    ffma_ops: int = 0


class SassRuleResult(StrictModel):
    """Evaluation result of one canonical Gate-1 SASS rule (SASS-01..SASS-05)."""

    rule_id: str
    name: str
    passed: bool
    severity: Severity
    message: str
    observed: dict[str, int | float | str | bool] = Field(default_factory=dict)
    threshold: dict[str, int | float | str | bool] = Field(default_factory=dict)


class KernelSassAudit(StrictModel):
    """Complete static resource, occupancy, opcode, and rule audit for one CUDA kernel."""

    kernel_name: str
    sm_arch: SmArch
    registers_per_thread: int
    stack_frame_bytes: int
    spill_store_bytes: int
    spill_load_bytes: int
    lmem_bytes: int
    static_smem_bytes: int
    dynamic_smem_bytes: int = 0
    cmem_bytes: int = 0
    barriers: int = 0
    block_size: int = 256
    regs_per_warp: int
    active_warps_per_sm: int
    max_warps_per_sm: int = 64
    theoretical_occupancy_pct: float
    opcodes: OpcodeStats
    rules: tuple[SassRuleResult, ...]
    passed: bool


class CubinAuditReport(StrictModel):
    """Top-level Gate-1 audit report for one compiled .cubin artifact."""

    cubin_path: str
    sm_arch: SmArch
    ptxas_log_path: str | None = None
    sass_path: str | None = None
    resource_source: Literal["ptxas_log", "cuobjdump_res_usage", "none"]
    max_regs_threshold: int
    min_occupancy_pct_threshold: float
    max_static_smem_bytes: int
    allow_no_vec: bool
    block_size: int
    kernels: tuple[KernelSassAudit, ...]
    passed: bool
    failed_rules: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Internal Mutable Accumulators & Regex Definitions
# ---------------------------------------------------------------------------


@dataclass
class PtxasKernelStats:
    """Parsed register, stack, spill, SMEM, LMEM, CMEM, and barrier stats for one kernel."""

    kernel_name: str
    sm_arch: str | None = None
    registers_per_thread: int = 0
    stack_frame_bytes: int = 0
    spill_store_bytes: int = 0
    spill_load_bytes: int = 0
    lmem_bytes: int = 0
    static_smem_bytes: int = 0
    cmem_bytes: int = 0
    barriers: int = 0


# SASS comment / control-code / predicate strippers
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/")
_CTRL_CODE_PREFIX_RE = re.compile(r"^(?:\[[^\]]*\]\s*)+")
_BRACE_PREFIX_RE = re.compile(r"^[{}]\s*")
_PREDICATE_PREFIX_RE = re.compile(r"^@!?(?:U?P\d+|U?PT)\s+")
_LABEL_LINE_RE = re.compile(r"^[.\w$]+:$")

# SASS section headers
_SASS_ARCH_RE = re.compile(r"\b(?:code\s+for|arch\s*=)\s*(sm_[0-9]+[a-z]?)\b", re.IGNORECASE)
_SASS_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)")

# SASS opcode matchers (applied to isolated uppercase mnemonic token)
_LDG_128_RE = re.compile(r"^LDG(?:\.[A-Z0-9_]+)*\.128\b")
_STG_128_RE = re.compile(r"^STG(?:\.[A-Z0-9_]+)*\.128\b")
_LDG_ANY_RE = re.compile(r"^LDG(?:\.[A-Z0-9_]+)*$")
_STG_ANY_RE = re.compile(r"^STG(?:\.[A-Z0-9_]+)*$")
_LDGSTS_RE = re.compile(r"^LDGSTS(?:\.[A-Z0-9_]+)*$")
_GENERIC_LD_RE = re.compile(r"^LD(?:\.[A-Z0-9_]+)*$")
_GENERIC_ST_RE = re.compile(r"^ST(?:\.[A-Z0-9_]+)*$")
_STL_RE = re.compile(r"^STL(?:\.[A-Z0-9_]+)*$")
_LDL_RE = re.compile(r"^LDL(?:\.[A-Z0-9_]+)*$")
_BAR_SYNC_RE = re.compile(r"^BAR\.SYNC(?:\.[A-Z0-9_]+)*$")
_SHFL_RE = re.compile(r"^SHFL(?:\.[A-Z0-9_]+)*$")
_FFMA_RE = re.compile(r"^FFMA(?:\.[A-Z0-9_]+)*$")
_FP4_CVT_RE = re.compile(r"^(?:[A-Z0-9_]+\.)*(?:E2M1|FP4)(?:\.[A-Z0-9_]+)*$|E2M1")

# Metadata prefixes that are NOT SASS instructions
_NON_INSTR_PREFIXES = (
    ".",
    "FATBIN",
    "CODE",
    "FUNCTION",
    "HEADERFLAGS",
    "ARCH",
    "IDENT",
    "ELF",
    "PTX",
)

# ptxas --verbose regexes
_PTXAS_ENTRY_RE = re.compile(
    r"Compiling\s+entry\s+function\s+'([^']+)'\s+for\s+'([^']+)'", re.IGNORECASE
)
_PTXAS_FUNC_PROPS_RE = re.compile(r"Function\s+properties\s+for\s+(\S+)", re.IGNORECASE)
_PTXAS_STACK_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads",
    re.IGNORECASE,
)
_PTXAS_USED_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers\b", re.IGNORECASE)
_PTXAS_BARRIERS_RE = re.compile(r"used\s+(\d+)\s+barriers?\b", re.IGNORECASE)
_PTXAS_SMEM_RE = re.compile(r"(\d+)(?:\+(\d+))?\s+bytes\s+smem\b", re.IGNORECASE)
_PTXAS_LMEM_RE = re.compile(r"(\d+)\s+bytes\s+lmem\b", re.IGNORECASE)
_PTXAS_CMEM_RE = re.compile(r"(\d+)\s+bytes\s+cmem\[\d+\]", re.IGNORECASE)

# cuobjdump -res-usage regexes
_RES_FUNC_RE = re.compile(r"^\s*Function\s+([^:\s]+)\s*:")
_RES_REG_RE = re.compile(r"\bREG:(\d+)\b")
_RES_STACK_RE = re.compile(r"\bSTACK:(\d+)\b")
_RES_SHARED_RE = re.compile(r"\bSHARED:(\d+)\b")
_RES_LOCAL_RE = re.compile(r"\bLOCAL:(\d+)\b")
_RES_CONST_RE = re.compile(r"\bCONSTANT\[\d+\]:(\d+)\b")


# ---------------------------------------------------------------------------
# Hardware Profile Lookup & Occupancy Math
# ---------------------------------------------------------------------------


def get_profile_for_arch(sm_arch: SmArch) -> HardwareProfile:
    """Return a representative verified HardwareProfile for the given SM architecture."""
    for profile in HARDWARE_PROFILES.values():
        if profile.sm_arch == sm_arch:
            return profile
    raise ValueError(f"Unsupported SM architecture: {sm_arch}")


def compute_hopper_blackwell_occupancy(
    registers_per_thread: int,
    static_smem_bytes: int,
    block_size: int = 256,
    sm_arch: SmArch = SmArch.SM_100A,
) -> tuple[int, int, int, float]:
    """Compute theoretical SM occupancy on Hopper/Blackwell (4 subpartitions/SM).

    Formula:
      - regs_per_warp = ceil(regs / 8) * 256
      - regs_per_subpartition = 16384 (4 subpartitions * 16384 = 65536 regs/SM)
      - max_warps_by_regs = 4 * min(16, 16384 // regs_per_warp)
      - active_ctas = min(max_ctas_per_sm, max_ctas_by_threads, max_ctas_by_regs, max_ctas_by_smem)
      - active_warps = active_ctas * ceil(block_size / 32)
      - occupancy_pct = round(100.0 * active_warps / 64, 2)

    Returns:
        (regs_per_warp, active_warps_per_sm, max_warps_per_sm, theoretical_occupancy_pct)
    """
    profile = get_profile_for_arch(sm_arch)
    warp_size = profile.warp_size
    max_warps_per_sm = profile.max_warps_per_sm
    max_ctas_per_sm = profile.max_ctas_per_sm
    regs_per_subpartition = profile.regs_per_sm // 4
    max_warps_per_subp = max_warps_per_sm // 4
    granule = profile.reg_alloc_granule_per_warp

    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    warps_per_block = math.ceil(block_size / warp_size)
    if registers_per_thread <= 0:
        regs_per_warp = granule
        max_warps_by_regs = max_warps_per_sm
    else:
        regs_per_warp = math.ceil(registers_per_thread / 8) * granule
        warps_per_subp = min(max_warps_per_subp, regs_per_subpartition // regs_per_warp)
        max_warps_by_regs = 4 * warps_per_subp

    max_ctas_by_regs = max_warps_by_regs // warps_per_block
    max_ctas_by_threads = max_warps_per_sm // warps_per_block

    if static_smem_bytes <= 0:
        max_ctas_by_smem = max_ctas_per_sm
    elif static_smem_bytes > profile.max_smem_bytes_per_sm:
        max_ctas_by_smem = 0
    else:
        smem_granule = profile.smem_alloc_granule_bytes
        aligned_smem = math.ceil(static_smem_bytes / smem_granule) * smem_granule
        max_ctas_by_smem = profile.max_smem_bytes_per_sm // aligned_smem

    active_ctas = min(max_ctas_per_sm, max_ctas_by_threads, max_ctas_by_regs, max_ctas_by_smem)
    active_warps = active_ctas * warps_per_block
    occupancy_pct = round((float(active_warps) / float(max_warps_per_sm)) * 100.0, 2)
    return regs_per_warp, active_warps, max_warps_per_sm, occupancy_pct


# ---------------------------------------------------------------------------
# Parsers: ptxas --verbose, cuobjdump -res-usage, and Token-Based SASS
# ---------------------------------------------------------------------------


def parse_ptxas_log(
    text: str,
    target_arch: SmArch | None = None,
) -> dict[str, PtxasKernelStats]:
    """Parse `nvcc -Xptxas=-v` output into per-entry-kernel resource metrics.

    Properly handles:
      - `X+Y bytes smem` (summed as total static SMEM = X + Y)
      - `used B barriers`
      - `L bytes lmem`
      - `C bytes cmem[bank]`
      - Helper `Function properties` lines inside an entry's compilation block
        (their stack/spill bytes are summed into the enclosing entry kernel so
        helper spills can never bypass SASS-02).
    """
    results: dict[str, PtxasKernelStats] = {}
    current: PtxasKernelStats | None = None
    active_in_target_arch = True
    pending_func_props = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m_entry = _PTXAS_ENTRY_RE.search(line)
        if m_entry is not None:
            entry_name = m_entry.group(1)
            entry_arch = m_entry.group(2).lower()
            pending_func_props = False
            if target_arch is not None and entry_arch != target_arch.value:
                current = None
                active_in_target_arch = False
                continue
            active_in_target_arch = True
            current = results.get(entry_name)
            if current is None:
                current = PtxasKernelStats(kernel_name=entry_name, sm_arch=entry_arch)
                results[entry_name] = current
            continue

        if not active_in_target_arch or current is None:
            continue

        if _PTXAS_FUNC_PROPS_RE.search(line) is not None:
            pending_func_props = True
            continue

        m_stack = _PTXAS_STACK_SPILL_RE.search(line)
        if m_stack is not None:
            current.stack_frame_bytes += int(m_stack.group(1))
            current.spill_store_bytes += int(m_stack.group(2))
            current.spill_load_bytes += int(m_stack.group(3))
            pending_func_props = False
            continue

        if pending_func_props and "stack frame" not in line.lower():
            pending_func_props = False

        m_regs = _PTXAS_USED_REGS_RE.search(line)
        if m_regs is not None:
            current.registers_per_thread = max(current.registers_per_thread, int(m_regs.group(1)))

        m_bar = _PTXAS_BARRIERS_RE.search(line)
        if m_bar is not None:
            current.barriers = max(current.barriers, int(m_bar.group(1)))

        m_smem = _PTXAS_SMEM_RE.search(line)
        if m_smem is not None:
            smem_lo = int(m_smem.group(1))
            smem_hi = int(m_smem.group(2)) if m_smem.group(2) is not None else 0
            current.static_smem_bytes = max(current.static_smem_bytes, smem_lo + smem_hi)

        m_lmem = _PTXAS_LMEM_RE.search(line)
        if m_lmem is not None:
            current.lmem_bytes = max(current.lmem_bytes, int(m_lmem.group(1)))

        cmem_matches = _PTXAS_CMEM_RE.findall(line)
        if cmem_matches:
            current.cmem_bytes += sum(int(val) for val in cmem_matches)

    return results


def parse_cuobjdump_res_usage(text: str) -> dict[str, PtxasKernelStats]:
    """Parse `cuobjdump -res-usage <cubin>` fallback output into per-kernel stats."""
    results: dict[str, PtxasKernelStats] = {}
    current: PtxasKernelStats | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m_func = _RES_FUNC_RE.match(line)
        if m_func is not None:
            name = m_func.group(1)
            current = PtxasKernelStats(kernel_name=name)
            results[name] = current
            continue

        if current is None:
            continue

        m_reg = _RES_REG_RE.search(line)
        if m_reg is not None:
            current.registers_per_thread = int(m_reg.group(1))
        m_stack = _RES_STACK_RE.search(line)
        if m_stack is not None:
            current.stack_frame_bytes = int(m_stack.group(1))
        m_shared = _RES_SHARED_RE.search(line)
        if m_shared is not None:
            current.static_smem_bytes = int(m_shared.group(1))
        m_local = _RES_LOCAL_RE.search(line)
        if m_local is not None:
            current.lmem_bytes = int(m_local.group(1))
        consts = _RES_CONST_RE.findall(line)
        if consts:
            current.cmem_bytes += sum(int(c) for c in consts)

    return results


def _extract_opcode_token(raw_line: str) -> str | None:
    """Strip /*addr*/, hex comments, control codes [...], and predicates @!?U?P\\d+."""
    cleaned = _BLOCK_COMMENT_RE.sub(" ", raw_line).strip()
    if not cleaned:
        return None
    if cleaned.startswith(".") or cleaned.startswith("//") or cleaned.startswith("#"):
        return None
    if set(cleaned) <= {".", "-", "=", ";"}:
        return None
    if _LABEL_LINE_RE.match(cleaned):
        return None

    # Strip leading control codes, braces, and predicates in a short deterministic pass.
    for _ in range(4):
        prev = cleaned
        cleaned = _CTRL_CODE_PREFIX_RE.sub("", cleaned).lstrip()
        cleaned = _BRACE_PREFIX_RE.sub("", cleaned).lstrip()
        cleaned = _PREDICATE_PREFIX_RE.sub("", cleaned).lstrip()
        if cleaned == prev:
            break

    if not cleaned:
        return None

    first = cleaned.split(maxsplit=1)[0].rstrip(";").upper()
    if not first or not first[0].isalpha():
        return None
    if any(first == pfx or first.startswith(f"{pfx}:") for pfx in _NON_INSTR_PREFIXES):
        return None
    return first


def parse_sass(text: str) -> tuple[str | None, dict[str, OpcodeStats]]:
    """Parse `cuobjdump -sass` text into (detected_arch, {kernel_name: OpcodeStats})."""
    detected_arch: str | None = None
    counts_by_kernel: dict[str, dict[str, int]] = {}
    current_kernel: str | None = None

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue

        m_arch = _SASS_ARCH_RE.search(stripped)
        if m_arch is not None:
            detected_arch = m_arch.group(1).lower()
            continue

        m_func = _SASS_FUNC_RE.match(raw_line)
        if m_func is not None:
            current_kernel = m_func.group(1)
            counts_by_kernel.setdefault(
                current_kernel,
                {
                    "total_instructions": 0,
                    "ldg_128_ops": 0,
                    "stg_128_ops": 0,
                    "ldg_other_ops": 0,
                    "stg_other_ops": 0,
                    "ldgsts_ops": 0,
                    "generic_ld_ops": 0,
                    "generic_st_ops": 0,
                    "stl_ops": 0,
                    "ldl_ops": 0,
                    "bar_sync_ops": 0,
                    "shfl_ops": 0,
                    "fp4_cvt_ops": 0,
                    "ffma_ops": 0,
                },
            )
            continue

        if current_kernel is None:
            continue

        opcode = _extract_opcode_token(raw_line)
        if opcode is None:
            continue

        c = counts_by_kernel[current_kernel]
        c["total_instructions"] += 1

        if _LDGSTS_RE.match(opcode) is not None:
            c["ldgsts_ops"] += 1
        elif _LDG_128_RE.match(opcode) is not None:
            c["ldg_128_ops"] += 1
        elif _LDG_ANY_RE.match(opcode) is not None:
            c["ldg_other_ops"] += 1
        elif _STG_128_RE.match(opcode) is not None:
            c["stg_128_ops"] += 1
        elif _STG_ANY_RE.match(opcode) is not None:
            c["stg_other_ops"] += 1
        elif _STL_RE.match(opcode) is not None:
            c["stl_ops"] += 1
        elif _LDL_RE.match(opcode) is not None:
            c["ldl_ops"] += 1
        elif _GENERIC_LD_RE.match(opcode) is not None:
            c["generic_ld_ops"] += 1
        elif _GENERIC_ST_RE.match(opcode) is not None:
            c["generic_st_ops"] += 1

        if _BAR_SYNC_RE.match(opcode) is not None:
            c["bar_sync_ops"] += 1
        if _SHFL_RE.match(opcode) is not None:
            c["shfl_ops"] += 1
        if _FFMA_RE.match(opcode) is not None:
            c["ffma_ops"] += 1
        if _FP4_CVT_RE.search(opcode) is not None:
            c["fp4_cvt_ops"] += 1

    stats_by_kernel = {name: OpcodeStats(**counts) for name, counts in counts_by_kernel.items()}
    return detected_arch, stats_by_kernel


# ---------------------------------------------------------------------------
# Rule Evaluation (SASS-01 .. SASS-05)
# ---------------------------------------------------------------------------


def audit_kernel(
    *,
    kernel_name: str,
    sm_arch: SmArch,
    opcodes: OpcodeStats,
    resources: PtxasKernelStats | None,
    detected_sass_arch: str | None = None,
    resource_source: Literal["ptxas_log", "cuobjdump_res_usage", "none"] = "ptxas_log",
    max_regs: int = 128,
    min_occupancy: float = 25.0,
    max_static_smem: int = 49152,
    allow_no_vec: bool = False,
    block_size: int = 256,
) -> KernelSassAudit:
    """Evaluate all 5 Gate-1 SASS rules for a single compiled CUDA kernel."""
    profile = get_profile_for_arch(sm_arch)
    res = resources or PtxasKernelStats(kernel_name=kernel_name, sm_arch=sm_arch.value)

    regs_per_warp, active_warps, max_warps, occupancy_pct = compute_hopper_blackwell_occupancy(
        registers_per_thread=res.registers_per_thread,
        static_smem_bytes=res.static_smem_bytes,
        block_size=block_size,
        sm_arch=sm_arch,
    )

    # SASS-01: Target Arch & Warp32 & non-empty instructions
    arch_matches = detected_sass_arch is None or detected_sass_arch == sm_arch.value
    s01_pass = arch_matches and profile.warp_size == 32 and opcodes.total_instructions > 0
    s01_msg = (
        f"Verified {sm_arch.value} (Warp32, {opcodes.total_instructions} SASS instructions)."
        if s01_pass
        else (
            f"Target arch/disassembly failure: expected {sm_arch.value}, "
            f"detected={detected_sass_arch!r}, instructions={opcodes.total_instructions}."
        )
    )
    rule_01 = SassRuleResult(
        rule_id="SASS-01",
        name="Target Arch & Warp32 Integrity",
        passed=s01_pass,
        severity=Severity.INFO if s01_pass else Severity.ERROR,
        message=s01_msg,
        observed={
            "target_arch": sm_arch.value,
            "detected_sass_arch": detected_sass_arch or sm_arch.value,
            "warp_size": profile.warp_size,
            "total_instructions": opcodes.total_instructions,
        },
        threshold={
            "expected_arch": sm_arch.value,
            "warp_size": 32,
            "min_instructions": 1,
        },
    )

    # SASS-02: Zero Spills (RT-06)
    s02_pass = (
        res.stack_frame_bytes == 0
        and res.spill_store_bytes == 0
        and res.spill_load_bytes == 0
        and res.lmem_bytes == 0
        and opcodes.stl_ops == 0
        and opcodes.ldl_ops == 0
    )
    s02_msg = (
        "Zero local-memory spills (stack=0, spill_stores=0, spill_loads=0, lmem=0, STL=0, LDL=0)."
        if s02_pass
        else (
            f"Local-memory spill detected: stack_frame={res.stack_frame_bytes}B, "
            f"spill_stores={res.spill_store_bytes}B, spill_loads={res.spill_load_bytes}B, "
            f"lmem={res.lmem_bytes}B, STL={opcodes.stl_ops}, LDL={opcodes.ldl_ops}."
        )
    )
    rule_02 = SassRuleResult(
        rule_id="SASS-02",
        name="Zero Local-Memory Spills",
        passed=s02_pass,
        severity=Severity.INFO if s02_pass else Severity.ERROR,
        message=s02_msg,
        observed={
            "stack_frame_bytes": res.stack_frame_bytes,
            "spill_store_bytes": res.spill_store_bytes,
            "spill_load_bytes": res.spill_load_bytes,
            "lmem_bytes": res.lmem_bytes,
            "stl_ops": opcodes.stl_ops,
            "ldl_ops": opcodes.ldl_ops,
        },
        threshold={
            "max_stack_frame_bytes": 0,
            "max_spill_store_bytes": 0,
            "max_spill_load_bytes": 0,
            "max_lmem_bytes": 0,
            "max_stl_ops": 0,
            "max_ldl_ops": 0,
        },
    )

    # SASS-03: Registers & Occupancy
    has_reg_info = resource_source != "none" and res.registers_per_thread > 0
    s03_pass = (
        has_reg_info
        and res.registers_per_thread <= max_regs
        and occupancy_pct >= min_occupancy
    )
    s03_msg = (
        f"Registers {res.registers_per_thread}/{max_regs}, occupancy {occupancy_pct:.2f}% "
        f"({active_warps}/{max_warps} warps/SM, {regs_per_warp} regs/warp)."
        if s03_pass
        else (
            f"Register/occupancy violation: regs={res.registers_per_thread} (max {max_regs}), "
            f"occupancy={occupancy_pct:.2f}% (min {min_occupancy:.2f}%), "
            f"resource_source={resource_source}."
        )
    )
    rule_03 = SassRuleResult(
        rule_id="SASS-03",
        name="Register Budget & Occupancy Floor",
        passed=s03_pass,
        severity=Severity.INFO if s03_pass else Severity.ERROR,
        message=s03_msg,
        observed={
            "registers_per_thread": res.registers_per_thread,
            "regs_per_warp": regs_per_warp,
            "active_warps_per_sm": active_warps,
            "theoretical_occupancy_pct": occupancy_pct,
        },
        threshold={
            "max_regs": max_regs,
            "min_occupancy_pct": min_occupancy,
            "block_size": block_size,
        },
    )

    # SASS-04: Static Shared Memory
    effective_smem_cap = min(max_static_smem, profile.max_smem_bytes_per_sm)
    s04_pass = res.static_smem_bytes <= effective_smem_cap
    s04_msg = (
        f"Static shared memory {res.static_smem_bytes} B <= {effective_smem_cap} B "
        f"(arch max {profile.max_smem_bytes_per_sm} B)."
        if s04_pass
        else (
            f"Static shared memory overflow: {res.static_smem_bytes} B > {effective_smem_cap} B "
            f"(arch max {profile.max_smem_bytes_per_sm} B)."
        )
    )
    rule_04 = SassRuleResult(
        rule_id="SASS-04",
        name="Static Shared Memory Budget",
        passed=s04_pass,
        severity=Severity.INFO if s04_pass else Severity.ERROR,
        message=s04_msg,
        observed={"static_smem_bytes": res.static_smem_bytes},
        threshold={
            "max_static_smem_bytes": effective_smem_cap,
            "arch_max_smem_bytes": profile.max_smem_bytes_per_sm,
        },
    )

    # SASS-05: 128-bit Vector Global Loads & Zero Generic LD/ST
    vec_ok = allow_no_vec or opcodes.ldg_128_ops >= 1
    no_generic_ok = opcodes.generic_ld_ops == 0 and opcodes.generic_st_ops == 0
    s05_pass = vec_ok and no_generic_ok
    s05_msg = (
        f"Vectorized global loads={opcodes.ldg_128_ops}, STG.128={opcodes.stg_128_ops}, "
        f"generic LD/ST=0/0."
        if s05_pass
        else (
            f"Global memory access audit failed: ldg_128_ops={opcodes.ldg_128_ops} "
            f"(allow_no_vec={allow_no_vec}), generic_ld_ops={opcodes.generic_ld_ops}, "
            f"generic_st_ops={opcodes.generic_st_ops}."
        )
    )
    rule_05 = SassRuleResult(
        rule_id="SASS-05",
        name="128-bit Vector Global Loads & Zero Generic LD/ST",
        passed=s05_pass,
        severity=Severity.INFO if s05_pass else Severity.ERROR,
        message=s05_msg,
        observed={
            "ldg_128_ops": opcodes.ldg_128_ops,
            "stg_128_ops": opcodes.stg_128_ops,
            "ldg_other_ops": opcodes.ldg_other_ops,
            "ldgsts_ops": opcodes.ldgsts_ops,
            "generic_ld_ops": opcodes.generic_ld_ops,
            "generic_st_ops": opcodes.generic_st_ops,
        },
        threshold={
            "min_ldg_128_ops": 0 if allow_no_vec else 1,
            "max_generic_ld_ops": 0,
            "max_generic_st_ops": 0,
        },
    )

    rules = (rule_01, rule_02, rule_03, rule_04, rule_05)
    passed = all(r.passed for r in rules)

    return KernelSassAudit(
        kernel_name=kernel_name,
        sm_arch=sm_arch,
        registers_per_thread=res.registers_per_thread,
        stack_frame_bytes=res.stack_frame_bytes,
        spill_store_bytes=res.spill_store_bytes,
        spill_load_bytes=res.spill_load_bytes,
        lmem_bytes=res.lmem_bytes,
        static_smem_bytes=res.static_smem_bytes,
        dynamic_smem_bytes=0,
        cmem_bytes=res.cmem_bytes,
        barriers=res.barriers,
        block_size=block_size,
        regs_per_warp=regs_per_warp,
        active_warps_per_sm=active_warps,
        max_warps_per_sm=max_warps,
        theoretical_occupancy_pct=occupancy_pct,
        opcodes=opcodes,
        rules=rules,
        passed=passed,
    )


def audit_sass_and_resources(
    *,
    cubin_path: str,
    sm_arch: SmArch,
    sass_text: str,
    ptxas_log_text: str | None = None,
    res_usage_text: str | None = None,
    ptxas_log_path: str | None = None,
    sass_path: str | None = None,
    max_regs: int = 128,
    min_occupancy: float = 25.0,
    max_static_smem: int = 49152,
    allow_no_vec: bool = False,
    block_size: int = 256,
) -> CubinAuditReport:
    """Pure in-memory audit combining SASS text and ptxas/res-usage resource logs."""
    detected_arch, opcodes_map = parse_sass(sass_text)

    resource_source: Literal["ptxas_log", "cuobjdump_res_usage", "none"]
    resources_map: dict[str, PtxasKernelStats]
    if ptxas_log_text is not None:
        # Strict arch match: never silently accept ptxas resource logs compiled for another SM arch.
        resources_map = parse_ptxas_log(ptxas_log_text, target_arch=sm_arch)
        resource_source = "ptxas_log" if resources_map else "none"
    elif res_usage_text is not None:
        resources_map = parse_cuobjdump_res_usage(res_usage_text)
        resource_source = "cuobjdump_res_usage" if resources_map else "none"
    else:
        resources_map = {}
        resource_source = "none"

    kernel_names: list[str] = list(opcodes_map.keys())
    for r_name in resources_map:
        if r_name not in opcodes_map:
            kernel_names.append(r_name)

    audits: list[KernelSassAudit] = []
    for kname in kernel_names:
        audits.append(
            audit_kernel(
                kernel_name=kname,
                sm_arch=sm_arch,
                opcodes=opcodes_map.get(kname, OpcodeStats()),
                resources=resources_map.get(kname),
                detected_sass_arch=detected_arch,
                resource_source=resource_source,
                max_regs=max_regs,
                min_occupancy=min_occupancy,
                max_static_smem=max_static_smem,
                allow_no_vec=allow_no_vec,
                block_size=block_size,
            )
        )

    failed_rules_set: list[str] = []
    for ka in audits:
        for rule in ka.rules:
            if not rule.passed:
                tag = f"{ka.kernel_name}:{rule.rule_id}"
                if tag not in failed_rules_set:
                    failed_rules_set.append(tag)

    if not audits:
        failed_rules_set.append("<cubin>:SASS-01")

    passed = bool(audits) and all(ka.passed for ka in audits)

    return CubinAuditReport(
        cubin_path=cubin_path,
        sm_arch=sm_arch,
        ptxas_log_path=ptxas_log_path,
        sass_path=sass_path,
        resource_source=resource_source,
        max_regs_threshold=max_regs,
        min_occupancy_pct_threshold=min_occupancy,
        max_static_smem_bytes=max_static_smem,
        allow_no_vec=allow_no_vec,
        block_size=block_size,
        kernels=tuple(audits),
        passed=passed,
        failed_rules=tuple(failed_rules_set),
    )


def _run_cuobjdump(args: list[str], *, timeout: int = 60) -> str:
    """Invoke `cuobjdump` with a bounded timeout and return stdout, raising RuntimeError on failure."""
    try:
        proc = subprocess.run(
            ["cuobjdump", *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"cuobjdump {' '.join(args)} timed out after {timeout}s."
        ) from exc
    if proc.returncode != 0:
        raise RuntimeError(
            f"cuobjdump {' '.join(args)} failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout


def audit_cubin(
    cubin_path: Path | str,
    sm_arch: SmArch,
    *,
    ptxas_log_path: Path | str | None = None,
    sass_path: Path | str | None = None,
    max_regs: int = 128,
    min_occupancy: float = 25.0,
    max_static_smem: int = 49152,
    allow_no_vec: bool = False,
    block_size: int = 256,
) -> CubinAuditReport:
    """Audit a compiled .cubin using provided or `cuobjdump`-extracted SASS & resources."""
    cubin_p = Path(cubin_path)

    if sass_path is not None:
        sass_p = Path(sass_path)
        sass_text = sass_p.read_text(encoding="utf-8")
        sass_path_str: str | None = str(sass_p)
    else:
        if not cubin_p.is_file():
            raise FileNotFoundError(f"CUBIN file not found: {cubin_p}")
        sass_text = _run_cuobjdump(["-sass", str(cubin_p)])
        sass_path_str = None

    ptxas_text: str | None = None
    res_usage_text: str | None = None
    ptxas_path_str: str | None = None
    if ptxas_log_path is not None:
        ptxas_p = Path(ptxas_log_path)
        ptxas_text = ptxas_p.read_text(encoding="utf-8")
        ptxas_path_str = str(ptxas_p)
    elif cubin_p.is_file():
        res_usage_text = _run_cuobjdump(["-res-usage", str(cubin_p)])

    return audit_sass_and_resources(
        cubin_path=str(cubin_p),
        sm_arch=sm_arch,
        sass_text=sass_text,
        ptxas_log_text=ptxas_text,
        res_usage_text=res_usage_text,
        ptxas_log_path=ptxas_path_str,
        sass_path=sass_path_str,
        max_regs=max_regs,
        min_occupancy=min_occupancy,
        max_static_smem=max_static_smem,
        allow_no_vec=allow_no_vec,
        block_size=block_size,
    )


# ---------------------------------------------------------------------------
# Locked CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m cuda_box.verifier.sass_auditor",
        description="Gate-1 static PTX/SASS auditor for NVIDIA Hopper & Blackwell cubins (SASS-01..SASS-05).",
    )
    parser.add_argument("cubin", help="Path to compiled .cubin artifact.")
    parser.add_argument(
        "--arch",
        required=True,
        choices=[arch.value for arch in SmArch],
        help="Target SM architecture (sm_90a, sm_100a, sm_103a).",
    )
    parser.add_argument("--ptxas-log", default=None, help="Path to nvcc -Xptxas=-v log file.")
    parser.add_argument("--sass", default=None, help="Path to pre-extracted cuobjdump -sass file.")
    parser.add_argument("--json", dest="json_out", default=None, help="Write JSON report to path.")
    parser.add_argument(
        "--allow-no-vec",
        action="store_true",
        help="Allow ldg_128_ops == 0 in SASS-05 (generic LD/ST still forbidden).",
    )
    parser.add_argument("--max-regs", type=int, default=128, help="SASS-03 register ceiling (default 128).")
    parser.add_argument(
        "--min-occupancy",
        type=float,
        default=25.0,
        help="SASS-03 minimum theoretical SM occupancy %% (default 25.0).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=256,
        help="CTA thread block size for occupancy math (default 256).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 on PASS, 1 on FAIL."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        report = audit_cubin(
            cubin_path=args.cubin,
            sm_arch=SmArch(args.arch),
            ptxas_log_path=args.ptxas_log,
            sass_path=args.sass,
            max_regs=args.max_regs,
            min_occupancy=args.min_occupancy,
            allow_no_vec=args.allow_no_vec,
            block_size=args.block_size,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"[SASS-AUDITOR ERROR] {exc}", file=sys.stderr)
        return 2

    if args.json_out is not None:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    status_tag = "PASS" if report.passed else "FAIL"
    print(f"[{status_tag}] {report.cubin_path} ({report.sm_arch.value}) - {len(report.kernels)} kernel(s)")
    for k in report.kernels:
        k_tag = "PASS" if k.passed else "FAIL"
        print(
            f"  [{k_tag}] {k.kernel_name}: regs={k.registers_per_thread}, "
            f"occ={k.theoretical_occupancy_pct:.2f}%, smem={k.static_smem_bytes}B, "
            f"stack={k.stack_frame_bytes}B, spills={k.spill_store_bytes}/{k.spill_load_bytes}B, "
            f"LDG128={k.opcodes.ldg_128_ops}, STL/LDL={k.opcodes.stl_ops}/{k.opcodes.ldl_ops}, "
            f"genLD/ST={k.opcodes.generic_ld_ops}/{k.opcodes.generic_st_ops}"
        )
        for rule in k.rules:
            if not rule.passed:
                print(f"    - {rule.rule_id} FAILED: {rule.message}")

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
