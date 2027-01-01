# SPDX-License-Identifier: Apache-2.0
"""10-check deterministic NVIDIA Hopper & Blackwell Hardware Doctor (DOC-01 .. DOC-10)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from cuda_box.fallback.backend_auditor import audit_stack_backends
from cuda_box.hardware.mig import MigSliceRequest, solve_mig_placement
from cuda_box.hardware.profiles import HardwareProfile, get_hardware_profile
from cuda_box.planner.calculator import compute_vm_private_overhead_gib
from cuda_box.planner.schema import (
    AiVmSpec,
    CudaSKU,
    HypervisorStackConfig,
    InterconnectFabric,
    PartitionMode,
    SmArch,
    StrictModel,
)

CheckStatus = Literal["PASS", "WARN", "FAIL"]

VALID_MOCK_TOPOLOGIES: frozenset[str] = frozenset({"h100", "h100nvl", "h200", "b200", "b300"})

JIT_CACHE_ENV_VARS: tuple[str, ...] = (
    "FLASHINFER_WORKSPACE_BASE",
    "DG_JIT_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "CUDA_CACHE_PATH",
)

BANNED_DEBUG_ENV_VARS: tuple[str, ...] = (
    "CUDA_LAUNCH_BLOCKING",
    "TORCH_USE_CUDA_DSA",
    "CUDA_FORCE_PTX_JIT",
    "SGLANG_DISABLE_CUDA_GRAPH",
)

_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on", "enabled", "all"})
_FALSY_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off", "disabled", "none"})
_DRIVER_VER_RE = re.compile(r"^\d+(?:\.\d+)*$")
_ORDINAL_RE = re.compile(r"^\d+$")
_MEM_LIMIT_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kKmMgGtT]?i?[bB]?)\s*$")


class DoctorCheck(StrictModel):
    """Result of a single deterministic hardware or environment doctor check."""

    check_id: str
    status: CheckStatus
    detail: str
    remediation: str | None = None


class DoctorReport(StrictModel):
    """Complete 10-check Hardware Doctor report for mock or live host evaluation."""

    mode: Literal["mock", "live"]
    sku: str
    sm_arch: str
    overall_status: CheckStatus
    checks: tuple[DoctorCheck, ...]


@dataclass(frozen=True)
class _LiveHostProbe:
    nvidia_ctl_present: bool
    gpu_count: int
    detected_sku: CudaSKU | None
    driver_version: str | None
    mig_enabled_gpus: frozenset[int] | None
    persistence_disabled_gpus: tuple[int, ...]
    fabricmanager_state: str | None
    detected_gpu_names: tuple[str, ...] = ()
    is_h100_pcie_non_nvswitch: bool = False
    nvlink_degraded_count: int | None = None
    mig_instances_by_gpu: dict[int, tuple[str, ...]] | None = None
    mps_active_clients: int | None = None


def parse_driver_version(raw: str) -> tuple[int, ...] | None:
    """Parse an NVIDIA semantic driver string (e.g. '580.82.07') into numeric tuple."""
    cleaned = raw.strip()
    if not _DRIVER_VER_RE.fullmatch(cleaned):
        return None
    return tuple(int(part) for part in cleaned.split("."))


def _compare_driver_versions(actual: tuple[int, ...], required: tuple[int, ...]) -> int:
    max_len = max(len(actual), len(required))
    lhs = actual + (0,) * (max_len - len(actual))
    rhs = required + (0,) * (max_len - len(required))
    if lhs < rhs:
        return -1
    if lhs > rhs:
        return 1
    return 0


def _is_truthy(raw: str | None) -> bool:
    if raw is None:
        return False
    return raw.strip().lower() in _TRUTHY_VALUES


def _is_falsy(raw: str | None) -> bool:
    if raw is None:
        return False
    return raw.strip().lower() in _FALSY_VALUES


def _normalize_mock_topology(mock_topology: str) -> str:
    norm = mock_topology.strip().lower().replace("_", "").replace("-", "")
    if norm not in VALID_MOCK_TOPOLOGIES:
        allowed = ", ".join(sorted(VALID_MOCK_TOPOLOGIES))
        raise ValueError(
            f"Unsupported mock_topology {mock_topology!r}; expected one of [{allowed}]."
        )
    return norm


def _infer_sku_from_gpu_name(gpu_name: str) -> CudaSKU | None:
    upper = gpu_name.upper()
    if "B300" in upper:
        return CudaSKU.B300_SXM
    if "B200" in upper:
        return CudaSKU.B200_SXM
    if "H200" in upper:
        return CudaSKU.H200_SXM
    if "H100" in upper and "NVL" in upper:
        return CudaSKU.H100_NVL
    # Distinguish NVIDIA H100 PCIe (80GB PCIe, no NVSwitch) from H100 SXM5.
    if "H100" in upper and "PCIE" in upper:
        return None
    if "H100" in upper:
        return CudaSKU.H100_SXM
    return None


def _parse_nvlink_degraded_count(nvlink_status_text: str) -> int | None:
    """Parse `nvidia-smi nvlink --status` output; return degraded link count or None if no NVLink."""
    link_lines = [
        line.strip()
        for line in nvlink_status_text.splitlines()
        if re.match(r"^Link\s+\d+\s*:", line.strip(), re.IGNORECASE)
    ]
    if not link_lines:
        return None
    degraded = 0
    for line in link_lines:
        lower = line.lower()
        if "<inactive>" in lower or "inactive" in lower or "down" in lower or "error" in lower:
            degraded += 1
    return degraded


def _parse_mig_lgi_output(lgi_text: str) -> dict[int, tuple[str, ...]]:
    """Parse `nvidia-smi mig -lgi` output into `{gpu_index: (profile_name, ...)}`."""
    by_gpu: dict[int, list[str]] = {}
    row_re = re.compile(r"^\|\s*(\d+)\s+MIG\s+(\S+)\s+\d+\s+\d+\s+\d+:\d+\s*\|$")
    for raw_line in lgi_text.splitlines():
        m = row_re.match(raw_line.strip())
        if m is not None:
            by_gpu.setdefault(int(m.group(1)), []).append(m.group(2))
    return {gpu: tuple(profiles) for gpu, profiles in by_gpu.items()}


def _probe_live_host() -> _LiveHostProbe:
    if not Path("/dev/nvidiactl").exists():
        return _LiveHostProbe(
            nvidia_ctl_present=False,
            gpu_count=0,
            detected_sku=None,
            driver_version=None,
            mig_enabled_gpus=None,
            persistence_disabled_gpus=(),
            fabricmanager_state=None,
        )

    gpu_count = 0
    detected_sku: CudaSKU | None = None
    detected_gpu_names: list[str] = []
    is_h100_pcie = False
    driver_version: str | None = None
    mig_enabled: set[int] = set()
    mig_known = False
    persistence_disabled: list[int] = []
    nvlink_degraded_count: int | None = None
    mig_instances_by_gpu: dict[int, tuple[str, ...]] | None = None
    mps_active_clients: int | None = None

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is not None:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=index,name,driver_version,mig.mode.current,persistence_mode",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                rows = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
                gpu_count = len(rows)
                for idx_fallback, row in enumerate(rows):
                    cols = [col.strip() for col in row.split(",")]
                    if len(cols) >= 5:
                        gpu_idx = int(cols[0]) if cols[0].isdigit() else idx_fallback
                        gpu_name = cols[1]
                        detected_gpu_names.append(gpu_name)
                        upper_name = gpu_name.upper()
                        if "H100" in upper_name and "PCIE" in upper_name and "NVL" not in upper_name:
                            is_h100_pcie = True
                        if detected_sku is None:
                            detected_sku = _infer_sku_from_gpu_name(gpu_name)
                        if driver_version is None and cols[2]:
                            driver_version = cols[2]
                        mig_col = cols[3].lower()
                        if mig_col in ("enabled", "disabled"):
                            mig_known = True
                            if mig_col == "enabled":
                                mig_enabled.add(gpu_idx)
                        if cols[4].lower() == "disabled":
                            persistence_disabled.append(gpu_idx)
        except (OSError, subprocess.SubprocessError):
            pass

        # Probe live NVLink status for DOC-08 on real hosts.
        try:
            nvlink_proc = subprocess.run(
                [nvidia_smi, "nvlink", "--status"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if nvlink_proc.returncode == 0:
                nvlink_degraded_count = _parse_nvlink_degraded_count(nvlink_proc.stdout)
        except (OSError, subprocess.SubprocessError):
            pass

        # Probe live MIG GPU instances for DOC-03 on real hosts.
        if mig_enabled:
            try:
                lgi_proc = subprocess.run(
                    [nvidia_smi, "mig", "-lgi"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if lgi_proc.returncode == 0:
                    mig_instances_by_gpu = _parse_mig_lgi_output(lgi_proc.stdout)
            except (OSError, subprocess.SubprocessError):
                pass

    # Probe live NVIDIA MPS daemon server list when control binary is present.
    mps_ctrl = shutil.which("nvidia-cuda-mps-control")
    if mps_ctrl is not None:
        try:
            mps_proc = subprocess.run(
                [mps_ctrl],
                input="get_server_list\n",
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if mps_proc.returncode == 0:
                pids = [line.strip() for line in mps_proc.stdout.splitlines() if line.strip().isdigit()]
                mps_active_clients = len(pids)
        except (OSError, subprocess.SubprocessError):
            pass

    fabricmanager_state: str | None = None
    systemctl = shutil.which("systemctl")
    if systemctl is not None:
        try:
            fm_proc = subprocess.run(
                [systemctl, "is-active", "nvidia-fabricmanager"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            state_str = fm_proc.stdout.strip().lower()
            if state_str:
                fabricmanager_state = state_str
        except (OSError, subprocess.SubprocessError):
            pass

    return _LiveHostProbe(
        nvidia_ctl_present=True,
        gpu_count=gpu_count,
        detected_sku=detected_sku,
        driver_version=driver_version,
        mig_enabled_gpus=frozenset(mig_enabled) if mig_known else None,
        persistence_disabled_gpus=tuple(persistence_disabled),
        fabricmanager_state=fabricmanager_state,
        detected_gpu_names=tuple(detected_gpu_names),
        is_h100_pcie_non_nvswitch=is_h100_pcie,
        nvlink_degraded_count=nvlink_degraded_count,
        mig_instances_by_gpu=mig_instances_by_gpu,
        mps_active_clients=mps_active_clients,
    )


def _is_banned_cache_path(raw_path: str) -> bool:
    cleaned = raw_path.strip()
    if not cleaned:
        return True
    norm_raw = cleaned.rstrip("/") or "/"
    if norm_raw in ("/tmp", "/var/tmp", "/root/.cache", "~/.cache"):
        return True
    if norm_raw.startswith(("/tmp/", "/var/tmp/", "/root/.cache/", "~/.cache/")):
        return True
    try:
        expanded = Path(cleaned).expanduser()
        home_cache = Path.home() / ".cache"
        if expanded == home_cache or home_cache in expanded.parents:
            return True
    except RuntimeError:
        pass
    return False


def _parse_single_mem_limit_gib(raw_val: str) -> float | None:
    match = _MEM_LIMIT_RE.match(raw_val)
    if match is None:
        return None
    amount = float(match.group(1))
    if amount <= 0.0:
        return None
    unit = match.group(2).lower()
    if unit in ("", "b"):
        return amount / float(1024**3)
    if unit in ("k", "kb", "kib"):
        return amount / float(1024**2)
    if unit in ("m", "mb", "mib"):
        return amount / 1024.0
    if unit in ("g", "gb", "gib"):
        return amount
    if unit in ("t", "tb", "tib"):
        return amount * 1024.0
    return None


def _parse_mps_mem_limit_env(raw: str) -> tuple[dict[str, float] | None, str | None]:
    entries = [part.strip() for part in raw.split(",")]
    if not entries or any(not part for part in entries):
        return None, f"Malformed CUDA_MPS_PINNED_DEVICE_MEM_LIMIT={raw!r}."
    parsed: dict[str, float] = {}
    for entry in entries:
        if "=" in entry:
            dev_key, limit_str = entry.split("=", 1)
            dev_key = dev_key.strip()
            if not dev_key:
                return None, f"Empty device key in CUDA_MPS_PINNED_DEVICE_MEM_LIMIT entry {entry!r}."
        else:
            dev_key, limit_str = "default", entry
        gib = _parse_single_mem_limit_gib(limit_str)
        if gib is None:
            return None, (
                f"Invalid CUDA_MPS_PINNED_DEVICE_MEM_LIMIT value {entry!r}; expected positive "
                "size such as '0=40G' or '32768M'."
            )
        parsed[dev_key] = gib
    return parsed, None


def _check_doc01_driver(
    *,
    mode: Literal["mock", "live"],
    profile: HardwareProfile | None,
    stack_config: HypervisorStackConfig | None,
    env_map: Mapping[str, str],
    live_probe: _LiveHostProbe | None,
) -> DoctorCheck:
    if profile is None:
        if live_probe is not None and live_probe.is_h100_pcie_non_nvswitch:
            return DoctorCheck(
                check_id="DOC-01",
                status="WARN",
                detail=(
                    f"Detected non-NVSwitch PCIe GPU ({', '.join(live_probe.detected_gpu_names)}); "
                    "H100 PCIe is distinct from H100_SXM (NVSwitch-4) and H100_NVL (NVLink bridge pair)."
                ),
                remediation=(
                    "Use an H100_SXM, H100_NVL, H200_SXM, B200_SXM, or B300_SXM host for NVLink/NVSwitch "
                    "multi-GPU islands, or restrict H100 PCIe nodes to single-GPU / MIG / MPS slices."
                ),
            )
        return DoctorCheck(
            check_id="DOC-01",
            status="WARN",
            detail="SKU and SM architecture unknown without /dev/nvidiactl or stack_config.",
            remediation="Provide mock_topology or stack_config, or run on an NVIDIA GPU host.",
        )

    raw_driver: str | None
    if mode == "mock":
        raw_driver = env_map.get("CUDA_BOX_MOCK_DRIVER", profile.min_driver_cuda129)
    else:
        raw_driver = live_probe.driver_version if live_probe is not None else None
        if raw_driver is None:
            return DoctorCheck(
                check_id="DOC-01",
                status="WARN",
                detail=(
                    f"Target SKU {profile.sku.value} ({profile.sm_arch.value}) requires driver "
                    f">= {profile.min_driver_sku} (CUDA 12.9 >= {profile.min_driver_cuda129}); "
                    "live driver version unavailable."
                ),
                remediation="Run on an NVIDIA host with nvidia-smi available or pass mock_topology.",
            )

    actual_ver = parse_driver_version(raw_driver)
    sku_floor = parse_driver_version(profile.min_driver_sku)
    cu129_floor = parse_driver_version(profile.min_driver_cuda129)
    assert sku_floor is not None and cu129_floor is not None

    if actual_ver is None:
        return DoctorCheck(
            check_id="DOC-01",
            status="FAIL",
            detail=f"Unparseable NVIDIA driver version {raw_driver!r} for {profile.sku.value}.",
            remediation=f"Set a valid semantic driver version >= {profile.min_driver_cuda129}.",
        )

    if _compare_driver_versions(actual_ver, sku_floor) < 0:
        return DoctorCheck(
            check_id="DOC-01",
            status="FAIL",
            detail=(
                f"Driver {raw_driver} is below {profile.sku.value} ({profile.sm_arch.value}) "
                f"minimum floor {profile.min_driver_sku} (CUDA 12.9 floor {profile.min_driver_cuda129})."
            ),
            remediation=(
                f"Upgrade host NVIDIA driver to >= {profile.min_driver_cuda129} "
                f"(mandatory R580 >= 580.82.07 on B300)."
            ),
        )

    requires_cu129 = (
        stack_config is not None
        and stack_config.cuda_image is not None
        and (
            "cu129" in stack_config.cuda_image.lower()
            or "cu13" in stack_config.cuda_image.lower()
        )
    ) or (
        "cu129" in profile.default_sglang_image.lower()
        or "cu13" in profile.default_sglang_image.lower()
    )

    if _compare_driver_versions(actual_ver, cu129_floor) < 0:
        status: CheckStatus = "FAIL" if requires_cu129 else "WARN"
        return DoctorCheck(
            check_id="DOC-01",
            status=status,
            detail=(
                f"Driver {raw_driver} satisfies {profile.sku.value} base floor "
                f"{profile.min_driver_sku} but is below CUDA 12.9 floor {profile.min_driver_cuda129}."
            ),
            remediation=f"Upgrade host NVIDIA driver to >= {profile.min_driver_cuda129} for CUDA 12.9.",
        )

    if stack_config is not None and stack_config.sku != profile.sku:
        return DoctorCheck(
            check_id="DOC-01",
            status="WARN",
            detail=(
                f"Host/mock SKU {profile.sku.value} ({profile.sm_arch.value}, driver {raw_driver}) "
                f"differs from stack_config.sku={stack_config.sku.value}."
            ),
            remediation="Align stack_config.sku with the target physical/mock GPU SKU.",
        )

    if live_probe is not None and live_probe.is_h100_pcie_non_nvswitch:
        return DoctorCheck(
            check_id="DOC-01",
            status="FAIL" if (stack_config is not None and stack_config.sku == CudaSKU.H100_SXM) else "WARN",
            detail=(
                f"Host reports NVIDIA H100 PCIe ({', '.join(live_probe.detected_gpu_names)}) "
                f"without NVSwitch, which does not match NVSwitch SKU {profile.sku.value}."
            ),
            remediation="Do not schedule H100_SXM NVSwitch stacks on H100 PCIe hosts.",
        )

    return DoctorCheck(
        check_id="DOC-01",
        status="PASS",
        detail=(
            f"SKU {profile.sku.value} ({profile.sm_arch.value}) driver {raw_driver} meets "
            f"SKU floor {profile.min_driver_sku} and CUDA 12.9 floor {profile.min_driver_cuda129}."
        ),
    )


def _check_doc02_visibility(
    *,
    env_map: Mapping[str, str],
    node_gpu_count: int,
) -> DoctorCheck:
    fails: list[str] = []
    warns: list[str] = []

    for rocm_var in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        val = env_map.get(rocm_var)
        if val is not None and val.strip() != "":
            fails.append(f"Cross-vendor ROCm env leak detected: {rocm_var}={val!r} is set.")

    cvd_raw = env_map.get("CUDA_VISIBLE_DEVICES")
    if cvd_raw is not None and cvd_raw.strip() != "":
        parts = [tok.strip() for tok in cvd_raw.split(",")]
        if any(not tok for tok in parts):
            fails.append(f"Malformed CUDA_VISIBLE_DEVICES={cvd_raw!r} contains empty device token.")
        else:
            if len(set(parts)) != len(parts):
                fails.append(f"CUDA_VISIBLE_DEVICES={cvd_raw!r} contains duplicate device entries.")

            has_ordinal = False
            has_mig = False
            has_gpu_uuid = False
            for tok in parts:
                if _ORDINAL_RE.fullmatch(tok):
                    has_ordinal = True
                    ordinal = int(tok)
                    if node_gpu_count > 0 and not (0 <= ordinal < node_gpu_count):
                        fails.append(
                            f"CUDA_VISIBLE_DEVICES ordinal {ordinal} out of range "
                            f"0..{node_gpu_count - 1}."
                        )
                elif tok.startswith("MIG-") and len(tok) > 4:
                    has_mig = True
                elif tok.startswith("GPU-") and len(tok) > 4:
                    has_gpu_uuid = True
                elif tok == "NoDevFiles":
                    continue
                else:
                    fails.append(f"Unrecognized CUDA_VISIBLE_DEVICES token {tok!r}.")

            if has_ordinal and has_mig:
                fails.append(
                    f"CUDA_VISIBLE_DEVICES={cvd_raw!r} mixes raw integer ordinals with MIG-<uuid>."
                )
            elif has_ordinal and has_gpu_uuid:
                fails.append(
                    f"CUDA_VISIBLE_DEVICES={cvd_raw!r} mixes raw integer ordinals with GPU-<uuid>."
                )

    device_order = env_map.get("CUDA_DEVICE_ORDER")
    if (
        device_order is not None
        and device_order.strip() != ""
        and device_order.strip() != "PCI_BUS_ID"
    ):
        warns.append(
            f"CUDA_DEVICE_ORDER={device_order!r} is not 'PCI_BUS_ID'; ordinal mapping may drift "
            "from physical NVLink/PCIe topology."
        )

    if fails:
        return DoctorCheck(
            check_id="DOC-02",
            status="FAIL",
            detail=" ".join(fails),
            remediation=(
                "Unset ROCR_VISIBLE_DEVICES/HIP_VISIBLE_DEVICES, set CUDA_DEVICE_ORDER=PCI_BUS_ID, "
                "and use strictly valid unique ordinals or MIG-<uuid> values in CUDA_VISIBLE_DEVICES."
            ),
        )
    if warns:
        return DoctorCheck(
            check_id="DOC-02",
            status="WARN",
            detail=" ".join(warns),
            remediation="Export CUDA_DEVICE_ORDER=PCI_BUS_ID.",
        )
    return DoctorCheck(
        check_id="DOC-02",
        status="PASS",
        detail="GPU visibility isolation clean (no ROCm leaks, valid CUDA_VISIBLE_DEVICES/PCI_BUS_ID).",
    )


def _parse_mig_enabled_env(
    raw: str,
    node_gpu_count: int,
) -> tuple[frozenset[int] | None, str | None]:
    norm = raw.strip().lower()
    if norm in _TRUTHY_VALUES:
        return frozenset(range(max(node_gpu_count, 1))), None
    if norm in _FALSY_VALUES:
        return frozenset(), None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if parts and all(_ORDINAL_RE.fullmatch(p) for p in parts):
        return frozenset(int(p) for p in parts), None
    return None, f"Unparseable CUDA_BOX_MOCK_MIG_ENABLED={raw!r}."


def _check_doc03_mig(
    *,
    mode: Literal["mock", "live"],
    profile: HardwareProfile | None,
    stack_config: HypervisorStackConfig | None,
    env_map: Mapping[str, str],
    node_gpu_count: int,
    live_probe: _LiveHostProbe | None,
) -> DoctorCheck:
    fails: list[str] = []
    warns: list[str] = []
    solved_summaries: list[str] = []

    mig_host_gpus: set[int] = set()
    non_mig_gpus: set[int] = set()

    if stack_config is not None:
        gpu_slices: dict[int, dict[str, tuple[str, int | None]]] = {}
        for vm in stack_config.vms:
            if vm.partition_mode in (PartitionMode.MIG, PartitionMode.MPS_ON_MIG):
                gpu = vm.gpu_indices[0]
                mig_host_gpus.add(gpu)
                slice_id = vm.mig_slice_id or vm.vm_id
                assert vm.mig_profile is not None
                per_gpu = gpu_slices.setdefault(gpu, {})
                existing = per_gpu.get(slice_id)
                if existing is not None:
                    prev_prof, prev_start = existing
                    if (
                        prev_start is not None
                        and vm.mig_placement_start is not None
                        and prev_start != vm.mig_placement_start
                    ):
                        fails.append(
                            f"GPU {gpu} MIG slice {slice_id!r} specifies conflicting "
                            f"mig_placement_start values ({prev_start} vs {vm.mig_placement_start})."
                        )
                    elif prev_start is None and vm.mig_placement_start is not None:
                        per_gpu[slice_id] = (prev_prof, vm.mig_placement_start)
                else:
                    per_gpu[slice_id] = (vm.mig_profile, vm.mig_placement_start)
            else:
                non_mig_gpus.update(vm.gpu_indices)

        if mig_host_gpus and profile is not None:
            for gpu in sorted(mig_host_gpus):
                requests = [
                    MigSliceRequest(
                        slice_id=slice_id,
                        profile_name=prof_name,
                        preferred_start=pref_start,
                    )
                    for slice_id, (prof_name, pref_start) in sorted(gpu_slices[gpu].items())
                ]
                result = solve_mig_placement(profile.mig_profiles, requests)
                if not result.valid:
                    fails.append(f"GPU {gpu}: {result.error}")
                else:
                    cgi_csv = ",".join(result.cgi_profiles_ordered)
                    solved_summaries.append(
                        f"GPU {gpu} [{cgi_csv}] ({result.total_compute_slices}/7C, "
                        f"{result.total_memory_slices}/8M)"
                    )

    mig_enabled_gpus: frozenset[int] | None = None
    if mode == "mock":
        raw_mig = env_map.get("CUDA_BOX_MOCK_MIG_ENABLED")
        if raw_mig is not None and raw_mig.strip() != "":
            parsed_mig, err = _parse_mig_enabled_env(raw_mig, node_gpu_count)
            if err is not None:
                fails.append(err)
            else:
                mig_enabled_gpus = parsed_mig
    elif live_probe is not None:
        mig_enabled_gpus = live_probe.mig_enabled_gpus

    if mig_enabled_gpus is not None:
        if stack_config is not None:
            missing_mig = sorted(g for g in mig_host_gpus if g not in mig_enabled_gpus)
            if missing_mig:
                fails.append(
                    f"Stack assigns MIG/MPS-on-MIG slices to GPUs {missing_mig}, but host MIG "
                    "mode is disabled on those GPUs."
                )
            p2p_blocked = sorted(g for g in non_mig_gpus if g in mig_enabled_gpus)
            if p2p_blocked:
                fails.append(
                    f"Host MIG mode is enabled on non-MIG EXCLUSIVE/MPS GPUs {p2p_blocked}; "
                    "MIG disables cross-GPU NVLink P2P and blocks whole-GPU occupancy."
                )
        elif mig_enabled_gpus:
            inst_summary = ""
            if live_probe is not None and live_probe.mig_instances_by_gpu:
                inst_parts = [
                    f"GPU {g}:[{','.join(profs)}]"
                    for g, profs in sorted(live_probe.mig_instances_by_gpu.items())
                ]
                inst_summary = f" Live MIG instances: {'; '.join(inst_parts)}."
            warns.append(
                f"Host MIG mode enabled on GPUs {sorted(mig_enabled_gpus)}; ensure multi-GPU "
                f"NVLink P2P EXCLUSIVE workloads do not target MIG-enabled GPUs.{inst_summary}"
            )

    if fails:
        return DoctorCheck(
            check_id="DOC-03",
            status="FAIL",
            detail=" ".join(fails),
            remediation=(
                "Fix 8-slot MIG slice placement (<=7 compute, <=8 memory slices) and align "
                "'nvidia-smi -i <gpu> -mig 1|0' with each GPU's stack tenancy class."
            ),
        )
    if warns:
        return DoctorCheck(
            check_id="DOC-03",
            status="WARN",
            detail=" ".join(warns),
            remediation="Keep MIG disabled on GPUs hosting multi-GPU EXCLUSIVE NVLink islands.",
        )
    if solved_summaries:
        return DoctorCheck(
            check_id="DOC-03",
            status="PASS",
            detail="Valid 8-slot MIG placement solved: " + "; ".join(solved_summaries) + ".",
        )
    return DoctorCheck(
        check_id="DOC-03",
        status="PASS",
        detail="MIG placement & P2P guard clean (no MIG slice conflicts).",
    )


def _check_doc04_jit_caches(
    *,
    profile: HardwareProfile | None,
    stack_config: HypervisorStackConfig | None,
    env_map: Mapping[str, str],
) -> DoctorCheck:
    fails: list[str] = []
    warns: list[str] = []

    if stack_config is not None and _is_banned_cache_path(stack_config.jit_cache_root):
        fails.append(
            f"stack_config.jit_cache_root={stack_config.jit_cache_root!r} uses a banned shared "
            "cache location (/tmp, /root/.cache, or ~/.cache)."
        )

    set_vars: dict[str, str] = {}
    for var_name in JIT_CACHE_ENV_VARS:
        val = env_map.get(var_name)
        if val is not None and val.strip() != "":
            set_vars[var_name] = val.strip()

    sm_tag = profile.sm_arch.value if profile is not None else None
    seen_paths: dict[str, str] = {}
    for var_name, val in set_vars.items():
        if _is_banned_cache_path(val):
            fails.append(
                f"{var_name}={val!r} points to a banned shared cache root "
                "(/tmp, /root/.cache, or ~/.cache)."
            )
        if sm_tag is not None and sm_tag not in val.lower():
            fails.append(
                f"{var_name}={val!r} is missing required SM architecture tag {sm_tag!r} "
                "for cross-SM CUBIN isolation."
            )
        norm_key = val.rstrip("/") or "/"
        prev_var = seen_paths.get(norm_key)
        if prev_var is not None:
            fails.append(
                f"{var_name} and {prev_var} collide on the same directory {val!r}; "
                "all 4 JIT caches must be isolated."
            )
        else:
            seen_paths[norm_key] = var_name

    if 0 < len(set_vars) < len(JIT_CACHE_ENV_VARS) and not fails:
        missing = [name for name in JIT_CACHE_ENV_VARS if name not in set_vars]
        warns.append(
            f"Only {len(set_vars)}/4 JIT cache variables are explicitly set; unset: "
            f"{', '.join(missing)}."
        )

    if fails:
        sm_hint = sm_tag or "<sm_arch>"
        return DoctorCheck(
            check_id="DOC-04",
            status="FAIL",
            detail=" ".join(fails),
            remediation=(
                f"Point FLASHINFER_WORKSPACE_BASE, DG_JIT_CACHE_DIR, TRITON_CACHE_DIR, and "
                f"CUDA_CACHE_PATH to 4 distinct persistent directories under "
                f"/var/cache/cuda_box/{sm_hint}/<vm_id>/."
            ),
        )
    if warns:
        return DoctorCheck(
            check_id="DOC-04",
            status="WARN",
            detail=" ".join(warns),
            remediation="Set all 4 isolated SM-keyed JIT cache environment variables.",
        )
    if set_vars:
        return DoctorCheck(
            check_id="DOC-04",
            status="PASS",
            detail=f"All 4 SM-keyed JIT cache directories are isolated and validated ({sm_tag or 'any'}).",
        )
    root_note = stack_config.jit_cache_root if stack_config is not None else "/var/cache/cuda_box"
    return DoctorCheck(
        check_id="DOC-04",
        status="PASS",
        detail=f"No poisoned JIT cache env vars detected; stack cache root {root_note!r} is clean.",
    )


def _check_doc05_mps(
    *,
    profile: HardwareProfile | None,
    stack_config: HypervisorStackConfig | None,
    env_map: Mapping[str, str],
    live_probe: _LiveHostProbe | None = None,
) -> DoctorCheck:
    fails: list[str] = []
    warns: list[str] = []

    raw_pct = env_map.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")
    if raw_pct is not None and raw_pct.strip() != "":
        try:
            pct = float(raw_pct.strip())
            if not (0.0 < pct <= 100.0):
                fails.append(
                    f"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE={raw_pct!r} must be in (0, 100]."
                )
        except ValueError:
            fails.append(
                f"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE={raw_pct!r} is not a valid number."
            )

    raw_mem = env_map.get("CUDA_MPS_PINNED_DEVICE_MEM_LIMIT")
    if raw_mem is not None and raw_mem.strip() != "":
        parsed_limits, err = _parse_mps_mem_limit_env(raw_mem)
        if err is not None:
            fails.append(err)
        elif parsed_limits is not None and profile is not None:
            for dev_key, gib in parsed_limits.items():
                if gib > profile.hbm_gib_per_gpu + 1e-6:
                    fails.append(
                        f"CUDA_MPS_PINNED_DEVICE_MEM_LIMIT ({dev_key}={gib:.2f} GiB) exceeds "
                        f"{profile.sku.value} physical HBM ({profile.hbm_gib_per_gpu:.2f} GiB)."
                    )

    raw_mock_clients = env_map.get("CUDA_BOX_MOCK_MPS_CLIENTS")
    if raw_mock_clients is not None and raw_mock_clients.strip() != "":
        if not _ORDINAL_RE.fullmatch(raw_mock_clients.strip()):
            fails.append(f"Invalid CUDA_BOX_MOCK_MPS_CLIENTS={raw_mock_clients!r}.")
        else:
            mock_clients = int(raw_mock_clients.strip())
            max_full = profile.max_mps_clients_full_gpu if profile is not None else 48
            if mock_clients > max_full:
                fails.append(
                    f"MPS active client count ({mock_clients}) exceeds full-GPU hardware limit "
                    f"({max_full})."
                )

    if live_probe is not None and live_probe.mps_active_clients is not None:
        max_full = profile.max_mps_clients_full_gpu if profile is not None else 48
        if live_probe.mps_active_clients > max_full:
            fails.append(
                f"Live MPS server count ({live_probe.mps_active_clients}) exceeds full-GPU "
                f"hardware limit ({max_full})."
            )

    if stack_config is not None and profile is not None:
        mps_domains: dict[tuple[int, str | None], list[AiVmSpec]] = {}
        for vm in stack_config.vms:
            if vm.partition_mode == PartitionMode.MPS:
                mps_domains.setdefault((vm.gpu_indices[0], None), []).append(vm)
            elif vm.partition_mode == PartitionMode.MPS_ON_MIG:
                mps_domains.setdefault((vm.gpu_indices[0], vm.mig_slice_id), []).append(vm)

        for (gpu_idx, slice_id), domain_vms in sorted(
            mps_domains.items(), key=lambda item: (item[0][0], item[0][1] or "")
        ):
            if slice_id is None:
                domain_label = f"GPU {gpu_idx} (MPS)"
                domain_hbm = profile.hbm_gib_per_gpu
                max_clients = profile.max_mps_clients_full_gpu
            else:
                mig_name = domain_vms[0].mig_profile
                mig_spec = profile.mig_profiles.get(mig_name) if mig_name is not None else None
                domain_label = f"GPU {gpu_idx} MIG slice {slice_id!r}"
                if mig_spec is None:
                    fails.append(
                        f"{domain_label}: unknown MIG profile {mig_name!r} for {profile.sku.value}."
                    )
                    continue
                domain_hbm = mig_spec.usable_hbm_gib
                max_clients = mig_spec.max_mps_clients

            if len(domain_vms) > max_clients:
                fails.append(
                    f"{domain_label}: {len(domain_vms)} MPS clients exceed hardware limit "
                    f"{max_clients}."
                )

            total_thread_pct = sum(vm.mps_active_thread_pct or 0.0 for vm in domain_vms)
            if not stack_config.allow_mps_sm_oversubscription and total_thread_pct > 100.0 + 1e-6:
                fails.append(
                    f"{domain_label}: total mps_active_thread_pct ({total_thread_pct:.1f}%) "
                    "exceeds 100% with allow_mps_sm_oversubscription=False."
                )

            pinned_sum = 0.0
            for vm in domain_vms:
                if vm.mps_pinned_mem_limit_gib is not None:
                    pinned_sum += vm.mps_pinned_mem_limit_gib
                    if vm.mps_pinned_mem_limit_gib > domain_hbm + 1e-6:
                        fails.append(
                            f"VM {vm.vm_id} ({domain_label}): mps_pinned_mem_limit_gib "
                            f"({vm.mps_pinned_mem_limit_gib:.2f} GiB) exceeds domain HBM "
                            f"({domain_hbm:.2f} GiB)."
                        )
                    elif vm.mem_fraction_static is not None:
                        private_overhead_gib = compute_vm_private_overhead_gib(vm)
                        safe_max_frac = max(
                            0.0,
                            (vm.mps_pinned_mem_limit_gib - private_overhead_gib) / domain_hbm,
                        )
                        if vm.mem_fraction_static > round(safe_max_frac, 3) + 1e-6:
                            fails.append(
                                f"VM {vm.vm_id} ({domain_label}): mem_fraction_static="
                                f"{vm.mem_fraction_static:.3f} exceeds safe MPS ceiling "
                                f"(pinned_cap - private_overhead)/domain_hbm={safe_max_frac:.3f} "
                                f"(({vm.mps_pinned_mem_limit_gib:.2f} - {private_overhead_gib:.2f})/"
                                f"{domain_hbm:.2f} GiB), risking MPS_MEM_LIMIT_OOM."
                            )
                elif len(domain_vms) > 1:
                    warns.append(
                        f"VM {vm.vm_id} ({domain_label}): missing mps_pinned_mem_limit_gib on "
                        "shared MPS fault domain risks noisy-neighbor OOM."
                    )

            if pinned_sum > domain_hbm + 1e-6:
                fails.append(
                    f"{domain_label}: sum of mps_pinned_mem_limit_gib ({pinned_sum:.2f} GiB) "
                    f"exceeds domain HBM ({domain_hbm:.2f} GiB)."
                )

        colocated_sm_by_gpu: dict[int, list[AiVmSpec]] = {}
        for vm in stack_config.vms:
            if (
                vm.partition_mode == PartitionMode.STATIC_COLOCATED
                and vm.mps_active_thread_pct is not None
            ):
                for gpu_idx in vm.gpu_indices:
                    colocated_sm_by_gpu.setdefault(gpu_idx, []).append(vm)
        for gpu_idx, capped_vms in sorted(colocated_sm_by_gpu.items()):
            total_pct = sum(v.mps_active_thread_pct or 0.0 for v in capped_vms)
            if not stack_config.allow_mps_sm_oversubscription and total_pct > 100.0 + 1e-6:
                fails.append(
                    f"GPU {gpu_idx} (STATIC_COLOCATED): total mps_active_thread_pct "
                    f"({total_pct:.1f}%) exceeds 100% with allow_mps_sm_oversubscription=False."
                )

    if fails:
        return DoctorCheck(
            check_id="DOC-05",
            status="FAIL",
            detail=" ".join(fails),
            remediation=(
                "Keep CUDA_MPS_ACTIVE_THREAD_PERCENTAGE in (0, 100], stay within per-domain "
                "MPS client limits (48 full GPU / 6..24 MIG), and enforce "
                "mem_fraction_static <= pinned_cap / domain_hbm."
            ),
        )
    if warns:
        return DoctorCheck(
            check_id="DOC-05",
            status="WARN",
            detail=" ".join(warns),
            remediation="Set explicit mps_pinned_mem_limit_gib for every co-tenant in an MPS domain.",
        )
    return DoctorCheck(
        check_id="DOC-05",
        status="PASS",
        detail="MPS thread percentage, pinned HBM caps, and client limits are within contract.",
    )


def _check_doc06_debug_killers(
    *,
    stack_config: HypervisorStackConfig | None,
    env_map: Mapping[str, str],
    node_gpu_count: int,
) -> DoctorCheck:
    banned_hits = [
        f"{var}={env_map[var]!r}"
        for var in BANNED_DEBUG_ENV_VARS
        if _is_truthy(env_map.get(var))
    ]
    if banned_hits:
        return DoctorCheck(
            check_id="DOC-06",
            status="FAIL",
            detail=(
                "Banned debug serialization / CUDA Graph killer env vars active: "
                + ", ".join(banned_hits)
                + "."
            ),
            remediation=(
                "Unset CUDA_LAUNCH_BLOCKING, TORCH_USE_CUDA_DSA, CUDA_FORCE_PTX_JIT, and "
                "SGLANG_DISABLE_CUDA_GRAPH before serving or benchmarking."
            ),
        )

    if _is_truthy(env_map.get("NCCL_P2P_DISABLE")):
        has_multi_gpu_exclusive = (
            any(
                vm.partition_mode in (PartitionMode.EXCLUSIVE, PartitionMode.STATIC_COLOCATED)
                and len(vm.gpu_indices) > 1
                for vm in stack_config.vms
            )
            if stack_config is not None
            else node_gpu_count > 1
        )
        if has_multi_gpu_exclusive:
            return DoctorCheck(
                check_id="DOC-06",
                status="WARN",
                detail=(
                    "NCCL_P2P_DISABLE=1 is set while multi-GPU EXCLUSIVE VMs are present; "
                    "collectives will bypass NVLink/NVSwitch P2P."
                ),
                remediation="Unset NCCL_P2P_DISABLE for multi-GPU EXCLUSIVE NVLink islands.",
            )

    return DoctorCheck(
        check_id="DOC-06",
        status="PASS",
        detail="No banned CUDA debug serialization or CUDA Graph killer env vars detected.",
    )


def _check_doc07_kernel_contract(
    *,
    profile: HardwareProfile | None,
    stack_config: HypervisorStackConfig | None,
) -> DoctorCheck:
    if profile is None:
        return DoctorCheck(
            check_id="DOC-07",
            status="WARN",
            detail="Cannot evaluate FlashInfer/DeepGEMM/FP4 hardware contract without target SKU.",
            remediation="Specify mock_topology or stack_config.",
        )

    fails: list[str] = []
    warns: list[str] = []

    if stack_config is not None:
        audit = audit_stack_backends(stack_config, sku_override=profile.sku)
        for finding in audit.findings:
            if finding.rule_id not in ("STAT-01", "STAT-02", "STAT-03", "STAT-04"):
                continue
            entry = f"[{finding.rule_id}][{finding.vm_id}] {finding.detail}"
            if finding.severity == "ERROR":
                fails.append(entry)
            else:
                warns.append(entry)

    if profile.sm_arch == SmArch.SM_103A:
        warns.append(
            "Blackwell Ultra (sm_103a) JIT readiness notice: confirm CUDA 12.9+ ptxas sm_103a "
            "support and pre-warm sm_103a FlashInfer/DeepGEMM JIT caches before live traffic."
        )

    if fails:
        return DoctorCheck(
            check_id="DOC-07",
            status="FAIL",
            detail=" ".join(fails),
            remediation=(
                "Fix incompatible attention/GEMM/MoE backend selections, align DeepGEMM FP8 "
                "dimensions to 128 and Marlin AWQ to 64, and ensure num_attention_heads % tp_size == 0."
            ),
        )
    if warns:
        return DoctorCheck(
            check_id="DOC-07",
            status="WARN",
            detail=" ".join(warns),
            remediation=(
                "Use native Hopper FP8_E4M3 or Blackwell B200/B300 for FP4 workloads, and "
                "pre-warm sm_103a JIT caches on B300."
            ),
        )
    return DoctorCheck(
        check_id="DOC-07",
        status="PASS",
        detail=(
            f"FlashInfer / DeepGEMM / FP4 hardware contract verified for "
            f"{profile.sku.value} ({profile.sm_arch.value})."
        ),
    )


def _check_doc08_interconnect_and_fabric(
    *,
    mode: Literal["mock", "live"],
    profile: HardwareProfile | None,
    stack_config: HypervisorStackConfig | None,
    env_map: Mapping[str, str],
    node_gpu_count: int,
    live_probe: _LiveHostProbe | None,
) -> DoctorCheck:
    fails: list[str] = []
    warns: list[str] = []

    raw_degraded = env_map.get("CUDA_BOX_MOCK_NVLINK_DEGRADED")
    if mode == "mock":
        degraded_str = "0" if raw_degraded is None else raw_degraded.strip()
        if not _ORDINAL_RE.fullmatch(degraded_str):
            fails.append(f"Invalid CUDA_BOX_MOCK_NVLINK_DEGRADED={raw_degraded!r}.")
        else:
            degraded_count = int(degraded_str)
            if degraded_count > 0:
                fails.append(
                    f"NVLink health check failed: {degraded_count} degraded NVLink link(s) reported."
                )
    elif live_probe is not None and live_probe.nvidia_ctl_present:
        if live_probe.is_h100_pcie_non_nvswitch and node_gpu_count > 1:
            warns.append(
                "Detected NVIDIA H100 PCIe host without NVSwitch fabric; multi-GPU collectives "
                "traverse PCIe instead of NVSwitch-4."
            )
        if live_probe.nvlink_degraded_count is not None and live_probe.nvlink_degraded_count > 0:
            fails.append(
                f"Live NVLink health check failed: {live_probe.nvlink_degraded_count} "
                "inactive/degraded NVLink link(s) reported by `nvidia-smi nvlink --status`."
            )

    if (
        profile is not None
        and profile.requires_fabric_manager_multi_gpu
        and node_gpu_count > 1
    ):
        if mode == "mock":
            fm_state = env_map.get("CUDA_BOX_MOCK_FABRICMANAGER", "active").strip().lower()
            if fm_state != "active":
                fails.append(
                    f"nvidia-fabricmanager is {fm_state!r} on multi-GPU NVSwitch SKU "
                    f"{profile.sku.value} ({node_gpu_count} GPUs); NVSwitch P2P fabric will fail."
                )
        elif live_probe is not None and live_probe.nvidia_ctl_present:
            if live_probe.fabricmanager_state is None:
                warns.append(
                    "Unable to query nvidia-fabricmanager systemd status on live multi-GPU NVSwitch host."
                )
            elif live_probe.fabricmanager_state != "active":
                fails.append(
                    f"nvidia-fabricmanager is {live_probe.fabricmanager_state!r} on multi-GPU "
                    f"NVSwitch SKU {profile.sku.value}."
                )

    if (
        profile is not None
        and profile.interconnect_fabric == InterconnectFabric.NVLINK_BRIDGE_PAIR
        and stack_config is not None
    ):
        valid_pairs = {frozenset(pair) for pair in profile.nvlink_bridge_pairs}
        partner_of: dict[int, int] = {}
        for a, b in profile.nvlink_bridge_pairs:
            partner_of[a] = b
            partner_of[b] = a

        for vm in stack_config.vms:
            if len(vm.gpu_indices) <= 1:
                continue
            gpu_set = frozenset(vm.gpu_indices)
            if len(vm.gpu_indices) == 2:
                if gpu_set not in valid_pairs:
                    fails.append(
                        f"VM {vm.vm_id}: H100 NVL split TP=2 pair {vm.gpu_indices} does not "
                        f"match a physical NVLink bridge pair {profile.nvlink_bridge_pairs}."
                    )
            else:
                unpaired = sorted(g for g in gpu_set if partner_of.get(g) not in gpu_set)
                if unpaired:
                    fails.append(
                        f"VM {vm.vm_id}: H100 NVL multi-GPU assignment {vm.gpu_indices} contains "
                        f"unpaired GPU(s) {unpaired} outside complete NVLink bridge pairs "
                        f"{profile.nvlink_bridge_pairs}."
                    )
                else:
                    pcie_bw = profile.inter_pair_pcie_bw_gbps or 128.0
                    warns.append(
                        f"VM {vm.vm_id}: H100 NVL {len(vm.gpu_indices)}-GPU island {vm.gpu_indices} "
                        f"spans multiple NVLink bridge pairs; inter-pair collectives drop to "
                        f"PCIe Gen5 ({pcie_bw:.0f} GB/s vs {profile.intra_domain_bw_gbps:.0f} GB/s "
                        "intra-pair bridge)."
                    )

    if fails:
        return DoctorCheck(
            check_id="DOC-08",
            status="FAIL",
            detail=" ".join(fails),
            remediation=(
                "Repair degraded NVLinks, start nvidia-fabricmanager on multi-GPU NVSwitch nodes "
                "('systemctl enable --now nvidia-fabricmanager'), and align H100 NVL VMs to "
                "complete bridge pairs (0,1), (2,3), (4,5), (6,7)."
            ),
        )
    if warns:
        return DoctorCheck(
            check_id="DOC-08",
            status="WARN",
            detail=" ".join(warns),
            remediation=(
                "Prefer TP=2 within single H100 NVL bridge pairs for lowest AllReduce latency, "
                "or account for 128 GB/s PCIe Gen5 inter-pair bandwidth."
            ),
        )
    fabric_name = profile.interconnect_fabric.value if profile is not None else "unknown"
    return DoctorCheck(
        check_id="DOC-08",
        status="PASS",
        detail=f"Interconnect fabric ({fabric_name}), NVLink health, and fabric manager verified.",
    )


def _check_doc09_numa(
    *,
    mode: Literal["mock", "live"],
    stack_config: HypervisorStackConfig | None,
    env_map: Mapping[str, str],
) -> DoctorCheck:
    fails: list[str] = []
    warns: list[str] = []

    if mode == "mock":
        raw_numa = env_map.get("CUDA_BOX_MOCK_NUMA_BALANCING", "0").strip()
        if raw_numa != "0":
            fails.append(
                f"kernel.numa_balancing={raw_numa!r} (expected '0'); automatic OS page migration "
                "introduces latency spikes on pinned host memory and PCIe/Engram transfers."
            )
    else:
        proc_numa = Path("/proc/sys/kernel/numa_balancing")
        if proc_numa.exists():
            try:
                val = proc_numa.read_text(encoding="utf-8").strip()
                if val != "0":
                    fails.append(
                        f"/proc/sys/kernel/numa_balancing={val!r} (expected '0')."
                    )
            except OSError as exc:
                warns.append(f"Unable to read /proc/sys/kernel/numa_balancing: {exc}.")
        else:
            warns.append(
                "/proc/sys/kernel/numa_balancing unavailable on this host OS; cannot verify NUMA balancing."
            )

    if stack_config is not None and stack_config.node_gpu_count == 8:
        for vm in stack_config.vms:
            gpu_sockets = {0 if gpu < 4 else 1 for gpu in vm.gpu_indices}
            if len(gpu_sockets) == 1:
                expected_numa = next(iter(gpu_sockets))
                if vm.numa_node != expected_numa:
                    warns.append(
                        f"VM {vm.vm_id}: GPUs {vm.gpu_indices} map to NUMA socket {expected_numa} "
                        f"(0..3 -> NUMA 0, 4..7 -> NUMA 1), but vm.numa_node={vm.numa_node}."
                    )
            elif len(vm.gpu_indices) < 8:
                warns.append(
                    f"VM {vm.vm_id}: GPU island {vm.gpu_indices} straddles NUMA 0 (0..3) and "
                    "NUMA 1 (4..7) sockets."
                )

    if fails:
        return DoctorCheck(
            check_id="DOC-09",
            status="FAIL",
            detail=" ".join(fails),
            remediation="Disable kernel NUMA balancing: sudo sysctl -w kernel.numa_balancing=0.",
        )
    if warns:
        return DoctorCheck(
            check_id="DOC-09",
            status="WARN",
            detail=" ".join(warns),
            remediation=(
                "Bind GPUs 0..3 to numa_node=0 and GPUs 4..7 to numa_node=1 on 8-GPU nodes."
            ),
        )
    return DoctorCheck(
        check_id="DOC-09",
        status="PASS",
        detail="kernel.numa_balancing=0 and NUMA socket affinity (0..3->NUMA 0, 4..7->NUMA 1) verified.",
    )


def _check_doc10_mig_graph_and_persistence(
    *,
    mode: Literal["mock", "live"],
    profile: HardwareProfile | None,
    stack_config: HypervisorStackConfig | None,
    env_map: Mapping[str, str],
    live_probe: _LiveHostProbe | None,
) -> DoctorCheck:
    warns: list[str] = []

    if stack_config is not None and profile is not None:
        for vm in stack_config.vms:
            if (
                vm.partition_mode in (PartitionMode.MIG, PartitionMode.MPS_ON_MIG)
                and vm.mig_profile is not None
                and not vm.disable_cuda_graph
            ):
                mig_spec = profile.mig_profiles.get(vm.mig_profile)
                if (
                    mig_spec is not None
                    and mig_spec.compute_slices == 1
                    and mig_spec.usable_hbm_gib <= 24.0
                    and vm.cuda_graph_max_bs > 32
                ):
                    warns.append(
                        f"VM {vm.vm_id}: 1g MIG profile {mig_spec.name!r} "
                        f"({mig_spec.usable_hbm_gib:.2f} GiB <= 24 GiB) sets "
                        f"cuda_graph_max_bs={vm.cuda_graph_max_bs} > 32 without "
                        "disable_cuda_graph=True."
                    )

    if mode == "mock":
        raw_pm = env_map.get("CUDA_BOX_MOCK_PERSISTENCE_MODE", "enabled")
        if _is_falsy(raw_pm):
            warns.append(
                f"GPU Persistence Mode is disabled (CUDA_BOX_MOCK_PERSISTENCE_MODE={raw_pm!r}); "
                "enable persistence mode to prevent driver state teardown."
            )
    elif live_probe is not None and live_probe.persistence_disabled_gpus:
        warns.append(
            f"GPU Persistence Mode disabled on GPU(s) {list(live_probe.persistence_disabled_gpus)}."
        )

    if warns:
        return DoctorCheck(
            check_id="DOC-10",
            status="WARN",
            detail=" ".join(warns),
            remediation=(
                "Cap cuda_graph_max_bs <= 32 (or set disable_cuda_graph=True) on 1g MIG slices "
                "<= 24 GiB HBM, and enable GPU Persistence Mode ('sudo nvidia-smi -pm 1')."
            ),
        )
    return DoctorCheck(
        check_id="DOC-10",
        status="PASS",
        detail="1g MIG CUDA Graph batch cap (<=32) and GPU Persistence Mode verified.",
    )


def run_doctor(
    mock_topology: str | None = None,
    stack_config: HypervisorStackConfig | None = None,
    env: Mapping[str, str] | None = None,
) -> DoctorReport:
    """Run all 10 deterministic NVIDIA Hopper/Blackwell hardware & stack health checks."""
    env_map: Mapping[str, str] = os.environ if env is None else env
    checks: list[DoctorCheck] = []
    live_probe: _LiveHostProbe | None = None

    node_gpu_count: int
    if mock_topology is not None:
        mode: Literal["mock", "live"] = "mock"
        norm_topo = _normalize_mock_topology(mock_topology)
        profile: HardwareProfile | None = get_hardware_profile(norm_topo)
        if stack_config is not None:
            node_gpu_count = int(stack_config.node_gpu_count)
        else:
            raw_count = env_map.get("CUDA_BOX_MOCK_GPU_COUNT", "8").strip()
            node_gpu_count = int(raw_count) if _ORDINAL_RE.fullmatch(raw_count) else 8
    else:
        mode = "live"
        live_probe = _probe_live_host()
        if not live_probe.nvidia_ctl_present:
            checks.append(
                DoctorCheck(
                    check_id="HOST_NVIDIA_ABSENT",
                    status="WARN",
                    detail=(
                        "/dev/nvidiactl not found on host; running offline environment and "
                        "stack validation without live NVIDIA silicon telemetry."
                    ),
                    remediation=(
                        "Run on an NVIDIA Hopper/Blackwell node with driver loaded, or pass "
                        "mock_topology='h100'|'h100nvl'|'h200'|'b200'|'b300'."
                    ),
                )
            )
        resolved_sku = (
            live_probe.detected_sku
            if live_probe.detected_sku is not None
            else (stack_config.sku if stack_config is not None else None)
        )
        profile = get_hardware_profile(resolved_sku) if resolved_sku is not None else None
        if stack_config is not None:
            node_gpu_count = int(stack_config.node_gpu_count)
        else:
            node_gpu_count = live_probe.gpu_count

    checks.extend(
        (
            _check_doc01_driver(
                mode=mode,
                profile=profile,
                stack_config=stack_config,
                env_map=env_map,
                live_probe=live_probe,
            ),
            _check_doc02_visibility(env_map=env_map, node_gpu_count=node_gpu_count),
            _check_doc03_mig(
                mode=mode,
                profile=profile,
                stack_config=stack_config,
                env_map=env_map,
                node_gpu_count=node_gpu_count,
                live_probe=live_probe,
            ),
            _check_doc04_jit_caches(
                profile=profile,
                stack_config=stack_config,
                env_map=env_map,
            ),
            _check_doc05_mps(
                profile=profile,
                stack_config=stack_config,
                env_map=env_map,
                live_probe=live_probe,
            ),
            _check_doc06_debug_killers(
                stack_config=stack_config,
                env_map=env_map,
                node_gpu_count=node_gpu_count,
            ),
            _check_doc07_kernel_contract(
                profile=profile,
                stack_config=stack_config,
            ),
            _check_doc08_interconnect_and_fabric(
                mode=mode,
                profile=profile,
                stack_config=stack_config,
                env_map=env_map,
                node_gpu_count=node_gpu_count,
                live_probe=live_probe,
            ),
            _check_doc09_numa(
                mode=mode,
                stack_config=stack_config,
                env_map=env_map,
            ),
            _check_doc10_mig_graph_and_persistence(
                mode=mode,
                profile=profile,
                stack_config=stack_config,
                env_map=env_map,
                live_probe=live_probe,
            ),
        )
    )

    if any(c.status == "FAIL" for c in checks):
        overall: CheckStatus = "FAIL"
    elif any(c.status == "WARN" for c in checks):
        overall = "WARN"
    else:
        overall = "PASS"

    return DoctorReport(
        mode=mode,
        sku=profile.sku.value if profile is not None else "UNKNOWN",
        sm_arch=profile.sm_arch.value if profile is not None else "unknown",
        overall_status=overall,
        checks=tuple(checks),
    )
