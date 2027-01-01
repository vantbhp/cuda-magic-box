# SPDX-License-Identifier: Apache-2.0
"""Deterministic deployment artifact emitter for cuda-magic-box GPU Hypervisor plans."""

from __future__ import annotations

import json
import shlex
import stat
from pathlib import Path
from typing import Any, Literal

import yaml

from cuda_box.planner.calculator import mig_slice_env_var
from cuda_box.planner.schema import (
    HypervisorStackConfig,
    PartitionMode,
    PlanResult,
    Severity,
    VmPlanResult,
)

EmitFormat = Literal["all", "compose", "scripts"]
_VALID_FORMATS: tuple[str, ...] = ("all", "compose", "scripts")

_MIG_BASH_HELPERS: tuple[str, ...] = (
    "check_gpu_quiesced() {",
    '  local gpu_idx="$1"',
    "  local apps",
    '  if ! apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader -i "$gpu_idx" 2>&1)"; then',
    '    echo "[cuda-box] ERROR: Failed to query compute apps on GPU ${gpu_idx}: ${apps}" >&2',
    "    exit 1",
    "  fi",
    '  local trimmed="${apps//[[:space:]]/}"',
    '  if [[ -n "$trimmed" ]]; then',
    '    if [[ "${CUDA_BOX_FORCE_MIG_RESET}" == "1" ]]; then',
    '      echo "[cuda-box] WARN: Active compute processes on GPU ${gpu_idx}; continuing because CUDA_BOX_FORCE_MIG_RESET=1:" >&2',
    '      printf "%s\\n" "$apps" >&2',
    "    else",
    '      echo "[cuda-box] ERROR: GPU ${gpu_idx} has active compute processes; refusing MIG state change:" >&2',
    '      printf "%s\\n" "$apps" >&2',
    '      echo "[cuda-box] Remediation: stop workloads on GPU ${gpu_idx} or re-run with CUDA_BOX_FORCE_MIG_RESET=1." >&2',
    "      exit 1",
    "    fi",
    "  fi",
    "}",
    "",
    "query_mig_modes() {",
    '  local gpu_idx="$1"',
    "  local out",
    '  if ! out="$(nvidia-smi --query-gpu=mig.mode.current,mig.mode.pending --format=csv,noheader -i "$gpu_idx" 2>&1)"; then',
    '    echo "[cuda-box] ERROR: Failed to query MIG mode on GPU ${gpu_idx}: ${out}" >&2',
    "    exit 1",
    "  fi",
    '  printf "%s\\n" "$out" | head -n 1',
    "}",
    "",
    "verify_mig_mode_active() {",
    '  local gpu_idx="$1"',
    '  local desired="$2"',
    '  local raw cur pend',
    '  raw="$(query_mig_modes "$gpu_idx")"',
    '  cur="$(printf "%s" "$raw" | awk -F"," \'{gsub(/^[ \\t]+|[ \\t]+$/, "", $1); print tolower($1)}\')"',
    '  pend="$(printf "%s" "$raw" | awk -F"," \'{gsub(/^[ \\t]+|[ \\t]+$/, "", $2); print tolower($2)}\')"',
    '  if [[ "$cur" == "$desired" ]]; then',
    "    return 0",
    "  fi",
    '  if [[ "${CUDA_BOX_FORCE_MIG_RESET}" == "1" ]]; then',
    '    echo "[cuda-box] GPU ${gpu_idx} MIG mode is current=${cur}, pending=${pend} (want ${desired}); issuing nvidia-smi --gpu-reset -i ${gpu_idx}..."',
    '    nvidia-smi --gpu-reset -i "$gpu_idx"',
    '    raw="$(query_mig_modes "$gpu_idx")"',
    '    cur="$(printf "%s" "$raw" | awk -F"," \'{gsub(/^[ \\t]+|[ \\t]+$/, "", $1); print tolower($1)}\')"',
    '    if [[ "$cur" != "$desired" ]]; then',
    '      echo "[cuda-box] ERROR: GPU ${gpu_idx} MIG mode is still ${cur} after --gpu-reset (want ${desired})." >&2',
    "      exit 1",
    "    fi",
    "    return 0",
    "  fi",
    '  echo "[cuda-box] ERROR: GPU ${gpu_idx} requires a GPU reset to activate MIG mode (current=${cur}, pending=${pend}, desired=${desired})." >&2',
    '  echo "[cuda-box] Remediation: stop all processes using GPU ${gpu_idx} and run \'nvidia-smi --gpu-reset -i ${gpu_idx}\' (or re-run with CUDA_BOX_FORCE_MIG_RESET=1)." >&2',
    "  exit 1",
    "}",
    "",
    "destroy_existing_mig_instances() {",
    '  local gpu_idx="$1"',
    "  local lgi_out",
    '  if ! lgi_out="$(nvidia-smi mig -lgi -i "$gpu_idx" 2>&1)"; then',
    '    echo "[cuda-box] ERROR: Failed to list MIG GPU instances on GPU ${gpu_idx}: ${lgi_out}" >&2',
    "    exit 1",
    "  fi",
    '  if printf "%s\\n" "$lgi_out" | grep -qE "^\\|[[:space:]]*${gpu_idx}[[:space:]]+MIG[[:space:]]"; then',
    '    check_gpu_quiesced "$gpu_idx"',
    '    nvidia-smi mig -i "$gpu_idx" -dci',
    '    nvidia-smi mig -i "$gpu_idx" -dgi',
    "  fi",
    "}",
)

_MIG_UUID_MAPPER_PY: str = r"""
import json
import re
import sys

gpu_idx = int(sys.argv[1])
expected_specs = json.loads(sys.argv[2])
list_text = sys.argv[3]
lgi_text = sys.argv[4]

# 1. Parse `nvidia-smi -L` for GPU <gpu_idx>
list_entries = []
in_gpu = False
gpu_hdr_re = re.compile(r"^GPU\s+(\d+)\s*:")
mig_line_re = re.compile(
    r"MIG\s+(\S+)\s+Device\s+(\d+)\s*:\s*\(UUID:\s*(MIG-[A-Za-z0-9-]+)\)"
)
for raw_line in list_text.splitlines():
    m_gpu = gpu_hdr_re.match(raw_line.strip())
    if m_gpu is not None:
        in_gpu = int(m_gpu.group(1)) == gpu_idx
        continue
    if not in_gpu:
        continue
    m_mig = mig_line_re.search(raw_line)
    if m_mig is not None:
        list_entries.append(
            {
                "profile": m_mig.group(1),
                "device_id": int(m_mig.group(2)),
                "uuid": m_mig.group(3),
            }
        )

# 2. Parse `nvidia-smi mig -lgi -i <gpu_idx>` for exact (profile, gi_id, placement_start:size)
lgi_entries = []
lgi_row_re = re.compile(
    r"^\|\s*(\d+)\s+MIG\s+(\S+)\s+(\d+)\s+(\d+)\s+(\d+):(\d+)\s*\|$"
)
for raw_line in lgi_text.splitlines():
    m_row = lgi_row_re.match(raw_line.strip())
    if m_row is None:
        continue
    if int(m_row.group(1)) != gpu_idx:
        continue
    lgi_entries.append(
        {
            "profile": m_row.group(2),
            "profile_id": int(m_row.group(3)),
            "gi_id": int(m_row.group(4)),
            "start": int(m_row.group(5)),
            "size": int(m_row.group(6)),
        }
    )

if len(list_entries) != len(lgi_entries):
    sys.stderr.write(
        f"[cuda-box] ERROR: GPU {gpu_idx} MIG discovery mismatch: nvidia-smi -L found "
        f"{len(list_entries)} device(s) while nvidia-smi mig -lgi found {len(lgi_entries)} instance(s).\n"
    )
    sys.exit(1)

# Pair `-L` entries with `-lgi` rows deterministically without positional misassignment:
#   (a) exact profile-sequence order if nvidia-smi -L and -lgi enumerate identically;
#   (b) ascending GI ID order (standard NVML MIG device enumeration);
#   (c) per-profile bucket pairing sorted by (gi_id, placement_start).
paired = []
list_profiles = [e["profile"] for e in list_entries]
lgi_profiles_raw = [e["profile"] for e in lgi_entries]
lgi_by_gi = sorted(lgi_entries, key=lambda e: (e["gi_id"], e["start"]))
lgi_profiles_gi = [e["profile"] for e in lgi_by_gi]

if list_profiles == lgi_profiles_raw:
    for le, gi in zip(list_entries, lgi_entries):
        paired.append({**gi, "uuid": le["uuid"], "device_id": le["device_id"]})
elif list_profiles == lgi_profiles_gi:
    for le, gi in zip(list_entries, lgi_by_gi):
        paired.append({**gi, "uuid": le["uuid"], "device_id": le["device_id"]})
else:
    by_prof_list = {}
    for le in sorted(list_entries, key=lambda e: e["device_id"]):
        by_prof_list.setdefault(le["profile"], []).append(le)
    by_prof_lgi = {}
    for gi in lgi_by_gi:
        by_prof_lgi.setdefault(gi["profile"], []).append(gi)
    if set(by_prof_list.keys()) != set(by_prof_lgi.keys()) or any(
        len(by_prof_list[k]) != len(by_prof_lgi[k]) for k in by_prof_list
    ):
        sys.stderr.write(
            f"[cuda-box] ERROR: GPU {gpu_idx} MIG profile multiset mismatch between "
            f"nvidia-smi -L ({list_profiles}) and nvidia-smi mig -lgi ({lgi_profiles_raw}).\n"
        )
        sys.exit(1)
    for prof_name, le_list in by_prof_list.items():
        for le, gi in zip(le_list, by_prof_lgi[prof_name]):
            paired.append({**gi, "uuid": le["uuid"], "device_id": le["device_id"]})

# 3. Match each planned (env_var, profile, start) to its exact discovered MIG instance.
used_uuids = set()
assignments = []
for spec in expected_specs:
    want_prof = spec["profile"]
    want_start = int(spec["start"])
    matches = [
        inst
        for inst in paired
        if inst["profile"] == want_prof
        and inst["start"] == want_start
        and inst["uuid"] not in used_uuids
    ]
    if len(matches) != 1:
        sys.stderr.write(
            f"[cuda-box] ERROR: GPU {gpu_idx} could not uniquely match MIG slice "
            f"{spec['env_var']} (expected profile={want_prof}, placement_start={want_start}); "
            f"discovered={[(i['profile'], i['start'], i['uuid']) for i in paired]}.\n"
        )
        sys.exit(1)
    chosen = matches[0]
    used_uuids.add(chosen["uuid"])
    assignments.append((spec["env_var"], chosen["uuid"]))

for env_var, uuid in assignments:
    print(f"{env_var}={uuid}")
""".strip()


def _write_executable(path: Path, content: str) -> None:
    """Write a UTF-8 script and mark it executable (0755)."""
    path.write_text(content, encoding="utf-8")
    path.chmod(
        stat.S_IRWXU
        | stat.S_IRGRP
        | stat.S_IXGRP
        | stat.S_IROTH
        | stat.S_IXOTH
    )


def _vm_http_port(vm_res: VmPlanResult) -> str:
    """Extract the bound HTTP port string from a VM's launch command."""
    port_idx = vm_res.launch_command.index("--port")
    return vm_res.launch_command[port_idx + 1]


def _render_setup_hypervisor_sh(config: HypervisorStackConfig, plan: PlanResult) -> str:
    """Render 00_setup_hypervisor.sh with MIG quiesce/reset guards, exact UUID mapping, MPS & staged boot."""
    lines: list[str] = [
        "#!/usr/bin/env bash",
        "# SPDX-License-Identifier: Apache-2.0",
        f"# Auto-generated by cuda-magic-box for stack: {plan.stack_name} ({plan.sku.value} / {plan.sm_arch.value})",
        "set -euo pipefail",
        "",
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        'ENV_FILE="${CUDA_BOX_ENV_FILE:-$SCRIPT_DIR/.env.cuda_box}"',
        'CUDA_BOX_SKIP_MIG_APPLY="${CUDA_BOX_SKIP_MIG_APPLY:-0}"',
        'CUDA_BOX_FORCE_MIG_RESET="${CUDA_BOX_FORCE_MIG_RESET:-0}"',
        'CUDA_BOX_START_VMS="${CUDA_BOX_START_VMS:-0}"',
        'CUDA_BOX_HEALTH_TIMEOUT_SEC="${CUDA_BOX_HEALTH_TIMEOUT_SEC:-600}"',
        ': > "$ENV_FILE"',
        "",
        *_MIG_BASH_HELPERS,
        "",
        'echo "[cuda-box] Enabling NVIDIA persistence mode and disabling kernel NUMA auto-balancing..."',
        "nvidia-smi -pm 1",
        "sysctl -w kernel.numa_balancing=0 || true",
        "",
        'echo "[cuda-box] Recording host NUMA CPU affinity masks in $ENV_FILE..."',
    ]

    numa_nodes = sorted({vm_res.numa_node for vm_res in plan.vms})
    for numa_node in numa_nodes:
        lines.extend(
            [
                f'if [[ -r /sys/devices/system/node/node{numa_node}/cpulist ]]; then',
                f'  CUDA_BOX_NUMA{numa_node}_CPUS="$(tr -d \'\\n\' < /sys/devices/system/node/node{numa_node}/cpulist)"',
                "else",
                f'  CUDA_BOX_NUMA{numa_node}_CPUS="0-$(( $(nproc 2>/dev/null || echo 1) - 1 ))"',
                "fi",
                f'printf "CUDA_BOX_NUMA{numa_node}_CPUS=%s\\n" "${{CUDA_BOX_NUMA{numa_node}_CPUS}}" >> "$ENV_FILE"',
            ]
        )
    lines.extend(["", 'echo "[cuda-box] Creating isolated SM-keyed JIT cache directories..."'])

    jit_dirs: list[str] = []
    for vm_res in plan.vms:
        for env_key in (
            "FLASHINFER_WORKSPACE_BASE",
            "DG_JIT_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "CUDA_CACHE_PATH",
        ):
            val = vm_res.env_vars.get(env_key)
            if val:
                jit_dirs.append(val)
    if jit_dirs:
        quoted_dirs = " ".join(shlex.quote(d) for d in jit_dirs)
        lines.append(f"mkdir -p {quoted_dirs}")
    lines.append("")

    # Configure non-MIG GPUs first, then MIG_HOST GPUs with quiesce & reset guards.
    for gpu_plan in plan.gpu_plans:
        g = gpu_plan.gpu_index
        if not gpu_plan.mig_enabled:
            lines.extend(
                [
                    'if [[ "${CUDA_BOX_SKIP_MIG_APPLY}" == "1" ]]; then',
                    f'  echo "[cuda-box] GPU {g} ({gpu_plan.tenancy_class}): skipping MIG disable (CUDA_BOX_SKIP_MIG_APPLY=1)."',
                    "else",
                    f'  echo "[cuda-box] GPU {g} ({gpu_plan.tenancy_class}): verifying MIG is disabled..."',
                    f'  GPU{g}_MODES="$(query_mig_modes {g})"',
                    f'  GPU{g}_CUR="$(printf "%s" "$GPU{g}_MODES" | awk -F"," \'{{gsub(/^[ \\t]+|[ \\t]+$/, "", $1); print tolower($1)}}\')"',
                    f'  GPU{g}_PEND="$(printf "%s" "$GPU{g}_MODES" | awk -F"," \'{{gsub(/^[ \\t]+|[ \\t]+$/, "", $2); print tolower($2)}}\')"',
                    f'  if [[ "$GPU{g}_CUR" != "disabled" || "$GPU{g}_PEND" != "disabled" ]]; then',
                    f"    check_gpu_quiesced {g}",
                    f"    nvidia-smi -i {g} -mig 0",
                    f"    verify_mig_mode_active {g} disabled",
                    "  fi",
                    "fi",
                    "",
                ]
            )
            continue

        cgi_specs = [
            f"{placement.profile_name}:{placement.placement_start}"
            for placement in gpu_plan.mig_placements
        ]
        cgi_csv = ",".join(cgi_specs)
        expected_specs_json = json.dumps(
            [
                {
                    "env_var": mig_slice_env_var(g, placement.slice_id),
                    "profile": placement.profile_name,
                    "start": placement.placement_start,
                }
                for placement in gpu_plan.mig_placements
            ],
            separators=(",", ":"),
        )
        lines.extend(
            [
                'if [[ "${CUDA_BOX_SKIP_MIG_APPLY}" == "1" ]]; then',
                f'  echo "[cuda-box] GPU {g} (MIG_HOST): skipping MIG apply (CUDA_BOX_SKIP_MIG_APPLY=1); discovering existing MIG slices..."',
                "else",
                f'  echo "[cuda-box] GPU {g} (MIG_HOST): enabling MIG and creating slices [{cgi_csv}]..."',
                f'  GPU{g}_MODES="$(query_mig_modes {g})"',
                f'  GPU{g}_CUR="$(printf "%s" "$GPU{g}_MODES" | awk -F"," \'{{gsub(/^[ \\t]+|[ \\t]+$/, "", $1); print tolower($1)}}\')"',
                f'  GPU{g}_PEND="$(printf "%s" "$GPU{g}_MODES" | awk -F"," \'{{gsub(/^[ \\t]+|[ \\t]+$/, "", $2); print tolower($2)}}\')"',
                f'  if [[ "$GPU{g}_CUR" != "enabled" || "$GPU{g}_PEND" != "enabled" ]]; then',
                f"    check_gpu_quiesced {g}",
                f"    nvidia-smi -i {g} -mig 1",
                "  fi",
                f"  verify_mig_mode_active {g} enabled",
                f"  destroy_existing_mig_instances {g}",
                f"  check_gpu_quiesced {g}",
                f"  nvidia-smi mig -i {g} -cgi {shlex.quote(cgi_csv)} -C",
                "fi",
                f'if ! GPU{g}_LIST_OUT="$(nvidia-smi -L 2>&1)"; then',
                f'  echo "[cuda-box] ERROR: nvidia-smi -L failed on GPU {g}: ${{GPU{g}_LIST_OUT}}" >&2',
                "  exit 1",
                "fi",
                f'if ! GPU{g}_LGI_OUT="$(nvidia-smi mig -lgi -i {g} 2>&1)"; then',
                f'  echo "[cuda-box] ERROR: nvidia-smi mig -lgi -i {g} failed: ${{GPU{g}_LGI_OUT}}" >&2',
                "  exit 1",
                "fi",
                f'GPU{g}_MIG_MAP="$(python3 - {g} {shlex.quote(expected_specs_json)} "$GPU{g}_LIST_OUT" "$GPU{g}_LGI_OUT" <<\'PY\'',
                _MIG_UUID_MAPPER_PY,
                "PY",
                ')"',
                'while IFS="=" read -r mig_key mig_val; do',
                '  [[ -z "$mig_key" ]] && continue',
                '  export "${mig_key}=${mig_val}"',
                '  printf "%s=%s\\n" "$mig_key" "$mig_val" >> "$ENV_FILE"',
                f'done <<< "$GPU{g}_MIG_MAP"',
                "",
            ]
        )

    # Start isolated nvidia-cuda-mps-control daemons per MPS / MPS_ON_MIG domain with readiness check.
    mps_domains = [
        dom
        for dom in plan.memory_domains
        if dom.partition_mode in (PartitionMode.MPS, PartitionMode.MPS_ON_MIG)
    ]
    if mps_domains:
        lines.append('echo "[cuda-box] Starting isolated NVIDIA MPS control daemons..."')
        for dom in mps_domains:
            gpu = dom.gpu_indices[0]
            pipe_dir = f"{config.mps_pipe_root.rstrip('/')}/{dom.domain_id}"
            log_dir = f"{pipe_dir}/log"
            q_pipe = shlex.quote(pipe_dir)
            q_log = shlex.quote(log_dir)

            if dom.partition_mode == PartitionMode.MPS_ON_MIG:
                assert dom.mig_slice_id is not None
                env_name = mig_slice_env_var(gpu, dom.mig_slice_id)
                cuda_vis_expr = f'"${{{env_name}}}"'
            else:
                cuda_vis_expr = shlex.quote(str(gpu))

            lines.extend(
                [
                    f"mkdir -p {q_pipe} {q_log}",
                    f"echo quit | CUDA_MPS_PIPE_DIRECTORY={q_pipe} nvidia-cuda-mps-control 2>/dev/null || true",
                    (
                        f"CUDA_DEVICE_ORDER=PCI_BUS_ID "
                        f"CUDA_VISIBLE_DEVICES={cuda_vis_expr} "
                        f"CUDA_MPS_PIPE_DIRECTORY={q_pipe} "
                        f"CUDA_MPS_LOG_DIRECTORY={q_log} "
                        "nvidia-cuda-mps-control -d"
                    ),
                    f"if ! echo get_server_list | CUDA_MPS_PIPE_DIRECTORY={q_pipe} nvidia-cuda-mps-control >/dev/null 2>&1; then",
                    f'  echo "[cuda-box] ERROR: MPS control daemon failed readiness check for {dom.domain_id} ({pipe_dir})." >&2',
                    "  exit 1",
                    "fi",
                ]
            )
        lines.append("")

    lines.append('echo "[cuda-box] Hypervisor host setup complete. MIG UUID & NUMA map written to $ENV_FILE"')

    has_staged_boot = any(
        vm_res.startup_stage > 0 or bool(vm_res.depends_on_vms) for vm_res in plan.vms
    )
    if has_staged_boot:
        stages: dict[int, list[VmPlanResult]] = {}
        for vm_res in sorted(plan.vms, key=lambda v: (v.startup_stage, v.boot_order)):
            stages.setdefault(vm_res.startup_stage, []).append(vm_res)

        lines.extend(
            [
                "",
                "wait_for_vm_health() {",
                '  local vm_id="$1"',
                '  local health_url="$2"',
                '  local timeout_sec="${CUDA_BOX_HEALTH_TIMEOUT_SEC:-600}"',
                "  local elapsed=0",
                '  echo "[cuda-box] Waiting for ${vm_id} (${health_url}) to return HTTP 200..."',
                '  while ! curl -sf "$health_url" >/dev/null 2>&1; do',
                "    if (( elapsed >= timeout_sec )); then",
                '      echo "[cuda-box] ERROR: Timed out waiting for ${vm_id} on ${health_url} after ${timeout_sec}s." >&2',
                "      return 1",
                "    fi",
                "    sleep 2",
                "    elapsed=$(( elapsed + 2 ))",
                "  done",
                '  echo "[cuda-box] ${vm_id} is healthy (HTTP 200)."',
                "}",
                "",
                "start_ordered_stack() {",
            ]
        )
        for stage_idx in sorted(stages):
            stage_vms = stages[stage_idx]
            stage_desc = (
                "TP > 1 multi-GPU primary VMs (must reach /health HTTP 200 before TP = 1 co-tenants)"
                if stage_idx == 0
                else f"dependent co-tenant stage {stage_idx}"
            )
            lines.append(f"  # Startup stage {stage_idx}: {stage_desc}")
            lines.append(
                f'  echo "[cuda-box] Starting stage {stage_idx} VM(s): '
                f'{", ".join(v.vm_id for v in stage_vms)}..."'
            )
            for vm_res in stage_vms:
                lines.append(f'  "$SCRIPT_DIR/launch_{vm_res.vm_id}.sh" &')
            for vm_res in stage_vms:
                http_port = _vm_http_port(vm_res)
                lines.append(
                    f'  wait_for_vm_health {shlex.quote(vm_res.vm_id)} '
                    f'{shlex.quote(f"http://127.0.0.1:{http_port}/health")}'
                )
        lines.extend(
            [
                "}",
                "",
                'if [[ "${CUDA_BOX_START_VMS}" == "1" || "${1:-}" == "--start-vms" ]]; then',
                "  start_ordered_stack",
                "fi",
            ]
        )

    return "\n".join(lines) + "\n"


def _render_teardown_hypervisor_sh(config: HypervisorStackConfig, plan: PlanResult) -> str:
    """Render idempotent 01_teardown_hypervisor.sh to stop MPS daemons and safely restore MIG state."""
    lines: list[str] = [
        "#!/usr/bin/env bash",
        "# SPDX-License-Identifier: Apache-2.0",
        f"# Auto-generated idempotent hypervisor teardown for stack: {plan.stack_name} ({plan.sku.value})",
        "set -euo pipefail",
        "",
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        'ENV_FILE="${CUDA_BOX_ENV_FILE:-$SCRIPT_DIR/.env.cuda_box}"',
        'CUDA_BOX_SKIP_MIG_RESET="${CUDA_BOX_SKIP_MIG_RESET:-0}"',
        'CUDA_BOX_FORCE_MIG_RESET="${CUDA_BOX_FORCE_MIG_RESET:-0}"',
        "",
        *_MIG_BASH_HELPERS,
        "",
    ]

    mps_domains = [
        dom
        for dom in plan.memory_domains
        if dom.partition_mode in (PartitionMode.MPS, PartitionMode.MPS_ON_MIG)
    ]
    if mps_domains:
        lines.append('echo "[cuda-box] Stopping isolated NVIDIA MPS control daemons..."')
        for dom in mps_domains:
            pipe_dir = f"{config.mps_pipe_root.rstrip('/')}/{dom.domain_id}"
            q_pipe = shlex.quote(pipe_dir)
            lines.append(
                f"echo quit | CUDA_MPS_PIPE_DIRECTORY={q_pipe} nvidia-cuda-mps-control 2>/dev/null || true"
            )
        lines.append("")

    mig_gpus = [gp.gpu_index for gp in plan.gpu_plans if gp.mig_enabled]
    if mig_gpus:
        lines.append('if [[ "${CUDA_BOX_SKIP_MIG_RESET}" == "1" ]]; then')
        lines.append('  echo "[cuda-box] Skipping MIG teardown (CUDA_BOX_SKIP_MIG_RESET=1)."')
        lines.append("else")
        for g in mig_gpus:
            lines.extend(
                [
                    f'  echo "[cuda-box] GPU {g}: tearing down MIG instances and restoring MIG=0..."',
                    f"  destroy_existing_mig_instances {g}",
                    f'  GPU{g}_MODES="$(query_mig_modes {g})"',
                    f'  GPU{g}_CUR="$(printf "%s" "$GPU{g}_MODES" | awk -F"," \'{{gsub(/^[ \\t]+|[ \\t]+$/, "", $1); print tolower($1)}}\')"',
                    f'  GPU{g}_PEND="$(printf "%s" "$GPU{g}_MODES" | awk -F"," \'{{gsub(/^[ \\t]+|[ \\t]+$/, "", $2); print tolower($2)}}\')"',
                    f'  if [[ "$GPU{g}_CUR" != "disabled" || "$GPU{g}_PEND" != "disabled" ]]; then',
                    f"    check_gpu_quiesced {g}",
                    f"    nvidia-smi -i {g} -mig 0",
                    f"    verify_mig_mode_active {g} disabled",
                    "  fi",
                ]
            )
        lines.append("fi")
        lines.append("")

    lines.extend(
        [
            'rm -f "$ENV_FILE"',
            'echo "[cuda-box] Hypervisor teardown complete."',
        ]
    )
    return "\n".join(lines) + "\n"


def _render_docker_compose(config: HypervisorStackConfig, plan: PlanResult) -> str:
    """Render hardened Compose v2 docker-compose.yml with loopback bind, healthcheck, depends_on & NUMA cpuset."""
    services: dict[str, dict[str, Any]] = {}

    for vm_res in sorted(plan.vms, key=lambda v: v.boot_order):
        is_mig = vm_res.partition_mode in (PartitionMode.MIG, PartitionMode.MPS_ON_MIG)
        is_mps = vm_res.partition_mode in (PartitionMode.MPS, PartitionMode.MPS_ON_MIG)
        gpu_count = len(vm_res.gpu_indices)

        if is_mig:
            slice_id = vm_res.mig_slice_id or vm_res.vm_id
            mig_ref = f"${{{mig_slice_env_var(vm_res.gpu_indices[0], slice_id)}}}"
            nvidia_visible = mig_ref
            device_ids = [mig_ref]
        else:
            nvidia_visible = ",".join(str(g) for g in vm_res.gpu_indices)
            device_ids = [str(g) for g in vm_res.gpu_indices]

        # Inside the container, NVIDIA Container Toolkit remaps exposed GPUs to 0..N-1.
        container_cuda_visible = ",".join(str(i) for i in range(gpu_count))
        api_key_env = "VLLM_API_KEY" if vm_res.engine == "vllm" else "SGLANG_API_KEY"

        env_map: dict[str, str] = {
            "NVIDIA_VISIBLE_DEVICES": nvidia_visible,
            "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
            "CUDA_VISIBLE_DEVICES": container_cuda_visible,
            api_key_env: f"${{{api_key_env}:-}}",
        }
        for key, value in vm_res.env_vars.items():
            if key == "CUDA_VISIBLE_DEVICES":
                continue
            env_map[key] = value

        jit_base = f"{config.jit_cache_root.rstrip('/')}/{plan.sm_arch.value}/{vm_res.vm_id}"
        volumes: list[str] = [f"{jit_base}:{jit_base}"]
        if is_mps:
            mps_pipe_dir = vm_res.env_vars["CUDA_MPS_PIPE_DIRECTORY"]
            volumes.append(f"{mps_pipe_dir}:{mps_pipe_dir}")

        http_port = _vm_http_port(vm_res)
        use_host_ipc = is_mps or (
            vm_res.partition_mode in (PartitionMode.EXCLUSIVE, PartitionMode.STATIC_COLOCATED)
            and gpu_count > 1
        )

        # Wrapper injects optional --api-key when API key env var is non-empty without passing empty key.
        compose_cmd: list[str] = [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            (
                f'if [[ -n "${{{api_key_env}:-}}" ]]; then '
                f'exec "$@" --api-key "${{{api_key_env}}}"; '
                'else exec "$@"; fi'
            ),
            "--",
            *vm_res.launch_command,
        ]

        service_def: dict[str, Any] = {
            "image": vm_res.container_image or plan.cuda_image,
            "container_name": f"cuda-box-{vm_res.vm_id}",
            "cpuset": f"${{CUDA_BOX_NUMA{vm_res.numa_node}_CPUS:-0}}",
            "ports": [f"${{CUDA_BOX_BIND_HOST:-127.0.0.1}}:{http_port}:{http_port}"],
            "environment": env_map,
            "volumes": volumes,
            "command": compose_cmd,
            "healthcheck": {
                "test": [
                    "CMD-SHELL",
                    (
                        f"python3 -c \"import urllib.request; "
                        f"urllib.request.urlopen('http://127.0.0.1:{http_port}/health', timeout=3)\""
                    ),
                ],
                "interval": "15s",
                "timeout": "5s",
                "retries": 5,
                "start_period": "60s",
            },
            "deploy": {
                "resources": {
                    "reservations": {
                        "devices": [
                            {
                                "driver": "nvidia",
                                "device_ids": device_ids,
                                "capabilities": ["gpu"],
                            }
                        ]
                    }
                }
            },
            "restart": "unless-stopped",
        }
        if vm_res.depends_on_vms:
            service_def["depends_on"] = {
                dep_id: {"condition": "service_healthy"}
                for dep_id in vm_res.depends_on_vms
            }
        if use_host_ipc:
            service_def["ipc"] = "host"
        else:
            service_def["shm_size"] = "4gb"

        services[vm_res.vm_id] = service_def

    compose_doc: dict[str, Any] = {"services": services}
    header = (
        "# SPDX-License-Identifier: Apache-2.0\n"
        f"# Auto-generated by cuda-magic-box for stack: {plan.stack_name} ({plan.sku.value})\n"
        "# Run 00_setup_hypervisor.sh first, then: docker compose --env-file .env.cuda_box up -d\n"
    )
    body = yaml.safe_dump(compose_doc, sort_keys=False, default_flow_style=False)
    return header + body


def _render_launch_script(
    vm_res: VmPlanResult,
    vm_ports: dict[str, str] | None = None,
) -> str:
    """Render host-executable launch_<vm_id>.sh with .env.cuda_box sourcing, dependency wait, MPS ordinal fix & NUMA pinning."""
    is_mig = vm_res.partition_mode == PartitionMode.MIG
    is_mps = vm_res.partition_mode == PartitionMode.MPS
    is_mps_on_mig = vm_res.partition_mode == PartitionMode.MPS_ON_MIG
    api_key_env = "VLLM_API_KEY" if vm_res.engine == "vllm" else "SGLANG_API_KEY"

    lines: list[str] = [
        "#!/usr/bin/env bash",
        "# SPDX-License-Identifier: Apache-2.0",
        f"# Launch script for AI VM: {vm_res.vm_id} ({vm_res.name}) [engine={vm_res.engine}, stage={vm_res.startup_stage}]",
        "set -euo pipefail",
        "",
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        'ENV_FILE="${CUDA_BOX_ENV_FILE:-$SCRIPT_DIR/.env.cuda_box}"',
        'if [[ -f "$ENV_FILE" ]]; then',
        "  set -a",
        '  # shellcheck disable=SC1090',
        '  source "$ENV_FILE"',
        "  set +a",
        "fi",
        "",
    ]

    if vm_res.depends_on_vms and vm_ports:
        lines.extend(
            [
                "# Enforce deterministic shared-GPU boot order (wait for earlier TP > 1 / co-tenant /health HTTP 200)",
                'if [[ "${CUDA_BOX_SKIP_DEPENDENCY_WAIT:-0}" != "1" ]]; then',
                '  _cmb_timeout="${CUDA_BOX_HEALTH_TIMEOUT_SEC:-600}"',
            ]
        )
        for dep_id in vm_res.depends_on_vms:
            dep_port = vm_ports.get(dep_id)
            if dep_port is None:
                continue
            dep_url = f"http://127.0.0.1:{dep_port}/health"
            lines.extend(
                [
                    "  _cmb_elapsed=0",
                    f'  echo "[cuda-box] {vm_res.vm_id} waiting for prerequisite {dep_id} ({dep_url})..."',
                    f"  while ! curl -sf {shlex.quote(dep_url)} >/dev/null 2>&1; do",
                    '    if (( _cmb_elapsed >= _cmb_timeout )); then',
                    f'      echo "[cuda-box] ERROR: Timed out waiting for {dep_id} ({dep_url})." >&2',
                    "      exit 1",
                    "    fi",
                    "    sleep 2",
                    "    _cmb_elapsed=$(( _cmb_elapsed + 2 ))",
                    "  done",
                ]
            )
        lines.extend(["fi", ""])

    if vm_res.engine == "sglang" and vm_res.env_vars.get("SGLANG_ALLOW_LOCAL_MEDIA_FILES") == "0":
        lines.append(
            "# Safe-by-default: local filesystem media reads disabled (SGLANG_ALLOW_LOCAL_MEDIA_FILES=0)"
        )
    elif vm_res.engine == "vllm" and "--allowed-local-media-path" not in vm_res.launch_command:
        lines.append(
            "# Safe-by-default: local filesystem media access disabled (allow_local_media_files=false)"
        )

    jit_dirs = [
        vm_res.env_vars[k]
        for k in (
            "FLASHINFER_WORKSPACE_BASE",
            "DG_JIT_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "CUDA_CACHE_PATH",
        )
        if k in vm_res.env_vars
    ]
    if jit_dirs:
        lines.append("mkdir -p " + " ".join(shlex.quote(d) for d in jit_dirs))

    for key, value in vm_res.env_vars.items():
        if key == "CUDA_VISIBLE_DEVICES":
            continue
        lines.append(f"export {key}={shlex.quote(value)}")

    if is_mig:
        slice_id = vm_res.mig_slice_id or vm_res.vm_id
        mig_var = mig_slice_env_var(vm_res.gpu_indices[0], slice_id)
        lines.append(
            f'export CUDA_VISIBLE_DEVICES="${{{mig_var}:?Run 00_setup_hypervisor.sh to populate .env.cuda_box}}"'
        )
    elif is_mps_on_mig:
        slice_id = vm_res.mig_slice_id or vm_res.vm_id
        mig_var = mig_slice_env_var(vm_res.gpu_indices[0], slice_id)
        lines.append(
            f': "${{{mig_var}:?Run 00_setup_hypervisor.sh to populate .env.cuda_box}}"'
        )
        lines.append(
            f"# MPS-on-MIG daemon scopes physical GPU {vm_res.gpu_indices[0]} MIG slice to ordinal 0"
        )
        lines.append("export CUDA_VISIBLE_DEVICES='0'")
    elif is_mps:
        lines.append(
            f"# Host MPS daemon scopes physical GPU {vm_res.gpu_indices[0]} to remapped ordinal 0 "
            "(matching CUDA_MPS_PINNED_DEVICE_MEM_LIMIT='0=...')"
        )
        lines.append("export CUDA_VISIBLE_DEVICES='0'")
    else:
        phys_gpus = ",".join(str(g) for g in vm_res.gpu_indices)
        lines.append(f"export CUDA_VISIBLE_DEVICES={shlex.quote(phys_gpus)}")

    cmd_str = " ".join(shlex.quote(tok) for tok in vm_res.launch_command)
    lines.extend(["", f"set -- {cmd_str}"])

    if vm_res.engine == "sglang" and "--cuda-graph-max-bs-decode" in vm_res.launch_command:
        lines.extend(
            [
                "# Auto-detect SGLang >= 1.0 --cuda-graph-max-bs-decode vs legacy --cuda-graph-max-bs",
                'if [[ "${CUDA_BOX_SKIP_FLAG_PROBE:-0}" != "1" ]] && command -v python3 >/dev/null 2>&1; then',
                '  if ! python3 -m sglang.launch_server --help 2>&1 | grep -q -- "--cuda-graph-max-bs-decode"; then',
                "    _cmb_rewritten=()",
                '    for _cmb_tok in "$@"; do',
                '      if [[ "$_cmb_tok" == "--cuda-graph-max-bs-decode" ]]; then',
                '        _cmb_rewritten+=("--cuda-graph-max-bs")',
                "      else",
                '        _cmb_rewritten+=("$_cmb_tok")',
                "      fi",
                "    done",
                '    set -- "${_cmb_rewritten[@]}"',
                "  fi",
                "fi",
            ]
        )

    lines.extend(
        [
            f'if [[ -n "${{{api_key_env}:-}}" ]]; then',
            f'  set -- "$@" --api-key "${{{api_key_env}}}"',
            "fi",
            "",
            "if command -v numactl >/dev/null 2>&1; then",
            f'  exec numactl --cpunodebind={vm_res.numa_node} --membind={vm_res.numa_node} "$@"',
            "else",
            '  exec "$@"',
            "fi",
        ]
    )
    return "\n".join(lines) + "\n"


def emit_stack_artifacts(
    config: HypervisorStackConfig,
    plan: PlanResult,
    out_dir: Path | str,
    fmt: EmitFormat = "all",
    allow_degraded: bool = True,
) -> list[Path]:
    """Emit verified deployment artifacts (plan.json, setup/teardown scripts, compose, launch scripts).

    Refuses with ValueError if the plan is infeasible or contains degraded compute
    when allow_degraded=False.
    """
    if fmt not in _VALID_FORMATS:
        raise ValueError(f"Unsupported emit format {fmt!r}; expected one of {_VALID_FORMATS}.")

    if not plan.feasible:
        errors = [
            f"{d.code}: {d.message}"
            for d in plan.diagnostics
            if d.severity == Severity.ERROR
        ]
        summary = "; ".join(errors) if errors else "plan marked infeasible"
        raise ValueError(f"Refusing to emit artifacts for infeasible plan {plan.stack_name!r}: {summary}")

    if plan.has_degraded_compute and not allow_degraded:
        degraded_vms = [v.vm_id for v in plan.vms if v.backends.is_degraded_compute]
        raise ValueError(
            f"Refusing to emit artifacts for stack {plan.stack_name!r} because allow_degraded=False "
            f"and VMs {degraded_vms} run in degraded compute mode on {plan.sm_arch.value}."
        )

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    emitted: list[Path] = []

    plan_json_path = target_dir / "plan.json"
    plan_json_path.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    emitted.append(plan_json_path)

    setup_sh_path = target_dir / "00_setup_hypervisor.sh"
    _write_executable(setup_sh_path, _render_setup_hypervisor_sh(config, plan))
    emitted.append(setup_sh_path)

    teardown_sh_path = target_dir / "01_teardown_hypervisor.sh"
    _write_executable(teardown_sh_path, _render_teardown_hypervisor_sh(config, plan))
    emitted.append(teardown_sh_path)

    if fmt in ("compose", "all"):
        compose_path = target_dir / "docker-compose.yml"
        compose_path.write_text(_render_docker_compose(config, plan), encoding="utf-8")
        emitted.append(compose_path)

    if fmt in ("scripts", "all"):
        vm_ports = {vm_res.vm_id: _vm_http_port(vm_res) for vm_res in plan.vms}
        for vm_res in plan.vms:
            script_path = target_dir / f"launch_{vm_res.vm_id}.sh"
            _write_executable(script_path, _render_launch_script(vm_res, vm_ports=vm_ports))
            emitted.append(script_path)

    return emitted
