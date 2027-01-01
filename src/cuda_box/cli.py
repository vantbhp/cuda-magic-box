# SPDX-License-Identifier: Apache-2.0
"""Command-line interface (`cuda-box`) for planning, emitting, diagnosing, and auditing NVIDIA GPU stacks."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from cuda_box.doctor import VALID_MOCK_TOPOLOGIES, DoctorReport, run_doctor
from cuda_box.fallback.backend_auditor import BackendAuditReport, audit_stack_backends
from cuda_box.fallback.log_scanner import LogAuditReport, scan_sglang_log
from cuda_box.hardware.profiles import resolve_sku
from cuda_box.planner.calculator import load_stack_config, plan_stack
from cuda_box.planner.emitter import emit_stack_artifacts
from cuda_box.planner.mesh_export import render_mesh_export_yaml
from cuda_box.planner.schema import (
    DEC_GB_TO_GIB,
    CudaSKU,
    Diagnostic,
    PartitionMode,
    PlanResult,
    Severity,
    SmArch,
    VmStatus,
)
from cuda_box.verifier.sass_auditor import CubinAuditReport, audit_cubin

app = typer.Typer(
    name="cuda-box",
    help=(
        "VMware for AI Inference: Mixed-Quantization GPU Hypervisor Planner (MIG/MPS/MPS-on-MIG/Static Co-Location/NVSwitch), "
        "Fallback Guard, Hardware Doctor & Offline Gate-1 SASS Auditor for NVIDIA Hopper & Blackwell "
        "(sm_90a / sm_100a / sm_103a)."
    ),
    no_args_is_help=True,
)

console = Console()
err_console = Console(stderr=True)


class EmitFormat(StrEnum):
    """Supported deployment artifact emission formats."""

    COMPOSE = "compose"
    SCRIPTS = "scripts"
    ALL = "all"


def _status_style(status: str) -> str:
    upper = status.upper()
    if upper in {"OPTIMAL", "PASS", "PASSED", "OK", "CLEAN"}:
        return f"[bold green]{upper}[/bold green]"
    if upper in {"FEASIBLE", "INFO", "SKIP", "SKIPPED"}:
        return f"[cyan]{upper}[/cyan]"
    if upper in {"TIGHT", "WARN", "WARNING", "DEGRADED_COMPUTE"}:
        return f"[bold yellow]{upper}[/bold yellow]"
    return f"[bold red]{upper}[/bold red]"


def _severity_style(severity: Severity) -> str:
    if severity == Severity.ERROR:
        return "[bold red]ERROR[/bold red]"
    if severity == Severity.WARN:
        return "[bold yellow]WARN[/bold yellow]"
    return "[cyan]INFO[/cyan]"


def _to_emit_literal(fmt: EmitFormat) -> Literal["compose", "scripts", "all"]:
    if fmt == EmitFormat.COMPOSE:
        return "compose"
    if fmt == EmitFormat.SCRIPTS:
        return "scripts"
    return "all"


def _pick_first(mapping: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _extract_bool_attr(obj: object, attr: str) -> bool | None:
    val = getattr(obj, attr, None)
    return val if isinstance(val, bool) else None


def _parse_optional_sku(sku: str | None) -> CudaSKU | None:
    if sku is None:
        return None
    return resolve_sku(sku)


def _collect_all_diagnostics(plan: PlanResult) -> list[Diagnostic]:
    seen: set[tuple[str, str, str | None, int | None, str]] = set()
    ordered: list[Diagnostic] = []
    for diag in plan.diagnostics:
        key = (diag.code, diag.severity.value, diag.vm_id, diag.gpu_index, diag.message)
        if key not in seen:
            seen.add(key)
            ordered.append(diag)
    for vm in plan.vms:
        for diag in vm.diagnostics:
            key = (diag.code, diag.severity.value, diag.vm_id, diag.gpu_index, diag.message)
            if key not in seen:
                seen.add(key)
                ordered.append(diag)
    return ordered


def _render_plan(plan: PlanResult) -> None:
    overall = "FEASIBLE" if plan.feasible else "INFEASIBLE / OOM"
    header = (
        f"[bold]Stack:[/bold] {plan.stack_name}  |  "
        f"[bold]Hardware:[/bold] {plan.node_gpu_count}x {plan.sku.value} ({plan.sm_arch.value})  |  "
        f"[bold]Isolation:[/bold] {plan.isolation_mode.value}  |  "
        f"[bold]VMs:[/bold] {len(plan.vms)}  |  "
        f"[bold]Overall:[/bold] {_status_style(overall)}"
    )
    console.print(Panel(header, title="cuda-box GPU Hypervisor Plan", expand=False))

    gpu_table = Table(title="Physical GPU Layout", show_header=True, header_style="bold")
    gpu_table.add_column("GPU", justify="right")
    gpu_table.add_column("Tenancy")
    gpu_table.add_column("MIG")
    gpu_table.add_column("MIG CGI Order")
    gpu_table.add_column("MPS Domains")
    gpu_table.add_column("Assigned VMs")

    for gp in plan.gpu_plans:
        cgi_str = ",".join(gp.mig_cgi_ordered_profiles) if gp.mig_cgi_ordered_profiles else "-"
        mps_str = ", ".join(gp.mps_domains) if gp.mps_domains else "-"
        vm_str = ", ".join(gp.assigned_vm_ids) if gp.assigned_vm_ids else "-"
        gpu_table.add_row(
            str(gp.gpu_index),
            gp.tenancy_class,
            "ON" if gp.mig_enabled else "OFF",
            cgi_str,
            mps_str,
            vm_str,
        )
    console.print(gpu_table)

    table = Table(title="AI VMs", show_header=True, header_style="bold")
    table.add_column("AI VM")
    table.add_column("Mode / Placement")
    table.add_column("Backends")
    table.add_column("Budget (GiB / GB)", justify="right")
    table.add_column("Weights (GiB / GB)", justify="right")
    table.add_column("Pre-KV %", justify="right")
    table.add_column("Avail KV (GiB)", justify="right")
    table.add_column("Max KV Tokens", justify="right")
    table.add_column("Status")

    for vm in plan.vms:
        budget_gb_dec = vm.effective_hbm_budget_gib / DEC_GB_TO_GIB
        gpu_str = ",".join(str(g) for g in vm.gpu_indices)
        placement_parts = [f"{vm.partition_mode.value} GPU[{gpu_str}] N{vm.numa_node}"]
        if vm.mig_profile:
            slot_str = f"@{vm.mig_placement_start}" if vm.mig_placement_start is not None else ""
            placement_parts.append(f"MIG {vm.mig_profile}{slot_str}")
        if (
            vm.partition_mode in (PartitionMode.MPS, PartitionMode.MPS_ON_MIG)
            and vm.mps_active_thread_pct is not None
        ):
            placement_parts.append(f"MPS {vm.mps_active_thread_pct:.0f}% SM")
        backend_str = (
            f"attn={vm.backends.attention_backend.value}\n"
            f"gemm={vm.backends.gemm_backend.value}"
        )
        if vm.backends.moe_runner_backend is not None:
            backend_str += f"\nmoe={vm.backends.moe_runner_backend.value}"

        weight_note = f"{vm.total_weights_hbm_gib:.1f} / {vm.total_weights_gb_dec:.1f}"
        if vm.engram_host_ram_gib > 0.0:
            weight_note += f"\n(+{vm.engram_host_ram_gib:.1f} GiB host)"

        table.add_row(
            f"{vm.vm_id}\n{vm.name} ({vm.sla_tier})",
            "\n".join(placement_parts),
            backend_str,
            f"{vm.effective_hbm_budget_gib:.1f} / {budget_gb_dec:.1f}",
            weight_note,
            f"{vm.pre_kv_utilization_pct:.1f}%",
            f"{vm.available_kv_gib:.1f}",
            f"{vm.max_kv_tokens:,}",
            _status_style(vm.status.value),
        )
    console.print(table)

    diagnostics = _collect_all_diagnostics(plan)
    if diagnostics:
        diag_table = Table(title="Diagnostics", show_header=True, header_style="bold")
        diag_table.add_column("Severity")
        diag_table.add_column("Code")
        diag_table.add_column("Scope")
        diag_table.add_column("Message")
        diag_table.add_column("Remediation")
        for diag in diagnostics:
            if diag.vm_id is not None:
                scope = diag.vm_id
            elif diag.gpu_index is not None:
                scope = f"gpu:{diag.gpu_index}"
            else:
                scope = "node"
            diag_table.add_row(
                _severity_style(diag.severity),
                diag.code,
                scope,
                diag.message,
                diag.remediation or "-",
            )
        console.print(diag_table)


def _has_strict_plan_warnings(plan: PlanResult) -> bool:
    if plan.has_degraded_compute:
        return True
    return any(vm.status in (VmStatus.TIGHT, VmStatus.DEGRADED_COMPUTE) for vm in plan.vms)


def _is_plan_oom(plan: PlanResult) -> bool:
    if not plan.feasible:
        return True
    return any(vm.status == VmStatus.OOM for vm in plan.vms)


@app.command("plan")
def plan_cmd(
    stack_yaml: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            help="Path to a HypervisorStackConfig YAML file.",
        ),
    ],
    sku: Annotated[
        str | None,
        typer.Option(
            "--sku",
            help=(
                "Override target NVIDIA SKU "
                "(H100_SXM|H100_NVL|H200_SXM|B200_SXM|B300_SXM|h100|h100nvl|h200|b200|b300)."
            ),
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit deterministic JSON output to stdout."),
    ] = False,
    strict: Annotated[
        bool,
        typer.Option(
            "--strict",
            help="Exit 2 when any VM is TIGHT or DEGRADED_COMPUTE.",
        ),
    ] = False,
) -> None:
    """Compute deterministic HBM, MIG/MPS placement, KV-cache, and backend plan for an NVIDIA node."""
    try:
        resolved_sku = _parse_optional_sku(sku)
        config = load_stack_config(stack_yaml)
        plan = plan_stack(config, sku_override=resolved_sku)
    except Exception as exc:
        err_console.print(f"[bold red]Plan error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(plan.model_dump_json(indent=2))
    else:
        _render_plan(plan)

    if _is_plan_oom(plan):
        raise typer.Exit(code=1)
    if strict and _has_strict_plan_warnings(plan):
        raise typer.Exit(code=2)


@app.command("emit")
def emit_cmd(
    stack_yaml: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            help="Path to a HypervisorStackConfig YAML file.",
        ),
    ],
    out_dir: Annotated[
        Path,
        typer.Option("--out-dir", help="Destination directory for emitted deployment artifacts."),
    ],
    sku: Annotated[
        str | None,
        typer.Option(
            "--sku",
            help=(
                "Override target NVIDIA SKU "
                "(H100_SXM|H100_NVL|H200_SXM|B200_SXM|B300_SXM|h100|h100nvl|h200|b200|b300)."
            ),
        ),
    ] = None,
    fmt: Annotated[
        EmitFormat,
        typer.Option(
            "--format",
            case_sensitive=False,
            help="Artifact format: compose, scripts, or all.",
        ),
    ] = EmitFormat.ALL,
    allow_degraded: Annotated[
        bool,
        typer.Option(
            "--allow-degraded/--no-allow-degraded",
            help="Permit emitting artifacts when any VM has DEGRADED_COMPUTE status.",
        ),
    ] = True,
) -> None:
    """Emit Docker Compose manifests and host MIG/MPS/launch scripts from a validated plan."""
    try:
        resolved_sku = _parse_optional_sku(sku)
        config = load_stack_config(stack_yaml)
        plan = plan_stack(config, sku_override=resolved_sku)
    except Exception as exc:
        err_console.print(f"[bold red]Config/plan error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if _is_plan_oom(plan):
        err_console.print(
            f"[bold red]Refusing to emit:[/bold red] Stack '{plan.stack_name}' is OOM / "
            f"infeasible on {plan.sku.value}."
        )
        for vm in plan.vms:
            if vm.status == VmStatus.OOM:
                err_console.print(
                    f"  - {vm.vm_id} ({vm.name}): avail KV = {vm.available_kv_gib:.1f} GiB"
                )
        raise typer.Exit(code=1)

    if not allow_degraded and plan.has_degraded_compute:
        err_console.print(
            f"[bold red]Refusing to emit:[/bold red] Stack '{plan.stack_name}' has "
            f"DEGRADED_COMPUTE VMs on {plan.sku.value} and --no-allow-degraded was requested."
        )
        raise typer.Exit(code=1)

    try:
        emitted = emit_stack_artifacts(
            config,
            plan,
            out_dir,
            fmt=_to_emit_literal(fmt),
            allow_degraded=allow_degraded,
        )
    except Exception as exc:
        err_console.print(f"[bold red]Emit error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Emitted Artifacts ({plan.sku.value} / {fmt.value})", show_header=True)
    table.add_column("File")
    for path in emitted:
        table.add_row(str(path))
    console.print(table)


@app.command("export-mesh")
def export_mesh_cmd(
    stack_yaml: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            help="Path to a HypervisorStackConfig YAML file.",
        ),
    ],
    node_id: Annotated[
        str | None,
        typer.Option(
            "--node-id",
            help="Mesh node_id slug (default: derived from SKU, e.g. cuda-b300-sxm-01).",
        ),
    ] = None,
    tailscale_ip: Annotated[
        str,
        typer.Option(
            "--tailscale-ip",
            help="Node Tailscale/private IP used for slice endpoints (default: 100.64.10.1).",
        ),
    ] = "100.64.10.1",
    cost_tier: Annotated[
        str,
        typer.Option(
            "--cost-tier",
            help="Ordinal node/pool cost tier (spot_burst|economy|workhorse|flagship).",
        ),
    ] = "flagship",
    sku: Annotated[
        str | None,
        typer.Option(
            "--sku",
            help="Optional target NVIDIA SKU override.",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional file path to write rendered YAML (prints to stdout when omitted).",
        ),
    ] = None,
    fragment: Annotated[
        bool,
        typer.Option(
            "--fragment",
            help="Emit a reusable magic-box-node/v1 node fragment instead of standalone MeshConfig.",
        ),
    ] = False,
    fail_fast_on_saturated: Annotated[
        bool,
        typer.Option(
            "--fail-fast-on-saturated/--no-fail-fast-on-saturated",
            help="Set routing.normalization.fail_fast_on_all_saturated=true in standalone MeshConfig export.",
        ),
    ] = False,
) -> None:
    """Export a validated stack plan as a magic-box-mesh/v1 MeshConfig or magic-box-node/v1 fragment."""
    try:
        resolved_sku = _parse_optional_sku(sku)
        config = load_stack_config(stack_yaml)
        plan = plan_stack(config, sku_override=resolved_sku)
        if _is_plan_oom(plan):
            err_console.print(
                f"[bold red]Refusing to export mesh:[/bold red] Stack '{plan.stack_name}' is "
                f"infeasible/OOM on {plan.sku.value}."
            )
            raise typer.Exit(code=1)
        rendered = render_mesh_export_yaml(
            config,
            plan,
            stack_config_ref=f"cuda-magic-box/configs/stacks/{stack_yaml.name}",
            node_id=node_id,
            tailscale_ip=tailscale_ip,
            cost_tier=cost_tier,
            fragment=fragment,
            fail_fast_on_saturated=fail_fast_on_saturated,
        )
    except typer.Exit:
        raise
    except Exception as exc:
        err_console.print(f"[bold red]Export-mesh error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        err_console.print(f"[bold green]Exported mesh YAML:[/bold green] {output}")
    else:
        typer.echo(rendered, nl=False)


def _render_doctor_report(report: DoctorReport) -> None:
    payload: dict[str, Any] = report.model_dump(mode="json")
    mode = str(payload.get("mode", "unknown"))
    sku = str(payload.get("sku", "unknown"))
    arch = str(_pick_first(payload, ("sm_arch", "arch"), "unknown"))
    overall_status = str(payload.get("overall_status", "UNKNOWN"))

    console.print(
        Panel(
            f"[bold]Mode:[/bold] {mode}  |  "
            f"[bold]SKU:[/bold] {sku} ({arch})  |  "
            f"[bold]Status:[/bold] {_status_style(overall_status)}",
            title="cuda-box Hardware & Topology Doctor",
            expand=False,
        )
    )

    checks_raw = payload.get("checks", [])
    checks = (
        [cast(dict[str, Any], c) for c in checks_raw if isinstance(c, dict)]
        if isinstance(checks_raw, list)
        else []
    )
    table = Table(show_header=True, header_style="bold")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail")
    table.add_column("Remediation")
    for chk in checks:
        table.add_row(
            str(chk.get("check_id", "-")),
            _status_style(str(chk.get("status", "UNKNOWN"))),
            str(chk.get("detail", "-")),
            str(chk.get("remediation") or "-"),
        )
    console.print(table)


@app.command("doctor")
def doctor_cmd(
    mock_topology: Annotated[
        str | None,
        typer.Option(
            "--mock-topology",
            help="Simulate an NVIDIA GPU topology (h100|h100nvl|h200|b200|b300).",
        ),
    ] = None,
    stack: Annotated[
        Path | None,
        typer.Option(
            "--stack",
            exists=True,
            readable=True,
            help="Optional stack YAML to validate against the detected or mock topology.",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON output to stdout."),
    ] = False,
) -> None:
    """Audit NVIDIA driver, MIG/MPS state, NVLink/NVSwitch fabric, NUMA, and runtime environment."""
    norm_mock: str | None = None
    if mock_topology is not None:
        norm_mock = mock_topology.strip().lower()
        if norm_mock not in VALID_MOCK_TOPOLOGIES:
            err_console.print(
                f"[bold red]Invalid --mock-topology:[/bold red] '{mock_topology}'. "
                f"Expected one of: {', '.join(sorted(VALID_MOCK_TOPOLOGIES))}."
            )
            raise typer.Exit(code=1)

    try:
        stack_cfg = load_stack_config(stack) if stack is not None else None
        report = run_doctor(mock_topology=norm_mock, stack_config=stack_cfg)
    except Exception as exc:
        err_console.print(f"[bold red]Doctor error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        _render_doctor_report(report)

    payload: dict[str, Any] = report.model_dump(mode="json")
    if str(payload.get("overall_status", "")).upper() == "FAIL":
        raise typer.Exit(code=1)


def _backend_report_has_fallback(
    report: BackendAuditReport,
    payload: Mapping[str, Any],
) -> bool:
    passed_prop = _extract_bool_attr(report, "passed")
    if passed_prop is not None:
        return not passed_prop
    if isinstance(payload.get("passed"), bool):
        return not bool(payload["passed"])
    for key in ("fallback_detected", "has_fallback", "has_degraded_compute"):
        if payload.get(key) is True:
            return True
    for key in ("fallback_count", "degraded_count", "error_count"):
        raw_count = payload.get(key)
        if isinstance(raw_count, int) and raw_count > 0:
            return True
    findings_raw = payload.get("findings")
    if isinstance(findings_raw, list):
        for item in findings_raw:
            if isinstance(item, dict) and str(item.get("severity", "")).upper() == "ERROR":
                return True
    return False


def _log_report_has_fallback(
    report: LogAuditReport,
    payload: Mapping[str, Any],
) -> bool:
    passed_prop = _extract_bool_attr(report, "passed")
    if passed_prop is not None:
        return not passed_prop
    if isinstance(payload.get("passed"), bool):
        return not bool(payload["passed"])
    fallback_count = payload.get("fallback_count", 0)
    pos_ok = payload.get("positive_confirmation_passed", True)
    return (isinstance(fallback_count, int) and fallback_count > 0) or (pos_ok is False)


def _render_fallback_summary(
    backend_payload: Mapping[str, Any] | None,
    log_payload: Mapping[str, Any] | None,
    fallback_detected: bool,
) -> None:
    verdict = "WARN" if fallback_detected else "PASS"
    label = "FALLBACK RISK DETECTED" if fallback_detected else "CLEAN"
    console.print(
        Panel(
            f"[bold]Fallback Guard Verdict:[/bold] {_status_style(verdict)} ({label})",
            title="cuda-box Backend & Runtime Fallback Guard",
            expand=False,
        )
    )

    if backend_payload is not None:
        b_table = Table(title="Static Backend Audit", show_header=True, header_style="bold")
        b_table.add_column("Metric")
        b_table.add_column("Value", justify="right")
        for label_text, keys in (
            ("SKU", ("sku",)),
            ("SM Arch", ("sm_arch", "arch")),
            ("VMs Audited", ("vms_audited", "vm_count", "total_vms")),
            ("Errors", ("error_count", "fallback_count")),
            ("Warnings", ("warn_count", "degraded_count")),
            ("Passed", ("passed",)),
        ):
            val = _pick_first(backend_payload, keys)
            if val is not None:
                b_table.add_row(label_text, str(val))
        console.print(b_table)

        findings_raw = backend_payload.get("findings")
        if isinstance(findings_raw, list) and findings_raw:
            f_table = Table(title="Backend Findings", show_header=True, header_style="bold")
            f_table.add_column("VM")
            f_table.add_column("Severity")
            f_table.add_column("Rule / Code")
            f_table.add_column("Message")
            for item in findings_raw:
                if not isinstance(item, dict):
                    continue
                f_table.add_row(
                    str(_pick_first(item, ("vm_id", "scope"), "node")),
                    _status_style(str(item.get("severity", "INFO"))),
                    str(_pick_first(item, ("rule_id", "code"), "-")),
                    str(_pick_first(item, ("message", "detail"), "-")),
                )
            console.print(f_table)

    if log_payload is not None:
        l_table = Table(title="SGLang Runtime Log Scan", show_header=True, header_style="bold")
        l_table.add_column("Metric")
        l_table.add_column("Value", justify="right")
        l_table.add_row("Lines Scanned", str(log_payload.get("lines_scanned", 0)))
        l_table.add_row("Hard Fallbacks", str(log_payload.get("fallback_count", 0)))
        confirmed = _pick_first(
            log_payload,
            ("backend_confirmed_hits", "confirmed_backend_hits", "confirmed_hits"),
            0,
        )
        l_table.add_row("Confirmed Backend Hits", str(confirmed))
        pos_ok = bool(log_payload.get("positive_confirmation_passed", True))
        l_table.add_row("Positive Confirmation", "PASS" if pos_ok else "FAIL")
        console.print(l_table)

        log_findings_raw = log_payload.get("findings")
        if isinstance(log_findings_raw, list) and log_findings_raw:
            lf_table = Table(title="Log Findings", show_header=True, header_style="bold")
            lf_table.add_column("Line", justify="right")
            lf_table.add_column("Severity")
            lf_table.add_column("Rule")
            lf_table.add_column("Excerpt")
            for item in log_findings_raw:
                if not isinstance(item, dict):
                    continue
                lf_table.add_row(
                    str(item.get("line_no", "-")),
                    _status_style(str(item.get("severity", "INFO"))),
                    str(_pick_first(item, ("rule_id", "code"), "-")),
                    str(_pick_first(item, ("excerpt", "message"), "-")),
                )
            console.print(lf_table)


@app.command("check-fallback")
def check_fallback_cmd(
    stack: Annotated[
        Path | None,
        typer.Option(
            "--stack",
            exists=True,
            readable=True,
            help="Stack YAML config for static CUDA backend fallback audit.",
        ),
    ] = None,
    sku: Annotated[
        str | None,
        typer.Option(
            "--sku",
            help=(
                "Optional NVIDIA SKU override for static backend audit "
                "(H100_SXM|H100_NVL|H200_SXM|B200_SXM|B300_SXM|h100|h100nvl|h200|b200|b300)."
            ),
        ),
    ] = None,
    log_file: Annotated[
        Path | None,
        typer.Option(
            "--log-file",
            exists=True,
            readable=True,
            help="SGLang runtime log file to scan for silent Triton/PyTorch/cuBLAS fallbacks.",
        ),
    ] = None,
    min_backend_hits: Annotated[
        int,
        typer.Option(
            "--min-backend-hits",
            min=0,
            help="Minimum required native CUDA backend dispatch confirmations in log scan.",
        ),
    ] = 0,
    strict: Annotated[
        bool,
        typer.Option(
            "--strict",
            help="Exit 2 when static backend fallback risks or runtime log fallbacks are detected.",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON output to stdout."),
    ] = False,
) -> None:
    """Audit static SGLang CUDA backend configuration and scan runtime logs for silent fallbacks."""
    if stack is None and log_file is None:
        err_console.print(
            "[bold red]Invalid options:[/bold red] Provide --stack and/or --log-file."
        )
        raise typer.Exit(code=1)

    if sku is not None and stack is None:
        err_console.print(
            "[bold red]Invalid options:[/bold red] --sku requires --stack."
        )
        raise typer.Exit(code=1)

    try:
        resolved_sku = _parse_optional_sku(sku)
    except Exception as exc:
        err_console.print(f"[bold red]Invalid --sku:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    backend_payload: dict[str, Any] | None = None
    log_payload: dict[str, Any] | None = None
    fallback_detected = False

    if stack is not None:
        try:
            config = load_stack_config(stack)
            backend_report = audit_stack_backends(config, sku_override=resolved_sku)
        except Exception as exc:
            err_console.print(f"[bold red]Backend audit error:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc
        backend_payload = backend_report.model_dump(mode="json")
        backend_has_fb = _backend_report_has_fallback(backend_report, backend_payload)
        backend_payload.setdefault("passed", not backend_has_fb)
        if backend_has_fb:
            fallback_detected = True

    if log_file is not None:
        try:
            log_text = log_file.read_text(encoding="utf-8", errors="replace")
            log_report = scan_sglang_log(log_text, min_backend_hits=min_backend_hits)
        except Exception as exc:
            err_console.print(f"[bold red]Log scan error:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc
        log_payload = log_report.model_dump(mode="json")
        log_has_fb = _log_report_has_fallback(log_report, log_payload)
        log_payload.setdefault("passed", not log_has_fb)
        if log_has_fb:
            fallback_detected = True

    combined: dict[str, Any] = {
        "backend_audit": backend_payload,
        "log_scan": log_payload,
        "fallback_detected": fallback_detected,
        "passed": not fallback_detected,
        "strict": strict,
    }

    if json_output:
        typer.echo(json.dumps(combined, indent=2))
    else:
        _render_fallback_summary(backend_payload, log_payload, fallback_detected)

    if strict and fallback_detected:
        raise typer.Exit(code=2)


def _sass_report_passed(report: CubinAuditReport, payload: Mapping[str, Any]) -> bool:
    passed_prop = _extract_bool_attr(report, "passed")
    if passed_prop is not None:
        return passed_prop
    if isinstance(payload.get("passed"), bool):
        return bool(payload["passed"])
    failed_raw = _pick_first(payload, ("failed_rule_ids", "failed_rules"), [])
    return not (isinstance(failed_raw, list) and len(failed_raw) > 0)


def _render_sass_audit(report: CubinAuditReport, payload: Mapping[str, Any]) -> None:
    passed = _sass_report_passed(report, payload)
    verdict = "PASS" if passed else "FAIL"
    cubin_str = str(_pick_first(payload, ("cubin_path", "path"), "<cubin>"))
    arch_str = str(_pick_first(payload, ("arch", "sm_arch"), "unknown"))

    console.print(
        Panel(
            f"[bold]CUBIN:[/bold] {cubin_str}  |  "
            f"[bold]Arch:[/bold] {arch_str}  |  "
            f"[bold]Verdict:[/bold] {_status_style(verdict)}",
            title="cuda-box Offline Gate-1 SASS Audit",
            expand=False,
        )
    )

    kernels_raw = _pick_first(payload, ("kernels", "kernel_reports", "results"), [])
    kernels = (
        [cast(dict[str, Any], k) for k in kernels_raw if isinstance(k, dict)]
        if isinstance(kernels_raw, list)
        else []
    )

    table = Table(show_header=True, header_style="bold")
    table.add_column("Kernel")
    table.add_column("Regs", justify="right")
    table.add_column("Spill St/Ld (B)", justify="right")
    table.add_column("SMEM (B)", justify="right")
    table.add_column("Occupancy %", justify="right")
    table.add_column("Vec Loads", justify="right")
    table.add_column("Failed Rules")

    for k in kernels:
        opcode_raw = k.get("opcodes") or k.get("opcode_stats")
        opcodes = cast(dict[str, Any], opcode_raw) if isinstance(opcode_raw, dict) else {}
        regs = _pick_first(k, ("registers_per_thread", "regs_per_thread", "reg_count", "regs"), "-")
        sp_st = _pick_first(k, ("spill_store_bytes", "spill_stores_bytes", "spill_stores"), 0)
        sp_ld = _pick_first(k, ("spill_load_bytes", "spill_loads_bytes", "spill_loads"), 0)
        smem = _pick_first(k, ("static_smem_bytes", "smem_bytes", "shared_mem_bytes"), 0)
        occ = _pick_first(
            k, ("theoretical_occupancy_pct", "estimated_occupancy_pct", "occupancy_pct"), "-"
        )
        occ_str = f"{occ:.1f}" if isinstance(occ, float) else str(occ)
        vec = _pick_first(
            opcodes,
            ("ldg_128_ops", "vector_global_loads", "ldg_128_count", "vec_load_count"),
            _pick_first(k, ("vector_global_loads", "vec_load_count"), "-"),
        )
        failed_raw = _pick_first(k, ("failed_rule_ids", "failed_rules"), None)
        if not isinstance(failed_raw, list) and isinstance(k.get("rules"), list):
            failed_raw = [
                str(r.get("rule_id"))
                for r in cast(list[Any], k["rules"])
                if isinstance(r, dict) and not r.get("passed", True)
            ]
        failed_str = (
            ", ".join(str(r) for r in failed_raw)
            if isinstance(failed_raw, list) and failed_raw
            else "-"
        )
        table.add_row(
            str(_pick_first(k, ("kernel_name", "name", "symbol_name"), "<kernel>")),
            str(regs),
            f"{sp_st}/{sp_ld}",
            str(smem),
            occ_str,
            str(vec),
            failed_str,
        )
    console.print(table)


@app.command("audit-sass")
def audit_sass_cmd(
    cubin_path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            help="Path to compiled CUDA .cubin binary.",
        ),
    ],
    arch: Annotated[
        SmArch,
        typer.Option(
            "--arch",
            case_sensitive=False,
            help="Target NVIDIA SM architecture (sm_90a, sm_100a, or sm_103a).",
        ),
    ],
    ptxas_log: Annotated[
        Path | None,
        typer.Option(
            "--ptxas-log",
            exists=True,
            readable=True,
            help="Optional ptxas verbose log captured during nvcc compilation.",
        ),
    ] = None,
    sass: Annotated[
        Path | None,
        typer.Option(
            "--sass",
            exists=True,
            readable=True,
            help="Optional pre-dumped cuobjdump -sass disassembly file.",
        ),
    ] = None,
    max_regs: Annotated[
        int,
        typer.Option("--max-regs", min=1, max=255, help="Maximum permitted registers per thread."),
    ] = 128,
    min_occupancy: Annotated[
        float,
        typer.Option(
            "--min-occupancy",
            min=0.0,
            max=100.0,
            help="Minimum required theoretical occupancy percentage.",
        ),
    ] = 25.0,
    block_size: Annotated[
        int,
        typer.Option(
            "--block-size",
            min=32,
            max=1024,
            help="Launch block size used for occupancy estimation.",
        ),
    ] = 256,
    allow_no_vec: Annotated[
        bool,
        typer.Option("--allow-no-vec", help="Allow kernels without 128-bit LDG.E.128 vector loads."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON output to stdout."),
    ] = False,
) -> None:
    """Audit compiled CUDA .cubin, ptxas log, and SASS disassembly for spills and occupancy."""
    try:
        report = audit_cubin(
            cubin_path,
            arch,
            ptxas_log_path=ptxas_log,
            sass_path=sass,
            max_regs=max_regs,
            min_occupancy=min_occupancy,
            block_size=block_size,
            allow_no_vec=allow_no_vec,
        )
    except Exception as exc:
        err_console.print(f"[bold red]SASS audit error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    payload: dict[str, Any] = report.model_dump(mode="json")

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        _render_sass_audit(report, payload)

    if not _sass_report_passed(report, payload):
        raise typer.Exit(code=1)
