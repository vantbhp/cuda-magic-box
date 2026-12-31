# SPDX-License-Identifier: Apache-2.0
"""Generate deterministic Gate-1 JSON report and GitHub Step Summary Markdown from real CUDA CI artifacts."""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

POSITIVE_TARGETS: tuple[tuple[str, str], ...] = (
    ("engram_hbm_gather", "sm_90a"),
    ("engram_hbm_gather", "sm_100a"),
    ("engram_hbm_gather", "sm_103a"),
    ("glm_loop_fused_pass", "sm_90a"),
    ("glm_loop_fused_pass", "sm_100a"),
    ("glm_loop_fused_pass", "sm_103a"),
)

NEGATIVE_ARCHS: tuple[str, ...] = ("sm_90a", "sm_100a", "sm_103a")


def _load_json_file(path: Path) -> Any:
    if not path.is_file():
        return None
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return None
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        return None


def _load_stage_results(reports_dir: Path) -> list[dict[str, Any]]:
    jsonl_path = reports_dir / "stage_results.jsonl"
    if jsonl_path.is_file():
        stages: list[dict[str, Any]] = []
        for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                stages.append(cast(dict[str, Any], item))
        return stages

    json_path = reports_dir / "stage_results.json"
    loaded = _load_json_file(json_path)
    if isinstance(loaded, list):
        return [cast(dict[str, Any], item) for item in loaded if isinstance(item, dict)]
    return []


def _pick_first(mapping: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _extract_kernel_entries(raw_report: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("kernels", "kernel_reports", "results"):
        sub = raw_report.get(key)
        if isinstance(sub, list) and sub:
            return [cast(dict[str, Any], item) for item in sub if isinstance(item, dict)]
    return [raw_report]


def _normalize_sass_row(
    fallback_kernel: str,
    arch: str,
    raw_report: dict[str, Any],
    entry: dict[str, Any],
) -> dict[str, Any]:
    raw_failed = _pick_first(
        entry,
        ("failed_rule_ids", "failed_rules"),
        None,
    )
    if isinstance(raw_failed, list):
        failed_rules = [str(r) for r in raw_failed]
    elif isinstance(entry.get("rules"), list):
        failed_rules = [
            str(r.get("rule_id"))
            for r in cast(list[Any], entry["rules"])
            if isinstance(r, dict) and not r.get("passed", True)
        ]
    else:
        top_failed = _pick_first(raw_report, ("failed_rule_ids", "failed_rules"), [])
        failed_rules = [str(r) for r in top_failed] if isinstance(top_failed, list) else []

    passed_val = _pick_first(entry, ("passed", "ok"), _pick_first(raw_report, ("passed", "ok")))
    if passed_val is None:
        status_str = str(
            _pick_first(entry, ("status",), _pick_first(raw_report, ("status",), ""))
        ).upper()
        passed = status_str == "PASS" if status_str else (len(failed_rules) == 0)
    else:
        passed = bool(passed_val)

    opcode_raw = entry.get("opcodes") or entry.get("opcode_stats")
    opcode_stats = cast(dict[str, Any], opcode_raw) if isinstance(opcode_raw, dict) else {}

    vec_loads = _pick_first(
        opcode_stats,
        ("ldg_128_ops", "vector_global_loads", "ldg_128_count", "vec_load_count"),
        _pick_first(
            entry,
            ("vector_global_loads", "vec_load_count", "ldg_128_ops", "vectorized_loads"),
        ),
    )

    local_ops = _pick_first(
        opcode_stats,
        ("local_mem_ops", "ldl_stl_ops", "spill_ops"),
        _pick_first(entry, ("local_mem_ops", "ldl_stl_ops")),
    )
    if local_ops is None and ("stl_ops" in opcode_stats or "ldl_ops" in opcode_stats):
        local_ops = int(opcode_stats.get("stl_ops", 0)) + int(opcode_stats.get("ldl_ops", 0))

    return {
        "kernel_name": str(
            _pick_first(entry, ("kernel_name", "name", "symbol_name", "symbol"), fallback_kernel)
        ),
        "arch": str(
            _pick_first(
                entry,
                ("arch", "sm_arch", "target_arch"),
                _pick_first(raw_report, ("arch", "sm_arch"), arch),
            )
        ),
        "registers_per_thread": _pick_first(
            entry,
            ("registers_per_thread", "regs_per_thread", "reg_count", "registers", "regs"),
        ),
        "spill_stores_bytes": _pick_first(
            entry, ("spill_stores_bytes", "spill_stores", "spill_store_bytes")
        ),
        "spill_loads_bytes": _pick_first(
            entry, ("spill_loads_bytes", "spill_loads", "spill_load_bytes")
        ),
        "local_mem_bytes": _pick_first(
            entry,
            ("local_mem_bytes", "lmem_bytes", "stack_frame_bytes", "local_bytes"),
        ),
        "smem_bytes": _pick_first(
            entry,
            ("smem_bytes", "shared_mem_bytes", "static_smem_bytes", "smem_static_bytes"),
        ),
        "occupancy_pct": _pick_first(
            entry,
            (
                "estimated_occupancy_pct",
                "occupancy_pct",
                "theoretical_occupancy_pct",
                "occupancy",
            ),
        ),
        "vec_load_count": vec_loads,
        "local_mem_ops": local_ops,
        "failed_rules": failed_rules,
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
    }


def _collect_positive_sass_audits(reports_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for kernel_name, arch in POSITIVE_TARGETS:
        path = reports_dir / f"sass_audit_{kernel_name}_{arch}.json"
        raw = _load_json_file(path)
        if not isinstance(raw, dict):
            rows.append(
                {
                    "kernel_name": kernel_name,
                    "arch": arch,
                    "registers_per_thread": None,
                    "spill_stores_bytes": None,
                    "spill_loads_bytes": None,
                    "local_mem_bytes": None,
                    "smem_bytes": None,
                    "occupancy_pct": None,
                    "vec_load_count": None,
                    "local_mem_ops": None,
                    "failed_rules": ["MISSING_REPORT"],
                    "status": "MISSING",
                    "passed": False,
                }
            )
            continue
        raw_dict = cast(dict[str, Any], raw)
        for entry in _extract_kernel_entries(raw_dict):
            rows.append(_normalize_sass_row(kernel_name, arch, raw_dict, entry))
    return rows


def _collect_negative_spill_audits(reports_dir: Path) -> list[dict[str, Any]]:
    meta_raw = _load_json_file(reports_dir / "negative_spill_checks.json")
    meta = cast(dict[str, Any], meta_raw) if isinstance(meta_raw, dict) else {}
    rows: list[dict[str, Any]] = []

    for arch in NEGATIVE_ARCHS:
        candidate_paths = (
            reports_dir / f"sass_audit_negative_spill_trap_{arch}.json",
            reports_dir / f"sass_audit_negative_spill_{arch}.json",
        )
        raw: Any = None
        for cand in candidate_paths:
            if cand.is_file():
                raw = _load_json_file(cand)
                break

        arch_meta_raw = meta.get(arch)
        arch_meta = cast(dict[str, Any], arch_meta_raw) if isinstance(arch_meta_raw, dict) else {}

        regs: Any = None
        spill_stores: Any = None
        spill_loads: Any = None
        local_mem_bytes: Any = None
        local_mem_ops: Any = None
        failed_rules: list[str] = []

        if isinstance(raw, dict):
            raw_dict = cast(dict[str, Any], raw)
            entries = _extract_kernel_entries(raw_dict)
            if entries:
                norm = _normalize_sass_row("negative_spill_trap", arch, raw_dict, entries[0])
                regs = norm["registers_per_thread"]
                spill_stores = norm["spill_stores_bytes"]
                spill_loads = norm["spill_loads_bytes"]
                local_mem_bytes = norm["local_mem_bytes"]
                local_mem_ops = norm["local_mem_ops"]
                failed_rules = cast(list[str], norm["failed_rules"])
            for key_name in ("failed_rule_ids", "failed_rules"):
                top_failed = raw_dict.get(key_name)
                if isinstance(top_failed, list):
                    for item in top_failed:
                        s_item = str(item)
                        if s_item not in failed_rules:
                            failed_rules.append(s_item)

        if not failed_rules and isinstance(arch_meta.get("failed_rules"), list):
            failed_rules = [str(item) for item in cast(list[Any], arch_meta["failed_rules"])]

        sass02_caught = any(
            rule == "SASS-02" or rule.startswith("SASS-02") or rule.endswith(":SASS-02")
            for rule in failed_rules
        )
        if "sass_02_caught" in arch_meta:
            sass02_caught = bool(arch_meta["sass_02_caught"])
        exit_nonzero = bool(arch_meta.get("audit_exit_nonzero", sass02_caught))
        verified = bool(arch_meta.get("verified", sass02_caught and exit_nonzero))

        rows.append(
            {
                "kernel_name": "negative_spill_trap",
                "arch": arch,
                "registers_per_thread": regs,
                "spill_stores_bytes": spill_stores,
                "spill_loads_bytes": spill_loads,
                "local_mem_bytes": local_mem_bytes,
                "local_mem_ops": local_mem_ops,
                "failed_rules": failed_rules,
                "sass_02_caught": sass02_caught,
                "audit_exit_nonzero": exit_nonzero,
                "status": "PASS" if verified else "FAIL",
                "verified": verified,
            }
        )
    return rows


def _parse_pytest_junit(junit_path: Path) -> dict[str, Any]:
    if not junit_path.is_file():
        return {
            "available": False,
            "tests": 0,
            "passed": 0,
            "failures": 0,
            "errors": 0,
            "skipped": 0,
            "duration_sec": 0.0,
        }

    tree = ET.parse(junit_path)
    root = tree.getroot()
    suites: list[ET.Element] = []
    if root.tag == "testsuite":
        suites.append(root)
    else:
        suites.extend(root.findall("testsuite"))

    total = 0
    failures = 0
    errors = 0
    skipped = 0
    duration = 0.0
    for suite in suites:
        total += int(suite.attrib.get("tests", "0"))
        failures += int(suite.attrib.get("failures", "0"))
        errors += int(suite.attrib.get("errors", "0"))
        skipped += int(suite.attrib.get("skipped", "0"))
        duration += float(suite.attrib.get("time", "0.0"))

    passed = max(0, total - failures - errors - skipped)
    return {
        "available": True,
        "tests": total,
        "passed": passed,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "duration_sec": round(duration, 3),
    }


def _fmt_cell(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:.1f}"
    return str(val)


def build_gate1_report(reports_dir: Path) -> dict[str, Any]:
    """Assemble the deterministic Gate-1 report dict from real artifacts in reports_dir."""
    provenance_raw = _load_json_file(reports_dir / "provenance.json")
    provenance = cast(dict[str, Any], provenance_raw) if isinstance(provenance_raw, dict) else {}
    stages = _load_stage_results(reports_dir)
    positive_sass = _collect_positive_sass_audits(reports_dir)
    negative_sass = _collect_negative_spill_audits(reports_dir)
    pytest_summary = _parse_pytest_junit(reports_dir / "pytest_junit.xml")

    stages_ok = bool(stages) and all(
        st.get("status") == "PASS" and int(st.get("exit_code", 1)) == 0 for st in stages
    )
    pos_ok = bool(positive_sass) and all(bool(row.get("passed")) for row in positive_sass)
    neg_ok = bool(negative_sass) and all(bool(row.get("verified")) for row in negative_sass)
    pytest_ok = (
        bool(pytest_summary["available"])
        and int(pytest_summary["tests"]) > 0
        and int(pytest_summary["failures"]) == 0
        and int(pytest_summary["errors"]) == 0
    )

    overall_pass = stages_ok and pos_ok and neg_ok and pytest_ok

    return {
        "schema_version": "1.0",
        "gate": "gate1_offline_cuda",
        "overall_status": "PASS" if overall_pass else "FAIL",
        "provenance": provenance,
        "stages": stages,
        "sass_audits": {
            "positive": positive_sass,
            "negative_spill_traps": negative_sass,
        },
        "pytest": pytest_summary,
        "verification_boundary": {
            "verified_in_gate1": [
                "CPU-only CUDA 12.9 nvcc compilation of kernels to sm_90a, sm_100a & sm_103a .cubin",
                "Static ptxas + cuobjdump SASS audit (SASS-01..SASS-05: regs, zero spill, occupancy, SMEM, LDG.E.128)",
                "Negative spill-trap self-test proving SASS-02 catches local-memory spills across all 3 SM arches",
                "Single-source host C++20 shared library numerical parity (build/libcmb_cpu_parity.so)",
                "Exact 8-slot MIG placement, MPS/MPS-on-MIG accounting, HBM/KV planner, emitter, backend/log fallback auditor, doctor & CLI E2E",
                "Static hygiene: ruff, mypy --strict, anti-mockup gate, Apache-2.0 SPDX check",
            ],
            "deferred_to_gate2_brev_silicon": [
                "Physical GPU kernel execution & Nsight Compute (ncu) hardware counters on NVIDIA Brev",
                "Live CUDA Graph capture & replay on Hopper / Blackwell runtime",
                "Live nvidia-smi MIG instance creation, MPS daemon isolation & nccl-tests scaling",
                "Measured tok/s, TTFT, TPOT, and peak live HBM telemetry under real Dual-750B weights",
            ],
        },
    }


def render_gate1_markdown(report: dict[str, Any]) -> str:
    """Render deterministic Markdown summary for reports/gate1_summary.md and $GITHUB_STEP_SUMMARY."""
    prov = cast(dict[str, Any], report.get("provenance", {}))
    stages = cast(list[dict[str, Any]], report.get("stages", []))
    sass_audits = cast(dict[str, Any], report.get("sass_audits", {}))
    pos_rows = cast(list[dict[str, Any]], sass_audits.get("positive", []))
    neg_rows = cast(list[dict[str, Any]], sass_audits.get("negative_spill_traps", []))
    pt = cast(dict[str, Any], report.get("pytest", {}))

    lines: list[str] = [
        f"# cuda-magic-box Gate-1 Offline CUDA Verification — `{report['overall_status']}`",
        "",
        "## Toolchain Provenance (CPU-Only Offline Container)",
        "",
        f"- **CUDA Version:** `{prov.get('cuda_version', 'unavailable')}`",
        f"- **nvcc:** `{prov.get('nvcc_version', 'unavailable')}`",
        f"- **cuobjdump:** `{prov.get('cuobjdump_version', 'unavailable')}`",
        f"- **Host C++ Compiler:** `{prov.get('gxx_version', 'unavailable')}`",
        f"- **Python:** `{prov.get('python_version', 'unavailable')}`",
        f"- **Git SHA:** `{prov.get('git_sha', 'unknown')}`",
        f"- **Zero `/dev/nvidia*` Verified:** `{prov.get('no_dev_nvidia', 'unverified')}`",
        "",
        "## Pipeline Stage Results",
        "",
        "| Stage | Name | Status | Exit Code | Duration (s) | Detail |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]

    if stages:
        for st in stages:
            lines.append(
                f"| `{st.get('stage', '-')}` | {st.get('name', '-')} | "
                f"**{st.get('status', '-')}** | {st.get('exit_code', '-')} | "
                f"{st.get('duration_sec', '-')} | {st.get('detail', '-')} |"
            )
    else:
        lines.append(
            "| - | No stage results recorded | **FAIL** | - | - | `stage_results.jsonl` missing |"
        )

    lines.extend(
        [
            "",
            "## Positive SASS Audit (`sm_90a` Hopper, `sm_100a` Blackwell, `sm_103a` Blackwell Ultra)",
            "",
            "| Kernel | Arch | Regs | Spill Stores (B) | Spill Loads (B) | Local Mem (B) | SMEM (B) | Occupancy (%) | Vec Loads | Status |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in pos_rows:
        lines.append(
            f"| `{row['kernel_name']}` | `{row['arch']}` | "
            f"{_fmt_cell(row['registers_per_thread'])} | "
            f"{_fmt_cell(row['spill_stores_bytes'])} | "
            f"{_fmt_cell(row['spill_loads_bytes'])} | "
            f"{_fmt_cell(row['local_mem_bytes'])} | "
            f"{_fmt_cell(row['smem_bytes'])} | "
            f"{_fmt_cell(row['occupancy_pct'])} | "
            f"{_fmt_cell(row['vec_load_count'])} | **{row['status']}** |"
        )

    lines.extend(
        [
            "",
            "## Negative Spill Trap Verification (`SASS-02` Self-Test)",
            "",
            "| Kernel | Arch | Regs | Spill Stores (B) | Local Ops | Audit Exit Non-Zero | `SASS-02` Caught | Verification |",
            "| --- | --- | ---: | ---: | ---: | --- | --- | --- |",
        ]
    )
    for row in neg_rows:
        lines.append(
            f"| `{row['kernel_name']}` | `{row['arch']}` | "
            f"{_fmt_cell(row['registers_per_thread'])} | "
            f"{_fmt_cell(row['spill_stores_bytes'])} | "
            f"{_fmt_cell(row['local_mem_ops'])} | "
            f"`{row['audit_exit_nonzero']}` | `{row['sass_02_caught']}` | **{row['status']}** |"
        )

    lines.extend(["", "## Pytest Results", ""])
    if pt.get("available"):
        lines.extend(
            [
                "| Total | Passed | Failed | Errors | Skipped | Duration (s) |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| {pt['tests']} | {pt['passed']} | {pt['failures']} | "
                f"{pt['errors']} | {pt['skipped']} | {pt['duration_sec']} |",
            ]
        )
    else:
        lines.append("_`reports/pytest_junit.xml` was not generated._")

    lines.extend(
        [
            "",
            "## Honest Gate-1 Verification Boundary",
            "",
            "> **CPU-Only Offline Scope:** All checks above executed inside a headless CUDA 12.9 container "
            "with zero physical GPUs (`/dev/nvidia*` absent). This report proves real `nvcc -cubin` codegen to "
            "`sm_90a`, `sm_100a`, and `sm_103a`, static `ptxas`/`cuobjdump` register/spill/occupancy/SMEM/vector-load "
            "compliance, negative `SASS-02` spill detection, compiled C++20 single-source numerical parity, and "
            "deterministic planner/emitter/fallback/doctor/CLI behavior.",
            ">",
            "> **Not Measured Here (Deferred to Gate 2 NVIDIA Brev Silicon):** Hardware `tok/s`, TTFT, TPOT, "
            "`ncu` hardware counters, live CUDA Graph replay, live MIG/MPS daemon enforcement, and `nccl-tests` "
            "scaling require physical NVIDIA Hopper/Blackwell silicon (see `docs/BREV_GATE2_RUNBOOK.md`).",
            "",
        ]
    )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Gate-1 JSON and Markdown reports")
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Directory containing Gate-1 stage outputs and SASS audit JSONs",
    )
    args = parser.parse_args(argv)

    reports_dir: Path = args.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    report = build_gate1_report(reports_dir)
    json_out = reports_dir / "gate1_report.json"
    md_out = reports_dir / "gate1_summary.md"

    json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_out.write_text(render_gate1_markdown(report), encoding="utf-8")

    print(
        f"generate_gate1_report: wrote {json_out} and {md_out} "
        f"(overall_status={report['overall_status']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
