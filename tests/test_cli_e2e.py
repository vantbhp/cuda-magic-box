# SPDX-License-Identifier: Apache-2.0
"""End-to-end CLI and Gate-1 hygiene/report script tests for `cuda-magic-box`."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from typer.testing import CliRunner

from cuda_box.cli import app

REPO_ROOT = Path(__file__).resolve().parent.parent
STACKS_DIR = REPO_ROOT / "configs" / "stacks"
SCRIPTS_DIR = REPO_ROOT / "scripts"

ALL_PRESETS: tuple[str, ...] = (
    "vmware_1x_h100_mig_4g3g.yaml",
    "vmware_1x_h100nvl_mig_4vm.yaml",
    "vmware_1x_h200_mps_3vm.yaml",
    "vmware_1x_b300_mps_on_mig.yaml",
    "paired_2x_h100nvl_tp2.yaml",
    "hybrid_4x_h100nvl_pair_mig_mps.yaml",
    "dual_750b_8x_b300.yaml",
    "dual_750b_8x_b200.yaml",
    "dual_750b_8x_h200_hybrid.yaml",
)

STACK_B300 = STACKS_DIR / "dual_750b_8x_b300.yaml"
STACK_B200 = STACKS_DIR / "dual_750b_8x_b200.yaml"
STACK_H200_HYBRID = STACKS_DIR / "dual_750b_8x_h200_hybrid.yaml"
STACK_H100_MIG = STACKS_DIR / "vmware_1x_h100_mig_4g3g.yaml"
STACK_H100NVL_PAIR = STACKS_DIR / "paired_2x_h100nvl_tp2.yaml"

runner = CliRunner()


def _load_script_module(script_name: str) -> ModuleType:
    script_path = SCRIPTS_DIR / script_name
    spec = importlib.util.spec_from_file_location(f"cmb_test_{script_path.stem}", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_cli_help_lists_all_subcommands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    for cmd in ("plan", "emit", "export-mesh", "doctor", "check-fallback", "audit-sass"):
        assert cmd in result.output


@pytest.mark.parametrize("preset_name", ALL_PRESETS)
def test_cli_plan_all_nine_presets_feasible_json(preset_name: str) -> None:
    preset_path = STACKS_DIR / preset_name
    assert preset_path.is_file(), f"Missing preset: {preset_path}"
    result = runner.invoke(app, ["plan", str(preset_path), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["feasible"] is True
    assert len(payload["vms"]) >= 1


def test_cli_plan_b300_strict_and_rich_render() -> None:
    res_json = runner.invoke(app, ["plan", str(STACK_B300), "--json", "--strict"])
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.stdout)
    assert payload["sku"] == "B300_SXM"
    assert payload["sm_arch"] == "sm_103a"
    assert payload["feasible"] is True
    assert payload["has_degraded_compute"] is False
    assert len(payload["vms"]) == 2

    res_rich = runner.invoke(app, ["plan", str(STACK_B300)])
    assert res_rich.exit_code == 0, res_rich.output
    assert "B300_SXM" in res_rich.output
    assert "GiB" in res_rich.output
    assert "GB" in res_rich.output


def test_cli_plan_h200_hybrid_strict_exits_2_on_degraded_compute() -> None:
    res_json = runner.invoke(app, ["plan", str(STACK_H200_HYBRID), "--json"])
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.stdout)
    assert payload["sku"] == "H200_SXM"
    assert payload["sm_arch"] == "sm_90a"
    assert payload["feasible"] is True
    assert payload["has_degraded_compute"] is True

    res_strict = runner.invoke(app, ["plan", str(STACK_H200_HYBRID), "--strict"])
    assert res_strict.exit_code == 2, res_strict.output


def test_cli_plan_sku_alias_override_triggers_oom_exit_1() -> None:
    result = runner.invoke(app, ["plan", str(STACK_B300), "--sku", "h100", "--json"])
    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    assert payload["sku"] == "H100_SXM"
    assert payload["feasible"] is False


def test_cli_emit_writes_artifacts_and_enforces_guards(tmp_path: Path) -> None:
    out_dir = tmp_path / "emitted_b300"
    res_ok = runner.invoke(
        app,
        ["emit", str(STACK_B300), "--out-dir", str(out_dir), "--format", "all"],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert (out_dir / "plan.json").is_file()
    assert (out_dir / "00_setup_hypervisor.sh").is_file()
    assert (out_dir / "01_teardown_hypervisor.sh").is_file()
    assert (out_dir / "docker-compose.yml").is_file()
    assert (out_dir / "launch_deepseek_v4_engram_750b.sh").is_file()
    assert (out_dir / "launch_glm54_loop_744b.sh").is_file()

    res_oom = runner.invoke(
        app,
        ["emit", str(STACK_B300), "--sku", "h100", "--out-dir", str(tmp_path / "oom")],
    )
    assert res_oom.exit_code == 1, res_oom.output

    res_deg = runner.invoke(
        app,
        [
            "emit",
            str(STACK_H200_HYBRID),
            "--out-dir",
            str(tmp_path / "deg"),
            "--no-allow-degraded",
        ],
    )
    assert res_deg.exit_code == 1, res_deg.output


@pytest.mark.parametrize(
    ("topology", "expected_sku", "expected_arch", "expected_status"),
    [
        ("h100", "H100_SXM", "sm_90a", "PASS"),
        ("h100nvl", "H100_NVL", "sm_90a", "PASS"),
        ("h200", "H200_SXM", "sm_90a", "PASS"),
        ("b200", "B200_SXM", "sm_100a", "PASS"),
        ("b300", "B300_SXM", "sm_103a", "WARN"),
    ],
)
def test_cli_doctor_all_mock_topologies_json(
    topology: str,
    expected_sku: str,
    expected_arch: str,
    expected_status: str,
) -> None:
    result = runner.invoke(app, ["doctor", "--mock-topology", topology, "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["mode"] == "mock"
    assert payload["sku"] == expected_sku
    assert payload["sm_arch"] == expected_arch
    assert payload["overall_status"] == expected_status
    assert len(payload["checks"]) == 10
    assert all(chk["status"] != "FAIL" for chk in payload["checks"])


def test_cli_doctor_with_stack_and_invalid_topology() -> None:
    res_ok = runner.invoke(
        app,
        ["doctor", "--mock-topology", "h100nvl", "--stack", str(STACK_H100NVL_PAIR), "--json"],
    )
    assert res_ok.exit_code == 0, res_ok.output
    payload = json.loads(res_ok.stdout)
    assert payload["overall_status"] == "PASS"

    res_bad = runner.invoke(app, ["doctor", "--mock-topology", "unknown_gpu"])
    assert res_bad.exit_code == 1


def test_cli_check_fallback_stack_and_log_strict(tmp_path: Path) -> None:
    res_stack = runner.invoke(
        app,
        ["check-fallback", "--stack", str(STACK_B300), "--strict", "--json"],
    )
    assert res_stack.exit_code == 0, res_stack.output
    stack_payload = json.loads(res_stack.stdout)
    assert stack_payload["fallback_detected"] is False
    assert stack_payload["passed"] is True
    assert stack_payload["backend_audit"]["error_count"] == 0

    clean_log = tmp_path / "clean_sglang.log"
    clean_log.write_text(
        "INFO: Attention backend selected: trtllm_mla\n"
        "INFO: GEMM runner initialized with flashinfer_cutlass and CUDA graphs enabled\n",
        encoding="utf-8",
    )
    res_clean = runner.invoke(
        app,
        [
            "check-fallback",
            "--log-file",
            str(clean_log),
            "--min-backend-hits",
            "1",
            "--strict",
            "--json",
        ],
    )
    assert res_clean.exit_code == 0, res_clean.output
    clean_payload = json.loads(res_clean.stdout)
    assert clean_payload["fallback_detected"] is False
    assert clean_payload["log_scan"]["backend_confirmed_hits"] >= 1

    bad_log = tmp_path / "fallback_sglang.log"
    bad_log.write_text(
        "WARNING: FlashInfer JIT compile failed, falling back to triton\n"
        "ERROR: CUDA graph capture failed; falling back to eager mode\n",
        encoding="utf-8",
    )
    res_bad = runner.invoke(
        app,
        ["check-fallback", "--log-file", str(bad_log), "--strict", "--json"],
    )
    assert res_bad.exit_code == 2, res_bad.output
    bad_payload = json.loads(res_bad.stdout)
    assert bad_payload["fallback_detected"] is True
    assert bad_payload["log_scan"]["fallback_count"] >= 2

    res_missing = runner.invoke(app, ["check-fallback"])
    assert res_missing.exit_code == 1


def test_anti_mockup_check_script_passes_repo_and_catches_violations(tmp_path: Path) -> None:
    mod = _load_script_module("anti_mockup_check.py")
    assert mod.main(["--root", str(REPO_ROOT)]) == 0

    # Synthetic violation tree using dynamically constructed forbidden tokens.
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "bad.py").write_text(
        "# " + "TO" + "DO: replace stub\n"
        "COLOR = '" + "#00F" + "0FF'\n"
        "KEY = '" + "nv" + "api-" + "A" * 20 + "'\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "claims.md").write_text(
        "Unmeasured 450 tok/s with TTFT: 12 ms and 3.5x speedup.\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_skip.py").write_text(
        "@" + "pytest.mark.skip(reason='unconditional')\n"
        "def test_bad():\n"
        "    assert True\n",
        encoding="utf-8",
    )

    _, violations = mod.run_anti_mockup_check(tmp_path)
    rules = {v.rule for v in violations}
    assert "PLACEHOLDER_TODO" in rules
    assert "DESIGN_HARDCODED_HEX" in rules
    assert "SECRET_NVAPI_KEY" in rules
    assert "UNMEASURED_THROUGHPUT_CLAIM" in rules
    assert "UNMEASURED_LATENCY_CLAIM" in rules
    assert "UNMEASURED_SPEEDUP_CLAIM" in rules
    assert "UNCONDITIONAL_PYTEST_SKIP" in rules
    assert mod.main(["--root", str(tmp_path)]) == 1


def test_check_spdx_script_passes_repo_and_catches_missing_header(tmp_path: Path) -> None:
    mod = _load_script_module("check_spdx.py")
    assert mod.main(["--root", str(REPO_ROOT)]) == 0

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "missing_header.py").write_text("x = 1\n", encoding="utf-8")
    assert mod.main(["--root", str(tmp_path)]) == 1


def test_generate_gate1_report_end_to_end(tmp_path: Path) -> None:
    mod = _load_script_module("generate_gate1_report.py")
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()

    (reports_dir / "provenance.json").write_text(
        json.dumps(
            {
                "timestamp_utc": "2026-01-01T00:00:00+00:00",
                "git_sha": "abc1234",
                "ci": True,
                "cuda_version": "12.9",
                "nvcc_version": "Cuda compilation tools, release 12.9",
                "cuobjdump_version": "cuobjdump release 12.9",
                "gxx_version": "g++ (Ubuntu 13.3.0)",
                "python_version": "Python 3.12.3",
                "no_dev_nvidia": True,
            }
        ),
        encoding="utf-8",
    )

    stage_lines = [
        json.dumps(
            {
                "stage": f"stage_{idx}",
                "name": f"Stage {idx}",
                "status": "PASS",
                "exit_code": 0,
                "duration_sec": 1.25,
                "detail": "ok",
            }
        )
        for idx in range(7)
    ]
    (reports_dir / "stage_results.jsonl").write_text("\n".join(stage_lines) + "\n", encoding="utf-8")

    for kernel in ("engram_hbm_gather", "glm_loop_fused_pass"):
        for arch in ("sm_90a", "sm_100a", "sm_103a"):
            payload: dict[str, Any] = {
                "cubin_path": f"build/{kernel}_{arch}.cubin",
                "arch": arch,
                "passed": True,
                "failed_rule_ids": [],
                "kernels": [
                    {
                        "kernel_name": kernel,
                        "arch": arch,
                        "registers_per_thread": 40,
                        "spill_stores_bytes": 0,
                        "spill_loads_bytes": 0,
                        "local_mem_bytes": 0,
                        "smem_bytes": 0,
                        "estimated_occupancy_pct": 75.0,
                        "opcode_stats": {"vector_global_loads": 2, "local_mem_ops": 0},
                        "passed": True,
                        "failed_rule_ids": [],
                    }
                ],
            }
            (reports_dir / f"sass_audit_{kernel}_{arch}.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )

    neg_meta: dict[str, Any] = {}
    for arch in ("sm_90a", "sm_100a", "sm_103a"):
        neg_payload: dict[str, Any] = {
            "cubin_path": f"build/negative_spill_trap_{arch}.cubin",
            "arch": arch,
            "passed": False,
            "failed_rule_ids": ["SASS-02"],
            "kernels": [
                {
                    "kernel_name": "negative_spill_trap",
                    "arch": arch,
                    "registers_per_thread": 64,
                    "spill_stores_bytes": 256,
                    "spill_loads_bytes": 256,
                    "local_mem_bytes": 512,
                    "opcode_stats": {"vector_global_loads": 0, "local_mem_ops": 16},
                    "passed": False,
                    "failed_rule_ids": ["SASS-02"],
                }
            ],
        }
        (reports_dir / f"sass_audit_negative_spill_trap_{arch}.json").write_text(
            json.dumps(neg_payload), encoding="utf-8"
        )
        neg_meta[arch] = {
            "exit_code": 1,
            "audit_exit_nonzero": True,
            "sass_02_caught": True,
            "failed_rules": ["SASS-02"],
            "verified": True,
        }
    (reports_dir / "negative_spill_checks.json").write_text(
        json.dumps(neg_meta), encoding="utf-8"
    )

    (reports_dir / "pytest_junit.xml").write_text(
        '<testsuites><testsuite name="pytest" tests="42" failures="0" errors="0" skipped="0" time="2.5"/></testsuites>\n',
        encoding="utf-8",
    )

    assert mod.main(["--reports-dir", str(reports_dir)]) == 0
    report = json.loads((reports_dir / "gate1_report.json").read_text(encoding="utf-8"))
    summary_md = (reports_dir / "gate1_summary.md").read_text(encoding="utf-8")

    assert report["gate"] == "gate1_offline_cuda"
    assert report["overall_status"] == "PASS"
    assert len(report["sass_audits"]["positive"]) == 6
    assert len(report["sass_audits"]["negative_spill_traps"]) == 3
    assert report["pytest"]["tests"] == 42
    assert "sm_90a" in summary_md
    assert "sm_100a" in summary_md
    assert "sm_103a" in summary_md
    assert "SASS-02" in summary_md

    # Removing one positive audit must flip overall_status to FAIL.
    (reports_dir / "sass_audit_engram_hbm_gather_sm_103a.json").unlink()
    assert mod.main(["--reports-dir", str(reports_dir)]) == 0
    failed_report = json.loads((reports_dir / "gate1_report.json").read_text(encoding="utf-8"))
    assert failed_report["overall_status"] == "FAIL"


@pytest.mark.parametrize("preset_name", ALL_PRESETS)
def test_cli_export_mesh_standalone_and_fragment_contract(
    preset_name: str,
    tmp_path: Path,
) -> None:
    import yaml

    preset_path = STACKS_DIR / preset_name
    out_mesh = tmp_path / f"{preset_path.stem}.mesh.yaml"
    res_mesh = runner.invoke(
        app,
        [
            "export-mesh",
            str(preset_path),
            "--node-id",
            "brev-test-01",
            "--tailscale-ip",
            "100.64.10.1",
            "--cost-tier",
            "flagship",
            "--output",
            str(out_mesh),
        ],
    )
    assert res_mesh.exit_code == 0, res_mesh.output
    raw_mesh = out_mesh.read_text(encoding="utf-8")
    assert raw_mesh.startswith("# SPDX-License-Identifier: Apache-2.0")
    doc: dict[str, Any] = yaml.safe_load(raw_mesh)

    assert doc["apiVersion"] == "magic-box-mesh/v1"
    assert doc["kind"] == "MeshConfig"
    assert doc["nodes"][0]["node_id"] == "brev-test-01"
    assert doc["nodes"][0]["vendor"] == "nvidia"
    assert doc["nodes"][0]["hypervisor"]["kind"] == "cuda-magic-box"
    assert doc["fabric_domains"][0]["collective_stack"] == "nccl"
    assert doc["fabric_domains"][0]["node_ids"] == ["brev-test-01"]
    assert len(doc["pools"]) >= 1
    for pool in doc["pools"]:
        assert pool["patch_env_var"] == "CUDA_BOX_USE_PATCH"
        assert pool["engine"] == "sglang"
        if pool["weight_dtype"] == "awq_int4":
            assert pool["require_native_quant"] is False
        for sl in pool["slices"]:
            assert sl["health_path"] == "/health"
            assert sl["metrics_path"] == "/metrics"
            assert sl["telemetry_adapter"] == "sglang_prometheus"
            assert sl["endpoint"].startswith("http://100.64.10.1:")
            assert sl["hardware_slice"]["kind"] in {
                "nvidia_exclusive",
                "nvidia_mig",
                "nvidia_mps",
                "nvidia_mps_on_mig",
            }

    # Verify --fragment mode emits magic-box-node/v1 to stdout
    res_frag = runner.invoke(
        app,
        ["export-mesh", str(preset_path), "--fragment", "--node-id", "brev-frag-01"],
    )
    assert res_frag.exit_code == 0, res_frag.output
    frag: dict[str, Any] = yaml.safe_load(res_frag.stdout)
    assert frag["schema_version"] == "magic-box-node/v1"
    assert set(frag.keys()) == {"schema_version", "fabric_domains", "nodes", "pools", "models"}
    assert frag["nodes"][0]["node_id"] == "brev-frag-01"
