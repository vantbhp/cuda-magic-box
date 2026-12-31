# SPDX-License-Identifier: Apache-2.0
"""Unit and Gate-1 offline container tests for the static PTX/SASS auditor (RT-06)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cuda_box.planner.schema import SmArch
from cuda_box.verifier.sass_auditor import (
    CubinAuditReport,
    audit_cubin,
    audit_sass_and_resources,
    compute_hopper_blackwell_occupancy,
    main,
    parse_cuobjdump_res_usage,
    parse_ptxas_log,
    parse_sass,
)

# ---------------------------------------------------------------------------
# Realistic Hopper (sm_90a) & Blackwell (sm_100a / sm_103a) Fixtures
# ---------------------------------------------------------------------------

_CLEAN_ENGRAM_PTXAS = """
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'engram_hbm_gather' for 'sm_100a'
ptxas info    : Function properties for engram_hbm_gather
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, used 0 barriers, 0 bytes smem, 432 bytes cmem[0]
"""

_CLEAN_ENGRAM_SASS = """
	code for sm_100a
		Function : engram_hbm_gather
	.headerflags    @"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM100"
        /*0000*/                   LDC R1, c[0x0][0x28] ;                       /* 0x00000a00ff017b82 */
                                                                                /* 0x000fc40000000a00 */
        /*0010*/   [----B------]   @P0  LDG.E.EF.128 R4, desc[UR4][R2.64] ;     /* 0x0000000402047981 */
        /*0020*/                   @!P1 LDG.E.LTC128B.128 R8, [R6.64] ;         /* 0x0000000406087981 */
        /*0030*/                   FFMA R12, R4, R8, R12 ;                      /* 0x00000008040c7223 */
        /*0040*/                   STG.E.128 [R16.64], R4 ;                     /* 0x0000000410047986 */
        /*0050*/                   EXIT ;                                       /* 0x000000000000794d */
		..........
"""

_CLEAN_GLM_PTXAS = """
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'glm_loop_fused_pass_mxfp4' for 'sm_103a'
ptxas info    : Function properties for glm_loop_fused_pass_mxfp4
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, used 1 barriers, 32+0 bytes smem, 384 bytes cmem[0], 16 bytes cmem[2]
"""

_CLEAN_GLM_SASS = """
	code for sm_103a
		Function : glm_loop_fused_pass_mxfp4
	.headerflags    @"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM103"
        /*0000*/                   LDG.E.128 R4, [R2.64] ;                      /* 0x0000000002047981 */
        /*0010*/                   SHFL.BFLY PT, R4, R4, 0x10, 0x1f ;           /* 0x0000001004047389 */
        /*0020*/                   STS [R0], R4 ;                               /* 0x0000000000047388 */
        /*0030*/   [-:1:-:-:Y:4]   BAR.SYNC 0x0 ;                               /* 0x0000000000007b1d */
        /*0040*/                   LDS R8, [R0] ;                               /* 0x0000000000087984 */
        /*0050*/                   STG.E.128 [R12.64], R8 ;                     /* 0x000000000c087986 */
        /*0060*/                   EXIT ;                                       /* 0x000000000000794d */
"""

_NEGATIVE_SPILL_TRAP_PTXAS = """
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'negative_spill_trap' for 'sm_90a'
ptxas info    : Function properties for negative_spill_trap
    512 bytes stack frame, 96 bytes spill stores, 112 bytes spill loads
ptxas info    : Used 64 registers, used 0 barriers, 608 bytes lmem, 384 bytes cmem[0]
"""

_NEGATIVE_SPILL_TRAP_SASS = """
	code for sm_90a
		Function : negative_spill_trap
        /*0000*/                   LDG.E.128 R4, [R2.64] ;                      /* 0x0000000002047981 */
        /*0010*/              @P0  STL [R1+0x10], R4 ;                          /* 0x0000001001047387 */
        /*0020*/             @!P1  LDL.64 R8, [R1+0x20] ;                       /* 0x0000002001087983 */
        /*0030*/            @UP0   STL.128 [R1+0x40], R8 ;                      /* 0x0000004001087387 */
        /*0040*/                   STG.E.128 [R12.64], R8 ;                     /* 0x000000000c087986 */
        /*0050*/                   EXIT ;                                       /* 0x000000000000794d */
"""


# ---------------------------------------------------------------------------
# Unit Tests: Parsers, Regex Edge Cases, Occupancy Math, All 5 Rules, CLI
# ---------------------------------------------------------------------------


def test_clean_production_engram_and_glm_pass_all_five_rules() -> None:
    report_engram = audit_sass_and_resources(
        cubin_path="build/engram_hbm_gather_sm_100a.cubin",
        sm_arch=SmArch.SM_100A,
        sass_text=_CLEAN_ENGRAM_SASS,
        ptxas_log_text=_CLEAN_ENGRAM_PTXAS,
    )
    assert report_engram.passed is True
    assert report_engram.failed_rules == ()
    assert len(report_engram.kernels) == 1
    k = report_engram.kernels[0]
    assert k.kernel_name == "engram_hbm_gather"
    assert k.registers_per_thread == 40
    assert k.static_smem_bytes == 0
    assert k.theoretical_occupancy_pct == 75.0
    assert k.opcodes.ldg_128_ops == 2
    assert k.opcodes.stg_128_ops == 1
    assert k.opcodes.generic_ld_ops == 0
    assert k.opcodes.generic_st_ops == 0
    assert all(r.passed for r in k.rules)

    report_glm = audit_sass_and_resources(
        cubin_path="build/glm_loop_fused_pass_sm_103a.cubin",
        sm_arch=SmArch.SM_103A,
        sass_text=_CLEAN_GLM_SASS,
        ptxas_log_text=_CLEAN_GLM_PTXAS,
    )
    assert report_glm.passed is True
    kg = report_glm.kernels[0]
    assert kg.static_smem_bytes == 32
    assert kg.cmem_bytes == 400
    assert kg.barriers == 1
    assert kg.opcodes.bar_sync_ops == 1
    assert kg.opcodes.shfl_ops == 1
    assert kg.opcodes.generic_ld_ops == 0
    assert kg.opcodes.generic_st_ops == 0


def test_predicated_stl_ldl_and_negative_spill_trap_fail_only_sass02() -> None:
    report = audit_sass_and_resources(
        cubin_path="build/negative_spill_trap_sm_90a.cubin",
        sm_arch=SmArch.SM_90A,
        sass_text=_NEGATIVE_SPILL_TRAP_SASS,
        ptxas_log_text=_NEGATIVE_SPILL_TRAP_PTXAS,
    )
    assert report.passed is False
    assert report.failed_rules == ("negative_spill_trap:SASS-02",)
    k = report.kernels[0]
    assert k.stack_frame_bytes == 512
    assert k.spill_store_bytes == 96
    assert k.spill_load_bytes == 112
    assert k.lmem_bytes == 608
    assert k.opcodes.stl_ops == 2  # @P0 STL and @UP0 STL.128
    assert k.opcodes.ldl_ops == 1  # @!P1 LDL.64
    by_id = {r.rule_id: r for r in k.rules}
    assert by_id["SASS-01"].passed is True
    assert by_id["SASS-02"].passed is False
    assert by_id["SASS-03"].passed is True
    assert by_id["SASS-04"].passed is True
    assert by_id["SASS-05"].passed is True


def test_ldg_ltc128b_32bit_and_ldgsts_rejected_by_sass05() -> None:
    tricky_sass = """
	code for sm_100a
		Function : tricky_vec_kernel
        /*0000*/  LDG.E.LTC128B R4, [R2.64] ;               /* 32-bit load with 128B cache hint */
        /*0010*/  LDGSTS.E.BYPASS.LTC128B.128 [R6], [R8.64];/* async copy, NOT LDG.*.128 */
        /*0020*/  STG.E.128 [R12.64], R4 ;
        /*0030*/  EXIT ;
    """
    ptxas = """
ptxas info    : Compiling entry function 'tricky_vec_kernel' for 'sm_100a'
ptxas info    : Function properties for tricky_vec_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, used 0 barriers
    """
    detected_arch, opcodes = parse_sass(tricky_sass)
    assert detected_arch == "sm_100a"
    stats = opcodes["tricky_vec_kernel"]
    assert stats.ldg_128_ops == 0
    assert stats.ldg_other_ops == 1
    assert stats.ldgsts_ops == 1
    assert stats.generic_ld_ops == 0

    report_strict = audit_sass_and_resources(
        cubin_path="tricky.cubin",
        sm_arch=SmArch.SM_100A,
        sass_text=tricky_sass,
        ptxas_log_text=ptxas,
        allow_no_vec=False,
    )
    assert report_strict.passed is False
    assert report_strict.failed_rules == ("tricky_vec_kernel:SASS-05",)

    # With allow_no_vec=True, lack of LDG.128 is allowed because generic LD/ST == 0.
    report_relaxed = audit_sass_and_resources(
        cubin_path="tricky.cubin",
        sm_arch=SmArch.SM_100A,
        sass_text=tricky_sass,
        ptxas_log_text=ptxas,
        allow_no_vec=True,
    )
    assert report_relaxed.passed is True


def test_generic_ld_st_always_fail_sass05_even_with_allow_no_vec() -> None:
    generic_sass = """
	code for sm_100a
		Function : generic_ptr_kernel
        /*0000*/  LDG.E.128 R4, [R2.64] ;
        /*0010*/  @P0 LD.E.64 R8, [R10.64] ;
        /*0020*/  ST.E.U16 [R12.64], R8 ;
        /*0030*/  LD R14, [R16] ;
        /*0040*/  EXIT ;
    """
    ptxas = """
ptxas info    : Compiling entry function 'generic_ptr_kernel' for 'sm_100a'
ptxas info    : Function properties for generic_ptr_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, used 0 barriers
    """
    report = audit_sass_and_resources(
        cubin_path="generic.cubin",
        sm_arch=SmArch.SM_100A,
        sass_text=generic_sass,
        ptxas_log_text=ptxas,
        allow_no_vec=True,
    )
    assert report.passed is False
    assert report.failed_rules == ("generic_ptr_kernel:SASS-05",)
    k = report.kernels[0]
    assert k.opcodes.generic_ld_ops == 2
    assert k.opcodes.generic_st_ops == 1


def test_ptxas_x_plus_y_smem_and_helper_function_spills() -> None:
    ptxas = """
ptxas info    : Compiling entry function 'helper_spill_kernel' for 'sm_100a'
ptxas info    : Function properties for _Z14device_helper_v
    128 bytes stack frame, 32 bytes spill stores, 32 bytes spill loads
ptxas info    : Function properties for helper_spill_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 48 registers, used 1 barriers, 49152+16 bytes smem
    """
    parsed = parse_ptxas_log(ptxas, target_arch=SmArch.SM_100A)
    st = parsed["helper_spill_kernel"]
    assert st.stack_frame_bytes == 128
    assert st.spill_store_bytes == 32
    assert st.spill_load_bytes == 32
    assert st.static_smem_bytes == 49168  # 49152 + 16
    assert st.barriers == 1

    sass = """
	code for sm_100a
		Function : helper_spill_kernel
        /*0000*/  LDG.E.128 R4, [R2.64] ;
        /*0010*/  EXIT ;
    """
    report = audit_sass_and_resources(
        cubin_path="helper_spill.cubin",
        sm_arch=SmArch.SM_100A,
        sass_text=sass,
        ptxas_log_text=ptxas,
    )
    assert report.passed is False
    assert "helper_spill_kernel:SASS-02" in report.failed_rules
    assert "helper_spill_kernel:SASS-04" in report.failed_rules


def test_cuobjdump_res_usage_fallback() -> None:
    res_usage = """
Resource usage:
 Common:
  GLOBAL:0 CONSTANT[2]:16
 Function engram_hbm_gather:
  REG:44 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:432 TEXTURE:0 SURFACE:0 SAMPLER:0
    """
    parsed = parse_cuobjdump_res_usage(res_usage)
    assert parsed["engram_hbm_gather"].registers_per_thread == 44
    assert parsed["engram_hbm_gather"].stack_frame_bytes == 0
    assert parsed["engram_hbm_gather"].cmem_bytes == 432

    report = audit_sass_and_resources(
        cubin_path="engram.cubin",
        sm_arch=SmArch.SM_100A,
        sass_text=_CLEAN_ENGRAM_SASS,
        res_usage_text=res_usage,
    )
    assert report.resource_source == "cuobjdump_res_usage"
    assert report.passed is True


@pytest.mark.parametrize(
    ("regs", "expected_rpw", "expected_warps", "expected_occ"),
    [
        (32, 1024, 64, 100.0),
        (40, 1280, 48, 75.0),
        (48, 1536, 40, 62.5),
        (56, 1792, 32, 50.0),
        (64, 2048, 32, 50.0),
        (72, 2304, 24, 37.5),
        (80, 2560, 24, 37.5),
        (88, 2816, 16, 25.0),
        (96, 3072, 16, 25.0),
        (104, 3328, 16, 25.0),
        (128, 4096, 16, 25.0),
        (168, 5376, 8, 12.5),
        (255, 8192, 8, 12.5),
    ],
)
def test_hopper_blackwell_4_subpartition_occupancy_formula(
    regs: int,
    expected_rpw: int,
    expected_warps: int,
    expected_occ: float,
) -> None:
    rpw, active_warps, max_warps, occ = compute_hopper_blackwell_occupancy(
        registers_per_thread=regs,
        static_smem_bytes=32,
        block_size=256,
        sm_arch=SmArch.SM_100A,
    )
    assert rpw == expected_rpw
    assert active_warps == expected_warps
    assert max_warps == 64
    assert occ == expected_occ


def test_sass01_arch_mismatch_and_sass03_reg_limit() -> None:
    # sm_90a SASS audited as sm_100a -> SASS-01 failure
    bad_arch = audit_sass_and_resources(
        cubin_path="mismatch.cubin",
        sm_arch=SmArch.SM_100A,
        sass_text=_CLEAN_ENGRAM_SASS.replace("sm_100a", "sm_90a"),
        ptxas_log_text=_CLEAN_ENGRAM_PTXAS,
    )
    assert bad_arch.passed is False
    assert "engram_hbm_gather:SASS-01" in bad_arch.failed_rules

    # 136 registers exceeds default max_regs=128 (and drops occupancy below 25%) -> SASS-03 failure
    high_reg_ptxas = _CLEAN_ENGRAM_PTXAS.replace("Used 40 registers", "Used 136 registers")
    high_reg = audit_sass_and_resources(
        cubin_path="highreg.cubin",
        sm_arch=SmArch.SM_100A,
        sass_text=_CLEAN_ENGRAM_SASS,
        ptxas_log_text=high_reg_ptxas,
    )
    assert high_reg.passed is False
    assert high_reg.failed_rules == ("engram_hbm_gather:SASS-03",)

    # Explicit stricter max_regs=96 rejects 104 registers -> SASS-03 failure
    strict_reg_ptxas = _CLEAN_ENGRAM_PTXAS.replace("Used 40 registers", "Used 104 registers")
    strict_reg = audit_sass_and_resources(
        cubin_path="strictreg.cubin",
        sm_arch=SmArch.SM_100A,
        sass_text=_CLEAN_ENGRAM_SASS,
        ptxas_log_text=strict_reg_ptxas,
        max_regs=96,
    )
    assert strict_reg.passed is False
    assert strict_reg.failed_rules == ("engram_hbm_gather:SASS-03",)

    # Hopper/Blackwell BAR.SYNC.DEFER_BLOCKING must be counted as bar_sync_ops == 1
    defer_sass = _CLEAN_ENGRAM_SASS.replace(
        "EXIT ;",
        "BAR.SYNC.DEFER_BLOCKING 0x0 ;\n        /*00f0*/  EXIT ;",
    )
    defer_rep = audit_sass_and_resources(
        cubin_path="defer_bar.cubin",
        sm_arch=SmArch.SM_103A,
        sass_text=defer_sass.replace("sm_100a", "sm_103a"),
        ptxas_log_text=_CLEAN_ENGRAM_PTXAS.replace("sm_100a", "sm_103a"),
    )
    assert defer_rep.passed is True
    assert defer_rep.kernels[0].opcodes.bar_sync_ops == 1


def test_wrong_arch_ptxas_log_not_silently_accepted_and_cuobjdump_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    from cuda_box.verifier import sass_auditor

    # Auditing sm_103a SASS with a ptxas log compiled for sm_90a MUST NOT silently fall back!
    wrong_arch_ptxas = _CLEAN_ENGRAM_PTXAS.replace("sm_100a", "sm_90a")
    sm103_sass = _CLEAN_ENGRAM_SASS.replace("sm_100a", "sm_103a")
    rep = audit_sass_and_resources(
        cubin_path="engram_sm_103a.cubin",
        sm_arch=SmArch.SM_103A,
        sass_text=sm103_sass,
        ptxas_log_text=wrong_arch_ptxas,
    )
    assert rep.resource_source == "none"
    assert rep.passed is False
    assert "engram_hbm_gather:SASS-03" in rep.failed_rules

    def _raise_timeout(*_args: object, **_kwargs: object) -> object:
        raise subprocess.TimeoutExpired(cmd=["cuobjdump"], timeout=60)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    with pytest.raises(RuntimeError, match="timed out"):
        sass_auditor._run_cuobjdump(["-sass", "fake.cubin"], timeout=60)


def test_cli_pass_and_fail_with_json_export(tmp_path: Path) -> None:
    sass_file = tmp_path / "engram.sass"
    ptxas_file = tmp_path / "engram.ptxas.log"
    json_out = tmp_path / "report.json"
    sass_file.write_text(_CLEAN_ENGRAM_SASS, encoding="utf-8")
    ptxas_file.write_text(_CLEAN_ENGRAM_PTXAS, encoding="utf-8")

    rc_pass = main(
        [
            "engram.cubin",
            "--arch",
            "sm_100a",
            "--sass",
            str(sass_file),
            "--ptxas-log",
            str(ptxas_file),
            "--json",
            str(json_out),
            "--max-regs",
            "96",
            "--min-occupancy",
            "25.0",
            "--block-size",
            "256",
        ]
    )
    assert rc_pass == 0
    loaded = CubinAuditReport.model_validate_json(json_out.read_text(encoding="utf-8"))
    assert loaded.passed is True
    assert loaded.sm_arch == SmArch.SM_100A

    trap_sass = tmp_path / "trap.sass"
    trap_ptxas = tmp_path / "trap.ptxas.log"
    trap_json = tmp_path / "trap_report.json"
    trap_sass.write_text(_NEGATIVE_SPILL_TRAP_SASS, encoding="utf-8")
    trap_ptxas.write_text(_NEGATIVE_SPILL_TRAP_PTXAS, encoding="utf-8")

    rc_fail = main(
        [
            "trap.cubin",
            "--arch",
            "sm_90a",
            "--sass",
            str(trap_sass),
            "--ptxas-log",
            str(trap_ptxas),
            "--json",
            str(trap_json),
        ]
    )
    assert rc_fail == 1
    loaded_fail = CubinAuditReport.model_validate_json(trap_json.read_text(encoding="utf-8"))
    assert loaded_fail.passed is False
    assert loaded_fail.failed_rules == ("negative_spill_trap:SASS-02",)


# ---------------------------------------------------------------------------
# Gate-1 Real Compiled CUBIN Tests (CUDA 12.9 Offline Docker Container)
# ---------------------------------------------------------------------------

_IN_CUDA_CONTAINER = os.environ.get("CUDA_OFFLINE_CONTAINER") == "1"
_REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.cuda_offline_docker
@pytest.mark.skipif(
    not _IN_CUDA_CONTAINER,
    reason="Requires CUDA 12.9 offline container with compiled build/*.cubin artifacts (CUDA_OFFLINE_CONTAINER=1).",
)
@pytest.mark.parametrize("sm_arch", [SmArch.SM_90A, SmArch.SM_100A, SmArch.SM_103A])
def test_real_compiled_production_kernels_pass_sass_audit(sm_arch: SmArch) -> None:
    build_dir = _REPO_ROOT / "build"
    for stem in ("engram_hbm_gather", "glm_loop_fused_pass"):
        cubin = build_dir / f"{stem}_{sm_arch.value}.cubin"
        ptxas_log = build_dir / f"{stem}_{sm_arch.value}.ptxas.log"
        sass_file = build_dir / f"{stem}_{sm_arch.value}.sass"
        assert cubin.is_file(), f"Missing compiled cubin: {cubin}"

        report = audit_cubin(
            cubin_path=cubin,
            sm_arch=sm_arch,
            ptxas_log_path=ptxas_log if ptxas_log.is_file() else None,
            sass_path=sass_file if sass_file.is_file() else None,
        )
        assert report.passed is True, f"{stem} ({sm_arch.value}) failed: {report.failed_rules}"
        for k in report.kernels:
            assert k.stack_frame_bytes == 0
            assert k.spill_store_bytes == 0
            assert k.spill_load_bytes == 0
            assert k.lmem_bytes == 0
            assert k.opcodes.stl_ops == 0
            assert k.opcodes.ldl_ops == 0
            assert k.opcodes.generic_ld_ops == 0
            assert k.opcodes.generic_st_ops == 0
            assert k.opcodes.ldg_128_ops >= 1
            if stem == "engram_hbm_gather":
                assert k.static_smem_bytes == 0
            elif stem == "glm_loop_fused_pass":
                assert k.static_smem_bytes == 32
                assert k.opcodes.bar_sync_ops == 1
                if sm_arch in (SmArch.SM_100A, SmArch.SM_103A) and (
                    k.kernel_name.endswith("_mxfp4") or k.kernel_name.endswith("_nvfp4")
                ):
                    assert k.opcodes.fp4_cvt_ops > 0


@pytest.mark.cuda_offline_docker
@pytest.mark.skipif(
    not _IN_CUDA_CONTAINER,
    reason="Requires CUDA 12.9 offline container with compiled build/*.cubin artifacts (CUDA_OFFLINE_CONTAINER=1).",
)
@pytest.mark.parametrize("sm_arch", [SmArch.SM_90A, SmArch.SM_100A, SmArch.SM_103A])
def test_real_compiled_negative_spill_trap_fails_sass02(sm_arch: SmArch) -> None:
    build_dir = _REPO_ROOT / "build"
    cubin = build_dir / f"negative_spill_trap_{sm_arch.value}.cubin"
    ptxas_log = build_dir / f"negative_spill_trap_{sm_arch.value}.ptxas.log"
    sass_file = build_dir / f"negative_spill_trap_{sm_arch.value}.sass"
    assert cubin.is_file(), f"Missing compiled negative spill trap cubin: {cubin}"

    report = audit_cubin(
        cubin_path=cubin,
        sm_arch=sm_arch,
        ptxas_log_path=ptxas_log if ptxas_log.is_file() else None,
        sass_path=sass_file if sass_file.is_file() else None,
    )
    assert report.passed is False
    assert "negative_spill_trap:SASS-02" in report.failed_rules
    k = report.kernels[0]
    assert k.stack_frame_bytes > 0
    assert k.spill_store_bytes > 0
    assert k.spill_load_bytes > 0
    assert k.opcodes.stl_ops > 0
    assert k.opcodes.ldl_ops > 0
