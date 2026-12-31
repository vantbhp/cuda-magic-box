#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Gate-1 Offline CUDA 12.9 Verification Runner (CPU-only, zero /dev/nvidia*).
# Deliberately non-short-circuiting (`set -uo pipefail`) so Stage 7 ALWAYS emits
# reports/gate1_report.json and reports/gate1_summary.md before exiting with overall_rc.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p build reports

STAGE_LOG="reports/stage_results.jsonl"
PROVENANCE_JSON="reports/provenance.json"
NEG_META_JSON="reports/negative_spill_checks.json"
: > "${STAGE_LOG}"
printf '{}\n' > "${NEG_META_JSON}"

NVCC="${NVCC:-nvcc}"
CUOBJDUMP="${CUOBJDUMP:-cuobjdump}"
GXX="${GXX:-g++}"

overall_rc=0

now_sec() {
    python3 -c 'import time; print(f"{time.monotonic():.3f}")'
}

elapsed_sec() {
    python3 - "$1" "$2" <<'PY'
import sys
start = float(sys.argv[1])
end = float(sys.argv[2])
print(f"{max(0.0, end - start):.3f}")
PY
}

record_stage() {
    local stage_id="$1"
    local stage_name="$2"
    local rc="$3"
    local dur="$4"
    local detail="$5"
    python3 - "${STAGE_LOG}" "${stage_id}" "${stage_name}" "${rc}" "${dur}" "${detail}" <<'PY'
import json
import sys
from pathlib import Path

log_path, stage_id, name, rc_s, dur_s, detail = sys.argv[1:7]
rc = int(rc_s)
entry = {
    "stage": stage_id,
    "name": name,
    "status": "PASS" if rc == 0 else "FAIL",
    "exit_code": rc,
    "duration_sec": float(dur_s),
    "detail": detail,
}
with Path(log_path).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(entry) + "\n")
PY
    if [ "${rc}" -ne 0 ]; then
        overall_rc=1
    fi
}

echo "=================================================================="
echo " cuda-magic-box Gate-1 Offline CUDA Verification"
echo "=================================================================="

# ------------------------------------------------------------------
# Stage 0: Toolchain Provenance & Editable Package Install
# ------------------------------------------------------------------
echo "[Stage 0] Recording toolchain provenance & installing editable package..."
t0="$(now_sec)"
stage0_rc=0
stage0_detail="CUDA offline toolchain verified & editable install succeeded"

no_dev_nvidia=true
if compgen -G "/dev/nvidia*" >/dev/null; then
    no_dev_nvidia=false
    stage0_rc=1
    stage0_detail="ERROR: /dev/nvidia* device detected; Gate-1 offline runner must be CPU-only"
fi

nvcc_ver="$("${NVCC}" --version 2>/dev/null | tr '\n' ' ' | sed 's/[[:space:]]\+/ /g; s/[[:space:]]$//' || echo "missing")"
cuobjdump_ver="$("${CUOBJDUMP}" --version 2>/dev/null | tr '\n' ' ' | sed 's/[[:space:]]\+/ /g; s/[[:space:]]$//' || echo "missing")"
gxx_ver="$("${GXX}" --version 2>/dev/null | head -n 1 || echo "missing")"
python_ver="$(python3 --version 2>&1 || echo "missing")"
cuda_ver="${CUDA_VERSION:-12.9}"

python3 - "${PROVENANCE_JSON}" "${cuda_ver}" "${nvcc_ver}" "${cuobjdump_ver}" "${gxx_ver}" "${python_ver}" "${no_dev_nvidia}" "${GIT_SHA:-unknown}" "${CI:-false}" <<'PY'
import datetime as dt
import json
import platform
import sys
from pathlib import Path

(
    out_path,
    cuda_ver,
    nvcc_ver,
    cuobjdump_ver,
    gxx_ver,
    python_ver,
    no_nvidia_s,
    git_sha,
    ci_s,
) = sys.argv[1:10]
payload = {
    "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    "git_sha": git_sha,
    "ci": ci_s.lower() == "true",
    "cuda_version": cuda_ver,
    "nvcc_version": nvcc_ver,
    "cuobjdump_version": cuobjdump_ver,
    "gxx_version": gxx_ver,
    "python_version": python_ver,
    "platform": platform.platform(),
    "no_dev_nvidia": no_nvidia_s == "true",
}
Path(out_path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

python3 -m pip install --no-deps --no-build-isolation -e .
pip_rc=$?
if [ "${pip_rc}" -ne 0 ]; then
    stage0_rc="${pip_rc}"
    stage0_detail="Editable package pip install failed (rc=${pip_rc})"
fi

t1="$(now_sec)"
record_stage "stage_0" "Provenance & Editable Install" "${stage0_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage0_detail}"

# ------------------------------------------------------------------
# Stage 1: Cross-Compile CUDA Kernels -> .cubin, .ptxas.log, .sass
# ------------------------------------------------------------------
echo "[Stage 1] Cross-compiling CUDA kernels for sm_90a, sm_100a & sm_103a..."
t0="$(now_sec)"
stage1_rc=0
stage1_ok=0
stage1_total=0
stage1_failed_items=""

for kernel in engram_hbm_gather glm_loop_fused_pass negative_spill_trap; do
    for arch in sm_90a sm_100a sm_103a; do
        cc="${arch#sm_}"
        stage1_total=$((stage1_total + 1))
        cubin="build/${kernel}_${arch}.cubin"
        ptxas_log="build/${kernel}_${arch}.ptxas.log"
        sass="build/${kernel}_${arch}.sass"
        echo "  -> Compiling kernels/${kernel}.cu -> ${cubin}"
        "${NVCC}" \
            -cubin \
            -O3 \
            -std=c++20 \
            -gencode="arch=compute_${cc},code=${arch}" \
            --fmad=false \
            --ftz=false \
            --prec-div=true \
            --prec-sqrt=true \
            --ptxas-options=-v \
            -Ikernels \
            "kernels/${kernel}.cu" \
            -o "${cubin}" > "${ptxas_log}" 2>&1
        c_rc=$?
        if [ "${c_rc}" -eq 0 ]; then
            "${CUOBJDUMP}" -sass "${cubin}" > "${sass}"
            d_rc=$?
            if [ "${d_rc}" -eq 0 ] && [ -s "${sass}" ]; then
                stage1_ok=$((stage1_ok + 1))
            else
                stage1_rc=1
                stage1_failed_items="${stage1_failed_items} ${kernel}_${arch}(cuobjdump:${d_rc})"
            fi
        else
            stage1_rc=1
            stage1_failed_items="${stage1_failed_items} ${kernel}_${arch}(nvcc:${c_rc})"
            cat "${ptxas_log}" >&2 || true
        fi
    done
done

stage1_detail="${stage1_ok}/${stage1_total} CUBIN targets compiled with ptxas.log & SASS disassembly"
if [ "${stage1_rc}" -ne 0 ]; then
    stage1_detail="${stage1_detail}; failures:${stage1_failed_items}"
fi
t1="$(now_sec)"
record_stage "stage_1" "CUDA Cross-Compile (sm_90a / sm_100a / sm_103a)" "${stage1_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage1_detail}"

# ------------------------------------------------------------------
# Stage 2: Build Host C++20 CPU Parity Shared Library
# ------------------------------------------------------------------
echo "[Stage 2] Building host C++20 CPU parity bridge (build/libcmb_cpu_parity.so)..."
t0="$(now_sec)"
"${GXX}" \
    -std=c++20 \
    -O2 \
    -ffp-contract=off \
    -fno-fast-math \
    -shared \
    -fPIC \
    -Ikernels \
    kernels/cpu_parity_bridge.cpp \
    -o build/libcmb_cpu_parity.so
stage2_rc=$?
if [ "${stage2_rc}" -eq 0 ]; then
    stage2_detail="Built build/libcmb_cpu_parity.so with -ffp-contract=off -fno-fast-math"
else
    stage2_detail="Host C++20 parity build failed (rc=${stage2_rc})"
fi
t1="$(now_sec)"
record_stage "stage_2" "Host C++20 CPU Parity Bridge" "${stage2_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage2_detail}"

# ------------------------------------------------------------------
# Stage 3: Positive SASS Audit (6 targets: 2 kernels x 3 SM arches)
# ------------------------------------------------------------------
echo "[Stage 3] Running positive SASS audit on sm_90a, sm_100a & sm_103a CUBINs..."
t0="$(now_sec)"
stage3_rc=0
stage3_ok=0
stage3_total=0
stage3_failures=""

for kernel in engram_hbm_gather glm_loop_fused_pass; do
    for arch in sm_90a sm_100a sm_103a; do
        stage3_total=$((stage3_total + 1))
        cubin="build/${kernel}_${arch}.cubin"
        ptxas_log="build/${kernel}_${arch}.ptxas.log"
        sass="build/${kernel}_${arch}.sass"
        out_json="reports/sass_audit_${kernel}_${arch}.json"
        if [ ! -f "${cubin}" ]; then
            stage3_rc=1
            stage3_failures="${stage3_failures} ${kernel}_${arch}(missing_cubin)"
            continue
        fi
        python3 -m cuda_box audit-sass \
            "${cubin}" \
            --arch "${arch}" \
            --ptxas-log "${ptxas_log}" \
            --sass "${sass}" \
            --json > "${out_json}"
        a_rc=$?
        if [ "${a_rc}" -eq 0 ] && [ -s "${out_json}" ]; then
            stage3_ok=$((stage3_ok + 1))
        else
            stage3_rc=1
            stage3_failures="${stage3_failures} ${kernel}_${arch}(rc=${a_rc})"
        fi
    done
done

stage3_detail="${stage3_ok}/${stage3_total} positive SASS audits passed"
if [ "${stage3_rc}" -ne 0 ]; then
    stage3_detail="${stage3_detail}; failures:${stage3_failures}"
fi
t1="$(now_sec)"
record_stage "stage_3" "Positive SASS Audit (6 targets)" "${stage3_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage3_detail}"

# ------------------------------------------------------------------
# Stage 4: Negative Spill Trap Audit (MUST fail with SASS-02 on 3 arches)
# ------------------------------------------------------------------
echo "[Stage 4] Running negative spill trap audit (expect non-zero + SASS-02)..."
t0="$(now_sec)"
stage4_rc=0
stage4_ok=0
stage4_total=0
stage4_failures=""

for arch in sm_90a sm_100a sm_103a; do
    stage4_total=$((stage4_total + 1))
    cubin="build/negative_spill_trap_${arch}.cubin"
    ptxas_log="build/negative_spill_trap_${arch}.ptxas.log"
    sass="build/negative_spill_trap_${arch}.sass"
    out_json="reports/sass_audit_negative_spill_trap_${arch}.json"
    if [ ! -f "${cubin}" ]; then
        stage4_rc=1
        stage4_failures="${stage4_failures} ${arch}(missing_cubin)"
        continue
    fi
    python3 -m cuda_box audit-sass \
        "${cubin}" \
        --arch "${arch}" \
        --ptxas-log "${ptxas_log}" \
        --sass "${sass}" \
        --allow-no-vec \
        --json > "${out_json}"
    neg_rc=$?

    check_ok="$(python3 - "${NEG_META_JSON}" "${arch}" "${neg_rc}" "${out_json}" <<'PY'
import json
import sys
from pathlib import Path

meta_path, arch, neg_rc_s, report_path_s = sys.argv[1:5]
neg_rc = int(neg_rc_s)
report_path = Path(report_path_s)

has_sass02 = False
failed_rules_found: list[str] = []
if report_path.is_file():
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        candidates = []
        if isinstance(data, dict):
            candidates.append(data)
            for key in ("kernels", "kernel_reports", "results"):
                sub = data.get(key)
                if isinstance(sub, list):
                    candidates.extend(item for item in sub if isinstance(item, dict))
        for item in candidates:
            for key_name in ("failed_rule_ids", "failed_rules"):
                fr = item.get(key_name)
                if isinstance(fr, list):
                    for rule in fr:
                        r_str = str(rule)
                        if r_str not in failed_rules_found:
                            failed_rules_found.append(r_str)
                        if r_str == "SASS-02" or r_str.startswith("SASS-02") or r_str.endswith(":SASS-02"):
                            has_sass02 = True
            rules_list = item.get("rules")
            if isinstance(rules_list, list):
                for r_obj in rules_list:
                    if isinstance(r_obj, dict) and not r_obj.get("passed", True):
                        rid = str(r_obj.get("rule_id", ""))
                        if rid and rid not in failed_rules_found:
                            failed_rules_found.append(rid)
                        if rid == "SASS-02" or rid.startswith("SASS-02") or rid.endswith(":SASS-02"):
                            has_sass02 = True
    except Exception:
        has_sass02 = False

verified = (neg_rc != 0) and has_sass02

meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
meta[arch] = {
    "exit_code": neg_rc,
    "audit_exit_nonzero": neg_rc != 0,
    "sass_02_caught": has_sass02,
    "failed_rules": failed_rules_found,
    "verified": verified,
}
Path(meta_path).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print("PASS" if verified else "FAIL")
PY
)"
    if [ "${check_ok}" = "PASS" ]; then
        stage4_ok=$((stage4_ok + 1))
    else
        stage4_rc=1
        stage4_failures="${stage4_failures} ${arch}(rc=${neg_rc},sass02=${check_ok})"
    fi
done

stage4_detail="${stage4_ok}/${stage4_total} negative spill traps caught SASS-02 with non-zero exit"
if [ "${stage4_rc}" -ne 0 ]; then
    stage4_detail="${stage4_detail}; failures:${stage4_failures}"
fi
t1="$(now_sec)"
record_stage "stage_4" "Negative Spill Trap Audit (SASS-02)" "${stage4_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage4_detail}"

# ------------------------------------------------------------------
# Stage 5: Full Pytest Suite
# ------------------------------------------------------------------
echo "[Stage 5] Running full pytest suite..."
t0="$(now_sec)"
CUDA_OFFLINE_CONTAINER=1 pytest -v --junitxml=reports/pytest_junit.xml
stage5_rc=$?
if [ "${stage5_rc}" -eq 0 ]; then
    stage5_detail="pytest suite passed (see reports/pytest_junit.xml)"
else
    stage5_detail="pytest suite failed (rc=${stage5_rc})"
fi
t1="$(now_sec)"
record_stage "stage_5" "Pytest Full Suite" "${stage5_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage5_detail}"

# ------------------------------------------------------------------
# Stage 6: Static Hygiene (ruff, mypy --strict, anti-mockup, SPDX)
# ------------------------------------------------------------------
echo "[Stage 6] Running static hygiene gates..."
t0="$(now_sec)"
stage6_rc=0
stage6_failures=""

ruff check src/ scripts/ tests/
r_rc=$?
if [ "${r_rc}" -ne 0 ]; then
    stage6_rc=1
    stage6_failures="${stage6_failures} ruff(rc=${r_rc})"
fi

mypy --strict src/ scripts/
m_rc=$?
if [ "${m_rc}" -ne 0 ]; then
    stage6_rc=1
    stage6_failures="${stage6_failures} mypy(rc=${m_rc})"
fi

python3 scripts/anti_mockup_check.py
a_rc=$?
if [ "${a_rc}" -ne 0 ]; then
    stage6_rc=1
    stage6_failures="${stage6_failures} anti_mockup(rc=${a_rc})"
fi

python3 scripts/check_spdx.py
s_rc=$?
if [ "${s_rc}" -ne 0 ]; then
    stage6_rc=1
    stage6_failures="${stage6_failures} spdx(rc=${s_rc})"
fi

if [ "${stage6_rc}" -eq 0 ]; then
    stage6_detail="ruff, mypy --strict, anti_mockup_check, check_spdx all passed"
else
    stage6_detail="Static hygiene failures:${stage6_failures}"
fi
t1="$(now_sec)"
record_stage "stage_6" "Static Hygiene (ruff / mypy / mockup / SPDX)" "${stage6_rc}" "$(elapsed_sec "${t0}" "${t1}")" "${stage6_detail}"

# ------------------------------------------------------------------
# Stage 7: Deterministic Gate-1 JSON & Markdown Report Generation
# ------------------------------------------------------------------
echo "[Stage 7] Generating reports/gate1_report.json and reports/gate1_summary.md..."
python3 scripts/generate_gate1_report.py --reports-dir reports
stage7_rc=$?
if [ "${stage7_rc}" -ne 0 ]; then
    overall_rc=1
fi

echo "=================================================================="
if [ "${overall_rc}" -eq 0 ]; then
    echo " Gate-1 Offline CUDA Verification: PASS (exit 0)"
else
    echo " Gate-1 Offline CUDA Verification: FAIL (exit ${overall_rc})"
fi
echo "=================================================================="

exit "${overall_rc}"
