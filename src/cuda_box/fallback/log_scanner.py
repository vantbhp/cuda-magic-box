# SPDX-License-Identifier: Apache-2.0
"""Runtime SGLang/CUDA log scanner for silent fallbacks and positive kernel confirmation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from cuda_box.planner.schema import StrictModel


class LogFinding(StrictModel):
    """Single negative finding matched in an SGLang/CUDA runtime log."""

    rule_id: str
    severity: Literal["WARN", "ERROR"]
    line_no: int
    excerpt: str
    remediation: str


class LogAuditReport(StrictModel):
    """Aggregated negative fallback scan + positive fast-path confirmation report."""

    lines_scanned: int
    findings: tuple[LogFinding, ...]
    fallback_count: int
    backend_confirmed_hits: int
    backend_hits_by_engine: dict[str, int]
    positive_confirmation_passed: bool

    @property
    def passed(self) -> bool:
        """Return True iff zero ERROR-severity fallbacks occurred and positive gate passed."""
        return self.fallback_count == 0 and self.positive_confirmation_passed


@dataclass(frozen=True)
class _NegativeRule:
    rule_id: str
    severity: Literal["WARN", "ERROR"]
    pattern: re.Pattern[str]
    remediation: str


_NEGATIVE_RULES: tuple[_NegativeRule, ...] = (
    _NegativeRule(
        rule_id="CUDA_CUBLAS_FALLBACK",
        severity="ERROR",
        pattern=re.compile(
            r"(?:fall(?:ing)?\s*back\s+to|fallback\s+(?:to|path)|revert(?:ing)?\s+to|using)"
            r"\s+cublas\b|\bcublas[_-]?fallback\b",
            re.IGNORECASE,
        ),
        remediation=(
            "Inspect GEMM backend selection and FP8/FP4 dimensions; ensure DeepGEMM/FlashInfer "
            "or cuBLASLt fast paths are active instead of generic cuBLAS fallback."
        ),
    ),
    _NegativeRule(
        rule_id="SGLANG_TRITON_FALLBACK",
        severity="ERROR",
        pattern=re.compile(
            r"(?:fall(?:ing)?\s*back\s+to|fallback\s+to|using\s+fallback)\s+triton\b"
            r"|\btriton[_-]?fallback\b"
            r"|\b(?:attention|gemm|moe(?:_runner)?)[_\s]+backend\s*(?:=|:|set\s+to|selected|is)"
            r"\s*['\"]?triton\b",
            re.IGNORECASE,
        ),
        remediation=(
            "Pin --attention-backend to fa3/flashinfer/trtllm_mla/trtllm_mha and verify "
            "FlashInfer/DeepGEMM libraries match the host SM architecture."
        ),
    ),
    _NegativeRule(
        rule_id="CUDA_GRAPH_EAGER_FALLBACK",
        severity="ERROR",
        pattern=re.compile(
            r"cuda[\s_-]*graph.{0,60}(?:capture\s+fail|fail(?:ed|ure)|disabl(?:ed|ing)"
            r"|fall(?:ing)?\s*back\s+to\s+eager|fallback|skip(?:ped|ping))"
            r"|(?:failed\s+to\s+capture|disabling|skipping)\s+cuda[\s_-]*graph"
            r"|SGLANG_DISABLE_CUDA_GRAPH\s*=\s*1"
            r"|disable_cuda_graph\s*=\s*True",
            re.IGNORECASE,
        ),
        remediation=(
            "Unset SGLANG_DISABLE_CUDA_GRAPH, lower --cuda-graph-max-bs-decode (<=32 on <=24 GiB 1g MIG), "
            "and verify sufficient HBM headroom for CUDA Graph capture pools."
        ),
    ),
    _NegativeRule(
        rule_id="PYTORCH_EAGER_FALLBACK",
        severity="ERROR",
        pattern=re.compile(
            r"(?:fall(?:ing)?\s*back\s+to|fallback\s+to)\s+(?:py)?torch\b"
            r"|(?:py)?torch[\s_-]+eager(?:[\s_-]+fallback)?"
            r"|fall(?:ing)?\s*back\s+to\s+eager(?:\s+mode)?"
            r"|using\s+(?:math\s+sdpa|torch[\s_-]+native|pytorch\s+reference)",
            re.IGNORECASE,
        ),
        remediation=(
            "Remove debug flags (CUDA_LAUNCH_BLOCKING, TORCH_USE_CUDA_DSA) and verify compiled "
            "FlashInfer/FA3/DeepGEMM extensions load cleanly."
        ),
    ),
    _NegativeRule(
        rule_id="FP4_SOFTWARE_DEQUANT",
        severity="ERROR",
        pattern=re.compile(
            r"(?:nv|mx)?fp4.{0,60}(?:software\s+(?:dequant|unpack)|dequantiz(?:e|ing|ation)"
            r"|fallback\s+to\s+(?:w4a16|bf16|fp16)|emulat(?:ed|ion))"
            r"|dequantiz(?:e|ing)\s+(?:nv|mx)?fp4"
            r"|w4a16\s+software\s+(?:unpack|dequant)",
            re.IGNORECASE,
        ),
        remediation=(
            "Deploy NVFP4/MXFP4 workloads on Blackwell (sm_100a/sm_103a) for native tcgen05 "
            "execution, or re-quantize to native FP8_E4M3 on Hopper sm_90a."
        ),
    ),
    _NegativeRule(
        rule_id="DEEPGEMM_JIT_FAIL",
        severity="ERROR",
        pattern=re.compile(
            r"deep[_-]?gemm.{0,80}(?:jit.{0,20}fail|compil(?:e|ation)\s+fail|fail(?:ed|ure)"
            r"|fallback|not\s+available|unsupported|alignment\s+error)"
            r"|failed\s+to\s+(?:compile|build|load)\s+deep[_-]?gemm",
            re.IGNORECASE,
        ),
        remediation=(
            "Ensure DG_JIT_CACHE_DIR is writable and SM-keyed, CUDA 12.9+ ptxas is on PATH, "
            "and FP8 hidden_size/moe_intermediate_size are multiples of 128."
        ),
    ),
    _NegativeRule(
        rule_id="FLASHINFER_JIT_FALLBACK",
        severity="ERROR",
        pattern=re.compile(
            r"flashinfer.{0,80}(?:jit.{0,20}fail|compil(?:e|ation)\s+fail|fall(?:ing)?\s*back"
            r"|fallback|unavailable|not\s+available|failed\s+to\s+(?:compile|build|load))"
            r"|failed\s+to\s+(?:compile|build|load)\s+flashinfer",
            re.IGNORECASE,
        ),
        remediation=(
            "Verify FLASHINFER_WORKSPACE_BASE is isolated per SM architecture and writable, "
            "and confirm matching FlashInfer wheel/CUDA toolkit version."
        ),
    ),
    _NegativeRule(
        rule_id="SM103A_PTXAS_UNSUPPORTED",
        severity="ERROR",
        pattern=re.compile(
            r"(?:ptxas|nvcc|triton|compiler|cuda).{0,80}(?:sm_103a|compute_103a).{0,60}"
            r"(?:unsupported|not\s+supported|not\s+defined|invalid|unknown|fail)"
            r"|(?:unsupported|unknown|invalid)\s+(?:gpu\s+architecture|arch|target).{0,25}"
            r"(?:sm_103a|compute_103a)"
            r"|value\s+['\"]?(?:sm_103a|compute_103a)['\"]?\s+is\s+not\s+defined",
            re.IGNORECASE,
        ),
        remediation=(
            "Upgrade container toolchain to CUDA 12.9+ with R580 (>=580.82.07) host driver "
            "for Blackwell Ultra sm_103a ptxas/CUBIN support."
        ),
    ),
    _NegativeRule(
        rule_id="NCCL_PCIE_SHM_FALLBACK",
        severity="ERROR",
        pattern=re.compile(
            r"nccl.{0,80}(?:via\s+(?:shm|pci(?:e)?|net/socket|sys)\b|(?:pcie|shm)\s+fallback"
            r"|fall(?:ing)?\s*back\s+to\s+(?:pcie|shm|socket)"
            r"|p2p\s+(?:disabled|unavailable|failed)"
            r"|nvlink.{0,30}(?:disabled|unavailable|fallback))"
            r"|NCCL_P2P_DISABLE\s*=\s*1",
            re.IGNORECASE,
        ),
        remediation=(
            "Unset NCCL_P2P_DISABLE, ensure nvidia-fabricmanager is active on NVSwitch nodes, "
            "and align TP islands to NVLink bridge pairs on H100 NVL."
        ),
    ),
    _NegativeRule(
        rule_id="MPS_MEM_LIMIT_OOM",
        severity="ERROR",
        pattern=re.compile(
            r"(?:cuda_mps_pinned_device_mem_limit|mps\s+(?:client|pinned|memory\s+limit)).{0,80}"
            r"(?:out\s+of\s+memory|\boom\b|exceeded|cudaerrormemoryallocation|allocation\s+failed)"
            r"|pinned\s+device\s+memory\s+limit\s+exceeded"
            r"|(?:out\s+of\s+memory|cudaerrormemoryallocation).{0,60}\bmps\b",
            re.IGNORECASE,
        ),
        remediation=(
            "Keep --mem-fraction-static <= (CUDA_MPS_PINNED_DEVICE_MEM_LIMIT / domain_hbm) "
            "and reserve runtime/graph overhead inside the MPS pinned cap."
        ),
    ),
    _NegativeRule(
        rule_id="OS_NUMA_BALANCING",
        severity="WARN",
        pattern=re.compile(
            r"(?:kernel\.)?numa[\s_-]*balancing\s*(?:=\s*|:\s*|\bis\s+|\s+)"
            r"(?:1\b|enabled\b|on\b|true\b)"
            r"|automatic\s+numa\s+balancing.{0,30}(?:enabled|active|detected)",
            re.IGNORECASE,
        ),
        remediation="Disable OS NUMA page balancing: sudo sysctl -w kernel.numa_balancing=0.",
    ),
)

# Lines that merely echo CLI flags or ServerArgs configuration MUST NOT count as
# confirmed runtime backend initialization hits.
_ARGV_OR_CONFIG_ECHO_RE: re.Pattern[str] = re.compile(
    r"(?:sglang\.launch_server\b"
    r"|\bServerArgs\s*\("
    r"|\bNamespace\s*\("
    r"|\b(?:argv|cmdline|command\s+line)\s*[:=]"
    r"|--(?:attention-backend|fp8-gemm-backend|fp4-gemm-backend|moe-runner-backend"
    r"|cuda-graph-max-bs(?:-decode)?|quantization)\b)",
    re.IGNORECASE,
)

_POSITIVE_ENGINE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("flashinfer", re.compile(r"\bflashinfer(?:_(?:cutlass|trtllm))?\b", re.IGNORECASE)),
    ("deepgemm", re.compile(r"\bdeep_?gemm\b", re.IGNORECASE)),
    ("fa3", re.compile(r"\b(?:fa3|flash[\s_-]?attn(?:ention)?[\s_-]?3)\b", re.IGNORECASE)),
    ("trtllm_mla", re.compile(r"\btrtllm[\s_-]mla\b", re.IGNORECASE)),
    (
        "cuda_graph",
        re.compile(r"\bcuda[\s_-]graphs?(?![\s_-]*max[\s_-]*bs)\b", re.IGNORECASE),
    ),
)

_MAX_EXCERPT_LEN = 240


def _truncate_excerpt(line: str) -> str:
    stripped = line.strip()
    if len(stripped) <= _MAX_EXCERPT_LEN:
        return stripped
    return stripped[: _MAX_EXCERPT_LEN - 3] + "..."


def scan_sglang_log(log_text: str, min_backend_hits: int = 0) -> LogAuditReport:
    """Scan SGLang/CUDA log text for silent fallbacks and positive fast-path confirmations."""
    if min_backend_hits < 0:
        raise ValueError(f"min_backend_hits must be >= 0, got {min_backend_hits}.")

    lines = log_text.splitlines()
    findings: list[LogFinding] = []
    hits_by_engine: dict[str, int] = {name: 0 for name, _ in _POSITIVE_ENGINE_PATTERNS}

    for line_no, raw_line in enumerate(lines, start=1):
        line_negatives: list[LogFinding] = []
        for rule in _NEGATIVE_RULES:
            if rule.pattern.search(raw_line):
                line_negatives.append(
                    LogFinding(
                        rule_id=rule.rule_id,
                        severity=rule.severity,
                        line_no=line_no,
                        excerpt=_truncate_excerpt(raw_line),
                        remediation=rule.remediation,
                    )
                )

        if line_negatives:
            findings.extend(line_negatives)
            # Anti-false-positive gate: NEVER credit positive backend confirmation on a
            # line that also matched any negative fallback/warning rule.
            continue

        # Anti-argv-echo gate: never credit CLI flags or ServerArgs repr echoes as
        # confirmed runtime backend initialization.
        if _ARGV_OR_CONFIG_ECHO_RE.search(raw_line):
            continue

        for engine_name, pattern in _POSITIVE_ENGINE_PATTERNS:
            if pattern.search(raw_line):
                hits_by_engine[engine_name] += 1

    fallback_count = sum(1 for item in findings if item.severity == "ERROR")
    confirmed_hits = sum(hits_by_engine.values())
    positive_passed = confirmed_hits >= min_backend_hits

    return LogAuditReport(
        lines_scanned=len(lines),
        findings=tuple(findings),
        fallback_count=fallback_count,
        backend_confirmed_hits=confirmed_hits,
        backend_hits_by_engine=hits_by_engine,
        positive_confirmation_passed=positive_passed,
    )


def scan_sglang_log_file(log_path: Path, min_backend_hits: int = 0) -> LogAuditReport:
    """Read an SGLang/CUDA log file from disk and scan it for silent fallbacks."""
    path = Path(log_path)
    content = path.read_text(encoding="utf-8", errors="replace")
    return scan_sglang_log(content, min_backend_hits=min_backend_hits)
