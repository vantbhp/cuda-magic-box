# SPDX-License-Identifier: Apache-2.0
"""Static backend auditor, runtime log scanner, and dispatch spy for silent CUDA fallbacks."""

from __future__ import annotations

from cuda_box.fallback.backend_auditor import (
    BackendAuditReport,
    BackendFinding,
    audit_stack_backends,
)
from cuda_box.fallback.log_scanner import (
    LogAuditReport,
    LogFinding,
    scan_sglang_log,
    scan_sglang_log_file,
)
from cuda_box.fallback.spy import (
    FALLBACK_BACKENDS,
    FAST_BACKENDS,
    DispatchEvent,
    DispatchSpy,
    DispatchSummary,
    SilentFallbackError,
)

__all__ = [
    "BackendAuditReport",
    "BackendFinding",
    "DispatchEvent",
    "DispatchSpy",
    "DispatchSummary",
    "FALLBACK_BACKENDS",
    "FAST_BACKENDS",
    "LogAuditReport",
    "LogFinding",
    "SilentFallbackError",
    "audit_stack_backends",
    "scan_sglang_log",
    "scan_sglang_log_file",
]
