# SPDX-License-Identifier: Apache-2.0
"""Runtime thread-safe dispatch spy to detect silent slow-path kernel fallbacks."""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable, Collection, Mapping
from types import TracebackType
from typing import ParamSpec, TypeVar

from pydantic import Field

from cuda_box.planner.schema import StrictModel

P = ParamSpec("P")
R = TypeVar("R")

FAST_BACKENDS: frozenset[str] = frozenset(
    {
        "flashinfer",
        "flashinfer_cutlass",
        "flashinfer_trtllm",
        "deepgemm",
        "fa3",
        "trtllm_mla",
        "trtllm_mha",
        "marlin",
        "cublaslt",
        "cuda_graph",
        "nvfp4_native",
        "mxfp4_native",
        "fp8_native",
    }
)

FALLBACK_BACKENDS: frozenset[str] = frozenset(
    {
        "torch",
        "pytorch",
        "torch_eager",
        "pytorch_eager",
        "triton",
        "triton_fallback",
        "cublas_fallback",
        "eager",
        "eager_fallback",
        "cuda_graph_eager",
        "fp4_software_dequant",
        "software_dequant",
        "cpu_fallback",
        "fallback",
    }
)


class SilentFallbackError(RuntimeError):
    """Raised when zero kernel calls occurred or silent fallback dispatches violated policy."""


class DispatchEvent(StrictModel):
    """Single recorded runtime kernel dispatch observation."""

    op: str
    backend: str
    is_fast: bool
    is_fallback: bool
    metadata: dict[str, str] = Field(default_factory=dict)


class DispatchSummary(StrictModel):
    """Aggregated thread-safe dispatch audit summary."""

    total_calls: int
    fast_calls: int
    fallback_calls: int
    unknown_calls: int
    fast_pct: float
    counts_by_backend: dict[str, int]
    fallback_backends_seen: tuple[str, ...]
    passed: bool


def _is_fallback_name(normalized: str, fallback_set: frozenset[str]) -> bool:
    if normalized in fallback_set:
        return True
    if normalized.endswith("_fallback"):
        return True
    return normalized.startswith(("torch_", "pytorch_", "triton_"))


class DispatchSpy:
    """Thread-safe runtime spy enforcing fast-path CUDA kernel dispatch without vacuous passes."""

    def __init__(
        self,
        *,
        fast_backends: Collection[str] | None = None,
        fallback_backends: Collection[str] | None = None,
        verify_on_exit: bool = True,
        min_fast_pct: float = 80.0,
        strict: bool = False,
    ) -> None:
        if not (0.0 <= min_fast_pct <= 100.0):
            raise ValueError(f"min_fast_pct must be within [0.0, 100.0], got {min_fast_pct}.")
        self._fast_backends: frozenset[str] = (
            FAST_BACKENDS
            if fast_backends is None
            else frozenset(b.strip().lower() for b in fast_backends if b.strip())
        )
        self._fallback_backends: frozenset[str] = (
            FALLBACK_BACKENDS
            if fallback_backends is None
            else frozenset(b.strip().lower() for b in fallback_backends if b.strip())
        )
        self._verify_on_exit = verify_on_exit
        self._min_fast_pct = min_fast_pct
        self._strict = strict
        self._lock = threading.RLock()
        self._events: list[DispatchEvent] = []

    def __enter__(self) -> DispatchSpy:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if exc_type is None and self._verify_on_exit:
            self.verify(min_fast_pct=self._min_fast_pct, strict=self._strict)

    def reset(self) -> None:
        """Clear all recorded dispatch events."""
        with self._lock:
            self._events.clear()

    def events(self) -> tuple[DispatchEvent, ...]:
        """Return an immutable snapshot of recorded dispatch events."""
        with self._lock:
            return tuple(self._events)

    def record(
        self,
        backend: str,
        op: str = "kernel",
        *,
        metadata: Mapping[str, str] | None = None,
    ) -> DispatchEvent:
        """Record one kernel dispatch event in a thread-safe manner."""
        normalized = backend.strip().lower()
        if not normalized:
            raise ValueError("backend must be a non-empty string.")
        op_name = op.strip() or "kernel"
        is_fallback = _is_fallback_name(normalized, self._fallback_backends)
        is_fast = (not is_fallback) and (normalized in self._fast_backends)
        event = DispatchEvent(
            op=op_name,
            backend=normalized,
            is_fast=is_fast,
            is_fallback=is_fallback,
            metadata=dict(metadata) if metadata is not None else {},
        )
        with self._lock:
            self._events.append(event)
        return event

    def wrap(
        self,
        fn: Callable[P, R],
        backend: str,
        op: str | None = None,
        *,
        metadata: Mapping[str, str] | None = None,
    ) -> Callable[P, R]:
        """Wrap a callable so every invocation records its backend dispatch."""
        op_name = op if op is not None else getattr(fn, "__name__", "kernel")

        @functools.wraps(fn)
        def _wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            self.record(backend=backend, op=op_name, metadata=metadata)
            return fn(*args, **kwargs)

        return _wrapped

    def _compute_summary(
        self,
        *,
        min_fast_pct: float,
        strict: bool,
    ) -> DispatchSummary:
        with self._lock:
            snapshot = tuple(self._events)

        total = len(snapshot)
        fast = 0
        fallback = 0
        unknown = 0
        counts: dict[str, int] = {}
        fallback_seen: set[str] = set()

        for ev in snapshot:
            counts[ev.backend] = counts.get(ev.backend, 0) + 1
            if ev.is_fast:
                fast += 1
            elif ev.is_fallback:
                fallback += 1
                fallback_seen.add(ev.backend)
            else:
                unknown += 1

        fast_pct = round((fast / total) * 100.0, 2) if total > 0 else 0.0
        passed = (
            total > 0
            and fast_pct >= min_fast_pct
            and (not strict or (fallback == 0 and unknown == 0))
        )
        return DispatchSummary(
            total_calls=total,
            fast_calls=fast,
            fallback_calls=fallback,
            unknown_calls=unknown,
            fast_pct=fast_pct,
            counts_by_backend=dict(sorted(counts.items())),
            fallback_backends_seen=tuple(sorted(fallback_seen)),
            passed=passed,
        )

    def summary(self) -> DispatchSummary:
        """Compute current dispatch summary without raising."""
        return self._compute_summary(
            min_fast_pct=self._min_fast_pct,
            strict=self._strict,
        )

    def verify(
        self,
        min_fast_pct: float = 80.0,
        strict: bool = False,
    ) -> DispatchSummary:
        """Verify fast-path dispatch rate and guard against vacuous zero-call passes."""
        if not (0.0 <= min_fast_pct <= 100.0):
            raise ValueError(f"min_fast_pct must be within [0.0, 100.0], got {min_fast_pct}.")

        result = self._compute_summary(min_fast_pct=min_fast_pct, strict=strict)

        if result.total_calls == 0:
            raise SilentFallbackError(
                "Zero kernel dispatches recorded (anti-vacuous-pass guard): "
                "ensure the workload executed and instrumented fast-path CUDA kernels."
            )

        if strict and (result.fallback_calls > 0 or result.unknown_calls > 0):
            bad_list = ", ".join(result.fallback_backends_seen) or "unverified backend"
            raise SilentFallbackError(
                f"Strict dispatch policy violated: {result.fallback_calls} fallback and "
                f"{result.unknown_calls} unverified calls out of {result.total_calls} "
                f"(fallback backends: {bad_list}; counts={result.counts_by_backend})."
            )

        if result.fast_pct < min_fast_pct:
            bad_list = ", ".join(result.fallback_backends_seen) or "non-fast backends"
            raise SilentFallbackError(
                f"Fast-path kernel dispatch rate {result.fast_pct:.2f}% is below threshold "
                f"{min_fast_pct:.2f}% ({result.fast_calls}/{result.total_calls} fast; "
                f"fallback backends: {bad_list}; counts={result.counts_by_backend})."
            )

        return result
