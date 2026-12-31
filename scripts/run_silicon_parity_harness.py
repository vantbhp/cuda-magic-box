# SPDX-License-Identifier: Apache-2.0
"""Gate-2 physical NVIDIA silicon numerical parity & CUDA Graph capture harness.

Loads Gate-1 compiled `.cubin` kernels (`engram_hbm_gather_<arch>.cubin` and
`glm_loop_fused_pass_<arch>.cubin`) directly via Python `ctypes` over the CUDA
Driver API (`libcuda.so.1` / `libcuda.so`), executes deterministic edge-case test
vectors on physical Hopper/Blackwell silicon, verifies exact parity against the
host ISO C++20 single-source reference (`build/libcmb_cpu_parity.{so,dylib}`),
and runs CUDA Graph capture + replay verification on a non-default stream.

Supports `--dry-run` on CPU-only machines to validate host reference vectors,
artifact presence, and driver availability without requiring `/dev/nvidia*`.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from cuda_box.planner.schema import SmArch
from cuda_box.verifier.parity_bridge import (
    CpuParityBridge,
    DtypeMode,
    GateMode,
    ShardMode,
    compile_cpu_parity_bridge,
)

CUDA_SUCCESS = 0
CU_STREAM_NON_BLOCKING = 1
CU_STREAM_CAPTURE_MODE_GLOBAL = 0


class CudaDriverError(RuntimeError):
    """Raised when a CUDA Driver API (`libcuda.so`) call returns a non-zero CUresult."""


@dataclass(frozen=True)
class ParityCaseResult:
    """Result of one silicon vs CPU-parity kernel comparison case."""

    name: str
    passed: bool
    mismatched_elements: int
    total_elements: int
    detail: str


class CudaDriver:
    """Minimal strictly typed ctypes wrapper over NVIDIA CUDA Driver API (`libcuda.so`)."""

    def __init__(self, lib_path: str) -> None:
        self.lib_path = lib_path
        self._lib: Any = ctypes.CDLL(lib_path)
        self._bind()

    @classmethod
    def try_load(cls) -> tuple[CudaDriver | None, str | None]:
        """Attempt to load `libcuda.so.1` / `libcuda.so`; return (driver, error_reason)."""
        candidates: list[str] = []
        found = ctypes.util.find_library("cuda")
        if found:
            candidates.append(found)
        candidates.extend(["libcuda.so.1", "libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"])

        last_err = "CUDA driver library (libcuda.so.1) not found on host."
        for cand in candidates:
            try:
                return cls(cand), None
            except OSError as exc:
                last_err = f"Unable to load {cand}: {exc}"
        return None, last_err

    def _get_symbol(self, *names: str) -> Any:
        for name in names:
            fn = getattr(self._lib, name, None)
            if fn is not None:
                return fn
        raise CudaDriverError(f"None of CUDA Driver symbols {names!r} found in {self.lib_path}.")

    def _bind(self) -> None:
        c_int = ctypes.c_int
        c_uint = ctypes.c_uint
        c_size = ctypes.c_size_t
        c_u64 = ctypes.c_uint64
        c_vp = ctypes.c_void_p
        c_char_p = ctypes.c_char_p

        self._cuInit = self._get_symbol("cuInit")
        self._cuInit.argtypes = [c_uint]
        self._cuInit.restype = c_int

        self._cuDeviceGet = self._get_symbol("cuDeviceGet")
        self._cuDeviceGet.argtypes = [ctypes.POINTER(c_int), c_int]
        self._cuDeviceGet.restype = c_int

        self._cuCtxCreate = self._get_symbol("cuCtxCreate_v2", "cuCtxCreate")
        self._cuCtxCreate.argtypes = [ctypes.POINTER(c_vp), c_uint, c_int]
        self._cuCtxCreate.restype = c_int

        self._cuCtxDestroy = self._get_symbol("cuCtxDestroy_v2", "cuCtxDestroy")
        self._cuCtxDestroy.argtypes = [c_vp]
        self._cuCtxDestroy.restype = c_int

        self._cuModuleLoad = self._get_symbol("cuModuleLoad")
        self._cuModuleLoad.argtypes = [ctypes.POINTER(c_vp), c_char_p]
        self._cuModuleLoad.restype = c_int

        self._cuModuleUnload = self._get_symbol("cuModuleUnload")
        self._cuModuleUnload.argtypes = [c_vp]
        self._cuModuleUnload.restype = c_int

        self._cuModuleGetFunction = self._get_symbol("cuModuleGetFunction")
        self._cuModuleGetFunction.argtypes = [ctypes.POINTER(c_vp), c_vp, c_char_p]
        self._cuModuleGetFunction.restype = c_int

        self._cuMemAlloc = self._get_symbol("cuMemAlloc_v2", "cuMemAlloc")
        self._cuMemAlloc.argtypes = [ctypes.POINTER(c_u64), c_size]
        self._cuMemAlloc.restype = c_int

        self._cuMemFree = self._get_symbol("cuMemFree_v2", "cuMemFree")
        self._cuMemFree.argtypes = [c_u64]
        self._cuMemFree.restype = c_int

        self._cuMemcpyHtoD = self._get_symbol("cuMemcpyHtoD_v2", "cuMemcpyHtoD")
        self._cuMemcpyHtoD.argtypes = [c_u64, c_vp, c_size]
        self._cuMemcpyHtoD.restype = c_int

        self._cuMemcpyDtoH = self._get_symbol("cuMemcpyDtoH_v2", "cuMemcpyDtoH")
        self._cuMemcpyDtoH.argtypes = [c_vp, c_u64, c_size]
        self._cuMemcpyDtoH.restype = c_int

        self._cuStreamCreate = self._get_symbol("cuStreamCreate")
        self._cuStreamCreate.argtypes = [ctypes.POINTER(c_vp), c_uint]
        self._cuStreamCreate.restype = c_int

        self._cuStreamSynchronize = self._get_symbol("cuStreamSynchronize")
        self._cuStreamSynchronize.argtypes = [c_vp]
        self._cuStreamSynchronize.restype = c_int

        self._cuStreamDestroy = self._get_symbol("cuStreamDestroy_v2", "cuStreamDestroy")
        self._cuStreamDestroy.argtypes = [c_vp]
        self._cuStreamDestroy.restype = c_int

        self._cuLaunchKernel = self._get_symbol("cuLaunchKernel")
        self._cuLaunchKernel.argtypes = [
            c_vp,  # func
            c_uint,
            c_uint,
            c_uint,  # grid
            c_uint,
            c_uint,
            c_uint,  # block
            c_uint,  # sharedMemBytes
            c_vp,  # hStream
            ctypes.POINTER(c_vp),  # kernelParams
            ctypes.POINTER(c_vp),  # extra
        ]
        self._cuLaunchKernel.restype = c_int

        self._cuStreamBeginCapture = self._get_symbol("cuStreamBeginCapture_v2", "cuStreamBeginCapture")
        self._cuStreamBeginCapture.argtypes = [c_vp, c_int]
        self._cuStreamBeginCapture.restype = c_int

        self._cuStreamEndCapture = self._get_symbol("cuStreamEndCapture")
        self._cuStreamEndCapture.argtypes = [c_vp, ctypes.POINTER(c_vp)]
        self._cuStreamEndCapture.restype = c_int

        self._cuGraphInstantiateWithFlags = getattr(self._lib, "cuGraphInstantiateWithFlags", None)
        if self._cuGraphInstantiateWithFlags is not None:
            self._cuGraphInstantiateWithFlags.argtypes = [ctypes.POINTER(c_vp), c_vp, c_u64]
            self._cuGraphInstantiateWithFlags.restype = c_int
        else:
            self._cuGraphInstantiate = self._get_symbol("cuGraphInstantiate_v2", "cuGraphInstantiate")
            self._cuGraphInstantiate.argtypes = [
                ctypes.POINTER(c_vp),
                c_vp,
                ctypes.POINTER(c_vp),
                c_char_p,
                c_size,
            ]
            self._cuGraphInstantiate.restype = c_int

        self._cuGraphLaunch = self._get_symbol("cuGraphLaunch")
        self._cuGraphLaunch.argtypes = [c_vp, c_vp]
        self._cuGraphLaunch.restype = c_int

        self._cuGraphExecDestroy = self._get_symbol("cuGraphExecDestroy")
        self._cuGraphExecDestroy.argtypes = [c_vp]
        self._cuGraphExecDestroy.restype = c_int

        self._cuGraphDestroy = self._get_symbol("cuGraphDestroy")
        self._cuGraphDestroy.argtypes = [c_vp]
        self._cuGraphDestroy.restype = c_int

    @staticmethod
    def _check(rc: int, op: str) -> None:
        if rc != CUDA_SUCCESS:
            raise CudaDriverError(f"{op} failed with CUresult={rc}.")

    def init_and_create_context(self, device_ordinal: int = 0) -> ctypes.c_void_p:
        self._check(int(self._cuInit(0)), "cuInit")
        dev = ctypes.c_int(0)
        self._check(int(self._cuDeviceGet(ctypes.byref(dev), device_ordinal)), "cuDeviceGet")
        ctx = ctypes.c_void_p(0)
        self._check(int(self._cuCtxCreate(ctypes.byref(ctx), 0, dev.value)), "cuCtxCreate")
        return ctx

    def destroy_context(self, ctx: ctypes.c_void_p) -> None:
        self._cuCtxDestroy(ctx)

    def load_module(self, cubin_path: Path) -> ctypes.c_void_p:
        mod = ctypes.c_void_p(0)
        self._check(
            int(self._cuModuleLoad(ctypes.byref(mod), str(cubin_path).encode("utf-8"))),
            f"cuModuleLoad({cubin_path})",
        )
        return mod

    def unload_module(self, mod: ctypes.c_void_p) -> None:
        self._cuModuleUnload(mod)

    def get_function(self, mod: ctypes.c_void_p, symbol: str) -> ctypes.c_void_p:
        fn = ctypes.c_void_p(0)
        self._check(
            int(self._cuModuleGetFunction(ctypes.byref(fn), mod, symbol.encode("utf-8"))),
            f"cuModuleGetFunction({symbol})",
        )
        return fn

    def alloc_and_copy_htod(self, arr: npt.NDArray[Any]) -> ctypes.c_uint64:
        contig = np.ascontiguousarray(arr)
        dptr = ctypes.c_uint64(0)
        nbytes = max(16, int(contig.nbytes))
        self._check(int(self._cuMemAlloc(ctypes.byref(dptr), nbytes)), "cuMemAlloc")
        if contig.nbytes > 0:
            self._check(
                int(self._cuMemcpyHtoD(dptr, ctypes.c_void_p(contig.ctypes.data), contig.nbytes)),
                "cuMemcpyHtoD",
            )
        return dptr

    def alloc_empty(self, nbytes: int) -> ctypes.c_uint64:
        dptr = ctypes.c_uint64(0)
        self._check(int(self._cuMemAlloc(ctypes.byref(dptr), max(16, nbytes))), "cuMemAlloc")
        return dptr

    def copy_dtoh(self, dptr: ctypes.c_uint64, dst: npt.NDArray[Any]) -> None:
        self._check(
            int(self._cuMemcpyDtoH(ctypes.c_void_p(dst.ctypes.data), dptr, dst.nbytes)),
            "cuMemcpyDtoH",
        )

    def free(self, dptr: ctypes.c_uint64) -> None:
        if dptr.value != 0:
            self._cuMemFree(dptr)

    def create_stream(self) -> ctypes.c_void_p:
        stream = ctypes.c_void_p(0)
        self._check(
            int(self._cuStreamCreate(ctypes.byref(stream), CU_STREAM_NON_BLOCKING)),
            "cuStreamCreate",
        )
        return stream

    def sync_stream(self, stream: ctypes.c_void_p) -> None:
        self._check(int(self._cuStreamSynchronize(stream)), "cuStreamSynchronize")

    def destroy_stream(self, stream: ctypes.c_void_p) -> None:
        if stream.value:
            self._cuStreamDestroy(stream)

    def launch_kernel(
        self,
        func: ctypes.c_void_p,
        *,
        grid_x: int,
        block_x: int,
        stream: ctypes.c_void_p,
        params: list[Any],
    ) -> None:
        param_ptrs = (ctypes.c_void_p * len(params))(
            *[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in params]
        )
        self._check(
            int(
                self._cuLaunchKernel(
                    func,
                    grid_x,
                    1,
                    1,
                    block_x,
                    1,
                    1,
                    0,
                    stream,
                    param_ptrs,
                    None,
                )
            ),
            "cuLaunchKernel",
        )

    def capture_and_replay_graph(
        self,
        stream: ctypes.c_void_p,
        capture_fn: Any,
        replays: int,
    ) -> None:
        self._check(
            int(self._cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL)),
            "cuStreamBeginCapture",
        )
        capture_fn()
        graph = ctypes.c_void_p(0)
        self._check(
            int(self._cuStreamEndCapture(stream, ctypes.byref(graph))),
            "cuStreamEndCapture",
        )
        graph_exec = ctypes.c_void_p(0)
        try:
            if self._cuGraphInstantiateWithFlags is not None:
                self._check(
                    int(self._cuGraphInstantiateWithFlags(ctypes.byref(graph_exec), graph, 0)),
                    "cuGraphInstantiateWithFlags",
                )
            else:
                self._check(
                    int(self._cuGraphInstantiate(ctypes.byref(graph_exec), graph, None, None, 0)),
                    "cuGraphInstantiate",
                )
            for _ in range(max(1, replays)):
                self._check(int(self._cuGraphLaunch(graph_exec, stream)), "cuGraphLaunch")
            self.sync_stream(stream)
        finally:
            if graph_exec.value:
                self._cuGraphExecDestroy(graph_exec)
            if graph.value:
                self._cuGraphDestroy(graph)


def _f32_to_bf16(arr: npt.NDArray[np.float32]) -> npt.NDArray[np.uint16]:
    u32 = arr.astype(np.float32).view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    nan_q = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_q, rounded).astype(np.uint16)


def _pack_e2m1_nibbles(nibbles: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    num_tokens, hidden_dim = nibbles.shape
    packed = np.zeros((num_tokens, (hidden_dim + 1) // 2), dtype=np.uint8)
    packed[:, :] = nibbles[:, 0::2] & np.uint8(0x0F)
    if hidden_dim > 1:
        odd = nibbles[:, 1::2]
        packed[:, : odd.shape[1]] |= (odd & np.uint8(0x0F)) << np.uint8(4)
    return packed


def _build_deterministic_vectors() -> dict[str, Any]:
    """Construct canonical Gate-2 test vectors matching docs/BREV_GATE2_RUNBOOK.md."""
    rng = np.random.default_rng(20261231)
    hidden_dim = 256
    num_tokens = 4
    num_rows = 16

    # 1. Engram FP8 OCP E4M3 + SiLU gate vector
    valid_fp8 = np.array([c for c in range(256) if c not in (0x7F, 0xFF)], dtype=np.uint8)
    engram_table_fp8 = valid_fp8[rng.integers(0, len(valid_fp8), size=(num_rows, hidden_dim))]
    engram_keys = np.array([11, 42, 99991, 7], dtype=np.uint64)
    engram_scales = rng.uniform(0.5, 1.5, size=(num_rows,)).astype(np.float32)
    engram_gates = np.array([1.25, -2.0, 0.0, 3.5], dtype=np.float32)

    # 2. GLM BF16 cancellation-safety vector (g=1.0, x1=1e4, x2=1e-6)
    x1_bf16 = _f32_to_bf16(rng.uniform(-4.0, 4.0, size=(num_tokens, hidden_dim)).astype(np.float32))
    x2_bf16 = _f32_to_bf16(rng.uniform(-4.0, 4.0, size=(num_tokens, hidden_dim)).astype(np.float32))
    x1_bf16[0, :] = _f32_to_bf16(np.full(hidden_dim, 1e4, dtype=np.float32))
    x2_bf16[0, :] = _f32_to_bf16(np.full(hidden_dim, 1e-6, dtype=np.float32))
    glm_gate = np.array([1.0, 0.25, 0.5, 0.75], dtype=np.float32)
    glm_weight = rng.uniform(0.5, 1.5, size=(hidden_dim,)).astype(np.float32)
    glm_kv_mask = np.array([0, 1, 0, 1], dtype=np.uint8)

    # 3. GLM MXFP4 edge vector (E8M0=0x00 subnormal + E8M0=0xFF qNaN poisoning)
    n1_mx = rng.integers(0, 16, size=(num_tokens, hidden_dim), dtype=np.uint8)
    n2_mx = rng.integers(0, 16, size=(num_tokens, hidden_dim), dtype=np.uint8)
    mx_scales_1 = rng.integers(125, 130, size=(num_tokens, hidden_dim // 32), dtype=np.uint8)
    mx_scales_2 = rng.integers(125, 130, size=(num_tokens, hidden_dim // 32), dtype=np.uint8)
    mx_scales_1[0, :] = 0x00  # 2^-127 subnormal
    mx_scales_1[1, 0] = 0xFF  # qNaN block poison

    # 4. GLM NVFP4 edge vector (E4M3=0x7F NaN with global_scale=0.0)
    nv_scales_1 = rng.integers(0x28, 0x48, size=(num_tokens, hidden_dim // 16), dtype=np.uint8)
    nv_scales_2 = rng.integers(0x28, 0x48, size=(num_tokens, hidden_dim // 16), dtype=np.uint8)
    nv_scales_1[2, 0] = 0x7F

    return {
        "hidden_dim": hidden_dim,
        "num_tokens": num_tokens,
        "num_rows": num_rows,
        "engram_table_fp8": engram_table_fp8,
        "engram_keys": engram_keys,
        "engram_scales": engram_scales,
        "engram_gates": engram_gates,
        "x1_bf16": x1_bf16,
        "x2_bf16": x2_bf16,
        "glm_gate": glm_gate,
        "glm_weight": glm_weight,
        "glm_kv_mask": glm_kv_mask,
        "p1_mx": _pack_e2m1_nibbles(n1_mx),
        "p2_mx": _pack_e2m1_nibbles(n2_mx),
        "mx_scales_1": mx_scales_1,
        "mx_scales_2": mx_scales_2,
        "nv_scales_1": nv_scales_1,
        "nv_scales_2": nv_scales_2,
    }


def _compare_bf16_arrays(
    name: str,
    gpu_out: npt.NDArray[np.uint16],
    cpu_out: npt.NDArray[np.uint16],
) -> ParityCaseResult:
    """Compare BF16 uint16 outputs allowing canonical qNaN bit equivalence for NaN lanes."""
    gpu_is_nan = (gpu_out & np.uint16(0x7FFF)) > np.uint16(0x7F80)
    cpu_is_nan = (cpu_out & np.uint16(0x7FFF)) > np.uint16(0x7F80)
    both_nan = gpu_is_nan & cpu_is_nan
    exact_eq = (gpu_out == cpu_out) | both_nan
    mismatches = int(np.count_nonzero(~exact_eq))
    total = int(gpu_out.size)
    return ParityCaseResult(
        name=name,
        passed=(mismatches == 0),
        mismatched_elements=mismatches,
        total_elements=total,
        detail=f"{total - mismatches}/{total} exact BF16 elements matched (0-ULP + qNaN parity).",
    )


def run_harness(
    *,
    arch: SmArch,
    build_dir: Path,
    dry_run: bool = False,
    graph_replays: int = 1000,
    device_ordinal: int = 0,
) -> tuple[int, dict[str, Any]]:
    """Run silicon parity harness (or `--dry-run` CPU diagnostic); return (exit_code, report)."""
    repo_root = Path(__file__).resolve().parent.parent
    lib_path = compile_cpu_parity_bridge(repo_root)
    bridge = CpuParityBridge(lib_path)

    engram_cubin = build_dir / f"engram_hbm_gather_{arch.value}.cubin"
    glm_cubin = build_dir / f"glm_loop_fused_pass_{arch.value}.cubin"
    vecs = _build_deterministic_vectors()
    hidden_dim: int = vecs["hidden_dim"]
    num_tokens: int = vecs["num_tokens"]
    num_rows: int = vecs["num_rows"]

    # Always compute host ISO C++20 reference outputs first.
    ref_engram = bridge.engram_hbm_gather(
        vecs["engram_table_fp8"],
        vecs["engram_keys"],
        hidden_dim=hidden_dim,
        local_table_rows=num_rows,
        dtype_mode=DtypeMode.FP8_OCP_E4M3,
        gate_mode=GateMode.SILU,
        shard_mode=ShardMode.COLUMN,
        shard_rank=0,
        shard_count=1,
        use_prehashed=False,
        hash_salt=0xA5A5A5A55A5A5A5A,
        row_scales=vecs["engram_scales"],
        gate_in=vecs["engram_gates"],
        aligned_16=True,
    )
    kv_ref_bf16 = np.full((num_tokens, hidden_dim), 0xBEEF, dtype=np.uint16)
    ref_glm_bf16, _ = bridge.glm_loop_fused_pass_bf16(
        vecs["x1_bf16"],
        vecs["x2_bf16"],
        gate_per_token=vecs["glm_gate"],
        norm_weight=vecs["glm_weight"],
        kv_reuse_mask=vecs["glm_kv_mask"],
        kv_cache_bf16=kv_ref_bf16,
        eps=1e-6,
        aligned_16=True,
    )
    ref_glm_mxfp4, _ = bridge.glm_loop_fused_pass_mxfp4(
        vecs["p1_mx"],
        vecs["mx_scales_1"],
        vecs["p2_mx"],
        vecs["mx_scales_2"],
        hidden_dim=hidden_dim,
        gate_per_token=vecs["glm_gate"],
        norm_weight=vecs["glm_weight"],
        eps=1e-6,
        aligned_16=True,
    )
    ref_glm_nvfp4, _ = bridge.glm_loop_fused_pass_nvfp4(
        vecs["p1_mx"],
        vecs["nv_scales_1"],
        0.0,
        vecs["p2_mx"],
        vecs["nv_scales_2"],
        1.0,
        hidden_dim=hidden_dim,
        gate_per_token=vecs["glm_gate"],
        norm_weight=vecs["glm_weight"],
        eps=1e-6,
        aligned_16=True,
    )

    driver, driver_err = CudaDriver.try_load()

    if dry_run:
        return 0, {
            "mode": "dry_run",
            "arch": arch.value,
            "status": "DRY_RUN_READY",
            "cpu_parity_lib": str(lib_path),
            "cuda_driver_available": driver is not None,
            "cuda_driver_detail": driver.lib_path if driver is not None else driver_err,
            "cubins": {
                "engram_hbm_gather": {"path": str(engram_cubin), "exists": engram_cubin.is_file()},
                "glm_loop_fused_pass": {"path": str(glm_cubin), "exists": glm_cubin.is_file()},
            },
            "cpu_reference_shapes": {
                "engram_fp8_silu": list(ref_engram.shape),
                "glm_bf16": list(ref_glm_bf16.shape),
                "glm_mxfp4": list(ref_glm_mxfp4.shape),
                "glm_nvfp4": list(ref_glm_nvfp4.shape),
            },
        }

    if driver is None:
        return 2, {
            "mode": "silicon",
            "arch": arch.value,
            "status": "NO_CUDA_DRIVER",
            "error": driver_err,
            "remediation": (
                "Run on a physical NVIDIA Hopper/Blackwell host with NVIDIA driver installed, "
                "or pass --dry-run for CPU-only host reference validation."
            ),
        }

    missing = [str(p) for p in (engram_cubin, glm_cubin) if not p.is_file()]
    if missing:
        return 2, {
            "mode": "silicon",
            "arch": arch.value,
            "status": "MISSING_CUBIN",
            "missing_files": missing,
            "remediation": "Compile Gate-1 .cubin artifacts first via scripts/run_gate1.sh.",
        }

    ctx = driver.init_and_create_context(device_ordinal=device_ordinal)
    stream = driver.create_stream()
    allocs: list[ctypes.c_uint64] = []
    modules: list[ctypes.c_void_p] = []
    results: list[ParityCaseResult] = []
    graph_replay_passed = False

    def _track(dptr: ctypes.c_uint64) -> ctypes.c_uint64:
        allocs.append(dptr)
        return dptr

    try:
        mod_engram = driver.load_module(engram_cubin)
        modules.append(mod_engram)
        fn_engram = driver.get_function(mod_engram, "engram_hbm_gather")

        mod_glm = driver.load_module(glm_cubin)
        modules.append(mod_glm)
        fn_glm_bf16 = driver.get_function(mod_glm, "glm_loop_fused_pass_bf16")
        fn_glm_mx = driver.get_function(mod_glm, "glm_loop_fused_pass_mxfp4")
        fn_glm_nv = driver.get_function(mod_glm, "glm_loop_fused_pass_nvfp4")

        # --- Case 1: engram_hbm_gather (FP8 + SiLU + SplitMix64) ---
        d_tbl = _track(driver.alloc_and_copy_htod(vecs["engram_table_fp8"]))
        d_keys = _track(driver.alloc_and_copy_htod(vecs["engram_keys"]))
        d_scales = _track(driver.alloc_and_copy_htod(vecs["engram_scales"]))
        d_gates = _track(driver.alloc_and_copy_htod(vecs["engram_gates"]))
        d_engram_out = _track(driver.alloc_empty(ref_engram.nbytes))
        engram_aligned = int((d_tbl.value & 0xF) == 0 and (d_engram_out.value & 0xF) == 0)

        engram_params: list[Any] = [
            d_tbl,
            d_keys,
            d_scales,
            d_gates,
            d_engram_out,
            ctypes.c_uint32(num_tokens),
            ctypes.c_uint32(hidden_dim),
            ctypes.c_uint64(num_rows),
            ctypes.c_uint64(0xA5A5A5A55A5A5A5A),
            ctypes.c_uint32(int(DtypeMode.FP8_OCP_E4M3)),
            ctypes.c_uint32(int(GateMode.SILU)),
            ctypes.c_uint32(int(ShardMode.COLUMN)),
            ctypes.c_uint32(0),
            ctypes.c_uint32(1),
            ctypes.c_uint32(0),
            ctypes.c_uint32(engram_aligned),
        ]
        driver.launch_kernel(fn_engram, grid_x=num_tokens, block_x=256, stream=stream, params=engram_params)
        driver.sync_stream(stream)
        gpu_engram = np.empty_like(ref_engram)
        driver.copy_dtoh(d_engram_out, gpu_engram)
        results.append(_compare_bf16_arrays("engram_hbm_gather_fp8_silu", gpu_engram, ref_engram))

        # --- Case 2: glm_loop_fused_pass_bf16 (cancellation + KV sentinel) ---
        d_x1 = _track(driver.alloc_and_copy_htod(vecs["x1_bf16"]))
        d_x2 = _track(driver.alloc_and_copy_htod(vecs["x2_bf16"]))
        d_g = _track(driver.alloc_and_copy_htod(vecs["glm_gate"]))
        d_w = _track(driver.alloc_and_copy_htod(vecs["glm_weight"]))
        d_mask = _track(driver.alloc_and_copy_htod(vecs["glm_kv_mask"]))
        d_out_bf16 = _track(driver.alloc_empty(ref_glm_bf16.nbytes))
        kv_init = np.full((num_tokens, hidden_dim), 0xBEEF, dtype=np.uint16)
        d_kv = _track(driver.alloc_and_copy_htod(kv_init))
        bf16_aligned = int(
            (d_x1.value & 0xF) == 0
            and (d_x2.value & 0xF) == 0
            and (d_w.value & 0xF) == 0
            and (d_out_bf16.value & 0xF) == 0
            and (d_kv.value & 0xF) == 0
        )

        glm_bf16_params: list[Any] = [
            d_x1,
            d_x2,
            d_g,
            d_w,
            d_mask,
            d_out_bf16,
            d_kv,
            ctypes.c_uint32(num_tokens),
            ctypes.c_uint32(hidden_dim),
            ctypes.c_float(1e-6),
            ctypes.c_uint32(bf16_aligned),
        ]
        driver.launch_kernel(fn_glm_bf16, grid_x=num_tokens, block_x=256, stream=stream, params=glm_bf16_params)
        driver.sync_stream(stream)
        gpu_bf16 = np.empty_like(ref_glm_bf16)
        gpu_kv = np.empty_like(kv_ref_bf16)
        driver.copy_dtoh(d_out_bf16, gpu_bf16)
        driver.copy_dtoh(d_kv, gpu_kv)
        results.append(_compare_bf16_arrays("glm_loop_fused_pass_bf16", gpu_bf16, ref_glm_bf16))
        results.append(_compare_bf16_arrays("glm_loop_fused_pass_bf16_kv_cache", gpu_kv, kv_ref_bf16))

        # --- Case 3: glm_loop_fused_pass_mxfp4 (E8M0=0x00 + 0xFF) ---
        d_p1 = _track(driver.alloc_and_copy_htod(vecs["p1_mx"]))
        d_p2 = _track(driver.alloc_and_copy_htod(vecs["p2_mx"]))
        d_ms1 = _track(driver.alloc_and_copy_htod(vecs["mx_scales_1"]))
        d_ms2 = _track(driver.alloc_and_copy_htod(vecs["mx_scales_2"]))
        d_out_mx = _track(driver.alloc_empty(ref_glm_mxfp4.nbytes))
        null_ptr = ctypes.c_uint64(0)
        mx_params: list[Any] = [
            d_p1,
            d_ms1,
            d_p2,
            d_ms2,
            d_g,
            d_w,
            null_ptr,
            d_out_mx,
            null_ptr,
            ctypes.c_uint32(num_tokens),
            ctypes.c_uint32(hidden_dim),
            ctypes.c_float(1e-6),
            ctypes.c_uint32(1),
        ]
        driver.launch_kernel(fn_glm_mx, grid_x=num_tokens, block_x=256, stream=stream, params=mx_params)
        driver.sync_stream(stream)
        gpu_mx = np.empty_like(ref_glm_mxfp4)
        driver.copy_dtoh(d_out_mx, gpu_mx)
        results.append(_compare_bf16_arrays("glm_loop_fused_pass_mxfp4", gpu_mx, ref_glm_mxfp4))

        # --- Case 4: glm_loop_fused_pass_nvfp4 (E4M3=0x7F + global_scale=0.0) ---
        d_ns1 = _track(driver.alloc_and_copy_htod(vecs["nv_scales_1"]))
        d_ns2 = _track(driver.alloc_and_copy_htod(vecs["nv_scales_2"]))
        d_out_nv = _track(driver.alloc_empty(ref_glm_nvfp4.nbytes))
        nv_params: list[Any] = [
            d_p1,
            d_ns1,
            ctypes.c_float(0.0),
            d_p2,
            d_ns2,
            ctypes.c_float(1.0),
            d_g,
            d_w,
            null_ptr,
            d_out_nv,
            null_ptr,
            ctypes.c_uint32(num_tokens),
            ctypes.c_uint32(hidden_dim),
            ctypes.c_float(1e-6),
            ctypes.c_uint32(1),
        ]
        driver.launch_kernel(fn_glm_nv, grid_x=num_tokens, block_x=256, stream=stream, params=nv_params)
        driver.sync_stream(stream)
        gpu_nv = np.empty_like(ref_glm_nvfp4)
        driver.copy_dtoh(d_out_nv, gpu_nv)
        results.append(_compare_bf16_arrays("glm_loop_fused_pass_nvfp4", gpu_nv, ref_glm_nvfp4))

        # --- Case 5: CUDA Graph Capture & Replay Safety ---
        def _capture_pair() -> None:
            driver.launch_kernel(
                fn_engram, grid_x=num_tokens, block_x=256, stream=stream, params=engram_params
            )
            driver.launch_kernel(
                fn_glm_bf16, grid_x=num_tokens, block_x=256, stream=stream, params=glm_bf16_params
            )

        driver.capture_and_replay_graph(stream, _capture_pair, replays=graph_replays)
        replay_engram = np.empty_like(ref_engram)
        driver.copy_dtoh(d_engram_out, replay_engram)
        replay_res = _compare_bf16_arrays("cuda_graph_replay_engram", replay_engram, ref_engram)
        results.append(replay_res)
        graph_replay_passed = replay_res.passed
    finally:
        for dptr in reversed(allocs):
            driver.free(dptr)
        for mod in reversed(modules):
            driver.unload_module(mod)
        driver.destroy_stream(stream)
        driver.destroy_context(ctx)

    all_passed = all(r.passed for r in results) and graph_replay_passed
    return (0 if all_passed else 1), {
        "mode": "silicon",
        "arch": arch.value,
        "status": "PASS" if all_passed else "FAIL",
        "cuda_driver": driver.lib_path,
        "cpu_parity_lib": str(lib_path),
        "graph_replays": graph_replays,
        "graph_replay_passed": graph_replay_passed,
        "cases": [
            {
                "name": r.name,
                "passed": r.passed,
                "mismatched_elements": r.mismatched_elements,
                "total_elements": r.total_elements,
                "detail": r.detail,
            }
            for r in results
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gate-2 physical NVIDIA silicon parity & CUDA Graph capture harness."
    )
    parser.add_argument(
        "--arch",
        required=True,
        choices=[a.value for a in SmArch],
        help="Target SM architecture (sm_90a, sm_100a, sm_103a).",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=Path("build"),
        help="Directory containing Gate-1 compiled .cubin artifacts (default: build).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run CPU host parity vectors and inspect driver/cubin availability without GPU.",
    )
    parser.add_argument(
        "--graph-replays",
        type=int,
        default=1000,
        help="Number of CUDA Graph replays to execute during capture verification (default: 1000).",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device ordinal for silicon verification (default: 0).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path to write JSON parity report.",
    )
    args = parser.parse_args(argv)

    rc, report = run_harness(
        arch=SmArch(args.arch),
        build_dir=args.build_dir,
        dry_run=args.dry_run,
        graph_replays=args.graph_replays,
        device_ordinal=args.device,
    )
    rendered = json.dumps(report, indent=2) + "\n"
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
