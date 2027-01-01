# SPDX-License-Identifier: Apache-2.0
"""Strict Pydantic v2 contracts for the cuda-magic-box GPU Hypervisor Planner & Emitter."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

BYTES_PER_GIB: int = 1024**3
BYTES_PER_GB_DEC: int = 10**9
DEC_GB_TO_GIB: float = float(BYTES_PER_GB_DEC) / float(BYTES_PER_GIB)

_VM_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_SAFE_ABS_POSIX_PATH_RE = re.compile(r"^/(?:[A-Za-z0-9._-]+/)*[A-Za-z0-9._-]+/?$")
_REASONING_PARSER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_EXTRA_ARG_FORBIDDEN_CHARS: frozenset[str] = frozenset(";|&`$<>'\"\\()\n\r")
_EXTRA_ARG_BANNED_FLAGS: frozenset[str] = frozenset(
    {
        "--host",
        "--port",
        "--api-key",
        "--dist-init-addr",
        "--allowed-local-media-path",
        "--allow-local-media-files",
        "--enable-local-media",
        "--ssl-keyfile",
        "--ssl-certfile",
    }
)


def _validate_extra_args(tokens: list[str], vm_id: str) -> None:
    """Reject shell metacharacters, control chars, and unsafe safety/bind flag overrides."""
    for tok in tokens:
        if not tok or not tok.strip():
            raise ValueError(f"VM {vm_id}: extra_args cannot contain empty or blank tokens.")
        for ch in tok:
            if ord(ch) < 32 or ord(ch) == 127 or ch in _EXTRA_ARG_FORBIDDEN_CHARS:
                raise ValueError(
                    f"VM {vm_id}: extra_args token {tok!r} contains forbidden shell metacharacter "
                    f"or control character {ch!r}."
                )
        flag = tok.split("=", 1)[0].strip().lower()
        if flag in _EXTRA_ARG_BANNED_FLAGS:
            raise ValueError(
                f"VM {vm_id}: extra_args cannot override safety/bind flag {flag!r}; "
                "use the dedicated validated AiVmSpec fields instead."
            )


def _validate_clean_abs_posix_path(value: str, field_name: str) -> str:
    """Reject relative paths, traversal ('..'), Docker bind-mount ':', whitespace, quotes, and control chars."""
    if not value or not value.startswith("/"):
        raise ValueError(
            f"{field_name} must be a clean absolute POSIX path (got {value!r})."
        )
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in value):
        raise ValueError(
            f"{field_name} cannot contain whitespace or control characters (got {value!r})."
        )
    if ":" in value or "'" in value or '"' in value:
        raise ValueError(
            f"{field_name} cannot contain ':', quotes, or volume-mount option separators (got {value!r})."
        )
    if not _SAFE_ABS_POSIX_PATH_RE.fullmatch(value):
        raise ValueError(
            f"{field_name} must be a clean non-root absolute POSIX path matching "
            f"{_SAFE_ABS_POSIX_PATH_RE.pattern!r} (got {value!r})."
        )
    parts = [segment for segment in value.split("/") if segment]
    if any(segment in (".", "..") for segment in parts):
        raise ValueError(
            f"{field_name} cannot contain '.' or '..' traversal segments (got {value!r})."
        )
    return value


class StrictModel(BaseModel):
    """Frozen, extra-forbidding contract base model."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class CudaSKU(StrEnum):
    """Supported NVIDIA Hopper & Blackwell data-center GPU SKUs."""

    H100_SXM = "H100_SXM"
    H100_NVL = "H100_NVL"
    H200_SXM = "H200_SXM"
    B200_SXM = "B200_SXM"
    B300_SXM = "B300_SXM"


class SmArch(StrEnum):
    """Architecture-accelerated NVIDIA CUDA SM targets."""

    SM_90A = "sm_90a"
    SM_100A = "sm_100a"
    SM_103A = "sm_103a"


class InterconnectFabric(StrEnum):
    """Intra-node GPU interconnect fabric topology."""

    NVSWITCH_4 = "nvswitch_4"
    NVLINK_BRIDGE_PAIR = "nvlink_bridge_pair"
    NVSWITCH_5 = "nvswitch_5"


class QuantFormat(StrEnum):
    """Supported model weight quantization formats for mixed-quant co-tenancy."""

    NVFP4 = "nvfp4"
    MXFP4 = "mxfp4"
    FP8_E4M3 = "fp8_e4m3"
    AWQ_INT4 = "awq_int4"
    BF16 = "bf16"


class PartitionMode(StrEnum):
    """Hardware/software GPU virtualization mode for an AI VM."""

    EXCLUSIVE = "exclusive"
    MIG = "mig"
    MPS = "mps"
    MPS_ON_MIG = "mps_on_mig"
    STATIC_COLOCATED = "static_colocated"


class IsolationMode(StrEnum):
    """Container vs host process isolation style."""

    HARD = "hard"
    SOFT = "soft"


class AttentionBackend(StrEnum):
    """SGLang CUDA attention kernel backends."""

    AUTO = "auto"
    FA3 = "fa3"
    FLASHINFER = "flashinfer"
    TRTLLM_MLA = "trtllm_mla"
    TRTLLM_MHA = "trtllm_mha"
    TRITON = "triton"


class GemmBackend(StrEnum):
    """SGLang CUDA GEMM kernel backends."""

    AUTO = "auto"
    FLASHINFER_CUTLASS = "flashinfer_cutlass"
    FLASHINFER_TRTLLM = "flashinfer_trtllm"
    DEEPGEMM = "deepgemm"
    MARLIN = "marlin"
    CUBLASLT = "cublaslt"
    TRITON = "triton"


class MoeBackend(StrEnum):
    """SGLang CUDA Mixture-of-Experts runner backends."""

    AUTO = "auto"
    FLASHINFER_CUTLASS = "flashinfer_cutlass"
    FLASHINFER_TRTLLM = "flashinfer_trtllm"
    DEEPGEMM = "deepgemm"
    MARLIN = "marlin"
    TRITON = "triton"


class EngramPlacement(StrEnum):
    """Placement strategy for DeepSeek Engram conditional memory tables."""

    HBM_FULL = "hbm_full"
    HYBRID_HBM_CACHE = "hybrid_hbm_cache"
    HOST_OFFLOAD = "host_offload"


class VmStatus(StrEnum):
    """Deterministic feasibility and performance tier for a planned AI VM."""

    OPTIMAL = "OPTIMAL"
    FEASIBLE = "FEASIBLE"
    TIGHT = "TIGHT"
    DEGRADED_COMPUTE = "DEGRADED_COMPUTE"
    OOM = "OOM"


class Severity(StrEnum):
    """Diagnostic severity level."""

    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"


class EngramSpec(StrictModel):
    """DeepSeek Engram conditional memory lookup table configuration."""

    params_b: PositiveFloat = 196.0
    dtype: QuantFormat = QuantFormat.FP8_E4M3
    placement: EngramPlacement = EngramPlacement.HBM_FULL
    hbm_cache_gib: float = Field(default=0.0, ge=0.0)
    shard_mode: Literal["column", "row"] = "column"
    ngram_orders: tuple[int, ...] = (2, 3, 4)
    included_in_checkpoint_override: bool = False

    @model_validator(mode="after")
    def check_placement_cache(self) -> EngramSpec:
        if self.placement == EngramPlacement.HYBRID_HBM_CACHE and self.hbm_cache_gib <= 0.0:
            raise ValueError("hybrid_hbm_cache requires hbm_cache_gib > 0")
        if self.placement == EngramPlacement.HBM_FULL and self.hbm_cache_gib > 0.0:
            raise ValueError("hbm_full cannot also specify hbm_cache_gib > 0")
        return self


class LoopTransformerSpec(StrictModel):
    """Looped recursive Transformer specification (e.g., GLM-5.4 26 + 28x2 + 24)."""

    prelude_layers: PositiveInt = 26
    loop_layers: PositiveInt = 28
    loop_iterations: PositiveInt = Field(default=2, ge=1)
    coda_layers: PositiveInt = 24
    reuse_sparse_kv_indices: bool = True
    loop_swa_window_tokens: PositiveInt = 128

    @property
    def physical_layers(self) -> int:
        return self.prelude_layers + self.loop_layers + self.coda_layers

    @property
    def effective_layers(self) -> int:
        return self.prelude_layers + (self.loop_layers * self.loop_iterations) + self.coda_layers


class ModelWorkloadSpec(StrictModel):
    """Model weight, mixed-quantization, KV-cache, and layer geometry specification."""

    model_id: str
    hf_repo: str
    checkpoint_provenance: str = "official"
    backbone_params_b: PositiveFloat
    weight_dtype: QuantFormat
    checkpoint_size_gb_override: PositiveFloat | None = None
    effective_bytes_per_param_override: PositiveFloat | None = None
    kv_bytes_per_token: PositiveFloat
    is_mla: bool = False
    kv_is_mla_replicated_under_tp: bool = False
    target_context_tokens: PositiveInt = 131072
    engram: EngramSpec | None = None
    loop_spec: LoopTransformerSpec | None = None
    hidden_size: PositiveInt | None = None
    intermediate_size: PositiveInt | None = None
    moe_intermediate_size: PositiveInt | None = None
    num_attention_heads: PositiveInt | None = None
    num_experts: PositiveInt | None = None
    top_k: PositiveInt | None = None


class AiVmSpec(StrictModel):
    """One virtualized AI inference VM (whole-GPU island, MIG slice, MPS tenant, MPS-on-MIG, or static co-located)."""

    vm_id: str
    name: str
    engine: Literal["sglang", "vllm"] = "sglang"
    container_image: str | None = None
    sla_tier: Literal["realtime", "standard", "batch"] = "standard"
    partition_mode: PartitionMode = PartitionMode.EXCLUSIVE
    gpu_indices: tuple[int, ...] = Field(min_length=1, max_length=8)
    numa_node: int = Field(default=0, ge=0, le=7)
    mig_profile: str | None = None
    mig_slice_id: str | None = None
    mig_placement_start: int | None = Field(default=None, ge=0, le=6)
    mps_active_thread_pct: float | None = Field(default=None, gt=0.0, le=100.0)
    mps_pinned_mem_limit_gib: PositiveFloat | None = None
    hbm_budget_gib: PositiveFloat | None = None
    http_port: int = Field(ge=1024, le=65535)
    master_port: int = Field(ge=1024, le=65535)
    tp_size: PositiveInt = 1
    ep_size: PositiveInt = 1
    enable_dp_attention: bool = False
    attention_backend: AttentionBackend = AttentionBackend.AUTO
    gemm_backend: GemmBackend = GemmBackend.AUTO
    moe_runner_backend: MoeBackend = MoeBackend.AUTO
    page_size: PositiveInt = 16
    cuda_graph_max_bs: PositiveInt = 64
    disable_cuda_graph: bool = False
    mem_fraction_static: float | None = Field(default=None, gt=0.02, le=0.95)
    ple_offload_backend: Literal["none", "pinned", "cpu"] = "none"
    reasoning_parser: str | None = None
    extra_args: list[str] = Field(default_factory=list)
    allow_local_media_files: bool = False
    allowed_local_media_path: str | None = None
    enable_cache_report: bool = True
    runtime_overhead_gib_per_gpu: float | None = Field(default=None, ge=0.0)
    cuda_graph_workspace_gib_per_gpu: float | None = Field(default=None, ge=0.0)
    activation_workspace_gib_per_gpu: float | None = Field(default=None, ge=0.0)
    min_kv_headroom_gib: float = Field(default=2.0, ge=0.0)
    use_patch: bool = False
    workload: ModelWorkloadSpec

    @model_validator(mode="after")
    def validate_vm_mode_contract(self) -> AiVmSpec:
        if not _VM_ID_RE.match(self.vm_id):
            raise ValueError(
                f"Invalid vm_id {self.vm_id!r}: must match ^[a-z0-9][a-z0-9_-]{{0,47}}$."
            )
        if len(set(self.gpu_indices)) != len(self.gpu_indices):
            raise ValueError(f"VM {self.vm_id}: duplicate GPU index in {self.gpu_indices}.")
        if self.reasoning_parser is not None and not _REASONING_PARSER_RE.fullmatch(
            self.reasoning_parser
        ):
            raise ValueError(
                f"VM {self.vm_id}: invalid reasoning_parser {self.reasoning_parser!r}; "
                "must match ^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$."
            )
        if self.extra_args:
            _validate_extra_args(self.extra_args, self.vm_id)
        if self.allowed_local_media_path is not None:
            _validate_clean_abs_posix_path(
                self.allowed_local_media_path, "allowed_local_media_path"
            )
            if not self.allow_local_media_files:
                raise ValueError(
                    f"VM {self.vm_id}: allowed_local_media_path requires "
                    "allow_local_media_files=True."
                )

        # RT-01: Hard ban on multi-GPU TP/EP under MIG, MPS, or MPS_ON_MIG.
        if self.partition_mode == PartitionMode.EXCLUSIVE:
            if self.mig_profile is not None or self.mig_slice_id is not None:
                raise ValueError(
                    f"VM {self.vm_id}: EXCLUSIVE mode cannot specify mig_profile or mig_slice_id."
                )
            if self.mps_active_thread_pct is not None or self.mps_pinned_mem_limit_gib is not None:
                raise ValueError(
                    f"VM {self.vm_id}: EXCLUSIVE mode cannot specify MPS thread/memory limits."
                )
            if self.tp_size > len(self.gpu_indices):
                raise ValueError(
                    f"VM {self.vm_id}: tp_size ({self.tp_size}) exceeds assigned GPUs "
                    f"({len(self.gpu_indices)})."
                )
            if self.ep_size > len(self.gpu_indices):
                raise ValueError(
                    f"VM {self.vm_id}: ep_size ({self.ep_size}) exceeds assigned GPUs "
                    f"({len(self.gpu_indices)})."
                )
            if not self.enable_dp_attention and self.tp_size < len(self.gpu_indices):
                raise ValueError(
                    f"VM {self.vm_id}: tp_size ({self.tp_size}) is less than assigned GPUs "
                    f"({len(self.gpu_indices)}) with enable_dp_attention=False; idle GPUs "
                    "would over-count HBM capacity."
                )
        elif self.partition_mode == PartitionMode.STATIC_COLOCATED:
            if self.mig_profile is not None or self.mig_slice_id is not None:
                raise ValueError(
                    f"VM {self.vm_id}: STATIC_COLOCATED mode cannot specify mig_profile or mig_slice_id."
                )
            if self.mps_pinned_mem_limit_gib is not None:
                raise ValueError(
                    f"VM {self.vm_id}: STATIC_COLOCATED mode cannot set mps_pinned_mem_limit_gib "
                    "(use hbm_budget_gib or mem_fraction_static)."
                )
            if self.tp_size > len(self.gpu_indices):
                raise ValueError(
                    f"VM {self.vm_id}: tp_size ({self.tp_size}) exceeds assigned GPUs "
                    f"({len(self.gpu_indices)})."
                )
            if self.ep_size > len(self.gpu_indices):
                raise ValueError(
                    f"VM {self.vm_id}: ep_size ({self.ep_size}) exceeds assigned GPUs "
                    f"({len(self.gpu_indices)})."
                )
            if not self.enable_dp_attention and self.tp_size < len(self.gpu_indices):
                raise ValueError(
                    f"VM {self.vm_id}: tp_size ({self.tp_size}) is less than assigned GPUs "
                    f"({len(self.gpu_indices)}) with enable_dp_attention=False; idle GPUs "
                    "would over-count HBM capacity."
                )
        elif self.partition_mode == PartitionMode.MIG:
            if len(self.gpu_indices) != 1 or self.tp_size != 1 or self.ep_size != 1:
                raise ValueError(
                    f"MIG_MULTI_GPU_FORBIDDEN: VM {self.vm_id} uses MIG mode, which disables "
                    "cross-GPU NVLink P2P; requires len(gpu_indices)==1, tp_size==1, ep_size==1."
                )
            if not self.mig_profile:
                raise ValueError(f"VM {self.vm_id}: MIG mode requires mig_profile.")
            if self.mps_active_thread_pct is not None or self.mps_pinned_mem_limit_gib is not None:
                raise ValueError(
                    f"VM {self.vm_id}: pure MIG mode cannot set MPS parameters (use mps_on_mig)."
                )
        elif self.partition_mode == PartitionMode.MPS:
            if len(self.gpu_indices) != 1 or self.tp_size != 1 or self.ep_size != 1:
                raise ValueError(
                    f"MPS_MULTI_GPU_FORBIDDEN: VM {self.vm_id} uses MPS mode, which breaks "
                    "multi-GPU CUDA IPC/NCCL P2P; requires len(gpu_indices)==1, tp_size==1, ep_size==1."
                )
            if self.mig_profile is not None or self.mig_slice_id is not None:
                raise ValueError(f"VM {self.vm_id}: pure MPS mode cannot set MIG parameters.")
            if self.mps_active_thread_pct is None:
                raise ValueError(
                    f"VM {self.vm_id}: MPS mode requires mps_active_thread_pct in (0, 100]."
                )
        elif self.partition_mode == PartitionMode.MPS_ON_MIG:
            if len(self.gpu_indices) != 1 or self.tp_size != 1 or self.ep_size != 1:
                raise ValueError(
                    f"MPS_MULTI_GPU_FORBIDDEN: VM {self.vm_id} uses MPS_ON_MIG mode; requires "
                    "len(gpu_indices)==1, tp_size==1, ep_size==1."
                )
            if not self.mig_profile:
                raise ValueError(f"VM {self.vm_id}: mps_on_mig requires mig_profile.")
            if not self.mig_slice_id:
                raise ValueError(
                    f"VM {self.vm_id}: mps_on_mig requires mig_slice_id to bind co-tenants."
                )
            if self.mps_active_thread_pct is None:
                raise ValueError(
                    f"VM {self.vm_id}: mps_on_mig requires mps_active_thread_pct in (0, 100]."
                )
        return self


class HypervisorStackConfig(StrictModel):
    """Top-level single-node GPU Hypervisor YAML configuration (1x, 2x, 4x, or 8x GPUs)."""

    stack_name: str
    sku: CudaSKU
    node_gpu_count: Literal[1, 2, 4, 8] = 8
    isolation_mode: IsolationMode = IsolationMode.HARD
    cuda_image: str | None = None
    jit_cache_root: str = "/var/cache/cuda_box"
    mps_pipe_root: str = "/tmp/nvidia-mps"
    allow_mps_sm_oversubscription: bool = True
    vms: tuple[AiVmSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_cluster_invariants(self) -> HypervisorStackConfig:
        _validate_clean_abs_posix_path(self.jit_cache_root, "jit_cache_root")
        _validate_clean_abs_posix_path(self.mps_pipe_root, "mps_pipe_root")

        seen_vm_ids: set[str] = set()
        seen_ports: set[int] = set()
        gpu_tenancy_class: dict[
            int, Literal["EXCLUSIVE", "MPS", "MIG_HOST", "STATIC_COLOCATED"]
        ] = {}
        exclusive_owner: dict[int, str] = {}
        mig_slice_profiles: dict[tuple[int, str], tuple[str, PartitionMode]] = {}

        for vm in self.vms:
            if vm.vm_id in seen_vm_ids:
                raise ValueError(f"Duplicate vm_id: {vm.vm_id}")
            seen_vm_ids.add(vm.vm_id)

            for port in (vm.http_port, vm.master_port):
                if port in seen_ports:
                    raise ValueError(f"Port collision detected across VMs: {port}")
                seen_ports.add(port)

            t_class: Literal["EXCLUSIVE", "MPS", "MIG_HOST", "STATIC_COLOCATED"]
            if vm.partition_mode == PartitionMode.EXCLUSIVE:
                t_class = "EXCLUSIVE"
            elif vm.partition_mode == PartitionMode.MPS:
                t_class = "MPS"
            elif vm.partition_mode == PartitionMode.STATIC_COLOCATED:
                t_class = "STATIC_COLOCATED"
            else:
                t_class = "MIG_HOST"

            for gpu in vm.gpu_indices:
                if not (0 <= gpu < self.node_gpu_count):
                    raise ValueError(
                        f"VM {vm.vm_id}: GPU index {gpu} out of range 0..{self.node_gpu_count - 1}"
                    )
                existing_class = gpu_tenancy_class.get(gpu)
                if existing_class is not None and existing_class != t_class:
                    raise ValueError(
                        f"GPU {gpu} tenancy conflict: cannot mix {existing_class} and {t_class} "
                        f"on the same physical GPU (VM {vm.vm_id})."
                    )
                gpu_tenancy_class[gpu] = t_class

                if t_class == "EXCLUSIVE":
                    if gpu in exclusive_owner:
                        raise ValueError(
                            f"Overlapping EXCLUSIVE GPU index {gpu} between VMs "
                            f"{exclusive_owner[gpu]} and {vm.vm_id}."
                        )
                    exclusive_owner[gpu] = vm.vm_id

            if vm.partition_mode in (PartitionMode.MIG, PartitionMode.MPS_ON_MIG):
                gpu = vm.gpu_indices[0]
                slice_key = (gpu, vm.mig_slice_id or vm.vm_id)
                assert vm.mig_profile is not None
                existing_slice = mig_slice_profiles.get(slice_key)
                if existing_slice is not None:
                    prev_profile, prev_mode = existing_slice
                    if prev_mode != PartitionMode.MPS_ON_MIG or vm.partition_mode != PartitionMode.MPS_ON_MIG:
                        raise ValueError(
                            f"MIG slice_id collision on GPU {gpu} ({slice_key[1]!r}): "
                            "pure MIG slices must be exclusive to one VM."
                        )
                    if prev_profile != vm.mig_profile:
                        raise ValueError(
                            f"MIG slice {slice_key[1]!r} on GPU {gpu} declares conflicting "
                            f"profiles {prev_profile!r} vs {vm.mig_profile!r}."
                        )
                else:
                    mig_slice_profiles[slice_key] = (vm.mig_profile, vm.partition_mode)

        return self


class Diagnostic(StrictModel):
    """Structured planner/auditor diagnostic with actionable remediation."""

    code: str
    severity: Severity
    vm_id: str | None = None
    gpu_index: int | None = None
    message: str
    remediation: str | None = None


class ResolvedBackends(StrictModel):
    """Concrete inference CUDA kernels resolved for an AI VM on a specific SM architecture."""

    attention_backend: AttentionBackend
    gemm_backend: GemmBackend
    moe_runner_backend: MoeBackend | None = None
    quantization_flag: str | None = None
    uses_deepgemm_jit: bool = False
    is_degraded_compute: bool = False
    rationale: str | None = None


class MigPlacement(StrictModel):
    """Exact hardware slot placement for one MIG GPU Instance on a physical GPU."""

    slice_id: str
    profile_name: str
    compute_slices: int
    memory_slices: int
    placement_start: int
    slot_width: int
    usable_hbm_gib: float
    max_mps_clients: int


class MemoryDomainPlan(StrictModel):
    """Shared or isolated HBM accounting domain (1 GPU island, 1 MIG slice, or 1 MPS domain)."""

    domain_id: str
    gpu_indices: tuple[int, ...]
    partition_mode: PartitionMode
    mig_profile: str | None = None
    mig_slice_id: str | None = None
    total_hbm_gib: float
    shared_daemon_overhead_gib: float
    allocated_weights_and_overhead_gib: float
    allocated_pinned_caps_gib: float
    remaining_unallocated_gib: float
    mps_client_count: int = 0
    mps_max_clients: int | None = None
    mps_total_thread_pct: float = 0.0
    vm_ids: tuple[str, ...]


class GpuPhysicalPlan(StrictModel):
    """Physical host-level configuration plan for a single GPU on the node."""

    gpu_index: int
    tenancy_class: Literal["IDLE", "EXCLUSIVE", "MPS", "MIG_HOST", "STATIC_COLOCATED"]
    mig_enabled: bool
    mig_placements: tuple[MigPlacement, ...] = ()
    mig_cgi_ordered_profiles: tuple[str, ...] = ()
    mps_domains: tuple[str, ...] = ()
    assigned_vm_ids: tuple[str, ...] = ()


class VmPlanResult(StrictModel):
    """Deterministic HBM, KV-cache, interconnect, backend, and launch plan for one AI VM."""

    vm_id: str
    name: str
    engine: Literal["sglang", "vllm"] = "sglang"
    container_image: str = ""
    sla_tier: Literal["realtime", "standard", "batch"]
    partition_mode: PartitionMode
    gpu_indices: tuple[int, ...]
    numa_node: int
    boot_order: int = 0
    startup_stage: int = 0
    depends_on_vms: tuple[str, ...] = ()
    mig_profile: str | None = None
    mig_slice_id: str | None = None
    mig_placement_start: int | None = None
    mps_active_thread_pct: float | None = None
    mps_pinned_mem_limit_gib: float | None = None
    domain_id: str
    domain_total_hbm_gib: float
    hbm_budget_gib: float = 0.0
    effective_hbm_budget_gib: float
    prior_allocated_hbm_gib: float = 0.0
    free_vram_at_launch_gib: float = 0.0
    backbone_weights_gib: float
    engram_hbm_gib: float
    engram_host_ram_gib: float
    total_weights_hbm_gib: float
    total_weights_gb_dec: float
    private_overhead_gib: float
    shared_overhead_share_gib: float
    available_kv_gib: float
    pre_kv_utilization_pct: float
    mem_fraction_static: float = 0.0
    recommended_mem_fraction_static: float
    kv_replication_factor: int
    max_kv_tokens: int
    effective_interconnect_bw_gbps: float
    physical_layers: int | None = None
    effective_layers: int | None = None
    backends: ResolvedBackends
    status: VmStatus
    env_vars: dict[str, str]
    launch_command: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]


class PlanResult(StrictModel):
    """Complete deterministic GPU Hypervisor plan for a 1x/2x/4x/8x NVIDIA node."""

    stack_name: str
    sku: CudaSKU
    sm_arch: SmArch
    node_gpu_count: Literal[1, 2, 4, 8]
    cuda_image: str
    isolation_mode: IsolationMode
    gpu_plans: tuple[GpuPhysicalPlan, ...]
    memory_domains: tuple[MemoryDomainPlan, ...]
    vms: tuple[VmPlanResult, ...]
    feasible: bool
    has_degraded_compute: bool
    diagnostics: tuple[Diagnostic, ...]
