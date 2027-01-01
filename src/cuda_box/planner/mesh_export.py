# SPDX-License-Identifier: Apache-2.0
"""Export cuda-magic-box stack plans to canonical magic-box-mesh/v1 & magic-box-node/v1 YAML."""

from __future__ import annotations

import ipaddress
import re
from pathlib import Path
from typing import Any, Literal

import yaml

from cuda_box import __version__
from cuda_box.hardware.profiles import get_hardware_profile
from cuda_box.planner.schema import (
    AiVmSpec,
    HypervisorStackConfig,
    PartitionMode,
    PlanResult,
    QuantFormat,
)

MeshCostTier = Literal["spot_burst", "economy", "workhorse", "flagship"]
VALID_COST_TIERS: frozenset[str] = frozenset({"spot_burst", "economy", "workhorse", "flagship"})

_SLUG_UNSAFE_RE = re.compile(r"[^a-z0-9._-]+")
_HARDWARE_SLICE_KIND: dict[PartitionMode, str] = {
    PartitionMode.EXCLUSIVE: "nvidia_exclusive",
    PartitionMode.MIG: "nvidia_mig",
    PartitionMode.MPS: "nvidia_mps",
    PartitionMode.MPS_ON_MIG: "nvidia_mps_on_mig",
    PartitionMode.STATIC_COLOCATED: "nvidia_static_colocated",
}
_SLA_PRIORITY: dict[str, int] = {
    "realtime": 10,
    "standard": 20,
    "batch": 30,
}


def _to_mesh_slug(raw: str, *, max_len: int = 63, fallback: str = "node") -> str:
    """Convert raw identifier into a valid magic-box-mesh slug matching ^[a-z0-9][a-z0-9._-]{0,63}$."""
    cleaned = _SLUG_UNSAFE_RE.sub("-", raw.strip().lower()).strip("._-")
    if not cleaned:
        cleaned = fallback
    if not cleaned[0].isalnum():
        cleaned = f"n-{cleaned}"
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("._-")
    return cleaned or fallback


def _infer_role_and_protocols(
    vm_spec: AiVmSpec,
) -> tuple[str, list[str], list[str]]:
    """Infer pool role, model capabilities, and API protocols from workload metadata."""
    haystack = f"{vm_spec.vm_id} {vm_spec.workload.model_id} {vm_spec.workload.hf_repo}".lower()
    if any(tok in haystack for tok in ("embed", "bge-", "e5-")):
        return "embedding", ["embeddings"], ["openai_embeddings"]
    if any(tok in haystack for tok in ("guard", "safety", "policy")):
        return "guardrail", ["guardrail"], ["openai_chat"]
    if "router" in haystack:
        return "router", ["chat", "tools"], ["openai_chat", "anthropic_messages"]
    if "planner" in haystack:
        return "planner", ["chat", "tools"], ["openai_chat", "anthropic_messages"]
    if "coder" in haystack or "code" in haystack:
        return "coder", ["chat", "coding", "tools"], ["openai_chat", "anthropic_messages"]
    if vm_spec.workload.backbone_params_b >= 100.0:
        return (
            "flagship_reasoning",
            ["chat", "reasoning", "coding", "tools"],
            ["openai_chat", "openai_completions", "anthropic_messages"],
        )
    return "general_inference", ["chat", "tools"], ["openai_chat", "anthropic_messages"]


def _partition_summary(plan: PlanResult) -> str:
    classes = sorted({gp.tenancy_class.lower() for gp in plan.gpu_plans if gp.tenancy_class != "IDLE"})
    if not classes:
        return "idle"
    return "_".join(classes)


def _build_network_block(tailscale_ip: str) -> dict[str, Any]:
    """Build valid magic-box-mesh/v1 network block matching the supplied node IP family/range."""
    try:
        ip_obj = ipaddress.ip_address(tailscale_ip)
    except ValueError as exc:
        raise ValueError(f"Invalid --tailscale-ip {tailscale_ip!r}: must be a literal IP address.") from exc

    cgnat_net = ipaddress.ip_network("100.64.0.0/10")
    loopback_net = ipaddress.ip_network("127.0.0.0/8")

    if ip_obj in cgnat_net:
        listen_ip = "100.64.0.10" if str(ip_obj) != "100.64.0.10" else "100.64.0.11"
        return {
            "mode": "tailscale",
            "listen_data_plane": f"{listen_ip}:8080",
            "listen_admin": "127.0.0.1:9090",
            "require_private_bind": True,
            "allow_public_bind": False,
            "allowed_cidrs": ["100.64.0.0/10", "127.0.0.0/8"],
            "tailscale": {
                "tailnet_cidr": "100.64.0.0/10",
                "magic_dns_suffix": "flamo.ts.net",
                "router_acl_tag": "tag:magic-box-mesh",
                "worker_acl_tag": "tag:magic-box-worker",
                "enforce_acl_tags": True,
                "use_tailscale_ssh": True,
            },
            "ssh": {
                "default_user": "ubuntu",
                "port": 22,
                "identity_file_env": "MAGIC_BOX_SSH_KEY",
                "strict_host_key": "accept-new",
            },
            "auth": {
                "data_plane_bearer_env": "MESH_API_KEY",
                "admin_bearer_env": "MESH_ADMIN_TOKEN",
                "admin_api_key_env": "MAGIC_BOX_ADMIN_API_KEY",
            },
        }

    if ip_obj in loopback_net:
        return {
            "mode": "loopback_mock",
            "listen_data_plane": "127.0.0.1:8080",
            "listen_admin": "127.0.0.1:9090",
            "require_private_bind": True,
            "allow_public_bind": False,
            "allowed_cidrs": ["127.0.0.0/8"],
            "auth": {
                "data_plane_bearer_env": "MESH_API_KEY",
                "admin_bearer_env": "MESH_ADMIN_TOKEN",
                "admin_api_key_env": "MAGIC_BOX_ADMIN_API_KEY",
            },
        }

    if ip_obj.is_private and not ip_obj.is_link_local:
        host_cidr = f"{ip_obj}/32" if ip_obj.version == 4 else f"{ip_obj}/128"
        return {
            "mode": "lan_private",
            "listen_data_plane": f"{ip_obj}:8080",
            "listen_admin": "127.0.0.1:9090",
            "require_private_bind": True,
            "allow_public_bind": False,
            "allowed_cidrs": [host_cidr, "127.0.0.0/8"],
            "auth": {
                "data_plane_bearer_env": "MESH_API_KEY",
                "admin_bearer_env": "MESH_ADMIN_TOKEN",
                "admin_api_key_env": "MAGIC_BOX_ADMIN_API_KEY",
            },
        }

    raise ValueError(
        f"--tailscale-ip {tailscale_ip!r} must be a Tailscale CGNAT (100.64.0.0/10), "
        "RFC1918 private, or loopback IP address."
    )


def build_mesh_export_document(
    config: HypervisorStackConfig,
    plan: PlanResult,
    *,
    stack_config_ref: str | None = None,
    node_id: str | None = None,
    tailscale_ip: str = "100.64.10.1",
    cost_tier: str = "flagship",
    fragment: bool = False,
    fail_fast_on_saturated: bool = False,
    provider: str = "nvidia_brev",
    region: str = "brev-us-west",
    environment: Literal["production", "staging", "dev", "gate1_mock"] = "production",
) -> dict[str, Any]:
    """Build a magic-box-mesh/v1 standalone MeshConfig or magic-box-node/v1 fragment dict."""
    norm_cost_tier = cost_tier.strip().lower()
    if norm_cost_tier not in VALID_COST_TIERS:
        allowed = ", ".join(sorted(VALID_COST_TIERS))
        raise ValueError(f"Unsupported --cost-tier {cost_tier!r}; expected one of [{allowed}].")

    if not plan.feasible:
        raise ValueError(
            f"Refusing to export mesh config for infeasible stack {plan.stack_name!r}."
        )

    profile = get_hardware_profile(plan.sku)
    resolved_node_id = _to_mesh_slug(
        node_id or f"cuda-{plan.sku.value.lower().replace('_', '-')}-01",
        max_len=36,
        fallback="cuda-node-01",
    )
    domain_id = _to_mesh_slug(f"fabric-nvidia-{resolved_node_id}", max_len=63)
    interconnect_kind = profile.interconnect_fabric.value

    fabric_domains: list[dict[str, Any]] = [
        {
            "domain_id": domain_id,
            "vendor": "nvidia",
            "interconnect_kind": interconnect_kind,
            "collective_stack": "nccl",
            "scope": "intra_node",
            "node_ids": [resolved_node_id],
        }
    ]

    node_entry: dict[str, Any] = {
        "node_id": resolved_node_id,
        "display_name": f"{profile.display_name} ({plan.node_gpu_count}x, {plan.stack_name})",
        "provider": provider,
        "region": region,
        "vendor": "nvidia",
        "sku": plan.sku.value,
        "arch": plan.sm_arch.value,
        "device_count": plan.node_gpu_count,
        "hbm_gib_per_device": profile.hbm_gib_per_gpu,
        "fabric_domain_id": domain_id,
        "tailscale_ip": tailscale_ip,
        "ssh_host": f"{resolved_node_id}.flamo.ts.net",
        "hypervisor": {
            "kind": "cuda-magic-box",
            "stack_config_ref": stack_config_ref or f"cuda-magic-box/configs/stacks/{plan.stack_name}.yaml",
            "partition_summary": _partition_summary(plan),
        },
        "cost": {
            "cost_tier": norm_cost_tier,
            "hourly_usd": None,
            "pricing_source": "unpriced",
        },
    }

    vm_spec_by_id: dict[str, AiVmSpec] = {vm.vm_id: vm for vm in config.vms}
    pools: list[dict[str, Any]] = []
    models_by_id: dict[str, dict[str, Any]] = {}

    for vm_res in plan.vms:
        vm_spec = vm_spec_by_id[vm_res.vm_id]
        role, capabilities, api_protocols = _infer_role_and_protocols(vm_spec)
        logical_model_id = _to_mesh_slug(vm_spec.workload.model_id, max_len=63, fallback="model")
        pool_id = _to_mesh_slug(f"pool-{resolved_node_id}-{vm_res.vm_id}", max_len=63)
        slice_id = _to_mesh_slug(f"{resolved_node_id}-{vm_res.vm_id}", max_len=63)

        require_native_quant = not (
            vm_spec.workload.weight_dtype == QuantFormat.AWQ_INT4
            or vm_res.backends.is_degraded_compute
        )
        patch_mode = "surgical" if vm_spec.use_patch else "vanilla"

        hw_slice: dict[str, Any] = {
            "kind": _HARDWARE_SLICE_KIND[vm_res.partition_mode],
            "gpu_indices": list(vm_res.gpu_indices),
            "numa_node": vm_res.numa_node,
        }
        if vm_res.partition_mode in (PartitionMode.MIG, PartitionMode.MPS_ON_MIG):
            assert vm_res.mig_profile is not None
            hw_slice["mig_profile"] = vm_res.mig_profile
            hw_slice["mig_slice_id"] = vm_res.mig_slice_id or vm_res.vm_id
        if vm_res.partition_mode in (PartitionMode.MPS, PartitionMode.MPS_ON_MIG):
            assert vm_res.mps_active_thread_pct is not None
            assert vm_res.mps_pinned_mem_limit_gib is not None
            hw_slice["mps_active_thread_pct"] = vm_res.mps_active_thread_pct
            hw_slice["mps_pinned_mem_limit_gib"] = vm_res.mps_pinned_mem_limit_gib
        elif (
            vm_res.partition_mode == PartitionMode.STATIC_COLOCATED
            and vm_res.mps_active_thread_pct is not None
        ):
            hw_slice["mps_active_thread_pct"] = vm_res.mps_active_thread_pct

        if vm_res.partition_mode in (PartitionMode.EXCLUSIVE, PartitionMode.MIG):
            hbm_budget_gib = vm_res.domain_total_hbm_gib
        else:
            hbm_budget_gib = vm_res.effective_hbm_budget_gib

        engine_name = vm_spec.engine
        telemetry_adapter = (
            "vllm_prometheus" if engine_name == "vllm" else "sglang_prometheus"
        )
        dp_size = vm_spec.tp_size if (vm_spec.enable_dp_attention and vm_spec.tp_size > 1) else 1
        slice_entry: dict[str, Any] = {
            "slice_id": slice_id,
            "node_id": resolved_node_id,
            "hypervisor_ref_id": vm_res.vm_id,
            "endpoint": f"http://{tailscale_ip}:{vm_spec.http_port}",
            "health_path": "/health",
            "metrics_path": "/metrics",
            "telemetry_adapter": telemetry_adapter,
            "hbm_budget_gib": hbm_budget_gib,
            "max_context_tokens": vm_spec.workload.target_context_tokens,
            "use_patch": vm_spec.use_patch,
            "parallelism": {
                "tp": vm_spec.tp_size,
                "pp": 1,
                "ep": vm_spec.ep_size,
                "dp": dp_size,
            },
            "hardware_slice": hw_slice,
        }

        pool_entry: dict[str, Any] = {
            "pool_id": pool_id,
            "display_name": vm_res.name,
            "model_id": logical_model_id,
            "upstream_model_id": vm_spec.workload.model_id,
            "hf_repo": vm_spec.workload.hf_repo,
            "role": role,
            "sla_tier": vm_res.sla_tier,
            "vendor": "nvidia",
            "fabric_domain_id": domain_id,
            "weight_dtype": vm_spec.workload.weight_dtype.value,
            "require_native_quant": require_native_quant,
            "engine": engine_name,
            "patch_mode": patch_mode,
            "patch_env_var": "CUDA_BOX_USE_PATCH",
            "cost_tier": norm_cost_tier,
            "priority": _SLA_PRIORITY.get(vm_res.sla_tier, 20),
            "slices": [slice_entry],
        }
        pools.append(pool_entry)

        if logical_model_id not in models_by_id:
            models_by_id[logical_model_id] = {
                "model_id": logical_model_id,
                "display_name": vm_res.name,
                "aliases": (
                    [vm_spec.workload.model_id]
                    if vm_spec.workload.model_id != logical_model_id
                    else []
                ),
                "capabilities": capabilities,
                "default_sla_tier": vm_res.sla_tier,
                "pool_ids": [pool_id],
                "api_protocols": api_protocols,
            }
        else:
            models_by_id[logical_model_id]["pool_ids"].append(pool_id)

    models = list(models_by_id.values())

    if fragment:
        return {
            "schema_version": "magic-box-node/v1",
            "fabric_domains": fabric_domains,
            "nodes": [node_entry],
            "pools": pools,
            "models": models,
        }

    mesh_name = _to_mesh_slug(plan.stack_name, max_len=63, fallback="cuda-magic-box-mesh")
    cluster_id = _to_mesh_slug(f"{mesh_name}-cluster", max_len=63, fallback="cuda-mesh-01")
    network_block = _build_network_block(tailscale_ip)

    return {
        "apiVersion": "magic-box-mesh/v1",
        "kind": "MeshConfig",
        "metadata": {
            "name": mesh_name,
            "cluster_id": cluster_id,
            "environment": environment,
            "owner": "cuda-magic-box",
            "revision": f"v{__version__}-gate2",
            "labels": {
                "hypervisor": "cuda-magic-box",
                "sku": plan.sku.value.lower(),
                "sm_arch": plan.sm_arch.value,
            },
        },
        "network": network_block,
        "routing": {
            "algorithm": "composite_kv_queue_cost",
            "weights": {
                "w_cache": 0.35,
                "w_queue": 0.55,
                "w_cost": 0.10,
            },
            "sla_tier_weight_overrides": {
                "realtime": {"w_cache": 0.40, "w_queue": 0.55, "w_cost": 0.05},
                "standard": {"w_cache": 0.35, "w_queue": 0.50, "w_cost": 0.15},
                "batch": {"w_cache": 0.15, "w_queue": 0.40, "w_cost": 0.45},
            },
            "normalization": {
                "prefix_block_bytes": 128,
                "prefix_max_blocks": 256,
                "prefix_min_blocks": 1,
                "prefix_cache_capacity": 65536,
                "prefix_cache_ttl_sec": 300,
                "max_queue_ref": 16,
                "kv_soft_cap": 0.80,
                "kv_hard_cap": 0.95,
                "fail_fast_on_all_saturated": fail_fast_on_saturated,
                "epsilon_tie_band": 0.02,
                "cost_tier_scores": {
                    "spot_burst": 0.15,
                    "economy": 0.35,
                    "workhorse": 0.65,
                    "flagship": 1.00,
                },
            },
            "sticky_session_header": "X-MagicBox-Session-ID",
            "vendor_pin_header": "X-MagicBox-Vendor",
            "allow_cross_vendor_l7_fallback": True,
            "max_request_body_bytes": 16777216,
            "max_pre_first_byte_retries": 2,
            "upstream_connect_timeout_ms": 2000,
            "upstream_response_header_timeout_ms": 15000,
            "downstream_write_timeout_ms": 15000,
            "shutdown_drain_timeout_ms": 30000,
        },
        "telemetry": {
            "enabled": True,
            "scrape_interval_ms": 500,
            "scrape_timeout_ms": 300,
            "stale_after_ms": 1500,
            "concurrency_limit": 32,
            "max_scrape_body_bytes": 4194304,
        },
        "circuit_breaker": {
            "enabled": True,
            "ttft_timeout_ms": 15000,
            "max_tbt_stall_ms": 5000,
            "consecutive_stalls_to_trip": 2,
            "consecutive_5xx_to_trip": 3,
            "window_sec": 30,
            "min_window_samples": 5,
            "zombie_rate_threshold": 0.50,
            "open_cooldown_ms": 30000,
            "max_cooldown_ms": 120000,
            "half_open_max_probes": 1,
            "half_open_probe": {
                "enabled": True,
                "endpoint_path": "/v1/chat/completions",
                "prompt": "ping",
                "max_tokens": 4,
                "probe_timeout_ms": 5000,
                "success_threshold": 2,
            },
            "eject_scope": "slice",
            "no_healthy_backends_mode": "fail_closed",
        },
        "canary": {
            "enabled": False,
            "header_override": "X-MagicBox-Canary",
            "max_concurrent_shadow": 16,
            "experiments": [],
        },
        "fabric_domains": fabric_domains,
        "nodes": [node_entry],
        "pools": pools,
        "models": models,
    }


def render_mesh_export_yaml(
    config: HypervisorStackConfig,
    plan: PlanResult,
    *,
    stack_config_ref: str | None = None,
    node_id: str | None = None,
    tailscale_ip: str = "100.64.10.1",
    cost_tier: str = "flagship",
    fragment: bool = False,
    fail_fast_on_saturated: bool = False,
    provider: str = "nvidia_brev",
    region: str = "brev-us-west",
    environment: Literal["production", "staging", "dev", "gate1_mock"] = "production",
) -> str:
    """Render magic-box-mesh/v1 or magic-box-node/v1 YAML with Apache-2.0 SPDX header."""
    doc = build_mesh_export_document(
        config,
        plan,
        stack_config_ref=stack_config_ref,
        node_id=node_id,
        tailscale_ip=tailscale_ip,
        cost_tier=cost_tier,
        fragment=fragment,
        fail_fast_on_saturated=fail_fast_on_saturated,
        provider=provider,
        region=region,
        environment=environment,
    )
    kind_label = "magic-box-node/v1 fragment" if fragment else "magic-box-mesh/v1 MeshConfig"
    header = (
        "# SPDX-License-Identifier: Apache-2.0\n"
        f"# Auto-generated by cuda-magic-box v{__version__} ({kind_label}) for stack: {plan.stack_name}\n"
    )
    return header + yaml.safe_dump(doc, sort_keys=False, default_flow_style=False)


def export_mesh_file(
    config: HypervisorStackConfig,
    plan: PlanResult,
    output_path: Path | str,
    *,
    stack_config_ref: str | None = None,
    node_id: str | None = None,
    tailscale_ip: str = "100.64.10.1",
    cost_tier: str = "flagship",
    fragment: bool = False,
    fail_fast_on_saturated: bool = False,
) -> Path:
    """Render and write mesh YAML directly to output_path."""
    rendered = render_mesh_export_yaml(
        config,
        plan,
        stack_config_ref=stack_config_ref,
        node_id=node_id,
        tailscale_ip=tailscale_ip,
        cost_tier=cost_tier,
        fragment=fragment,
        fail_fast_on_saturated=fail_fast_on_saturated,
    )
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(rendered, encoding="utf-8")
    return dest
