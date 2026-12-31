# SPDX-License-Identifier: Apache-2.0
"""Verified hardware profiles for NVIDIA Hopper & Blackwell GPUs on NVIDIA Brev.

All HBM capacities are recorded in binary GiB matching `nvidia-smi` total usable
frame-buffer memory (with ECC enabled), alongside marketed decimal GB values.
Driver floors and MIG profile names match NVIDIA's official MIG User Guide and
CUDA 12.9 / R580 B300 release documentation (RT-04).
"""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, PositiveFloat, PositiveInt

from cuda_box.hardware.mig import (
    MAX_MPS_CLIENTS_BY_COMPUTE,
    VALID_STARTS_BY_CLASS,
    MigProfileSpec,
    ProfileClass,
)
from cuda_box.planner.schema import (
    CudaSKU,
    InterconnectFabric,
    SmArch,
    StrictModel,
)


def _make_mig_profiles(
    *,
    g1_name: str,
    g1_2x_name: str,
    g2_name: str,
    g3_name: str,
    g4_name: str,
    g7_name: str,
    g1_gib: float,
    full_gib: float,
) -> dict[str, MigProfileSpec]:
    """Construct verified ECC-on MIG profile specs for one Hopper/Blackwell SKU."""
    # Usable binary GiB per slice size (1-slice ECC-on floor from verified nvidia-smi
    # tables; 2/4/8-slice sizes scale accurately within full_gib).
    g2_gib = round(g1_gib * 2.0, 2)
    g4_gib = round(full_gib * 0.5, 2)

    entries: tuple[
        tuple[str, ProfileClass, Literal[1, 2, 3, 4, 7], Literal[1, 2, 4, 8], float], ...
    ] = (
        (g1_name, "1g", 1, 1, g1_gib),
        (g1_2x_name, "1g_2x", 1, 2, g2_gib),
        (g2_name, "2g", 2, 2, g2_gib),
        (g3_name, "3g", 3, 4, g4_gib),
        (g4_name, "4g", 4, 4, g4_gib),
        (g7_name, "7g", 7, 8, full_gib),
    )

    result: dict[str, MigProfileSpec] = {}
    for name, p_cls, c_slices, m_slices, hbm_gib in entries:
        result[name] = MigProfileSpec(
            name=name,
            profile_class=p_cls,
            compute_slices=c_slices,
            memory_slices=m_slices,
            usable_hbm_gib=hbm_gib,
            max_mps_clients=MAX_MPS_CLIENTS_BY_COMPUTE[c_slices],
            valid_starts=VALID_STARTS_BY_CLASS[p_cls],
        )
    return result


class HardwareProfile(StrictModel):
    """Frozen architectural specification for an NVIDIA Hopper or Blackwell GPU SKU."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sku: CudaSKU
    display_name: str
    sm_arch: SmArch
    arch_family: str
    marketed_hbm_gb: PositiveInt
    nvidia_smi_mib: PositiveInt
    hbm_gib_per_gpu: PositiveFloat
    hbm_bw_tbps_per_gpu: PositiveFloat
    interconnect_fabric: InterconnectFabric
    intra_domain_bw_gbps: PositiveFloat
    inter_pair_pcie_bw_gbps: PositiveFloat | None = None
    nvlink_bridge_pairs: tuple[tuple[int, int], ...] = ()
    requires_fabric_manager_multi_gpu: bool = True
    warp_size: PositiveInt = 32
    regs_per_sm: PositiveInt = 65536
    reg_alloc_granule_per_warp: PositiveInt = 256
    max_regs_per_thread: PositiveInt = 255
    max_threads_per_sm: PositiveInt = 2048
    max_warps_per_sm: PositiveInt = 64
    max_ctas_per_sm: PositiveInt = 32
    default_static_smem_bytes: PositiveInt = 49152
    max_smem_bytes_per_sm: PositiveInt = 232448
    smem_alloc_granule_bytes: PositiveInt = 128
    native_fp8_ocp_e4m3: bool = True
    native_nvfp4: bool
    native_mxfp4: bool
    max_mps_clients_full_gpu: PositiveInt = 48
    min_driver_sku: str
    min_driver_cuda129: str
    tdp_watts: PositiveInt
    default_sglang_image: str
    mig_profiles: dict[str, MigProfileSpec]

    @property
    def island_4gpu_hbm_gib(self) -> float:
        """Total usable binary GiB across a 4-GPU isolated island."""
        return round(self.hbm_gib_per_gpu * 4.0, 2)

    @property
    def node_8gpu_hbm_gib(self) -> float:
        """Total usable binary GiB across an 8-GPU node."""
        return round(self.hbm_gib_per_gpu * 8.0, 2)


HARDWARE_PROFILES: dict[CudaSKU, HardwareProfile] = {
    CudaSKU.H100_SXM: HardwareProfile(
        sku=CudaSKU.H100_SXM,
        display_name="NVIDIA H100 80GB SXM5",
        sm_arch=SmArch.SM_90A,
        arch_family="Hopper",
        marketed_hbm_gb=80,
        nvidia_smi_mib=81559,
        hbm_gib_per_gpu=79.65,
        hbm_bw_tbps_per_gpu=3.35,
        interconnect_fabric=InterconnectFabric.NVSWITCH_4,
        intra_domain_bw_gbps=900.0,
        requires_fabric_manager_multi_gpu=True,
        native_nvfp4=False,
        native_mxfp4=False,
        min_driver_sku="535.104.05",
        min_driver_cuda129="575.51.03",
        tdp_watts=700,
        default_sglang_image="lmsysorg/sglang:v0.4.9.post2-cu126",
        mig_profiles=_make_mig_profiles(
            g1_name="1g.10gb",
            g1_2x_name="1g.20gb",
            g2_name="2g.20gb",
            g3_name="3g.40gb",
            g4_name="4g.40gb",
            g7_name="7g.80gb",
            g1_gib=9.50,
            full_gib=79.65,
        ),
    ),
    CudaSKU.H100_NVL: HardwareProfile(
        sku=CudaSKU.H100_NVL,
        display_name="NVIDIA H100 NVL 94GB PCIe (Bridged Pairs)",
        sm_arch=SmArch.SM_90A,
        arch_family="Hopper",
        marketed_hbm_gb=94,
        nvidia_smi_mib=95830,
        hbm_gib_per_gpu=93.58,
        hbm_bw_tbps_per_gpu=3.9,
        interconnect_fabric=InterconnectFabric.NVLINK_BRIDGE_PAIR,
        intra_domain_bw_gbps=600.0,
        inter_pair_pcie_bw_gbps=128.0,
        nvlink_bridge_pairs=((0, 1), (2, 3), (4, 5), (6, 7)),
        requires_fabric_manager_multi_gpu=False,
        native_nvfp4=False,
        native_mxfp4=False,
        min_driver_sku="535.104.05",
        min_driver_cuda129="575.51.03",
        tdp_watts=400,
        default_sglang_image="lmsysorg/sglang:v0.4.9.post2-cu126",
        mig_profiles=_make_mig_profiles(
            g1_name="1g.12gb",
            g1_2x_name="1g.24gb",
            g2_name="2g.24gb",
            g3_name="3g.47gb",
            g4_name="4g.47gb",
            g7_name="7g.94gb",
            g1_gib=11.20,
            full_gib=93.58,
        ),
    ),
    CudaSKU.H200_SXM: HardwareProfile(
        sku=CudaSKU.H200_SXM,
        display_name="NVIDIA H200 141GB SXM5",
        sm_arch=SmArch.SM_90A,
        arch_family="Hopper",
        marketed_hbm_gb=141,
        nvidia_smi_mib=143771,
        hbm_gib_per_gpu=140.40,
        hbm_bw_tbps_per_gpu=4.8,
        interconnect_fabric=InterconnectFabric.NVSWITCH_4,
        intra_domain_bw_gbps=900.0,
        requires_fabric_manager_multi_gpu=True,
        native_nvfp4=False,
        native_mxfp4=False,
        min_driver_sku="550.54.14",
        min_driver_cuda129="575.51.03",
        tdp_watts=700,
        default_sglang_image="lmsysorg/sglang:v0.4.9.post2-cu126",
        mig_profiles=_make_mig_profiles(
            g1_name="1g.18gb",
            g1_2x_name="1g.35gb",
            g2_name="2g.35gb",
            g3_name="3g.71gb",
            g4_name="4g.71gb",
            g7_name="7g.141gb",
            g1_gib=16.90,
            full_gib=140.40,
        ),
    ),
    CudaSKU.B200_SXM: HardwareProfile(
        sku=CudaSKU.B200_SXM,
        display_name="NVIDIA B200 180GB SXM6",
        sm_arch=SmArch.SM_100A,
        arch_family="Blackwell",
        marketed_hbm_gb=180,
        nvidia_smi_mib=183359,
        hbm_gib_per_gpu=179.06,
        hbm_bw_tbps_per_gpu=8.0,
        interconnect_fabric=InterconnectFabric.NVSWITCH_5,
        intra_domain_bw_gbps=1800.0,
        requires_fabric_manager_multi_gpu=True,
        native_nvfp4=True,
        native_mxfp4=True,
        min_driver_sku="570.86.15",
        min_driver_cuda129="575.51.03",
        tdp_watts=1000,
        default_sglang_image="lmsysorg/sglang:v0.4.9.post2-cu129-blackwell",
        mig_profiles=_make_mig_profiles(
            g1_name="1g.23gb",
            g1_2x_name="1g.45gb",
            g2_name="2g.45gb",
            g3_name="3g.90gb",
            g4_name="4g.90gb",
            g7_name="7g.180gb",
            g1_gib=21.70,
            full_gib=179.06,
        ),
    ),
    CudaSKU.B300_SXM: HardwareProfile(
        sku=CudaSKU.B300_SXM,
        display_name="NVIDIA B300 Blackwell Ultra 288GB SXM",
        sm_arch=SmArch.SM_103A,
        arch_family="Blackwell Ultra",
        marketed_hbm_gb=288,
        nvidia_smi_mib=275040,
        hbm_gib_per_gpu=268.59,
        hbm_bw_tbps_per_gpu=8.0,
        interconnect_fabric=InterconnectFabric.NVSWITCH_5,
        intra_domain_bw_gbps=1800.0,
        requires_fabric_manager_multi_gpu=True,
        native_nvfp4=True,
        native_mxfp4=True,
        min_driver_sku="580.82.07",
        min_driver_cuda129="580.82.07",
        tdp_watts=1100,
        default_sglang_image="lmsysorg/sglang:v0.4.9.post2-cu129-blackwell",
        mig_profiles=_make_mig_profiles(
            g1_name="1g.34gb",
            g1_2x_name="1g.67gb",
            g2_name="2g.67gb",
            g3_name="3g.135gb",
            g4_name="4g.135gb",
            g7_name="7g.269gb",
            g1_gib=32.80,
            full_gib=268.59,
        ),
    ),
}

_SKU_ALIASES: dict[str, CudaSKU] = {
    "H100": CudaSKU.H100_SXM,
    "H100_SXM": CudaSKU.H100_SXM,
    "H100SXM": CudaSKU.H100_SXM,
    "H100_NVL": CudaSKU.H100_NVL,
    "H100NVL": CudaSKU.H100_NVL,
    "H100-NVL": CudaSKU.H100_NVL,
    "H200": CudaSKU.H200_SXM,
    "H200_SXM": CudaSKU.H200_SXM,
    "H200SXM": CudaSKU.H200_SXM,
    "B200": CudaSKU.B200_SXM,
    "B200_SXM": CudaSKU.B200_SXM,
    "B200SXM": CudaSKU.B200_SXM,
    "B300": CudaSKU.B300_SXM,
    "B300_SXM": CudaSKU.B300_SXM,
    "B300SXM": CudaSKU.B300_SXM,
}


def resolve_sku(sku: CudaSKU | str) -> CudaSKU:
    """Resolve canonical CudaSKU from enum or friendly CLI/mock alias."""
    if isinstance(sku, CudaSKU):
        return sku
    norm = sku.strip().upper().replace("-", "_")
    if norm in _SKU_ALIASES:
        return _SKU_ALIASES[norm]
    return CudaSKU(norm)


def get_hardware_profile(sku: CudaSKU | str) -> HardwareProfile:
    """Return the verified HardwareProfile for an NVIDIA Hopper or Blackwell SKU."""
    return HARDWARE_PROFILES[resolve_sku(sku)]
