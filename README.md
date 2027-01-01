# cuda-magic-box

[![Gate-1 Offline CUDA CI](https://github.com/vantbhp/cuda-magic-box/actions/workflows/gate1.yml/badge.svg)](https://github.com/vantbhp/cuda-magic-box/actions/workflows/gate1.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Stage: v0.1.2-gate2](https://img.shields.io/badge/Stage-v0.1.2--gate2-2E7D32.svg)](docs/BREV_GATE2_RUNBOOK.md)
[![Security Policy](https://img.shields.io/badge/Security-SECURITY.md-1565C0.svg)](SECURITY.md)

**VMware for AI Inference: Mixed-Quantization GPU Hypervisor, Surgical SGLang/FlashInfer/DeepGEMM Patch Kit & Offline Gate-1 CUDA Verifier for NVIDIA Hopper & Blackwell (`sm_90a` / `sm_100a` / `sm_103a`).**

`cuda-magic-box` turns `1×`, `2×`, `4×`, and `8×` NVIDIA Hopper and Blackwell nodes (`H100 SXM`, `H100 NVL`, `H200 SXM`, `B200 SXM`, `B300 SXM`) into deterministic, hardware-isolated AI inference hypervisors powering Flamo's multi-model agentic inference over upstream **SGLang + vLLM + FlashInfer + TensorRT-LLM kernels + DeepGEMM + CUDA Graph**. It combines an exact 8-slot MIG hardware placement solver, MPS, Blackwell MPS-on-MIG, and `STATIC_COLOCATED` multi-engine co-tenancy (`TP > 1` staged boot order + free-VRAM-relative `--mem-fraction-static` scaling), mixed-quantization (`NVFP4` / `MXFP4` / `FP8_E4M3` / `AWQ_INT4` / `BF16`) backend resolution, Docker Compose & host hypervisor script emission, silent-fallback detection, and CPU-only CUDA 12.9 Gate-1 offline `.cubin` / SASS verification.

---

## Flagship Hypervisor Deployment Modes

| Mode | Target Topologies | Isolation & Virtualization | Example Workloads & Presets |
| --- | --- | --- | --- |
| **1. Single-GPU Multi-Tenant VMware** | `1× H100 SXM`, `1× H100 NVL`, `1× H200 SXM`, `1× B300 SXM` | Exact 8-slot **MIG** (`nvidia-smi mig -cgi ... -C`), **MPS** (`ACTIVE_THREAD_PERCENTAGE` + `PINNED_DEVICE_MEM_LIMIT`), and Blackwell **MPS-on-MIG** | [`vmware_1x_h100_mig_4g3g.yaml`](configs/stacks/vmware_1x_h100_mig_4g3g.yaml), [`vmware_1x_h100nvl_mig_4vm.yaml`](configs/stacks/vmware_1x_h100nvl_mig_4vm.yaml), [`vmware_1x_h200_mps_3vm.yaml`](configs/stacks/vmware_1x_h200_mps_3vm.yaml), [`vmware_1x_b300_mps_on_mig.yaml`](configs/stacks/vmware_1x_b300_mps_on_mig.yaml) |
| **2. Paired, Static Co-Located & Hybrid PCIe Bridge Serving** | `2× H100 NVL`, `4× H100 NVL` | Exclusive NVLink-4 bridge pair (`600 GB/s`), `STATIC_COLOCATED` multi-engine co-tenancy (`vLLM TP=2` + `SGLang TP=1` with staged `/health` boot order & free-VRAM scaling), and independent MIG/MPS GPUs | [`paired_2x_h100nvl_tp2.yaml`](configs/stacks/paired_2x_h100nvl_tp2.yaml), [`colocated_2x_h100nvl_3model.yaml`](configs/stacks/colocated_2x_h100nvl_3model.yaml), [`hybrid_4x_h100nvl_pair_mig_mps.yaml`](configs/stacks/hybrid_4x_h100nvl_pair_mig_mps.yaml) |
| **3. Scale-Out 8-GPU Dual-750B (4+4)** | `8× B300 SXM`, `8× B200 SXM`, `8× H200 SXM` | Two hard-isolated 4-GPU NUMA islands (`GPUs 0–3` + `GPUs 4–7`) over NVSwitch-4/5 hosting `DeepSeek-V4.1-Flash-1214` + `GLM-5.4` | [`dual_750b_8x_b300.yaml`](configs/stacks/dual_750b_8x_b300.yaml), [`dual_750b_8x_b200.yaml`](configs/stacks/dual_750b_8x_b200.yaml), [`dual_750b_8x_h200_hybrid.yaml`](configs/stacks/dual_750b_8x_h200_hybrid.yaml) |

---

## Verification Boundary

We enforce strict empirical separation between offline CUDA toolchain verification and live physical GPU telemetry. **Zero unmeasured `tok/s`, TTFT, TPOT, or speedup multiples are claimed prior to Gate 2 NVIDIA Brev physical silicon execution.**

| Verification Gate | Environment | Status | What Is Verified |
| --- | --- | --- | --- |
| **Gate 1: Offline CUDA 12.9 CI** | CPU-only Docker (`CUDA 12.9` `nvcc` + `cuobjdump`, zero `/dev/nvidia*`) on GitHub Actions | **Verified (`v0.1.2-gate2`)** | Real `nvcc -cubin` compilation of `engram_hbm_gather`, `glm_loop_fused_pass`, and `negative_spill_trap` to `sm_90a`, `sm_100a`, and `sm_103a` (9 `.cubin` + 9 `.ptxas.log` + 9 `.sass`); static SASS & `ptxas` audit (`SASS-01`..`SASS-05`: register budget, zero local-memory spill, occupancy, SMEM budget, vectorized `LDG.E.128` loads); negative `SASS-02` spill-trap self-test across all 3 architectures; host C++20 shared library math parity (`libcmb_cpu_parity.so`); exact 8-slot MIG solver, MPS/MPS-on-MIG/`STATIC_COLOCATED` accounting, staged boot order, free-VRAM-relative scaling, SGLang `dev-cu13` + vLLM launchers, hardened emitter & `export-mesh` CLI across all 10 presets; backend & SGLang log fallback auditor; hardware doctor; CLI E2E; `ruff`, `mypy --strict`, `gitleaks`, `uv lock --check`, SPDX & anti-mockup gates |
| **Gate 2: NVIDIA Brev Silicon** | Tiered Brev nodes (`1× H100`/`H100 NVL` -> `2×/4×` -> `8× B300 SXM`) | **In Progress (`v0.1.2-gate2`)** ([Runbook](docs/BREV_GATE2_RUNBOOK.md)) | Physical `.cubin` execution vs `libcmb_cpu_parity.so`, Nsight Compute (`ncu`) zero-spill hardware counters, CUDA Graph capture & replay, live `nvidia-smi mig` + MPS daemon + `STATIC_COLOCATED` multi-engine co-tenancy (`vLLM TP=2` + `SGLang TP=1` PLE pinned), `nccl-tests` scaling, and real checkpoint serving |

---

## NVIDIA Brev GPU HBM & MIG Capacity Matrix

All capacities match [`src/cuda_box/hardware/profiles.py`](src/cuda_box/hardware/profiles.py), recording both **binary GiB** (ECC-on usable frame-buffer memory reported by `nvidia-smi`, `1 GiB = 1.073741824 GB`) and **marketed decimal GB**.

| SKU | SM Arch | Marketed HBM (GB) | Usable HBM (`nvidia-smi` GiB) | 4-GPU Island (GiB) | HBM BW | Fabric | MIG Profiles (`1g` / `4g` / `7g`) | Native FP8 / NVFP4 / MXFP4 | Min Driver (CUDA 12.9) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| **`H100_SXM`** | `sm_90a` (Hopper) | 80 GB | 79.65 GiB | 318.60 GiB | 3.35 TB/s | NVSwitch-4 (`900 GB/s`) | `1g.10gb` (`9.50 GiB`) / `4g.40gb` (`39.83 GiB`) / `7g.80gb` (`79.65 GiB`) | FP8 only (FP4 SW dequant) | `>= 575.51.03` |
| **`H100_NVL`** | `sm_90a` (Hopper) | 94 GB | 93.58 GiB | 374.32 GiB | 3.9 TB/s | NVLink Bridge Pair (`600 GB/s`) | `1g.12gb` (`11.20 GiB`) / `4g.47gb` (`46.79 GiB`) / `7g.94gb` (`93.58 GiB`) | FP8 only (FP4 SW dequant) | `>= 575.51.03` |
| **`H200_SXM`** | `sm_90a` (Hopper) | 141 GB | 140.40 GiB | 561.60 GiB | 4.8 TB/s | NVSwitch-4 (`900 GB/s`) | `1g.18gb` (`16.90 GiB`) / `4g.71gb` (`70.20 GiB`) / `7g.141gb` (`140.40 GiB`) | FP8 only (FP4 SW dequant) | `>= 575.51.03` |
| **`B200_SXM`** | `sm_100a` (Blackwell) | 180 GB | 179.06 GiB | 716.24 GiB | 8.0 TB/s | NVSwitch-5 (`1,800 GB/s`) | `1g.23gb` (`21.70 GiB`) / `4g.90gb` (`89.53 GiB`) / `7g.180gb` (`179.06 GiB`) | Native FP8 + NVFP4 + MXFP4 | `>= 575.51.03` |
| **`B300_SXM`** | `sm_103a` (Blackwell Ultra) | 288 GB | 268.59 GiB | 1,074.36 GiB | 8.0 TB/s | NVSwitch-5 (`1,800 GB/s`) | `1g.34gb` (`32.80 GiB`) / `4g.135gb` (`134.30 GiB`) / `7g.269gb` (`268.59 GiB`) | Native FP8 + NVFP4 + MXFP4 | `>= 580.82.07` |

---

## Quick Start

Install locally in a Python 3.11+ environment:

```bash
pip install -e ".[dev]"
```

Run core `cuda-box` hypervisor workflows:

```bash
# 1. Plan single-GPU MIG / MPS / MPS-on-MIG co-tenancy
cuda-box plan configs/stacks/vmware_1x_h100_mig_4g3g.yaml --strict
cuda-box plan configs/stacks/vmware_1x_h100nvl_mig_4vm.yaml --strict
cuda-box plan configs/stacks/vmware_1x_h200_mps_3vm.yaml --strict
cuda-box plan configs/stacks/vmware_1x_b300_mps_on_mig.yaml --strict

# 2. Plan paired, static co-located / hybrid H100 NVL & 8-GPU Dual-750B nodes
cuda-box plan configs/stacks/paired_2x_h100nvl_tp2.yaml --strict
cuda-box plan configs/stacks/colocated_2x_h100nvl_3model.yaml --json
cuda-box plan configs/stacks/hybrid_4x_h100nvl_pair_mig_mps.yaml --strict
cuda-box plan configs/stacks/dual_750b_8x_b300.yaml --strict
cuda-box plan configs/stacks/dual_750b_8x_b200.yaml --strict
cuda-box plan configs/stacks/dual_750b_8x_h200_hybrid.yaml --json

# 3. Emit Docker Compose manifests and host MIG/MPS/launch/teardown scripts
cuda-box emit configs/stacks/dual_750b_8x_b300.yaml --out-dir ./deploy_b300 --format all

# 4. Export a validated magic-box-mesh/v1 config (or magic-box-node/v1 --fragment)
cuda-box export-mesh configs/stacks/colocated_2x_h100nvl_3model.yaml \
  --node-id brev-h100nvl-01 --tailscale-ip 100.64.10.1 --cost-tier workhorse \
  --fail-fast-on-saturated --output ./mesh-h100nvl.yaml

# 5. Run hardware & topology doctor (mock or live host)
cuda-box doctor --mock-topology b300 --stack configs/stacks/dual_750b_8x_b300.yaml
cuda-box doctor --mock-topology h100nvl --stack configs/stacks/paired_2x_h100nvl_tp2.yaml --json

# 6. Audit static backend selection & scan SGLang logs for silent fallbacks
cuda-box check-fallback --stack configs/stacks/dual_750b_8x_b300.yaml --strict
cuda-box check-fallback --log-file ./sglang.log --min-backend-hits 1 --strict --json

# 7. Audit compiled CUDA .cubin + SASS/ptxas artifacts (Gate 1)
cuda-box audit-sass build/engram_hbm_gather_sm_103a.cubin \
  --arch sm_103a \
  --ptxas-log build/engram_hbm_gather_sm_103a.ptxas.log \
  --sass build/engram_hbm_gather_sm_103a.sass
```

---

## Gate-1 Offline Verification (CPU-Only CUDA 12.9 Docker)

Reproduce the exact GitHub Actions Gate-1 pipeline on any `linux/amd64` host (zero NVIDIA GPU or `/dev/nvidia*` required):

```bash
docker build \
  --platform linux/amd64 \
  -f docker/Dockerfile.cuda-offline \
  -t cuda-magic-box:cuda-offline \
  .

docker run --rm --platform linux/amd64 \
  -v "$(pwd):/workspace" \
  -w /workspace \
  cuda-magic-box:cuda-offline \
  bash ./scripts/run_gate1.sh
```

To forward-test against CUDA 13.0 without modifying the Dockerfile, override the build arguments:

```bash
docker build \
  --platform linux/amd64 \
  --build-arg CUDA_VERSION=13.0 \
  --build-arg CUDA_PKG_VER=13-0 \
  -f docker/Dockerfile.cuda-offline \
  -t cuda-magic-box:cuda-13.0-offline \
  .
```

The runner emits deterministic verification artifacts under `reports/` (`gate1_report.json`, `gate1_summary.md`, `pytest_junit.xml`, `sass_audit_*.json`, `negative_spill_checks.json`) and `build/` (`*.cubin`, `*.sass`, `*.ptxas.log`, `libcmb_cpu_parity.so`).

---

## Magic Box GPU Hypervisor Ecosystem

`cuda-magic-box` is part of the cross-accelerator **Magic Box** clean-room inference hypervisor family sharing consistent offline Gate-1 verification discipline across hardware vendors:

| Repository | Target Accelerator / Role | Core Stack |
| --- | --- | --- |
| [**`magic-box-mesh`**](https://github.com/vantbhp/magic-box-mesh) | Fleet L7 Control Plane (NVIDIA + AMD + AWS Trainium + TPU) | Go L7 OpenAI/Anthropic Router + 64-Shard Prefix Affinity + Circuit Breaker + Surgical Canary |
| [**`cuda-magic-box`**](https://github.com/vantbhp/cuda-magic-box) *(this repo)* | NVIDIA Hopper (`H100` / `H100 NVL` / `H200`, `sm_90a`) & Blackwell (`B200` `sm_100a` / `B300` `sm_103a`) | SGLang + FlashInfer + TRT-LLM + DeepGEMM + MIG / MPS / MPS-on-MIG |
| [**`rocm-magic-box`**](https://github.com/vantbhp/rocm-magic-box) | AMD Instinct `MI300X` / `MI325X` (`gfx942`) & `MI350X` / `MI355X` (`gfx950`) | SGLang + AITER + HIP + XCD (`SPX/DPX/QPX/CPX`) |
| [**`nki-magic-box`**](https://github.com/vantbhp/nki-magic-box) | AWS Trainium (`trn1` / `trn2` / `trn3`) | NKI + 2D Torus Planner + `neuronx-cc` `.neff` CI |
| [**`tpu-magic-box`**](https://github.com/vantbhp/tpu-magic-box) | Google Cloud TPU | JAX / Pallas Backend |

---

## Security & Trust Boundary

`cuda-magic-box` binds emitted engine endpoints strictly to `127.0.0.1` by default, disables local filesystem media reads (`allow_local_media_files: false`), validates all CLI/path inputs against injection, and requires a trusted authenticated gateway (`magic-box-mesh` over private Tailnet/VPC or an enterprise WAF) for external access. See [`SECURITY.md`](SECURITY.md) for full details and vulnerability disclosure instructions.

---

## License, Trademark & Independent Project Disclaimer

Licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)).

- **Trademark Notice:** NVIDIA, the NVIDIA logo, CUDA, Hopper, Blackwell, NVLink, NVSwitch, Nsight, TensorRT, and Brev are trademarks and/or registered trademarks of NVIDIA Corporation in the U.S. and other countries. VMware is a registered trademark of Broadcom Inc. / VMware LLC, referenced solely as a descriptive architectural analogy for GPU virtualization and multi-tenant isolation. Other product and model names used in this repository are for identification purposes only and may be trademarks of their respective owners.
- **Independent Project Disclaimer:** `cuda-magic-box` is an independent open-source project maintained by the Flamo / `cuda-magic-box` contributors and is **not affiliated with, endorsed by, sponsored by, or certified by NVIDIA Corporation or Broadcom Inc. / VMware LLC.**
