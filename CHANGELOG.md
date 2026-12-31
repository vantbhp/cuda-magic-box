# Changelog

All notable changes to **cuda-magic-box** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) with verification gate suffixes (`-gate1`, `-gate2`).

## [0.1.1-gate1] - 2026-12-31

### Added
- **`cuda-box export-mesh` CLI (`src/cuda_box/planner/mesh_export.py`):** Export any validated stack YAML into a standalone `apiVersion: magic-box-mesh/v1` `MeshConfig` or a reusable `schema_version: magic-box-node/v1` fragment (`--fragment`) conforming to `magic-box-mesh` contracts.
- **Gate-2 Physical Silicon Parity Harness (`scripts/run_silicon_parity_harness.py`):** Direct `ctypes` CUDA Driver API (`libcuda.so`) harness verifying `.cubin` outputs against `libcmb_cpu_parity.{so,dylib}` and CUDA Graph capture/replay, plus `--dry-run` CPU diagnostic mode.
- **Idempotent Hypervisor Teardown (`01_teardown_hypervisor.sh`):** Emitted alongside `00_setup_hypervisor.sh` to shut down MPS control daemons and safely restore MIG mode.
- **Fail-Closed Patch Contract Verification (`src/cuda_box/patch/registry.py`):** Optional `expected_package`, `min_version`/`max_version`, `expected_params` (`inspect.signature`), and `target_sha256` verification on `PatchSpec`.
- **Supply-Chain & CI Security Parity:** Generated `uv.lock`, added `.gitleaks.toml`, pinned Ubuntu 24.04 digest and NVIDIA `cuda-keyring_1.1-1_all.deb` SHA-256 verification in `docker/Dockerfile.cuda-offline`, non-root `cudabox` container user, GitHub Actions `concurrency`, `lint-security` job (`gitleaks`, `uv lock --check`), and 90-day SHA-256 Gate-1 attestation artifact.

### Changed
- **MIG/MPS Host Safety (`src/cuda_box/planner/emitter.py`):** Added `CUDA_BOX_SKIP_MIG_APPLY=1` and `CUDA_BOX_FORCE_MIG_RESET=1`, compute-app quiesce checks before MIG transitions, `mig.mode.current` vs `mig.mode.pending` reset guard, exact `(mig_profile, gi_placement_start)` UUID pairing across `nvidia-smi -L` + `nvidia-smi mig -lgi`, explicit `<profile>:<start>` `-cgi` syntax, MPS daemon readiness verification, and `CUDA_VISIBLE_DEVICES='0'` remapping for host MPS launchers on GPU index `> 0`.
- **Hardened `docker-compose.yml` (`src/cuda_box/planner/emitter.py`):** Switched to loopback-default port binding (`${CUDA_BOX_BIND_HOST:-127.0.0.1}`), Compose v2 `deploy.resources.reservations.devices`, `NVIDIA_DRIVER_CAPABILITIES=compute,utility`, optional `--api-key "${SGLANG_API_KEY}"`, `/health` container healthcheck, and NUMA `cpuset`.
- **SGLang Telemetry & CLI Flags (`src/cuda_box/planner/calculator.py`):** Always emit `--enable-metrics` and `--served-model-name`, emit `--moe-runner-backend deep_gemm`, wire `--fp8-gemm-backend` / `--fp4-gemm-backend`, and replace invalid Hopper FP4 `--quantization w4a16 --moe-runner-backend marlin` with valid upstream SGLang flags (`moe_wna16` / `awq_marlin` + `triton`).
- **KV & MPS Math + Dual-750B MLA Configs:** Compute explicit `mem_fraction_static` KV headroom against `mem_fraction_static * domain_hbm`, subtract `private_overhead_gib` from MPS `mem_fraction_static` ceiling in both `calculator.py` and `doctor.py`, and set `kv_is_mla_replicated_under_tp: true` on `glm54_loop_744b` across `dual_750b_8x_{b300,b200,h200_hybrid}.yaml`.
- **Schema Validation (`src/cuda_box/planner/schema.py`):** Blocked Docker bind-mount injection on `jit_cache_root` and `mps_pipe_root`, relaxed `numa_node` to `0..7`, and rejected `ep_size > len(gpu_indices)` and idle-GPU `tp_size < len(gpu_indices)` when `enable_dp_attention=false`.
- **CUDA Kernels & Parity Bridge:** Added `uint64_t` overflow and `total_rows == 0` guards in `engram_hbm_gather.cu` and `cpu_parity_bridge.cpp`, 16-byte pointer alignment checks preserving `SASS-05`, `blockDim.x == 256` guard in `glm_loop_fused_pass.cu`, `timeout=120` compilation bound and strict NumPy dtype/shape validation in `parity_bridge.py`.
- **Doctor, SASS Auditor & Log Scanner:** Distinguished `NVIDIA H100 PCIe` from `H100_SXM`, wired live `nvidia-smi nvlink --status`, `nvidia-smi mig -lgi`, and MPS probes into `doctor.py`, added `timeout=60` to `cuobjdump` and removed wrong-arch `ptxas.log` fallback in `sass_auditor.py`, and ignored CLI argv echo lines in `log_scanner.py`.
- **Hygiene Coverage:** Expanded `anti_mockup_check.py` and `check_spdx.py` to cover `docker/`, `.github/`, `pyproject.toml`, and `.gitleaks.toml`.

## [0.1.0-gate1] - 2026-12-31

### Added
- Initial release of `cuda-magic-box`: exact 8-slot Hopper/Blackwell MIG solver, MPS and Blackwell MPS-on-MIG accounting, 9 stack presets (`1x`/`2x`/`4x`/`8x`), SGLang fallback guard, 10-check Hardware Doctor, surgical patch kill-switch with 5 CUDA Graph guards (`CG-01..CG-05`), offline CUDA 12.9 cross-compilation (`sm_90a`/`sm_100a`/`sm_103a`) and static SASS auditor (`SASS-01..SASS-05`), and host ISO C++20 numerical parity bridge.
