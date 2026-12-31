# NVIDIA Brev Gate-2 Bare-Metal Validation Runbook (`$0` Pre-Flight -> `1× H100` -> `2×/4×` Fabric -> `8× B300`)

This runbook governs the cost-tiered transition of **cuda-magic-box** (`v0.1.0-gate1`) from **Gate 1 (CPU-only CUDA 12.9 offline CI)** to **Gate 2 (physical NVIDIA Hopper & Blackwell silicon on NVIDIA Brev)** for multi-model agentic inference powering Flamo.

> **Fail-Fast Spend Discipline:** Complete all Gate 1 offline checks, stack planning, and deployment emission locally at `$0` GPU spend before launching any billed NVIDIA Brev instance. Always run `--load-format dummy` and kernel/fabric checks before downloading multi-hundred-GB checkpoints, and terminate instances immediately after archiving raw telemetry artifacts off-instance.

---

## Pre-Flight Checklist (`$0` GPU Spend — Local & CI)

1. Confirm Gate-1 CI is green on `main`:
   - 9 compiled `.cubin`, 9 `.ptxas.log`, and 9 `.sass` artifacts (`engram_hbm_gather`, `glm_loop_fused_pass`, `negative_spill_trap` × `sm_90a` / `sm_100a` / `sm_103a`).
   - Host C++20 reference shared library (`build/libcmb_cpu_parity.so`) verified via `pytest`.
   - 6 positive SASS audits passing (`SASS-01`..`SASS-05`) and 3 negative spill-trap audits rejecting with `SASS-02`.
   - Static hygiene gates passing (`ruff`, `mypy --strict`, `anti_mockup_check.py`, `check_spdx.py`).
2. Pre-validate and emit deployment artifacts locally for each target Brev tier:
   ```bash
   cuda-box plan configs/stacks/vmware_1x_h100_mig_4g3g.yaml --strict
   cuda-box plan configs/stacks/vmware_1x_h100nvl_mig_4vm.yaml --strict
   cuda-box plan configs/stacks/paired_2x_h100nvl_tp2.yaml --strict
   cuda-box plan configs/stacks/dual_750b_8x_b300.yaml --strict
   cuda-box emit configs/stacks/dual_750b_8x_b300.yaml --out-dir ./deploy_8x_b300 --format all
   ```
3. Verify target NVIDIA driver floors before booking Brev images:
   - **Hopper (`H100_SXM`, `H100_NVL`, `H200_SXM`) & `B200_SXM`:** NVIDIA driver `>= 575.51.03` for CUDA 12.9 compatibility.
   - **Blackwell Ultra (`B300_SXM`, `sm_103a`):** NVIDIA R580 driver `>= 580.82.07`.
4. Prepare a clean output directory (`reports/gate2/`) so every command writes raw JSON/CSV logs directly (zero hand-transcribed metrics).

---

## Phase 2A — Single-GPU Hopper Silicon Parity, Nsight Compute & Live MIG/MPS (`1× H100 SXM` / `1× H100 NVL`)

**Objective:** Validate Gate-1 compiled `sm_90a` `.cubin` kernels on physical Hopper silicon at the lowest Brev hourly tier, prove zero local-memory spill traffic under Nsight Compute (`ncu`), verify CUDA Graph replay safety, and validate live MIG & MPS multi-tenant co-tenancy.

1. **Host Preflight (`cuda-box doctor`):**
   ```bash
   cuda-box doctor --stack configs/stacks/vmware_1x_h100_mig_4g3g.yaml --json \
     > reports/gate2/phase2a_doctor_h100.json
   nvidia-smi --query-gpu=name,driver_version,memory.total,mig.mode.current --format=csv
   ```
2. **Physical `sm_90a` `.cubin` Numerical Parity vs `libcmb_cpu_parity.so`:**
   - Load `build/engram_hbm_gather_sm_90a.cubin` and `build/glm_loop_fused_pass_sm_90a.cubin` via CUDA Driver API (`cuModuleLoad` / `cuLaunchKernel`).
   - Run deterministic test vectors covering BF16, OCP E4M3 FP8, NVFP4/MXFP4 software unpack edge cases (`E8M0=0x00` subnormal scale and `E8M0=0xFF` qNaN propagation), and cancellation-safe convex blending (`g=1.0`, `x1=1e4`, `x2=1e-6`).
   - Verify exact / strict ULP parity against `build/libcmb_cpu_parity.so`.
3. **Nsight Compute (`ncu`) Hardware Zero-Spill & Occupancy Verification:**
   ```bash
   ncu --metrics \
     l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum,sm__warps_active.avg.pct_of_peak_sustained_active \
     --csv --log-file reports/gate2/phase2a_ncu_sm90a.csv \
     python3 scripts/run_silicon_parity_harness.py --arch sm_90a
   ```
   - Confirm `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum == 0` and `l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum == 0` (matching Gate-1 `SASS-02` zero-spill guarantee).
4. **CUDA Graph Capture & Replay Safety:**
   - Capture both kernels under `cudaStreamBeginCapture(..., cudaStreamCaptureModeGlobal)` and replay `1,000` launches, confirming zero implicit host synchronizations (`cudaStreamSynchronize` errors) and stable GPU memory footprint.
5. **Live MIG & MPS 3-VM / 4-VM Co-Tenancy Validation:**
   - **MIG (`1× H100 SXM` `vmware_1x_h100_mig_4g3g.yaml` or `1× H100 NVL` `vmware_1x_h100nvl_mig_4vm.yaml`):**
     Emit host scripts via `cuda-box emit`, execute `00_setup_hypervisor.sh` (`nvidia-smi -i 0 -mig 1` and ordered `nvidia-smi mig -cgi ... -C`), verify `nvidia-smi -L` reports exact GPU Instance UUIDs matching the 8-slot placement plan, and boot all AI VMs concurrently with `--load-format dummy`.
   - **MPS (`vmware_1x_h200_mps_3vm.yaml` or adapted single-GPU MPS test):**
     Start `nvidia-cuda-mps-control -d`, enforce per-VM `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` and `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`, and confirm simultaneous serving with zero OOM or silent Triton fallback via:
     ```bash
     cuda-box check-fallback --stack configs/stacks/vmware_1x_h100nvl_mig_4vm.yaml \
       --log-file reports/gate2/phase2a_sglang.log --min-backend-hits 1 --strict --json \
       > reports/gate2/phase2a_fallback.json
     ```

**Exit Criteria (Phase 2A):** Physical `sm_90a` parity passes, `ncu` confirms zero local-memory spill sectors, CUDA Graph replay passes, live MIG/MPS co-tenancy boots cleanly with zero silent fallbacks. Archive `reports/gate2/phase2a/` off-instance and terminate the `1×` instance immediately.

---

## Phase 2B — Multi-GPU Bridge & NVSwitch Fabric Validation (`2× H100 NVL` & `4× H200 SXM`)

**Objective:** Verify NVLink-4 bridge-pair topology on PCIe `H100 NVL` and NVSwitch-4 fabric scaling on `H200 SXM` before scaling up to `8×` Blackwell nodes.

1. **`2× H100 NVL` Bridged Pair (`paired_2x_h100nvl_tp2.yaml`, `93.58 GiB`/GPU, `600 GB/s` NVLink-4 Bridge):**
   - Run `nvidia-smi topo -m` and `cuda-box doctor --stack configs/stacks/paired_2x_h100nvl_tp2.yaml --json` to confirm GPUs `(0,1)` form a healthy NVLink bridge pair without `nvidia-fabricmanager` requirement.
   - Run `nccl-tests` (`all_reduce_perf`) across `(0,1)` with `NCCL_P2P_DISABLE=0` and archive raw JSON/CSV bus bandwidth output under `reports/gate2/phase2b/h100nvl_pair/`.
   - When validating a `4× H100 NVL` host (`hybrid_4x_h100nvl_pair_mig_mps.yaml`), verify Pair 0 (`GPUs 0,1` EXCLUSIVE TP=2) runs isolated from MIG/MPS tenants on GPUs `2` and `3` without cross-pair PCIe traffic.
2. **`4× H200 SXM` NVSwitch-4 (`140.40 GiB`/GPU, `561.60 GiB` 4-GPU island, `900 GB/s` NVSwitch-4):**
   - Verify `systemctl is-active nvidia-fabricmanager` and `kernel.numa_balancing == 0`.
   - Validate single-GPU 3-VM MPS (`vmware_1x_h200_mps_3vm.yaml`) on GPU 0 and single-island 4-GPU TP=4 dry launch (`--load-format dummy`) to verify FlashAttention-3 (`fa3`) + DeepGEMM/FlashInfer backend dispatch with zero fallback:
     ```bash
     cuda-box check-fallback --stack configs/stacks/vmware_1x_h200_mps_3vm.yaml \
       --log-file reports/gate2/phase2b_h200_sglang.log --min-backend-hits 1 --strict
     ```

**Exit Criteria (Phase 2B):** Bridge-pair vs NVSwitch topology verified, `nccl-tests` clean, zero silent fallback under `--load-format dummy`. Archive `reports/gate2/phase2b/` and terminate instances immediately.

---

## Phase 2C — `8× B300 SXM` (`sm_103a`) 2-Step Fail-Fast Dual-750B 4+4 Validation (`DeepSeek-V4.1-Flash-1214` + `GLM-5.4`)

**Objective:** Validate Blackwell Ultra `sm_103a` (`268.59 GiB` usable HBM/GPU, `1,074.36 GiB` per 4-GPU island, `1,800 GB/s` NVSwitch-5) using a strict **2-step fail-fast gate** so expensive 8-GPU node time is never wasted on broken environment configs. *(The same 2-step flow applies to `8× B200 SXM` `sm_100a` using `configs/stacks/dual_750b_8x_b200.yaml`.)*

### Step 1 — Fail-Fast Environment, Kernel, Fabric & Dummy-Weight Gate (Abort Immediately on Any Failure)

1. **Driver, Fabric Manager & Topology Doctor:**
   ```bash
   nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
   systemctl is-active nvidia-fabricmanager
   sysctl -n kernel.numa_balancing
   cuda-box doctor --stack configs/stacks/dual_750b_8x_b300.yaml --json \
     > reports/gate2/phase2c_step1_doctor.json
   ```
   - Confirm NVIDIA driver `>= 580.82.07`, `nvidia-fabricmanager` active, and `kernel.numa_balancing == 0`.
2. **`sm_103a` `.cubin` Parity & `ncu` Zero-Spill Check:**
   - Load `build/engram_hbm_gather_sm_103a.cubin` and `build/glm_loop_fused_pass_sm_103a.cubin`, verify numerical parity against `build/libcmb_cpu_parity.so`, and confirm zero local-memory spill sectors via `ncu`.
3. **Simultaneous 4+4 Isolated `nccl-tests`:**
   - Run `all_reduce_perf` concurrently on **Island A** (`CUDA_VISIBLE_DEVICES=0,1,2,3`, `numactl --cpunodebind=0 --membind=0`) and **Island B** (`CUDA_VISIBLE_DEVICES=4,5,6,7`, `numactl --cpunodebind=1 --membind=1`) to confirm clean NVSwitch-5 isolation and NUMA locality.
4. **Blackwell MPS-on-MIG Check (Optional Single-GPU Slice Check):**
   - If testing `vmware_1x_b300_mps_on_mig.yaml` prior to Dual-750B, confirm MIG instance creation (`nvidia-smi mig -cgi ... -C`) + scoped MPS daemon per MIG UUID, then reset MIG to disabled (`nvidia-smi -mig 0`) before Step 1.5.
5. **Dual-750B `--load-format dummy` Dry Launch & Fallback Audit:**
   - Emit and launch `configs/stacks/dual_750b_8x_b300.yaml` with `--load-format dummy`.
   - Confirm HBM allocation matches `cuda-box plan` predictions and run:
     ```bash
     cuda-box check-fallback \
       --stack configs/stacks/dual_750b_8x_b300.yaml \
       --log-file reports/gate2/phase2c_step1_sglang.log \
       --min-backend-hits 1 \
       --strict --json > reports/gate2/phase2c_step1_fallback.json
     ```
   - **Hard Fail-Fast Stop:** If any check in Step 1 fails, archive diagnostic logs and terminate the `8× B300` instance immediately before proceeding to Step 2.

### Step 2 — Real Dual-750B Checkpoint Telemetry (Only After Step 1 Passes)

1. **Dual-750B 4+4 Placement on `8× B300 SXM` (`1,074.36 GiB` usable HBM per 4-GPU island):**
   - **Island A (`GPUs 0–3`, NUMA 0):** `DeepSeek-V4.1-Flash-1214` (native Blackwell FP4/FP8 weights + HBM-resident Engram conditional memory table, native `trtllm_mla` / `flashinfer_trtllm` / `flashinfer_cutlass` backends).
   - **Island B (`GPUs 4–7`, NUMA 1):** `GLM-5.4` (Looped Recursive Transformer `26 + 28×2 + 24`, native Blackwell FP4/FP8 backends with sparse KV index reuse).
2. **Reproducible Telemetry Capture (Zero Unmeasured Claims):**
   - Execute Flamo agentic multi-model benchmark suites (tool-routing short turns + long-context coding/reasoning concurrency sweeps).
   - Record raw machine-readable JSON evidence under `reports/gate2/phase2c/`:
     - Latency distributions: TTFT (p50/p95/p99), TPOT (p50/p95/p99)
     - Throughput: aggregate tokens/sec across concurrent requests
     - Memory & power: peak HBM per GPU (`nvidia-smi`), power/thermal traces
     - Kernel provenance: `cuda-box check-fallback --strict` JSON confirming active Blackwell backends and zero silent fallbacks
3. **Teardown & Checksum Archival:**
   - Copy `reports/gate2/` off-instance, record `sha256sum` manifest, and terminate the `8× B300` Brev instance immediately.
