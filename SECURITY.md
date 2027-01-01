# Security Policy

## Open-Source Trust Boundary

`cuda-magic-box` is a GPU hypervisor planner, artifact emitter, and offline CUDA verifier designed to operate on **trusted internal GPU hosts** under infrastructure operator control.

- **Never expose inference engine ports directly to the public Internet.** Emitted SGLang and vLLM ports (such as `30001+` or `8000+`) bind strictly to loopback (`127.0.0.1`) by default in both host launch scripts (`--host 127.0.0.1`) and Docker Compose (`${CUDA_BOX_BIND_HOST:-127.0.0.1}:<port>:<port>`).
- **Use a trusted authenticated gateway for remote access.** Multi-node routing and client traffic must traverse an authenticated L7 gateway such as [`magic-box-mesh`](https://github.com/vantbhp/magic-box-mesh) inside a private Tailnet/VPC with strict ACL tags (`tag:magic-box-mesh`, `tag:magic-box-worker`), or an enterprise TLS-terminating API gateway / WAF.
- **Avoid overriding `CUDA_BOX_BIND_HOST` to `0.0.0.0`** unless host firewall rules (`nftables`/`iptables`/VPC security groups) enforce strict ingress allowlists and bearer API keys (`SGLANG_API_KEY` / `VLLM_API_KEY`) are enabled.

## Safe-by-Default Protections

1. **Loopback Binding (`127.0.0.1` Default):**
   - `_build_launch_command` always emits `--host 127.0.0.1` for both SGLang and vLLM.
   - `docker-compose.yml` publishes ports via `${CUDA_BOX_BIND_HOST:-127.0.0.1}:<port>:<port>`.
   - `extra_args` explicitly rejects `--host`, `--port`, `--api-key`, `--dist-init-addr`, `--ssl-keyfile`, and `--ssl-certfile` overrides.
2. **Local Filesystem Media Access Disabled (`allow_local_media_files: false`):**
   - By default, `AiVmSpec.allow_local_media_files` is `false` to prevent untrusted multimodal prompts from reading arbitrary host or container files via `file://` URLs.
   - For SGLang, emitted environments set `SGLANG_ALLOW_LOCAL_MEDIA_FILES=0`.
   - For vLLM, `--allowed-local-media-path` is omitted by default. Enabling `allow_local_media_files: true` triggers a `LOCAL_MEDIA_FILES_ENABLED` warning and still omits `--allowed-local-media-path` unless a validated absolute `allowed_local_media_path` directory is explicitly provided.
3. **Strict Input & Path Validation (Pydantic v2):**
   - `extra_args` rejects shell metacharacters (`;`, `|`, `&`, backticks, `$`, `(`, `)`, `<`, `>`, quotes, backslashes, `\n`, `\r`, control characters) and unsafe flag overrides.
   - `reasoning_parser` enforces a strict identifier regex (`^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$`).
   - `jit_cache_root`, `mps_pipe_root`, and `allowed_local_media_path` reject relative paths, `..` traversal segments, quotes, whitespace, and Docker bind-mount `:` separators.
4. **Fail-Closed Patch & Host Safety:**
   - `src/cuda_box/patch/registry.py` supports fail-closed `expected_package`, `min_version`/`max_version`, `expected_params` (`inspect.signature`), and `target_sha256` verification alongside the instant `CUDA_BOX_USE_PATCH=0` kill-switch.
   - `00_setup_hypervisor.sh` enforces compute-app quiesce checks, `mig.mode.current` vs `mig.mode.pending` reset guards, and exact `(mig_profile, placement_start)` UUID pairing before altering host GPU partitions.
5. **Supply-Chain & Secret Hygiene:**
   - CI runs `gitleaks`, `uv lock --check`, `scripts/anti_mockup_check.py`, `scripts/check_spdx.py`, `ruff`, and `mypy --strict`.
   - Base images and NVIDIA keyring packages in `docker/Dockerfile.cuda-offline` are digest/SHA-256 pinned and run as non-root user `cudabox`.

## Supported Versions

| Version | Security Fixes |
| --- | --- |
| `0.1.x` (`v0.1.2-gate2`) | Supported |

## Reporting a Vulnerability

Please **do not** disclose undisclosed security vulnerabilities in public GitHub issues.

Report vulnerabilities privately through either channel:

- **GitHub Security Advisories:** https://github.com/vantbhp/cuda-magic-box/security/advisories/new
- **Email:** `vantbhp@gmail.com`

Please include:
- A clear description of the vulnerability and potential impact.
- Exact reproduction steps, stack YAML / CLI arguments, and affected version or commit SHA.
- Any suggested remediation or patch if available.

Maintainers aim to acknowledge private vulnerability reports within 48 hours and coordinate a fix before public disclosure.
