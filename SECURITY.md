# Security Policy

## Supported Versions

Security fixes are maintained on the `main` branch and the latest released `0.x` minor line:

| Version | Supported |
| :--- | :---: |
| `main` / latest `0.x` | Yes |
| Older snapshots | No |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues or pull requests.**

Use **GitHub Private Vulnerability Reporting** directly from this repository's **Security** tab (`Security` -> `Advisories` -> `Report a vulnerability`).

When submitting a report, please include:
- Affected component or crate (e.g., `versorc-core`, `versorc-tiering`, `versorc-cli`, `versorc-bridge-ffi`, `versorc-py`).
- Reproduction steps, proof-of-concept input (e.g., malformed `.vrc`/`.gguf` file or HTTP payload), and platform/GPU driver details.
- Potential impact and any suggested mitigation.

You can expect an acknowledgment within **72 hours** and a remediation timeline once the issue is reproduced. Coordinated disclosure is appreciated so fixes and advisories can be published together.

## Scope

### In Scope
- **Memory safety & `unsafe` boundaries:** out-of-bounds reads/writes, use-after-free, alignment faults, or integer overflows in `mmap`, Vulkan buffer management, SIMD intrinsics, C-ABI (`versorc-bridge-ffi`), or PyO3 (`versorc-py`) bindings.
- **Container & parser hardening:** denial-of-service, uncontrolled allocation (OOM), or buffer corruption triggered by crafted `.gguf` or `.vrc` headers/tables.
- **HTTP server & agentic tool boundaries:** path traversal, arbitrary file read/write bypassing workspace root guards in `versorc-moe agent`, request smuggling, or crash-inducing payloads on `versorc-moe serve`.
- **Supply-chain & CI security:** compromised dependencies, unsafe workflow permissions, or credential leaks.

### Out of Scope
- Model output quality, hallucinations, or standard prompt-injection behavior in generated LLM text that does not bypass runtime or tool-execution security boundaries.
- Vulnerabilities exclusively inside third-party GPU drivers (NVIDIA/AMD/Intel Vulkan ICDs) unless triggered by invalid Vulkan usage in VersorC.
- Local physical access or attacks requiring root privileges on the host machine.

## Hardening Notes for Local Deployments
- `versorc-moe serve` binds to `127.0.0.1:11434` by default; do not expose the HTTP server to untrusted networks without an authenticated reverse proxy.
- Store optional Hugging Face tokens (`HF_TOKEN`) outside repository directories (e.g., `~/.env` with `chmod 600`) and never commit credentials.
