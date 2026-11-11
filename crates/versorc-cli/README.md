# versorc-cli

Unified command-line interface, DOP terminal UI, and universal HTTP OpenAI/Ollama server for VersorC MoE.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](../../LICENSE)
[![Crate](https://img.shields.io/badge/crates.io-v0.0.1-orange.svg)](https://crates.io/crates/versorc-cli)
[![Documentation](https://img.shields.io/badge/docs.rs-versorc--cli-blue.svg)](https://docs.rs/versorc-cli)

`versorc-cli` provides the end-user binary `versorc-moe`:
- **Interactive REPL (`chat`):** Streamed token generation directly in terminal with colorized prompt formatting.
- **Universal HTTP Server (`serve`):** Pure Rust HTTP/1.1 engine serving `/v1/chat/completions` (OpenAI format with SSE streaming and tool calling) and `/api/chat` (Ollama format).
- **Data-Oriented Terminal UI (`tui`):** 64-byte CPU cache-line aligned differential terminal dashboard tracking live thread pool utilization, thermal state, and token throughput.
- **Model Auto-Discovery (`models`):** Scans local folders, XDG stores, and Ollama caches.
- **Distributed Worker (`worker`):** Runs standalone P2P compute daemons via `versorc-libdis`.

---

## Installation

```bash
cargo install versorc-cli
```

---

## Usage

```bash
# Auto-discover models
versorc-moe models

# Start OpenAI-compatible HTTP server
versorc-moe serve -m deepseek-moe-16b-base-q4_k_m.gguf --port 11434

# Start interactive chat REPL
versorc-moe chat -m deepseek-moe-16b-base-q4_k_m.gguf
```

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../../LICENSE) for details.
