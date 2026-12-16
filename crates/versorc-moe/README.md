# versorc-moe

[![Crates.io](https://img.shields.io/crates/v/versorc-moe?color=orange)](https://crates.io/crates/versorc-moe)
[![PyPI](https://img.shields.io/pypi/v/versorc-moe?color=blue)](https://pypi.org/project/versorc-moe/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/versorc/versorc-moe/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25263134.svg)](https://doi.org/10.5281/zenodo.25263134)
[![Hugging Face: VersorC](https://img.shields.io/badge/Hugging%20Face-VersorC%20.vrc%20Models-ffd21e.svg)](https://huggingface.co/VersorC)

**VersorC MoE** is a pure-Rust, portable **Vulkan 1.3** inference engine and library for **Mixture-of-Experts (MoE)** language models. It combines geometric-algebra weight and KV-cache compression ([`versorc-math`](https://crates.io/crates/versorc-math)) with four-tier heterogeneous memory stratification (discrete GPU VRAM, integrated GPU UMA & zero-copy GTT, host DDR5 staging, and Linux `io_uring` NVMe) in a single crate and binary.

---

## Install

```bash
cargo install versorc-moe
```

Or add as a Rust library dependency:

```bash
cargo add versorc-moe
```

---

## Four Canonical Modes

`versorc-moe run` resolves local `.vrc`/`.gguf` models or pulls pre-compiled `.vrc v6` containers directly from [**huggingface.co/VersorC**](https://huggingface.co/VersorC) (`granite-1b`, `granite-3b`, `olmoe-7b`, `qwen3-30b`):

```bash
versorc-moe run granite-3b             # Interactive terminal chat (default)
versorc-moe run qwen3-30b  --tui       # Full-screen DOP-TUI + live Silicon Roofline HUD
versorc-moe run qwen3-30b  --hermes    # 1-command 64K Hermes Agent session (auto VRAM cleanup)
versorc-moe run qwen3-30b  --serve     # Headless OpenAI / Anthropic / Ollama HTTP server
```

Curated aliases also work directly (`versorc-moe granite-3b --tui`) and any public Hugging Face GGUF can be pulled and compiled ahead of time:

```bash
versorc-moe pull hf:<owner>/<repo>/<model.gguf> --prune-gguf
versorc-moe compile path/to/model.gguf
```

---

## Verified Silicon Performance (`v0.1.1`)

Measured on a consumer laptop (AMD Ryzen 7 6800H · NVIDIA GeForce RTX 4050 6 GB · AMD Radeon 680M UMA · 16 GB DDR5 · Ubuntu Linux · Vulkan 1.3):

| Alias | Model (Total / Active) | `.vrc` Size | Chat / TUI Decode | 19-Tool Hermes (`64K TQ64`) |
| :--- | :--- | :---: | :---: | :--- |
| **`granite-1b`** | IBM Granite-3.1-1B-A400M (`1.3B / 400M`) | `777 MB` | **`276.8–280.8 tok/s`** | `7.58 s` cold TTFT · `133.5 tok/s` decode |
| **`granite-3b`** | IBM Granite-3.1-3B-A800M (`3.3B / 800M`) | `1.8 GB` | **`184.5–207.9 tok/s`** | **`10.5–15.1 s`** cold TTFT · `89.4–121.6 tok/s` · `write_file` |
| **`olmoe-7b`** | AllenAI OLMoE-1B-7B (`6.9B / 1.3B`) | `3.6 GB` | **`170.5–175.4 tok/s`** | 4K native RoPE (`theta=10000`) — Chat / TUI only |
| **`qwen3-30b`** | Qwen3-30B-A3B (`30.5B / 3.3B`) | `10.24 GiB` | **`36.6–38.0 tok/s`** | **`44.2–48.5 s`** cold TTFT · `27.9 tok/s` decode · `write_file` |

---

## Rust Library Usage

```rust
fn main() -> Result<(), String> {
    // Resolves a curated alias locally or pulls the pre-compiled .vrc v6 container
    let model_path = versorc_moe::resolve_model("granite-3b")?;
    println!("Ready model container: {}", model_path.display());
    Ok(())
}
```

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](https://github.com/versorc/versorc-moe/blob/main/LICENSE) and [repository documentation](https://github.com/versorc/versorc-moe).
