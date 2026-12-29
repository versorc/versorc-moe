```text
┌───────────────────────────────────────────────────────┐
│                                                       │
│                 ▁▁▁▁             ▁▁▁▁                 │
│                ╲    ╲          ╱    ╱                 │
│                 ╲    ╲        ╱    ╱                  │
│                  ╲    ╲      ╱    ╱                   │
│                   ╲    ╲    ╱    ╱                    │
│                    ╲    ╲  ╱    ╱                     │
│                     ╲▁▁▁▁╲╱    ╱                      │
│                          ╱    ╱                       │
│                         ╱▁▁▁▁╱                        │
│                                                       │
│              ·  V e r s o r C - M o E  ·              │
│                                                       │
└───────────────────────────────────────────────────────┘
```

# versorc-moe (Python)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/versorc/versorc-moe/blob/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/versorc-moe.svg?color=blue&label=pypi)](https://pypi.org/project/versorc-moe/)
[![Python](https://img.shields.io/pypi/pyversions/versorc-moe.svg?color=blue&label=python)](https://pypi.org/project/versorc-moe/)
[![Crates.io](https://img.shields.io/crates/v/versorc-moe.svg?color=orange&label=crates.io)](https://crates.io/crates/versorc-moe)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25263134.svg)](https://doi.org/10.5281/zenodo.25263134)
[![CI](https://github.com/versorc/versorc-moe/actions/workflows/ci.yml/badge.svg)](https://github.com/versorc/versorc-moe/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/versorc/versorc-moe?color=brightgreen&label=release)](https://github.com/versorc/versorc-moe/releases)
[![Compute](https://img.shields.io/badge/Compute-Vulkan%201.3%20%7C%20AVX2-red.svg)](https://github.com/versorc/versorc-moe)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-VersorC%20.vrc%20Models-ffd21e.svg)](https://huggingface.co/VersorC)

Native **PyO3** (`abi3-py39`) Python bindings (`import versorc_moe`) for the **VersorC MoE** multi-tier **Vulkan 1.3** Mixture-of-Experts inference engine. It embeds the exact same Rust/Vulkan runtime used by the `versorc-moe` CLI directly inside Python processes—with zero HTTP serialization overhead for in-process inference, one-line Hugging Face `.vrc v6` alias resolution, hardware discovery, and one-command interactive launchers (`chat`, `tui`, `hermes`, `serve`).

- **Full repository, architecture & benchmarks:** [GitHub (`versorc/versorc-moe`)](https://github.com/versorc/versorc-moe)
- **Rust crate & CLI reference:** [crates.io (`versorc-moe`)](https://crates.io/crates/versorc-moe) · [docs.rs](https://docs.rs/versorc-moe) · [`crates/versorc-moe/README.md`](https://github.com/versorc/versorc-moe/blob/main/crates/versorc-moe/README.md)
- **Pre-compiled `.vrc v6` models:** [huggingface.co/VersorC](https://huggingface.co/VersorC)

---

## Installation & Platform Support

```bash
pip install versorc-moe
```

Build from source with [`maturin`](https://www.maturin.rs/):

```bash
cd crates/versorc-py
pip install maturin
maturin develop --release
```

**Supported today (`v0.1.1`):** Linux `x86_64` with a Vulkan 1.3 driver (NVIDIA, AMD RADV, or Intel ANV) and Python `>= 3.9`. Windows and macOS (MoltenVK) are planned.

---

## Curated `.vrc v6` Models & Verified Performance (`v0.1.1`)

Any alias below auto-downloads its pre-compiled `.vrc v6` container from [huggingface.co/VersorC](https://huggingface.co/VersorC) into `~/.local/share/versorc/models`:

| Alias | Model (Total / Active) | `.vrc` Size | Chat / TUI Decode | `hermes_compatible` / `hermes_profile_tier` |
| :--- | :--- | :---: | :---: | :--- |
| **`granite-1b`** | [IBM Granite-3.1-1B-A400M](https://huggingface.co/VersorC/granite-3.1-1b-a400m-instruct-VRC) (`1.3B / 400M`) | `777 MB` | **`276.8–280.8 tok/s`** | `False` / `lean-only` (`128K` RoPE; full 19-tool Hermes saturates 400M) |
| **`granite-3b`** | [IBM Granite-3.1-3B-A800M](https://huggingface.co/VersorC/granite-3.1-3b-a800m-instruct-VRC) (`3.3B / 800M`) | `1.8 GB` | **`184.5–207.9 tok/s`** | `True` / `full-19tools` (`128K` RoPE) |
| **`olmoe-7b`** | [AllenAI OLMoE-1B-7B](https://huggingface.co/VersorC/OLMoE-1B-7B-0924-Instruct-VRC) (`6.9B / 1.3B`) | `3.6 GB` | **`170.5–175.4 tok/s`** | `False` / `unsupported-4k` (4K native RoPE `theta=10000`) |
| **`qwen3-30b`** | [Qwen3-30B-A3B](https://huggingface.co/VersorC/Qwen3-30B-A3B-VRC) (`30.5B / 3.3B`) | `10.24 GiB` | **`36.6–38.0 tok/s`** | `True` / `full-19tools` (Dual-GPU Strata) |

*Measured on AMD Ryzen 7 6800H · NVIDIA RTX 4050 Laptop 6 GB · AMD Radeon 680M UMA · 16 GB DDR5 · Ubuntu Linux · Vulkan 1.3.*

---

## Complete Exported API Reference

### Module Constants

| Name | Value |
| :--- | :--- |
| `__version__` | Package version string (e.g. `"0.1.1"`) |
| `SUPPORTED_DEVICES` | `["cpu", "igpu", "dgpu", "auto"]` |
| `SUPPORTED_MODES` | `["chat", "tui", "hermes", "serve"]` |
| `CURATED_MODELS` | `["granite-1b", "granite-3b", "olmoe-7b", "qwen3-30b"]` |

### Module-Level Functions

| Signature | Returns | Description |
| :--- | :--- | :--- |
| `discover()` | `dict` | Probes live host CPU SIMD ISA (`cpu_simd`, `cpu_arch`) and physical Vulkan 1.3 GPUs (`vulkan_available`, `devices`: list of `{index, name, vendor, device_type, subgroup_size, external_memory_host}`). |
| `list_models()` | `list[dict]` | Returns curated models with `{alias, repo_id, filename, description, hermes_rope_ok, hermes_compatible, hermes_profile_tier}`. |
| `resolve_model(spec)` | `str` | Resolves a curated alias, `hf:<owner>/<repo>/<file>`, `http(s)://...`, or local path into a ready `.vrc` path (downloading from Hugging Face Hub if absent). |
| `run(model="granite-3b", mode="chat", port=11434, ctx_size=None, no_think=False, server_only=False)` | `None` | Unified launcher for all 4 canonical modes (`"chat"`, `"tui"`, `"hermes"`, `"serve"`). |
| `chat(model="granite-3b", ctx_size=None, no_think=False)` | `None` | Shortcut for `run(..., mode="chat")` (interactive terminal REPL). |
| `tui(model="granite-3b", ctx_size=None)` | `None` | Shortcut for `run(..., mode="tui")` (full-screen 64B DOP-TUI + Roofline HUD). |
| `hermes(model="granite-3b", port=11434, server_only=False)` | `None` | Shortcut for `run(..., mode="hermes")` (64K TurboQuant64 server + Hermes + auto VRAM cleanup). |
| `serve(model="granite-3b", port=11434, ctx_size=None, hermes=False)` | `None` | Headless OpenAI / Anthropic / Ollama HTTP server (`hermes=True` enables the 64K TQ64 preset). |

### `VrcEngine` Class

```python
VrcEngine(
    model_path="granite-3b",  # curated alias, hf:<owner>/<repo>/<file>, URL, or local .vrc/.gguf
    device="auto",            # "cpu" | "igpu" | "dgpu" | "auto"
    gguf_path=None,           # optional companion GGUF for legacy non-autonomous .vrc
    ctx_size=4096,            # must be >= 128
    kv_cache="auto",          # "auto" ("q8" < 16K, "turboquant" >= 16384) | "q8" | "f16" | "turboquant"
)
```

| Member | Type / Signature | Description |
| :--- | :--- | :--- |
| `model_name` | `str` *(property)* | Resolved model identifier. |
| `device` | `str` *(property)* | Active execution target returned by the runtime. |
| `max_ctx` | `int` *(property)* | Configured KV-cache context length. |
| `is_moe` | `bool` *(property)* | `True` for Mixture-of-Experts containers. |
| `vocab_size` | `int` *(property)* | Embedded tokenizer vocabulary size. |
| `generate(...)` | `(prompt, max_tokens=128, temperature=0.7, top_p=0.9) -> str` | Raw autoregressive completion (no chat template wrapper). |
| `ask(...)` | `(prompt, max_tokens=256, temperature=0.7, top_p=0.9, no_think=False) -> str` | Single-turn chat wrapped in the model's native template. |
| `chat(...)` | `(messages, max_tokens=256, temperature=0.7, top_p=0.9, no_think=False) -> str` | Accepts a `str` prompt **or** OpenAI-style `[{"role": "system"\|"user"\|"assistant", "content": "..."}]`. |
| `get_metrics()` | `() -> dict` | Last-turn timing (`last_tokens`, `last_seconds`, `tokens_per_second`, `last_prompt_tokens`, `total_tokens`), topology (`n_experts`, `expert_used`, `expert_shared`, `d_ff_expert`), and dense timings or MoE strata counters (`hits_vram_hot`, `hits_dram_warm`, `hits_zram_cool`, `hits_nvme_cold`, `strata_summary`). |
| `reset()` | `() -> None` | Clears the KV cache for a fresh conversation. |
| Context manager | `with VrcEngine(...) as engine:` | Automatically calls `reset()` on exit (`__enter__` / `__exit__`). |

### Strict Error Contracts

- **`FileNotFoundError`**: `model_path` is neither an existing file nor a known alias / `hf:` / HTTP spec.
- **`ValueError`**: `ctx_size < 128`, invalid `device` / `kv_cache` / `mode`, empty prompt/messages, invalid role, `temperature` outside `[0, 2]`, or `top_p` outside `(0, 1]`.
- **`RuntimeError`**: corrupt container, missing Vulkan device for an explicit GPU target, download failure, or prompt tokenizing to `< 2` tokens.

*Note on sampling:* `VrcEngine` feeds a fixed RNG draw (`0.42`) into the Rust sampler so repeated Python evaluation runs remain deterministic and regressions are reproducible.

---

## Python Workflows

### Workflow 1 — Discover Hardware & Resolve Models

```python
import versorc_moe

hw = versorc_moe.discover()
print(f"CPU: {hw['cpu_arch']} ({hw['cpu_simd']}), Vulkan: {hw['vulkan_available']}")
for gpu in hw["devices"]:
    print(f"  GPU {gpu['index']}: {gpu['name']} ({gpu['device_type']}, subgroup={gpu['subgroup_size']})")

for m in versorc_moe.list_models():
    print(f"{m['alias']:10s} hermes={m['hermes_compatible']} -> {m['repo_id']}")

# Pre-download without loading into VRAM
local_vrc = versorc_moe.resolve_model("granite-3b")
print("Cached at:", local_vrc)
```

### Workflow 2 — In-Process Single-Turn & Multi-Turn Chat + Telemetry

```python
import versorc_moe

with versorc_moe.VrcEngine("qwen3-30b", device="auto", ctx_size=16384, kv_cache="auto") as engine:
    # Single-turn shortcut (no_think=True skips Qwen3 <think> block)
    reply = engine.ask("Summarize E8 lattice quantization in 3 bullets.", max_tokens=200, no_think=True)
    print(reply)

    # Multi-turn conversation using native ChatML / Granite / Qwen3 / OLMoE template
    engine.reset()
    code = engine.chat(
        [
            {"role": "system", "content": "Return clean, minimal Python code."},
            {"role": "user", "content": "Implement binary search over a sorted list."},
        ],
        max_tokens=256,
        temperature=0.2,
        top_p=0.9,
    )
    print(code)

    metrics = engine.get_metrics()
    print(f"{metrics['tokens_per_second']:.1f} tok/s | device={metrics['device']}")
    if "strata_summary" in metrics:
        print(metrics["strata_summary"])
```

### Workflow 3 — Reproducible Raw Completion (Eval & Benchmarking)

```python
import versorc_moe

with versorc_moe.VrcEngine("granite-3b", device="auto", ctx_size=4096) as engine:
    out = engine.generate(
        "def fibonacci(n: int) -> list[int]:\n",
        max_tokens=128,
        temperature=0.0,
        top_p=1.0,
    )
    print(out)
    print(engine.get_metrics())
```

### Workflow 4 — Launch Interactive Modes & 64K Hermes Directly from Python

```python
import versorc_moe

versorc_moe.chat("granite-3b", no_think=False)         # Interactive REPL
# versorc_moe.tui("qwen3-30b")                         # Full-screen DOP-TUI + Roofline HUD
# versorc_moe.hermes("qwen3-30b", port=11434)          # 64K TQ64 server + Hermes + auto VRAM cleanup
# versorc_moe.serve("qwen3-30b", port=11434)           # Headless HTTP server
# versorc_moe.run("granite-3b", mode="serve", port=8080, ctx_size=8192)
```

### Workflow 5 — OpenAI Python SDK & Agentic Harnesses

Start a headless server (`versorc_moe.serve("qwen3-30b", port=11434, hermes=True)` or `versorc-moe run qwen3-30b --serve --port 11434`), then connect with any OpenAI-, Anthropic-, or Ollama-compatible Python client (`openai`, `anthropic`, `langchain`, `llamaindex`, `dspy`, `pydantic-ai`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="versorc")
resp = client.chat.completions.create(
    model="qwen3-30b-a3b-mixed-c4-e8",
    messages=[{"role": "user", "content": "Write a Rust ring buffer."}],
)
print(resp.choices[0].message.content)
```

### Workflow 6 — Verify the Local Wheel / Shared Library

```bash
cargo build --locked --release -p versorc-py
python3 crates/versorc-py/tests/test_py_smoke.py
```

---

## License & Citation

Licensed under the [Apache License, Version 2.0](https://github.com/versorc/versorc-moe/blob/main/LICENSE) ([`NOTICE`](https://github.com/versorc/versorc-moe/blob/main/NOTICE)).  
Citation metadata: [`CITATION.cff`](https://github.com/versorc/versorc-moe/blob/main/CITATION.cff) (`DOI: 10.5281/zenodo.25263134`).
