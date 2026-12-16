# versorc-moe (Python Bindings)

[![PyPI](https://img.shields.io/pypi/v/versorc-moe?color=blue)](https://pypi.org/project/versorc-moe/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/versorc/versorc-moe/blob/main/LICENSE)
[![Hugging Face: VersorC](https://img.shields.io/badge/Hugging%20Face-VersorC%20.vrc%20Models-ffd21e.svg)](https://huggingface.co/VersorC)

Native PyO3 Python bindings (`import versorc_moe`) for the **VersorC MoE** multi-tier Vulkan 1.3 Mixture-of-Experts inference engine.

`versorc-moe` embeds the exact same Rust/Vulkan 1.3 runtime used by the `versorc-moe` CLI directly inside Python processes (Jupyter, evaluation pipelines, agent frameworks, FastAPI services) with zero HTTP serialization overhead:

- **One-line alias resolution:** pass `"granite-1b"`, `"granite-3b"`, `"olmoe-7b"`, `"qwen3-30b"`, `"hf:<owner>/<repo>/<file>"`, or a local `.vrc`/`.gguf` path — missing curated `.vrc v6` containers download automatically from [huggingface.co/VersorC](https://huggingface.co/VersorC).
- **4 canonical launch modes from Python:** `versorc_moe.chat()`, `versorc_moe.tui()`, `versorc_moe.hermes()`, and `versorc_moe.serve()`.
- **Multi-tier Vulkan 1.3 execution:** discrete GPU VRAM + integrated GPU UMA/GTT + host DDR5 + Linux `io_uring` NVMe, with automatic `Q8` / `TurboQuant64` KV cache selection.
- **Live hardware & strata introspection:** `versorc_moe.discover()` and `engine.get_metrics()`.

---

## Installation

```bash
pip install versorc-moe
```

Or build from source with `maturin`:

```bash
cd crates/versorc-py
pip install maturin
maturin develop --release
```

---

## Quickstart — In-Process Python API

```python
import versorc_moe

# Probe host CPU SIMD + Vulkan 1.3 GPUs
print(versorc_moe.discover())

# List curated pre-compiled .vrc v6 aliases
for m in versorc_moe.list_models():
    print(m["alias"], "->", m["description"])

# Load directly by alias (auto-downloads from Hugging Face Hub if not cached)
with versorc_moe.VrcEngine("granite-3b", device="auto", ctx_size=4096) as engine:
    # Single-turn shortcut or full OpenAI-style messages list
    print(engine.ask("Explain E8 lattice quantization in 3 bullet points.", max_tokens=200))
    print(
        engine.chat(
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Write a Python binary search function."},
            ],
            max_tokens=256,
            temperature=0.2,
        )
    )
    print(engine.get_metrics())
```

### Launching the 4 Canonical Modes from Python

```python
import versorc_moe

versorc_moe.chat("granite-3b")                     # Interactive terminal REPL
versorc_moe.tui("qwen3-30b")                       # Full-screen DOP-TUI + Silicon Roofline HUD
versorc_moe.hermes("qwen3-30b")                    # 64K TurboQuant64 server + Hermes + auto VRAM cleanup
versorc_moe.serve("qwen3-30b", port=11434)         # Headless OpenAI / Anthropic / Ollama HTTP server
```

---

## Using via the OpenAI Python SDK

Start the server (`versorc-moe run qwen3-30b --serve --port 11434` or `versorc_moe.serve("qwen3-30b")`), then connect with `openai`, `langchain`, `llamaindex`, `dspy`, or `pydantic-ai`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="versorc")
resp = client.chat.completions.create(
    model="qwen3-30b-a3b-mixed-c4-e8",
    messages=[{"role": "user", "content": "Write a Rust ring buffer."}],
)
print(resp.choices[0].message.content)
```

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](https://github.com/versorc/versorc-moe/blob/main/LICENSE).
