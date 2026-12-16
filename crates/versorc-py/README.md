# versorc-moe (Python Bindings)

Native PyO3 Python bindings (`import versorc_moe`) for the VersorC multi-tier Vulkan 1.3 Mixture-of-Experts inference engine.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](../../LICENSE)

`versorc-moe` embeds the exact same Rust/Vulkan runtime used by the `versorc-moe` CLI directly inside Python processes (Jupyter, evaluation harnesses, custom agent loops, FastAPI backends) with zero HTTP serialization overhead:

- Loads standalone `.vrc v6` containers or `.gguf` checkpoints.
- Defaults to automatic multi-tier GPU execution (`device="auto"`), `ctx_size=4096`, and `kv_cache="auto"` (`"q8"` below 16K, `"turboquant"` at `>= 16384` tokens).
- Formats ChatML, Qwen3 (including `no_think=True`), IBM Granite, and OLMoE chat templates identically to `versorc-moe serve` and `versorc-moe chat`.
- Exposes real-time throughput (`tokens_per_second`, `max_ctx`) and physical multi-tier telemetry (`strata_summary`, `hits_vram_hot`, `hits_dram_warm`, `hits_nvme_cold`) through `get_metrics()`.

---

## Option A — Use via OpenAI Python SDK (Zero Build Required)

Start the local OpenAI/Anthropic/Ollama server:

```bash
versorc-moe run qwen3-30b --serve --port 11434
```

Then connect from any Python library (`openai`, `langchain`, `llamaindex`, `dspy`, `pydantic-ai`, `autogen`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="versorc")
resp = client.chat.completions.create(
    model="qwen3-30b-a3b-mixed-c4-e8",
    messages=[{"role": "user", "content": "Explain E8 lattice quantization in 3 bullets."}],
)
print(resp.choices[0].message.content)
```

---

## Option B — In-Process Native Python Module (`maturin`)

Requires Rust 1.85+ and `maturin` (`pip install maturin`):

```bash
cd crates/versorc-py
maturin develop --release
```

Or build a distributable wheel:

```bash
cd crates/versorc-py
maturin build --release
```

### Native Python Usage

```python
import versorc_moe

engine = versorc_moe.VrcEngine(
    "models/qwen3-30b-a3b-mixed-c4-e8.vrc",
    device="auto",      # dGPU VRAM + iGPU UMA/GTT + DDR5 + NVMe
    ctx_size=4096,      # or 65536 (auto-selects TurboQuant64 KV cache)
    kv_cache="auto",    # "auto" | "q8" | "f16" | "turboquant"
)

reply = engine.chat(
    [{"role": "user", "content": "Write a Rust binary search function."}],
    max_tokens=256,
    temperature=0.0,
    no_think=True,
)
print(reply)
print(engine.get_metrics())
```

---

## Smoke Verification

```bash
cargo build --release -p versorc-py
python3 crates/versorc-py/tests/test_py_smoke.py
```

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../../LICENSE) for details.
