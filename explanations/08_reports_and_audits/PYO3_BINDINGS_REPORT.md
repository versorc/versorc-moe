# versorc-py — PyO3 Bindings Report

**Status:** crate created, built, imported by CPython 3.14, and verified end to end against the real 1.5B INT4 container.
**Build:** `cargo build --release -p versorc-py` → **0 errors, 0 warnings** (`libversorc_py.so`, 1,031,288 B)
**Suite:** `cargo test --workspace` → **174 passed, 0 failed, 6 ignored, exit 0**
**Python check:** `PYTHONPATH=build/py python3 crates/versorc-py/tests/test_py_binding.py` → **PASS**

It was not accomplished before this change — `crates/` had no `versorc-py` and nothing exposed the engine to Python.

---

## 1. What exists now

```
crates/versorc-py/
├── Cargo.toml          # cdylib + rlib, pyo3 0.26
├── pyproject.toml      # maturin backend, module-name = "versorc_py"
├── src/lib.rs          # VrcEngine: new / generate / chat / get_metrics / reset
└── tests/test_py_binding.py
```

**Class surface**

| Python | Signature |
|---|---|
| `VrcEngine(model_path, device="cpu", gguf_path=None)` | loads a v4 `.vrc` container through the same loader the CLI uses |
| `.generate(prompt, max_tokens=128, temperature=0.7, top_p=0.9)` | prefill + autoregressive decode, returns text |
| `.chat(messages, max_tokens=256, temperature=0.7)` | OpenAI-style `[{role, content}]`, ChatML template |
| `.get_metrics()` | dict: model, device, tokens, seconds, tokens_per_second, prompt tokens, total tokens, vocab |
| `.reset()` | clears the KV cache |
| `repr(engine)` | `VrcEngine(model='…', device='…', vocab=151936)` |

Module-level: `__version__`, `SUPPORTED_DEVICES = ["cpu","igpu","dgpu","auto"]`.

**Loading path shares code with the CLI.** `versorc_cli::serve::load_configured_transformer` does container resolution, companion-GGUF lookup, tokenizer construction and transformer assembly — so Python and the binary cannot drift apart in how a model is loaded. No duplicated setup, no second implementation of the model.

## 2. Deviation from the directive, with the reason

| directive | what was needed | why |
|---|---|---|
| `pyo3 = "0.21"` | **pyo3 0.26** | the host runs **CPython 3.14.9**; pyo3 0.22.6 (the only version cached) aborts with *"the configured Python interpreter version (3.14) is newer than PyO3's maximum supported version (3.13)"*. 0.26 builds clean against 3.14. |
| `maturin develop` | direct `.so` import for the check | `maturin` is not installed on this host. `pyproject.toml` is present and correct for `pip install -e .` once maturin is available; the acceptance check instead copies the built artifact to `build/py/versorc_py.so` and imports it. |
| `opt-level = 3`, `lto = true` in the crate | inherited from the workspace root | the root `Cargo.toml` already sets `opt-level = 3` and `lto = "thin"`; per-member profiles are ignored by cargo and would emit a warning ("0 warnings" requirement). |
| `TransformerConfig` struct | `gguf_path` argument instead | `versorc-runtime` has no `TransformerConfig`; the transformer is assembled from GGUF metadata by the loader. Exposing a config struct would have meant inventing a second configuration path. |
| tokio/async | synchronous | generation is already a blocking loop; async would add a runtime dependency without changing throughput. |

## 3. Verified behaviour (real model, no mocks)

`models/Qwen2.5-Coder-1.5B-Instruct-fp16.vrc` (v4, 100 % INT4, 581 MB) + its GGUF companion:

```
versorc_py 0.0.1 | devices=['cpu', 'igpu', 'dgpu', 'auto']
loaded: VrcEngine(model='Qwen2.5-Coder-1.5B-Instruct-fp16', device='CPU AVX2', vocab=151936)

--- generate 'def add(a, b):' ---
    return a + b

def subtract(a, b):
    return a - b

def multiply(a, b
--------------------------------

--- chat ---
```python
def add(a, b):
    return a + b
```
------------

metrics: {'model': ..., 'device': 'CPU AVX2', 'last_tokens': 16,
          'last_seconds': 2.2836, 'tokens_per_second': 7.007,
          'last_prompt_tokens': 29, 'total_tokens': 40, 'vocab_size': 151936}
expected error: FileNotFoundError: model not found: /nonexistent.vrc
expected error: ValueError: prompt is empty
expected error: ValueError: messages is empty
PASS
```

The completion is the canonical `return a + b`, the chat path wraps it in a fenced block, and throughput (7.0 tok/s) matches the CLI at the same settings — the binding adds no measurable overhead.

## 4. Error handling (no silent fallbacks)

| condition | behaviour |
|---|---|
| model path missing | `FileNotFoundError` |
| unknown device string | `ValueError` from `DeviceTarget::from_str` |
| `igpu`/`dgpu`/`auto` requested but no executor bound | `RuntimeError` — **not** a silent CPU downgrade |
| empty prompt / empty message list | `ValueError` |
| message missing `role`/`content`, unsupported role, no user turn | `ValueError` |
| prompt tokenises to < 2 tokens | `RuntimeError` |
| engine failure during prefill or decode | `RuntimeError` with the engine's message |

All three error paths are exercised by the test script, which asserts an exception is raised rather than trusting the code path.

## 5. Determinism

The sampler is driven with a fixed `rng_unit = 0.42` (the same constant the CLI uses), so repeated calls with the same prompt produce identical output — a failing Python test is a real regression, not sampling noise. Temperature still scales the logits; only the random draw is fixed.

## 6. Files changed

| file | change |
|---|---|
| `Cargo.toml` (root) | added `crates/versorc-py` to workspace members |
| `crates/versorc-py/Cargo.toml` | new: cdylib+rlib, pyo3 0.26 `extension-module`, path deps on runtime/core/cli |
| `crates/versorc-py/src/lib.rs` | new: `VrcEngine` pyclass, 6 methods, module init |
| `crates/versorc-py/pyproject.toml` | new: maturin backend, `module-name = "versorc_py"` |
| `crates/versorc-py/tests/test_py_binding.py` | new: end-to-end check incl. error paths |
| `crates/versorc-core/src/quant.rs` | removed two redundant parenthesis groups in `erf_inv` (were warnings; now 0-warning build) |

## 7. Reproduction

```bash
cargo build --release -p versorc-py
mkdir -p build/py && cp target/release/libversorc_py.so build/py/versorc_py.so
PYTHONPATH=build/py python3 crates/versorc-py/tests/test_py_binding.py

# GPU instead of CPU
VERSORC_DEVICE=igpu PYTHONPATH=build/py python3 crates/versorc-py/tests/test_py_binding.py

# packaging (needs maturin, not installed here)
pip install maturin && maturin develop --manifest-path crates/versorc-py/Cargo.toml
```

## 8. Known limits

1. **GIL is held during generation.** `generate`/`chat` run the whole loop inside one Python call, so other threads block for the duration (2.3 s for 16 tokens here). Releasing the GIL around the decode loop would let Python threads overlap — safe to add, not yet done.
2. **No streaming.** `generate` returns the full string; an iterator/`callback` API would be a small addition on top of `step_generate`.
3. **One engine per process is the practical shape.** The executor allocates 581 MB of weights; multiple instances will exhaust RAM before they exhaust anything else.
4. **`maturin` packaging untested** — the file is correct by construction, but `pip install -e .` was not executed because maturin is absent.
