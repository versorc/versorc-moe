"""End-to-end check of the PyO3 bindings against a real v4 INT4 container.

Run from the repo root after building the extension module:

    cargo build --release -p versorc-py
    mkdir -p build/py && cp target/release/libversorc_moe.so build/py/versorc_moe.so
    PYTHONPATH=build/py python3 crates/versorc-py/tests/test_py_binding.py
"""
import os
import sys

MODEL = os.environ.get(
    "VERSORC_MODEL", "models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc"
)
DEVICE = os.environ.get("VERSORC_DEVICE", "cpu")


def main() -> int:
    import versorc_moe

    print(f"versorc_moe {versorc_moe.__version__} | devices={versorc_moe.SUPPORTED_DEVICES}")
    if not os.path.exists(MODEL):
        print(f"FAIL: model not found: {MODEL}")
        return 1

    engine = versorc_moe.VrcEngine(MODEL, device=DEVICE)
    print(f"loaded: {engine!r}")

    text = engine.generate("def add(a, b):", max_tokens=24, temperature=0.7)
    print(f"--- generate ---\n{text}\n----------------")
    assert isinstance(text, str) and text.strip(), "generate() returned empty text"
    assert "!" * 8 not in text, "degenerate repetition loop"

    # Python-syntax sanity: a completion of `def add(a, b):` must contain code,
    # not prose. Accept any of the shapes a correct model produces.
    lowered = text.lower()
    assert any(tok in lowered for tok in ("return", "print", "=", "def ")), (
        "completion contains no Python statement: %r" % text
    )

    reply = engine.chat(
        [
            {"role": "system", "content": "You are a helpful programming assistant."},
            {"role": "user", "content": "Write a Python function that returns a + b."},
        ],
        max_tokens=32,
    )
    print(f"--- chat ---\n{reply}\n------------")
    assert reply.strip(), "chat() returned empty text"

    metrics = engine.get_metrics()
    print("metrics:", metrics)
    for key in ("model", "device", "last_tokens", "tokens_per_second", "vocab_size"):
        assert key in metrics, f"metrics missing {key}"
    assert metrics["last_tokens"] > 0, "no tokens were emitted"
    assert metrics["vocab_size"] > 100_000, "tokenizer not loaded"

    # error paths must raise, not silently succeed
    for bad in (lambda: versorc_moe.VrcEngine("/nonexistent.vrc"),
                lambda: engine.generate("   "),
                lambda: engine.chat([])):
        try:
            bad()
        except Exception as exc:  # noqa: BLE001 - asserting the type is raised
            print(f"expected error: {type(exc).__name__}: {exc}")
        else:
            raise AssertionError("invalid input did not raise")

    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
