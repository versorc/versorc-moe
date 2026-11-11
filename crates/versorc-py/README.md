# versorc-py

Native PyO3 Python bindings for VersorC MoE.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](../../LICENSE)
[![PyPI](https://img.shields.io/badge/PyPI-versorc--py-blue.svg)](https://pypi.org/)

`versorc-py` provides high-performance, in-process Python bindings for `versorc-moe` using PyO3:
- Zero-copy tensor exchange via NumPy buffers.
- Direct invocation of the Quad-Attractor forward pass from Python scientific environments.
- Drop-in integration for PyTorch / HuggingFace evaluation harnesses.

---

## Building & Installation

Ensure you have `maturin` installed:

```bash
pip install maturin
```

From this directory:

```bash
# Development build (editable install into active virtualenv)
maturin develop --release

# Build distributable wheel
maturin build --release
```

---

## Python Usage Example

```python
import versorc_py

print("VersorC Version:", versorc_py.__version__)
# In-process forward pass and expert evaluation
```

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](../../LICENSE) for details.
