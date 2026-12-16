"""Deterministic smoke check for the compiled `versorc_moe` PyO3 extension.

Requires NO local GGUF/VRC model weights: verifies symbol export, module
attributes, and strict exception contracts (`FileNotFoundError`, `ValueError`,
`RuntimeError`) on invalid inputs.
"""

import importlib.machinery
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path


def _load_versorc_moe():
    try:
        import versorc_moe  # type: ignore

        return versorc_moe
    except ModuleNotFoundError:
        pass

    repo_root = Path(__file__).resolve().parents[3]
    candidates = [
        repo_root / "build" / "py" / "versorc_moe.so",
        repo_root / "target" / "release" / "libversorc_moe.so",
        repo_root / "target-moe" / "release" / "libversorc_moe.so",
        repo_root / "target" / "debug" / "libversorc_moe.so",
    ]
    for path in candidates:
        if path.is_file():
            loader = importlib.machinery.ExtensionFileLoader("versorc_moe", str(path))
            spec = importlib.util.spec_from_loader("versorc_moe", loader, origin=str(path))
            assert spec is not None
            mod = importlib.util.module_from_spec(spec)
            loader.exec_module(mod)
            return mod

    raise RuntimeError(
        "versorc_moe extension module not found. Build it first with:\n"
        "  cargo build --locked --release -p versorc-py"
    )


versorc_moe = _load_versorc_moe()


class VersorCMoePySmokeTest(unittest.TestCase):
    def test_module_metadata_and_devices(self) -> None:
        self.assertIsInstance(versorc_moe.__version__, str)
        self.assertTrue(len(versorc_moe.__version__) > 0)
        self.assertEqual(
            list(versorc_moe.SUPPORTED_DEVICES), ["cpu", "igpu", "dgpu", "auto"]
        )
        self.assertTrue(hasattr(versorc_moe, "VrcEngine"))

    def test_missing_model_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            versorc_moe.VrcEngine("/tmp/__versorc_nonexistent_model_99999__.vrc")

    def test_invalid_device_raises_value_error(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".vrc") as tmp:
            tmp.write(b"VRC\0")
            tmp.flush()
            with self.assertRaises(ValueError):
                versorc_moe.VrcEngine(tmp.name, device="invalid-accelerator")

    def test_corrupt_container_raises_runtime_error(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".vrc") as tmp:
            tmp.write(b"NOT_A_VALID_VRC_OR_GGUF_CONTAINER" * 8)
            tmp.flush()
            with self.assertRaises(RuntimeError):
                versorc_moe.VrcEngine(tmp.name, device="cpu")


if __name__ == "__main__":
    unittest.main(verbosity=2)
