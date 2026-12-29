"""Deterministic smoke check for the compiled `versorc_moe` PyO3 extension.

Requires NO local GGUF/VRC model weights: verifies symbol exports, version
alignment, curated catalog, real hardware discovery, and strict exception
contracts (`FileNotFoundError`, `ValueError`, `RuntimeError`) on invalid inputs.
"""

import importlib.machinery
import importlib.util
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
    def test_module_metadata_and_exports(self) -> None:
        self.assertEqual(versorc_moe.__version__, "0.1.1")
        self.assertEqual(
            list(versorc_moe.SUPPORTED_DEVICES), ["cpu", "igpu", "dgpu", "auto"]
        )
        self.assertEqual(
            list(versorc_moe.SUPPORTED_MODES), ["chat", "tui", "hermes", "serve"]
        )
        self.assertEqual(
            list(versorc_moe.CURATED_MODELS),
            ["granite-1b", "granite-3b", "olmoe-7b", "qwen3-30b"],
        )
        for fn in (
            "VrcEngine",
            "discover",
            "list_models",
            "resolve_model",
            "run",
            "chat",
            "tui",
            "hermes",
            "serve",
        ):
            self.assertTrue(hasattr(versorc_moe, fn), f"missing export: {fn}")

    def test_list_models_and_discover_real_hardware(self) -> None:
        models = versorc_moe.list_models()
        self.assertEqual(len(models), 4)
        aliases = [m["alias"] for m in models]
        self.assertEqual(aliases, ["granite-1b", "granite-3b", "olmoe-7b", "qwen3-30b"])
        by_alias = {m["alias"]: m for m in models}
        self.assertTrue(by_alias["qwen3-30b"]["hermes_compatible"])
        self.assertTrue(by_alias["qwen3-30b"]["hermes_rope_ok"])
        self.assertEqual(by_alias["qwen3-30b"]["hermes_profile_tier"], "full-19tools")
        self.assertTrue(by_alias["granite-3b"]["hermes_compatible"])
        self.assertTrue(by_alias["granite-3b"]["hermes_rope_ok"])
        self.assertEqual(by_alias["granite-3b"]["hermes_profile_tier"], "full-19tools")
        self.assertFalse(by_alias["granite-1b"]["hermes_compatible"])
        self.assertTrue(by_alias["granite-1b"]["hermes_rope_ok"])
        self.assertEqual(by_alias["granite-1b"]["hermes_profile_tier"], "lean-only")
        self.assertFalse(by_alias["olmoe-7b"]["hermes_compatible"])
        self.assertFalse(by_alias["olmoe-7b"]["hermes_rope_ok"])
        self.assertEqual(by_alias["olmoe-7b"]["hermes_profile_tier"], "unsupported-4k")

        hw = versorc_moe.discover()
        self.assertIsInstance(hw["cpu_simd"], str)
        self.assertIsInstance(hw["vulkan_available"], bool)
        self.assertIsInstance(hw["devices"], list)

    def test_run_rejects_invalid_mode(self) -> None:
        with self.assertRaises(ValueError):
            versorc_moe.run("granite-3b", mode="invalid-mode")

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
