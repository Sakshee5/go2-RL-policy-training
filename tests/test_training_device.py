"""Exercise fallback and overrides without depending on this machine's GPU."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("train_entry", Path(__file__).resolve().parents[1] / "scripts/train.py")
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


class DeviceSelectionTests(unittest.TestCase):
    def test_cuda_keeps_upstream_default(self):
        self.assertEqual(entry.device_arguments(["task"], True), ["task"])

    def test_missing_cuda_selects_cpu(self):
        self.assertEqual(entry.device_arguments(["task"], False), ["task", "--gpu-ids", "None"])

    def test_explicit_selection_is_preserved_even_if_unavailable(self):
        for available in (True, False):
            for args in (["task", "--gpu-ids", "None"], ["task", "--gpu-ids", "0"], ["task", "--gpu-ids=all"]):
                self.assertEqual(entry.device_arguments(args, available), args)

    def test_top_level_help_is_not_modified(self):
        self.assertEqual(entry.device_arguments(["--help"], False), ["--help"])


if __name__ == "__main__":
    unittest.main()
