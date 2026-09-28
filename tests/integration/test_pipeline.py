"""Cross-environment checks; run with python3 -m unittest discover -s tests/integration -v."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
TRAIN_EXTRA = os.environ.get("GO2_TRAIN_EXTRA", "cu128")
if TRAIN_EXTRA not in {"cpu", "cu128"}:
    raise ValueError("GO2_TRAIN_EXTRA must be cpu or cu128")
TRAIN_VENV = ".venv" if TRAIN_EXTRA == "cpu" else ".venv-cu128"
ENVIRONMENTS = {
    "training": ROOT / "simulation/go2/mjlab" / TRAIN_VENV / "bin/python",
    "runtime": ROOT / "robots/go2/runtime/.venv/bin/python",
    "animator": ROOT / "tools/robot_animator/.venv/bin/python",
}
WORKER = Path(__file__).with_name("pipeline_worker.py")


class PipelineIntegration(unittest.TestCase):
    def run_worker(self, environment, operation, directory):
        interpreter = ENVIRONMENTS[environment]
        self.assertTrue(interpreter.is_file(), f"Missing {environment} environment: {interpreter}; run scripts/bootstrap.sh first")
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.pop("GO2_REPO_ROOT", None)
        env["CUDA_VISIBLE_DEVICES"] = ""
        result = subprocess.run(
            [str(interpreter), "-I", str(WORKER), operation, str(directory), str(ROOT)],
            cwd=directory, env=env, capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(result.returncode, 0, f"{environment}/{operation}\n{result.stdout}\n{result.stderr}")

    def test_training_export_loads_in_runtime_with_numpy_abi_parity(self):
        with tempfile.TemporaryDirectory(prefix="go2-pipeline-") as directory:
            self.run_worker("training", "export", directory)
            self.run_worker("runtime", "marking", directory)

    def test_shipped_policies_infer_without_dds(self):
        with tempfile.TemporaryDirectory(prefix="go2-policies-") as directory:
            self.run_worker("runtime", "shipped", directory)

    def test_shared_model_assets_resolve_in_all_environments_outside_checkout(self):
        with tempfile.TemporaryDirectory(prefix="go2-assets-") as directory:
            for environment in ENVIRONMENTS:
                with self.subTest(environment=environment):
                    self.run_worker(environment, "assets", directory)


if __name__ == "__main__":
    unittest.main()
