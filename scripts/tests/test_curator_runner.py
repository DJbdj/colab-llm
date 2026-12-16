import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.curator_runner import run_curator


class CuratorRunnerTests(unittest.TestCase):
    def test_runs_curator_with_snapshot_of_web_settings_and_loaded_model(self):
        settings = "questions:\n  - key: latest\n"
        model = object()
        processor = object()
        inference_lock = object()
        with tempfile.TemporaryDirectory() as temp_dir:
            results_base = Path(temp_dir) / "results"
            result_dir = results_base / "run-1"
            def create_results_dir(_base):
                result_dir.mkdir(parents=True)
                return result_dir

            curator = SimpleNamespace(
                new_results_dir=Mock(side_effect=create_results_dir),
                main=Mock(),
            )

            actual_dir = run_curator(
                curator=curator,
                config_path=Path(temp_dir) / "config.yaml",
                question_settings=settings,
                model=model,
                processor=processor,
                inference_lock=inference_lock,
                results_base=results_base,
            )

            self.assertEqual(actual_dir, result_dir)
            self.assertEqual(
                (result_dir / "questions.yaml").read_text(encoding="utf-8"),
                settings,
            )
            call = curator.main.call_args
            self.assertEqual(call.kwargs["model"], model)
            self.assertEqual(call.kwargs["processor"], processor)
            self.assertIs(call.kwargs["inference_lock"], inference_lock)
            argv = call.kwargs["argv"]
            snapshot = Path(argv[argv.index("--questions") + 1])
            self.assertEqual(snapshot, result_dir / "questions.yaml")

    def test_rejects_missing_web_settings(self):
        with self.assertRaisesRegex(ValueError, "non-empty YAML"):
            run_curator(
                curator=SimpleNamespace(),
                config_path=Path("config.yaml"),
                question_settings="",
                model=None,
                processor=None,
                inference_lock=None,
            )


if __name__ == "__main__":
    unittest.main()
