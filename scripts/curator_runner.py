"""Run video_curator.py with the question settings accepted by the web UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def run_curator(
    curator: Any,
    config_path: Path,
    question_settings: str,
    model: Any,
    processor: Any,
    inference_lock: Any,
    results_base: Path | None = None,
) -> Path:
    """Snapshot the accepted web settings and run the curator in-process."""
    if not isinstance(question_settings, str) or not question_settings:
        raise ValueError("Question settings must be a non-empty YAML string")

    config_path = Path(config_path)
    if results_base is None:
        config = curator.Config.load(config_path)
        results_base = Path(
            config.scan.get("results_dir", curator.DEFAULT_RESULTS_DIR)
        )
    else:
        results_base = Path(results_base)

    result_dir = curator.new_results_dir(results_base)
    questions_snapshot = result_dir / "questions.yaml"
    questions_snapshot.write_text(question_settings, encoding="utf-8")
    curator.main(
        argv=[
            "--config",
            str(config_path),
            "--questions",
            str(questions_snapshot),
            "run",
            "--results-dir",
            str(result_dir),
        ],
        model=model,
        processor=processor,
        inference_lock=inference_lock,
    )
    return result_dir
