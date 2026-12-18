import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import video_curator as base
from scripts.clef_27b import clef_27b_curator as curator


class Clef27BWindowTests(unittest.TestCase):
    def test_bool_question_type_normalizes_to_systemone_boolean(self):
        cfg = SimpleNamespace(
            questions=[
                base.Question(
                    key="visible",
                    type="bool",
                    weight=1,
                    instructions="",
                    criteria={"true_description": "yes", "false_description": "no"},
                )
            ],
            model={"request_timeout_seconds": 10},
        )
        curator._normalize_question_types(cfg)
        response = BytesIO(
            json.dumps(
                {"answers": {"visible": {"probabilities": {"true": 1, "false": 0}}}}
            ).encode()
        )
        with patch.object(curator.urllib.request, "urlopen", return_value=response) as urlopen:
            answer = curator._clef_systemone(cfg, "prompt", [], "http://localhost:8000")

        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(payload["questions"]["visible"]["type"], "noul")
        self.assertEqual(answer["visible"]["type"], "noul")

    def test_27b_questions_file_loads_with_independent_bool_types(self):
        cfg = curator.load_config(
            curator.SCRIPT_DIR / "config.yaml",
            curator.SCRIPT_DIR / "questions.yaml",
        )
        self.assertEqual(cfg.questions[0].key, "has_watermark")
        self.assertEqual(cfg.questions[0].type, "noul")

    def test_custom_question_type_is_rejected_by_evaluator(self):
        cfg = SimpleNamespace(
            questions=[base.Question(key="visible", type="custom", weight=1, instructions="")]
        )
        with self.assertRaisesRegex(ValueError, "supported types are bool"):
            curator._normalize_question_types(cfg)

    def test_systemone_request_includes_bearer_key_when_configured(self):
        cfg = SimpleNamespace(
            questions=[base.Question(key="visible", type="noul", weight=1, instructions="")],
            model={"request_timeout_seconds": 10},
        )
        response = BytesIO(
            json.dumps(
                {"answers": {"visible": {"probabilities": {"true": 0.9, "false": 0.1}}}}
            ).encode()
        )
        with patch.object(curator.urllib.request, "urlopen", return_value=response) as urlopen:
            curator._clef_systemone(cfg, "prompt", [], "http://localhost:8000", "test-secret")

        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer test-secret")

    def test_windows_cover_tail_and_configured_overlap(self):
        self.assertEqual(
            curator.window_ranges(65, window_sec=30, overlap_sec=5),
            [(0.0, 30), (25.0, 55.0), (50.0, 65)],
        )

    def test_frame_resize_keeps_32_pixel_alignment_and_side_limit(self):
        image = curator._resize_frame(np.zeros((601, 1025, 3), dtype=np.uint8), 1024)
        self.assertLessEqual(max(image.size), 1024)
        self.assertEqual(image.width % 32, 0)
        self.assertEqual(image.height % 32, 0)
        self.assertEqual(image.mode, "RGB")

    def test_probability_aggregation_averages_completed_windows(self):
        cfg = SimpleNamespace(
            questions=[base.Question(key="visible", type="noul", weight=1, instructions="")],
        )
        windows = [
            {"answers": {"visible": {"probabilities": {"true": 0.8, "false": 0.2}}}},
            {"answers": {"visible": {"probabilities": {"true": 0.4, "false": 0.6}}}},
        ]
        result = curator._aggregate_window_answers(windows, cfg)
        self.assertAlmostEqual(result["visible"]["noul"], 0.6)
        self.assertAlmostEqual(result["visible"]["confidence"], 0.6)

    def test_normalizes_all_shared_question_types(self):
        cfg = SimpleNamespace(
            questions=[
                base.Question(key="visible", type="noul", weight=1, instructions=""),
                base.Question(
                    key="kind",
                    type="choice",
                    weight=1,
                    instructions="",
                    criteria={"a": "A", "b": "B"},
                    option_values={"a": 0, "b": 1},
                ),
                base.Question(
                    key="quality",
                    type="score",
                    weight=1,
                    instructions="",
                    criteria=["low", "high"],
                ),
            ],
        )
        response = {
            "answers": {
                "visible": {"probabilities": {"true": 8, "false": 2}},
                "kind": {"probabilities": {"a": 0.1, "b": 0.9}},
                "quality": {"probabilities": {"0": 0.25, "1": 0.75}},
            }
        }
        normalized = curator._normalize_answers(response, cfg)
        self.assertAlmostEqual(normalized["visible"]["noul"], 0.8)
        self.assertEqual(normalized["kind"]["choice"], "b")
        self.assertAlmostEqual(normalized["quality"]["score"], 0.75)

    def test_normalizes_noul_without_probabilities_object(self):
        cfg = SimpleNamespace(
            questions=[
                base.Question(key="visible", type="noul", weight=1, instructions="")
            ]
        )
        response = {
            "answers": {
                "visible": {"type": "noul", "noul": 0.7585},
            }
        }
        normalized = curator._normalize_answers(response, cfg)
        self.assertAlmostEqual(normalized["visible"]["noul"], 0.7585)
        self.assertAlmostEqual(normalized["visible"]["probabilities"]["true"], 0.7585)
        self.assertAlmostEqual(normalized["visible"]["probabilities"]["false"], 0.2415)

    def test_q4_kv_cache_is_rejected(self):
        cfg = SimpleNamespace(
            raw={"video": {}},
            model={"num_ctx": 16384, "kv_cache_type": "q4_0"},
            questions=[object()],
        )
        with self.assertRaisesRegex(ValueError, "f16 or q8_0"):
            curator._validate_runtime_config(cfg)

    def test_incomplete_video_resumes_persisted_window_from_local_stage(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "drive-video.mp4"
            source.write_bytes(b"video placeholder")
            windows_dir = root / "windows"
            question = base.Question(
                key="visible",
                type="noul",
                weight=1,
                instructions="Is the subject visible?",
            )
            cfg = base.Config(
                raw={"video": {"window_sec": 30, "overlap_sec": 0, "frames_per_window": 1}},
                model={"id": "Cloudflare/clef"},
                scan={},
                scoring={"pass_threshold": 75, "review_threshold": 50, "min_confidence": 0.6},
                duration_buckets={},
                questions=[question],
            )
            seen_paths = []
            frame = {"timestamp": 10.0, "image": "encoded"}
            answer = {
                "visible": {
                    "type": "noul",
                    "noul": 0.9,
                    "confidence": 0.9,
                    "probabilities": {"true": 0.9, "false": 0.1},
                }
            }
            with (
                patch.object(
                    curator.base,
                    "ffprobe_metadata",
                    return_value={"duration_seconds": 20.0},
                ),
                patch.object(
                    curator,
                    "_sample_window_frames",
                    side_effect=lambda path, *_args: seen_paths.append(path) or [frame],
                ),
                patch.object(curator, "_clef_systemone", return_value=answer) as clef_systemone,
            ):
                first = curator._evaluate_video(cfg, source, windows_dir, "http://localhost:8000")
                second = curator._evaluate_video(cfg, source, windows_dir, "http://localhost:8000")

            self.assertEqual(first["status"], "ok")
            self.assertEqual(second["window_count"], 1)
            self.assertEqual(len(seen_paths), 1)
            self.assertNotEqual(seen_paths[0], source)
            self.assertFalse(seen_paths[0].exists())
            clef_systemone.assert_called_once()
            self.assertEqual(len(list(windows_dir.glob("*.json"))), 1)

    def test_jsonl_append_recovers_an_interrupted_final_line(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "results.jsonl"
            path.write_bytes(b'{"key":"complete"}\n{"key":"partial"')
            curator._append_jsonl(path, {"key": "next"})
            records = curator._load_jsonl(path)
            self.assertEqual(set(records), {"complete", "next"})


if __name__ == "__main__":
    unittest.main()
