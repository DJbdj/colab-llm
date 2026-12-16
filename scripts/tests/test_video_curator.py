import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from scripts.video_curator import load_video_frames, local_answers, validate_video_metadata


class FakeCapture:
    def __init__(self, _path):
        self.position = 0

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == fake_cv2.CAP_PROP_FRAME_COUNT:
            return 100
        if prop == fake_cv2.CAP_PROP_FPS:
            return 25
        return 0

    def set(self, _prop, value):
        self.position = value

    def read(self):
        if self.position in {14, 42}:
            return False, None
        return True, self.position

    def release(self):
        pass


fake_cv2 = ModuleType("cv2")
fake_cv2.CAP_PROP_FRAME_COUNT = 1
fake_cv2.CAP_PROP_FPS = 2
fake_cv2.CAP_PROP_POS_FRAMES = 3
fake_cv2.COLOR_BGR2RGB = 4
fake_cv2.VideoCapture = FakeCapture
fake_cv2.cvtColor = lambda frame, _conversion: frame

fake_numpy = ModuleType("numpy")


def linspace(start, stop, num, dtype=None):
    if num == 1:
        return [int(start)]
    return [int(start + (stop - start) * index / (num - 1)) for index in range(num)]


fake_numpy.linspace = linspace
fake_numpy.unique = lambda values: sorted(set(values))


class VideoFrameMetadataTests(unittest.TestCase):
    def test_frame_indices_retain_original_video_positions(self):
        cfg = SimpleNamespace(model={"max_frames": 8})
        with patch.dict(sys.modules, {"cv2": fake_cv2, "numpy": fake_numpy}):
            frames, metadata = load_video_frames(cfg, Path("sample.mp4"))

        self.assertEqual(len(frames), 6)
        self.assertEqual(metadata["total_num_frames"], 100)
        self.assertEqual(metadata["frames_indices"], [0, 28, 56, 70, 84, 99])
        validate_video_metadata(metadata, len(frames))

    def test_video_metadata_rejects_positions_outside_original_video(self):
        metadata = {"frames_indices": [0, 100], "total_num_frames": 100}
        with self.assertRaisesRegex(ValueError, "outside the original 100-frame video"):
            validate_video_metadata(metadata, 2)

    def test_local_inference_disables_processor_resampling_for_sampled_frames(self):
        captured = {}
        encoded = SimpleNamespace(questions=[])
        fake_torch = ModuleType("torch")
        fake_torch.inference_mode = nullcontext

        class FakeModel:
            def parameters(self):
                return iter([SimpleNamespace(device="cpu")])

            def __call__(self, _batch):
                return [[]]

        fake_model = FakeModel()
        fake_processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))

        def encode_record(_tokenizer, record, **_kwargs):
            captured["record"] = record
            return encoded

        fake_joint_schema_model = ModuleType("joint_schema_model")
        fake_joint_schema_model.encode_record = encode_record
        fake_joint_schema_model.collate_records = lambda *_args: object()
        cfg = SimpleNamespace(model={}, questions=[])
        metadata = {
            "total_num_frames": 100,
            "fps": 25,
            "frames_indices": [0, 15, 99],
        }

        with (
            patch.dict(
                sys.modules,
                {"torch": fake_torch, "joint_schema_model": fake_joint_schema_model},
            ),
            patch("scripts.video_curator.load_video_frames", return_value=([1, 2, 3], metadata)),
            patch("scripts.video_curator.file_key", return_value="sample"),
        ):
            local_answers(
                cfg,
                fake_model,
                fake_processor,
                Path("sample.mp4"),
                "",
                {},
            )

        self.assertEqual(
            captured["record"]["media_kwargs"],
            {"video_metadata": [metadata], "do_sample_frames": False},
        )


if __name__ == "__main__":
    unittest.main()
