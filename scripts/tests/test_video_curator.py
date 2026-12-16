import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from scripts.video_curator import load_video_frames, validate_sampled_frame_indices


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
    def test_frame_indices_are_relative_to_decoded_sample(self):
        cfg = SimpleNamespace(model={"max_frames": 8})
        with patch.dict(sys.modules, {"cv2": fake_cv2, "numpy": fake_numpy}):
            frames, metadata = load_video_frames(cfg, Path("sample.mp4"))

        self.assertEqual(len(frames), 6)
        self.assertEqual(metadata["total_num_frames"], 100)
        self.assertEqual(metadata["frames_indices"], list(range(len(frames))))
        self.assertTrue(all(index < len(frames) for index in metadata["frames_indices"]))

    def test_sampled_frame_indices_reject_original_video_positions(self):
        with self.assertRaisesRegex(ValueError, "outside the 8 supplied sampled frames"):
            validate_sampled_frame_indices([0, 15, 30], 8)

    def test_sampled_frame_indices_accept_sample_relative_positions(self):
        validate_sampled_frame_indices(list(range(8)), 8)


if __name__ == "__main__":
    unittest.main()
