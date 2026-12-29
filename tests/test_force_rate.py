"""Run with ComfyUI on PYTHONPATH: python -m unittest discover -s tests."""

import os
import tempfile
import unittest
from fractions import Fraction
from math import ceil
from unittest.mock import patch

import cv2
import numpy as np
from comfy.cli_args import args

# The video loader imports the prompt queue even when running without a server.
with patch.object(args, "cpu", True):
    import server

with patch.object(server.PromptServer, "instance", create=True):
    from videohelpersuite.load_video_nodes import LoadVideoPath, cv_frame_generator


class TestForceRate(unittest.TestCase):
    def test_aligned_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "markers.mkv")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), 24, (32, 32))
            if not writer.isOpened():
                self.skipTest("OpenCV cannot encode FFV1")
            for index in range(121):
                writer.write(np.full((32, 32, 3), index, dtype=np.uint8))
            writer.release()

            for rate, format_name in [
                (16, "None"), (16, "Wan"), (30, "None"),
                (np.float32(16), "None"), (np.float16(16), "None"), (23.9999999, "None"),
            ]:
                with self.subTest(rate=rate, format=format_name):
                    frames, count, _, info = LoadVideoPath().load_video(
                        video=path, force_rate=rate, format=format_name, custom_width=0,
                        custom_height=0, frame_load_cap=0, skip_first_frames=0, select_every_nth=1,
                    )
                    # Pick the first source frame at or after each output timestamp.
                    target = Fraction(str(rate))
                    expected = [ceil(i * 24 / target) for i in range(int(5 * target) + 1)]
                    self.assertEqual(count, len(expected))
                    self.assertEqual(info["loaded_frame_count"], count)
                    self.assertEqual((frames[:, 0, 0, 0] * 255).round().tolist(), expected)

            # The progress estimate also drives the Meta Batch Manager's frame count.
            for rate, skip, every, cap, expected_count in [
                (16, 0, 1, 0, 81), (16, 2, 3, 0, 27), (0, 1, 4, 10, 10)
            ]:
                with self.subTest(rate=rate, skip=skip, every=every, cap=cap):
                    gen = cv_frame_generator(path, rate, cap, skip, every)
                    self.assertEqual(next(gen)[-1], expected_count)
                    self.assertEqual(sum(1 for _ in gen), expected_count)
