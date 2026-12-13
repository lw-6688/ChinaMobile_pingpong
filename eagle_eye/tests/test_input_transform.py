from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "eagle_eye/src"),
    str(ROOT / "submission/src/participant/pingpang"),
    str(ROOT / "archive/preliminary/participant/pingpang"),  # Official core types
]
from participant.ball_detector import _BYTE_LUT
from input_transform import build_transform, MODES, select_profile


class TransformTests(unittest.TestCase):
    def test_auto_requires_all_scene_cues(self):
        rgb = np.full((288, 512, 3), 90, dtype=np.uint8)
        rgb[:32] = [150, 165, 180]
        self.assertEqual(select_profile(rgb)["mode"], "gain")
        rgb[:32] = 165
        self.assertEqual(select_profile(rgb)["mode"], "raw")
        rgb[:32] = [190, 205, 220]
        self.assertEqual(select_profile(rgb)["mode"], "raw")
        rgb[:32] = [150, 165, 180]
        rgb[32:] = 120
        self.assertEqual(select_profile(rgb)["mode"], "raw")
        rgb.fill(0)
        self.assertIsNone(select_profile(rgb)["neutral_r_minus_b"])
        self.assertEqual(select_profile(rgb)["mode"], "raw")

    def test_raw_and_area(self):
        for name, interpolation in (("raw", cv2.INTER_LINEAR), ("area", cv2.INTER_AREA)):
            method, lut = build_transform(name, _BYTE_LUT)
            self.assertEqual(method, interpolation)
            self.assertIs(lut, _BYTE_LUT)

    def test_fused_mapping(self):
        frame = np.arange(256, dtype=np.uint8).reshape(16, 16)
        rgb = np.stack([frame, frame.T, 255-frame], axis=-1)
        original = _BYTE_LUT.copy()
        for mode in MODES:
            _, lut = build_transform(mode, _BYTE_LUT)
            self.assertTrue(np.all(np.diff(lut, axis=0) >= 0))
            np.testing.assert_array_equal(lut[[0, 255]], original[[0, 255]])
            x = rgb.astype(float) / 255
            if mode in ("warm", "both"):
                x[:, :, 0] += .24*x[:, :, 0]*(1-x[:, :, 0])
                x[:, :, 2] -= .24*x[:, :, 2]*(1-x[:, :, 2])
            if mode in ("light", "both"):
                x = np.power(x, .8)
            if mode == "gain":
                x = (x * 1.30).clip(0, 1)
            expected = cv2.LUT(np.rint(x * 255).astype(np.uint8), original)
            np.testing.assert_array_equal(cv2.LUT(rgb, lut), expected)
        np.testing.assert_array_equal(original, _BYTE_LUT)

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            build_transform("unknown", _BYTE_LUT)
