"""Optional fixed camera corrections fused with the detector's RGB normalization."""
import cv2
import numpy as np


MODES = ("raw", "light", "warm", "both", "area", "gain")


def select_profile(rgb):
    """Use a single frame at detector scale to recognize the measured dim, cool scene."""
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    mid, high = np.percentile(y, [50, 99])
    neutral = rgb[(saturation < 48) & (y >= 140) & (y < 248)]
    tint = None
    if len(neutral) >= 100:
        tint = float(np.median(neutral[:, 0].astype(np.int16) - neutral[:, 2]))
    match = (75 <= mid <= 105 and 150 <= high <= 190 and tint is not None and tint <= -15)
    return dict(mode="gain" if match else "raw", y50=float(mid), y99=float(high),
                neutral_r_minus_b=tint, neutral_pixels=len(neutral))


def build_transform(mode, base_lut):
    if mode not in MODES:
        raise ValueError(mode)
    if mode in ("raw", "area"):
        return (cv2.INTER_LINEAR if mode == "raw" else cv2.INTER_AREA), base_lut

    # Keep black padding and white highlights fixed. Use the same mapping
    # across the three-frame window, including mirrored and retried views.
    x = np.arange(256, dtype=np.float64)[:, None] / 255
    if mode in ("warm", "both"):
        x = x + x * (1 - x) * np.array([0.24, 0, -0.24])
    if mode in ("light", "both"):
        x = x ** 0.80
    if mode == "gain":
        # Compare a fixed exposure increase with the existing gap-only retry.
        x = np.minimum(x * 1.30, 1.)
    indexes = np.rint(x * 255).astype(np.intp)
    lut = base_lut.reshape(256, 3)[indexes, np.arange(3)]
    return cv2.INTER_LINEAR, np.ascontiguousarray(lut.reshape(256, 1, 3))
