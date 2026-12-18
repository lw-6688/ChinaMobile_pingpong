"""Diagnostic inputs for camera-paced stress tests on the Orin NX."""
from pathlib import Path

import cv2
import numpy as np


def preload(path, start, count):
    shape = (count, 1080, 1920, 3)
    available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    # Models have already been initialized. Reserve 4 GiB for capture, decoder,
    # working buffers and other processes, and cap the diagnostic allocation.
    if np.prod(shape) > min(6 * 2**30, available - 4 * 2**30):
        raise MemoryError("Rally buffer exceeds 6 GiB or leaves less than 4 GiB available")
    video = cv2.VideoCapture(str(path))
    try:
        if start + count > int(video.get(cv2.CAP_PROP_FRAME_COUNT)) or not video.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise ValueError(f"Cannot preload requested range of {path}")
        frames = np.empty(shape, np.uint8)
        for index in range(count):
            ok, bgr = video.read()
            if not ok or bgr.shape != shape[1:]:
                raise ValueError(f"Invalid frame at {start + index}")
            frames[index] = bgr
        return frames
    finally:
        video.release()
