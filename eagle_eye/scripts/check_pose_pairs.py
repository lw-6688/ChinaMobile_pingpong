"""Compare selected RTMO-S joints across the CPU and split Jetson paths."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jetson_pose import split_review


def compare(a, b):
    result = {"people_cpu": len(a), "people_hybrid": len(b)}
    if not len(a) or len(a) != len(b):
        return result
    # Associate people by their shoulder midpoint. Do not compare ambiguous pairs.
    anchors = a[:, 5:7, :2].mean(1)
    others = b[:, 5:7, :2].mean(1)
    order = np.argmin(np.linalg.norm(anchors[:, None] - others[None], axis=2), axis=1)
    if len(set(order)) != len(a):
        return result
    a, b = a[:, 5:13], b[order, 5:13]
    valid = (a[:, :, 2] >= .45) & (b[:, :, 2] >= .45)
    if valid.any():
        delta = np.linalg.norm(a[:, :, :2] - b[:, :, :2], axis=2)[valid]
        result.update(valid_joints=int(valid.sum()), mean_px=float(delta.mean()), max_px=float(delta.max()))
    return result


def check(board, folder):
    model = board / "participant/pingpang/participant/weights/rtmo-s.onnx"
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    cpu = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    rows = []
    with ExitStack() as resources:
        review = split_review(object, folder, resources)(model)
        for video, ids in (("v000028", (31, 32, 34, 35, 42, 58, 66)), ("v000038", (52, 53, 54))):
            cap = cv2.VideoCapture(str(board / "public-data/videos" / (video + ".mp4")))
            try:
                for frame in range(max(ids) + 1):
                    ok, image = cap.read()
                    if not ok or image.shape != (1080, 1920, 3):
                        raise ValueError(f"Invalid frame {frame} in {video}")
                    if frame not in ids:
                        continue
                    review.input.fill(114)
                    review.input[0, :, :360] = cv2.resize(image, (640, 360)).transpose(2, 0, 1)
                    people = []
                    for session in (cpu, review.session):
                        boxes, poses = session.run(None, {"input": review.input})
                        people.append(poses[0, boxes[0, :, 4] >= .45])
                    rows.append(dict(video_id=video, frame_id=frame, **compare(*people)))
            finally:
                cap.release()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.board, args.folder), indent=2))
