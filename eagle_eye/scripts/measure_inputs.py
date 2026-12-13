"""Compare the official train split and Nano source clips before normalization."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import zipfile

import cv2
import numpy as np


def measure(pair):
    first, last = pair
    y = cv2.cvtColor(last, cv2.COLOR_BGR2GRAY)
    delta = cv2.absdiff(y, cv2.cvtColor(first, cv2.COLOR_BGR2GRAY))
    # Local deviation in the smoothest quarter of 8x8 tiles. The mask
    # excludes near-black borders. Texture and codec artifacts also contribute.
    h, w = (s // 8 for s in y.shape)
    def tiles(a):
        return a[:h*8, :w*8].reshape(h, 8, w, 8).transpose(0, 2, 1, 3)
    blocks = tiles(y)
    means = blocks.mean((2, 3))
    deviation = blocks.std((2, 3))
    active = (means > 24) & (means < 230)
    flat = active & (deviation <= np.percentile(deviation[active], 25)) if active.any() else active
    low, mid, high, white = np.percentile(y, [10, 50, 90, 99])
    hsv = cv2.cvtColor(last, cv2.COLOR_BGR2HSV)
    b, g, r = cv2.mean(last)[:3]
    neutral = last[(hsv[..., 1] < 48) & (y >= 140) & (y < 248)]
    return dict(y10=low, y50=mid, y90=high, y99=white, mean_y=y.mean(),
                saturation=hsv[..., 1].mean(), red=r, green=g, blue=b,
                neutral_r_minus_b=(float(np.median(neutral[:, 2].astype(float)-neutral[:, 0]))
                                   if len(neutral) >= 100 else np.nan),
                flat_sd=np.median(deviation[flat]) if flat.any() else np.nan,
                flat_change=np.median(tiles(delta).mean((2, 3))[flat]) if flat.any() else np.nan)


def sample(path, frames, count, name):
    cap = cv2.VideoCapture(str(path))
    try:
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == frames, name
        pos = 0
        for index in ((np.arange(count)+0.5) * (frames-1) / count).astype(int):
            while pos < index:
                if not cap.grab():
                    raise ValueError(f"{name} frame {pos}")
                pos += 1
            pair = [cap.read()[1] for _ in range(2)]
            pos += 2
            if any(x is None for x in pair):
                raise ValueError(f"{name} frame {index}")
            resized = [cv2.resize(x, (512, 288), interpolation=cv2.INTER_LINEAR) for x in pair]
            yield measure(pair), measure(resized)
    finally:
        cap.release()


def summary(pairs):
    result = dict(pairs=len(pairs))
    for size, rows in zip(("source", "model"), zip(*pairs)):
        result[size] = {}
        for key in rows[0]:
            values = [r[key] for r in rows if np.isfinite(r[key])]
            result[size][key] = np.percentile(values, [25, 50, 75]).round(3).tolist() if values else []
    return result


def main():
    args = argparse.ArgumentParser()
    args.add_argument("training")
    args.add_argument("nano")
    args.add_argument("output", type=Path)
    opts = args.parse_args()
    cv2.setNumThreads(2)
    root = Path(__file__).resolve().parents[2]
    split = json.loads((root/"archive/preliminary/analysis/precision_plan/pingpang_training_split.json").read_text("utf8"))
    nano = json.loads((root/"experiments/nano_baseline/training_split.json").read_text("utf8"))
    samples = []
    result = {"quantiles": [25, 50, 75]}
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/"clip.mp4"
        with zipfile.ZipFile(opts.training) as archive:
            for v in split["videos"]:
                if v["split"] != "train":
                    continue
                path.write_bytes(archive.read("pp_train_data/" + v["video_path"]))
                samples.extend(sample(path, v["n_frames"], 3, v["video_id"]))
            result["train"] = summary(samples)
            print("train", result["train"]["model"], flush=True)
        with tarfile.open(opts.nano) as archive:
            prefix = "nano-e2e-r1/input/"
            manifest = json.load(archive.extractfile(prefix+"manifest.json"))
            for v in manifest["videos"]:
                name = v["video_id"]
                with path.open("wb") as dest:
                    shutil.copyfileobj(archive.extractfile(prefix+v["path"]), dest)
                digest = hashlib.sha256()
                with path.open("rb") as f:
                    for chunk in iter(lambda: f.read(1024*1024), b""):
                        digest.update(chunk)
                assert digest.hexdigest() == nano["videos"][name]["source_sha256"]
                result[name] = summary(list(sample(path, v["n_frames"], 30, name)))
                print(name, result[name]["model"], flush=True)
    opts.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
