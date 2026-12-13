"""Measure capture gaps against changing root-port error counts. No image data."""
import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
import time


def run(args):
    port = Path("/sys/bus/pci/devices") / args.port / "aer_rootport_total_err_nonfatal"
    data = []
    start = time.monotonic()
    # Keep the probe output in memory until capture has finished.
    with open(port) as counter:
        def sample():
            counter.seek(0)
            n = int(counter.read())
            if not data or n != data[-1][1]:
                data.append((time.monotonic(), n))

        sample()
        with subprocess.Popen(["./camera_probe", str(args.frames), str(args.buffers), str(args.height)],
                              stdout=subprocess.PIPE, text=True) as proc:
            while True:
                try:
                    raw, _ = proc.communicate(timeout=.01)
                    sample()
                    break
                except subprocess.TimeoutExpired:
                    sample()
            if proc.returncode:
                raise RuntimeError(f"probe exited with code {proc.returncode}")
    rows = list(csv.DictReader(io.StringIO(raw)))
    meta = {r["sequence"]: r for r in rows if r["kind"] == "meta"}
    frames = [r for r in rows if r["kind"] == "video"]
    assert len(frames) == args.frames
    def value(r, key):
        return int(r[key]) if r else None

    def device_id(r):
        h = bytes.fromhex(r["header"])
        # D435i capture timing metadata block with a valid frame counter.
        if len(h) < 32 or h[12:16] != b"\x01\0\0\x80" or not h[24] & 1:
            return None
        return int.from_bytes(h[28:32], "little")

    samples = []
    for row in frames:
        m = meta.get(row["sequence"])
        samples.append([int(row["sequence"]), int(row["v4l2_us"]), int(row["host_us"]),
                        value(m, "device_pts"), device_id(m) if m else None])
    gaps = []
    for a, b in zip(samples, samples[1:]):
        if b[0] - a[0] == 1 and b[1] - a[1] < 50000:
            continue
        gaps.append(dict(after=a[0], seq_delta=b[0]-a[0], host_us=b[2]-a[2],
                         v4l2_us=b[1]-a[1], device_delta=b[4]-a[4] if None not in (a[4], b[4]) else None,
                         counter_changes=sum(a[1] <= t*1e6 <= b[2] for t, _ in data[1:])))
    result = dict(height=args.height, buffers=args.buffers, frames=len(samples), port=args.port,
                  elapsed_s=round(time.monotonic()-start, 3),
                  fps=round((len(samples)-1)*1e6/(samples[-1][1]-samples[0][1]), 3),
                  missing_sequence_ids=sum(g["seq_delta"]-1 for g in gaps),
                  missing_metadata=sum(s[4] is None for s in samples), gaps=gaps,
                  counter_delta=data[-1][1]-data[0][1], counter_samples=data)
    print(json.dumps(result, indent=2))
    result["columns"] = ["sequence", "v4l2_us", "host_us", "device_pts", "device_frame"]
    result["samples"] = samples
    with open(args.output, "x") as f:
        json.dump(result, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=600)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--buffers", type=int, default=4)
    p.add_argument("--port", default="0004:00:00.0")
    p.add_argument("output")
    run(p.parse_args())
