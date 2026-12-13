"""Summarize Jetson samples in a single camera run, excluding model and fixture loading."""
import argparse
import json
from pathlib import Path
import re

import numpy as np


def summarize(directory):
    report = json.loads((directory / "timing.json").read_text(encoding="utf8"))
    video, = report["videos"]
    start, end = video["loop_monotonic"]
    samples = []
    for line in (directory / "tegrastats.log").read_text(encoding="utf8").splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or not start + .5 <= float(fields[0]) <= end:
            continue
        def read(pattern):
            return float(re.search(pattern, line).group(1))
        cpu = re.search(r"CPU \[([^\]]+)\]", line).group(1)
        cores = [int(x) for x in re.findall(r"(\d+)%@", cpu)]
        samples.append(dict(gpu_pct=read(r"GR3D_FREQ (\d+)%"), cpu_pct=float(np.mean(cores)),
                            busiest_core_pct=max(cores), ram_mb=read(r"RAM (\d+)/"),
                            emc_pct=read(r"EMC_FREQ (\d+)%"), vdd_in_w=read(r"VDD_IN (\d+)mW") / 1000,
                            tj_c=read(r"tj@([\d.]+)C")))
    if not samples:
        raise ValueError("No in-loop tegrastats samples with matching monotonic timestamps")
    result = dict(samples=len(samples), loop_fps=round(video["frames"] / (end - start), 3))
    for key in samples[0]:
        values = [r[key] for r in samples]
        result[key] = dict(mean=round(float(np.mean(values)), 2),
                           p95=round(float(np.quantile(values, .95)), 2), peak=max(values))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(summarize(parser.parse_args().directory), indent=2))
