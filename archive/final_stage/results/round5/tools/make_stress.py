import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/root/pingpong-finals")
SRC = ROOT / "work-single/pingpang/public_data"
OUT = ROOT / "stress"
manifest = json.loads((SRC / "manifest.json").read_text(encoding="utf-8"))

def run(cmd):
    print(" ".join(str(c) for c in cmd)[:200], flush=True)
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)

def build(name, vf, extra=None):
    dst = OUT / name
    (dst / "videos").mkdir(parents=True, exist_ok=True)
    vids = []
    for i, v in enumerate(manifest["videos"]):
        rel = Path(v["path"])
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(SRC / rel)]
        if vf:
            cmd += ["-vf", vf(i) if callable(vf) else vf]
        cmd += ["-c:v", "libx264", "-crf", extra["crf"] if extra else "20", "-an", str(target)]
        run(cmd)
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(target)],
            capture_output=True, text=True, stdin=subprocess.DEVNULL)
        got = int(probe.stdout.strip() or -1)
        if got != int(v["n_frames"]):
            raise SystemExit(f"{name} {v['video_id']} frames {got} != {v['n_frames']}")
        vids.append(dict(v))
    doc = dict(manifest)
    doc["videos"] = vids
    (dst / "manifest.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    (dst / "gt_public.jsonl").write_text((SRC / "gt_public.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

def dim(i):
    return "eq=brightness=-0.10:contrast=0.85"

def blur(i):
    return "gblur=sigma=1.2"

def occ_a(i):
    phase = (7 * i) % 23
    return (f"drawbox=x=iw*0.34:y=ih*0.34:w=iw*0.24:h=ih*0.45:color=0x34323a:t=fill:"
            f"enable='lt(mod(n-{phase},23),3)'")

def occ_b(i):
    phase = (11 * i + 5) % 29
    left = (0.33, 0.47, 0.42)[i % 3]
    top = (0.29, 0.37)[i % 2]
    return (f"drawbox=x=iw*{left}:y=ih*{top}:w=iw*0.17:h=ih*0.39:color=0x586677:t=fill:"
            f"enable='lt(mod(n-{phase},29),2)'")

OUT.mkdir(exist_ok=True)
build("dim", dim, {"crf": "20"})
build("blur", blur, {"crf": "20"})
build("compression", None, {"crf": "36"})
build("occlusion_a", occ_a, {"crf": "20"})
build("occlusion_b", occ_b, {"crf": "20"})
print("done", flush=True)
