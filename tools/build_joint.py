"""Build the two-task participant tree from pinned inputs, with no data or caches."""
import argparse
import ast
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOINT = ROOT / "submission/joint"
PRE = ROOT / "archive/preliminary"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(official, output):
    files = {}
    def add(name, data, expected=None):
        if expected and digest(data) != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
        if name in files or ".." in name.split("/") or not name.startswith("participant/"):
            raise ValueError(name)
        if name.endswith(".py"):
            compile(data, name, "exec")
        files[name] = data

    add("participant/run_all.sh", (official / "run_all.sh").read_bytes())
    if b"\r" in files["participant/run_all.sh"]:
        raise ValueError("run_all.sh needs the original LF line endings")
    for task in ("pingpang", "basketball"):
        base = official / task
        anchor = base / ".integrity.json"
        add(f"participant/{task}/.integrity.json", anchor.read_bytes())
        for name, expected in load(anchor)["protected"].items():
            add(f"participant/{task}/{name}", (base / name).read_bytes(), expected)

    overlay = load(ROOT / "submission/manifest.json")["overlay"]
    package = ROOT / "releases/final" / overlay["filename"]
    if digest(package.read_bytes()) != overlay["sha256"]:
        raise ValueError("Unexpected baseline package")
    revisions = {"ball_detector.py": "1339b68ec27f34df23d5517b34ea5395fcecb0106ecd82dee1eea743412e255e",
                 "solution.py": "a94f5c76e1104d557ecf66d11df8ad47380ef056e7b806db5f9b77f44f0a179c"}
    with zipfile.ZipFile(package) as z:
        checks = load(ROOT / "submission/verification/verified_final.json")["submission_entry"]["tested_files"]
        for rel, expected in checks.items():
            name = "participant/pingpang/participant/" + rel
            if rel in revisions:
                add(name, (JOINT / "v3" / rel).read_bytes(), revisions[rel])
            else:
                add(name, z.read(name), expected)

    checks = load(PRE / "experiments/current_verified_result.json")["files"]
    modules = "__init__ online_appearance_tracker sequence_tracker solution single_gpu_solution robust_sequence_tracker baseline tracker base_solution runtime player_detector half_reid_encoder"
    for rel in [m+".py" for m in modules.split()] + [
            "configs/sequence.json", "configs/detector.json",
            "weights/player.onnx", "weights/clf.onnx", "weights/reid_half.onnx"]:
        name = "participant/basketball/participant/" + rel
        add(name, (PRE / name).read_bytes(), checks[name])

    for name, data in files.items():
        if "/participant/" in name and name.endswith(".py"):
            for node in ast.walk(ast.parse(data)):
                if isinstance(node, ast.ImportFrom) and node.level:
                    dep = name.rsplit("/", 1)[0] + "/" + node.module.replace(".", "/") + ".py"
                    if dep not in files:
                        raise ValueError(f"Missing import in {name}: {dep}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = "".join(f"{digest(files[n])}  {n}\n" for n in sorted(files))
    ref = JOINT / "SHA256SUMS"
    if ref.exists() and ref.read_text(encoding="utf8") != manifest:
        raise ValueError("Release differs from the tested file list")
    (output / "SHA256SUMS").write_bytes(manifest.encode())
    target = output / "Wukong-V3-R11.zip"
    with zipfile.ZipFile(target, "w") as z:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, (2026, 12, 15, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    print(len(files), "files", target, digest(target.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("official", type=Path, help="Official directory containing run_all.sh")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.official, args.output)
