"""Pack the verified participant tree, captain build tools and the Orin NX system."""
from pathlib import Path
import hashlib
import subprocess
import zipfile
from verify_joint import verify

root = Path(__file__).resolve().parents[1]
joint = root / "submission/joint"
scripts = joint / "captain"
source = root / "releases/joint/Wukong-V3-R11.zip"
target = root / "releases/悟空战队-决赛镜像构建包-V3-R11.zip"
prefix = "Wukong-V3-R11/"
if hashlib.sha256(source.read_bytes()).hexdigest() != "dfd70fe0fd9e39211dcc96e2e14b0edcef2a8ab39925eb10d62de4ef667b177e":
    raise ValueError("Wrong runtime archive")
verify(source, joint / "SHA256SUMS")

extras = {
    "队长先读.txt": scripts / "队长先读.txt",
    "Dockerfile": scripts / "Dockerfile",
    ".dockerignore": scripts / ".dockerignore",
    "captain.sh": scripts / "captain.sh",
    "checks/check_output.py": scripts / "check_output.py",
    "checks/verify_joint.py": root / "tools/verify_joint.py",
    "checks/SHA256SUMS": joint / "SHA256SUMS",
    "checks/results.json": joint / "results.json",
}
for ext in ("docx", "pdf"):
    doc = root / f"docs/technical/火眼金睛-悟空战队-决赛方案与技术报告.{ext}"
    extras["docs/" + doc.name] = doc

model_hashes = {
    "ball.onnx": "a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543",
    "table.onnx": "1606965f379e25eaf99761b0cc1e11bc93ae9ac18887ebc63c84ae9058c091e0",
    "rtmo-s.onnx": "d0703d40d19f3921da51ae725402d5fdae4d2478c7442072d3101bd396f370d8",
}
pose_hashes = {
    "pose-conv.onnx": "a9561c5574559dfe6c1a110352003ddb2fdcf2f1b5da3379c7c8651ba03f8fa1",
    "pose-decode.onnx": "51fec458b2d83e584ecee43b254849820185deb2ffc8f928350cb2cb38f828c2",
    "pose-split.json": "1b59d41395920107f2e713a20e0ae3725c8630e526667bb46200cb51e60fb584",
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git_files(paths):
    output = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "-s", "-z", "--", *paths]
    )
    files = {}
    for row in output.split(b"\0"):
        if not row:
            continue
        meta, name = row.split(b"\t", 1)
        mode, blob, stage = meta.decode().split()
        path = name.decode("utf-8")
        if stage != "0" or path in files:
            raise ValueError(f"Non-unique or unmerged path: {path}")
        files[path] = (mode, blob)
    return files


def git_blob(blob):
    return subprocess.check_output(["git", "-C", str(root), "cat-file", "blob", blob])


orin = {}


def add_orin(name, data, mode):
    parts = name.split("/")
    if name.startswith("/") or ".." in parts or "." in parts or "" in parts:
        raise ValueError(f"Unsafe Orin path: {name}")
    if name in orin:
        raise ValueError(f"Duplicate Orin path: {name}")
    if "__pycache__" in parts or name.endswith((".pyc", ".pyo")):
        raise ValueError(f"Cache file in Orin package: {name}")
    orin[name] = (data, mode)


def add_tracked(paths):
    for path, (mode, blob) in sorted(git_files(paths).items()):
        executable = mode == "100755" or path.endswith(".sh")
        add_orin(path, git_blob(blob), 0o100755 if executable else 0o100644)


add_orin("README.md", (scripts / "orin-nx-README.md").read_bytes().replace(b"\r\n", b"\n"), 0o100644)
add_tracked(["eagle_eye"])
add_tracked([
    "submission/src/participant/pingpang/participant",
    "archive/preliminary/participant/pingpang/core",
    "archive/preliminary/analysis/precision_plan/pingpang_training_split.json",
    "experiments/nano_baseline/training_split.json",
    "tools/pp_eval.py",
    "docs/defense/README.md",
])

with zipfile.ZipFile(source) as original:
    for name, expected in model_hashes.items():
        data = original.read("participant/pingpang/participant/weights/" + name)
        if sha256(data) != expected:
            raise ValueError(f"Unexpected model: {name}")
        add_orin("models/" + name, data, 0o100644)

for name, expected in pose_hashes.items():
    data = (joint / "orin/pose-split" / name).read_bytes()
    if sha256(data) != expected:
        raise ValueError(f"Unexpected pose split file: {name}")
    add_orin("models/pose-split/" + name, data, 0o100644)

model_manifest = "".join(
    f"{sha256(orin[name][0])}  {name[len('models/'):]}\n"
    for name in sorted(orin) if name.startswith("models/")
)
add_orin("models/SHA256SUMS", model_manifest.encode(), 0o100644)
orin_manifest = "".join(f"{sha256(orin[name][0])}  {name}\n" for name in sorted(orin))
add_orin("SHA256SUMS", orin_manifest.encode(), 0o100644)

entries = {}
for name, path in extras.items():
    data = path.read_bytes()
    if not name.startswith("docs/"):
        data = data.replace(b"\r\n", b"\n")
    entries[prefix + name] = (data, 0o100755 if name.endswith(".sh") else 0o100644)
for name, (data, mode) in orin.items():
    entries[prefix + "orin-nx/" + name] = (data, mode)

with zipfile.ZipFile(source) as original, zipfile.ZipFile(target, "w") as out:
    written = set()

    def write(name, data, mode):
        if name in written:
            raise ValueError(f"Duplicate zip entry: {name}")
        written.add(name)
        info = zipfile.ZipInfo(name, (2026, 12, 15, 0, 0, 0))
        info.create_system = 3
        info.external_attr = mode << 16
        out.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)

    for name, (data, mode) in entries.items():
        write(name, data, mode)
    for entry in original.infolist():
        write(prefix + entry.filename, original.read(entry), entry.external_attr >> 16)

with zipfile.ZipFile(target) as package, zipfile.ZipFile(source) as original:
    if package.testzip() or len(package.namelist()) != len(entries) + 80:
        raise ValueError("Invalid bundle")
    for entry in original.infolist():
        new = package.getinfo(prefix + entry.filename)
        if package.read(new) != original.read(entry) or new.external_attr != entry.external_attr:
            raise ValueError(entry.filename)
    for name, (data, mode) in entries.items():
        new = package.getinfo(name)
        if package.read(new) != data or new.external_attr != mode << 16:
            raise ValueError(name)
    orin_names = {n for n in package.namelist() if n.startswith(prefix + "orin-nx/")}
    manifest_name = prefix + "orin-nx/SHA256SUMS"
    expected = {}
    for row in package.read(manifest_name).decode("utf-8").splitlines():
        digest, name = row.split("  ", 1)
        expected[prefix + "orin-nx/" + name] = digest
    actual = {n: sha256(package.read(n)) for n in orin_names if n != manifest_name}
    if expected != actual:
        raise ValueError("Invalid Orin NX manifest")
    if any(n.endswith(".sh") and not (package.getinfo(n).external_attr >> 16 & 0o111) for n in orin_names):
        raise ValueError("Missing execute bit on Orin NX shell script")
    total_entries = len(package.namelist())

print(target, target.stat().st_size, sha256(target.read_bytes()))
print(len(orin), "Orin NX files,", total_entries, "total entries")
