"""Validate an extracted /participant tree or the corresponding ZIP, including unexpected files."""
import argparse
import hashlib
from pathlib import Path
import stat
import zipfile


def verify(path, manifest):
    expected = {}
    for row in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = row.split("  ", 1)
        if name in expected:
            raise ValueError(f"Duplicate manifest entry: {name}")
        expected[name] = digest

    actual = {}
    def check(name, data, mode):
        if name in actual or not stat.S_ISREG(mode):
            raise ValueError(f"Duplicate or non-regular file: {name}")
        if name.endswith(".sh") and not mode & 0o111:
            raise ValueError(f"Missing execute bit: {name}")
        actual[name] = hashlib.sha256(data).hexdigest()

    if path.is_file():
        with zipfile.ZipFile(path) as z:
            for entry in z.infolist():
                check(entry.filename, z.read(entry), entry.external_attr >> 16)
    else:
        if path.is_symlink() or not path.is_dir():
            raise ValueError("Expected a real participant directory or a ZIP")
        for p in path.rglob("*"):
            if p.is_symlink():
                raise ValueError(f"Unexpected symlink: {p}")
            if not p.is_dir():
                check("participant/" + p.relative_to(path).as_posix(), p.read_bytes(), p.stat().st_mode)
    if expected != actual:
        raise ValueError({"missing": sorted(expected.keys() - actual.keys()),
                          "extra": sorted(actual.keys() - expected.keys()),
                          "changed": sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])})
    print(f"OK: {len(actual)} files, {sum(n.endswith('.onnx') for n in actual)} ONNX models")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("participant_or_zip", type=Path)
    ap.add_argument("manifest", type=Path)
    args = ap.parse_args()
    verify(args.participant_or_zip, args.manifest)
