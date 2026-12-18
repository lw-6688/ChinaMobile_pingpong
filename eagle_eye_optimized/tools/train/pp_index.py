#!/usr/bin/env python3
"""扫描 pp_train_data 的 annotations/*.json -> 训练索引 train_index.jsonl

每个 clip 一行：
  {"video_id","video","ann","n_frames","W","H"}
  video/ann 均为相对 --data 根的路径（正斜杠）。

用法：
    python3 pp_index.py --data /path/to/pp_train_data --out train_index.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="构建乒乓球训练索引")
    ap.add_argument("--data", required=True, help="pp_train_data 根目录")
    ap.add_argument("--out", default="train_index.jsonl")
    a = ap.parse_args()

    root = Path(a.data)
    ann_dir = root / "annotations"
    assert ann_dir.is_dir(), f"找不到 {ann_dir}"

    clips = []
    for jf in sorted(ann_dir.rglob("*.json")):
        try:
            doc = json.loads(jf.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"跳过损坏标注 {jf}: {e}")
            continue
        vp = doc.get("video_path") or ""
        video_abs = root / vp
        if not video_abs.exists():
            print(f"警告：视频缺失 {video_abs}")
        clips.append({
            "video_id": doc["video_id"],
            "video": vp,
            "ann": str(jf.relative_to(root)).replace("\\", "/"),
            "n_frames": int(doc["num_frames"]),
            "W": int(doc["frame_width"]),
            "H": int(doc["frame_height"]),
        })

    out = Path(a.out)
    with out.open("w", encoding="utf-8") as f:
        for c in clips:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"共 {len(clips)} 个 clip -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
