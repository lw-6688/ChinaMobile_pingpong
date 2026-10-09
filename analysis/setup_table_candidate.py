from pathlib import Path
import remote_access as r
ROOT=Path(__file__).resolve().parent
client=r.connect()
try:
    with client.open_sftp() as s:
        r.upload(s,ROOT/'table_locator.py','/participant/codex_pp_table/table_locator.py')
        r.upload(s,ROOT/'basketball_candidates/gate_buffered/player_detector.py','/participant/codex_pp_table/table_box_decoder.py')
    code=r.execute(client,"""/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import shutil
base=Path('/participant/pingpang/participant');dst=Path('/participant/codex_pp_table');dst.mkdir(exist_ok=True)
for p in base.glob('*.py'):shutil.copy2(p,dst/p.name)
(dst/'weights').mkdir(exist_ok=True);(dst/'configs').mkdir(exist_ok=True)
for p in (base/'weights').iterdir():
    if p.is_file():shutil.copy2(p,dst/'weights'/p.name)
source=(dst/'solution.py').read_text(encoding='utf-8')
source=source.replace('from .runtime import BufferedTrtInfer','from .runtime import BufferedTrtInfer\\nfrom .table_locator import TableLocator\\nimport json')
source=source.replace('self.trajectory = []','self.trajectory = []\\n        self.table_boxes = []')
source=source.replace('context.info["runtime"] = "persistent_buffers"',
    'context.info["runtime"] = "persistent_buffers"\\n        self.table = TableLocator(Path(__file__).resolve().parent / "weights" / "table.onnx")\\n        self.table_margin = float(json.loads((Path(__file__).resolve().parent / "configs" / "table.json").read_text())["normalized_edge_margin"])\\n        context.info["table_filter"] = True')
source=source.replace('d = self.detector.detect(frame_rgb,',
    'if frame_meta["frame_id"] % 15 == 0:\\n            box = self.table.locate(frame_rgb)\\n            self.table_boxes.append((frame_meta["frame_id"], box, frame_meta["width"], frame_meta["height"]))\\n        d = self.detector.detect(frame_rgb,')
source=source.replace('return [Landing(frame_id=f, x=x, y=y) for f, x, y in detect_events(self.trajectory)]',
'''events = detect_events(self.trajectory)
        result = []
        for f, x, y in events:
            valid = [item for item in self.table_boxes if item[1] is not None]
            if valid:
                _, box, w, h = min(valid, key=lambda item: abs(item[0]-f))
                margin_x, margin_y = max(50., self.table_margin*w), max(50., self.table_margin*h)
                if not (box[0]-margin_x <= x <= box[2]+margin_x and box[1]-margin_y <= y <= box[3]+margin_y):
                    continue
            result.append(Landing(frame_id=f, x=x, y=y))
        return result''')
(dst/'solution.py').write_text(source,encoding='utf-8')
print('TABLE_FILTER_CANDIDATE_SOURCE_READY')
PY""",60)
    assert code==0
finally:client.close()
