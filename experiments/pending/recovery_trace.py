import json
from pathlib import Path

from .solution import Solution as Current


class Solution(Current):
    def prepare(self, context):
        super().prepare(context)
        self.path = Path(context.output_dir) / 'evidence'
        self.path.mkdir(exist_ok=True)

    def finish_video(self, video_meta):
        result = super().finish_video(video_meta)
        data = {
            'track': [[int(f),float(x),float(y),float(conf)] for f,x,y,conf in self.trajectory],
            'surfaces': [[int(f),hull.tolist()] for f,hull in self.surfaces],
            'boxes': [[int(f),None if box is None else list(map(float,box)),int(w),int(h)]
                      for f,box,w,h in self.table_boxes],
            'predictions': [item.to_dict() for item in result],
        }
        self.path.joinpath(f'{video_meta.video_id}.json').write_text(json.dumps(data,allow_nan=False))
        return result
