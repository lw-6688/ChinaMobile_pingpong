"""Diagnostic capture of every-frame appearance; never used in the submission."""
from pathlib import Path
import numpy as np
from .sequence_solution import Solution as Sequence

class Solution(Sequence):
    def prepare(self,context):
        super().prepare(context)
        self.output=Path(context.output_dir);self.index=0
    def finish_video(self,meta):
        np.savez_compressed(self.output/f'visual_capture_{self.index:02d}.npz',
            frames=np.concatenate(self.frames),dets=np.concatenate(self.boxes),
            embeddings=np.concatenate(self.appearance),non_game_probability=np.array(self.probability),
            video_id=np.array(meta.video_id))
        self.index+=1
        return super().finish_video(meta)
