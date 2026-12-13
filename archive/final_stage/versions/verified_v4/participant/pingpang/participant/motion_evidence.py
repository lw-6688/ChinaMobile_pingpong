"""Restrict partial-track contact recovery to local departures from the background."""
import cv2
import numpy as np


MAP_WIDTH, MAP_HEIGHT = 96, 54


class MotionEvidence:
    def __init__(self):
        self.previous = None
        self.transitions = {}

    def observe(self, frame, frame_id):
        small_rgb = cv2.resize(frame, (MAP_WIDTH,MAP_HEIGHT), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
        if self.previous is not None:
            delta = cv2.absdiff(gray,self.previous)
            changed = delta > 27
            self.transitions[frame_id] = np.packbits(changed), float(changed.mean())
        self.previous = gray

    def local_change(self, frame, x, y, width, height):
        cx = round(x * MAP_WIDTH / width)
        cy = round(y * MAP_HEIGHT / height)
        for i in range(frame-3, frame+5):
            change = self.transitions.get(i)
            if change is None:
                continue
            compressed, global_fraction = change
            if global_fraction > .29:
                continue
            points = np.unpackbits(compressed).reshape(MAP_HEIGHT,MAP_WIDTH)
            area = points[max(0,cy-4):cy+5, max(0,cx-5):cx+6]
            if area.size and area.mean() >= max(.34, global_fraction + .24):
                return True
        return False
