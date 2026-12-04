"""Maintain conservative occlusion support when the playing surface has no color silhouette."""
from .paddle_rejection import consistency


def interior_support(frame, x, y, table_boxes, surfaces, width):
    polygons = [hull for f,hull in surfaces if abs(f-frame) <= 22]
    if len(polygons) >= 2:
        return False
    nearby = sorted((entry for entry in table_boxes if entry[1] is not None and abs(entry[0]-frame)<=22),
                    key=lambda entry:abs(entry[0]-frame))
    if len(nearby) < 2 or abs(nearby[0][0]-frame) > 10:
        return False
    a,b = nearby[0][1],nearby[1][1]
    if consistency(a,b) < .88:
        return False
    margin = 22 * width / 1920
    return all(x0+margin <= x <= x1-margin and y0+margin <= y <= y1-margin for x0,y0,x1,y1 in (a,b))
