"""Extend a tabletop silhouette to a clip boundary when it is corroborated."""
import cv2



def on_stable_surface(event, surfaces, width):
    nearby = sorted(((abs(frame-event.frame_id), hull) for frame,hull in surfaces
                     if abs(frame-event.frame_id) <= 30), key=lambda pair: pair[0])
    if len(nearby) < 2 or nearby[0][0] > 15:
        return True
    anchor = nearby[0][1]
    anchor_area = cv2.contourArea(anchor)
    margin = 50 * width / 1920
    point = (event.x, event.y)
    if cv2.pointPolygonTest(anchor, point, True) >= -margin:
        return True
    corroborated = False
    for _, hull in nearby[1:]:
        area, _ = cv2.intersectConvexConvex(anchor, hull)
        union = anchor_area + cv2.contourArea(hull) - area
        if union <= 0 or area < .80 * union:
            continue
        corroborated = True
        if cv2.pointPolygonTest(hull, point, True) >= -margin:
            return True
    return not corroborated
