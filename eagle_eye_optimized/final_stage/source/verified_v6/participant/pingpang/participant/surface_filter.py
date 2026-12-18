"""Conservatively reject bounce candidates well outside a visible table surface."""
import cv2
import numpy as np



def find_surface(frame_rgb, box):
    frame_h, frame_w = frame_rgb.shape[:2]
    x0, y0, x1, y1 = map(int, box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(frame_w, x1), min(frame_h, y1)
    crop_w, crop_h = x1 - x0, y1 - y0
    if crop_w < 100 or crop_h < 45:
        return None
    small_w = min(384, crop_w)
    small_h = max(20, round(crop_h * small_w / crop_w))
    reduced = cv2.resize(frame_rgb[y0:y1, x0:x1], (small_w, small_h), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(reduced, cv2.COLOR_RGB2HSV)
    hue, sat, value = (hsv[:, :, i] for i in range(3))
    saturated = (sat >= 55) & (value >= 40)
    central = (slice(small_h // 4, small_h - small_h // 4), slice(small_w // 4, small_w - small_w // 4))
    dominant = np.bincount(hue[central][saturated[central]], minlength=180)
    # A narrow hue band is common for the blue, green, and purple playing surfaces.
    neighborhood = sum(np.roll(dominant, shift) for shift in range(-10, 11))
    peak = int(np.argmax(neighborhood[25:161])) + 25
    if neighborhood[peak] < .42 * hue[central].size:
        return None
    hue_delta = np.abs(hue.astype(np.int16) - peak)
    mask = ((hue_delta <= 12) & saturated).astype(np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(largest)
    area = cv2.contourArea(hull)
    _, _, contour_w, contour_h = cv2.boundingRect(hull)
    if (area < .48 * small_w * small_h or cv2.contourArea(largest) < .75 * area or
            contour_w < .82 * small_w or contour_h < .70 * small_h):
        return None
    hull = cv2.approxPolyDP(hull, .009 * cv2.arcLength(hull, True), True).astype(np.float32)
    if len(hull) < 3:
        return None
    hull[:, :, 0] = hull[:, :, 0] * crop_w / small_w + x0
    hull[:, :, 1] = hull[:, :, 1] * crop_h / small_h + y0
    return hull


def on_visible_surface(event, surfaces, width):
    nearby = [(frame, hull) for frame, hull in surfaces if abs(event.frame_id - frame) <= 18]
    # Require corroboration across observed frames. A missing or uncertain mask leaves the baseline decision intact.
    if len(nearby) < 2:
        return True
    margin = 50 * width / 1920
    return any(cv2.pointPolygonTest(hull, (event.x, event.y), True) >= -margin for _, hull in nearby)
