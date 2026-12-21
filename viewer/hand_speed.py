"""Hand markers and two speed graphs synchronized with the detail timeline."""

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .timeline import TIMELINE_MARGIN, TIMING_FONT, DETAIL_FONT


HEIGHT = 88
RED = (255, 83, 87)
GREEN = (40, 225, 141)
HIGHLIGHT = (12, 72, 81)


def colour(speed, threshold):
    if not np.isfinite(speed):
        return (174, 178, 181)
    return GREEN if speed > threshold else RED


def drawPalms(region, motion, index, threshold):
    height, width = region.shape[:2]
    for side, (x, y) in enumerate(motion.centres[index]):
        if not (0 <= x < 1 and 0 <= y < 1):
            continue
        point = round(x * (width - 1)), round(y * (height - 1))
        fill = colour(motion.speeds[index, side], threshold)
        cv2.circle(region, point, 12, (26, 26, 26), -1, cv2.LINE_AA)
        cv2.circle(region, point, 10, fill[::-1], -1, cv2.LINE_AA)
        cv2.putText(region, "LR"[side], (point[0] - 4, point[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, .38, (18, 18, 18), 1, cv2.LINE_AA)


def speedPanel(width, motion, side, index, zoomRange, threshold):
    first, last = zoomRange
    left, right = TIMELINE_MARGIN, width - TIMELINE_MARGIN - 1
    top, bottom = 25, HEIGHT - 5
    middle = (top + bottom) // 2
    # Keep the threshold centered. Both hands use the same two linear ranges.
    ceiling = max(2 * threshold, np.ceil(motion.peak * 2) / 2)
    speeds = motion.speeds[first:last + 1, side]
    x = np.linspace(left, right, len(speeds))
    y = np.where(speeds > threshold,
                 middle - (speeds - threshold) / (ceiling - threshold) * (middle - top),
                 bottom - speeds / threshold * (bottom - middle))
    image = Image.new("RGB", (width, HEIGHT), (32, 32, 32))
    draw = ImageDraw.Draw(image)
    draw.rectangle((left, top, right, bottom), fill=(20, 23, 26))
    draw.text((left, 1), ("Left hand", "Right hand")[side], font=TIMING_FONT, fill=(230, 230, 230))
    current = speeds[index - first]
    status = "Tracking unavailable"
    if np.isfinite(current):
        status = f"{current:.2f} shoulder widths/s"
        if current > threshold:
            status += "   •   Above threshold"
    draw.text((left + 110, 1), status, font=TIMING_FONT, fill=colour(current, threshold))
    draw.text((right, 6), f"Threshold  {threshold:.2f}     /     Scale  0 – {ceiling:.2f}",
              anchor="ra", font=DETAIL_FONT, fill=(197, 200, 202))

    # Interpolate crossings so the highlight and trace change at the same time.
    runs = []
    valid = np.isfinite(speeds)
    active = speeds > threshold
    edges = np.flatnonzero(np.r_[True, (active[1:] != active[:-1]) | (valid[1:] != valid[:-1]), True])
    for a, b in zip(edges, edges[1:]):
        if not valid[a]:
            continue
        points = list(zip(x[a:b], y[a:b]))
        for i, j in ((a - 1, a), (b - 1, b)):
            if 0 <= i and j < len(speeds) and valid[i] and valid[j]:
                t = (threshold - speeds[i]) / (speeds[j] - speeds[i])
                crossing = (x[i] + t * (x[j] - x[i]), middle)
                if j == a:
                    points.insert(0, crossing)
                else:
                    points.append(crossing)
        if active[a]:
            draw.rectangle((points[0][0], top, points[-1][0], bottom), fill=HIGHLIGHT)
        runs.append((points, GREEN if active[a] else RED))

    draw.line((left, middle, right, middle), fill=(211, 51, 56), width=2)
    panel = np.asarray(image)[:, :, ::-1].copy()
    for points, fill in runs:
        coords = np.rint(points).astype(np.int32)
        if len(points) == 1:
            cv2.circle(panel, tuple(coords[0]), 1, fill[::-1], -1, cv2.LINE_AA)
        else:
            cv2.polylines(panel, [coords], False, fill[::-1], 2, cv2.LINE_AA)
    cursor = round(x[index - first])
    cv2.line(panel, (cursor, top - 2), (cursor, bottom + 2), (240, 240, 240), 2)
    if np.isfinite(current):
        point = (cursor, round(y[index - first]))
        cv2.circle(panel, point, 5, (245, 245, 245), -1, cv2.LINE_AA)
        cv2.circle(panel, point, 3, colour(current, threshold)[::-1], -1, cv2.LINE_AA)
    return panel
