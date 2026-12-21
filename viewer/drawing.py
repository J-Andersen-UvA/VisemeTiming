"""Render video, landmark overlays and mouth previews and assemble the display."""

import cv2
import numpy as np

from shared.config import HAND_SPEED_THRESHOLD, SOURCE_SIZE
from .hand_speed import drawPalms, speedPanel
from .timeline import drawAnnotation, drawContinuousTimeline, drawPilotTimeline, drawTimeline


OUTER_LIPS = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    375, 321, 405, 314, 17, 84, 181, 91, 146,
]
INNER_LIPS = [
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
    324, 318, 402, 317, 14, 87, 178, 88, 95,
]


LIP_IDS = sorted(set(OUTER_LIPS) | set(INNER_LIPS))
POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
)
HAND_CONNECTIONS = tuple(
    edge
    for chain in ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12),
                  (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (0, 17))
    for edge in zip(chain, chain[1:])
)


def drawLandmarks(display, landmarks, color, radius, connections=(), excluded=()):
    xy = landmarks[:, :2]
    valid = np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1) & (xy < 1).all(axis=1)
    valid &= (xy != 0).any(axis=1)
    if landmarks.shape[1] == 4:
        valid &= landmarks[:, 3] > 0.5
    valid[list(excluded)] = False

    height, width = display.shape[:2]
    points = np.zeros_like(xy, dtype=np.int32)
    points[valid] = (xy[valid] * (width, height)).astype(np.int32)
    for start, end in connections:
        if valid[start] and valid[end]:
            cv2.line(display, tuple(points[start]), tuple(points[end]), color, 1, cv2.LINE_AA)
    for point in points[valid]:
        cv2.circle(display, tuple(point), radius, color, -1, cv2.LINE_AA)


def renderFrame(crop, box, face, pose, hands, showOverlay):
    width, height = SOURCE_SIZE
    display = np.full((height, width, 3), 24, dtype=np.uint8)
    if box is not None:
        left, top, right, bottom = box
        restored = cv2.resize(crop, (right - left, bottom - top))
        if restored.ndim == 2:
            restored = cv2.cvtColor(restored, cv2.COLOR_GRAY2BGR)
        display[top:bottom, left:right] = restored

    drawTracks(display, face, pose, hands, showOverlay)
    return display


def drawTracks(display, face, pose, hands, showOverlay):
    drawLandmarks(display, pose, (110, 230, 110), 3, POSE_CONNECTIONS)
    drawLandmarks(display, hands[0], (255, 170, 80), 2, HAND_CONNECTIONS)
    drawLandmarks(display, hands[1], (100, 120, 255), 2, HAND_CONNECTIONS)
    drawFace(display, face, showOverlay)


def drawFace(display, face, showOverlay):
    drawLandmarks(display, face, (175, 175, 175), 1, excluded=LIP_IDS)
    if showOverlay:
        for indices, color in ((OUTER_LIPS, (0, 255, 0)), (INNER_LIPS, (0, 220, 255))):
            edges = tuple((index, (index + 1) % len(indices)) for index in range(len(indices)))
            drawLandmarks(display, face[indices], color, 2, edges)


def renderColourFrame(frame, face, pose, hands, showOverlay, motion, index, threshold):
    width, height = SOURCE_SIZE
    frameHeight, frameWidth = frame.shape[:2]
    left, top = (width - frameWidth) // 2, (height - frameHeight) // 2
    display = np.full((height, width, 3), 24, dtype=np.uint8)
    region = display[top:top + frameHeight, left:left + frameWidth]
    region[:] = frame
    if motion is None:
        drawTracks(region, face, pose, hands, showOverlay)
    else:
        drawFace(region, face, showOverlay)
        drawPalms(region, motion, index, threshold)
    return display


def addMouthPreview(display, crop):
    size = 192
    left = display.shape[1] - size - 16
    top = 106
    height, width = crop.shape[:2]
    scale = size / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    preview = cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC)
    if preview.ndim == 2:
        preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(display, (left - 1, top - 1), (left + size, top + size), (108, 108, 108), 1)
    display[top:top + size, left:left + size] = 24
    x = left + (size - w) // 2
    y = top + (size - h) // 2
    display[y:y + h, x:x + w] = preview


def drawPlayback(clip, index, zoomRange, showOverlay, threshold=HAND_SPEED_THRESHOLD):
    frame = clip.frames[index]
    tracks = clip.face[index], clip.pose[index], clip.hands[index]
    if clip.colour:
        display = renderColourFrame(frame, *tracks, showOverlay, clip.motion, index, threshold)
    else:
        display = renderFrame(frame, clip.boxes[index], *tracks, showOverlay)
    if clip.previews[index] is not None:
        addMouthPreview(display, clip.previews[index])
    drawAnnotation(display, clip.annotations, index * 1000 / clip.fps)
    width = display.shape[1]
    fullRange = (0, len(clip.frames) - 1)
    panels = [
        display,
        drawTimeline(width, clip.annotations, index, clip.fps, fullRange, zoomRange),
        drawTimeline(width, clip.annotations, index, clip.fps, zoomRange),
    ]
    for heading, rows in clip.lanes:
        if heading == "Continuous":
            panels.append(drawContinuousTimeline(width, rows, index, zoomRange))
        else:
            panels.append(drawPilotTimeline(width, rows, index, zoomRange, heading))
    if clip.motion is not None:
        for side in range(2):
            panels.append(speedPanel(width, clip.motion, side, index, zoomRange, threshold))
    return np.vstack(panels)
