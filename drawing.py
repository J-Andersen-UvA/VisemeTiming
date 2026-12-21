"""Draw the video, tracking overlays, mouth preview and synchronized timelines."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import SOURCE_SIZE


TIMELINE_MARGIN = 16
TIMELINE_HEIGHT = 72
PILOT_HEIGHT = 52
FONT_PATH = Path("C:/Windows/Fonts/segoeui.ttf")
ANNOTATION_FONT = ImageFont.truetype(str(FONT_PATH), 24) if FONT_PATH.is_file() else ImageFont.load_default(size=24)
TIMING_FONT = ImageFont.truetype(str(FONT_PATH), 18) if FONT_PATH.is_file() else ImageFont.load_default(size=18)
DETAIL_FONT = ImageFont.truetype(str(FONT_PATH), 12) if FONT_PATH.is_file() else ImageFont.load_default(size=12)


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


def annotationAtTime(annotations, timeMs):
    for annotation in annotations:
        if annotation.startMs <= timeMs < annotation.endMs:
            return "Active", annotation
        if timeMs < annotation.startMs:
            return "Next", annotation
    return "Last", annotations[-1]


def drawAnnotation(display, annotations, timeMs):
    state, annotation = annotationAtTime(annotations, timeMs)
    left, top = 14, 14
    width, height = display.shape[1] - left * 2, 78
    panel = Image.new("RGB", (width, height), (32, 32, 32))
    draw = ImageDraw.Draw(panel)
    color = (119, 239, 157) if state == "Active" else (222, 222, 222)
    title = f"{state}  {annotation.text}  [{annotation.mouthType}]"
    draw.text((12, 4), title, font=ANNOTATION_FONT, fill=color)
    interval = f"{annotation.startMs / 1000:.3f} s to {annotation.endMs / 1000:.3f} s"
    draw.text((12, 39), f"{interval}   |   Video {timeMs / 1000:.3f} s",
              font=TIMING_FONT, fill=(230, 230, 230))
    if state == "Active":
        progress = (timeMs - annotation.startMs) / (annotation.endMs - annotation.startMs)
        draw.rectangle((0, height - 4, round((width - 1) * progress), height - 1), fill=color)
    display[top:top + height, left:left + width] = np.asarray(panel)[:, :, ::-1]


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
    drawLandmarks(display, face, (175, 175, 175), 1, excluded=LIP_IDS)
    if showOverlay:
        for indices, color in ((OUTER_LIPS, (0, 255, 0)), (INNER_LIPS, (0, 220, 255))):
            edges = tuple((index, (index + 1) % len(indices)) for index in range(len(indices)))
            drawLandmarks(display, face[indices], color, 2, edges)


def renderColourFrame(frame, face, pose, hands, showOverlay):
    width, height = SOURCE_SIZE
    frameHeight, frameWidth = frame.shape[:2]
    left, top = (width - frameWidth) // 2, (height - frameHeight) // 2
    display = np.full((height, width, 3), 24, dtype=np.uint8)
    region = display[top:top + frameHeight, left:left + frameWidth]
    region[:] = frame
    drawTracks(region, face, pose, hands, showOverlay)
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


def timelineFrame(x, width, frameRange):
    fraction = (x - TIMELINE_MARGIN) / (width - 1 - 2 * TIMELINE_MARGIN)
    start, end = frameRange
    return start + round(max(0, min(1, fraction)) * (end - start))


def drawTimeline(width, annotations, frameIndex, fps, frameRange, zoomRange=None):
    left = TIMELINE_MARGIN
    right = width - 1 - TIMELINE_MARGIN
    firstFrame, lastFrame = frameRange
    span = max(1, lastFrame - firstFrame)

    def trackX(frame):
        fraction = (frame - firstFrame) / span
        return left + round(max(0, min(1, fraction)) * (right - left))

    panel = Image.new("RGB", (width, TIMELINE_HEIGHT), (32, 32, 32))
    draw = ImageDraw.Draw(panel)
    draw.rectangle((left, 32, right, 47), fill=(64, 64, 64))
    if zoomRange is not None:
        draw.rectangle((trackX(zoomRange[0]), 30, trackX(zoomRange[1]), 49), fill=(91, 91, 91))

    timeMs = frameIndex * 1000 / fps
    upcoming = next((annotation for annotation in annotations if annotation.startMs > timeMs), None)
    for annotation in annotations:
        start = annotation.startMs * fps / 1000
        if start > lastFrame:
            break
        end = annotation.endMs * fps / 1000
        if end <= firstFrame:
            continue
        if annotation is upcoming:
            color = (240, 191, 103)
        elif annotation.startMs <= timeMs < annotation.endMs:
            color = (119, 239, 157)
        else:
            color = (117, 153, 183)
        x = trackX(start)
        xEnd = min(right, max(x + 2, trackX(end)))
        draw.rectangle((x, 32, xEnd, 47), fill=color)
        if zoomRange is None and xEnd - x >= 18:
            labelWidth = draw.textlength(annotation.text, font=DETAIL_FONT)
            if labelWidth + 6 <= xEnd - x:
                draw.text((x + 3, 32), annotation.text, font=DETAIL_FONT, fill=(24, 24, 24))

    if zoomRange is None:
        draw.text((left, 4), "Detail", font=TIMING_FONT, fill=(230, 230, 230))
    elif upcoming is not None:
        text = f"Next  {upcoming.text}  [{upcoming.mouthType}]  at {upcoming.startMs / 1000:.3f} s"
        draw.text((left, 4), text, font=TIMING_FONT, fill=(240, 191, 103))
    else:
        draw.text((left, 4), "Full recording", font=TIMING_FONT, fill=(230, 230, 230))

    playhead = trackX(frameIndex)
    draw.line((playhead, 27, playhead, 52), fill=(255, 255, 255), width=2)
    draw.text((left, 51), f"{firstFrame / fps:.3f} s", font=TIMING_FONT, fill=(200, 200, 200))
    draw.text((right, 51), f"{lastFrame / fps:.3f} s", anchor="ra", font=TIMING_FONT, fill=(200, 200, 200))
    return np.asarray(panel)[:, :, ::-1]


def drawPilotTimeline(width, rows, frameIndex, zoomRange, heading="Estimated visemes"):
    firstFrame, lastFrame = zoomRange
    left = TIMELINE_MARGIN
    right = width - 1 - TIMELINE_MARGIN
    span = max(1, lastFrame - firstFrame)

    def trackX(frame):
        fraction = (frame - firstFrame) / span
        return left + round(np.clip(fraction, 0, 1) * (right - left))

    panel = Image.new("RGB", (width, PILOT_HEIGHT), (32, 32, 32))
    draw = ImageDraw.Draw(panel)
    draw.rectangle((left, 29, right, 47), fill=(64, 64, 64))
    selected = None
    for row in rows:
        if row["elanStart"] <= frameIndex < row["elanEnd"]:
            selected = row
        for segment in row["segments"]:
            if segment.get("skipped") or segment["end"] <= firstFrame or segment["start"] > lastFrame:
                continue
            start = trackX(segment["start"])
            end = min(right, max(start, trackX(segment["end"]) - 1))
            weak = segment["weakCue"] or segment["trackedFraction"] < .75
            color = (157, 145, 174) if weak else (112, 199, 222)
            if segment["start"] <= frameIndex < segment["end"]:
                color = (246, 202, 115)
            draw.rectangle((start, 29, end, 47), fill=color)
            label = segment["viseme"]
            if draw.textlength(label, font=DETAIL_FONT) + 6 <= end - start:
                draw.text((start + 3, 30), label, font=DETAIL_FONT, fill=(24, 24, 24))

    title = heading
    if selected is not None:
        segments = selected["segments"]
        symbols = " ".join(
            f"({segment['phoneme']})" if segment.get("skipped") else segment["viseme"]
            for segment in segments
        )
        title = f"{title}  |  {selected['text']}  |  {symbols or 'No alignment'}"
    draw.text((left, 3), title, font=TIMING_FONT, fill=(230, 230, 230))
    playhead = trackX(frameIndex)
    draw.line((playhead, 25, playhead, 50), fill=(255, 255, 255), width=2)
    return np.asarray(panel)[:, :, ::-1]


def drawPlayback(clip, index, zoomRange, showOverlay):
    frame = clip.frames[index]
    tracks = clip.face[index], clip.pose[index], clip.hands[index]
    if clip.colour:
        display = renderColourFrame(frame, *tracks, showOverlay)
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
        panels.append(drawPilotTimeline(width, rows, index, zoomRange, heading))
    return np.vstack(panels)
