"""Draw time-based annotations and map timeline positions to video frames."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


TIMELINE_MARGIN = 16
TIMELINE_HEIGHT = 72
PILOT_HEIGHT = 52
FONT_PATH = Path("C:/Windows/Fonts/segoeui.ttf")
ANNOTATION_FONT = ImageFont.truetype(str(FONT_PATH), 24) if FONT_PATH.is_file() else ImageFont.load_default(size=24)
TIMING_FONT = ImageFont.truetype(str(FONT_PATH), 18) if FONT_PATH.is_file() else ImageFont.load_default(size=18)
DETAIL_FONT = ImageFont.truetype(str(FONT_PATH), 12) if FONT_PATH.is_file() else ImageFont.load_default(size=12)
DETAIL_SECONDS = 6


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


def detailRange(frameIndex, fps, frameCount):
    span = min(round(DETAIL_SECONDS * fps), frameCount - 1)
    start = max(0, min(frameIndex - span // 2, frameCount - 1 - span))
    return start, start + span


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


def drawContinuousTimeline(width, segments, frameIndex, zoomRange):
    first, last = zoomRange
    left, right = TIMELINE_MARGIN, width - 1 - TIMELINE_MARGIN
    span = max(1, last - first)

    def trackX(frame):
        return left + round(max(0, min(1, (frame - first) / span)) * (right - left))

    panel = Image.new("RGB", (width, PILOT_HEIGHT), (32, 32, 32))
    draw = ImageDraw.Draw(panel)
    current = "Unknown"
    names = {"background": "No viseme", "unknown": "Tracking unavailable"}
    for i, segment in enumerate(segments):
        a, b = segment["start"], segment["end"]
        if b <= first or a > last:
            continue
        label = segment["viseme"]
        active = a <= frameIndex < b
        if active:
            current = names.get(label, label)
        x, stop = trackX(a), max(trackX(a), trackX(b) - 1)
        if label == "background":
            fill, ink = (62, 70, 77), (218, 223, 228)
        elif label == "unknown":
            fill, ink = (113, 81, 101), (255, 237, 247)
        else:
            green = (117, 204, 169) if i % 2 else (97, 181, 154)
            fill, ink = ((246, 202, 115) if active else green), (24, 24, 24)
        draw.rectangle((x, 29, stop, 47), fill=fill)
        text = names.get(label, label)
        if draw.textlength(text, font=DETAIL_FONT) + 6 <= stop - x:
            draw.text((x + 3, 30), text, font=DETAIL_FONT, fill=ink)
    draw.text((left, 3), f"Continuous (experimental)  |  {current}",
              font=TIMING_FONT, fill=(230, 230, 230))
    playhead = trackX(frameIndex)
    draw.line((playhead, 25, playhead, 50), fill=(255, 255, 255), width=2)
    return np.asarray(panel)[:, :, ::-1]
