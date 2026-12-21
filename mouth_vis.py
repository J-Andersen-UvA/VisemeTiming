import argparse
from bisect import bisect_left, bisect_right
from math import ceil
import json
from pathlib import Path
import random
from time import perf_counter
from typing import NamedTuple
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SETTINGS_FILE = Path.home() / ".mouth_vis_data_dir"
DEFAULT_DATA_DIR = Path.home() / "Downloads" / "CNGT_r4_public" / "CNGT_r4_public" / "Mouth_annotations" / "Galya_MediaPipe"


def sampleDir(folder, category):
    return folder / "by_annotation_count" / category if category else folder


def chooseDataDir(category=None):
    from tkinter import Tk, filedialog, messagebox

    root = Tk()
    root.withdraw()
    try:
        initial = next(path for path in (DATA_DIR, *DATA_DIR.parents, Path.home()) if path.is_dir())
        while True:
            choice = filedialog.askdirectory(parent=root, initialdir=str(initial), mustexist=True,
                                              title="Select a recordings folder or Galya_MediaPipe")
            if not choice:
                return None
            initial = Path(choice)
            if hasData(initial, category):
                try:
                    SETTINGS_FILE.write_text(choice, encoding="utf-8")
                except OSError as error:
                    messagebox.showwarning("Could not save folder", str(error), parent=root)
                return initial
            messagebox.showerror("Missing data folders",
                                 (f"Expected full_mouth_crops and mp_files in {sampleDir(initial, category)}."
                                  if category else "Select a folder containing aligned recordings or MediaPipe crops."),
                                 parent=root)
    finally:
        root.destroy()


def recordingFiles(alignment):
    # Copied datasets can still reference the original machine's absolute paths.
    try:
        data = json.loads(alignment.read_text(encoding="utf-8"))
        source = data["source"]
        directory = alignment.parent
        if directory.parent.name == "viseme_timing":
            directory = directory.parent.parent
        for key in ("video", "landmarks"):
            path = Path(source[key])
            local = directory / path.name
            source[key] = local if local.is_file() else alignment.parent / path
            if not source[key].is_file():
                return None
        if source["annotations"] and source["video"].stem in data["clips"]:
            return data
    except (OSError, ValueError, KeyError, TypeError):
        return None


def recordings(folder):
    for alignment in folder.rglob("alignment.json"):
        data = recordingFiles(alignment)
        if data:
            yield data


def hasData(folder, category):
    return hasCrops(folder, category) or (category is None and next(recordings(folder), None) is not None)


def hasCrops(folder, category):
    base = sampleDir(folder, category)
    return (base / "full_mouth_crops").is_dir() and (base / "mp_files").is_dir()


SOURCE_SIZE = (1280, 720)
TIMELINE_MARGIN = 16
TIMELINE_HEIGHT = 72
PILOT_HEIGHT = 52
PILOT_NAME = "viseme_alignment_pilot.json"
DATA_DIR = DEFAULT_DATA_DIR
if __name__ == "__main__":
    try:
        saved = Path(SETTINGS_FILE.read_text(encoding="utf-8").strip())
        if saved.is_absolute():
            DATA_DIR = saved
    except (OSError, UnicodeError):
        pass
ANNOTATIONS_DIR = DATA_DIR.parent
CROPS_DIR = DATA_DIR / "full_mouth_crops"
LANDMARKS_DIR = DATA_DIR / "mp_files"
PILOT_FILE = DATA_DIR / PILOT_NAME
DETAIL_SECONDS = 6
LEFT_KEYS = (2424832, 65361, 63234, 16777234)
RIGHT_KEYS = (2555904, 65363, 63235, 16777236)
WINDOW_NAME = "MediaPipe motion and mouth video"
FONT_PATH = Path("C:/Windows/Fonts/segoeui.ttf")
ANNOTATION_FONT = ImageFont.truetype(str(FONT_PATH), 24) if FONT_PATH.is_file() else ImageFont.load_default(size=24)
TIMING_FONT = ImageFont.truetype(str(FONT_PATH), 18) if FONT_PATH.is_file() else ImageFont.load_default(size=18)

CROP_LIPS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
]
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



def loadFrames(filePath):
    if filePath.suffix == ".npz":
        with np.load(filePath) as data:
            return data["frames"]
    return np.load(filePath, mmap_mode="r")


DETAIL_FONT = ImageFont.truetype(str(FONT_PATH), 12) if FONT_PATH.is_file() else ImageFont.load_default(size=12)


class MouthAnnotation(NamedTuple):
    startMs: int
    endMs: int
    text: str
    mouthType: str


def loadMouthAnnotations(clipStem):
    session, _, suffix = clipStem.partition("_")
    signer = suffix.partition("_")[0]
    elanPath = ANNOTATIONS_DIR / f"{session}.eaf"
    if not session or not signer or not elanPath.is_file():
        return []

    root = ET.parse(elanPath).getroot()
    times = {
        slot.attrib["TIME_SLOT_ID"]: int(slot.attrib["TIME_VALUE"])
        for slot in root.findall("./TIME_ORDER/TIME_SLOT")
        if "TIME_VALUE" in slot.attrib
    }
    types = {
        annotation.attrib["ANNOTATION_REF"]: (annotation.findtext("ANNOTATION_VALUE") or "").strip()
        for tier in root.findall("./TIER[@LINGUISTIC_TYPE_REF='mouth_type']")
        for annotation in tier.findall("./ANNOTATION/REF_ANNOTATION")
    }
    annotations = []
    for tier in root.findall("./TIER[@LINGUISTIC_TYPE_REF='mouth']"):
        if tier.get("PARTICIPANT") != signer:
            continue
        for annotation in tier.findall("./ANNOTATION/ALIGNABLE_ANNOTATION"):
            text = (annotation.findtext("ANNOTATION_VALUE") or "").strip()
            start = times.get(annotation.get("TIME_SLOT_REF1"))
            end = times.get(annotation.get("TIME_SLOT_REF2"))
            if text and start is not None and end is not None and end > start:
                mouthType = types.get(annotation.get("ANNOTATION_ID")) or "unlabelled"
                annotations.append(MouthAnnotation(start, end, text, mouthType))
    return sorted(annotations)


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



def cropBoxes(face, pose, sourceSize=SOURCE_SIZE):
    sourceWidth, sourceHeight = sourceSize
    prevBox = None
    prevValidBox = None
    prevPixelBox = None

    for faceFrame, poseFrame in zip(face, pose):
        faceValid = (
            np.isfinite(faceFrame[:, :2]).all()
            and faceFrame[CROP_LIPS, 3].mean() > 0.5
        )
        box = None
        if faceValid:
            xy = faceFrame[CROP_LIPS, :2] * sourceSize
            minimum = xy.min(axis=0)
            maximum = xy.max(axis=0)
            size = maximum - minimum
            if (size > 5).all():
                padding = size * (0.6, 0.8)
                box = np.concatenate((minimum - padding, maximum + padding))
        elif poseFrame[0, 3] > 0.5:
            box = prevValidBox

        if box is None:
            yield prevPixelBox, False
            continue

        # Match the crop generator before putting the saved pixels back into the frame.
        if prevBox is not None:
            box = 0.7 * prevBox + 0.3 * box
        prevBox = box
        left = int(max(0, box[0]))
        top = int(max(0, box[1]))
        right = int(min(sourceWidth, box[2]))
        bottom = int(min(sourceHeight, box[3]))
        if right <= left or bottom <= top:
            yield prevPixelBox, False
            continue

        prevValidBox = box
        prevPixelBox = (left, top, right, bottom)
        yield prevPixelBox, faceValid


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




def loadColourVideo(path):
    capture = cv2.VideoCapture(str(path))
    try:
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            scale = min(1, SOURCE_SIZE[0] / width, SOURCE_SIZE[1] / height)
            size = (round(width * scale), round(height * scale))
            frames.append(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
        if not frames:
            raise RuntimeError(f"No colour video frames decoded from {path}")
        return np.asarray(frames)
    finally:
        capture.release()


def renderColourFrame(frame, box, face, pose, hands, showOverlay):
    width, height = SOURCE_SIZE
    frameHeight, frameWidth = frame.shape[:2]
    left, top = (width - frameWidth) // 2, (height - frameHeight) // 2
    display = np.full((height, width, 3), 24, dtype=np.uint8)
    region = display[top:top + frameHeight, left:left + frameWidth]
    region[:] = frame
    drawTracks(region, face, pose, hands, showOverlay)
    if box is not None:
        x1, y1, x2, y2 = box
        addMouthPreview(display, frame[y1:y2, x1:x2])
    return display



def addMouthPreview(display, crop):
    size = 192
    left = display.shape[1] - size - 16
    top = 106
    preview = cv2.resize(crop, (size, size), interpolation=cv2.INTER_NEAREST)
    if preview.ndim == 2:
        preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(display, (left - 1, top - 1), (left + size, top + size), (108, 108, 108), 1)
    display[top:top + size, left:left + size] = preview


def timelineFrame(x, width, frameRange):
    fraction = (x - TIMELINE_MARGIN) / (width - 1 - 2 * TIMELINE_MARGIN)
    start, end = frameRange
    return start + round(max(0, min(1, fraction)) * (end - start))


def detailRange(frameIndex, fps, frameCount):
    span = min(round(DETAIL_SECONDS * fps), frameCount - 1)
    start = max(0, min(frameIndex - span // 2, frameCount - 1 - span))
    return start, start + span


def annotationJump(starts, ends, frameIndex, direction):
    if direction > 0:
        index = bisect_right(starts, frameIndex)
    else:
        index = bisect_left(starts, frameIndex) - 1
        if index >= 0 and frameIndex < ends[index]:
            index -= 1
    return starts[index] if 0 <= index < len(starts) else frameIndex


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



def showRandomSamples(n=5, category=None, pilot=False, pilotFile=PILOT_FILE, comparePilotFile=None):
    global ANNOTATIONS_DIR
    dataDir = DATA_DIR
    if not hasData(dataDir, category) and not (pilot and pilotFile.is_file()):
        selected = chooseDataDir(category)
        if selected is None:
            return
        if pilotFile.is_relative_to(dataDir):
            pilotFile = selected / pilotFile.relative_to(dataDir)
        if comparePilotFile and comparePilotFile.is_relative_to(dataDir):
            comparePilotFile = selected / comparePilotFile.relative_to(dataDir)
        dataDir = selected
        ANNOTATIONS_DIR = dataDir.parent

    pilotClips = {}
    sourceConfig = None
    comparisonClips = {}
    pilotHeading = "Estimated visemes"
    comparisonHeading = "Comparison"
    nested = (category is None and not hasCrops(dataDir, category)
              and (not pilot or (pilotFile == dataDir / PILOT_NAME and not pilotFile.is_file())))
    if nested:
        pilot = True
    elif pilot:
        if not pilotFile.is_file():
            print(f"No pilot alignments found at {pilotFile}. Run mouth_aligner.py first.")
            return
        pilotData = json.loads(pilotFile.read_text(encoding="utf-8"))
        if pilotData.get("source"):
            pilotData = recordingFiles(pilotFile)
            if not pilotData:
                print(f"Missing media or invalid alignment at {pilotFile}")
                return
        pilotClips = pilotData["clips"]
        sourceConfig = pilotData.get("source")
        pilotHeading = "Learned" if pilotData.get("method") == "learned" else "Heuristic"
    if comparePilotFile is not None:
        if not comparePilotFile.is_file():
            print(f"No comparison alignments found at {comparePilotFile}.")
            return
        comparisonData = json.loads(comparePilotFile.read_text(encoding="utf-8"))
        comparisonClips = comparisonData["clips"]
        comparisonHeading = "Learned" if comparisonData.get("method") == "learned" else "Heuristic"

    if nested:
        files = sorted(dataDir.rglob("alignment.json"))
        random.shuffle(files)
    elif sourceConfig:
        files = [sourceConfig["video"]]
    else:
        if not hasData(dataDir, category):
            dataDir = chooseDataDir(category)
            if dataDir is None:
                return
            ANNOTATIONS_DIR = dataDir.parent
        base = sampleDir(dataDir, category)
        cropsDir = base / "full_mouth_crops"
        landmarksDir = base / "mp_files"
        files = sorted((*cropsDir.glob("*.npy"), *cropsDir.glob("*.npz")))
    if pilot and not nested:
        files = [file for file in files if file.stem in pilotClips]
    if not files:
        print("No matching mouth clips found.")
        return

    showOverlay = True
    print("Left/Right jumps to annotations. Drag either timeline to scrub. Space plays or pauses, L toggles lip landmarks, N picks the next clip, Esc quits.")

    clipsShown = 0
    if not pilot:
        random.shuffle(files)
    for filePath in files:
        if clipsShown >= n:
            break

        if nested:
            data = recordingFiles(filePath)
            if not data:
                continue
            sourceConfig = data["source"]
            pilotClips = data["clips"]
            pilotHeading = "Learned" if data.get("method") == "learned" else "Heuristic"
            filePath = sourceConfig["video"]
        if sourceConfig:
            annotations = [MouthAnnotation(item["startMs"], item["endMs"], item["text"], item["mouthType"])
                           for item in sourceConfig["annotations"]]
        else:
            annotations = loadMouthAnnotations(filePath.stem)
        if not annotations:
            continue

        landmarkPath = (sourceConfig["landmarks"] if sourceConfig
                        else landmarksDir / f"{filePath.stem}.npz")
        if not landmarkPath.is_file():
            continue

        frames = loadColourVideo(filePath) if sourceConfig else loadFrames(filePath)
        with np.load(landmarkPath) as data:
            face = data["face"]
            pose = data["pose"] if "pose" in data else np.broadcast_to(np.zeros((33, 4)), (len(face), 33, 4))
            hands = data["hands"] if "hands" in data else np.broadcast_to(np.zeros((2, 21, 3)), (len(face), 2, 21, 3))
            savedFps = float(data["fps"])
        if not len(frames) or not len(face) == len(pose) == len(hands) == len(frames):
            continue

        fps = savedFps if np.isfinite(savedFps) and savedFps > 0 else 1000 / 30
        pilotRows = pilotClips[filePath.stem]["annotations"] if pilot else []
        if pilot and (not pilotRows or pilotClips[filePath.stem]["fps"] != fps):
            continue
        comparison = comparisonClips.get(filePath.stem, {})
        comparisonRows = comparison.get("annotations", []) if comparison.get("fps") == fps else []
        pilotStarts = {row["elanStart"] for row in pilotRows}
        frameHasImage = (np.ones(len(frames), dtype=bool) if sourceConfig
                         else frames.reshape(len(frames), -1).any(axis=1))
        if not frameHasImage.any():
            continue

        cropSize = (frames.shape[2], frames.shape[1]) if sourceConfig else SOURCE_SIZE
        boxes = list(cropBoxes(face, pose, cropSize))
        trackedFrames = [
            index for index, (hasImage, (_, tracked)) in enumerate(zip(frameHasImage, boxes))
            if hasImage and tracked
        ]
        if len(trackedFrames) * 2 < np.count_nonzero(frameHasImage):
            continue

        firstAnnotation = None
        for annotation in annotations:
            startFrame = ceil(annotation.startMs * fps / 1000)
            if pilot and startFrame not in pilotStarts:
                continue
            endFrame = ceil(annotation.endMs * fps / 1000)
            index = bisect_left(trackedFrames, startFrame)
            if index < len(trackedFrames) and trackedFrames[index] < endFrame:
                firstAnnotation = annotation
                break
        if firstAnnotation is None:
            continue

        clipsShown += 1
        firstFrame = max(trackedFrames[0], ceil((firstAnnotation.startMs - 1000) * fps / 1000))
        annotationLabel = "SRT sign cues" if sourceConfig else "ELAN mouth annotations"
        print(f"{filePath.name} | {fps:g} fps | {len(annotations)} {annotationLabel}")
        paused = False
        dragLane = None
        frameIndex = firstFrame
        fullRange = (0, len(frames) - 1)
        zoomRange = detailRange(frameIndex, fps, len(frames))
        annotationFrames = [
            (ceil(annotation.startMs * fps / 1000), ceil(annotation.endMs * fps / 1000))
            for annotation in annotations
            if not pilot or ceil(annotation.startMs * fps / 1000) in pilotStarts
        ]
        starts = [start for start, _ in annotationFrames if start < len(frames)]
        ends = [end for start, end in annotationFrames if start < len(frames)]

        def scrub(event, x, y, _flags, _param):
            nonlocal frameIndex, paused, dragLane, zoomRange
            timelineTop = SOURCE_SIZE[1]
            timelineBottom = timelineTop + 2 * TIMELINE_HEIGHT + PILOT_HEIGHT * (int(pilot) + int(bool(comparisonRows)))
            if event == cv2.EVENT_LBUTTONDOWN and timelineTop <= y < timelineBottom:
                paused = True
                dragLane = "full" if y < timelineTop + TIMELINE_HEIGHT else "detail"
            if dragLane is not None and event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
                frameRange = fullRange if dragLane == "full" else zoomRange
                frameIndex = timelineFrame(x, SOURCE_SIZE[0], frameRange)
                if dragLane == "full":
                    zoomRange = detailRange(frameIndex, fps, len(frames))
            if event == cv2.EVENT_LBUTTONUP:
                dragLane = None

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW_NAME, scrub)
        while frameIndex < len(frames):
            renderStart = perf_counter()
            displayedFrame = frameIndex
            if not zoomRange[0] <= displayedFrame <= zoomRange[1]:
                zoomRange = detailRange(displayedFrame, fps, len(frames))
            box, _ = boxes[displayedFrame]
            if not frameHasImage[displayedFrame]:
                box = None

            renderer = renderColourFrame if sourceConfig else renderFrame
            display = renderer(
                frames[displayedFrame], box, face[displayedFrame],
                pose[displayedFrame], hands[displayedFrame], showOverlay
            )
            if not sourceConfig:
                addMouthPreview(display, frames[displayedFrame])
            drawAnnotation(display, annotations, displayedFrame * 1000 / fps)
            overview = drawTimeline(display.shape[1], annotations, displayedFrame, fps, fullRange, zoomRange)
            detail = drawTimeline(display.shape[1], annotations, displayedFrame, fps, zoomRange)
            panels = [display, overview, detail]
            if pilot:
                panels.append(drawPilotTimeline(display.shape[1], pilotRows, displayedFrame, zoomRange, pilotHeading))
            if comparisonRows:
                panels.append(drawPilotTimeline(display.shape[1], comparisonRows, displayedFrame, zoomRange, comparisonHeading))
            cv2.imshow(WINDOW_NAME, np.vstack(panels))
            remainingMs = 1000 / fps - (perf_counter() - renderStart) * 1000
            key = cv2.waitKeyEx(25 if paused else max(1, round(remainingMs)))
            if key == 27:
                cv2.destroyAllWindows()
                return
            if key == ord("n"):
                break
            if key == ord("l"):
                showOverlay = not showOverlay
                continue
            if key == ord(" "):
                paused = not paused
                continue
            if key in LEFT_KEYS or key in RIGHT_KEYS:
                direction = -1 if key in LEFT_KEYS else 1
                frameIndex = annotationJump(starts, ends, frameIndex, direction)
                zoomRange = detailRange(frameIndex, fps, len(frames))
                paused = True
                continue
            if not paused and frameIndex == displayedFrame:
                if frameIndex == fullRange[1]:
                    paused = True
                else:
                    frameIndex += 1
        cv2.destroyAllWindows()


    if not clipsShown:
        print("No clips with matching annotations and sufficient lip tracking were found.")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Review Corpus NGT mouth annotations.")
    parser.add_argument("--category", choices=("barely", "some", "many", "a_lot"),
                        help="Play clips from one mouth annotation count category.")
    parser.add_argument("--pilot", action="store_true", help="Show the prototype alignment clips and viseme estimates.")
    parser.add_argument("--pilot-file", type=Path, help="Pilot JSON path or filename relative to the MediaPipe data folder.")
    parser.add_argument("--compare-pilot-file", type=Path, help="Show a second pilot JSON in a separate lane.")
    args = parser.parse_args()
    if (args.pilot or args.pilot_file) and args.category:
        parser.error("Pilot playback and --category cannot be combined")
    pilotFile = DATA_DIR / args.pilot_file if args.pilot_file else PILOT_FILE
    if args.compare_pilot_file and not (args.pilot or args.pilot_file):
        parser.error("--compare-pilot-file requires --pilot or --pilot-file")
    comparePilotFile = DATA_DIR / args.compare_pilot_file if args.compare_pilot_file else None
    showRandomSamples(
        10, category=args.category, pilot=args.pilot or args.pilot_file is not None,
        pilotFile=pilotFile, comparePilotFile=comparePilotFile
    )
