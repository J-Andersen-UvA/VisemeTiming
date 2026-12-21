"""Load annotations, tracking data and frames for playback."""

from bisect import bisect_left
from dataclasses import dataclass
import json
from math import ceil
from typing import NamedTuple
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .config import ANNOTATIONS_DIR, SOURCE_SIZE, ClipSource
from .hand_motion import HandMotion, loadHandMotion


WORD_TYPES = {"M", "M-solo", "M-add", "M-spec"}
CROP_LIPS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
]


class MouthAnnotation(NamedTuple):
    startMs: int
    endMs: int
    text: str
    mouthType: str


def loadMouthAnnotations(clipStem, annotationsDir=ANNOTATIONS_DIR):
    session, _, suffix = clipStem.partition("_")
    signer = suffix.partition("_")[0]
    elanPath = annotationsDir / f"{session}.eaf"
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


def loadFrames(filePath):
    if filePath.suffix == ".npz":
        with np.load(filePath) as data:
            return data["frames"]
    return np.load(filePath, mmap_mode="r")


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


def loadColourVideo(path, face, pose):
    capture = cv2.VideoCapture(str(path))
    try:
        frames = []
        previews = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if not frames:
                height, width = frame.shape[:2]
                boxes = list(cropBoxes(face, pose, (width, height)))
                scale = min(1, SOURCE_SIZE[0] / width, SOURCE_SIZE[1] / height)
                size = (round(width * scale), round(height * scale))

            # Copy only the native mouth pixels so scrubbing needn't retain full-resolution frames.
            index = len(frames)
            box = boxes[index][0] if index < len(boxes) else None
            crop = None
            if box is not None:
                x1, y1, x2, y2 = box
                crop = frame[y1:y2, x1:x2].copy()
            previews.append(crop)
            frames.append(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
        if not frames:
            raise RuntimeError(f"No colour video frames decoded from {path}")
        return frames, previews, boxes, (width, height)
    finally:
        capture.release()


@dataclass
class PlaybackClip:
    colour: bool
    frames: list | np.ndarray
    previews: list | np.ndarray
    boxes: list
    face: np.ndarray
    pose: np.ndarray
    hands: np.ndarray
    fps: float
    annotations: list[MouthAnnotation]
    lanes: list[tuple[str, list]]
    annotationFrames: list[tuple[int, int]]
    firstFrame: int
    motion: HandMotion | None = None


def timingLane(data, stem, fps):
    if not data:
        return None
    clip = data.get("clips", {}).get(stem)
    if not isinstance(clip, dict) or clip.get("fps") != fps or not clip.get("annotations"):
        return None
    heading = "Learned" if data.get("method") == "learned" else "Heuristic"
    return heading, clip["annotations"]


def continuousLane(source, fps, count):
    """Ignore missing or mismatched predictions without interrupting normal playback."""
    path = source.continuous
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data["method"] != "continuous" or data["recording"] != source.media.stem
                or data["frameCount"] != count or not np.isclose(data["fps"], fps)):
            raise ValueError("recording or frame rate mismatch")
        end = 0
        for segment in data["segments"]:
            if (segment["start"] != end or not isinstance(segment["end"], int)
                    or segment["end"] <= end or not isinstance(segment["viseme"], str)):
                raise ValueError("invalid or overlapping segment")
            end = segment["end"]
        if end != count:
            raise ValueError("incomplete frame coverage")
        return "Continuous", data["segments"]
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"Ignoring {path}: {error}")
        return None


def loadClip(source: ClipSource):
    stem = source.media.stem
    if source.colour:
        annotations = [MouthAnnotation(item["startMs"], item["endMs"], item["text"], item["mouthType"])
                       for item in source.primary["source"]["annotations"]]
    else:
        annotations = loadMouthAnnotations(stem, source.annotationsDir)
    if not annotations:
        return None

    with np.load(source.landmarks) as data:
        face = data["face"]
        pose = data["pose"] if "pose" in data else np.broadcast_to(np.zeros((33, 4)), (len(face), 33, 4))
        hands = data["hands"] if "hands" in data else np.broadcast_to(np.zeros((2, 21, 3)), (len(face), 2, 21, 3))
        savedFps = float(data["fps"])
    fps = savedFps if np.isfinite(savedFps) and savedFps > 0 else 1000 / 30
    primary = timingLane(source.primary, stem, fps)
    if source.primary is not None and primary is None:
        return None
    comparison = timingLane(source.comparison, stem, fps)
    continuous = continuousLane(source, fps, len(face))
    lanes = [lane for lane in (primary, comparison, continuous) if lane]
    pilotStarts = {row["elanStart"] for row in primary[1]} if primary else None

    motion = None
    if source.colour:
        frames, previews, boxes, size = loadColourVideo(source.media, face, pose)
        motion = loadHandMotion(source.media, len(face), fps, size, hands, pose)
        hasImage = np.ones(len(frames), dtype=bool)
    else:
        frames = previews = loadFrames(source.media)
        if not len(frames):
            return None
        boxes = list(cropBoxes(face, pose))
        hasImage = frames.reshape(len(frames), -1).any(axis=1)
    if not len(face) == len(pose) == len(hands) == len(frames):
        return None

    tracked = [i for i, (_, valid) in enumerate(boxes) if valid and hasImage[i]]
    if not tracked or len(tracked) * 2 < np.count_nonzero(hasImage):
        return None
    visibleBoxes = [box if hasImage[i] else None for i, (box, _) in enumerate(boxes)]
    annotationFrames = []
    firstFrame = 0 if continuous or motion else None
    for annotation in annotations:
        start = ceil(annotation.startMs * fps / 1000)
        if start >= len(frames) or (pilotStarts is not None and start not in pilotStarts):
            continue
        end = ceil(annotation.endMs * fps / 1000)
        annotationFrames.append((start, end))
        if firstFrame is None:
            index = bisect_left(tracked, start)
            if index < len(tracked) and tracked[index] < end:
                firstFrame = max(tracked[0], ceil((annotation.startMs - 1000) * fps / 1000))
    if firstFrame is None or not annotationFrames:
        return None
    return PlaybackClip(source.colour, frames, previews, visibleBoxes, face, pose, hands,
                        fps, annotations, lanes, annotationFrames, firstFrame, motion)
