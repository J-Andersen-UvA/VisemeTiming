"""Extract and cache MediaPipe landmarks once per recording."""

from contextlib import ExitStack
from functools import lru_cache
import json
import sys
from unittest.mock import patch
from zipfile import BadZipFile

import cv2
import numpy as np

from shared.recordings import siblingVideos, timingFolder


LANDMARK_COUNT = 478


@lru_cache(maxsize=1)
def mediaPipe():
    # MediaPipe can use its optional TensorFlow documentation stub.
    with patch.dict(sys.modules, {"tensorflow": None}):
        import mediapipe
    return mediapipe


def extractFace(videoPath, model, dependencies, fullTracking=False):
    if not model.is_file():
        raise FileNotFoundError(f"Face model not found: {model}. Use --model.")
    if dependencies.is_dir() and str(dependencies) not in sys.path:
        sys.path.insert(0, str(dependencies))
    mp = mediaPipe()
    vision = mp.tasks.vision

    def options(path):
        return dict(base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
                    running_mode=vision.RunningMode.VIDEO)

    before = videoPath.stat()
    capture = cv2.VideoCapture(str(videoPath))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        expectedFrames = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot open video or read frame rate: {videoPath}")
        faces = []
        timestamps = []
        poses, hands = [], []
        with ExitStack() as stack:
            detector = stack.enter_context(vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(**options(model), num_faces=1)))
            if fullTracking:
                poseDetector = stack.enter_context(vision.PoseLandmarker.create_from_options(
                    vision.PoseLandmarkerOptions(**options(model.with_name("pose_landmarker_lite.task")), num_poses=1)))
                handDetector = stack.enter_context(vision.HandLandmarker.create_from_options(
                    vision.HandLandmarkerOptions(**options(model.with_name("hand_landmarker.task")), num_hands=2)))
            while True:
                decoded, frame = capture.read()
                if not decoded:
                    break
                height, width = frame.shape[:2]
                # MediaPipe VIDEO mode expects increasing timestamps in milliseconds.
                timestamp = round(1000 * len(faces) / fps)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = detector.detect_for_video(image, timestamp).face_landmarks
                points = np.zeros((LANDMARK_COUNT, 4), dtype=np.float32)
                if result:
                    mesh = result[0]
                    if len(mesh) != LANDMARK_COUNT:
                        raise ValueError(f"Expected {LANDMARK_COUNT} face points, got {len(mesh)}")
                    points[:] = [(point.x, point.y, point.z, 1.0) for point in mesh]
                faces.append(points)
                timestamps.append(timestamp)
                if fullTracking:
                    pose = poseDetector.detect_for_video(image, timestamp).pose_landmarks
                    hand = handDetector.detect_for_video(image, timestamp)
                    poseFrame = np.zeros((33, 4), dtype=np.float32)
                    handFrame = np.zeros((2, 21, 3), dtype=np.float32)
                    if pose:
                        poseFrame[:] = [(p.x, p.y, p.z, p.visibility or 0) for p in pose[0]]
                    for side, points in zip(hand.handedness, hand.hand_landmarks):
                        index = int(side[0].category_name.lower() == "right")
                        handFrame[index] = [(p.x, p.y, p.z) for p in points]
                    poses.append(poseFrame)
                    hands.append(handFrame)

        if not faces or (expectedFrames > 0 and len(faces) != expectedFrames):
            raise ValueError(f"Expected {expectedFrames} frames, decoded {len(faces)}")
        face = np.asarray(faces)
        if not face[:, 0, 3].any():
            raise ValueError("No face detected in any frame")
        stat = videoPath.stat()
        if (before.st_size, before.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
            raise OSError(f"Video changed during extraction: {videoPath}")
        extra = dict(pose=np.asarray(poses), hands=np.asarray(hands)) if fullTracking else {}
        return dict(face=face, fps=fps, sourceSize=(width, height),
                    timestampsMs=np.asarray(timestamps, dtype=np.int64),
                    sourceBytes=stat.st_size, sourceMtimeNs=stat.st_mtime_ns,
                    frameCount=len(faces), **extra)
    finally:
        capture.release()


def inputVersion(path):
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def confirmedPair(video, output):
    # A previous alignment can verify a moved pair when the original capture mtime was lost.
    folder = timingFolder(video)
    for method in ("learned", "heuristic"):
        try:
            manifest = json.loads((folder / method / "alignment.json").read_text(encoding="utf-8"))
            if manifest["inputVersion"]["files"][:2] == [inputVersion(video), inputVersion(output)]:
                return True
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return False


def currentOutput(output, video, fullTracking=False):
    if not output.is_file():
        return False
    stat = video.stat()
    try:
        with np.load(output) as data:
            required = {"face", "fps", "sourceSize"}
            if fullTracking:
                required.update(("pose", "hands"))
            if not required.issubset(data.files):
                return False
            if "sourceBytes" not in data:
                # Earlier video previews omitted file metadata.
                cap = cv2.VideoCapture(str(video))
                try:
                    return (cap.isOpened() and len(data["face"]) == round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                            and np.isclose(float(data["fps"]), cap.get(cv2.CAP_PROP_FPS))
                            and tuple(data["sourceSize"]) == (cap.get(3), cap.get(4)))
                finally:
                    cap.release()
            return (data["sourceBytes"].item() == stat.st_size
                    and data["frameCount"].item() > 0
                    and (data["sourceMtimeNs"].item() == stat.st_mtime_ns or confirmedPair(video, output)))
    except (OSError, ValueError, KeyError, BadZipFile):
        return False


def landmarkPath(video):
    output = video.with_name(f"{video.stem}_face.npz")
    legacy = video.parent / "alignment_preview" / "landmarks.npz"
    if not output.exists() and legacy.is_file() and siblingVideos(video) == [video]:
        if currentOutput(legacy, video):
            return legacy
    return output


def saveLandmarks(output, arrays):
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(output)
