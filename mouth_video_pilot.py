from argparse import ArgumentParser
from contextlib import ExitStack
import json
from math import ceil
from pathlib import Path
import re
import sys
from unittest.mock import patch

import cv2
import numpy as np

from mouth_aligner import MODEL, PIPER_DIR, WORD_TYPES, align, motionFeatures, piperCandidates
from mouth_learned_alignment import alignLearned, trainLearnedAligner
from config import LANDMARKS_DIR
from mouth_data import loadMouthAnnotations


REFERENCE_CLIP = "CNGT0098_S001_b_720"


def timeMs(value):
    hours, minutes, seconds, millis = map(int, re.split("[:,.]", value))
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def readSignCues(path):
    blocks = re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig").strip())
    cues = []
    for block in blocks:
        _, interval, *lines = block.splitlines()
        start, end = interval.split(" --> ")
        label = " ".join(lines)
        candidate = re.sub(r"\([^)]*\)", "", label).strip().casefold()
        cues.append(dict(startMs=timeMs(start), endMs=timeMs(end), text=label,
                         mouthType="sign cue", candidate=candidate))
    return cues


def extractLandmarks(videoPath, outputDir):
    sys.path.insert(0, str(outputDir / "dependencies"))
    with patch.dict(sys.modules, {"tensorflow": None}):
        import mediapipe as mp

    vision = mp.tasks.vision
    models = outputDir / "models"
    faces, poses, hands = [], [], []
    capture = cv2.VideoCapture(str(videoPath))
    fps = capture.get(cv2.CAP_PROP_FPS)

    def options(model):
        return dict(base_options=mp.tasks.BaseOptions(model_asset_path=str(models / model)),
                    running_mode=vision.RunningMode.VIDEO)

    with ExitStack() as stack:
        stack.callback(capture.release)
        if not capture.isOpened() or fps <= 0:
            raise RuntimeError(f"Could not open video {videoPath}")
        faceDetector = stack.enter_context(vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(**options("face_landmarker.task"), num_faces=1)))
        poseDetector = stack.enter_context(vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(**options("pose_landmarker_lite.task"), num_poses=1)))
        handDetector = stack.enter_context(vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(**options("hand_landmarker.task"), num_hands=2)))

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            timestamp = round(1000 * len(faces) / fps)
            face = faceDetector.detect_for_video(image, timestamp).face_landmarks
            pose = poseDetector.detect_for_video(image, timestamp).pose_landmarks
            hand = handDetector.detect_for_video(image, timestamp)

            faceFrame = np.zeros((468, 4), dtype=np.float32)
            poseFrame = np.zeros((33, 4), dtype=np.float32)
            handFrame = np.zeros((2, 21, 3), dtype=np.float32)
            if face:
                faceFrame[:] = [(p.x, p.y, p.z, 1.0)
                                for p in face[0][:468]]
            if pose:
                poseFrame[:] = [(p.x, p.y, p.z, p.visibility or 0) for p in pose[0]]
            for side, points in zip(hand.handedness, hand.hand_landmarks):
                handFrame[int(side[0].category_name.lower() == "right")] = [(p.x, p.y, p.z) for p in points]
            faces.append(faceFrame)
            poses.append(poseFrame)
            hands.append(handFrame)
    if not faces:
        raise RuntimeError(f"No decoded frames in {videoPath}")
    return dict(face=np.asarray(faces), pose=np.asarray(poses), hands=np.asarray(hands),
                fps=fps, sourceSize=(width, height))


def fitReference(phonemes):
    with np.load(LANDMARKS_DIR / f"{REFERENCE_CLIP}.npz") as data:
        measures, valid, _ = motionFeatures(data["face"])
        fps = float(data["fps"])
    examples = []
    for annotation in loadMouthAnnotations(REFERENCE_CLIP):
        word = annotation.text.casefold().strip()
        if annotation.mouthType not in WORD_TYPES or not re.fullmatch(r"[^\W\d_]+", word):
            continue
        start = ceil(annotation.startMs * fps / 1000)
        end = min(len(valid), ceil(annotation.endMs * fps / 1000))
        if 4 <= end - start <= 2 * fps and valid[start:end].mean() >= .75:
            examples.append((phonemes(word), start, end))
    _, model = trainLearnedAligner(examples, measures, valid, fps)
    print(f"Fitted the reference model on {len(examples)} Corpus NGT mouthings at {fps:g} fps.")
    return fps, model


def exportResults(videoPath, outputDir, tracks, cues, candidateFor):
    sourceFps = float(tracks["fps"])
    face = tracks["face"]
    modelFps, model = fitReference(candidateFor)
    modelCount = ceil(len(face) * modelFps / sourceFps)
    sampleFrames = np.minimum(np.rint(np.arange(modelCount) * sourceFps / modelFps).astype(int), len(face) - 1)
    features = motionFeatures(face[sampleFrames], tuple(tracks["sourceSize"]))
    if features is None:
        raise RuntimeError("Too few frames with usable face landmarks.")
    measures, valid, movement = features
    velocity = np.gradient(measures, axis=0)
    learned = np.column_stack((measures, velocity, np.gradient(velocity, axis=0))), model

    for method in ("learned", "heuristic"):
        rows = []
        for cue in cues:
            start = ceil(cue["startMs"] * modelFps / 1000)
            end = min(modelCount, ceil(cue["endMs"] * modelFps / 1000))
            candidates = candidateFor(cue["candidate"])
            if method == "learned":
                segments = alignLearned(candidates, valid, start, end, modelFps, learned)
            else:
                segments = align(candidates, measures, valid, movement, start, end, modelFps)
            if segments is None:
                segments = []
            for segment in segments:
                if segment.get("skipped"):
                    continue
                segment["start"] = min(len(face), round(segment["start"] * sourceFps / modelFps))
                segment["end"] = min(len(face), round(segment["end"] * sourceFps / modelFps))
            fitted = [segment for segment in segments if "start" in segment]
            if fitted:
                left, right = fitted[0]["start"], fitted[-1]["end"]
                for segment in fitted:
                    segment["relativeStart"] = (segment["start"] - left) / (right - left)
                    segment["relativeEnd"] = (segment["end"] - left) / (right - left)
                    segment["relativeDuration"] = (segment["end"] - segment["start"]) / (right - left)
            rows.append(dict(text=cue["text"], candidate=cue["candidate"], mouthType="sign cue",
                             elanStart=ceil(cue["startMs"] * sourceFps / 1000),
                             elanEnd=ceil(cue["endMs"] * sourceFps / 1000), segments=segments))
        count = sum(any("start" in segment for segment in row["segments"]) for row in rows)
        payload = dict(
            method=method, modelFps=modelFps,
            source=dict(video=f"../{videoPath.name}", landmarks="landmarks.npz", annotations=cues),
            clips={videoPath.stem: dict(fps=sourceFps, annotations=rows)},
        )
        output = outputDir / f"{method}.json"
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{method}: fitted {count}/{len(rows)} sign cues. {output}")


def main():
    parser = ArgumentParser(description="Run the viseme pilot on a short colour video with sign SRT cues.")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    videoPath, = args.folder.glob("*.mp4")
    signSubtitles = [
        path for path in args.folder.glob("*.srt")
        if path.stem.casefold().replace("-", "_").endswith("_gebaar_voor_gebaar")
    ]
    if len(signSubtitles) != 1:
        parser.error(f"Expected one Gebaar-voor-gebaar SRT in {args.folder}, found {len(signSubtitles)}")
    srtPath = signSubtitles[0]
    outputDir = args.folder / "alignment_preview"
    cues = readSignCues(srtPath)
    landmarkPath = outputDir / "landmarks.npz"
    if landmarkPath.is_file():
        with np.load(landmarkPath) as data:
            tracks = {key: data[key] for key in data.files}
    else:
        tracks = extractLandmarks(videoPath, outputDir)
        np.savez_compressed(landmarkPath, **tracks)
    print(f"{len(tracks['face'])} frames at {float(tracks['fps']):g} fps; "
          f"{np.count_nonzero(tracks['face'][:, 0, 3])} with a face detection.")

    phonemizer = piperCandidates(PIPER_DIR, MODEL)
    next(phonemizer)
    cache = {}

    def candidateFor(text):
        if text not in cache:
            cache[text] = phonemizer.send(text)
            next(phonemizer)
        return cache[text]

    try:
        exportResults(videoPath, outputDir, tracks, cues, candidateFor)
    finally:
        phonemizer.close()


if __name__ == "__main__":
    main()
