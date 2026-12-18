from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import re
import sys
from time import perf_counter
from unittest.mock import patch
from zipfile import BadZipFile

import cv2
import numpy as np


DEFAULT_ROOT = Path("D:/videoDataZNN")
PREVIEW = Path.home() / "Downloads" / "Je_mag_de_oppas_laten_zien_waar_alles_ligt" / "alignment_preview"
MIDDLE_NAME = re.compile(r"M\d{8}_\d+\.mp4", re.IGNORECASE)
LANDMARK_COUNT = 478


def extractFace(videoPath, vision, imageType, imageFormat, options):
    capture = cv2.VideoCapture(str(videoPath))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        expectedFrames = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot open video or read frame rate: {videoPath}")
        faces = []
        timestamps = []
        with vision.FaceLandmarker.create_from_options(options) as detector:
            while True:
                decoded, frame = capture.read()
                if not decoded:
                    break
                height, width = frame.shape[:2]
                # MediaPipe VIDEO mode expects increasing timestamps in milliseconds.
                timestamp = round(1000 * len(faces) / fps)
                image = imageType(image_format=imageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = detector.detect_for_video(image, timestamp).face_landmarks
                points = np.zeros((LANDMARK_COUNT, 4), dtype=np.float32)
                if result:
                    mesh = result[0]
                    if len(mesh) != LANDMARK_COUNT:
                        raise ValueError(f"Expected {LANDMARK_COUNT} face points, got {len(mesh)}")
                    points[:] = [(point.x, point.y, point.z, 1.0) for point in mesh]
                faces.append(points)
                timestamps.append(timestamp)

        if not faces or (expectedFrames > 0 and len(faces) != expectedFrames):
            raise ValueError(f"Expected {expectedFrames} frames, decoded {len(faces)}")
        face = np.asarray(faces)
        if not face[:, 0, 3].any():
            raise ValueError("No face detected in any frame")
        stat = videoPath.stat()
        return dict(face=face, fps=fps, sourceSize=(width, height),
                    timestampsMs=np.asarray(timestamps, dtype=np.int64),
                    sourceBytes=stat.st_size, sourceMtimeNs=stat.st_mtime_ns,
                    frameCount=len(faces))
    finally:
        capture.release()


def currentOutput(output, video):
    if not output.is_file():
        return False
    stat = video.stat()
    try:
        with np.load(output) as data:
            return (
                data["sourceBytes"].item() == stat.st_size
                and data["sourceMtimeNs"].item() == stat.st_mtime_ns
                and data["frameCount"].item() > 0
                and {"face", "fps", "timestampsMs", "sourceSize"} <= set(data.files)
            )
    except (OSError, ValueError, KeyError, BadZipFile):
        return False


def main():
    parser = ArgumentParser(description="Extract MediaPipe face landmarks from ZNN middle-camera MP4 files.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Folder containing the recording subfolders.")
    parser.add_argument("--model", type=Path, default=PREVIEW / "models" / "face_landmarker.task")
    parser.add_argument("--dependencies", type=Path, default=PREVIEW / "dependencies")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", type=int, help="Process this many sampled videos in memory, without writing results.")
    mode.add_argument("--limit", type=int, help="Process at most this many pending videos.")
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.limit, args.benchmark)):
        parser.error("--limit and --benchmark must be positive")
    if not args.root.is_dir():
        parser.error(f"Video folder not found: {args.root}")
    if not args.model.is_file():
        parser.error(f"Face Landmarker model not found: {args.model}")

    videos = sorted((path for path in args.root.rglob("*.mp4") if MIDDLE_NAME.fullmatch(path.name)),
                    key=lambda path: (path.name.casefold(), str(path)))
    pending = [(video, video.with_name(f"{video.stem}_face.npz")) for video in videos]
    pending = [(video, output) for video, output in pending if not currentOutput(output, video)]
    print(f"{len(videos):,} middle-camera clips. {len(pending):,} pending.", flush=True)
    if not pending:
        return 0
    if args.benchmark:
        indices = np.linspace(0, len(pending) - 1, min(args.benchmark, len(pending)), dtype=int)
        jobs = [pending[index] for index in indices]
    else:
        jobs = pending[:args.limit]

    if args.dependencies.is_dir():
        sys.path.insert(0, str(args.dependencies))
    # MediaPipe can use its optional TensorFlow documentation stub.
    with patch.dict(sys.modules, {"tensorflow": None}):
        import mediapipe as mp

    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    measurements = []
    failures = 0
    for index, (video, output) in enumerate(jobs, 1):
        started = perf_counter()
        try:
            arrays = extractFace(video, vision, mp.Image, mp.ImageFormat, options)
            if args.benchmark:
                with BytesIO() as buffer:
                    np.savez_compressed(buffer, **arrays)
                    size = buffer.tell()
            else:
                temporary = output.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, **arrays)
                temporary.replace(output)
                size = output.stat().st_size
            elapsed = perf_counter() - started
            frames = arrays["frameCount"]
            tracked = int(np.count_nonzero(arrays["face"][:, 0, 3]))
            measurements.append((elapsed, frames, size))
            print(f"[{index}/{len(jobs)}] {video.name}  {tracked}/{frames} face frames  {elapsed:.2f} s", flush=True)
        except (OSError, RuntimeError, ValueError) as error:
            failures += 1
            print(f"[{index}/{len(jobs)}] {video.name}: {error}", file=sys.stderr, flush=True)

    if args.benchmark and measurements:
        seconds, frames, sizes = np.asarray(measurements).T
        print(f"Sample: {len(seconds)} clips, {int(frames.sum())} frames, {seconds.sum():.1f} s.")
        print(f"Processing speed: {frames.sum() / seconds.sum():.1f} frames/s.")
        print(f"Estimated remaining batch: {seconds.mean() * len(pending) / 3600:.2f} hours, "
              f"{sizes.mean() * len(pending) / 1e9:.2f} GB.")
    print(f"Completed {len(measurements)} clips with {failures} failures.", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
