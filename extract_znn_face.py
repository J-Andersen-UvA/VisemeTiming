"""Optional extraction-only command and benchmark."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from alignment.landmarks import currentOutput, extractTracks, saveLandmarks
from shared.config import DEFAULT_ROOT, FACE_MODEL, PREVIEW
from shared.recordings import findVideos


def main():
    parser = ArgumentParser(description="Extract MediaPipe face landmarks from an MP4 file or directory.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Video file or recording directory.")
    parser.add_argument("--model", type=Path, default=FACE_MODEL)
    parser.add_argument("--dependencies", type=Path, default=PREVIEW / "dependencies")
    parser.add_argument("--hands-only", action="store_true",
                        help="Save hands and pose to separate _hands.npz files, leaving face data unchanged.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", type=int, help="Process this many sampled videos in memory, without writing results.")
    mode.add_argument("--limit", type=int, help="Process at most this many pending videos.")
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.limit, args.benchmark)):
        parser.error("--limit and --benchmark must be positive")
    try:
        videos = findVideos(args.root)
    except ValueError as error:
        parser.error(str(error))
    suffix = "_hands.npz" if args.hands_only else "_face.npz"
    pending = [(video, video.with_name(video.stem + suffix)) for video in videos]
    pending = [(video, output) for video, output in pending if not currentOutput(output, video, handsOnly=args.hands_only)]
    print(f"{len(videos):,} clips. {len(pending):,} pending.", flush=True)
    if not pending:
        return 0
    if args.benchmark:
        indices = np.linspace(0, len(pending) - 1, min(args.benchmark, len(pending)), dtype=int)
        jobs = [pending[index] for index in indices]
    else:
        jobs = pending[:args.limit]

    measurements = []
    failures = 0
    for index, (video, output) in enumerate(jobs, 1):
        started = perf_counter()
        try:
            arrays = extractTracks(video, args.model, args.dependencies,
                                   includeFace=not args.hands_only, includeHands=args.hands_only)
            if args.benchmark:
                with BytesIO() as buffer:
                    np.savez_compressed(buffer, **arrays)
                    size = buffer.tell()
            else:
                saveLandmarks(output, arrays)
                size = output.stat().st_size
            elapsed = perf_counter() - started
            frames = arrays["frameCount"]
            if args.hands_only:
                tracked = np.count_nonzero(arrays["hands"].any(axis=(1, 2, 3)))
            else:
                tracked = np.count_nonzero(arrays["face"][:, 0, 3])
            measurements.append((elapsed, frames, size))
            print(f"[{index}/{len(jobs)}] {video.name}  {tracked}/{frames} tracked frames  {elapsed:.2f} s", flush=True)
        except (OSError, RuntimeError, ImportError, ValueError) as error:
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
