"""Run the Corpus NGT alignment pilot."""

from argparse import ArgumentParser
from functools import lru_cache
import json
from math import ceil
from pathlib import Path
import re

import numpy as np

from alignment.heuristic import align, motionFeatures
from alignment.learned import ITERATIONS, alignLearned, trainLearnedAligner
from alignment.piper import piperCandidates
from shared.config import CROPS_DIR, DATA_DIR, LANDMARKS_DIR, MODEL, PILOT_NAME, PIPER_DIR
from shared.mouth_data import WORD_TYPES, loadMouthAnnotations


RESULTS_PATH = DATA_DIR / PILOT_NAME
PILOT_CLIPS = ("CNGT0004_S003_b_720", "CNGT0004_S004_b_720", "CNGT0005_S004_b_720", "CNGT0295_S018_b_720")


def main():
    parser = ArgumentParser(description="Estimate viseme intervals on a small Corpus NGT sample.")
    parser.add_argument("--runtime", type=Path, default=PIPER_DIR)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--clip", action="append", help="Repeat to replace the default signer clips.")
    parser.add_argument("--per-clip", type=int, default=8)
    parser.add_argument("--method", choices=("heuristic", "learned"), default="heuristic")
    parser.add_argument("--output", type=Path, default=RESULTS_PATH, help="Write results to a separate JSON file.")
    args = parser.parse_args()
    if args.per_clip < 1:
        parser.error("--per-clip must be positive")

    phonemizer = piperCandidates(args.runtime, args.model)
    next(phonemizer)

    @lru_cache(maxsize=None)
    def candidatesFor(word):
        result = phonemizer.send(word)
        next(phonemizer)
        return result

    results = {}
    try:
        for clip in dict.fromkeys(args.clip or PILOT_CLIPS):
            cropPath = CROPS_DIR / f"{clip}.npy"
            with np.load(LANDMARKS_DIR / f"{clip}.npz") as data:
                fps = float(data["fps"])
                face = data["face"]
            frameCount = len(np.load(cropPath, mmap_mode="r"))
            if not np.isfinite(fps) or fps <= 0 or frameCount != len(face):
                raise ValueError(f"Invalid frame rate or mismatched track for {clip}")
            features = motionFeatures(face)
            if features is None:
                continue
            measures, valid, movement = features
            eligible = []
            for annotation in loadMouthAnnotations(clip):
                # Single orthographic words for this initial experiment.
                word = annotation.text.casefold().strip()
                if annotation.mouthType not in WORD_TYPES or not re.fullmatch(r"[^\W\d_]+", word):
                    continue
                start = ceil(annotation.startMs * fps / 1000)
                end = min(frameCount, ceil(annotation.endMs * fps / 1000))
                if end - start >= 4 and end - start <= 2 * fps and valid[start:end].mean() >= .75:
                    eligible.append((annotation, word, start, end))

            if not eligible:
                continue
            learned = None
            if args.method == "learned":
                training = [(candidatesFor(word), start, end) for _, word, start, end in eligible]
                learned = trainLearnedAligner(training, measures, valid, fps)

            # Distribute the pilot across the clip and avoid counting repeated spellings twice.
            unique = list({item[1]: item for item in reversed(eligible)}.values())
            unique.sort(key=lambda item: item[0].startMs)
            selected = np.linspace(0, len(unique) - 1, min(len(unique), args.per_clip), dtype=int)
            rows = []
            for index in selected:
                annotation, word, start, end = unique[index]
                candidates = candidatesFor(word)
                if learned is None:
                    segments = align(candidates, measures, valid, movement, start, end, fps)
                else:
                    segments = alignLearned(candidates, valid, start, end, fps, learned)
                if segments is not None:
                    rows.append({
                        "text": annotation.text, "mouthType": annotation.mouthType,
                        "elanStart": start, "elanEnd": end, "segments": segments,
                    })
            if rows:
                results[clip] = {"fps": fps, "annotations": rows}
                print(f"{clip}: {len(rows)} aligned / {len(eligible)} eligible")
    finally:
        phonemizer.close()

    if not results:
        raise RuntimeError("No alignments met the pilot's tracking and annotation filters.")
    payload = {"method": args.method, "elanBoundaryPenalty": 0.0, "clips": results}
    if args.method == "learned":
        payload["trainingIterations"] = ITERATIONS
        payload["trainingScope"] = "fit and report on the same signer clip"
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    print(f"Saved {sum(len(clip['annotations']) for clip in results.values())} mouthings to {args.output}")


if __name__ == "__main__":
    main()
