from argparse import ArgumentParser
import ctypes as C
from functools import lru_cache
import json
from math import ceil
import os
from pathlib import Path
import re

import numpy as np
from scipy.ndimage import gaussian_filter1d

from mouth_learned_alignment import ITERATIONS, alignLearned, trainLearnedAligner
from config import DATA_DIR, CROPS_DIR, LANDMARKS_DIR
from mouth_data import loadMouthAnnotations


PIPER_DIR = Path.home() / "Desktop/Code/piper1-gpl/libpiper/install-ue57/bin"
MODEL = Path.home() / "Desktop/Code/PiperTTS/LocalModels/nl_NL-alex-medium/nl_NL-alex-medium.onnx"
RESULTS_PATH = DATA_DIR / "viseme_alignment_pilot.json"
PILOT_CLIPS = ("CNGT0004_S003_b_720", "CNGT0004_S004_b_720", "CNGT0005_S004_b_720", "CNGT0295_S018_b_720")
WORD_TYPES = {"M", "M-solo", "M-add", "M-spec"}
PHONEME_MAP = {
    phoneme: viseme
    for viseme, phonemes in {
        "bp": "bp", "m": "m", "tdn": "tdn", "fv": "fv", "sz": "sz",
        "shCh": "ʃʒ", "l": "lɫ", "aa": "aɑ", "eh": "eɛ", "ih": "iɪj",
        "oh": "oɔ", "oe": "uʊw", "uu": "yʏ", "eu": "øœ", "schwa": "əɐ",
    }.items()
    for phoneme in phonemes
}
# Heuristic targets in signer-normalised coordinates: opening, width, and their evidence weights.
TARGETS = {
    "bp": (.03, .48, 1.8, .10), "m": (.04, .48, 1.7, .10),
    "fv": (.22, .58, .55, .25), "sz": (.17, .72, .85, .60),
    "shCh": (.30, .32, .65, .60), "tdn": (.31, .55, .12, .10),
    "l": (.48, .55, .12, .10), "aa": (.90, .64, 1.15, .30),
    "eh": (.62, .77, .9, .55), "ih": (.31, .90, .7, .8),
    "oh": (.63, .28, .9, .8), "oe": (.43, .14, .7, .9),
    "uu": (.25, .10, .7, .9), "eu": (.36, .34, .7, .65),
    "schwa": (.35, .50, .42, .30),
}
WEAK = {"tdn", "l", "schwa"}


class PiperChunk(C.Structure):
    _fields_ = [
        ("samples", C.c_void_p), ("sampleCount", C.c_size_t),
        ("sampleRate", C.c_int), ("isLast", C.c_bool),
        ("phonemes", C.POINTER(C.c_uint32)), ("phonemeCount", C.c_size_t),
        ("phonemeIds", C.c_void_p), ("idCount", C.c_size_t),
        ("alignments", C.c_void_p), ("alignmentCount", C.c_size_t),
    ]


def piperCandidates(runtime, model):
    with os.add_dll_directory(str(runtime)):
        piper = C.CDLL(str(runtime / "piper.dll"))
        piper.piper_create.argtypes = [C.c_char_p] * 3
        piper.piper_create.restype = C.c_void_p
        piper.piper_free.argtypes = [C.c_void_p]
        piper.piper_free.restype = None
        piper.piper_synthesize_start.argtypes = [C.c_void_p, C.c_char_p, C.c_void_p]
        piper.piper_synthesize_next.argtypes = [C.c_void_p, C.POINTER(PiperChunk)]
        synth = piper.piper_create(str(model).encode(), None, str(runtime / "espeak-ng-data").encode())
        if not synth:
            raise RuntimeError(f"Piper could not load {model}")
        try:
            while True:
                text = yield
                if piper.piper_synthesize_start(synth, text.encode(), None) != 0:
                    raise RuntimeError(f"Piper could not phonemize {text!r}")
                phones = []
                chunk = PiperChunk()
                while True:
                    status = piper.piper_synthesize_next(synth, C.byref(chunk))
                    if status not in (0, 1):
                        raise RuntimeError(f"Piper failed on {text!r}")
                    points = chunk.phonemes[:chunk.phonemeCount] if chunk.phonemes else []
                    phones.extend(chr(point) for i, point in enumerate(points)
                                  if point and (i == 0 or points[i-1] == 0))
                    if status == 1 or chunk.isLast:
                        break
                candidates = []
                for phone in phones:
                    if phone == "ː" and candidates:
                        previous, viseme = candidates[-1]
                        candidates[-1] = (previous + phone, viseme)
                    elif phone.isalpha() and phone not in "ˈˌ":
                        candidates.append((phone, PHONEME_MAP.get(phone, "NULL")))
                yield candidates
        finally:
            piper.piper_free(synth)


def motionFeatures(face, sourceSize=(1280, 720)):
    indices = [33, 263, 61, 291, 13, 14, 81, 178, 311, 402]
    points = face[:, indices, :2].astype(float) * sourceSize
    eye = points[:, 1] - points[:, 0]
    scale = np.linalg.norm(eye, axis=1)
    valid = (face[:, indices, 3].min(axis=1) > .5) & np.isfinite(points).all(axis=(1, 2)) & (scale > 5)
    if np.count_nonzero(valid) < 30:
        return None

    eye = eye[valid] / scale[valid, None]
    vertical = np.column_stack((-eye[:, 1], eye[:, 0]))
    p = points[valid]
    gaps = [np.abs(np.sum((p[:, bottom] - p[:, top]) * vertical, axis=1))
            for top, bottom in ((4, 5), (6, 7), (8, 9))]
    opening = np.mean(gaps, axis=0) / scale[valid]
    width = np.abs(np.sum((p[:, 3] - p[:, 2]) * eye, axis=1)) / scale[valid]
    measures = np.column_stack((opening, width))
    low, high = np.percentile(measures, (5, 95), axis=0)
    measures = np.clip((measures - low) / np.maximum(high - low, (.035, .06)), 0, 1.25)
    validFrames = np.flatnonzero(valid)
    dense = np.column_stack([np.interp(np.arange(len(face)), validFrames, channel) for channel in measures.T])
    smooth = gaussian_filter1d(dense, .7, axis=0)
    movement = np.zeros(len(face) + 1)
    movement[1:-1] = np.linalg.norm(np.diff(smooth, axis=0), axis=1) * (valid[:-1] & valid[1:])
    return smooth, valid, np.minimum(movement / .30, 1)


def align(candidates, measures, valid, movement, start, end, fps):
    pad = max(2, round(.24 * fps))
    lo, hi = max(0, start - pad), min(len(valid), end + pad)
    n = hi - lo
    if n <= 0 or not candidates:
        return None
    local = np.arange(n + 1)
    costs = np.where(np.abs(lo + local - start) <= pad, 0.0, np.inf)
    history = []

    for _, viseme in candidates:
        skip = 0 if viseme == "NULL" else .70 if viseme in WEAK else 1.20
        updated = costs + skip
        preceding = local.copy()
        if viseme != "NULL":
            target = np.asarray(TARGETS[viseme])
            distance = np.sum((measures[lo:hi] - target[:2]) ** 2 * target[2:], axis=1)
            frameCost = distance + .09 if viseme in WEAK else distance - .25
            emission = np.where(valid[lo:hi], frameCost, .35)
            cumulative = np.r_[0, np.cumsum(emission)]
            for stop in range(1, n + 1):
                begin = local[:stop]
                duration = stop - begin
                segmentCost = cumulative[stop] - cumulative[begin]
                shortPenalty = .30 * (duration == 1)
                # Favour a visible transition at a shared boundary. Use the same rule for every viseme.
                options = costs[:stop] + segmentCost + shortPenalty - .70 * movement[lo + begin]
                if viseme in WEAK:
                    options += .04 * np.maximum(0, duration - ceil(.18 * fps)) ** 2
                best = int(np.argmin(options))
                if options[best] < updated[stop]:
                    updated[stop] = options[best]
                    preceding[stop] = best
        costs = updated
        history.append(preceding)

    costs[np.abs(lo + local - end) > pad] = np.inf
    stop = int(np.argmin(costs))
    if not np.isfinite(costs[stop]):
        return None
    segments = []
    for (phone, viseme), preceding in zip(reversed(candidates), reversed(history)):
        begin = int(preceding[stop])
        if begin < stop:
            segments.append({
                "phoneme": phone, "viseme": viseme, "start": lo + begin, "end": lo + stop,
                "weakCue": viseme in WEAK,
                "trackedFraction": round(float(valid[lo + begin:lo + stop].mean()), 3),
            })
        else:
            segments.append({
                "phoneme": phone, "viseme": viseme, "skipped": True,
                "skippedReason": "unmapped" if viseme == "NULL" else "alignment",
            })
        stop = begin
    segments.reverse()
    kept = [segment for segment in segments if "start" in segment]
    if not kept or kept[0]["start"] >= end or kept[-1]["end"] <= start:
        return None
    wordStart, wordEnd = kept[0]["start"], kept[-1]["end"]
    wordLength = wordEnd - wordStart
    for segment in kept:
        segment["relativeStart"] = (segment["start"] - wordStart) / wordLength
        segment["relativeEnd"] = (segment["end"] - wordStart) / wordLength
        segment["relativeDuration"] = (segment["end"] - segment["start"]) / wordLength
    return segments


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
