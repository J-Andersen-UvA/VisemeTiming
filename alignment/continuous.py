"""Fit an experimental, subtitle-free decoder from saved Learned alignments."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from shared.config import recordingFiles
from .heuristic import motionFeatures, trackingData
from .learned import BACKGROUND, PHASES, estimateStates


MODEL_FPS = 25
UNKNOWN = "unknown"


@dataclass
class Recording:
    stem: str
    folder: Path
    fps: float
    tracked: np.ndarray
    features: np.ndarray
    valid: np.ndarray
    samples: dict


def trainingSamples(features, valid, times, fps, rows):
    """Keep unambiguous pseudo-labels and quiet, uncued background proxies."""
    occupied = np.zeros(len(times), dtype=int)
    quiet = valid.copy()
    segments = []
    for row in rows:
        quiet &= (times < row["elanStart"] - .24 * fps) | (times >= row["elanEnd"] + .24 * fps)
        for segment in row["segments"]:
            if "start" not in segment:
                continue
            start, end = segment["start"], segment["end"]
            mask = (times >= start) & (times < end)
            occupied += mask
            if not segment["weakCue"] and segment["trackedFraction"] >= .9:
                phase = (times - start) * PHASES // max(end - start, 1)
                segments.append((segment["viseme"], mask, phase))

    samples = defaultdict(list)
    for label, mask, phase in segments:
        for k in range(PHASES):
            use = valid & mask & (occupied == 1) & (phase == k)
            if use.any():
                samples[label, k].append(features[use])
    speed = np.linalg.norm(features[:, 2:4], axis=1)
    quiet &= (occupied == 0) & (speed <= np.median(speed[valid]))
    if quiet.any():
        samples[BACKGROUND].append(features[quiet])
    return {key: np.concatenate(parts) for key, parts in samples.items()}


def readRecording(path):
    data = recordingFiles(path)
    if not data or data.get("method") != "learned":
        raise ValueError(f"Missing Learned alignment or recording files at {path}")
    source = data["source"]
    stem = source["video"].stem
    clip = data["clips"][stem]
    with np.load(source["landmarks"]) as tracks:
        face = tracks["face"]
        fps = float(tracks["fps"])
        size = tuple(tracks["sourceSize"])
    if not np.isfinite(fps) or fps <= 0 or not np.isclose(clip["fps"], fps):
        raise ValueError(f"Invalid or mismatched frame rate for {stem}")
    count = int(np.ceil(len(face) * MODEL_FPS / fps))
    times = np.minimum(np.rint(np.arange(count) * fps / MODEL_FPS).astype(int), len(face) - 1)
    motion = motionFeatures(face[times], size)
    if motion is None:
        raise ValueError(f"Insufficient tracking for {stem}")
    measures, valid, _ = motion
    velocity = np.gradient(measures, axis=0)
    features = np.column_stack((measures, velocity, np.gradient(velocity, axis=0)))
    tracked = trackingData(face, size)[-1]
    samples = trainingSamples(features, valid, times, fps, clip["annotations"])
    return Recording(stem, path.parent.parent, fps, tracked, features, valid, samples)


def fit(recordings):
    samples = defaultdict(list)
    classes = defaultdict(list)
    support = Counter()
    for recording in recordings:
        support.update({key[0] for key in recording.samples})
        for key, values in recording.samples.items():
            samples[key].append(values)
            classes[key[0]].append(values)
    counts = {label: sum(map(len, values)) for label, values in classes.items()}
    # Do not let a single word or a handful of frames define an entire class.
    labels = sorted(label for label, n in counts.items()
                    if label != BACKGROUND[0] and n >= 8 and support[label] >= 2)
    if not labels or counts.get(BACKGROUND[0], 0) < 8:
        raise ValueError("Too few independent viseme or background examples for training.")
    keys = [BACKGROUND] + [(label, k) for label in labels for k in range(PHASES)]
    pooled = np.concatenate([part for parts in classes.values() for part in parts])
    states, (_, variance, _) = estimateStates(samples, classes, pooled, keys)
    # Extra variance regularization for the small, noisy set of pseudo-labels.
    means, raw, n = map(np.asarray, zip(*(states[key] for key in keys)))
    variances = (raw * n[:, None] + variance * 8) / (n[:, None] + 8)
    return keys, means, variances, {label: counts[label] for label in [BACKGROUND[0], *labels]}


def transitionCosts(keys):
    """Allow background anywhere and a new viseme after each three-phase path."""
    costs = np.full((len(keys), len(keys)), np.inf)
    starts = np.arange(1, len(keys), PHASES)
    np.fill_diagonal(costs, .45)
    costs[0, 0] = .20
    costs[0, starts] = 3.5
    for first in starts:
        last = first + PHASES - 1
        for state in range(first, last):
            costs[state, state + 1] = .65
        costs[last, 0] = 1.5
        costs[last, starts] = 3.5
    return costs


def decode(features, valid, model):
    """Viterbi over tracked spans. No words, candidate lists or target timings."""
    keys, means, variances, _ = model
    costs = transitionCosts(keys)
    labels = np.full(len(features), UNKNOWN, dtype=object)
    boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for lo, hi in boundaries.reshape(-1, 2):
        delta = features[lo:hi, None, :] - means[None, :, :]
        emission = .5 * (np.square(delta) / variances + np.log(variances)).sum(axis=2)
        trace = np.zeros(emission.shape, dtype=np.int32)
        losses = emission[0] + costs[0]
        for t in range(1, len(emission)):
            options = losses[:, None] + costs
            trace[t] = options.argmin(axis=0)
            losses = options.min(axis=0) + emission[t]
        state = int(losses.argmin())
        for t in range(hi - lo - 1, -1, -1):
            labels[lo + t] = keys[state][0]
            state = trace[t, state]
    return labels


def predict(target, recordings):
    training = [item for item in recordings if item.stem != target.stem]
    model = fit(training)
    labels = decode(target.features, target.valid, model)
    n = len(target.tracked)
    indices = np.floor(np.arange(n) * MODEL_FPS / target.fps).astype(int)
    frames = labels[np.minimum(indices, len(labels) - 1)]
    frames[~target.tracked] = UNKNOWN
    changes = np.r_[0, np.flatnonzero(frames[1:] != frames[:-1]) + 1, n]
    segments = [dict(start=int(a), end=int(b), viseme=frames[a])
                for a, b in zip(changes, changes[1:])]
    return dict(method="continuous", experimental=True, recording=target.stem,
                fps=target.fps, frameCount=n, modelFps=MODEL_FPS,
                trainingRecordings=[item.stem for item in training],
                trainingFrames=model[3], segments=segments)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Collection of recordings with saved Learned results.")
    args = parser.parse_args()
    paths = sorted(args.folder.rglob("learned/alignment.json"))
    if len(paths) < 3:
        parser.error("Provide at least three recordings with Learned results.")
    recordings = [readRecording(path) for path in paths]
    predictions = [predict(item, recordings) for item in recordings]
    for item, payload in zip(recordings, predictions):
        path = item.folder / "continuous.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
        print(f"{item.stem}: {len(payload['segments'])} segments across {payload['frameCount']} frames")


if __name__ == "__main__":
    main()
