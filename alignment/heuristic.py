"""Measure lip motion and align visemes using heuristic targets."""

from math import ceil

import numpy as np
from scipy.ndimage import gaussian_filter1d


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


def trackingData(face, sourceSize):
    indices = [33, 263, 61, 291, 13, 14, 81, 178, 311, 402]
    points = face[:, indices, :2].astype(float) * sourceSize
    eye = points[:, 1] - points[:, 0]
    scale = np.linalg.norm(eye, axis=1)
    valid = (face[:, indices, 3].min(axis=1) > .5) & np.isfinite(points).all(axis=(1, 2)) & (scale > 5)
    return points, eye, scale, valid


def motionFeatures(face, sourceSize=(1280, 720)):
    points, eye, scale, valid = trackingData(face, sourceSize)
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
