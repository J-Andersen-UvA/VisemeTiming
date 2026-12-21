"""Weakly supervised, left-to-right viseme alignment for the local viewing pilot."""

import numpy as np


PHASES = 3
BACKGROUND = ("background", 0)
ITERATIONS = 6


def phasesFor(candidates):
    return [BACKGROUND] + [
        (viseme, phase)
        for _, viseme in candidates if viseme != "NULL"
        for phase in range(PHASES)
    ] + [BACKGROUND]


def windowFor(example, valid, fps):
    candidates, start, end = example
    pad = max(2, round(.24 * fps))
    lo, hi = max(0, start - pad), min(len(valid), end + pad)
    return candidates, lo, hi, pad


def initialPath(candidates, lo, hi, start, end):
    slotCount = (len(phasesFor(candidates)) - 2)
    if not slotCount:
        return np.zeros(hi - lo, dtype=int)
    indices = np.arange(lo, hi)
    body = 1 + np.minimum(slotCount - 1, (indices - start) * slotCount // (end - start))
    return np.where(indices < start, 0, np.where(indices >= end, slotCount + 1, body))


def fitStates(features, valid, examples, paths, fps):
    samples = {}
    classSamples = {}
    for example, path in zip(examples, paths):
        candidates, lo, hi, _ = windowFor(example, valid, fps)
        keys = phasesFor(candidates)
        for state in np.unique(path):
            values = features[lo:hi][(path == state) & valid[lo:hi]]
            if len(values):
                key = keys[state]
                samples.setdefault(key, []).append(values)
                classSamples.setdefault(key[0], []).append(values)

    keys = {key for example in examples for key in phasesFor(example[0])}
    return estimateStates(samples, classSamples, features[valid], keys)


def estimateStates(samples, classSamples, pooled, keys):
    """Estimate the phase distributions shared by both decoders."""
    globalMean = pooled.mean(axis=0)
    globalVariance = np.maximum(pooled.var(axis=0), 1e-5)
    states = {}
    for key in keys:
        parent = np.concatenate(classSamples[key[0]]) if key[0] in classSamples else None
        parentMean = parent.mean(axis=0) if parent is not None else globalMean
        parentVariance = parent.var(axis=0) if parent is not None else globalVariance
        values = np.concatenate(samples[key]) if key in samples else np.empty((0, pooled.shape[1]))
        count = len(values)
        # Shrink little-observed phases towards the viseme's pooled distribution.
        mean = (values.sum(axis=0) + 6 * parentMean) / (count + 6)
        variance = (np.square(values - mean).sum(axis=0) + 6 * parentVariance) / (count + 6)
        states[key] = (mean, np.maximum(variance, .08 * globalVariance), count)
    return states, (globalMean, globalVariance, 0)


def decode(example, features, valid, fps, model, allowBackground):
    candidates, lo, hi, pad = windowFor(example, valid, fps)
    _, start, end = example
    keys = phasesFor(candidates)
    last = len(keys) - 1
    if last == 1:
        return np.zeros(hi - lo, dtype=int)
    states, fallback = model
    means, variances, _ = map(np.asarray, zip(*(states.get(key, fallback) for key in keys)))
    delta = features[lo:hi, None, :] - means[None, :, :]
    emission = .5 * (np.square(delta) / variances + np.log(variances)).sum(axis=2)
    emission[~valid[lo:hi]] = 0

    transitions = np.full((last + 1, last + 1), np.inf)
    np.fill_diagonal(transitions, .45)
    transitions[0, 0] = transitions[last, last] = .20
    transitions[0, 1] = .90
    exitCosts = np.full(last + 1, np.inf)
    for state in range(1, last):
        token, phase = divmod(state - 1, PHASES)
        finalPhase = 1 + token * PHASES + PHASES - 1
        for following in range(state + 1, finalPhase + 1):
            transitions[state, following] = 1.0 + .6 * (following - state - 1)
        if finalPhase + 1 < last:
            transitions[state, finalPhase + 1] = 1.0 + .75 * (PHASES - 1 - phase)
        omitted = (last - 1) // PHASES - token - 1
        if omitted <= 2:
            exitCosts[state] = .9 + .75 * (PHASES - 1 - phase) + 3.0 * omitted
            transitions[state, last] = exitCosts[state]

    losses = np.full(last + 1, np.inf)
    losses[0] = emission[0, 0]
    if abs(lo - start) <= pad:
        losses[1] = .90 + emission[0, 1]
    trace = np.zeros_like(emission, dtype=np.int16)
    stateIndices = np.arange(last + 1)
    for index in range(1, hi - lo):
        time = lo + index
        options = losses[:, None] + transitions
        if abs(time - start) > pad:
            options[0, 1] = np.inf
        if abs(time - end) > pad:
            options[1:last, last] = np.inf
        predecessor = options.argmin(axis=0)
        trace[index] = predecessor
        losses = options[predecessor, stateIndices] + emission[index]

    finish = losses + exitCosts
    finish[last] = losses[last]
    if abs(hi - end) > pad:
        finish[:last] = np.inf
    finalState = int(finish.argmin())
    backgroundCost = emission[:, 0].sum() + .20 * (hi - lo - 1) + 9.0
    if not np.isfinite(finish[finalState]) or (allowBackground and backgroundCost < finish[finalState]):
        return np.zeros(hi - lo, dtype=int)

    path = np.empty(hi - lo, dtype=int)
    for index in range(len(path) - 1, -1, -1):
        path[index] = finalState
        finalState = trace[index, finalState]
    return path


def trainLearnedAligner(examples, measures, valid, fps):
    velocity = np.gradient(measures, axis=0)
    features = np.column_stack((measures, velocity, np.gradient(velocity, axis=0)))
    paths = []
    for example in examples:
        candidates, lo, hi, _ = windowFor(example, valid, fps)
        _, start, end = example
        paths.append(initialPath(candidates, lo, hi, start, end))

    for _ in range(ITERATIONS):
        model = fitStates(features, valid, examples, paths, fps)
        paths = [decode(example, features, valid, fps, model, allowBackground=False) for example in examples]
    return features, fitStates(features, valid, examples, paths, fps)


def alignLearned(candidates, valid, start, end, fps, learned):
    features, model = learned
    example = (candidates, start, end)
    _, lo, _, _ = windowFor(example, valid, fps)
    path = decode(example, features, valid, fps, model, allowBackground=True)
    state = 1
    segments = []
    for phoneme, viseme in candidates:
        observed = np.flatnonzero((path >= state) & (path < state + PHASES)) if viseme != "NULL" else []
        if viseme != "NULL":
            state += PHASES
        if len(observed):
            segmentStart = lo + int(observed[0])
            segmentEnd = lo + int(observed[-1]) + 1
            support = sum(model[0].get((viseme, phase), model[1])[2] for phase in range(PHASES))
            segments.append({
                "phoneme": phoneme, "viseme": viseme, "start": segmentStart, "end": segmentEnd,
                "weakCue": support < 20,
                "trackedFraction": round(float(valid[segmentStart:segmentEnd].mean()), 3),
            })
        else:
            segments.append({
                "phoneme": phoneme, "viseme": viseme, "skipped": True,
                "skippedReason": "unmapped" if viseme == "NULL" else "alignment",
            })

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
