from argparse import ArgumentParser
from collections import defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import re
from time import sleep
from statistics import median, quantiles
from zipfile import BadZipFile

import numpy as np

from extract_znn_face import DEFAULT_ROOT, MIDDLE_NAME
from mouth_aligner import MODEL, PIPER_DIR, align, motionFeatures, piperCandidates
from mouth_learned_alignment import alignLearned
from mouth_video_pilot import fitReference, readSignCues


SINGLE_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
CSV_FIELDS = (
    "recordingId", "recordingDate", "cueIndex", "cueStartMs", "cueEndMs", "label",
    "word", "cueStatus", "method", "sourceFps", "alignmentFps", "visemeIndex", "phoneme",
    "viseme", "previousViseme", "nextViseme", "startFrame", "endFrame", "durationFrames",
    "durationMs", "mouthingStartFrame", "mouthingEndFrame", "mouthingDurationMs",
    "relativeDuration", "trackedFraction", "weakCue", "skippedReason", "fitEligible",
)


def writeJson(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def alignRecording(video, landmarks, subtitles, method, reference, candidatesFor):
    with np.load(landmarks) as data:
        face = data["face"]
        sourceFps = float(data["fps"])
        sourceSize = data["sourceSize"]
        if "sourceBytes" in data and (
            data["sourceBytes"].item() != video.stat().st_size
            or data["sourceMtimeNs"].item() != video.stat().st_mtime_ns
        ):
            raise ValueError("Face landmarks are stale. Run the extractor for this recording again.")
    if not np.isfinite(sourceFps) or sourceFps <= 0 or len(face) == 0:
        raise ValueError("Invalid landmark frame count or frame rate.")

    modelFps, model = reference if reference is not None else (min(sourceFps, 25.0), None)
    modelCount = int(np.ceil(len(face) * modelFps / sourceFps))
    sampleFrames = np.minimum(np.rint(np.arange(modelCount) * sourceFps / modelFps).astype(int), len(face) - 1)
    features = motionFeatures(face[sampleFrames], tuple(sourceSize))
    if features is None:
        raise ValueError("Too few frames with usable face landmarks.")
    measures, valid, movement = features
    if model is not None:
        velocity = np.gradient(measures, axis=0)
        learned = np.column_stack((measures, velocity, np.gradient(velocity, axis=0))), model

    cues = readSignCues(subtitles)
    rows = []
    for cueIndex, cue in enumerate(cues, 1):
        word = cue["candidate"]
        start, end = (min(modelCount, int(np.ceil(cue[key] * modelFps / 1000)))
                      for key in ("startMs", "endMs"))
        segments = []
        status = "ambiguousLabel"
        if SINGLE_WORD.fullmatch(word):
            candidates = candidatesFor(word)
            if start < end and candidates:
                if model is None:
                    segments = align(candidates, measures, valid, movement, start, end, modelFps)
                else:
                    segments = alignLearned(candidates, valid, start, end, modelFps, learned)
            if not segments:
                segments = [
                    dict(phoneme=phone, viseme=viseme, skipped=True,
                         skippedReason="unmapped" if viseme == "NULL" else "noAlignment")
                    for phone, viseme in candidates
                ]
            status = "unaligned"
        fitted = [segment for segment in segments if "start" in segment]
        left = right = None
        if fitted:
            status = "aligned"
            for segment in fitted:
                for key in ("start", "end"):
                    segment[key] = min(len(face), round(segment[key] * sourceFps / modelFps))
            left, right = fitted[0]["start"], fitted[-1]["end"]
            for segment in fitted:
                segment["relativeStart"] = (segment["start"] - left) / (right - left)
                segment["relativeEnd"] = (segment["end"] - left) / (right - left)
                segment["relativeDuration"] = segment["relativeEnd"] - segment["relativeStart"]
        rows.append(dict(
            cueIndex=cueIndex, text=cue["text"], candidate=word, mouthType=cue["mouthType"],
            cueStatus=status, cueStartMs=cue["startMs"], cueEndMs=cue["endMs"],
            elanStart=int(np.ceil(cue["startMs"] * sourceFps / 1000)),
            elanEnd=int(np.ceil(cue["endMs"] * sourceFps / 1000)),
            mouthingStartFrame=left, mouthingEndFrame=right, segments=segments,
        ))
    return dict(
        schemaVersion=1, method=method, modelFps=modelFps,
        source=dict(video=str(video), landmarks=str(landmarks), subtitles=str(subtitles), annotations=cues),
        clips={video.stem: dict(fps=sourceFps, annotations=rows)},
    )


def csvRows(recording, payload):
    clip = payload["clips"][recording]
    fps = clip["fps"]
    for cue in clip["annotations"]:
        segments = cue["segments"]
        observed = [segment for segment in segments if "start" in segment]
        left, right = cue["mouthingStartFrame"], cue["mouthingEndFrame"]
        eligible = (
            len(observed) >= 2
            and all(segment.get("skippedReason") in (None, "unmapped") for segment in segments)
            and all(segment["trackedFraction"] >= .9 for segment in observed)
        )
        for index, segment in enumerate(segments):
            start, end = segment.get("start"), segment.get("end")
            frames = end - start if start is not None else None
            previous = segments[index - 1] if index > 0 else {}
            following = segments[index + 1] if index + 1 < len(segments) else {}
            yield dict(
                recordingId=recording, recordingDate=recording[1:9], cueIndex=cue["cueIndex"],
                cueStartMs=cue["cueStartMs"], cueEndMs=cue["cueEndMs"], label=cue["text"],
                word=cue["candidate"], cueStatus=cue["cueStatus"], method=payload["method"],
                sourceFps=fps, alignmentFps=payload["modelFps"], visemeIndex=index + 1,
                phoneme=segment["phoneme"], viseme=segment["viseme"],
                previousViseme=previous.get("viseme") if start is not None and previous.get("end") == start else None,
                nextViseme=following.get("viseme") if end is not None and following.get("start") == end else None,
                startFrame=start, endFrame=end, durationFrames=frames,
                durationMs=1000 * frames / fps if frames is not None else None,
                mouthingStartFrame=left, mouthingEndFrame=right,
                mouthingDurationMs=1000 * (right - left) / fps if left is not None else None,
                relativeDuration=segment.get("relativeDuration"), trackedFraction=segment.get("trackedFraction"),
                weakCue=segment.get("weakCue"), skippedReason=segment.get("skippedReason"),
                fitEligible=eligible and start is not None,
            )


def timingRules(groups, method, minSamples, minWords):
    dates = sorted({group[0]["recordingDate"] for group in groups})
    holdout = set(dates[4::5] or dates[-1:]) if len(dates) >= 3 else set()
    training = [group for group in groups if group[0]["recordingDate"] not in holdout]
    samples = defaultdict(list)
    for group in training:
        for row in group:
            samples[row["viseme"]].append(row["relativeDuration"] * len(group))
    baseline = {
        label: dict(weight=median(values), samples=len(values))
        for label, values in sorted(samples.items()) if len(values) >= minSamples
    }

    contexts = defaultdict(list)
    for group in training:
        for row in group:
            center, left, right = row["viseme"], row["previousViseme"], row["nextViseme"]
            if center not in baseline or row["weakCue"]:
                continue
            ratio = row["relativeDuration"] * len(group) / baseline[center]["weight"]
            observation = (ratio, row["word"], row["recordingDate"])
            if left:
                contexts[(left, center, None)].append(observation)
            if right:
                contexts[(None, center, right)].append(observation)
            if left and right:
                contexts[(left, center, right)].append(observation)

    adjustments = {}
    for key, observations in contexts.items():
        words = len({word for _, word, _ in observations})
        days = len({day for _, _, day in observations})
        if len(observations) < minSamples or words < minWords or days < 2:
            continue
        ratios = [ratio for ratio, _, _ in observations]
        low, _, high = quantiles(ratios, n=4, method="inclusive") if len(ratios) > 1 else [ratios[0]] * 3
        adjustments[key] = dict(
            previousViseme=key[0], viseme=key[1], nextViseme=key[2], multiplier=median(ratios),
            samples=len(ratios), distinctWords=words, recordingDates=days, ratioP25=low, ratioP75=high,
        )

    errors = {name: [] for name in ("equal", "base", "context")}
    heldOutMouthings = 0
    for group in groups:
        if group[0]["recordingDate"] not in holdout:
            continue
        baseWeights, contextWeights = [], []
        for row in group:
            center, left, right = row["viseme"], row["previousViseme"], row["nextViseme"]
            base = baseline.get(center, {}).get("weight", 1.0)
            triplet = adjustments.get((left, center, right)) if left and right else None
            pairs = [adjustments[key]["multiplier"] for key in ((left, center, None), (None, center, right))
                     if key in adjustments]
            multiplier = triplet["multiplier"] if triplet else float(np.prod(pairs)) ** (1 / len(pairs)) if pairs else 1.0
            baseWeights.append(base)
            contextWeights.append(base * multiplier)
        observed = np.array([row["relativeDuration"] for row in group])
        predictions = dict(equal=[1.0] * len(group), base=baseWeights, context=contextWeights)
        for name, weights in predictions.items():
            predicted = np.asarray(weights) / sum(weights)
            errors[name].extend(np.abs(observed - predicted).tolist())
        heldOutMouthings += 1
    scores = {name: float(np.mean(values)) for name, values in errors.items()} if heldOutMouthings else None

    return dict(
        schemaVersion=1, status="exploratory", method=method,
        response="duration share multiplied by the number of aligned visemes",
        minimumSamples=minSamples, minimumDistinctWords=minWords, minimumContextDates=2,
        trainingMouthings=len(training), trainingDates=sorted(set(dates) - holdout),
        holdoutDates=sorted(holdout), heldOutMouthings=heldOutMouthings,
        heldOutMeanAbsoluteShareError=scores,
        signerIdsAvailable=False,
        validationNote="Held out recording dates. A signer may occur on more than one date.",
        defaultWeight=1.0, baseWeights=baseline,
        application="Use a matching triplet multiplier, otherwise the geometric mean of matching pair multipliers. Normalize the resulting weights to the selected duration.",
        contextAdjustments=sorted(adjustments.values(), key=lambda row: (
            row["previousViseme"] or "", row["viseme"], row["nextViseme"] or "")),
    )


def writeCsv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def inputVersion(path):
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def recordingResults(video, face, args, settings, reference, candidatesFor):
    subtitles = [
        path for path in video.parent.glob("*.srt")
        if path.stem.casefold().replace("-", "_") == video.stem.casefold() + "_gebaar_voor_gebaar"
    ]
    if len(subtitles) != 1:
        raise ValueError(f"Expected one matching Gebaar-voor-gebaar SRT, found {len(subtitles)}.")
    prefix = video.parent / "viseme_timing" / args.method
    alignment = prefix / "alignment.json"
    csvPath = prefix / "visemes.csv"
    revision = dict(settings=settings, files=[inputVersion(path) for path in (video, face, subtitles[0])])
    payload = None
    if alignment.is_file():
        try:
            cached = json.loads(alignment.read_text(encoding="utf-8"))
            if cached.get("inputVersion") == revision:
                payload = cached
        except (OSError, ValueError):
            pass

    reused = payload is not None
    if not reused:
        model = reference()
        before = inputVersion(face)
        payload = alignRecording(video, face, subtitles[0], args.method, model, candidatesFor)
        if before != revision["files"][1] or inputVersion(face) != before:
            raise OSError("Face landmarks changed during alignment. Retry the recording.")
        payload["inputVersion"] = revision

    rows = list(csvRows(video.stem, payload))
    prefix.mkdir(parents=True, exist_ok=True)
    if not reused or not csvPath.is_file():
        writeCsv(csvPath, rows)
    if not reused:
        writeJson(alignment, payload)
    return rows, reused


def writeSummary(out, results, errors, remaining, args):
    out.mkdir(parents=True, exist_ok=True)
    groups = []
    for rows in results.values():
        byCue = defaultdict(list)
        for row in rows:
            if row["fitEligible"]:
                byCue[row["cueIndex"]].append(row)
        groups.extend(byCue.values())
    writeCsv(out / "visemes.csv", (row for rows in results.values() for row in rows))
    rules = timingRules(groups, args.method, args.min_samples, args.min_words)
    rules.update(recordingsSelected=len(results) + len(errors) + remaining,
                 recordingsProcessed=len(results), recordingsWaitingForLandmarks=remaining,
                 recordingIds=list(results), failedRecordings=errors)
    writeJson(out / "timing_rules.json", rules)
    print(f"Updated dataset summary for {len(results):,} recordings in {out}", flush=True)


def main():
    parser = ArgumentParser(description="Align ZNN sign cues to face landmarks and export exploratory viseme timings.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, help="Results directory. By default limited runs go into results/pilot.")
    parser.add_argument("--method", choices=("learned", "heuristic"), default="learned")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int, help="Sample this many available recordings across the sorted recording dates.")
    mode.add_argument("--watch", action="store_true", help="Wait for the extractor to publish each face NPZ.")
    parser.add_argument("--poll-seconds", type=float, default=30, help="Seconds between landmark checks in watch mode.")
    parser.add_argument("--min-samples", type=int, default=20)
    parser.add_argument("--min-words", type=int, default=5)
    parser.add_argument("--runtime", type=Path, default=PIPER_DIR)
    parser.add_argument("--voice", type=Path, default=MODEL)
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.limit, args.min_samples, args.min_words)):
        parser.error("Numeric options must be positive.")
    if not np.isfinite(args.poll_seconds) or args.poll_seconds <= 0:
        parser.error("--poll-seconds must be a positive number.")
    if not args.root.is_dir():
        parser.error(f"Recording folder not found: {args.root}")

    videos = sorted((video for video in args.root.resolve().rglob("*.mp4") if MIDDLE_NAME.fullmatch(video.name)),
                    key=lambda video: (video.name.casefold(), str(video)))
    if not videos:
        parser.error(f"No middle-camera videos under {args.root}.")
    if len({video.stem.casefold() for video in videos}) != len(videos):
        parser.error("Middle-camera recording IDs must be unique.")
    allJobs = [(video, video.with_name(f"{video.stem}_face.npz")) for video in videos]
    available = [(video, face) for video, face in allJobs if face.is_file()]
    if not available and not args.watch:
        parser.error(f"No middle-camera videos with face landmarks under {args.root}.")
    selected = allJobs if args.watch else available
    if args.limit and args.limit < len(selected):
        indices = np.linspace(0, len(selected) - 1, args.limit, dtype=int)
        selected = [selected[index] for index in indices]
    print(f"{len(videos):,} middle-camera videos, {len(available):,} with landmarks, {len(selected):,} selected.", flush=True)

    output = args.output if args.output is not None else Path(__file__).parent / "results"
    if args.output is None and args.limit:
        output /= "pilot"
    out = output.resolve() / args.method
    project = Path(__file__).resolve().parent
    dependencies = [Path(__file__).resolve(), project / "mouth_aligner.py", project / "mouth_video_pilot.py",
                    args.runtime.resolve() / "piper.dll", args.voice.resolve()]
    voiceConfig = args.voice.resolve().with_suffix(args.voice.suffix + ".json")
    if voiceConfig.is_file():
        dependencies.append(voiceConfig)
    if args.method == "learned":
        dependencies.append(project / "mouth_learned_alignment.py")
    settings = [inputVersion(path) for path in dependencies]

    phonemizer = None

    @lru_cache(maxsize=8192)
    def candidatesFor(word):
        nonlocal phonemizer
        if phonemizer is None:
            phonemizer = piperCandidates(args.runtime, args.voice)
            next(phonemizer)
        result = phonemizer.send(word)
        next(phonemizer)
        return result

    @lru_cache(maxsize=1)
    def reference():
        return fitReference(candidatesFor) if args.method == "learned" else None

    results = {}
    errors = []
    pending = dict(selected)
    dirty = True
    interrupted = False
    try:
        while pending:
            ready = [(video, face) for video, face in pending.items() if face.is_file()]
            for video, face in ready:
                try:
                    rows, reused = recordingResults(video, face, args, settings, reference, candidatesFor)
                    results[video.stem] = rows
                    status = "reused existing outputs" if reused else f"wrote {len(rows)} candidates"
                    print(f"{video.stem}: {status}.", flush=True)
                except (OSError, ValueError, KeyError, BadZipFile) as error:
                    errors.append(dict(recordingId=video.stem, error=str(error)))
                    print(f"{video.stem}: {error}", flush=True)
                del pending[video]
                dirty = True
            if dirty:
                writeSummary(out, results, errors, len(pending), args)
                dirty = False
            if not args.watch or not pending:
                break
            if ready or len(pending) == len(selected):
                print(f"Waiting for {len(pending):,} face landmark files.", flush=True)
            sleep(args.poll_seconds)
    except KeyboardInterrupt:
        interrupted = True
        if dirty:
            writeSummary(out, results, errors, len(pending), args)
        print(f"Stopped with {len(results):,} completed recordings and {len(pending):,} pending.", flush=True)
    finally:
        if phonemizer is not None:
            phonemizer.close()
    return 130 if interrupted else int(bool(errors or pending))


if __name__ == "__main__":
    raise SystemExit(main())
