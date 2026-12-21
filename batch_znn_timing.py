from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import re
from time import sleep
from statistics import median, quantiles
from zipfile import BadZipFile

import numpy as np

from alignment import heuristic, learned, piper, reference
from alignment.landmarks import currentOutput, extractFace, inputVersion, landmarkPath, saveLandmarks
from shared import recordings
from shared.config import DATA_DIR, DEFAULT_ROOT, FACE_MODEL, MODEL, PIPER_DIR, PREVIEW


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


def alignRecording(video, landmarks, subtitles, method, referenceModel, candidatesFor):
    with np.load(landmarks) as data:
        face = data["face"]
        sourceFps = float(data["fps"])
        sourceSize = data["sourceSize"]

    if not np.isfinite(sourceFps) or sourceFps <= 0 or len(face) == 0:
        raise ValueError("Invalid landmark frame count or frame rate.")

    modelFps, model = referenceModel if referenceModel is not None else (min(sourceFps, 25.0), None)
    modelCount = int(np.ceil(len(face) * modelFps / sourceFps))
    sampleFrames = np.minimum(np.rint(np.arange(modelCount) * sourceFps / modelFps).astype(int), len(face) - 1)
    features = heuristic.motionFeatures(face[sampleFrames], tuple(sourceSize))
    if features is None:
        raise ValueError("Too few frames with usable face landmarks.")
    measures, valid, movement = features
    if model is not None:
        velocity = np.gradient(measures, axis=0)
        modelFeatures = np.column_stack((measures, velocity, np.gradient(velocity, axis=0))), model

    cues = recordings.readSignCues(subtitles)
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
                    segments = heuristic.align(candidates, measures, valid, movement, start, end, modelFps)
                else:
                    segments = learned.alignLearned(candidates, valid, start, end, modelFps, modelFeatures)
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
    match = recordings.MIDDLE_NAME.fullmatch(recording + ".mp4")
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
                recordingId=recording, recordingDate=match[1] if match else "", cueIndex=cue["cueIndex"],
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
    dates = sorted({group[0]["recordingDate"] for group in groups} - {""})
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
        days = len({day for _, _, day in observations} - {""})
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


def recordingResults(video, face, subtitles, recordingId, method, settings, getReference, candidatesFor):
    prefix = recordings.timingFolder(video) / method
    alignment = prefix / "alignment.json"
    csvPath = prefix / "visemes.csv"
    revision = dict(settings=settings,
                    files=[inputVersion(path) for path in (video, face, subtitles)])
    payload = None
    if alignment.is_file():
        try:
            cached = json.loads(alignment.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("inputVersion") == revision and "clips" in cached:
                payload = cached
        except (OSError, ValueError):
            pass

    reused = payload is not None
    if not reused:
        model = getReference() if method == "learned" else None
        payload = alignRecording(video, face, subtitles, method, model, candidatesFor)
        if revision["files"] != [inputVersion(path) for path in (video, face, subtitles)]:
            raise OSError("Inputs changed during alignment. Retry the recording.")
        payload["inputVersion"] = revision

    rows = list(csvRows(video.stem, payload))
    prefix.mkdir(parents=True, exist_ok=True)
    if not reused or not csvPath.is_file():
        writeCsv(csvPath, rows)
    if not reused:
        writeJson(alignment, payload)
    # Aggregate IDs can depend on the input directory. Keep per-video files stable.
    for row in rows:
        row["recordingId"] = recordingId
    return rows, reused


def writeSummary(out, results, errors, remaining, args, method):
    out.mkdir(parents=True, exist_ok=True)
    groups = []
    for rows in results.values():
        byCue = defaultdict(list)
        for row in rows:
            if row["fitEligible"]:
                byCue[row["cueIndex"]].append(row)
        groups.extend(byCue.values())
    writeCsv(out / "visemes.csv", (row for rows in results.values() for row in rows))
    rules = timingRules(groups, method, args.min_samples, args.min_words)
    rules.update(recordingsSelected=len(results) + len(errors) + remaining,
                 recordingsProcessed=len(results), recordingsWaitingForLandmarks=remaining,
                 recordingIds=list(results), failedRecordings=errors)
    writeJson(out / "timing_rules.json", rules)
    print(f"Updated dataset summary for {len(results):,} recordings in {out}", flush=True)


def settingsFor(method, args):
    modules = [heuristic, piper, recordings]
    dependencies = [Path(__file__).resolve(), args.runtime / "piper.dll", args.voice]
    if method == "learned":
        modules.extend((learned, reference))
        dependencies.extend(reference.referenceFiles(args.reference_dir))
    dependencies.extend(Path(module.__file__).resolve() for module in modules)
    voiceConfig = args.voice.with_suffix(args.voice.suffix + ".json")
    if voiceConfig.is_file():
        dependencies.append(voiceConfig)
    return [inputVersion(path) for path in dependencies]


def parseArgs():
    parser = ArgumentParser(description="Extract missing landmarks and align one MP4 or a directory of recordings.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("input", nargs="?", type=Path, help="MP4 file or directory to search recursively.")
    inputs.add_argument("--root", type=Path, help="Alternative to the positional input.")
    parser.add_argument("--output", type=Path, help="Directory for aggregate results, separate from clip outputs.")
    parser.add_argument("--method", choices=("learned", "heuristic", "both"),
                        help="Default: both when the reference is available, otherwise heuristic.")
    parser.add_argument("--reference-dir", type=Path, default=DATA_DIR, help="Corpus NGT Galya_MediaPipe folder.")
    parser.add_argument("--model", type=Path, default=FACE_MODEL, help="MediaPipe face_landmarker.task file.")
    parser.add_argument("--dependencies", type=Path, default=PREVIEW / "dependencies")
    parser.add_argument("--full-tracking", action="store_true", help="Also extract pose and hands using adjacent task models.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int, help="Sample this many recordings across the sorted recording dates.")
    mode.add_argument("--watch", action="store_true", help="Wait for external landmark extraction instead of extracting.")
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
    if args.watch and args.full_tracking:
        parser.error("--full-tracking requires integrated extraction. Omit --watch.")
    args.root = (args.input or args.root or DEFAULT_ROOT).resolve()
    args.reference_dir = args.reference_dir.resolve()
    args.runtime = args.runtime.resolve()
    args.voice = args.voice.resolve()
    try:
        videos = recordings.findVideos(args.root)
    except ValueError as error:
        parser.error(str(error))
    if args.limit and args.limit < len(videos):
        indices = np.linspace(0, len(videos) - 1, args.limit, dtype=int)
        videos = [videos[index] for index in indices]
    if args.output is None:
        if args.root.is_file():
            args.output = recordings.timingFolder(args.root) / "summary" / args.root.stem
        elif args.input:
            args.output = args.root / "viseme_timing" / "summary"
        else:
            args.output = Path(__file__).parent / "results"
        if args.limit:
            args.output /= "pilot"

    missing = [path for path in reference.referenceFiles(args.reference_dir) if not path.is_file()]
    if args.method is None:
        args.method = "heuristic" if missing else "both"
        if missing:
            print("Corpus NGT reference unavailable. Running heuristic only. Use --reference-dir for learned timing.")
    elif args.method != "heuristic" and missing:
        parser.error(f"Missing reference {missing[0]}. Set --reference-dir or use --method heuristic.")
    methods = ("heuristic", "learned") if args.method == "both" else (args.method,)
    try:
        settings = {method: settingsFor(method, args) for method in methods}
    except OSError as error:
        parser.error(f"{error}. Check --runtime and --voice.")
    return args, videos, settings


def main():
    args, videos, settings = parseArgs()
    print(f"{len(videos)} recordings selected. Methods: {', '.join(settings)}.", flush=True)
    phonemizer = None

    @lru_cache(maxsize=8192)
    def candidatesFor(word):
        nonlocal phonemizer
        try:
            if phonemizer is None:
                phonemizer = piper.piperCandidates(args.runtime, args.voice)
                next(phonemizer)
            result = phonemizer.send(word)
            next(phonemizer)
            return result
        except (OSError, RuntimeError, StopIteration):
            phonemizer.close()
            phonemizer = None
            raise

    @lru_cache(maxsize=1)
    def getReference():
        return reference.fitReference(candidatesFor, args.reference_dir)

    counts = Counter(video.stem.casefold() for video in videos)
    results = {method: {} for method in settings}
    errors = {method: [] for method in settings}
    pending = videos.copy()

    def summaries():
        for method in settings:
            remaining = len(videos) - len(results[method]) - len(errors[method])
            writeSummary(args.output / method, results[method], errors[method], remaining, args, method)

    def fail(method, recordingId, error):
        errors[method].append(dict(recordingId=recordingId, error=str(error)))
        print(f"{recordingId} ({method}): {error}", flush=True)

    try:
        while pending:
            waiting = []
            for video in pending:
                recordingId = video.stem
                if counts[video.stem.casefold()] > 1:
                    recordingId = video.relative_to(args.root).with_suffix("").as_posix()
                try:
                    face = landmarkPath(video)
                    if args.watch and not face.is_file():
                        waiting.append(video)
                        continue
                    subtitles = recordings.signSubtitles(video)
                    if not currentOutput(face, video, args.full_tracking):
                        if args.watch:
                            raise ValueError(f"Stale or invalid landmarks: {face}")
                        print(f"{recordingId}: extracting landmarks.", flush=True)
                        face = video.with_name(f"{video.stem}_face.npz")
                        saveLandmarks(face, extractFace(video, args.model, args.dependencies, args.full_tracking))
                except (OSError, ImportError, RuntimeError, ValueError, BadZipFile) as error:
                    for method in settings:
                        fail(method, recordingId, error)
                else:
                    for method, versions in settings.items():
                        try:
                            rows, reused = recordingResults(video, face, subtitles, recordingId, method,
                                                            versions, getReference, candidatesFor)
                            results[method][recordingId] = rows
                            status = "reused existing outputs" if reused else f"wrote {len(rows)} candidates"
                            print(f"{recordingId} ({method}): {status}.", flush=True)
                        except (OSError, RuntimeError, ValueError, KeyError, BadZipFile, StopIteration) as error:
                            fail(method, recordingId, error)
            processed = len(pending) - len(waiting)
            pending = waiting
            if processed:
                summaries()
            if pending:
                print(f"Waiting for {len(pending)} landmark files.", flush=True)
                sleep(args.poll_seconds)
    except KeyboardInterrupt:
        if any(results.values()):
            summaries()
        return 130
    finally:
        if phonemizer is not None:
            phonemizer.close()
    return int(any(errors.values()))


if __name__ == "__main__":
    raise SystemExit(main())
