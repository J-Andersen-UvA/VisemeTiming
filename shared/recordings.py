"""Find video inputs and their matching sign subtitles."""

import re


MIDDLE_NAME = re.compile(r"M(\d{8})_\d+\.mp4", re.IGNORECASE)
SIDE_NAME = re.compile(r"[LR]\d{8}_\d+\.mp4", re.IGNORECASE)


def findVideos(path):
    path = path.resolve()
    if path.is_file():
        if path.suffix.casefold() != ".mp4":
            raise ValueError(f"Expected an MP4 file or directory: {path}")
        return [path]
    if not path.is_dir():
        raise ValueError(f"Input not found: {path}")
    videos = [p for p in path.rglob("*") if p.suffix.casefold() == ".mp4"
              and p.is_file() and not SIDE_NAME.fullmatch(p.name)]
    if not videos:
        raise ValueError(f"No MP4 recordings found under {path}.")
    return sorted(videos, key=lambda p: (p.name.casefold(), str(p)))


def siblingVideos(video):
    return [p for p in video.parent.iterdir() if p.suffix.casefold() == ".mp4"
            and not SIDE_NAME.fullmatch(p.name) and p.is_file()]


def timingFolder(video):
    # Use the same path for a file processed alone or as part of a directory.
    root = video.parent / "viseme_timing"
    if ((root / video.stem).is_dir() or SIDE_NAME.fullmatch(video.name)
            or len(siblingVideos(video)) > 1):
        return root / video.stem
    return root


def signSubtitles(video):
    def normalise(stem):
        return stem.casefold().replace("-", "_")

    files = [p for p in video.parent.iterdir() if p.suffix.casefold() == ".srt" and p.is_file()]
    stem = normalise(video.stem)
    for expected in (stem + "_gebaar_voor_gebaar", stem):
        matches = [p for p in files if normalise(p.stem) == expected]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError(f"Ambiguous subtitles for {video.name}.")
    # Older single-video folders sometimes use an unrelated subtitle prefix.
    signs = [p for p in files if normalise(p.stem).endswith("_gebaar_voor_gebaar")]
    if len(signs) == 1 and siblingVideos(video) == [video]:
        return signs[0]
    raise ValueError(f"Expected {video.stem}_Gebaar-voor-gebaar.srt or {video.stem}.srt.")


def timeMs(value):
    hours, minutes, seconds, millis = map(int, re.split("[:,.]", value))
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def readSignCues(path):
    blocks = re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig").strip())
    cues = []
    if blocks == [""]:
        raise ValueError(f"No subtitle cues in {path}.")
    for block in blocks:
        _, interval, *lines = block.splitlines()
        start, end = interval.split(" --> ")
        label = " ".join(lines)
        candidate = re.sub(r"\([^)]*\)", "", label).strip().casefold()
        cues.append(dict(startMs=timeMs(start), endMs=timeMs(end), text=label,
                         mouthType="sign cue", candidate=candidate))
    return cues
