"""Viewer settings, folder selection and discovery of matching recording files."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import sys


SETTINGS_FILE = Path.home() / ".mouth_vis_data_dir"
DEFAULT_DATA_DIR = Path.home() / "Downloads" / "CNGT_r4_public" / "CNGT_r4_public" / "Mouth_annotations" / "Galya_MediaPipe"
# The aligners use the corpus defaults independently of the viewer's last selection.
DATA_DIR = DEFAULT_DATA_DIR
ANNOTATIONS_DIR = DATA_DIR.parent
CROPS_DIR = DATA_DIR / "full_mouth_crops"
LANDMARKS_DIR = DATA_DIR / "mp_files"
PILOT_NAME = "viseme_alignment_pilot.json"
SOURCE_SIZE = (1280, 720)
HAND_SPEED_THRESHOLD = 1.0  # shoulder widths per second
PIPER_DIR = Path.home() / "Desktop/Code/piper1-gpl/libpiper/install-ue57/bin"
MODEL = Path.home() / "Desktop/Code/PiperTTS/LocalModels/nl_NL-alex-medium/nl_NL-alex-medium.onnx"

PROJECT_DIR = Path(__file__).resolve().parents[1]
PIPER_PROJECT = PROJECT_DIR.parent / "piper1-gpl"
if not (PIPER_DIR / "piper.dll").is_file():
    PIPER_DIR = PIPER_PROJECT / "libpiper/install-ue57/bin"
if not MODEL.is_file():
    MODEL = PIPER_PROJECT / "voices" / MODEL.name
DEFAULT_ROOT = Path("D:/videoDataZNN")
PREVIEW = Path.home() / "Downloads" / "Je_mag_de_oppas_laten_zien_waar_alles_ligt" / "alignment_preview"
FACE_MODEL = PROJECT_DIR / ".venv/models/face_landmarker.task"
if not FACE_MODEL.is_file():
    FACE_MODEL = PREVIEW / "models/face_landmarker.task"


@dataclass(frozen=True)
class ClipSource:
    media: Path
    landmarks: Path
    annotationsDir: Path | None
    primary: dict | None = None
    comparison: dict | None = None
    continuous: Path | None = None
    collection: Path | None = None

    @property
    def colour(self):
        return bool(self.primary and self.primary.get("source"))


def savedDataDir():
    try:
        saved = Path(SETTINGS_FILE.read_text(encoding="utf-8").strip())
        if saved.is_absolute():
            return saved
    except (OSError, UnicodeError):
        pass
    return DEFAULT_DATA_DIR


def sampleDir(folder, category):
    return folder / "by_annotation_count" / category if category else folder


def createWindow():
    import tkinter as tk

    # Some Windows virtual environments omit the base interpreter's Tcl/Tk search path.
    if sys.platform == "win32" and sys.prefix != sys.base_prefix:
        libraries = Path(sys.base_prefix) / "tcl"
        for name, version in (("tcl", tk.TclVersion), ("tk", tk.TkVersion)):
            folder = libraries / f"{name}{version}"
            if folder.is_dir():
                os.environ.setdefault(f"{name.upper()}_LIBRARY", str(folder))
    return tk.Tk()


def chooseDataDir(initial, category=None, *, cropsOnly=False):
    from tkinter import filedialog, messagebox

    validate = hasCrops if cropsOnly or category else hasData
    root = createWindow()
    root.withdraw()
    try:
        initial = next(path for path in (initial, *initial.parents, Path.home()) if path.is_dir())
        while True:
            choice = filedialog.askdirectory(parent=root, initialdir=str(initial), mustexist=True,
                                              title="Select a recordings folder or Galya_MediaPipe")
            if not choice:
                return None
            initial = Path(choice)
            if validate(initial, category):
                try:
                    SETTINGS_FILE.write_text(choice, encoding="utf-8")
                except OSError as error:
                    messagebox.showwarning("Could not save folder", str(error), parent=root)
                return initial
            messagebox.showerror("Missing data folders",
                                 (f"Expected full_mouth_crops and mp_files in {sampleDir(initial, category)}."
                                  if cropsOnly or category else "Select a folder containing aligned recordings or MediaPipe crops."),
                                 parent=root)
    finally:
        root.destroy()


def recordingFiles(alignment, data=None):
    # Copied datasets can still reference the original machine's absolute paths.
    try:
        if data is None:
            data = json.loads(alignment.read_text(encoding="utf-8"))
        source = data["source"]
        directory = alignment.parent
        if directory.parent.name == "viseme_timing":
            directory = directory.parent.parent
        elif directory.parent.parent.name == "viseme_timing":
            directory = directory.parent.parent.parent
        for key in ("video", "landmarks"):
            path = Path(source[key])
            local = directory / path.name
            source[key] = local if local.is_file() else alignment.parent / path
            if not source[key].is_file():
                return None
        if source["annotations"] and source["video"].stem in data["clips"]:
            return data
    except (OSError, ValueError, KeyError, TypeError):
        return None


def methodPaths(path):
    # Also accept older preview exports with sibling JSON files.
    if path.name == "alignment.json" and path.parent.name in ("learned", "heuristic"):
        root = path.parent.parent
        return root / "learned" / path.name, root / "heuristic" / path.name
    if path.name in ("learned.json", "heuristic.json"):
        return path.with_name("learned.json"), path.with_name("heuristic.json")
    return (path,)


def recordingPaths(folder):
    seen = set()
    for path in folder.rglob("*.json"):
        if path.name not in ("alignment.json", "learned.json", "heuristic.json"):
            continue
        paths = methodPaths(path)
        if paths not in seen:
            seen.add(paths)
            yield paths


def firstRecording(paths):
    for path in paths:
        data = recordingFiles(path)
        if data:
            return path, data
    return None


def automaticComparison(path, primary):
    for other in methodPaths(path):
        if other == path or not other.is_file():
            continue
        try:
            data = json.loads(other.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("clips"), dict):
                continue
            if {data.get("method"), primary.get("method")} == {"learned", "heuristic"}:
                return data
        except (OSError, ValueError, TypeError):
            continue
    return {}


def hasData(folder, category):
    if hasCrops(folder, category):
        return True
    return category is None and any(firstRecording(paths) for paths in recordingPaths(folder))


def hasCrops(folder, category):
    base = sampleDir(folder, category)
    return (base / "full_mouth_crops").is_dir() and (base / "mp_files").is_dir()


def videoSource(path, primary, comparison, folder):
    source = primary["source"]
    if comparison is None:
        comparison = automaticComparison(path, primary)
    continuous = path.parent.parent / "continuous.json" if path.name == "alignment.json" else None
    return ClipSource(source["video"], source["landmarks"], None, primary, comparison, continuous, folder)


def clipSources(category=None, pilot=False, pilotFile=None, comparePilotFile=None):
    """Resolve relative arguments against the chosen directory and yield each recording once."""
    folder = savedDataDir()
    pilot = pilot or pilotFile is not None
    requested = pilotFile or Path(PILOT_NAME)
    if not (pilot and (folder / requested).is_file()) and not hasData(folder, category):
        folder = chooseDataDir(folder, category)
        if folder is None:
            return

    comparison = None
    if comparePilotFile is not None:
        other = folder / comparePilotFile
        if not other.is_file():
            print(f"No comparison alignments found at {other}.")
            return
        comparison = json.loads(other.read_text(encoding="utf-8"))

    alignment = folder / requested
    primary = None
    if pilot and alignment.is_file():
        primary = json.loads(alignment.read_text(encoding="utf-8"))
        if primary.get("source"):
            primary = recordingFiles(alignment, primary)
            if not primary:
                print(f"Missing media or invalid alignment at {alignment}")
                return
            yield videoSource(alignment, primary, comparison, folder)
            return
        if comparison is None:
            comparison = automaticComparison(alignment, primary)
    elif pilot and (requested != Path(PILOT_NAME) or hasCrops(folder, category)):
        print(f"No pilot alignments found at {alignment}. Run mouth_aligner.py first.")
        return

    if primary is None and category is None and not hasCrops(folder, category):
        groups = list(recordingPaths(folder))
        random.shuffle(groups)
        for paths in groups:
            recording = firstRecording(paths)
            if recording:
                path, data = recording
                yield videoSource(path, data, comparison, folder)
        return

    if not hasCrops(folder, category):
        folder = chooseDataDir(folder, category, cropsOnly=True)
        if folder is None:
            return
    base = sampleDir(folder, category)
    crops = base / "full_mouth_crops"
    files = sorted((*crops.glob("*.npy"), *crops.glob("*.npz")))
    if primary is None:
        random.shuffle(files)
    else:
        files = [path for path in files if path.stem in primary["clips"]]
    if not files:
        print("No matching mouth clips found.")
    for path in files:
        landmarks = base / "mp_files" / f"{path.stem}.npz"
        if landmarks.is_file():
            yield ClipSource(path, landmarks, folder.parent, primary, comparison, collection=folder)


def viewerArguments():
    parser = argparse.ArgumentParser(description="Review Corpus NGT mouth annotations.")
    parser.add_argument("--category", choices=("barely", "some", "many", "a_lot"),
                        help="Play clips from one mouth annotation count category.")
    parser.add_argument("--pilot", action="store_true", help="Show the prototype alignment clips and viseme estimates.")
    parser.add_argument("--pilot-file", type=Path, help="Pilot JSON path or filename relative to the MediaPipe data folder.")
    parser.add_argument("--compare-pilot-file", type=Path, help="Override the automatically detected second timing lane.")
    args = parser.parse_args()
    if (args.pilot or args.pilot_file) and args.category:
        parser.error("Pilot playback and --category cannot be combined")
    if args.compare_pilot_file and not (args.pilot or args.pilot_file):
        parser.error("--compare-pilot-file requires --pilot or --pilot-file")
    return args
