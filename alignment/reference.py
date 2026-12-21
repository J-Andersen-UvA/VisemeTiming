"""Fit the learned model from annotated Corpus NGT mouthings."""

from math import ceil
import re

import numpy as np

from shared.mouth_data import WORD_TYPES, loadMouthAnnotations
from .heuristic import motionFeatures
from .learned import trainLearnedAligner


REFERENCE_CLIP = "CNGT0098_S001_b_720"


def referenceFiles(folder):
    return folder / "mp_files" / f"{REFERENCE_CLIP}.npz", folder.parent / "CNGT0098.eaf"


def fitReference(phonemes, folder):
    tracks, _ = referenceFiles(folder)
    with np.load(tracks) as data:
        features = motionFeatures(data["face"])
        if features is None:
            raise ValueError("Too few tracked reference frames.")
        measures, valid, _ = features
        fps = float(data["fps"])
    examples = []
    for annotation in loadMouthAnnotations(REFERENCE_CLIP, folder.parent):
        word = annotation.text.casefold().strip()
        if annotation.mouthType not in WORD_TYPES or not re.fullmatch(r"[^\W\d_]+", word):
            continue
        start = ceil(annotation.startMs * fps / 1000)
        end = min(len(valid), ceil(annotation.endMs * fps / 1000))
        if 4 <= end - start <= 2 * fps and valid[start:end].mean() >= .75:
            examples.append((phonemes(word), start, end))
    if not examples:
        raise ValueError("No usable mouth annotations in the Corpus NGT reference.")
    _, model = trainLearnedAligner(examples, measures, valid, fps)
    print(f"Fitted the reference model on {len(examples)} Corpus NGT mouthings at {fps:g} fps.")
    return fps, model
