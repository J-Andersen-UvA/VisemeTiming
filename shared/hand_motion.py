"""Palm motion in the image plane, normalized by the signer's shoulder width."""

from dataclasses import dataclass
from zipfile import BadZipFile

import cv2
import numpy as np


PALM = (0, 5, 9, 13, 17)  # wrist and four knuckles


@dataclass
class HandMotion:
    centres: np.ndarray  # [frame, left/right, x/y] in normalized video coordinates
    speeds: np.ndarray   # [frame, left/right] in shoulder widths per second
    peak: float


def measureHands(hands, pose, size, fps):
    if hands.shape[1:] != (2, 21, 3) or pose.shape != (len(hands), 33, 4):
        return None
    shoulders = pose[:, [11, 12]]
    widths = np.linalg.norm((shoulders[:, 0, :2] - shoulders[:, 1, :2]) * size, axis=1)
    reliable = (shoulders[:, :, 3] > .5).all(axis=1) & np.isfinite(widths) & (widths > 5)
    if not reliable.any():
        return None
    scale = np.median(widths[reliable])
    palm = hands[:, :, PALM, :2]
    centres = palm.mean(axis=2)
    valid = np.isfinite(centres).all(axis=2) & palm.any(axis=(2, 3))
    centres[~valid] = np.nan
    speeds = np.full(valid.shape, np.nan)
    sigma = max(.5, fps / 30)
    kernel = 2 * int(np.ceil(3 * sigma)) + 1
    for side in range(2):
        # Smooth each uninterrupted detection separately. Never interpolate a lost hand.
        edges = np.flatnonzero(np.diff(np.r_[False, valid[:, side], False]))
        for start, stop in edges.reshape(-1, 2):
            if stop - start < 2:
                continue
            pixels = centres[start:stop, side] * size
            smooth = cv2.GaussianBlur(pixels, (1, kernel), sigma, borderType=cv2.BORDER_REPLICATE)
            velocity = np.gradient(smooth, axis=0) * fps
            speeds[start:stop, side] = np.linalg.norm(velocity, axis=1) / scale
    if not np.isfinite(speeds).any():
        return None
    return HandMotion(centres, speeds, float(np.nanmax(speeds)))


def loadHandMotion(video, count, fps, size, hands, pose):
    """Prefer a dedicated hand track, falling back to combined full-tracking exports."""
    path = video.with_name(video.stem + "_hands.npz")
    if path.is_file():
        try:
            with np.load(path) as data:
                tracked = data["hands"]
                if (int(data["frameCount"]) != count or int(data["sourceBytes"]) != video.stat().st_size
                        or not np.isclose(float(data["fps"]), fps) or tuple(data["sourceSize"]) != size
                        or len(tracked) != count):
                    raise ValueError("video and tracking metadata differ")
                motion = measureHands(tracked, data["pose"], size, fps)
                if motion is not None:
                    return motion
        except (OSError, KeyError, ValueError, BadZipFile) as error:
            print(f"Ignoring {path}: {error}")
    return measureHands(hands, pose, size, fps)
