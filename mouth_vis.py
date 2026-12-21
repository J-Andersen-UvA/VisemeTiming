"""Play mouth recordings and handle keyboard and timeline controls."""

from bisect import bisect_left, bisect_right
from time import perf_counter

import cv2

import config
import drawing
from mouth_data import loadClip


DETAIL_SECONDS = 6
LEFT_KEYS = (2424832, 65361, 63234, 16777234)
RIGHT_KEYS = (2555904, 65363, 63235, 16777236)
WINDOW_NAME = "MediaPipe motion and mouth video"


def detailRange(frameIndex, fps, frameCount):
    span = min(round(DETAIL_SECONDS * fps), frameCount - 1)
    start = max(0, min(frameIndex - span // 2, frameCount - 1 - span))
    return start, start + span


def annotationJump(starts, ends, frameIndex, direction):
    if direction > 0:
        index = bisect_right(starts, frameIndex)
    else:
        index = bisect_left(starts, frameIndex) - 1
        if index >= 0 and frameIndex < ends[index]:
            index -= 1
    return starts[index] if 0 <= index < len(starts) else frameIndex


def playClip(clip, showOverlay):
    frameCount = len(clip.frames)
    fps = clip.fps
    paused = False
    dragLane = None
    frameIndex = clip.firstFrame
    fullRange = (0, frameCount - 1)
    zoomRange = detailRange(frameIndex, fps, frameCount)
    starts, ends = zip(*clip.annotationFrames)

    timelineTop = config.SOURCE_SIZE[1]
    timelineBottom = timelineTop + 2 * drawing.TIMELINE_HEIGHT + drawing.PILOT_HEIGHT * len(clip.lanes)

    def scrub(event, x, y, _flags, _param):
        nonlocal frameIndex, paused, dragLane, zoomRange
        if event == cv2.EVENT_LBUTTONDOWN and timelineTop <= y < timelineBottom:
            paused = True
            dragLane = "full" if y < timelineTop + drawing.TIMELINE_HEIGHT else "detail"
        if dragLane is not None and event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            frameRange = fullRange if dragLane == "full" else zoomRange
            frameIndex = drawing.timelineFrame(x, config.SOURCE_SIZE[0], frameRange)
            if dragLane == "full":
                zoomRange = detailRange(frameIndex, fps, frameCount)
        if event == cv2.EVENT_LBUTTONUP:
            dragLane = None

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW_NAME, scrub)
    while frameIndex < frameCount:
        renderStart = perf_counter()
        displayedFrame = frameIndex
        if not zoomRange[0] <= displayedFrame <= zoomRange[1]:
            zoomRange = detailRange(displayedFrame, fps, frameCount)
        display = drawing.drawPlayback(clip, displayedFrame, zoomRange, showOverlay)
        cv2.imshow(WINDOW_NAME, display)
        remainingMs = 1000 / fps - (perf_counter() - renderStart) * 1000
        key = cv2.waitKeyEx(25 if paused else max(1, round(remainingMs)))
        if key == 27:
            return False, showOverlay
        if key == ord("n"):
            break
        if key == ord("l"):
            showOverlay = not showOverlay
            continue
        if key == ord(" "):
            paused = not paused
            continue
        if key in LEFT_KEYS or key in RIGHT_KEYS:
            direction = -1 if key in LEFT_KEYS else 1
            frameIndex = annotationJump(starts, ends, frameIndex, direction)
            zoomRange = detailRange(frameIndex, fps, frameCount)
            paused = True
            continue
        if not paused and frameIndex == displayedFrame:
            if frameIndex == fullRange[1]:
                paused = True
            else:
                frameIndex += 1
    return True, showOverlay


def showRandomSamples(n=5, category=None, pilot=False, pilotFile=None, comparePilotFile=None):
    sources = config.clipSources(category, pilot, pilotFile, comparePilotFile)
    showOverlay = True
    clipsShown = 0
    foundSource = False
    for source in sources:
        foundSource = True
        clip = loadClip(source)
        if clip is None:
            continue
        if not clipsShown:
            print("Left/Right jumps to annotations. Drag either timeline to scrub. Space plays or pauses, "
                  "L toggles lip landmarks, N picks the next clip, Esc quits.")
        label = "SRT sign cues" if clip.colour else "ELAN mouth annotations"
        print(f"{source.media.name} | {clip.fps:g} fps | {len(clip.annotations)} {label}")
        try:
            keepPlaying, showOverlay = playClip(clip, showOverlay)
        finally:
            cv2.destroyAllWindows()
        clipsShown += 1
        if not keepPlaying or clipsShown >= n:
            break
        del clip  # Release decoded frames before loading the next recording.
    if foundSource and not clipsShown:
        print("No clips with matching annotations and sufficient lip tracking were found.")


if __name__ == "__main__":
    args = config.viewerArguments()
    showRandomSamples(10, category=args.category, pilot=args.pilot,
                      pilotFile=args.pilot_file, comparePilotFile=args.compare_pilot_file)
