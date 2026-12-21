# Viseme Timing

Estimate Dutch viseme durations from mouth movements in NGT recordings. Process an MP4 or a directory with `batch_znn_timing.py`, then review the results in `mouth_vis.py`.

## Process recordings

Run these commands from the project root in PowerShell. Choose the file or folder command.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py .\batch_znn_timing.py ".\InputDataSubset\5328_M20240925_1819\M20240925_1819.mp4"
& $py .\batch_znn_timing.py .\InputDataSubset
& $py .\mouth_vis.py
~~~

Directory searches include nested folders and skip ZNN left and right cameras. You can pass any individual MP4 directly. Put `<video>_Gebaar-voor-gebaar.srt` or `<video>.srt` beside each video. The aligner estimates timings for single-word cues and retains ambiguous labels for review.

The pipeline reuses valid landmarks or extracts them to `<video>_face.npz`. Add `--full-tracking` to include pose and hand landmarks. The pipeline can also read existing `alignment_preview/landmarks.npz` in a single-video folder.

By default, the pipeline runs both methods when the Corpus NGT reference is present and only Heuristic otherwise. Use `--method heuristic`, `--method learned` or `--method both` to require specific methods. To train Learned, set `--reference-dir` to the Galya_MediaPipe folder containing `mp_files/CNGT0098_S001_b_720.npz`. Its parent folder must contain `CNGT0098.eaf`.

Each method writes `alignment.json` and `visemes.csv` under `viseme_timing/<method>/` beside the recording. Multiple recordings in a folder get separate `viseme_timing/<video>/<method>/` directories. For positional inputs, aggregate results go under `viseme_timing/summary/` with a separate subdirectory for single-file runs. Use `--output` to choose another aggregate directory.

The existing `--root` directory option still writes summaries under `results/`. Without an input the command scans `D:\videoDataZNN`. Use `--limit N` to sample recordings and write summaries under a `pilot/` subdirectory. Use `--watch` only when running the optional `extract_znn_face.py` extractor separately.

## Setup

The local project uses a Python virtual environment. For a fresh checkout, create one with `python -m venv .venv` and run `.\.venv\Scripts\python.exe -m pip install numpy scipy pillow mediapipe opencv-contrib-python`.

Place the MediaPipe `face_landmarker.task` model in `.venv/models/` or specify it with `--model`. Full tracking requires `pose_landmarker_lite.task` and `hand_landmarker.task` beside that model. Piper requires a runtime folder with `piper.dll` and `espeak-ng-data`, plus a Dutch ONNX voice and its JSON configuration. Override the defaults with `--runtime` and `--voice`.

## Review recordings

Select the recordings folder when prompted. The viewer remembers it and displays Learned and Heuristic lanes whenever both are available. Use `--pilot-file` for one alignment and `--compare-pilot-file` to override the automatic comparison. Existing preview JSON pairs remain readable.

### Video notes

Click the notes box to pause and type. Click **Save notes** or press **Ctrl+S**. To return to playback, click the video or press **Esc** in the editor. The viewer asks about unsaved changes before switching videos or quitting.

Notes are plain UTF-8 files next to the video. For example, `M20240925_1819.mp4` uses `M20240925_1819.notes.txt`. Anyone opening the same recording with that file sees the notes. When copying a recording or sharing it through Git, include its notes file. The viewer does not upload or commit anything.

Open [VIDEO_NOTES.md](InputDataSubset/VIDEO_NOTES.md) for all saved notes in the subset. Each entry links to the video and its individual note file by relative path. The viewer rebuilds the overview when opening the collection and after each save. Clearing a note removes its entry. Edit individual notes in the viewer, since the overview is generated. Share the overview and the individual files together.

### Hand speed

When hand and pose tracking are available, the viewer shows a graph for each hand below the timing lanes. Drag either graph to scrub through the same range as Detail. The L and R dots mark the signer's palms, using the average position of the wrist and four knuckles.

The red centre line is the threshold. The trace and palm dot turn green above it, and teal shading marks the interval. At or below the threshold they are red. Gaps indicate missing tracking. Both graphs share a scale with separate linear ranges above and below the centre line.

Speed measures smoothed 2D movement in shoulder widths per second. Adjust **Hand speed threshold** in the sidebar for both hands and subsequent clips in the same session. The default is 1.0, set by `HAND_SPEED_THRESHOLD` in `shared/config.py`.

To add pose and hand tracking to existing recordings, run the following command with the pose and hand models in `.venv/models/`. The root can also be one video. This saves `<video>_hands.npz` beside each video and leaves face landmarks and alignments unchanged.

```powershell
.\.venv\Scripts\python.exe extract_znn_face.py --root .\InputDataSubset --hands-only
```

### Experimental continuous timeline

The third lane starts at frame zero and covers the entire recording. Green blocks are estimated visemes, gray means the model predicts no viseme, and purple indicates missing tracking. Scrub it like either of the original timing lanes.

To regenerate the estimates from the existing Learned exports and landmarks, run this from the project root.

~~~powershell
.\.venv\Scripts\python.exe -m alignment.continuous InputDataSubset
~~~

This writes `continuous.json` beside each recording's method folders. It leaves the original alignments unchanged. Regenerate after changing landmarks or Learned inputs. The viewer can display the saved estimates without training or loading SciPy.

For each recording, the decoder trains on the other recordings' saved predictions. It ignores overlapping, weak and poorly tracked labels. It uses low-motion frames away from cues as approximate background examples. Each viseme needs at least eight model frames across two training recordings. The decoder uses lip opening, width, velocity and acceleration at 25 Hz with the Learned method's three-phase Gaussian states. It can switch between supported visemes and background without reading the target's words or timestamps. These are exploratory estimates, and the background labels have no independent annotation.

## Project layout

- `viewer/` handles playback controls, drawing and timelines.
- `alignment/` contains MediaPipe extraction, Piper integration, reference training and both timing methods.
- `shared/` contains settings, recording discovery, subtitle parsing and data loading.

[Zin in NGT dataset](https://uvaauas.figshare.com/collections/Zin_in_NGT_Dataset/8558478)
