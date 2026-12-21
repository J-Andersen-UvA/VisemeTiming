"""Play recordings and handle keyboard and timeline controls."""

from bisect import bisect_left, bisect_right
from time import perf_counter
import tkinter as tk

import cv2
from PIL import Image, ImageTk

from shared import config
from shared.mouth_data import loadClip
from . import drawing, hand_speed, timeline
from .notes import NotesPanel


def annotationJump(starts, ends, frameIndex, direction):
    if direction > 0:
        index = bisect_right(starts, frameIndex)
    else:
        index = bisect_left(starts, frameIndex) - 1
        if index >= 0 and frameIndex < ends[index]:
            index -= 1
    return starts[index] if 0 <= index < len(starts) else frameIndex


class Viewer:
    def __init__(self, root):
        self.root = root
        self.showOverlay = True
        self.timer = None
        self.clip = None
        self.paused = True
        self.dragLane = None
        sidebar = tk.Frame(root, bg="#232629")
        sidebar.pack(side="right", fill="y")
        self.notes = NotesPanel(sidebar, self.pause)
        self.notes.pack(fill="both", expand=True)
        self.threshold = config.HAND_SPEED_THRESHOLD
        self.speedControls = tk.Frame(sidebar, bg=sidebar["bg"], padx=16, pady=10)
        tk.Label(self.speedControls, text="Hand speed threshold", font=("Segoe UI", 11, "bold"),
                 bg=sidebar["bg"], fg="#f4f6f7").pack(anchor="w")
        self.speedValue = tk.Label(self.speedControls, font=("Segoe UI", 10),
                                   bg=sidebar["bg"], fg="#a6d9cd")
        self.speedValue.pack(anchor="w")
        self.slider = tk.Scale(self.speedControls, from_=.1, to=6, resolution=.05,
                               orient="horizontal", showvalue=False, sliderlength=16,
                               bg="#91ddc6", activebackground="#b7eadb", troughcolor="#15181a",
                               bd=0, highlightthickness=0, command=self.adjustThreshold)
        self.slider.set(self.threshold)
        self.slider.pack(fill="x", pady=(8, 4))
        self.adjustThreshold(self.threshold)
        controls = tk.Frame(root, bg="#232629", padx=8, pady=6)
        controls.pack(side="bottom", fill="x")
        self.playButton = tk.Button(controls, width=8, command=self.toggle, relief="flat")
        self.playButton.pack(side="left", padx=4)
        tk.Button(controls, text="Next video", command=lambda: self.leave(True),
                  relief="flat").pack(side="right", padx=4)
        tk.Label(controls, text="Space  Play / pause      ← →  Jump      L  Lips      N  Next      Esc  Quit",
                 bg=controls["bg"], fg="#c1c8cc", font=("Segoe UI", 9)).pack(expand=True)
        self.canvas = tk.Canvas(root, bg="#181818", highlightthickness=0, takefocus=True)
        self.canvas.pack(fill="both", expand=True)
        self.image = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Configure>", self.resize)
        self.canvas.bind("<Button-1>", self.scrub)
        self.canvas.bind("<B1-Motion>", self.scrub)
        self.canvas.bind("<ButtonRelease-1>", self.endDrag)
        self.canvas.bind("<space>", lambda event: self.toggle())
        self.canvas.bind("<Left>", lambda event: self.jump(-1))
        self.canvas.bind("<Right>", lambda event: self.jump(1))
        self.canvas.bind("<l>", self.toggleOverlay)
        self.canvas.bind("<n>", lambda event: self.leave(True))
        root.bind("<Control-s>", self.save)
        root.bind("<Escape>", self.escape)
        root.protocol("WM_DELETE_WINDOW", lambda: self.leave(False))
        root.minsize(720, 440)
        root.update_idletasks()
        frameHeight = config.SOURCE_SIZE[1] + 2 * timeline.TIMELINE_HEIGHT + 3 * timeline.PILOT_HEIGHT
        frameHeight += 2 * hand_speed.HEIGHT
        height = min(frameHeight, root.winfo_screenheight() - 150)
        width = round(height * config.SOURCE_SIZE[0] / frameHeight) + self.notes.winfo_reqwidth()
        root.geometry(f"{min(width, root.winfo_screenwidth() - 50)}x{height + controls.winfo_reqheight()}")

    def adjustThreshold(self, value):
        self.threshold = float(value)
        self.speedValue.configure(text=f"{self.threshold:.2f} shoulder widths/s")
        if self.clip is not None and self.paused:
            self.render()

    def play(self, clip, media, collection=None):
        self.clip = clip
        self.index = clip.firstFrame
        self.starts, self.ends = zip(*clip.annotationFrames)
        self.full = (0, len(clip.frames) - 1)
        self.zoom = self.detail()
        self.dragLane = None
        self.nextVideo = False
        self.notes.open(media, collection)
        if clip.motion is not None:
            self.speedControls.pack(side="bottom", fill="x", before=self.notes)
        else:
            self.speedControls.pack_forget()
        self.root.title(f"{media.name}  —  Viseme Timing")
        self.canvas.focus_set()
        self.resume()
        self.root.mainloop()
        self.clip = None
        return self.nextVideo

    def detail(self):
        return timeline.detailRange(self.index, self.clip.fps, len(self.clip.frames))

    def leave(self, nextVideo):
        self.pause()
        if self.notes.canLeave():
            self.nextVideo = nextVideo
            self.root.quit()

    def save(self, event):
        self.notes.save()
        return "break"

    def escape(self, event):
        if event.widget is self.notes.editor:
            self.canvas.focus_set()
        else:
            self.leave(False)
        return "break"

    def pause(self):
        self.paused = True
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.playButton.configure(text="Play")

    def resume(self):
        self.canvas.focus_set()
        self.paused = False
        self.playButton.configure(text="Pause")
        self.started = perf_counter()
        self.startIndex = self.index
        self.tick()

    def toggle(self):
        self.canvas.focus_set()
        if self.paused:
            if self.index == self.full[1]:
                self.index = 0
            self.resume()
        else:
            self.pause()

    def tick(self):
        self.timer = None
        elapsed = perf_counter() - self.started
        self.index = min(self.full[1], self.startIndex + int(elapsed * self.clip.fps))
        self.render()
        if self.index == self.full[1]:
            self.pause()
        else:
            deadline = self.started + (self.index - self.startIndex + 1) / self.clip.fps
            self.timer = self.root.after(max(1, round(1000 * (deadline - perf_counter()))), self.tick)

    def toggleOverlay(self, event):
        self.showOverlay = not self.showOverlay
        self.render()

    def jump(self, direction):
        self.pause()
        self.index = annotationJump(self.starts, self.ends, self.index, direction)
        self.zoom = self.detail()
        self.render()

    def scrub(self, event):
        self.canvas.focus_set()
        x = (event.x - self.left) / self.scale
        y = (event.y - self.top) / self.scale
        if self.dragLane is None:
            if not (0 <= x < self.width and config.SOURCE_SIZE[1] <= y < self.height):
                return
            self.pause()
            self.dragLane = "full" if y < config.SOURCE_SIZE[1] + timeline.TIMELINE_HEIGHT else "detail"
        frameRange = self.full if self.dragLane == "full" else self.zoom
        self.index = timeline.timelineFrame(x, self.width, frameRange)
        if self.dragLane == "full":
            self.zoom = self.detail()
        self.render()

    def endDrag(self, event):
        if self.dragLane is not None:
            self.scrub(event)
            self.dragLane = None

    def resize(self, event):
        if self.clip is not None:
            self.render()

    def render(self):
        if not self.zoom[0] <= self.index <= self.zoom[1]:
            self.zoom = self.detail()
        frame = drawing.drawPlayback(self.clip, self.index, self.zoom, self.showOverlay, self.threshold)
        self.height, self.width = frame.shape[:2]
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.scale = min(w / self.width, h / self.height)
        size = (max(1, round(self.width * self.scale)), max(1, round(self.height * self.scale)))
        self.left, self.top = (w - size[0]) // 2, (h - size[1]) // 2
        if size != (self.width, self.height):
            interpolation = cv2.INTER_AREA if self.scale < 1 else cv2.INTER_LINEAR
            frame = cv2.resize(frame, size, interpolation=interpolation)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.root)
        self.canvas.coords(self.image, self.left, self.top)
        self.canvas.itemconfigure(self.image, image=self.photo)


def showRandomSamples(n=5, category=None, pilot=False, pilotFile=None, comparePilotFile=None):
    sources = config.clipSources(category, pilot, pilotFile, comparePilotFile)
    viewer = None
    clipsShown = 0
    foundSource = False
    try:
        for source in sources:
            foundSource = True
            clip = loadClip(source)
            if clip is None:
                continue
            if viewer is None:
                viewer = Viewer(config.createWindow())
            label = "SRT sign cues" if clip.colour else "ELAN mouth annotations"
            print(f"{source.media.name} | {clip.fps:g} fps | {len(clip.annotations)} {label}")
            clipsShown += 1
            if not viewer.play(clip, source.media, source.collection) or clipsShown >= n:
                break
            del clip
    finally:
        if viewer is not None:
            viewer.root.destroy()
    if foundSource and not clipsShown:
        print("No clips with matching annotations and sufficient lip tracking were found.")
