"""Editable notes shared through a UTF-8 text file beside each recording."""

from pathlib import Path
from tempfile import NamedTemporaryFile
import tkinter as tk
from tkinter import messagebox, ttk


def readNotes(path):
    try:
        return path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return ""


def writeNotes(path, text):
    # A failed write must never truncate the previous notes.
    stream = NamedTemporaryFile(dir=path.parent, prefix=".notes-", suffix=".tmp",
                                mode="w", encoding="utf-8", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(text)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class NotesPanel(tk.Frame):
    def __init__(self, parent, pause):
        super().__init__(parent, bg="#232629", padx=16, pady=14)
        tk.Label(self, text="Video notes", font=("Segoe UI", 14, "bold"),
                 bg=self["bg"], fg="#f4f6f7").pack(anchor="w")
        self.filename = tk.Label(self, bg=self["bg"], fg="#a6d9cd", wraplength=265,
                                 justify="left", font=("Segoe UI", 10))
        self.filename.pack(anchor="w", pady=(2, 14))
        field = tk.Frame(self, bg="#15181a")
        field.pack(fill="both", expand=True)
        self.editor = tk.Text(field, wrap="word", undo=True, width=28, height=6,
                              font=("Segoe UI", 11), bg=field["bg"], fg="#f4f6f7",
                              insertbackground="#ffffff", selectbackground="#34675c",
                              padx=10, pady=9, spacing2=2, relief="flat", borderwidth=0,
                              highlightbackground="#484e51", highlightcolor="#77ceb7",
                              highlightthickness=1)
        scroll = ttk.Scrollbar(field, command=self.editor.yview)
        self.editor.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.editor.pack(fill="both", expand=True)
        self.editor.bind("<FocusIn>", lambda event: pause())
        self.editor.bind("<<Modified>>", self.changed)
        self.status = tk.Label(self, bg=self["bg"], fg="#c1c8cc", font=("Segoe UI", 9),
                               wraplength=265, justify="left")
        self.status.pack(anchor="w", pady=(8, 8))
        self.button = tk.Button(self, text="Save notes    Ctrl+S", command=self.save,
                                relief="flat", bg="#91ddc6", fg="#132620", disabledforeground="#43665d",
                                activebackground="#b7eadb", font=("Segoe UI", 10, "bold"), pady=6)
        self.button.pack(fill="x")
        self.original = ""

    def open(self, media):
        self.path = media.with_suffix(".notes.txt")
        self.filename.configure(text=media.name)
        self.editor.configure(state="normal")
        self.editor.delete("1.0", "end")
        try:
            self.original = readNotes(self.path)
        except (OSError, UnicodeError) as error:
            self.original = ""
            self.editor.configure(state="disabled")
            self.status.configure(text=f"Cannot read notes: {error}")
        else:
            self.editor.insert("1.0", self.original)
            self.editor.mark_set("insert", "1.0")
            self.editor.yview_moveto(0)
            self.status.configure(text="Saved" if self.original else "No notes yet")
        self.editor.edit_reset()
        self.editor.edit_modified(False)
        self.button.configure(state="disabled")

    def text(self):
        return self.editor.get("1.0", "end-1c")

    def changed(self, event):
        if self.editor.edit_modified():
            self.editor.edit_modified(False)
            dirty = self.text() != self.original
            self.button.configure(state="normal" if dirty else "disabled")
            self.status.configure(text="Unsaved changes" if dirty else "No unsaved changes")

    def save(self):
        text = self.text()
        if text == self.original:
            return True
        try:
            current = readNotes(self.path)
            if current != self.original and current != text:
                if not messagebox.askyesno(
                        "Notes changed elsewhere",
                        f"{self.path.name} changed since you opened it. Replace the other edits with yours?",
                        default="no", parent=self):
                    return False
            writeNotes(self.path, text)
        except (OSError, UnicodeError) as error:
            messagebox.showerror("Could not save notes", f"{self.path}\n\n{error}", parent=self)
            return False
        self.original = text
        self.button.configure(state="disabled")
        self.status.configure(text="Saved")
        return True

    def canLeave(self):
        if self.text() == self.original:
            return True
        answer = messagebox.askyesnocancel(
            "Unsaved notes", f"Save changes to {self.path.name} before leaving?", parent=self)
        return answer is not None and (not answer or self.save())
