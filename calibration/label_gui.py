"""Label the clips of one set with the keyboard (03_calibration.ipynb, step 4).

    python calibration/label_gui.py <set folder> [--who NAME]     # -> <set folder>/labels_<NAME>.csv

1 quiet   2 antennae / legs only   3 small head movement   4 clear head / body movement   5 unclear
(3 = the head ends near where it started, less than half a head width, trunk still; curled with the head hidden: 5).

Plays one clip at a time, in shuffled order, without showing animal, phase or pixel count. Only the judged stretch
counts (green frame, "JUDGE NOW"); CONTEXT_S before and after is shown. It loops until you press a key, and keys are
ignored until the judged stretch has been shown once. Every key press is saved at once: close the window any time
and start again to continue. REPEAT_FRAC of the clips come a second time at the end, to see how repeatable you are.
Several people: each with their own --who; 03_calibration.ipynb compares them.
"""
import argparse
import random
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk

NAMES = {"1": "quiet", "2": "limbs", "3": "small_head", "4": "clear", "5": "unclear"}
HELP = ("1 quiet      2 antennae / legs only      3 small head movement      4 clear head / body movement      5 unclear\n"
        "3 = head ends near where it started (less than half a head width), trunk still.  Curled: if the head end is hidden, 5")
BANNER, FPS, PAD, MAX_W, MAX_H = 50, 15, 15, 1000, 720
REPEAT_FRAC = 0.1
COLS = ["clip", "repeat", "label", "labelled_at"]
cv2.setNumThreads(1)


def playlist(folder):
    """(clip, repeat) in a fixed shuffled order; the repeats come last."""
    c = sorted(f.name for f in folder.glob("*.mp4"))
    rng = random.Random(7)
    rng.shuffle(c)
    again = rng.sample(c, int(round(REPEAT_FRAC * len(c))))
    return [(f, 0) for f in c] + [(f, 1) for f in again]


def load(path):
    """Frames (grey, text strip removed) and, per frame, whether it belongs to the judged stretch (yellow text)."""
    cap, frames, judge = cv2.VideoCapture(str(path)), [], []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        top = im[:BANNER].astype(int)
        judge.append(int(((top[..., 2] > 150) & (top[..., 0] < 110)).sum()) > 30)
        frames.append(cv2.cvtColor(im[BANNER:], cv2.COLOR_BGR2GRAY))
    cap.release()
    j = np.flatnonzero(judge)
    if not len(j):
        raise ValueError(f"no judged stretch found in {path}")
    a, e = max(j[0] - PAD, 0), min(j[-1] + PAD + 1, len(frames))
    return frames[a:e], [j[0] <= i <= j[-1] for i in range(a, e)]


class App:
    def __init__(self, root, folder, out):
        self.root, self.folder, self.out, self.job = root, folder, out, None
        self.list = playlist(folder)
        d = pd.read_csv(out, dtype=str) if out.exists() else pd.DataFrame(columns=COLS)
        self.done = {(r.clip, int(r.repeat)): (r.label, r.labelled_at) for r in d.itertuples()}
        root.title(f"Label movement - {folder.name}")
        root.configure(bg="#111")
        self.head = tk.Label(root, font=("Segoe UI", 14), fg="white", bg="#111")
        self.head.pack(pady=4)
        self.view = tk.Label(root, bg="#111", bd=0, highlightthickness=6)
        self.view.pack()
        tk.Label(root, font=("Segoe UI", 13), fg="#ddd", bg="#111", justify="center", text=(
            HELP + "\nSpace: replay      Backspace: previous clip      S: slow / normal      Esc: save and close")).pack(pady=6)
        self.slow = False
        root.bind("<Key>", self.key)
        self.i = next((k for k, c in enumerate(self.list) if c not in self.done), len(self.list))
        self.show()

    def show(self):
        if self.job:
            self.root.after_cancel(self.job)
            self.job = None
        if self.i >= len(self.list):
            self.head.config(text="All clips are labelled. Thank you! You can close the window.")
            self.view.config(image="")
            return
        self.frames, self.judge = load(self.folder / self.list[self.i][0])
        self.k, self.seen = 0, False
        self.tick()

    def tick(self):
        t0 = time.perf_counter()
        j = self.judge[self.k]
        self.seen |= j
        im = self.frames[self.k]
        z = min(MAX_W / im.shape[1], MAX_H / im.shape[0])
        self.img = ImageTk.PhotoImage(Image.fromarray(cv2.resize(im, None, fx=z, fy=z)))
        self.view.config(image=self.img, highlightbackground="#2ecc40" if j else "#333")
        old = self.done.get(self.list[self.i])
        self.head.config(text=f"clip {self.i + 1} of {len(self.list)}   " + ("JUDGE NOW" if j else "context")
                         + (f"   (your label: {old[0]})" if old else ""), fg="#2ecc40" if j else "#999")
        self.k = (self.k + 1) % len(self.frames)
        wait = (3000 if self.slow else 1000) / FPS - 1000 * (time.perf_counter() - t0)
        self.job = self.root.after(max(1, int(wait)), self.tick)

    def key(self, e):
        c = e.char
        if e.keysym == "Escape":
            self.root.destroy()
        elif e.keysym == "BackSpace" and self.i > 0:
            self.i -= 1
            self.show()
        elif self.i >= len(self.list):
            return
        elif e.keysym == "space":
            self.k = 0
        elif c.lower() == "s":
            self.slow = not self.slow
        elif c in NAMES and c and self.seen:
            self.done[self.list[self.i]] = (NAMES[c], datetime.now().isoformat(timespec="seconds"))
            self.save()
            self.i += 1
            self.show()

    def save(self):
        d = pd.DataFrame([(*k, *v) for k, v in self.done.items()], columns=COLS)
        tmp = self.out.with_suffix(".tmp")
        d.to_csv(tmp, index=False)
        tmp.replace(self.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--who", default="me", help="your name: labels_<who>.csv")
    a = ap.parse_args()
    if not any(a.folder.glob("*.mp4")):
        raise SystemExit(f"no clips in {a.folder}")
    root = tk.Tk()
    App(root, a.folder, a.folder / f"labels_{a.who}.csv")
    root.mainloop()
