"""Label the clips with the keyboard: 1 still, 2 small, 3 head, 4 unsure.

    .venv/Scripts/python calibration/threshold_clips/label_gui.py               # the first 102 clips -> labels_3class.csv
    .venv/Scripts/python calibration/threshold_clips/label_gui.py validation    # 40 new clips (set5) -> labels_validation.csv
    .venv/Scripts/python calibration/threshold_clips/label_gui.py validation2   # 64 new clips (set6) -> labels_validation2.csv

    .venv/Scripts/python calibration/threshold_clips/label_gui.py rescore       # 111 old clips, four classes -> labels_4class_old.csv
    .venv/Scripts/python calibration/threshold_clips/label_gui.py new4          # 150 new clips (set7), four classes -> labels_4class_new.csv
    .venv/Scripts/python calibration/threshold_clips/label_gui.py check8        # 59 baseline clips (set8), four classes -> labels_4class_set8.csv
    .venv/Scripts/python calibration/threshold_clips/label_gui.py detailed      # 40 detailed clips (set_det, top + bottom view), four classes -> labels_4class_det.csv

rescore, new4, check8 and detailed use 1 quiet, 2 antennae / legs only, 3 small head movement, 4 clear head / body movement, 5 unclear.

Plays one clip at a time, in shuffled order, without showing animal, phase or pixel count. Only the judged
stretch counts (green frame); 1 s before and after is shown. It loops until you press a key.
Every key press is saved at once; close the window any time and start again to continue.
Some clips come a second time at the end, to see how repeatable the labels are.
"""
import random
import sys
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk

HERE = Path(__file__).resolve().parent
MODE = sys.argv[1] if len(sys.argv) > 1 else "first"
OUT_NAME, SETS, N_REPEAT = {"first": ("labels_3class.csv", ["new", "set2", "set3", "set4"], 10),
                            "validation": ("labels_validation.csv", ["set5"], 4),
                            "validation2": ("labels_validation2.csv", ["set6"], 12),
                            "rescore": ("labels_4class_old.csv", [], 0),
                            "new4": ("labels_4class_new.csv", ["set7"], 20),
                            "check8": ("labels_4class_set8.csv", ["set8"], 8),
                            "detailed": ("labels_4class_det.csv", ["set_det"], 6)}[MODE]
OUT = HERE / OUT_NAME
BANNER = {"new": 50, "set2": 50, "set3": 50, "set4": 50, "set5": 50, "set6": 50, "set7": 50, "set8": 50, "set_det": 50}     # height (px) of the text strip in the files
FOUR = MODE in ("rescore", "new4", "check8", "detailed")
NAMES = ({"1": "quiet", "2": "limbs", "3": "small_head", "4": "clear", "5": "unclear"} if FOUR else
         {"1": "still", "2": "small", "3": "big", "4": "unsure"})
HELP = ("1 quiet      2 antennae / legs only      3 small head movement      4 clear head / body movement      5 unclear\n"
        "3 = head ends near where it started (less than half a head width), trunk still.  Curled: if the head end is hidden, 5" if FOUR else
        "1 no movement      2 small: only antennae or feet      3 head moves (even if the rest is still) or more      4 unclear")
cv2.setNumThreads(1)
FPS, PAD, MAX_W, MAX_H = 15, 15, 1000, 720
COLS = ["set", "clip", "repeat", "label", "labelled_at"]


def playlist():
    """(set, clip, repeat) in a fixed shuffled order; the repeats come last."""
    if MODE == "rescore":
        return [(r.set, r[2], 0) for r in pd.read_csv(HERE / "rescore_list.csv").itertuples()]
    c = [(s, f.name) for s in SETS for f in sorted((HERE / s).glob("*.mp4"))]
    rng = random.Random(7)
    rng.shuffle(c)
    if MODE == "new4":                                   # the repeats are added once the first pass is done
        return [(s, f, 0) for s, f in c]
    again = rng.sample(c, min(N_REPEAT, len(c)))
    return [(s, f, 0) for s, f in c] + [(s, f, 1) for s, f in again]


def load(s, name):
    """Frames (grey, text strip and overlay removed) and, per frame, whether it belongs to the judged stretch."""
    cap, frames, judge, b = cv2.VideoCapture(str(HERE / s / name)), [], [], BANNER[s]
    while True:
        ok, im = cap.read()
        if not ok:
            break
        top = im[:b].astype(int)                                # the judged stretch has yellow text in the strip
        judge.append(int(((top[..., 2] > 150) & (top[..., 0] < 110)).sum()) > 30)
        im = im[b:, :im.shape[1] // 2] if s == "new" else im[b:]
        frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))     # kept small; enlarged only when shown
    cap.release()
    j = np.flatnonzero(judge)
    if not len(j):
        raise ValueError(f"no judged stretch found in {s}/{name}")
    a, e = max(j[0] - PAD, 0), min(j[-1] + PAD + 1, len(frames))
    return frames[a:e], [j[0] <= i <= j[-1] for i in range(a, e)]


def repeats(done):
    """new4: after the first pass, clips to score again; mostly antennae / legs and small head movements."""
    rng, out = random.Random(8), []
    for lab, n in (("limbs", 8), ("small_head", 8), ("clear", 2), ("quiet", 2)):
        c = sorted(k for k, v in done.items() if k[2] == 0 and v[0] == lab)
        out += rng.sample(c, min(n, len(c)))
    rng.shuffle(out)
    return [(s, f, 1) for s, f, _ in out]


class App:
    def __init__(self, root):
        self.root, self.list, self.job = root, playlist(), None
        d = pd.read_csv(OUT, dtype=str) if OUT.exists() else pd.DataFrame(columns=COLS)
        self.done = {(r.set, r.clip, int(r.repeat)): (r.label, r.labelled_at) for r in d.itertuples()}
        root.title("Label movement")
        root.configure(bg="#111")
        self.head = tk.Label(root, font=("Segoe UI", 14), fg="white", bg="#111")
        self.head.pack(pady=4)
        self.view = tk.Label(root, bg="#111", bd=0, highlightthickness=6)
        self.view.pack()
        tk.Label(root, font=("Segoe UI", 13), fg="#ddd", bg="#111", justify="center", text=(
            HELP + "\n"
            "Space: replay      Backspace: previous clip      S: slow / normal      Esc: save and close")).pack(pady=6)
        self.slow = False
        root.bind("<Key>", self.key)
        self.extend()
        self.i = next((k for k, c in enumerate(self.list) if c not in self.done), len(self.list))
        self.show()

    def extend(self):
        """new4: add the repeats when every clip has a label; fixed from then on (first labels may change later)."""
        if MODE != "new4" or self.list[-1][2] or any(c not in self.done for c in self.list):
            return
        f = OUT.with_name("repeats_new4.csv")
        if not f.exists():
            pd.DataFrame(repeats(self.done), columns=["set", "clip", "repeat"]).to_csv(f, index=False)
        self.list += [(r.set, r[2], int(r.repeat)) for r in pd.read_csv(f).itertuples()]

    def show(self):
        if self.job:
            self.root.after_cancel(self.job)
            self.job = None
        if self.i >= len(self.list):
            self.head.config(text="All clips are labelled. Thank you! You can close the window.")
            self.view.config(image="")
            return
        s, f, r = self.list[self.i]
        self.frames, self.judge = load(s, f)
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
        self.job = self.root.after(max(1, int((3000 if self.slow else 1000) / FPS - 1000 * (time.perf_counter() - t0))), self.tick)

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
        elif c in NAMES and c and self.seen:                  # ignored until the judged stretch has started
            self.done[self.list[self.i]] = (NAMES[c], datetime.now().isoformat(timespec="seconds"))
            self.save()
            self.extend()
            self.i += 1
            self.show()

    def save(self):
        d = pd.DataFrame([(*k, *v) for k, v in self.done.items()], columns=COLS)
        tmp = OUT.with_suffix(".tmp")
        d.to_csv(tmp, index=False)
        tmp.replace(OUT)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
