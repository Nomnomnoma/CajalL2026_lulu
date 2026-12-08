"""Motion features of every piece of at most 7 s of one video, for the head / not-head model (millipedes).

Reads all frames (15 fps) once; changes nothing in analysis/. Pieces: the movements of states.py (from the existing
pixel_change results) and, between them, stretches of at most 7 s. Each piece is measured with the 2 s before it,
in the rectangle around the ROI (+5 px), as in the labelled clips.
"""
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

import config as C
import states as T
from video_io import FFMPEG, sample_frames

W, H, LAG = C.WORK_WIDTH, C.WORK_HEIGHT, 30
COLS = ["peak2", "med2", "net", "circ", "solid", "peak02", "peak05", "fast", "active", "low"]


def windows(px):
    """[(first sample, samples, state)] covering the video; stretches shorter than 3 s between movements are left out."""
    st, tb = T.classify(px)
    out = [(int(r.s), int(r.n), r.state) for r in tb.itertuples()]
    still = (st.values == "still")
    e = np.flatnonzero(np.diff(np.r_[0, still.astype(int), 0]))
    for a, b in zip(e[::2], e[1::2]):
        cut = list(range(a, b, 14)) + [b]
        if len(cut) > 2 and cut[-1] - cut[-2] < 6:
            del cut[-2]
        out += [(s, t - s, "still") for s, t in zip(cut[:-1], cut[1:]) if t - s >= 6]
    return sorted(out)


def mask(a, b, th=12):
    d = a.astype(np.int16) - b
    n = d.size
    m = float(np.partition(d, (n // 2 - 1, n // 2), axis=None)[[n // 2 - 1, n // 2]].mean()) if n % 2 == 0 else float(np.partition(d, n // 2, axis=None)[n // 2])
    return (np.abs(d - m) > th).astype(np.uint8)


def shape(m):
    cl = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(cl, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return 1.0, 1.0
    b = max(cs, key=cv2.contourArea)
    ar, p, h = cv2.contourArea(b), cv2.arcLength(b, True), cv2.contourArea(cv2.convexHull(b))
    return (4 * np.pi * ar / p ** 2 if p else 1.0), (ar / h if h else 1.0)


class Box:
    """One animal: collects the features of its windows while frames stream in."""
    def __init__(self, poly, win):
        p = np.asarray(poly)
        (x0, y0), (x1, y1) = p.min(0) - 5, p.max(0) + 5
        self.r = (max(y0, 0), min(y1, H), max(x0, 0), min(x1, W))
        self.win = [(int(sample_frames(s - 4)), int(sample_frames(s + n - 1)), s, n, k) for s, n, k in win if s >= 4]
        self.i, self.buf, self.rows, self.f3, self.f8 = 0, {}, [], {}, {}
        self.start, self.a2, self.best = {}, [], None
        self.first = None

    def frame(self, k, full):
        y0, y1, x0, x1 = self.r
        f = cv2.GaussianBlur(full[y0:y1, x0:x1], (3, 3), 0)
        self.buf[k] = f
        self.buf.pop(k - LAG - 1, None)
        if k - 3 in self.buf:
            self.f3[k] = int(mask(f, self.buf[k - 3]).sum())
        if k - 8 in self.buf:
            self.f8[k] = int(mask(f, self.buf[k - 8]).sum())
        for j in range(self.i, min(self.i + 3, len(self.win))):      # windows may overlap by the 2 s lead-in
            if self.win[j][0] == k:
                self.start[j] = f
        if self.i >= len(self.win):
            return
        j0, j1, s, n, st = self.win[self.i]
        if k >= j0 + LAG and (k - j0 - LAG) % 3 == 0 and k <= j1 and k - LAG in self.buf:
            m = mask(f, self.buf[k - LAG])
            c = int(m.sum())
            if not self.a2 or c > max(self.a2):
                self.best = m
            self.a2.append(c)
        if k == j1:
            if self.i in self.start and self.a2:
                p3 = max(self.f3[t] for t in range(j0 + 3, j1 + 1))
                v8 = np.array([self.f8[t] for t in range(j0 + 8, j1 + 1)])
                circ, sol = shape(self.best)
                pk = max(self.a2)
                low = int(mask(f, self.buf[k - LAG], 6).sum())
                self.rows.append((s, n, st, pk, float(np.median(self.a2)), int(mask(f, self.start[self.i]).sum()), circ, sol, p3, int(v8.max()),
                                  p3 / max(pk, 1), float((v8 >= 20).mean()), low))
            self.start.pop(self.i, None)
            self.i += 1
            self.a2, self.best = [], None
            keep = k - 200
            for d in (self.f3, self.f8):
                for t in [t for t in d if t < keep]:
                    del d[t]


def run(species, recording, stem, max_frames=None, extra=()):
    # extra: [(roi, first sample, samples)] measured as well, returned with state "extra"
    d = C.folder(species, recording)
    pc = pd.read_parquet(d / "analysis" / "pixel_change" / (stem + ".parquet"))
    assert pc["segment"].nunique() == 1
    segs = json.loads((d / "analysis" / "rois.json").read_text())[stem + ".avi"]
    assert len(segs) == 1 and ("work_width" not in pc or (pc["work_width"].dropna() == W).all())   # not shrunk
    boxes = {}
    for roi, poly in segs[0]["rois"].items():
        x = pd.Series(pc[roi + "__changed_px"].values, index=pd.DatetimeIndex(pc["time"]))
        assert x.index.is_monotonic_increasing and (pc["sample"].values == np.arange(len(pc))).all()
        boxes[roi] = Box(poly, windows(x))
    for i, (roi, s, n) in enumerate(extra):
        boxes[f"{roi}|{i}"] = Box(segs[0]["rois"][roi], [(s, n, "extra")])
    cmd = [FFMPEG, "-v", "error", "-i", str(d / (stem + ".avi")), "-vsync", "0", "-vf", f"scale={W}:{H}:flags=area,format=gray",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * 16)
    k, tic = 0, time.time()
    with ThreadPoolExecutor(len(boxes)) as ex:
        while max_frames is None or k < max_frames:
            b = p.stdout.read(W * H)
            if len(b) < W * H:
                break
            f = np.frombuffer(b, np.uint8).reshape(H, W)
            list(ex.map(lambda q: q.frame(k, f), [q for q in boxes.values() if q.i < len(q.win) and k >= q.win[q.i][0] - 40]))
            k += 1
            if k % 90000 == 0:
                print(f"{k / 54000:.1f} h of video in {(time.time() - tic) / 60:.1f} min", flush=True)
    p.stdout.close()
    p.kill()
    p.wait()
    out = pd.concat([pd.DataFrame(q.rows, columns=["s0", "n", "state"] + COLS).assign(roi=r) for r, q in boxes.items()], ignore_index=True)
    return out, k, time.time() - tic
