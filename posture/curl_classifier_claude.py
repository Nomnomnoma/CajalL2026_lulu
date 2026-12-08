#!/usr/bin/env python3
"""
curl_classifier_claude.py - posture scoring of millipedes (or other animals) in chambers
from long top-view videos: Curling / Non-curling / Intermediate / No millipede.

Method in one paragraph
    A small set of frames is sampled evenly over the recording (equal time strata) and the
    chamber of every animal is cut out, reduced (JPEG, max 256 px) and labelled by hand.
    Each image is turned into a 576-number description by a frozen, ImageNet-pretrained
    MobileNetV3-Small network (averaged over 4 rotations, so the description does not depend
    on the animal's orientation). A logistic-regression classifier is trained on these
    descriptions. Its accuracy is estimated by cross-validation in which whole time blocks
    are held out (neighbouring frames are never split between training and test). The
    classifier then scores one frame per interval (default every 10 s) of every video, for
    every animal, and the results are merged per animal over all videos, with the times of
    Non-curling -> Curling and Curling -> Non-curling transitions.

Workflow (each step can be run alone; everything is stored in ONE project folder)
    setup     draw one rectangle per animal chamber, name the animals (e.g. millipede1..4)
    sample    choose TOTAL photos per animal over all selected videos (or per hour); one pass per video
    enrich    too few labels of a class (all animals together): extra photos from a random other
              video, chosen by a preliminary model (also offered automatically by 'train')
    label     label the photos with the keyboard (1 Curl, 2 Non-curl, 3 Intermediate, 4 No millipede)
    check     label counts + contact sheets per class (look for labelling mistakes)
    train     train the classifier (asks first if a class is short: more photos / ignore / continue);
              cross-validated accuracy, confusion matrix, errors sheet
    predict   score videos (files / folders / wildcards); resumable; checkpoints while running
    review    spot-check random predictions by hand -> agreement on new videos (+ more labels)
    report    rebuild the merged per-animal CSVs, transitions and plots (no video decoding)
    actogram  double-plotted actogram per animal (days top to bottom) + chi-square periodogram

Run without arguments for a menu, or e.g.:
    python curl_classifier_claude.py setup   --video "F:/Data/Iule/x.avi" --prefix millipede
    python curl_classifier_claude.py sample  --video "F:/Data/Iule/baseline/*.avi" --total 100 --workers 3
    python curl_classifier_claude.py label
    python curl_classifier_claude.py train
    python curl_classifier_claude.py predict --video "F:/Data/Iule/baseline/*.avi"
Requirements: Python 3.9+, numpy, pandas, opencv-python, scikit-learn, joblib, matplotlib,
torch + torchvision (CPU is enough).
"""
import argparse
import csv
import datetime as dt
import glob
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

VERSION = "claude-1.0"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PROJECT = SCRIPT_DIR / "curl_claude_project"

# ---- classes ------------------------------------------------------------------------------
CLASSES = ["Curling", "Non-curling", "Intermediate", "No millipede"]
KEYS = {  # keyboard -> class
    ord("1"): "Curling", ord("c"): "Curling", ord("C"): "Curling",
    ord("2"): "Non-curling", ord("n"): "Non-curling", ord("N"): "Non-curling",
    ord("3"): "Intermediate", ord("i"): "Intermediate", ord("I"): "Intermediate",
    ord("4"): "No millipede", ord("m"): "No millipede", ord("M"): "No millipede",
}
UNKNOWN = "Unknown"            # prediction below the probability threshold (not a label)
STATES = CLASSES + [UNKNOWN]
COLORS = {"Curling": "#e69f00", "Non-curling": "#377eb8", "Intermediate": "#009e73",
          "No millipede": "#555555", UNKNOWN: "#c8c8c8"}
POSTURE = ("Curling", "Non-curling")          # states used for transitions

# ---- defaults (stored in project.json at setup; edit there or override on the command line)
DEFAULT_SETTINGS = {
    "image_max_side": 256,      # saved photos and scored crops are reduced to this size (px)
    "jpeg_quality": 80,         # JPEG quality of saved photos (crops are scored the same way)
    "per_hour": 20,             # training photos per hour per animal (asked in a dialog)
    "interval_s": 10.0,         # one scored frame per interval
    "threshold": 0.6,           # top probability below this -> "Unknown"
    "min_run": 2,               # a posture must last >= min_run intervals to count as a state
    "cv_block_s": 600,          # cross-validation holds out whole 10-min blocks
    "checkpoint_min": 60,       # contact sheet + running proportions every N min of video
    "batch_size": 32,           # crops per neural-network batch
    "total_per_animal": 100,    # default of the sampling dialog (all selected videos together)
    "min_per_class": 20,        # fewer labels than this (all animals together) -> shortage dialog
    "enrich_per_class": 40,     # photos added per short class from a random other video
    "enrich_min_sep_s": 60,     # enrichment photos of one animal at least this far apart
    "enrich_min_video_h": 0.5,  # random video for extra photos must be at least this long (skip test clips)
    "ignored_classes": [],      # classes chosen to be ignored (not trained, never predicted)
}
ENCODER_ID = "mobilenet_v3_small_IMAGENET1K_V1_sq224_rot4mean"
LABEL_FIELDS = ["sample_id", "id", "video_key", "video_name", "frame", "time_s", "datetime",
                "label", "source", "labeled_at", "image"]
PRED_FIELDS = (["id", "video_name", "video_key", "interval", "frame", "start_s", "end_s",
                "sample_s", "start_datetime", "end_datetime", "sample_datetime", "label",
                "top_class", "top_prob", "decision"] + ["p_" + c for c in CLASSES])
VIDEO_FIELDS = ["video_key", "video_path", "video_name", "size", "fps", "frames", "width",
                "height", "duration_h", "start_datetime", "clock_source", "status", "updated"]


# =========================================================================================
# Small utilities
# =========================================================================================
def now():
    return dt.datetime.now().isoformat(sep=" ", timespec="seconds")


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as h:
        h.write(text)
        h.flush()
        os.fsync(h.fileno())
    os.replace(tmp, path)


def write_csv(path, rows, fields):
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    atomic_write(path, out.getvalue())


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def imwrite_jpg(path, img, quality):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise OSError(f"Cannot encode {path}")
    buf.tofile(str(path))          # works with non-ASCII Windows paths


def imread(path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image {path}")
    return img


def reduce_crop(crop, max_side, quality):
    """Reduce a chamber crop exactly as the saved training photos are reduced
    (resize + JPEG round trip), so that training and scoring see the same image quality."""
    h, w = crop.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        crop = cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def video_key(video):
    """Path-independent video identifier (file name + size), so a moved drive still matches."""
    p = Path(video)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", p.stem).strip("_")[:70]
    return f"{stem}_{p.stat().st_size % 16**6:06x}"


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(s)).strip("_")


def montage(images, captions, out_path, cols=8, tile=170, title=None):
    """Contact sheet of images with captions (used for all visual checks)."""
    if not images:
        return
    rows = math.ceil(len(images) / cols)
    top = 30 if title else 0
    sheet = np.full((top + rows * (tile + 22), cols * tile, 3), 30, np.uint8)
    for k, (img, cap) in enumerate(zip(images, captions)):
        r, c = divmod(k, cols)
        h, w = img.shape[:2]
        s = tile / max(h, w)
        im = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))))
        y0, x0 = top + r * (tile + 22), c * tile
        sheet[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
        cv2.putText(sheet, str(cap)[:34], (x0 + 3, y0 + tile + 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (235, 235, 235), 1, cv2.LINE_AA)
    if title:
        cv2.putText(sheet, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    imwrite_jpg(out_path, sheet, 85)


# =========================================================================================
# Tk dialogs (only used when values are not given on the command line)
# =========================================================================================
def _tk():
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    return tk, root


def pick_videos(multiple=True, title="Choose video(s)"):
    tk, root = _tk()
    from tkinter import filedialog
    try:
        types = [("Video files", "*.avi *.mp4 *.mkv *.mov *.m4v *.h264"), ("All files", "*.*")]
        if multiple:
            return list(filedialog.askopenfilenames(title=title, filetypes=types))
        f = filedialog.askopenfilename(title=title, filetypes=types)
        return [f] if f else []
    finally:
        root.destroy()


def ask_int(title, prompt, initial, lo, hi):
    tk, root = _tk()
    from tkinter import simpledialog
    try:
        return simpledialog.askinteger(title, prompt, parent=root, initialvalue=initial, minvalue=lo, maxvalue=hi)
    finally:
        root.destroy()


def ask_string(title, prompt, initial=""):
    tk, root = _tk()
    from tkinter import simpledialog
    try:
        return simpledialog.askstring(title, prompt, parent=root, initialvalue=initial)
    finally:
        root.destroy()


def allocate_total(hours, total):
    """Split `total` photos over videos in proportion to their length (largest remainder)."""
    hours = np.asarray(hours, float)
    if total <= 0 or hours.sum() <= 0:
        return [0] * len(hours)
    raw = total * hours / hours.sum()
    out = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - out))[: int(total - out.sum())]:
        out[i] += 1
    return out.tolist()


def ask_sampling(videos_hours, n_ids, default_total, default_per_hour):
    """Dialog: TOTAL photos per animal over all selected videos (default), or photos per hour.
    Shows video lengths and the resulting numbers live. Returns ("total"|"per_hour", value)."""
    import tkinter as tk
    root = tk.Tk()
    root.title("Training photos")
    root.attributes("-topmost", True)
    hours = [h for _, h in videos_hours]
    total_h = sum(hours)
    lines = "\n".join(f"  {name}: {h:.2f} h" for name, h in videos_hours[:15])
    if len(videos_hours) > 15:
        lines += f"\n  ... and {len(videos_hours) - 15} more"
    tk.Label(root, justify="left", font=("Segoe UI", 10),
             text=f"{len(videos_hours)} video(s) to sample:\n{lines}\n"
                  f"Total: {total_h:.2f} h   |   animals: {n_ids}\n").pack(padx=14, pady=(12, 0), anchor="w")
    mode = tk.StringVar(value="total")
    v_total, v_hour = tk.StringVar(value=str(default_total)), tk.StringVar(value=str(default_per_hour))
    f1 = tk.Frame(root); f1.pack(padx=14, anchor="w")
    tk.Radiobutton(f1, text="TOTAL photos per animal over all videos: ", variable=mode, value="total",
                   font=("Segoe UI", 10, "bold")).pack(side="left")
    e1 = tk.Entry(f1, textvariable=v_total, width=8, font=("Segoe UI", 11)); e1.pack(side="left")
    f2 = tk.Frame(root); f2.pack(padx=14, anchor="w")
    tk.Radiobutton(f2, text="or photos per HOUR per animal:                ", variable=mode, value="per_hour",
                   font=("Segoe UI", 10)).pack(side="left")
    e2 = tk.Entry(f2, textvariable=v_hour, width=8, font=("Segoe UI", 11)); e2.pack(side="left")
    info = tk.Label(root, justify="left", font=("Segoe UI", 10))
    info.pack(padx=14, pady=8, anchor="w")
    result = {"v": None}

    def counts():
        if mode.get() == "total":
            return allocate_total(hours, int(float(v_total.get())))
        r = float(v_hour.get())
        return [max(1, round(h * r)) for h in hours]

    def update(*_):
        try:
            c = counts()
            per_id = sum(c)
            info.config(fg="black", text=(
                f"= {per_id} photos per animal, {min(c)}-{max(c)} per video (proportional to length)\n"
                f"= {per_id * n_ids} photos to label in total ({n_ids} animals)\n"
                f"Labelling ~10-20 photos/min -> ~{per_id * n_ids / 15:.0f} min\n"
                + ("WARNING: < 30 photos per animal is usually too few." if per_id < 30 else "")))
        except ValueError:
            info.config(fg="red", text="Enter a number.")

    def ok(*_):
        try:
            v = float(v_total.get() if mode.get() == "total" else v_hour.get())
            if v > 0:
                result["v"] = (mode.get(), v)
                root.destroy()
        except ValueError:
            pass

    for var in (mode, v_total, v_hour):
        var.trace_add("write", update)
    update()
    bf = tk.Frame(root); bf.pack(pady=(0, 12))
    tk.Button(bf, text="OK", width=10, command=ok).pack(side="left", padx=6)
    tk.Button(bf, text="Cancel", width=10, command=root.destroy).pack(side="left", padx=6)
    root.bind("<Return>", ok)
    e1.focus_set()
    root.mainloop()
    return result["v"]


def ask_shortage(short, counts, minimum, ignorable):
    """Dialog when a class has too few labels (all animals together). Returns enrich/ignore/continue."""
    lines = "\n".join(f"  {c}: {counts.get(c, 0)} labels (minimum {minimum})" for c in short)
    ign = ", ".join(ignorable) if ignorable else "none (Curling / Non-curling cannot be ignored)"
    k = ask_int("Too few labels", f"Too few labelled photos (all animals together):\n{lines}\n\n"
                f"1 = get more photos of these classes from a RANDOM other video\n"
                f"     (frames most likely to show them are chosen), then label and train again\n"
                f"2 = IGNORE the class(es) - not trained, never predicted: {ign}\n"
                f"3 = train anyway with what there is", 1, 1, 3)
    return {1: "enrich", 2: "ignore", 3: "continue"}.get(k)


# =========================================================================================
# Project
# =========================================================================================
class Project:
    def __init__(self, folder):
        self.dir = Path(folder).expanduser().resolve()
        self.file = self.dir / "project.json"
        self.cfg = json.loads(self.file.read_text(encoding="utf-8")) if self.file.exists() else None

    # paths ------------------------------------------------------------------------------
    labels_csv = property(lambda s: s.dir / "labels.csv")
    videos_csv = property(lambda s: s.dir / "videos.csv")
    samples_dir = property(lambda s: s.dir / "samples")
    model_dir = property(lambda s: s.dir / "model")
    pred_dir = property(lambda s: s.dir / "predictions")
    parts_dir = property(lambda s: s.dir / "predictions" / "_parts")
    plots_dir = property(lambda s: s.dir / "plots")
    qc_dir = property(lambda s: s.dir / "qc")

    def require(self):
        if self.cfg is None:
            sys.exit(f"No project in {self.dir}. Run the 'setup' step first.")
        return self

    def save(self):
        atomic_write(self.file, json.dumps(self.cfg, indent=2))

    @property
    def ids(self):
        return [a["id"] for a in self.cfg["animals"]]

    def s(self, key):
        return self.cfg["settings"].get(key, DEFAULT_SETTINGS[key])   # older projects: defaults

    # videos -----------------------------------------------------------------------------
    def videos(self):
        return {r["video_key"]: r for r in read_csv(self.videos_csv)}

    def register_video(self, video, recording_start=None):
        """Open the video, check size, find its clock; store it in videos.csv."""
        video = Path(video).expanduser().resolve()
        if not video.is_file():
            raise FileNotFoundError(video)
        key = video_key(video)
        vids = self.videos()
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise IOError(f"Cannot open {video}")
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if not (fps > 0 and n > 0):
            raise ValueError(f"{video.name}: no valid fps / frame count")
        if [w, h] != self.cfg["frame_size"]:
            raise ValueError(f"{video.name}: size {w}x{h} differs from the project ({self.cfg['frame_size']}). "
                             "The chambers cannot be reused: make a new project for this camera setup.")
        old = vids.get(key, {})
        timers_new = old.get("clock_source") not in (None, "Timers.txt") and timers_file(video).exists()
        if old.get("start_datetime") and not recording_start and not timers_new:
            start, source = old["start_datetime"], old["clock_source"]
        else:
            start, source = find_clock(video, recording_start)
        row = dict(video_key=key, video_path=str(video), video_name=video.name, size=video.stat().st_size,
                   fps=fps, frames=n, width=w, height=h, duration_h=round(n / fps / 3600, 4),
                   start_datetime=start, clock_source=source, status=old.get("status", "registered"),
                   updated=now())
        vids[key] = row
        write_csv(self.videos_csv, list(vids.values()), VIDEO_FIELDS)
        return row

    def set_status(self, key, status):
        vids = self.videos()
        vids[key]["status"], vids[key]["updated"] = status, now()
        write_csv(self.videos_csv, list(vids.values()), VIDEO_FIELDS)

    # labels -----------------------------------------------------------------------------
    def labels(self):
        return read_csv(self.labels_csv)

    def save_labels(self, rows):
        write_csv(self.labels_csv, rows, LABEL_FIELDS)

    def update_labels(self, changed, add_new=False):
        """Write the labels of `changed` rows into labels.csv AS IT IS ON DISK NOW (matched by
        sample_id). Rows deleted meanwhile are not brought back, rows added meanwhile are kept,
        so two open windows cannot overwrite each other's work."""
        disk = self.labels()
        idx = {r["sample_id"]: r for r in disk}
        for r in changed:
            d = idx.get(r["sample_id"])
            if d is not None:
                d["label"], d["labeled_at"] = r["label"], r["labeled_at"]
            elif add_new:
                disk.append({k: r.get(k, "") for k in LABEL_FIELDS})
                idx[r["sample_id"]] = disk[-1]
        self.save_labels(disk)

    def missing_images(self):
        rows = self.labels()
        return rows, [r for r in rows if not (self.dir / r["image"]).exists()]

    def clean_missing(self, quiet=False):
        """Drop UNLABELLED rows whose photo file no longer exists. Labelled rows with a missing
        photo are kept (their label is valuable): 'repair' re-extracts the photo from the video."""
        rows, miss = self.missing_images()
        if not miss:
            return 0, 0
        gone = {r["sample_id"] for r in miss if not r["label"]}
        if gone:
            self.save_labels([r for r in rows if r["sample_id"] not in gone])
        n_lab = sum(1 for r in miss if r["label"])
        if not quiet:
            if gone:
                print(f"Removed {len(gone)} unlabelled entries whose photo file no longer exists.")
            if n_lab:
                print(f"WARNING: {n_lab} LABELLED photos are missing on disk. They are not used until you "
                      f"run 'repair' (re-extracts them from the videos; labels are kept).")
        return len(gone), n_lab


# =========================================================================================
# Clock: real time of every frame
# =========================================================================================
TIMERS_RE = re.compile(r"^\s*(\d+)\s+(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.\d+)")


def timers_file(video):
    p = Path(video)
    return p.with_name(p.stem + "_Timers.txt")


def read_timers(video):
    """Per-frame times from the PiCamera recorder's <video>_Timers.txt (or None)."""
    tf = timers_file(video)
    if not tf.exists():
        return None
    times = []
    with tf.open(encoding="utf-8", errors="ignore") as h:
        for line in h:
            m = TIMERS_RE.match(line)
            if m:
                times.append(m.group(2))
    if not times:
        return None
    return pd.to_datetime(pd.Series(times), format="%Y-%m-%d_%H-%M-%S.%f").to_numpy("datetime64[ms]")


def clock_from_filename(video):
    m = re.search(r"(?<!\d)(\d{4}-\d{2}-\d{2})[T_ ](\d{2})[-:](\d{2})[-:](\d{2})(?:[-_.](\d{1,6}))?(?!\d)",
                  Path(video).name)
    if not m:
        return None
    d, H, M, S, frac = m.groups()
    try:
        return dt.datetime.fromisoformat(f"{d} {H}:{M}:{S}.{(frac or '0').ljust(6, '0')}")
    except ValueError:
        return None


def find_clock(video, explicit=None):
    """Start time of the first frame: --recording-start > Timers.txt > file name > dialog."""
    if explicit:
        return dt.datetime.fromisoformat(explicit).isoformat(sep=" ", timespec="milliseconds"), "manual"
    t = read_timers(video)
    if t is not None:
        return str(pd.Timestamp(t[0]).isoformat(sep=" ", timespec="milliseconds")), "Timers.txt"
    c = clock_from_filename(video)
    if c is not None:
        return c.isoformat(sep=" ", timespec="milliseconds"), "filename+frame/fps"
    while True:
        v = ask_string("Recording start", f"{Path(video).name}\nhas no Timers.txt and no time in its name.\n"
                       "Enter the CAMERA time of the first frame (YYYY-MM-DD HH:MM:SS.mmm):")
        if v is None:
            raise ValueError("A recording start time is required (use --recording-start).")
        try:
            return dt.datetime.fromisoformat(v.strip()).isoformat(sep=" ", timespec="milliseconds"), "manual"
        except ValueError:
            pass


def frame_clock(vrow):
    """Absolute datetime64[ms] of every frame of a registered video."""
    n, fps = int(vrow["frames"]), float(vrow["fps"])
    if vrow["clock_source"] == "Timers.txt":
        t = read_timers(vrow["video_path"])
        if t is not None:
            if len(t) >= n:
                return t[:n]
            extra = t[-1] + (np.arange(1, n - len(t) + 1) * 1000 / fps).astype("timedelta64[ms]")
            return np.concatenate([t, extra])
    t0 = np.datetime64(pd.Timestamp(vrow["start_datetime"]).to_datetime64(), "ms")
    return t0 + (np.arange(n) * 1000 / fps).astype("timedelta64[ms]")


def fmt_dt(x, ms=True):
    if x is None or np.isnat(x):
        return ""
    s = str(pd.Timestamp(x).isoformat(sep=" ", timespec="milliseconds"))
    return s if ms else s[:19]


# =========================================================================================
# Fast sequential frame reader
# =========================================================================================
def read_frames(video, targets, label="", every_pct=5):
    """Yield (frame_index, frame) for the sorted target frames, reading the video ONCE from
    start to end. grab() decodes without colour conversion; retrieve() only for targets.
    (Seeking with CAP_PROP_POS_FRAMES was >100x slower on the PiCamera AVI files.)"""
    targets = sorted(set(int(t) for t in targets))
    if not targets:
        return
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"Cannot open {video}")
    last = targets[-1]
    p, i, t0, next_pct = 0, 0, time.time(), every_pct
    try:
        while p < len(targets) and cap.grab():
            if i == targets[p]:
                ok, frame = cap.retrieve()
                yield i, (frame if ok else None)
                p += 1
            i += 1
            if 100 * i / (last + 1) >= next_pct:
                el = time.time() - t0
                print(f"  {label} {100 * i / (last + 1):5.1f}%  ({i / el:.0f} frames/s, "
                      f"~{max(0, last - i) / max(i / el, 1e-9) / 60:.1f} min left)", flush=True)
                next_pct += every_pct
        for t in targets[p:]:          # video ended early
            yield t, None
    finally:
        cap.release()


# =========================================================================================
# Step 1: setup
# =========================================================================================
def cmd_setup(prj, a):
    if prj.cfg is not None and not a.force:
        sys.exit(f"A project already exists in {prj.dir}. Use another --project or --force.")
    videos = [a.video] if a.video else pick_videos(False, "Choose a video to draw the chambers on")
    if not videos:
        return
    video = Path(videos[0]).expanduser().resolve()
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    frame = None
    for _, f in read_frames(video, [min(n - 1, 300)], "setup frame", every_pct=101):
        frame = f
    if frame is None:
        sys.exit("Cannot read a frame.")
    count = a.animals or ask_int("Animals", "How many animals / chambers? (1-8)", 4, 1, 8)
    if not count:
        return
    prefix = a.prefix or ask_string("Animal names", "Name prefix (IDs become prefix1, prefix2, ...)", "millipede")
    if not prefix:
        return
    H, W = frame.shape[:2]
    scale = min(1.0, 1400 / W, 850 / H)
    view = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy()
    animals = []
    for k in range(1, count + 1):
        aid = f"{safe_name(prefix)}{k}"
        win = f"Draw chamber of {aid} ({k}/{count}), ENTER = ok, ESC = cancel"
        x, y, w, h = cv2.selectROI(win, view, fromCenter=False, showCrosshair=False)
        cv2.destroyAllWindows()
        if w <= 0 or h <= 0:
            sys.exit("Cancelled - nothing saved.")
        X, Y = int(round(x / scale)), int(round(y / scale))
        Wd, Hd = min(W - X, int(round(w / scale))), min(H - Y, int(round(h / scale)))
        animals.append(dict(id=aid, x=X, y=Y, w=Wd, h=Hd))
        cv2.rectangle(view, (int(x), int(y)), (int(x + w), int(y + h)), (40, 220, 40), 2)
        cv2.putText(view, aid, (int(x) + 4, int(y) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 220, 40), 2)
    prj.dir.mkdir(parents=True, exist_ok=True)
    prj.cfg = dict(version=VERSION, created=now(), classes=CLASSES, animals=animals,
                   frame_size=[W, H], setup_video=str(video), settings=dict(DEFAULT_SETTINGS))
    prj.save()
    big = frame.copy()
    for an in animals:
        cv2.rectangle(big, (an["x"], an["y"]), (an["x"] + an["w"], an["y"] + an["h"]), (40, 220, 40), 3)
        cv2.putText(big, an["id"], (an["x"] + 6, an["y"] + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 220, 40), 3)
    imwrite_jpg(prj.dir / "chambers.jpg", big, 85)
    prj.register_video(video, a.recording_start)
    print(f"Project created: {prj.dir}\n  animals: {', '.join(prj.ids)}\n  check: {prj.dir / 'chambers.jpg'}")


# =========================================================================================
# Step 2: sample training photos
# =========================================================================================
def strata_frames(n_frames, n_samples, rng, exclude=()):
    """One random frame in each of n_samples equal time strata (avoiding already used frames)."""
    out, exclude = [], set(exclude)
    for i in range(n_samples):
        lo, hi = i * n_frames // n_samples, max(i * n_frames // n_samples + 1, (i + 1) * n_frames // n_samples)
        for _ in range(20):
            f = rng.randrange(lo, hi)
            if f not in exclude:
                break
        out.append(f)
    return sorted(set(out))


def _extract_photos(job):
    """Worker: read one video once and save the chamber photos of the given frames.
    Returns the new labels.csv rows. Runs in a separate process with --workers > 1."""
    prj_dir, animals, side, quality, vr, frames, source = job
    prj_dir = Path(prj_dir)
    clock = frame_clock(vr)
    t_rel = (clock - clock[0]) / np.timedelta64(1, "s")
    rows = []
    for f, frame in read_frames(vr["video_path"], frames, f"extracting {vr['video_name'][:40]}", every_pct=20):
        if frame is None:
            continue
        stamp = pd.Timestamp(clock[f]).strftime("%Y-%m-%d_%H-%M-%S-%f")[:-3]
        for an in animals:
            crop = frame[an["y"]:an["y"] + an["h"], an["x"]:an["x"] + an["w"]]
            rel = f"samples/{an['id']}/{an['id']}_{stamp}_f{f:07d}.jpg"
            imwrite_jpg(prj_dir / rel, reduce_crop(crop, side, 100), quality)
            rows.append(dict(sample_id=f"{vr['video_key']}_f{f:07d}_{an['id']}", id=an["id"],
                             video_key=vr["video_key"], video_name=vr["video_name"], frame=f,
                             time_s=round(float(t_rel[f]), 3), datetime=fmt_dt(clock[f]), label="",
                             source=source, labeled_at="", image=rel))
    return vr["video_name"], rows


def run_extraction(prj, jobs, workers):
    rows = prj.labels()
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
            for fut in as_completed([ex.submit(_extract_photos, j) for j in jobs]):
                name, new = fut.result()
                rows += new
                prj.save_labels(rows)                 # saved after every finished video
                print(f"  done: {name} ({len(new)} photos)", flush=True)
    else:
        for j in jobs:
            name, new = _extract_photos(j)
            rows += new
            prj.save_labels(rows)
            print(f"  done: {name} ({len(new)} photos)", flush=True)
    return rows


def discard_unlabelled(prj):
    """Remove photos that were sampled but never labelled (files + rows); labelled ones are kept."""
    rows = prj.labels()
    keep = [r for r in rows if r["label"]]
    drop = [r for r in rows if not r["label"]]
    for r in drop:
        try:
            (prj.dir / r["image"]).unlink()
        except FileNotFoundError:
            pass
    prj.save_labels(keep)
    print(f"Discarded {len(drop)} unlabelled photos; kept {len(keep)} labelled photos.")


def cmd_sample(prj, a):
    prj.require()
    prj.clean_missing()
    n_unl = sum(1 for r in prj.labels() if not r["label"])
    if getattr(a, "discard_unlabelled", False):
        discard_unlabelled(prj)
    elif n_unl and not getattr(a, "keep_unlabelled", False):
        tk, root = _tk()
        from tkinter import messagebox
        try:
            ans = messagebox.askyesnocancel(
                "Unlabelled photos", f"{n_unl} photos from earlier sampling are not labelled yet.\n\n"
                "YES = delete them first (labelled photos are kept), then sample anew\n"
                "NO = keep them and ADD the new photos\nCANCEL = stop", parent=root)
        finally:
            root.destroy()
        if ans is None:
            return
        if ans:
            discard_unlabelled(prj)
    files = expand_videos(a.video) if a.video else pick_videos(True, "Choose video(s) to sample training photos from")
    if not files:
        return
    vrows = []
    for v in files:
        try:
            vrows.append(prj.register_video(v, a.recording_start))
        except Exception as e:
            print(f"SKIP {v}: {e}")
    if not vrows:
        return
    hours = [float(r["duration_h"]) for r in vrows]
    if a.total:
        choice = ("total", a.total)
    elif a.per_hour:
        choice = ("per_hour", a.per_hour)
    else:
        choice = ask_sampling([(r["video_name"], h) for r, h in zip(vrows, hours)], len(prj.ids),
                              prj.s("total_per_animal"), prj.s("per_hour"))
    if not choice:
        return
    mode, value = choice
    if mode == "total":
        counts = allocate_total(hours, int(value))
        prj.cfg["settings"]["total_per_animal"] = int(value)
    else:
        counts = [max(1, round(h * value)) for h in hours]
        prj.cfg["settings"]["per_hour"] = value
    prj.save()
    have = {(r["video_key"], int(r["frame"])) for r in prj.labels()}
    rng = random.Random(a.seed)
    jobs = []
    for vr, k in zip(vrows, counts):
        if k <= 0:
            print(f"{vr['video_name']}: 0 photos (too short for its share)")
            continue
        used = {f for (vk, f) in have if vk == vr["video_key"]}
        frames = strata_frames(int(vr["frames"]), k, rng, used)
        print(f"{vr['video_name']}: {float(vr['duration_h']):.2f} h -> {len(frames)} frames x {len(prj.ids)} animals")
        jobs.append((str(prj.dir), prj.cfg["animals"], prj.s("image_max_side"), prj.s("jpeg_quality"),
                     vr, frames, "sample"))
    print(f"\nTotal: {sum(len(j[5]) for j in jobs)} frames per animal; reading {len(jobs)} video(s) "
          f"with {max(1, a.workers)} worker(s)")
    run_extraction(prj, jobs, max(1, a.workers))
    print(f"\nPhotos saved in {prj.samples_dir}\nNext: python curl_classifier_claude.py label")


# =========================================================================================
# Step 3: labelling UI (also used by 'review')
# =========================================================================================
BUTTONS = [(15, "1 Curl", "Curling"), (215, "2 Non-curl", "Non-curling"),
           (415, "3 Intermediate", "Intermediate"), (615, "4 No millipede", "No millipede")]


def _label_canvas(img, header, counts):
    disp = cv2.resize(img, None, fx=2.4, fy=2.4, interpolation=cv2.INTER_LINEAR)
    if disp.shape[0] > 620:
        s = 620 / disp.shape[0]
        disp = cv2.resize(disp, None, fx=s, fy=s)
    W = max(820, disp.shape[1] + 20)
    canvas = np.full((disp.shape[0] + 150, W, 3), 25, np.uint8)
    x0 = (W - disp.shape[1]) // 2
    canvas[150:150 + disp.shape[0], x0:x0 + disp.shape[1]] = disp
    for r, line in enumerate(header):
        cv2.putText(canvas, line, (12, 24 + 24 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)
    for x, txt, cls in BUTTONS:
        col = tuple(int(COLORS[cls][i:i + 2], 16) for i in (5, 3, 1))     # hex -> BGR
        cv2.rectangle(canvas, (x, 98), (x + 190, 138), col, -1)
        cv2.putText(canvas, f"{txt} ({counts.get(cls, 0)})", (x + 8, 124), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def label_ui(prj, todo, rows_all, title="label", on_save=None):
    """Keyboard / mouse labelling of the rows in `todo` (dicts with id, datetime, image).
    Labels are written into the dicts and saved after every answer."""
    win = f"CURL {title} | 1 Curl  2 Non-curl  3 Intermediate  4 No millipede"
    clicks = []

    def mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and 98 <= y <= 138:
            for bx, _, cls in BUTTONS:
                if bx <= x <= bx + 190:
                    clicks.append(cls)

    history, i = [], 0
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, mouse)
    while i < len(todo):
        r = todo[i]
        if not (prj.dir / r["image"]).exists():          # deleted meanwhile: skip it
            i += 1
            continue
        img = imread(prj.dir / r["image"])
        counts = {}
        for x in rows_all:
            if x["id"] == r["id"] and x["label"] in CLASSES:
                counts[x["label"]] = counts.get(x["label"], 0) + 1
        header = [f"{r['id']}  |  {r['datetime']}  |  photo {i + 1} / {len(todo)}",
                  "keys: 1/C Curl  2/N Non-curl  3/I Intermediate  4/M No millipede",
                  "SPACE skip   B undo   Q/ESC save and quit      (counts for this animal in brackets)"]
        cv2.imshow(win, _label_canvas(img, header, counts))
        clicks.clear()
        while True:
            key = cv2.waitKeyEx(40)
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                cv2.destroyAllWindows()
                return False
            cls = clicks.pop(0) if clicks else None
            if cls is None and key < 0:
                continue
            k = key & 0xFF if key >= 0 else -1
            if cls is None and k in (ord("q"), ord("Q"), 27):
                cv2.destroyAllWindows()
                return False
            if cls is None and k in (ord("b"), ord("B")):
                if history:
                    j = history.pop()
                    todo[j]["label"], todo[j]["labeled_at"] = "", ""
                    on_save and on_save()
                    i = j
                break
            if cls is None and k == 32:
                i += 1
                break
            cls = cls or KEYS.get(k)
            if cls:
                r["label"], r["labeled_at"] = cls, now()
                history.append(i)
                on_save and on_save()
                i += 1
                break
    cv2.destroyAllWindows()
    return True


def cmd_label(prj, a):
    prj.require()
    prj.clean_missing()
    rows = [r for r in prj.labels() if (prj.dir / r["image"]).exists()]
    todo = [r for r in rows if not r["label"]]
    if a.relabel:
        todo = [r for r in rows if r["label"] == a.relabel]
    if not todo:
        print("Nothing to label. Run 'sample' first (or --relabel CLASS to revisit a class).")
        return
    random.Random(a.seed).shuffle(todo)          # random order: no drift over time / animals
    print(f"{len(todo)} photos to label. Saved after every answer; ESC to stop, rerun to continue.")
    done = label_ui(prj, todo, rows, "label", on_save=lambda: prj.update_labels(todo))
    prj.update_labels(todo)
    cmd_check(prj, a)
    if not done:
        print("Paused. Rerun 'label' to continue.")


def _reextract(job):
    """Worker: re-create missing photos of one video (one sequential pass)."""
    prj_dir, animals, side, quality, video_path, items = job
    by_frame = {}
    for f, aid, rel in items:
        by_frame.setdefault(f, []).append((aid, rel))
    amap = {a["id"]: a for a in animals}
    done = 0
    for f, frame in read_frames(video_path, list(by_frame), f"re-extracting {Path(video_path).name[:40]}", every_pct=10):
        if frame is None:
            continue
        for aid, rel in by_frame[f]:
            an = amap[aid]
            crop = frame[an["y"]:an["y"] + an["h"], an["x"]:an["x"] + an["w"]]
            imwrite_jpg(Path(prj_dir) / rel, reduce_crop(crop, side, 100), quality)
            done += 1
    return Path(video_path).name, done


def cmd_repair(prj, a):
    """Re-extract photos that are listed in labels.csv but missing on disk (labelled ones by
    default; --all also unlabelled ones). Labels are not changed."""
    prj.require()
    rows, miss = prj.missing_images()
    if not getattr(a, "all", False):
        miss = [r for r in miss if r["label"]]
    if not miss:
        print("No missing photos to repair.")
        return
    vids = prj.videos()
    jobs, lost = [], []
    for key in sorted({r["video_key"] for r in miss}):
        vr = vids.get(key)
        items = [(int(r["frame"]), r["id"], r["image"]) for r in miss if r["video_key"] == key]
        if vr is None or not Path(vr["video_path"]).exists():
            lost += [r for r in miss if r["video_key"] == key]
            print(f"  video not found for {len(items)} photos: {vr['video_path'] if vr else key}")
            continue
        print(f"  {vr['video_name']}: {len(items)} photos to re-extract")
        jobs.append((str(prj.dir), prj.cfg["animals"], prj.s("image_max_side"), prj.s("jpeg_quality"),
                     vr["video_path"], items))
    workers = max(1, getattr(a, "workers", 1) or 1)
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
            for fut in as_completed([ex.submit(_reextract, j) for j in jobs]):
                name, n = fut.result(); print(f"  done: {name} ({n} photos)")
    else:
        for j in jobs:
            name, n = _reextract(j); print(f"  done: {name} ({n} photos)")
    if lost:
        print(f"{len(lost)} photos could not be repaired (video missing). Move the video back or keep "
              "them out (they are ignored while their file is missing).")


# =========================================================================================
# Step 4: check labels
# =========================================================================================
def cmd_check(prj, a=None):
    prj.require()
    prj.clean_missing(quiet=a is not None and getattr(a, "cmd", "") == "label")
    rows = [r for r in prj.labels() if r["label"] in CLASSES and (prj.dir / r["image"]).exists()]
    if not rows:
        print("No labels yet.")
        return
    df = pd.DataFrame(rows)
    tab = pd.crosstab(df["id"], df["label"]).reindex(columns=CLASSES, fill_value=0)
    tab.loc["TOTAL"] = tab.sum()
    unl = sum(1 for r in prj.labels() if not r["label"])
    print("\nLabel counts (animal x class):\n" + tab.to_string() + f"\nunlabelled: {unl}")
    prj.qc_dir.mkdir(parents=True, exist_ok=True)
    tab.to_csv(prj.qc_dir / "label_counts.csv")
    rng = random.Random(0)
    for c in CLASSES:
        sel = [r for r in rows if r["label"] == c]
        rng.shuffle(sel)
        sel = sel[:48]
        montage([imread(prj.dir / r["image"]) for r in sel], [f"{r['id']} {r['datetime'][11:19]}" for r in sel],
                prj.qc_dir / f"labels_{safe_name(c)}.jpg", title=f"Labelled {c} ({len(sel)} random examples)")
    short, _ = shortage(prj)
    if short:
        print(f"Fewer than {prj.s('min_per_class')} labels (all animals together): {', '.join(short)}. "
              "'train' will offer: more photos from a random other video / ignore the class / continue.")
    if prj.s("ignored_classes"):
        print(f"Ignored classes: {prj.s('ignored_classes')}")
    print(f"Contact sheets: {prj.qc_dir}/labels_<class>.jpg  -> look for photos in the wrong sheet "
          "(fix with: label --relabel <class>).")


# =========================================================================================
# Too few labels of a class: more photos from a random other video, or ignore the class
# =========================================================================================
def class_counts(prj):
    """Labels per class, all animals together."""
    c = {k: 0 for k in CLASSES}
    for r in prj.labels():
        if r["label"] in c:
            c[r["label"]] += 1
    return c


def shortage(prj):
    counts, minimum = class_counts(prj), prj.s("min_per_class")
    return [c for c in CLASSES if c not in prj.s("ignored_classes") and counts[c] < minimum], counts


def candidate_videos(prj):
    """Videos in the folder(s) of the project videos that have no photos yet."""
    sampled = {r["video_key"] for r in prj.labels()}
    folders = sorted({str(Path(v["video_path"]).parent) for v in prj.videos().values()})
    out = []
    for folder in folders:
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            path = os.path.join(folder, f)
            if f.lower().endswith((".avi", ".mp4", ".mkv", ".mov", ".m4v", ".h264")):
                try:
                    if video_key(path) not in sampled:
                        out.append(path)
                except OSError:
                    pass
    return out


def cmd_enrich(prj, a, classes=None):
    """Add photos of rare classes from ONE randomly chosen, not yet sampled video.
    If the class already has >= 2 labels, a preliminary classifier (trained on the current labels)
    scores one frame every interval_s of that video, and the frames with the highest probability
    of the rare class are kept (at least enrich_min_sep_s apart per animal). Otherwise frames are
    taken evenly over the video."""
    prj.require()
    classes = classes or getattr(a, "classes", None) or shortage(prj)[0]
    if not classes:
        print("No class is short of labels.")
        return
    n_per = getattr(a, "enrich_n", None) or prj.s("enrich_per_class")
    # ---- choose the video ---------------------------------------------------------------
    if getattr(a, "enrich_video", None):
        pool = [a.enrich_video]
    else:
        pool = candidate_videos(prj)
        random.Random().shuffle(pool)                  # random choice (not reproducible on purpose)
    vr = None
    for v in pool:
        try:
            r = prj.register_video(v)
        except Exception as e:
            print(f"  not usable: {Path(v).name} ({e})")
            continue
        if float(r["duration_h"]) >= prj.s("enrich_min_video_h") or getattr(a, "enrich_video", None):
            vr = r
            break
    if vr is None:
        picked = pick_videos(False, "No unsampled video found: choose one for extra photos")
        if not picked:
            return
        vr = prj.register_video(picked[0])
    print(f"\nExtra photos for {classes} from: {vr['video_name']} ({float(vr['duration_h']):.2f} h)")
    # ---- preliminary classifier on the current labels -----------------------------------------
    lab = [r for r in prj.labels() if r["label"] in CLASSES and r["label"] not in prj.s("ignored_classes")
           and (prj.dir / r["image"]).exists()]
    cnt = {c: sum(r["label"] == c for r in lab) for c in CLASSES}
    trainable = [c for c in CLASSES if cnt[c] >= 2]
    targeted = [c for c in classes if c in trainable] if len(trainable) >= 2 else []
    uniform = [c for c in classes if c not in targeted]
    new_rows = []
    if targeted:
        enc = Encoder(getattr(a, "device", "auto"))
        rows = [r for r in lab if r["label"] in trainable]
        clf = make_classifier().fit(features_for(prj, rows, enc, prj.s("batch_size")), [r["label"] for r in rows])
        order = list(clf.classes_)
        fps, n = float(vr["fps"]), int(vr["frames"])
        step = max(1, int(round(prj.s("interval_s") * fps)))
        clock = frame_clock(vr)
        t_rel = (clock - clock[0]) / np.timedelta64(1, "s")
        cand = {c: [] for c in targeted}             # (prob, animal, frame, jpeg bytes)
        buf = []
        side, q = prj.s("image_max_side"), prj.s("jpeg_quality")

        def flush():
            if not buf:
                return
            P = clf.predict_proba(enc([b[3] for b in buf]))
            for (aid, f, jpg, _), p in zip(buf, P):
                for c in targeted:
                    cand[c].append((float(p[order.index(c)]), aid, f, jpg))
            buf.clear()

        print(f"  scanning one frame every {prj.s('interval_s'):g} s with a preliminary model "
              f"({len(rows)} labels) ...")
        for f, frame in read_frames(vr["video_path"], range(step // 2, n, step), "scanning", every_pct=10):
            if frame is None:
                continue
            for an in prj.cfg["animals"]:
                crop = frame[an["y"]:an["y"] + an["h"], an["x"]:an["x"] + an["w"]]
                small = reduce_crop(crop, side, 100)
                ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
                buf.append((an["id"], f, jpg, cv2.imdecode(jpg, cv2.IMREAD_COLOR)))
            if len(buf) >= prj.s("batch_size"):
                flush()
        flush()
        taken = set()
        sep = prj.s("enrich_min_sep_s")
        for c in targeted:
            chosen = []
            for prob, aid, f, jpg in sorted(cand[c], key=lambda x: -x[0]):
                if len(chosen) >= n_per:
                    break
                if (aid, f) in taken or any(aid == a2 and abs(t_rel[f] - t_rel[f2]) < sep for _, a2, f2, _ in chosen):
                    continue
                chosen.append((prob, aid, f, jpg))
                taken.add((aid, f))
            for prob, aid, f, jpg in chosen:
                stamp = pd.Timestamp(clock[f]).strftime("%Y-%m-%d_%H-%M-%S-%f")[:-3]
                rel = f"samples/{aid}/{aid}_{stamp}_f{f:07d}.jpg"
                (prj.dir / rel).parent.mkdir(parents=True, exist_ok=True)
                jpg.tofile(str(prj.dir / rel))
                new_rows.append(dict(sample_id=f"{vr['video_key']}_f{f:07d}_{aid}", id=aid, video_key=vr["video_key"],
                                     video_name=vr["video_name"], frame=f, time_s=round(float(t_rel[f]), 3),
                                     datetime=fmt_dt(clock[f]), label="", source=f"enrich:{c}", labeled_at="",
                                     image=rel))
            probs = [x[0] for x in chosen]
            print(f"  {c}: {len(chosen)} photos (preliminary probability {min(probs, default=0):.2f}-"
                  f"{max(probs, default=0):.2f}); they still must be labelled by hand")
        rows_all = prj.labels() + new_rows
        prj.save_labels(rows_all)
    if uniform:
        k = max(1, math.ceil(n_per * len(uniform) / len(prj.ids)))
        used = {int(r["frame"]) for r in prj.labels() if r["video_key"] == vr["video_key"]}
        frames = strata_frames(int(vr["frames"]), k, random.Random(), used)
        print(f"  {uniform}: no / too few labels for a preliminary model -> {len(frames)} frames spread "
              "evenly over the video (all animals)")
        run_extraction(prj, [(str(prj.dir), prj.cfg["animals"], prj.s("image_max_side"), prj.s("jpeg_quality"),
                              vr, frames, "enrich:uniform")], 1)
    print("\nNext: label the new photos ('label'), then 'train' again.")


# =========================================================================================
# Step 5: image features + training
# =========================================================================================
class Encoder:
    """Frozen ImageNet MobileNetV3-Small; features averaged over 0/90/180/270 deg rotations."""

    def __init__(self, device="auto"):
        if os.environ.get("CURL_TEST_ENCODER"):        # offline code test only, not for real data
            self.test, self.id = True, "TEST_pixels16"
            return
        self.test = False
        import torch
        from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
        self.torch, self.id = torch, ENCODER_ID
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        if self.device == "cpu":
            torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        print(f"Loading MobileNetV3-Small (ImageNet) on {self.device} ...", flush=True)
        m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        m.classifier = torch.nn.Identity()
        self.model = m.to(self.device).eval()
        self.mean = torch.tensor([.485, .456, .406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device=self.device)[None, :, None, None]

    def __call__(self, images):
        if self.test:
            f = [np.mean([np.rot90(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (16, 16)), k).ravel()
                          for k in range(4)], 0) for im in images]
            f = np.asarray(f, np.float32)
            return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8)
        torch = self.torch
        sq = []
        for im in images:
            h, w = im.shape[:2]
            s = 224 / max(h, w)
            small = cv2.resize(im, (max(1, round(w * s)), max(1, round(h * s))))
            box = np.full((224, 224, 3), 127, np.uint8)
            y, x = (224 - small.shape[0]) // 2, (224 - small.shape[1]) // 2
            box[y:y + small.shape[0], x:x + small.shape[1]] = small[:, :, ::-1]
            for k in range(4):
                sq.append(np.ascontiguousarray(np.rot90(box, k).transpose(2, 0, 1)))
        x = torch.from_numpy(np.stack(sq)).to(self.device, dtype=torch.float32) / 255
        with torch.inference_mode():
            f = self.model((x - self.mean) / self.std).reshape(len(images), 4, -1).mean(1).cpu().numpy()
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8)


def features_for(prj, rows, enc, batch):
    """Features of labelled photos, cached in model/feature_cache.npz (only new photos computed)."""
    cache_f = prj.model_dir / "feature_cache.npz"
    cache = {}
    if cache_f.exists():
        z = np.load(cache_f, allow_pickle=False)
        if str(z["encoder"]) == enc.id:
            cache = dict(zip(z["keys"].tolist(), z["X"]))
    need = [r for r in rows if r["image"] not in cache]
    for i in range(0, len(need), batch):
        chunk = need[i:i + batch]
        for r, f in zip(chunk, enc([imread(prj.dir / r["image"]) for r in chunk])):
            cache[r["image"]] = f
        print(f"  features {min(i + batch, len(need))}/{len(need)} new photos", flush=True)
    if need:
        prj.model_dir.mkdir(parents=True, exist_ok=True)
        keys = list(cache)
        np.savez_compressed(cache_f, keys=np.array(keys), X=np.stack([cache[k] for k in keys]), encoder=enc.id)
    return np.stack([cache[r["image"]] for r in rows])


def make_classifier():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))


def cmd_train(prj, a):
    prj.require()
    import joblib
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    prj.clean_missing(quiet=True)
    if getattr(a, "reset_ignored", False):
        prj.cfg["settings"]["ignored_classes"] = []
        prj.save()
    if getattr(a, "min_per_class", None):
        prj.cfg["settings"]["min_per_class"] = a.min_per_class
        prj.save()
    short, counts = shortage(prj)
    print("Labels (all animals):", counts, "| ignored:", prj.s("ignored_classes") or "none")
    if short:
        action = getattr(a, "on_shortage", "ask")
        ignorable = [c for c in short if c not in POSTURE]
        if action == "ask":
            action = ask_shortage(short, counts, prj.s("min_per_class"), ignorable)
        if action is None:
            return
        if action == "enrich":
            cmd_enrich(prj, a, short)
            return
        if action == "ignore":
            prj.cfg["settings"]["ignored_classes"] = sorted(set(prj.s("ignored_classes")) | set(ignorable),
                                                            key=CLASSES.index)
            prj.save()
            print(f"Ignored from now on: {prj.s('ignored_classes')} (undo: train --reset-ignored)")
            if set(short) & set(POSTURE):
                print(f"Curling / Non-curling cannot be ignored: training with few labels of "
                      f"{[c for c in short if c in POSTURE]}.")
    ignored = prj.s("ignored_classes")
    prj.clean_missing()
    rows = [r for r in prj.labels() if r["label"] in CLASSES and r["label"] not in ignored
            and (prj.dir / r["image"]).exists()]
    classes = [c for c in CLASSES if c not in ignored and counts[c] >= 3]
    skipped = [c for c in CLASSES if c not in classes and c not in ignored]
    if len(classes) < 2 or not set(POSTURE) <= set(classes):
        sys.exit("Need >= 3 labelled photos of Curling AND Non-curling (more is much better).")
    if skipped:
        print(f"Not trained (< 3 examples): {skipped} - the model will never predict them.")
    rows = [r for r in rows if r["label"] in classes]
    enc = Encoder(a.device)
    X = features_for(prj, rows, enc, prj.s("batch_size"))
    y = np.array([r["label"] for r in rows])
    block = prj.s("cv_block_s")
    groups = np.array([f"{r['video_key']}_{int(float(r['time_s']) // block)}" for r in rows])

    # ---- cross-validation: whole time blocks held out ------------------------------------
    n_groups, min_count = len(set(groups)), min(counts[c] for c in classes)
    k = min(5, n_groups, min_count)
    report_lines = [f"Training report  {now()}", f"labelled photos used: {len(rows)}  classes: {classes}",
                    f"counts: { {c: counts[c] for c in classes} }", f"encoder: {enc.id}", ""]
    proba = np.full((len(y), len(classes)), np.nan)
    if k >= 2:
        if n_groups >= k:
            cv, how = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=a.seed), f"{k}-fold, held-out {block / 60:g}-min blocks"
            splits = cv.split(X, y, groups)
        else:
            cv, how = StratifiedKFold(n_splits=k, shuffle=True, random_state=a.seed), f"{k}-fold (photos, NOT blocks: optimistic)"
            splits = cv.split(X, y)
        for tr, te in splits:
            if len(set(y[tr])) < len(classes):
                continue
            m = make_classifier().fit(X[tr], y[tr])
            order = list(m.classes_)
            proba[np.ix_(te, [classes.index(c) for c in order])] = m.predict_proba(X[te])
        ok = ~np.isnan(proba).any(1)
        pred = np.array(classes)[np.nanargmax(np.where(np.isnan(proba), -1, proba), 1)]
        top = np.nanmax(np.where(np.isnan(proba), -1, proba), 1)
        acc = float((pred[ok] == y[ok]).mean())
        report_lines += [f"Cross-validation ({how}) on {ok.sum()} photos", f"accuracy: {acc:.3f}", "",
                         classification_report(y[ok], pred[ok], labels=classes, zero_division=0)]
        cm = confusion_matrix(y[ok], pred[ok], labels=classes)
        report_lines += ["confusion matrix (rows = true, columns = predicted):",
                         pd.DataFrame(cm, index=classes, columns=classes).to_string(), "",
                         "probability threshold -> fraction kept / accuracy of kept:"]
        for th in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            keep = ok & (top >= th)
            report_lines.append(f"  {th:.1f}: kept {keep.mean():5.1%}  accuracy {(pred[keep] == y[keep]).mean() if keep.any() else float('nan'):.3f}")
        plot_confusion(cm, classes, prj.model_dir / "confusion_matrix.png", f"CV accuracy {acc:.2f} ({how})")
        cvrows = [dict(sample_id=r["sample_id"], id=r["id"], datetime=r["datetime"], image=r["image"],
                       true=y[j], predicted=pred[j] if ok[j] else "", top_prob=round(float(top[j]), 3) if ok[j] else "")
                  for j, r in enumerate(rows)]
        write_csv(prj.model_dir / "cv_predictions.csv", cvrows, list(cvrows[0]))
        wrong = [j for j in range(len(rows)) if ok[j] and pred[j] != y[j]]
        montage([imread(prj.dir / rows[j]["image"]) for j in wrong[:64]],
                [f"T:{y[j][:9]} P:{pred[j][:9]}" for j in wrong[:64]], prj.qc_dir / "cv_errors.jpg",
                title=f"Cross-validation errors ({len(wrong)}) - true (T) vs predicted (P): label mistakes?")
    else:
        acc = None
        report_lines.append("Cross-validation not possible (too few photos / blocks per class).")
    # ---- final model on all labels ---------------------------------------------------------
    final = make_classifier().fit(X, y)
    prj.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(classifier=final, classes=list(final.classes_), encoder_id=enc.id,
                     animals=prj.cfg["animals"], frame_size=prj.cfg["frame_size"],
                     image_max_side=prj.s("image_max_side"), jpeg_quality=prj.s("jpeg_quality"),
                     n_train=len(rows), counts=counts, cv_accuracy=acc, trained=now()),
                prj.model_dir / "classifier.joblib")
    txt = "\n".join(report_lines)
    atomic_write(prj.model_dir / "training_report.txt", txt)
    print("\n" + txt)
    print(f"Model saved: {prj.model_dir / 'classifier.joblib'}")
    print(f"Check: {prj.model_dir / 'confusion_matrix.png'} and {prj.qc_dir / 'cv_errors.jpg'}")


def plot_confusion(cm, classes, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > .5 else "black", fontsize=9)
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted"); ax.set_ylabel("true (manual label)"); ax.set_title(title, fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


# =========================================================================================
# Step 6: predict
# =========================================================================================
def expand_videos(items, exts=(".avi", ".mp4", ".mkv", ".mov", ".m4v", ".h264")):
    items = items if isinstance(items, (list, tuple)) else [items]
    out = []
    for it in items:
        if os.path.isdir(it):
            out += [os.path.join(it, f) for f in sorted(os.listdir(it)) if f.lower().endswith(exts)]
        else:
            out += sorted(glob.glob(it)) or ([it] if os.path.exists(it) else [])
    return out


def load_model(prj):
    import joblib
    f = prj.model_dir / "classifier.joblib"
    if not f.exists():
        sys.exit("No trained model. Run 'train' first.")
    m = joblib.load(f)
    if m["animals"] != prj.cfg["animals"]:
        sys.exit("The model was trained with other chambers. Retrain ('train').")
    return m


def cmd_predict(prj, a):
    prj.require()
    files = expand_videos(a.video) if a.video else pick_videos(True, "Choose video(s) to score (same camera setup)")
    if not files:
        return
    model = load_model(prj)
    enc = Encoder(a.device)
    if enc.id != model["encoder_id"]:
        sys.exit("Encoder differs from the one used for training. Retrain.")
    interval = a.interval or prj.s("interval_s")
    threshold = a.threshold if a.threshold is not None else prj.s("threshold")
    for v in files:
        try:
            vr = prj.register_video(v, a.recording_start)
        except Exception as e:
            print(f"SKIP {v}: {e}")
            continue
        predict_video(prj, vr, model, enc, interval, threshold, a.overwrite)
    cmd_report(prj, a)


def predict_video(prj, vr, model, enc, interval, threshold, overwrite=False):
    key, fps, n = vr["video_key"], float(vr["fps"]), int(vr["frames"])
    ids, animals = prj.ids, prj.cfg["animals"]
    part = prj.parts_dir / f"{key}.csv"
    meta_f = prj.parts_dir / f"{key}.json"
    meta = dict(interval_s=interval, threshold=threshold, model_trained=model["trained"], frames=n)
    if part.exists() and not overwrite:
        old = json.loads(meta_f.read_text()) if meta_f.exists() else None
        if old != meta:
            print(f"{vr['video_name']}: settings or model changed since the last run -> rescoring.")
            part.unlink()
    if overwrite and part.exists():
        part.unlink()
    atomic_write(meta_f, json.dumps(meta, indent=2))
    step = max(1, int(round(interval * fps)))
    bins = math.ceil(n / step)
    done = set()
    if part.exists():
        cnt = {}
        for r in read_csv(part):
            cnt[int(r["interval"])] = cnt.get(int(r["interval"]), 0) + 1
        done = {k for k, c in cnt.items() if c == len(ids)}
        if len(done) == bins:
            print(f"{vr['video_name']}: already scored ({bins} intervals). Use --overwrite to rescore.")
            prj.set_status(key, "complete")
            return
    clock = frame_clock(vr)
    t_rel = (clock - clock[0]) / np.timedelta64(1, "s")
    todo = [k for k in range(bins) if k not in done]
    target = {min(n - 1, k * step + step // 2): k for k in todo}
    print(f"\n{vr['video_name']}: {n / fps / 3600:.2f} h, {bins} intervals of {interval:g} s x {len(ids)} animals "
          f"({len(done)} done before)")
    prj.set_status(key, "predicting")
    new_file = not part.exists()
    part.parent.mkdir(parents=True, exist_ok=True)
    fh = part.open("a", encoding="utf-8", newline="")
    w = csv.DictWriter(fh, fieldnames=PRED_FIELDS)
    if new_file:
        w.writeheader()
    classes = model["classes"]
    side, q = model["image_max_side"], model["jpeg_quality"]
    batch, buf = max(1, prj.s("batch_size") // len(ids)), []
    ck_every = prj.s("checkpoint_min") * 60
    next_ck = float(t_rel[min(target)]) + ck_every if target else 0
    recent = {i: [] for i in ids}
    running = {i: {s: 0 for s in STATES} for i in ids}

    def flush():
        imgs = [c for _, _, c in buf if c is not None]
        P = model["classifier"].predict_proba(enc(imgs)) if imgs else []
        j = 0
        for row, aid, crop in buf:
            if crop is None:
                row.update(label=UNKNOWN, decision="decode_failed")
            else:
                p = P[j]; j += 1
                b = int(np.argmax(p))
                row.update(top_class=classes[b], top_prob=round(float(p[b]), 4),
                           label=classes[b] if p[b] >= threshold else UNKNOWN,
                           decision="model" if p[b] >= threshold else "low_confidence")
                for c, pv in zip(classes, p):
                    row["p_" + c] = round(float(pv), 4)
                recent[aid] = (recent[aid] + [(crop, f"{row['label']} {row['top_prob']:.2f}")])[-6:]
            running[aid][row["label"]] += 1
            w.writerow(row)
        fh.flush(); os.fsync(fh.fileno())
        buf.clear()

    try:
        for f, frame in read_frames(vr["video_path"], target, "scoring"):
            k = target[f]
            s0, s1 = k * step, min(n, (k + 1) * step) - 1
            for an in animals:
                crop = None
                if frame is not None:
                    crop = reduce_crop(frame[an["y"]:an["y"] + an["h"], an["x"]:an["x"] + an["w"]], side, q)
                row = dict(id=an["id"], video_name=vr["video_name"], video_key=key, interval=k, frame=f,
                           start_s=round(float(t_rel[s0]), 3), end_s=round(float(t_rel[s1]) + 1 / fps, 3),
                           sample_s=round(float(t_rel[f]), 3), start_datetime=fmt_dt(clock[s0]),
                           end_datetime=fmt_dt(clock[s1]), sample_datetime=fmt_dt(clock[f]),
                           label="", top_class="", top_prob="", decision="")
                row.update({"p_" + c: "" for c in CLASSES})
                buf.append((row, an["id"], crop))
            if len(buf) >= batch * len(ids):
                flush()
            if t_rel[f] >= next_ck:                      # ---- checkpoint: look while it runs
                flush()
                checkpoint(prj, vr, t_rel[f], recent, running)
                next_ck += ck_every
        flush()
    except KeyboardInterrupt:
        flush()
        fh.close()
        print("Stopped. Rerun the same 'predict' command to continue where it stopped.")
        raise
    fh.close()
    checkpoint(prj, vr, t_rel[-1], recent, running, final=True)
    prj.set_status(key, "complete")


def checkpoint(prj, vr, t, recent, running, final=False):
    tag = "final" if final else f"{int(t // 3600):02d}h{int(t % 3600 // 60):02d}m{int(t % 60):02d}s"
    imgs, caps = [], []
    for aid, lst in recent.items():
        for crop, cap in lst:
            imgs.append(crop); caps.append(f"{aid}: {cap}")
    out = prj.qc_dir / "predict" / f"{vr['video_key']}_{tag}.jpg"
    montage(imgs, caps, out, cols=6, title=f"{vr['video_name']} at {t / 3600:.2f} h - latest scored crops")
    line = " | ".join(f"{aid}: " + " ".join(f"{s[:5]} {100 * c / max(1, sum(running[aid].values())):.0f}%"
                                            for s, c in running[aid].items() if c) for aid in running)
    print(f"  [checkpoint {t / 3600:.2f} h] {line}\n  contact sheet: {out}", flush=True)


# =========================================================================================
# Step 7: merged per-animal results, transitions, plots
# =========================================================================================
def find_transitions(df, interval, min_run):
    """Curling <-> Non-curling transitions of one animal (rows sorted by time).
    A posture counts as a state when it lasts >= min_run intervals. Between two states the
    intervals may be Intermediate (counted as transition time), Unknown / No millipede, or a
    gap between videos (flagged)."""
    out = []
    if df.empty:
        return out
    lab = df["label"].tolist()
    t0 = pd.to_datetime(df["start_datetime"]).tolist()
    t1 = pd.to_datetime(df["end_datetime"]).tolist()
    ts = pd.to_datetime(df["sample_datetime"]).tolist()     # the frame that was actually scored
    gap = [False] + [(t0[i] - t1[i - 1]).total_seconds() > 1.5 * interval for i in range(1, len(df))]
    runs, i = [], 0
    while i < len(lab):                                # runs of equal labels without gaps
        j = i
        while j + 1 < len(lab) and lab[j + 1] == lab[i] and not gap[j + 1]:
            j += 1
        runs.append((lab[i], i, j))
        i = j + 1
    prev = None
    between = dict(inter=0.0, unk=0.0, nomil=0.0, short=0, gap=False)
    for lb, i, j in runs:
        if gap[i]:
            between["gap"] = True
        dur = (t1[j] - t0[i]).total_seconds()
        if lb in POSTURE and (j - i + 1) >= min_run:
            if prev is not None and prev[0] != lb:
                pe, ns = ts[prev[2]], ts[i]       # last / first scored frame of the two states
                flag = "video_gap" if between["gap"] else ("unscored_between" if between["unk"] + between["nomil"] > 0 else "ok")
                out.append(dict(
                    direction="noncurl_to_curl" if lb == "Curling" else "curl_to_noncurl",
                    from_state=prev[0], to_state=lb,
                    last_in_previous=fmt_dt(np.datetime64(pe, "ms")), first_in_new=fmt_dt(np.datetime64(ns, "ms")),
                    transition_time=fmt_dt(np.datetime64(pe + (ns - pe) / 2, "ms")),
                    uncertainty_s=round((ns - pe).total_seconds(), 1),
                    intermediate_s=round(between["inter"], 1), unknown_s=round(between["unk"], 1),
                    no_millipede_s=round(between["nomil"], 1), short_runs_between=between["short"],
                    previous_state_s=round((t1[prev[2]] - t0[prev[1]]).total_seconds(), 1),
                    video_name=df["video_name"].iloc[i], flag=flag))
            prev = (lb, i, j)
            between = dict(inter=0.0, unk=0.0, nomil=0.0, short=0, gap=False)
        else:
            if lb == "Intermediate":
                between["inter"] += dur
            elif lb == UNKNOWN:
                between["unk"] += dur
            elif lb == "No millipede":
                between["nomil"] += dur
            else:
                between["short"] += 1          # posture too short to count as a state
    return out


def cmd_report(prj, a=None):
    prj.require()
    parts = sorted(prj.parts_dir.glob("*.csv"))
    if not parts:
        print("No predictions yet.")
        return
    df = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in parts], ignore_index=True)
    df = df[df["label"] != ""]
    for c in ("start_s", "end_s", "sample_s"):
        df[c] = df[c].astype(float)
    df["_t"] = pd.to_datetime(df["start_datetime"])
    df = df.sort_values(["id", "_t"]).reset_index(drop=True)
    interval = prj.s("interval_s")
    min_run = (a.min_run if a is not None and getattr(a, "min_run", None) else prj.s("min_run"))
    prj.pred_dir.mkdir(parents=True, exist_ok=True)
    all_tr, summ = [], []
    for aid, g in df.groupby("id", sort=False):
        g = g.copy()
        g["duration_s"] = (pd.to_datetime(g["end_datetime"]) - g["_t"]).dt.total_seconds()
        g["gap_before_s"] = (g["_t"] - pd.to_datetime(g["end_datetime"]).shift()).dt.total_seconds().round(1)
        cols = PRED_FIELDS + ["duration_s", "gap_before_s"]
        g[cols].to_csv(prj.pred_dir / f"{aid}_prediction.csv", index=False)
        tr = find_transitions(g, interval, min_run)
        trdf = pd.DataFrame(tr, columns=["direction", "from_state", "to_state", "last_in_previous", "first_in_new",
                                         "transition_time", "uncertainty_s", "intermediate_s", "unknown_s",
                                         "no_millipede_s", "short_runs_between", "previous_state_s",
                                         "video_name", "flag"])
        trdf.insert(0, "id", aid)
        trdf.to_csv(prj.pred_dir / f"{aid}_transitions.csv", index=False)
        all_tr.append(trdf)
        for vname, gv in list(g.groupby("video_name", sort=False)) + [("ALL", g)]:
            tot = gv["duration_s"].sum()
            r = dict(id=aid, video_name=vname, start=gv["start_datetime"].iloc[0], end=gv["end_datetime"].iloc[-1],
                     scored_h=round(tot / 3600, 3))
            for s in STATES:
                sec = gv.loc[gv["label"] == s, "duration_s"].sum()
                r[f"{s}_h"] = round(sec / 3600, 3)
                r[f"{s}_%"] = round(100 * sec / tot, 2) if tot else ""
            post = sum(gv.loc[gv["label"] == s, "duration_s"].sum() for s in POSTURE)
            r["Curling_%_of_posture"] = round(100 * gv.loc[gv["label"] == "Curling", "duration_s"].sum() / post, 2) if post else ""
            tv = trdf if vname == "ALL" else trdf[trdf["video_name"] == vname]
            r["n_noncurl_to_curl"] = int((tv["direction"] == "noncurl_to_curl").sum())
            r["n_curl_to_noncurl"] = int((tv["direction"] == "curl_to_noncurl").sum())
            summ.append(r)
    pd.concat(all_tr, ignore_index=True).to_csv(prj.pred_dir / "ALL_transitions.csv", index=False)
    pd.DataFrame(summ).to_csv(prj.pred_dir / "summary.csv", index=False)
    hourly = hourly_table(df)
    hourly.to_csv(prj.pred_dir / "hourly_proportions.csv", index=False)
    make_plots(prj, df, pd.concat(all_tr, ignore_index=True), hourly)
    print(f"\nMerged results in {prj.pred_dir}:")
    for aid in prj.ids:
        if (prj.pred_dir / f"{aid}_prediction.csv").exists():
            print(f"  {aid}_prediction.csv   {aid}_transitions.csv")
    print("  summary.csv  hourly_proportions.csv  ALL_transitions.csv\nPlots in", prj.plots_dir)


def hourly_table(df):
    d = df.copy()
    d["dur"] = (pd.to_datetime(d["end_datetime"]) - d["_t"]).dt.total_seconds()
    d["hour"] = d["_t"].dt.floor("h")
    t = d.pivot_table(index=["id", "hour"], columns="label", values="dur", aggfunc="sum", fill_value=0)
    t = t.reindex(columns=STATES, fill_value=0)
    tot = t.sum(axis=1)
    out = (100 * t.div(tot, axis=0)).round(2)
    out.columns = [f"{c}_%" for c in out.columns]
    out["scored_min"] = (tot / 60).round(1)
    return out.reset_index()


def make_plots(prj, df, tr, hourly):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    prj.plots_dir.mkdir(parents=True, exist_ok=True)
    ids = [i for i in prj.ids if i in set(df["id"])]
    # timeline per animal (all videos), transitions marked
    fig, axs = plt.subplots(len(ids), 1, figsize=(15, 1.3 * len(ids) + 1.2), squeeze=False, sharex=True)
    for ax, aid in zip(axs[:, 0], ids):
        g = df[df["id"] == aid]
        t0 = mdates.date2num(g["_t"].dt.to_pydatetime())
        t1 = mdates.date2num(pd.to_datetime(g["end_datetime"]).dt.to_pydatetime())
        for s in STATES:
            m = (g["label"] == s).to_numpy()
            if m.any():
                ax.broken_barh(list(zip(t0[m], (t1 - t0)[m])), (0, 1), facecolors=COLORS[s], lw=0)
        tg = tr[tr["id"] == aid] if len(tr) else tr
        for _, r in tg.iterrows():
            x = mdates.date2num(pd.Timestamp(r["transition_time"]).to_pydatetime())
            gap = r["flag"] != "ok"                      # hollow marker: video gap / unscored between
            ax.plot(x, 1.12, "v" if r["direction"] == "noncurl_to_curl" else "^", color=COLORS[r["to_state"]],
                    mfc="none" if gap else COLORS[r["to_state"]], ms=5, clip_on=False)
        ax.set_ylim(0, 1.25); ax.set_yticks([]); ax.set_ylabel(aid, rotation=0, ha="right", va="center")
    loc = mdates.AutoDateLocator(minticks=4, maxticks=12)
    axs[-1, 0].xaxis.set_major_locator(loc)
    axs[-1, 0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    fig.legend(handles=[Patch(color=COLORS[s], label=s) for s in STATES], ncol=len(STATES), loc="upper center")
    axs[0, 0].set_title("Posture over time (v = Non-curl->Curl, ^ = Curl->Non-curl; hollow = across a gap "
                        "or unscored frames)", pad=22, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(prj.plots_dir / "timeline_all.png", dpi=130)
    plt.close(fig)
    # hourly proportions per animal
    fig, axs = plt.subplots(len(ids), 1, figsize=(15, 2.0 * len(ids) + 1), squeeze=False, sharex=True)
    for ax, aid in zip(axs[:, 0], ids):
        h = hourly[hourly["id"] == aid]
        x = mdates.date2num(pd.to_datetime(h["hour"]).dt.to_pydatetime())
        bottom = np.zeros(len(h))
        for s in STATES:
            v = h[f"{s}_%"].to_numpy(float)
            ax.bar(x, v, width=1 / 24 * 0.95, bottom=bottom, color=COLORS[s], align="edge", lw=0)
            bottom += v
        ax.set_ylim(0, 100); ax.set_ylabel(f"{aid}\n%")
    axs[-1, 0].xaxis.set_major_locator(loc)
    axs[-1, 0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    fig.legend(handles=[Patch(color=COLORS[s], label=s) for s in STATES], ncol=len(STATES), loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(prj.plots_dir / "hourly_proportions.png", dpi=130)
    plt.close(fig)


# =========================================================================================
# Step 7b: actograms (double plotted, one per animal) + chi-square periodogram
# =========================================================================================
def _clock_hours(text):
    """'19:00-07:00' -> (19.0, 7.0)"""
    a, b = text.split("-")
    f = lambda t: int(t.split(":")[0]) + (int(t.split(":")[1]) if ":" in t else 0) / 60
    return f(a), f(b)


def _chi2_crit(df, alpha=0.05):
    """Chi-square critical value (Wilson-Hilferty approximation; no scipy needed)."""
    z = {0.05: 1.6449, 0.01: 2.3263, 0.001: 3.0902}.get(alpha, 1.6449)
    return df * (1 - 2 / (9 * df) + z * math.sqrt(2 / (9 * df))) ** 3


def chi2_periodogram(values, bin_min, pmin_h, pmax_h):
    """Sokolove & Bushell (1978) chi-square periodogram on a binned series with gaps (NaN).
    Qp = N * sum_h n_h (M_h - M)^2 / sum_i (X_i - M)^2, compared with chi2(P-1, alpha=0.05)."""
    idx = np.flatnonzero(~np.isnan(values))
    x = values[idx]
    out = []
    if len(x) < 10 or np.var(x) == 0:
        return pd.DataFrame(out, columns=["period_h", "Qp", "Qp_crit"])
    m, ss, n = x.mean(), ((x - x.mean()) ** 2).sum(), len(x)
    for P in range(max(2, round(pmin_h * 60 / bin_min)), round(pmax_h * 60 / bin_min) + 1):
        ph = idx % P
        cnt = np.bincount(ph, minlength=P)
        sm = np.bincount(ph, weights=x, minlength=P)
        ok = cnt > 0
        mh = sm[ok] / cnt[ok]
        qp = n * (cnt[ok] * (mh - m) ** 2).sum() / ss
        out.append((P * bin_min / 60, qp, _chi2_crit(ok.sum() - 1)))
    return pd.DataFrame(out, columns=["period_h", "Qp", "Qp_crit"])


def actogram_bins(df, state, origin, bin_s, n_bins, min_cov):
    """Fraction of each bin spent in `state` (denominator: scored time; Unknown excluded,
    'No millipede' excluded unless it is the plotted state). NaN if coverage < min_cov."""
    t0 = pd.to_datetime(df["start_datetime"])
    dur = (pd.to_datetime(df["end_datetime"]) - t0).dt.total_seconds().to_numpy()
    b = np.floor((t0 - origin).dt.total_seconds().to_numpy() / bin_s).astype(int)
    lab = df["label"].to_numpy()
    use = lab != UNKNOWN
    if state != "No millipede":
        use &= lab != "No millipede"
    keep = (b >= 0) & (b < n_bins)
    den = np.bincount(b[keep & use], weights=dur[keep & use], minlength=n_bins)
    num = np.bincount(b[keep & use & (lab == state)], weights=dur[keep & use & (lab == state)], minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = num / den
    v[den < min_cov * bin_s] = np.nan
    return v, den


def cmd_actogram(prj, a):
    prj.require()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    state = a.state
    bin_min, start_h = a.bin_min, a.start_hour
    bin_s = bin_min * 60
    B = int(round(24 * 60 / bin_min))                       # bins per day
    dark = _clock_hours(a.dark) if a.dark else None
    ids = a.ids or prj.ids
    data = {}
    for aid in ids:
        f = prj.pred_dir / f"{aid}_prediction.csv"
        if not f.exists():
            print(f"{aid}: no {f.name} - run 'predict' (or 'report') first.")
            continue
        data[aid] = pd.read_csv(f, usecols=["start_datetime", "end_datetime", "label", "video_name"],
                                keep_default_na=False)
    if not data:
        return
    first = min(pd.to_datetime(d["start_datetime"]).min() for d in data.values())
    last = max(pd.to_datetime(d["end_datetime"]).max() for d in data.values())
    origin = (first - pd.Timedelta(hours=start_h)).normalize() + pd.Timedelta(hours=start_h)
    n_days = int(math.ceil((last - origin).total_seconds() / 86400))
    n_bins = n_days * B
    prj.plots_dir.mkdir(parents=True, exist_ok=True)
    tag = safe_name(state)
    double = bool(getattr(a, "double", False))
    W = 48 if double else 24                                  # hours shown per row
    hour_ticks = list(range(0, W + 1, 6 if double else 3))
    halves = lambda d: ((d, 0), (d + 1, 24)) if double else ((d, 0),)
    xlab = ("clock time (double plotted: day n | day n+1)" if double else "clock time (h)")
    tick_lab = [f"{(start_h + h) % 24:02.0f}:00" for h in hour_ticks]
    # row label = start of the row (row = 24 h, or 48 h when double plotted)
    day_lab = [(origin + pd.Timedelta(days=d)).strftime("%d %b %H:%M" if start_h % 24 else "%d %b")
               for d in range(n_days)]
    end_h = (last - origin).total_seconds() / 3600           # end of the recording, h from origin
    start_rec_h = (first - origin).total_seconds() / 3600

    def mark_ends(ax):
        """Red ticks where the recording starts / ends (in both halves where they appear)."""
        for hh, txt in ((start_rec_h, "start"), (end_h, "end of recording")):
            d = int(hh // 24)
            pos = ((d, hh - 24 * d), (d - 1, hh - 24 * d + 24)) if double else ((d, hh - 24 * d),)
            for row, x in pos:
                if 0 <= row < n_days:
                    y = n_days - 1 - row
                    ax.plot([x, x], [y - 0.05, y + 0.95], color="red", lw=1.2)
                    if txt.startswith("end") and x + 0.3 < W - 1:
                        ax.text(x + 0.3, y + 0.45, txt, color="red", fontsize=7, va="center")
    summary, allv = [], {}

    def shade_dark(ax):
        if not dark:
            return
        d0, d1 = dark
        for k in range(-1, 3):                              # dark periods in clock time, both halves
            s0 = (d0 - start_h) % 24 + 24 * k
            e0 = s0 + ((d1 - d0) % 24)
            if e0 > 0 and s0 < W:
                ax.axvspan(max(0, s0), min(W, e0), color="0.88", lw=0, zorder=0)

    def draw_bars(ax, v, title):
        shade_dark(ax)
        x = np.arange(B) * bin_min / 60
        for d in range(n_days):
            y = n_days - 1 - d                              # day 1 on top
            for half, off in halves(d):
                if half >= n_days:
                    continue
                vv = v[half * B:(half + 1) * B]
                has = ~np.isnan(vv)
                if has.any():
                    for s0, e0 in zip(*_runs(has)):         # baseline only where data exist
                        ax.plot([off + x[s0], off + x[e0] + bin_min / 60], [y, y], color="k", lw=0.6)
                    ax.bar(off + x[has], vv[has] * 0.85, width=bin_min / 60, bottom=y, align="edge",
                           color="k", lw=0)
        if double:
            ax.axvline(24, color="0.5", lw=0.6)
        mark_ends(ax)
        ax.set_xlim(0, W); ax.set_ylim(-0.2, n_days)
        ax.set_xticks(hour_ticks, tick_lab, fontsize=8)
        ax.set_yticks(np.arange(n_days) + 0.4, day_lab[::-1], fontsize=8)
        ax.set_xlabel(xlab, fontsize=9)
        ax.set_title(title, fontsize=10)

    for aid, df in data.items():
        v, den = actogram_bins(df, state, origin, bin_s, n_bins, a.min_coverage)
        allv[aid] = v
        # ---- table of the bins
        tb = pd.DataFrame({"bin_start": [origin + pd.Timedelta(seconds=bin_s * k) for k in range(n_bins)],
                           "scored_min": np.round(den / 60, 2), f"frac_{tag}": np.round(v, 4)})
        tb.to_csv(prj.pred_dir / f"{aid}_actogram_{tag}_{bin_min:g}min.csv", index=False)
        # ---- periodogram
        pg = chi2_periodogram(v, bin_min, a.period_min, a.period_max)
        span_h = np.sum(~np.isnan(v)) * bin_min / 60
        tau = sig = None
        edge = False
        if len(pg) and span_h >= 2 * a.period_max:
            k = int((pg["Qp"] - pg["Qp_crit"]).idxmax())
            best = pg.loc[k]
            tau, sig = float(best["period_h"]), bool(best["Qp"] > best["Qp_crit"])
            edge = k in (0, len(pg) - 1)       # peak at the search limit: no real period estimate
        summary.append(dict(id=aid, state=state, bin_min=bin_min, data_h=round(span_h, 1),
                            tau_h=round(tau, 2) if tau and not edge else "", significant=sig if tau and not edge else "",
                            note="peak at search limit" if edge else "",
                            mean_frac=round(float(np.nanmean(v)), 3) if np.isfinite(v).any() else ""))
        # ---- figure: actogram + periodogram
        fig = plt.figure(figsize=(12, 1.2 + 0.42 * n_days + 2.2))
        gs = fig.add_gridspec(2, 1, height_ratios=[0.42 * n_days + 1.0, 2.0], hspace=0.45)
        ax = fig.add_subplot(gs[0])
        draw_bars(ax, v, f"{aid}: fraction of time {state} per {bin_min:g} min"
                  + (f"   (grey = dark {a.dark})" if dark else ""))
        ax2 = fig.add_subplot(gs[1])
        if len(pg):
            ax2.plot(pg["period_h"], pg["Qp"], "k", lw=1)
            ax2.plot(pg["period_h"], pg["Qp_crit"], "r--", lw=0.8, label="p = 0.05")
            if tau and edge:
                ax2.set_title(f"chi-square periodogram: highest value at the search limit ({tau:.1f} h) "
                              "- no clear period", fontsize=9)
            elif tau:
                ax2.axvline(tau, color="tab:blue", lw=0.8)
                ax2.set_title(f"chi-square periodogram: peak {tau:.2f} h"
                              + ("" if sig else " (not significant)"), fontsize=9)
            else:
                ax2.set_title(f"chi-square periodogram (only {span_h:.0f} h of data: >= {2 * a.period_max:g} h "
                              "needed for a period estimate)", fontsize=9)
            ax2.legend(fontsize=8)
        ax2.set_xlabel("period (h)", fontsize=9); ax2.set_ylabel("Qp", fontsize=9)
        out = prj.plots_dir / f"actogram_{aid}_{tag}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        # ---- coloured version: every scored interval, all states
        fig, ax = plt.subplots(figsize=(12, 1.0 + 0.42 * n_days))
        shade_dark(ax)
        t0 = pd.to_datetime(df["start_datetime"])
        t1 = pd.to_datetime(df["end_datetime"])
        hrs0 = (t0 - origin).dt.total_seconds().to_numpy() / 3600
        hrs1 = (t1 - origin).dt.total_seconds().to_numpy() / 3600
        lab = df["label"].to_numpy()
        # merge consecutive intervals of the same state (< 2 s apart) into runs
        brk = np.ones(len(lab), bool)
        brk[1:] = (lab[1:] != lab[:-1]) | ((hrs0[1:] - hrs1[:-1]) * 3600 > 2)
        starts = np.flatnonzero(brk)
        ends = np.append(starts[1:] - 1, len(lab) - 1)
        r0, r1, rl = hrs0[starts], hrs1[ends], lab[starts]
        for d in range(n_days):
            y = n_days - 1 - d
            for off_day, off_x in halves(d):
                lo, hi = 24 * off_day, 24 * (off_day + 1)
                sel = (r1 > lo) & (r0 < hi)                 # runs overlapping this 24 h
                if not sel.any():
                    continue
                for st in STATES:
                    m = sel & (rl == st)
                    if m.any():
                        x0 = np.clip(r0[m], lo, hi)
                        x1 = np.clip(r1[m], lo, hi)
                        ax.broken_barh(list(zip(x0 - lo + off_x, x1 - x0)), (y + 0.05, 0.8),
                                       facecolors=COLORS[st], lw=0, antialiased=False)
        if double:
            ax.axvline(24, color="0.5", lw=0.6)
        mark_ends(ax)
        ax.set_xlim(0, W); ax.set_ylim(-0.1, n_days)
        ax.set_xticks(hour_ticks, tick_lab, fontsize=8)
        ax.set_yticks(np.arange(n_days) + 0.45, day_lab[::-1], fontsize=8)
        ax.set_xlabel(xlab, fontsize=9)
        ax.set_title(f"{aid}: posture, each row = {W} h from the time on the left (white = not recorded)",
                     fontsize=10)
        ax.legend(handles=[Patch(color=COLORS[s], label=s) for s in STATES], ncol=len(STATES),
                  loc="upper center", fontsize=8, bbox_to_anchor=(0.5, -0.14 - 0.3 / max(n_days, 1)),
                  frameon=False)
        fig.savefig(prj.plots_dir / f"actogram_{aid}_states.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  {aid}: {out.name}, actogram_{aid}_states.png"
              + ("  (periodogram: peak at search limit)" if edge else
                 (f"  (tau {tau:.2f} h{'' if sig else ', n.s.'})" if tau else "")))
    # ---- all animals side by side
    fig, axs = plt.subplots(1, len(allv), figsize=(6.5 * len(allv), 1.2 + 0.42 * n_days), squeeze=False)
    for ax, (aid, v) in zip(axs[0], allv.items()):
        draw_bars(ax, v, aid)
    fig.suptitle(f"Fraction of time {state} per {bin_min:g} min {' (double plotted)' if double else ''}", fontsize=11,
                 y=1.0 + 0.35 / max(n_days, 1))
    fig.savefig(prj.plots_dir / f"actogram_ALL_{tag}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(summary).to_csv(prj.pred_dir / f"actogram_summary_{tag}.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"Figures in {prj.plots_dir}; bin tables + summary in {prj.pred_dir}")


# =========================================================================================
# Movie: actogram with a moving cursor + the scored photo of that moment
# =========================================================================================
SEEK_GAP = 600       # frames: farther jumps are done by seeking, shorter ones by reading forward


def _movie_extract(job):
    """Worker: save the chamber crops of the given frames of one video in the movie cache.
    exact=True reads the video sequentially (always the exact frame, slower)."""
    vpath, vkey, frames, animals, cache, side, exact, label = job
    folder = Path(cache) / vkey
    todo = [f for f in sorted(set(frames))
            if not all((folder / f"f{f:07d}_{an['id']}.jpg").exists() for an in animals)]
    if not todo:
        return vkey, 0, 0

    def save(f, frame):
        for an in animals:
            crop = frame[an["y"]:an["y"] + an["h"], an["x"]:an["x"] + an["w"]]
            imwrite_jpg(folder / f"f{f:07d}_{an['id']}.jpg", reduce_crop(crop, side, 100), 90)

    n_ok, t0 = 0, time.time()
    if exact:
        for f, frame in read_frames(vpath, todo, label, every_pct=10):
            if frame is not None:
                save(f, frame); n_ok += 1
        return vkey, n_ok, len(todo)
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise IOError(f"Cannot open {vpath}")
    cur = -1                                       # index of the last decoded frame
    try:
        for k, f in enumerate(todo):
            if f - cur > SEEK_GAP or f <= cur:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                cur = f - 1
            while cur < f - 1 and cap.grab():
                cur += 1
            ok, frame = cap.read()
            cur += 1
            if ok and frame is not None:
                save(f, frame); n_ok += 1
            if (k + 1) % 100 == 0:
                r = (k + 1) / (time.time() - t0)
                print(f"  {label} {k + 1}/{len(todo)} photos ({r:.1f}/s, ~{(len(todo) - k - 1) / r / 60:.1f} min left)",
                      flush=True)
    finally:
        cap.release()
    return vkey, n_ok, len(todo)


def _hex_bgr(h):
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def _put(img, text, org, scale=0.6, color=(30, 30, 30), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _photo_panel(crop, row, aid, width, height, side):
    """Right panel: square photo with a frame in the colour of the label + scoring information."""
    P = np.full((height, width, 3), 255, np.uint8)
    m = (width - side) // 2
    box = np.full((side, side, 3), 40, np.uint8)
    if crop is not None:
        h, w = crop.shape[:2]
        s = side / max(h, w)
        im = cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        y0, x0 = (side - im.shape[0]) // 2, (side - im.shape[1]) // 2
        box[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
    P[m:m + side, m:m + side] = box
    y = m + side
    if row is None:
        _put(P, "not recorded", (m + side // 2 - 75, m + side // 2), 0.8, (220, 220, 220), 2)
        _put(P, aid, (m, y + 32), 0.8, (30, 30, 30), 2)
        return P
    lab = row["label"]
    col = _hex_bgr(COLORS.get(lab, "#c8c8c8"))
    cv2.rectangle(P, (m - 5, m - 5), (m + side + 4, m + side + 4), col, 6)
    _put(P, f"{aid}   {str(row['sample_datetime'])[:19]}", (m, y + 34), 0.65, (30, 30, 30), 1)
    cv2.rectangle(P, (m, y + 48), (m + 26, y + 70), col, -1)
    prob = f"  (p = {float(row['top_prob']):.2f})" if str(row["top_prob"]) not in ("", "nan") else ""
    _put(P, f"{lab}{prob}", (m + 36, y + 67), 0.75, (20, 20, 20), 2)
    bw = side - 150
    for j, c in enumerate(CLASSES):
        yy = y + 92 + 24 * j
        try:
            p = float(row.get("p_" + c, ""))
        except (TypeError, ValueError):
            p = float("nan")
        _put(P, c, (m, yy + 14), 0.5, (60, 60, 60), 1)
        cv2.rectangle(P, (m + 120, yy + 2), (m + 120 + bw, yy + 16), (235, 235, 235), -1)
        if np.isfinite(p):
            cv2.rectangle(P, (m + 120, yy + 2), (m + 120 + int(bw * p), yy + 16), _hex_bgr(COLORS[c]), -1)
            _put(P, f"{p:.2f}", (m + 126 + bw, yy + 14), 0.45, (60, 60, 60), 1)
    return P


def cmd_movie(prj, a):
    """Fast movie per animal: the actogram on the left with a cursor running over time, and on
    the right the scored photo of that moment with its label and class probabilities."""
    prj.require()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    ids = a.ids or prj.ids
    vids = prj.videos()
    animals = [an for an in prj.cfg["animals"] if an["id"] in ids]
    start_h, step_s = a.start_hour, a.step_min * 60
    dark = _clock_hours(a.dark) if a.dark else None
    pcols = ["p_" + c for c in CLASSES]
    data = {}
    for aid in ids:
        f = prj.pred_dir / f"{aid}_prediction.csv"
        if not f.exists():
            print(f"{aid}: no {f.name} - run 'predict' first.")
            continue
        df = pd.read_csv(f, keep_default_na=False, dtype={"video_key": str})
        df["_t"] = pd.to_datetime(df["sample_datetime"])
        data[aid] = df.sort_values("_t").reset_index(drop=True)
    if not data:
        return
    first = min(d["_t"].min() for d in data.values())
    last = max(pd.to_datetime(d["end_datetime"]).max() for d in data.values())
    origin = (first - pd.Timedelta(hours=start_h)).normalize() + pd.Timedelta(hours=start_h)
    n_days = int(math.ceil((last - origin).total_seconds() / 86400))
    times = pd.date_range(first, last, freq=pd.Timedelta(seconds=step_s))
    tol = max(30.0, 1.5 * prj.s("interval_s"))
    # ---- which scored interval is shown at each movie frame (nearest sample, or none in gaps)
    picks = {}
    for aid, df in data.items():
        s = df["_t"].to_numpy()
        T = times.to_numpy()
        j = np.clip(np.searchsorted(s, T), 1, len(s) - 1) if len(s) > 1 else np.zeros(len(T), int)
        if len(s) > 1:
            j = np.where(np.abs(s[j - 1] - T) <= np.abs(s[j] - T), j - 1, j)
        near = np.abs((s[j] - T) / np.timedelta64(1, "s")) <= tol
        picks[aid] = np.where(near, j, -1)
    # ---- photos: read once per video (all animals of a frame together), cached in qc/movie_cache
    cache = prj.qc_dir / "movie_cache"
    need = {}
    for aid, df in data.items():
        rows = df.iloc[picks[aid][picks[aid] >= 0]]
        for k, fr in zip(rows["video_key"], rows["frame"]):
            need.setdefault(k, set()).add(int(fr))
    jobs, missing = [], []
    for k, frames in need.items():
        vr = vids.get(k)
        if vr is None or not Path(vr["video_path"]).exists():
            missing.append(vr["video_name"] if vr else k)
            continue
        jobs.append((vr["video_path"], k, sorted(frames), animals, str(cache), a.photo_px, a.exact,
                     f"photos {vr['video_name'][:40]}"))
    if missing:
        print("Videos not found (their photos stay empty): " + ", ".join(missing))
    print(f"{len(times)} movie frames per animal ({a.step_min:g} min of recording each, {a.fps:g} fps -> "
          f"{len(times) / a.fps:.0f} s; 1 s of movie = {a.fps * a.step_min / 60:g} h). "
          f"Reading {sum(len(j[2]) for j in jobs)} photos from {len(jobs)} videos "
          f"({'already cached ones are skipped' if cache.exists() else 'first run'}).")
    if a.workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(min(a.workers, len(jobs))) as ex:
            for fut in as_completed([ex.submit(_movie_extract, j) for j in jobs]):
                k, ok, n = fut.result()
                print(f"  done: {vids[k]['video_name']} ({ok}/{n} new photos)", flush=True)
    else:
        for j in jobs:
            k, ok, n = _movie_extract(j)
            print(f"  done: {vids[k]['video_name']} ({ok}/{n} new photos)", flush=True)
    # ---- figure geometry (fixed, so that hours map to pixels)
    H, FW, RW = 760, 1280, 560
    B = int(round(24 * 60 / a.bin_min))
    W = 24

    def background(aid, df):
        fig = plt.figure(figsize=(FW / 100, H / 100), dpi=100)
        ax = fig.add_axes([0.1, 0.2, 0.87, 0.72])
        if dark:
            d0, d1 = dark
            for k in range(-1, 2):
                s0 = (d0 - start_h) % 24 + 24 * k
                e0 = s0 + ((d1 - d0) % 24)
                if e0 > 0 and s0 < W:
                    ax.axvspan(max(0, s0), min(W, e0), color="0.88", lw=0, zorder=0)
        if a.figure == "bars":
            v, _ = actogram_bins(df, a.state, origin, a.bin_min * 60, n_days * B, a.min_coverage)
            x = np.arange(B) * a.bin_min / 60
            for d in range(n_days):
                vv, y = v[d * B:(d + 1) * B], n_days - 1 - d
                has = ~np.isnan(vv)
                if has.any():
                    for s0, e0 in zip(*_runs(has)):
                        ax.plot([x[s0], x[e0] + a.bin_min / 60], [y, y], color="k", lw=0.6)
                    ax.bar(x[has], vv[has] * 0.85, width=a.bin_min / 60, bottom=y, align="edge", color="k", lw=0)
            title = f"{aid}: fraction of time {a.state} per {a.bin_min:g} min"
        else:
            h0 = (pd.to_datetime(df["start_datetime"]) - origin).dt.total_seconds().to_numpy() / 3600
            h1 = (pd.to_datetime(df["end_datetime"]) - origin).dt.total_seconds().to_numpy() / 3600
            lab = df["label"].to_numpy()
            brk = np.ones(len(lab), bool)
            brk[1:] = (lab[1:] != lab[:-1]) | ((h0[1:] - h1[:-1]) * 3600 > 2)
            st = np.flatnonzero(brk)
            en = np.append(st[1:] - 1, len(lab) - 1)
            r0, r1, rl = h0[st], h1[en], lab[st]
            for d in range(n_days):
                lo, hi, y = 24 * d, 24 * (d + 1), n_days - 1 - d
                sel = (r1 > lo) & (r0 < hi)
                for s_ in STATES:
                    m_ = sel & (rl == s_)
                    if m_.any():
                        x0, x1 = np.clip(r0[m_], lo, hi), np.clip(r1[m_], lo, hi)
                        ax.broken_barh(list(zip(x0 - lo, x1 - x0)), (y + 0.05, 0.8), facecolors=COLORS[s_],
                                       lw=0, antialiased=False)
            ax.legend(handles=[Patch(color=COLORS[s_], label=s_) for s_ in STATES], ncol=len(STATES),
                      loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9, frameon=False)
            title = f"{aid}: posture"
        ticks = list(range(0, 25, 3))
        ax.set_xlim(0, W); ax.set_ylim(-0.1, n_days)
        ax.set_xticks(ticks, [f"{(start_h + h) % 24:02.0f}:00" for h in ticks], fontsize=9)
        ax.set_yticks(np.arange(n_days) + 0.45, [(origin + pd.Timedelta(days=d)).strftime(
            "%d %b %H:%M" if start_h % 24 else "%d %b") for d in range(n_days)][::-1], fontsize=9)
        ax.set_xlabel("clock time (h)", fontsize=10)
        ax.set_title(title + (f"   (grey = dark {a.dark})" if dark else ""), fontsize=11)
        fig.canvas.draw()
        img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR).copy()
        tr = ax.transData.transform
        plt.close(fig)
        return img, (lambda x, y: (int(round(tr((x, y))[0])), int(round(H - tr((x, y))[1]))))

    prj.plots_dir.mkdir(parents=True, exist_ok=True)
    for aid, df in data.items():
        bg, px = background(aid, df)
        out = prj.plots_dir / f"movie_{aid}{'_' + safe_name(a.state) if a.figure == 'bars' else ''}.mp4"
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (FW + RW, H))
        if not vw.isOpened():
            out = out.with_suffix(".avi")
            vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"MJPG"), a.fps, (FW + RW, H))
        rows = df.to_dict("records")
        last_crop = None
        for t, j in zip(times, picks[aid]):
            canvas = np.empty((H, FW + RW, 3), np.uint8)
            canvas[:, :FW] = bg
            h = (t - origin).total_seconds() / 3600
            d = int(h // 24)
            xh, y = h - 24 * d, n_days - 1 - d
            xa, ya = px(xh, y + 0.95)
            xb, yb = px(xh, y - 0.05)
            cv2.line(canvas, (xa, ya - 4), (xb, yb + 4), (0, 0, 220), 3, cv2.LINE_AA)
            cv2.circle(canvas, (xa, ya - 8), 6, (0, 0, 220), -1, cv2.LINE_AA)
            row = rows[j] if j >= 0 else None
            crop = None
            if row is not None:
                p = cache / str(row["video_key"]) / f"f{int(row['frame']):07d}_{aid}.jpg"
                crop = imread(p) if p.exists() else None
            panel = _photo_panel(crop, row, aid, RW, H, a.photo_px)
            _put(panel, t.strftime("%d %b %Y  %H:%M"), (20, H - 20), 0.9, (0, 0, 200), 2)
            canvas[:, FW:] = panel
            vw.write(canvas)
        vw.release()
        print(f"  {aid}: {out}")
    print(f"Movies in {prj.plots_dir} (photo cache: {cache}, can be deleted afterwards).")


# =========================================================================================
# Daily pattern check: light vs dark, autocorrelation, Lomb-Scargle periodogram
# =========================================================================================
def acf_with_gaps(x, max_lag):
    """Autocorrelation of a binned series with gaps (NaN): pairs where both bins have data."""
    m, v = np.nanmean(x), np.nanvar(x)
    out = np.full(max_lag + 1, np.nan)
    if not np.isfinite(v) or v == 0:
        return out
    for L in range(max_lag + 1):
        a, b = x[:len(x) - L] - m, x[L:] - m
        ok = ~np.isnan(a) & ~np.isnan(b)
        if ok.sum() > 10:
            out[L] = np.mean(a[ok] * b[ok]) / v
    return out


def lomb_scargle(t_h, y, periods_h):
    """Normalised Lomb-Scargle power (0-1) for unevenly sampled data (gaps allowed)."""
    from scipy.signal import lombscargle
    return lombscargle(t_h, y - y.mean(), 2 * np.pi / periods_h, normalize=True)


def cmd_rhythm(prj, a):
    """Daily pattern check per animal: light/dark comparison per 24-h cycle, autocorrelation
    (rhythmicity index = height of the ACF peak between 16 and 32 h) and Lomb-Scargle periodogram."""
    prj.require()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    state, bin_min = a.state, a.bin_min
    bin_s = bin_min * 60
    d0, d1 = _clock_hours(a.dark)                      # dark phase, e.g. 19 -> 7
    l0 = d1                                            # a cycle starts at lights-on
    per_phase_bins = {"light": ((d0 - d1) % 24) * 60 / bin_min, "dark": ((d1 - d0) % 24) * 60 / bin_min}
    ids = a.ids or prj.ids
    series = {}
    for aid in ids:
        f = prj.pred_dir / f"{aid}_prediction.csv"
        if not f.exists():
            print(f"{aid}: no {f.name} - run 'predict' first.")
            continue
        df = pd.read_csv(f, usecols=["start_datetime", "end_datetime", "label"], keep_default_na=False)
        first = pd.to_datetime(df["start_datetime"]).min().floor("D")
        last = pd.to_datetime(df["end_datetime"]).max()
        n_bins = int(math.ceil((last - first).total_seconds() / bin_s))
        v, _ = actogram_bins(df, state, first, bin_s, n_bins, a.min_coverage)
        series[aid] = (pd.date_range(first, periods=n_bins, freq=pd.Timedelta(seconds=bin_s)), v)
    if not series:
        return
    tag = safe_name(state)
    prj.plots_dir.mkdir(parents=True, exist_ok=True)
    palette = ["#377eb8", "#d95f02", "#1b9e77", "#7570b3", "#e7298a", "#66a61e", "#a6761d", "#666666"]
    col = {aid: palette[i % len(palette)] for i, aid in enumerate(series)}
    # ---- light / dark per cycle
    rows = []
    for aid, (t, v) in series.items():
        h = t.hour + t.minute / 60
        dark = ((h >= d0) | (h < d1)) if d0 > d1 else ((h >= d0) & (h < d1))
        cyc = (t - pd.Timedelta(hours=l0)).date
        tb = pd.DataFrame({"cycle": cyc, "phase": np.where(dark, "dark", "light"), "v": v})
        for (c, ph), g in tb.groupby(["cycle", "phase"]):
            cov = g["v"].notna().sum() / per_phase_bins[ph]
            if cov >= a.phase_coverage:
                rows.append(dict(id=aid, cycle_start=f"{c} {int(l0):02d}:{int(round(l0 % 1 * 60)):02d}", phase=ph,
                                 **{f"frac_{tag}": round(float(g["v"].mean()), 4)}, coverage=round(cov, 2)))
    ld = pd.DataFrame(rows, columns=["id", "cycle_start", "phase", f"frac_{tag}", "coverage"])
    ld.to_csv(prj.pred_dir / f"rhythm_light_dark_{tag}.csv", index=False)
    n = len(series)
    fig, ax = plt.subplots(figsize=(1.0 + 2.2 * n, 4.4))
    for k, aid in enumerate(series):
        w = ld[ld.id == aid].pivot(index="cycle_start", columns="phase", values=f"frac_{tag}")
        w = w.reindex(columns=["light", "dark"])
        xs = np.array([0, 1]) + 2.6 * k
        ax.bar(xs, [w["light"].mean(), w["dark"].mean()], width=0.8, color=["#f6e7a6", "#9a9a9a"],
               edgecolor="k", lw=0.6)
        for _, r in w.iterrows():
            if r.notna().all():
                ax.plot(xs, [r["light"], r["dark"]], "-", color=col[aid], lw=1, alpha=0.8)
            for x_, ph in zip(xs, ("light", "dark")):
                if pd.notna(r[ph]):
                    ax.plot(x_, r[ph], "o", color=col[aid], ms=5)
        ax.text(xs.mean(), 1.04, aid, ha="center", fontsize=10)
    ax.set_xticks(np.concatenate([np.array([0, 1]) + 2.6 * k for k in range(n)]), ["light", "dark"] * n)
    ax.set_ylim(0, 1.1); ax.set_ylabel(f"fraction of time {state}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"Light vs dark (dark {a.dark})\nbars = mean of cycles, dots/lines = single 24-h cycles",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(prj.plots_dir / f"rhythm_light_dark_{tag}.png", dpi=150)
    plt.close(fig)
    # ---- autocorrelation + Lomb-Scargle, one row per animal
    summ = []
    max_lag = int(round(a.max_lag_h * 60 / bin_min))
    lag_h = np.arange(max_lag + 1) * bin_min / 60
    periods = np.linspace(a.period_min, a.period_max, 1000)
    fig, axs = plt.subplots(n, 3, figsize=(16, 3.3 * n), squeeze=False)
    for r, (aid, (t, v)) in enumerate(series.items()):
        ok = ~np.isnan(v)
        n_ok = int(ok.sum())
        ac = acf_with_gaps(v, max_lag)
        win = (lag_h >= a.ri_min) & (lag_h <= a.ri_max) & np.isfinite(ac)
        ax = axs[r, 0]
        ax.axhline(0, color="k", lw=0.5)
        ax.axhspan(-2 / math.sqrt(max(n_ok, 1)), 2 / math.sqrt(max(n_ok, 1)), color="0.87", lw=0)
        ax.plot(lag_h, ac, color=col[aid], lw=1.4)
        for L in range(24, int(a.max_lag_h) + 1, 24):
            ax.axvline(L, color="0.5", ls=":", lw=0.8)
        pk_lag = ri = None
        edge = False
        if win.any():
            idx = np.flatnonzero(win)
            k = int(idx[np.argmax(ac[win])])
            pk_lag, ri = float(lag_h[k]), float(ac[k])
            edge = k in (idx[0], idx[-1])               # highest value at the window edge: no peak
            ax.plot(pk_lag, ri, "v", color="k")
            ax.text(pk_lag + 1, ri + 0.05, "no clear peak\n(max at window edge)" if edge else
                    f"peak {pk_lag:.1f} h\nRI = {ri:.2f}", fontsize=8)
        ax.set_xlim(0, a.max_lag_h); ax.set_ylim(-0.6, 1.05)
        ax.set_xticks(range(0, int(a.max_lag_h) + 1, 12))
        ax.set_xlabel("lag (h)"); ax.set_ylabel("autocorrelation")
        ax.set_title(f"{aid}: autocorrelation of {state} (grey = ±2/√N)", fontsize=9)
        ax = axs[r, 1]
        ls_peak = ls_pw = None
        if n_ok > 20 and np.nanvar(v) > 0:
            th = np.flatnonzero(ok) * bin_min / 60
            pw = lomb_scargle(th, v[ok], periods)
            j = int(np.argmax(pw))
            ls_peak, ls_pw = float(periods[j]), float(pw[j])
            ax.plot(periods, pw, color=col[aid], lw=1.4)
            ax.plot(ls_peak, ls_pw, "v", color="k")
            ax.text(ls_peak + 0.8, ls_pw, f"peak {ls_peak:.1f} h", fontsize=8)
            ax.set_ylim(0, ls_pw * 1.15)
        ax.axvline(24, color="0.5", ls=":", lw=0.8)
        ax.set_xlim(a.period_min, a.period_max)
        ax.set_xlabel("period (h)"); ax.set_ylabel("normalised power")
        ax.set_title(f"{aid}: Lomb-Scargle periodogram", fontsize=9)
        # chi-square periodogram (Sokolove & Bushell 1978), same period range, for comparison
        ax = axs[r, 2]
        chi_peak = chi_sig = None
        pg = chi2_periodogram(v, bin_min, a.period_min, a.period_max)
        if len(pg):
            ax.plot(pg["period_h"], pg["Qp"], color=col[aid], lw=1.2)
            ax.plot(pg["period_h"], pg["Qp_crit"], "r--", lw=0.8, label="p = 0.05")
            # Qp grows with the period (more degrees of freedom), so the peak is the largest excess
            # over the p = 0.05 line, not the largest Qp (as in ClockLab / ActogramJ)
            kk = int((pg["Qp"] - pg["Qp_crit"]).idxmax())
            chi_peak, chi_sig = float(pg.loc[kk, "period_h"]), bool(pg.loc[kk, "Qp"] > pg.loc[kk, "Qp_crit"])
            ax.plot(chi_peak, pg.loc[kk, "Qp"], "v", color="k")
            ax.text(chi_peak + 0.8, pg.loc[kk, "Qp"], f"peak {chi_peak:.1f} h", fontsize=8)
            ax.legend(fontsize=8, frameon=False, loc="upper left")
        ax.axvline(24, color="0.5", ls=":", lw=0.8)
        ax.set_xlim(a.period_min, a.period_max)
        ax.set_xlabel("period (h)"); ax.set_ylabel("Qp")
        ax.set_title(f"{aid}: chi-square periodogram", fontsize=9)
        w = ld[ld.id == aid].pivot(index="cycle_start", columns="phase", values=f"frac_{tag}")
        w = w.reindex(columns=["light", "dark"])
        summ.append(dict(id=aid, state=state, bin_min=bin_min, data_h=round(n_ok * bin_min / 60, 1),
                         n_cycles=int(w.dropna().shape[0]),
                         light_mean=round(float(w["light"].mean()), 3), dark_mean=round(float(w["dark"].mean()), 3),
                         acf_peak_h=round(pk_lag, 2) if pk_lag is not None else "",
                         rhythmicity_index=round(ri, 3) if ri is not None else "",
                         acf_note="max at window edge (no peak)" if edge else "",
                         ls_peak_h=round(ls_peak, 2) if ls_peak is not None else "",
                         ls_power=round(ls_pw, 3) if ls_pw is not None else "",
                         chi2_peak_h=round(chi_peak, 2) if chi_peak is not None else "",
                         chi2_above_p05=chi_sig if chi_sig is not None else ""))
    fig.tight_layout()
    fig.savefig(prj.plots_dir / f"rhythm_acf_lombscargle_{tag}.png", dpi=150)
    plt.close(fig)
    s = pd.DataFrame(summ)
    s.to_csv(prj.pred_dir / f"rhythm_summary_{tag}.csv", index=False)
    print(s.to_string(index=False))
    print(f"Figures: {prj.plots_dir}/rhythm_light_dark_{tag}.png, rhythm_acf_lombscargle_{tag}.png\n"
          f"Tables:  {prj.pred_dir}/rhythm_summary_{tag}.csv, rhythm_light_dark_{tag}.csv\n"
          "Note: the grey ACF band assumes independent bins; neighbouring bins are correlated, so use the "
          "peak position and height (RI), not the band, as the result.")


def _runs(tf):
    d = np.diff(np.concatenate([[0], tf.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1


# =========================================================================================
# Step 8: review (spot-check predictions on new videos)
# =========================================================================================
def cmd_review(prj, a):
    prj.require()
    parts = sorted(prj.parts_dir.glob("*.csv"))
    if not parts:
        sys.exit("No predictions to review.")
    df = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in parts], ignore_index=True)
    df = df[df["label"] != ""]
    if a.video_name:
        df = df[df["video_name"].str.contains(a.video_name, regex=False)]
    rng = np.random.default_rng(a.seed)
    pick = pd.concat([g.sample(min(len(g), a.per_class), random_state=int(rng.integers(1e9)))
                      for _, g in df.groupby("label")], ignore_index=True)
    vids = prj.videos()
    rows = prj.labels()
    known = {r["sample_id"] for r in rows}
    todo = []
    for key, g in pick.groupby("video_key"):
        vr = vids.get(key)
        if vr is None or not Path(vr["video_path"]).exists():
            print(f"Video for {key} not found - skipped.")
            continue
        frames = {int(f) for f in g["frame"]}
        got = {f: fr for f, fr in read_frames(vr["video_path"], frames, "review frames", every_pct=25)}
        for _, r in g.iterrows():
            f = int(r["frame"]); fr = got.get(f)
            sid = f"{key}_f{f:07d}_{r['id']}"
            if fr is None or sid in known:
                continue
            an = next(x for x in prj.cfg["animals"] if x["id"] == r["id"])
            small = reduce_crop(fr[an["y"]:an["y"] + an["h"], an["x"]:an["x"] + an["w"]], prj.s("image_max_side"), 100)
            stamp = r["sample_datetime"].replace(":", "-").replace(" ", "_").replace(".", "-")
            rel = f"samples/{r['id']}/{r['id']}_{stamp}_f{f:07d}_review.jpg"
            imwrite_jpg(prj.dir / rel, small, prj.s("jpeg_quality"))
            todo.append(dict(sample_id=sid, id=r["id"], video_key=key, video_name=r["video_name"], frame=f,
                             time_s=r["sample_s"], datetime=r["sample_datetime"], label="", source="review",
                             labeled_at="", image=rel, _pred=r["label"]))
    random.Random(a.seed).shuffle(todo)
    print(f"{len(todo)} predictions to check (the prediction is NOT shown, to avoid bias).")
    rows += todo
    prj.update_labels(todo, add_new=True)
    label_ui(prj, todo, rows, "review", on_save=lambda: prj.update_labels(todo, add_new=True))
    prj.update_labels(todo, add_new=True)
    done = [r for r in todo if r["label"] in CLASSES]
    if not done:
        return
    cmp_ = pd.DataFrame([dict(id=r["id"], video_name=r["video_name"], datetime=r["datetime"],
                              predicted=r["_pred"], manual=r["label"]) for r in done])
    prj.qc_dir.mkdir(parents=True, exist_ok=True)
    out = prj.qc_dir / f"review_{dt.datetime.now():%Y%m%d_%H%M}.csv"
    cmp_.to_csv(out, index=False)
    scored = cmp_[cmp_["predicted"] != UNKNOWN]
    print("\nReview: predicted (rows) vs manual (columns)\n" + pd.crosstab(cmp_["predicted"], cmp_["manual"]).to_string())
    if len(scored):
        print(f"agreement on confident predictions: {(scored['predicted'] == scored['manual']).mean():.1%} (n={len(scored)})")
    print(f"Saved: {out}. The checked photos were added to labels.csv (source=review): "
          "run 'train' again to include them.")


# =========================================================================================
# CLI / menu
# =========================================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", default=str(DEFAULT_PROJECT), help="project folder (default: beside this script)")
    sp = p.add_subparsers(dest="cmd")
    s = sp.add_parser("setup"); s.add_argument("--video"); s.add_argument("--animals", type=int)
    s.add_argument("--prefix", help="ID prefix, e.g. millipede -> millipede1..N"); s.add_argument("--force", action="store_true")
    s.add_argument("--recording-start")
    s = sp.add_parser("sample"); s.add_argument("--video", nargs="+")
    s.add_argument("--total", type=int, help="TOTAL photos per animal over all given videos (skips the dialog)")
    s.add_argument("--per-hour", type=float, help="photos per hour per animal (skips the dialog)")
    s.add_argument("--workers", type=int, default=1, help="videos read in parallel")
    s.add_argument("--discard-unlabelled", action="store_true",
                   help="first delete all photos not labelled yet (labelled photos are kept)")
    s.add_argument("--keep-unlabelled", action="store_true", help="add photos without asking about unlabelled ones")
    s.add_argument("--seed", type=int, default=42); s.add_argument("--recording-start")
    s = sp.add_parser("label"); s.add_argument("--seed", type=int, default=1); s.add_argument("--relabel", choices=CLASSES)
    sp.add_parser("check")
    s = sp.add_parser("repair"); s.add_argument("--all", action="store_true", help="also unlabelled photos")
    s.add_argument("--workers", type=int, default=1)
    s = sp.add_parser("train"); s.add_argument("--seed", type=int, default=42); s.add_argument("--device", default="auto")
    s.add_argument("--on-shortage", choices=["ask", "enrich", "ignore", "continue"], default="ask")
    s.add_argument("--min-per-class", type=int); s.add_argument("--reset-ignored", action="store_true")
    s.add_argument("--enrich-video", help="video for extra photos (default: random unsampled one)")
    s.add_argument("--enrich-n", type=int, help="extra photos per short class")
    s = sp.add_parser("enrich"); s.add_argument("--classes", nargs="+", choices=CLASSES)
    s.add_argument("--enrich-video"); s.add_argument("--enrich-n", type=int); s.add_argument("--device", default="auto")
    s = sp.add_parser("predict"); s.add_argument("--video", nargs="+"); s.add_argument("--interval", type=float)
    s.add_argument("--threshold", type=float); s.add_argument("--device", default="auto")
    s.add_argument("--overwrite", action="store_true"); s.add_argument("--recording-start"); s.add_argument("--min-run", type=int)
    s = sp.add_parser("review"); s.add_argument("--per-class", type=int, default=10); s.add_argument("--video-name")
    s.add_argument("--seed", type=int, default=7)
    s = sp.add_parser("report"); s.add_argument("--min-run", type=int)
    s = sp.add_parser("actogram", help="actogram per animal (24 h rows; --double for 48 h) + periodogram")
    s.add_argument("--state", default="Curling", choices=CLASSES, help="state plotted as black bars")
    s.add_argument("--bin-min", type=float, default=10, help="bin size (min)")
    s.add_argument("--start-hour", type=float, default=0, help="clock hour at the left edge (e.g. 12)")
    s.add_argument("--dark", help="dark phase to shade, e.g. 19:00-07:00")
    s.add_argument("--min-coverage", type=float, default=0.5, help="min fraction of a bin scored")
    s.add_argument("--period-min", type=float, default=16); s.add_argument("--period-max", type=float, default=32)
    s.add_argument("--ids", nargs="+", help="only these animals")
    s.add_argument("--double", action="store_true", help="double plot (48 h per row); default 24 h per row")
    s = sp.add_parser("rhythm", help="daily pattern check: light vs dark, autocorrelation, Lomb-Scargle, chi-square")
    s.add_argument("--state", default="Curling", choices=CLASSES, help="state analysed")
    s.add_argument("--dark", default="19:00-07:00", help="dark phase (default 19:00-07:00)")
    s.add_argument("--bin-min", type=float, default=10, help="bin size (min)")
    s.add_argument("--min-coverage", type=float, default=0.5, help="min fraction of a bin scored")
    s.add_argument("--phase-coverage", type=float, default=0.5,
                   help="min fraction of a light or dark phase with data to use that phase")
    s.add_argument("--max-lag-h", type=float, default=72, help="autocorrelation up to this lag (h)")
    s.add_argument("--ri-min", type=float, default=16); s.add_argument("--ri-max", type=float, default=32)
    s.add_argument("--period-min", type=float, default=4); s.add_argument("--period-max", type=float, default=48)
    s.add_argument("--ids", nargs="+", help="only these animals")
    s = sp.add_parser("movie", help="fast movie per animal: actogram + moving cursor + scored photo")
    s.add_argument("--ids", nargs="+", help="only these animals")
    s.add_argument("--step-min", type=float, default=2, help="minutes of recording per movie frame")
    s.add_argument("--fps", type=float, default=30, help="movie frame rate")
    s.add_argument("--figure", choices=["states", "bars"], default="states",
                   help="left panel: posture colours (states) or fraction of --state per bin (bars)")
    s.add_argument("--state", default="Curling", choices=CLASSES, help="state of the bars figure")
    s.add_argument("--bin-min", type=float, default=10); s.add_argument("--min-coverage", type=float, default=0.5)
    s.add_argument("--start-hour", type=float, default=0, help="clock hour at the left edge (e.g. 12)")
    s.add_argument("--dark", help="dark phase to shade, e.g. 19:00-07:00")
    s.add_argument("--workers", type=int, default=1, help="videos read in parallel")
    s.add_argument("--exact", action="store_true",
                   help="read videos sequentially: exact scored frame (slower) instead of seeking")
    s.add_argument("--photo-px", type=int, default=470, help="photo size in the movie (px)")
    a = p.parse_args()
    prj = Project(a.project)
    if a.cmd is None:                                    # menu for double-click use
        steps = ["setup", "sample", "label", "check", "train", "predict", "review", "report", "actogram",
                 "rhythm", "movie", "enrich", "repair"]
        names = {"rhythm": "rhythm  (daily pattern check: light/dark, autocorrelation, periodograms)",
                 "movie": "movie  (actogram + moving cursor + scored photo)"}
        k = ask_int("CURL classifier (claude)", "\n".join(f"{i + 1} = {names.get(s, s)}" for i, s in enumerate(steps))
                    + f"\n\nproject: {prj.dir}", 1, 1, len(steps))
        if not k:
            return
        a = p.parse_args(["--project", a.project, steps[k - 1]])
    print(f"=== curl_classifier_claude {VERSION} | {a.cmd} | project: {prj.dir}")
    {"setup": cmd_setup, "sample": cmd_sample, "label": cmd_label, "check": cmd_check, "train": cmd_train,
     "predict": cmd_predict, "review": cmd_review, "report": cmd_report, "enrich": cmd_enrich,
     "repair": cmd_repair, "actogram": cmd_actogram,
     "rhythm": cmd_rhythm, "movie": cmd_movie}[a.cmd](prj, a)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. Everything done so far is saved in the project folder.")
