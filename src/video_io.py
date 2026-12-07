"""Fast sequential frame reading through ffmpeg.

These AVIs have no seek index (ffmpeg cannot seek with -ss), so every tool reads them
front to back. ffmpeg decodes with all cores, drops to SAMPLE_FPS, downscales and converts
to grey before Python ever sees a frame, which is what keeps a 12 h video at a few minutes.
"""
import re
import shutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config as C

def _ffmpeg() -> str:
    """ffmpeg on PATH, else the binary bundled with the imageio-ffmpeg package."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


FFMPEG = _ffmpeg()

_TS = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})-(\d{3})")


# clock_corrections.csv (next to sessions.csv): videos whose recorder clock was wrong (e.g. started from a laptop in
# another timezone). shift_s is added to the file-name time and to every Timers.txt timestamp; the raw files stay as they are.
CLOCK_CSV = C.SESSIONS_CSV.with_name("clock_corrections.csv")
_SHIFT = ({(r["folder"].replace("\\", "/").strip("/").lower(), r["video"]): float(r["shift_s"])
           for r in pd.read_csv(CLOCK_CSV, sep=C.csv_sep(CLOCK_CSV), encoding="utf-8-sig", dtype=str).to_dict("records")} if CLOCK_CSV.exists() else {})


def clock_shift(video: Path) -> timedelta:
    """Correction of this video's recorder clock (clock_corrections.csv); 0 for almost every video."""
    try:
        folder = video.parent.relative_to(C.ROOT).as_posix().lower()
    except ValueError:
        folder = ""
    return timedelta(seconds=_SHIFT.get((folder, video.stem), 0.0))


def start_time(video: Path) -> datetime:
    """Recording start from the filename, e.g. '..._2026-11-13_12-51-11-176_Top.avi' (+ clock_shift).
    Checked against the burned-in clock: frame 9000 -> 13:01:11.2 vs overlay 13:01:11.6."""
    m = _TS.search(video.name)
    if not m:
        raise ValueError(f"no timestamp in {video.name}")
    d, hh, mm, ss, ms = m.groups()
    return datetime.fromisoformat(f"{d}T{hh}:{mm}:{ss}") + timedelta(milliseconds=int(ms)) + clock_shift(video)


def timers_path(video: Path) -> Path:
    return video.with_name(video.stem + "_Timers.txt")


def frame_times(video: Path):
    """Timestamp of every frame (datetime64 array) from <video>_Timers.txt (+ clock_shift); None if missing or empty."""
    p = timers_path(video)
    if not p.exists() or p.stat().st_size == 0:
        return None
    d = pd.read_csv(p, sep="\t", skiprows=2, names=["i", "ts"])     # 2 header lines
    if len(d) < 2:
        return None
    if (d["i"].values != np.arange(1, len(d) + 1)).any():
        raise ValueError(f"{p.name}: frame numbers are not continuous")
    return (pd.to_datetime(d["ts"], format="%Y-%m-%d_%H-%M-%S.%f") + clock_shift(video)).values


def sample_frames(samples):
    """Frame number (from 0) that ffmpeg's fps filter delivers for each sample: the last frame nearer to this
    sample than to the next one (tested at 15 -> 2 fps: 3, 11, 18, 26...)."""
    r = C.VIDEO_FPS / C.SAMPLE_FPS
    return np.ceil((np.asarray(samples) + 0.5) * r).astype(int) - 1


def sample_times(video: Path, samples):
    """(time of each sample, estimated) from the timestamp of its frame. estimated = True where there is
    no timestamp: frames after the end of Timers.txt (extrapolated), or the whole file if there is no Timers.txt."""
    f = sample_frames(samples)
    ts = frame_times(video)
    if ts is None:
        print(f"WARNING {video.name}: no usable Timers.txt, times estimated from the filename", flush=True)
        t = np.datetime64(start_time(video)) + (f / C.VIDEO_FPS * C.CLOCK_SCALE * 1e6).astype("timedelta64[us]")
        return t.astype("datetime64[ns]"), np.ones(len(f), bool)
    c = cv2.VideoCapture(str(video))
    nv = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    c.release()
    if nv > 0:
        f = np.minimum(f, nv - 1)
        if abs(nv - len(ts)) > 1:
            print(f"WARNING {video.name}: {nv} frames but {len(ts)} timestamps"
                  + ("; assuming the last ones are missing" if nv < len(ts) else
                     "; the last frames get extrapolated times"), flush=True)
    off = (ts[0] - np.datetime64(start_time(video))) / np.timedelta64(1, "s")
    if abs(off) > 60:
        print(f"WARNING {video.name}: first timestamp is {off:+.0f} s from the filename time; using the timestamps", flush=True)
    n = len(ts)
    est = f >= n
    t = ts[np.minimum(f, n - 1)].astype("datetime64[ns]")
    dt = (ts[-1] - ts[0]) / np.timedelta64(1, "ns") / (n - 1)          # real frame interval
    return t + (np.maximum(f - (n - 1), 0) * dt).astype("timedelta64[ns]"), est


def duration(video):
    """Video length (s) from the AVI header; instant, no decoding."""
    c = cv2.VideoCapture(str(video))
    n, fps = c.get(cv2.CAP_PROP_FRAME_COUNT), c.get(cv2.CAP_PROP_FPS)
    c.release()
    return float(n / fps) if n > 0 and fps > 0 else float("nan")


def iter_frames(video: Path, fps=C.SAMPLE_FPS, w=C.WORK_WIDTH, h=C.WORK_HEIGHT, max_seconds=None,
                start_seconds=None):
    """Yield (sample_index, grey uint8 frame of shape (h, w)).
    start_seconds still decodes from the beginning (no index), just without sending frames to Python:
    ~1 min per 2 h of video."""
    cmd = [FFMPEG, "-v", "error", "-threads", "0", "-i", str(video)]
    if start_seconds:
        cmd += ["-ss", str(start_seconds)]
    if max_seconds:
        cmd += ["-t", str(max_seconds)]
    cmd += ["-vf", f"fps={fps},scale={w}:{h}:flags=area,format=gray",
            "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 8)
    n = w * h
    i = 0
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield i, np.frombuffer(buf, np.uint8).reshape(h, w)
            i += 1
    finally:
        p.stdout.close()
        p.wait()


def videos():
    return sorted(C.DATA_DIR.glob(C.VIDEO_GLOB))
