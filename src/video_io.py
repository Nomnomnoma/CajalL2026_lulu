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

import numpy as np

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


def start_time(video: Path) -> datetime:
    """Recording start from the filename, e.g. '..._2026-11-13_12-51-11-176_Top.avi'.
    Checked against the burned-in clock: frame 9000 -> 13:01:11.2 vs overlay 13:01:11.6."""
    m = _TS.search(video.name)
    if not m:
        raise ValueError(f"no timestamp in {video.name}")
    d, hh, mm, ss, ms = m.groups()
    return datetime.fromisoformat(f"{d}T{hh}:{mm}:{ss}") + timedelta(milliseconds=int(ms))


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
