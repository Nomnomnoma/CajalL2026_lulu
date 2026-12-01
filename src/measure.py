"""Pixel change in each hand-drawn ROI over time. One pass per video; nothing else.

    python measure.py              # all annotated videos, in parallel; skips ones already done
    python measure.py --force      # recompute
    python measure.py --test 600   # first 600 s of the first video

For every sample (SAMPLE_FPS, i.e. every 0.5 s) and ROI, compared with the sample LAG_S (2 s) earlier:
  delta        = frame_t - frame_(t-2s), inside the polygon
  delta       -= median(delta)  -> removes a uniform brightness change (dimming, exposure). The median,
                                   not the mean: the moving animal shifts the mean, not the median
                                   (the floor is most of the ROI). Tested: same sensitivity as no
                                   correction, ~85-95% less light-switch artefact in changed_px.
  changed_px   number of ROI pixels with |delta| > DIFF_THRESHOLD
  mean_diff    mean |delta| over the ROI (no threshold)
plus frame_lum (whole-frame brightness, to see lights on/off). The 2 s lag (instead of comparing
consecutive samples 0.5 s apart) lets slow movements accumulate while noise does not: on test clips
the still-vs-moving separation was 3x (day) to 6x (night) larger. No classification here; the
'moving' threshold is applied in the notebook. After a camera move (segment boundary) the first
LAG_S seconds are empty.

Output: analysis/pixel_change/<video>.parquet, columns time, segment, frame_lum, <roi>__changed_px, <roi>__mean_diff
"""
import argparse
import json
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config as C
from video_io import iter_frames, start_time, videos

OUT = C.OUT_DIR / "pixel_change"


def masks_for(rois):
    """name -> (bbox, boolean mask of the bbox crop) for fast per-ROI measurement."""
    out = {}
    for n, poly in rois.items():
        p = np.asarray(poly, np.int32)
        x0, y0 = p.min(0)
        x1, y1 = p.max(0) + 1
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [p - [x0, y0]], 1)
        out[n] = ((x0, y0, x1, y1), m.astype(bool))
    return out


def preprocess(raw):
    return cv2.GaussianBlur(raw, (C.BLUR_KSIZE, C.BLUR_KSIZE), 0)


def roi_delta(f, prev, roi):
    """|frame - previous frame - median change| for the pixels inside one ROI (1-D float array)."""
    (x0, y0, x1, y1), m = roi
    delta = f[y0:y1, x0:x1][m].astype(np.float32) - prev[y0:y1, x0:x1][m]
    return np.abs(delta - np.median(delta))


def roi_change(f, prev, roi):
    """(changed_px, mean_diff) for one ROI between two preprocessed frames LAG_S apart."""
    d = roi_delta(f, prev, roi)
    return int(np.count_nonzero(d > C.DIFF_THRESHOLD)), float(d.mean())


def noise_threshold(x, k=C.MOVE_K):
    """Robust 'moving' threshold for one animal (and one light phase) from its mean_diff samples.
    noise level = mode of the distribution (most samples of a resting animal are pure noise);
    noise sd    = 1.4826 x median distance of the samples BELOW the mode (movement only adds values
                  above it, so this side is not contaminated even for an active animal).
    Returns (level, sd, threshold = level + k * sd). Needs a reasonable share of still samples."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    lo, hi = np.quantile(x, [0.005, 0.6])                    # look for the noise peak in the lower part
    h, e = np.histogram(x[(x >= lo) & (x <= hi)], bins=200)
    h = np.convolve(h, np.ones(5) / 5, mode="same")          # light smoothing of the histogram
    level = float((e[:-1] + e[1:])[np.argmax(h)] / 2)
    below = level - x[x < level]
    sd = float(1.4826 * np.median(below)) if below.size else np.nan
    return level, sd, level + k * sd


def process(video: Path, max_seconds=None, force=False):
    out = OUT / (video.stem + ("_test" if max_seconds else "") + ".parquet")
    if out.exists() and not force:
        return f"skip {out.name} (exists)"
    segs = json.loads(C.ROI_FILE.read_text()).get(video.name)
    if not segs:
        return f"skip {video.name}: not annotated (run annotate.py)"
    names = sorted({n for s in segs for n in s["rois"]})
    seg_masks = [masks_for(s["rois"]) for s in segs]
    starts = np.array([s["start_s"] for s in segs])
    lag = int(round(C.LAG_S * C.SAMPLE_FPS))                 # in samples
    buf = deque(maxlen=lag + 1)                               # frames of the current segment only
    rows, prev_seg, tic = [], None, time.time()
    for i, raw in iter_frames(video, max_seconds=max_seconds):
        t = i / C.SAMPLE_FPS
        k = int(np.searchsorted(starts, t, side="right") - 1)
        if k != prev_seg:
            buf.clear()                                       # never compare across a camera move
        f = preprocess(raw)
        buf.append(f)
        row = [i, k, float(f.mean())]
        for n in names:
            roi = seg_masks[k].get(n)
            row += list(roi_change(f, buf[0], roi)) if (roi and len(buf) > lag) else [np.nan, np.nan]
        rows.append(row)
        prev_seg = k
    cols = ["sample", "segment", "frame_lum"] + [f"{n}__{m}" for n in names for m in ("changed_px", "mean_diff")]
    df = pd.DataFrame(rows, columns=cols)
    elapsed = pd.to_timedelta(df["sample"] / C.SAMPLE_FPS * C.CLOCK_SCALE, unit="s")
    df.insert(0, "time", pd.Timestamp(start_time(video)) + elapsed)
    df = df.astype({c: "float32" for c in cols[2:]})
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return f"{out.name}: {len(df) / C.SAMPLE_FPS / 3600:.2f} h in {(time.time() - tic) / 60:.1f} min"


def load():
    """All measured videos, one table indexed by time."""
    files = sorted(p for p in OUT.glob("*.parquet") if not p.stem.endswith("_test"))
    return pd.concat([pd.read_parquet(p) for p in files]).sort_values("time").set_index("time")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=float)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.test:
        print(process(videos()[0], max_seconds=a.test, force=True))
        return
    vids = videos()
    with ProcessPoolExecutor(min(4, len(vids))) as ex:
        for msg in ex.map(process, vids, [None] * len(vids), [a.force] * len(vids)):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
