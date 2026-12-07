"""Pixel change in each hand-drawn ROI over time. One pass per video; nothing else.

    python measure.py              # all annotated videos, in parallel; skips ones already done
    python measure.py --force      # recompute
    python measure.py --retime     # only correct the times of existing results from Timers.txt (seconds, no decoding)
    python measure.py --test 600   # first 600 s of the first video
    python measure.py --rec millipede detailed_1 --view bottom    # another recording / view than in config.py
    python measure.py --also 24    # also count at cutoff 24 (column <roi>__changed_px_c24), to compare cutoffs
    python measure.py --rec cockroach cajal_4             # any recording of sessions.csv: <recording>_<animal>

For every sample (SAMPLE_FPS, i.e. every 0.5 s) and ROI, compared with the sample LAG_S (2 s) earlier:
  delta        = frame_t - frame_(t-2s), inside the polygon
  delta       -= median(delta)  -> removes a uniform brightness change (dimming, exposure). The median,
                                   not the mean: the moving animal shifts the mean, not the median
                                   (the floor is most of the ROI). Tested: same sensitivity as no
                                   correction, ~85-95% less light-switch artefact in changed_px.
  changed_px   number of ROI pixels with |delta| > the recording's cutoff (config.diff_threshold; may differ light / dark)
  mean_diff    mean |delta| over the ROI (no threshold)
plus frame_lum (whole-frame brightness, to see lights on/off). The 2 s lag (instead of comparing
consecutive samples 0.5 s apart) lets slow movements accumulate while noise does not: on test clips
the still-vs-moving separation was 3x (day) to 6x (night) larger. No classification here; the
'moving' threshold is applied in the notebook. After a camera move (segment boundary) the first
LAG_S seconds are empty.

Output: analysis/pixel_change/<video>.parquet (bottom view: pixel_change_bottom/), columns time, segment, frame_lum, <roi>__changed_px, <roi>__mean_diff, work_width, time_estimated, lag_s
time is the timestamp of the sample's own frame (Timers.txt). time_estimated: no timestamp for that frame.
lag_s: real time to the compared sample (nominally LAG_S; differs if frames were lost or stamped late).
Recordings with a marked floor width are first shrunk to the scale of their species' baseline (ref_floor_px in config.py).
"""
import argparse
import json
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait
from multiprocessing import Manager
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import config as C
import exclusions
import lights
from video_io import duration, iter_frames, sample_times, videos



def work_size(segs, species=None):
    """(w, h) at which a video is measured: shrunk so its floor is as wide as in the species' baseline.
    Within 5% of the reference, or no floor marked: the normal 960x540."""
    widths = [s.get("floor_width") for s in segs]
    if not any(widths):
        return C.WORK_WIDTH, C.WORK_HEIGHT
    if not all(widths) or max(widths) > 1.05 * min(widths):
        raise ValueError("segments of one video have different floor widths")
    ref = C.ref_floor_px(species)
    if not ref:
        raise ValueError(f"floor width is marked here but not in the {species or C.SPECIES} baseline: mark it there first (annotate.py --floor)")
    k = ref / float(np.mean(widths))
    if k >= 0.95:
        if k > 1.05:
            print(f"warning: floor is smaller than the reference (x{1 / k:.2f}); not enlarged", flush=True)
        return C.WORK_WIDTH, C.WORK_HEIGHT
    return int(round(C.WORK_WIDTH * k / 2)) * 2, int(round(C.WORK_HEIGHT * k / 2)) * 2


def scale_rois(rois, w, h):
    """Polygons drawn in 960x540 px -> w x h px."""
    if (w, h) == (C.WORK_WIDTH, C.WORK_HEIGHT):
        return rois
    f = np.array([w / C.WORK_WIDTH, h / C.WORK_HEIGHT])
    # clipped to the frame: a corner on the last row / column can round to just outside the shrunk frame
    return {n: np.clip(np.rint(np.asarray(p) * f).astype(int), 0, [w - 1, h - 1]).tolist() for n, p in rois.items()}


def sustained(flag, min_s=None, dip_s=None):
    """Keep only runs of True that last at least min_s without interruption. flag: 1/0/NaN series indexed
    by time; NaN samples and recording gaps end a run, and NaN stays NaN.
    Dips of up to dip_s inside a movement are bridged first and count as movement."""
    need = int(round((C.MIN_MOVE_S if min_s is None else min_s) * C.SAMPLE_FPS))
    on = (flag == 1).values.copy()
    gap = np.r_[True, np.diff(flag.index.values) > np.timedelta64(int(2200 / C.SAMPLE_FPS), "ms")]  # late stamps reach ~1 s
    dip = int(round((C.MAX_DIP_S if dip_s is None else dip_s) * C.SAMPLE_FPS))
    if dip > 0:
        zero, new = (flag == 0).values, gap | np.r_[True, on[1:] != on[:-1]]
        start = np.flatnonzero(new)
        end = np.r_[start[1:], len(on)]                       # runs are [start, end)
        for a, b in zip(start, end):
            if b - a <= dip and a > 0 and b < len(on) and not gap[a] and not gap[b]                     and not on[a] and on[a - 1] and on[b] and zero[a:b].all():
                on[a:b] = True
    run = np.cumsum(gap | np.r_[True, on[1:] != on[:-1]])
    keep = on & (np.bincount(run)[run] >= need)
    return pd.Series(keep.astype(float), index=flag.index).where(flag.notna())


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


def roi_change(f, prev, roi, threshold=None):
    """(changed_px, mean_diff) for one ROI between two preprocessed frames LAG_S apart.
    threshold: grey-level cutoff; None = the one of the recording chosen in config.py (C.diff_threshold())."""
    d = roi_delta(f, prev, roi)
    return int(np.count_nonzero(d > (C.diff_threshold() if threshold is None else threshold))), float(d.mean())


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


def set_times(df, video):
    """Set time, time_estimated and lag_s from the timestamps of the frames."""
    t, est = sample_times(video, df["sample"].values)
    if "time" in df.columns:
        df["time"] = t
    else:
        df.insert(0, "time", t)
    df["time_estimated"] = est
    lag = int(round(C.LAG_S * C.SAMPLE_FPS))
    df["lag_s"] = df.groupby("segment")["time"].diff(lag).dt.total_seconds().astype("float32")
    return df


def time_note(df):
    bad = int(((df["lag_s"] - C.LAG_S).abs() > C.LAG_TOL_S).sum())
    return f"{bad} samples with lag off by > {C.LAG_TOL_S} s, {int(df['time_estimated'].sum())} without timestamp"


def retime():
    """Correct the times of the existing results; the measured values are not touched."""
    for p in sorted(C.PC_DIR.glob("*.parquet")):
        if p.stem.endswith("_test"):
            continue
        df = pd.read_parquet(p)
        old = df["time"].copy()
        df = set_times(df, C.DATA_DIR / (p.stem + ".avi"))
        tmp = p.with_suffix(".tmp")
        df.to_parquet(tmp)
        tmp.replace(p)
        d = (df["time"] - old).dt.total_seconds()
        print(f"{p.name}: times shifted by {d.min():.2f} to {d.max():.2f} s; {time_note(df)}", flush=True)


def recording_thresholds(x, phase, recording, k=C.MOVE_K):
    """Noise threshold of one animal for every recording and light phase. Returns a table (one row each).
    The estimate fails if the animal hardly rests (the 'noise' peak is then movement: level or sd far above
    the animal's other recordings) or if there is too little data. Those rows get the median threshold of the
    good recordings in the same phase (source = 'fallback'). With fewer than 3 recordings in a phase, high
    estimates cannot be recognised: check those by eye."""
    g = pd.DataFrame({"x": np.asarray(x, float), "phase": np.asarray(phase), "recording": np.asarray(recording)}).dropna()
    rows = []
    for (ph, rec), d in g.groupby(["phase", "recording"]):
        ok = len(d) >= MIN_NOISE_S * C.SAMPLE_FPS
        lvl, sd, thr = noise_threshold(d["x"], k) if ok else (np.nan, np.nan, np.nan)
        rows.append(dict(phase=ph, recording=rec, hours=len(d) / C.SAMPLE_FPS / 3600, noise_level=lvl, noise_sd=sd, estimate=thr))
    t = pd.DataFrame(rows)
    t["threshold"], t["source"] = t["estimate"], "own"
    for ph, d in t.groupby("phase"):
        bad = ~np.isfinite(d["estimate"])
        if (~bad).sum() >= 3:
            bad |= (d["noise_level"] > LEVEL_MAX * d["noise_level"].median()) | (d["noise_sd"] > SD_MAX * d["noise_sd"].median())
        t.loc[d.index[bad], "threshold"] = d.loc[~bad, "estimate"].median()
        t.loc[d.index[bad], "source"] = "fallback"
    return t


MIN_NOISE_S = 1800         # shortest stretch (s) of one light phase from which noise is estimated
LEVEL_MAX, SD_MAX = 1.25, 3.0   # noise level / sd above this x the animal's median = not noise but movement

PROGRESS_EVERY = 1200      # samples (10 min of video) between progress updates from a worker


def out_path(video: Path, test=False):
    return C.PC_DIR / (video.stem + ("_test" if test else "") + ".parquet")


def stale_note(out, segs):
    """Warn when an existing result was measured at another scale or cutoff than rois.json / config now give."""
    try:
        now = work_size(segs)[0] if segs else None
        cols = pq.read_schema(out).names
        if "time_estimated" not in cols:
            return "; but has the old times: run --retime"
        was = int(pd.read_parquet(out, columns=["work_width"])["work_width"].iloc[0]) if "work_width" in cols else C.WORK_WIDTH
        d = pd.read_parquet(out, columns=["time"] + (["diff_threshold"] if "diff_threshold" in cols else []))
    except ValueError as e:
        return f"; {e}"
    cut = d["diff_threshold"].astype(int).values if "diff_threshold" in d else C.DIFF_THRESHOLD
    dark = lights.scheduled(pd.DatetimeIndex(d["time"]))[0] == "dark"
    if (cut != np.where(dark, C.diff_threshold(phase="dark"), C.diff_threshold())).any():
        return f"; but measured with another cutoff than now ({C.diff_threshold()} light / {C.diff_threshold(phase='dark')} dark): rerun with --force"
    return "" if now in (None, was) else f"; but measured at width {was}, now {now}: rerun with --force"


def process(video: Path, max_seconds=None, force=False, progress=None, also=()):
    """progress: optional shared dict; this worker writes {video name: samples done} into it.
    also: extra cutoffs to count as well, saved as <roi>__changed_px_c<cutoff> (to compare cutoffs without re-measuring)."""
    out = out_path(video, bool(max_seconds))
    segs = json.loads(C.ROI_FILE.read_text()).get(video.name) if C.ROI_FILE.exists() else None
    if out.exists() and not force:
        return f"skip {out.name} (exists{stale_note(out, segs)})"
    if not segs:
        return f"skip {video.name}: not annotated (run annotate.py)"
    names = sorted({n for s in segs for n in s["rois"]})
    try:
        w, h = work_size(segs)
    except ValueError as e:
        return f"skip {video.name}: {e}"
    seg_masks = [masks_for(scale_rois(s["rois"], w, h)) for s in segs]
    starts = np.array([s["start_s"] for s in segs])
    lag = int(round(C.LAG_S * C.SAMPLE_FPS))                 # in samples
    buf = deque(maxlen=lag + 1)                               # frames of the current segment only
    cut_light, cut_dark = C.diff_threshold(), C.diff_threshold(phase="dark")
    two = cut_dark != cut_light                               # own cutoff in the dark: count both, choose below
    rows, prev_seg, tic = [], None, time.time()
    for i, raw in iter_frames(video, w=w, h=h, max_seconds=max_seconds):
        t = i / C.SAMPLE_FPS
        k = int(np.searchsorted(starts, t, side="right") - 1)
        if k != prev_seg:
            buf.clear()                                       # never compare across a camera move
        f = preprocess(raw)
        buf.append(f)
        row = [i, k, float(f.mean())]
        for n in names:
            roi = seg_masks[k].get(n)
            if roi and len(buf) > lag:
                d = roi_delta(f, buf[0], roi)
                row += [np.count_nonzero(d > cut_light), float(d.mean())] + ([np.count_nonzero(d > cut_dark)] if two else [])                        + [np.count_nonzero(d > c) for c in also]
            else:
                row += [np.nan] * ((3 if two else 2) + len(also))
        rows.append(row)
        prev_seg = k
        if progress is not None and i % PROGRESS_EVERY == 0:
            progress[video.name] = i
    if progress is not None:
        progress[video.name] = len(rows)
    cols = ["sample", "segment", "frame_lum"] + [f"{n}__{m}" for n in names
                                                 for m in ("changed_px", "mean_diff") + (("changed_px_dark",) if two else ())
                                                 + tuple(f"changed_px_c{c}" for c in also)]
    df = pd.DataFrame(rows, columns=cols)
    df = df.astype({c: "float32" for c in cols[2:]})
    df["work_width"] = np.int16(w)                            # frame width measured at (960 = not shrunk)
    set_times(df, video)
    dark = (lights.scheduled(pd.DatetimeIndex(df["time"]))[0] == "dark") if two else np.zeros(len(df), bool)
    for n in names * two:                                     # scheduled dark samples: the count at the dark cutoff
        df[f"{n}__changed_px"] = df[f"{n}__changed_px"].where(~dark, df.pop(f"{n}__changed_px_dark"))
    df["diff_threshold"] = np.where(dark, cut_dark, cut_light).astype(np.int16)   # grey-level cutoff used for changed_px
    C.PC_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return f"{out.name}: {len(df) / C.SAMPLE_FPS / 3600:.2f} h in {(time.time() - tic) / 60:.1f} min, measured at {w}x{h}; {time_note(df)}"


def load():
    """All measured videos, one table indexed by time; periods in exclusions.csv are blank."""
    files = sorted(p for p in C.PC_DIR.glob("*.parquet") if not p.stem.endswith("_test"))
    df = pd.concat([pd.read_parquet(p).assign(recording=p.stem) for p in files]).sort_values("time").set_index("time")
    return exclusions.apply(df, df.index, C.SPECIES, C.RECORDING_KEY)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=float)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--retime", action="store_true")
    ap.add_argument("--rec", nargs=2, metavar=("SPECIES", "RECORDING"), help="e.g. millipede detailed_1 (default: config.py)")
    ap.add_argument("--view", choices=["top", "bottom"], help="default: config.py VIEW")
    ap.add_argument("--also", type=int, nargs="+", default=[], help="extra cutoffs to count too, e.g. --also 24")
    a = ap.parse_args(argv)
    C.use(*(a.rec or (None, None)), a.view)
    print(f"{C.SPECIES} {C.RECORDING_KEY}, {C.VIEW} view: {C.DATA_DIR} -> {C.PC_DIR}", flush=True)
    if a.retime:
        retime()
        return
    if a.test:
        print(process(videos()[0], max_seconds=a.test, force=True, also=tuple(a.also)))
        return
    vids = videos()
    todo = [v for v in vids if a.force or not out_path(v).exists()]
    total = sum(duration(v) for v in todo) * C.SAMPLE_FPS        # samples still to measure
    workers = max(1, min(4, len(vids)))
    print(f"{len(todo)} of {len(vids)} videos to measure ({total / C.SAMPLE_FPS / 3600:.1f} h of video), "
          f"{workers} at a time; overall progress is printed every 25%", flush=True)
    tic, mark = time.time(), 25
    with Manager() as mgr, ProcessPoolExecutor(workers, initializer=C.use, initargs=(C.SPECIES, C.RECORDING_KEY, C.VIEW)) as ex:
        prog = mgr.dict()
        pending = {ex.submit(process, v, None, a.force, prog, tuple(a.also)) for v in vids}
        while pending:
            done, pending = wait(pending, timeout=10)
            for f in done:
                print(f.result(), flush=True)                      # one line per finished video
            pct = 100 * sum(prog.values()) / total if total > 0 else 0
            while mark < 100 and pct >= mark:
                el = (time.time() - tic) / 60
                print(f"--- overall {mark}%  ({el:.0f} min so far, ~{el * (100 - pct) / pct:.0f} min left)", flush=True)
                mark += 25
    print(f"--- done in {(time.time() - tic) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
