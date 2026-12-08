"""Blind labelling clips from a measured recording, to choose the movement cutoffs (03_calibration.ipynb).

    import clips
    w = clips.windows("cockroach", "baseline")          # every 7-s window of every animal, with its changed_px
    c = clips.choose(w, per_stratum=4)                  # a random set, the same number in every px range and phase
    clips.write(c, clips.set_dir("cockroach", "baseline", "set1"))   # the clips + answer key, in the DATA folder

A window = WIN samples (7 s, the length of a movement piece in src/extraction/states.py) of one animal, on a fixed grid.
Its clip shows the animal's polygon area at the full video frame rate: CONTEXT_S before, the judged stretch
(from LAG_S before the first sample, since each sample compares with the frame LAG_S earlier, to the last sample),
CONTEXT_S after. A strip on top says "clip N", with "JUDGE NOW" in yellow during the judged stretch.

Stratified sampling: windows are grouped by their peak changed_px (STRATA) and light / dark phase, and the same
number is drawn from each group, spread over the animals. The cutoffs lie between rare and common values, so a purely
random sample would be almost all still windows; this one puts many clips near the borders. The pixel numbers are
in answer_key_do_not_open.csv; the clips are numbered in random order, so the number tells nothing.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "extraction"))
import config as C          # noqa: E402
import lights               # noqa: E402
from video_io import sample_frames   # noqa: E402

WIN = int(7 * C.SAMPLE_FPS)                         # samples per window (7 s)
STRATA = [0, 25, 50, 100, 150, 200, 325, 500, 1000, 3000, 10000]   # peak changed_px; above the last = artefact
CONTEXT_S = 3.0                                     # shown before and after the judged stretch
BANNER = 50                                         # px, the text strip on top (label_gui.py reads it)
MAX_SIDE, MIN_SIDE = 720, 360                       # clip size (px, without the strip)
KEY = "answer_key_do_not_open.csv"


def set_dir(species, recording, name, view=None):
    """Folder of one clip set, in the recording's DATA folder: <video folder>/analysis/calibration/<name>."""
    C.use(species, recording, view or C.main_view(species, recording))
    return C.OUT_DIR / "calibration" / name


def _animals(species, recording):
    p = C.SESSIONS_CSV.with_name("animals.csv")
    t = pd.read_csv(p, sep=C.csv_sep(p), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    t = t[(t["species"] == species) & (t["recording"] == recording)]
    return dict(zip(t["roi"], t["animal"]))


def windows(species, recording, view=None):
    """Every complete 7-s window of every animal: video, segment, roi, animal, s0 (first sample), time, phase,
    peak / median changed_px, px (the WIN values, ';'-joined) and px_c<k> for every extra cutoff measured with
    measure.py --also k. Windows with a missing sample, across a camera move, or above the last STRATA edge are left out."""
    C.use(species, recording, view or C.main_view(species, recording))
    names, rows = _animals(species, recording), []
    for v in sorted(C.DATA_DIR.glob(C.VIDEO_GLOB)):
        f = C.PC_DIR / (v.stem + ".parquet")
        if not f.exists():
            print(f"skip {v.name}: not measured")
            continue
        d = pd.read_parquet(f)
        n = len(d) // WIN * WIN
        seg = d["segment"].values[:n].reshape(-1, WIN)
        smp = d["sample"].values[:n].reshape(-1, WIN)
        ok = (seg == seg[:, :1]).all(1) & (np.diff(smp, axis=1) == 1).all(1)
        for col in [c for c in d.columns if c.endswith("__changed_px")]:
            roi = col.split("__")[0]
            x = d[col].values[:n].reshape(-1, WIN)
            good = ok & ~np.isnan(x).any(1) & (np.nanmax(np.where(np.isnan(x), 0, x), 1) <= STRATA[-1])
            if not good.any():
                continue
            k = np.flatnonzero(good)
            w = pd.DataFrame({"video": v.stem, "segment": seg[k, 0], "roi": roi, "animal": names.get(roi, roi),
                              "s0": smp[k, 0], "time": d["time"].values[k * WIN],
                              "peak": x[k].max(1), "median": np.median(x[k], 1),
                              "px": [";".join(map(str, r.astype(int))) for r in x[k]]})
            for extra in [c for c in d.columns if c.startswith(roi + "__changed_px_c")]:
                y = d[extra].values[:n].reshape(-1, WIN)[k]
                w["px_c" + extra.rsplit("_c", 1)[1]] = [";".join(map(str, r.astype(int))) if not np.isnan(r).any() else ""
                                                        for r in y]
            rows.append(w)
    if not rows:
        raise FileNotFoundError(f"{species} {recording}: nothing measured in {C.PC_DIR}")
    w = pd.concat(rows, ignore_index=True)
    w["phase"] = lights.scheduled(pd.DatetimeIndex(w["time"]))[0]
    w["stratum"] = pd.cut(w["peak"], STRATA, right=False,
                          labels=[f"{a}-{b}" for a, b in zip(STRATA[:-1], STRATA[1:])])
    w.attrs.update(species=species, recording=recording, view=C.VIEW)
    return w


def counts(w):
    """Windows available per stratum (rows) and phase."""
    return w.groupby(["stratum", "phase"], observed=False).size().unstack(fill_value=0)


def choose(w, per_stratum=4, seed=0):
    """per_stratum windows of every stratum in each phase (fewer where fewer exist), taken in turn from the animals."""
    rng = np.random.default_rng(seed)
    out = []
    for _, g in w.groupby(["stratum", "phase"], observed=True):
        g = g.iloc[rng.permutation(len(g))]
        g = g.assign(_turn=g.groupby("animal").cumcount()).sort_values("_turn", kind="stable")   # round robin over animals
        out.append(g.head(per_stratum).drop(columns="_turn"))
    c = pd.concat(out, ignore_index=True)
    c.attrs.update(w.attrs)
    return c


def _crop_box(poly, W, H):
    """Rectangle (x0, y0, x1, y1) in video pixels around a polygon given in WORK_WIDTH pixels, with a margin."""
    p = np.asarray(poly, float) * W / C.WORK_WIDTH
    m = 0.02 * max(W, H)                                            # ~2 % of the frame
    x0, y0 = np.maximum(p.min(0) - m, 0).astype(int)
    x1, y1 = np.minimum(p.max(0) + m, [W, H]).astype(int)
    return x0, y0, x1, y1


def _size(w, h):
    z = min(MAX_SIDE / max(w, h), 1.0) if max(w, h) > MIN_SIDE else MIN_SIDE / max(w, h)
    return int(round(w * z / 2) * 2), int(round(h * z / 2) * 2)


def _one_video(video, todo, out_dir, rois):
    """Write the clips of one video in one pass (these AVIs cannot seek). todo: rows of the answer key."""
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    lag, ctx = int(round(C.LAG_S * C.SAMPLE_FPS)), int(round(CONTEXT_S * C.VIDEO_FPS))
    jobs = []
    for r in todo.itertuples():
        j0 = int(sample_frames([r.s0 - lag])[0])
        j1 = int(sample_frames([r.s0 + WIN - 1])[0])
        box = _crop_box(rois[video.name][r.segment]["rois"][r.roi], W, H)
        jobs.append(dict(clip=r.clip, a=max(j0 - ctx, 0), b=j1 + ctx, j0=j0, j1=j1, box=box,
                         size=_size(box[2] - box[0], box[3] - box[1]), w=None))
    last, i = max(j["b"] for j in jobs), 0
    while i <= last:
        if not cap.grab():
            break
        live = [j for j in jobs if j["a"] <= i <= j["b"]]
        if live:
            ok, im = cap.retrieve()
            for j in live:
                x0, y0, x1, y1 = j["box"]
                crop = cv2.resize(im[y0:y1, x0:x1], j["size"], interpolation=cv2.INTER_AREA)
                judge = j["j0"] <= i <= j["j1"]
                strip = np.zeros((BANNER, crop.shape[1], 3), np.uint8)
                text, col = (f"clip {j['clip'][:-4].lstrip('0')}   JUDGE NOW", (0, 215, 255)) if judge else \
                            (f"clip {j['clip'][:-4].lstrip('0')}", (230, 230, 230))
                cv2.putText(strip, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
                if j["w"] is None:
                    j["w"] = cv2.VideoWriter(str(out_dir / j["clip"]), cv2.VideoWriter_fourcc(*"mp4v"),
                                             C.VIDEO_FPS, (crop.shape[1], crop.shape[0] + BANNER))
                j["w"].write(np.vstack([strip, crop]))
        for j in jobs:
            if i == j["b"] and j["w"] is not None:
                j["w"].release()
        i += 1
    cap.release()
    short = [j["clip"] for j in jobs if j["w"] is None]
    for j in jobs:
        if j["w"] is not None:
            j["w"].release()
    return f"{video.name}: {len(jobs) - len(short)} clips" + (f"; video ended before {short}" if short else "")


def write(chosen, out_dir, seed=0, workers=4):
    """Write the clips (<out_dir>/001.mp4...) and answer_key_do_not_open.csv. One pass per video, `workers` at a time
    (~30 min per 12-h video; a pass stops after the last clip of its video)."""
    import json
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.glob("*.mp4")):
        raise FileExistsError(f"{out_dir} already has clips: choose another set name")
    out_dir.mkdir(parents=True, exist_ok=True)
    a = chosen.attrs
    C.use(a["species"], a["recording"], a["view"])
    rois = json.loads(C.ROI_FILE.read_text())
    key = chosen.sample(frac=1, random_state=seed).reset_index(drop=True)
    key.insert(0, "clip", [f"{i + 1:03d}.mp4" for i in range(len(key))])
    key.insert(1, "species", a["species"])
    key.insert(2, "recording", a["recording"])
    key.insert(3, "view", a["view"])
    key.to_csv(out_dir / KEY, index=False)
    counts(chosen).to_csv(out_dir / "strata_counts.csv")
    vids = {v.stem: v for v in C.DATA_DIR.glob(C.VIDEO_GLOB)}
    print(f"{len(key)} clips from {key['video'].nunique()} videos -> {out_dir}", flush=True)
    with ThreadPoolExecutor(workers) as ex:              # decoding releases the GIL: threads are enough
        for msg in ex.map(lambda g: _one_video(vids[g[0]], g[1], out_dir, rois), key.groupby("video")):
            print(msg, flush=True)
