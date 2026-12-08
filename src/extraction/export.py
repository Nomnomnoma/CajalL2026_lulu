"""Save the pixel-change series per animal and recording, outside the video folders (EXPORT_DIR in config.py).

    python export.py                                   # the recording chosen in config.py
    python export.py millipede baseline detailed_1     # or: species, then the recordings
    python export.py millipede detailed_1 detailed_X --bottom    # bottom camera -> EXPORT_DIR/bottom/
    python export.py cockroach cajal_3 cajal_4 --bottom          # the close-up bottom recordings (sessions.csv)

One file per animal and recording: <animal>_<recording>_<first date>_<last date>.parquet, 2 rows per second:
  time         real time of the sample
  phase        light / dark, from LIGHT_SCHEDULE (the brightness is NOT used: in the close-ups an animal near
               the camera changes it)
  cycle        1, 2, 3... = ZT0-ZT24 periods since the start of this recording (cycle 1 may be incomplete)
  zt           time since the last lights on (timedelta; ZT0 = lights on)
  h_in_phase   hours since the last light switch
  changed_px, mean_diff   as measured
  posture, posture_prob   millipedes only (recordings in posture.PROJECT): curled / intermediate / uncurled / absent /
               unknown from the curl classifier (10-s intervals, every sample gets the label of its interval), and the
               classifier's probability of that label. Empty where no interval or no pixel data.
  movement_rule   head / small / still from changed_px with the 325 px rule (src/extraction/states.py, movement_classes.rule);
               every recording, but validated on millipede baseline / threshold only
  movement_model  head / small / still from the linear model (movement_classes.model); millipede baseline only
               Both: empty where there is no pixel data (or the piece was an artefact); pieces of at most 7 s.
read back with:  export.saved(species, recording, animal, ["posture", "movement_rule"])  (None if a column is missing)
recordings.csv (same folder): one quality line per file. Animal names come from animals.csv.
Raw mean_diff is not comparable between recordings: shrinking to the reference scale also reduces the noise.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import exclusions
import lights

ANIMALS_CSV = Path(__file__).resolve().parents[2] / "animals.csv"


def box_of(poly):
    cx, cy = np.asarray(poly).mean(0)
    return ("top" if cy < C.WORK_HEIGHT / 2 else "bottom") + "-" + ("left" if cx < C.WORK_WIDTH / 2 else "right")


def animal_map(species, recording, rois):
    """ROI name -> real animal name. Stops if a ROI is not in animals.csv or is in another box than listed."""
    t = pd.read_csv(ANIMALS_CSV, sep=C.csv_sep(ANIMALS_CSV), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    t = t[(t["species"] == species) & (t["recording"] == recording)].set_index("roi")
    out = {}
    for segs in rois.values():
        for s in segs:
            for n, poly in s["rois"].items():
                if n not in t.index:
                    raise ValueError(f"{species} {recording}: {n} is not in {ANIMALS_CSV.name}")
                want = t.loc[n, "box"]
                if want and want != box_of(poly):
                    raise ValueError(f"{species} {recording}: {n} is drawn in the {box_of(poly)} box, {ANIMALS_CSV.name} says {want}")
                out[n] = t.loc[n, "animal"]
    return out


def time_columns(times):
    """phase, cycle, zt, h_in_phase of every sample, from LIGHT_SCHEDULE."""
    phase, onset, _ = lights.scheduled(times)
    sw = lights.switches(times.min(), times.max())
    on = sw.index[(sw == "light").values]
    k = np.searchsorted(on.values, times.values, side="right") - 1
    return pd.DataFrame({"phase": pd.Categorical(phase.astype(str), categories=["light", "dark"]),
                         "cycle": (k - k.min() + 1).astype("int16"),
                         "zt": times - on[k],
                         "h_in_phase": np.asarray((times - onset) / pd.Timedelta("1h"), dtype="float32")}, index=times)


MOVE = ["head", "small", "still"]


def exported():
    """recordings.csv of the top exports, plus the bottom exports of recordings that have only a bottom camera (cajal);
    column path = the file. The bottom files of the detailed views stay apart (EXPORT_DIR/bottom only)."""
    parts = []
    for d, view in [(C.EXPORT_DIR, "top"), (C.EXPORT_DIR / "bottom", "bottom")]:
        if not (d / "recordings.csv").exists():
            continue
        t = pd.read_csv(d / "recordings.csv", dtype={"floor_width": str, "measured_width": str})
        keep = [(s, r) in C.SESSIONS and C.main_view(s, r) == view for s, r in zip(t["species"], t["recording"])]
        parts.append(t[keep].assign(path=[d / f for f in t.loc[keep, "file"]]))
    return pd.concat(parts, ignore_index=True)


def saved(species, recording, animal, columns):
    """time + the given columns of one exported file; None if there is no such file or a column is missing."""
    info = exported()
    f = info[(info["species"] == species) & (info["recording"] == recording) & (info["animal"] == animal)]["path"]
    if len(f) != 1:
        return None
    path = f.iloc[0]
    import pyarrow.parquet as pq
    if set(columns) - set(pq.read_schema(path).names):
        return None
    return pd.read_parquet(path, columns=["time"] + list(columns))


def extras(species, recording):
    """What else this recording gets: (posture intervals or None, Recording for the model or None)."""
    import posture, recordings                    # here: both import this file
    want_post, want_model = (species, recording) in posture.PROJECT, (species, recording) == ("millipede", "baseline")
    if not (want_post or want_model):
        return None, None
    r = recordings.Recording(species, recording)
    if want_post:
        print("posture: reading", posture.PROJECT[species, recording])
    return (posture.load(r) if want_post else None), (r if want_model else None)


def movement(out, r, animal, species, recording):
    """movement_rule (and movement_model if r is given) of one animal, aligned to out."""
    import movement_classes as MC
    px = out.set_index("time")["changed_px"]
    m = pd.DataFrame({"movement_rule": pd.Categorical(MC.rule(px, species, recording).values, categories=MOVE)}, index=out.index)
    if r is not None:
        c = MC.model(r, animal)
        if not c.index.equals(pd.DatetimeIndex(out["time"])):
            raise ValueError(f"{animal}: the model's samples are not those of the export")
        m["movement_model"] = pd.Categorical(c.values, categories=MOVE)
    return m


def per_sample(p, times, has_px):
    """posture, posture_prob of every sample: those of the 10-s interval it lies in (p: intervals of one animal)."""
    p = p.sort_values("start")
    k = np.searchsorted(p["start"].values, times.values, side="right") - 1
    inside = (k >= 0) & (times.values < p["end"].values[np.maximum(k, 0)]) & has_px.values
    k = np.maximum(k, 0)
    lab = pd.Series(np.where(inside, p["posture"].values[k], None), index=times.index)
    return pd.DataFrame({"posture": pd.Categorical(lab, categories=list(posture_names())),
                         "posture_prob": np.where(inside, p["top_prob"].values[k], np.nan).astype("float32")}, index=times.index)


def posture_names():
    import posture
    return posture.NAMES.values()


def export(species, recording, view="top"):
    """view "bottom": the camera under the box of a detailed view -> EXPORT_DIR/bottom/, names <animal>_<recording>_bottom_...,
    own recordings.csv there (kept apart so the notebooks that read EXPORT_DIR do not mix the two views)."""
    tag = "" if view == "top" else "_" + view
    d = C.folder(species, recording)
    rois = json.loads((d / "analysis" / f"rois{tag}.json").read_text())
    videos = sorted(d.glob(C.video_glob(species, recording, view)))
    files = [d / "analysis" / f"pixel_change{tag}" / (v.stem + ".parquet") for v in videos]
    missing = [f.name for f in files if not f.exists()]
    if not files or missing:
        raise FileNotFoundError(f"{species} {recording}: not measured yet: {missing or d}")
    rois = {v.name: rois[v.name] for v in videos}
    names = animal_map(species, recording, rois)
    df = pd.concat([pd.read_parquet(f) for f in files]).sort_values("time").reset_index(drop=True)
    df = exclusions.apply(df, df["time"], species, recording)
    df["work_width"] = df["work_width"].fillna(C.WORK_WIDTH).astype(int) if "work_width" in df else C.WORK_WIDTH   # older files: not shrunk
    if df["time"].duplicated().any():
        print(f"WARNING {recording}: {df['time'].duplicated().sum()} duplicated times")
    tc = time_columns(pd.DatetimeIndex(df["time"])).reset_index(drop=True)
    floor = sorted({s.get("floor_width") for ss in rois.values() for s in ss}, key=str)
    t0, t1 = df["time"].iloc[0], df["time"].iloc[-1]
    post, r = extras(species, recording) if view == C.main_view(species, recording) else (None, None)   # cajal: bottom
    out_dir = C.EXPORT_DIR if view == "top" else C.EXPORT_DIR / view
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for roi, animal in sorted(names.items(), key=lambda x: x[1]):
        out = pd.concat([df[["time"]], tc, df[[f"{roi}__changed_px", f"{roi}__mean_diff"]]
                         .set_axis(["changed_px", "mean_diff"], axis=1)], axis=1)
        if post is not None:
            out = pd.concat([out, per_sample(post[post["animal"] == animal], out["time"], out["changed_px"].notna())], axis=1)
        out = pd.concat([out, movement(out, r, animal, species, recording)], axis=1)
        path = out_dir / f"{animal}_{recording}{tag}_{t0:%Y-%m-%d}_{t1:%Y-%m-%d}.parquet"
        out.to_parquet(path, index=False)
        rows.append(dict(file=path.name, species=species, recording=recording, animal=animal, roi=roi, start=t0, end=t1,
                         samples=len(out), empty=int(out["changed_px"].isna().sum()), cycles=int(tc["cycle"].max()),
                         floor_width="/".join(map(str, floor)), measured_width="/".join(map(str, sorted(df["work_width"].unique()))),
                         time_estimated=int(df["time_estimated"].sum()),
                         lag_off=int(((df["lag_s"] - C.LAG_S).abs() > C.LAG_TOL_S).sum()),
                         posture="" if post is None else int(out["posture"].notna().sum())))
        print(f"{path.name}: {len(out):,} samples, {path.stat().st_size / 1e6:.1f} MB")
    rec = out_dir / "recordings.csv"
    new = pd.DataFrame(rows)
    if rec.exists():
        # all earlier rows of this recording go: a longer re-export has another end date in its file name, and the
        # old file must not be read as a second recording of the same animals (moved to _replaced/)
        old = pd.read_csv(rec, dtype={"floor_width": str, "measured_width": str})
        same = (old["species"] == species) & (old["recording"] == recording)
        for f in set(old.loc[same, "file"]) - set(new["file"]):
            if (out_dir / f).exists():
                (out_dir / "_replaced").mkdir(exist_ok=True)
                (out_dir / f).replace(out_dir / "_replaced" / f)
                print(f"replaced: {f} -> _replaced/")
        new = pd.concat([old[~same], new])
    new.sort_values("file").to_csv(rec, index=False)


# Activity measures for the result plots. head_pct / curled_pct are made from the saved classes when reading (load_all).
LABELS = {"changed_px": "changed_px (mean)",
          "head_pct": "% of time with head movement (325 px rule)",
          "curled_pct": "% of the scored time curled (curl classifier)"}
SOURCE = {"head_pct": "movement_rule", "curled_pct": "posture"}
MEASURES = {"millipede": ["head_pct", "curled_pct", "changed_px"],
            "cockroach": ["changed_px"]}     # no movement cutoff decided for cockroaches, and they do not curl


def measure(species, value=None):
    """The activity measure to use: the first one of the species if value is None; a measure the species does not
    have (rule or curling for cockroaches) is replaced by its first one, with a message."""
    ok = MEASURES[species]
    if value is None:
        return ok[0]
    if value not in ok:
        print(f"{species}: {value} is not used (only {ok}); showing {ok[0]} instead")
        return ok[0]
    return value


def load_all(species="millipede", recordings=None, columns=None):
    """All exported files as one table, plus columns animal, recording and origin (baseline / threshold / detailed / cajal / sd4h),
    zt_h and cycle_pos (position on the cycle axis, 0 = ZT0 of cycle 1 of that recording).
    columns: None = every saved column, or a list (e.g. ["changed_px", "head_pct"]): only those (much less memory).
    head_pct  = 100 where movement_rule is head, 0 where small / still, empty where not classified
    curled_pct = 100 where posture is curled, 0 where intermediate / uncurled, empty where unknown / absent / no posture."""
    import pyarrow.parquet as pq
    info = exported()
    info = info[(info["species"] == species) & (info["recording"].isin(recordings) if recordings else True)]
    out = []
    for r in info.itertuples():
        path = r.path
        have = pq.read_schema(path).names
        want = None if columns is None else list(dict.fromkeys(
            ["time", "phase", "cycle", "zt"] + [SOURCE.get(c, c) for c in columns]))
        d = pd.read_parquet(path, columns=None if want is None else [c for c in want if c in have])
        if "movement_rule" in d and (columns is None or "head_pct" in columns):
            d["head_pct"] = (100 * (d["movement_rule"] == "head")).astype("float32").where(d["movement_rule"].notna())
        if "posture" in d and (columns is None or "curled_pct" in columns):
            scored = d["posture"].isin(["curled", "intermediate", "uncurled"])
            d["curled_pct"] = (100 * (d["posture"] == "curled")).astype("float32").where(scored)
        for c in columns or []:
            if c not in d:
                d[c] = np.float32(np.nan)                  # e.g. no posture in this recording
        out.append(d.assign(animal=r.animal, recording=r.recording, origin=r.recording.split("_")[0],
                            zt_h=d["zt"] / pd.Timedelta("1h"), cycle_pos=d["cycle"] - 1 + d["zt"] / pd.Timedelta("24h")))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--bottom"]
    # no recordings named: the one of config.py, with its VIEW; named: top, or bottom with --bottom
    view = "bottom" if "--bottom" in sys.argv else C.VIEW if not a else "top"
    a = a or [C.SPECIES, C.RECORDING_KEY]
    for rec in a[1:]:
        C.folder(a[0], rec)                 # clear error for an unknown recording
        v = view if C.SESSIONS[a[0], rec][f"{view}_glob"].strip() else "bottom" if view == "top" else "top"   # cajal: bottom only
        print("exporting:", a[0], rec, v, "view")
        export(a[0], rec, v)
