"""Posture of each millipede every 10 s (Curling / Non-curling / Intermediate / No millipede / Unknown), from the
curl classifier of the handover package (MobileNetV3 features + logistic regression, 984 labelled photos;
cross-validated accuracy 0.91, Intermediate the weak class 0.64-0.67).

    posture.load(rec)        # rec: recordings.Recording of a millipede recording in PROJECT -> table per 10-s interval
    posture.saved("millipede", "threshold", "iule_4")   # what export.py saved: posture of every 2-Hz sample (or None)

load() reads the classifier's own files and is used by export.py, which writes the columns posture / posture_prob into
activity_data (one file per animal and recording, like changed_px). The notebooks read them with saved().

Their times come from the file name + frame / fps; here every interval gets the clock of this project instead
(Timers.txt, through analysis/pixel_change: frame -> time). Their chamber rectangles are matched to our animals
by box position (a close-up has one animal and one chamber: no matching needed). Intervals in excluded or unmeasured time (changed_px missing) are dropped.
"""
import json

import numpy as np
import pandas as pd

import config as C
from export import box_of
from video_io import sample_frames

# classifier project of each recording, inside its video folder. Their chambers (millipede_arousal1, 2, 3...) are
# matched to our animals by box, so their numbering does not matter (threshold: arousal2 = iule_4, arousal3 = iule_5)
PROJECT = {("millipede", "baseline"): "curl_claude_handover_2026-12-04/curl_claude_project",
           ("millipede", "threshold"): "curl_claude_arousal_threshold/curl_claude_project_v2",
           # close-ups: one animal per video; the projects sit next to the video folders
           ("millipede", "detailed_1"): "../curl_claude_project_detailedIule/curl_claude_project_detailedIule1",
           ("millipede", "detailed_X"): "../curl_claude_project_detailedIule/curl_claude_project_detailedIuleX",
           # cajal close-ups (bottom camera): inside the video folder; the project's number is not the animal's (folder = animal)
           ("millipede", "cajal_1"): "curl_claude_project_detailedIuleCajal2",
           ("millipede", "cajal_4"): "curl_claude_project_detailedIuleCajal1",
           ("millipede", "cajal_5"): "curl_claude_project_detailedIuleCajal3",
           # 4-h sleep deprivation: chambers millipede_SD1-3 matched by box like the baseline
           ("millipede", "sd4h"): "curl_claude_project_Iule_sleepdeprivation4hr"}
NAMES = {"Curling": "curled", "Non-curling": "uncurled", "Intermediate": "intermediate", "No millipede": "absent", "Unknown": "unknown"}


def load(rec):
    if (rec.species, rec.name) not in PROJECT:
        raise ValueError(f"no posture predictions for {rec.species} {rec.name}; there are: {list(PROJECT)}")
    proj = rec.dir / PROJECT[rec.species, rec.name]
    chambers = json.loads((proj / "project.json").read_text())["animals"]
    box = {a: b for a, b in rec.pos.items()}
    out = []
    for ch in chambers:
        # their rectangles are in 1920x1080 pixels, ours (box_of) in the 960x540 working size
        b = box_of(np.array([[ch["x"] + ch["w"] / 2, ch["y"] + ch["h"] / 2]]) * C.WORK_WIDTH / 1920)
        animal = list(box) if len(chambers) == len(box) == 1 else [a for a, x in box.items() if x == b]
        if len(animal) != 1:
            raise ValueError(f"{ch['id']}: no single animal in the {b} box ({box})")
        p = pd.read_csv(proj / "predictions" / f"{ch['id']}_prediction.csv",
                        usecols=["video_name", "start_s", "end_s", "frame", "label", "top_prob", "sample_datetime"])
        p["animal"], p["id"] = animal[0], ch["id"]
        out.append(p)
    p = pd.concat(out, ignore_index=True)
    p["video"] = p["video_name"].str.replace(".avi", "", regex=False)
    df = rec.df
    for t in ("start", "end", "mid"):
        p[t] = pd.NaT
    for v, g in p.groupby("video"):
        sel = (df["recording"] == v).values
        if not sel.any():
            continue                                       # a video we did not measure
        fr = sample_frames(df["sample"].values[sel]).astype(float)
        tt = df.index.values[sel].astype("int64").astype(float)
        f = lambda frames: pd.to_datetime(np.interp(frames, fr, tt).astype("int64"))
        p.loc[g.index, "start"] = f(g["start_s"].values * 15.0)
        p.loc[g.index, "end"] = f(g["end_s"].values * 15.0)
        p.loc[g.index, "mid"] = f(g["frame"].values.astype(float))
    p = p.dropna(subset=["mid"])
    # drop intervals where this animal has no data (excluded / gaps), like the hatched parts of the actogram
    for a, g in p.groupby("animal"):
        s = df[f"{a}__changed_px"]
        ok = s.reindex(pd.DatetimeIndex(g["mid"]), method="nearest").notna().values
        p = p.drop(g.index[~ok])
    p["posture"] = p["label"].map(NAMES)
    p["clock_shift_s"] = (p["mid"] - pd.to_datetime(p["sample_datetime"])).dt.total_seconds()
    return p[["animal", "id", "video", "start", "end", "mid", "posture", "top_prob", "clock_shift_s"]].sort_values(["animal", "start"])



def saved(species, recording, animal):
    """time, posture, posture_prob of every sample from the exported file; None if that file has no posture."""
    from export import saved as read
    return read(species, recording, animal, ["posture", "posture_prob"])
