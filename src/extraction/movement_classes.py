"""Movement class of every 2 Hz sample, for plots of % of time: "head" (big: the head moves, probably awake),
"small" (antennae / legs only), "still"; NaN = no data, excluded, or not classified.

    movement_classes.rule(px)                     # any recording: the 325 px rule (src/extraction/states.py)
    movement_classes.model(rec, animal)           # millipede baseline only: the linear model (src/extraction/head_model.json)
    movement_classes.saved(species, recording, animal, "rule")   # what export.py saved (columns movement_rule /
                                                  # movement_model in activity_data), indexed by time; None if not saved

Both classify pieces of at most 7 s, so the finest useful resolution is ~7 s; per sample the class of its piece is repeated.
rule:  moving = changed_px >= 100 for 3 s; head = peak >= 325 px, small = below.
model: hand-made shape / size features of each piece, measured on the videos (src/extraction/head_features.py), classified
       quiet / limbs / head; tested on 54 random labelled baseline clips: it finds ~2/3 of the head movements
       (fewer in the dark), small head movements are often called limbs.
"""
import numpy as np
import pandas as pd

import config as C
import states

CLASSIFIED = C.EXPORT_DIR / "head_features" / "baseline_classified.parquet"
_cache = {}


def rule(px, species=None, recording=None):
    """px: changed_px of one animal, indexed by time. Returns head / small / still / NaN per sample.
    With species and recording: that recording's cutoffs (sessions.csv min_px / head_px), else the defaults."""
    min_px, head_px = C.rule_px(species, recording) if recording else (C.MIN_CHANGED_PX, C.HEAD_PX)
    s = states.classify(px, peak=head_px, min_px=min_px)[0]
    return s.where(s.isin(["head", "small", "still"]))


def model(rec, animal):
    """rec: a recordings.Recording (millipede baseline). Returns head / small / still / NaN per sample of rec.df."""
    if (rec.species, rec.name) != ("millipede", "baseline"):
        raise ValueError(f"the model classes exist only for millipede baseline, not {rec.species} {rec.name}; use the rule")
    if "d" not in _cache:
        _cache["d"] = pd.read_parquet(CLASSIFIED, columns=["video", "animal", "s0", "n", "cls"])
    d = _cache["d"][lambda x: x["animal"] == animal]
    df = rec.df
    out = np.full(len(df), None, dtype=object)
    name = {"head": "head", "limbs": "small", "quiet": "still"}
    for v, g in d.groupby("video"):
        pos = np.flatnonzero((df["recording"] == v).values)
        smp = df["sample"].values[pos]
        if not (np.diff(smp) == 1).all() or smp[0] != 0:
            raise ValueError(f"{v}: samples are not 0, 1, 2... in order")
        for s0, n, c in zip(g["s0"].values, g["n"].values, g["cls"].values):
            out[pos[s0:s0 + n]] = name[c]
    out = pd.Series(out, index=df.index)
    return out.where(df[f"{animal}__changed_px"].notna())


def saved(species, recording, animal, which):
    """which: "rule" or "model". The saved classes of every sample, indexed by time; None if not in the exported file."""
    from export import saved as read
    d = read(species, recording, animal, [f"movement_{which}"])
    return None if d is None else d.set_index("time")[f"movement_{which}"].astype(object).where(lambda x: x.notna())
