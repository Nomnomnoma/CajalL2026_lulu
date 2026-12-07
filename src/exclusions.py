"""Blank periods listed in exclusions.csv (escapes, handling...). The measured files are never changed.

exclusions.csv: species,recording,roi,start,end,note - times are real clock times; an empty roi means all animals.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

EXCLUSIONS_CSV = Path(__file__).resolve().parent.parent / "exclusions.csv"


def apply(df, times, species, recording):
    """df (<roi>__changed_px, <roi>__mean_diff columns) with the excluded samples set to NaN; rows are kept."""
    if not EXCLUSIONS_CSV.exists():
        return df
    t = pd.read_csv(EXCLUSIONS_CSV, sep=C.csv_sep(EXCLUSIONS_CSV), encoding="utf-8-sig", parse_dates=["start", "end"], dtype={"roi": str}, keep_default_na=False)
    t = t[(t["species"] == species) & (t["recording"] == recording)]
    df, times = df.copy(), np.asarray(times)
    for r in t.itertuples():
        if not r.start < r.end:
            raise ValueError(f"{EXCLUSIONS_CSV.name}: start is not before end ({r.note})")
        cols = [c for c in df.columns if "__" in c and r.roi in ("", c.split("__")[0])]
        if not cols:
            raise ValueError(f"{EXCLUSIONS_CSV.name}: no polygon called {r.roi!r} in {species} {recording}")
        # + LAG_S: those samples are compared with a frame from inside the period
        sel = (times >= np.datetime64(r.start)) & (times < np.datetime64(r.end + pd.Timedelta(seconds=C.LAG_S)))
        df.loc[sel, cols] = np.nan
        print(f"excluded {r.roi or 'all animals'}: {r.start:%d/%m %H:%M} -> {r.end:%d/%m %H:%M} ({sel.sum():,} samples; {r.note})")
    return df
