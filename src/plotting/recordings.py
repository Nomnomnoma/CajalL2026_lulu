"""Measured recordings of one species, for the notebooks (or their exported files when only those are here). Independent of the recording chosen in config.py.

    recs = recordings.load("millipede")                # every measured recording, as {name: Recording}
    recordings.animal_name("millipede", 1)             # "iule_1"

Animals have their real names (animals.csv), so columns are iule_1__changed_px, iule_1__mean_diff...
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extraction"))   # config, export...

import config as C
import exclusions
from export import ANIMALS_CSV, animal_map, box_of


class Recording:
    """One recording: df (samples, indexed by time), rois, animals, pos (box of each animal), dark and phase (from brightness)."""

    def __init__(self, species, name):
        self.species, self.name, self.dir = species, name, C.folder(species, name)
        self.out_dir = self.dir / "analysis"
        self.view = C.main_view(species, name)              # top; bottom for a recording with only that camera (cajal)
        tag = "" if self.view == "top" else "_bottom"
        files = sorted(p for p in (self.out_dir / f"pixel_change{tag}").glob("*.parquet") if not p.stem.endswith("_test"))
        if not files:
            raise FileNotFoundError(f"{species} {name}: not measured yet ({self.out_dir})")
        rois = json.loads((self.out_dir / f"rois{tag}.json").read_text())
        self.rois = {p.stem + ".avi": rois[p.stem + ".avi"] for p in files}       # only the measured videos
        self.names = animal_map(species, name, self.rois)                          # polygon -> animal
        df = pd.concat([pd.read_parquet(p).assign(recording=p.stem) for p in files]).sort_values("time").set_index("time")
        df = exclusions.apply(df, df.index, species, name)
        self.df = df.rename(columns={c: f"{self.names[c.split('__')[0]]}__{c.split('__')[1]}" for c in df.columns if "__" in c})
        self.animals = sorted(self.names.values())
        self.pos = {self.names[n]: box_of(p) for n, p in next(iter(self.rois.values()))[0]["rois"].items()}
        lum = self.df["frame_lum"].resample("1min").mean().rolling(15, center=True, min_periods=1).median()
        dark = lum < lum.quantile([0.05, 0.95]).mean()
        self.dark, self.seen = dark, dark[lum.notna()]                             # seen = without the recording gaps
        self.phase = dark.reindex(self.df.index, method="nearest").map({True: "dark", False: "light"})
        self.title = f"{species} {name}" + ("" if self.view == "top" else " (bottom)")

    def shade(self, ax):
        """Grey background while the lights are off."""
        d = self.dark.astype(int).diff().fillna(int(self.dark.iloc[0]))
        starts, ends = list(self.dark.index[d == 1]), list(self.dark.index[d == -1])
        ends += [self.dark.index[-1]] * (len(starts) - len(ends))
        for s, e in zip(starts, ends):
            ax.axvspan(s, e, color="0.88", lw=0, zorder=0)


class Exported:
    """The same as Recording for the actograms (df with <animal>__changed_px, animals, pos, title), read from the
    exported files: for a recording whose measurements are not here (only activity_data was shared)."""

    def __init__(self, species, name):
        from export import exported
        info = exported()
        info = info[(info["species"] == species) & (info["recording"] == name)]
        if info.empty:
            raise FileNotFoundError(f"{species} {name}: neither measured here nor exported ({C.EXPORT_DIR})")
        self.species, self.name, self.view = species, name, C.main_view(species, name)
        self.df = pd.concat([pd.read_parquet(r.path, columns=["time", "changed_px", "mean_diff"]).set_index("time")
                             .add_prefix(f"{r.animal}__") for r in info.itertuples()], axis=1).sort_index()
        self.animals = sorted(info["animal"])
        t = pd.read_csv(ANIMALS_CSV, sep=C.csv_sep(ANIMALS_CSV), encoding="utf-8-sig", dtype=str, keep_default_na=False)
        t = t[(t["species"] == species) & (t["recording"] == name)]
        self.pos = dict(zip(t["animal"], t["box"]))
        self.title = f"{species} {name}" + ("" if self.view == "top" else " (bottom)")


def animal_name(species, number):
    t = pd.read_csv(ANIMALS_CSV, sep=C.csv_sep(ANIMALS_CSV), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    names = sorted(set(t.loc[t["species"] == species, "animal"]))
    hit = [n for n in names if n.endswith(f"_{number}")]
    if len(hit) != 1:
        raise ValueError(f"no animal number {number} in species {species!r}; animals.csv has {names}")
    return hit[0]


def load(species, only=None):
    """All measured recordings of a species. A recording whose measurements are not here is read from its exported
    files instead (Exported: enough for the actograms); with neither, it is named and skipped. only: list of names."""
    names = [r for s, r in C.FOLDERS if s == species]
    if not names or set(only or []) - set(names):
        raise ValueError(f"{species!r} / {only}: choose from {sorted(C.FOLDERS)}")
    out, from_export = {}, []
    for r in names:
        if only and r not in only:
            continue
        try:
            out[r] = Recording(species, r)
        except FileNotFoundError:
            try:
                out[r] = Exported(species, r)
                from_export.append(r)
            except FileNotFoundError as e:
                print("skipped:", e)
    if from_export:
        print(f"read from the exported files (not measured here): {', '.join(from_export)}")
    return out
