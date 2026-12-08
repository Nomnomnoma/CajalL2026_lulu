"""Actograms: one row per day from lights on (ZT0), days below one another. Used by 04_results.ipynb.

    import actogram as A
    A.use("millipede")                        # reads all recordings of the species once
    A.actogram(1, signal="rule", posture=True)
    A.actogram_all(only="baseline", save=True)

Settings (module attributes, change them after use()): SIGNAL / POSTURE / MIN_DAYS = defaults of signal= / posture= /
min_days=; BIN_MIN bar width (minutes, must divide 24 h); TOP quantile at which "px" bars are cut; COVER fraction of
samples a bar needs. Cockroaches are always drawn with pixel change and without curling (no movement cutoff decided,
they do not curl). Figures are saved (save=True) to figures/ in the current folder (the notebook's).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extraction"))   # config, export...

import config as C
import lights
import movement_classes as MC
import posture as PO
import recordings

SIGNAL = "px"        # "px" mean changed_px; "rule" or "model": % of time with head / small movement
POSTURE = False      # True = curling band above the bars (millipedes)
BIN_MIN = 10
TOP = 0.98
MIN_DAYS = 0
COVER = 0.5
SPECIES, RECS = None, {}


def use(species, recs=None):
    """Choose the species; recs: recordings.load(species) if already read."""
    global SPECIES, RECS
    SPECIES, RECS = species, (recs if recs is not None else recordings.load(species))
    _POST.clear()
    for r_ in RECS.values():
        print(f"{r_.title}: {', '.join(r_.animals)}")


def options(signal, posture, min_days):
    """The choices of one call; None = the module setting (SIGNAL, POSTURE, MIN_DAYS)."""
    o = dict(signal=SIGNAL if signal is None else signal, posture=POSTURE if posture is None else posture,
             min_days=MIN_DAYS if min_days is None else min_days)
    if SPECIES == "cockroach":                      # no movement cutoff decided for cockroaches, and they do not curl
        if o["signal"] != "px":
            print(f'cockroach: no movement cutoff is decided, so pixel change is drawn instead of signal="{o["signal"]}"')
        if o["posture"]:
            print("cockroach: no curling band (cockroaches do not curl)")
        o.update(signal="px", posture=False)
    if o["signal"] not in ("px", "rule", "model"):
        raise ValueError(f'signal must be "px", "rule" or "model", not {o["signal"]!r}')
    return o


def binned(r_, animal, o):
    """BIN_MIN-min bins of one animal in one recording, one row per lights-on. None (with a message) if too short.
    signal "px": v = mean changed_px; "rule" / "model": v = % of the classified time with head movement, v2 = with small movement."""
    px = r_.df[f"{animal}__changed_px"]
    sig = o["signal"]
    if sig == "model" and (r_.species, r_.name) != ("millipede", "baseline"):
        print(f"{animal}, {r_.title}: the model exists only for millipede baseline; drawn with the 325 px rule instead")
        sig = "rule"
    if sig == "px":
        parts = [px]
    else:
        c = MC.saved(r_.species, r_.name, animal, sig)                      # saved by src/extraction/export.py
        if c is None:
            print(f"{animal}, {r_.title}: movement_{sig} is not in the exported file (rerun src/extraction/export.py); computed now")
            c = MC.rule(px) if sig == "rule" else MC.model(r_, animal)
        parts = [100 * (c == k).astype(float).where(c.notna()) for k in ("head", "small")]
    s = parts[0]
    nbin = 24 * 60 // BIN_MIN
    sw = lights.switches(s.index[0], s.index[-1])
    on = sw.index[(sw == "light").values]
    row = np.searchsorted(on.values, s.index.values, side="right") - 1          # which lights-on each sample belongs to
    zbin = np.floor((s.index - on[row]) / pd.Timedelta(minutes=BIN_MIN)).astype(int)
    ok = np.asarray(zbin) < nbin                                                 # only a day longer than 24 h would lose its end
    def per_bin(s):
        g = s[ok].groupby([row[ok], np.asarray(zbin)[ok]]).agg(["mean", "count"])
        return g["mean"].where(g["count"] >= COVER * BIN_MIN * 60 * C.SAMPLE_FPS).unstack().reindex(columns=range(nbin))
    v = per_bin(s)
    days = v.notna().values.sum() * BIN_MIN / 1440
    if not days > o["min_days"]:
        print(f"{animal}, {r_.title}: {days:.1f} days of data, the actogram needs more than {o['min_days']} (min_days)")
        return None
    rows = np.arange(v.dropna(how="all").index[0], v.dropna(how="all").index[-1] + 1)
    v = v.reindex(index=np.r_[rows, rows[-1] + 1], columns=range(nbin))          # + 1: empty, right half of the last double row
    b = dict(v=v, rows=rows, on=on, sw=sw, days=days, signal=sig, top=np.nanquantile(v.values, TOP) if sig == "px" else 100)
    if sig != "px":
        b["v2"] = per_bin(parts[1]).reindex(index=v.index, columns=v.columns)
    if o["posture"]:
        b["post"] = posture_runs(r_, animal)
        if b["post"] is None:
            del b["post"]
            print(f"{animal}, {r_.title}: no posture in the exported file (only millipedes have it, written by src/extraction/export.py); drawn without the band")
    return b


def posture_runs(r_, animal):
    """Runs of the same posture from the exported file (every sample): start, end, posture; None if it has no posture.
    Unknown / absent are left out; a run continues over gaps up to 30 s (e.g. one unknown interval)."""
    if (r_.species, r_.name, animal) not in _POST:
        _POST[r_.species, r_.name, animal] = PO.saved(r_.species, r_.name, animal)
    p = _POST[r_.species, r_.name, animal]
    if p is None:
        return None
    p = p[p["posture"].isin(list(PCOL))].sort_values("time")
    p = p.assign(posture=p["posture"].astype(str), end=p["time"] + pd.Timedelta(seconds=1 / C.SAMPLE_FPS))
    new = (p["posture"] != p["posture"].shift()) | (p["time"] - p["end"].shift() > pd.Timedelta("30s"))
    k = new.cumsum()
    return p.groupby(k).agg(start=("time", "first"), end=("end", "last"), posture=("posture", "first"))


def draw_rows(axes, b, double):
    """One axis per day; the bar scale (0 - top) is that animal's own (0-100 % for movement classes)."""
    v, on, sw, top = b["v"], b["on"], b["sw"], b["top"]
    nbin, step, span = v.shape[1], BIN_MIN / 60, 48 if double else 24
    for a, r in zip(axes, b["rows"]):
        for half in range(2 if double else 1):                                   # right half = the next day
            x0 = 24 * half
            off = sw.index[(sw == "dark").values & (sw.index > on[r + half])] if r + half < len(on) else []
            if len(off):
                a.axvspan(x0 + (off[0] - on[r + half]) / pd.Timedelta("1h"), x0 + 24, color="0.88", lw=0, zorder=0)
            w = v.loc[r + half].values
            x = x0 + np.arange(nbin) * step
            none = np.isnan(w)
            a.bar(x[none], top, width=step, align="edge", facecolor="white", edgecolor="0.8", hatch="////", lw=0, zorder=1)
            if "v2" in b:                                                        # % head, % small stacked on top
                a.bar(x, w, width=step, align="edge", color=COL["head"], lw=0, zorder=2)
                a.bar(x, b["v2"].loc[r + half].values, bottom=w, width=step, align="edge", color=COL["small"], lw=0, zorder=2)
            else:
                a.bar(x, np.minimum(w, top), width=step, align="edge", color="k", lw=0, zorder=2)
            if "post" in b and r + half < len(on):                               # posture band above the bars
                t0 = on[r + half]
                q = b["post"][(b["post"]["end"] > t0) & (b["post"]["start"] < t0 + pd.Timedelta("24h"))]
                for k, g in q.groupby("posture"):
                    s = ((g["start"] - t0) / pd.Timedelta("1h")).clip(0, 24).values
                    e = ((g["end"] - t0) / pd.Timedelta("1h")).clip(0, 24).values
                    a.broken_barh(list(zip(x0 + s, e - s)), (top * 1.05, top * 0.2), facecolors=PCOL[k], lw=0, zorder=3)
        if double:
            a.axvline(24, color="C3", lw=0.8, zorder=3)
        a.set(xlim=(0, span), ylim=(0, top * (1.27 if "post" in b else 1)), yticks=[])
        a.set_ylabel(f"{on[r]:%d/%m}\n{on[r]:%H:%M}", rotation=0, ha="right", va="center", fontsize=8)
        a.tick_params(axis="x", length=0, labelbottom=False)


def x_axis(a, double):
    span = 48 if double else 24
    ticks = np.arange(0, span + 1, 3)
    a.set_xticks(ticks); a.set_xticklabels([f"{h % 24 if h < span else 24:02d}:00:00" for h in ticks], fontsize=8)
    a.tick_params(axis="x", length=3, labelbottom=True)
    a.set_xlabel("ZT (HH:MM:SS since lights on; date and clock time of lights on at the left)")


ABSENT = plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="0.8", hatch="////", lw=0, label="absent / no data")
COL = {"head": "#1f5bb5", "small": "#8ec3ee"}                                         # movement: blues
PCOL = {"curled": "#9b1c31", "intermediate": "#ee7d32", "uncurled": "#f4cf45"}    # posture: warm colours
_POST = {}                                                                            # saved posture per animal, read once


def legend(fig, bs):
    """bs: the drawn animals (binned results); the legend lists only what is in them."""
    h = []
    if any(b["signal"] != "px" for b in bs):
        h += [plt.Rectangle((0, 0), 1, 1, color=COL["head"], label="head (big)"),
              plt.Rectangle((0, 0), 1, 1, color=COL["small"], label="small (antennae / legs)")]
    if any("post" in b for b in bs):
        h += [plt.Rectangle((0, 0), 1, 1, color=c, label=f"posture: {k}") for k, c in PCOL.items()]
    h += [ABSENT]
    fig.legend(handles=h, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0), frameon=False, ncol=len(h))   # below the figure


def what(b):
    """Text for the titles."""
    t = (f"changed_px, {BIN_MIN}-min means" if b["signal"] == "px" else
         f"% of time with head / small movement ({b['signal']}), {BIN_MIN}-min bins, 0-100 %")
    return t + ("; band above: posture every 10 s" if "post" in b else "")


def file_name(base, b, double):
    return base + ("" if b["signal"] == "px" else f"_{b['signal']}") + ("_posture" if "post" in b else "") + ("_double" if double else "")


def finish(fig, save, name, rec=None):
    """save: None = only show; True = figures/<name>.svg next to this notebook; or a file name / path (.svg, .png, .pdf).
    rec: added to a given file name when one call draws several recordings (otherwise each would overwrite the last)."""
    if save:
        path = Path("figures") / f"{name}.svg" if save is True else Path(save)
        if rec and save is not True:
            path = path.with_name(f"{path.stem}_{rec}{path.suffix}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with plt.rc_context({"svg.fonttype": "none"}):                           # text stays editable text in the SVG
            fig.savefig(path, bbox_inches="tight")
        print("saved", path.resolve())
    plt.show()


def plot_recording(r_, animal, o, double=False, save=None, many=False):
    """Days below one another, each from its own lights on (ZT0)."""
    b = binned(r_, animal, o)
    if b is None:
        return
    fig, ax = plt.subplots(len(b["rows"]), 1, figsize=(17 if double else 11, 0.4 + 1.0 * len(b["rows"])), sharex=True,
                           squeeze=False, gridspec_kw={"hspace": 0.06})
    draw_rows(ax[:, 0], b, double)
    x_axis(ax[-1, 0], double)
    legend(fig, [b])
    scale = f" (bar height 0-{b['top']:.0f} px, higher ones cut)" if b["signal"] == "px" else ""
    ax[0, 0].set_title(f"{animal}, {r_.title} ({r_.pos.get(animal, '')}): {what(b)}{scale}, {b['days']:.1f} days of data", fontsize=10)
    finish(fig, save, file_name(f"actogram_{animal}_{r_.name}", b, double), r_.name if many else None)


def group(k):
    """detailed_1, detailed_X -> detailed; other names stay."""
    return k.split("_")[0]


def pick(only):
    """only: None (all), a name or a list of names; a group name ("detailed") stands for all its recordings."""
    if only is None:
        return None
    only = [only] if isinstance(only, str) else list(only)
    bad = [n for n in only if n not in RECS and n not in {group(k) for k in RECS}]
    if bad:
        raise ValueError(f"unknown recording {bad}; available: {list(RECS)} or {sorted({group(k) for k in RECS})}")
    return [k for k in RECS if k in only or group(k) in only]


def actogram(number, signal=None, posture=None, only=None, double=False, save=None, min_days=None):
    """One animal (number in its name, e.g. 1 = iule_1), one figure per recording.
    signal: "px" (mean changed_px), "rule" or "model" (% head / small movement); posture=True: curl band above (millipedes).
    None = the module setting (SIGNAL, POSTURE, MIN_DAYS). only: e.g. "baseline" or ["baseline", "threshold"]; min_days: shortest recording drawn.
    save=True: one SVG per recording in figures/."""
    o = options(signal, posture, min_days)
    animal = recordings.animal_name(SPECIES, number)
    only = pick(only)
    mine = [r for k, r in RECS.items() if animal in r.animals and (not only or k in only)]
    if not mine:
        print(f"{animal} is not in {only or list(RECS)}")
    for r_ in mine:
        plot_recording(r_, animal, o, double, save, many=len(mine) > 1)


def actogram_all(signal=None, posture=None, only=None, double=False, save=None, min_days=None, gap=0.6):
    """All animals of the species below one another, one figure per recording; recordings of one group (detailed_1, detailed_X...)
    share a figure, each animal with its recording in its label. Same options as actogram().
    For "px" each animal has its own bar scale (in its label); movement classes are 0-100 % for all. gap: space between animals, in rows."""
    o = options(signal, posture, min_days)
    only = pick(only)
    todo = {}
    for k, r_ in RECS.items():
        if not only or k in only:
            todo.setdefault(group(k), []).append(r_)
    for k, recs in todo.items():
        bs, lab = {}, {}
        for r_ in recs:
            for n in r_.animals:
                b = binned(r_, n, o)
                if b is not None:
                    bs[r_.name, n] = b
                    lab[r_.name, n] = f"{n} ({r_.name + ', ' if len(recs) > 1 else ''}{r_.pos.get(n, '')})"
        if not bs:
            continue
        heights = []
        for i, b in enumerate(bs.values()):
            heights += ([gap] if i else []) + [1] * len(b["rows"])
        h = 0.6 + 0.75 * sum(heights)
        fig = plt.figure(figsize=(17 if double else 11, h))
        gs = fig.add_gridspec(len(heights), 1, height_ratios=heights, hspace=0.06, top=1 - 0.55 / h, bottom=0.6 / h)
        i, axes = 0, []
        for j, (n, b) in enumerate(bs.items()):
            i += 1 if j else 0                                                   # the gap row stays empty
            ax = [fig.add_subplot(gs[i + d], sharex=axes[0] if axes else None) for d in range(len(b["rows"]))]
            i += len(b["rows"])
            axes += ax
            draw_rows(ax, b, double)
            ax[0].set_title(f"{lab[n]}: {b['days']:.1f} days" + (f", bars 0-{b['top']:.0f} px" if b["signal"] == "px" else ""),
                            loc="left", fontsize=10, fontweight="bold")
        x_axis(axes[-1], double)
        b0 = next(iter(bs.values()))
        legend(fig, bs.values())
        title = f"{SPECIES} {k}" + (f" ({', '.join(r.name for r in recs)})" if len(recs) > 1 else "")
        fig.suptitle(f"{title}: {what(b0)}" + (f"; each animal has its own bar scale (cut at its {TOP:.0%} quantile)"
                     if b0["signal"] == "px" else ""), y=1 - 0.1 / h, va="top", fontsize=11)
        finish(fig, save, file_name(f"actogram_{SPECIES}_{k}_all", b0, double), k if len(todo) > 1 else None)
