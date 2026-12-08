"""Cutoffs that agree best with the labels of one clip set (03_calibration.ipynb, step 5).

    import evaluate as E
    t = E.load(folder)                    # answer key + labels (first pass); E.load(folder, who="ana") for one person
    E.consistency(folder)                 # same label the second time? and between people?
    E.suggest(t)                          # best min_px and head_px, for every pixel cutoff measured (px, px_c24...)
    E.sweep(t, "moving"); E.sweep(t, "head")   # agreement at every candidate value
    E.plot(t, min_px=100, head_px=325)    # peak changed_px of every clip by label, with the cutoffs

Labels -> classes of the rule (src/extraction/states.py): quiet = still; antennae / legs = small; small head and clear head /
body movement = head; unclear is left out.
moving: the rule's test on the clip's own samples: changed_px >= min_px for MIN_MOVE_S, dips of MAX_DIP_S bridged
  (as measure.sustained). Compared with: labelled anything but quiet.
head:   peak changed_px >= head_px. Compared with: head vs antennae / legs, among the clips labelled as moving.
Agreement = balanced accuracy, the mean of the two hit rates (the clips are stratified, not representative, so plain
accuracy would depend on how many clips each stratum got). The best value is the middle of the best range.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "extraction"))
import config as C          # noqa: E402

KEY = "answer_key_do_not_open.csv"
CLASS = {"quiet": "still", "limbs": "small", "small_head": "head", "clear": "head"}     # unclear: left out
GRID = np.unique(np.r_[np.arange(10, 100, 5), np.arange(100, 500, 10), np.arange(500, 3001, 50)])


def load(folder, who=None):
    """Answer key + first-pass labels (label, cls). who=None: the first labels_*.csv (alphabetical)."""
    folder = Path(folder)
    files = [folder / f"labels_{who}.csv"] if who else sorted(folder.glob("labels_*.csv"))
    if not files or not files[0].exists():
        raise FileNotFoundError(f"no labels in {folder}: run step 4 (label_gui.py) first")
    lab = pd.read_csv(files[0]).query("repeat == 0")[["clip", "label"]]
    t = pd.read_csv(folder / KEY).merge(lab, on="clip", how="inner")
    t["cls"] = t["label"].map(CLASS)
    print(f"{files[0].name}: {len(t)} clips labelled ({(t['cls'].isna()).sum()} unclear, left out)")
    return t[t["cls"].notna()].reset_index(drop=True)


def consistency(folder):
    """Repeatability of each labeller (repeat 1 vs 0) and agreement between labellers (first pass), in classes."""
    folder = Path(folder)
    rows, first = [], {}
    for f in sorted(folder.glob("labels_*.csv")):
        d = pd.read_csv(f)
        p = d.pivot_table(index="clip", columns="repeat", values="label", aggfunc="first")
        first[f.stem[7:]] = p.get(0)
        if 1 in p:
            both = p.dropna()
            same = (both[0].map(CLASS) == both[1].map(CLASS)).mean() if len(both) else np.nan
            rows.append(dict(who=f.stem[7:], compared="itself (second time)", clips=len(both), same_class=same))
    names = list(first)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x = pd.concat([first[a], first[b]], axis=1).dropna()
            rows.append(dict(who=a, compared=b, clips=len(x),
                             same_class=(x.iloc[:, 0].map(CLASS) == x.iloc[:, 1].map(CLASS)).mean()))
    return pd.DataFrame(rows).round(2)


def _px(t, col):
    """Samples of every clip as arrays (col: px, px_c24...); None where missing."""
    if col not in t:
        return None
    return [np.array(s.split(";"), float) if isinstance(s, str) and s else None for s in t[col]]


def moving_pred(x, n):
    """The rule's moving test on one clip's samples: >= n for MIN_MOVE_S, dips up to MAX_DIP_S bridged."""
    on = x >= n
    dip = int(round(C.MAX_DIP_S * C.SAMPLE_FPS))
    if dip:
        k = np.flatnonzero(~on)
        for i in k:                                       # a short dip between two moving samples
            a, b = i, i
            while b + 1 < len(on) and not on[b + 1]:
                b += 1
            if a > 0 and b + 1 < len(on) and on[a - 1] and on[b + 1] and b - a + 1 <= dip:
                on[a:b + 1] = True
    best = run = 0
    for v in on:
        run = run + 1 if v else 0
        best = max(best, run)
    return best >= int(round(C.MIN_MOVE_S * C.SAMPLE_FPS))


def sweep(t, task="moving", col="px", grid=GRID):
    """Agreement with the labels at every candidate value. task "moving" (min_px) or "head" (head_px)."""
    xs = _px(t, col)
    if xs is None:
        raise KeyError(f"no column {col} in the answer key")
    ok = np.array([x is not None for x in xs])
    peak = np.array([x.max() if x is not None else np.nan for x in xs])
    rows = []
    if task == "moving":
        truth = (t["cls"] != "still").values
        for n in grid:
            pred = np.array([moving_pred(x, n) if x is not None else False for x in xs])
            rows.append((n, (pred & truth & ok).sum() / (truth & ok).sum(), (~pred & ~truth & ok).sum() / (~truth & ok).sum()))
    else:
        sel = ok & t["cls"].isin(["small", "head"]).values
        truth = (t["cls"] == "head").values
        for h in grid:
            pred = peak >= h
            rows.append((h, (pred & truth & sel).sum() / (truth & sel).sum(), (~pred & ~truth & sel).sum() / (~truth & sel).sum()))
    s = pd.DataFrame(rows, columns=["cutoff", "hit_yes", "hit_no"])
    s["balanced"] = (s["hit_yes"] + s["hit_no"]) / 2
    return s


def best(s):
    """Middle (geometric) of the range of cutoffs with the highest balanced accuracy."""
    top = s[s["balanced"] >= s["balanced"].max() - 1e-9]["cutoff"]
    return int(round(np.sqrt(top.min() * top.max()))), float(s["balanced"].max())


def suggest(t, current=None):
    """Best min_px and head_px for every pixel cutoff column of the answer key, with the agreement at the current values.
    current: (min_px, head_px); default the recording's (sessions.csv, else config.py)."""
    if not len(t) or t["cls"].nunique() < 2:
        print(f"too few labelled clips to compare ({len(t)}, classes {sorted(t['cls'].unique())})")
        return pd.DataFrame()
    if current is None:
        current = C.rule_px(t["species"].iloc[0], t["recording"].iloc[0])
    rows = []
    for col in [c for c in t.columns if c == "px" or c.startswith("px_c")]:
        grey = col[4:] if col != "px" else str(C.diff_threshold(t["species"].iloc[0], t["recording"].iloc[0])) + " (as measured)"
        grid = np.union1d(GRID, current)
        m, h = sweep(t, "moving", col, grid), sweep(t, "head", col, grid)
        bm, bh = best(m), best(h)
        rows.append({"grey-level cutoff": grey, "best min_px": bm[0], "agreement moving": round(bm[1], 2),
                     f"at min_px {current[0]}": round(float(m.loc[m["cutoff"] == current[0], "balanced"].squeeze()), 2)
                     if current[0] in m["cutoff"].values else None,
                     "best head_px": bh[0], "agreement head": round(bh[1], 2),
                     f"at head_px {current[1]}": round(float(h.loc[h["cutoff"] == current[1], "balanced"].squeeze()), 2)
                     if current[1] in h["cutoff"].values else None})
    n = t["cls"].value_counts()
    print(f"clips: still {n.get('still', 0)}, small {n.get('small', 0)}, head {n.get('head', 0)}")
    return pd.DataFrame(rows)


def plot(t, col="px", min_px=None, head_px=None):
    """Peak changed_px of every clip by label (log scale), coloured by light / dark, with the cutoffs as lines."""
    import matplotlib.pyplot as plt
    xs = _px(t, col)
    peak = np.array([x.max() if x is not None else np.nan for x in xs])
    order = ["quiet", "limbs", "small_head", "clear"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rng = np.random.default_rng(0)
    for i, lab in enumerate(order):
        for ph, c in (("light", "#d9a400"), ("dark", "#3b4a8c")):
            k = ((t["label"] == lab) & (t["phase"] == ph)).values
            ax.scatter(i + rng.uniform(-0.18, 0.18, k.sum()), np.maximum(peak[k], 1), s=18, color=c,
                       label=ph if i == 0 else None, alpha=0.8)
    for v, name, ls in ((min_px, "min_px", "--"), (head_px, "head_px", ":")):
        if v:
            ax.axhline(v, color="0.3", ls=ls, lw=1)
            ax.text(len(order) - 0.5, v, f" {name} {v}", va="center", fontsize=9)
    ax.set_yscale("log")
    ax.set_xticks(range(len(order)), ["quiet", "antennae / legs", "small head", "clear head / body"])
    ax.set_ylabel(f"peak changed_px in the clip ({col})")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
