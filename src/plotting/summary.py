"""Interactive day / night summary of all animals of one species (files written by export.py).

    python summary.py                 # the species in config.py
    python summary.py millipede       # or: choose it
In a notebook:  import summary; summary.show("millipede", value="head_pct")
value: "changed_px", "head_pct" (% head movement, 325 px rule) or "curled_pct" (% curled); default = the species' first
measure (export.MEASURES): head_pct for millipedes, changed_px for cockroaches (the only one they have).

Checkboxes: experiment types, "normalise", "animal SEM", "types separate". Animal: "all" or one.
  animal curve   mean over all its cycles in the ticked types, per 30-min ZT bin (every cycle counts once)
  group          mean +- SEM over the animals (every animal counts once)
  light / dark   mean of the curve's bins in ZT 0-12 / 12-24
  normalise      each type of each animal is first divided by its own mean over the day (compares shape, not level)
  animal SEM     coloured band: SEM over the cycles of one animal, only in bins with at least MIN_CYCLES cycles.
                 Day-to-day consistency of that animal; with several types ticked it also contains their level difference
  one animal     no group; the light / dark panel shows every cycle (coloured by type, number = cycle), open circle = part of
                 that phase was not recorded. Black = mean of the curve's bins, as in "all"
  types separate only for one animal: one curve per ticked type (overlaid, in the type colours) instead of one curve over
                 all its cycles, to compare the types; the light / dark means are then per type too. Ignored for "all"
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.widgets import CheckButtons, RadioButtons

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extraction"))   # config, export...

import config as C
from export import LABELS, load_all, measure

BIN_MIN = 30
MIN_COVER = 0.5               # a bin needs at least this fraction of its samples
NBIN = 24 * 60 // BIN_MIN
ZT = (np.arange(NBIN) + 0.5) * BIN_MIN / 60
EDGES = np.linspace(0, 24, NBIN + 1)
ORDER = ["baseline", "detailed", "cajal", "threshold", "sd4h"]
TYPE_COLORS = {"baseline": "#2a78d6", "detailed": "#eb6834", "threshold": "#4a3aa7", "cajal": "#1f9e6e", "sd4h": "#e34948"}
COLORS =["#2a78d6", "#1baf7a", "#eda100", "#e34948", "#4a3aa7", "#008300", "#e87ba4", "#eb6834"]
ALL = "all"
NORMALISE, ANIMAL_SEM, SEPARATE = "normalise", "animal SEM", "types separate"
MIN_CYCLES = 3                # animal SEM is drawn only in bins with at least this many cycles


def cycle_table(species, value="changed_px"):
    """One row per animal, origin, recording and cycle; columns = ZT bins (NaN where too little was recorded)."""
    d = load_all(species, columns=[value])
    b = np.floor(d["zt_h"].values * 60 / BIN_MIN).astype(int)
    g = d[value].groupby([d["animal"], d["origin"], d["recording"], d["cycle"], pd.Series(b, name="bin", index=d.index)]).agg(["mean", "count"])
    t = g["mean"].where(g["count"] >= MIN_COVER * BIN_MIN * 60 * C.SAMPLE_FPS).unstack("bin").reindex(columns=range(NBIN))
    return t.dropna(how="all")


def select(table, origins, normalise=False, animal=ALL):
    """The cycles (rows of cycle_table) of the chosen types and animal, normalised if asked."""
    t = table[table.index.get_level_values("origin").isin(origins)]
    if animal != ALL:
        t = t[t.index.get_level_values("animal") == animal]
    if normalise and len(t):
        level = t.groupby(["animal", "origin"]).mean().mean(axis=1)          # mean of the ZT profile
        t = t.div(level.reindex(pd.MultiIndex.from_arrays(
            [t.index.get_level_values("animal"), t.index.get_level_values("origin")])).values, axis=0)
    return t


def curves(t, by="animal"):
    """(curves, number of cycles, SEM over cycles) per animal (or per type: by="origin") of selected cycles."""
    g = t.groupby(by)
    return g.mean(), g.size(), (g.std() / np.sqrt(g.count())).where(g.count() >= MIN_CYCLES)


def light_dark(c):
    return pd.DataFrame({"light": c.loc[:, ZT < 12].mean(axis=1), "dark": c.loc[:, ZT >= 12].mean(axis=1)})


def sem(x):
    return x.std() / np.sqrt(x.notna().sum())


def set_display(popup):
    """Separate Qt window or notebook."""
    inline = "inline" in plt.get_backend()
    if "IPython" in sys.modules and sys.modules["IPython"].get_ipython() is not None:
        magic = sys.modules["IPython"].get_ipython().run_line_magic
        if popup and inline:
            magic("matplotlib", "qt6")
        elif not popup and not inline:
            plt.close("all")
            magic("matplotlib", "inline")


def draw(ax, ax2, table, colors, origins, normalise, animal, animal_sem, species, value, separate=False):
    ax.clear(); ax2.clear()
    name = LABELS.get(value, value)
    ylab = f"{name} / own mean" if normalise else name
    title = f"{species}: " + (" + ".join(origins) or "nothing ticked")
    ax.axvspan(12, 24, color="0.9", lw=0, zorder=0)
    ax2.axvspan(0.5, 1.5, color="0.9", lw=0, zorder=0)
    one = animal != ALL
    t = select(table, origins, normalise, animal)
    split = one and separate                                       # one curve per type of this animal
    c, ncyc, cs = curves(t, "origin" if split else "animal")
    if split:
        c = c.reindex([o for o in ORDER if o in c.index])
    col = TYPE_COLORS if split else colors
    if len(c):
        top = c.max().max()
        for a in c.index:
            if animal_sem:
                lo, hi = c.loc[a] - cs.loc[a], c.loc[a] + cs.loc[a]
                top = np.nanmax([top, hi.max()])
                ax.stairs(hi.fillna(c.loc[a]), EDGES, baseline=lo.fillna(c.loc[a]), fill=True, color=col[a], alpha=0.2, lw=0)
            ax.stairs(c.loc[a], EDGES, baseline=None, color=col[a], lw=2.5 if one else 1, alpha=1 if one else 0.8,
                      label=f"{animal + ' ' if split else ''}{a} ({ncyc[a]} cycles)")
        m, s, k = c.mean(), sem(c), c.notna().sum()
        n = f"{k.min()}" if k.min() == k.max() else f"{k.min()}-{k.max()}"
        if not one:
            ax.stairs((m + s).fillna(m), EDGES, baseline=(m - s).fillna(m), fill=True, color="k", alpha=0.15, lw=0)
            ax.stairs(m, EDGES, baseline=None, color="k", lw=2.5, label=f"group +- SEM (n = {n} animals)")
        ax.legend(fontsize=8, loc="upper right")
        ax.set_ylim(0, 1.35 * max(top, (m + s).max()))            # room for the legend
        ld = light_dark(c)
        if one:
            cyc = light_dark(t)
            full = pd.DataFrame({"light": t.loc[:, ZT < 12].notna().all(axis=1), "dark": t.loc[:, ZT >= 12].notna().all(axis=1)})
            for (a, o, rec, k), y in cyc.iterrows():
                col = TYPE_COLORS[o]
                ax2.plot([0, 1], y, "-", color=col, lw=0.8, alpha=0.5)
                for x, ph in enumerate(("light", "dark")):
                    ax2.plot(x, y[ph], "o", ms=6, mec=col, mfc=col if full.loc[(a, o, rec, k), ph] else "white")
                    if np.isfinite(y[ph]):
                        ax2.annotate(str(k), (x, y[ph]), xytext=(-7 if x == 0 else 7, 0), textcoords="offset points",
                                     fontsize=7, va="center", ha="right" if x == 0 else "left")
            for o in ld.index:                                     # one mean, or one per type
                ax2.plot([0, 1], ld.loc[o], "-_", color=TYPE_COLORS[o] if split else "k", lw=2, ms=18, mew=3)
            used = [o for o in ORDER if o in t.index.get_level_values("origin")]
            ax2.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=TYPE_COLORS[o], label=o) for o in used]
                       + [plt.Line2D([], [], marker="o", ls="", mec="0.3", mfc="white", label="incomplete"),
                          plt.Line2D([], [], color="0.3" if split else "k", lw=2, label="mean per type" if split else "mean")],
                       fontsize=7, loc="upper right")
            ax2.set_title(f"{animal}: {len(cyc)} cycles", fontsize=9)
            ax2.set_ylim(0, 1.4 * cyc.max().max())                          # room for the legend
        else:
            for a in ld.index:
                ax2.plot([0, 1], ld.loc[a], "-o", color=colors[a], lw=1, ms=5, alpha=0.8)
            ax2.errorbar([0, 1], ld.mean(), yerr=sem(ld).fillna(0), color="k", lw=2.5, marker="o", ms=8, capsize=4)
            ax2.set_title(f"n = {len(ld)} animals", fontsize=9)
            ax2.set_ylim(0, 1.1 * max(ld.max().max(), (ld.mean() + sem(ld).fillna(0)).max()))
    else:
        ax.text(0.5, 0.5, f"{animal}: no data in the ticked types" if origins else "tick at least one type",
                transform=ax.transAxes, ha="center")
    ax.set_title(title, fontsize=11)
    ax.set(xlim=(0, 24), xticks=range(0, 25, 3), xlabel="ZT (HH:MM:SS since lights on)", ylabel=f"{ylab} ({BIN_MIN}-min mean)")
    ax.set_xticklabels([f"{h:02d}:00:00" for h in range(0, 25, 3)], fontsize=8)
    ax2.set(xlim=(-0.5, 1.5), xticks=[0, 1], ylabel=ylab)
    ax2.set_xticklabels(["light", "dark"])


def show(species=None, origins=None, normalise=False, animal=ALL, animal_sem=False, value=None, popup=True,
         separate=False):
    """Open the summary. The arguments set the checkboxes at the start; popup=False draws it without checkboxes."""
    species = species or C.SPECIES
    value = measure(species, value)
    table = cycle_table(species, value)
    have = [o for o in ORDER if o in table.index.get_level_values("origin")]
    wanted = have if origins is None else [origins] if isinstance(origins, str) else list(origins)
    if set(wanted) - set(have):
        raise ValueError(f"{species}: no data for {sorted(set(wanted) - set(have))}; available: {have}")
    everyone = sorted(table.index.get_level_values("animal").unique())
    if animal not in [ALL] + everyone:
        raise ValueError(f"{species}: unknown animal {animal!r}; available: {[ALL] + everyone}")
    colors = dict(zip(everyone, COLORS))
    set_display(popup)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [3, 1]})
    for a in (ax, ax2):
        a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    left = 0.21 if popup else 0.07
    fig.subplots_adjust(left=left, right=0.98, bottom=0.12, top=0.9, wspace=0.2)
    state = dict(origins=[o for o in have if o in wanted], normalise=normalise, animal=animal, animal_sem=animal_sem,
                 separate=separate)
    draw(ax, ax2, table, colors, species=species, value=value, **state)
    if popup:
        h = 0.06                                  # height per checkbox
        labels = have + [NORMALISE, ANIMAL_SEM, SEPARATE]
        checks = CheckButtons(fig.add_axes([0.005, 0.9 - h * len(labels), 0.14, h * len(labels)]), labels,
                              [o in state["origins"] for o in have] + [normalise, animal_sem, separate])
        names = [ALL] + everyone
        who = RadioButtons(fig.add_axes([0.005, 0.12, 0.14, h * len(names)]), names, active=names.index(animal))

        def update(_):
            on = dict(zip(labels, checks.get_status()))
            draw(ax, ax2, table, colors, [o for o in have if on[o]], on[NORMALISE], who.value_selected,
                 on[ANIMAL_SEM], species, value, on[SEPARATE])
            fig.canvas.draw_idle()

        checks.on_clicked(update)
        who.on_clicked(update)
        fig._checks, fig._who = checks, who       # keep the widgets alive
    plt.show()


if __name__ == "__main__":
    show(sys.argv[1] if len(sys.argv) > 1 else None)
