"""The first minutes after the last handling of the sleep deprivation, one row per animal, against its own baseline.

    python sd_first_hour.py               # cockroaches
    python sd_first_hour.py millipede     # needs its time in LAST_HANDLING

x = minutes after the last handling (LAST_HANDLING). SD: changed_px, centred moving average over SMOOTH_S.
Baseline: the same animal on each of its baseline days at the same time after lights-off (same ZT), smoothed the same
way: band = range over the days, line = their mean. Before 0 the hand is in the boxes (hatched; its activity runs off
the scale). Saved as figures/sd4h_first_hour_<species>.svg / .png.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extraction"))   # config, export...

import config as C
import sd_figure as F

LAST_HANDLING = {"cockroach": "2026-12-05 19:14:12"}
BEFORE_MIN, AFTER_MIN = 7, 60       # window around the last handling (minutes)
SMOOTH_S = 30                       # moving average (seconds)


def _smooth(d):
    w = int(SMOOTH_S * C.SAMPLE_FPS)
    return d.set_index("time")["changed_px"].rolling(w, center=True, min_periods=w // 2).mean()


def _sd(d, t_hand):
    s = _smooth(d)
    s = s[(s.index >= t_hand - pd.Timedelta(minutes=BEFORE_MIN)) & (s.index <= t_hand + pd.Timedelta(minutes=AFTER_MIN))]
    return pd.Series(s.values, index=(s.index - t_hand) / pd.Timedelta(minutes=1))


def _baseline(d, zt_hand):
    """Each baseline day at the same ZT, on a 0.5-s grid of minutes after the 'handling' time: columns = days."""
    s = _smooth(d)
    zt = d.set_index("time")["zt"]
    x = (zt - zt_hand) / pd.Timedelta(minutes=1)
    keep = (x >= -BEFORE_MIN) & (x <= AFTER_MIN)
    t = pd.DataFrame({"x": x[keep].values, "v": s[keep].values, "day": (zt.index[keep] - pd.to_timedelta(zt[keep].values)).floor("D")})
    grid = np.round(t["x"] * 60 * C.SAMPLE_FPS) / (60 * C.SAMPLE_FPS)
    return t.assign(x=grid).pivot_table(index="x", columns="day", values="v")


def figure(species="cockroach"):
    t_hand = pd.Timestamp(LAST_HANDLING[species])
    sd = F.load(species, "sd4h", ("time", "zt", "changed_px"))
    base = F.load(species, "baseline", ("time", "zt", "changed_px"))
    animals = sorted(sd)
    first = next(iter(sd.values()))
    i = first["time"].searchsorted(t_hand)
    zt_hand = first["zt"].iloc[i] - (first["time"].iloc[i] - t_hand)          # ZT of the last handling

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 10})
    fig, axs = plt.subplots(len(animals), 1, figsize=(11, 1.9 * len(animals) + 1.6), sharex=True,
                            gridspec_kw={"hspace": 0.35})
    curves = {a: (_sd(sd[a], t_hand), _baseline(base[a], zt_hand)) for a in animals}
    after = [v[v.index > 0.5].max() for v, b in curves.values()] + [b.max().max() for v, b in curves.values()]
    top = np.nanmax(after) * 1.08
    for ax, a in zip(axs, animals):
        s, b = curves[a]
        ax.axvspan(-BEFORE_MIN, 0, facecolor="none", edgecolor=F.GRID, hatch="////", lw=0, zorder=0)
        ax.fill_between(b.index, b.min(axis=1), b.max(axis=1), color=F.COL["baseline"], alpha=0.22, lw=0, zorder=1,
                        label=f"Baseline, range of {b.shape[1]} days")
        ax.plot(b.index, b.mean(axis=1), color=F.COL["baseline"], lw=1.4, zorder=2, label="Baseline, mean of days")
        ax.plot(s.index, s.values, color=F.COL["sd4h"], lw=1.6, zorder=3, label="After sleep deprivation")
        ax.axvline(0, color=F.INK, lw=1, zorder=4)
        ax.set_ylim(0, top)
        ax.set_xlim(-BEFORE_MIN, AFTER_MIN)
        ax.text(0.005, 0.93, a.replace("_", " "), transform=ax.transAxes, va="top", fontsize=11, fontweight="semibold",
                color=F.INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        ax.grid(axis="y", color=F.GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(F.GRID)
        ax.tick_params(length=0, pad=5, colors=F.INK2)
    axs[0].text(0.4, top * 0.98, f"last handling {t_hand:%H:%M:%S}", va="top", fontsize=9, color=F.INK)
    axs[-1].set_xticks(np.arange(0, AFTER_MIN + 1, 5))
    axs[-1].set_xlabel("Minutes after the last handling", color=F.INK2, labelpad=8)
    fig.text(0.07, 0.5, "Activity (changed pixels)", rotation=90, va="center", ha="center", color=F.INK2)
    fig.suptitle(f"{F.PLURAL.get(species, species + 's').capitalize()}: the first hour after sleep deprivation",
                 x=0.125, y=0.995, ha="left", fontsize=14, fontweight="bold", color=F.INK)
    fig.text(0.125, 0.955, f"{SMOOTH_S}-s moving average. Baseline: the same animal at the same time after lights-off "
             f"(ZT{zt_hand / pd.Timedelta(hours=1):.2f}). Hatched: handling, off the scale.", fontsize=9, color=F.INK2)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", bbox_to_anchor=(0.905, 0.945), ncol=3, frameon=False, fontsize=9.5)
    out = C.SESSIONS_CSV.parent / "figures" / f"sd4h_first_hour_{species}"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight", facecolor="white")
    print(f"saved {out}.svg / .png")
    return fig


if __name__ == "__main__":
    figure(*(sys.argv[1:2] or ["cockroach"]))
