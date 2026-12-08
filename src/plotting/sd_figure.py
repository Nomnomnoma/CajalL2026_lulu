"""Activity after 4-h sleep deprivation (sd4h) overlaid on the baseline of the same animals, by zeitgeber time.

    python sd_figure.py               # cockroaches (default)
    python sd_figure.py millipede

Top: the first 12 h of the SD recording (the recovery night, ZT12-24). Bottom: the next 24 h (ZT0-24).
Baseline = for each animal, the mean over its reference days at the same ZT; lines = mean of the animals, band = SEM.
Signal: cockroaches changed_px; millipedes % of time with head movement (325 px rule, export.load_all's head_pct).
Reference days: cockroaches the baseline recording; millipedes baseline + detailed + threshold (the threshold stimulus
got no reaction; cajal left out: bottom camera only, partial). Smoothed with a centred moving average (SMOOTH).
Reads the exported files (export.py); saved as figures/sd4h_vs_baseline_<species>.svg and .png.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extraction"))   # config, export...

import config as C

SMOOTH = {"cockroach": 10, "millipede": 30}     # moving average (minutes); head % is noisier
SIGNAL = {"cockroach": ("changed_px", "Activity (changed pixels)"),
          "millipede": ("movement_rule", "% of time with head movement (325 px rule)")}
REFERENCE = {"cockroach": ("baseline",), "millipede": ("baseline", "detailed", "threshold")}
GRID_MIN = 1                    # resolution of the drawn line (minutes)
COL = {"baseline": "#8a8f98", "sd4h": "#6a4ce2"}     # baseline = grey reference, SD = violet
PLURAL = {"cockroach": "cockroaches"}
INK, INK2, GRID, NIGHT ="#191919", "#666666", "#e6e6e6", "#f1f1f4"


def load(species, recording, columns=("time", "zt", "changed_px")):
    rows = pd.read_csv(C.EXPORT_DIR / "recordings.csv")
    rows = rows[(rows["species"] == species) & (rows["recording"] == recording)]
    return {r.animal: pd.read_parquet(C.EXPORT_DIR / r.file, columns=list(columns)) for r in rows.itertuples()}


def load_signal(species, origins):
    """animal -> list of recordings (time, zt, v), v = the species' signal; origins = recording types (prefix)."""
    rows = pd.read_csv(C.EXPORT_DIR / "recordings.csv")
    rows = rows[(rows["species"] == species) & rows["recording"].str.split("_").str[0].isin(origins)]
    col = SIGNAL[species][0]
    out = {}
    for r in rows.itertuples():
        d = pd.read_parquet(C.EXPORT_DIR / r.file, columns=["time", "zt", col])
        if col == "movement_rule":
            d["v"] = (100.0 * (d[col] == "head")).where(d[col].notna())
        else:
            d["v"] = d[col]
        out.setdefault(r.animal, []).append(d[["time", "zt", "v"]])
    return out


def smooth(d, minutes=10):
    """Signal v smoothed over minutes, on a GRID_MIN time grid (NaN where most samples are missing)."""
    s = d.set_index("time")["v"]
    w = minutes * 60 * C.SAMPLE_FPS
    s = s.rolling(w, center=True, min_periods=w // 2).mean()
    return s.resample(f"{GRID_MIN}min").mean()


def baseline_profile(recs, minutes=10):
    """Mean over all reference days by ZT minute (index: ZT in hours, 0-24); recs = one or more recordings."""
    parts = []
    for d in recs if isinstance(recs, list) else [recs]:
        s = smooth(d, minutes)
        lights_on = d["time"].iloc[0] - d["zt"].iloc[0]          # one light schedule per recording
        zt = ((s.index - lights_on) / pd.Timedelta(hours=1)) % 24
        parts.append(pd.Series(s.values, index=np.round(zt * 60 / GRID_MIN) * GRID_MIN / 60 % 24))
    return pd.concat(parts).groupby(level=0).mean()


def sd_hours(d, minutes=10):
    """SD signal indexed by hours since the lights-off at its start (ZT12 of the first cycle)."""
    s = smooth(d, minutes)
    first = d.iloc[0]
    t0 = first["time"] - (first["zt"] - pd.Timedelta(hours=12))
    return pd.Series(s.values, index=(s.index - t0) / pd.Timedelta(hours=1))


def mean_sem(table):
    n = table.notna().sum(axis=1)
    return table.mean(axis=1), table.std(axis=1, ddof=1) / np.sqrt(n), n


def panel(ax, base, sd, h0, h1, title, base_label="Baseline"):
    """Hours h0-h1 after the SD lights-off; x drawn as ZT."""
    grid = np.arange(h0, h1, GRID_MIN / 60) + GRID_MIN / 120
    zt = 12 + grid
    key = np.round((zt % 24) * 60 / GRID_MIN) * GRID_MIN / 60 % 24
    b = pd.DataFrame({a: p.reindex(key).values for a, p in base.items()})
    s = pd.DataFrame({a: p.reindex(grid, method="nearest", tolerance=GRID_MIN / 60).values for a, p in sd.items()})
    for x0 in range(int(np.floor((12 + h0) / 24)) * 24 + 12, int(12 + h1) + 1, 24):     # dark phases (ZT12-24)
        ax.axvspan(max(x0, 12 + h0), min(x0 + 12, 12 + h1), color=NIGHT, lw=0, zorder=0)
    for key, t, label in (("baseline", b, base_label), ("sd4h", s, "After 4-h sleep deprivation")):
        m, e, n = mean_sem(t)
        ax.fill_between(zt, (m - e).values, (m + e).values, color=COL[key], alpha=0.16, lw=0, zorder=2)
        ax.plot(zt, m.values, color=COL[key], lw=2, solid_capstyle="round", zorder=3, label=f"{label} (n = {int(n.max())})")
    ax.set_xlim(12 + h0, 12 + h1)
    ticks = np.arange(12 + h0, 12 + h1 + 0.1, 3)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"ZT{24 if t == 12 + h1 else int(t % 24)}" for t in ticks])
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="semibold", pad=10)


def figure(species="cockroach"):
    sm, ref = SMOOTH[species], REFERENCE[species]
    base = {a: baseline_profile(r, sm) for a, r in load_signal(species, ref).items()}
    sd_raw = {a: r[0] for a, r in load_signal(species, ("sd4h",)).items()}
    sd = {a: sd_hours(d, sm) for a, d in sd_raw.items()}
    base_label = "Baseline" if ref == ("baseline",) else "Baseline (" + " + ".join(ref) + ")"
    base = {a: p for a, p in base.items() if a in sd}          # same animals in both
    start = min(d["time"].iloc[0] for d in sd_raw.values())

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    # The 12-h panel is half as wide as the 24-h one (same hours per cm) and sits above ZT12-24 of it;
    # title, notes and legend use the free top-left quarter.
    fig = plt.figure(figsize=(12, 7.2))
    L, R = 0.07, 0.98
    gs = fig.add_gridspec(2, 2, left=L, right=R, top=0.9, bottom=0.09, wspace=0, hspace=0.42)
    axs = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    panel(axs[0], base, sd, 0, 12, "First 12 h after sleep deprivation", base_label)
    panel(axs[1], base, sd, 12, 36, "The following 24 h", base_label)
    top = max(ax.get_ylim()[1] for ax in axs)
    for ax in axs:
        ax.set_ylim(0, top)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0, pad=6)
    axs[1].set_ylabel(SIGNAL[species][1])
    axs[1].set_xlabel("Zeitgeber time (lights on at ZT0, off at ZT12; grey = dark)", labelpad=8)
    fig.text(L, 0.955, f"{PLURAL.get(species, species + 's').capitalize()}: 4-h sleep deprivation vs baseline",
             fontsize=15, fontweight="bold", color=INK, va="top")
    fig.text(L, 0.885, f"Mean of animals ± SEM, {sm}-min moving average.\n"
             f"SD recording from {start:%d/%m %H:%M}, right after the deprivation.\n"
             "Baseline: mean of each animal's " + ("baseline" if ref == ("baseline",) else "/".join(ref)) + " days at the same ZT.",
             fontsize=9.5, color=INK2, va="top", linespacing=1.6)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(L - 0.008, 0.71), frameon=False, fontsize=10.5, handlelength=1.8,
               labelspacing=0.8)
    out = Path(__file__).resolve().parents[2] / "figures" / f"sd4h_vs_baseline_{species}"
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight", facecolor="white")
    print(f"saved {out}.svg / .png")
    return fig


if __name__ == "__main__":
    figure(*(sys.argv[1:2] or ["cockroach"]))
