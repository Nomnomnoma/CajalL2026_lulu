"""Sleep deprivation (sd4h) vs baseline in 2-h bins: one mixed model, then per-bin contrasts with FDR (05_sd_stats.ipynb).

    import sd_stats as S
    b = S.bins("cockroach")          # one row per animal, day and 2-h bin (baseline and SD)
    m = S.model(b)                   # interaction test (1 test) + SD - baseline in every SD bin (BH-FDR)
    S.consistency(b)                 # per animal: SD bin vs that animal's own baseline days
    S.plot(b, m)                     # binned figure, significant bins marked

Bins: baseline by ZT (ZT0-2 ... ZT22-24, every baseline day). SD: hours after the lights-off at the start of the SD
recording (right after the deprivation): "recovery" = first 12 h (ZT12-24), "next 24 h" = the 24 h after (ZT0-24).
Each SD bin is compared with the baseline at the same ZT.

Model (statsmodels MixedLM, ML fit), on y = log(changed_px + 1) of each animal-day-bin:
    full     y ~ ZT bin + SD cell             (each of the 18 SD bins its own difference to the baseline at that ZT)
    reduced  y ~ ZT bin + SD                  (SD shifts every bin by the same amount)
    random   intercept per animal + per day within animal (the baseline days are the replication)
Interaction = likelihood-ratio test full vs reduced (does SD change the shape of the day?). The per-bin contrasts are
the SD-cell coefficients of the full model, BH-FDR over the 18 bins. Exclusions are already applied in the exports.
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extraction"))   # config, export...

import config as CFG    # not "C": patsy formulas use C() for categories
import sd_figure as F

BIN_H = 2
MIN_COVER = 0.5         # a bin counts only with at least this fraction of its samples
ALPHA = 0.05
COLS = ("time", "zt", "cycle", "changed_px")
PERIODS = [("recovery", 0, 12), ("next 24 h", 12, 36)]     # hours after the SD lights-off


def _bin_one(d, zt_h, day, period=None):
    per = BIN_H * 3600 * CFG.SAMPLE_FPS
    z = (np.floor(zt_h % 24 / BIN_H) * BIN_H).astype(int)
    g = d.assign(zt=z, day=day, period=period).groupby(["period", "day", "zt"], dropna=False)["changed_px"]
    t = g.agg(px="mean", n="count").reset_index()
    return t[t["n"] >= MIN_COVER * per].drop(columns="n")


def bins(species="cockroach"):
    """One row per animal, condition, period, day and 2-h ZT bin: px (mean changed_px), y (log(px + 1)), cell."""
    out = []
    for a, d in F.load(species, "baseline", COLS).items():
        t = _bin_one(d, d["zt"].dt.total_seconds() / 3600, d["cycle"].astype(str))
        out.append(t.assign(animal=a, condition="baseline", period="baseline"))
    for a, d in F.load(species, "sd4h", COLS).items():
        t0 = d["time"].iloc[0] - (d["zt"].iloc[0] - pd.Timedelta(hours=12))
        h = (d["time"] - t0) / pd.Timedelta(hours=1)
        for name, h0, h1 in PERIODS:
            w = (h >= h0) & (h < h1)
            t = _bin_one(d[w], 12 + h[w], "sd_" + d.loc[w, "cycle"].astype(str), name)
            out.append(t.assign(animal=a, condition="sd"))
    b = pd.concat(out, ignore_index=True)
    b["y"] = np.log1p(b["px"])
    b["day"] = b["animal"] + "/" + b["day"].astype(str)
    b["cell"] = np.where(b["condition"] == "sd", b["period"] + " ZT" + b["zt"].map(lambda z: f"{z:02d}-{z + BIN_H:02d}"), "baseline")
    b["sd"] = (b["condition"] == "sd").astype(int)
    return b


def cells(b):
    """The SD cells in time order."""
    s = b[b["condition"] == "sd"].drop_duplicates("cell")
    s = s.assign(o=[[p for p, *_ in PERIODS].index(p) * 100 + (z - 12) % 24 for p, z in zip(s["period"], s["zt"])])
    return list(s.sort_values("o")["cell"])


def _fit(formula, b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # small groups: convergence / boundary warnings are expected
        return smf.mixedlm(formula, b, groups=b["animal"], re_formula="1", vc_formula={"day": "0 + C(day)"}).fit(reml=False)


def model(b):
    """{'lrt': interaction test, 'table': SD - baseline per bin with p and FDR q, 'full': fitted model}."""
    full = _fit("y ~ C(zt) + C(cell, Treatment('baseline'))", b)
    red = _fit("y ~ C(zt) + sd", b)
    df = len(cells(b)) - 1
    chi2 = 2 * (full.llf - red.llf)
    lrt = pd.Series({"chi2": chi2, "df": df, "p": stats.chi2.sf(chi2, df)}, name="SD x bin interaction (LRT)")
    rows = []
    for c in cells(b):
        k = f"C(cell, Treatment('baseline'))[T.{c}]"
        lo, hi = full.conf_int().loc[k]
        sd_px = b[b["cell"] == c].groupby("animal")["px"].mean()
        z = int(c[-5:-3])
        base_px = b[(b["condition"] == "baseline") & (b["zt"] == z)].groupby("animal")["px"].mean()
        rows.append({"bin": c, "baseline_px": base_px.mean(), "sd_px": sd_px.mean(), "n_animals": len(sd_px),
                     "diff_log": full.params[k], "ratio": np.exp(full.params[k]), "ratio_lo": np.exp(lo), "ratio_hi": np.exp(hi),
                     "p": full.pvalues[k]})
    t = pd.DataFrame(rows).set_index("bin")
    t["q_fdr"] = multipletests(t["p"], method="fdr_bh")[1]
    t["significant"] = t["q_fdr"] < ALPHA
    return {"lrt": lrt, "table": t, "full": full}


def consistency(b):
    """Per animal and SD bin: z = (SD - mean of that animal's baseline days) / their SD, on y = log(px + 1).
    Also how many animals are below / above the whole range of their own baseline days."""
    base = b[b["condition"] == "baseline"].groupby(["animal", "zt"])["y"].agg(["mean", "std", "min", "max"])
    s = b[b["condition"] == "sd"].join(base, on=["animal", "zt"])
    s["z"] = (s["y"] - s["mean"]) / s["std"]
    z = s.pivot_table(index="cell", columns="animal", values="z").reindex(cells(b))
    z["below_range"] = s.assign(v=s["y"] < s["min"]).groupby("cell")["v"].sum().reindex(z.index).astype(int)
    z["above_range"] = s.assign(v=s["y"] > s["max"]).groupby("cell")["v"].sum().reindex(z.index).astype(int)
    return z


def plot(b, m, species="cockroach", save=True):
    """Binned version of sd_figure: mean of animals ± SEM per 2-h bin; * = FDR q < 0.05 (** < 0.01, *** < 0.001)."""
    t = m["table"]
    base = b[b["condition"] == "baseline"].groupby(["animal", "zt"])["px"].mean().unstack("animal")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 10})
    fig = plt.figure(figsize=(12, 7.2))
    L, R = 0.07, 0.98
    gs = fig.add_gridspec(2, 2, left=L, right=R, top=0.9, bottom=0.09, wspace=0, hspace=0.42)
    axs = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    for ax, (name, h0, h1) in zip(axs, PERIODS):
        x0 = 12 + h0
        for s in range(int(x0 // 24) * 24 + 12, int(12 + h1) + 1, 24):
            ax.axvspan(max(s, x0), min(s + 12, 12 + h1), color=F.NIGHT, lw=0, zorder=0)
        sdp = b[b["period"] == name].groupby(["zt", "animal"])["px"].mean().unstack("animal")
        edges = np.arange(x0, 12 + h1 + 0.01, BIN_H)
        zts = [int(e % 24) for e in edges[:-1]]
        tops = []
        for key, tab, label in (("baseline", base, "Baseline"), ("sd4h", sdp, "After 4-h sleep deprivation")):
            tab = tab.reindex(zts)
            mu, se = tab.mean(axis=1).values, (tab.std(axis=1, ddof=1) / np.sqrt(tab.notna().sum(axis=1))).values
            ax.stairs(mu + se, edges, baseline=mu - se, fill=True, color=F.COL[key], alpha=0.18, lw=0, zorder=2)
            ax.stairs(mu, edges, baseline=None, color=F.COL[key], lw=2, zorder=3, label=f"{label} (n = {tab.shape[1]})")
            tops.append(mu + se)
        for i, z in enumerate(zts):
            c = f"{name} ZT{z:02d}-{z + BIN_H:02d}"
            if c in t.index and t.loc[c, "significant"]:
                q = t.loc[c, "q_fdr"]
                ax.text(edges[i] + BIN_H / 2, np.nanmax([tp[i] for tp in tops]), "***" if q < 0.001 else "**" if q < 0.01 else "*",
                        ha="center", va="bottom", fontsize=13, color=F.INK, fontweight="bold")
        ax.set_xlim(x0, 12 + h1)
        ticks = np.arange(x0, 12 + h1 + 0.1, BIN_H if h1 - h0 <= 12 else 2 * BIN_H)   # on bin edges
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"ZT{24 if tk == 12 + h1 else int(tk % 24)}" for tk in ticks])
        ax.set_title("First 12 h after sleep deprivation" if h0 == 0 else "The following 24 h", loc="left", fontsize=12,
                     color=F.INK, fontweight="semibold", pad=10)
    top = max(ax.get_ylim()[1] for ax in axs) * 1.08
    for ax in axs:
        ax.set_ylim(0, top)
        ax.grid(axis="y", color=F.GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(F.GRID)
        ax.tick_params(length=0, pad=6, colors=F.INK2)
    axs[1].set_ylabel("Activity (changed pixels)", color=F.INK2)
    axs[1].set_xlabel("Zeitgeber time (lights on at ZT0, off at ZT12; grey = dark)", labelpad=8, color=F.INK2)
    lrt = m["lrt"]
    fig.text(L, 0.955, f"{F.PLURAL.get(species, species + 's').capitalize()}: 4-h sleep deprivation vs baseline",
             fontsize=15, fontweight="bold", color=F.INK, va="top")
    fig.text(L, 0.885, f"{BIN_H}-h bins: mean of animals ± SEM.\n"
             f"SD x bin interaction: χ²({lrt['df']:.0f}) = {lrt['chi2']:.1f}, p = {lrt['p']:.2g} (mixed model, log scale).\n"
             f"* SD differs from baseline at that ZT, FDR q < 0.05 (** < 0.01, *** < 0.001).",
             fontsize=9.5, color=F.INK2, va="top", linespacing=1.6)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(L - 0.008, 0.71), frameon=False, fontsize=10.5, handlelength=1.8,
               labelspacing=0.8)
    if save:
        out = CFG.SESSIONS_CSV.parent / "figures" / f"sd4h_vs_baseline_{species}_bins{BIN_H}h"
        out.parent.mkdir(exist_ok=True)
        fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
        fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight", facecolor="white")
    return fig
