"""Results of one species from the exported files (activity_data, written by export.py). Used by 04_results.ipynb.

    import results as R
    R.use("millipede")                  # reads the exported files once
    R.days()                            # 3. day-to-day variability (one value per animal and 24 h, ZT0-ZT24)
    R.rhythm()                          # 4. periodograms, autocorrelation, 24-h cosinor per animal and recording
    R.light_dark_stats(); R.day_stats() # 5. mixed models
    R.raw(1, "threshold", "26/11 06:00", hours=6)   # 6. raw signal of one animal

Measure (value=): "head_pct" (% of time with head movement, 325 px rule), "curled_pct" (% of the scored time curled) or
"changed_px"; None = the species' first one (export.MEASURES): head_pct for millipedes, changed_px for cockroaches.
Cockroaches only have changed_px (no movement cutoff decided, they do not curl); other measures are replaced, with a message.
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import lombscargle

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extraction"))   # config, export...

import config as C
import recordings
from export import LABELS, load_all, measure, saved

ORDER = ["baseline", "threshold", "detailed", "cajal", "sd4h"]
TYPE_COLORS = {"baseline": "#2a78d6", "detailed": "#eb6834", "threshold": "#4a3aa7", "cajal": "#1f9e6e", "sd4h": "#e34948"}     # as in summary.py
MIN_DAY_H = 18          # a 24-h day (ZT0-ZT24) counts only with at least this many valid hours
MIN_PHASE_H = 6         # a light or dark phase counts only with at least this many valid hours
BIN_MIN = 10            # rhythm: bin width (minutes); also the smoothing of the input
COVER = 0.5             # a bin needs at least this fraction of its samples
MIN_RHYTHM_DAYS = 2.5   # rhythm: recordings with less data (days) are left out
PERIODS_H = (2, 36)     # rhythm: periods tested (hours)
SMOOTH_H = 2            # rhythm: moving average drawn over the bins (hours)
N_PERM = 100            # rhythm: shuffles for the Lomb-Scargle significance line
ALPHA = 0.01            # rhythm: chi-square periodogram significance per period (Sokolove & Bushell)

TYPES = ["baseline", "threshold"]   # default types of the statistics (days() shows all types); the close-ups (detailed: 1-2 days,
                                    # another camera, rule not validated there) only when asked: types="detailed"
SPECIES, DATA, ROWS = None, None, {}
SAMPLES_PER_H = 3600 * C.SAMPLE_FPS


def use(species):
    """Read the exported files of the species once (only the columns needed)."""
    global SPECIES, DATA, ROWS
    SPECIES = species
    DATA = load_all(species, columns=list(dict.fromkeys(["changed_px"] + [m for m in ("head_pct", "curled_pct")
                                                                         if m in measure_list()])))
    DATA["origin"] = pd.Categorical(DATA["origin"], categories=[o for o in ORDER if o in set(DATA["origin"])])
    ROWS = DATA.groupby(["recording", "animal"], observed=True).indices      # rows of each animal and recording
    n = DATA.groupby(["recording", "animal"], observed=True).size()
    for rec, g in n.groupby(level=0):
        print(f"{species} {rec}: {', '.join(g.index.get_level_values(1))}")
    print("measures:", ", ".join(measure_list()))


def measure_list():
    from export import MEASURES
    return MEASURES[SPECIES]


def label(value):
    return LABELS.get(value, value)


def _types(types, default=None):
    """types: None = default (None: all types present), or a name / list ("baseline", "threshold", "detailed")."""
    have = list(DATA["origin"].cat.categories)
    if types is None:
        return [t for t in (default or have) if t in have]
    types = [types] if isinstance(types, str) else list(types)
    bad = [t for t in types if t not in have]
    if bad:
        raise ValueError(f"no recordings of type {bad}; available: {have}")
    return types


# ------------------------------------------------------------------ tables: per 24 h and per phase

def per_day(value=None):
    """One row per animal, recording and cycle (ZT0-ZT24): mean of the measure and valid hours.
    Days with fewer than MIN_DAY_H valid hours are dropped; day = the cycle (ZT0-ZT24 period) of the recording: 1 = the one
    in which it started (usually incomplete, so dropped), a gap in the days = a dropped day."""
    value = measure(SPECIES, value)
    g = DATA.groupby(["origin", "recording", "animal", "cycle"], observed=True)[value]
    t = pd.DataFrame({"value": g.mean(), "hours": g.count() / SAMPLES_PER_H}).reset_index()
    t = t[t["hours"] >= MIN_DAY_H].copy()
    t["day"] = t["cycle"].astype(int)
    return t


def per_phase(value=None):
    """One row per animal, recording, cycle and phase (light / dark): mean of the measure and valid hours (>= MIN_PHASE_H)."""
    value = measure(SPECIES, value)
    g = DATA.groupby(["origin", "recording", "animal", "cycle", "phase"], observed=True)[value]
    t = pd.DataFrame({"value": g.mean(), "hours": g.count() / SAMPLES_PER_H}).reset_index()
    return t[t["hours"] >= MIN_PHASE_H].copy()


# ------------------------------------------------------------------ 3. day-to-day variability

def days(value=None, types=None):
    """Day-to-day variability: one dot per animal and 24-h day (ZT0-ZT24, >= MIN_DAY_H valid hours), the days of an animal
    joined from left to right (earliest first), dash = its mean. Recording types (datasets) side by side per animal.
    value: the measure (millipedes: "head_pct" or "changed_px"; cockroaches: changed_px only).
    types: None = all types present, or a name / list ("baseline", "threshold", "detailed").
    Returns the table per animal and type: days, mean, SD, CV (%) over its days; and prints the between-animal CV."""
    value = measure(SPECIES, value)
    t = per_day(value)
    kinds = [o for o in _types(types) if o in set(t["origin"])]
    t = t[t["origin"].isin(kinds)]
    animals = sorted(t["animal"].unique(), key=lambda a: int(a.split("_")[1]) if a.split("_")[1].isdigit() else 99)
    width = 0.8 / len(kinds)                      # each type gets its own slot inside the animal's place
    fig, ax = plt.subplots(figsize=(min(14, max(9, 0.4 * len(animals) * len(kinds))), 4.4))
    rows = []
    for i, a in enumerate(animals):
        for k, o in enumerate(kinds):
            y = t[(t["animal"] == a) & (t["origin"] == o)].sort_values("day")
            if y.empty:
                continue
            c = TYPE_COLORS.get(o, "grey")
            x0 = i - 0.4 + width * (k + 0.5)
            xs = x0 + (np.linspace(-0.3, 0.3, len(y)) * width if len(y) > 1 else np.zeros(1))
            ax.plot(xs, y["value"], "-o", color=c, ms=6, lw=1, alpha=0.85, zorder=3)
            m, sd = y["value"].mean(), y["value"].std()
            ax.plot([x0 - 0.4 * width, x0 + 0.4 * width], [m, m], color=c, lw=3, zorder=4)
            rows.append(dict(type=o, recording=y["recording"].iloc[0], animal=a, days=len(y), mean=m, sd=sd,
                             cv_pct=100 * sd / m if m else np.nan))
    ax.set_xticks(range(len(animals))); ax.set_xticklabels(animals)
    ax.set_ylim(bottom=0)
    ax.set(ylabel=label(value),
           title=f"{SPECIES}: {label(value)} per 24 h\none dot per day (ZT0-ZT24, >= {MIN_DAY_H} h valid), "
                 f"days joined left to right; dash = mean")
    ax.title.set_fontsize(10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[plt.Line2D([], [], color=TYPE_COLORS.get(o, "grey"), marker="o", label=o) for o in kinds],
              fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    plt.show()
    res = pd.DataFrame(rows)
    for o, g in res.groupby("type", sort=False):
        between = 100 * g["mean"].std() / g["mean"].mean() if len(g) > 1 else np.nan
        print(f"{o}: day-to-day CV within an animal = {g['cv_pct'].mean():.0f} % (mean over {len(g)} animals); "
              f"between the animal means = {between:.0f} %")
    return res.round(2)


# ------------------------------------------------------------------ 4. rhythm

def binned_series(rec, animal, value):
    """Regular BIN_MIN-min series on real time (NaN where too little data), plus zt (hours) of each bin centre and dark flag."""
    d = DATA.iloc[ROWS[rec, animal]].set_index("time")
    r = d[value].resample(f"{BIN_MIN}min")
    s = r.mean().where(r.count() >= COVER * BIN_MIN * 60 * C.SAMPLE_FPS)
    zt = (d["zt"] / pd.Timedelta("1h")).resample(f"{BIN_MIN}min").first() + 0  # first sample of the bin
    zt = (zt + BIN_MIN / 120) % 24
    dark = (d["phase"] == "dark").resample(f"{BIN_MIN}min").mean() > 0.5
    return s, zt.reindex(s.index), dark.reindex(s.index).fillna(False)


def lomb_scargle(s, periods):
    """Normalised Lomb-Scargle power at the periods (hours); significance line = 95th percentile of the highest peak
    of N_PERM shuffled series (shuffling keeps the values but destroys any rhythm)."""
    ok = s.notna().values
    t = ((s.index - s.index[0]) / pd.Timedelta("1h")).values[ok]
    y = s.values[ok].astype(float)
    y = y - y.mean()
    w = 2 * np.pi / periods
    p = lombscargle(t, y, w, normalize=True)
    rng = np.random.default_rng(0)
    peaks = [lombscargle(t, rng.permutation(y), w, normalize=True).max() for _ in range(N_PERM)]
    return p, np.quantile(peaks, 0.95)


def chi_square(s, bins):
    """Chi-square periodogram (Sokolove & Bushell 1978) for periods of `bins` bins; NaN bins left out.
    Returns Qp and its significance line (chi2 at 1 - ALPHA, P - 1 degrees of freedom)."""
    v = s.values.astype(float)
    ok = ~np.isnan(v)
    x, idx = v[ok], np.flatnonzero(ok)
    m, ss = x.mean(), ((x - v[ok].mean()) ** 2).sum()
    q, line = [], []
    for P in bins:
        h = idx % P
        n_h = np.bincount(h, minlength=P)
        sum_h = np.bincount(h, weights=x, minlength=P)
        use = n_h > 0
        mh = sum_h[use] / n_h[use]
        q.append(len(x) * (n_h[use] * (mh - m) ** 2).sum() / ss)
        line.append(stats.chi2.ppf(1 - ALPHA, P - 1))
    return np.array(q), np.array(line)


def autocorr(s, max_lag):
    return np.array([s.autocorr(k) for k in range(max_lag + 1)])


def cosinor(s, zt):
    """24-h cosinor: value = mesor + amplitude * cos(2 pi (zt - acrophase) / 24). Returns mesor, amplitude,
    acrophase (ZT hours of the peak), R2 and p (F test against a flat line; optimistic, the bins are not independent)."""
    ok = s.notna().values & zt.notna().values
    y, t = s.values[ok].astype(float), zt.values[ok].astype(float)
    w = 2 * np.pi * t / 24
    X = np.c_[np.ones_like(t), np.cos(w), np.sin(w)]
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    fit = X @ b
    ss_res, ss_tot = ((y - fit) ** 2).sum(), ((y - y.mean()) ** 2).sum()
    f = ((ss_tot - ss_res) / 2) / (ss_res / (len(y) - 3))
    return dict(mesor=b[0], amplitude=np.hypot(b[1], b[2]), acrophase_zt=(np.degrees(np.arctan2(b[2], b[1])) / 15) % 24,
                r2=1 - ss_res / ss_tot, p=stats.f.sf(f, 2, len(y) - 3))


def rhythm(value=None, types=None):
    """Per animal and recording (at least MIN_RHYTHM_DAYS days of data): one row of four panels,
    1 the BIN_MIN-min bins (grey) and their SMOOTH_H-h moving average (black), grey background = lights off;
    2 Lomb-Scargle periodogram (dashed: 95 % of the highest peak of shuffled data);
    3 chi-square periodogram (dashed: p = ALPHA per period); 4 autocorrelation (peak near 24 h = rhythmicity index).
    Returns the table: periods of the highest peaks, rhythmicity index, 24-h cosinor (amplitude, acrophase = ZT of the peak)."""
    value = measure(SPECIES, value)
    lo, hi = PERIODS_H
    bins = np.arange(int(lo * 60 / BIN_MIN), int(hi * 60 / BIN_MIN) + 1)
    periods = bins * BIN_MIN / 60
    pairs = DATA[DATA["origin"].isin(_types(types))].groupby(["origin", "recording", "animal"], observed=True).size().index
    rows, todo = [], []
    for o, rec, a in pairs:
        s, zt, dark = binned_series(rec, a, value)
        n_days = s.notna().sum() * BIN_MIN / 1440
        if n_days < MIN_RHYTHM_DAYS:
            print(f"{a} {rec}: {n_days:.1f} days of {value}, rhythm needs {MIN_RHYTHM_DAYS}; left out")
            continue
        todo.append((o, rec, a, s, zt, dark, n_days))
    if not todo:
        return pd.DataFrame()
    fig, axs = plt.subplots(len(todo), 4, figsize=(17, 2.3 * len(todo)), squeeze=False,
                            gridspec_kw={"width_ratios": [2.6, 1, 1, 1]})
    for ax, (o, rec, a, s, zt, dark, n_days) in zip(axs, todo):
        h = ((s.index - s.index[0]) / pd.Timedelta("1h")).values
        edge = np.flatnonzero(np.diff(np.r_[0, dark.values.astype(int), 0]))
        for st, en in zip(edge[::2], edge[1::2]):
            ax[0].axvspan(h[st], h[min(en, len(h) - 1)], color="0.9", lw=0)
        ax[0].plot(h, s.values, color="0.65", lw=0.6)
        ax[0].plot(h, s.rolling(int(SMOOTH_H * 60 / BIN_MIN), center=True, min_periods=1).mean().where(s.notna()).values, "k", lw=1.2)
        ax[0].set(xlim=(0, h[-1]), ylabel=f"{a}\n{rec}")
        ax[0].set_xticks(np.arange(0, h[-1] + 1, 24))
        ls, ls_line = lomb_scargle(s, periods)
        q, q_line = chi_square(s, bins)
        acf = autocorr(s, bins[-1])
        lag_h = np.arange(len(acf)) * BIN_MIN / 60
        win = (lag_h >= 18) & (lag_h <= 30)
        k = np.nanargmax(np.where(win, acf, -np.inf))
        for axx, y, line, name in ((ax[1], ls, ls_line, "Lomb-Scargle power"), (ax[2], q, q_line, "chi-square Qp")):
            axx.plot(periods, y, "k", lw=1)
            axx.plot(periods, np.broadcast_to(line, periods.shape), "--", color="C3", lw=0.8)
            axx.axvline(24, color="C0", lw=0.6)
            axx.set_xticks([4, 8, 12, 16, 20, 24, 28, 32, 36])
            axx.tick_params(labelsize=7)
        ax[3].plot(lag_h, acf, "k", lw=1); ax[3].axhline(0, color="0.6", lw=0.5); ax[3].axvline(24, color="C0", lw=0.6)
        ax[3].plot(lag_h[k], acf[k], "o", color="C3", ms=4)
        ax[3].set_xticks([0, 6, 12, 18, 24, 30, 36]); ax[3].tick_params(labelsize=7)
        sig = q > q_line
        best_q = periods[np.argmax(np.where(sig, q - q_line, -np.inf))] if sig.any() else np.nan
        c = cosinor(s, zt)
        rows.append(dict(type=o, recording=rec, animal=a, days=round(n_days, 1),
                         ls_peak_h=periods[np.argmax(ls)], ls_significant=bool(ls.max() > ls_line),
                         chi2_peak_h=best_q, rhythmicity_index=round(acf[k], 3), acf_peak_h=lag_h[k],
                         **{f"cos_{k_}": v for k_, v in c.items()}))
    for j, t_ in enumerate([f"{label(value)}: {BIN_MIN}-min bins, {SMOOTH_H}-h average (hours from start; grey = dark)",
                            "Lomb-Scargle (period, h)", f"chi-square (period, h); p = {ALPHA}", "autocorrelation (lag, h)"]):
        axs[0, j].set_title(t_, fontsize=9)
    fig.tight_layout()
    plt.show()
    res = pd.DataFrame(rows)
    return res.round({"ls_peak_h": 2, "chi2_peak_h": 2, "acf_peak_h": 2, "cos_mesor": 2, "cos_amplitude": 2,
                      "cos_acrophase_zt": 2, "cos_r2": 3, "cos_p": 4})


# ------------------------------------------------------------------ 5. statistics

def _mixed(formula, d, name):
    """Linear mixed model with a random intercept per animal. Returns the fitted model (None if fewer than 2 animals)."""
    import statsmodels.formula.api as smf
    if d["animal"].nunique() < 2:
        print(f"{name}: fewer than 2 animals, no model")
        return None
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = smf.mixedlm(formula, d, groups=d["animal"]).fit(reml=True)
    notes = sorted({str(x.message).split(".")[0] for x in w})
    if notes:
        print(f"  note ({name}): " + "; ".join(notes) + " -> few animals; read the random-effect part with care")
    return m


def _fixed(m, terms=None):
    t = pd.DataFrame({"estimate": m.fe_params, "ci_low": m.conf_int().loc[m.fe_params.index, 0],
                      "ci_high": m.conf_int().loc[m.fe_params.index, 1], "p": m.pvalues[m.fe_params.index]})
    return (t if terms is None else t.loc[[i for i in t.index if any(s in i for s in terms)]]).round(4)


def light_dark_stats(value=None, types=None):
    """Q1: per recording type, is the measure higher in the dark than in the light phase of the same cycle?
       value ~ phase + (1 | animal); one row per animal x cycle x phase (>= MIN_PHASE_H valid hours).
       'phase[T.dark]' = dark - light, averaged over animals, with 95 % CI and p.
    Q2: does the light / dark difference differ between recording types? value ~ phase * type + (1 | animal)
       (animals seen in several types, e.g. iule_1 in baseline and threshold, keep one intercept).
    Also prints per animal: light and dark means over its cycles, dark - light, and in how many cycles dark > light."""
    value = measure(SPECIES, value)
    t = per_phase(value)
    t = t[t["origin"].isin(_types(types, TYPES))].copy()
    t["phase"] = pd.Categorical(t["phase"].astype(str), categories=["light", "dark"])
    w = t.pivot_table(index=["origin", "recording", "animal", "cycle"], columns="phase", values="value", observed=True).dropna()
    per = w.groupby(["origin", "recording", "animal"], observed=True).agg(
        cycles=("light", "size"), light=("light", "mean"), dark=("dark", "mean"))
    per["dark_minus_light"] = per["dark"] - per["light"]
    per["cycles_dark_higher"] = (w["dark"] > w["light"]).groupby(["origin", "recording", "animal"], observed=True).sum()
    print(f"{SPECIES}, {label(value)}: per animal (complete cycles with both phases >= {MIN_PHASE_H} h)")
    print(per.round(2).to_string(), "\n")
    out = {}
    for o in [x for x in _types(types, TYPES) if x in set(t["origin"])]:
        d = t[t["origin"] == o]
        m = _mixed("value ~ phase", d, o)
        if m is not None:
            out[o] = _fixed(m, ["phase"])
            print(f"Q1 {o}: dark - light ({d['animal'].nunique()} animals, {len(d)} phases)")
            print(out[o].to_string(), "\n")
    kinds = [x for x in _types(types, TYPES) if x in set(t["origin"])]
    if len(kinds) > 1:
        d = t[t["origin"].isin(kinds)].copy()
        d["type"] = pd.Categorical(d["origin"].astype(str), categories=kinds)
        m = _mixed("value ~ phase * type", d, "types")
        if m is not None:
            out["interaction"] = _fixed(m, [":"])
            print(f"Q2: does dark - light differ from {kinds[0]}? (interaction terms; {d['animal'].nunique()} animals)")
            print(out["interaction"].to_string(), "\n")
    return per.round(2), out


def day_stats(value=None, types=None):
    """Per recording type, on the 24-h days of per_day():
    Q3 drift: does the measure change steadily over the days? value ~ day + (1 | animal); 'day' = change per day.
    Q4 individuality: ICC = between-animal variance / (between + within) from value ~ 1 + (1 | animal):
       near 1 = stable differences between animals, near 0 = days vary as much within an animal as between animals."""
    value = measure(SPECIES, value)
    t = per_day(value)
    rows = []
    for o in [x for x in _types(types, TYPES) if x in set(t["origin"])]:
        d = t[t["origin"] == o].copy()
        d["day0"] = d["day"] - d["day"].min()                       # 0 = first kept day of that type
        m = _mixed("value ~ day0", d, f"{o} drift")
        m0 = _mixed("value ~ 1", d, f"{o} ICC")
        if m is None or m0 is None:
            continue
        va, vr = float(m0.cov_re.iloc[0, 0]), float(m0.scale)
        ci = m.conf_int().loc["day0"]
        rows.append(dict(type=o, animals=d["animal"].nunique(), days=len(d), mean=d["value"].mean(),
                         drift_per_day=m.fe_params["day0"], drift_ci_low=ci[0], drift_ci_high=ci[1], drift_p=m.pvalues["day0"],
                         sd_between_animals=np.sqrt(va), sd_within_animal=np.sqrt(vr), icc=va / (va + vr)))
    res = pd.DataFrame(rows)
    print(f"{SPECIES}, {label(value)}: days with >= {MIN_DAY_H} valid hours")
    return res.round(4)


# ------------------------------------------------------------------ 6. raw view

MOVE_COL = {"head": "#1f5bb5", "small": "#8ec3ee", "still": "#eeeeee"}
PCOL = {"curled": "#9b1c31", "intermediate": "#ee7d32", "uncurled": "#f4cf45"}


def _band(ax, t, lab, colors):
    """Coloured runs of the labels lab at times t, over the whole height of ax."""
    v = np.asarray(lab.astype(object).where(lab.notna(), None))
    st = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    en = np.r_[st[1:], len(v)]
    for s_, e_ in zip(st, en):
        if v[s_] in colors:
            ax.axvspan(t[s_], t[min(e_, len(t) - 1)], color=colors[v[s_]], lw=0)
    ax.set_yticks([])


def raw(number, recording, start=None, hours=6):
    """Raw changed_px (2 per second) of one animal in a time window. start: "26/11 06:00" (day/month hour:minute) or None
    (start of the recording). Below it: the rule's classes (head / small / still; millipedes only) and the posture
    (millipedes). Grey = lights off; gaps = no data or excluded (exclusions.csv)."""
    animal = recordings.animal_name(SPECIES, number)
    d = saved(SPECIES, recording, animal, ["changed_px", "phase"])
    if d is None:
        raise ValueError(f"{animal} {recording}: no exported file")
    for k in (["movement_rule", "posture"] if SPECIES == "millipede" else []):   # cockroaches: pixel change only
        x = saved(SPECIES, recording, animal, [k])
        if x is not None:
            d[k] = x[k].values
    first, last = d["time"].iloc[0], d["time"].iloc[-1]
    t0 = first if start is None else pd.to_datetime(f"{first.year}/{start}", format="%Y/%d/%m %H:%M")
    d = d[(d["time"] >= t0) & (d["time"] < t0 + pd.Timedelta(hours=hours))]
    if d.empty:
        raise ValueError(f"no data from {t0:%d/%m %H:%M} for {hours} h; {animal} {recording} runs {first:%d/%m %H:%M} - {last:%d/%m %H:%M}")
    t = d["time"].values
    bands = [k for k in ("movement_rule", "posture") if k in d]
    fig, axs = plt.subplots(1 + len(bands), 1, figsize=(15, 3.8 + 0.35 * len(bands)), sharex=True, squeeze=False,
                            gridspec_kw={"height_ratios": [1] + [0.07] * len(bands), "hspace": 0.08})
    ax = axs[0, 0]
    dark = (d["phase"] == "dark").values
    e = np.flatnonzero(np.diff(np.r_[0, dark.astype(int), 0]))
    for s_, e_ in zip(e[::2], e[1::2]):
        ax.axvspan(t[s_], t[min(e_, len(t) - 1)], color="0.9", lw=0, zorder=0)
    y = d["changed_px"].values.astype(float)
    y[np.r_[False, np.diff(t) > np.timedelta64(2, "s")]] = np.nan          # no line across gaps
    ax.plot(t, y, color="k", lw=0.5, zorder=2, label="changed_px")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylim(0, max(np.nanmax(y) * 1.5 if np.isfinite(y).any() else 0, 1000))
    if SPECIES == "millipede":
        ax.axhline(C.MIN_CHANGED_PX, ls="--", lw=0.7, color="C1", label=f"moving ({C.MIN_CHANGED_PX} px for 3 s)")
        ax.axhline(325, ls="--", lw=0.7, color="C3", label="head (peak 325 px)")
    handles = ax.get_legend_handles_labels()[0]
    for b, k in zip(axs[1:, 0], bands):
        cols = MOVE_COL if k == "movement_rule" else PCOL
        _band(b, t, d[k], cols)
        b.set_ylabel("rule" if k == "movement_rule" else "posture", rotation=0, ha="right", va="center", fontsize=8)
        handles += [plt.Rectangle((0, 0), 1, 1, color=c, label=f"{'rule' if k == 'movement_rule' else 'posture'}: {n}")
                    for n, c in cols.items()]
    ax.set(ylabel="changed_px (linear to 10, then log)", xlim=(t0, t0 + pd.Timedelta(hours=hours)),
           title=f"{animal}, {SPECIES} {recording}: {t0:%d/%m %H:%M} + {hours} h (grey = lights off; gaps = no data / excluded)")
    fig.legend(handles=handles, fontsize=7, ncol=min(len(handles), 9), loc="upper center", bbox_to_anchor=(0.5, 0.02), frameon=False)
    axs[-1, 0].xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%d/%m %H:%M"))
    plt.show()
