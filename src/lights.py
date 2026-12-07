"""Light schedule (LIGHT_SCHEDULE in config.py) and its check against the measured brightness."""
import numpy as np
import pandas as pd

import config as C


def switches(start, end):
    """Scheduled light switches covering start..end: Series indexed by switch time, 'light' (on) / 'dark' (off)."""
    sched = sorted((pd.Timestamp(d), on, off) for d, on, off in C.LIGHT_SCHEDULE)
    out = {}
    for day in pd.date_range(pd.Timestamp(start).normalize() - pd.Timedelta("1D"),
                             pd.Timestamp(end).normalize() + pd.Timedelta("2D")):
        rows = [r for r in sched if r[0] <= day]
        if not rows:
            raise ValueError(f"LIGHT_SCHEDULE does not cover {day:%Y-%m-%d}")
        _, on, off = rows[-1]
        out[day + pd.Timedelta(hours=on)] = "light"
        out[day + pd.Timedelta(hours=off)] = "dark"
    return pd.Series(out).sort_index()


def scheduled(times):
    """For each time: scheduled phase, when that phase began (onset) and how long it lasts (hours)."""
    sw = switches(times.min(), times.max())
    k = np.searchsorted(sw.index.values, times.values, side="right") - 1
    length = np.diff(sw.index.values) / np.timedelta64(1, "h")
    return sw.values[k], sw.index[k], length[k]


def check(dark, tol_min=None):
    """Compare switches seen in the brightness (dark: 1-min True/False series, without the recording gaps)
    with the schedule. Prints one line per switch, and WARNING where they differ by more than tol_min."""
    tol = pd.Timedelta(minutes=C.LIGHT_TOL_MIN if tol_min is None else tol_min)
    step = dark.astype(int).diff().where(dark.index.to_series().diff() == pd.Timedelta("1min"))
    seen = pd.Series({t: "dark" if v == 1 else "light" for t, v in step[step.abs() == 1].items()}, dtype=object)
    sw = switches(dark.index[0], dark.index[-1])
    rows = []
    for t, what in seen.items():
        same = sw.index[(sw == what).values]
        s = same[np.argmin(np.abs(same - t))]
        rows.append((t, what, s, (t - s) / pd.Timedelta("1min")))
    found = {(s, w) for t, w, s, d in rows if abs(t - s) <= tol}
    for t, what, s, d in rows:
        print(f"lights {'on ' if what == 'light' else 'off'} seen {t:%d/%m %H:%M}, scheduled {s:%d/%m %H:%M} ({d:+.0f} min)"
              + ("" if abs(t - s) <= tol else "   <-- WARNING: does not match LIGHT_SCHEDULE"))
    for s, what in sw.items():                          # scheduled while recording, but not seen
        near = dark.loc[s - 2 * tol: s + 2 * tol]
        if len(near) >= 0.9 * (4 * tol / pd.Timedelta("1min")) and (s, what) not in found:
            print(f"WARNING: scheduled lights {'on' if what == 'light' else 'off'} at {s:%d/%m %H:%M} not seen in the brightness")


def measured(times, lum, min_gap=5.0):
    """Light / dark of each sample from the frame brightness (frame_lum), for cameras where the switch is clearly
    visible: 1-min medians, split halfway between the typical brightness of the scheduled light and dark phases.
    Falls back to the schedule if the two differ by less than min_gap grey levels (no clear switch in the picture)."""
    times = pd.DatetimeIndex(times)
    sched = scheduled(times)[0]
    lum = pd.Series(np.asarray(lum, float), index=times)
    light, dark = lum[sched == "light"].median(), lum[sched == "dark"].median()
    if not (light - dark >= min_gap):
        return sched
    m = lum.resample("1min").median().reindex(times, method="nearest")
    return np.where(m.values > (light + dark) / 2, "light", "dark")
