"""Three states per sample from the exported changed_px (rule set on 90 hand-labelled millipede clips, see calibration/threshold_clips).

moving   changed_px >= MIN_CHANGED_PX, sustained (measure.sustained); no noise rule.
Each movement is cut into pieces of at most WIN_S (the length of the labelled clips); every piece is
  head    peak changed_px >= PEAK_PX    (label 3: the head moves; probably awake)
  small   below that                    (label 2: antennae / feet only)
Everything else is 'still'. A piece with a value > MAX_PX (not a possible movement) is 'artefact'; no data is 'none'.
Validated on millipede baseline and threshold only. Not on the detailed recordings or cockroaches.
"""
import numpy as np
import pandas as pd

import config as C
import measure as M

PEAK_PX, WIN_S, MAX_PX = C.HEAD_PX, 7.0, 10000    # PEAK_PX / MIN_CHANGED_PX: defaults; per recording C.rule_px()


def pieces(on, blocks, n):
    """[start, end) of the pieces of at most n samples; a remainder shorter than MIN_MOVE_S joins the piece before it."""
    least = int(round(C.MIN_MOVE_S * C.SAMPLE_FPS))
    edge = np.r_[True, (on[1:] != on[:-1]) | (blocks[1:] != blocks[:-1])]
    st = np.flatnonzero(edge)
    out = []
    for s, e in zip(st, np.r_[st[1:], len(on)]):
        if not on[s]:
            continue
        cut = list(range(s, e, n)) + [e]
        if len(cut) > 2 and cut[-1] - cut[-2] < least:
            del cut[-2]
        out += list(zip(cut[:-1], cut[1:]))
    return out


def classify(px, peak=PEAK_PX, min_px=None):
    """px: changed_px of one animal and recording, indexed by time (sorted). Returns (state per sample, table of pieces).
    peak / min_px: the head and moving cutoffs (default HEAD_PX / MIN_CHANGED_PX of config.py)."""
    v = px.notna()
    on = M.sustained((px >= (C.MIN_CHANGED_PX if min_px is None else min_px)).astype(float).where(v)).eq(1).values
    gap = np.r_[True, np.diff(px.index.values) > np.timedelta64(int(2200 / C.SAMPLE_FPS), "ms")]
    x, state, rows = px.values, np.where(v, "still", "none").astype(object), []
    for s, e in pieces(on, np.cumsum(gap), int(WIN_S * C.SAMPLE_FPS)):
        p = np.nanmax(x[s:e])
        k = "artefact" if p > MAX_PX else "head" if p >= peak else "small"
        state[s:e] = k
        rows.append((s, e - s, p, np.nanmedian(x[s:e]), k))
    return pd.Series(state, index=px.index), pd.DataFrame(rows, columns=["s", "n", "peak", "median", "state"])
