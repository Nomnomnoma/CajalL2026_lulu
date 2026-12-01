"""Detect camera moves: points in a video where the fixed scene suddenly shifts.

Every SCAN_EVERY_S seconds a small frame is compared with the segment's first frame using
edges (robust to lights on/off and IR) and phase correlation (how far the whole image shifted).
Animals are a small part of the image and barely affect either measure; a moved camera shifts
or changes everything. When a move is found, a new segment starts there and gets its own ROIs.
"""
import cv2
import numpy as np

import config as C
from video_io import iter_frames

SCAN_EVERY_S = 10          # check one frame every 10 s
SCAN_W, SCAN_H = 480, 270  # small is enough to see the whole scene shift
SHIFT_PX = 3.0             # whole-image shift (at 480 px width) that counts as a camera move
MIN_EDGE_CORR = 0.5        # edge similarity to the segment's first frame below this = camera move
PERSIST = 3                # ...for this many consecutive checks (30 s): a hand/person passing is transient,
                           # a moved camera is permanent. Baseline on the 13-14/11 videos: shift <= 1.4 px,
                           # edge corr >= 0.60 (lowest = someone shading the boxes at ~25 min).


def edges(f):
    f = cv2.GaussianBlur(f, (5, 5), 0).astype(np.float32)
    g = cv2.magnitude(cv2.Sobel(f, cv2.CV_32F, 1, 0), cv2.Sobel(f, cv2.CV_32F, 0, 1))
    return (g - g.mean()) / (g.std() + 1e-6)


def compare(ref_e, e, win):
    """(shift in px, edge correlation) of edge map e relative to the reference edge map."""
    (dx, dy), _ = cv2.phaseCorrelate(ref_e * win, e * win)
    return float(np.hypot(dx, dy)), float((ref_e * e).mean())


def scan(video, max_seconds=None):
    """Return per-check rows (t_s, shift, edge_corr) relative to the first frame, and the move times (s).
    After a move the reference is reset to the new view."""
    win = cv2.createHanningWindow((SCAN_W, SCAN_H), cv2.CV_32F)
    rows, moves, ref, run = [], [], None, []
    for i, f in iter_frames(video, fps=1 / SCAN_EVERY_S, w=SCAN_W, h=SCAN_H, max_seconds=max_seconds):
        e = edges(f)
        t = i * SCAN_EVERY_S
        if ref is None:
            ref = e
        shift, corr = compare(ref, e, win)
        rows.append((t, shift, corr))
        run = run + [t] if (shift > SHIFT_PX or corr < MIN_EDGE_CORR) else []
        if len(run) >= PERSIST:
            moves.append(run[0])        # the move happened at the first deviating check
            ref, run = e, []
    return rows, moves


def first_frame_edges(video, w=SCAN_W, h=SCAN_H):
    return edges(next(f for _, f in iter_frames(video, fps=1, w=w, h=h, max_seconds=1)))


def same_view(video_a_last_edges, video_b_first_edges):
    win = cv2.createHanningWindow((SCAN_W, SCAN_H), cv2.CV_32F)
    shift, corr = compare(video_a_last_edges, video_b_first_edges, win)
    return shift <= SHIFT_PX and corr >= MIN_EDGE_CORR, shift, corr
