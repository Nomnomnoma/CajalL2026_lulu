"""Movement class of every 2 Hz sample, for plots of % of time: "head" (big: the head moves, probably awake),
"small" (antennae / legs only), "still"; NaN = no data, excluded, or not classified.

    movement_classes.rule(px)                     # any recording: the 325 px rule (src/extraction/states.py)
    movement_classes.saved(species, recording, animal)   # what export.py saved (column movement_rule in activity_data),
                                                  # indexed by time; None if not saved

The rule classifies pieces of at most 7 s, so the finest useful resolution is ~7 s; per sample the class of its piece
is repeated. moving = changed_px >= min_px (100) for 3 s; head = peak >= head_px (325), small = below.
"""
import config as C
import states


def rule(px, species=None, recording=None):
    """px: changed_px of one animal, indexed by time. Returns head / small / still / NaN per sample.
    With species and recording: that recording's cutoffs (sessions.csv min_px / head_px), else the defaults."""
    min_px, head_px = C.rule_px(species, recording) if recording else (C.MIN_CHANGED_PX, C.HEAD_PX)
    s = states.classify(px, peak=head_px, min_px=min_px)[0]
    return s.where(s.isin(["head", "small", "still"]))


def saved(species, recording, animal):
    """The saved classes (movement_rule) of every sample, indexed by time; None if not in the exported file."""
    from export import saved as read
    d = read(species, recording, animal, ["movement_rule"])
    return None if d is None else d.set_index("time")["movement_rule"].astype(object).where(lambda x: x.notna())
