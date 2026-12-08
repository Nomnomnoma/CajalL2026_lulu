"""Settings for the simple pixel-change pipeline."""
import csv
import json
import os
import statistics
from pathlib import Path

# Which recording to work on: edit only these four lines
SPECIES = "millipede"      # "millipede" or "cockroach"
RECORDING = "sd4h"     # "baseline", "threshold", "detailed" (close-ups, top + bottom camera), "cajal" (close-up bottom camera, Dec) or "sd4h" (4-h sleep deprivation, Dec)
ANIMAL = "4"               # detailed / cajal only: which animal (column animal of sessions.csv: "1", "3", "X"...)
VIEW = "top"               # "top" or "bottom" (camera under the box); a recording with only one camera (cajal) takes that one

# The folder that holds all the recordings. 01_pipeline.ipynb sets it through the environment variable ACTIVITY_ROOT
# (also for the scripts it runs); without it, this default. Change the default to your own path.
ROOT = Path(os.environ.get("ACTIVITY_ROOT") or r"C:\Users\i-enb\Desktop\copressed file")
EXPORT_DIR = ROOT / "activity_data"                         # written by export.py

# Every recording folder is one row of sessions.csv (next to README.md): species, recording type, animal, its folder
# under ROOT, which video files are the top / bottom camera (empty = no such camera), its own diff threshold (empty =
# the default) and notes. A new folder = a new row there; nothing to change in the code. A recording with an animal is
# called <recording>_<animal> everywhere else (detailed_3, cajal_4: animals.csv, exports, --rec); the others baseline...
SESSIONS_CSV = Path(__file__).resolve().parents[2] / "sessions.csv"
# Columns separated by ";" so that Excel with French settings opens it in columns (and saves it back with ";");
# a file with "," is read as well.
# The same for animals.csv, exclusions.csv and clock_corrections.csv (read them with csv_sep).


def csv_sep(path):
    """Column separator of one of the project's csv files: ";" (as Excel with French settings saves them) or ","."""
    with open(path, encoding="utf-8-sig") as f:
        head = f.readline()
    return ";" if head.count(";") > head.count(",") else ","


with open(SESSIONS_CSV, newline="", encoding="utf-8-sig") as _f:
    _text = _f.read()
_rows = csv.DictReader(_text.splitlines(), delimiter=csv_sep(SESSIONS_CSV))
SESSIONS = {(r["species"], f"{r['recording']}_{r['animal']}" if r["animal"].strip() else r["recording"]): r
            for r in ({k.strip(";"): (v or "").strip(";") for k, v in r.items() if k} for r in _rows) if r["species"]}
FOLDERS = {k: r["folder"] for k, r in SESSIONS.items()}


def folder(species, recording):
    """Video folder of one recording ("baseline", "threshold", "detailed_1", "cajal_4"...)."""
    if (species, recording) not in FOLDERS:
        raise ValueError(f"no folder for {species} / {recording}; add it to {SESSIONS_CSV.name} or choose from "
                         f"{sorted(r for s, r in FOLDERS if s == species)}")
    return ROOT / FOLDERS[species, recording]


def main_view(species, recording):
    """The camera the plots use for a recording: top where there is one, else bottom (cajal)."""
    return "top" if SESSIONS[species, recording]["top_glob"].strip() else "bottom"


def video_glob(species, recording, view):
    """File pattern of the top / bottom videos of a recording (sessions.csv); error if it has no such camera."""
    folder(species, recording)
    g = SESSIONS[species, recording][f"{view}_glob"].strip()
    if not g:
        raise ValueError(f"{species} {recording} has no {view} videos (column {view}_glob in {SESSIONS_CSV.name})")
    return g


# Folders and files of the chosen recording and view. Bottom videos get their own ROI file and results:
#   analysis/rois_bottom.json, analysis/pixel_change_bottom/ (top: rois.json, pixel_change/).
# Instead of editing the lines above, scripts can be pointed elsewhere with use(), e.g. from the command line
#   python annotate.py --rec millipede detailed_1 --view bottom
#   python annotate.py --rec cockroach cajal_4


def use(species=None, recording=None, view=None):
    """Point the settings below at another recording ("baseline", "detailed_1", "cajal_4"...) and/or view."""
    global SPECIES, RECORDING, ANIMAL, VIEW, RECORDING_KEY, DATA_DIR, OUT_DIR, ROI_FILE, PC_DIR, VIDEO_GLOB
    SPECIES, VIEW = species or SPECIES, view or VIEW
    if recording:                       # "baseline", or "<recording>_<animal>" such as "cajal_4"
        RECORDING, ANIMAL = (recording, ANIMAL) if (SPECIES, recording) in SESSIONS or "_" not in recording \
            else recording.split("_", 1)
    if VIEW not in ("top", "bottom"):
        raise ValueError(f"VIEW must be 'top' or 'bottom', not {VIEW!r}")
    RECORDING_KEY = RECORDING if (SPECIES, RECORDING) in SESSIONS else f"{RECORDING}_{ANIMAL}"
    DATA_DIR = folder(SPECIES, RECORDING_KEY)
    if not view and not SESSIONS[SPECIES, RECORDING_KEY][f"{VIEW}_glob"].strip():   # view not asked: the only camera there
        VIEW = "bottom" if VIEW == "top" else "top"
    VIDEO_GLOB = video_glob(SPECIES, RECORDING_KEY, VIEW)     # (Windows: case does not matter)
    OUT_DIR = DATA_DIR / "analysis"
    tag = "" if VIEW == "top" else "_bottom"
    ROI_FILE = OUT_DIR / f"rois{tag}.json"           # written by annotate.py
    PC_DIR = OUT_DIR / f"pixel_change{tag}"          # written by measure.py


use()

SAMPLE_FPS = 2          # frames analysed per second (video is 15 fps); compared frames are 0.5 s apart
WORK_WIDTH = 960        # frames are downscaled to 960x540 grey before analysis; ROIs are in these pixels
WORK_HEIGHT = 540
BLUR_KSIZE = 3          # small blur against H.264 compression noise
DIFF_THRESHOLD = 12     # grey-level change (0-255) for a pixel to count in changed_px
# Own cutoff for a recording whose camera gives much more contrast than the baseline (the close-up detailed views:
# ~1.5-3x the grey-level contrast, so legs and body highlights cross 12 easily). Empty = DIFF_THRESHOLD everywhere.
# Changing it needs measure.py --force for that recording, then export.py.
# "light/dark" (e.g. 24/12) = another cutoff in the scheduled dark phase: the infrared night image of the bottom close-up
# camera has ~half the grey-level contrast of the day image (cajal_1: ROI grey sd 15.5 vs 31.2), so the same movement
# changes the grey levels about half as much; measure.py then picks the cutoff of each sample by LIGHT_SCHEDULE.
DIFF_THRESHOLD_BY = {k: tuple(int(x) for x in (r["diff_threshold"].split("/") * 2)[:2])
                     for k, r in SESSIONS.items() if r["diff_threshold"].strip()}   # column diff_threshold of sessions.csv


def diff_threshold(species=None, recording=None, phase="light"):
    """Cutoff (grey levels) for changed_px in one recording (default: the one chosen above) and light phase."""
    cut = DIFF_THRESHOLD_BY.get((species or SPECIES, recording or RECORDING_KEY), (DIFF_THRESHOLD, DIFF_THRESHOLD))
    return cut[phase == "dark"]
LAG_S = 2.0             # each sample is compared with the one LAG_S earlier (slow movements accumulate)

# 'moving' threshold, applied in the notebook (per animal and light phase):
#   moving if mean_diff > noise_level + MOVE_K * noise_sd, with the noise estimated robustly from
#   the still samples (the mode of mean_diff and the spread below it; movement only adds to the right)
MOVE_K = 5
# ...and at least MIN_CHANGED_PX changed pixels (at the reference scale below), sustained for MIN_MOVE_S.
# MIN_MOVE_S must exceed LAG_S: one quick shift already looks like LAG_S of movement.
MIN_CHANGED_PX = 100    # N; 0 = no size rule. Chosen from 12 labelled baseline clips (2 'no' at ~50 px, 'yes' from ~100 px)
MIN_MOVE_S = 3.0        # 0 = no duration rule
MAX_DIP_S = 0.5         # a dip below the criteria up to this long does not interrupt a movement (0 = no tolerance)
HEAD_PX = 325           # a movement piece (<= 7 s) whose peak changed_px reaches this is head movement (src/extraction/states.py);
                        # from the labelled millipede baseline / threshold clips (calibration/threshold_clips/)
# Both are defaults: a recording can have its own in the columns min_px / head_px of sessions.csv (03_calibration.ipynb).


def rule_px(species=None, recording=None):
    """(min_px, head_px) of the movement rule for one recording: sessions.csv columns min_px / head_px, empty = defaults."""
    r = SESSIONS.get((species or SPECIES, recording or RECORDING_KEY), {})
    return tuple(int((r.get(c) or "").strip() or d) for c, d in (("min_px", MIN_CHANGED_PX), ("head_px", HEAD_PX)))


# Scale: every recording is shrunk so that the box floor is as wide as in the baseline of the same species.
def ref_floor_px(species=None):
    """Reference floor width (960-px frames): the median of the floor widths marked in that species' baseline.
    None if the baseline has no marked floor yet (mark it with: annotate.py --floor, RECORDING = "baseline")."""
    f = folder(species or SPECIES, "baseline") / "analysis" / "rois.json"
    segs = [s for v in json.loads(f.read_text()).values() for s in v] if f.exists() else []
    widths = [s["floor_width"] for s in segs if s.get("floor_width")]
    return float(statistics.median(widths)) if widths else None


# Time: each sample gets the timestamp of its own frame, from <video>_Timers.txt. Only a recording without
# a usable Timers.txt falls back to filename + frame number / 15 fps * CLOCK_SCALE (flagged time_estimated).
VIDEO_FPS = 15
CLOCK_SCALE = 43199.5 / 43218.0   # the camera really runs at ~15.0066 fps
LAG_TOL_S = 0.25                  # report samples whose real lag differs from LAG_S by more than this

# Light schedule: (valid from this date, lights on, lights off), hours; each row holds until the next one.
LIGHT_SCHEDULE = [
    ("2026-11-01", 8, 20),
    ("2026-11-17", 8, 19),        # day of the change: off at 19 already
    ("2026-11-18", 7, 19),
]
LIGHT_TOL_MIN = 5                 # the notebook warns if a switch seen in the brightness is further off than this
