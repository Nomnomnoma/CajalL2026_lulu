"""Settings for the simple pixel-change pipeline."""
from pathlib import Path

DATA_DIR = Path(r"C:\Users\i-enb\Desktop\copressed file\Cockroach baseline")
OUT_DIR = DATA_DIR / "analysis"
ROI_FILE = OUT_DIR / "rois.json"         # written by annotate.py
VIDEO_GLOB = "*_Top.avi"

SAMPLE_FPS = 2          # frames analysed per second (video is 15 fps); compared frames are 0.5 s apart
WORK_WIDTH = 960        # frames are downscaled to 960x540 grey before analysis; ROIs are in these pixels
WORK_HEIGHT = 540
BLUR_KSIZE = 3          # small blur against H.264 compression noise
DIFF_THRESHOLD = 12     # grey-level change (0-255) for a pixel to count in changed_px
LAG_S = 2.0             # each sample is compared with the one LAG_S earlier (slow movements accumulate)

# 'moving' threshold, applied in the notebook (per animal and light phase):
#   moving if mean_diff > noise_level + MOVE_K * noise_sd, with the noise estimated robustly from
#   the still samples (the mode of mean_diff and the spread below it; movement only adds to the right)
MOVE_K = 5

# Camera runs slightly faster than its nominal 15 fps. Measured on the 2026-11-13 file: the last frame
# (#648269, nominal 43218 s) shows the burned-in clock at 43199.5 s after start -> ~18 s per 12 h.
CLOCK_SCALE = 43199.5 / 43218.0
