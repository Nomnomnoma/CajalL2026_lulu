# Cockroach baseline – pixel-change activity

Measures animal activity in overhead videos from frame-to-frame pixel change inside one hand-drawn polygon per animal.

## Notebooks, in order

| # | Notebook | What it does | Code |
|---|---|---|---|
| 1 | **`01_pipeline.ipynb`** — start here | one recording from its videos to the activity files: the inputs (first of all its row in `sessions.csv`), then annotate → measure → export, with a check after every step and recipes for redoing one part (floor width, times, cutoff) | `src/extraction/` |
| 2 | `02_posture.ipynb` (optional, millipedes) | trains the curl classifier for one data set (one model per data set, fitted to it) and scores every 10 s whether each animal is curled; registered in `sessions.csv` (`curl_project`) and added to the export. Needs its own environment (`posture/requirements.txt`, Python 3.11) | `posture/` |
| 3 | `03_calibration.ipynb` (optional) | for a new camera setup or species: chooses the movement cutoffs (`diff_threshold`, `min_px`, `head_px` in `sessions.csv`) from short clips you label blind | `calibration/` |
| 4 | **`04_results.ipynb`** | the results of one species from the exported files: actograms, light / dark summary, day-to-day variability, rhythm (periodograms, autocorrelation, cosinor), statistics (mixed models), raw signal. Millipedes: % of time with head movement (325 px rule) and % curled; cockroaches: `changed_px` only | `src/plotting/` |
| 5 | `05_sd_stats.ipynb` | 4-h sleep deprivation vs baseline, in 2-h bins: mixed model, per-bin contrasts with FDR | `src/plotting/` |

Posture and calibration write what they make (projects, clips, labels) into the recording's data folder, not into the
repository. The older exploratory notebooks (actogram, pixel_change, compare_animals, daily_movement, awake_states)
were removed; they are kept in git under the tag `pre-cleanup` (`git show pre-cleanup:pixel_change.ipynb > old.ipynb`).

## Code

- **`src/extraction/`**: from videos to the activity files. `annotate.py` (polygons, saved to `analysis/rois.json`),
  `measure.py` (pixel change per animal over time), `export.py` (one file per animal and recording in `EXPORT_DIR`,
  outside the video folders, with the movement classes `movement_rule`, for millipedes the posture `posture` /
  `posture_prob` and, baseline only, `movement_model`), `config.py` (settings, **including `ROOT`, the folder that
  holds all recordings**), and their helpers (`camera`, `video_io`, `lights`, `exclusions`, `states`,
  `movement_classes`, `posture`, `head_features`, `pipeline`).
- **`src/plotting/`**: reads only the exported files. `results.py`, `actogram.py`, `summary.py` (interactive day /
  night summary), `recordings.py`, `sd_stats.py`, `sd_figure.py`, `sd_first_hour.py`.
- **`calibration/`**: the code of notebook 3, and the labelled clips (videos, answer keys, labels) the current cutoffs
  were chosen from (`calibration/threshold_clips/`, `calibration/detailed_check/`; see `calibration/README.md`).
- **`posture/`**: the code of notebook 2.

## Tables

- `animals.csv`: which polygon is which real animal (see below)
- `sessions.csv`: one row per recording folder: species, recording type (`baseline`, `threshold`, `detailed`, `cajal`, `sd4h`), animal, its folder under `ROOT`, the file patterns of its top / bottom videos (empty = no such camera), its own diff threshold, movement rule (`min_px`, `head_px`), curl project and notes. A new recording folder only needs a row here (and its animals in `animals.csv`). Recordings with an animal are named `<recording>_<animal>` (`detailed_3`, `cajal_4`), e.g. `python src/extraction/annotate.py --rec cockroach cajal_4`.
- `clock_corrections.csv`: videos whose recorder clock was wrong (e.g. started from a laptop in another timezone): folder, video name (without .avi), `shift_s` added to the file-name time and to every Timers.txt timestamp, note. The raw files stay untouched; after adding a row run `python src/extraction/measure.py --rec <species> <recording> --retime` and export again.

## Setup (Windows, Python 3.8, 64-bit)

```powershell
py -3.8 -m venv .venv        # or: & "C:\path\to\Python38\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt ipykernel
```

ffmpeg is included through the `imageio-ffmpeg` package, so you don't need to install it separately.

## Data: start from the exported files

The analysed data (`activity_data`, one file per animal and recording, 2 samples per second) is shared as a zip
next to the repository, not in it: **`activity_data_2026-12-08.zip`** (269 MB), attached to the GitHub release of
the same name. It contains every recording listed in `sessions.csv` (top camera; bottom camera and the cajal
close-ups in `bottom/`) and a `README.txt` with the columns.

1. Unzip it into any folder, so that you have `<that folder>/activity_data/`.
2. Set `ROOT` to that folder in the first cell of `04_results.ipynb` / `05_sd_stats.ipynb`.
3. Run them. Without the videos, the actograms are drawn from the exported files too.

The videos are needed only to measure again (`01_pipeline.ipynb`). After a new export, make a new dated zip, and
keep the old ones so earlier results can be reproduced.

## Run

From `01_pipeline.ipynb`, or from a terminal (the recording chosen in `src/extraction/config.py`, or `--rec <species> <recording>`;
`ROOT` from the environment variable `ACTIVITY_ROOT` if set, else `config.py`):

```powershell
.\.venv\Scripts\python.exe src\extraction\annotate.py
.\.venv\Scripts\python.exe src\extraction\measure.py
.\.venv\Scripts\python.exe src\extraction\export.py
```

## Animals

The polygons are named `animal1`, `animal2`... in drawing order, separately in each recording; `animals.csv` gives the
real animal. Edit the csv, not this table, and rerun `export.py`. It stops if a polygon is not listed or is drawn in
another box than listed.

| Millipede | Baseline | Detailed view | Threshold |
|---|---|---|---|
| iule_1 | bottom-right (animal4) | Iule1 | top-left (animal1) |
| iule_2 | bottom-left (animal3) | IuleX | - |
| iule_3 | top-left (animal1) | - | died before |
| iule_4 | top-right (animal2) | - | top-right (animal2) |
| iule_5 | - | - | bottom-right (animal3) |

| Cockroach | Baseline | Detailed view |
|---|---|---|
| blatte_1 | top-left (animal1) | Blatte1 |
| blatte_2 | top-right (animal2) | - |
| blatte_3 | bottom-right (animal4) | Blatte3 |
| blatte_4 | bottom-left (animal3) | BlatteX |

## Excluded periods

`exclusions.csv` lists periods to ignore (escapes, handling): species, recording, polygon (empty = all animals), start,
end (real clock time) and a note. They become blank when the results are read (notebook and `export.py`); the measured
files are not changed. After editing it, restart the kernel and rerun `export.py`.

## Timing

Each recording needs its `<video>_Timers.txt` next to the `.avi`: it holds one timestamp per frame. Every sample gets
the timestamp of its own frame. Frames after the end of the txt get extrapolated times; without a usable txt, times are
estimated from the filename and the frame number. Both are flagged in `time_estimated`.

To correct the times of results that were measured before this, without decoding the videos again (overwrites the
`time` column in place, for the `DATA_DIR` in `config.py`):

```powershell
.\.venv\Scripts\python.exe src\extraction\measure.py --retime
```

### Reading the output of `measure.py`

`<video>.parquet: 12.01 h in 19.6 min, measured at 960x540; 10 samples with lag off by > 0.25 s, 0 without timestamp`

- `12.01 h`: number of samples / 2 per second, not the real duration. The camera runs at about 15.0066 fps instead of
  15, so a 12.00 h recording reads about 18 s long. The saved times are not affected.
- `in 19.6 min`: computation time.
- `measured at 960x540`: frame size used (smaller if the recording was shrunk to the reference scale).
- `lag off by > 0.25 s`: each sample is compared with the one `LAG_S` (2 s) earlier; for these samples the timestamps
  give a gap under 1.75 s or over 2.25 s. The limit is `LAG_TOL_S` in `config.py`. The samples are kept, and the real
  gap is saved in the `lag_s` column.
- `without timestamp`: samples whose frame is not in the txt (`time_estimated` = True).

**Why a lag can be off:** the timestamps occasionally pause. If the timing catches up again afterwards, the frames were
probably stamped late rather than lost, and the real lag is still about 2 s. One late stamp can count twice: as the
current sample, and as the one being compared against 2 s later. If the timing does not catch up, frames were lost.

**When to worry:** a few samples out of about 86,400 per 12 h are negligible. Hundreds with an off lag suggest lost
frames; many without timestamp mean the txt is shorter than the video; check any `WARNING` line.

The recordings' videos and their `analysis/` results are not part of the repository. Share those separately. The
only videos in it are the short calibration clips in `calibration/` (about 350 MB).
