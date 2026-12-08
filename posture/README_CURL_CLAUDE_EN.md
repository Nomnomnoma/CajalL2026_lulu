# curl_classifier_claude: posture scoring of millipedes from long videos

`curl_classifier_claude.py` scores the posture of each animal in its own chamber from long top-view
recordings (6–12 h per video, several videos per experiment). It uses four classes:

| class | meaning |
|---|---|
| **Curling** | the animal is curled (spiral / closed) |
| **Non-curling** | the animal is stretched out / extended |
| **Intermediate** | partly curled, between the two (e.g. while curling or uncurling) |
| **No millipede** | the animal is not visible in the chamber (hidden, out of view) |

For every animal it also reports when the posture changes from Non-curling to Curling and from
Curling to Non-curling. Results from all videos of an animal are merged into one file per animal
(`millipede1_prediction.csv`, `millipede1_transitions.csv`, …).

It replaces `curl_classifier_v4.py`. The changes are listed in section 9.

---

## 1. Method

### 1.1 Principle
Scoring posture by hand from 12-h videos takes far too long. The script learns the four classes
from a small number of frames labelled by hand, then applies that classifier to one frame every
10 s for every animal and every video. A classifier is accurate only on images that resemble
what it was trained on. The method is therefore built around three things: training photos
spread over the whole recording, a held-out estimate of accuracy, and visual checks at every
step.

### 1.2 Chambers
Each animal lives in its own chamber, and the camera does not move. A rectangle is drawn once
around each chamber (`setup`). The same rectangles are cut from every frame of every video of
that camera setup, so every image the classifier sees shows exactly one animal. A video with a
different image size is refused, because its rectangles would not match.

### 1.3 Sampling of training photos
Training photos are taken from **all selected videos at once** (e.g. eleven 12-h recordings), so
they cover every day, night and experimental condition. A classifier trained on a single video
often fails on images from another day.

A dialog lists the selected videos with their lengths and asks for the **total number of photos
per animal over all videos** (default 100). The total is split over the videos **in proportion
to their length** (largest-remainder rounding). With eleven 12-h videos and 100 photos per animal,
each video gets 9–10 frames; 4 animals give 400 photos to label. Alternatively the dialog accepts
photos per hour per animal. It shows the numbers per video, per animal and in total before you
confirm.

Within each video, frames are drawn by **equal time strata**: the video is divided into N equal
parts and one random frame is taken in each part, so no long stretch is left unsampled. Each
sampled frame gives one photo per animal (same time for every chamber). Frames already sampled
are not drawn again when more photos are added later.

### 1.3b Too few photos of a class
Even sampling over time means each class appears in the photos about as often as it occurs.
Short or rare states, typically **Intermediate** (only while curling or uncurling) and **No
millipede**, can end up with too few labels to be learned. Before training, the script counts the
labels of each class **over all animals together**. If a class has fewer than `min_per_class`
(default 20), three choices are offered:

1. **More photos from a random other video.** One video not yet sampled is chosen at random from
   the folder(s) of the project videos (videos shorter than 30 min are skipped). If the short
   class already has ≥ 2 labels, a **preliminary classifier** is trained on the current labels
   and scores one frame every 10 s of that video. The frames with the **highest probability of
   the short class** are kept (default 40 per class, at least 60 s apart for the same animal).
   This finds rare postures far more efficiently than random frames. They are still labelled by
   hand, without seeing the preliminary prediction. If a class has 0–1 labels, frames are taken
   evenly over the video instead. Then label the new photos and train again.
2. **Ignore the class.** It is not trained and never predicted (recorded in `project.json` →
   `ignored_classes`; undo with `train --reset-ignored`). Frames of an ignored class will be
   given one of the other classes or Unknown. Report this. Curling and Non-curling cannot be
   ignored, because the transitions are based on them.
3. **Train anyway.** Classes with ≥ 3 labels are trained, but rare classes will be unreliable.

Photos added in step 1 are chosen because the preliminary model found them likely to be the rare
class. This changes the class balance of the training set, which is intended, but it also makes
the cross-validated accuracy less representative of normal frames. Use `review` on unseen videos
for the accuracy you report.

### 1.4 Reduced photos
Each chamber photo is reduced to at most **256 px** on its long side and saved as **JPEG
(quality 80)**: about 2–7 KB per photo in the test, against ~75 KB for the same crop saved as a full-resolution PNG (v4). The image
network works at 224 px anyway, so no information it uses is lost. During scoring, every crop
goes through the **same reduction** (resize + JPEG round trip) before it is classified. Training
and scoring thus see identical image quality; otherwise the classifier would be tested on images
of a different quality than it learned from.

### 1.5 Labelling
Photos are shown in **random order** (mixed animals and times). The person labelling therefore
cannot use the time course or the neighbouring frames to guess the answer, and does not drift
over a long session. Each answer is saved immediately; labelling can be stopped and continued at
any time. The prediction is never shown while labelling or reviewing, to avoid bias.

Labelling rule of thumb (write your own precise criteria before starting, and keep them for the
methods section):
- **Curling**: the body forms a closed spiral or ring; head tucked in.
- **Non-curling**: body extended, straight or gently bent; legs visible along the body.
- **Intermediate**: clearly bent more than walking posture, but not closed (half-curled, curling up
  or uncurling).
- **No millipede**: the animal cannot be seen (under food, out of the chamber, image unusable).

### 1.6 Image features
Each photo is described by a pretrained image network, **MobileNetV3-Small** (trained on
ImageNet, weights from torchvision). The network is not retrained (frozen): its last layer is
removed and the remaining 576 numbers describe shapes and textures in the image. The image is
padded to a square, scaled to 224 × 224 and passed **four times, rotated by 0°, 90°, 180° and
270°**. The four descriptions are averaged, so the result does not depend on which way the animal
faces in the chamber. The vector is then scaled to length 1.

Features of labelled photos are cached (`model/feature_cache.npz`). Retraining after adding labels
only computes features for the new photos.

### 1.7 Classifier
A **logistic regression** (scikit-learn; features standardised; L2 regularisation C = 0.1;
`class_weight="balanced"`) is trained on the features. "Balanced" weighting keeps rare classes
such as No millipede from being ignored. The output is a probability for each class. If the
highest probability is below the **threshold** (default 0.6), the interval is scored **Unknown**
instead of forcing a class. A class needs at least 3 labelled photos to be trained, and Curling
and Non-curling are required.

### 1.8 Accuracy estimate (cross-validation by time blocks)
Neighbouring frames are almost identical. If one ends up in training and the next in testing,
accuracy looks better than it is. The labelled photos are therefore grouped into **10-min
blocks** (per video), and **5-fold cross-validation** holds out whole blocks (scikit-learn
`StratifiedGroupKFold`). Every photo is predicted once by a model that did not see its block.
From these held-out predictions the script reports:
- accuracy, precision / recall / F1 per class, and the confusion matrix (`confusion_matrix.png`);
- for thresholds 0.4–0.9, the fraction of intervals kept (not Unknown) and their accuracy, to
  choose the threshold;
- a contact sheet of all misclassified photos (`qc/cv_errors.jpg`). Many of these are labelling
  mistakes or ambiguous photos, and should be checked first.

This estimates accuracy on the same videos the labels came from. Accuracy on new videos is
measured with `review` (1.11).

### 1.9 Scoring the videos
Each video is cut into intervals of **10 s** (default). The middle frame of each interval is
scored for every animal, and its class is given to the whole interval. With the 15 fps
recordings this is 1 frame in 150. Frames are read **once, from start to end** (`grab` for
every frame, full decoding only for the scored frames). On the PiCamera AVI files, jumping to a
frame (seeking) took about 1.7 s per jump, while reading straight through ran at about 380
frames/s. A 12-h video (648,000 frames) is read in about 30 min.

**Time of each frame**: if `<video>_Timers.txt` (PiCamera recorder) is next to the video, the real
clock time of every frame is read from it. The frame interval of these recordings is not constant
(0.014–0.16 s was measured), so frame/fps would drift. Keep the `_Timers.txt` files in the same folder as the videos. A video registered without its Timers
file switches to it automatically once the file is there. Otherwise the start time is read from the
file name (e.g. `..._2026-11-13_12-14-44-757_...`) plus frame/fps. If neither exists, it is
asked for (or given with `--recording-start`).

Scoring is **resumable**: results are written to disk after every batch, and a rerun continues
where it stopped. Changing the model, threshold or interval rescores the video.

### 1.10 Transitions
Transitions are detected between **Curling** and **Non-curling** states. Single scored frames are
noisy, so a posture counts as a state only if it lasts at least **`min_run` consecutive intervals**
(default 2 = 20 s). Between two different states, a transition is recorded with:
- `last_in_previous`, `first_in_new`: the last scored frame of the old state and the first scored
  frame of the new one. The true change happened between them; `uncertainty_s` is the difference
  (≈ one interval when nothing lies between);
- `transition_time`: the midpoint, used as the transition time;
- `intermediate_s`: time scored Intermediate between the two states (duration of the curling /
  uncurling movement);
- `unknown_s`, `no_millipede_s`, `short_runs_between`: unscored time and brief posture flickers in
  between;
- `flag`: `ok` if only Intermediate lies between; `unscored_between` if Unknown / No millipede lies
  between; `video_gap` if the two states are in different videos or separated by a gap. Flagged
  transitions are uncertain in time: decide whether to keep them.

### 1.11 Review of new videos
`review` draws random scored intervals (default 10 per predicted class) and shows the crops
**without the prediction**, to be labelled by hand. The script then reports the agreement
between prediction and manual label (`qc/review_<date>.csv`). This estimates accuracy on videos
the model has not been trained on, which should be reported in a paper. The reviewed photos are
added to the labels (`source = review`), so the model can be retrained with them.

### 1.12 What the method assumes / limits
- One animal per chamber, fixed camera, same chamber rectangles for all videos of a project.
- Posture is judged from one frame per interval: changes shorter than the interval can be missed,
  and transition times are known to about ± one interval.
- The image features are general (ImageNet), not specific to millipedes. Strong changes in lighting
  (e.g. day vs IR night), camera focus or chamber contents need labelled examples of each
  condition. Sample from all conditions.
- Accuracy numbers come from the labelled photos: they depend on the labelling criteria being
  applied consistently.

---

## 2. Installation

Python 3.9 or newer, then:
```
pip install -r requirements.txt
```
`requirements.txt`: numpy, pandas, opencv-python, scikit-learn, joblib, matplotlib, torch,
torchvision. A GPU is not needed. On first use, torchvision downloads the MobileNetV3-Small weights
(~10 MB), which needs an internet connection once.

---

## 3. Workflow

Run `python curl_classifier_claude.py` without arguments for a menu, or call the steps directly.
Everything is stored in **one project folder** (default `curl_claude_project` next to the script;
another one with `--project PATH` before the step name). Use one project per camera setup and
species.

```
python curl_classifier_claude.py setup   --video "F:/Data/10_Cajal/Iule/baseline/Iule Baseline_2026-11-13_12-51-11-176_Top.avi" --prefix millipede
python curl_classifier_claude.py sample  --video "F:/Data/10_Cajal/Iule/baseline/*_Top.avi" --total 100 --workers 3
python curl_classifier_claude.py label
python curl_classifier_claude.py train
python curl_classifier_claude.py predict --video "F:/Data/10_Cajal/Iule/baseline/*_Top.avi"
python curl_classifier_claude.py review
```

### Step 1 — `setup`
- Choose a video (or `--video`), the number of animals (`--animals`) and the ID prefix
  (`--prefix millipede` → `millipede1`, `millipede2`, …).
- Draw one rectangle per chamber (mouse; ENTER to confirm). Draw them in a fixed order, e.g.
  top-left, top-right, bottom-left, bottom-right; IDs follow this order.
- Include the whole chamber floor, without the neighbouring chambers.
- **Check** `chambers.jpg` in the project folder.

### Step 2 — `sample`
- Select **all videos** of the experiment in the file dialog (Ctrl+A or Shift+click), or give them
  on the command line (folders and wildcards allowed).
- A dialog lists the videos and their lengths and asks for the **TOTAL photos per animal over all
  videos** (default 100). Alternatively choose photos per hour. It shows photos per video, per
  animal and in total. Command-line equivalents: `--total 100` or `--per-hour 5`.
- `--workers 3` reads 3 videos at the same time (one CPU core each). Each 12-h video takes about
  30 min to read, so with 11 videos: ~5.5 h with 1 worker, ~2 h with 3 (depends on the computer).
- Guide: 100 per animal is a good first round (4 animals → 400 photos, ~30–40 min of labelling).
  Running `sample` again adds new, different frames.
- **Validation videos**: to report accuracy on unseen videos, leave 1–2 videos out of sampling and
  use them only for `review`. Keep them in another folder: step 1.3b may pick any unsampled video
  from the folder(s) of the project videos.
- The photos are written to `samples/<ID>/<ID>_<date>_<time>_f<frame>.jpg`.
- **Every `sample` run ADDS photos.** If unlabelled photos exist, `sample` first asks: YES = delete
  the unlabelled ones (labelled photos are kept), NO = keep them and add, CANCEL = stop.
- `--discard-unlabelled` / `--keep-unlabelled` answer that question on the command line.
  `--discard-unlabelled` deletes every photo that has not been labelled yet (files and rows);
  labelled photos are kept and their frames are not drawn again. Use it to restart sampling with a
  different number of photos.

### Step 3 — `label`
- Keys: **1 / C** Curling, **2 / N** Non-curling, **3 / I** Intermediate, **4 / M** No millipede
  (or click the buttons); **SPACE** skip, **B** undo, **Q / ESC** save and stop.
- The bracket on each button shows how many photos of that animal already have that label.
- After labelling, `check` runs automatically.
- Correct a class later with `label --relabel Intermediate`. All photos with that label are
  shown again.

### Photos missing on disk — `repair`
- `labels.csv` lists every photo. If photo files are deleted outside the script, `label`, `check`,
  `sample` and `train` remove the entries of **unlabelled** missing photos automatically.
- **Labelled** photos whose file is missing are kept (the label is valuable) but not used until
  `repair` re-extracts them from their video (same frame and chamber):
  `python curl_classifier_claude.py repair [--workers 3]` (`--all` also re-extracts unlabelled ones).
  It needs the original videos at the path stored in `videos.csv`.
- Labels are saved by updating only the changed photos in the file on disk, so an old window left
  open cannot bring back deleted entries or overwrite newer work. Still, close the labelling window
  before running `sample`.
- To reset sampling, use `sample` and answer YES to delete unlabelled photos. Do not delete files in
  `samples/` by hand.

### Step 4 — `check` (checkpoint 1: labels)
- Prints label counts per animal × class (`qc/label_counts.csv`).
- Writes one contact sheet per class (`qc/labels_Curling.jpg`, …). **Open them**: a photo in the
  wrong sheet is a labelling mistake. Ambiguous cases should follow one written rule.

### Step 5 — `train` (checkpoint 2: model)
- First checks the label counts of each class over all animals. If a class has fewer than 20, a
  dialog offers: **1** more photos from a random other video (section 1.3b), **2** ignore the
  class, **3** train anyway. Command-line: `--on-shortage enrich|ignore|continue`;
  `--min-per-class 30` changes the limit; `--reset-ignored` takes ignored classes back.
- After choice 1, run `label` (only the new photos are shown), then `train` again.
- The extra-photo step can also be run on its own: `enrich --classes Intermediate --enrich-n 60`
  (optionally `--enrich-video <file>` instead of a random video).
- Prints and saves `model/training_report.txt`: cross-validated accuracy, per-class results,
  confusion matrix and the threshold table.
- **Open** `model/confusion_matrix.png` and `qc/cv_errors.jpg`. Fix label mistakes and add photos
  of confused classes (`sample` again), then retrain.
- Choose the probability threshold from the table, e.g. the lowest threshold with acceptable
  accuracy, and set it in `project.json` (`settings.threshold`) or with `--threshold`.

### Step 6 — `predict` (checkpoint 3: while running)
- Give videos, folders or wildcards (or choose in a dialog). All videos must have the chamber
  layout of the project.
- Every `checkpoint_min` (default 60 min of video) the script prints the running class percentages
  per animal and saves a contact sheet of the latest scored crops with their class and probability
  (`qc/predict/<video>_<hh>h<mm>m<ss>s.jpg`). **Open them while it runs**: if the classes look
  wrong, stop (Ctrl+C), add labels and retrain; nothing is lost.
- At the end, all merged files and plots are rebuilt (step 8).
- `--interval 10` (s), `--threshold 0.6`, `--overwrite` (rescore a finished video).

### Step 7 — `review` (checkpoint 4: accuracy on new videos)
- `review --per-class 10 [--video-name 2026-11-15]`: label the shown crops (prediction hidden).
- Prints the agreement table; saves `qc/review_<date>.csv`; adds the photos to the labels.

### Actograms — `actogram`
Actograms like those used for locomotor activity rhythms: one row per day from top to bottom,
each row = 24 h starting at `--start-hour`. With `--double`, each row shows day *n* (left 24 h)
and day *n+1* (right 24 h), i.e. 48 h per row. A red line marks the start and the end of the
recording; white after it means "not recorded". They are made
from the merged `<ID>_prediction.csv` files, so run `predict` first. They work across all videos;
gaps between videos stay blank.

```
python curl_classifier_claude.py actogram --start-hour 12 --dark 19:00-07:00
```
| option | default | meaning |
|---|---|---|
| `--state` | Curling | state shown as black bars: fraction of each bin spent in it (`Non-curling` for an activity-like plot) |
| `--bin-min` | 10 | bin size in minutes |
| `--start-hour` | 0 | clock hour at the left edge of each row (e.g. 12 → rows run 12:00–12:00) |
| `--dark` | none | dark phase to shade grey, e.g. `19:00-07:00` (your light schedule) |
| `--min-coverage` | 0.5 | a bin is left empty if less than this fraction was scored |
| `--period-min`, `--period-max` | 16, 32 | period range (h) of the periodogram |
| `--ids` | all | only some animals, e.g. `--ids millipede1 millipede3` |
| `--double` | off | double plot (48 h per row) instead of 24 h per row |

The fraction in a bin is computed over scored time: Unknown is excluded, and No millipede is
excluded unless it is the plotted state. Bins where the animal is mostly not visible stay empty
instead of counting as "not curled".

Output (per animal, in `plots/` and `predictions/`):
- `actogram_<ID>_<state>.png`: black-bar actogram + chi-square periodogram (Sokolove & Bushell
  1978) with the p = 0.05 line and the peak period (τ). With only a few days of data the estimate
  is rough: at least 2 × `period-max` hours are needed, and a peak at the edge of the range is
  reported as "no clear period". For a free-running period, use several days in constant darkness
  (DD).
- `actogram_<ID>_states.png`: the same layout with all states as colours at full resolution (one
  scored frame per 10 s).
- `actogram_ALL_<state>.png`: all animals side by side.
- `<ID>_actogram_<state>_<bin>min.csv`: the binned values (start time, scored minutes, fraction).
- `actogram_summary_<state>.csv`: per animal: hours of data, τ, significance, mean fraction.


### Daily pattern check — `rhythm`
Menu item "rhythm (daily pattern check)". For each animal, from the merged `<ID>_prediction.csv`
(state fraction in 10-min bins, Unknown excluded):

* **Light vs dark** — fraction of time in the state during the light and the dark phase of every
  24-h cycle (cycle starts at lights-on). Bars = mean of the cycles, dots joined by lines = single
  cycles. A phase is used only if at least half of it has data (`--phase-coverage`).
* **Autocorrelation (ACF)** of the binned series (gaps allowed). A pattern that repeats every day
  gives a peak near a 24-h lag. *Rhythmicity index* (RI) = height of the highest ACF peak between
  16 and 32 h (as in Drosophila activity studies; 0 = no daily repetition, 1 = identical every day).
  If the maximum lies at the edge of that window there is no peak and this is flagged.
* **Lomb-Scargle periodogram** (4–48 h): power of each period; works with gaps and is more accurate
  than the chi-square periodogram for short recordings (Tackenberg & Hughey 2021, PLOS Comput Biol).
* **Chi-square periodogram** (Sokolove & Bushell 1978), same period range, shown for comparison
  (third column). Its p = 0.05 line assumes independent bins and is therefore too low.

```
python curl_classifier_claude.py rhythm                 # dark 19:00-07:00, state Curling
python curl_classifier_claude.py rhythm --state Non-curling --dark 20:00-08:00
```
Outputs: `plots/rhythm_light_dark_<state>.png`, `plots/rhythm_acf_lombscargle_<state>.png` (ACF | Lomb-Scargle | chi-square),
`predictions/rhythm_light_dark_<state>.csv` (one row per cycle and phase) and
`predictions/rhythm_summary_<state>.csv` (light/dark means, ACF peak, RI, Lomb-Scargle peak).

Interpretation: with about 4 cycles, report "a pattern repeating about every 24 h", not a precise
period. The grey ACF band (±2/√N) assumes independent bins; neighbouring 10-min bins are correlated,
so the band is too narrow — use the peak position and RI, not the band, as the result. Under a
light-dark cycle the period is set by the light; a free-running period needs constant darkness.

### Movie — `movie`
A fast movie per animal to check the predictions by eye: on the left the actogram (24 h per row)
with a red cursor that runs over time; on the right the photo that was scored at that moment, framed
in the colour of its label, with the label, its probability and the probabilities of the 4 classes.

```
python curl_classifier_claude.py movie --start-hour 12 --dark 19:00-07:00 --workers 4
```
| option | default | meaning |
|---|---|---|
| `--step-min` | 2 | minutes of recording per movie frame (smaller = smoother, more photos to read) |
| `--fps` | 30 | movie frame rate (2 min x 30 fps: 1 s of movie = 1 h of recording) |
| `--figure` | states | left panel: `states` (posture colours) or `bars` (fraction of `--state` per bin) |
| `--start-hour`, `--dark`, `--ids` | | as for `actogram` |
| `--workers` | 1 | videos read in parallel |
| `--exact` | off | read every video from start to end: always the exact scored frame, slower. Without it the reader jumps (seeks) to the frames, which is faster for sparse frames |

The photos are read from the original videos (the frame scored by `predict` that is nearest to each
movie time) and cached in `qc/movie_cache/`, so a second run (another `--figure`, `--fps`...) does not
read the videos again. The cache can be deleted afterwards. Output: `plots/movie_<ID>.mp4`.

### Step 8 — `report`
- Rebuilds the merged files, transitions and plots from the saved predictions without decoding any
  video. Use it after changing `min_run` (`report --min-run 3`).

---

## 4. Output files

```
curl_claude_project/
├─ project.json                 animals + chamber rectangles, image size, settings
├─ chambers.jpg                 the chambers drawn at setup (check)
├─ videos.csv                   every video used: path, fps, frames, start time, clock source, status
├─ labels.csv                   every photo: ID, video, frame, time, date-time, label, source, image path
├─ samples/<ID>/<ID>_<date>_<time>_f<frame>.jpg      reduced chamber photos (256 px JPEG)
├─ model/
│  ├─ classifier.joblib         trained classifier (+ chambers, image settings, date)
│  ├─ training_report.txt       cross-validation results and threshold table
│  ├─ confusion_matrix.png
│  ├─ cv_predictions.csv        held-out prediction for every labelled photo
│  └─ feature_cache.npz
├─ predictions/
│  ├─ <ID>_prediction.csv       ALL videos of this animal, in time order (one row per interval)
│  ├─ <ID>_transitions.csv      Non-curl -> Curl and Curl -> Non-curl transitions of this animal
│  ├─ ALL_transitions.csv       transitions of all animals
│  ├─ summary.csv               per animal and per video (+ ALL): hours and % per class, n transitions
│  ├─ hourly_proportions.csv    per animal and clock hour: % per class
│  └─ _parts/                   per-video raw results (used to resume; do not edit)
├─ plots/
│  ├─ timeline_all.png          posture over time for every animal, transitions marked
│  ├─ actogram_<ID>_<state>.png actogram + periodogram per animal
│  ├─ actogram_<ID>_states.png  posture colours per animal
│  └─ hourly_proportions.png    stacked hourly proportions per animal
└─ qc/
   ├─ label_counts.csv, labels_<class>.jpg      checkpoint 1
   ├─ cv_errors.jpg                             checkpoint 2
   ├─ predict/<video>_<time>.jpg                checkpoint 3
   └─ review_<date>.csv                         checkpoint 4
```

### `<ID>_prediction.csv` columns
| column | meaning |
|---|---|
| `id`, `video_name`, `video_key` | animal, video file, video identifier (file name + size) |
| `interval`, `frame` | interval number in the video, scored frame (0 = first frame) |
| `start_s`, `end_s`, `sample_s` | interval start / end and scored frame, s from the video start |
| `start_datetime`, `end_datetime`, `sample_datetime` | the same as clock time |
| `label` | final state: one of the 4 classes, or Unknown (below threshold / unreadable frame) |
| `top_class`, `top_prob` | most probable class and its probability (even when Unknown) |
| `decision` | `model`, `low_confidence` (→ Unknown) or `decode_failed` |
| `p_Curling` … `p_No millipede` | probability of each class |
| `duration_s` | interval length (s) |
| `gap_before_s` | time since the end of the previous interval; large values = gap between videos |

New videos are appended to the same per-animal files and everything is re-sorted by time. Rescoring
a video replaces its rows; videos are never duplicated.

---

## 5. Settings (`project.json` → `settings`)

| setting | default | meaning |
|---|---|---|
| `total_per_animal` | 100 | default of the sampling dialog: photos per animal over all selected videos |
| `per_hour` | 20 | alternative in the sampling dialog: photos per hour per animal |
| `min_per_class` | 20 | fewer labels than this (all animals together) → shortage dialog before training |
| `enrich_per_class` | 40 | photos added per short class from a random other video |
| `enrich_min_sep_s` | 60 | s, minimum time between two extra photos of the same animal |
| `enrich_min_video_h` | 0.5 | h, shorter videos are not picked for extra photos (test clips) |
| `ignored_classes` | [] | classes ignored (not trained, never predicted) |
| `image_max_side` | 256 | px, long side of saved photos and scored crops |
| `jpeg_quality` | 80 | JPEG quality of saved photos and scored crops |
| `interval_s` | 10 | s between scored frames |
| `threshold` | 0.6 | minimum top probability, otherwise Unknown |
| `min_run` | 2 | consecutive intervals for a posture to count as a state (transitions) |
| `cv_block_s` | 600 | s, block length held out together in cross-validation |
| `checkpoint_min` | 60 | min of video between contact sheets while scoring |
| `batch_size` | 32 | crops per network batch |

Changing `image_max_side` or `jpeg_quality` after sampling makes training and scoring images
differ: keep them fixed within a project.

---

## 6. Recommended checks before using the numbers

1. `chambers.jpg`: rectangles cover one chamber each.
2. `qc/labels_<class>.jpg`: no photo in the wrong class.
3. `model/training_report.txt`: cross-validated accuracy and per-class recall. If Curling and
   Non-curling are confused, add photos and clarify the criteria.
4. `qc/predict/*.jpg`: predictions look right during the run, including at night.
5. `review` on videos not used for training: report this agreement.
6. `plots/timeline_all.png` and `<ID>_transitions.csv`: check a few transitions on the video at the
   given clock time; check flagged ones (`video_gap`, `unscored_between`).

---

## 7. Speed

- Sampling and scoring read each video once. ~380 frames/s were measured for the 1920 × 1080,
  15 fps PiCamera AVI files (≈ 30 min per 12-h video for reading); the network adds little at one
  frame per 10 s.
- Interrupt with Ctrl+C at any time: labels and finished intervals are kept; rerun the same command
  to continue.

---

## 8. Testing status

Tested here on three short recordings (two Blatte videos, one Iule video; 8 s – 3 min). I drew the
chambers in code and assigned simulated labels, to check sampling (total per animal split over
videos, parallel reading), photo reduction, clock times from `_Timers.txt` / file name / manual
start, the shortage handling (extra photos from a random unsampled video with a preliminary model;
ignoring a class and undoing it), cross-validation, scoring, checkpoints, resuming after
interruption, merging of videos per animal, transitions, plots and the review bookkeeping. The
script also compiles under Python 3.11.
**Not tested here** (no screen / no PyTorch in the test environment): drawing the chambers,
the labelling window, the photos-per-hour dialog and the menu, and the MobileNet feature step. The
feature step is the same code as in `curl_classifier_v4.py`.

---

## 9. Changes from `curl_classifier_v4.py`

| v4 | claude version |
|---|---|
| Curl / Non-curl / NA | Curling / Non-curling / Intermediate / No millipede (+ Unknown for low confidence) |
| total photos per animal, one video | total photos per animal over **all selected videos** (split by length), or per hour; parallel reading (`--workers`) |
| — | too few labels of a class (all animals together): extra photos from a random other video, chosen by a preliminary model, or ignore the class |
| one random seek per photo / per interval (slow, ~1.7 s per jump on these AVIs) | one sequential pass per video (~380 frames/s) |
| full-size PNG crops | 256 px JPEG; scored crops reduced identically |
| one result folder per video, `predictions.csv` | one project; `<ID>_prediction.csv` merged over all videos |
| no transition times | `<ID>_transitions.csv` with bounds, Intermediate duration and flags |
| validation only with ≥ 3 labelled hours | 5-fold CV with held-out 10-min blocks + threshold table + error sheet |
| no checks during scoring | contact sheets + running proportions every 60 min of video; `review` step |
| clock: file name + frame/fps | `_Timers.txt` per-frame clock first, then file name, then manual |
| prediction every 5 s | every 10 s (setting) |
