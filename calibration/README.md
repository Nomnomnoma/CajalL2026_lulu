# calibration/

Code of `03_calibration.ipynb`, and the clips the current cutoffs were chosen from.

| | |
|---|---|
| `clips.py`, `label_gui.py`, `evaluate.py` | the notebook's code: choose and write clips, label them blind, compare cutoffs with the labels. New clip sets go to the recording's data folder (`<video folder>/analysis/calibration/<set>/`), not here |
| `threshold_clips/` | the labelled millipede clips behind `min_px` 100, `head_px` 325 and the detailed views' `diff_threshold` 24 (videos, answer keys, labels) |
| `detailed_check/` | checks of the detailed / cajal views: top vs bottom camera, cajal cutoff 12 vs 24 (day / night), rule sensitivity; clips, csv and figures |

## threshold_clips/

Labelled with `threshold_clips/label_gui.py` (the older labelling window; its docstring lists the commands).
Each set folder holds its clips (`.mp4`) and `answer_key_do_not_open.csv` (animal, time, pixel counts of every clip;
`new/` has them in its `labels.csv`). The labels used for the cutoffs are the files at the top of `threshold_clips/`,
one row per judgement (`set`, `clip`, `repeat` = 1 for the second showing):

| Labels | Clips | Classes |
|---|---|---|
| `labels_3class.csv` | `set2`, `set3`, `set4`, `new` | 3: still, small, head |
| `labels_validation.csv` | `set5` | 3 |
| `labels_validation2.csv` | `set6` | 3 |
| `labels_4class_old.csv` | 111 clips of `set2`-`set6` and `new`, relabelled | 4: quiet, antennae / legs, small head, clear head / body |
| `labels_4class_new.csv` | `set7` (150) | 4 |
| `labels_4class_set8.csv` | `set8` (59, baseline) | 4 |
| `labels_4class_det.csv` | `set_det` (40, detailed views, top + bottom) | 4; gave `diff_threshold` 24 for the detailed views |

The `labels.csv` inside each set folder is an earlier, per-set pass (`clip`, `your_label`). `candidate_rules.json`:
the rules compared on these labels; `repeats_new4.csv`, `rescore_list.csv`: the repeated clips and the list of old
clips relabelled. The five clips at the top level were not labelled.

**Note on `head_px` 325:** it fits the 3-class labels best (agreement 0.82). On the 4-class relabelling (`set7`,
`set8`) the best head cutoff is about 90-140 px, at only about 0.70 agreement. The exports still use 325.
