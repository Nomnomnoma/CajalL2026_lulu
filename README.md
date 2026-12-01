# Cockroach baseline – pixel-change activity

Measures animal activity in overhead videos from frame-to-frame pixel change inside one hand-drawn polygon per animal.

- `src/annotate.py`: finds camera moves and asks you to draw the animal polygons (saved to `analysis/rois.json`)
- `src/measure.py`: computes the pixel change per animal over time
- `pixel_change.ipynb`: plots and analysis
- `src/config.py`: settings, **including `DATA_DIR`, the folder that holds the videos. Change it to your own path.**

## Setup (Windows, Python 3.8, 64-bit)

```powershell
py -3.8 -m venv .venv        # or: & "C:\path\to\Python38\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt ipykernel
```

ffmpeg is included through the `imageio-ffmpeg` package, so you don't need to install it separately.

## Run

```powershell
.\.venv\Scripts\python.exe src\annotate.py
.\.venv\Scripts\python.exe src\measure.py
```

The videos and the `analysis/` results are not part of the repository. Share those separately.
