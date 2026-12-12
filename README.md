# rPPG v3 results

Reproduces the reported MAE/RMSE numbers, the window outcome breakdowns, and the MAE and window outcome plots for the v3 dataset.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```
uv sync
```

## Data

Download the three v3 datasets from **[[Google Drive](https://drive.google.com/drive/folders/1Ns29akU6PZK22DEFJMInuEL-xGnx2sCE?usp=drive_link)]** and unzip them into `data/`:

```
data/
  rppg_dataset_v3_Gerry/
    clips.csv
    clips/S01_M0-L0.mp4, S01_M0-L0.csv, ...
  rppg_dataset_v3_Oscar/
  rppg_dataset_v3_Camille/
```

## Run

```
./run.sh
```

Or one step at a time:

| Step | Command | Output |
|---|---|---|
| 1. Face boxes | `uv run python -m rppg.face_boxes` | `work/face_boxes.json` |
| 2. ECC and SIFT registration | `uv run python -m rppg.register` | `work/registration/` |
| 3. Skin traces | `uv run python -m rppg.traces` | `work/traces/` |
| 4. Scoring | `uv run python -m rppg.score` | `results/*.csv` |
| 5. Still clips, face-region setting | `uv run python -m rppg.still_face` | `results/still_face*.csv` |
| 6. Plots | `uv run python -m rppg.figures` | `results/*.png` |

The full run takes about 30 minutes on a 10-core machine and writes about 1.5 GB to `work/`. Steps 2 and 3 accept the number of parallel workers as an argument (default 4), e.g. `uv run python -m rppg.register 8`, and skip clips whose output already exists.

## Results

| File | Contents |
|---|---|
| `results/per_clip.csv` | MAE, RMSE and window outcomes for every clip and method |
| `results/motion_only.csv` | Motion-only clips (M1–M3, L0) |
| `results/motion_illum.csv` | Motion + flicker clips (M1–M3, L1/L2) |
| `results/still_skin.csv` | Still clips (M0), skin-mask setting |
| `results/still_face.csv` | Still flicker clips (M0, L1/L2), face-region setting |
| `results/motion_only_mae.png`, `results/motion_only_outcomes.png` | Motion-only plots |
| `results/motion_illum_L1_mae.png`, `results/motion_illum_L2_mae.png` | Motion + flicker MAE plots |
| `results/motion_illum_L1_outcomes.png`, `results/motion_illum_L2_outcomes.png` | Motion + flicker window outcome plots |
| `results/still_face_mae.png` | Still flicker clips MAE plot (face-region setting) |

Window outcomes (`pct_*`) are the percentage of sliding 10 s windows (1 s step) whose estimate is within 5 bpm of the chest strap (`ok`), at the head-motion rate or twice it (`motion`), at the flicker rate or twice it (`flicker`), or none of these (`other`).

`face_rois/` holds the hand-picked face rectangles used in the face-region setting.
