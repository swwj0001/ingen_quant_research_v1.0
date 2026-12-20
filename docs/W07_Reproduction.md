# Week 7 Docker Reproduction

## What the container reproduces

The container runs `make reproduce` to rebuild the development features, refit the models and rerun the backtests for January 2016 through November 2023. It redraws the January 2024 through September 2026 holdout figures from the four saved result tables. The sealed holdout stays closed.

## Run from Windows Command Prompt

Use Docker Desktop in Linux container mode and a clean checkout of `pre-holdout-v0.9`. The private `replay_inputs` snapshot is stored separately from Git. It must contain `manifest.json` and the files listed there, including the saved final tables. Adjust the paths below to match your machine and choose an empty output folder.

```bat
cd /d E:\projects\ingen_week7_reproduce
set "REPLAY=E:\projects\ingen_quant_research_v1.0\data\week7\replay_inputs"
set "OUT=E:\projects\W07_Docker_Output"
if not exist "%OUT%" mkdir "%OUT%"
docker build -t ingen-week7 .
docker run --rm --network none -e UV_OFFLINE=1 -v "%REPLAY%:/inputs:ro" -v "%OUT%:/research/data/week7" ingen-week7 make reproduce
```

The image build needs network access. The replay runs offline with read-only inputs. It checks the files against the manifest before fitting the models.

## Recorded run

| Item | Value |
|---|---|
| Run date (UTC) | 19 December 2026 |
| Container platform | Linux x86_64 on WSL 2 |
| CPU resources | 12 logical CPUs visible to the container |
| Python | 3.11.18 |
| Development replay time | 5,521.02 seconds (1 h 32 min 1 s) |
| Timing source | `reproduced/e0fe44adb1b4/complete.json` |

The recorded time excludes the Docker build and the final step that redraws the holdout figures.

## Output checks

Open `%OUT%\reproduced\e0fe44adb1b4\` for the recorded snapshot. The folder contains `growth.png`, `rank_ic.png` and `robustness.png` for development. The `published_final\` subfolder contains the corresponding holdout figures.

Across 44,258 stock-month observations over 95 months, the Docker and Windows scores agreed within an absolute tolerance of `1e-12`. Stock rankings and top-quintile membership matched every month. The returns, Rank IC, robustness and hypothesis tables matched the original results for both periods.
