# Smart Turf Umpire Studio

A local web app for live camera tracking and recorded cricket delivery review. Calibrate the pitch, track the ball and check its first bounce against the middle line and sidelines. The recorded workflow also provides exact source frames, an annotation studio and scripts for evaluating new detectors.

This edition builds on [Smart Turf Umpire Studio](https://github.com/DeepAgre/smart-turf-umpire-studio). It includes the Adaptive detector pair, the COCO and Round 8 checkpoints, the temporal scoring models and an optional three-frame recovery model. The dashboard runs with the included weights. Bring your own test recordings and mark the pitch for each new camera view. Training data, operator feedback, saved calibrations and generated clips stay local.

## Run locally

Use Git, Windows PowerShell and Python 3.10 or later. The model files are regular Git files.

```powershell
git clone https://github.com/Atharvadesai512/EdgeFleet_CricketBallTracking.git
Set-Location EdgeFleet_CricketBallTracking
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\start_server.ps1
```

Open <http://127.0.0.1:8000/app/>. To change the port, run `.\start_server.ps1 -Port 8001`. Upload a recording in the app or place a supported video in `sessions/videos/`. The app creates local data directories as needed.

On the tested RTX 5050 laptop, the project environment uses CUDA 13.0 PyTorch. For an equivalent Windows GPU environment, install `torch torchvision --index-url https://download.pytorch.org/whl/cu130` with the virtual environment's pip before installing the requirements. Check with `.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"`. The CPU fallback can be slower than playback.

## Verify the checkout

Run these commands in PowerShell from the project root. A fresh project-local directory avoids permission errors in the Windows pytest cache.

```powershell
.\.venv\Scripts\python.exe -m pip install pytest httpx
New-Item -ItemType Directory -Force -Path tmp | Out-Null
$scratch = "tmp/pytest-" + [guid]::NewGuid().ToString("N")
.\.venv\Scripts\python.exe -m pytest tests -q --basetemp=$scratch
```

## Track a live delivery

1. Choose **Connect camera**. The server uses local camera 0 or the stream configured in `TURF_CAMERA_STREAM`. Keep the view fixed and upright.
2. Select **Capture camera frame**, mark the two bowler-end corners and follow the perimeter to mark the two batter-end corners. Mark both ends of your no-ball line, confirm the overlay and save. Studio follows small camera movements. Recalibrate after a change of view or persistent loss of pitch alignment.
3. Choose the detector and colour settings, then select **Start live tracking** beside the camera preview. Wait for warm-up before bowling. The display reports tracking fps, skipped frames and frame age. The preview shows measured ball positions and a candidate contact marker.
4. Use **Stop live tracking** to change settings and **Disconnect camera** to release the source. Closing a browser tab alone leaves the server's camera connected. The rolling camera buffer is in memory. Record separately if you need permanent evidence.

The live worker processes the latest available frame and counts skipped frames under load. It does not wait for a 20-second replay buffer. Contact latency measures capture of the estimated contact frame to the server result. It excludes sensor, stream transport and browser delay. A missed track or absence of a result gives no ruling. Marginal live calls require review. See [measurements and limitations](docs/live_tracking.md).

## Analyze a clip

1. Choose or upload a recording and select a short time range.
2. For bounce detection alone, skip pitch setup. For a ruling, mark the four pitch corners starting with both corners at the bowler's end, then click the two ends of your no-ball line. Select end A or B to adjust it one source pixel at a time. Confirm and save in Step 3. **Redraw line only** keeps the existing corners. Older projected setups need a manual line before a new ruling.
3. Open **Tracking model and ball colour**. New recordings default to **Adaptive** when the [two local models](docs/live_tracking.md#adaptive-detector-and-first-contact-checks) pass their checkpoint checks. Otherwise the dashboard starts with COCO. Keep **Any colour** and focused searches enabled for the full automatic search. A saved run restores its own settings.
4. Click **Track ball and find bounces** for an uncalibrated clip or **Analyze selected clip** for a saved pitch. The app checks missed frames, links tracks and saves an H.264 overlay. A provisional result can change as new evidence becomes available.
5. **Bounce review** lists automatic estimates by source frame. No bounce points are required. If the ball disappears during descent, the app can show the last measured frame separately. To investigate an uncertain result, inspect the adjacent frames and check that the track belongs to the incoming delivery.

Adaptive [learns from saved feedback](docs/continuous_learning.md) while Studio is idle. **Continuous learning** in step 4 shows training and validation counts, the active version and the reason a candidate was retained or held. After tracking, **Frames to check** links to likely misses, prioritizing gaps around a possible bounce. Mark the visible ball or verify that a frame is empty. A clip rating cannot add boxes to detector training. For bounce errors, reject the turn or save the corrected contact. An optional independent fair or no-ball result is available for bowler deliveries.

While marking a recorded pitch, Studio keeps a draft in the current browser tab. It can restore the captured frame and points after a page refresh or server restart. Save the calibration before closing the tab. Selecting a video can restore its saved analysis and time range when the pitch calibration matches. Analyze again to apply different detector settings.

The primary bounce marker uses measured descent and rebound. Where the visible ball can be separated from the background, the marker follows its lower edge. With a calibrated pitch, bounce review also displays the estimated distance along and across the pitch as percentages. If several bounces form one continuous measured flight, the first is used for the decision. A suspected bat deflection, ambiguous timing or multiple plausible deliveries can require review. All automatic calls are provisional.

When YOLO loses a small fast ball, the tracker looks for moving foreground within a short history of the same camera. It checks for a consistent approach and a sustained rise across the gap. The smooth trail shows those visual samples separately from detector boxes. A jump in frame number or image dimensions resets recovery. No source filename, contact frame or saved review is needed to locate a turn.

For recordings with multiple deliveries, Studio lists provisional calls for independent approaches. Choose a candidate to download the full-resolution contact frame as a PNG. **Save marked view** exports the overlay. New analyses use your saved line. A confirmed first contact on that line, on the bowler side or beyond either sideline is a no-ball. A clear first bounce on the batter side inside both sidelines is fair. Close calls and uncertain camera alignment require review. Historical jobs keep their original calibration. These decisions do not evaluate other cricket rules such as front-foot faults.

## Included checkpoints

| Selector | File | SHA-256 |
| --- | --- | --- |
| COCO sports-ball base | `models/yolo26s.pt` | `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b` |
| Round 8 colours | `results/ball_training/round8_20261215/weights/best.pt` | `8dfc94b81ed115f6f6ebf674b7e5602fb85d1c95e23da8d180ec13b76923ab14` |
| Adaptive primary | `results/transfer_trial_01/run/weights/best.pt` | `bebcd400824ba9c37a34e9bf774effa3ed07b4caa893b101ed44ea0b4ee2e934` |
| Adaptive recording fallback | `results/camera_views_01/run/weights/best.pt` | `2dbe04f67b5d81fa09d50b8eb8a9d21ab771ebeb57ba630b7e09f4b4a7524667` |
| Three-frame recovery, experimental | `results/motion_net_01/flight.pt` | `6102b2504f0bbe546a15007c63e0356d90136ab91a5777f34d223190a24a5560` |

Keep the JSON training records beside the weights. The dashboard verifies the files on startup. Three-frame recovery is off by default because it did not improve held-out recall. See [validation details](docs/live_tracking.md#experimental-three-frame-recovery).

Round 8 was trained from the COCO checkpoint through a public-data stage and a turf-data stage. Its training lineage is in `results/ball_training/round8_20261215/weights/best.training.json`. On the reused Phoenix validation frames, the saved tracker comparison recorded correct ball observations in 67/79 frames for Round 8 and 41/79 for COCO, while Round 8 had false tracks in 2/17 ball-absent frames and COCO had 0/17. This reused set does not establish performance on new grounds or bounce accuracy. See [Round 8 evaluation](docs/round8_evaluation.md) and the included `comparison.json`.

The public training source was [NEW BALL TRACKING v1 on Roboflow Universe](https://universe.roboflow.com/cricket-ball-tracking-dataset/new-ball-tracking/dataset/1), listed as CC BY 4.0 by its publisher. This repository contains trained weights and the audit summary, not the public images or private turf footage.

This publication is released under the [GNU Affero General Public License v3.0](LICENSE). The YOLO26 checkpoints and the Ultralytics framework are subject to [Ultralytics' AGPL-3.0 or Enterprise license terms](https://docs.ultralytics.com/models/yolo26/). Review those terms before commercial deployment.

## Project layout

| Path | Purpose |
| --- | --- |
| `backend/` | FastAPI routes and annotation endpoints |
| `umpire/` | Detection, tracking, bounce estimation, calibration, decisions |
| `frontend/` | Studio and annotation pages |
| `data_prep/` | Training notebooks, dataset preparation, evaluation scripts |
| `tests/` | Unit and regression checks |
| `docs/` | Experiments and evaluation notes |
| `legacy_scripts/` | Earlier standalone experiments |
| `third_party/tracknet_v3/` | Pinned model definition and its original license |
| `models/` and selected paths under `results/` | Included checkpoints and training records |

Run the focused candidate checks with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_kaggle_candidate -v
```

This project is a prototype for human-reviewed analysis, not an official umpiring system. It has not been validated to make autonomous decisions across venues and camera views.
