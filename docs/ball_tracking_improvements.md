# Ball tracking improvements

## Step 0 — project audit (10 December 2026)

This is an audit of the existing local working tree. It does not promote a checkpoint, change inference behavior, or run training. Work is on `codex/ball-tracking-improvements`; the branch inherited numerous pre-existing modified and untracked files, which this audit did not alter.

### Project and active path

- `start_server.ps1` launches the FastAPI app in `backend/server.py` (default port 8000). `frontend/index.html` and `frontend/app.js` provide the clip review UI. `frontend/annotate.html` is the labeling UI. `umpire/cli.py` also has an older recorded-video/decision path and synthetic self-test.
- The clip tracking request defaults to `y26`: `models/yolo26s.pt`, an Ultralytics YOLO26s detection model with 80 COCO classes, filtered to class 32 (`sports ball`). The app uses 960 input and 0.10 confidence for this profile, with `any` ball color and small-ball search enabled by default. Other selectable checkpoints include v2, friend, Kaggle round 2/3 and COCO round 4. The listed v6 checkpoint does not exist locally.
- `umpire/detector.py` produces model boxes; `umpire/ball_search.py` performs full-frame and focused searches and remaps crop boxes to source coordinates. Motion and appearance guide search/rejection but do not create ball boxes. `umpire/ball_tracking.py` associates candidates, confirms paths, retrospectively recovers onsets/ends and writes `.tracks.jsonl`. `umpire/tracklet_linking.py` joins tracklets. `umpire/trajectory.py` smooths the displayed path and marks estimated gaps separately. `umpire/ball_tracking.py` renders the MP4 and returns detector calls and elapsed seconds.
- `umpire/bounce_review.py` searches *measured* primary-path positions for a descent/rebound and estimates a contact frame/point with uncertainty. `backend/bounce_review_api.py` serves frame-by-frame review and saves human corrections. `umpire/clip_decision.py` combines a bounce event with verified pitch calibration; it returns REVIEW when calibration, contact or timing is uncertain. `frontend/bounce_review.js` displays this flow. `umpire/pipeline.py`, `umpire/bounce.py` and `umpire/cli.py` also contain an older whole-video/live decision path.
- `config.yaml` configures the older live path with `models/ball_v2_best.pt`, 1280 input and 0.15 confidence. Its `models/yolo11s.pt` person checkpoint and default `calibration/midline.json` are absent locally; this differs from the currently selected clip tracker.

### Data, training and evaluation

- `datasets/ball_annotations/annotations.jsonl` currently has 586 records: 259 `kind=ball` with a source-pixel `box_px`, and 327 `kind=no_ball` meaning *no ball visible in that frame*, not an umpire no-ball decision. It links source frames to `images/<id>.jpg` and YOLO `labels/<id>.txt`. There are 598 image and 598 label files on disk, so file counts alone do not establish the active training set.
- `datasets/ball_annotations/split_plan.json` groups d1/d2/d3 as one day session and turf/turf2 as one night session for training. Phoenix is a separate validation session. The frozen round-3 snapshot contains 490 train frames (180 ball, 310 absent) and 96 Phoenix validation frames (79 ball, 17 absent). There is no declared independent final-test session.
- `data_prep/train_ball_yolo26.py`, `prepare_coco_training.py`, `public_ball_dataset.py`, `train_tracknet.py` and the Colab/Kaggle notebooks implement training/data preparation. Checkpoints and run artifacts are under `models/` and `results/ball_training/`; these must remain untouched until experiments are approved.
- `data_prep/evaluate_annotation_candidate.py` measures still-frame IoU precision/recall, mAP and center coverage. `data_prep/evaluate_tracking_candidate.py` reruns the full tracker on one hash-checked Phoenix validation interval and scores observed primary-path centers within the label box plus 4 pixels. It does not yet provide the requested multi-clip center tolerance, false-positive tracks per clip, continuity/gaps/identity switches, labeled bounce error or end-to-end speed comparison table.

### Measured baseline and limits

| Existing Phoenix development run | Correct measured primary-path frames / 79 | Wrong measured frames | Bounce candidates |
| --- | ---: | ---: | ---: |
| Current COCO YOLO26s tracker | 41 | 0 | 1 |
| COCO round 4 candidate | 39 | 0 | 1 |
| Public-to-turf Stage 2 candidate | 32 | 0 | 0 |

These are single-flight validation results at 960 input and 0.10 confidence, not cross-venue accuracy claims. The one bounce candidate has no reviewed contact-frame label. A cached hybrid Kalman trial reached 56/79 correct observed frames, but its configuration was chosen on this same Phoenix flight, used different cached full-frame candidates, and is not a production improvement. The public-to-turf Stage 2 result also has a Kaggle training-script provenance mismatch documented in `docs/public_curriculum_round5_evaluation.md`. Keep the current `y26` default for now.

### Checks performed

- `.venv\Scripts\python.exe -m unittest discover -s tests -q`: **71 tests passed**.
- `.venv\Scripts\python.exe -m umpire.cli --self-test`: **96 passed, 8 failed**. Failures include foreshortened-release/overhead-return handling, directed release with legal/no-ball first bounce, weak contact and airborne-crossing decisions. This self-test is a separate, older pipeline and its failures were present before any edits in this branch.
- `.venv\Scripts\python.exe -m pytest -q`: cannot run because `pytest` is not installed in the environment. `requirements.txt` does not list it; the repository's tests run with `unittest`.
- Model metadata check: `models/yolo26s.pt` loads as `DetectionModel`, 80 classes, with class 32 `sports ball`.

### Next work, after approval

1. Build a read-only evaluation harness using fixed recording groups and human-reviewed labels. Define matching in source pixels, count model observations separately from display estimates, and report JSON plus a Markdown comparison table. Include correct/wrong frames, false tracks, gaps and switches, detector calls, elapsed time and bounce error where contact labels exist.
2. Obtain or label independent clips for final testing; do not tune on Phoenix or on a chosen final-test recording. Add release, bounce and bat-contact frame/point labels where practical. Report results by lighting, ball color, size, blur, occlusion and camera conditions, and mark unsupported situations as unmeasured.
3. Run one controlled detector/tracker/bounce experiment at a time against the frozen harness. Preserve uncertain outcomes and current output formats. Save new checkpoint names and training provenance. Do not run long training, download large data or change datasets without the user's approval.
