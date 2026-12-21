# Kaggle round 3: detection improved; tracking remains a pilot

Imported on 9 December 2026 from `ball_training_results_lime_3688482b.zip`.
The app exposes **YOLO26s · Kaggle round 3 (candidate)** (`kaggle-round3`).
It uses 960 input and confidence 0.10, matching the earlier fine-tune.
The default detector and next training seed are preserved.

## What trained

The frozen snapshot is `d8904b17a4dd4dc58cbaaf50ed8c6441`. Returned snapshot
counts, training source identities and recording groups match that export.

| Set | Frames | Ball visible | Ball absent |
|---|---:|---:|---:|
| Training: daytime and night-time recording groups | 490 | 180 | 310 |
| Validation: separate Phoenix recording | 96 | 79 | 17 |

**All 164 labelled night-time frames are training examples in this round.**
The trainer added 179 focused crops, 90 with mild blur. Validation images were
not augmented. Neither `turf2` nor `d3` is an independent test recording: the
user confirmed that they come from the existing recording sessions.

The GPU run started from the friend's earlier checkpoint, completed 20 of the
requested 30 epochs with early stopping, and selected its best epoch at 10.
The CSV reports mAP50 0.38550 and mAP50–95 0.11938 at that epoch. These are box
detection metrics, not a claim of 38.55% tracking accuracy.

The original archive, earlier models and all annotations remain intact.
The new run lives in `results/ball_training/kaggle_round3_20261209/`, excluded
from Git. Its import manifest records archive/checkpoint SHA-256 hashes,
snapshot checks and source lineage. The app loads the restricted-loader-checked
`weights/best.pt`; its single class is `ball` and its tensors are finite.
Intermediate checkpoints containing extra training-state objects are retained
as archives, without loading those objects or using those weights in the app.

## Same-frame detector comparison

All detectors use identical 960 input, confidence 0.10, CPU and full-frame
prediction on Phoenix source frames 1944–2039 inclusive (32.4–34.0 seconds).
Image lists are capped at two frames per call to bound CPU memory use.

| Detector | Correct boxes, IoU ≥0.5 / 79 | Other boxes at that criterion | Ball-center coverage / 79 |
|---|---:|---:|---:|
| Earlier friend fine-tune | 3 | 0 | 3 |
| Kaggle round 3 | 13 | 4 | 15 |
| COCO base | 15 | 27 | 36 |

Center coverage means the detected center lies within the saved ball box plus
four source pixels. A loose box may cover the center while failing IoU ≥0.5.
Duplicates count as false positives. All models made zero above-threshold
predictions on the 17 absent-ball frames in this short interval.

The new detector improves over the starting fine-tune on this validation clip,
but still misses most annotated ball frames at the fixed operating threshold.
Before temporal tracking, the current static lime appearance filter reduces
its 13 correct boxes to 4. Inspection of saved frames shows that the Phoenix
ball often looks pale/desaturated; a strict hue filter can reject a real ball.
This does not establish the physical color of the ball.

Complete predictions and additional thresholds are saved in
`detection_comparison/`. Production-style prediction preprocessing differs from
the framework's GPU validation pipeline, so those local mAP values should not
be treated as an exact reproduction of Kaggle's reported mAP.

## Complete tracker comparison

The same Phoenix interval runs through full-flight-v5 search, appearance checks,
motion confirmation, recovery and segmented smoothing. Fine-tunes use 960/0.10;
COCO uses the current app settings, 1280/0.06. This practical COCO comparison
therefore changes both resolution and confidence.

| Model, lime mode | Correct observed frames / 79 | Incorrect observed frames | Interpolated positions | Bounce candidates |
|---|---:|---:|---:|---:|
| Earlier friend fine-tune | 4 | 0 | 2 | 0 |
| Kaggle round 3 | 5 | 0 | 2 | 0 |
| Current COCO setting | 14 | 0 | 11 | 1 |

Correct observations use actual primary-path detection centers retained by the
trajectory fitter, within the saved box plus four pixels. Interpolated positions
are excluded. A bounce candidate has not been independently verified as contact.
Zero incorrect observations on this interval is not evidence of zero errors on
other footage. Detailed traces, videos, settings, hashes and timings are in
`tracking_comparison/`.

The detector gain has not translated into a large tracking gain with the current
lime filter. The COCO setting still tracks more correctly observed frames on
this particular interval. This supports keeping round 3 as an explicit
comparison option rather than promoting it automatically.

With the same round 3 weights and tracker, the existing **Any colour** mode
increases correct observed coverage from 5 to **12 / 79**, with zero incorrect
observations on this interval. That diagnostic confirms that the appearance
filter is one bottleneck, while also showing that removing it does not solve
the remaining detection/association gaps. Results are in `tracking_any_colour/`.
Use this setting explicitly when checking pale-looking footage; it has not
been adopted as the global default or verified against independent hard negatives.

## What to improve next

1. Evaluate appearance under pale highlights and blur against genuine lime balls
   and misleading stumps, clothing and turf. Make any acceptance-rule change
   separately measurable; simply disabling color checks globally may add errors.
2. Add training examples at the first visible release, distant flight, bounce,
   bat contact and outgoing shot. Use varied independent recordings, not only
   many adjacent frames of the same flight. Review tight-box consistency.
3. Keep Phoenix for validation and model selection. Obtain another independent
   recording for a final test; none has been established yet. Current results
   cover one validation flight and cannot establish production readiness.

Fine-tuning changed weights, not the network size. It does not by itself make
the model faster. Inference optimization and hosted GPU latency require separate
measurements after accuracy is acceptable.

## Reproduce

From the repository root, with a fresh output directory:

```powershell
.\.venv\Scripts\python.exe data_prep/evaluate_annotation_candidate.py --snapshot datasets/ball_annotations/snapshots/d8904b17a4dd4dc58cbaaf50ed8c6441 --candidate results/ball_training/kaggle_round3_20261209/weights/best.pt --baseline results/ball_training/friend_candidate_20261208/weights/best.pt --base models/yolo26s.pt --output results/ball_training/round3_detection_recheck

.\.venv\Scripts\python.exe data_prep/evaluate_tracking_candidate.py --snapshot datasets/ball_annotations/snapshots/d8904b17a4dd4dc58cbaaf50ed8c6441 --source sessions/videos/Phoenix_Premier_League_Season_3_Final_Ganesh_Gladiators_Vs_Shripad_Strikers_00-05-00-00-08-00.mp4 --candidate results/ball_training/kaggle_round3_20261209/weights/best.pt --baseline results/ball_training/friend_candidate_20261208/weights/best.pt --base models/yolo26s.pt --output results/ball_training/round3_tracking_recheck
```

The tracking evaluator also accepts `--only kaggle --color-mode any` for a
separate color-filter diagnostic. Neither evaluator trains, buys compute or
uses Kaggle quota. Regression checks: 53 unit tests passed; the running app's
model selector and API schema accept `kaggle-round3`.
