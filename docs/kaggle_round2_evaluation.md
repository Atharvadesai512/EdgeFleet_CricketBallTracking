# Kaggle round 2 checkpoint: imported, not promoted

Imported on 9 December 2026 from `ball_training_results_lime_a20f9e99.zip`.
The original archive and existing checkpoints are preserved. Model files,
training history, arguments, plots, source lineage and an import manifest are in
`results/ball_training/kaggle_candidate_20261209/` (local, excluded from Git).

The app offers **YOLO26s · Kaggle round 2 (candidate)** under Tracking model and
ball colour. Its identifier is `kaggle-round2`. It uses 960 input and confidence
0.10, matching the earlier fine-tune's tracking settings. It is an experimental
comparison option; the default and future training seed have not been replaced.
New tracking jobs record a checkpoint SHA-256 fingerprint for reproducibility.

## What the GPU run trained

- Warm start: friend's YOLO26s ball checkpoint.
- Training: 326 original frames, plus 92 focused crops; 46 crops mildly blurred.
- Validation: 73 consecutive turf.mp4 frames, 46 with a visible annotated ball.
- The newly labelled turf frames were held out and were **not training images**.
- Early stopping: completed 15 epochs; selected the best checkpoint at epoch 5
  using the framework's box-detection fitness. The highest reported mAP50 was at
  epoch 10, but intermediate epoch-10 weights were not included in this archive.

The checkpoint was checked with Torch's restricted loader, allowing only known
NN classes from the installed Torch and Ultralytics packages. Its tensors are
finite, its single class is `ball`, and its known training recordings do not
overlap the frozen validation recording. The source archive's import manifest
records file hashes. Scripts from the archive were not executed.

## Same-frame comparison

Frozen snapshot: `69ffcb48909941c194b757b9015a00da`.
Source frames 5395–5467 inclusive (89.9–91.1 seconds), one camera/flight.

Local full-frame prediction used the same 960 input size and production-style
preprocessing for all models, batch lists capped at two images, CPU, and four
Torch threads. Ball classes are normalized (`ball` / COCO `sports ball`).

At confidence 0.10, before appearance filtering:

| Detector | Correct boxes, IoU ≥0.5 | Other boxes at this criterion | Ball-centre coverage |
|---|---:|---:|---:|
| Earlier friend fine-tune | 19 / 46 | 5 | 19 / 46 |
| Kaggle round 2 | 11 / 46 | 7 | 13 / 46 |

Ball-centre coverage requires the detected center to lie in the saved ball box
expanded by four source pixels. A loose or shifted box can cover the center
while failing the stricter overlap criterion. Duplicate boxes count as false
positives. This inference comparison is not a bit-for-bit reproduction of the
Kaggle validation pipeline; its complete predictions and additional thresholds
are in `evaluation_batched/`. No threshold was automatically changed from these
validation results.

## End-to-end tracker

Same source interval and current full-flight-v5 tracker, lime appearance checks,
adaptive crops, recovery passes and smooth display. Fine-tunes use 960/0.10;
COCO uses its current app settings, 1280/0.06. Both input size and confidence
therefore differ for COCO; this comparison checks the practical current settings.

| Model | Correct observed frames / 46 | Incorrect observed frames | Estimated short-gap positions | Bounce candidates |
|---|---:|---:|---:|---:|
| Earlier friend fine-tune | 12 | 0 | 3 | 1 |
| Kaggle round 2 | 12 | 0 | 7 | 0 |
| Current COCO setting | 16 | 0 | 4 | 1 |

Estimated/interpolated positions do not count as observed detections. More
estimated positions are not evidence of better detection. Bounce candidates
are not independently verified ground contacts. This is one short validation
flight used for model selection; it cannot establish general accuracy or speed.
Detailed traces, videos and statistics are in `tracking_comparison/`.

## Decision and next training round

Keep the current default. Retain the new checkpoint for explicit experiments;
it has not demonstrated better detection or tracking on this comparison.
Continue warm-starting from the earlier friend checkpoint for now.

To teach the model the newly labelled night-time examples, add ball-flight labels
from another independent recording group first. Then freeze a new split that
uses the turf examples for training and reserves the new recording for validation.
Verify the split report rather than assuming a particular recording is held out.
Keep another entirely new recording outside both sets for final evaluation.
Avoid reusing a starting checkpoint's training sources as validation.

Prioritize release/hand overlap, distant flight, blur, bounce, bat contact and
outgoing shots, including lighting/camera variation. Simply forcing more epochs
on the same daytime footage does not supply those missing examples.

## Reproduce the frame evaluation

From the project folder:

```powershell
.\.venv\Scripts\python.exe data_prep/evaluate_annotation_candidate.py --snapshot datasets/ball_annotations/snapshots/69ffcb48909941c194b757b9015a00da --candidate results/ball_training/kaggle_candidate_20261209/weights/best.pt --baseline results/ball_training/friend_candidate_20261208/weights/best.pt --base models/yolo26s.pt --output results/ball_training/round2_recheck
```

Choose a fresh output folder; previous reports are not overwritten. This runs
CPU evaluation only, uses no Kaggle quota and does not train or promote weights.
