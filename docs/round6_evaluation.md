# Round 6 returned Kaggle model: matched evaluation

The returned `ball_training_results_round6_90883449.zip` was imported on 10 December 2026 into `results/ball_training/round6_20261210/`. The original archive remains in Downloads. The imported ZIP is complete (CRC check passed), contains the best, last, and periodic checkpoints, and has SHA-256 `6121fc889567312bb88530e7f533a83ea233153340e208c4896b84a9e57c7a81`. The returned `training_package.json` matches the locally prepared Round 6 package exactly. Restricted checkpoint loading and finite-tensor checks passed.

The frozen package contains 1,010 training frames (302 ball, 708 absent) from five recording groups, plus 96 Phoenix validation frames (79 ball, 17 absent) from a separate recording group. Training adds 300 positive crops and 150 mildly blurred crops; validation stays unaugmented. The run started from the original COCO YOLO26s checkpoint, used 960-pixel inputs and a 0.0005 initial learning rate, and stopped after 27 of 30 planned epochs. The saved `best.pt` corresponds to epoch 17. Kaggle reported precision 0.285, recall 0.570, mAP50 0.355 and mAP50–95 0.112 at that epoch. Those are training-framework validation metrics, distinct from the local comparisons below.

## Full-frame detector, matched settings

The local evaluator ran each checkpoint on all 96 original Phoenix validation frames at 960 pixels and confidence 0.10. A correct box has IoU at least 0.5 with the human label. The table uses raw detections; the evaluator's optional lime-appearance column is excluded so the comparison is not tied to ball colour. These are isolated-frame detector results, not end-to-end tracking results.

| Checkpoint | Correct boxes | Other boxes | Ball-center coverage / 79 | Absent frames with detections / 17 | Local mAP50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original COCO `models/yolo26s.pt` | 15 | 27 | 36 | 0 | 0.0753 |
| COCO round 4 best | 9 | 3 | 9 | 0 | 0.1338 |
| Round 6 best | 9 | 1 | 10 | 0 | 0.2245 |

Round 6 reduced false boxes and raised local mAP, but its full-frame recall remains low. The original checkpoint produces more candidate detections for the temporal tracker to join and reject. Zero detections on 17 ball-absent frames does not establish a low false-positive rate across other grounds and lighting.

## Complete tracker, matched settings

The same full tracker analyzed source-video frames 1944–2039 with 960-pixel input, confidence 0.10, and `any` ball-colour mode. A correctly observed frame requires a measured ball position inside the human-labeled box plus four source pixels; interpolated positions do not count. All candidates used the same tracker code and Phoenix labels.

| Checkpoint | Correct observed / 79 ball frames | Incorrect observed | Interpolated positions | Bounce candidates |
| --- | ---: | ---: | ---: | ---: |
| Original COCO | **41** | 0 | 14 | 1 |
| COCO round 4 best | 39 | 0 | 16 | 1 |
| Round 6 epoch 15 | 30 | 0 | 4 | 0 |
| Round 6 best (epoch 17) | 23 | 0 | 2 | 0 |
| Round 6 epoch 20 | 13 | 0 | 9 | 0 |
| Round 6 epoch 25 | 17 | 0 | 8 | 0 |
| Round 6 last (epoch 27) | 19 | 0 | 8 | 0 |

The Round 6 best checkpoint found 23 ball frames versus 41 for the original model, and yielded no bounce candidate on this interval. No ground-truth bounce-contact frame or position exists in this snapshot, so the one bounce candidate from the original checkpoint cannot be scored for localization accuracy. Periodic checkpoints were exported to separate inference-only copies for the comparison; the original trained files are preserved.

## Decision and next experiment

Keep `models/yolo26s.pt` as the app's default. Round 6 training completed, but none of its tested checkpoints improved the full tracking result on the held-out Phoenix interval. Higher isolated-frame mAP is insufficient for promotion when the tracker loses observed ball frames and its bounce candidate. Keep the Round 6 archive and weights as research artifacts.

The next useful training experiment is to inspect missed Phoenix ball frames and the training labels for small or blurred balls, then add targeted release, bounce, bat-contact, and outgoing-shot examples from **new** recording groups. Keep Phoenix out of training, and collect a different untouched recording plus human-labeled bounce-contact frames for final evaluation. Tune detection confidence and tracking jointly on a separate tuning split before making any production decision; this one validation interval cannot establish general performance.

Local reports: `results/ball_training/round6_20261210/matched_detector_comparison/comparison.json`, `matched_tracking_comparison/comparison.json`, and `tracking_epoch15/`, `tracking_epoch20/`, `tracking_epoch25/`, `tracking_last/`.
