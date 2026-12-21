# COCO round 4: trained candidate and matched tracking comparison

Returned archive: `ball_training_results_coco_round4_3bb0ff66.zip`.
Imported on 9 December 2026 into
`results/ball_training/coco_round4_20261209/`, without replacing earlier weights
or modifying annotations, sessions or the source archive.

## Verified training

The returned `training_package.json` exactly matches the fingerprinted package
prepared locally. Snapshot counts, training source hashes, recording groups,
starting checkpoint SHA-256 and the `sports ball` class name all match.

| Set | Frames | Ball visible | Ball absent |
|---|---:|---:|---:|
| Day/night training recordings | 490 | 180 | 310 |
| Separate Phoenix validation flight | 96 | 79 | 17 |

The 164 night-time examples were training data. Training also used 179 focused
positive crops, 90 mildly blurred. Phoenix validation images were not augmented
or used as training examples. No independent final-test recording is available.

Training completed 22 epochs with early stopping. The framework selected epoch
12 by its validation box-detection fitness. That epoch reports mAP50 0.32711 and
mAP50–95 0.10186. These metrics are not percentages of successfully tracked frames.
The original COCO sports-ball classifier row was retained as single class 0.

The stripped `best.pt` and `last.pt` pass the restricted Torch loader and finite
tensor checks. Periodic training checkpoints also contain the installed
`IterableSimpleNamespace` configuration container. A separate explicit export
allows that audited container, loads with `weights_only=True`, copies validated
EMA detector weights and removes optimizer/training-state payloads. The exported
copies pass the normal NN-only loader. Unknown functions remain rejected.
Original periodic files are preserved.

## Detector results from Kaggle

Both detectors use the same 960 input, confidence 0.10 and original validation
images. The evaluator normalizes COCO class 32 and candidate class 0 to one ball
class. No explicit colour filter is applied.

| Detector | Correct boxes at IoU ≥0.5 / 79 | Other boxes at this criterion | Precision | Ball-center coverage / 79 |
|---|---:|---:|---:|---:|
| Original COCO | 15 | 27 | 0.357 | 36 |
| Round 4, epoch 12 | 9 | 3 | 0.750 | 9 |

The fine-tune is more selective at this operating threshold. It produces fewer
incorrect/misplaced boxes, while also missing more ball frames in full-frame
prediction. Both detectors produced no above-threshold detections on the 17
absent-ball frames in this interval. These small counts do not establish broad
precision on other recordings.

The complete confidence sweep, predictions and mAP calculations are preserved in
`matched_detector_comparison/`. More accurate-looking bounding boxes or a higher
mAP across thresholds do not alone establish better tracking coverage.

## Complete tracker on the original source video

Phoenix frames 1944–2039 inclusive; full-flight-v5 tracker, adaptive crop search,
recovery passes, smooth display, 960 input, confidence 0.10, and `any` colour mode.
Both models therefore use the same settings. The original COCO reference is
preserved in `results/free_gpu_coco_round4_20261209/pretraining_tracking_baseline/`.

| Model | Correct observed frames / 79 | Incorrect observed frames | Interpolated positions |
|---|---:|---:|---:|
| Original COCO reference | 41 | 0 | 14 |
| Round 4 framework best, epoch 12 | 39 | 0 | 16 |

Only actual primary-path measurements retained by the fitter count as observed.
Their centers must lie within the saved ball box plus four source pixels.
Interpolated positions do not count as recovered detections. The tracker can
recover crop detections that full-frame prediction misses, which explains why
its coverage exceeds the full-frame detector numbers above.

Round 4's recovery pass adds 11 measured onset frames on this interval. These
are model measurements found retrospectively, not verified anatomical release
events. Its single bounce candidate is unverified and was not used to rank models.

Every returned periodic checkpoint was also evaluated with the same full tracker:

| Saved training epoch (one-based) | Correct observed frames / 79 | Incorrect observed frames |
|---|---:|---:|
| 1 (`epoch0.pt`) | 0 | 0 |
| 6 (`epoch5.pt`) | 14 | 0 |
| 11 (`epoch10.pt`) | 0 | 0 |
| 16 (`epoch15.pt`) | 30 | 0 |
| 21 (`epoch20.pt`) | 14 | 0 |

None beats the epoch-12 framework best for observed coverage on this interval.
That checkpoint is therefore the app's explicit round 4 comparison candidate;
the original COCO model remains the default.

The two models correctly observe 28 of the same frames. Round 4 adds 11 correct
frames that COCO misses, and COCO adds 13 that round 4 misses. This shows useful
complementarity; it does not establish the performance of an ensemble or justify
adding the counts together as an achieved tracking result. A combined detector
would need its own inference, association, false-positive and latency evaluation.

Both [round 4 playback](../results/ball_training/coco_round4_20261209/preview_round4.mp4)
and [COCO reference playback](../results/ball_training/coco_round4_20261209/preview_coco_base.mp4)
have browser-compatible H.264 encoding and 96 frames. These short previews are
validation artifacts, not new independent tests.

CPU timings are retained in the JSON reports. They come from separate runs with
different background load; they do not establish a speed advantage. GPU detector
timings in the notebook are also not complete upload-to-playback latency.

## App integration

The app offers `coco-round4` as **YOLO26s · COCO round 4 (tracking candidate)**.
Its `tracking_candidate.pt` and sidecar identify the selected evaluated weights;
`selection.json` records which checkpoint was selected. The default model stays
the original COCO checkpoint.

New analyses default to **Any colour**, as requested. This disables the explicit
hue gate; learned RGB appearance, confidence, shape and motion checks still
apply. The lime/yellow filter remains optional. Saved runs retain their actual
recorded settings. This does not establish equal accuracy for every ball colour.

COCO and YOLO26 custom candidates now use the matched 960/0.10 tracking profile.
The older COCO default was 1280/0.06 with the lime filter. The current profile
matches the 41-frame reference above; it is a configuration change, not new
weights or proof of a general gain across all videos. V2/V6 retain their
configured settings. New run metadata records the actual image size and
confidence, alongside the checkpoint fingerprint, for reproducibility.

This round does not justify automatically promoting a fine-tuned model. The
next accuracy work should target the remaining missed phases and be evaluated
across independent recordings. Repeating training on the same small set is not
a substitute for that evidence. No further GPU training was started while
importing or evaluating this archive.

## Reproduce the complete tracker comparison

Use the frozen snapshot, original source video, and fresh output directory:

```powershell
.\.venv\Scripts\python.exe data_prep/evaluate_tracking_candidate.py --snapshot datasets/ball_annotations/snapshots/d8904b17a4dd4dc58cbaaf50ed8c6441 --source sessions/videos/Phoenix_Premier_League_Season_3_Final_Ganesh_Gladiators_Vs_Shripad_Strikers_00-05-00-00-08-00.mp4 --candidate results/ball_training/coco_round4_20261209/weights/best.pt --baseline results/ball_training/friend_candidate_20261208/weights/best.pt --only kaggle --color-mode any --matched-imgsz 960 --matched-confidence .10 --output results/ball_training/round4_tracking_recheck
```

`epoch_tracking_comparison.json` records the additional periodic-checkpoint
comparisons with the same settings. Source frames, checkpoint hashes and trace
details are preserved in each run directory.

Verification: all 59 unit tests passed, including explicit namespace export,
rejection of unknown checkpoint functions, preservation of original weights,
new Any-colour defaults, and persistence of actual tracking settings.
