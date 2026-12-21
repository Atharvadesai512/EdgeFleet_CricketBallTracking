# Public-cricket to turf curriculum: returned Kaggle candidate

The returned `ball_training_results_turf_5758a543.zip` was imported on 9 December
2026 into `results/ball_training/public_curriculum_round5_20261209/`. The source
archive remains in Downloads and was not modified. Its ZIP CRC check passed. The
Stage 1 and Stage 2 stripped weights passed the restricted Torch loader and
finite-tensor checks. Five periodic weights were exported into separate,
inference-only copies with the audited Ultralytics configuration namespace.

The archive SHA-256 is
`cb5032cabfee1002286dc1614525c62735a0b6432fd9ec1279f348460ff62ca0`.
`import_manifest.json` records extracted file hashes. The returned snapshot
metadata reports 490 turf training frames (180 ball, 310 absent), with 96 Phoenix
validation frames (79 ball, 17 absent). The Stage 2 lineage names only the turf
day/night training groups; Stage 1 names the separate public cricket-ball source.
The complete tracker evaluator also confirmed that the original Phoenix video
hash matches the validation labels and is not in the recorded training groups.

## Provenance caveat

The returned `training_package.json` differs from the locally prepared package
in exactly one entry: the recorded SHA-256 of `train_ball_yolo26.py`. The
prepared package records
`1a66a0439e8df83581f0d0d30be8142d5ddca28dd743a2fa671d7eb32f7ad483`;
the returned package records
`5a27805f8b35f5ae429e701f5d9ec33ea7ce3857193c48516bec37f0c525c416`.
The returned ZIP does not include that modified training script. All other
package entries, including the annotation hashes, match. The exact Kaggle-side
training code therefore cannot be independently reconstructed from this ZIP.
This is an additional reason to keep the result as an experiment.

## Kaggle full-frame detector comparison

These figures come from the ZIP's `matched_detector_comparison/comparison.json`,
on the 96 Phoenix validation frames, 960-pixel input, confidence 0.10, any ball
colour. Correct boxes use IoU at least 0.5. False boxes include extra or
misplaced detections; they are not the same measure as incorrect tracker paths.

| Model | Correct boxes / 79 ball frames | Other boxes | Ball-center coverage / 79 | Absent frames with detections / 17 |
| --- | ---: | ---: | ---: | ---: |
| Original COCO | 15 | 27 | 36 | 0 |
| COCO round 4 | 9 | 3 | 9 | 0 |
| Public Stage 1 | 20 | 246 | 22 | 17 |
| Turf Stage 2 | 22 | 46 | 24 | 3 |

Stage 2 has more IoU-correct boxes than COCO at this operating point, but also
more false boxes and less ball-center coverage. Stage 1 has many false boxes on
both ball-present and ball-absent frames. These detector results alone do not
establish tracking quality.

## Complete tracking on the original Phoenix video

The local `evaluate_tracking_candidate.py` processed source frames 1944–2039,
inclusive, with the same full tracker, 960-pixel input, confidence 0.10 and
`any` colour mode. A correct observed frame requires a primary-path detector
measurement within the saved ball box plus four source pixels. Interpolated
positions do not count. COCO and round 4 are earlier matched-profile reference
runs on this same source and labels; their wall times are not a controlled speed
comparison.

| Model | Correct observed frames / 79 | Incorrect observed frames | Interpolated positions | Bounce candidates |
| --- | ---: | ---: | ---: | ---: |
| Original COCO reference | 41 | 0 | 14 | 1 |
| COCO round 4 best | 39 | 0 | 16 | 1 |
| Curriculum Stage 2 best | 32 | 0 | 21 | 0 |
| Stage 2 epoch 5 | 5 | 0 | 0 | 0 |
| Stage 2 epoch 10 | 24 | 0 | 3 | 0 |
| Stage 2 epoch 15 | 4 | 0 | 0 | 0 |
| Stage 2 epoch 20 | 27 | 0 | 25 | 0 |

The curriculum best adds two correctly observed frames that COCO misses, but
COCO correctly observes eleven frames that it misses. The curriculum run found
no bounce candidate. The COCO and round 4 bounce candidates have no independent
contact-frame annotation, so bounce localization cannot yet be ranked.

The Stage 2 best tracking video and trace are under `tracking_best/`. A separate
`preview_curriculum.mp4` has browser-compatible H.264 encoding and 96 frames.
The periodic-checkpoint videos, traces and comparison reports are under
`tracking_epoch5/`, `tracking_epoch10/`, `tracking_epoch15/` and
`tracking_epoch20/`. Raw training checkpoints and exported inference copies are
under `weights/`.

## Decision

Do not promote the curriculum weights or change the app's default model. The
original COCO checkpoint remains the strongest verified tracker on this
validation flight. The returned candidate has worse measured tracking coverage,
more raw detector false positives at the matched threshold, no bounce candidate,
and incomplete training-script provenance. No independent final-test recording
or labeled bounce contact is available. The saved weights remain available for
future controlled experiments; importing this archive ran no new training.
