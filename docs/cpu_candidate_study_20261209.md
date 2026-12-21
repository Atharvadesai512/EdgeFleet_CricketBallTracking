# CPU candidate study: Phoenix development flight

This is an isolated experiment on the 96 labeled Phoenix frames. It does not
change the app, checkpoints, or production tracking thresholds. Source video
SHA-256 was checked against the frozen labels. Raw ball candidates from COCO
and the curriculum Stage 2 checkpoint were cached at confidence 0.01, 960
input, NMS IoU 0.7, maximum 100 detections. The cache contains post-NMS boxes,
model hashes, source frame indices, timestamps, confidence, original coordinates,
IoU, center error and per-frame CPU inference time.

Artifacts: `results/ball_training/cpu_candidate_study_20261209/metadata.json`,
`detections.jsonl`, `threshold_results.csv`, and `frame_failures.csv`.
Reproduce with `python -m data_prep.cpu_candidate_study --help` from the project
root. Use `--from-cache` for repeatable threshold analysis without inference.

## Matched cached-prediction sweep

The CSV records all 36 combinations: nine confidence thresholds for COCO,
Stage 2, a duplicate-suppressed union, and COCO-first fallback. A true positive
requires IoU at least 0.5 with the single annotated ball. Duplicate suppression
uses box IoU 0.5. The two models' confidence values are not calibrated to each
other; sorting scores across models for duplicate suppression is experimental.

| Method at confidence 0.10 | Correct frames / 79 | Other boxes | Precision | Recall | F1 | Mean model inference seconds/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| COCO | 17 | 28 | 0.378 | 0.215 | 0.274 | 0.356 |
| Stage 2 | 22 | 53 | 0.293 | 0.278 | 0.286 | 0.287 |
| Union | 25 | 82 | 0.234 | 0.316 | 0.269 | 0.643 |
| COCO-first fallback | 18 | 49 | 0.269 | 0.228 | 0.247 | 0.643 |

At its best F1 among these tested confidence thresholds, Stage 2 at 0.15
achieves 16 correct frames, 3 other boxes, precision 0.842 and recall 0.203.
The union has more detections but no operating point that establishes a
superior complete tracker. These cached-prediction figures differ from the
Kaggle report because the CPU cache deliberately starts at confidence 0.01,
uses a specific NMS setting, and reruns prediction locally. They are not
substitutes for the 41/79 versus 32/79 complete-tracker comparison.

## Frame-level failure analysis

`frame_failures.csv` joins cached candidates to the previously saved
complete-tracker traces. Correct tracker observation uses ball-center within
the annotation box plus four pixels, matching the existing tracker evaluator.
On the 79 ball-positive frames:

| Reason | COCO | Stage 2 |
| --- | ---: | ---: |
| Correct primary-path observation | 41 | 32 |
| No correct cached candidate at confidence 0.10 | 34 | 44 |
| Correct cached candidate but unconfirmed or unassociated | 4 | 2 |
| Correct cached candidate absent from tracker search trace | 0 | 1 |

The last two reasons are *diagnostic categories*, not proven internal branch
causes: the saved trace does not expose every rejection decision. Motion phase
is recorded as `unlabeled` rather than inferred without human ground truth.
The CSV retains each target box/center, best raw detection, selected primary
observation and its IoU for manual review.

Among COCO's 38 frames without a correct observed track, Stage 2 had a
correctly placed full-frame cached box in 12 frames at confidence 0.01, but
only 2 at confidence 0.10 under the stricter IoU-0.5 criterion. These are
candidate opportunities, not achieved tracking recoveries. The existing
tracker also uses focused crops, so its 41 observed frames exceed the cached
full-frame detector's 17 IoU-correct frames.

## Constraints and next gates

- The cache is post-NMS. Changing NMS IoU cannot be evaluated from it; those
  settings require new inference. The requested NMS sweep was not run.
- The union and fallback are offline detector experiments, not integrated
  tracking pipelines. Their false-box counts and doubled inference cost do
  not justify enabling them in the app.
- Tracker hyperparameters, ROI sizes, and Kalman variants require complete
  reruns or a tracker that consumes cached candidates; they are not measured
  by this threshold CSV.
- No human-labeled motion phases, release frames, bat contacts or bounce
  contact points exist for this flight. Their errors cannot be measured yet.
- Phoenix is development validation. Do not claim these results generalize to
  new turfs, or promote a model without independent recording-level tests.
