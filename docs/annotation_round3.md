# Round 3: learn from the night-time footage

This round fixes recording roles before annotation or GPU training. The previous
73 night-time labels move into **training**. They are not thrown away or relabelled.
No model is trained automatically by importing videos or opening this page.

## Source audit

The user confirmed `d3.mp4` contains other moments from the same session as
`d1.mp4`/`d2.mp4`. It shares their daytime turf/broadcast view and is grouped with
them. The user also confirmed the turf recordings belong together, with lighting
variation. They are kept in the same night-time group. Different filenames,
deliveries or lighting do not make clips from one session independent datasets.

The Downloads copy of `turf2.mp4` is byte-identical to the existing library copy:
SHA-256 `1c28d313dcea163c5865aff6035cbac6a748ad40ebf8ad05eb1fd9860dea0943`.
The existing copy is reused. `d3.mp4` is copied into the library without changing
the original. Its SHA-256 is
`9c162c374b6dcfda30f6c1f3689ff752951b9078167e5955be96f3fdb6792398`.

| Recording/session | Role for this round |
|---|---|
| d1, d1_1, d2, d3 | Training: daytime session |
| turf, turf_1, turf2 | Training: night-time session |
| Phoenix Premier League recording | Validation: separate ground/camera footage |
| Another independent match/session | Final test still to be supplied |

The Phoenix footage is available in the library and has a visibly different
camera/ground setup. It has previously been reviewed in the app, so it is
validation, not a never-seen final test. Neither newly supplied file is labelled
as an independent final test. Other unassigned recordings stay out of exports.

## First annotation batches

1. **Training: turf2.mp4, 116.0–117.5 seconds.** A short underarm flight from
   release toward the near batter, with bounce and motion blur. Label the visible
   ball tightly, including its visible blur. This is a source-video window, not
   an automatically generated ball label.
2. **Validation: Phoenix, 32.4–34.0 seconds.** A release/flight/shot window from
   a different camera. These annotations measure the candidate and do not teach it.
3. **Additional training: d3.mp4, 2.9–4.9 seconds.** The bowler's delivery,
   approach to the batter and the keeper collecting the ball. Add further short
   training flights covering distant flight, hand/bat overlap and outgoing shots.

Use No ball visible only for an absent or fully hidden ball. Skip an uncertain
identity with +1 frame. Save advances one source frame; Stop keeps the cursor
and saved labels. The page displays the active recording's role and separate
training/validation counts. Its planned group is read-only.

## Locked export and training

The local plan is `datasets/ball_annotations/split_plan.json`, keyed by the
source file's SHA-256. Copies and renamed files keep the same role. A whole
recording group cannot simultaneously be train/validation/test. Explicit roles
take precedence over the former automatic 20% split.

Existing labels are preserved in the annotation store. In this round, all 399
existing labels are training labels, including the 73 formerly held-out night
frames. Validation starts empty; a training ZIP cannot be prepared until the
validation recording has visible-ball labels. The UI also disables export and
training while that requirement is missing.

After validation labels are saved, inspect the frozen export's `split.json`,
`split_plan.json` and `annotations.jsonl` before using Kaggle. Verify that turf
labels are `train` and Phoenix labels are `val`. Test/unassigned labels are
listed as reserved metadata only; their images/label files are not included in
the training package. Original annotations remain available locally.

Exports now include both `train_ball_on_kaggle.ipynb` and the Colab notebook.
Use the Kaggle notebook for the current free-GPU workflow. Warm start from the
earlier friend checkpoint, not the weaker round-2 candidate. New training runs
also retain periodic checkpoints for later evaluation. This does not trigger a
GPU run or change current tracker weights.

Checkpoint metadata now records training groups as well as source hashes. The
trainer rejects a validation group already used by the starting checkpoint,
including a different trim from that same session when the group is known.

The separate TrackNet exporter respects the same plan. Legacy datasets without
a saved plan retain their existing disclosed split behavior.
