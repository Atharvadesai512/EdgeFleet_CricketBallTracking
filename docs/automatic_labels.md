# Training on existing video with automatic labels

The offline tools use local Studio weights, the CUDA device at index 0, saved uploads, the verified TURF_PROJECT snapshot and the dashboard annotations. They write a separate experiment directory and leave active model selection unchanged. The original batch has a [preview](../results/auto_labels_01/index.html) and a [comparison](../results/auto_labels_01/report.md) on this workstation.

## Source plan

Use a fresh directory for new videos, changes to calibration or a new detector. The local file `results/auto_labels_01/plan.json` records the first batch. Each row specifies a basename in `sessions/videos` as `file`, its SHA-256 digest as `key`, the shared recording identifier as `group`, and one of `train`, `val`, `diagnostic`, `test` or `skip` as `role`. Include the matching saved camera geometry as `calibration` if available. Leave out `saved_job` to scan from source. The pipeline can also reuse a full saved detector run after verifying the source hash, model hash, status and frame sequence.

Store identical uploads once. Put excerpts, alternate encodes and camera views from one session in the same group. Mark reserved sessions as test. The scanner skips test and skip entries entirely. Mark a duplicate view with `exclude_samples` set to true if it should be scanned without contributing training boxes. Keep the dashboard's test reservations in place. Hash equality alone cannot identify re-encoded footage.

## Reproduce the conservative trial

Run these PowerShell commands from the project root with the Python environment activated. Use a new output name on each run. The example reuses the existing batch plan and traces. Omit the first two Python commands when the label JSON is already current.

```powershell
$batch = "results/auto_labels_01"
$trial = "results/auto_trial_replay"
$turf = Join-Path $HOME "Downloads/TURF_PROJECT"
$master = Join-Path $turf "datasets/ball_master"
python -m data_prep.auto_labels $batch
python -m data_prep.auto_labels $batch --labels
python -m data_prep.train_auto_labels $batch $master $trial --head-only --lr 0.000045 --epochs 8
python -m data_prep.score_auto_candidate $trial
python -m data_prep.benchmark_auto_candidate $turf $trial
python -m data_prep.benchmark_auto_track $batch $trial
python -m data_prep.export_auto_review $batch $trial
```

The last two commands refresh the batch's recorded-track comparison and gallery. Pass multiple trial directories to `benchmark_auto_track` to compare them on the same labeled recordings. The separate `python -m data_prep.score_auto_candidate $trial --held-test` command scores the locked candidate on the legacy evaluation files. It does not touch the reserved dashboard upload. Keep test scores out of epoch selection.

## Reading the outputs

- `balls.csv` contains candidate positions in source pixels. Only rows marked `used_for_training` entered the experiment. Their normalized YOLO labels and training images share a stem under the trial's `data/labels/train` and `data/images/train` directories.
- `bounces.csv` records unverified first contacts and unresolved turns. A missing contact or an unobserved ball cannot supply a training negative. Frame indices start at zero.
- `validation.json` scores full-frame detection proposals. `recorded_tracks.json` scores the measured primary path on labeled validation frames after recording replay. `contacts.json` scores the existing contact windows. Compare all three because improving raw detection alone can reduce track coverage.
- `selected.pt` and `selected.temporal.json` form a candidate pair. Automatic labels never become human review evidence or authorize deployment.
