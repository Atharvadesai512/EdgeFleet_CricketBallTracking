# COCO round 4: train from the strongest tested base

This experiment starts from the original `models/yolo26s.pt` COCO checkpoint.
It reuses the verified round 3 annotations, preserves the same recording split,
and saves a new candidate. Preparing the package does not train the model or
replace the current app detector.

## Fixed inputs

Snapshot: `d8904b17a4dd4dc58cbaaf50ed8c6441`.

| Set | Frames | Ball visible | Ball absent |
|---|---:|---:|---:|
| Training: existing day and night recording groups | 490 | 180 | 310 |
| Validation: separate Phoenix recording | 96 | 79 | 17 |

The 164 night-time examples remain training data. No final-test footage has
been supplied. Reusing these labels with a different starting checkpoint is a
new warm-start experiment, not a new independent dataset.

## Preserve the useful pretrained classifier

The installed/pinned Ultralytics 8.4.227 version remaps classification-head rows
by matching class names when changing the class count. COCO calls its ball
class `sports ball` (index 32); earlier custom datasets used `ball` (index 0).
Those names do not match in the library's transfer code.

The trainer now retains the seed's existing ball-class name. For COCO training,
our single class is named `sports ball`, index 0. For existing custom checkpoints,
it stays `ball`. Bounding-box labels remain class 0 in either case. The tracker
already recognizes both names.

The packager constructs a one-class model without training and verifies exact
transfer of COCO's ball-class weights and biases in both detection branches.
This tests the actual installed implementation rather than assuming that all
pretrained classifier weights were retained. It does not prove a tracking gain.

## Training and evaluation

The training recipe remains 30 requested epochs, 960 input, GPU 0, batch 4,
AdamW, learning rate 0.0005, seed 42 and patience 10. Existing focused positive
crops and mild blur are retained. Validation images are not augmented.
Periodic checkpoints are preserved. Actual stopping time depends on validation.

Class naming and the COCO seed differ from round 3. The original seed's SHA-256,
class name, recording groups and training source hashes are saved with weights.
GPU requests fail clearly if CUDA is unavailable; the notebook does not fall
back to CPU or purchase compute.

After training, the notebook compares the COCO base and candidate on the same
96 validation images at the same resolution and confidence thresholds. COCO
class 32 and candidate class 0 are normalized as the same ball class for scoring.
The explicit hue filter is disabled (`any`). The model still uses learned RGB
appearance; this does not make it inherently color-independent. Training with
diverse real ball colors and lighting remains necessary for broader claims.

The ZIP includes raw predictions, correct/misplaced box counts and precision/
recall diagnostics. An evaluation failure is recorded without discarding trained
weights. Detector results do not automatically promote a checkpoint: complete
tracking on the original source video is a separate required comparison.

`evaluate_tracking_candidate.py` now accepts `--matched-imgsz` and
`--matched-confidence` to remove the earlier resolution/threshold differences
between COCO and custom-model tracking checks. Use `--color-mode any` for this
experiment. Interpolated positions do not count as measured detections.

The saved pretraining reference uses the original Phoenix source frames
1944–2039, COCO at 960/0.10, and `any` color mode. It correctly tracks **41 of
79 ball-visible frames**, with zero incorrect observed frames in that interval.
This is an existing-weights configuration result, not a trained round 4 result
or general accuracy claim. Earlier COCO results used 1280/0.06 and the lime
filter, so that comparison changes several settings. The future candidate must
be compared against this matched reference. Full traces and statistics are in
`results/free_gpu_coco_round4_20261209/pretraining_tracking_baseline/`.

## Package and run

Prepared files are in `results/free_gpu_coco_round4_20261209/`:

- `train_coco_ball_round4.ipynb`: import into a fresh private Kaggle notebook.
- `ball_dataset_coco_round4.zip`: upload as its only private ball-dataset input.
- `verified_manifest.json`: counts, seed transfer proof and fingerprints.

Use the available GPU accelerator and enable Internet for the pinned package
installation. Run all notebook cells. Check **VERIFIED COCO ROUND 4** before
training starts. The notebook rechecks the package immediately before training,
rejecting older exports, altered images/labels and swapped starting weights.

Download the complete `ball_training_results_coco_round4_*.zip`, then select
**Stop session** and wait for **Session off**. Keep the notebook and input private.
Bring the results ZIP back for full tracker evaluation before replacing weights.

This computer has no CUDA GPU and no configured Kaggle API credentials.
Browser automation could not verify the allowed URL and stopped, so the GPU run
must be started manually. No new GPU training has run during package preparation.

To reproduce packaging with a fresh output directory:

```powershell
.\.venv\Scripts\python.exe data_prep/prepare_coco_training.py --snapshot datasets/ball_annotations/snapshots/d8904b17a4dd4dc58cbaaf50ed8c6441 --weights models/yolo26s.pt --output results/coco_round4_new_export
```

The packager leaves existing snapshots, annotations, archives, model weights
and saved analysis sessions intact. Generated training inputs remain excluded
from Git.
