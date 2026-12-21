# Optional public-ball pretraining

This is a candidate experiment. The running app still uses its selected detector.
The frozen turf snapshot is never edited, and public images are never appended to it.

## Inputs and stages

| Stage | Training images | Validation images | Starting weights | Learning rate |
|---|---|---|---|---|
| 1: public pretrain | Audited ball-positive images from the public YOLO **train** split | Original Phoenix turf validation frames | Original COCO `models/yolo26s.pt` (class 32 sports ball) | `0.0005` |
| 2: turf fine-tune | Frozen turf **train** split, including ball-absent hard negatives, plus focused ball crops and mild blur | Same original Phoenix turf validation frames | Best Stage 1 checkpoint | `0.0001` |

Both stages use 960-pixel input by default. The public-data cleaner copies only valid ball labels, remaps them to class 0 `sports ball`, and drops images with missing, corrupt, tiny, elongated, out-of-frame, or oversized ball boxes. It does not turn public non-ball images into negatives, since an omitted ball label could be a false negative. Its audit manifest records source hashes and the exact number of images/boxes retained.

The public dataset is **not included** in our package. Inspect the dataset's class map and license before attaching a copy. The cleaner accepts either a `data.yaml` export or an older `classes.txt` export with `train/images` and `train/labels`; it uses only the train images in either case. Public datasets can have inconsistent boxes or views unlike our turf footage; passing the automatic checks is not an accuracy endorsement. The program rejects exact image duplicates between cleaned public training data and turf validation frames. Near duplicates and mislabeled examples still need human review.

## Build the Kaggle package

From the repository root on a machine with the existing Python environment:

```powershell
.\.venv\Scripts\python.exe data_prep/prepare_coco_training.py `
  --snapshot datasets/ball_annotations/snapshots/d8904b17a4dd4dc58cbaaf50ed8c6441 `
  --weights models/yolo26s.pt `
  --round4-weights results/ball_training/coco_round4_20261209/tracking_candidate.pt `
  --curriculum --epochs 30 --stage1-epochs 12 --imgsz 960 `
  --output results/ball_training/public_curriculum_round5_v2
```

This only packages and fingerprints the immutable turf snapshot, two reference checkpoints, training code, and a notebook. It does not run training. Choose a new output directory for each package.

## Run on Kaggle

1. Import `train_ball_curriculum.ipynb` into a **private** Kaggle notebook. Attach `ball_dataset_curriculum.zip` and the external YOLO cricket-ball dataset as two private inputs. Keep any personal turf footage and labels private.
2. Enable the available GPU and Internet. In the notebook's public configuration cell, set `PUBLIC_ROOT` to the attached public dataset root containing either `data.yaml` or `classes.txt` plus `train/images` and `train/labels`, `PUBLIC_BALL_CLASS_ID` if the class name is ambiguous, `PUBLIC_SOURCE_NAME`, and the actual verified `PUBLIC_LICENSE` or permission. The cleaner requires the public image directory to stay inside that input root. On Kaggle's account-qualified mounts, the example dataset root is `/kaggle/input/datasets/kushagra3204/cricket-ball-dataset-for-yolo/cricket_ball_data`; always inspect the attached Input paths rather than assuming the short slug path.
3. Run the cells in order. Check the package fingerprint and printed public-data audit before Stage 1. Stage 1 and Stage 2 each save separate best weights and a lineage sidecar. A final cell compares raw detectors at the same settings on Phoenix frames and packages the complete Stage 2 result ZIP.
4. Download the ZIP, then stop the Kaggle GPU session. A failed or interrupted training run has not improved the active app.

Kaggle availability and quotas are controlled by Kaggle. This notebook uses one GPU and does not buy compute.

## Promotion gate

The notebook comparison measures **raw ball detection on Phoenix**, not full tracking or bounce accuracy. The Stage 2 checkpoint stays a candidate. Before recommending it for the app, evaluate Stage 2, original COCO, and round 4 epoch 12 on identical untouched turf clips with the same frame ranges, input size, threshold, color mode, and tracking settings. Measure:

- correct observed ball-frame coverage, excluding estimated gaps;
- false-positive tracked frames on ball-absent footage;
- bounce localization error against manually reviewed source-frame contacts and ground points.

Stage 2 must beat **both** reference models on all three measures, including a separate recording session that was not used for Stage 1, Stage 2, validation, or tuning. We currently have no independent ground-truth bounce set, so there is no valid promotion result yet. The notebook writes `promotion_allowed: false` and never changes the app's model setting.

Existing [COCO round 4 evaluation](coco_round4_evaluation.md) remains the reference context, but its previous runs cannot substitute for a matched three-model bounce benchmark.
