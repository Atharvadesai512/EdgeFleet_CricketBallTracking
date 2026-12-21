# Underarm temporal detector experiment

The app's current detector remains YOLO26. This separate experiment uses the
RGB multi-frame heatmap network from [TrackNetV3](https://github.com/qaz812345/TrackNetV3),
MIT licensed. The pinned original model and license are in
`third_party/tracknet_v3/`. Underarm cricket is a new training domain; the
badminton checkpoint is not a trained cricket detector.

Our bridge trains the heatmap detector only. It does not claim to reproduce the
full upstream background, augmentation, ensemble and InpaintNet pipeline.
Predicted heatmaps localize image-plane ball centers, not physical bounce
contacts, radius, depth, speed or world coordinates. It is not enabled in the
webpage until a cricket checkpoint passes a comparison on unseen recordings.

## Current frozen pilot, 9 December 2026

`datasets/tracknet_pilot_20261209/` contains a copy of saved exact-frame labels.
It leaves annotation originals and sessions untouched. Three-frame RGB input:

| Split | Exact frames | Consecutive windows | Recording groups |
|---|---:|---:|---:|
| Train | 317 | 315 | 1 |
| Validation | 5 | 3 | 1 |

Four older labels without exact-frame alignment are excluded. This is a smoke
test/pilot, not enough validation to select a production detector. Adjacent
windows overlap heavily; 315 windows do not represent 315 independent examples.

## Add useful labels first

In `/app/annotate.html`, label consecutive frames through a complete visible
flight: release, approach, bounce, bat contact and outgoing shot/roll. Aim first
for 10–20 different complete flights from 5–10 independent recordings, covering
day/night, distance, occlusion, motion blur and different cameras. These are
collection targets, not accuracy guarantees. Include hard negatives such as
lime equipment and yellow stumps. Keep clips from the same match/camera session
in the same recording group and keep a third group untouched for final testing.

Draw the ball including visible blur, not the hand, bat or shadow. Save an
explicit no-ball frame only when absent/fully hidden. Uncertain frames can be
skipped: the exporter breaks sequences at unknown frames and never invents
negative labels. Bounding boxes are converted to center points for heatmaps.

## Export a fresh snapshot

Run from the project folder using the existing environment. Choose a new output
folder each time; the exporter refuses to overwrite snapshots.

```powershell
.\.venv\Scripts\python.exe data_prep/export_tracknet.py --output datasets/tracknet_next --seq-len 3
```

`sequences.json` preserves original frame numbers, visible/absent labels and
recording identity. `split.json` reports counts and any excluded labels. Whole
recording groups stay separate; a one-recording temporal split is rejected.
For an eight-frame model, export `--seq-len 8`; the current five-frame validation
run would then be insufficient and training would correctly refuse to proceed.

## Train a separate candidate on the friend's GPU

Copy the snapshot plus `data_prep/train_tracknet.py` and
`third_party/tracknet_v3/{model.py,LICENSE,README.md}` while preserving folders.
Use the same CUDA-enabled PyTorch environment already used for YOLO training;
the bridge needs torch, numpy and opencv-python. It has no cloud charges.

```powershell
.\.venv\Scripts\python.exe data_prep/train_tracknet.py --dataset datasets/tracknet_next --output results/tracknet/underarm_candidate_01 --device cuda:0 --epochs 30 --batch 2
```

Without `--init`, this trains from random initialization. Prefer transfer from a
verified official checkpoint, obtainable from the upstream repository's model
link, once ready to compare:

```powershell
.\.venv\Scripts\python.exe data_prep/train_tracknet.py --dataset datasets/tracknet_next --output results/tracknet/underarm_transfer_01 --device cuda:0 --epochs 30 --batch 2 --init path/to/official_tracknet.pt --backbone-only
```

`--backbone-only` explicitly transfers only shape-compatible layers. Input/output
layers can differ because our RGB/sequence configuration differs from the
released checkpoint. The skipped layers are listed in `initialization.json`.
The exact original checkpoint configuration is required for a full strict load.
Weights are loaded in PyTorch's tensor-only mode. A checkpoint's known prior
training recordings may not become the new validation recordings.

Defaults are 512×288, three frames, full float32 and batch two. If GPU memory is
insufficient, use `--batch 1`. Resolution is selectable in multiples of eight;
higher resolution may help distant balls but costs memory/time. These settings
need benchmarking on the training laptop, not a promised latency.

Send back the entire result folder, especially `best.pt`, `last.pt`,
`results.csv`, `dataset_split.json` and `initialization.json`. These are TrackNet
checkpoints and must not be loaded as YOLO weights. The bridge records loss,
visible-ball recall within five **resized-image pixels**, and false positives
on explicitly absent validation frames. Empty false-positive rate means there
were no negative examples; it does not mean perfect performance. Use untouched
full-flight clips to compare ball misses, false tracks, longest gaps, identity
switches and end-to-end runtime before integrating a candidate into the app.
