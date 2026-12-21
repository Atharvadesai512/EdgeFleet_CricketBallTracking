# Cricket ball system: initial technical audit

Status: initial audit, 9 December 2026. No checkpoint has been promoted.

## Verified baseline and data

- Frozen turf snapshot `d8904b17a4dd4dc58cbaaf50ed8c6441`: 490 training frames (180 visible ball, 310 no ball), 96 Phoenix validation frames (79 visible ball, 17 no ball). The live annotation store contains the same 586 labels. `d3.mp4` is assigned to the training recording group but has no saved labels.
- Current COCO model: 41/79 correctly observed primary-path ball frames on the Phoenix flight; curriculum Stage 2: 32/79. Interpolated positions are excluded. See `public_curriculum_round5_evaluation.md`.
- Phoenix has been repeatedly used to select candidates. It is development validation, not an independent final test. No labeled ground-contact points or separate final-test recording are present in the reviewed snapshot.
- Local environment: PyTorch 2.15.0+cpu, Ultralytics 8.4.227, zero CUDA devices. GPU training cannot run locally in this environment.
- Returned curriculum package records a different `train_ball_yolo26.py` hash from the prepared package; the modified script is absent from the returned archive. Exact training provenance is therefore incomplete.

## Existing pipeline findings

- `umpire/ball_tracking.py` already performs full-frame detection, predicted crop searches, association, backward recovery, and separate rendering. The detector confidence is capped at 0.10 inside `track_clip`; changing the API confidence above 0.10 alone may not change the candidate set.
- `umpire/trajectory.py` already uses segmented Kalman filtering and backward smoothing. Its per-measurement noise is currently derived from box area and confidence with fixed constants; those constants have not been fitted to labeled localization residuals.
- `umpire/bounce_review.py` detects image-plane descent/rebound candidates and estimates contact uncertainty. Without contact labels, bounce timing and location accuracy cannot yet be measured.
- `umpire/clip_decision.py` contains REVIEW outcomes and a contact-uncertainty margin. Decision accuracy remains unmeasured because there is no labeled decision set.
- Current training adds 179 focused positive crops, 90 mildly blurred, to the 490 original turf training frames. This helps tiny-ball scale but remains supported by only 180 distinct positive turf frames.

## Priority and gates

1. Preserve the COCO default. Audit actual missed and false-positive frames on Phoenix, separating release, flight, bounce, and outgoing shot.
2. Label complete flights from `d3` and several independent sessions, with varied ball colours and lighting. Reserve a genuinely new session for final testing.
3. Add human-reviewed bounce frame/contact-point labels before tuning bounce or decision rules. Report pixel/frame errors and REVIEW rate, not only detection mAP.
4. Run bounded comparisons of 960 versus higher-resolution/tiled inference and mosaic/crop settings. Select by complete tracker coverage, false tracks, bounce localization, and end-to-end runtime. GPU trials require an external GPU runtime and a fixed budget.
5. Only promote a candidate when it beats COCO on independent complete flights without material false-track or bounce regressions. Record checkpoint, dataset hash, config, seed, and hardware.

This audit identifies measurement and data gaps. It does not claim that tuning or architecture changes have already improved the model.
