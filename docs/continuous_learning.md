# Continuous learning for Adaptive

Studio watches saved feedback while the dashboard server is running. Every analysis still starts without a supplied bounce. A completed prediction alone never schedules training. Reviewing a result does not change an in-progress run.

## Giving feedback

| What you saw | What to save | Learning use |
| --- | --- | --- |
| The automatic first bounce was correct | Save this bounce frame | Positive contact example |
| The bounce frame or point was wrong | Step to the correct frame, select the contact and save | Location reference and evidence against a clearly mistimed turn |
| A hand, bat or return looked like a bounce | Reject the candidate, or mark a fielding throw | A rejected turn is a negative bounce example. Fielding plays are excluded. |
| The first bounce was missed | Add bounce from video and save the contact | Reference for evaluating missed contacts and finding the ball near impact |
| The line decision is independently known | Choose Bowler delivery and set the checked result when saving | Checks the geometric ruling on later validation replays |
| The whole trace is good | Tracking looks good | Records a clip rating. This creates no training boxes. |
| The ball was lost or the tracker followed the wrong object | Open a suggested frame or pause at the miss and label the frame | Saves a detector example in the recording's assigned split. A rating of Needs correction records the problem separately. |

**An empty frame means there is no visible ball.** A no-ball ruling and a rejected bounce both can contain a visible ball. Neither creates an empty detector label. Skip frames where visibility is ambiguous. A confirmed contact can supply a timing reference for bounce learning. The automatic YOLO worker uses explicit frame labels and the fixed verified seed. It excludes detector suggestions from training, validation and the training cache key.

## First-contact sequence model

The small classifier in `umpire/contact_sequence.json` uses six measured positions. It evaluates vertical speed before and after contact, acceleration, the visible lower edge or box base, sideways changes and the size of the rebound. Motion uses ball diameters per exposure. A score ranks candidate frames and cannot certify a delivery or a line decision. The detector, sequence classifier and review filter are separate models.

The initial fit used seven verified contacts on two eligible recordings and 84 nearby timings away from the marked contact. It excludes adjacent frames with ambiguous timing. Training reads manual timing references and explicitly reviewed contacts. Diagnostic extracts, other recording roles and locked tests stay out of the fit. The classifier can propose a review-only turn when an existing fit is missing. A sequence alone can also score a fielding return highly. Check the approach and camera geometry independently.

To reproduce the fit on this workstation, use the development trace folder containing `regression.json` and `ref_<index>.json`. The default review snapshot and source plan are local experiment files. Pin copies with `--feedback` and `--plan` when collecting new reviews. This command writes a separate candidate model.

```powershell
.\.venv\Scripts\python.exe -m data_prep.train_contact_sequence "$HOME/Downloads/TURF_PROJECT" results/flight_01 results/flight_01/candidate.json
```

## Finding missed deliveries

After a run, **Frames to check** shows up to eight source frames without requiring a rating. The queue prioritizes gaps immediately before potential contact, lost descents and truncated rebounds. It separates nearby suggestions, skips saved detector labels and omits recordings locked as tests. Open a frame to draw the tight ball box. If the detector missed the whole delivery, pause the original playback at a visible ball and use **Label the current frame**. The tracker needs some evidence of a flight to suggest a gap.

The live and recorded trackers share a rolling frame history. During a descent, the display can follow a compact moving spot for up to two frames. For a gap of one to four frames, a new contact candidate needs a measured descent, moving foreground inside the gap and two rising detections after the apparent contact. When only one rising point survives before a loss, the tracker instead requires five consecutive detections that agree with the source pixels. These additional candidates require review and never create a detector observation. The two frames needed to confirm a turn correspond to about 67 ms at 30 fps, plus capture and processing time. These checks use no additional YOLO inference.

## Automatic processing

The monitor checks for changes every two seconds and allows 15 idle seconds after activity or edits. A new camera or tracking job signals the isolated worker to stop at a checkpoint. Training checks between batches and validation checks between frames. The worker retries interrupted work during the next idle period. It also scans for changes when Studio starts. Keep the server running for automatic learning.

The worker deduplicates redraws and recording/frame labels. It fits a regularized logistic classifier using motion evidence from confirmed and rejected turns. The classifier can flag a suspect contact for review. It cannot authorize a ruling. The pitch geometry and original uncertainty checks still govern fair and no-ball decisions. A separate perspective check uses visible foreground edges and the change in blur to estimate turns across short gaps. These partial observations remain review-only.

When verified training labels change, a candidate YOLO26s starts from the local fine-tune and replays the verified seed training images plus the current training labels for two epochs. Repeated snapshots can reuse a cache keyed by the seed and labels. A poor detector can be held while a bounce-only update is tested with the active detector.

### Motion support for distant balls

With focused search enabled, the compatible 960-pixel detector keeps up to 16 full-view proposals from the same YOLO pass. A small learned model scores changes inside and around the box over three consecutive exposures. At least three consistent moving boxes are required to show a recovered path. Original confidence is preserved. A weak approach can support a review marker only when it aligns with an independent streak and four rising detections. A weak path alone cannot generate an automatic call.

The motion model uses no video identity, frame number, absolute position or venue calibration as an input. Its source hashes record training provenance. It is tied to the detector checkpoint digest. The feedback worker trains YOLO and the separate bounce review filter. A checkpoint change disables the supplemental scorer until a compatible scorer is fitted and checked. Missing weights leave ordinary tracking available. The job field `temporal_model_version` shows which scorer was used. A null value means it was inactive.

To reproduce the bundled scorer on the verified seed split, choose an unused output file and point the command at the original dataset root.

```powershell
.\.venv\Scripts\python.exe -m data_prep.train_temporal_detector "$HOME/Downloads/TURF_PROJECT" results/motion-candidate.json
```

The training command verifies the original manifest, recording roles, image digests and alignment with decoded frames. It writes a candidate without changing the running application. The bundled scorer is `umpire/temporal_model.json`. Keep validation and test matches outside training.

## Acceptance checks

* The active Adaptive version is the accuracy floor. A new version needs a strict measured accuracy gain with no regression in the compared metrics. Ties stay on the current version. Each run pins its version.
* Locked recording roles in `datasets/ball_annotations/split_plan.json` take priority. Without a plan, a stable hash assigns approximately one quarter of recording groups to validation. Use the same annotation group for clips from one match. Exact file hashes catch renamed copies. Re-encoded footage from one match can still cross groups if the match is unknown. Seed holdouts, locked tests and unassigned locked sources stay out of training.
* To reserve specific recordings while leaving automatic assignment enabled for other sessions, use `"mode": "holdout_only"` in a version 1 plan. Every source in this mode must have role `test`. Studio excludes its file hash and group from the feedback learner and training exports. A reservation cannot undo earlier training.
* Initial policy requires at least two training groups and two validation groups. Validation needs 10 confirmed contacts, 5 rejected turns and at least one fresh validation group since the previous promotion. Detector changes also need 12 verified ball frames and 8 verified empty frames on validation footage. These minimums are engineering choices, not a statistical guarantee.
* The fixed detector validation set checks matches, false targets, empty-frame detections and centre error. When the independent data requirements are met, the worker replays the incumbent and candidate on the same held-out recordings through both live and recorded logic. It compares detection, first-contact selection, timing, location, false turns and calls. Both median and 95th-percentile frame processing time must stay at or below the active version. These timings exclude camera, transport, export and browser delay.
* On labeled frames inside the contact replays, promotion also checks missed primary boxes, misplaced primary boxes and displayed detections on empty frames for each recording. This catches a detector that finds the ball among its candidates while the tracker follows a different object. A drawn gap receives no credit.
* Only a passing profile with unchanged feedback and predecessor can replace the active pointer. Prior versions remain available. A missing or invalid checkpoint falls back to the original Adaptive weights. The floors apply to measured recordings. Accuracy on a new camera or venue can differ.

## Files and diagnostics

All data stays local. The dashboard reads `GET /api/umpire/learning`.

| Location | Contents |
| --- | --- |
| `sessions/tracking_runs/` | Original detections, automatic estimates and per-run bounce overrides |
| `sessions/tracking_feedback/` | Clip ratings and gap suggestions |
| `datasets/ball_annotations/` | Verified boxes, empty frames and annotation groups |
| `results/continuous_learning/feedback.json` | Latest deduplicated dataset and split |
| `results/continuous_learning/state.json` | Candidate, active version, sample counts and reasons for holding an update |
| `results/continuous_learning/<version>/` | Snapshot, candidate weights, learned filter and evaluation profile |
| `results/continuous_learning/active.json` | Created only after a successful promotion |
| `results/continuous_learning/worker.log` | Training and runtime diagnostics |

Reopen an old recording to review its saved estimates. Run Adaptive again to apply a newly activated version. The fixed detector options remain unchanged.

## Checking a change across recordings

With Studio running locally, run the following from the project root. Choose a fresh report path for each run.

```powershell
.\.venv\Scripts\python.exe -m data_prep.audit_recordings results/validation-replay.json --role val --color any
```

This submits one full recording per reviewed validation source through the dashboard API. It uses the existing pitch calibration and sends no reviewed coordinates or contact frames. The report includes processing speed, automatic candidates, lost approaches and matches within one frame of a saved reference. A confirmed candidate can still need a ruling review. Unreviewed candidates have unknown correctness. A recording used to diagnose a fault is a regression check. Keep a further match out of all development for a final generalization test.

The optional `data_prep.train_cross_session` experiment takes a frozen cross-match snapshot, a new output directory, an operator-labeled validation video, and `--exclude` followed by the protected video paths. It checks the seed lineage, image hashes and known session groups. Training uses only the manifest's training partition. Supplementary publisher group provenance is incomplete, so this experiment writes a separate candidate with automatic promotion disabled. Compare it with the active detector using the same confidence settings, references and hardware before considering deployment.
