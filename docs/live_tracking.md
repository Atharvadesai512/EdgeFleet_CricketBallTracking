# Live tracking and validation

This application estimates where the first bounce falls relative to the calibrated turf middle line and sidelines. It does not judge a bowler's front foot. Use the results for human review.

## When a decision appears

The detector measures the ball, the trajectory fit estimates the first ground contact and the configured turf rule determines the side. A clear contact on the batter side inside the sidelines gives a provisional fair delivery. A clear bowler-side contact or contact outside either sideline gives a provisional no-ball. No classifier learns to change the rule. A track that includes the bowler's backward hand motion can qualify when that reversal is entirely behind the bowler and a sustained forward flight crosses the release area.

The dashboard separates an automatic prediction from the need for umpire review. A close call can display the estimated side in amber. For a measured rebound with a visible ball edge in seven consecutive frames, the engine can also refit the approach and rebound using all three measurements on each side and every pair of them. It reports a review-only estimate when all 16 combinations, the original trajectory fit and the observed base give the same side. These fits reuse the same pixels. They are a sensitivity check and provide no probability of correctness. A missing position, a split vote or a possible fielding throw can leave the result unresolved. The check uses existing measurements without additional inference or waiting for extra frames.

If none of the seven frames has a visible edge, the same 16 fits can use the bottom centres of the measured detector boxes. A partly missing edge trajectory cannot use this fallback. This estimate also retains the review flag.

For an identifiable delivery with a less certain rebound, the live and recorded displays can show **Predicted · FAIR DELIVERY** or **Predicted · NO-BALL** with an amber warning. The point is projected onto the verified pitch and compared with the saved middle line, its line convention and both sidelines. The warning explains what still needs checking, such as a possible deflection or contact uncertainty crossing the line. The API returns the estimate under `prediction` with `review_required` set to true. A ruling that was unresolved stays `REVIEW`. A prediction alone never confirms a ground contact.

New footage requires a verified pitch for that view. On a repeat upload with no saved pitch, recorded review can use verified layouts from completed jobs on byte-identical uploads with matching dimensions. Each layout must identify the same first contact and predict the same outcome. This produces an amber estimate only. It never copies old detections or decisions, overwrites a calibration or matches another camera by filename or resolution. Unsaved pitch edits suppress reuse.

New analyses use the perspective-correct halfway line. Previous saved analyses keep the geometry they used. A confirmed on-line first bounce is a no-ball. A measurement whose uncertainty spans the boundary stays under review. The tracker checks multiple reference patches at contact. If the camera has moved or too few landmarks agree, verify the pitch in the new view. Automatic predictions never become labels by themselves.

The live worker keeps the newest pending frame. If inference falls behind, the dropped-frame counter increases. Short gaps advance the motion estimate. Long gaps reset the track. Every bounce estimate requires measured detector boxes. Source pixels can provide extra evidence when an occlusion or blur interrupts the track.

### Short detector gaps during descent

When a moving ball has at least three detector measurements, the tracker can search a small window near its expected position. It measures colour and contrast from that flight and requires a single moving component against a stable background. An ambiguous patch, a frame discontinuity or a camera cut interrupts recovery. The camera and upload pipelines share this step. It uses the existing frame history and adds no detector calls.

The tracker saves these measurements as `impact_spot` separately from detector boxes and training labels. The `impact_frames` statistic counts the subset of visual frames displayed from this search. A turn needs four descending measurements, continuing lateral travel and at least one detector measurement on the rising flight. An obscured turn requires three outgoing measurements and a bounded intersection of the two paths. The review shows the source interval and marks the result as an estimate. A later hop on the same continuous path cannot replace that first estimate. A low toss beside the stumps and a new descent following a shot may still appear for inspection without a delivery prediction.

For a fresh comparison, run the same upload, model, colour and search settings through `python -m data_prep.audit_live RUN_ID OUTPUT.json` with a new output filename. Compare detector calls, additional motion measurements, the frame budget and delay between the estimated contact and its first report. Measure capture, dropped frames and display lag separately on the camera. Review examples from independent sessions before using automated calls in a match.

For a typical contact the detector fits three measured ball positions before the turn and three after it. It checks vertical travel, the change in direction, fit error and agreement with the observed ball. The bottom of one box alone cannot establish a bounce. An abrupt, sustained gain in sideways speed can indicate a bat deflection. The app asks for review in that case, even if the trajectory fit scored highly.

If the ball has the same visible lower edge on two consecutive exposures, the system checks whether the motion streaks tilt in opposite directions across the turn. It selects the more compact, higher-contrast exposure only when both cues agree. Otherwise it retains the midpoint. When selecting one of the exposures, the decision accounts for their separation across the middle line and sidelines.

In a view down the pitch, a fast descending ball can turn into a compact blur that travels nearly horizontally. The live and recorded paths check a short streak against local colours, surrounding motion and the two measurements after the turn. Each intervening streak must be visible. A separate check handles a brief loss of contrast followed by a visible pre-impact ball and three rising detections. These two cues mark possible first contact for review only. They cannot force a line call or create a training box. A gap that hides the entire turn still needs another camera angle or an umpire.

### Recovering a lost ball

The red outline shows a detector measurement. A cyan ring shows local image support when the detector loses the ball. The local search starts from a measured descent and uses the ball's appearance, displacement and size. Ambiguous patches and long gaps interrupt it. These positions are saved separately from model boxes. Neither a smooth trail nor an estimated gap creates training data.

The recorded label **MOTION + YOLO** identifies a weak detection supported by a moving sequence of boxes. These measurements stay separate from ordinary track IDs and training examples. A persistent lamp, a cut, or a reversal cannot by itself start a supported motion track. See [motion model training](continuous_learning.md#motion-support-for-distant-balls).

### Measuring live inference from an upload

Run the following command from the project root with the ID of a Studio tracking run that has a verified pitch. Choose a new report path. The tool uses the saved camera setup and the active detector to replay the entire source from frame zero. It reads no saved bounce positions for inference.

```powershell
.\.venv\Scripts\python.exe -m data_prep.audit_live <tracking-run-id> results/live-replay.json
```

The report lists warm processing times, frames that exceeded the camera period, contact estimates, confirmation delay in source time and lost approaches. A frame over budget is a warning. Actual drops depend on capture timing and queue contention. Test the physical camera, preview and scoreboard together before a match.

When an approaching ball is still moving down the screen after contact, the tracker can look for a descending streak that becomes compact and then moves much more slowly over two distinct exposures. Repeated images do not count as new positions. A provisional side requires a detector match near the turn, a verified approach from the bowler end, a compatible camera angle and clearance from the line and sidelines. Washed-out brightness alone cannot authorize this call. A single rising exposure after a gap gives a review location only.

A lost descent is a separate warning. In live mode the system allows about 0.3 seconds for the ball to reappear before warning the operator. The warning never draws a bounce marker or establishes a verdict. On recorded clips, select a delivery or a last sighting to inspect the corresponding source frame. A completely missed flight may produce no warning.

See the [one-week validation plan](field_validation.md) for the current test scope and how to measure performance on a new ground.

Focused search skips stationary targets. For a small, descending ball missed by the normal search it can retry a tighter mirrored crop. The box is mapped back into source coordinates and checked against the estimated movement and ball size. Only detector measurements enter the track.

If the ball reappears rising, the tracker looks one exposure back for an elongated, moving patch matching the new ball's local colour contrast. It requires one compatible earlier descent and four consecutive detector measurements on the rebound. It reports the bottom of the first reacquired box with at least a ball diameter of uncertainty. The two exposures bracketing contact appear in bounce review. Gaps over 300 ms or weak measurements require review. Gaps over 450 ms cannot be joined this way. Static streaks, ambiguous descents and missing source exposures invalidate the check. The regular release, pitch, boundary and learned review checks still apply.

For a distant ball briefly visible at the end of a measured descent, the tracker can look for a compact moving spot across three adjacent exposures on uniform turf. This can flag a review frame even if YOLO loses the rising ball. It cannot authorize an automatic call. The image checks never insert guessed boxes or create training labels. If the camera moves during a clip, check that the marked pitch still aligns at contact.

With an upright oblique camera behind the batter, a rising ball can still move down the image. For a sharp slowdown, the app checks seven consecutive measurements for forward travel and a turn perpendicular to the projected pitch direction. Gradual growth in lateral speed as the ball approaches the camera can pass this check. A head-on view can make this ambiguous. The app also checks that the track approached from the bowler end. Contacts clearly beyond a pitch end can be excluded when selecting among candidates.

For a montage, recorded review lists separate estimates only when every candidate has a distinct, non-overlapping track, an independent approach from the bowler end and at least one second between contacts. Ambiguous groups still require selection. A track that ends after one short step following a steep descent can suggest a frame to inspect. That evidence alone never produces an automatic call. If the camera moves between deliveries, use separate clips and calibrate each view.

When only two measurements follow a turn, the short-rebound check uses five approach measurements and two later ones on a single uninterrupted track. It measures vertical drop per pixel of sideways travel, checks for a sharp change in slope and looks for a reduction in motion blur. The intersection of the two fitted paths estimates the contact between frames. The same check runs during live tracking and recorded analysis.

Recorded analysis can locate contacts without pitch setup. The app lists partial turns at the edge, brief reversals and turns inferred from repeated replay frames for inspection only. A lost descending track is reported separately. A fair or no-ball call requires a saved pitch matching the camera view. A replay may show the same delivery twice.

For new fits the decision projects timing uncertainty across each boundary, retaining a minimum allowance for fit error and ball size. If a fit disagrees with the measured position at the turn, the decision accounts for that extra error. Older saved events without velocity information keep their full timing allowance. The live view requests review for marginal calls. The recorded review can show a provisional side when the estimated clearance barely exceeds the uncertainty. A missed ball or a blank result gives no verdict.

Three frames of rebound evidence take about 50 ms at 60 fps or 100 ms at 30 fps. Sampling gaps and inference can add time. The live latency is measured from the arrival of the estimated contact frame at the server. It excludes camera exposure, device and network buffering, and browser rendering. The dashboard polls status every 50 ms and requests preview images every 100 ms. The recorded clip preview reports the span of source footage used after contact, which can differ from elapsed processing time.

The detector cache holds up to three models. Compatible NVIDIA devices can reuse CUDA graphs and run live inference in half precision. Recorded analysis uses full precision and adds recovery, linking and H.264 export. To compare with standard Ultralytics inference, set `$env:TURF_GPU_REPLAY="0"` in PowerShell before starting the server. The CPU path also uses standard inference. Changes in precision can change detections near a threshold.

## Adaptive detector and first-contact checks

On 17 December 2026 a separate YOLO26s checkpoint was trained from Round 8 with the same 248 training images as the local fine-tune plus 248 simulated variations in zoom, gamma, motion blur and JPEG compression. The validation and test frames were unchanged. The dashboard verifies both local checkpoints against their training records before offering Adaptive. Existing saved clips keep their original estimates. Run tracking again to use the updated detector.

For recorded clips with focused search, Adaptive uses the local detector first. A full-frame scan without a detection at or above 0.20 confidence triggers the camera-augmented detector. A secondary measurement must reach 0.20 and pass the usual tracking checks. An established moving track can also use COCO for a missed crop. To limit live latency, camera tracking uses the local model and focused COCO recovery without the second full-frame pass.

The tracker stops focusing on stationary detections. At a measured turn the app compares the local background with the centre of the ball box and checks the lower edge of the connected foreground region. A weak, clipped or ambiguous foreground leaves the original fit in place. The uncertainty includes disagreement between the fit and the edge. A short or interrupted rebound can give a location for inspection even if no call is possible. Distinct contacts on a single measured arc are ordered by time. Two unrelated tracks or a broken arc cannot establish that ordering.

### Local results

The following figures are development checks. The samples informed the changes, several views share sessions and one additional recording also supplied training images. The Phoenix frames were used to compare detectors. A blind estimate requires untouched recordings from other matches.

| Measurement | Result |
| --- | --- |
| Reserved ball images, same match | Adaptive found 15/21, with a detection on 1/45 empty frames. COCO found 11/21 with detections on 3/45 empty frames. |
| Phoenix, within 15 pixels of the labeled centre | Adaptive found 24/26 with zero unmatched boxes. The local model alone found 22/26. The camera-augmented model alone at 0.10 found 25/26 with 34 unmatched boxes. |
| Selected first contact on 21 labeled windows | 19 exact frames, 2 one frame away. The 24 windows in total yielded 28 candidates, including 7 extra candidates. |
| Mean location error on the same 21 measured tracks | 16.96 source pixels with box fits alone, 5.75 pixels with visible-edge refinement enabled. The reference locations are approximate. |
| Recorded decisions across 24 windows | 6 provisional fair, 1 provisional no-ball, 17 unresolved. The camera view keeps marginal calls under review. |
| Predictions including close calls across those same windows | 9 fair estimates and 1 no-ball estimate. Three were clear, seven required review and 14 windows had no prediction. All ten estimates matched the development references. |
| Three uploads without independent labels | 1,008 frames decoded and exported. The tracking pass processed 36.0–45.7 fps on the test GPU. This excludes later recovery, export and display. |

The reacquisition update retained the above 21 labeled contact results on a fresh run of all 24 windows. On two additional uploads previously missing a bounce, it returned one provisional fair call and one review-only location beyond the saved pitch end. These two uploads were used during development and have no independent reference verdicts. A warmed 30 fps replay through the camera worker processed 361 frames without drops and reported the first contact after three further frames, 108 ms from arrival on this machine. Cold startup can skip frames. This measurement excludes physical camera and browser latency.

The window benchmark uses the causal detector traces before offline linking and export. The reference comparison scores the selected event, including review-only locations. Full-clip results and live outputs can differ. No contact location or reference verdict is supplied to the tracker.

To reproduce on the local dataset, set `$turf` to the original project folder containing `datasets`, `calibration`, `sessions` and `results/evaluation`. Run the local detector experiment below first if needed. Use a new output folder for a new experiment. The first command is only needed to train the second checkpoint.

```powershell
.\.venv\Scripts\python.exe data_prep\train_local_candidate.py "$turf\datasets\ball_master" results\camera_views_01 --camera-views
.\.venv\Scripts\python.exe -m data_prep.benchmark_first_contact "$turf" results\transfer_trial_01\run\weights\best.pt results\contact_check_01 --recover --fallback results\camera_views_01\run\weights\best.pt
```

## Recovering a recorded calibration

### Source frame counts

The library uses the container header for a quick listing. When a recording is uploaded or selected, the app checks the video stream separately from audio duration. If its packet count differs from the header, a strict FFmpeg decode counts displayed frames without changing the frame rate. The result is cached by file path, size and modification time. A selection from an older tab can extend into the old reported duration. Analysis stops at the verified video end.

If a frame read fails while tracking, only an independent clean decode ending at that same frame permits trimming. Other failures trigger a retry from the beginning at the exact frame ordinal. A persistent decode error stops analysis so the system cannot silently skip a bounce. The checks apply to files and add no work to the live camera loop.

### Calibration frame recovery

The browser remembers the marked frame and draft points per video in the current tab. A frame key binds that frame number to the video ID, file path, length and modification time. When the server loses its cached image, it can decode the same frame again before displaying it or saving the pitch. A mismatched key prevents saving. A live camera frame cannot be reconstructed from a recording and needs a fresh capture after a restart. The recovery tests are in [test_calibration_recovery.py](../tests/test_calibration_recovery.py).

### Following a marked line

The main clip tracker and live camera use the four pitch corners and two line endpoints you saved. The tracker matches background features against the original frame, estimates a perspective transform and checks it on separate landmarks near the line. The search follows the release area. The measured seven-position fit compensates for camera movement before looking for a turn. The result, marker and line use the camera position at the estimated contact. Larger changes, cuts and unreliable landmark matches require review. A static, well-lit camera is still preferable.

Use **Mark line on contact frame** to set up the pitch for that view. Saving recalculates the selected recording's contacts when the file fingerprint matches. The saved review and original automatic estimate appear separately. The exported video retains the markings from its original analysis. Run analysis again to regenerate tracking and the video with the new calibration.

### Experimental three-frame recovery

The default remains Adaptive YOLO. The optional **Three-frame recovery with YOLO confirmation** setting uses the current and two preceding exposures only when ordinary searches fail. A weak proposal or an established track selects a small window. A neural heatmap peak then needs an independent focused YOLO detection. A discontinuity in frame numbering clears the history. Observations from this path carry `flight_yolo` in the trace.

The first candidate used 139 verified ball frames and 109 verified empty frames from three recordings over 32 epochs. Its checkpoint and provenance are local to `results/motion_net_01`. The training and evaluation commands below use the existing verified dataset snapshot and baseline training metadata. Supply a fresh output path for repeat training. The training script refuses to overwrite existing weights.

```powershell
$turf = Join-Path $HOME 'Downloads\TURF_PROJECT'
$weights = 'results/motion_net_02/flight.pt'
.\.venv\Scripts\python.exe -m data_prep.train_flight_net $turf $weights --epochs 32
.\.venv\Scripts\python.exe -m data_prep.evaluate_flight_net $turf $weights val .3
.\.venv\Scripts\python.exe -m data_prep.evaluate_flight_net $turf $weights test .3
```

The comparison checks full-frame detections and weak-proposal recovery on labeled exposures. A hit requires a detected center inside the verified box expanded by four pixels. Extra boxes count as false positives. The validation recording improved from 12 to 13 hits out of 17. On two separate test recordings, both configurations found 15 of 21 balls with one false positive across 66 labeled frames. The test includes similar recording conditions and cannot establish unseen-venue accuracy, delivery recall or first-bounce accuracy. The candidate remains opt-in.

## Bounce detection checks on 16 December 2026

The local fine-tune with focused search and no colour filter supplied measured tracks for 13 existing evaluation windows. Replaying the same tracks through the previous and updated bounce logic gave candidates within one frame of 9 and 10 of the 10 labeled contacts respectively. The updated logic returned 16 candidates overall. The six additional candidates lack matching first-contact labels. Three windows lacked an exact labeled frame.

The recorded decision stage returned two provisional fair calls matching the references and requested review on 11 windows, including the labeled no-ball. These development checks used known recordings. Measuring performance on new cameras requires separate, independently labeled recordings. Three additional uploads ran end to end without supplied bounce points, but lack independent contact labels.

## Local checks on 16 December 2026

The test machine used Windows, an RTX 5050 Laptop GPU and CUDA-enabled PyTorch. A simulated camera supplied an 81-frame 1080p clip at 60 fps through the camera API after warm-up. The test loaded an existing calibration, requested previews roughly every 100 ms and polled status about every 50 ms. The result time came from the server.

| Check | Observed |
| --- | --- |
| Repeats | Three per model, nine total |
| First warm-up in sequence | 2.76 s for COCO, then 0.43 s for Round 8 and 0.47 s for the local fine-tune |
| Cached starts | 0.034–0.037 s |
| Reported processing rate | 60.0–60.5 fps |
| Frames dropped after warm-up | Zero across the final nine runs |
| Contact to server result | COCO 61–63 ms, Round 8 59–60 ms and local fine-tune 58–59 ms. Overall median 59 ms |
| Result | All nine flagged the close contact for review |

These are short replay measurements on one close call. Earlier runs dropped occasional frames. No physical camera or sustained stream was tested. Wait for warm-up before the first delivery and check the frame age and drop counters under operating conditions.

## Ball locations on recordings

Two local source files were absent from the Round 8 training source hash list. The same sites or related footage could still be represented in training. These clips were inspected during development. They are unsuitable for estimating general accuracy across venues.

In the initial test each 81-frame window was replayed in source order through the detector, tracker and online contact logic, without dropping frames. Both checkpoints used 960-pixel input, a 0.10 confidence threshold, any colour and focused searches. Frame numbers below are zero-based and inclusive.

| Source | Window | Observation |
| --- | --- | --- |
| turf4.mp4 | 220–300 | Both models flagged frame 270 for review |
| turf4.mp4 | 850–930 | Both flagged frame 899 for review |
| turf4.mp4 | 8750–8830 | The ball crossed behind a person and left the image without a visible rebound. Neither made a call |
| VID_20261121_005659022.mp4 | 830–910 | Neither made a call on the return throw |

For a location spot check, visible ball centres were estimated from colour and visual inspection at frames 265–272, 895–903, 8802–8803 and 8805–8809 of turf4.mp4. Only primary measured boxes counted. At a 20-source-pixel tolerance, Round 8 matched 24 of 24 selected positions and COCO matched 23 of 24 in both precision modes. The samples exclude occlusions and are not independent human labels. They cannot establish delivery recall, false-positive rate or no-ball accuracy.

## Local detector experiment

The local experiment used the verified 347-image snapshot, restricted to recordings marked for training by the existing inventory. The script checked image hashes and compared source video hashes against the Round 8 training record. It fine-tuned from Round 8 for six epochs at 960 pixels using 248 images from three recordings. A fourth recording supplied 33 validation images. Two further recordings supplied 66 test images. The validation and test files were absent from the seed model's training list, but the daytime files share a match. This is a small comparison across recordings from related footage.

The test counted a match when the detector centre fell inside the labeled box expanded by four source pixels on each side. The comparison used any colour and a 0.10 confidence threshold, with no tracking or focused recovery. Median error covers matched frames only.

| Detector | Matches on ball frames | Empty frames with detections | Median centre error |
| --- | --- | --- | --- |
| COCO | 11/21 | 3/45 | 3.25 px |
| Round 8 | 16/21 | 5/45 | 2.47 px |
| Local fine-tune | 15/21 | 1/45 | 1.39 px |

The local detector missed one more ball than Round 8 and produced fewer false detections on empty frames. When focused searches are enabled for this model, a missed moving track can trigger a COCO check in a small predicted region. The original weights are unchanged. COCO remains available on installations without the local models.

To repeat on a machine with the original dataset, point `$ballMaster` at its `ball_master` directory. Use a new output directory for each run. Training refuses to overwrite an existing experiment.

```powershell
.\.venv\Scripts\python.exe data_prep\train_local_candidate.py $ballMaster results\transfer_trial_01
.\.venv\Scripts\python.exe -m data_prep.compare_local_candidate results\transfer_trial_01
```

The comparison writes `comparison.json` in the experiment directory. The dashboard looks for `results/transfer_trial_01/run/weights/best.pt` and the adjacent `best.training.json`. Both local and starting checkpoint hashes must match that record. The published checkpoints are tracked explicitly. New training runs and source frames stay local.

## Cross-video checks

During development, 17 windows from ten files were processed with COCO, Round 8 and the local model with focused recovery. The checks included occlusions, slow motion, returns and ordinary deliveries. These examples informed the decision logic and do not constitute a blind test.

| Sequence | Result |
| --- | --- |
| Oblique view behind the batter | Round 8 selected frame 131, with contact likely in frames 131–132. The projected rebound cleared the middle line on the batter side. |
| Turf 2 | All three placed the early bounce at frame 3840 and the later fair delivery at 4750. The first was a marginal provisional no-ball in recorded review. Live mode requested review. |
| Artificial light | COCO found a fair delivery at 106. Round 8 missed the turn and the local model required review at 107. |
| Bat contact and separate delivery | All three flagged possible bat contact at 626 for review. Round 8 and the local model called 932 fair. COCO produced no candidate for the second delivery. |

For validation at a new ground, reserve recordings from a separate session before tuning. Have reviewers independently mark the first ground contact, play type and line decision, including full tosses, returns, occlusions and near-line deliveries. Report missed contacts, false calls, review rate, frame and position error and latency separately. Recalibrate after camera movement.

## Checking the camera view

The live path checks the camera view at each provisional result and asks for review if alignment is lost. Recorded review checks the source frame at the estimated contact. Operator-marked endpoints stay fixed. When the view moves or cannot be verified, Studio suppresses the pitch overlay and ruling. Mark the new view before relying on another call. Older runs with projected lines retain their original camera registration logic.

## End-of-file handling

On the seven-second mobile recording, OpenCV reported 210 frames at 29.674 fps. Selecting 0–7 seconds requested 208 frames after rounding. OpenCV and FFmpeg each decoded 207 frames. The trace and the annotated video now contain exactly frames 0–206. A second recording advertised 320 frames and decoded 318.

The tracker checks the reported frame count against the video stream. On a discrepancy it uses a strict FFmpeg decode without frame-rate conversion. The 60 fps upload that advertised 1,277 frames has 1,268 decodable frames. Its trace and export both contain frames 0–1,267. If a read fails before the verified end, the tracker retries at the same source ordinal. A persistent failure stops the job. No missing source frames are duplicated. See [test_video_frames.py](../tests/test_video_frames.py).
