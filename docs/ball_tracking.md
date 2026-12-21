# Ball tracking: release, flight, bounce and shot

In the tracking page, select **YOLO26s · Friend fine-tune pilot**, leave the ball
colour on lime green, and enable **Recover small balls with focused searches**.
Select a time range and run tracking again. Previously saved videos keep their
original annotations.

The returned Kaggle checkpoint is available as **YOLO26s · Kaggle round 2
(candidate)**. It was not promoted: the short validation comparison did not
show an improvement. See [Kaggle round 2 evaluation](kaggle_round2_evaluation.md)
for the results, source split and next data-collection step.

## Current pipeline

- YOLO searches the full frame while acquiring the ball. During an established
  track it uses smaller predicted crops, with a full-frame scan every third frame.
  Every source frame is still processed.
- While searching, moving lime-coloured patches can propose up to two small
  crops every other frame. YOLO must detect the ball in those crops; colour and
  movement alone do not create ball boxes.
- Weak release observations remain tentative until a moving path includes a
  stronger observation. The exported video can then include those earlier
  measurements. Stationary objects remain unconfirmed.
- A confirmed trajectory can support a colour-matching detection over similar
  turf. This exception is restricted to a small region near its predicted position.
- Nearby strong detections can reset velocity at a bounce or shot. Large jumps
  and long gaps still break a track to reduce accidental switches to other objects.
- A bounded backward crop pass checks up to 0.25 seconds before a confirmed path,
  stopping after two consecutive misses. All recovered points are new detector
  measurements, not interpolated ball positions.
- Smooth trajectory is the default trail mode. A segmented Kalman filter and
  Rauch–Tung–Striebel backward smoother reduce jitter using the recorded clip.
  Supported bounce/shot direction changes split the fit at a shared impact point.
  Cyan shows smoothed measurements and amber shows estimated positions between
  nearby observations. No positions are extrapolated before or after a path.
- Short gaps are bounded to approximately 0.12 seconds; longer gaps stay empty.
  Isolated spikes are rejected only when motion on both sides supports rejection.
  Raw detections remain intact in .tracks.jsonl; display positions and provenance
  are stored separately in .trajectory.jsonl. A fitted position is an estimate,
  including when it is supported by a detector measurement.
- Raw detections mode retains the original point-to-point trail and dashed gaps.
  Trails fade over 1.2 seconds. Missing observations receive no detection box;
  short-gap estimates use hollow amber markers and an ESTIMATED status.

After a completed run, **Update trail from saved detections** applies the selected
trail style without running YOLO again. The detector count stays separate from the
number of estimated positions. Results created before saved traces were introduced
need one new tracking run.

## Bounce frame review

After tracking finishes, a Bounce review panel opens beside the video. It finds
candidate contacts from measured descent/rebound positions, not the smoothed or
interpolated display path. The pink target in new video exports marks a candidate;
green targets mark contact points reviewed and saved by the user.

The panel opens the estimated contact source frame at a fixed ground location.
Use −1 frame / +1 frame to inspect the original frames, Bounce frame to return,
and the View menu for closer, wider or full-frame inspection. Download frame saves
the currently displayed marked frame. Source frame ordinals are decoded directly;
the browser's playback seek is only a synchronized convenience preview.

Automatic contact timing remains an estimate. Missing detections around the turn
widen the displayed source-frame interval. A bat deflection or camera movement
can resemble a bounce; this feature does not make an umpire decision.

To correct a bounce, choose the frame, click its ground contact point and press
Save this bounce frame. To add a missed bounce, pause the video near contact and
use Add bounce from video. Corrections are stored in a .bounce_overrides.json
sidecar and survive restarts. Update video marker regenerates the annotated video
from saved detections and corrections without rerunning YOLO. Older videos need
that one render update to include the new bounce target.

Disable focused searches to use full-frame detection on every frame. That can
reduce discovery work in quiet footage; it can also miss smaller balls. Runtime
depends on clip content and hardware.

## Local comparison, 8 December 2026

Checkpoint: friend's YOLO26s pilot; CPU; 960 input; confidence 0.10.
Source: d2.mp4, frames 265–301 inclusive, 37 source frames.

| Pipeline | Frames with a tracked ball | Tracks | Runtime before playback encoding |
|---|---:|---:|---:|
| Previous | 18 | 1 | 22.22 s |
| Updated | 23 | 1 | 21.11 s |

The updated result recovered one earlier release frame through the backward pass.
On d1.mp4 frames 140–159, it tracked 8/20 frames, with two backward recoveries.
On d2.mp4 frames 0–23, it produced no confirmed tracks.

These small development checks do not establish general accuracy or a reliable
speed improvement. d2 was used to train the checkpoint; d1 was used for model
validation. Local artifacts are under results/ball_training/release_tracking_v3/.

The smoothing comparison uses turf.mp4 source frames 5207–5537 and the same saved
YOLO observations as the older yellow-trail result. It retains 15 observed ball
frames and fills five short-gap positions as estimates. This checks display
continuity, not improved detection accuracy. Development artifacts are under
results/ball_training/smooth_trajectory_v4/.

## Relevant open-source projects

- [TrackNetV3](https://github.com/qaz812345/TrackNetV3): the PyTorch implementation
  uses a trajectory-prediction module and trajectory rectification. Its code and
  pretrained checkpoints are MIT licensed. It was developed for shuttlecocks;
  benchmark and fine-tune on independent cricket clips before adopting it. This
  is the next temporal detector candidate to compare with the YOLO baseline.
- [TrackNetV4](https://github.com/TrackNetV4/TrackNetV4): official TensorFlow
  implementation with motion attention and three-frame prediction. It is a
  research alternative that requires a separate runtime/adaptation for this
  PyTorch project; its results are not evidence of accuracy on our footage.
- [FilterPy](https://github.com/rlabbe/filterpy) provides Kalman filters and RTS
  smoothing. The project's compact NumPy implementation in umpire/trajectory.py
  uses the standard equations without adding a dependency. The
  [FilterPy RTS documentation](https://filterpy.readthedocs.io/en/latest/kalman/KalmanFilter.html#filterpy.kalman.KalmanFilter.rts_smoother)
  describes the forward-filter/backward-smoother method.

## Next training round

The exported training script now retains full training images and adds one
focused crop for each positively annotated training frame. Half of those crops
receive mild horizontal blur. Coordinates are transformed into the crop, and
validation images remain original. Crop provenance is saved in the run's
*_inputs/views.json. Use --no-small-ball-crops for a controlled comparison.

This changes the training recipe, not the existing checkpoint's learned weights.
Add new source footage before training again on the friend's GPU. Export a fresh
package to get the updated recipe; old ZIP files contain the older script.

For the next labels, cover the entire visible flight: the first exposed ball at
release, distant flight, bounce, bat contact, fast outgoing flight, high balls,
rolling balls, boundary/net contact and brief occlusions. Include examples across
different cameras and lighting, plus honest negatives with players, bats, shoes,
stumps, lime equipment and scoreboard graphics. Skip frames whose ball identity
cannot be established. Never box a hidden ball at a guessed location.

Keep recordings or matches together in each split. A warm-start checkpoint's
previous training recordings must not become its new held-out evaluation set.
The exported friend checkpoint includes a .training.json sidecar recording its
training sources. The training script rejects an overlap with validation and
saves an updated sidecar with the next weights. Share that sidecar with best.pt.
Compare full-flight missed-ball rate, false tracks, longest gap, track switches,
and runtime on independent labelled clips before selecting a new default.

## Extending tracking to the boundary

1. Collect labelled outgoing shots: motion blur and large direction changes are
   underrepresented in the present dataset. Balance release, pitch and outfield
   examples rather than collecting only adjacent bounce frames.
2. Evaluate a temporal detector using several neighbouring frames if single-frame
   detection remains unreliable. Keep a separately measured comparison with YOLO.
3. Add camera-motion compensation and shot-cut resets for moving/broadcast cameras.
   Re-identification after a long disappearance requires evaluation of false matches.
4. Use GPU inference and benchmark FP16/TensorRT on the deployment GPU. Measure
   accuracy after export, as well as inference and video encoding time.
5. Capture the full visible play area. Once the ball leaves the frame or is fully
   hidden, one camera cannot provide an observed ball position. Wider coverage or
   multiple synchronised cameras are needed for those parts of the flight.

## Full-flight continuity and contact placement, 9 December 2026

The v5 search adds a bounded crop around the last measured ball position when
the old velocity prediction misses a direction change. After the main pass,
short non-overlapping confirmed tracklets can share a `path_id` when motion,
size, timing and a unique association support it. Ambiguous alternatives and
long gaps remain separate. Raw detector IDs/coordinates are retained for audit.
The forward crop pass searches at most 0.3 seconds beyond a track's last
observation, stops after two consecutive misses and requires at least three
moving YOLO measurements with a strong confirmation. These bounds do not
guarantee recovery through long occlusion or an offscreen ball.

A high-confidence, motion-supported candidate may contain a smaller bright lime
core when blur/background fills the rest of its box. It must have foreground
contrast and similar size, and lie near the moving primary's prediction. This
exception cannot start a track and does not accept a plain white object. The
normal discovery filter still requires the larger lime fraction.

`path_id` is the continuity layer; it does not add observations. The existing
amber short-gap estimates stay separate from measured detections. JSON result
metadata includes raw tracklet count, accepted joins and recovered shot frames.

Bounce placement now fits confidence-weighted incoming/outgoing branches
without sharing the pivot measurement. Their spatial intersection uses
fractional frame time before selecting the nearest source frame. This removes
a rounding bias; it does not remove detector box error or establish physical
ground contact. Source-frame intervals and `fit_uncertainty_px` remain available
for review. The smaller split-tick marker leaves its central pixels untouched.
Manual source-frame/point corrections remain supported and saved separately.
Centimetre claims require independently marked contacts and camera calibration.

The optional GitHub model's training bridge and current label readiness are
documented in [tracknet_underarm.md](tracknet_underarm.md). No new learned weights
have been produced by adding these scripts.

### Development check

Friend's YOLO26 pilot, d2.mp4 source frames 24–80, 49 positively labelled
frames. A tracked center must lie within the saved ball box plus four source
pixels to count as correct. Both pipelines used the same weights, 960 input,
0.10 confidence and two CPU threads. This is training footage.

| Check | Previous | v5 |
|---|---:|---:|
| Correct observed ball frames | 33 / 49 | 40 / 49 |
| Correct outgoing observations, after frame 46 | 17 | 22 |
| Off-target observations in labelled frames | 0 | 0 |

The v5 pass joined one short tracklet interruption and recovered three actual
outgoing YOLO observations. These figures describe one development interval,
not accuracy on new clips, recall across entire recordings, or a speed claim.
Full traces, outputs, criteria and statistics are in
`results/ball_training/full_flight_v5/comparison.json`.

A separate recheck of saved turf.mp4 YOLO boxes recovered rejected measured
observations at source frames 5442 and 5443. The fitted contact interval narrowed
from 5442–5444 to 5443–5444 with the new placement calculation. This used saved,
rounded detector boxes against exact source pixels, with no new inference. It
does not establish a ground-truth contact point or centimetre accuracy.
