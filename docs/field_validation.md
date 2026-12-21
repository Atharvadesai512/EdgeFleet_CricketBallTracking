# One-week field validation plan

This system evaluates the first bounce under the project's underarm turf rule. A verified delivery landing in the bowler half or beyond the sidelines can produce a provisional no-ball. A bounce inside the batter half can produce a provisional fair call. The calibrated line convention and uncertainty band apply. The system cannot determine front-foot legality. A single view can hide the ball behind the bat, the batter or a wicket.

## Development evidence

The December 18 check used existing footage that informed the implementation. The detector weights stayed fixed. On 24 reference windows, the selected contact matched 19 labeled frames exactly and two within one frame. Seven additional candidates were proposed. Initially, five returned provisional fair, one provisional no-ball and 18 required review. The release check recovered one more fair delivery. The contact refits added three review-only estimates. In the updated run, 10 windows had a side prediction, including seven requiring inspection. Three were clear enough to call live. The other 14 had no side prediction. Review-only locations count in the timing measurement. The reserved ball-frame test detected 15 of 21 visible balls and returned a detection on one of 45 empty frames. These results do not estimate accuracy on a new match.

The saved Adaptive run on the 60 fps montage exported all 1,268 frames. The system marked frame 109 for inspection after a brief reversal, located slowdowns at 384 and 756, and flagged loss of the descending track at 1064. The saved line bisects both sidelines in the image. Its actual projected position is about 83% of the pitch length. With the venue line explicitly confirmed, the contacts would be bowler-side, with the latter marginal. Projecting the physical halfway line from the four corners instead gives two provisional fair results. The default in this conflict is review. The 298-frame upload had a possible tiny rebound at 212 and no verified pitch. Both recordings lack an independent verdict. Replaying transformed copies of them is useful for regression testing only.

In the final timed 60 fps recording replay with Any colour, 1,266 frames were processed. Two were skipped during warm-up. The sampled p95 frame age was 14 ms, and three contact estimates appeared after 46–61 ms from the arrival of the estimated contact frame. Lime mode took 58–74 ms and dropped one frame in this run. Other runs under load dropped more frames and sometimes missed turns. These are local worker measurements with preloaded models, excluding capture and display. The subsequent calibration check was verified on these saved live traces.

## Line setup

Mark the two corners at the bowler's end, then follow the pitch perimeter to the two corners at the batter's end. Click both ends of the actual no-ball line in Step 3. Check that the bowler and batter labels are correct, confirm your markings and save.

New analyses keep your line fixed. Historical runs retain their original calibration. A verified first contact directly on your line counts as a no-ball. The tolerance band represents location uncertainty. A nearby automatic contact requires review. This configuration does not establish the rules of a different tournament.

## Proposed schedule

| Day | Work | What to record |
| --- | --- | --- |
| 1 | Confirm the exact turf rules. Fix the camera, save the pitch, check line alignment at both ends and capture a short test. | Ground, camera position, resolution, fps, exposure, ball colour and detector version. |
| 2 | Collect unedited deliveries across multiple matches and lighting conditions. Include occlusions, close calls, misses, full tosses, fielding throws and empty play. | Reserve at least two independent sessions before training. Keep every replay of one delivery in the same split. |
| 3 | Run Adaptive with focused search. Save automatic results before revealing the reference labels. | Independent reviewers record release, first visible ground contact or uncertainty interval, contact pixel, play type and fair/no-ball verdict. Resolve disagreement using a second view where available. |
| 4 | Compare the automatic runs against the references. Review every missed delivery and every automatic error. | Count false no-balls, missed no-balls, wrong fair calls, review rate, missed contacts and false contacts. Record visible-ball hits, false boxes, track breaks and position errors. |
| 5 | Use only development footage for corrections, rejected turns, ball boxes and confirmed empty frames. Allow the [learning worker](continuous_learning.md) to test candidates. | Keep the prior version when any required comparison fails. Reserve fresh footage after any tuning based on test failures. |
| 6 | Repeat complete recordings at the actual camera rate and run the physical camera. Test cold startup, motion blur, traffic around the pitch and sustained GPU load. | Record p50 and p95 frame age, dropped and warm-up frames, contact-to-result time and separately measured camera-to-screen latency. |
| 7 | Run a supervised match in parallel with the umpire. Review outcomes by camera and lighting group. | Keep the umpire responsible for final calls. Withhold promotion if a group regresses, the sample is insufficient or the latency and error limits agreed before testing are missed. |

Report automatic coverage over **all** deliveries and correctness over the subset called automatically. Count a missed flight as a miss even if the dashboard has no candidate to select. Record wrong calls separately from requests for review. Compare the same clips and calibration across versions. Keep the final blind set outside the learning folders.

## What to provide

Original video files with footage from release through the shot are the most useful. Keep the line and pitch corners visible. Include camera changes and lighting changes as separate sessions. Supply any umpire verdicts and contact annotations separately so the first run stays blind. Use zero-based source frame numbers, or include the original timestamps if frame numbers are unavailable.
