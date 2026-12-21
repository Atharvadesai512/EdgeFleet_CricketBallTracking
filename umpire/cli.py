"""Command line entry point for the underarm turf first-bounce umpire.

    python -m umpire.cli --self-test
    python -m umpire.cli --video "datasets/new dataset/videos/batch_02/turf.mp4" \\
        --calibration calibration/midline.json --start-frame 900 --end-frame 1050
    python -m umpire.cli --video ... --calibration ... --windows new_dataset/delivery_windows.csv

``--self-test`` runs synthetic checks of the bounce estimator and the decision
engine.  It does not touch the models, the datasets or any checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from .activity import ReleaseArea, scan_windows
from .bounce import BounceDecision, classify_contact, classify_full_toss, detect_first_bounce, judge_first_bounce
from .delivery import BallSample, DeliveryEvent, DeliverySegmenter
from .detector import Detection, Detectors
from .midline import MiddleLineCalibration
from .pipeline import UmpirePipeline, encode_jpeg
from .settings import UmpireSettings
from .live import VideoAnalysis


# --------------------------------------------------------------- self testing
def _samples_from_path(points, widths, conf=0.4, start_gap: int = 1) -> list[BallSample]:
    out = []
    for i, (x, y) in enumerate(points):
        w = widths[i] if i < len(widths) else widths[-1]
        out.append(BallSample(frame=i * start_gap, x=float(x), y=float(y), conf=conf,
                              width=float(w), height=float(w)))
    return out


def _flight(bounce_at: int = 15, n: int = 32, second_bounce: Optional[int] = None):
    """Synthetic delivery: ballistic arcs in image space split by ground impacts.

    The ball descends, touches the ground at ``bounce_at`` (and optionally at
    ``second_bounce``), rises, and starts descending again.  Every segment is
    continuous with the previous one, so only the impacts are discontinuities.
    """
    def y_at(t: int) -> float:
        y = 300.0 + 5.0 * t + 0.35 * t * t          # first flight
        if t > bounce_at:
            base = 300.0 + 5.0 * bounce_at + 0.35 * bounce_at * bounce_at
            dt = t - bounce_at
            y = base - 3.5 * dt + 1.05 * dt * dt    # post-impact arc
        if second_bounce is not None and t > second_bounce:
            b1 = 300.0 + 5.0 * bounce_at + 0.35 * bounce_at * bounce_at
            d1 = second_bounce - bounce_at
            base2 = b1 - 3.5 * d1 + 1.05 * d1 * d1
            dt = t - second_bounce
            y = base2 - 3.2 * dt + 1.10 * dt * dt
        return y

    return [(200.0 + 11.0 * t, y_at(t)) for t in range(n)]


def _line(y: float = 460.0) -> MiddleLineCalibration:
    return MiddleLineCalibration(p1=[0.0, y], p2=[1200.0, y - 12.0],
                                 bowler_reference=[400.0, y - 150.0],
                                 band_px=6.0, verified=True, source="self-test", pitch_complete=True,
                                 pitch=[[-100, -500], [1300, -500], [1300, 1400], [-100, 1400]])


def _event(samples: Sequence[BallSample], number: int = 1) -> DeliveryEvent:
    return DeliveryEvent(number=number, samples=list(samples),
                         release_frame=samples[0].frame, last_frame=samples[-1].frame)


def self_test(verbose: bool = True) -> int:
    settings = UmpireSettings()
    passed = failed = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if ok:
            passed += 1
            if verbose:
                print(f"  PASS  {name}")
        else:
            failed += 1
            print(f"  FAIL  {name}  {detail}")

    print("middle-line calibration")
    cal = _line(460.0)
    check("bowler side above the line", cal.side_of((600, 200)) == "bowler",
          f"got {cal.side_of((600, 200))}")
    check("batsman side below the line", cal.side_of((600, 900)) == "batsman",
          f"got {cal.side_of((600, 900))}")
    check("on the line", cal.side_of((600, 454)) == "on_line", f"got {cal.side_of((600, 454))}")
    flip = MiddleLineCalibration(p1=[0.0, 460.0], p2=[1200.0, 448.0],
                                 bowler_reference=[400.0, 700.0], verified=False)
    check("orientation follows the reference point", flip.side_of((600, 900)) == "bowler",
          f"got {flip.side_of((600, 900))}")
    check("signed distance sign", cal.signed_bowler_px((600, 300)) > 0)
    check("round trip serialisation",
          MiddleLineCalibration.from_dict(cal.to_dict()).side_of((600, 900)) == "batsman")

    print("missing detector checkpoint")
    with tempfile.TemporaryDirectory() as folder:
        video_path = Path(folder) / "recording.mp4"
        video_path.write_bytes(b"placeholder")
        analysis = VideoAnalysis(UmpireSettings(ball_weights=str(Path(folder) / "missing.pt")))
        analysis.video_id = "self-test:recording.mp4"
        analysis.video_path = video_path
        analysis.meta = {"frames": 1}
        analysis.calibration = cal
        check("result key tolerates missing checkpoint", analysis.result_key() is not None)
        try:
            analysis.start(start_frame=0, end_frame=1)
        except ValueError as exc:
            check("analysis reports missing checkpoint", "checkpoint is missing" in str(exc))
        else:
            check("analysis reports missing checkpoint", False, "no error was raised")

    print("first-bounce estimation")
    pts = _flight(bounce_at=15)
    samples = _samples_from_path(pts, [22 + 0.5 * i for i in range(len(pts))])
    event, why = detect_first_bounce(samples, settings, fps=60.0)
    check("bounce found", event is not None, why)
    if event:
        err = abs(event.frame - 15)
        check(f"bounce frame within 1 ({event.frame} vs 15)", err <= 1, f"error {err}")
        truth = samples[15]
        truth_pt = np.array([truth.x, truth.y + truth.height / 2.0])
        p_err = float(np.hypot(event.point[0] - truth_pt[0], event.point[1] - truth_pt[1]))
        # Tolerance: under one ball radius (the contact point is the ball's
        # bottom, so a fraction of a radius is the expected residual).
        radius = truth.height / 2.0
        check(f"bounce point within 0.6 radius ({p_err:.1f} px, r={radius:.0f})",
              p_err <= 0.6 * radius, f"error {p_err:.1f}")
        check("contact is not the first sample", event.frame > samples[0].frame + 2)

    pts2 = _flight(bounce_at=12, second_bounce=24)
    s2 = _samples_from_path(pts2, [24] * len(pts2))
    event2, why2 = detect_first_bounce(s2, settings, fps=60.0)
    check("first bounce chosen over the second", event2 is not None and abs(event2.frame - 12) <= 2,
          f"{why2} frame={getattr(event2, 'frame', None)}")

    smooth = [(200 + 11 * t, 300 + 5 * t + 0.3 * t * t) for t in range(30)]
    ev3, why3 = detect_first_bounce(_samples_from_path(smooth, [25] * 30), settings, fps=60.0)
    check("smooth flight is not called a bounce", ev3 is None, why3)

    short = _samples_from_path(_flight(10, n=11), [25] * 11)
    ev4, why4 = detect_first_bounce(short, settings, fps=60.0)
    check("track that ends at the bounce is rejected", ev4 is None, why4)

    gappy = [s for i, s in enumerate(_samples_from_path(_flight(15, n=34), [26] * 34))
             if i % 2 == 0 or i < 20]
    ev5, _ = detect_first_bounce(gappy, settings, fps=60.0)
    check("sparse track still finds the bounce", ev5 is not None and abs(ev5.frame - 14) <= 3,
          f"frame={getattr(ev5, 'frame', None)}")

    print("decision engine")
    evs = _samples_from_path(_flight(15), [24] * 32)
    bounce_y = float(pts[15][1] + 12.0)
    legal_cal = _line(bounce_y - 90.0)  # line on the bowler's side of the bounce
    dec = judge_first_bounce(legal_cal, _event(evs), settings, fps=60.0)
    check("bounce on the batsman side is LEGAL", dec.outcome == "LEGAL", f"{dec.outcome}: {dec.reason}")

    noball_cal = _line(bounce_y + 90.0)  # line on the batsman's side of the bounce
    dec2 = judge_first_bounce(noball_cal, _event(evs), settings, fps=60.0)
    check("bounce on the bowler side is NO_BALL", dec2.outcome == "NO_BALL", f"{dec2.outcome}: {dec2.reason}")
    legal_cal.pitch = noball_cal.pitch = [[200, 300], [800, 300], [800, 800], [200, 800]]
    check("pitch validation preserves the fitted legal decision",
          judge_first_bounce(legal_cal, _event(evs), settings).outcome == "LEGAL")
    check("pitch validation preserves the fitted no-ball decision",
          judge_first_bounce(noball_cal, _event(evs), settings).outcome == "NO_BALL")
    legal_cal.pitch = [[700, 300], [900, 300], [900, 800], [700, 800]]
    outside = judge_first_bounce(legal_cal, _event(evs), settings)
    check("batter-side bounce beyond the sideline is NO-BALL",
          outside.outcome == "NO_BALL" and outside.details.get("pitch_status") == "outside"
          and outside.signed_px < 0)
    px, py = dec.bounce.point
    for offset in (-1, 0, 1):
        edge = float(px) + offset
        legal_cal.pitch = [[edge, py-800], [edge+200, py-800], [edge+200, py+100], [edge, py+100]]
        overlap = classify_contact(legal_cal, dec.bounce)
        check(f"sideline overlap from {offset:+d} px stays REVIEW",
              overlap.outcome == "REVIEW" and overlap.details.get("pitch_status") == "boundary_overlap")
    from dataclasses import replace
    along = replace(dec.bounce, uncertainty_px=26, spatial_floor_px=3,
                    timing_displacements=np.array([[0., 25.], [0., 18.]]), extra_uncertainty_px=1)
    legal_cal.pitch = [[px-9, py-800], [px+100, py-800], [px+100, py+100], [px-9, py+100]]
    check("timing error parallel to the pitch edge does not block a fair contact",
          classify_contact(legal_cal, along).outcome == "LEGAL")
    across = replace(along, timing_displacements=along.timing_displacements[:, ::-1])
    check("timing uncertainty across the sideline stays REVIEW",
          classify_contact(legal_cal, across).outcome == "REVIEW")
    check("painted pitch edges work in either corner order",
          classify_contact(replace(legal_cal, pitch=legal_cal.pitch[::-1]), along).outcome == "LEGAL")
    legal_cal.pitch = [[700, 300], [900, 300], [900, 800], [700, 800]]
    legal_cal.verified = False
    check("unverified calibration never calls an outside NO_BALL",
          classify_contact(legal_cal, dec.bounce).outcome == "REVIEW")
    legal_cal.verified = True
    legal_cal.pitch = None

    exact = _line(bounce_y)
    dec3 = judge_first_bounce(exact, _event(evs), settings, fps=60.0)
    for convention in ("legal", "no_ball"):
        exact.line_convention = convention
        check("middle-line contact stays REVIEW with saved " + convention + " convention",
              judge_first_bounce(exact, _event(evs), settings, fps=60.0).outcome == "REVIEW")
    check("bounce on the line is REVIEW", dec3.outcome == "REVIEW" and dec3.side == "on_line",
          f"{dec3.outcome}/{dec3.side}")
    exact.pitch = [[200, 300], [800, 300], [800, 800], [200, 800]]
    exact.band_px = 25
    for convention, expected in (("legal", "LEGAL"), ("no_ball", "NO_BALL")):
        exact.line_convention = convention
        check("contact bounded inside the line band respects " + convention,
              classify_contact(exact, dec.bounce).outcome == expected)

    wrong = _line(bounce_y - 400.0)  # line far above: the track starts 'on the batsman side'
    dec4 = judge_first_bounce(wrong, _event(evs), settings, fps=60.0)
    check("tracks first seen on the batsman side can still be judged", dec4.outcome == "LEGAL", dec4.reason)

    near = judge_first_bounce(_line(bounce_y - 2.0), _event(evs), settings, fps=60.0)
    check("marginal bounce inside uncertainty is REVIEW", near.outcome == "REVIEW", near.reason)

    no_bounce = judge_first_bounce(_line(600.0),
                                   _event(_samples_from_path(smooth, [25] * 30, start_gap=1)),
                                   settings, fps=60.0)
    check("no bounce -> REVIEW", no_bounce.outcome == "REVIEW", no_bounce.reason)

    legal_cal.verified = False
    check("unverified line requires REVIEW", judge_first_bounce(legal_cal, _event(evs), settings).outcome == "REVIEW")
    interrupted = [s for s in evs if not 7 <= s.frame <= 10]
    check("missing approach cannot establish the first contact",
          detect_first_bounce(interrupted, settings)[0] is None)
    sideways = [(5*t + max(0,t-14)*24, 280+6*t) for t in range(30)]
    check("lateral deflection alone is not a bounce",
          detect_first_bounce(_samples_from_path(sideways,[18]*30), settings)[0] is None)
    strike = [(200 + 5 * (i if i <= 15 else 30-i), y) for i, (_, y) in enumerate(pts)]
    impact, reason = detect_first_bounce(_samples_from_path(strike, [12]*len(strike)), settings)
    check("reversing bat deflection is rejected", impact is None and "deflection" in reason, reason)

    before, middle, after = [np.zeros((90, 120, 3), np.uint8) for _ in range(3)]
    for image, cx in ((before, 30), (middle, 58), (after, 90)):
        cv2.circle(image, (cx, 42), 5, (10, 210, 200), -1)
    left = BallSample(10, 30, 42, .5, 11, 11)
    right = Detection(85, 37, 95, 47, .5)
    guess = np.array([60, 42])
    def bracket():
        return DeliverySegmenter._bracket_patch(middle, before, after, left, right, guess, 18)
    measured = bracket()
    check("gap uses measured moving pixels", measured is not None and measured.conf is None
          and np.linalg.norm(measured.center-[58,42]) < 1)
    cv2.circle(middle, (60, 57), 5, (10, 210, 200), -1)
    check("two matching patches leave a gap", bracket() is None)
    before[:, 45:75] = middle[:, 45:75]
    check("a stationary patch cannot fill a gap", bracket() is None)
    before[:, 45:75] = 0
    middle[:] = 0
    cv2.ellipse(middle, (58, 42), (18, 5), 0, 0, 360, (10, 210, 200), -1)
    step = np.array([32., 0.])
    blurred = DeliverySegmenter._bracket_patch(middle, before, after, left, right, guess, 18, step=step)
    check("bracket measures a streak along the ball's displacement",
          blurred is not None and np.linalg.norm(blurred.center - [58, 42]) < 1)
    transverse = DeliverySegmenter._bracket_patch(middle, before, after, left, right, guess, 18, step=step[::-1])
    check("bracket rejects an oversized streak across the ball's displacement", transverse is None)

    release_tracker = DeliverySegmenter(settings, direction=(1., 0.))
    prior_points = [(30, 44), (46, 51), (62, 58), (78, 65),
                    (94, 58), (110, 51), (126, 44)]
    flight = []
    for frame, (x, y) in enumerate(prior_points):
        image = np.zeros((100, 160, 3), np.uint8)
        cv2.circle(image, (x, y), 5, (10, 210, 200), -1)
        release_tracker._recent_frames.append((frame, image))
        if frame >= 3:
            flight.append(BallSample(frame, x, y, .5, 10, 10))
    check("measured descent and rebound disqualify a rising release seed",
          release_tracker.has_incoming_release_track(flight))
    for frame, image in list(release_tracker._recent_frames)[:3]:
        image[:] = 0
    check("upward departure alone cannot prove an earlier rebound",
          not release_tracker.has_incoming_release_track(flight))
    blur_tracker = DeliverySegmenter(settings)
    blur_tracker.update(0, [Detection(20, 37, 30, 47, .8)])
    blur_tracker._velocity = np.array([18., 9.])
    blur_frame = np.zeros((90, 120, 3), np.uint8)
    color = (10, 210, 200)
    blur_frame[48, 41:46] = color
    blur_frame[53, 39:47] = color
    hsv = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_BGR2HSV)[0, 0].astype(float)
    blur_center = np.array([43., 51.])
    recovered_blur = blur_tracker._measure_motion(
        blur_frame, np.zeros_like(blur_frame), blur_center, (*hsv, 10.), join_blur=True)
    check("measured blur fragments recover a ball center",
          recovered_blur is not None and recovered_blur.conf is None
          and np.linalg.norm(recovered_blur.center - blur_center) < 2)
    check("stationary blur fragments cannot recover a ball",
          blur_tracker._measure_motion(blur_frame, blur_frame, blur_center, (*hsv, 10.), join_blur=True) is None)
    release_tracker = DeliverySegmenter(settings)
    release_tracker.update(0, [], before)
    release_box = Detection(25, 37, 35, 47, .8)
    check("stationary release-area box cannot seed a track",
          not release_tracker.moving_release_box(before, release_box))
    check("motion at a release-area box is measured",
          release_tracker.moving_release_box(after, release_box))
    # Exercise the complete release gate, including unrelated ball detections
    # after the end of a flight. The simulated detector supplies boxes only.
    class Boxes:
        box = None
        clutter = None

        def nearby_ball(self, frame, center, radius):
            if self.clutter is not None:
                return [self.clutter]
            return [self.box] if self.box else []

        def ball_detections(self, frame):
            return [self.box] if self.box else []

    quiet = MiddleLineCalibration([180, 50], [180, 275], [50, 150],
                                  release_point=[50, 150], batsman_point=[440, 150],
                                  pitch=[[50, 50], [50, 250], [440, 250], [440, 50]])
    probe_pipeline = UmpirePipeline(quiet, settings, fps=60, detectors=Boxes(), log=lambda _: None)
    release_area = ReleaseArea(quiet, 560, 300)
    check("calibrated pitch width keeps a bowler near the edge in the release gate",
          release_area.half_width < 0.8 * quiet.length_px
          and release_area.at_release(release_area.origin + release_area.normal * 75))
    check("calibrated pitch width excludes a fielder outside the bowler-end lane",
          not release_area.at_release(release_area.origin + release_area.normal * 170))
    phoenix_cal = MiddleLineCalibration(
        p1=[933.82, 668.99], p2=[1311.05, 664.47],
        bowler_reference=[948.50, 580.89], verified=True,
        release_point=[948.50, 580.89], batsman_point=[1434.15, 832.99],
        pitch=[[854.76, 583.15], [1042.24, 578.63],
               [1753.78, 812.66], [1114.53, 853.32]],
    )
    phoenix_area = ReleaseArea(phoenix_cal, 1920, 1080)
    check("Phoenix calibration keeps the bowler's release approach searchable",
          phoenix_area.at_release(np.array([870., 465.])))
    check("Phoenix false player detection at frame 4274 is outside the release lane",
          not phoenix_area.at_release(np.array([1110.7, 411.2])))
    appearance_drift = [
        BallSample(0, 50, 150, .8, 6, 6),
        BallSample(2, 62, 150, .8, 6, 6),
        BallSample(4, 74, 150, .8, 6, 6),
        BallSample(5, 80, 150, None, 6, 6, "appearance"),
        BallSample(6, 100, 150, None, 6, 6, "appearance"),
        BallSample(7, 125, 150, None, 6, 6, "appearance"),
    ]
    check("appearance-only drift cannot verify release-area departure",
          not probe_pipeline._verified_departure(appearance_drift, release_area, True))
    still = np.zeros((300, 560, 3), np.uint8)
    for i in range(15):
        probe_pipeline.process(still, i)
    check("motion-free source still runs sparse detector probes without inventing a delivery",
          probe_pipeline.detector_probe_frames == 3 and not probe_pipeline.finalize())

    end_on = MiddleLineCalibration([140, 260], [470, 260], [280, 165],
                                   release_point=[280, 165],
                                   pitch=[[240, 165], [320, 165], [530, 410], [40, 410]])
    distant = ReleaseArea(end_on, 560, 460)
    check("foreshortened pitch accepts a release just ahead of the automatic ground mark",
          distant.at_release(distant.origin + distant.axis * 1.15 * distant.radius)
          and not distant.at_release(distant.origin + distant.axis * distant.length))
    check("foreshortened release excludes an overhead return in the run-up",
          not distant.at_release(distant.origin - [0, 2 * int(distant.release_extent) + 1]))
    background = np.zeros((460, 560, 3), np.uint8)
    arm_motion = background.copy()
    arm_motion[112:124, 266:278] = 255
    before, after = distant.patch(background), distant.patch(arm_motion)
    check("release motion remains visible in the focused tile when lost in the wide crop",
          distant.movement(before, after) and not distant.movement(before[:64], after[:64]))

    def replay(path, middle=180, moving_bowler=True, mirror=False, stale_seed=False):
        transform = lambda x: 560-x if mirror else x
        cal = MiddleLineCalibration([transform(middle),50], [transform(middle),275],
                                    [transform(35),125], verified=True, band_px=2,
                                    release_point=[transform(50),110], batsman_point=[transform(440),215],
                                    pitch_complete=True, pitch=[[transform(x), y] for x,y in
                                        [(0,0),(560,0),(560,299),(0,299)]])
        boxes = Boxes()
        pipeline = UmpirePipeline(cal, settings, fps=30, detectors=boxes, log=lambda m: None)
        # Legacy eligibility used the absolute value of axial displacement.
        baseline = DeliverySegmenter(settings, direction=[1,0])
        legacy_events = []
        for i, position in enumerate([None]*5 + path + [None]*15):
            frame = np.zeros((300,560,3), np.uint8)
            if moving_bowler and (i in (2,3,4) or stale_seed and i in (17,18)):
                cv2.rectangle(frame,(transform(42),96),(transform(58),123),(180,180,180),-1)
            boxes.box = None
            if stale_seed:
                boxes.clutter = Detection(48, 135, 54, 141, .9) if i == 4 or 19 <= i <= 20 else None
            if position is not None:
                x,y = transform(position[0]), position[1]
                boxes.box = Detection(x-3,y-3,x+3,y+3,.8)
                if stale_seed:
                    cv2.circle(frame, (round(x), round(y)), 3, (30, 220, 190), -1)
            if baseline.tracking and boxes.box:
                baseline.direction[0] = 1 if boxes.box.center[0] >= baseline.samples[0].x else -1
            event = baseline.update(i, boxes.ball_detections(frame))
            if event:
                legacy_events.append(event)
            pipeline.process(frame, i)
        return len(legacy_events), pipeline.finalize()

    negatives = {
        "keeper return": [(x,150) for x in range(450,30,-12)],
        "ball near batsman before release": [(x,210) for x in range(340,420,8)],
        "fielder pass away from release": [(x,40) for x in range(150,330,9)],
        "ball behind batsman": [(x,210) for x in range(450,545,8)],
        "ball passing release spot with no bowler movement": [(x,110) for x in range(50,300,10)],
    }
    for name, path in negatives.items():
        old_count, new_events = replay(path, moving_bowler="no bowler" not in name)
        check(name + " suppressed", old_count == 1 and not new_events)
    flight = [(50+10*t,110+2*t+.24*t*t if t<=16 else
               110+32+.24*16**2-7*(t-16)+.18*(t-16)**2) for t in range(31)]
    for line,expected,mirror in [(165,"LEGAL",False),(265,"NO_BALL",True)]:
        _, emitted = replay(flight + [None]*15 + negatives["keeper return"], line, mirror=mirror)
        check("one directed release and first bounce " + expected,
              len(emitted) == 1 and emitted[0]["outcome"] == expected
              and abs(emitted[0]["bounce_frame"]-21)<=1, str([(d["outcome"],d["bounce_frame"]) for d in emitted]))
    _, uncertain = replay([None if 7 <= i <= 10 else point for i, point in enumerate(flight)])
    _, reacquired = replay([None]*14 + flight, stale_seed=True)
    check("release survives a failed stationary seed",
          len(reacquired) == 1 and reacquired[0]["bounce_frame"] is not None
          and abs(reacquired[0]["bounce_frame"]-35) <= 1)
    check("verified delivery exports measured tracking and segment boundaries",
          len(reacquired) == 1
          and reacquired[0]["frame_start"] <= reacquired[0]["release_verified_frame"]
          <= reacquired[0]["termination_frame"]
          and reacquired[0]["tracking"]["observed_yolo"] > 0
          and all(sample["source"] in {"yolo", "yolo_crop", "appearance", "bracket"}
                  for sample in reacquired[0]["trajectory"]))
    check("weak contact remains unresolved",
          len(uncertain) == 1 and uncertain[0].get("candidate")
          and uncertain[0]["bounce_frame"] is None and uncertain[0]["outcome"] == "REVIEW")
    _, clipped = replay(flight[:15])
    check("flight without visible impact has no binary call or contact coordinates",
          len(clipped) == 1 and clipped[0]["outcome"] == "REVIEW"
          and clipped[0]["bounce_frame"] is None and clipped[0]["bounce_point"] is None)
    toss = [(50+10*i, 112-i+.18*i*i) for i in range(23)]
    for mirrored in (False, True):
        _, airborne = replay(toss, mirror=mirrored)
        check("airborne crossing alone stays unresolved in either direction",
              len(airborne) == 1 and airborne[0]["outcome"] == "REVIEW"
              and airborne[0]["prediction_basis"] == "unresolved"
              and airborne[0]["bounce_point"] is None)
    _, gapped_toss = replay([None if i in (10,11) else pt for i,pt in enumerate(toss)])
    check("gap before crossing cannot verify full toss",
          bool(gapped_toss) and all(d["outcome"] == "REVIEW" for d in gapped_toss))
    perspective_cal = MiddleLineCalibration([130, 10], [130, 270], [30, 120],
                                             verified=True, band_px=2)
    accelerating = _event([BallSample(i, x, 100 + (x-90)**2 / 400, .8, 8, 8)
                           for i, x in enumerate([20, 28, 38, 49, 65, 87, 115, 151, 194])])
    pending = BounceDecision("REVIEW", "unknown", "No fitted contact", "insufficient")
    check("smooth flight with changing image speed verifies the crossing",
          classify_full_toss(perspective_cal, accelerating, pending).outcome == "LEGAL")
    possible_impact = replace(pending, details={"candidate": {"frame": 7}})
    check("an impact candidate alone cannot verify a full toss",
          classify_full_toss(perspective_cal, accelerating, possible_impact).outcome == "REVIEW")
    verified_strike = classify_full_toss(perspective_cal, accelerating, possible_impact, reversal_frame=10)
    check("airborne crossing and measured reversal verify a full toss without a bounce",
          verified_strike.outcome == "LEGAL" and verified_strike.bounce is None
          and verified_strike.details.get("bat_reversal_verified_frame") == 10)
    pitch = MiddleLineCalibration([50,50],[150,50],[100,20], verified=True,
                                  pitch=[[50,0],[150,0],[150,200],[50,200]],
                                  pitch_complete=True, image_size=[120,100])
    check("ground contact maps from bowler to batter in pitch coordinates",
          pitch.normalized_ground_contact([75, 150]) == [.25, .75])
    check("homography retains a ground contact beyond the sideline",
          pitch.normalized_ground_contact([170, 150]) == [1.2, .75])
    for point, expected in [((100,25),"NO_BALL"),((100,80),"LEGAL"),
                            ((30,80),"NO_BALL"),((170,80),"NO_BALL"),
                            ((100,220),"LEGAL"),((130,150),"LEGAL"),
                            ((150,120),"REVIEW")]:
        contact=replace(dec.bounce, point=np.array(point, dtype=float), uncertainty_px=2,
                        timing_displacements=None)
        check(f"complete pitch at {point}: {expected}", classify_contact(pitch, contact).outcome == expected)
        for transform in (lambda x,y:(200-x,y), lambda x,y:(200-y,x)):
            rotated=replace(pitch,p1=transform(*pitch.p1),p2=transform(*pitch.p2),
                            bowler_reference=transform(*pitch.bowler_reference),
                            pitch=[transform(*p) for p in pitch.pitch])
            rotated_contact=replace(contact,point=np.array(transform(*point),dtype=float))
            check(f"orientation preserves rule at {point}",
                  classify_contact(rotated,rotated_contact).outcome == expected)
    partial=replace(pitch,pitch_complete=False)
    check("a cropped end still allows calibrated sidelines",
          classify_contact(partial, replace(contact,point=np.array([170,120]))).outcome == "NO_BALL"
          and classify_contact(partial, replace(contact,point=np.array([100,120]))).outcome == "LEGAL")
    project = lambda x,y: ((2*x+.4*y)/(1+.003*y), (y+.2*x)/(1+.003*y))
    tilted = replace(pitch, p1=project(*pitch.p1), p2=project(*pitch.p2),
                     bowler_reference=project(*pitch.bowler_reference),
                     pitch=[project(*q) for q in pitch.pitch])
    for point, expected in [((100,120),"LEGAL"),((30,120),"NO_BALL"),((170,120),"NO_BALL")]:
        transformed = replace(contact, point=np.array(project(*point)))
        check("projective camera view preserves width rule " + str(point),
              classify_contact(tilted, transformed).outcome == expected)
    print(f"\n{passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


# ------------------------------------------------------------------- offline
def run_video(
    video: str,
    calibration_path: str,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    out_dir: str = "results/midline_dev",
    settings: Optional[UmpireSettings] = None,
    detectors: Optional[Detectors] = None,
    quiet: bool = False,
) -> dict:
    settings = settings or UmpireSettings.load()
    cal = MiddleLineCalibration.load(calibration_path)
    if not Path(video).is_file():
        raise ValueError("Choose a local recorded video file")
    if cal.video:
        source = Path("sessions/videos") / cal.video[7:] if cal.video.startswith("upload:") else Path(cal.video)
        if source.resolve() != Path(video).resolve():
            raise ValueError("Calibration belongs to a different recording")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, cal.reference_frame)
    ok, reference = cap.read()
    if not ok:
        cap.release()
        raise ValueError("Calibration reference frame is unavailable")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
    if not quiet:
        print(f"[video] {video}  fps={fps:.2f}  frames {start_frame}..{end_frame or 'end'}")
        print(f"[cal]   line {cal.p1} -> {cal.p2}  bowler_positive={cal.bowler_is_positive} "
              f"convention={cal.line_convention} verified={cal.verified}")

    pipeline = UmpirePipeline(cal, settings, fps=fps, detectors=detectors, reference_image=reference,
                              log=(lambda m: None) if quiet else print)
    idx = int(end_frame or cap.get(cv2.CAP_PROP_FRAME_COUNT))
    windows, inspected = scan_windows(video, cal, start_frame, idx, fps)
    detailed = 0
    for lo, hi in windows:
        cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
        pipeline.begin_window()
        for index in range(lo, hi):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {index}")
            pipeline.process(frame, index, cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
            detailed += 1
        pipeline.finalize()
    cap.release()

    stamp = f"{int(start_frame)}_{idx}"
    run_dir = Path(out_dir) / f"run_{Path(video).stem}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "decisions.json").write_text(
        json.dumps({"video": str(video), "start_frame": int(start_frame), "end_frame": idx,
                    "fps": fps, "calibration": cal.to_dict(),
                    "deliveries": pipeline.decisions}, indent=2),
        encoding="utf-8",
    )
    for number, images in pipeline.decision_images.items():
        for kind, jpeg in images.items():
            path = run_dir / f"delivery_{number:02d}_{kind}.jpg"
            path.write_bytes(jpeg)
    if not quiet:
        print(f"[run]   {len(pipeline.decisions)} delivery decision(s) -> {run_dir}")
        for d in pipeline.decisions:
            print(f"        #{d['delivery']} {d['outcome']:8s} {d['side']:9s} "
                  f"bounce={d.get('bounce_frame')} {d.get('distance_px')}px "
                  f"({d.get('evidence_level')})  {d['reason']}")
    return {
        "video": str(video), "fps": fps, "start_frame": int(start_frame), "end_frame": idx,
        "run_dir": str(run_dir), "deliveries": pipeline.decisions,
        "scan_frames": inspected, "dense_frames": detailed,
    }


def run_windows(
    video: str,
    calibration_path: str,
    windows_csv: str,
    out_dir: str = "results/midline_dev",
    pad_before: int = 10,
    pad_after: int = 45,
    settings: Optional[UmpireSettings] = None,
) -> dict:
    """Analyse only the delivery windows of a CSV: fast, repeatable evaluation."""
    settings = settings or UmpireSettings.load()
    detectors = Detectors(
        ball_weights=settings.ball_weights,
        person_weights=settings.person_weights,
        ball_imgsz=int(settings.ball_imgsz),
        ball_conf=float(settings.ball_conf),
        device=str(settings.device),
        with_person=False,
    )
    rows = list(csv.DictReader(Path(windows_csv).read_text(encoding="utf-8-sig").splitlines()))
    results = []
    for row in rows:
        start = max(0, int(row["start_frame"]) - pad_before)
        end = int(row["end_frame"]) + pad_after
        print(f"\n=== delivery {row.get('delivery_id')}  frames {start}..{end} ===")
        try:
            out = run_video(video, calibration_path, start, end, out_dir,
                            settings=settings, detectors=detectors)
        except Exception as exc:
            print(f"    window failed: {type(exc).__name__}: {exc}")
            continue
        out["window"] = row.get("delivery_id")
        results.append(out)
    summary = Path(out_dir) / "windows_summary.json"
    summary.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[summary] {summary}")
    return {"windows": results, "summary": str(summary)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Underarm turf first-bounce umpire")
    parser.add_argument("--self-test", action="store_true", help="run synthetic checks")
    parser.add_argument("--video", help="recorded video to analyse")
    parser.add_argument("--calibration", default="calibration/midline.json",
                        help="middle-line calibration JSON")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--windows", help="delivery windows CSV (frame ranges)")
    parser.add_argument("--pad-before", type=int, default=10)
    parser.add_argument("--pad-after", type=int, default=45)
    parser.add_argument("--out", default="results/midline_dev")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()
    if args.windows:
        if not args.video:
            parser.error("--windows also needs --video")
        settings = UmpireSettings.load()
        run_windows(args.video, args.calibration, args.windows, args.out,
                    args.pad_before, args.pad_after, settings)
        return 0
    if args.video:
        run_video(args.video, args.calibration, args.start_frame, args.end_frame, args.out)
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
