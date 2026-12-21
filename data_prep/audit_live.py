"""Replay every exposure of a Studio upload with the live inference pipeline.

The saved job supplies only the source fingerprint, pitch and camera settings.
This is a compute benchmark. It excludes capture, queueing and display, and
does not simulate frame drops. Check the live camera separately before use.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
from time import perf_counter

import cv2
import numpy as np

from umpire.annotation_store import FrameReader, source_key
from umpire.midline import needs_alignment
from umpire.pitch_alignment import PitchAlignment
from umpire.ball_tracking import (AdaptiveBallSearch, BallCandidateTracker, OnlineBounce,
                                  measure_frame, recovery_detector, tracking_detector)
from umpire.learning import RECOVERY, RUNS, active_profile, atomic, read
from umpire.video_frames import source_frame_count


def camera_inputs(job):
    video = job["video_id"]
    source = (Path("sessions/videos")/video.removeprefix("upload:")).resolve()
    if (not video.startswith("upload:") or source.parent != Path("sessions/videos").resolve()
            or source_key(source) != job.get("source_sha256")):
        raise ValueError("Expected an unchanged Studio upload with a source fingerprint")
    cal = job.get("calibration")
    if not cal or not cal.get("verified"):
        raise ValueError("A verified pitch is needed to benchmark live calls")
    return source, cal, job["color_mode"], job["small_ball_search"]


def run(source, cal, color, focused, device):
    checkpoint, profile = active_profile()
    count = source_frame_count(source)
    capture = cv2.VideoCapture(str(source))
    times, calls, lost = [], [], []
    measured = motion_only = 0
    try:
        width, height = cal["image_size"]
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not count or not fps or not capture.isOpened():
            raise ValueError("No decodable exposures")
        model = tracking_detector(checkpoint, checkpoint.stat().st_mtime_ns, 960, .10, device, live=True)
        model.detect(np.zeros((height, width, 3), np.uint8))
        recovery = None
        if focused:
            small = np.zeros((416, 416, 3), np.uint8)
            model.detect(small, imgsz=416)
            recovery = recovery_detector(RECOVERY, device, live=True)
            recovery.detect(small)
        initial = model.calls + (recovery.calls if recovery else 0)
        release = cal.get("release_point")
        search = AdaptiveBallSearch(model, color, focused, release, recovery)
        tracker = BallCandidateTracker(max(2, round(.15*fps)), width, release)
        online = OnlineBounce(cal, fps, width, height, profile["filter"])
        alignment = None
        if needs_alignment(cal):
            reader = FrameReader()
            try:
                alignment = PitchAlignment(reader.read(source, cal["reference_frame"]), cal)
            finally:
                reader.close()
        for i in range(count):
            ok, frame = capture.read()
            if not ok or frame.shape[:2] != (height, width):
                raise ValueError(f"Invalid source frame or camera size at {i}")
            started = perf_counter()
            row = measure_frame(frame, i, search, tracker, alignment)
            contact = online.update(row)
            if contact and not contact["unverified_play"]:
                calls.append(contact)
            elif gap := online.interrupted():
                lost.append(gap)
            times.append((perf_counter()-started)*1000)
            measured += any(o["id"] == row["primary_id"] for o in row["observations"])
            motion_only += bool((row.get("impact_spot") or row.get("bridge_spot")) and not row.get("flight"))
            tracker.confirmed_ids.clear()
            tracker.displayed_ids.clear()
            if (i+1) % 2000 == 0:
                print(i+1, "of", count, "frames", flush=True)
        if capture.grab():
            raise ValueError("Recording extends beyond the verified length")
    finally:
        capture.release()
    return dict(source=source.name, source_sha256=source_key(source), checkpoint=source_key(checkpoint),
                temporal_model_version=search.temporal.model["version"] if search.temporal else None,
                color_mode=color, focused=focused, frames=count, fps=fps, device=str(model.device),
                primary_boxes=measured, new_motion_frames=motion_only,
                temporal_hits=search.stats["temporal_hits"],
                detector_calls=model.calls+(recovery.calls if recovery else 0)-initial,
                processing_ms={f"p{p}": round(float(np.percentile(times, p)), 3) for p in (50, 95, 99)},
                frames_over_budget=sum(t > 1000/fps for t in times), contacts=calls, interruptions=lost,
                note="Warm live inference on all frames. Excludes capture, queueing and display. "
                     "Contact counts are predictions. They do not measure correctness.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", help="Saved tracking run ID")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if not re.fullmatch("[a-f0-9]{32}", args.job):
        parser.error("Invalid job ID")
    if args.output.exists():
        raise FileExistsError(args.output)
    inputs = camera_inputs(read(RUNS/(args.job+".json")))
    result = run(*inputs, args.device)
    atomic(args.output, result)
    print(result["frames"], "frames", result["processing_ms"], len(result["contacts"]), "contacts")


if __name__ == "__main__":
    main()
