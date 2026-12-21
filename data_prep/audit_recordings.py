"""Replay complete reviewed recordings with the active Studio model.

Run from the project root with Studio running locally. Only validation and
test recordings are eligible. The inference request contains no reference
frame or contact point. Compare the saved responses with feedback afterward.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

import cv2

from umpire.annotation_store import source_key
from umpire.learning import BASE, ROOT, RUNS, active_profile, atomic, read
from umpire.tracklet_linking import path_id, primary_path
from umpire.video_frames import source_frame_count


def api(path="", body=None):
    request = Request("http://127.0.0.1:8000/api/umpire/tracking"+path,
                      data=None if body is None else json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=90) as response:
        return json.load(response)


def submission(source, color):
    name = source["video_id"].removeprefix("upload:")
    path = Path("sessions/videos") / name
    if (source["role"] not in {"test", "val"} or not source["video_id"].startswith("upload:")
            or path.resolve().parent != Path("sessions/videos").resolve()
            or source_key(path) != source["key"]):
        raise ValueError("Only unchanged local validation and test recordings can be replayed")
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = source_frame_count(path)
        if not count or not fps:
            raise ValueError("Cannot decode this recording")
    finally:
        cap.release()
    return dict(video_id=source["video_id"], model="adaptive", color_mode=color,
                small_ball_search=True, trajectory_mode="smooth", start_s=0, end_s=count/fps)


def track_coverage(labels, trace):
    """Score the primary detector track only, without credit for interpolation."""
    truth = {row["frame"]: row["box"] for row in labels if not row.get("weak")}
    if not truth:
        return None
    hits = predictions = seen = 0
    with trace.open(encoding="utf-8") as raw:
        for line in raw:
            row = json.loads(line)
            if row["frame"] not in truth:
                continue
            seen += 1
            primary = primary_path(row)
            boxes = [o["box"] for o in row["observations"]
                     if primary is not None and path_id(o) == primary]
            predictions += len(boxes)
            expected = truth[row["frame"]]
            if expected:
                x1, y1, x2, y2 = expected
                hits += any(x1-4 <= (l+r)/2 <= x2+4 and y1-4 <= (t+b)/2 <= y2+4
                            for l, t, r, b in boxes)
    if seen != len(truth):
        raise ValueError("Incomplete evaluation trace")
    positives = sum(bool(box) for box in truth.values())
    return dict(labeled_ball_frames=positives, empty_frames=seen-positives, predictions=predictions,
                hits=hits, precision=hits/predictions if predictions else None,
                recall=hits/positives if positives else None)


def compare(source, job, review):
    if (job["source_sha256"] != source["key"] or job["status"] != "finished"
            or job["start_s"] != 0 or job["processed_frames"] != job["total_frames"]
            or job["missing_tail_frames"]):
        raise ValueError("Run does not match the reviewed source")
    confirmed = {c["frame"] for clip in source["clips"] for c in clip["contacts"] if not c["rejected"]}
    rejected = {c["frame"] for clip in source["clips"] for c in clip["contacts"] if c["rejected"]}
    candidates = sorted(e["frame"] for e in job["bounce_events"])
    def matches(frames):
        # One automatic candidate cannot count as multiple confirmed hits.
        remaining = candidates.copy()
        assigned = {}
        for frame in sorted(frames):
            nearby = [p for p in remaining if abs(p-frame) <= 1]
            assigned[frame] = min(nearby) if nearby else None
            if nearby:
                remaining.remove(assigned[frame])
        return assigned
    outcomes = dict(review["delivery_outcomes"])
    decision = review.get("decision") or {}
    if not outcomes and len(candidates) == 1 and decision.get("event_id"):
        outcomes[decision["event_id"]] = ("REVIEW" if decision.get("evidence_level") == "marginal"
                                           else decision["outcome"])
    return dict(video_id=job["video_id"], role=source["role"], run=job["id"],
                checkpoint=job["checkpoint_sha256"], tracker=job["tracker_version"],
                temporal_model_version=job.get("temporal_model_version"),
                temporal_hits=job.get("search", {}).get("temporal_hits", 0),
                frames=job["processed_frames"], fps=job["tracking_fps"],
                missing_tail_frames=job["missing_tail_frames"], detector_calls=job["detector_calls"],
                tracked_frames=job["tracked_frames"], visual_frames=job["visual_frames"],
                candidates=candidates, confirmed_matches=matches(confirmed-rejected),
                repeated_rejections=matches(rejected-confirmed), conflicting_labels=sorted(confirmed & rejected),
                primary_track=track_coverage(source.get("labels", []), RUNS/f"ball_track_{job['id']}.tracks.jsonl"),
                outcomes=outcomes, gaps=[g["last_frame"] for g in review["missing_rebounds"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--role", choices=["val", "test"], default="val")
    parser.add_argument("--color", choices=["any", "lime"], default="any")
    parser.add_argument("--wait", type=int, default=0, help="Seconds to wait for an active run to finish")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    weights, profile = active_profile()
    digest = source_key(weights)
    seed = read(BASE.with_suffix(".training.json"))
    feedback = read(ROOT/"feedback.json")
    eligible = [s for s in feedback["sources"] if s["role"] == args.role and s["clips"]]
    if not eligible:
        raise ValueError("No reviewed recordings with that role")
    report = dict(note="Only reviewed contacts are scored. Other candidates are ungraded. "
                       "This cannot measure precision on an incompletely labeled recording.", recordings=[])
    deadline = time.monotonic()+args.wait
    for source in eligible:
        if source["key"] in seed["training_source_keys"] or source["group"] in seed["training_groups"]:
            raise ValueError("Source overlaps seed training")
        if profile["version"] != "baseline" and source["group"] not in profile["validation_groups"]:
            raise ValueError("Independence from the active feedback model is unknown")
        request = submission(source, args.color)
        while api("/active"):
            if time.monotonic() >= deadline:
                raise RuntimeError("Studio is busy")
            time.sleep(3)
        job = api(body=request)
        print(source["video_id"], job["id"], flush=True)
        while job["status"] in {"queued", "processing"}:
            time.sleep(2)
            job = api("/"+job["id"])
        if job["status"] != "finished" or job["checkpoint_sha256"] != digest:
            raise RuntimeError(job.get("error") or "Incomplete run or changed detector")
        if job["end_s"]+1e-6 < request["end_s"]:
            raise RuntimeError("The submitted recording was truncated")
        result = compare(source, job, api("/"+job["id"]+"/bounces"))
        report["recordings"].append(result)
        atomic(args.output, report)
        print(result["confirmed_matches"], flush=True)


if __name__ == "__main__":
    main()
