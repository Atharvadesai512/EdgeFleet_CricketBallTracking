"""Exact source-frame inspection and persisted bounce corrections."""
from __future__ import annotations

import atexit
from collections import OrderedDict
from functools import lru_cache
import json
from pathlib import Path
import re
import time
from threading import RLock
from typing import Literal
from uuid import uuid4

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from umpire.annotation_store import FrameReader, source_key
from umpire.bounce_review import decorate_events, draw_bounce_marker, find_bounces, review_bounds
from umpire.clip_decision import decide_clip_bounce, play_segment, separate_delivery_calls
from umpire.flight_contact import missing_rebounds
from umpire.live import calibration_path_for, resolve_video, video_meta
from umpire.midline import MiddleLineCalibration, needs_alignment
from umpire.pitch_alignment import PitchAlignment, contact_geometry


def call_label(call):
    if call.get("decision_boundary") == "calibration":
        return "Check line"
    estimate = call.get("prediction")
    if estimate and estimate["review_required"]:
        return "Predicted " + estimate["outcome_label"] + " · Check"
    if call.get("status") == "location_only":
        return "Unresolved"
    if call.get("evidence_level") == "marginal":
        return "Close call"
    return call["outcome_label"]


@lru_cache(maxsize=512)
def _pitch_snapshot(path, size, modified):
    """Read only calibration provenance from completed runs, never their calls."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("status") == "finished":
        return data.get("source_sha256"), data.get("video_id"), data.get("calibration")


def matching_pitches(root, job, source, image_size):
    """Recover geometry only for exact duplicate uploads. Never match by name."""
    digest = job.get("source_sha256")
    if (job.get("rule_basis") in {"manual_line", "tracking_only"}
            or job.get("calibration") is not None or not job.get("use_calibration", True)
            or not job["video_id"].startswith("upload:") or not digest or source_key(source) != digest):
        return []
    pitches = {}
    for path in root.glob("*.json"):
        if not re.fullmatch("[a-f0-9]{32}", path.stem):
            continue
        try:
            stat = path.stat()
            snapshot = _pitch_snapshot(path, stat.st_size, stat.st_mtime_ns)
            if not snapshot:
                continue
            fingerprint, video, cal = snapshot
            if (fingerprint != digest or video == job["video_id"] or not cal
                    or not video.startswith("upload:") or video != cal.get("video")
                    or not cal.get("verified") or not cal.get("pitch") or cal.get("image_size") != image_size):
                continue
            geometry = MiddleLineCalibration.from_dict(cal)
            if job.get("rule_basis") == "projected_halfway":
                geometry = geometry.for_tournament()
                cal = geometry.to_dict()
            if geometry.ordered_pitch() is None or not geometry.release_point or not geometry.batsman_point:
                continue
            key = json.dumps({k: v for k, v in geometry.to_dict().items()
                              if k not in ("video", "created_at", "source", "reference_frame", "notes")},
                             sort_keys=True)
            pitches[key] = cal
        except (ValueError, OSError, TypeError, KeyError, AttributeError, IndexError):
            continue
    return list(pitches.values())


def _agreement(results):
    """Require the same delivery and side under every available pitch."""
    if not results or not results[0].get("event_id") or len({r.get("event_id") for r in results}) != 1:
        return None
    predictions = [r.get("prediction") for r in results]
    if not all(predictions) or len({p["outcome"] for p in predictions}) != 1:
        return None
    first = predictions[0]
    return dict(outcome=first["outcome"], outcome_label=first["outcome_label"],
                basis="matching_recording", review_required=True, pitch_count=len(results),
                reason="The saved pitch for an identical upload gives this estimate." if len(results) == 1
                else f"{len(results)} verified pitch layouts for identical uploads agree on this estimate.")


def duplicate_predictions(pitches, events, rows, fps, width, height, selected, play_type):
    """Use prior camera geometry without changing the original run or its rulings."""
    if not pitches or not events or any(e["status"] != "candidate" for e in events):
        return {}, None
    args = events, rows, fps, width, height
    groups = [separate_delivery_calls(cal, *args) for cal in pitches]
    calls = {}
    for key in groups[0]:
        if not all(key in group for group in groups):
            continue
        estimate = _agreement([group[key] for group in groups])
        decision = decide_clip_bounce(None, *args, selected_event_id=key)
        calls[key] = dict(decision, prediction=estimate)
    if calls and selected is None:
        selected = next(iter(calls))
    if selected in calls and play_type is None:
        return calls, calls[selected]
    options = dict(selected_event_id=selected, play_type_override=play_type)
    alternatives = [decide_clip_bounce(cal, *args, **options) for cal in pitches]
    estimate = _agreement(alternatives)
    if not estimate:
        return calls, None
    decision = decide_clip_bounce(None, *args, selected_event_id=alternatives[0]["event_id"])
    return calls, dict(decision, prediction=estimate)


def recording_gaps(rows, events, fps, calibration, duplicate_pitches):
    """Keep a lost flight if any verified layout places it near the pitch."""
    if not duplicate_pitches:
        return missing_rebounds(rows, events, fps, calibration)
    gaps = {}
    for pitch in duplicate_pitches:
        for gap in missing_rebounds(rows, events, fps, pitch):
            gaps[gap["track_id"], gap["last_frame"]] = gap
    return sorted(gaps.values(), key=lambda gap: gap["last_frame"])


class BounceCorrection(BaseModel):
    event_id: str | None = Field(default=None,max_length=80)
    frame: int = Field(ge=0,strict=True)
    point: list[float] = Field(min_length=2,max_length=2)
    play_type: Literal["unsure", "delivery", "fielding"] = "unsure"
    rejected: bool = False
    restore: bool = False
    verified_verdict: Literal["LEGAL", "NO_BALL"] | None = None


class ReviewImages:
    """Cache a small JPEG window so backward stepping does not decode again."""
    def __init__(self):
        self.reader = FrameReader()
        self.cache = OrderedDict()
        self.lock = RLock()

    def read(self,path,frame,start,end):
        stat = path.stat()
        identity = (str(path),stat.st_size,stat.st_mtime_ns)
        key = (identity,frame)
        with self.lock:
            if key not in self.cache:
                for ordinal in range(max(start,frame-6),min(end,frame+6)+1):
                    k = (identity,ordinal)
                    if k in self.cache:
                        continue
                    image = self.reader.read(path,ordinal)
                    ok,encoded = cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,97])
                    if not ok:
                        raise ValueError("Could not encode source frame")
                    self.cache[k] = encoded.tobytes()
                    while len(self.cache)>40:
                        self.cache.popitem(last=False)
            encoded = self.cache[key]
            self.cache.move_to_end(key)
            return cv2.imdecode(np.frombuffer(encoded,np.uint8),cv2.IMREAD_COLOR)


def make_bounce_review_router(settings,job_loader,root=Path("sessions/tracking_runs")):
    router = APIRouter(prefix="/api/umpire/tracking")
    images = ReviewImages()
    lock = RLock()
    atexit.register(images.reader.close)

    @lru_cache(maxsize=12)
    def indexed(path,modified,fps,width,has_saved_events):
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        return rows,[] if has_saved_events else find_bounces(rows,fps,width)

    def context(identity):
        if not re.fullmatch(r"[0-9a-f]{32}",identity):
            raise HTTPException(404,"Tracking result not found")
        job = job_loader(identity)
        if job["status"]!="finished":
            raise ValueError("Wait for tracking to finish before reviewing a bounce")
        trace = root / f"ball_track_{identity}.tracks.jsonl"
        if not trace.is_file() or trace.stat().st_size==0:
            raise ValueError("This result has no saved ball positions. Run tracking once to enable bounce review.")
        source = resolve_video(settings,job["video_id"])
        if job.get("source_sha256") and source_key(source) != job["source_sha256"]:
            raise ValueError("Recording changed since tracking. Analyze this video again before reviewing.")
        meta = video_meta(source)
        # Preserve the original candidate IDs for saved corrections when the
        # bounce algorithm changes. Older traces may lack an event snapshot.
        saved = job.get("bounce_events")
        rows,automatic = indexed(str(trace),trace.stat().st_mtime_ns,meta["fps"],meta["width"],saved is not None)
        if saved is not None:
            automatic = saved
        override_path = root / f"ball_track_{identity}.bounce_overrides.json"
        with lock:
            overrides = json.loads(override_path.read_text(encoding="utf-8")) if override_path.exists() else {}
        events = decorate_events(automatic,rows,meta["fps"],meta["width"],meta["height"],overrides)
        return source,meta,rows,events,override_path,overrides

    def calibration(identity, revision=None):
        # Historical snapshots stay immutable. Only an explicitly selected
        # saved line for these exact pixels may re-score the original track.
        job = job_loader(identity)
        if not revision:
            return job.get("calibration")
        path = calibration_path_for(settings, job["video_id"])
        if not path.is_file():
            raise ValueError("Save your pitch and no-ball line in Step 3 first.")
        cal = MiddleLineCalibration.load(path)
        if (cal.video != job["video_id"] or cal.line_revision != revision
                or not job.get("source_sha256") or cal.source_sha256 != job["source_sha256"]):
            raise ValueError("The recording or saved no-ball line changed. Reload the video and check Step 3.")
        return cal.for_manual_line().to_dict()

    @lru_cache(maxsize=4)
    def reference_view(identity, source, modified, revision=None):
        cal = calibration(identity, revision)
        reference = images.reader.read(source, cal.get("reference_frame", 0))
        return PitchAlignment(reference, cal)

    @lru_cache(maxsize=512)
    def recheck_frame(identity, source, modified, revision, frame):
        guard = reference_view(identity, source, modified, revision)
        return guard.measure(images.reader.read(source, frame))

    def result(identity,meta,rows,events,selected_event_id=None,play_type=None,revision=None):
        job = job_loader(identity)
        cal = calibration(identity, revision)
        if revision:
            if cal["image_size"] != [meta["width"], meta["height"]]:
                raise ValueError("The saved line does not match this frame size.")
            source = resolve_video(settings, job["video_id"])
            stamp = source.stat().st_mtime_ns
            for item in events:
                if item["status"] != "rejected":
                    item.update(recheck_frame(identity,source,stamp,revision,item["frame"]))
        args = (cal, events, rows, meta["fps"], meta["width"], meta["height"])
        calls = separate_delivery_calls(*args)
        if calls and selected_event_id is None:
            selected_event_id = next(iter(calls))
        if selected_event_id in calls and play_type is None:
            decision = dict(calls[selected_event_id], event_id=selected_event_id)
        else:
            decision = decide_clip_bounce(*args, selected_event_id=selected_event_id, play_type_override=play_type)
        pitches = []
        if args[0] is None and not job.get("calibration_issue"):
            pitches = matching_pitches(root, job, resolve_video(settings, job["video_id"]),
                                       [meta["width"], meta["height"]])
            if pitches and events:
                calls, estimate = duplicate_predictions(pitches, *args[1:], selected_event_id, play_type)
                if estimate is not None:
                    decision = estimate
                if decision.get("prediction"):
                    decision["reason"] = "Confirm the pitch for this upload before relying on the call."
                elif decision.get("status") == "location_only" and all(e["status"] == "candidate" for e in events):
                    decision["reason"] = "The saved layouts for identical footage do not establish one call. Verify the pitch in Step 3."
        if (args[0] and args[0].get("verified") and args[0].get("pitch")
                and args[0].get("image_size") == [meta["width"], meta["height"]]):
            pitch = MiddleLineCalibration.from_dict(args[0])
            for event in events:
                if event["status"] != "rejected":
                    local = contact_geometry(pitch, event)
                    if event.get("alignment") not in ("moved","unverified"):
                        event["pitch_position"] = local.normalized_ground_contact(event["point"])
                    event["play_segment"] = play_segment(local, event, rows, meta["fps"])
        if job.get("calibration_issue") and not revision:
            decision["reason"] = job["calibration_issue"]
        if decision.get("status") == "location_only" and job.get("rule_basis") == "tracking_only":
            decision["reason"] = "No line was saved for this run. Save your no-ball line in Step 3 to judge this contact without retracking."
        # Report the original model result separately after a human correction.
        automatic = None
        if cal and decision.get("status") == "reviewed":
            key = decision.get("event_id")
            raw = [dict(e) for e in job.get("bounce_events") or []]
            if any(e["id"] == key for e in raw):
                if revision:
                    for item in raw:
                        item.update(recheck_frame(identity, source, stamp, revision, item["frame"]))
                automatic = decide_clip_bounce(cal, raw, rows, *args[3:], selected_event_id=key)
        return {"events":events,"fps":meta["fps"],"width":meta["width"],"height":meta["height"],
                "start_frame":rows[0]["frame"],"end_frame":rows[-1]["frame"],
                "decision":decision, "automatic_decision":automatic, "line_revision":revision,
                "delivery_predictions":{key: call["prediction"] for key, call in calls.items()
                                        if call.get("prediction")},
                "delivery_outcomes":{key: ("REVIEW" if call.get("evidence_level") == "marginal"
                                           else call["outcome"]) for key, call in calls.items()},
                "missing_rebounds":recording_gaps(rows, events, meta["fps"], args[0], pitches),
                "delivery_calls":{key: call_label(call) for key, call in calls.items()},
                "note":"Source frames are exact. Automatic contact timing is an estimate; review adjacent frames."}

    @router.get("/{identity}/bounces")
    def bounces(identity:str,selected_event_id:str|None=None,
                play_type:Literal["unsure","delivery","fielding"]|None=None,line_revision:str|None=None):
        _,meta,rows,events,_,_ = context(identity)
        if selected_event_id is not None and not any(e["id"]==selected_event_id for e in events):
            raise HTTPException(404,"Bounce not found")
        return result(identity,meta,rows,events,selected_event_id,play_type,line_revision)

    @router.get("/{identity}/contact-frame")
    def contact_image(identity: str, event_id: str):
        source, _, rows, events, _, _ = context(identity)
        event = next((e for e in events if e["id"] == event_id and e["status"] != "rejected"), None)
        if not event or not rows[0]["frame"] <= event["frame"] <= rows[-1]["frame"]:
            raise HTTPException(404, "No contact frame is available")
        frame = event["frame"]
        ok, encoded = cv2.imencode(".png", images.reader.read(source, frame))
        if not ok:
            raise ValueError("Could not encode the source frame")
        return Response(encoded.tobytes(), media_type="image/png", headers={
            "Cache-Control": "no-store", "X-Source-Frame": str(frame),
            "Content-Disposition": f'attachment; filename="contact-{frame}.png"'})

    @router.get("/{identity}/bounce-frame")
    def frame_image(identity:str,frame:int=Query(ge=0),event_id:str|None=None,
                    zoom:int=Query(default=2,ge=1,le=8),full:bool=False,line_revision:str|None=None):
        source,meta,rows,events,_,_ = context(identity)
        if not rows[0]["frame"] <= frame <= rows[-1]["frame"]:
            raise ValueError("Frame must stay inside the analyzed clip")
        event = next((e for e in events if e["id"]==event_id),None)
        if event_id and event is None:
            raise HTTPException(404,"Bounce not found")
        image = images.read(source,frame,rows[0]["frame"],rows[-1]["frame"])
        saved_calibration = calibration(identity,line_revision)
        # An operator may scrub across a camera cut while a candidate is selected.
        placement = event or {}
        if line_revision:
            placement = recheck_frame(identity,source,source.stat().st_mtime_ns,line_revision,frame)
        elif (needs_alignment(saved_calibration)
                and placement.get("frame") != frame):
            placement = reference_view(identity, source, source.stat().st_mtime_ns).measure(image)
        if (saved_calibration and saved_calibration.get("verified")
                and saved_calibration.get("image_size") == [meta["width"],meta["height"]]
                and placement.get("alignment") not in ("moved","unverified")):
            cal = contact_geometry(MiddleLineCalibration.from_dict(saved_calibration), placement)
            polygon = np.rint(cal.pitch).astype(np.int32)
            cv2.polylines(image,[polygon],True,(75,220,245),2,cv2.LINE_AA)
            cv2.line(image,tuple(map(round,cal.p1)),tuple(map(round,cal.p2)),(255,255,255),2,cv2.LINE_AA)
        bounds = [0,0,meta["width"],meta["height"]] if full or event is None else review_bounds(event["point"],zoom,meta["width"],meta["height"])
        left,top,right,bottom = bounds
        crop = image[top:bottom,left:right].copy()
        if event is not None:
            draw_bounce_marker(crop,event,origin=(left,top),label=False)
        ok,encoded = cv2.imencode(".jpg",crop,[cv2.IMWRITE_JPEG_QUALITY,97])
        if not ok:
            raise ValueError("Could not encode bounce review frame")
        return Response(encoded.tobytes(),media_type="image/jpeg",headers={"Cache-Control":"no-store",
            "X-Source-Frame":str(frame),"X-Crop-Bounds":json.dumps(bounds)})

    @router.post("/{identity}/bounces")
    def save(identity:str,payload:BounceCorrection,line_revision:str|None=None):
        source,meta,rows,events,path,overrides = context(identity)
        if payload.verified_verdict and (payload.play_type != "delivery" or payload.rejected or payload.restore):
            raise ValueError("An independent verdict requires a confirmed bowler delivery")
        if payload.restore and (payload.rejected or not payload.event_id):
            raise ValueError("Select a rejected contact to restore")
        digest = source_key(source)
        x,y = payload.point
        if not np.isfinite([x,y]).all() or not (0<=x<meta["width"] and 0<=y<meta["height"]):
            raise ValueError("Mark a contact point inside the frame")
        if not rows[0]["frame"] <= payload.frame <= rows[-1]["frame"]:
            raise ValueError("Bounce frame must stay inside the analyzed clip")
        if payload.event_id and not any(e["id"]==payload.event_id for e in events):
            raise HTTPException(404,"Bounce not found")
        key = payload.event_id or "manual-"+uuid4().hex[:12]
        overrides[key] = {"frame":payload.frame,"point":[x,y],"frame_interval":[payload.frame,payload.frame],
                          "source_sha256":digest, "updated_at":time.time(),
                          "verified_verdict":payload.verified_verdict,
                          "play_type":payload.play_type,"rejected":payload.rejected,
                          "note":"Rejected as a false bounce by the reviewer." if payload.rejected
                                 else "Frame and contact point selected by the reviewer."}
        # Corrections are saved against the run's original geometry. The
        # requested line is checked again for the temporary decision below.
        if line_revision:
            calibration(identity,line_revision)
        cal = calibration(identity)
        if needs_alignment(cal) and not payload.restore and not payload.rejected:
            # A correction can move the contact into a different camera shot.
            reference = images.reader.read(source, cal.get("reference_frame", 0))
            overrides[key].update(PitchAlignment(reference, cal).measure(
                images.reader.read(source, payload.frame)))
        with lock:
            # Merge at write time so concurrent edits do not discard each other.
            current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            old = current.get(key, {})
            if payload.restore:
                if not old.get("rejected"):
                    raise ValueError("This contact is no longer rejected")
                if old.get("before_rejection"):
                    current[key] = dict(old["before_rejection"], updated_at=time.time())
                elif key.startswith("manual-"):
                    current[key] = overrides[key]
                else:
                    current[key] = dict(restored=True, updated_at=time.time(), source_sha256=digest)
            else:
                if payload.rejected and old and not old.get("rejected") and not old.get("restored"):
                    overrides[key]["before_rejection"] = old
                current[key] = overrides[key]
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(current,indent=2),encoding="utf-8")
            temporary.replace(path)
        _,meta,rows,events,_,_ = context(identity)
        return {**result(identity,meta,rows,events,selected_event_id=key,revision=line_revision),"saved_id":key}

    router.add_event_handler("shutdown",images.reader.close)
    return router
