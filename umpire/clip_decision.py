"""First-bounce decisions for a user-selected, calibrated tracking clip.

Detector turns are candidates. Only a saved human correction is a reviewed
contact; automatic outcomes remain provisional even when geometry is clear.
"""
from __future__ import annotations

import math

import numpy as np

from .bounce import BounceEvent, classify_contact
from .bounce_review import separate_turns
from .contact_prediction import add_prediction, estimate_first_contact
from .midline import MiddleLineCalibration
from .pitch_alignment import contact_geometry, observations_at_contact


def _review(reason: str, event=None) -> dict:
    result = {"outcome": "REVIEW", "outcome_label": "REVIEW NEEDED", "status": "unresolved",
              "reason": reason, "bounce": event, "rule": "underarm_turf_first_bounce"}
    if event is not None:
        result.update(event_id=event["id"], source_frame=event["frame"],
                      contact_uncertainty_px=event.get("contact_uncertainty_px"))
    return result


def _observed_ball(rows, event):
    """Find the measured box nearest contact on this candidate's path."""
    identity = event.get("track_id")
    nearby = []
    for row in rows:
        if abs(row["frame"] - event["frame"]) > 2:
            continue
        for item in row.get("observations", []):
            if identity is not None and item.get("path_id", item.get("id")) != identity:
                continue
            if identity is None and item.get("id") != row.get("primary_id"):
                continue
            nearby.append((abs(row["frame"] - event["frame"]), item))
    return min(nearby, key=lambda pair: pair[0])[1] if nearby else None


def _turn_samples(rows, identity, frame):
    samples = {}
    if identity is None:
        return samples
    for row in rows:
        offset = row["frame"] - frame
        if abs(offset) <= 3:
            for item in row.get("observations", []):
                if (item.get("path_id", item.get("id")) == identity
                        and item.get("confidence", 0) >= .10):
                    samples[offset] = item
    return samples


def _possible_deflection(event, rows):
    """A bat can send the ball on faster without reversing its direction."""
    # Measure either side of the estimated contact, excluding contact itself.
    # A missed box can put the fit pivot one frame into the outgoing flight.
    samples = _turn_samples(rows, event.get("track_id"), event["frame"])
    offsets = (-3, -2, -1, 1, 2, 3)
    if not all(i in samples for i in offsets):
        return False
    boxes = np.asarray([samples[i]["box"] for i in offsets], dtype=float)
    diameter = np.median(np.min(boxes[:, 2:] - boxes[:, :2], axis=1))
    x = (boxes[:, 0] + boxes[:, 2]) / 2
    incoming = (x[2] - x[0]) / 2
    outgoing = np.diff(x[3:])
    # Require sustained acceleration above box jitter. Perspective and spin
    # can also cause this, so keep the candidate available for human review.
    return (abs(outgoing.mean()) > 1.6 * abs(incoming)
            and abs(outgoing.mean()) - abs(incoming) > max(2., .4 * diameter)
            and np.all(outgoing * np.sign(incoming) > abs(incoming)))


def _perspective_rebound(cal, event, rows):
    """Check a slowdown against the projected ground path near the contact.

    For an upright oblique camera, a ball coming closer can move down the
    image even while rising. Measure the turn perpendicular to the projected
    pitch direction. Never map airborne samples to ground coordinates.
    """
    axis = cal.pitch_direction_at(event["point"])
    if axis is None or axis[1] <= .10 or abs(axis[0]) < .20:
        return False  # Looking straight along the flight makes height ambiguous.
    normal = np.array([-axis[1], axis[0]]) * np.sign(axis[0])
    pivot = event.get("pivot_frame", event["frame"])
    samples = _turn_samples(rows, event.get("track_id"), pivot)
    if len(samples) != 7:
        return False
    items = [samples[i] for i in range(-3, 4)]
    confidence = [o.get("confidence", 0) for o in items]
    if min(confidence) < .10 or np.median(confidence) < .25:
        return False
    boxes = np.asarray([o["box"] for o in items], dtype=float)
    sizes = np.min(boxes[:, 2:] - boxes[:, :2], axis=1)
    if min(sizes) < 2 or max(sizes) > 2.5 * min(sizes):
        return False
    diameter = float(np.median(sizes))
    points = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]))
    # Require uninterrupted forward travel, including across the turn.
    steps = np.diff(points[:, 0]) * np.sign(axis[0])
    if min(steps) <= max(1., diameter * .1) or max(steps) > 3 * min(steps):
        return False
    relative = (points - event["point"]) @ normal
    # Both sides must independently converge on ground then move away.
    # No single low detector box, freeze or speed change suffices.
    floor = max(2., .20 * diameter, 1.5 * event.get("fit_uncertainty_px", 0.))
    return bool(np.all(np.diff(relative[:3]) > 0) and np.all(np.diff(relative[-3:]) < 0)
                and relative[2] - relative[0] > floor and relative[4] - relative[6] > floor
                and max(relative[0], relative[6]) < -floor
                and abs(relative[3]) <= diameter * .65
                and relative[3] >= max(relative[2], relative[4]) - diameter * .15)


def _outside_play(cal, event):
    """Exclude only contacts clearly beyond a pitch end, never a wide bounce."""
    if event.get("play_type") == "fielding":
        return True
    if event.get("play_type") == "delivery" or event.get("track_id") is None:
        return False
    point = event.get("point")
    if not isinstance(point, list) or len(point) != 2 or not np.isfinite(point).all():
        return False
    ground = cal.normalized_ground_contact(point)
    if ground is None or 0 <= ground[1] <= 1:
        return False
    # A contact close to an end could still be in play within the fit error.
    side = "bowler" if ground[1] < 0 else "batsman"
    corners = [np.asarray(p) for p in cal.pitch if cal.side_of(p) == side]
    if len(corners) != 2:
        return False
    edge = corners[1] - corners[0]
    normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
    distance = abs(float((point - corners[0]) @ normal))
    return distance > cal.band_px + float(event.get("contact_uncertainty_px") or 0)


def _delivery_evidence(cal: MiddleLineCalibration, event: dict, rows: list[dict]) -> bool:
    """Require a measured bowler-side departure before an automatic umpire call.

    A later return throw can have a perfectly convincing bounce. Its contact
    geometry alone does not make it a delivery.
    """
    if cal.release_point is None or cal.batsman_point is None or event.get("track_id") is None:
        return False
    release = np.asarray(cal.release_point, dtype=float)
    toward = np.asarray(cal.batsman_point, dtype=float) - release
    length = float(np.linalg.norm(toward))
    if length < 20:
        return False
    axis = toward / length
    # The sidelines extend past the ends mathematically. A warm-up throw
    # bouncing behind either end must not be treated as a delivery.
    ground = None
    if event.get("point") is not None:
        ground = cal.normalized_ground_contact(event["point"])
        if ground is None or not 0 <= ground[1] <= 1:
            return False
    bowler_corners = [np.asarray(corner, dtype=float) for corner in cal.pitch
                      if cal.side_of(corner) == "bowler"]
    end_width = (float(np.linalg.norm(bowler_corners[0] - bowler_corners[1]))
                 if len(bowler_corners) == 2 else 0.0)
    # A fast or small ball may first become measurable after leaving the hand,
    # while still airborne above the bowler end. Keep this broad enough for
    # that start, then require sustained progress toward the batter below.
    release_radius = max(35.0, 1.25 * end_width, .40 * length)
    prior_id = event.get("approach_id") if event.get("method") == "reacquired-rebound" else None
    positions = []
    for row in rows:
        if row["frame"] > event["frame"]:
            break
        expected = prior_id if prior_id is not None and row["frame"] < event["frame"] else event["track_id"]
        for item in row.get("observations", []):
            if item.get("path_id", item.get("id")) != expected:
                continue
            box = item["box"]
            positions.append((row["frame"], np.array([(box[0]+box[2])/2, (box[1]+box[3])/2])))
    if event.get("method") in ("motion-supported-rebound","interrupted-approach"):
        # Use only actual foreground measurements for missing approach
        # frames. Existing detector observations take precedence.
        approach = {f: np.array([x, y]) for f, x, y, _, _ in event.get("motion_samples", [])
                    if f <= event["frame"]}
        approach.update(positions)
        positions = sorted(approach.items())
    if len(positions) < 4:
        return False
    # A struck ball can cross the midfield line, climb high above it and
    # descend again with the original track ID. A second descent cannot
    # borrow the original release, even if it keeps moving down the field.
    if len(positions) >= 9:
        normal = cal.line[:2] * (1 if cal.bowler_is_positive else -1)
        signed = (np.array([p for _, p in positions])-cal.p1) @ normal
        margin = max(2*cal.band_px, .075*length)
        crossed = np.flatnonzero(signed < -margin)
        if len(crossed) and np.count_nonzero(signed[crossed[0]+1:-2] > margin) >= 3:
            return False
        # A low toss beside the stumps can bounce several times. Test the
        # first approach even when the candidate is a later hop. Require a
        # measured rise to distinguish this from a single longer descent.
        if ground is not None and ground[1] < .5 and end_width > 0:
            near_end = (release-cal.p1) @ normal
            # Perspective shifts successive hops farther into the pitch.
            # Any point past the release plane can be the earlier low,
            # even if its image is no longer next to the stumps.
            low = signed <= near_end + .08*end_width
            for i in np.flatnonzero(low)[::-1]:
                if i < 8:
                    break
                if (np.linalg.norm(positions[i][1]-positions[0][1]) >= .55*end_width
                        or np.ptp(signed[:i+1]) >= .4*end_width):
                    continue
                if i == len(positions)-1 and ground[1] < .15:
                    return False
                if np.count_nonzero(signed[i+1:-2] > signed[i] + .08*end_width) >= 3:
                    return False
    # A tracker can retain the same identity through a shot and a return.
    # Net progress since release then hides motion back toward the bowler.
    # Check the final measured approach independently of the earlier flight.
    recent = np.array([p for _, p in positions[-5:]])
    advances = np.diff(recent, axis=0) @ axis
    if np.count_nonzero(advances < 0) >= 3 and advances.sum() < -max(6., .025 * length):
        return False
    early = positions[:min(4, len(positions))]
    departures = [p for _, p in early if np.linalg.norm(p-release) <= release_radius
                  and cal.side_of(p) == "bowler"]
    if not departures:
        # In side views the bowler can stand well behind the painted mat.
        # Require a continuous approach through the release region rather
        # than discarding a longer, earlier acquisition of the same flight.
        approach = np.array([float((p-release) @ axis) for _, p in positions])
        if len(positions) < 7 or approach[0] >= 0 or approach[-1] <= 0:
            return False
        reversals = np.flatnonzero(np.diff(approach) < -max(3., length*.01))
        if reversals.size:
            # A hand can carry the ball backwards during a run-up. Only trim
            # that prefix if the entire reversal was behind the bowler and
            # the subsequent measured flight clearly crossed the release.
            start = int(np.argmin(approach))
            forward = approach[start:]
            if (start <= reversals[-1] or np.max(approach[:start+1]) >= 0 or len(forward) < 10
                    or forward[0] > -.1*length or forward[-1] < .1*length
                    or np.count_nonzero(forward < 0) < 3 or np.count_nonzero(forward > 0) < 3
                    or np.any(np.diff(forward) <= 0)
                    or np.max(np.diff([t for t, _ in positions[start:]])) > 3
                    or np.max(np.diff(forward)) > .15*length):
                return False
            positions = positions[start:]
        departures = [p for _, p in positions if np.linalg.norm(p-release) <= release_radius
                      and cal.side_of(p) == "bowler"]
        if not departures:
            return False
    start = departures[0]
    progress = [float((p-start) @ axis) for _, p in positions]
    return (max(progress) >= max(12.0, .06 * length)
            and progress[-1] >= max(8.0, .04 * length))


def play_segment(cal, event, rows, fps):
    """Separate the incoming delivery from a subsequent shot or fielding return.

    The pitch axis is in image space. Only the contact itself can be mapped
    to the ground plane. The track ID alone does not identify a delivery.
    """
    if event.get("play_type") == "fielding":
        return {"phase": "fielding_return"}
    if event.get("play_type") == "delivery":
        return {"phase": "delivery"}
    if not cal.release_point or not cal.batsman_point or event.get("track_id") is None:
        return {"phase": "unknown"}
    rows=observations_at_contact(rows,event)
    f = event["frame"]
    axis = np.subtract(cal.batsman_point, cal.release_point)
    length = np.linalg.norm(axis)
    if length < 20:
        return {"phase": "unknown"}
    axis = axis / length
    points = []
    for row in rows:
        frame = row["frame"]
        if not f-2*fps <= frame <= f+.4*fps:
            continue
        for o in row.get("observations", []):
            if o.get("path_id", o["id"]) == event["track_id"]:
                l,t,r,b = o["box"]
                points.append((frame, np.array([(l+r)/2, (t+b)/2]), min(r-l,b-t)))
                break
    before = [p for p in points if p[0] <= f]
    segment = {"phase": "unknown", "contact_frame": f}
    if len(before) >= 4:
        segment["start_frame"] = before[0][0]
        last = before[-5:]
        progress = np.diff([p for _,p,_ in last], axis=0) @ axis
        if (np.count_nonzero(progress < 0) >= 3 and progress.sum() < -max(.035*length,6)
                and last[-1][0]-last[0][0] <= max(6, .25*fps)):
            return dict(segment,phase="fielding_return")
    if _outside_play(cal,event):
        return dict(segment,phase="outside_play")
    if not _delivery_evidence(cal,event,rows):
        return segment
    segment["phase"] = "delivery"
    if _possible_deflection(event,rows):
        return dict(segment,phase="possible_shot",shot_frame=f)
    # A sudden acceleration back toward the bowler near the batter can
    # follow a real bounce. Only veto the contact if the impulse starts there.
    for i in range(2,len(points)-2):
        k, p, size = points[i]
        if k < f or k > f+.3*fps or (p-cal.release_point) @ axis < .5*length:
            continue
        if points[i+2][0]-points[i-2][0] != 4:
            continue
        incoming = (p-points[i-2][1])/2
        away = np.diff([p,points[i+1][1],points[i+2][1]],axis=0)
        speedup = np.linalg.norm(away.mean(axis=0))/max(size,np.linalg.norm(incoming))
        if (max(away @ axis) < -max(size*.5, .025*length)
                and speedup > 1.6
                and (np.dot(incoming,away.mean(axis=0)) < 0 or (k > f and speedup > 2.5))):
            segment["shot_frame"] = k
            if k == f:
                segment["phase"] = "possible_shot"
            break
    return segment


def separate_delivery_calls(calibration, events, rows, fps, width, height):
    """Only separate contacts when each belongs to a fresh measured approach."""
    if (len(events) < 2 or not calibration or not calibration.get("verified")
            or not calibration.get("pitch") or calibration.get("image_size") != [width, height]):
        return {}
    if any(e.get("status") != "candidate" for e in events):
        return {}
    # A second bounce on the same flight, or a fragmented track, is not a
    # separate delivery. Require distinct non-overlapping paths, a break
    # between contacts and independent evidence of departure from the bowler.
    # Isolate conflicts locally. A fielding return later in a long recording
    # should not prevent decisions on two earlier independent deliveries.
    cal = MiddleLineCalibration.from_dict(calibration)
    events = _first_contacts(cal, events, rows, fps)
    owners, conflicts = {}, set()
    paths = {e["id"]: [] for e in events}
    for event in events:
        identities = [event.get("track_id")]
        if event.get("method") == "reacquired-rebound":
            identities.append(event.get("approach_id"))
        for identity in identities:
            if identity is None:
                conflicts.add(event["id"])
            elif identity in owners:
                conflicts.update([event["id"], owners[identity]])
            else:
                owners[identity] = event["id"]
    for row in rows:
        present = set()
        for item in row.get("observations", []):
            identity = owners.get(item.get("path_id", item.get("id")))
            if identity is not None:
                present.add(identity)
        for identity in present:
            paths[identity].append(row)
    ordered = sorted(events, key=lambda e: e["frame"])
    if cal.tournament_rule:
        # Exclude clearly unrelated turns before testing for overlapping
        # approaches. Retain ambiguous paths as conflicts.
        ordered = [e for e in ordered if play_segment(contact_geometry(cal,e),e,paths[e["id"]],fps)["phase"]
                   not in ("fielding_return","outside_play","possible_shot")]
    for a, b in zip(ordered, ordered[1:]):
        if b["frame"]-a["frame"] < fps:
            conflicts.update([a["id"], b["id"]])
    spans = []
    for e in ordered:
        path = paths[e["id"]]
        if path:
            evidence = e.get("evidence_frames") or [e["frame"]]
            spans.append((min(path[0]["frame"], min(evidence)),
                          max(path[-1]["frame"], max(evidence)), e["id"]))
    previous = None
    for start, end, key in sorted(spans):
        if previous and start <= previous[0]:
            conflicts.update([previous[1], key])
        if not previous or end > previous[0]:
            previous = (end, key)
    eligible = [e for e in ordered if e["id"] not in conflicts and e.get("play_type") != "fielding"
                and paths[e["id"]] and _delivery_evidence(contact_geometry(cal,e), e, paths[e["id"]])]
    # One independent delivery plus a return throw is still one delivery.
    # Leave the choice open if there are overlapping or fragmented tracks.
    if len(eligible) == 1 and (conflicts or eligible[0].get("likely_false")):
        return {}
    return {e["id"]: decide_clip_bounce(calibration, [e], paths[e["id"]], fps, width, height)
            for e in eligible}


def _first_contacts(cal, events, rows, fps):
    """Exclude later turns on a continuously tracked recovery, keeping IDs for review."""
    if not cal.tournament_rule and not any(e.get("gap_fit") for e in events):
        return events
    first = {}
    kept = []
    for event in sorted(events, key=lambda e: e["frame"]):
        key = event.get("track_id")
        prior = first.get(key)
        if prior and prior["frame"] < event["frame"]:
            if not prior.get("gap_fit"):
                measured = {r["frame"]: o for r in rows if prior["frame"] <= r["frame"] <= event["frame"]
                            for o in r.get("observations", []) if o.get("path_id", o["id"]) == key}
                if separate_turns(prior, event, measured):
                    continue
                kept.append(event)
                continue
            times = [prior["frame"], *prior.get("evidence_frames", []), event["frame"]]
            times.extend(r["frame"] for r in rows if prior["frame"] < r["frame"] < event["frame"]
                         and any(o.get("path_id", o.get("id")) == key for o in r["observations"]))
            times = sorted(t for t in times if prior["frame"] <= t <= event["frame"])
            if max(np.diff(times)) <= max(3, round(.15*fps)):
                continue
        measured_turn = cal.tournament_rule and event.get("method") == "measured-descent-rebound"
        if (key is not None and (event.get("gap_fit") or measured_turn) and not event.get("likely_false")
                and event.get("status") == "candidate" and event.get("play_type") != "fielding"
                and _delivery_evidence(contact_geometry(cal,event), event, rows)):
            first[key] = event
        kept.append(event)
    return kept


def _first_in_flight(cal, events, rows, fps):
    """Use chronology only for successive measured bounces on one delivery."""
    ordered = sorted(events, key=lambda e: e["frame"])
    first = ordered[0]
    identity = first.get("track_id")
    if (identity is None or any(e.get("track_id") != identity for e in ordered)
            or ordered[-1]["frame"]-first["frame"] > fps
              or not _delivery_evidence(contact_geometry(cal,first), first, observations_at_contact(rows,first))):
        return None
    samples = {r["frame"]: item for r in rows for item in r.get("observations", [])
               if item.get("path_id", item.get("id")) == identity}
    if all(separate_turns(a, b, samples) for a, b in zip(ordered, ordered[1:])):
        return first
    return None


def _slowdown_estimate(cal, event, rows, fps):
    """Predict a side only for a supported slowdown clear of the boundaries."""
    if (not cal.venue_line_confirmed or event.get("status") != "candidate"
            or event.get("likely_false") or event.get("method") != "interrupted-approach"):
        return None
    anchors = event.get("detector_anchors") or []
    motion = event.get("motion_samples") or []
    frame = event["frame"]
    if (len(anchors) < 5 or len(motion) != 1 or motion[0][0] != frame-1
            or event.get("frame_interval") != [frame-1,frame]
            or not _delivery_evidence(cal, event, rows)):
        return None
    samples = _turn_samples(rows, event.get("track_id"), frame)
    if not all(k in samples for k in (-3,-2,0,1)):
        return None
    point = np.asarray(event["point"], dtype=float)
    uncertainty = float(event.get("contact_uncertainty_px") or 0)
    if not np.isfinite(uncertainty) or uncertainty <= 0:
        return None
    # Do not let the fitted point contradict the two observed lower edges.
    x,y,_,height = motion[0][1:]
    box = samples[0]["box"]
    bases = np.array([[x,y+height/2],[(box[0]+box[2])/2,box[3]]])
    uncertainty = max(uncertainty, float(np.linalg.norm(bases-point,axis=1).max()))
    uncertainty += (event.get("pitch_motion") or {}).get("error_px",0)
    bounce = BounceEvent(frame=frame, time_s=frame/fps, point=point, uncertainty_px=uncertainty,
                         radius_px=0, score=event["score"], evidence_type="candidate_contact")
    call = classify_contact(cal,bounce)
    if (call.outcome not in ("LEGAL","NO_BALL") or call.evidence_level != "clear"
            or call.details.get("pitch_status") != "inside"):
        return None
    side = "bowler" if call.outcome=="NO_BALL" else "batter"
    return dict(outcome=call.outcome, outcome_label=call.label, basis="measured_slowdown",
                review_required=True,
                reason=f"The estimated contact is {abs(cal.signed_bowler_px(point)):.0f} px on the {side} side of your line. Confirm ground contact before the shot.")


def decide_clip_bounce(calibration: dict | None, events: list[dict], rows: list[dict],
                       fps: float, width: int, height: int,
                       selected_event_id: str | None = None,
                       play_type_override: str | None = None) -> dict:
    """Classify one selected delivery while retaining timing and location limits."""
    if not calibration or not calibration.get("verified") or not calibration.get("pitch"):
        available = [e for e in events if e.get("status") != "rejected"
                     and (selected_event_id is None or e["id"] == selected_event_id)]
        if not available:
            return _review("No bounce candidate was found for the selection. Check the source frames.")
        candidate = next((e for e in available if e.get("status") == "reviewed"), None)
        if candidate is None:
            candidate = next((e for e in available if not e.get("likely_false")), available[0])
        # A one-step dip during initial acquisition can be the release.
        # Prefer a fully measured turn on that same path for the preview.
        # All candidates remain visible and no call is made without a pitch.
        if (selected_event_id is None and candidate.get("status") == "candidate"
                and candidate.get("method") == "sparse-measured-turn"):
            candidate = next((e for e in available if e.get("track_id") == candidate.get("track_id")
                              and not e.get("likely_false") and e.get("method") == "measured-descent-rebound"), candidate)
        return {**_review("Verify the pitch and analyze again for a fair or no-ball decision.", candidate),
                "outcome_label": "BOUNCE CANDIDATE" if candidate.get("status") != "reviewed" else "REVIEWED CONTACT",
                "event_id": candidate["id"], "source_frame": candidate["frame"],
                "contact_uncertainty_px": candidate.get("contact_uncertainty_px"),
                "status": "location_only"}
    if calibration.get("image_size") != [width, height]:
        return _review("The calibration image size does not match this recording.")
    cal = MiddleLineCalibration.from_dict(calibration)
    if selected_event_id is not None and any(
            item.get("id") == selected_event_id and item.get("status") == "rejected" for item in events):
        return _review("This contact was rejected as a false bounce. It cannot support a no-ball or fair-delivery call.")
    events = [item for item in events if item.get("status") != "rejected"]
    if not events:
        return _review("No first bounce candidate was found. Inspect the video frame by frame.")
    if selected_event_id is not None:
        event = next((item for item in events if item.get("id") == selected_event_id), None)
        if event is None:
            return _review("The selected bounce is no longer in this tracking result. Select another contact.")
        event = dict(event)
        if play_type_override is not None:
            event["play_type"] = play_type_override
        if (event.get("status") == "candidate" and event.get("play_type") != "fielding"
                and not any(e["id"] == selected_event_id for e in _first_contacts(cal, events, rows, fps))):
            return _review("An earlier turn on this flight is the first bounce candidate. Check that contact.", event)
    else:
        selected = [item for item in events if item.get("status") == "reviewed"]
        if not selected and len(events) > 1:
            # Ignore clearly out-of-play turns, e.g. a return before release.
            # Never choose by score between two possible deliveries.
            eligible = [e for e in _first_contacts(cal, events, rows, fps)
                        if not _outside_play(contact_geometry(cal,e), e)]
            if len(eligible) == 1:
                selected = eligible
            elif len(eligible) > 1:
                first = _first_in_flight(cal, eligible, rows, fps)
                if first:
                    selected = [first]
        if len(selected) > 1 or (not selected and len(events) != 1):
            return _review("Several contact candidates were found. Select the first real bounce in Bounce review.")
        event = selected[0] if selected else events[0]
    if event.get("play_type") == "fielding":
        decision = _review("This contact was marked as a fielding throw. It is not a delivery, so no no-ball or fair call applies.", event)
        decision.update(outcome_label="FIELDING PLAY", status="excluded")
        return decision
    adjusted = contact_geometry(cal, event)
    if event.get("alignment") not in (None,"aligned") and adjusted is cal:
        return {**_review("Camera alignment could not be confirmed. Check the four pitch corners for this view.",event),
                "decision_boundary":"alignment"}
    registration_error = event["pitch_motion"]["error_px"] if adjusted is not cal else 0
    cal = adjusted
    if not event.get("motion_samples") and event.get("track_id") is not None:
        rows=observations_at_contact(rows,event)
    if event.get("likely_false") and event.get("status") != "reviewed":
        return {**_review("Similar turns were rejected during review. Check this contact.", event),
                "unverified_play": True}
    point = event.get("point")
    if not isinstance(point, list) or len(point) != 2 or not np.isfinite(point).all():
        return _review("The contact point could not be located in the source frame.", event)
    if event.get("play_type") != "delivery" and not _delivery_evidence(cal, event, rows):
        if event.get("method") == "tiny-rebound" and _outside_play(cal, event):
            return {**_review("The possible contact is beyond a calibrated pitch end. Verify the pitch at the time of the delivery.", event),
                    "unverified_play": True}
        return {**_review("Check the bowler release, flight toward the batter and contact between pitch ends. A fielder throw cannot be judged as a delivery.", event),
                "unverified_play": True}
    reviewed = event.get("status") == "reviewed"
    if cal.tournament_rule and not reviewed:
        phase = play_segment(cal,event,rows,fps)["phase"]
        if phase in ("fielding_return","possible_shot"):
            return {**_review("Check for a bat strike or a return toward the bowler.", event),
                    "unverified_play": True, "phase": phase}

    def uncertain_contact(reason):
        result = _review(reason, event)
        estimate = estimate_first_contact(cal, event)
        if estimate:
            result["prediction"] = estimate
        return result

    if not reviewed and event.get("review_only"):
        if event.get("method") == "interrupted-approach":
            result = _review(event["note"], event)
            estimate = _slowdown_estimate(cal, event, rows, fps)
            if estimate:
                result["prediction"] = estimate
            return result
        return uncertain_contact(event["note"])
    if not reviewed and event.get("temporal_approach"):
        return uncertain_contact("Motion supports a weak incoming track. Check the first contact after the tracking gap.")
    if not reviewed and event.get("method") == "visual-reversal":
        return uncertain_contact(event["note"])
    if not reviewed and event.get("method") == "visual-slowdown":
        axis = cal.pitch_direction_at(point)
        if axis is None or axis[1] < .55 or not _delivery_evidence(cal, event, rows):
            return _review("The slowdown needs a verified approach toward this camera.", event)
    if not reviewed and event.get("method") == "tiny-rebound":
        return _review("Only a small foreground spot shows the rebound. Check ground contact before making a call.", event)
    if not reviewed and event.get("method") == "perspective-turn":
        return uncertain_contact("The visible ball changed slope. Check ground contact.")
    if not reviewed and event.get("method") == "spatial-reversal":
        return uncertain_contact("Uneven movement limits the accuracy of the estimated bounce time.")
    if not reviewed and event.get("method") == "interrupted-rebound":
        return uncertain_contact("Only one rising measurement follows the approach. Ground contact remains uncertain.")
    if not reviewed and event.get("method") == "replay-turn":
        return uncertain_contact("Repeated frames affect timing. Inspect the change in slope before confirming a bounce.")
    if not reviewed and event.get("method") == "terminal-reversal":
        return uncertain_contact("Only two rising positions were measured. Check the source for ground contact.")
    if not reviewed and event.get("method") == "edge-turn":
        return uncertain_contact("The rebound is cut off at the image edge. Check the last visible ball positions.")
    if not reviewed and event.get("method") == "short-rebound":
        direction = cal.pitch_direction_at(point)
        if direction is None or direction[1] < .45:
            return uncertain_contact("A short turn is visible. Check the approach toward the camera.")
    if not reviewed and event.get("method") == "interrupted-approach":
        return _review("The track ends before a rebound can be confirmed. Check for ground contact before the shot.", event)
    interval = event.get("frame_interval") or [event["frame"], event["frame"]]
    projected = not reviewed and event.get("method") == "projected-slowdown"
    if projected and (event.get("score", 0) < .45 or not _perspective_rebound(cal, event, rows)):
        return _review("The ball slowed, but a rebound relative to the pitch is unclear. Check the source frames.", event)
    if not reviewed and (interval[1] - interval[0] > 2 or (not projected and event.get("score", 0) < .55)):
        return uncertain_contact("Bounce timing or trajectory is too uncertain. Review the exact source frames.")
    # Projected turns already require continuous travel through the pivot.
    # For a vertical reversal also check acceleration around the fitted time.
    if not reviewed and not projected and _possible_deflection(event, rows):
        return _review("Possible bat deflection. The ball sped up sideways at the turn. Check for ground contact before the shot.", event)
    measured = _observed_ball(rows, event)
    diameter = max(measured["box"][2]-measured["box"][0],
                   measured["box"][3]-measured["box"][1]) if measured else 6.0
    fit_spread = float(event.get("fit_uncertainty_px") or 0)
    if not math.isfinite(fit_spread) or fit_spread < 0:
        return _review("The bounce fit has invalid uncertainty.", event)
    # The ball's visible extent and a manual-click floor prevent pixel-perfect
    # claims. An automatic turn also carries half a frame of timing ambiguity.
    uncertainty = max(3.0, diameter * .5, fit_spread)
    spatial_floor = timing = None
    excess = 0.
    if not reviewed:
        # Only motion across a boundary can change which side the ball is on.
        # Preserve the box and fit error in every direction. Old traces without
        # velocity information retain the full radial timing allowance.
        if event.get("timing_displacements") is not None:
            timing = np.asarray(event["timing_displacements"], dtype=float)
            if timing.shape != (2, 2) or not np.isfinite(timing).all():
                return _review("Invalid contact motion. Inspect the source frames.", event)
            if event.get("edge_displacement") is not None:
                # Two equally low exposures may be far apart along a line
                # but close across it. Bound both the middle and sidelines.
                edge = np.asarray(event["edge_displacement"], dtype=float)
                if edge.shape != (2,) or not np.isfinite(edge).all():
                    return _review("Invalid contact edges. Inspect the source frames.", event)
                timing = np.vstack([timing, edge])
            spatial_floor = max(uncertainty, float(event.get("spatial_floor_px", 0)))
        uncertainty = max(uncertainty, float(event.get("contact_uncertainty_px") or 0))
        # Cover disagreement with the withheld measurement beyond the fit
        # error already included in the spatial and timing bounds.
        excess = max(0., float(event.get("pivot_residual_px", 0.)) - fit_spread)
        uncertainty += excess
    uncertainty += registration_error
    excess += registration_error
    contact = BounceEvent(frame=event["frame"], time_s=event["frame"]/fps,
                          point=np.asarray(point, dtype=float), radius_px=diameter*.5,
                          uncertainty_px=uncertainty, score=float(event.get("score") or 0),
                          spatial_floor_px=spatial_floor, timing_displacements=timing,
                          extra_uncertainty_px=excess,
                          method="pitch-relative-rebound" if projected else event.get("method", "manual-review"),
                          evidence_type="reviewed_contact" if reviewed and not registration_error else "candidate_contact")
    decision = classify_contact(cal, contact).to_dict()
    if projected:
        decision["contact_evidence"] = "The ball descended and rebounded relative to the calibrated pitch while moving toward the batter."
    elif not reviewed and event.get("method") in ("short-rebound", "reacquired-rebound", "visual-slowdown",
                                                 "motion-supported-rebound"):
        decision["contact_evidence"] = event["note"]
    decision.update(status="reviewed" if reviewed else "provisional",
                    event_id=event["id"], source_frame=event["frame"],
                    contact_uncertainty_px=round(uncertainty, 1),
                    rule="underarm_turf_first_bounce")
    if decision["outcome"] == "REVIEW":
        decision["status"] = "unresolved"
    else:
        # This is a geometric clearance score, not a calibrated model
        # probability. A point barely outside its uncertainty band scores low.
        clearance_fraction = 1.0
        if decision.get("decision_boundary") != "pitch":
            clearance_fraction = 1.0 - decision["uncertainty_px"] / max(decision["distance_px"], 1e-6)
        # Fair deliveries must clear both the line and the sideline. Motion
        # along a sideline can leave very little clearance perpendicular to it.
        if decision.get("decision_boundary") == "pitch" or decision["outcome"] == "LEGAL":
            edge = decision.get("limiting_pitch_clearance_px")
            if edge is not None:
                bound = decision["pitch_uncertainty_px"]
                clearance_fraction = min(clearance_fraction, 1.0 - bound / max(abs(edge), 1e-6))
                if not reviewed and abs(edge) - bound <= max(cal.band_px, bound * .5):
                    decision["evidence_level"] = "marginal"
                    decision["reason"] += ". Close to the calibrated sideline"
        clearance_fraction = max(0.0, clearance_fraction)
        decision["confidence_score"] = round(50.0 + 50.0 * clearance_fraction, 1)
        decision["confidence_basis"] = "geometric_clearance_not_model_probability"
    if not reviewed:
        samples = {}
        if decision["outcome"] == "REVIEW" and event.get("method") == "measured-descent-rebound":
            samples = _turn_samples(rows, event.get("track_id"), event.get("pivot_frame", event["frame"]))
        add_prediction(decision, cal, contact, event, samples)
    if event.get("alignment") == "estimated":
        decision.update(outcome="REVIEW", outcome_label="REVIEW NEEDED", status="unresolved",
                        decision_boundary="alignment", evidence_level="insufficient",
                        reason="The pitch could only be estimated after camera motion. Verify the corners.")
        decision.pop("confidence_score", None)
        decision.pop("confidence_basis", None)
        if decision.get("prediction"):
            decision["prediction"].update(review_required=True, basis="estimated_view")
    if (cal.tournament_rule and decision.get("evidence_level") == "marginal"
            and decision["outcome"] != "REVIEW"):
        decision.update(outcome="REVIEW", outcome_label="REVIEW NEEDED", status="unresolved",
                        reason="Close call at the no-ball line or sideline. Check the original contact frame.")
    return decision
