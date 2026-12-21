"""Bounce candidates and contact markers for recorded ball tracks.

Uses measured detector boxes. A direction change or sudden vertical slowdown
suggests a contact. The decision stage checks the calibrated pitch and play.
"""
from __future__ import annotations

import json
import cv2
import numpy as np
from .tracklet_linking import path_id, primary_path
from .learning import flag_unlikely
from .pitch_alignment import reference_sample, in_source_view
from .visual_flight import visual_turns
from .contact_sequence import missing_turn, score_contact
from .flight_contact import (edge_turn, interrupted_rebound, perspective_turn, reacquired_rebound, replay_turn, short_rebound,
                             spatial_reversal, terminal_reversal, tiny_rebound)


def _fit(points, anchor):
    times = np.array([p[0]-anchor for p in points], dtype=float)
    positions = np.array([[(p[1]["box"][0]+p[1]["box"][2])/2, p[1]["box"][3]] for p in points])
    design = np.column_stack([times,np.ones(len(times))])
    weights = np.sqrt(np.clip([p[1]["confidence"] for p in points],.1,1))
    coefficients = np.linalg.lstsq(design*weights[:,None],positions*weights[:,None],rcond=None)[0]
    error = float(np.sqrt(np.mean((design@coefficients-positions)**2)))
    return coefficients[0], coefficients[1], error


def _sharp_horizontal_reversal(before_x, after_x, diameter, width):
    """A strong flight reversal at the turn is more like a bat deflection."""
    threshold = max(3.0 * width / 1920, .3 * diameter)
    return before_x * after_x < 0 and min(abs(before_x), abs(after_x)) > threshold


def _interrupted_approach(points, identity):
    """Offer a review frame if the shot cuts short an otherwise clear approach."""
    last = points[-6:]
    if len(last) < 6 or last[-1][0] - last[0][0] != 5:
        return None
    if min(o["confidence"] for _, o in last) < .2:
        return None
    boxes = np.array([o["box"] for _, o in last])
    x = (boxes[:, 0] + boxes[:, 2]) / 2
    dx, dy = np.diff(x), np.diff(boxes[:, 3])
    diameter = max(2., boxes[-2, 3] - boxes[-2, 1])
    # One short step is insufficient to confirm a rebound. Only surface it
    # after a rapid sustained descent with continued lateral motion.
    if (min(dy[:-1]) < .6 * diameter or dy[-2] < diameter
            or not 0 <= dy[-1] < .3 * dy[-2]
            or min(dx * np.sign(dx[-1])) < .2 * diameter
            or not .6 < dx[-1]/dx[-2] < 1.5):
        return None
    frame = last[-2][0]
    return dict(track_id=identity, frame=frame, point=[float(x[-2]), float(boxes[-2, 3])],
                frame_interval=[frame, frame+1], contact_frame_float=float(frame),
                contact_uncertainty_px=float(max(diameter, dy[-2])), observed_at_frame=True,
                status="candidate", method="interrupted-approach", score=.35, _rank=.35,
                note="The track ends just after a slowdown. Check whether the ball reached the ground before the shot.")


def _sharper_edge(choices, observations):
    """Resolve equal bases only for opposite streaks on a continuous flight."""
    (_, t, a), (_, u, b) = choices
    first, second = (observations[f].get("edge_evidence") for f in (t, u))
    if not first or not second or u != t+1:
        return None
    dx = b[0]-a[0]
    direction = np.sign(dx)
    if (abs(dx) < max(first["spread"], second["spread"])
            or direction*first["tilt"] < .25 or direction*second["tilt"] > -.25):
        return None
    for i, (sharp, blurred) in enumerate(((first, second), (second, first))):
        if (sharp["spread"] < .8*blurred["spread"]
                and sharp["contrast"] > 1.25*blurred["contrast"]):
            return choices[i]
    return None


def _refine_contact(event, observations):
    """Localize an established turn on the visible ball instead of box padding.

    A fitted crossing can fall between two exposures. Keep the subframe
    estimate when the ball is missing or neither exposure shows the turn.
    """
    if event["method"] not in ("measured-descent-rebound", "edge-turn", "terminal-reversal", "spatial-reversal"):
        return
    instant = event["contact_frame_float"]
    low, high = event["frame_interval"]
    fitted = np.asarray(event["point"])
    choices = []
    for frame in range(max(low, int(np.ceil(instant-.75))), min(high, int(np.floor(instant+.75)))+1):
        item = observations.get(frame)
        if not item or not item.get("visible_edge") or item["confidence"] < .2:
            continue
        edge = np.asarray(item["visible_edge"])
        x1, y1, x2, y2 = item["box"]
        diameter = min(x2-x1, y2-y1)
        if (not (x1 <= edge[0] <= x2 and (y1+y2)/2 < edge[1] <= y2+1)
                or np.linalg.norm(edge-fitted) > max(event["contact_uncertainty_px"], diameter)):
            continue
        if event["method"] in ("measured-descent-rebound", "spatial-reversal"):
            # Compare like with like. A padded neighbouring box is not a
            # measured foreground edge. Never snap across a missing sample.
            neighbours = [observations.get(frame+j) for j in (-1, 1)]
            if not all(neighbours):
                continue
            edges = [o["visible_edge"] for o in neighbours if o.get("visible_edge")]
            if not edges or edge[1] < max(p[1] for p in edges):
                continue
            if any((o["box"][1]+o["box"][3])/2 >= (y1+y2)/2 for o in neighbours if not o.get("visible_edge")):
                continue
        choices.append((edge[1], frame, edge))
    if not choices:
        return
    _, frame, edge = max(choices)
    if len(choices) == 2 and choices[0][0] == choices[1][0]:
        sharper = _sharper_edge(choices, observations)
        if sharper is None:
            edge = (choices[0][2]+choices[1][2])/2
            frame = event["frame"]
        else:
            _, frame, edge = sharper
            event["edge_tiebreak"] = "opposite-streaks"
            # Selecting a clearer exposure cannot remove the uncertainty
            # between the two measured edges, especially near a line.
            displacement = choices[0][2]-choices[1][2]
            distance = float(np.linalg.norm(displacement))
            event["contact_uncertainty_px"] = max(event["contact_uncertainty_px"], distance)
            event["edge_displacement"] = displacement.tolist()
    event["trajectory_point"] = event["point"]
    event["point"] = edge.tolist()
    event["frame"] = frame
    event["observed_at_frame"] = True
    event["point_method"] = "visible-lower-edge"
    # Keep both the trajectory and edge within the uncertainty allowance.
    shift = edge-fitted
    event["contact_uncertainty_px"] = max(event["contact_uncertainty_px"], round(float(np.linalg.norm(shift)), 2))
    if "timing_displacements" in event:
        event["spatial_floor_px"] = max(event["spatial_floor_px"], float(np.linalg.norm(shift)))


def separate_turns(first, second, observations):
    """Require a measured arc between two nearby turns on the same flight."""
    start, end = sorted((first["frame"], second["frame"]))
    if (end-start < 6 or first["method"] != "measured-descent-rebound"
            or second["method"] != "measured-descent-rebound"):
        return False
    # Both endpoints need a measured rise/fall. A gap or tracklet switch
    # could indicate two distinct plays rather than a second bounce.
    samples = [observations.get(i) for i in range(start, end+1)]
    if not all(samples) or len({o["id"] for o in samples}) != 1:
        return False
    boxes = np.asarray([o["box"] for o in samples])
    centers = (boxes[:, :2]+boxes[:, 2:])/2
    diameter = np.median(np.min(boxes[:, 2:]-boxes[:, :2], axis=1))
    steps = np.diff(centers, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    if max(lengths) > 3*max(diameter, np.median(lengths)):
        return False
    y = centers[:, 1]
    return bool(np.all(steps[:2, 1] < 0) and np.all(steps[-2:, 1] > 0)
                and min(y[0], y[-1])-min(y[2:-2]) > .6*diameter)


def find_bounces(rows, fps, width, *, latest_only=False, review_filter=None, history=None):
    """In streaming mode evaluate just the newly completed measurement window."""
    confirmed = {primary_path(r) for r in rows if primary_path(r) is not None}
    hints = {(primary_path(row), row["frame"]-1): row["tiny_turn"] for row in rows if row.get("tiny_turn")}
    tracks = {}
    for row in rows:
        for item in row.get("observations",[]):
            if (item.get("search") != "temporal_yolo" and not item.get("background_locked")
                    and path_id(item) in confirmed
                    and item["confidence"] >= .10):
                tracks.setdefault(path_id(item),{})[row["frame"]] = item
    candidates = []
    views={r["frame"]:r["pitch_view"] for r in (history if history is not None else rows)
           if "pitch_view" in r}
    for identity, observations in tracks.items():
        points = sorted(observations.items())
        first_candidate = len(candidates)
        # Offline linking or backward recovery can prepend earlier samples.
        # Keep the source-frame cue attached to the actual acquisition.
        starts = [len(points)-4] if latest_only and len(points) >= 4 else range(len(points)-3)
        for start in starts:
            if points[start][1].get("streak"):
                event = reacquired_rebound(points[start:start+4], identity, fps,
                                            history if history is not None else rows)
                if event:
                    candidates.append(event)
        # A ball first detected immediately before impact has too few approach
        # samples for the two-line fit below. Surface a low-confidence review
        # candidate when one measured descent is followed by a sustained
        # measured rebound with at most a single missing frame between later
        # detections. It must never support an automatic umpire call.
        if len(points) >= 5 and (not latest_only or len(points) == 5):
            early = points[:5]
            times = [frame for frame, _ in early]
            bottoms = [item["box"][3] for _, item in early]
            centers = [(item["box"][0]+item["box"][2])/2 for _, item in early]
            diameter = max(2, early[1][1]["box"][3]-early[1][1]["box"][1])
            first_gap = times[1]-times[0]
            incoming = (bottoms[1]-bottoms[0])/max(1, first_gap)
            # The first box can grow when a tiny ball comes into focus.
            # A single downward step needs centre motion as well as a lower edge.
            center_y = [(o["box"][1]+o["box"][3])/2 for _, o in early]
            descent = (center_y[1]-center_y[0])/max(1, first_gap)
            rise = (center_y[2]-center_y[4])/max(1, times[4]-times[2])
            outgoing = (bottoms[4]-bottoms[2])/max(1, times[4]-times[2])
            incoming_x = (centers[1]-centers[0])/max(1, first_gap)
            outgoing_x = (centers[4]-centers[2])/max(1, times[4]-times[2])
            minimum = max(.6, width/1920*.8, diameter*.035)
            if (1 <= first_gap <= max(3, round(fps*.12))
                    and max(np.diff(times[2:5])) <= 2
                    and (times[4]-times[0])/fps <= .3
                    and incoming > minimum and outgoing < -minimum
                    and min(descent, rise) > minimum
                    and not _sharp_horizontal_reversal(incoming_x, outgoing_x, diameter, width)
                    and bottoms[1] >= max(bottoms[0],bottoms[2]) + diameter*.12
                    and incoming-outgoing >= max(2*minimum, .5*abs(
                        (centers[1]-centers[0])/first_gap - (centers[4]-centers[2])/(times[4]-times[2])))):
                frame = times[1]
                point = [centers[1], bottoms[1]]
                spread = max(diameter*.5, abs(incoming)*first_gap*.5)
                candidates.append({"track_id":identity,"frame":frame,
                    "contact_frame_float":float(frame),"point":point,
                    "fit_uncertainty_px":round(spread,2),
                    "contact_uncertainty_px":round(max(spread,abs(incoming)*first_gap,diameter),2),
                    "frame_interval":[times[0],times[2]],"status":"candidate",
                    "method":"sparse-measured-turn","score":.45,
                    "observed_at_frame":True,
                    "note":"Only one measured approach step precedes this turn. Inspect the source frames and confirm actual ground contact.",
                    "_rank":.45})
        # Fit velocity either wholly in the calibration view or wholly in the
        # original camera view. Never mix reference and image coordinates.
        recorded=points
        relative=[reference_sample(f,o,views) for f,o in recorded] if views else []
        start = max(3, len(recorded)-4) if latest_only else 3
        for pivot_index in range(start,len(recorded)-3):
            window=slice(pivot_index-3,pivot_index+4)
            stabilized=relative[window]
            compensate=bool(stabilized and all(stabilized) and
                            any(views[f].get("pitch_motion") for f,_ in stabilized))
            points=stabilized if compensate else recorded[window]
            i=3

            def add_turn(turn):
                if compensate:
                    turn=in_source_view(turn,views)
                elif stabilized and not all(stabilized):
                    turn.update(review_only=True,note="Pitch tracking was interrupted during the turn.")
                candidates.append(turn)

            # Check the same seven measured samples for a shorter rebound
            # before a bat or occlusion interrupts the outgoing flight.
            short = short_rebound(points[i-3:i+4], identity, fps)
            if short is not None:
                add_turn(short)
            anchor,item = points[i]
            # The pivot can lie on either side of contact. Sharing it between
            # both fits pulls their intersection toward a noisy detector box.
            before, after = points[i-3:i],points[i+1:i+4]
            span = points[i+3][0]-points[i-3][0]
            steps = np.diff([p[0] for p in points[i-3:i+4]])
            if span/fps > .65 or max(steps) > max(3,round(fps*.12)):
                continue
            diameter = max(2,item["box"][3]-item["box"][1])
            # Repeated slow-motion frames and a changing box height can make
            # the bottom edge jitter even while the ball is stationary.
            # Require real travel on both sides, independent of the pivot.
            travel = max(1.5, diameter * .15)
            if before[-1][1]["box"][3] - before[0][1]["box"][3] < travel:
                continue
            incoming,pre,pre_error = _fit(before,anchor)
            outgoing,post,post_error = _fit(after,anchor)
            minimum = max(.6,width/1920*.8,diameter*.035)
            if incoming[1] <= minimum:
                continue
            # A ball coming toward a low camera may still travel down the
            # image after bouncing. A sudden loss of vertical speed with
            # continuing lateral motion needs a separate calibrated check.
            slowdown = (incoming[1] > max(5*minimum, diameter*.45)
                        and 0 <= outgoing[1] <= .25*incoming[1]
                        and abs(incoming[0]) >= max(2*minimum, diameter*.20)
                        and .5 < outgoing[0]/incoming[0] < 2.25
                        and max(steps) == 1)
            if slowdown and abs(outgoing[0]) >= 1.5 * abs(incoming[0]):
                # Perspective can steadily increase apparent speed toward
                # the camera. A jump at impact still suggests a deflection.
                dx = np.diff([(o["box"][0]+o["box"][2]) / 2
                              for _, o in points[i-3:i+4]]) * np.sign(incoming[0])
                slowdown = (min(dx) > 0 and dx[0] < dx[2] and dx[3] < dx[5]
                            and .75 < dx[3]/dx[2] < 1.3
                            and np.all(dx[1:] <= 1.45 * dx[:-1]))
            if not slowdown and outgoing[1] >= 0 and incoming[1] > max(5*minimum, diameter*.45):
                perspective = perspective_turn(points[i-3:i+4], identity, fps)
                if perspective is not None:
                    add_turn(perspective)
            if not slowdown and (outgoing[1] >= -minimum
                    or after[0][1]["box"][3] - after[-1][1]["box"][3] < travel):
                continue
            if not slowdown:
                # A held exposure plus one distant box gives a steep fit
                # without independent evidence of upward movement.
                boxes = np.asarray([o["box"] for _, o in after])
                centers = (boxes[:, :2]+boxes[:, 2:])/2
                steps_after = np.diff(centers, axis=0)
                if (np.min(np.linalg.norm(steps_after, axis=1)) < max(.8, .12*diameter)
                        and (abs(steps_after[:, 0]).max() > diameter
                             or min(o["confidence"] for _,o in after) < .2)):
                    continue
            if _sharp_horizontal_reversal(incoming[0], outgoing[0], diameter, width):
                continue
            # Select an observed bottommost point, not every point near a turn.
            bottom = item["box"][3]
            if not slowdown and bottom < max(points[i-1][1]["box"][3],points[i+1][1]["box"][3])-diameter*.12:
                continue
            change = incoming-outgoing
            if change[1] < max(2*minimum,.5*abs(change[0])):
                continue
            # The piecewise fit must explain a sharp turn better than a
            # single line. Noise alone should not generate bounce candidates.
            _,_,single_error = _fit(points[i-3:i+4],anchor)
            if single_error < max(1,width/1920*1.5) or single_error < 1.4*max(1,(pre_error+post_error)/2):
                continue
            dt = float(np.dot(change,post-pre)/max(1e-6,np.dot(change,change)))
            if slowdown and abs(dt) > 1:
                continue
            previous,following = points[i-1][0],points[i+1][0]
            # Estimate the spatial contact at fractional time. Rounding time
            # first biases the marker along a fast ball's flight direction.
            contact_frame = float(np.clip(anchor+dt,previous,following))
            if abs(contact_frame-round(contact_frame)) < 1e-6:
                contact_frame = float(round(contact_frame))
            frame = int(round(contact_frame))
            low = min(previous+1,int(np.floor(contact_frame)))
            high = max(following-1,int(np.ceil(contact_frame)))
            dt = contact_frame-anchor
            contact = (pre+incoming*dt+post+outgoing*dt)/2
            # The two fitted flights must meet near the measured pivot.
            # A single spurious low box cannot establish ground contact.
            pivot = np.array([(item["box"][0]+item["box"][2])/2, bottom])
            expected = pre if dt >= 0 else post
            if np.linalg.norm(pivot-expected) > max(diameter, 4., 3*(pre_error+post_error)):
                spatial = spatial_reversal(points[i-3:i+4], identity, fps)
                if spatial:
                    add_turn(spatial)
                continue
            contact[0] = np.clip(contact[0],0,width-1)
            confidence = float(np.mean([p[1]["confidence"] for p in points[i-2:i+3]]))
            score = float(np.clip(.45*min(1,change[1]/max(1,abs(incoming[1])*1.5))+
                .35*min(1,confidence/.6)+.2*max(0,1-(pre_error+post_error)/max(5,diameter)),0,1))
            spread = float(max(1,(pre_error+post_error)/2,np.linalg.norm(pre+incoming*dt-post-outgoing*dt)/2))
            # This measurement was deliberately left out of both fits. Compare
            # it to the estimated trajectory at its own exposure time. A good
            # fit on either side can still miss a blurred contact by many pixels.
            at_pivot = contact - dt * (incoming if dt >= 0 else outgoing)
            pivot_residual = float(np.linalg.norm(pivot - at_pivot))
            # A sharp contact can move many pixels between source frames.
            # Keep the fit residual separate from this timing uncertainty.
            # The interval endpoints are inclusive source-frame indices. For
            # adjacent frames its half-width is 0.5 frame, not a full frame.
            frame_width = max(.5, (high-low)/2)
            timing_spread = float(max(np.linalg.norm(incoming),np.linalg.norm(outgoing))*frame_width)
            if slowdown:
                score = min(score, .5)
            add_turn({"track_id":identity,"frame":frame,"pivot_frame":int(anchor),
                "contact_frame_float":contact_frame,
                "point":contact.tolist(),"fit_uncertainty_px":round(spread,2),
                "pivot_residual_px":round(pivot_residual,2),
                "contact_uncertainty_px":round(max(spread,timing_spread,diameter*.5),2),
                "timing_displacements":(np.stack([incoming,outgoing])*frame_width).tolist(),
                "spatial_floor_px":float(max(spread,diameter*.5)),
                "frame_interval":[int(low),int(high)],"status":"candidate",
                "method":"projected-slowdown" if slowdown else "measured-descent-rebound",
                "score":round(score,3),"observed_at_frame":frame in observations,
                "note":("Sharp slowdown without upward motion. Check ground contact before making a call."
                        if slowdown else "Trajectory suggests ground contact. A deflection can look similar."),
                "_rank":score})
        points=recorded
        # A later impact with the bat or stumps must not hide a prior
        # spatial bend in a replay with repeated exposures.
        if not latest_only and len(points)>=9:
            replay=replay_turn(points,identity,fps)
            if replay and not any(e["frame"]<=replay["frame"]+.18*fps
                                  for e in candidates[first_candidate:]):
                candidates.append(replay)
        point = hints.get((identity, points[-1][0]))
        if point and len(candidates) == first_candidate:
            hint = tiny_rebound(points, identity, fps, point)
            if hint:
                candidates.append(hint)
        # Only a finished trace reveals the end of a path. A truncated
        # approach must never preempt an actual rebound in live tracking.
        if not latest_only and len(candidates) == first_candidate:
            interrupted = (edge_turn(points, identity, width)
                           or terminal_reversal(points, identity)
                           or interrupted_rebound(points, identity, fps)
                           or _interrupted_approach(points, identity))
            if interrupted is not None:
                candidates.append(interrupted)
    if not latest_only:
        # A second rising foreground sample may arrive one frame after
        # the detector lost the ball. Resolve the ID at the actual hit.
        path_ids = {o["id"]: path_id(o) for row in rows for o in row.get("observations", [])}
        for row in rows:
            event = row.get("fast_rebound")
            if not event:
                continue
            identity = path_ids.get(event["track_id"])
            if event.get("gap_fit") and identity in tracks:
                # Keep a clean measured peak. Replace a wide extrapolation
                # only when the local measurements narrow its time interval.
                nearby = [e for e in candidates if e["track_id"] == identity
                          and abs(e["frame"]-event["frame"]) < .18*fps]
                if any(e["frame_interval"][1]-e["frame_interval"][0] <= 2
                       or not (e["frame_interval"][0] <= event["frame"] <= e["frame_interval"][1])
                       for e in nearby):
                    continue
                for e in nearby:
                    candidates.remove(e)
            if (identity in tracks and event["frame"] >= rows[0]["frame"]
                    and not any(e["track_id"] == identity and abs(e["frame"]-event["frame"]) < .18*fps
                                and e["method"] == "measured-descent-rebound" for e in candidates)):
                candidates.append(dict(event, track_id=identity, _rank=event["score"]))
        for event in visual_turns(rows, fps):
            # Keep the established detector fit when it already found this
            # turn, including cases where the raw detector ID changed.
            if event["track_id"] in tracks and not any(
                    abs(e["frame"]-event["frame"]) < .18*fps for e in candidates):
                candidates.append(event)
        # A short dropout can hide the incoming leg. Keep this lower priority
        # than every existing source of contact evidence, even across IDs.
        for row in rows:
            event = row.get("bridge_turn")
            if not event or event["frame"] < rows[0]["frame"]:
                continue
            identity = path_ids.get(event["track_id"])
            if identity in tracks and not any(abs(e["frame"]-event["frame"]) < .18*fps for e in candidates):
                candidates.append(dict(event, track_id=identity, _rank=event["score"]))
        # This score is advisory. Never displace a fitted contact or infer
        # another delivery from later hops on an already identified path.
        occupied = {e["track_id"] for e in candidates}
        for identity, observations in tracks.items():
            if identity in occupied or len(observations) < 6:
                continue
            turn = missing_turn(sorted(observations.items()), identity)
            if turn and not any(abs(e["frame"]-turn["frame"]) < .18*fps for e in candidates):
                candidates.append(turn)
        # A shot can hide the outgoing flight. Never displace a stronger
        # contact or count a second bounce based on a slowdown alone.
        for row in rows:
            hint = row.get("slowdown_hint")
            if not hint:
                continue
            identity = path_ids.get(hint["track_id"])
            if (identity in tracks and not any(e["track_id"] == identity or
                    abs(e["frame"]-hint["frame"]) < .18*fps for e in candidates)):
                candidates.append(dict(hint, track_id=identity, _rank=hint["score"]))
    kept = []
    for event in candidates:
        # Raw lower edges from different camera positions are not comparable.
        if not event.get("camera_compensated"):
            _refine_contact(event, tracks[event["track_id"]])
    # Prefer a visible peak over a neighbouring extrapolation when both
    # fits explain the same turn with comparable residuals.
    for event in sorted(candidates, key=lambda e: e["_rank"]+.05*bool(e.get("point_method")), reverse=True):
        if any(e["track_id"] == event["track_id"] and abs(e["frame"]-event["frame"])/fps < .18
               and not separate_turns(e, event, tracks[event["track_id"]]) for e in kept):
            continue
        kept.append(event)
    events = sorted(kept,key=lambda e:e["frame"])
    for i,event in enumerate(events):
        event.pop("_rank")
        event["id"] = f"bounce-{i+1}"
        if support := score_contact(sorted(tracks[event["track_id"]].items()), event["frame"]):
            event["sequence"] = support
    flag_unlikely(events, review_filter)
    return events


def review_bounds(point, zoom, width, height):
    side = max(48,round(512/zoom))
    w,h = min(width,side),min(height,side)
    left = max(0,min(width-w,round(point[0]-w/2)))
    top = max(0,min(height-h,round(point[1]-h/2)))
    return [left,top,left+w,top+h]


def draw_bounce_marker(image, event, origin=(0,0), label=True):
    if event.get("status") == "rejected":
        return image
    x,y = (round(event["point"][i]-origin[i]) for i in (0,1))
    scale = max(.7,image.shape[1]/1920)
    gap = max(3,round(4*scale))
    arm = max(3,round(5*scale))
    color = (225,95,250) if event["status"]=="candidate" else (85,235,120)
    # Anti-aliased line caps can bleed into the center even with split arms.
    inner=max(2,gap-2)
    left,right=max(0,x-inner+1),min(image.shape[1],x+inner)
    top,bottom=max(0,y-inner+1),min(image.shape[0],y+inner)
    core=image[top:bottom,left:right].copy()
    # Tiny split ticks leave the contact pixel and the ball unobscured.
    for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
        a,b = (x+dx*gap,y+dy*gap),(x+dx*(gap+arm),y+dy*(gap+arm))
        cv2.line(image,a,b,(22,20,30),3,cv2.LINE_AA)
        cv2.line(image,a,b,color,1,cv2.LINE_AA)
    image[top:bottom,left:right]=core
    if label:
        text = "BOUNCE?" if event["status"]=="candidate" else "BOUNCE"
        if "frame" in event:
            text += f"  F{event['frame']}"
        tx = max(4,min(image.shape[1]-180,x+gap+arm+8));ty=max(24,min(image.shape[0]-12,y+25))
        cv2.putText(image,text,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,.6*scale,(15,15,20),4,cv2.LINE_AA)
        cv2.putText(image,text,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,.6*scale,color,1,cv2.LINE_AA)
    return image


def decorate_events(events, rows, fps, width, height, overrides=None):
    result = {e["id"]:dict(e) for e in events}
    for identity,override in (overrides or {}).items():
        if override.get("restored"):
            continue
        result[identity] = {**result.get(identity,{}),**override,"id":identity,
                            "status":"rejected" if override.get("rejected") else "reviewed",
                            "method":"manual-review"}
    if not rows:
        return []
    start,end = rows[0]["frame"],rows[-1]["frame"]
    decorated = []
    for event in result.values():
        if not start <= event["frame"] <= end:
            continue
        event["point"] = [float(np.clip(event["point"][0],0,width-1)),float(np.clip(event["point"][1],0,height-1))]
        event.update(source_time_s=event["frame"]/fps,clip_time_s=(event["frame"]-start)/fps,
                     clip_frame=event["frame"]-start)
        decorated.append(event)
    return sorted(decorated,key=lambda e:e["frame"])


def overrides_path(trace_path):
    return trace_path.with_name(trace_path.name.replace(".tracks.jsonl",".bounce_overrides.json"))


def bounce_events_for_trace(trace_path,rows,fps,width,height,saved_events=None,review_filter=None):
    path = overrides_path(trace_path)
    overrides = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    events = find_bounces(rows,fps,width,review_filter=review_filter) if saved_events is None else saved_events
    return decorate_events(events,rows,fps,width,height,overrides)
