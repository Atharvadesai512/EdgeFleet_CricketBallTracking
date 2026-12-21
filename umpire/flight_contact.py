"""Short contact windows that end before a conventional rebound fit."""
from __future__ import annotations

import numpy as np

from .midline import MiddleLineCalibration
from .tracklet_linking import path_id, primary_path
from .visual_flight import lost_approaches


def _approach_before_gap(rows, frame, identity, fps, center, diameter, streak, outgoing_x):
    """Find one compatible, previously primary descent ending before the blur."""
    paths, primary, temporal = {}, set(), set()
    for row in rows:
        if not frame-fps <= row["frame"] <= frame+3:
            continue
        primary.add(primary_path(row))
        for item in row["observations"]:
            key = path_id(item)
            if key == identity:
                continue
            if item.get("search") == "temporal_yolo":
                if item.get("motion_score", 0) < .5:
                    continue
                temporal.add(key)
            elif item["confidence"] < .1:
                continue
            paths.setdefault(key, []).append((row["frame"], item["box"]))
    matches = []
    for key, samples in paths.items():
        gap = frame - samples[-1][0]
        if key not in primary or len(samples) < 5 or not 2 <= gap <= .45*fps:
            continue
        times, boxes = zip(*samples[-7:])
        boxes = np.asarray(boxes, dtype=float)
        xy = (boxes[:, :2]+boxes[:, 2:])/2
        old_size = np.median(np.min(boxes[:, 2:]-boxes[:, :2], axis=1))
        if not .5*old_size <= diameter <= 2.6*old_size:
            continue
        descent = xy[-1]-xy[0]
        if (descent[1] < old_size or min(np.diff(xy[:, 1])) < -.35*old_size
                or max(np.diff(times)) > max(2, round(.17*fps))):
            continue
        # The previous trajectory, the streak axis and the departing ball
        # must agree in direction and scale. Reject lateral bat reversals.
        dx, dy = center-xy[-1]
        vx = descent[0]/(times[-1]-times[0])
        if (dy < diameter or dy/gap > 2.5*diameter
                or abs(dx - dy*streak["slope"]) > diameter + .15*dy
                or abs(dx/gap-outgoing_x) > .3*diameter
                or abs(dx/gap-vx) > max(.35*diameter, 1.5*abs(vx))
                or dx*vx < -diameter or dx*outgoing_x < -diameter):
            continue
        matches.append((key, gap, key in temporal))
    # Prefer original detector tracks. A parallel observation of the
    # same ball must never veto an otherwise unambiguous approach.
    regular = [m for m in matches if not m[2]]
    eligible = regular or matches
    return eligible[0] if len(eligible) == 1 else None


def reacquired_rebound(samples, identity, fps, rows):
    """An incoming exposure streak followed by four measured rising boxes."""
    if len(samples) != 4 or samples[-1][0]-samples[0][0] != 3 or 3/fps > .25:
        return None
    frame, first = samples[0]
    streak = first.get("streak")
    if not streak or min(o["confidence"] for _, o in samples) < .25:
        return None
    boxes = np.asarray([o["box"] for _, o in samples], dtype=float)
    size = np.min(boxes[:, 2:]-boxes[:, :2], axis=1)
    diameter = float(np.median(size))
    centers = (boxes[:, :2]+boxes[:, 2:])/2
    steps = np.diff(centers, axis=0)
    incoming = centers[0]-streak["center"]
    vx = float(steps[:, 0].mean())
    if (min(size) < .65*max(size) or incoming[1] < .45*diameter
            or max(steps[:, 1]) >= -.08*diameter or steps[:, 1].sum() > -.75*diameter
            or max(np.diff(boxes[:, 3])) >= 0
            or max(abs(steps[:, 0]-vx)) > .25*diameter
            or abs(incoming[0]-vx) > .35*diameter
            or incoming[0]*vx < -.01*diameter**2):
        return None
    match = _approach_before_gap(rows, frame, identity, fps, centers[0], diameter, streak, vx)
    if not match:
        return None
    prior, gap, recovered = match
    # Never draw an inferred contact in the occluded portion. Use the
    # bottom of the first measured box and allow a full ball of error.
    uncertainty = max(diameter, float(np.linalg.norm(incoming)), streak["height"]*.5)
    strong = not recovered and gap <= .30*fps and min(o["confidence"] for _, o in samples) >= .35
    score = .6 if strong else .4
    return dict(track_id=identity, approach_id=prior, gap_frames=gap, frame=frame,
                temporal_approach=recovered,
                point=[float(centers[0, 0]), float(boxes[0, 3])],
                frame_interval=[frame-1, frame], contact_frame_float=float(frame),
                contact_uncertainty_px=round(uncertainty, 2), observed_at_frame=True,
                status="candidate", method="reacquired-rebound", score=score, _rank=score,
                note="A descending streak after a tracking gap aligns with the earlier flight and four rising ball positions. Check for a bat deflection.")


def tiny_rebound(points, identity, fps, point):
    """A measured descent with a local three-exposure turn can suggest review."""
    if len(points) < 6:
        return None
    times, boxes = zip(*[(f, o["box"]) for f, o in points[-6:]])
    gaps = np.diff(times)
    if not 2 <= max(gaps[-2:]) <= max(2, round(.18*fps)) or times[-1]-times[0] > .5*fps:
        return None
    boxes = np.asarray(boxes)
    centers = (boxes[:, :2]+boxes[:, 2:])/2
    scale = float(min(boxes[-1, 2:]-boxes[-1, :2]))
    speed = np.diff(centers, axis=0)/gaps[:, None]
    if (min(speed[:, 1]) < .25*scale or max(speed[:, 1]) > 3*min(speed[:, 1])
            or abs(speed[-1, 0]-np.median(speed[:-1, 0])) > .75*scale
            or np.linalg.norm(centers[-1]-point) > .75*scale):
        return None
    frame = times[-1]
    return dict(track_id=identity, frame=frame, contact_frame_float=float(frame),
                point=point, frame_interval=[frame-1, frame+1], observed_at_frame=True,
                contact_uncertainty_px=max(scale, float(speed[-1, 1])),
                status="candidate", method="tiny-rebound", score=.35, _rank=.35,
                note="A small moving spot turned near the last measured ball. Only one rising exposure is visible. Check contact and camera alignment.")


def short_rebound(samples, identity, fps):
    """Fit an approaching ball with only two measurements before the shot.

    Projected horizontal travel approximates progress along a straight flight,
    even as motion in pixels per frame grows toward the camera. A break in
    dy/dx is more informative here than a change in vertical speed alone.
    """
    if len(samples) != 7 or samples[-1][0] - samples[0][0] != 6 or 6 / fps > .4:
        return None
    # Cheap rejection before allocating arrays on every live update.
    a, b, c = (o["box"] for _, o in samples[-3:])
    if not (a[3] < b[3] and abs(c[3]-b[3]) < c[3]-c[1]):
        return None
    boxes = np.array([o["box"] for _, o in samples], dtype=float)
    size = boxes[:, 2:] - boxes[:, :2]
    diameter = np.min(size, axis=1)
    scale = float(np.median(diameter[-3:]))
    confidence = [o["confidence"] for _, o in samples]
    if (min(diameter) < 3 or max(diameter) > 3 * min(diameter)
            or min(confidence) < .15 or np.median(confidence) < .25):
        return None
    centers = (boxes[:, 2:] + boxes[:, :2]) / 2
    dx, dy = np.diff(centers, axis=0).T
    lateral = dx * np.sign(dx[-1])
    # The ball keeps moving in one direction. Reject a cut, freeze, abrupt
    # sideways impulse or a shortcut between two different tracked objects.
    if (min(lateral) < max(1., .15 * scale) or min(dy[:4]) < .55 * scale
            or dy[3] < 1.25 * scale or dy[3] < 1.2 * dy[0]
            or not np.all((lateral[1:] > .55*lateral[:-1]) & (lateral[1:] < 1.7*lateral[:-1]))):
        return None
    slope = dy / lateral
    incoming = float(np.median(slope[:4]))
    outgoing = float(slope[-1])
    if (incoming < 1.5 or max(abs(slope[:4]-incoming)) > .45 * incoming
            or not 0 <= outgoing < .28 * incoming
            or not outgoing < slope[4] < incoming):
        return None
    # Independent visual evidence: the elongated descending blur shortens
    # into two compact boxes. A bat streak alone cannot support this fit.
    aspect = size[:, 1] / size[:, 0]
    if (aspect[4] < 1.2 or max(aspect[5:]) > .88 * aspect[4]
            or min(aspect[5:]) < .6 or max(aspect[5:]) > 1.4):
        return None

    # Intersect the incoming and outgoing lines between samples 4 and 5.
    # Use the short box axis as diameter to limit vertical motion-blur bias.
    fraction = float((slope[4] - outgoing) / (incoming - outgoing))
    if not .1 <= fraction <= .9:
        return None
    frame = samples[4][0]
    point = centers[4] + [fraction * dx[4], fraction * lateral[4] * incoming + scale/2]
    residual = (centers[:4, 1] - centers[4, 1]
                + incoming * abs(centers[:4, 0] - centers[4, 0]))
    spread = max(1., float(np.sqrt(np.mean(residual**2))))
    if spread > .6 * scale:
        return None
    # Carry at least half a frame of timing error into each boundary test.
    timing = np.array([[dx[4], lateral[4]*incoming], [dx[-1], dy[-1]]]) * .5
    floor = max(scale * .6, spread)
    uncertainty = max(floor, float(np.linalg.norm(timing, axis=1).max()))
    quality = (.4 * (1 - outgoing/incoming) + .3 * (1 - spread/scale)
               + .3 * min(1., float(np.median(confidence)) / .6))
    return dict(track_id=identity, frame=round(frame+fraction), pivot_frame=frame,
                contact_frame_float=frame+fraction, frame_interval=[frame, frame+1],
                point=point.tolist(), fit_uncertainty_px=round(spread, 2),
                spatial_floor_px=floor, timing_displacements=timing.tolist(),
                contact_uncertainty_px=round(uncertainty, 2), observed_at_frame=True,
                status="candidate", method="short-rebound", score=round(quality, 3), _rank=.49,
                note="The descending ball changed slope and its motion blur shortened before the shot.")


def perspective_turn(samples, identity, fps):
    """Locate a change of slope across short detection gaps in an approaching flight.

    A rising ball coming closer can still move down the image. Use travel
    across the image as the independent variable and intersect the two
    measured edge paths. This evidence alone cannot establish a ruling.
    """
    if len(samples) != 7 or samples[-1][0]-samples[0][0] > .35*fps:
        return None
    if not all(o.get("visible_edge") for _, o in samples):
        return None
    gaps = np.diff([f for f, _ in samples])
    if min(gaps) < 1 or max(gaps) > 2 or sum(gaps) > 9:
        return None
    boxes = np.array([o["box"] for _, o in samples])
    widths, heights = (boxes[:, 2:]-boxes[:, :2]).T
    scale = float(np.median(np.minimum(widths, heights)))
    aspect = heights / np.maximum(1., widths)
    # Require independent shape evidence of an incoming streak becoming
    # compact. Distant jitter, a pan or a freeze cannot supply this.
    if (scale < 4 or max(widths) > 3*min(widths) or min(aspect[:3]) < 1.1
            or max(aspect[4:]) > .85*np.median(aspect[:3]) or min(aspect[4:]) < .5
            or np.median([o["confidence"] for _, o in samples]) < .3):
        return None
    x, y = np.asarray([o["visible_edge"] for _, o in samples], dtype=float).T
    sign = np.sign(x[-1]-x[0])
    along = (x-x[3])*sign
    dx, dy = np.diff(along), np.diff(y)
    speed = dx/gaps
    if (min(speed) < .2*scale or min(dy[:2]/gaps[:2]) < .55*scale
            or min(dy) <= 0 or max(speed) > 4*min(speed)
            or min(speed[1:]/speed[:-1]) < .6 or max(speed[1:]/speed[:-1]) > 1.65):
        return None
    slopes = dy/dx
    if (min(slopes[:2]) < 1.35 or max(slopes[-2:]) > min(slopes[:2])*.3
            or abs(slopes[0]-slopes[1]) > .35*max(slopes[:2])
            or abs(slopes[-2]-slopes[-1]) > .25):
        return None
    incoming = (y[2]-y[0])/(along[2]-along[0])
    outgoing = (y[6]-y[4])/(along[6]-along[4])
    before = y[2]-incoming*along[2]
    after = y[4]-outgoing*along[4]
    offset = (after-before)/(incoming-outgoing)
    if not along[2] < offset < along[4]:
        return None
    expected = before if offset >= 0 else after
    if abs(y[3]-expected) > .5*scale:
        return None
    frames = [f for f, _ in samples]
    instant = float(np.interp(offset, along, frames))
    interval = [int(np.floor(instant)), int(np.ceil(instant))]
    # Open the nearest measured exposure in the review pane, while retaining
    # the fractional crossing and both bounds for the location estimate.
    seen = [f for f in frames if interval[0] <= f <= interval[1]]
    frame = min(seen, key=lambda f: abs(f-instant)) if seen else round(instant)
    uncertainty = max(scale, float(np.hypot(dx[2:4], dy[2:4]).max())/2)
    return dict(track_id=identity, frame=frame, pivot_frame=frames[3],
                contact_frame_float=instant, frame_interval=interval,
                point=[float(x[3]+sign*offset), float(before+incoming*offset)],
                contact_uncertainty_px=uncertainty, observed_at_frame=frame in frames,
                status="candidate", method="perspective-turn", score=.45, _rank=.4,
                note="The visible ball edge changed slope and its blur shortened. Check the contact before ruling.")


def spatial_reversal(samples, identity, fps):
    """A measured turn with irregular time steps, suitable for review only.

    A skipped exposure can double the distance travelled in one frame,
    invalidating a velocity fit. Test slopes against horizontal travel when
    the ball keeps moving across the image and both flights are well sampled.
    """
    times = np.array([f for f, _ in samples])
    if (len(samples) != 7 or times[-1]-times[0] > fps*.4 or max(np.diff(times)) > 2
            or times[4]-times[2] != 2):
        return None
    boxes = np.asarray([o["box"] for _, o in samples], dtype=float)
    sizes = np.min(boxes[:, 2:]-boxes[:, :2], axis=1)
    confidence = [o["confidence"] for _, o in samples]
    if (min(sizes) < 3 or max(sizes) > 2.5*min(sizes)
            or min(confidence) < .15 or np.median(confidence) < .3):
        return None
    x = (boxes[:, 0]+boxes[:, 2])/2
    y = boxes[:, 3]
    dx, dy = np.diff(x)*np.sign(x[-1]-x[0]), np.diff(y)
    diameter = float(np.median(sizes))
    if (min(dx) < .4*diameter or max(dx) > 3.5*min(dx)
            or min(dy[:3]) < .15*diameter or max(dy[3:]) > -.15*diameter):
        return None
    # No isolated low box, lateral reversal, or steep run into a flat line.
    slopes = np.abs(dy/dx).reshape(2, 3)
    median = np.median(slopes, axis=1)
    if (min(median) < .15 or max(median) > 3
            or np.any(np.abs(slopes-median[:, None]) > .5*median[:, None])):
        return None
    frame = int(times[3])
    return dict(track_id=identity, frame=frame, contact_frame_float=float(frame),
                point=[float(x[3]), float(y[3])], frame_interval=[frame-1, frame+1],
                contact_uncertainty_px=max(diameter, float(np.hypot(dx, dy).max())),
                observed_at_frame=True, status="candidate", method="spatial-reversal",
                score=.45, _rank=.4,
                note="The path turned across the image, but irregular motion limits the timing estimate.")


def interrupted_rebound(points, identity, fps):
    """Retain a rapid approach cut off after one rising exposure for review.

    Require three consistent descent steps across the image and horizontal
    follow-through. Reject a lone low spike, a freeze or a sideways strike.
    Only a finished path can use this fallback. It cannot authorize a call.
    """
    if len(points) < 5:
        return None
    samples = points[-5:]
    frames = np.asarray([f for f, _ in samples])
    gaps = np.diff(frames)
    if max(gaps) > 2 or max(gaps[-2:]) != 1 or frames[-1]-frames[0] > .3*fps:
        return None
    confidence = [o["confidence"] for _, o in samples]
    if min(confidence) < .2 or np.median(confidence) < .35:
        return None
    boxes = np.asarray([o["box"] for _, o in samples], dtype=float)
    sizes = np.min(boxes[:, 2:]-boxes[:, :2], axis=1)
    if min(sizes) < 3 or max(sizes) > 2*min(sizes):
        return None
    centers = (boxes[:, :2]+boxes[:, 2:])/2
    dx, dy = (np.diff(centers, axis=0)/gaps[:, None]).T
    dx *= np.sign(dx[-1])
    diameter = float(np.median(sizes))
    if (min(dx) < .25*diameter or max(dx) > 2*min(dx)
            or min(dy[:-1]) < .6*diameter or max(dy[:-1]) > 2.5*min(dy[:-1])
            or not .25 < -dy[-1]/dy[-2] < 1
            or boxes[-2, 3]-boxes[-1, 3] < .35*diameter):
        return None
    slope = dy[:-1]/dx[:-1]
    if max(slope) > 1.6*min(slope):
        return None
    frame = int(frames[-2])
    return dict(track_id=identity, frame=frame, contact_frame_float=float(frame),
                point=[float(centers[-2, 0]), float(boxes[-2, 3])], frame_interval=[frame-1, frame+1],
                contact_uncertainty_px=float(max(diameter, np.hypot(dx[-2], dy[-2]))),
                observed_at_frame=True, status="candidate", method="interrupted-rebound",
                score=.35, _rank=.35,
                note="Only one rising position follows the descent. A shot or occlusion could hide the actual bounce.")


def edge_turn(points, identity, width):
    """Retain a turn for review if the next measured ball clips the image edge."""
    if len(points) < 5 or points[-1][0] - points[-5][0] != 4:
        return None
    box = points[-1][1]["box"]
    if box[0] > 2 and box[2] < width - 2:
        return None
    boxes = np.asarray([o["box"] for _, o in points[-5:]], dtype=float)
    x = (boxes[:, 0] + boxes[:, 2]) / 2
    dx = np.diff(x) * (1 if box[2] >= width - 2 else -1)
    dy = np.diff(boxes[:, 3])
    diameter = max(3., float(boxes[-2, 3] - boxes[-2, 1]))
    if (min(dx) < diameter*.5 or min(dy[:3]) < diameter*.2 or dy[-1] > -diameter*.15
            or min(o["confidence"] for _, o in points[-5:]) < .15):
        return None
    frame = points[-2][0]
    return dict(track_id=identity, frame=frame, contact_frame_float=float(frame),
                frame_interval=[frame-1, frame+1], point=[float(x[-2]), float(boxes[-2, 3])],
                contact_uncertainty_px=float(max(diameter, dx[-2])), observed_at_frame=True,
                status="candidate", method="edge-turn", score=.35, _rank=.35,
                note="The ball turned at the image edge. Only a partial box is visible after the turn.")


def terminal_reversal(points, identity):
    """Keep a measured vertical reversal with too little follow-through to rule."""
    if len(points) < 6 or points[-1][0] - points[-6][0] != 5:
        return None
    last = points[-6:]
    if min(o["confidence"] for _, o in last) < .2:
        return None
    boxes = np.asarray([o["box"] for _, o in last], dtype=float)
    sizes = boxes[:, 2:] - boxes[:, :2]
    if min(sizes.ravel()) < 3 or max(sizes.ravel()) > 2.5 * min(sizes.ravel()):
        return None
    scale = float(np.median(sizes))
    x, y = ((boxes[:, :2]+boxes[:, 2:])/2).T
    dy = np.diff(y)
    if (min(dy[:3]) < .35*scale or dy[3] >= 0 or dy[4] >= -.4*scale
            or max(abs(np.diff(x))) > .8*scale or y[3]-y[-1] < .75*scale):
        return None
    frame = last[3][0]
    return dict(track_id=identity, frame=frame, contact_frame_float=float(frame),
                point=[float(x[3]), float(boxes[3, 3])], frame_interval=[frame-1, frame+1],
                contact_uncertainty_px=max(scale, float(max(dy))), observed_at_frame=True,
                status="candidate", method="terminal-reversal", score=.45, _rank=.45,
                note="Only two rising ball positions were measured before the track ended.")


def _uneven_replay_turn(unique, identity, fps):
    """Measure a spatial break when repeated images invalidate frame-time speed.

    A fast ball moving towards the camera can continue down the image after
    hitting the turf. Require an abrupt sustained change in descent angle,
    bounding the contact by the two exposures that bracket the change.
    """
    for i in range(3,len(unique)-3):
        window=unique[i-3:i+4]
        if sum(sample[-1] for sample in window)<2:
            continue
        first,last,x,y,size,confidence,_=np.asarray(window).T
        if (np.max(first[1:]-last[:-1])>max(2,round(fps*.08))
                or min(size)<3 or max(size)>3.5*min(size) or np.median(confidence)<.25
                or size[-1]<1.25*size[0]):
            continue
        dx=np.diff(x)*np.sign(x[-1]-x[0])
        dy=np.diff(y)
        if min(dx)<.22*size[3] or min(dy)<.35*size[3] or max(dy)>5*size[3]:
            continue
        angles=np.arctan2(dy,dx)
        approach,exit_angles=angles[:3],angles[3:]
        bend=approach[-1]-exit_angles[0]
        if (bend<.14 or np.median(approach)<1.04 or np.median(exit_angles)<.5
                or np.median(approach)-np.median(exit_angles)<.08
                or approach[-1]-max(exit_angles)<.09 or np.ptp(exit_angles)>.20
                or min(np.diff(approach))<-.09 or approach[-1]<approach[0]):
            continue
        # The location of a hidden impact may be anywhere in the bracketing
        # step. Do not issue a ruling based solely on this apparent bend.
        start,end=int(last[2]),int(last[3])
        return dict(track_id=identity,frame=int(first[3]),contact_frame_float=float(first[3]),
                    point=[float(x[3]),float(y[3]+size[3]/2)],observed_at_frame=True,
                    frame_interval=[start,end],contact_uncertainty_px=float(max(size[3],np.hypot(dx[2],dy[2]))),
                    status="candidate",method="replay-turn",score=.38,_rank=.38,review_only=True,
                    note="Repeated exposures bracket a change in descent angle. Check the contact and possible bat strike.")


def replay_turn(points, identity, fps):
    """Look for a break in the spatial trajectory of a slow-motion replay.

    Held exposures invalidate a speed fit in frame time. Group overlapping
    centres and compare descent per unit of lateral progress. Preserve the
    original frame interval and require review for edited timing.
    """
    if len(points) < 9:
        return None
    unique = []
    for frame, item in points:
        l, t, r, b = item["box"]
        size = min(r-l, b-t)
        x, y = (l+r)/2, (t+b)/2
        if (unique and 1 <= frame - unique[-1][1] <= 2
                and np.hypot(x-unique[-1][2], y-unique[-1][3]) < .18*size):
            unique[-1][1] = frame
            unique[-1][-1] += 1
            continue
        unique.append([frame, frame, x, y, size, item["confidence"], 0])
    for i in range(4, len(unique)-3):
        window = unique[i-4:i+4]
        if sum(sample[-1] for sample in window) < 3:
            continue
        first, last, x, y, size, confidence, _ = np.asarray(window).T
        if (min(size) < 3 or max(size) > 3*min(size) or np.median(confidence) < .25
                or np.any(first[1:]-last[:-1] > max(2, round(fps*.1)))):
            continue
        dx = np.diff(x) * np.sign(x[-1]-x[0])
        dy = np.diff(y)
        if min(dx) < .2*size[4] or min(dy) < .4*size[4] or max(dx) > 3*min(dx):
            continue
        slope = dy/dx
        # A sustained descent that abruptly becomes shallower while the
        # ball keeps travelling. A stationary freeze alone never qualifies.
        if (min(slope[:4]) < 1.5 or slope[3] < slope[0]
                or max(slope[4:]) > .75 * min(slope[2:4])
                or max(slope[4:]) > 1.5 * min(slope[4:])
                or min(np.diff(slope[:4])) < -.25 * slope[3]):
            continue
        start, end = int(first[4]), int(last[4])
        return dict(track_id=identity, frame=start, contact_frame_float=float(start),
                    point=[float(x[4]), float(y[4]+size[4]/2)], observed_at_frame=True,
                    frame_interval=[start,end], contact_uncertainty_px=float(max(size[4], dy[3])),
                    status="candidate", method="replay-turn", score=.4, _rank=.4,
                    note="Repeated frames affect timing. The measured path changes slope here.")
    return _uneven_replay_turn(unique,identity,fps)


def missing_rebounds(rows, events, fps, calibration=None):
    """Report a lost descent separately from contact estimates. Never invent a bounce."""
    covered = {e.get("track_id") for e in events} | {e.get("approach_id") for e in events}
    ids = {primary_path(row) for row in rows} - covered - {None}
    paths = {identity: [] for identity in ids}
    for row in rows:
        for o in row.get("observations", []):
            if o.get("search") != "temporal_yolo" and path_id(o) in paths and o["confidence"] >= .1:
                paths[path_id(o)].append((row["frame"], o))
    gaps = []
    cal = (MiddleLineCalibration.from_dict(calibration)
           if calibration and calibration.get("verified") and calibration.get("pitch") else None)
    for identity, path in paths.items():
        tail = path[-6:]
        if len(tail) < 6 or tail[-1][0]-tail[0][0] > max(6, .25*fps):
            continue
        boxes = np.asarray([o["box"] for _, o in tail], dtype=float)
        dy = np.diff((boxes[:, 1]+boxes[:, 3])/2)
        scale = max(3., float(np.median(boxes[:, 3]-boxes[:, 1])))
        if min(dy) < .3*scale or dy[-1] < scale*.75 or dy.sum() < scale*4:
            continue
        if cal is not None:
            x1, _, x2, bottom = boxes[-1]
            location = cal.normalized_ground_contact([(x1+x2)/2, bottom])
            if location is None or not 0 <= location[1] <= 1:
                continue
        f = tail[-1][0]
        if not any(abs(e["frame"] - f) < .25*fps for e in events):
            gaps.append(dict(track_id=identity, last_frame=f))
    for lost in lost_approaches(rows, fps, cal):
        if (lost["track_id"] not in covered
                and not any(g["track_id"] == lost["track_id"] for g in gaps)
                and not any(abs(e["frame"]-lost["last_frame"]) < .35*fps for e in events)):
            gaps.append(lost)
    return sorted(gaps, key=lambda g: g["last_frame"])
