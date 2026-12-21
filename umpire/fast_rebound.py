"""Recover a fast turn when YOLO locks on late or loses the ball at impact.

The incoming positions are compact moving foreground, never YOLO boxes
or training labels. Search only between independent detector measurements
or immediately before an established outgoing track.
This adds no detector calls or second video pass.
"""
from collections import deque

import cv2
import numpy as np

from .ball_appearance import isolated_motion
from .detector import Detection


def _spots(images, i, left, top, right, bottom, diameter, *, faint=False):
    """A point must change relative to BOTH neighbouring exposures."""
    height, width = images[i].shape[:2]
    l, t = max(0, int(left)), max(0, int(top))
    r, b = min(width, int(right)), min(height, int(bottom))
    if r-l < diameter or b-t < diameter:
        return
    prev, now, nxt = (images[k][t:b, l:r] for k in (i-1, i, i+1))
    change = cv2.min(cv2.absdiff(now, prev), cv2.absdiff(now, nxt)).max(axis=2)
    # Low contrast is expected where a streak crosses bright turf. A cut,
    # moving camera or busy player silhouette cannot establish a measurement.
    if np.mean(change > 24) > .2:
        return
    # Small compression fragments are useful only inside a corridor
    # bounded by two independent YOLO measurements.
    mask = ((cv2.GaussianBlur(change, (3, 3), .9) > 6) if faint else change > 9).astype(np.uint8)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if (min(x, y) == 0 or x+w == r-l or y+h == b-t
                or min(w, h) < max(2, .18*diameter) or max(w, h) > (2.5 if faint else 1.8)*diameter
                or max(w, h) > 3*min(w, h) or area < max(6, (.05 if faint else .10)*diameter**2, .32*w*h)
                or area > (1.8 if faint else 1.5)*diameter**2):
            continue
        patch = np.s_[y:y+h, x:x+w]
        if change[patch][labels[patch] == label].max() < 16:
            continue
        cx, cy = centers[label]
        yield (round(float(l+cx), 2), round(float(t+cy), 2), int(w), int(h))


def _descent(images, pivot, center, vx, size):
    """Walk backwards in a narrow corridor. Stop on competing foreground."""
    x, y = center
    dx, dy = vx, size
    result = []
    for lag in range(1, min(7, pivot-1)+1):
        # Allow perspective acceleration. The exposure immediately before
        # the pivot can be close to its height if impact was between frames.
        predicted = x-dx
        tolerance = max(.75*size, .5*abs(dx))
        low, high = (.1*size, 3.5*size) if lag == 1 else (.6*size, 4*size)
        if lag > 2:
            low, high = max(.35*size, .48*dy), 1.42*dy
        for faint in (False, True):
            spots = _spots(images, pivot-lag, predicted-tolerance-size, y-high-size,
                           predicted+tolerance+size, y-low+size, size, faint=faint)
            matches = [p for p in spots if abs(p[0]-predicted) < tolerance
                       and low <= y-p[1] <= high and (x-p[0])*vx > 0]
            if matches:
                break
        if len(matches) > 1 and lag >= 3:
            # A receding ball generally shrinks. Reject large merged
            # foreground only when the smaller match is unambiguous.
            matches = [p for p in matches if max(p[2:]) <= 1.25*size]
        if len(matches) != 1:
            break
        point = matches[0]
        dx, dy = .5*(x-point[0]+dx), y-point[1]
        x, y = point[:2]
        result.append(point)
    return result[::-1]


def _split_approach(images, pivot, times, boxes, near, follow, vx, vy, identity):
    """An isolated ball before impact, a brief washout and an earlier descent.

    Never fill the washout with predicted coordinates. Require independent
    motion on both sides of it and keep the contact review-only.
    """
    size = min(boxes[0].width, boxes[0].height)
    first = boxes[0]
    x, y = first.center
    if (pivot < 6 or not near or min(d.conf for d in boxes[1:]) < .25
            or not .75*size < abs(vx) < 3*size or vy > -.5*size
            or not .6 < (x-near[0])/vx < 1.5 or not 0 < y-near[1] < 1.8*size):
        return
    earlier = []
    for lag in range(2, min(7, pivot-1)+1):
        cx = x-vx*(1+.8*(lag-1))
        radius = size+.23*abs(vx)*lag
        options = [p for p in _spots(images, pivot-lag, cx-radius-size, y-3*size*lag-size,
                                     cx+radius+size, near[1]-.45*size*(lag-1)+size, size, faint=True)
                   if abs(p[0]-cx) < radius and .5 < (x-p[0])/(vx*lag) < 1.35
                   and .6*size < (near[1]-p[1])/(lag-1) < 3*size]
        if len(options) > 1:
            return
        if not options:
            if earlier or lag > 3:
                return
            continue
        earlier.append((lag, options[0]))
        if len(earlier) == 3:
            break
    if len(earlier) < 3 or earlier[0][0] < 3:
        return
    points = earlier[::-1]+[(1, near)]
    speed = np.diff([spot[:2] for _, spot in points], axis=0)/-np.diff([t for t, _ in points])[:, None]
    if (np.min(speed[:, 0]/vx) < .4 or np.max(speed[:, 0]/vx) > 1.5
            or min(speed[:, 1]) < .6*size or -vy > 1.15*speed[-1, 1]
            or np.max(np.linalg.norm(np.diff(speed, axis=0), axis=1)) > 1.25*size):
        return
    frame = int(times[0])
    motion = [[frame-lag, *spot] for lag, spot in points]+follow
    return dict(track_id=identity, frame=frame, pivot_frame=frame, contact_frame_float=float(frame),
                point=first.bottom_center.round(2).tolist(), observed_at_frame=True,
                frame_interval=[frame-1, frame], contact_uncertainty_px=float(max(size, np.hypot(vx, vy))),
                method="motion-supported-rebound", status="candidate", score=.42, review_only=True,
                motion_samples=motion, evidence_frames=sorted([*times.tolist(), *(p[0] for p in motion)]),
                note="A short gap interrupts the descent. The ball turns and rises across three detections. Check first contact.")


def _recover(images, samples, identity):
    times = np.array([f for f, _ in samples])
    gaps = np.diff(times)
    pivot = len(images)-1-int(gaps.sum())
    if pivot < 5 or max(gaps) > 3 or gaps.sum() > 4:
        return
    boxes = [Detection(*o["box"], o["confidence"]) for _, o in samples]
    first = boxes[0]
    size = min(first.width, first.height)
    weak_middle = boxes[1].conf < .12
    if (first.conf < .15 or boxes[1].conf < .1 or boxes[-1].conf < .12
            or (weak_middle and min(first.conf, boxes[-1].conf) < .23)
            or max(d.conf for d in boxes) < .23
            or any(not .6*size <= min(d.width, d.height) <= 2*size for d in boxes)):
        return
    xy = np.array([d.center for d in boxes])
    velocity = np.diff(xy, axis=0)/gaps[:, None]
    vx, vy = (xy[-1]-xy[0])/gaps.sum()
    # A ball coming at the camera can accelerate in pixels. Allow a
    # change in speed only if the two outgoing directions still agree.
    if (max(velocity[:, 1]) > -.25*size or abs(vx) < .35*size
            or np.dot(*velocity) < .92*np.prod(np.linalg.norm(velocity, axis=1))
            or np.linalg.norm(velocity[0]-velocity[1]) > max(.8*size, .5*np.hypot(vx, vy))
            or np.linalg.norm([vx, vy]) > 4*size
            or not isolated_motion(images[pivot-1], images[pivot], first)):
        return
    follow = []
    if gaps.sum() > 3:
        for i in np.flatnonzero(gaps > 1):
            for f in range(times[i]+1, times[i+1]):
                x, y = xy[i]+velocity[i]*(f-times[i])
                j = pivot+f-times[0]
                options = [p for p in _spots(images, j, x-2*size, y-2*size, x+2*size, y+2*size, size)
                           if np.hypot(p[0]-x, p[1]-y) <= size]
                if len(options) != 1:
                    return
                follow.append([f, *options[0]])
    spots = _descent(images, pivot, xy[0], vx, size)
    if len(spots) == 1 and not weak_middle:
        return _split_approach(images, pivot, times, boxes, spots[0], follow, vx, vy, identity)
    if first.conf < .18 or (weak_middle and len(spots) < 5):
        return
    if len(spots) < 4:
        return
    approach = np.asarray(spots)[:, :2]
    steps = np.diff(approach, axis=0)
    # Reject side changes, implausible acceleration and a bat speeding the
    # ball away. Require the last incoming straight line to meet the rising
    # fit within a ball's width, allowing for fractional exposure timing.
    incoming = (approach[-1]-approach[-3])/2
    directions = steps / np.linalg.norm(steps, axis=1, keepdims=True)
    if (incoming[1] < .8*size or not .55 <= incoming[0]/vx <= 1.55
            or -vy > 1.15*incoming[1] or min(steps[:, 1]) < .35*size
            or np.min(np.sum(directions[1:]*directions[:-1], axis=1)) < .85
            or np.max(np.linalg.norm(np.diff(steps, axis=0), axis=1)) > 1.5*size):
        return
    delta = incoming-[vx, vy]
    offset = xy[0]-(approach[-1]+incoming)
    dt = float(offset @ delta / (delta @ delta))
    residual = float(np.linalg.norm(offset-dt*delta))
    if not -.75 <= dt <= .2 or residual > .85*size:
        return
    frame = int(times[0])
    dt = min(0., dt)
    point = first.bottom_center + dt*np.array([vx, vy])
    spread = max(size, .5*np.linalg.norm(incoming), .5*np.hypot(vx, vy)) + residual
    return dict(track_id=identity, frame=round(frame+dt), point=point.round(2).tolist(),
                pivot_frame=frame, contact_frame_float=frame+dt, frame_interval=[frame-1, frame],
                contact_uncertainty_px=round(float(spread), 2), observed_at_frame=dt > -.5,
                status="candidate", method="motion-supported-rebound", score=.6,
                motion_samples=[[frame-len(spots)+i, *spot] for i, spot in enumerate(spots)] + follow,
                evidence_frames=sorted([*range(frame-len(spots), frame), *times.tolist(), *(p[0] for p in follow)]),
                note="Moving foreground shows the descent. Three rising detector boxes support the turn. Contact is estimated between exposures.")


def _vertical_streak(previous, frame, predicted, size, colour):
    """Measure a narrow, moving streak in a small patch, including over a line."""
    x, y = map(round, predicted)
    w, h = round(2*size), round(3*size)
    if x < w or y < h or x+w > frame.shape[1] or y+h > frame.shape[0]:
        return
    region = np.s_[y-h:y+h, x-w:x+w]
    now = frame[region]
    delta = cv2.absdiff(now, previous[region])
    if np.mean(delta.max(axis=2) > 26) > .4:
        return
    mask = cv2.inRange(now, tuple((colour-36).tolist()), tuple((colour+36).tolist()))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    matches = []
    for k, (left, top, width, height, area) in enumerate(stats[1:], 1):
        if (min(left, top) == 0 or left+width == 2*w or top+height == 2*h
                or not .4*size < width < 1.65*size or not 1.5*width < height < 5*size
                or area < .45*width*height):
            continue
        center = centers[k]+[x-w, y-h]
        if (np.linalg.norm(center-predicted) < 1.5*size
                and np.mean(delta[labels == k].max(axis=1) > 22) > .5):
            matches.append((*center.round(2).tolist(), int(width), int(height)))
    if len(matches) == 1:
        return matches[0]


def _flattening_turn(history, identity, samples=None):
    """A steep streak becomes a compact, almost horizontal moving ball.

    Use three measured approach boxes, check every missing exposure and
    require two post-turn measurements before offering a location.
    """
    if len(history) < 6:
        return
    if samples is None:
        samples = [(row["frame"], o) for _, row in history
                   for o in row["observations"] if o["id"] == identity]
    if len(samples) < 6:
        return
    samples = samples[-6:]
    left = history[0][1]["frame"]
    indices = [i-left for i, _ in samples]
    a, _, c, pivot, _, v = indices
    if not (a+2 == c and pivot+2 == v == len(history)-1 and 1 <= pivot-c <= 5):
        return
    l, t, r, b = samples[2][1]["box"]
    if b-t < 1.45*(r-l):
        return
    boxes = [Detection(*o["box"], o["confidence"]) for _, o in samples]
    first, hit = boxes[2:4]
    size = first.width
    if (not 5 <= size <= 45 or min(d.conf for d in boxes[3:]) < .2
            or max(d.conf for d in boxes[3:]) < .35
            or any(d.height < 1.45*d.width or not .55*size < d.width < 1.9*size for d in boxes[:3])
            or any(d.height > 1.35*d.width or not .8*size < d.width < 3.5*size for d in boxes[3:])):
        return
    xy = np.array([d.center for d in boxes])
    velocities = np.diff(xy, axis=0)/np.diff(indices)[:, None]
    dx, dy = velocities.T
    if (min(dy[:3]) < .75*size or max(dy[:3]) > 2.6*min(dy[:3])
            or max(abs(dx[:3])) > .55*size or dx[3]*dx[4] <= 0
            or not .35 < dx[4]/dx[3] < 2.5 or min(abs(dx[3:])) < .6*size
            or max(abs(dx[3:])) > 1.4*dy[2] or max(abs(dy[3:])) > .36*dy[2]
            or xy[3, 1]-max(xy[4:, 1]) < .15*size):
        return
    def core(i, center):
        x, y = map(round, center)
        r = max(1, round(.2*size))
        if min(x, y) < r:
            return None
        pixels = history[i][0][y-r:y+r+1, x-r:x+r+1]
        return np.median(pixels.reshape(-1, 3), axis=0) if pixels.size else None
    colour = core(c, xy[2])
    if colour is None:
        return
    for j in (3, 4, 5):
        current = core(indices[j], xy[j])
        if current is None or np.linalg.norm(current-colour) > 75:
            return
    moving, measured = [], []
    for j in range(c, pivot):
        spot = _vertical_streak(history[j-1][0], history[j][0], xy[2]+(j-c)*velocities[2], size, colour)
        if not spot:
            return
        measured.append(spot[:2])
        if j > c:
            moving.append([history[j][1]["frame"], *spot])
    steps = np.diff(np.array([*measured, xy[3]]), axis=0)
    if (min(steps[:, 1]) < .5*size or max(abs(steps[:, 0])) > .8*size
            or max(steps[:, 1]) > 2.5*min(steps[:, 1])):
        return
    # The foreground base is less sensitive to box padding. If that edge
    # is unavailable, use the observed box and preserve a full step of error.
    point = samples[3][1].get("visible_edge") or hit.bottom_center.round(2).tolist()
    frame = history[pivot][1]["frame"]
    return dict(track_id=identity, frame=frame, pivot_frame=frame, contact_frame_float=float(frame),
                point=point, observed_at_frame=True, frame_interval=[frame-1, frame+1],
                contact_uncertainty_px=float(max(dy[2], hit.width, abs(dx[3]))),
                status="candidate", method="motion-supported-rebound", score=.44, review_only=True,
                motion_samples=moving, evidence_frames=list(range(history[a][1]["frame"], frame+3)),
                note="The descending streak becomes a compact ball moving sideways. Check for ground contact or a deflection.")


def _bridge(images, samples, identity):
    """Find an observed turn inside a short dropout on an established path.

    Interpolation only sets search bounds. Never use its coordinates in the
    fit. A short plateau can be suggested for review, not used to call a side.
    """
    times = np.array([f for f, _ in samples])
    gaps = np.diff(times)
    if max(gaps) > 4 or max(gaps) < 2 or times[-1]-times[0] < 5:
        return
    boxes = np.array([o["box"] for _, o in samples])
    sizes = boxes[:, 2:]-boxes[:, :2]
    size = float(np.median(sizes.min(axis=1)))
    xy = (boxes[:, 2:]+boxes[:, :2])/2
    speed = np.diff(xy, axis=0)/gaps[:, None]
    dx = speed[:, 0]*np.sign(speed[0, 0])
    if (not 5 <= size <= 48 or min(dx) < .45*size or max(dx) > 5*size
            or speed[0, 1] < .55*size or speed[-1, 1] > .5*speed[0, 1]
            or np.any(dx[1:] > 2.3*dx[:-1]) or np.any(dx[1:] < .5*dx[:-1])):
        return
    positions = dict(zip(times.tolist(), xy))
    motion = []
    for i in np.flatnonzero(gaps > 1):
        for f in range(times[i]+1, times[i+1]):
            x, y = xy[i]+(f-times[i])*speed[i]
            j = len(images)-1-(times[-1]-f)
            spots = _spots(images, j, x-3*size, y-3*size, x+3*size, y+5*size, size)
            matches = [p for p in spots if abs(p[0]-x) < 1.5*size and y-1.5*size < p[1] < y+4*size]
            if len(matches) == 1:
                positions[f] = matches[0][:2]
                motion.append([f, *matches[0]])
    if len(motion) < 2:
        return
    pivot = int(times[-1])-2
    if not all(f in positions for f in range(pivot-1, pivot+3)):
        return
    frames = sorted(positions)
    if len(frames) < 5 or max(np.diff(frames)) > 2:
        return
    coords = np.array([positions[f] for f in frames])
    steps = np.diff(coords, axis=0)/np.diff(frames)[:, None]
    lateral = steps[:, 0]*np.sign(speed[0, 0])
    descent, rise = steps[:-2, 1], -steps[-2:, 1]
    if (min(lateral) < .3*size or min(descent) < .5*size or descent[-1] < size
            or min(rise) < -.2*size or rise.sum() < .12*size
            or max(rise) > 1.1*descent[-1]
            or np.any(lateral[1:] > 2*lateral[:-1]) or np.any(lateral[1:] < .5*lateral[:-1])
            or not .55 < lateral[-2]/lateral[-3] < 1.65):
        return
    x, y = positions[pivot]
    spread = max(size, np.linalg.norm(steps[-3]), np.linalg.norm(steps[-2]))
    # A sparse path may begin in mid-air. Include earlier independent
    # exposures only when they lead smoothly into the first measured box.
    if len(frames) < 6:
        start = int(times[0])
        prefix = _descent(images, len(images)-1-int(times[-1]-start), xy[0], speed[0, 0], size)
        if len(prefix) >= 2:
            first_step = xy[0]-prefix[-1][:2]
            if np.linalg.norm(first_step-speed[0]) <= size and first_step[1] >= .5*size:
                motion = [[start-len(prefix)+i, *spot] for i, spot in enumerate(prefix)] + motion
                frames = [*range(start-len(prefix), start), *frames]
    clear = min(rise) > .2*size and rise.sum() > .65*size and len(frames) >= 6
    return dict(track_id=identity, frame=pivot, point=[float(x), float(y+size/2)],
                pivot_frame=pivot, contact_frame_float=float(pivot), frame_interval=[pivot-1, pivot+1],
                contact_uncertainty_px=round(float(spread), 2), observed_at_frame=pivot in times,
                status="candidate", method="motion-supported-rebound", score=.58 if clear else .45,
                motion_samples=motion, evidence_frames=frames,
                note="Moving foreground between detector boxes shows a sharp change in descent. Check the source frames for contact.")


def _corridor(images, start, a, b, size, rows=None):
    """Follow actual moving components between separated detector hits.

    Perspective can accelerate screen motion. The line between boxes only
    bounds the lateral search. No interpolation is used for missing positions.
    """
    gap = len(images)-1-start
    vx = (b[0]-a[0])/gap
    if not .65*size < abs(vx) < 3.5*size or not -size < b[1]-a[1] < 3*size*gap:
        return
    paths = [[a]]
    for step in range(1, gap+1):
        x = a[0]+vx*step
        dx = 1.5*size + .15*abs(vx)*min(step, gap-step)
        top = min(a[1], b[1])-size
        bottom = min(a[1]+4*size*step, b[1]+2.5*size*(gap-step))+size
        points = [b] if step == gap else []
        if step < gap:
            i = start+step
            if rows:
                for o in rows[i]["observations"]:
                    if o.get("search") == "temporal_yolo":
                        continue
                    d = Detection(*o["box"], o["confidence"])
                    if (.6*size < min(d.width, d.height) < 1.8*size and abs(d.center[0]-x) < dx+size
                            and isolated_motion(images[i-1], images[i], d)):
                        points.append((*d.center.tolist(), d.width, d.height))
            for faint in (False, True):
                for spot in _spots(images, i, x-dx-size, top, x+dx+size, bottom, size, faint=faint):
                    if all(np.hypot(sx-spot[0], sy-spot[1]) > .55*size for sx, sy, *_ in points):
                        points.append(spot)
            if len(points) > 20:
                return
        extended = []
        for path in paths:
            px, py = path[-1][:2]
            for spot in points:
                sx, sy = spot[:2]
                lateral, vertical = (sx-px)/vx, (sy-py)/size
                if not .4 < lateral < 1.85 or not -2.5 < vertical < 4:
                    continue
                if step > 1:
                    ux, uy = path[-2][:2]
                    if not .52 < (sx-px)/(px-ux) < 1.9:
                        continue
                    if py < uy and (sy >= py or abs(sy-2*py+uy) > size):
                        continue
                    # The final descending step can be short when impact
                    # occurs between exposures. Reject excessive acceleration.
                    if py > uy and sy > py and sy-2*py+uy > 1.5*size:
                        continue
                if step <= 2 and vertical < .5:
                    continue
                extended.append(path+[spot])
        if not extended or len(extended) > 8:
            return
        paths = extended
    for path in paths:
        steps = np.diff(np.array([p[:2] for p in path]), axis=0)
        rising = np.flatnonzero(steps[:, 1] < 0)
        if not len(rising):
            continue
        turn = int(rising[0])
        incoming, outgoing = steps[:turn], steps[turn:]
        if (min(incoming[:-1, 1]) < .4*size or incoming[-1, 1] < 0
                or max(outgoing[:, 1]) > -.12*size or -outgoing[:, 1].sum() < .65*size
                or -outgoing[:, 1].mean() > 1.1*max(incoming[-2:, 1])
                or not .55 < outgoing[0, 0]/incoming[-1, 0] < 1.6):
            continue
        yield path, turn


def _after_loss(images, rows, start, a, b, scale, missed):
    """Test a short visual continuation only after a measured descent."""
    hit = len(images)-1-missed
    dt = hit-start
    if dt < 2 or b[1]-a[1] < .65*scale*dt:
        return
    vx = (b[0]-a[0])/dt
    if not .7*scale < abs(vx) < 3.5*scale:
        return
    x, y = b[:2]
    cx = x+vx*missed
    radius = max(2*scale, .9*abs(vx)*missed)
    # The newest exposure must differ from both previous images. Do not
    # wait for a future exposure or count the old ball's disappearing edge.
    current = [images[-3], images[-1], images[-2]]
    options = _spots(current, 1, cx-radius-scale, y-5*scale, cx+radius+scale, y+5*scale, scale)
    for p in options:
        if not .75 < (p[0]-x)/(vx*missed) < 1.85:
            continue
        for path, turn in _corridor(images, start, a, p, scale, rows):
            if (turn == len(path)-3 and turn >= 3 and np.hypot(path[dt][0]-x, path[dt][1]-y) < .55*scale
                    and path[turn][1]-p[1] > .85*scale):
                yield path, turn


def _sparse(history, track):
    """Handle an ID break across contact, including a rejected colour match."""
    last = track.detection
    missed = track.missed
    if len(history) < 7 or last.conf < .2 or track.hits > 8:
        return
    images = [f for f, _ in history]
    size = min(last.width, last.height)
    if not 5 <= size <= 48 or not isolated_motion(images[-2-missed], images[-1-missed], last):
        return
    end = history[-1][1]["frame"]
    rows = [r for _, r in history]
    for start in range(max(1, len(history)-10), len(history)-max(4, missed+2)):
        row = history[start][1]
        for raw in row["detections"]:
            if raw["rejected"] not in (None, "colour", "turf_contrast") or raw["conf"] < .12:
                continue
            first = Detection(*raw["box"], raw["conf"])
            diameter = min(first.width, first.height)
            if (not .5*size <= diameter <= 1.6*size or max(last.conf, first.conf) < .23
                    or not isolated_motion(images[start-1], images[start], first)):
                continue
            scale = (size+diameter)/2
            a = (*first.center.tolist(), first.width, first.height)
            b = (*last.center.tolist(), last.width, last.height)
            if missed:
                turns = list(_after_loss(images, rows, start, a, b, scale, missed))
            else:
                turns = list(_corridor(images, start, a, b, scale, rows))
            if len(turns) != 1:
                continue
            path, turn = turns[0]
            t = row["frame"]
            pivot = t+turn
            if turn < 3 or len(path) < 6:
                prefix = _descent(images, start, first.center, path[1][0]-a[0], scale)
                if (not prefix or len(prefix)+len(path) < 6 or
                        np.hypot(2*a[0]-prefix[-1][0]-path[1][0], 2*a[1]-prefix[-1][1]-path[1][1]) > scale):
                    continue
                path = prefix+path
                t -= len(prefix)
                turn += len(prefix)
            x, y = path[turn][:2]
            steps = np.diff(np.array([p[:2] for p in path]), axis=0)
            spread = max(scale, .6*np.linalg.norm(steps[turn-1]), .6*np.linalg.norm(steps[turn]))
            return dict(track_id=track.track_id, frame=pivot, point=[x, round(y+scale/2, 2)],
                        pivot_frame=pivot, contact_frame_float=float(pivot),
                        frame_interval=[pivot-1, pivot+1], contact_uncertainty_px=round(float(spread), 2),
                        observed_at_frame=False, status="candidate", method="motion-supported-rebound",
                        score=.56, motion_samples=[[t+i, *p] for i, p in enumerate(path) if t+i != end-missed],
                        evidence_frames=list(range(t, end+1)), detector_anchors=[row["frame"], end-missed],
                        note="Ball detections and moving foreground show a descent and sustained rise. Contact is estimated from the measured turn.")


class FastRebound:
    """Bounded source history, local to one clip or uninterrupted camera stream."""
    def __init__(self):
        self.history = deque(maxlen=12)
        self.pending = None

    def update(self, frame, row, assignments, tracks=()):
        if self.history and (self.history[-1][1]["frame"]+1 != row["frame"]
                             or self.history[-1][0].shape != frame.shape):
            self.history.clear()
            self.pending = None
        self.history.append((frame, row))
        pending, self.pending = self.pending, None
        for track in assignments.values():
            if row["primary_id"] not in (None, track.track_id):
                continue
            if track.hits < 3 or (not track.confirmed and track.hits > 5):
                continue
            if any(r.get("fast_rebound", {}).get("track_id") == track.track_id
                   and not r["fast_rebound"].get("review_only") for _, r in self.history):
                continue
            samples = [(r["frame"], o) for _, r in self.history
                       for o in r["observations"] if o["id"] == track.track_id]
            if len(samples) < 3:
                continue
            images = [image for image, _ in self.history]
            event = None
            if track.hits <= 5 and track.velocity[1] < 0:
                event = _recover(images, samples[-3:], track.track_id)
            if event is None and track.confirmed and track.track_id == row["primary_id"]:
                event = _bridge(images, samples, track.track_id)
                if event is None and len(samples) >= 6:
                    event = _flattening_turn(self.history, track.track_id, samples)
            if event and event.get("review_only"):
                # A partial cue cannot promote a tentative ID or steer the
                # next crop. Let stronger evidence supersede this hint.
                if track.confirmed and track.track_id == row["primary_id"]:
                    row["fast_rebound"] = event
                continue
            if event:
                row["fast_rebound"] = event
                return track
        if any(r.get("fast_rebound") and not r["fast_rebound"].get("review_only") for _, r in self.history):
            return
        for track in assignments.values():
            if row["primary_id"] not in (None, track.track_id):
                continue
            event = _sparse(self.history, track)
            if event:
                if event["frame"] == row["frame"]-1:
                    self.pending = (event, track, track.detection)
                    continue
                row["fast_rebound"] = event
                return track
        if not row.get("fast_rebound"):
            for track in tracks:
                if (2 <= track.missed <= 4 and row["primary_id"] in (None, track.track_id)
                        and (track.hits == 1 or track.velocity[1] > 0)):
                    event = _sparse(self.history, track)
                    if event:
                        row["fast_rebound"] = event
                        return track
        if pending:
            event, track, box = pending
            if row["primary_id"] not in (None, track.track_id) or not track.missed:
                return
            # A single upward step could be noise. Require another moving
            # component on the same heading, away from the old box.
            x, y = box.center
            vx, vy = box.center-event["motion_samples"][-1][1:3]
            size = min(box.width, box.height)
            if abs(vx) < 1.25*size:
                return
            cx, cy = x+vx, y+vy
            current = [self.history[-3][0], frame, self.history[-2][0]]
            spots = _spots(current, 1, cx-2*size, cy-2*size, cx+2*size, cy+2*size, size)
            matches = [p for p in spots if .65 < (p[0]-x)/vx < 1.65 and p[1] < y-.25*size
                       and np.hypot(p[0]-cx, p[1]-cy) < size]
            if len(matches) == 1:
                event["motion_samples"].append([row["frame"], *matches[0]])
                event["evidence_frames"].append(row["frame"])
                row["fast_rebound"] = event
                return track
