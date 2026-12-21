"""Short-range appearance support for a descending detector track.

The visual positions are stored separately from YOLO observations. They
cannot start a flight, become training boxes or fill an invisible frame.
"""
from __future__ import annotations

from collections import deque
import math

import cv2
import numpy as np


def _colour(frame, box):
    x, y, right, bottom = map(round, box)
    w, h = right-x, bottom-y
    if min(w, h) < 4 or max(w, h) > 90 or x < 0 or y < 0:
        return None
    core = frame[y+h//4:bottom-h//4, x+w//4:right-w//4]
    if not core.size:
        return None
    pixels = cv2.cvtColor(core, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    bright = pixels[(pixels[:, 2] >= max(150, int(pixels[:, 2].max())-40)) & (pixels[:, 1] >= 65)]
    if len(bright) < max(5, .24*len(pixels)):
        # Floodlights can wash out the hue entirely. Use local brightness
        # contrast only for display and never to authorize a slowdown call.
        if len(pixels) >= 6 and np.median(pixels[:, 1]) < 55 and pixels[:, 2].max() >= 165:
            return None, int(pixels[:, 2].max())
        return None
    # Hue is circular. A red ball may straddle both ends of the scale.
    ref = int(bright[0, 0])
    offset = (bright[:, 0].astype(int)-ref+90) % 180 - 90
    hue = (ref+round(float(np.median(offset)))) % 180
    return hue, int(np.median(bright[:, 2]))


def _components(frame, center, radius, colour, size):
    x, y = map(round, center)
    left, top = max(0, x-radius), max(0, y-radius)
    patch = frame[top:y+radius+1, left:x+radius+1]
    if not patch.size:
        return
    hue, value = colour
    if hue is None:
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        local = cv2.GaussianBlur(gray, (0,0), min(8, size*.45))
        mask = cv2.inRange(cv2.subtract(gray, local), 9, 255)
        mask[gray < max(140, value-65)] = 0
    else:
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        lo, hi = hue-12, hue+12
        floor = max(130, value-75)
        mask = cv2.inRange(hsv, (max(0, lo), 70, floor), (min(179, hi), 255, 255))
        if lo < 0:
            mask |= cv2.inRange(hsv, (180+lo, 70, floor), (179, 255, 255))
        if hi > 179:
            mask |= cv2.inRange(hsv, (0, 70, floor), (hi-180, 255, 255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    viable = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 8)+1
    if len(viable) > 50:
        return
    for i in viable:
        a, b, w, h, area = map(int, stats[i])
        if (min(a, b) < 1 or a+w >= mask.shape[1] or b+h >= mask.shape[0]
                or not max(2, .24*size) <= min(w, h) <= 2.1*size
                or max(w, h) > 3.6*size or not .28 <= w/h <= 2.25
                or area < max(8, .35*w*h) or area > 4*size**2):
            continue
        pad = max(2, round(min(w, h)*.5))
        ring = mask[max(0,b-pad):b+h+pad, max(0,a-pad):a+w+pad]
        if (cv2.countNonZero(ring)-area) > .25*(ring.size-w*h):
            continue
        yield (round(left+float(centers[i, 0]), 2), round(top+float(centers[i, 1]), 2), w, h)


def _distance(spot, obs):
    l, t, r, b = obs["box"]
    return math.hypot(spot[0]-(l+r)/2, spot[1]-(t+b)/2)


class VisualFlight:
    """Causal local search, expiring quickly without independent YOLO support."""
    def __init__(self):
        self.samples = deque(maxlen=12)
        self.identity = None
        self.last_detection = None
        self.last_seen = None
        self.hold = 0

    def supports_faded_ball(self, frame, previous, index, identity, detection):
        """A narrow exception for an already tracked ball fading into turf."""
        if (self.identity != identity or identity is None or self.colour[0] is None
                or len(self.samples) < 3 or previous is None):
            return False
        last = self.samples[-1]
        gap = index-last["frame"]
        if not 1 <= gap <= 5:
            return False
        prior = self.samples[-2] if gap == 1 else self.samples[-min(4, len(self.samples))]
        span = last["frame"]-prior["frame"]
        if (gap > 1 and (detection.conf < .18 or not last["detector_id"] or span < 2)
                or span > 4):
            return False
        x,y,w,h = last["spot"]
        dx,dy = (x-prior["spot"][0])/span, (y-prior["spot"][1])/span
        if (dy <= .4*h or math.dist(detection.center,(x+gap*dx,y+gap*dy)) > max(4., .85*max(w,h))
                or not .45 <= min(detection.width, detection.height)/max(w,h) <= 2.4):
            return False
        x1,y1,x2,y2 = map(round, detection.box)
        if min(x1,y1) < 0 or x2 > frame.shape[1] or y2 > frame.shape[0]:
            return False
        roi = np.s_[y1:y2,x1:x2]
        hsv = cv2.cvtColor(frame[roi], cv2.COLOR_BGR2HSV)
        hue, value = self.colour
        matches = (abs((hsv[...,0].astype(int)-hue+90)%180-90) <= 12) & (hsv[...,1] > 40)
        movement = cv2.absdiff(frame[roi], previous[roi]).max(axis=2)
        return np.mean(matches & (hsv[...,2] >= value-65) & (movement > 25)) >= (.12 if gap > 1 else .06)

    def _start(self, frame, index, track):
        if track is None or track.missed or len(track.trail) < 3:
            return None
        d = track.detection
        size = min(d.width, d.height)
        if (not 4 <= size <= 55 or track.peak_confidence < .3
                or track.center[1]-track.trail[-min(7, len(track.trail))][2] < max(3, .5*size)):
            return None
        colour = _colour(frame, d.box)
        if colour is None:
            return None
        options = [spot for spot in _components(frame, d.center, round(size*2), colour, size)
                   if math.dist(spot[:2], d.center) < .55*size]
        if len(options) != 1:
            return None
        self.identity, self.colour, self.size = track.track_id, colour, size
        self.segment = index
        self.last_detection = index
        self.hold = 0
        self.samples.clear()
        return options[0]

    def _follow(self, frame, index, observations, previous):
        x, y, w, h = self.samples[-1]["spot"]
        size = self.size
        vx, vy = 0., size
        if len(self.samples) >= 2:
            a, b = self.samples[-2]["spot"][:2]
            vx, vy = x-a, y-b
        gap = index-self.last_seen
        # On replays the next *distinct* exposure can be several diameters
        # away even though the last two decoded images barely moved.
        reach = min(16*size, max(4*size, 2.25*abs(vy)) * (1+.32*(gap-1)))
        radius = round(min(200, reach+2*size))
        choices = []
        for spot in _components(frame, (x,y), radius, self.colour, size):
            dx, dy = spot[0]-x, spot[1]-y
            if abs(dy) > reach or abs(dx) > max(1.4*size, abs(vx)*2+.28*abs(dy)):
                continue
            if dy < -max(1.5*size, .85*abs(vy)) or (dy > size and vy < -size):
                continue
            if vy < -size and dy < 3*vy:
                continue
            if vy > size and dy > size and abs(dx - vx*dy/vy) > 1.5*size+.25*abs(dy):
                continue
            same = math.hypot(dx, dy) < max(1.5, .2*min(w,h))
            match = min(observations, key=lambda o: _distance(spot, o), default=None)
            if match and _distance(spot, match) > .7*size:
                match = None
            if not same and not match and previous is not None:
                u, v = map(round, spot[:2])
                p = max(1, round(min(spot[2:])*.25))
                roi = np.s_[v-p:v+p+1, u-p:u+p+1]
                if cv2.absdiff(frame[roi], previous[roi]).mean() < 12:
                    continue
            # A nearby YOLO match wins over a distractor. Never guess
            # between two plausible unsupported moving components.
            choices.append((spot, same, match))
        supported = [option for option in choices if option[2]]
        if len(supported or choices) != 1:
            return None
        return (supported or choices)[0]

    def update(self, frame, row, track, max_gap, previous=None):
        index = row["frame"]
        if self.identity is not None and (index-self.last_detection > 2*max_gap
                or index-self.last_seen > max_gap or self.hold > max_gap):
            self.identity = None
        result = None
        if self.identity is not None:
            result = self._follow(frame, index, row["observations"], previous)
        if result is None:
            if self.identity is not None and index-self.last_seen <= max_gap//2:
                return
            spot = self._start(frame, index, track)
            if not spot:
                return
            same, match = False, {"id": self.identity, "confidence": track.detection.conf}
        else:
            spot, same, match = result
        if match:
            self.last_detection = index
            if not same:
                x, y, w, h = spot
                measured = _colour(frame, (x-w/2, y-h/2, x+w/2, y+h/2))
                if measured and measured[0] is not None and self.colour[0] is not None:
                    hue, value = self.colour
                    offset = (measured[0]-hue+90) % 180-90
                    if abs(offset) <= 12:
                        self.colour = (hue+round(.4*offset)) % 180, value
        self.last_seen = index
        sample = dict(frame=index, id=self.identity, segment=self.segment,
                      spot=spot, held=same, colour=self.colour[0] is not None,
                      detector_id=match["id"] if match else None,
                      detector_confidence=match["confidence"] if match else None)
        row["flight"] = sample
        if same:
            self.hold += 1
            return
        self.hold = 0
        self.samples.append(sample)


def _turn(samples, fps):
    """Evaluate independent exposures. Repeated images never count as follow-through."""
    if len(samples) < 5:
        return None
    # A single rising exposure immediately before a bat stroke can locate
    # the turn for review. It cannot distinguish a bounce from the bat.
    rise = samples[-1]["spot"][1] < samples[-2]["spot"][1]
    n = 5 if rise else 6
    if len(samples) < n:
        return None
    group = samples[-n:]
    pivot = group[3]
    frames = [s["frame"] for s in group]
    gaps = [b-a for a,b in zip(frames, frames[1:])]
    anchors = samples[-7:] if rise else group
    if (not all(s["colour"] for s in group)
            or frames[-1]-frames[0] > .36*fps or max(gaps) > max(3, round(.12*fps))
            or sum(s["detector_id"] is not None for s in anchors) < 2
            or not any(s["detector_id"] is not None for s in group[:3])):
        return None
    x, y, w, h = zip(*(s["spot"] for s in group))
    fall = [b-a for a,b in zip(y[:3], y[1:4])]
    scale = max(w[3], h[3])
    if (min(fall) < max(4., .65*scale) or max(fall) > 4.8*min(fall)
            or max(w) > 4*min(w) or max(h) > 4*min(h)):
        return None
    # The incoming centres must stay inside a narrow corridor even if
    # entire exposures were held or omitted in a slow-motion edit.
    slope = (x[3]-x[0])/(y[3]-y[0])
    if abs(slope) > .8 or any(abs(x[i]-x[0]-slope*(y[i]-y[0])) > .85*scale for i in (1,2)):
        return None
    if max(abs(x[i]-x[i-1]) for i in range(4,n)) > 1.2*scale:
        return None
    speed = sorted(fall)[1]
    frame = frames[3]
    if rise:
        if (y[3]-y[4] < .45*scale or y[3]-y[4] > .85*fall[-1]
                or gaps[2] < 2):
            return None
        method = "visual-reversal"
        note = "Only one rising exposure follows the descent. Check for bat contact and a hidden bounce."
        spread = max(scale, fall[-1]*.5)
        interval = [frames[2]+1, frames[4]-1]
    else:
        # In a camera looking toward the bowler the ball may still travel
        # down the image after impact. Require a streak becoming compact,
        # then two much smaller fresh steps with continued motion.
        after = [y[4]-y[3], y[5]-y[4]]
        if (min(after) < .12*scale or max(after) > .34*min(speed, fall[-1])
                or speed < 1.5*scale or h[3] > 1.25*w[3]
                or sum(h[i] >= 1.3*w[i] for i in (0,1,2)) < 2
                or min(h[1], h[2]) < .85*h[3] or max(h[1], h[2]) < 1.35*h[3]
                or not any(s["detector_id"] is not None for s in group[3:5])):
            return None
        method = "visual-slowdown"
        note = ("The descending streak shortened to a compact ball and slowed over two distinct exposures. "
                "The estimate uses both detector boxes and local image measurements.")
        spread = max(scale, .5*fall[-1], abs(x[5]-x[3]))
        interval = [frame, frames[4]-1]
    # Keep the previous observed point's uncertainty even if the actual
    # contact is a little above or below the measured lower edge.
    supported = max(s.get("detector_confidence") or 0 for s in group[3:5]) >= .3
    score = .60 if not rise and supported else .38
    return dict(track_id=pivot["id"], frame=frame, point=[x[3], y[3]+h[3]/2],
                contact_frame_float=float(frame), frame_interval=interval,
                contact_uncertainty_px=round(spread, 2), observed_at_frame=True,
                status="candidate", method=method, score=score, _rank=score,
                evidence_frames=frames, note=note)


def visual_turns(rows, fps, *, latest_only=False):
    """Use the same source positions for camera inference and saved replay."""
    paths, ids = {}, {}
    for row in rows:
        for o in row.get("observations", []):
            if "path_id" in o:
                ids[o["id"]] = o["path_id"]
        sample = row.get("flight")
        if sample and not sample["held"]:
            # After a capture gap the detector may retain its ID. Never fit
            # one visual turn across two independently seeded searches.
            paths.setdefault((sample["id"], sample.get("segment")), []).append(sample)
    for (identity, _), points in paths.items():
        if latest_only and points[-1]["frame"] != rows[-1]["frame"]:
            continue
        ends = [len(points)] if latest_only else range(5, len(points)+1)
        for end in ends:
            event = _turn(points[max(0,end-7):end], fps)
            if event:
                event["track_id"] = ids.get(identity, identity)
                yield event


def lost_approaches(rows, fps, cal):
    """Identify an interrupted descent without assuming where it landed."""
    tracks, ids = {}, {}
    for row in rows:
        for obs in row.get("observations", []):
            ids[obs["id"]] = obs.get("path_id", obs["id"])
        p = row.get("flight")
        if p and not p["held"]:
            history = tracks.get(p["id"])
            if history and p.get("segment") != history[-1].get("segment"):
                history.clear()
            tracks.setdefault(p["id"], []).append(p)
    for identity, points in tracks.items():
        last = points[-5:]
        # By definition the detector may already be missing the final
        # positions. Allow recent anchors just before those five exposures
        # for a warning only, while still requiring two in the descent.
        if (len(last) < 5 or last[-1]["frame"]-last[0]["frame"] > .3*fps
                or sum(p["detector_id"] is not None for p in last) < 2
                or sum(p["detector_id"] is not None and last[-1]["frame"]-p["frame"] <= .3*fps
                       for p in points[-7:]) < 3):
            continue
        x, y, w, h = zip(*(s["spot"] for s in last))
        scale = max(w[-1], h[-1])
        if (min(np.diff(y)) < .45*scale or y[-1]-y[0] < 4*scale
                or y[-1]-y[-2] < .8*scale or abs(x[-1]-x[0]) > y[-1]-y[0]):
            continue
        if cal:
            ground = cal.normalized_ground_contact([x[-1],y[-1]])
            if ground is None or not (0 <= ground[1] <= 1 and -.25 <= ground[0] <= 1.25):
                continue
        yield dict(track_id=ids.get(identity, identity), last_frame=last[-1]["frame"])
