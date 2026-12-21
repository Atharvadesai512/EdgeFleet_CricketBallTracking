"""Bounded small-ball search: full view, predicted crop, motion-proposed crops.

Motion/colour only select where YOLO looks. They never create ball detections.
All returned boxes are YOLO measurements in source-image coordinates.
"""
from __future__ import annotations

from collections import Counter
import math
import json

import cv2
import numpy as np

from .detector import Detection
from .ball_appearance import rejection_reason
from .temporal_detector import TemporalDetector


def merge_detections(detections: list[Detection]) -> list[Detection]:
    """Suppress repeated measurements of the same ball at different scales."""
    kept = []
    for d in sorted(detections, key=lambda item: item.conf, reverse=True):
        duplicate = False
        for k in kept:
            intersection = max(0, min(d.x2, k.x2)-max(d.x1, k.x1)) * max(0, min(d.y2, k.y2)-max(d.y1, k.y1))
            overlap = intersection / max(1, d.area + k.area - intersection)
            if overlap > .25 or np.linalg.norm(d.center-k.center) < min(d.width, d.height, k.width, k.height)*.6:
                duplicate = True
                break
        if not duplicate:
            kept.append(d)
    return kept


def crop_bounds(center, side, width, height):
    side = min(int(side), max(width, height))
    left = max(0, min(width-side, round(float(center[0])-side/2)))
    top = max(0, min(height-side, round(float(center[1])-side/2)))
    return left, top, min(width, left+side), min(height, top+side)


def accelerating_target(track):
    """Second motion hypothesis for a short loss during an accelerating descent.

    Three independent steps must agree. Extrapolation can aim a crop and
    gate an actual detection but can never extend a measurement trail.
    """
    if not 1 <= track.missed <= 3 or len(track.trail) < 4 or not track.confirmed:
        return None
    a, b, c, last = track.trail[-4:]
    if last[0]-a[0] != 3:
        return None
    steps = np.diff(np.array((a, b, c, last))[:, 1:], axis=0)
    size = max(3., min(track.detection.width, track.detection.height))
    if min(steps[:, 1]) < .18*size or max(steps[:, 1]) > 4*size:
        return None
    changes = np.diff(steps, axis=0)
    if min(changes[:, 1]) < 0 or np.ptp(steps[:, 0]) > size:
        return None
    acceleration = changes.mean(axis=0)
    if not .07*size <= acceleration[1] <= .85*size:
        return None
    if changes[0, 0]*changes[1, 0] <= 0:
        acceleration[0] = 0
    dt = track.missed + 1
    # Bound the extra search displacement even for a noisy four-point fit.
    residual = (steps[-1]-track.velocity)*dt + .5*dt*(dt+1)*acceleration
    residual *= min(1., 3*size/max(.01, float(np.linalg.norm(residual))))
    return track.center + dt*track.velocity + residual


class AdaptiveBallSearch:
    def __init__(self, detector, color_mode="lime", enabled=True, release_point=None, recovery=None, flight_net=None):
        self.detector = detector
        self.flight_net=flight_net
        self.recovery = recovery
        self.color_mode = color_mode
        self.enabled = enabled
        self.previous_gray = None
        self.stats = Counter()
        model = getattr(getattr(detector, "primary", detector), "temporal_model", None)
        self.temporal = TemporalDetector(model, color_mode) if enabled and isinstance(model, dict) else None
        self.proposals = []
        self.release_point = np.asarray(release_point,dtype=float) if release_point is not None else None

    def _motion_proposals(self, frame, *, search=True):
        if self.color_mode != "lime":
            return []
        height, width = frame.shape[:2]
        scale = min(1., 960/width)
        small = cv2.resize(frame, (round(width*scale), round(height*scale))) if scale < 1 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        previous, self.previous_gray = self.previous_gray, gray
        if not search or previous is None or previous.shape != gray.shape:
            return []
        delta = cv2.absdiff(gray, previous)
        # A camera cut or large pan is not evidence of a moving ball.
        if cv2.countNonZero(cv2.compare(delta, 18, cv2.CMP_GT)) > .25*delta.size:
            return []
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = cv2.bitwise_and(cv2.inRange(hsv, (22, 65, 110), (70, 255, 255)),
                               cv2.compare(delta, 12, cv2.CMP_GT))
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
        if count <= 1:
            return []
        # Moving turf can generate thousands of components. Accumulate
        # brightness on the masked pixels once instead of slicing every blob.
        w, h, area = stats[:, 2:].T
        valid = ((area >= 2) & (area <= 160) & (w <= 28) & (h <= 28)
                 & (5*w >= h) & (w <= 5*h))
        valid[0] = False
        indices = np.flatnonzero(valid)
        if not indices.size:
            return []
        x, y = cv2.findNonZero(mask).reshape(-1, 2).T
        sums = np.bincount(labels[y, x], weights=hsv[y, x, 2], minlength=count)
        sizes = area[indices]
        scores = (sums[indices]/sizes * np.sqrt(sizes.astype(float))
                  * (sizes/(w[indices]*h[indices])))
        result = []
        # Focus the limited crop budget on compact movers. Each delta
        # includes both a departing and arriving object, so permit two
        # ball-sized patches but skip broad motion from players and pans.
        moving = cv2.compare(delta, 12, cv2.CMP_GT)
        if self.release_point is not None and np.isfinite(self.release_point).all():
            distances = np.linalg.norm(centers[indices]/scale-self.release_point, axis=1)
            scores *= 1 + 2*np.exp(-np.square(distances/(.18*width)))
        for rank in np.argsort(-scores, kind="stable")[:24]:
            j = indices[rank]
            u, v = map(round, centers[j])
            radius = max(7, int(max(w[j], h[j])*1.5))
            patch = moving[max(0, v-radius):v+radius+1, max(0, u-radius):u+radius+1]
            if cv2.countNonZero(patch) > .3*patch.size:
                continue
            center = centers[indices[rank]]/scale
            if all(np.linalg.norm(center-other) > 100 for other in result):
                result.append(center)
            if len(result) == 2:
                break
        return result

    def _crop(self, frame, center, side, target=None, detector=None, *, mirror=False):
        height, width = frame.shape[:2]
        left, top, right, bottom = crop_bounds(center, side, width, height)
        self.stats["crop_calls"] += 1
        out = []
        patch = frame[top:bottom, left:right]
        if mirror:
            patch = cv2.flip(patch, 1)
        for d in (detector or self.detector).detect(patch, imgsz=416):
            # Ignore clipped fragments at crop boundaries.
            cx, cy = d.center
            if not (2 < cx < right-left-2 and 2 < cy < bottom-top-2):
                continue
            x1, x2 = (right-d.x2, right-d.x1) if mirror else (d.x1+left, d.x2+left)
            translated = Detection(x1, d.y1+top, x2, d.y2+top, d.conf)
            if target is not None and np.linalg.norm(translated.center-target) > side*.3:
                continue
            out.append(translated)
        return out

    def _tiny_descent(self, frame, primary, raw, accelerated=None):
        """Retry a missed distant ball at higher magnification and opposite orientation."""
        diameter = min(primary.detection.width, primary.detection.height)
        if primary.missed > 2 or diameter > 14 or len(primary.trail) < 4:
            return
        # A repeated exposure zeros out the last step. Estimate across
        # three steps, accounting for missing timestamps in the trail.
        t, x, y = primary.trail[-4]
        velocity = (primary.center - [x, y]) / max(1, primary.trail[-1][0]-t)
        if velocity[1] < max(1.5, .2*diameter):
            return
        predicted = (primary.center + (primary.missed+1) * velocity
                     if accelerated is None else accelerated)
        radius = max(8, diameter * 1.2, np.linalg.norm(velocity))
        if any(np.linalg.norm(d.center-predicted) < radius for d in raw):
            return
        self.stats["tiny_descent_calls"] += 1
        side = np.clip(11*diameter, 112, 160)
        boxes = self._crop(frame, predicted, side, target=predicted, mirror=True)
        valid = [d for d in boxes if d.conf >= .1 and .4*diameter <= min(d.width, d.height) <= 2*diameter
                 and np.linalg.norm(d.center-predicted) < radius
                 and d.center[1] > primary.center[1]+.1*diameter]
        if len(valid) == 1:
            self.stats["tiny_descent_hits"] += 1
            raw.append(valid[0])

    def _recover_motion(self, frame, primary, target, side, raw):
        """Ask the second detector only about a missing, established moving ball."""
        speed = float(np.linalg.norm(primary.velocity))
        if primary.missed > 1 or speed < max(2., primary.detection.width * .25):
            return
        radius = max(12., primary.detection.width, speed * 1.25)
        if any(np.linalg.norm(d.center - target) <= radius for d in raw):
            return
        self.stats["recovery_detector_calls"] += 1
        measured = self._crop(frame, target, side, target=target, detector=self.recovery)
        valid = [d for d in measured if d.conf >= .2 and np.linalg.norm(d.center-target) <= radius
                 and .2 <= d.area / max(1., primary.detection.area) <= 5]
        if valid:
            raw.append(min(valid, key=lambda d: np.linalg.norm(d.center-target)))
            self.stats["recovery_candidates"] += 1

    def detect(self, frame, tracker, *, before_release=None):
        self.proposals = []
        if not self.enabled:
            self.stats["full_frame_calls"] += 1
            return self.detector.detect(frame)
        index = tracker.frame_index + 1
        primary = next((t for t in tracker.tracks if t.track_id == tracker.primary_id), None)
        proposals = self._motion_proposals(frame, search=index % 2 == 0 and (primary is None or primary.missed))
        # Search every source frame. Once acquired, most frames use a smaller
        # crop; periodic full scans still see shots outside the predicted crop.
        full_scan = primary is None or primary.missed > 0 or index % 3 == 0
        raw = []
        if full_scan:
            self.stats["full_frame_calls"] += 1
            if self.temporal is not None or self.flight_net is not None:
                raw, self.proposals = self.detector.detect_with_proposals(frame)
            else:
                raw = self.detector.detect(frame)
        # A calibrated release area gives the detector a larger view of a
        # distant ball without accepting colour-only blobs as measurements.
        if before_release is not None and primary is None and index % 3 == 0:
            before_release()
        if (self.release_point is not None and primary is None and index % 3 == 0
                and np.isfinite(self.release_point).all()
                and not any(np.linalg.norm(d.center-self.release_point) < 32 for d in raw)):
            self.stats["release_crop_calls"] += 1
            raw.extend(self._crop(frame,self.release_point,416))
        # Static logos accumulate many hits. Prefer a moving, recently seen
        # pair over a long-lived stationary object when aiming the next crop.
        target_track = primary or max(
            (t for t in tracker.tracks if t.hits >= 2 and t.missed <= 1 and not tracker._stationary(t)),
            key=lambda t: (np.linalg.norm(t.velocity) >= max(2, .25*t.detection.width),
                           -t.missed, t.hits, t.detection.conf), default=None)
        if target_track is not None:
            target = target_track.center + target_track.velocity*(target_track.missed+1)
            accelerated = accelerating_target(primary) if primary is not None else None
            if accelerated is not None:
                self.stats["accelerated_searches"] += 1
                target = accelerated
            nearby = any(np.linalg.norm(d.center-target) < max(20, np.linalg.norm(target_track.velocity))
                         and d.conf >= .25 for d in raw)
            if not nearby:
                side = np.clip(max(target_track.detection.width, target_track.detection.height)*12
                               + np.linalg.norm(target_track.velocity)*4, 192, 768)
                if (primary is not None and primary.missed >= 2
                        and 0 < primary.velocity[1] < .75*primary.detection.height):
                    # Velocity alone undershoots an accelerating descent.
                    # Widen the same search as prediction uncertainty grows.
                    side = min(768, side * min(2., 1 + .25 * primary.missed))
                raw.extend(self._crop(frame, target, side))
                # A fast approaching ball can shrink abruptly in the crop
                # when its motion blur disappears. Retry at native view only
                # on an established descent that the crop failed to measure.
                if (not full_scan and not raw and primary is not None
                        and primary.velocity[1] > max(4, primary.detection.height * .6)):
                    self.stats["full_frame_calls"] += 1
                    raw.extend(self.detector.detect(frame))
                if self.recovery is not None and primary is not None:
                    self._recover_motion(frame, primary, target, side, raw)
                if primary is not None:
                    self._tiny_descent(frame, primary, raw, accelerated)
            # At contact the outgoing ball may be on the opposite side of
            # the last measurement from the old velocity prediction.
            if primary is not None and (primary.missed or not raw):
                side=np.clip(max(primary.detection.width,primary.detection.height)*12+
                             np.linalg.norm(primary.velocity)*3,224,640)
                # A strong matching detection already resolves the loss. Do
                # not spend another crop on the old location in that case.
                resolved = any(d.conf >= .40 and .4 <= d.area/max(1.,primary.detection.area) <= 2.5
                               and np.linalg.norm(d.center-target) < max(8.,primary.detection.width)
                               for d in raw)
                if np.linalg.norm(target-primary.center)>side*.15 and not resolved:
                    self.stats["turn_recovery_calls"]+=1
                    raw.extend(self._crop(frame,primary.center,side))
        # Bound discovery overhead: at most two 416px searches every other
        # frame, only while no confirmed primary ball is visible.
        if (primary is None or primary.missed) and index % 2 == 0:
            for center in proposals:
                if any(np.linalg.norm(d.center-center) < 50 and d.conf >= .15 for d in raw):
                    continue
                self.stats["motion_proposals"] += 1
                raw.extend(self._crop(frame, center, 224, target=center))
        return merge_detections(raw)


def recover_track_onsets(source, trace_path, search, confirmed_ids, fps, cancelled):
    """Look backwards briefly from confirmed paths, using new YOLO measurements.

    This is an offline crop pass, not interpolated or guessed ball positions.
    Stop after two consecutive misses or a quarter second, whichever comes first.
    """
    rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    if not rows or not confirmed_ids:
        return 0
    by_frame = {row["frame"]: row for row in rows}
    starts = {}
    for row in rows:
        for observation in row["observations"]:
            if observation["id"] in confirmed_ids and observation.get("search") != "temporal_yolo":
                starts.setdefault(observation["id"], []).append((row["frame"], observation))
    capture = cv2.VideoCapture(str(source))
    recovered = 0
    try:
        if not capture.isOpened():
            raise ValueError("Cannot reopen clip for release recovery")
        for identity, points in starts.items():
            if cancelled.is_set() or len(points) < 3:
                continue
            (first, item), (second, other) = points[:2]
            box = item["box"]
            center = np.array([(box[0]+box[2])/2, (box[1]+box[3])/2])
            other_box = other["box"]
            next_center = np.array([(other_box[0]+other_box[2])/2, (other_box[1]+other_box[3])/2])
            velocity = (next_center-center)/max(1, second-first)
            last_frame, misses = first, 0
            for index in range(first-1, max(rows[0]["frame"]-1, first-round(fps*.25)-1), -1):
                if cancelled.is_set() or misses >= 2:
                    break
                row = by_frame[index]
                if row["primary_id"] not in (None, identity):
                    break
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok:
                    break
                predicted = center-velocity*(last_frame-index)
                candidates = search._crop(frame, predicted, 224)
                gate = max(16, min(48, np.linalg.norm(velocity)*2+12))
                accepted = [d for d in candidates if np.linalg.norm(d.center-predicted) <= gate
                            and rejection_reason(frame, d, search.color_mode) is None]
                if not accepted:
                    misses += 1
                    continue
                detection = min(accepted, key=lambda d: np.linalg.norm(d.center-predicted))
                velocity = .35*velocity + .65*(center-detection.center)/(last_frame-index)
                center, last_frame, misses = detection.center, index, 0
                row["observations"].append({"id": identity, "box": list(detection.box),
                                            "confidence": detection.conf, "search": "backward_crop"})
                row["detections"].append({**detection.to_dict(), "rejected": None, "search": "backward_crop"})
                recovered += 1
    finally:
        capture.release()
    temporary = trace_path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf-8")
    temporary.replace(trace_path)
    return recovered


def recover_track_ends(source,trace_path,search,visible_ids,fps,cancelled):
    """Bounded forward YOLO search for outgoing flight; confirm new runs first."""
    from .tracklet_linking import path_id,primary_path
    rows=[json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    if not rows or not visible_ids: return 0
    by_frame={r["frame"]:r for r in rows};paths={}
    for row in rows:
        for item in row["observations"]:
            if path_id(item) in visible_ids and item.get("search") != "temporal_yolo":
                paths.setdefault(path_id(item),[]).append((row["frame"],item))
    capture=cv2.VideoCapture(str(source));recovered=0
    try:
        if not capture.isOpened(): raise ValueError("Cannot reopen clip for shot recovery")
        for identity,points in paths.items():
            if len(points)<3 or cancelled.is_set(): continue
            last,item=points[-1];previous,prior=points[-2]
            box=item["box"];center=np.array([(box[0]+box[2])/2,(box[1]+box[3])/2])
            prior_box=prior["box"];prior_center=np.array([(prior_box[0]+prior_box[2])/2,(prior_box[1]+prior_box[3])/2])
            velocity=(center-prior_center)/max(1,last-previous)
            diameter=max(box[2]-box[0],box[3]-box[1]);last_frame=last;misses=0;pending=[]
            capture.set(cv2.CAP_PROP_POS_FRAMES,last+1)
            for index in range(last+1,min(rows[-1]["frame"],last+max(3,round(fps*.3)))+1):
                if cancelled.is_set() or misses>=2: break
                row=by_frame[index]
                if primary_path(row) not in (None,identity): break
                ok,frame=capture.read()
                if not ok: break
                predicted=center+velocity*(index-last_frame)
                side=float(np.clip(diameter*12+np.linalg.norm(velocity)*3,224,640))
                candidates=search._crop(frame,predicted,side)
                if not candidates or misses:
                    candidates.extend(search._crop(frame,center,side))
                gate=min(frame.shape[1]*.18,max(24,np.linalg.norm(velocity)*(index-last_frame)*2.5+diameter*2))
                accepted=[d for d in merge_detections(candidates) if rejection_reason(frame,d,search.color_mode) is None
                          and np.linalg.norm(d.center-center)<=gate
                          and max(d.area,(box[2]-box[0])*(box[3]-box[1]))/max(1,min(d.area,(box[2]-box[0])*(box[3]-box[1])))<=5]
                if not accepted:
                    misses+=1;continue
                detection=min(accepted,key=lambda d:np.linalg.norm(d.center-predicted)/max(1,gate)-.1*d.conf)
                measured=(detection.center-center)/(index-last_frame)
                turned=np.dot(measured,velocity)<0
                velocity=measured if turned else .25*velocity+.75*measured
                center,last_frame,misses=detection.center,index,0
                pending.append((index,detection))
            # A single false positive cannot extend an established flight.
            if len(pending)<3 or max(d.conf for _,d in pending)<.30:
                continue
            movement=np.array([d.center for _,d in pending])
            if np.linalg.norm(movement[-1]-movement[0])<max(4,diameter*.5): continue
            for index,d in pending:
                row=by_frame[index]
                row["observations"].append({"id":item["id"],"path_id":identity,"box":list(d.box),
                                            "confidence":d.conf,"search":"forward_crop"})
                row["detections"].append({**d.to_dict(),"rejected":None,"search":"forward_crop"})
                row["primary_path_id"]=identity;recovered+=1
    finally: capture.release()
    temporary=trace_path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")
    temporary.replace(trace_path)
    return recovered
