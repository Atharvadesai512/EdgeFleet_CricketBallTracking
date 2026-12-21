"""Offline ball-trajectory display, separate from raw YOLO measurements.

Constant-velocity Kalman filtering followed by Rauch--Tung--Striebel smoothing.
Tracks are split at long gaps and supported direction changes. Short, bounded
interpolations are explicitly tagged; nothing is extrapolated outside a track.
"""
from __future__ import annotations

import math
import numpy as np
from .tracklet_linking import path_id


def _center(item):
    x1, y1, x2, y2 = item["box"]
    return np.array([(x1+x2)/2, (y1+y2)/2], dtype=float)


def _remove_spikes(points, width):
    """Reject isolated excursions only when motion on both sides agrees.

    A genuine reversal must not be removed just because it is a sharp corner.
    Endpoints and points without corroborating neighbours are retained.
    """
    removed = set()
    for i in range(2, len(points)-2):
        a, b, p, c, d = points[i-2:i+3]
        before = (_center(b[1])-_center(a[1]))/(b[0]-a[0])
        after = (_center(d[1])-_center(c[1]))/(d[0]-c[0])
        speed1, speed2 = np.linalg.norm(before), np.linalg.norm(after)
        if min(speed1, speed2) < 2 or np.dot(before, after) < .85*speed1*speed2:
            continue
        expected = _center(b[1]) + (_center(c[1])-_center(b[1]))*(p[0]-b[0])/(c[0]-b[0])
        diameter = max(p[1]["box"][2]-p[1]["box"][0], p[1]["box"][3]-p[1]["box"][1])
        residual = np.linalg.norm(_center(p[1])-expected)
        departure = np.linalg.norm(_center(p[1])-_center(b[1]))
        arrival = np.linalg.norm(_center(c[1])-_center(p[1]))
        direct = np.linalg.norm(_center(c[1])-_center(b[1]))
        if residual > max(width*.015, diameter*1.5) and direct < .65*(departure+arrival):
            removed.add(p[0])
    return [p for p in points if p[0] not in removed], removed


def _turns(points):
    cuts = []
    for i in range(2, len(points)-2):
        before = (_center(points[i][1])-_center(points[i-2][1]))/(points[i][0]-points[i-2][0])
        after = (_center(points[i+2][1])-_center(points[i][1]))/(points[i+2][0]-points[i][0])
        s1, s2 = np.linalg.norm(before), np.linalg.norm(after)
        if min(s1, s2) < 3:
            continue
        # Corroborate a turn with the immediate directions. A single noisy
        # measurement should not split every local smoothing window.
        incoming = _center(points[i][1])-_center(points[i-1][1])
        outgoing = _center(points[i+1][1])-_center(points[i][1])
        cosine = np.dot(before, after)/(s1*s2)
        immediate = np.dot(incoming, outgoing)/max(1, np.linalg.norm(incoming)*np.linalg.norm(outgoing))
        if cosine < math.cos(math.radians(45)) and immediate < math.cos(math.radians(40)):
            if not cuts or i-cuts[-1] >= 3:
                cuts.append(i)
    return cuts


def _smooth_segment(points):
    first, last = points[0][0], points[-1][0]
    measurements = {frame: item for frame, item in points}
    transition = np.eye(4)
    transition[0,2] = transition[1,3] = 1
    observation = np.eye(4)[:2]
    # White acceleration noise for [x,y,vx,vy], in pixels per source frame.
    process = np.array([[.25,0,.5,0], [0,.25,0,.5], [.5,0,1,0], [0,.5,0,1]])*6.25
    velocity = (_center(points[1][1])-_center(points[0][1]))/(points[1][0]-first) if len(points)>1 else np.zeros(2)
    state = np.r_[_center(points[0][1]), velocity]
    covariance = np.diag([25.,25.,100.,100.])
    predicted, predicted_cov, filtered, filtered_cov = [], [], [], []
    for frame in range(first, last+1):
        if frame != first:
            state = transition@state
            covariance = transition@covariance@transition.T + process
        predicted.append(state.copy()); predicted_cov.append(covariance.copy())
        if frame in measurements:
            item = measurements[frame]
            x1,y1,x2,y2 = item["box"]
            sigma = np.clip(.15*math.sqrt(max(1,(x2-x1)*(y2-y1)))+3*(1-item["confidence"]), 1.5, 10)
            noise = np.eye(2)*sigma**2
            innovation = observation@covariance@observation.T+noise
            gain = np.linalg.solve(innovation, observation@covariance).T
            state += gain@(_center(item)-observation@state)
            residual = np.eye(4)-gain@observation
            covariance = residual@covariance@residual.T+gain@noise@gain.T
        filtered.append(state.copy()); filtered_cov.append(covariance.copy())
    smoothed = np.array(filtered)
    for index in range(len(filtered)-2, -1, -1):
        gain = np.linalg.solve(predicted_cov[index+1], transition@filtered_cov[index]).T
        smoothed[index] += gain@(smoothed[index+1]-predicted[index+1])
    # Anchor each segment's ends. A bounce shared by two segments stays a cusp.
    smoothed[0,:2] = _center(points[0][1]); smoothed[-1,:2] = _center(points[-1][1])
    return [(frame, smoothed[frame-first,:2], measurements.get(frame)) for frame in range(first,last+1)]


def build_trajectories(rows, confirmed_ids, fps, width):
    grouped = {}
    for row in rows:
        for item in row["observations"]:
            if path_id(item) in confirmed_ids:
                grouped.setdefault(path_id(item), []).append((row["frame"], item))
    result, spikes, rejected_points = {}, 0, {}
    max_step = max(2, round(fps*.12)+1)
    for identity, points in grouped.items():
        points = sorted(dict(points).items())
        chunks, current = [], []
        for point in points:
            if current and point[0]-current[-1][0] > max_step:
                chunks.append(current); current = []
            current.append(point)
        if current:
            chunks.append(current)
        segment_id = 0
        for chunk in chunks:
            clean, rejected = _remove_spikes(chunk, width)
            spikes += len(rejected)
            for frame,item in chunk:
                if frame in rejected:
                    rejected_points[(frame,identity)] = item
            # Removing a spike must not create a new overlong interpolated gap.
            cuts = [i for i in range(1,len(clean)) if clean[i][0]-clean[i-1][0] > max_step]
            sections = [clean[a:b] for a,b in zip([0]+cuts, cuts+[len(clean)])]
            for section in sections:
                boundaries = _turns(section)
                starts, ends = [0]+boundaries, [i+1 for i in boundaries]+[len(section)]
                for start,end in zip(starts,ends):
                    part = section[start:end]
                    for frame, point, item in _smooth_segment(part):
                        result[(frame,identity)] = {"frame":frame, "id":identity,
                            "point":[float(point[0]),float(point[1])], "segment":segment_id,
                            "kind":"smoothed_measurement" if item else "interpolated",
                            "raw_point": _center(item).tolist() if item else None}
                    segment_id += 1
    for (frame,identity),item in rejected_points.items():
        if (frame,identity) not in result:
            result[(frame,identity)] = {"frame":frame,"id":identity,"point":None,"segment":-1,
                                      "kind":"rejected","raw_point":_center(item).tolist()}
    return result, {"interpolated_positions":sum(p["kind"]=="interpolated" for p in result.values()),
                    "rejected_trajectory_spikes":spikes, "smoother":"segmented-kalman-rts-v1"}
