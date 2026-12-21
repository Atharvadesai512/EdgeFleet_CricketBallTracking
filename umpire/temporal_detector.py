"""Score small YOLO proposals using local appearance and consecutive exposures."""
from __future__ import annotations

from collections import deque
from functools import lru_cache
import json
import logging
import math
from pathlib import Path

import cv2
import numpy as np

from .annotation_store import source_key
from .ball_appearance import rejection_reason


@lru_cache(maxsize=1)
def load_model():
    path = Path(__file__).with_name("temporal_model.json")
    if not path.is_file():
        return None
    try:
        model = json.loads(path.read_text(encoding="utf-8"))
        parameters = [model["intercept"], *model["coefficients"]]
        if (model["version"] != 2 or not isinstance(model["checkpoint"], str)
                or len(parameters) != 8 or not all(math.isfinite(x) for x in parameters)):
            raise ValueError("Incompatible motion model")
        return model
    except (KeyError, OSError, TypeError, ValueError, OverflowError):
        logging.getLogger(__name__).warning("Motion scorer unavailable, using primary detector", exc_info=True)
        return None


def model_for(checkpoint):
    model = load_model()
    if model and checkpoint.is_file() and model["checkpoint"] == source_key(checkpoint):
        return model
    return None


def features(frame, previous, older, detection):
    """Translation and colour independent. Only inspect pixels near the box."""
    x, y, r, b = map(round, detection.box)
    w, h = r-x, b-y
    size = min(w, h)
    margin = max(3, size//2)
    if (size < 3 or max(w, h) > min(2.6*size, 56) or x < margin or y < margin
            or r+margin > frame.shape[1] or b+margin > frame.shape[0]):
        return None
    roi = np.s_[y-margin:b+margin, x-margin:r+margin]
    inner = np.s_[margin:-margin, margin:-margin]
    now = frame[roi]
    diff = cv2.min(cv2.absdiff(now, previous[roi]), cv2.absdiff(now, older[roi]))
    change = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    core = change[inner]
    area = core.size
    ring_area = change.size-area
    moving = cv2.countNonZero(cv2.compare(core, 18, cv2.CMP_GT))
    outside = cv2.countNonZero(cv2.compare(change, 18, cv2.CMP_GT))-moving
    # Absolute ball-to-background brightness was camera-dependent. Measure
    # variation within the box and motion relative to earlier exposures.
    _, std = cv2.meanStdDev(cv2.cvtColor(now[inner], cv2.COLOR_BGR2GRAY))
    mass = cv2.moments(core)
    shift = math.hypot((mass["m10"]/max(1, mass["m00"])-(w-1)/2)/w,
                       (mass["m01"]/max(1, mass["m00"])-(h-1)/2)/h)
    return (moving/area, outside/ring_area, mass["m00"]/area/255, float(core.max())/255,
            std.item()/255, shift, size/max(w, h))


class TemporalDetector:
    """A short separate track of real YOLO boxes, never synthetic positions.

    It cannot steer the primary crop or become a source of training labels.
    The negative ID namespace keeps its evidence separate from ordinary
    tracker assignments and offline tracklet linking.
    """

    def __init__(self, model, color_mode="any"):
        self.model = model
        self.color_mode = color_mode
        self.identity = 0
        self.samples = deque(maxlen=24)
        self.confirmed = False

    @staticmethod
    def _size(d):
        return min(d.width, d.height)

    def _matches(self, index, candidate):
        frame, prev, _ = self.samples[-1]
        dt = index-frame
        size = self._size(prev)
        if not .55*size <= self._size(candidate) <= 1.8*size:
            return False
        velocity = (candidate.center-prev.center)/dt
        speed = math.hypot(*velocity)
        if not max(1.5, .15*size) <= speed <= 4*size:
            return False
        if len(self.samples) == 1:
            return True
        t, earlier, _ = self.samples[-2]
        old = (prev.center-earlier.center)/(frame-t)
        return (velocity@old > .65*speed*math.hypot(*old)
                and math.hypot(*(velocity-old)) <= max(.5*size, .6*speed))

    def update(self, index, frame, previous, older, proposals):
        if (self.samples and (index <= self.samples[-1][0] or index-self.samples[-1][0] > 2)
                or older is None or previous is None):
            self.samples.clear()
            self.confirmed = False
        if older is None or previous is None:
            return None
        choices = []
        for d in proposals:
            # Corroborate small or weak objects only. Static LED lights and
            # moving player boundaries often outrank the ball in a single view.
            if max(d.width, d.height) > min(40, .045*max(frame.shape[:2])):
                continue
            vector = features(frame, previous, older, d)
            if vector is None:
                continue
            inside, outside, _, peak, _, offset, _ = vector
            if inside < .1 or outside > .14 or peak < .18 or offset > .25:
                continue
            logit = self.model["intercept"] + sum(a*b for a,b in zip(self.model["coefficients"], vector))
            if logit >= 0 and not rejection_reason(frame, d, self.color_mode, check_confidence=False):
                choices.append((d, float(logit)))
        if not choices:
            return None
        matching = [(d,s) for d,s in choices if self.samples and self._matches(index, d)]
        if not matching:
            self.samples.clear()
            self.confirmed = False
            self.identity -= 1
        possible = matching or choices
        hit, score = max(possible, key=lambda pair: pair[0].conf)
        if any(math.hypot(*(hit.center-d.center)) > .6*self._size(hit) for d, _ in possible):
            return None
        self.samples.append((index, hit, score))
        if len(self.samples) >= 3:
            recent = list(self.samples)[-5:]
            travel = math.hypot(*(recent[-1][1].center-recent[0][1].center))
            if (travel >= max(7, self._size(hit)) and max(d.conf for _, d, _ in recent) >= .03
                    and index-recent[0][0] <= len(recent)):
                self.confirmed = True
        return dict(id=self.identity, box=list(hit.box), confidence=hit.conf, search="temporal_yolo",
                    motion_score=round(1/(1+math.exp(-score)), 4))
