"""Appearance checks for ball detections, independent of pitch geometry."""
from __future__ import annotations

import math
import cv2
import numpy as np

from .detector import Detection


def follows_background(previous,frame,old,detection):
    """Is a moving box locked to its surroundings during a camera pan?"""
    size=min(detection.width,detection.height)
    if size<4 or np.linalg.norm(detection.center-old.center)<max(5,.4*size):
        return False
    side=min(256,round(max(72,5*size)))
    if side<3*size:
        return False

    def patch(image,center):
        tile=cv2.getRectSubPix(image,(side,side),tuple(map(float,center)))
        return cv2.resize(cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY),(72,72))

    a,b=patch(frame,detection.center),patch(previous,old.center)
    # Uniform grass around a moving ball conveys no camera information.
    # Require texture outside the target and agreement across the full crop.
    if max(a[:18].std(),a[-18:].std(),a[:,:18].std(),a[:,-18:].std())<10:
        return False
    _,peak,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(b,a[6:-6,6:-6],cv2.TM_CCOEFF_NORMED))
    if peak<.94 or math.hypot(x-6,y-6)*side/72>.23*size:
        return False
    delta=cv2.absdiff(b[y:y+60,x:x+60],a[6:-6,6:-6])
    return bool(delta.mean()<12 and delta[20:40,20:40].mean()<16)


def isolated_motion(previous, frame, detection, *, require_lime=False):
    """Is the box changing against quiet surroundings, even on bright turf?"""
    x, y, r, b = map(round, detection.box)
    size = min(r-x, b-y)
    pad = max(3, size//2)
    if (size < 5 or max(r-x, b-y) > min(2.5*size, frame.shape[1]*.055)
            or x < pad or y < pad or r+pad > frame.shape[1] or b+pad > frame.shape[0]):
        return False
    region = np.s_[y-pad:b+pad, x-pad:r+pad]
    change = cv2.absdiff(previous[region], frame[region]).max(axis=2)
    core = change[pad:-pad, pad:-pad]
    moving = np.count_nonzero(core > 16)
    surroundings = (np.count_nonzero(change > 16)-moving)/(change.size-core.size)
    if (core.max() < 32 or moving < .15*core.size
            or surroundings >= min(.14, .30*moving/core.size)):
        return False
    if require_lime:
        hsv = cv2.cvtColor(frame[y:b, x:r], cv2.COLOR_BGR2HSV)
        lime = cv2.inRange(hsv, (22, 65, 95), (70, 255, 255))
        return np.count_nonzero((core > 16) & (lime > 0)) >= max(6, .08*core.size)
    return True


def preceding_streak(previous, frame, box):
    """Look one exposure back from a new YOLO hit for an incoming blur.

    A small patch and the *current* foreground contrast define the search.
    This is evidence of direction only, never a detector box or training label.
    """
    if previous is None or previous.shape != frame.shape:
        return None
    x, y, right, bottom = map(round, box)
    w, h = right-x, bottom-y
    size = min(w, h)
    if size < 7 or max(w, h) > min(120, 2*size):
        return None
    left, top = x-2*size, y-3*size
    end, base = right+2*size, bottom+size
    if left < 0 or top < 0 or end > frame.shape[1] or base > frame.shape[0]:
        return None
    now, old = frame[top:base, left:end], previous[top:base, left:end]
    if np.mean(cv2.absdiff(old, now).max(axis=2) > 30) > .4:
        return None
    ring = frame[y-size:bottom+size, x-size:right+size]
    background = np.median(ring.reshape(-1, 3), axis=0).astype(np.float32)
    core = frame[y+h//4:y+3*h//4, x+w//4:x+3*w//4]
    direction = np.median(core.reshape(-1, 3), axis=0).astype(np.float32) - background
    contrast = float(np.linalg.norm(direction))
    if contrast < 30:
        return None
    direction /= contrast
    delta = old.astype(np.float32) - background
    projection = delta @ direction
    energy = np.einsum("ijk,ijk->ij", delta, delta)
    mask = ((projection >= max(10, .36*contrast)) & (projection**2 >= .70*energy)).astype(np.uint8)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    matches = []
    for i in range(1, count):
        l, t, width, height, area = stats[i]
        if (not .3*size <= width <= 1.65*size or not 1.2*size <= height <= 3.5*size
                or not .28*size**2 <= area <= 2.5*size**2 or area < .35*width*height
                or min(l, t) == 0 or l+width >= mask.shape[1] or t+height >= mask.shape[0]):
            continue
        center = centers[i] + (left, top)
        dx, dy = np.array([(x+right)/2, (y+bottom)/2]) - center
        if not .45*size < dy < 2.8*size or abs(dx) > 1.35*size:
            continue
        yy, xx = np.nonzero(labels == i)
        # Require a moving component, elongated in the direction of travel.
        change = projection[yy, xx] - (now[yy, xx]-background) @ direction
        if np.mean(change > max(6., .12*contrast)) < .6:
            continue
        vals, axes = np.linalg.eigh(np.cov([xx, yy]))
        axis = axes[:, -1]
        if (vals[1] < 2.25*vals[0] or abs(axis[1]) < .65
                or abs(axis @ [dx, dy]) < .88*math.hypot(dx, dy)):
            continue
        matches.append(dict(center=center.round(2).tolist(), height=int(height),
                            slope=round(float(axis[0]/axis[1]), 3)))
    return matches[0] if len(matches) == 1 else None


def tiny_turn_patch(previous, detection):
    """Keep only the local patch preceding a tiny, reacquired measurement."""
    size = round(min(detection.width, detection.height))
    if not 6 <= size <= 16 or detection.conf < .2:
        return None
    x, y = map(round, detection.center)
    radius = 2*size
    if x < radius or y < radius or x+radius > previous.shape[1] or y+radius > previous.shape[0]:
        return None
    region = np.s_[y-radius:y+radius, x-radius:x+radius]
    return region, previous[region].copy()


def tiny_turn_point(patch, pivot, following):
    """Review-only evidence of a sub-box turn on uniform turf.

    Look for a compact foreground component in three consecutive exposures.
    The middle one must be centred in the measured box. A crossing, stripe,
    stationary spot, camera cut or an ambiguous neighbour invalidates the cue.
    """
    region, before = patch
    size = before.shape[0]//4
    x, y = region[1].start, region[0].start
    images = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
              for im in (before, pivot[region], following[region])]
    middle = images[1]
    bg = np.median(middle[2*size:])
    if any(np.mean(abs(im-bg) < 10) < .65 for im in images):
        return None
    core = middle[2*size-2:2*size+2, 2*size-2:2*size+2] - bg
    contrast = core.flat[np.argmax(abs(core))]
    if abs(contrast) < 24:
        return None
    positions = []
    for i, im in enumerate(images):
        mask = ((im-bg)*np.sign(contrast) > .4*abs(contrast)).astype(np.uint8)
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
        matches = []
        for k in range(1, count):
            left, top, w, h, area = stats[k]
            if (min(w, h) < 2 or max(w, h) > 1.2*size or area < max(5, .04*size**2)
                    or area > .6*size**2 or area < .4*w*h):
                continue
            dx, dy = centers[k]-2*size
            if i == 1:
                if math.hypot(dx, dy) > .35*size:
                    continue
            elif abs(dx) > .8*size or not -1.45*size < dy < 0:
                continue
            pixels = labels == k
            neighbour = images[0] if i == 1 else middle
            if np.mean(abs(im[pixels]-neighbour[pixels])) < .22*abs(contrast):
                continue
            matches.append((centers[k], int(top+h)))
        if len(matches) != 1:
            return None
        positions.append(matches[0])
    (a, _), (b, bottom), (c, _) = positions
    if (b[1]-a[1] < .4*size or b[1]-c[1] < .22*size
            or abs(b[0]-a[0]) > .65*size or abs(c[0]-b[0]) > .45*size
            or abs(c[0]-2*b[0]+a[0]) > .45*size):
        return None
    return [round(float(x+b[0]), 2), float(y+bottom)]


def visible_lower_edge(frame, box, *, evidence=None):
    """Estimate the exposed ball's lower edge inside a measured YOLO box.

    Use the local colour difference from the turf, independent of ball hue.
    Reject weak contrast, clipped crops, competing blobs and line markings.
    This can refine a trajectory estimate but never establish a ball or turn.
    """
    x, y, right, bottom = (int(round(v)) for v in box)
    w, h = right-x, bottom-y
    pad = max(2, round(min(w, h)*.25))
    if (min(w, h) < 8 or max(w, h) > 180 or x < pad or y < pad
            or right+pad > frame.shape[1] or bottom+pad > frame.shape[0]):
        return None
    patch = frame[y-pad:bottom+pad, x-pad:right+pad]
    ring = np.concatenate((patch[:pad].reshape(-1, 3), patch[-pad:].reshape(-1, 3),
                           patch[pad:-pad, :pad].reshape(-1, 3), patch[pad:-pad, -pad:].reshape(-1, 3)))
    bg = np.median(ring, axis=0).astype(np.float32)
    core = patch[pad+h//3:pad+h-h//3, pad+w//3:pad+w-w//3]
    direction = np.median(core.reshape(-1, 3), axis=0).astype(np.float32) - bg
    contrast = float(np.linalg.norm(direction))
    if contrast < 45:
        return None
    # A white stripe across the box can match the core but continues into
    # the surrounding ring. Require the component to end inside the crop.
    difference = patch.astype(np.float32)-bg
    projection = difference @ (direction / contrast)
    # Discard high-contrast pixels of a different colour, e.g. a painted
    # white line behind a coloured ball. Compare directions in BGR space.
    energy = np.einsum("ijk,ijk->ij", difference, difference)
    mask = ((projection >= .55*contrast) & (projection**2 >= .65*energy)).astype(np.uint8)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    label = labels[pad+h//2, pad+w//2]
    if not label:
        return None
    left, top, width, height, area = stats[label]
    if (min(left, top) == 0 or left+width >= mask.shape[1] or top+height >= mask.shape[0]
            or not .12 <= area/(w*h) <= .93 or width < w*.35 or height < h*.35
            or abs(centers[label, 0]-pad-w/2) > w*.22
            or abs(centers[label, 1]-pad-h/2) > h*.22 or area < mask.sum()*.65):
        return None
    ys, xs = np.nonzero(labels == label)
    # Suppress isolated low pixels and use the base of a slanted blur.
    edge = np.partition(ys, int(.97*len(ys)))[int(.97*len(ys))]
    base = xs[ys >= edge-max(1, height*.2)]
    if evidence is not None:
        # The signed tilt of a streak changes at a real vertical turn.
        # Measure the same segmented pixels already used to locate its base.
        m = cv2.moments((labels == label).astype(np.uint8), binaryImage=True)
        evidence.update(tilt=round(m["mu11"]/math.sqrt(max(1., m["mu20"]*m["mu02"])), 4),
                        spread=round(math.sqrt((m["mu20"]+m["mu02"])/m["m00"]), 3),
                        contrast=round(contrast, 2))
    return [round(float(x-pad+base.mean()), 2), float(y-pad+edge)]


def rejection_reason(frame: np.ndarray, detection: Detection, color_mode: str,
                     motion_supported: bool = False, *, check_confidence=True) -> str | None:
    """Reject weak/implausible boxes and, optionally, non-lime foreground.

    Colour alone cannot distinguish a tennis ball from turf. In lime mode a
    matching region must also stand out from its immediate surroundings.
    """
    if check_confidence and detection.conf < 0.10:
        return "confidence"
    height, width = frame.shape[:2]
    if detection.width < 2 or detection.height < 2:
        return "size"
    if not 0.22 <= detection.width / detection.height <= 4.5:
        return "shape"
    if detection.area > width * height * 0.03:
        return "size"
    if color_mode == "any":
        return None
    if color_mode != "lime":
        raise ValueError("Unknown ball colour mode")

    x1, y1 = max(0, math.floor(detection.x1)), max(0, math.floor(detection.y1))
    x2, y2 = min(width, math.ceil(detection.x2)), min(height, math.ceil(detection.y2))
    if x2 <= x1 or y2 <= y1:
        return "bounds"
    pad = max(4, round(max(x2 - x1, y2 - y1) * 0.75))
    left, top = max(0, x1-pad), max(0, y1-pad)
    right, bottom = min(width, x2+pad), min(height, y2+pad)
    hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    # OpenCV hue runs from 0 to 179. Include yellow-green tennis balls in
    # sunlight and greener versions in shade; do not require an exact hue.
    lime = ((hsv[..., 0] >= 22) & (hsv[..., 0] <= 70)
            & (hsv[..., 1] >= 65) & (hsv[..., 2] >= 95))
    inside = np.zeros(lime.shape, dtype=bool)
    inside[y1-top:y2-top, x1-left:x2-left] = True
    ring = ~inside
    fraction=float(np.mean(lime[inside]))
    if fraction < 0.20:
        # Fast blur occupies only part of a YOLO box. Allow a smaller bright
        # lime core only along an established moving track, never for births.
        supported=(motion_supported and detection.conf>=.30 and fraction>=.06 and np.any(ring)
                   and np.percentile(hsv[...,2][inside & lime],75)-np.median(hsv[...,2][ring])>=12)
        if not supported:
            return "colour"
    if np.any(ring) and np.mean(lime[ring]) > 0.35:
        foreground = np.percentile(hsv[..., 2][inside & lime], 75)
        background = np.median(hsv[..., 2][ring])
        if foreground - background < 10 and not (motion_supported and detection.conf >= .20):
            return "turf_contrast"
    return None
