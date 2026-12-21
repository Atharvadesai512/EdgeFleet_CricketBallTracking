"""Small 2-D geometry helpers (image space) used by the umpire pipeline.

All functions are plain numpy/OpenCV maths on pixel coordinates.  Lines are
stored as ``(nx, ny, c)`` with a *unit* normal, so ``nx*x + ny*y + c`` is the
signed distance in pixels (positive on the normal's side).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

Point = Sequence[float]


def as_point(p: Point) -> np.ndarray:
    return np.asarray(p, dtype=float).reshape(2)


def line_from_points(a: Point, b: Point) -> np.ndarray:
    """Unit-normal line through ``a`` and ``b``: ``n . p + c = 0``."""
    a = as_point(a)
    b = as_point(b)
    d = b - a
    if math.hypot(d[0], d[1]) < 1e-9:
        raise ValueError("degenerate line: the two points are identical")
    n = np.array([-d[1], d[0]], dtype=float)
    n /= np.linalg.norm(n)
    c = -float(n @ a)
    return np.array([n[0], n[1], c], dtype=float)


def signed_distance(line: np.ndarray, p: Point) -> float:
    """Signed pixel distance from ``p`` to ``line`` (positive along the normal)."""
    p = as_point(p)
    return float(line[0] * p[0] + line[1] * p[1] + line[2])


def segment_length(a: Point, b: Point) -> float:
    a = as_point(a)
    b = as_point(b)
    return float(np.linalg.norm(b - a))


def point_at_param(a: Point, b: Point, t: float) -> np.ndarray:
    a = as_point(a)
    b = as_point(b)
    return a + (b - a) * float(t)


def param_along(a: Point, b: Point, p: Point) -> float:
    """Projection of ``p`` on the a->b axis: 0 at a, 1 at b."""
    a = as_point(a)
    b = as_point(b)
    d = b - a
    denom = float(d @ d)
    if denom < 1e-9:
        return 0.0
    return float((as_point(p) - a) @ d / denom)


def unit_normal(line: np.ndarray) -> np.ndarray:
    return np.array([line[0], line[1]], dtype=float)


def segment_crossing(p0: Point, p1: Point, line: np.ndarray) -> Optional[tuple[float, np.ndarray]]:
    """Where segment p0->p1 crosses ``line``.

    Returns ``(alpha, point)`` with ``0 <= alpha <= 1``, or ``None``.
    """
    p0 = as_point(p0)
    p1 = as_point(p1)
    s0 = signed_distance(line, p0)
    s1 = signed_distance(line, p1)
    if s0 == 0.0:
        return 0.0, p0
    if s1 == 0.0:
        return 1.0, p1
    if (s0 > 0) == (s1 > 0):
        return None
    alpha = s0 / (s0 - s1)
    if not (0.0 <= alpha <= 1.0):
        return None
    return float(alpha), p0 + (p1 - p0) * alpha


def apply_homography(h: np.ndarray, p: Point) -> np.ndarray:
    """Apply a 3x3 homography to one point."""
    p = as_point(p)
    v = np.array([p[0], p[1], 1.0], dtype=float)
    out = np.asarray(h, dtype=float) @ v
    if abs(out[2]) < 1e-12:
        raise ZeroDivisionError("point maps to infinity")
    return out[:2] / out[2]


def local_cm_per_px(h: np.ndarray, p: Point, direction: Point) -> float:
    """Centimetres per pixel at ``p`` along ``direction`` (image space).

    Uses a unit step in the given direction and measures how far the pitch
    plane moves, which is what a foot/ball offset measurement needs.  This is
    a local linearisation, valid for the small offsets being judged.
    """
    d = as_point(direction)
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        raise ValueError("direction must be non-zero")
    d = d / n
    p = as_point(p)
    c0 = apply_homography(h, p)
    c1 = apply_homography(h, p + d)
    return float(np.linalg.norm(c1 - c0))
