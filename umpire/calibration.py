"""Pitch calibration for the umpire system.

The operator clicks the four corners of the playing strip (the popping
creases crossed with the wide lines), exactly like the existing
``backend/pitch_setup.py`` prototype:

    batter crease, off-side end  -> batter crease, leg-side end
    bowler crease, off-side end  -> bowler crease, leg-side end

Two points per crease also give the crease lines the judges need even when
the bowler's crease is not calibrated (wide-ball checks only).

Coordinate convention
---------------------
* The batter's crease is the plane at which the ball "passes the striker".
* ``t`` runs 0 -> 1 along the batter's crease from the off-side wide line to
  the leg-side wide line, so the wide laws are exactly ``t < 0`` (off) and
  ``t > 1`` (leg).
* Signed distance to the bowler's crease is positive *towards the batter*, so
  a positive foot distance means "front foot beyond the crease".
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from . import geometry as geo


@dataclass
class Crease:
    """One popping crease: off-side end and leg-side end in pixels."""

    off_side: list[float]
    leg_side: list[float]
    line: np.ndarray = field(init=False, repr=False)
    length_px: float = field(init=False)

    def __post_init__(self) -> None:
        self.off_side = [float(self.off_side[0]), float(self.off_side[1])]
        self.leg_side = [float(self.leg_side[0]), float(self.leg_side[1])]
        self.line = geo.line_from_points(self.off_side, self.leg_side)
        self.length_px = geo.segment_length(self.off_side, self.leg_side)

    def param(self, p: Sequence[float]) -> float:
        return geo.param_along(self.off_side, self.leg_side, p)

    def point(self, t: float) -> np.ndarray:
        return geo.point_at_param(self.off_side, self.leg_side, t)

    @property
    def midpoint(self) -> np.ndarray:
        return self.point(0.5)

    def to_dict(self) -> dict:
        return {"off_side": list(self.off_side), "leg_side": list(self.leg_side)}

    @classmethod
    def from_dict(cls, data: dict) -> "Crease":
        return cls(data["off_side"], data["leg_side"])


@dataclass
class PitchCalibration:
    """Creases plus the metrics the judges need."""

    batter: Crease
    bowler: Optional[Crease] = None
    pitch_length_cm: float = 2012.0
    wide_line_width_cm: float = 264.0
    boundary_uncertainty_cm: float = 0.0
    striker_side: Optional[str] = None  # "leg", "off" or None
    striker_reach_cm: float = 0.0
    verified: bool = False
    source: str = ""
    notes: str = ""
    image_size: Optional[list[int]] = None
    created_at: Optional[str] = None

    homography_px_to_cm: Optional[np.ndarray] = field(init=False, default=None, repr=False)
    homography_cm_to_px: Optional[np.ndarray] = field(init=False, default=None, repr=False)
    bowler_forward: np.ndarray = field(init=False, repr=False)
    bowler_side_sign: float = field(init=False, default=1.0)

    def __post_init__(self) -> None:
        # Which side of the batter's crease is the bowler on?
        sign = geo.signed_distance(self.batter.line, self.bowler.midpoint) if self.bowler else 1.0
        self.bowler_side_sign = 1.0 if sign >= 0 else -1.0

        if self.bowler is not None:
            # Direction (image space) that points from the bowler's crease
            # towards the batter: used for foot offsets and local scale.
            v = self.batter.midpoint - self.bowler.midpoint
            n = float(np.linalg.norm(v))
            self.bowler_forward = v / n if n > 1e-9 else np.array([0.0, 1.0])
            src = np.array(
                [self.batter.off_side, self.batter.leg_side, self.bowler.leg_side, self.bowler.off_side],
                dtype=np.float32,
            )
            w, h = float(self.wide_line_width_cm), float(self.pitch_length_cm)
            dst = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float32)
            matrix, _ = cv2.findHomography(src, dst)
            if matrix is not None and np.isfinite(matrix).all():
                self.homography_px_to_cm = matrix
                try:
                    self.homography_cm_to_px = np.linalg.inv(matrix)
                except np.linalg.LinAlgError:
                    self.homography_cm_to_px = None
        else:
            self.bowler_forward = np.array([0.0, 1.0])

    # ------------------------------------------------------------------ state
    @property
    def foot_check_available(self) -> bool:
        return self.bowler is not None and self.homography_px_to_cm is not None

    @property
    def provisional(self) -> bool:
        """True when decisions must always be confirmed by the umpire."""
        return not self.verified

    def wide_limits(self) -> tuple[float, float]:
        """``(off_limit_t, leg_limit_t)`` including the batting-position allowance."""
        off_limit, leg_limit = 0.0, 1.0
        reach = max(0.0, float(self.striker_reach_cm)) / max(1e-6, self.wide_line_width_cm)
        if self.striker_side == "leg":
            leg_limit += reach
        elif self.striker_side == "off":
            off_limit -= reach
        return off_limit, leg_limit

    @property
    def wide_band_t(self) -> float:
        """Boundary uncertainty expressed as a fraction of the crease width."""
        return max(0.0, float(self.boundary_uncertainty_cm)) / max(1e-6, self.wide_line_width_cm)

    # -------------------------------------------------------------- measuring
    def ball_lateral(self, p: Sequence[float]) -> float:
        return self.batter.param(p)

    def foot_distance_cm(self, foot_px: Sequence[float]) -> tuple[float, float]:
        """Signed centimetres from the bowler's crease, plus local cm/px.

        Positive means the point is beyond the crease (towards the batter),
        which is the front-foot no-ball condition.
        """
        if not self.foot_check_available:
            raise RuntimeError("foot measurement needs a calibrated bowler's crease")
        assert self.bowler is not None and self.homography_px_to_cm is not None
        d_px = geo.signed_distance(self.bowler.line, foot_px) * self.bowler_side_sign
        cm_per_px = geo.local_cm_per_px(self.homography_px_to_cm, foot_px, self.bowler_forward)
        return d_px * cm_per_px, cm_per_px

    def bowler_side_of_batter_crease(self, p: Sequence[float]) -> float:
        """Positive when ``p`` is on the bowler's side of the batter's crease."""
        return geo.signed_distance(self.batter.line, p) * self.bowler_side_sign

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {
            "version": 2,
            "batter_crease": self.batter.to_dict(),
            "bowler_crease": self.bowler.to_dict() if self.bowler else None,
            "pitch_length_cm": self.pitch_length_cm,
            "wide_line_width_cm": self.wide_line_width_cm,
            "boundary_uncertainty_cm": self.boundary_uncertainty_cm,
            "striker_side": self.striker_side,
            "striker_reach_cm": self.striker_reach_cm,
            "verified": self.verified,
            "source": self.source,
            "notes": self.notes,
            "image_size": self.image_size,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PitchCalibration":
        return cls(
            batter=Crease.from_dict(data["batter_crease"]),
            bowler=Crease.from_dict(data["bowler_crease"]) if data.get("bowler_crease") else None,
            pitch_length_cm=float(data.get("pitch_length_cm", 2012.0)),
            wide_line_width_cm=float(data.get("wide_line_width_cm", 264.0)),
            boundary_uncertainty_cm=float(data.get("boundary_uncertainty_cm", 0.0)),
            striker_side=data.get("striker_side"),
            striker_reach_cm=float(data.get("striker_reach_cm", 0.0)),
            verified=bool(data.get("verified", False)),
            source=str(data.get("source", "")),
            notes=str(data.get("notes", "")),
            image_size=data.get("image_size"),
            created_at=data.get("created_at"),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "PitchCalibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ----------------------------------------------------------------- drawing
    def draw(self, frame: np.ndarray, show_labels: bool = True) -> None:
        """Draw the calibrated lines onto ``frame`` in place."""
        cv2.line(frame, tuple(np.int32(self.batter.off_side)), tuple(np.int32(self.batter.leg_side)),
                 (80, 255, 120), 2)
        cv2.line(frame, tuple(np.int32(self.bowler.off_side)), tuple(np.int32(self.bowler.leg_side)),
                 (60, 190, 255), 2) if self.bowler else None
        if self.bowler:
            for p, label in ((self.bowler.off_side, "BW-OFF"), (self.bowler.leg_side, "BW-LEG")):
                self._dot(frame, p, (60, 190, 255), label if show_labels else None)
        for p, label in ((self.batter.off_side, "WIDE-OFF"), (self.batter.leg_side, "WIDE-LEG")):
            self._dot(frame, p, (80, 255, 120), label if show_labels else None)

    @staticmethod
    def _dot(frame: np.ndarray, p: Sequence[float], color: tuple[int, int, int],
             label: Optional[str] = None) -> None:
        xy = (int(round(p[0])), int(round(p[1])))
        cv2.circle(frame, xy, 5, color, -1)
        if label:
            cv2.putText(frame, label, (xy[0] + 7, xy[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1,
                        cv2.LINE_AA)


def calibration_from_points(
    batter: dict,
    bowler: Optional[dict],
    pitch_length_cm: float = 2012.0,
    wide_line_width_cm: float = 264.0,
    **kwargs,
) -> PitchCalibration:
    """Build a calibration from ``{"off_side": [x, y], "leg_side": [x, y]}`` dicts."""
    return PitchCalibration(
        batter=Crease(batter["off_side"], batter["leg_side"]),
        bowler=Crease(bowler["off_side"], bowler["leg_side"]) if bowler else None,
        pitch_length_cm=pitch_length_cm,
        wide_line_width_cm=wide_line_width_cm,
        **kwargs,
    )
