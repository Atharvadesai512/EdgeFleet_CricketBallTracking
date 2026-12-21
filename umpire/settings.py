"""Runtime settings for the umpire pipeline, loaded from ``config.yaml``."""

from __future__ import annotations

from dataclasses import dataclass, fields
import os
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class UmpireSettings:
    # models (existing checkpoints - never retrained here)
    ball_weights: str = "models/yolo26s.pt"
    person_weights: str = ""
    ball_conf: float = 0.15
    ball_imgsz: int = 1280
    person_conf: float = 0.35
    person_imgsz: int = 640
    person_every: int = 2
    device: str = "0"

    # ball tracking / delivery segmentation
    gate_px: float = 110.0
    max_missed: int = 10
    min_hits: int = 3
    min_displacement_px: float = 40.0
    min_progress_px: float = 30.0
    min_track_conf: float = 0.12

    # first-bounce estimation
    bounce_min_conf: float = 0.12
    bounce_min_score: float = 0.45
    bounce_min_samples: int = 5
    bounce_min_pre_samples: int = 3
    bounce_post_samples: int = 2
    bounce_engine: str = "v2"

    # preserved legacy (front-foot / wide) values: not used by the active rule
    max_cross_gap_frames: int = 4
    max_extrapolate_frames: int = 12
    foot_window_frames: int = 7
    bowler_gate_px: float = 260.0
    shoe_band_frac: float = 0.12
    min_shoe_pixels: int = 8
    confirm_below: float = 0.85

    # presentation / analysis
    stream_width: int = 1280
    jpeg_quality: int = 72
    evidence_history: int = 40
    analysis_realtime: bool = False

    # calibration + video library
    calibration_path: str = "calibration/midline.json"
    calibration_dir: str = "calibration"
    video_dirs: str = ".,datasets/new dataset/videos/batch_02"
    config_path: str = "config.yaml"

    @classmethod
    def load(cls, path: Optional[str] = None) -> "UmpireSettings":
        """Merge the ``umpire:`` block of ``config.yaml`` over the defaults."""
        settings = cls()
        settings.bounce_engine = os.environ.get("TURF_BOUNCE_ENGINE", "v2").lower()
        config_path = Path(path or settings.config_path)
        if not config_path.exists():
            return settings
        try:
            data = yaml.safe_load(config_path.read_text(encoding="utf-8-sig")) or {}
        except Exception:
            return settings
        block = data.get("umpire") or {}
        known = {f.name: f.type for f in fields(cls)}
        for key, value in block.items():
            if key in known and value is not None:
                setattr(settings, key, value)
        return settings
