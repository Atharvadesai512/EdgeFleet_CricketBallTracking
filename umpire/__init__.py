"""Smart Turf Umpire - real-time delivery decision system.

The package turns ball detections plus a calibrated pitch into umpiring
decisions (front-foot no-ball, wide ball).  It is used by

* ``backend/server.py`` for the live camera dashboard, and
* ``python -m umpire.cli`` for offline runs on recorded video.

Nothing in here writes video frames to disk: the live path keeps only the
current annotated frame and small evidence crops in memory.
"""

__version__ = "0.1.0"
