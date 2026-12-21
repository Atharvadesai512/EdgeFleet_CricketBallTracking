"""Run feedback learning in an isolated process only while Studio is idle."""
from __future__ import annotations

import logging
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
import time

from umpire.learning import ROOT, active_profile, read, revision


class LearningWorker:
    def __init__(self, busy, available):
        self.busy = busy
        self.available = available
        self.stop_event = Event()
        self.process = None
        self.thread = None
        self.not_before = 0.
        self.failed = None
        self.retries = 0
        self.observed = None

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = Thread(target=self._watch, daemon=True, name="feedback-monitor")
        self.thread.start()

    def foreground(self):
        self.not_before = time.monotonic()+15
        if self.process is not None:
            (ROOT/"interrupt").touch()

    def close(self):
        self.stop_event.set()
        self.foreground()
        if self.thread:
            self.thread.join(timeout=5)

    def status(self):
        result = read(ROOT/"state.json", {})
        result["active"] = active_profile()[1]["version"]
        if not self.available():
            result["stage"] = "unavailable"
        elif self.process is None and result.get("revision") != revision():
            result["stage"] = "failed" if self.failed == revision() else "queued"
        return result

    def _watch(self):
        while not self.stop_event.wait(2):
            try:
                self._tick()
            except Exception:
                logging.exception("Feedback monitor will retry")
                self.not_before = time.monotonic()+30

    def _tick(self):
        busy = self.busy()
        if busy:
            self.foreground()
        rev = revision()
        if self.observed is not None and self.observed != rev:
            # Coalesce a burst of corrections instead of fitting every click.
            self.foreground()
        self.observed = rev
        if self.process is not None:
            code = self.process.poll()
            if code is None:
                return
            self.process = None
            if code not in (0, 75):
                self.retries += 1
                if self.retries >= 3:
                    self.failed = self.started_revision
                self.not_before = time.monotonic()+30
            else:
                self.retries = 0
        if time.monotonic() < self.not_before or self.stop_event.is_set():
            return
        if (rev == self.failed or read(ROOT/"state.json", {}).get("revision") == rev
                or not self.available()):
            return
        if getattr(self, "started_revision", None) != rev:
            self.retries = 0
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT/"interrupt").unlink(missing_ok=True)
        if self.busy() or self.stop_event.is_set():
            return
        self.started_revision = rev
        env = dict(os.environ, YOLO_OFFLINE="true", YOLO_CONFIG_DIR=str((ROOT/"ultralytics").resolve()))
        with (ROOT/"worker.log").open("ab") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-u", "-m", "data_prep.continuous_learning"],
                cwd=Path(__file__).resolve().parents[1], env=env, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if self.stop_event.is_set() or self.busy():
            self.foreground()
