"""Provisional first contacts from measured frames, without a replay pass."""
from collections import deque

from .bounce_review import find_bounces
from .clip_decision import decide_clip_bounce
from .flight_contact import missing_rebounds
from .learning import flag_unlikely
from .visual_flight import visual_turns


class OnlineBounce:
    def __init__(self, calibration, fps, width, height, review_filter=None):
        self.calibration = calibration
        self.review_filter = review_filter
        self.fps, self.width, self.height = fps, width, height
        self.rows = deque(maxlen=max(12, round(2 * fps)))
        self.reported = set()
        self.next_gap_check = 0
        self.last_notice = None

    def interrupted(self):
        """Emit one warning when a measured descent disappears without a turn."""
        if not self.rows:
            return None
        index = self.rows[-1]["frame"]
        if index < self.next_gap_check:
            return None
        self.next_gap_check = index + max(1, round(.10*self.fps))
        # Allow time for a reacquisition and avoid double-counting an ID
        # change at a real bounce. A warning never takes the place of a turn.
        for gap in reversed(missing_rebounds(self.rows, [], self.fps, self.calibration)):
            end = gap["last_frame"]
            if (gap["track_id"] in self.reported or not .30*self.fps <= index-end <= .55*self.fps
                    or (self.last_notice is not None and end-self.last_notice < .65*self.fps)):
                continue
            if any(0 < r["frame"]-end <= .25*self.fps and (r.get("flight") or
                   any(o["id"] == r["primary_id"] for o in r["observations"])) for r in self.rows):
                continue
            self.last_notice = end
            return gap
        return None

    def update(self, row):
        if len(self.rows) == self.rows.maxlen:
            self.reported.intersection_update(r["primary_id"] for r in self.rows)
        self.rows.append(row)
        recovered = row.get("fast_rebound")
        if recovered and recovered["track_id"] not in self.reported:
            event = dict(recovered, id="bounce-1")
            flag_unlikely([event], self.review_filter)
            if not event.get("likely_false"):
                return self._report(row, event)
        sample = row.get("flight")
        if sample and not sample["held"] and sample["id"] not in self.reported:
            turn = next(visual_turns(self.rows, self.fps, latest_only=True), None)
            if turn:
                turn.pop("_rank")
                turn["id"] = "bounce-1"
                flag_unlikely([turn], self.review_filter)
                if not turn.get("likely_false"):
                    result = self._report(row, turn)
                    if not result["unverified_play"]:
                        return result
        identity = row["primary_id"]
        if identity is None or identity in self.reported or identity < 0:
            return None
        if not row.get("tiny_turn") and not any(item["id"] == identity for item in row["observations"]):
            return None
        # Include tentative observations from before motion confirmation, but
        # never combine different tracks or fabricate a measurement in a gap.
        measured = []
        for sample in reversed(self.rows):
            for item in sample["observations"]:
                if item["id"] == identity:
                    measured.append({"frame": sample["frame"], "primary_id": identity,
                                     "observations": [item]})
                    break
            if len(measured) == 7:
                break
        if len(measured) < 4 or (len(measured) == 4 and not measured[-1]["observations"][0].get("streak")):
            return self._bridge(row)
        window = measured[::-1]
        if row.get("tiny_turn"):
            window.append({**row, "observations": []})
        events = find_bounces(window, self.fps, self.width, latest_only=True,
                              review_filter=self.review_filter, history=self.rows)
        if row.get("tiny_turn"):
            events = [event for event in events if event["method"] == "tiny-rebound"]
        if not events:
            return self._bridge(row)
        event = events[0]
        if event.get("approach_id") in self.reported:
            # The same flight may rebound again after losing its raw ID.
            # Preserve the first call on the scoreboard.
            self.reported.add(identity)
            return None
        # One approach step near release can be the bowler's hand. Retain
        # the recorded hint without blocking a later fully measured turn.
        if event["method"] == "sparse-measured-turn" or event.get("likely_false"):
            return self._bridge(row)
        return self._report(row, event)

    def _bridge(self, row):
        hint = row.get("bridge_turn") or row.get("slowdown_hint")
        if hint:
            event = dict(hint, id="bounce-1")
            flag_unlikely([event], self.review_filter)
            if not event.get("likely_false"):
                return self._report(row, event)

    def _report(self, row, event):
        identity = event["track_id"]
        # The confirmation exposure can be several frames after contact.
        # Only the calibration at the actual contact ordinal may judge it.
        if "pitch_view" in row:
            view=next((r.get("pitch_view") for r in reversed(self.rows)
                       if r["frame"]==event["frame"]),None)
            event={**event,**(view or {"alignment":"unverified","pitch_motion":None})}
        decision = decide_clip_bounce(self.calibration, [event], self.rows, self.fps,
                                      self.width, self.height)
        if not decision.get("unverified_play"):
            self.last_notice = event["frame"]
        # A turn at the bowler's hand before the ball reaches the pitch
        # must not consume the first contact of the subsequent delivery.
        if (not decision.get("unverified_play") and not event.get("temporal_approach")
                and (not event.get("review_only") or event.get("gap_fit") and decision.get("prediction"))
                and event["method"] not in ("tiny-rebound", "visual-reversal")):
            self.reported.add(identity)
        # The full review can show the projected side. Avoid flashing a
        # definitive side in live mode when the existing geometry check
        # marks the clearance as marginal.
        if decision.get("evidence_level") == "marginal" and decision["outcome"] != "REVIEW":
            decision.update(outcome="REVIEW", outcome_label="REVIEW NEEDED",
                            reason="Close call. Provisional " + decision["outcome_label"] + ". " +
                                   decision["reason"] + ". Check the source frames.")
        return {"track_id": identity, "frame": event["frame"], "point": event["point"],
                "alignment":event.get("alignment"),"pitch_motion":event.get("pitch_motion"),
                "status": "candidate",
                "unverified_play": decision.get("unverified_play", False),
                "confirmed_frame": row["frame"], "outcome": decision["outcome"],
                "prediction": decision.get("prediction"), "line_comparison": decision.get("line_comparison"),
                "outcome_label": decision["outcome_label"], "reason": decision["reason"],
                "source_delay_ms": round((row["frame"] - event["frame"]) * 1000 / self.fps, 1)}
