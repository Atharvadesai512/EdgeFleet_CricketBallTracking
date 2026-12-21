"""Feedback handling and promotion contracts. Tests never update Studio's model."""
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from data_prep import continuous_learning as learner
from backend.learning_worker import LearningWorker
from data_prep.feedback_dataset import collect, fit_filter, roles, supported_boxes
from data_prep.learning_validation import blockers, gate, score_contacts
from umpire.learning import (BASE, EXTRA, RECOVERY, ROOT, RUNS, RATINGS,
                             active_profile, atomic, flag_unlikely, missed_frames, read, revision)
from umpire.clip_decision import decide_clip_bounce
from umpire.settings import UmpireSettings


@contextmanager
def sandbox():
    here = Path.cwd()
    with TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            for path in (BASE, EXTRA, RECOVERY):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(path.name.encode())
            yield
        finally:
            os.chdir(here)


def test_duplicate_workers_skip_already_evaluated_feedback(tmp_path):
    with (patch.object(learner, "ROOT", tmp_path),
          patch.object(learner, "revision", return_value="one") as revision_id,
          patch.object(learner, "run") as fit):
        fit.side_effect = lambda: atomic(tmp_path/"state.json", {"revision": revision_id.return_value})
        learner.process_pending()
        learner.process_pending()
        fit.assert_called_once()
        revision_id.return_value = "two"
        learner.process_pending()
        assert fit.call_count == 2


def trace():
    return [dict(frame=i, primary_id=7, observations=[
        dict(id=7, box=[i*8, 30, i*8+8, 40], confidence=.85, visible_edge=[i*8+4, 40])])
        for i in range(10)]


def examples():
    events = []
    for i in range(20):
        rejected = bool(i % 2)
        original = dict(frame=i, score=.35 if rejected else .91,
                        method="sparse-measured-turn" if rejected else "measured-descent-rebound")
        events.append(dict(original=original, frame=i, rejected=rejected))
    return [dict(role="train", clips=[dict(contacts=events)])]


class FeedbackTests(unittest.TestCase):
    def test_roles_lock_matches_and_exclude_reserved_sources(self):
        a, b, c = "0"*64, "a"*64, "b"*64
        result = roles([a,b,c], {a:"one", b:"one"}, None, {"local_recordings":{"test":[c]}})
        self.assertEqual(result[a], result[b])
        self.assertEqual(result[c]["role"], "reserved")
        plan = dict(sources={a:dict(group="x", role="val"), b:dict(group="y", role="test")})
        result = roles([a,b,c], {}, plan, {"training_source_keys":[a]})
        self.assertEqual([result[k]["role"] for k in (a,b,c)], ["reserved","test","unassigned"])

    def test_rejected_bounce_never_means_empty_frame(self):
        rows = trace()
        contact = dict(frame=4, point=[36,40], rejected=False)
        labels = supported_boxes(rows, [contact], None)
        self.assertEqual(len(labels), 1)
        self.assertEqual(labels[0]["kind"], "ball")
        self.assertTrue(labels[0]["weak"])
        self.assertFalse(supported_boxes(rows, [dict(contact,rejected=True)], None))
        self.assertFalse(supported_boxes(rows, [contact], "needs_correction"))
        self.assertFalse(supported_boxes(rows, [dict(contact,point=[190,40])], None))
        self.assertFalse(supported_boxes(rows, [], None))
        rows[4]["observations"][0]["confidence"] = .1
        self.assertFalse(supported_boxes(rows, [contact], None))

    def test_review_revisions_and_redraw_are_deduplicated(self):
        with sandbox():
            clip = Path("clip.mp4")
            clip.write_bytes(b"test source")
            first, redraw = "a"*32, "b"*32
            event = dict(frame=4, id="bounce-1", point=[36,40], method="measured-descent-rebound")
            job = dict(status="finished", id=first, video_id="clip.mp4", bounce_events=[event])
            atomic(RUNS/f"{first}.json", job)
            atomic(RUNS/f"{redraw}.json", dict(job, id=redraw, source_tracking_id=first, inference_reused=True))
            (RUNS/f"ball_track_{first}.tracks.jsonl").write_text("".join(json.dumps(r)+"\n" for r in trace()))
            label = dict(frame=4, point=[36,40], rejected=True, updated_at=1.)
            atomic(RUNS/f"ball_track_{first}.bounce_overrides.json", {"bounce-1": label})
            child = RUNS/f"ball_track_{redraw}.bounce_overrides.json"
            atomic(child, {"bounce-1":dict(label, rejected=False, updated_at=2.)})
            with patch("data_prep.feedback_dataset.resolve_video", return_value=clip), \
                    patch("data_prep.feedback_dataset.video_meta",return_value=dict(width=100,height=80,fps=30,frames=10)):
                data = collect(UmpireSettings())
                self.assertEqual(len(data["sources"][0]["clips"]), 1)
                self.assertFalse(data["sources"][0]["clips"][0]["contacts"][0]["rejected"])
                self.assertEqual(data["sources"][0]["labels"], [])
                self.assertIsNone(learner.detector_digest(data["sources"]))
                atomic(child, {"bounce-1":dict(restored=True,updated_at=3.)})
                self.assertFalse(collect(UmpireSettings())["counts"])

    def test_tracker_gap_is_a_request_for_labels_only(self):
        with sandbox():
            path = Path("trace.jsonl")
            path.write_text("".join(json.dumps(r)+"\n" for r in trace() if r["frame"] not in (3,4)))
            self.assertEqual(missed_frames(path, 30), [dict(frame=3, time_s=.1)])

    def test_filter_learns_from_train_only_and_preserves_reviewed_contacts(self):
        training = examples()
        weights = fit_filter(training)
        self.assertEqual(weights, fit_filter(training+[dict(role="val", clips=[{}])]))
        self.assertIsNone(fit_filter([dict(training[0], role="test")]))
        events = [dict(c["original"], id=str(i), point=[100,80], status="candidate")
                  for i,c in enumerate(training[0]["clips"][0]["contacts"][:2])]
        flag_unlikely(events, weights)
        self.assertFalse(events[0].get("likely_false"))
        self.assertTrue(events[1]["likely_false"])
        result = decide_clip_bounce(None, events[::-1], [], 30, 200, 120)
        self.assertEqual(result["event_id"], "0")
        self.assertEqual(result["outcome"], "REVIEW")
        events[1]["status"] = "reviewed"
        self.assertEqual(decide_clip_bounce(None, events[::-1], [], 30, 200, 120)["event_id"], "1")

    def test_both_latency_percentiles_and_all_accuracy_costs_must_hold(self):
        baseline = dict(clip_p95_ms=20, live_p50_ms=10, misses=2, false_calls=0, error=5.)
        self.assertFalse(gate(baseline, dict(baseline, misses=1)))
        self.assertTrue(gate(baseline, dict(baseline, live_p50_ms=9)))
        for k in ("clip_p95_ms", "live_p50_ms", "false_calls", "error"):
            self.assertTrue(gate(baseline, dict(baseline, misses=0, **{k:baseline[k]+.01})))
        self.assertTrue(gate(baseline, {}))
        self.assertTrue(gate(baseline, dict(baseline, misses=0, error=float("nan"))))

    def test_wrong_ruling_and_missing_contact_charged_separately(self):
        labels = [dict(frame=10, point=[20,30], rejected=False, verdict="LEGAL"),
                  dict(frame=20, rejected=True)]
        costs = Counter()
        score_contacts(costs, labels, [dict(frame=10,point=[20,30]), dict(frame=20)],
                       [dict(frame=10,outcome="NO_BALL"),dict(frame=20,outcome="NO_BALL")], 200)
        self.assertEqual((costs["wrong_decisions"],costs["false_calls"],costs["false_turns"]), (1,1,1))
        self.assertEqual(costs["missed_contacts"],0)

    def test_review_estimates_are_evaluated_separately_from_calls(self):
        costs = Counter()
        labels = [dict(frame=10, rejected=False, point=[20, 30], verdict="LEGAL"),
                  dict(frame=20, rejected=True)]
        events = [dict(frame=f, point=[20, 30]) for f in (10, 20)]
        calls = [dict(frame=f, outcome="REVIEW", prediction={"outcome": "NO_BALL"}) for f in (10, 20)]
        score_contacts(costs, labels, events, calls, 200)
        self.assertEqual((costs["wrong_predictions"], costs["false_predictions"]), (1, 1))
        self.assertEqual((costs["wrong_decisions"], costs["false_calls"]), (0, 0))

    def test_holdout_coverage_blocks_without_new_recordings(self):
        sources = [dict(role=r,group=g,key=g,clips=[dict(contacts=[{}])], labels=[])
                   for r,g in (("train","a"),("train","b"),("val","c"),("val","d"))]
        data = dict(counts=dict(val_confirmed=10,val_rejected=5), sources=sources, issues=[])
        current = dict(validation_groups=["c"])
        self.assertFalse(blockers(data, current, False))
        self.assertTrue(blockers(data, current, True))
        self.assertTrue(blockers(data, dict(validation_groups=["c","d"]), False))
        self.assertTrue(blockers(data, dict(current,training_groups=["c"]), False))

    def test_full_cycle_activation_and_integrity_fallback(self):
        with sandbox():
            train = [dict(examples()[0], key=g, group=g, labels=[]) for g in ("a", "b")]
            val = [dict(role="val",group=g,key=g,clips=[dict(contacts=[{}])], labels=[]) for g in ("c","d")]
            data = dict(counts=dict(val_confirmed=10,val_rejected=5),sources=train+val,issues=[],ratings={})
            with patch.object(learner, "collect", return_value=data), \
                    patch.object(learner, "evaluate", side_effect=[dict(misses=2),dict(misses=1)]):
                learner.run()
            path, profile = active_profile()
            self.assertEqual(profile["version"],read(ROOT/"active.json")["version"])
            self.assertEqual(profile["previous"],"baseline")
            self.assertTrue(profile["filter"])
            self.assertEqual(read(ROOT/"state.json")["stage"],"promoted")
            path.write_bytes(b"changed")
            self.assertEqual(active_profile()[1]["version"],"baseline")

    def test_new_review_or_interrupt_prevents_activation(self):
        with sandbox():
            before = revision()
            atomic(RATINGS/"record.json", dict(rating="good"))
            with self.assertRaises(learner.Interrupted):
                learner.commit(ROOT/"trial", {"previous":"baseline","passed":True}, before)
            ROOT.mkdir(parents=True, exist_ok=True)
            (ROOT/"interrupt").touch()
            with self.assertRaises(learner.Interrupted):
                learner.commit(ROOT/"trial", {"previous":"baseline","passed":True}, revision())
            self.assertFalse((ROOT/"active.json").exists())

    def test_monitor_reacts_only_to_feedback_and_yields_to_tracking(self):
        with sandbox(), patch("backend.learning_worker.subprocess.Popen") as launch:
            busy = False
            monitor = LearningWorker(lambda: busy, lambda: True)
            atomic(ROOT/"state.json", dict(revision=revision(), stage="held"))
            monitor._tick()
            atomic(RUNS/"normal_inference.json", {"model":"adaptive"})
            monitor._tick()
            launch.assert_not_called()
            atomic(RATINGS/"rating.json", dict(rating="good"))
            monitor._tick()
            launch.assert_not_called()
            monitor.not_before = 0
            monitor._tick()
            launch.assert_called_once()
            busy = True
            launch.return_value.poll.return_value = None
            monitor._tick()
            self.assertTrue((ROOT/"interrupt").exists())
            launch.return_value.poll.return_value = 75
            monitor._tick()
            launch.assert_called_once()
