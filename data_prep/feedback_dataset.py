"""Build a reproducible local snapshot from the current human reviews."""
from collections import Counter, defaultdict
import hashlib
import json
import re

import numpy as np

from umpire.annotation_store import AnnotationStore, source_key
from umpire.dataset_split import held_out_groups, load_plan
from umpire.learning import ANNOTATIONS, BASE, RATINGS, RUNS, features, read
from umpire.live import resolve_video, video_meta
from umpire.tracklet_linking import path_id, primary_path


def roles(sources, groups, plan, lineage):
    """Split by whole recording/match. Never train on locked or seed holdouts."""
    by_group = defaultdict(list)
    reserved = lineage.get("local_recordings", {})
    seen = set(lineage.get("training_source_keys", []))
    held = held_out_groups(plan, groups)
    for key in sources:
        entry = plan["sources"].get(key) if plan is not None else None
        group = entry["group"] if entry else groups.get(key) or key
        by_group[group].append(key)
    result = {}
    for group, keys in by_group.items():
        if group in held or held.intersection(keys):
            role = "test"
        elif plan is not None and plan.get("mode") != "holdout_only":
            allowed = {plan["sources"].get(k, {}).get("role", "unassigned") for k in keys}
            role = allowed.pop() if len(allowed) == 1 else "unassigned"
        else:
            # Stable across restarts and imports. No sample from a group can
            # move between training and evaluation as its label count grows.
            token = group if re.fullmatch("[0-9a-f]{64}", group) else hashlib.sha256(group.encode()).hexdigest()
            role = "val" if int(token[:8], 16) % 4 == 0 else "train"
        if set(keys).intersection(reserved.get("test", []) + reserved.get("val", [])):
            role = "reserved"
        if role == "val" and (seen.intersection(keys) or group in lineage.get("training_groups", [])):
            role = "reserved"
        for key in keys:
            result[key] = dict(group=group, role=role)
    return result


def supported_boxes(rows, contacts, rating):
    """Review suggestions only. Never use these for training or validation.

    A human-approved contact must coincide with a measured moving ball.
    A clip rating alone needs stronger visual support and sustained motion.
    Rejected contacts never imply that the frame is empty.
    """
    if rating == "needs_correction":
        return []
    rejected = [r["frame"] for r in contacts if r["rejected"]]
    confirmed = {r["frame"]: r["point"] for r in contacts if not r["rejected"]}
    boxes = []
    last = -100
    for index in range(1, len(rows)-1):
        row = rows[index]
        f = row["frame"]
        if f not in confirmed and (rating != "good" or f-last < 10 or len(boxes) >= 12):
            continue
        if any(abs(f-t) <= 3 for t in rejected):
            continue
        identity = primary_path(row)
        if identity is None:
            continue
        items = [next((o for o in s["observations"] if path_id(o) == identity and not o.get("search")), None)
                 for s in rows[index-1:index+2]]
        if not all(items) or min(o["confidence"] for o in items) < .2:
            continue
        b = np.asarray([o["box"] for o in items])
        wh = b[:, 2:] - b[:, :2]
        centers = (b[:, 2:]+b[:, :2])/2
        if (wh.min() < 3 or np.any(wh.max(axis=0) > 2*wh.min(axis=0))
                or np.linalg.norm(centers[0]-centers[-1]) < max(3., min(wh[1])*.5)):
            continue
        item = items[1]
        if f in confirmed:
            cx, y = confirmed[f]
            if (item["confidence"] < .45 or abs(cx-centers[1, 0]) > .5*wh[1, 0]
                    or abs(y-b[1, 3]) > .4*wh[1, 1]):
                continue
        elif item["confidence"] < .75 or not item.get("visible_edge"):
            continue
        boxes.append(dict(frame=f, box=item["box"], kind="ball", weak=True))
        last = f
    return boxes


def collect(settings):
    store = AnnotationStore(ANNOTATIONS)
    explicit = [r for r in store.records() if r.get("frame_exact")]
    groups = {r["source_key"]: r["group"] for r in explicit if r.get("group")}
    sources, issues = {}, []

    def identify(video_id, expected):
        path = resolve_video(settings, video_id)
        key = source_key(path)
        if expected and key != expected:
            raise ValueError("Recording changed since review")
        if key not in sources:
            meta = video_meta(path)
            sources[key] = dict(video_id=video_id, key=key, fps=meta["fps"], width=meta["width"],
                                height=meta["height"], frames=meta["frames"], clips=[], labels={})
        return sources[key]

    overrides = {p.name[11:43]: p for p in RUNS.glob("ball_track_*.bounce_overrides.json")}
    ratings = {p.stem: p for p in RATINGS.glob("*.json")}
    latest, reviews, ratings_count = {}, {}, Counter()
    for identity in sorted(set(overrides) | set(ratings)):
        if not re.fullmatch("[a-f0-9]{32}", identity):
            continue
        try:
            job = read(RUNS/f"{identity}.json")
            if not job or job.get("status") != "finished":
                continue
            # Follow redraws back to the immutable detector output.
            visited = set()
            while job.get("inference_reused"):
                parent = job["source_tracking_id"]
                if parent in visited or not re.fullmatch("[a-f0-9]{32}", parent):
                    raise ValueError("Invalid tracking lineage")
                visited.add(parent)
                job = read(RUNS/f"{parent}.json")
            rating = read(RATINGS/f"{identity}.json", {})
            source = identify(job["video_id"], job.get("source_sha256") or rating.get("source_sha256"))
            key = source["key"]
            trace = RUNS/f"ball_track_{job['id']}.tracks.jsonl"
            if not trace.is_file() or rating and rating["trace_sha256"] != source_key(trace):
                raise ValueError("Missing or changed trace")
            if rating:
                stamp = rating["updated_at"]
                if stamp > reviews.get(job["id"], (0,))[0]:
                    reviews[job["id"]] = (stamp, rating["rating"], key)
            if identity not in overrides:
                continue
            path = overrides[identity]
            events = {e["id"]: e for e in job.get("bounce_events", [])}
            for name, item in read(path).items():
                if item.get("source_sha256", key) != key:
                    raise ValueError("Review is for a different recording")
                original = events.get(name)
                stamp = item.get("updated_at", path.stat().st_mtime)
                # Restoring a candidate is not an endorsement.
                token = (job["id"], name)
                if stamp > latest.get(token, (0,))[0]:
                    latest[token] = (stamp, key, item, original)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            issues.append(f"{identity}: {exc}")

    # One active recording/frame label even when several models or redraws
    # processed the same delivery. Latest explicit correction supersedes it.
    contacts = {}
    for (job_id, _), (stamp, key, item, original) in latest.items():
        if item.get("restored") or item.get("play_type") == "fielding":
            continue
        frame = item["frame"]
        contact = dict(frame=frame, point=item["point"], rejected=bool(item.get("rejected")),
                       verdict=item.get("verified_verdict"), original=original, job=job_id)
        if stamp > contacts.get((key, frame), (0,))[0]:
            contacts[key, frame] = (stamp, contact)
    clips = defaultdict(list)
    for (key, _), (_, contact) in contacts.items():
        clips[key, contact["job"]].append(contact)
    for job_id, (_, rating, key) in reviews.items():
        ratings_count[rating] += 1
        clips[key, job_id]
    for (key, job_id), labels in sorted(clips.items()):
        rating = reviews.get(job_id, (0, None))[1]
        rows = [json.loads(s) for s in (RUNS/f"ball_track_{job_id}.tracks.jsonl").read_text().splitlines()]
        sources[key]["clips"].append(dict(job=job_id, start=rows[0]["frame"], end=rows[-1]["frame"]+1,
                                         contacts=labels, rating=rating))
    # A rating or bounce correction cannot verify a detector box. Only
    # frame-specific annotations from the editor enter either split.
    for row in explicit:
        try:
            source = identify(row["video_id"], row["source_key"])
            source["labels"][row["frame"]] = dict(frame=row["frame"], box=row["box_px"],
                                                  kind=row["kind"], weak=False)
        except (OSError, ValueError) as exc:
            issues.append(str(exc))
    split = roles(sources, groups, load_plan(ANNOTATIONS), read(BASE.with_suffix(".training.json"), {}))
    counts = Counter()
    for key, source in sources.items():
        source.update(split[key])
        role = source["role"]
        source["labels"] = sorted(source["labels"].values(), key=lambda r: r["frame"])
        for r in source["labels"]:
            counts[role + ("_ball" if r["kind"] == "ball" else "_empty")] += 1
        for clip in source["clips"]:
            for label in clip["contacts"]:
                counts[role + ("_rejected" if label["rejected"] else "_confirmed")] += 1
    return dict(sources=list(sources.values()), counts=dict(counts), ratings=dict(ratings_count), issues=issues)


def fit_filter(training):
    """Regularized logistic regression on reviewed motion evidence."""
    x, y = [], []
    for source in training:
        if source["role"] != "train":
            continue
        for clip in source["clips"]:
            for label in clip["contacts"]:
                event = label["original"]
                if not event or event.get("method") == "manual-review":
                    continue
                shift = abs(event["frame"] - label["frame"])
                if not label["rejected"] and shift == 2:
                    continue
                x.append(features(event))
                y.append(int(not label["rejected"] and shift <= 1))
    if len(set(y)) < 2:
        return None
    x, y = np.asarray(x), np.asarray(y)
    weights = np.zeros(x.shape[1])
    penalty = np.eye(len(weights))
    penalty[0, 0] = .1
    for _ in range(20):
        fitted = 1/(1+np.exp(-np.clip(x@weights, -35, 35)))
        h = (x.T*(fitted*(1-fitted)))@x + penalty
        step = np.linalg.solve(h, x.T@(fitted-y)+penalty@weights)
        weights -= step
        if np.linalg.norm(step) < 1e-6:
            break
    return weights.round(7).tolist()
