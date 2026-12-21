"""Rebuild the candidate's motion scorer on its verified training recordings only.

Evaluate the same tracker and pitch rules against the frozen first-contact windows.
No frames from the isolated test upload enter training or checkpoint selection.
"""

import argparse
from pathlib import Path

from data_prep.benchmark_first_contact import (
    compare_location,
    detector_audit,
    reference_windows,
    summarize,
    track,
)
from data_prep.train_temporal_detector import collect, fit, recordings
from umpire.annotation_store import source_key
from umpire.ball_tracking import recovery_detector, tracking_detector
from umpire.detector import FullFrameFallback
from umpire.learning import EXTRA, RECOVERY, atomic, read


def fit_motion(turf, experiment, checkpoint, info):
    snapshot = turf / "datasets/ball_master/versions/verified_347_20261215"
    groups = recordings(turf, snapshot / "manifest.csv", info)
    check = tracking_detector(checkpoint, checkpoint.stat().st_mtime_ns, 960, 0.006, "0")
    examples = []
    for path, rows in groups.items():
        examples.extend(collect(path, rows, snapshot, check))
    model = fit(examples)
    model.update(
        training_sources=sorted(source_key(path) for path in groups),
        checkpoint=info["checkpoint_sha256"],
        manifest=info["manifest_sha256"],
    )
    atomic(experiment / "selected.temporal.json", model)
    return model


def benchmark(turf, experiment):
    checkpoint = (experiment / "selected.pt").resolve()
    info = read(checkpoint.with_suffix(".training.json"))
    if source_key(checkpoint) != info["checkpoint_sha256"]:
        raise ValueError("Changed detector")
    model = fit_motion(turf, experiment, checkpoint, info)
    print("Motion examples", model["positives"], model["negatives"], flush=True)
    primary = tracking_detector(checkpoint, checkpoint.stat().st_mtime_ns, 960, 0.10, "0")
    primary.temporal_model = model
    extra = EXTRA.resolve()
    detector = FullFrameFallback(primary, tracking_detector(extra, extra.stat().st_mtime_ns, 960, 0.20, "0"))
    recovery = recovery_detector(RECOVERY, "0")
    audit = detector_audit(turf, detector)
    print("Phoenix", audit, flush=True)
    windows = []
    for ref in reference_windows(turf):
        data = track(turf, ref["video"], ref["start"], ref["end"], detector, recovery)
        result = compare_location(data, ref)
        windows.append(result)
        print(ref["video"], ref["frame"], result["selected"], result["outcome"], flush=True)
    summary = summarize(windows)
    print(summary, flush=True)
    atomic(
        experiment / "contacts.json",
        {
            "phoenix": audit,
            "overall": summary,
            "windows": windows,
            "note": "Previous development windows. Six windows come from a recording that supplied seed training frames.",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("turf", type=Path)
    p.add_argument("experiment", type=Path)
    args = p.parse_args()
    benchmark(args.turf.resolve(), args.experiment.resolve())
