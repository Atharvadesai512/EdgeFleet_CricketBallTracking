"""Score a completed review against a manual inventory, after inference."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("reference_video", help="Video identifier in the manual inventory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--exhaustive", action="store_true",
                        help="Confirm the inventory labels every genuine delivery in the review interval")
    args = parser.parse_args()
    review = json.loads(args.review.read_text(encoding="utf-8"))
    if review["status"] != "finished":
        parser.error("Use a completed review")
    lo, hi = review["interval"]
    with args.inventory.open(encoding="utf-8-sig", newline="") as stream:
        refs = [r for r in csv.DictReader(stream)
                if r["video"] == args.reference_video
                and "manual" in r["label_status"].lower()
                and lo <= int(r["start_frame"]) < int(r["end_exclusive"]) <= hi]
    if not refs:
        parser.error("There are no manual reference windows in this interval")
    predictions = review["deliveries"]
    used = set()
    matches = []
    for ref in sorted(refs, key=lambda row: int(row["start_frame"])):
        start, end = int(ref["start_frame"]), int(ref["end_exclusive"])
        candidates = [d for d in predictions if start <= d["frame_start"] < end
                      and d["delivery"] not in used]
        # Match by delivery timing alone. A competing candidate makes the
        # assignment ambiguous and requires manual adjudication.
        match = candidates[0] if len(candidates) == 1 else None
        row = dict(reference_id=ref["id"], truth=ref["ground_truth"], window=[start, end],
                   candidates=[d["delivery"] for d in candidates])
        if match:
            used.add(match["delivery"])
            row.update(delivery=match["delivery"], predicted=match["outcome"],
                       first_bounce_frame=match["bounce_frame"])
            if match["bounce_frame"] is not None and ref["first_bounce_frame"]:
                row["frame_error"] = abs(match["bounce_frame"] - int(ref["first_bounce_frame"]))
            if match["bounce_point"] is not None and ref["first_bounce_xy"]:
                row["position_error_px"] = math.dist(match["bounce_point"], json.loads(ref["first_bounce_xy"]))
        matches.append(row)
    binary = {"LEGAL", "NO_BALL"}
    labelled = [r for r in matches if r["truth"] in binary]
    resolved = [r for r in labelled if r.get("predicted") in binary]
    correct = sum(r["truth"] == r["predicted"] for r in resolved)
    ambiguous = any(len(r["candidates"]) > 1 for r in matches)

    def rate(n, d):
        return n / d if d else None

    def average(field):
        values = [r[field] for r in matches if field in r]
        return dict(samples=len(values), mean=mean(values) if values else None)

    metrics = dict(
        reference_count=len(matches), matched=len(used), labelled_binary=len(labelled),
        resolved=len(resolved), correct=correct,
        precision=rate(len(used), len(predictions)) if args.exhaustive and not ambiguous else None,
        reference_recall=rate(len(used), len(matches)) if not ambiguous else None,
        resolved_accuracy=rate(correct, len(resolved)),
        labelled_coverage=rate(len(resolved), len(labelled)),
        labelled_correct_coverage=rate(correct, len(labelled)),
        false_no_ball_rate=rate(sum(r["truth"] == "LEGAL" and r["predicted"] == "NO_BALL" for r in resolved),
                               sum(r["truth"] == "LEGAL" for r in labelled)),
        false_fair_rate=rate(sum(r["truth"] == "NO_BALL" and r["predicted"] == "LEGAL" for r in resolved),
                            sum(r["truth"] == "NO_BALL" for r in labelled)),
        undetermined_rate=rate(sum(d["outcome"] == "REVIEW" for d in predictions), len(predictions)),
        bounce_frame_error=average("frame_error"), bounce_position_error_px=average("position_error_px"))
    output = dict(review_id=review["id"], video=review["video_id"], reference_video=args.reference_video,
                  exhaustive=args.exhaustive, metrics=metrics, matches=matches,
                  unmatched_delivery_ids=[d["delivery"] for d in predictions if d["delivery"] not in used])
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
