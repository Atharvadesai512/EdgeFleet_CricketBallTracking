"""Export original and annotated delivery frames for manual verification."""
from __future__ import annotations

import ast
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from umpire.detector import Detectors
from umpire.midline import MiddleLineCalibration
from umpire.pipeline import UmpirePipeline

EVAL = ROOT / "results/evaluation"
SOURCE = EVAL / "model_training_evidence/delivery_inventory"
OUT = EVAL / "model_training_evidence/manual_verification"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def frame_at(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok:
        raise ValueError(f"Cannot decode frame {index}")
    return frame


def saved_context(row, reports, calibrations):
    start, end = int(row["start_frame"]), int(row["end_exclusive"])
    candidates = []
    for source in ast.literal_eval(row["sources"]):
        for path in (ROOT / source, EVAL / "release_gate" / source):
            if path.suffix == ".json" and path.is_file():
                report = read_json(path)
                if isinstance(report, dict) and "calibration" in report:
                    candidates.append((path, report))
                    break
    for path, report in reports.get(row["video"], []):
        if any(start <= d.get("frame_start", -1) < end for d in report.get("deliveries", [])):
            candidates.append((path, report))
    overlapping = [
        (max(0, min(end, d.get("frame_end", 0) + 1) - max(start, d.get("frame_start", 0))), d)
        for _, report in candidates for d in report.get("deliveries", [])
    ]
    event = max(overlapping, key=lambda pair: pair[0], default=(0, {}))
    event = event[1] if event[0] else {}
    for path, report in candidates:
        cal = report.get("calibration")
        if cal and cal.get("bowler_reference") is not None:
            return event, cal, path
    path = calibrations.get(row["video"])
    return event, read_json(path) if path else None, path


def audit_side(cal, ref, images, point, manual):
    if manual not in {"LEGAL", "NO_BALL"}:
        return "UNRESOLVED", None, None, "Existing contact is uncertain or missing"
    if cal is None or ref is None or point is None:
        return "UNRESOLVED", None, None, "Missing line or contact reference"
    proxy = SimpleNamespace(cal=cal, reference_image=ref)
    offsets = [UmpirePipeline._line_offset(proxy, frame) for frame in images]
    if any(offset is None for offset in offsets) or np.ptp(offsets, axis=0).max() > 3:
        return "UNRESOLVED", None, None, "Line alignment could not be corroborated around contact"
    offset = np.median(offsets, axis=0)
    signed = cal.signed_bowler_px(np.asarray(point) - offset)
    line = [(np.asarray(p) + offset).round(2).tolist() for p in (cal.p1, cal.p2)]
    if abs(signed) <= cal.band_px + 3:
        return "UNRESOLVED", signed, line, "Contact is too close to the calibrated line"
    if cal.pitch is not None and cv2.pointPolygonTest(np.asarray(cal.pitch, np.float32),
            tuple(map(float, np.asarray(point) - offset)), True) <= 3:
        return "UNRESOLVED", signed, line, "Contact is outside or close to the calibrated pitch edge"
    side = "NO_BALL" if signed > 0 else "LEGAL"
    if side != manual:
        return "UNRESOLVED", signed, line, "Saved reference and calibrated geometry disagree"
    return side, signed, line, "Existing manual contact agrees with aligned calibrated line"


def export(row, cap, detector, event, raw, cal_source, ref):
    count, fps = int(cap.get(7)), cap.get(5)
    manual = row["ground_truth"].replace("-", "_")
    contact = int(row["first_bounce_frame"]) if row["first_bounce_frame"] else None
    point = json.loads(row["first_bounce_xy"]) if row["first_bounce_xy"] else None
    proposal = event.get("candidate") or {}
    proposed_frame = event.get("bounce_frame") or proposal.get("frame")
    proposed_point = event.get("bounce_point") or proposal.get("point")
    start, end = int(row["start_frame"]), int(row["end_exclusive"])
    if proposed_frame is not None and not start <= proposed_frame < end:
        proposed_frame = proposed_point = None
    anchor = contact if contact is not None else proposed_frame
    if anchor is None:
        anchor = min(count - 1, (start + end) // 2)
    indices = list(range(max(0, anchor - 2), min(count, anchor + 3)))
    images = [frame_at(cap, index) for index in indices]
    cal = MiddleLineCalibration.from_dict(raw) if raw else None
    centre_frames = [im for index, im in zip(indices, images) if abs(index - anchor) <= 1]
    verdict, signed, line, reason = audit_side(cal, ref, centre_frames, point, manual)
    displayed_line = line or ([cal.p1, cal.p2] if cal else None)
    tiles, predictions = [], []
    for index, original in zip(indices, images):
        annotated = original.copy()
        if displayed_line:
            cv2.line(annotated, *(tuple(map(round, p)) for p in displayed_line), (255, 230, 0), 3)
        boxes = detector.ball_detections(original)
        for box in boxes:
            a, b, c, d = map(round, box.box)
            cv2.rectangle(annotated, (a, b), (c, d), (0, 240, 255), 3)
            cv2.putText(annotated, f"{box.conf:.2f}", (a, max(22, b - 5)), 0, .75, (0, 240, 255), 2)
            predictions.append({"delivery_id": row["id"], "video": row["video"], "frame": index,
                                "timestamp_s": round(index / fps, 5), "box": box.box,
                                "centre": box.center.tolist(), "confidence": round(box.conf, 4),
                                "status": "unverified detector proposal"})
        if index == proposed_frame and proposed_point:
            cv2.drawMarker(annotated, tuple(map(round, proposed_point)), (230, 60, 245), cv2.MARKER_CROSS, 24, 3)
        if index == contact and point:
            cv2.circle(annotated, tuple(map(round, point)), 11, (70, 255, 100), 3)
        pair = np.hstack([cv2.resize(im, (400, 225)) for im in (original, annotated)])
        tile = cv2.copyMakeBorder(pair, 0, 25, 0, 0, cv2.BORDER_CONSTANT, value=(18, 29, 25))
        cv2.putText(tile, f"{row['video']} | {index} | {index/fps:.3f} s | YOLO boxes {len(boxes)}",
                    (6, 243), 0, .49, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    heading = np.full((58, 800, 3), (24, 53, 42), np.uint8)
    cv2.putText(heading, f"{row['id']} | saved label {manual} | audit {verdict}", (9, 22),
                0, .62, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(heading, f"Original left | proposed contact {proposed_frame or 'unavailable'} | {reason}"[:113],
                (9, 46), 0, .47, (240, 245, 238), 1, cv2.LINE_AA)
    filename = f"{row['id']}.jpg"
    if not cv2.imwrite(str(OUT / filename), np.vstack([heading, *tiles])):
        raise OSError(f"Cannot write {filename}")
    result = dict(delivery_id=row["id"], video=row["video"], source_path=row["source_path"],
                  start_frame=start, end_exclusive=end, release_frame=row["release_frame"],
                  first_bounce_frame=contact, first_bounce_xy=point, saved_label=manual, verified_label=verdict,
                  verification_reason=reason, pitch_side_distance_px=round(signed, 2) if signed is not None else None,
                  calibration_source=str(cal_source) if cal_source else "", aligned_line=line,
                  displayed_line=displayed_line, line_alignment_status="aligned at contact" if line else "saved line only" if cal else "missing",
                  machine_contact_frame=proposed_frame, machine_contact_xy=proposed_point,
                  gallery_anchor_frame=anchor, ball_bbox=None, ball_centre=None, sheet=filename,
                  label_status=row["label_status"], overlap_group="reserved overlap" if row["video"] == "turf2.mp4"
                  else "primary or sample excerpt")
    return result, predictions


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    rows = list(csv.DictReader((SOURCE / "delivery_inventory.csv").open(encoding="utf-8-sig")))
    reports = defaultdict(list)
    for path in sorted((ROOT / "sessions").glob("*/decisions.json"), reverse=True):
        report = read_json(path)
        reports[Path(report.get("video") or "").name].append((path, report))
    calibrations = {}
    for path in sorted((ROOT / "calibration").glob("midline_*.json"), key=lambda p: p.stat().st_mtime):
        raw = read_json(path)
        if raw.get("bowler_reference") and raw.get("video"):
            calibrations[Path(raw["video"]).name] = path
    detector = Detectors(str(ROOT / "models/ball_v2_best.pt"), "", 1280, .15, with_person=False)
    reviewed, predictions = [], []
    for name in sorted({r["video"] for r in rows}):
        group = [r for r in rows if r["video"] == name]
        cap = cv2.VideoCapture(group[0]["source_path"])
        refs = {}
        try:
            for row in group:
                event, raw, source = saved_context(row, reports, calibrations)
                ref = None
                if raw:
                    index = int(raw.get("reference_frame", 0))
                    if index not in refs:
                        refs[index] = frame_at(cap, index)
                    ref = refs[index]
                result, boxes = export(row, cap, detector, event, raw, source, ref)
                reviewed.append(result)
                predictions.extend(boxes)
        finally:
            cap.release()
        print(name, Counter(r["verified_label"] for r in reviewed if r["video"] == name), flush=True)
    write_csv(OUT / "verification_index.csv", reviewed)
    write_csv(OUT / "verified_contact_references.csv", [r for r in reviewed if r["verified_label"] != "UNRESOLVED"])
    write_csv(OUT / "unresolved.csv", [r for r in reviewed if r["verified_label"] == "UNRESOLVED"])
    if predictions:
        write_csv(OUT / "unverified_yolo_boxes.csv", predictions)
    for offset in range(0, len(reviewed), 12):
        page = reviewed[offset:offset + 12]
        links = ["# Verification gallery", "", "[All pages](index.md)", ""]
        for row in page:
            links.extend([f"## {row['delivery_id']}", "",
                          f"Source: [{row['video']}](<{Path(row['source_path']).as_posix()}>) "
                          f"frames {row['start_frame']}–{row['end_exclusive'] - 1}.", "",
                          f"![Original and annotated review frames]({row['sheet']})", ""])
        (OUT / f"page_{offset // 12 + 1:02d}.md").write_text("\n".join(links), encoding="utf-8")
    index = ["# Verification gallery", "", "Original frames are on the left. "
             "Yellow boxes are unverified YOLO proposals. Magenta marks the saved estimated contact. "
             "Green marks the existing manual contact. Cyan marks the saved or aligned line.", "",
             "[Delivery and source-frame index](verification_index.csv)", ""]
    for offset in range(0, len(reviewed), 12):
        page = offset // 12 + 1
        last = reviewed[min(offset + 11, len(reviewed) - 1)]
        index.append(f"- [Page {page:02d} · {reviewed[offset]['delivery_id']} to {last['delivery_id']}](page_{page:02d}.md)")
    (OUT / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    print(f"Exported {len(reviewed)} sheets and {len(predictions)} unverified YOLO boxes.", flush=True)


if __name__ == "__main__":
    main()
