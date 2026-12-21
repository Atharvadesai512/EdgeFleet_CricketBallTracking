"""Triage extracted frames into grouped, prioritized contact sheets.

This reads what batch02_extract_frames.py and batch02_draft_labels.py already
produced. It deletes and relabels nothing:

    * groups frames by delivery and keeps one representative per near-duplicate
      run (originals stay on disk)
    * estimates hand-held camera shift by phase correlation so a static object
      stays at the same stabilized position, then flags repeated detections that
      sit on one spot for a long time (the yellow stump markers)
    * scores floodlight glare so bright, ball-less frames are kept as hard
      negatives for review
    * proposes boxes for in-between frames from temporal interpolation, verified
      against a small bright blob, and marks them UNVERIFIED
    * writes per-delivery contact sheets with filenames and timestamps, plus
      priority sheets and CSVs the review window can consume
    * splits the frames into manual_queue.csv (146 priority frames) and
      secondary_queue.csv (the rest, grouped by delivery, nearest-to-a-detection
      first). No frame is labeled as a negative by either queue.

Nothing here writes verified_labels/ or touches review_status.csv. Proposals
are never ground truth.

    python data_prep/batch02_frame_triage.py --video turf
    python data_prep/batch02_review_labels.py --video turf --queue
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from batch02_common import (
    VIDEOS,
    delivery_folder,
    draft_predictions_path,
    extract_manifest_path,
    list_extracted_frames,
    prep_dir,
    read_status,
    require_train,
    spec,
)

SMALL = (320, 180)
MID = (960, 540)

DUP_RESIDUAL = 1.2       # mean |diff| of the camera-compensated pair, gray levels
DUP_RELATIVE = 0.55      # or this share of the delivery's median pair difference
DUP_BALL_MOVE = 0.012    # normalized; below this the ball has not visibly moved
STATIC_RADIUS = 10.0     # px in SMALL space, anchored on the cluster's first member
STATIC_MIN_FRAMES = 3
STATIC_MIN_SPAN = 1.0    # seconds; a lofted ball does not hold one spot this long
STATIC_MAX_SPREAD = 8.0  # px in SMALL space

CONFIDENT = 0.35
GLARE_LEVEL = 245
GLARE_PERCENTILE = 95
LOCAL_GLARE = 0.30
BALL_GRAY = 165

STYLES = {
    # name: cell width, cell height, label bar, columns, rows, zoom size, font
    "large": (420, 236, 46, 4, 4, 120, 0.42),
    "compact": (300, 169, 30, 6, 5, 84, 0.34),
}

BUCKET_COLOR = {
    "ball_confident": (60, 200, 60),
    "ball_weak": (0, 165, 255),
    "stump_suspect": (40, 40, 230),
    "proposal": (220, 220, 40),
    "glare": (220, 60, 220),
    "no_detection": (170, 170, 170),
    "duplicate": (90, 90, 90),
}

# what to look at first: real ball evidence, then proposals, then glare, then
# dismissals of the static marker detections (cheap and safe to leave for last)
BUCKET_ORDER = {
    "ball_confident": 0,
    "ball_weak": 1,
    "proposal": 1,
    "big_jump": 2,
    "glare": 2,
    "stump_suspect": 3,
}

PRIORITY = {
    "stump_suspect": 4,
    "ball_confident": 3,
    "big_jump": 2,
    "ball_weak": 2,
    "proposal": 2,
    "glare": 1,
    "no_detection": 1,
}


# --- io helpers ---------------------------------------------------------------


def read_drafts(key: str) -> dict[tuple[int, int], list[dict]]:
    drafts: dict[tuple[int, int], list[dict]] = {}
    path = draft_predictions_path(key)
    if not path.is_file():
        return drafts
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            drafts.setdefault((int(row["delivery_id"]), int(row["frame"])), []).append(
                {
                    "conf": float(row["confidence"]),
                    "xc": float(row["x_center"]),
                    "yc": float(row["y_center"]),
                    "bw": float(row["width"]),
                    "bh": float(row["height"]),
                }
            )
    return drafts


def read_times(key: str) -> dict[tuple[int, int], float]:
    times: dict[tuple[int, int], float] = {}
    path = extract_manifest_path(key)
    if not path.is_file():
        return times
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            times[(int(row["delivery_id"]), int(row["frame"]))] = float(row["time_seconds"])
    return times


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fields})


# --- per frame analysis -------------------------------------------------------


def frame_metrics(image_path: Path) -> dict:
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"Could not read {image_path}")
    small = cv2.resize(cv2.GaussianBlur(gray, (5, 5), 0), SMALL, interpolation=cv2.INTER_AREA)
    glare = float(np.mean(gray >= GLARE_LEVEL))
    bright = float(np.percentile(gray, 99.9))
    # sharpness proxy: a soft or motion-blurred frame loses high-frequency detail
    probe = cv2.resize(gray, (640, 360), interpolation=cv2.INTER_AREA)
    sharp = float(cv2.Laplacian(probe, cv2.CV_32F).var())
    return {
        "gray": gray,
        "small": small.astype(np.float32) / 255.0,
        "glare": glare,
        "bright": bright,
        "sharp": sharp,
    }


def align(prev: np.ndarray, cur: np.ndarray) -> tuple[tuple[float, float], float]:
    """Shift of cur relative to prev in SMALL pixels, and the leftover residual.

    The shift is applied as an integer roll: the shake is about one pixel at
    1080p, so interpolation would add more error than it removes.
    """
    window = cv2.createHanningWindow((prev.shape[1], prev.shape[0]), cv2.CV_32F)
    try:
        # phaseCorrelate overwrites its inputs, so hand it throwaway copies
        (dx, dy), _ = cv2.phaseCorrelate(prev.copy(), cur.copy(), window)
    except cv2.error:
        dx = dy = 0.0
    pad = 6
    limit_x, limit_y = prev.shape[1] // 4, prev.shape[0] // 4
    best: tuple[tuple[float, float], float] | None = None
    for sx, sy in ((dx, dy), (-dx, -dy)):
        ix, iy = int(round(sx)), int(round(sy))
        if abs(ix) >= limit_x or abs(iy) >= limit_y:
            continue
        shifted = np.roll(prev, (iy, ix), axis=(0, 1))
        residual = float(
            np.mean(np.abs(shifted[pad:-pad, pad:-pad] - cur[pad:-pad, pad:-pad])) * 255.0
        )
        if best is None or residual < best[1]:
            best = ((float(ix), float(iy)), residual)
    if best is None:
        return (0.0, 0.0), 255.0
    return best


def yellow_ratio(gray_image: np.ndarray, box: dict) -> float:
    height, width = gray_image.shape[:2]
    x1 = int(max(0, (box["xc"] - box["bw"]) * width))
    x2 = int(min(width, (box["xc"] + box["bw"]) * width))
    y1 = int(max(0, (box["yc"] - box["bh"]) * height))
    y2 = int(min(height, (box["yc"] + box["bh"]) * height))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0
    crop = cv2.cvtColor(gray_image[y1:y2, x1:x2], cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (18, 70, 70), (40, 255, 255))
    return float(np.count_nonzero(mask) / mask.size)


def patch_glare(gray_image: np.ndarray, box: dict) -> float:
    """Share of blown-out pixels inside a detection: the ball next to a streak."""
    height, width = gray_image.shape[:2]
    x1 = int(max(0, (box["xc"] - box["bw"]) * width))
    x2 = int(min(width, (box["xc"] + box["bw"]) * width))
    y1 = int(max(0, (box["yc"] - box["bh"]) * height))
    y2 = int(min(height, (box["yc"] + box["bh"]) * height))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0
    crop = gray_image[y1:y2, x1:x2]
    return float(np.count_nonzero(crop >= GLARE_LEVEL) / crop.size)


def find_blob(mid: np.ndarray, cx: float, cy: float, radius: float) -> dict | None:
    """Look for a small bright blob near (cx, cy) in MID coordinates."""
    height, width = mid.shape[:2]
    x1 = int(max(0, cx - radius))
    x2 = int(min(width, cx + radius))
    y1 = int(max(0, cy - radius))
    y2 = int(min(height, cy + radius))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    roi = mid[y1:y2, x1:x2]
    _, mask = cv2.threshold(roi, BALL_GRAY, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 10 <= area <= 900:
            continue
        bx, by, bw, bh = cv2.boundingRect(contour)
        if bw < 2 or bh < 2 or max(bw, bh) / max(1, min(bw, bh)) > 3.0:
            continue
        px = x1 + bx + bw / 2
        py = y1 + by + bh / 2
        distance = math.hypot(px - cx, py - cy)
        if distance > radius * 0.8:
            continue
        score = area / max(1.0, distance + 2.0)
        if best is None or score > best["score"]:
            pad = max(2.0, 0.35 * max(bw, bh))
            best = {
                "score": score,
                "box": (
                    (px + 0) / width,
                    (py + 0) / height,
                    (bw + 2 * pad) / width,
                    (bh + 2 * pad) / height,
                ),
                "distance": distance,
                "found": (px, py),
            }
    return best


def lk_probe(mid_a: np.ndarray, mid_b: np.ndarray, cx: float, cy: float) -> float | None:
    """How far optical flow carries the patch around (cx, cy) between two frames."""
    grid = np.float32(
        [[[cx + dx, cy + dy]] for dx in (-6, 0, 6) for dy in (-6, 0, 6)]
    )
    moved, status, _ = cv2.calcOpticalFlowPyrLK(
        mid_a,
        mid_b,
        grid,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if moved is None or status is None:
        return None
    keep = status.reshape(-1) == 1
    if np.count_nonzero(keep) < 3:
        return None
    delta = moved.reshape(-1, 2)[keep] - grid.reshape(-1, 2)[keep]
    return float(np.median(np.linalg.norm(delta, axis=1)))


# --- sheets -------------------------------------------------------------------


def annotate(image: np.ndarray, receipt: dict, style: str = "large") -> np.ndarray:
    """Scale the frame into a cell, mark candidates, and add a zoom inset."""
    cell_w, cell_h, _, _, _, inset_side, _ = STYLES[style]
    height, width = image.shape[:2]
    cell = cv2.resize(image, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
    sx = cell_w / width
    sy = cell_h / height

    def scaled(box):
        xc, yc, bw, bh = box
        x1 = (xc - bw / 2) * width * sx
        y1 = (yc - bh / 2) * height * sy
        x2 = (xc + bw / 2) * width * sx
        y2 = (yc + bh / 2) * height * sy
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half_w = max(7.0, (x2 - x1) / 2 + 4)
        half_h = max(7.0, (y2 - y1) / 2 + 4)
        return (int(cx - half_w), int(cy - half_h)), (int(cx + half_w), int(cy + half_h))

    inset_source = None
    for kind, boxes in (
        ("stump", receipt.get("stump_boxes", [])),
        ("ball", receipt.get("ball_boxes", [])),
        ("proposal", receipt.get("proposal_boxes", [])),
    ):
        color = {
            "stump": BUCKET_COLOR["stump_suspect"],
            "ball": BUCKET_COLOR["ball_confident"],
            "proposal": BUCKET_COLOR["proposal"],
        }[kind]
        for index, box in enumerate(boxes):
            p1, p2 = scaled(box)
            cv2.rectangle(cell, p1, p2, color, 2)
            if kind == "ball" and inset_source is None:
                inset_source = (box, color)
            if kind == "stump":
                cv2.putText(cell, "MARKER?", (p1[0], max(12, p1[1] - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)
            if kind == "proposal":
                cv2.putText(cell, "prop", (p1[0], max(12, p1[1] - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

    if inset_source is not None:
        box, color = inset_source
        xc, yc, bw, bh = box
        cx, cy = xc * width, yc * height
        span = max(90.0, 5.0 * bw * width, 5.0 * bh * height)
        x1 = int(max(0, cx - span / 2))
        y1 = int(max(0, cy - span / 2))
        x2 = int(min(width, x1 + span))
        y2 = int(min(height, y1 + span))
        crop = image[y1:y2, x1:x2]
        if crop.size:
            side = inset_side
            crop = cv2.resize(crop, (side, side), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(crop, (0, 0), (side - 1, side - 1), color, 2)
            cell[cell_h - side:cell_h, cell_w - side:cell_w] = crop
    return cell


def audit_montage(entries: list[dict], title: str, out_path: Path) -> None:
    """One crop per detection, so a human can confirm what the rule kept or killed."""
    if not entries:
        return
    side, cols, bar = 170, 8, 30
    rows_count = (len(entries) + cols - 1) // cols
    sheet = np.full((40 + rows_count * (side + bar), cols * side, 3), 20, np.uint8)
    cv2.putText(sheet, f"{title} ({len(entries)} boxes)", (12, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    for index, entry in enumerate(entries):
        image = cv2.imread(str(entry["path"]))
        if image is None:
            continue
        height, width = image.shape[:2]
        xc, yc, bw, bh = entry["box"]
        span = max(120.0, 5.5 * max(bw * width, bh * height))
        cx, cy = xc * width, yc * height
        x1 = int(min(max(0, cx - span / 2), max(0, width - span)))
        y1 = int(min(max(0, cy - span / 2), max(0, height - span)))
        crop = image[y1:int(y1 + span), x1:int(x1 + span)]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (side, side), interpolation=cv2.INTER_NEAREST)
        scale = side / max(1.0, span)
        bx1 = int((xc - bw / 2) * width - x1) * scale
        by1 = int((yc - bh / 2) * height - y1) * scale
        bx2 = int((xc + bw / 2) * width - x1) * scale
        by2 = int((yc + bh / 2) * height - y1) * scale
        cv2.rectangle(crop, (int(bx1), int(by1)), (int(bx2), int(by2)), entry["color"], 2)
        col = index % cols
        row = index // cols
        y = 40 + row * (side + bar)
        sheet[y:y + side, col * side:(col + 1) * side] = crop
        cv2.putText(sheet, entry["label"][:34], (col * side + 4, y + side + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, entry["color"], 1)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


def draw_sheet(rows: list[dict], title: str, out_path: Path, style: str = "large") -> None:
    if not rows:
        return
    cell_w, cell_h, bar_h, cols, rows_per_page, _, font = STYLES[style]
    per_page = cols * rows_per_page
    pages = [rows[i:i + per_page] for i in range(0, len(rows), per_page)]
    legend = (
        "green box = ball candidate   cyan box = tracking proposal (unverified)   "
        "red box = repeated static detection (marker/pole?)   "
        "magenta edge = bright glare frame"
    )
    for page_index, page in enumerate(pages, start=1):
        height = 76 + rows_per_page * (cell_h + bar_h)
        sheet = np.full((height, cols * cell_w, 3), 24, np.uint8)
        cv2.putText(sheet, f"{title}  ({len(rows)} frames, page {page_index}/{len(pages)})",
                    (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(sheet, legend, (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 180, 180), 1)
        for index, row in enumerate(page):
            col = index % cols
            line = index // cols
            image = cv2.imread(str(row["path"]))
            if image is None:
                continue
            cell = annotate(image, row, style)
            x = col * cell_w
            y = 76 + line * (cell_h + bar_h)
            sheet[y:y + cell_h, x:x + cell_w] = cell
            bar = sheet[y + cell_h:y + cell_h + bar_h, x:x + cell_w]
            bar[:] = (40, 40, 40)
            accent = BUCKET_COLOR.get(row["primary"], (150, 150, 150))
            bar[:, 0:6] = accent
            cv2.putText(bar, f"D{row['delivery_id']:03d} {row['image']} {row['time']:.2f}s",
                        (12, int(bar_h * 0.45)), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), 1)
            if bar_h >= 40:
                cv2.putText(bar, row["label"][:74], (12, int(bar_h * 0.85)),
                            cv2.FONT_HERSHEY_SIMPLEX, font - 0.04, accent, 1)
        suffix = "" if len(pages) == 1 else f"_{page_index}"
        target = out_path.with_name(f"{out_path.stem}{suffix}{out_path.suffix}")
        cv2.imwrite(str(target), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])


# --- main ---------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Group and prioritize frames for review")
    parser.add_argument("--video", default="turf", choices=sorted(VIDEOS))
    args = parser.parse_args()
    key = args.video
    require_train(key)

    frames = list_extracted_frames(key)
    if not frames:
        raise RuntimeError(
            f"No extracted frames. Run python data_prep/batch02_extract_frames.py --video {key}"
        )
    drafts = read_drafts(key)
    times = read_times(key)
    status = read_status(key)
    triage_dir = prep_dir(key) / "triage"
    sheets_dir = triage_dir / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    by_delivery: dict[int, list[dict]] = {}
    for frame in frames:
        by_delivery.setdefault(frame["delivery_id"], []).append(frame)
    for items in by_delivery.values():
        items.sort(key=lambda item: item["frame"])

    staged: list[dict] = []
    stump_rows: list[dict] = []
    proposal_rows: list[dict] = []
    lk_trials = lk_hits = 0

    for delivery_id in sorted(by_delivery):
        items = by_delivery[delivery_id]
        metrics = [frame_metrics(item["image"]) for item in items]
        mids = [cv2.resize(cv2.imread(str(item["image"]), cv2.IMREAD_GRAYSCALE), MID,
                           interpolation=cv2.INTER_AREA) for item in items]

        # camera shift and duplicates
        shifts = [(0.0, 0.0)]
        residuals = [0.0]
        for index in range(1, len(items)):
            shift, residual = align(metrics[index - 1]["small"], metrics[index]["small"])
            shifts.append(shift)
            residuals.append(residual)
        cumulative = np.cumsum(np.array(shifts, dtype=float), axis=0)

        scene_median = float(np.median(residuals[1:])) if len(residuals) > 1 else 0.0
        dup_cut = max(DUP_RESIDUAL, DUP_RELATIVE * scene_median)
        near_cut = max(DUP_RESIDUAL, 0.8 * scene_median)

        rows = []
        for index, item in enumerate(items):
            frame_id = (delivery_id, item["frame"])
            boxes = drafts.get(frame_id, [])
            glare = metrics[index]["glare"]
            rows.append(
                {
                    "delivery_id": delivery_id,
                    "frame": item["frame"],
                    "time": times.get(frame_id, item["frame"] / 59.97),
                    "path": item["image"],
                    "image": item["image"].name,
                    "residual": round(residuals[index], 2),
                    "dup_cut": round(dup_cut, 2),
                    "near_cut": round(near_cut, 2),
                    "glare": glare,
                    "bright": metrics[index]["bright"],
                    "sharp": metrics[index]["sharp"],
                    "drafts": boxes,
                    "cum": cumulative[index],
                    "mid": mids[index],
                    "gray": metrics[index]["gray"],
                    "group": None,
                    "representative": False,
                    "stump_boxes": [],
                    "ball_boxes": [],
                    "ball_confs": [],
                    "proposal_boxes": [],
                    "proposal_scores": [],
                    "buckets": [],
                    "note": "",
                    "status": status.get(frame_id, "pending"),
                }
            )

        # near-duplicate runs: nothing new for the ball, so one frame is enough
        group = 0
        rows[0]["group"] = 0
        for index in range(1, len(rows)):
            previous = rows[index - 1]
            prev_centers = [(b["xc"], b["yc"]) for b in previous["drafts"]]
            cur_centers = [(b["xc"], b["yc"]) for b in rows[index]["drafts"]]
            if prev_centers and cur_centers:
                # a stationary detection keeps its pose; a moving ball does not
                same_ball = min(
                    math.hypot(px - cx, py - cy)
                    for px, py in prev_centers
                    for cx, cy in cur_centers
                ) < DUP_BALL_MOVE
            else:
                same_ball = not prev_centers and not cur_centers
            duplicate = rows[index]["residual"] < rows[index]["dup_cut"] and same_ball
            if not duplicate:
                group += 1
            rows[index]["group"] = group

        # representative: prefer a frame that has a draft, else the middle of the run
        runs: dict[int, list[dict]] = {}
        for row in rows:
            runs.setdefault(row["group"], []).append(row)
        for members in runs.values():
            best = max(members, key=lambda r: (len(r["drafts"]), max([b["conf"] for b in r["drafts"]] or [0.0])))
            best["representative"] = True
            for other in members:
                if other is not best:
                    other["note"] = f"duplicate of {best['image']}"

        # static detections: same stabilized spot, long time span -> stump marker
        points = []
        for row in rows:
            for box in row["drafts"]:
                points.append(
                    {
                        "row": row,
                        "box": box,
                        "wx": box["xc"] * SMALL[0] - row["cum"][0],
                        "wy": box["yc"] * SMALL[1] - row["cum"][1],
                    }
                )
        points.sort(key=lambda p: (p["row"]["frame"], p["box"]["conf"]))
        clusters: list[dict] = []
        for point in points:
            home = None
            for cluster in clusters:
                if math.hypot(point["wx"] - cluster["ax"], point["wy"] - cluster["ay"]) <= STATIC_RADIUS:
                    home = cluster
                    break
            if home is None:
                clusters.append({"ax": point["wx"], "ay": point["wy"], "items": [point]})
            else:
                home["items"].append(point)
        for cluster in clusters:
            members = cluster["items"]
            frames_set = {member["row"]["frame"] for member in members}
            span = max(m["row"]["time"] for m in members) - min(m["row"]["time"] for m in members)
            spread = max(
                math.hypot(m["wx"] - cluster["ax"], m["wy"] - cluster["ay"]) for m in members
            )
            static = (
                len(frames_set) >= STATIC_MIN_FRAMES
                and span >= STATIC_MIN_SPAN
                and spread <= STATIC_MAX_SPREAD
            )
            for member in members:
                box = member["box"]
                entry = (box["xc"], box["yc"], box["bw"], box["bh"])
                if static:
                    member["row"]["stump_boxes"].append(entry)
                    stump_rows.append(
                        {
                            "delivery_id": delivery_id,
                            "frame": member["row"]["frame"],
                            "image": member["row"]["image"],
                            "time": round(member["row"]["time"], 3),
                            "confidence": round(box["conf"], 4),
                            "x_center": round(box["xc"], 4),
                            "y_center": round(box["yc"], 4),
                            "width": round(box["bw"], 4),
                            "height": round(box["bh"], 4),
                            "cluster_frames": len(frames_set),
                            "cluster_span_s": round(span, 2),
                            "cluster_spread_px": round(spread, 2),
                            "yellow_ratio": round(yellow_ratio(member["row"]["gray"], box), 3),
                            "verdict": "static detection, not a moving ball",
                        }
                    )
                else:
                    member["row"]["ball_boxes"].append(entry)
                    member["row"]["ball_confs"].append(box["conf"])

        # interpolation between two real candidates, verified against a bright blob
        ball_frames = [row for row in rows if row["ball_boxes"]]
        for left, right in zip(ball_frames, ball_frames[1:]):
            gap = right["frame"] - left["frame"]
            if gap <= 1 or gap > 4 * 8:
                continue
            in_between = [row for row in rows if left["frame"] < row["frame"] < right["frame"]]
            if not in_between:
                continue
            for row in in_between:
                weight = (row["frame"] - left["frame"]) / max(1, gap)
                cx = (left["ball_boxes"][0][0] * (1 - weight) + right["ball_boxes"][0][0] * weight) * MID[0]
                cy = (left["ball_boxes"][0][1] * (1 - weight) + right["ball_boxes"][0][1] * weight) * MID[1]
                radius = 55 + 40 * weight * (1 - weight) * 4
                found = find_blob(row["mid"], cx, cy, radius)
                if found is None:
                    continue
                row["proposal_boxes"].append(found["box"])
                row["proposal_scores"].append(round(found["score"], 2))
                proposal_rows.append(
                    {
                        "delivery_id": delivery_id,
                        "frame": row["frame"],
                        "image": row["image"],
                        "time": round(row["time"], 3),
                        "left_frame": left["frame"],
                        "right_frame": right["frame"],
                        "predicted_x": round(cx / MID[0], 4),
                        "predicted_y": round(cy / MID[1], 4),
                        "found_x": round(found["found"][0] / MID[0], 4),
                        "found_y": round(found["found"][1] / MID[1], 4),
                        "offset_px": round(found["distance"], 1),
                        "score": round(found["score"], 2),
                        "status": "UNVERIFIED proposal",
                    }
                )

        # optical flow feasibility on consecutive candidate frames
        for left, right in zip(
            [row for row in rows if row["ball_boxes"]],
            [row for row in rows if row["ball_boxes"]][1:],
        ):
            if right["frame"] - left["frame"] > 12:
                continue
            lk_trials += 1
            box = left["ball_boxes"][0]
            step = lk_probe(left["mid"], right["mid"], box[0] * MID[0], box[1] * MID[1])
            if step is None:
                continue
            observed = math.hypot(
                (right["ball_boxes"][0][0] - box[0]) * MID[0],
                (right["ball_boxes"][0][1] - box[1]) * MID[1],
            )
            if abs(step - observed) <= max(6.0, 0.3 * observed):
                lk_hits += 1

        # buckets and priority
        jump = [0.0]
        for previous, current in zip(rows, rows[1:]):
            if previous["ball_boxes"] and current["ball_boxes"]:
                jump.append(
                    math.hypot(
                        (current["ball_boxes"][0][0] - previous["ball_boxes"][0][0]) * 1.777,
                        (current["ball_boxes"][0][1] - previous["ball_boxes"][0][1]),
                    )
                )
            else:
                jump.append(0.0)
        glare_cut = float(np.percentile([row["glare"] for row in rows], GLARE_PERCENTILE))
        for row in rows:
            boxes = row["drafts"]
            row["local_glare"] = max((patch_glare(row["gray"], box) for box in boxes), default=0.0)
            row["glare_cut"] = glare_cut
            del row["mid"]
            del row["gray"]

        for row, step in zip(rows, jump):
            if row["stump_boxes"]:
                row["buckets"].append("stump_suspect")
            if row["ball_boxes"]:
                top = max(row["ball_confs"])
                row["buckets"].append("ball_confident" if top >= CONFIDENT else "ball_weak")
            if row["proposal_boxes"]:
                row["buckets"].append("proposal")
            if row["glare"] >= row["glare_cut"] or row["local_glare"] >= LOCAL_GLARE:
                row["buckets"].append("glare")
            if not row["drafts"] and not row["proposal_boxes"]:
                row["buckets"].append("no_detection")
            if step >= 0.08:
                row["buckets"].append("big_jump")
            if not row["representative"]:
                row["buckets"].append("duplicate")
            row["priority"] = sum(PRIORITY.get(name, 0) for name in row["buckets"])
            row["primary"] = (
                "stump_suspect"
                if "stump_suspect" in row["buckets"]
                else "ball_confident"
                if "ball_confident" in row["buckets"]
                else "ball_weak"
                if "ball_weak" in row["buckets"]
                else "proposal"
                if "proposal" in row["buckets"]
                else "glare"
                if "glare" in row["buckets"]
                else "no_detection"
            )
            parts = []
            if row["stump_boxes"]:
                parts.append(f"{len(row['stump_boxes'])} marker?")
            if row["ball_boxes"]:
                parts.append(f"ball {max(row['ball_confs']):.2f}")
            if row["proposal_boxes"]:
                parts.append(f"prop {max(row['proposal_scores']):.2f}")
            if not row["drafts"]:
                parts.append("no det")
            if "glare" in row["buckets"]:
                parts.append(f"glare {row['glare'] * 100:.1f}%")
            row["label"] = " | ".join(parts) or "plain"

            if not row["representative"]:
                row["action"] = "not shown - duplicate"
            elif row["stump_boxes"]:
                row["action"] = "decide: ball or marker (N if none)"
            elif row["ball_boxes"]:
                row["action"] = "verify ball box, then A or S"
            elif row["proposal_boxes"]:
                row["action"] = "check proposal, then S or N"
            elif "glare" in row["buckets"]:
                row["action"] = "glare frame - keep as hard negative if no ball"
            else:
                row["action"] = "no detection - N if empty, S if ball hidden"
            staged.append(row)

    # --- outputs -------------------------------------------------------------
    fields = [
        "delivery_id", "frame", "time", "image", "group", "representative",
        "residual", "near_static", "glare", "bright", "sharp", "drafts", "best_conf",
        "stump_suspect", "proposal", "buckets", "priority", "action", "status",
    ]
    out_rows = []
    for row in staged:
        out_rows.append(
            {
                "delivery_id": row["delivery_id"],
                "frame": row["frame"],
                "time": round(row["time"], 3),
                "image": row["image"],
                "group": row["group"],
                "representative": int(row["representative"]),
                "residual": row["residual"],
                "near_static": int(0 < row["residual"] < row["near_cut"]),
                "glare": round(row["glare"], 4),
                "bright": round(row["bright"], 1),
                "sharp": round(row["sharp"], 1),
                "drafts": len(row["drafts"]),
                "best_conf": round(max(row["ball_confs"]), 3) if row["ball_confs"] else "",
                "stump_suspect": len(row["stump_boxes"]),
                "proposal": len(row["proposal_boxes"]),
                "buckets": "|".join(row["buckets"]),
                "priority": row["priority"],
                "action": row["action"],
                "status": row["status"],
            }
        )
    write_csv(triage_dir / "frame_triage.csv", out_rows, fields)
    write_csv(
        triage_dir / "stump_candidates.csv",
        stump_rows,
        ["delivery_id", "frame", "image", "time", "confidence", "x_center", "y_center",
         "width", "height", "cluster_frames", "cluster_span_s", "cluster_spread_px",
         "yellow_ratio", "verdict"],
    )
    write_csv(
        triage_dir / "tracking_proposals.csv",
        proposal_rows,
        ["delivery_id", "frame", "image", "time", "left_frame", "right_frame",
         "predicted_x", "predicted_y", "found_x", "found_y", "offset_px", "score", "status"],
    )

    def queue_rank(row: dict) -> tuple:
        rank = min((BUCKET_ORDER.get(name, 9) for name in row["buckets"]), default=9)
        return (rank, -row["priority"], row["delivery_id"], row["frame"])

    queue = [
        row for row in staged
        if row["representative"] and (row["priority"] >= 2 or "glare" in row["buckets"])
    ]
    queue.sort(key=queue_rank)
    write_csv(
        triage_dir / "manual_queue.csv",
        [
            {
                "delivery_id": row["delivery_id"],
                "frame": row["frame"],
                "time": round(row["time"], 3),
                "image": row["image"],
                "priority": row["priority"],
                "buckets": "|".join(row["buckets"]),
                "action": row["action"],
            }
            for row in queue
        ],
        ["delivery_id", "frame", "time", "image", "priority", "buckets", "action"],
    )

    # secondary queue: the remaining frames, grouped by delivery, ordered so the
    # frames most likely to hide something come first. Nothing is labeled here.
    primary_ids = {(row["delivery_id"], row["frame"]) for row in queue}
    ball_frames: dict[int, list[int]] = {}
    for row in staged:
        if row["ball_boxes"]:
            ball_frames.setdefault(row["delivery_id"], []).append(row["frame"])
    sharp_values: dict[int, list[float]] = {}
    for row in staged:
        sharp_values.setdefault(row["delivery_id"], []).append(row["sharp"])
    # only a real outlier is worth showing: this footage is uniformly sharp, so a
    # quartile rule would flag a quarter of the frames for no reason
    blur_cut = {d: 0.78 * float(np.median(v)) for d, v in sharp_values.items()}
    # distance is measured in extracted frames, not source frames: at 8 fps the
    # saved frame numbers are about eight source frames apart
    positions: dict[int, dict[int, int]] = {}
    for delivery_id in sharp_values:
        items = [row for row in staged if row["delivery_id"] == delivery_id]
        positions[delivery_id] = {row["frame"]: index for index, row in enumerate(items)}
    ball_positions = {
        d: sorted(positions[d][f] for f in frames if f in positions[d])
        for d, frames in ball_frames.items()
    }

    secondary = []
    for row in staged:
        if not row["representative"]:
            continue
        if (row["delivery_id"], row["frame"]) in primary_ids:
            continue
        nearest = None
        here = positions[row["delivery_id"]].get(row["frame"])
        nearby = ball_positions.get(row["delivery_id"], [])
        if here is not None and nearby:
            nearest = min(abs(here - other) for other in nearby)
        reasons = []
        rank = 3
        if nearest is not None and 0 < nearest <= 2:
            reasons.append(f"possible missed ball ({nearest} extracted frames from a detection)")
            rank = 0
        if row["sharp"] <= blur_cut.get(row["delivery_id"], 0.0):
            reasons.append("softer than the rest of the delivery - motion blur check")
            rank = min(rank, 1)
        if "glare" in row["buckets"]:
            reasons.append("bright glare")
            rank = min(rank, 2)
        if not reasons:
            reasons.append("no detection, steady frame")
        secondary.append(
            {
                "delivery_id": row["delivery_id"],
                "frame": row["frame"],
                "time": round(row["time"], 3),
                "image": row["image"],
                "rank": rank,
                "reason": "; ".join(reasons),
                "sharp": round(row["sharp"], 1),
                "glare": round(row["glare"], 4),
                "frames_to_detection": "" if nearest is None else nearest,
                "status": row["status"],
            }
        )
    secondary.sort(key=lambda row: (row["delivery_id"], row["rank"], row["frame"]))
    write_csv(
        triage_dir / "secondary_queue.csv",
        secondary,
        ["delivery_id", "frame", "time", "image", "rank", "reason", "sharp",
         "glare", "frames_to_detection", "status"],
    )

    # audit crops: confirm the static rule killed markers and kept the ball
    audit_montage(
        [
            {
                "path": delivery_folder(key, row["delivery_id"]) / row["image"],
                "box": (row["x_center"], row["y_center"], row["width"], row["height"]),
                "color": BUCKET_COLOR["stump_suspect"],
                "label": f"D{row['delivery_id']:03d} {row['frame']} y={row['yellow_ratio']:.2f} span={row['cluster_span_s']:.1f}s",
            }
            for row in stump_rows
        ],
        "Rejected as static stump marker",
        triage_dir / "audit_stump_rejected.jpg",
    )
    audit_montage(
        [
            {
                "path": row["path"],
                "box": row["ball_boxes"][0],
                "color": BUCKET_COLOR["ball_confident"],
                "label": f"D{row['delivery_id']:03d} {row['frame']} c={max(row['ball_confs']):.2f}",
            }
            for row in staged
            if row["ball_boxes"]
        ][:48],
        "Kept as moving ball candidate",
        triage_dir / "audit_ball_kept.jpg",
    )

    # sheets: a compact timeline per delivery, then the prioritized queue
    for delivery_id in sorted(by_delivery):
        rows = [row for row in staged if row["delivery_id"] == delivery_id and row["representative"]]
        rows.sort(key=lambda row: row["frame"])
        draw_sheet(
            rows,
            f"Delivery {delivery_id:03d} timeline - keep, marked or skipped",
            sheets_dir / f"timeline_delivery_{delivery_id:03d}.jpg",
            "compact",
        )
    draw_sheet(queue, "Priority review queue - one decision per frame",
               sheets_dir / "priority.jpg", "compact")

    total = len(staged)
    duplicates = sum(1 for row in staged if not row["representative"])
    ball_drafts = sum(len(row["ball_boxes"]) for row in staged)
    stump = len(stump_rows)
    glare_rows = [row for row in staged if "glare" in row["buckets"] and row["representative"]]
    summary = {
        "frames": total,
        "duplicates_removable": duplicates,
        "near_static_frames": sum(1 for row in staged if 0 < row["residual"] < row["near_cut"]),
        "representatives": total - duplicates,
        "draft_boxes": sum(len(row["drafts"]) for row in staged),
        "ball_candidates_kept": ball_drafts,
        "stump_marker_boxes_rejected": stump,
        "proposals_unverified": len(proposal_rows),
        "glare_representatives": len(glare_rows),
        "manual_queue": len(queue),
        "secondary_queue": len(secondary),
        "secondary_missed_ball": sum(1 for row in secondary if row["rank"] == 0),
        "secondary_blur": sum(1 for row in secondary if "motion blur" in row["reason"]),
        "lk_trials": lk_trials,
        "lk_consistent": lk_hits,
        "already_decided": sum(1 for row in staged if row["status"] != "pending"),
        "duplicate_threshold_abs": DUP_RESIDUAL,
        "duplicate_threshold_relative": DUP_RELATIVE,
    }
    (triage_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Triage finished")
    for name, value in summary.items():
        print(f"  {name}: {value}")
    print(f"  sheets: {sheets_dir}")
    print(f"  queue:  {triage_dir / 'manual_queue.csv'}")
    print(f"  second: {triage_dir / 'secondary_queue.csv'}")
    print(f"Next: python data_prep/batch02_review_labels.py --video {key} --queue")
    print(f"Then: python data_prep/batch02_review_labels.py --video {key} --secondary")


if __name__ == "__main__":
    main()
