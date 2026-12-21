"""
Hybrid cricket-ball detector for a FIXED camera.

Combines:
  1. YOLO detections (appearance evidence)
  2. MOG2 background subtraction (motion candidates)
  3. Lucas-Kanade optical flow (short-term motion estimate)
  4. A lightweight constant-velocity tracker (gap bridging)

This is an experimental detector. Motion candidates are NOT ground truth.
It does not overwrite existing project files.

Run from TURF_PROJECT:
  python hybrid_ball_detector.py
  python hybrid_ball_detector.py --delivery 10
"""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


VIDEO = Path("sample_4min.mp4")
MODEL = Path("models/best_640.pt")
WINDOWS = Path("new_dataset/delivery_windows.csv")
OUT = Path("results/hybrid_detection")


def center_of(box):
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2-ax1) * max(0, ay2-ay1)
    area_b = max(0, bx2-bx1) * max(0, by2-by1)
    return inter / (area_a + area_b - inter + 1e-6)


def yolo_candidates(result):
    items = []
    if result.boxes is None:
        return items
    for b in result.boxes:
        xyxy = b.xyxy[0].cpu().numpy().astype(float)
        conf = float(b.conf[0].cpu())
        cls = int(b.cls[0].cpu())
        x1, y1, x2, y2 = xyxy
        w, h = x2-x1, y2-y1
        if w <= 0 or h <= 0:
            continue
        items.append({
            "box": [x1, y1, x2, y2],
            "center": center_of([x1, y1, x2, y2]),
            "confidence": conf,
            "class_id": cls,
            "width": w,
            "height": h,
            "source": "YOLO",
        })
    return items


def motion_candidates(mask, frame_shape):
    """Extract compact foreground blobs from MOG2."""
    h, w = frame_shape[:2]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    items = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 3 or area > max(1200, (w*h)*0.0008):
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 2 or bh < 2:
            continue
        # Cricket-ball candidates should be compact; tolerate motion blur.
        aspect = bw / float(bh)
        if aspect < 0.25 or aspect > 4.0:
            continue
        perimeter = cv2.arcLength(c, True)
        circularity = (4.0 * math.pi * area / (perimeter*perimeter + 1e-6))
        compactness = min(1.0, circularity)
        items.append({
            "box": [float(x), float(y), float(x+bw), float(y+bh)],
            "center": np.array([x+bw/2.0, y+bh/2.0], dtype=np.float32),
            "area": float(area),
            "compactness": float(compactness),
            "source": "MOTION",
        })
    return items


def optical_flow_point(prev_gray, gray, point):
    if prev_gray is None or point is None:
        return None
    p0 = np.array([[point]], dtype=np.float32)
    p1, status, err = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, p0, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
    )
    if p1 is None or status is None or status[0, 0] != 1:
        return None
    q = p1[0, 0]
    if not np.isfinite(q).all():
        return None
    return q.astype(np.float32)


def choose_candidate(yolos, motions, predicted, frame_shape):
    """Prefer YOLO; use motion only as a cautious fallback near predicted path."""
    h, w = frame_shape[:2]

    # YOLO candidate score: confidence plus continuity, if a track exists.
    best = None
    best_score = -1e9
    for c in yolos:
        x, y = c["center"]
        if not (0 <= x < w and 0 <= y < h):
            continue
        score = 2.0 * c["confidence"]
        if predicted is not None:
            dist = float(np.linalg.norm(c["center"] - predicted))
            score += 0.9 * math.exp(-dist / 100.0)
            if dist > 240:
                score -= 0.8
        if score > best_score:
            best, best_score = c, score

    # Only fall back to motion if no credible YOLO candidate is available.
    if best is not None and best["confidence"] >= 0.12:
        best = dict(best)
        best["track_status"] = "YOLO_DETECTED"
        best["hybrid_score"] = best_score
        return best

    if predicted is None or not motions:
        if best is not None:
            best = dict(best)
            best["track_status"] = "LOW_CONF_YOLO"
            best["hybrid_score"] = best_score
            return best
        return None

    motion_best = None
    motion_score = -1e9
    for c in motions:
        dist = float(np.linalg.norm(c["center"] - predicted))
        if dist > 85:
            continue
        # Prefer compact blobs close to the expected ball location.
        score = 1.2 * math.exp(-dist / 45.0) + 0.35*c["compactness"]
        if score > motion_score:
            motion_best, motion_score = c, score

    if motion_best is not None and motion_score > 0.35:
        item = dict(motion_best)
        item["confidence"] = None
        item["class_id"] = None
        item["track_status"] = "MOTION_ASSISTED"
        item["hybrid_score"] = motion_score
        return item

    if best is not None:
        best = dict(best)
        best["track_status"] = "LOW_CONF_YOLO"
        best["hybrid_score"] = best_score
        return best
    return None


def process_delivery(model, cap, delivery_id, start, end, fps, width, height):
    out_video = OUT / f"delivery_{delivery_id:02d}_hybrid.mp4"
    writer = cv2.VideoWriter(
        str(out_video), cv2.VideoWriter_fourcc(*"mp4v"),
        fps if fps > 0 else 25.0, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video: {out_video}")

    # Fixed-camera background model. Warm it up on the first few frames.
    mog = cv2.createBackgroundSubtractorMOG2(
        history=180, varThreshold=28, detectShadows=False
    )
    rows = []
    previous_gray = None
    previous_point = None
    velocity = np.zeros(2, dtype=np.float32)
    last_seen_frame = None

    for frame_no in range(start, end + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        if not ok:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Suppress tiny sensor/noise changes before background subtraction.
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        fg = mog.apply(blurred, learningRate=0.003)
        fg = cv2.medianBlur(fg, 5)
        kernel = np.ones((3, 3), np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        fg = cv2.dilate(fg, kernel, iterations=1)

        predicted = None
        if previous_point is not None and last_seen_frame is not None:
            gap = frame_no - last_seen_frame
            if gap <= 5:
                predicted = previous_point + velocity * min(gap, 3)

        flow_point = optical_flow_point(previous_gray, gray, previous_point)
        if flow_point is not None and predicted is None:
            predicted = flow_point

        # YOLO is run on every frame in the delivery window.
        yolo_result = model.predict(
            frame, imgsz=960, conf=0.08, iou=0.50, verbose=False
        )[0]
        yolos = yolo_candidates(yolo_result)
        motions = motion_candidates(fg, frame.shape)
        selected = choose_candidate(yolos, motions, predicted, frame.shape)

        # Draw all raw YOLO boxes in blue for comparison.
        for c in yolos:
            x1, y1, x2, y2 = map(int, c["box"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 120, 0), 1)

        # Draw selected hybrid candidate and update track only on selected point.
        status = "NO_CANDIDATE"
        selected_x = selected_y = None
        if selected is not None:
            point = selected["center"]
            selected_x, selected_y = float(point[0]), float(point[1])
            status = selected["track_status"]
            x1, y1, x2, y2 = map(int, selected["box"])
            color = (0, 255, 0) if status == "YOLO_DETECTED" else (0, 165, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (int(point[0]), int(point[1])), 5, color, -1)
            cv2.putText(frame, status, (max(5, x1), max(20, y1-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)

            if previous_point is not None:
                delta = point - previous_point
                # Smooth velocity; avoid letting one bad blob dominate.
                if np.linalg.norm(delta) < 180:
                    velocity = 0.55*velocity + 0.45*delta
                else:
                    velocity = delta
            previous_point = point
            last_seen_frame = frame_no

        # Optical-flow point is drawn separately; it is not treated as detection.
        if flow_point is not None:
            cv2.circle(frame, tuple(np.round(flow_point).astype(int)), 4, (255, 0, 255), 1)

        cv2.putText(frame, f"Delivery {delivery_id} | frame {frame_no}",
                    (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"YOLO candidates: {len(yolos)} | motion candidates: {len(motions)}",
                    (18, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        writer.write(frame)

        rows.append({
            "delivery_id": delivery_id,
            "frame": frame_no,
            "x": selected_x,
            "y": selected_y,
            "status": status,
            "yolo_candidate_count": len(yolos),
            "motion_candidate_count": len(motions),
            "yolo_confidence": selected.get("confidence") if selected else None,
            "hybrid_score": selected.get("hybrid_score") if selected else None,
        })
        previous_gray = gray

    writer.release()
    return rows, out_video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delivery", type=int, default=None,
                        help="Process one delivery, e.g. --delivery 10")
    args = parser.parse_args()

    for p in (VIDEO, MODEL, WINDOWS):
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL))
    windows = pd.read_csv(WINDOWS)
    if args.delivery is not None:
        windows = windows[windows["delivery_id"].astype(int) == args.delivery]
        if windows.empty:
            raise ValueError(f"Delivery {args.delivery} not found in {WINDOWS}")

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {width}x{height} at {fps:.2f} FPS")
    print("Model classes:", model.names)
    print("Processing", len(windows), "delivery window(s)")

    all_rows = []
    for _, d in windows.iterrows():
        delivery_id = int(d["delivery_id"])
        start, end = int(d["start_frame"]), int(d["end_frame"])
        rows, video_path = process_delivery(
            model, cap, delivery_id, start, end, fps, width, height
        )
        all_rows.extend(rows)
        part = pd.DataFrame(rows)
        yolo_n = int((part["status"] == "YOLO_DETECTED").sum())
        motion_n = int((part["status"] == "MOTION_ASSISTED").sum())
        none_n = int((part["status"] == "NO_CANDIDATE").sum())
        print(
            f"Delivery {delivery_id:02d}: "
            f"YOLO={yolo_n}, motion-assisted={motion_n}, "
            f"no candidate={none_n} | {video_path}"
        )

    cap.release()
    out_csv = OUT / "hybrid_ball_detections.csv"
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print("\nCompleted.")
    print("CSV:", out_csv)
    print("Videos:", OUT)
    print("Blue boxes = raw YOLO candidates")
    print("Green boxes = selected YOLO detection")
    print("Orange boxes = motion-assisted candidate")
    print("Purple circle = optical-flow point (supporting cue only)")
    print("IMPORTANT: motion/flow candidates are estimates, not verified ball detections.")


if __name__ == "__main__":
    main()
