import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import yaml
from ultralytics import YOLO


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def px_to_pitch_cm(point_px: list, H: np.ndarray) -> tuple[float, float]:
    pts = np.array([[point_px]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pts, H)[0][0]
    return float(mapped[0]), float(mapped[1])


def classify_length_zone(y_cm: float, pitch_length_cm: float) -> str:
    dist_from_batsman = max(0.0, y_cm)
    if dist_from_batsman <= 200:
        return "YORKER"
    elif dist_from_batsman <= 600:
        return "FULL"
    elif dist_from_batsman <= 1000:
        return "GOOD_LENGTH"
    return "SHORT"


def evaluate_delivery(ball_path: list, H: np.ndarray, wide_width_cm: float, pitch_length_cm: float) -> dict:
    # Find bounce point (local maximum Y in image space = lowest point on pitch before rising)
    bounce_point = None
    for i in range(1, len(ball_path) - 1):
        y_prev = ball_path[i - 1]["y"]
        y_curr = ball_path[i]["y"]
        y_next = ball_path[i + 1]["y"]
        if y_curr >= y_prev and y_curr > y_next:
            bounce_point = ball_path[i]
            break

    if bounce_point is None:
        bounce_point = max(ball_path, key=lambda p: p["y"])

    bounce_px = [bounce_point["x"], bounce_point["y"]]
    x_cm, y_cm = px_to_pitch_cm(bounce_px, H)
    zone = classify_length_zone(y_cm, pitch_length_cm)

    # Check lateral position near batting crease (last tracked point or bounce X)
    check_pt = ball_path[-1]
    check_x_cm, _ = px_to_pitch_cm([check_pt["x"], check_pt["y"]], H)

    if check_x_cm < 0:
        decision = "WIDE"
        reason = f"Outside off-side wide line by {abs(round(check_x_cm))} cm"
    elif check_x_cm > wide_width_cm:
        decision = "WIDE"
        reason = f"Outside leg-side wide line by {round(check_x_cm - wide_width_cm)} cm"
    else:
        decision = "FAIR"
        margin = round(min(check_x_cm, wide_width_cm - check_x_cm))
        reason = f"Inside wide lines ({margin} cm margin)"

    avg_conf = round(sum(p["conf"] for p in ball_path) / len(ball_path), 2)

    return {
        "decision": decision,
        "reason": reason,
        "bounce_frame": bounce_point["frame"],
        "bounce_px": bounce_px,
        "pitch_cm": [round(x_cm, 1), round(y_cm, 1)],
        "pitch_zone": zone,
        "confidence": avg_conf,
        "ball_path": [{"frame": p["frame"], "x": p["x"], "y": p["y"]} for p in ball_path],
    }


def analyze_video(video_path: str, session_dir: str) -> dict:
    cfg = load_config()
    session_path = Path(session_dir)
    cal_path = session_path / "pitch_calibration.json"
    if not cal_path.exists():
        raise FileNotFoundError("pitch_calibration.json not found. Run pitch_setup.py first.")

    with open(cal_path, "r", encoding="utf-8") as f:
        cal = json.load(f)

    H = np.array(cal["homography_px_to_cm"], dtype=np.float32)
    wide_width_cm = cal["wide_line_width_cm"]
    pitch_length_cm = cal["pitch_length_cm"]

    model = YOLO(cfg["models"]["ball_weights"])
    conf_thresh = cfg["models"]["ball_conf_threshold"]

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or cfg["project"]["default_fps"]
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detections = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model.predict(frame, conf=conf_thresh, verbose=False)
        best_box = None
        best_conf = 0.0
        for r in results:
            for box in r.boxes:
                c = float(box.conf[0])
                if c > best_conf:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    best_conf = c
                    best_box = {
                        "frame": frame_idx,
                        "x": int((x1 + x2) / 2),
                        "y": int((y1 + y2) / 2),
                        "conf": c,
                    }
        if best_box:
            detections.append(best_box)
        frame_idx += 1
    cap.release()

    # Group detections into separate deliveries whenever ball disappears > 1.5s
    max_gap = int(fps * 1.5)
    deliveries_raw = []
    current = []
    for det in detections:
        if current and (det["frame"] - current[-1]["frame"] > max_gap):
            if len(current) >= 6:
                deliveries_raw.append(current)
            current = []
        current.append(det)
    if len(current) >= 6:
        deliveries_raw.append(current)

    balls_dir = session_path / "balls"
    balls_dir.mkdir(parents=True, exist_ok=True)

    # Slice video clips and evaluate each delivery
    balls_output = []
    cap = cv2.VideoCapture(video_path)
    for idx, track in enumerate(deliveries_raw, start=1):
        start_f = max(0, track[0]["frame"] - int(fps * 0.5))
        end_f = track[-1]["frame"] + int(fps * 0.5)
        clip_name = f"ball_{idx:02d}.mp4"
        clip_path = balls_dir / clip_name

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(clip_path), fourcc, fps, (width, height))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        for f_no in range(start_f, end_f + 1):
            ret, frm = cap.read()
            if not ret:
                break
            writer.write(frm)
        writer.release()

        # Re-index frames relative to sliced clip
        rel_track = [{**p, "frame": p["frame"] - start_f} for p in track]
        eval_res = evaluate_delivery(rel_track, H, wide_width_cm, pitch_length_cm)

        balls_output.append(
            {
                "id": idx,
                "video": f"/sessions/{session_path.name}/balls/{clip_name}",
                "needs_check": eval_res["confidence"] < cfg["models"]["review_flag_threshold"],
                **eval_res,
            }
        )
    cap.release()

    final_results = {
        "session_name": session_path.name,
        "fps": fps,
        "white_lines": cal["white_lines"],
        "balls": balls_output,
    }

    with open(session_path / "results.json", "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)

    print(f"Processed {len(balls_output)} deliveries -> {session_path / 'results.json'}")
    return final_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to match/deliveries .mp4")
    parser.add_argument("--session", default="sessions/2026_11_20_night_01", help="Session folder")
    args = parser.parse_args()
    analyze_video(args.video, args.session)
