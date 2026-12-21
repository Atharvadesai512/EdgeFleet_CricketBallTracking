import json
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


def select_line(frame: np.ndarray, window_title: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """Interactive two-click line selector on a frame."""
    points: list[tuple[int, int]] = []
    clone = frame.copy()

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))
            cv2.circle(clone, (x, y), 6, (0, 255, 255), -1)
            if len(points) == 2:
                cv2.line(clone, points[0], points[1], (0, 255, 255), 2)
            cv2.imshow(window_title, clone)

    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.imshow(window_title, clone)
    cv2.setMouseCallback(window_title, on_mouse)

    while len(points) < 2:
        key = cv2.waitKey(20) & 0xFF
        if key == 27:  # ESC
            cv2.destroyWindow(window_title)
            raise RuntimeError("Line selection cancelled.")

    cv2.waitKey(300)
    cv2.destroyWindow(window_title)
    return points[0], points[1]


def select_point(frame: np.ndarray, window_title: str) -> tuple[int, int]:
    """Interactive single-click selector on a frame."""
    points: list[tuple[int, int]] = []
    display = frame.copy()

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and not points:
            points.append((x, y))
            cv2.circle(display, (x, y), 7, (0, 255, 0), -1)
            cv2.imshow(window_title, display)

    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.imshow(window_title, display)
    cv2.setMouseCallback(window_title, on_mouse)

    while not points:
        if cv2.waitKey(20) & 0xFF == 27:
            cv2.destroyWindow(window_title)
            raise RuntimeError("Point selection cancelled.")

    cv2.waitKey(300)
    cv2.destroyWindow(window_title)
    return points[0]


def calibrate_camera(
    video_path: str,
    camera_id: str,
    output_json: str = "camera_calibration.json",
) -> None:
    """
    Captures the first frame of a sample video and saves:
      1. Two points on the middle no-ball line
      2. One reference point on the legal (batsman's) side of the line
    """
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        raise RuntimeError(f"Cannot read video: {video_path}")

    print("Click TWO points on the MIDDLE NO-BALL LINE.")
    no_ball_line = select_line(frame, f"{camera_id}: Middle No-Ball Line")

    print("Click ONE point on the BATSMAN'S SIDE of the line.")
    legal_ref = select_point(frame, f"{camera_id}: Legal Side Reference")

    out_path = Path(output_json)
    data = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    data[camera_id] = {
        "video_sample": str(video_path),
        "no_ball_line": [
            list(no_ball_line[0]),
            list(no_ball_line[1]),
        ],
        "legal_side_ref_point": list(legal_ref),
    }

    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Calibration saved for {camera_id} to {output_json}")


def signed_distance_to_line(
    pt: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> float:
    """Signed perpendicular distance from pt (x, y) to infinite line through p1 -> p2."""
    x0, y0 = pt
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    denom = float(np.hypot(dx, dy))
    if denom == 0:
        return 0.0
    return ((dy * x0) - (dx * y0) + (x2 * y1) - (y2 * x1)) / denom


def find_first_bounce(
    centers: list[tuple[int, float, float, float]],
) -> tuple[int, tuple[float, float]] | None:
    """
    Initial bounce heuristic from tracked ball centers [(frame_idx, cx, cy, conf), ...].
    Looks for a downward-to-upward vertical motion reversal in image coordinates (+y is down).
    """
    if len(centers) < 3:
        return None

    best_idx = None
    best_score = 0.0

    for i in range(1, len(centers) - 1):
        _, _, y_prev, _ = centers[i - 1]
        _, x_curr, y_curr, conf_curr = centers[i]
        _, _, y_next, _ = centers[i + 1]

        dy_in = y_curr - y_prev
        dy_out = y_next - y_curr

        if dy_in > 1.5 and dy_out < -1.5:
            score = (dy_in - dy_out) * max(conf_curr, 0.2)
            if score > best_score:
                best_score = score
                best_idx = i

    if best_idx is None:
        return None

    f_bounce, x_b, y_b, _ = centers[best_idx]
    return f_bounce, (float(x_b), float(y_b))


def classify_delivery(
    video_path: str,
    camera_id: str,
    model_path: str = "models/yolo26s.pt",
    calib_json: str = "camera_calibration.json",
    conf_thresh: float = 0.25,
    margin_px: float = 4.0,
    save_annotated_to: str | None = None,
) -> dict:
    calib = json.loads(Path(calib_json).read_text(encoding="utf-8"))[camera_id]

    nb_p1 = tuple(calib["no_ball_line"][0])
    nb_p2 = tuple(calib["no_ball_line"][1])
    legal_ref = tuple(calib["legal_side_ref_point"])

    if np.hypot(nb_p2[0] - nb_p1[0], nb_p2[1] - nb_p1[1]) == 0:
        raise ValueError("Invalid no-ball line calibration.")

    legal_ref_distance = signed_distance_to_line(legal_ref, nb_p1, nb_p2)

    if abs(legal_ref_distance) < 1e-6:
        raise ValueError("Legal reference point lies on the line.")

    legal_sign = 1.0 if legal_ref_distance > 0 else -1.0

    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if save_annotated_to:
        Path(save_annotated_to).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            save_annotated_to,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (w, h),
        )

    detections: list[tuple[int, float, float, float]] = []
    frames_cache: list[np.ndarray] = []
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if save_annotated_to:
            frames_cache.append(frame.copy())

        results = model.predict(frame, conf=conf_thresh, verbose=False)
        best_box = None
        best_conf = -1.0
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf > best_conf:
                    best_conf = conf
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    best_box = ((x1 + x2) / 2.0, (y1 + y2) / 2.0, conf)

        if best_box is not None:
            detections.append((frame_idx, best_box[0], best_box[1], best_box[2]))

        frame_idx += 1

    cap.release()

    bounce = find_first_bounce(detections)
    if bounce is None:
        verdict = "UNCERTAIN"
        reason = "Could not reliably detect first bounce/landing point"
        bounce_frame, bounce_pt, dist_after_line = None, None, None
    else:
        bounce_frame, bounce_pt = bounce
        dist_after_line = signed_distance_to_line(bounce_pt, nb_p1, nb_p2) * legal_sign

        if abs(dist_after_line) <= margin_px:
            verdict = "NO-BALL"
            reason = f"Landed on/within line tolerance ({dist_after_line:+.1f} px)"
        elif dist_after_line > margin_px:
            verdict = "LEGAL"
            reason = f"Landed AFTER middle no-ball line ({dist_after_line:+.1f} px toward batsman)"
        else:
            verdict = "NO-BALL"
            reason = f"Landed BEFORE middle no-ball line ({dist_after_line:+.1f} px)"

    if writer is not None:
        p1_i = (int(nb_p1[0]), int(nb_p1[1]))
        p2_i = (int(nb_p2[0]), int(nb_p2[1]))
        b_i = (int(bounce_pt[0]), int(bounce_pt[1])) if bounce_pt else None

        for idx, f in enumerate(frames_cache):
            cv2.line(f, p1_i, p2_i, (0, 255, 255), 2)
            cv2.putText(f, "NO-BALL LINE", p1_i, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            for df, dx, dy, _ in detections:
                if df <= idx:
                    cv2.circle(f, (int(dx), int(dy)), 4, (0, 255, 0), -1)

            if b_i is not None and idx >= bounce_frame:
                cv2.circle(f, b_i, 10, (0, 0, 255), 2)
                cv2.putText(
                    f,
                    "FIRST BOUNCE",
                    (b_i[0] + 12, b_i[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )

            color = (
                (0, 255, 0)
                if verdict == "LEGAL"
                else ((0, 0, 255) if verdict == "NO-BALL" else (0, 165, 255))
            )
            cv2.putText(f, f"RESULT: {verdict}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            cv2.putText(f, reason, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            writer.write(f)
        writer.release()

    return {
        "camera_id": camera_id,
        "video": str(video_path),
        "detections_count": len(detections),
        "bounce_frame": bounce_frame,
        "bounce_point": bounce_pt,
        "dist_after_line_px": dist_after_line,
        "verdict": verdict,
        "reason": reason,
    }


if __name__ == "__main__":
    # First test on one short delivery clip from Camera 1:
    # calibrate_camera("path/to/cam1_short_clip.mp4", "cam_1")
    # res = classify_delivery(
    #     video_path="path/to/cam1_short_clip.mp4",
    #     camera_id="cam_1",
    #     model_path="models/ball_v1.pt",
    #     save_annotated_to="sessions/cam1_test_out.mp4",
    # )
    # print(json.dumps(res, indent=2))
    pass
