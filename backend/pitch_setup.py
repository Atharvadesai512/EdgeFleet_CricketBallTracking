import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_baseline_frame(video_path: str, output_image_path: str) -> str:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    # Grab frame ~1 second in so exposure has settled
    fps = cap.get(cv2.CAP_PROP_FPS) or 60
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps))
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Failed to read baseline frame from video.")
    Path(output_image_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_image_path, frame)
    return output_image_path


def compute_and_save_calibration(
    image_points_px: list,
    session_dir: str,
    pitch_length_cm: float = 2012.0,
    wide_line_width_cm: float = 264.0,
) -> dict:
    """
    image_points_px order:
      0: Far (Batting) Crease x Off-Side Wide Line
      1: Far (Batting) Crease x Leg-Side Wide Line
      2: Near (Bowling) Popping Crease x Leg-Side Wide Line
      3: Near (Bowling) Popping Crease x Off-Side Wide Line
    """
    src_pts = np.array(image_points_px, dtype=np.float32)
    dst_pts = np.array(
        [
            [0.0, 0.0],
            [wide_line_width_cm, 0.0],
            [wide_line_width_cm, pitch_length_cm],
            [0.0, pitch_length_cm],
        ],
        dtype=np.float32,
    )

    H, _ = cv2.findHomography(src_pts, dst_pts)
    H_inv = np.linalg.inv(H)

    calibration_data = {
        "image_points_px": image_points_px,
        "pitch_length_cm": pitch_length_cm,
        "wide_line_width_cm": wide_line_width_cm,
        "homography_px_to_cm": H.tolist(),
        "homography_cm_to_px": H_inv.tolist(),
        "white_lines": {
            "batting_crease": [image_points_px[0], image_points_px[1]],
            "bowling_crease": [image_points_px[3], image_points_px[2]],
            "off_wide_line": [image_points_px[0], image_points_px[3]],
            "leg_wide_line": [image_points_px[1], image_points_px[2]],
        },
    }

    out_path = Path(session_dir) / "pitch_calibration.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(calibration_data, f, indent=2)

    # Draw visual verification image if empty_pitch.jpg exists
    baseline_img_path = Path(session_dir) / "empty_pitch.jpg"
    if baseline_img_path.exists():
        img = cv2.imread(str(baseline_img_path))
        pts = np.array(image_points_px, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        for idx, (x, y) in enumerate(image_points_px):
            cv2.circle(img, (int(x), int(y)), 7, (0, 220, 255), -1)
            cv2.putText(img, f"P{idx+1}", (int(x)+10, int(y)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
        cv2.imwrite(str(Path(session_dir) / "calibrated_preview.jpg"), img)

    return calibration_data


def interactive_cli_calibration(video_path: str, session_dir: str):
    cfg = load_config()
    baseline_path = str(Path(session_dir) / "empty_pitch.jpg")
    extract_baseline_frame(video_path, baseline_path)

    img = cv2.imread(baseline_path)
    clone = img.copy()
    clicked_points = []
    labels = [
        "1: Far Crease - Left (Off Wide)",
        "2: Far Crease - Right (Leg Wide)",
        "3: Near Crease - Right (Leg Wide)",
        "4: Near Crease - Left (Off Wide)",
    ]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked_points) < 4:
            clicked_points.append([int(x), int(y)])
            cv2.circle(img, (x, y), 7, (0, 255, 0), -1)
            cv2.putText(img, str(len(clicked_points)), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            if len(clicked_points) > 1:
                cv2.line(img, tuple(clicked_points[-2]), (x, y), (0, 255, 0), 2)
            if len(clicked_points) == 4:
                cv2.line(img, tuple(clicked_points[3]), tuple(clicked_points[0]), (0, 255, 0), 2)
            cv2.imshow("Click 4 Turf Corners (R=Reset, Enter=Save)", img)

    cv2.namedWindow("Click 4 Turf Corners (R=Reset, Enter=Save)", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Click 4 Turf Corners (R=Reset, Enter=Save)", on_mouse)

    print("\nClick the 4 white-line corners in order:")
    for lbl in labels:
        print("  ->", lbl)
    print("Press [R] to reset points, or [ENTER] / [SPACE] to save.\n")

    while True:
        cv2.imshow("Click 4 Turf Corners (R=Reset, Enter=Save)", img)
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("r"), ord("R")):
            clicked_points.clear()
            img = clone.copy()
        elif key in (13, 32) and len(clicked_points) == 4:
            break
        elif key == 27:
            cv2.destroyAllWindows()
            return

    cv2.destroyAllWindows()
    compute_and_save_calibration(
        clicked_points,
        session_dir,
        pitch_length_cm=cfg["turf_dimensions_cm"]["pitch_length"],
        wide_line_width_cm=cfg["turf_dimensions_cm"]["wide_line_width"],
    )
    print(f"Saved calibration & preview to: {session_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to empty pitch baseline .mp4")
    parser.add_argument("--session", default="sessions/2026_11_20_night_01", help="Output session folder")
    args = parser.parse_args()
    interactive_cli_calibration(args.video, args.session)
