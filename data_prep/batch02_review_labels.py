"""Review draft ball boxes before any frame can enter training.

Orange boxes are model drafts, not ground truth.
Green boxes are what you have verified.

A = accept the single draft box
S = draw the correct ball box (drag on the enlarged frame, Enter/Space to keep)
N = verified: no ball in this frame
X = drop this frame (blocked, useless, or too unclear)
Z / C = previous / next frame
Q or Esc = save and quit

Every decision is written to review_status.csv immediately, so closing the
window or the terminal loses nothing and the next run continues at the first
frame that is still pending.

A frame with zero boxes or several boxes cannot be accepted, and a missing
prediction is not an empty negative until you press N.

Two review passes come from batch02_frame_triage.py:

--queue     the 146 priority frames, ball evidence first (manual_queue.csv)
--secondary the remaining frames, grouped by delivery, most suspicious first
            (secondary_queue.csv). Nothing in it is treated as a negative.
--delivery  limit any pass to one delivery, so a delivery can be finished as a
            group instead of jumping around.

    python data_prep/batch02_review_labels.py --video turf --queue
    python data_prep/batch02_review_labels.py --video turf --secondary
    python data_prep/batch02_review_labels.py --video turf --secondary --delivery 5
"""

from __future__ import annotations

import argparse
import csv

import cv2

from batch02_common import (
    VIDEOS,
    draft_predictions_path,
    prep_dir,
    list_extracted_frames,
    read_status,
    read_yolo_boxes,
    require_train,
    review_status_path,
    spec,
    write_status,
    write_yolo_boxes,
)

DRAW_WINDOW = "draw ball - drag a box, Enter/Space to keep, C to cancel"


def _load_confidence(key: str) -> dict[tuple[int, int], list[float]]:
    scores: dict[tuple[int, int], list[float]] = {}
    path = draft_predictions_path(key)
    if not path.is_file():
        return scores
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            scores.setdefault((int(row["delivery_id"]), int(row["frame"])), []).append(
                float(row["confidence"])
            )
    return scores


def _draw_box(image, box, color, label):
    height, width = image.shape[:2]
    xc, yc, bw, bh = box
    x1 = int((xc - bw / 2) * width)
    y1 = int((yc - bh / 2) * height)
    x2 = int((xc + bw / 2) * width)
    y2 = int((yc + bh / 2) * height)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        image,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
    )


def _queue_rows(key: str, name: str) -> list[dict]:
    """Rows of a triage queue file, in the order triage wrote them."""
    path = prep_dir(key) / "triage" / name
    if not path.is_file():
        raise RuntimeError(
            f"No triage queue at {path}. Run "
            f"python data_prep/batch02_frame_triage.py --video {key} first."
        )
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _status_rows(frames, status) -> list[dict]:
    rows = []
    for frame in frames:
        key = (frame["delivery_id"], frame["frame"])
        rows.append(
            {
                "delivery_id": frame["delivery_id"],
                "frame": frame["frame"],
                "image": frame["image"].name,
                "status": status.get(key, "pending"),
            }
        )
    return rows


def _window_open(window: str) -> bool:
    try:
        return cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def _enable_high_dpi() -> None:
    """Ask Windows for real pixels so the small ball stays sharp and drawable."""
    try:
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def _screen_scale(width: int, height: int) -> float:
    """Fit the frame on screen by scaling it, not by letting the window zoom.

    Drawing happens on the scaled copy and every coordinate is divided back
    out, so the saved box is in full-resolution pixels whatever the window
    manager does with the window size.
    """
    screen_w, screen_h = 1600, 900
    try:
        import ctypes

        user32 = ctypes.windll.user32
        screen_w = user32.GetSystemMetrics(0) or screen_w
        screen_h = user32.GetSystemMetrics(1) or screen_h
    except Exception:
        pass
    return min(1.0, (screen_w - 80) / width, (screen_h - 140) / height)


def _ask_box(image, prompt):
    """Return one normalized YOLO box drawn by the user, or None."""
    height, width = image.shape[:2]
    scale = _screen_scale(width, height)
    if scale < 1.0:
        canvas = cv2.resize(
            prompt,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        canvas = prompt.copy()

    cv2.namedWindow(DRAW_WINDOW, cv2.WINDOW_AUTOSIZE)
    x, y, w, h = cv2.selectROI(DRAW_WINDOW, canvas, True, False, False)
    cv2.destroyWindow(DRAW_WINDOW)
    cv2.waitKey(1)
    if w <= 0 or h <= 0:
        return None

    sx = canvas.shape[1] / width
    sy = canvas.shape[0] / height
    x1 = min(max(x / sx, 0.0), float(width))
    y1 = min(max(y / sy, 0.0), float(height))
    x2 = min(max((x + w) / sx, 0.0), float(width))
    y2 = min(max((y + h) / sy, 0.0), float(height))
    bw = x2 - x1
    bh = y2 - y1
    if bw < 1.0 or bh < 1.0:
        return None
    return ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, bw / width, bh / height)


def _act(pressed, index, frames, key_id, status, drafts, image, prompt, save):
    """Apply one key press: returns (new index, flash text, quit flag).

    Separate from the window loop so the whole key map can be exercised
    headlessly. Every accepted decision calls save() before returning.
    """
    frame = frames[index]
    name = frame["image"].name
    if pressed in (ord("q"), 27):
        return index, "", True
    if pressed == ord("z"):
        return max(0, index - 1), "", False
    if pressed == ord("c"):
        return min(len(frames) - 1, index + 1), "", False
    if pressed == ord("a"):
        if len(drafts) != 1:
            print(
                f"{name}: {len(drafts)} draft boxes. "
                "Press S to draw the ball, N if there is no ball, or X to drop the frame."
            )
            return index, "", False
        write_yolo_boxes(frame["verified"], drafts)
        status[key_id] = "accepted"
        print("Accepted", name)
    elif pressed == ord("s"):
        chosen = _ask_box(image, prompt)
        if chosen is None:
            return index, "Nothing drawn - press S to try again.", False
        write_yolo_boxes(frame["verified"], [chosen])
        status[key_id] = "corrected"
        save()
        print(f"Saved box for {name} - C to continue, S to redraw")
        return index, "Box saved: C keeps it and continues, Z goes back, S redraws.", False
    elif pressed == ord("n"):
        write_yolo_boxes(frame["verified"], [])
        status[key_id] = "empty"
        print("No ball", name)
    elif pressed == ord("x"):
        if frame["verified"].exists():
            frame["verified"].unlink()
        status[key_id] = "rejected"
        print("Dropped", name)
    else:
        return index, "", False
    save()
    return (index + 1 if index < len(frames) - 1 else index), "", False


def main() -> None:
    parser = argparse.ArgumentParser(description="Review draft labels")
    parser.add_argument("--video", required=True, choices=sorted(VIDEOS))
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument(
        "--queue",
        action="store_true",
        help="priority frames from triage/manual_queue.csv, ball evidence first",
    )
    choice.add_argument(
        "--secondary",
        action="store_true",
        help="remaining frames from triage/secondary_queue.csv, grouped by delivery",
    )
    parser.add_argument(
        "--delivery",
        type=int,
        default=None,
        help="only this delivery id, so one delivery can be finished as a group",
    )
    args = parser.parse_args()
    key = args.video
    require_train(key)
    frames = list_extracted_frames(key)
    if not frames:
        raise RuntimeError("No extracted frames to review.")
    # every status write covers all frames, never just the pass being reviewed,
    # so decisions made in the other queue are never erased
    every_frame = list(frames)
    reasons: dict[tuple[int, int], str] = {}
    if args.queue or args.secondary:
        name = "manual_queue.csv" if args.queue else "secondary_queue.csv"
        rows = _queue_rows(key, name)
        order = [(int(row["delivery_id"]), int(row["frame"])) for row in rows]
        reasons = {
            (int(row["delivery_id"]), int(row["frame"])): row.get("reason", "")
            for row in rows
        }
        lookup = {(frame["delivery_id"], frame["frame"]): frame for frame in frames}
        frames = [lookup[item] for item in order if item in lookup]
        if not frames:
            raise RuntimeError(f"{name} is empty. Re-run batch02_frame_triage.py.")
        print(f"{'Priority' if args.queue else 'Secondary'} queue: {len(frames)} frames.")
    if args.delivery is not None:
        available = sorted({frame["delivery_id"] for frame in frames})
        frames = [frame for frame in frames if frame["delivery_id"] == args.delivery]
        if not frames:
            raise RuntimeError(
                f"Delivery {args.delivery} has no frames here. Available: {available}"
            )
        print(f"Delivery {args.delivery}: {len(frames)} frames in this pass.")

    _enable_high_dpi()
    status = read_status(key)
    confidence = _load_confidence(key)
    index = 0
    for i, frame in enumerate(frames):
        if status.get((frame["delivery_id"], frame["frame"]), "pending") == "pending":
            index = i
            break

    window = f"Review {spec(key).filename} ball labels"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 720)
    print("Orange = draft (not ground truth). Green = your verified box.")
    print("A accept one draft | S draw ball | N no ball | X drop frame | Z/C move | Q quit")
    print("Press S, then drag the ball; keep the selection with Enter, cancel with C.")

    flash = ""
    flash_at = -1
    quit_requested = False

    while 0 <= index < len(frames):
        frame = frames[index]
        key_id = (frame["delivery_id"], frame["frame"])
        image = cv2.imread(str(frame["image"]))
        if image is None:
            print("Could not read", frame["image"])
            index += 1
            continue

        current = status.get(key_id, "pending")
        drafts = read_yolo_boxes(frame["draft"])
        verified = read_yolo_boxes(frame["verified"]) if current in {"accepted", "corrected"} else []
        scores = confidence.get(key_id, [])

        prompt = image.copy()
        for i, box in enumerate(drafts):
            score = f"{scores[i]:.2f}" if i < len(scores) else "draft"
            _draw_box(prompt, box, (0, 165, 255), f"draft {score}")
        for box in verified:
            _draw_box(prompt, box, (0, 255, 0), current)

        display = prompt.copy()
        pending = sum(
            1
            for item in frames
            if status.get((item["delivery_id"], item["frame"]), "pending") == "pending"
        )
        in_delivery = [item for item in frames if item["delivery_id"] == frame["delivery_id"]]
        done_in_delivery = sum(
            1
            for item in in_delivery
            if status.get((item["delivery_id"], item["frame"]), "pending") != "pending"
        )
        header = (
            f"D{frame['delivery_id']:03d} {frame['image'].name}  "
            f"{frame['frame'] / 60:.1f}s  {index + 1}/{len(frames)}  "
            f"delivery {done_in_delivery}/{len(in_delivery)}  "
            f"status={current}  pending={pending}"
        )
        cv2.putText(display, header, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        reason = reasons.get(key_id)
        if reason:
            cv2.putText(
                display,
                reason[:90],
                (20, 66),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 200, 120),
                1,
            )
        cv2.putText(
            display,
            "A accept 1 box | S draw | N no ball | X drop | Z/C move | Q quit",
            (20, 98),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
        if len(drafts) != 1:
            cv2.putText(
                display,
                "Accept disabled until this frame has exactly one draft box",
                (20, 132),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 80, 255),
                2,
            )
        if flash and flash_at == index:
            cv2.putText(
                display,
                flash,
                (20, display.shape[0] - 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        cv2.imshow(window, display)
        if not _window_open(window):
            print("Review window was closed.")
            break

        pressed = cv2.waitKey(0) & 0xFF
        if not _window_open(window):
            print("Review window was closed.")
            break
        def _save() -> None:
            write_status(key, _status_rows(every_frame, status))

        index, flash, quit_now = _act(
            pressed, index, frames, key_id, status, drafts, image, prompt, _save
        )
        if quit_now:
            quit_requested = True
            break
        flash_at = index if flash else -1

    write_status(key, _status_rows(every_frame, status))
    cv2.destroyAllWindows()
    def _count(subset) -> dict[str, int]:
        counts: dict[str, int] = {}
        for frame in subset:
            name = status.get((frame["delivery_id"], frame["frame"]), "pending")
            counts[name] = counts.get(name, 0) + 1
        return counts

    overall = _count(every_frame)
    print("This pass:", _count(frames))
    print("All 345 frames:", overall)
    if quit_requested:
        print(f"Stopped early. Decisions are saved in {review_status_path(key)}")
    elif overall.get("pending", 0) == 0:
        print(
            "Every frame has a decision. Next: "
            "python data_prep/batch02_integrate_dataset.py"
        )
    else:
        print(f"Pending frames remain. Status file: {review_status_path(key)}")
        if _count(frames).get("pending", 0) == 0:
            print("This pass is finished; other frames are still pending.")


if __name__ == "__main__":
    main()
