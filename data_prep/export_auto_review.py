"""Read-only auto-label gallery. Source pixels and annotations stay separate."""

import argparse
import base64
import csv
from html import escape
from pathlib import Path

import cv2

from data_prep.auto_labels import checked_sources
from umpire.learning import read


def thumbnail(image, point, box=None):
    h, w = image.shape[:2]
    side = (
        min(w, h, max(104, round(min(w, h) * 0.23)))
        if box is None
        else min(w, h, max(74, round(6 * (box[2] - box[0]))))
    )
    left = max(0, min(w - side, round(point[0] - side / 2)))
    top = max(0, min(h - side, round(point[1] - side / 2)))
    crop = image[top : top + side, left : left + side]
    size = 240 if box is None else 124
    ok, jpg = cv2.imencode(".jpg", cv2.resize(crop, (size, size)), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Could not encode preview")
    uri = base64.b64encode(jpg).decode()
    if box is None:
        marker = f'<circle cx="{point[0] - left}" cy="{point[1] - top}" r="{side * 0.036}" fill="none" stroke="#ff63cd" stroke-width="{side * 0.008}"/>'
    else:
        x, y, r, b = box
        marker = f'<rect x="{x - left}" y="{y - top}" width="{r - x}" height="{b - y}" stroke="#7effa1" stroke-width="{side * 0.01}" fill="none"/>'
    return (
        f'<svg role="img" aria-label="Estimated location" viewBox="0 0 {side} {side}">'
        f'<image width="{side}" height="{side}" href="data:image/jpeg;base64,{uri}"/>{marker}</svg>'
    )


def export(root, experiment):
    selected = read(experiment / "training_samples.json")
    chosen = {(r["key"], r["frame"]): r for r in selected}
    samples = []
    turns = []
    sections = []
    for s, path in checked_sources(root):
        label = read(root / "labels" / (s["key"] + ".json"))
        if label["source"] != s["key"] or label["role"] != s["role"]:
            raise ValueError("Labels are from a different source or role")
        title = escape(path.name)
        boxes = []
        events = []
        cap = cv2.VideoCapture(str(path))
        try:
            for b in label["balls"]:
                f = b["frame"]
                entry = chosen.get((s["key"], f))
                coords = entry["box"] if entry else b["box"]
                samples.append(
                    [
                        path.name,
                        s["role"],
                        f,
                        *[round(v, 2) for v in coords],
                        round(b["confidence"], 4),
                        b["track"],
                        bool(entry),
                        s["key"],
                    ]
                )
                if entry:
                    image = cv2.imread(str(experiment / "data/images/train" / (entry["name"] + ".jpg")))
                    p = [(coords[i] + coords[i + 2]) / 2 for i in (0, 1)]
                    boxes.append(
                        f"<figure>{thumbnail(image, p, coords)}<figcaption>Frame {f}</figcaption></figure>"
                    )
            for t in label["bounces"]:
                f = t["frame"]
                pred = t["prediction"] or {}
                turns.append(
                    [
                        path.name,
                        s["role"],
                        f,
                        *t["interval"],
                        *t["point"],
                        t["label"],
                        t["method"],
                        pred.get("outcome", ""),
                        t["uncertainty_px"],
                        False,
                        s["key"],
                        t.get("reason", ""),
                    ]
                )
                if t["label"] != "first_bounce_estimate":
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, image = cap.read()
                if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - 1 - f) > 0.5:
                    raise ValueError("Uncertain source frame")
                low, high = t["interval"]
                events.append(
                    f"<figure>{thumbnail(image, t['point'])}<figcaption><b>Frame {f}</b> · {f / label['fps']:.2f} s<br>"
                    f"Window {low}–{high}<br>{escape(pred.get('outcome_label', 'Check contact'))}</figcaption></figure>"
                )
        finally:
            cap.release()
        note = " ".join(
            [
                s["role"].upper(),
                f"· {len(label['balls'])} possible ball positions · {len(events)} first-bounce estimates · {len(boxes)} training boxes",
            ]
        )
        sections.append(
            f"<section><h2>{title}</h2><p>{note}</p><div>{''.join(events)}</div>"
            + (
                '<details><summary>Show training boxes</summary><div class="boxes">'
                + "".join(boxes)
                + "</div></details>"
                if boxes
                else ""
            )
            + "</section>"
        )
    for name, header, rows in (
        (
            "balls",
            "video role frame left top right bottom confidence track used_for_training source_key",
            samples,
        ),
        (
            "bounces",
            "video role frame first_frame last_frame x y type method estimated_side uncertainty_px verified source_key reason",
            turns,
        ),
    ):
        with (root / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as stream:
            wr = csv.writer(stream)
            wr.writerow(header.split())
            wr.writerows(rows)
    first = sum(row[7] == "first_bounce_estimate" for row in turns)
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ball tracking | Automatic labels</title><style>
*{box-sizing:border-box}body{margin:auto;max-width:1150px;padding:32px;background:#0b141c;color:#edf4ff;font:16px/1.55 system-ui}
header{border-bottom:1px solid #41647b}section{padding:22px 0;border-bottom:1px solid #31455a}p{color:#bfccdf}h1,h2{line-height:1.2;overflow-wrap:anywhere}h2{font-size:19px}
div{display:grid;grid-template-columns:repeat(auto-fill,minmax(166px,1fr));gap:14px}.boxes{grid-template-columns:repeat(auto-fill,minmax(96px,1fr))}
figure{margin:0;background:#142638;border-radius:10px;overflow:hidden}figcaption{font-size:14px;padding:8px 11px}svg{width:100%;display:block}summary{cursor:pointer;margin:14px 0;color:#7effa1}a{color:#64d9ff}
</style><header><h1>Ball tracking and first contact</h1>"""
    page += f"<b>{len(sections)} files · {len(samples)} candidate positions · {len(selected)} training boxes · {first} estimated first bounces</b>"
    page += """<p>Pink circles show estimates on source crops. A hidden contact is inferred from nearby frames. Green boxes show the training selection. Frame numbers start at zero. All predictions here are unverified. Clips without a verified pitch can show ball positions without a first-bounce estimate.</p>
<p><a href="balls.csv">Ball positions</a> · <a href="bounces.csv">First contacts and unresolved turns</a></p></header>"""
    (root / "index.html").write_text(page + "".join(sections) + "</html>", encoding="utf-8")
    print(len(samples), len(selected), first, len(turns) - first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    export(args.labels, args.experiment)
