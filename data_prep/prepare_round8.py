"""Build the private Kaggle input. No training or inference on the workstation."""
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
from tempfile import TemporaryDirectory
import hashlib
import json
import shutil
import cv2

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "datasets/ball_annotations/exports"
PREVIOUS = EXPORT / "ball_dataset_round7_angles_20261212.zip"
OUTPUT = EXPORT / "round8_turf.zip"
RUNS = ROOT / "sessions/tracking_runs"
MODULES = "ball_tracking ball_appearance ball_search detector trajectory bounce_review tracklet_linking".split()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def review_cases():
    # Redraws duplicate a saved correction. Exclude them and all 'unsure' points.
    cases = {}
    for file in sorted(RUNS.glob("ball_track_*.bounce_overrides.json")):
        job = json.loads((RUNS / (file.name[11:43]+".json")).read_text())
        if job.get("inference_reused") or job["video_id"] not in {"upload:d2.mp4", "upload:clip3_2.mp4"}:
            continue
        for item in json.loads(file.read_text()).values():
            if item.get("play_type") != "delivery" or item.get("rejected"):
                continue
            name = job["video_id"][7:]
            cases[name, item["frame"]] = (item["point"], job["calibration"]["release_point"])
    # User identified the bat turn at 2633 as a false bounce.
    cases["d2.mp4", 2633] = (None, cases["d2.mp4", 2246][1])
    return cases


def make_clip(folder, name, frame, point, release):
    cap = cv2.VideoCapture(str(ROOT/"sessions/videos"/name))
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert cap.isOpened() and fps > 0
    start = max(0, frame-round(1.1*fps))
    end = frame+round(.45*fps)+1
    size = (int(cap.get(3)), int(cap.get(4)))
    path = folder/f"{Path(name).stem}_{frame}.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, size)
    assert writer.isOpened() and cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    try:
        for idx in range(start, end):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Missing frame {idx} in {name}")
            writer.write(image)
    finally:
        cap.release()
        writer.release()
    replay = cv2.VideoCapture(str(path))
    assert int(replay.get(7)) == end-start and replay.read()[0]
    replay.release()
    return dict(file=path.name, fps=fps, frames=end-start, target=frame-start,
                source_frame=frame, point=point, release=release, source=name,
                kind="reviewed" if point else "false_bat_turn")


def build():
    with TemporaryDirectory(dir=EXPORT) as folder:
        folder = Path(folder)
        bundle = folder/"round8"
        bundle.mkdir()
        clips = [make_clip(bundle, name, f, p, release)
                 for (name, f), (p, release) in review_cases().items()]
        (bundle/"cases.json").write_text(json.dumps(clips, indent=2))
        (bundle/"umpire").mkdir()
        (bundle/"umpire/__init__.py").touch()
        for name in MODULES:
            shutil.copyfile(ROOT/f"umpire/{name}.py", bundle/f"umpire/{name}.py")
        shutil.copyfile(ROOT/"results/ball_training/round7_20261213/weights/best.pt", bundle/"round7.pt")
        assert digest(bundle/"round7.pt") == "c8da051ca806ce6ae7dc9f55e1ada8c6a16f911d09cd15006eb8038c2ebe7487"
        # Pin every image and label, including empty negatives, across Kaggle extraction.
        hashes = {p.relative_to(folder).as_posix():digest(p) for p in bundle.rglob("*") if p.is_file()}
        with ZipFile(PREVIOUS) as z:
            assert hashlib.sha256(z.read("ball_dataset/annotations.jsonl")).hexdigest() == "20fa3c9139767ab13164964597ed8409ff59a6cbc3aac05485d5764fc1e2c3af"
            for name in z.namelist():
                if not name.endswith(".ipynb"):
                    hashes[name] = hashlib.sha256(z.read(name)).hexdigest()
        manifest = bundle/"round8_manifest.json"
        manifest.write_bytes(json.dumps(hashes, sort_keys=True).encode())
        target = folder/"package.zip"
        shutil.copyfile(PREVIOUS, target)
        with ZipFile(target, "a", compression=ZIP_STORED) as archive:
            for p in bundle.rglob("*"):
                if p.is_file():
                    archive.write(p, p.relative_to(folder).as_posix())
        print("Cases", len(clips), "Manifest", digest(manifest), "Bytes", target.stat().st_size)
        if OUTPUT.exists():
            raise FileExistsError(OUTPUT)
        target.rename(OUTPUT)


if __name__ == "__main__":
    build()
