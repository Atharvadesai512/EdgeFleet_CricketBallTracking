"""Frame-only annotation and explicit, isolated YOLO26 training jobs."""
from __future__ import annotations

import atexit
import json
from pathlib import Path
import re
import subprocess
import sys
from threading import RLock, Thread
from typing import Literal
from uuid import uuid4
import zipfile

import cv2
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from data_prep.train_ball_yolo26 import checkpoint_lineage
from umpire.annotation_store import AnnotationStore, FrameReader, source_key
from umpire.live import resolve_video, video_meta


class Cursor(BaseModel):
    video_id: str
    frame: int = Field(ge=0, strict=True)
    start_frame: int = Field(ge=0, strict=True)
    end_frame: int = Field(ge=0, strict=True)  # Inclusive annotation range.
    paused: bool = False
    draft: list[float] | None = None
    group: str = Field(default="", max_length=160)


class Label(Cursor):
    kind: Literal["ball", "no_ball"]
    box: list[float] | None = None


class TrainingRequest(BaseModel):
    snapshot_id: str
    epochs: int = Field(default=20, ge=1, le=100)
    seed_model: Literal["base", "round8-best"] = "round8-best"


def make_annotation_router(settings, root=Path("datasets/ball_annotations")):
    router = APIRouter(prefix="/api/umpire/annotation")
    reader = FrameReader()

    def source(video_id):
        path = resolve_video(settings, video_id)
        meta = video_meta(path)
        if not meta["frames"] or not meta["fps"]:
            raise ValueError("This recording could not be decoded")
        return path, meta

    def identify(video_id):
        path, meta = source(video_id)
        return source_key(path), meta["fps"]

    store = AnnotationStore(root, identify=identify)
    jobs, processes, job_lock = {}, {}, RLock()
    store.training_active = lambda: bool(processes)
    project = Path(__file__).resolve().parents[1]
    runs = project / "results" / "ball_training"

    def checked_source(payload):
        path, meta = source(payload.video_id)
        if not 0 <= payload.start_frame <= payload.frame <= payload.end_frame < meta["frames"]:
            raise ValueError("Frame and annotation range must be inside the recording")
        return path, meta

    def snapshot_dir(snapshot_id):
        if not re.fullmatch(r"[0-9a-f]{32}", snapshot_id):
            raise HTTPException(404, "Unknown training snapshot")
        folder = root / "snapshots" / snapshot_id
        if not (folder / "split.json").is_file():
            raise HTTPException(404, "Unknown training snapshot")
        return folder

    @router.get("/state")
    def state(video_id: str | None = None, frame: int | None = Query(default=None, ge=0)):
        rows = store.records()
        info = store.split(rows)[2]
        import torch
        result = {"dataset": info, "device": "CUDA GPU" if torch.cuda.is_available() else "CPU (slow)",
                  "checkpoint_available": (project / "models/yolo26s.pt").is_file()}
        with job_lock:
            result["active_training"] = next(iter(processes), None)
        if video_id:
            path, meta = source(video_id)
            key = source_key(path)
            labels = [r for r in rows if r.get("source_key") == key or r["video_id"] == video_id]
            progress = store.progress(key)
            role=store.recording_role(key)
            result.update(meta=meta, source_key=key, name=path.name, progress=progress,
                          recording_split=role,
                          labeled_frames=[r.get("frame") for r in labels if r.get("frame_exact")],
                          group=progress.get("group") or next((r.get("group", "") for r in labels), ""),
                          label=next((r for r in labels if r.get("frame") == frame and r.get("frame_exact")), None))
        return result

    @router.get("/frame")
    def frame_image(video_id: str, frame: int = Query(ge=0)):
        path, meta = source(video_id)
        if frame >= meta["frames"]:
            raise ValueError("Frame is outside the recording")
        image = reader.read(path, frame)
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 96])
        if not ok:
            raise ValueError("Could not encode this frame")
        return Response(encoded.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @router.post("/progress")
    def progress(payload: Cursor):
        path, _ = checked_source(payload)
        return store.progress(source_key(path), payload.model_dump())

    @router.post("/save")
    def save(payload: Label):
        path, meta = checked_source(payload)
        image = reader.read(path, payload.frame)
        with store.lock:
            row = store.save(path, payload.video_id, payload.frame, meta["fps"], payload.kind,
                             payload.box, image, payload.group)
            next_frame = min(payload.frame + 1, payload.end_frame)
            finished = payload.frame == payload.end_frame
            cursor = Cursor(**{**payload.model_dump(), "frame": next_frame, "paused": finished, "draft": None})
            store.progress(source_key(path), cursor.model_dump())
            return {"saved": row, "next_frame": next_frame, "range_complete": finished,
                    "dataset": store.split()[2]}

    @router.post("/prepare")
    def prepare():
        info=store.split()[2]
        if info['mode']=='locked_source_groups' and not info['ready']:
            raise ValueError(info['message'])
        result = store.snapshot()
        folder = snapshot_dir(result["id"])
        script = project / "data_prep/train_ball_yolo26.py"
        (folder / script.name).write_bytes(script.read_bytes())
        (folder / "train_ball_yolo26.ipynb").write_bytes((project / "data_prep/train_ball_yolo26.ipynb").read_bytes())
        (folder / "train_ball_on_kaggle.ipynb").write_bytes((project / "data_prep/train_ball_on_kaggle.ipynb").read_bytes())
        candidate_seed = project / "results/ball_training/round8_20261215/weights/best.pt"
        if candidate_seed.is_file():
            import shutil
            shutil.copy2(candidate_seed, folder / "round8_best.pt")
            lineage = candidate_seed.with_suffix(".training.json")
            if lineage.is_file():
                shutil.copy2(lineage, folder / "round8_best.training.json")
        (folder / "README.txt").write_text(
            "Saved ball annotations. Class 0 = ball; empty labels mean no ball visible.\n"
            "Unlabeled frames and drafts are excluded. Automatic temporal pilots preserve gap labels in excluded/.\n"
            "With locked recording roles, reserved-test and unassigned images stay outside this training package.\n"
            + result["message"] + "\n\n"
            "GPU notebook: open train_ball_yolo26.ipynb in a notebook service with a GPU.\n"
            "Kaggle: import train_ball_on_kaggle.ipynb and attach this ZIP as a private input.\n"
            "Read split.json before training: it lists the frozen train/validation roles and readiness.\n"
            "round8_best.pt is included as the warm-start checkpoint when available.\n"
            "Before local training, install dependencies with: python -m pip install ultralytics==8.4.227 pyyaml\n"
            "Local NVIDIA GPU: python train_ball_yolo26.py --dataset . --weights round8_best.pt --device 0 --epochs 30 --imgsz 960\n"
            "Local CPU: python train_ball_yolo26.py --dataset . --weights round8_best.pt --device cpu --epochs 20 --imgsz 960\n"
            "The notebook installs ultralytics==8.4.227. GPU availability depends on your provider.\n"
            "Training saves candidate weights only. Compare them on untouched recordings before using them.\n",
            encoding="utf-8")
        return result

    @router.get("/snapshot/{snapshot_id}/export.zip")
    def export(snapshot_id: str):
        folder = snapshot_dir(snapshot_id)
        target = folder.parent / f"{snapshot_id}.zip"
        with store.lock:
            if not target.exists():
                with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    for path in folder.rglob("*"):
                        if path.is_file():
                            archive.write(path, "ball_dataset/" + path.relative_to(folder).as_posix())
        return FileResponse(target, media_type="application/zip", filename=f"ball_dataset_{snapshot_id[:8]}.zip")

    def write_job(job):
        (runs / job["id"] / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")

    def finish_job(job, process, log):
        code = process.wait()
        log.close()
        with job_lock:
            job["status"] = "cancelled" if job.get("cancel_requested") else "finished" if code == 0 else "failed"
            job["exit_code"] = code
            write_job(job)
            processes.pop(job["id"], None)

    @router.post("/train")
    def train(payload: TrainingRequest):
        folder = snapshot_dir(payload.snapshot_id)
        info = json.loads((folder / "split.json").read_text(encoding="utf-8"))
        if not info["ready"]:
            raise ValueError(info["message"])
        weights = (project / "models/yolo26s.pt" if payload.seed_model == "base" else
                   project / "results/ball_training/round8_20261215/weights/best.pt")
        if not weights.is_file():
            raise ValueError(f"Starting checkpoint is missing: {weights}")
        # Use the same split and checkpoint checks as the packaged trainer.
        # Return actionable errors before starting a costly GPU subprocess.
        checkpoint_lineage(folder, str(weights))
        with job_lock:
            if processes:
                raise ValueError("A training run is already active")
            job_id = "annotation_" + uuid4().hex
            output = runs / job_id
            output.mkdir(parents=True)
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
            command = [sys.executable, "-u", str(project / "data_prep/train_ball_yolo26.py"),
                       "--dataset", str(folder.resolve()), "--weights", str(weights),
                       "--device", device, "--epochs", str(payload.epochs), "--output", str(output / "candidate")]
            log = (output / "training.log").open("w", encoding="utf-8")
            try:
                process = subprocess.Popen(command, cwd=project, stdout=log, stderr=subprocess.STDOUT,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except Exception:
                log.close()
                raise
            job = {"id": job_id, "snapshot_id": payload.snapshot_id, "status": "running", "device": device,
                   "validation_mode": info["mode"], "train_frames": info["train"], "val_frames": info["val"],
                   "seed_model": payload.seed_model, "starting_weights": str(weights),
                   "weights": str(output / "candidate/weights/best.pt"), "epochs": payload.epochs}
            jobs[job_id], processes[job_id] = job, process
            write_job(job)
            Thread(target=finish_job, args=(job, process, log), daemon=True).start()
            return job

    @router.get("/train/{job_id}")
    def training_status(job_id: str):
        if not re.fullmatch(r"annotation_[0-9a-f]{32}", job_id) or not (runs / job_id / "job.json").is_file():
            raise HTTPException(404, "Unknown training run")
        with job_lock:
            job = jobs.get(job_id) or json.loads((runs / job_id / "job.json").read_text(encoding="utf-8"))
            if job["status"] == "running" and job_id not in processes:
                job = dict(job, status="interrupted")
            with (runs / job_id / "training.log").open("rb") as log:
                log.seek(max(0, log.seek(0, 2) - 6000))
                tail = log.read().decode("utf-8", errors="replace")
            return dict(job, log=tail)

    @router.post("/train/{job_id}/cancel")
    def cancel_training(job_id: str):
        with job_lock:
            if job_id in processes:
                jobs[job_id]["cancel_requested"] = True
                processes[job_id].terminate()
        return {"status": "cancellation_requested"}

    def shutdown():
        reader.close()
        with job_lock:
            for job_id, process in list(processes.items()):
                jobs[job_id]["cancel_requested"] = True
                if process.poll() is None:
                    process.terminate()

    atexit.register(shutdown)
    router.add_event_handler("shutdown", shutdown)
    return router, store, prepare, export
