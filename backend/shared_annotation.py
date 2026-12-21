"""Small, isolated LAN annotation studio for one video per secret link.

Run ``python -m backend.shared_annotation serve --config ... --host 192.168.x.x``.
The main dashboard and its other recordings are never exposed by this app.
"""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import secrets
from threading import RLock
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from umpire.annotation_store import AnnotationStore, FrameReader, source_key
from umpire.live import video_meta


class Label(BaseModel):
    frame: int = Field(ge=0, strict=True)
    kind: str
    box: list[float] | None = None


class Position(BaseModel):
    frame: int = Field(ge=0, strict=True)


def register(config_path: Path, slug: str, video: Path, title: str, source_url: str) -> str:
    video = video.resolve()
    if not video.is_file() or not video_meta(video)["frames"]:
        raise ValueError("Provide a decodable local video")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {"workspaces": {}}
    current = config["workspaces"].get(slug, {})
    token = current.get("token") or secrets.token_urlsafe(24)
    config["workspaces"][slug] = {
        "token": token, "video": str(video), "title": title,
        "source_url": source_url, "group": f"youtube_{slug}",
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return token


def make_app(config_path: Path) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    project = Path(__file__).resolve().parents[1]
    root = config_path.parent / "workspaces"
    stores: dict[str, AnnotationStore] = {}
    readers: dict[str, FrameReader] = {}
    lock = RLock()

    def workspace(token: str):
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            slug, info = next((slug, item) for slug, item in config["workspaces"].items() if secrets.compare_digest(item["token"], token))
            path = Path(info["video"])
            if not path.is_file():
                raise FileNotFoundError
            with lock:
                stores.setdefault(slug, AnnotationStore(root / slug))
                readers.setdefault(slug, FrameReader())
            return slug, info, path, stores[slug], readers[slug]
        except (FileNotFoundError, KeyError, StopIteration, ValueError):
            raise HTTPException(404, "Unknown annotation workspace")

    @app.get("/s/{token}", response_class=HTMLResponse)
    def page(token: str):
        workspace(token)
        html = (project / "frontend/shared_annotate.html").read_text(encoding="utf-8")
        return HTMLResponse(html.replace('src="./app.js"', f'src="/s/{token}/app.js"'),
                            headers={"Cache-Control": "no-store"})

    @app.get("/s/{token}/app.js")
    def script(token: str):
        workspace(token)
        return FileResponse(project / "frontend/shared_annotate.js", media_type="application/javascript", headers={"Cache-Control": "no-store"})

    @app.get("/s/{token}/state")
    def state(token: str, frame: int = Query(default=0, ge=0)):
        slug, info, path, store, _ = workspace(token)
        meta = video_meta(path)
        sidecar = path.with_suffix(".source.json")
        provenance = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
        key = source_key(path)
        rows = [r for r in store.records() if r.get("source_key") == key]
        label = next((r for r in rows if r["frame"] == frame), None)
        return {"title": info["title"], "source_url": info["source_url"], "slug": slug,
                "meta": meta, "segments": provenance.get("segments", []),
                "position": store.progress(key).get("frame", 0),
                "labeled_frames": [r["frame"] for r in rows],
                "ball_count": sum(r["kind"] == "ball" for r in rows),
                "negative_count": sum(r["kind"] == "no_ball" for r in rows), "label": label}

    @app.get("/s/{token}/frame")
    def frame_image(token: str, frame: int = Query(ge=0)):
        _, _, path, _, reader = workspace(token)
        if frame >= video_meta(path)["frames"]:
            raise HTTPException(400, "Frame outside video")
        try:
            image = reader.read(path, frame)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 96])
        if not ok:
            raise HTTPException(500, "Could not encode frame")
        return Response(encoded.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/s/{token}/position")
    def position(token: str, body: Position):
        _, _, path, store, _ = workspace(token)
        if body.frame >= video_meta(path)["frames"]:
            raise HTTPException(400, "Frame outside video")
        return store.progress(source_key(path), {"frame": body.frame})

    @app.post("/s/{token}/save")
    def save(token: str, body: Label):
        slug, info, path, store, reader = workspace(token)
        meta = video_meta(path)
        if body.frame >= meta["frames"]:
            raise HTTPException(400, "Frame outside video")
        try:
            image = reader.read(path, body.frame)
            row = store.save(path, f"youtube:{slug}", body.frame, meta["fps"], body.kind,
                             body.box, image, info["group"])
            store.progress(source_key(path), {"frame": min(body.frame + 1, meta["frames"] - 1)})
            return {"saved": row, "next_frame": min(body.frame + 1, meta["frames"] - 1)}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/s/{token}/export.zip")
    def export(token: str):
        slug, info, path, store, _ = workspace(token)
        key = source_key(path)
        with store.lock:
            rows = [r for r in store.records() if r.get("source_key") == key]
            if not rows:
                raise HTTPException(400, "Save at least one annotation before exporting")
            output = BytesIO()
            with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
                exported = []
                for row in rows:
                    item = dict(row, split="unassigned")
                    for folder, field in (("images", "image"), ("labels", "label")):
                        name = Path(row[field]).name
                        archive.write(store.root / row[field], f"ball_dataset/{folder}/unassigned/{name}")
                        item[field] = f"{folder}/unassigned/{name}"
                    exported.append(item)
                archive.writestr("ball_dataset/annotations.jsonl", "".join(json.dumps(r) + "\n" for r in exported))
                archive.writestr("ball_dataset/source.json", json.dumps({"source_url": info["source_url"],
                    "source_video": path.name, "source_key": key, "group": info["group"],
                    "segments": json.loads(path.with_suffix(".source.json").read_text(encoding="utf-8")).get("segments", []) if path.with_suffix(".source.json").is_file() else [],
                    "saved_ball": sum(r["kind"] == "ball" for r in rows),
                    "saved_no_ball": sum(r["kind"] == "no_ball" for r in rows)}, indent=2))
                archive.writestr("ball_dataset/README.txt", "Only manually saved frames are included. Class 0 is ball; empty labels mean no ball visible. The recording is unassigned until merged into a recording-grouped training plan.\n")
            output.seek(0)
        return StreamingResponse(output, media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="ball_annotations_{slug}.zip"',
            "Cache-Control": "no-store"})

    return app


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("register")
    add.add_argument("--config", type=Path, required=True)
    add.add_argument("--slug", required=True)
    add.add_argument("--video", type=Path, required=True)
    add.add_argument("--title", required=True)
    add.add_argument("--source-url", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--config", type=Path, required=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8002)
    args = parser.parse_args()
    if args.command == "register":
        print(register(args.config, args.slug, args.video, args.title, args.source_url))
    else:
        import uvicorn
        uvicorn.run(make_app(args.config), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
