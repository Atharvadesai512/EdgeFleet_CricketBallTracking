"""The LAN studio exports only explicit labels for its assigned source."""
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.shared_annotation import make_app, register


def test_isolated_workspace_and_saved_only_export(tmp_path: Path):
    video = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5, (80, 60))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((60, 80, 3), dtype=np.uint8))
    writer.release()
    config = tmp_path / "config.json"
    token = register(config, "recording-a", video, "Recording A", "https://example.org/a")
    other_token = register(config, "recording-b", video, "Recording B", "https://example.org/b")
    client = TestClient(make_app(config))
    base = f"/s/{token}"
    assert client.get("/s/incorrect/state").status_code == 404
    assert client.get(base).status_code == 200
    assert client.get(base + "/app.js").status_code == 200
    assert client.get(base + "/export.zip").status_code == 400
    assert client.post(f"/s/{other_token}/save", json={"frame": 1, "kind": "no_ball"}).status_code == 200
    assert client.post(base + "/save", json={"frame": 0, "kind": "ball", "box": [10, 10, 20, 20]}).status_code == 200
    assert client.post(base + "/save", json={"frame": 2, "kind": "no_ball"}).status_code == 200
    assert client.post(base + "/save", json={"frame": 3, "kind": "no_ball"}).status_code == 400
    archive = ZipFile(BytesIO(client.get(base + "/export.zip").content))
    rows = [json.loads(line) for line in archive.read("ball_dataset/annotations.jsonl").splitlines()]
    assert {row["frame"] for row in rows} == {0, 2}
    assert {row["kind"] for row in rows} == {"ball", "no_ball"}
    assert sum(name.startswith("ball_dataset/images/") for name in archive.namelist()) == 2
    assert archive.read(next(name for name in archive.namelist() if name.endswith(".txt") and rows[1]["id"] in name)) == b""
