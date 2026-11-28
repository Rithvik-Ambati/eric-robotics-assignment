"""End-to-end API checks. Skipped until model weights and samples exist."""

import numpy as np
import cv2
import pytest

pytest.importorskip("ultralytics")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from dashboard.server import MODELS, app  # noqa: E402
from navdet.config import load_config, resolve  # noqa: E402

pytestmark = pytest.mark.skipif(
    not resolve(load_config()["detector"]["weights"]).exists(), reason="model weights missing"
)
client = TestClient(app)


def test_pages_and_metadata():
    assert "NavDet" in client.get("/").text
    for asset in ("app.js", "charts.js", "styles.css"):
        assert client.get(f"/static/{asset}").status_code == 200
    info = client.get("/api/info").json()
    assert info["author"]["name"] == "Sai Rithvik Ambati"
    assert any(m["available"] for m in info["models"])
    assert client.get("/api/results").status_code == 200


@pytest.mark.parametrize("model", [m for m in MODELS if m != "gpu"])
def test_detect_on_sample(model):
    if not resolve(MODELS[model][1]).exists():
        pytest.skip("variant not exported")
    samples = client.get("/api/samples").json()
    if not samples:
        pytest.skip("no sample images")
    response = client.post("/api/detect", data={"sample": samples[0]["id"], "model": model})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["image"].startswith("data:image/jpeg;base64,")
    assert body["detections"], "the first sample should contain objects"
    for item in body["detections"]:
        assert item["label"] in {"cone", "barrier", "stop_sign"}
        distance = item["distance"]["distance_m"]
        assert distance is None or 0 < distance < 500


def test_bad_requests_are_rejected():
    assert client.post("/api/detect", data={}).status_code == 400
    bad = client.post("/api/detect", files={"file": ("x.jpg", b"not an image")})
    assert bad.status_code == 400
    assert client.post("/api/detect", files={"file": ("x.jpg", b"")}).status_code == 400
    assert client.post("/api/detect", data={"height": "-1"}).status_code == 422
    assert client.post("/api/video", files={"file": ("x.txt", b"hi")}).status_code == 400


def test_video_round_trip(tmp_path):
    clip = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(4):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()
    job = client.post("/api/video", files={"file": ("clip.mp4", clip.read_bytes())}).json()
    stream = client.get(f"/api/video/{job['id']}/stream", params={"model": "cpu"})
    assert stream.status_code == 200 and stream.content.count(b"--frame") == 4
    status = client.get(f"/api/video/{job['id']}/status").json()
    assert status["done"] and status["frame"] == 4
