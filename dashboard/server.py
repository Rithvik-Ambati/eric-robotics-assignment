"""Evaluator dashboard: a local web app over the same pipeline as the CLI.

    python run_dashboard.py
"""

from __future__ import annotations

import base64
import csv
import json
import tempfile
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from navdet import __author__, __email__, __version__
from navdet.annotate import draw
from navdet.bev import warp_to_bev
from navdet.config import load_config, resolve
from navdet.pipeline import Pipeline
from navdet.tracking import FlowTracker

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).parent / "static"
SAMPLES = ROOT / "assets" / "samples"
RESULTS = ROOT / "results"
BASE = "weights/navdet_yolo26n"

MODELS = {
    "gpu": ("PyTorch FP32, GPU", f"{BASE}.pt", "0"),
    "openvino-int8": ("OpenVINO INT8, CPU", f"{BASE}_int8_openvino_model", "cpu"),
    "openvino": ("OpenVINO FP32, CPU", f"{BASE}_openvino_model", "cpu"),
    "onnx-int8": ("ONNX Runtime INT8, CPU", f"{BASE}_int8.onnx", "cpu"),
    "onnx": ("ONNX Runtime FP32, CPU", f"{BASE}.onnx", "cpu"),
    "cpu": ("PyTorch FP32, CPU", f"{BASE}.pt", "cpu"),
}
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_VIDEO_BYTES = 200 * 1024 * 1024
MAX_SIDE = 1600
MAX_VIDEO_FRAMES = 900

app = FastAPI(title="navdet dashboard", version=__version__)
config = load_config()
_pipelines: dict[str, Pipeline] = {}
_videos: dict[str, dict] = {}
_inference_lock = threading.Lock()  # the model objects are not thread safe


def cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def available_models() -> list[dict]:
    gpu = cuda_available()
    return [
        {"id": key, "label": label,
         "available": resolve(path).exists() and (device == "cpu" or gpu)}
        for key, (label, path, device) in MODELS.items()
    ]


def pipeline_for(model: str) -> Pipeline:
    if model not in MODELS:
        raise HTTPException(400, f"unknown model '{model}'")
    if model not in _pipelines:
        label, path, device = MODELS[model]
        if not resolve(path).exists() or (device != "cpu" and not cuda_available()):
            raise HTTPException(409, f"{label} is not available on this machine")
        pipeline = Pipeline(config, weights=path, device=device)
        # The first call loads and compiles the model; do it here so that the
        # timing shown to the user reflects a normal frame.
        pipeline(np.zeros((480, 640, 3), np.uint8))
        _pipelines[model] = pipeline
    return _pipelines[model]


def encode(image: np.ndarray, quality: int = 88) -> str:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise HTTPException(500, "could not encode the image")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode()


def shrink(image: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    scale = max_side / max(image.shape[:2])
    if scale >= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def sample_index() -> list[dict]:
    index = SAMPLES / "samples.json"
    return json.loads(index.read_text(encoding="utf-8")) if index.exists() else []


async def read_image(file: UploadFile | None, sample: str | None) -> np.ndarray:
    if file is not None:
        data = await file.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "image is larger than 20 MB")
        # imdecode raises on an empty buffer instead of returning None.
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        if image is None:
            raise HTTPException(400, "that file is not a readable image")
        return shrink(image)
    entry = next((s for s in sample_index() if s["id"] == sample), None)
    if entry is None:
        raise HTTPException(400, "choose a sample or upload an image")
    return shrink(cv2.imread(str(SAMPLES / entry["file"])))


@app.get("/api/info")
def info() -> dict:
    return {
        "version": __version__,
        "author": {"name": __author__, "email": __email__, "phone": "+91-8668471947",
                   "github": "Rithvik-Ambati"},
        "models": available_models(),
        "camera": config["camera"],
        "conf": config["detector"]["conf"],
        "priors": config["distance"]["priors"],
    }


@app.get("/api/samples")
def samples() -> list[dict]:
    return sample_index()


@app.post("/api/detect")
async def detect(
    file: UploadFile | None = File(None),
    sample: str | None = Form(None),
    model: str = Form("openvino-int8"),
    conf: float = Form(0.3, ge=0.01, le=0.99),
    hfov: float = Form(70.0, ge=20, le=150),
    height: float = Form(1.4, ge=0.1, le=5),
    pitch: float = Form(0.0, ge=-30, le=45),
) -> dict:
    image = await read_image(file, sample)
    with _inference_lock:
        pipeline = pipeline_for(model)
        camera = pipeline.camera_for(image, hfov_deg=hfov, height_m=height, pitch_deg=pitch)
        result = pipeline(image, camera, conf)
    result["image"] = encode(image)
    result["bev"] = encode(warp_to_bev(image, camera))
    result["model"] = MODELS[model][0]
    return result


@app.post("/api/compare")
async def compare(
    file: UploadFile | None = File(None),
    sample: str | None = Form(None),
    conf: float = Form(0.3, ge=0.01, le=0.99),
    hfov: float = Form(70.0, ge=20, le=150),
    height: float = Form(1.4, ge=0.1, le=5),
    pitch: float = Form(0.0, ge=-30, le=45),
) -> list[dict]:
    """Run one image through every available model variant."""
    image = await read_image(file, sample)
    rows = []
    with _inference_lock:
        for entry in available_models():
            if not entry["available"]:
                continue
            pipeline = pipeline_for(entry["id"])
            camera = pipeline.camera_for(image, hfov_deg=hfov, height_m=height, pitch_deg=pitch)
            pipeline(image, camera, conf)  # warm up
            timings = []
            for _ in range(5):
                start = time.perf_counter()
                result = pipeline(image, camera, conf)
                timings.append((time.perf_counter() - start) * 1000)
            rows.append({"model": entry["label"], "latency_ms": float(np.median(timings)),
                         "detections": result["detections"],
                         "preview": encode(shrink(draw(image, result["detections"]), 640), 80)})
    return rows


@app.post("/api/video")
async def upload_video(file: UploadFile = File(...)) -> dict:
    suffix = Path(file.filename or "clip.mp4").suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(400, "upload an mp4, avi, mov, mkv or webm file")
    job = uuid.uuid4().hex
    target = Path(tempfile.gettempdir()) / f"navdet_{job}{suffix}"
    written = 0
    with open(target, "wb") as handle:
        while chunk := await file.read(1 << 20):
            written += len(chunk)
            if written > MAX_VIDEO_BYTES:
                handle.close()
                target.unlink(missing_ok=True)
                raise HTTPException(413, "video is larger than 200 MB")
            handle.write(chunk)
    capture = cv2.VideoCapture(str(target))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    ok, _ = capture.read()
    capture.release()
    if not ok:
        target.unlink(missing_ok=True)
        raise HTTPException(400, "that file has no readable video frames")
    while len(_videos) >= 4:  # keep temporary files bounded
        old = _videos.pop(next(iter(_videos)))
        old["path"].unlink(missing_ok=True)
    _videos[job] = {"path": target, "fps": fps, "frames": frames,
                    "status": {"frame": 0, "done": False, "objects": []}}
    return {"id": job, "fps": fps, "frames": frames}


@app.get("/api/video/{job}/stream")
def stream_video(job: str, model: str = "openvino-int8", conf: float = 0.3, hfov: float = 70.0,
                 height: float = 1.4, pitch: float = 0.0) -> StreamingResponse:
    """Process an uploaded clip and stream annotated frames as MJPEG."""
    video = _videos.get(job)
    if video is None:
        raise HTTPException(404, "upload the video again")
    pipeline_for(model)  # fail before the stream starts

    def frames():
        capture = cv2.VideoCapture(str(video["path"]))
        tracker = FlowTracker(fps=video["fps"])
        index, started = 0, time.perf_counter()
        try:
            while index < MAX_VIDEO_FRAMES:
                ok, frame = capture.read()
                if not ok:
                    break
                frame = shrink(frame, 1280)
                with _inference_lock:
                    pipeline = pipeline_for(model)
                    camera = pipeline.camera_for(frame, hfov_deg=hfov, height_m=height,
                                                 pitch_deg=pitch)
                    result = pipeline(frame, camera, conf)
                items = tracker.update(frame, result["detections"])
                canvas = draw(frame, items)
                for item in items:
                    for a, b in zip(item["trail"], item["trail"][1:]):
                        cv2.line(canvas, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                                 (80, 230, 80), 2, cv2.LINE_AA)
                index += 1
                video["status"] = {
                    "frame": index, "done": False,
                    "processing_fps": index / (time.perf_counter() - started),
                    "objects": [
                        {"track_id": i["track_id"], "label": i["label"], "ttc_s": i["ttc_s"],
                         "distance_m": i["distance"]["distance_m"]} for i in items
                    ],
                }
                ok, buffer = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                           + buffer.tobytes() + b"\r\n")
        finally:
            capture.release()
            video["status"] = {**video["status"], "done": True}

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/video/{job}/status")
def video_status(job: str) -> dict:
    if job not in _videos:
        raise HTTPException(404, "unknown video")
    return _videos[job]["status"]


@app.get("/api/results")
def results() -> dict:
    """Every measured result on disk; sections without a file are omitted."""
    output: dict = {}
    for name in ("dataset_summary", "accuracy", "bdd_eval", "benchmarks", "pruning",
                 "distance_nuscenes", "calibration", "sensitivity", "horizon", "cue_agreement"):
        path = RESULTS / f"{name}.json"
        if path.exists():
            output[name] = json.loads(path.read_text(encoding="utf-8"))
    training = {}
    for path in sorted(RESULTS.glob("training_*.csv")):
        with open(path, newline="", encoding="utf-8") as handle:
            training[path.stem.removeprefix("training_")] = [
                {k.strip(): float(v) for k, v in row.items() if v not in ("", None)}
                for row in csv.DictReader(handle)
            ]
    if training:
        output["training"] = training
    return output


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
if SAMPLES.exists():
    app.mount("/samples", StaticFiles(directory=SAMPLES), name="samples")
# The in-browser demo, served at the same relative paths it has in the
# repository so that it also works from any static web host.
for url, folder in (("/demo", ROOT / "demo"), ("/weights", ROOT / "weights"),
                    ("/assets/samples", SAMPLES), ("/dashboard/static", STATIC)):
    if folder.exists():
        app.mount(url, StaticFiles(directory=folder, html=True), name=url.strip("/"))
