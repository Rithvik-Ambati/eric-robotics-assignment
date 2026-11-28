"""Thin detector wrapper so every model format shares one interface.

PyTorch (``.pt``), ONNX (``.onnx``) and OpenVINO (``*_openvino_model/``)
weights all go through the same pre- and post-processing, which keeps accuracy
and speed comparisons between formats fair.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # never pip-install at runtime


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


class Detector:
    def __init__(
        self,
        weights: str | Path,
        imgsz: int = 640,
        conf: float = 0.3,
        device: str | None = None,
    ):
        from ultralytics import YOLO

        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(f"model weights not found: {weights}")
        self.weights = weights
        self.imgsz = imgsz
        self.conf = conf
        # Exported formats run on the CPU unless a device is requested.
        if device is None and weights.suffix != ".pt":
            device = "cpu"
        self.device = device
        self.model = YOLO(str(weights), task="detect")

    def __call__(self, image: np.ndarray, conf: float | None = None) -> list[Detection]:
        """Detect objects in a BGR image."""
        result = self.model.predict(
            image,
            imgsz=self.imgsz,
            conf=self.conf if conf is None else conf,
            device=self.device,
            verbose=False,
        )[0]
        names = result.names
        boxes = result.boxes
        return [
            Detection(names[int(c)], float(s), tuple(float(v) for v in b))
            for b, s, c in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())
        ]
