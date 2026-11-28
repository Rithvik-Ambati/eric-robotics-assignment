"""Detection followed by distance estimation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .config import load_config, resolve
from .detector import Detector
from .geometry import DistanceEstimator, PinholeCamera


class Pipeline:
    def __init__(self, config: dict | None = None, weights: str | Path | None = None,
                 device: str | None = None, imgsz: int | None = None):
        self.config = config or load_config()
        det = self.config["detector"]
        self.detector = Detector(
            resolve(weights or det["weights"]), imgsz or det["imgsz"], det["conf"], device
        )
        self.estimator = DistanceEstimator.from_config(self.config["distance"])
        self.calibrated = apply_calibration(
            self.estimator, resolve(self.config["distance"]["calibration_file"])
        )

    def camera_for(self, image: np.ndarray, **overrides) -> PinholeCamera:
        """Camera model for an image; ``None`` overrides fall back to the config."""
        params = dict(self.config["camera"])
        params.update({k: v for k, v in overrides.items() if v is not None})
        height, width = image.shape[:2]
        return PinholeCamera.from_fov(
            width, height, params["hfov_deg"], params["height_m"], params["pitch_deg"]
        )

    def __call__(self, image: np.ndarray, camera: PinholeCamera | None = None,
                 conf: float | None = None) -> dict:
        camera = camera or self.camera_for(image)
        start = time.perf_counter()
        detections = self.detector(image, conf)
        detected = time.perf_counter()
        size = (image.shape[1], image.shape[0])
        items = [
            {
                "label": d.label,
                "confidence": d.confidence,
                "box": list(d.box),
                "distance": self.estimator.estimate(d.label, d.box, camera, size).to_dict(),
            }
            for d in detections
            if d.label in self.estimator.priors
        ]
        done = time.perf_counter()
        items.sort(key=lambda i: i["distance"]["distance_m"] or 1e9)
        return {
            "detections": items,
            "image_size": list(size),
            "horizon_row": camera.horizon_row,
            "calibrated_interval": self.calibrated,
            "timing_ms": {
                "detector": (detected - start) * 1000,
                "geometry": (done - detected) * 1000,
            },
        }


def apply_calibration(estimator: DistanceEstimator, path: Path) -> bool:
    """Use the conformal interval scale if a calibration file exists."""
    if not path.exists():
        return False
    data = json.loads(path.read_text(encoding="utf-8"))
    estimator.interval_scale = float(data["interval_scale"])
    return True
