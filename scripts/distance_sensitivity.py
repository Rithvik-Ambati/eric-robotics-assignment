"""Monte Carlo error of each distance cue under realistic disturbances.

Needs no dataset: objects are rendered with a known range, then camera pitch,
camera height, object height and box edges are perturbed.

    python scripts/distance_sensitivity.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from navdet.config import load_config  # noqa: E402
from navdet.geometry import DistanceEstimator, PinholeCamera  # noqa: E402

SIZE = (1280, 720)
DISTANCES = [4, 5, 6, 8, 10, 12, 15, 18, 22, 26, 30, 35, 40]


def simulate(label: str = "cone", trials: int = 3000, seed: int = 0) -> list[dict]:
    config = load_config()
    estimator = DistanceEstimator.from_config(config["distance"])
    cam_cfg = config["camera"]
    assumed = PinholeCamera.from_fov(*SIZE, cam_cfg["hfov_deg"], cam_cfg["height_m"],
                                     cam_cfg["pitch_deg"])
    prior = estimator.priors[label]
    rng = np.random.default_rng(seed)
    rows = []
    for distance in DISTANCES:
        errors = {"ground": [], "size": [], "fused": []}
        for _ in range(trials):
            truth_camera = PinholeCamera(
                assumed.fx, assumed.fy, assumed.cx, assumed.cy,
                assumed.height_m + rng.normal(0, estimator.height_sigma_m),
                assumed.pitch_rad + rng.normal(0, estimator.pitch_sigma_rad))
            height = max(0.2, rng.normal(prior.height_m, prior.height_sigma_m))
            bottom = truth_camera.project(np.array([0.0, truth_camera.height_m, distance]))[1]
            top = truth_camera.project(np.array([0.0, truth_camera.height_m - height, distance]))[1]
            sigma = max(estimator.box_edge_sigma_min_px,
                        estimator.box_edge_sigma_frac * (bottom - top))
            bottom += rng.normal(0, sigma)
            top += rng.normal(0, sigma)
            half = max(2.0, 0.2 * (bottom - top))
            result = estimator.estimate(
                label, (assumed.cx - half, top, assumed.cx + half, bottom), assumed, SIZE)
            for name, cue in result.cues.items():
                errors[name].append(abs(cue.distance_m - distance) / distance)
            if result.distance_m is not None:
                errors["fused"].append(abs(result.distance_m - distance) / distance)
        rows.append({
            "distance_m": distance,
            # Median is reported because the ground cue diverges near the horizon.
            **{f"{k}_median_rel_error": float(np.median(v)) if v else math.nan
               for k, v in errors.items()},
        })
    return rows


def main() -> None:
    report = {label: simulate(label) for label in ("cone", "barrier")}
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "sensitivity.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for row in report["cone"]:
        print({k: round(v, 3) for k, v in row.items()})


if __name__ == "__main__":
    main()
