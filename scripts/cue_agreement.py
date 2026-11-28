"""How well the two distance cues agree on real images (no ground truth needed).

Agreement is a consistency check, not accuracy: both cues can share a bias, for
example from an assumed field of view. A median size/ground ratio far from 1
shows that the camera settings or class priors do not suit the footage.

    python scripts/cue_agreement.py --images data/yolo/images/val_roadwork
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from navdet.pipeline import Pipeline  # noqa: E402


def summarise(rows: list[tuple[float, float, bool]]) -> dict:
    ratio = np.array([size / ground for ground, size, _ in rows])
    return {
        "objects": len(rows),
        "median_size_over_ground": float(np.median(ratio)),
        "within_25pct": float(np.mean(np.abs(ratio - 1) <= 0.25)),
        "flagged_disagree": float(np.mean([flag for *_, flag in rows])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    pipeline = Pipeline(device=args.device)
    calibration = ROOT / "results" / "horizon.json"
    settings = {"default camera": pipeline.config["camera"]["pitch_deg"]}
    if calibration.exists():
        settings["calibrated horizon"] = json.loads(calibration.read_text())["pitch_deg"]
    paths = sorted(args.images.glob("*.jpg"))
    if not paths:
        parser.error(f"no .jpg images in {args.images}")
    both = {name: defaultdict(list) for name in settings}
    detections = 0
    for path in paths:
        image = cv2.imread(str(path))
        size = (image.shape[1], image.shape[0])
        found = pipeline.detector(image)  # detect once, estimate per camera
        detections += len(found)
        for name, pitch in settings.items():
            camera = pipeline.camera_for(image, pitch_deg=pitch)
            for item in found:
                estimate = pipeline.estimator.estimate(item.label, item.box, camera, size)
                if "ground" in estimate.cues and "size" in estimate.cues:
                    both[name][item.label].append((
                        estimate.cues["ground"].distance_m, estimate.cues["size"].distance_m,
                        "cues_disagree" in estimate.flags))
    report = {
        "images": len(paths),
        "detections": detections,
        "camera": pipeline.config["camera"],
        "settings": {
            name: {"pitch_deg": pitch,
                   "per_class": {label: summarise(rows) for label, rows in sorted(both[name].items())}}
            for name, pitch in settings.items()},
    }
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "cue_agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
