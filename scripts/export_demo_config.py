"""Copy the runtime settings used by the in-browser demo into ``demo/config.json``.

The browser cannot read the YAML config, so run this after changing
``configs/default.yaml``; a test fails while the two disagree.

    python scripts/export_demo_config.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from navdet.config import load_config  # noqa: E402
from navdet.pipeline import apply_calibration  # noqa: E402
from navdet.geometry import DistanceEstimator  # noqa: E402


def demo_config() -> dict:
    config = load_config()
    distance = dict(config["distance"])
    estimator = DistanceEstimator.from_config(distance)
    calibrated = apply_calibration(estimator, ROOT / distance.pop("calibration_file"))
    distance["interval_scale"] = estimator.interval_scale
    return {
        "classes": config["classes"],
        "imgsz": config["detector"]["imgsz"],
        "conf": config["detector"]["conf"],
        "camera": config["camera"],
        "distance": distance,
        "calibrated_interval": calibrated,
    }


def main() -> None:
    target = ROOT / "demo" / "config.json"
    target.write_text(json.dumps(demo_config(), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
