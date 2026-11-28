"""Calibrate the horizon of a camera from boxes of similar objects.

For objects of one height ``H`` standing on flat ground, pixel height is a
straight line in the row of the box bottom:

    h_px = (H / h_cam) * (v_bottom - v_horizon)

so the line's intercept gives the horizon without knowing ``H``, the camera
height or the focal length. Each image with enough cones at different depths
gives one estimate (Theil-Sen fit); the median over images is reported with the
pitch that reproduces it. Only training labels are used.

    python scripts/fit_horizon.py --data data
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from navdet.config import load_config  # noqa: E402
from navdet.geometry.horizon import fit_horizon_row  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    records = json.loads((args.data / "manifest_roadwork.json").read_text(encoding="utf-8"))

    fractions, slopes, aspects = [], [], []
    for record in records:
        if record["split"] != "train":
            continue
        width, height = record["width"], record["height"]
        boxes = [b["box"] for b in record["boxes"]
                 if b["label"] == "cone" and b["box"][1] > 4 and b["box"][3] < height - 4]
        fitted = fit_horizon_row(boxes, height)
        if fitted:
            fractions.append(fitted[0] / height)
            slopes.append(fitted[1])
            aspects.append(width / height)

    fraction = float(np.median(fractions))
    hfov = load_config()["camera"]["hfov_deg"]
    focal_over_height = float(np.median(aspects)) / 2 / math.tan(math.radians(hfov) / 2)
    report = {
        "images_used": len(fractions),
        "horizon_row_fraction": {
            "p25": float(np.percentile(fractions, 25)), "median": fraction,
            "p75": float(np.percentile(fractions, 75))},
        "height_ratio_median": float(np.median(slopes)),
        "assumed_hfov_deg": hfov,
        "pitch_deg": math.degrees(math.atan((0.5 - fraction) / focal_over_height)),
        "source": "ROADWork training labels, cones",
    }
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "horizon.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
