"""The in-browser demo must agree with the Python library."""

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from navdet.config import ROOT, load_config
from navdet.geometry import DistanceEstimator, PinholeCamera

sys.path.insert(0, str(ROOT / "scripts"))

from export_demo_config import demo_config  # noqa: E402

NODE = shutil.which("node")


def test_demo_config_matches_the_yaml():
    stored = json.loads((ROOT / "demo" / "config.json").read_text(encoding="utf-8"))
    assert stored == demo_config(), "run: python scripts/export_demo_config.py"


def run_node(script: str, payload) -> object:
    done = subprocess.run(
        [NODE, "-e", script, str(ROOT / "demo" / "core.js")], input=json.dumps(payload),
        capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(done.stdout)


READ = "const core = require(process.argv[1]); const input = JSON.parse(require('fs').readFileSync(0));"


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_javascript_distance_equals_python():
    config = load_config()["distance"]
    estimator = DistanceEstimator.from_config(config)
    rng = np.random.default_rng(0)
    cases = []
    for _ in range(600):
        width, height = 1280, 720
        # Boxes anywhere in the frame, some pushed against an edge.
        x1, x2 = sorted(rng.uniform(-60, width + 60, 2).clip(0, width))
        y1, y2 = sorted(rng.uniform(-60, height + 60, 2).clip(0, height))
        cases.append({
            "label": str(rng.choice(["cone", "barrier", "stop_sign"])),
            "box": [float(x1), float(y1), float(x2) + 0.5, float(y2) + 0.5],
            "camera": [width, height, float(rng.uniform(40, 120)), float(rng.uniform(0.3, 2.5)),
                       float(rng.uniform(-10, 20))],
        })
    script = READ + """
      console.log(JSON.stringify(input.cases.map((c) => core.estimate(input.config, c.label, c.box,
        core.makeCamera(...c.camera), c.camera[0], c.camera[1]))));"""
    results = run_node(script, {"config": config, "cases": cases})

    for case, js in zip(cases, results, strict=True):
        camera = PinholeCamera.from_fov(*case["camera"])
        py = estimator.estimate(case["label"], case["box"], camera, tuple(case["camera"][:2]))
        assert js["method"] == py.method
        assert js["flags"] == py.flags
        for key in ("distance_m", "sigma_m", "interval_m", "lateral_m", "forward_m"):
            expected = getattr(py, key)
            if expected is None:
                assert js[key] is None
            else:
                assert js[key] == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_decode_suppresses_duplicates_per_class():
    # Three anchors: two overlapping cones and a barrier on the same spot.
    boxes = [[100, 300, 40, 80], [102, 301, 40, 80], [100, 300, 40, 80]]
    scores = [[0.9, 0.0], [0.8, 0.0], [0.0, 0.7]]
    rows = np.hstack([boxes, scores]).T
    script = READ + """
      const frame = core.letterbox(1280, 720, 640);
      console.log(JSON.stringify(core.decode(input, [1, 6, 3], ["cone", "barrier"], frame, 1280, 720, 0.3)));"""
    found = run_node(script, rows.ravel().tolist())
    assert [(d["label"], d["confidence"]) for d in found] == [("cone", 0.9), ("barrier", 0.7)]
    # 640 px letterbox of 1280x720: half scale with 140 px of padding on top.
    assert found[0]["box"] == pytest.approx([160, 240, 240, 400])


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_advisory_levels():
    config = load_config()["distance"]
    script = READ + """
      const camera = core.makeCamera(1280, 720, 70, 1.4, 0);
      const settings = { halfWidth: 1.2, stop: 7, slow: 18, cautious: false };
      console.log(JSON.stringify(input.boxes.map((box) => {
        const item = { label: "cone", box, distance: core.estimate(input.config, "cone", box, camera, 1280, 720) };
        return core.advise([item], camera, 1280, settings).level;
      })));"""

    def box(forward, lateral):
        camera = PinholeCamera.from_fov(1280, 720, 70, 1.4)
        u, bottom = camera.project(np.array([lateral, 1.4, forward]))
        _, top = camera.project(np.array([lateral, 1.4 - 0.75, forward]))
        half = camera.fx * 0.2 / forward
        return [u - half, top, u + half, bottom]

    levels = run_node(script, {"config": config,
                               "boxes": [box(5, 0), box(12, 0), box(30, 0), box(8, 4)]})
    assert levels == ["stop", "slow", "clear", "clear"]


def test_dashboard_serves_the_demo():
    from fastapi.testclient import TestClient

    from dashboard.server import app

    client = TestClient(app)
    for url in ("/demo/", "/demo/app.js", "/demo/config.json", "/dashboard/static/styles.css",
                "/assets/samples/samples.json", "/weights/navdet_yolo26n.onnx"):
        assert client.get(url).status_code == 200, url
