"""Scoring of the tracking evaluation on hand-built cases with known answers."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_tracking_nuscenes as tracking  # noqa: E402


def detection(box, confidence=0.9):
    return {"label": "cone", "confidence": confidence, "box": list(box)}


def test_each_cone_is_matched_once():
    objects = [{"instance": "a", "box": [0, 0, 10, 20]}]
    items = [detection([1, 0, 11, 20], 0.5), detection([0, 0, 10, 20], 0.8),
             detection([50, 50, 60, 70])]
    ((item, obj),) = tracking.match_objects(items, objects)
    assert item["confidence"] == 0.8 and obj["instance"] == "a"
    assert tracking.match_objects(items, []) == []


def test_identity_metrics_count_switches_and_shared_numbers():
    observations = [
        ("s", "a", 0, 1), ("s", "a", 1, 1), ("s", "a", 3, 2),  # one switch after a gap
        ("s", "b", 0, 3), ("s", "b", 1, 3),
        ("s", "c", 5, 3),  # number 3 reused for another cone
    ]
    result = tracking.score_identity(observations)
    assert result["cones_seen"] == 3 and result["cones_seen_twice"] == 2
    assert result["kept"] == pytest.approx(2 / 3)
    assert result["adjacent_pairs"] == 2 and result["adjacent_kept"] == 1.0
    assert result["single_id"] == 0.5
    assert result["ids_per_cone"] == 1.5
    assert result["tracks"] == 3 and result["mixed_tracks"] == 1


def test_true_time_to_collision_uses_the_last_second():
    history = [(0.0, 30.0), (1.0, 20.0), (1.5, 17.5), (2.0, 15.0)]
    assert tracking.true_ttc(history) == pytest.approx(3.0)  # 15 m at 5 m/s
    assert tracking.true_ttc(history[:1]) is None
    assert tracking.true_ttc([(0.0, 10.0), (0.5, 10.0)]) is None  # standing still
    assert tracking.true_ttc([(0.0, 60.0), (1.0, 59.0)]) is None  # too far in time


def test_time_to_collision_errors_skip_missing_estimates():
    result = tracking.score_ttc([(4.0, 5.0), (2.0, 2.0), (3.0, None)])
    assert result["cases"] == 3 and result["estimated"] == 2
    assert result["median_abs_error_s"] == pytest.approx(0.5)
    assert result["within_25pct"] == 1.0
    assert tracking.score_ttc([(1.0, None)]) == {"cases": 1, "estimated": 0}


def test_optical_flow_keeps_a_fast_cone_that_overlap_alone_loses(tmp_path):
    texture = np.random.default_rng(0).integers(0, 255, (40, 24), dtype=np.uint8)
    frames, truth, detections = [], {}, {}
    for index in range(6):
        left = 20 + 20 * index  # moves almost its own width every frame
        image = np.full((120, 200), 90, dtype=np.uint8)
        image[40:80, left:left + 24] = texture
        path = tmp_path / f"{index}.png"
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        box = [left, 40, left + 24, 80]
        frames.append({"file": path, "time": index / 12, "key": True})
        truth[path.name] = [{"instance": "a", "box": box, "depth": 10.0}]
        detections[path.name] = [detection(box)]

    videos = {"scene": frames}
    with_flow = tracking.run(videos, truth, detections, tracking.FlowTracker, 1)
    without = tracking.run(videos, truth, detections, tracking.NoFlowTracker, 1)
    assert with_flow["detected"] == 6 and with_flow["identity"]["single_id"] == 1.0
    assert without["identity"]["kept"] == 0.0
    assert "track_id" not in detections["0.png"][0]  # the shared detections stay clean
