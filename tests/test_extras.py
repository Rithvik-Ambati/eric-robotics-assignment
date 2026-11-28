"""Checks for tracking, time-to-collision, bird's-eye view and stereo geometry."""

import cv2
import numpy as np
import pytest

from navdet.annotate import caption
from navdet.bev import warp_to_bev
from navdet.geometry import PinholeCamera
from navdet.geometry.stereo import depth_sigma, disparity_to_depth, fundamental_matrix
from navdet.tracking import FlowTracker, iou, time_to_collision


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_time_to_collision_of_constant_speed_approach():
    focal, height, start, speed = 900.0, 0.75, 20.0, 2.0
    times = np.arange(10) / 10.0
    boxes = focal * height / (start - speed * times)
    expected = (start - speed * times[-1]) / speed
    assert time_to_collision(times, boxes) == pytest.approx(expected, rel=1e-6)


def test_receding_object_has_no_time_to_collision():
    times = np.arange(10) / 10.0
    assert time_to_collision(times, 100 - 3 * times * 10) is None


def test_tracker_keeps_identity_of_a_fast_small_object():
    rng = np.random.default_rng(0)
    patch = rng.integers(0, 255, (24, 16, 3), dtype=np.uint8)
    tracker = FlowTracker(fps=10)
    ids = []
    for step in range(6):
        frame = np.zeros((200, 320, 3), np.uint8)
        x = 20 + 14 * step  # moves almost a full box width per frame
        frame[80:104, x : x + 16] = patch
        items = tracker.update(frame, [{"label": "cone", "box": [x, 80, x + 16, 104]}])
        ids.append(items[0]["track_id"])
    assert ids == [1] * 6


def test_bev_places_a_ground_marker_correctly():
    camera = PinholeCamera.from_fov(1280, 720, 70, 1.4, 2.0)
    image = np.zeros((720, 1280, 3), np.uint8)
    u, v = camera.project(np.array([2.0, 1.4, 10.0]))
    cv2.circle(image, (int(u), int(v)), 6, (255, 255, 255), -1)
    bev = warp_to_bev(image, camera)
    ys, xs = np.nonzero(bev[:, :, 0] > 127)
    # x: (2 - -10) * 20 = 240 px, y: (30 - 10) * 20 = 400 px
    assert np.median(xs) == pytest.approx(240, abs=4)
    assert np.median(ys) == pytest.approx(400, abs=12)


def test_epipolar_constraint_and_depth():
    K = np.array([[700.0, 0, 320], [0, 700.0, 240], [0, 0, 1]])
    baseline = 0.12
    R, t = np.eye(3), np.array([-baseline, 0.0, 0.0])
    F = fundamental_matrix(K, K, R, t)
    point = np.array([0.4, -0.2, 6.0])
    x1 = K @ point
    x1 /= x1[2]
    x2 = K @ (R @ point + t)
    x2 /= x2[2]
    assert x2 @ F @ x1 == pytest.approx(0.0, abs=1e-12)
    assert x2[1] == pytest.approx(x1[1])  # rectified: same scan line
    assert disparity_to_depth(x1[0] - x2[0], 700, baseline) == pytest.approx(6.0)
    assert np.isinf(disparity_to_depth(0.0, 700, baseline))
    assert depth_sigma(20, 700, baseline) == pytest.approx(4 * depth_sigma(10, 700, baseline))


def test_caption_matches_the_requested_format():
    item = {"label": "stop_sign", "distance": {"distance_m": 3.24, "interval_m": 0.4, "flags": []}}
    assert caption(item) == "Stop Sign, 3.2m"
    assert caption(item, show_interval=True) == "Stop Sign, 3.2m +/-0.4m"
