"""Geometry checks against synthetic scenes with exact ground truth."""

import math

import numpy as np
import pytest

from navdet.config import load_config
from navdet.geometry import DistanceEstimator, PinholeCamera
from navdet.geometry.horizon import fit_horizon_row

SIZE = (1280, 720)


def camera(pitch_deg=0.0):
    return PinholeCamera.from_fov(*SIZE, hfov_deg=70, height_m=1.4, pitch_deg=pitch_deg)


def estimator():
    return DistanceEstimator.from_config(load_config()["distance"])


def synthetic_box(cam, X, Z, height_m, width_m=0.3):
    """Box of an upright flat object standing on the ground at (X, Z)."""
    bottom = cam.project(np.array([X, cam.height_m, Z]))
    top = cam.project(np.array([X, cam.height_m - height_m, Z]))
    half = cam.fx * width_m / 2 / Z
    return (bottom[0] - half, top[1], bottom[0] + half, bottom[1])


@pytest.mark.parametrize("pitch", [-3.0, 0.0, 4.0])
@pytest.mark.parametrize("X,Z", [(0.0, 4.0), (2.0, 10.0), (-3.0, 25.0)])
def test_ground_point_round_trip(pitch, X, Z):
    cam = camera(pitch)
    u, v = cam.project(np.array([X, cam.height_m, Z]))
    assert cam.ground_point(u, v) == pytest.approx((X, Z), rel=1e-9)


def test_pixels_above_horizon_have_no_ground_point():
    cam = camera(2.0)
    assert cam.ground_point(cam.cx, cam.horizon_row - 5) is None


@pytest.mark.parametrize("pitch", [0.0, 3.0])
def test_homography_matches_projection(pitch):
    cam = camera(pitch)
    uvw = cam.ground_homography() @ np.array([1.5, 8.0, 1.0])
    assert uvw[:2] / uvw[2] == pytest.approx(cam.project(np.array([1.5, cam.height_m, 8.0])))


# From 4 m outwards: closer objects leave the bottom of this camera's frame.
@pytest.mark.parametrize("Z", [4.0, 8.0, 20.0, 40.0])
def test_exact_object_recovers_distance(Z):
    est, cam = estimator(), camera()
    box = synthetic_box(cam, 0.0, Z, est.priors["cone"].height_m)
    result = est.estimate("cone", box, cam, SIZE)
    assert result.method == "fused"
    assert result.distance_m == pytest.approx(Z, rel=1e-3)
    assert "cues_disagree" not in result.flags


def test_ground_uncertainty_grows_faster_than_size_uncertainty():
    est, cam = estimator(), camera()
    near = est.estimate("cone", synthetic_box(cam, 0, 5, 0.75), cam, SIZE).cues
    far = est.estimate("cone", synthetic_box(cam, 0, 30, 0.75), cam, SIZE).cues
    ground_growth = far["ground"].sigma_m / near["ground"].sigma_m
    size_growth = far["size"].sigma_m / near["size"].sigma_m
    assert ground_growth > size_growth


def test_fusion_is_tighter_than_either_cue():
    est, cam = estimator(), camera()
    result = est.estimate("cone", synthetic_box(cam, 0, 10, 0.75), cam, SIZE)
    assert result.sigma_m < min(c.sigma_m for c in result.cues.values())


def test_wrong_sized_object_is_flagged():
    est, cam = estimator(), camera()
    # Three times the expected height: ground and size cues must conflict.
    result = est.estimate("cone", synthetic_box(cam, 0, 6, 2.25), cam, SIZE)
    assert "cues_disagree" in result.flags


def test_bottom_truncated_box_has_no_ground_cue():
    est, cam = estimator(), camera()
    result = est.estimate("cone", (600, 400, 700, SIZE[1]), cam, SIZE)
    assert "ground" not in result.cues
    assert "bottom_truncated" in result.flags
    assert result.distance_m is None


def test_stop_sign_uses_size_only():
    est, cam = estimator(), camera()
    side = cam.fx * 0.75 / 12.0
    box = (cam.cx - side / 2, 200, cam.cx + side / 2, 200 + side)
    result = est.estimate("stop_sign", box, cam, SIZE)
    assert result.method == "size"
    assert result.distance_m == pytest.approx(12.0, rel=1e-3)


def test_bad_camera_is_rejected():
    with pytest.raises(ValueError):
        PinholeCamera.from_fov(640, 480, hfov_deg=70, height_m=-1)
    with pytest.raises(ValueError):
        PinholeCamera.from_fov(640, 480, hfov_deg=200, height_m=1)
    assert math.isclose(camera().horizon_row, SIZE[1] / 2)


@pytest.mark.parametrize("pitch", [-5.0, 0.0, 6.0])
def test_horizon_is_recovered_from_similar_objects(pitch):
    cam = camera(pitch)
    boxes = [synthetic_box(cam, x, z, 0.75) for x, z in ((-2, 6), (1, 8), (2, 12), (-1, 18), (0, 25))]
    row, _ = fit_horizon_row(boxes, SIZE[1])
    # A tilted camera makes the linear model approximate, hence the tolerance.
    assert row == pytest.approx(cam.horizon_row, abs=6)


def test_horizon_needs_depth_variation():
    cam = camera()
    boxes = [synthetic_box(cam, x, 10, 0.75) for x in (-2, -1, 1, 2)]
    assert fit_horizon_row(boxes, SIZE[1]) is None
