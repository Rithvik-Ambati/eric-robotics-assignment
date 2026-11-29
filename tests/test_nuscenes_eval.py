"""The nuScenes evaluation on a miniature hand-built dataset with known answers."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_distance_nuscenes as nusc  # noqa: E402

from navdet.config import load_config  # noqa: E402
from navdet.geometry import DistanceEstimator  # noqa: E402

# Camera looking along ego +x: camera z -> ego x, camera x -> ego -y, camera y -> ego -z.
CAMERA_TO_EGO = [0.5, -0.5, 0.5, -0.5]


def write_tables(root: Path, cone_x: float) -> None:
    tables = {
        "sensor": [{"token": "s", "modality": "camera"}],
        "calibrated_sensor": [{"token": "c", "sensor_token": "s", "translation": [1.0, 0.0, 1.5],
                               "rotation": CAMERA_TO_EGO,
                               "camera_intrinsic": [[1266, 0, 800], [0, 1266, 450], [0, 0, 1]]}],
        # The vehicle sits away from the origin to exercise the global transform.
        "ego_pose": [{"token": "p", "translation": [100.0, 50.0, 0.0], "rotation": [1, 0, 0, 0]}],
        "scene": [{"token": "sc", "name": "scene-0001"}],
        "sample": [{"token": "sa", "scene_token": "sc"}],
        "sample_data": [{"token": "d", "sample_token": "sa", "calibrated_sensor_token": "c",
                         "ego_pose_token": "p", "is_key_frame": True, "width": 1600,
                         "height": 900, "filename": "samples/CAM_FRONT/x.jpg"}],
        "category": [{"token": "k", "name": "movable_object.trafficcone"}],
        "instance": [{"token": "i", "category_token": "k"}],
        "sample_annotation": [{"token": "a", "sample_token": "sa", "instance_token": "i",
                               "size": [0.4, 0.4, 0.75], "rotation": [1, 0, 0, 0],
                               "translation": [100.0 + 1.0 + cone_x, 50.0, 0.375],
                               "num_lidar_pts": 10, "visibility_token": "4"}],
    }
    folder = root / "v1.0-mini"
    folder.mkdir()
    for name, rows in tables.items():
        (folder / f"{name}.json").write_text(json.dumps(rows))


def test_ground_truth_projection_and_distance(tmp_path):
    write_tables(tmp_path, cone_x=12.0)  # cone centre 12 m ahead of the camera
    (frame,) = nusc.load_frames(tmp_path)
    camera = frame["camera"]
    assert camera.height_m == pytest.approx(1.5)
    assert camera.pitch_rad == pytest.approx(0.0, abs=1e-9)
    (cone,) = frame["objects"]
    assert cone["distance"] == pytest.approx(11.8)  # nearest face of a 0.4 m box
    x1, y1, x2, y2 = cone["box"]
    assert (x1 + x2) / 2 == pytest.approx(800)
    assert y2 == pytest.approx(450 + 1266 * 1.5 / 11.8)  # nearest bottom edge

    estimator = DistanceEstimator.from_config(load_config()["distance"])
    (row,) = nusc.predictions([frame], estimator)
    assert row["ground"] == pytest.approx(11.8, rel=1e-6)
    summary = nusc.summarise([row])
    assert summary["common"]["ground"]["mae_m"] == pytest.approx(0.0, abs=1e-6)


def test_recall_is_counted_per_class():
    cone, barrier = {"label": "cone"}, {"label": "barrier"}
    recall = nusc.recall_by_class([{"objects": [cone, cone, barrier]}], [{"objects": [cone]}])
    assert recall["cone"] == {"objects": 2, "found": 1, "recall": 0.5}
    assert recall["barrier"] == {"objects": 1, "found": 0, "recall": 0.0}


def test_conformal_scale_reaches_target_coverage():
    rows = [{"fused": 10 + e, "truth": 10.0, "sigma": 1.0} for e in range(1, 21)]
    scale, count = nusc.conformal_scale(rows, 0.9)
    assert count == 20 and scale == 19.0
    assert nusc.coverage_of(rows, scale) >= 0.9
