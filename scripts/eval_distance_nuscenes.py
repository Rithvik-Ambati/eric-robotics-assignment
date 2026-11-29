"""Distance error against nuScenes mini 3D ground truth (cones and barriers).

Download ``v1.0-mini.tgz`` from https://www.nuscenes.org/nuscenes (free
account, non-commercial terms), then run:

    python scripts/eval_distance_nuscenes.py --nuscenes path/to/v1.0-mini.tgz

Two settings are reported:

* ``gt_boxes``: 2D boxes projected from the 3D annotations, isolating the
  error of the geometry itself.
* one entry per detector: predicted boxes matched to ground truth by IoU,
  which is the end-to-end error a robot would see.

Scenes are split in half. The calibration half sets the conformal interval
scale (and, in a separate experiment, fits class heights); those results are
scored on the other half. The default settings take nothing from nuScenes, so
their errors are also reported over all scenes (``all_scenes``).

The live interval factor changes only with ``--apply-calibration``. Check the
reported ``test_coverage`` before using it.

Ground truth is the horizontal distance from the camera to the nearest point of
the object's footprint.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tarfile
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from navdet.config import load_config, resolve  # noqa: E402
from navdet.geometry import DistanceEstimator, PinholeCamera  # noqa: E402
from navdet.tracking import iou  # noqa: E402

CATEGORIES = {"movable_object.trafficcone": "cone", "movable_object.barrier": "barrier"}
METHODS = ["ground", "size", "fused"]
BINS = [(0, 10), (10, 20), (20, 35), (35, 80)]
MAX_RANGE = 60.0


def extract(archive: Path) -> Path:
    """Unpack the metadata tables and camera keyframes next to the archive."""
    target = archive.parent / "nuscenes-mini"
    if not (target / "v1.0-mini" / "sample_data.json").exists():
        print(f"extracting camera keyframes into {target}", flush=True)
        with tarfile.open(archive) as tar:
            wanted = (m for m in tar if m.name.lstrip("./").startswith(("v1.0-mini/", "samples/CAM_")))
            tar.extractall(target, members=wanted, filter="data")
    return target


def rotation(q) -> np.ndarray:
    """Rotation matrix of a ``(w, x, y, z)`` quaternion."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def distance_to_polygon(point: np.ndarray, polygon: np.ndarray) -> float:
    best = math.inf
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        t = np.clip(np.dot(point - a, b - a) / max(np.dot(b - a, b - a), 1e-12), 0, 1)
        best = min(best, float(np.linalg.norm(point - (a + t * (b - a)))))
    return best


def load_frames(root: Path) -> list[dict]:
    """One record per camera keyframe with calibration and projected objects."""
    def table(name):
        rows = json.loads((root / "v1.0-mini" / f"{name}.json").read_text())
        return {row["token"]: row for row in rows}

    sample_data, calibrated, poses = table("sample_data"), table("calibrated_sensor"), table("ego_pose")
    sensors, samples, scenes = table("sensor"), table("sample"), table("scene")
    instances, categories = table("instance"), table("category")
    annotations = defaultdict(list)
    for ann in table("sample_annotation").values():
        name = categories[instances[ann["instance_token"]]["category_token"]]["name"]
        if name in CATEGORIES:
            annotations[ann["sample_token"]].append((CATEGORIES[name], ann))

    frames = []
    for data in sample_data.values():
        cs = calibrated[data["calibrated_sensor_token"]]
        if not data["is_key_frame"] or sensors[cs["sensor_token"]]["modality"] != "camera":
            continue
        pose = poses[data["ego_pose_token"]]
        R_ego, t_ego = rotation(pose["rotation"]), np.array(pose["translation"])
        R_cam, t_cam = rotation(cs["rotation"]), np.array(cs["translation"])
        K = np.array(cs["camera_intrinsic"])
        axis = R_cam @ np.array([0.0, 0.0, 1.0])
        camera = PinholeCamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], height_m=float(t_cam[2]),
                               pitch_rad=float(math.asin(-axis[2])))
        size = (data["width"], data["height"])
        objects = []
        for label, ann in annotations[data["sample_token"]]:
            if ann["num_lidar_pts"] < 1 or int(ann["visibility_token"] or 0) < 2:
                continue
            w, l, h = ann["size"]
            corners = np.array([[sx * l / 2, sy * w / 2, sz * h / 2]
                                for sz in (-1, 1) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
            world = corners @ rotation(ann["rotation"]).T + np.array(ann["translation"])
            ego = (world - t_ego) @ R_ego
            in_camera = (ego - t_cam) @ R_cam
            if (in_camera[:, 2] < 0.5).any():
                continue
            pixels = in_camera @ K.T
            pixels = pixels[:, :2] / pixels[:, 2:]
            x1, y1 = np.clip(pixels.min(0), 0, [size[0] - 1, size[1] - 1])
            x2, y2 = np.clip(pixels.max(0), 0, [size[0] - 1, size[1] - 1])
            if x2 - x1 < 4 or y2 - y1 < 10:
                continue
            distance = distance_to_polygon(t_cam[:2], ego[:4, :2])
            if distance <= MAX_RANGE:
                objects.append({"label": label, "box": [float(x1), float(y1), float(x2), float(y2)],
                                "distance": distance, "instance": ann["instance_token"],
                                "depth": float(in_camera[:, 2].mean())})
        scene = scenes[samples[data["sample_token"]]["scene_token"]]["name"]
        frames.append({"file": root / data["filename"], "scene": scene, "camera": camera,
                       "channel": sensors[cs["sensor_token"]].get("channel"),
                       "size": size, "objects": objects})
    frames.sort(key=lambda f: (f["scene"], f["file"].name))
    return frames


def matched_boxes(frames: list[dict], detector, threshold: float = 0.4) -> list[dict]:
    """Frames whose objects carry detector boxes instead of projected ones."""
    output = []
    for index, frame in enumerate(frames, 1):
        if frame["objects"]:
            detections = detector(cv2.imread(str(frame["file"])))
            taken: set[int] = set()
            objects = []
            for det in sorted(detections, key=lambda d: -d.confidence):
                options = [(iou(det.box, o["box"]), i) for i, o in enumerate(frame["objects"])
                           if o["label"] == det.label and i not in taken]
                score, i = max(options, default=(0.0, None))
                if score >= threshold:
                    taken.add(i)
                    objects.append({**frame["objects"][i], "box": list(det.box)})
            output.append({**frame, "objects": objects})
        if index % 200 == 0:
            print(f"  detected {index}/{len(frames)} frames", flush=True)
    return output


def recall_by_class(frames: list[dict], matched: list[dict]) -> dict:
    """Share of the annotated objects that the detector found, over ``frames``."""
    total = Counter(o["label"] for f in frames for o in f["objects"])
    found = Counter(o["label"] for f in matched for o in f["objects"])
    return {label: {"objects": count, "found": found[label], "recall": found[label] / count}
            for label, count in sorted(total.items())}


def predictions(frames: list[dict], estimator: DistanceEstimator) -> list[dict]:
    rows = []
    for frame in frames:
        for obj in frame["objects"]:
            result = estimator.estimate(obj["label"], obj["box"], frame["camera"], frame["size"])
            row = {"label": obj["label"], "truth": obj["distance"], "flags": result.flags,
                   "fused": result.distance_m, "sigma": result.sigma_m}
            for cue in ("ground", "size"):
                row[cue] = result.cues[cue].distance_m if cue in result.cues else None
            rows.append(row)
    return rows


def error_stats(rows: list[dict], method: str) -> dict:
    pairs = np.array([(r["truth"], r[method]) for r in rows if r[method] is not None])
    if not len(pairs):
        return {"n": 0}
    truth, estimate = pairs[:, 0], pairs[:, 1]
    absolute = np.abs(estimate - truth)
    relative = absolute / np.maximum(truth, 0.5)
    return {
        "n": int(len(pairs)),
        "mae_m": float(absolute.mean()),
        "median_abs_error_m": float(np.median(absolute)),
        "abs_rel": float(relative.mean()),
        "median_abs_rel": float(np.median(relative)),
        "within_10pct": float((relative <= 0.10).mean()),
        "within_20pct": float((relative <= 0.20).mean()),
    }


def summarise(rows: list[dict]) -> dict:
    # "common" compares the methods on exactly the same objects.
    common = [r for r in rows if all(r[m] is not None for m in METHODS)]
    labels = sorted({r["label"] for r in rows})
    return {
        "objects": len(rows),
        "overall": {m: error_stats(rows, m) for m in METHODS},
        "common": {m: error_stats(common, m) for m in METHODS},
        "per_class": {c: {m: error_stats([r for r in common if r["label"] == c], m) for m in METHODS}
                      for c in labels},
        "by_range": [
            {"range_m": [lo, hi],
             **{m: error_stats([r for r in common if lo <= r["truth"] < hi], m) for m in METHODS}}
            for lo, hi in BINS
        ],
    }


def conformal_scale(rows: list[dict], coverage: float = 0.9) -> tuple[float, int]:
    """Split-conformal quantile of ``|error| / sigma``."""
    scores = np.sort([abs(r["fused"] - r["truth"]) / r["sigma"] for r in rows if r["fused"] is not None])
    if not len(scores):
        raise ValueError("no calibration objects with a distance estimate")
    rank = min(len(scores), math.ceil((len(scores) + 1) * coverage))
    return float(scores[rank - 1]), len(scores)


def coverage_of(rows: list[dict], scale: float) -> float | None:
    inside = [abs(r["fused"] - r["truth"]) <= scale * r["sigma"] for r in rows if r["fused"] is not None]
    return float(np.mean(inside)) if inside else None


def fit_priors(frames: list[dict], estimator: DistanceEstimator) -> DistanceEstimator:
    """Median and robust spread of each class height implied by calibration boxes."""
    implied = defaultdict(list)
    for frame in frames:
        for obj in frame["objects"]:
            x1, y1, x2, y2 = obj["box"]
            if y1 > 2 and y2 < frame["size"][1] - 3:
                implied[obj["label"]].append(obj["distance"] * (y2 - y1) / frame["camera"].fy)
    priors = dict(estimator.priors)
    for label, values in implied.items():
        median = float(np.median(values))
        spread = 1.4826 * float(np.median(np.abs(np.array(values) - median)))
        priors[label] = replace(priors[label], height_m=median, height_sigma_m=max(0.05, spread))
    return replace(estimator, priors=priors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--nuscenes", type=Path, required=True,
                        help="v1.0-mini.tgz or the extracted folder")
    parser.add_argument("--weights", nargs="*", default=[
        "weights/navdet_yolo26n.pt", "weights/navdet_yolo26n_openvino_model",
        "weights/navdet_yolo26n_int8_openvino_model", "weights/navdet_yolo26n_int8.onnx"])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--apply-calibration", action="store_true",
                        help="write results/calibration.json, which changes the live interval")
    args = parser.parse_args()

    root = args.nuscenes if args.nuscenes.is_dir() else extract(args.nuscenes)
    frames = load_frames(root)
    scenes = sorted({f["scene"] for f in frames})
    calibration_scenes = set(scenes[::2])
    split = {name: [f for f in frames if (f["scene"] in calibration_scenes) == flag]
             for name, flag in (("calibration", True), ("test", False))}
    config = load_config()
    estimator = DistanceEstimator.from_config(config["distance"])
    fitted = fit_priors(split["calibration"], estimator)

    report = {
        "dataset": "nuScenes v1.0-mini camera keyframes",
        "calibration_scenes": sorted(calibration_scenes),
        "test_scenes": [s for s in scenes if s not in calibration_scenes],
        "default_priors": {k: vars(v) for k, v in estimator.priors.items() if k != "stop_sign"},
        "fitted_priors": {k: vars(v) for k, v in fitted.priors.items() if k != "stop_sign"},
        "settings": {},
    }

    def run(name: str, calibration_frames, test_frames):
        calibration = predictions(calibration_frames, estimator)
        test = predictions(test_frames, estimator)
        entry = summarise(test)
        entry["all_scenes"] = summarise(calibration + test)
        scale, count = conformal_scale(calibration)
        entry["interval"] = {
            "scale": scale, "calibration_objects": count, "target_coverage": 0.9,
            "test_coverage": coverage_of(test, scale),
            "test_coverage_gaussian": coverage_of(test, 1.645),
        }
        entry["fitted_priors"] = summarise(predictions(test_frames, fitted))
        everything = calibration + test
        step = max(1, len(everything) // 600)
        entry["scatter"] = [[round(r["truth"], 2), round(r["fused"], 2), r["label"]]
                            for r in everything[::step] if r["fused"] is not None]
        report["settings"][name] = entry
        fused = entry["overall"]["fused"]
        print(f"{name}: n={fused.get('n')} MAE={fused.get('mae_m', float('nan')):.2f} m "
              f"AbsRel={fused.get('abs_rel', float('nan')):.3f}", flush=True)
        return scale, count, entry["interval"]["test_coverage"]

    calibration_choice = run("gt_boxes", split["calibration"], split["test"])
    source = "gt_boxes"
    from navdet.detector import Detector

    for index, weights in enumerate(args.weights):
        path = resolve(weights)
        if not path.exists():
            print(f"skipping missing weights {weights}")
            continue
        print(f"== {path.name}", flush=True)
        detector = Detector(path, config["detector"]["imgsz"], args.conf)
        calibration_frames = matched_boxes(split["calibration"], detector)
        test_frames = matched_boxes(split["test"], detector)
        everything = split["calibration"] + split["test"]
        matched = calibration_frames + test_frames
        try:
            outcome = run(path.name, calibration_frames, test_frames)
        except ValueError as error:
            print(f"  {error}")
            continue
        report["settings"][path.name]["recall"] = recall_by_class(everything, matched)
        if index == 0:  # the deployed model sets the live interval
            calibration_choice, source = outcome, path.name

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "distance_nuscenes.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    scale, count, coverage = calibration_choice
    print("wrote results/distance_nuscenes.json")
    print(f"calibrated interval factor {scale:.2f} from {source}: held-out coverage "
          f"{coverage:.0%} against a 90% target")
    if args.apply_calibration:
        (results / "calibration.json").write_text(json.dumps(
            {"interval_scale": scale, "target_coverage": 0.9, "calibration_objects": count,
             "test_coverage": coverage, "boxes_from": source,
             "dataset": report["dataset"]}, indent=2), encoding="utf-8")
        print("wrote results/calibration.json")


if __name__ == "__main__":
    main()
