"""Optical-flow tracking of cones on real driving video (nuScenes mini).

    python scripts/eval_tracking_nuscenes.py --nuscenes path/to/v1.0-mini.tgz

The front camera records about 12 frames per second, and the 3D annotations,
given twice a second, carry a persistent identity for every cone. The detector
runs on each frame and the tracker links its detections. At annotated frames the
track numbers are compared with the true identities.

* ``kept``: how often a cone has the same track number at two successive
  annotated frames in which it was detected.
* ``single_id``: share of cones, detected in two or more annotated frames, that
  had one track number throughout.
* ``mixed_tracks``: track numbers that covered more than one cone.
* Time to collision: the tracker's estimate from box growth against the time the
  cone's depth takes to reach zero at its speed over the previous second.

The same detections also go to a tracker with the optical flow switched off, at
the full frame rate and at every sixth frame, to show what the flow adds.
Archive terms allow non-commercial use; no image is written to the repository.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_distance_nuscenes as nusc  # noqa: E402

from navdet.config import load_config, resolve  # noqa: E402
from navdet.geometry import DistanceEstimator  # noqa: E402
from navdet.tracking import FlowTracker, iou  # noqa: E402

CHANNEL = "CAM_FRONT"
MATCH_IOU = 0.4
MAX_TTC = 15.0  # seconds; farther collisions are not compared
MIN_CLOSING = 0.5  # metres per second towards the camera


class NoFlowTracker(FlowTracker):
    """The same tracker with boxes left where they were last seen."""

    def _propagate(self, gray: np.ndarray) -> None:
        return


def extract_sweeps(archive: Path, root: Path) -> None:
    """Unpack the front camera frames between the annotated ones."""
    folder = root / "sweeps" / CHANNEL
    if folder.exists():
        return
    print(f"extracting {CHANNEL} frames into {folder}", flush=True)
    with tarfile.open(archive) as tar:
        wanted = (m for m in tar if m.name.lstrip("./").startswith(f"sweeps/{CHANNEL}/"))
        tar.extractall(root, members=wanted, filter="data")


def video_frames(root: Path) -> dict[str, list[dict]]:
    """``{scene: [frame, ...]}`` in time order, keyframes flagged."""
    def table(name):
        rows = json.loads((root / "v1.0-mini" / f"{name}.json").read_text())
        return {row["token"]: row for row in rows}

    sample_data, calibrated, sensors = table("sample_data"), table("calibrated_sensor"), table("sensor")
    samples, scenes = table("sample"), table("scene")
    output = defaultdict(list)
    for data in sample_data.values():
        sensor = sensors[calibrated[data["calibrated_sensor_token"]]["sensor_token"]]
        if sensor.get("channel") != CHANNEL:
            continue
        scene = scenes[samples[data["sample_token"]]["scene_token"]]["name"]
        output[scene].append({"file": root / data["filename"], "time": data["timestamp"] / 1e6,
                              "key": bool(data["is_key_frame"])})
    for frames in output.values():
        frames.sort(key=lambda f: f["time"])
    return dict(sorted(output.items()))


def match_objects(items: list[dict], objects: list[dict]) -> list[tuple[dict, dict]]:
    """Greedy one-to-one pairs of detections and annotated cones."""
    taken: set[int] = set()
    pairs = []
    for item in sorted(items, key=lambda i: -i["confidence"]):
        options = [(iou(item["box"], o["box"]), n) for n, o in enumerate(objects) if n not in taken]
        score, index = max(options, default=(0.0, None))
        if score >= MATCH_IOU:
            taken.add(index)
            pairs.append((item, objects[index]))
    return pairs


def true_ttc(history: list[tuple[float, float]]) -> float | None:
    """Time to reach the camera plane from ``[(time, depth), ...]``, newest last.

    The speed is taken over the previous second, or what exists of it.
    """
    now, depth = history[-1]
    earlier = [(t, z) for t, z in history[:-1] if 0 < now - t <= 1.1]
    if not earlier:
        return None
    then, before = earlier[0]
    closing = (before - depth) / (now - then)
    if closing < MIN_CLOSING:
        return None
    ttc = depth / closing
    return ttc if ttc <= MAX_TTC else None


def score_identity(observations: list[tuple]) -> dict:
    """Identity metrics from ``[(scene, cone, annotated_frame, track_id), ...]``."""
    cones, tracks = defaultdict(list), defaultdict(set)
    for scene, cone, frame, track in observations:
        cones[(scene, cone)].append((frame, track))
        tracks[(scene, track)].add(cone)
    kept = pairs = adjacent_kept = adjacent = 0
    repeated = single = numbers = 0
    for seen in cones.values():
        seen.sort()
        if len(seen) < 2:
            continue
        repeated += 1
        numbers += len({track for _, track in seen})
        single += len({track for _, track in seen}) == 1
        for (frame_a, track_a), (frame_b, track_b) in zip(seen, seen[1:]):
            pairs += 1
            kept += track_a == track_b
            if frame_b - frame_a == 1:
                adjacent += 1
                adjacent_kept += track_a == track_b
    return {
        "cones_seen": len(cones),
        "cones_seen_twice": repeated,
        "successive_pairs": pairs,
        "kept": kept / pairs if pairs else None,
        "adjacent_pairs": adjacent,
        "adjacent_kept": adjacent_kept / adjacent if adjacent else None,
        "single_id": single / repeated if repeated else None,
        "ids_per_cone": numbers / repeated if repeated else None,
        "tracks": len(tracks),
        "mixed_tracks": sum(len(found) > 1 for found in tracks.values()),
    }


def score_ttc(rows: list[tuple[float, float | None]]) -> dict:
    """Errors of ``[(truth_s, estimate_s_or_None), ...]``."""
    pairs = np.array([(t, e) for t, e in rows if e is not None])
    result = {"cases": len(rows), "estimated": len(pairs)}
    if len(pairs):
        error = np.abs(pairs[:, 1] - pairs[:, 0])
        relative = error / np.maximum(pairs[:, 0], 0.5)
        result.update(median_abs_error_s=float(np.median(error)),
                      median_abs_rel=float(np.median(relative)),
                      within_25pct=float((relative <= 0.25).mean()))
    return result


def run(videos: dict, truth: dict, detections: dict, tracker_class, step: int) -> dict:
    """Track every ``step``-th frame of each scene and score the annotated ones."""
    observations, ttc_rows = [], []
    annotated = found = 0
    for scene, frames in videos.items():
        used = frames if step == 1 else [f for f in frames if f["key"]]
        duration = used[-1]["time"] - used[0]["time"]
        tracker = tracker_class(fps=(len(used) - 1) / duration)
        depths = defaultdict(list)
        key_index = 0
        for frame in used:
            items = tracker.update(cv2.imread(str(frame["file"])),
                                   copy.deepcopy(detections[frame["file"].name]))
            if not frame["key"]:
                continue
            objects = truth.get(frame["file"].name, [])
            for obj in objects:
                depths[obj["instance"]].append((frame["time"], obj["depth"]))
            annotated += len(objects)
            for item, obj in match_objects(items, objects):
                found += 1
                observations.append((scene, obj["instance"], key_index, item["track_id"]))
                expected = true_ttc(depths[obj["instance"]])
                if expected is not None:
                    ttc_rows.append((expected, item["ttc_s"]))
            key_index += 1
    return {"annotated": annotated, "detected": found, "identity": score_identity(observations),
            "ttc": score_ttc(ttc_rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--nuscenes", type=Path, required=True,
                        help="v1.0-mini.tgz, or a folder with all of it unpacked")
    parser.add_argument("--weights", default="weights/navdet_yolo26n.pt")
    parser.add_argument("--conf", type=float, default=0.3)
    args = parser.parse_args()

    if args.nuscenes.is_dir():
        root = args.nuscenes
    else:
        root = nusc.extract(args.nuscenes)
        extract_sweeps(args.nuscenes, root)
    videos = video_frames(root)
    keyframes = {f["file"].name: f for f in nusc.load_frames(root) if f["channel"] == CHANNEL}
    truth = {name: [o for o in f["objects"] if o["label"] == "cone"] for name, f in keyframes.items()}
    by_scene = {scene: keyframes[next(f["file"].name for f in frames if f["key"])]
                for scene, frames in videos.items()}

    from navdet.detector import Detector

    config = load_config()
    estimator = DistanceEstimator.from_config(config["distance"])
    detector = Detector(resolve(args.weights), config["detector"]["imgsz"], args.conf)
    detections = {}
    for scene, frames in videos.items():
        calibration = by_scene[scene]
        for frame in frames:
            found = detector(cv2.imread(str(frame["file"])))
            detections[frame["file"].name] = [
                {"label": d.label, "confidence": d.confidence, "box": list(d.box),
                 "distance": {"flags": estimator.estimate(
                     d.label, d.box, calibration["camera"], calibration["size"]).flags}}
                for d in found if d.label == "cone"]
        print(f"  detected {scene}: {len(frames)} frames", flush=True)

    report = {
        "dataset": "nuScenes v1.0-mini, front camera, cones",
        "scenes": len(videos),
        "frames": sum(len(f) for f in videos.values()),
        "scenes_with_cones": sum(any(truth.get(f["file"].name) for f in frames)
                                 for frames in videos.values()),
        "confidence": args.conf,
        "settings": {},
    }
    for rate, step in (("every frame", 1), ("annotated frames only", 6)):
        for name, tracker_class in (("optical flow", FlowTracker), ("no flow", NoFlowTracker)):
            entry = run(videos, truth, detections, tracker_class, step)
            frames = sum(len(f) if step == 1 else sum(x["key"] for x in f) for f in videos.values())
            seconds = sum(f[-1]["time"] - f[0]["time"] for f in videos.values())
            entry["frames_per_second"] = round(frames / seconds, 1)
            report["settings"][f"{name}, {rate}"] = entry
            print(f"{name}, {rate}: {entry['identity']}\n  ttc {entry['ttc']}", flush=True)

    target = ROOT / "results" / "tracking_nuscenes.json"
    target.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
