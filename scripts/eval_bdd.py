"""Score detectors on the reviewed BDD100K test frames.

    python scripts/eval_bdd.py --bdd D:/datasets/bdd_val --weights old.pt new.pt

The first run freezes the answers from ``review.json`` into
``results/bdd_test_labels.json``; images stay outside the repository.

* Stop signs are scored on every test frame. A sign counts only if it was
  among the reviewed candidates, so a model's detection of an unreviewed sign
  would be counted as a false alarm. Such detections are listed in the report.
* Cones and barriers are scored on the labelled frames only.
* Objects marked as unsure, and boxes with a side under ``min_side_px``, are
  neither hits nor false alarms.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_dataset import iou  # noqa: E402

LABELS = ROOT / "results" / "bdd_test_labels.json"
ANNOTATION = ("Added for this project by checking model proposals against the images. "
              "Not part of BDD100K and not independent human annotation.")


def covered(box, region) -> float:
    """Share of ``box`` lying inside ``region``."""
    w = max(0.0, min(box[2], region[2]) - max(box[0], region[0]))
    h = max(0.0, min(box[3], region[3]) - max(box[1], region[1]))
    area = (box[2] - box[0]) * (box[3] - box[1])
    return w * h / area if area > 0 else 0.0


def too_small(box, min_side: float) -> bool:
    return min(box[2] - box[0], box[3] - box[1]) < min_side


def match(detections: dict, truth: dict, ignored: dict, min_side: float) -> tuple[list, int]:
    """Greedy matching at IoU 0.5.

    Args:
        detections: ``{frame: [(confidence, box), ...]}``.
        truth: ``{frame: [box, ...]}`` objects to be found.
        ignored: ``{frame: [box, ...]}`` regions that are not scored.

    Returns:
        ``[(confidence, is_hit, frame, box), ...]`` in falling confidence and
        the number of objects to be found.
    """
    targets = {f: [b for b in boxes if not too_small(b, min_side)] for f, boxes in truth.items()}
    skipped = {f: list(ignored.get(f, [])) + [b for b in truth.get(f, []) if too_small(b, min_side)]
               for f in set(truth) | set(ignored)}
    taken: dict[str, set[int]] = {}
    ordered = sorted(((s, f, b) for f, items in detections.items() for s, b in items),
                     key=lambda item: -item[0])
    scored = []
    for confidence, frame, box in ordered:
        used = taken.setdefault(frame, set())
        options = [(iou(box, t), i) for i, t in enumerate(targets.get(frame, [])) if i not in used]
        best, index = max(options, default=(0.0, None))
        if best >= 0.5:
            used.add(index)
            scored.append((confidence, True, frame, box))
        elif too_small(box, min_side) or any(
                covered(box, r) >= 0.5 or iou(box, r) >= 0.5 for r in skipped.get(frame, [])):
            continue
        else:
            scored.append((confidence, False, frame, box))
    return scored, sum(len(b) for b in targets.values())


def average_precision(scored: list, total: int) -> float | None:
    """Area under the monotone precision-recall envelope."""
    if not total:
        return None
    hits, recall, precision = 0, [], []
    for rank, item in enumerate(scored, 1):
        hits += item[1]
        recall.append(hits / total)
        precision.append(hits / rank)
    for index in range(len(precision) - 2, -1, -1):
        precision[index] = max(precision[index], precision[index + 1])
    area, previous = 0.0, 0.0
    for r, p in zip(recall, precision):
        area += (r - previous) * p
        previous = r
    return area


def summarise(scored: list, total: int, threshold: float) -> dict:
    kept = [item for item in scored if item[0] >= threshold]
    hits = sum(item[1] for item in kept)
    return {
        "objects": total,
        "found": hits,
        "false_alarms": len(kept) - hits,
        "precision": hits / len(kept) if kept else None,
        "recall": hits / total if total else None,
        "ap50": average_precision(scored, total),
    }


def freeze_labels(review: dict) -> dict:
    """Turn review answers into labels; unsure and unanswered items are not scored."""
    signs: dict[str, list] = {}
    unsure: dict[str, list] = {}
    unanswered = 0
    for item in review["signs"]:
        if item["answer"] is None:
            unanswered += 1
        if item["answer"] == "yes":
            signs.setdefault(item["image"], []).append(item["box"])
        elif item["answer"] != "no":  # unsure or not answered
            unsure.setdefault(item["image"], []).append(item["box"])
    frames = {f["image"]: {"origin": f["origin"], "boxes": f["boxes"]}
              for f in review["frames"] if f["done"]}
    return {
        "dataset": "BDD100K validation frames, test split of scripts/bdd_data.py",
        "proposed_by": review["proposed_by"],
        "annotation": ANNOTATION,
        "min_side_px": review["min_side_px"],
        "stop_signs": {"frames": review["test_frames"], "candidates": len(review["signs"]),
                       "unanswered": unanswered, "boxes": signs, "unsure": unsure},
        "work_zone": {"frames_offered": len(review["frames"]), "frames": frames},
    }


def evaluate(labels: dict, bdd: Path, weights: Path, device: str, threshold: float) -> dict:
    from bdd_data import detect
    from ultralytics import YOLO

    signs, zone = labels["stop_signs"], labels["work_zone"]["frames"]
    wanted = sorted(set(signs["frames"]) | set(zone))
    records = [{"id": i, "file": f"images/bdd/{i}.jpg"} for i in wanted]
    found = detect(YOLO(str(weights), task="detect"), bdd, records, imgsz=640, conf=0.001,
                   device=device, label=weights.name)

    entry = {}
    test = set(signs["frames"])
    detections = {f: [(s, b) for n, s, b in found[f] if n == "stop_sign"] for f in test}
    scored, total = match(detections, signs["boxes"], signs["unsure"], labels["min_side_px"])
    entry["stop_sign"] = summarise(scored, total, threshold)
    entry["stop_sign"]["false_alarm_boxes"] = [
        {"image": f, "confidence": round(s, 3), "box": [round(v, 1) for v in b]}
        for s, hit, f, b in scored if not hit and s >= threshold]
    for label in ("cone", "barrier"):
        detections = {f: [(s, b) for n, s, b in found[f] if n == label] for f in zone}
        truth = {f: [o["box"] for o in v["boxes"] if o["label"] == label] for f, v in zone.items()}
        unsure = {f: [o["box"] for o in v["boxes"] if o["label"] == "unsure"]
                  for f, v in zone.items()}
        scored, total = match(detections, truth, unsure, labels["min_side_px"])
        entry[label] = summarise(scored, total, threshold)
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bdd", type=Path, required=True)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--names", nargs="+", help="one report name per weights file")
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--device", default="0")
    parser.add_argument("--refreeze", action="store_true", help="read review.json again")
    args = parser.parse_args()
    names = args.names or [w.stem for w in args.weights]
    if len(names) != len(args.weights):
        parser.error("--names needs one entry per weights file")

    if args.refreeze or not LABELS.exists():
        review = json.loads((args.bdd / "review.json").read_text(encoding="utf-8"))
        LABELS.write_text(json.dumps(freeze_labels(review)), encoding="utf-8")
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    if not labels["work_zone"]["frames"] and not labels["stop_signs"]["boxes"]:
        raise SystemExit("nothing has been reviewed yet")

    report = {
        "labels": labels["annotation"],
        "confidence": args.conf,
        "test_frames": len(labels["stop_signs"]["frames"]),
        "labelled_work_zone_frames": len(labels["work_zone"]["frames"]),
        "sign_candidates": labels["stop_signs"]["candidates"],
        "sign_candidates_unanswered": labels["stop_signs"]["unanswered"],
        "models": {name: evaluate(labels, args.bdd, weights, args.device, args.conf)
                   for name, weights in zip(names, args.weights)},
    }
    (ROOT / "results" / "bdd_eval.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name, entry in report["models"].items():
        for label, stats in entry.items():
            print(name, label, {k: v for k, v in stats.items() if k != "false_alarm_boxes"})


if __name__ == "__main__":
    main()
