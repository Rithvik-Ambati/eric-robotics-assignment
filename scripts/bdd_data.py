"""BDD100K frames: a held-out test set and additional training images.

BDD100K has human boxes for traffic signs but no cone, barrier or stop sign
class, so test labels for those classes start as model proposals that are then
checked against the images and corrected in ``scripts/review_labels.py``. They
are not independent human annotation. Subcommands, in order:

    python scripts/bdd_data.py split      --bdd D:/datasets/bdd_val --exclude old/manifest_bdd.json
    python scripts/bdd_data.py candidates --bdd D:/datasets/bdd_val
    python scripts/bdd_data.py trainset   --bdd D:/datasets/bdd_val --base D:/datasets/navdet --out D:/datasets/navdet_bdd

Test and training frames never share a file name prefix, which groups related
BDD100K clips.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_dataset import CLASSES, export_record, iou  # noqa: E402

TEST_PERCENT = 30
MIN_SIDE = 12  # smaller objects cannot be judged by eye and are not scored


def group_of(name: str) -> str:
    return Path(name).stem.split("-")[0]


def assign_split(name: str, trained_groups: set[str]) -> str:
    """Deterministic split by name prefix; prefixes seen in training stay there."""
    group = group_of(name)
    if group in trained_groups:
        return "train"
    bucket = int(hashlib.sha1(group.encode()).hexdigest()[:8], 16) % 100
    return "test" if bucket < TEST_PERCENT else "train"


def to_pixels(box, width: int, height: int) -> list[float]:
    x, y, w, h = box
    return [x * width, y * height, (x + w) * width, (y + h) * height]


def red_fraction(crop: np.ndarray) -> float:
    if crop.size == 0:
        return 0.0
    hue, saturation, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    red = ((hue <= 10) | (hue >= 165)) & (saturation >= 90) & (value >= 50)
    return float(red.mean())


def merge_candidates(candidates: list[dict], threshold: float = 0.5) -> list[dict]:
    """Collapse overlapping boxes; the earliest candidate keeps its box."""
    merged: list[dict] = []
    for item in candidates:
        for kept in merged:
            if iou(kept["box"], item["box"]) >= threshold:
                kept["sources"] = sorted(set(kept["sources"]) | set(item["sources"]))
                break
        else:
            merged.append({"box": item["box"], "sources": list(item["sources"])})
    return merged


def load_split(bdd: Path) -> list[dict]:
    return json.loads((bdd / "split.json").read_text(encoding="utf-8"))


def split(args) -> None:
    samples = json.loads((args.bdd / "samples.json").read_text(encoding="utf-8"))["samples"]
    trained = set()
    if args.exclude:
        earlier = json.loads(args.exclude.read_text(encoding="utf-8"))
        trained = {group_of(r["file"]) for r in earlier}
    records, missing = [], 0
    for sample in samples:
        name = Path(sample["filepath"]).name
        if not (args.bdd / "images" / "bdd" / name).exists():
            missing += 1
            continue
        width, height = sample["metadata"]["width"], sample["metadata"]["height"]
        signs = [to_pixels(d["bounding_box"], width, height)
                 for d in (sample.get("detections") or {}).get("detections", [])
                 if d["label"] == "traffic sign"]
        records.append({
            "id": Path(name).stem, "file": f"images/bdd/{name}", "width": width, "height": height,
            "split": assign_split(name, trained), "signs": signs,
            "weather": (sample.get("weather") or {}).get("label"),
            "timeofday": (sample.get("timeofday") or {}).get("label"),
        })
    records.sort(key=lambda r: r["id"])
    (args.bdd / "split.json").write_text(json.dumps(records), encoding="utf-8")
    print(f"{len(records)} frames ({missing} without an image): "
          f"{dict(Counter(r['split'] for r in records))}")


def detect(model, bdd: Path, records: list[dict], *, imgsz: int, conf: float, device: str,
           classes: list[int] | None = None, label: str = "") -> dict[str, list]:
    """``{frame id: [(class name, confidence, box), ...]}``."""
    found = {}
    for start in range(0, len(records), 16):
        chunk = records[start : start + 16]
        results = model.predict([str(bdd / r["file"]) for r in chunk], imgsz=imgsz, conf=conf,
                                classes=classes, device=device, verbose=False)
        for record, result in zip(chunk, results):
            boxes = result.boxes
            found[record["id"]] = [
                (result.names[int(c)], float(s), [float(v) for v in b])
                for b, s, c in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())
            ]
        if start % 640 == 0:
            print(f"  {label}: {start + len(chunk)}/{len(records)}", flush=True)
    return found


def load_models(args):
    from ultralytics import YOLO

    student, teacher = YOLO(str(args.weights)), YOLO(str(args.coco_teacher))
    stop = next(i for i, n in teacher.names.items() if n == "stop sign")
    return student, teacher, stop


def candidates(args) -> None:
    target = args.bdd / "review.json"
    if target.exists():
        raise SystemExit(f"{target} exists and may hold answers; move it away to start again")
    records = [r for r in load_split(args.bdd) if r["split"] == "test"]
    student, teacher, stop = load_models(args)
    ours = detect(student, args.bdd, records, imgsz=640, conf=0.1, device=args.device, label="model")
    coco = detect(teacher, args.bdd, records, imgsz=1280, conf=0.05, device=args.device,
                  classes=[stop], label="COCO teacher")

    signs = []
    for record in records:
        proposals = [{"box": b, "sources": ["teacher"]} for _, _, b in coco[record["id"]]]
        proposals += [{"box": b, "sources": ["model"]} for n, _, b in ours[record["id"]]
                      if n == "stop_sign"]
        red = []
        image = None
        for box in record["signs"]:
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            if min(x2 - x1, y2 - y1) < MIN_SIDE:
                continue
            image = cv2.imread(str(args.bdd / record["file"])) if image is None else image
            # Independent of both models, so a stop sign they miss can still be found.
            if red_fraction(image[y1:y2, x1:x2]) >= 0.3 and 0.7 <= (x2 - x1) / (y2 - y1) <= 1.4:
                red.append({"box": box, "sources": ["red human sign box"]})
        # Human-drawn sign boxes replace model boxes wherever they overlap.
        for item in proposals:
            match = max(record["signs"], key=lambda s: iou(s, item["box"]), default=None)
            if match is not None and iou(match, item["box"]) >= 0.5:
                item["box"], item["sources"] = match, item["sources"] + ["human sign box"]
        for index, item in enumerate(merge_candidates(red + proposals)):
            x1, y1, x2, y2 = item["box"]
            if min(x2 - x1, y2 - y1) >= MIN_SIDE:
                signs.append({"key": f"{record['id']}#{index}", "image": record["id"],
                              **item, "answer": None})

    rng = random.Random(args.seed)
    rng.shuffle(signs)
    # Candidates that a model proposed come first; boxes found by colour alone follow.
    signs.sort(key=lambda s: s["sources"] == ["red human sign box"])
    with_objects = [r for r in records
                    if any(n != "stop_sign" and s >= 0.25 for n, s, _ in ours[r["id"]])]
    chosen = rng.sample(with_objects, min(args.work_frames, len(with_objects)))
    picked = {r["id"] for r in chosen}
    others = [r for r in records if r["id"] not in picked]
    chosen_random = rng.sample(others, min(args.random_frames, len(others)))
    frames = []
    for origin, group in (("model", chosen), ("random", chosen_random)):
        for record in group:
            boxes = [{"label": n, "box": b} for n, s, b in ours[record["id"]]
                     if n != "stop_sign" and s >= 0.25]
            frames.append({"image": record["id"], "origin": origin, "boxes": boxes, "done": False})
    rng.shuffle(frames)

    review = {"proposed_by": args.weights.name, "min_side_px": MIN_SIDE,
              "test_frames": [r["id"] for r in records],
              "frames_with_proposals": len(with_objects), "signs": signs, "frames": frames}
    target.write_text(json.dumps(review), encoding="utf-8")
    print(f"test frames {len(records)}; stop sign candidates {len(signs)}; "
          f"frames to label {len(frames)} ({len(chosen)} chosen by the model, "
          f"{len(chosen_random)} random; {len(with_objects)} had proposals)")


def choose_training(record: dict, ours: list, coco: list) -> tuple[str, list[dict]]:
    """Decide how one training frame is used: ``(kind, boxes)``.

    A frame with any uncertain object is skipped, because an unlabelled object
    would be learnt as background.
    """
    boxes = []
    for name, score, box in ours:
        if name == "stop_sign":
            continue
        if score >= 0.5:
            boxes.append({"label": name, "box": box, "pseudo": True})
        elif score >= 0.25:
            return "skip", []
    for _, score, box in coco:
        match = max(record["signs"], key=lambda s: iou(s, box), default=None)
        if score >= 0.6 and match is not None and iou(match, box) >= 0.5:
            boxes.append({"label": "stop_sign", "box": match, "pseudo": True})
        elif score >= 0.1:
            return "skip", []
    if boxes:
        return "positive", boxes
    faint = any(name != "stop_sign" and score >= 0.15 for name, score, _ in ours)
    readable = any(min(s[2] - s[0], s[3] - s[1]) >= 20 for s in record["signs"])
    if faint or not readable:
        return "skip", []
    fooled = any(name == "stop_sign" and score >= 0.1 for name, score, _ in ours)
    return ("hard_negative" if fooled else "sign_negative"), []


def apply_fixes(records: list[dict], fixes: dict) -> list[dict]:
    """Drop listed frames and remove stop sign labels that were found to be wrong."""
    kept = []
    for record in records:
        if record["id"] in fixes.get("drop", []):
            continue
        if record["id"] in fixes.get("not_a_stop_sign", []):
            record = {**record, "boxes": [b for b in record["boxes"] if b["label"] != "stop_sign"]}
        kept.append(record)
    return kept


def update_summary(summary: dict, labels_dir: Path) -> dict:
    """Describe the enlarged training split in ``results/dataset_summary.json``.

    BDD100K frames add no human boxes, so every box beyond the human count is a
    pseudo-label.
    """
    files = list(labels_dir.glob("*.txt"))
    counts = Counter(CLASSES[int(line.split()[0])]
                     for path in files for line in path.read_text().splitlines() if line.strip())
    train = summary["subsets"]["train"]
    sources = train["images_by_source"]
    train["images"] = len(files)
    sources["bdd"] = len(files) - sum(n for name, n in sources.items() if name != "bdd")
    train["pseudo_boxes"] = {name: counts[name] - train["human_boxes"].get(name, 0)
                             for name in CLASSES if counts[name] > train["human_boxes"].get(name, 0)}
    return summary


def trainset(args) -> None:
    records = [r for r in load_split(args.bdd) if r["split"] == "train"]
    source, out = args.base / "yolo", args.out / "yolo"
    if out.exists():
        raise SystemExit(f"{out} exists; remove it to rebuild")
    student, teacher, stop = load_models(args)
    ours = detect(student, args.bdd, records, imgsz=640, conf=0.1, device=args.device, label="model")
    coco = detect(teacher, args.bdd, records, imgsz=1280, conf=0.1, device=args.device,
                  classes=[stop], label="COCO teacher")

    chosen: dict[str, list] = {"positive": [], "hard_negative": [], "sign_negative": []}
    for record in records:
        kind, boxes = choose_training(record, ours[record["id"]], coco[record["id"]])
        if kind != "skip":
            chosen[kind].append({**record, "source": "bdd", "boxes": boxes})
    available = {k: len(v) for k, v in chosen.items()}
    rng = random.Random(args.seed)
    spare = max(0, args.negatives - len(chosen["hard_negative"]))
    chosen["sign_negative"] = rng.sample(chosen["sign_negative"],
                                         min(spare, len(chosen["sign_negative"])))
    added = [r for group in chosen.values() for r in group]
    fixes = json.loads(args.fixes.read_text(encoding="utf-8")) if args.fixes.exists() else {}
    added = apply_fixes(added, fixes)

    # The base images are hard-linked; labels are copied because they may be rewritten.
    for kind in ("images", "labels"):
        (out / kind / "train").mkdir(parents=True)
        for path in (source / kind / "train").iterdir():
            (os.link if kind == "images" else shutil.copy2)(path, out / kind / "train" / path.name)
    base_count = len(list((out / "images" / "train").iterdir()))
    for record in added:
        export_record(args.bdd, out, "train", record)
    total = len(list((out / "images" / "train").iterdir()))

    spec = (source / "navdet.yaml").read_text(encoding="utf-8").splitlines()
    lines = []
    for line in spec:
        if line.startswith("path:"):
            line = f"path: {out.resolve().as_posix()}"
        elif line.startswith("- images/val"):
            line = f"- {(source / line[2:]).resolve().as_posix()}"
        lines.append(line)
    (out / "navdet.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "bdd_train_frames_considered": len(records),
        "available": available,
        "selected": {k: len(v) for k, v in chosen.items()},
        "frames_added": len(added),
        "frames_dropped_after_inspection": len(fixes.get("drop", [])),
        "frames_with_wrong_stop_labels_removed": len(fixes.get("not_a_stop_sign", [])),
        "pseudo_boxes_added": dict(Counter(b["label"] for r in added for b in r["boxes"])),
        "train_images_before": base_count,
        "train_images_after": total,
    }
    (ROOT / "results" / "bdd_training.json").write_text(json.dumps(summary, indent=2),
                                                        encoding="utf-8")
    described = ROOT / "results" / "dataset_summary.json"
    if described.exists():
        updated = update_summary(json.loads(described.read_text(encoding="utf-8")),
                                 out / "labels" / "train")
        described.write_text(json.dumps(updated, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("split", split), ("candidates", candidates), ("trainset", trainset)):
        sub = commands.add_parser(name)
        sub.set_defaults(handler=handler)
        sub.add_argument("--bdd", type=Path, required=True, help="folder with samples.json and images/bdd")
        sub.add_argument("--seed", type=int, default=0)
        if name == "split":
            sub.add_argument("--exclude", type=Path,
                             help="manifest of BDD frames used by earlier training")
            continue
        sub.add_argument("--weights", type=Path, default=ROOT / "weights" / "navdet_yolo26n.pt")
        sub.add_argument("--coco-teacher", default="yolo26s.pt")
        sub.add_argument("--device", default="0")
        if name == "candidates":
            sub.add_argument("--work-frames", type=int, default=110)
            sub.add_argument("--random-frames", type=int, default=30)
        else:
            sub.add_argument("--base", type=Path, required=True, help="data folder holding yolo/")
            sub.add_argument("--out", type=Path, required=True)
            sub.add_argument("--negatives", type=int, default=600)
            sub.add_argument("--fixes", type=Path,
                             default=ROOT / "configs" / "bdd_label_fixes.json",
                             help="frames and labels to correct after inspection")
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
