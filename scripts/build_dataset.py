"""Merge the three sources into one YOLO dataset, filling missing labels.

Merging datasets that annotate different classes teaches a detector that the
unlabelled ones are background. Teachers fill those gaps with pseudo-labels:

* stage 1: a COCO-pretrained teacher adds stop signs to ROADWork.
* stage 2: additionally, the stage-1 model adds cones and barriers to COCO,
  and both teachers label BDD100K frames.

Validation images are never pseudo-labelled, so every reported number is
measured against human annotation.

    python scripts/build_dataset.py --data data --stage 1
    python scripts/build_dataset.py --data data --stage 2 --student runs/stage1/weights/best.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import yaml

CLASSES = ["cone", "barrier", "stop_sign"]
LONG_SIDE = 960


def iou(a, b) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def load_manifest(data: Path, name: str) -> list[dict]:
    return json.loads((data / f"manifest_{name}.json").read_text(encoding="utf-8"))


def pseudo_label(model, data: Path, records: list[dict], wanted: dict[int, str], conf: float,
                 device: str) -> int:
    """Append confident teacher boxes that do not overlap an existing label."""
    added = 0
    for start in range(0, len(records), 16):
        chunk = records[start : start + 16]
        paths = [str(data / r["file"]) for r in chunk]
        results = model.predict(paths, imgsz=640, conf=conf, classes=list(wanted), device=device,
                                verbose=False)
        for record, result in zip(chunk, results):
            for box, cls in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist()):
                label = wanted[int(cls)]
                if all(b["label"] != label or iou(b["box"], box) < 0.5 for b in record["boxes"]):
                    record["boxes"].append({"label": label, "box": box, "pseudo": True})
                    added += 1
        if start % 320 == 0:
            print(f"  pseudo-labelling {start + len(chunk)}/{len(records)}", flush=True)
    return added


def export_record(data: Path, out: Path, subset: str, record: dict) -> None:
    """Write one resized image and its normalised YOLO label file."""
    source = data / record["file"]
    stem = f"{record['source']}_{source.stem}"
    image_path = out / "images" / subset / f"{stem}.jpg"
    if not image_path.exists():
        image = cv2.imread(str(source))
        if image is None:
            raise OSError(f"unreadable image {source}")
        scale = LONG_SIDE / max(image.shape[:2])
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    width, height = record["width"], record["height"]
    lines = []
    for item in record["boxes"]:
        x1, y1, x2, y2 = item["box"]
        x1, x2 = max(0.0, x1), min(float(width), x2)
        y1, y2 = max(0.0, y1), min(float(height), y2)
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(
            f"{CLASSES.index(item['label'])} {(x1 + x2) / 2 / width:.6f} "
            f"{(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
        )
    (out / "labels" / subset / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    parser.add_argument("--coco-teacher", default="yolo26s.pt")
    parser.add_argument("--student", help="stage-1 weights, required for stage 2")
    parser.add_argument("--bdd-negatives", type=int, default=100)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.stage == 2 and not args.student:
        parser.error("--student is required for stage 2")

    from ultralytics import YOLO

    data = args.data.resolve()
    roadwork = load_manifest(data, "roadwork")
    if (data / "manifest_coco.json").exists():
        coco = load_manifest(data, "coco")
    elif args.stage == 1:  # stage 1 can start while COCO is still downloading
        print("warning: COCO manifest missing, stage 1 uses ROADWork only", flush=True)
        coco = []
    else:
        parser.error("stage 2 needs manifest_coco.json")
    train_roadwork = [r for r in roadwork if r["split"] == "train"]
    train_coco = [r for r in coco if r["split"] == "train"]
    bdd: list[dict] = []

    teacher = YOLO(args.coco_teacher)
    stop_index = next(i for i, n in teacher.names.items() if n == "stop sign")
    print("COCO teacher: stop signs on ROADWork", flush=True)
    pseudo_label(teacher, data, train_roadwork, {stop_index: "stop_sign"}, 0.6, args.device)

    if args.stage == 2:
        bdd = load_manifest(data, "bdd")
        student = YOLO(args.student)
        wanted = {i: n for i, n in student.names.items() if n in ("cone", "barrier")}
        print("stage-1 teacher: cones and barriers on COCO and BDD100K", flush=True)
        pseudo_label(student, data, train_coco, wanted, 0.5, args.device)
        pseudo_label(student, data, bdd, wanted, 0.5, args.device)
        print("COCO teacher: stop signs on BDD100K", flush=True)
        pseudo_label(teacher, data, bdd, {stop_index: "stop_sign"}, 0.6, args.device)
        labelled = [r for r in bdd if r["boxes"]]
        bdd = labelled + [r for r in bdd if not r["boxes"]][: args.bdd_negatives]

    subsets = {
        "train": train_roadwork + train_coco + bdd,
        "val_roadwork": [r for r in roadwork if r["split"] == "val"],
        "val_coco": [r for r in coco if r["split"] == "val"],
    }
    out = data / "yolo"
    for subset, records in subsets.items():
        shutil.rmtree(out / "labels" / subset, ignore_errors=True)
        if subset == "train":
            shutil.rmtree(out / "images" / subset, ignore_errors=True)
        (out / "images" / subset).mkdir(parents=True, exist_ok=True)
        (out / "labels" / subset).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda r: export_record(data, out, subset, r), records))

    names = dict(enumerate(CLASSES))
    configs = {
        "navdet": ["images/val_roadwork"] + (["images/val_coco"] if subsets["val_coco"] else []),
        "val_roadwork": "images/val_roadwork",
        "val_coco": "images/val_coco",
    }
    for name, validation in configs.items():
        spec = {"path": out.as_posix(), "train": "images/train", "val": validation, "names": names}
        (out / f"{name}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")

    summary = {"stage": args.stage, "subsets": {}}
    for subset, records in subsets.items():
        human = Counter(b["label"] for r in records for b in r["boxes"] if not b.get("pseudo"))
        pseudo = Counter(b["label"] for r in records for b in r["boxes"] if b.get("pseudo"))
        summary["subsets"][subset] = {
            "images": len(records),
            "images_by_source": dict(Counter(r["source"] for r in records)),
            "human_boxes": dict(human),
            "pseudo_boxes": dict(pseudo),
        }
    results = Path(__file__).resolve().parents[1] / "results"
    results.mkdir(exist_ok=True)
    (results / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
