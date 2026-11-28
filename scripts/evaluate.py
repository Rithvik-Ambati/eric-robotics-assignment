"""Detection accuracy on human-annotated validation images.

Cone and barrier are scored on ROADWork validation images and stop sign on
COCO validation images, so each class is only measured where it is annotated.

    python scripts/evaluate.py --weights weights/navdet_yolo26n.pt --data data/yolo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCORED = {"val_roadwork": ["cone", "barrier"], "val_coco": ["stop_sign"]}


def evaluate(weights: str, data: Path, imgsz: int = 640, device: str | None = None,
             half: bool = False) -> dict:
    """Per-class precision, recall, AP50 and AP50-95 plus their mean."""
    from ultralytics import YOLO

    if device is None:
        device = "0" if str(weights).endswith(".pt") else "cpu"
    model = YOLO(str(weights), task="detect")
    classes: dict[str, dict] = {}
    precision = {"quantize": 16} if half else {}
    for subset, scored in SCORED.items():
        metrics = model.val(
            data=str(data / f"{subset}.yaml"), imgsz=imgsz, device=device, batch=1,
            rect=False, plots=False, verbose=False, workers=0,
            project=str(ROOT / "runs" / "val"), name=subset, exist_ok=True, **precision,
        )
        box = metrics.box
        for row, class_index in enumerate(box.ap_class_index):
            name = metrics.names[int(class_index)]
            if name in scored:
                classes[name] = {
                    "precision": float(box.p[row]),
                    "recall": float(box.r[row]),
                    "ap50": float(box.ap50[row]),
                    "ap50_95": float(box.ap[row]),
                    "subset": subset,
                }
    mean = {
        key: sum(c[key] for c in classes.values()) / max(1, len(classes))
        for key in ("precision", "recall", "ap50", "ap50_95")
    }
    return {"imgsz": imgsz, "classes": classes, "mean": mean}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/yolo"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "accuracy.json")
    parser.add_argument("--tag", default=None, help="key to store the result under")
    args = parser.parse_args()

    result = evaluate(args.weights, args.data.resolve(), args.imgsz, args.device)
    store = json.loads(args.out.read_text()) if args.out.exists() else {}
    store[args.tag or Path(args.weights).name] = result
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(store, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
