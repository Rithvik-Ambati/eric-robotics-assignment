"""Fine-tune a pretrained detector on the merged navigation dataset.

    python scripts/train.py --data data/yolo/navdet.yaml --model yolo26n.pt --name stage1
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", required=True, help="dataset YAML from build_dataset.py")
    parser.add_argument("--model", default="yolo26n.pt", help="pretrained or previous weights")
    parser.add_argument("--name", default="stage1")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--freeze", type=int, default=0, help="number of layers to freeze")
    parser.add_argument("--time", type=float, help="wall-clock budget in hours")
    parser.add_argument("--export-to", help="copy the best weights to this path")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        freeze=args.freeze or None,
        time=args.time,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        patience=15,
        close_mosaic=5,
        cos_lr=True,
        seed=0,
        deterministic=True,
        plots=True,
    )
    save_dir = Path(model.trainer.save_dir)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    shutil.copy2(save_dir / "results.csv", results / f"training_{args.name}.csv")
    if args.export_to:
        target = ROOT / args.export_to
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(save_dir / "weights" / "best.pt", target)
        print(f"best weights copied to {target}")


if __name__ == "__main__":
    main()
