"""Unstructured L1 pruning: accuracy and speed before and after.

Zeroing weights keeps every tensor the same shape, so dense CPU and GPU
kernels do the same amount of work. The experiment measures how much accuracy
that costs and confirms that speed does not move without structured pruning or
a sparse runtime.

    python scripts/prune.py --data data/yolo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from benchmark import latency  # noqa: E402
from evaluate import evaluate  # noqa: E402


def prune_model(source: Path, amount: float, target: Path) -> float:
    """Globally prune convolution weights; returns the achieved sparsity."""
    import torch
    from torch.nn.utils import prune
    from ultralytics import YOLO

    model = YOLO(source)
    network = model.model.float()
    convs = [(m, "weight") for m in network.modules() if isinstance(m, torch.nn.Conv2d)]
    prune.global_unstructured(convs, pruning_method=prune.L1Unstructured, amount=amount)
    for module, name in convs:
        prune.remove(module, name)
    zeros = sum(int((m.weight == 0).sum()) for m, _ in convs)
    total = sum(m.weight.numel() for m, _ in convs)
    model.save(target)
    return zeros / total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "navdet_yolo26n.pt")
    parser.add_argument("--data", type=Path, default=Path("data/yolo"))
    parser.add_argument("--amounts", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6])
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    data = args.data.resolve()
    images = [cv2.imread(str(p)) for p in sorted((data / "images" / "val_roadwork").glob("*.jpg"))[:100]]
    scratch = ROOT / "runs" / "pruned"
    scratch.mkdir(parents=True, exist_ok=True)
    rows, targets = [], []
    for amount in args.amounts:
        target = scratch / f"pruned_{int(amount * 100)}.pt"
        sparsity = prune_model(args.weights, amount, target)
        rows.append({"amount": amount, "sparsity": sparsity,
                     "accuracy": evaluate(target, data, 640, args.device)})
        targets.append(target)

    # One timing per model drifts with the GPU's clock, so the models take turns
    # and each keeps its median run.
    timings = [[] for _ in targets]
    for _ in range(3):
        for index, target in enumerate(targets):
            timings[index].append(latency(target, args.device, 640, False, images))
    for row, runs in zip(rows, timings):
        row.update(sorted(runs, key=lambda run: run["fps"])[len(runs) // 2])
        print(f"amount {row['amount']:.0%}: mAP50 {row['accuracy']['mean']['ap50']:.3f}, "
              f"{row['fps']:.1f} FPS", flush=True)
    (ROOT / "results" / "pruning.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
