"""Speed, size and accuracy of every deployable variant on CPU and GPU.

Latency covers the full ``predict`` call (preprocessing, network and
postprocessing) on one image at a time, which is how a robot would run it.

    python scripts/benchmark.py --data data/yolo
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from evaluate import evaluate  # noqa: E402

WEIGHTS = ROOT / "weights"
BASE = "navdet_yolo26n"
# name, file, device, imgsz, half precision
VARIANTS = [
    ("PyTorch FP32", f"{BASE}.pt", "0", 640, False),
    ("PyTorch FP16", f"{BASE}.pt", "0", 640, True),
    ("PyTorch FP32", f"{BASE}.pt", "cpu", 640, False),
    ("ONNX Runtime FP32", f"{BASE}.onnx", "cpu", 640, False),
    ("ONNX Runtime INT8 (all ops)", f"{BASE}_int8_full.onnx", "cpu", 640, False),
    ("ONNX Runtime INT8 (conv only)", f"{BASE}_int8.onnx", "cpu", 640, False),
    ("OpenVINO FP32", f"{BASE}_openvino_model", "cpu", 640, False),
    ("OpenVINO INT8", f"{BASE}_int8_openvino_model", "cpu", 640, False),
]
SIZE_SWEEP = [512, 416, 320]  # input resolution as a second optimisation axis


def size_mb(path: Path) -> float:
    files = path.rglob("*") if path.is_dir() else [path]
    return sum(f.stat().st_size for f in files if f.is_file() and f.suffix != ".yaml") / 1e6


def latency(path: Path, device: str, imgsz: int, half: bool, images: list[np.ndarray],
            warmup: int = 15) -> dict:
    import torch
    from ultralytics import YOLO

    model = YOLO(str(path), task="detect")
    options = dict(imgsz=imgsz, device=device, conf=0.25, verbose=False)
    if half:
        options["quantize"] = 16  # FP16
    for image in images[:warmup]:
        model.predict(image, **options)
    samples, stages = [], {"preprocess": [], "inference": [], "postprocess": []}
    for image in images:
        start = time.perf_counter()
        result = model.predict(image, **options)[0]
        if device != "cpu":
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
        for key in stages:
            stages[key].append(result.speed[key])
    samples_array = np.array(samples)
    return {
        "latency_ms": float(samples_array.mean()),
        "latency_p50_ms": float(np.percentile(samples_array, 50)),
        "latency_p95_ms": float(np.percentile(samples_array, 95)),
        "fps": float(1000 / samples_array.mean()),
        "inference_ms": float(np.mean(stages["inference"])),
    }


def hardware() -> dict:
    import torch

    info = {
        "cpu": platform.processor(),
        "cpu_threads_torch": torch.get_num_threads(),
        "os": f"{platform.system()} {platform.release()}",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
    }
    try:
        import winreg

        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        info["cpu"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        pass
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data/yolo"))
    parser.add_argument("--images", type=int, default=200)
    parser.add_argument("--skip-accuracy", action="store_true")
    args = parser.parse_args()

    import torch

    data = args.data.resolve()
    paths = sorted((data / "images" / "val_roadwork").glob("*.jpg"))[: args.images]
    images = [cv2.imread(str(p)) for p in paths]
    runs = list(VARIANTS)
    runs += [("PyTorch FP32", f"{BASE}.pt", d, s, False) for s in SIZE_SWEEP for d in ("0", "cpu")]

    accuracy: dict = {}
    rows = []
    for name, filename, device, imgsz, half in runs:
        path = WEIGHTS / filename
        if not path.exists() or (device != "cpu" and not torch.cuda.is_available()):
            print(f"skipping {name} on {device}")
            continue
        print(f"== {name} | device {device} | {imgsz}px", flush=True)
        row = {"name": name, "file": filename, "device": "GPU" if device != "cpu" else "CPU",
               "imgsz": imgsz, "size_mb": round(size_mb(path), 2)}
        try:
            row.update(latency(path, device, imgsz, half, images))
            # Accuracy depends on weights, resolution and precision, not on
            # the device, so each combination is computed once.
            key = (filename, imgsz, half)
            if not args.skip_accuracy:
                if key not in accuracy:
                    eval_device = "0" if filename.endswith(".pt") and torch.cuda.is_available() else "cpu"
                    accuracy[key] = evaluate(path, data, imgsz, eval_device, half)
                row["accuracy"] = accuracy[key]
        except Exception as error:  # record the failure rather than hide it
            row["error"] = f"{type(error).__name__}: {error}"
            print("  FAILED", row["error"])
        rows.append(row)
        print("  ", {k: round(v, 2) for k, v in row.items() if isinstance(v, float)}, flush=True)
        payload = {"date": date.today().isoformat(), "hardware": hardware(),
                   "images": len(images), "runs": rows}
        (ROOT / "results" / "benchmarks.json").write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
