"""Export the fine-tuned model to edge formats, with and without INT8.

Variants written to ``weights/``:

* ``navdet_yolo26n.onnx``                 ONNX, FP32
* ``navdet_yolo26n_int8_full.onnx``       static INT8, every quantisable operator
* ``navdet_yolo26n_int8.onnx``            static INT8, convolutions only, so box
                                          decoding stays in floating point
* ``navdet_yolo26n_openvino_model/``      OpenVINO, FP32
* ``navdet_yolo26n_int8_openvino_model/`` OpenVINO, INT8 (NNCF)

    python scripts/export.py --weights weights/navdet_yolo26n.pt --data data/yolo
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def letterbox(image: np.ndarray, size: int) -> np.ndarray:
    """Same resize-and-pad as inference, returned as an NCHW float tensor."""
    scale = size / max(image.shape[:2])
    height, width = round(image.shape[0] * scale), round(image.shape[1] * scale)
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - height) // 2, (size - width) // 2
    canvas[top : top + height, left : left + width] = resized
    return np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255


def calibration_images(data: Path, count: int, seed: int = 0) -> list[Path]:
    """Calibration frames come from the training set, never from validation."""
    images = sorted((data / "images" / "train").glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"no training images under {data}")
    random.Random(seed).shuffle(images)
    return images[:count]


def quantize_onnx(source: Path, target: Path, images: list[Path], imgsz: int,
                  conv_only: bool) -> None:
    import onnx
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, input_name: str):
            self.batches = ({input_name: letterbox(cv2.imread(str(p)), imgsz)} for p in images)

        def get_next(self):
            return next(self.batches, None)

    original = onnx.load(source)
    prepared = target.with_suffix(".prep.onnx")
    quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
    quantize_static(
        str(prepared),
        str(target),
        Reader(original.graph.input[0].name),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,  # avoids saturation on CPUs without VNNI
        op_types_to_quantize=["Conv"] if conv_only else None,
    )
    prepared.unlink(missing_ok=True)
    # Ultralytics reads class names and stride from the model metadata.
    quantised = onnx.load(target)
    del quantised.metadata_props[:]
    quantised.metadata_props.extend(original.metadata_props)
    onnx.save(quantised, target)


def move(produced: str | Path, target: Path) -> Path:
    produced = Path(produced)
    if produced.resolve() != target.resolve():
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
        shutil.move(str(produced), str(target))
    print(f"wrote {target}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "navdet_yolo26n.pt")
    parser.add_argument("--data", type=Path, default=Path("data/yolo"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--calibration", type=int, default=300)
    args = parser.parse_args()

    from ultralytics import YOLO

    weights = args.weights.resolve()
    data = args.data.resolve()
    stem = weights.with_suffix("")
    images = calibration_images(data, args.calibration)

    onnx_path = Path(YOLO(weights).export(format="onnx", imgsz=args.imgsz, simplify=True))
    onnx_path = move(onnx_path, stem.with_suffix(".onnx"))
    for suffix, conv_only in (("_int8_full.onnx", False), ("_int8.onnx", True)):
        target = Path(f"{stem}{suffix}")
        quantize_onnx(onnx_path, target, images, args.imgsz, conv_only)
        print(f"wrote {target}")

    fp32 = YOLO(weights).export(format="openvino", imgsz=args.imgsz)
    move(fp32, Path(f"{stem}_openvino_model"))

    # NNCF reads calibration images through a dataset file.
    listing = data / "calibration.txt"
    listing.write_text("\n".join(p.as_posix() for p in images), encoding="utf-8")
    spec = yaml.safe_load((data / "navdet.yaml").read_text())
    spec["val"] = listing.as_posix()
    calibration_yaml = data / "calibration.yaml"
    calibration_yaml.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    int8 = YOLO(weights).export(format="openvino", imgsz=args.imgsz, quantize=8,
                                data=str(calibration_yaml), fraction=1.0)
    move(int8, Path(f"{stem}_int8_openvino_model"))


if __name__ == "__main__":
    main()
