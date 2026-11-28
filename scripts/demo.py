"""Annotate images or a video from the command line.

    python scripts/demo.py assets/samples --out outputs
    python scripts/demo.py drive.mp4 --out outputs --hfov 70 --height 1.4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from navdet.annotate import draw  # noqa: E402
from navdet.bev import draw_objects, warp_to_bev  # noqa: E402
from navdet.pipeline import Pipeline  # noqa: E402
from navdet.tracking import FlowTracker  # noqa: E402

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", type=Path, help="image, folder of images or video")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--weights", help="override the detector weights")
    parser.add_argument("--conf", type=float)
    parser.add_argument("--hfov", type=float, help="horizontal field of view in degrees")
    parser.add_argument("--height", type=float, help="camera height in metres")
    parser.add_argument("--pitch", type=float, help="camera pitch in degrees, positive = down")
    parser.add_argument("--interval", action="store_true", help="show the +/- range")
    parser.add_argument("--bev", action="store_true", help="also save a bird's-eye view")
    args = parser.parse_args()

    if not args.source.exists():
        parser.error(f"no such file or folder: {args.source}")
    pipeline = Pipeline(weights=args.weights)
    args.out.mkdir(parents=True, exist_ok=True)
    camera_args = dict(hfov_deg=args.hfov, height_m=args.height, pitch_deg=args.pitch)

    if args.source.is_dir() or args.source.suffix.lower() in IMAGE_TYPES:
        paths = sorted(p for p in args.source.iterdir() if p.suffix.lower() in IMAGE_TYPES) \
            if args.source.is_dir() else [args.source]
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:
                print(f"skipping unreadable file {path}")
                continue
            camera = pipeline.camera_for(image, **camera_args)
            result = pipeline(image, camera, args.conf)
            cv2.imwrite(str(args.out / f"{path.stem}_annotated.jpg"),
                        draw(image, result["detections"], args.interval))
            (args.out / f"{path.stem}.json").write_text(json.dumps(result, indent=2))
            if args.bev:
                bev = draw_objects(warp_to_bev(image, camera), result["detections"])
                cv2.imwrite(str(args.out / f"{path.stem}_bev.jpg"), bev)
            print(f"{path.name}: {len(result['detections'])} objects")
        return

    capture = cv2.VideoCapture(str(args.source))
    if not capture.isOpened():
        parser.error(f"cannot open video {args.source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    tracker, writer, frames = FlowTracker(fps=fps), None, 0
    target = args.out / f"{args.source.stem}_tracked.mp4"
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        result = pipeline(frame, pipeline.camera_for(frame, **camera_args), args.conf)
        items = tracker.update(frame, result["detections"])
        canvas = draw(frame, items, args.interval)
        for item in items:
            for a, b in zip(item["trail"], item["trail"][1:]):
                cv2.line(canvas, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 255, 0), 2)
        if writer is None:
            writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (canvas.shape[1], canvas.shape[0]))
        writer.write(canvas)
        frames += 1
    capture.release()
    if writer is not None:
        writer.release()
    print(f"{frames} frames written to {target}")


if __name__ == "__main__":
    main()
