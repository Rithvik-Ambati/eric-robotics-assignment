"""Drawing detections as ``Cone, 1.5m`` style annotations."""

from __future__ import annotations

import cv2
import numpy as np

DISPLAY_NAMES = {"cone": "Cone", "barrier": "Barrier", "stop_sign": "Stop Sign"}
COLOURS = {"cone": (0, 140, 255), "barrier": (0, 215, 255), "stop_sign": (60, 60, 230)}  # BGR


def caption(item: dict, show_interval: bool = False) -> str:
    """Text for one result, e.g. ``Cone, 6.2m`` or ``Cone, 6.2m +/-0.5m``."""
    name = DISPLAY_NAMES.get(item["label"], item["label"])
    estimate = item["distance"]
    if estimate["distance_m"] is None:
        return f"{name}, n/a"
    text = f"{name}, {estimate['distance_m']:.1f}m"
    if show_interval:
        text += f" +/-{estimate['interval_m']:.1f}m"  # OpenCV fonts are ASCII only
    if "cues_disagree" in estimate["flags"]:
        text += " (?)"
    if item.get("ttc_s") is not None:
        text += f" TTC {item['ttc_s']:.1f}s"
    return text


def _free_row(placed, left: int, top: int, width: int, height: int, tries: int = 8) -> int:
    """Move a caption upwards until it no longer covers an earlier one."""
    for _ in range(tries):
        clash = any(left < x + w and left + width > x and top < y + h and top + height > y
                    for x, y, w, h in placed)
        if not clash or top - height - 1 < 0:
            break
        top -= height + 1
    return top


def draw(image: np.ndarray, items: list[dict], show_interval: bool = False) -> np.ndarray:
    """Return a copy of ``image`` with boxes and captions drawn."""
    canvas = image.copy()
    scale = max(0.45, min(canvas.shape[:2]) / 1100)
    thickness = max(1, round(scale * 2.2))
    # Far objects first so that near captions stay on top.
    order = sorted(items, key=lambda i: -(i["distance"]["distance_m"] or 0))
    placed: list[tuple[int, int, int, int]] = []  # caption rectangles already used
    for item in order:
        x1, y1, x2, y2 = (int(round(v)) for v in item["box"])
        colour = COLOURS.get(item["label"], (0, 255, 0))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, thickness)
        text = caption(item, show_interval)
        if item.get("track_id") is not None:
            text = f"#{item['track_id']} {text}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        left = max(0, min(x1, canvas.shape[1] - tw - 6))
        w, h = tw + 6, th + base + 4
        top = _free_row(placed, left, y1 - h if y1 >= h else y1, w, h)
        placed.append((left, top, w, h))
        if top + h < y1 - 1:  # leader line back to a caption that was moved up
            cv2.line(canvas, (x1, y1), (left + 2, top + h), colour, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (left, top), (left + w, top + h), colour, -1)
        cv2.putText(canvas, text, (left + 3, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (0, 0, 0), thickness, cv2.LINE_AA)
    return canvas
