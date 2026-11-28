"""Multi-object tracking with optical flow, plus time-to-collision.

Each track's box is moved to the next frame with pyramidal Lucas-Kanade flow
measured on corners inside it, then matched to new detections by IoU. This
keeps small fast-moving cones associated when plain IoU would lose them.

Time-to-collision uses the looming relation. An object approached at constant
speed grows as ``h(t) ~ 1 / (T - t)``, so ``1 / h`` falls linearly to zero at
the collision time ``T``. Fitting a line to ``1 / h`` needs no camera
calibration and no object size.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def time_to_collision(times, heights, min_samples: int = 5, horizon_s: float = 30.0):
    """Seconds until collision from a history of box heights, or ``None``."""
    if len(times) < min_samples:
        return None
    t = np.asarray(times, dtype=float)
    inverse = 1.0 / np.asarray(heights, dtype=float)
    slope, intercept = np.polyfit(t - t[-1], inverse, 1)
    if slope >= 0 or intercept <= 0:  # not approaching
        return None
    ttc = -intercept / slope
    return float(ttc) if ttc <= horizon_s else None


@dataclass
class Track:
    track_id: int
    label: str
    box: list[float]
    missed: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=15))  # (time, height)
    trail: deque = field(default_factory=lambda: deque(maxlen=30))  # box bottom centres


class FlowTracker:
    def __init__(self, fps: float = 30.0, iou_threshold: float = 0.2, max_missed: int = 8):
        self.fps = fps
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.tracks: list[Track] = []
        self.frame_index = 0
        self._next_id = 1
        self._previous_gray: np.ndarray | None = None

    def _propagate(self, gray: np.ndarray) -> None:
        """Move every track's box by the median optical flow inside it."""
        if self._previous_gray is None or self._previous_gray.shape != gray.shape:
            return
        height, width = gray.shape
        for track in self.tracks:
            x1, y1, x2, y2 = (int(round(v)) for v in track.box)
            x1, x2 = max(0, x1), min(width, x2)
            y1, y2 = max(0, y1), min(height, y2)
            if x2 - x1 < 5 or y2 - y1 < 5:
                continue
            mask = np.zeros_like(gray)
            mask[y1:y2, x1:x2] = 255
            corners = cv2.goodFeaturesToTrack(self._previous_gray, 30, 0.01, 3, mask=mask)
            if corners is None:
                continue
            moved, status, _ = cv2.calcOpticalFlowPyrLK(
                self._previous_gray, gray, corners, None, winSize=(21, 21), maxLevel=3
            )
            good = status.reshape(-1) == 1
            if good.sum() < 3:
                continue
            dx, dy = np.median((moved - corners).reshape(-1, 2)[good], axis=0)
            track.box = [track.box[0] + dx, track.box[1] + dy, track.box[2] + dx, track.box[3] + dy]

    def update(self, frame: np.ndarray, items: list[dict]) -> list[dict]:
        """Assign ``track_id``, ``ttc_s`` and ``trail`` to this frame's detections."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._propagate(gray)
        pairs = sorted(
            (
                (iou(track.box, item["box"]), t, d)
                for t, track in enumerate(self.tracks)
                for d, item in enumerate(items)
                if track.label == item["label"]
            ),
            reverse=True,
        )
        used_tracks: set[int] = set()
        assigned: dict[int, Track] = {}
        for score, t, d in pairs:
            if score < self.iou_threshold:
                break
            if t not in used_tracks and d not in assigned:
                used_tracks.add(t)
                assigned[d] = self.tracks[t]

        for t, track in enumerate(self.tracks):
            if t not in used_tracks:
                track.missed += 1

        now = self.frame_index / self.fps
        for d, item in enumerate(items):
            track = assigned.get(d)
            if track is None:
                track = Track(self._next_id, item["label"], list(item["box"]))
                self._next_id += 1
                self.tracks.append(track)
            x1, y1, x2, y2 = item["box"]
            track.box, track.missed = list(item["box"]), 0
            flags = item.get("distance", {}).get("flags", [])
            if "bottom_truncated" in flags or "height_truncated" in flags:
                track.history.clear()  # a cut box does not grow like a whole one
            else:
                track.history.append((now, max(1.0, y2 - y1)))
            track.trail.append(((x1 + x2) / 2.0, y2))
            item["track_id"] = track.track_id
            times, heights = zip(*track.history) if track.history else ((), ())
            item["ttc_s"] = time_to_collision(times, heights)
            item["trail"] = list(track.trail)

        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        self._previous_gray = gray
        self.frame_index += 1
        return items
