"""Horizon estimation from several objects of similar height on flat ground."""

from __future__ import annotations

import numpy as np


def fit_horizon_row(boxes, image_height: int, min_objects: int = 4,
                    min_spread: float = 0.08) -> tuple[float, float] | None:
    """Fit ``h_px = slope * (v_bottom - v_horizon)`` robustly.

    Args:
        boxes: ``(x1, y1, x2, y2)`` of whole (uncut) objects of one class.
        image_height: used to reject groups with too little depth variation.

    Returns:
        ``(v_horizon, slope)`` or ``None`` when the boxes cannot constrain it.
    """
    usable = [b for b in boxes if b[3] - b[1] > 12]
    if len(usable) < min_objects:
        return None
    bottom = np.array([b[3] for b in usable], dtype=float)
    tall = np.array([b[3] - b[1] for b in usable], dtype=float)
    if np.ptp(bottom) < min_spread * image_height:
        return None
    i, j = np.triu_indices(len(usable), 1)
    apart = np.abs(bottom[i] - bottom[j]) > 0.02 * image_height
    if not apart.any():
        return None
    slope = float(np.median((tall[i] - tall[j])[apart] / (bottom[i] - bottom[j])[apart]))
    if slope <= 0.05:  # nearer objects must look taller
        return None
    return float(np.median(bottom - tall / slope)), slope
