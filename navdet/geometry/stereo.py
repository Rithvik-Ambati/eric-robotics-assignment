"""Epipolar geometry of a rectified stereo pair (derivation: docs/epipolar.md)."""

from __future__ import annotations

import numpy as np


def skew(vector) -> np.ndarray:
    x, y, z = vector
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)


def fundamental_matrix(K1, K2, R, t) -> np.ndarray:
    """F such that ``x2.T @ F @ x1 == 0`` for the motion ``X2 = R @ X1 + t``."""
    essential = skew(t) @ R
    return np.linalg.inv(K2).T @ essential @ np.linalg.inv(K1)


def disparity_to_depth(disparity, focal_px: float, baseline_m: float):
    """``Z = f * B / d``. Non-positive disparities map to infinity."""
    d = np.asarray(disparity, dtype=float)
    safe = np.where(d > 0, d, 1.0)
    return np.where(d > 0, focal_px * baseline_m / safe, np.inf)


def depth_sigma(depth_m, focal_px: float, baseline_m: float, disparity_sigma_px: float = 0.25):
    """Depth uncertainty ``Z**2 / (f * B) * sigma_d``."""
    z = np.asarray(depth_m, dtype=float)
    return z**2 / (focal_px * baseline_m) * disparity_sigma_px
