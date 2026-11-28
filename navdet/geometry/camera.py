"""Pinhole camera mounted at a known height above a flat ground plane.

Camera frame: x right, y down, z forward (optical axis).
Level frame:  X right, Y down, Z forward and parallel to the ground; the
              ground is the plane ``Y = height_m``.
A positive pitch tilts the optical axis towards the ground.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PinholeCamera:
    fx: float
    fy: float
    cx: float
    cy: float
    height_m: float
    pitch_rad: float = 0.0

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        hfov_deg: float,
        height_m: float,
        pitch_deg: float = 0.0,
    ) -> "PinholeCamera":
        """Build intrinsics from the horizontal field of view (square pixels)."""
        if not 1.0 < hfov_deg < 179.0:
            raise ValueError("hfov_deg must be between 1 and 179 degrees")
        if height_m <= 0:
            raise ValueError("camera height must be positive")
        focal = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(focal, focal, width / 2.0, height / 2.0, height_m, math.radians(pitch_deg))

    @property
    def horizon_row(self) -> float:
        """Image row where the ground plane vanishes (at the principal column)."""
        return self.cy - self.fy * math.tan(self.pitch_rad)

    def ray(self, u: float, v: float) -> np.ndarray:
        """Direction of the pixel ray expressed in the level frame."""
        x = (u - self.cx) / self.fx
        y = (v - self.cy) / self.fy
        c, s = math.cos(self.pitch_rad), math.sin(self.pitch_rad)
        return np.array([x, y * c + s, c - y * s])

    def ground_point(self, u: float, v: float) -> tuple[float, float] | None:
        """Intersect a pixel ray with the ground.

        Returns ``(X, Z)`` in metres, or ``None`` for pixels at or above the horizon.
        """
        x, y, z = self.ray(u, v)
        if y <= 1e-6 or z <= 0:
            return None
        t = self.height_m / y
        return float(t * x), float(t * z)

    def project(self, point: np.ndarray) -> tuple[float, float]:
        """Project a level-frame point to pixel coordinates."""
        X, Y, Z = point
        c, s = math.cos(self.pitch_rad), math.sin(self.pitch_rad)
        y = Y * c - Z * s
        z = Y * s + Z * c
        if z <= 0:
            raise ValueError("point is behind the camera")
        return float(self.fx * X / z + self.cx), float(self.fy * y / z + self.cy)

    def ground_homography(self) -> np.ndarray:
        """3x3 matrix mapping ground coordinates ``(X, Z, 1)`` to pixels."""
        c, s = math.cos(self.pitch_rad), math.sin(self.pitch_rad)
        K = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])
        # Level-frame point (X, height, Z) rotated into the camera frame.
        M = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, -s, self.height_m * c],
                [0.0, c, self.height_m * s],
            ]
        )
        return K @ M
