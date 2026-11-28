"""Bird's-eye view through the ground-plane homography."""

from __future__ import annotations

import cv2
import numpy as np

from .annotate import COLOURS, DISPLAY_NAMES
from .geometry import PinholeCamera


def warp_to_bev(image: np.ndarray, camera: PinholeCamera, x_range=(-10.0, 10.0),
                z_range=(2.0, 30.0), pixels_per_metre: int = 20) -> np.ndarray:
    """Top-down view of the ground plane; far is up, right is right.

    Only the ground is geometrically correct. Anything standing above it is
    smeared away from the camera, which is a property of the homography.
    """
    width = int((x_range[1] - x_range[0]) * pixels_per_metre)
    height = int((z_range[1] - z_range[0]) * pixels_per_metre)
    # BEV pixel -> ground metres.
    to_ground = np.array(
        [
            [1.0 / pixels_per_metre, 0.0, x_range[0]],
            [0.0, -1.0 / pixels_per_metre, z_range[1]],
            [0.0, 0.0, 1.0],
        ]
    )
    bev_to_image = camera.ground_homography() @ to_ground
    return cv2.warpPerspective(
        image, bev_to_image, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )


def draw_objects(bev: np.ndarray, items: list[dict], x_range=(-10.0, 10.0),
                 z_range=(2.0, 30.0), pixels_per_metre: int = 20) -> np.ndarray:
    """Mark detections on a bird's-eye image with range rings every 5 m."""
    canvas = bev.copy()
    origin = (int(-x_range[0] * pixels_per_metre), int(z_range[1] * pixels_per_metre))
    for radius in range(5, int(z_range[1]) + 1, 5):
        cv2.circle(canvas, origin, radius * pixels_per_metre, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{radius}m", (origin[0] + 4, origin[1] - radius * pixels_per_metre - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
    for item in items:
        estimate = item["distance"]
        if estimate["distance_m"] is None:
            continue
        point = (
            int((estimate["lateral_m"] - x_range[0]) * pixels_per_metre),
            int((z_range[1] - estimate["forward_m"]) * pixels_per_metre),
        )
        cv2.circle(canvas, point, 6, COLOURS[item["label"]], -1, cv2.LINE_AA)
        cv2.putText(canvas, f"{DISPLAY_NAMES[item['label']]} {estimate['distance_m']:.1f}m",
                    (point[0] + 8, point[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return canvas
