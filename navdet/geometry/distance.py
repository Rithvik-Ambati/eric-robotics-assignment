"""Monocular distance from two geometric cues fused by their uncertainty.

Ground-contact cue
    The bottom of a box touching the road lies on the ground plane, so its ray
    can be intersected with that plane. For a level camera
    ``Z = fy * h / (v_bottom - v_horizon)``. A pixel error grows as ``Z**2``.

Known-size cue
    An object of physical height ``H`` covering ``h_px`` pixels sits at
    ``Z = fy * H / h_px``. Its relative error combines the spread of ``H``
    across real objects with the relative box-height error.

The two are combined by inverse-variance weighting. When they disagree by more
than their uncertainties explain, the variance is inflated (Birge ratio) and
the estimate is flagged.

All distances are horizontal ranges from the camera to the object, in metres.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from .camera import PinholeCamera


@dataclass(frozen=True)
class ClassPrior:
    height_m: float
    height_sigma_m: float
    ground_contact: bool = True


@dataclass
class Cue:
    distance_m: float
    sigma_m: float


@dataclass
class DistanceEstimate:
    distance_m: float | None
    sigma_m: float | None
    interval_m: float | None  # half-width of the reported interval
    lateral_m: float | None  # +right / -left of the camera
    forward_m: float | None
    method: str  # "fused", "ground", "size" or "none"
    flags: list[str] = field(default_factory=list)
    cues: dict[str, Cue] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DistanceEstimator:
    priors: dict[str, ClassPrior]
    pitch_sigma_rad: float = math.radians(0.8)
    height_sigma_m: float = 0.08
    box_edge_sigma_frac: float = 0.04
    box_edge_sigma_min_px: float = 1.5
    disagreement_chi2: float = 4.0
    interval_scale: float = 1.645
    edge_margin_px: float = 2.0

    @classmethod
    def from_config(cls, cfg: dict) -> "DistanceEstimator":
        """Create an estimator from the ``distance`` section of the config."""
        priors = {name: ClassPrior(**spec) for name, spec in cfg["priors"].items()}
        return cls(
            priors=priors,
            pitch_sigma_rad=math.radians(cfg["pitch_sigma_deg"]),
            height_sigma_m=cfg["height_sigma_m"],
            box_edge_sigma_frac=cfg["box_edge_sigma_frac"],
            box_edge_sigma_min_px=cfg["box_edge_sigma_min_px"],
            disagreement_chi2=cfg["disagreement_chi2"],
            interval_scale=cfg["interval_scale"],
        )

    def _edge_sigma(self, box_height_px: float) -> float:
        return max(self.box_edge_sigma_min_px, self.box_edge_sigma_frac * box_height_px)

    def ground_cue(self, box, camera: PinholeCamera) -> Cue | None:
        x1, y1, x2, y2 = box
        point = camera.ground_point((x1 + x2) / 2.0, y2)
        if point is None or y2 - camera.horizon_row < 1.0:
            return None
        X, Z = point
        distance = math.hypot(X, Z)
        # Z = f*h / dv  =>  dZ/dv = -Z^2 / (f*h)
        sensitivity = Z * Z / (camera.fy * camera.height_m)
        row_sigma = math.hypot(
            self._edge_sigma(y2 - y1), camera.fy * math.tan(self.pitch_sigma_rad)
        )
        sigma_z = math.hypot(sensitivity * row_sigma, Z * self.height_sigma_m / camera.height_m)
        return Cue(distance, sigma_z * distance / Z)

    def size_cue(
        self, box, camera: PinholeCamera, prior: ClassPrior, size_px: float, focal: float
    ) -> Cue | None:
        if size_px < 2.0:
            return None
        x1, y1, x2, y2 = box
        depth = focal * prior.height_m / size_px  # along the optical axis
        lateral = ((x1 + x2) / 2.0 - camera.cx) / camera.fx
        distance = depth * math.sqrt(1.0 + lateral * lateral)
        relative = math.hypot(
            prior.height_sigma_m / prior.height_m,
            math.sqrt(2.0) * self._edge_sigma(size_px) / size_px,
        )
        return Cue(distance, distance * relative)

    def estimate(
        self, label: str, box, camera: PinholeCamera, image_size: tuple[int, int]
    ) -> DistanceEstimate:
        """Estimate the range of one detection.

        Args:
            label: class name with an entry in ``priors``.
            box: ``(x1, y1, x2, y2)`` in pixels.
            camera: calibration matching the image.
            image_size: ``(width, height)`` used to detect truncated boxes.
        """
        prior = self.priors[label]
        width, height = image_size
        x1, y1, x2, y2 = (float(v) for v in box)
        margin = self.edge_margin_px
        cut_top, cut_bottom = y1 <= margin, y2 >= height - 1 - margin
        cut_left, cut_right = x1 <= margin, x2 >= width - 1 - margin

        flags: list[str] = []
        cues: dict[str, Cue] = {}

        if prior.ground_contact:
            if cut_bottom:
                flags.append("bottom_truncated")
            else:
                cue = self.ground_cue((x1, y1, x2, y2), camera)
                if cue is None:
                    flags.append("above_horizon")
                else:
                    cues["ground"] = cue

        size_cue = None
        if not (cut_top or cut_bottom):
            size_cue = self.size_cue((x1, y1, x2, y2), camera, prior, y2 - y1, camera.fy)
        elif label == "stop_sign" and not (cut_left or cut_right):
            # A stop sign is as wide as it is tall, so width substitutes.
            size_cue = self.size_cue((x1, y1, x2, y2), camera, prior, x2 - x1, camera.fx)
            flags.append("used_width")
        else:
            flags.append("height_truncated")
        if size_cue is not None:
            cues["size"] = size_cue

        if not cues:
            if cut_bottom:
                # Both cues are gone only when the object is cut by the frame,
                # which for a ground object means it is very close.
                flags.append("too_close_or_cut")
            return DistanceEstimate(None, None, None, None, None, "none", flags, cues)

        weights = {name: 1.0 / c.sigma_m**2 for name, c in cues.items()}
        total = sum(weights.values())
        distance = sum(weights[n] * c.distance_m for n, c in cues.items()) / total
        variance = 1.0 / total

        if len(cues) > 1:
            chi2 = sum(
                weights[n] * (c.distance_m - distance) ** 2 for n, c in cues.items()
            ) / (len(cues) - 1)
            if chi2 > self.disagreement_chi2:
                flags.append("cues_disagree")
            variance *= max(1.0, chi2)
            method = "fused"
        else:
            method = next(iter(cues))

        sigma = math.sqrt(variance)
        # Place the object on the bird's-eye plane along the viewing azimuth.
        ray = camera.ray((x1 + x2) / 2.0, y2)
        azimuth = math.atan2(ray[0], ray[2])
        return DistanceEstimate(
            distance_m=distance,
            sigma_m=sigma,
            interval_m=self.interval_scale * sigma,
            lateral_m=distance * math.sin(azimuth),
            forward_m=distance * math.cos(azimuth),
            method=method,
            flags=flags,
            cues=cues,
        )
