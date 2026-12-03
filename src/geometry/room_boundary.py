from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from shapely.geometry import Polygon, box

from .floor_plane import FloorPlane


@dataclass(slots=True)
class FloorFrame:
    normal: np.ndarray
    u: np.ndarray
    v: np.ndarray
    origin: np.ndarray

    def __post_init__(self) -> None:
        self.normal = np.asarray(self.normal, dtype=np.float64).reshape(3)
        self.u = np.asarray(self.u, dtype=np.float64).reshape(3)
        self.v = np.asarray(self.v, dtype=np.float64).reshape(3)
        self.origin = np.asarray(self.origin, dtype=np.float64).reshape(3)

    @classmethod
    def from_plane(cls, plane: FloorPlane) -> FloorFrame:
        normal = plane.normal / np.linalg.norm(plane.normal)
        candidate = np.array([1.0, 0.0, 0.0])
        u = candidate - float(candidate @ normal) * normal
        if np.linalg.norm(u) <= 1e-9:
            candidate = np.array([0.0, 0.0, 1.0])
            u = candidate - float(candidate @ normal) * normal
        u = u / np.linalg.norm(u)
        v = np.cross(normal, u)
        v = v / np.linalg.norm(v)
        origin = -plane.offset * normal
        return cls(normal, u, v, origin)

    def to_2d(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        relative = points - self.origin
        return np.stack([relative @ self.u, relative @ self.v], axis=1)

    def to_3d(self, coords: np.ndarray) -> np.ndarray:
        coords = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
        return self.origin + coords[:, 0:1] * self.u + coords[:, 1:2] * self.v

    def to_dict(self) -> dict[str, Any]:
        return {
            "normal": [round(float(value), 6) for value in self.normal],
            "u": [round(float(value), 6) for value in self.u],
            "v": [round(float(value), 6) for value in self.v],
            "origin": [round(float(value), 6) for value in self.origin],
        }


@dataclass(slots=True)
class RoomEstimate:
    polygon: Polygon
    frame: FloorFrame
    width: float
    depth: float
    bounds: tuple[float, float, float, float]
    num_points: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "polygon": [[round(x, 4), round(y, 4)] for x, y in self.polygon.exterior.coords],
            "width": round(float(self.width), 4),
            "depth": round(float(self.depth), 4),
            "bounds": [round(float(value), 4) for value in self.bounds],
            "num_points": int(self.num_points),
            "frame": self.frame.to_dict(),
        }


def estimate_room_boundary(
    floor_points: np.ndarray,
    frame: FloorFrame,
    percentile: float = 2.0,
    width_m: float | None = None,
    depth_m: float | None = None,
    min_size_m: float = 1.5,
    max_size_m: float = 30.0,
) -> RoomEstimate:
    points = np.asarray(floor_points, dtype=np.float64).reshape(-1, 3)
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 3:
        raise ValueError("not enough floor points to estimate the room boundary")
    coords = frame.to_2d(points)
    low = float(np.clip(percentile, 0.0, 45.0))
    min_x, min_y = np.percentile(coords, low, axis=0)
    max_x, max_y = np.percentile(coords, 100.0 - low, axis=0)

    if max_x - min_x < min_size_m:
        center = (min_x + max_x) / 2.0
        min_x, max_x = center - min_size_m / 2.0, center + min_size_m / 2.0
    if max_y - min_y < min_size_m:
        center = (min_y + max_y) / 2.0
        min_y, max_y = center - min_size_m / 2.0, center + min_size_m / 2.0

    if width_m is not None:
        if width_m <= 0:
            raise ValueError("width_m must be positive")
        target = float(min(max_size_m, max(min_size_m, width_m)))
        center = (min_x + max_x) / 2.0
        min_x, max_x = center - target / 2.0, center + target / 2.0
    if depth_m is not None:
        if depth_m <= 0:
            raise ValueError("depth_m must be positive")
        target = float(min(max_size_m, max(min_size_m, depth_m)))
        center = (min_y + max_y) / 2.0
        min_y, max_y = center - target / 2.0, center + target / 2.0

    if max_x - min_x > max_size_m:
        center = (min_x + max_x) / 2.0
        min_x, max_x = center - max_size_m / 2.0, center + max_size_m / 2.0
    if max_y - min_y > max_size_m:
        center = (min_y + max_y) / 2.0
        min_y, max_y = center - max_size_m / 2.0, center + max_size_m / 2.0

    polygon = box(min_x, min_y, max_x, max_y)
    return RoomEstimate(
        polygon=polygon,
        frame=frame,
        width=float(max_x - min_x),
        depth=float(max_y - min_y),
        bounds=(float(min_x), float(min_y), float(max_x), float(max_y)),
        num_points=len(points),
    )


def detect_partial_view(
    floor_mask: np.ndarray | None,
    edge_fraction: float = 0.02,
    min_coverage: float = 0.02,
) -> dict[str, Any]:
    """Detect whether the visible floor runs off the left or right image edge.

    If floor pixels touch a side edge, the corresponding wall is outside the photo,
    so the estimated room width is a lower bound rather than a measurement.
    """
    if floor_mask is None:
        return {"available": False, "partial": False}
    floor = np.asarray(floor_mask, dtype=bool)
    if floor.ndim != 2 or floor.size == 0:
        return {"available": False, "partial": False}
    height, width = floor.shape
    band_x = max(1, int(round(float(edge_fraction) * width)))
    band_y = max(1, int(round(float(edge_fraction) * height)))
    left = float(floor[:, :band_x].mean())
    right = float(floor[:, -band_x:].mean())
    bottom = float(floor[-band_y:, :].mean())
    partial = max(left, right) >= float(min_coverage)
    return {
        "available": True,
        "partial": bool(partial),
        "left_edge_fraction": round(left, 4),
        "right_edge_fraction": round(right, 4),
        "bottom_edge_fraction": round(bottom, 4),
    }


def expand_room_to_contain(
    estimate: RoomEstimate,
    footprints,
    margin_m: float = 0.05,
    max_ratio: float = 1.75,
    max_size_m: float = 30.0,
) -> tuple[RoomEstimate, list[str]]:
    """Grow an axis-aligned room rectangle so it contains lifted furniture.

    A single photo often hides part of the floor, so the percentile rectangle can be
    too small to hold the furniture that was actually detected. Expanding to the
    footprint extent is a conservative repair; the expansion is refused when it
    would distort the room beyond ``max_ratio`` or ``max_size_m`` so that a single
    badly lifted item cannot inflate the plan.
    """
    warnings: list[str] = []
    frames = [footprint for footprint in footprints if not footprint.is_empty]
    if not frames:
        return estimate, warnings

    covered = estimate.polygon.buffer(1e-6)
    outside = [footprint for footprint in frames if not covered.covers(footprint)]
    if not outside:
        return estimate, warnings

    min_x, min_y, max_x, max_y = estimate.bounds
    target_min_x = min([min_x, *(footprint.bounds[0] for footprint in outside)])
    target_min_y = min([min_y, *(footprint.bounds[1] for footprint in outside)])
    target_max_x = max([max_x, *(footprint.bounds[2] for footprint in outside)])
    target_max_y = max([max_y, *(footprint.bounds[3] for footprint in outside)])
    margin = max(0.0, float(margin_m))
    target_min_x -= margin
    target_min_y -= margin
    target_max_x += margin
    target_max_y += margin

    new_width = target_max_x - target_min_x
    new_depth = target_max_y - target_min_y
    if new_width <= estimate.width + 1e-9 and new_depth <= estimate.depth + 1e-9:
        return estimate, warnings

    ratio = max(new_width / max(estimate.width, 1e-9), new_depth / max(estimate.depth, 1e-9))
    if ratio > float(max_ratio):
        warnings.append(
            f"room boundary would have to grow {ratio:.2f}x to contain the lifted furniture; "
            "keeping the image-derived rectangle (verify room dimensions)"
        )
        return estimate, warnings

    if new_width > max_size_m or new_depth > max_size_m:
        warnings.append(
            "room boundary expansion exceeded the maximum room size; keeping the image-derived rectangle"
        )
        return estimate, warnings

    polygon = box(target_min_x, target_min_y, target_max_x, target_max_y)
    expanded = RoomEstimate(
        polygon=polygon,
        frame=estimate.frame,
        width=float(new_width),
        depth=float(new_depth),
        bounds=(float(target_min_x), float(target_min_y), float(target_max_x), float(target_max_y)),
        num_points=estimate.num_points,
    )
    warnings.append(
        "room boundary expanded to contain the lifted furniture "
        f"({estimate.width:.2f}x{estimate.depth:.2f} -> {new_width:.2f}x{new_depth:.2f})"
    )
    return expanded, warnings
