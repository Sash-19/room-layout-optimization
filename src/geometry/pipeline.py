from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..floorplan.representation import FloorPlan, Room
from ..perception.pipeline import PerceptionResult
from ..utils import load_image
from .camera import CameraIntrinsics
from .floor_plane import (
    calibrate_inverse_depth,
    fallback_floor_mask,
    fit_floor_plane,
    floor_points_from_mask,
)
from .lift import lift_detections, lift_openings
from .room_boundary import (
    FloorFrame,
    detect_partial_view,
    estimate_room_boundary,
    expand_room_to_contain,
)
from .scale import estimate_scale


class GeometryPipeline:
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}

    @classmethod
    def from_config(cls, config: dict[str, Any] | None = None) -> GeometryPipeline:
        return cls(config)

    def _camera(self, image: Image.Image) -> CameraIntrinsics:
        config = self.config.get("camera", {})
        width, height = image.size
        fx = config.get("fx")
        fy = config.get("fy")
        if fx is not None and fy is not None:
            return CameraIntrinsics(
                fx=float(fx),
                fy=float(fy),
                cx=float(config.get("cx", width / 2.0)),
                cy=float(config.get("cy", height / 2.0)),
                width=width,
                height=height,
                source="config",
            )
        return CameraIntrinsics.from_image(
            image,
            fov_deg=float(config.get("fov_deg", 65.0)),
            sensor_width_mm=float(config.get("sensor_width_mm", 36.0)),
        )

    def run(
        self,
        image: str | Path | Image.Image,
        perception: PerceptionResult,
        room_width_m: float | None = None,
        room_depth_m: float | None = None,
        scale_mode: str | None = None,
    ) -> FloorPlan:
        if not isinstance(image, Image.Image):
            image = load_image(image)
        if image.size != perception.image_size:
            raise ValueError(f"image size {image.size} does not match perception size {perception.image_size}")
        if perception.depth is None:
            raise ValueError("geometry requires a depth map; enable depth in the perception stage")

        depth = perception.depth
        if depth.depth.shape != (image.size[1], image.size[0]):
            raise ValueError("depth map shape does not match the image size")

        warnings: list[str] = []
        timings: dict[str, float] = {}
        camera = self._camera(image)
        floor_config = self.config.get("floor", {})
        scale_config = dict(self.config.get("scale", {}))
        lift_config = self.config.get("lift", {})
        room_config = self.config.get("room", {})

        raw_floor_mask = perception.structures.floor if perception.structures is not None else None
        raw_wall_mask = perception.structures.wall if perception.structures is not None else None
        minimum = float(floor_config.get("min_floor_fraction", 0.02))
        floor_mask, floor_mask_quality = fallback_floor_mask(
            raw_floor_mask,
            raw_wall_mask,
            shape=(image.size[1], image.size[0]),
            min_fraction=minimum,
            lower_fraction=float(floor_config.get("fallback_lower_fraction", 0.55)),
        )
        raw_fraction = float(raw_floor_mask.mean()) if raw_floor_mask is not None else 0.0
        if floor_mask_quality == "fallback":
            if raw_floor_mask is None:
                warnings.append(
                    "no floor mask available; fitting the plane on the lower-image fallback region"
                )
            else:
                warnings.append(
                    f"floor mask coverage {raw_fraction:.4f} below minimum {minimum:.4f}; "
                    "fitting the plane on the lower-image fallback region"
                )
        elif floor_mask_quality == "all":
            warnings.append("no usable floor mask; fitting floor plane on all depth pixels")
        partial_view = detect_partial_view(raw_floor_mask)
        if partial_view.get("partial"):
            warnings.append(
                "visible floor reaches the left/right image edge; the room extends beyond the photo"
            )

        start = time.perf_counter()
        depth_array = depth.depth
        calibration = None
        max_tilt = floor_config.get("max_tilt_deg", 60.0)
        fit_options = {
            "floor_mask": floor_mask,
            "stride": int(floor_config.get("sample_stride", 4)),
            "max_points": int(floor_config.get("max_points", 20000)),
            "threshold": float(floor_config.get("inlier_threshold", 0.03)),
            "iterations": int(floor_config.get("ransac_iterations", 300)),
            "seed": int(floor_config.get("seed", 0)),
            "max_tilt_deg": None if max_tilt is None else float(max_tilt),
        }
        try:
            plane = fit_floor_plane(depth_array, camera, **fit_options)
        except ValueError as error:
            if depth.metric:
                raise
            calibrated, calibration = calibrate_inverse_depth(
                depth_array,
                camera,
                floor_mask=floor_mask,
                stride=int(floor_config.get("sample_stride", 2)),
                max_points=int(floor_config.get("max_points", 20000)),
                seed=int(floor_config.get("seed", 0)),
            )
            try:
                plane = fit_floor_plane(calibrated, camera, **fit_options)
            except ValueError:
                if calibration.get("method") != "affine-inverse":
                    raise error
                calibrated, calibration = calibrate_inverse_depth(depth_array, camera)
                try:
                    plane = fit_floor_plane(calibrated, camera, **fit_options)
                except ValueError:
                    raise error
            depth_array = calibrated
            detail = "calibrated it against the floor plane" if calibration["method"] == "affine-inverse" else "inverted it"
            warnings.append(f"relative depth is inverse-depth (larger values closer); {detail} for floor-plane fitting")
        timings["floor_plane_s"] = time.perf_counter() - start
        frame = FloorFrame.from_plane(plane)

        start = time.perf_counter()
        boundary_mask = floor_mask
        if boundary_mask is None:
            rows = np.arange(camera.height)[:, None] >= int(0.55 * camera.height)
            boundary_mask = np.broadcast_to(rows, (camera.height, camera.width)).copy()
            warnings.append("room boundary uses the lower image region because no floor mask was available")
        floor_points = floor_points_from_mask(
            camera,
            plane,
            depth_array,
            floor_mask=boundary_mask,
            stride=int(floor_config.get("sample_stride", 4)),
            max_points=int(floor_config.get("max_points", 20000)),
        )
        if len(floor_points) < 3:
            raise ValueError("not enough floor points after ray-plane intersection")
        timings["floor_points_s"] = time.perf_counter() - start

        if room_width_m is not None:
            scale_config["room_width_m"] = room_width_m
        if room_depth_m is not None:
            scale_config["room_depth_m"] = room_depth_m
        if scale_mode is not None:
            scale_config["mode"] = scale_mode

        start = time.perf_counter()
        scale = estimate_scale(
            camera,
            plane,
            frame,
            floor_points,
            perception.detections,
            depth_metric=depth.metric,
            config=scale_config,
        )
        timings["scale_s"] = time.perf_counter() - start
        warnings.extend(scale.warnings)

        scaled_plane = plane.scale(scale.scale)
        scaled_frame = FloorFrame.from_plane(scaled_plane)
        scaled_points = floor_points * scale.scale

        camera_height = float(scaled_plane.camera_height)
        height_range = scale_config.get("camera_height_range_m", [0.8, 2.5])
        height_range = [float(height_range[0]), float(height_range[1])]
        camera_height_plausible = height_range[0] <= camera_height <= height_range[1]
        if not camera_height_plausible:
            warnings.append(
                f"camera height {camera_height:.2f} is outside the plausible range "
                f"{height_range[0]:.2f}-{height_range[1]:.2f}; the scale reference is unreliable"
            )

        start = time.perf_counter()
        room_estimate = estimate_room_boundary(
            scaled_points,
            scaled_frame,
            percentile=float(room_config.get("boundary_percentile", 2.0)),
            width_m=scale_config.get("room_width_m"),
            depth_m=scale_config.get("room_depth_m"),
            min_size_m=float(room_config.get("min_size_m", 1.5)),
            max_size_m=float(room_config.get("max_size_m", 30.0)),
        )
        timings["room_boundary_s"] = time.perf_counter() - start

        start = time.perf_counter()
        furniture = lift_detections(perception.detections, camera, scaled_plane, scaled_frame, lift_config)
        if scale.mode != "user" and bool(room_config.get("ensure_contains_furniture", True)):
            room_estimate, expansion_warnings = expand_room_to_contain(
                room_estimate,
                [item.footprint for item in furniture],
                margin_m=float(room_config.get("containment_margin_m", 0.05)),
                max_ratio=float(room_config.get("containment_max_ratio", 1.75)),
                max_size_m=float(room_config.get("max_size_m", 30.0)),
            )
            warnings.extend(expansion_warnings)
        openings = lift_openings(perception.detections, camera, scaled_plane, scaled_frame, room_estimate)
        room = Room(polygon=room_estimate.polygon, openings=openings, furniture=furniture)
        outside = [item for item in furniture if not room_estimate.polygon.buffer(1e-6).covers(item.footprint)]
        if outside:
            warnings.append(
                f"{len(outside)} furniture footprint(s) fall outside the estimated room; "
                "a single photo may not show the whole room, so verify the room dimensions/scale"
            )
        furniture_area = sum(item.area for item in furniture)
        outside_area = sum(float(item.footprint.difference(room_estimate.polygon).area) for item in furniture)
        room_fit = {
            "contains_furniture": not outside,
            "furniture_area_m2": round(furniture_area, 4),
            "room_area_m2": round(float(room_estimate.polygon.area), 4),
            "outside_furniture_area_m2": round(outside_area, 4),
            "oversubscribed": furniture_area > float(room_estimate.polygon.area),
        }
        timings["lift_s"] = time.perf_counter() - start

        movable = sum(1 for item in perception.detections if item.cls_name in {"bed", "desk", "chair", "couch", "table", "cabinet"})
        if movable > len(furniture):
            warnings.append(f"{movable - len(furniture)} movable detections could not be lifted onto the floor")

        reliability_reasons: list[str] = []
        if not camera_height_plausible:
            reliability_reasons.append("implausible camera height")
        if outside:
            reliability_reasons.append("furniture outside the estimated room")
        if scale.mode == "unscaled":
            reliability_reasons.append("floor plan is not metric")
        if floor_mask_quality == "fallback":
            reliability_reasons.append("no usable floor mask; plane fitted on fallback region")
        elif floor_mask_quality == "all":
            reliability_reasons.append("no usable floor mask; plane fitted on all depth pixels")
        if partial_view.get("partial"):
            reliability_reasons.append("room extends beyond the photo (partial view)")
        geometry_reliable = not reliability_reasons

        metadata = {
            "warnings": warnings,
            "depth": depth.to_dict(),
            "plane": scaled_plane.to_dict(),
            "scale": scale.to_dict(),
            "room_estimate": room_estimate.to_dict(),
            "room_fit": room_fit,
            "floor_mask": {
                "quality": floor_mask_quality,
                "raw_coverage": round(raw_fraction, 4),
                "partial_view": partial_view,
            },
            "camera_height_plausible": camera_height_plausible,
            "geometry_reliable": geometry_reliable,
            "reliability_reasons": reliability_reasons,
            "timings": {key: round(value, 4) for key, value in timings.items()},
        }
        if calibration is not None:
            metadata["depth_calibration"] = calibration
        return FloorPlan(
            room=room,
            scale=float(scale.scale),
            scale_mode=scale.mode,
            camera_height=float(scaled_plane.camera_height),
            camera=camera.to_dict(),
            metadata=metadata,
        )
