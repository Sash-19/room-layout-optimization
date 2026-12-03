import numpy as np
import pytest

from src.geometry.floor_plane import (
    calibrate_inverse_depth,
    fallback_floor_mask,
    fit_floor_plane,
    floor_points_from_mask,
)
from src.geometry.room_boundary import detect_partial_view
from tests.synthetic_geometry import (
    CAMERA_HEIGHT,
    HEIGHT,
    WIDTH,
    make_camera,
    make_depth,
    make_floor_mask,
)


@pytest.fixture
def fitted_plane():
    camera = make_camera()
    depth = make_depth(camera)
    mask = make_floor_mask()
    plane = fit_floor_plane(
        depth,
        camera,
        floor_mask=mask,
        stride=2,
        threshold=0.005,
        iterations=200,
        max_points=5000,
        seed=0,
    )
    return camera, depth, mask, plane


def test_plane_fit_recovers_known_floor(fitted_plane):
    camera, depth, mask, plane = fitted_plane
    np.testing.assert_allclose(plane.normal, [0, -1, 0], atol=0.02)
    assert plane.camera_height == pytest.approx(CAMERA_HEIGHT, abs=0.02)
    assert plane.inlier_ratio > 0.9
    assert plane.distance(np.array([[0, CAMERA_HEIGHT, 3.0]]))[0] == pytest.approx(0.0, abs=1e-6)


def test_ray_plane_intersection(fitted_plane):
    camera, _, _, plane = fitted_plane
    rays = camera.pixel_rays([[320, 400], [320, 240], [320, 100]])
    points, valid = plane.intersect_rays(rays)
    assert valid.tolist() == [True, False, False]
    assert points[0][1] == pytest.approx(CAMERA_HEIGHT, abs=1e-4)


def test_plane_scaling_and_floor_point_extraction(fitted_plane):
    camera, depth, mask, plane = fitted_plane
    scaled = plane.scale(2.0)
    assert scaled.camera_height == pytest.approx(2 * CAMERA_HEIGHT)
    assert scaled.offset == pytest.approx(2 * plane.offset)

    points = floor_points_from_mask(camera, plane, depth, mask, stride=4, max_points=2000)
    assert len(points) > 100
    assert np.allclose(points[:, 1], CAMERA_HEIGHT, atol=1e-4)
    assert np.isfinite(points).all()


def test_plane_fit_requires_valid_pixels():
    camera = make_camera()
    depth = np.zeros((camera.height, camera.width), dtype=np.float32)
    with pytest.raises(ValueError):
        fit_floor_plane(depth, camera)


def test_calibrate_inverse_depth_recovers_floor():
    camera = make_camera()
    depth = make_depth(camera)
    inverse = np.zeros_like(depth)
    positive = depth > 0
    inverse[positive] = 1.0 / depth[positive]

    calibrated, params = calibrate_inverse_depth(inverse, camera, floor_mask=make_floor_mask())
    assert params["method"] == "affine-inverse"
    assert params["relative_residual"] < 0.02

    plane = fit_floor_plane(calibrated, camera, floor_mask=make_floor_mask(), threshold=0.02, iterations=200)
    assert plane.camera_height == pytest.approx(1.0, abs=0.05)
    np.testing.assert_allclose(plane.normal, [0, -1, 0], atol=0.05)

    reciprocal, fallback = calibrate_inverse_depth(inverse, camera)
    assert fallback["method"] == "reciprocal"
    np.testing.assert_allclose(reciprocal[positive], depth[positive], rtol=1e-6)


def _tilted_plane_depth(camera, tilt_deg: float, height: float = 1.5) -> np.ndarray:
    """Depth of a plane whose normal is `tilt_deg` away from straight up.

    The normal is (0, -cos t, -sin t) with offset `height`, so it points "up" and the
    plane lies below the camera: it passes the sign checks and only the tilt gives it away.
    """
    t = np.radians(tilt_deg)
    normal = np.array([0.0, -np.cos(t), -np.sin(t)])
    depth = np.zeros((camera.height, camera.width), dtype=np.float32)
    for v in range(camera.height):
        ray = np.array([0.0, (v - camera.cy) / camera.fy, 1.0])
        denominator = float(normal @ ray)
        if denominator < -1e-6:
            depth[v, :] = -height / denominator
    return depth


def test_plane_tilt_of_level_floor_is_near_zero(fitted_plane):
    _, _, _, plane = fitted_plane
    assert plane.tilt_deg == pytest.approx(0.0, abs=2.0)
    assert plane.to_dict()["tilt_deg"] == pytest.approx(plane.tilt_deg, abs=0.01)


def test_plane_fit_rejects_a_steep_wall_like_plane():
    camera = make_camera()
    steep = _tilted_plane_depth(camera, tilt_deg=75.0)
    with pytest.raises(ValueError, match="tilted"):
        fit_floor_plane(steep, camera, stride=4, threshold=0.01, iterations=200)


def test_plane_tilt_check_is_configurable():
    camera = make_camera()
    steep = _tilted_plane_depth(camera, tilt_deg=75.0)
    plane = fit_floor_plane(steep, camera, stride=4, threshold=0.01, iterations=200, max_tilt_deg=None)
    assert plane.tilt_deg == pytest.approx(75.0, abs=2.0)
    relaxed = fit_floor_plane(steep, camera, stride=4, threshold=0.01, iterations=200, max_tilt_deg=80.0)
    assert relaxed.tilt_deg == pytest.approx(75.0, abs=2.0)


def test_plane_fit_accepts_a_moderately_tilted_floor():
    camera = make_camera()
    pitched = _tilted_plane_depth(camera, tilt_deg=30.0)
    plane = fit_floor_plane(pitched, camera, stride=4, threshold=0.01, iterations=200)
    assert plane.tilt_deg == pytest.approx(30.0, abs=2.0)
    assert plane.camera_height == pytest.approx(1.5, abs=0.05)

def test_fallback_floor_mask_keeps_a_large_floor_mask():
    mask = make_floor_mask()
    chosen, quality = fallback_floor_mask(mask, None, shape=(HEIGHT, WIDTH))
    assert quality == "full"
    assert chosen is mask


def test_fallback_floor_mask_uses_lower_region_and_removes_walls():
    import numpy as np

    floor = np.zeros((HEIGHT, WIDTH), dtype=bool)
    floor[300:305, 300:305] = True
    wall = np.zeros((HEIGHT, WIDTH), dtype=bool)
    wall[400:, :200] = True
    chosen, quality = fallback_floor_mask(floor, wall, shape=(HEIGHT, WIDTH))
    assert quality == "fallback"
    assert chosen is not None
    assert chosen[300:, 400:].all()
    assert not chosen[400:, :200].any()


def test_fallback_floor_mask_reports_all_when_nothing_is_usable():
    import numpy as np

    wall = np.ones((HEIGHT, WIDTH), dtype=bool)
    chosen, quality = fallback_floor_mask(None, wall, shape=(HEIGHT, WIDTH))
    assert chosen is None
    assert quality == "all"

def test_detect_partial_view_ignores_a_centered_floor():
    result = detect_partial_view(make_floor_mask())
    assert result["available"] is True
    assert result["partial"] is False


def test_detect_partial_view_flags_floor_touching_a_side_edge():
    result = detect_partial_view(make_floor_mask(rect=(0, 300, 320, 460)))
    assert result["partial"] is True
    assert result["left_edge_fraction"] > 0
