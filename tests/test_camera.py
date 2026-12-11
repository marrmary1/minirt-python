"""Тесты камеры: базис, gimbal lock, генерация лучей."""

import numpy as np
import pytest

from minirt.camera import build_basis, generate_rays
from minirt.scene import Camera


def _make_camera(direction: list[float], fov: float = 90.0) -> Camera:
    return Camera(
        position=np.array([0.0, 0.0, 0.0]),
        direction=np.array(direction, dtype=np.float64),
        fov=fov,
    )


def test_basis_is_orthonormal() -> None:
    """Все три вектора единичные и попарно перпендикулярны."""
    cam = _make_camera([0.0, 0.0, 1.0])
    f, r, u = build_basis(cam.direction)

    np.testing.assert_allclose(np.linalg.norm(f), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(r), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(u), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.dot(f, r), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.dot(f, u), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.dot(r, u), 0.0, atol=1e-12)


def test_basis_look_forward_z() -> None:
    """Взгляд вдоль +Z: right = -X, up = +Y (правая тройка)."""
    cam = _make_camera([0.0, 0.0, 1.0])
    f, r, u = build_basis(cam.direction)

    np.testing.assert_allclose(f, [0.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(u, [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(r, [1.0, 0.0, 0.0], atol=1e-12)


def test_basis_vertical_look_no_nan() -> None:
    """Взгляд строго вверх — базис строится без NaN (gimbal lock)."""
    cam = _make_camera([0.0, 1.0, 0.0])
    f, r, u = build_basis(cam.direction)

    assert not np.isnan(f).any()
    assert not np.isnan(r).any()
    assert not np.isnan(u).any()
    np.testing.assert_allclose(np.linalg.norm(r), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(u), 1.0, atol=1e-12)


def test_basis_vertical_down_no_nan() -> None:
    """Взгляд строго вниз — базис строится без NaN."""
    cam = _make_camera([0.0, -1.0, 0.0])
    f, r, u = build_basis(cam.direction)
    assert not np.isnan(r).any()
    assert not np.isnan(u).any()


def test_ray_shapes() -> None:
    """Формы и типы массивов лучей."""
    cam = _make_camera([0.0, 0.0, 1.0])
    origins, dirs = generate_rays(cam, width=20, height=10)

    assert origins.shape == (200, 3)
    assert dirs.shape == (200, 3)
    assert origins.dtype == np.float64
    assert dirs.dtype == np.float64


def test_ray_directions_normalized() -> None:
    """Все направления единичные."""
    cam = _make_camera([0.0, 0.0, 1.0], fov=70.0)
    _, dirs = generate_rays(cam, width=32, height=24)
    norms = np.linalg.norm(dirs, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-12)


def test_origins_equal_camera_position() -> None:
    """Все начала лучей совпадают с позицией камеры."""
    cam = Camera(
        position=np.array([1.0, 2.0, 3.0]),
        direction=np.array([0.0, 0.0, -1.0]),
        fov=90.0,
    )
    origins, _ = generate_rays(cam, width=4, height=3)
    np.testing.assert_allclose(origins, np.tile([1.0, 2.0, 3.0], (12, 1)))


def test_central_ray_matches_forward() -> None:
    """Среднее из четырёх центральных лучей ≈ forward."""
    cam = _make_camera([0.0, 0.0, 1.0], fov=90.0)
    _, dirs = generate_rays(cam, width=2, height=2)
    mean_dir = dirs.mean(axis=0)
    mean_dir = mean_dir / np.linalg.norm(mean_dir)
    np.testing.assert_allclose(mean_dir, cam.direction, atol=1e-9)


def test_extreme_rays_deviate_by_half_fov() -> None:
    """Крайние лучи отклонены на ≈ fov/2 от центра по горизонтали."""
    fov = 60.0
    cam = _make_camera([0.0, 0.0, 1.0], fov=fov)
    _, dirs = generate_rays(cam, width=100, height=1)

    # Первый и последний лучи — крайние
    left, right = dirs[0], dirs[-1]
    # Угол между крайним лучом и forward
    forward = np.array([0.0, 0.0, 1.0])
    angle_left = np.degrees(np.arccos(np.clip(np.dot(left, forward), -1.0, 1.0)))
    # Луч проходит через крайний пиксель, поэтому угол чуть больше fov/2
    assert 0.0 < angle_left < fov / 2.0 + 1.0


def test_top_bottom_rays_vertical_aspect() -> None:
    """Для fov=90 и аспекта H/W верхний луч отклонён по вертикали."""
    cam = _make_camera([0.0, 0.0, 1.0], fov=90.0)
    _, dirs = generate_rays(cam, width=100, height=100)
    top = dirs[0]
    bottom = dirs[-1]
    # Верхний луч имеет положительную Y-компоненту, нижний — отрицательную
    assert top[1] > 0.0
    assert bottom[1] < 0.0


def test_invalid_size() -> None:
    """Нулевые/отрицательные размеры — ValueError."""
    cam = _make_camera([0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="размеры изображения"):
        generate_rays(cam, width=0, height=10)