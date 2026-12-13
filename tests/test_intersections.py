"""Тесты пересечений луча с геометрическими примитивами (сфера)."""

import numpy as np
import pytest

from minirt.scene import Sphere


def _sphere(center: tuple[float, float, float] = (0.0, 0.0, 5.0), radius: float = 1.0) -> Sphere:
    return Sphere(
        center=np.array(center, dtype=np.float64),
        radius=radius,
        color=np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )


def test_sphere_hit_from_outside() -> None:
    """Луч снаружи попадает в ближнюю стенку: t = 4."""
    sphere = _sphere()
    origins = np.array([[0.0, 0.0, 0.0]])
    dirs = np.array([[0.0, 0.0, 1.0]])
    t = sphere.intersect(origins, dirs)
    np.testing.assert_allclose(t, [4.0], atol=1e-9)


def test_sphere_hit_from_inside() -> None:
    """Камера внутри сферы — виден дальний корень: t = 2."""
    sphere = _sphere()
    origins = np.array([[0.0, 0.0, 4.0]])
    dirs = np.array([[0.0, 0.0, 1.0]])
    t = sphere.intersect(origins, dirs)
    np.testing.assert_allclose(t, [2.0], atol=1e-9)


def test_sphere_miss() -> None:
    """Луч проходит мимо — np.inf."""
    sphere = _sphere()
    origins = np.array([[2.0, 0.0, 0.0]])
    dirs = np.array([[0.0, 0.0, 1.0]])
    t = sphere.intersect(origins, dirs)
    assert np.isinf(t[0])


def test_sphere_behind() -> None:
    """Сфера позади камеры — np.inf."""
    sphere = _sphere(center=(0.0, 0.0, -5.0))
    origins = np.array([[0.0, 0.0, 0.0]])
    dirs = np.array([[0.0, 0.0, 1.0]])
    t = sphere.intersect(origins, dirs)
    assert np.isinf(t[0])


def test_sphere_tangent() -> None:
    """Касательный луч — двойной корень t = 5."""
    sphere = _sphere()
    origins = np.array([[1.0, 0.0, 0.0]])
    dirs = np.array([[0.0, 0.0, 1.0]])
    t = sphere.intersect(origins, dirs)
    np.testing.assert_allclose(t, [5.0], atol=1e-6)


def test_sphere_normal_points_outward() -> None:
    """Нормаль в точке (0, 1, 5) сферы с центром (0, 0, 5) — (0, 1, 0)."""
    sphere = _sphere()
    points = np.array([[0.0, 1.0, 5.0]])
    normals = sphere.get_normal(points)
    np.testing.assert_allclose(normals, [[0.0, 1.0, 0.0]], atol=1e-12)


def test_sphere_normal_is_unit_length() -> None:
    """Все нормали сферы имеют длину 1."""
    sphere = _sphere()
    points = np.array(
        [
            [0.0, 1.0, 5.0],
            [1.0, 0.0, 5.0],
            [0.0, 0.0, 6.0],
        ]
    )
    normals = sphere.get_normal(points)
    lengths = np.linalg.norm(normals, axis=1)
    np.testing.assert_allclose(lengths, [1.0, 1.0, 1.0], atol=1e-12)


def test_sphere_multiple_rays_batch() -> None:
    """Пакет из трёх лучей: попадание, промах, попадание."""
    sphere = _sphere()
    origins = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    dirs = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ]
    )
    t = sphere.intersect(origins, dirs)
    assert t[0] == pytest.approx(4.0, abs=1e-9)
    assert np.isinf(t[1])
    assert t[2] == pytest.approx(4.0, abs=1e-9)