"""Тесты пересечений луча с геометрическими примитивами (сфера)."""

import numpy as np
import pytest

from minirt.scene import Sphere, Plane, Cylinder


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

    # ---------- Плоскость ----------


def _plane(
        point: tuple[float, float, float] = (0.0, -1.0, 0.0),
        normal: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> Plane:
    return Plane(
        point=np.array(point, dtype=np.float64),
        normal=np.array(normal, dtype=np.float64),
        color=np.array([0.5, 0.5, 0.5], dtype=np.float64),
    )


def test_plane_hit() -> None:
    """Луч сверху вниз на плоскость y=-1: t=1."""
    plane = _plane()
    origins = np.array([[0.0, 0.0, 0.0]])
    dirs = np.array([[0.0, -1.0, 0.0]])
    t = plane.intersect(origins, dirs)
    np.testing.assert_allclose(t, [1.0], atol=1e-9)


def test_plane_parallel_ray() -> None:
    """Луч параллелен плоскости: np.inf."""
    plane = _plane()
    origins = np.array([[0.0, 0.0, 0.0]])
    dirs = np.array([[0.0, 0.0, 1.0]])
    t = plane.intersect(origins, dirs)
    assert np.isinf(t[0])


def test_plane_behind() -> None:
    """Плоскость y=1, луч летит вниз — плоскость позади: np.inf."""
    plane = _plane(point=(0.0, 1.0, 0.0))
    origins = np.array([[0.0, 0.0, 0.0]])
    dirs = np.array([[0.0, -1.0, 0.0]])
    t = plane.intersect(origins, dirs)
    assert np.isinf(t[0])


def test_plane_normal_constant() -> None:
    """Нормаль плоскости одинакова во всех точках."""
    plane = _plane(normal=(0.0, 1.0, 0.0))
    points = np.array(
        [[1.0, -1.0, 0.0], [0.0, -1.0, 0.0], [5.0, -1.0, 0.0]]
    )
    normals = plane.get_normal(points)
    np.testing.assert_allclose(normals, np.tile([0.0, 1.0, 0.0], (3, 1)))

    # ---------- Цилиндр ----------


def _cylinder(
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
        radius: float = 1.0,
        height: float = 2.0,
) -> Cylinder:
    return Cylinder(
        center=np.array(center, dtype=np.float64),
        axis=np.array(axis, dtype=np.float64),
        radius=radius,
        height=height,
        color=np.array([0.2, 0.4, 0.9], dtype=np.float64),
    )


def test_cylinder_side_hit() -> None:
    """Попадание в бок: t=1."""
    cyl = _cylinder()
    origins = np.array([[2.0, 0.0, 0.0]])
    dirs = np.array([[-1.0, 0.0, 0.0]])
    t = cyl.intersect(origins, dirs)
    np.testing.assert_allclose(t, [1.0], atol=1e-9)


def test_cylinder_side_miss_above_cap() -> None:
    """Луч сбоку, но выше высоты: промах."""
    cyl = _cylinder()
    origins = np.array([[2.0, 2.0, 0.0]])
    dirs = np.array([[-1.0, 0.0, 0.0]])
    t = cyl.intersect(origins, dirs)
    assert np.isinf(t[0])


def test_cylinder_cap_hit_top() -> None:
    """Попадание в верхнюю крышку: t=1."""
    cyl = _cylinder()
    origins = np.array([[0.0, 2.0, 0.0]])
    dirs = np.array([[0.0, -1.0, 0.0]])
    t = cyl.intersect(origins, dirs)
    np.testing.assert_allclose(t, [1.0], atol=1e-9)


def test_cylinder_cap_hit_bottom_from_inside() -> None:
    """Изнутри цилиндра вниз — попадание в нижнюю крышку: t=1."""
    cyl = _cylinder()
    origins = np.array([[0.0, 0.0, 0.0]])
    dirs = np.array([[0.0, -1.0, 0.0]])
    t = cyl.intersect(origins, dirs)
    np.testing.assert_allclose(t, [1.0], atol=1e-9)


def test_cylinder_parallel_to_axis_outside() -> None:
    """Параллельно оси снаружи радиуса: промах."""
    cyl = _cylinder()
    origins = np.array([[2.0, 2.0, 0.0]])
    dirs = np.array([[0.0, -1.0, 0.0]])
    t = cyl.intersect(origins, dirs)
    assert np.isinf(t[0])


def test_cylinder_parallel_to_axis_inside() -> None:
    """Параллельно оси внутри радиуса: попадание в верхнюю крышку."""
    cyl = _cylinder()
    origins = np.array([[0.5, 2.0, 0.0]])
    dirs = np.array([[0.0, -1.0, 0.0]])
    t = cyl.intersect(origins, dirs)
    np.testing.assert_allclose(t, [1.0], atol=1e-9)


def test_cylinder_side_normal() -> None:
    """Нормаль бока в (1, 0, 0) — (1, 0, 0)."""
    cyl = _cylinder()
    points = np.array([[1.0, 0.0, 0.0]])
    normals = cyl.get_normal(points)
    np.testing.assert_allclose(normals, [[1.0, 0.0, 0.0]], atol=1e-9)


def test_cylinder_cap_normal_top() -> None:
    """Нормаль верхней крышки — (0, 1, 0)."""
    cyl = _cylinder()
    points = np.array([[0.5, 1.0, 0.5]])
    normals = cyl.get_normal(points)
    np.testing.assert_allclose(normals, [[0.0, 1.0, 0.0]], atol=1e-9)


def test_cylinder_cap_normal_bottom() -> None:
    """Нормаль нижней крышки — (0, -1, 0)."""
    cyl = _cylinder()
    points = np.array([[0.5, -1.0, 0.5]])
    normals = cyl.get_normal(points)
    np.testing.assert_allclose(normals, [[0.0, -1.0, 0.0]], atol=1e-9)