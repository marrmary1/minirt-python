"""Камера: построение базиса и генерация лучей через пиксели экрана."""

import numpy as np
from numpy.typing import NDArray

from minirt.scene import Camera, Vec3

Rays = NDArray[np.float64]  # форма (N, 3)


def build_basis(direction: Vec3) -> tuple[Vec3, Vec3, Vec3]:
    """Строит ортонормированный базис (forward, right, up) по направлению взгляда.

    Если взгляд вертикальный (параллелен (0, 1, 0)), вместо мирового «верха»
    берётся ось z, чтобы избежать нулевого векторного произведения.

    Args:
        direction: единичный вектор направления взгляда.

    Returns:
        Кортеж (forward, right, up), каждый — единичный вектор формы (3,).
    """
    forward = direction / np.linalg.norm(direction)

    world_up = np.array([0.0, 1.0, 0.0])
    if abs(float(np.dot(forward, world_up))) > 1.0 - 1e-9:
        # Взгляд вертикально вверх/вниз — gimbal lock
        world_up = np.array([0.0, 0.0, 1.0])

    right = np.cross(world_up, forward)
    right = right / np.linalg.norm(right)

    up = np.cross(forward, right)
    up = up / np.linalg.norm(up)

    return forward, right, up


def generate_rays(camera: Camera, width: int, height: int) -> tuple[Rays, Rays]:
    """Генерирует лучи из камеры через центры всех пикселей экрана.

    Args:
        camera: камера сцены.
        width: ширина изображения в пикселях (> 0).
        height: высота изображения в пикселях (> 0).

    Returns:
        Кортеж (origins, directions):
        - origins: массив формы (N, 3), все строки равны позиции камеры;
        - directions: массив формы (N, 3), единичные направления лучей.
        N = width * height, порядок — построчный (сверху вниз, слева направо).
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"размеры изображения должны быть > 0, получено {width}x{height}")

    forward, right, up = build_basis(camera.direction)

    half_fov_tan = float(np.tan(np.radians(camera.fov) / 2.0))
    aspect = height / width

    # Индексы пикселей (i — столбец, j — строка)
    i = np.arange(width, dtype=np.float64)
    j = np.arange(height, dtype=np.float64)
    ii, jj = np.meshgrid(i, j)  # форма (H, W)

    # Координаты на картинной плоскости
    u = (2.0 * (ii + 0.5) / width - 1.0) * half_fov_tan
    v = (1.0 - 2.0 * (jj + 0.5) / height) * half_fov_tan * aspect

    # Направления: forward + u*right + v*up
    dirs = (
        forward[None, None, :]
        + u[..., None] * right[None, None, :]
        + v[..., None] * up[None, None, :]
    )
    dirs = dirs.reshape(-1, 3)

    # Нормировка
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = dirs / norms

    origins = np.broadcast_to(camera.position, dirs.shape).copy()

    return origins, dirs