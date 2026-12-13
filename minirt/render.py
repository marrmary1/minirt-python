"""Оркестратор рендеринга: от лучей камеры до массива пикселей."""

import numpy as np
from numpy.typing import NDArray

from minirt.camera import generate_rays
from minirt.geometry.base import EPSILON
from minirt.lighting import calculate_lighting_batch
from minirt.scene import Scene


def render_scene(scene: Scene, width: int, height: int) -> NDArray[np.uint8]:
    """Рендерит сцену. Возвращает массив uint8 формы (H, W, 3).

    Для каждого пикселя:
    1. Ищется ближайший объект на луче.
    2. Для точек попадания вычисляются нормали (обращённые к наблюдателю)
       и цвет объекта.
    3. Освещение считается векторизованно (фоновый + диффузный с тенями).
    Промахи остаются чёрными.
    """
    origins, directions = generate_rays(scene.camera, width, height)
    n = origins.shape[0]

    closest_t = np.full(n, np.inf, dtype=np.float64)
    closest_idx = np.full(n, -1, dtype=np.int64)

    for idx, obj in enumerate(scene.objects):
        t = obj.intersect(origins, directions)
        mask = (t > EPSILON) & (t < closest_t)
        closest_t[mask] = t[mask]
        closest_idx[mask] = idx

    img = np.zeros((n, 3), dtype=np.float64)
    hit_mask = closest_idx >= 0

    if hit_mask.any():
        hit_indices = np.where(hit_mask)[0]
        pts = (
            origins[hit_indices]
            + closest_t[hit_indices, None] * directions[hit_indices]
        )

        normals = np.zeros_like(pts)
        colors = np.zeros_like(pts)
        for idx, obj in enumerate(scene.objects):
            m = closest_idx[hit_indices] == idx
            if not m.any():
                continue
            normals[m] = obj.get_normal(pts[m])
            colors[m] = obj.color

        # Нормаль всегда обращена к наблюдателю
        dots = np.einsum("ij,ij->i", normals, directions[hit_indices])
        normals = np.where(dots[:, None] > 0.0, -normals, normals)

        img[hit_indices] = calculate_lighting_batch(pts, normals, colors, scene)

    return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8).reshape(height, width, 3)
