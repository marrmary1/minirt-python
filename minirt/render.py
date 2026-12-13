"""Оркестратор рендеринга: от лучей камеры до массива пикселей."""

import numpy as np
from numpy.typing import NDArray

from minirt.camera import generate_rays
from minirt.geometry.base import EPSILON
from minirt.scene import Scene


def render_scene(scene: Scene, width: int, height: int) -> NDArray[np.uint8]:
    """Рендерит сцену. Возвращает массив uint8 формы (H, W, 3).

    На этом этапе освещение не считается — пиксели попаданий окрашены
    в цвет объекта, промахи остаются чёрными.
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
    for idx, obj in enumerate(scene.objects):
        mask = closest_idx == idx
        if mask.any():
            img[mask] = obj.color

    img_u8 = np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)
    return img_u8.reshape(height, width, 3)