"""Расчёт освещения и жёстких теней.

Реализует модель: цвет = фоновый + сумма диффузных (по Ламберту) от источников.
Тени считаются пуском теневого луча из точки к источнику со смещением вдоль
нормали на SHADOW_BIAS, чтобы избежать самопересечения поверхности («теневого акне»).
"""

import numpy as np

from minirt.geometry.base import EPSILON, Rays, Vec3
from minirt.scene import Scene

#: Смещение начала теневого луча вдоль нормали.
SHADOW_BIAS = 1e-3


def calculate_lighting_batch(
    points: Rays,
    normals: Rays,
    obj_colors: Rays,
    scene: Scene,
) -> Rays:
    """Векторизованный расчёт цвета для N точек (компоненты 0..1).

    Args:
        points: точки на поверхности, форма (N, 3).
        normals: единичные нормали в точках, обращённые к наблюдателю, форма (N, 3).
        obj_colors: цвета объектов в точках, форма (N, 3).
        scene: сцена (источники и объекты для теней).

    Returns:
        Массив цветов формы (N, 3), значения ограничены 0..1.
    """
    n = points.shape[0]
    color = scene.ambient.ratio * scene.ambient.color[None, :] * obj_colors

    for light in scene.lights:
        to_light = light.position[None, :] - points                 # (N, 3)
        dists = np.linalg.norm(to_light, axis=1)                    # (N,)
        valid = dists > EPSILON
        l = np.where(
            valid[:, None],
            to_light / np.maximum(dists, EPSILON)[:, None],
            0.0,
        )

        cos_angle = np.einsum("ij,ij->i", normals, l)
        cos_angle = np.where(cos_angle > 0.0, cos_angle, 0.0)

        # Теневые лучи: начало сдвинуто вдоль нормали
        shadow_origins = points + normals * SHADOW_BIAS
        in_shadow = np.zeros(n, dtype=bool)
        for obj in scene.objects:
            t = obj.intersect(shadow_origins, l)
            in_shadow |= (t > EPSILON) & (t < dists - EPSILON)

        diffuse = (
            light.ratio * light.color[None, :] * obj_colors * cos_angle[:, None]
        )
        diffuse = np.where(in_shadow[:, None], 0.0, diffuse)
        color = color + diffuse

    return np.clip(color, 0.0, 1.0)


def calculate_lighting(
    point: Vec3,
    normal: Vec3,
    obj_color: Vec3,
    scene: Scene,
) -> Vec3:
    """Скалярная обёртка для удобства тестирования одного луча."""
    return calculate_lighting_batch(
        point.reshape(1, 3),
        normal.reshape(1, 3),
        obj_color.reshape(1, 3),
        scene,
    )[0]