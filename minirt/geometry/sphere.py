"""Пересечение луча со сферой и вычисление нормалей."""

import numpy as np

from minirt.geometry.base import EPSILON, Rays, Scalars, Vec3


def intersect_sphere(
    center: Vec3,
    radius: float,
    origins: Rays,
    directions: Rays,
) -> Scalars:
    """Возвращает расстояния t до пересечений (np.inf — промах).

    Уравнение: t² + 2bt + c = 0, где b = (O−C)·D, c = |O−C|² − r².
    Корни: t = −b ∓ sqrt(b² − c).
    Берётся наименьший положительный корень > EPSILON; если t1 ≤ EPSILON,
    но t2 > EPSILON — камера внутри сферы (видна внутренняя стенка).
    """
    oc = origins - center                       # (N, 3)
    b = np.einsum("ij,ij->i", oc, directions)   # (N,)
    c = np.einsum("ij,ij->i", oc, oc) - radius * radius  # (N,)

    disc = b * b - c                            # (N,)
    hit = disc >= 0.0

    sqrt_disc = np.sqrt(np.where(hit, disc, 0.0))
    t1 = -b - sqrt_disc
    t2 = -b + sqrt_disc

    t = np.full_like(b, np.inf)
    t = np.where(hit & (t1 > EPSILON), t1, t)
    t = np.where(hit & (t1 <= EPSILON) & (t2 > EPSILON), t2, t)
    return t


def get_normal_sphere(center: Vec3, radius: float, points: Rays) -> Rays:
    """Единичные нормали: (P − C) / r."""
    return (points - center) / radius