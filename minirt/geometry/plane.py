"""Пересечение луча с плоскостью и нормаль."""

import numpy as np

from minirt.geometry.base import EPSILON, Rays, Scalars, Vec3


def intersect_plane(
    point: Vec3,
    normal: Vec3,
    origins: Rays,
    directions: Rays,
) -> Scalars:
    """Расстояния до пересечений с плоскостью; np.inf — промах.

    Уравнение: t = (P0 − O)·n / (D·n).
    D·n ≈ 0 — луч параллелен плоскости; t ≤ EPSILON — плоскость позади.
    """
    denom = np.einsum("ij,j->i", directions, normal)            # (N,)
    numer = np.einsum("ij,j->i", point - origins, normal)       # (N,)

    parallel = np.abs(denom) < 1e-12
    denom_safe = np.where(parallel, 1.0, denom)
    t = numer / denom_safe
    return np.where(parallel | (t <= EPSILON), np.inf, t)


def get_normal_plane(normal: Vec3, points: Rays) -> Rays:
    """Нормаль плоскости постоянна; возвращается массив формы (N, 3)."""
    return np.broadcast_to(normal, points.shape).copy()