"""Пересечение луча с конечным цилиндром (бок и крышки) и нормали."""

import numpy as np

from minirt.geometry.base import EPSILON, Rays, Scalars, Vec3

#: Порог для отнесения точки к крышке (|va| ≈ h/2).
_CAP_TOL = 1e-6


def intersect_cylinder(
    center: Vec3,
    axis: Vec3,
    radius: float,
    height: float,
    origins: Rays,
    directions: Rays,
) -> Scalars:
    """Расстояния до пересечений с цилиндром; np.inf — промах.

    Бок: |vp + t·Dp|² = r² (квадратное уравнение в перпендикулярной плоскости).
    Крышки: плоскости m = ±h/2 с проверкой |vp + t·Dp|² ≤ r².
    Берётся минимальный положительный корень > EPSILON.
    """
    half_h = height / 2.0

    v = origins - center                                # (N, 3)
    va = np.einsum("ij,j->i", v, axis)                  # (N,)
    da = np.einsum("ij,j->i", directions, axis)         # (N,)

    vp = v - va[:, None] * axis[None, :]                # (N, 3)
    dp = directions - da[:, None] * axis[None, :]       # (N, 3)

    a_coef = np.einsum("ij,ij->i", dp, dp)              # (N,)
    b_coef = np.einsum("ij,ij->i", dp, vp)              # (N,)
    c_coef = np.einsum("ij,ij->i", vp, vp) - radius * radius

    disc = b_coef * b_coef - a_coef * c_coef
    a_ok = a_coef > 1e-12
    sqrt_disc = np.sqrt(np.where(a_ok & (disc >= 0.0), disc, 0.0))
    a_safe = np.where(a_ok, a_coef, 1.0)

    t1 = (-b_coef - sqrt_disc) / a_safe
    t2 = (-b_coef + sqrt_disc) / a_safe

    def _side_valid(t: np.ndarray) -> np.ndarray:
        m = va + t * da
        return (t > EPSILON) & (np.abs(m) <= half_h)

    side_ok = a_ok & (disc >= 0.0)
    ok1 = side_ok & _side_valid(t1)
    ok2 = side_ok & _side_valid(t2)
    side_t = np.where(ok1, t1, np.where(ok2, t2, np.inf))

    # Крышки
    da_ok = np.abs(da) > 1e-12
    da_safe = np.where(da_ok, da, 1.0)
    t_top = np.where(da_ok, (half_h - va) / da_safe, np.inf)
    t_bot = np.where(da_ok, (-half_h - va) / da_safe, np.inf)

    cap_t = np.full_like(side_t, np.inf)
    for t_cap in (t_top, t_bot):
        hit_vp = vp + t_cap[:, None] * dp
        dist_sq = np.einsum("ij,ij->i", hit_vp, hit_vp)
        valid = (t_cap > EPSILON) & (dist_sq <= radius * radius + 1e-12)
        cap_t = np.where(valid & (t_cap < cap_t), t_cap, cap_t)

    return np.minimum(side_t, cap_t)


def get_normal_cylinder(
    center: Vec3,
    axis: Vec3,
    radius: float,
    height: float,
    points: Rays,
) -> Rays:
    """Единичные нормали в точках поверхности цилиндра.

    Крышка: ±axis (в зависимости от знака проекции).
    Бок: перпендикулярная составляющая (P − C) − ((P − C)·a)a, нормированная.
    """
    half_h = height / 2.0
    v = points - center                                 # (N, 3)
    va = np.einsum("ij,j->i", v, axis)                  # (N,)

    vp = v - va[:, None] * axis[None, :]                # (N, 3)
    norms = np.linalg.norm(vp, axis=1, keepdims=True)
    side_normal = vp / np.maximum(norms, 1e-12)

    cap_normal = np.sign(va)[:, None] * axis[None, :]
    is_cap = (np.abs(np.abs(va) - half_h) < _CAP_TOL)[:, None]

    return np.where(is_cap, cap_normal, side_normal)