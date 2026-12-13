"""Базовые типы и протокол для геометрических примитивов."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Vec3 = NDArray[np.float64]     # форма (3,)
Rays = NDArray[np.float64]     # форма (N, 3)
Scalars = NDArray[np.float64]  # форма (N,)

#: Порог отсечения корней — точки ближе этого считаются выходами из поверхности.
EPSILON = 1e-4


class Object3D(Protocol):
    """Протокол геометрического примитива сцены."""

    color: Vec3

    def intersect(self, origins: Rays, directions: Rays) -> Scalars:
        """Расстояния до пересечений; np.inf там, где промах."""
        ...

    def get_normal(self, points: Rays) -> Rays:
        """Единичные нормали в точках на поверхности."""
        ...