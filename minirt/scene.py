"""Дата-классы для описания сцены и её элементов."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Vec3 = NDArray[np.float64]


@dataclass
class Camera:
    """Камера сцены."""

    position: Vec3
    direction: Vec3  # единичный вектор
    fov: float  # угол обзора в градусах


@dataclass
class AmbientLight:
    """Фоновый свет."""

    ratio: float
    color: Vec3  # компоненты 0..1


@dataclass
class PointLight:
    """Точечный источник света."""

    position: Vec3
    ratio: float
    color: Vec3  # компоненты 0..1


@dataclass
class Sphere:
    """Сфера."""

    center: Vec3
    radius: float
    color: Vec3


@dataclass
class Plane:
    """Плоскость."""

    point: Vec3
    normal: Vec3  # единичный вектор
    color: Vec3


@dataclass
class Cylinder:
    """Конечный цилиндр с крышками."""

    center: Vec3
    axis: Vec3  # единичный вектор
    radius: float
    height: float
    color: Vec3


Object3D = Sphere | Plane | Cylinder


@dataclass
class Scene:
    """Полное описание сцены."""

    camera: Camera
    ambient: AmbientLight
    lights: list[PointLight] = field(default_factory=list)
    objects: list[Object3D] = field(default_factory=list)