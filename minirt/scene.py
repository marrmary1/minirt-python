"""Дата-классы для описания сцены и её элементов."""

from dataclasses import dataclass, field

from minirt.geometry.base import Rays, Scalars, Vec3
from minirt.geometry.cylinder import get_normal_cylinder, intersect_cylinder
from minirt.geometry.plane import get_normal_plane, intersect_plane
from minirt.geometry.sphere import get_normal_sphere, intersect_sphere

__all__ = [
    "Vec3",
    "Rays",
    "Scalars",
    "Camera",
    "AmbientLight",
    "PointLight",
    "Sphere",
    "Plane",
    "Cylinder",
    "Object3D",
    "Scene",
]


@dataclass
class Camera:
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
    center: Vec3
    radius: float
    color: Vec3

    def intersect(self, origins: Rays, directions: Rays) -> Scalars:
        return intersect_sphere(self.center, self.radius, origins, directions)

    def get_normal(self, points: Rays) -> Rays:
        return get_normal_sphere(self.center, self.radius, points)


@dataclass
class Plane:
    """Плоскость."""

    point: Vec3
    normal: Vec3  # единичный вектор
    color: Vec3

    def intersect(self, origins: Rays, directions: Rays) -> Scalars:
        return intersect_plane(self.point, self.normal, origins, directions)

    def get_normal(self, points: Rays) -> Rays:
        return get_normal_plane(self.normal, points)


@dataclass
class Cylinder:
    """Конечный цилиндр с крышками."""

    center: Vec3
    axis: Vec3  # единичный вектор
    radius: float
    height: float
    color: Vec3

    def intersect(self, origins: Rays, directions: Rays) -> Scalars:
        return intersect_cylinder(
            self.center, self.axis, self.radius, self.height, origins, directions
        )

    def get_normal(self, points: Rays) -> Rays:
        return get_normal_cylinder(
            self.center, self.axis, self.radius, self.height, points
        )


Object3D = Sphere | Plane | Cylinder


@dataclass
class Scene:
    """Полное описание сцены."""

    camera: Camera
    ambient: AmbientLight
    lights: list[PointLight] = field(default_factory=list)
    objects: list[Object3D] = field(default_factory=list)
