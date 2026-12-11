"""Парсер файла сцены формата .rt."""

from pathlib import Path

import numpy as np

from minirt.errors import SceneFormatError
from minirt.scene import (
    AmbientLight,
    Camera,
    Cylinder,
    Object3D,
    Plane,
    PointLight,
    Scene,
    Sphere,
    Vec3,
)


def _parse_floats(parts: list[str], line: int, what: str) -> list[float]:
    try:
        return [float(p) for p in parts]
    except ValueError as exc:
        raise SceneFormatError(line, f"не удалось разобрать {what}: {exc}") from exc


def _parse_vec3(text: str, line: int, what: str) -> Vec3:
    parts = text.split(",")
    if len(parts) != 3:
        raise SceneFormatError(
            line, f"{what} должен содержать 3 компоненты, получено {len(parts)}"
        )
    values = _parse_floats(parts, line, what)
    return np.array(values, dtype=np.float64)


def _parse_color(text: str, line: int, what: str) -> Vec3:
    parts = text.split(",")
    if len(parts) != 3:
        raise SceneFormatError(
            line, f"{what} должен содержать 3 компоненты, получено {len(parts)}"
        )
    try:
        values = [int(p) for p in parts]
    except ValueError as exc:
        raise SceneFormatError(line, f"{what}: компоненты цвета должны быть целыми") from exc
    for v in values:
        if not 0 <= v <= 255:
            raise SceneFormatError(line, f"{what}: компонента цвета {v} вне диапазона 0..255")
    return np.array(values, dtype=np.float64) / 255.0


def _check_ratio(value: float, line: int, what: str) -> None:
    if not 0.0 <= value <= 1.0:
        raise SceneFormatError(
            line, f"{what} должна быть в диапазоне 0..1, получено {value}"
        )


def _normalize(vec: Vec3, line: int, what: str) -> Vec3:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        raise SceneFormatError(line, f"{what} не может быть нулевым вектором")
    return vec / norm


def _expect_fields(parts: list[str], line: int, ident: str, count: int) -> None:
    if len(parts) - 1 != count:
        raise SceneFormatError(
            line,
            f"у элемента {ident} ожидается {count} полей, получено {len(parts) - 1}",
        )


def parse_scene_text(text: str) -> Scene:
    """Разбирает текст файла сцены и возвращает Scene."""
    camera: Camera | None = None
    ambient: AmbientLight | None = None
    lights: list[PointLight] = []
    objects: list[Object3D] = []

    for line_number, raw in enumerate(text.splitlines(), start=1):
        line_text = raw.split("#", 1)[0].strip()
        if not line_text:
            continue
        parts = line_text.split()
        ident = parts[0]

        if ident == "A":
            _expect_fields(parts, line_number, "A", 2)
            ratio = float(parts[1])
            _check_ratio(ratio, line_number, "яркость фонового света")
            color = _parse_color(parts[2], line_number, "цвет фонового света")
            if ambient is not None:
                raise SceneFormatError(line_number, "элемент A может быть только один")
            ambient = AmbientLight(ratio=ratio, color=color)

        elif ident == "C":
            _expect_fields(parts, line_number, "C", 3)
            position = _parse_vec3(parts[1], line_number, "позиция камеры")
            direction_raw = _parse_vec3(parts[2], line_number, "направление камеры")
            direction = _normalize(direction_raw, line_number, "направление камеры")
            fov = float(parts[3])
            if not 0.0 < fov < 180.0:
                raise SceneFormatError(
                    line_number,
                    f"угол обзора должен быть в диапазоне 0..180, получено {fov}",
                )
            if camera is not None:
                raise SceneFormatError(line_number, "элемент C может быть только один")
            camera = Camera(position=position, direction=direction, fov=fov)

        elif ident == "L":
            _expect_fields(parts, line_number, "L", 3)
            position = _parse_vec3(parts[1], line_number, "позиция источника света")
            ratio = float(parts[2])
            _check_ratio(ratio, line_number, "яркость источника света")
            color = _parse_color(parts[3], line_number, "цвет источника света")
            lights.append(PointLight(position=position, ratio=ratio, color=color))

        elif ident == "sp":
            _expect_fields(parts, line_number, "sp", 3)
            center = _parse_vec3(parts[1], line_number, "центр сферы")
            diameter = float(parts[2])
            if diameter <= 0.0:
                raise SceneFormatError(
                    line_number, f"диаметр сферы должен быть > 0, получено {diameter}"
                )
            color = _parse_color(parts[3], line_number, "цвет сферы")
            objects.append(Sphere(center=center, radius=diameter / 2.0, color=color))

        elif ident == "pl":
            _expect_fields(parts, line_number, "pl", 3)
            point = _parse_vec3(parts[1], line_number, "точка плоскости")
            normal_raw = _parse_vec3(parts[2], line_number, "нормаль плоскости")
            normal = _normalize(normal_raw, line_number, "нормаль плоскости")
            color = _parse_color(parts[3], line_number, "цвет плоскости")
            objects.append(Plane(point=point, normal=normal, color=color))

        elif ident == "cy":
            _expect_fields(parts, line_number, "cy", 5)
            center = _parse_vec3(parts[1], line_number, "центр цилиндра")
            axis_raw = _parse_vec3(parts[2], line_number, "ось цилиндра")
            axis = _normalize(axis_raw, line_number, "ось цилиндра")
            diameter = float(parts[3])
            height = float(parts[4])
            if diameter <= 0.0:
                raise SceneFormatError(
                    line_number, f"диаметр цилиндра должен быть > 0, получено {diameter}"
                )
            if height <= 0.0:
                raise SceneFormatError(
                    line_number, f"высота цилиндра должна быть > 0, получено {height}"
                )
            color = _parse_color(parts[5], line_number, "цвет цилиндра")
            objects.append(
                Cylinder(
                    center=center,
                    axis=axis,
                    radius=diameter / 2.0,
                    height=height,
                    color=color,
                )
            )

        else:
            raise SceneFormatError(line_number, f"неизвестный элемент: {ident}")

    if ambient is None:
        raise SceneFormatError(0, "отсутствует обязательный элемент A (фоновый свет)")
    if camera is None:
        raise SceneFormatError(0, "отсутствует обязательный элемент C (камера)")
    if not lights:
        raise SceneFormatError(0, "требуется хотя бы один элемент L (источник света)")

    return Scene(camera=camera, ambient=ambient, lights=lights, objects=objects)


def parse_scene_file(path: str | Path) -> Scene:
    """Читает файл и передаёт текст парсеру. OSError не перехватывается."""
    text = Path(path).read_text(encoding="utf-8")
    return parse_scene_text(text)
