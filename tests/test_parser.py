"""Тесты парсера сцены .rt."""

import numpy as np
import pytest

from minirt.errors import SceneFormatError
from minirt.parser import parse_scene_text


BASE_SCENE = (
    "A 0.2 255,255,255\n"
    "C 0,0,-10 0,0,1 90\n"
    "L -6,8,-4 0.8 255,255,255\n"
    "sp 0,0,5 2 255,0,0"
)


def test_parse_valid_scene() -> None:
    """Корректная сцена: три типа объектов, нормировка камеры, радиус = d/2."""
    text = (
        "A 0.2 255,255,255\n"
        "C 0,0,-10 0,0,1 90\n"
        "L -6,8,-4 0.8 255,255,255\n"
        "sp 0,0,5 2 255,0,0\n"
        "pl 0,-1,0 0,1,0 200,200,200\n"
        "cy 0,0,0 0,1,0 2 4 70,110,230"
    )
    scene = parse_scene_text(text)

    assert len(scene.objects) == 3
    assert len(scene.lights) == 1
    sphere = scene.objects[0]
    assert sphere.radius == 1.0
    np.testing.assert_allclose(np.linalg.norm(scene.camera.direction), 1.0)
    np.testing.assert_allclose(np.linalg.norm(scene.objects[1].normal), 1.0)
    np.testing.assert_allclose(np.linalg.norm(scene.objects[2].axis), 1.0)


def test_parse_comments_and_empty_lines() -> None:
    """Комментарии и пустые строки игнорируются."""
    text = "# комментарий\n\nA 0.2 255,255,255 # фон\n" + BASE_SCENE.split("\n", 1)[1]
    scene = parse_scene_text(text)
    assert len(scene.objects) == 1


def test_parse_ambient_color_normalized() -> None:
    """Цвет 255,128,0 → (1.0, 128/255, 0.0)."""
    scene = parse_scene_text(BASE_SCENE)
    print(scene.ambient.color)
    np.testing.assert_allclose(scene.ambient.color, [1.0, 1.0, 1.0], atol=1e-9)
    np.testing.assert_allclose(scene.ambient.ratio, 0.2, atol=1e-9)


def test_parse_missing_ambient() -> None:
    """Отсутствие A — ошибка."""
    text = "C 0,0,-10 0,0,1 90\nL 0,0,0 1 255,255,255\nsp 0,0,5 2 255,0,0"
    with pytest.raises(SceneFormatError, match="отсутствует обязательный элемент A"):
        parse_scene_text(text)


def test_parse_missing_camera() -> None:
    """Отсутствие C — ошибка."""
    text = "A 0.2 255,255,255\nL 0,0,0 1 255,255,255\nsp 0,0,5 2 255,0,0"
    with pytest.raises(SceneFormatError, match="отсутствует обязательный элемент C"):
        parse_scene_text(text)


def test_parse_missing_light() -> None:
    """Отсутствие L — ошибка."""
    text = "A 0.2 255,255,255\nC 0,0,-10 0,0,1 90\nsp 0,0,5 2 255,0,0"
    with pytest.raises(SceneFormatError, match="требуется хотя бы один элемент L"):
        parse_scene_text(text)


def test_parse_invalid_fov() -> None:
    """FOV вне 0..180 — ошибка с номером строки."""
    text = "A 0.2 255,255,255\nC 0,0,-10 0,0,1 180\nL 0,0,0 1 255,255,255\nsp 0,0,5 2 255,0,0"
    with pytest.raises(SceneFormatError, match="строка 2: угол обзора"):
        parse_scene_text(text)


def test_parse_invalid_ratio() -> None:
    """Яркость вне 0..1 — ошибка с номером строки."""
    text = "A 1.5 255,255,255\nC 0,0,-10 0,0,1 90\nL 0,0,0 1 255,255,255\nsp 0,0,5 2 255,0,0"
    with pytest.raises(SceneFormatError, match="строка 1: яркость фонового света"):
        parse_scene_text(text)


def test_parse_bad_vector_length() -> None:
    """Вектор из двух компонент — ошибка с номером строки."""
    text = "A 0.2 255,255,255\nC 0,0 0,0,1 90\nL 0,0,0 1 255,255,255\nsp 0,0,5 2 255,0,0"
    with pytest.raises(SceneFormatError, match="строка 2: позиция камеры должен содержать 3"):
        parse_scene_text(text)


def test_parse_wrong_field_count() -> None:
    """Неверное число полей у sp — ошибка."""
    text = BASE_SCENE + "\nsp 0,0,5 2"
    with pytest.raises(SceneFormatError, match="у элемента sp ожидается 3 полей, получено 2"):
        parse_scene_text(text)


def test_parse_negative_diameter() -> None:
    """Диаметр <= 0 — ошибка."""
    text = BASE_SCENE.replace("sp 0,0,5 2 255,0,0", "sp 0,0,5 -1 255,0,0")
    with pytest.raises(SceneFormatError, match="диаметр сферы должен быть > 0"):
        parse_scene_text(text)


def test_parse_color_out_of_range() -> None:
    """Компонента цвета > 255 — ошибка."""
    text = BASE_SCENE.replace("255,0,0", "256,0,0")
    with pytest.raises(SceneFormatError, match="вне диапазона 0..255"):
        parse_scene_text(text)


def test_parse_zero_direction() -> None:
    """Нулевое направление камеры — ошибка."""
    text = BASE_SCENE.replace("C 0,0,-10 0,0,1 90", "C 0,0,-10 0,0,0 90")
    with pytest.raises(SceneFormatError, match="не может быть нулевым вектором"):
        parse_scene_text(text)


def test_parse_unknown_identifier() -> None:
    """Неизвестный идентификатор — ошибка."""
    text = BASE_SCENE + "\nzz 1,2,3"
    with pytest.raises(SceneFormatError, match="неизвестный элемент: zz"):
        parse_scene_text(text)