"""Тесты освещения, теней и интеграции в рендер."""

import numpy as np

from minirt.lighting import calculate_lighting
from minirt.render import render_scene
from minirt.scene import (
    AmbientLight,
    Camera,
    PointLight,
    Scene,
    Sphere,
)


def _dummy_camera() -> Camera:
    return Camera(
        position=np.zeros(3),
        direction=np.array([0.0, 0.0, 1.0]),
        fov=90.0,
    )


def _make_scene(
    ambient_ratio: float = 0.0,
    ambient_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    lights: list[PointLight] | None = None,
    objects: list | None = None,
) -> Scene:
    return Scene(
        camera=_dummy_camera(),
        ambient=AmbientLight(
            ratio=ambient_ratio,
            color=np.array(ambient_color, dtype=np.float64),
        ),
        lights=lights or [],
        objects=objects or [],
    )


def test_ambient_only() -> None:
    """Без источников света цвет = ratio_A · c_A · c_obj."""
    scene = _make_scene(ambient_ratio=0.5)
    color = calculate_lighting(
        point=np.zeros(3),
        normal=np.array([0.0, 1.0, 0.0]),
        obj_color=np.array([1.0, 0.0, 0.0]),
        scene=scene,
    )
    np.testing.assert_allclose(color, [0.5, 0.0, 0.0], atol=1e-9)


def test_full_diffuse_cos_1() -> None:
    """Свет строго по нормали (cos=1) даёт полную яркость."""
    light = PointLight(
        position=np.array([0.0, 10.0, 0.0]),
        ratio=1.0,
        color=np.array([1.0, 1.0, 1.0]),
    )
    scene = _make_scene(ambient_ratio=0.0, lights=[light])
    color = calculate_lighting(
        point=np.zeros(3),
        normal=np.array([0.0, 1.0, 0.0]),
        obj_color=np.array([1.0, 1.0, 1.0]),
        scene=scene,
    )
    np.testing.assert_allclose(color, [1.0, 1.0, 1.0], atol=1e-9)


def test_grazing_light_zero() -> None:
    """Свет падает сзади (n·l ≤ 0) — только фон."""
    light = PointLight(
        position=np.array([0.0, -10.0, 0.0]),
        ratio=1.0,
        color=np.array([1.0, 1.0, 1.0]),
    )
    scene = _make_scene(ambient_ratio=0.2, lights=[light])
    color = calculate_lighting(
        point=np.zeros(3),
        normal=np.array([0.0, 1.0, 0.0]),
        obj_color=np.array([1.0, 1.0, 1.0]),
        scene=scene,
    )
    np.testing.assert_allclose(color, [0.2, 0.2, 0.2], atol=1e-9)


def test_shadow_blocks_diffuse() -> None:
    """Сфера между точкой и источником: только фон."""
    light = PointLight(
        position=np.array([0.0, 10.0, 0.0]),
        ratio=1.0,
        color=np.array([1.0, 1.0, 1.0]),
    )
    blocker = Sphere(
        center=np.array([0.0, 5.0, 0.0]),
        radius=1.0,
        color=np.array([1.0, 1.0, 1.0]),
    )
    scene = _make_scene(ambient_ratio=0.1, lights=[light], objects=[blocker])
    color = calculate_lighting(
        point=np.zeros(3),
        normal=np.array([0.0, 1.0, 0.0]),
        obj_color=np.array([1.0, 1.0, 1.0]),
        scene=scene,
    )
    np.testing.assert_allclose(color, [0.1, 0.1, 0.1], atol=1e-9)


def test_color_multiplication() -> None:
    """Цвет источника умножается на цвет объекта покомпонентно."""
    light = PointLight(
        position=np.array([0.0, 1.0, 0.0]),
        ratio=1.0,
        color=np.array([0.0, 0.0, 1.0]),  # синий источник
    )
    scene = _make_scene(ambient_ratio=0.0, lights=[light])
    color = calculate_lighting(
        point=np.zeros(3),
        normal=np.array([0.0, 1.0, 0.0]),
        obj_color=np.array([1.0, 1.0, 0.0]),  # жёлтый объект
        scene=scene,
    )
    # синий * жёлтый = (0, 0, 0)
    np.testing.assert_allclose(color, [0.0, 0.0, 0.0], atol=1e-9)


def test_clip_to_unit() -> None:
    """Сумма фон + свет не превышает 1."""
    light = PointLight(
        position=np.array([0.0, 1.0, 0.0]),
        ratio=1.0,
        color=np.array([1.0, 1.0, 1.0]),
    )
    scene = _make_scene(ambient_ratio=1.0, lights=[light])
    color = calculate_lighting(
        point=np.zeros(3),
        normal=np.array([0.0, 1.0, 0.0]),
        obj_color=np.array([1.0, 1.0, 1.0]),
        scene=scene,
    )
    assert np.all(color <= 1.0 + 1e-12)


def test_render_sphere_ambient_only() -> None:
    """Рендер белой сферы с ambient=0.5: центр серый, углы чёрные."""
    cam = Camera(
        position=np.array([0.0, 0.0, -10.0]),
        direction=np.array([0.0, 0.0, 1.0]),
        fov=60.0,
    )
    amb = AmbientLight(ratio=0.5, color=np.array([1.0, 1.0, 1.0]))
    sph = Sphere(
        center=np.zeros(3),
        radius=1.0,
        color=np.array([1.0, 1.0, 1.0]),
    )
    scene = Scene(camera=cam, ambient=amb, objects=[sph])
    img = render_scene(scene, width=60, height=60)

    assert img.shape == (60, 60, 3)
    assert img.dtype == np.uint8
    # Углы — чёрные (промахи)
    assert int(img[0, 0].max()) == 0
    # Центр — серый (~128 ± 2)
    center = int(img[30, 30].max())
    assert 120 <= center <= 130


def test_render_no_lights_no_ambient_black() -> None:
    """Без света и фона изображение полностью чёрное."""
    cam = Camera(
        position=np.array([0.0, 0.0, -10.0]),
        direction=np.array([0.0, 0.0, 1.0]),
        fov=60.0,
    )
    amb = AmbientLight(ratio=0.0, color=np.array([1.0, 1.0, 1.0]))
    sph = Sphere(
        center=np.zeros(3),
        radius=1.0,
        color=np.array([1.0, 1.0, 1.0]),
    )
    scene = Scene(camera=cam, ambient=amb, objects=[sph])
    img = render_scene(scene, width=40, height=40)
    assert int(img.max()) == 0