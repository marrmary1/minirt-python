"""Тесты разбора аргументов командной строки."""

import pytest

from minirt.cli import parse_args


def test_default_values() -> None:
    args = parse_args(["scene.rt"])
    assert args.rt_file == "scene.rt"
    assert args.width == 800
    assert args.height == 600
    assert args.out is None
    assert args.no_window is False


def test_custom_values() -> None:
    args = parse_args(
        [
            "scene.rt",
            "--width", "640",
            "--height", "480",
            "--out", "image.png",
            "--no-window",
        ]
    )
    assert args.width == 640
    assert args.height == 480
    assert args.out == "image.png"
    assert args.no_window is True


def test_missing_positional() -> None:
    with pytest.raises(SystemExit) as exc:
        parse_args([])
    assert exc.value.code == 2


def test_non_positive_width() -> None:
    with pytest.raises(SystemExit) as exc:
        parse_args(["scene.rt", "--width", "0"])
    assert exc.value.code == 2


def test_negative_height() -> None:
    with pytest.raises(SystemExit) as exc:
        parse_args(["scene.rt", "--height", "-10"])
    assert exc.value.code == 2


def test_unknown_option() -> None:
    with pytest.raises(SystemExit) as exc:
        parse_args(["scene.rt", "--bogus"])
    assert exc.value.code == 2