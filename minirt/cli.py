"""Разбор аргументов командной строки."""

import argparse
from dataclasses import dataclass


@dataclass
class CliArgs:
    """Результат разбора аргументов."""

    rt_file: str
    width: int
    height: int
    out: str | None
    no_window: bool


def parse_args(argv: list[str] | None = None) -> CliArgs:
    """Разбирает аргументы командной строки.

    При неверных аргументах argparse печатает справку и выходит с кодом 2.
    """
    parser = argparse.ArgumentParser(
        prog="miniRT",
        description="Трассировщик лучей: строит изображение по файлу сцены .rt",
        usage="python main.py <файл.rt> [--width N] [--height N] "
              "[--out файл.png] [--no-window]",
    )
    parser.add_argument("rt_file", help="путь к файлу сцены .rt")
    parser.add_argument(
        "--width", type=int, default=800, help="ширина изображения (по умолчанию 800)"
    )
    parser.add_argument(
        "--height", type=int, default=600, help="высота изображения (по умолчанию 600)"
    )
    parser.add_argument(
        "--out", type=str, default=None, help="сохранить результат в PNG"
    )
    parser.add_argument(
        "--no-window", action="store_true", help="не открывать окно"
    )

    ns = parser.parse_args(argv)

    width = int(ns.width)
    height = int(ns.height)
    if width <= 0 or height <= 0:
        parser.error("--width и --height должны быть положительными")

    rt_file = str(ns.rt_file)
    out: str | None = None if ns.out is None else str(ns.out)
    no_window = bool(ns.no_window)

    return CliArgs(
        rt_file=rt_file,
        width=width,
        height=height,
        out=out,
        no_window=no_window,
    )