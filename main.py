"""Точка входа miniRT: CLI → парсинг → рендер → сохранение/окно."""

import sys
import time

from minirt.cli import parse_args
from minirt.errors import RtError
from minirt.image import save_png
from minirt.parser import parse_scene_file
from minirt.render import render_scene


def main(argv: list[str] | None = None) -> int:
    """Основной сценарий. Возвращает код выхода программы."""
    args = parse_args(argv)

    try:
        scene = parse_scene_file(args.rt_file)
    except OSError as exc:
        print(f"Error: не удалось открыть {args.rt_file}: {exc}", file=sys.stderr)
        return 1
    except RtError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    start = time.perf_counter()
    img = render_scene(scene, args.width, args.height)
    elapsed = time.perf_counter() - start
    print(
        f"Render time: {elapsed:.2f} s ({args.width}x{args.height})",
        file=sys.stderr,
    )

    if args.out is not None:
        try:
            save_png(img, args.out)
        except OSError as exc:
            print(f"Error: не удалось сохранить {args.out}: {exc}", file=sys.stderr)
            return 1
        print(f"Saved: {args.out}", file=sys.stderr)

    if not args.no_window:
        try:
            from minirt.window import show_window
        except ImportError as exc:
            print(f"Error: не удалось загрузить pygame: {exc}", file=sys.stderr)
            return 1
        show_window(img)

    return 0


if __name__ == "__main__":
    sys.exit(main())