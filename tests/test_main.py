"""Интеграционные тесты точки входа через subprocess."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "main.py"), *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )


def test_help_exits_zero() -> None:
    result = _run(["--help"])
    assert result.returncode == 0
    assert "miniRT" in result.stdout or "Трассировщик" in result.stdout


def test_bad_args_exits_two() -> None:
    result = _run([])
    assert result.returncode == 2
    assert result.stderr  # argparse выдал справку в stderr


def test_missing_file_exits_one() -> None:
    result = _run(["nonexistent_file.rt"])
    assert result.returncode == 1
    assert "Error" in result.stderr


def test_bad_scene_exits_one() -> None:
    result = _run([str(ROOT / "scenes" / "bad" / "ambient_ratio.rt")])
    assert result.returncode == 1
    assert "Error" in result.stderr
    assert "яркость" in result.stderr


def test_render_ok() -> None:
    """Рендер three.rt в маленьком разрешении с сохранением в PNG."""
    with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, "out.png")
        result = _run(
            [
                str(ROOT / "scenes" / "three.rt"),
                "--width", "160",
                "--height", "120",
                "--out", out_path,
                "--no-window",
            ]
        )
        assert result.returncode == 0, result.stderr
        assert os.path.exists(out_path)
        assert "Render time" in result.stderr
        assert os.path.getsize(out_path) > 0


def test_render_no_ambient_error_message() -> None:
    """Сообщение об ошибке содержит номер строки и причину."""
    with tempfile.TemporaryDirectory() as tmp:
        bad = os.path.join(tmp, "bad.rt")
        with open(bad, "w", encoding="utf-8") as f:
            f.write(
                "A 2.0 255,255,255\n"
                "C 0,0,-10 0,0,1 90\n"
                "L 0,0,0 1 255,255,255\n"
                "sp 0,0,5 2 255,0,0\n"
            )
        result = _run([bad])
        assert result.returncode == 1
        assert "строка 1" in result.stderr
        assert "яркость" in result.stderr