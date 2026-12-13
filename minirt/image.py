"""Сохранение изображения в PNG."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image


def save_png(img: NDArray[np.uint8], path: str | Path) -> None:
    """Сохраняет массив uint8 формы (H, W, 3) в PNG."""
    Image.fromarray(img, mode="RGB").save(str(path))