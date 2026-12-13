"""Единственный модуль, импортирующий pygame.

Отвечает только за показ готового изображения и обработку Esc/закрытия окна.
"""

import numpy as np
from numpy.typing import NDArray
from pygame import (
    K_ESCAPE,
    KEYDOWN,
    QUIT,
    Surface,
    display,
    event,
    init,
    quit as pygame_quit,
    surfarray,
)


def show_window(img: NDArray[np.uint8], title: str = "miniRT") -> None:
    """Показывает изображение в окне. Блокирует до Esc или закрытия окна.

    Args:
        img: массив uint8 формы (H, W, 3).
        title: заголовок окна.
    """
    height, width = img.shape[:2]

    init()
    try:
        screen: Surface = display.set_mode((width, height))
        display.set_caption(title)

        # pygame ожидает (W, H, 3) — меняем оси местами
        surface = surfarray.make_surface(img.swapaxes(0, 1))
        screen.blit(surface, (0, 0))
        display.flip()

        running = True
        while running:
            for ev in event.get():
                if ev.type == QUIT:
                    running = False
                elif ev.type == KEYDOWN and ev.key == K_ESCAPE:
                    running = False
    finally:
        pygame_quit()