"""Иерархия исключений проекта miniRT."""


class RtError(Exception):
    """Базовое исключение для всех ошибок трассировщика."""


class SceneFormatError(RtError):
    """Ошибка формата файла сцены (.rt).

    Содержит номер строки и причину для формирования понятного сообщения.
    """

    def __init__(self, line_number: int, reason: str) -> None:
        self.line_number = line_number
        self.reason = reason
        super().__init__(f"строка {line_number}: {reason}")