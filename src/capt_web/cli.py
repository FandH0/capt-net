"""Точка входа командной строки ``capt-net``.

Пока это заглушка: полезные подкоманды (кеширование признаков, обучение,
оценка) добавляются вместе с соответствующими скриптами.
"""
from __future__ import annotations

import sys

from . import __version__


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    print(f"capt-net {__version__}")
    print("Скрипты запуска находятся в каталоге scripts/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
