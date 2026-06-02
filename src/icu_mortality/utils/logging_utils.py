from __future__ import annotations

import logging
from pathlib import Path

from .io import ensure_directory


def configure_logging(log_path: str | Path) -> None:
    log_path = Path(log_path)
    ensure_directory(log_path.parent)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )
