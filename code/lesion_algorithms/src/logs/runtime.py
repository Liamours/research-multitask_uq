from __future__ import annotations

import logging
from pathlib import Path


def create_logger(
    name: str,
    save_dir: str | Path,
    run_name: str,
    level: str = "INFO",
) -> tuple[logging.Logger, str]:
    save_root = Path(save_dir).resolve()
    save_root.mkdir(parents=True, exist_ok=True)
    log_path = save_root / f"{run_name}.log"

    logger = logging.getLogger(f"{name}.{run_name}")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger, str(log_path)
