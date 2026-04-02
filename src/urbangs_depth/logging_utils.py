from __future__ import annotations

import logging
from pathlib import Path

DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def setup_logging(level: str = "INFO", log_path: Path | None = None) -> None:
    resolved_level = getattr(logging, str(level).upper(), logging.INFO)
    formatter = logging.Formatter(DEFAULT_LOG_FORMAT)
    root_logger = logging.getLogger()
    root_logger.setLevel(resolved_level)

    console_handler = None
    for handler in root_logger.handlers:
        if getattr(handler, "_urbangs_console", False):
            console_handler = handler
            break

    if console_handler is None:
        console_handler = logging.StreamHandler()
        console_handler._urbangs_console = True
        root_logger.addHandler(console_handler)

    console_handler.setLevel(resolved_level)
    console_handler.setFormatter(formatter)

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        desired_path = str(log_path)

        for handler in list(root_logger.handlers):
            existing_path = getattr(handler, "_urbangs_log_path", None)
            if existing_path is not None and existing_path != desired_path:
                root_logger.removeHandler(handler)
                handler.close()

        file_handler = None
        for handler in root_logger.handlers:
            if getattr(handler, "_urbangs_log_path", None) == desired_path:
                file_handler = handler
                break

        if file_handler is None:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler._urbangs_log_path = desired_path
            root_logger.addHandler(file_handler)

        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(formatter)

    logging.captureWarnings(True)
