"""Structured logging setup. Call `configure_logging()` once at process startup."""

from __future__ import annotations

import logging
import os
import sys

_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def configure_logging(level: str | int | None = None) -> None:
    """Configure root logging once. Idempotent — safe to call multiple times."""
    if logging.getLogger().handlers:
        return
    level = level or os.environ.get("MMIR_LOG_LEVEL", "INFO")
    logging.basicConfig(
        level=level,
        format=_FORMAT,
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
    )
    # Quiet libraries that are too chatty at INFO.
    for noisy in ("urllib3", "sentence_transformers", "transformers", "PIL",
                  "httpx", "httpcore", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
