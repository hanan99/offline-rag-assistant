# app/core/logging.py
# ✅
from __future__ import annotations

import logging
import os
import sys


def setup_logging() -> logging.Logger:
    """
    Configure global logging similar to your current server.py.

    Returns the project logger ("rag.usage").
    Safe to call multiple times (won't add duplicate handlers).
    """
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()                  # Reads log level from env; defaults to INFO.
    root = logging.getLogger()                                          # Root logger used by the whole application.

    # Prevent duplicate handlers if called more than once
    if not root.handlers:
        logging.basicConfig(
            level=log_level,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",    # Simple timestamped log format.
            handlers=[logging.StreamHandler(sys.stdout)],               # Send logs to stdout for Docker/Uvicorn visibility.
        )
    else:
        root.setLevel(log_level)                                        # If handlers already exist, just update the log level.

    logger = logging.getLogger("rag.usage")                             # Main project logger used across the app.
    logger.setLevel(log_level)                                          # Ensures the project logger follows the configured level.
    logger.propagate = True                                             # Let messages bubble up to the root handler.
    return logger