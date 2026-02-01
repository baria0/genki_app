from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from pathlib import Path


def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def setup_logging(log_dir: str = "logs") -> logging.Logger:
    """
    Creates a daily log file and also logs to console.
    Returns a module-level logger.
    """
    log_path = Path(log_dir)
    log_path.mkdir(exist_ok=True)

    logger = logging.getLogger("rag_app")
    if logger.handlers:
        # already configured (Streamlit reruns)
        return logger

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    file_handler = logging.FileHandler(log_path / f"rag_{datetime.now():%Y%m%d}.log")
    file_handler.setFormatter(fmt)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    return logger
