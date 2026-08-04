"""
logger.py — Centralized Logging Configuration
===============================================
Uses loguru for structured, leveled logging to both
console and rotating file. All modules use this logger.
"""

import sys
from loguru import logger
from pathlib import Path
from backend.core.config import settings

# Ensure log directory exists
Path(settings.log_path).parent.mkdir(parents=True, exist_ok=True)

# Remove default handler
logger.remove()

# Console handler — colorized, human-readable
logger.add(
    sys.stderr,
    format=(
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    ),
    level=settings.log_level,
    colorize=True,
)

# File handler — rotating daily, JSON-structured for production
logger.add(
    settings.log_path,
    rotation="10 MB",
    retention="14 days",
    compression="gz",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}",
    level=settings.log_level,
    serialize=False,
)

logger.info("Legal Strategy AI logging initialized.")
