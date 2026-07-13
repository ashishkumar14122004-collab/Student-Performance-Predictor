"""
src/logger.py
-------------
Centralized logging configuration for the entire project.

Every module should import `logging` and call `logging.getLogger(__name__)`
after this module has been loaded (e.g., by importing from src).

Log files are stored in a `logs/` directory at the project root, with one
timestamped file per run so logs are never overwritten.

Log Format:
    [YYYY-MM-DD HH:MM:SS,mmm] lineno LineNo - logger_name - LEVEL - message
"""

import logging
import os
from datetime import datetime

# ── Build a unique log file name based on the current timestamp ──────────────
LOG_FILE = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"

# Resolve the `logs/` directory relative to this file's location (project root)
logs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
os.makedirs(logs_dir, exist_ok=True)

LOG_FILE_PATH = os.path.join(logs_dir, LOG_FILE)

# ── Configure the root logger ─────────────────────────────────────────────────
logging.basicConfig(
    filename=LOG_FILE_PATH,
    format="[%(asctime)s] lineno %(lineno)d - %(name)s - %(levelname)s - %(message)s",
    level=logging.DEBUG,
)

# Also add a StreamHandler so logs appear in the console during development
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(
    logging.Formatter("[%(asctime)s] lineno %(lineno)d - %(name)s - %(levelname)s - %(message)s")
)

# Attach the console handler to the root logger only once
root_logger = logging.getLogger()
if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
           for h in root_logger.handlers):
    root_logger.addHandler(console_handler)
