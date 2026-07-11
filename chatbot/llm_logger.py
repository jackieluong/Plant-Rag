"""
llm_logger.py
-------------
Writes every LLM call to a rotating log file.

Each log entry records:
  - Timestamp
  - Provider and mode (detection / chat)
  - System prompt
  - Full message history sent to the LLM
  - Raw response received

Log file location: logs/llm_calls.log  (configurable via LOG_FILE in config)
Rotation: new file every day, keeps last 7 days automatically.

Controlled by LOG_LLM_PAYLOAD in config / .env:
  LOG_LLM_PAYLOAD=true  → logs to file AND prints summary to terminal
  LOG_LLM_PAYLOAD=false → logging is completely disabled (default)

Usage:
    logger = LLMLogger()
    logger.log_input(messages, system_prompt, provider, mode)
    logger.log_output(answer, provider, mode)
"""

import logging
import os
from datetime import datetime
from logging.handlers import TimedRotatingFileHandler
from typing import List, Dict

from config import LOG_FILE


class LLMLogger:
    """
    Dedicated file logger for LLM payloads.

    Uses Python's built-in logging with a TimedRotatingFileHandler so
    log files rotate daily and old files are cleaned up automatically.
    """

    def __init__(self) -> None:
        # Ensure the logs directory exists
        log_dir = os.path.dirname(LOG_FILE)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        # Set up a named logger so it doesn't interfere with root logging
        self._logger = logging.getLogger("llm_payload")
        self._logger.setLevel(logging.DEBUG)

        # Avoid adding duplicate handlers if instantiated more than once
        if not self._logger.handlers:
            fmt = logging.Formatter("%(message)s")

            # File handler — full payload rotated daily
            file_handler = TimedRotatingFileHandler(
                filename=LOG_FILE,
                when="midnight",
                backupCount=7,
                encoding="utf-8",
            )
            file_handler.setFormatter(fmt)
            self._logger.addHandler(file_handler)

            # Stream handler — same output goes to stdout → Docker logs
            stream_handler = logging.StreamHandler()
            stream_handler.setFormatter(fmt)
            self._logger.addHandler(stream_handler)

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def log_input(
        self,
        messages:      List[Dict[str, str]],
        system_prompt: str,
        provider:      str = "",
        mode:          str = "",
    ) -> None:
        """Log the full payload sent to the LLM."""
        sep   = "═" * 70
        lines = [
            "",
            sep,
            f"[LLM INPUT]  {self._now()}",
            f"Provider: {provider}  |  Mode: {mode}  |  Messages in history: {len(messages)}",
            sep,
            "",
            "── SYSTEM PROMPT ──────────────────────────────────────────────",
            system_prompt.strip(),
            "",
        ]

        for i, msg in enumerate(messages, 1):
            role    = msg["role"].upper()
            content = msg["content"]
            lines.append(f"── MSG {i} [{role}] {'─' * (50 - len(str(i)) - len(role))}")
            lines.append(content)
            lines.append("")

        lines.append(sep)
        self._logger.info("\n".join(lines))

    def log_output(
        self,
        answer:   str,
        provider: str = "",
        mode:     str = "",
    ) -> None:
        """Log the raw response received from the LLM."""
        sep   = "─" * 70
        lines = [
            "",
            sep,
            f"[LLM OUTPUT]  {self._now()}",
            f"Provider: {provider}  |  Mode: {mode}",
            sep,
            "",
            answer.strip(),
            "",
            sep,
        ]
        self._logger.info("\n".join(lines))

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    @staticmethod
    def _now() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
