from __future__ import annotations

import sys
from typing import Any
import json
from datetime import datetime, timezone
from pathlib import Path
from loguru import logger


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
ITERATIONS_LOG_FILE = "agent_iterations.jsonl"
TURNS_LOG_FILE = "agent_turns.jsonl"


def configure_logging(level: str = "INFO") -> None:
    logger.remove()
    logger.add(
        sys.stdout,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        backtrace=False,
        diagnose=False,
    )



def bind_context(**kwargs: Any) -> Any:
    """Return a logger bound with the given context keys.

    Typical use: ``log = bind_context(session_id=sid, stage="retrieve")``.
    """
    return logger.bind(**kwargs)


# M6:iteration and turn logs

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _short(value: Any, limit: int = 300) -> str:
    """Return a short single-line text version of a value (console use only)."""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except Exception:
            text = str(value)
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[:limit] + "..."
    return text


def _append_jsonl(filename: str, record: dict[str, Any]) -> None:
    """Append one JSON object as one line to logs/<filename> (UTF-8)."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=str)
    with open(LOGS_DIR / filename, "a", encoding="utf-8") as file:
        file.write(line + "\n")


def log_iteration(
    iteration: int,
    action: str,
    tool_input: Any,
    tool_output: Any,
    reason: str | None = None,
) -> None:
    """Log one agent iteration: console line + one JSON line in
    logs/agent_iterations.jsonl. Never raises."""
    try:
        logger.info(
            "Iteration {} | Action: {} | Input: {} | Output: {} | Reason: {}",
            iteration,
            action,
            _short(tool_input),
            _short(tool_output),
            reason or "",
        )
    except Exception:
        pass

    try:
        _append_jsonl(
            ITERATIONS_LOG_FILE,
            {
                "timestamp": _now(),
                "iteration": iteration,
                "action": action,
                "tool_input": tool_input,
                "tool_output": tool_output,
                "reason": reason,
            },
        )
    except Exception as exc:
        try:
            logger.warning("Could not write iteration log: {}", exc)
        except Exception:
            pass


def log_turn(thread_id: str, user_text: str, result: Any) -> None:
    """Log one user turn and the agent's answer to logs/agent_turns.jsonl.
    ``result`` is the dict returned by run_agent. Never raises."""
    try:
        data = result if isinstance(result, dict) else {}
        _append_jsonl(
            TURNS_LOG_FILE,
            {
                "timestamp": _now(),
                "thread_id": thread_id,
                "user_text": user_text,
                "status": data.get("status"),
                "message": data.get("message"),
                "iterations": data.get("iterations"),
                "limit_reached": data.get("limit_reached"),
            },
        )
    except Exception as exc:
        try:
            logger.warning("Could not write turn log: {}", exc)
        except Exception:
            pass