"""command-line chat

Run from the repository root:   python main.py
"""
from __future__ import annotations

import sys
import uuid
from typing import Any, Callable

from agent.graph import run_agent
from agent.state import MAX_ITERATIONS
from utils.logging import configure_logging, log_turn

WELCOME = (
    "PeopleThrive - Employee Attrition HR Assistant\n"
    "Ask about attrition risk, retention ideas, HR policies or HR resources.\n"
    "Commands: 'new' = start a fresh request, 'exit' = quit.\n"
    "Note: estimates are decision support only and must never be used for "
    "real employment decisions."
)


def _setup_console() -> None:
    """Configure logging and make the console accept any character."""
    try:
        from helpers.settings import get_settings

        configure_logging(get_settings().LOG_LEVEL)
    except Exception:
        try:
            configure_logging("INFO")
        except Exception:
            pass

    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass


def main(
    run_agent_fn: Callable[..., dict] | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], Any] = print,
) -> None:
    """Chat loop. The optional arguments exist for testing; main() works as is."""
    _setup_console()
    agent = run_agent_fn or run_agent

    output_fn(WELCOME)

    thread_id: str | None = None
    waiting = False  # True when the agent asked a question and waits for the reply

    while True:
        try:
            raw = input_fn("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            output_fn("\nGoodbye.")
            return

        user_text = (raw or "").strip()

        if not user_text:
            continue

        command = user_text.lower()
        if command in ("exit", "quit"):
            output_fn("Goodbye.")
            return

        if command == "new":
            thread_id = None
            waiting = False
            output_fn("Started a new request. Ask your question.")
            continue

        if waiting and thread_id:
            is_reply = True
        else:
            thread_id = uuid.uuid4().hex
            is_reply = False

        try:
            result = agent(user_text=user_text, thread_id=thread_id, is_reply=is_reply)
        except KeyboardInterrupt:
            output_fn("\nGoodbye.")
            return
        except Exception:
            output_fn("Sorry, something went wrong. Please try again.")
            waiting = False
            continue

        if not isinstance(result, dict):
            result = {}

        status = result.get("status")
        message = result.get("message") or "I could not complete this request. Please try again."

        output_fn(f"\nAgent: {message}")

        if status == "finished":
            iterations = result.get("iterations")
            if isinstance(iterations, int) and iterations > 0:
                output_fn(f"(iterations used: {iterations} of {MAX_ITERATIONS})")
            if result.get("limit_reached"):
                output_fn("Note: the iteration limit was reached, so this answer may be incomplete.")

        log_turn(thread_id, user_text, result)

        waiting = status == "waiting_for_user"