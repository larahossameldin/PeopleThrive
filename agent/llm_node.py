
from __future__ import annotations

import json
import re
import uuid
from functools import lru_cache
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from loguru import logger

from agent.prompts import build_messages
from agent.state import AgentState, MAX_ITERATIONS
from agent.tools import get_llm_tool_schemas


# =============================================================================
# LLM initialization
# =============================================================================

def _create_llm():
    """Create the configured chat model using the existing project factory."""

    from infrastructure.llm.LLMFactory import LLMProviderFactory
    from helpers.settings import get_settings

    settings = get_settings()
    factory = LLMProviderFactory(settings)

    return factory.create_llm()


@lru_cache(maxsize=1)
def _get_bound_llm():
    """Create and cache the LLM with all executable and control schemas bound."""

    llm = _create_llm()
    schemas = get_llm_tool_schemas()

    return llm.bind_tools(schemas)


_TEST_LLM = None


def set_llm_for_testing(llm: Any | None = None) -> None:
    """
    Inject a fake LLM for unit testing.

    Pass None to clear the injected model and use the real configured LLM.
    """

    global _TEST_LLM

    _TEST_LLM = llm
    _get_bound_llm.cache_clear()


def _get_llm():
    """Return the injected test model or the configured production model."""

    if _TEST_LLM is not None:
        if hasattr(_TEST_LLM, "bind_tools"):
            return _TEST_LLM.bind_tools(get_llm_tool_schemas())

        return _TEST_LLM

    return _get_bound_llm()


# =============================================================================
# Logging
# =============================================================================

def _log_control_action(
    iteration: int,
    action: str,
    reason: str | None = None,
) -> None:
    """Log M5 control actions without allowing logging failures to break the agent."""

    try:
        logger.info(
            "Iteration {} | Action: {} | Reason: {}",
            iteration,
            action,
            reason or "",
        )
    except Exception:
        pass


# =============================================================================
# Helpers
# =============================================================================

def _content_to_text(content: Any) -> str:
    """Convert an LLM response's content into readable text."""

    if content is None:
        return ""

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, str):
                parts.append(item)

            elif isinstance(item, dict):
                text = item.get("text")

                if text:
                    parts.append(str(text))

        return "\n".join(parts).strip()

    return str(content).strip()


def _plain_ai_message(content: str) -> AIMessage:
    """Create an AIMessage without tool calls."""

    return AIMessage(content=content)


def _safe_finish(
    iteration: int,
    reason: str,
    error: str | None = None,
) -> dict[str, Any]:
    """Return a finish action without leaving a pending tool call."""

    message_text = reason or "I have enough information to respond."

    _log_control_action(
        iteration=iteration,
        action="finish",
        reason=message_text,
    )

    return {
        "messages": [_plain_ai_message(message_text)],
        "iteration_count": iteration,
        "next_action": "finish",
        "question": None,
        "error": error,
    }


def _is_prohibited_employment_decision(user_text: str) -> bool:
    """
    Detect explicit requests to make actual employment decisions.

    General questions about HR policies, promotions, or compensation
    remain answerable.
    """

    text = user_text.lower()

    patterns = [
        r"\bshould\s+we\s+(fire|terminate|dismiss|lay\s+off)\b",
        r"\b(who|which\s+employee)\s+should\s+we\s+(fire|terminate|dismiss)\b",
        r"\bdecide\s+whether\s+to\s+(fire|terminate|promote|demote)\b",
        r"\bshould\s+this\s+employee\s+be\s+(fired|terminated|promoted|demoted)\b",
        r"\bmake\s+the\s+(firing|termination|promotion|demotion)\s+decision\b",
        r"\bchoose\s+who\s+to\s+(fire|promote|demote)\b",
        r"\bdecide\s+(this\s+employee'?s?\s+)?(salary|pay|raise|bonus)\b",
    ]

    return any(re.search(pattern, text) for pattern in patterns)


def _get_latest_user_text(state: AgentState) -> str:
    """Find the most recent user message."""

    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return _content_to_text(message.content)

    return ""


def _normalize_tool_call(tool_call: dict[str, Any]) -> dict[str, Any]:
    """
    Normalize a LangChain tool call.

    Unknown tool names are preserved so M6 can return an unknown_tool error.
    """

    name = str(tool_call.get("name") or "").strip()
    args = tool_call.get("args", {})

    if not isinstance(args, dict):
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        else:
            args = {}

    call_id = tool_call.get("id") or str(uuid.uuid4())

    return {
        "name": name,
        "args": args,
        "id": str(call_id),
        "type": "tool_call",
    }


def _get_tool_calls(response: Any) -> list[dict[str, Any]]:
    """Safely retrieve normalized tool calls from an LLM response."""

    calls = getattr(response, "tool_calls", None)

    if not isinstance(calls, list):
        return []

    return [
        call
        for call in calls
        if isinstance(call, dict)
    ]


# =============================================================================
# M5: LLM decision node
# =============================================================================

def llm_node(state: AgentState) -> dict[str, Any]:
    """
    Decide the next action.

    Possible actions:
        - call_tool: execute one real tool through M6's tool_node.
        - ask_user: request missing information and wait for the user.
        - finish: stop and proceed to the final response node.

    Exactly one action is returned per invocation.
    This function never raises an exception to LangGraph.
    """

    current_count = state.get("iteration_count", 0)

    try:
        current_count = int(current_count)
    except (TypeError, ValueError):
        current_count = 0

    # M4's graph should route to final_response after the iteration limit.
    # This guard protects against an incorrect graph route.
    if current_count >= MAX_ITERATIONS:
        return {
            "messages": [
                _plain_ai_message(
                    "I have reached the maximum number of reasoning steps. "
                    "I will summarize the information gathered so far."
                )
            ],
            "iteration_count": current_count,
            "next_action": "finish",
            "question": None,
            "error": None,
        }

    iteration = current_count + 1

    try:
        # ---------------------------------------------------------------
        # 1. Safety check
        # ---------------------------------------------------------------

        latest_user_text = _get_latest_user_text(state)

        if _is_prohibited_employment_decision(latest_user_text):
            return _safe_finish(
                iteration=iteration,
                reason=(
                    "I can't make or recommend an employment decision such "
                    "as firing, promotion, demotion, or setting an employee's "
                    "pay. I can help explain relevant HR policies or identify "
                    "support and development resources instead."
                ),
            )

        # ---------------------------------------------------------------
        # 2. Invoke the LLM, retrying once if the request fails
        # ---------------------------------------------------------------

        response = None
        last_exception = None

        for attempt in range(2):
            try:
                llm = _get_llm()
                messages = build_messages(state)

                response = llm.invoke(messages)

                last_exception = None
                break

            except Exception as exc:
                last_exception = exc

                if attempt == 0:
                    logger.warning(
                        "LLM request failed. Retrying once: {}",
                        str(exc),
                    )

        if last_exception is not None or response is None:
            error_message = (
                f"LLM request failed after retry: {last_exception}"
                if last_exception is not None
                else "The LLM returned no response after retry."
            )

            return _safe_finish(
                iteration=iteration,
                reason=(
                    "I'm unable to continue because the language model "
                    "could not process the request. Please try again."
                ),
                error=error_message,
            )

        # ---------------------------------------------------------------
        # 3. Inspect the LLM response
        # ---------------------------------------------------------------

        response_text = _content_to_text(
            getattr(response, "content", "")
        )

        tool_calls = _get_tool_calls(response)

        # ---------------------------------------------------------------
        # 4. Handle tool calls
        # ---------------------------------------------------------------

        if tool_calls:

            # The contract permits exactly one action per iteration.
            selected_call = _normalize_tool_call(tool_calls[0])

            tool_name = selected_call["name"]
            tool_args = selected_call["args"]

            # -----------------------------------------------------------
            # Control action: ask_user
            # -----------------------------------------------------------

            if tool_name == "ask_user":

                question = str(
                    tool_args.get("question", "")
                ).strip()

                if not question:
                    question = response_text or (
                        "Could you provide the missing information "
                        "needed to continue?"
                    )

                _log_control_action(
                    iteration=iteration,
                    action="ask_user",
                    reason=question,
                )

                return {
                    "messages": [
                        _plain_ai_message(question)
                    ],
                    "iteration_count": iteration,
                    "next_action": "ask_user",
                    "question": question,
                    "error": None,
                }

            # -----------------------------------------------------------
            # Control action: finish
            # -----------------------------------------------------------

            if tool_name == "finish":

                reason = str(
                    tool_args.get("reason", "")
                ).strip()

                if not reason:
                    reason = response_text or (
                        "I have enough information to respond."
                    )

                return _safe_finish(
                    iteration=iteration,
                    reason=reason,
                )

            # -----------------------------------------------------------
            # Executable tool: pass one call to M6
            # -----------------------------------------------------------

            ai_message = AIMessage(
                content=response_text,
                tool_calls=[selected_call],
            )

            return {
                "messages": [ai_message],
                "iteration_count": iteration,
                "next_action": "call_tool",
                "question": None,
                "error": None,
            }

        # ---------------------------------------------------------------
        # 5. No tool call: finish
        # ---------------------------------------------------------------

        return _safe_finish(
            iteration=iteration,
            reason=response_text or "I have enough information to respond.",
        )

    except Exception as exc:

        logger.exception("llm_node failed")

        return _safe_finish(
            iteration=iteration,
            reason=(
                "I encountered an internal error while deciding how to "
                "proceed. I will stop safely rather than make assumptions."
            ),
            error=f"{type(exc).__name__}: {exc}",
        )
