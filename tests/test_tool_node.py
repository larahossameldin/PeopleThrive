"""Tool Node (no model, no ChromaDB, no Neo4j - tools are faked).
Run : python -m pytest tests/test_tool_node.py -v
"""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import agent.tool_node as tn
from agent.tools import ToolSpec


# ---------- helpers ----------
def make_spec(name="search_hr_documents", required=("query",)):
    return ToolSpec(
        name=name,
        description="fake",
        input_schema={"type": "object", "properties": {}, "required": list(required)},
        func=lambda args: {},
    )


@pytest.fixture
def fake_env(monkeypatch):
    """Fake registry + recorder for log_iteration. Returns a dict."""
    env = {
        "result": {"status": "ok"},   # what the fake tool returns (or an Exception to raise)
        "specs": {"search_hr_documents": make_spec()},
        "logs": [],
    }

    def fake_get_tool(name):
        return env["specs"].get(name)

    def fake_run(name, args):
        if isinstance(env["result"], Exception):
            raise env["result"]
        return env["result"]

    def fake_log(**kwargs):
        env["logs"].append(kwargs)

    monkeypatch.setattr(tn, "get_tool", fake_get_tool)
    monkeypatch.setattr(tn, "run_registered_tool", fake_run)
    monkeypatch.setattr(tn, "log_iteration", fake_log)
    return env


def state_with_calls(calls, tool_results=None, iteration=1):
    return {
        "messages": [HumanMessage(content="question"), AIMessage(content="", tool_calls=calls)],
        "tool_results": tool_results or [],
        "iteration_count": iteration,
        "next_action": "call_tool",
        "question": None,
        "status": "running",
        "final_answer": None,
        "error": None,
    }


def one_call(name="search_hr_documents", args=None, call_id="call-1"):
    return [{"name": name, "args": {"query": "overtime"} if args is None else args, "id": call_id}]


# ---------- run_tool_safely ----------
def test_ok_result(fake_env):
    fake_env["result"] = {"status": "ok", "results": [1], "sources": ["doc.md"]}
    env = tn.run_tool_safely("search_hr_documents", {"query": "x"})
    assert env["ok"] is True
    assert env["tool"] == "search_hr_documents"
    assert env["data"]["results"] == [1]
    assert env["sources"] == ["doc.md"]
    assert env["error"] is None


@pytest.mark.parametrize("status", ["needs_more_info", "not_found", "refused"])
def test_readable_statuses_are_ok_true(fake_env, status):
    fake_env["result"] = {"status": status, "questions_to_ask": ["job role?"]}
    env = tn.run_tool_safely("search_hr_documents", {"query": "x"})
    assert env["ok"] is True
    assert env["data"]["status"] == status
    assert env["data"]["questions_to_ask"] == ["job role?"]
    assert env["sources"] == []


def test_result_without_status_is_ok(fake_env):
    fake_env["result"] = {"something": 1}
    env = tn.run_tool_safely("search_hr_documents", {"query": "x"})
    assert env["ok"] is True
    assert env["data"] == {"something": 1}


def test_error_result_keeps_code_and_details(fake_env):
    fake_env["result"] = {
        "status": "error",
        "error_code": "model_not_found",
        "message": "no model",
        "details": ["JobSatisfaction: must be 1-4"],
    }
    env = tn.run_tool_safely("search_hr_documents", {"query": "x"})
    assert env["ok"] is False
    assert env["data"] is None
    assert env["error"]["code"] == "model_not_found"
    assert env["error"]["message"] == "no model"
    assert env["error"]["details"] == ["JobSatisfaction: must be 1-4"]


def test_tool_failure_code_is_renamed(fake_env):
    fake_env["result"] = {"status": "error", "error_code": "tool_failure", "message": "boom"}
    env = tn.run_tool_safely("search_hr_documents", {"query": "x"})
    assert env["error"]["code"] == "tool_failed"


def test_error_without_code_becomes_tool_failed(fake_env):
    fake_env["result"] = {"status": "error", "message": "Neo4j unavailable"}
    env = tn.run_tool_safely("search_hr_documents", {"query": "x"})
    assert env["ok"] is False
    assert env["error"]["code"] == "tool_failed"
    assert env["error"]["message"] == "Neo4j unavailable"


def test_graph_invalid_input_status(fake_env):
    fake_env["result"] = {"status": "invalid_input", "message": "name is required"}
    env = tn.run_tool_safely("search_hr_documents", {"query": "x"})
    assert env["ok"] is False
    assert env["error"]["code"] == "invalid_input"
    assert env["error"]["message"] == "name is required"


def test_unknown_tool(fake_env):
    env = tn.run_tool_safely("does_not_exist", {})
    assert env["ok"] is False
    assert env["error"]["code"] == "unknown_tool"


def test_missing_required_argument(fake_env):
    env = tn.run_tool_safely("search_hr_documents", {})
    assert env["ok"] is False
    assert env["error"]["code"] == "invalid_input"
    assert "query" in env["error"]["message"]


def test_empty_required_argument(fake_env):
    env = tn.run_tool_safely("search_hr_documents", {"query": ""})
    assert env["error"]["code"] == "invalid_input"


def test_zero_is_a_real_value(fake_env):
    fake_env["specs"]["search_hr_documents"] = make_spec(required=("count",))
    fake_env["result"] = {"status": "ok"}
    env = tn.run_tool_safely("search_hr_documents", {"count": 0})
    assert env["ok"] is True


def test_args_not_a_dict(fake_env):
    env = tn.run_tool_safely("search_hr_documents", "not a dict")
    assert env["ok"] is False
    assert env["error"]["code"] == "invalid_input"


def test_tool_returns_non_dict(fake_env):
    fake_env["result"] = "text"
    env = tn.run_tool_safely("search_hr_documents", {"query": "x"})
    assert env["ok"] is False
    assert env["error"]["code"] == "tool_failed"


def test_exception_never_escapes(fake_env):
    fake_env["result"] = RuntimeError("boom")
    env = tn.run_tool_safely("search_hr_documents", {"query": "x"})
    assert env["ok"] is False
    assert env["error"]["code"] == "tool_failed"
    assert "boom" in env["error"]["message"]


def test_registry_exception_never_escapes(monkeypatch):
    def broken(name):
        raise FileNotFoundError("model missing")

    monkeypatch.setattr(tn, "get_tool", broken)
    env = tn.run_tool_safely("predict_attrition_risk", {"employee": {"a": 1}})
    assert env["ok"] is False
    assert env["error"]["code"] == "tool_failed"


# ---------- tool_node ----------
def test_tool_node_normal(fake_env):
    fake_env["result"] = {"status": "ok", "sources": ["a.md"]}
    state = state_with_calls(one_call(), tool_results=[{"old": True}], iteration=2)

    update = tn.tool_node(state)

    assert len(update["messages"]) == 1
    message = update["messages"][0]
    assert isinstance(message, ToolMessage)
    assert message.tool_call_id == "call-1"

    envelope = json.loads(message.content)
    assert envelope["ok"] is True
    assert envelope["tool"] == "search_hr_documents"

    assert len(update["tool_results"]) == 2
    assert update["tool_results"][0] == {"old": True}
    assert update["tool_results"][1] == envelope
    assert state["tool_results"] == [{"old": True}]  # input state is not changed

    assert len(fake_env["logs"]) == 1
    log = fake_env["logs"][0]
    assert log["iteration"] == 2
    assert log["action"] == "search_hr_documents"
    assert log["tool_input"] == {"query": "overtime"}
    assert log["tool_output"] == envelope


def test_tool_node_failed_tool_still_answers_the_call(fake_env):
    fake_env["result"] = RuntimeError("boom")
    update = tn.tool_node(state_with_calls(one_call()))

    assert len(update["messages"]) == 1
    assert update["messages"][0].tool_call_id == "call-1"
    assert json.loads(update["messages"][0].content)["ok"] is False
    assert update["tool_results"][-1]["error"]["code"] == "tool_failed"
    assert len(fake_env["logs"]) == 1


def test_tool_node_unknown_tool(fake_env):
    update = tn.tool_node(state_with_calls(one_call(name="made_up")))
    assert update["tool_results"][-1]["error"]["code"] == "unknown_tool"
    assert update["messages"][0].tool_call_id == "call-1"


def test_tool_node_no_tool_call(fake_env):
    state = state_with_calls(one_call())
    state["messages"] = [HumanMessage(content="hi"), AIMessage(content="just text")]

    update = tn.tool_node(state)

    assert update["messages"] == []
    assert len(update["tool_results"]) == 1
    assert update["tool_results"][0]["ok"] is False
    assert update["tool_results"][0]["error"]["code"] == "tool_failed"
    assert len(fake_env["logs"]) == 1


def test_tool_node_ignores_already_answered_calls(fake_env):
    state = state_with_calls(one_call())
    state["messages"].append(ToolMessage(content="{}", tool_call_id="call-1"))

    update = tn.tool_node(state)

    assert update["messages"] == []
    assert update["tool_results"][-1]["error"]["code"] == "tool_failed"


def test_tool_node_two_calls_both_answered(fake_env):
    fake_env["result"] = {"status": "ok"}
    calls = one_call(call_id="id-1") + one_call(call_id="id-2")

    update = tn.tool_node(state_with_calls(calls))

    assert [m.tool_call_id for m in update["messages"]] == ["id-1", "id-2"]
    assert json.loads(update["messages"][0].content)["ok"] is True
    assert json.loads(update["messages"][1].content)["ok"] is False
    assert len(update["tool_results"]) == 1
    assert len(fake_env["logs"]) == 1


def test_tool_node_passes_reason_from_message_text(fake_env):
    state = state_with_calls(one_call())
    state["messages"][-1] = AIMessage(
        content="I need the policy text", tool_calls=one_call()
    )
    tn.tool_node(state)
    assert fake_env["logs"][0]["reason"] == "I need the policy text"