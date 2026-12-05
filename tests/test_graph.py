"""M4 tests: the workflow with MOCK nodes (no LLM, no tools, no network).
Run from the repo root:   python -m pytest tests/test_graph.py -v
"""
import json
import uuid

from langchain_core.messages import AIMessage, ToolMessage

from agent.graph import build_graph, route_after_llm, route_after_tool, run_agent
from agent.state import MAX_ITERATIONS, initial_state, limit_reached


# ---------- mock nodes that obey the contract ----------
def tool_call_msg(name="search_hr_documents", call_id=None):
    return AIMessage(content="", tool_calls=[{"name": name, "args": {"query": "x"}, "id": call_id or uuid.uuid4().hex}])


def mock_tool_node(state):
    call = state["messages"][-1].tool_calls[0]
    env = {"tool": call["name"], "ok": True, "data": {"status": "ok"}, "sources": [], "error": None}
    return {"messages": [ToolMessage(content=json.dumps(env), tool_call_id=call["id"])],
            "tool_results": state["tool_results"] + [env]}


def mock_final_node(state):
    return {"final_answer": f"FINAL after {len(state['tool_results'])} tool calls"}


def make_llm(script):
    """script = list of actions, one per iteration. Last one repeats."""
    def llm(state):
        i = state["iteration_count"]
        action = script[min(i, len(script) - 1)]
        base = {"iteration_count": i + 1, "next_action": action, "question": None, "error": None}
        if action == "call_tool":
            base["messages"] = [tool_call_msg()]
        elif action == "ask_user":
            base["question"] = "What is the job role?"
            base["messages"] = [AIMessage(content="What is the job role?")]
        else:
            base["messages"] = [AIMessage(content="done")]
        return base
    return llm


def graph_with(script):
    return build_graph(llm_node=make_llm(script), tool_node=mock_tool_node, final_node=mock_final_node)


def run(script, text="hi"):
    g = graph_with(script)
    return run_agent(text, thread_id=uuid.uuid4().hex, is_reply=False, graph=g)


# ---------- pure routing ----------
def test_routing_table():
    s = initial_state("x")
    assert route_after_llm({**s, "next_action": "call_tool"}) == "tool_node"
    assert route_after_llm({**s, "next_action": "finish"}) == "final_response"
    assert route_after_llm({**s, "next_action": "ask_user", "iteration_count": 2}) == "end"
    assert route_after_llm({**s, "next_action": "ask_user", "iteration_count": MAX_ITERATIONS}) == "final_response"
    assert route_after_llm({**s, "next_action": None}) == "final_response"
    assert route_after_tool({**s, "iteration_count": MAX_ITERATIONS - 1}) == "llm_node"
    assert route_after_tool({**s, "iteration_count": MAX_ITERATIONS}) == "final_response"


def test_limit_reached_helper():
    s = initial_state("x")
    assert limit_reached({**s, "iteration_count": 5, "next_action": "call_tool"})
    assert not limit_reached({**s, "iteration_count": 5, "next_action": "finish"})
    assert not limit_reached({**s, "iteration_count": 4, "next_action": "call_tool"})


# ---------- the five "done when" cases from the contract ----------
def test_one_tool_then_finish():
    r = run(["call_tool", "finish"])
    assert r["status"] == "finished" and r["iterations"] == 2
    assert "1 tool calls" in r["message"] and r["limit_reached"] is False


def test_always_tool_stops_at_five():
    r = run(["call_tool"])
    assert r["status"] == "finished" and r["iterations"] == 5
    assert "5 tool calls" in r["message"] and r["limit_reached"] is True


def test_ask_user_then_reply_keeps_count():
    g = graph_with(["ask_user", "call_tool", "finish"])
    tid = uuid.uuid4().hex
    r1 = run_agent("employee profile?", tid, is_reply=False, graph=g)
    assert r1["status"] == "waiting_for_user" and r1["message"] == "What is the job role?"
    assert r1["iterations"] == 1
    r2 = run_agent("lab technician", tid, is_reply=True, graph=g)
    assert r2["status"] == "finished"
    assert r2["iterations"] == 3          # 1 (ask) + 1 (tool) + 1 (finish): count carried over
    assert "1 tool calls" in r2["message"]


def test_ask_user_at_iteration_five_goes_to_final():
    r = run(["call_tool"] * 4 + ["ask_user"])
    assert r["status"] == "finished" and r["iterations"] == 5
    assert "4 tool calls" in r["message"] and r["limit_reached"] is True


def test_finish_goes_straight_to_final():
    r = run(["finish"])
    assert r["status"] == "finished" and r["iterations"] == 1
    assert "0 tool calls" in r["message"]


# ---------- "nothing crashes" ----------
def test_llm_node_exception_is_caught():
    def boom(state):
        raise RuntimeError("llm down")
    g = build_graph(llm_node=boom, tool_node=mock_tool_node, final_node=mock_final_node)
    r = run_agent("hi", uuid.uuid4().hex, False, graph=g)
    assert r["status"] == "finished"


def test_tool_node_exception_is_caught_and_loop_continues():
    def bad_tool(state):
        raise RuntimeError("neo4j off")
    g = build_graph(llm_node=make_llm(["call_tool", "finish"]), tool_node=bad_tool, final_node=mock_final_node)
    r = run_agent("hi", uuid.uuid4().hex, False, graph=g)
    assert r["status"] == "finished" and "1 tool calls" in r["message"]


def test_final_node_exception_is_caught():
    def bad_final(state):
        raise RuntimeError("oops")
    g = build_graph(llm_node=make_llm(["finish"]), tool_node=mock_tool_node, final_node=bad_final)
    r = run_agent("hi", uuid.uuid4().hex, False, graph=g)
    assert r["status"] == "finished" and "could not produce" in r["message"]
    
def test_safe_llm_node_returns_fallback_not_raises():
    from agent.graph import _safe_llm_node
    def boom(state):
        raise RuntimeError("llm down")
    out = _safe_llm_node(boom)({"iteration_count": 2})
    assert out["next_action"] == "finish"
    assert out["iteration_count"] == 3
    assert "RuntimeError" in out["error"]