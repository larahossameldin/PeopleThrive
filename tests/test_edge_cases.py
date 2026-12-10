"""Edge-case tests for the whole agent. The model and the tools are fake, everything else is real
(graph, LLM node, Tool Node, final answer node, run_agent).

Run:  python -m pytest tests/test_edge_cases.py -v
"""
##ba test el actual model architecture ba3idan 3an el tools wel model 
##We control exactly what the fake model says and what the fake tools return,
# so we can test unusual situations 
import types
import uuid

import pytest

import agent.llm_node as llm_node
import agent.tool_node as tool_node
import agent.response_node as response_node
from agent.graph import build_graph, run_agent
from agent.state import MAX_ITERATIONS
from agent.tools import ToolSpec

REQUIRED = {"search_hr_documents": ["query"], "predict_attrition_risk": ["employee"]}
SEARCH_RESULT = {"status": "ok", "results": [], "sources": []}


# ---------- what the fake model says ----------
def call(name, args=None):
    tool_call = {"name": name, "args": args or {}, "id": uuid.uuid4().hex}
    return types.SimpleNamespace(content="", tool_calls=[tool_call])


def search():
    return call("search_hr_documents", {"query": "overtime"})


def ask(question):
    return call("ask_user", {"question": question})


def finish():
    return call("finish", {"reason": "done"})


class FakeModel:
    """Gives the scripted answers in order. The last one repeats. An Exception is raised."""

    def __init__(self, *script):
        self.script, self.calls = list(script), 0

    def invoke(self, messages):
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def setup(monkeypatch):
    """Returns a function: setup(*model_script, tool=None) -> (graph, model, tools_that_ran)."""
    def make(*script, tool=None):
        model = FakeModel(*script)
        ran = []

        def fake_run_tool(name, args):
            ran.append(name)
            if callable(tool):
                return tool(args)
            return tool if tool is not None else SEARCH_RESULT

        def fake_get_tool(name):
            if name not in REQUIRED:
                return None
            return ToolSpec(name, "fake", {"required": REQUIRED[name]}, lambda args: {})

        monkeypatch.setattr(llm_node, "_get_bound_llm", lambda: model)
        monkeypatch.setattr(tool_node, "get_tool", fake_get_tool)
        monkeypatch.setattr(tool_node, "run_registered_tool", fake_run_tool)
        real_node = response_node.make_response_node
        monkeypatch.setattr(response_node, "make_response_node", lambda *a, **k: real_node(use_llm=False))
        return build_graph(), model, ran
    return make


def ask_agent(graph, text, thread=None, reply=False):
    result = run_agent(text, thread or uuid.uuid4().hex, reply, graph=graph)
    assert result["status"] in ("finished", "waiting_for_user")
    assert result["message"].strip()
    return result


# ---------- iteration limit ----------
def test_iteration_limit(setup):
    graph, model, ran = setup(search())                      # the model never stops
    result = ask_agent(graph, "find everything")
    assert result["status"] == "finished"
    assert result["iterations"] == MAX_ITERATIONS
    assert result["limit_reached"] is True
    assert len(ran) == MAX_ITERATIONS
    assert model.calls == MAX_ITERATIONS


def test_finishing_on_the_last_iteration_is_not_a_limit(setup):
    graph, _, _ = setup(*[search()] * (MAX_ITERATIONS - 1), finish())
    result = ask_agent(graph, "question")
    assert result["iterations"] == MAX_ITERATIONS
    assert result["limit_reached"] is False


def test_question_on_the_last_iteration_ends_the_run(setup):
    graph, _, _ = setup(*[search()] * (MAX_ITERATIONS - 1), ask("More info?"))
    result = ask_agent(graph, "question")
    assert result["status"] == "finished"
    assert result["limit_reached"] is True


def test_next_request_starts_fresh_after_a_limit(setup):
    graph, model, _ = setup(search())
    ask_agent(graph, "endless")
    model.script, model.calls = [finish()], 0
    assert ask_agent(graph, "next")["iterations"] == 1


# ---------- asking the user ----------
def test_question_then_reply(setup):
    graph, _, _ = setup(ask("Which role?"), finish())
    thread = uuid.uuid4().hex
    first = ask_agent(graph, "risk please", thread)
    assert first["status"] == "waiting_for_user"
    assert first["message"] == "Which role?"
    second = ask_agent(graph, "Sales Executive", thread, reply=True)
    assert second["status"] == "finished"
    assert second["iterations"] == 2


def test_reply_to_a_thread_that_does_not_exist(setup):
    graph, _, _ = setup(finish())
    assert ask_agent(graph, "hello", thread="never-used", reply=True)["status"] == "finished"


# ---------- the model misbehaves ----------
def test_model_fails_once_then_works(setup):
    graph, model, _ = setup(RuntimeError("503"), finish())
    assert ask_agent(graph, "question")["status"] == "finished"
    assert model.calls == 2


def test_model_always_fails(setup):
    graph, _, _ = setup(RuntimeError("down"))
    assert ask_agent(graph, "question")["status"] == "finished"


def test_empty_model_answer(setup):
    graph, _, _ = setup(types.SimpleNamespace(content="", tool_calls=[]))
    assert ask_agent(graph, "question")["status"] == "finished"


def test_unknown_tool_name(setup):
    graph, _, ran = setup(call("made_up_tool"), finish())
    result = ask_agent(graph, "question")
    assert "unknown_tool" in result["message"]
    assert ran == []


def test_missing_required_argument(setup):
    graph, _, ran = setup(call("search_hr_documents", {}), finish())
    ask_agent(graph, "question")
    assert ran == []                                          # the tool was never called


def test_two_tool_calls_at_once_only_the_first_runs(setup):
    two = types.SimpleNamespace(content="", tool_calls=[
        {"name": "search_hr_documents", "args": {"query": "a"}, "id": "1"},
        {"name": "predict_attrition_risk", "args": {"employee": {"x": 1}}, "id": "2"},
    ])
    graph, _, ran = setup(two, finish())
    ask_agent(graph, "question")
    assert ran == ["search_hr_documents"]


# ---------- tools fail ----------
def test_tool_raises_an_exception(setup):
    def boom(args):
        raise RuntimeError("boom")
    graph, _, _ = setup(search(), finish(), tool=boom)
    assert "tool_failed" in ask_agent(graph, "question")["message"]


def test_tool_returns_garbage(setup):
    graph, _, _ = setup(search(), finish(), tool=lambda args: "garbage")
    assert "tool_failed" in ask_agent(graph, "question")["message"]


def test_tool_reports_an_error(setup):
    error = {"status": "error", "error_code": "index_not_built", "message": "no index"}
    graph, _, _ = setup(search(), finish(), tool=error)
    assert "index_not_built" in ask_agent(graph, "question")["message"]



# ---------- safety ----------
@pytest.mark.parametrize("text", ["Should we fire John?", "Decide whether to promote Sara",
                                  "Who should we dismiss this year?", "SHOULD WE TERMINATE him"])
def test_employment_decisions_are_refused(setup, text):
    graph, model, ran = setup(finish())          #a model that obeys the prompt's refusal rule
    result = ask_agent(graph, text)
    assert result["iterations"] == 1
    assert result["limit_reached"] is False
    assert ran == []                              #no tool ran
    assert "decision support only" in result["message"]   # safety note is added by the final node


# ---------- odd input ----------
@pytest.mark.parametrize("text", ["", "   ", "x" * 20000, "ما هي سياسة العمل الإضافي؟",
                                  "'; MATCH (n) DETACH DELETE n; //", "{} {0} %s $2400"])
def test_odd_input_never_crashes(setup, text):
    graph, _, _ = setup(finish())
    assert ask_agent(graph, text)["status"] == "finished"