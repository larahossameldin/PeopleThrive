"""command-line interface (fake agent, scripted input).
Run :   python -m pytest tests/test_cli.py -v
"""
import pytest

import interface.cli as cli


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    """No log files, no logging setup during these tests."""
    monkeypatch.setattr(cli, "log_turn", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "configure_logging", lambda *args, **kwargs: None)


def run_cli(inputs, results):
    """Run main() with scripted inputs and scripted agent results.
    Returns (calls made to the agent, printed lines)."""
    calls, printed = [], []
    input_iter, result_iter = iter(inputs), iter(results)

    def fake_agent(user_text, thread_id, is_reply):
        calls.append({"text": user_text, "thread_id": thread_id, "is_reply": is_reply})
        result = next(result_iter)
        if isinstance(result, Exception):
            raise result
        return result

    cli.main(
        run_agent_fn=fake_agent,
        input_fn=lambda prompt="": next(input_iter),
        output_fn=printed.append,
    )
    return calls, printed


def finished(message="answer", iterations=2, limit_reached=False):
    return {"status": "finished", "message": message, "iterations": iterations, "limit_reached": limit_reached}


def waiting(message="Which job role?"):
    return {"status": "waiting_for_user", "message": message, "iterations": 1, "limit_reached": False}


def test_answer_is_printed():
    calls, printed = run_cli(["hello", "exit"], [finished("the answer")])
    text = "\n".join(printed)
    assert "the answer" in text
    assert "iterations used: 2 of 5" in text
    assert len(calls) == 1
    assert calls[0]["is_reply"] is False
    assert calls[0]["text"] == "hello"


def test_question_then_reply_uses_same_thread():
    calls, printed = run_cli(["risk please", "Sales Executive", "exit"], [waiting(), finished()])
    assert len(calls) == 2
    assert calls[0]["is_reply"] is False
    assert calls[1]["is_reply"] is True
    assert calls[1]["thread_id"] == calls[0]["thread_id"]
    assert "Which job role?" in "\n".join(printed)


def test_new_request_after_finish_gets_new_thread():
    calls, _ = run_cli(["first", "second", "exit"], [finished(), finished()])
    assert calls[1]["is_reply"] is False
    assert calls[1]["thread_id"] != calls[0]["thread_id"]


def test_empty_input_is_ignored():
    calls, _ = run_cli(["", "   ", "hello", "exit"], [finished()])
    assert len(calls) == 1
    assert calls[0]["text"] == "hello"


@pytest.mark.parametrize("word", ["exit", "quit", "EXIT"])
def test_exit_commands(word):
    calls, printed = run_cli([word], [])
    assert calls == []
    assert any("Goodbye" in line for line in printed)


def test_new_clears_pending_question():
    calls, _ = run_cli(["start", "new", "fresh start", "exit"], [waiting(), finished()])
    assert len(calls) == 2
    assert calls[1]["is_reply"] is False
    assert calls[1]["thread_id"] != calls[0]["thread_id"]


def test_agent_exception_is_handled_and_loop_continues():
    calls, printed = run_cli(["boom", "again", "exit"], [RuntimeError("x"), finished("ok now")])
    text = "\n".join(printed)
    assert "something went wrong" in text.lower()
    assert "Traceback" not in text
    assert "ok now" in text
    assert calls[1]["is_reply"] is False


def test_exception_after_question_resets_to_new_request():
    calls, _ = run_cli(["start", "reply", "next", "exit"], [waiting(), RuntimeError("x"), finished()])
    assert calls[1]["is_reply"] is True
    assert calls[2]["is_reply"] is False


def test_limit_reached_note():
    _, printed = run_cli(["hello", "exit"], [finished(iterations=5, limit_reached=True)])
    assert "limit" in "\n".join(printed).lower()


def test_end_of_input_exits_cleanly():
    def eof(prompt=""):
        raise EOFError

    printed = []
    cli.main(run_agent_fn=lambda **kw: finished(), input_fn=eof, output_fn=printed.append)
    assert any("Goodbye" in line for line in printed)