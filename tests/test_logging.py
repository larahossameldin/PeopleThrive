"""iteration and turn logs.
Run : python -m pytest tests/test_logging.py -v
"""
import json

import utils.logging as ulog


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_log_iteration_writes_one_json_line(tmp_path, monkeypatch):
    monkeypatch.setattr(ulog, "LOGS_DIR", tmp_path / "logs")

    ulog.log_iteration(
        iteration=2,
        action="search_hr_documents",
        tool_input={"query": "overtime"},
        tool_output={"ok": True},
        reason="need policy text",
    )

    records = read_lines(tmp_path / "logs" / "agent_iterations.jsonl")
    assert len(records) == 1
    record = records[0]
    assert record["iteration"] == 2
    assert record["action"] == "search_hr_documents"
    assert record["tool_input"] == {"query": "overtime"}
    assert record["tool_output"] == {"ok": True}
    assert record["reason"] == "need policy text"
    assert "timestamp" in record


def test_log_iteration_handles_non_ascii_and_unserializable(tmp_path, monkeypatch):
    monkeypatch.setattr(ulog, "LOGS_DIR", tmp_path / "logs")

    ulog.log_iteration(1, "x", {"text": "مرحبا"}, {"obj": object()})

    records = read_lines(tmp_path / "logs" / "agent_iterations.jsonl")
    assert len(records) == 1
    assert records[0]["tool_input"]["text"] == "مرحبا"


def test_log_iteration_appends_and_creates_folder(tmp_path, monkeypatch):
    logs_dir = tmp_path / "does" / "not" / "exist"
    monkeypatch.setattr(ulog, "LOGS_DIR", logs_dir)

    ulog.log_iteration(1, "a", {}, {})
    ulog.log_iteration(2, "b", {}, {})

    assert len(read_lines(logs_dir / "agent_iterations.jsonl")) == 2


def test_log_iteration_never_raises_on_write_failure(tmp_path, monkeypatch):
    blocker = tmp_path / "blocker"
    blocker.write_text("i am a file, not a folder")
    monkeypatch.setattr(ulog, "LOGS_DIR", blocker / "logs")  # cannot be created

    ulog.log_iteration(1, "a", {}, {})  # must not raise


def test_log_turn_writes_line(tmp_path, monkeypatch):
    monkeypatch.setattr(ulog, "LOGS_DIR", tmp_path / "logs")

    ulog.log_turn(
        "thread-1",
        "hello",
        {"status": "finished", "message": "answer", "iterations": 3, "limit_reached": False},
    )

    record = read_lines(tmp_path / "logs" / "agent_turns.jsonl")[0]
    assert record["thread_id"] == "thread-1"
    assert record["user_text"] == "hello"
    assert record["status"] == "finished"
    assert record["message"] == "answer"
    assert record["iterations"] == 3
    assert record["limit_reached"] is False


def test_log_turn_never_raises(tmp_path, monkeypatch):
    blocker = tmp_path / "blocker"
    blocker.write_text("file")
    monkeypatch.setattr(ulog, "LOGS_DIR", blocker / "logs")

    ulog.log_turn("t", "u", {"status": "finished"})
    ulog.log_turn("t", "u", None)