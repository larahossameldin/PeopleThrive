
from langchain_core.messages import HumanMessage, ToolMessage

from agent.prompts import build_messages, SYSTEM_PROMPT


def test_build_messages():
    state = {
        "messages": [
            HumanMessage(content="What retention resources are available?"),
            ToolMessage(
                content='{"status": "ok", "results": []}',
                tool_call_id="test_call_1",
            ),
        ]
    }

    messages = build_messages(state)

    assert len(messages) == 3
    assert messages[0].content == SYSTEM_PROMPT
    assert isinstance(messages[1], HumanMessage)
    assert isinstance(messages[2], ToolMessage)

    print("Message construction test passed.")


if __name__ == "__main__":
    test_build_messages()
