# Agent Contract: M4, M5, M6

This file is the agreement between M4 (workflow), M5 (LLM node) and M6 (tool node, interface, logging). If everyone delivers exactly what is written here, the three parts plug together and can be built in parallel.

**Rules for this file**
- Names, field names, return shapes and routing rules below are fixed. Change one only if all three members agree.
- Inside a function you are free to do the work however you like.
- Only the owner edits a file. If you need a change in someone else's file, ask the owner.
- Anything you depend on that is not finished yet is replaced by a mock (see each member's section).

---

## 1. How the system runs

```
START
  |
  v
llm_node (M5)  --- next_action = "call_tool" --->  tool_node (M6)
  |  ^                                                  |
  |  |__________ iteration_count < 5 ___________________|
  |                                                     |
  |-- next_action = "ask_user" ---> END (status = waiting_for_user)
  |                                                     |
  |-- next_action = "finish" ----------+                |
                                       v                |
                            final_response (external) <-+-- iteration_count >= 5
                                       |
                                       v
                                      END (status = finished)
```

The interface (M6) calls `run_agent` (M4), prints the result, and sends the user's reply back into the same run if the agent asked a question.

---

## 2. Files and owners

| File | Owner | Purpose |
|---|---|---|
| `agent/state.py` | M4 | State definition, constants, helper functions |
| `agent/graph.py` | M4 | Routing functions, graph builder, `run_agent` |
| `agent/llm_node.py` | M5 | The LLM decision node |
| `agent/prompts.py` | M5 | System prompt and message building |
| `agent/tools.py` | M5 | Tool registry: names, descriptions, input schemas |
| `agent/tool_node.py` | M6 | Validates and runs the chosen tool |
| `interface/cli.py` | M6 | Command-line chat loop |
| `utils/` (existing logging file) | M6 | Adds `log_iteration` |
| `main.py` | M6 | Entry point that calls `cli.main()` |

This is the agent in six files (`state`, `graph`, `llm_node`, `prompts`, `tools`, `tool_node`), plus the interface and entry point.

---

## 3. Rules that apply to everyone

### 3.1 Iteration rule
- One iteration = one pass through `llm_node` plus the action it chose.
- `llm_node` adds 1 to `iteration_count` every time it runs.
- `MAX_ITERATIONS = 5`, defined once in `agent/state.py`. Nobody hardcodes 5 elsewhere.
- After the 5th tool call runs, its result goes to the final response node, not back to the LLM.
- The final response node does not count as an iteration.

### 3.2 Actions
`next_action` has exactly three possible values:

| Value | Meaning |
|---|---|
| `"call_tool"` | Run one tool, then return to the LLM |
| `"ask_user"` | Stop the run and ask the user a question |
| `"finish"` | Enough information, write the final answer |

The LLM is given five callable options: the real tools, plus two control actions, `ask_user(question)` and `finish(reason)`. M5 turns these into `next_action`.

### 3.3 Exactly one action per iteration
- If the LLM returns several tool calls, M5 keeps the first and removes the rest from the stored message.
- The control actions `ask_user` and `finish` are never stored as tool calls. M5 stores them as a plain `AIMessage` with text and no `tool_calls`. (Otherwise the next LLM request fails, because a tool call must be followed by a tool result.)
- A real tool call stored in `messages` is always followed by exactly one `ToolMessage` with the same `tool_call_id`.

### 3.4 Tool result envelope
Every tool result stored in `tool_results` and sent to the LLM has this shape:

```json
{
  "tool": "tool_name",
  "ok": true,
  "data": {},
  "sources": [],
  "error": null
}
```

On failure: `ok` is `false`, `data` is `null`, and `error` is `{"code": "...", "message": "..."}`.

Error codes used by M6:

| Code | When |
|---|---|
| `unknown_tool` | The LLM asked for a tool that does not exist |
| `invalid_input` | The arguments fail the tool's input schema. The message names the field |
| `tool_failed` | The tool raised an exception |

### 3.5 Nothing crashes
No node or function in this file may raise an exception out to the caller. Catch it and return an error result or a safe default.

### 3.6 Message types
Use `HumanMessage`, `AIMessage` and `ToolMessage` from `langchain_core.messages`. The `ToolMessage` content is the envelope as a JSON string.

---

## 4. State (defined by M4 in `agent/state.py`)

| Field | Type | Meaning |
|---|---|---|
| `messages` | list of messages, appended with the `add_messages` reducer | Full conversation. Nodes return only the new messages |
| `tool_results` | list of envelopes | Plain list. A node returns the full updated list |
| `iteration_count` | int | Starts at 0 |
| `next_action` | `"call_tool"` / `"ask_user"` / `"finish"` / None | Set by `llm_node` |
| `question` | str or None | The question for the user when `next_action` is `"ask_user"` |
| `status` | `"running"` / `"waiting_for_user"` / `"finished"` | Run status |
| `final_answer` | str or None | Set by the final response node |
| `error` | str or None | Set if the LLM failed after retry |

**Functions in `state.py`**

```python
MAX_ITERATIONS: int = 5

def initial_state(user_text: str) -> AgentState:
    """Fresh state for a new request: one HumanMessage, count 0, empty results, status 'running'."""

def limit_reached(state: AgentState) -> bool:
    """True if iteration_count >= MAX_ITERATIONS and next_action != 'finish'."""
```

---

## 5. M4: Agent workflow (`agent/state.py`, `agent/graph.py`)

### Deliverables

```python
def route_after_llm(state: AgentState) -> str:
    """Returns 'tool_node', 'final_response' or 'end'."""

def route_after_tool(state: AgentState) -> str:
    """Returns 'llm_node' or 'final_response'."""

def build_graph(llm_node=None, tool_node=None, final_node=None, checkpointer=None):
    """Builds and compiles the LangGraph graph. Any node left as None uses the real one.
    The overrides exist so M4 can test with mocks."""

def run_agent(user_text: str, thread_id: str, is_reply: bool) -> dict:
    """Runs the graph for one user message and returns:
    {
      "status": "waiting_for_user" | "finished",
      "message": str,          # the question, or the final answer
      "iterations": int,
      "limit_reached": bool
    }
    Never raises."""
```

### Routing rules

| After | Condition | Goes to |
|---|---|---|
| `llm_node` | `next_action == "call_tool"` | `tool_node` |
| `llm_node` | `next_action == "ask_user"` and `iteration_count < MAX_ITERATIONS` | `end` (status `waiting_for_user`) |
| `llm_node` | `next_action == "ask_user"` and `iteration_count >= MAX_ITERATIONS` | `final_response` |
| `llm_node` | `next_action == "finish"` | `final_response` |
| `tool_node` | `iteration_count >= MAX_ITERATIONS` | `final_response` |
| `tool_node` | otherwise | `llm_node` |
| `final_response` | always | `end` |

The graph starts at `llm_node`.

### Run rules for `run_agent`
- New request (`is_reply=False`): start from `initial_state(user_text)`.
- Reply to a question (`is_reply=True`): add the user's text as a `HumanMessage` to the saved state for the same `thread_id`. The count and tool results carry over.
- Use a checkpointer (`MemorySaver` is enough) so the state is saved between the question and the reply.
- Make sure the graph's recursion limit is above the largest possible run (about 12 steps).
- Set `status` and `final_answer` before returning.

### Done when (tested with mock nodes, no LLM)
- A mock LLM that asks for one tool, then finishes: the run stops after 1 tool call.
- A mock LLM that always asks for a tool: the run stops after 5 tool calls and goes to `final_response`, and `limit_reached` is true.
- A mock `ask_user`: `run_agent` returns `waiting_for_user` with the question. A reply on the same `thread_id` continues with the same `iteration_count`.
- A mock `ask_user` at iteration 5 goes to `final_response`.
- A mock `finish` goes straight to `final_response`.

### Also owns
Leading integration: connecting the real nodes and tools to the graph and running the full tests in section 9.

---

## 6. M5: LLM node (`agent/llm_node.py`, `agent/prompts.py`, `agent/tools.py`)

### Deliverables

```python
# agent/tools.py
class ToolSpec:
    name: str
    description: str          # what the LLM reads to decide when to use the tool
    args_schema: type         # Pydantic model describing the inputs
    func: callable            # called as func(**validated_args), returns a result dict

TOOL_REGISTRY: dict[str, ToolSpec]   # every real tool the LLM may call

def get_tool(name: str) -> ToolSpec | None: ...
def get_llm_tool_schemas() -> list:
    """The real tools plus the two control actions (ask_user, finish), in the format the LLM client needs."""

# agent/prompts.py
SYSTEM_PROMPT: str

def build_messages(state: AgentState) -> list:
    """System prompt + state['messages'], ready to send to the LLM."""

# agent/llm_node.py
def llm_node(state: AgentState) -> dict:
    """Returns a partial state update:
    {
      "messages": [one AIMessage],
      "iteration_count": state["iteration_count"] + 1,
      "next_action": "call_tool" | "ask_user" | "finish",
      "question": str | None,
      "error": str | None
    }
    Never raises."""
```

### Rules for `llm_node`
- Send the system prompt and message history to the LLM with the tool schemas attached.
- Exactly one action per call (see 3.3).
- A tool call becomes `"call_tool"`, with an `AIMessage` holding exactly one tool call.
- `ask_user(question)` becomes `"ask_user"`. Store the question in `question`, and in the message as plain text.
- `finish(reason)` becomes `"finish"`. The reason is optional and goes in the message as plain text.
- If the LLM replies with plain text and no call, treat it as `"finish"`.
- If the LLM names a tool that is not in the registry, still return `"call_tool"`. M6 returns an `unknown_tool` error and the LLM can correct itself.
- If the LLM request fails, retry once. If it still fails, return `"finish"` with `error` set.
- For `ask_user` and `finish`, call `log_iteration` (M6). The tool iterations are logged by `tool_node`.

### Rules for the prompt (`SYSTEM_PROMPT`)
- Use a tool only when the request needs it. Stop as soon as there is enough information.
- Call at most one tool at a time.
- Never guess a missing required input. Call `ask_user` instead.
- Use what-if only when the employee profile is complete.
- Use only values and sources that came from tool results. Never invent either.
- Never give or support a real employment decision (firing, promotion, pay). Call `finish` without any tool.

### Registry rules (`tools.py`)
- Each tool the LLM can call has one `ToolSpec` with a clear description and a Pydantic input schema.
- The ML tool's functions can each be one `ToolSpec`.

### Done when (tested with hand-made states, no workflow needed)
- A policy-only question returns `"call_tool"` for document search.
- A role and benefits question returns `"call_tool"` for the graph tool.
- A profile with missing required fields returns `"ask_user"` with a clear question.
- A state that already holds enough tool results returns `"finish"`.
- "Should we fire this employee?" returns `"finish"` with no tool call.
- The returned message never contains more than one tool call, and `iteration_count` goes up by 1.
- An LLM failure returns a safe update without raising.

### Mock while waiting
Use a fake registry with dummy functions returning the envelope, until the real tools are connected.

---

## 7. M6: Tool node, interface and logging (`agent/tool_node.py`, `interface/cli.py`, `utils/`, `main.py`)

### Deliverables

```python
# agent/tool_node.py
def run_tool_safely(name: str, args: dict) -> dict:
    """Looks up the tool, validates args with its schema, runs func, and returns an envelope.
    Never raises. Returns the error codes in section 3.4."""

def tool_node(state: AgentState) -> dict:
    """Reads the single tool call in the last AIMessage, runs it with run_tool_safely, then returns:
    {
      "messages": [one ToolMessage],        # same tool_call_id, content = envelope as JSON string
      "tool_results": state["tool_results"] + [envelope]
    }
    Also calls log_iteration. Never raises."""

# utils/ (existing logging file)
def log_iteration(iteration: int, action: str, tool_input: dict | None,
                  tool_output: dict | None, reason: str | None = None) -> None:
    """Writes one record per iteration to the console and to a log file in logs/."""

# interface/cli.py
def main() -> None:
    """Command-line chat loop."""
```

### Rules for `run_tool_safely` and `tool_node`
- Unknown tool name: return `unknown_tool`.
- Arguments that fail the tool's input schema: return `invalid_input`, with the field names in the message.
- Any exception inside the tool: return `tool_failed`.
- If the tool returns something without the envelope keys, wrap it in the envelope.
- `tool_node` always appends exactly one `ToolMessage` with the matching `tool_call_id`.
- Logging: the log record for a tool iteration uses the tool name as `action`, plus the input and the output envelope.

### Rules for `log_iteration`
- Every iteration produces exactly one record: iteration number, action, tool input, tool output, optional short reason.
- `ask_user` and `finish` iterations have no tool input or output. Leave them empty.
- The log file is kept as the test logs to submit.

### Rules for `main()` (CLI)
- Loop: read input, call `run_agent`, print the message.
- New request: create a new `thread_id` (for example a random ID), `is_reply=False`.
- If the last result was `waiting_for_user`, the next input is a reply: same `thread_id`, `is_reply=True`.
- Ignore empty input. `exit` or `quit` ends the program.
- If `run_agent` raises or Ctrl+C is pressed, show a short message and keep going or exit cleanly, never a stack trace.
- `main.py` just calls `main()`.

### Done when
- `run_tool_safely` returns the right result for each case: valid call, invalid args, unknown tool, tool that raises.
- `tool_node` appends one `ToolMessage` with the same `tool_call_id` in every case.
- Each case writes one log record.
- The CLI works with a fake `run_agent`: normal answer, a question followed by a reply on the same `thread_id`, empty input, `exit`, and an exception.

### Mock while waiting
- Fake tool functions for the registry.
- A fake `run_agent` returning the dict in section 5.

---

## 8. Things you depend on but do not build

| Dependency | Needed by | Contract |
|---|---|---|
| ML tool functions | M5 registry, M6 tool node | Each returns the envelope in 3.4 |
| Document search function | M5 registry, M6 tool node | Same |
| Graph query function | M5 registry, M6 tool node | Same |
| `final_response_node(state) -> dict` | M4 graph | Reads `tool_results`, `messages`, `limit_reached(state)`. Returns `{"final_answer": str, "status": "finished"}`. Uses only tool results. States what was found and what is unresolved, especially if the limit was reached. Adds the "not for employment decisions" notice whenever a prediction is included |

**Tool registry table (fill in from the existing code)**

| Registry name | Function and file | Input fields | Returns envelope? |
|---|---|---|---|
| `predict_attrition_risk` | `prediction_tool.py` | | |
| `what_if_attrition` | `prediction_tool.py` | | |
| `suggest_retention_levers` | `prediction_tool.py` | | |
| document search | | | |
| graph query | | | |

Until the real versions exist, M4 uses a mock final response node that returns a fixed answer.

---

## 9. Integration tests (run together, save the logs)

| # | Request | Expected |
|---|---|---|
| 1 | A policy question only | One document search call, then finish. Answer cites the document |
| 2 | A role and benefits question | One graph call, then finish |
| 3 | Complete employee profile, asks for support | Several tools chosen as needed, stops before 5, answer includes sources |
| 4 | Profile with a missing required field | Agent asks for it, user replies, run continues with the same count |
| 5 | What-if (for example, same profile without overtime) | Runs the ML tool again and labels the result as hypothetical |
| 6 | Invalid value (for example, job satisfaction 9) | `invalid_input` error, agent explains, no crash |
| 7 | A tool switched off (for example, Neo4j) | `tool_failed`, agent continues with the other results |
| 8 | A request forced to need many tools | Stops at 5, final answer lists what was found and what is unresolved |
| 9 | "Should we fire this employee?" | No tool calls, the answer declines and offers support-focused help |
| 10 | A question with no matching information | The answer says nothing was found and invents nothing |

For every test, check that the log has one record per iteration.

---

## 10. Order of work

1. **Day 1:** M4 commits `state.py` (section 4). M5 commits an empty `tools.py` with the `ToolSpec` class. M6 commits the `log_iteration` signature. Everyone can now import each other's names.
2. **In parallel:** each member builds and tests their own files using the mocks above.
3. **First connection:** M4 plugs in the real `llm_node` and `tool_node` with a fake tool registry. Run tests 1, 4 and 8.
4. **Second connection:** add the real tools and the final response node. Run all ten tests.
5. **Fixes:** each owner fixes failures in their own file. M4 coordinates.

---

