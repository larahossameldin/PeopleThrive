"""
The Tool Node
    1.Runs(executes) the tool the LLM asked for
    2.wraps the result in the shared envelope 
    3.logs the iteration(iteration= one cycle of the agent)
    4.hands one ToolMessage back to the graph
    
    Envelope: {
        "tool": str, "ok":bool, "data": dict|None,
        "sources":list, "error":{"code","message","details"}|None
    }   
    
    Error codes used here: unknown_tool, invalid_input, tool_failed
"""
from __future__ import annotations
import json
from typing import Any
from langchain_core.messages import AIMessage, HumanMessage,ToolMessage
from agent.state import AgentState
from agent.tools import get_tool, run_registered_tool
from utils.logging import log_iteration

_OK_STATUSES={"ok", "needs_more_info", "not_found", "refused"}

import numpy as np


def _to_python_types(value: Any) -> Any:
    """Recursively convert NumPy values into native Python types."""

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, dict):
        return {
            key: _to_python_types(val)
            for key, val in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_to_python_types(item) for item in value]

    return value

#ENVELOPE HELPERS#################################
def _error_envelope(tool:str,code:str,message:str,details:Any=None,)-> dict[str,Any]:
    return{
        "tool" : tool,
        "ok" : False,
        "data": None,
        "sources" :[],
        "error" : {"code": code, "message": message, "details": details},
    }
    
def _to_envelope(tool: str, result: Any)-> dict[str,Any]:
    """Convert a raw tool result dictionary into the shared envelope"""
    if not isinstance(result,dict):
        return _error_envelope(tool, "tool_failed","The tool returned an unexpected result")
    
    status= result.get("status")
    if status== "invalid_input":
        return _error_envelope(tool, "invalid_input", 
                            str(result.get("message") or "Invalid tool input."), result.get("details"),)

    if status == "error" :
        code= str(result.get("error_code") or "tool_failed")
        if code == "tool_failure":
            code= "tool_failed"
        return _error_envelope(tool,code,str(result.get("message")or "The tool failed."), result.get("details"),)
    
    sources= result.get("sources")
    
    return{
        "tool": tool,
        "ok" : True,
        "data": result,
        "sources": sources if isinstance(sources, list) else [],
        "error": None,
    }
    
def _is_empty(value: Any) ->bool:
    """None, empty text, empty list and empty dict are missing values, 
    but 0 and false are real values"""
    if value is None: 
        return True
    if isinstance(value, (str,list,dict,tuple,set)) and len(value)==0 :
        return True
    return False

# RUN TOOL (SAFE) ##################################################
def run_tool_safely(name: str, args: dict)-> dict:
    """Run one tool and return the result envelope"""
    tool_name =str(name)
    try:
        spec= get_tool(name)
        if spec is None:
            return _error_envelope(tool_name, "unknown_tool", f"Unknown tool '{tool_name}'.")
        if not isinstance(args, dict):
            return _error_envelope(tool_name, "invalid_input", "Tool arguments must be a dictionary.")
        
        required= (spec.input_schema or {}).get("required", []) or []
        missing= [field for field in required if _is_empty(args.get(field))]
        if missing:
            return _error_envelope(tool_name, "invalid_input",
                                f"Missing required argument(s): {', '.join(missing)}."
                                ,{"missing": missing})
        
        result= run_registered_tool(name, args)
        return _to_envelope(tool_name, result)
    
    except Exception as e:
        return _error_envelope(tool_name, "tool_failed",
                            f"The tool failed unexpectedly: {type(e).__name__}: {e}")
        
        
        
#TOOL NODE ##########################################

def _find_tool_calls(messages: list) -> tuple[list[dict], str | None]:
    """Return (tool calls, text of the AIMessage that made them).

    Looks at the newest messages first and stops at a HumanMessage or a
    ToolMessage (calls before those were already answered)."""
    for message in reversed(messages or []):
        if isinstance(message, (HumanMessage, ToolMessage)):
            break
        if isinstance(message, AIMessage) and message.tool_calls:
            text = message.content if isinstance(message.content, str) else None
            return list(message.tool_calls), (text or None)
    return [], None


def _tool_message(envelope: dict[str, Any], call_id: str, name: str) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(envelope, ensure_ascii=False, default=str),
        tool_call_id=call_id,
        name=name,
    )


def tool_node(state: AgentState) -> dict:
    """Graph node: execute the tool call the LLM made.

    Returns a partial state update:
      messages     -> exactly one ToolMessage per tool call (same tool_call_id)
      tool_results -> the previous list plus the new envelope
    """
    previous = list(state.get("tool_results") or [])
    iteration = state.get("iteration_count", 0)

    calls, reason = _find_tool_calls(state.get("messages", []))

    #No tool call found: nothing to answer, so no ToolMessage (no id to match).
    if not calls:
        envelope = _error_envelope("unknown", "tool_failed", "No tool call found.")
        log_iteration(
            iteration=iteration,
            action="unknown",
            tool_input=None,
            tool_output=envelope,
            reason="No tool call found.",
        )
        return {"messages": [], "tool_results": previous + [envelope]}

    first = calls[0]
    name = first.get("name") or "unknown"
    args = first.get("args")
    call_id = str(first.get("id") or "")

    envelope = _to_python_types(run_tool_safely(name, args if args is not None else {}))

    log_iteration(
        iteration=iteration,
        action=name,
        tool_input=args,
        tool_output=envelope,
        reason=reason,
    )

    messages = [_tool_message(envelope, call_id, name)]


    for extra in calls[1:]:
        extra_name = extra.get("name") or "unknown"
        skipped = _error_envelope(
            extra_name,
            "tool_failed",
            "Skipped: only one tool call is run per iteration.",
        )
        messages.append(_tool_message(skipped, str(extra.get("id") or ""), extra_name))

    return {"messages": messages, "tool_results": previous + [envelope]}
