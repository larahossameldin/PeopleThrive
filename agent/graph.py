import json
from typing import Any,Callable,Optional
from langchain_core.messages import AIMessage,HumanMessage,ToolMessage
from langgraph.checkpoint.memory import MemorySaver #checkpointer saves a snapshot of the state after every step,MemorySaver keeps those snapshots in the computer's RAM, in a dictionary
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END,START,StateGraph
from loguru import logger #what prints and records messages like "something crashed here", with the time, the level, and the file and line
from agent.state  import MAX_ITERATIONS,AgentState,initial_state,limit_reached 

RECURSION_LIMIT = 25
# Steps in the biggest possible run is about 12 (5x llm + 5x tool + final).
# 25 leaves plenty of room, so LangGraph's own limit never fires before ours.

def route_after_llm(state:AgentState)->str:
    #return tool node and final reponse or end
    action = state.get("next_action") #used .get 3shan mn 8irha lw fe none hidrb error fwshna
    if action == "call_tool":
        return "tool_node"
    if action == "ask_user":
        #no iteration left -> cannot wait for user , wrap up the response
        if state.get("iteration_count", 0) >= MAX_ITERATIONS:
            return "final_response"
        return "end" # mstnyen rad el user
    return "final_response" # "finish", None, or anything unexpected -> safest is to write the answer

def route_after_tool(state:AgentState)->str:
    #fe khyaren hna ya2ma yrg3 ll LLM aw yktb el final answer
    if state.get("iteration_count", 0) >= MAX_ITERATIONS:
        return "final_response"
    return "llm_node"

def _last_tool_call_id(state:AgentState)->Optional[str]: #used when the tool crashes. n3rf eh akher nyla called
    for msg in reversed(state.get("messages", [])): #walk the messages from newest to oldest
        calls = getattr(msg,"tool_calls", None) #only aimessage has tool attr ya req tool ya la, human doesnt so it gives none 3shan el get lw mn8yrha error 
        if calls:
            return calls[0].get("id")
        if isinstance(msg, HumanMessage): #mn elakher hn2ra el msgs fl loop mn elgdid lladim lhad ma nla2e human msg khlas ele ablaha de request tanya mlnash d3wa biha
            break
    return None 

def _safe_llm_node(fn:Callable)->Callable: #returns a safe fallback instead of killing the program lw llm_node crashed btrg3 el error hasal emta bl attributes
    def wrapped(state:AgentState)->dict:
        try:
            return fn(state)
        except Exception as exc:
            logger.exception("llm_node raised, finishing safely")
            return {
                "messages": [AIMessage(content="I hit an internal error and will summarise what I have.")],
                "iteration_count": state.get("iteration_count", 0) + 1,
                "next_action": "finish",
                "question": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return wrapped

def _safe_tool_node(fn: Callable) -> Callable: #nfs elshy2 bs m3 tool_node
    def wrapped(state: AgentState) -> dict:
        try:
            return fn(state)
        except Exception as exc: 
            logger.exception("tool_node raised; returning an error envelope")
            envelope = {
                "tool": "unknown", "ok": False, "data": None, "sources": [],
                "error": {"code": "tool_failed", "message": f"{type(exc).__name__}: {exc}"},
            }
            update: dict[str, Any] = {"tool_results": list(state.get("tool_results", [])) + [envelope]}
            call_id = _last_tool_call_id(state)
            if call_id:  # keep the "tool call is always followed by a ToolMessage" rule
                update["messages"] = [ToolMessage(content=json.dumps(envelope), tool_call_id=call_id)]
            return update
    return wrapped

def _safe_final_node(fn: Callable) -> Callable:
    def wrapped(state: AgentState) -> dict:
        try:
            out = fn(state) or {}
        except Exception as exc:  # noqa: BLE001
            logger.exception("final_response raised; using a plain fallback")
            out = {"final_answer": f"I could not produce a complete answer ({type(exc).__name__}). "
                                   "Please try again."}
        out["status"] = "finished"
        out.setdefault("final_answer", "No answer could be produced.")
        return out
    return wrapped

# --------------------------------------------------------------------------- default (real) nodes
def _unwrap_envelopes(tool_results: list) -> list: #used in default_final_node
    """M2's final node was written for the tools' raw dicts (they carry 'status').
    M6 stores them inside the contract envelope {'tool','ok','data','error'}.
    Here we put them back into the shape M2's node understands."""
    out = []
    for env in tool_results or []:
        if not isinstance(env, dict):
            continue
        tool = env.get("tool", "unknown")
        if env.get("ok") is False or env.get("error"):
            err = env.get("error") or {}
            out.append({"tool": tool, "result": {"status": "error", "tool": tool,
                                                 "error_code": err.get("code", "error"),
                                                 "message": err.get("message", "no details")}})
        elif isinstance(env.get("data"), dict):
            data = dict(env["data"])
            data.setdefault("tool", tool)
            if env.get("sources") and not data.get("sources"):
                data["sources"] = env["sources"]
            out.append({"tool": tool, "result": data})
        else:
            out.append(env)  # already a raw tool dict
    return out

def default_final_node(state: AgentState) -> dict:
    """Adapter around M2's agent/response_node.py. Translates our state names to theirs."""
    from agent.response_node import make_response_node

    first_user = next((m.content for m in state.get("messages", []) if isinstance(m, HumanMessage)), "")
    last_assistant = next((m.content for m in reversed(state.get("messages", [])) if isinstance(m, AIMessage)),"",)

    adapted = {
        "user_query": first_user if isinstance(first_user, str) else str(first_user),
        "tool_results": _unwrap_envelopes(state.get("tool_results", [])),
        "iteration_limit_reached": limit_reached(state),
        "assistant_message": last_assistant if isinstance(last_assistant, str) else str(last_assistant),
        "next_action": state.get("next_action"),
    }
    out = make_response_node()(adapted)
    return {"final_answer": out["final_answer"]}


#FINALLY TIME TO BUILD THE GRAPH ?????
# boso 3la el rsma ele 3mlaha w el comments to study it
def build_graph(llm_node=None, tool_node=None, final_node=None, checkpointer=None):
    """Builds and compiles the graph. Any node left as None uses the real one.
    The overrides exist so M4 can test with mocks."""
    if llm_node is None:
        from agent.llm_node import llm_node as real_llm_node  # M5
        llm_node = real_llm_node
    if tool_node is None:
        from agent.tool_node import tool_node as real_tool_node  # M6
        tool_node = real_tool_node
    if final_node is None:
        final_node = default_final_node  # M2 via adapter

    g = StateGraph(AgentState)
    g.add_node("llm_node", _safe_llm_node(llm_node))
    g.add_node("tool_node", _safe_tool_node(tool_node))
    g.add_node("final_response", _safe_final_node(final_node))

    g.add_edge(START, "llm_node") #-> 1 arrow (arrow 1)
    g.add_conditional_edges(
        "llm_node", route_after_llm,  
        {"tool_node": "tool_node", #-> arrow 2 (llm_node to tool_node)
         "final_response": "final_response",  #-> arrow 5  (llm_node to final_response)
         "end": END}, # -> arrow 4  (llm_node to END, waits)
    )
    g.add_conditional_edges(
        "tool_node", route_after_tool,
        {"llm_node": "llm_node", #-> arrow 3  (tool_node back to llm_node) 
         "final_response": "final_response"}, #-> arrow 6  (tool_node to final_response)
    )
    g.add_edge("final_response", END) # -> 1 arrow   (arrow 7)

    return g.compile(checkpointer=checkpointer or MemorySaver(serde=JsonPlusSerializer(pickle_fallback=True)))

_GRAPH = None  # built once, reused so the MemorySaver keeps threads between calls

def _get_graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    return _GRAPH

def run_agent(user_text: str, thread_id: str, is_reply: bool, graph=None) -> dict:
    """Runs the graph for one user message. Never raises.
    Returns {"status": "waiting_for_user" | "finished", "message": str,
             "iterations": int, "limit_reached": bool}
    """
    try:
        graph = graph or _get_graph()
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}

        saved = graph.get_state(config).values if is_reply else {}
        if is_reply and saved and saved.get("status") != "finished": #it's a real reply to a waiting thread, so send only the new message plus four reset slots
            # continue the same run: count and tool_results carry over from the checkpoint
            graph_input: dict = {
                "messages": [HumanMessage(content=user_text)],
                "next_action": None, "question": None,
                "status": "running", "final_answer": None,
            }
        else:
            # new request (or a "reply" to a thread that is not waiting): start fresh
            graph_input = initial_state(user_text)

        graph.invoke(graph_input, config) #runs the graph. This is the only line where the agent actually works. It returns when the graph hits END.
        final = graph.get_state(config).values

        if final.get("final_answer"):
            status, message = "finished", final["final_answer"]
        elif final.get("next_action") == "ask_user":
            status = "waiting_for_user"
            message = final.get("question") or "Could you give me a bit more detail?"
        else: #de ele htzhar tol ma M5,M6 lsa m5lsosh
            status, message = "finished", "I could not complete this request. Please try again."

        return {
            "status": status,
            "message": message,
            "iterations": final.get("iteration_count", 0),
            "limit_reached": limit_reached(final),
        }
    except Exception as exc:  
        logger.exception("run_agent failed")
        return {
            "status": "finished",
            "message": f"Sorry, something went wrong ({type(exc).__name__}). Please try again.",
            "iterations": 0,
            "limit_reached": False,
        }


         
    