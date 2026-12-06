from __future__ import annotations  #to treat type hints as plain text and not evaluate them right away msh lazma awe bs helwa mortba
from typing import Annotated,Literal,Optional,TypedDict #Annotated: attaches a sticky note to a type 
from langchain_core.messages import HumanMessage #byna ya3ne This is the message object for what the user typed
from langgraph.graph.message import add_messages #This is the merge rule used on the messages slot

MAX_ITERATIONS: int=5 #NOBODY HARD CODE THE ITERATION AHO EL VAR BT3THA
NextAction = Literal["call_tool","ask_user","finish"] 
Status = Literal["running","waiting_for_user","finished"]

class AgentState(TypedDict):
    messages: Annotated[list, add_messages] # add_messages = reducer: nodes return ONLY new messages, they get appended
    tool_results:list
    iteration_count: int
    next_action: Optional[NextAction]
    question: Optional[str]
    status: Status
    final_answer: Optional[str]
    error: Optional[str]
    
def initial_state(user_text:str) -> AgentState:
    return {
        "messages": [HumanMessage(content=user_text)],
        "tool_results": [],
        "iteration_count": 0,
        "next_action": None,
        "question": None,
        "status": "running",
        "final_answer": None,
        "error": None,
    }
    
def limit_reached(state: AgentState) -> bool:
    return (state.get("iteration_count", 0) >= MAX_ITERATIONS and state.get("next_action") != "finish")

