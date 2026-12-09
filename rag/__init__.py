"""RAG package for the Employee Attrition HR Assistant (Member 2: Search and Answers).

Agent-facing pieces:

    from rag import search_hr_documents, get_tool_specs, run_tool       # ChromaDB retrieval tool
    from rag import make_response_node, generate_final_response          # final response node

Build the knowledge base once with:   python -m rag.ingest
Predictions and documents are decision support only - never for real employment decisions.
"""
__all__ = ["search_hr_documents", "get_tool_specs", "run_tool",
           "make_response_node", "generate_final_response"]
__version__ = "1.0.0"

_TOOL = {"search_hr_documents", "get_tool_specs", "run_tool"}
_NODE = {"make_response_node", "generate_final_response"}


def __getattr__(name):
    if name in _TOOL:
        from . import retrieval_tool
        return getattr(retrieval_tool, name)
    if name in _NODE:
        from ..agent import response_node
        return getattr(response_node, name)
    raise AttributeError(f"module 'rag' has no attribute {name!r}")
