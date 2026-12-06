from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


# =============================================================================
# Tool specification
# =============================================================================

@dataclass(frozen=True)
class ToolSpec:
    """Specification for one executable agent tool."""

    name: str
    description: str
    input_schema: dict[str, Any]
    func: Callable[[dict[str, Any]], dict[str, Any]]

    def to_llm_schema(self) -> dict[str, Any]:
        """Convert this specification to a schema accepted by LangChain bind_tools."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.input_schema,
        }


# =============================================================================
# Control actions
# =============================================================================
# These schemas are exposed to the LLM but are NOT included in TOOL_REGISTRY.
# M5 interprets them; M6 must never execute them.

CONTROL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "ask_user",
        "description": (
            "Ask the user for specific missing information required to answer "
            "their request or safely use a tool. Use this when essential input "
            "is missing. Ask one clear, focused question. Do not guess missing "
            "employee information."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The question to ask the user.",
                }
            },
            "required": ["question"],
        },
    },
    {
        "name": "finish",
        "description": (
            "Finish the current request when sufficient information has been "
            "gathered, when no further tool call is useful, or when the request "
            "must be refused for safety reasons."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "A brief explanation of why the agent is finishing.",
                }
            },
            "required": ["reason"],
        },
    },
]

CONTROL_ACTION_NAMES = {"ask_user", "finish"}


# =============================================================================
# Common error response
# =============================================================================

def _tool_error(
    tool_name: str,
    code: str,
    message: str,
) -> dict[str, Any]:
    """Return a JSON-serializable error result."""

    return {
        "status": "error",
        "tool": tool_name,
        "error_code": code,
        "message": message,
    }


# =============================================================================
# ML tools
# =============================================================================

def _get_ml_specs() -> list[dict[str, Any]]:
    """
    Load ML tool schemas lazily.

    The existing ML get_tool_specs() function accesses the predictor metadata.
    Therefore, it must not run when this module is imported.

    If the model artifact is unavailable, use fallback schemas so that the
    remaining agent tools can still be initialized. Actual ML execution will
    return the error from the existing ML module.
    """

    from ml.prediction_tool import get_tool_specs

    try:
        return get_tool_specs()

    except Exception:
        # Fallback schemas allow agent initialization without a loaded model.
        # Runtime validation remains the responsibility of prediction_tool.py.

        employee_schema = {
            "type": "object",
            "description": (
                "Employee information using the supported dataset feature "
                "names. Do not include names, IDs, age, gender, or marital status."
            ),
            "additionalProperties": True,
        }

        return [
            {
                "name": "predict_attrition_risk",
                "description": (
                    "Estimate one employee's attrition risk using their "
                    "employment information. Requires the employee's core "
                    "features. Returns needs_more_info if essential fields "
                    "are missing. Decision-support only."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "employee": employee_schema,
                    },
                    "required": ["employee"],
                },
            },
            {
                "name": "what_if_attrition",
                "description": (
                    "Compare an employee's baseline attrition estimate with "
                    "a hypothetical scenario. Requires employee information "
                    "and at least one field to change."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "employee": employee_schema,
                        "changes": {
                            "type": "object",
                            "description": "Employee fields to override.",
                            "additionalProperties": True,
                        },
                    },
                    "required": ["employee", "changes"],
                },
            },
            {
                "name": "suggest_retention_levers",
                "description": (
                    "Test supportive retention options and rank them by "
                    "modelled risk reduction. Requires employee information."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "employee": employee_schema,
                        "top_k": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 10,
                        },
                    },
                    "required": ["employee"],
                },
            },
        ]


# =============================================================================
# Tool adapters
# =============================================================================

def _run_ml_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Dispatch an ML tool through its existing module interface."""

    from ml.prediction_tool import run_tool

    return run_tool(name, args)


def _run_rag_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a RAG tool through its existing module interface."""

    from rag.retrieval_tool import run_tool

    return run_tool(name, args)


def _run_graph_tool(args: dict[str, Any]) -> dict[str, Any]:
    """Adapt the Neo4j query function to the shared registry interface."""

    from knowledge_graph.graph_tool import query_graph

    return query_graph(
        query_type=args.get("query_type", ""),
        name=args.get("name", ""),
    )


# =============================================================================
# Registry construction
# =============================================================================

def get_tool_registry() -> dict[str, ToolSpec]:
    """
    Build and return the executable tool registry.

    The registry contains only the five real tools.
    Control actions are deliberately excluded.
    """

    registry: dict[str, ToolSpec] = {}

    # -------------------------------------------------------------------------
    # ML tools
    # -------------------------------------------------------------------------

    for spec in _get_ml_specs():
        name = spec["name"]

        registry[name] = ToolSpec(
            name=name,
            description=spec["description"],
            input_schema=spec["input_schema"],
            func=lambda args, tool_name=name: _run_ml_tool(tool_name, args),
        )

    # -------------------------------------------------------------------------
    # RAG tools
    # -------------------------------------------------------------------------

    from rag.retrieval_tool import get_tool_specs as get_rag_tool_specs

    for spec in get_rag_tool_specs():
        name = spec["name"]

        registry[name] = ToolSpec(
            name=name,
            description=spec["description"],
            input_schema=spec["input_schema"],
            func=lambda args, tool_name=name: _run_rag_tool(tool_name, args),
        )

    # -------------------------------------------------------------------------
    # Neo4j graph tool
    # -------------------------------------------------------------------------

    registry["query_hr_graph"] = ToolSpec(
        name="query_hr_graph",
        description=(
            "Query the HR knowledge graph about retention factors, HR resources, "
            "job roles, and departments. Supported query types:\n"
            "- factor_resources: name must be a retention factor.\n"
            "- role_department: name must be a job role.\n"
            "- department_roles: name must be a department.\n"
            "- list_nodes: name must be one of Department, JobRole, "
            "RetentionFactor, HRPolicy, Benefit, TrainingProgram.\n"
            "If a name is not found, the result provides valid names to help "
            "correct the query. This tool supports retention guidance only, "
            "never real employment decisions."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query_type": {
                    "type": "string",
                    "enum": [
                        "factor_resources",
                        "role_department",
                        "department_roles",
                        "list_nodes",
                    ],
                    "description": "The type of graph query to perform.",
                },
                "name": {
                    "type": "string",
                    "description": (
                        "The entity name to search for, or a valid node label "
                        "when query_type is list_nodes."
                    ),
                },
            },
            "required": ["query_type", "name"],
        },
        func=_run_graph_tool,
    )

    return registry


# =============================================================================
# Public registry helpers
# =============================================================================

def get_tool(name: str) -> ToolSpec | None:
    """Return one executable tool specification by name."""

    return get_tool_registry().get(name)


def get_llm_tool_schemas(
    include_control_actions: bool = True,
) -> list[dict[str, Any]]:
    """
    Return all schemas to bind to the LLM.

    By default:
    - Five executable tools.
    - ask_user control action.
    - finish control action.

    Total: seven schemas.
    """

    registry = get_tool_registry()

    schemas = [
        spec.to_llm_schema()
        for spec in registry.values()
    ]

    if include_control_actions:
        schemas.extend(CONTROL_SCHEMAS)

    return schemas


def run_registered_tool(
    name: str,
    args: dict[str, Any],
) -> dict[str, Any]:
    """
    Execute one registered tool safely.

    This function is intended for M6's Tool Node.

    It does not create the common result envelope. M6 remains responsible
    for wrapping the returned domain-specific result in that envelope.
    """

    if name in CONTROL_ACTION_NAMES:
        return _tool_error(
            name,
            "invalid_action",
            f"'{name}' is a control action and cannot be executed as a tool.",
        )

    registry = get_tool_registry()
    spec = registry.get(name)

    if spec is None:
        return _tool_error(
            name,
            "unknown_tool",
            f"Unknown tool '{name}'. Available tools: {list(registry)}",
        )

    if not isinstance(args, dict):
        return _tool_error(
            name,
            "invalid_input",
            "Tool arguments must be a dictionary.",
        )

    try:
        result = spec.func(args)

        if not isinstance(result, dict):
            return _tool_error(
                name,
                "invalid_result",
                "The tool returned an unexpected result type.",
            )

        return result

    except Exception as exc:
        return _tool_error(
            name,
            "tool_failed",
            f"{type(exc).__name__}: {exc}",
        )


# =============================================================================
# Convenience exports
# =============================================================================

# M6 can use this set to distinguish executable tools from control actions.
EXECUTABLE_TOOL_NAMES = {
    "predict_attrition_risk",
    "what_if_attrition",
    "suggest_retention_levers",
    "search_hr_documents",
    "query_hr_graph",
}
