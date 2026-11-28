"""ML package for the Employee Attrition HR Assistant (Member 1: ML Prediction).

Agent-facing tools (used by the LangGraph Tool Node):

    from ml import predict_attrition_risk, what_if_attrition, suggest_retention_levers
    from ml import get_tool_specs, run_tool

Predictions are decision support only - never for real employment decisions.
"""
__all__ = ["predict_attrition_risk", "what_if_attrition", "suggest_retention_levers",
           "get_tool_specs", "run_tool"]
__version__ = "1.0.0"


def __getattr__(name): 
    if name in __all__:
        from . import prediction_tool
        return getattr(prediction_tool, name)
    raise AttributeError(f"module 'ml' has no attribute {name!r}")
