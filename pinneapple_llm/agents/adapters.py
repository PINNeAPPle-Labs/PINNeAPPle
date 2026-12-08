"""Explicit, narrow MCP bindings for engineering agents."""
import json

# No arbitrary import, shell, or filesystem arguments.
OPERATIONS = {
    "engineering_methods": ("list_methods", {"category", "validated_only"}),
    "engineering_presets": ("list_presets", {"contains"}),
    "engineering_solve": ("solve", {"problem", "method", "options", "reference", "grid_points_per_axis", "max_seconds", "wait_seconds"}),
    "engineering_benchmark": ("benchmark", {"problem", "methods", "budget", "seeds", "reference", "grid_points_per_axis", "max_seconds", "wait_seconds"}),
    "engineering_verify": ("trust_card", {"grid", "values", "pde", "alpha", "value_range", "train_bounds", "tolerances", "name"}),
    "engineering_job": ("job_status", {"job_id", "wait_seconds"}),
}

def dispatch(name, arguments):
    from pinneapple_mcp import tools
    target, allowed = OPERATIONS[name]
    if not isinstance(arguments, dict) or set(arguments) - allowed:
        raise ValueError("unsupported engineering tool arguments")
    return json.dumps(getattr(tools, target)(**arguments), default=str, allow_nan=False)

def tool_specs():
    return {name: {"type": "function", "function": {
        "name": name, "description": f"PINNeAPPle {target}; return actual results or job status.",
        "parameters": {"type": "object", "properties": {"arguments": {
            "type": "object", "properties": {key: {} for key in sorted(allowed)},
            "additionalProperties": False}}, "required": ["arguments"]}}}
        for name, (target, allowed) in OPERATIONS.items()}
