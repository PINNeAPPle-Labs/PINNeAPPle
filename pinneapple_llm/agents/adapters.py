"""Explicit, narrow MCP bindings for engineering agents."""
import json

# No arbitrary import, shell, or filesystem arguments.
OPERATIONS = {
    "engineering_twin": ("build_twin", {"data", "structure", "target", "inputs", "holdout_fraction", "seed", "units"}),
    "engineering_dataset": ("dataset_ids", {"category"}),
    "engineering_report": ("build_report", {"meta", "sources"}),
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
    if target == "build_twin":
        from pinneapple_systems.digital_twin import build_twin
        result = build_twin(**arguments).to_dict()
    elif target == "dataset_ids":
        from pinneapple_data import dataset_ids
        result = dataset_ids(**arguments)
    elif target == "build_report":
        from pinneapple_veriphysics.evidence_package import build_report, load_source
        sources = [load_source(item["name"], item["content"].encode("utf-8"))
                   for item in arguments["sources"]]
        result = build_report(arguments["meta"], sources)
    else:
        result = getattr(tools, target)(**arguments)
    return json.dumps(result, default=str, allow_nan=False)

def tool_specs():
    return {name: {"type": "function", "function": {
        "name": name, "description": f"PINNeAPPle {target}; return actual results or job status.",
        "parameters": {"type": "object", "properties": {"arguments": {
            "type": "object", "properties": {key: {} for key in sorted(allowed)},
            "additionalProperties": False}}, "required": ["arguments"]}}}
        for name, (target, allowed) in OPERATIONS.items()}
