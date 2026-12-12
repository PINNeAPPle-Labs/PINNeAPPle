"""Explicit, narrow MCP bindings for engineering agents."""
import json

# No arbitrary import, shell, or filesystem arguments.
OPERATIONS = {
    "engineering_diagnostic": ("session_diagnostic", {"digest", "code", "fields"}),
    "engineering_inverse": ("inverse", {"preset", "method", "seed"}),
    "engineering_discovery": ("discovery", {"X", "y", "names", "population", "generations", "seed"}),
    "engineering_optimize": ("optimize", {"spec", "method", "budget", "seed"}),
    "engineering_rom": ("rom", {"fom", "mu_range", "n_params", "n", "dt", "t_end", "max_rank", "methods"}),
    "engineering_couple": ("couple", {"case", "case_params", "coupling_tolerance", "max_iter"}),
    "engineering_twin": ("build_twin", {"data", "structure", "target", "inputs", "holdout_fraction", "seed", "units"}),
    "engineering_dataset": ("dataset_ids", {"category"}),
    "engineering_report": ("build_report", {"meta", "sources"}),
    "engineering_methods": ("list_methods", {"category", "validated_only"}),
    "engineering_presets": ("list_presets", {"contains"}),
    "engineering_solve": ("solve", {"problem", "method", "options", "reference", "grid_points_per_axis", "max_seconds", "wait_seconds"}),
    "engineering_benchmark": ("benchmark", {"problem", "methods", "budget", "seeds", "reference", "grid_points_per_axis", "max_seconds", "wait_seconds"}),
    "engineering_verify": ("trust_card", {"grid", "values", "pde", "source", "dirichlet", "reference", "alpha", "value_range", "train_bounds", "tolerances", "name"}),
    "engineering_job": ("job_status", {"job_id", "wait_seconds"}),
}

def dispatch(name, arguments):
    from pinneapple_mcp import tools
    target, allowed = OPERATIONS[name]
    if not isinstance(arguments, dict) or set(arguments) - allowed:
        raise ValueError("unsupported engineering tool arguments")
    if target == "inverse":
        from pinneapple_analysis.inverse_problems import get_preset, solve_inverse
        result = solve_inverse(get_preset(arguments["preset"]).problem(),
                               arguments.get("method", "least_squares"), seed=arguments.get("seed", 0))
    elif target == "discovery":
        from pinneapple_analysis.inverse_problems import discover_expression
        result = discover_expression(**arguments).to_dict()
    elif target == "optimize":
        from pinneapple_design.design_optimizer import problem_from_spec, run
        if arguments["spec"].get("source", "preset") != "preset":
            raise ValueError("only local preset optimization is enabled")
        problem, _ = problem_from_spec(arguments["spec"])
        result = run(problem, method=arguments.get("method", "nsga2"),
                     budget=arguments.get("budget", 100), seed=arguments.get("seed", 0)).to_dict()
    elif target == "rom":
        from pinneapple_analysis.reduced_order import reduced_order_workflow
        result = reduced_order_workflow(**arguments)
    elif target == "couple":
        from pinneapple_simulation.multiphysics import multiphysics_workflow
        result = multiphysics_workflow(**arguments)
    elif target == "build_twin":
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
