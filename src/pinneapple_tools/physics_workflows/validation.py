"""Bounded revision and Pareto search with independent numerical checks."""
from copy import deepcopy
from math import isfinite


def checked_run(spec, *, solve, validate, revise, attempts=3):
    """Retry rejected cases only. The caller supplies trusted callbacks and a fixed validator.

    validate(original_spec, result) returns a sequence of findings, empty on success.
    revise(original_spec, history) proposes a new config. Never executes generated code.
    """
    if not isinstance(attempts, int) or attempts < 1:
        raise ValueError("Expected a positive attempt count")
    history = []
    current = deepcopy(spec)
    for i in range(attempts):
        if any(row["spec"] == current for row in history):
            break
        result = solve(deepcopy(current))
        findings = list(validate(deepcopy(spec), result))
        history.append({"spec": deepcopy(current), "findings": findings})
        if not findings:
            return {"accepted": True, "result": result, "history": history}
        if i + 1 < attempts:
            current = revise(deepcopy(spec), deepcopy(history))
    return {"accepted": False, "result": None, "history": history}


def pareto_search(candidates, evaluate, *, trials=12, seed=0, storage=None, study_name=None):
    """Select named factories by validation error and physical residual, both minimized.

    evaluate(factory, trial) trains the selected model and returns two scalar metrics.
    Use equal budgets and the same held-out split. The caller sets acceptance limits.
    """
    import optuna

    if not candidates or trials < len(candidates):
        raise ValueError("Budget at least one trial per candidate")
    names = sorted(candidates)
    if storage is not None and not study_name:
        raise ValueError("A persistent campaign needs a unique study_name")
    study = optuna.create_study(storage=storage, study_name=study_name, load_if_exists=storage is not None,
                               directions=["minimize", "minimize"],
                               sampler=optuna.samplers.TPESampler(seed=seed))
    if [d.name for d in study.directions] != ["MINIMIZE", "MINIMIZE"]:
        raise ValueError("Incompatible objectives")
    signature = {"names": names, "seed": seed, "metrics": ["error", "residual"]}
    key = "pinneapple_search"
    if key not in study.user_attrs and not study.trials:
        study.set_user_attr(key, signature)
    if study.user_attrs.get(key) != signature:
        raise ValueError("Incompatible study configuration")
    completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    for name in names:
        study.enqueue_trial({"architecture": name}, skip_if_exists=True)

    def objective(trial):
        name = trial.suggest_categorical("architecture", names)
        error, residual = map(float, evaluate(candidates[name], trial))
        if not all(isfinite(v) and v >= 0 for v in (error, residual)):
            raise ValueError("Metrics must be finite and nonnegative")
        return error, residual

    study.optimize(objective, n_trials=max(0, trials - completed))
    return study
