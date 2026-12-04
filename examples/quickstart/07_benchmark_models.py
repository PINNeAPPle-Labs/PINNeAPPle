"""07 — Benchmark architectures on the same problem.

The Arena trains several registered models on one problem with the same budget,
scores them against the same reference, and ranks them.

Run from the repository root:

    python examples/quickstart/07_benchmark_models.py
"""
from __future__ import annotations

import os

import pinneapple_arena as ar

# PINNEAPPLE_QUICKSTART_SMOKE=1 shrinks every budget in this folder so the whole set runs in CI
# (tests/test_quickstart_scripts.py). Without it the script runs the budget the guide quotes.
SMOKE = os.environ.get("PINNEAPPLE_QUICKSTART_SMOKE", "0") == "1"
EPOCHS = 30 if SMOKE else 600

config = ar.ArenaConfig.from_dict({
    "problem": {"name": "burgers_1d", "params": {"nu": 0.01}},
    "models": [
        {"name": "VanillaPINN", "type": "vanilla_pinn", "training": {"epochs": EPOCHS, "lr": 1e-3}},
        {"name": "SIREN", "type": "siren", "training": {"epochs": EPOCHS, "lr": 1e-3}},
        {"name": "HashGridMLP", "type": "hash_grid_mlp", "training": {"epochs": EPOCHS, "lr": 1e-3}},
    ],
    "output": {"dir": "runs/quickstart_arena", "prefix": "guide"},
})

arena = ar.Arena(config).run()
arena.compare()

# The same numbers are available as data, one dict per model:
print()
for run in arena.results:
    m = run["metrics"]
    print(f"{run['name']:<14} L2 {m['L2_u']:.3e}   rel {m['rel_u']:.3e}   Linf {m['Linf_u']:.3e}")
