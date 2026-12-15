# 15 — AutoSurrogate and HPO

`pinneapple_neural.auto_surrogate` chooses a surrogate for you: it screens the registry by what the data is,
searches a small explicit grid on the **validation** set within a trial and time budget, and reports the best point it
visited. Three things make that honest, and the module does all three or it does not run: the filter runs before any
trial and records why each candidate was removed; `search` has no test-set parameter at all, so it cannot tune against
the set the result is quoted on; and the winner is called *best observed*, never optimal. Reach for it when you have
data and no strong prior about which family should fit it.

## Screening, then searching

```python
import torch

from pinneapple_neural.auto_surrogate import Budget, screen, search
from pinneapple_neural.surrogate_interface import Representation

rep = Representation("2d", "structured_grid", ("u", "v"))
generator = torch.Generator().manual_seed(0)
train = [{"x": torch.randn(2, 2, 8, 8, generator=generator), "y": torch.randn(2, 1, 8, 8, generator=generator)}]
validate = [{"x": torch.randn(2, 2, 8, 8, generator=generator),
             "y": torch.randn(2, 1, 8, 8, generator=generator)}]

kept, rejected = screen(rep, ["fno2d", "unet", "vanilla_pinn", "mesh_graph_net"])
print("kept:", kept)
print("rejected:", {name: reason[:40] for name, reason in rejected.items()})

result = search(rep, train, validate, architectures=["fno2d", "conv2d", "mesh_graph_net"],
                budget=Budget(max_trials=4, epochs_per_trial=1, max_seconds=20))
print(result.claim)
for trial in result.trials:
    print(" ", trial.describe())
print("screened out before the search:", list(result.screened_out))
```

**What to expect.** `kept: ['fno2d', 'unet']`, and the two rejected architectures carrying the reason the capability
table gives — `vanilla_pinn takes point_cloud, not structured_grid`, `mesh_graph_net takes mesh_graph, not
structured_grid`. Then the claim, which never says optimal: `best observed within the budget: fno2d at validation
1.0467, from 4 trial(s) in 0.7s, stopped by trials. This is the best point visited, not a global optimum: the space
was not searched exhaustively.` (the 0.7 s is wall clock and moves between runs). Below it, one line per trial with
its settings, its validation loss and its own runtime — for a synthetic random target the losses sit near 1.0 and
differ in the third decimal, which is the honest size of the signal. `stopped_by` is `trials` when the trial count
binds and `seconds` when the clock does; whichever binds is named.

## Where it lives

- `pinneapple_neural/auto_surrogate.py` — `Budget`, `Trial`, `Result` (with `claim` and `describe`), `SPACE`,
  `screen`, `search`, `_input_kind`.
- The space is a size grid per `input_kind`, and the required constructor arguments come from
  `pinneapple_neural.surrogate_interface.synthetic`, so a search cannot drift from what the probe measured.
- Underlying HPO: `pinneapple_tools.hpo_experiments`, `scripts/benchmark_bayesopt.py`,
  `pinneapple_autolab.study.benchmark.Board.select`.
- Tests: `tests/test_auto_surrogate.py` — including `::test_the_search_has_no_parameter_for_a_test_set` and
  `::test_the_claim_never_says_optimal`.
