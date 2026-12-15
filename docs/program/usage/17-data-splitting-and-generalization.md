# 17 — Data splitting and generalization

A split decides what a score means, and the usual failure is not the ratio but the key: a random split of samples
that share a geometry, a run or a parameter neighbourhood measures memorisation and reports it as generalization.
`pinneapple_data.leakage` is the audit for that — `split` by a named key, `audit`/`audit_all` for the values present
on both sides, plus the splits a single hold-out cannot express (`parameter_split`, `temporal_split`,
`fidelity_split`) and a normaliser fitted on the training rows only. `pinneapple_data.split_artifact` answers the
other half: how far the held-out part sits outside the training range, per feature, so a held-out score is read as an
answer about a regime only when it is one. Reach for this before quoting any held-out number.

## Splitting by what makes samples related, and auditing the result

```python
from pinneapple_data.leakage import audit_all, parameter_split, split

rows = [{"id": f"r{i}", "geometry_id": f"g{i % 4}", "re": 1e4 * (1 + i // 4), "cd": 0.1 + 0.01 * i}
        for i in range(24)]

train, test = split(rows, by="geometry_id", fraction=0.25, seed=0)
print(len(train), len(test), audit_all(train, test))

random_train, random_test = split(rows, by="id", fraction=0.25, seed=0)
print("a random split leaks:", audit_all(random_train, random_test))

band_train, band_test = parameter_split(rows, by="re", hold_out=(5e4, 6e4))
print("band held out:", len(band_train), len(band_test), sorted({row["re"] for row in band_test}))
```

**What to expect.** `18 6 {}` — a geometry split leaves no geometry on both sides. Then the same data split
randomly: `a random split leaks: {'geometry_id': ['g0', 'g1', 'g2', 'g3']}`, which is the finding, not an error.
Then `band held out: 16 8 [50000.0, 60000.0]`: the inclusive band `[5e4, 6e4]` is the test set and everything else
trains, so the question becomes what happens *inside* an interval the model never saw. `split(rows, by=None)` raises
rather than falling back to random; `fidelity_split` orders levels by `FIDELITY_LADDER`, so `fine` is not sorted
before `medium`; `temporal_split` refuses rows that are not in time order and drops the boundary row between the last
training window and the first test window.

## How far the held-out part sits outside the training range

```python
import numpy as np

from pinneapple_data.split_artifact import SplitArtifact, operating_domain

# 40 rows on a Reynolds sweep; the last eight are held out as a regime, not sampled at random
re = np.linspace(1e4, 5e4, 40)
aoa = np.concatenate([np.linspace(-4.0, 12.0, 32), np.linspace(0.0, 8.0, 8)])
artifact = SplitArtifact(indices={"train": np.arange(0, 32), "val": np.arange(0, 0), "test": np.arange(32, 40)},
                         method="extrapolation", seed=0, n=40)
report = operating_domain(artifact, {"re": re, "aoa": aoa}, part="test")
print(report.describe())
print(report.in_domain, report.outside, report.worst())
```

**What to expect.** `test: 1 feature(s) outside the training range (re), largest excursion 0.258 training-range
widths on 're'`, then `False ['re'] ('re', 0.2580645161290322)`. The excursion is in units of the training range's
own width, so features on different scales are comparable and `>> 1` reads immediately as extrapolation. `aoa` stays
inside here — its held-out rows were drawn from the training band — so the report separates the one feature that
extrapolates from the one that does not. `margin=` widens the training range by a fraction of its own width for the
case where the declared domain is wider than the samples that were run.

## Where it lives

- `pinneapple_data/leakage.py` — `split`, `audit`, `audit_all`, `fit_normalizer`, `apply_normalizer`, `group_kfold`,
  `leave_one_group_out`, `fidelity_split`, `parameter_split`, `temporal_split`, `FIDELITY_LADDER`, `KEYS`.
- `pinneapple_data/splits.py` — `SplitSpec`, `split_indices`: the notion of a fraction, shared with the artifact.
- `pinneapple_data/split_artifact.py` — `SplitArtifact` (`make`, `by_regime`, `check`, `fit_normalization`,
  `group_overlap`), `operating_domain`, `DomainReport`, `check_no_leakage`.
- Tests: `tests/test_splits.py` (including `::test_the_normaliser_is_fitted_on_the_training_rows_only`,
  `::test_a_random_split_is_refused_rather_than_assumed`), `tests/test_split_kinds_and_leakage.py`.
