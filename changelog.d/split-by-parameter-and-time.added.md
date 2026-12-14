Five ways to cut a dataset, and for each one the check that it does not leak what it claims to protect.

Two were missing from `pinneapple_data.leakage`:

**`parameter_split(rows, hold_out=(lo, hi))`** holds out an inclusive band of a parameter sweep. A random split of a
sweep puts the neighbours of every test point in the training set, so the model is asked to interpolate between two
rows it has seen and the score says nothing about the interval between them. The band makes the question explicit.
It refuses an empty band, a band that leaves nothing to train on, and a non-numeric key.

**`temporal_split(rows, fraction, gap=1)`** treats the time order as a precondition rather than an assumption:
`split_indices(method="time")` keeps the order it is given, which is the whole split when the rows arrive ordered and
a silent random split when they do not. A row earlier than its predecessor is refused, not sorted. `gap` drops the
rows between the last training row and the first test row, because adjacent windows of one trajectory share their
boundary and the first test prediction would be the continuation of an input the model was fitted on.

`fidelity_split` used to order names alphabetically, which puts `fine` before `medium` and holds out the *cheapest*
level as the expensive one. Levels are now ordered by `FIDELITY_LADDER` (coarse < low < mid < medium < high < fine <
dns < experiment) when they are names, numerically when they are numbers.

**`SplitArtifact` + `operating_domain(features, part="test")`** report how far the held-out part sits outside the
training range of each feature, in units of that range's width, along with the count of rows outside and a one-line
description. It is the number that decides whether a held-out score is an answer about a regime or about the sample:
a band held out *inside* a sweep comes back in-domain, because that is interpolation, and only an excursion past the
training range is extrapolation. `margin` widens the range by a fraction of its width, for a domain declared wider
than the runs that exist.

`tests/test_split_kinds_and_leakage.py` makes each leak happen on purpose — a random split of repeated geometries, of
fidelity levels, of a parameter sweep — and watches the audit catch it.
