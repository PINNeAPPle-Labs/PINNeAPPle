"""Splitting a dataset by what makes samples related, and auditing the result for leaks.

``pinneapple_data.splits`` already answers *how to cut* — ``SplitSpec`` with ``random``, ``time`` and
``group`` methods over indices, and ``split_indices`` to apply it. What it does not answer is the
question that decides whether the cut was the right one: **did anything end up on both sides?** A
``group`` split with the wrong ``group_ids`` looks exactly like a correct one, and the error it produces
afterwards is optimistic in a way nothing else reveals.

So this module is the audit, not a second splitter:

:func:`split`
    partition rows by a named key, so the grouping is explicit rather than assumed. It is here because
    the audit needs something to audit, and it delegates the notion of a fraction to the same rule.
:func:`audit` / :func:`audit_all`
    the values of a key present on both sides. Empty is the only acceptable answer; a non-empty one
    names the samples that leaked.
:func:`fit_normalizer` / :func:`apply_normalizer`
    statistics fitted on the training rows only, because a scaler fitted on everything has already seen
    the test set.

What it refuses: a random split of data whose groups it was not told about. ``split(rows, by=None)``
raises rather than falling back to ``random``, because the fallback is exactly the mistake.

    from pinneapple_data.leakage import audit, split

    train, test = split(rows, by="geometry_id", fraction=0.2, seed=0)
    assert audit(train, test, by="geometry_id") == []
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

#: The keys a split can be made on, and what each one protects against.
KEYS: dict[str, str] = {
    "geometry_id": "the same shape appearing on both sides",
    "simulation_id": "the same run appearing on both sides",
    "parameter": "a test point interpolated between training points of the same family",
    "time_window": "a test window adjacent to a training window",
    "group": "any grouping the caller declares (a campaign, a machine, a batch)",
}


def _key_of(row: Any, by: str) -> Any:
    if isinstance(row, dict):
        if by not in row:
            raise KeyError(f"the split key {by!r} is not in the row; it has {sorted(row)}")
        return row[by]
    if hasattr(row, by):
        return getattr(row, by)
    raise KeyError(f"the split key {by!r} is not an attribute of {type(row).__name__}")


def split(rows: Sequence[Any], *, by: str, fraction: float = 0.2, seed: int = 0) -> tuple[list, list]:
    """Partition ``rows`` so that no value of ``by`` appears on both sides.

    ``by`` is required: a random split of grouped data is the leak this module exists to prevent, and a
    silent fallback to it would be worse than an error.
    """
    if not by:
        raise ValueError(
            "a split needs the key that makes samples related (geometry_id, simulation_id, parameter, "
            "time_window or group); a random split of grouped data measures memorisation"
        )
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"fraction must be in (0, 1); got {fraction}")

    groups: dict[Any, list] = {}
    for row in rows:
        groups.setdefault(_key_of(row, by), []).append(row)

    keys = sorted(groups, key=str)
    random.Random(seed).shuffle(keys)
    wanted = max(1, round(len(keys) * fraction))
    test_keys = set(keys[:wanted])

    train = [row for key in groups if key not in test_keys for row in groups[key]]
    test = [row for key in groups if key in test_keys for row in groups[key]]
    return train, test


def audit(train: Sequence[Any], test: Sequence[Any], *, by: str) -> list[Any]:
    """The values of ``by`` present on both sides. Empty is the only acceptable answer."""
    train_keys = {_key_of(row, by) for row in train}
    test_keys = {_key_of(row, by) for row in test}
    return sorted(train_keys & test_keys, key=str)


def audit_all(train: Sequence[Any], test: Sequence[Any], *, keys: Sequence[str] = tuple(KEYS)) -> dict[str, list]:
    """Every key that leaks, so one audit answers for all of them instead of one per call."""
    report: dict[str, list] = {}
    for key in keys:
        try:
            leaked = audit(train, test, by=key)
        except KeyError:
            continue  # the rows do not carry this key; that is not a leak, it is a different dataset
        if leaked:
            report[key] = leaked
    return report


def fit_normalizer(train: Sequence[dict], *, fields: Sequence[str]) -> dict[str, dict[str, float]]:
    """Mean and standard deviation per field, from the training rows only."""
    stats: dict[str, dict[str, float]] = {}
    for field in fields:
        values = [float(row[field]) for row in train]
        if not values:
            raise ValueError(f"no training value for {field!r}: a normaliser cannot be fitted on nothing")
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        stats[field] = {"mean": mean, "std": variance ** 0.5 or 1.0}
    return stats


def apply_normalizer(rows: Sequence[dict], stats: dict[str, dict[str, float]]) -> list[dict]:
    """Standardise with statistics that were fitted elsewhere — on the training rows, by construction."""
    out = []
    for row in rows:
        scaled = dict(row)
        for field, stat in stats.items():
            if field in row:
                scaled[field] = (float(row[field]) - stat["mean"]) / stat["std"]
        out.append(scaled)
    return out


# -- the splits a single hold-out cannot express ------------------------------
def group_kfold(rows: Sequence[Any], *, by: str, k: int = 5) -> list[tuple[list, list]]:
    """``k`` folds that keep every group whole, so no fold shares a geometry with its training set.

    A plain K-fold over grouped data leaks in every fold at once, which is worse than a leaking hold-out
    because the error bars look tight. The folds are assigned round-robin over the shuffled groups, so the
    sizes stay within one group of each other.
    """
    if k < 2:
        raise ValueError(f"a K-fold needs at least two folds; got {k}")
    groups = _grouped(rows, by)
    keys = sorted(groups, key=str)
    if len(keys) < k:
        raise ValueError(
            f"{len(keys)} group(s) cannot fill {k} folds; the fold would be empty and its score undefined"
        )
    random.Random(0).shuffle(keys)
    folds: list[list] = [[] for _ in range(k)]
    for position, key in enumerate(keys):
        folds[position % k].extend(groups[key])
    out = []
    for held in folds:
        test_keys = {_key_of(row, by) for row in held}
        train = [row for key in keys if key not in test_keys for row in groups[key]]
        out.append((train, held))
    return out


def leave_one_group_out(rows: Sequence[Any], *, by: str) -> list[tuple[list, list]]:
    """One split per group: train on everything else, test on that group alone.

    This is the honest evaluation for a surrogate that will meet a shape it has never seen, and it is the
    only split that answers "how does it do on a new geometry" rather than "on a new sample of a known one".
    """
    groups = _grouped(rows, by)
    keys = sorted(groups, key=str)
    if len(keys) < 2:
        raise ValueError(
            f"leave-one-group-out needs at least two groups; there is {len(keys)}. With one there is nothing "
            "to hold out that the model has not seen."
        )
    return [
        ([row for key in keys if key != held for row in groups[key]], list(groups[held]))
        for held in keys
    ]


def fidelity_split(
    rows: Sequence[Any], *, by: str = "fidelity", train_levels: Sequence[Any] | None = None
) -> tuple[list, list]:
    """Train on the cheap levels and test on the expensive ones.

    A multi-fidelity dataset is the one case where the *test* set is deliberately not like the training set:
    the whole point is to predict the high-fidelity answer from low-fidelity runs. ``train_levels`` names
    which levels train; by default every level but the highest does, and the highest is the test set, because
    that is the ordering a fidelity ladder encodes.
    """
    groups = _grouped(rows, by)
    levels = sorted(groups, key=_level_order)
    if len(levels) < 2:
        raise ValueError(
            f"a fidelity split needs at least two levels; the rows carry {levels or 'none'}. One level is a "
            "single-fidelity dataset, and splitting it by fidelity would test on the training distribution."
        )
    if train_levels is None:
        train_levels = levels[:-1]
    wanted = set(train_levels)
    unknown = wanted - set(levels)
    if unknown:
        raise ValueError(f"train_levels names {sorted(unknown)}, which the rows do not have ({levels})")
    if wanted == set(levels):
        raise ValueError(
            "train_levels covers every level, so the test set would be empty; leave the highest out"
        )
    train = [row for level in levels if level in wanted for row in groups[level]]
    test = [row for level in levels if level not in wanted for row in groups[level]]
    return train, test


def parameter_split(
    rows: Sequence[Any], *, by: str = "parameter", hold_out: tuple[float, float]
) -> tuple[list, list]:
    """Hold out a **band** of a parameter: the test set is every row inside it, training is the rest.

    This is the split an interpolation claim needs and a random one cannot make. A random split of a parameter
    sweep puts the neighbours of every test point in the training set, so the model is asked to interpolate
    between two rows it has seen and the score says nothing about the band between them. Holding the band out
    makes the question explicit: what happens *inside* the interval the model was never shown.

    ``hold_out=(lo, hi)`` is inclusive on both ends. It refuses an empty band (nothing to test), a band that
    leaves nothing to train on, and rows whose parameter is not a number -- a band over strings is a name
    match, which is :func:`split` with ``by`` set to that key.
    """
    low, high = (float(hold_out[0]), float(hold_out[1]))
    if low > high:
        raise ValueError(f"hold_out is (lo, hi) with lo <= hi; got ({low}, {high})")
    inside: list[Any] = []
    outside: list[Any] = []
    for row in rows:
        value = _key_of(row, by)
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise TypeError(
                f"parameter_split holds out a numeric band, and {by!r} is {value!r} for one row; use "
                "split(rows, by=...) for a categorical key"
            ) from None
        (inside if low <= number <= high else outside).append(row)
    if not inside:
        raise ValueError(f"no row has {by} in [{low}, {high}]: the test set would be empty")
    if not outside:
        raise ValueError(
            f"every row has {by} in [{low}, {high}]: there would be nothing to train on, and the band has to "
            "be smaller than the sweep"
        )
    return outside, inside


def temporal_split(
    rows: Sequence[Any], *, by: str = "time", fraction: float = 0.2, gap: int = 1
) -> tuple[list, list]:
    """Train on the earliest rows and test on the latest, **after checking the rows are in time order**.

    ``split_indices(method="time")`` keeps the order it is given, which is the whole split when the rows arrive
    ordered and a random split when they do not -- the failure is silent and the score looks fine. Here the
    order is a precondition: a row earlier than its predecessor is refused rather than sorted, because sorting
    inside the splitter would hide the same mistake one layer down.

    ``gap`` is how many rows are dropped between the last training row and the first test row. Without it the
    two are adjacent, and adjacent windows of one trajectory share their boundary: the first test prediction is
    the continuation of an input the model has already been fitted on.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"fraction must be in (0, 1); got {fraction}")
    if gap < 0:
        raise ValueError(f"gap must be >= 0; got {gap}")
    values = [float(_key_of(row, by)) for row in rows]
    for position, (earlier, later) in enumerate(zip(values[:-1], values[1:], strict=True), start=1):
        if later < earlier:
            raise ValueError(
                f"row {position} has {by}={later} after {by}={earlier}: the rows are not in time order, so a "
                f"tail split would be a random one. Sort by {by!r} first, deliberately"
            )
    cut = int(len(rows) * (1.0 - fraction))
    start = min(len(rows), cut + int(gap))
    if cut <= 0 or start >= len(rows):
        raise ValueError(
            f"{len(rows)} row(s) with fraction={fraction} and gap={gap} leave {cut} to train and "
            f"{max(0, len(rows) - start)} to test; both sides need at least one row"
        )
    return list(rows[:cut]), list(rows[start:])


def _grouped(rows: Sequence[Any], by: str) -> dict[Any, list]:
    groups: dict[Any, list] = {}
    for row in rows:
        groups.setdefault(_key_of(row, by), []).append(row)
    return groups


#: The names a fidelity ladder is written with, cheapest first. Alphabetical order puts "fine" before "medium"
#: and would hold out the *cheapest* level as the expensive one -- the opposite of what the split claims.
FIDELITY_LADDER: tuple[str, ...] = ("coarse", "low", "mid", "medium", "high", "fine", "dns", "experiment")


def _level_order(value: Any) -> tuple[int, Any]:
    """Sort levels numerically when they are numbers, by the ladder when they are names, alphabetically otherwise."""
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        pass
    name = str(value).strip().lower()
    if name in FIDELITY_LADDER:
        return (1, FIDELITY_LADDER.index(name))
    return (2, str(value))
