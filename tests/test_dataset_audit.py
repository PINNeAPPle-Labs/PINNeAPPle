"""Dataset physics audit (#700). References: the finite-volume Darcy solver (the dataset's own discretisation), an
independent finite-difference solver of the expanded equation ``-a lap u - grad a . grad u = f``, and the Gaussian
random field generator of the Li et al. (2021) Darcy benchmark."""
from __future__ import annotations

import json

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from pinneapple_data.audit import (
    DARCY,
    audit_dataset,
    darcy_consistency,
    effective_sample_count,
    leakage,
    near_duplicates,
)
from pinneapple_simulation.numerical_solvers import operator_benchmarks as ob

N = 32
GRF = {"alpha": 2.0, "tau": 3.0}                                   # Li et al. (2021), section 5.2


def generator(n: int, seed: int) -> np.ndarray:                     # the stated generator of the permeability
    return ob.threshold_coefficient(ob.periodic_grf(n, (N, N), seed=seed, **GRF))


def collapsed_generator(n: int, seed: int) -> np.ndarray:
    """The NVIDIA/physicsnemo#2035 defect: every Fourier coefficient of a sample shares one random value."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(N) * N
    KX, KY = np.meshgrid(k, k, indexing="ij")
    amp = (4 * np.pi ** 2 * (KX ** 2 + KY ** 2) + GRF["tau"] ** 2) ** (-GRF["alpha"] / 2)
    amp[0, 0] = 0.0
    xi = rng.standard_normal(n) + 1j * rng.standard_normal(n)       # one value per sample, not per mode
    g = np.fft.ifft2(xi[:, None, None] * amp[None]).real
    return ob.threshold_coefficient(g)


def solve(a: np.ndarray) -> np.ndarray:
    return np.stack([ob.darcy_2d(ai, 1.0) for ai in a])


def smooth_coefficient(rng, n=N, ghost=False):
    m = n + 2 if ghost else n
    x = (np.arange(m) + 0.5 - (1 if ghost else 0)) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    c = rng.standard_normal((4, 4))
    return np.exp(0.25 * sum(c[i, j] * np.cos(np.pi * i * X) * np.cos(np.pi * j * Y) for i in range(4) for j in range(4)))


def expanded_fd(a_ghost: np.ndarray, cross: float = 1.0) -> np.ndarray:
    """Finite differences of ``-a lap u - cross * grad a . grad u = 1`` (cell centres, ghost cells ``-u`` for the
    zero boundary). ``cross = 1`` is the documented equation; the #2036 defect scales the cross term wrongly."""
    n = a_ghost.shape[0] - 2
    h = 1.0 / n
    a = a_ghost[1:-1, 1:-1]
    ax = (a_ghost[2:, 1:-1] - a_ghost[:-2, 1:-1]) / (2 * h)
    ay = (a_ghost[1:-1, 2:] - a_ghost[1:-1, :-2]) / (2 * h)
    idx = np.arange(n * n).reshape(n, n)
    R, C, V = [], [], []
    diag = np.zeros((n, n))
    for di, dj, g in ((1, 0, ax), (-1, 0, -ax), (0, 1, ay), (0, -1, -ay)):
        w = -a / h ** 2 - cross * g / (2 * h)
        diag += a / h ** 2
        i0, i1, j0, j1 = max(0, -di), n - max(0, di), max(0, -dj), n - max(0, dj)
        R.append(idx[i0:i1, j0:j1].ravel())
        C.append(idx[i0 + di:i1 + di, j0 + dj:j1 + dj].ravel())
        V.append(w[i0:i1, j0:j1].ravel())
        bi = slice(n - 1, n) if di == 1 else slice(0, 1) if di == -1 else slice(0, n)
        bj = slice(n - 1, n) if dj == 1 else slice(0, 1) if dj == -1 else slice(0, n)
        diag[bi, bj] -= w[bi, bj]                                  # ghost value -u of the boundary cell
    R.append(idx.ravel())
    C.append(idx.ravel())
    V.append(diag.ravel())
    A = sp.csc_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(n * n, n * n))
    return spla.spsolve(A, np.ones(n * n)).reshape(n, n)


@pytest.fixture(scope="module")
def darcy_set():
    a_tr, a_te = generator(60, 1), generator(20, 2)
    return {"train": {"a": a_tr, "u": solve(a_tr)}, "test": {"a": a_te, "u": solve(a_te)}}


def test_clean_darcy_set_passes(darcy_set):
    card = audit_dataset(darcy_set, name="darcy-clean", physics="darcy", generator=generator,
                         units={"a": "-", "u": "-"}, constraints=["u > 0", "u < 1 / 24"])
    assert card.decision == "pass", str(card)
    assert card["physics.solve"].value < 1e-10 and card["physics.flux"].value < 1e-10
    assert card["diversity.effective"].evidence["ratio"] > 0.8
    json.dumps(card.to_dict())
    assert "| leakage | pass |" in card.to_markdown()


def test_cross_term_scaled_wrongly_fails_the_residual_check():          # the GPU vendor/physicsnemo#2036
    rng = [np.random.default_rng(s) for s in range(12)]
    ag = [smooth_coefficient(r, ghost=True) for r in rng]
    a = np.stack([g[1:-1, 1:-1] for g in ag])
    good = {"train": {"a": a, "u": np.stack([expanded_fd(g, 1.0) for g in ag])}}
    bad = {"train": {"a": a, "u": np.stack([expanded_fd(g, 0.5) for g in ag])}}
    cg = audit_dataset(good, physics=DARCY, max_physics_samples=None)
    cb = audit_dataset(bad, physics=DARCY, max_physics_samples=None)
    assert cg["physics.solve"].status == "pass" and cg["physics.solve"].value < 0.01   # another consistent scheme
    assert cb["physics.solve"].status == "fail" and cb["physics.solve"].value > 0.1
    assert cb["physics.flux"].status == "fail"
    assert cb["physics.solve"].evidence["n_failing"] == 12
    assert cb["physics.solve"].evidence["failing_samples"][0]["split"] == "train"


def test_collapsed_fourier_coefficients_fail_the_diversity_check():     # the GPU vendor/physicsnemo#2035
    a = collapsed_generator(60, 1)
    card = audit_dataset({"train": {"a": a, "u": solve(a)}}, physics="darcy", generator=generator)
    assert card["diversity.effective"].status == "fail"
    assert card["diversity.effective"].value < 0.1                     # far below the stated generator's
    assert card["diversity.duplicates"].status == "fail"                # only two distinct fields (sign of xi)
    assert card["physics.solve"].status == "pass"                       # the data still solve the PDE


def test_diversity_threshold_is_reachable_with_few_inputs():           # #3646
    """The effective count cannot exceed min(n - 1, columns), so a 2.0 floor failed every two-column set."""
    rng = np.random.default_rng(0)
    chord, noise = rng.normal(size=200), rng.normal(size=200)
    spread = audit_dataset({"train": {"chord": chord, "thickness": noise}})["diversity.effective"]
    assert spread.status == "pass" and spread.threshold == 1.5          # halfway from 1 (collapse) to 2 (max)
    assert spread.evidence["achievable"] == 2
    collapsed = audit_dataset({"train": {"chord": chord, "thickness": 3 * chord}})["diversity.effective"]
    assert collapsed.status == "fail"                                   # one pattern is still flagged
    one = audit_dataset({"train": {"chord": chord}})["diversity.effective"]
    assert one.status == "not-applicable"                               # nothing to collapse
    wide = audit_dataset({"train": {f"x{i}": rng.normal(size=200) for i in range(8)}})["diversity.effective"]
    assert wide.status == "pass" and wide.threshold == 2.0              # unchanged from three inputs up
    pair = audit_dataset({"train": {f"x{i}": rng.normal(size=2) for i in range(5)}})["diversity.effective"]
    assert pair.status == "not-applicable" and pair.evidence["achievable"] == 1   # n = 2: one direction
    const = audit_dataset({"train": {"k": np.full(50, 3.0)}})
    assert const["diversity.effective"].status == "not-applicable"
    assert const["diversity.duplicates"].status == "fail"               # the collapse is still caught here


def test_requested_diversity_floor_is_applied_as_given():              # #3646 review
    rng = np.random.default_rng(0)
    a, b, c = rng.normal(size=(3, 200))
    two = {"train": {"a": a, "b": 0.5 * a + np.sqrt(0.75) * b}}         # correlation 0.5: effective count ~1.69

    def check(d, floor):
        return audit_dataset(d, tolerances={"min_effective": floor})["diversity.effective"]

    attainable = check(two, 1.9)                                        # passes the 1.5 default, not 1.9
    assert attainable.status == "fail" and attainable.threshold == 1.9
    assert attainable.evidence["floor"] == "requested" and attainable.evidence["attainable"]
    three = {"train": {**two["train"], "c": 0.6 * a + 0.8 * c}}         # effective count ~2.08
    assert check(three, 2.5).status == "fail" and check(three, 2.5).threshold == 2.5
    kept = check(two, 2.0)                                              # an explicit 2.0 is not capped either
    assert kept.status == "fail" and kept.threshold == 2.0 and kept.evidence["attainable"]
    impossible = check(two, 2.5)                                        # above the bound of two inputs
    assert impossible.status == "fail" and not impossible.evidence["attainable"]
    assert "not attainable" in impossible.summary
    assert check(two, 1.2).status == "pass"


def test_requested_floor_equal_to_the_bound_is_attainable():           # #3646 review
    orthogonal = {"train": {"x": np.array([1.0, -1, 0, 0]), "y": np.array([0.0, 0, 1, -1])}}
    at_bound = audit_dataset(orthogonal, tolerances={"min_effective": 2.0})["diversity.effective"]
    assert at_bound.value == pytest.approx(2.0) and at_bound.status == "pass"
    assert at_bound.evidence["attainable"] and "not attainable" not in at_bound.summary
    one = audit_dataset({"train": {"x": np.array([1.0, -1, 0, 2])}},
                        tolerances={"min_effective": 1.0})["diversity.effective"]
    assert one.status == "pass" and one.evidence["attainable"]
    q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))   # rotated 2^3 design: 2.999... in floats
    design = np.array([[i, j, k] for i in (-1.0, 1) for j in (-1.0, 1) for k in (-1.0, 1)]) @ q
    rotated = audit_dataset({"train": {f"x{i}": design[:, i] for i in range(3)}},
                            tolerances={"min_effective": 3.0})["diversity.effective"]
    assert rotated.value == pytest.approx(3.0) and rotated.status == "pass"


def test_diversity_bound_ignores_constant_and_non_finite_inputs():     # #3646
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(2, 200))
    one = audit_dataset({"train": {"x": x, "k": np.full(200, 3.0)}})["diversity.effective"]
    assert one.status == "not-applicable" and one.evidence["achievable"] == 1   # only one column varies
    two = audit_dataset({"train": {"x": x, "y": y, "k": np.full(200, 3.0)}})["diversity.effective"]
    assert two.status == "pass" and two.evidence["achievable"] == 2 and two.threshold == 1.5
    for bad, finite in ((np.nan, "warn"), (np.inf, "fail")):            # NaN is a missing value, inf an error
        card = audit_dataset({"train": {"x": np.r_[bad, x[1:]], "y": y}})
        assert card["diversity.effective"].status == "not-applicable"   # a NaN count must not pass
        assert card["finite"].status == finite


@pytest.mark.parametrize("n_cols", [2, 3, 8])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_inputs_give_a_card_whatever_the_width(n_cols, bad):  # #3764
    """With three or more columns the eigensolver raised LinAlgError on NaN before the finite guard."""
    m = np.random.default_rng(0).normal(size=(40, n_cols))
    m[0, 0] = bad
    cols = {f"x{i}": m[:, i] for i in range(n_cols)}
    card = audit_dataset({"train": {k: v[:30] for k, v in cols.items()},
                          "test": {k: v[30:] for k, v in cols.items()}})
    assert card["diversity.effective"].status == "not-applicable"
    assert card["finite"].status == ("warn" if np.isnan(bad) else "fail")


def test_effective_sample_count_is_nan_on_non_finite_values():     # #3764
    m = np.random.default_rng(0).normal(size=(20, 3))
    m[0, 0] = np.nan
    assert np.isnan(effective_sample_count(m))


def test_non_finite_generator_samples_give_a_card():                # #3764
    """A NaN generator count made the ratio NaN, which compares as "not below" and passed."""
    splits = {"train": {"a": np.random.default_rng(0).normal(size=(30, 4, 4))}}
    card = audit_dataset(splits, inputs=["a"], generator=lambda n, s: np.full((n, 4, 4), np.nan))
    assert card["diversity.effective"].status == "not-applicable"


def test_impossible_requested_floor_fails_even_within_round_off():     # #3764
    orthogonal = {"train": {"x": np.array([1.0, -1, 0, 0]), "y": np.array([0.0, 0, 1, -1])}}
    for floor in (2.0000000001, 2.0 + 1e-12, np.nextafter(2.0, 3.0)):    # above the bound of 2 by less than 1e-9
        c = audit_dataset(orthogonal, tolerances={"min_effective": floor})["diversity.effective"]
        assert c.status == "fail" and not c.evidence["attainable"], floor
    assert audit_dataset(orthogonal, tolerances={"min_effective": np.nan})["diversity.effective"].status == "fail"
    at = audit_dataset(orthogonal, tolerances={"min_effective": 2.0})["diversity.effective"]
    assert at.status == "pass" and at.evidence["attainable"]            # the bound itself still passes


def _leaky_split(nan_at=None):
    """30 train / 10 test rows: test row 4 copies train row 7, train row 12 copies train row 3."""
    rng = np.random.default_rng(0)
    tr, te = rng.normal(size=(30, 3)), rng.normal(size=(10, 3))
    te[4], tr[12] = tr[7], tr[3]
    if nan_at:
        {"train": tr, "test": te}[nan_at[0]][nan_at[1], 0] = np.nan
    return {"train": {f"x{i}": tr[:, i] for i in range(3)}, "test": {f"x{i}": te[:, i] for i in range(3)}}


@pytest.mark.parametrize("nan_at", [None, ("train", 0), ("test", 0), ("train", 20), ("test", 9)])
def test_rows_with_nan_are_left_out_of_duplicates_and_leakage(nan_at):    # #3765
    """One NaN made every distance NaN: real copies were missed and every test row was flagged as leaked."""
    card = audit_dataset(_leaky_split(nan_at))
    dup, lk = card["diversity.duplicates"], card["leakage"]
    assert dup.status == "fail" and dup.evidence["train"]["exact"] == 2
    assert lk.status == "fail" and lk.evidence["n_flagged"] == 1 and lk.evidence["pairs"][0][:2] == (4, 7)
    if nan_at:
        split, row = nan_at
        assert dup.evidence[split]["excluded"] == [row] and "left out for NaN or inf" in dup.summary
        assert lk.evidence[f"excluded_{split}"] == [row] and f"1 {split}" in lk.summary
    else:
        assert "left out" not in dup.summary + lk.summary


def test_a_split_without_finite_rows_is_not_compared():                 # #3765
    splits = _leaky_split()
    splits["train"] = {k: np.full_like(v, np.nan) for k, v in splits["train"].items()}
    card = audit_dataset(splits)
    dup = card["diversity.duplicates"]
    assert dup.status == "pass" and dup.evidence["test"]["n_valid"] == 10     # test is still compared on its own
    assert "train: not compared (0 of 30 rows without NaN or inf; a pair needs two)" in dup.summary
    assert card["leakage"].status == "not-applicable"
    splits["test"] = {k: np.full_like(v, np.nan) for k, v in splits["test"].items()}
    assert audit_dataset(splits)["diversity.duplicates"].status == "not-applicable"


_E, _NAN, _X3 = np.array([]), np.full(3, np.nan), np.array([0.0, 1.0, 2.0])


@pytest.mark.parametrize(("train", "test", "duplicates"), [
    (_X3, _E, "pass"),               # train is still compared; the empty test split is not
    (_E, _X3, "pass"),               # raised in np.ptp on the empty train split
    (_NAN, _E, "not-applicable"),    # passed, though neither split has a pair to compare
    (_E, _E, "not-applicable"),
    (np.array([1.0]), None, "not-applicable"),   # one row: no pair, not zero copies
], ids=["empty-test", "empty-train", "nan-train-empty-test", "both-empty", "one-row-train"])
def test_nothing_to_compare_is_not_a_pass(train, test, duplicates):      # #3765
    """An empty or all-invalid split gives no comparison: not applicable, never a pass and never an exception."""
    splits = {"train": {"x": train}} if test is None else {"train": {"x": train}, "test": {"x": test}}
    card = audit_dataset(splits)
    dup, eff, lk = card["diversity.duplicates"], card["diversity.effective"], card["leakage"]
    assert dup.status == duplicates and eff.status == "not-applicable" and lk.status == "not-applicable"
    if duplicates == "pass":
        assert "not compared" in dup.summary                    # absent comparison told apart from zero copies
    if test is not None:
        assert lk.summary.startswith("nothing to compare")
    assert json.loads(card.to_json())


def test_near_duplicates_and_leakage_report_rows_of_the_input():        # #3765
    x = np.random.default_rng(0).normal(size=(10, 3))
    x[7], x[0, 1] = x[3], np.inf
    r = near_duplicates(x)
    assert (r["n"], r["n_valid"], r["excluded"], r["exact"]) == (10, 9, [0], 2) and r["pairs"][0][:2] == (3, 7)
    lk = leakage(x, x[[5, 0]])
    assert lk["n_flagged"] == 1 and lk["pairs"][0][:2] == (0, 5) and lk["excluded_test"] == [1]


@pytest.mark.parametrize("draw", ["identical", "zeros", "single", "copies"])
@pytest.mark.parametrize("fields", [True, False])
def test_a_generator_that_does_not_vary_is_reported(draw, fields):       # #3765
    """Its count is 0 (the ratio was eff / 1e-300, a pass, and for fields the empty spectrum raised) or, for copies
    of a row that the mean does not reproduce exactly, 1 from round-off (a ratio that passed)."""
    rng = np.random.default_rng(0)
    shape = (4, 4) if fields else (2,)
    row = rng.normal(size=(1, *shape))
    make = {"identical": lambda n: np.ones((n, *shape)), "zeros": lambda n: np.zeros((n, *shape)),
            "single": lambda n: rng.normal(size=(1, *shape)), "copies": lambda n: np.repeat(row, n, 0)}[draw]
    if fields:
        splits, inputs = {"train": {"a": rng.normal(size=(30, 4, 4))}}, ["a"]
    else:
        splits, inputs = {"train": {"x": rng.normal(size=30), "y": rng.normal(size=30)}}, ["x", "y"]
    e = audit_dataset(splits, inputs=inputs, generator=lambda n, s: make(n))["diversity.effective"]
    assert e.status == "not-applicable" and "do not vary" in e.summary


@pytest.mark.parametrize("m", [4, 7, 16, 33])
def test_spectrum_with_nothing_beyond_the_mean_shell_is_reported(m):    # #3765
    """Constant fields: the FFT leaves the other shells at exactly 0 or at round-off, depending on the size."""
    fields = {"train": {"a": np.random.default_rng(0).normal(size=(30, m, m))}}
    card = audit_dataset(fields, inputs=["a"], generator=lambda n, s: np.random.default_rng(s).normal(size=(n, 1, 1))
                         * np.full((n, m, m), 0.3))
    assert card["diversity.spectrum"].status == "not-applicable"
    one = audit_dataset({"train": {"a": fields["train"]["a"][:1]}}, inputs=["a"],   # one sample: one drawn
                        generator=lambda n, s: np.random.default_rng(s).normal(size=(n, 4, 4)))
    assert one["diversity.effective"].status == "not-applicable"


@pytest.mark.parametrize("scale", [1e-300, 1e-150, 1e150, 1e300])
def test_generator_far_from_unit_scale_gives_a_card(scale):              # #3765
    """X.T @ X overflowed (LinAlgError) or underflowed to a count of 0 (division by zero); the spectrum overflowed."""
    fields = {"train": {"a": np.random.default_rng(0).normal(size=(30, 4, 4))}}
    card = audit_dataset(fields, inputs=["a"], generator=lambda n, s: scale * np.random.default_rng(s).normal(size=(n, 4, 4)))
    assert card["diversity.effective"].status == "pass"              # the count does not depend on scale
    assert card["diversity.spectrum"].status in ("fail", "not-applicable")   # never a pass at another scale
    x = np.random.default_rng(1).normal(size=(20, 4))
    assert effective_sample_count(scale * x) == pytest.approx(effective_sample_count(x))


def test_empty_generator_draw_and_empty_test_split():                     # #3765
    fields = {"train": {"a": np.random.default_rng(0).normal(size=(30, 4, 4))}}
    e = audit_dataset(fields, inputs=["a"], generator=lambda n, s: np.zeros((0, 4, 4)))["diversity.effective"]
    assert e.status == "not-applicable" and "0 drawn" in e.summary
    lk = leakage(np.random.default_rng(0).normal(size=(5, 3)), np.zeros((0, 3)))
    assert lk["n_test"] == 0 and lk["n_flagged"] == 0


def test_five_percent_leakage_fails(darcy_set):
    d = {"train": dict(darcy_set["train"]), "test": {k: v.copy() for k, v in darcy_set["test"].items()}}
    d["test"]["a"][3] = d["train"]["a"][17]                             # 1 of 20 test samples = 5 %
    d["test"]["u"][3] = d["train"]["u"][17]
    card = audit_dataset(d, physics="darcy", generator=generator)
    lk = card["leakage"]
    assert lk.status == "fail" and lk.value == pytest.approx(0.05)
    assert lk.evidence["pairs"][0][:2] == (3, 17)


def test_building_blocks_against_closed_forms():
    rng = np.random.default_rng(0)
    pattern = rng.standard_normal(50)
    assert effective_sample_count(np.outer(rng.standard_normal(30), pattern)) == pytest.approx(1.0)
    iso = rng.standard_normal((2000, 5))
    assert effective_sample_count(iso) == pytest.approx(5.0, rel=0.05)  # isotropic: every direction counts
    x = rng.standard_normal((40, 8))
    x[7] = x[3]
    assert near_duplicates(x)["exact"] == 2
    lk = leakage(x, np.vstack([x[:2] + 1e-9, rng.standard_normal((8, 8))]))
    assert lk["n_flagged"] == 2 and lk["fraction"] == pytest.approx(0.2)
    a = generator(1, 5)[0]
    r = darcy_consistency(a, ob.darcy_2d(a, 1.0))
    assert r["solve"] == 0.0 and r["flux"] < 1e-12 and r["bc"] < 0.02


def test_finite_constraints_and_units():
    d = {"train": {"x": np.array([1.0, 2.0, np.nan]), "y": np.array([2.0, 4.0, 6.0])},
         "test": {"x": np.array([np.inf]), "y": np.array([1.0])}}
    card = audit_dataset(d, inputs=["x", "y"], units={"x": "m", "y": "furlongs per fortnight"},
                         expected_units={"x": "s"}, constraints=["y == 2 * x", "y > 0"])
    assert card["finite"].status == "fail" and "test/x" in card["finite"].summary
    assert card["constraint: y == 2 * x"].status == "fail"              # the NaN row and the test row
    assert card["units"].status == "fail" and "expected s" in card["units"].summary
    assert card["physics"].status == "not-applicable"
    nan_only = audit_dataset({"train": {"x": np.array([1.0, np.nan])}}, missing_documented=["x"])
    assert nan_only["finite"].status == "warn" and "documented" in nan_only["finite"].summary


LOCAL_ZOO = ["airfoil_rans_cst_re4e6", "heatsink_forced_convection", "heatsink_natural_convection",
             "rover_contact_grc1_viper", "single_wheel_tests"]


@pytest.mark.parametrize("name", LOCAL_ZOO + ["burgers_1d_li2021", "darcy_2d_li2021"])
def test_zoo_datasets_pass_the_audit(name):
    from pinneapple_data.audit import audit_zoo_dataset
    from pinneapple_hub.zoo._artifacts import ArtifactUnavailableError
    try:
        card = audit_zoo_dataset(name)
    except ArtifactUnavailableError as e:                               # Hub-only sets need the network
        pytest.skip(f"{name} not available offline: {e}")
    assert card.passed, str(card)
    assert not [c for c in card.checks if c.status == "fail"]


@pytest.mark.parametrize("name", LOCAL_ZOO)
def test_stored_audit_cards_are_current(name):
    from pinneapple_hub.zoo import datasets as zd
    stored = zd.audit_card(name)
    assert stored is not None and stored["schema"] == "dataset-audit/v1"
    fresh = zd.audit(name, offline=True).to_dict()
    assert stored["decision"] == fresh["decision"]
    assert [(c["id"], c["status"]) for c in stored["checks"]] == [(c["id"], c["status"]) for c in fresh["checks"]]
    assert "## Physics audit" in zd.info(name).to_markdown()


@pytest.mark.parametrize("offset", [0.0, 1e3, 1e6])
def test_exact_copies_are_found_whatever_the_rounding(offset):
    """|a|^2 + |b|^2 - 2 a.b put exact copies of 1000-wide rows up to 1.4 apart (offset 1e6) and, on some CI CPUs,
    ~1e-7 apart even for small rows, so near_duplicates and leakage missed them when copies were half the set."""
    rng = np.random.default_rng(1)
    x = offset + rng.normal(size=(6, 1000))
    x = np.vstack([x, x[:2], x[:1]])                                  # rows 0 and 1 copied: 5 rows with a copy
    r = near_duplicates(x)
    assert r["exact"] == 5 and r["near"] == 5
    assert all(d == 0.0 for *_, d in r["pairs"])
    lk = leakage(x[:6], x[:2])
    assert lk["n_flagged"] == 2 and lk["fraction"] == 1.0
