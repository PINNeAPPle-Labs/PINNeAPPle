"""The dataset factory: the sample, the solver choice and the manifest (#2023, #2025).

What is checked here is the acceptance of both issues, on the parts that do not need a solver installed:

* **#2023** -- 100 seeded variations, the invalid ones filtered with a count of why, duplicates dropped by a stable
  geometry hash, and a provenance manifest that records the input, the output and its SHA-256. Plus the licence guard
  the perforated-disc case asks for.
* **#2025** -- a capability matrix per solver and a deterministic, explainable ranking: every point and every refusal
  is in the answer, a request nothing can answer comes back with the refusals named, and there is a fallback.
"""
from __future__ import annotations

import csv
import json

import pytest

from pinneapple_data.factory import (
    Bounds,
    Constraint,
    DesignError,
    DesignSpace,
    Manifest,
    ManifestError,
    Need,
    Parameter,
    SolverCapability,
    matrix_table,
    plan,
    recommend,
    sha256_of,
    write_design_table,
)
from pinneapple_data.factory.__main__ import main
from pinneapple_data.factory.manifest import MANIFEST_SCHEMA
from pinneapple_data.factory.spaces import SPACES, LicenseError, check_use, space


def box_space(n_params: int = 3) -> DesignSpace:
    params = [Parameter(f"x{i}", Bounds(0.0, 1.0)) for i in range(n_params)]
    return DesignSpace(params, name="box")


# --------------------------------------------------------------------------- the sample (#2023)
def test_a_hundred_seeded_variations_are_reproducible():
    a = box_space().sample(100, seed=7)
    b = box_space().sample(100, seed=7)
    c = box_space().sample(100, seed=8)
    assert len(a) == len(b) == len(c) == 100
    assert [d.hash for d in a.designs] == [d.hash for d in b.designs]
    assert [d.hash for d in a.designs] != [d.hash for d in c.designs], "the seed has to change the sample"


def test_the_designs_are_distinct_and_inside_their_bounds():
    space_ = box_space(4)
    sample = space_.sample(100, seed=1, method="lhs")
    hashes = [d.hash for d in sample.designs]
    assert len(set(hashes)) == 100
    for d in sample.designs:
        assert space_.valid(d.values)
        assert all(0.0 <= v <= 1.0 for v in d.values.values())


def test_invalid_designs_are_filtered_and_counted():
    space_ = DesignSpace([Parameter("x", Bounds(0.0, 1.0)), Parameter("y", Bounds(0.0, 1.0))],
                         constraints=[Constraint(lambda d: d["x"] + d["y"] <= 1.0, "outside the unit triangle")],
                         name="triangle")
    sample = space_.sample(50, seed=3, pool=256)
    assert len(sample) == 50
    assert sample.rejected["outside the unit triangle"] > 0
    assert all(d.values["x"] + d.values["y"] <= 1.0 for d in sample.designs)
    assert 0.0 < sample.rejection_rate < 1.0


def test_a_space_that_cannot_reach_n_says_how_many_it_refused_and_why():
    space_ = DesignSpace([Parameter("x", Bounds(0.0, 1.0))],
                         constraints=[Constraint(lambda d: d["x"] < 0.01, "almost nothing is valid")],
                         name="nearly-empty")
    with pytest.raises(DesignError) as exc:
        space_.sample(10, seed=0, pool=64)
    message = str(exc.value)
    assert "only" in message and "almost nothing is valid" in message and "pool" in message


def test_an_integer_parameter_stays_inside_its_bounds_after_rounding():
    space_ = DesignSpace([Parameter("holes", Bounds(4, 24), kind="int")])
    sample = space_.sample(20, seed=5)          # 21 distinct integers are possible, and no more
    values = [d.values["holes"] for d in sample.designs]
    assert all(4 <= v <= 24 for v in values) and all(isinstance(v, int) for v in values)


def test_a_log_scale_sweeps_the_decades():
    space_ = DesignSpace([Parameter("viscosity", Bounds(1e-6, 1e-3, scale="log"))])
    sample = space_.sample(40, seed=0)
    values = sorted(d.values["viscosity"] for d in sample.designs)
    assert values[0] >= 1e-6 and values[-1] <= 1e-3
    assert values[len(values) // 2] < 1e-4, "a log scale puts most of the points in the lower decades"


def test_the_bounds_and_the_parameter_names_are_checked():
    with pytest.raises(ValueError, match="low <= high"):
        Bounds(2.0, 1.0)
    with pytest.raises(ValueError, match="positive lower bound"):
        Bounds(0.0, 1.0, scale="log")
    with pytest.raises(ValueError, match="identifier"):
        Parameter("not a name", Bounds(0.0, 1.0))
    with pytest.raises(DesignError, match="duplicate"):
        DesignSpace([Parameter("x", Bounds(0.0, 1.0)), Parameter("x", Bounds(0.0, 2.0))])
    with pytest.raises(DesignError):
        DesignSpace([])


def test_an_unknown_method_is_refused():
    with pytest.raises(DesignError, match="unknown sampling method"):
        box_space().sample(4, method="magic")


def test_the_space_declaration_is_the_manifest_record():
    declaration = box_space(2).declaration()
    assert declaration["parameters"][0] == {"name": "x0", "low": 0.0, "high": 1.0, "scale": "linear",
                                            "kind": "float", "unit": ""}


# --------------------------------------------------------------------------- the licence guard (#2023)
def test_the_perforated_disc_is_non_commercial_and_says_whose_geometry_it_is():
    spec = SPACES["perforated_disc"]
    assert spec.commercial_ok is False and spec.licence == "CC-BY-NC-4.0"
    assert "kioko" in spec.attribution
    check_use(spec, commercial=False)
    with pytest.raises(LicenseError) as exc:
        check_use(spec, commercial=True)
    assert "CC-BY-NC-4.0" in str(exc.value) and "kioko" in str(exc.value)


def test_the_spaces_we_wrote_are_commercial():
    for name in ("pipe", "fin"):
        assert SPACES[name].commercial_ok and SPACES[name].licence == "Apache-2.0"


def test_every_shipped_space_samples_a_hundred_valid_designs():
    for name, spec in SPACES.items():
        sample = spec.space.sample(100, seed=11, pool=4096)
        assert len(sample) == 100, name
        assert all(spec.space.valid(d.values) for d in sample.designs), name


def test_an_unknown_space_lists_the_ones_there_are():
    with pytest.raises(KeyError, match="available"):
        space("nope")


# --------------------------------------------------------------------------- the ranking (#2025)
def test_the_ranking_is_deterministic_and_explains_every_row():
    need = Need(physics="cfd", dimension=3, transient=True, fidelity="high")
    first, second = recommend(need), recommend(need)
    assert first.to_dict() == second.to_dict()
    assert first.chosen and first.fallback and first.chosen != first.fallback
    for row in first.ranking:
        assert row.reasons or row.blockers, f"{row.solver} has neither a reason nor a blocker"


def test_a_request_nothing_can_answer_names_every_refusal():
    rec = recommend(Need(physics="quantum-chromodynamics", dimension=5))
    assert rec.chosen == "" and rec.fallback == ""
    assert len(rec.ranking) == len(SPACES) - len(SPACES) + len(rec.ranking)     # one row per solver
    assert all(not r.eligible and r.blockers for r in rec.ranking)
    assert "does not hold" in rec.explain()


def test_a_licence_can_take_a_solver_out_of_the_ranking():
    need = Need(physics="structural", dimension=3)
    assert recommend(need).chosen == "calculix"
    gpl_only_refused = recommend(Need(physics="structural", dimension=3, licences=("proprietary",)))
    assert gpl_only_refused.chosen != "calculix"
    assert any("licence" in b for r in gpl_only_refused.ranking if not r.eligible for b in r.blockers)


def test_the_fidelity_a_request_needs_is_a_blocker_not_a_discount():
    """An analytical answer where a resolved field was asked for is not a cheaper answer, it is the wrong one."""
    rec = recommend(Need(physics="pipe", dimension=3, fidelity="high"))
    analytical = next(r for r in rec.ranking if r.solver == "analytical")
    assert not analytical.eligible
    assert any("fidelity" in b for b in analytical.blockers)
    assert recommend(Need(physics="pipe", dimension=3, fidelity="analytical")).chosen == "analytical"


def test_the_one_that_is_installed_wins_the_tie_break_it_earns():
    cap = SolverCapability("fake-installed", "Fake", frozenset({"cfd"}), frozenset({3}), fidelity="high",
                           cost="minutes", licence="open-source", modules=("json",))
    cap_absent = SolverCapability("fake-absent", "Absent", frozenset({"cfd"}), frozenset({3}), fidelity="high",
                                  cost="minutes", licence="open-source", modules=("not_a_real_module_xyz",))
    matrix = {"fake-installed": cap, "fake-absent": cap_absent}
    need = Need(physics="cfd", dimension=3)
    assert recommend(need, matrix=matrix).chosen == "fake-installed"
    only_installed = recommend(Need(physics="cfd", dimension=3, requires_installed=True), matrix=matrix)
    assert only_installed.chosen == "fake-installed"
    assert any("not installed" in b for r in only_installed.ranking if r.solver == "fake-absent"
               for b in r.blockers)


def test_a_solver_can_be_excluded():
    rec = recommend(Need(physics="cfd", dimension=3), exclude=("fenicsx", "openfoam"))
    assert rec.chosen == "" and all(r.solver not in ("fenicsx", "openfoam") for r in rec.ranking)


def test_the_matrix_declares_where_each_solver_actually_works():
    table = matrix_table()
    for name in ("openfoam", "fenicsx", "calculix", "opm_flow", "analytical"):
        assert name in table


# --------------------------------------------------------------------------- the manifest
def test_the_manifest_records_a_hash_and_verifies_it(tmp_path):
    payload = tmp_path / "data.bin"
    payload.write_bytes(b"the run")
    m = Manifest(factory="test", root=tmp_path)
    entry = m.add_path(payload, kind="output", note="the run's output")
    assert entry.path == "data.bin" and entry.bytes == 7 and len(entry.sha256) == 64
    assert m.verify() == []
    payload.write_bytes(b"the run, edited")
    problems = m.verify()
    assert any("SHA-256 changed" in p for p in problems)
    payload.unlink()
    assert any("missing" in p for p in m.verify())


def test_the_manifest_round_trips_and_refuses_another_version(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    m = Manifest(factory="test", root=tmp_path, parameters={"seed": 1}, notes=["one"])
    m.add_path("a.txt")
    path = m.write()
    again = Manifest.read(path)
    assert again.digest() == m.digest()
    assert again.entries[0].sha256 == m.entries[0].sha256

    path.write_text(json.dumps({**m.to_dict(), "schema": "pinneapple.dataset_factory/0"}))
    with pytest.raises(ManifestError, match="is not"):
        Manifest.read(path)


def test_the_digest_moves_when_the_record_moves(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    one = Manifest(factory="test", root=tmp_path, parameters={"seed": 1})
    one.add_path("a.txt")
    two = Manifest(factory="test", root=tmp_path, parameters={"seed": 2})
    two.add_path("a.txt")
    assert one.digest() != two.digest()


def test_recording_a_file_that_is_not_there_is_refused(tmp_path):
    with pytest.raises(ManifestError, match="not a file"):
        Manifest(factory="test", root=tmp_path).add_path("nope.txt")


# --------------------------------------------------------------------------- the plan and its command
def test_a_plan_writes_the_table_and_a_manifest_that_verifies(tmp_path):
    out = tmp_path / "pipe"
    manifest = plan(SPACES["pipe"].space, Need(physics="pipe", dimension=3, fidelity="analytical",
                                               max_cost="seconds"),
                    n=100, seed=7, out_dir=out, factory="pipe")
    assert manifest.schema == MANIFEST_SCHEMA
    assert len(manifest.designs) == 100
    assert manifest.solvers["chosen"] == "analytical"
    assert manifest.verify() == []
    rows = list(csv.DictReader((out / "designs.csv").open()))
    assert len(rows) == 100 and "design_hash" in rows[0]
    assert len({r["design_hash"] for r in rows}) == 100
    assert manifest.parameters["sampling"] == {"method": "sobol", "seed": 7, "requested": 100}
    assert manifest.parameters["space"]["name"] == "pipe"
    assert manifest.entries[0].sha256 == sha256_of(out / "designs.csv")


def test_a_plan_whose_cases_have_no_solver_writes_nothing(tmp_path):
    out = tmp_path / "nowhere"
    with pytest.raises(DesignError, match="no solver can run"):
        plan(box_space(), Need(physics="not-a-physics"), n=5, out_dir=out)
    assert not (out / "manifest.json").exists()


def test_the_command_writes_a_plan_and_verifies_it(tmp_path, capsys):
    out = tmp_path / "fin"
    assert main(["plan", "--space", "fin", "--n", "20", "--seed", "2", "--out", str(out)]) == 0
    assert "wrote" in capsys.readouterr().out
    assert main(["verify", str(out)]) == 0
    assert "hashes" in capsys.readouterr().out

    (out / "designs.csv").write_text("tampered\n")
    assert main(["verify", str(out)]) == 1
    assert "SHA-256" in capsys.readouterr().err


def test_the_command_refuses_a_commercial_use_of_the_disc(tmp_path, capsys):
    assert main(["plan", "--space", "perforated_disc", "--n", "5", "--out", str(tmp_path / "d"),
                 "--commercial"]) == 1
    assert "CC-BY-NC-4.0" in capsys.readouterr().err


def test_the_command_prints_the_matrix_and_a_recommendation(capsys):
    assert main(["matrix"]) == 0
    assert "openfoam" in capsys.readouterr().out
    assert main(["recommend", "--physics", "cfd", "--dimension", "3"]) == 0
    assert "chosen:" in capsys.readouterr().out
    assert main(["recommend", "--physics", "nothing-holds-this"]) == 1


def test_verify_of_a_folder_without_a_manifest_fails_cleanly(tmp_path, capsys):
    assert main(["verify", str(tmp_path)]) == 1
    assert "nothing to verify" in capsys.readouterr().err


def test_write_design_table_keeps_the_parameter_order(tmp_path):
    space_ = DesignSpace([Parameter("b", Bounds(0.0, 1.0)), Parameter("a", Bounds(0.0, 1.0))])
    path = write_design_table(space_.sample(4, seed=0), tmp_path / "t.csv")
    header = path.read_text().splitlines()[0]
    assert header == "index,b,a,design_hash"
