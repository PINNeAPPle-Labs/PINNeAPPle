"""PINNeAPPle Lab: runs, caching, validation status, failures, sweeps, datasets, export and catalogue."""
import json
import os
import socket
import subprocess
import sys
import time

import numpy as np
import pytest

from pinneapple_lab import Experiment, LabStore, available, register, run, sweep
from pinneapple_lab.__main__ import main as cli


@register
class _Square(Experiment):
    name = "_test_square"
    description = "y = a x^2 sampled on a grid; fails validation when a < 0 and crashes when a is None."
    params = {"a": 1.0, "n": 5}
    space = {"a": (0.5, 2.0), "n": [3, 5, 7]}

    def run(self, ctx):
        if ctx.params["a"] is None:
            raise ValueError("a is required")
        with ctx.stage("compute"):
            x = np.linspace(0, 1, ctx.params["n"])
            y = ctx.params["a"] * x ** 2
        ctx.input("x", x)
        ctx.output("y", y)
        ctx.metric("y_max", float(y.max()))
        ctx.metric("loss", float(y.sum()), step=0)
        ctx.check("non_negative", bool((y >= 0).all()))
        ctx.check("max_value", value=float(y.max()), reference=ctx.params["a"], rtol=1e-12)
        ds = ctx.dataset("curves", units={"y": "m"})
        for xi, yi in zip(x, y, strict=True):
            ds.add(point=np.array([xi, yi]), a=ctx.params["a"], label="pos" if yi >= 0 else "neg")


def test_run_records_everything_and_is_cached(tmp_path):
    root = str(tmp_path)
    r = run("_test_square", {"a": 2.0}, root=root)
    assert r.status == "completed" and r.metrics["y_max"] == 2.0
    for f in ("run.json", "metrics.json", "validation.json", "log.txt", "progress.json", "inputs/x.npy",
              "outputs/y.npy", "datasets/curves/card.json"):
        assert os.path.exists(os.path.join(r.dir, f)), f
    rec = json.load(open(os.path.join(r.dir, "run.json")))
    assert rec["params"] == {"a": 2.0, "n": 5} and rec["validation"] == {"total": 2, "failed": 0}
    assert rec["stages"][0]["name"] == "compute"
    assert rec["code"]["files"] == ["code/test_lab.py"] and os.path.exists(os.path.join(r.dir, "code/test_lab.py"))
    again = run("_test_square", {"a": 2.0}, root=root)
    assert again.status == "cached:completed" and again.run_id == r.run_id
    card = json.load(open(os.path.join(r.dir, "datasets/curves/card.json")))
    assert card["n_samples"] == 5 and card["schema"]["point"]["shape"] == [2]


def test_failed_validation_and_crash_are_recorded(tmp_path):
    root = str(tmp_path)
    bad = run("_test_square", {"a": -1.0}, root=root)
    assert bad.status == "failed_validation"
    crash = run("_test_square", {"a": None}, root=root)
    assert crash.status == "failed" and "a is required" in crash.error
    st = LabStore(root).status()["_test_square"]
    assert st == {"failed_validation": 1, "failed": 1}
    with pytest.raises(KeyError):
        run("_test_square", {"b": 1}, root=root)


@register
class _Restartable(Experiment):
    name = "_test_interrupted"

    def run(self, ctx):
        ctx.metric("restarted", 1)


def test_killed_run_is_interrupted_and_same_parameters_restart(tmp_path):
    code = f"""
import time
from pinneapple_lab import Experiment, register, run
@register
class Waiting(Experiment):
    name = "_test_interrupted"
    def run(self, ctx):
        with ctx.stage("waiting"):
            print("READY", flush=True)
            time.sleep(60)
run("_test_interrupted", root={str(tmp_path)!r})
"""
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "READY"
    finally:
        proc.kill()
        proc.wait(timeout=10)

    store = LabStore(str(tmp_path))
    record = json.load(open(os.path.join(store.run_dir("_test_interrupted", _Restartable.run_id({})),
                                 "run.json")))
    assert record["owner"]["pid"] > 0 and record["owner"]["host"] == socket.gethostname()
    assert record["owner"]["heartbeat"] >= record["started"]
    interrupted = store.runs("_test_interrupted")[0]
    assert interrupted["status"] == "interrupted"
    progress = json.load(open(os.path.join(store.run_dir("_test_interrupted", interrupted["run_id"]),
                                           "progress.json")))
    assert progress["stages"][0]["status"] == "interrupted"
    restarted = run("_test_interrupted", root=str(tmp_path))
    assert restarted.status == "completed" and restarted.metrics["restarted"] == 1


def test_live_owner_is_not_reaped_and_remote_stale_owner_can_be_deleted(tmp_path):
    store = LabStore(str(tmp_path), heartbeat_timeout=30)
    now = time.time()
    for run_id, owner in (
        ("live", {"pid": os.getpid(), "host": socket.gethostname(), "heartbeat": now}),
        ("stale", {"pid": 12, "host": "other-host", "heartbeat": now - 31}),
    ):
        folder = store.run_dir("_test_owners", run_id)
        os.makedirs(folder)
        record = {"run_id": run_id, "experiment": "_test_owners", "status": "running", "started": now - 60,
                  "owner": owner, "params": {}}
        with open(os.path.join(folder, "run.json"), "w") as f:
            json.dump(record, f)
        store.index_run(record, {}, {})
    assert store.reap() == [{"run_id": "stale", "experiment": "_test_owners"}]
    assert store.runs("_test_owners", status="running")[0]["run_id"] == "live"
    assert store.runs("_test_owners", status="interrupted")[0]["run_id"] == "stale"
    record = {"run_id": "stale-delete", "experiment": "_test_owners", "status": "running",
              "started": now - 60, "owner": {"pid": 12, "host": "other-host", "heartbeat": now - 31},
              "params": {}}
    folder = store.run_dir("_test_owners", "stale-delete")
    os.makedirs(folder)
    with open(os.path.join(folder, "run.json"), "w") as f:
        json.dump(record, f)
    store.index_run(record, {}, {})
    assert store.reap(delete=True) == [{"run_id": "stale-delete", "experiment": "_test_owners"}]
    assert not os.path.exists(folder)


def test_sweep_grid_and_samples_export_and_catalog(tmp_path):
    root = str(tmp_path)
    res = sweep("_test_square", grid={"a": [1.0, 2.0], "n": [3, 4]}, root=root)
    assert len(res) == 4 and all(r.ok for r in res)
    res2 = sweep("_test_square", samples=5, seed=1, root=root)
    assert len({r.run_id for r in res2}) == 5
    store = LabStore(root)
    assert len(store.runs("_test_square")) == 9
    tab = store.table("_test_square")
    assert {"param.a", "param.n", "metric.y_max"} <= set(tab.columns)
    samples = list(store.samples("_test_square", "curves"))
    assert len(samples) == 3 + 4 + 3 + 4 + sum(r_["params"]["n"] for r_ in store.runs("_test_square")[4:])
    card = store.export_dataset("_test_square", "curves", str(tmp_path / "curves.npz"))
    z = np.load(tmp_path / "curves.npz")
    assert z["point"].shape == (card["n_samples"], 2) and z["param__a"].shape == (card["n_samples"],)
    cat = store.catalog()
    text = open(cat).read()
    assert "_test_square" in text and "| run | status |" in text
    # the index can be rebuilt from the folders alone
    os.remove(store.db)
    assert LabStore(root).reindex() == 9


def test_samples_skip_runs_whose_arrays_are_not_on_disk(tmp_path):
    """Dataset shards are not versioned: a run committed as metadata only must not break the iterator, or no
    surrogate can be retrained from a fresh clone (car_surrogate over the 40 committed car LBM runs)."""
    root = str(tmp_path)
    res = sweep("_test_square", grid={"a": [1.0], "n": [3, 4]}, root=root)
    store = LabStore(root)
    assert len(list(store.samples("_test_square", "curves"))) == 3 + 4
    os.remove(os.path.join(store.run_dir("_test_square", res[0].run_id), "datasets", "curves", "samples.jsonl"))
    assert len(list(store.samples("_test_square", "curves"))) == 4


def test_builtin_experiments_run(tmp_path):
    root = str(tmp_path)
    assert {"oscillator", "heat_xtfc", "bondi_accretion", "accretion_flow", "cylinder_lbm"} <= set(available())
    r = run("oscillator", {"method": "rk4", "zeta": 0.2}, root=root)
    assert r.ok and r.metrics["rmse"] < 1e-6
    r = run("heat_xtfc", {"alpha": 0.2}, root=root)
    assert r.ok and r.metrics["rel_l2_error"] < 1e-3
    pytest.importorskip("numba")
    r = run("bondi_accretion", {"nr": 48, "t_end": 100.0}, root=root)
    assert r.ok and r.metrics["mdot_rel_error"] < 0.02
    r = run("accretion_flow", {"nr": 32, "ntheta": 16, "t_end": 60.0, "every": 20.0}, root=root)
    assert r.ok and r.metrics["frames"] == 4
    r = run("cylinder_lbm", {"Re": 30.0, "D": 8, "height": 4, "length": 8, "steps": 600, "save_every": 50}, root=root)
    assert r.ok and r.metrics["regime_shedding"] == 0
    assert LabStore(root).datasets("cylinder_lbm", "vorticity")[0]["n_samples"] == 6


def test_parallel_sweep_and_cli(tmp_path, capsys):
    root = str(tmp_path)
    res = sweep("oscillator", grid={"zeta": [0.1, 0.4], "method": ["rk4", "symplectic"]}, n_jobs=2, root=root)
    assert all(r.ok for r in res)
    assert cli(["--root", root, "status"]) == 0
    assert "oscillator" in capsys.readouterr().out
    assert cli(["--root", root, "run", "oscillator", "-p", "zeta=0.3"]) == 0
    assert cli(["--root", root, "report"]) == 0
    assert cli(["--root", root, "export", "oscillator", "trajectories", str(tmp_path / "osc.npz")]) == 0
    assert np.load(tmp_path / "osc.npz")["x"].shape[0] == 5


def test_law_discovery_experiments(tmp_path):
    root = str(tmp_path)
    r = run("kepler_law", root=root)
    assert r.ok and abs(r.metrics["Sun_exponent"] - 1.5) < 0.002
    assert abs(r.metrics["sun_to_jupiter_mass_ratio"] / 1047.35 - 1) < 0.01
    r = run("lorenz_discovery", root=root)
    assert r.ok and r.metrics["max_coefficient_rel_error"] < 0.05
    r = run("pendulum_video", {"seconds": 8.0, "predict_seconds": 3.0, "size": 120}, root=root)
    assert r.ok and r.metrics["g_rel_error"] < 0.02 and r.metrics["n_terms"] == 2
    sweep("oscillator", grid={"zeta": [0.1, 0.3], "omega": [1.0, 3.0]}, root=root)
    r = run("oscillator_discovery", root=root)
    assert r.ok and r.metrics["n_trajectories"] == 4 and r.metrics["omega_rel_error_median"] < 0.01


def test_repo_results_import_and_dataset_catalog(tmp_path):
    root = str(tmp_path)
    sources = ["burgers_pinn", "fin_inverse_2d", "lbm_strouhal"]
    by = {s: run("repo_results", {"source": s}, root=root) for s in sources}
    assert all(r.ok for r in by.values()), [r.status for r in by.values()]
    assert by["burgers_pinn"].metrics["rel_l2_vs_exact"] < 0.1
    assert abs(by["fin_inverse_2d"].metrics["h_pinn_mean"] / 15.0 - 1) < 0.05
    store = LabStore(root)
    assert store.datasets("repo_results", "temperature_fields_2d")[0]["n_samples"] == 5
    text = open(store.datasets_catalog()).read()
    assert "`repo_results` / `strouhal`" in text and "-g source=" in text


def test_repo_results_coldplate_keeps_the_studys_own_verdict(tmp_path):
    """The FNO cold plate was rejected by its own study. The import has to reproduce that, not round it up: the
    check records come from the result file, so the run ends in failed_validation and the numbers stay visible."""
    r = run("repo_results", {"source": "coldplate_fno"}, root=str(tmp_path))
    assert r.status == "failed_validation", r.status
    v = json.load(open(os.path.join(r.dir, "validation.json")))
    by = {c["name"]: c for c in v}
    assert by["coldplate_reference_relative_l2"]["passed"], "the surrogate does reproduce the solver to 2.5 %"
    assert not by["coldplate_flux_balance_net_boundary_flux_source"]["passed"]
    assert by["coldplate_flux_balance_net_boundary_flux_source"]["max"] == 0.02, "the limit comes from the study"
    assert r.metrics["solver_ms_per_layout"] > r.metrics["infer_ms_per_layout"]


def test_repo_results_imports_the_stack_examples_with_their_own_checks(tmp_path):
    """Eighteen stack examples each commit a summary with their own checks and a decision. Importing them one by one
    lets the lab mirror those decisions: an approved stack completes, a rejected one ends in failed_validation with
    the exact checks the study failed, not a rounded-off pass."""
    root = str(tmp_path)
    ok = run("repo_results", {"source": "nvidia_robotsim_pick_and_place"}, root=root)
    assert ok.status == "completed"
    assert len(json.load(open(os.path.join(ok.dir, "validation.json")))) == 12
    # o cold-plate foi refeito e hoje sai APPROVED; quem continua em REVIEW é a percepção do robô
    rej = run("repo_results", {"source": "nvidia_omniverse_robotsim_worldmodel_perception"}, root=root)
    assert rej.status == "failed_validation"
    checks = json.load(open(os.path.join(rej.dir, "validation.json")))
    assert len(checks) == 6 and sum(1 for c in checks if not c["passed"]) == 3


def test_repo_results_imports_the_naca0012_surrogate_against_the_closed_form(tmp_path):
    """The example now writes the numbers it used to only draw. The lab reads them as written, against the exact
    Joukowski flow: five reference checks, and the surface curve is the tight one."""
    r = run("repo_results", {"source": "naca0012_surrogate"}, root=str(tmp_path))
    assert r.status == "completed", [c for c in json.load(open(os.path.join(r.dir, "validation.json")))
                                     if not c["passed"]]
    assert r.metrics["rel_l2_u"] < 0.10 and r.metrics["rel_l2_cp"] < 0.10
    assert 0.0 < r.metrics["rel_cp_surface"] < 0.15, "the surface Cp is the check that decides this case"
    checks = json.load(open(os.path.join(r.dir, "validation.json")))
    assert len(checks) == 5 and all(c["kind"] == "reference" for c in checks)
    assert all(c["max"] is not None for c in checks), "every limit comes from the study's own record"
    assert len(os.listdir(os.path.join(r.dir, "figures"))) == 3, "the three figures travel with the numbers"


def test_repo_results_imports_the_3d_geometry_against_its_manufactured_solutions(tmp_path):
    """Both halves of the 3-D example have an exact solution because both were built from one, so the checks measure
    the training and not the model of the physics. The cube misses its own 10 % limit, and the import says so: the
    run ends in failed_validation with the Laplace checks red and the sphere's green."""
    r = run("repo_results", {"source": "pinn_3d_geometry"}, root=str(tmp_path))
    checks = json.load(open(os.path.join(r.dir, "validation.json")))
    failed = {c["name"] for c in checks if not c["passed"]}
    assert r.status == "failed_validation", "a study that misses its limit does not become completed on import"
    assert failed == {"rel_l2_laplace_worst_slice", "rel_l2_laplace_all_slices", "loss_decay_laplace"}, failed
    assert r.metrics["rel_l2_sphere_radial"] < 1e-5, "the sphere is solved to the round-off of its ansatz"
    assert 0.10 < r.metrics["rel_l2_laplace_all_slices"] < 0.15
    assert sum(c["kind"] == "reference" for c in checks) == 4, "four errors against an exact solution"
    assert all(c["max"] is not None for c in checks)
    assert len(os.listdir(os.path.join(r.dir, "figures"))) == 2


def test_repo_results_imports_the_classic_pinn_benchmarks(tmp_path):
    """Burgers against Cole-Hopf and heat against its exact field pass; Poisson misses its boundary check, and the
    import carries that verdict instead of rounding it away."""
    r = run("repo_results", {"source": "classic_pinn_benchmarks"}, root=str(tmp_path))
    checks = json.load(open(os.path.join(r.dir, "validation.json")))
    failed = {c["name"] for c in checks if not c["passed"]}
    assert r.status == "failed_validation"
    assert failed == {"poisson_dirichlet_residual"}, failed
    assert r.metrics["rel_l2_burgers"] < 0.15
    assert r.metrics["rel_l2_heat_2d"] < 0.01, "the heat field is smooth and the network gets it to two digits"
    assert r.metrics["poisson_odd_symmetry_x"] < 0.02 and r.metrics["poisson_even_symmetry_y"] < 0.02
    assert sum(c["kind"] == "reference" for c in checks) == 2
    assert all(c["max"] is not None for c in checks)
    assert len(os.listdir(os.path.join(r.dir, "figures"))) == 3


def test_repo_results_imports_the_five_family_ensemble_with_its_own_two_claims(tmp_path):
    """The ensemble beats the best single model in hindsight, and no family loses the regime it was trained on --
    the two claims the example's test makes, imported with their thresholds rather than re-chosen here."""
    r = run("repo_results", {"source": "physics_ensemble"}, root=str(tmp_path))
    assert r.status == "completed", [c for c in json.load(open(os.path.join(r.dir, "validation.json")))
                                     if not c["passed"]]
    assert r.metrics["ensemble_over_best_single"] <= 0.6
    assert r.metrics["families_that_miss_their_own_regime"] <= 1
    checks = json.load(open(os.path.join(r.dir, "validation.json")))
    assert {c["name"] for c in checks} == {"ensemble_beats_best_single", "families_that_miss_their_own_regime"}
    assert all(c["max"] is not None for c in checks)
    assert len(os.listdir(os.path.join(r.dir, "figures"))) == 1
def test_repo_results_black_hole_records_the_mass_budget(tmp_path):
    """The mass check needs no truth: the solver's own per-frame rate is in the file, next to the lead at which each
    model breaks it. The faithful port breaks it at the first frame, the residual one later, which is the finding."""
    r = run("repo_results", {"source": "bh_forecast"}, root=str(tmp_path))
    assert r.ok, [c for c in r.checks if not c["passed"]]
    m = r.metrics
    assert m["f16_PL0SS0.1_mass_check_first_violation_median"] < m["res16_PL0SS0.1_mass_check_first_violation_median"]
    assert m["f16_PL0SS0.1_mass_rate_solver"] > 0.0, "the simulation's own rate is the reference, not a guess"
    assert m["res16_PL0SS0.1_mass_check_never_fires"] >= 1, "some rollouts of the residual model never break it"


def test_server_routes_auth_and_downloads(tmp_path):
    import base64
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    from pinneapple_lab.server import LabServer
    root = str(tmp_path)
    sweep("oscillator", grid={"zeta": [0.1, 0.3]}, root=root)
    lab = LabServer(root, refresh=0, user="u", password="p")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), lab.handler())
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    auth = {"Authorization": "Basic " + base64.b64encode(b"u:p").decode()}

    def get(path, headers=auth):
        with urllib.request.urlopen(urllib.request.Request(base + path, headers=headers)) as r:
            return r.status, r.headers.get("Content-Type"), r.read()
    try:
        assert get("/health", {})[0] == 200
        with pytest.raises(urllib.error.HTTPError) as e:
            get("/", {})
        assert e.value.code == 401
        code, ctype, body = get("/")
        assert code == 200 and ctype.startswith("text/html") and b"PINNeAPPle Lab" in body
        cat = json.loads(get("/api/catalog")[2])
        assert cat["served"] and len(cat["experiments"][0]["runs"]) == 2
        r = cat["experiments"][0]["runs"][0]
        assert get("/" + r["thumbs"][0])[1] == "image/jpeg"
        assert get("/files/" + r["figures"][0].split("/", 1)[1])[1] == "image/png"
        assert json.loads(get("/api/runs/" + r["id"])[2])["index"]["run_id"] == r["id"]
        with pytest.raises(urllib.error.HTTPError) as e:
            get("/files/../index.sqlite")
        assert e.value.code == 404
        code, _, data = get("/download/oscillator/trajectories.npz")
        assert code == 200 and data[:2] == b"PK"
    finally:
        httpd.shutdown()


def test_cache_recomputes_runs_whose_shards_are_missing(tmp_path):
    root = str(tmp_path)
    r = run("oscillator", {"zeta": 0.2}, root=root)
    shard = os.path.join(r.dir, "datasets", "trajectories", "shard_00000.npz")
    assert run("oscillator", {"zeta": 0.2}, root=root).status.startswith("cached")
    os.remove(shard)                                    # what a fresh git checkout of the lab looks like
    again = run("oscillator", {"zeta": 0.2}, root=root)
    assert again.status == "completed" and os.path.exists(shard)


def test_example_script_collects_outputs_and_leaves_checkout_clean(tmp_path):
    import shutil

    from pinneapple_lab.experiments.examples import REPO, discover_examples
    assert any(x["group"].startswith("use_cases/") for x in discover_examples())
    folder = os.path.join(REPO, "examples", "_lab_test_tmp")
    os.makedirs(folder, exist_ok=True)
    try:
        with open(os.path.join(folder, "demo.py"), "w") as f:
            f.write("import json, os\nimport numpy as np\nimport matplotlib.pyplot as plt\n"
                    "here = os.path.dirname(__file__)\n"
                    "plt.plot([0, 1], [0, 1]); plt.savefig('lab_test_demo_figure.png')\n"
                    "json.dump({'rel_l2': 0.01, 'nested': {'cl': 0.5}}, open(os.path.join(here, 'm.json'), 'w'))\n"
                    "np.save(os.path.join(here, 'u.npy'), np.arange(6.0).reshape(2, 3))\n"
                    "print('relative L2 error: 1.5e-03')\n")
        r = run("example_script", {"script": "examples/_lab_test_tmp/demo.py", "timeout": 120, "isolated": False},
                root=str(tmp_path))
        assert r.ok, r.status
        assert r.metrics["m.rel_l2"] == 0.01 and r.metrics["m.nested.cl"] == 0.5
        assert r.metrics["stdout.relative_l2_error"] == 1.5e-3
        assert any(f.endswith("lab_test_demo_figure.png") for f in os.listdir(os.path.join(r.dir, "figures")))
        assert not os.path.exists(os.path.join(REPO, "lab_test_demo_figure.png"))      # moved out of the checkout
        assert LabStore(str(tmp_path)).datasets("example_script", "artifacts")[0]["n_samples"] == 1
        assert any(c.endswith("demo.py") for c in json.load(open(os.path.join(r.dir, "run.json")))["code"]["files"])
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        if os.path.exists(os.path.join(REPO, "lab_test_demo_figure.png")):
            os.remove(os.path.join(REPO, "lab_test_demo_figure.png"))


def test_car_geometry_and_wind_tunnel_smoke():
    from pinneapple_design.geometry.gen.car2d import DESIGN_SPACE, CarProfile, sample_designs
    from pinneapple_lab.experiments.car import simulate_car
    designs = sample_designs(12, seed=1)
    for d in designs:
        for k, (lo, hi) in DESIGN_SPACE.items():
            assert lo <= d[k] <= hi
    fast, steep = CarProfile(slant_deg=8), CarProfile(slant_deg=38)
    m1, m2 = fast.mask(160, 56, 32, 38), steep.mask(160, 56, 32, 38)
    assert m1.sum() > m2.sum() > 0                       # a steeper slant removes rear volume
    assert not m1[:, 0].any()                            # ground clearance: the road row is fluid
    sim = simulate_car(designs[0], length_cells=16, steps=300, keep_frames=2)
    assert sim["finite"] and np.isfinite(sim["cd_cv"]) and len(sim["frames"]) == 2
    assert sim["mean_ux"].shape == sim["sdf"].shape == (80, 40)


def test_bar_wear_physics():
    from pinneapple_physics.tribology import WEAR_MATERIALS, BarWear, winkler_parabolic_contact
    mat = WEAR_MATERIALS["PTFE"]
    bar = BarWear(mat, load_N=50, nx=201)
    p0, _ = bar.pressure()
    exact = winkler_parabolic_contact(50, bar.width_mm, bar.crown_radius_mm, bar.k_w)
    assert abs(p0.max() / exact["p_max_MPa"] - 1) < 0.02
    r = bar.run(1.5 * bar.running_in_distance_m(), n_save=10)
    assert abs(r["volume"][-1] / (mat.K * 50 * r["s"][-1]) - 1) < 1e-6        # Archard: V = K F s exactly
    assert r["contact"][-1] > 0.999 and abs(r["p_max"][-1] / (50 / bar.area_mm2) - 1) < 0.02
    ks = sorted(WEAR_MATERIALS.values(), key=lambda m: m.K)
    assert ks[0].name == "tungsten carbide" and ks[-1].name == "mild steel"


@register
class _Curated(Experiment):
    name = "_test_curated"
    description = ("A toy experiment with a reference check, a baseline check and three figures, to exercise the "
                   "curation tiers.")
    tags = ["verification"]
    references = ["Toy reference (unit test)"]
    params = {"error": 0.01, "with_checks": True}

    def run(self, ctx):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if ctx.params["with_checks"]:
            ctx.check("rel_l2_vs_exact", value=ctx.params["error"], max=0.05)
            ctx.check("beats_persistence", value=ctx.params["error"], max=0.2)
        for k in range(3):
            plt.figure()
            plt.plot([0, 1], [0, k])
            ctx.figure(f"f{k}")
        ctx.metric("error", ctx.params["error"])


def test_curation_tiers_readiness_and_review(tmp_path):
    from pinneapple_lab.curation import curate, infer_check_kind, save_review
    root = str(tmp_path)
    good = run("_test_curated", root=root)
    bad = run("_test_curated", {"error": 0.5}, root=root)
    thin = run("_test_curated", {"with_checks": False}, root=root)
    out = curate(LabStore(root))
    tiers = {rid: a["tier"] for rid, a in out["runs"].items()}
    assert tiers[good.run_id] == "A" and tiers[bad.run_id] == "F" and tiers[thin.run_id] == "D"   # F: contradicts its
    assert out["runs"][bad.run_id]["headline"]["rule"] == "contradicts"                          # reference; D: no checks
    a = out["runs"][good.run_id]
    assert a["dimensions"]["reference"]["status"] == "PASS" and a["dimensions"]["uncertainty"]["status"] == "NOT_RUN"
    assert not a["readiness"]["marketing"]["ready"]                  # no story yet
    save_review(root, "_test_curated", story="Toy problem solved to 1 %", novelty=4, clarity=4, visual_appeal=4,
                approved_for=["paper"])
    out = curate(LabStore(root))
    a = out["runs"][good.run_id]
    assert a["reviewed"] and a["readiness"]["paper"]["approved"]
    assert out["experiments"]["_test_curated"]["best_run"] == good.run_id
    assert os.path.exists(os.path.join(root, "CURATION.md"))
    assert infer_check_kind({"name": "sun_jupiter_mass_ratio", "reference": 1047.35}) == "reference"
    assert infer_check_kind({"name": "finite_fields"}) == "sanity"
    assert infer_check_kind({"name": "x", "detail": "900 held-out designs"}) == "generalization"
    st = out["runs"][good.run_id]["stages"]                        # the six questions of the trust card
    assert list(st) == ["data_geometry", "model", "physics", "benchmark", "uncertainty", "decision"]
    assert st["benchmark"]["status"] == "answered" and st["uncertainty"]["status"] in ("open", "partial")
    assert out["runs"][bad.run_id]["stages"]["decision"]["status"] == "failed"
    assert "Trust card" in open(os.path.join(root, "CURATION.md")).read()


def test_reports_one_item_and_filtered_set(tmp_path):
    from pinneapple_lab.reports import select, write_report
    root = str(tmp_path)
    run("_test_curated", root=root)
    run("_test_curated", {"error": 0.5}, root=root)
    sweep("oscillator", grid={"zeta": [0.1, 0.3]}, root=root)
    store = LabStore(root)
    h = write_report(store, str(tmp_path / "one.html"), items=["_test_curated"])
    text = open(h).read()
    assert "Path forward" in text and "Validation" in text and "data:image/jpeg;base64" in text
    md = write_report(store, str(tmp_path / "set.md"), tier=["A", "B"], use="paper")
    assert "| item | tier |" in open(md).read()
    pdf = write_report(store, str(tmp_path / "set.pdf"), tier=["A", "B", "C", "D"])
    assert open(pdf, "rb").read(4) == b"%PDF"
    from pinneapple_lab.curation import curate
    cur = curate(store)
    assert select(cur, ready="training_data") and not select(cur, tier=["Z"])
    with pytest.raises(ValueError):
        write_report(store, str(tmp_path / "none.html"), tier=["Z"])


def test_internal_flow_geometry_and_references():
    import math

    from pinneapple_simulation.numerical_solvers.internal_flow import (
        Route,
        colebrook,
        ito_bend_loss,
        kenics_elements,
        oblock_mesh_dict,
    )
    rt = Route(D=0.05).straight(5).bend(2.0, 90).straight(5)
    st = rt.stations()
    assert abs(st["s"][-1] - rt.length) < 1e-12 and abs(rt.length / 0.05 - (10 + math.pi)) < 1e-9
    assert np.allclose(st["T"][-1], [0, 1, 0], atol=1e-9)              # turned 90 degrees towards +y
    assert np.allclose(np.einsum("ij,ij->i", st["T"], st["N"]), 0, atol=1e-9)
    d = oblock_mesh_dict(rt)
    n_int = len(st["P"]) - 1
    assert d.count("hex (") == 5 * n_int and "inlet" in d and "outlet" in d
    V, F = kenics_elements(0.05, 2, 1.0)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    assert (cnt == 2).all()                                             # closed surface for snappyHexMesh
    assert abs(colebrook(1e5) - 0.0180) < 3e-4                          # Moody chart, smooth pipe
    assert 0.15 < ito_bend_loss(5e4, 4.0) < 0.3


def test_solid_fem_cantilever_vs_beam_theory():
    from pinneapple_simulation.numerical_solvers.solid_fem import SolidFEM, box_mesh, von_mises
    L, W, H, P, E, nu = 2.0, 0.1, 0.2, 1e4, 210e9, 0.3
    m = box_mesh(L, W, H, 20, 2, 4)
    f = SolidFEM(m, E, nu)
    f.fix(m.nodes_on(x=0.0))
    f.load_face(m.face_nodes("x+"), (0.0, 0.0, -P))
    r = f.solve()
    Iy, G = W * H ** 3 / 12, E / (2 * (1 + nu))
    ref = P * L ** 3 / (3 * E * Iy) + P * L / (5 / 6 * G * W * H)
    assert abs(-r.u[m.face_nodes("x+"), 2].mean() / ref - 1) < 0.03          # no shear locking with C3D8I
    assert np.allclose(r.reactions.sum(0), [0, 0, P], rtol=1e-8, atol=1e-10 * P)   # x, y sums are round-off
    s = np.zeros((1, 6))
    s[0, 0] = 100.0
    assert abs(von_mises(s)[0] - 100.0) < 1e-12


def test_particles_flow_drag_and_contacts():
    from pinneapple_simulation.numerical_solvers.particles import (
        DEM,
        StirredTank,
        suspend,
        terminal_velocity,
    )
    tank = StirredTank()
    x = np.random.default_rng(1).uniform([-0.05, -0.05, 0.01], [0.05, 0.05, 0.14], (500, 3))
    h = 1e-7
    div = sum((tank.velocity(x + h * np.eye(3)[k], 200)[:, k] - tank.velocity(x - h * np.eye(3)[k], 200)[:, k])
              / (2 * h) for k in range(3))
    assert np.abs(div).max() < 1e-4 * tank.tip_speed(200) / tank.R               # divergence-free loop
    one = DEM(np.array([[0.0, 0.0, 0.1]]), 3e-3, 1200.0, dt=5e-4)
    for _ in range(3000):
        one.step(np.zeros((1, 3)), 0.0, 1.0)
    assert abs(-one.v[0, 2] / terminal_velocity(3e-3, 1200.0) - 1) < 1e-3
    r = suspend(tank, n=400, rpm=lambda t: 0.0, t_end=0.5, dt=5e-4, frame_every=0.25)
    assert r["max_overlap"].max() < 0.25 and r["top_fraction"][-1] == 0.0          # a bed at rest stays at rest
    assert len(tank.surfaces(0.3)) == 5


def test_uq_gci_and_coverage():
    from pinneapple_lab.uq import coverage, gci
    g = gci([1.04, 1.01, 1.0025], [0.2, 0.1, 0.05])                  # f = 1 + h^2 exactly
    assert abs(g["order"] - 2) < 1e-6 and abs(g["extrapolated"] - 1) < 1e-9
    g2 = gci([1.04, 1.01], [0.2, 0.1], order=2)
    assert g2["safety"] == 3.0 and g2["gci"] > 0
    y = np.random.default_rng(0).normal(size=20000)
    assert abs(coverage(y, 0 * y, 1 + 0 * y, 0.9) - 0.9) < 0.01
    assert coverage(y, 0 * y, 0.3 + 0 * y, 0.9) < 0.5                 # an over-confident interval is caught


def test_arena_grid_layout_rejects_scattered_points():
    import pytest

    from pinneapple_arena.trainer import grid_layout
    gx, gy = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 2, 4))
    X = np.c_[gx.ravel(), gy.ravel()][np.random.default_rng(1).permutation(20)]
    order, ny, nx = grid_layout(X)
    assert (ny, nx) == (4, 5) and np.all(np.diff(X[order][:nx, 0]) > 0)
    with pytest.raises(ValueError):
        grid_layout(np.random.default_rng(2).uniform(size=(20, 2)))


def test_lab_login_hashed_password_and_lockout(tmp_path, monkeypatch):
    import base64

    from pinneapple_lab.server import LabServer
    from pinneapple_security.passwords import hash_password
    monkeypatch.setenv("LAB_LOGIN_MAX_FAILURES", "3")
    lab = LabServer(str(tmp_path), user="eng", password=hash_password("s3cret", "scrypt"))

    def basic(p):
        return "Basic " + base64.b64encode(f"eng:{p}".encode()).decode()
    assert lab.authorised(basic("s3cret"), "203.0.113.7")
    assert not any(lab.authorised(basic("guess"), "203.0.113.7") for _ in range(3))
    assert not lab.authorised(basic("s3cret"), "203.0.113.7")          # locked out


def test_plain_language_section_quotes_only_the_report(tmp_path):
    """#549: the summary is appended when it is faithful, refused when it invents a number."""
    from pinneapple_lab.reports import write_report
    from pinneapple_llm.assist import LLMAssist

    root = str(tmp_path)
    run("_test_curated", root=root)
    store = LabStore(root)

    invented = LLMAssist(call=lambda p, s: json.dumps({"summary": "O erro final foi 0.999123.",
                                                       "next_action": "Publicar."}))
    md = write_report(store, str(tmp_path / "invented.md"), items=["_test_curated"], llm=invented)
    assert "Model summary" not in open(md).read()

    with pytest.raises(ValueError):
        write_report(store, str(tmp_path / "one.html"), items=["_test_curated"], llm=invented)
