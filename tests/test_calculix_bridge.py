"""CalculiX bridge: .inp / .frd round trips, virtual ccx (drop-in surrogate) and a real ccx run."""
import json
import os

import numpy as np
import pytest

from pinneapple_simulation.external_solvers.calculix import (
    OutOfEnvelope,
    cantilever_hex_mesh,
    ccx_backend,
    predict_to_frd,
    read_frd,
    read_inp,
    run_ccx,
    write_frd,
    write_inp,
)
from pinneapple_simulation.external_solvers.calculix.virtual_ccx import main as virtual_ccx_main

E, NU, L, B, H, P = 210e9, 0.3, 1.0, 0.1, 0.1, 1000.0
I_ = B * H ** 3 / 12
G = E / (2 * (1 + NU))


def timoshenko_tip():
    return P * L ** 3 / (3 * E * I_) + P * L / (5 / 6 * G * B * H)


def _beam(tmp_path, element_type="C3D20R"):
    m = cantilever_hex_mesh(L, B, H, nx=20, ny=2, nz=2, element_type=element_type)
    tip = m.nsets["TIP"]
    m.boundary = [("FIXED", 1, 3, 0.0)]
    m.cloads = [(str(n), 3, -P / len(tip)) for n in tip]
    path = write_inp(m, str(tmp_path / "beam.inp"))
    return m, path


class BeamTheory:
    """Analytic 'surrogate': Timoshenko deflection w(x) = P x^2 (3L - x) / (6EI) + P x / (k G A)."""
    __name__ = "BeamTheory"
    envelope = {"bbox": [[0, 0, 0], [L, B, H]], "E": [200e9, 220e9], "load": [0, 2000]}

    def __call__(self, model, coords):
        x = coords[:, 0]
        w = P * x ** 2 * (3 * L - x) / (6 * E * I_) + P * x / (5 / 6 * G * B * H)
        return {"DISP": np.stack([0 * x, 0 * x, -w], 1)}


def test_inp_round_trip_and_mesh_sets(tmp_path):
    m, path = _beam(tmp_path)
    r = read_inp(path)
    assert (len(r.nodes), len(r.elements), r.element_type) == (len(m.nodes), len(m.elements), "C3D20R")
    assert all(len(c) == 20 for c in r.elements.values())
    assert r.E == E and r.nu == NU and len(r.cloads) == len(m.nsets["TIP"])
    assert sorted(r.nsets["FIXED"]) == sorted(m.nsets["FIXED"])


def test_frd_write_read_round_trip(tmp_path):
    ids = np.array([1, 2, 5])
    xyz = np.array([[0, 0, 0], [1.5, -2.0, 3e-4], [7, 8, 9]], float)
    disp = np.array([[1e-3, -2e-3, 3e-3], [0, 0, 0], [-1.25e-5, 4e5, 1]], float)
    stress = np.arange(18, dtype=float).reshape(3, 6) * 1e6
    p = write_frd(str(tmp_path / "x.frd"), ids, xyz, {1: (1, 2, 5, 1, 2, 5, 1, 2)}, "C3D8",
                  {"DISP": disp, "STRESS": stress})
    r = read_frd(p)
    assert r.node_ids.tolist() == [1, 2, 5]
    np.testing.assert_allclose(r.coords, xyz, rtol=1e-5)
    np.testing.assert_allclose(r.field("DISP"), disp, rtol=1e-5, atol=1e-12)
    np.testing.assert_allclose(r.field("STRESS"), stress, rtol=1e-5)


def test_virtual_ccx_writes_a_readable_frd_and_guards_its_envelope(tmp_path):
    m, path = _beam(tmp_path)
    r = read_frd(predict_to_frd(path, BeamTheory()))
    tip = np.isin(r.node_ids, m.nsets["TIP"])
    assert r.field("DISP")[tip, 2].mean() == pytest.approx(-timoshenko_tip(), rel=1e-5)
    m.E = 70e9  # aluminium: outside the model's declared envelope
    write_inp(m, path)
    with pytest.raises(OutOfEnvelope, match="E=7e"):
        predict_to_frd(path, BeamTheory())


def test_virtual_ccx_cli_refuses_without_predictor_and_logs(tmp_path, monkeypatch):
    _, path = _beam(tmp_path)
    monkeypatch.delenv("PINNEAPPLE_CCX_PREDICTOR", raising=False)
    monkeypatch.delenv("PINNEAPPLE_CCX_FALLBACK", raising=False)
    assert virtual_ccx_main(["-i", str(tmp_path / "beam")]) == 2
    monkeypatch.setitem(__import__("sys").modules, "beam_theory_mod", type("M", (), {"predictor": BeamTheory()}))
    assert virtual_ccx_main(["-i", str(tmp_path / "beam"), "--predictor", "beam_theory_mod:predictor"]) == 0
    log = json.load(open(tmp_path / "beam.pinneapple.json"))
    assert log["mode"] == "surrogate" and os.path.exists(tmp_path / "beam.frd")


@pytest.mark.skipif(ccx_backend() is None, reason="CalculiX not available (no ccx, no Docker)")
def test_real_ccx_cantilever_matches_timoshenko_and_the_virtual_ccx(tmp_path):
    m, path = _beam(tmp_path)
    run = run_ccx(str(tmp_path), "beam")
    assert run.returncode == 0, run.stdout[-500:]
    real = read_frd(run.frd)
    tip = np.isin(real.node_ids, m.nsets["TIP"])
    uz_tip = real.field("DISP")[tip, 2].mean()
    assert uz_tip == pytest.approx(-timoshenko_tip(), rel=0.02)  # measured: -0.94 %
    virt = read_frd(predict_to_frd(path, BeamTheory(), str(tmp_path / "virtual.frd")))
    assert virt.node_ids.tolist() == real.node_ids.tolist()  # same mesh, same order: post-processors see no difference
    uz_r, uz_v = real.field("DISP")[:, 2], virt.field("DISP")[:, 2]
    assert np.abs(uz_r - uz_v).max() < 0.03 * abs(uz_tip)


@pytest.mark.skipif(ccx_backend() != "native", reason="needs the ccx binary")
def test_study_static_modal_buckling_heat(tmp_path):
    import math

    from pinneapple_simulation.external_solvers.calculix.study import (
        Buckle,
        FEModel,
        Frequency,
        Heat,
        Material,
        Static,
        solve,
    )
    L_, W_, H_ = 1.0, 0.05, 0.1
    m = FEModel.from_box(L_, W_, H_, 20, 2, 4, "C3D8I")
    m.material = Material("steel", E, NU, 7850.0, conductivity=50.0)
    root = m.nodes_where(lambda X: X[:, 0] < 1e-9)
    tip_nodes = m.nodes_where(lambda X: X[:, 0] > L_ - 1e-9)
    tip = m.faces_where(lambda C: C[:, 0] > L_ - 1e-9)
    r = solve(m, Static(fix=[(root, (1, 2, 3))], pressure=[(tip, -1e6)]), str(tmp_path / "s"))
    assert abs(np.median(r.stress[:, 0]) / 1e6 - 1) < 1e-3                       # uniform tension
    assert abs(r.reactions[root, 0].sum() + 1e6 * W_ * H_) < 1e-3
    f = solve(m, Frequency(2, fix=[(root, (1, 2, 3))]), str(tmp_path / "f"))
    f_eb = 1.8751 ** 2 / (2 * math.pi) * math.sqrt(E * (H_ * W_ ** 3 / 12) / (7850 * W_ * H_ * L_ ** 4))
    assert abs(f.frequencies[0] / f_eb - 1) < 0.02 and len(f.modes) == 2
    b = solve(m, Buckle(1, fix=[(root, (1, 2, 3))], loads=[(tip_nodes, (-1.0, 0, 0))]), str(tmp_path / "b"))
    assert abs(b.buckling_factors[0] / (math.pi ** 2 * E * (H_ * W_ ** 3 / 12) / (4 * L_ ** 2)) - 1) < 0.03
    h = solve(m, Heat(temperature=[(root, 100.0), (tip_nodes, 0.0)]), str(tmp_path / "h"))
    assert np.allclose(h.temperature, 100 * (1 - m.nodes[:, 0] / L_), atol=1e-6 * 100)


def test_image_build_falls_back_to_another_registry(monkeypatch):
    # regression: every build attempt pulled the base from public.ecr.aws, which answers 429 ("Data limit exceeded")
    # on busy shared runners, so the three retries failed the same way; each retry now tries the next mirror
    from pinneapple_simulation.external_solvers.calculix import runner

    calls = []

    class P:
        def __init__(self, rc):
            self.returncode, self.stdout, self.stderr = rc, "", "429 Too Many Requests" if rc else ""

    def fake_run(cmd, **kw):
        if cmd[:3] == ["docker", "image", "inspect"]:
            return P(1)
        calls.append(cmd[cmd.index("--build-arg") + 1])
        return P(0 if len(calls) == 2 else 1)                     # the first registry refuses, the second serves

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    monkeypatch.delenv("PINNEAPPLE_CALCULIX_BASE", raising=False)
    assert runner.ensure_image("src/pinneapple/calculix:test") == "src/pinneapple/calculix:test"
    assert calls == [f"BASE={runner.BASE_IMAGES[0]}", f"BASE={runner.BASE_IMAGES[1]}"]
    monkeypatch.setenv("PINNEAPPLE_CALCULIX_BASE", "my.registry/debian:bookworm-slim")
    assert runner._bases()[0] == "my.registry/debian:bookworm-slim" and len(runner._bases()) == 4
