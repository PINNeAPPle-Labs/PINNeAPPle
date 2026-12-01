"""#575 -- the in-browser Gray-Scott preview: the shader, and the twin that proves its scheme.

The GLSL cannot execute in this suite, so the three things that can be checked are:
the twin performs the update the generated shader performs, the twin agrees with an
independently written NumPy solver on the five presets to machine precision, and
the emitted source carries the same coefficients and the same stencil. The gap
this leaves -- a shader edited without its twin -- is stated in the module docstring.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_physics.symbolic_pde.glsl import (
    GRAY_SCOTT_PRESETS, GrayScott, decode_state, emit_fragment_shader, encode_state, seed_state, simulate, step,
)


def reference_gray_scott(u0, v0, F, k, Du, Dv, dt, steps):
    """An independent implementation: same equations, written from the PDE, not from the module.

    ``u_t = Du * lap(u) - u*v^2 + F*(1-u)`` and ``v_t = Dv * lap(v) + u*v^2 - (F+k)*v``, periodic,
    explicit Euler, five-point Laplacian assembled as a convolution kernel rather than with rolls.
    """
    kernel = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    u, v = u0.astype(float).copy(), v0.astype(float).copy()
    n = u.shape[0]

    def lap(a):
        padded = np.pad(a, 1, mode="wrap")
        out = np.zeros_like(a)
        for i in range(3):
            for j in range(3):
                if kernel[i, j]:
                    out += kernel[i, j] * padded[i:i + n, j:j + n]
        return out

    for _ in range(steps):
        uvv = u * v * v
        u, v = u + dt * (Du * lap(u) - uvv + F * (1.0 - u)), v + dt * (Dv * lap(v) + uvv - (F + k) * v)
    return u, v


@pytest.mark.parametrize("name", sorted(GRAY_SCOTT_PRESETS))
def test_each_preset_matches_an_independent_numpy_solver(name):
    spec = GrayScott.preset(name, n=48)
    u0, v0 = seed_state(spec)
    u_ref, v_ref = reference_gray_scott(u0, v0, spec.F, spec.k, spec.Du, spec.Dv, spec.dt, 200)
    u_mod, v_mod = simulate(spec, 200)
    for got, want in ((u_mod, u_ref), (v_mod, v_ref)):
        assert np.corrcoef(got.ravel(), want.ravel())[0, 1] > 0.99
        assert np.allclose(got, want, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", sorted(GRAY_SCOTT_PRESETS))
def test_the_preset_actually_produces_structure(name):
    """A pattern that stayed uniform would match the reference and prove nothing."""
    spec = GrayScott.preset(name, n=48)
    _, v = simulate(spec, 600)
    assert v.std() > 0.05, (name, float(v.std()))
    assert 0.0 <= float(v.min()) and float(v.max()) <= 1.5


def test_one_step_is_the_update_the_pde_says():
    spec = GrayScott(F=0.03, k=0.06, Du=0.16, Dv=0.08, dt=1.0, n=16)
    u, v = seed_state(spec)
    u1, v1 = step(u, v, spec)
    uvv = u * v * v
    lap_u = np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4 * u
    assert np.allclose(u1, u + spec.dt * (spec.Du * lap_u - uvv + spec.F * (1 - u)))
    lap_v = np.roll(v, 1, 0) + np.roll(v, -1, 0) + np.roll(v, 1, 1) + np.roll(v, -1, 1) - 4 * v
    assert np.allclose(v1, v + spec.dt * (spec.Dv * lap_v + uvv - (spec.F + spec.k) * v))


def test_the_shader_carries_the_preset_coefficients_and_the_same_stencil():
    spec = GrayScott.preset("coral")
    src = emit_fragment_shader(spec)
    assert f"#define F  {spec.F:.6f}" in src
    assert f"#define K  {spec.k:.6f}" in src
    assert f"#define DU {spec.Du:.6f}" in src and f"#define DV {spec.Dv:.6f}" in src
    assert "s.x - 4.0 * c.x" in src and "s.y - 4.0 * c.y" in src     # five-point, weight 1 each
    assert "c.x * c.y * c.y" in src                                  # the reaction term of the twin
    assert "DT * (DU * lapU - reaction + F * (1.0 - c.x))" in src
    assert "DT * (DV * lapV + reaction - (F + K) * c.y)" in src


def test_the_shader_wraps_the_domain_like_the_twin():
    src = emit_fragment_shader(GrayScott.preset("spots"))
    assert "% (hi.x + 1)" in src and "% (hi.y + 1)" in src          # periodic, as np.roll


def test_the_state_survives_the_url():
    for name in GRAY_SCOTT_PRESETS:
        spec = GrayScott.preset(name, n=64)
        assert decode_state(encode_state(spec)) == spec


def test_a_custom_parameter_set_also_round_trips():
    spec = GrayScott(F=0.041, k=0.059, Du=0.14, Dv=0.06, dt=0.9, n=96, seed="dots", name="custom")
    back = decode_state(encode_state(spec))
    assert (back.F, back.k, back.Du, back.Dv, back.dt, back.n, back.seed) == (
        spec.F, spec.k, spec.Du, spec.Dv, spec.dt, spec.n, spec.seed)


def test_the_same_study_always_encodes_to_the_same_fragment():
    a = encode_state(GrayScott.preset("worms", n=64))
    b = encode_state(GrayScott.preset("worms", n=64))
    assert a == b and "=" not in a                                   # and it is short and URL-safe


def test_a_malformed_fragment_is_refused():
    with pytest.raises(ValueError):
        decode_state("not-a-state")
    with pytest.raises(ValueError):
        decode_state("")


def test_the_page_is_self_contained_and_carries_the_shader():
    from pinneapple_physics.symbolic_pde.glsl import emit_page

    page = emit_page(GrayScott.preset("coral"))
    assert page.startswith("<!doctype html>") and "<canvas" in page
    assert "#version 300 es" in page and "DT * (DU * lapU" in page     # the shader, inline
    assert "getContext(\"webgl2\")" in page and "location.hash" in page
    assert "requestAnimationFrame" in page                             # it steps, it does not freeze
    assert "http://" not in page and "https://" not in page            # no dependency, no font, no CDN
