"""Accuracy of pinneapple_physics.astro against independent references (USNO NOVAS, JPL Horizons, USNO almanac,
NASA eclipse predictions, an independent ISS pass finder) and the integrators' conservation laws."""
import json
import os

import numpy as np
import pytest

pytest.importorskip("skyfield_data", reason="the JPL DE421 kernel ships in the skyfield-data package")

from pinneapple_physics.astro import Observer, Time, apparent, validation  # noqa: E402
from pinneapple_physics.astro.frames import angular_separation, nutation  # noqa: E402
from pinneapple_physics.astro.spk import SPK  # noqa: E402


def _assert_rows(rows):
    bad = [r for r in rows if r["status"] != "pass"]
    assert not bad, bad


def test_spk_reader_matches_chebyshev_identity():
    from pinneapple_physics.astro.ephemeris import find_kernel
    k = SPK(find_kernel())
    p, v = k.state(301, 399, np.array([0.0, 1.0]))
    # velocity is the time derivative of position
    assert np.allclose(p[1] - p[0], 0.5 * (v[0] + v[1]), rtol=0, atol=1e-6)
    assert 356000 < np.linalg.norm(p[0]) < 407000


def test_novas_apparent_places():
    _assert_rows(validation.check_novas())


def test_horizons():
    _assert_rows(validation.check_horizons())


def test_usno_almanac():
    _assert_rows(validation.check_usno_almanac())


def test_nasa_eclipses_and_transits():
    _assert_rows(validation.check_eclipses())


def test_iss_passes_against_reference():
    pytest.importorskip("sgp4")
    _assert_rows(validation.check_iss_passes())


def test_load_tles_merges_groups_and_reads_a_file(tmp_path):
    """``load_tles`` is the merge of :func:`fetch_tles` over several groups (one entry per NORAD number, in the
    order the groups were read) plus the local-file path the offline demos use."""
    pytest.importorskip("sgp4")
    import pinneapple_physics.astro.satellites as sat_module
    from pinneapple_physics.astro.satellites import load_tles, parse_tle

    d = json.load(open(os.path.join(os.path.dirname(__file__), "..", "pinneapple_physics", "astro", "data",
                                    "reference", "iss_passes_reference.json")))
    p = tmp_path / "iss.tle"
    p.write_text("\n".join(d["tle"]) + "\n")
    sats, info = load_tles(path=str(p))
    assert info == {"source": "iss.tle", "offline_file": True}
    assert [s.norad for s in sats] == [25544] and sats[0].name.startswith("ISS")

    # "stations" has only the ISS, "visual" repeats it and adds a second object: one copy of the ISS, then the new one
    tiangong = "TIANGONG\n" + "\n".join(["1 48274U 21035A   18234.50000000  .00000000  00000-0  00000-0 0  9994",
                                         "2 48274  41.4700 100.0000 0001000  90.0000 270.0000 15.60000000 10000"])
    seen: list[str] = []

    def fake_fetch(group, cache_dir=None, **kw):
        seen.append(group)
        return (parse_tle(p.read_text()) if group == "stations" else parse_tle(tiangong)), {"source": group}

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sat_module, "fetch_tles", fake_fetch)
        sats, info = load_tles("stations, visual", cache_dir=str(tmp_path))
    assert seen == ["stations", "visual"] and set(info["groups"]) == {"stations", "visual"}
    assert [s.norad for s in sats] == [25544, 48274]


def test_integrators_conserve():
    _assert_rows(validation.check_integrators())


def test_compare_integrators_matches_integrate_and_the_ephemeris():
    """``compare_integrators`` is ``integrate`` side by side: the same trajectories and conservation histories, and
    its error is the distance to the JPL state at the same instant."""
    from pinneapple_physics.astro.ephemeris import default_ephemeris
    from pinneapple_physics.astro.nbody import (
        J2000,
        SOLAR_SYSTEM,
        compare_integrators,
        initial_state,
        integrate,
    )
    eph = default_ephemeris()
    out = compare_integrators(years=0.02, dt_hours=24.0, methods=("leapfrog", "yoshida4"), n_out=5, eph=eph)
    assert set(out["methods"]) == {"leapfrog", "yoshida4"} and out["years"] == 0.02 and out["dt_hours"] == 24.0
    r0, v0, mu = initial_state(J2000, eph=eph)
    res = integrate(r0, v0, mu, 0.02 * 365.25 * 86400, 24.0 * 3600, "yoshida4", n_out=5)
    y4 = out["methods"]["yoshida4"]
    assert y4["rel_energy_error"] == res["rel_energy_error"].tolist()
    assert y4["rel_angmom_error"] == res["rel_angmom_error"].tolist()
    assert y4["force_evals"] == res["n_force_evals"] and out["t_days"] == (res["t_s"] / 86400).tolist()
    jd = J2000 + res["t_s"] / 86400
    p, _ = eph.barycentric("mars", jd)
    want = np.linalg.norm(res["r"][:, SOLAR_SYSTEM.index("mars")] - p, axis=1).round(2).tolist()
    assert y4["error_vs_de421_km"]["mars"] == want and set(y4["error_vs_de421_km"]) == {"earth", "mars", "jupiter"}


def test_against_skyfield_random():
    pytest.importorskip("skyfield")
    _assert_rows(validation.check_skyfield_live(n=12))


def test_resolve_target_matches_the_primitives():
    """One name in, one apparent place out: the resolver is the body / star branch of ``apparent`` and
    ``star_apparent`` and must not change a digit of what they return."""
    from pinneapple_physics.astro import (
        Observer,
        Time,
        UnknownTarget,
        apparent,
        resolve_target,
        star_apparent,
    )
    from pinneapple_physics.astro.stars import load_bright_stars
    t = Time.from_iso("2026-10-13T23:30:00Z")
    obs = Observer(-23.5505, -46.6333, 760)
    for name in ("Jupiter", " moon ", "sun", "neptune"):
        got = resolve_target(name, t, obs)
        p = apparent(name.strip().lower(), t, obs)
        assert got == (float(p.ra[0]), float(p.dec[0]), float(p.alt_apparent[0]), float(p.az[0])), name
    got = resolve_target("hr 2491", t, obs)                       # Sirius, case and spacing do not matter
    c = load_bright_stars()
    i = c.index_of(2491)
    r = star_apparent(c.ra[i:i + 1], c.dec[i:i + 1], t, obs, pm_ra_mas=c.pmra[i:i + 1],
                      pm_dec_mas=c.pmdec[i:i + 1], parallax_mas=np.nan_to_num(c.plx[i:i + 1]))
    assert got == (float(r[0][0]), float(r[1][0]), float(r[4][0]), float(r[3][0]))
    assert resolve_target("mars", t)[2:] == (None, None)          # without an observer there is no alt/az
    with pytest.raises(UnknownTarget):
        resolve_target("nowhere", t)
    with pytest.raises(KeyError) as exc:
        resolve_target("HR 99999", t)
    assert not isinstance(exc.value, UnknownTarget)                # a bad name and an absent star differ


def test_nutation_truncation_bound():
    from skyfield.api import load
    from skyfield.nutationlib import iau2000a_radians
    pytest.importorskip("skyfield")
    ts = load.timescale()
    for jd in np.linspace(2433282.5, 2469807.5, 9):
        dpsi, deps = nutation(jd)
        d2, e2 = iau2000a_radians(ts.tt_jd(jd))
        assert abs(dpsi - d2) * 206264.806 < 0.03 and abs(deps - e2) * 206264.806 < 0.03


def test_refraction_and_airmass():
    from pinneapple_physics.astro import airmass, refraction_deg
    assert abs(refraction_deg(0.0) * 60 - 29.0) < 6          # ~29-35' at the horizon depending on the formula
    assert abs(refraction_deg(45.0) * 3600 - 59) < 3        # ~1' at 45 deg
    assert abs(airmass(90.0) - 1.0) < 1e-3 and abs(airmass(30.0) - 1.995) < 0.01 and airmass(0.0) < 40


def test_separation_is_symmetric_and_exact():
    assert abs(angular_separation(0, 0, 90, 0) - 90) < 1e-12
    assert abs(angular_separation(10, 89.9, 190, 89.9) - 0.2) < 1e-9


def test_topocentric_moon_parallax():
    t = Time.from_iso("2026-10-13T00:00:00Z")
    geo = apparent("moon", t)
    top = apparent("moon", t, Observer(0.0, 0.0, 0.0))
    d = angular_separation(geo.ra[0], geo.dec[0], top.ra[0], top.dec[0])
    assert 0.0 < d < 1.0                                      # horizontal parallax ~ 0.9-1.0 deg


def test_stars_and_blackbody():
    from pinneapple_physics.astro.stars import (
        bolometric_correction,
        load_bright_stars,
        star_properties,
        wien_peak_m,
    )
    cat = load_bright_stars()
    assert len(cat) > 9000
    s = star_properties(cat, cat.index_of(2491))             # Sirius A
    assert s["name"] == "Sirius" and abs(s["distance_ly"] - 8.6) < 0.3
    assert 15 < s["luminosity_lsun"] < 40 and 1.4 < s["radius_rsun"] < 2.1
    assert abs(bolometric_correction(5772.0) + 0.07) < 1e-9
    assert abs(wien_peak_m(5772.0) * 1e9 - 502.0) < 1.0


def test_lensing_closed_forms():
    from pinneapple_physics.astro.lensing import eht_comparison, sun_deflection_arcsec
    assert abs(sun_deflection_arcsec(0.26656) - 1.75) < 0.01
    for row in eht_comparison():
        assert row["sigma"] < 1.5, row


def test_orbit_elements_round_trip():
    from pinneapple_physics.astro.ephemeris import GM_SUN
    from pinneapple_physics.astro.orbits import (
        elements_from_state,
        planet_elements,
        state_from_elements,
    )
    el = planet_elements("mars", 2461327.0)
    assert abs(el["a_au"] - 1.5237) < 0.001 and abs(el["e"] - 0.0934) < 0.001
    r, v = state_from_elements(el, GM_SUN + 42828.375, 0.0)
    el2 = elements_from_state(r, v, GM_SUN + 42828.375)
    assert abs(el2["a_km"] - el["a_km"]) < 1.0 and abs(el2["M_deg"] - el["M_deg"]) < 1e-8


def test_pinn_orbit_surrogate_trustworthy_for_mars():
    pytest.importorskip("torch")
    from pinneapple_physics.astro.surrogate import train_orbit_pinn
    rep = train_orbit_pinn("mars", 2461327.0, 365.0, iters=800)
    assert rep["verdict"]["status"] == "trustworthy", rep["verdict"]
    assert rep["summary"]["max_angle_arcsec_test"] < 1.0
