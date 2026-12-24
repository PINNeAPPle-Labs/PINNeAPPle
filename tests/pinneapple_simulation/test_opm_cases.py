"""Configurable reservoir input/output contracts and opt-in real Flow tests."""
import hashlib
import os

import numpy as np
import pytest

from pinneapple_simulation.oilfield import (
    OpmCartesianGrid,
    OpmControl,
    OpmDeadOilFluid,
    OpmImmiscibleGasFluid,
    OpmNumerics,
    OpmReservoirCase,
    OpmScheduleInterval,
    OpmWaterflood,
    OpmWell,
    read_opm_summary,
    reservoir_deck,
    run_opm_deck,
    run_opm_reservoir,
    waterflood_deck,
)
from pinneapple_simulation.oilfield.opm import _validate_report_times
from pinneapple_simulation.oilfield.opm_cases import _validate_summary_time_coverage

FLOW = os.getenv('OPM_FLOW_TEST_EXECUTABLE')
requires_flow = pytest.mark.skipif(not FLOW, reason='set OPM_FLOW_TEST_EXECUTABLE to run native Flow')


def simple_case(**kwargs):
    grid = OpmCartesianGrid((20.,) * 5, (20.,), (8.,))
    wells = (OpmWell('PROD', 'producer', ((4, 0, 0),)),)
    schedule = (OpmScheduleInterval(.2, {'PROD': OpmControl('BHP', 192.)}),
                OpmScheduleInterval(1., {'PROD': OpmControl('LRAT', 3., 180.)}))
    return OpmReservoirCase(**(dict(grid=grid, wells=wells, schedule=schedule) | kwargs))


def hetero_case():
    fluid = OpmDeadOilFluid(
        oil_density_kg_m3=820., water_density_kg_m3=1020.,
        pvtw=(200., 1., 3e-5, 1.2, 0.),
        pvdo=((50., 1.05, 2.5), (200., 1.02, 2.6), (400., .99, 2.8)),
        swof=((.1, 0., 1., 1.), (.35, .1, .5, .5), (.7, .65, .1, .05), (.95, 1., 0., 0.)))
    grid = OpmCartesianGrid((10., 20., 25., 15., 20.), (30.,), (4., 7.))
    shape = grid.shape
    kx = np.broadcast_to(np.array([60., 120.]).reshape(1, 1, 2), shape)
    porosity = np.linspace(.16, .25, np.prod(shape)).reshape(shape)
    return OpmReservoirCase(
        grid=grid, fluid=fluid, porosity=porosity,
        permx_md=kx, permy_md=25., permz_md=8.,
        initial_pressure_bar=210., initial_water=.25,
        wells=(OpmWell('INJ', 'injector', ((0, 0, 0),)),
               OpmWell('PROD', 'producer', ((4, 0, 1),))),
        schedule=(
            OpmScheduleInterval(.5, {'INJ': OpmControl('BHP', 220.), 'PROD': OpmControl('ORAT', 4., 185.)}),
            OpmScheduleInterval(1.5, {'INJ': OpmControl('RATE', 8., 300.), 'PROD': OpmControl('BHP', 190.)}),
            OpmScheduleInterval(3., {'INJ': OpmControl('RATE', 8., 300., 'SHUT'),
                                     'PROD': OpmControl('BHP', 188.)})))


def gas_case(*, rate_switch=False):
    wells = (OpmWell('GINJ', 'injector', ((0, 0, 0),), injection_phase='gas'),
             OpmWell('WINJ', 'injector', ((0, 1, 0),)),
             OpmWell('PROD', 'producer', ((4, 0, 0), (4, 1, 0))))
    c1 = {'GINJ': OpmControl('RATE', 2000., 350.), 'WINJ': OpmControl('RATE', 5., 350.),
          'PROD': OpmControl('BHP', 192.)}
    c2 = {'GINJ': OpmControl('RATE', 2500., 350.), 'WINJ': OpmControl('RATE', 5., 350.),
          'PROD': OpmControl('BHP', 192.)}
    if rate_switch:
        c1.update(GINJ=OpmControl('BHP', 210.), PROD=OpmControl('GRAT', 2000., 188.))
        c2.update(PROD=OpmControl('WRAT', 1., 188.))
    return OpmReservoirCase(grid=OpmCartesianGrid((20.,) * 5, (20.,) * 2, (8.,)),
                            fluid=OpmImmiscibleGasFluid(), initial_gas=.1, wells=wells,
                            schedule=(OpmScheduleInterval(1., c1), OpmScheduleInterval(3., c2)))


def test_rectilinear_nonuniform_1d_axis_and_immutable_cell_snapshots():
    source = np.arange(5, dtype=float).reshape((5, 1, 1)) / 20 + .1
    case = simple_case(porosity=source)
    source[:] = .9
    np.testing.assert_allclose(case.porosity.ravel(), [.1, .15, .2, .25, .3])
    with pytest.raises(ValueError):
        case.porosity.flags.writeable = True
    grid = hetero_case().grid
    np.testing.assert_allclose(grid.centers[0], [5., 20., 42.5, 62.5, 80.])
    np.testing.assert_allclose(grid.centers[2], [1002., 1007.5])


def test_deck_respects_i_fastest_order_permeability_and_absolute_schedule():
    case = hetero_case()
    deck = reservoir_deck(case)
    assert 'DIMENS\n 5 1 2 /' in deck
    assert 'PERMX\n 60 60 60 60 60 120' in deck
    assert 'PERMY\n 10*25 /' in deck and 'PERMZ\n 10*8 /' in deck
    assert "'PROD' 5 1 2 2 'OPEN'" in deck
    assert "'INJ' 'WATER' 'OPEN' 'BHP' 1* 1* 220" in deck
    assert "'INJ' 'WATER' 'OPEN' 'RATE' 8 1* 300" in deck
    assert "'INJ' 'WATER' 'SHUT' 'RATE' 8 1* 300" in deck
    assert 'TSTEP\n 0.5 /' in deck and 'TSTEP\n 1 /' in deck and 'TSTEP\n 1.5 /' in deck
    assert '0.1 0 1 1' in deck  # explicit capillary curve


def test_immiscible_gas_deck_and_control_keyword_mapping():
    deck = reservoir_deck(gas_case(rate_switch=True))
    assert 'OIL\nWATER\nGAS\nMETRIC' in deck
    assert 'PVDG\n' in deck and 'SGOF\n' in deck and 'SGAS\n 10*0.1 /' in deck
    assert 'DISGAS' not in deck and 'VAPOIL' not in deck
    assert "'PROD' 'OPEN' 'GRAT' 1* 1* 2000 1* 1* 188 /" in deck
    assert "'PROD' 'OPEN' 'WRAT' 1* 1 1* 1* 1* 188 /" in deck


@pytest.mark.parametrize('kwargs', [
    {'dx_m': ()}, {'dy_m': (0.,)}, {'dz_m': (float('nan'),)}, {'top_depth_m': 0.},
    {'dx_m': (1.,) * 100001, 'dy_m': (1.,), 'dz_m': (1.,)},
])
def test_invalid_grid(kwargs):
    with pytest.raises(ValueError):
        OpmCartesianGrid(**kwargs)


@pytest.mark.parametrize('kwargs', [
    {'porosity': 1.}, {'porosity': np.zeros((1, 1, 5))}, {'permy_md': 0.},
    {'permz_md': float('inf')}, {'initial_pressure_bar': 30.}, {'initial_water': -1.},
    {'initial_gas': .1}, {'fluid': OpmImmiscibleGasFluid()}, {'wells': ()},
    {'wells': (OpmWell('PROD', 'producer', ((5, 0, 0),)),)},
    {'wells': (OpmWell('PROD', 'producer', ((4, 0, 0),)),) * 2},
    {'wells': (OpmWell('PROD', 'injector', ((4, 0, 0),), injection_phase='gas'),)},
    {'schedule': ()}, {'schedule': (OpmScheduleInterval(1., {'WRONG': OpmControl('BHP', 190.)}),)},
    {'schedule': (OpmScheduleInterval(1., {'PROD': OpmControl('RATE', 5., 300.)}),)},
    {'schedule': (OpmScheduleInterval(1., {'PROD': OpmControl('GRAT', 5., 190.)}),)},
    {'schedule': (OpmScheduleInterval(1., {'PROD': OpmControl('BHP', 500.)}),)},
    {'fluid': OpmImmiscibleGasFluid(), 'initial_gas': .9, 'initial_water': .2},
])
def test_invalid_case(kwargs):
    with pytest.raises(ValueError):
        simple_case(**kwargs)


@pytest.mark.parametrize('kwargs', [
    {'pvtw': (200., 1., -1., 1., 0.)}, {'oil_density_kg_m3': -2.},
    {'pvdo': ((200., 1., 2.), (100., 1., 2.))},
    {'pvdo': ((100., 1., 2.), (200., 1.1, 2.))},
    {'swof': ((0., .1, 1., 0.), (1., 1., 0., 0.))},
])
def test_invalid_fluid(kwargs):
    with pytest.raises(ValueError):
        OpmDeadOilFluid(**kwargs)


@pytest.mark.parametrize('kwargs', [
    {'gas_density_kg_m3': 0.}, {'pvdg': ((50., .02, .02), (200., .03, .02))},
    {'sgof': ((0., 0., 1., 0.), (.9, 1., 0., 0.))},
])
def test_invalid_gas_fluid(kwargs):
    with pytest.raises(ValueError):
        OpmImmiscibleGasFluid(**kwargs)


@pytest.mark.parametrize('kwargs', [
    {'name': 'x'}, {'name': "INJ'/END"}, {'completions': ()},
    {'completions': ((True, 0, 0),)}, {'completions': ((0, 0, 0),) * 2},
    {'diameter_m': 0.},
])
def test_invalid_well(kwargs):
    with pytest.raises(ValueError):
        OpmWell(**(dict(name='INJ', kind='injector', completions=((0, 0, 0),)) | kwargs))


@pytest.mark.parametrize('args', [('RATE', 4.), ('BHP', 150., 300.), ('RATE', -1., 200.), ('WRAT', 9., float('nan'))])
def test_invalid_control(args):
    with pytest.raises(ValueError):
        OpmControl(*args)


@pytest.mark.parametrize('kwargs', [
    {'adaptive_time_stepping': 1}, {'linear_solver': 'settings.json'}, {'linear_solver': 'amg'}, {'max_newton_iterations': 0},
    {'linear_max_iterations': 1}, {'tolerance_mb': float('nan')}, {'tolerance_cnv': 1.},
])
def test_invalid_numerics(kwargs):
    with pytest.raises(ValueError):
        OpmNumerics(**kwargs)


def test_native_runner_trust_external_input_and_missing_solver(tmp_path):
    with pytest.raises(ValueError, match='trusted=True'):
        run_opm_deck('RUNSPEC\nEND', tmp_path)
    for key in ('INCLUDE', 'PYACTION', 'PYINPUT', 'RESTART', 'PATHS', 'IMPORT'):
        with pytest.raises(ValueError, match='external files'):
            run_opm_deck(f'RUNSPEC\n{key}\nEND', tmp_path, trusted=True)
    with pytest.raises(FileNotFoundError, match='executable'):
        run_opm_deck('RUNSPEC\nEND', tmp_path, executable='/missing/flow', trusted=True)


def _check_fields(case, result):
    assert result.pressure_pa.shape[1:] == case.grid.shape
    np.testing.assert_allclose(result.time_s[-len(case.report_days):] / 86400., case.report_days)
    np.testing.assert_allclose(result.x_m, case.grid.centers[0])
    np.testing.assert_allclose(result.y_m, case.grid.centers[1])
    np.testing.assert_allclose(result.depth_m, case.grid.centers[2])
    assert np.isfinite(result.pressure_pa).all() and np.min(result.pressure_pa) > 0
    for s in (result.water_saturation, result.oil_saturation):
        assert np.isfinite(s).all() and np.min(s) >= -1e-6 and np.max(s) <= 1 + 1e-6
    total = result.water_saturation + result.oil_saturation
    if result.gas_saturation is not None:
        total += result.gas_saturation
    np.testing.assert_allclose(total, 1.)
    assert result.native.version.lower().startswith('flow ')
    for name in ('RESERVOIR.DATA', 'RESERVOIR.UNRST', 'RESERVOIR.EGRID',
                 'RESERVOIR.SMSPEC', 'RESERVOIR.UNSMRY', 'flow.log'):
        assert result.native.hashes[name] == hashlib.sha256((result.native.workdir / name).read_bytes()).hexdigest()


@requires_flow
def test_native_nonuniform_heterogeneous_waterflood_and_shut_in(tmp_path):
    case = hetero_case()
    r = run_opm_reservoir(case, tmp_path, executable=FLOW)
    _check_fields(case, r)
    assert r.gas_saturation is None
    assert np.ptp(r.pressure_pa[-1]) > 1e4
    assert r.water_saturation[-1].max() > .25
    rates, unit = r.summary.series('WWIR', 'INJ')
    assert unit == 'SM3/DAY'
    assert rates[-1] == 0.  # explicit shut-in; measured solver output
    assert np.any(np.isclose(rates, 8.))  # scheduled, not hard-coded by parser
    pressure, unit = r.summary.series('WBHP', 'INJ')
    assert unit == 'BARSA' and pressure[0] == pytest.approx(220., rel=1e-4)


@requires_flow
def test_native_producer_only_depletion_with_numeric_options(tmp_path):
    case = simple_case()
    numerics = OpmNumerics(adaptive_time_stepping=False, linear_solver='ilu0', max_newton_iterations=25,
                           linear_max_iterations=100, tolerance_mb=1e-8, tolerance_cnv=1e-3)
    r = run_opm_reservoir(case, tmp_path, executable=FLOW, numerics=numerics)
    _check_fields(case, r)
    assert r.pressure_pa[-1].max() < 200e5
    oil_rate, unit = r.summary.series('WOPR', 'PROD')
    assert unit == 'SM3/DAY' and np.all(oil_rate > 0.)
    water, _ = r.summary.series('WWPR', 'PROD')
    assert oil_rate[-1] + water[-1] == pytest.approx(3., rel=1e-4)
    assert '--linear-solver=ilu0' in r.native.arguments
    assert '--enable-adaptive-time-stepping=false' in r.native.arguments
    assert '--linear-solver-ignore-convergence-failure=false' in r.native.arguments


@requires_flow
def test_native_simultaneous_water_gas_injection_multiple_wells(tmp_path):
    case = gas_case()
    r = run_opm_reservoir(case, tmp_path, executable=FLOW)
    _check_fields(case, r)
    assert r.gas_saturation is not None
    assert np.all(r.gas_saturation >= -1e-6) and np.all(r.gas_saturation <= 1 + 1e-6)
    assert r.gas_saturation[-1].max() > .1 and r.water_saturation[-1].max() > .2
    np.testing.assert_allclose(r.summary.series('WGIR', 'GINJ')[0], [2000., 2500.], rtol=1e-4)
    np.testing.assert_allclose(r.summary.series('WWIR', 'WINJ')[0], [5., 5.], rtol=1e-4)
    np.testing.assert_allclose(r.summary.series('WBHP', 'PROD')[0], [192., 192.], rtol=1e-4)


@requires_flow
def test_native_gas_and_water_production_rate_controls(tmp_path):
    r = run_opm_reservoir(gas_case(rate_switch=True), tmp_path, executable=FLOW)
    _check_fields(gas_case(rate_switch=True), r)
    assert r.summary.series('WGPR', 'PROD')[0][0] == pytest.approx(2000., rel=1e-4)
    assert r.summary.series('WWPR', 'PROD')[0][-1] == pytest.approx(1., rel=1e-4)


@requires_flow
def test_trusted_native_deck_and_summary_artifact_integrity(tmp_path):
    deck = waterflood_deck(OpmWaterflood())
    r = run_opm_deck(deck, tmp_path, trusted=True, executable=FLOW)
    summary = read_opm_summary(r)
    assert summary.time_s[-1] == pytest.approx(7 * 86400)
    rates, unit = summary.series('FWIR')
    assert unit == 'SM3/DAY' and rates[-1] == pytest.approx(10., rel=1e-4)
    with pytest.raises(ValueError, match='empty'):
        run_opm_deck(deck, tmp_path, trusted=True, executable=FLOW)
    path = tmp_path / 'RESERVOIR.UNSMRY'
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError, match='changed native summary artifact'):
        read_opm_summary(r)

@requires_flow
@pytest.mark.parametrize('solver', ['cprw', 'dilu'])
def test_native_verified_linear_solver_variants(tmp_path, solver):
    r = run_opm_reservoir(simple_case(), tmp_path, executable=FLOW,
                          numerics=OpmNumerics(linear_solver=solver))
    _check_fields(simple_case(), r)
    assert '--linear-solver=' + solver in r.native.arguments
    assert r.pressure_pa[-1].max() < 200e5


def test_native_time_quantization_preserves_actual_and_requested_dates():
    expected_s = np.array([3600.9, 7201.8, 10802.7])
    actual_s = np.array([3600., 7201., 10802.])
    got = _validate_report_times(actual_s / 86400., expected_s / 86400., [1, 2, 3])
    np.testing.assert_allclose(got, actual_s, rtol=0., atol=1e-8)
    np.testing.assert_allclose(_validate_report_times(expected_s / 86400., expected_s / 86400.,
                                                      [1, 2, 3]), expected_s, rtol=0., atol=1e-8)
    # Optional native initial report is not required or manufactured.
    np.testing.assert_allclose(_validate_report_times(np.r_[0., actual_s] / 86400.,
                                                      expected_s / 86400., [0, 1, 2, 3]),
                               np.r_[0., actual_s], rtol=0., atol=1e-8)


@pytest.mark.parametrize('actual,expected,steps', [
    ([100., 199., 298.], [100., 200., 300.], [1, 2, 3]),  # cumulative drift > 1s not permitted
    ([100.5, 200.5], [101., 201.], [1, 2]),  # wrong subsecond values, not quantized native seconds
    ([101., 202.], [100., 200.], [1, 2]),  # ahead of requested
    ([100., 100.], [100.1, 100.9], [1, 2]),  # collapsed quantized reports
    ([100., 300.], [100., 200., 300.], [1, 3]),  # missing report
    ([200., 100.], [100., 200.], [1, 2]),  # reversed actual time
    ([100., 200.], [100., 200.], [2, 1]),  # reversed report sequence
    ([0., 100.], [.5, 100.], [1, 2]),  # don't confuse collapsed requested report with initial state
])
def test_quantization_rejects_missing_collapsed_wrong_or_out_of_order_reports(actual, expected, steps):
    with pytest.raises(ValueError):
        _validate_report_times(np.asarray(actual) / 86400., np.asarray(expected) / 86400., steps)


def test_summary_matches_native_actual_dates_at_real_precision_not_nominal_request():
    actual = np.array([201599., 403199., 604799.]) / 86400.
    summary = np.r_[1., actual].astype(np.float32).astype(float)  # includes genuine mini-step
    _validate_summary_time_coverage(summary, actual)
    incorrect = np.array([201600., 403200., 604800.]) / 86400.
    with pytest.raises(ValueError, match='summary time coverage'):
        _validate_summary_time_coverage(incorrect, actual)
    with pytest.raises(ValueError):
        _validate_summary_time_coverage(summary[[0, 2, 3]], actual)


@requires_flow
@pytest.mark.parametrize('requested_s', [
    (201600., 403200., 604800.), (3600.9, 7201.8, 10802.7),
])
def test_native_fractional_report_schedule_quantization(tmp_path, requested_s):
    # 7/3,14/3,7 days trigger a real 1-second Flow 2024.10 truncation
    # because generated TSTEP intervals are represented with finite precision.
    # Fractional-second schedule confirms the bound is per absolute time.
    case = simple_case(schedule=tuple(
        OpmScheduleInterval(s / 86400., {'PROD': OpmControl('BHP', 192.)}) for s in requested_s))
    result = run_opm_reservoir(case, tmp_path, executable=FLOW)
    np.testing.assert_allclose(result.requested_time_s, requested_s, rtol=0., atol=1e-8)
    actual = result.time_s[-len(requested_s):]
    diff = np.asarray(requested_s) - actual
    assert np.all(diff >= -1e-6) and np.all(diff <= 1. + 1e-6)
    assert np.all(np.diff(actual) > 0.)
    # Check the result's actual dates are exactly those decoded from Flow's
    # restart, not substituted nominal request days.
    from pinneapple_simulation.oilfield.opm import _restart_keywords

    native_s = np.asarray([float(a[0]) * 86400. for k, a in _restart_keywords(result.native.restart)
                           if k == 'DOUBHEAD'])
    np.testing.assert_array_equal(result.time_s, native_s)
    _validate_summary_time_coverage(result.summary.time_s / 86400., native_s / 86400.)
