import numpy as np
import pytest

from examples.industrial_lpm.cornerpoint_waterflood_balance import (
    carrier_balance,
    make_deck,
    midpoint,
    predicted_ledger,
)


def test_independent_carrier_inventory():
    pv = np.array([20.0, 40.0, 60.0])
    sw = np.array([[0.3, 0.2, 0.2], [0.4, 0.3, 0.2]])
    field = np.array([[2.0, 1.0, 3.0], [8.0, 2.0, 10.0]])
    d = carrier_balance(pv, sw, field, 0.2)
    assert d["water_balance_relative"] < 1e-15
    assert d["oil_balance_relative"] < 1e-15
    assert d["total_carrier_balance_relative"] < 1e-15
    bad = field.copy()
    bad[-1, 2] += 1
    assert carrier_balance(pv, sw, bad, 0.2)["water_balance_relative"] > 0
    with pytest.raises(ValueError):
        carrier_balance(pv, sw, field[:1], 0.2)


def test_real_geometry_and_controls():
    g, o = midpoint()
    for shape in ((12, 8, 5), (24, 16, 5)):
        deck, m, grid, cfg, coord, zcorn = make_deck(g, o, shape=shape)
        assert grid.shape == tuple(n + 1 for n in shape) + (3,)
        assert len(m.cells) == np.prod(shape)
        assert len(zcorn) == 8 * np.prod(shape)
        assert "COORD" in deck and "ZCORN" in deck and "INIT" in deck
        assert cfg.fluid.rock_compressibility_per_bar == 0
        assert cfg.fluid.pvtw[1:3] == (1.0, 0.0)
        assert cfg.fluid.pvdo[0][1] > cfg.fluid.pvdo[-1][1]
        assert max(abs(row[1] - 1.0) for row in cfg.fluid.pvdo) < 2e-6
        assert len(cfg.wells) == 4
        assert cfg.report_days == (15.0, 30.0, 60.0)
    _, _, _, cfg, _, _ = make_deck(g, o, substeps=4)
    assert len(cfg.report_days) == 12 and cfg.report_days[-1] == 60.0
    assert cfg.schedule[3].controls["WI1"].target == 0.6 * o["injection_m3_day"]
    assert cfg.schedule[4].controls["WI1"].target == o["injection_m3_day"]


def test_learned_necessary_bound_not_full_balance():
    g, o = midpoint()
    _, m, _, _, _, _ = make_deck(g, o)
    q = m.nodes[m.cells].mean(1)
    y = np.column_stack([np.full(len(q), 2.2e7), np.full(len(q), 0.2)])
    assert predicted_ledger(g, o, q, y) == dict(
        saturation_violation=0.0, pressure_table_violation_pa=0.0, water_increase_limit_relative=0.0
    )
    y[:, 1] = 1.1
    d = predicted_ledger(g, o, q, y)
    assert d["saturation_violation"] > 0 and d["water_increase_limit_relative"] > 0
