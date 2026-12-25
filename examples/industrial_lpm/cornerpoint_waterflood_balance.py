"""Native OPM Flow corner-point nearly incompressible carrier balance reference.
Separate from the legacy compressible dead-oil and Cartesian cases.
Ordinary synthetic oil/water, closed boundaries, no field calibration.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from pinneapple_simulation.oilfield import (
    OpmCartesianGrid,
    OpmControl,
    OpmDeadOilFluid,
    OpmNumerics,
    OpmReservoirCase,
    OpmScheduleInterval,
    OpmWell,
    read_opm_summary,
    run_opm_deck,
)
from pinneapple_simulation.oilfield.opm import _restart_keywords, _validate_report_times
from pinneapple_simulation.oilfield.opm_cases import (
    _array_keyword,
    _summary_keywords,
    _validate_summary_time_coverage,
    reservoir_deck,
)

from .advanced_reservoir import eclipse_geometry
from .industrial_geometry import reservoir_geometry, validate_hex

TOP = 1700.0
SHAPE = (24, 16, 5)
DAYS = (15.0, 30.0, 60.0)
LIMITS = {
    "pore_volume_relative": 0.001,
    "water_balance_relative": 0.005,
    "oil_balance_relative": 0.005,
    "total_carrier_balance_relative": 0.005,
    "summary_well_balance_relative": 0.005,
    "saturation_violation": 1e-7,
}
LIMITATIONS = (
    "Synthetic fully active dipping/undulating five-layer corner-point waterflood, "
    "unit water formation volume factor and weakly pressure-dependent oil FVF, rigid rock, ordinary immiscible oil/water, no dissolved gas. "
    "Closed external boundaries. Not legacy compressible PVT, no field/history matching, reserve or production qualification."
)


def make_deck(g, o, *, shape=SHAPE, substeps=1):
    nx, ny, nz = shape
    if (
        nz != 5
        or nx < 8
        or ny < 6
        or nx * ny * nz > 30000
        or not isinstance(substeps, int)
        or not 1 <= substeps <= 8
    ):
        raise ValueError("Five-layer corner-point resolution/report budget invalid")
    m, grid = reservoir_geometry(g, shape=shape)
    x = (np.arange(nx) + 0.5) / nx
    y = (np.arange(ny) + 0.5) / ny
    X, Y = np.meshgrid(x, y, indexing="ij")
    centre = 0.5 + o["channel_meander"] * np.sin(2 * np.pi * X)
    channel = np.exp(-(((Y - centre) / o["channel_width_fraction"]) ** 2))
    layer = np.array([1.0, 2.1, 0.10, 1.5, 0.65])
    k = o["base_permx_md"] * (0.6 + o["channel_contrast"] * channel[..., None]) * layer
    poro = np.broadcast_to(
        (0.12 + 0.12 * channel[..., None]) * np.array([0.9, 1.0, 0.75, 1.1, 0.85]), shape
    ).copy()
    placeholder = OpmCartesianGrid(
        (g["length_m"] / nx,) * nx,
        (g["width_m"] / ny,) * ny,
        (g["thickness_m"] / nz,) * nz,
        top_depth_m=TOP,
    )

    # Same physical fractional well locations on every resolution; cell completion positions
    # are nearest containing cell, and not fixed indices across the meshes.
    def ij(u, v):
        return (min(nx - 1, int(nx * u)), min(ny - 1, int(ny * v)))

    wells = tuple(
        OpmWell(name, kind, tuple((*ij(u, v), z) for z in zs))
        for name, kind, u, v, zs in (
            ("WI1", "injector", 0.125, 0.1875, (1, 2, 3)),
            ("WI2", "injector", 0.125, 0.8125, (1, 2, 3)),
            ("WP1", "producer", 0.875, 0.3125, (0, 1, 3, 4)),
            ("WP2", "producer", 0.875, 0.6875, (0, 1, 3, 4)),
        )
    )
    schedule = []
    start = 0.0
    for day, f in zip(DAYS, (0.6, 1.0, 0.9), strict=True):
        control = {
            "WI1": OpmControl("RATE", o["injection_m3_day"] * f, 350.0),
            "WI2": OpmControl("RATE", o["injection_m3_day"] * f, 350.0),
            "WP1": OpmControl("BHP", o["producer_bhp_bar"]),
            "WP2": OpmControl("BHP", o["producer_bhp_bar"]),
        }
        schedule.extend(
            OpmScheduleInterval(float(end), control)
            for end in np.linspace(start, day, substeps + 1)[1:]
        )
        start = day
    depth = m.nodes[m.cells].mean(1)[:, 2].reshape(shape, order="F")
    fluid = OpmDeadOilFluid(
        pvtw=(200.0, 1.0, 0.0, 1.0, 0.0),
        pvdo=((50.0, 1.000001, 5.0), (400.0, 0.999999, 5.0001)),
        rock_compressibility_per_bar=0.0,
    )
    cfg = OpmReservoirCase(
        grid=placeholder,
        fluid=fluid,
        porosity=poro,
        permx_md=k,
        permy_md=0.7 * k,
        permz_md=0.07 * k,
        initial_pressure_bar=220.0 + 800.0 * 9.80665 * depth / 1e5,
        initial_water=0.2,
        wells=wells,
        schedule=tuple(schedule),
    )
    deck = reservoir_deck(cfg)
    start = deck.index("GRID\n") + len("GRID\n")
    end = deck.index("PORO\n", start)
    coord, zcorn = eclipse_geometry(grid)
    deck = (
        deck[:start]
        + _array_keyword("COORD", coord)
        + _array_keyword("ZCORN", zcorn)
        + f"ACTNUM\n {np.prod(shape)}*1 /\nINIT\n"
        + deck[end:]
    )
    deck = deck.replace(
        "PINNEAPPLE CONFIGURABLE CARTESIAN OIL WATER",
        "PINNEAPPLE RIGID CARRIER CORNER POINT WATERFLOOD",
    )
    return deck, m, grid, cfg, coord, zcorn


def native_grid(path, coord, zcorn, grid, shape):
    arrays = {}
    for key, _, arr in _summary_keywords(path, {"COORD", "ZCORN", "ACTNUM"}):
        if key in arrays:
            raise ValueError("duplicate EGRID geometry key")
        arrays[key] = arr
    if (
        set(arrays) != {"COORD", "ZCORN", "ACTNUM"}
        or len(arrays["ACTNUM"]) != int(np.prod(shape))
        or not np.all(arrays["ACTNUM"] == 1)
    ):
        raise ValueError("native EGRID inactive or incomplete")
    if not np.allclose(arrays["COORD"], coord, rtol=0, atol=3e-4) or not np.allclose(
        arrays["ZCORN"], zcorn, rtol=0, atol=3e-4
    ):
        raise ValueError("native EGRID differs from required cell geometry")
    nzco = np.asarray(arrays["ZCORN"], float).reshape(tuple(2 * n for n in shape), order="F")
    co = np.asarray(arrays["COORD"], float).reshape(shape[1] + 1, shape[0] + 1, 6)
    native = grid.copy()
    seen = np.zeros(grid.shape[:-1], bool)
    native[..., :2] = np.broadcast_to(
        co[..., :2].transpose(1, 0, 2)[:, :, None, :], grid[..., :2].shape
    )
    nx, ny, nz = shape
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                sl = (slice(a, a + nx), slice(b, b + ny), slice(c, c + nz))
                z = nzco[a::2, b::2, c::2] - TOP
                prior = seen[sl]
                if not np.allclose(native[sl][..., 2][prior], z[prior], rtol=0, atol=3e-4):
                    raise ValueError("EGRID shared node discontinuity")
                native[sl][..., 2] = z
                seen[sl] = True
    if not seen.all():
        raise ValueError("incomplete native grid")
    return native


def carrier_balance(pv, sw, summary_volumes, initial_sw, *, inv_bo=1.0, initial_inv_bo=1.0):
    """Independent surface-volume balance; Bw=1, rigid rock, pressure-dependent inverse Bo."""
    pv = np.asarray(pv, float)
    sw = np.asarray(sw, float)
    q = np.asarray(summary_volumes, float)
    if (
        pv.ndim != 1
        or sw.ndim != 2
        or sw.shape[1] != len(pv)
        or q.shape != (len(sw), 3)
        or not np.isfinite(pv).all()
        or not np.isfinite(sw).all()
        or not np.isfinite(q).all()
        or (pv <= 0).any()
    ):
        raise ValueError("Complete finite pore/saturation/cumulative carrier ledgers required")
    initial_sw = np.broadcast_to(initial_sw, pv.shape)
    water = (sw - initial_sw) @ pv
    inv_bo = np.broadcast_to(inv_bo, sw.shape)
    initial_inv_bo = np.broadcast_to(initial_inv_bo, pv.shape)
    if (
        not np.isfinite(inv_bo).all()
        or not np.isfinite(initial_inv_bo).all()
        or (inv_bo <= 0).any()
        or (initial_inv_bo <= 0).any()
    ):
        raise ValueError("Invalid inverse oil FVF")
    oil = ((1 - sw) * inv_bo - (1 - initial_sw) * initial_inv_bo) @ pv
    # cumulative FOPT, FWPT, FWIT, actual native integrated surface volumes
    oil_net = -q[:, 0]
    water_net = q[:, 2] - q[:, 1]
    total_net = water_net + oil_net
    scale = np.maximum(np.abs(q).sum(axis=1), 1.0)
    return dict(
        water_balance_relative=float(np.max(np.abs(water - water_net) / scale)),
        oil_balance_relative=float(np.max(np.abs(oil - oil_net) / scale)),
        total_carrier_balance_relative=float(np.max(np.abs(water + oil - total_net) / scale)),
        saturation_violation=max(float(sw.max() - 1), float(-sw.min()), 0.0),
        water_inventory_change_m3=float(water[-1]),
        oil_inventory_change_m3=float(oil[-1]),
        field_oil_produced_m3=float(q[-1, 0]),
        field_water_produced_m3=float(q[-1, 1]),
        field_water_injected_m3=float(q[-1, 2]),
    )


def read_native(flow, mesh, shape, cfg):
    frames = []
    for key, a in _restart_keywords(flow.restart, gas=False):
        if key == "SEQNUM":
            frames.append({})
        if not frames or key in frames[-1]:
            raise ValueError("invalid native restart sequence")
        frames[-1][key] = a
    n = len(mesh.cells)
    press = []
    sw = []
    days = []
    steps = []
    for f in frames:
        if set(f) != {"SEQNUM", "INTEHEAD", "DOUBHEAD", "PRESSURE", "SWAT"}:
            raise ValueError("missing native restart fields")
        h = f["INTEHEAD"]
        p = f["PRESSURE"]
        s = f["SWAT"]
        if (
            tuple(h[8:11]) != shape
            or h[11] != n
            or h[2] != 1
            or h[14] != 3
            or len(p) != n
            or len(s) != n
            or not np.isfinite(p).all()
            or not np.isfinite(s).all()
            or np.any(p <= 0)
        ):
            raise ValueError("native restart inconsistent with fully active metric contract")
        press.append(p.astype(float) * 1e5)
        sw.append(s.astype(float))
        days.append(float(f["DOUBHEAD"][0]))
        steps.append(int(f["SEQNUM"][0]))
    time = _validate_report_times(days, cfg.report_days, steps)
    summary = read_opm_summary(flow)
    _validate_summary_time_coverage(summary.time_s / 86400.0, np.asarray(days))
    ids = np.array([int(np.argmin(np.abs(summary.time_s - t))) for t in time])
    if np.max(abs(summary.time_s[ids] - time)) > 2.0:
        raise ValueError("native summary/restart time mismatch")
    field = []
    well = []
    for field_key, well_key in (("FOPT", "WOPT"), ("FWPT", "WWPT"), ("FWIT", "WWIT")):
        f, unit = summary.series(field_key)
        if unit != "SM3":
            raise ValueError("unexpected field volume unit " + unit)
        field.append(f[ids])
        cols = []
        for w in cfg.wells:
            s, unit = summary.series(well_key, w.name)
            if unit != "SM3":
                raise ValueError("unexpected well volume unit " + unit)
            cols.append(s[ids])
        well.append(np.sum(cols, axis=0))
    arrays = [
        np.asarray(a, float)
        for key, _, a in _summary_keywords(flow.workdir / "RESERVOIR.INIT", {"PORV"})
    ]
    if len(arrays) != 1 or arrays[0].shape != (n,):
        raise ValueError("missing native active PORV")
    pv = arrays[0]
    field = np.asarray(field).T
    well = np.asarray(well).T
    q = mesh.nodes[mesh.cells].mean(1)
    target = np.column_stack((press[-1], sw[-1]))
    return dict(
        query_m=q,
        target=target,
        time_s=time,
        pressure_pa=np.asarray(press),
        water_saturation=np.asarray(sw),
        native_pore_volume_m3=pv,
        geometry_pore_volume_m3=mesh.volumes * cfg.porosity.ravel(order="F"),
        initial_sw=cfg.initial_water.ravel(order="F"),
        initial_pressure_pa=cfg.initial_pressure_bar.ravel(order="F") * 1e5,
        oil_pvdo=np.asarray(cfg.fluid.pvdo),
        field_cumulative_m3=field,
        well_cumulative_m3=well,
        permx_md=cfg.permx_md,
        permy_md=cfg.permy_md,
        permz_md=cfg.permz_md,
        porosity=cfg.porosity,
        summary_values=summary.values,
        summary_time_s=summary.time_s,
    )


def audit_fields(r):
    pv = r["native_pore_volume_m3"]
    gpv = r["geometry_pore_volume_m3"]
    if pv.shape != gpv.shape or not np.isfinite(gpv).all() or (gpv <= 0).any():
        raise ValueError("invalid geometric pore volume")
    table = r["oil_pvdo"]

    def inv_bo(p):
        if np.min(p) < table[0, 0] * 1e5 or np.max(p) > table[-1, 0] * 1e5:
            raise ValueError("Pressure outside declared PVT range")
        return np.interp(p, table[:, 0] * 1e5, 1 / table[:, 1])

    d = carrier_balance(
        pv,
        r["water_saturation"],
        r["field_cumulative_m3"],
        r["initial_sw"],
        inv_bo=inv_bo(r["pressure_pa"]),
        initial_inv_bo=inv_bo(r["initial_pressure_pa"]),
    )
    d["pore_volume_relative"] = float(np.max(abs(pv - gpv) / gpv))
    field = r["field_cumulative_m3"]
    well = r["well_cumulative_m3"]
    d["summary_well_balance_relative"] = float(
        np.max(abs(field - well) / np.maximum(abs(field), 1.0))
    )
    if not np.array_equal(
        r["target"], np.column_stack((r["pressure_pa"][-1], r["water_saturation"][-1]))
    ):
        raise ValueError("native final target mismatch")
    return d | dict(
        min_pressure_pa=float(np.min(r["pressure_pa"])),
        max_pressure_pa=float(np.max(r["pressure_pa"])),
        min_sw=float(np.min(r["water_saturation"])),
        max_sw=float(np.max(r["water_saturation"])),
        native_pore_volume_m3=float(np.sum(pv)),
    )


def screen(d):
    for k, v in LIMITS.items():
        if not np.isfinite(d[k]) or d[k] > v:
            raise ValueError(f"Native OPM carrier gate {k}={d[k]} exceeds {v}")


def simulate_native(g, o, folder, *, shape=SHAPE, substeps=1, check=True):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    deck, generated, grid, cfg, coord, zcorn = make_deck(g, o, shape=shape, substeps=substeps)
    flow = run_opm_deck(
        deck,
        folder / "flow",
        trusted=True,
        executable=os.environ.get("OPM_FLOW_EXECUTABLE", "flow"),
        timeout_s=150.0,
        threads=1,
        numerics=OpmNumerics(linear_solver="cprw", tolerance_mb=1e-8, tolerance_cnv=1e-6),
    )
    native = native_grid(flow.workdir / "RESERVOIR.EGRID", coord, zcorn, grid, shape)
    mesh = validate_hex(native.reshape(-1, 3), generated.cells)
    r = read_native(flow, mesh, shape, cfg)
    d = audit_fields(r)
    mesh.export(folder)
    np.savez_compressed(folder / "native_fields.npz", **r)
    columns = read_opm_summary(flow).columns
    (folder / "provenance.json").write_text(
        json.dumps(
            dict(
                solver="OPM Flow",
                version=flow.version,
                arguments=flow.arguments,
                source_hashes=dict(flow.hashes),
                geometry=g,
                operating=o,
                shape=shape,
                substeps=substeps,
                native_pressure_saturation="EGRID matched active i-fastest ordering, pressure METRIC bar to Pa, no interpolation",
                diagnostics=d,
                summary_columns=[
                    dict(keyword=x.keyword, name=x.name, number=x.number, unit=x.unit)
                    for x in columns
                ],
                well_deck_completions={w.name: w.completions for w in cfg.wells},
                scope=LIMITATIONS,
                licence="GPL-3.0-or-later native OPM solver; synthetic generated data",
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if check:
        screen(d)
    return mesh.points, mesh.normals, r["query_m"], r["target"]


def audit_native(path, g, o, q, target, *, shape=SHAPE, substeps=1, check=True):
    path = Path(path)
    p = json.loads((path.parent / "provenance.json").read_text())
    for name, sha in p["source_hashes"].items():
        fp = path.parent / "flow" / name
        if not fp.is_file() or hashlib.sha256(fp.read_bytes()).hexdigest() != sha:
            raise ValueError("Native OPM artifact hash mismatch")
    deck, m, grid, cfg, coord, zcorn = make_deck(g, o, shape=shape, substeps=substeps)
    if p["source_hashes"]["RESERVOIR.DATA"] != hashlib.sha256(deck.encode("ascii")).hexdigest():
        raise ValueError("Native OPM regenerated deck mismatch")
    from pinneapple_simulation.oilfield.opm_cases import OpmNativeRun

    flow = OpmNativeRun(
        path.parent / "flow", p["version"], p["source_hashes"], tuple(p["arguments"])
    )
    native = native_grid(flow.workdir / "RESERVOIR.EGRID", coord, zcorn, grid, shape)
    mesh = validate_hex(native.reshape(-1, 3), m.cells)
    actual = read_native(flow, mesh, shape, cfg)
    with np.load(path, allow_pickle=False) as r:
        if set(r.files) != set(actual) or any(
            not np.array_equal(r[k], v) for k, v in actual.items()
        ):
            raise ValueError("Native OPM cache inconsistent with actual binary fields")
    if not np.allclose(q, actual["query_m"], rtol=1e-6, atol=1e-7) or not np.allclose(
        target, actual["target"], rtol=1e-6, atol=1e-7
    ):
        raise ValueError("Native OPM query/target mismatch")
    d = audit_fields(actual)
    if check:
        screen(d)
    return d


CASE_NAME = "cornerpoint_waterflood_balance"
FIELDS = {"pressure_pa": "Pa", "water_saturation": "1"}
RELATED = ("lpm:oil_reservoir_corner_point", "lpm:oil_reservoir")


def predicted_ledger(g, o, q, pred):
    # Learned only final pressure/saturation. No independent learned well
    # rate or flux outputs; do not claim learned phase balance.
    _, m, _, cfg, _, _ = make_deck(g, o)
    p = np.asarray(pred, float)
    q0 = m.nodes[m.cells].mean(1)
    if (
        p.shape != (len(q0), 2)
        or not np.allclose(q, q0, rtol=0, atol=0.0005)
        or not np.isfinite(p).all()
    ):
        raise ValueError("Ordered full native corner-point final fields required")
    pv = m.volumes * cfg.porosity.ravel(order="F")
    initial = 0.2
    # Maximum water addition by scheduled rate limit; production can only
    # reduce net inventory, hence this is an independent necessary bound.
    max_inj = 2 * o["injection_m3_day"] * (0.6 * 15 + 1.0 * 15 + 0.9 * 30)
    inc = float(np.dot(pv, p[:, 1] - initial))
    return dict(
        saturation_violation=max(float(p[:, 1].max() - 1), float(-p[:, 1].min()), 0.0),
        pressure_table_violation_pa=max(
            float(5e6 - p[:, 0].min()), float(p[:, 0].max() - 4e7), 0.0
        ),
        water_increase_limit_relative=max(0.0, inc - max_inj) / max(max_inj, 1.0),
    )


def make(case_name, native_dir):
    import re

    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Rigid-carrier refined native OPM corner-point waterflood",
        domain="civil synthetic reservoir research",
        fields=FIELDS,
        field_scale=(2e7, 1.0),
        characteristic_length_m=600.0,
        tolerance=0.08,
        geometry_params={
            "length_m": (500.0, 700.0),
            "width_m": (380.0, 520.0),
            "thickness_m": (35.0, 50.0),
            "dip_m": (15.0, 30.0),
            "dome_relief_m": (8.0, 20.0),
        },
        operating_params={
            "base_permx_md": (70.0, 140.0),
            "channel_contrast": (1.5, 3.5),
            "channel_width_fraction": (0.1, 0.2),
            "channel_meander": (0.1, 0.2),
            "injection_m3_day": (100.0, 180.0),
            "producer_bhp_bar": (195.0, 210.0),
        },
        reference={
            "name": "Native OPM Flow rigid carrier corner-point finite volume",
            "implements": "solver",
            "provenance": LIMITATIONS,
            "licence": "GPL-3.0-or-later",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe native case label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def midpoint():
    return (
        dict(length_m=600.0, width_m=450.0, thickness_m=42.5, dip_m=22.5, dome_relief_m=14.0),
        dict(
            base_permx_md=105.0,
            channel_contrast=2.5,
            channel_width_fraction=0.15,
            channel_meander=0.15,
            injection_m3_day=140.0,
            producer_bhp_bar=202.5,
        ),
    )


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    g, o = midpoint()
    configurations = {
        "grid_12": ((12, 8, 5), 1),
        "grid_24": (SHAPE, 1),
        "grid_48": ((48, 32, 5), 1),
        "time_2": (SHAPE, 2),
        "time_4": (SHAPE, 4),
    }
    records = {}
    for name, (shape, substeps) in configurations.items():
        _, _, q, y = simulate_native(
            g, o, folder / name, shape=shape, substeps=substeps, check=False
        )
        d = audit_native(
            folder / name / "native_fields.npz",
            g,
            o,
            q,
            y,
            shape=shape,
            substeps=substeps,
            check=False,
        )
        records[name] = dict(shape=shape, report_substeps=substeps, metrics=d)
    checks = {}
    for name, coarse, fine in (
        ("lateral", "grid_24", "grid_48"),
        ("report_step", "time_2", "time_4"),
    ):
        for key in (
            "field_oil_produced_m3",
            "field_water_produced_m3",
            "field_water_injected_m3",
            "min_pressure_pa",
            "max_pressure_pa",
        ):
            a = records[coarse]["metrics"][key]
            b = records[fine]["metrics"][key]
            change = abs(a - b) / max(abs(b), 1.0)
            checks[name + "." + key] = dict(
                relative_change=change, limit=0.05, passed=change <= 0.05
            )
    result = dict(
        records=records,
        checks=checks,
        scope=LIMITATIONS,
        time_note="Adaptive solver report caps change; native internal timestep not forced equal to report interval. Vertical stratigraphic layer count is fixed.",
    )
    (folder / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
