"""Configurable OPM Flow cases and a native Eclipse deck escape hatch.

Generated cases are fully active, rectilinear, METRIC oil/water or immiscible oil/water/gas.
The trusted native runner passes a self-contained deck to Flow without pretending
that every supported Flow physics/geometry has a PINNeAPPle field adapter.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np

from .opm import _record, _restart_keywords, _validate_report_times


@dataclass(frozen=True)
class OpmCartesianGrid:
    """Widths in metres along every axis, depth positive downward."""

    dx_m: tuple[float, ...] = (20.,) * 8
    dy_m: tuple[float, ...] = (20.,) * 2
    dz_m: tuple[float, ...] = (5.,) * 2
    top_depth_m: float = 1000.

    def __post_init__(self) -> None:
        for name in ('dx_m', 'dy_m', 'dz_m'):
            arr = np.asarray(getattr(self, name), dtype=float)
            if arr.ndim != 1 or not len(arr) or not np.isfinite(arr).all() or np.any(arr <= 0):
                raise ValueError(f'{name}: specify finite positive widths for every axis cell')
            if not np.isfinite(arr.sum()):
                raise ValueError(f'{name}: total extent is not finite')
            object.__setattr__(self, name, tuple(float(x) for x in arr))
        if math.prod(self.shape) > 100_000:
            raise ValueError('generated case supports at most 100000 fully active cells')
        if not np.isfinite(self.top_depth_m) or self.top_depth_m <= 0:
            raise ValueError('top_depth_m must be finite and positive')

    @property
    def shape(self) -> tuple[int, int, int]:
        return len(self.dx_m), len(self.dy_m), len(self.dz_m)

    @property
    def centers(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y, z = (np.cumsum(w) - np.asarray(w) / 2 for w in (self.dx_m, self.dy_m, self.dz_m))
        return x, y, z + self.top_depth_m


def _number(x: float, name: str, *, positive: bool = True) -> float:
    if isinstance(x, (bool, np.bool_)) or not np.isscalar(x):
        raise ValueError(f'{name} must be a scalar')
    try:
        value = float(x)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a number') from exc
    if not np.isfinite(value) or (positive and value <= 0) or (not positive and value < 0):
        raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')
    return value


def _table(value: Sequence[Sequence[float]], columns: int, name: str) -> np.ndarray:
    a = np.asarray(value, dtype=float)
    if a.ndim != 2 or a.shape[1] != columns or len(a) < 2 or len(a) > 1000 or not np.isfinite(a).all():
        raise ValueError(f'{name} requires 2–1000 finite rows of {columns} columns')
    if not np.all(np.diff(a[:, 0]) > 0):
        raise ValueError(f'{name} first column must increase strictly')
    return a


@dataclass(frozen=True)
class OpmDeadOilFluid:
    """METRIC fluid/rock properties: bar, cP, kg/m³, compressibility per bar.

    PVDO rows: pressure, oil formation volume factor, oil viscosity.
    SWOF rows: water saturation, krw, kro, capillary pressure (bar).
    PVTW: reference pressure, Bw, compressibility, viscosity, viscosibility.
    """

    oil_density_kg_m3: float = 800.
    water_density_kg_m3: float = 1000.
    pvtw: tuple[float, float, float, float, float] = (200., 1., 4.5e-5, 1., 0.)
    pvdo: tuple[tuple[float, float, float], ...] = ((50., 1.03, 5.), (200., 1., 5.1), (400., .97, 5.2))
    swof: tuple[tuple[float, float, float, float], ...] = (
        (0., 0., 1., 0.), (.2, .04, .64, 0.), (.5, .25, .25, 0.), (.8, .64, .04, 0.), (1., 1., 0., 0.))
    rock_reference_bar: float = 200.
    rock_compressibility_per_bar: float = 1e-5

    def __post_init__(self) -> None:
        for key in ('oil_density_kg_m3', 'water_density_kg_m3', 'rock_reference_bar'):
            object.__setattr__(self, key, _number(getattr(self, key), key))
        object.__setattr__(self, 'rock_compressibility_per_bar',
                           _number(self.rock_compressibility_per_bar, 'rock_compressibility', positive=False))
        if len(self.pvtw) != 5:
            raise ValueError('PVTW requires five values')
        water = tuple(_number(v, 'PVTW', positive=i in (0, 1, 3)) for i, v in enumerate(self.pvtw))
        object.__setattr__(self, 'pvtw', water)
        oil = _table(self.pvdo, 3, 'PVDO')
        if np.any(oil <= 0.) or np.any(np.diff(oil[:, 1]) > 0):
            raise ValueError('PVDO pressure, volume factor and viscosity must be positive; Bo nonincreasing')
        relperm = _table(self.swof, 4, 'SWOF')
        if (np.any(relperm[:, :3] < 0) or np.any(relperm[:, :3] > 1)
                or np.any(np.diff(relperm[:, 1]) < 0) or np.any(np.diff(relperm[:, 2]) > 0)
                or not np.isclose(relperm[0, 1], 0.) or not np.isclose(relperm[-1, 2], 0.)):
            raise ValueError('SWOF requires bounds [0,1], increasing krw, decreasing kro and zero endpoint mobility')
        for k, table in (('pvdo', oil), ('swof', relperm)):
            object.__setattr__(self, k, tuple(tuple(map(float, row)) for row in table))


@dataclass(frozen=True)
class OpmImmiscibleGasFluid(OpmDeadOilFluid):
    """Three immiscible phases, without DISGAS or VAPOIL.

    PVDG rows: pressure (bar), gas formation volume factor, viscosity (cP).
    SGOF rows: gas saturation, krg, krog, capillary pressure (bar).
    This is not a dissolved-gas black-oil or compositional EOS.
    """

    gas_density_kg_m3: float = 1.2
    pvdg: tuple[tuple[float, float, float], ...] = ((50., .02, .020), (200., .005, .025), (400., .0025, .028))
    sgof: tuple[tuple[float, float, float, float], ...] = (
        (0., 0., 1., 0.), (.2, .04, .64, 0.), (.5, .25, .25, 0.), (.8, .64, .04, 0.), (1., 1., 0., 0.))

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, 'gas_density_kg_m3', _number(self.gas_density_kg_m3, 'gas_density_kg_m3'))
        gas = _table(self.pvdg, 3, 'PVDG')
        if np.any(gas <= 0.) or np.any(np.diff(gas[:, 1]) > 0):
            raise ValueError('PVDG pressure, volume factor and viscosity must be positive; Bg nonincreasing')
        relperm = _table(self.sgof, 4, 'SGOF')
        if (np.any(relperm[:, :3] < 0) or np.any(relperm[:, :3] > 1)
                or np.any(np.diff(relperm[:, 1]) < 0) or np.any(np.diff(relperm[:, 2]) > 0)
                or not np.isclose(relperm[0, 1], 0.) or not np.isclose(relperm[-1, 2], 0.)):
            raise ValueError('SGOF requires bounds [0,1], increasing krg, decreasing krog and zero endpoint mobility')
        for k, table in (('pvdg', gas), ('sgof', relperm)):
            object.__setattr__(self, k, tuple(tuple(map(float, row)) for row in table))
        if not np.isclose(self.swof[0][0] + self.sgof[-1][0], 1.):
            raise ValueError('SGOF maximum gas plus connate water saturation must equal one')
        if max(self.pvdo[0][0], self.pvdg[0][0]) >= min(self.pvdo[-1][0], self.pvdg[-1][0]):
            raise ValueError('PVDO and PVDG pressure ranges must overlap')


@dataclass(frozen=True)
class OpmWell:
    """One fixed well, zero-based (i,j,k) completions; diameter in metres."""

    name: str
    kind: Literal['injector', 'producer']
    completions: tuple[tuple[int, int, int], ...]
    diameter_m: float = .2
    injection_phase: Literal['water', 'gas'] = 'water'

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not re.fullmatch(r'[A-Z][A-Z0-9_]{0,7}', self.name):
            raise ValueError('well name requires 1–8 uppercase ASCII letters/digits/underscore')
        if self.kind not in ('injector', 'producer'):
            raise ValueError('well kind must be injector or producer')
        if self.injection_phase not in ('water', 'gas') or (self.kind == 'producer' and self.injection_phase != 'water'):
            raise ValueError('injection phase is water or gas, for injectors only')
        cells = tuple(tuple(c) for c in self.completions)
        if not cells or any(len(c) != 3 or any(type(i) is not int or i < 0 for i in c) for c in cells):
            raise ValueError('well requires nonnegative integer (i,j,k) completions')
        if len(set(cells)) != len(cells):
            raise ValueError('duplicate well completions')
        object.__setattr__(self, 'completions', cells)
        object.__setattr__(self, 'diameter_m', _number(self.diameter_m, 'well diameter'))


@dataclass(frozen=True)
class OpmControl:
    """Well control: RATE injector (surface m³/d), producer ORAT/WRAT/GRAT/LRAT,
    or BHP (bar). For rate modes bhp_bar is a pressure limit; BHP uses target.
    Status SHUT leaves the named well defined but closed for the interval.
    """

    mode: Literal['RATE', 'ORAT', 'WRAT', 'GRAT', 'LRAT', 'BHP']
    target: float
    bhp_bar: float | None = None
    status: Literal['OPEN', 'SHUT'] = 'OPEN'

    def __post_init__(self) -> None:
        if self.mode not in ('RATE', 'ORAT', 'WRAT', 'GRAT', 'LRAT', 'BHP') or self.status not in ('OPEN', 'SHUT'):
            raise ValueError('unsupported well control or status')
        object.__setattr__(self, 'target', _number(self.target, 'well target'))
        if self.mode == 'BHP':
            if self.bhp_bar is not None:
                raise ValueError('BHP mode target is the pressure; omit bhp_bar')
        else:
            object.__setattr__(self, 'bhp_bar', _number(self.bhp_bar, 'rate-control pressure limit'))

    @property
    def pressure_bar(self) -> float:
        if self.mode == 'BHP':
            return self.target
        assert self.bhp_bar is not None  # validated for rate controls
        return self.bhp_bar


@dataclass(frozen=True)
class OpmScheduleInterval:
    """Absolute report day, complete control mapping for every well, applied at interval start."""

    end_day: float
    controls: Mapping[str, OpmControl]

    def __post_init__(self) -> None:
        object.__setattr__(self, 'end_day', _number(self.end_day, 'report day'))
        if not isinstance(self.controls, Mapping) or not all(isinstance(c, OpmControl) for c in self.controls.values()):
            raise ValueError('controls must map well names to OpmControl')
        object.__setattr__(self, 'controls', MappingProxyType(dict(self.controls)))


def _cells(value: float | np.ndarray, shape: tuple[int, int, int], name: str) -> np.ndarray:
    a = np.asarray(value, dtype=float)
    if a.ndim == 0:
        a = np.full(shape, a.item())
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f'{name} must be finite scalar or array of shape {shape}, ordered (i,j,k)')
    # Immutable snapshot; input caller mutation cannot change later deck bytes.
    return np.frombuffer(np.ascontiguousarray(a, dtype=np.float64).tobytes(), dtype=np.float64).reshape(shape)


@dataclass(frozen=True)
class OpmReservoirCase:
    """Configurable fully active rectilinear oil/water or immiscible oil/water/gas case.

    Spatial arrays follow (i,j,k) indexing, permeability in mD, pressure in bar.
    Single rock/fluid region; independent x/y/z permeability and nonuniform widths.
    Specify multiple fixed fully/partially completed wells and interval controls.
    """

    grid: OpmCartesianGrid = field(default_factory=OpmCartesianGrid)
    fluid: OpmDeadOilFluid = field(default_factory=OpmDeadOilFluid)
    porosity: float | np.ndarray = .2
    permx_md: float | np.ndarray = 100.
    permy_md: float | np.ndarray = 100.
    permz_md: float | np.ndarray = 100.
    initial_pressure_bar: float | np.ndarray = 200.
    initial_water: float | np.ndarray = .2
    initial_gas: float | np.ndarray | None = None
    wells: tuple[OpmWell, ...] = ()
    schedule: tuple[OpmScheduleInterval, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.grid, OpmCartesianGrid) or not isinstance(self.fluid, OpmDeadOilFluid):
            raise ValueError('grid and fluid require typed configurations')
        shape = self.grid.shape
        for name in ('porosity', 'permx_md', 'permy_md', 'permz_md', 'initial_pressure_bar', 'initial_water'):
            object.__setattr__(self, name, _cells(getattr(self, name), shape, name))
        if np.any(self.porosity <= 0) or np.any(self.porosity >= 1):
            raise ValueError('porosity must lie strictly within (0,1)')
        if any(np.any(getattr(self, name) <= 0) for name in ('permx_md', 'permy_md', 'permz_md')):
            raise ValueError('permeability must be positive in every active direction')
        gas = isinstance(self.fluid, OpmImmiscibleGasFluid)
        pmin, pmax = self.fluid.pvdo[0][0], self.fluid.pvdo[-1][0]
        if gas:
            pmin, pmax = max(pmin, self.fluid.pvdg[0][0]), min(pmax, self.fluid.pvdg[-1][0])
            if self.initial_gas is None:
                raise ValueError('immiscible gas case requires explicit initial_gas')
            sg = _cells(self.initial_gas, shape, 'initial_gas')
            if (np.any(sg < self.fluid.sgof[0][0]) or np.any(sg > self.fluid.sgof[-1][0])
                    or np.any(sg + self.initial_water > 1.)):
                raise ValueError('initial gas outside SGOF range or total saturation exceeds one')
            object.__setattr__(self, 'initial_gas', sg)
        elif self.initial_gas is not None:
            raise ValueError('initial_gas requires OpmImmiscibleGasFluid')
        if np.any(self.initial_pressure_bar < pmin) or np.any(self.initial_pressure_bar > pmax):
            raise ValueError('initial pressure lies outside PVDO table')
        smin, smax = self.fluid.swof[0][0], self.fluid.swof[-1][0]
        if np.any(self.initial_water < smin) or np.any(self.initial_water > smax):
            raise ValueError('initial water saturation lies outside SWOF table')
        wells, schedule = tuple(self.wells), tuple(self.schedule)
        if not wells or len(wells) > 100 or not all(isinstance(w, OpmWell) for w in wells):
            raise ValueError('define 1–100 typed wells')
        names = {w.name for w in wells}
        if len(names) != len(wells):
            raise ValueError('well names must be unique')
        for w in wells:
            if w.injection_phase == 'gas' and not gas:
                raise ValueError('gas injection requires an immiscible gas case')
            if any(any(i >= n for i, n in zip(c, shape, strict=True)) for c in w.completions):
                raise ValueError(f'{w.name}: completion outside grid')
        if not schedule or len(schedule) > 1000 or not all(isinstance(s, OpmScheduleInterval) for s in schedule):
            raise ValueError('define 1–1000 typed schedule intervals')
        if not np.all(np.diff([0., *(s.end_day for s in schedule)]) > 0):
            raise ValueError('schedule report days must strictly increase')
        for step in schedule:
            if set(step.controls) != names:
                raise ValueError('each interval must give exactly one control to every well')
            for w in wells:
                c = step.controls[w.name]
                modes = ('RATE', 'BHP') if w.kind == 'injector' else ('ORAT', 'WRAT', 'LRAT', 'BHP')
                if gas and w.kind == 'producer':
                    modes += ('GRAT',)
                if c.mode not in modes:
                    raise ValueError(f'{w.name}: control incompatible with well kind')
                if not pmin <= c.pressure_bar <= pmax:
                    raise ValueError(f'{w.name}: pressure limit/target outside PVDO table')
        object.__setattr__(self, 'wells', wells)
        object.__setattr__(self, 'schedule', schedule)

    @property
    def report_days(self) -> tuple[float, ...]:
        return tuple(s.end_day for s in self.schedule)


def _fmt(x: float) -> str:
    return format(x, '.15g')


def _array_keyword(keyword: str, values: np.ndarray) -> str:
    """Eclipse i-fastest values, compact uniform arrays and bounded lines."""
    a = np.asarray(values).ravel(order='F')
    if np.all(a == a[0]):
        return f'{keyword}\n {len(a)}*{_fmt(a[0])} /\n'
    tokens = [_fmt(x) for x in a]
    return keyword + '\n' + '\n'.join(' ' + ' '.join(tokens[i:i + 6]) for i in range(0, len(tokens), 6)) + ' /\n'


def _table_keyword(keyword: str, rows: Sequence[Sequence[float]]) -> str:
    return keyword + '\n' + '\n'.join(' ' + ' '.join(map(_fmt, row)) for row in rows) + ' /\n'


def reservoir_deck(case: OpmReservoirCase) -> str:
    """Generate self-contained Eclipse deck; schedules retain native Flow control semantics."""
    c, g, f = case, case.grid, case.fluid
    nx, ny, nz = g.shape
    gas = isinstance(f, OpmImmiscibleGasFluid)
    phases = 'OIL\nWATER\nGAS\n' if gas else 'OIL\nWATER\n'
    nt = max(50, len(f.swof), len(f.sgof) if gas else 0)
    npvt = max(50, len(f.pvdo), len(f.pvdg) if gas else 0)
    out = [f"RUNSPEC\nTITLE\n PINNEAPPLE CONFIGURABLE CARTESIAN OIL WATER\nDIMENS\n {nx} {ny} {nz} /\n"
           f"{phases}METRIC\nSTART\n 1 JAN 2000 /\n"
           f"TABDIMS\n 1 1 {nt} {npvt} /\n"
           f"WELLDIMS\n {len(c.wells)} {max(len(w.completions) for w in c.wells)} 2 {len(c.wells)} /\nUNIFOUT\nGRID\n"]
    for axis, name in enumerate(('DX', 'DY', 'DZ')):
        widths = np.asarray((g.dx_m, g.dy_m, g.dz_m)[axis])
        shape = [1, 1, 1]
        shape[axis] = len(widths)
        out.append(_array_keyword(name, np.broadcast_to(widths.reshape(shape), g.shape)))
    out.append(_array_keyword('TOPS', np.full((nx, ny), g.top_depth_m)))
    for name, a in (('PORO', c.porosity), ('PERMX', c.permx_md), ('PERMY', c.permy_md), ('PERMZ', c.permz_md)):
        out.append(_array_keyword(name, a))
    out.append('PROPS\n')
    out.append(_table_keyword('DENSITY', ((f.oil_density_kg_m3, f.water_density_kg_m3, f.gas_density_kg_m3 if gas else 1.2),)))
    out.append(_table_keyword('PVTW', (f.pvtw,)))
    out.append(_table_keyword('PVDO', f.pvdo))
    if gas:
        out.append(_table_keyword('PVDG', f.pvdg))
        out.append(_table_keyword('SGOF', f.sgof))
    out.append(_table_keyword('ROCK', ((f.rock_reference_bar, f.rock_compressibility_per_bar),)))
    out.append(_table_keyword('SWOF', f.swof))
    out.append('SOLUTION\n')
    out.append(_array_keyword('PRESSURE', c.initial_pressure_bar))
    out.append(_array_keyword('SWAT', c.initial_water))
    if gas:
        out.append(_array_keyword('SGAS', c.initial_gas))
    gas_summary = 'FGPR\nFGIR\nFGPT\nFGIT\nWGPR\n /\nWGIR\n /\nWGPT\n /\nWGIT\n /\n' if gas else ''
    out.append('SUMMARY\nFOPR\nFWPR\nFWIR\nFOPT\nFWPT\nFWIT\n' + gas_summary
               + 'FPR\nWBHP\n /\nWOPR\n /\nWWPR\n /\nWWIR\n /\nWOPT\n /\nWWPT\n /\nWWIT\n /\n'
               'SCHEDULE\nRPTRST\n BASIC=2 /\n'
               "GRUPTREE\n 'RES' 'FIELD' /\n/\nWELSPECS\n")
    for w in c.wells:
        i, j, _ = w.completions[0]
        phase = w.injection_phase.upper() if w.kind == 'injector' else 'OIL'
        out.append(f" '{w.name}' 'RES' {i+1} {j+1} 1* '{phase}' /\n")
    out.append('/\nCOMPDAT\n')
    for w in c.wells:
        for i, j, k in w.completions:
            out.append(f" '{w.name}' {i+1} {j+1} {k+1} {k+1} 'OPEN' 1* 1* {_fmt(w.diameter_m)} /\n")
    out.append('/\n')
    prev = 0.
    for interval in c.schedule:
        for kind, keyword in (('injector', 'WCONINJE'), ('producer', 'WCONPROD')):
            ws = [w for w in c.wells if w.kind == kind]
            if not ws:
                continue
            out.append(keyword + '\n')
            for w in ws:
                u = interval.controls[w.name]
                if kind == 'injector':
                    rate = _fmt(u.target) if u.mode == 'RATE' else '1*'
                    out.append(f" '{w.name}' '{w.injection_phase.upper()}' '{u.status}' '{u.mode}' {rate} 1* {_fmt(u.pressure_bar)} /\n")
                else:
                    rates = ['1*'] * 5  # ORAT, WRAT, GRAT, LRAT, RESV
                    if u.mode != 'BHP':
                        rates[{'ORAT': 0, 'WRAT': 1, 'GRAT': 2, 'LRAT': 3}[u.mode]] = _fmt(u.target)
                    out.append(f" '{w.name}' '{u.status}' '{u.mode}' {' '.join(rates)} {_fmt(u.pressure_bar)} /\n")
            out.append('/\n')
        out.append(f'TSTEP\n {_fmt(interval.end_day - prev)} /\n')
        prev = interval.end_day
    out.append('END\n')
    return ''.join(out)


@dataclass(frozen=True)
class OpmNumerics:
    """Whitelisted Flow numerical controls (compatible with verified 2024.10).

    None means defer to the installed version's default. Never ignore a
    convergence failure; a solver that rejects an option fails the run.
    """

    adaptive_time_stepping: bool = True
    linear_solver: Literal['cprw', 'ilu0', 'dilu'] | None = None
    max_newton_iterations: int | None = None
    linear_max_iterations: int | None = None
    tolerance_mb: float | None = None
    tolerance_cnv: float | None = None

    def __post_init__(self) -> None:
        if type(self.adaptive_time_stepping) is not bool:
            raise ValueError('adaptive_time_stepping must be bool')
        if self.linear_solver not in (None, 'cprw', 'ilu0', 'dilu'):
            raise ValueError('unsupported linear solver choice')
        for name in ('max_newton_iterations', 'linear_max_iterations'):
            v = getattr(self, name)
            if v is not None and (type(v) is not int or not 2 <= v <= 10000):
                raise ValueError(f'{name} must be integer in [2,10000]')
        for name in ('tolerance_mb', 'tolerance_cnv'):
            v = getattr(self, name)
            if v is not None:
                v = _number(v, name)
                if v >= 1.:
                    raise ValueError(f'{name} must be less than 1')
                object.__setattr__(self, name, v)

    def arguments(self) -> tuple[str, ...]:
        args = [f'--enable-adaptive-time-stepping={str(self.adaptive_time_stepping).lower()}',
                '--linear-solver-ignore-convergence-failure=false']
        for name, key in (('linear_solver', 'linear-solver'), ('max_newton_iterations', 'newton-max-iterations'),
                          ('linear_max_iterations', 'linear-solver-max-iter'), ('tolerance_mb', 'tolerance-mb'),
                          ('tolerance_cnv', 'tolerance-cnv')):
            v = getattr(self, name)
            if v is not None:
                args.append(f'--{key}={v}')
        return tuple(args)


@dataclass(frozen=True)
class OpmNativeRun:
    workdir: Path
    version: str
    hashes: Mapping[str, str]
    arguments: tuple[str, ...]

    @property
    def restart(self) -> Path:
        if 'RESERVOIR.UNRST' not in self.hashes:
            raise FileNotFoundError('no unified restart for this native deck')
        return self.workdir / 'RESERVOIR.UNRST'


def _hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run_opm_deck(deck: str, workdir: str | Path, *, trusted: bool = False,
                 executable: str = 'flow', timeout_s: float = 300., threads: int = 1,
                 require_restart: bool = True, numerics: OpmNumerics | None = None) -> OpmNativeRun:
    """Run a trusted, self-contained native deck, preserving native artifacts.

    Not an untrusted-deck sandbox. External-file and Python-action keywords
    are refused; users must supply a trusted, independently reviewed deck and
    runtime. No INCLUDE tree, restart-from-external-state, shell or arbitrary
    CLI arguments. Arbitrary geometries/phases remain *native artifacts* until
    an explicit matching field contract is available.
    """
    if type(require_restart) is not bool:
        raise ValueError('require_restart must be bool')
    if trusted is not True:
        raise ValueError('native deck execution requires trusted=True')
    if not isinstance(deck, str) or not deck.strip() or len(deck) > 50_000_000:
        raise ValueError('provide a nonempty self-contained deck (max 50M characters)')
    # Conservative refusal also catches keywords quoted or used as titles.
    # This is NOT a complete Eclipse parser or isolation boundary.
    tokens = re.findall(r'\b[A-Za-z][A-Za-z0-9_]*\b', deck.upper())
    blocked = {'INCLUDE', 'PYACTION', 'PYINPUT', 'RESTART', 'IMPORT', 'LOAD', 'PATHS', 'EXTERNAL'}
    if blocked.intersection(tokens):
        raise ValueError('external files, Python actions and restart inputs are unsupported in native deck runner')
    data = deck.encode('ascii')
    if type(threads) is not int or not 1 <= threads <= 256:
        raise ValueError('threads must be an integer in [1,256]')
    timeout = _number(timeout_s, 'timeout_s')
    if numerics is None:
        numerics = OpmNumerics()
    if not isinstance(numerics, OpmNumerics):
        raise ValueError('numerics requires OpmNumerics')
    args = (f'--threads-per-process={threads}', *numerics.arguments())
    binary = shutil.which(executable)
    if binary is None:
        raise FileNotFoundError('OPM Flow executable not found; install OPM Flow and provide its path')
    binary = str(Path(binary).resolve())
    work = Path(workdir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError('OPM workdir must be empty to avoid stale results')
    version = subprocess.run([binary, '--version'], capture_output=True, text=True, check=True, timeout=30)
    match = re.search(r'^flow\s+.+$', version.stdout + '\n' + version.stderr, re.M | re.I)
    if match is None:
        raise RuntimeError('could not identify OPM Flow version')
    version_text = match.group(0).strip()
    path = work / 'RESERVOIR.DATA'
    path.write_bytes(data)
    deck_hash = _hash(path)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    with (work / 'flow.log').open('w') as log:
        subprocess.run([binary, path.name, '--output-dir=' + str(work), *args], cwd=work,
                       stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=True, env=env)
    if 'end of simulation' not in (work / 'flow.log').read_text(errors='replace').lower():
        raise RuntimeError('OPM Flow did not report completion; see flow.log')
    if _hash(path) != deck_hash:
        raise RuntimeError('input deck changed during run')
    if require_restart and not (work / 'RESERVOIR.UNRST').is_file():
        raise FileNotFoundError('native deck did not produce required unified restart')
    if not any((work / ('RESERVOIR.' + ext)).is_file() for ext in ('UNRST', 'UNSMRY', 'RSM')):
        raise RuntimeError('native deck produced no recognized result artifact')
    hashes = {p.name: _hash(p) for p in sorted(work.iterdir()) if p.is_file() and not p.is_symlink()}
    return OpmNativeRun(work, version_text, MappingProxyType(hashes), args)


@dataclass(frozen=True)
class OpmSummaryColumn:
    keyword: str
    name: str
    number: int
    unit: str


@dataclass(frozen=True)
class OpmSummary:
    """Native summary vectors, with explicit units (not silently converted)."""

    columns: tuple[OpmSummaryColumn, ...]
    values: np.ndarray  # shape (native summary mini-step, column)

    def series(self, keyword: str, name: str = '', number: int = 0) -> tuple[np.ndarray, str]:
        hits = [i for i, c in enumerate(self.columns) if (c.keyword, c.name, c.number) == (keyword, name, number)]
        if len(hits) != 1:
            raise KeyError(f'summary column must identify exactly one vector: {keyword}, {name}, {number}')
        i = hits[0]
        return self.values[:, i], self.columns[i].unit

    @property
    def time_s(self) -> np.ndarray:
        values, unit = self.series('TIME')
        if unit != 'DAYS':
            raise ValueError(f'only DAYS summary time conversion supported, got {unit}')
        return values * 86400.


def _summary_keywords(path: Path, keep: set[str]):
    """Read only selected native ECL summary keywords using strict record framing."""
    with path.open('rb') as stream:
        while (header := _record(stream)) is not None:
            if len(header) != 16:
                raise ValueError('invalid Eclipse summary keyword header')
            key = header[:8].decode('ascii').strip()
            n, = struct.unpack('>i', header[8:12])
            typ = header[12:].decode('ascii')
            width = {'INTE': 4, 'REAL': 4, 'DOUB': 8, 'LOGI': 4, 'CHAR': 8, 'MESS': 0}.get(typ)
            if width is None and typ.startswith('C0') and typ[1:].isdigit():
                width = int(typ[1:])
            if width is None or n < 0 or n > 50_000_000 or (width == 0 and n):
                raise ValueError('invalid Eclipse summary keyword size or type')
            if key in keep and n > 200_000:
                raise ValueError('summary vector exceeds supported size')
            remaining, chunks = n * width, []
            while remaining:
                data = _record(stream)
                if not data or len(data) > remaining or len(data) % width:
                    raise ValueError('invalid Eclipse summary keyword data')
                remaining -= len(data)
                if key in keep:
                    chunks.append(data)
            if key in keep:
                data = b''.join(chunks)
                if typ == 'CHAR' or typ.startswith('C0'):
                    a = tuple(data[i:i + width].decode('ascii').strip() for i in range(0, len(data), width))
                elif typ in ('REAL', 'DOUB', 'INTE'):
                    a = np.frombuffer(data, dtype={'REAL': '>f4', 'DOUB': '>f8', 'INTE': '>i4'}[typ])
                else:
                    raise ValueError(f'unsupported summary payload type: {typ}')
                yield key, typ, a


def read_opm_summary(native: OpmNativeRun) -> OpmSummary:
    """Read native unified SMSPEC/UNSMRY, preserving column names/numbers/units.

    This adapter covers unified binary summary files and explicit finite vectors,
    not arbitrary formatted or separate summary files. Native results remain
    available on disk if unsupported summary types cannot be decoded.
    """
    for name in ('RESERVOIR.SMSPEC', 'RESERVOIR.UNSMRY'):
        path = native.workdir / name
        if name not in native.hashes or _hash(path) != native.hashes[name]:
            raise ValueError(f'missing or changed native summary artifact: {name}')
    required = {'KEYWORDS', 'WGNAMES', 'UNITS', 'NUMS'}
    spec = {}
    for key, typ, values in _summary_keywords(native.workdir / 'RESERVOIR.SMSPEC', required):
        if ((key == 'NUMS' and typ != 'INTE')
                or (key != 'NUMS' and not (typ == 'CHAR' or typ.startswith('C0')))
                or key in spec):
            raise ValueError('invalid or duplicate summary column metadata')
        spec[key] = values
    if set(spec) != required or len({len(v) for v in spec.values()}) != 1 or not len(spec['KEYWORDS']):
        raise ValueError('incomplete or inconsistent summary column metadata')
    columns = tuple(OpmSummaryColumn(k, '' if name == ':+:+:+:+' else name, int(n), u)
                    for k, name, n, u in zip(spec['KEYWORDS'], spec['WGNAMES'], spec['NUMS'], spec['UNITS'], strict=True))
    rows = []
    for _key, typ, row in _summary_keywords(native.workdir / 'RESERVOIR.UNSMRY', {'PARAMS'}):
        if typ not in ('REAL', 'DOUB') or len(row) != len(columns) or not np.isfinite(row).all():
            raise ValueError('invalid summary values or column count')
        rows.append(row.astype(float))
    if not rows:
        raise ValueError('no native summary values')
    return OpmSummary(columns, np.stack(rows))


@dataclass(frozen=True)
class OpmReservoirFields:
    time_s: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    depth_m: np.ndarray
    pressure_pa: np.ndarray
    water_saturation: np.ndarray
    oil_saturation: np.ndarray
    native: OpmNativeRun
    summary: OpmSummary
    gas_saturation: np.ndarray | None = None
    requested_time_s: np.ndarray | None = None  # schedule only, no synthetic initial report


def _validate_summary_time_coverage(summary_days: np.ndarray, restart_days: np.ndarray) -> None:
    """Compare native summary TIME vectors to actual restart dates, not requested dates.

    OPM writes REAL (single precision) summary TIME or may use DOUB; accept
    only its rounding precision, measured against each DOUBHEAD timestamp.
    An optional time-zero restart need not appear in the summary.
    """
    times = np.asarray(summary_days, dtype=float)
    reports = np.asarray(restart_days, dtype=float)
    reports = reports[reports > 0.]
    if (times.ndim != 1 or not len(times) or not len(reports) or not np.isfinite(times).all()
            or times[0] < 0. or np.any(np.diff(times) <= 0.)):
        raise ValueError("summary time coverage is inconsistent with native report days")
    ulp = np.abs(np.spacing(reports.astype(np.float32))).astype(float)
    tolerance = np.maximum(1e-10, .51 * ulp)
    if (not np.isfinite(tolerance).all()
            or abs(times[-1] - reports[-1]) > tolerance[-1]
            or any(not np.any(np.abs(times - d) <= tol)
                   for d, tol in zip(reports, tolerance, strict=True))):
        raise ValueError("summary time coverage is inconsistent with native report days")


def run_opm_reservoir(case: OpmReservoirCase, workdir: str | Path, *, executable: str = 'flow',
                      timeout_s: float = 300., threads: int = 1,
                      numerics: OpmNumerics | None = None) -> OpmReservoirFields:
    """Execute the generated case and strictly extract named SI cell fields."""
    native = run_opm_deck(reservoir_deck(case), workdir, trusted=True, executable=executable,
                          timeout_s=timeout_s, threads=threads, numerics=numerics)
    shape = case.grid.shape
    gas = isinstance(case.fluid, OpmImmiscibleGasFluid)
    records = []
    for key, arr in _restart_keywords(native.restart, gas=gas):
        if key == 'SEQNUM':
            records.append({})
        if not records or key in records[-1]:
            raise ValueError('invalid unified restart sequence or local grid')
        records[-1][key] = arr
    required = {'SEQNUM', 'INTEHEAD', 'DOUBHEAD', 'PRESSURE', 'SWAT'}
    if gas:
        required.add('SGAS')
    pressures, waters, gases, days, steps = [], [], [], [], []
    for record in records:
        if set(record) != required:
            raise ValueError('incomplete restart fields')
        h, d = record['INTEHEAD'], record['DOUBHEAD']
        n = math.prod(shape)
        if (len(h) <= 14 or not len(d) or len(record['SEQNUM']) != 1 or h[2] != 1 or h[14] != (7 if gas else 3)
                or tuple(h[8:11]) != shape or h[11] != n):
            raise ValueError('restart not fully-active METRIC grid of declared phase count and shape')
        p, s = record['PRESSURE'], record['SWAT']
        if (len(p) != n or len(s) != n or not np.isfinite(p).all() or not np.isfinite(s).all()
                or np.any(p <= 0.) or np.any(s < -1e-6) or np.any(s > 1 + 1e-6)):
            raise ValueError('invalid pressure or saturation fields')
        if gas:
            sg = record['SGAS']
            if (len(sg) != n or not np.isfinite(sg).all() or np.any(sg < -1e-6)
                    or np.any(sg > 1 + 1e-6) or np.any(s + sg > 1 + 1e-6)):
                raise ValueError('invalid gas or total saturation')
            gases.append(sg.astype(float).reshape(shape, order='F'))
        pressures.append(p.astype(float).reshape(shape, order='F') * 1e5)
        waters.append(s.astype(float).reshape(shape, order='F'))
        days.append(float(d[0]))
        steps.append(int(record['SEQNUM'][0]))
    actual_s = _validate_report_times(days, case.report_days, steps)
    x, y, z = case.grid.centers
    p, s = np.stack(pressures), np.stack(waters)
    sg = np.stack(gases) if gas else None
    oil = 1. - s if sg is None else 1. - s - sg
    summary = read_opm_summary(native)
    _validate_summary_time_coverage(summary.time_s / 86400., np.asarray(days))
    return OpmReservoirFields(actual_s, x, y, z, p, s, oil, native, summary, sg,
                              np.asarray(case.report_days) * 86400.)
