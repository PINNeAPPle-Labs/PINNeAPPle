"""Optional OPM Flow reference bridge for a Cartesian dead-oil waterflood.

The generated METRIC Eclipse deck is a distinct, compressible, two-phase
oil/water model. It is not the native incompressible 1-D reservoir solver
and is not SPE10. Results are cell fields in SI at actual report times.
"""
from __future__ import annotations

import hashlib
import math
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class OpmWaterflood:
    nx: int = 8
    ny: int = 2
    nz: int = 2
    dx_m: float = 20.
    dy_m: float = 20.
    dz_m: float = 5.
    top_depth_m: float = 1000.
    porosity: float = 0.2
    permeability_md: float = 100.
    initial_pressure_bar: float = 200.
    initial_water: float = 0.2
    injection_m3_day: float = 10.
    producer_bhp_bar: float = 190.
    report_days: tuple[float, ...] = (1., 3., 7.)

    def __post_init__(self):
        dims = (self.nx, self.ny, self.nz)
        if any(type(n) is not int or n < 2 for n in dims) or math.prod(dims) > 100000:
            raise ValueError("grid requires 2+ cells on every axis and at most 100000 cells")
        positive = (self.dx_m, self.dy_m, self.dz_m, self.top_depth_m,
                    self.permeability_md, self.injection_m3_day)
        if any(not np.isfinite(v) or v <= 0 for v in positive):
            raise ValueError("geometry, permeability and injection rate must be positive and finite")
        if not (0 < self.porosity < 1 and 0 <= self.initial_water < 1):
            raise ValueError("invalid porosity or initial saturation")
        if not (50 <= self.producer_bhp_bar < self.initial_pressure_bar < 400):
            raise ValueError("pressures must lie in the deck PVT range, with producer BHP below initial pressure")
        times = tuple(self.report_days)
        if not times or len(times) > 1000 or not np.isfinite(times).all() or not (np.diff((0., *times)) > 0).all():
            raise ValueError("report_days must be finite, strictly increasing positive times")
        object.__setattr__(self, "report_days", times)

    @property
    def shape(self):
        return (self.nx, self.ny, self.nz)


def waterflood_deck(config: OpmWaterflood) -> str:
    """Generate an independent, self-contained METRIC Eclipse deck (no INCLUDE)."""
    c = config
    n = math.prod(c.shape)
    top = c.nx * c.ny
    dt = " ".join(format(x, ".15g") for x in np.diff((0., *c.report_days)))
    return f"""RUNSPEC
TITLE
 PINNEAPPLE CARTESIAN OIL WATER TEST
DIMENS
 {c.nx} {c.ny} {c.nz} /
OIL
WATER
METRIC
START
 1 JAN 2000 /
TABDIMS
 1 1 50 50 /
WELLDIMS
 2 {c.nz} 2 2 /
UNIFOUT
GRID
DX
 {n}*{c.dx_m:.15g} /
DY
 {n}*{c.dy_m:.15g} /
DZ
 {n}*{c.dz_m:.15g} /
TOPS
 {top}*{c.top_depth_m:.15g} /
PORO
 {n}*{c.porosity:.15g} /
PERMX
 {n}*{c.permeability_md:.15g} /
PERMY
 {n}*{c.permeability_md:.15g} /
PERMZ
 {n}*{c.permeability_md:.15g} /
PROPS
DENSITY
 800 1000 1.2 /
PVTW
 200 1.0 4.5E-5 1.0 0 /
PVDO
  50 1.03 5.0
 200 1.00 5.1
 400 0.97 5.2 /
ROCK
 200 1.0E-5 /
SWOF
 0.0 0.0 1.0 0
 0.2 0.04 0.64 0
 0.5 0.25 0.25 0
 0.8 0.64 0.04 0
 1.0 1.0 0.0 0 /
SOLUTION
PRESSURE
 {n}*{c.initial_pressure_bar:.15g} /
SWAT
 {n}*{c.initial_water:.15g} /
SUMMARY
FOPR
FWPR
FWIR
SCHEDULE
RPTRST
 BASIC=2 /
GRUPTREE
 'RES' 'FIELD' /
/
WELSPECS
 'INJ' 'RES' 1 1 1* 'WATER' /
 'PROD' 'RES' {c.nx} {c.ny} 1* 'OIL' /
/
COMPDAT
 'INJ' 1 1 1 {c.nz} 'OPEN' 1* 1* 0.2 /
 'PROD' {c.nx} {c.ny} 1 {c.nz} 'OPEN' 1* 1* 0.2 /
/
WCONINJE
 'INJ' 'WATER' 'OPEN' 'RATE' {c.injection_m3_day:.15g} 1* 350 /
/
WCONPROD
 'PROD' 'OPEN' 'BHP' 5* {c.producer_bhp_bar:.15g} /
/
TSTEP
 {dt} /
END
"""


@dataclass
class OpmWaterfloodResult:
    time_s: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    depth_m: np.ndarray
    pressure_pa: np.ndarray
    water_saturation: np.ndarray
    oil_saturation: np.ndarray
    provenance: dict[str, str]


def _record(stream):
    """Eclipse unformatted big-endian Fortran record framing."""
    prefix = stream.read(4)
    if not prefix:
        return None
    if len(prefix) != 4:
        raise ValueError("truncated Eclipse record")
    size, = struct.unpack(">i", prefix)
    # ECL records are small blocks; bound allocation on malformed input.
    if not 0 <= size <= 16 * 1024 * 1024:
        raise ValueError("invalid Eclipse record length")
    data = stream.read(size)
    if len(data) != size or stream.read(4) != prefix:
        raise ValueError("truncated or malformed Eclipse record")
    return data


def _restart_keywords(path: Path, *, gas: bool = False):
    keep = {"SEQNUM", "INTEHEAD", "DOUBHEAD", "PRESSURE", "SWAT"}
    if gas:
        keep.add("SGAS")
    with path.open("rb") as stream:
        while (header := _record(stream)) is not None:
            if len(header) != 16:
                raise ValueError("invalid Eclipse keyword header")
            key = header[:8].decode("ascii").strip()
            count, = struct.unpack(">i", header[8:12])
            kind = header[12:].decode("ascii")
            widths = {"INTE": 4, "REAL": 4, "DOUB": 8, "LOGI": 4, "CHAR": 8, "MESS": 0}
            width = widths.get(kind)
            if width is None and kind.startswith("C0") and kind[1:].isdigit():
                width = int(kind[1:])
            if width is None or count < 0 or count > 50_000_000 or (width == 0 and count):
                raise ValueError(f"unsupported or invalid Eclipse keyword {key}: {kind} {count}")
            remaining = count * width
            chunks = []
            while remaining:
                block = _record(stream)
                if not block or len(block) > remaining or len(block) % width:
                    raise ValueError(f"invalid Eclipse keyword data for {key}")
                remaining -= len(block)
                if key in keep:
                    chunks.append(block)
            if key in keep:
                dtype = {"INTE": ">i4", "REAL": ">f4", "DOUB": ">f8"}.get(kind)
                expected = {"SEQNUM": {"INTE"}, "INTEHEAD": {"INTE"}, "DOUBHEAD": {"DOUB"},
                            "PRESSURE": {"REAL", "DOUB"}, "SWAT": {"REAL", "DOUB"},
                            "SGAS": {"REAL", "DOUB"}}[key]
                if kind not in expected or dtype is None:
                    raise ValueError(f"unexpected Eclipse type for {key}: {kind}")
                yield key, np.frombuffer(b"".join(chunks), dtype=dtype)


def _validate_report_times(days, requested_days, steps) -> np.ndarray:
    """Validate actual report time coverage without rewriting OPM timestamps.

    Flow 2024.10 can truncate absolute elapsed report dates to whole seconds
    (including a one-second loss at a nominal integer due to TSTEP rounding).
    Accept exact timestamps or a whole-second truncation up to one second
    behind each requested date: the bound does *not* grow with report count.
    A small, capped allowance covers floating-point/decimal deck serialization
    error, not a missing time step. Missing, collapsed or reordered reports
    still fail closed. Return the original native (DOUBHEAD) seconds.
    """
    actual = np.asarray(days, dtype=float) * 86400.
    expected = np.asarray(requested_days, dtype=float) * 86400.
    if (actual.ndim != 1 or expected.ndim != 1 or not len(actual) or not len(expected)
            or not np.isfinite(actual).all() or not np.isfinite(expected).all()
            or expected[0] <= 0. or np.any(np.diff(expected) <= 0.)
            or np.any(np.diff(actual) <= 0.) or len(steps) != len(actual) or steps[0] < 0
            or any(b <= a for a, b in zip(steps, steps[1:], strict=False))):
        raise ValueError("restart does not contain all requested report days in order")

    # Optional native initial snapshot is distinct from a requested report.
    if len(actual) == len(expected) + 1 and actual[0] == 0.:
        expected = np.insert(expected, 0, 0.)
    elif actual[0] <= 0.:
        raise ValueError("restart report dates collapsed or non-positive")
    if len(actual) != len(expected):
        raise ValueError("restart does not contain all requested report days in order")

    # 15-significant-digit TSTEP formatting and floating-point summation can
    # perturb a nominal boundary. Cap this numerical allowance at 1 ms even
    # for very long schedules. Do not accept arbitrary subsecond drift.
    eps = np.clip(5e-13 * np.abs(expected), 1e-6, 1e-3)
    lag = expected - actual
    exact = np.abs(lag) <= eps
    whole_second = np.abs(actual - np.rint(actual)) <= eps
    quantized = whole_second & (lag >= -eps) & (lag <= 1. + eps)
    if not np.all(exact | quantized):
        raise ValueError("restart report dates exceed native one-second quantization bound")
    return actual


def read_waterflood_restart(path: str | Path, config: OpmWaterflood, *,
                            provenance: dict[str, str] | None = None) -> OpmWaterfloodResult:
    """Read a UNRST produced by this exact generated deck; no general deck mesh assumptions.

    The caller must establish the restart/deck correspondence (as the run
    function does using a fresh directory). Shape checks cannot establish
    geometry or physical provenance of an arbitrary third-party file.
    METRIC pressure (bar) and elapsed days are converted to Pa and seconds.
    Eclipse cell ordering is i-fastest, hence reshape with order='F'.
    """
    c = config
    n = math.prod(c.shape)
    records = []
    for key, value in _restart_keywords(Path(path)):
        if key == "SEQNUM":
            records.append({})
        if not records:
            raise ValueError("unified restart missing SEQNUM")
        if key in records[-1]:
            raise ValueError(f"duplicate restart keyword {key} (local grids unsupported)")
        records[-1][key] = value

    required = {"SEQNUM", "INTEHEAD", "DOUBHEAD", "PRESSURE", "SWAT"}
    pressure, water, times, steps = [], [], [], []
    for record in records:
        if set(record) != required:
            raise ValueError(f"incomplete restart fields: {required - set(record)}")
        ints, doubles = record["INTEHEAD"], record["DOUBHEAD"]
        if len(ints) <= 14 or len(doubles) < 1 or len(record["SEQNUM"]) != 1:
            raise ValueError("incomplete restart headers")
        if ints[2] != 1 or ints[14] != 3 or tuple(ints[8:11]) != c.shape or ints[11] != n:
            raise ValueError("restart must be METRIC, oil/water and fully active on the specified grid")
        p, s = record["PRESSURE"], record["SWAT"]
        if len(p) != n or len(s) != n or not np.isfinite(p).all() or not np.isfinite(s).all():
            raise ValueError("invalid restart cell fields")
        if np.any(p <= 0.) or np.any(s < -1e-6) or np.any(s > 1. + 1e-6):
            raise ValueError("non-positive pressure or invalid water saturation")
        pressure.append(p.astype(float).reshape(c.shape, order="F") * 1e5)
        water.append(s.astype(float).reshape(c.shape, order="F"))
        times.append(float(doubles[0]))
        steps.append(int(record["SEQNUM"][0]))
    # OPM can write initial state as report zero, but do not invent that state.
    actual_s = _validate_report_times(times, c.report_days, steps)
    p, s = np.stack(pressure), np.stack(water)
    return OpmWaterfloodResult(actual_s,
                              (np.arange(c.nx) + .5) * c.dx_m,
                              (np.arange(c.ny) + .5) * c.dy_m,
                              c.top_depth_m + (np.arange(c.nz) + .5) * c.dz_m,
                              p, s, 1. - s, dict(provenance or {}))


def run_opm_waterflood(config: OpmWaterflood, workdir: str | Path, *,
                       executable: str = "flow", timeout_s: float = 300.) -> OpmWaterfloodResult:
    """Run installed OPM Flow, not a mock or fallback, into a fresh directory.

    A missing executable, nonzero exit, timeout, absent restart or invalid
    restart fields/time coverage fails closed. This is solver output, not
    independent verification of discretisation or reservoir suitability.
    """
    binary = shutil.which(executable)
    if binary is None:
        raise FileNotFoundError("OPM Flow executable not found; install OPM Flow and provide its path")
    binary = str(Path(binary).resolve())
    if not np.isfinite(timeout_s) or timeout_s <= 0.:
        raise ValueError("timeout_s must be positive and finite")
    work = Path(workdir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("OPM workdir must be empty to avoid using stale results")
    version = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=30., check=True)
    version_text = (version.stdout + version.stderr).strip()
    if not version_text or "flow" not in version_text.lower():
        raise RuntimeError("could not identify OPM Flow version")
    deck = work / "WATERFLOOD.DATA"
    deck.write_text(waterflood_deck(config), encoding="ascii")
    digest = hashlib.sha256(deck.read_bytes()).hexdigest()
    with (work / "flow.log").open("w") as log:
        subprocess.run([binary, deck.name, "--output-dir=" + str(work)], cwd=work,
                       stdout=log, stderr=subprocess.STDOUT, timeout=timeout_s, check=True)
    if "end of simulation" not in (work / "flow.log").read_text(errors="replace").lower():
        raise RuntimeError("OPM Flow did not report completion; see flow.log")
    restart = work / "WATERFLOOD.UNRST"
    if hashlib.sha256(deck.read_bytes()).hexdigest() != digest:
        raise RuntimeError("input deck changed during run")
    provenance = {"backend": "OPM Flow", "version": version_text,
                  "deck_sha256": digest, "restart_sha256": hashlib.sha256(restart.read_bytes()).hexdigest(),
                  "log_sha256": hashlib.sha256((work / "flow.log").read_bytes()).hexdigest(),
                  "physics": "synthetic Cartesian METRIC oil/water dead-oil, no gas"}
    return read_waterflood_restart(restart, config, provenance=provenance)
