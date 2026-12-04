"""Field statistics of an OpenFOAM case, against the analytic solution of a laminar channel.

The reference case is plane Poiseuille flow between two plates a distance ``h`` apart, driven by a pressure
drop over a length ``L``::

    dp/dx = -12 mu U / h**2      ->      Delta p = 12 mu U L / h**2

with ``U`` the mean velocity across the channel and ``u(y) = 4 U_max (y/h) (1 - y/h)``, ``U_max = 3/2 U``.
The case is written by hand on a 4 x 4 uniform grid whose cells are listed column by column, as OpenFOAM
numbers them, so both the values and the statistics they must give are known without a solver: the pressure
over the four cell columns, and the *cell-average* velocity of the four rows, whose arithmetic mean is exactly
``U`` because the average of a parabola over uniform cells is the overall average.

Two discretisation facts are asserted rather than glossed over. A linear pressure sampled at cell *centres*
spans ``(1 - 1/NX)`` of the drop, because the first centre sits half a cell in; extrapolating half a cell at
each end gives back ``Delta p = 12 mu U L / h**2``. And the cell-average velocity, not the centre value, is
what makes the mean of the profile exactly ``U`` (the centre values average to 0.1031 m/s on this grid).
"""
import math
import struct

import pytest

from pinneapple_simulation.external_solvers.openfoam.field_reader import (
    FieldStatistics,
    available_times,
    field_statistics,
    latest_time,
)

MU = 1e-3                 # Pa s: dynamic viscosity of the fluid
U_MEAN = 0.1              # m/s: mean velocity across the channel
H = 0.02                  # m: distance between the plates
L = 0.1                   # m: length the pressure drop is taken over
DP = 12 * MU * U_MEAN * L / H**2      # Pa: 12 mu U L / h**2 = 0.3 Pa
U_MAX = 1.5 * U_MEAN                  # m/s: the parabola's peak, 3/2 of the mean
NX = NY = 4                           # cells along the channel and across it

_CONTROL_DICT = """\
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      controlDict;
}

application     icoFoam;
"""


def _header(name, klass, dimensions, *, fmt="ascii", location="0.5"):
    return (
        "/*--------------------------------*- C++ -*----------------------------------*\\\n"
        "FoamFile\n"
        "{\n"
        "    version     2.0;\n"
        f"    format      {fmt};\n"
        f"    class       {klass};\n"
        f'    location    "{location}";\n'
        f"    object      {name};\n"
        "}\n"
        "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n"
        "\n"
        f"dimensions      {dimensions};\n"
        "\n"
    )


_PATCHES = """\
boundaryField
{
    inlet
    {
        type            fixedValue;
    }
    outlet
    {
        type            zeroGradient;
    }
    walls
    {
        type            noSlip;
    }
}
"""


def _ascii_field(name, klass, dimensions, values, *, location="0.5"):
    """A nonuniform list field as OpenFOAM writes it in ASCII: count, then one value per line."""
    if isinstance(values[0], (list, tuple)):
        body = "".join("(" + " ".join(repr(float(v)) for v in vec) + ")\n" for vec in values)
        kind = "vector"
    else:
        body = "".join(repr(float(v)) + "\n" for v in values)
        kind = "scalar"
    return (_header(name, klass, dimensions, location=location)
            + f"internalField   nonuniform List<{kind}> \n{len(values)}\n(\n" + body + ")\n;\n\n" + _PATCHES)


def _binary_field(name, klass, dimensions, values, *, n_components=1, location="0.5"):
    """The same list in OpenFOAM's binary layout: ``<count>\\n(<raw little-endian doubles>)``."""
    flat = [float(v) for vec in values for v in vec] if n_components > 1 else [float(v) for v in values]
    payload = b"".join(struct.pack("<d", v) for v in flat)
    kind = "vector" if n_components > 1 else "scalar"
    head = _header(name, klass, dimensions, fmt="binary", location=location)
    return (head + f"internalField   nonuniform List<{kind}> \n{len(values)}\n(").encode() + payload \
        + b")\n;\n\n" + _PATCHES.encode()


def _channel_pressure():
    """Cell pressures of the linear profile p(x) = dp (1 - x/L): 0 at the outlet, dp at the inlet (Pa).

    Cells are numbered column by column, so the four column values repeat once per row.
    """
    column = [DP * (1.0 - (L * (j + 0.5) / NX) / L) for j in range(NX)]
    return [p for p in column for _ in range(NY)]


def _channel_velocity():
    """Cell-averaged axial velocity u(y), (u, 0, 0) in m/s, one row repeated along the channel.

    The average of ``y (h - y)`` over a uniform cell is the value at the cell centre minus
    ``a**2 / 3`` for a half-width ``a``; taking the average rather than the centre value is what makes
    the mean of the four rows come out at exactly ``U`` instead of 0.1031 m/s.
    """
    edges = [i / NY for i in range(NY + 1)]
    rows = []
    for a, b in zip(edges, edges[1:], strict=False):
        mean_eta = (b**2 - a**2) / (2 * (b - a))
        mean_eta2 = (b**3 - a**3) / (3 * (b - a))
        rows.append(4 * U_MAX * (mean_eta - mean_eta2))
    return [[u, 0.0, 0.0] for u in rows for _ in range(NX)]


@pytest.fixture()
def channel(tmp_path):
    """A channel case: p and U in ASCII at t = 0.5, the same two in binary at t = 0.1, uniform 0 at t = 0."""
    (tmp_path / "system").mkdir()
    (tmp_path / "system" / "controlDict").write_text(_CONTROL_DICT)
    (tmp_path / "constant").mkdir()
    initial = tmp_path / "0"
    initial.mkdir()
    (initial / "p").write_text(
        _header("p", "volScalarField", "[0 2 -2 0 0 0 0]", location="0")
        + "internalField   uniform 0;\n\n" + _PATCHES)
    ascii_dir = tmp_path / "0.5"
    binary_dir = tmp_path / "0.1"
    ascii_dir.mkdir()
    binary_dir.mkdir()
    pressure = _channel_pressure()
    velocity = _channel_velocity()
    (ascii_dir / "p").write_text(_ascii_field("p", "volScalarField", "[0 2 -2 0 0 0 0]", pressure))
    (ascii_dir / "U").write_text(_ascii_field("U", "volVectorField", "[0 1 -1 0 0 0 0]", velocity))
    (binary_dir / "p").write_bytes(_binary_field("p", "volScalarField", "[0 2 -2 0 0 0 0]", pressure))
    (binary_dir / "U").write_bytes(
        _binary_field("U", "volVectorField", "[0 1 -1 0 0 0 0]", velocity, n_components=3))
    return tmp_path


def test_pressure_statistics_recover_the_analytic_pressure_drop(channel):
    """max - min is the pressure drop the channel solution relates to mu, U, L and h."""
    stats = field_statistics(channel, "p")

    assert isinstance(stats, FieldStatistics)
    assert stats.kind == "scalar"
    assert stats.n_components == 1
    assert stats.n_cells == NX * NY
    assert stats.time == 0.5
    assert stats.maximum == pytest.approx(DP * (NX - 0.5) / NX)
    assert stats.minimum == pytest.approx(DP * 0.5 / NX)
    assert stats.maximum - stats.minimum == pytest.approx(DP * (NX - 1) / NX)
    # the two half-cells the cell centres do not reach hold the rest of the drop: 12 mu U L / h**2
    assert (stats.maximum - stats.minimum) * NX / (NX - 1) == pytest.approx(12 * MU * U_MEAN * L / H**2)
    assert (stats.maximum - stats.minimum) * NX / (NX - 1) == pytest.approx(0.3)
    # a linear profile over four equal columns: mean is the midpoint, std is dp * sqrt(5) / 8
    assert stats.mean == pytest.approx(DP / 2)
    assert stats.std == pytest.approx(DP * math.sqrt(5) / 8)


def test_velocity_statistics_are_those_of_the_magnitude(channel):
    """A vector field reduces through |u|: mean U, extremes 5/12 and 11/12 of the peak, std U_max / 4."""
    stats = field_statistics(channel, "U")

    assert stats.kind == "vector"
    assert stats.n_components == 3
    assert stats.n_cells == NX * NY
    assert stats.mean == pytest.approx(U_MEAN)                 # the cell averages average to 2/3 U_max
    assert stats.minimum == pytest.approx(U_MAX * 5 / 12)
    assert stats.maximum == pytest.approx(U_MAX * 11 / 12)
    assert stats.std == pytest.approx(U_MAX / 4)


def test_a_binary_field_gives_the_same_statistics_as_the_ascii_one(channel):
    """Same values, written by OpenFOAM's binary writer layout instead of ASCII: same numbers."""
    ascii_p, binary_p = field_statistics(channel, "p", time=0.5), field_statistics(channel, "p", time=0.1)
    ascii_u, binary_u = field_statistics(channel, "U", time=0.5), field_statistics(channel, "U", time=0.1)

    for a, b in ((ascii_p, binary_p), (ascii_u, binary_u)):
        assert b.n_cells == a.n_cells
        assert (b.minimum, b.maximum, b.mean, b.std) == pytest.approx((a.minimum, a.maximum, a.mean, a.std),
                                                                     abs=0.0, rel=1e-15)
    assert (binary_p.maximum - binary_p.minimum) * NX / (NX - 1) == pytest.approx(0.3)
    assert binary_u.mean == pytest.approx(U_MEAN)


def test_available_times_ascend_and_the_default_is_the_last(channel):
    assert available_times(channel) == (0.0, 0.1, 0.5)
    assert latest_time(channel) == 0.5
    assert field_statistics(channel, "p").time == 0.5
    assert field_statistics(channel, "p", time="0.1").time == 0.1
    assert field_statistics(channel, "p", time=0.1).time == 0.1


def test_a_uniform_field_needs_no_mesh_to_be_summarised(channel):
    """The initial condition of 0/ is uniform 0: one value, no spread, and no cell count to report."""
    stats = field_statistics(channel, "p", time=0.0)

    assert (stats.minimum, stats.maximum, stats.mean, stats.std) == (0.0, 0.0, 0.0, 0.0)
    assert stats.n_cells is None            # no constant/polyMesh in this case
    assert stats.time == 0.0


def test_a_uniform_vector_reduces_to_its_norm(tmp_path):
    """A uniform (3, 4, 0) field is 5 m/s everywhere, and its cell count comes from the polyMesh."""
    (tmp_path / "system").mkdir()
    (tmp_path / "system" / "controlDict").write_text(_CONTROL_DICT)
    (tmp_path / "0").mkdir()
    (tmp_path / "0" / "U").write_text(
        _header("U", "volVectorField", "[0 1 -1 0 0 0 0]", location="0")
        + "internalField   uniform (3 4 0);\n\n" + _PATCHES)
    mesh = tmp_path / "constant" / "polyMesh"
    mesh.mkdir(parents=True)
    # ASCII owner: one label per face, of which 2 * 8 = 16 belong to 9 cells (3 x 3 grid of cells)
    labels = [0] * 32
    (mesh / "owner").write_text("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class labelList;\n"
                                f"    object owner;\n}}\n{len(labels)}\n(\n" + "\n".join(map(str, labels)) + "\n)\n")

    stats = field_statistics(tmp_path, "U")

    assert stats.n_cells == 32
    assert (stats.minimum, stats.maximum, stats.mean, stats.std) == (5.0, 5.0, 5.0, 0.0)
    assert stats.time == 0.0


def test_a_missing_field_lists_the_ones_the_instant_has(channel):
    with pytest.raises(FileNotFoundError, match=r"has no field 'T' at t=0.5: it has \['U', 'p'\]"):
        field_statistics(channel, "T")


def test_a_missing_instant_lists_the_ones_the_case_has(channel):
    with pytest.raises(FileNotFoundError, match=r"no time directory 2.0; it has \[0.0, 0.1, 0.5\]"):
        field_statistics(channel, "p", time=2.0)


def test_a_case_without_results_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="has no time directory"):
        latest_time(tmp_path)
    with pytest.raises(FileNotFoundError, match="has no time directory"):
        field_statistics(tmp_path, "p")
    assert available_times(tmp_path) == ()
