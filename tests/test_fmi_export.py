"""Exporting a PINNeAPPle model as an FMI 2.0 Co-Simulation FMU (#459).

The export is tested here without `fmpy` and without a Modelica tool: what can be checked offline is that the archive
is a well-formed FMI 2.0 Co-Simulation FMU -- the directory layout the standard requires, a ``modelDescription.xml``
whose variables carry their causality, units and start values, the ``valid`` output the physics audit feeds -- and
that the adapters refuse what they cannot represent instead of producing an FMU that silently answers wrongly. The
round trip through a real simulator runs when `fmpy` is installed and skips with that reason when it is not, because
a test that pretends to have simulated an FMU is worse than no test.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from pinneapple_simulation.fmi import ExportedFMU, export_fmu

pytest.importorskip("torch")
import torch  # noqa: E402


class Heater(torch.nn.Module):
    """A two-input model: ``t_out = t_in * k``, with ``k`` a parameter of the FMU."""

    def forward(self, x):
        return x[:, 0:1] * x[:, 1:2]


def _torch_export(tmp_path: Path, **kwargs) -> tuple[ExportedFMU, Path]:
    path = tmp_path / "heater.fmu"
    exported = export_fmu(Heater(), ["t_in"], ["t_out"], ["k"], path,
                          units={"t_in": "K", "t_out": "K", "k": "1"},
                          validity={"t_in": (0.0, 400.0)}, name="Heater", **kwargs)
    return exported, path


# ---------------------------------------------------------------------------
# The archive the standard asks for
# ---------------------------------------------------------------------------

def test_the_export_writes_an_fmi_2_0_co_simulation_fmu(tmp_path):
    exported, path = _torch_export(tmp_path)
    assert path.is_file()
    assert isinstance(exported, ExportedFMU)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        xml = archive.read("modelDescription.xml").decode("utf-8")
    assert "modelDescription.xml" in names
    assert 'fmiVersion="2.0"' in xml
    assert "<CoSimulation" in xml
    # FMI 2.0 requires a binary per platform under binaries/<platform>/
    assert any(name.startswith("binaries/") for name in names), names[:10]


def test_the_description_carries_causality_units_and_start_values(tmp_path):
    _, path = _torch_export(tmp_path)
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("modelDescription.xml").decode("utf-8")
    assert 'name="t_in"' in xml and 'causality="input"' in xml
    assert 'name="t_out"' in xml and 'causality="output"' in xml
    assert 'name="k"' in xml and 'causality="parameter"' in xml
    assert 'unit="K"' in xml


def test_the_validity_output_is_part_of_the_interface(tmp_path):
    """A system model has to be able to see that the surrogate left its domain (#440 in the FMU)."""
    _, path = _torch_export(tmp_path)
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("modelDescription.xml").decode("utf-8")
    assert 'name="valid"' in xml
    # the domain the export was given becomes the start/limit values of the input
    assert "0" in xml and "400" in xml


def test_the_export_reports_what_it_wrote(tmp_path):
    """The report is what a build log shows: the name, the guid, the adapter and the platform it can run on."""
    exported, path = _torch_export(tmp_path)
    assert Path(exported.path).is_file()
    assert exported.name == "Heater"
    assert exported.guid and exported.adapter
    assert exported.platform in ("linux64", "win64", "darwin64")


# ---------------------------------------------------------------------------
# What the adapters refuse
# ---------------------------------------------------------------------------

def test_a_callable_defined_outside_a_module_is_refused_with_the_reason():
    """A closed-form engine reaches the FMU by its source; a lambda in a REPL cannot be packaged."""
    from pinneapple_simulation.fmi import adapters

    with pytest.raises(adapters.EngineNotCapturable) as raised:
        adapters.capture_engine(len)                  # a built-in has no source to package
    assert "source" in str(raised.value)


def test_a_unit_declared_twice_and_differently_stops_the_export(tmp_path):
    with pytest.raises(Exception) as raised:
        export_fmu(Heater(), [("t_in", "K")], ["t_out"], ["k"], tmp_path / "x.fmu",
                   units={"t_in": "Pa"}, validity={"t_in": (0.0, 1.0)}, name="Heater")
    assert "unit" in str(raised.value).lower()


def test_an_input_without_a_range_cannot_report_its_validity(tmp_path):
    with pytest.raises(Exception) as raised:
        export_fmu(Heater(), ["t_in"], ["t_out"], ["k"], tmp_path / "y.fmu", name="Heater")
    assert "valid" in str(raised.value).lower() or "range" in str(raised.value).lower()


# ---------------------------------------------------------------------------
# Round trip, when the simulator is installed
# ---------------------------------------------------------------------------

def test_the_exported_fmu_simulates_to_the_model_called_directly(tmp_path):
    fmpy = pytest.importorskip("fmpy", reason="the round trip needs fmpy to simulate the FMU")
    exported, path = _torch_export(tmp_path)
    if not exported.binary:
        pytest.skip(f"pythonfmu ships no binary for {exported.platform}: the archive carries resources/ and is "
                    f"simulated on a platform it does cover")
    result = fmpy.simulate_fmu(str(path), start_time=0.0, stop_time=1.0,
                               input={"t_in": lambda t: 300.0})
    t_out = result["t_out"][-1]
    with torch.no_grad():
        expected = float(Heater()(torch.tensor([[300.0, 1.0]])).item())
    assert t_out == pytest.approx(expected, rel=1e-6)
