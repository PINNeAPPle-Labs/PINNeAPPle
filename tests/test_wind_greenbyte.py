"""The Greenbyte spec: a second farm is a naming rule, and the rule is tested here.

The two published farms come through the same vendor export, so the only thing that has
to be right per farm is how its archives and CSV members are named. These tests hold
that, with synthetic archives rather than the 300 MB downloads:

* the member pattern must not read the trailing record number as a turbine;
* a ``Status_*`` event log is a different table and must be skipped, not merged;
* a machine that is absent from the whole record must be absent from the *expected* list,
  or its permanent absence turns into a per-year data gap;
* the year comes from the archive name for both farms.

Running them needs no data: that is the point of keeping the spec separate from the
parser and the download.
"""
from __future__ import annotations

import zipfile

import pytest

pytest.importorskip("pandas")

from pinneapple_systems.wind import greenbyte, kelmarsh, penmanshiel  # noqa: E402

# -- naming -----------------------------------------------------------------

def test_penmanshiel_members_map_to_the_ids_the_dataset_uses():
    spec = penmanshiel.PENMANSHIEL
    assert spec.turbine("Turbine_Data_Penmanshiel_11_2016-06-06_-_2017-01-01_1042.csv") == "T11"
    assert spec.turbine("Turbine_Data_Penmanshiel_02_2016-06-03_-_2017-01-01_1043.csv") == "T02"


def test_kelmarsh_members_map_to_k_ids():
    spec = penmanshiel.KELMARSH
    assert spec.turbine("Turbine_Data_Kelmarsh_3_2016-01-03_-_2017-01-01_230.csv") == "K03"
    assert spec.turbine("Turbine_Data_Kelmarsh_12_2016-01-03_-_2017-01-01_230.csv") == "K12"


def test_the_record_number_at_the_end_of_a_member_is_not_read_as_a_turbine():
    """``..._2017-01-01_1042.csv`` ends in a number and it is not the machine."""
    assert penmanshiel.PENMANSHIEL.turbine("Turbine_Data_Penmanshiel_07_x_2017_1042.csv") == "T07"
    assert penmanshiel.KELMARSH.turbine("Turbine_Data_Kelmarsh_5_2017_233.csv") == "K05"


def test_the_year_comes_from_the_archive_name_for_both_farms():
    assert penmanshiel.PENMANSHIEL.year("Penmanshiel_SCADA_2016_WT01-10_3107.zip") == 2016
    assert penmanshiel.KELMARSH.year("Kelmarsh_SCADA_2017_3083.zip") == 2017
    assert penmanshiel.KELMARSH.year("Kelmarsh_WT_static.csv") is None


def test_the_expected_turbines_leave_out_the_machine_that_never_reported():
    """WT03 is absent from the whole Penmanshiel record, so it is not an expected id."""
    names = penmanshiel.PENMANSHIEL.turbines_in("Penmanshiel_SCADA_2016_WT01-10_3107.zip")
    assert names == ["T01", "T02", "T04", "T05", "T06", "T07", "T08", "T09", "T10"]
    assert "T03" not in names


def test_kelmarsh_expects_the_six_published_machines():
    assert penmanshiel.KELMARSH.turbines_in("Kelmarsh_SCADA_2017_3083.zip") == list(
        kelmarsh.KELMARSH_TURBINES)


def test_the_spec_lookup_names_what_it_knows():
    assert greenbyte.greenbyte_spec("kelmarsh") is penmanshiel.KELMARSH
    assert greenbyte.greenbyte_spec("Penmanshiel") is penmanshiel.PENMANSHIEL
    with pytest.raises(KeyError):
        greenbyte.greenbyte_spec("notafarm")


# -- reading ----------------------------------------------------------------

def _archive(tmp_path, farm: str, year: int):
    """One turbine file and one event log, in the naming of the farm asked for."""
    header = ("# Date and time,Power (kW)\n"
              "2017-01-01 00:00:00,100\n2017-01-01 00:10:00,200\n")
    if farm == "kelmarsh":
        name = tmp_path / f"Kelmarsh_SCADA_{year}_3083.zip"
        member, status = "Turbine_Data_Kelmarsh_1_2017-01-01.csv", "Status_Kelmarsh_1_2017.csv"
    else:
        name = tmp_path / f"Penmanshiel_SCADA_{year}_WT01-02_3107.zip"
        member = "Turbine_Data_Penmanshiel_01_2017-01-01.csv"
        status = "Status_Penmanshiel_01_2017.csv"
    with zipfile.ZipFile(name, "w") as zf:
        zf.writestr(member, header)
        zf.writestr(status, "# Date and time,Status\n")
    return name, member, status


def test_the_event_log_is_skipped_not_merged(tmp_path):
    """A ``Status_*`` member carries a turbine number and a different schema."""
    archive, _, status = _archive(tmp_path, "kelmarsh", 2017)
    frames, report = penmanshiel.read_archive(archive, spec=penmanshiel.KELMARSH)
    assert list(frames) == ["K01"]
    assert frames["K01"]["power_kw"].tolist() == [100.0, 200.0]
    assert report["skipped"] == [status]
    assert report["spec"] == "Kelmarsh"


def test_the_same_reader_reads_the_other_farm_unchanged(tmp_path):
    """The default path is Penmanshiel and must still work with no spec argument."""
    archive, _, status = _archive(tmp_path, "penmanshiel", 2017)
    frames, report = penmanshiel.read_archive(archive)
    assert list(frames) == ["T01"]
    assert report["skipped"] == [status]


def test_the_spec_discovers_the_archives_of_its_own_farm(tmp_path):
    _archive(tmp_path, "kelmarsh", 2017)
    (tmp_path / "Penmanshiel_SCADA_2016_WT01-02_3107.zip").write_bytes(b"not a zip")
    found = penmanshiel.discover_archives(tmp_path, spec=penmanshiel.KELMARSH)
    assert [a.year for a in found] == [2017]
    assert found[0].turbines == tuple(penmanshiel.KELMARSH.turbines_in("Kelmarsh_SCADA_2017_3083.zip"))
    # the default farm does not see the other farm's archives at all
    assert penmanshiel.discover_archives(tmp_path) == []


# -- the layout -------------------------------------------------------------

def test_kelmarsh_layout_translates_the_published_titles_to_the_scada_ids(tmp_path):
    """The CSV says ``KWF3``; the SCADA members say ``Kelmarsh 3``; both are K03."""
    path = tmp_path / kelmarsh.LAYOUT_FILE
    path.write_text(
        "Wind Farm,Title,Alternative Title,Identity,Manufacturer,Model,Rated power (kW),"
        "Hub Height (m),Rotor Diameter (m),Latitude,Longitude,Elevation (m),Country,"
        "Commercial Operations Date\n"
        "Kelmarsh,Kelmarsh 1,KWF1,SEN 93420,Senvion,MM92,2050,78.5,92,52.400604,-0.947133,"
        "145.598,UK,15/04/2016\n"
        "Kelmarsh,Kelmarsh 2,KWF2,SEN 93421,Senvion,MM92,2050,78.5,92,52.402551,-0.949527,"
        "156.577,UK,15/04/2016\n",
        encoding="utf-8")
    layout = kelmarsh.static_layout(tmp_path)
    assert layout.names == ["K01", "K02"]
    assert layout.turbines[0].rotor_diameter == 92.0
    assert layout.turbines[0].rated_power_kw == 2050.0
    # with lat/lon present the layout is projected into metres
    assert layout.turbines[0].x != 0.0 or layout.turbines[0].y != 0.0


def test_a_missing_layout_says_where_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="zenodo"):
        kelmarsh.static_layout(tmp_path)
