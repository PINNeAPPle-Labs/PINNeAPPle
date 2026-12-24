"""OpenFOAM case handling: staging, running, post-processing and families of cases.

The one import surface for a case -- :func:`~.case_root.is_case` and its extractors, :mod:`.case_builder` staging,
:mod:`.runner` runs, :func:`~.field_reader.field_statistics` post-processing, :func:`~.family.generate_case_family`
families, :mod:`.campaign` parameter campaigns, and the sampling / export helpers.
"""
from .box_cases import (
                        BoundaryValue,
                        BoxMesh,
                        BoxNumerics,
                        HeatBox,
                        LaminarFlowBox,
                        run_openfoam_box,
                        write_openfoam_box,
)
from .campaign import Campaign, CampaignRun, GitPublisher, area_patch, parse_solver_log, set_entry
from .case_builder import OpenFOAMCaseTemplate, stage_case_for_scenario
from .case_root import extract_case, find_case_root, is_case
from .concentric_cht import ConcentricCHTResult, run_concentric_cht
from .export_bundle import export_bundle
from .family import CaseDesign, CaseFamily, DesignParameter, TemplateError, generate_case_family
from .field_reader import (
                        FieldStatistics,
                        available_times,
                        field_statistics,
                        latest_time,
                        openfoam_case_to_upd,
)
from .multi_region import (
                        MultiRegionCHTConfig,
                        MultiRegionCHTResult,
                        RegionRequest,
                        ScalarPatchRequest,
                        ScalarPatchSeries,
                        run_native_cht,
)
from .native_case import (
                        STOCK_APPLICATIONS,
                        NativeField,
                        NativeOpenFOAMConfig,
                        NativeOpenFOAMResult,
                        run_native_openfoam,
)
from .runner import OpenFOAMRunConfig, run_openfoam_case
from .sampling import read_sampled_scalar_field, run_sampling, write_sample_dict_cloud
from .splash_packer import pack_splash_archive, read_splash_manifest, verify_splash_archive

__all__ = [
    "ConcentricCHTResult", "MultiRegionCHTConfig", "MultiRegionCHTResult", "RegionRequest",
    "ScalarPatchRequest", "ScalarPatchSeries", "run_concentric_cht", "run_native_cht",
    "BoundaryValue", "BoxMesh", "BoxNumerics", "HeatBox", "LaminarFlowBox",
    "NativeField", "NativeOpenFOAMConfig", "NativeOpenFOAMResult", "STOCK_APPLICATIONS",
    "run_native_openfoam", "run_openfoam_box", "write_openfoam_box",
    "Campaign", "CampaignRun", "CaseDesign", "CaseFamily", "DesignParameter", "FieldStatistics",
    "GitPublisher", "OpenFOAMCaseTemplate", "OpenFOAMRunConfig", "TemplateError",
    "area_patch", "available_times", "export_bundle", "extract_case", "field_statistics",
    "find_case_root", "generate_case_family", "is_case", "latest_time", "openfoam_case_to_upd",
    "pack_splash_archive", "parse_solver_log", "read_sampled_scalar_field", "read_splash_manifest",
    "run_openfoam_case", "run_sampling", "set_entry", "stage_case_for_scenario",
    "verify_splash_archive", "write_sample_dict_cloud",
]
