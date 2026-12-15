try:
    from .geom_adapter import (
        GeometryInput,
        GeometryLoadOptions,
        attach_geometry,
        load_geometry_asset,
        stl_to_upd,
    )
except Exception:
    pass

try:
    from .upd_adapter import (
        UPDInput,
        attach_upd_state,
        load_upd_item,
        upd_to_physical_sample,
    )
except Exception:
    pass

from .pinn_batch_builders import (
    PINNBatch,
    build_from_bundle,
    build_from_real_data,
    build_from_solver,
)
from .splash_archive_adapter import (
    FieldSnapshot,
    SplashCase,
    SplashMesh,
    load_dense_volumes,
    load_mesh,
    load_mesh_cache,
    open_case,
    save_mesh_cache,
)

try:
    from .well_adapter import (
        Channel,
        WellVolumes,
        channel_names,
        discover_well_files,
        load_well_volumes,
        persistence_baseline,
        well_file_url,
    )
except Exception:
    pass

__all__ = [
    "GeometryInput",
    "GeometryLoadOptions",
    "load_geometry_asset",
    "attach_geometry",
    "stl_to_upd",
    "UPDInput",
    "load_upd_item",
    "upd_to_physical_sample",
    "attach_upd_state",
    "PINNBatch",
    "build_from_bundle",
    "build_from_solver",
    "build_from_real_data",
    "SplashMesh",
    "FieldSnapshot",
    "SplashCase",
    "open_case",
    "load_mesh",
    "save_mesh_cache",
    "load_mesh_cache",
    "load_dense_volumes",
    # The Well: same frames/times format, from a scenario file on disk or over HTTP
    "Channel",
    "WellVolumes",
    "channel_names",
    "load_well_volumes",
    "well_file_url",
    "discover_well_files",
    "persistence_baseline",
]
