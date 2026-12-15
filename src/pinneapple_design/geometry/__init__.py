# pinneapple_geom/__init__.py

"""
pinneapple_geom

Geometry + mesh utilities for Pinneapple.

MVP-1 focus (trimesh + meshio):
- Load geometry files (STL/OBJ/PLY/GLTF/...)
- Load mesh files (VTK/VTU/MSH/...)
- Generate simple parametric primitives -> meshes
- Apply fast transforms (scale/translate/rotate)
- Provide surface sampling hooks for PINN collocation/BC points

Design principles:
- Keep `pinneapple_geom` independent from `pinneapple_pdb` (ETL) and `pinneapple_pinn` (loss/models)
- Expose a small stable API surface from `__init__`
"""

from . import morph
from .core.geometry import GeometryAsset, GeometrySpec
from .core.mesh import MeshData
from .core.registry import build_geometry_asset, load_geometry_asset

"""Public API for `pinneapple_geom`.

Important: this package is used in a few contexts (library use, webapp backend,
Colab notebooks). Some optional integration pieces (like the webapp batch
builder) may depend on modules that aren't installed in every environment.

So we keep imports *soft* where needed.
"""

try:
    from .builders import STLDomainBatchBuilder, STLDomainBatchConfig
except Exception:  # optional dependency chain
    STLDomainBatchBuilder = None  # type: ignore
    STLDomainBatchConfig = None  # type: ignore

__all__ = [
    # surface morphing: FFD, RBF handles, shape modes and the validity gate (#292)
    "morph",
    # 3D Collocation
    "MeshCollocator",
    "MeshCollocatorConfig",
    "CollocationBatch3D",
    "GeometrySpec",
    "GeometryAsset",
    "MeshData",
    "build_geometry_asset",
    "load_geometry_asset",
    "STLDomainBatchBuilder",
    "STLDomainBatchConfig",
    # SDF shapes
    "SDF",
    "sdf2d_circle", "sdf2d_rectangle", "sdf2d_ellipse", "sdf2d_annulus",
    "sdf2d_capsule", "sdf2d_triangle", "sdf2d_convex_polygon",
    "sdf3d_sphere", "sdf3d_box", "sdf3d_cylinder", "sdf3d_torus", "sdf3d_capsule",
    "sdf_union", "sdf_intersection", "sdf_difference",
    "sdf_smooth_union", "sdf_smooth_intersection", "sdf_smooth_difference",
    "sdf_translate", "sdf_scale", "sdf_rotate_2d", "sdf_onion", "sdf_repeat_2d",
    "circle", "rectangle", "ellipse", "annulus", "capsule2d",
    "sphere3d", "box3d", "cylinder3d", "torus3d",
    # Physics domains
    "PhysicsDomain2D",
    "BoundaryRegion",
    "ChannelDomain2D",
    "ChannelWithObstacleDomain2D",
    "LidDrivenCavityDomain2D",
    "LShapeDomain2D",
    "AnnularDomain2D",
    "MultiObstacleDomain2D",
    "TJunctionDomain2D",
    "SDFDomain2D",
    "get_domain",
    "list_domains",
    # 3D physics domains
    "PhysicsDomain3D",
    "LidDrivenCavityDomain3D",
    "ChannelDomain3D",
    "PipeFlowDomain3D",
    "get_domain_3d",
    "list_domains_3d",
    # 2D mesher
    "Mesh2D",
    "mesh_rectangle_structured",
    "mesh_sdf_2d",
    "mesh_polygon_2d",
    "mesh_quality_report",
    # 3D mesher + physics sampling
    "Mesh3D",
    "PhysicsPointCloud3D",
    "mesh_from_surface",
    "mesh_from_sdf_3d",
    "sample_physics_points",
    "surface_from_pointcloud",
    # Clean mesh pipeline
    "CleanMeshConfig",
    "clean_mesh",
    "smooth_mesh",
    "remove_outlier_vertices",
    "keep_largest_component",
    "decimate_mesh",
    "remove_self_intersections",
    "mesh_quality_report_3d",
    # Meshfree
    "RBFInterpolator",
    "ImplicitSurfaceRBF",
    # CSG (Feature 12)
    # Airfoil shapes
    "naca_parametric",
    # CSG
    "SDFShape",
    "CSGRectangle",
    "CSGCircle",
    "CSGEllipse",
    "CSGPolygon",
    "CSGUnion",
    "CSGIntersection",
    "CSGDifference",
    "lshape",
    "csg_annulus",
    "channel_with_hole",
    "t_junction",
]


# 3D Collocation
# New: CSG (Feature 12)
from .csg import (
    CSGCircle,
    CSGDifference,
    CSGEllipse,
    CSGIntersection,
    CSGPolygon,
    CSGRectangle,
    CSGUnion,
    SDFShape,
    channel_with_hole,
    lshape,
    t_junction,
)
from .csg import (
    annulus as csg_annulus,
)

# Airfoil shapes
from .gen.airfoil import naca_parametric

# New: physics domains (2D)
from .gen.domains import (
    AnnularDomain2D,
    BoundaryRegion,
    ChannelDomain2D,
    ChannelWithObstacleDomain2D,
    LidDrivenCavityDomain2D,
    LShapeDomain2D,
    MultiObstacleDomain2D,
    PhysicsDomain2D,
    SDFDomain2D,
    TJunctionDomain2D,
    get_domain,
    list_domains,
)

# New: physics domains (3D)
from .gen.domains3d import (
    ChannelDomain3D,
    LidDrivenCavityDomain3D,
    PhysicsDomain3D,
    PipeFlowDomain3D,
    get_domain_3d,
    list_domains_3d,
)

# New: rich SDF library
from .gen.sdf_shapes import (
    SDF,
    annulus,
    box3d,
    capsule2d,
    circle,
    cylinder3d,
    ellipse,
    rectangle,
    sdf2d_annulus,
    sdf2d_capsule,
    sdf2d_circle,
    sdf2d_convex_polygon,
    sdf2d_ellipse,
    sdf2d_rectangle,
    sdf2d_triangle,
    sdf3d_box,
    sdf3d_capsule,
    sdf3d_cylinder,
    sdf3d_sphere,
    sdf3d_torus,
    sdf_difference,
    sdf_intersection,
    sdf_onion,
    sdf_repeat_2d,
    sdf_rotate_2d,
    sdf_scale,
    sdf_smooth_difference,
    sdf_smooth_intersection,
    sdf_smooth_union,
    sdf_translate,
    sdf_union,
    sphere3d,
    torus3d,
)
from .io.sdf_meshing import (
    SDFGrid2D,
    marching_squares_contours,
    sample_boundary_points_sdf2d,
    sdf2d_to_tri_mesh,
)

# IO
from .io.step import StepImportConfig, step_to_mesh

# New: 2D mesher
# 3D mesher + physics sampling
from .mesh import (
    Mesh2D,
    Mesh3D,
    PhysicsPointCloud3D,
    mesh_from_sdf_3d,
    mesh_from_surface,
    mesh_polygon_2d,
    mesh_quality_report,
    mesh_rectangle_structured,
    mesh_sdf_2d,
    sample_physics_points,
    surface_from_pointcloud,
)
from .mesh_collocator import CollocationBatch3D, MeshCollocator, MeshCollocatorConfig

# Clean mesh pipeline
from .ops import (
    CleanMeshConfig,
    clean_mesh,
    decimate_mesh,
    keep_largest_component,
    mesh_quality_report_3d,
    remove_outlier_vertices,
    remove_self_intersections,
    smooth_mesh,
)

# Meshfree geometry utilities
from .ops.meshfree import ImplicitSurfaceRBF, RBFInterpolator

# Point clouds
from .ops.pointcloud import PointCloud, mesh_to_pointcloud, sdf2d_to_pointcloud

# Optimization
from .optimize.loop import GeometryOptimizer, ParamSpace

# Rampa do canal de corrida (família Capture02): parâmetros em coordenadas globais e sólido fechado
from .runner_ramp import CASOS as rampa_casos
from .runner_ramp import PUBLICADO as rampa_publicado
from .runner_ramp import Rampa
from .runner_ramp import dentro as rampa_dentro
from .runner_ramp import parametros as rampa_parametros
from .runner_ramp import perfil as rampa_perfil
from .runner_ramp import solido as rampa_solido
from .runner_ramp import validar as rampa_validar
