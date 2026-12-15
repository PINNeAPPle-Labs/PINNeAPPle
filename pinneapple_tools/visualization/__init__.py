"""
pinneapple_viz — CFD-style visualisation for PINNeAPPle.

Quick start
-----------
from pinneapple_tools.visualization import use_cfd_style, plot_scalar, plot_vectors, plot_streamlines
from pinneapple_tools.visualization import plot_loss_history, plot_collocation, plot_pinn_prediction
from pinneapple_tools.visualization import animate_scalar_field, plot_solver_output

use_theme()   # the house theme (#918); use_cfd_style() keeps the older dark CFD look
"""
from .animation import (
    animate_scalar_field,
    animate_streamlines,
    make_gif,
)
from .fields import (
    SolutionComparison,
    compare_fields,
    compare_solutions,
    field_error_metrics,
    plot_error,
    plot_scalar,
    plot_scalar_3d,
    plot_streamlines,
    plot_vectors,
    render_field,
    write_vtu,
)
from .mesh import (
    plot_boundary,
    plot_mesh,
    plot_point_cloud,
)

# An OpenFOAM case, a .foam pointer or a VTK file into a PyVista grid with the fields of each time (#60)
from .openfoam import (
    case_folder,
    openfoam_times,
    read_grid,
    read_openfoam,
    read_openfoam_patches,
    read_vtk,
)

# Orbiting camera and advancing time in one call, GIF or MP4, 1080p (#64)
from .orbit import (
    DEFAULT_AZIMUTH,
    DEFAULT_ORBIT,
    DEFAULT_SIZE,
    turntable,
)
from .pinn import (
    plot_collocation,
    plot_gradient_magnitude,
    plot_loss_history,
    plot_multi_loss,
    plot_pde_residual,
    plot_pinn_prediction,
    predict_and_plot,
)

# PyVista 3-D rendering (optional dependency: pip install "pinneapple[pyvista]")
from .pyvista_bridge import (
    calculix_grid,
    can_render,
    export_vtk,
    grid_from_arrays,
    render_gif,
    render_png,
    scene_to_multiblock,
    von_mises,
)
from .solver import (
    plot_fem_result,
    plot_fvm_result,
    plot_residuals,
    plot_solver_output,
)
from .style import (
    CMAPS,
    DEFAULT_CMAP,
    FIELD_CMAPS,
    PALETTE,
    annotate_verdict,
    colorbar,
    field_cmap,
    figure_sizes,
    get_cmap,
    label,
    make_figure,
    make_panel_figure,
    panel_letters,
    save_figure,
    source_note,
    use_cfd_style,
    use_theme,
)

# The single theme file every renderer reads (#65): theme.json next to this package
from .theme import colormap_stops, field_cmaps, palette, surface, viewport
from .vortex import (
    compute_lambda2_3d,
    compute_q_criterion_2d,
    compute_q_criterion_3d,
    compute_vorticity_2d,
    plot_flow_panel,
    plot_lbm_flow,
    plot_q_criterion_2d,
    plot_q_criterion_3d,
    plot_vortex_identification,
    plot_vorticity,
)
from .voxel import (
    plot_voxel_3d,
    plot_voxel_histogram,
    plot_voxel_slice,
)

__all__ = [
    # Style
    "use_cfd_style", "get_cmap", "make_figure", "CMAPS", "DEFAULT_CMAP",
    # House theme (#918): one palette, one map per quantity, labelled axes
    "use_theme", "make_panel_figure", "figure_sizes", "field_cmap",
    "colorbar", "label", "annotate_verdict", "panel_letters", "source_note",
    "save_figure", "FIELD_CMAPS", "PALETTE",
    # The shared theme file (#65): surfaces, palette and stops, for a renderer that is not matplotlib
    "palette", "surface", "viewport", "colormap_stops", "field_cmaps",
    # Scalar / vector fields
    "plot_scalar", "plot_scalar_3d", "plot_vectors", "plot_streamlines",
    "compare_fields", "plot_error",
    # Reference x surrogate x error, the standard comparison figure of a benchmark (#63)
    "compare_solutions", "field_error_metrics", "SolutionComparison",
    # A field on an arbitrary domain: the picture and the VTU of the same numbers (#61)
    "render_field", "write_vtu",
    # PINN
    "plot_loss_history", "plot_multi_loss", "plot_collocation",
    "plot_pinn_prediction", "plot_pde_residual", "plot_gradient_magnitude",
    "predict_and_plot",
    # Solvers
    "plot_solver_output", "plot_fem_result", "plot_fvm_result", "plot_residuals",
    # Mesh
    "plot_mesh", "plot_boundary", "plot_point_cloud",
    # Voxel
    "plot_voxel_slice", "plot_voxel_3d", "plot_voxel_histogram",
    # Animation
    "animate_scalar_field", "animate_streamlines", "make_gif",
    # Turntable (orbiting camera + time) and its defaults
    "turntable", "DEFAULT_SIZE", "DEFAULT_ORBIT", "DEFAULT_AZIMUTH",
    # Vortex / Q-criterion
    "compute_vorticity_2d", "compute_q_criterion_2d",
    "compute_q_criterion_3d", "compute_lambda2_3d",
    "plot_vorticity", "plot_q_criterion_2d", "plot_q_criterion_3d",
    "plot_vortex_identification", "plot_lbm_flow", "plot_flow_panel",
    # PyVista bridge
    "calculix_grid", "scene_to_multiblock", "grid_from_arrays", "von_mises",
    "export_vtk", "can_render", "render_png", "render_gif",
    # An OpenFOAM case (or a .foam / VTK file) as a PyVista grid, one field per cell, one time per block (#60)
    "read_openfoam", "read_openfoam_patches", "read_grid", "read_vtk",
    "openfoam_times", "case_folder",
]
