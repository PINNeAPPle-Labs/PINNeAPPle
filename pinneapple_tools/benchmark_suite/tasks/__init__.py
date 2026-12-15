from __future__ import annotations

"""Tasks (benchmarks) available in :mod:`pinneapple_arena`."""

from .allen_cahn_1d import AllenCahn1DTask
from .base import ArenaTask, TaskResult

# Benchmark tasks (multi-architecture evaluation)
from .burgers_1d import Burgers1DTask
from .flow_obstacle_2d import FlowObstacle2DTask
from .heat_1d import Heat1DTask
from .lid_driven_cavity_3d import LidDrivenCavity3DTask
from .navier_stokes_tgv_2d import NavierStokesTGV2DTask
from .poisson_2d import Poisson2DTask
from .wave_1d import Wave1DTask

__all__ = [
    "ArenaTask",
    "TaskResult",
    "FlowObstacle2DTask",
    "LidDrivenCavity3DTask",
    # Benchmark tasks
    "Burgers1DTask",
    "Poisson2DTask",
    "Heat1DTask",
    "Wave1DTask",
    "AllenCahn1DTask",
    "NavierStokesTGV2DTask",
]