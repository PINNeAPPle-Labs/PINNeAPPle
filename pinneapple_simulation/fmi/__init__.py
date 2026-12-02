"""FMU export: a surrogate or a closed-form engine as an FMI 2.0 Co-Simulation model for the tools around it.

The library already *reads* FMUs (:mod:`pinneapple_simulation.external_solvers.modelica`: ``simulate_fmu``,
``fmu_to_upd``). This package is the other direction: a model trained or written here becomes an ``.fmu`` that
Simulink, OpenModelica, Dymola, fmpy or any FMI 2.0 Co-Simulation master can load, with its units, its parameters and
-- the part that matters -- its validity envelope carried inside the package.

    >>> from pinneapple_simulation.fmi import Variable, export_fmu
    >>> def drag(rho, u, area):                      # any closed-form engine
    ...     return 0.5 * rho * u * u * area * 1.17
    >>> fmu = export_fmu(
    ...     drag,
    ...     inputs=[Variable("rho", "kg/m^3", start=1.2, minimum=0.5, maximum=2.0),
    ...             Variable("u", "m/s", start=10.0, minimum=0.0, maximum=40.0),
    ...             Variable("area", "m^2", start=0.01, minimum=0.001, maximum=1.0)],
    ...     outputs=[Variable("F", "N")],
    ...     path="drag.fmu", name="Drag")
    >>> print(fmu.summary())                         # what went in, and what this platform could build

What one code path covers, and what the FMU needs to run:

==============  =========================================================  ==========================
model           lowered to                                                 the FMU needs
==============  =========================================================  ==========================
torch module    a ``torch.jit`` archive                                    ``torch``
ONNX graph      the graph itself (``format="onnx"`` lowers a torch module)  ``onnxruntime``, no torch
POD/DMD/OpInf   its fitted operators, as numpy arrays                       ``numpy``
callable        its source and the constants it reads                       ``numpy``
==============  =========================================================  ==========================

Every export adds three outputs a system model can act on: ``valid`` (1 while the case is not in violation of the
declared domain), ``compatibility`` (the applicability score in [0, 1]) and ``diagnosis`` (``VALID`` / ``MARGINAL`` /
``VIOLATED`` / ``UNKNOWN`` and what triggered it). They are computed by
:mod:`pinneapple_physics.physics_audit.assumptions` -- a verbatim copy of that module travels inside the FMU -- so
"inside its domain" means the same thing in Simulink and in :func:`pp.trust_card`.

The FMI version written is 2.0 Co-Simulation. Model Exchange (a surrogate stated as ODEs), FMI 3.0 and SSP for whole
co-simulation graphs are the follow-ups named in the issue, not here.
"""
from __future__ import annotations

from .adapters import Payload, capture_engine, prepare
from .description import (
    FMI_VERSION,
    FMU_SCHEMA,
    VALIDITY_OUTPUTS,
    Validity,
    Variable,
    base_unit,
    resolve_validity,
    standard_unit,
    unit_dimension,
)
from .package import (
    ExportedFMU,
    ModelMismatch,
    SchemaReport,
    export_fmu,
    fmi_schema_path,
    validate_description,
)
from .runtime import SpecError

__all__ = [
    # the export
    "export_fmu",
    "ExportedFMU",
    "SchemaReport",
    "ModelMismatch",
    "fmi_schema_path",
    "validate_description",
    # the interface
    "Variable",
    "Validity",
    "resolve_validity",
    "standard_unit",
    "unit_dimension",
    "base_unit",
    "FMI_VERSION",
    "FMU_SCHEMA",
    "VALIDITY_OUTPUTS",
    # the lowering, for a caller that wants the payload without the archive
    "Payload",
    "prepare",
    "capture_engine",
    # the runtime, which is also what the FMU carries
    "SpecError",
]
