"""Generative CAD: requirements in words, a built and gated B-rep part out, the model never writes geometry.

    import pinneapple as pp
    result = pp.generative.generate_part(
        "shell-and-tube heat exchanger: 600 mm shell OD, 10 mm wall, 3200 mm long, "
        "148 tubes of 23.05 mm OD x 1.5 mm wall, 6 segmental baffles at 25 % cut",
        base_url="https://api.infinitemodel.app", model="claude-opus-5-5", variants=10, out_dir="hx")
    print(result.summary())          # APPROVED, the measurements, every rejected attempt and its reason
    print(result.artifacts)          # part_<component>.step/.stl, spec.json, measurements.json, report.json
    print(result.missing)            # the requirements the model had to assume, in its own words

The pieces, each usable on its own:

* :mod:`.ir` -- the vocabulary a model fills in (fifteen operations) and the validator that refuses anything else;
* :mod:`.compile` -- the deterministic executor onto CadQuery / OpenCASCADE, and the measurements it reports;
* :mod:`.gate` -- valid solid, closed shells, positive volume, no interference between components, and the
  constraints the requirements stated;
* :mod:`.variants` -- a deterministic Latin hypercube over the declared ranges, at no further model cost;
* :mod:`.engine` -- the loop that drafts, builds, gates and repairs, keeping every attempt.

What it is not: a drawing reader (see :mod:`pinneapple_design.drawing_checks` for measuring a DXF back), an
assembly with mates, or a replacement for :func:`pinneapple_design.intent.design` -- that one plans the physics of
a design and optimises it, this one produces the solid.
"""
from __future__ import annotations

from .compile import Build, BuildError, BuiltComponent, compile_spec, export_build
from .engine import (
    DEFAULT_MODEL,
    Attempt,
    GenerationResult,
    VariantRun,
    generate_part,
    repair_prompt,
    requirements_prompt,
    system_prompt,
)
from .gate import GeometryCheck, GeometryVerdict, geometry_gate
from .ir import VOCABULARY, GeometrySpec, Operation, Parameter, SpecError, vocabulary_prompt
from .variants import default_variant, sample_variants

__all__ = [
    "generate_part", "GeometrySpec", "Parameter", "Operation", "VOCABULARY", "SpecError", "vocabulary_prompt",
    "compile_spec", "export_build", "Build", "BuildError", "BuiltComponent",
    "geometry_gate", "GeometryVerdict", "GeometryCheck",
    "sample_variants", "default_variant",
    "GenerationResult", "Attempt", "VariantRun", "DEFAULT_MODEL",
    "system_prompt", "requirements_prompt", "repair_prompt",
]
