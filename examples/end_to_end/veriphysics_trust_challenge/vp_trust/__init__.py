"""The VeriPhysics trust challenge: one Ahmed-body flow, three models, and the evidence a decision needs.

The example is built from the library it ships in -- the Ahmed body simulator, the surrogate families, the
verification checks and the rendering stack -- and adds only what a 3-D field decision needs and the library did not
have yet: a sampled volume, a conservation and momentum battery over it, and the three-state verdict on top.

Modules
-------
``config``      the declared design space, lattice and the tolerances (with the evidence each came from)
``volume``      the sampling lattice, the per-case volume fields and their readers
``campaign``    the local reference campaign, resumable, on the shared Ahmed simulator
``checks``      the check battery: accuracy, conservation, momentum, wall, bounds, domain
``scenarios``   the three decisions (supported / violated / unverified) and the fault-injection campaign
``figures``     the 2-D figures, drawn from the numbers the checks produced
``viz3d``       the three-dimensional scenes and the Blender stills
``dashboard``   the interactive page (three.js viewers plus the live check table)
"""
from __future__ import annotations

__all__ = ["config", "volume", "campaign", "checks", "scenarios", "figures", "viz3d", "dashboard"]
