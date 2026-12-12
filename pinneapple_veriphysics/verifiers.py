"""The verifiers the library ships, imported once so the evidence graph can find them by kind.

A verifier is registered by the module that defines it, as a side effect of importing that module. That keeps the
verification next to the physics it checks, but it would leave the graph blind to a kind whose module nobody imported --
a silent "no verifier is registered" for something the library does verify. This module is the list: the graph imports
it the first time it needs a verifier it does not have, and every module below is imported here.

Adding a verifier means adding its module to this import list. The order does not matter; a module that cannot be
imported (an optional dependency) is reported, not swallowed -- an entity whose verifier is missing must say why.
"""
from __future__ import annotations

# structural dynamics: the mass-spring-damper and the chain of masses
from . import structural_dynamics  # noqa: F401

__all__: list[str] = []
