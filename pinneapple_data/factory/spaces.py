"""The design spaces the factory ships, with the licence each one is usable under (#2023).

A design space is data, and data has a licence. Every entry here declares the licence its cases may be used under and,
when it derives from someone else's dataset, the attribution that has to travel with it. :func:`check_use` is the
guard: a request to build a commercial dataset from a non-commercial space is refused with the reason, before a
single design is drawn -- the alternative is a dataset whose provenance cannot be defended later.

    from pinneapple_data.factory.spaces import SPACES, check_use

    spec = SPACES["perforated_disc"]
    check_use(spec, commercial=False)          # fine: it is CC-BY-NC-4.0
    check_use(spec, commercial=True)           # raises LicenseError, naming the attribution and the licence
"""
from __future__ import annotations

from dataclasses import dataclass

from .design import Bounds, Constraint, DesignSpace, Parameter


class LicenseError(PermissionError):
    """The space cannot be used for what was asked of it, and the message says why."""


@dataclass(frozen=True)
class SpaceSpec:
    """One shipped design space: its parameters and constraints, and the terms its cases travel under."""

    name: str
    space: DesignSpace
    description: str
    licence: str
    commercial_ok: bool = True
    attribution: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "description": self.description, "licence": self.licence,
                "commercial_ok": self.commercial_ok, "attribution": self.attribution,
                **self.space.declaration()}


def _pipe() -> DesignSpace:
    """A straight circular pipe: the geometry the laminar and Darcy analyses take, and nothing they do not."""
    return DesignSpace(
        [Parameter("diameter", Bounds(0.010, 0.100), unit="m"),
         Parameter("length", Bounds(0.5, 20.0), unit="m"),
         Parameter("velocity", Bounds(0.05, 5.0), unit="m/s"),
         Parameter("viscosity", Bounds(1e-6, 1e-3, scale="log"), unit="m2/s")],
        constraints=[Constraint(lambda d: d["length"] >= 20 * d["diameter"],
                                "an inlet length shorter than twenty diameters is not a developed flow")],
        name="pipe",
    )


def _fin() -> DesignSpace:
    """A plate fin array: what the fin analysis takes (geometry and conductivity), within its validity."""
    return DesignSpace(
        [Parameter("thickness", Bounds(0.0005, 0.005), unit="m"),
         Parameter("height", Bounds(0.005, 0.060), unit="m"),
         Parameter("spacing", Bounds(0.001, 0.010), unit="m"),
         Parameter("conductivity", Bounds(15.0, 400.0), unit="W/(m K)")],
        constraints=[Constraint(lambda d: d["spacing"] > 2 * d["thickness"],
                                "the fins must not touch: the gap is wider than twice the thickness"),
                     Constraint(lambda d: d["height"] <= 20 * d["spacing"],
                                "beyond twenty gaps the array is a wall, not a fin array")],
        name="fin",
    )


def _perforated_disc() -> DesignSpace:
    """A perforated disc: outer diameter, thickness, and a ring of holes inside it.

    The family follows the ``kiokoio/kioko-discs`` dataset (perforated discs for flow and acoustic studies), which is
    published under CC-BY-NC-4.0: the design space is ours, the geometry family is theirs, so the attribution and the
    non-commercial term travel with every case drawn from it.
    """
    return DesignSpace(
        [Parameter("diameter", Bounds(0.040, 0.200), unit="m"),
         Parameter("thickness", Bounds(0.002, 0.020), unit="m"),
         Parameter("holes", Bounds(4, 24), kind="int"),
         Parameter("hole_radius", Bounds(0.001, 0.008), unit="m"),
         Parameter("ring_radius", Bounds(0.008, 0.090), unit="m")],
        constraints=[
            Constraint(lambda d: d["ring_radius"] + d["hole_radius"] < d["diameter"] / 2,
                       "the hole ring must sit inside the disc, with its holes clear of the rim"),
            Constraint(lambda d: d["ring_radius"] - d["hole_radius"] > 0.25 * d["diameter"] / 2,
                       "the ring must leave a solid centre: a hub smaller than a quarter of the radius is not a disc"),
            Constraint(lambda d: 2 * 3.141592653589793 * d["ring_radius"] / d["holes"] > 2.2 * d["hole_radius"],
                       "the ligament between two holes is thinner than the hole: the holes would merge"),
            Constraint(lambda d: d["thickness"] <= 0.4 * d["diameter"],
                       "a disc thicker than two fifths of its diameter is a cylinder"),
        ],
        name="perforated_disc",
    )


SPACES: dict[str, SpaceSpec] = {s.name: s for s in (
    SpaceSpec("pipe", _pipe(),
              "A straight circular pipe: diameter, length, mean velocity and kinematic viscosity, with the inlet "
              "length the developed-flow analyses need.",
              licence="Apache-2.0"),
    SpaceSpec("fin", _fin(),
              "A plate fin array: thickness, height, gap and conductivity, constrained so the fins neither touch nor "
              "degenerate into a wall.",
              licence="Apache-2.0"),
    SpaceSpec("perforated_disc", _perforated_disc(),
              "A perforated disc with a ring of holes: the geometry family of the kioko-discs dataset, sampled over our "
              "own bounds.",
              licence="CC-BY-NC-4.0", commercial_ok=False,
              attribution="geometry family after kiokoio/kioko-discs (Hugging Face), CC-BY-NC-4.0"),
)}


def space(name: str) -> SpaceSpec:
    """One shipped space by name; an unknown name lists the ones there are."""
    try:
        return SPACES[name]
    except KeyError as exc:
        raise KeyError(f"unknown design space {name!r}; available: {', '.join(sorted(SPACES))}") from exc


def check_use(spec: SpaceSpec, *, commercial: bool) -> None:
    """Refuse a use the space's licence does not allow, naming the licence and the attribution that must travel."""
    if commercial and not spec.commercial_ok:
        raise LicenseError(
            f"{spec.name} is {spec.licence}" + (f" ({spec.attribution})" if spec.attribution else "")
            + ": a commercial dataset cannot be built from it"
        )


__all__ = ["LicenseError", "SpaceSpec", "SPACES", "space", "check_use"]
