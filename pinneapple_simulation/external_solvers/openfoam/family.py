"""A CFD study as a family of cases, not one case.

:func:`pinneapple_simulation.numerical_solvers.openfoam_bridge.generate_case` builds one case from a
problem description; a study is that case at N points of a design space. This module owns the family:

* :func:`generate_case_family`: one template case, a design space, and N cases materialised from it.
  The template is validated **before** any case is written -- every parameter must target a dictionary
  entry the template really has, and every level must be writable with the value template given -- so a
  broken template fails with one message naming the problem instead of N half-written cases.
* :class:`CaseFamily` / :class:`CaseDesign`: which cases were written and which design point each one is,
  also written as ``plan.json`` in the family folder so a run folder says what it is a year later.

The value written into a case is campaign-style: the design point is substituted into a value template
(``[ 0 2 -1 0 0 0 0 ] {nu:.6g}``), with the same :func:`~.campaign.format_template` the
:mod:`.campaign` module fills its run edits with, so ``{U}`` with ``U = [0.5, 0, 0]`` writes the
OpenFOAM vector ``(0.5 0 0)``. Without a template the value replaces the last token of the entry and
keeps what precedes it, which is what keeps a dimension set on ``nu`` and the ``uniform`` keyword on a
field value.

Statistics of the results live next to the reader: :func:`~.field_reader.field_statistics`,
:func:`~.field_reader.available_times` and :func:`~.field_reader.latest_time`.

Example
-------
>>> from types import SimpleNamespace
>>> spec = SimpleNamespace(nu=1e-5, conditions={})                 # what generate_case consumes
>>> space = {"nu": {"file": "constant/transportProperties", "key": "nu", "bounds": (1e-5, 2e-4)}}
>>> family = generate_case_family(spec, space, n=4, out_dir="runs/channel")   # doctest: +SKIP
>>> [c.values["nu"] for c in family]                               # doctest: +SKIP
[1.19e-05, 1.83e-04, 6.4e-05, 1.35e-04]
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .campaign import _V as _TemplateValue
from .campaign import format_template, get_entry, set_entry
from .case_root import is_case

__all__ = ["CaseDesign", "CaseFamily", "DesignParameter", "TemplateError", "generate_case_family"]

PLAN_SCHEMA = "pinneapple-case-family/1"

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# the last token of a dictionary value: a bracketed vector `(1 0 0)` or a single word/number
_TRAILING = re.compile(r"^(?P<prefix>.*?)(?P<last>\([^()]*\)|[^\s()]+)$", re.S)


class TemplateError(ValueError):
    """A case template that cannot be turned into a family; the message names the file, the entry or the
    parameter at fault."""


@dataclass(frozen=True)
class DesignParameter:
    """One input of the family: where it is written in the case, and the values it takes.

    Parameters
    ----------
    name : str
        Identifier of the input; it is the field name a ``template`` may use (``{nu}``).
    file : str
        Dictionary file it is written to, relative to the case root (``"constant/transportProperties"``).
    key : str
        Entry in that file, slash-separated and nested (``"nu"``, ``"boundaryField/inlet/value"``).
    values : sequence
        The levels, one per design point: numbers, ``(x, y, z)`` vectors or strings written verbatim.
        Exactly one of ``values`` and ``bounds`` is given.
    bounds : tuple[float, float], optional
        ``(low, high)`` for a continuous input; the family samples it (Latin hypercube, see
        :func:`generate_case_family`).
    template : str, optional
        How the value is written, e.g. ``"[ 0 2 -1 0 0 0 0 ] {nu:.6g}"``. Default: replace the last token
        of the entry and keep the rest (the dimension set, the ``uniform`` keyword).
    """

    name: str
    file: str
    key: str
    values: tuple[Any, ...] = ()
    bounds: tuple[float, float] | None = None
    template: str = ""

    def __post_init__(self) -> None:
        if not _NAME.match(self.name):
            raise ValueError(f"parameter name {self.name!r} must be an identifier ({_NAME.pattern})")
        path = Path(self.file)
        if not self.file or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"parameter {self.name!r}: 'file' must be relative to the case root, got {self.file!r}")
        if not self.key.strip():
            raise ValueError(f"parameter {self.name!r}: 'key' is empty")
        if (len(self.values) == 0) == (self.bounds is None):
            raise ValueError(f"parameter {self.name!r}: give exactly one of 'values' (the levels) and "
                             f"'bounds' ((low, high))")
        if self.bounds is not None:
            lo, hi = (float(v) for v in self.bounds)
            if not lo < hi:
                raise ValueError(f"parameter {self.name!r}: bounds (low, high) need low < high, got {self.bounds}")

    def levels(self, n: int, column: Sequence[float]) -> list[Any]:
        """The ``n`` values of this parameter for the unit-interval column ``column`` of the design."""
        if self.bounds is not None:
            lo, hi = (float(v) for v in self.bounds)
            return [lo + float(u) * (hi - lo) for u in column]
        m = len(self.values)
        return [self.values[min(int(float(u) * m), m - 1)] for u in column]

    def as_dict(self) -> dict[str, Any]:
        """The parameter as it is written in ``plan.json``."""
        out: dict[str, Any] = {"name": self.name, "file": self.file, "key": self.key}
        if self.bounds is not None:
            out["bounds"] = [float(v) for v in self.bounds]
        else:
            out["values"] = [_jsonable(v) for v in self.values]
        if self.template:
            out["template"] = self.template
        return out


@dataclass(frozen=True)
class CaseDesign:
    """One case of the family: its folder and the design point it was written at."""

    name: str
    path: Path
    values: dict[str, Any]


@dataclass(frozen=True)
class CaseFamily:
    """The cases of a study, and the plan that says what each one is.

    ``plan`` is also written to ``plan_path`` (``plan.json`` in the family folder) so a results folder
    carries its own design. ``template`` records where the case every member was copied from came from.
    """

    out_dir: Path
    plan_path: Path
    template: str
    seed: int
    cases: tuple[CaseDesign, ...]
    parameters: tuple[DesignParameter, ...] = ()

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self) -> Iterator[CaseDesign]:
        return iter(self.cases)

    def __getitem__(self, key: int | str) -> CaseDesign:
        """A case by position (``family[0]``) or by folder name (``family["case_0000"]``)."""
        if isinstance(key, int):
            return self.cases[key]
        for case in self.cases:
            if case.name == key:
                return case
        raise KeyError(key)

    def names(self) -> tuple[str, ...]:
        """The case folder names, in design order (``case_0000``, ``case_0001``, ...)."""
        return tuple(c.name for c in self.cases)

    def as_dict(self) -> dict[str, Any]:
        """The family as the JSON plan it writes: template, seed, parameters and one row per case."""
        return {
            "schema": PLAN_SCHEMA,
            "template": self.template,
            "seed": self.seed,
            "n": len(self.cases),
            "parameters": [p.as_dict() for p in self.parameters],
            "cases": [{"name": c.name, "dir": c.name, "values": {k: _jsonable(v) for k, v in c.values.items()}}
                      for c in self.cases],
        }


def generate_case_family(
    problem_spec: Any,
    space: Mapping[str, Any],
    n: int,
    out_dir: str | Path,
    *,
    template: str | Path | None = None,
    seed: int = 0,
    overwrite: bool = False,
    mesh_cfg: dict | None = None,
) -> CaseFamily:
    """Write ``n`` OpenFOAM cases from one template and a design space, and record the plan.

    The template is either ``template`` (an existing case directory on disk) or the case
    :func:`~pinneapple_simulation.numerical_solvers.openfoam_bridge.generate_case` builds from
    ``problem_spec`` in a temporary folder that is deleted afterwards. It is validated first: it must be a
    case (``system/controlDict``, a ``0/`` time directory), and every parameter must name a text dictionary
    the template has, an entry that exists in it and is a value rather than a sub-dictionary, and a value
    template that every level can be written with. Any of those failing raises :class:`TemplateError`
    naming the file, entry or parameter, before a single case folder is created.

    Design: the parameters are sampled together by a Latin hypercube over ``[0, 1)`` per parameter
    (``scipy.stats.qmc``, seeded with ``seed``), so every parameter's marginal is swept across its own range
    in one family instead of one parameter at a time. A ``bounds`` parameter takes ``low + u * (high - low)``;
    a ``values`` parameter takes level ``floor(u * len(values))``, so with ``n`` equal to the number of levels
    each level is used once.

    Parameters
    ----------
    problem_spec : object or mapping
        What ``generate_case`` consumes -- ``conditions`` and optionally ``nu`` (m^2/s) -- or a mapping of
        those attributes. Ignored when ``template`` is given. May be ``None`` with ``template``.
    space : mapping
        Parameter name -> either a :class:`DesignParameter` or a mapping with ``file``, ``key`` (or
        ``entry``), one of ``values`` / ``bounds``, and optionally ``template``.
    n : int
        Number of cases; one folder each, named ``case_0000`` ... ``case_<n-1:04d>`` (unique by
        construction).
    out_dir : path
        Family folder; created if absent. Holds ``plan.json`` and one folder per case.
    template : path, optional
        Existing case to copy and edit. Omit to build it from ``problem_spec``.
    seed : int
        Seed of the design sampler; the same seed gives the same family.
    overwrite : bool
        Replace a case folder that is already there. Without it an existing folder raises
        ``FileExistsError`` rather than being silently mixed with a previous run.
    mesh_cfg : dict, optional
        Passed through to ``generate_case`` when the template is generated.

    Returns
    -------
    CaseFamily
        The cases written, their design points, and the path of the plan.

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> spec = SimpleNamespace(nu=1e-5, conditions={})
    >>> space = {"nu": {"file": "constant/transportProperties", "key": "nu", "bounds": (1e-5, 2e-4)}}
    >>> fam = generate_case_family(spec, space, 4, "runs/channel/a")      # doctest: +SKIP
    >>> fam.names()                                                     # doctest: +SKIP
    ('case_0000', 'case_0001', 'case_0002', 'case_0003')
    >>> (fam.out_dir / "plan.json").is_file()                            # doctest: +SKIP
    True
    """
    params = _space(space)
    n = int(n)
    if n < 1:
        raise ValueError(f"n is the number of cases and must be at least 1, got {n}")
    rows = _design(params, n, int(seed))

    out = Path(out_dir)
    generated: str | None = None
    try:
        if template is not None:
            tpl = Path(template)
            source = str(tpl)
        else:
            if problem_spec is None:
                raise ValueError("give a problem_spec (or a template case directory) to build the family from")
            generated = tempfile.mkdtemp(prefix="pp-case-family-")
            tpl = _build_template(problem_spec, Path(generated) / "template", mesh_cfg)
            source = "generated by generate_case(problem_spec)"
        _validate_template(tpl, params)                 # before any case folder is created
        cases = _materialise(tpl, params, rows, out, overwrite)
    finally:
        if generated is not None:
            shutil.rmtree(generated, ignore_errors=True)

    family = CaseFamily(out_dir=out, plan_path=out / "plan.json", template=source, seed=int(seed), cases=cases,
                        parameters=params)
    family.plan_path.write_text(json.dumps(family.as_dict(), indent=1) + "\n")
    return family


# --------------------------------------------------------------------------- the space and its design

def _space(space: Mapping[str, Any]) -> tuple[DesignParameter, ...]:
    """Normalise a design space to :class:`DesignParameter` objects, refusing an empty one."""
    if not isinstance(space, Mapping):
        raise ValueError(f"the design space is a mapping of parameter name to its levels, got {type(space).__name__}")
    params = tuple(_parameter(name, spec) for name, spec in space.items())
    if not params:
        raise ValueError("the design space is empty: a family varies at least one parameter")
    return params


def _parameter(name: str, spec: Any) -> DesignParameter:
    if isinstance(spec, DesignParameter):
        if spec.name != name:
            raise ValueError(f"the space key {name!r} does not match the parameter name {spec.name!r}")
        return spec
    if not isinstance(spec, Mapping):
        raise ValueError(
            f"the space entry {name!r} must say where the value goes: "
            f'{{"file": "constant/transportProperties", "key": "nu", "values": [...]}} or '
            f'{{"file": "0/U", "key": "boundaryField/inlet/value", "bounds": (0.1, 2.0)}}')
    extra = set(spec) - {"file", "key", "entry", "values", "bounds", "template"}
    if extra:
        raise ValueError(f"the space entry {name!r} has unknown keys {sorted(extra)}")
    key = spec.get("key", spec.get("entry", ""))
    return DesignParameter(
        name=name,
        file=str(spec.get("file", "")),
        key=str(key),
        values=tuple(spec.get("values", ())),
        bounds=None if spec.get("bounds") is None else tuple(spec["bounds"]),
        template=str(spec.get("template", "")),
    )


def _design(params: Sequence[DesignParameter], n: int, seed: int) -> list[dict[str, Any]]:
    """``n`` design points: a seeded Latin hypercube over the parameters, one row of values each."""
    from scipy.stats import qmc

    unit = qmc.LatinHypercube(d=len(params), seed=seed).random(n)
    columns = [p.levels(n, unit[:, j]) for j, p in enumerate(params)]
    return [{p.name: columns[j][i] for j, p in enumerate(params)} for i in range(n)]


# --------------------------------------------------------------------------- template: build, validate, copy

def _build_template(problem_spec: Any, target: Path, mesh_cfg: dict | None) -> Path:
    from ...numerical_solvers.openfoam_bridge import generate_case

    spec = SimpleNamespace(**dict(problem_spec)) if isinstance(problem_spec, Mapping) else problem_spec
    return Path(generate_case(spec, target, mesh_cfg))


def _validate_template(template: Path, params: Sequence[DesignParameter]) -> None:
    """Refuse a template no case of the family could be written from, naming what is wrong.

    Checked, in this order: the template is a case (``system/controlDict``) with a ``0/`` time directory;
    every parameter's file exists and is a text dictionary; the entry exists and is a value; and every
    level can be written with the parameter's value template.
    """
    if not template.is_dir():
        raise TemplateError(f"the case template {template} is not a directory")
    if not is_case(template):
        raise TemplateError(f"the case template {template} is not an OpenFOAM case: it has no system/controlDict")
    if not (template / "0").is_dir():
        raise TemplateError(f"the case template {template} has no 0/ time directory holding the initial fields")
    for p in params:
        path = template / p.file
        if not path.is_file():
            raise TemplateError(f"parameter {p.name!r} writes '{p.file}', which the template {template} does not have")
        data = path.read_bytes()
        if b"\x00" in data:
            raise TemplateError(f"parameter {p.name!r} writes '{p.file}', which is a binary file; only text "
                                f"dictionaries can be edited")
        text = data.decode("utf-8", "replace")
        try:
            entry = get_entry(text, p.key)
        except KeyError:
            raise TemplateError(f"parameter {p.name!r} writes '{p.file}/{p.key}', which the template does not "
                                f"define") from None
        except ValueError as exc:
            raise TemplateError(f"parameter {p.name!r} writes '{p.file}/{p.key}': {exc}") from None
        try:
            set_entry(text, p.key, "0")                  # a value, not a sub-dictionary
        except ValueError as exc:
            raise TemplateError(f"parameter {p.name!r} writes '{p.file}/{p.key}': {exc}") from None
        for level in (p.values or [0.5 * (p.bounds[0] + p.bounds[1])]):     # type: ignore[index]
            try:
                _written_value(entry, p, level)
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise TemplateError(f"parameter {p.name!r}: level {level!r} cannot be written with "
                                    f"{_value_template(entry, p)!r}: {exc}") from None


def _value_template(entry: str, p: DesignParameter) -> str:
    """The value template of one parameter: the one it declares, else the entry without its last token."""
    if p.template:
        return p.template
    m = _TRAILING.match(entry)
    prefix = (m.group("prefix") if m else "").strip()
    return f"{prefix} {{{p.name}}}" if prefix else "{" + p.name + "}"


def _written_value(entry: str, p: DesignParameter, level: Any) -> str:
    """The text written over ``entry`` for one level, e.g. ``[ 0 2 -1 0 0 0 0 ] 1e-05`` for ``nu``."""
    return format_template(_value_template(entry, p), {p.name: _TemplateValue(level)})


def _materialise(
    template: Path,
    params: Sequence[DesignParameter],
    rows: Sequence[Mapping[str, Any]],
    out: Path,
    overwrite: bool,
) -> tuple[CaseDesign, ...]:
    """Copy the template once per design point and substitute the values into it."""
    out.mkdir(parents=True, exist_ok=True)
    cases: list[CaseDesign] = []
    for i, row in enumerate(rows):
        name = f"case_{i:04d}"
        target = out / name
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} already exists; pass overwrite=True to replace the case")
        shutil.copytree(template, target, dirs_exist_ok=overwrite)
        for p in params:
            path = target / p.file
            text = path.read_text()
            path.write_text(set_entry(text, p.key, _written_value(get_entry(text, p.key), p, row[p.name])))
        cases.append(CaseDesign(name=name, path=target, values=dict(row)))
    return tuple(cases)


def _jsonable(value: Any) -> Any:
    """A design value as JSON holds it: a vector level becomes a list."""
    return list(value) if isinstance(value, (tuple, list)) else value
