"""Validation of UPD PhysicalSample and legacy fields/coords/meta records.

These are data integrity checks, not a simulation or experimental qualification.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import torch

try:
    import xarray as xr
except ImportError:  # legacy fields/coords/meta records can be tensor-only
    xr = None


@dataclass
class ValidationIssue:
    """One data integrity finding."""

    level: str
    message: str
    field: str | None = None


def _is_xr_dataset(value):
    return xr is not None and isinstance(value, xr.Dataset)


def _is_xr_array(value):
    return xr is not None and isinstance(value, xr.DataArray)


def _mapping(value):
    return value if isinstance(value, Mapping) else {}


def _sample_views(sample):
    """Normalize, without mutating either supported public sample layout."""
    state = getattr(sample, "state", None)
    if _is_xr_dataset(state) or isinstance(state, Mapping):
        schema = _mapping(getattr(sample, "schema", None))
        provenance = _mapping(getattr(sample, "provenance", None))
        domain = _mapping(getattr(sample, "domain", None))
        coords = dict(_mapping(domain.get("coords")))
        units = dict(_mapping(schema.get("units")))
        attrs_units = {}
        if _is_xr_dataset(state):
            fields = dict(state.data_vars)
            coords.update(dict(state.coords))
            attrs_units = {
                name: value.attrs.get("units")
                for name, value in fields.items()
                if value.attrs.get("units") is not None
            }
        else:
            fields = state
        return fields, coords, units, attrs_units, provenance, domain, True
    fields = getattr(sample, "fields", None)
    if not isinstance(fields, Mapping):
        raise TypeError("PhysicalSample must have an xarray/dict state or legacy fields mapping")
    meta = _mapping(getattr(sample, "meta", None))
    return (
        fields,
        _mapping(getattr(sample, "coords", None)),
        _mapping(meta.get("units")),
        {},
        meta,
        {},
        False,
    )


def _array(value):
    if _is_xr_array(value):
        value = value.data
    if torch.is_tensor(value) or np.ma.isMaskedArray(value):
        return value
    try:
        return np.asarray(value)
    except (TypeError, ValueError):
        return None


def _numeric(value):
    if value is None:
        return False
    if torch.is_tensor(value):
        return True
    return value.dtype.kind in "biufc"


def _all_finite(value):
    """Return None for nonnumeric metadata rather than guessing coercions."""
    if np.ma.isMaskedArray(value) and np.ma.getmaskarray(value).any():
        return False
    if _numeric(value):
        if torch.is_tensor(value):
            return bool(torch.isfinite(value).all().item())
        return bool(np.isfinite(value).all())
    if value is not None and value.dtype.kind in "Mm":
        return bool(not np.isnat(value).any())
    return None


def _real_range(value):
    if not _numeric(value):
        return None
    if torch.is_tensor(value):
        if value.is_complex() or not value.numel():
            return None
        return float(value.min().item()), float(value.max().item())
    if value.dtype.kind == "c" or not value.size:
        return None
    return float(value.min()), float(value.max())


def _monotonic(value, *, strict=False):
    if value is None or value.ndim != 1:
        return None
    if not (_numeric(value) or (not torch.is_tensor(value) and value.dtype.kind in "Mm")):
        return None
    if strict and len(value) == 0:
        return False
    if torch.is_tensor(value):
        if value.is_complex():
            return None
        return bool(
            ((value[1:] > value[:-1]) if strict else (value[1:] >= value[:-1])).all().item()
        )
    if value.dtype.kind == "c":
        return None
    return bool(np.all(value[1:] > value[:-1] if strict else value[1:] >= value[:-1]))


def _valid_unit(unit):
    return isinstance(unit, str) and bool(unit.strip()) and unit.strip().lower() != "unknown"


def _same_unit(first, second):
    """Equal scale and offset, not merely compatible physical dimensions."""
    if first == second:
        return True
    from .physical_units import UnitError, parse_unit

    try:
        a, b = parse_unit(first), parse_unit(second)
    except (TypeError, UnitError):
        return False
    return a.dim == b.dim and a.factor == b.factor and a.offset == b.offset and a.gauge == b.gauge


_FAILED = {
    "failed",
    "failure",
    "error",
    "not_converged",
    "unconverged",
    "diverged",
    "aborted",
    "cancelled",
    "canceled",
    "timeout",
    "timed_out",
    "incomplete",
    "unavailable",
    "not_run",
}


def _failed_run(provenance):
    """Recognize explicit terminal solver failures; absence is not a success claim."""
    sources = [("provenance", provenance)]
    for key in ("solver", "run", "convergence", "provenance"):
        if isinstance(provenance.get(key), Mapping):
            sources.append((f"provenance.{key}", provenance[key]))
    for prefix, meta in sources:
        for key in ("solver_status", "run_status", "convergence_status", "status"):
            value = meta.get(key)
            if (
                isinstance(value, str)
                and value.strip().lower().replace("-", "_").replace(" ", "_") in _FAILED
            ):
                return f"{prefix}.{key}={value}"
        for key in ("solver_converged", "solver_success", "run_success", "converged"):
            if isinstance(meta.get(key), (bool, np.bool_)) and not meta[key]:
                return f"{prefix}.{key}=False"
        # Exit codes are meaningful only when explicitly supplied in provenance.
        for key in ("solver_returncode", "returncode"):
            value = meta.get(key)
            if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value != 0:
                return f"{prefix}.{key}={value}"
    return None


def validate_physical_sample(
    sample,
    *,
    units_policy: str = "warn",
    required_units: Iterable[str] | None = None,
    ranges: dict[str, tuple[float, float]] | None = None,
    non_negative: Iterable[str] | None = None,
    monotonic_dims: Iterable[str] | None = None,
    expected_units: dict[str, str] | None = None,
    selected_fields: Iterable[str] | None = None,
    time_dims: Iterable[str] | None = None,
) -> list[ValidationIssue]:
    """Validate modern and legacy samples without altering data.

    Numeric fields and coordinates must be finite. Explicit solver failure and
    invalid time coordinates are errors; omitted solver metadata is not proof
    of convergence. Named units can be required and expected_units checks
    the exact physical scale/offset, without performing implicit conversions.
    Optional selected_fields restricts field scans (used by the training bridge).
    Legacy records still receive the UPD version warning. Explicit monotonic_dims
    accepts non-decreasing 1D coordinates, while time axes are strictly increasing.
    """
    policy = units_policy.lower()
    if policy not in {"strict", "warn", "off"}:
        raise ValueError("units_policy must be strict, warn or off")
    issues: list[ValidationIssue] = []
    fields, coords, units, attr_units, provenance, domain, modern = _sample_views(sample)

    def issue(level, message, field=None):
        issues.append(ValidationIssue(level, message, field))

    if not modern and "version" not in _mapping(provenance.get("upd")):
        issue("warning", "Missing meta.upd.version")
    failed = _failed_run(provenance)
    if failed:
        issue("error", f"Explicit failed or incomplete solver run: {failed}")

    names = list(fields) if selected_fields is None else list(dict.fromkeys(selected_fields))
    if _is_xr_dataset(getattr(sample, "state", None)):
        fields = {**fields, **{k: v for k, v in sample.state.coords.items() if k in names}}
        attr_units.update(
            {
                k: sample.state.coords[k].attrs.get("units")
                for k in names
                if k in sample.state.coords
            }
        )
    required_names = set(required_units if required_units is not None else ()) | set(
        expected_units or {}
    )
    arrays = {}
    for name in names:
        if name not in fields:
            issue("error", f"Selected field '{name}' not found", name)
            continue
        a = _array(fields[name])
        arrays[name] = a
        if _all_finite(a) is False:
            issue("error", f"Field '{name}' contains NaN/Inf or invalid datetime", name)
    # If the same coordinate is declared twice, neither source may silently
    # override an inconsistent physical label.
    if _is_xr_dataset(getattr(sample, "state", None)):
        for name, declared in _mapping(domain.get("coords")).items():
            if name not in sample.state.coords:
                continue
            left, right = _array(declared), _array(sample.state.coords[name])
            if torch.is_tensor(left):
                left = left.detach().cpu().numpy()
            if torch.is_tensor(right):
                right = right.detach().cpu().numpy()
            if left is None or right is None or not np.array_equal(left, right):
                issue("error", f"Conflicting coord '{name}' in domain and data", name)
    coord_arrays = {name: _array(value) for name, value in coords.items()}
    for name, a in coord_arrays.items():
        if _all_finite(a) is False:
            issue("error", f"Coord '{name}' contains NaN/Inf or invalid datetime", name)

    if policy != "off":
        missing_level = "error" if policy == "strict" else "warning"
        for name in sorted(set(names) | required_names):
            u, attr = units.get(name), attr_units.get(name)
            if _valid_unit(u) and _valid_unit(attr) and not _same_unit(u, attr):
                issue(
                    "error",
                    f"Conflicting units for field '{name}': schema '{u}' vs data '{attr}'",
                    name,
                )
            actual = u if _valid_unit(u) else attr
            if name in required_names and name not in fields:
                issue(missing_level, f"Required unit field '{name}' not found", name)
            if name in required_names and not _valid_unit(actual):
                issue(missing_level, f"Missing units for field '{name}'", name)
            expected = (expected_units or {}).get(name)
            if expected is not None:
                from .physical_units import UnitError, parse_unit

                try:
                    parse_unit(expected)
                except (TypeError, UnitError):
                    issue("error", f"Invalid expected unit for field '{name}': {expected!r}", name)
                    continue
                if _valid_unit(actual) and not _same_unit(actual, expected):
                    issue(
                        "error",
                        f"Field '{name}' has unit '{actual}', expected '{expected}' (no implicit conversion)",
                        name,
                    )

    for name, (lo, hi) in (ranges or {}).items():
        if name not in fields:
            issue("warning", f"Range check: field '{name}' not found", name)
            continue
        a = arrays.get(name) if name in arrays else _array(fields[name])
        if _all_finite(a) is False:
            if name not in arrays:
                issue("error", f"Field '{name}' contains NaN/Inf or invalid datetime", name)
            continue
        span = _real_range(a)
        if span is None:
            issue("warning", f"Range check skipped for non-real or empty field '{name}'", name)
        elif span[0] < lo or span[1] > hi:
            issue(
                "error", f"Field '{name}' out of range [{lo},{hi}] -> [{span[0]},{span[1]}]", name
            )

    for name in non_negative or []:
        if name not in fields:
            issue("warning", f"Non-negativity: field '{name}' not found", name)
            continue
        a = arrays.get(name) if name in arrays else _array(fields[name])
        if _all_finite(a) is False:
            if name not in arrays:
                issue("error", f"Field '{name}' contains NaN/Inf or invalid datetime", name)
            continue
        span = _real_range(a)
        if span is not None and span[0] < 0:
            issue("error", f"Field '{name}' has negative values", name)

    # A real xarray time dimension or a declared grid-coordinate time axis is
    # unambiguous; repeated point-cloud observation times are not an axis.
    time_names = set(
        ("time", "t")
        if time_dims is None and modern
        else (time_dims if time_dims is not None else ())
    )
    state = getattr(sample, "state", None)
    for name in time_names:
        if _is_xr_dataset(state):
            if name not in state.dims or name not in coords:
                continue
            a = coord_arrays[name]
            if (
                a is None
                or a.ndim != 1
                or len(a) != state.sizes[name]
                or (name in state.coords and state.coords[name].dims != (name,))
            ):
                issue("error", f"Time coord '{name}' must index its own dimension", name)
                continue
        elif modern:
            if str(domain.get("type", "")).lower() != "grid" or name not in coords:
                continue
        else:
            if name not in coords:
                continue
        if _all_finite(coord_arrays[name]) is False:
            continue
        if _monotonic(coord_arrays[name], strict=True) is not True:
            issue("error", f"Time coord '{name}' must be 1D and strictly increasing", name)

    for spec in monotonic_dims or []:
        name = spec.split(":", 1)[-1].strip()
        if not name:
            continue
        if name not in coords:
            issue("warning", f"Monotonic coord '{name}' not found", name)
            continue
        if _all_finite(coord_arrays[name]) is False:
            continue
        result = _monotonic(coord_arrays[name])
        if result is False:
            issue("error", f"Coord '{name}' is not monotonic increasing", name)
        elif result is None:
            issue(
                "warning", f"Monotonic check requires a 1D numeric or datetime coord '{name}'", name
            )

    # The geometry adapter explicitly defines vertices/faces as positional
    # indices. Native external IDs and other topology formats need their own
    # existing schema validators; do not guess their indexing conventions.
    if (
        modern
        and str(domain.get("type", "")).lower() == "mesh"
        and {"vertices", "faces"} <= set(fields)
    ):
        v, f = _array(fields["vertices"]), _array(fields["faces"])
        if v is None or f is None or v.ndim != 2 or f.ndim != 2:
            issue("error", "Mesh vertices/faces must be 2D arrays", "faces")
        else:
            integral = (
                f.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
                if torch.is_tensor(f)
                else f.dtype.kind in "iu"
            )
            if not integral:
                issue("error", "Mesh faces must contain integer positional indices", "faces")
            elif _real_range(f) is not None:
                lo, hi = _real_range(f)
                if lo < 0 or hi >= v.shape[0]:
                    issue("error", f"Mesh face index outside [0,{v.shape[0]})", "faces")
    return issues


def assert_valid_physical_sample(*args, **kwargs) -> None:
    """Reject errors; warnings remain inspectable in the validation report."""
    issues = validate_physical_sample(*args, **kwargs)
    errors = [i for i in issues if i.level == "error"]
    if errors:
        msg = "\n".join(f"- {e.message}" for e in errors)
        raise ValueError(f"PhysicalSample validation failed:\n{msg}")
