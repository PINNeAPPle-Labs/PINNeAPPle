"""PhysicalSample dataclass and training bridge for UPD-aligned physical data."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import xarray as xr


@dataclass
class PhysicalSample:
    """
    Unified Physical Sample (UPD-aligned) used across Pinneapple.

    This structure serves as a standardized container for physical data
    used in modeling, simulation, and PINN training workflows.

    Attributes
    ----------
    state : xr.Dataset or Dict[str, Any]
        Core physical state representation. Preferably an xarray.Dataset
        for structured grid data, or a dict-like structure for other formats.
    geometry : Optional[Any]
        Optional geometry asset describing spatial structure.
    schema : Dict[str, Any]
        Governing equations, boundary/initial conditions, forcing terms,
        unit policies, and related metadata.
    domain : Dict[str, Any]
        Domain interpretation metadata (grid, mesh, graph, points, etc.).
    provenance : Dict[str, Any]
        Lineage metadata including identifiers, source, tiling,
        time span, and other traceability information.
    extras : Dict[str, Any]
        Extensible container for additional artifacts such as
        feature caches, mesh labels, SDFs, etc.
    """
    state: xr.Dataset | dict[str, Any]
    geometry: Any | None = None
    schema: dict[str, Any] = field(default_factory=dict)
    domain: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)

    # -------------------------
    # Domain helpers
    # -------------------------
    def domain_type(self) -> str:
        """
        Infer the domain type of this sample.

        Returns
        -------
        str
            Lowercase domain type string. Defaults to "grid"
            if state is an xarray.Dataset and no explicit type is set.
        """
        t = (self.domain or {}).get("type")
        if t:
            return str(t).lower()
        return "grid" if isinstance(self.state, xr.Dataset) else "unknown"

    def is_grid(self) -> bool:
        """
        Check if the sample represents structured grid data.

        Returns
        -------
        bool
            True if domain type is "grid".
        """
        return self.domain_type() == "grid"

    def is_mesh(self) -> bool:
        """
        Check if the sample represents mesh-based data.

        Returns
        -------
        bool
            True if domain type is "mesh".
        """
        return self.domain_type() == "mesh"

    def is_graph(self) -> bool:
        """
        Check if the sample represents graph-based data.

        Returns
        -------
        bool
            True if domain type is "graph".
        """
        return self.domain_type() == "graph"

    # -------------------------
    # Introspection
    # -------------------------
    def list_variables(self) -> list[str]:
        """
        List available physical variables in the state.

        Returns
        -------
        list[str]
            Variable names extracted from state.
        """
        if isinstance(self.state, xr.Dataset):
            return list(self.state.data_vars)
        if isinstance(self.state, dict):
            return [str(k) for k in self.state.keys()]
        return []

    def summary(self) -> dict[str, Any]:
        """
        Generate a structured summary of this PhysicalSample.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing domain type, geometry presence,
            schema keys, provenance keys, extras keys,
            and state structure information.
        """
        out = {
            "domain_type": self.domain_type(),
            "has_geometry": self.geometry is not None,
            "schema_keys": sorted(list(self.schema.keys())),
            "provenance_keys": sorted(list(self.provenance.keys())),
            "extras_keys": sorted(list(self.extras.keys())),
        }
        if isinstance(self.state, xr.Dataset):
            out["state"] = {
                "coords": list(self.state.coords),
                "dims": {k: int(v) for k, v in self.state.sizes.items()},
                "vars": list(self.state.data_vars),
            }
        else:
            out["state"] = {"type": type(self.state).__name__, "vars": self.list_variables()}
        return out

    # -------------------------
    # Training bridge
    # -------------------------
    def to_train_dict(
        self,
        *,
        x_vars: Iterable[str],
        y_vars: Iterable[str] | None = None,
        coords: Iterable[str] | None = None,
        time_dim: str | None = None,
        expected_units: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Build a paired training dictionary without silent axis or data corruption.

        Xarray fields must index the same named dimensions. The dimensions of
        the first input define the common order (with time_dim first, if
        present); other fields are transposed by name, never broadcast or
        interpolated. Dictionary arrays keep their supplied positional order.
        Explicit requested coordinates must exist. The integrity gate rejects
        nonfinite selected data, invalid time axes and explicit failed solver
        provenance. Optional expected_units requires exact declared units
        without conversions. This is not a physical validation.
        """
        import numpy as np

        from .validators import (
            _all_finite,
            _array,
            _monotonic,
            _numeric,
            assert_valid_physical_sample,
        )

        x_vars = list(x_vars)
        y_vars = list(y_vars) if y_vars is not None else []
        requested = list(coords) if coords is not None else []
        if not x_vars:
            raise ValueError("x_vars must contain at least one input")
        names = list(dict.fromkeys(x_vars + y_vars))
        state = self.state
        if isinstance(state, xr.Dataset):
            for name in names:
                if name not in state:
                    raise KeyError(f"Training variable '{name}' not found")
            for name in requested:
                if name not in state.coords:
                    raise KeyError(f"Requested coordinate '{name}' not found")
            order = tuple(state[x_vars[0]].dims)
            if time_dim and time_dim in order:
                if time_dim not in state.coords:
                    raise ValueError(f"Time dimension '{time_dim}' has no actual coordinate")
                order = (time_dim, *(d for d in order if d != time_dim))
            for name in names:
                dims = state[name].dims
                if len(dims) != len(order) or set(dims) != set(order):
                    raise ValueError(
                        f"Training variable '{name}' has dimensions {dims}, expected {order}; "
                        "explicitly align the physical domains before stacking"
                    )
            assert_valid_physical_sample(
                self,
                units_policy="strict",
                selected_fields=names,
                expected_units=expected_units,
                time_dims=("time", "t", time_dim) if time_dim else None,
            )

            def stack(vars_):
                values = []
                for name in vars_:
                    actual = _array(state[name].transpose(*order))
                    if not _numeric(actual) or actual.size == 0:
                        raise ValueError(
                            f"Training variable '{name}' must be a nonempty numeric array"
                        )
                    values.append(actual)
                return np.stack(values, axis=-1)

            c = {}
            for name in requested:
                da = state.coords[name]
                dims = tuple(d for d in order if d in da.dims)
                c[name] = da.transpose(*dims).data if set(dims) == set(da.dims) else da.data
        elif isinstance(state, dict):
            from collections.abc import Mapping

            coord_map = (self.domain or {}).get("coords", {})
            coord_map = coord_map if isinstance(coord_map, Mapping) else {}
            for name in names:
                if name not in state:
                    raise KeyError(f"Training variable '{name}' not found")
            c = {}
            for name in requested:
                if name in coord_map:
                    c[name] = coord_map[name]
                elif name in state:
                    c[name] = state[name]
                else:
                    raise KeyError(f"Requested coordinate '{name}' not found")
            selected = list(dict.fromkeys(names + [k for k in c if k not in coord_map]))
            assert_valid_physical_sample(
                self,
                units_policy="strict",
                selected_fields=selected,
                expected_units=expected_units,
                time_dims=("time", "t", time_dim) if time_dim else None,
            )
            for name, val in c.items():
                array = _array(val)
                if _all_finite(array) is False:
                    raise ValueError(f"Requested coordinate '{name}' contains nonfinite values")
                is_time = name == time_dim or (
                    str((self.domain or {}).get("type", "")).lower() == "grid" and name in {"time", "t"}
                )
                if is_time and _monotonic(array, strict=True) is not True:
                    raise ValueError(f"Time coord '{name}' must be 1D and strictly increasing")

            def stack(vars_):
                import torch

                values = [_array(state[name]) for name in vars_]
                for name, val in zip(vars_, values, strict=True):
                    size = (
                        val.numel()
                        if torch.is_tensor(val)
                        else (val.size if val is not None else 0)
                    )
                    if not _numeric(val) or not size:
                        raise ValueError(
                            f"Training variable '{name}' must be a nonempty numeric array"
                        )
                if any(torch.is_tensor(val) for val in values):
                    if not all(torch.is_tensor(val) for val in values):
                        raise TypeError(
                            "Cannot implicitly mix Torch tensors and NumPy arrays in one training stack"
                        )
                    return torch.stack(values, dim=-1)
                return np.stack(values, axis=-1)
        else:
            raise TypeError("state must be xr.Dataset or dict")

        x = stack(x_vars)
        y = stack(y_vars) if y_vars else None
        if y is not None and isinstance(state, dict):
            # Dicts have no named axes; reject a mismatched row count without
            # guessing how different trailing component shapes should align.
            if (x.shape[:-1] and y.shape[:-1] and x.shape[0] != y.shape[0]) or (
                bool(x.shape[:-1]) != bool(y.shape[:-1])
            ):
                raise ValueError(
                    "Input and target row counts differ; explicitly align data before training"
                )
        out = {
            "x": x,
            "coords": c,
            "schema": self.schema,
            "domain": self.domain,
            "provenance": self.provenance,
            "geometry": self.geometry,
        }
        if y is not None:
            out["y"] = y
        return out

    @property
    def sample_id(self) -> str:
        return str((self.provenance or {}).get("sample_id", ""))