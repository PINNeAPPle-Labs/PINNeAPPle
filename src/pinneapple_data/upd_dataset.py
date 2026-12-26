"""Hardened UPDDataset wrapper with validation, persistence, and save/load support."""
from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .physical_sample import PhysicalSample
from .serialization import (
    load_hdf5,
    load_manifest,
    load_pt,
    load_zarr,
    save_hdf5,
    save_manifest,
    save_pt,
    save_zarr,
)
from .validators import validate_physical_sample


@dataclass
class UPDDataset:
    """
    Hardened dataset wrapper.

    Features:
      - schema version in manifest
      - validation pass
      - save/load (pt, zarr, hdf5)
    """
    samples: list[PhysicalSample]
    manifest: dict[str, Any] | None = None

    def __post_init__(self):
        """Initialize manifest with default version and count."""
        self.manifest = dict(self.manifest or {})
        self.manifest.setdefault("upd_version", "0.1")
        self.manifest.setdefault("count", len(self.samples))

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> PhysicalSample:
        """Return the sample at the given index."""
        return self.samples[idx]

    def validate(
        self,
        *,
        units_policy: str = "warn",
        required_units: Sequence[str] | None = None,
        ranges: dict[str, tuple[float, float]] | None = None,
        non_negative: Sequence[str] | None = None,
        monotonic_dims: Sequence[str] | None = None,
        raise_on_error: bool = False,
        expected_units: dict[str, str] | None = None,
        time_dims: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """
        Validate all samples and aggregate issues into a report.

        Parameters
        ----------
        units_policy : str, optional
            Policy for units validation ("warn", "strict", "off"). Default is "warn".
        required_units : Optional[Sequence[str]], optional
            Field names that must have units metadata.
        ranges : Optional[Dict[str, Tuple[float, float]]], optional
            Allowed value ranges per field.
        non_negative : Optional[Sequence[str]], optional
            Field names that must be non-negative.
        monotonic_dims : Optional[Sequence[str]], optional
            Coordinate specs that must be monotonic increasing.
        raise_on_error : bool, optional
            If True, raise on any validation error. Default is False.
        expected_units : Optional mapping
            Expected field units, including scale, offset and pressure reference.
        time_dims : Optional sequence
            Explicit coordinate names for strictly increasing time axes.

        Returns
        -------
        Dict[str, Any]
            Report with count, total_errors, total_warnings, and per-sample issues.
        """
        total_errors = 0
        total_warnings = 0
        by_sample: list[dict[str, Any]] = []

        for s in self.samples:
            issues = validate_physical_sample(
                s,
                units_policy=units_policy,
                required_units=required_units,
                ranges=ranges,
                non_negative=non_negative,
                monotonic_dims=monotonic_dims,
                expected_units=expected_units,
                time_dims=time_dims,
            )
            e = sum(1 for i in issues if i.level == "error")
            w = sum(1 for i in issues if i.level == "warning")
            total_errors += e
            total_warnings += w
            if issues:
                by_sample.append(
                    {
                        "sample_id": getattr(s, "sample_id", ""),
                        "errors": [i.message for i in issues if i.level == "error"],
                        "warnings": [i.message for i in issues if i.level == "warning"],
                    }
                )

        report = {
            "count": len(self.samples),
            "total_errors": total_errors,
            "total_warnings": total_warnings,
            "samples": by_sample[:50],  # cap
        }

        if raise_on_error and total_errors > 0:
            raise ValueError(
                f"UPDDataset validation failed: {total_errors} errors. (See report['samples'].)"
            )

        return report

    # -------------------------
    # Persistence
    # -------------------------
    def save(self, path: str, *, format: str = "pt", compress: bool = False) -> None:
        """
        Save the dataset to disk in the specified format.

        Parameters
        ----------
        path : str
            Output path (directory for zarr, file for pt/hdf5).
        format : str, optional
            Format: "pt", "zarr", or "hdf5"/"h5". Default is "pt".
        compress : bool, optional
            For ``format="pt"``, write the payload gzip-compressed. Physics
            datasets are mostly raw float32 arrays, so this typically cuts the
            file several-fold with no loss of precision. Opt-in: the default
            stays an uncompressed ``.pt`` and ``load`` reads either form.
        """
        fmt = format.lower()
        os.makedirs(path if fmt in ("zarr",) else os.path.dirname(path) or ".", exist_ok=True)

        if fmt == "pt":
            save_pt(self.samples, path, compress=compress)
            save_manifest(path + ".manifest.json", self.manifest)
            return

        if fmt == "zarr":
            save_zarr(self.samples, path)
            save_manifest(os.path.join(path, "manifest.json"), self.manifest)
            return

        if fmt in ("hdf5", "h5"):
            save_hdf5(self.samples, path)
            save_manifest(path + ".manifest.json", self.manifest)
            return

        raise ValueError(f"Unknown format '{format}'. Use: pt|zarr|hdf5")

    @staticmethod
    def load(path: str, *, format: str = "pt") -> UPDDataset:
        """
        Load a UPDDataset from disk.

        Parameters
        ----------
        path : str
            Path to the saved dataset.
        format : str, optional
            Format: "pt", "zarr", or "hdf5"/"h5". Default is "pt".

        Returns
        -------
        UPDDataset
            Loaded dataset instance.
        """
        fmt = format.lower()
        if fmt == "pt":
            samples = load_pt(path)
            man_path = path + ".manifest.json"
            manifest = load_manifest(man_path) if os.path.exists(man_path) else {"upd_version": "0.1", "count": len(samples)}
            return UPDDataset(samples=samples, manifest=manifest)

        if fmt == "zarr":
            samples = load_zarr(path)
            man_path = os.path.join(path, "manifest.json")
            manifest = load_manifest(man_path) if os.path.exists(man_path) else {"upd_version": "0.1", "count": len(samples)}
            return UPDDataset(samples=samples, manifest=manifest)

        if fmt in ("hdf5", "h5"):
            samples = load_hdf5(path)
            man_path = path + ".manifest.json"
            manifest = load_manifest(man_path) if os.path.exists(man_path) else {"upd_version": "0.1", "count": len(samples)}
            return UPDDataset(samples=samples, manifest=manifest)

        raise ValueError(f"Unknown format '{format}'. Use: pt|zarr|hdf5")
