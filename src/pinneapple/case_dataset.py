"""High-level case dataset composition for already discretized simulation fields."""

from dataclasses import dataclass, replace

import numpy as np

from .case_manifest import load_manifest, split_cases
from .field_preprocessing import Normalizer, prepare_fields
from .simulation_fields import read_fields


@dataclass(frozen=True)
class CaseDataset:
    cases: tuple
    fields: dict
    qualification: object = None

    def __iter__(self):
        from .simulation_fields import read_case

        for case in self.cases:
            yield read_case(case, fields=self.fields)

    def __len__(self):
        return len(self.cases)

    def audit(self, *, hashes=False):
        from .ingestion_audit import audit

        return audit(self, hashes=hashes)

    def preprocess(
        self,
        *,
        architecture,
        targets,
        coordinates=None,
        edges=None,
        physics=None,
        fractions=(0.7, 0.15, 0.15),
        seed=0,
    ):
        if not targets or isinstance(targets, str):
            raise ValueError("Provide a sequence of target field names")
        hashes = None
        if self.qualification is not None:
            from .case_qualification import require_qualified

            hashes = require_qualified(self, targets=targets, coordinates=coordinates, edges=edges)
        partitions = split_cases(self.cases, fractions=fractions, seed=seed)
        raw = {}
        for name, cases in partitions.items():
            raw[name] = []
            for case in cases:
                arrays = read_fields(case.simulation, fields=self.fields)
                channels = [np.asarray(arrays[key]) for key in targets]
                # Each target must explicitly include a final channel dimension.
                if any(x.ndim < 2 for x in channels):
                    raise ValueError("Targets must include a final channel dimension")
                values = np.concatenate(channels, axis=-1)
                raw[name].append((case, arrays, values))
        if hashes is not None:
            # Detect changes between admission and loading, before normalization.
            if hashes != require_qualified(self, targets=targets, coordinates=coordinates, edges=edges):
                raise ValueError("Case evidence changed during input loading")
        normalizer = Normalizer.fit([values for _, _, values in raw["train"]])
        prepared = {}
        for name, records in raw.items():
            prepared[name] = tuple(
                dict(
                    prepare_fields(
                        architecture,
                        normalizer.transform(values),
                        coordinates=arrays[coordinates] if coordinates else None,
                        edges=arrays[edges] if edges else None,
                        physics=physics,
                    ),
                    case_id=case.case_id,
                    geometry_id=case.geometry_id,
                )
                for case, arrays, values in records
            )
        result = PreparedDataset(prepared, normalizer, architecture)
        if hashes is not None:
            from .case_qualification import bind_prepared

            result = replace(result, admission=bind_prepared(
                result, self, targets=targets, coordinates=coordinates, edges=edges,
                hashes=hashes))
        return result


@dataclass(frozen=True)
class PreparedDataset:
    partitions: dict
    normalizer: Normalizer
    architecture: str
    admission: object = None


def load(
    manifest=None,
    *,
    fields,
    geometry=None,
    simulations=None,
    geometry_key=None,
    simulation_key=None,
    qualification=None,
):
    """Load a manifest or strictly paired file globs, without reading field arrays."""
    if not fields:
        raise ValueError("Provide a logical-to-source field mapping")
    if manifest is not None:
        if any(v is not None for v in (geometry, simulations, geometry_key, simulation_key)):
            raise ValueError("Choose manifest or glob pairing")
        cases = load_manifest(manifest)
    else:
        if geometry is None or simulations is None:
            raise ValueError("Provide both geometry and simulations")
        from .case_discovery import discover

        cases = discover(
            geometry, simulations, geometry_key=geometry_key, simulation_key=simulation_key
        )
    return CaseDataset(cases, dict(fields), qualification)
