"""High-level case dataset composition for already discretized simulation fields."""
from dataclasses import dataclass
from .case_manifest import load_manifest, split_cases
from .simulation_fields import read_fields
from .field_preprocessing import Normalizer, prepare_fields
import numpy as np


@dataclass(frozen=True)
class CaseDataset:
    cases: tuple
    fields: dict

    def preprocess(self, *, architecture, targets, coordinates=None, edges=None,
                   physics=None, fractions=(0.7, 0.15, 0.15), seed=0):
        if not targets or isinstance(targets, str):
            raise ValueError("Provide a sequence of target field names")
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
        normalizer = Normalizer.fit([values for _, _, values in raw["train"]])
        prepared = {}
        for name, records in raw.items():
            prepared[name] = tuple(
                dict(prepare_fields(architecture, normalizer.transform(values),
                     coordinates=arrays[coordinates] if coordinates else None,
                     edges=arrays[edges] if edges else None, physics=physics),
                     case_id=case.case_id, geometry_id=case.geometry_id)
                for case, arrays, values in records)
        return PreparedDataset(prepared, normalizer, architecture)


@dataclass(frozen=True)
class PreparedDataset:
    partitions: dict
    normalizer: Normalizer
    architecture: str


def load(manifest, *, fields):
    """Load explicit case associations; simulation arrays are read on preprocess."""
    if not fields:
        raise ValueError("Provide a logical-to-source field mapping")
    return CaseDataset(load_manifest(manifest), dict(fields))
