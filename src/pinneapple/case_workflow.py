"""High-level orchestration for explicitly discretized case datasets."""

from dataclasses import dataclass

from .case_benchmark import benchmark_prepared
from .native_training_adapter import NativeScalarAdapter
from .spatial_training_adapter import SpatialAdapter
from .training_contract import fit_prepared


@dataclass(frozen=True)
class CaseWorkflow:
    targets: tuple
    inputs: dict | None = None
    graph_features: object = None
    coordinates: str | None = None
    edges: str | None = None
    physics: object = None
    grid_shape: tuple = ()
    shared_coords: object = None
    split_seed: int = 0
    device: str = "cpu"

    def prepare(self, data, architecture):
        representation = {"deeponet": "pinn", "deeponet_hybrid": "pinn", "mlp": "fno"}.get(
            architecture, architecture
        )
        physics = self.physics
        if architecture == "deeponet" and physics is None:
            physics = {"representation_only": True}
        return data.preprocess(
            architecture=representation,
            targets=self.targets,
            coordinates=self.coordinates,
            edges=self.edges,
            physics=physics,
            seed=self.split_seed,
        )

    def adapter(self, architecture, prepared):
        if architecture in ("gnn", "unet"):
            inputs = self.inputs
            if architecture == "gnn" and self.graph_features is not None:
                if inputs is not None:
                    raise ValueError("Choose explicit inputs or graph_features, not both")
                inputs = {
                    row["case_id"]: self.graph_features(row["coordinates"], row["edges"])
                    for rows in prepared.partitions.values()
                    for row in rows
                }
            if inputs is None:
                raise ValueError("Explicit inputs or compatible graph features required")
            adapter = SpatialAdapter(architecture, inputs=inputs, device=self.device)
            adapter.graph_features = self.graph_features if architecture == "gnn" else None
            return adapter
        return NativeScalarAdapter(
            architecture,
            case_inputs=self.inputs,
            normalizer=prepared.normalizer,
            grid_shape=self.grid_shape,
            coords=self.shared_coords,
            pde=self.physics,
        )

    def fit(self, data, *, architecture, seed=0, budget_seconds=60.0):
        prepared = self.prepare(data, architecture)
        from .surrogate_model import SurrogateModel

        from .case_qualification import enforce_admission

        enforce_admission(prepared)
        adapter = self.adapter(architecture, prepared)
        result = fit_prepared(prepared, adapter=adapter, seed=seed, budget_seconds=budget_seconds)
        return SurrogateModel(architecture, result.model, adapter, prepared, result.metrics, seed)

    def benchmark(
        self,
        data,
        *,
        architectures,
        seeds=(0, 1, 2),
        budget_seconds=60.0,
        verification_cases=None,
        required_gates=("accuracy", "boundary", "residual"),
        verification_options=None,
    ):
        names = tuple(architectures)
        if not names or len(set(names)) != len(names):
            raise ValueError("Unique architectures required")
        datasets = {name: self.prepare(data, name) for name in names}
        from .case_qualification import enforce_admission

        def make_adapter(name, prepared):
            enforce_admission(prepared)
            return self.adapter(name, prepared)

        factories = {
            name: (lambda prepared, name=name: make_adapter(name, prepared)) for name in names
        }

        for prepared in datasets.values():
            enforce_admission(prepared)
        return benchmark_prepared(
            datasets,
            adapter_factories=factories,
            seeds=seeds,
            budget_seconds=budget_seconds,
            verification_cases=verification_cases,
            required_gates=required_gates,
            verification_options=verification_options,
        )
