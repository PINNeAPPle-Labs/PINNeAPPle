"""The Mixing Tank pack: read it, fit a POD-ROM on it, and answer a case the way the benchmark scores it.

Mixing Tank is the one problem on aiphysics.org the instruction file routes through the BYOM plugin layout instead of an
exported training job. The data is small enough to do that here end to end: 225 training cases, one shared 4,096-node
surface, a density field in kg/m3 as the only scored output, heavy-fluid proportion ``mu`` and time ``t`` as the only
inputs, and no scalar at all.

What this module holds:

``read_pack``   the published archive's own layout (``training.csv``, ``cases/<case>/case_data.vtp``,
                ``case_meta.yml``), read into arrays and checked against the metadata it carries;
``MixingTankROM``  a POD-ROM with a registration on the (proportion, time) grid: the coefficients of a case are
                interpolated between the two bracketing times of each bracketing proportion and then across
                proportion, which is what the grid's shape offers and nothing more;
``apply_guards``  the two guards the instruction file asks a POD-ROM to run before it writes the field -- the
                physical interval of a two-fluid mixture, and the node that is void in every case;
``score``       the platform's two published numbers, computed the way ``/docs/evaluation-protocol`` defines them.

Two facts this data settles and the published pages do not: one node (index 464 of the shared sample, at
``(0.188, -0.006, 0.375)``) is 0 kg/m3 in every one of the 225 cases -- a void node, not a fluid one -- and the
volume-weighted mean of the fluid nodes is *not* exactly ``1000 + 150*mu`` (it runs 5 to 10 kg/m3 above it), so the
guard clips to the physical interval and restores the void node instead of imposing an equal-mean law the data does not
satisfy. Both are reported rather than smoothed away.

    from pinneapple_arena.aiphysics.mixingtank import read_pack, MixingTankROM, score

    pack = read_pack("mixingtank-scenario-holdout-train-v1")   # 225 x 4096, 4096 nodes, mu and t per case
    rom = MixingTankROM.fit(pack)
    field = rom.predict(mu=0.45, t=7.0)                         # registered, guarded, void node restored
    print(rom.leave_one_out(pack))                              # rel-L2 and Density R2 on the interior grid
"""
from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["CasePack", "MixingTankROM", "PackError", "read_pack", "apply_guards", "score", "rel_l2",
           "LIGHT_DENSITY", "HEAVY_DENSITY", "PACK_URL"]

#: The two fluids' densities, as the pack's README and the platform's page state them.
LIGHT_DENSITY = 1000.0
HEAVY_DENSITY = 1150.0

PACK_URL = "https://aiphysics-public-datasets-prod.s3.us-east-2.amazonaws.com/mixingtank/scenario-holdout-train-v1.tar.gz"
BENCHMARK_ID = "mixingtank-scenario-holdout"


class PackError(ValueError):
    """The directory is not the pack's layout, or a case disagrees with the metadata it ships with."""


def _read_vtp_points_and_field(path: Path, field: str) -> tuple[np.ndarray, np.ndarray]:
    """(points, field) from a PolyData VTP, through pyvista (the ``pyvista`` extra; meshio does not read .vtp)."""
    try:
        import pyvista  # noqa: PLC0415 - optional extra, imported only when a pack is read
    except ImportError as error:  # pragma: no cover - exercised by the environment, not by a test
        raise PackError("reading the pack's case_data.vtp needs pyvista: pip install 'pinneapple[pyvista]'") from error
    try:
        mesh = pyvista.read(str(path))
    except Exception as error:  # pyvista raises its own reader errors
        raise PackError(f"cannot read {path}: {error}") from error
    if field not in mesh.point_data:
        raise PackError(f"{path} carries point data {list(mesh.point_data)} with no {field!r}")
    return np.asarray(mesh.points, dtype=float), np.asarray(mesh.point_data[field], dtype=float).reshape(-1)


@dataclass(frozen=True)
class CasePack:
    """The training split as arrays: one row per case, one column per node of the shared sample."""
    root: Path
    case_ids: tuple[str, ...]
    fields: np.ndarray               # (cases, nodes)
    inputs: dict[str, np.ndarray]    # "mu" and "t", one value per case
    points: np.ndarray               # (nodes, 3), identical in every case (checked on read)
    constant_nodes: np.ndarray       # nodes whose value never changes across the split (the void node)
    constant_values: np.ndarray
    sources: tuple[str, ...] = dataclass_field(default_factory=tuple)

    @property
    def n_cases(self) -> int:
        return int(self.fields.shape[0])

    @property
    def n_nodes(self) -> int:
        return int(self.fields.shape[1])

    @property
    def proportions(self) -> tuple[float, ...]:
        return tuple(sorted({round(float(m), 6) for m in self.inputs["mu"]}))

    @property
    def fluid_nodes(self) -> np.ndarray:
        mask = np.ones(self.n_nodes, dtype=bool)
        mask[self.constant_nodes] = False
        return np.flatnonzero(mask)

    def as_dict(self) -> dict[str, Any]:
        return {"root": str(self.root), "cases": self.n_cases, "nodes": self.n_nodes,
                "proportions": list(self.proportions), "constant_nodes": self.constant_nodes.tolist(),
                "t_range": [float(self.inputs["t"].min()), float(self.inputs["t"].max())],
                "field_range": [float(self.fields.min()), float(self.fields.max())],
                "sources": list(self.sources)}


def read_pack(root: str | Path, *, field: str = "density", check_geometry: bool = True) -> CasePack:
    """Read the published training export into arrays, checking it against the metadata it carries.

    ``training.csv`` lists ``case_path,mu,t``; every case's ``case_meta.yml`` repeats ``global_values.mu`` and
    ``global_values.t``. A disagreement is an error, not a warning: the case ids encode the proportion and the frame the
    platform sampled, and a silent mismatch between a row and its field would be scored as model error.
    """
    directory = Path(root)
    index = directory / "training.csv"
    if not index.is_file():
        raise PackError(f"{directory} has no training.csv; it is not the published training export")
    try:
        import yaml  # noqa: PLC0415 - optional at import time, present with the arena extra
    except ImportError as error:  # pragma: no cover
        raise PackError("reading case_meta.yml needs pyyaml: pip install pyyaml") from error

    rows = list(csv.DictReader(index.open(encoding="utf-8")))
    if not rows:
        raise PackError(f"{index} is empty")
    case_ids: list[str] = []
    mus: list[float] = []
    times: list[float] = []
    fields: list[np.ndarray] = []
    points: np.ndarray | None = None
    for row in rows:
        case_dir = directory / row["case_path"]
        meta_path = case_dir / "case_meta.yml"
        if not meta_path.is_file():
            raise PackError(f"{case_dir} has no case_meta.yml")
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
        declared = meta.get("global_values") or {}
        for key, given in (("mu", row["mu"]), ("t", row["t"])):
            if key in declared and not np.isclose(float(declared[key]), float(given), atol=1e-9):
                raise PackError(f"{case_dir}: training.csv says {key}={given} and case_meta.yml says {declared[key]}")
        mesh_fields = (meta.get("mesh") or {}).get("fields") or []
        if mesh_fields and field not in mesh_fields:
            raise PackError(f"{case_dir} declares fields {mesh_fields}, not {field!r}")
        case_points, values = _read_vtp_points_and_field(case_dir / "case_data.vtp", field)
        if points is None:
            points = case_points
        elif check_geometry and (case_points.shape != points.shape or not np.allclose(case_points, points)):
            raise PackError(f"{case_dir}: the mesh is not the shared sample (the platform scores one fixed 4,096-node "
                            "mesh); set check_geometry=False to read it anyway")
        if values.size != case_points.shape[0]:
            raise PackError(f"{case_dir}: {values.size} values for {case_points.shape[0]} points")
        case_ids.append(row["case_path"].rstrip("/").split("/")[-1])
        mus.append(float(row["mu"]))
        times.append(float(row["t"]))
        fields.append(values)
    sizes = {values.size for values in fields}
    if len(sizes) != 1:
        raise PackError(f"the cases do not share one node count ({sorted(sizes)}); the platform scores a single fixed "
                        "mesh, so a split of mixed meshes cannot be read as one pack")
    values_array = np.stack(fields)
    spread = values_array.max(axis=0) - values_array.min(axis=0)
    constant_nodes = np.flatnonzero(spread <= 1e-12)
    return CasePack(
        root=directory, case_ids=tuple(case_ids), fields=values_array,
        inputs={"mu": np.array(mus), "t": np.array(times)}, points=np.asarray(points, dtype=float),
        constant_nodes=constant_nodes, constant_values=values_array[0, constant_nodes],
        sources=(PACK_URL, "https://aiphysics.org/docs/evaluation-protocol"),
    )


def apply_guards(field_values: np.ndarray, *, constant_nodes: Sequence[int] = (),
                 constant_values: Sequence[float] = (), light: float = LIGHT_DENSITY,
                 heavy: float = HEAVY_DENSITY) -> tuple[np.ndarray, dict[str, Any]]:
    """Clip a density field to the physical interval and restore the nodes that are constant in every case.

    Returns the guarded field and a record of what the guard changed -- how many nodes were clipped low or high and
    what the volume-weighted mean was before and after -- so a submission can say it ran them and what they cost.
    """
    values = np.array(field_values, dtype=float, copy=True)
    before = float(values.mean()) if values.size else float("nan")
    fluid = np.ones(values.shape, dtype=bool)
    fluid[list(constant_nodes)] = False          # a void node is not fluid: clipping it would be the guard's error
    low = float(np.sum(fluid & (values < light)))
    high = float(np.sum(fluid & (values > heavy)))
    np.clip(values, light, heavy, out=values)
    for index, value in zip(constant_nodes, constant_values, strict=False):
        values[int(index)] = float(value)
    return values, {"clipped_low": low, "clipped_high": high, "mean_before": before,
                    "mean_after": float(values.mean()) if values.size else float("nan"),
                    "restored_nodes": [int(i) for i in constant_nodes]}


def rel_l2(prediction: np.ndarray, truth: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """The platform's rel-L2 per case: ``||p - t|| / ||t - reference||``, unweighted, over nodes.

    ``reference`` is the per-node mean of the *training* split (``rho_bar_train``), which is what makes the number a
    skill score and not a norm of the field.
    """
    difference = np.asarray(prediction, dtype=float) - np.asarray(truth, dtype=float)
    centred = np.asarray(truth, dtype=float) - np.asarray(reference, dtype=float)
    if difference.ndim == 1:
        return float(np.linalg.norm(difference) / np.linalg.norm(centred))
    return np.linalg.norm(difference, axis=1) / np.linalg.norm(centred, axis=1)


def score(prediction: np.ndarray, truth: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """The two published numbers: rel-L2 averaged over cases (the ranking metric) and one Density R2 over all of them."""
    rel = rel_l2(prediction, truth, reference)
    rel = np.atleast_1d(rel)
    residual = np.asarray(prediction, dtype=float) - np.asarray(truth, dtype=float)
    total = np.asarray(truth, dtype=float) - np.asarray(truth, dtype=float).mean()
    return {
        "rel_l2_mean": float(rel.mean()), "rel_l2_median": float(np.median(rel)),
        "rel_l2_p95": float(np.percentile(rel, 95)), "rel_l2_max": float(rel.max()),
        "density_r2": float(1.0 - np.sum(residual ** 2) / np.sum(total ** 2)),
    }


@dataclass
class MixingTankROM:
    """A POD-ROM registered on the (proportion, time) grid, with the two guards applied on the way out.

    ``fit`` centres the snapshots on their per-node mean, keeps the modes that carry ``energy`` of the variance, and
    stores the coefficients of every training case on the grid. ``predict`` interpolates the coefficients linearly in
    time between the two bracketing frames of each of the two bracketing proportions, then linearly across proportion.
    The model therefore extrapolates linearly in proportion outside the trained range and refuses nothing, which is why
    :meth:`covered` exists: a caller can ask whether a case is inside the grid before believing the answer.
    """
    mean: np.ndarray
    basis: np.ndarray                    # (nodes, modes)
    coefficients: np.ndarray             # (proportions, n_frames, modes)
    proportions: np.ndarray              # (proportions,)
    frame_times: np.ndarray              # (proportions, n_frames)
    constant_nodes: np.ndarray
    constant_values: np.ndarray
    points: np.ndarray | None = None       # (nodes, 3) of the sample the modes were built on, for placing a new mesh
    explained: float = 0.0                 # fraction of the snapshots' variance the kept modes carry
    light: float = LIGHT_DENSITY
    heavy: float = HEAVY_DENSITY

    @classmethod
    def fit(cls, pack: CasePack, *, energy: float = 0.99) -> MixingTankROM:
        proportions = np.array(pack.proportions, dtype=float)
        mu = pack.inputs["mu"]
        times = pack.inputs["t"]
        frames = [np.sort(times[np.isclose(mu, proportion)]) for proportion in proportions]
        if len({len(f) for f in frames}) != 1:
            raise PackError("the ROM needs the same number of frames at every proportion; the pack has "
                            f"{[len(f) for f in frames]}")
        mean = pack.fields.mean(axis=0)
        snapshots = pack.fields - mean
        _, singular, vt = np.linalg.svd(snapshots, full_matrices=False)
        cumulative = np.cumsum(singular ** 2) / np.sum(singular ** 2)
        modes = int(np.searchsorted(cumulative, energy) + 1)
        basis = vt[:modes].T
        coefficients = np.empty((proportions.size, len(frames[0]), modes))
        for i, proportion in enumerate(proportions):
            selected = np.where(np.isclose(mu, proportion))[0]
            selected = selected[np.argsort(times[selected])]
            coefficients[i] = (pack.fields[selected] - mean) @ basis
        return cls(mean=mean, basis=basis, coefficients=coefficients, proportions=proportions,
                   frame_times=np.array(frames), constant_nodes=pack.constant_nodes,
                   constant_values=pack.constant_values, points=pack.points,
                   explained=float(cumulative[modes - 1]))

    @property
    def modes(self) -> int:
        return int(self.basis.shape[1])

    def covered(self, mu_value: float, t_value: float) -> bool:
        """Whether the case lies inside the trained grid, so its answer is an interpolation and not an extrapolation."""
        inside_mu = self.proportions[0] <= mu_value <= self.proportions[-1]
        inside_t = all(f[0] <= t_value <= f[-1] for f in self.frame_times)
        return bool(inside_mu and inside_t)

    def _bracket(self, axis: np.ndarray, value: float) -> tuple[int, int, float]:
        if value <= axis[0]:
            return 0, min(1, axis.size - 1), 0.0
        if value >= axis[-1]:
            return max(axis.size - 2, 0), axis.size - 1, 1.0
        high = int(np.searchsorted(axis, value))
        low = high - 1
        return low, high, float((value - axis[low]) / (axis[high] - axis[low]))

    def _time_coefficients(self, index: int, t_value: float, exclude: tuple[int, int] | None) -> np.ndarray:
        """The coefficients at one proportion and a time, interpolated across the frames of that proportion.

        A shape-preserving cubic (PCHIP) through the frames when a proportion keeps three or more of them (all but the
        case's own, under leave-one-out), linear otherwise; the time is clamped to the trained range, so a time outside
        it repeats the nearest frame instead of extrapolating a curve nobody measured. PCHIP rather than a natural
        spline because the field is bounded by the two fluids: a natural spline overshoots below 1000 kg/m3 at hundreds
        of nodes between frames, and the guard would have to clip them back.
        """
        times = self.frame_times[index]
        coefficients = self.coefficients[index]
        if exclude is not None and exclude[0] == index:
            keep = [k for k in range(times.size) if k != int(exclude[1])]
            times, coefficients = times[keep], coefficients[keep]
        clamped = float(np.clip(t_value, times[0], times[-1]))
        if times.size >= 3:
            from scipy.interpolate import PchipInterpolator  # noqa: PLC0415 - scipy is a base dependency
            return PchipInterpolator(times, coefficients, axis=0)(clamped)
        weight = 0.0 if times.size == 1 else (clamped - times[0]) / (times[1] - times[0])
        return (1 - weight) * coefficients[0] + weight * coefficients[-1]

    def coefficients_at(self, mu_value: float, t_value: float,
                        exclude: tuple[int, int] | None = None) -> np.ndarray:
        """The registered coefficients at a case: cubic in time at each bracketing proportion, linear in proportion."""
        i_lo, i_hi, a = self._bracket(self.proportions, mu_value)
        total = np.zeros(self.modes)
        for index, weight in ((i_lo, 1 - a), (i_hi, a)):
            if weight == 0.0:
                continue
            total = total + weight * self._time_coefficients(index, t_value, exclude)
        return total

    def predict(self, mu_value: float, t_value: float, *, guards: bool = True) -> np.ndarray:
        """The density field for one case, in kg/m3, on the shared sample's nodes."""
        values = self.mean + self.coefficients_at(float(mu_value), float(t_value)) @ self.basis.T
        if not guards:
            return values
        guarded, _ = apply_guards(values, constant_nodes=self.constant_nodes,
                                  constant_values=self.constant_values, light=self.light, heavy=self.heavy)
        return guarded

    def predict_case(self, mu_value: float, t_value: float) -> tuple[np.ndarray, dict[str, Any]]:
        """The field and the guard's record, for a submission that has to report what it ran."""
        values = self.mean + self.coefficients_at(float(mu_value), float(t_value)) @ self.basis.T
        return apply_guards(values, constant_nodes=self.constant_nodes, constant_values=self.constant_values,
                            light=self.light, heavy=self.heavy)

    def leave_one_out(self, pack: CasePack) -> dict[str, Any]:
        """Interior-grid error, every case predicted from the four grid points around it and never from itself.

        The basis and the coefficients come from the whole split, so what this measures is the *registration* -- the
        interpolation between proportions and frames, with the case's own grid node withheld -- and the projection
        error is reported beside it, so the two can be told apart.
        """
        mu = pack.inputs["mu"]
        times = pack.inputs["t"]
        reference = pack.fields.mean(axis=0)
        rows: list[int] = []
        predictions: list[np.ndarray] = []
        for i, (proportion, when) in enumerate(zip(mu, times, strict=True)):
            if not self._interior(proportion, when):
                continue
            rows.append(i)
            exclude = self._grid_node(proportion, when)
            predictions.append(self.mean + self.coefficients_at(proportion, when, exclude=exclude) @ self.basis.T)
        if not rows:
            raise PackError("no case lies away from the edge of the grid; the leave-one-out needs interior cases")
        predicted = np.stack(predictions)
        truth = pack.fields[np.array(rows)]
        projection = self.mean + (truth - self.mean) @ self.basis @ self.basis.T
        return {
            "n_cases": len(rows),
            "registration": score(predicted, truth, reference),
            "projection": score(projection, truth, reference),
            "projection_rel_l2_all": float(np.mean(rel_l2(self.mean + (pack.fields - self.mean) @ self.basis
                                                           @ self.basis.T, pack.fields, reference))),
            "modes": self.modes,
            "explained_energy": self.explained,
        }

    def _interior(self, mu_value: float, t_value: float) -> bool:
        """Whether the case lies away from the edge of the grid, where a leave-one-out is an interpolation."""
        proportions, times = self.proportions, self.frame_times
        return bool(proportions[0] < mu_value < proportions[-1]
                    and all(times[index][0] < t_value < times[index][-1] for index in (0, proportions.size - 1)))

    def _grid_node(self, mu_value: float, t_value: float) -> tuple[int, int] | None:
        """The (proportion index, frame index) a training case occupies, when it sits exactly on the grid."""
        matches = np.flatnonzero(np.isclose(self.proportions, mu_value, atol=1e-9))
        if matches.size == 0:
            return None
        index = int(matches[0])
        frames = np.flatnonzero(np.isclose(self.frame_times[index], t_value, atol=1e-6))
        return (index, int(frames[0])) if frames.size else None

    def save(self, path: str | Path, **extra: Any) -> Path:
        """Write the registration and its arrays to an ``.npz`` the plugin loads at inference time."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if self.points is None:
            raise PackError("this ROM has no sample coordinates; it was built without a pack, so a new mesh cannot be "
                            "placed on it")
        np.savez_compressed(out, mean=self.mean, basis=self.basis, coefficients=self.coefficients,
                            proportions=self.proportions, frame_times=self.frame_times, points=self.points,
                            constant_nodes=self.constant_nodes, constant_values=self.constant_values,
                            explained=np.array([self.explained]), light=np.array([self.light]),
                            heavy=np.array([self.heavy]), **extra)
        return out

    @classmethod
    def load(cls, path: str | Path) -> MixingTankROM:
        with np.load(Path(path)) as data:
            return cls(mean=data["mean"], basis=data["basis"], coefficients=data["coefficients"],
                       proportions=data["proportions"], frame_times=data["frame_times"],
                       constant_nodes=data["constant_nodes"], constant_values=data["constant_values"],
                       points=data["points"] if "points" in data else None,
                       explained=float(data["explained"][0]) if "explained" in data else 0.0,
                       light=float(data["light"][0]), heavy=float(data["heavy"][0]))
