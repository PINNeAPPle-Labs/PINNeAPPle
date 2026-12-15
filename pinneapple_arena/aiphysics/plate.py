"""The NAFEMS plate with hole (D1–D6): the pack, and a stress field built from a formula plus a learned correction.

The plate is the structural problem on aiphysics.org: a rectangular plate with a central circular hole under uniaxial
tension, scored on the principal-stress field ``S_Principal_Max`` over the holdout mesh and on two scalars, the peak
stress ``peak_S1_MPa`` and (D1–D4 only) the measured concentration ``Ktn_measured``.

Two things decided the shape of this module, both measured on the real D1 pack rather than assumed:

* **the peak is a formula**. The Howland/Peterson net-section concentration
  ``Kt = 3 - 3.14(d/W) + 3.667(d/W)^2 - 1.527(d/W)^3`` times ``sigma_net = F/((W-d)*t)`` reproduces the published
  ``peak_S1_MPa`` within 4.04 % over the 19 cases, with a systematic +2.1 % bias that one constant recorded from the
  pack removes (1.91 % worst case, 0.58 % mean);
* **the field is geometry, not an analytic solution**. Kirsch's exact field for an infinite plate scores a mean
  `S1 R²` of 0.76 on the same cases (and negative on one), because a finite plate with a hole of ``d/W = 0.8`` is not
  an infinite plate. A short basis in ``a/r`` and the second angular harmonic, whose coefficients are fitted per case
  and then regressed on ``d/W`` across cases, reaches 0.909 mean (0.78 worst) leaving each case out.

So the model reports the peak from the calibrated formula and the field from the fitted basis, and says so: the two
numbers come from different places on purpose, and :meth:`PlateStressModel.leave_one_out` reports both errors rather
than pretending one construction produced them.

    from pinneapple_arena.aiphysics.plate import read_pack, PlateStressModel

    pack = read_pack("plate-with-hole-nafems-d1-train-v1")
    model = PlateStressModel.fit(pack)                  # records the calibration from this pack
    field, peak, kt = model.predict(d_mm=170.0, t_mm=5.0, W_mm=300.0, F_N=100000.0, points=points)
    print(model.leave_one_out(pack))                    # field R² and peak error, case left out

The basis assumes the layout the D packs actually ship: a shell mid-surface in the ``y``-``z`` plane, ``x`` constant,
the hole centred on the origin with radius ``d/2`` and the load along ``z``. The D5 and D6 packs move the hole
(``offset_w_mm``, ``offset_z_mm``); this module refuses an offset rather than silently centring it, because a shifted
hole is exactly where the formula stops applying and a learned model has to earn its place.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "BENCHMARK_IDS", "INPUTS", "SCORED_FIELD", "SCALARS", "PackError", "PlateCase", "PlatePack", "PlateStressModel",
    "read_pack", "howland_kt", "kirsch_principal_max", "basis",
]

#: The six ids that score a plate pack.
BENCHMARK_IDS = ("nafems-d1", "nafems-d2", "nafems-d3", "nafems-d4", "nafems-d5", "nafems-d6")

INPUTS = ("d_mm", "t_mm", "L_mm", "W_mm", "offset_w_mm", "offset_z_mm", "F_N")
SCORED_FIELD = "S_Principal_Max"
SCALARS = ("peak_S1_MPa", "Ktn_measured")

#: The basis: ``1``, and ``u, u cos 2θ, u sin 2θ`` for the first three powers of ``u = a/r``.
RADIAL_POWERS = 3
HARMONICS = 1


class PackError(ValueError):
    """The directory is not the pack's layout, or the case asks for something this model refuses to fake."""


@dataclass(frozen=True)
class PlateCase:
    """One case: its seven inputs, the published scalars, and the mesh that carries the field."""
    case_id: str
    path: Path
    inputs: dict[str, float]
    scalars: dict[str, float]
    n_points: int | None = None

    @property
    def inside(self) -> bool:
        return bool(np.isclose(self.inputs["offset_w_mm"], 0.0) and np.isclose(self.inputs["offset_z_mm"], 0.0))

    def as_dict(self) -> dict[str, Any]:
        return {"case_id": self.case_id, "inputs": dict(self.inputs), "scalars": dict(self.scalars),
                "n_points": self.n_points, "centred": self.inside}


@dataclass(frozen=True)
class PlatePack:
    """The training split of one design space (D1 varies the diameter, D6 all seven knobs)."""
    root: Path
    cases: tuple[PlateCase, ...]
    field_name: str = SCORED_FIELD

    def __len__(self) -> int:
        return len(self.cases)

    def case(self, case_id: str) -> PlateCase:
        for case in self.cases:
            if case.case_id == case_id:
                return case
        raise KeyError(f"{case_id!r} is not in this pack ({len(self.cases)} cases)")

    def ratios(self) -> np.ndarray:
        return np.array([case.inputs["d_mm"] / case.inputs["W_mm"] for case in self.cases])

    def as_dict(self) -> dict[str, Any]:
        points = [case.n_points for case in self.cases if case.n_points]
        return {"root": str(self.root), "cases": len(self.cases), "field": self.field_name,
                "inputs": list(INPUTS), "scalars": list(SCALARS),
                "d_over_W": [round(float(r), 4) for r in self.ratios()],
                "n_points_range": [min(points), max(points)] if points else None,
                "all_centred": all(case.inside for case in self.cases)}


def read_pack(root: str | Path, *, field: str = SCORED_FIELD) -> PlatePack:
    """Read ``training.csv`` and each case's ``case_meta.yml``: the index, without opening a mesh."""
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
    cases: list[PlateCase] = []
    for row in rows:
        case_dir = directory / row["case_path"]
        meta_path = case_dir / "case_meta.yml"
        if not meta_path.is_file():
            raise PackError(f"{case_dir} has no case_meta.yml")
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
        declared = tuple(meta.get("fields") or ()) if isinstance(meta.get("fields"), list) else ()
        if declared and field not in declared:
            raise PackError(f"{case_dir} declares fields {list(declared)}, not {field!r}")
        missing = [name for name in INPUTS if name not in row]
        if missing:
            raise PackError(f"{index} does not carry {missing}; the published index has all seven inputs")
        cases.append(PlateCase(
            case_id=case_dir.name, path=case_dir,
            inputs={name: float(row[name]) for name in INPUTS},
            scalars={name: float(row[name]) for name in SCALARS if row.get(name) not in (None, "")},
            n_points=int(meta.get("num_points") or 0) or None,
        ))
    return PlatePack(root=directory, cases=tuple(cases), field_name=field)


def howland_kt(d_over_W: np.ndarray | float) -> np.ndarray:
    """Howland/Peterson net-section concentration for a finite-width plate with a central hole."""
    x = np.asarray(d_over_W, dtype=float)
    return 3.0 - 3.14 * x + 3.667 * x ** 2 - 1.527 * x ** 3


def kirsch_principal_max(y: np.ndarray, z: np.ndarray, a: float, sigma: float = 1.0) -> np.ndarray:
    """The larger principal stress of Kirsch's infinite-plate solution, load along ``z``, hole radius ``a``."""
    r = np.maximum(np.hypot(y, z), a)
    cos2 = (z ** 2 - y ** 2) / r ** 2
    sin2 = 2.0 * y * z / r ** 2
    a2, a4 = a ** 2, a ** 4
    radial = sigma / 2 * (1 - a2 / r ** 2) + sigma / 2 * (1 - 4 * a2 / r ** 2 + 3 * a4 / r ** 4) * cos2
    hoop = sigma / 2 * (1 + a2 / r ** 2) - sigma / 2 * (1 + 3 * a4 / r ** 4) * cos2
    shear = -sigma / 2 * (1 + 2 * a2 / r ** 2 - 3 * a4 / r ** 4) * sin2
    return (radial + hoop) / 2 + np.hypot((radial - hoop) / 2, shear)


def basis(y: np.ndarray, z: np.ndarray, a: float, *, radial_powers: int = RADIAL_POWERS,
          harmonics: int = HARMONICS) -> np.ndarray:
    """The design matrix: ``1`` plus ``u^k`` and ``u^k cos/sin(2mθ)`` for ``u = a/r`` and ``θ`` from the load axis."""
    r = np.maximum(np.hypot(y, z), a)
    u = a / r
    theta = np.arctan2(y, z)
    columns = [np.ones_like(u)]
    for k in range(1, radial_powers + 1):
        columns.append(u ** k)
        for m in range(1, harmonics + 1):
            columns.append(u ** k * np.cos(2 * m * theta))
            columns.append(u ** k * np.sin(2 * m * theta))
    return np.stack(columns, axis=1)


def _mesh_arrays(case: PlateCase, field: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        import pyvista  # noqa: PLC0415 - optional extra, imported only when a case is read
    except ImportError as error:  # pragma: no cover
        raise PackError("reading the case mesh needs pyvista: pip install 'pinneapple[pyvista]'") from error
    candidates = sorted(case.path.glob("*.vtu"))
    if not candidates:
        raise PackError(f"{case.path} carries no .vtu; the published packs name it after the NAFEMS case")
    try:
        mesh = pyvista.read(str(candidates[0]))
    except Exception as error:
        raise PackError(f"cannot read {candidates[0]}: {error}") from error
    if field not in mesh.point_data:
        raise PackError(f"{candidates[0].name} carries {list(mesh.point_data)}, not {field!r}")
    points = np.asarray(mesh.points, dtype=float)
    return points, np.asarray(mesh.point_data[field], dtype=float).reshape(-1)


@dataclass
class PlateStressModel:
    """The calibrated peak formula plus the fitted field basis, both in the plate's own coordinates."""
    coefficients: np.ndarray            # (powers, features): the field's coefficients against d/W^k
    calibration: float                  # measured peak / formula peak, recorded from the pack that fitted it
    ratios: np.ndarray = field(default_factory=lambda: np.zeros(0))
    field_name: str = SCORED_FIELD
    radial_powers: int = RADIAL_POWERS
    harmonics: int = HARMONICS
    notes: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def fit(cls, pack: PlatePack, *, degree: int = 2, field: str | None = None) -> PlateStressModel:
        """Fit the field basis on every case and calibrate the peak formula on the same pack."""
        name = field or pack.field_name
        rows: list[np.ndarray] = []
        ratios: list[float] = []
        calibration: list[float] = []
        for case in pack.cases:
            if not case.inside:
                raise PackError(f"{case.case_id} moves the hole (offset_w={case.inputs['offset_w_mm']}, "
                                f"offset_z={case.inputs['offset_z_mm']}); this model places a centred hole and refuses "
                                "to pretend otherwise")
            points, values = _mesh_arrays(case, name)
            sigma_net = case.inputs["F_N"] / ((case.inputs["W_mm"] - case.inputs["d_mm"]) * case.inputs["t_mm"])
            design = basis(points[:, 1], points[:, 2], case.inputs["d_mm"] / 2,
                           radial_powers=cls.radial_powers, harmonics=cls.harmonics)
            coefficients, *_ = np.linalg.lstsq(design, values / sigma_net, rcond=None)
            rows.append(coefficients)
            ratios.append(case.inputs["d_mm"] / case.inputs["W_mm"])
            if "peak_S1_MPa" in case.scalars:
                formula = howland_kt(ratios[-1]) * sigma_net
                calibration.append(case.scalars["peak_S1_MPa"] / float(formula))
        grid = np.stack(rows)
        x = np.asarray(ratios)
        powers = np.stack([x ** k for k in range(degree + 1)], axis=1)
        regression, *_ = np.linalg.lstsq(powers, grid, rcond=None)
        return cls(coefficients=regression, calibration=float(np.mean(calibration)) if calibration else 1.0,
                   ratios=x, field_name=name,
                   notes={"cases": len(pack), "degree": degree,
                          "calibration_spread": [float(np.min(calibration)), float(np.max(calibration))]
                          if calibration else []})

    def _coefficients_at(self, ratio: float) -> np.ndarray:
        powers = np.array([float(ratio) ** k for k in range(self.coefficients.shape[0])])
        return powers @ self.coefficients

    def predict(self, *, d_mm: float, t_mm: float, W_mm: float, F_N: float, points: np.ndarray,
                offset_w_mm: float = 0.0, offset_z_mm: float = 0.0) -> tuple[np.ndarray, float, float]:
        """The field on ``points`` (columns ``x, y, z``), the calibrated peak stress and the concentration."""
        if not (np.isclose(offset_w_mm, 0.0) and np.isclose(offset_z_mm, 0.0)):
            raise PackError("this model places a centred hole; an offset case needs a shifted construction")
        y = np.asarray(points, dtype=float)[:, 1]
        z = np.asarray(points, dtype=float)[:, 2]
        sigma_net = F_N / ((W_mm - d_mm) * t_mm)
        ratio = d_mm / W_mm
        design = basis(y, z, d_mm / 2, radial_powers=self.radial_powers, harmonics=self.harmonics)
        field_values = design @ self._coefficients_at(ratio) * sigma_net
        kt = float(self.calibration * howland_kt(ratio))
        return field_values, kt * sigma_net, kt

    def leave_one_out(self, pack: PlatePack) -> dict[str, Any]:
        """Every case predicted with the across-case regression fitted on the other cases only.

        Each case's own coefficients are computed once and then withheld from the regression that predicts it, so the
        number this returns is what a case the model has never seen would see.
        """
        prepared = []
        for case in pack.cases:
            if not case.inside:
                continue
            points, values = _mesh_arrays(case, self.field_name)
            sigma_net = case.inputs["F_N"] / ((case.inputs["W_mm"] - case.inputs["d_mm"]) * case.inputs["t_mm"])
            design = basis(points[:, 1], points[:, 2], case.inputs["d_mm"] / 2,
                           radial_powers=self.radial_powers, harmonics=self.harmonics)
            per_case, *_ = np.linalg.lstsq(design, values / sigma_net, rcond=None)
            prepared.append({"case": case, "points": points, "values": values, "design": design,
                             "sigma_net": sigma_net, "per_case": per_case})
        results = []
        for held in prepared:
            case = held["case"]
            ratio = case.inputs["d_mm"] / case.inputs["W_mm"]
            others = [item for item in prepared if item["case"].case_id != case.case_id]
            if len(others) < self.coefficients.shape[0]:
                continue
            x = np.array([item["case"].inputs["d_mm"] / item["case"].inputs["W_mm"] for item in others])
            powers = np.stack([x ** k for k in range(self.coefficients.shape[0])], axis=1)
            regression = np.linalg.lstsq(powers, np.stack([item["per_case"] for item in others]), rcond=None)[0]
            peaks = [item["case"].scalars["peak_S1_MPa"] / float(howland_kt(item["case"].inputs["d_mm"]
                                                                           / item["case"].inputs["W_mm"])
                                                                 * item["sigma_net"]) for item in others]
            coefficients = np.array([float(ratio) ** k for k in range(self.coefficients.shape[0])]) @ regression
            field_values = held["design"] @ coefficients * held["sigma_net"]
            kt = float(np.mean(peaks) * howland_kt(ratio))
            peak = kt * held["sigma_net"]
            values = held["values"]
            measured = case.scalars.get("peak_S1_MPa")
            results.append({
                "case_id": case.case_id,
                "field_r2": float(1 - np.sum((field_values - values) ** 2) / np.sum((values - values.mean()) ** 2)),
                "peak_predicted": peak, "peak_measured": measured,
                "peak_error_pct": float(abs(peak - measured) / measured * 100) if measured else None,
                "kt_predicted": kt, "kt_measured": case.scalars.get("Ktn_measured"),
            })
        field_r2 = np.array([r["field_r2"] for r in results])
        peak_error = np.array([r["peak_error_pct"] for r in results if r["peak_error_pct"] is not None])
        return {"n_cases": len(results), "per_case": results,
                "field_r2_mean": float(field_r2.mean()) if field_r2.size else None,
                "field_r2_min": float(field_r2.min()) if field_r2.size else None,
                "peak_error_mean_pct": float(peak_error.mean()) if peak_error.size else None,
                "peak_error_max_pct": float(peak_error.max()) if peak_error.size else None}

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, coefficients=self.coefficients, calibration=np.array([self.calibration]),
                            ratios=self.ratios, radial_powers=np.array([self.radial_powers]),
                            harmonics=np.array([self.harmonics]), field_name=np.array([self.field_name]))
        return out

    @classmethod
    def load(cls, path: str | Path) -> PlateStressModel:
        with np.load(Path(path)) as data:
            return cls(coefficients=data["coefficients"], calibration=float(data["calibration"][0]),
                       ratios=data["ratios"], field_name=str(data["field_name"][0]),
                       radial_powers=int(data["radial_powers"][0]), harmonics=int(data["harmonics"][0]))
