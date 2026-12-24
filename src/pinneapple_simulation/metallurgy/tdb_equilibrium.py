"""Optional actual pycalphad binary TDB equilibrium adapter.

No database download or bundled calibrated alloy data. The demonstration
TDB below is original synthetic coefficients using recognized element symbols
only; it must never be interpreted as actual Al-Ni thermodynamic parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .phase_plate import PhaseTable

SYNTHETIC_TDB = """$ Illustrative synthetic Al/Ni-symbol binary, NOT material data.
ELEMENT AL FCC_A1 26.9815 0 0 !
ELEMENT NI FCC_A1 58.6934 0 0 !
ELEMENT VA VACUUM 0 0 0 !
TYPE_DEFINITION % SEQ * !
PHASE ALPHA % 1 1 !
CONSTITUENT ALPHA :AL,NI: !
PHASE BETA % 1 1 !
CONSTITUENT BETA :AL,NI: !
PARAMETER G(ALPHA,AL;0) 298.15 0; 2000 N !
PARAMETER G(ALPHA,NI;0) 298.15 10000; 2000 N !
PARAMETER G(BETA,AL;0) 298.15 8000-8*T; 2000 N !
PARAMETER G(BETA,NI;0) 298.15 -6000-8*T; 2000 N !
"""


@dataclass(frozen=True)
class BinaryTdbResult:
    temperature_k: np.ndarray
    phases: tuple[str, ...]
    amounts: np.ndarray
    b_component_amounts: np.ndarray
    gibbs_energy_j_mol: np.ndarray
    bulk_b_mole_fraction: float
    database_sha256: str
    pycalphad_version: str

    @property
    def b_composition(self):
        """Phase composition; NaN for absent phase, not virtual measurement."""
        return np.divide(
            self.b_component_amounts,
            self.amounts,
            out=np.full_like(self.amounts, np.nan),
            where=self.amounts > 0,
        )

    def phase_table(self, phase):
        """Optional monotone phase fraction table for phenomenological kinetics.

        Round numerical endpoint noise (<=1e-10) only, after closure checking.
        Never force a nonmonotone phase diagram into a kinetic table.
        """
        if phase not in self.phases:
            raise ValueError("phase not in TDB result")
        f = self.amounts[:, self.phases.index(phase)].copy()
        if np.any((f < -1e-10) | (f > 1 + 1e-10)):
            raise ValueError("TDB phase amounts outside physical interval")
        f = np.clip(f, 0.0, 1.0)
        f = np.round(f, 10)
        table = PhaseTable(self.temperature_k, f)
        table.arrays()
        return table


def binary_tdb_equilibrium(
    tdb_path,
    component_a,
    component_b,
    phases,
    temperature_k,
    bulk_b_mole_fraction,
    pressure_pa=101325.0,
    *,
    pdens=100,
):
    """Run actual pycalphad equilibrium on an explicitly provided local TDB.

    Aggregates multiple equilibrium vertices of a named phase by component
    amount; no reading/writing external databases. Only two conserved
    components plus optional vacancy are supported. Numerical closure is
    verified without normalising invalid results.
    """
    try:
        import pycalphad
        from pycalphad import Database, equilibrium
        from pycalphad import variables as v
    except ImportError as exc:
        raise RuntimeError(
            "Optional pycalphad runtime is required for actual TDB calculations"
        ) from exc
    import hashlib

    path = Path(tdb_path)
    if path.suffix.lower() != ".tdb" or not path.is_file():
        raise ValueError("explicit local .tdb database required")
    temps = np.asarray(temperature_k, float)
    if (
        temps.ndim != 1
        or len(temps) < 1
        or not np.isfinite(temps).all()
        or np.any(temps <= 0)
        or np.any(np.diff(temps) <= 0)
        or not 0 < bulk_b_mole_fraction < 1
        or not np.isfinite(pressure_pa)
        or pressure_pa <= 0
        or not isinstance(pdens, int)
        or pdens < 20
    ):
        raise ValueError("invalid binary TDB equilibrium conditions")
    A = component_a.upper()
    B = component_b.upper()
    names = tuple(p.upper() for p in phases)
    if A == B or len(names) < 1 or len(set(names)) != len(names):
        raise ValueError("two distinct elements and unique phases required")
    db = Database(str(path))
    if not {A, B} <= set(db.elements) or not set(names) <= set(db.phases):
        raise ValueError("unknown components/phases in supplied database")
    if set(db.elements) - {A, B, "VA"}:
        raise ValueError("this adapter currently accepts only binary databases plus vacancy")
    comps = [A, B] + (["VA"] if "VA" in db.elements else [])
    amount = []
    b_amount = []
    g = []
    for temp in temps:
        result = equilibrium(
            db,
            comps,
            list(names),
            {v.N: 1.0, v.P: pressure_pa, v.T: float(temp), v.X(B): bulk_b_mole_fraction},
            calc_opts={"pdens": pdens},
        )
        labels = np.asarray(result.Phase.values).reshape(-1)
        np_phase = np.asarray(result.NP.values, float).reshape(-1)
        x = np.asarray(result.X.sel(component=B).values, float).reshape(-1)
        valid = (labels != "") & np.isfinite(np_phase) & (np_phase > 0)
        if (
            not valid.any()
            or not np.isfinite(x[valid]).all()
            or np.any((x[valid] < 0) | (x[valid] > 1))
        ):
            raise RuntimeError("invalid pycalphad equilibrium vertices")
        amounts = np.array([np_phase[valid & (labels == phase)].sum() for phase in names])
        component_amounts = np.array(
            [
                (np_phase[valid & (labels == phase)] * x[valid & (labels == phase)]).sum()
                for phase in names
            ]
        )
        energy = float(np.asarray(result.GM.values).reshape(-1)[0])
        if (
            not np.isfinite(energy)
            or not np.isclose(amounts.sum(), 1.0, atol=1e-6, rtol=0)
            or not np.isclose(component_amounts.sum(), bulk_b_mole_fraction, atol=1e-6, rtol=0)
            or np.any(component_amounts > amounts + 1e-8)
        ):
            raise RuntimeError("pycalphad binary phase or composition closure failed")
        amount.append(amounts)
        b_amount.append(component_amounts)
        g.append(energy)
    return BinaryTdbResult(
        temps,
        names,
        np.asarray(amount),
        np.asarray(b_amount),
        np.asarray(g),
        float(bulk_b_mole_fraction),
        hashlib.sha256(path.read_bytes()).hexdigest(),
        str(pycalphad.__version__),
    )
