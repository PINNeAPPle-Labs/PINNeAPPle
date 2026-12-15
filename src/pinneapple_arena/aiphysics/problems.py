"""The problems aiphysics.org accepts, with the names each held-out evaluation reads.

AIPhysics.org (NAFEMS-led steering committee; Rescale operates the platform) scores a submitted model on hidden
holdout cases. The submitter never sees the test set: the archive is uploaded through ``/submit``, an automatic job
runs on 1 node with 1x the GPU vendor A10G (24 GB), 32 GB RAM, 4 vCPU, and the score is published. Two layouts are accepted:

``byom``            ``submission.json`` + ``plugin/__init__.py`` (one ``AIPhysicsModel`` subclass) + ``plugin/model/``
                    + optional ``requirements.txt``. Required for models that are not an exported training job (the
                    site names POD and DeepONet explicitly); see :mod:`pinneapple_arena.aiphysics.plugin`.
``job-export``      an exported training job, unchanged: ``<name>/modelMetadata.yaml`` and
                    ``versions/<version>/{params/config.yaml, versionMetadata.yaml, statistics/,
                    models/checkpoints/<checkpoint>.pt}`` plus ``submission.json``. Accepted architecture names are in
                    :data:`ARCHITECTURES`.

Everything here is transcribed from the platform's public pages on 2026-12-14:

* https://aiphysics.org/llm/aiphysics-submission.md   ("the instruction file": exact ids, field and scalar names)
* https://aiphysics.org/docs/submission-guide         (archive layout, plugin contract, size limit)
* https://aiphysics.org/docs/training-data            (training archive layout, case counts, sizes)
* https://aiphysics.org/docs/faq                       (evaluation, metrics per problem)

Where the pages disagree, both spellings are kept in :attr:`Benchmark.alternatives` and flagged by
:func:`name_conflicts`; nothing is resolved by guessing. The Submit wizard is authoritative for the evaluated
problem: it names the benchmark id and the metadata shown on the leaderboard.

    from pinneapple_arena.aiphysics import BENCHMARKS, get, name_conflicts

    benchmark = get("airfrans-scarce")
    benchmark.fields            # ('pressure', 'Ux', 'Uy', 'nu_t') -- written to the mesh as '<name>_pred'
    name_conflicts("vki-ls59-labeled")
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "Input", "Benchmark", "BENCHMARKS", "ARCHITECTURES", "GEOTRANSOLVER_VARIANT", "REJECTED", "SOURCES",
    "accepted_ids", "get", "problems", "problem_ids", "name_conflicts", "ARCHIVE_LIMIT_BYTES", "PLATFORM",
]

SOURCE_INSTRUCTION = "https://aiphysics.org/llm/aiphysics-submission.md"
SOURCE_GUIDE = "https://aiphysics.org/docs/submission-guide"
SOURCE_DATA = "https://aiphysics.org/docs/training-data"
SOURCE_FAQ = "https://aiphysics.org/docs/faq"
SOURCE_GOVERNANCE = "https://aiphysics.org/governance"
SOURCE_CONTACT = "https://aiphysics.org/about#contact"
SOURCES = (SOURCE_INSTRUCTION, SOURCE_GUIDE, SOURCE_DATA, SOURCE_FAQ, SOURCE_GOVERNANCE, SOURCE_CONTACT)

#: One archive, compressed; the site says "1 GB compressed" and rejects larger archives before the job starts.
ARCHIVE_LIMIT_BYTES = 1_000_000_000

#: What the platform states about the evaluation job (FAQ, reference hardware).
PLATFORM = {
    "gpu": "1x NVIDIA A10G (24 GB)",
    "ram_gb": 32,
    "vcpu": 4,
    "job_limit_hours": 48,
    "archive_limit_bytes": ARCHIVE_LIMIT_BYTES,
    "archive_formats": (".tar.gz", ".tgz", ".zip"),
    "edit_at_submit": "benchmark id, model name, organization, architecture, license, contact email, links",
}

#: Architecture names the exported-job layout accepts, spelled as the instruction file records them.
ARCHITECTURES = ("TwoStreamTransformer", "DoMINO", "MeshGraphNet", "Transolver", "GeoTransolver")

#: GeoTransolver is recorded as ``Transolver`` with the variant marked -- never as a separate name.
GEOTRANSOLVER_VARIANT = ("Transolver", "GeoTransolver")


@dataclass(frozen=True)
class Input:
    """One design input passed to ``run_inference(mesh, parameters)``."""
    name: str
    unit: str = ""
    default: float | None = None
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "unit": self.unit, "default": self.default, "note": self.note}


@dataclass(frozen=True)
class Benchmark:
    """One accepted ``benchmarkId``: what the holdout job feeds in and which names it scores."""
    id: str
    problem: str
    title: str
    category: str
    split: str
    inputs: tuple[Input, ...]
    fields: tuple[str, ...]
    globals: tuple[str, ...]
    cases: int | None
    train_archive: str
    metric: str
    layout: str = "both"            # "byom", "job-export" or "both"
    mesh_nodes: int | None = None
    notes: str = ""
    #: Other spellings of the same outputs, published on a different page for this id: (page, names).
    alternatives: tuple[tuple[str, tuple[str, ...]], ...] = ()
    sources: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "problem": self.problem, "title": self.title, "category": self.category,
            "split": self.split, "inputs": [i.as_dict() for i in self.inputs], "fields": list(self.fields),
            "globals": list(self.globals), "arrival": [f"{f}_pred" for f in self.fields], "cases": self.cases,
            "train_archive": self.train_archive, "metric": self.metric, "layout": self.layout,
            "mesh_nodes": self.mesh_nodes, "notes": self.notes,
            "alternatives": {page: list(names) for page, names in self.alternatives},
            "sources": list(self.sources),
        }


def _nafems(letter: str, cases: int, size: str, title: str, split: str, kt: bool) -> Benchmark:
    globals_ = ("peak_S1_MPa", "Ktn_measured") if kt else ("peak_S1_MPa",)
    return Benchmark(
        id=f"nafems-d{letter}", problem="NAFEMS Plate with Hole", title=title,
        category="Structural · 3D/Shell/General", split=split,
        inputs=(
            Input("d_mm", "mm", note="hole diameter"),
            Input("t_mm", "mm", note="thickness"),
            Input("L_mm", "mm"), Input("W_mm", "mm"),
            Input("offset_w_mm", "mm"), Input("offset_z_mm", "mm"),
            Input("F_N", "N", note="uniaxial load"),
        ),
        fields=("S_Principal_Max",), globals=globals_, cases=cases, train_archive=size,
        metric="S1 peak suite: AEinPEAK, AE@PEAK, MAE, ME, RMSE, S1 R²",
        mesh_nodes=None,
        notes=("Only VTU pack: field mesh at cases/<case>/case_data/case_data_0.vtu with a VTM companion. "
               "Geometry in mm, stress in MPa, Kt dimensionless. D1-D4 score Ktn_measured; D5-D6 do not."
               + ("" if kt else " Ktn_measured is not scored on this pack.")),
        alternatives=(("submission-guide", ("S1",)),),
        sources=(SOURCE_INSTRUCTION, SOURCE_GUIDE, SOURCE_DATA),
    )


BENCHMARKS: dict[str, Benchmark] = {}


def _add(benchmark: Benchmark) -> None:
    BENCHMARKS[benchmark.id] = benchmark


for _letter, _cases, _size, _title, _split, _kt in (
    ("1", 19, "154 MB", "D1: hole diameter varies", "diameter", True),
    ("2", 19, "154 MB", "D2: thickness varies", "thickness", True),
    ("3", 19, "223 MB", "D3: length varies", "length", True),
    ("4", 19, "138 MB", "D4: width varies", "width", True),
    ("5", 18, "153 MB", "D5: hole position varies", "hole position (offset_w, offset_z)", False),
    ("6", 84, "1.2 GB", "D6: all seven parameters vary", "all seven parameters", False),
):
    _add(_nafems(_letter, _cases, _size, _title, _split, _kt))


def _airfrans(suffix: str, cases: int, size: str, split: str) -> Benchmark:
    return Benchmark(
        id=f"airfrans-{suffix}", problem="AirfRANS", title=f"AirfRANS {split}",
        category="Fluid · 2D/Surface/Aerospace", split=split,
        inputs=(Input("AoA", "deg", note="-5 to 15"), Input("Re", "-", note="2e6 to 6e6")),
        fields=("pressure", "Ux", "Uy", "nu_t"), globals=("Cl", "Cd"), cases=cases, train_archive=size,
        metric="Spearman correlation on lift and drag heads; field R² averaged over pressure, velocity, nu_t",
        mesh_nodes=180_000,
        notes=("VTP case_data.vtp, ~180k 2D points. pressure is p/rho in m²/s². sdf and the airfoil mask are "
               "geometry inputs, never targets. Case id in submission.json is the split id, not 'airfoil-2d'."),
        alternatives=(("submission-guide", ("pressure_pred", "Ux_pred", "Uy_pred", "nu_t_pred")),),
        sources=(SOURCE_INSTRUCTION, SOURCE_GUIDE, SOURCE_DATA, SOURCE_FAQ),
    )


for _suffix, _cases, _size, _split in (
    ("scarce", 200, "1.2 GB", "scarce training split"),
    ("aoa", 724, "4.2 GB", "angle-of-attack extrapolation"),
    ("reynolds", 454, "2.6 GB", "Reynolds extrapolation"),
):
    _add(_airfrans(_suffix, _cases, _size, _split))


def _rungs(prefix: str) -> tuple[tuple[str, int, str], ...]:
    sizes = {8: "20 MB", 16: "35 MB", 32: "60 MB", 64: "110 MB", 125: "200 MB", 250: "380 MB", 500: "700 MB"}
    return tuple((f"{prefix}-train-{n}", n, sizes[n]) for n in (8, 16, 32, 64, 125, 250, 500))


def _vki(id_: str, cases: int, size: str, split: str) -> Benchmark:
    return Benchmark(
        id=id_, problem="VKI-LS59", title=f"VKI-LS59 {split}", category="Fluid · 2D/Surface/Aerospace", split=split,
        inputs=(Input("angle_in", "deg"), Input("mach_out", "-")),
        fields=("nut", "mach", "ro", "rou", "rov", "roe"), globals=("Qpower", "Pr", "Tret", "h_is", "angle_out"),
        cases=cases, train_archive=size,
        metric=("total_error = mean relative RMSE of nut, mach and the scored scalars (lower better; the "
                "leaderboard shows 1 - total_error); field R² is the only place ro/rou/rov/roe count"),
        mesh_nodes=36_421,
        notes="671 labelled 2D cascade cases on one ~36k VTP mesh; verified 537/67/67 plus nested rungs keeping the same validation and test. sdf is an input.",
        alternatives=(("instruction file", ("Q", "power", "Pr", "Tr", "eth_is", "angle_out")),),
        sources=(SOURCE_INSTRUCTION, SOURCE_GUIDE, SOURCE_DATA, SOURCE_FAQ),
    )


_add(_vki("vki-ls59-labeled", 537, "1.3 GB", "labelled split"))
for _id, _cases, _size in _rungs("vki-ls59"):
    _add(_vki(_id, _cases, _size, f"train rung of {_cases}"))


def _rotor37(id_: str, cases: int, size: str, split: str) -> Benchmark:
    return Benchmark(
        id=id_, problem="Rotor 37", title=f"Rotor 37 {split}", category="Fluid · 3D/Surface/Aerospace", split=split,
        inputs=(Input("Omega", "rad/s"), Input("P", "Pa", note="outlet pressure")),
        fields=("Density", "Pressure", "Temperature"), globals=("Massflow", "Compression_ratio", "Efficiency"),
        cases=cases, train_archive=size,
        metric=("total_error = mean relative RMSE of Density, Pressure, Temperature and the scalars; the "
                "leaderboard reports 1 - total_error"),
        mesh_nodes=29_773,
        notes=("1,000 labelled cases on one shared ~30k surface (VTP). PhysicsNeMo split 800/100/100 plus nested "
               "rungs. Fields: kg/m³, Pa, K; Massflow kg/s."),
        sources=(SOURCE_INSTRUCTION, SOURCE_GUIDE, SOURCE_DATA, SOURCE_FAQ),
    )


_add(_rotor37("rotor37-physicsnemo", 800, "1.0 GB", "PhysicsNeMo split"))
for _id, _cases, _size in _rungs("rotor37"):
    _add(_rotor37(_id, _cases, _size, f"train rung of {_cases}"))


_add(Benchmark(
    id="drivaerml", problem="DrivAerML", title="DrivAerML", category="Fluid · 3D/Surface/Automotive",
    split="native surface", inputs=(), fields=("CpMeanTrim", "wallShearStressMeanTrim"),
    globals=("force_mom_Cd", "force_mom_Cl"), cases=32, train_archive="8.5 GB",
    metric="Cd accuracy, Cl accuracy, Cp R², wall-shear R²", mesh_nodes=8_000_000,
    notes=("Native surface is ~8M nodes; the decimated pack is a different mesh and its submissions are rejected "
           "(drivaerml-decimated is not an accepted id). The instruction file names no design inputs for this id."),
    sources=(SOURCE_INSTRUCTION, SOURCE_GUIDE, SOURCE_DATA),
))

_RADIOSS_INPUTS = (
    Input("front_bumper_thickness_mm", "mm"), Input("rear_bumper_thickness_mm", "mm"),
    Input("engine_oil_pan_thickness_mm", "mm"), Input("a_pillar_thickness_left_mm", "mm"),
)


def _radioss(id_: str, title: str, cases: int, size: str, nodes: int, notes: str) -> Benchmark:
    return Benchmark(
        id=id_, problem="OpenRadioss Car", title=title, category="Crash · 3D/Surface/Automotive",
        split="frontal impact, body displacement over time", inputs=_RADIOSS_INPUTS,
        fields=("displacement_<time>",), globals=(), cases=cases, train_archive=size,
        metric="per case the median field R² across timesteps, then the mean across cases",
        mesh_nodes=nodes, notes=notes,
        sources=(SOURCE_INSTRUCTION, SOURCE_GUIDE, SOURCE_DATA, SOURCE_FAQ),
    )


_add(_radioss("openradioss-car", "OpenRadioss Car (decimated)", 20, "214 MB", 50_000,
              "Decimated pack (~50k nodes). One displacement_<time> array per timestep; do not submit weights "
              "trained on the full pack here."))
_add(_radioss("openradioss-car-neon-full", "OpenRadioss Car (Neon full)", 20, "4.5 GB", 1_000_000,
              "Undecimated Neon surface (~1M nodes). Do not submit decimated weights here; the two packs are not "
              "interchangeable."))

_add(Benchmark(
    id="hiliftaeroml", problem="HiLiftAeroML", title="HiLiftAeroML", category="Fluid · 3D/Surface/Aerospace",
    split="high-lift configurations", inputs=(), fields=("CpMeanTrim", "wallShearStressMeanTrim"),
    globals=("force_mom_Cd", "force_mom_Cl", "force_mom_Cm"), cases=28, train_archive="15 GB",
    metric="Cl, Cd, Cm accuracy, Cp R², wall-shear R²",
    notes="Driven by angle of attack and flap/slat settings (the published page gives no parameter names).",
    sources=(SOURCE_INSTRUCTION, SOURCE_GUIDE, SOURCE_DATA),
))

for _id, _title, _cases, _size, _notes in (
    ("ahmedml-scarce", "AhmedML scarce", 67, "1.6 GB", "Rear-window angle and body dimensions vary."),
    ("ahmedml-super-scarce", "AhmedML super-scarce", 11, "276 MB", "Eleven cases; the smallest AhmedML pack."),
):
    _add(Benchmark(
        id=_id, problem="AhmedML", title=_title, category="Fluid · 3D/Surface/Automotive", split="scarce",
        inputs=(Input("slant_angle_degrees", "deg", note="rear-window angle"),
                Input("body_length_mm", "mm"), Input("body_height_mm", "mm"), Input("body_width_mm", "mm"),
                Input("front_radius_mm", "mm")),
        fields=("Cp", "wallShearStress_x", "wallShearStress_y", "wallShearStress_z"), globals=("cd", "cl"),
        cases=_cases, train_archive=_size,
        metric=("Cp R² and the mean of the three wall-shear component R² (counted once); global quantities use "
                "mean(max(0, 1 - |pred - truth| / |truth|)) dropping zero-truth cases; no area weighting; full "
                "field averages Cp R² and the wall-shear R²"),
        notes=(f"{_notes} Reference area 0.112 m². Do not collapse the three wallShearStress components into one. "
               "Test split only."),
        alternatives=(("instruction file", ("rear_window_angle_deg", "length_mm", "height_mm", "width_mm",
                                           "front_radius_mm")),),
        sources=(SOURCE_INSTRUCTION, SOURCE_GUIDE, SOURCE_DATA, SOURCE_FAQ),
    ))

for _id, _title, _cases, _size in (
    ("windsorml-scarce", "WindsorML scarce", 47, "2.9 GB"),
    ("windsorml-super-scarce", "WindsorML super-scarce", 8, "503 MB"),
):
    _add(Benchmark(
        id=_id, problem="WindsorML", title=_title, category="Fluid · 3D/Surface/Automotive", split="scarce",
        inputs=(Input("clearance", "mm", note="ground clearance"), Input("side_taper", "mm"),
                Input("backlight_ratio_1", "-"), Input("backlight_ratio_2", "-"),
                Input("backlight_ratio_3", "-"), Input("backlight_ratio_4", "-"),
                Input("bottom_taper_angle", "deg")),
        fields=("cpavg", "cfxavg", "cfyavg", "cfzavg"), globals=("cd", "cl", "cs", "cmy"),
        cases=_cases, train_archive=_size,
        metric=("skin-friction R² is the per-case mean of the three components; global quantities use the four "
                "scalars; full field averages Cp R² and that skin-friction number"),
        notes="y is up; there is no yaw column. Four dimensionless backlight ratios.",
        sources=(SOURCE_INSTRUCTION, SOURCE_GUIDE, SOURCE_DATA, SOURCE_FAQ),
    ))

for _id, _title, _cases, _size in (
    ("blendednet-geometry-holdout", "BlendedNet geometry holdout", 7_928, "17 GB"),
    ("blendednet-super-scarce", "BlendedNet super-scarce", 800, "1.7 GB"),
):
    _add(Benchmark(
        id=_id, problem="BlendedNet", title=_title, category="Fluid · 3D/Surface/Aerospace",
        split="held out by geometry" if "geometry" in _id else "super-scarce",
        inputs=(Input("B1", "-"), Input("B2", "-"), Input("B3", "-"), Input("C2", "-"), Input("C3", "-"),
                Input("C4", "-"), Input("S1", "deg", note="sweep angle, not a stress"), Input("S2", "deg"),
                Input("S3", "deg"), Input("alpha_deg", "deg"), Input("alt_kft", "kft"),
                Input("reynolds", "m", note="a length in metres"), Input("mach", "-")),
        fields=("cp", "cf_x", "cf_y", "cf_z"), globals=("cd", "cl", "cmy"),
        cases=_cases, train_archive=_size,
        metric="same R²/MAE rules as WindsorML; global quantities over cd, cl, cmy",
        notes=("Blended-wing body across planform and flight condition. S1 is a sweep angle, not a stress. "
               "Reference area and length are 1. No scored run has been published yet; do not invent one."),
        sources=(SOURCE_INSTRUCTION, SOURCE_GUIDE, SOURCE_DATA, SOURCE_FAQ),
    ))

_add(Benchmark(
    id="mixingtank-scenario-holdout", problem="Mixing Tank", title="Mixing Tank scenario holdout",
    category="Fluid · 3D/Surface/General", split="scenario holdout",
    inputs=(Input("mu", "-", note="heavy-fluid proportion, 0.1-0.9 in training"), Input("t", "s", note="timestep 0.04 s")),
    fields=("density",), globals=(), cases=225, train_archive="29 MB", metric=(
        "ranking metric rel-L2 = ||rho_hat - rho|| / ||rho - rho_bar_train||, unweighted, averaged over test cases; "
        "Density R² over every test frame and node is both Full field and Overall; there is no global scalar"),
    layout="byom", mesh_nodes=4_096,
    notes=("A fixed 4,096-node sample, identical in every case; light fluid 1000 kg/m³, heavy 1150 kg/m³. "
           "225 train, 50 validation, 25 held back. The instruction file routes non-export models (POD, DeepONet) "
           "through the BYOM plugin layout with benchmarkId mixingtank-scenario-holdout and the field "
           "density_pred; a POD-ROM must apply the stored registration at holdout proportions and enforce the "
           "mass law and the 1000-1150 bounds before writing the field. Never ship the CFD reference archive."),
    sources=(SOURCE_INSTRUCTION, SOURCE_GUIDE, SOURCE_DATA, SOURCE_FAQ),
))

#: Page slugs that look like ids but are refused by the platform (instruction file: "Not accepted").
REJECTED: dict[str, str] = {
    "plate-with-hole": "the site page slug; submit to nafems-d1 ... nafems-d6 instead",
    "airfoil-2d": "the site page slug; submit to airfrans-scarce, airfrans-aoa or airfrans-reynolds",
    "airfrans-full": "not an accepted id; the accepted AirfRANS ids are the three splits",
    "drivaerml-decimated": "the decimated mesh is a different mesh; only the native surface (drivaerml) is scored",
}


def accepted_ids() -> tuple[str, ...]:
    """Every ``benchmarkId`` the instruction file accepts, in the order it lists them."""
    return tuple(BENCHMARKS)


def get(benchmark_id: str) -> Benchmark:
    """The benchmark for an accepted id; a rejected id raises with the reason, an unknown one with the list."""
    if benchmark_id in REJECTED:
        raise KeyError(f"{benchmark_id!r} is not an accepted benchmarkId: {REJECTED[benchmark_id]}")
    try:
        return BENCHMARKS[benchmark_id]
    except KeyError:
        raise KeyError(f"unknown benchmarkId {benchmark_id!r}: not among the {len(BENCHMARKS)} accepted ids") from None


def problem_ids() -> dict[str, tuple[str, ...]]:
    """``problem -> ids`` for the 11 problems the platform lists."""
    grouped: dict[str, list[str]] = {}
    for benchmark in BENCHMARKS.values():
        grouped.setdefault(benchmark.problem, []).append(benchmark.id)
    return {problem: tuple(ids) for problem, ids in grouped.items()}


problems = problem_ids


def name_conflicts(benchmark_id: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """The other page's spelling of this id's outputs, when the two pages disagree; empty when they agree.

    A name that is a scored name or that scored name with the ``_pred`` suffix the mesh carries is the same variable
    spelled on two pages, not a conflict, and is dropped.
    """
    benchmark = get(benchmark_id)
    equivalents = set(benchmark.fields) | set(benchmark.globals)
    equivalents |= {f"{name}_pred" for name in equivalents}
    conflicts = []
    for page, names in benchmark.alternatives:
        remaining = tuple(name for name in names if name not in equivalents)
        if remaining:
            conflicts.append((page, remaining))
    return tuple(conflicts)
