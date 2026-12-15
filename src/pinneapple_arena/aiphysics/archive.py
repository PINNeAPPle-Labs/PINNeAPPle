"""Check, and write, the archive aiphysics.org scores -- before it costs an upload.

The platform accepts one compressed archive per submission (``.tar.gz``, ``.tgz`` or ``.zip``, at most 1 GB) in one of
two layouts, and runs it on its own holdout cases. A refusal there costs the upload and the wait; most of what it
refuses is decidable here: the wrong ``benchmarkId``, a plugin that does not expose exactly one ``AIPhysicsModel``,
training cases or logs shipped inside the archive, an architecture name the export layout does not accept, a
``statistics/`` folder from a different run than the checkpoint.

    from pinneapple_arena.aiphysics import check_archive, pack_directory

    report = check_archive("submission.tar.gz")          # -> ArchiveReport with .ok, .errors, .warnings, .as_dict()
    print(report)                                        # every check, then the digest the archive was checked at
    pack_directory("submission/", "submission.tar.gz")   # deterministic: sorted members, fixed mtime and owner

What this module does not do: it does not run the platform's evaluator, it does not score anything, and it does not
promise the archive will be accepted -- the Submit wizard is the only authority on that. It reads the contract as the
public pages state it on :data:`CONTRACT_DATE` and reports what it can see. A check it cannot make is left out
rather than guessed.
"""
from __future__ import annotations

import ast
import gzip
import hashlib
import io
import json
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .plugin import TEMPLATE_MARKER
from .problems import (
    ARCHITECTURES,
    ARCHIVE_LIMIT_BYTES,
    BENCHMARKS,
    REJECTED,
    SOURCE_GUIDE,
    SOURCE_INSTRUCTION,
    Benchmark,
    get,
    name_conflicts,
)

__all__ = [
    "CONTRACT_DATE", "ARCHIVE_SUFFIXES", "EXCLUDED", "Issue", "ArchiveReport", "check_archive", "pack_directory",
    "sha256_file",
]

CONTRACT_DATE = "2026-12-14"
ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".zip")

#: Directories the guide says to exclude ("logs, TensorBoard events, wandb and Hydra run history"; the training data
#: and anything an evaluation wrote). Shipping one is an error: it inflates the archive and can carry holdout-adjacent
#: material the submitter is not allowed to send.
EXCLUDED = {
    "logs": "training logs",
    "evaluation": "an evaluation directory",
    "cached_data": "cached inputs",
    "wandb": "wandb run history",
    ".hydra": "Hydra run history",
    "cases": "training cases",
    "holdout": "holdout material",
}

#: Bytecode caches and editor droppings: never part of a submission, and stale bytecode from the submitter's machine has
#: no business on the platform's.
SKIPPED = frozenset({"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".DS_Store", "__MACOSX", ".ipynb_checkpoints"})
SKIPPED_SUFFIXES = (".pyc", ".pyo", ".swp", "~")

#: Mesh extensions: legitimate inside a fixture, not inside a submission (those are the training and holdout inputs).
MESH_SUFFIXES = (".vtu", ".vtp", ".vtm", ".stl")

_TEXT_LIMIT = 4 << 20  # a member larger than this is not read for inspection, only counted


@dataclass(frozen=True)
class Issue:
    """One finding: ``error`` refuses the archive, ``warning`` is something to look at before uploading."""
    level: str
    code: str
    message: str
    path: str = ""

    def as_dict(self) -> dict[str, str]:
        return {"level": self.level, "code": self.code, "message": self.message, "path": self.path}

    def __str__(self) -> str:
        where = f" [{self.path}]" if self.path else ""
        return f"{self.level}: {self.code}: {self.message}{where}"


@dataclass
class ArchiveReport:
    """What the archive is, and every check that ran on it."""
    path: Path
    size_bytes: int
    digest: str
    layout: str
    entries: int
    benchmark_id: str | None = None
    submission: dict[str, Any] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)
    contract_date: str = CONTRACT_DATE

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": "pinneapple-aiphysics-archive-check/v1", "contract_date": self.contract_date,
            "path": str(self.path), "size_bytes": self.size_bytes, "digest_sha256": self.digest,
            "layout": self.layout, "entries": self.entries, "benchmark_id": self.benchmark_id,
            "ok": self.ok, "submission": self.submission, "issues": [i.as_dict() for i in self.issues],
            "sources": [SOURCE_INSTRUCTION, SOURCE_GUIDE],
        }

    def write(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")
        return out

    def __str__(self) -> str:
        lines = [f"{self.path.name}: {self.layout} layout, {self.entries} entries, "
                 f"{self.size_bytes / 1e6:.1f} MB, sha256 {self.digest[:16]}..."]
        if self.benchmark_id:
            lines.append(f"  benchmarkId {self.benchmark_id}")
        lines.extend(f"  {issue}" for issue in self.issues)
        lines.append("  ready to upload" if self.ok else f"  refused here: {len(self.errors)} error(s)")
        return "\n".join(lines)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class _Members:
    """The archive's names, and the few files inspection needs, read without extracting anything to disk."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.names: list[str] = []
        self._read: Any = None
        lowered = path.name.lower()
        if lowered.endswith((".tar.gz", ".tgz", ".tar")):
            self.kind = "tar"
            self._archive = tarfile.open(path, "r:*")
        elif lowered.endswith(".zip"):
            self.kind = "zip"
            self._archive = zipfile.ZipFile(path)
        else:
            raise ValueError(f"{path.name} is not one of {', '.join(ARCHIVE_SUFFIXES)}")
        try:
            self.names = [m.name for m in (self._archive.getmembers() if self.kind == "tar"
                                           else self._archive.infolist())]
        except (tarfile.TarError, zipfile.BadZipFile) as error:
            raise ValueError(f"{path.name} cannot be read as a {self.kind} archive: {error}") from error

    def close(self) -> None:
        self._archive.close()

    def __enter__(self) -> _Members:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def dirs(self) -> set[str]:
        return {n.rstrip("/") for n, is_dir in self._isdir().items() if is_dir}

    def _isdir(self) -> dict[str, bool]:
        if self.kind == "tar":
            return {m.name: m.isdir() for m in self._archive.getmembers()}
        return {i.filename: i.is_dir() for i in self._archive.infolist()}

    def text(self, name: str) -> str | None:
        """The member's text, or ``None`` when it is absent, binary or too large to inspect."""
        if name not in self.names:
            return None
        try:
            if self.kind == "tar":
                member = self._archive.getmember(name)
                if member.size > _TEXT_LIMIT:
                    return None
                handle = self._archive.extractfile(member)
                if handle is None:
                    return None
                with handle:
                    return handle.read().decode("utf-8", "replace")
            info = self._archive.getinfo(name)
            if info.file_size > _TEXT_LIMIT:
                return None
            with self._archive.open(info) as handle:
                return io.TextIOWrapper(handle, encoding="utf-8", errors="replace").read()
        except (KeyError, tarfile.TarError, zipfile.BadZipFile):
            return None


def _root(names: list[str]) -> str:
    """The single top-level folder the layout lives under (``""`` when the files sit at the archive root)."""
    tops = {name.split("/", 1)[0] for name in names if name.strip("/")}
    if len(tops) == 1:
        only = tops.pop()
        if any(name.startswith(only + "/") for name in names):
            return only
    return ""


def _find(names: list[str], leaf: str) -> list[str]:
    """Members whose path ends with ``leaf`` (the layout's files live under one folder, whose name is the model's)."""
    return [name for name in names if name.rstrip("/").split("/")[-1] == leaf or name.rstrip("/").endswith("/" + leaf)]


def _yaml_get(data: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def _load_yaml(text: str | None) -> tuple[Any, str]:
    if text is None:
        return None, "missing"
    try:
        import yaml  # noqa: PLC0415 - optional at import time, present with the arena extra
    except ImportError:
        return None, "pyyaml not installed"
    try:
        return yaml.safe_load(text), ""
    except yaml.YAMLError as error:
        return None, f"not valid YAML: {error}"


def _plugin_class(source: str) -> tuple[list[str], set[str], bool, list[str]]:
    """The ``AIPhysicsModel`` subclasses in a plugin, their method names, ``requires_mesh``, and import problems."""
    problems: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [], set(), False, [f"plugin/__init__.py does not parse: {error}"]
    base_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "aiphysics_eval.byom_contract" or node.module.startswith("aiphysics_eval"):
                base_names |= {alias.name for alias in node.names}
    subclasses = [node.name for node in tree.body if isinstance(node, ast.ClassDef)
                  if any(isinstance(b, ast.Name) and b.id == "AIPhysicsModel"
                         or isinstance(b, ast.Attribute) and b.attr == "AIPhysicsModel" for b in node.bases)]
    if "AIPhysicsModel" not in base_names:
        problems.append("plugin/__init__.py does not import AIPhysicsModel from aiphysics_eval.byom_contract")
    methods: set[str] = set()
    requires_mesh = False
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in subclasses:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods.add(item.name)
                elif isinstance(item, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == "requires_mesh" for t in item.targets):
                    requires_mesh = True
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) \
                        and item.target.id == "requires_mesh":
                    requires_mesh = True
    return subclasses, methods, requires_mesh, problems


def _literal_strings(source: str) -> set[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    return {node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)}


def _check_byom(members: _Members, report: ArchiveReport, benchmark: Benchmark | None) -> None:
    def issue(level: str, code: str, message: str, path: str = "") -> None:
        report.issues.append(Issue(level, code, message, path))

    plugin_dir = str(report.submission.get("pluginDir") or "plugin").strip("/")
    entry = f"{plugin_dir}/__init__.py"
    name = next((n for n in members.names if n.rstrip("/") == entry
                 or n.rstrip("/").endswith("/" + entry)), None)
    if name is None:
        issue("error", "byom-plugin-missing",
              f"the BYOM layout needs {entry} inside the archive (one AIPhysicsModel subclass)")
        return
    source = members.text(name)
    if source is None:
        issue("error", "byom-plugin-unreadable", f"{entry} is binary or larger than {_TEXT_LIMIT} bytes")
        return
    subclasses, methods, requires_mesh, problems = _plugin_class(source)
    for message in problems:
        issue("error", "byom-import", message, name)
    if len(subclasses) != 1:
        issue("error", "byom-one-class",
              f"{entry} defines {len(subclasses)} AIPhysicsModel subclass(es) ({', '.join(subclasses) or 'none'}); "
              "the contract requires exactly one")
    for required in ("describe_parameters", "describe_outputs", "run_inference"):
        if required not in methods:
            issue("error", "byom-method", f"the plugin class does not define {required}()", name)
    if not requires_mesh:
        issue("warning", "byom-requires-mesh",
              "the plugin class does not declare requires_mesh; the sample sets it to True", name)
    strings = _literal_strings(source)
    for extra in (n for n in members.names if n.rstrip("/").endswith(".py")):
        text = members.text(extra)
        if text:
            strings |= _literal_strings(text)
            if TEMPLATE_MARKER in text:
                issue("warning", "byom-loader-template",
                      f"{extra} still carries the scaffolder's placeholder loader; its load() raises until replaced",
                      extra)
    if benchmark is not None:
        expected = {f for f in benchmark.fields} | {f"{f}_pred" for f in benchmark.fields}
        if not (strings & expected):
            issue("warning", "byom-output-names",
                  f"the plugin's source names none of the outputs {benchmark.id} scores "
                  f"({', '.join(sorted(expected))}); it may be writing into the wrong keys")
        for page, names in name_conflicts(benchmark.id):
            if not (strings & set(names)):
                issue("warning", "byom-output-names-conflict",
                      f"the two pages spell {benchmark.id}'s outputs differently: the registry writes "
                      f"{', '.join(benchmark.fields + benchmark.globals)}, {page} lists {', '.join(names)}; "
                      "confirm in the wizard which name the runner reads")


def _check_job_export(members: _Members, report: ArchiveReport) -> None:
    def issue(level: str, code: str, message: str, path: str = "") -> None:
        report.issues.append(Issue(level, code, message, path))

    names = [n for n in members.names if not n.endswith("/")]
    for leaf, required in (("modelMetadata.yaml", True), ("versionMetadata.yaml", True),
                           ("config.yaml", True)):
        found = _find(names, leaf)
        if not found and required:
            issue("error", "export-missing-file", f"the exported-job layout needs {leaf} in the archive")
    configs = [n for n in names if n.endswith("/params/config.yaml")]
    versions = [n for n in names if n.endswith("/versionMetadata.yaml")]
    if len(configs) > 1:
        issue("warning", "export-many-versions",
              f"{len(configs)} versions/<version>/params/config.yaml found; the instruction file says the version is "
              "the one the job exported, usually 0", configs[0])
    version_dir = Path(configs[0]).parent.parent.as_posix() if configs else ""
    if version_dir:
        for needed in ("statistics", "models/checkpoints"):
            if not any(n.startswith(f"{version_dir}/{needed}") for n in members.names):
                issue("error", "export-missing-dir",
                      f"the exported-job layout needs {version_dir}/{needed}/ (normalisation and the checkpoint "
                      "from the same run)", version_dir)
    checkpoints = [n for n in names if n.endswith(".pt")]
    if not checkpoints:
        issue("error", "export-no-checkpoint", "no .pt checkpoint in the archive")
    elif len(checkpoints) > 1:
        issue("warning", "export-many-checkpoints",
              f"{len(checkpoints)} checkpoints; the guide says to include only the one the plugin loads",
              checkpoints[0])
    for name in versions:
        data, problem = _load_yaml(members.text(name))
        if problem:
            issue("error", "export-version-metadata", problem, name)
            continue
        architecture = _yaml_get(data, "trainingConfig", "architecture", "name")
        if architecture is None:
            issue("error", "export-architecture-missing",
                  "versionMetadata.yaml does not name trainingConfig.architecture.name", name)
        elif architecture not in ARCHITECTURES:
            issue("error", "export-architecture",
                  f"architecture {architecture!r} is not one the export layout accepts "
                  f"({', '.join(ARCHITECTURES)})", name)


def _check_contents(members: _Members, report: ArchiveReport) -> None:
    root = _root(members.names)
    for name in members.names:
        relative = name[len(root) + 1:] if root and name.startswith(root + "/") else name
        parts = [p for p in relative.split("/") if p]
        for part in parts[:-1] if name.endswith("/") else parts:
            if part.lower() in EXCLUDED:
                report.issues.append(Issue(
                    "error", "excluded-directory",
                    f"the archive carries {EXCLUDED[part.lower()]} ({part}/); the guide says to exclude it", name))
                break
        if any(part in SKIPPED for part in parts) or name.lower().endswith(SKIPPED_SUFFIXES):
            report.issues.append(Issue(
                "warning", "cache-inside-archive",
                "a bytecode cache or editor file is inside the archive; it is not part of a submission and can shadow "
                "the source it was compiled from", name))
        if name.lower().endswith(MESH_SUFFIXES):
            report.issues.append(Issue(
                "warning", "mesh-inside-archive",
                "a mesh file is inside the archive; training and holdout meshes belong to the platform, not the "
                "submission", name))


def _check_submission(raw: dict[str, Any], report: ArchiveReport, benchmark_id: str | None) -> Benchmark | None:
    def issue(level: str, code: str, message: str) -> None:
        report.issues.append(Issue(level, code, message, "submission.json"))

    if raw.get("schemaVersion") != 1:
        issue("error", "submission-schema",
              f"schemaVersion must be 1 (found {raw.get('schemaVersion')!r})")
    declared = raw.get("benchmarkId")
    if not isinstance(declared, str) or not declared:
        issue("error", "submission-benchmark-id", "submission.json has no benchmarkId")
        return None
    report.benchmark_id = declared
    if declared in REJECTED:
        issue("error", "submission-benchmark-id-rejected", f"{declared} is not an accepted id: {REJECTED[declared]}")
        return None
    if declared not in BENCHMARKS:
        issue("error", "submission-benchmark-id-unknown",
              f"{declared} is not one of the {len(BENCHMARKS)} accepted ids")
        return None
    if benchmark_id and benchmark_id != declared:
        issue("error", "submission-benchmark-id-mismatch",
              f"submission.json declares {declared} but the check was asked for {benchmark_id}")
    if not isinstance(raw.get("displayName"), str) or not raw.get("displayName"):
        issue("warning", "submission-display-name",
              "no displayName; the wizard's is authoritative, this one is only the packaging label")
    if not isinstance(raw.get("architecture"), str) or not raw.get("architecture"):
        issue("error", "submission-architecture", "submission.json has no architecture")
    for key in ("trainingTimeSeconds",):
        if key in raw and not isinstance(raw[key], (int, float)):
            issue("error", "submission-type", f"{key} must be a number")
    if "hyperparameters" in raw and not isinstance(raw["hyperparameters"], dict):
        issue("error", "submission-type", "hyperparameters must be a JSON object")
    for key in ("trainingHardwareSummary", "trainingHardwareDetails", "architectureSummary"):
        if key in raw and not isinstance(raw[key], str):
            issue("error", "submission-type", f"{key} must be a string")
    return get(declared)


def check_archive(path: str | Path, benchmark_id: str | None = None, *, limit: int = ARCHIVE_LIMIT_BYTES
                  ) -> ArchiveReport:
    """Check one archive against the published contract, without extracting it or uploading it.

    ``benchmark_id`` is what the caller believes the submission is for; a disagreement with ``submission.json`` is an
    error. ``limit`` is the compressed-size ceiling (exposed so the check can be exercised on a small file).
    """
    archive = Path(path)
    if not archive.is_file():
        raise FileNotFoundError(f"no such archive: {archive}")
    size = archive.stat().st_size
    with _Members(archive) as members:
        report = ArchiveReport(path=archive, size_bytes=size, digest=sha256_file(archive), layout="unknown",
                               entries=len([n for n in members.names if not n.endswith("/")]))
        if not any(archive.name.lower().endswith(suffix) for suffix in ARCHIVE_SUFFIXES):
            report.issues.append(Issue("error", "archive-format",
                                       f"{archive.name} is not one of {', '.join(ARCHIVE_SUFFIXES)}"))
        if size > limit:
            report.issues.append(Issue("error", "archive-too-large",
                                       f"{size / 1e6:.1f} MB compressed exceeds the {limit / 1e6:.0f} MB limit"))
        submission_name = next((n for n in members.names if n.rstrip("/").split("/")[-1] == "submission.json"), None)
        benchmark: Benchmark | None = None
        if submission_name is None:
            report.issues.append(Issue("error", "submission-missing", "the archive has no submission.json"))
        else:
            text = members.text(submission_name)
            try:
                raw = json.loads(text or "")
            except json.JSONDecodeError as error:
                report.issues.append(Issue("error", "submission-json", f"submission.json is not valid JSON: {error}",
                                           submission_name))
                raw = None
            if isinstance(raw, dict):
                report.submission = raw
                benchmark = _check_submission(raw, report, benchmark_id)
            elif raw is not None:
                report.issues.append(Issue("error", "submission-json", "submission.json is not a JSON object",
                                           submission_name))
        has_plugin = any(n.rstrip("/").split("/")[-1] == "__init__.py" and "plugin" in n for n in members.names)
        has_export = bool([n for n in members.names if n.rstrip("/").endswith("versionMetadata.yaml")])
        if has_plugin and has_export:
            report.layout = "mixed"
            report.issues.append(Issue("warning", "archive-mixed-layout",
                                       "the archive has both a plugin/ entry point and an exported job; send one layout"))
        elif has_plugin:
            report.layout = "byom"
        elif has_export:
            report.layout = "job-export"
        if report.layout == "byom" or (report.layout == "unknown" and report.submission.get("modelType") == "byom"):
            _check_byom(members, report, benchmark)
        elif report.layout == "job-export":
            _check_job_export(members, report)
        else:
            report.issues.append(Issue("error", "archive-layout",
                                       "neither layout is present: no plugin/__init__.py and no versionMetadata.yaml"))
        if benchmark is not None and report.layout in ("byom",) and benchmark.layout == "job-export":
            report.issues.append(Issue("warning", "layout-not-preferred",
                                       f"{benchmark.id} is normally an exported training job; the plugin layout is "
                                       "for models that are not one"))
        _check_contents(members, report)
    return report


def pack_directory(root: str | Path, out: str | Path, *, extra: list[tuple[str, str | bytes]] | None = None
                   ) -> tuple[Path, ArchiveReport]:
    """Write ``root`` as a ``.tar.gz`` whose bytes depend only on its contents, then check the result.

    Members are sorted, mtimes fixed at 0 and the owner written as 0/0, so two runs on the same tree produce the same
    digest. ``extra`` writes additional files from memory, as ``(archive_path, text_or_bytes)``.
    """
    directory = Path(root)
    if not directory.is_dir():
        raise NotADirectoryError(f"not a directory: {directory}")
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def normalise(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mtime = 0
        info.mode = 0o755 if info.isdir() else 0o644
        return info

    # mtime=0 on the gzip header as well as on every member, or two packs of the same tree differ in their first bytes.
    with open(out_path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for path in sorted(directory.rglob("*")):
                relative = path.relative_to(directory)
                if any(part in SKIPPED for part in relative.parts) or path.name.lower().endswith(SKIPPED_SUFFIXES):
                    continue
                archive.add(path, arcname=relative.as_posix(), recursive=False, filter=normalise)
            for name, payload in sorted(extra or [], key=lambda item: item[0]):
                data = payload.encode("utf-8") if isinstance(payload, str) else payload
                info = normalise(tarfile.TarInfo(name))
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    return out_path, check_archive(out_path)
