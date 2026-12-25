"""``pp.datasets``: ready-made, verified datasets in one line.

    import pinneapple as pp
    pp.datasets.list()                                   # names
    pp.datasets.info("airfoil_rans_cst_re4e6")           # schema, splits, provenance, verification, licence
    test = pp.datasets.load("airfoil_rans_cst_re4e6", split="test")
    test["Cl"], test.columns, test.xy(["T0", "alpha_deg"], ["Cl"])

Each dataset is stored as npz files (no pickles) whose arrays are named ``<split>__<column>``: either one ``data.npz``
holding every split, or one ``<split>.npz`` per split (large datasets; a split may be sharded into ``<split>-NN.npz``,
concatenated along the rows on load, and only the requested split is downloaded). Small files are bundled with the
package; the others are downloaded once from the Hugging Face Hub (``PINNeAPPle-Labs/<name>``), checked against the
SHA-256 in the manifest and cached (see ``pinneapple_hub.zoo._artifacts``).
"""
from __future__ import annotations

import builtins
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import _artifacts as art

__all__ = ["list", "info", "load", "DatasetInfo", "DatasetSplit", "status", "split_files", "artifacts", "artifact", "design", "native_case", "native_file", "evidence_member"]


@dataclass
class DatasetInfo:
    name: str
    version: str
    title: str
    description: str
    license: str
    source: str
    verification: str
    splits: dict[str, dict[str, Any]]                # split -> {"n": rows, "description": ...}
    columns: dict[str, dict[str, str]]               # column -> {"unit", "description", "dtype"}
    citation: str = ""
    tags: builtins.list[str] = field(default_factory=builtins.list)
    hf_repo: str = ""
    revision: str = ""
    files: dict[str, dict[str, Any]] = field(default_factory=dict)
    split_rule: str = ""
    published: bool = True
    storage: str = ""
    artifact_commit: str = ""
    native_evidence_scope: dict[str, Any] = field(default_factory=builtins.dict)

    def to_markdown(self) -> str:
        size = sum(f.get("size", 0) for f in self.files.values())
        where = "bundled with the package" if all(f.get("bundled") for f in self.files.values()) else \
            "downloaded on first use"
        location = (f"GitHub raw @ {self.artifact_commit} (Hub not published)" if self.storage == "github-raw"
                    else f"Hub `{self.hf_repo}` @ {self.revision}" if self.published else "bundled (Hub not published)")
        lines = [f"# {self.title}", "", self.description, "",
                 f"`{self.name}` v{self.version} · licence {self.license} · {location} · "
                 f"{len(self.files)} file(s), {size / 1e6:.1f} MB, {where}", "",
                 "## Splits", "", "| Split | Rows | Content |", "|---|---|---|",
                 *(f"| `{s}` | {d['n']} | {d['description']} |" for s, d in self.splits.items()), "",
                 "## Columns", "", "| Column | Unit | Type | Description |", "|---|---|---|---|",
                 *(f"| `{c}` | {d['unit']} | {d['dtype']} | {d['description']} |" for c, d in self.columns.items()),
                 "", "## Provenance", "", self.source, "", "## Verification", "", self.verification, ""]
        if self.split_rule:
            lines += ["Split rule: " + self.split_rule, ""]
        if self.native_evidence_scope:
            q = self.native_evidence_scope
            if q.get("distributed_derivative_member_count"):
                lines += ["Evidence distribution: exact original members plus explicitly transformed public derivatives; original private members retained privately.",
                          f"{q['distributed_original_member_count']} exact original members and {q['distributed_derivative_member_count']} derivatives distributed; "
                          f"{q['private_staged_member_count']} of {q['original_member_count']} original members not distributed. Exact original and derivative hashes in evidence.json.", ""]
            else:
                lines += ["Native evidence distribution: compact subset of exact originals; full original remains staged privately.",
                          f"{q['distributed_member_count']} distributed members / {q['original_member_count']} original; "
                          f"{q['private_staged_member_count']} original members are not distributed. Exact omission hashes in evidence.json.", ""]
        card = audit_card(self.name)
        if card is not None:
            lines += [_audit_markdown(card), ""]
        lines += ["## Citation", "", self.citation or "(none)", ""]
        return "\n".join(lines)


class DatasetSplit(dict):
    """One split: ``{column: np.ndarray}`` (all columns have ``n_rows`` entries) plus ``name``, ``split``, ``info``."""

    def __init__(self, data: dict[str, np.ndarray], name: str, split: str, ds_info: DatasetInfo):
        super().__init__(data)
        self.name, self.split, self.info = name, split, ds_info

    @property
    def columns(self) -> builtins.list[str]:
        return builtins.list(self.keys())

    @property
    def n_rows(self) -> int:
        return len(next(iter(self.values()))) if self else 0

    def xy(self, inputs: Sequence[str], outputs: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """(n, len(inputs)) and (n, len(outputs)) float arrays; a missing output column is all NaN."""
        missing = [c for c in inputs if c not in self]
        if missing:
            raise KeyError(f"{self.name}/{self.split} has no columns {missing}; columns: {self.columns}")
        X = np.stack([np.asarray(self[c], float) for c in inputs], 1)
        Y = np.stack([np.asarray(self[c], float) if c in self else np.full(self.n_rows, np.nan) for c in outputs], 1)
        return X, Y

    def to_pandas(self):
        import pandas as pd
        return pd.DataFrame(dict(self))

    def __repr__(self) -> str:
        return f"<{self.name}[{self.split}]: {self.n_rows} rows x {len(self)} columns {self.columns}>"


AUDIT_DIR = Path(__file__).resolve().parent / "audit_cards"


def audit_card(name: str) -> dict[str, Any] | None:
    """The stored physics audit card of a dataset (``pinneapple_data.audit``), or None when it was not audited."""
    p = AUDIT_DIR / f"{name}.json"
    return json.loads(p.read_text()) if p.is_file() else None


def _audit_markdown(card: dict[str, Any]) -> str:
    rows = [f"| {c['id']} | {c['status']} | {c['summary']} |" for c in card["checks"]]
    return "\n".join([f"## Physics audit ({card['decision'].upper()})", "",
                      "Generated by `pp.datasets.audit` (`pinneapple_data.audit`).", "",
                      "| Check | Status | Result |", "|---|---|---|", *rows])


def audit(name: str, *, offline: bool | None = None, save: bool = False, **kw):
    """Physics audit of a dataset (:func:`pinneapple_data.audit.audit_zoo_dataset`): residual of every sample
    against its PDE where one is stated, declared constraints, diversity, duplicates, train/test leakage and units.
    ``save=True`` stores the card with the package (shown in :meth:`DatasetInfo.to_markdown`)."""
    from pinneapple_data.audit import audit_zoo_dataset
    card = audit_zoo_dataset(name, offline=offline, **kw)
    if save:
        AUDIT_DIR.mkdir(exist_ok=True)
        card.to_json(AUDIT_DIR / f"{name}.json")
    return card


def list() -> builtins.list[str]:  # noqa: A001 - mirrors pp.zoo.list()
    """Names of the shipped datasets."""
    return sorted(art.manifest()["datasets"])


def info(name: str) -> DatasetInfo:
    e = art.entry("datasets", name)
    return DatasetInfo(name=name, version=e["version"], title=e["title"], description=e["description"],
                       license=e["license"], source=e["source"], verification=e["verification"], splits=e["splits"],
                       columns=e["columns"], citation=e.get("citation", ""), tags=e.get("tags", []),
                       hf_repo=e["hf_repo"], revision=e["revision"], files=e["files"],
                       split_rule=e.get("split_rule", ""), published=e.get("published", True),
                       storage=e.get("storage", ""), artifact_commit=e.get("artifact_commit", ""),
                       native_evidence_scope=e.get("native_evidence_scope", {}))


def split_files(name: str, split: str | None = None) -> builtins.list[str]:
    """Files holding ``split`` (all files when None): ``data.npz``, or ``<split>.npz`` / ``<split>-NN.npz``."""
    entry = art.entry("datasets", name)
    # A declared archived inference NPZ is not a table split; it is available
    # through artifact() with the same immutable checksum contract.
    auxiliary = entry.get("inference_artifact")
    files = sorted(f for f in entry["files"] if f.endswith(".npz") and f != auxiliary)
    if "data.npz" in files or split is None:
        return files
    return [f for f in files if re.fullmatch(rf"{re.escape(split)}(-\d+)?\.npz", f)]


def _read(name: str, offline: bool | None, split: str | None = None) -> dict[str, dict[str, np.ndarray]]:
    parts: dict[str, dict[str, builtins.list[np.ndarray]]] = {}
    for fn in split_files(name, split):
        path = art.fetch("datasets", name, fn, offline=offline)
        with np.load(path, allow_pickle=False) as z:
            for key in z.files:
                s, col = key.split("__", 1)
                parts.setdefault(s, {}).setdefault(col, []).append(z[key])
    return {s: {c: v[0] if len(v) == 1 else np.concatenate(v) for c, v in cols.items()} for s, cols in parts.items()}


def load(name: str, split: str | None = None, *, offline: bool | None = None):
    """A split (:class:`DatasetSplit`), or ``{split: DatasetSplit}`` for all of them when ``split`` is None.

    A name that is not a zoo dataset is looked up in :mod:`pinneapple_data.registry` (#528), so
    ``pp.datasets.load("pdebench")`` answers with that entry's licence and the reader that reads it instead of a bare
    ``KeyError``; the zoo stays the only place its own artifacts are read from.
    """
    if name not in list():
        return _from_registry(name, split, offline)
    ds_info = info(name)
    if split is not None and split not in ds_info.splits:
        raise KeyError(f"{name} has no split {split!r}; splits: {sorted(ds_info.splits)}")
    data = _read(name, offline, split)
    if split is None:
        return {s: DatasetSplit(d, name, s, ds_info) for s, d in data.items()}
    if split not in data:
        raise KeyError(f"{name} has no split {split!r}; splits: {sorted(data)}")
    return DatasetSplit(data[split], name, split, ds_info)


def _from_registry(name: str, split: str | None, offline: bool | None):
    """The non-zoo name, through the registry: an entry loads, an entry without a reader says why, and an unknown name
    still raises the ``KeyError`` a caller expects."""
    entry = None
    try:
        from pinneapple_data import registry as R
        entry = R.get(name)
    except KeyError:
        entry = None
    except Exception:                            # noqa: BLE001 - a registry that does not import is not a zoo error
        entry = None
    if entry is None:
        raise KeyError(f"{name!r} is not a zoo dataset (see pp.zoo.datasets.list()) nor a registry entry "
                       f"(see pinneapple_data.registry.list())") from None
    if entry.kind != "dataset":
        raise KeyError(f"{name!r} is a {entry.kind} in the registry, not a dataset")
    return R.load(name, split=split, offline=offline, quiet=True)


def status(name: str) -> dict[str, str]:
    """Where the files resolve from right now (bundled | cached | remote), without downloading."""
    return art.status("datasets", name)


def _register_with_data_registry() -> None:
    """Expose the zoo datasets through ``pinneapple_data.datasets.DatasetRegistry`` as ``zoo/<name>``."""
    try:
        from pinneapple_data.datasets.registry import DatasetInfo as _DI
        from pinneapple_data.datasets.registry import DatasetRegistry
    except Exception:  # pragma: no cover - pinneapple_data is optional here
        return
    for n in list():
        e = art.entry("datasets", n)
        DatasetRegistry.register(
            _DI(id=f"zoo/{n}", name=e["title"], category="zoo", description=e["description"],
                fields=sorted(e["columns"]), tags=e.get("tags", []), license=e["license"],
                reference=e.get("citation", "")),
            lambda split="test", _n=n, **kw: dict(load(_n, split=split, **kw)))


_register_with_data_registry()


def artifacts(name: str) -> dict[str, dict[str, Any]]:
    """Declared checksummed files, including original geometry/field and campaign evidence archives."""
    return {k: dict(v) for k, v in art.entry("datasets", name)["files"].items()}


def artifact(name: str, filename: str, *, offline: bool | None = None) -> Path:
    """Resolve one declared file, verify SHA-256, and never implicitly extract an archive."""
    return art.fetch("datasets", name, filename, offline=offline)


def design_from_split(data: DatasetSplit, label: str) -> dict[str, np.ndarray]:
    """Return exact normalized input/target arrays of a campaign design (no padded geometry)."""
    if "point_offsets" not in data or "query_offsets" not in data:
        raise ValueError("not a campaign design dataset")
    matches = np.flatnonzero(data["label"] == label)
    if len(matches) != 1:
        raise KeyError(label)
    i = int(matches[0])
    p0, p1 = data["point_offsets"][i:i+2]
    q0, q1 = data["query_offsets"][i:i+2]
    out = {k: data[k][p0:p1] for k in ("points", "normals")}
    out.update({k: data[k][q0:q1] for k in ("query", "target", "local") if k in data})
    out["params"] = data["conditioning"][i]
    return out


def design(name: str, label: str, *, split: str | None = None,
           offline: bool | None = None) -> dict[str, np.ndarray]:
    """Retrieve normalized original geometry, query, conditioning and native target by design label."""
    if split is not None:
        return design_from_split(load(name, split=split, offline=offline), label)
    for s in info(name).splits:
        try:
            return design_from_split(load(name, split=s, offline=offline), label)
        except KeyError:
            continue
    raise KeyError(f"{name}: no design {label!r}")

def evidence_member(name: str, member: str, *, offline: bool | None = None) -> bytes:
    """Read one exact declared archive member; checks the archive and original/derived member hash.

    Never extracts a ZIP tree or resolves an arbitrary path supplied by the caller.
    """
    import hashlib
    import zipfile

    index = json.loads(artifact(name, "evidence.json", offline=offline).read_text())
    members = {m["name"]: m for m in index.get("members", [])}
    if member not in members:
        # Original standalone external experiment archive format.
        if member not in index.get("original_member_sha256", {}) or member in index.get("omitted_from_evidence_zip", []):
            raise KeyError(f"{name}: evidence member {member!r} was not distributed")
        members[member] = {"sha256": index["original_member_sha256"][member]}
    m = members[member]
    with zipfile.ZipFile(artifact(name, m.get("archive", "evidence.zip"), offline=offline)) as z:
        raw = z.read(m.get("stored_name", member))
    if hashlib.sha256(raw).hexdigest() != m["sha256"] or ("size" in m and len(raw) != m["size"]):
        raise art.ChecksumMismatchError(f"{name}: original/derived member {member} differs from index")
    return raw


def native_file(name: str, label: str, filename: str, *, offline: bool | None = None) -> bytes:
    """Read a recorded exact native file (for example surface.obj) or explicitly named public derivative."""
    return evidence_member(name, f"native/{label}/{filename}", offline=offline)


def native_case(name: str, label: str, *, offline: bool | None = None) -> dict[str, Any]:
    """Return original native geometry and fields, and original or explicitly redacted provenance.

    No connectivity/CAD is synthesized. A study with no physical CAD returns only original numerical geometry.
    A byte-distinct public provenance derivative includes its original and derived digests.
    """
    import io

    index = json.loads(artifact(name, "evidence.json", offline=offline).read_text())
    prefix = f"native/{label}/"
    members = [m for m in index.get("members", []) if m["name"].startswith(prefix)]
    if not members:
        omitted = [m for m in index.get("compact_omitted_members", []) if m["name"].startswith(prefix)]
        if index.get("compact_distribution") and omitted:
            return {"native_evidence_scope": index["compact_distribution"], "omitted_native_files": omitted,
                    "missing_standardized_files": ["geometry.npz", "native_fields.npz", "provenance.json"],
                    "native_files": []}
        raise KeyError(f"{name}: native case {label!r} was not distributed")
    result = {}
    missing = []
    for key, ext in (("geometry", "npz"), ("native_fields", "npz"), ("provenance", "json")):
        try:
            raw = native_file(name, label, f"{key}.{ext}", offline=offline)
        except KeyError:
            if ext != "json":
                missing.append(f"{key}.{ext}")
                continue
            original = f"native/{label}/{key}.{ext}"
            matches = [m for m in index.get("redaction_transformations", []) if m["original_name"] == original]
            if len(matches) != 1:
                missing.append(f"{key}.{ext}")
                continue
            transformation = matches[0]
            raw = evidence_member(name, transformation["derived_name"], offline=offline)
            result["provenance_redaction"] = transformation
        if ext == "json":
            result[key] = json.loads(raw)
        else:
            with np.load(io.BytesIO(raw), allow_pickle=False) as payload:
                result[key] = {k: payload[k] for k in payload.files}
    if index.get("compact_distribution"):
        result["native_evidence_scope"] = index["compact_distribution"]
        result["omitted_native_files"] = [m for m in index.get("compact_omitted_members", [])
                                           if m["name"].startswith(prefix)]
    if missing:
        # Earlier native solvers retained INP/FRD and solver-specific arrays, not
        # necessarily the later common geometry/native_fields NPZ contract.
        result["missing_standardized_files"] = missing
        result["native_files"] = [{**m, "filename": m["name"].removeprefix(prefix)} for m in members]
        if any(m["name"] == prefix + "lpm_fields.npz" for m in members):
            with np.load(io.BytesIO(native_file(name, label, "lpm_fields.npz", offline=offline)),
                         allow_pickle=False) as payload:
                result["lpm_fields"] = {k: payload[k] for k in payload.files}
    return result
