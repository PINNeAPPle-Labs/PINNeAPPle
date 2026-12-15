"""The lab's database where several people write at once: Postgres for the index, object storage for the files (#443).

:class:`pinneapple_lab.store.LabStore` keeps the runs in folders and the index in one SQLite file, which is right for
one machine and wrong for a shared one: two writers to one SQLite file serialise, and a laptop's disk is not where a
team keeps its results. This module is the same database in the shape a server needs:

* the index in Postgres (``postgresql://...``), which serialises writers properly and can be backed up on its own;
* the run folders in an object store addressed through fsspec -- ``s3://bucket/lab``, ``file:///mnt/lab`` for a shared
  volume, ``memory://lab`` for tests.

The SQL is plain PEP 249 and portable: the same statements run on SQLite and on Postgres (``ON CONFLICT ... DO
UPDATE``, no ``INSERT OR REPLACE``), so the whole store is tested here against SQLite and the Postgres path is the
same code behind a different connector. Nothing in this module is needed by a single-user lab, and the default
:class:`LabStore` is untouched.

    from pinneapple_lab.remote import RemoteLabStore

    lab = RemoteLabStore("postgresql://lab@db:5432/lab", objects="s3://results/lab")
    lab.index_run(record, metrics, datasets)      # the same three arguments LabStore takes
    lab.runs("oscillator", status="completed")    # read back, from any machine
    lab.put_run_dir("/path/to/runs/oscillator/abc")   # the folder and its files to the object store

Requires the ``[postgres]`` extra (``psycopg[binary]``) and, for ``s3://``, an fsspec filesystem with credentials
configured; ``file://`` and ``memory://`` need nothing beyond fsspec.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import closing
from typing import Any

from pinneapple_core.errors import NotSupported

# The same tables as the local lab, written so that SQLite and Postgres both accept them. Times are kept as epoch
# seconds (REAL/DOUBLE PRECISION) instead of a timestamp type, which is what the local store does and what makes one
# statement valid in both.
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY, experiment TEXT NOT NULL, version TEXT, params TEXT, status TEXT,
        started DOUBLE PRECISION, finished DOUBLE PRECISION, seconds DOUBLE PRECISION, checks_total INTEGER,
        checks_failed INTEGER, metrics TEXT, git TEXT, error TEXT, tags TEXT)""",
    "CREATE TABLE IF NOT EXISTS metrics (run_id TEXT, name TEXT, value DOUBLE PRECISION, "
    "PRIMARY KEY (run_id, name))",
    "CREATE TABLE IF NOT EXISTS datasets (run_id TEXT, name TEXT, n_samples INTEGER, path TEXT, "
    "PRIMARY KEY (run_id, name))",
    "CREATE INDEX IF NOT EXISTS runs_experiment ON runs (experiment)",
)

_RUN_COLUMNS = ("run_id", "experiment", "version", "params", "status", "started", "finished", "seconds",
                "checks_total", "checks_failed", "metrics", "git", "error", "tags")


def _is_postgres(dsn: str) -> bool:
    return dsn.startswith(("postgres://", "postgresql://"))


def _connect(dsn: str):
    """A DB-API connection: stdlib SQLite, or psycopg for Postgres (an optional dependency)."""
    if _is_postgres(dsn):
        try:
            import psycopg
        except ImportError as exc:                      # pragma: no cover - depends on the environment
            raise NotSupported("the lab's Postgres index needs psycopg: pip install 'psycopg[binary]', or "
                               "pip install 'pinneapple[postgres]'") from exc
        return psycopg.connect(dsn)
    if dsn.startswith("sqlite://"):
        import sqlite3
        path = dsn[len("sqlite://"):] or ":memory:"
        conn = sqlite3.connect(path, timeout=60)
        conn.row_factory = sqlite3.Row
        return conn
    raise NotSupported(f"unknown database {dsn!r}: expected postgresql://..., sqlite:///... or sqlite://:memory:")


class ObjectStore:
    """Run folders in an fsspec filesystem, so the files live beside the index and not on one machine's disk.

    ``url`` is anything fsspec understands -- ``s3://bucket/prefix``, ``gs://...``, ``file:///mnt/lab``, or
    ``memory://lab`` in tests. Paths inside it are relative, ``<experiment>/<run_id>``, which is the same shape as the
    local ``runs/`` folder.
    """

    def __init__(self, url: str):
        try:
            import fsspec
        except ImportError as exc:                      # pragma: no cover - fsspec is a declared dependency
            raise NotSupported("object storage for the lab needs fsspec") from exc
        self.url = url
        self.fs, self.root = fsspec.core.url_to_fs(url)

    def _path(self, rel: str) -> str:
        return f"{self.root.rstrip('/')}/{rel.strip('/')}" if self.root else rel.strip("/")

    def exists(self, rel: str) -> bool:
        return bool(self.fs.exists(self._path(rel)))

    def put_dir(self, local_dir: str, rel: str | None = None) -> str:
        """Copy a run folder into the store; ``rel`` defaults to ``<experiment>/<run_id>`` read from ``run.json``."""
        rel = rel or self._rel_from_run_json(local_dir)
        self.fs.put(local_dir, self._path(rel), recursive=True)
        return rel

    def get_dir(self, rel: str, local_dir: str | None = None) -> str:
        """Copy a run folder back out of the store and return the folder that holds it.

        The copy lands in a *new* subfolder of ``local_dir`` (a fresh temporary one by default): fsspec copies a
        source into an existing destination as a subdirectory named after it, so asking for the destination itself
        would leave the caller guessing whether the files are one level down.
        """
        local_dir = local_dir or tempfile.mkdtemp(prefix="pplab-")
        target = os.path.join(local_dir, "run")
        self.fs.get(self._path(rel), target, recursive=True)
        return target

    def delete_dir(self, rel: str) -> None:
        self.fs.rm(self._path(rel), recursive=True)

    @staticmethod
    def _rel_from_run_json(local_dir: str) -> str:
        with open(os.path.join(local_dir, "run.json")) as fh:
            rec = json.load(fh)
        return f"{rec['experiment']}/{rec['run_id']}"


class RemoteLabStore:
    """The lab index on a shared database, and the run folders in object storage.

    The three arguments of :meth:`index_run` and the shape of what :meth:`runs` returns are the same as
    :class:`~pinneapple_lab.store.LabStore`, so a server can be pointed at either without changing what it reads.
    """

    def __init__(self, dsn: str, *, objects: str | None = None):
        self.dsn = dsn
        self.placeholder = "%s" if _is_postgres(dsn) else "?"
        self.objects = ObjectStore(objects) if objects else None
        with closing(self._conn()) as c:
            self._commit(c)
            for statement in _SCHEMA:
                c.execute(statement)
            self._commit(c)

    # -- connection --------------------------------------------------------
    def _conn(self):
        return _connect(self.dsn)

    @staticmethod
    def _commit(c) -> None:
        commit = getattr(c, "commit", None)
        if commit is not None:
            commit()

    def _q(self, sql: str) -> str:
        """Rewrite ``?`` placeholders for the driver in use, so one statement serves both."""
        return sql.replace("?", self.placeholder) if self.placeholder != "?" else sql

    # -- writing -----------------------------------------------------------
    def index_run(self, record: dict[str, Any], metrics: dict[str, Any],
                  datasets: dict[str, dict[str, Any]]) -> None:
        checks = record.get("validation", {})
        values = (record["run_id"], record["experiment"], record.get("version"),
                  json.dumps(record.get("params", {}), sort_keys=True), record.get("status"),
                  record.get("started"), record.get("finished"), record.get("seconds"),
                  checks.get("total", 0), checks.get("failed", 0), json.dumps(metrics), record.get("git"),
                  record.get("error"), json.dumps(record.get("tags", [])))
        updates = ", ".join(f"{col} = excluded.{col}" for col in _RUN_COLUMNS if col != "run_id")
        with closing(self._conn()) as c:
            c.execute(self._q(f"INSERT INTO runs ({', '.join(_RUN_COLUMNS)}) VALUES "
                              f"({', '.join('?' * len(_RUN_COLUMNS))}) ON CONFLICT (run_id) DO UPDATE SET {updates}"),
                      values)
            c.execute(self._q("DELETE FROM metrics WHERE run_id = ?"), (record["run_id"],))
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    c.execute(self._q("INSERT INTO metrics (run_id, name, value) VALUES (?, ?, ?)"),
                              (record["run_id"], k, float(v)))
            c.execute(self._q("DELETE FROM datasets WHERE run_id = ?"), (record["run_id"],))
            for name, card in datasets.items():
                c.execute(self._q("INSERT INTO datasets (run_id, name, n_samples, path) VALUES (?, ?, ?, ?)"),
                          (record["run_id"], name, card.get("n_samples", 0), card.get("path", "")))
            self._commit(c)

    def index_run_dir(self, run_dir: str, rel: str | None = None) -> dict[str, Any]:
        """Index a finished run folder and copy it to the object store: the one call a remote runner needs."""
        with open(os.path.join(run_dir, "run.json")) as fh:
            record = json.load(fh)
        metrics_path = os.path.join(run_dir, "metrics.json")
        metrics = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}
        cards: dict[str, dict[str, Any]] = {}
        ddir = os.path.join(run_dir, "datasets")
        if os.path.isdir(ddir):
            for name in sorted(os.listdir(ddir)):
                card_path = os.path.join(ddir, name, "card.json")
                if os.path.exists(card_path):
                    card = json.load(open(card_path))
                    card["path"] = f"{record['experiment']}/{record['run_id']}/datasets/{name}"
                    cards[card.get("name", name)] = card
        if self.objects:
            self.objects.put_dir(run_dir, rel or f"{record['experiment']}/{record['run_id']}")
        self.index_run(record, metrics, cards)
        return record

    # -- reading -----------------------------------------------------------
    def runs(self, experiment: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        q, args = "SELECT * FROM runs WHERE 1=1", []
        if experiment:
            q += " AND experiment = ?"
            args.append(experiment)
        if status:
            q += " AND status = ?"
            args.append(status)
        with closing(self._conn()) as c:
            cur = c.execute(self._q(q + " ORDER BY started"), args)
            names = [d[0] for d in cur.description]
            rows = [dict(zip(names, row, strict=False)) for row in cur.fetchall()]
        for r in rows:
            r["params"] = json.loads(r["params"] or "{}")
            r["metrics"] = json.loads(r["metrics"] or "{}")
            r["tags"] = json.loads(r["tags"] or "[]")
        return rows

    def get(self, run_id: str) -> dict[str, Any]:
        rows = [r for r in self.runs() if r["run_id"] == run_id]
        if not rows:
            raise KeyError(run_id)
        r = rows[0]
        r["dir"] = f"{r['experiment']}/{run_id}"
        return r

    def table(self, experiment: str):
        """Runs of one experiment as a pandas DataFrame: params and metrics as columns."""
        import pandas as pd
        rows = []
        for r in self.runs(experiment):
            row = {"run_id": r["run_id"], "status": r["status"], "seconds": r["seconds"],
                   "checks_failed": r["checks_failed"]}
            row.update({f"param.{k}": v for k, v in r["params"].items()})
            row.update({f"metric.{k}": v for k, v in r["metrics"].items() if not isinstance(v, (list, dict))})
            rows.append(row)
        return pd.DataFrame(rows)

    def status(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        with closing(self._conn()) as c:
            cur = c.execute("SELECT experiment, status, COUNT(*) FROM runs GROUP BY experiment, status")
            for experiment, status, n in cur.fetchall():
                out.setdefault(experiment, {})[status] = int(n)
        return out

    def datasets(self, experiment: str | None = None, name: str | None = None) -> list[dict[str, Any]]:
        q = "SELECT d.*, r.experiment, r.status FROM datasets d JOIN runs r ON d.run_id = r.run_id WHERE 1=1"
        args: list[Any] = []
        if experiment:
            q += " AND r.experiment = ?"
            args.append(experiment)
        if name:
            q += " AND d.name = ?"
            args.append(name)
        with closing(self._conn()) as c:
            cur = c.execute(self._q(q), args)
            names = [d[0] for d in cur.description]
            return [dict(zip(names, row, strict=False)) for row in cur.fetchall()]

    def samples(self, experiment: str, name: str, *, status: str = "completed",
                with_params: bool = True) -> Iterator[dict[str, Any]]:
        """Every sample of dataset ``name`` over the runs of ``experiment``, read out of the object store.

        The shards are pulled to a temporary folder one run at a time and deleted after that run's samples are
        yielded, so a whole dataset never has to fit on the reading machine.
        """
        if not self.objects:
            raise NotSupported("samples() reads the run folders, so RemoteLabStore needs objects=... to serve them")
        from .dataset import read_dataset
        runs = {r["run_id"]: r for r in self.runs(experiment, status=status)}
        for d in self.datasets(experiment, name):
            run = runs.get(d["run_id"])
            if run is None:
                continue
            tmp = self.objects.get_dir(d["path"].rsplit("/datasets/", 1)[0])
            try:
                for sample in read_dataset(os.path.join(tmp, "datasets", name)):
                    sample["_run_id"] = d["run_id"]
                    if with_params:
                        sample.update({f"param.{k}": v for k, v in run["params"].items()})
                    yield sample
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
