"""SQLite-backed conversation log for every ``pinneapple_llm`` LLM call.

Zero extra dependency (``sqlite3`` is Python stdlib). Every call through
``draft.py``'s ``_call_anthropic``/``_call_openai``/``local_llm``'s
``_call_ollama`` is logged here when a store is configured -- this is
useful for two independent reasons: (1) auditability (every physics-
relevant LLM interaction this library made is inspectable and replayable,
not just trusted after the fact -- the same transparency principle
``PhysicsGuardrail`` applies to *results*, applied here to *inputs*), and
(2) it is the dataset :mod:`finetune` fine-tunes a local model on.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from typing import Any

_DEFAULT_DB_PATH = os.path.expanduser("~/.pinneapple/conversations.sqlite3")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    module TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT,
    system_prompt TEXT,
    user_prompt TEXT NOT NULL,
    response TEXT NOT NULL,
    metadata_json TEXT
);
"""

# Columns added after the first release. Kept as separate ALTERs so an existing
# database file picks them up on the next construct instead of needing a rebuild.
_MIGRATIONS = (
    ("accepted", "INTEGER"),
    ("validation_json", "TEXT"),
    ("run_id", "TEXT"),
)


@dataclass
class ConversationRecord:
    id: int
    timestamp: float
    module: str
    provider: str
    model: str | None
    system_prompt: str | None
    user_prompt: str
    response: str
    metadata: dict[str, Any] = field(default_factory=dict)
    accepted: bool | None = None
    validation: dict[str, Any] = field(default_factory=dict)
    run_id: str | None = None


class ConversationStore:
    """Thin SQLite wrapper. Safe to construct repeatedly (opens/creates
    the DB file each time); not held open across calls, so it's safe to
    share a path across processes/threads without extra locking beyond
    what SQLite itself provides.

    A row records the exchange when it happens, and the verdict afterwards:
    ``log()`` sets ``last_id`` so the caller that validated the answer can
    call :meth:`record_verdict` on that row. Until it does, ``accepted`` is
    ``None`` -- "not checked yet", which is different from ``False``.
    """

    def __init__(self, db_path: str = _DEFAULT_DB_PATH):
        self.db_path = db_path
        self.last_id: int | None = None
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(_SCHEMA)
            have = {r[1] for r in conn.execute("PRAGMA table_info(conversations)")}
            for name, kind in _MIGRATIONS:
                if name not in have:
                    conn.execute(f"ALTER TABLE conversations ADD COLUMN {name} {kind}")
            conn.commit()

    def log(
        self,
        *,
        module: str,
        provider: str,
        user_prompt: str,
        response: str,
        model: str | None = None,
        system_prompt: str | None = None,
        metadata: dict[str, Any] | None = None,
        accepted: bool | None = None,
        validation: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> int:
        with closing(sqlite3.connect(self.db_path)) as conn:
            cur = conn.execute(
                "INSERT INTO conversations (timestamp, module, provider, model, system_prompt, "
                "user_prompt, response, metadata_json, accepted, validation_json, run_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (time.time(), module, provider, model, system_prompt, user_prompt, response,
                 json.dumps(metadata or {}), None if accepted is None else int(accepted),
                 json.dumps(validation) if validation is not None else None, run_id),
            )
            conn.commit()
            self.last_id = cur.lastrowid
            return cur.lastrowid

    def record_verdict(
        self,
        conversation_id: int,
        *,
        accepted: bool,
        validation: dict[str, Any] | None = None,
    ) -> None:
        """Write back what the caller decided about an already-logged answer."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                "UPDATE conversations SET accepted = ?, validation_json = ? WHERE id = ?",
                (int(accepted), json.dumps(validation or {}), conversation_id),
            )
            conn.commit()

    def acceptance_rate(self, *, module: str | None = None) -> dict[str, Any]:
        """How many answers were accepted, refused, or never checked, per module."""
        sql = ("SELECT module, COUNT(*), SUM(COALESCE(accepted, 0)), "
               "SUM(CASE WHEN accepted IS NULL THEN 1 ELSE 0 END) FROM conversations")
        params: tuple = ()
        if module is not None:
            sql += " WHERE module = ?"
            params = (module,)
        sql += " GROUP BY module ORDER BY module"
        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute(sql, params).fetchall()
        return {
            r[0]: {"total": r[1], "accepted": r[2] or 0, "unchecked": r[3] or 0,
                   "refused": (r[1] - (r[2] or 0) - (r[3] or 0))}
            for r in rows
        }

    def query(self, *, module: str | None = None, limit: int = 100,
              accepted_only: bool = False) -> list[ConversationRecord]:
        sql = ("SELECT id, timestamp, module, provider, model, system_prompt, user_prompt, response, "
               "metadata_json, accepted, validation_json, run_id FROM conversations")
        where, params = [], ()
        if module is not None:
            where.append("module = ?")
            params = params + (module,)
        if accepted_only:
            where.append("accepted = 1")
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY timestamp DESC LIMIT ?"
        params = params + (limit,)
        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            ConversationRecord(
                id=r[0], timestamp=r[1], module=r[2], provider=r[3], model=r[4],
                system_prompt=r[5], user_prompt=r[6], response=r[7], metadata=json.loads(r[8] or "{}"),
                accepted=None if r[9] is None else bool(r[9]),
                validation=json.loads(r[10] or "{}"), run_id=r[11],
            )
            for r in rows
        ]

    def export_jsonl(self, out_path: str, *, module: str | None = None,
                     accepted_only: bool = True) -> str:
        """Export logged (prompt, response) pairs as a JSONL file in a
        standard instruction-tuning shape (``{"prompt": ..., "response":
        ...}`` per line, ``system_prompt`` folded into ``prompt`` when
        present) -- ready for :mod:`finetune`.

        Exports only answers that were accepted by default: a model fine-tuned
        on its own refused output learns the mistakes the validators caught.
        """
        records = self.query(module=module, limit=10_000_000, accepted_only=accepted_only)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            for r in records:
                prompt = r.user_prompt if not r.system_prompt else f"{r.system_prompt}\n\n{r.user_prompt}"
                f.write(json.dumps({"prompt": prompt, "response": r.response}) + "\n")
        return out_path

    def __len__(self) -> int:
        with closing(sqlite3.connect(self.db_path)) as conn:
            return conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
