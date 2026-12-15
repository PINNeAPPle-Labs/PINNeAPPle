"""Explicit local memory; no automatic external synchronization."""
import sqlite3
from pathlib import Path


class AgentMemory:
    def __init__(self, workspace):
        root = Path(workspace).resolve()
        folder = root / ".pinneapple"
        folder.mkdir(parents=True, exist_ok=True)
        if not folder.resolve().is_relative_to(root):
            raise ValueError("memory directory outside workspace")
        path = folder / "agent_memory.sqlite3"
        if path.is_symlink():
            raise ValueError("symlink memory database")
        self.db = sqlite3.connect(path)
        self.db.execute("""CREATE TABLE IF NOT EXISTS memory (
            id INTEGER PRIMARY KEY, agent TEXT NOT NULL, scope TEXT NOT NULL,
            content TEXT NOT NULL, source TEXT NOT NULL,
            created TEXT DEFAULT CURRENT_TIMESTAMP)""")
        self.db.commit()

    def remember(self, agent, content, source, scope="private"):
        if scope not in {"private", "shared"} or not source:
            raise ValueError("scope and source required")
        with self.db:
            return self.db.execute("INSERT INTO memory(agent,scope,content,source) VALUES(?,?,?,?)",
                                   (agent,scope,content,source)).lastrowid

    def recall(self, agent, query="", limit=20):
        return self.db.execute(
            "SELECT id,content,source,created FROM memory WHERE (agent=? OR scope='shared') AND instr(lower(content),lower(?))>0 ORDER BY id DESC LIMIT ?",
            (agent,query,max(1,min(int(limit),100)))).fetchall()

    def forget(self, agent, entry_id):
        with self.db:
            return self.db.execute("DELETE FROM memory WHERE agent=? AND id=?", (agent,entry_id)).rowcount

    def close(self):
        self.db.close()
