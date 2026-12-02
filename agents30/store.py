"""The answer cache and the cost ledger.

Every model answer is cached under a digest of the exact request, so a rerun replays it for free. There is
one cache file per chapter, which keeps each file small enough for a repository, and one ledger for the
whole course, so the budget guard sees what every chapter and every process has spent.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from . import config


def digest(*parts) -> str:
    """A stable key for any JSON-able request."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path), check_same_thread=False, timeout=120)
    db.execute("PRAGMA journal_mode=WAL")
    return db


LEDGER_COLS = ("t", "chapter", "provider", "model", "role", "run", "status", "cached", "cost",
               "latency_s", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
               "thinking_tokens", "attempts", "note")


class Ledger:
    """One row per call, paid or replayed. Budgets sum the `cost` column."""

    _instances: dict[str, "Ledger"] = {}
    _guard = threading.Lock()

    @classmethod
    def at(cls, path: Path | None = None) -> "Ledger":
        """The ledger at `path`, or at config.LEDGER_DB read at call time (so tests can point it elsewhere)."""
        path = Path(path or config.LEDGER_DB)
        with cls._guard:
            key = str(path.resolve())
            if key not in cls._instances:
                cls._instances[key] = cls(Path(path))
            return cls._instances[key]

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._db = _connect(path)
        self._db.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS ledger (id INTEGER PRIMARY KEY AUTOINCREMENT,
                {', '.join(c + (' REAL' if c in ('t', 'cost', 'latency_s') else ' TEXT' if c in
                ('chapter', 'provider', 'model', 'role', 'run', 'note') else ' INTEGER') for c in LEDGER_COLS)});
            CREATE INDEX IF NOT EXISTS ledger_provider ON ledger (provider, chapter);
            """
        )
        self._db.commit()

    def record(self, **row) -> None:
        vals = [time.time() if c == "t" else row.get(c) for c in LEDGER_COLS]
        with self._lock:
            self._db.execute(f"INSERT INTO ledger ({','.join(LEDGER_COLS)}) VALUES "
                             f"({','.join('?' * len(LEDGER_COLS))})", vals)
            self._db.commit()

    def spent(self, provider: str, chapter: str | None = None) -> float:
        q, args = "SELECT COALESCE(SUM(cost), 0) FROM ledger WHERE provider = ?", [provider]
        if chapter is not None:
            q += " AND chapter = ?"
            args.append(chapter)
        with self._lock:
            return float(self._db.execute(q, args).fetchone()[0])

    def rows(self, chapter: str | None = None, run: str | None = None) -> list[dict]:
        q, args, where = "SELECT * FROM ledger", [], []
        if chapter is not None:
            where.append("chapter = ?")
            args.append(chapter)
        if run is not None:
            where.append("run = ?")
            args.append(run)
        if where:
            q += " WHERE " + " AND ".join(where)
        with self._lock:
            cur = self._db.execute(q + " ORDER BY id", args)
            names = [d[0] for d in cur.description]
            return [dict(zip(names, r)) for r in cur.fetchall()]


class Cache:
    """A chapter's answers. `flag` marks answers stored on purpose although they failed (a refusal, an
    empty reply), so a cache-only replay meets them again instead of stopping on a miss."""

    def __init__(self, chapter: str, folder: Path | None = None):
        self.chapter = chapter
        self.path = Path(folder or config.CACHE_DIR) / f"{chapter}.sqlite"
        self._lock = threading.Lock()
        self._db = _connect(self.path)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, provider TEXT, model TEXT, "
                         "response TEXT, latency_s REAL, flag TEXT, created TEXT)")
        self._db.commit()

    def get(self, key: str):
        with self._lock:
            row = self._db.execute("SELECT response, latency_s, flag FROM cache WHERE key = ?", (key,)).fetchone()
        return (json.loads(row[0]), row[1], row[2] or "") if row else None

    def put(self, key: str, provider: str, model: str, response: dict, latency_s: float, flag: str = "") -> dict:
        """Store an answer unless one is stored already, and return the one the cache now holds. Two
        processes may send the same request at once; the first answer stored wins and both use it, so a
        later replay reproduces exactly what the run saw."""
        with self._lock:
            self._db.execute("INSERT OR IGNORE INTO cache VALUES (?, ?, ?, ?, ?, ?, ?)",
                             (key, provider, model, json.dumps(response), latency_s, flag,
                              datetime.now(timezone.utc).isoformat(timespec="seconds")))
            self._db.commit()
            row = self._db.execute("SELECT response FROM cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0])

    def count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM cache").fetchone()[0])
