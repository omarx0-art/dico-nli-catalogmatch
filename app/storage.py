"""Tiny async usage store (SQLite) used as the demo database.

Production would swap this for managed Postgres/Firestore; the interface is
intentionally narrow (append-only request log + aggregates) so it is portable.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    request_id TEXT,
    api_key TEXT,
    text1 TEXT,
    text2 TEXT,
    label TEXT,
    source TEXT,
    confidence REAL,
    latency_ms REAL,
    status INTEGER,
    cached INTEGER,
    degraded INTEGER
);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts);
"""


class UsageStore:
    def __init__(self, path: str, enabled: bool = True) -> None:
        self.path = Path(path)
        self.enabled = enabled
        self._queue: asyncio.Queue[tuple] = asyncio.Queue(maxsize=10000)
        self._task: asyncio.Task | None = None
        self._conn: sqlite3.Connection | None = None
        self.written = 0

    async def start(self) -> None:
        if not self.enabled:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self._task = asyncio.create_task(self._writer())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
        if self._conn:
            self._conn.close()
            self._conn = None

    async def log(
        self,
        *,
        request_id: str,
        api_key: str,
        text1: str,
        text2: str,
        label: str | None,
        source: str,
        confidence: float,
        latency_ms: float,
        status: int,
        cached: bool,
        degraded: bool,
    ) -> None:
        if not self.enabled:
            return
        try:
            self._queue.put_nowait(
                (
                    time.time(),
                    request_id,
                    api_key,
                    text1[:512],
                    text2[:512],
                    label,
                    source,
                    confidence,
                    latency_ms,
                    status,
                    int(cached),
                    int(degraded),
                )
            )
        except asyncio.QueueFull:
            pass  # never let telemetry break serving

    async def _writer(self) -> None:
        while True:
            batch: list[tuple] = [await self._queue.get()]
            while len(batch) < 100 and not self._queue.empty():
                batch.append(self._queue.get_nowait())
            try:
                assert self._conn is not None
                self._conn.executemany(
                    "INSERT INTO requests (ts, request_id, api_key, text1, text2, label, source, "
                    "confidence, latency_ms, status, cached, degraded) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    batch,
                )
                self._conn.commit()
                self.written += len(batch)
            except Exception as exc:  # pragma: no cover
                print(f"[storage] write failed: {exc}", flush=True)
            await asyncio.sleep(0.2)

    def recent(self, limit: int = 20) -> list[dict]:
        if not self._conn:
            return []
        rows = self._conn.execute(
            "SELECT ts, api_key, label, source, latency_ms, status, cached, degraded "
            "FROM requests ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "ts": row[0],
                "api_key": row[1],
                "label": row[2],
                "source": row[3],
                "latency_ms": round(row[4], 2),
                "status": row[5],
                "cached": bool(row[6]),
                "degraded": bool(row[7]),
            }
            for row in rows
        ]

    def counts(self) -> dict:
        if not self._conn:
            return {"total": 0}
        total = self._conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
        return {"total": int(total)}
