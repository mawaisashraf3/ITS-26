"""SQLite inspection index and append-only human review history."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3

ID = re.compile(r"[0-9a-f]{32}")
STATES = ("pending", "reviewed", "dismissed")


class ReviewConflict(RuntimeError):
    """The inspection was changed since the reviewer opened it."""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Database:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "inspections.sqlite3"
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS inspections (
                    id TEXT PRIMARY KEY, created TEXT NOT NULL, route TEXT NOT NULL,
                    kind TEXT NOT NULL, model TEXT NOT NULL, payload TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending', revision INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS inspection_queue
                    ON inspections(status, created DESC, id DESC);
                CREATE TABLE IF NOT EXISTS inspection_preferences (
                    key TEXT PRIMARY KEY, value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reviews (
                    inspection_id TEXT NOT NULL REFERENCES inspections(id),
                    revision INTEGER NOT NULL, created TEXT NOT NULL, reviewer TEXT NOT NULL,
                    status TEXT NOT NULL, note TEXT NOT NULL,
                    PRIMARY KEY (inspection_id, revision)
                );
            """)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def insert(self, payload):
        with self.connect() as conn:
            conn.execute("""INSERT INTO inspections(id, created, route, kind, model, payload)
                            VALUES (?, ?, ?, ?, ?, ?)""",
                         (payload["id"], payload["created"], payload["route"], payload["kind"],
                          payload["checkpoint"], json.dumps(payload, allow_nan=False)))

    def get(self, key):
        with self.connect() as conn:
            conn.execute("BEGIN")
            row = conn.execute("SELECT * FROM inspections WHERE id=?", (key,)).fetchone()
            if row is None:
                raise KeyError("Inspection not found.")
            history = conn.execute("""SELECT revision,created,reviewer,status,note FROM reviews
                                      WHERE inspection_id=? ORDER BY revision""", (key,)).fetchall()
            return {**json.loads(row["payload"]), "status": row["status"], "revision": row["revision"],
                    "reviews": [dict(review) for review in history]}

    def queue(self, *, status=None, route=None, limit=100, offset=0):
        if status is not None and status not in STATES:
            raise ValueError("Invalid review status.")
        if not 1 <= limit <= 500 or offset < 0:
            raise ValueError("Invalid page range.")
        with self.connect() as conn:
            rows = conn.execute("""SELECT id,created,route,kind,model,status,revision
                                  FROM inspections WHERE (? IS NULL OR status=?)
                                  AND (? IS NULL OR route=?)
                                  ORDER BY created DESC,id DESC LIMIT ? OFFSET ?""",
                                (status, status, route, route, limit, offset))
            return [dict(row) for row in rows]

    def review(self, key, revision, status, reviewer, note):
        reviewer, note = reviewer.strip(), note.strip()
        if status not in STATES or not reviewer or len(reviewer) > 120 or not note or len(note) > 4000:
            raise ValueError("A valid status, reviewer and note are required.")
        with self.connect() as conn:
            updated = conn.execute("""UPDATE inspections SET status=?, revision=revision+1
                                     WHERE id=? AND revision=?""", (status, key, revision))
            if updated.rowcount != 1:
                raise ReviewConflict("This inspection changed or no longer exists. Reload before saving.")
            conn.execute("INSERT INTO reviews VALUES (?, ?, ?, ?, ?, ?)",
                         (key, revision + 1, now(), reviewer, status, note))

    def default_checkpoint(self):
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM inspection_preferences WHERE key='checkpoint'").fetchone()
            return row["value"] if row else None

    def set_default_checkpoint(self, key):
        with self.connect() as conn:
            conn.execute("""INSERT INTO inspection_preferences VALUES ('checkpoint', ?)
                            ON CONFLICT(key) DO UPDATE SET value=excluded.value""", (key,))

    def artifact(self, key, name):
        if not ID.fullmatch(key) or name not in {"annotated.png", "annotated.mp4", "observations.csv"}:
            raise ValueError("Unknown artifact.")
        root = self.root / "artifacts"
        target = (root / key / name).resolve()
        if target != root / key / name or not target.is_file():
            raise FileNotFoundError(name)
        return target
