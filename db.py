import sqlite3
from datetime import datetime

DB_PATH = "app.db"


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init():
    with _connect() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS history ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "ts TEXT NOT NULL, kind TEXT NOT NULL, details TEXT NOT NULL)"
        )


def log(kind, details):
    with _connect() as conn:
        conn.execute(
            "INSERT INTO history (ts, kind, details) VALUES (?, ?, ?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), kind, details),
        )


def recent(kind=None, limit=50):
    with _connect() as conn:
        if kind:
            cur = conn.execute(
                "SELECT * FROM history WHERE kind = ? ORDER BY id DESC LIMIT ?",
                (kind, limit))
        else:
            cur = conn.execute(
                "SELECT * FROM history ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(r) for r in cur.fetchall()]


def counts():
    with _connect() as conn:
        cur = conn.execute("SELECT kind, COUNT(*) AS c FROM history GROUP BY kind")
        return {r["kind"]: r["c"] for r in cur.fetchall()}


def clear():
    with _connect() as conn:
        conn.execute("DELETE FROM history")
