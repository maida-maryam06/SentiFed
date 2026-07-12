"""
Lightweight SQLite persistence layer.
Backs Module 1 (client registry), Module 5 (round/aggregation history),
and Module 8 (dashboard reads this directly via metrics.py / api_server.py).
"""
import sqlite3
import threading
import datetime
from contextlib import contextmanager
from config import DB_PATH

_lock = threading.Lock()


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS clients (
                client_id      TEXT PRIMARY KEY,
                hashed_secret  TEXT NOT NULL,
                device_info    TEXT,
                status         TEXT DEFAULT 'registered',
                last_seen      TEXT,
                created_at     TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS rounds (
                round_id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                round_number               INTEGER,
                global_accuracy            REAL,
                global_loss                REAL,
                num_participating_clients  INTEGER,
                communication_bytes        INTEGER,
                duration_seconds           REAL,
                created_at                 TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS client_round_metrics (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                round_number    INTEGER,
                client_id       TEXT,
                local_accuracy  REAL,
                local_loss      REAL,
                num_samples     INTEGER,
                adaptive_weight REAL,
                trust_score     REAL,
                final_weight    REAL,
                created_at      TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS training_logs (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                level       TEXT,
                message     TEXT,
                created_at  TEXT DEFAULT CURRENT_TIMESTAMP
            );
            """
        )


def log_event(level: str, message: str):
    with _lock, get_conn() as conn:
        conn.execute(
            "INSERT INTO training_logs (level, message) VALUES (?, ?)",
            (level, message),
        )


def get_recent_logs(limit: int = 50):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM training_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]
