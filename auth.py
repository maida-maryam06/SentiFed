"""
Module 1: User & Client Management.
Handles registration, authentication, status tracking, and listing of
federated learning participants (clients).
"""
import hashlib
import secrets
import datetime
from database import get_conn, log_event


def _hash_secret(secret: str, salt: str) -> str:
    return hashlib.sha256((secret + salt).encode()).hexdigest()


def register_client(client_id: str, client_secret: str, device_info: dict) -> dict:
    """Function: Client registration. Inputs: Client ID, credentials, device info."""
    salt = secrets.token_hex(8)
    hashed = _hash_secret(client_secret, salt)
    stored = f"{salt}${hashed}"

    with get_conn() as conn:
        existing = conn.execute(
            "SELECT client_id FROM clients WHERE client_id=?", (client_id,)
        ).fetchone()
        if existing:
            raise ValueError(f"Client '{client_id}' is already registered.")

        conn.execute(
            """INSERT INTO clients (client_id, hashed_secret, device_info, status, last_seen)
               VALUES (?,?,?,?,?)""",
            (client_id, stored, str(device_info), "registered",
             datetime.datetime.utcnow().isoformat()),
        )

    log_event("INFO", f"Client registered: {client_id}")
    return {"client_id": client_id, "status": "registered"}


def authenticate_client(client_id: str, client_secret: str) -> bool:
    """Function: Client authentication."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT hashed_secret FROM clients WHERE client_id=?", (client_id,)
        ).fetchone()
    if not row:
        return False
    salt, hashed = row["hashed_secret"].split("$")
    return _hash_secret(client_secret, salt) == hashed


def set_client_status(client_id: str, status: str):
    """Function: Client status monitoring / connection management."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE clients SET status=?, last_seen=? WHERE client_id=?",
            (status, datetime.datetime.utcnow().isoformat(), client_id),
        )
    log_event("INFO", f"Client {client_id} status -> {status}")


def list_clients() -> list:
    """Output: Connected client list."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT client_id, status, device_info, last_seen FROM clients"
        ).fetchall()
    return [dict(r) for r in rows]


def get_active_clients() -> list:
    """Output: Client activity status (active subset)."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT client_id FROM clients WHERE status='active'"
        ).fetchall()
    return [r["client_id"] for r in rows]
