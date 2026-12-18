from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from src.features import GESTURES


DEFAULT_MAPPINGS = {
    "assistance": "I need assistance",
    "water": "I need water",
    "food": "I need food",
    "comfort": "I need comfort",
    "discomfort": "I feel discomfort",
    "neutral": "No request",
}


@contextmanager
def connect(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db(db_path: str | Path) -> None:
    with connect(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                gesture TEXT NOT NULL,
                request_text TEXT NOT NULL,
                confidence REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending',
                source TEXT NOT NULL DEFAULT 'gesture',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                acknowledged_at TEXT
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS gesture_mappings (
                gesture TEXT PRIMARY KEY,
                request_text TEXT NOT NULL
            )
            """
        )
        connection.executemany(
            """
            INSERT OR IGNORE INTO gesture_mappings (gesture, request_text)
            VALUES (?, ?)
            """,
            DEFAULT_MAPPINGS.items(),
        )


def get_mappings(db_path: str | Path) -> dict[str, str]:
    with connect(db_path) as connection:
        rows = connection.execute(
            "SELECT gesture, request_text FROM gesture_mappings"
        ).fetchall()
    return {row["gesture"]: row["request_text"] for row in rows}


def save_mappings(db_path: str | Path, mappings: dict[str, str]) -> None:
    invalid = set(mappings) - set(GESTURES)
    if invalid:
        raise ValueError(f"Unknown gesture mappings: {', '.join(sorted(invalid))}")
    if any(not text.strip() for text in mappings.values()):
        raise ValueError("Request text cannot be empty.")
    with connect(db_path) as connection:
        connection.executemany(
            """
            INSERT INTO gesture_mappings (gesture, request_text)
            VALUES (?, ?)
            ON CONFLICT(gesture) DO UPDATE SET request_text = excluded.request_text
            """,
            ((gesture, text.strip()) for gesture, text in mappings.items()),
        )


def add_request(
    db_path: str | Path,
    gesture: str,
    request_text: str,
    confidence: float | None,
    source: str = "gesture",
) -> int:
    if gesture not in GESTURES:
        raise ValueError(f"Unsupported gesture: {gesture}")
    if gesture == "neutral":
        raise ValueError("Neutral gestures cannot create requests.")
    if source == "gesture":
        if confidence is None or not 0 <= confidence <= 1:
            raise ValueError("Gesture requests require confidence between 0 and 1.")
    else:
        confidence = 0.0
    if not request_text.strip():
        raise ValueError("Request text cannot be empty.")
    if source not in {"gesture", "manual"}:
        raise ValueError(f"Unsupported request source: {source}")
    with connect(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO requests (gesture, request_text, confidence, status, source)
            VALUES (?, ?, ?, 'Pending', ?)
            """,
            (gesture, request_text.strip(), confidence, source),
        )
        return int(cursor.lastrowid)


def acknowledge_request(db_path: str | Path, request_id: int) -> bool:
    with connect(db_path) as connection:
        cursor = connection.execute(
            """
            UPDATE requests
            SET status = 'Acknowledged',
                acknowledged_at = CURRENT_TIMESTAMP
            WHERE id = ? AND status = 'Pending'
            """,
            (request_id,),
        )
        return cursor.rowcount == 1


def delete_request(db_path: str | Path, request_id: int) -> bool:
    with connect(db_path) as connection:
        cursor = connection.execute("DELETE FROM requests WHERE id = ?", (request_id,))
        return cursor.rowcount == 1


def list_requests(
    db_path: str | Path,
    limit: int | None = 100,
    status: str | None = None,
    gesture: str | None = None,
    search: str = "",
) -> list[sqlite3.Row]:
    clauses = []
    parameters: list[object] = []
    if status and status != "All":
        clauses.append("status = ?")
        parameters.append(status)
    if gesture and gesture != "All":
        clauses.append("gesture = ?")
        parameters.append(gesture)
    if search.strip():
        clauses.append("(request_text LIKE ? OR gesture LIKE ? OR source LIKE ?)")
        value = f"%{search.strip()}%"
        parameters.extend((value, value, value))
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    limit_clause = ""
    if limit is not None:
        limit_clause = "LIMIT ?"
        parameters.append(max(1, int(limit)))
    with connect(db_path) as connection:
        return connection.execute(
            f"SELECT * FROM requests {where} ORDER BY id DESC {limit_clause}",
            parameters,
        ).fetchall()


def get_dashboard_stats(db_path: str | Path) -> dict[str, int]:
    with connect(db_path) as connection:
        row = connection.execute(
            """
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN status = 'Pending' THEN 1 ELSE 0 END) AS pending,
                   SUM(CASE WHEN status = 'Acknowledged' THEN 1 ELSE 0 END)
                       AS acknowledged,
                   SUM(
                       CASE WHEN date(created_at, 'localtime') =
                                      date('now', 'localtime')
                            THEN 1 ELSE 0 END
                   ) AS today
            FROM requests
            """
        ).fetchone()
    return {key: int(row[key] or 0) for key in ("total", "pending", "acknowledged", "today")}


def get_gesture_distribution(db_path: str | Path) -> list[sqlite3.Row]:
    with connect(db_path) as connection:
        return connection.execute(
            """
            SELECT gesture, COUNT(*) AS total
            FROM requests
            GROUP BY gesture
            ORDER BY total DESC, gesture
            """
        ).fetchall()


def get_daily_activity(db_path: str | Path, days: int = 7) -> list[sqlite3.Row]:
    with connect(db_path) as connection:
        return connection.execute(
            """
            SELECT date(created_at, 'localtime') AS day, COUNT(*) AS total
            FROM requests
            WHERE date(created_at, 'localtime') >=
                  date('now', 'localtime', ?)
            GROUP BY date(created_at, 'localtime')
            ORDER BY day
            """,
            (f"-{max(1, int(days)) - 1} days",),
        ).fetchall()


def get_status_distribution(db_path: str | Path) -> list[sqlite3.Row]:
    with connect(db_path) as connection:
        return connection.execute(
            """
            SELECT status, COUNT(*) AS total
            FROM requests
            GROUP BY status
            ORDER BY status
            """
        ).fetchall()
