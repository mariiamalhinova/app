"""
db.py — SQLite persistence for generated scenarios.
All app code imports from here; the database file is `scenarios.db`
in the same directory as the script.
"""

import sqlite3
import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "scenarios.db"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the scenarios table if it doesn't exist yet."""
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scenarios (
                id                INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at        TEXT NOT NULL,
                level             TEXT,
                situation         TEXT,
                prelearning_words TEXT,
                total_mcq         INTEGER,
                total_yes_no      INTEGER,
                total_open        INTEGER,
                prelearning_text  TEXT,
                script            TEXT
            )
        """)
        conn.commit()


def save_scenario(cfg: dict, prelearning_text: str, script: str):
    """Insert one scenario row into the database."""
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO scenarios
                (created_at, level, situation, prelearning_words,
                 total_mcq, total_yes_no, total_open,
                 prelearning_text, script)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                cfg.get("level", ""),
                cfg.get("situation", ""),
                cfg.get("prelearning_words", ""),
                cfg.get("total_mcq", 0),
                cfg.get("total_yes_no", 0),
                cfg.get("total_open_responses", 0),
                prelearning_text,
                script,
            ),
        )
        conn.commit()


def fetch_scenario_by_id(row_id: int):
    """Return a single scenario row by primary key, or None."""
    with _connect() as conn:
        return conn.execute(
            "SELECT * FROM scenarios WHERE id = ?", (row_id,)
        ).fetchone()


def fetch_scenarios(period: str = "all") -> list[sqlite3.Row]:
    """
    Return scenarios ordered newest-first.
    period: 'today' | 'all'
    """
    with _connect() as conn:
        if period == "today":
            today = datetime.date.today().strftime("%Y-%m-%d")
            rows = conn.execute(
                "SELECT * FROM scenarios WHERE created_at LIKE ? ORDER BY id DESC",
                (f"{today}%",),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM scenarios ORDER BY id DESC"
            ).fetchall()
    return rows


def count_scenarios(period: str = "all") -> int:
    with _connect() as conn:
        if period == "today":
            today = datetime.date.today().strftime("%Y-%m-%d")
            return conn.execute(
                "SELECT COUNT(*) FROM scenarios WHERE created_at LIKE ?",
                (f"{today}%",),
            ).fetchone()[0]
        return conn.execute("SELECT COUNT(*) FROM scenarios").fetchone()[0]


def rows_to_text(rows: list[sqlite3.Row]) -> str:
    """Convert a list of DB rows into a human-readable text export."""
    lines = []
    for i, row in enumerate(rows, 1):
        lines.append("=" * 70)
        lines.append(f"SCENARIO #{i}  —  {row['created_at']}")
        lines.append("=" * 70)
        lines.append(f"Situation : {row['situation']}")
        lines.append(f"Level     : {row['level']}")
        lines.append(f"Phrases   : {row['prelearning_words']}")
        lines.append(f"MCQ       : {row['total_mcq']}")
        lines.append(f"Yes/No    : {row['total_yes_no']}")
        lines.append(f"Open      : {row['total_open']}")
        lines.append("")
        lines.append("── Pre-learning ──")
        lines.append(row["prelearning_text"] or "")
        lines.append("")
        lines.append("── Script ──")
        lines.append(row["script"] or "")
        lines.append("")
    return "\n".join(lines)