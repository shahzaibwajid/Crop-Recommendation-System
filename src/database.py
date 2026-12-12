import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "crop_history.db"


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                city TEXT,
                N REAL NOT NULL,
                P REAL NOT NULL,
                K REAL NOT NULL,
                temperature REAL NOT NULL,
                humidity REAL NOT NULL,
                ph REAL NOT NULL,
                rainfall REAL NOT NULL,
                top1_crop TEXT NOT NULL,
                top1_conf REAL NOT NULL,
                top2_crop TEXT NOT NULL,
                top2_conf REAL NOT NULL,
                top3_crop TEXT NOT NULL,
                top3_conf REAL NOT NULL
            )
        """)
        conn.commit()


def save_recommendation(inputs: dict, top3: list, city: str = "Manual Entry"):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO recommendations (
                timestamp, city, N, P, K, temperature, humidity, ph, rainfall,
                top1_crop, top1_conf, top2_crop, top2_conf, top3_crop, top3_conf
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                city or "Manual Entry",
                inputs["N"],
                inputs["P"],
                inputs["K"],
                inputs["temperature"],
                inputs["humidity"],
                inputs["ph"],
                inputs["rainfall"],
                top3[0]["crop"],
                top3[0]["confidence"],
                top3[1]["crop"],
                top3[1]["confidence"],
                top3[2]["crop"],
                top3[2]["confidence"],
            ),
        )
        conn.commit()


def fetch_history(limit: int = 100):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM recommendations ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]
