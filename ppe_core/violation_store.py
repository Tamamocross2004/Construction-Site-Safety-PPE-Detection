import json
import sqlite3
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "Model-Deployment" / "detections.db"


class ViolationStore:
    """SQLite storage for image and video PPE violation events."""

    def __init__(self, db_path=DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS violation_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    original_path TEXT,
                    result_path TEXT,
                    track_id TEXT,
                    is_violation INTEGER NOT NULL,
                    missing_ppe TEXT NOT NULL,
                    detections_json TEXT NOT NULL,
                    detection_count INTEGER NOT NULL,
                    max_confidence REAL,
                    inference_ms REAL
                )
                """
            )
            conn.commit()

    def add_record(
        self,
        *,
        source_type,
        model_name,
        original_path,
        result_path,
        is_violation,
        missing_ppe,
        detections,
        track_id=None,
        inference_ms=None,
    ):
        max_confidence = None
        if detections:
            max_confidence = max(float(item.get("confidence", 0)) for item in detections)

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO violation_records (
                    created_at, source_type, model_name, original_path, result_path,
                    track_id, is_violation, missing_ppe, detections_json,
                    detection_count, max_confidence, inference_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().isoformat(timespec="seconds"),
                    source_type,
                    model_name,
                    str(original_path) if original_path else "",
                    str(result_path) if result_path else "",
                    str(track_id) if track_id is not None else "",
                    1 if is_violation else 0,
                    json.dumps(list(missing_ppe), ensure_ascii=False),
                    json.dumps(list(detections), ensure_ascii=False),
                    len(detections),
                    max_confidence,
                    inference_ms,
                ),
            )
            conn.commit()
            return cursor.lastrowid

    def recent_records(self, limit=20):
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM violation_records
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [self._row_to_dict(row) for row in rows]

    def summary(self):
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_records,
                    COALESCE(SUM(is_violation), 0) AS violation_records,
                    COALESCE(AVG(inference_ms), 0) AS avg_inference_ms,
                    COALESCE(AVG(detection_count), 0) AS avg_detection_count
                FROM violation_records
                """
            ).fetchone()

        total = int(row["total_records"])
        violations = int(row["violation_records"])
        compliant = total - violations
        compliance_rate = round((compliant / total) * 100, 1) if total else 0

        return {
            "total_records": total,
            "violation_records": violations,
            "compliant_records": compliant,
            "compliance_rate": compliance_rate,
            "avg_inference_ms": round(float(row["avg_inference_ms"] or 0), 1),
            "avg_detection_count": round(float(row["avg_detection_count"] or 0), 1),
        }

    def missing_ppe_distribution(self):
        counts = {}
        for row in self.recent_records(limit=1000):
            for ppe_name in row["missing_ppe"]:
                counts[ppe_name] = counts.get(ppe_name, 0) + 1
        return [
            {"name": name, "count": count}
            for name, count in sorted(counts.items(), key=lambda item: item[1], reverse=True)
        ]

    def source_distribution(self):
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT source_type, COUNT(*) AS count
                FROM violation_records
                GROUP BY source_type
                ORDER BY count DESC
                """
            ).fetchall()
        return [{"name": row["source_type"], "count": row["count"]} for row in rows]

    def daily_trend(self, days=7):
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    substr(created_at, 1, 10) AS day,
                    COUNT(*) AS total_count,
                    COALESCE(SUM(is_violation), 0) AS violation_count
                FROM violation_records
                GROUP BY day
                ORDER BY day DESC
                LIMIT ?
                """,
                (days,),
            ).fetchall()
        data = [
            {
                "day": row["day"],
                "total_count": int(row["total_count"]),
                "violation_count": int(row["violation_count"]),
            }
            for row in rows
        ]
        return list(reversed(data))

    def dashboard_data(self):
        return {
            "summary": self.summary(),
            "missing_ppe_distribution": self.missing_ppe_distribution(),
            "source_distribution": self.source_distribution(),
            "daily_trend": self.daily_trend(),
            "recent_records": self.recent_records(limit=12),
        }

    def _row_to_dict(self, row):
        data = dict(row)
        data["is_violation"] = bool(data["is_violation"])
        data["missing_ppe"] = json.loads(data["missing_ppe"] or "[]")
        data["detections"] = json.loads(data["detections_json"] or "[]")
        data.pop("detections_json", None)
        return data
