"""Base SQLite propre pour l'état du tri (zéro bug de sérialisation JSON).

Stockée compressée en gzip dans pCloud (`/_Tri_Polarsteps_Bot/_bot/state_v3.sqlite.gz`),
chargée et sauvegardée de façon atomique via `sqlite3.Connection.backup`.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS photos (
    fileid INTEGER PRIMARY KEY,
    path TEXT NOT NULL,
    name TEXT NOT NULL,
    size INTEGER NOT NULL,
    hash TEXT NOT NULL,
    width INTEGER,
    height INTEGER,
    pcloud_created TEXT,

    taken_at TEXT,
    taken_source TEXT NOT NULL DEFAULT 'unknown',
    taken_precision TEXT NOT NULL DEFAULT 'unknown',
    gps_lat REAL,
    gps_lon REAL,
    camera TEXT,

    phash TEXT,
    sharpness REAL,
    brightness REAL,
    clipped_ratio REAL,
    megapixels REAL,
    is_screenshot INTEGER NOT NULL DEFAULT 0,
    is_document INTEGER NOT NULL DEFAULT 0,
    quality_score REAL NOT NULL DEFAULT 0.0,
    tech_reject TEXT,

    country_code TEXT,
    country_name TEXT,
    city_name TEXT,
    step_name TEXT,
    trip_name TEXT,
    loc_source TEXT NOT NULL DEFAULT 'unknown',
    loc_confidence TEXT NOT NULL DEFAULT 'low',
    loc_lat REAL,
    loc_lon REAL,

    kept INTEGER NOT NULL DEFAULT 0,
    select_reject TEXT,
    album_rel_dir TEXT,
    target_name TEXT,

    dest_fileid INTEGER,
    dest_name TEXT,
    dest_hash TEXT,
    dest_size INTEGER,
    copy_status TEXT NOT NULL DEFAULT 'pending',
    copy_error TEXT
);

CREATE INDEX IF NOT EXISTS idx_photos_hash ON photos(hash);
CREATE INDEX IF NOT EXISTS idx_photos_kept ON photos(kept);
CREATE INDEX IF NOT EXISTS idx_photos_country ON photos(country_name);
CREATE INDEX IF NOT EXISTS idx_photos_copy_status ON photos(copy_status);

CREATE TABLE IF NOT EXISTS trips (
    trip_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    start_at TEXT,
    end_at TEXT
);

CREATE TABLE IF NOT EXISTS steps (
    step_id TEXT PRIMARY KEY,
    trip_id TEXT,
    trip_name TEXT,
    name TEXT NOT NULL,
    country_code TEXT,
    country_name TEXT,
    lat REAL,
    lon REAL,
    start_at TEXT,
    end_at TEXT,
    description TEXT
);

CREATE TABLE IF NOT EXISTS trace (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trip_id TEXT,
    ts INTEGER NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_trace_ts ON trace(ts);

CREATE TABLE IF NOT EXISTS face_scans (
    dest_fileid INTEGER PRIMARY KEY,
    faces_json TEXT NOT NULL,
    scanned_at TEXT NOT NULL
);
"""


class StateDB:
    """Wrapper SQLite simple, typé et atomique."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.executescript(SCHEMA_SQL)
        # Migration automatique si une base vide précédente avait hash en INTEGER (uint64 pCloud > int64 SQLite)
        cols = {r["name"]: r["type"].upper() for r in self.conn.execute("PRAGMA table_info(photos)").fetchall()}
        if cols.get("hash") == "INTEGER":
            cnt = int(self.conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0])
            if cnt == 0:
                self.conn.execute("DROP TABLE photos")
                self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()

    # ------------------------------------------------------------------ meta
    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )

    def commit(self) -> None:
        self.conn.commit()

    # ------------------------------------------------------------------ photos
    def has_photo(self, fileid: int) -> bool:
        row = self.conn.execute("SELECT 1 FROM photos WHERE fileid = ?", (fileid,)).fetchone()
        return row is not None

    def analyzed_fileids(self) -> set[int]:
        rows = self.conn.execute("SELECT fileid FROM photos").fetchall()
        return {int(r["fileid"]) for r in rows}

    def upsert_photo_scan(self, record: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT INTO photos (
                fileid, path, name, size, hash, width, height, pcloud_created,
                taken_at, taken_source, taken_precision, gps_lat, gps_lon, camera,
                phash, sharpness, brightness, clipped_ratio, megapixels,
                is_screenshot, is_document, quality_score, tech_reject,
                country_code, country_name, city_name, step_name, trip_name,
                loc_source, loc_confidence, loc_lat, loc_lon
            ) VALUES (
                :fileid, :path, :name, :size, :hash, :width, :height, :pcloud_created,
                :taken_at, :taken_source, :taken_precision, :gps_lat, :gps_lon, :camera,
                :phash, :sharpness, :brightness, :clipped_ratio, :megapixels,
                :is_screenshot, :is_document, :quality_score, :tech_reject,
                :country_code, :country_name, :city_name, :step_name, :trip_name,
                :loc_source, :loc_confidence, :loc_lat, :loc_lon
            )
            ON CONFLICT(fileid) DO UPDATE SET
                path = excluded.path,
                name = excluded.name,
                size = excluded.size,
                hash = excluded.hash,
                width = excluded.width,
                height = excluded.height,
                taken_at = excluded.taken_at,
                taken_source = excluded.taken_source,
                taken_precision = excluded.taken_precision,
                gps_lat = excluded.gps_lat,
                gps_lon = excluded.gps_lon,
                camera = excluded.camera,
                phash = excluded.phash,
                sharpness = excluded.sharpness,
                brightness = excluded.brightness,
                clipped_ratio = excluded.clipped_ratio,
                megapixels = excluded.megapixels,
                is_screenshot = excluded.is_screenshot,
                is_document = excluded.is_document,
                quality_score = excluded.quality_score,
                tech_reject = excluded.tech_reject,
                country_code = excluded.country_code,
                country_name = excluded.country_name,
                city_name = excluded.city_name,
                step_name = excluded.step_name,
                trip_name = excluded.trip_name,
                loc_source = excluded.loc_source,
                loc_confidence = excluded.loc_confidence,
                loc_lat = excluded.loc_lat,
                loc_lon = excluded.loc_lon
            """,
            record,
        )

    def reset_selection(self) -> None:
        self.conn.execute(
            """
            UPDATE photos
            SET kept = 0, select_reject = NULL, album_rel_dir = NULL, target_name = NULL
            """
        )

    def mark_select_reject(self, fileid: int, reason: str) -> None:
        self.conn.execute(
            "UPDATE photos SET kept = 0, select_reject = ? WHERE fileid = ?",
            (reason, fileid),
        )

    def mark_kept(self, fileid: int, album_rel_dir: str, target_name: str) -> None:
        self.conn.execute(
            """
            UPDATE photos
            SET kept = 1, select_reject = NULL, album_rel_dir = ?, target_name = ?
            WHERE fileid = ?
            """,
            (album_rel_dir, target_name, fileid),
        )

    def mark_copied(
        self,
        fileid: int,
        dest_fileid: int,
        dest_name: str,
        dest_hash: str,
        dest_size: int,
    ) -> None:
        self.conn.execute(
            """
            UPDATE photos
            SET dest_fileid = ?, dest_name = ?, dest_hash = ?, dest_size = ?,
                copy_status = 'copied', copy_error = NULL
            WHERE fileid = ?
            """,
            (dest_fileid, dest_name, str(dest_hash), dest_size, fileid),
        )

    def mark_copy_failed(self, fileid: int, error: str) -> None:
        self.conn.execute(
            "UPDATE photos SET copy_status = 'failed', copy_error = ? WHERE fileid = ?",
            (error[:500], fileid),
        )

    def update_reclassified_photo(self, row: dict[str, Any], dest_name: str | None = None) -> None:
        self.conn.execute(
            """
            UPDATE photos
            SET country_code = :country_code,
                country_name = :country_name,
                city_name = :city_name,
                step_name = :step_name,
                trip_name = :trip_name,
                loc_source = :loc_source,
                loc_confidence = :loc_confidence,
                loc_lat = :loc_lat,
                loc_lon = :loc_lon,
                taken_at = :taken_at,
                taken_source = :taken_source,
                album_rel_dir = :album_rel_dir,
                dest_name = COALESCE(:new_dest_name, dest_name),
                target_name = COALESCE(:new_dest_name, target_name)
            WHERE fileid = :fileid
            """,
            {
                "fileid": int(row["fileid"]),
                "country_code": row.get("country_code"),
                "country_name": row.get("country_name"),
                "city_name": row.get("city_name"),
                "step_name": row.get("step_name"),
                "trip_name": row.get("trip_name"),
                "loc_source": row.get("loc_source", "unknown"),
                "loc_confidence": row.get("loc_confidence", "low"),
                "loc_lat": row.get("loc_lat"),
                "loc_lon": row.get("loc_lon"),
                "taken_at": row.get("taken_at"),
                "taken_source": row.get("taken_source", "unknown"),
                "album_rel_dir": row.get("album_rel_dir"),
                "new_dest_name": dest_name,
            },
        )

    def all_photos(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM photos ORDER BY fileid").fetchall())

    def pending_copies(self) -> list[sqlite3.Row]:
        return list(
            self.conn.execute(
                """
                SELECT * FROM photos
                WHERE kept = 1 AND (copy_status IS NULL OR copy_status != 'copied' OR dest_fileid IS NULL)
                ORDER BY album_rel_dir, target_name
                """
            ).fetchall()
        )

    def copied_photos(self) -> list[sqlite3.Row]:
        return list(
            self.conn.execute(
                """
                SELECT * FROM photos
                WHERE kept = 1 AND copy_status = 'copied' AND dest_fileid IS NOT NULL
                ORDER BY COALESCE(taken_at, '9999'), fileid
                """
            ).fetchall()
        )

    # ------------------------------------------------------------------ polarsteps
    def save_polarsteps(
        self,
        trips: list[dict[str, Any]],
        steps: list[dict[str, Any]],
        trace: list[dict[str, Any]],
    ) -> None:
        self.conn.execute("DELETE FROM trips")
        self.conn.execute("DELETE FROM steps")
        self.conn.execute("DELETE FROM trace")
        self.conn.executemany(
            "INSERT OR REPLACE INTO trips(trip_id, name, start_at, end_at) VALUES(:trip_id, :name, :start_at, :end_at)",
            trips,
        )
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO steps(
                step_id, trip_id, trip_name, name, country_code, country_name,
                lat, lon, start_at, end_at, description
            ) VALUES(
                :step_id, :trip_id, :trip_name, :name, :country_code, :country_name,
                :lat, :lon, :start_at, :end_at, :description
            )
            """,
            steps,
        )
        self.conn.executemany(
            "INSERT INTO trace(trip_id, ts, lat, lon) VALUES(:trip_id, :ts, :lat, :lon)",
            trace,
        )
        self.conn.commit()

    def get_trips(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM trips ORDER BY start_at").fetchall())

    def get_steps(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM steps ORDER BY start_at").fetchall())

    def get_trace(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT trip_id, ts, lat, lon FROM trace ORDER BY ts").fetchall())

    # ------------------------------------------------------------------ visages IA
    def get_scanned_face_ids(self) -> set[int]:
        rows = self.conn.execute("SELECT dest_fileid FROM face_scans").fetchall()
        return {int(r[0]) for r in rows}

    def upsert_face_scan(self, dest_fileid: int, faces: list[dict[str, Any]]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO face_scans(dest_fileid, faces_json, scanned_at) VALUES(?, ?, ?)",
            (
                int(dest_fileid),
                json.dumps(faces, ensure_ascii=False, separators=(",", ":")),
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def get_all_face_scans(self) -> list[tuple[int, list[dict[str, Any]]]]:
        out: list[tuple[int, list[dict[str, Any]]]] = []
        for r in self.conn.execute("SELECT dest_fileid, faces_json FROM face_scans ORDER BY dest_fileid"):
            try:
                faces = json.loads(r["faces_json"])
                if isinstance(faces, list):
                    out.append((int(r["dest_fileid"]), faces))
            except ValueError:
                continue
        return out

    # ------------------------------------------------------------------ stats
    def summary_stats(self) -> dict[str, Any]:
        total = int(self.conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0])
        kept = int(self.conn.execute("SELECT COUNT(*) FROM photos WHERE kept = 1").fetchone()[0])
        copied = int(
            self.conn.execute(
                "SELECT COUNT(*) FROM photos WHERE kept = 1 AND copy_status = 'copied' AND dest_fileid IS NOT NULL"
            ).fetchone()[0]
        )
        failed = int(
            self.conn.execute(
                "SELECT COUNT(*) FROM photos WHERE kept = 1 AND copy_status = 'failed'"
            ).fetchone()[0]
        )
        reasons: dict[str, int] = {}
        for row in self.conn.execute(
            "SELECT COALESCE(tech_reject, select_reject) AS r, COUNT(*) AS n "
            "FROM photos WHERE tech_reject IS NOT NULL OR select_reject IS NOT NULL "
            "GROUP BY r ORDER BY n DESC"
        ):
            if row["r"]:
                reasons[str(row["r"])] = int(row["n"])

        countries: list[dict[str, Any]] = []
        by_country: dict[str, dict[str, Any]] = {}
        for row in self.conn.execute(
            """
            SELECT COALESCE(country_name, 'A_verifier') AS country,
                   COALESCE(city_name, step_name, 'Autres') AS place,
                   COUNT(*) AS kept_count,
                   SUM(CASE WHEN copy_status = 'copied' AND dest_fileid IS NOT NULL THEN 1 ELSE 0 END) AS copied_count
            FROM photos
            WHERE kept = 1
            GROUP BY country, place
            ORDER BY country, kept_count DESC
            """
        ):
            c = str(row["country"])
            entry = by_country.setdefault(c, {"name": c, "kept": 0, "copied": 0, "steps": {}})
            entry["kept"] += int(row["kept_count"])
            entry["copied"] += int(row["copied_count"] or 0)
            entry["steps"][str(row["place"])] = int(row["kept_count"])

        countries = sorted(by_country.values(), key=lambda x: (-x["kept"], x["name"]))
        return {
            "analysed": total,
            "kept": kept,
            "copied": copied,
            "failed": failed,
            "reasons": reasons,
            "countries": countries,
        }

    # ------------------------------------------------------------------ export/import gzip atomique
    def export_gzip_bytes(self) -> bytes:
        self.conn.commit()
        with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            dst = sqlite3.connect(str(tmp_path))
            try:
                self.conn.backup(dst)
            finally:
                dst.close()
            raw = tmp_path.read_bytes()
            return gzip.compress(raw, compresslevel=6)
        finally:
            tmp_path.unlink(missing_ok=True)

    @classmethod
    def from_gzip_bytes(cls, compressed: bytes, db_path: Path | str) -> "StateDB":
        target = Path(db_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = gzip.decompress(compressed)
        target.write_bytes(raw)
        return cls(target)
