"""Pipeline V3 propre : reset cible -> scan -> sélection -> copie -> export web.

Chaque phase est idempotente, persistée dans SQLite et vérifiable.
Aucun fichier original dans `/00 Photos Voyage` n'est jamais modifié ni déplacé.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import imagehash

from .config import RESOLVER_VERSION, SCHEMA_VERSION, config_fingerprint
from .db import StateDB
from .exif_vision import analyze_image_bytes
from .geo import GeoEngine, get_geo_engine
from .pcloud import FileEntry, PCloudClient, PCloudError
from .polarsteps import PolarstepsTimeline, parse_polarsteps_documents
from .reclassify import analyze_and_reclassify
from .resolver import build_album_rel_dir, resolve_photo_location
from .rx10_visual import solve_orphans_visually
from .web_export import export_web_artifacts, generate_access_code

log = logging.getLogger("pipeline")

STATE_FILENAME = "state_v3.sqlite.gz"
ACCESS_CODE_FILENAME = "code_acces_web.txt"
DIAGNOSTIC_FILENAME = "rapport_a_verifier.txt"


def _quality_rank_key(row: Any) -> tuple:
    """Clé de tri pour départager doublons et rafales : EXIF/GPS > qualité > résolution."""
    has_gps = 1 if row["gps_lat"] is not None else 0
    has_exif = 1 if row["taken_source"] == "exif" else 0
    score = float(row["quality_score"] or 0.0)
    mp = float(row["megapixels"] or 0.0)
    return (has_gps, has_exif, score, mp, -int(row["fileid"]))


def _safe_parse_iso(val: str | None) -> datetime | None:
    if not val:
        return None
    try:
        return datetime.fromisoformat(val)
    except ValueError:
        return None


class PhotoSortPipeline:
    def __init__(
        self,
        cfg: dict[str, Any],
        pc: PCloudClient,
        docs_dir: Path,
        dashboard_dir: Path,
        work_local_dir: Path | None = None,
        geo: GeoEngine | None = None,
    ):
        self.cfg = cfg
        self.pc = pc
        self.docs_dir = docs_dir
        self.dashboard_dir = dashboard_dir
        self.geo = geo or get_geo_engine()
        self.work_dir = cfg["work_dir"]
        self.albums_root = cfg["albums_root"]
        self.max_runtime_sec = float(cfg["runtime"]["max_runtime_minutes"]) * 60.0
        self.flush_every_files = int(cfg["runtime"]["flush_every_files"])
        self.flush_every_sec = float(cfg["runtime"]["flush_every_seconds"])
        self._start_mono = time.monotonic()
        self._last_flush = self._start_mono
        self._dirty_count = 0

        if work_local_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="tri_v3_")
            self.local_db_path = Path(self._tmp_dir.name) / "state_v3.sqlite"
        else:
            self._tmp_dir = None
            work_local_dir.mkdir(parents=True, exist_ok=True)
            self.local_db_path = work_local_dir / "state_v3.sqlite"

        self.db: StateDB | None = None
        self.timeline = PolarstepsTimeline()

    def close(self) -> None:
        if self.db is not None:
            self.db.close()
            self.db = None
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def _time_left(self) -> float:
        return self.max_runtime_sec - (time.monotonic() - self._start_mono)

    # ------------------------------------------------------------------ état & init
    def load_or_init_state(self) -> StateDB:
        fp = config_fingerprint(self.cfg)
        raw = self.pc.download_bytes(self.work_dir, STATE_FILENAME)
        db: StateDB | None = None

        if raw:
            try:
                db = StateDB.from_gzip_bytes(raw, self.local_db_path)
                stored_schema = db.get_meta("schema_version")
                stored_fp = db.get_meta("config_hash")
                if stored_schema != str(SCHEMA_VERSION):
                    log.warning("Version de schéma changée (%s != %s) : redémarrage propre", stored_schema, SCHEMA_VERSION)
                    db.close()
                    self.local_db_path.unlink(missing_ok=True)
                    db = None
                elif stored_fp != fp:
                    log.info("Paramètres de config modifiés : on relance la sélection (les analyses scannées sont conservées)")
                    db.set_meta("config_hash", fp)
                    if db.get_meta("phase") in ("copy", "done"):
                        db.set_meta("phase", "select")
                    db.commit()
            except Exception as exc:
                log.warning("Base SQLite distante illisible (%s), création d'une base neuve", exc)
                if db is not None:
                    db.close()
                self.local_db_path.unlink(missing_ok=True)
                db = None

        if db is None:
            db = StateDB(self.local_db_path)
            db.set_meta("schema_version", str(SCHEMA_VERSION))
            db.set_meta("config_hash", fp)
            db.set_meta("phase", "scan")
            db.set_meta("reset_v3_done", "0")
            db.commit()

        # Code d'accès web (secret WEB_PASSWORD prioritaire, sinon code généré stocké dans pCloud)
        env_pwd = (os.environ.get("WEB_PASSWORD") or "").strip()
        if env_pwd:
            db.set_meta("web_access_code", env_pwd)
        elif not db.get_meta("web_access_code"):
            code = generate_access_code()
            db.set_meta("web_access_code", code)
            self._upload_access_code_note(code)

        db.set_meta("last_error", "")
        db.commit()
        self.db = db
        stats = db.summary_stats()
        log.info(
            "État SQLite V3 prêt : phase=%s | analysées=%d | retenues=%d | copiées=%d",
            db.get_meta("phase"),
            stats["analysed"],
            stats["kept"],
            stats["copied"],
        )
        return db

    def _upload_access_code_note(self, code: str) -> None:
        note = (
            "Code d'accès pour déverrouiller votre page web d'albums photos :\n\n"
            f"    {code}\n\n"
            "Comment l'utiliser :\n"
            "1. Ouvrez votre page web (GitHub Pages ou Hugging Face Space).\n"
            "2. Cliquez sur 'Déverrouiller mes photos' et collez ce code.\n"
            "3. Vous pouvez aussi définir votre propre mot de passe dans les secrets GitHub (WEB_PASSWORD).\n"
        ).encode("utf-8")
        try:
            self.pc.upload_bytes(note, self.work_dir, ACCESS_CODE_FILENAME)
        except PCloudError as exc:
            log.warning("Impossible d'écrire %s sur pCloud : %s", ACCESS_CODE_FILENAME, exc)

    def flush(self, force: bool = False) -> None:
        assert self.db is not None
        now = time.monotonic()
        if not force and self._dirty_count < self.flush_every_files and (now - self._last_flush) < self.flush_every_sec:
            return
        self.db.set_meta("updated_at", datetime.now(timezone.utc).isoformat())
        self.db.commit()

        payload = self.db.export_gzip_bytes()
        self.pc.upload_bytes(payload, self.work_dir, STATE_FILENAME)
        export_web_artifacts(
            self.db,
            docs_dir=self.docs_dir,
            dashboard_dir=self.dashboard_dir,
            pcloud_host=self.cfg["pcloud"]["host"],
            access_password=(os.environ.get("WEB_PASSWORD") or "").strip() or None,
        )
        self._dirty_count = 0
        self._last_flush = now

    # ------------------------------------------------------------------ Polarsteps
    def load_polarsteps(self) -> None:
        assert self.db is not None
        folder = self.cfg["polarsteps"]["pcloud_dir"]
        docs: list[tuple[str, bytes]] = []
        for entry in self.pc.walk_files(folder):
            if entry.name.lower().endswith(".json") and entry.size < 40_000_000:
                try:
                    docs.append((entry.path, self.pc.read_bytes(entry.fileid)))
                except PCloudError as exc:
                    log.warning("Lecture Polarsteps impossible (%s) : %s", entry.path, exc)
        self.timeline = parse_polarsteps_documents(docs, geo=self.geo)
        self.db.save_polarsteps(
            [t.to_db_dict() for t in self.timeline.trips],
            [s.to_db_dict() for s in self.timeline.steps],
            [p.to_db_dict() for p in self.timeline.trace],
        )
        log.info(
            "Polarsteps chargé : %d voyage(s), %d étape(s), %d point(s) GPS",
            len(self.timeline.trips),
            len(self.timeline.steps),
            len(self.timeline.trace),
        )

    # ------------------------------------------------------------------ Phase 0 : Reset unique d'Albums_V2
    def ensure_clean_albums_root(self) -> None:
        assert self.db is not None
        if self.cfg["albums"].get("reset_on_first_v3_run", True) and self.db.get_meta("reset_v3_done") != "1":
            self.pc.reset_albums_folder(self.albums_root)
            self.db.set_meta("reset_v3_done", "1")
            # Créer immédiatement le lien public sur Albums_V2 (utilisé pour les vignettes web)
            try:
                code = self.pc.get_or_create_folder_publink(self.albums_root)
                self.db.set_meta("pcloud_publink_code", code)
            except PCloudError as exc:
                log.warning("Création du lien de partage différée : %s", exc)
            self.db.commit()
            self.flush(force=True)
        elif not self.db.get_meta("pcloud_publink_code"):
            try:
                code = self.pc.get_or_create_folder_publink(self.albums_root)
                self.db.set_meta("pcloud_publink_code", code)
                self.db.commit()
            except PCloudError as exc:
                log.warning("Lien de partage indisponible : %s", exc)

    # ------------------------------------------------------------------ Phase 1 : Scan & Analyse
    def scan_phase(self) -> bool:
        assert self.db is not None
        self.db.set_meta("phase", "scan")
        already_done = self.db.analyzed_fileids()

        # Recensement rapide de toutes les images sources
        entries: list[FileEntry] = []
        for folder in self.cfg["source_folders"]:
            for entry in self.pc.walk_files(folder):
                if entry.is_image:
                    entries.append(entry)

        total_images = len(entries)
        self.db.set_meta("total_source_images", str(total_images))
        self.db.commit()
        log.info("Recensement source : %d image(s) trouvée(s), %d déjà analysée(s)", total_images, len(already_done))

        for entry in entries:
            if entry.fileid in already_done:
                continue

            record = self._analyze_entry(entry)
            self.db.upsert_photo_scan(record)
            already_done.add(entry.fileid)
            self._dirty_count += 1
            self.flush(force=False)

            if self._time_left() < 180.0:
                log.info("Budget temps atteint pendant le scan (%d/%d). Reprise automatique au prochain run.", len(already_done), total_images)
                self.flush(force=True)
                return False

        log.info("Phase scan terminée : %d/%d image(s) analysée(s)", len(already_done), total_images)
        self.db.set_meta("phase", "select")
        self.flush(force=True)
        return True

    def _analyze_entry(self, entry: FileEntry) -> dict[str, Any]:
        base = {
            "fileid": entry.fileid,
            "path": entry.path,
            "name": entry.name,
            "size": entry.size,
            "hash": str(entry.hash),
            "width": entry.width,
            "height": entry.height,
            "pcloud_created": entry.created,
            "taken_at": None,
            "taken_source": "unknown",
            "taken_precision": "unknown",
            "gps_lat": None,
            "gps_lon": None,
            "camera": None,
            "phash": None,
            "sharpness": None,
            "brightness": None,
            "clipped_ratio": None,
            "megapixels": None,
            "is_screenshot": 0,
            "is_document": 0,
            "quality_score": 0.0,
            "tech_reject": None,
            "country_code": None,
            "country_name": None,
            "city_name": None,
            "step_name": None,
            "trip_name": None,
            "loc_source": "unknown",
            "loc_confidence": "low",
            "loc_lat": None,
            "loc_lon": None,
        }

        if entry.is_raw:
            base["tech_reject"] = "raw_non_supporte"
            return base
        if entry.size > 80_000_000:
            base["tech_reject"] = "fichier_trop_gros"
            return base

        try:
            raw_bytes = self.pc.read_bytes(entry.fileid)
            info = analyze_image_bytes(raw_bytes, entry.name, entry.created, self.cfg["filters"])
        except Exception as exc:
            log.debug("Image illisible %s : %s", entry.path, exc)
            base["tech_reject"] = "illisible"
            return base

        loc = resolve_photo_location(
            source_path=entry.path,
            taken_at=info.taken_at,
            taken_source=info.taken_source,
            gps_lat=info.gps_lat,
            gps_lon=info.gps_lon,
            timeline=self.timeline,
            cfg=self.cfg,
            geo=self.geo,
        )

        base.update({
            "width": info.width,
            "height": info.height,
            "taken_at": info.taken_at,
            "taken_source": info.taken_source,
            "taken_precision": info.taken_precision,
            "gps_lat": info.gps_lat,
            "gps_lon": info.gps_lon,
            "camera": info.camera,
            "phash": info.phash,
            "sharpness": info.sharpness,
            "brightness": info.brightness,
            "clipped_ratio": info.clipped_ratio,
            "megapixels": info.megapixels,
            "is_screenshot": 1 if info.is_screenshot else 0,
            "is_document": 1 if info.is_document else 0,
            "quality_score": info.quality_score,
            "tech_reject": info.tech_reject,
            "country_code": loc.country_code,
            "country_name": loc.country_name,
            "city_name": loc.city_name,
            "step_name": loc.step_name,
            "trip_name": loc.trip_name,
            "loc_source": loc.source,
            "loc_confidence": loc.confidence,
            "loc_lat": loc.lat,
            "loc_lon": loc.lon,
        })
        return base

    # ------------------------------------------------------------------ Phase 2 : Sélection & Dédoublonnage
    def select_phase(self) -> None:
        assert self.db is not None
        self.db.set_meta("phase", "select")
        self.db.reset_selection()

        all_rows = self.db.all_photos()
        candidates = [r for r in all_rows if r["tech_reject"] is None]
        log.info("Phase sélection : %d candidate(s) saine(s) sur %d photo(s)", len(candidates), len(all_rows))

        # 1. Doublons exacts (même hash pCloud -> garder la meilleure)
        if self.cfg["filters"].get("dedup_exact", True):
            by_hash: dict[str, list[Any]] = {}
            for r in candidates:
                by_hash.setdefault(str(r["hash"]), []).append(r)
            after_exact: list[Any] = []
            for group in by_hash.values():
                if len(group) == 1:
                    after_exact.append(group[0])
                else:
                    group.sort(key=_quality_rank_key, reverse=True)
                    after_exact.append(group[0])
                    for dup in group[1:]:
                        self.db.mark_select_reject(int(dup["fileid"]), "doublon_exact")
            candidates = after_exact

        # 2. Quasi-doublons & rafales via imagehash pHash
        if self.cfg["filters"].get("dedup_near", True):
            burst_win = float(self.cfg["filters"]["burst_window_seconds"])
            burst_dist = int(self.cfg["filters"]["burst_hash_distance"])
            near_dist = int(self.cfg["filters"]["near_dup_hash_distance"])

            # Regroupement par (pays, journée) pour que la comparaison reste rapide et précise
            by_bucket: dict[tuple[str, str], list[Any]] = {}
            for r in candidates:
                day = (r["taken_at"] or "")[:10] if r["taken_source"] in ("exif", "filename") else "nodate"
                bucket = (r["country_name"] or "_A_verifier", day)
                by_bucket.setdefault(bucket, []).append(r)

            survivors: list[Any] = []
            for group in by_bucket.values():
                # Tri chronologique pour détecter facilement les rafales et quasi-doublons
                parsed = []
                for r in group:
                    ph = imagehash.hex_to_hash(r["phash"]) if r["phash"] else None
                    dt = _safe_parse_iso(r["taken_at"]) if r["taken_source"] in ("exif", "filename") else None
                    parsed.append((r, ph, dt))
                parsed.sort(key=lambda x: (x[2] or datetime.max.replace(tzinfo=timezone.utc), int(x[0]["fileid"])))

                # Union-Find sur les photos quasi-identiques / en rafale
                n = len(parsed)
                parent = list(range(n))

                def find(i: int) -> int:
                    while parent[i] != i:
                        parent[i] = parent[parent[i]]
                        i = parent[i]
                    return i

                def union(i: int, j: int) -> None:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj

                for i in range(n):
                    _, ph_i, dt_i = parsed[i]
                    if ph_i is None:
                        continue
                    # Comparaison sur une fenêtre locale (max 40 voisins dans la même journée)
                    for j in range(i + 1, min(n, i + 41)):
                        _, ph_j, dt_j = parsed[j]
                        if ph_j is None:
                            continue
                        dist = ph_i - ph_j
                        is_burst = (
                            dt_i is not None
                            and dt_j is not None
                            and abs((dt_j - dt_i).total_seconds()) <= burst_win
                            and dist <= burst_dist
                        )
                        is_near_dup = dist <= near_dist
                        if is_burst or is_near_dup:
                            union(i, j)

                clusters: dict[int, list[Any]] = {}
                for idx in range(n):
                    clusters.setdefault(find(idx), []).append(parsed[idx][0])

                for cluster in clusters.values():
                    if len(cluster) == 1:
                        survivors.append(cluster[0])
                    else:
                        cluster.sort(key=_quality_rank_key, reverse=True)
                        survivors.append(cluster[0])
                        for dropped in cluster[1:]:
                            self.db.mark_select_reject(int(dropped["fileid"]), "rafale_ou_doublon_visuel")
            candidates = survivors

        # 3. Calcul des chemins cibles propres + nommage chronologique anti-collision
        by_dir: dict[str, list[Any]] = {}
        for r in candidates:
            rel_dir = build_album_rel_dir(
                r["country_name"],
                r["city_name"],
                r["step_name"],
                r["taken_at"],
                r["taken_source"],
            )
            by_dir.setdefault(rel_dir, []).append(r)

        rename_chrono = bool(self.cfg["albums"].get("rename_chronologically", True))
        for rel_dir, items in by_dir.items():
            items.sort(key=lambda r: (r["taken_at"] or "9999", int(r["fileid"])))
            used_names: set[str] = set()
            for idx, r in enumerate(items, start=1):
                ext = Path(r["name"]).suffix.lower() or ".jpg"
                if rename_chrono:
                    taken = r["taken_at"] or ""
                    if len(taken) >= 19 and r["taken_source"] in ("exif", "filename"):
                        stamp = taken[:19].replace("-", "").replace("T", "_").replace(":", "")
                        stamp = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}_{stamp[9:15]}"
                    elif len(taken) >= 10 and r["taken_source"] in ("exif", "filename"):
                        stamp = taken[:10]
                    else:
                        stamp = "sans-date"
                    cand_name = f"{stamp}_{idx:04d}{ext}"
                else:
                    cand_name = r["name"]

                counter = 1
                final_name = cand_name
                while final_name.lower() in used_names:
                    stem = Path(cand_name).stem
                    final_name = f"{stem}_{counter}{ext}"
                    counter += 1
                used_names.add(final_name.lower())
                self.db.mark_kept(int(r["fileid"]), rel_dir, final_name)

        log.info("Phase sélection terminée : %d photo(s) retenue(s) dans %d dossier(s)", len(candidates), len(by_dir))
        self.db.set_meta("phase", "copy")
        self.flush(force=True)

    # ------------------------------------------------------------------ Phase 3 : Copie non destructive
    def copy_phase(self) -> bool:
        assert self.db is not None
        if not self.cfg["albums"].get("copy", True):
            log.info("Mode simulation (albums.copy=false) : aucune copie effectuée.")
            self.db.set_meta("phase", "done")
            self.flush(force=True)
            return True

        self.db.set_meta("phase", "copy")
        # S'assurer qu'un lien de partage existe sur Albums_V2 pour que la page web charge les vignettes
        if not self.db.get_meta("pcloud_publink_code"):
            try:
                code = self.pc.get_or_create_folder_publink(self.albums_root)
                self.db.set_meta("pcloud_publink_code", code)
            except PCloudError as exc:
                log.warning("Lien public Albums_V2 impossible pour l'instant : %s", exc)

        pending = self.db.pending_copies()
        log.info("Phase copie : %d photo(s) restant à copier vers %s", len(pending), self.albums_root)

        for r in pending:
            fileid = int(r["fileid"])
            rel_dir = str(r["album_rel_dir"])
            target_name = str(r["target_name"])
            full_dir = f"{self.albums_root.rstrip('/')}/{rel_dir}"

            try:
                _, folder_id = self.pc.ensure_folder(full_dir)
                dest = self.pc.copy_file_to(fileid, folder_id, target_name)
                self.db.mark_copied(
                    fileid=fileid,
                    dest_fileid=dest["fileid"],
                    dest_name=dest["name"],
                    dest_hash=str(dest["hash"]),
                    dest_size=dest["size"],
                )
            except Exception as exc:
                log.warning("Échec copie fileid=%d -> %s/%s : %s", fileid, rel_dir, target_name, exc)
                self.db.mark_copy_failed(fileid, str(exc))

            self._dirty_count += 1
            self.flush(force=False)

            if self._time_left() < 180.0:
                log.info("Budget temps atteint pendant la copie. Reprise automatique au prochain run.")
                self.flush(force=True)
                return False

        self.db.set_meta("phase", "done")
        self.flush(force=True)
        log.info("Tri V3 terminé avec succès !")
        return True

    # ------------------------------------------------------------------ Phase 4 : Analyse & reclassement rapide de `_A_verifier`
    def _apply_reclassified_moves(self, updates: list[dict[str, Any]]) -> tuple[int, bool]:
        """Déplace les copies déjà existantes dans Albums_V2 et met à jour SQLite."""
        assert self.db is not None
        moved_ok = 0
        for item in updates:
            row = item["row"]
            new_dir = str(item["new_dir"])
            dest_fileid = row.get("dest_fileid")
            cur_name = row.get("dest_name") or row.get("target_name") or row["name"]
            new_dest_name = cur_name

            if dest_fileid and self.cfg["albums"].get("copy", True):
                full_dir = f"{self.albums_root.rstrip('/')}/{new_dir}"
                try:
                    _, folder_id = self.pc.ensure_folder(full_dir)
                    res = self.pc.move_file_to(int(dest_fileid), folder_id, str(cur_name))
                    new_dest_name = res["name"]
                    moved_ok += 1
                except Exception as exc:
                    log.warning("Déplacement impossible fileid=%s -> %s : %s", dest_fileid, new_dir, exc)
                    continue

            self.db.update_reclassified_photo(row, dest_name=new_dest_name)
            self._dirty_count += 1
            self.flush(force=False)

            if self._time_left() < 180.0:
                log.info("Budget temps atteint pendant le reclassement (%d déplacées). Reprise au prochain run.", moved_ok)
                self.flush(force=True)
                return moved_ok, False
        return moved_ok, True

    def reclassify_phase(self) -> bool:
        """Analyse les photos `_A_verifier` (métadonnées + CLIP visuel) et déplace les photos identifiées."""
        assert self.db is not None
        log.info("Lancement de l'analyse & reclassement rapide de _A_verifier (resolver_version=%d)...", RESOLVER_VERSION)
        updates, diagnostic, report_text = analyze_and_reclassify(self.db, self.timeline, geo=self.geo)
        log.info(
            "Analyse métadonnées _A_verifier : %d avant -> %d reclassée(s), %d restante(s)",
            diagnostic["before_count"],
            diagnostic["recovered_total"],
            diagnostic["remaining_count"],
        )

        moved_meta, ok_meta = self._apply_reclassified_moves(updates)
        if not ok_meta:
            self.db.set_meta("diagnostic_a_verifier", json.dumps(diagnostic, ensure_ascii=False))
            self.flush(force=True)
            return False

        # Étape visuelle CLIP si des photos restent dans `_A_verifier` (ex. Sony RX10 sans GPS)
        publink_code = self.db.get_meta("pcloud_publink_code")
        if diagnostic["remaining_count"] > 0 and publink_code:
            try:
                vis_updates, vis_summary, vis_report = solve_orphans_visually(
                    self.db,
                    self.timeline,
                    self.cfg,
                    pcloud_host=self.cfg["pcloud"]["host"],
                    publink_code=publink_code,
                    geo=self.geo,
                )
                moved_vis, ok_vis = self._apply_reclassified_moves(vis_updates)
                report_text = report_text + "\n" + vis_report

                # Fusionner le bilan visuel dans le diagnostic public
                rec_map = dict(diagnostic.get("recovered_by_method") or {})
                for item in vis_updates:
                    src = item["row"].get("loc_source") or "visual_clip_session"
                    rec_map[src] = rec_map.get(src, 0) + 1
                diagnostic["recovered_by_method"] = rec_map
                diagnostic["recovered_total"] = int(diagnostic["recovered_total"]) + len(vis_updates)
                diagnostic["remaining_count"] = max(0, int(diagnostic["remaining_count"]) - len(vis_updates))
                diagnostic["visual_clip"] = vis_summary

                if not ok_vis:
                    self.db.set_meta("diagnostic_a_verifier", json.dumps(diagnostic, ensure_ascii=False))
                    self.flush(force=True)
                    return False
                log.info("Analyse visuelle CLIP terminée : +%d photo(s) déplacée(s) hors de _A_verifier.", moved_vis)
            except ImportError:
                log.info("Module fastembed absent : analyse visuelle CLIP ignorée sur cet environnement.")
            except Exception as exc:
                log.warning("Analyse visuelle CLIP non aboutie (%s)", exc)

        # Déposer le rapport humain complet dans pCloud
        try:
            self.pc.upload_bytes(report_text.encode("utf-8"), self.work_dir, DIAGNOSTIC_FILENAME)
        except PCloudError as exc:
            log.warning("Impossible d'écrire %s sur pCloud : %s", DIAGNOSTIC_FILENAME, exc)

        self.db.set_meta("diagnostic_a_verifier", json.dumps(diagnostic, ensure_ascii=False))
        self.db.set_meta("resolver_version", str(RESOLVER_VERSION))
        self.flush(force=True)
        log.info("Reclassement complet terminé (%d photo(s) déplacée(s) par métadonnées).", moved_meta)
        return True

    # ------------------------------------------------------------------ Exécution globale
    def run(self) -> None:
        db = self.load_or_init_state()
        try:
            self.ensure_clean_albums_root()
            self.load_polarsteps()

            phase = db.get_meta("phase", "scan")
            if phase == "scan":
                if not self.scan_phase():
                    return
                phase = db.get_meta("phase")

            if phase == "select":
                self.select_phase()
                phase = db.get_meta("phase")

            if phase == "copy":
                if not self.copy_phase():
                    return
                phase = db.get_meta("phase")

            if phase == "done":
                if db.get_meta("resolver_version") != str(RESOLVER_VERSION):
                    self.reclassify_phase()
                    return
                # Met simplement à jour l'export web (ex. si le mot de passe WEB_PASSWORD a changé)
                self.flush(force=True)
                log.info("Albums déjà à jour (phase=done, resolver_version=%s).", RESOLVER_VERSION)
        except Exception as exc:
            log.exception("Erreur fatale dans le pipeline V3 : %s", exc)
            db.set_meta("last_error", f"{type(exc).__name__}: {exc}")
            try:
                self.flush(force=True)
            except Exception:
                pass
            raise
