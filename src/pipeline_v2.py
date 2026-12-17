"""Pipeline V2 : scan → sélection → albums vérifiables.

Règles strictes (issues de l'audit V1) :
1. Photos non destructives : lecture seule des originaux, copies pCloud uniquement.
2. Chaque décision conserve sa preuve (EXIF, GPS, Polarsteps, dossier source, score).
3. Un pays est attribué **seulement** si une preuve GPS/Polarsteps/dossier existe.
4. Conflit preuve/dossier/date => catégorie "A_verifier", jamais forcé.
5. Copie idempotente : manifeste (source_fileid, source_hash, album_path, dest_fileid).
6. Vérification census complète avant de marquer "done".
"""
from __future__ import annotations

import gzip
import json
import logging
import re
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from .geocoder import GeoResult, country_from_coords
from .pcloud_api import FileEntry, PCloud, PCloudError
from .polarsteps import Timeline, load_timeline_from_documents
from .vision import ImageFacts, analyze, reject_reasons
from .cities import nearest_city, nearest_major_city, city_from_step_name, CityResult

log = logging.getLogger("pipeline_v2")

RAW_EXTS = {"cr2", "cr3", "nef", "arw", "dng", "raf", "rw2", "orf", "pef", "srw", "raw", "3fr"}
STATE_FILE = "state_v2.json.gz"

# ---------- Types ----------

@dataclass
class TimeInfo:
    """Date de prise de vue avec sa provenance et sa précision."""
    utc: datetime | None = None
    local: datetime | None = None
    offset_seconds: int | None = None  # offset par rapport à UTC si connu
    source: str = "unknown"            # exif | filename | pcloud | gps | unknown
    precision: str = "unknown"         # "second" | "minute" | "hour" | "day" | "unknown"

    def to_dict(self) -> dict:
        return {
            "utc": self.utc.isoformat() if self.utc else None,
            "local": self.local.isoformat() if self.local else None,
            "offset_seconds": self.offset_seconds,
            "source": self.source,
            "precision": self.precision,
        }

    @staticmethod
    def from_dict(d: dict) -> "TimeInfo":
        utc = datetime.fromisoformat(d["utc"]) if d.get("utc") else None
        local = datetime.fromisoformat(d["local"]) if d.get("local") else None
        return TimeInfo(
            utc=utc,
            local=local,
            offset_seconds=d.get("offset_seconds"),
            source=d.get("source", "unknown"),
            precision=d.get("precision", "unknown"),
        )


@dataclass
class CountryInfo:
    """Attribution pays avec sa preuve."""
    country: str | None = None        # nom français
    country_code: str | None = None   # ISO-2
    source: str = "unknown"           # exif_gps | polarsteps_trace | polarsteps_step | folder_hint | unknown
    confidence: str = "low"           # high | medium | low | conflict
    gps: tuple[float, float] | None = None
    step_name: str | None = None
    trip_id: int | None = None
    step_id: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "CountryInfo":
        return CountryInfo(**d)


@dataclass
class CityInfo:
    """Localité (ville) avec sa distance et sa preuve."""
    name: str | None = None           # nom normalisé pour dossier (ex: "Kyoto")
    name_display: str | None = None   # nom affiché (ex: "Kyoto (Japon)")
    country_code: str | None = None
    distance_km: float = 0.0
    source: str = "unknown"           # geonames | polarsteps_step | unknown
    within_threshold: bool = False    # True si distance <= seuil configuré
    gps: tuple[float, float] | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "CityInfo":
        return CityInfo(**d)


@dataclass
class AnalysisRecord:
    """Enregistrement complet d'analyse d'une photo."""
    fileid: int
    path: str
    name: str
    size: int
    hash: int
    time: TimeInfo | None = None
    facts: ImageFacts | None = None
    reasons: list[str] = field(default_factory=list)
    country: CountryInfo | None = None
    city: CityInfo | None = None
    quality_score: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.time:
            d["time"] = self.time.to_dict()
        if self.facts:
            d["facts"] = self.facts.as_dict()
        if self.country:
            d["country"] = self.country.to_dict()
        if self.city:
            d["city"] = self.city.to_dict()
        return d

    @staticmethod
    def from_dict(d: dict) -> "AnalysisRecord":
        time = TimeInfo.from_dict(d["time"]) if d.get("time") else None
        facts = ImageFacts.from_dict(d["facts"]) if d.get("facts") else None
        country = CountryInfo.from_dict(d["country"]) if d.get("country") else None
        city = CityInfo.from_dict(d["city"]) if d.get("city") else None
        return AnalysisRecord(
            fileid=d["fileid"],
            path=d["path"],
            name=d["name"],
            size=d["size"],
            hash=d["hash"],
            time=time,
            facts=facts,
            reasons=d.get("reasons", []),
            country=country,
            city=city,
            quality_score=d.get("quality_score", 0.0),
        )


@dataclass
class CopyRecord:
    """Traçabilité d'une copie vers les albums."""
    source_fileid: int
    source_hash: int
    source_size: int
    album_path: str
    album_folderid: int
    dest_fileid: int | None = None
    dest_name: str | None = None
    dest_hash: int | None = None
    dest_size: int | None = None
    status: str = "planned"          # planned | copied | renamed | verified | failed
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "CopyRecord":
        return CopyRecord(**d)


# ---------- Helpers ----------

def _now() -> datetime:
    return datetime.now(timezone.utc)


def _date_from_filename(name: str) -> TimeInfo | None:
    patterns = (
        re.compile(r"(?P<y>20\d{2})(?P<m>\d{2})(?P<d>\d{2})[_\-T ](?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})"),
        re.compile(r"(?P<y>20\d{2})-(?P<m>\d{2})-(?P<d>\d{2})[_ T](?P<H>\d{2})[.:](?P<M>\d{2})[.:](?P<S>\d{2})"),
        re.compile(r"(?P<y>20\d{2})(?P<m>\d{2})(?P<d>\d{2})"),
    )
    for pattern in patterns:
        m = pattern.search(name)
        if not m:
            continue
        parts = m.groupdict()
        try:
            dt = datetime(
                int(parts["y"]), int(parts["m"]), int(parts["d"]),
                int(parts.get("H") or 12), int(parts.get("M") or 0), int(parts.get("S") or 0),
                tzinfo=timezone.utc,
            )
            precision = "second" if parts.get("H") else "day"
            return TimeInfo(utc=dt, source="filename", precision=precision)
        except (TypeError, ValueError):
            continue
    return None


def _date_from_pcloud(entry: FileEntry) -> TimeInfo | None:
    for value in (entry.created, entry.modified):
        if not value:
            continue
        try:
            dt = parsedate_to_datetime(value).astimezone(timezone.utc)
            return TimeInfo(utc=dt, source="pcloud", precision="second")
        except (TypeError, ValueError):
            continue
    return None


def _extract_exif_time(facts: ImageFacts) -> TimeInfo | None:
    """Renvoie l'heure EXIF avec offset si disponible."""
    if not facts.taken_at:
        return None
    # L'EXIF n'a pas d'offset natif. On note la source et la précision.
    return TimeInfo(utc=facts.taken_at, source="exif", precision="second")


def _extract_exif_gps(facts: ImageFacts) -> tuple[float, float] | None:
    if facts.gps and -90 <= facts.gps[0] <= 90 and -180 <= facts.gps[1] <= 180:
        return facts.gps
    return None


def _sanitize_folder(name: str, fallback: str = "Non_classe") -> str:
    import unicodedata
    if not name:
        return fallback
    text = unicodedata.normalize("NFKC", name).strip()
    text = re.sub(r"[\\/:*?\"<>|\n\r\t]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" .")
    return text[:80] or fallback


def _target_name(rec: AnalysisRecord, index: int) -> str:
    stamp = "0000-00-00"
    if rec.time and rec.time.utc:
        stamp = rec.time.utc.strftime("%Y-%m-%d")
    suffix = Path(rec.name).suffix.lower()
    return f"{stamp}_{index:04d}{suffix}"


# ---------- Pipeline V2 ----------

class AlbumBotV2:
    def __init__(self, cfg: dict, client: PCloud, out_dir: Path):
        self.cfg = cfg
        self.pc = client
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir: str = cfg["work_dir"]
        self.albums_root: str = cfg["albums_root_v2"]  # nouvelle racine V2
        self.deadline = time.monotonic() + float(cfg["runtime"]["max_runtime_minutes"]) * 60
        self.timeline = Timeline()
        self.trips_by_id: dict[int, dict] = {}
        self.state: dict = {
            "phase": "scan",
            "schema_version": 2,
            "config_hash": "",
            "geo_hash": "",
            "polarsteps_hash": "",
            "analysis": {},              # fileid -> AnalysisRecord
            "kept": {},                  # fileid -> AnalysisRecord (sélectionnés)
            "copies": {},                # fileid -> CopyRecord
            "stats": {},
            "updated": None,
            "summary": {},
        }
        self._since_flush = 0
        self._last_flush = time.monotonic()
        self._folder_cache: dict[str, tuple[str, int]] = {}  # chemin -> (path_réel, folderid)
        self._used_names: dict[str, set[str]] = {}

    # ----- Persistance -----

    def _state_path(self) -> str:
        return f"{self.work_dir}/{STATE_FILE}"

    def _compute_hashes(self) -> None:
        import hashlib
        # Config hash
        cfg_str = json.dumps(self.cfg, sort_keys=True, separators=(",", ":"))
        self.state["config_hash"] = hashlib.sha256(cfg_str.encode()).hexdigest()[:16]
        # GeoJSON hash
        geo_data = (Path(__file__).resolve().parent / "assets" / "ne_110m_admin_0_countries.geojson").read_bytes()
        self.state["geo_hash"] = hashlib.sha256(geo_data).hexdigest()[:16]
        # Polarsteps hash
        ps_hashes = []
        for entry in self.pc.walk_files(self.cfg["polarsteps"]["pcloud_dir"]):
            if entry.name.endswith(".json") and entry.size < 40_000_000:
                ps_hashes.append(entry.hash)
        self.state["polarsteps_hash"] = hashlib.sha256(str(sorted(ps_hashes)).encode()).hexdigest()[:16]

    def load_state(self) -> None:
        try:
            raw = self.pc.download_to_bytes(self.work_dir, STATE_FILE)
        except PCloudError as exc:
            log.warning("État illisible (%s), on repart de zéro", exc)
            raw = None
        if raw:
            try:
                loaded_state = json.loads(gzip.decompress(raw).decode("utf-8"))
                # Calculer les NOUVEAUX hashes AVANT d'écraser l'état
                self._compute_hashes()
                new_config_hash = self.state["config_hash"]
                new_geo_hash = self.state["geo_hash"]
                new_polarsteps_hash = self.state["polarsteps_hash"]
                
                # Vérifier les hashes pour invalider les décisions obsolètes
                if (loaded_state.get("config_hash") != new_config_hash or
                    loaded_state.get("geo_hash") != new_geo_hash or
                    loaded_state.get("polarsteps_hash") != new_polarsteps_hash):
                    log.warning("Hash changé (config/geo/polarsteps) : réinitialisation de l'analyse")
                    self.state = {"phase": "scan", "schema_version": 2, "analysis": {}, "kept": {}, "copies": {}, "stats": {}}
                    self._compute_hashes()
                else:
                    self.state = loaded_state
                    log.info("État V2 rechargé : phase=%s, %d photo(s) analysée(s), %d retenue(s), %d copie(s)",
                             self.state.get("phase"), len(self.state.get("analysis", {})),
                             len(self.state.get("kept", {})), len(self.state.get("copies", {})))
            except (OSError, ValueError) as exc:
                log.warning("État corrompu (%s), on repart de zéro", exc)
        else:
            self._compute_hashes()

    def flush(self, force: bool = False) -> None:
        if not force and self._since_flush == 0:
            return
        self.state["updated"] = _now().isoformat()
        payload = gzip.compress(json.dumps(self.state, default=lambda o: o.to_dict() if hasattr(o, "to_dict") else o, separators=(",", ":")).encode("utf-8"))
        try:
            self.pc.upload_bytes(payload, self.work_dir, STATE_FILE)
        except PCloudError as exc:
            log.warning("Sauvegarde de l'état impossible : %s", exc)
        self._since_flush = 0
        self._last_flush = time.monotonic()
        self.write_dashboard()
        self.write_report()

    def _maybe_flush(self) -> None:
        self._since_flush += 1
        if self._since_flush >= int(self.cfg["runtime"]["flush_every_files"]):
            self.flush()
        elif time.monotonic() - self._last_flush > 600:
            self.flush()

    def _time_left(self) -> float:
        return self.deadline - time.monotonic()

    # ----- Polarsteps -----

    def load_timeline(self) -> None:
        folder = self.cfg["polarsteps"]["pcloud_dir"]
        documents: list[tuple[str, bytes]] = []
        for entry in self.pc.walk_files(folder):
            if entry.name.lower().endswith(".json") and entry.size < 40_000_000:
                try:
                    documents.append((entry.name, self.pc.read_bytes(entry.fileid)))
                except PCloudError as exc:
                    log.warning("Lecture impossible %s : %s", entry.path, exc)
        self.timeline = load_timeline_from_documents(documents)
        log.info("Polarsteps V2 : %s", self.timeline.describe().splitlines()[0])
        (self.out_dir / "polarsteps_debug.txt").write_text(self.timeline.describe(), encoding="utf-8")

    def _resolve_country(self, entry: FileEntry, facts: ImageFacts, time: TimeInfo | None) -> CountryInfo:
        """Résout le pays avec preuve et confiance. Jamais de pays forcé sans preuve."""
        # 1. GPS EXIF -> polygones pays (priorité absolue)
        gps = _extract_exif_gps(facts)
        if gps:
            geo = country_from_coords(*gps)
            if geo:
                return CountryInfo(
                    country=geo.country_name,
                    country_code=geo.country_code,
                    source="exif_gps",
                    confidence="high",
                    gps=gps,
                )
            return CountryInfo(
                country=None,
                source="exif_gps",
                confidence="low",
                gps=gps,
            )

        # 2. Polarsteps trace GPS (si date fiable)
        if time and time.utc:
            res = self.timeline.resolve(
                time.utc,
                float(self.cfg["polarsteps"]["gps_match_hours"]),
                int(self.cfg["polarsteps"].get("max_step_gap_days", 30)),
            )
            if res.source == "gps_trace" and res.lat is not None and res.lon is not None:
                geo = country_from_coords(res.lat, res.lon)
                if geo:
                    return CountryInfo(
                        country=geo.country_name,
                        country_code=geo.country_code,
                        source="polarsteps_trace",
                        confidence="high",
                        gps=(res.lat, res.lon),
                        step_name=res.step,
                    )
            # Étape avec coordonnées, mais écart temporel contrôlé
            if res.source in ("step_coords", "step_window") and res.lat is not None and res.lon is not None:
                geo = country_from_coords(res.lat, res.lon)
                if geo:
                    return CountryInfo(
                        country=geo.country_name,
                        country_code=geo.country_code,
                        source="polarsteps_step",
                        confidence="medium",
                        gps=(res.lat, res.lon),
                        step_name=res.step,
                    )

        # 3. Indice dossier source (faible confiance, seulement pour alerte)
        folder_hint = None
        for src in self.cfg["source_folders"]:
            if entry.path.startswith(src.rstrip("/") + "/"):
                rel = entry.path[len(src.rstrip("/")) + 1:]
                first = rel.split("/")[0] if rel else ""
                # Exemple : "251 COREE DU SUD seoul" -> "COREE DU SUD"
                m = re.match(r"\d+\s+([A-ZÀ-ÿ\s]+)", first)
                if m:
                    folder_hint = m.group(1).strip()
                    break

        # Si on a un hint dossier mais rien d'autre -> conflit potentiel
        if folder_hint and not time:
            return CountryInfo(
                country=folder_hint,
                source="folder_hint",
                confidence="low",
                step_name="Sans_date",
            )

        # 4. Inconnu -> A_verifier
        return CountryInfo(
            country="A_verifier",
            source="unknown",
            confidence="low",
            step_name="Non_classe",
        )

    def _resolve_city(self, entry: FileEntry, facts: ImageFacts, time: TimeInfo | None,
                      country: CountryInfo) -> CityInfo:
        """Résout la localité (ville) la plus proche avec sa distance.
        
        Utilise le GPS EXIF en priorité, sinon le GPS Polarsteps (si source polarsteps_trace/step),
        sinon le nom d'étape Polarsteps.
        Privilégie les villes principales (population >= 50000) pour éviter les quartiers.
        Si la distance dépasse le seuil -> Localite_indeterminee.
        """
        max_km = float(self.cfg.get("filters", {}).get("max_city_distance_km", 80.0))
        
        # 1. GPS EXIF -> ville principale la plus proche
        gps = _extract_exif_gps(facts)
        if gps and country and country.country_code:
            city = nearest_major_city(gps[0], gps[1], country_code=country.country_code, max_km=max_km)
            if city:
                return CityInfo(
                    name=city.name if city.within_threshold else "Localite_indeterminee",
                    name_display=city.name_display,
                    country_code=city.country_code,
                    distance_km=city.distance_km,
                    source="geonames",
                    within_threshold=city.within_threshold,
                    gps=gps,
                )
        
        # 2. GPS Polarsteps (si le pays vient de la trace ou de l'étape avec coords)
        # Ne pas utiliser si source=step_too_far (géré dans polarsteps.py par source != step_too_far)
        if country and country.gps and country.country_code and country.source in ("polarsteps_trace", "polarsteps_step"):
            gps = country.gps
            city = nearest_major_city(gps[0], gps[1], country_code=country.country_code, max_km=max_km)
            if city:
                return CityInfo(
                    name=city.name if city.within_threshold else "Localite_indeterminee",
                    name_display=city.name_display,
                    country_code=city.country_code,
                    distance_km=city.distance_km,
                    source="geonames",
                    within_threshold=city.within_threshold,
                    gps=gps,
                )
        
        # 3. Polarsteps step name -> ville (fallback sans GPS)
        # Plus strict : limites de mots
        if country and country.step_name and country.country_code:
            city = city_from_step_name(country.step_name, country_code=country.country_code)
            if city:
                return CityInfo(
                    name=city.name,
                    name_display=city.name_display,
                    country_code=city.country_code,
                    distance_km=0.0,
                    source="polarsteps_step",
                    within_threshold=True,
                    gps=(city.lat, city.lon),
                )
        
        # 4. Pas de ville fiable
        return CityInfo(
            name="Localite_indeterminee",
            name_display="Localité indéterminée",
            country_code=country.country_code if country else None,
            distance_km=0.0,
            source="unknown",
            within_threshold=False,
        )

    # ----- Phase 1 : Scan -----

    def scan_phase(self) -> bool:
        analysis: dict[int, AnalysisRecord] = {int(k): v for k, v in self.state["analysis"].items()}
        stats = self.state.setdefault("stats", {})
        total_images = 0

        def add_stat(reason: str) -> None:
            stats[reason] = stats.get(reason, 0) + 1

        for folder in self.cfg["source_folders"]:
            for entry in self.pc.walk_files(folder):
                if not entry.is_image:
                    continue
                total_images += 1
                stats["total_images"] = total_images
                key = entry.fileid
                if key in analysis:
                    continue
                ext = entry.name.lower().rsplit(".", 1)[-1]
                if ext in RAW_EXTS:
                    analysis[key] = AnalysisRecord(
                        fileid=key, path=entry.path, name=entry.name, size=entry.size,
                        hash=entry.hash, reasons=["raw_non_supporte"]
                    )
                    add_stat("raw_non_supporte")
                    self._maybe_flush()
                    continue
                if entry.size > 80_000_000:
                    analysis[key] = AnalysisRecord(
                        fileid=key, path=entry.path, name=entry.name, size=entry.size,
                        hash=entry.hash, reasons=["fichier_trop_gros"]
                    )
                    add_stat("fichier_trop_gros")
                    self._maybe_flush()
                    continue

                try:
                    data = self.pc.read_bytes(entry.fileid)
                except Exception as exc:
                    log.warning("Téléchargement impossible %s : %s", entry.path, exc)
                    analysis[key] = AnalysisRecord(
                        fileid=key, path=entry.path, name=entry.name, size=entry.size,
                        hash=entry.hash, reasons=["erreur_telechargement"]
                    )
                    add_stat("erreur_telechargement")
                    self.state["analysis"] = {k: v.to_dict() for k, v in analysis.items()}
                    self._maybe_flush()
                    continue

                facts = analyze(data, entry.name)
                if facts is None:
                    analysis[key] = AnalysisRecord(
                        fileid=key, path=entry.path, name=entry.name, size=entry.size,
                        hash=entry.hash, reasons=["illisible"]
                    )
                    add_stat("illisible")
                    self.state["analysis"] = {k: v.to_dict() for k, v in analysis.items()}
                    self._maybe_flush()
                    continue

                reasons = reject_reasons(facts, entry.name, self.cfg["filters"])
                time = _extract_exif_time(facts) or _date_from_filename(entry.name) or _date_from_pcloud(entry)
                country = self._resolve_country(entry, facts, time)
                city = self._resolve_city(entry, facts, time, country)

                quality = facts.quality if hasattr(facts, "quality") else 0.0

                analysis[key] = AnalysisRecord(
                    fileid=key,
                    path=entry.path,
                    name=entry.name,
                    size=entry.size,
                    hash=entry.hash,
                    time=time,
                    facts=facts,
                    reasons=reasons,
                    country=country,
                    city=city,
                    quality_score=quality,
                )
                for reason in reasons:
                    add_stat(reason)
                self.state["analysis"] = {k: v.to_dict() for k, v in analysis.items()}
                self._maybe_flush()

                if self._time_left() < 120:
                    log.info("Budget de temps atteint pendant le scan (%d analysées)", len(analysis))
                    self.flush(force=True)
                    return False

        log.info("Scan V2 terminé : %d photos au total, %d analysées", total_images, len(analysis))
        self.state["analysis"] = {k: v.to_dict() for k, v in analysis.items()}
        self.state["phase"] = "select"
        self.flush(force=True)
        return True

    # ----- Phase 2 : Sélection -----

    def select_phase(self) -> None:
        analysis = {k: AnalysisRecord.from_dict(v) for k, v in self.state["analysis"].items()}
        kept: dict[int, AnalysisRecord] = {}
        stats = self.state.setdefault("stats", {})

        # 1. Garder les photos sans défaut technique
        candidates = [(k, v) for k, v in analysis.items() if not v.reasons]
        log.info("Candidates sans défaut : %d / %d", len(candidates), len(analysis))

        # 2. Doublons exacts (même hash pCloud)
        by_hash: dict[int, list[tuple[int, AnalysisRecord]]] = {}
        for key, rec in candidates:
            by_hash.setdefault(rec.hash, []).append((key, rec))
        deduped: list[tuple[int, AnalysisRecord]] = []
        for group in by_hash.values():
            if len(group) == 1:
                deduped.append(group[0])
                continue
            group.sort(key=lambda kv: (-kv[1].quality_score, kv[1].path))
            deduped.append(group[0])
            for _key, _rec in group[1:]:
                stats["doublon_exact"] = stats.get("doublon_exact", 0) + 1
        deduped.sort(key=lambda kv: kv[1].time.utc if kv[1].time and kv[1].time.utc else datetime.max.replace(tzinfo=timezone.utc))

        # 3. Rafales (dHash + même caméra + temps proche)
        if self.cfg["filters"].get("detect_bursts", True):
            window = float(self.cfg["filters"].get("burst_window_seconds", 4))
            max_dist = int(self.cfg["filters"].get("burst_hash_distance", 12))
            from .vision import hamming
            last_kept: tuple[int, AnalysisRecord] | None = None
            for key, rec in deduped:
                if last_kept is not None:
                    prev = last_kept[1]
                    same_camera = (prev.facts and rec.facts and
                                   prev.facts.camera and rec.facts.camera and
                                   prev.facts.camera == rec.facts.camera)
                    close_time = False
                    if prev.time and rec.time and prev.time.utc and rec.time.utc:
                        close_time = abs((rec.time.utc - prev.time.utc).total_seconds()) <= window
                    similar = prev.facts and rec.facts and hamming(prev.facts.dhash, rec.facts.dhash) <= max_dist
                    if same_camera and close_time and similar:
                        stats["rafale"] = stats.get("rafale", 0) + 1
                        # Garder la meilleure
                        if rec.quality_score > prev.quality_score:
                            kept.pop(last_kept[0], None)
                            kept[key] = rec
                            last_kept = (key, rec)
                        continue
                kept[key] = rec
                last_kept = (key, rec)
        else:
            for key, rec in deduped:
                kept[key] = rec

        # 4. Top N par pays (si configuré)
        top_n = int(self.cfg["albums"].get("top_per_country", 0))
        if top_n > 0:
            by_country: dict[str, list[tuple[int, AnalysisRecord]]] = {}
            for key, rec in kept.items():
                cname = rec.country.country if rec.country and rec.country.country != "A_verifier" else "Inconnu"
                by_country.setdefault(cname, []).append((key, rec))
            for country, group in by_country.items():
                if len(group) <= top_n:
                    continue
                group.sort(key=lambda kv: -kv[1].quality_score)
                for key, _rec in group[top_n:]:
                    kept.pop(key, None)
                    stats["hors_top_n"] = stats.get("hors_top_n", 0) + 1

        self.state["kept"] = {k: v.to_dict() for k, v in kept.items()}
        self.state["stats"]["kept"] = len(kept)
        log.info("Sélection V2 : %d photo(s) retenue(s) sur %d analysée(s)", len(kept), len(analysis))
        self.state["phase"] = "copy"
        self.flush(force=True)

    # ----- Phase 3 : Albums (copie + vérification) -----

    def _ensure_folder(self, path: str) -> tuple[str, int]:
        if path in self._folder_cache:
            return self._folder_cache[path]
        real_path, folder_id = self.pc.ensure_folder(path)
        self._folder_cache[path] = (real_path, folder_id)
        self._used_names[real_path] = {f.name for f in self.pc.walk_files(real_path)}
        return real_path, folder_id

    def copy_phase(self) -> bool:
        kept = {k: AnalysisRecord.from_dict(v) for k, v in self.state["kept"].items()}
        copies = {k: CopyRecord.from_dict(v) for k, v in self.state["copies"].items()}

        # Grouper par pays/ville/étape
        grouped: dict[tuple[str, str, str], list[tuple[int, AnalysisRecord]]] = {}
        for key, rec in kept.items():
            cname = rec.country.country if rec.country else "Inconnu"
            city_name = rec.city.name if rec.city else "Localite_indeterminee"
            sname = rec.country.step_name if rec.country else "Sans_date"
            grouped.setdefault((cname, city_name, sname), []).append((key, rec))

        # Position chronologique dans chaque groupe
        index_by_key: dict[int, int] = {}
        for group in grouped.values():
            group.sort(key=lambda kv: kv[1].time.utc if kv[1].time and kv[1].time.utc else datetime.max.replace(tzinfo=timezone.utc))
            for position, (key, _rec) in enumerate(group, start=1):
                index_by_key[key] = position

        for (country, city, step), group in sorted(grouped.items()):
            group.sort(key=lambda kv: kv[1].time.utc if kv[1].time and kv[1].time.utc else datetime.max.replace(tzinfo=timezone.utc))
            folder = f"{self.albums_root}/{_sanitize_folder(country)}/{_sanitize_folder(city)}/{_sanitize_folder(step)}"
            real_path, folder_id = self._ensure_folder(folder)
            used = self._used_names.setdefault(real_path, set())

            for index, (key, rec) in enumerate(group, start=1):
                if self._time_left() < 60:
                    log.info("Budget de temps atteint pendant la copie (%d copiées)", len([c for c in copies.values() if c.status == "verified"]))
                    self.flush(force=True)
                    return False

                if key in copies and copies[key].status == "verified":
                    # Déjà vérifiée
                    continue

                target_name = _target_name(rec, index)
                # Éviter collisions
                counter = 1
                orig = target_name
                while target_name in used:
                    target_name = f"{orig.rsplit('.',1)[0]}_{counter}.{orig.rsplit('.',1)[1] if '.' in orig else 'jpg'}"
                    counter += 1
                used.add(target_name)

                # Copie
                try:
                    result = self.pc.call("copyfile", fileid=key, tofolderid=folder_id)
                except PCloudError as exc:
                    log.warning("Copie impossible %s : %s", rec.path, exc)
                    copies[key] = CopyRecord(
                        source_fileid=key, source_hash=rec.hash, source_size=rec.size,
                        album_path=real_path, album_folderid=folder_id,
                        dest_name=target_name, status="failed", error=str(exc)
                    )
                    continue

                new_id = result.get("metadata", {}).get("fileid")
                if not new_id:
                    copies[key] = CopyRecord(
                        source_fileid=key, source_hash=rec.hash, source_size=rec.size,
                        album_path=real_path, album_folderid=folder_id,
                        dest_name=target_name, status="failed", error="no fileid returned"
                    )
                    continue

                copies[key] = CopyRecord(
                    source_fileid=key, source_hash=rec.hash, source_size=rec.size,
                    album_path=real_path, album_folderid=folder_id,
                    dest_fileid=new_id, dest_name=target_name,
                    status="copied"
                )

                # Renommage
                if self.cfg["albums"].get("rename_chronologically", True):
                    try:
                        self.pc.rename_file(new_id, target_name)
                        copies[key].status = "renamed"
                    except PCloudError as exc:
                        log.warning("Renommage impossible (%s) pour %s", exc, target_name)
                        copies[key].error = f"rename: {exc}"

                self._maybe_flush()

        # ----- VÉRIFICATION RÉELLE COMPLÈTE -----
        log.info("Vérification réelle des copies...")
        verified = 0
        missing = 0
        for key, copy_rec in copies.items():
            if copy_rec.status in ("verified", "failed"):
                continue
            if not copy_rec.dest_fileid:
                continue
            try:
                meta = self.pc.call("stat", fileid=copy_rec.dest_fileid)["metadata"]
                actual_hash = int(meta.get("hash", 0))
                actual_size = int(meta.get("size", 0))
                actual_name = meta.get("name", "")
                if actual_hash == copy_rec.source_hash and actual_size == copy_rec.source_size and actual_name == copy_rec.dest_name:
                    copy_rec.status = "verified"
                    copy_rec.dest_hash = actual_hash
                    copy_rec.dest_size = actual_size
                    verified += 1
                else:
                    log.error("Vérification échouée pour fileid=%d : hash=%d vs %d, size=%d vs %d, name=%s vs %s",
                              copy_rec.dest_fileid, actual_hash, copy_rec.source_hash, actual_size, copy_rec.source_size, actual_name, copy_rec.dest_name)
                    copy_rec.status = "failed"
                    copy_rec.error = "verification_mismatch"
                    missing += 1
            except PCloudError as exc:
                log.error("Stat impossible pour dest_fileid=%d : %s", copy_rec.dest_fileid, exc)
                copy_rec.status = "failed"
                copy_rec.error = f"stat: {exc}"
                missing += 1

        # Census complet : lister TOUS les fichiers dans les albums et vérifier l'exhaustivité
        album_index: dict[str, dict[int, set[str]]] = {}
        for entry in self.pc.walk_files(self.albums_root):
            parent = entry.path.rsplit("/", 1)[0] if "/" in entry.path else "/"
            album_index.setdefault(parent, {}).setdefault(entry.hash, set()).add(entry.name)

        # Vérifier que chaque kept a sa copie vérifiée dans le bon dossier
        for key, rec in kept.items():
            cname = rec.country.country if rec.country else "Inconnu"
            city_name = rec.city.name if rec.city else "Localite_indeterminee"
            sname = rec.country.step_name if rec.country else "Sans_date"
            target_folder = f"{self.albums_root}/{_sanitize_folder(cname)}/{_sanitize_folder(city_name)}/{_sanitize_folder(sname)}"
            if copy_rec := copies.get(key):
                if copy_rec.status != "verified":
                    missing += 1
                    continue
                if copy_rec.dest_hash not in album_index.get(target_folder, {}):
                    missing += 1
                    copy_rec.error = "not_in_album_index"
                    copy_rec.status = "failed"
            else:
                missing += 1

        self.state["copies"] = {k: v.to_dict() for k, v in copies.items()}
        self.state["stats"]["copied_verified"] = verified
        self.state["stats"]["copied_missing"] = missing

        log.info("Copies V2 : %d vérifiées, %d manquantes/échouées", verified, missing)

        if missing > 0:
            self.state["phase"] = "copy"
            self.flush(force=True)
            return False

        self.state["phase"] = "done"
        self.flush(force=True)
        log.info("Albums V2 terminés et vérifiés : %d photo(s)", verified)
        return True

    # ----- Rapports -----

    def _summary(self) -> dict:
        analysis = {k: AnalysisRecord.from_dict(v) for k, v in self.state["analysis"].items()}
        kept = {k: AnalysisRecord.from_dict(v) for k, v in self.state["kept"].items()}
        total = max(int(self.state.get("stats", {}).get("total_images", 0)), len(analysis), 1)
        countries: dict[str, dict] = {}
        city_stats = {"within_threshold": 0, "indeterminate": 0}
        for rec in kept.values():
            cname = rec.country.country if rec.country else "Inconnu"
            entry = countries.setdefault(cname, {"name": cname, "kept": 0, "steps": {}, "confidence": {}})
            entry["kept"] += 1
            step = rec.country.step_name if rec.country else "Sans_date"
            entry["steps"][step] = entry["steps"].get(step, 0) + 1
            conf = rec.country.confidence if rec.country else "low"
            entry["confidence"][conf] = entry["confidence"].get(conf, 0) + 1
            
            # City stats
            if rec.city:
                if rec.city.within_threshold:
                    city_stats["within_threshold"] += 1
                else:
                    city_stats["indeterminate"] += 1
        return {
            "updated": _now().isoformat(timespec="seconds"),
            "phase": self.state.get("phase"),
            "progress": round(min(1.0, len(analysis) / total), 3),
            "totals": {
                "images": total,
                "analysed": len(analysis),
                "kept": len(kept),
                "copied_verified": self.state.get("stats", {}).get("copied_verified", 0),
                "copied_missing": self.state.get("stats", {}).get("copied_missing", 0),
            },
            "reasons": self.state.get("stats", {}),
            "city_stats": city_stats,
            "countries": sorted(countries.values(), key=lambda c: -c["kept"]),
        }

    def write_dashboard(self) -> None:
        payload = self._summary()
        (self.out_dir / "data.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def write_report(self) -> None:
        report = {
            "summary": self._summary(),
            "albums_root": self.albums_root,
        }
        (self.out_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            self.pc.upload_bytes(
                json.dumps(report, ensure_ascii=False).encode("utf-8"),
                self.work_dir, "report.json")
        except PCloudError:
            pass

    # ----- Orchestration -----

    def run(self) -> None:
        self.pc.create_folder(self.albums_root)
        self.pc.create_folder(self.work_dir)
        self.load_state()
        if self.state.get("phase") == "done":
            log.info("État V2 « terminé » : on contrôle la présence réelle.")
            self.load_timeline()
            if self.copy_phase():
                log.info("Albums vérifiés : rien à refaire.")
            else:
                log.warning("Des photos manquent : le robot les recopie au prochain tour.")
            self.write_dashboard()
            return
        self.load_timeline()

        if self.state.get("phase") == "scan":
            if not self.scan_phase():
                return
        if self.state.get("phase") == "select":
            self.select_phase()
        if self.state.get("phase") == "copy":
            if not self.copy_phase():
                return
        self.state["phase"] = "done"
        self.flush(force=True)
        log.info("Traitement V2 complet terminé.")
