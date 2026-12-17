"""Lecture d'un export Polarsteps et conversion date -> pays / étape.

Un export Polarsteps contient, par voyage :
  - trip.json      : les étapes (nom, dates, texte, coordonnées éventuelles)
  - locations.json : la trace GPS {latitude, longitude, timestamp}

Le robot utilise deux niveaux de rattachement pour chaque photo :
  1. le point GPS le plus proche dans la trace Polarsteps (tolérance configurable) ;
  2. sinon, l'étape dont la plage de dates contient la date de prise de vue.
Le pays est ensuite déduit des coordonnées (géocodage inverse hors-ligne).
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from .countries_fr import ISO2_FR

log = logging.getLogger("polarsteps")

try:  # géocodage inverse hors-ligne (pas de réseau, pas de quota)
    import reverse_geocoder as _rg
except Exception:  # pragma: no cover - dépendance optionnelle
    _rg = None
    log.warning("reverse_geocoder absent : le pays sera déduit des noms d'étapes uniquement")

_TIME_KEY_HINTS = (
    "start_time", "end_time", "time", "datetime", "timestamp", "date",
    "created_at", "start_date", "end_date",
)
_LAT_KEYS = ("lat", "latitude")
_LON_KEYS = ("lon", "lng", "longitude")


# --------------------------------------------------------------------------- outils

def parse_datetime(value: Any) -> datetime | None:
    """Convertit un horodatage Polarsteps (ISO ou epoch) en datetime UTC."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        ts = float(value)
        if ts > 1e11:  # millisecondes
            ts /= 1000.0
        try:
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if re.fullmatch(r"\d{10,13}", text):
            return parse_datetime(int(text))
        normalised = text.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(normalised)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d",
                    "%d/%m/%Y", "%Y/%m/%d %H:%M:%S"):
            try:
                return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return None


def _lower_keys(obj: dict) -> dict[str, str]:
    return {str(k).lower(): k for k in obj}


def find_datetime(obj: Any) -> datetime | None:
    """Cherche la première valeur temporelle plausible dans un objet imbriqué."""
    if not isinstance(obj, dict):
        return None
    keys = _lower_keys(obj)
    for hint in _TIME_KEY_HINTS:
        if hint in keys:
            dt = parse_datetime(obj[keys[hint]])
            if dt:
                return dt
    for value in obj.values():
        if isinstance(value, (dict, list)):
            dt = find_datetime(value)
            if dt:
                return dt
    return None


def find_latlon(obj: Any) -> tuple[float, float] | None:
    """Cherche la première paire (latitude, longitude) plausible dans un objet."""
    if isinstance(obj, dict):
        keys = _lower_keys(obj)
        lat_key = next((keys[k] for k in _LAT_KEYS if k in keys), None)
        lon_key = next((keys[k] for k in _LON_KEYS if k in keys), None)
        if lat_key and lon_key:
            try:
                lat, lon = float(obj[lat_key]), float(obj[lon_key])
                if -90 <= lat <= 90 and -180 <= lon <= 180 and (lat, lon) != (0.0, 0.0):
                    return lat, lon
            except (TypeError, ValueError):
                pass
        for value in obj.values():
            if isinstance(value, (dict, list)):
                result = find_latlon(value)
                if result:
                    return result
    elif isinstance(obj, list):
        for value in obj:
            result = find_latlon(value)
            if result:
                return result
    return None


def find_text(obj: Any, hints: Iterable[str] = ("name", "display_name", "title", "label")) -> str:
    if not isinstance(obj, dict):
        return ""
    keys = _lower_keys(obj)
    for hint in hints:
        if hint in keys and isinstance(obj[keys[hint]], str) and obj[keys[hint]].strip():
            return obj[keys[hint]].strip()
    return ""


def find_country_text(obj: Any) -> str | None:
    """Cherche un champ contenant un nom de pays déjà résolu par Polarsteps."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if "country" in str(key).lower() and isinstance(value, str) and value.strip():
                return value.strip()
        for value in obj.values():
            if isinstance(value, (dict, list)):
                found = find_country_text(value)
                if found:
                    return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_country_text(value)
            if found:
                return found
    return None


def country_from_coords(lat: float, lon: float) -> str | None:
    """Pays (nom français) à partir de coordonnées, via base hors-ligne.

    Attention à l'antiméridien (180°) : la base de géocodage inverse tranche
    l'océan Pacifique en deux moitiés et classe à tort tout ce qui est juste
    à l'ouest de 180° comme « Wallis-et-Futuna », alors qu'il s'agit de la
    partie est des Fidji (Taveuni est à ~179.95°E, donc -179.89° en notation
    négative = 180.11°E, donc Fidji). On répercute donc ce cas en forcant les
    longitudes au-delà de -179.5 vers leur équivalent positif.
    """
    if _rg is None:
        return None
    if -180.0 <= lon < -179.5:
        # entre -179.5° et 180° : c'est l'est du plan méridien, pas l'ouest
        lon = lon + 360.0
    try:
        hit = _rg.search((lat, lon), mode=1, verbose=False)[0]
    except Exception:  # pragma: no cover
        return None
    code = str(hit.get("cc", "")).lower()
    if code in ISO2_FR:
        return ISO2_FR[code]
    return hit.get("country") or (code.upper() or None)


_FR_INDEX: dict[str, str] | None = None


def _fr_index() -> dict[str, str]:
    global _FR_INDEX
    if _FR_INDEX is None:
        _FR_INDEX = {name.lower(): name for name in ISO2_FR.values()}
    return _FR_INDEX


def normalize_country(value: str | None) -> str | None:
    """Convertit un code ISO (« ES », « pt ») en nom français si possible."""
    if not value:
        return None
    import unicodedata
    text = unicodedata.normalize("NFC", value.strip())
    if len(text) == 2 and text.lower() in ISO2_FR:
        return ISO2_FR[text.lower()]
    return text


def country_from_text(text: str) -> str | None:
    """Repère un nom de pays français dans un texte (ex. « Tokyo, Japon »)."""
    if not text:
        return None
    low = text.lower()
    index = _fr_index()
    for key in sorted(index, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(key)}(?!\w)", low):
            return index[key]
    return None


def _all_text(obj: Any, limit: int = 4000) -> str:
    """Concatène les chaînes d'un objet imbriqué (pour y chercher un pays)."""
    parts: list[str] = []

    def walk(node: Any) -> None:
        if len(" ".join(parts)) > limit:
            return
        if isinstance(node, str):
            parts.append(node)
        elif isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(obj)
    return " ".join(parts)


def sanitize_folder(name: str, fallback: str = "Non_classe") -> str:
    """Rend un texte utilisable comme nom de dossier pCloud."""
    if not name:
        return fallback
    text = unicodedata.normalize("NFKC", name).strip()
    text = re.sub(r"[\\/:*?\"<>|\n\r\t]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" .")
    return text[:80] or fallback


# --------------------------------------------------------------------------- modèle

@dataclass
class Step:
    start: datetime
    end: datetime
    name: str
    country: str | None = None
    lat: float | None = None
    lon: float | None = None


@dataclass
class Resolution:
    country: str
    step: str
    lat: float | None
    lon: float | None
    source: str  # gps_trace | step_window | step_nearest | unknown


@dataclass
class Timeline:
    steps: list[Step] = field(default_factory=list)
    trace: list[tuple[float, float, float]] = field(default_factory=list)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_documents(cls, documents: Iterable[tuple[str, Any]]) -> "Timeline":
        """Construit la chronologie à partir de fichiers (nom, contenu JSON)."""
        timeline = cls()
        for filename, doc in documents:
            lowered = filename.lower()
            if "location" in lowered:
                timeline._add_locations(doc)
            else:
                timeline._add_trip(doc)
        timeline.steps.sort(key=lambda s: s.start)
        timeline.trace.sort(key=lambda p: p[0])
        return timeline

    def _add_locations(self, doc: Any) -> None:
        items = doc.get("locations") if isinstance(doc, dict) else doc
        if not isinstance(items, list):
            items = []
        for item in items:
            if not isinstance(item, dict):
                continue
            coords = find_latlon(item)
            dt = find_datetime(item) or parse_datetime(item.get("timestamp"))
            if coords and dt:
                self.trace.append((dt.timestamp(), coords[0], coords[1]))
        # dédoublonnage de la trace
        seen: set[tuple[float, float, float]] = set()
        unique: list[tuple[float, float, float]] = []
        for point in self.trace:
            key = (round(point[0]), round(point[1], 3), round(point[2], 3))
            if key not in seen:
                seen.add(key)
                unique.append(point)
        self.trace = unique

    def _add_trip(self, doc: Any) -> None:
        if not isinstance(doc, dict):
            return
        raw_steps = doc.get("all_steps")
        if not isinstance(raw_steps, list):
            raw_steps = next(
                (v for k, v in doc.items()
                 if isinstance(v, list) and "step" in str(k).lower()),
                None,
            )
        if not isinstance(raw_steps, list):
            raw_steps = doc.get("steps") if isinstance(doc.get("steps"), list) else []
        for raw in raw_steps:
            if not isinstance(raw, dict):
                continue
            start = parse_datetime(raw.get("start_time")) or find_datetime(raw)
            if start is None:
                continue
            end = parse_datetime(raw.get("end_time")) or start
            if end < start:
                end = start
            coords = find_latlon(raw)
            name = find_text(raw) or "Etape"
            country = normalize_country(find_country_text(raw)) or country_from_text(_all_text(raw))
            self.steps.append(
                Step(
                    start=start,
                    end=end,
                    name=name,
                    country=country,
                    lat=coords[0] if coords else None,
                    lon=coords[1] if coords else None,
                )
            )

    # ------------------------------------------------------------------ résolution
    def _nearest_trace_point(self, ts: float, tolerance_hours: float):
        if not self.trace:
            return None
        stamps = [p[0] for p in self.trace]
        idx = bisect_left(stamps, ts)
        candidates = []
        for i in (idx - 1, idx):
            if 0 <= i < len(self.trace):
                candidates.append(self.trace[i])
        if not candidates:
            return None
        best = min(candidates, key=lambda p: abs(p[0] - ts))
        if abs(best[0] - ts) <= tolerance_hours * 3600:
            return best
        return None

    def _step_for(self, dt: datetime) -> tuple[Step | None, str]:
        for step in self.steps:
            if step.start <= dt <= step.end:
                return step, "step_window"
        if not self.steps:
            return None, "unknown"
        nearest = min(self.steps, key=lambda s: abs((s.start - dt).total_seconds()))
        return nearest, "step_nearest"

    def resolve(self, dt: datetime, tolerance_hours: float = 12.0,
                max_step_gap_days: int = 30) -> Resolution:
        """Rattache une photo à une étape Polarsteps.

        `max_step_gap_days` borne l'écart temporel acceptable : au-delà, on ne
        force plus le rattachement à l'étape la plus proche (sources
        « step_nearest » / « step_coords »). Sans cette borne, une photo hors
        voyage (par exemple un autre voyage de 2017) se retrouve rattachée à
        l'étape la plus proche du carnet et reçoit un pays arbitraire.
        """
        ts = dt.timestamp()
        point = self._nearest_trace_point(ts, tolerance_hours)
        step, mode = self._step_for(dt)

        lat = lon = None
        source = "unknown"
        if point:
            lat, lon, source = point[1], point[2], "gps_trace"
        elif step and step.lat is not None:
            gap_days = abs((step.start - dt).total_seconds()) / 86400.0
            if gap_days <= max_step_gap_days:
                lat, lon, source = step.lat, step.lon, "step_coords"
            else:
                # étape trop lointaine : on garde le nom de l'étape pour
                # information, mais on n'attribue AUCUN pays sur cette base.
                mode = "step_too_far"
                log.info("Étape %s écartée (%.0f j) pour la photo datée %s",
                         step.name, gap_days, dt)

        country = None
        if lat is not None and lon is not None:
            country = country_from_coords(lat, lon)
        if not country and step and step.country and mode != "step_too_far":
            country = step.country
        if not country and step and mode != "step_too_far":
            country = country_from_text(step.name)
        if not country:
            country = "Indeterminé"

        step_name = sanitize_folder(step.name) if step else "Non_classe"
        return Resolution(country=country, step=step_name, lat=lat, lon=lon,
                          source=source if country else mode)

    # ------------------------------------------------------------------ diagnostic
    def describe(self) -> str:
        lines = [f"{len(self.steps)} étape(s), {len(self.trace)} point(s) GPS"]
        for step in self.steps[:15]:
            lines.append(
                f"  - {step.start:%Y-%m-%d %H:%M} -> {step.end:%Y-%m-%d %H:%M}"
                f" | {step.name} | pays={step.country} | gps={step.lat},{step.lon}"
            )
        if self.trace:
            ts, lat, lon = self.trace[0]
            lines.append(f"  1er point GPS : {datetime.fromtimestamp(ts, timezone.utc):%Y-%m-%d %H:%M}"
                         f" ({lat}, {lon})")
        return "\n".join(lines)


def load_timeline_from_documents(files: Iterable[tuple[str, bytes]]) -> Timeline:
    documents = []
    for filename, payload in files:
        try:
            documents.append((filename, json.loads(payload.decode("utf-8-sig"))))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            log.warning("JSON illisible (%s) : %s", filename, exc)
    return Timeline.from_documents(documents)