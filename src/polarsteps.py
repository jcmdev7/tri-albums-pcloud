"""Parseur propre d'un export Polarsteps (trip.json + locations.json).

Supporte plusieurs voyages dans le même dossier Polarsteps sur pCloud.
"""

from __future__ import annotations

import json
import logging
import re
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .geo import GeoEngine, get_geo_engine, haversine_km

log = logging.getLogger("polarsteps")


def parse_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        ts = float(value)
        if ts > 1e11:
            ts /= 1000.0
        if ts <= 0:
            return None
        try:
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if re.fullmatch(r"\d{10,13}", text):
            return parse_timestamp(int(text))
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d/%m/%Y"):
            try:
                return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return None


def _extract_latlon(obj: Any) -> tuple[float, float] | None:
    if not isinstance(obj, dict):
        return None
    lat = obj.get("lat") if obj.get("lat") is not None else obj.get("latitude")
    lon = obj.get("lon")
    if lon is None:
        lon = obj.get("lng") if obj.get("lng") is not None else obj.get("longitude")
    if lat is not None and lon is not None:
        try:
            la, lo = float(lat), float(lon)
            if -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0 and (abs(la) > 1e-5 or abs(lo) > 1e-5):
                return round(la, 6), round(lo, 6)
        except (TypeError, ValueError):
            pass
    for key in ("location", "coordinates", "position"):
        sub = obj.get(key)
        if isinstance(sub, dict):
            res = _extract_latlon(sub)
            if res:
                return res
    return None


@dataclass
class Trip:
    trip_id: str
    name: str
    start_at: datetime | None
    end_at: datetime | None

    def to_db_dict(self) -> dict[str, Any]:
        return {
            "trip_id": self.trip_id,
            "name": self.name,
            "start_at": self.start_at.isoformat() if self.start_at else None,
            "end_at": self.end_at.isoformat() if self.end_at else None,
        }


@dataclass
class Step:
    step_id: str
    trip_id: str
    trip_name: str
    name: str
    country_code: str | None
    country_name: str | None
    lat: float | None
    lon: float | None
    start_at: datetime
    end_at: datetime
    description: str = ""

    def to_db_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "trip_id": self.trip_id,
            "trip_name": self.trip_name,
            "name": self.name,
            "country_code": self.country_code,
            "country_name": self.country_name,
            "lat": self.lat,
            "lon": self.lon,
            "start_at": self.start_at.isoformat(),
            "end_at": self.end_at.isoformat(),
            "description": self.description[:500],
        }


@dataclass
class TracePoint:
    trip_id: str
    ts: int
    lat: float
    lon: float

    def to_db_dict(self) -> dict[str, Any]:
        return {"trip_id": self.trip_id, "ts": self.ts, "lat": self.lat, "lon": self.lon}


@dataclass
class PolarstepsTimeline:
    trips: list[Trip] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    trace: list[TracePoint] = field(default_factory=list)
    _trace_ts: list[int] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.trips.sort(key=lambda t: (t.start_at or datetime.min.replace(tzinfo=timezone.utc), t.name))
        self.steps.sort(key=lambda s: s.start_at)
        self.trace.sort(key=lambda p: p.ts)
        # Déduplication simple par timestamp
        dedup_trace: list[TracePoint] = []
        last_ts = -1
        for p in self.trace:
            if p.ts != last_ts:
                dedup_trace.append(p)
                last_ts = p.ts
        self.trace = dedup_trace
        self._trace_ts = [p.ts for p in self.trace]

        # Déduplication des étapes jumelles (même voyage, même nom, même jour -> ex. 2 posts Polarsteps au même endroit)
        merged_steps: dict[tuple[str, str, str], Step] = {}
        for s in self.steps:
            key = (
                s.trip_id,
                re.sub(r"\s+", " ", s.name.strip().casefold()),
                s.start_at.date().isoformat(),
            )
            if key not in merged_steps:
                merged_steps[key] = s
            else:
                prev = merged_steps[key]
                prev.start_at = min(prev.start_at, s.start_at)
                prev.end_at = max(prev.end_at, s.end_at)
                if len(s.description) > len(prev.description):
                    prev.description = s.description
                if prev.lat is None and s.lat is not None:
                    prev.lat, prev.lon = s.lat, s.lon
        self.steps = sorted(merged_steps.values(), key=lambda s: s.start_at)

        # Calcul automatique de end_at d'une étape si non fourni (borné par l'étape suivante du même voyage)
        by_trip: dict[str, list[Step]] = {}
        for s in self.steps:
            by_trip.setdefault(s.trip_id, []).append(s)
        for trip_steps in by_trip.values():
            for i, s in enumerate(trip_steps):
                if s.end_at <= s.start_at and i + 1 < len(trip_steps):
                    nxt = trip_steps[i + 1].start_at
                    if (nxt - s.start_at).total_seconds() <= 30 * 86400:
                        s.end_at = nxt

    def nearest_trace(self, dt: datetime, max_hours: float = 12.0) -> tuple[TracePoint, float] | None:
        if not self.trace:
            return None
        target = int(dt.timestamp())
        idx = bisect_left(self._trace_ts, target)
        best: TracePoint | None = None
        best_diff = float("inf")
        for cand_idx in (idx - 1, idx):
            if 0 <= cand_idx < len(self.trace):
                cand = self.trace[cand_idx]
                diff = abs(cand.ts - target)
                if diff < best_diff:
                    best_diff = diff
                    best = cand
        if best is None or best_diff > max_hours * 3600.0:
            return None
        return best, best_diff / 3600.0

    def match_step_by_time(self, dt: datetime, max_gap_days: int = 14) -> tuple[Step, float] | None:
        """Retourne l'étape contenant `dt` ou la plus proche dans le rayon `max_gap_days`."""
        if not self.steps:
            return None
        # 1. Inclusion directe dans une étape
        for s in self.steps:
            if s.start_at <= dt <= s.end_at:
                return s, 0.0

        # 2. Proximité temporelle bornée (uniquement si un voyage couvre la période)
        best: Step | None = None
        best_days = float("inf")
        for s in self.steps:
            if dt < s.start_at:
                gap = (s.start_at - dt).total_seconds() / 86400.0
            else:
                gap = (dt - s.end_at).total_seconds() / 86400.0
            if gap < best_days:
                best_days = gap
                best = s
        if best is None or best_days > float(max_gap_days):
            return None
        return best, best_days

    def nearest_step_for_coords(
        self,
        lat: float,
        lon: float,
        dt: datetime | None = None,
        max_km: float = 80.0,
        max_days: float = 14.0,
    ) -> Step | None:
        """Retrouve l'étape Polarsteps cohérente à la fois géographiquement (et temporellement si date dispo)."""
        best: Step | None = None
        best_score = float("inf")
        for s in self.steps:
            if s.lat is None or s.lon is None:
                continue
            dist = haversine_km(lat, lon, s.lat, s.lon)
            if dist > max_km:
                continue
            if dt is not None:
                if s.start_at <= dt <= s.end_at:
                    gap_days = 0.0
                else:
                    gap_days = min(abs((dt - s.start_at).total_seconds()), abs((dt - s.end_at).total_seconds())) / 86400.0
                if gap_days > max_days:
                    continue
                score = dist + gap_days * 15.0
            else:
                score = dist
            if score < best_score:
                best_score = score
                best = s
        return best


def _extract_trip_key(doc_path: str) -> str:
    parts = [p for p in doc_path.strip("/").split("/") if p]
    return parts[-2] if len(parts) >= 2 else "voyage"


def parse_polarsteps_documents(
    documents: list[tuple[str, bytes]],
    geo: GeoEngine | None = None,
) -> PolarstepsTimeline:
    """Parse tous les fichiers JSON (`trip.json`, `locations.json`) d'un export Polarsteps."""
    geo = geo or get_geo_engine()
    trips: dict[str, Trip] = {}
    steps: dict[str, Step] = {}
    trace: list[TracePoint] = []

    for doc_path, raw in documents:
        try:
            data = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError as exc:
            log.warning("JSON Polarsteps invalide (%s) : %s", doc_path, exc)
            continue

        folder_trip_key = _extract_trip_key(doc_path)

        # Format locations.json : {"locations": [{"lat": ..., "lon": ..., "time": ...}]}
        if isinstance(data, dict) and isinstance(data.get("locations"), list):
            for pt in data["locations"]:
                if not isinstance(pt, dict):
                    continue
                ll = _extract_latlon(pt)
                dt = parse_timestamp(pt.get("time") or pt.get("timestamp") or pt.get("datetime"))
                if ll and dt:
                    trace.append(TracePoint(trip_id=folder_trip_key, ts=int(dt.timestamp()), lat=ll[0], lon=ll[1]))
            continue

        # Format trip.json : {"id": ..., "name": ..., "all_steps": [...]}
        if isinstance(data, dict) and isinstance(data.get("all_steps") or data.get("steps"), list):
            trip_id = str(data.get("id") or folder_trip_key)
            trip_name = str(data.get("name") or folder_trip_key).strip()
            t_start = parse_timestamp(data.get("start_date") or data.get("start_time"))
            t_end = parse_timestamp(data.get("end_date") or data.get("end_time"))
            trips[trip_id] = Trip(trip_id=trip_id, name=trip_name, start_at=t_start, end_at=t_end)

            raw_steps = data.get("all_steps") or data.get("steps") or []
            for idx, st in enumerate(raw_steps):
                if not isinstance(st, dict):
                    continue
                if st.get("is_deleted"):
                    continue
                st_dt = parse_timestamp(st.get("start_time") or st.get("creation_time") or st.get("time"))
                if not st_dt:
                    continue
                st_end = parse_timestamp(st.get("end_time")) or st_dt
                ll = _extract_latlon(st)
                loc = st.get("location") if isinstance(st.get("location"), dict) else {}
                raw_name = (
                    st.get("display_name")
                    or st.get("name")
                    or loc.get("name")
                    or loc.get("detail")
                    or "Étape"
                )
                step_name = str(raw_name).strip()
                desc = str(st.get("description") or "").strip()

                # Résolution pays : coordonnées d'abord, puis champ country_code / detail
                cc: str | None = None
                cname: str | None = None
                if ll:
                    gc = geo.country_from_coords(*ll)
                    if gc:
                        cc, cname = gc.code, gc.name
                if not cc:
                    for cand in (loc.get("country_code"), st.get("country_code"), loc.get("detail")):
                        gc = geo.country_from_text(str(cand) if cand else None)
                        if gc:
                            cc, cname = gc.code, gc.name
                            break

                step_id = str(st.get("id") or f"{trip_id}_{idx}_{int(st_dt.timestamp())}")
                steps[step_id] = Step(
                    step_id=step_id,
                    trip_id=trip_id,
                    trip_name=trip_name,
                    name=step_name,
                    country_code=cc,
                    country_name=cname,
                    lat=ll[0] if ll else None,
                    lon=ll[1] if ll else None,
                    start_at=st_dt,
                    end_at=st_end,
                    description=desc,
                )

    # Compléter les dates début/fin des voyages si manquantes
    for tid, trip in trips.items():
        t_steps = [s for s in steps.values() if s.trip_id == tid]
        if t_steps:
            if not trip.start_at:
                trip.start_at = min(s.start_at for s in t_steps)
            if not trip.end_at:
                trip.end_at = max(s.end_at for s in t_steps)

    return PolarstepsTimeline(
        trips=list(trips.values()),
        steps=list(steps.values()),
        trace=trace,
    )
