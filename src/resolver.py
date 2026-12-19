"""Moteur de décision géographique avec preuves et anti-faux-positifs.

Hiérarchie de preuves :
1. GPS EXIF de la photo (confiance: high) -> pays polygones + ville GeoNames + étape Polarsteps proche.
2. Trace GPS Polarsteps <= 12h sur une VRAIE date (exif/filename) (confiance: high, sauf conflit dossier).
3. Étape Polarsteps sur une VRAIE date <= 14j (confiance: medium, sauf conflit dossier).
4. Indice explicite du dossier source (ex. "105 SINGAPOUR", "Nouvelle Zelande") (confiance: medium).
5. Sinon : "_A_verifier" (jamais de pays deviné ou forcé !).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .geo import GeoEngine, get_geo_engine
from .polarsteps import PolarstepsTimeline


@dataclass
class LocationDecision:
    country_code: str | None = None
    country_name: str | None = None
    city_name: str | None = None
    step_name: str | None = None
    trip_name: str | None = None
    source: str = "unknown"          # exif_gps | polarsteps_trace | polarsteps_step | folder_hint | conflict | unknown
    confidence: str = "low"          # high | medium | low
    lat: float | None = None
    lon: float | None = None


def sanitize_folder_segment(name: str, fallback: str = "Divers") -> str:
    """Nettoie un segment de chemin pour qu'il soit propre sur pCloud, macOS et Windows."""
    text = unicodedata.normalize("NFC", (name or "").strip())
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", text)
    text = re.sub(r"\s+", " ", text).strip(" ._-")
    return text[:80] if text else fallback


def resolve_photo_location(
    *,
    source_path: str,
    taken_at: str | None,
    taken_source: str,
    gps_lat: float | None,
    gps_lon: float | None,
    timeline: PolarstepsTimeline,
    cfg: dict[str, Any],
    geo: GeoEngine | None = None,
) -> LocationDecision:
    geo = geo or get_geo_engine()
    max_city_km = float(cfg["filters"]["max_city_distance_km"])
    min_major_pop = int(cfg["filters"]["min_major_city_pop"])
    trace_max_h = float(cfg["polarsteps"]["trace_max_hours"])
    step_max_days = int(cfg["polarsteps"]["step_max_gap_days"])

    dt = datetime.fromisoformat(taken_at) if taken_at else None
    has_reliable_date = dt is not None and taken_source in ("exif", "filename")
    folder_hint = geo.hint_from_folder_path(source_path)

    # 1. GPS EXIF : preuve matérielle la plus fiable
    if gps_lat is not None and gps_lon is not None:
        gc = geo.country_from_coords(gps_lat, gps_lon)
        cc = gc.code if gc else None
        cname = gc.name if gc else None
        city = geo.nearest_city(gps_lat, gps_lon, country_code=cc, max_km=max_city_km, min_pop=min_major_pop)
        step = timeline.nearest_step_for_coords(gps_lat, gps_lon, dt=dt if has_reliable_date else None, max_km=max_city_km)
        if cname:
            return LocationDecision(
                country_code=cc,
                country_name=cname,
                city_name=city.name if city else (step.name if step else None),
                step_name=step.name if step else None,
                trip_name=step.trip_name if step else None,
                source="exif_gps",
                confidence="high",
                lat=gps_lat,
                lon=gps_lon,
            )

    # 2. Trace GPS Polarsteps (uniquement si date fiable, JAMAIS date upload pCloud)
    if has_reliable_date and dt is not None:
        tr = timeline.nearest_trace(dt, max_hours=trace_max_h)
        if tr is not None:
            pt, _ = tr
            gc = geo.country_from_coords(pt.lat, pt.lon)
            if gc:
                # Garde-fou horloge décalée : si le dossier nomme explicitement un AUTRE pays
                if folder_hint and folder_hint[0].code != gc.code:
                    # L'appareil photo avait probablement une date décalée -> on suit l'indice dossier s'il est explicite
                    hint_country, hint_place = folder_hint
                    return LocationDecision(
                        country_code=hint_country.code,
                        country_name=hint_country.name,
                        city_name=hint_place,
                        source="folder_hint",
                        confidence="medium",
                    )
                city = geo.nearest_city(pt.lat, pt.lon, country_code=gc.code, max_km=max_city_km, min_pop=min_major_pop)
                step = timeline.nearest_step_for_coords(pt.lat, pt.lon, dt=dt, max_km=max_city_km)
                return LocationDecision(
                    country_code=gc.code,
                    country_name=gc.name,
                    city_name=city.name if city else (step.name if step else None),
                    step_name=step.name if step else None,
                    trip_name=step.trip_name if step else None,
                    source="polarsteps_trace",
                    confidence="high",
                    lat=pt.lat,
                    lon=pt.lon,
                )

    # 3. Étape Polarsteps (uniquement si date fiable dans la fenêtre d'une étape)
    if has_reliable_date and dt is not None:
        st_match = timeline.match_step_by_time(dt, max_gap_days=step_max_days)
        if st_match is not None:
            st, _ = st_match
            if st.country_name and st.country_code:
                if folder_hint and folder_hint[0].code != st.country_code:
                    hint_country, hint_place = folder_hint
                    return LocationDecision(
                        country_code=hint_country.code,
                        country_name=hint_country.name,
                        city_name=hint_place,
                        source="folder_hint",
                        confidence="medium",
                    )
                city_name = None
                if st.lat is not None and st.lon is not None:
                    city = geo.nearest_city(st.lat, st.lon, country_code=st.country_code, max_km=max_city_km, min_pop=min_major_pop)
                    if city:
                        city_name = city.name
                return LocationDecision(
                    country_code=st.country_code,
                    country_name=st.country_name,
                    city_name=city_name or st.name,
                    step_name=st.name,
                    trip_name=st.trip_name,
                    source="polarsteps_step",
                    confidence="medium",
                    lat=st.lat,
                    lon=st.lon,
                )

    # 4. Indice explicite du dossier source (ex. appareil photo sans GPS dans "/00 Photos Voyage/105 SINGAPOUR")
    if folder_hint is not None:
        hint_country, hint_place = folder_hint
        return LocationDecision(
            country_code=hint_country.code,
            country_name=hint_country.name,
            city_name=hint_place,
            source="folder_hint",
            confidence="medium",
        )

    # 5. Aucune preuve fiable -> à vérifier (jamais de pays inventé)
    return LocationDecision(source="unknown", confidence="low")


def build_album_rel_dir(
    country_name: str | None,
    city_name: str | None,
    step_name: str | None,
    taken_at: str | None,
    taken_source: str,
) -> str:
    """Construit un chemin relatif propre pour l'album photo : `<Pays>/<AAAA-MM - Lieu>`."""
    ym = taken_at[:7] if (taken_at and taken_source in ("exif", "filename") and len(taken_at) >= 7) else "Sans_date"
    if not country_name:
        return f"_A_verifier/{ym}"

    country_dir = sanitize_folder_segment(country_name, "_A_verifier")
    raw_place = city_name or step_name or "Autres"
    place_dir = sanitize_folder_segment(raw_place, "Autres")
    sub = f"{ym} - {place_dir}" if ym != "Sans_date" else place_dir
    return f"{country_dir}/{sub}"
