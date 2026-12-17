"""Localité la plus proche à partir de coordonnées GPS.

Base hors ligne : GeoNames cities500 (CC BY 4.0), filtrée sur les pays du voyage.
Le résultat inclut toujours la distance réelle en km ; aucune ville n'est
forcée si elle dépasse le seuil configuré (défaut 80 km).
"""
from __future__ import annotations

import json
import logging
import math
import unicodedata
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("cities")

_DATA_PATH = Path(__file__).resolve().parent / "assets" / "cities_voyage.json"
_cache: list[dict] | None = None

# Seuil par défaut : au-delà, on considère que la ville est trop lointaine
# pour être fiable (ex: une plage isolée, une île, une zone rurale).
DEFAULT_MAX_KM = 80.0


@dataclass
class CityResult:
    """Résultat de géocodage localité avec distance et provenance."""
    name: str               # nom normalisé pour dossier (ex: "Kyoto")
    name_display: str       # nom affiché (ex: "Kyoto (Japon)")
    country_code: str       # ISO-2
    distance_km: float      # distance haversine réelle
    lat: float
    lon: float
    source: str             # "geonames" | "polarsteps_step" | "unknown"
    within_threshold: bool  # True si distance <= seuil configuré

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "name_display": self.name_display,
            "country_code": self.country_code,
            "distance_km": round(self.distance_km, 1),
            "lat": self.lat,
            "lon": self.lon,
            "source": self.source,
            "within_threshold": self.within_threshold,
        }


def _load() -> list[dict]:
    global _cache
    if _cache is None:
        if not _DATA_PATH.exists():
            log.warning("Base villes absente (%s) : toutes les localités seront indéterminées", _DATA_PATH)
            _cache = []
        else:
            _cache = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
    return _cache


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance orthodromique en kilomètres."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _normalize(name: str) -> str:
    """Nom de dossier sûr : NFC, sans accents, sans caractères spéciaux."""
    text = unicodedata.normalize("NFC", name).strip()
    text = "".join(
        ch for ch in unicodedata.normalize("NFD", text)
        if not unicodedata.combining(ch)
    )
    # Remplacer espaces et caractères non alphanumériques par underscore
    import re
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_")
    return text[:60] or "Localite_indeterminee"


def nearest_city(lat: float, lon: float, country_code: str | None = None,
                 max_km: float = DEFAULT_MAX_KM) -> CityResult | None:
    """Trouve la ville la plus proche dans le même pays.

    Args:
        lat, lon: coordonnées GPS de la photo
        country_code: filtre ISO-2 (recommandé pour éviter les villes frontalières)
        max_km: seuil au-delà duquel la ville est considérée trop lointaine

    Returns:
        CityResult ou None si aucune ville trouvée dans le pays.
    """
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None

    cities = _load()
    best: CityResult | None = None
    best_dist = float("inf")

    for city in cities:
        if country_code and city.get("country_code") != country_code:
            continue
        dist = _haversine(lat, lon, city["lat"], city["lon"])
        if dist < best_dist:
            best_dist = dist
            best = CityResult(
                name=_normalize(city["name"]),
                name_display=f"{city['name']} ({city.get('name_fr', city['name'])})",
                country_code=city["country_code"],
                distance_km=dist,
                lat=city["lat"],
                lon=city["lon"],
                source="geonames",
                within_threshold=dist <= max_km,
            )

    return best


def nearest_major_city(lat: float, lon: float, country_code: str | None = None,
                       max_km: float = DEFAULT_MAX_KM, min_population: int = 50000) -> CityResult | None:
    """Trouve la ville principale la plus proche (population >= min_population).

    Évite les quartiers et petits villages en filtrant par population.
    Si aucune ville principale dans le seuil, retourne la plus proche sans filtre.
    """
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None

    cities = _load()
    best: CityResult | None = None
    best_dist = float("inf")
    fallback: CityResult | None = None
    fallback_dist = float("inf")

    for city in cities:
        if country_code and city.get("country_code") != country_code:
            continue
        dist = _haversine(lat, lon, city["lat"], city["lon"])
        pop = city.get("population", 0)
        
        # Ville principale (population suffisante)
        if pop >= min_population and dist < best_dist:
            best_dist = dist
            best = CityResult(
                name=_normalize(city["name"]),
                name_display=f"{city['name']} ({city.get('name_fr', city['name'])})",
                country_code=city["country_code"],
                distance_km=dist,
                lat=city["lat"],
                lon=city["lon"],
                source="geonames",
                within_threshold=dist <= max_km,
            )
        
        # Fallback : n'importe quelle localité
        if dist < fallback_dist:
            fallback_dist = dist
            fallback = CityResult(
                name=_normalize(city["name"]),
                name_display=f"{city['name']} ({city.get('name_fr', city['name'])})",
                country_code=city["country_code"],
                distance_km=dist,
                lat=city["lat"],
                lon=city["lon"],
                source="geonames",
                within_threshold=dist <= max_km,
            )

    # Préférer la ville principale si dans le seuil, sinon fallback
    if best and best.within_threshold:
        return best
    if fallback:
        return fallback
    return best


def city_from_step_name(step_name: str, country_code: str | None = None) -> CityResult | None:
    """Essaie d'extraire une ville d'un nom d'étape Polarsteps.

    Exemples : "Tokyo 3 jours" -> Tokyo, "Kyoto" -> Kyoto.
    C'est un fallback quand il n'y a pas de GPS.
    Plus strict : limites de mots pour éviter les correspondances accidentelles.
    """
    if not step_name:
        return None
    cities = _load()
    # Cherche le nom de ville dans le texte de l'étape
    step_lower = step_name.lower()
    for city in cities:
        if country_code and city.get("country_code") != country_code:
            continue
        city_name = city["name"].lower()
        # Correspondance sur limites de mots (évite "Paris" dans "Montparnasse")
        import re
        if re.search(rf"\b{re.escape(city_name)}\b", step_lower):
            return CityResult(
                name=_normalize(city["name"]),
                name_display=f"{city['name']} ({city.get('name_fr', city['name'])})",
                country_code=city["country_code"],
                distance_km=0.0,
                lat=city["lat"],
                lon=city["lon"],
                source="polarsteps_step",
                within_threshold=True,
            )
    return None


def describe() -> str:
    """Résumé de la base pour diagnostic."""
    cities = _load()
    by_country: dict[str, int] = {}
    for c in cities:
        by_country[c["country_code"]] = by_country.get(c["country_code"], 0) + 1
    lines = [f"{len(cities)} villes chargées"]
    for cc, n in sorted(by_country.items()):
        lines.append(f"  {cc}: {n}")
    return "\n".join(lines)
