"""Géocodage inverse hors ligne par polygones pays (Natural Earth).

Utilise les frontières administratives réelles, pas la ville la plus proche.
Cela évite les erreurs de l'ancien robot : ville proche mais pays différent,
notamment aux frontières maritimes et autour de l'antiméridien (180°).
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("geocoder")

# Chemin du GeoJSON embarqué
_DATA_PATH = Path(__file__).resolve().parent / "assets" / "ne_110m_admin_0_countries.geojson"

# Cache du GeoJSON chargé
_cache: dict | None = None

# Corrections manuelles pour micro-États absents de Natural Earth 110m
# (format: (lat_min, lat_max, lon_min, lon_max) -> (code_ISO, nom_français))
_MICRO_STATES = [
    # Singapour
    ((1.15, 1.47, 103.6, 104.1), ("SG", "Singapour")),
    # Hong Kong
    ((22.15, 22.58, 113.8, 114.4), ("HK", "Hong Kong")),
    # Macao
    ((22.08, 22.22, 113.52, 113.62), ("MO", "Macao")),
    # Monaco
    ((43.72, 43.75, 7.4, 7.44), ("MC", "Monaco")),
    # Vatican
    ((41.9, 41.91, 12.44, 12.46), ("VA", "Vatican")),
    # Saint-Marin
    ((43.88, 43.95, 12.4, 12.5), ("SM", "Saint-Marin")),
    # Liechtenstein
    ((47.05, 47.28, 9.47, 9.65), ("LI", "Liechtenstein")),
    # Malte
    ((35.8, 36.1, 14.15, 14.57), ("MT", "Malte")),
]

# Corrections pour zones manquantes dans Natural Earth 110m (basse résolution)
# Fidji : Taveuni (est) n'est pas couvert correctement
_ZONE_CORRECTIONS = [
    # Fidji - Taveuni et îles orientales (lon >= 179.3, lat entre -17.1 et -16.0)
    ((-17.1, -16.0, 179.3, 180.0), ("FJ", "Fidji")),
    # Wallis-et-Futuna (absent de NE 110m)
    ((-14.5, -13.2, -178.2, -176.0), ("WF", "Wallis-et-Futuna")),
]

def _load() -> dict:
    global _cache
    if _cache is None:
        _cache = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
    return _cache


def _point_in_ring(lon: float, lat: float, ring: list[list[float]]) -> bool:
    """Ray-casting algorithm for point-in-polygon test."""
    n = len(ring)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _point_in_multipolygon(lon: float, lat: float, coords: list) -> bool:
    """Test if point is in a MultiPolygon (list of polygons)."""
    for polygon in coords:
        # polygon[0] is the outer ring
        if _point_in_ring(lon, lat, polygon[0]):
            # Check holes (polygon[1:] are inner rings)
            in_hole = any(_point_in_ring(lon, lat, hole) for hole in polygon[1:])
            if not in_hole:
                return True
    return False


@dataclass
class GeoResult:
    country_code: str  # ISO 3166-1 alpha-2 (uppercase)
    country_name: str  # Name in French
    source: str  # "polygon" | "micro_state" | "ocean" | "unknown"


def country_from_coords(lat: float, lon: float) -> GeoResult | None:
    """Return country for a GPS coordinate, or None if ocean/unknown.

    Handles the antimeridian: longitudes in [-180, -179.5] are equivalent to
    [180.5, 180] in the eastern hemisphere. The GeoJSON stores polygons with
    lon in [-180, 180], so we test the point as-is first, then with lon+360
    for points just west of the antimeridian.
    """
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None

    # 1. Corrections manuelles pour micro-États (avant les polygones)
    for (lat_min, lat_max, lon_min, lon_max), (code, name) in _MICRO_STATES:
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            return GeoResult(country_code=code, country_name=name, source="micro_state")

    # 2. Corrections pour zones manquantes (avant les polygones)
    for (lat_min, lat_max, lon_min, lon_max), (code, name) in _ZONE_CORRECTIONS:
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            return GeoResult(country_code=code, country_name=name, source="zone_correction")

    data = _load()
    for feature in data["features"]:
        props = feature["properties"]
        geom = feature["geometry"]
        if geom is None:
            continue
        gtype = geom["type"]
        coords = geom["coordinates"]

        # Test original longitude
        if gtype == "Polygon":
            hit = _point_in_ring(lon, lat, coords[0])
            if hit:
                holes = any(_point_in_ring(lon, lat, h) for h in coords[1:])
                hit = not holes
        elif gtype == "MultiPolygon":
            hit = _point_in_multipolygon(lon, lat, coords)
        else:
            hit = False

        # Test antimeridian-shifted longitude for points in [-180, -179.5]
        if not hit and -180 <= lon < -179.5:
            shifted_lon = lon + 360.0
            if gtype == "Polygon":
                hit = _point_in_ring(shifted_lon, lat, coords[0])
                if hit:
                    holes = any(_point_in_ring(shifted_lon, lat, h) for h in coords[1:])
                    hit = not holes
            elif gtype == "MultiPolygon":
                hit = _point_in_multipolygon(shifted_lon, lat, coords)

        if hit:
            code = props.get("ISO_A2_EH") or props.get("ISO_A2") or ""
            if code in ("-99", "-1", ""):
                code = props.get("WB_A2") or props.get("GU_A3") or ""
            name = props.get("NAME_FR") or props.get("NAME") or code
            return GeoResult(country_code=code.upper(), country_name=name, source="polygon")
    return None
