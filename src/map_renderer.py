"""Rendu de carte HD (tuiles Esri NatGeo / Street Map) avec tracé doré et pastilles numérotées propres.

Garantit une lisibilité parfaite :
- Vraies tuiles cartographiques HD (zéro clé API).
- Gestion propre de l'antiméridien (Fidji).
- Pastilles numérotées (1, 2, 3...) avec anti-chevauchement : aucun texte illisible superposé sur la carte.
- Renvoie la liste exacte des étapes numérotées pour la légende alignée à côté de la carte.
"""

from __future__ import annotations

import io
import logging
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from .geo import haversine_km

log = logging.getLogger("map_renderer")

TILE_SIZE = 256
ESRI_NATGEO_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/NatGeo_World_Map/MapServer/tile/{z}/{y}/{x}"
ESRI_STREET_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}"


def _latlon_to_world_px(lat: float, lon_unwrapped: float, zoom: int) -> tuple[float, float]:
    lat_c = max(-85.0511, min(85.0511, lat))
    n = 2.0 ** zoom
    x = (lon_unwrapped + 180.0) / 360.0 * n * TILE_SIZE
    lat_rad = math.radians(lat_c)
    y = (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n * TILE_SIZE
    return x, y


def _unwrap_lon(lon: float) -> float:
    return lon + 360.0 if lon < -150.0 else lon


def extract_numbered_stops(
    selected_rows: list[dict[str, Any]],
    max_stops: int = 16,
    merge_km: float = 35.0,
) -> list[dict[str, Any]]:
    """Regroupe les points chronologiques du pays en étapes numérotées propres (1..N)."""
    raw_stops: list[dict[str, Any]] = []
    for r in selected_rows:
        lat = r.get("gps_lat") if r.get("gps_lat") is not None else r.get("loc_lat")
        lon = r.get("gps_lon") if r.get("gps_lon") is not None else r.get("loc_lon")
        if lat is None or lon is None:
            continue
        name = (r.get("city_name") or r.get("step_name") or "").strip()
        if not name or name == "Autres":
            continue
        date_s = (r.get("taken_at") or "")[:10] if r.get("taken_source") in ("exif", "filename") else ""
        la, lo = float(lat), float(lon)

        # Fusionner si même nom déjà dans la liste ou très proche de l'étape précédente
        if raw_stops:
            prev = raw_stops[-1]
            if prev["name"].casefold() == name.casefold() or haversine_km(prev["lat"], prev["lon"], la, lo) < merge_km:
                prev["count"] += 1
                if date_s and (not prev["end_date"] or date_s > prev["end_date"]):
                    prev["end_date"] = date_s
                continue

        # Éviter de re-créer un point identique si on repasse au même lieu
        existing = next((s for s in raw_stops if s["name"].casefold() == name.casefold()), None)
        if existing is not None:
            existing["count"] += 1
            continue

        raw_stops.append({
            "name": name,
            "lat": la,
            "lon": lo,
            "lon_u": _unwrap_lon(lo),
            "start_date": date_s,
            "end_date": date_s,
            "count": 1,
        })

    # Si trop d'étapes, garder les plus importantes tout en préservant l'ordre chronologique
    if len(raw_stops) > max_stops:
        top_names = {s["name"] for s in sorted(raw_stops, key=lambda x: -x["count"])[:max_stops]}
        raw_stops = [s for s in raw_stops if s["name"] in top_names]

    for idx, s in enumerate(raw_stops, start=1):
        s["num"] = idx
    return raw_stops


def _fetch_tile(session: requests.Session, z: int, tx: int, ty: int) -> Image.Image | None:
    n = 1 << z
    if ty < 0 or ty >= n:
        return None
    tx_mod = tx % n
    for tmpl in (ESRI_NATGEO_URL, ESRI_STREET_URL):
        try:
            resp = session.get(tmpl.format(z=z, x=tx_mod, y=ty), timeout=15)
            if resp.status_code == 200 and resp.content:
                return Image.open(io.BytesIO(resp.content)).convert("RGB")
        except Exception:
            continue
    return None


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_country_map_hd(
    selected_rows: list[dict[str, Any]],
    output_png: Path,
    width: int = 1280,
    height: int = 920,
    offline_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Génère une carte HD PNG propre avec tracé doré + pastilles numérotées et renvoie les étapes."""
    stops = extract_numbered_stops(selected_rows)

    # Tous les points GPS chronologiques pour le tracé fin
    trace_pts: list[tuple[float, float]] = []
    for r in selected_rows:
        lat = r.get("gps_lat") if r.get("gps_lat") is not None else r.get("loc_lat")
        lon = r.get("gps_lon") if r.get("gps_lon") is not None else r.get("loc_lon")
        if lat is not None and lon is not None:
            trace_pts.append((float(lat), _unwrap_lon(float(lon))))

    all_pts = trace_pts or [(s["lat"], s["lon_u"]) for s in stops]
    if not all_pts:
        # Fond sobre si aucune coordonnée
        img = Image.new("RGB", (width, height), (19, 25, 34))
        img.save(output_png, format="PNG")
        return stops

    min_lat = min(p[0] for p in all_pts)
    max_lat = max(p[0] for p in all_pts)
    min_lon = min(p[1] for p in all_pts)
    max_lon = max(p[1] for p in all_pts)

    # Choisir le meilleur zoom (4..11) pour que le parcours occupe ~72 % de l'image
    chosen_zoom = 5
    for z in range(11, 2, -1):
        x1, y1 = _latlon_to_world_px(max_lat, min_lon, z)
        x2, y2 = _latlon_to_world_px(min_lat, max_lon, z)
        if abs(x2 - x1) <= width * 0.72 and abs(y2 - y1) <= height * 0.72:
            chosen_zoom = z
            break

    cx_lat = (min_lat + max_lat) / 2.0
    cx_lon = (min_lon + max_lon) / 2.0
    center_x, center_y = _latlon_to_world_px(cx_lat, cx_lon, chosen_zoom)
    left_px = center_x - width / 2.0
    top_px = center_y - height / 2.0

    canvas_img = Image.new("RGB", (width, height), (22, 31, 45))

    if not offline_fallback:
        tx_min = int(math.floor(left_px / TILE_SIZE))
        tx_max = int(math.floor((left_px + width) / TILE_SIZE))
        ty_min = int(math.floor(top_px / TILE_SIZE))
        ty_max = int(math.floor((top_px + height) / TILE_SIZE))

        session = requests.Session()
        session.headers.update({"User-Agent": "TravelBookBuilder/3.0"})
        coords_list = [(tx, ty) for tx in range(tx_min, tx_max + 1) for ty in range(ty_min, ty_max + 1)]
        if len(coords_list) <= 64:
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = {pool.submit(_fetch_tile, session, chosen_zoom, tx, ty): (tx, ty) for tx, ty in coords_list}
                for fut in as_completed(futs):
                    tx, ty = futs[fut]
                    tile = fut.result()
                    if tile is not None:
                        px = int(round(tx * TILE_SIZE - left_px))
                        py = int(round(ty * TILE_SIZE - top_px))
                        canvas_img.paste(tile, (px, py))

            # Légère touche éditoriale (contraste + légère désaturation pour faire ressortir le tracé doré)
            canvas_img = ImageEnhance.Contrast(canvas_img).enhance(1.06)
            canvas_img = ImageEnhance.Brightness(canvas_img).enhance(0.92)

    draw = ImageDraw.Draw(canvas_img, "RGBA")

    def to_img_xy(lat: float, lon_u: float) -> tuple[float, float]:
        wx, wy = _latlon_to_world_px(lat, lon_u, chosen_zoom)
        return wx - left_px, wy - top_px

    # 1. Tracé GPS doré avec halo sombre (lisible sur océan ET sur terre)
    route_xy = [to_img_xy(la, lo) for la, lo in ([(s["lat"], s["lon_u"]) for s in stops] if len(stops) >= 2 else trace_pts)]
    if len(route_xy) >= 2:
        draw.line(route_xy, fill=(12, 16, 23, 180), width=7, joint="curve")
        draw.line(route_xy, fill=(245, 166, 35, 240), width=4, joint="curve")

    # 2. Pastilles numérotées propres (anti-chevauchement)
    font = _load_bold_font(17)
    placed: list[tuple[float, float]] = []
    radius = 15

    for s in stops:
        px, py = to_img_xy(s["lat"], s["lon_u"])
        # Décalage léger en spirale si une autre pastille est trop proche (< 30 px)
        orig_x, orig_y = px, py
        for step_i in range(1, 18):
            if all(math.hypot(px - ox, py - oy) >= radius * 2.05 for ox, oy in placed):
                break
            ang = step_i * 0.9
            dist = 14 + step_i * 3.5
            px = orig_x + math.cos(ang) * dist
            py = orig_y + math.sin(ang) * dist

        px = max(radius + 6, min(width - radius - 6, px))
        py = max(radius + 6, min(height - radius - 6, py))
        placed.append((px, py))

        # Petit trait de rappel si la pastille a été décalée
        if math.hypot(px - orig_x, py - orig_y) > 8:
            draw.line([(orig_x, orig_y), (px, py)], fill=(255, 255, 255, 210), width=2)
            draw.ellipse((orig_x - 3, orig_y - 3, orig_x + 3, orig_y + 3), fill=(245, 166, 35, 255))

        # Halo sombre + cercle or + bordure blanche + chiffre centré
        draw.ellipse((px - radius - 2, py - radius - 2, px + radius + 2, py + radius + 2), fill=(12, 16, 23, 200))
        draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=(217, 140, 26, 255), outline=(255, 255, 255, 255), width=2)

        label = str(s["num"])
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((px - tw / 2.0, py - th / 2.0 - 2), label, fill=(255, 255, 255, 255), font=font)

    canvas_img.save(output_png, format="PNG", optimize=True)
    return stops
