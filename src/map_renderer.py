"""Rendu de carte HD Satellite Pur (Esri World Imagery, zéro texte parasite) + vraie trace & étapes Polarsteps.

Points clés :
- Fond Satellite Pur HD : aucune étiquette anglaise brouillonne, rendu luxueux sur fond sombre.
- Utilise en priorité les VRAIES étapes Polarsteps du pays (`db.get_steps()`) et la VRAIE trace GPS (`db.get_trace()`).
- Les longs sauts (ex. vols intérieurs > 220 km) sont tracés en pointillés fins au lieu d'un gros trait rigide.
- Pastilles numérotées propres (1, 2, 3...) avec anti-chevauchement -> noms complets alignés à droite.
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
ESRI_SATELLITE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ESRI_OCEAN_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}"
ESRI_LABELS_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"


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
    polarsteps_steps: list[dict[str, Any]] | None = None,
    max_stops: int = 16,
    merge_km: float = 25.0,
) -> list[dict[str, Any]]:
    """Construit la liste chronologique des étapes numérotées (vraies étapes Polarsteps en priorité)."""
    raw_stops: list[dict[str, Any]] = []

    # 1. Priorité absolue : vos vraies étapes Polarsteps de ce pays
    if polarsteps_steps:
        for st in sorted(polarsteps_steps, key=lambda x: x.get("start_at") or "9999"):
            lat, lon = st.get("lat"), st.get("lon")
            name = (st.get("name") or "").strip()
            if lat is None or lon is None or not name:
                continue
            la, lo = float(lat), float(lon)
            d_str = (st.get("start_at") or "")[:10]
            if raw_stops:
                prev = raw_stops[-1]
                if prev["name"].casefold() == name.casefold() or haversine_km(prev["lat"], prev["lon"], la, lo) < merge_km:
                    prev["count"] += 1
                    if d_str and (not prev["end_date"] or d_str > prev["end_date"]):
                        prev["end_date"] = d_str
                    continue
            if any(s["name"].casefold() == name.casefold() for s in raw_stops):
                continue
            raw_stops.append({
                "name": name,
                "lat": la,
                "lon": lo,
                "lon_u": _unwrap_lon(lo),
                "start_date": d_str,
                "end_date": d_str,
                "count": 1,
            })

    # 2. Repli sur les photos sélectionnées si aucune étape Polarsteps n'existe pour ce pays
    if not raw_stops:
        for r in selected_rows:
            lat = r.get("gps_lat") if r.get("gps_lat") is not None else r.get("loc_lat")
            lon = r.get("gps_lon") if r.get("gps_lon") is not None else r.get("loc_lon")
            if lat is None or lon is None:
                continue
            name = (r.get("step_name") or r.get("city_name") or "").strip()
            if not name or name == "Autres":
                continue
            date_s = (r.get("taken_at") or "")[:10] if r.get("taken_source") in ("exif", "filename") else ""
            la, lo = float(lat), float(lon)
            if raw_stops:
                prev = raw_stops[-1]
                if prev["name"].casefold() == name.casefold() or haversine_km(prev["lat"], prev["lon"], la, lo) < merge_km:
                    prev["count"] += 1
                    if date_s and (not prev["end_date"] or date_s > prev["end_date"]):
                        prev["end_date"] = date_s
                    continue
            if any(s["name"].casefold() == name.casefold() for s in raw_stops):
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

    # Si trop d'étapes (> max_stops), échantillonner régulièrement pour garder le début, la fin et les grandes étapes
    if len(raw_stops) > max_stops:
        keep_indices = {0, len(raw_stops) - 1}
        step = (len(raw_stops) - 1) / (max_stops - 1)
        for i in range(1, max_stops - 1):
            keep_indices.add(int(round(i * step)))
        raw_stops = [raw_stops[i] for i in sorted(keep_indices)]

    for idx, s in enumerate(raw_stops, start=1):
        s["num"] = idx
    return raw_stops


def _fetch_tile(session: requests.Session, z: int, tx: int, ty: int) -> Image.Image | None:
    n = 1 << z
    if ty < 0 or ty >= n:
        return None
    tx_mod = tx % n
    for tmpl in (ESRI_SATELLITE_URL, ESRI_OCEAN_URL):
        try:
            resp = session.get(tmpl.format(z=z, x=tx_mod, y=ty), timeout=15)
            if resp.status_code == 200 and resp.content:
                return Image.open(io.BytesIO(resp.content)).convert("RGB")
        except Exception:
            continue
    return None


def _fetch_label_tile(session: requests.Session, z: int, tx: int, ty: int) -> Image.Image | None:
    """Télécharge la couche transparente des noms de lieux/îles (CartoDB dark_only_labels) pour lisibilité pro."""
    n = 1 << z
    if ty < 0 or ty >= n:
        return None
    tx_mod = tx % n
    try:
        resp = session.get(ESRI_LABELS_URL.format(z=z, x=tx_mod, y=ty), timeout=10)
        if resp.status_code == 200 and resp.content:
            im = Image.open(io.BytesIO(resp.content)).convert("RGBA")
            if im.size != (TILE_SIZE, TILE_SIZE):
                im = im.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.LANCZOS)
            return im
    except Exception:
        return None
    return None


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    fill: tuple[int, int, int, int],
    width: int = 2,
    dash: float = 8.0,
    gap: float = 6.0,
) -> None:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line(
            [(p1[0] + ux * pos, p1[1] + uy * pos), (p1[0] + ux * end, p1[1] + uy * end)],
            fill=fill,
            width=width,
        )
        pos += dash + gap


def render_country_map_hd(
    selected_rows: list[dict[str, Any]],
    output_png: Path,
    polarsteps_steps: list[dict[str, Any]] | None = None,
    polarsteps_trace: list[tuple[float, float]] | None = None,
    country_code: str | None = None,
    country_name: str | None = None,
    width: int = 1280,
    height: int = 920,
    offline_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Génère une carte Satellite HD (Esri World Imagery + labels géographiques discrets) filtrée STRICTEMENT sur le pays."""
    # 1. Filtrer STRICTEMENT les étapes Polarsteps sur le pays demandé !
    filtered_steps: list[dict[str, Any]] | None = None
    if polarsteps_steps:
        cc_up = (country_code or "").strip().upper()
        cn_low = (country_name or "").strip().casefold()
        if cc_up or cn_low:
            filtered_steps = [
                st for st in polarsteps_steps
                if (cc_up and (st.get("country_code") or "").strip().upper() == cc_up)
                or (cn_low and (st.get("country_name") or "").strip().casefold() == cn_low)
            ]
        else:
            filtered_steps = list(polarsteps_steps)

    stops = extract_numbered_stops(selected_rows, polarsteps_steps=filtered_steps)

    # 2. Bounding box du pays (uniquement à partir des étapes/photos du pays !)
    photo_pts: list[tuple[float, float]] = []
    for r in selected_rows:
        lat = r.get("gps_lat") if r.get("gps_lat") is not None else r.get("loc_lat")
        lon = r.get("gps_lon") if r.get("gps_lon") is not None else r.get("loc_lon")
        if lat is not None and lon is not None:
            photo_pts.append((float(lat), _unwrap_lon(float(lon))))

    bbox_pts = [(s["lat"], s["lon_u"]) for s in stops] or photo_pts
    if not bbox_pts:
        img = Image.new("RGB", (width, height), (14, 22, 34))
        img.save(output_png, format="PNG")
        return stops

    min_lat = min(p[0] for p in bbox_pts)
    max_lat = max(p[0] for p in bbox_pts)
    min_lon = min(p[1] for p in bbox_pts)
    max_lon = max(p[1] for p in bbox_pts)

    # 3. Filtrer la trace GPS Polarsteps STRICTEMENT dans la zone géographique du pays (+ marge 1.2°)
    trace_pts: list[tuple[float, float]] = []
    if polarsteps_trace:
        pad = 1.2
        for la, lo in polarsteps_trace:
            fla, flo = float(la), _unwrap_lon(float(lo))
            if (min_lat - pad) <= fla <= (max_lat + pad) and (min_lon - pad) <= flo <= (max_lon + pad):
                trace_pts.append((fla, flo))
    if len(trace_pts) < 2:
        trace_pts = [(s["lat"], s["lon_u"]) for s in stops]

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

    canvas_img = Image.new("RGB", (width, height), (13, 25, 38))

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

            # Contraste cinéma doux + couche transparente des noms de lieux/îles
            canvas_img = ImageEnhance.Contrast(canvas_img).enhance(1.12)
            canvas_img = ImageEnhance.Brightness(canvas_img).enhance(0.90)
            canvas_rgba = canvas_img.convert("RGBA")
            with ThreadPoolExecutor(max_workers=8) as pool:
                lfuts = {pool.submit(_fetch_label_tile, session, chosen_zoom, tx, ty): (tx, ty) for tx, ty in coords_list}
                for fut in as_completed(lfuts):
                    tx, ty = lfuts[fut]
                    ltile = fut.result()
                    if ltile is not None:
                        px = int(round(tx * TILE_SIZE - left_px))
                        py = int(round(ty * TILE_SIZE - top_px))
                        canvas_rgba.alpha_composite(ltile, (px, py))
            canvas_img = canvas_rgba.convert("RGB")

    draw = ImageDraw.Draw(canvas_img, "RGBA")

    def to_img_xy(lat: float, lon_u: float) -> tuple[float, float]:
        wx, wy = _latlon_to_world_px(lat, lon_u, chosen_zoom)
        return wx - left_px, wy - top_px

    # 1. Tracé réel fluide (trait continu doré sur terre/mer courte, pointillés fins sur longs trajets aériens > 220 km)
    if len(trace_pts) >= 2:
        for i in range(len(trace_pts) - 1):
            la1, lo1 = trace_pts[i]
            la2, lo2 = trace_pts[i + 1]
            p1 = to_img_xy(la1, lo1)
            p2 = to_img_xy(la2, lo2)
            # Éviter de dessiner un segment hors-carte absurde
            if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 1.5:
                continue
            km = haversine_km(la1, lo1 - (360.0 if lo1 > 180 else 0.0), la2, lo2 - (360.0 if lo2 > 180 else 0.0))
            if km > 220.0:
                _draw_dashed_line(draw, p1, p2, fill=(251, 191, 36, 175), width=2)
            else:
                draw.line([p1, p2], fill=(10, 14, 22, 185), width=6)
                draw.line([p1, p2], fill=(251, 191, 36, 245), width=3)

    # 2. Pastilles numérotées propres (1, 2, 3...) avec anti-chevauchement strict
    font = _load_bold_font(17)
    placed: list[tuple[float, float]] = []
    radius = 15

    for s in stops:
        px, py = to_img_xy(s["lat"], s["lon_u"])
        orig_x, orig_y = px, py
        for step_i in range(1, 24):
            if all(math.hypot(px - ox, py - oy) >= radius * 2.15 for ox, oy in placed):
                break
            ang = step_i * 0.85
            dist = 16 + step_i * 3.8
            px = orig_x + math.cos(ang) * dist
            py = orig_y + math.sin(ang) * dist

        px = max(radius + 8, min(width - radius - 8, px))
        py = max(radius + 8, min(height - radius - 8, py))
        placed.append((px, py))

        if math.hypot(px - orig_x, py - orig_y) > 9:
            draw.line([(orig_x, orig_y), (px, py)], fill=(255, 255, 255, 215), width=2)
            draw.ellipse((orig_x - 3.5, orig_y - 3.5, orig_x + 3.5, orig_y + 3.5), fill=(251, 191, 36, 255))

        draw.ellipse((px - radius - 2.5, py - radius - 2.5, px + radius + 2.5, py + radius + 2.5), fill=(8, 12, 20, 215))
        draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=(229, 169, 60, 255), outline=(255, 255, 255, 255), width=2)

        label = str(s["num"])
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((px - tw / 2.0, py - th / 2.0 - 2), label, fill=(12, 16, 23, 255), font=font)

    canvas_img.save(output_png, format="PNG", optimize=True)
    return stops
