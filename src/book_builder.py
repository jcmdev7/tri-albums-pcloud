"""Générateur de Livres Photo Pro par pays (PDF mis en page + dossier Best-of prêt à imprimer sur pCloud).

Pour chaque pays :
1. Sélection éditoriale « Best-of » (jusqu'à N photos, défaut 180) :
   - Répartition équilibrée sur tous les chapitres (villes/étapes dans l'ordre chronologique).
   - Diversité visuelle anti-répétition (distance de Hamming pHash >= 14 entre photos d'un même chapitre).
   - Privilégie la netteté, la bonne exposition et la résolution.
2. Dossier prêt à imprimer sur pCloud (`/_Tri_Polarsteps_Bot/Livres_Photo_Pro/<Pays>/Photos_BestOf/`) :
   - Copies côté serveur pCloud en qualité 100 % originale, numérotées chronologiquement (`001_2023-04-12_Kyoto.jpg`).
3. Livre Photo PDF A4 Paysage (`/_Tri_Polarsteps_Bot/Livres_Photo_Pro/<Pays>/<Pays>_Livre_Photo.pdf`) :
   - Couverture pleine page avec la plus belle photo paysage du pays.
   - Page Itinéraire & Carte vectorielle du pays (contour Natural Earth + trace GPS Polarsteps + étapes).
   - Chapitres chronologiques avec mises en page variées (Hero pleine page, Triptyque, Diptyque, Grille 2x2)
     respectant l'orientation portrait/paysage sans jamais rogner les photos.
   - Page finale de clôture (statistiques du voyage).
"""

from __future__ import annotations

import io
import logging
import math
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import imagehash
import requests
from PIL import Image, ImageOps
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as pdf_canvas

from .db import StateDB
from .geo import GeoEngine, get_geo_engine, haversine_km, normalize_text
from .pcloud import PCloudClient, PCloudError
from .resolver import sanitize_folder_segment

log = logging.getLogger("book_builder")

BOOKS_ROOT = "/_Tri_Polarsteps_Bot/Livres_Photo_Pro"
PAGE_W, PAGE_H = landscape(A4)  # 297 x 210 mm

# Palette éditoriale sobre et haut de gamme
COL_PAPER = colors.HexColor("#FAF9F6")
COL_INK = colors.HexColor("#1E293B")
COL_MUTED = colors.HexColor("#64748B")
COL_ACCENT = colors.HexColor("#B45309")     # Or / ambre voyage
COL_LINE = colors.HexColor("#E2E8F0")
COL_OCEAN = colors.HexColor("#EFF6FF")
COL_LAND = colors.HexColor("#E2E8F0")
COL_LAND_STROKE = colors.HexColor("#94A3B8")
COL_ROUTE = colors.HexColor("#D97706")

MONTHS_FR = {
    "01": "Janvier", "02": "Février", "03": "Mars", "04": "Avril",
    "05": "Mai", "06": "Juin", "07": "Juillet", "08": "Août",
    "09": "Septembre", "10": "Octobre", "11": "Novembre", "12": "Décembre",
}


def _format_date_fr(iso_str: str | None) -> str:
    if not iso_str or len(iso_str) < 10:
        return ""
    y, m, d = iso_str[:4], iso_str[5:7], iso_str[8:10]
    if m in MONTHS_FR:
        return f"{int(d)} {MONTHS_FR[m]} {y}"
    return iso_str[:10]


def _format_period_fr(dates: list[str]) -> str:
    valid = sorted(d[:10] for d in dates if d and len(d) >= 10)
    if not valid:
        return ""
    d1, d2 = valid[0], valid[-1]
    if d1[:7] == d2[:7]:
        return f"{MONTHS_FR.get(d1[5:7], d1[5:7])} {d1[:4]}"
    if d1[:4] == d2[:4]:
        return f"{MONTHS_FR.get(d1[5:7], d1[5:7])} – {MONTHS_FR.get(d2[5:7], d2[5:7])} {d1[:4]}"
    return f"{MONTHS_FR.get(d1[5:7], d1[5:7])} {d1[:4]} – {MONTHS_FR.get(d2[5:7], d2[5:7])} {d2[:4]}"


def _is_landscape(row: dict[str, Any]) -> bool:
    w = row.get("width") or 0
    h = row.get("height") or 0
    return w >= h


def _chapter_label(row: dict[str, Any]) -> str:
    place = row.get("city_name") or row.get("step_name") or "Découvertes"
    ym = (row.get("taken_at") or "")[:7] if row.get("taken_source") in ("exif", "filename") else ""
    return f"{ym} · {place}" if ym else str(place)


def select_best_photos_for_country(
    country_rows: list[dict[str, Any]],
    target_count: int = 180,
    min_phash_distance: int = 14,
) -> list[dict[str, Any]]:
    """Sélection éditoriale diversifiée et chronologique pour un pays donné."""
    eligible = [r for r in country_rows if r.get("kept") == 1 and r.get("dest_fileid")]
    if len(eligible) <= target_count:
        return sorted(eligible, key=lambda r: (r.get("taken_at") or "9999", int(r["fileid"])))

    # Regroupement par chapitre chronologique (mois + ville/étape)
    by_chapter: dict[str, list[dict[str, Any]]] = {}
    for r in eligible:
        by_chapter.setdefault(_chapter_label(r), []).append(r)

    # Allocation proportionnelle adoucie (racine carrée) pour que chaque étape soit bien représentée
    weights = {ch: math.sqrt(len(items)) for ch, items in by_chapter.items()}
    total_w = sum(weights.values()) or 1.0
    quotas: dict[str, int] = {}
    for ch, items in by_chapter.items():
        q = max(2, int(round(target_count * weights[ch] / total_w)))
        quotas[ch] = min(len(items), q)

    # Ajustement exact pour tendre vers target_count
    while sum(quotas.values()) > target_count:
        biggest = max(quotas, key=lambda c: quotas[c])
        if quotas[biggest] <= 2:
            break
        quotas[biggest] -= 1
    while sum(quotas.values()) < target_count:
        growable = [c for c, items in by_chapter.items() if quotas[c] < len(items)]
        if not growable:
            break
        best_c = max(growable, key=lambda c: (len(by_chapter[c]) - quotas[c]))
        quotas[best_c] += 1

    selected: list[dict[str, Any]] = []
    for ch, items in by_chapter.items():
        quota = quotas[ch]
        ranked = sorted(
            items,
            key=lambda r: (
                float(r.get("quality_score") or 0.0),
                float(r.get("megapixels") or 0.0),
                -int(r["fileid"]),
            ),
            reverse=True,
        )

        # Passe 1 : diversité stricte (pHash >= min_phash_distance) + étalement sur les journées
        chosen_ch: list[dict[str, Any]] = []
        chosen_hashes: list[Any] = []
        chosen_ids: set[int] = set()
        day_counts: Counter[str] = Counter()
        unique_days = max(1, len({(r.get("taken_at") or "")[:10] for r in items}))
        soft_day_cap = max(3, int(math.ceil(quota / unique_days * 1.6)))

        for pass_dist, enforce_day_cap in ((min_phash_distance, True), (min_phash_distance // 2, False), (0, False)):
            for r in ranked:
                if len(chosen_ch) >= quota:
                    break
                fid = int(r["fileid"])
                if fid in chosen_ids:
                    continue
                day = (r.get("taken_at") or "")[:10]
                if enforce_day_cap and day and day_counts[day] >= soft_day_cap:
                    continue
                ph = None
                if r.get("phash"):
                    try:
                        ph = imagehash.hex_to_hash(r["phash"])
                    except Exception:
                        ph = None
                if pass_dist > 0 and ph is not None:
                    if any((ph - prev) < pass_dist for prev in chosen_hashes):
                        continue
                chosen_ch.append(r)
                chosen_ids.add(fid)
                if ph is not None:
                    chosen_hashes.append(ph)
                if day:
                    day_counts[day] += 1

        selected.extend(chosen_ch)

    # Tri chronologique final pour la lecture du livre
    selected.sort(key=lambda r: (r.get("taken_at") or "9999", r.get("city_name") or "", int(r["fileid"])))
    return selected[:target_count]


def _download_book_images(
    rows: list[dict[str, Any]],
    pcloud_host: str,
    publink_code: str,
    out_dir: Path,
    max_workers: int = 8,
) -> dict[int, Path]:
    """Télécharge en parallèle des versions optimisées (1600x1024) pour le PDF."""
    session = requests.Session()
    base = pcloud_host.rstrip("/")

    def _fetch(r: dict[str, Any]) -> tuple[int, Path | None]:
        fid = int(r["fileid"])
        dest_id = int(r["dest_fileid"])
        target = out_dir / f"{fid}.jpg"
        url = f"{base}/getpubthumb"
        params = {"code": publink_code, "fileid": dest_id, "size": "1600x1024", "crop": 0}
        try:
            resp = session.get(url, params=params, timeout=45)
            if resp.status_code == 200 and resp.content and resp.content[:2] == b"\xff\xd8":
                target.write_bytes(resp.content)
                return fid, target
        except Exception:
            pass
        return fid, None

    result: dict[int, Path] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch, r) for r in rows if r.get("dest_fileid")]
        for fut in as_completed(futs):
            fid, path = fut.result()
            if path is not None:
                result[fid] = path
    return result


# ------------------------------------------------------------------ Dessin PDF (ReportLab)

def _draw_image_fit(
    c: pdf_canvas.Canvas,
    img_path: Path,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
    caption: str = "",
    border: bool = True,
) -> None:
    """Dessine une image centrée dans sa boîte SANS JAMAIS LA ROGNER ni la déformer."""
    try:
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im)
            iw, ih = im.size
    except Exception:
        return
    if iw <= 0 or ih <= 0:
        return

    cap_h = 4.5 * mm if caption else 0.0
    avail_h = max(10.0, box_h - cap_h)
    scale = min(box_w / iw, avail_h / ih)
    draw_w = iw * scale
    draw_h = ih * scale
    dx = box_x + (box_w - draw_w) / 2.0
    dy = box_y + cap_h + (avail_h - draw_h) / 2.0

    # Ombre légère + cadre fin
    if border:
        c.saveState()
        c.setFillColor(colors.HexColor("#E2E8F0"))
        c.rect(dx + 1.2, dy - 1.2, draw_w, draw_h, stroke=0, fill=1)
        c.restoreState()

    c.drawImage(ImageReader(str(img_path)), dx, dy, width=draw_w, height=draw_h, preserveAspectRatio=True, mask="auto")

    if border:
        c.saveState()
        c.setStrokeColor(colors.HexColor("#CBD5E1"))
        c.setLineWidth(0.4)
        c.rect(dx, dy, draw_w, draw_h, stroke=1, fill=0)
        c.restoreState()

    if caption:
        c.saveState()
        c.setFillColor(COL_MUTED)
        c.setFont("Helvetica", 7.2)
        c.drawCentredString(dx + draw_w / 2.0, dy - 3.6 * mm, caption[:75])
        c.restoreState()


def _draw_cover_page(
    c: pdf_canvas.Canvas,
    country_name: str,
    period_str: str,
    cover_img_path: Path | None,
    photo_count: int,
    chapter_count: int,
) -> None:
    c.setFillColor(colors.HexColor("#0F172A"))
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    if cover_img_path and cover_img_path.exists():
        try:
            with Image.open(cover_img_path) as im:
                im = ImageOps.exif_transpose(im)
                iw, ih = im.size
            # Remplissage élégant en cover (centré)
            scale = max(PAGE_W / iw, PAGE_H / ih)
            dw, dh = iw * scale, ih * scale
            dx, dy = (PAGE_W - dw) / 2.0, (PAGE_H - dh) / 2.0
            c.drawImage(ImageReader(str(cover_img_path)), dx, dy, width=dw, height=dh)
        except Exception:
            pass

    # Bandeau sombre semi-opaque en bas pour une lisibilité typographique parfaite
    c.saveState()
    c.setFillColor(colors.Color(0.05, 0.09, 0.16, alpha=0.78))
    c.rect(0, 0, PAGE_W, 56 * mm, stroke=0, fill=1)
    c.setStrokeColor(COL_ACCENT)
    c.setLineWidth(1.5)
    c.line(20 * mm, 44 * mm, 52 * mm, 44 * mm)

    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 34)
    c.drawString(20 * mm, 27 * mm, country_name.upper())

    c.setFillColor(colors.HexColor("#E2E8F0"))
    c.setFont("Helvetica", 13)
    subtitle_parts = [p for p in (period_str, f"{chapter_count} étapes", f"{photo_count} photographies") if p]
    c.drawString(20 * mm, 15 * mm, "   ·   ".join(subtitle_parts))
    c.restoreState()
    c.showPage()


def _draw_country_map_and_toc(
    c: pdf_canvas.Canvas,
    country_code: str | None,
    country_name: str,
    chapters: list[tuple[str, list[dict[str, Any]]]],
    geo: GeoEngine,
) -> None:
    """Page 2 : Carte vectorielle du pays (polygone Natural Earth + points GPS) + Sommaire."""
    c.setFillColor(COL_PAPER)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    c.setFillColor(COL_INK)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(18 * mm, PAGE_H - 22 * mm, f"Itinéraire — {country_name}")
    c.setStrokeColor(COL_ACCENT)
    c.setLineWidth(1.2)
    c.line(18 * mm, PAGE_H - 26 * mm, 56 * mm, PAGE_H - 26 * mm)

    # Zone carte à gauche (165 x 150 mm)
    mx, my, mw, mh = 18 * mm, 22 * mm, 162 * mm, 152 * mm
    c.setFillColor(COL_OCEAN)
    c.setStrokeColor(COL_LINE)
    c.setLineWidth(0.8)
    c.rect(mx, my, mw, mh, stroke=1, fill=1)

    # Collecter les points GPS des photos sélectionnées (dépliage antiméridien pour Fidji)
    def _unwrap(lo: float) -> float:
        return lo + 360.0 if lo < -150.0 else lo

    pts: list[tuple[float, float, str]] = []
    for ch_name, items in chapters:
        for r in items:
            lat = r.get("gps_lat") if r.get("gps_lat") is not None else r.get("loc_lat")
            lon = r.get("gps_lon") if r.get("gps_lon") is not None else r.get("loc_lon")
            if lat is not None and lon is not None:
                pts.append((float(lat), _unwrap(float(lon)), r.get("city_name") or r.get("step_name") or ""))

    # Polygones Natural Earth pour ce pays
    country_geoms = []
    if country_code:
        for geom, code in zip(geo._geoms, geo._codes):
            if code == country_code.upper():
                country_geoms.append(geom)

    # Emprise (bounding box)
    all_lons: list[float] = [p[1] for p in pts]
    all_lats: list[float] = [p[0] for p in pts]
    poly_rings: list[list[tuple[float, float]]] = []
    for geom in country_geoms:
        polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
        for poly in polys:
            ring = [(_unwrap(float(x)), float(y)) for x, y in poly.exterior.coords]
            # Ignorer les fragments lointains (ex. DOM-TOM si France métropolitaine ou vice versa)
            if pts:
                cx = sum(x for x, _ in ring) / len(ring)
                cy = sum(y for _, y in ring) / len(ring)
                if min(abs(cx - p[1]) + abs(cy - p[0]) for p in pts) > 25.0:
                    continue
            poly_rings.append(ring)
            for x, y in ring:
                all_lons.append(x)
                all_lats.append(y)

    if all_lons and all_lats:
        min_x, max_x = min(all_lons), max(all_lons)
        min_y, max_y = min(all_lats), max(all_lats)
        span_x = max(0.5, max_x - min_x)
        span_y = max(0.5, max_y - min_y)
        pad_x, pad_y = span_x * 0.12, span_y * 0.12
        min_x -= pad_x
        max_x += pad_x
        min_y -= pad_y
        max_y += pad_y

        scale = min((mw - 12 * mm) / (max_x - min_x), (mh - 12 * mm) / (max_y - min_y))
        off_x = mx + (mw - (max_x - min_x) * scale) / 2.0
        off_y = my + (mh - (max_y - min_y) * scale) / 2.0

        def proj(lon_u: float, lat: float) -> tuple[float, float]:
            return off_x + (lon_u - min_x) * scale, off_y + (lat - min_y) * scale

        # Dessiner le contour du pays
        c.saveState()
        c.setFillColor(COL_LAND)
        c.setStrokeColor(COL_LAND_STROKE)
        c.setLineWidth(0.6)
        for ring in poly_rings:
            p = c.beginPath()
            x0, y0 = proj(ring[0][0], ring[0][1])
            p.moveTo(x0, y0)
            for x, y in ring[1:]:
                px, py = proj(x, y)
                p.lineTo(px, py)
            p.close()
            c.drawPath(p, stroke=1, fill=1)

        # Tracé reliant les lieux dans l'ordre chronologique
        if len(pts) >= 2:
            c.setStrokeColor(COL_ROUTE)
            c.setLineWidth(1.4)
            p = c.beginPath()
            x0, y0 = proj(pts[0][1], pts[0][0])
            p.moveTo(x0, y0)
            for lat, lon_u, _ in pts[1:]:
                px, py = proj(lon_u, lat)
                p.lineTo(px, py)
            c.drawPath(p, stroke=1, fill=0)

        # Points d'étapes uniques
        seen_places: set[str] = set()
        for lat, lon_u, label in pts:
            key = label or f"{round(lat, 1)},{round(lon_u, 1)}"
            if key in seen_places:
                continue
            seen_places.add(key)
            px, py = proj(lon_u, lat)
            c.setFillColor(COL_ACCENT)
            c.setStrokeColor(colors.white)
            c.setLineWidth(1.0)
            c.circle(px, py, 2.8, stroke=1, fill=1)
            if label and len(seen_places) <= 12:
                c.setFillColor(COL_INK)
                c.setFont("Helvetica-Bold", 6.8)
                c.drawString(px + 4, py - 2, label[:22])
        c.restoreState()

    # Sommaire des chapitres à droite
    tx = 190 * mm
    ty = PAGE_H - 36 * mm
    c.setFillColor(COL_INK)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(tx, ty, "CHAPITRES DU VOYAGE")
    ty -= 7 * mm

    c.setFont("Helvetica", 8.5)
    for idx, (ch_name, items) in enumerate(chapters[:24], start=1):
        if ty < 22 * mm:
            c.setFillColor(COL_MUTED)
            c.drawString(tx, ty, f"… et {len(chapters) - idx + 1} autre(s) étape(s)")
            break
        c.setFillColor(COL_ACCENT)
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(tx, ty, f"{idx:02d}")
        c.setFillColor(COL_INK)
        c.setFont("Helvetica", 8.5)
        c.drawString(tx + 7 * mm, ty, ch_name[:34])
        c.setFillColor(COL_MUTED)
        c.drawRightString(PAGE_W - 16 * mm, ty, f"{len(items)} ph.")
        ty -= 6.0 * mm

    c.showPage()


def _draw_page_chrome(c: pdf_canvas.Canvas, country_name: str, chapter_title: str, page_num: int) -> None:
    c.setFillColor(COL_PAPER)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    # En-tête minimaliste
    c.setFillColor(COL_MUTED)
    c.setFont("Helvetica", 7.8)
    c.drawString(16 * mm, PAGE_H - 11 * mm, country_name.upper())
    c.drawRightString(PAGE_W - 16 * mm, PAGE_H - 11 * mm, chapter_title[:60])
    c.setStrokeColor(COL_LINE)
    c.setLineWidth(0.5)
    c.line(16 * mm, PAGE_H - 13.5 * mm, PAGE_W - 16 * mm, PAGE_H - 13.5 * mm)

    # Numéro de page discret
    c.setFillColor(COL_MUTED)
    c.setFont("Helvetica", 8)
    c.drawCentredString(PAGE_W / 2.0, 7.5 * mm, str(page_num))


def _caption_for(row: dict[str, Any]) -> str:
    d = _format_date_fr(row.get("taken_at")) if row.get("taken_source") in ("exif", "filename") else ""
    place = row.get("city_name") or row.get("step_name") or ""
    return " · ".join(p for p in (place, d) if p)


def build_country_pdf(
    country_name: str,
    country_code: str | None,
    selected_rows: list[dict[str, Any]],
    img_map: dict[int, Path],
    output_pdf: Path,
    geo: GeoEngine | None = None,
) -> int:
    """Construit le Livre Photo PDF A4 Paysage et renvoie le nombre total de pages."""
    geo = geo or get_geo_engine()
    rows = [r for r in selected_rows if int(r["fileid"]) in img_map]
    if not rows:
        return 0

    # Regrouper par chapitre chronologique
    chapters: list[tuple[str, list[dict[str, Any]]]] = []
    cur_label: str | None = None
    for r in rows:
        lbl = _chapter_label(r)
        if lbl != cur_label:
            chapters.append((lbl, [r]))
            cur_label = lbl
        else:
            chapters[-1][1].append(r)

    # Choisir la meilleure photo paysage pour la couverture
    landscapes = [r for r in rows if _is_landscape(r)]
    cover_row = max(landscapes or rows, key=lambda r: float(r.get("quality_score") or 0.0))
    period_str = _format_period_fr([r.get("taken_at") or "" for r in rows if r.get("taken_source") in ("exif", "filename")])

    c = pdf_canvas.Canvas(str(output_pdf), pagesize=(PAGE_W, PAGE_H))
    c.setTitle(f"Album Photo — {country_name}")
    c.setAuthor("Carnet de Voyage pCloud + Polarsteps")

    # Page 1 : Couverture
    _draw_cover_page(c, country_name, period_str, img_map.get(int(cover_row["fileid"])), len(rows), len(chapters))
    # Page 2 : Carte & Sommaire
    _draw_country_map_and_toc(c, country_code, country_name, chapters, geo)
    page_num = 3

    # Zone utile intérieure
    margin_x = 16 * mm
    top_y = PAGE_H - 18 * mm
    bot_y = 14 * mm
    usable_w = PAGE_W - 2 * margin_x
    usable_h = top_y - bot_y
    gap = 6 * mm

    for ch_title, ch_rows in chapters:
        idx = 0
        n = len(ch_rows)

        # Page d'ouverture de chapitre avec Hero pleine page pour les beaux chapitres (>= 5 photos)
        if n >= 5:
            hero_idx = next((i for i, r in enumerate(ch_rows[:5]) if _is_landscape(r)), 0)
            hero = ch_rows.pop(hero_idx)
            n -= 1
            _draw_page_chrome(c, country_name, ch_title, page_num)
            # Titre de chapitre élégant
            c.setFillColor(COL_INK)
            c.setFont("Helvetica-Bold", 17)
            c.drawString(margin_x, top_y - 9 * mm, ch_title)
            c.setStrokeColor(COL_ACCENT)
            c.setLineWidth(1.2)
            c.line(margin_x, top_y - 12 * mm, margin_x + 32 * mm, top_y - 12 * mm)
            _draw_image_fit(
                c,
                img_map[int(hero["fileid"])],
                margin_x,
                bot_y,
                usable_w,
                usable_h - 17 * mm,
                caption=_caption_for(hero),
            )
            c.showPage()
            page_num += 1

        # Pages intérieures du chapitre avec mises en page variées
        layout_cycle = 0
        while idx < n:
            rem = n - idx
            _draw_page_chrome(c, country_name, ch_title, page_num)

            # Choix de mise en page harmonieuse
            if rem == 1:
                r0 = ch_rows[idx]
                _draw_image_fit(c, img_map[int(r0["fileid"])], margin_x, bot_y, usable_w, usable_h, caption=_caption_for(r0))
                idx += 1
            elif rem == 2 or (layout_cycle % 3 == 0 and rem >= 2):
                # Diptyque côte à côte (2 belles grandes photos)
                half_w = (usable_w - gap) / 2.0
                for k in range(2):
                    rk = ch_rows[idx + k]
                    _draw_image_fit(c, img_map[int(rk["fileid"])], margin_x + k * (half_w + gap), bot_y, half_w, usable_h, caption=_caption_for(rk))
                idx += 2
            elif rem == 3 or (layout_cycle % 3 == 1 and rem >= 3):
                # Triptyque éditorial : 1 grande photo à gauche (55%) + 2 empilées à droite (45%)
                left_w = usable_w * 0.54
                right_w = usable_w - left_w - gap
                half_h = (usable_h - gap) / 2.0
                r0, r1, r2 = ch_rows[idx], ch_rows[idx + 1], ch_rows[idx + 2]
                _draw_image_fit(c, img_map[int(r0["fileid"])], margin_x, bot_y, left_w, usable_h, caption=_caption_for(r0))
                _draw_image_fit(c, img_map[int(r1["fileid"])], margin_x + left_w + gap, bot_y + half_h + gap, right_w, half_h, caption=_caption_for(r1))
                _draw_image_fit(c, img_map[int(r2["fileid"])], margin_x + left_w + gap, bot_y, right_w, half_h, caption=_caption_for(r2))
                idx += 3
            else:
                # Grille 2x2 aérée (4 photos)
                half_w = (usable_w - gap) / 2.0
                half_h = (usable_h - gap) / 2.0
                positions = [
                    (margin_x, bot_y + half_h + gap),
                    (margin_x + half_w + gap, bot_y + half_h + gap),
                    (margin_x, bot_y),
                    (margin_x + half_w + gap, bot_y),
                ]
                for k, (px, py) in enumerate(positions):
                    rk = ch_rows[idx + k]
                    _draw_image_fit(c, img_map[int(rk["fileid"])], px, py, half_w, half_h, caption=_caption_for(rk))
                idx += 4

            layout_cycle += 1
            c.showPage()
            page_num += 1

    # Page finale : Clôture / Colophon
    c.setFillColor(COL_PAPER)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)
    c.setFillColor(COL_INK)
    c.setFont("Helvetica-Bold", 22)
    c.drawCentredString(PAGE_W / 2.0, PAGE_H / 2.0 + 18 * mm, country_name)
    c.setStrokeColor(COL_ACCENT)
    c.setLineWidth(1.2)
    c.line(PAGE_W / 2.0 - 22 * mm, PAGE_H / 2.0 + 11 * mm, PAGE_W / 2.0 + 22 * mm, PAGE_H / 2.0 + 11 * mm)
    c.setFillColor(COL_MUTED)
    c.setFont("Helvetica", 11)
    c.drawCentredString(PAGE_W / 2.0, PAGE_H / 2.0, period_str or "Carnet de voyage")
    c.drawCentredString(
        PAGE_W / 2.0,
        PAGE_H / 2.0 - 9 * mm,
        f"{len(rows)} photographies sélectionnées  ·  {len(chapters)} chapitres  ·  {page_num} pages",
    )
    c.showPage()
    c.save()
    return page_num


def build_books_for_countries(
    db: StateDB,
    pc: PCloudClient,
    pcloud_host: str,
    target_per_country: int = 180,
    only_country: str | None = None,
    geo: GeoEngine | None = None,
    image_fetcher: Callable[[list[dict[str, Any]], Path], dict[int, Path]] | None = None,
) -> list[dict[str, Any]]:
    """Génère le dossier Best-of + le Livre Photo PDF sur pCloud pour chaque pays (ou un seul pays)."""
    geo = geo or get_geo_engine()
    publink_code = db.get_meta("pcloud_publink_code")
    if not publink_code and image_fetcher is None:
        raise RuntimeError("Aucun lien public Albums_V2 disponible pour télécharger les images du livre.")

    all_copied = [dict(r) for r in db.copied_photos()]
    wanted_norm = normalize_text(only_country) if (only_country and only_country.strip()) else ""
    by_country: dict[str, list[dict[str, Any]]] = {}
    available_countries: set[str] = set()
    for r in all_copied:
        cname = r.get("country_name")
        if not cname or cname == "_A_verifier":
            continue
        available_countries.add(str(cname))
        if wanted_norm and normalize_text(str(cname)) != wanted_norm:
            continue
        by_country.setdefault(str(cname), []).append(r)

    if not by_country:
        avail_str = ", ".join(sorted(available_countries)) or "(aucun pays copié)"
        raise ValueError(
            f"Aucun pays correspondant à '{only_country}'. Pays disponibles : {avail_str}"
        )

    results: list[dict[str, Any]] = []
    for cname, crows in sorted(by_country.items(), key=lambda x: -len(x[1])):
        safe_country = sanitize_folder_segment(cname, "Pays")
        country_code = crows[0].get("country_code")
        selected = select_best_photos_for_country(crows, target_count=target_per_country)
        log.info("Livre Photo %s : %d photo(s) sélectionnée(s) sur %d", cname, len(selected), len(crows))

        # 1. Dossier Best-of prêt à imprimer sur pCloud (qualité 100 % originale, idempotent)
        country_dir = f"{BOOKS_ROOT}/{safe_country}"
        bestof_dir = f"{country_dir}/Photos_BestOf"
        _, bestof_folder_id = pc.ensure_folder(bestof_dir)
        existing_names = {e.name for e in pc.walk_files(bestof_dir)}

        copied_bestof = 0
        for idx, r in enumerate(selected, start=1):
            date_part = (r.get("taken_at") or "sans-date")[:10] if r.get("taken_source") in ("exif", "filename") else "sans-date"
            place_part = sanitize_folder_segment(r.get("city_name") or r.get("step_name") or safe_country, safe_country)[:28]
            ext = Path(r.get("dest_name") or r.get("name") or "photo.jpg").suffix.lower() or ".jpg"
            fname = f"{idx:03d}_{date_part}_{place_part}{ext}"
            if fname in existing_names:
                continue
            try:
                pc.copy_file_to(int(r["dest_fileid"]), bestof_folder_id, fname)
                existing_names.add(fname)
                copied_bestof += 1
            except PCloudError as exc:
                log.warning("Copie Best-of échouée (%s / %s) : %s", cname, fname, exc)

        # 2. Livre Photo PDF mis en page -> upload dans /_Tri_Polarsteps_Bot/Livres_Photo_Pro/<Pays>/
        with tempfile.TemporaryDirectory(prefix="book_pdf_") as tmp:
            tmp_dir = Path(tmp)
            if image_fetcher is not None:
                img_map = image_fetcher(selected, tmp_dir)
            else:
                img_map = _download_book_images(selected, pcloud_host, str(publink_code), tmp_dir)

            pdf_name = f"{safe_country}_Livre_Photo.pdf"
            pdf_path = tmp_dir / pdf_name
            pages = build_country_pdf(cname, country_code, selected, img_map, pdf_path, geo=geo)
            pdf_size_mb = 0.0
            if pages > 0 and pdf_path.exists():
                pdf_bytes = pdf_path.read_bytes()
                pdf_size_mb = round(len(pdf_bytes) / (1024 * 1024), 2)
                pc.upload_bytes(pdf_bytes, country_dir, pdf_name)
                log.info("PDF uploadé : %s/%s (%d pages, %.1f Mo)", country_dir, pdf_name, pages, pdf_size_mb)

        results.append({
            "country": cname,
            "total_in_country": len(crows),
            "selected": len(selected),
            "copied_bestof": copied_bestof,
            "pdf_pages": pages,
            "pdf_size_mb": pdf_size_mb,
        })

    return results
