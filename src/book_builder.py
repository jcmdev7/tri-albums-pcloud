"""Générateur de Livres Photo Pro par pays — Édition Galerie Sombre « National Geographic ».

Fonctionnalités :
1. Curation IA CLIP (`ai_curator.py`) : sélectionne les ~180 meilleures photos par pays
   (score esthétique + élimination des photos inutiles + diversité sémantique MMR).
2. Carte HD Esri (`map_renderer.py`) : vraies tuiles cartographiques avec tracé doré
   et pastilles numérotées (1, 2, 3...) + légende alignée ultra-lisible à droite.
3. Design Galerie Sombre (fond charbon #0C1017, accents dorés #E5A93C, typographie
   éditoriale serif + sans-serif, ouvertures de chapitres immersives avec textes Polarsteps,
   compositions magazine variées sans jamais rogner les photos).
4. Dossier `Photos_BestOf/` prêt à imprimer en qualité 100 % originale sur pCloud.
"""

from __future__ import annotations

import csv
import io
import logging
import re
import tempfile
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import requests
import yaml
from PIL import Image, ImageOps
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as pdf_canvas

from .ai_curator import curate_country_photos_ai, generate_chapter_editorials_gemini, match_highlight
from .db import StateDB
from .geo import GeoEngine, get_geo_engine, normalize_text
from .map_renderer import render_country_map_hd
from .pcloud import PCloudClient, PCloudError
from .resolver import sanitize_folder_segment

log = logging.getLogger("book_builder")

BOOKS_ROOT = "/_Tri_Polarsteps_Bot/Livres_Photo_Pro"
PAGE_W, PAGE_H = landscape(A4)  # 297 x 210 mm

# Palette Galerie Sombre « National Geographic »
COL_BG = colors.HexColor("#0C1017")          # Charbon profond
COL_SURFACE = colors.HexColor("#141B26")     # Ardoise sombre pour panneaux
COL_BORDER = colors.HexColor("#263245")      # Filet subtil
COL_FRAME = colors.HexColor("#1E293B")       # Cadre photo discret
COL_TEXT = colors.HexColor("#F1F5F9")        # Blanc doux
COL_MUTED = colors.HexColor("#94A3B8")       # Gris argenté
COL_GOLD = colors.HexColor("#E5A93C")        # Or éditorial National Geographic
COL_GOLD_DIM = colors.HexColor("#A17424")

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
    return (row.get("width") or 0) >= (row.get("height") or 0)


def _chapter_label(row: dict[str, Any], highlights: list[dict[str, Any]] | None = None) -> str:
    hl = match_highlight(row, highlights)
    if hl is not None:
        d_fr = _format_date_fr(row.get("taken_at"))
        title = str(hl.get("title") or "Moment clé").strip()
        return f"★ {d_fr} — {title}" if d_fr else f"★ {title}"
    place = row.get("step_name") or row.get("city_name") or "Découvertes"
    ym = (row.get("taken_at") or "")[:7] if row.get("taken_source") in ("exif", "filename") else ""
    return f"{ym} · {place}" if ym else str(place)


def _color_harmony_key(img_path: Path | None) -> tuple[int, float]:
    """Signature colorimétrique simple (famille de teinte chaude/froide + luminosité) pour harmoniser les pages."""
    if img_path is None or not img_path.exists():
        return (0, 0.5)
    try:
        with Image.open(img_path) as im:
            small = im.convert("HSV").resize((24, 24), Image.Resampling.BILINEAR)
            arr = np.asarray(small, dtype=np.float32)
            # Teinte moyenne pondérée par la saturation (évite que le gris/blanc domine)
            h = arr[:, :, 0] / 255.0
            s = arr[:, :, 1] / 255.0
            v = arr[:, :, 2] / 255.0
            mean_s = float(np.mean(s))
            mean_v = float(np.mean(v))
            if mean_s < 0.14:
                bucket = 0  # Tons neutres / noir & blanc / pierre
            else:
                dom_h = float(np.sum(h * s) / max(1e-5, float(np.sum(s))))
                # 1 = tons chauds/or/coucher de soleil, 2 = verts/nature, 3 = bleus/mer/ciel
                if dom_h < 0.18 or dom_h > 0.85:
                    bucket = 1
                elif dom_h < 0.48:
                    bucket = 2
                else:
                    bucket = 3
            return (bucket, round(mean_v, 2))
    except Exception:
        return (0, 0.5)


def _order_chapter_by_scene_and_color(ch_rows: list[dict[str, Any]], img_map: dict[int, Path]) -> list[dict[str, Any]]:
    """Regroupe les photos d'un chapitre en scènes (< 45 min) et harmonise les teintes sur chaque page."""
    if len(ch_rows) <= 2:
        return list(ch_rows)

    def _ts(r: dict[str, Any]) -> float | None:
        t = r.get("taken_at")
        if not t or r.get("taken_source") not in ("exif", "filename"):
            return None
        try:
            return datetime.fromisoformat(t).timestamp()
        except ValueError:
            return None

    ordered = sorted(ch_rows, key=lambda r: (r.get("taken_at") or "9999", int(r["fileid"])))
    scenes: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    prev_ts: float | None = None
    for r in ordered:
        ts = _ts(r)
        if cur and ts is not None and prev_ts is not None and abs(ts - prev_ts) > 2700.0:
            scenes.append(cur)
            cur = []
        cur.append(r)
        if ts is not None:
            prev_ts = ts
    if cur:
        scenes.append(cur)

    # Dans chaque scène, regrouper par harmonie de couleurs (chaud ensemble, mer ensemble, forêt ensemble)
    result: list[dict[str, Any]] = []
    for sc in scenes:
        if len(sc) >= 3:
            sc.sort(key=lambda r: (_color_harmony_key(img_map.get(int(r["fileid"]))), r.get("taken_at") or ""))
        result.extend(sc)
    return result


def select_best_photos_for_country(
    country_rows: list[dict[str, Any]],
    target_count: int = 180,
    pcloud_host: str = "https://eapi.pcloud.com",
    publink_code: str | None = None,
    highlights: list[dict[str, Any]] | None = None,
    favorite_names: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Sélection éditoriale IA (Moments Clés + Favoris + CLIP + Gemini) avec repli propre."""
    return curate_country_photos_ai(
        country_rows=country_rows,
        target_count=target_count,
        pcloud_host=pcloud_host,
        publink_code=publink_code,
        highlights=highlights,
        favorite_names=favorite_names,
    )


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
        try:
            resp = session.get(
                f"{base}/getpubthumb",
                params={"code": publink_code, "fileid": dest_id, "size": "1600x1024", "crop": 0},
                timeout=45,
            )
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


# ------------------------------------------------------------------ Dessin PDF Galerie Sombre

def _draw_gradient_band(c: pdf_canvas.Canvas, y_bottom: float, height: float, max_alpha: float = 0.88, steps: int = 18) -> None:
    """Voile dégradé sombre cinéma (du transparent en haut au charbon profond en bas)."""
    c.saveState()
    band_h = height / steps
    for i in range(steps):
        # i=0 en bas (plus opaque), i=steps-1 en haut (quasi transparent)
        frac = 1.0 - (i / steps)
        alpha = max_alpha * (frac ** 1.6)
        c.setFillColor(colors.Color(0.047, 0.063, 0.090, alpha=alpha))
        c.rect(0, y_bottom + i * band_h, PAGE_W, band_h + 0.5, stroke=0, fill=1)
    c.restoreState()


def _draw_image_cover(c: pdf_canvas.Canvas, img_path: Path, x: float, y: float, w: float, h: float) -> None:
    """Dessine une image en remplissage plein cadre (pour couvertures & ouvertures Hero)."""
    try:
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im)
            iw, ih = im.size
    except Exception:
        return
    if iw <= 0 or ih <= 0:
        return
    scale = max(w / iw, h / ih)
    dw, dh = iw * scale, ih * scale
    dx = x + (w - dw) / 2.0
    dy = y + (h - dh) / 2.0
    c.saveState()
    clip = c.beginPath()
    clip.rect(x, y, w, h)
    c.clipPath(clip, stroke=0, fill=0)
    c.drawImage(ImageReader(str(img_path)), dx, dy, width=dw, height=dh)
    c.restoreState()


def _draw_image_fit(
    c: pdf_canvas.Canvas,
    img_path: Path,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
    caption: str = "",
) -> None:
    """Dessine une photo centrée sur fond sombre SANS JAMAIS LA ROGNER, avec filet fin galerie."""
    try:
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im)
            iw, ih = im.size
    except Exception:
        return
    if iw <= 0 or ih <= 0:
        return

    cap_h = 4.6 * mm if caption else 0.0
    avail_h = max(10.0, box_h - cap_h)
    scale = min(box_w / iw, avail_h / ih)
    draw_w = iw * scale
    draw_h = ih * scale
    dx = box_x + (box_w - draw_w) / 2.0
    dy = box_y + cap_h + (avail_h - draw_h) / 2.0

    # Léger filet d'exposition autour de la photo
    c.saveState()
    c.setFillColor(colors.HexColor("#06080D"))
    c.rect(dx + 1.5, dy - 1.5, draw_w, draw_h, stroke=0, fill=1)
    c.restoreState()

    c.drawImage(ImageReader(str(img_path)), dx, dy, width=draw_w, height=draw_h, preserveAspectRatio=True, mask="auto")

    c.saveState()
    c.setStrokeColor(COL_BORDER)
    c.setLineWidth(0.55)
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
    c.setFillColor(COL_BG)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    if cover_img_path and cover_img_path.exists():
        _draw_image_cover(c, cover_img_path, 0, 0, PAGE_W, PAGE_H)

    _draw_gradient_band(c, 0, 86 * mm, max_alpha=0.92, steps=22)

    c.saveState()
    # Accent vertical / barre dorée signature National Geographic
    c.setFillColor(COL_GOLD)
    c.rect(18 * mm, 16 * mm, 2.6 * mm, 38 * mm, stroke=0, fill=1)

    c.setFillColor(COL_GOLD)
    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(25 * mm, 48 * mm, "CARNET DE VOYAGE  ·  ÉDITION GALERIE")

    c.setFillColor(colors.white)
    c.setFont("Times-Bold", 40)
    c.drawString(25 * mm, 29 * mm, country_name.upper())

    c.setFillColor(colors.HexColor("#CBD5E1"))
    c.setFont("Helvetica", 12)
    subtitle_parts = [p for p in (period_str, f"{chapter_count} chapitres", f"{photo_count} photographies") if p]
    c.drawString(25 * mm, 18 * mm, "   ·   ".join(subtitle_parts))
    c.restoreState()
    c.showPage()


def _draw_map_and_itinerary_page(
    c: pdf_canvas.Canvas,
    country_name: str,
    map_png: Path,
    stops: list[dict[str, Any]],
    chapters: list[tuple[str, list[dict[str, Any]]]],
) -> None:
    """Page 2 : Vraie carte HD Esri à gauche + Légende numérotée ultra-lisible à droite."""
    c.setFillColor(COL_BG)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    # En-tête de page
    c.setFillColor(COL_GOLD)
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(16 * mm, PAGE_H - 13 * mm, "ITINÉRAIRE DU VOYAGE")
    c.setFillColor(COL_TEXT)
    c.setFont("Times-Bold", 22)
    c.drawString(16 * mm, PAGE_H - 22.5 * mm, country_name)
    c.setStrokeColor(COL_GOLD)
    c.setLineWidth(1.2)
    c.line(16 * mm, PAGE_H - 25.5 * mm, 48 * mm, PAGE_H - 25.5 * mm)

    # Carte HD à gauche (172 x 154 mm)
    mx, my, mw, mh = 16 * mm, 16 * mm, 172 * mm, 158 * mm
    if map_png.exists():
        c.drawImage(ImageReader(str(map_png)), mx, my, width=mw, height=mh, preserveAspectRatio=False)
    c.setStrokeColor(COL_BORDER)
    c.setLineWidth(1.0)
    c.rect(mx, my, mw, mh, stroke=1, fill=0)

    # Panneau légende numérotée à droite (fond ardoise sombre ultra-lisible)
    px, py, pw, ph = 194 * mm, 16 * mm, PAGE_W - 194 * mm - 16 * mm, 158 * mm
    c.setFillColor(COL_SURFACE)
    c.setStrokeColor(COL_BORDER)
    c.setLineWidth(0.8)
    c.roundRect(px, py, pw, ph, 4 * mm, stroke=1, fill=1)

    ty = py + ph - 10 * mm
    c.setFillColor(COL_GOLD)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(px + 6 * mm, ty, "ÉTAPES NUMÉROTÉES" if stops else "CHAPITRES")
    ty -= 7.5 * mm

    if stops:
        for s in stops[:16]:
            if ty < py + 8 * mm:
                break
            # Pastille or numérotée identique à la carte
            cx_b = px + 9 * mm
            cy_b = ty + 1.2 * mm
            c.setFillColor(COL_GOLD)
            c.circle(cx_b, cy_b, 2.8 * mm, stroke=0, fill=1)
            c.setFillColor(COL_BG)
            c.setFont("Helvetica-Bold", 7.2)
            c.drawCentredString(cx_b, cy_b - 2.3, str(s["num"]))

            c.setFillColor(COL_TEXT)
            c.setFont("Helvetica-Bold", 8.5)
            c.drawString(px + 14.5 * mm, ty + 0.5 * mm, str(s["name"])[:24])

            c.setFillColor(COL_MUTED)
            c.setFont("Helvetica", 7.2)
            d_label = _format_date_fr(s.get("start_date"))
            c.drawRightString(px + pw - 5 * mm, ty + 0.5 * mm, d_label[:16])
            ty -= 8.6 * mm
    else:
        for idx, (ch_name, items) in enumerate(chapters[:16], start=1):
            if ty < py + 8 * mm:
                break
            c.setFillColor(COL_GOLD)
            c.setFont("Helvetica-Bold", 8)
            c.drawString(px + 6 * mm, ty, f"{idx:02d}")
            c.setFillColor(COL_TEXT)
            c.setFont("Helvetica", 8.2)
            c.drawString(px + 13 * mm, ty, ch_name[:26])
            c.setFillColor(COL_MUTED)
            c.drawRightString(px + pw - 5 * mm, ty, f"{len(items)}")
            ty -= 8.2 * mm

    c.showPage()


def _draw_page_chrome(c: pdf_canvas.Canvas, country_name: str, chapter_title: str, page_num: int) -> None:
    c.setFillColor(COL_BG)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    c.setFillColor(COL_GOLD)
    c.setFont("Helvetica-Bold", 7.5)
    c.drawString(14 * mm, PAGE_H - 10 * mm, country_name.upper())
    c.setFillColor(COL_MUTED)
    c.setFont("Helvetica", 7.8)
    c.drawRightString(PAGE_W - 14 * mm, PAGE_H - 10 * mm, chapter_title[:65])

    c.setStrokeColor(COL_BORDER)
    c.setLineWidth(0.45)
    c.line(14 * mm, PAGE_H - 12.5 * mm, PAGE_W - 14 * mm, PAGE_H - 12.5 * mm)

    c.setFillColor(COL_GOLD_DIM)
    c.setFont("Helvetica", 7.8)
    c.drawCentredString(PAGE_W / 2.0, 6.5 * mm, f"—  {page_num}  —")


def _wrap_text(text: str, max_chars: int = 85, max_lines: int = 2) -> list[str]:
    words = (text or "").strip().split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + 1 <= max_chars:
            cur = f"{cur} {w}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = w
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    return lines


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
    step_descriptions: dict[str, str] | None = None,
    polarsteps_steps: list[dict[str, Any]] | None = None,
    polarsteps_trace: list[tuple[float, float]] | None = None,
    highlights: list[dict[str, Any]] | None = None,
    offline_map: bool = False,
) -> int:
    """Construit le Livre Photo PDF Édition Galerie Sombre et renvoie le nombre de pages."""
    rows = [r for r in selected_rows if int(r["fileid"]) in img_map]
    if not rows:
        return 0
    step_descriptions = step_descriptions or {}

    chapters: list[tuple[str, list[dict[str, Any]]]] = []
    cur_label: str | None = None
    for r in rows:
        lbl = _chapter_label(r, highlights)
        if lbl != cur_label:
            chapters.append((lbl, [r]))
            cur_label = lbl
        else:
            chapters[-1][1].append(r)

    # Harmonie visuelle (scènes & palette de couleurs) au sein de chaque chapitre
    chapters = [(title, _order_chapter_by_scene_and_color(items, img_map)) for title, items in chapters]

    # Rédaction éditoriale IA (si GEMINI_API_KEY est configuré)
    editorials = generate_chapter_editorials_gemini(
        country_name=country_name,
        chapters=chapters,
        img_map=img_map,
        step_descriptions=step_descriptions,
    )

    landscapes = [r for r in rows if _is_landscape(r)]
    cover_row = max(
        landscapes or rows,
        key=lambda r: float(r.get("ai_score") or r.get("quality_score") or 0.0),
    )
    period_str = _format_period_fr([r.get("taken_at") or "" for r in rows if r.get("taken_source") in ("exif", "filename")])

    c = pdf_canvas.Canvas(str(output_pdf), pagesize=(PAGE_W, PAGE_H))
    c.setTitle(f"Livre Photo — {country_name}")
    c.setAuthor("Carnet de Voyage pCloud + Polarsteps")

    # Page 1 : Couverture cinéma plein cadre
    _draw_cover_page(c, country_name, period_str, img_map.get(int(cover_row["fileid"])), len(rows), len(chapters))

    # Page 2 : Vraie carte HD Satellite Pur + vraie trace & étapes Polarsteps + légende numérotée
    with tempfile.TemporaryDirectory(prefix="map_hd_") as mtmp:
        map_png = Path(mtmp) / "map_hd.png"
        stops = render_country_map_hd(
            rows,
            map_png,
            polarsteps_steps=polarsteps_steps,
            polarsteps_trace=polarsteps_trace,
            offline_fallback=offline_map,
        )
        _draw_map_and_itinerary_page(c, country_name, map_png, stops, chapters)

    page_num = 3
    margin_x = 14 * mm
    top_y = PAGE_H - 16.5 * mm
    bot_y = 12.5 * mm
    usable_w = PAGE_W - 2 * margin_x
    usable_h = top_y - bot_y
    gap = 5.5 * mm

    for ch_idx, (ch_title, ch_rows) in enumerate(chapters, start=1):
        is_special_hl = ch_title.startswith("★ ")
        # Ouverture de chapitre immersive plein cadre pour les chapitres >= 5 photos ou Moments Clés
        if len(ch_rows) >= 5 or is_special_hl:
            hero_idx = max(
                range(min(8, len(ch_rows))),
                key=lambda i: (
                    1 if ch_rows[i].get("is_favorite") else 0,
                    1 if _is_landscape(ch_rows[i]) else 0,
                    float(ch_rows[i].get("ai_score") or ch_rows[i].get("quality_score") or 0.0),
                ),
            )
            hero = ch_rows.pop(hero_idx)
            ed = editorials.get(ch_title) or {}

            c.setFillColor(COL_BG)
            c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)
            _draw_image_cover(c, img_map[int(hero["fileid"])], 0, 0, PAGE_W, PAGE_H)
            _draw_gradient_band(c, 0, 76 * mm, max_alpha=0.92, steps=20)

            c.saveState()
            c.setFillColor(COL_GOLD)
            c.setFont("Helvetica-Bold", 9)
            tag_line = f"MOMENT CLÉ  ·  CHAPITRE {ch_idx:02d}" if is_special_hl else f"CHAPITRE {ch_idx:02d}"
            if ed.get("subtitle"):
                tag_line += f"  —  {ed['subtitle'].upper()}"
            c.drawString(18 * mm, 44 * mm, tag_line[:85])

            c.setFillColor(colors.white)
            c.setFont("Times-Bold", 27)
            c.drawString(18 * mm, 30 * mm, ch_title.replace("★ ", "")[:52])

            # Texte d'introduction IA Gemini (prioritaire) ou note Polarsteps
            place_key = (hero.get("step_name") or hero.get("city_name") or "").strip().casefold()
            intro_text = ed.get("intro") or step_descriptions.get(place_key, "")
            if intro_text:
                c.setFillColor(colors.HexColor("#E2E8F0"))
                c.setFont("Times-Italic", 10.5)
                y_d = 20 * mm
                for line in _wrap_text(intro_text, max_chars=96, max_lines=2):
                    c.drawString(18 * mm, y_d, f"« {line} »" if not ed.get("intro") else line)
                    y_d -= 4.8 * mm

            if ed.get("hero_caption"):
                c.setFillColor(COL_GOLD)
                c.setFont("Helvetica", 8)
                c.drawRightString(PAGE_W - 16 * mm, 10 * mm, ed["hero_caption"][:70])
            c.restoreState()
            c.showPage()
            page_num += 1

        # Pages intérieures galerie sombre
        idx = 0
        n = len(ch_rows)
        layout_cycle = 0
        while idx < n:
            rem = n - idx
            _draw_page_chrome(c, country_name, ch_title, page_num)

            # Si la photo courante est un ★ Favori paysage, on lui offre une pleine page cinéma !
            if rem == 1 or (ch_rows[idx].get("is_favorite") and _is_landscape(ch_rows[idx])):
                r0 = ch_rows[idx]
                _draw_image_fit(c, img_map[int(r0["fileid"])], margin_x, bot_y, usable_w, usable_h, caption=_caption_for(r0))
                idx += 1
            elif rem == 2 or (layout_cycle % 4 == 0 and rem >= 2):
                # Diptyque asymétrique élégant (58% / 42% ou 50/50)
                w1 = (usable_w - gap) * (0.58 if _is_landscape(ch_rows[idx]) and not _is_landscape(ch_rows[idx + 1]) else 0.50)
                w2 = usable_w - gap - w1
                _draw_image_fit(c, img_map[int(ch_rows[idx]["fileid"])], margin_x, bot_y, w1, usable_h, caption=_caption_for(ch_rows[idx]))
                _draw_image_fit(c, img_map[int(ch_rows[idx + 1]["fileid"])], margin_x + w1 + gap, bot_y, w2, usable_h, caption=_caption_for(ch_rows[idx + 1]))
                idx += 2
            elif rem == 3 or (layout_cycle % 4 == 1 and rem >= 3):
                # Triptyque magazine : 1 grande photo à gauche + 2 empilées à droite
                left_w = usable_w * 0.55
                right_w = usable_w - left_w - gap
                half_h = (usable_h - gap) / 2.0
                r0, r1, r2 = ch_rows[idx], ch_rows[idx + 1], ch_rows[idx + 2]
                _draw_image_fit(c, img_map[int(r0["fileid"])], margin_x, bot_y, left_w, usable_h, caption=_caption_for(r0))
                _draw_image_fit(c, img_map[int(r1["fileid"])], margin_x + left_w + gap, bot_y + half_h + gap, right_w, half_h, caption=_caption_for(r1))
                _draw_image_fit(c, img_map[int(r2["fileid"])], margin_x + left_w + gap, bot_y, right_w, half_h, caption=_caption_for(r2))
                idx += 3
            elif layout_cycle % 4 == 2 and _is_landscape(ch_rows[idx]) and rem >= 5:
                # Pause respiration : 1 photo cinéma pleine page
                r0 = ch_rows[idx]
                _draw_image_fit(c, img_map[int(r0["fileid"])], margin_x, bot_y, usable_w, usable_h, caption=_caption_for(r0))
                idx += 1
            else:
                # Grille 2x2 galerie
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

    # Page finale : Clôture élégante sur charbon profond
    c.setFillColor(COL_BG)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)
    c.setFillColor(COL_GOLD)
    c.rect(PAGE_W / 2.0 - 18 * mm, PAGE_H / 2.0 + 11 * mm, 36 * mm, 1.2, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("Times-Bold", 26)
    c.drawCentredString(PAGE_W / 2.0, PAGE_H / 2.0 + 18 * mm, country_name.upper())
    c.setFillColor(COL_MUTED)
    c.setFont("Helvetica", 11)
    c.drawCentredString(PAGE_W / 2.0, PAGE_H / 2.0, period_str or "Carnet de voyage")
    c.drawCentredString(
        PAGE_W / 2.0,
        PAGE_H / 2.0 - 9 * mm,
        f"{len(rows)} photographies sélectionnées par IA  ·  {len(chapters)} chapitres  ·  {page_num} pages",
    )
    c.showPage()
    c.save()
    return page_num


def _ascii_slug(name: str, fallback: str = "Pays") -> str:
    """Nom 100 % ASCII propre sans accents ni espaces étranges (évite tout bug Unicode pCloud)."""
    nfc = unicodedata.normalize("NFC", (name or "").strip())
    stripped = "".join(ch for ch in unicodedata.normalize("NFD", nfc) if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stripped).strip("_")
    return cleaned[:60] or fallback


def _load_pcloud_favorites(pc: PCloudClient, work_dir: str) -> set[str]:
    """Lit les ★ Favoris exportés depuis la page web (/_Tri_Polarsteps_Bot/_bot/selection-album-photo.csv)."""
    raw = pc.download_bytes(work_dir, "selection-album-photo.csv")
    if not raw:
        return set()
    favs: set[str] = set()
    try:
        text = raw.decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(text), delimiter=";")
        for row in reader:
            fname = (row.get("Fichier") or "").strip()
            if fname:
                favs.add(fname)
    except Exception as exc:
        log.warning("Lecture des favoris CSV ignorée (%s)", exc)
    if favs:
        log.info("★ %d photo(s) favorite(s) chargée(s) depuis pCloud", len(favs))
    return favs


def _load_pcloud_highlights(pc: PCloudClient, work_dir: str, cfg_highlights: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Fusionne les moments clés de config.yaml avec un éventuel moments_cles.yaml sur pCloud."""
    merged = list(cfg_highlights or [])
    raw = pc.download_bytes(work_dir, "moments_cles.yaml")
    if raw:
        try:
            extra = yaml.safe_load(raw.decode("utf-8", errors="replace"))
            if isinstance(extra, list):
                merged.extend(extra)
            elif isinstance(extra, dict) and isinstance(extra.get("book_highlights"), list):
                merged.extend(extra["book_highlights"])
        except Exception as exc:
            log.warning("Lecture de moments_cles.yaml ignorée (%s)", exc)
    return merged


def build_books_for_countries(
    db: StateDB,
    pc: PCloudClient,
    pcloud_host: str,
    target_per_country: int = 180,
    only_country: str | None = None,
    geo: GeoEngine | None = None,
    image_fetcher: Callable[[list[dict[str, Any]], Path], dict[int, Path]] | None = None,
    offline_map: bool = False,
    highlights: list[dict[str, Any]] | None = None,
    work_dir: str = "/_Tri_Polarsteps_Bot/_bot",
) -> list[dict[str, Any]]:
    """Génère le dossier Best-of + le Livre Photo PDF Galerie Sombre pour chaque pays."""
    geo = geo or get_geo_engine()
    publink_code = db.get_meta("pcloud_publink_code")
    if not publink_code and image_fetcher is None:
        raise RuntimeError("Aucun lien public Albums_V2 disponible pour télécharger les images du livre.")

    active_highlights = _load_pcloud_highlights(pc, work_dir, highlights)
    favorite_names = _load_pcloud_favorites(pc, work_dir)

    # Textes/récits + étapes + trace Polarsteps pour des cartes et chapitres 100 % fidèles
    all_steps = [dict(st) for st in db.get_steps()]
    all_trace = [(float(t["lat"]), float(t["lon"])) for t in db.get_trace()]
    step_descriptions: dict[str, str] = {}
    for st in all_steps:
        desc = (st.get("description") or "").strip()
        name = (st.get("name") or "").strip().casefold()
        if name and desc and len(desc) > len(step_descriptions.get(name, "")):
            step_descriptions[name] = desc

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
        safe_country = _ascii_slug(cname, "Pays")
        country_code = crows[0].get("country_code")
        selected = select_best_photos_for_country(
            crows,
            target_count=target_per_country,
            pcloud_host=pcloud_host,
            publink_code=publink_code if image_fetcher is None else None,
            highlights=active_highlights,
            favorite_names=favorite_names,
        )
        log.info("Livre Photo Pro %s : %d photo(s) sélectionnée(s) par IA sur %d", cname, len(selected), len(crows))

        # 1. Dossier Best-of prêt à imprimer sur pCloud (qualité 100 % originale)
        country_dir = f"{BOOKS_ROOT}/{safe_country}"
        bestof_dir = f"{country_dir}/Photos_BestOf"
        real_bestof_dir, bestof_folder_id = pc.ensure_folder(bestof_dir)
        existing_names = {e.name for e in pc.walk_files(real_bestof_dir)}

        copied_bestof = 0
        for idx, r in enumerate(selected, start=1):
            date_part = (r.get("taken_at") or "sans-date")[:10] if r.get("taken_source") in ("exif", "filename") else "sans-date"
            place_part = _ascii_slug(r.get("step_name") or r.get("city_name") or safe_country, safe_country)[:28]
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

        # 2. Livre Photo PDF Édition Galerie Sombre
        with tempfile.TemporaryDirectory(prefix="book_pdf_") as tmp:
            tmp_dir = Path(tmp)
            if image_fetcher is not None:
                img_map = image_fetcher(selected, tmp_dir)
            else:
                img_map = _download_book_images(selected, pcloud_host, str(publink_code), tmp_dir)

            # Étapes Polarsteps et tronçon de trace GPS correspondant à ce pays
            country_steps = [
                st for st in all_steps
                if (country_code and (st.get("country_code") or "").upper() == str(country_code).upper())
                or normalize_text(st.get("country_name") or "") == normalize_text(cname)
            ]
            ref_coords = [(float(s["lat"]), float(s["lon"])) for s in country_steps if s.get("lat") is not None and s.get("lon") is not None]
            if not ref_coords:
                ref_coords = [
                    (float(r["gps_lat"] or r["loc_lat"]), float(r["gps_lon"] or r["loc_lon"]))
                    for r in selected
                    if (r.get("gps_lat") or r.get("loc_lat")) is not None and (r.get("gps_lon") or r.get("loc_lon")) is not None
                ]
            country_trace: list[tuple[float, float]] = []
            if ref_coords and all_trace:
                min_la = min(p[0] for p in ref_coords) - 1.5
                max_la = max(p[0] for p in ref_coords) + 1.5
                min_lo = min(p[1] for p in ref_coords) - 1.5
                max_lo = max(p[1] for p in ref_coords) + 1.5
                country_trace = [
                    (la, lo) for la, lo in all_trace
                    if min_la <= la <= max_la and min_lo <= lo <= max_lo
                ]

            pdf_name = f"{safe_country}_Livre_Photo.pdf"
            pdf_path = tmp_dir / pdf_name
            pages = build_country_pdf(
                cname,
                country_code,
                selected,
                img_map,
                pdf_path,
                geo=geo,
                step_descriptions=step_descriptions,
                polarsteps_steps=country_steps,
                polarsteps_trace=country_trace,
                highlights=active_highlights,
                offline_map=offline_map,
            )
            pdf_size_mb = 0.0
            if pages > 0 and pdf_path.exists():
                pdf_bytes = pdf_path.read_bytes()
                pdf_size_mb = round(len(pdf_bytes) / (1024 * 1024), 2)
                pc.upload_bytes(pdf_bytes, country_dir, pdf_name)
                log.info("PDF Galerie Sombre uploadé : %s/%s (%d pages, %.1f Mo)", country_dir, pdf_name, pages, pdf_size_mb)

        results.append({
            "country": cname,
            "total_in_country": len(crows),
            "selected": len(selected),
            "copied_bestof": copied_bestof,
            "pdf_pages": pages,
            "pdf_size_mb": pdf_size_mb,
        })

    return results
