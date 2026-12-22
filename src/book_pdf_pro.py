"""Générateur de Livres Photo Pro — Édition Dark Luxury Magazine (WeasyPrint).

Direction artistique « Collector / National Geographic / Taschen Dark » :
- Format A4 paysage exact (297 mm × 210 mm), fond noir mat profond (#0B0D12) sur tout le livre
- Couverture Collector plein bord avec typographie serif en grandes capitales espacées & filet or
- Page Carte Satellite HD + Sommaire numéroté des étapes
- Ouvertures de chapitres en Split Éditorial 40/60 (panneau noir mat + chiffre en filigrane + intro Gemini + photo plein bord)
  ou Pleine Page Cinéma pour les Moments Clés (★)
- Pages galerie à alignement parfait au millimètre :
  * Pleine page plein bord (full-bleed) pour les photos coup de cœur
  * Split magazine asymétrique (grande photo bord à bord + colonne éditoriale)
  * Diptyque galerie parfaitement aligné (haut/bas alignés, zéro décalage)
  * Triptyque magazine (alternance gauche/droite, alignement strict des bords)
  * Grille 2×2 alignée avec gouttières noires fines (4.5 mm)
- Cadrage intelligent : chaque photo est placée dans un cadre compatible avec son orientation (portrait vs paysage),
  avec focalisation haute (50% 25%) pour ne jamais couper un visage, et auto-rotation EXIF garantie.
"""

from __future__ import annotations

import base64
import html as html_lib
import io
import logging
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from .ai_curator import match_highlight, plan_chapter_layouts_gemini
from .db import StateDB
from .geo import GeoEngine, get_geo_engine, normalize_text
from .map_renderer import render_country_map_hd
from .pcloud import PCloudClient

log = logging.getLogger("book_pdf_pro")

# Format exact A4 paysage en mm
PAGE_W_MM = 297.0
PAGE_H_MM = 210.0

# Grille éditoriale des pages galerie (en mm)
MARGIN_X = 14.0
HEADER_Y = 7.5
CONTENT_TOP = 16.0
CONTENT_BOTTOM = 196.0
CONTENT_W = PAGE_W_MM - 2 * MARGIN_X          # 269.0 mm
CONTENT_H = CONTENT_BOTTOM - CONTENT_TOP      # 180.0 mm
GUTTER = 4.5                                  # Gouttière noire fine style magazine

# Palette Dark Luxury
COL_BG = "#0B0D12"          # Noir mat profond
COL_SURFACE = "#12161F"     # Panneaux sombres
COL_BORDER = "#222938"      # Filet discret
COL_TEXT = "#F4F5F7"        # Blanc chaud
COL_MUTED = "#8B95A5"       # Gris argenté
COL_GOLD = "#D4A548"        # Or champagne éditorial

MONTHS_FR = {
    "01": "Janvier", "02": "Février", "03": "Mars", "04": "Avril",
    "05": "Mai", "06": "Juin", "07": "Juillet", "08": "Août",
    "09": "Septembre", "10": "Octobre", "11": "Novembre", "12": "Décembre",
}

BOOKS_ROOT = "/_Tri_Polarsteps_Bot/Livres_Photo_Pro"


def _esc(text: str | None) -> str:
    return html_lib.escape(str(text or ""), quote=True)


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


def _chapter_label(row: dict[str, Any], highlights: list[dict[str, Any]] | None = None) -> str:
    hl = match_highlight(row, highlights)
    if hl is not None:
        d_fr = _format_date_fr(row.get("taken_at"))
        title = str(hl.get("title") or "Moment clé").strip()
        return f"★ {d_fr} — {title}" if d_fr else f"★ {title}"
    place = row.get("step_name") or row.get("city_name") or "Découvertes"
    ym = (row.get("taken_at") or "")[:7] if row.get("taken_source") in ("exif", "filename") else ""
    return f"{ym} · {place}" if ym else str(place)


def _ascii_slug(name: str, fallback: str = "Pays") -> str:
    """Nom 100 % ASCII propre sans accents (évite tout bug Unicode pCloud)."""
    nfc = unicodedata.normalize("NFC", (name or "").strip())
    stripped = "".join(ch for ch in unicodedata.normalize("NFD", nfc) if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stripped).strip("_")
    return cleaned[:60] or fallback


def _caption_for(row: dict[str, Any]) -> str:
    d = _format_date_fr(row.get("taken_at")) if row.get("taken_source") in ("exif", "filename") else ""
    place = row.get("city_name") or row.get("step_name") or ""
    return " · ".join(p for p in (place, d) if p)


def _prepare_image_asset(path: Path, max_side: int = 1900, quality: int = 88) -> tuple[str, int, int] | None:
    """Charge l'image, applique la rotation EXIF, redimensionne proprement et renvoie (data_uri, width, height)."""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            if max(w, h) > max_side:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                w, h = im.size
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}", w, h
    except Exception as exc:
        log.warning("Impossible de préparer l'image %s : %s", path, exc)
        return None


def _png_to_data_uri(path: Path) -> str:
    try:
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    except Exception as exc:
        log.warning("Impossible d'encoder la carte %s : %s", path, exc)
        return ""


def _ratio(row: dict[str, Any], img_dims: dict[int, tuple[int, int]]) -> float:
    fid = int(row["fileid"])
    if fid in img_dims:
        w, h = img_dims[fid]
        if w > 0 and h > 0:
            return w / h
    w = row.get("width") or 4
    h = row.get("height") or 3
    return float(w) / max(1.0, float(h))


def _is_landscape(row: dict[str, Any], img_dims: dict[int, tuple[int, int]]) -> bool:
    return _ratio(row, img_dims) >= 1.05


def _is_portrait(row: dict[str, Any], img_dims: dict[int, tuple[int, int]]) -> bool:
    return _ratio(row, img_dims) < 0.95


def _render_slot(
    row: dict[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
    img_uris: dict[int, str],
    img_dims: dict[int, tuple[int, int]],
    allow_cover: bool = True,
    border: bool = True,
) -> str:
    """Rend une photo dans un cadre parfaitement aligné (x, y, w, h) en mm.

    Utilise `object-fit: cover` avec focalisation haute (`50% 25%`) lorsque le ratio photo/cadre
    est proche (écart <= 1.45x) pour un alignement magazine impeccable sans couper les visages.
    Si l'écart est trop grand (ex: portrait extrême dans un cadre large), bascule en fit propre centré.
    """
    fid = int(row["fileid"])
    uri = img_uris.get(fid, "")
    if not uri:
        return ""
    img_r = _ratio(row, img_dims)
    box_r = w / max(0.1, h)
    distortion = max(img_r / box_r, box_r / img_r)

    if allow_cover and distortion <= 1.45:
        fit = "cover"
        # Focalisation haute sur les portraits pour ne jamais couper une tête
        pos = "50% 22%" if img_r < 1.05 else "50% 42%"
        cls = "slot" if border else "slot noborder"
        return (
            f'<div class="{cls}" style="left:{x:.2f}mm;top:{y:.2f}mm;width:{w:.2f}mm;height:{h:.2f}mm;">'
            f'<img src="{uri}" style="width:{w:.2f}mm;height:{h:.2f}mm;object-fit:{fit};object-position:{pos};" alt="">'
            f"</div>"
        )
    else:
        # Fit exact sans rognage excessif, centré sur le fond sombre
        if img_r >= box_r:
            dw = w
            dh = dw / max(0.1, img_r)
        else:
            dh = h
            dw = dh * img_r
        dx = x + (w - dw) / 2.0
        dy = y + (h - dh) / 2.0
        cls = "slot" if border else "slot noborder"
        return (
            f'<div class="{cls}" style="left:{dx:.2f}mm;top:{dy:.2f}mm;width:{dw:.2f}mm;height:{dh:.2f}mm;">'
            f'<img src="{uri}" style="width:{dw:.2f}mm;height:{dh:.2f}mm;object-fit:cover;" alt="">'
            f"</div>"
        )


def _footer_captions(rows: list[dict[str, Any]]) -> str:
    """Génère une ligne de légende discrète et élégante en pied de page (sans jamais polluer les photos)."""
    seen: list[str] = []
    for r in rows:
        star = "★ " if r.get("is_favorite") else ""
        c = _caption_for(r)
        txt = f"{star}{c}" if c else ""
        if txt and txt not in seen:
            seen.append(txt)
    return "   ·   ".join(seen[:3])


# ------------------------------------------------------------------ CSS Dark Luxury

def _build_css() -> str:
    return f"""
    @page {{
        size: {PAGE_W_MM}mm {PAGE_H_MM}mm;
        margin: 0;
        background: {COL_BG};
    }}

    * {{
        box-sizing: border-box;
        margin: 0;
        padding: 0;
    }}

    html, body {{
        width: {PAGE_W_MM}mm;
        margin: 0;
        padding: 0;
        font-family: 'DejaVu Sans', sans-serif;
        color: {COL_TEXT};
        background: {COL_BG};
    }}

    .page {{
        width: {PAGE_W_MM}mm;
        height: {PAGE_H_MM}mm;
        background: {COL_BG};
        position: relative;
        overflow: hidden;
        page-break-after: always;
    }}
    .page:last-child {{
        page-break-after: avoid;
    }}

    /* ========== COUVERTURE COLLECTOR ========== */
    .cover .bg-image {{
        position: absolute;
        left: 0; top: 0;
        width: {PAGE_W_MM}mm;
        height: {PAGE_H_MM}mm;
        object-fit: cover;
        object-position: 50% 42%;
    }}
    .cover .scrim {{
        position: absolute;
        left: 0; top: 0;
        width: {PAGE_W_MM}mm;
        height: {PAGE_H_MM}mm;
        background: linear-gradient(
            to bottom,
            rgba(11,13,18,0.22) 0%,
            rgba(11,13,18,0.12) 38%,
            rgba(11,13,18,0.82) 76%,
            rgba(11,13,18,0.97) 100%
        );
    }}
    .cover .frame-line {{
        position: absolute;
        left: 10mm; top: 10mm; right: 10mm; bottom: 10mm;
        border: 0.25mm solid rgba(212, 165, 72, 0.35);
    }}
    .cover .top-tag {{
        position: absolute;
        left: 20mm;
        top: 17mm;
        font-size: 7.5pt;
        font-weight: 700;
        letter-spacing: 3pt;
        text-transform: uppercase;
        color: {COL_GOLD};
    }}
    .cover .gold-bar {{
        position: absolute;
        left: 20mm;
        bottom: 20mm;
        width: 1.4mm;
        height: 40mm;
        background: {COL_GOLD};
    }}
    .cover .content {{
        position: absolute;
        left: 27mm;
        right: 20mm;
        bottom: 19mm;
    }}
    .cover .title {{
        font-family: 'DejaVu Serif', serif;
        font-size: 42pt;
        font-weight: 700;
        letter-spacing: 4pt;
        color: {COL_TEXT};
        line-height: 1.05;
        margin-bottom: 4mm;
    }}
    .cover .meta-row {{
        font-size: 10pt;
        letter-spacing: 1.4pt;
        text-transform: uppercase;
        color: #D2D8E2;
    }}
    .cover .meta-row span {{
        color: {COL_GOLD};
        margin: 0 3mm;
    }}

    /* ========== PAGE CARTE HD ========== */
    .map-page .header {{
        position: absolute;
        left: 16mm;
        top: 11mm;
        right: 16mm;
    }}
    .map-page .tag {{
        font-size: 7.5pt;
        font-weight: 700;
        letter-spacing: 2.5pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 1.5mm;
    }}
    .map-page .country-title {{
        font-family: 'DejaVu Serif', serif;
        font-size: 22pt;
        font-weight: 700;
        letter-spacing: 1pt;
        color: {COL_TEXT};
    }}
    .map-page .gold-line {{
        width: 24mm;
        height: 0.7mm;
        background: {COL_GOLD};
        margin-top: 2.5mm;
    }}
    .map-page .map-box {{
        position: absolute;
        left: 16mm;
        top: 37mm;
        width: 180mm;
        height: 156mm;
        border: 0.3mm solid {COL_BORDER};
        background: #080B10;
        overflow: hidden;
    }}
    .map-page .map-box img {{
        width: 180mm;
        height: 156mm;
        object-fit: cover;
        display: block;
    }}
    .map-page .legend {{
        position: absolute;
        left: 202mm;
        top: 37mm;
        width: 79mm;
        height: 156mm;
        background: {COL_SURFACE};
        border: 0.3mm solid {COL_BORDER};
        padding: 5.5mm 5.5mm;
        overflow: hidden;
    }}
    .map-page .legend-title {{
        font-size: 7.5pt;
        font-weight: 700;
        letter-spacing: 2pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 4.5mm;
        padding-bottom: 2.5mm;
        border-bottom: 0.25mm solid {COL_BORDER};
    }}
    .map-page .stop {{
        margin-bottom: 3.2mm;
        font-size: 8pt;
        line-height: 1.25;
    }}
    .map-page .stop-num {{
        display: inline-block;
        width: 5.2mm;
        height: 5.2mm;
        line-height: 5.2mm;
        text-align: center;
        border-radius: 50%;
        background: {COL_GOLD};
        color: {COL_BG};
        font-size: 7pt;
        font-weight: 700;
        margin-right: 2.2mm;
        vertical-align: middle;
    }}
    .map-page .stop-name {{
        color: {COL_TEXT};
        font-weight: 700;
        vertical-align: middle;
    }}
    .map-page .stop-date {{
        display: block;
        margin-left: 7.8mm;
        font-size: 6.8pt;
        color: {COL_MUTED};
    }}

    /* ========== OUVERTURE CHAPITRE SPLIT ÉDITORIAL (40/60) ========== */
    .chapter-split .left-panel {{
        position: absolute;
        left: 0; top: 0;
        width: 112mm;
        height: {PAGE_H_MM}mm;
        background: {COL_BG};
        padding: 18mm 14mm 18mm 18mm;
    }}
    .chapter-split .big-num {{
        font-family: 'DejaVu Serif', serif;
        font-size: 68pt;
        font-weight: 700;
        color: rgba(212, 165, 72, 0.16);
        line-height: 0.9;
        margin-bottom: 10mm;
    }}
    .chapter-split .chapter-tag {{
        font-size: 7.5pt;
        font-weight: 700;
        letter-spacing: 2pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 3.5mm;
    }}
    .chapter-split .chapter-title {{
        font-family: 'DejaVu Serif', serif;
        font-size: 22pt;
        font-weight: 700;
        color: {COL_TEXT};
        line-height: 1.18;
        margin-bottom: 5mm;
    }}
    .chapter-split .gold-rule {{
        width: 20mm;
        height: 0.7mm;
        background: {COL_GOLD};
        margin-bottom: 6mm;
    }}
    .chapter-split .intro {{
        font-family: 'DejaVu Serif', serif;
        font-style: italic;
        font-size: 9.8pt;
        color: #CFD6E0;
        line-height: 1.55;
    }}
    .chapter-split .subtitle-note {{
        position: absolute;
        left: 18mm;
        right: 14mm;
        bottom: 16mm;
        font-size: 7.5pt;
        letter-spacing: 1.2pt;
        text-transform: uppercase;
        color: {COL_MUTED};
        border-top: 0.2mm solid {COL_BORDER};
        padding-top: 3mm;
    }}
    .chapter-split .right-photo {{
        position: absolute;
        left: 112mm;
        top: 0;
        width: 185mm;
        height: {PAGE_H_MM}mm;
        overflow: hidden;
    }}
    .chapter-split .right-photo img {{
        width: 185mm;
        height: {PAGE_H_MM}mm;
        object-fit: cover;
        object-position: 50% 35%;
        display: block;
    }}

    /* ========== OUVERTURE CHAPITRE PLEIN CADRE (MOMENTS CLÉS ★) ========== */
    .chapter-hero .hero-image {{
        position: absolute;
        left: 0; top: 0;
        width: {PAGE_W_MM}mm;
        height: {PAGE_H_MM}mm;
        object-fit: cover;
        object-position: 50% 35%;
    }}
    .chapter-hero .scrim {{
        position: absolute;
        left: 0; top: 0;
        width: {PAGE_W_MM}mm;
        height: {PAGE_H_MM}mm;
        background: linear-gradient(
            to bottom,
            rgba(11,13,18,0.12) 0%,
            rgba(11,13,18,0.28) 48%,
            rgba(11,13,18,0.88) 82%,
            rgba(11,13,18,0.97) 100%
        );
    }}
    .chapter-hero .content {{
        position: absolute;
        left: 20mm;
        right: 20mm;
        bottom: 18mm;
    }}
    .chapter-hero .chapter-tag {{
        font-size: 8pt;
        font-weight: 700;
        letter-spacing: 2.2pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 3mm;
    }}
    .chapter-hero .chapter-title {{
        font-family: 'DejaVu Serif', serif;
        font-size: 28pt;
        font-weight: 700;
        color: {COL_TEXT};
        line-height: 1.12;
        margin-bottom: 3.5mm;
    }}
    .chapter-hero .intro {{
        font-family: 'DejaVu Serif', serif;
        font-style: italic;
        font-size: 10.5pt;
        color: #E2E7EF;
        line-height: 1.48;
        max-width: 210mm;
    }}

    /* ========== PAGES GALERIE DARK LUXURY ========== */
    .gal-header-left {{
        position: absolute;
        left: {MARGIN_X}mm;
        top: {HEADER_Y}mm;
        font-size: 7pt;
        font-weight: 700;
        letter-spacing: 1.8pt;
        text-transform: uppercase;
        color: {COL_GOLD};
    }}
    .gal-header-right {{
        position: absolute;
        right: {MARGIN_X}mm;
        top: {HEADER_Y}mm;
        font-size: 7pt;
        letter-spacing: 1.8pt;
        text-transform: uppercase;
        color: {COL_MUTED};
    }}
    .gal-rule {{
        position: absolute;
        left: {MARGIN_X}mm;
        right: {MARGIN_X}mm;
        top: 13mm;
        height: 0.2mm;
        background: {COL_BORDER};
    }}
    .slot {{
        position: absolute;
        overflow: hidden;
        background: #06080C;
        border: 0.2mm solid rgba(255, 255, 255, 0.08);
    }}
    .slot.noborder {{
        border: none;
    }}
    .slot img {{
        display: block;
    }}
    .gal-footer-caption {{
        position: absolute;
        left: {MARGIN_X}mm;
        right: 34mm;
        bottom: 5.5mm;
        font-family: 'DejaVu Serif', serif;
        font-style: italic;
        font-size: 7.5pt;
        color: {COL_MUTED};
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .gal-page-num {{
        position: absolute;
        right: {MARGIN_X}mm;
        bottom: 5.5mm;
        font-size: 7.5pt;
        letter-spacing: 1.5pt;
        color: {COL_GOLD};
        font-weight: 700;
    }}

    /* ========== PLEINE PAGE PLEIN BORD (FULL-BLEED) ========== */
    .full-bleed-caption {{
        position: absolute;
        left: 14mm;
        bottom: 10mm;
        background: rgba(11, 13, 18, 0.72);
        border-left: 0.9mm solid {COL_GOLD};
        padding: 2.2mm 4.5mm;
        font-family: 'DejaVu Serif', serif;
        font-style: italic;
        font-size: 8.5pt;
        color: #E8EDF4;
    }}
    .full-bleed-num {{
        position: absolute;
        right: 12mm;
        bottom: 10mm;
        background: rgba(11, 13, 18, 0.72);
        padding: 1.8mm 3mm;
        font-size: 7.5pt;
        font-weight: 700;
        letter-spacing: 1.2pt;
        color: {COL_GOLD};
    }}

    /* ========== SPLIT MAGAZINE ASYMÉTRIQUE (65/35) ========== */
    .mag-aside {{
        position: absolute;
        left: 204mm;
        top: 118mm;
        width: 79mm;
    }}
    .mag-aside .aside-rule {{
        width: 16mm;
        height: 0.7mm;
        background: {COL_GOLD};
        margin-bottom: 3.5mm;
    }}
    .mag-aside .aside-place {{
        font-family: 'DejaVu Serif', serif;
        font-size: 13pt;
        font-weight: 700;
        color: {COL_TEXT};
        line-height: 1.2;
        margin-bottom: 2mm;
    }}
    .mag-aside .aside-date {{
        font-size: 7.5pt;
        letter-spacing: 1.4pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 3mm;
    }}
    .mag-aside .aside-chapter {{
        font-family: 'DejaVu Serif', serif;
        font-style: italic;
        font-size: 8.5pt;
        color: {COL_MUTED};
        line-height: 1.45;
    }}

    /* ========== CLÔTURE ========== */
    .closing .frame-line {{
        position: absolute;
        left: 14mm; top: 14mm; right: 14mm; bottom: 14mm;
        border: 0.25mm solid rgba(212, 165, 72, 0.28);
    }}
    .closing .box {{
        position: absolute;
        left: 30mm; right: 30mm; top: 76mm;
        text-align: center;
    }}
    .closing .gold-line {{
        width: 30mm;
        height: 0.7mm;
        background: {COL_GOLD};
        margin: 0 auto 7mm auto;
    }}
    .closing .country-title {{
        font-family: 'DejaVu Serif', serif;
        font-size: 32pt;
        font-weight: 700;
        letter-spacing: 4pt;
        color: {COL_TEXT};
        margin-bottom: 4mm;
    }}
    .closing .period {{
        font-size: 10pt;
        letter-spacing: 2pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 4mm;
    }}
    .closing .stats {{
        font-size: 9pt;
        color: {COL_MUTED};
        letter-spacing: 0.6pt;
    }}
    """


def _gallery_page_html(
    country_name: str,
    ch_title: str,
    inner_blocks: str,
    footer_caption: str,
    page_num: int,
) -> str:
    return f"""
    <div class="page">
        <div class="gal-header-left">{_esc(ch_title)}</div>
        <div class="gal-header-right">{_esc(country_name)}</div>
        <div class="gal-rule"></div>
        {inner_blocks}
        <div class="gal-footer-caption">{_esc(footer_caption)}</div>
        <div class="gal-page-num">{page_num:02d}</div>
    </div>
    """


def _pick_best_hero(rows: list[dict[str, Any]], img_dims: dict[int, tuple[int, int]]) -> int:
    best_idx = 0
    best_key = (-1, -1.0)
    for i, r in enumerate(rows):
        land = 1 if _is_landscape(r, img_dims) else 0
        score = float(r.get("ai_score") or r.get("quality_score") or 50.0) + (30.0 if r.get("is_favorite") else 0.0)
        key = (land, score)
        if key > best_key:
            best_key = key
            best_idx = i
    return best_idx


def _build_clean_chapters(
    rows: list[dict[str, Any]],
    highlights: list[dict[str, Any]] | None = None,
    min_chapter_photos: int = 4,
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Regroupe les photos en chapitres cohérents sans fragmentation ni micro-chapitres vides."""
    # 1. Regrouper par libellé dans l'ordre de première apparition (évite les allers-retours Ubud -> A -> Ubud)
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for r in rows:
        lbl = _chapter_label(r, highlights)
        if lbl not in grouped:
            grouped[lbl] = []
            order.append(lbl)
        grouped[lbl].append(r)

    raw_chapters = [(lbl, grouped[lbl]) for lbl in order]
    if len(raw_chapters) <= 1:
        return raw_chapters

    # 2. Fusionner les micro-chapitres (< min_chapter_photos, hors Moments Clés ★) dans le chapitre voisin
    merged: list[tuple[str, list[dict[str, Any]]]] = []
    for lbl, items in raw_chapters:
        is_hl = lbl.startswith("★ ")
        if not is_hl and len(items) < min_chapter_photos and merged and not merged[-1][0].startswith("★ "):
            merged[-1][1].extend(items)
        else:
            merged.append((lbl, list(items)))

    # Si le tout premier chapitre est trop petit et suivi d'un chapitre normal, le fusionner dans le suivant
    if len(merged) >= 2 and not merged[0][0].startswith("★ ") and len(merged[0][1]) < min_chapter_photos:
        if not merged[1][0].startswith("★ "):
            merged[1] = (merged[1][0], merged[0][1] + merged[1][1])
            merged.pop(0)

    return merged


def _display_chapter_parts(ch_title: str) -> tuple[str, str]:
    """Sépare un titre interne ('2023-06 · Ubud' ou '★ 7 Juillet 2023 — Anniversaire de Célian') en (date_label, titre_propre)."""
    if ch_title.startswith("★ "):
        body = ch_title[2:].strip()
        if " — " in body:
            d_part, t_part = body.split(" — ", 1)
            return d_part.strip(), t_part.strip()
        return "", body
    if " · " in ch_title:
        ym, place = ch_title.split(" · ", 1)
        if len(ym) == 7 and ym[4] == "-" and ym[5:7] in MONTHS_FR:
            return f"{MONTHS_FR[ym[5:7]]} {ym[:4]}", place.strip()
        return ym.strip(), place.strip()
    return "", ch_title.strip()


def _render_planned_page(
    layout: str,
    page_rows: list[dict[str, Any]],
    caption: str,
    country_name: str,
    ch_title: str,
    img_uris: dict[int, str],
    img_dims: dict[int, tuple[int, int]],
    page_num: int,
) -> str:
    """Rend une page selon un gabarit décidé par Gemini Pro (avec légende éditoriale sur mesure)."""
    cap_final = caption or _footer_captions(page_rows)
    if layout == "full_bleed" and len(page_rows) == 1:
        r0 = page_rows[0]
        if _is_portrait(r0, img_dims):
            slot = _render_slot(r0, 0.0, 0.0, 192.0, PAGE_H_MM, img_uris, img_dims, allow_cover=False, border=False)
            place = r0.get("city_name") or r0.get("step_name") or country_name
            d_fr = _format_date_fr(r0.get("taken_at")) if r0.get("taken_source") in ("exif", "filename") else ""
            aside = (
                f'<div class="mag-aside">'
                f'<div class="aside-rule"></div>'
                f'<div class="aside-place">{_esc(place)}</div>'
                + (f'<div class="aside-date">{_esc(d_fr)}</div>' if d_fr else "")
                + f'<div class="aside-chapter">{_esc(cap_final)}</div>'
                f"</div>"
                f'<div class="gal-page-num">{page_num:02d}</div>'
            )
            return f'<div class="page">{slot}{aside}</div>'
        slot = _render_slot(r0, 0.0, 0.0, PAGE_W_MM, PAGE_H_MM, img_uris, img_dims, allow_cover=True, border=False)
        star = "★ " if r0.get("is_favorite") else ""
        cap_html = f'<div class="full-bleed-caption">{_esc(star + cap_final)}</div>' if cap_final else ""
        return f'<div class="page">{slot}{cap_html}<div class="full-bleed-num">{page_num:02d}</div></div>'

    if layout == "diptyque" and len(page_rows) == 2:
        col_w = (CONTENT_W - GUTTER) / 2.0
        both_land = _is_landscape(page_rows[0], img_dims) and _is_landscape(page_rows[1], img_dims)
        box_h = 100.0 if both_land else CONTENT_H
        box_y = CONTENT_TOP + (CONTENT_H - box_h) / 2.0
        s0 = _render_slot(page_rows[0], MARGIN_X, box_y, col_w, box_h, img_uris, img_dims)
        s1 = _render_slot(page_rows[1], MARGIN_X + col_w + GUTTER, box_y, col_w, box_h, img_uris, img_dims)
        return _gallery_page_html(country_name, ch_title, s0 + s1, cap_final, page_num)

    if layout in ("triptyque_left", "triptyque_right") and len(page_rows) == 3:
        big_row, s_row1, s_row2 = page_rows[0], page_rows[1], page_rows[2]
        big_w = 148.0 if _is_portrait(big_row, img_dims) else 160.0
        small_w = CONTENT_W - big_w - GUTTER
        small_h = (CONTENT_H - GUTTER) / 2.0
        if layout == "triptyque_left":
            s_big = _render_slot(big_row, MARGIN_X, CONTENT_TOP, big_w, CONTENT_H, img_uris, img_dims)
            rx = MARGIN_X + big_w + GUTTER
            s1 = _render_slot(s_row1, rx, CONTENT_TOP, small_w, small_h, img_uris, img_dims)
            s2 = _render_slot(s_row2, rx, CONTENT_TOP + small_h + GUTTER, small_w, small_h, img_uris, img_dims)
        else:
            s1 = _render_slot(s_row1, MARGIN_X, CONTENT_TOP, small_w, small_h, img_uris, img_dims)
            s2 = _render_slot(s_row2, MARGIN_X, CONTENT_TOP + small_h + GUTTER, small_w, small_h, img_uris, img_dims)
            s_big = _render_slot(big_row, MARGIN_X + small_w + GUTTER, CONTENT_TOP, big_w, CONTENT_H, img_uris, img_dims)
        return _gallery_page_html(country_name, ch_title, s_big + s1 + s2, cap_final, page_num)

    # Fallback / Quad (jusqu'à 4 photos)
    cell_w = (CONTENT_W - GUTTER) / 2.0
    cell_h = (CONTENT_H - GUTTER) / 2.0
    coords = [
        (MARGIN_X, CONTENT_TOP),
        (MARGIN_X + cell_w + GUTTER, CONTENT_TOP),
        (MARGIN_X, CONTENT_TOP + cell_h + GUTTER),
        (MARGIN_X + cell_w + GUTTER, CONTENT_TOP + cell_h + GUTTER),
    ]
    blocks = "".join(
        _render_slot(page_rows[k], cx, cy, cell_w, cell_h, img_uris, img_dims)
        for k, (cx, cy) in enumerate(coords)
        if k < len(page_rows)
    )
    return _gallery_page_html(country_name, ch_title, blocks, cap_final, page_num)


def _build_html(
    country_name: str,
    period_str: str,
    chapters: list[tuple[str, list[dict[str, Any]]]],
    img_uris: dict[int, str],
    img_dims: dict[int, tuple[int, int]],
    map_data_uri: str | None,
    stops: list[dict[str, Any]],
    chapter_plans: dict[str, dict[str, Any]],
) -> tuple[str, int]:
    """Construit le document HTML complet Dark Luxury et retourne (html, nb_pages_exact)."""
    css = _build_css()
    pages_html: list[str] = []
    all_rows = [r for _, items in chapters for r in items]

    # ---------- 1. Couverture Collector ----------
    cover_img = ""
    if all_rows:
        cover_row = all_rows[_pick_best_hero(all_rows, img_dims)]
        cover_uri = img_uris.get(int(cover_row["fileid"]), "")
        if cover_uri:
            cover_img = f'<img class="bg-image" src="{cover_uri}" alt="">'

    pages_html.append(f"""
    <div class="page cover">
        {cover_img}
        <div class="scrim"></div>
        <div class="frame-line"></div>
        <div class="top-tag">Carnet de Voyage &nbsp;·&nbsp; Édition Collector</div>
        <div class="gold-bar"></div>
        <div class="content">
            <div class="title">{_esc(country_name.upper())}</div>
            <div class="meta-row">
                {_esc(period_str)}<span>·</span>{len(chapters)} chapitres<span>·</span>{len(all_rows)} photographies
            </div>
        </div>
    </div>
    """)

    # ---------- 2. Carte Satellite HD & Parcours ----------
    map_img_html = f'<img src="{map_data_uri}" alt="">' if map_data_uri else ""
    stops_html = ""
    if stops:
        for s in stops[:12]:
            d_label = _format_date_fr(s.get("start_date"))
            stops_html += (
                f'<div class="stop">'
                f'<span class="stop-num">{_esc(str(s["num"]))}</span>'
                f'<span class="stop-name">{_esc(str(s["name"])[:24])}</span>'
                + (f'<span class="stop-date">{_esc(d_label)}</span>' if d_label else "")
                + "</div>"
            )
    else:
        for idx, (ch_name, items) in enumerate(chapters[:12], start=1):
            stops_html += (
                f'<div class="stop">'
                f'<span class="stop-num">{idx:02d}</span>'
                f'<span class="stop-name">{_esc(ch_name[:24])}</span>'
                f'<span class="stop-date">{len(items)} photos</span>'
                f"</div>"
            )

    pages_html.append(f"""
    <div class="page map-page">
        <div class="header">
            <div class="tag">Itinéraire du Voyage</div>
            <div class="country-title">{_esc(country_name)}</div>
            <div class="gold-line"></div>
        </div>
        <div class="map-box">{map_img_html}</div>
        <div class="legend">
            <div class="legend-title">Étapes du Parcours</div>
            {stops_html}
        </div>
    </div>
    """)

    # ---------- 3. Chapitres & Galeries ----------
    page_num = 2
    last_was_chapter_open = False
    for ch_idx, (ch_title, ch_rows) in enumerate(chapters, start=1):
        is_special_hl = ch_title.startswith("★ ")
        plan = chapter_plans.get(ch_title) or {}
        working_rows = list(ch_rows)
        date_lbl, display_title = _display_chapter_parts(ch_title)
        header_title = f"★ {display_title}" if is_special_hl else display_title

        # Ouverture de chapitre UNIQUEMENT si assez de photos pour avoir une vraie galerie derrière
        # et JAMAIS deux ouvertures de chapitre consécutives !
        can_open = (len(working_rows) >= 4 or (is_special_hl and len(working_rows) >= 2)) and not last_was_chapter_open
        if can_open:
            planned_hero_fid = plan.get("hero_fileid")
            h_idx = next(
                (i for i, rr in enumerate(working_rows) if int(rr["fileid"]) == planned_hero_fid),
                _pick_best_hero(working_rows, img_dims),
            )
            hero = working_rows.pop(h_idx)
            hero_uri = img_uris.get(int(hero["fileid"]), "")
            intro_text = plan.get("intro") or ""
            subtitle_text = plan.get("subtitle") or _caption_for(hero)
            hero_caption = plan.get("hero_caption") or _caption_for(hero)

            if is_special_hl:
                hero_img = f'<img class="hero-image" src="{hero_uri}" alt="">' if hero_uri else ""
                tag_line = f"★ Moment Clé · {date_lbl}" if date_lbl else f"★ Moment Clé · Chapitre {ch_idx:02d}"
                if plan.get("subtitle"):
                    tag_line += f" — {plan['subtitle'].upper()}"
                pages_html.append(f"""
                <div class="page chapter-hero">
                    {hero_img}
                    <div class="scrim"></div>
                    <div class="content">
                        <div class="chapter-tag">{_esc(tag_line)}</div>
                        <div class="chapter-title">{_esc(display_title)}</div>
                        {f'<div class="intro">{_esc(intro_text)}</div>' if intro_text else ''}
                    </div>
                </div>
                """)
            else:
                hero_img = f'<img src="{hero_uri}" alt="">' if hero_uri else ""
                tag_meta = f"Chapitre {ch_idx:02d} · {date_lbl}" if date_lbl else f"Chapitre {ch_idx:02d} · {country_name}"
                pages_html.append(f"""
                <div class="page chapter-split">
                    <div class="left-panel">
                        <div class="big-num">{ch_idx:02d}</div>
                        <div class="chapter-tag">{_esc(tag_meta)}</div>
                        <div class="chapter-title">{_esc(display_title)}</div>
                        <div class="gold-rule"></div>
                        {f'<div class="intro">{_esc(intro_text)}</div>' if intro_text else ''}
                        <div class="subtitle-note">{_esc(hero_caption or subtitle_text)}</div>
                    </div>
                    <div class="right-photo">{hero_img}</div>
                </div>
                """)
            page_num += 1
            last_was_chapter_open = True

        # 3a. Pages conçues par le Directeur Artistique Gemini Pro (si storyboard disponible)
        planned_pages = plan.get("pages") or []
        if planned_pages:
            row_by_fid = {int(r["fileid"]): r for r in working_rows}
            used_fids: set[int] = set()
            for pg in planned_pages:
                p_rows = [row_by_fid[fid] for fid in pg.get("fileids", []) if fid in row_by_fid and fid not in used_fids]
                if not p_rows:
                    continue
                for pr in p_rows:
                    used_fids.add(int(pr["fileid"]))
                page_num += 1
                last_was_chapter_open = False
                pages_html.append(
                    _render_planned_page(
                        pg.get("layout", "diptyque"),
                        p_rows,
                        pg.get("caption", ""),
                        country_name,
                        header_title,
                        img_uris,
                        img_dims,
                        page_num,
                    )
                )
            # Garder seulement les favoris ou Moments Clés éventuellement non placés par le storyboard
            working_rows = [
                r for r in working_rows
                if int(r["fileid"]) not in used_fids and (r.get("is_favorite") or is_special_hl)
            ]

        # 3b. Pages de galerie automatiques (repli si pas de storyboard Gemini ou reliquat favoris/moments clés)
        idx = 0
        n = len(working_rows)
        layout_cycle = 0
        while idx < n:
            last_was_chapter_open = False
            rem = n - idx
            r0 = working_rows[idx]
            page_num += 1

            if (rem == 1 and _is_landscape(r0, img_dims)) or (
                r0.get("is_favorite") and _is_landscape(r0, img_dims)
            ) or (layout_cycle % 5 == 3 and _is_landscape(r0, img_dims) and rem >= 4):
                pages_html.append(
                    _render_planned_page("full_bleed", [r0], "", country_name, header_title, img_uris, img_dims, page_num)
                )
                idx += 1
            elif rem == 1:
                pages_html.append(
                    _render_planned_page("full_bleed", [r0], "", country_name, header_title, img_uris, img_dims, page_num)
                )
                idx += 1
            elif rem == 2 or (layout_cycle % 4 == 0 and rem >= 2) or (
                rem >= 2 and _is_portrait(working_rows[idx], img_dims) and _is_portrait(working_rows[idx + 1], img_dims)
            ):
                pages_html.append(
                    _render_planned_page("diptyque", working_rows[idx: idx + 2], "", country_name, header_title, img_uris, img_dims, page_num)
                )
                idx += 2
            elif rem == 3 or (layout_cycle % 4 in (1, 2) and rem >= 3):
                trio = [working_rows[idx], working_rows[idx + 1], working_rows[idx + 2]]
                p_idx = next((k for k, rr in enumerate(trio) if _is_portrait(rr, img_dims)), 0)
                ordered_trio = [trio[p_idx]] + [rr for k, rr in enumerate(trio) if k != p_idx]
                ly = "triptyque_left" if layout_cycle % 2 == 0 else "triptyque_right"
                pages_html.append(
                    _render_planned_page(ly, ordered_trio, "", country_name, header_title, img_uris, img_dims, page_num)
                )
                idx += 3
            else:
                quad = working_rows[idx: idx + 4]
                pages_html.append(
                    _render_planned_page("quad", quad, "", country_name, header_title, img_uris, img_dims, page_num)
                )
                idx += len(quad)

            layout_cycle += 1

    # ---------- 4. Page de Clôture Collector ----------
    page_num += 1
    pages_html.append(f"""
    <div class="page closing">
        <div class="frame-line"></div>
        <div class="box">
            <div class="gold-line"></div>
            <div class="country-title">{_esc(country_name.upper())}</div>
            <div class="period">{_esc(period_str)}</div>
            <div class="stats">
                {len(all_rows)} photographies sélectionnées &nbsp;·&nbsp; {len(chapters)} chapitres &nbsp;·&nbsp; {page_num} pages
            </div>
        </div>
    </div>
    """)

    html_doc = f"""<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="utf-8">
    <title>Livre Photo — {_esc(country_name)}</title>
    <style>{css}</style>
</head>
<body>
    {''.join(pages_html)}
</body>
</html>"""
    return html_doc, page_num


def build_country_pdf_pro(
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
    """Construit le Livre Photo PDF Édition Pro Dark Luxury (HTML/CSS → WeasyPrint) et renvoie le nombre de pages."""
    try:
        from weasyprint import HTML
    except ImportError:
        log.error("WeasyPrint n'est pas installé. pip install weasyprint")
        return 0

    rows = [r for r in selected_rows if int(r["fileid"]) in img_map]
    if not rows:
        return 0
    step_descriptions = step_descriptions or {}

    chapters = _build_clean_chapters(rows, highlights=highlights, min_chapter_photos=4)

    period_str = _format_period_fr(
        [r.get("taken_at") or "" for r in rows if r.get("taken_source") in ("exif", "filename")]
    )

    map_data_uri = None
    stops: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="map_hd_pro_") as mtmp:
        map_png = Path(mtmp) / "map_hd.png"
        stops = render_country_map_hd(
            rows,
            map_png,
            polarsteps_steps=polarsteps_steps,
            polarsteps_trace=polarsteps_trace,
            offline_fallback=offline_map,
        )
        if map_png.exists():
            map_data_uri = _png_to_data_uri(map_png)

    img_uris: dict[int, str] = {}
    img_dims: dict[int, tuple[int, int]] = {}
    for fid, p in img_map.items():
        asset = _prepare_image_asset(p)
        if asset is not None:
            uri, w, h = asset
            img_uris[fid] = uri
            img_dims[fid] = (w, h)

    # Storyboard, mise en page & rédaction éditoriale conçus par Gemini Pro (gracieux si pas de clé)
    chapter_plans = plan_chapter_layouts_gemini(
        country_name=country_name,
        chapters=chapters,
        img_map=img_map,
        img_dims=img_dims,
        step_descriptions=step_descriptions,
    )

    html_doc, total_pages = _build_html(
        country_name=country_name,
        period_str=period_str,
        chapters=chapters,
        img_uris=img_uris,
        img_dims=img_dims,
        map_data_uri=map_data_uri,
        stops=stops,
        chapter_plans=chapter_plans,
    )

    HTML(string=html_doc, base_url="").write_pdf(str(output_pdf))
    return total_pages


def build_books_for_countries_pro(
    db: StateDB,
    pc: PCloudClient,
    pcloud_host: str,
    target_per_country: int = 180,
    only_country: str | None = None,
    geo: GeoEngine | None = None,
    image_fetcher: Any | None = None,
    offline_map: bool = False,
    highlights: list[dict[str, Any]] | None = None,
    work_dir: str = "/_Tri_Polarsteps_Bot/_bot",
) -> list[dict[str, Any]]:
    """Génère le dossier Best-of + le Livre Photo PDF Pro pour chaque pays."""
    geo = geo or get_geo_engine()
    publink_code = db.get_meta("pcloud_publink_code")
    if not publink_code and image_fetcher is None:
        raise RuntimeError("Aucun lien public Albums_V2 disponible pour télécharger les images du livre.")

    from .ai_curator import curate_country_photos_ai
    from .book_builder import _download_book_images

    active_highlights = _load_pcloud_highlights(pc, work_dir, highlights)
    favorite_names = _load_pcloud_favorites(pc, work_dir)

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
        selected = curate_country_photos_ai(
            crows,
            target_count=target_per_country,
            pcloud_host=pcloud_host,
            publink_code=publink_code if image_fetcher is None else None,
            highlights=active_highlights,
            favorite_names=favorite_names,
        )
        log.info("Livre Photo Pro %s : %d photo(s) sélectionnée(s) sur %d", cname, len(selected), len(crows))

        with tempfile.TemporaryDirectory(prefix="book_imgs_pro_") as tmp:
            if image_fetcher is not None:
                img_map = image_fetcher(selected, Path(tmp))
            else:
                img_map = _download_book_images(selected, pcloud_host, publink_code or "", Path(tmp))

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
                except Exception as exc:
                    log.warning("Échec copie Best-of %s : %s", fname, exc)

            pdf_name = f"{safe_country}_Livre_Photo.pdf"
            real_pdf_dir, pdf_folder_id = pc.ensure_folder(country_dir)

            output_pdf = Path(tmp) / pdf_name
            pages = build_country_pdf_pro(
                country_name=cname,
                country_code=country_code,
                selected_rows=selected,
                img_map=img_map,
                output_pdf=output_pdf,
                geo=geo,
                step_descriptions=step_descriptions,
                polarsteps_steps=all_steps,
                polarsteps_trace=all_trace,
                highlights=active_highlights,
                offline_map=offline_map,
            )

            if output_pdf.exists():
                pdf_size_mb = round(output_pdf.stat().st_size / (1024 * 1024), 2)
                try:
                    pc.upload_file(str(output_pdf), pdf_folder_id, pdf_name)
                    log.info("PDF Pro uploadé : %s (%.2f Mo, %d pages)", pdf_name, pdf_size_mb, pages)
                except Exception as exc:
                    log.warning("Échec upload PDF %s : %s", pdf_name, exc)
                    pdf_size_mb = 0
                    pages = 0
            else:
                pdf_size_mb = 0
                pages = 0

            results.append({
                "country": cname,
                "selected": len(selected),
                "total_in_country": len(crows),
                "pdf_pages": pages,
                "pdf_size_mb": pdf_size_mb,
                "copied_bestof": copied_bestof,
            })

    return results


def _load_pcloud_favorites(pc: PCloudClient, work_dir: str) -> set[str]:
    """Lit les ★ Favoris exportés depuis la page web."""
    import csv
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
    import yaml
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
