"""Générateur de Livres Photo Pro — Édition Galerie HTML/CSS (WeasyPrint).

Rendu de niveau éditeur de beaux livres (style National Geographic / Taschen / Atelier Rosemood) :
- Format A4 paysage exact (297 mm × 210 mm)
- Couverture, carte satellite HD et ouvertures de chapitres en mode cinéma sombre (#0F141C)
- Pages galerie sur papier ivoire chaud (#FAF8F4) avec marges généreuses et typographie soignée
- Mise en page magazine variée calculée au millimètre près en positionnement absolu (zéro bug Flexbox/Grid) :
  * Pleine page galerie, Diptyque côte à côte, Triptyque gauche, Triptyque droite, Focus éditorial, Grille 2×2 aérée
- Choix automatique du gabarit selon l'orientation réelle (portrait vs paysage) de chaque photo
- Zéro rognage de visage, zéro bande noire, rotation EXIF corrigée automatiquement
- Images embarquées en base64 (évite tout problème de fichiers temporaires)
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

from .ai_curator import generate_chapter_editorials_gemini, match_highlight
from .db import StateDB
from .geo import GeoEngine, get_geo_engine, normalize_text
from .map_renderer import render_country_map_hd
from .pcloud import PCloudClient

log = logging.getLogger("book_pdf_pro")

# Dimensions exactes A4 paysage en millimètres
PAGE_W_MM = 297.0
PAGE_H_MM = 210.0

# Marges & zone utile des pages galerie (en mm)
MARGIN_X = 16.0
HEADER_Y = 9.0
HEADER_LINE_Y = 15.5
CONTENT_TOP = 20.5
CONTENT_BOTTOM = 194.5
CONTENT_W = PAGE_W_MM - 2 * MARGIN_X          # 265.0 mm
CONTENT_H = CONTENT_BOTTOM - CONTENT_TOP      # 174.0 mm
CAPTION_H = 5.5                               # Hauteur réservée sous chaque photo pour sa légende
GUTTER = 7.0                                  # Gouttière entre photos

# Palette éditoriale
COL_DARK_BG = "#0F141C"
COL_DARK_SURFACE = "#171F2C"
COL_DARK_BORDER = "#2B384C"
COL_DARK_TEXT = "#F5F7FA"
COL_DARK_MUTED = "#A6B1C2"

COL_PAPER = "#FAF8F4"       # Papier ivoire chaud (beau livre imprimé)
COL_INK = "#1B2028"         # Encre charbon
COL_MUTED = "#646E7D"       # Gris ardoise pour légendes et folios
COL_RULE = "#DDD7CC"        # Filet papier subtil
COL_GOLD = "#C5933E"        # Or éditorial
COL_GOLD_DARK = "#9E7022"   # Or lisible sur fond ivoire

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


def _prepare_image_asset(path: Path, max_side: int = 1800, quality: int = 86) -> tuple[str, int, int] | None:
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


def _fit_rect(
    x: float,
    y: float,
    box_w: float,
    box_h: float,
    img_ratio: float,
    align_v: str = "center",
    align_h: str = "center",
) -> tuple[float, float, float, float]:
    """Calcule le rectangle exact (dx, dy, dw, dh) en mm pour afficher l'image sans rognage ni déformation."""
    box_ratio = box_w / max(0.1, box_h)
    if img_ratio >= box_ratio:
        dw = box_w
        dh = dw / max(0.1, img_ratio)
    else:
        dh = box_h
        dw = dh * img_ratio

    if align_h == "left":
        dx = x
    elif align_h == "right":
        dx = x + (box_w - dw)
    else:
        dx = x + (box_w - dw) / 2.0

    if align_v == "top":
        dy = y
    elif align_v == "bottom":
        dy = y + (box_h - dh)
    else:
        dy = y + (box_h - dh) / 2.0

    return dx, dy, dw, dh


def _render_photo_block(
    row: dict[str, Any],
    x: float,
    y: float,
    box_w: float,
    box_h: float,
    img_uris: dict[int, str],
    img_dims: dict[int, tuple[int, int]],
    align_v: str = "center",
    align_h: str = "center",
    show_caption: bool = True,
) -> str:
    """Rend une photo positionnée au millimètre près + sa légende propre en dessous (jamais sur le sujet)."""
    fid = int(row["fileid"])
    uri = img_uris.get(fid, "")
    if not uri:
        return ""
    img_box_h = box_h - (CAPTION_H if show_caption else 0.0)
    dx, dy, dw, dh = _fit_rect(x, y, box_w, img_box_h, _ratio(row, img_dims), align_v=align_v, align_h=align_h)

    fav_star = "★ " if row.get("is_favorite") else ""
    cap_txt = _esc(f"{fav_star}{_caption_for(row)}") if show_caption else ""
    cap_html = ""
    if show_caption and cap_txt:
        cap_y = dy + dh + 1.6
        cap_html = (
            f'<div class="photo-caption" style="left:{dx:.2f}mm;top:{cap_y:.2f}mm;width:{dw:.2f}mm;">'
            f"{cap_txt}</div>"
        )

    return (
        f'<div class="photo-frame" style="left:{dx:.2f}mm;top:{dy:.2f}mm;width:{dw:.2f}mm;height:{dh:.2f}mm;">'
        f'<img src="{uri}" style="width:{dw:.2f}mm;height:{dh:.2f}mm;" alt="">'
        f"</div>{cap_html}"
    )


# ------------------------------------------------------------------ CSS A4 Paysage

def _build_css() -> str:
    return f"""
    @page {{
        size: {PAGE_W_MM}mm {PAGE_H_MM}mm;
        margin: 0;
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
        color: {COL_INK};
        background: {COL_PAPER};
    }}

    .page {{
        width: {PAGE_W_MM}mm;
        height: {PAGE_H_MM}mm;
        position: relative;
        overflow: hidden;
        page-break-after: always;
    }}
    .page:last-child {{
        page-break-after: avoid;
    }}

    /* ========== COUVERTURE ========== */
    .cover {{
        background: {COL_DARK_BG};
        color: {COL_DARK_TEXT};
    }}
    .cover .bg-image {{
        position: absolute;
        left: 0; top: 0;
        width: {PAGE_W_MM}mm;
        height: {PAGE_H_MM}mm;
        object-fit: cover;
    }}
    .cover .scrim {{
        position: absolute;
        left: 0; top: 0;
        width: {PAGE_W_MM}mm;
        height: {PAGE_H_MM}mm;
        background: linear-gradient(
            to bottom,
            rgba(15,20,28,0.12) 0%,
            rgba(15,20,28,0.28) 42%,
            rgba(15,20,28,0.86) 80%,
            rgba(15,20,28,0.96) 100%
        );
    }}
    .cover .gold-bar {{
        position: absolute;
        left: 20mm;
        bottom: 22mm;
        width: 2.2mm;
        height: 44mm;
        background: {COL_GOLD};
    }}
    .cover .content {{
        position: absolute;
        left: 28mm;
        right: 22mm;
        bottom: 21mm;
    }}
    .cover .tag {{
        font-size: 9pt;
        font-weight: 700;
        letter-spacing: 2.5pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 4mm;
    }}
    .cover .title {{
        font-family: 'DejaVu Serif', serif;
        font-size: 40pt;
        font-weight: 700;
        letter-spacing: 1.5pt;
        color: {COL_DARK_TEXT};
        line-height: 1.08;
        margin-bottom: 4mm;
    }}
    .cover .subtitle {{
        font-size: 11pt;
        color: #D6DEE8;
        line-height: 1.5;
    }}

    /* ========== PAGE CARTE HD ========== */
    .map-page {{
        background: {COL_DARK_BG};
        color: {COL_DARK_TEXT};
    }}
    .map-page .header {{
        position: absolute;
        left: 16mm;
        top: 11mm;
        right: 16mm;
    }}
    .map-page .tag {{
        font-size: 8pt;
        font-weight: 700;
        letter-spacing: 2pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 1.5mm;
    }}
    .map-page .country-title {{
        font-family: 'DejaVu Serif', serif;
        font-size: 22pt;
        font-weight: 700;
        color: {COL_DARK_TEXT};
        line-height: 1.15;
    }}
    .map-page .gold-line {{
        width: 28mm;
        height: 0.9mm;
        background: {COL_GOLD};
        margin-top: 2.5mm;
    }}
    .map-page .map-box {{
        position: absolute;
        left: 16mm;
        top: 38mm;
        width: 178mm;
        height: 154mm;
        border: 0.3mm solid {COL_DARK_BORDER};
        background: #0B121B;
        overflow: hidden;
    }}
    .map-page .map-box img {{
        width: 178mm;
        height: 154mm;
        object-fit: cover;
        display: block;
    }}
    .map-page .legend {{
        position: absolute;
        left: 201mm;
        top: 38mm;
        width: 80mm;
        height: 154mm;
        background: {COL_DARK_SURFACE};
        border: 0.3mm solid {COL_DARK_BORDER};
        border-radius: 2mm;
        padding: 5.5mm 5mm;
        overflow: hidden;
    }}
    .map-page .legend-title {{
        font-size: 8pt;
        font-weight: 700;
        letter-spacing: 1.5pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 4mm;
        padding-bottom: 2mm;
        border-bottom: 0.25mm solid {COL_DARK_BORDER};
    }}
    .map-page .stop {{
        margin-bottom: 3mm;
        font-size: 8pt;
        line-height: 1.25;
        overflow: hidden;
    }}
    .map-page .stop-num {{
        display: inline-block;
        width: 5.2mm;
        height: 5.2mm;
        line-height: 5.2mm;
        text-align: center;
        border-radius: 50%;
        background: {COL_GOLD};
        color: {COL_DARK_BG};
        font-size: 7pt;
        font-weight: 700;
        margin-right: 2.2mm;
        vertical-align: middle;
    }}
    .map-page .stop-name {{
        color: {COL_DARK_TEXT};
        font-weight: 700;
        vertical-align: middle;
    }}
    .map-page .stop-date {{
        display: block;
        margin-left: 7.8mm;
        font-size: 7pt;
        color: {COL_DARK_MUTED};
    }}

    /* ========== OUVERTURE DE CHAPITRE ========== */
    .chapter-open {{
        background: {COL_DARK_BG};
        color: {COL_DARK_TEXT};
    }}
    .chapter-open .hero-image {{
        position: absolute;
        left: 0; top: 0;
        width: {PAGE_W_MM}mm;
        height: {PAGE_H_MM}mm;
        object-fit: cover;
    }}
    .chapter-open .scrim {{
        position: absolute;
        left: 0; top: 0;
        width: {PAGE_W_MM}mm;
        height: {PAGE_H_MM}mm;
        background: linear-gradient(
            to bottom,
            rgba(15,20,28,0.10) 0%,
            rgba(15,20,28,0.32) 48%,
            rgba(15,20,28,0.88) 82%,
            rgba(15,20,28,0.97) 100%
        );
    }}
    .chapter-open .content {{
        position: absolute;
        left: 20mm;
        right: 20mm;
        bottom: 18mm;
    }}
    .chapter-open .chapter-tag {{
        font-size: 8.5pt;
        font-weight: 700;
        letter-spacing: 1.8pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 3mm;
    }}
    .chapter-open .chapter-title {{
        font-family: 'DejaVu Serif', serif;
        font-size: 27pt;
        font-weight: 700;
        color: {COL_DARK_TEXT};
        line-height: 1.12;
        margin-bottom: 3.5mm;
    }}
    .chapter-open .intro {{
        font-family: 'DejaVu Serif', serif;
        font-size: 10.5pt;
        font-style: italic;
        color: #E2E8F0;
        line-height: 1.48;
        max-width: 215mm;
    }}
    .chapter-open .hero-caption {{
        position: absolute;
        right: 16mm;
        top: 12mm;
        background: rgba(15, 20, 28, 0.65);
        color: #E8EDF4;
        padding: 1.8mm 3.5mm;
        border-left: 0.8mm solid {COL_GOLD};
        font-size: 7.5pt;
        letter-spacing: 0.4pt;
    }}

    /* ========== PAGES GALERIE (PAPIER IVOIRE) ========== */
    .gallery-page {{
        background: {COL_PAPER};
        color: {COL_INK};
    }}
    .gallery-header-left {{
        position: absolute;
        left: {MARGIN_X}mm;
        top: {HEADER_Y}mm;
        font-size: 7.5pt;
        font-weight: 700;
        letter-spacing: 1.3pt;
        text-transform: uppercase;
        color: {COL_GOLD_DARK};
    }}
    .gallery-header-right {{
        position: absolute;
        right: {MARGIN_X}mm;
        top: {HEADER_Y}mm;
        font-size: 7.5pt;
        letter-spacing: 1.2pt;
        text-transform: uppercase;
        color: {COL_MUTED};
    }}
    .gallery-rule {{
        position: absolute;
        left: {MARGIN_X}mm;
        right: {MARGIN_X}mm;
        top: {HEADER_LINE_Y}mm;
        height: 0.25mm;
        background: {COL_RULE};
    }}
    .photo-frame {{
        position: absolute;
        background: #FFFFFF;
        box-shadow: 0 1.2mm 3.5mm rgba(15, 20, 28, 0.14);
        border: 0.2mm solid rgba(15, 20, 28, 0.08);
        overflow: hidden;
    }}
    .photo-frame img {{
        display: block;
    }}
    .photo-caption {{
        position: absolute;
        font-family: 'DejaVu Serif', serif;
        font-style: italic;
        font-size: 7.5pt;
        color: {COL_MUTED};
        line-height: 1.2;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .editorial-aside {{
        position: absolute;
        left: 207mm;
        top: 60mm;
        width: 74mm;
    }}
    .editorial-aside .aside-line {{
        width: 18mm;
        height: 0.7mm;
        background: {COL_GOLD};
        margin-bottom: 4mm;
    }}
    .editorial-aside .aside-place {{
        font-family: 'DejaVu Serif', serif;
        font-size: 14pt;
        font-weight: 700;
        color: {COL_INK};
        margin-bottom: 2.5mm;
        line-height: 1.2;
    }}
    .editorial-aside .aside-date {{
        font-size: 8.5pt;
        letter-spacing: 0.8pt;
        text-transform: uppercase;
        color: {COL_GOLD_DARK};
        margin-bottom: 4mm;
    }}
    .editorial-aside .aside-chapter {{
        font-family: 'DejaVu Serif', serif;
        font-style: italic;
        font-size: 9pt;
        color: {COL_MUTED};
        line-height: 1.45;
    }}
    .page-number {{
        position: absolute;
        bottom: 6.5mm;
        left: 0;
        right: 0;
        text-align: center;
        font-size: 8pt;
        letter-spacing: 1pt;
        color: {COL_MUTED};
    }}

    /* ========== CLÔTURE ========== */
    .closing {{
        background: {COL_DARK_BG};
        color: {COL_DARK_TEXT};
    }}
    .closing .box {{
        position: absolute;
        left: 30mm;
        right: 30mm;
        top: 76mm;
        text-align: center;
    }}
    .closing .gold-line {{
        width: 34mm;
        height: 0.8mm;
        background: {COL_GOLD};
        margin: 0 auto 7mm auto;
    }}
    .closing .country-title {{
        font-family: 'DejaVu Serif', serif;
        font-size: 30pt;
        font-weight: 700;
        letter-spacing: 2pt;
        color: {COL_DARK_TEXT};
        margin-bottom: 4mm;
    }}
    .closing .period {{
        font-size: 11pt;
        color: {COL_GOLD};
        letter-spacing: 1pt;
        margin-bottom: 3.5mm;
    }}
    .closing .stats {{
        font-size: 9.5pt;
        color: {COL_DARK_MUTED};
    }}
    """


def _gallery_page_html(
    country_name: str,
    ch_title: str,
    inner_blocks: str,
    page_num: int,
) -> str:
    return f"""
    <div class="page gallery-page">
        <div class="gallery-header-left">{_esc(ch_title)}</div>
        <div class="gallery-header-right">{_esc(country_name)}</div>
        <div class="gallery-rule"></div>
        {inner_blocks}
        <div class="page-number">— {page_num} —</div>
    </div>
    """


def _pick_best_hero(rows: list[dict[str, Any]], img_dims: dict[int, tuple[int, int]]) -> int:
    """Choisit la meilleure photo paysage (si disponible) comme Hero pour la couverture ou l'ouverture de chapitre."""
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


def _build_html(
    country_name: str,
    period_str: str,
    chapters: list[tuple[str, list[dict[str, Any]]]],
    img_uris: dict[int, str],
    img_dims: dict[int, tuple[int, int]],
    map_data_uri: str | None,
    stops: list[dict[str, Any]],
    editorials: dict[str, dict[str, str]],
) -> tuple[str, int]:
    """Construit le document HTML complet et retourne (html, nb_pages_exact)."""
    css = _build_css()
    pages_html: list[str] = []

    all_rows = [r for _, items in chapters for r in items]

    # ---------- 1. Couverture ----------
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
        <div class="gold-bar"></div>
        <div class="content">
            <div class="tag">Carnet de Voyage &nbsp;·&nbsp; Édition Galerie</div>
            <div class="title">{_esc(country_name.upper())}</div>
            <div class="subtitle">
                {_esc(period_str)}<br>
                {len(chapters)} chapitres &nbsp;·&nbsp; {len(all_rows)} photographies sélectionnées
            </div>
        </div>
    </div>
    """)

    # ---------- 2. Carte Satellite HD ----------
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
    page_num = 2  # couverture = 1, carte = 2
    for ch_idx, (ch_title, ch_rows) in enumerate(chapters, start=1):
        is_special_hl = ch_title.startswith("★ ")
        ed = editorials.get(ch_title) or {}
        working_rows = list(ch_rows)

        # Ouverture de chapitre (pleine page cinéma) pour les chapitres >= 4 photos ou Moments Clés
        if len(working_rows) >= 4 or is_special_hl:
            h_idx = _pick_best_hero(working_rows, img_dims)
            hero = working_rows.pop(h_idx)
            hero_uri = img_uris.get(int(hero["fileid"]), "")
            hero_img = f'<img class="hero-image" src="{hero_uri}" alt="">' if hero_uri else ""

            tag_line = f"Moment Clé · Chapitre {ch_idx:02d}" if is_special_hl else f"Chapitre {ch_idx:02d}"
            if ed.get("subtitle"):
                tag_line += f" — {ed['subtitle'].upper()}"

            intro_text = ed.get("intro") or ""
            hero_caption = ed.get("hero_caption") or _caption_for(hero)
            clean_title = ch_title.replace("★ ", "")

            pages_html.append(f"""
            <div class="page chapter-open">
                {hero_img}
                <div class="scrim"></div>
                {f'<div class="hero-caption">{_esc(hero_caption)}</div>' if hero_caption else ''}
                <div class="content">
                    <div class="chapter-tag">{_esc(tag_line)}</div>
                    <div class="chapter-title">{_esc(clean_title)}</div>
                    {f'<div class="intro">{_esc(intro_text)}</div>' if intro_text else ''}
                </div>
            </div>
            """)
            page_num += 1

        # Mise en page intelligente des pages de galerie
        idx = 0
        n = len(working_rows)
        layout_cycle = 0
        while idx < n:
            rem = n - idx
            r0 = working_rows[idx]
            page_num += 1

            # Cas 1 : Photo favorite / photo unique restante
            if rem == 1 or (r0.get("is_favorite") and _is_landscape(r0, img_dims)):
                if _is_portrait(r0, img_dims):
                    # Portrait seul -> mise en page Focus éditorial (photo à gauche + respiration texte à droite)
                    block = _render_photo_block(
                        r0, MARGIN_X, CONTENT_TOP, 182.0, CONTENT_H, img_uris, img_dims, align_h="center"
                    )
                    place = r0.get("city_name") or r0.get("step_name") or country_name
                    d_fr = _format_date_fr(r0.get("taken_at")) if r0.get("taken_source") in ("exif", "filename") else ""
                    aside = (
                        f'<div class="editorial-aside">'
                        f'<div class="aside-line"></div>'
                        f'<div class="aside-place">{_esc(place)}</div>'
                        + (f'<div class="aside-date">{_esc(d_fr)}</div>' if d_fr else "")
                        + f'<div class="aside-chapter">{_esc(ch_title.replace("★ ", ""))}</div>'
                        f"</div>"
                    )
                    pages_html.append(_gallery_page_html(country_name, ch_title, block + aside, page_num))
                else:
                    # Paysage -> pleine page galerie centrée
                    block = _render_photo_block(
                        r0, MARGIN_X, CONTENT_TOP, CONTENT_W, CONTENT_H, img_uris, img_dims
                    )
                    pages_html.append(_gallery_page_html(country_name, ch_title, block, page_num))
                idx += 1

            # Cas 2 : Pause respiration pleine page paysage (1 fois sur 5 pages si paysage)
            elif layout_cycle % 5 == 3 and _is_landscape(r0, img_dims) and rem >= 4:
                block = _render_photo_block(
                    r0, MARGIN_X, CONTENT_TOP, CONTENT_W, CONTENT_H, img_uris, img_dims
                )
                pages_html.append(_gallery_page_html(country_name, ch_title, block, page_num))
                idx += 1

            # Cas 3 : Diptyque côte à côte (2 photos — excellent pour 2 portraits OU 2 paysages)
            elif rem == 2 or (layout_cycle % 4 == 0 and rem >= 2) or (
                rem >= 2 and _is_portrait(working_rows[idx], img_dims) and _is_portrait(working_rows[idx + 1], img_dims)
            ):
                col_w = (CONTENT_W - GUTTER) / 2.0  # 129.0 mm
                b0 = _render_photo_block(
                    working_rows[idx], MARGIN_X, CONTENT_TOP, col_w, CONTENT_H, img_uris, img_dims
                )
                b1 = _render_photo_block(
                    working_rows[idx + 1], MARGIN_X + col_w + GUTTER, CONTENT_TOP, col_w, CONTENT_H, img_uris, img_dims
                )
                pages_html.append(_gallery_page_html(country_name, ch_title, b0 + b1, page_num))
                idx += 2

            # Cas 4 : Triptyque éditorial (alternance gauche / droite)
            elif rem == 3 or (layout_cycle % 4 in (1, 2) and rem >= 3):
                trio = [working_rows[idx], working_rows[idx + 1], working_rows[idx + 2]]
                # Mettre un portrait (s'il y en a un) dans la grande colonne verticale !
                p_idx = next((k for k, rr in enumerate(trio) if _is_portrait(rr, img_dims)), 0)
                big_row = trio[p_idx]
                small_rows = [rr for k, rr in enumerate(trio) if k != p_idx]

                big_w = 148.0
                small_w = CONTENT_W - big_w - GUTTER  # 110.0 mm
                small_h = (CONTENT_H - GUTTER) / 2.0  # 83.5 mm

                if layout_cycle % 2 == 0:
                    # Grande photo à gauche, 2 empilées à droite
                    b_big = _render_photo_block(big_row, MARGIN_X, CONTENT_TOP, big_w, CONTENT_H, img_uris, img_dims)
                    rx = MARGIN_X + big_w + GUTTER
                    b_s1 = _render_photo_block(small_rows[0], rx, CONTENT_TOP, small_w, small_h, img_uris, img_dims)
                    b_s2 = _render_photo_block(small_rows[1], rx, CONTENT_TOP + small_h + GUTTER, small_w, small_h, img_uris, img_dims)
                else:
                    # 2 empilées à gauche, grande photo à droite
                    b_s1 = _render_photo_block(small_rows[0], MARGIN_X, CONTENT_TOP, small_w, small_h, img_uris, img_dims)
                    b_s2 = _render_photo_block(small_rows[1], MARGIN_X, CONTENT_TOP + small_h + GUTTER, small_w, small_h, img_uris, img_dims)
                    b_big = _render_photo_block(big_row, MARGIN_X + small_w + GUTTER, CONTENT_TOP, big_w, CONTENT_H, img_uris, img_dims)

                pages_html.append(_gallery_page_html(country_name, ch_title, b_big + b_s1 + b_s2, page_num))
                idx += 3

            # Cas 5 : Grille 2×2 aérée (4 photos)
            else:
                cell_w = (CONTENT_W - GUTTER) / 2.0  # 129.0 mm
                cell_h = (CONTENT_H - GUTTER) / 2.0  # 83.5 mm
                coords = [
                    (MARGIN_X, CONTENT_TOP),
                    (MARGIN_X + cell_w + GUTTER, CONTENT_TOP),
                    (MARGIN_X, CONTENT_TOP + cell_h + GUTTER),
                    (MARGIN_X + cell_w + GUTTER, CONTENT_TOP + cell_h + GUTTER),
                ]
                blocks = ""
                for k, (cx, cy) in enumerate(coords):
                    if idx + k >= n:
                        break
                    blocks += _render_photo_block(working_rows[idx + k], cx, cy, cell_w, cell_h, img_uris, img_dims)
                pages_html.append(_gallery_page_html(country_name, ch_title, blocks, page_num))
                idx += min(4, rem)

            layout_cycle += 1

    # ---------- 4. Page de Clôture ----------
    page_num += 1
    pages_html.append(f"""
    <div class="page closing">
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
    """Construit le Livre Photo PDF Édition Pro (HTML/CSS → WeasyPrint) et renvoie le nombre de pages."""
    try:
        from weasyprint import HTML
    except ImportError:
        log.error("WeasyPrint n'est pas installé. pip install weasyprint")
        return 0

    rows = [r for r in selected_rows if int(r["fileid"]) in img_map]
    if not rows:
        return 0
    step_descriptions = step_descriptions or {}

    # Regrouper en chapitres
    chapters: list[tuple[str, list[dict[str, Any]]]] = []
    cur_label: str | None = None
    for r in rows:
        lbl = _chapter_label(r, highlights)
        if lbl != cur_label:
            chapters.append((lbl, [r]))
            cur_label = lbl
        else:
            chapters[-1][1].append(r)

    # Rédaction éditoriale IA (Gemini) — gracieux si pas de clé
    editorials = generate_chapter_editorials_gemini(
        country_name=country_name,
        chapters=chapters,
        img_map=img_map,
        step_descriptions=step_descriptions,
    )

    period_str = _format_period_fr(
        [r.get("taken_at") or "" for r in rows if r.get("taken_source") in ("exif", "filename")]
    )

    # Carte HD — encodée en base64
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

    # Préparer les images (EXIF transpose + redimensionnement propre + data URI + dimensions réelles)
    img_uris: dict[int, str] = {}
    img_dims: dict[int, tuple[int, int]] = {}
    for fid, p in img_map.items():
        asset = _prepare_image_asset(p)
        if asset is not None:
            uri, w, h = asset
            img_uris[fid] = uri
            img_dims[fid] = (w, h)

    # Construire HTML
    html_doc, total_pages = _build_html(
        country_name=country_name,
        period_str=period_str,
        chapters=chapters,
        img_uris=img_uris,
        img_dims=img_dims,
        map_data_uri=map_data_uri,
        stops=stops,
        editorials=editorials,
    )

    # Rendu PDF via WeasyPrint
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

            # 1. Dossier Best-of sur pCloud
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

            # 2. Générer le PDF Pro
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

            # Upload PDF sur pCloud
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
