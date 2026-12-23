"""Générateur de Livres Photo Pro — Édition Collector Dark Luxury (WeasyPrint + OpenCV + Gemini Pro).

Qualité éditeur de beaux livres (Taschen / Leica / National Geographic Collector) :
- Format A4 paysage exact (297 mm × 210 mm), fond noir mat profond (#090B10) sur tout le livre
- Typographie haute couture embarquée : Playfair Display (titres & récits) + Montserrat (sur-titres & folios)
- Audit qualité HD OpenCV sur chaque image téléchargée :
  * Détection de netteté locale (Tenengrad + Laplacien par blocs 4x4) et netteté DANS les visages
  * Élimination impitoyable des photos floues / visages flous avant la mise en page
  * Interdiction absolue de mettre une photo non ultra-nette en Couverture, Hero ou Pleine Page
  * Cadrage facial intelligent au pixel près (`object-position: focus_x% focus_y%`)
  * Micro-développement « Tirage Galerie » (contraste subtil + micro-piqué calibré)
- Zéro descriptif / zéro texte sur ou sous les photos : galerie 100 % pure, tout l'éditorial vit sur le
  Sommaire, la Carte Satellite HD et les Ouvertures de chapitres (Split 40/60 & Cinéma ★)
- 7 gabarits magazine variés orchestrés chronologiquement par Gemini Pro :
  * full_bleed, cinema_wide, diptyque, triptyque_left, triptyque_right, mosaic_3_top, quad
"""

from __future__ import annotations

import base64
import html as html_lib
import io
import logging
import re
import tempfile
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .ai_curator import _chrono_key, _parse_ts, _phash_distance, match_highlight, plan_chapter_layouts_gemini
from .db import StateDB
from .geo import GeoEngine, get_geo_engine, haversine_km, normalize_text
from .map_renderer import render_country_map_hd
from .pcloud import PCloudClient
from .photo_audit import PhotoAudit, audit_photo_file, prepare_gallery_image_asset

log = logging.getLogger("book_pdf_pro")

# Format exact A4 paysage en mm
PAGE_W_MM = 297.0
PAGE_H_MM = 210.0

# Grille éditoriale des pages galerie (en mm)
MARGIN_X = 13.0
HEADER_Y = 7.0
CONTENT_TOP = 15.0
CONTENT_BOTTOM = 197.5
CONTENT_W = PAGE_W_MM - 2 * MARGIN_X          # 271.0 mm
CONTENT_H = CONTENT_BOTTOM - CONTENT_TOP      # 182.5 mm
GUTTER = 4.0                                  # Gouttière noire fine style magazine

# Palette Dark Luxury Collector
COL_BG = "#090B10"
COL_SURFACE = "#11151E"
COL_BORDER = "#202736"
COL_TEXT = "#F4F5F7"
COL_MUTED = "#8792A4"
COL_GOLD = "#D4A548"

MONTHS_FR = {
    "01": "Janvier", "02": "Février", "03": "Mars", "04": "Avril",
    "05": "Mai", "06": "Juin", "07": "Juillet", "08": "Août",
    "09": "Septembre", "10": "Octobre", "11": "Novembre", "12": "Décembre",
}

BOOKS_ROOT = "/_Tri_Polarsteps_Bot/Livres_Photo_Pro"
FONTS_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"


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


def _ascii_slug(name: str, fallback: str = "Pays") -> str:
    nfc = unicodedata.normalize("NFC", (name or "").strip())
    stripped = "".join(ch for ch in unicodedata.normalize("NFD", nfc) if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stripped).strip("_")
    return cleaned[:60] or fallback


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


def _is_hero_sharp(row: dict[str, Any], audits: dict[int, PhotoAudit]) -> bool:
    au = audits.get(int(row["fileid"]))
    if au is None:
        return True
    return au.hero_eligible


def _focus_position(row: dict[str, Any], img_dims: dict[int, tuple[int, int]], audits: dict[int, PhotoAudit]) -> str:
    """Point focal exact issu de la détection de visages OpenCV (ne coupe jamais une tête !)."""
    au = audits.get(int(row["fileid"]))
    if au is not None:
        return f"{au.focus_x_pct:.1f}% {au.focus_y_pct:.1f}%"
    return "50% 24%" if _is_portrait(row, img_dims) else "50% 42%"


def _render_slot(
    row: dict[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
    img_uris: dict[int, str],
    img_dims: dict[int, tuple[int, int]],
    audits: dict[int, PhotoAudit],
    allow_cover: bool = False,
    border: bool = True,
) -> str:
    """Rend une photo 100 % ENTIÈRE (zéro rognage, zéro texte par-dessus), centrée dans son cadre (x, y, w, h) en mm.

    `allow_cover=True` n'est utilisé que pour les pleines pages full-bleed lorsque le ratio photo est quasi
    identique au format A4 paysage (écart <= 1.12x, soit < 6 % de bord), pour ne jamais rien couper d'important.
    """
    fid = int(row["fileid"])
    uri = img_uris.get(fid, "")
    if not uri:
        return ""
    img_r = _ratio(row, img_dims)
    box_r = w / max(0.1, h)
    distortion = max(img_r / box_r, box_r / img_r)
    pos = _focus_position(row, img_dims, audits)
    cls = "slot" if border else "slot noborder"

    if allow_cover and distortion <= 1.12:
        return (
            f'<div class="{cls}" style="left:{x:.2f}mm;top:{y:.2f}mm;width:{w:.2f}mm;height:{h:.2f}mm;">'
            f'<img src="{uri}" style="width:{w:.2f}mm;height:{h:.2f}mm;object-fit:cover;object-position:{pos};" alt="">'
            f"</div>"
        )

    # Fit exact 100 % ENTIER : toute la photo est visible, zéro coupe de tête ou de bord
    if img_r >= box_r:
        dw = w
        dh = dw / max(0.1, img_r)
    else:
        dh = h
        dw = dh * img_r
    dx = x + (w - dw) / 2.0
    dy = y + (h - dh) / 2.0
    return (
        f'<div class="{cls}" style="left:{dx:.2f}mm;top:{dy:.2f}mm;width:{dw:.2f}mm;height:{dh:.2f}mm;">'
        f'<img src="{uri}" style="width:{dw:.2f}mm;height:{dh:.2f}mm;display:block;" alt="">'
        f"</div>"
    )


def _font_face_css() -> str:
    """Déclare Playfair Display & Montserrat avec graisses explicites (zéro warning WeasyPrint)."""
    rules: list[str] = []
    pf_reg = FONTS_DIR / "PlayfairDisplay-Regular.ttf"
    pf_ita = FONTS_DIR / "PlayfairDisplay-Italic.ttf"
    mt_reg = FONTS_DIR / "Montserrat-Regular.ttf"
    if pf_reg.exists():
        for w in (400, 600, 700):
            rules.append(
                f"@font-face {{ font-family: 'Playfair Display'; font-weight: {w}; font-style: normal; "
                f"src: url('file://{pf_reg.as_posix()}'); }}"
            )
    if pf_ita.exists():
        rules.append(
            f"@font-face {{ font-family: 'Playfair Display'; font-weight: 400; font-style: italic; "
            f"src: url('file://{pf_ita.as_posix()}'); }}"
        )
    if mt_reg.exists():
        for w in (400, 500, 600, 700):
            rules.append(
                f"@font-face {{ font-family: 'Montserrat'; font-weight: {w}; font-style: normal; "
                f"src: url('file://{mt_reg.as_posix()}'); }}"
            )
    return "\n".join(rules)


# ------------------------------------------------------------------ CSS Dark Luxury Collector

def _build_css() -> str:
    font_faces = _font_face_css()
    return f"""
    {font_faces}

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
        font-family: 'Montserrat', 'DejaVu Sans', sans-serif;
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
    }}
    .cover .scrim {{
        position: absolute;
        left: 0; top: 0;
        width: {PAGE_W_MM}mm;
        height: {PAGE_H_MM}mm;
        background: linear-gradient(
            to bottom,
            rgba(9,11,16,0.20) 0%,
            rgba(9,11,16,0.10) 38%,
            rgba(9,11,16,0.80) 76%,
            rgba(9,11,16,0.96) 100%
        );
    }}
    .cover .frame-line {{
        position: absolute;
        left: 10mm; top: 10mm; right: 10mm; bottom: 10mm;
        border: 0.25mm solid rgba(212, 165, 72, 0.38);
    }}
    .cover .top-tag {{
        position: absolute;
        left: 20mm;
        top: 17mm;
        font-size: 7.5pt;
        font-weight: 600;
        letter-spacing: 3.5pt;
        text-transform: uppercase;
        color: {COL_GOLD};
    }}
    .cover .gold-bar {{
        position: absolute;
        left: 20mm;
        bottom: 20mm;
        width: 1.2mm;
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
        font-family: 'Playfair Display', 'DejaVu Serif', serif;
        font-size: 46pt;
        font-weight: 700;
        letter-spacing: 5pt;
        color: {COL_TEXT};
        line-height: 1.04;
        margin-bottom: 4.5mm;
    }}
    .cover .meta-row {{
        font-size: 9pt;
        font-weight: 500;
        letter-spacing: 2pt;
        text-transform: uppercase;
        color: #D2D8E2;
    }}
    .cover .meta-row span {{
        color: {COL_GOLD};
        margin: 0 3mm;
    }}

    /* ========== SOMMAIRE ÉDITORIAL ========== */
    .toc-page .toc-left {{
        position: absolute;
        left: 18mm;
        top: 18mm;
        width: 92mm;
        bottom: 18mm;
    }}
    .toc-page .toc-tag {{
        font-size: 7.5pt;
        font-weight: 600;
        letter-spacing: 3pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 4mm;
    }}
    .toc-page .toc-title {{
        font-family: 'Playfair Display', 'DejaVu Serif', serif;
        font-size: 28pt;
        font-weight: 700;
        color: {COL_TEXT};
        line-height: 1.1;
        margin-bottom: 5mm;
    }}
    .toc-page .toc-rule {{
        width: 22mm;
        height: 0.7mm;
        background: {COL_GOLD};
        margin-bottom: 6mm;
    }}
    .toc-page .toc-period {{
        font-size: 8.5pt;
        letter-spacing: 1.5pt;
        text-transform: uppercase;
        color: {COL_MUTED};
        margin-bottom: 8mm;
    }}
    .toc-page .toc-stats {{
        position: absolute;
        left: 0;
        bottom: 0;
        font-size: 8pt;
        color: {COL_MUTED};
        border-top: 0.2mm solid {COL_BORDER};
        padding-top: 4mm;
        width: 100%;
        line-height: 1.6;
    }}
    .toc-page .toc-right {{
        position: absolute;
        left: 124mm;
        right: 18mm;
        top: 18mm;
        bottom: 18mm;
        border-left: 0.25mm solid {COL_BORDER};
        padding-left: 14mm;
    }}
    .toc-item {{
        position: relative;
        padding: 2.6mm 0;
        border-bottom: 0.2mm solid rgba(255,255,255,0.06);
    }}
    .toc-item .toc-num {{
        display: inline-block;
        width: 9mm;
        font-size: 8pt;
        font-weight: 700;
        color: {COL_GOLD};
        letter-spacing: 1pt;
    }}
    .toc-item .toc-name {{
        font-family: 'Playfair Display', 'DejaVu Serif', serif;
        font-size: 12pt;
        font-weight: 600;
        color: {COL_TEXT};
    }}
    .toc-item .toc-sub {{
        display: block;
        margin-left: 9mm;
        margin-top: 0.6mm;
        font-size: 7.2pt;
        color: {COL_MUTED};
        letter-spacing: 0.6pt;
    }}
    .toc-item .toc-folio {{
        position: absolute;
        right: 0;
        top: 3mm;
        font-size: 8.5pt;
        font-weight: 700;
        color: {COL_GOLD};
        letter-spacing: 1pt;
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
        font-weight: 600;
        letter-spacing: 2.8pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 1.5mm;
    }}
    .map-page .country-title {{
        font-family: 'Playfair Display', 'DejaVu Serif', serif;
        font-size: 24pt;
        font-weight: 700;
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
        top: 38mm;
        width: 180mm;
        height: 155mm;
        border: 0.3mm solid {COL_BORDER};
        background: #06080D;
        overflow: hidden;
    }}
    .map-page .map-box img {{
        width: 180mm;
        height: 155mm;
        object-fit: cover;
        display: block;
    }}
    .map-page .legend {{
        position: absolute;
        left: 202mm;
        top: 38mm;
        width: 79mm;
        height: 155mm;
        background: {COL_SURFACE};
        border: 0.3mm solid {COL_BORDER};
        padding: 5.5mm;
        overflow: hidden;
    }}
    .map-page .legend-title {{
        font-size: 7.2pt;
        font-weight: 700;
        letter-spacing: 2pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 4.5mm;
        padding-bottom: 2.5mm;
        border-bottom: 0.25mm solid {COL_BORDER};
    }}
    .map-page .stop {{
        margin-bottom: 3mm;
        font-size: 7.8pt;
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
        font-size: 6.8pt;
        font-weight: 700;
        margin-right: 2.2mm;
        vertical-align: middle;
    }}
    .map-page .stop-name {{
        color: {COL_TEXT};
        font-weight: 600;
        vertical-align: middle;
    }}
    .map-page .stop-date {{
        display: block;
        margin-left: 7.8mm;
        font-size: 6.8pt;
        color: {COL_MUTED};
    }}

    /* ========== OUVERTURE CHAPITRE SPLIT ÉDITORIAL (38/62) ========== */
    .chapter-split .left-panel {{
        position: absolute;
        left: 0; top: 0;
        width: 112mm;
        height: {PAGE_H_MM}mm;
        background: {COL_BG};
        padding: 18mm 14mm 18mm 18mm;
    }}
    .chapter-split .big-num {{
        font-family: 'Playfair Display', 'DejaVu Serif', serif;
        font-size: 76pt;
        font-weight: 700;
        color: rgba(212, 165, 72, 0.16);
        line-height: 0.85;
        margin-bottom: 9mm;
    }}
    .chapter-split .chapter-tag {{
        font-size: 7.2pt;
        font-weight: 600;
        letter-spacing: 2.2pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 3.5mm;
    }}
    .chapter-split .chapter-title {{
        font-family: 'Playfair Display', 'DejaVu Serif', serif;
        font-size: 25pt;
        font-weight: 700;
        color: {COL_TEXT};
        line-height: 1.12;
        margin-bottom: 3.5mm;
    }}
    .chapter-split .chapter-subtitle {{
        font-size: 8pt;
        font-weight: 500;
        letter-spacing: 1.2pt;
        text-transform: uppercase;
        color: {COL_MUTED};
        margin-bottom: 5mm;
    }}
    .chapter-split .gold-rule {{
        width: 20mm;
        height: 0.7mm;
        background: {COL_GOLD};
        margin-bottom: 6mm;
    }}
    .chapter-split .intro {{
        font-family: 'Playfair Display', 'DejaVu Serif', serif;
        font-style: italic;
        font-size: 10.2pt;
        color: #D6DCE6;
        line-height: 1.58;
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
        display: block;
    }}

    /* ========== OUVERTURE CHAPITRE PLEIN CADRE (MOMENTS CLÉS ★) ========== */
    .chapter-hero .hero-image {{
        position: absolute;
        left: 0; top: 0;
        width: {PAGE_W_MM}mm;
        height: {PAGE_H_MM}mm;
        object-fit: cover;
    }}
    .chapter-hero .scrim {{
        position: absolute;
        left: 0; top: 0;
        width: {PAGE_W_MM}mm;
        height: {PAGE_H_MM}mm;
        background: linear-gradient(
            to bottom,
            rgba(9,11,16,0.10) 0%,
            rgba(9,11,16,0.24) 48%,
            rgba(9,11,16,0.86) 80%,
            rgba(9,11,16,0.97) 100%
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
        font-weight: 600;
        letter-spacing: 2.5pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 3mm;
    }}
    .chapter-hero .chapter-title {{
        font-family: 'Playfair Display', 'DejaVu Serif', serif;
        font-size: 32pt;
        font-weight: 700;
        color: {COL_TEXT};
        line-height: 1.1;
        margin-bottom: 3.5mm;
    }}
    .chapter-hero .intro {{
        font-family: 'Playfair Display', 'DejaVu Serif', serif;
        font-style: italic;
        font-size: 11pt;
        color: #E4E9F1;
        line-height: 1.5;
        max-width: 215mm;
    }}

    /* ========== PAGES GALERIE PURES (ZÉRO LÉGENDE SUR LES PHOTOS) ========== */
    .gal-header-left {{
        position: absolute;
        left: {MARGIN_X}mm;
        top: {HEADER_Y}mm;
        font-size: 6.8pt;
        font-weight: 600;
        letter-spacing: 2pt;
        text-transform: uppercase;
        color: {COL_GOLD};
    }}
    .gal-header-right {{
        position: absolute;
        right: {MARGIN_X}mm;
        top: {HEADER_Y}mm;
        font-size: 6.8pt;
        letter-spacing: 2pt;
        text-transform: uppercase;
        color: {COL_MUTED};
    }}
    .gal-rule {{
        position: absolute;
        left: {MARGIN_X}mm;
        right: {MARGIN_X}mm;
        top: 12.2mm;
        height: 0.2mm;
        background: {COL_BORDER};
    }}
    .slot {{
        position: absolute;
        overflow: hidden;
        background: #05070A;
        border: 0.2mm solid rgba(255, 255, 255, 0.07);
    }}
    .slot.noborder {{
        border: none;
    }}
    .slot img {{
        display: block;
    }}
    .gal-page-num {{
        position: absolute;
        right: {MARGIN_X}mm;
        bottom: 4.5mm;
        font-size: 7.2pt;
        letter-spacing: 1.5pt;
        color: {COL_GOLD};
        font-weight: 600;
    }}
    .full-bleed-num {{
        position: absolute;
        right: 11mm;
        bottom: 8mm;
        background: rgba(9, 11, 16, 0.58);
        padding: 1.4mm 2.8mm;
        font-size: 7pt;
        font-weight: 600;
        letter-spacing: 1.4pt;
        color: {COL_GOLD};
    }}

    /* ========== CLÔTURE ========== */
    .closing .frame-line {{
        position: absolute;
        left: 14mm; top: 14mm; right: 14mm; bottom: 14mm;
        border: 0.25mm solid rgba(212, 165, 72, 0.30);
    }}
    .closing .box {{
        position: absolute;
        left: 30mm; right: 30mm; top: 74mm;
        text-align: center;
    }}
    .closing .gold-line {{
        width: 30mm;
        height: 0.7mm;
        background: {COL_GOLD};
        margin: 0 auto 7mm auto;
    }}
    .closing .country-title {{
        font-family: 'Playfair Display', 'DejaVu Serif', serif;
        font-size: 36pt;
        font-weight: 700;
        letter-spacing: 5pt;
        color: {COL_TEXT};
        margin-bottom: 4.5mm;
    }}
    .closing .period {{
        font-size: 9.5pt;
        letter-spacing: 2.5pt;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 4mm;
    }}
    .closing .stats {{
        font-size: 8.5pt;
        color: {COL_MUTED};
        letter-spacing: 0.8pt;
    }}
    """


def _gallery_page_html(
    country_name: str,
    header_title: str,
    inner_blocks: str,
    page_num: int,
) -> str:
    return f"""
    <div class="page">
        <div class="gal-header-left">{_esc(header_title)}</div>
        <div class="gal-header-right">{_esc(country_name)}</div>
        <div class="gal-rule"></div>
        {inner_blocks}
        <div class="gal-page-num">{page_num:02d}</div>
    </div>
    """


def _pick_best_hero(
    rows: list[dict[str, Any]],
    img_dims: dict[int, tuple[int, int]],
    audits: dict[int, PhotoAudit],
) -> int:
    """Choisit LA photo la plus nette (hero_eligible prioritaire!), paysage, et mieux notée comme Hero."""
    best_idx = 0
    best_key = (-1, -1, -1.0)
    for i, r in enumerate(rows):
        fid = int(r["fileid"])
        au = audits.get(fid)
        sharp_ok = 1 if (au is None or au.hero_eligible) else 0
        land = 1 if _is_landscape(r, img_dims) else 0
        hd_q = au.hd_quality if au is not None else 70.0
        ai_q = float(r.get("ai_score") or r.get("quality_score") or 50.0)
        fav = 25.0 if r.get("is_favorite") else 0.0
        score = 0.55 * ai_q + 0.45 * hd_q + fav
        key = (sharp_ok, land, score)
        if key > best_key:
            best_key = key
            best_idx = i
    return best_idx


def _build_clean_chapters(
    rows: list[dict[str, Any]],
    highlights: list[dict[str, Any]] | None = None,
    step_dates: dict[str, str] | None = None,
    min_chapter_photos: int = 5,
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Regroupe les photos en chapitres cohérents et triés STRICTEMENT dans l'ordre chronologique."""
    ordered_rows = sorted(rows, key=lambda r: _chrono_key(r, step_dates))
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for r in ordered_rows:
        lbl = _chapter_label(r, highlights)
        if lbl not in grouped:
            grouped[lbl] = []
            order.append(lbl)
        grouped[lbl].append(r)

    raw_chapters = [(lbl, grouped[lbl]) for lbl in order]
    if len(raw_chapters) <= 1:
        return raw_chapters

    # Fusionner les micro-chapitres (< min_chapter_photos, hors Moments Clés ★) dans le chapitre chronologique voisin
    merged: list[tuple[str, list[dict[str, Any]]]] = []
    for lbl, items in raw_chapters:
        is_hl = lbl.startswith("★ ")
        if not is_hl and len(items) < min_chapter_photos and merged and not merged[-1][0].startswith("★ "):
            merged[-1][1].extend(items)
        else:
            merged.append((lbl, list(items)))

    if len(merged) >= 2 and not merged[0][0].startswith("★ ") and len(merged[0][1]) < min_chapter_photos:
        if not merged[1][0].startswith("★ "):
            merged[1] = (merged[1][0], merged[0][1] + merged[1][1])
            merged.pop(0)

    # Re-trier chaque chapitre à la seconde près + trier les chapitres eux-mêmes chronologiquement
    clean: list[tuple[str, list[dict[str, Any]]]] = []
    for lbl, items in merged:
        items_sorted = sorted(items, key=lambda r: _chrono_key(r, step_dates))
        clean.append((lbl, items_sorted))
    clean.sort(key=lambda pair: _chrono_key(pair[1][0], step_dates))
    return clean


def _render_planned_page(
    layout: str,
    page_rows: list[dict[str, Any]],
    country_name: str,
    header_title: str,
    img_uris: dict[int, str],
    img_dims: dict[int, tuple[int, int]],
    audits: dict[int, PhotoAudit],
    page_num: int,
) -> str:
    """Rend une page galerie 100 % pure (zéro légende sur/sous les photos) selon 7 gabarits pro."""
    # Sécurité anti-flou : ne jamais afficher en full_bleed une photo non ultra-nette
    if layout == "full_bleed" and len(page_rows) == 1:
        r0 = page_rows[0]
        if not _is_hero_sharp(r0, audits) or _is_portrait(r0, img_dims):
            layout = "cinema_wide"

    if layout == "full_bleed" and len(page_rows) == 1:
        r0 = page_rows[0]
        slot = _render_slot(r0, 0.0, 0.0, PAGE_W_MM, PAGE_H_MM, img_uris, img_dims, audits, allow_cover=True, border=False)
        return f'<div class="page">{slot}<div class="full-bleed-num">{page_num:02d}</div></div>'

    if layout == "cinema_wide" and len(page_rows) == 1:
        r0 = page_rows[0]
        # Grand format galerie plein espace (zéro rognage, occupation maximale)
        pad_x = 6.0 if _is_landscape(r0, img_dims) else 42.0
        pad_y = 3.0
        slot = _render_slot(
            r0,
            MARGIN_X + pad_x,
            CONTENT_TOP + pad_y,
            CONTENT_W - 2 * pad_x,
            CONTENT_H - 2 * pad_y,
            img_uris,
            img_dims,
            audits,
            allow_cover=False,
        )
        return _gallery_page_html(country_name, header_title, slot, page_num)

    if layout == "diptyque" and len(page_rows) == 2:
        p0_land = _is_landscape(page_rows[0], img_dims)
        p1_land = _is_landscape(page_rows[1], img_dims)
        if p0_land and p1_land:
            # 2 paysages -> empilés grand format en quinconce éditorial (55% plus grand que côte à côte !)
            slot_h = (CONTENT_H - GUTTER) / 2.0  # 89.25 mm
            slot_w = 218.0
            s0 = _render_slot(page_rows[0], MARGIN_X, CONTENT_TOP, slot_w, slot_h, img_uris, img_dims, audits)
            s1 = _render_slot(
                page_rows[1],
                MARGIN_X + CONTENT_W - slot_w,
                CONTENT_TOP + slot_h + GUTTER,
                slot_w,
                slot_h,
                img_uris,
                img_dims,
                audits,
            )
            return _gallery_page_html(country_name, header_title, s0 + s1, page_num)
        elif p0_land != p1_land:
            # 1 portrait + 1 paysage -> asymétrique équilibré (chacun à sa taille maximale)
            port_w = 118.0
            land_w = CONTENT_W - port_w - GUTTER  # 149.0 mm
            if not p0_land:
                s0 = _render_slot(page_rows[0], MARGIN_X, CONTENT_TOP, port_w, CONTENT_H, img_uris, img_dims, audits)
                s1 = _render_slot(page_rows[1], MARGIN_X + port_w + GUTTER, CONTENT_TOP, land_w, CONTENT_H, img_uris, img_dims, audits)
            else:
                s0 = _render_slot(page_rows[0], MARGIN_X, CONTENT_TOP, land_w, CONTENT_H, img_uris, img_dims, audits)
                s1 = _render_slot(page_rows[1], MARGIN_X + land_w + GUTTER, CONTENT_TOP, port_w, CONTENT_H, img_uris, img_dims, audits)
            return _gallery_page_html(country_name, header_title, s0 + s1, page_num)
        else:
            # 2 portraits -> côte à côte pleine hauteur (remplit toute la page !)
            col_w = (CONTENT_W - GUTTER) / 2.0
            s0 = _render_slot(page_rows[0], MARGIN_X, CONTENT_TOP, col_w, CONTENT_H, img_uris, img_dims, audits)
            s1 = _render_slot(page_rows[1], MARGIN_X + col_w + GUTTER, CONTENT_TOP, col_w, CONTENT_H, img_uris, img_dims, audits)
            return _gallery_page_html(country_name, header_title, s0 + s1, page_num)

    if layout == "mosaic_3_top" and len(page_rows) == 3:
        # 1 grande panoramique paysage en haut (56% hauteur) + 2 photos côte à côte en bas (44% hauteur)
        # Mettre la photo paysage la plus large/nette en haut !
        best_top = max(
            range(3),
            key=lambda k: (1 if _is_landscape(page_rows[k], img_dims) else 0, 1 if _is_hero_sharp(page_rows[k], audits) else 0),
        )
        top_row = page_rows[best_top]
        bot_rows = [page_rows[k] for k in range(3) if k != best_top]
        top_h = 102.0
        bot_h = CONTENT_H - top_h - GUTTER
        bot_w = (CONTENT_W - GUTTER) / 2.0
        s_top = _render_slot(top_row, MARGIN_X, CONTENT_TOP, CONTENT_W, top_h, img_uris, img_dims, audits)
        s_b1 = _render_slot(bot_rows[0], MARGIN_X, CONTENT_TOP + top_h + GUTTER, bot_w, bot_h, img_uris, img_dims, audits)
        s_b2 = _render_slot(bot_rows[1], MARGIN_X + bot_w + GUTTER, CONTENT_TOP + top_h + GUTTER, bot_w, bot_h, img_uris, img_dims, audits)
        return _gallery_page_html(country_name, header_title, s_top + s_b1 + s_b2, page_num)

    if layout in ("triptyque_left", "triptyque_right") and len(page_rows) == 3:
        big_row, s_row1, s_row2 = page_rows[0], page_rows[1], page_rows[2]
        big_w = 148.0 if _is_portrait(big_row, img_dims) else 160.0
        small_w = CONTENT_W - big_w - GUTTER
        small_h = (CONTENT_H - GUTTER) / 2.0
        if layout == "triptyque_left":
            s_big = _render_slot(big_row, MARGIN_X, CONTENT_TOP, big_w, CONTENT_H, img_uris, img_dims, audits)
            rx = MARGIN_X + big_w + GUTTER
            s1 = _render_slot(s_row1, rx, CONTENT_TOP, small_w, small_h, img_uris, img_dims, audits)
            s2 = _render_slot(s_row2, rx, CONTENT_TOP + small_h + GUTTER, small_w, small_h, img_uris, img_dims, audits)
        else:
            s1 = _render_slot(s_row1, MARGIN_X, CONTENT_TOP, small_w, small_h, img_uris, img_dims, audits)
            s2 = _render_slot(s_row2, MARGIN_X, CONTENT_TOP + small_h + GUTTER, small_w, small_h, img_uris, img_dims, audits)
            s_big = _render_slot(big_row, MARGIN_X + small_w + GUTTER, CONTENT_TOP, big_w, CONTENT_H, img_uris, img_dims, audits)
        return _gallery_page_html(country_name, header_title, s_big + s1 + s2, page_num)

    # Grille 2×2 parfaitement alignée (jusqu'à 4 photos)
    cell_w = (CONTENT_W - GUTTER) / 2.0
    cell_h = (CONTENT_H - GUTTER) / 2.0
    coords = [
        (MARGIN_X, CONTENT_TOP),
        (MARGIN_X + cell_w + GUTTER, CONTENT_TOP),
        (MARGIN_X, CONTENT_TOP + cell_h + GUTTER),
        (MARGIN_X + cell_w + GUTTER, CONTENT_TOP + cell_h + GUTTER),
    ]
    blocks = "".join(
        _render_slot(page_rows[k], cx, cy, cell_w, cell_h, img_uris, img_dims, audits)
        for k, (cx, cy) in enumerate(coords)
        if k < len(page_rows)
    )
    return _gallery_page_html(country_name, header_title, blocks, page_num)


def _build_html(
    country_name: str,
    period_str: str,
    chapters: list[tuple[str, list[dict[str, Any]]]],
    img_uris: dict[int, str],
    img_dims: dict[int, tuple[int, int]],
    audits: dict[int, PhotoAudit],
    map_data_uri: str | None,
    stops: list[dict[str, Any]],
    chapter_plans: dict[str, dict[str, Any]],
) -> tuple[str, int]:
    """Construit le document HTML complet Collector (Couverture -> Sommaire -> Carte -> Chapitres -> Clôture)."""
    css = _build_css()
    all_rows = [r for _, items in chapters for r in items]

    # ---------- 1. Couverture Collector ----------
    cover_img = ""
    if all_rows:
        cover_row = all_rows[_pick_best_hero(all_rows, img_dims, audits)]
        cover_uri = img_uris.get(int(cover_row["fileid"]), "")
        cover_pos = _focus_position(cover_row, img_dims, audits)
        if cover_uri:
            cover_img = f'<img class="bg-image" src="{cover_uri}" style="object-position:{cover_pos};" alt="">'

    cover_html = f"""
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
    """

    # ---------- 3. Carte Satellite HD (Page 3, juste après Sommaire) ----------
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
            _, disp = _display_chapter_parts(ch_name)
            stops_html += (
                f'<div class="stop">'
                f'<span class="stop-num">{idx:02d}</span>'
                f'<span class="stop-name">{_esc(disp[:24])}</span>'
                f'<span class="stop-date">{len(items)} photos</span>'
                f"</div>"
            )

    map_html = f"""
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
    """

    # ---------- 4. Chapitres & Galeries (commencent à la page 4) ----------
    body_pages: list[str] = []
    toc_entries: list[dict[str, Any]] = []
    page_num = 3  # 1=Couverture, 2=Sommaire, 3=Carte
    last_was_chapter_open = False

    for ch_idx, (ch_title, ch_rows) in enumerate(chapters, start=1):
        is_special_hl = ch_title.startswith("★ ")
        plan = chapter_plans.get(ch_title) or {}
        working_rows = list(ch_rows)
        date_lbl, display_title = _display_chapter_parts(ch_title)
        header_title = f"★ {display_title}" if is_special_hl else display_title
        chapter_start_page = page_num + 1

        toc_entries.append({
            "num": ch_idx,
            "title": header_title,
            "date": date_lbl,
            "subtitle": plan.get("subtitle") or f"{len(ch_rows)} photographies",
            "page": chapter_start_page,
        })

        # Ouverture de chapitre (uniquement s'il reste de vraies pages de galerie derrière, jamais 2 à la suite)
        can_open = (len(working_rows) >= 4 or (is_special_hl and len(working_rows) >= 2)) and not last_was_chapter_open
        if can_open:
            planned_hero_fid = plan.get("hero_fileid")
            h_idx = next(
                (
                    i for i, rr in enumerate(working_rows)
                    if int(rr["fileid"]) == planned_hero_fid and _is_hero_sharp(rr, audits)
                ),
                _pick_best_hero(working_rows, img_dims, audits),
            )
            hero = working_rows.pop(h_idx)
            hero_uri = img_uris.get(int(hero["fileid"]), "")
            hero_pos = _focus_position(hero, img_dims, audits)
            intro_text = plan.get("intro") or ""
            subtitle_text = plan.get("subtitle") or ""

            if is_special_hl:
                hero_img = f'<img class="hero-image" src="{hero_uri}" style="object-position:{hero_pos};" alt="">' if hero_uri else ""
                tag_line = f"★ Moment Clé · {date_lbl}" if date_lbl else f"★ Moment Clé · Chapitre {ch_idx:02d}"
                if subtitle_text:
                    tag_line += f" — {subtitle_text.upper()}"
                body_pages.append(f"""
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
                # Split éditorial 36/64 : panneau noir mat à gauche + photo Hero 100 % ENTIÈRE centrée à droite !
                hero_slot = _render_slot(
                    hero, 110.0, 12.0, 175.0, 186.0, img_uris, img_dims, audits, allow_cover=False, border=True
                )
                tag_meta = f"Chapitre {ch_idx:02d} · {date_lbl}" if date_lbl else f"Chapitre {ch_idx:02d} · {country_name}"
                body_pages.append(f"""
                <div class="page chapter-split">
                    <div class="left-panel">
                        <div class="big-num">{ch_idx:02d}</div>
                        <div class="chapter-tag">{_esc(tag_meta)}</div>
                        <div class="chapter-title">{_esc(display_title)}</div>
                        {f'<div class="chapter-subtitle">{_esc(subtitle_text)}</div>' if subtitle_text else ''}
                        <div class="gold-rule"></div>
                        {f'<div class="intro">{_esc(intro_text)}</div>' if intro_text else ''}
                    </div>
                    {hero_slot}
                </div>
                """)
            page_num += 1
            last_was_chapter_open = True

        # Pages conçues par Gemini Pro (avec préservation de TOUTES les photos nettes du chapitre)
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
                body_pages.append(
                    _render_planned_page(
                        pg.get("layout", "diptyque"),
                        p_rows,
                        country_name,
                        header_title,
                        img_uris,
                        img_dims,
                        audits,
                        page_num,
                    )
                )
            # Placer aussi les éventuelles photos nettes oubliées par le JSON Gemini (on ne perd rien !)
            working_rows = [r for r in working_rows if int(r["fileid"]) not in used_fids]

        # Moteur de mise en page automatique varié (7 gabarits) pour le reste / repli
        idx = 0
        n = len(working_rows)
        layout_cycle = 0
        while idx < n:
            last_was_chapter_open = False
            rem = n - idx
            r0 = working_rows[idx]
            page_num += 1

            if (rem == 1 and _is_landscape(r0, img_dims) and _is_hero_sharp(r0, audits)) or (
                r0.get("is_favorite") and _is_landscape(r0, img_dims) and _is_hero_sharp(r0, audits)
            ) or (layout_cycle % 6 == 4 and _is_landscape(r0, img_dims) and _is_hero_sharp(r0, audits) and rem >= 4):
                body_pages.append(
                    _render_planned_page("full_bleed", [r0], country_name, header_title, img_uris, img_dims, audits, page_num)
                )
                idx += 1
            elif rem == 1:
                body_pages.append(
                    _render_planned_page("cinema_wide", [r0], country_name, header_title, img_uris, img_dims, audits, page_num)
                )
                idx += 1
            elif rem == 2 or (layout_cycle % 5 == 0 and rem >= 2) or (
                rem >= 2 and _is_portrait(working_rows[idx], img_dims) and _is_portrait(working_rows[idx + 1], img_dims)
            ):
                body_pages.append(
                    _render_planned_page("diptyque", working_rows[idx: idx + 2], country_name, header_title, img_uris, img_dims, audits, page_num)
                )
                idx += 2
            elif rem == 3 or (layout_cycle % 5 in (1, 2) and rem >= 3):
                trio = [working_rows[idx], working_rows[idx + 1], working_rows[idx + 2]]
                all_land = all(_is_landscape(rr, img_dims) for rr in trio)
                if all_land and layout_cycle % 3 == 0:
                    body_pages.append(
                        _render_planned_page("mosaic_3_top", trio, country_name, header_title, img_uris, img_dims, audits, page_num)
                    )
                else:
                    p_idx = next((k for k, rr in enumerate(trio) if _is_portrait(rr, img_dims)), 0)
                    ordered_trio = [trio[p_idx]] + [rr for k, rr in enumerate(trio) if k != p_idx]
                    ly = "triptyque_left" if layout_cycle % 2 == 0 else "triptyque_right"
                    body_pages.append(
                        _render_planned_page(ly, ordered_trio, country_name, header_title, img_uris, img_dims, audits, page_num)
                    )
                idx += 3
            else:
                quad = working_rows[idx: idx + 4]
                body_pages.append(
                    _render_planned_page("quad", quad, country_name, header_title, img_uris, img_dims, audits, page_num)
                )
                idx += len(quad)

            layout_cycle += 1

    # ---------- 2. Sommaire Éditorial (avec numéros de pages exacts !) ----------
    toc_items_html = ""
    for ent in toc_entries[:11]:
        sub_txt = f"{ent['date']} · {ent['subtitle']}" if ent["date"] else ent["subtitle"]
        toc_items_html += (
            f'<div class="toc-item">'
            f'<span class="toc-num">{ent["num"]:02d}</span>'
            f'<span class="toc-name">{_esc(ent["title"])}</span>'
            f'<span class="toc-folio">{ent["page"]:02d}</span>'
            f'<span class="toc-sub">{_esc(sub_txt[:72])}</span>'
            f"</div>"
        )

    toc_html = f"""
    <div class="page toc-page">
        <div class="toc-left">
            <div class="toc-tag">Sommaire</div>
            <div class="toc-title">{_esc(country_name)}</div>
            <div class="toc-rule"></div>
            <div class="toc-period">{_esc(period_str)}</div>
            <div class="toc-stats">
                {len(all_rows)} photographies sélectionnées<br>
                {len(chapters)} chapitres chronologiques<br>
                {page_num + 1} pages · Édition Collector
            </div>
        </div>
        <div class="toc-right">
            {toc_items_html}
        </div>
    </div>
    """

    # ---------- 5. Clôture ----------
    page_num += 1
    closing_html = f"""
    <div class="page closing">
        <div class="frame-line"></div>
        <div class="box">
            <div class="gold-line"></div>
            <div class="country-title">{_esc(country_name.upper())}</div>
            <div class="period">{_esc(period_str)}</div>
            <div class="stats">
                {len(all_rows)} photographies &nbsp;·&nbsp; {len(chapters)} chapitres &nbsp;·&nbsp; {page_num} pages
            </div>
        </div>
    </div>
    """

    all_pages_html = [cover_html, toc_html, map_html] + body_pages + [closing_html]
    html_doc = f"""<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="utf-8">
    <title>Livre Photo — {_esc(country_name)}</title>
    <style>{css}</style>
</head>
<body>
    {''.join(all_pages_html)}
</body>
</html>"""
    return html_doc, page_num


def _enrich_rows_with_country_steps(
    rows: list[dict[str, Any]],
    country_steps: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rattache les photos aux vraies étapes Polarsteps du pays (remplace les sous-districts GeoNames obscurs)."""
    if not country_steps:
        return rows
    valid_steps = [st for st in country_steps if st.get("lat") is not None and st.get("lon") is not None and st.get("name")]
    if not valid_steps:
        return rows

    out: list[dict[str, Any]] = []
    for r in rows:
        rc = dict(r)
        cur_step = (rc.get("step_name") or "").strip()
        needs_step = (not cur_step) or cur_step.lower().startswith(("kecamatan ", "kabupaten ", "subdistrict"))
        lat = rc.get("gps_lat") if rc.get("gps_lat") is not None else rc.get("loc_lat")
        lon = rc.get("gps_lon") if rc.get("gps_lon") is not None else rc.get("loc_lon")
        if needs_step and lat is not None and lon is not None:
            best_st = min(
                valid_steps,
                key=lambda st: haversine_km(float(lat), float(lon), float(st["lat"]), float(st["lon"])),
            )
            if haversine_km(float(lat), float(lon), float(best_st["lat"]), float(best_st["lon"])) <= 45.0:
                rc["step_name"] = str(best_st["name"]).strip()
        out.append(rc)
    return out


def _are_too_similar_for_same_page(r1: dict[str, Any], r2: dict[str, Any]) -> bool:
    """Empêche deux photos trop similaires (pHash proche ou rafale < 90s) de se retrouver côte à côte sur la même page."""
    pdist = _phash_distance(r1.get("phash"), r2.get("phash"))
    if pdist is not None and pdist <= 14:
        return True
    if r1.get("taken_source") in ("exif", "filename") and r2.get("taken_source") in ("exif", "filename"):
        t1, t2 = _parse_ts(r1.get("taken_at")), _parse_ts(r2.get("taken_at"))
        if t1 is not None and t2 is not None and abs(t1 - t2) <= 90.0:
            if pdist is None or pdist <= 20:
                return True
    return False


def _decluster_chapter_order(rows: list[dict[str, Any]], is_highlight: bool = False) -> list[dict[str, Any]]:
    """Sépare localement deux photos trop similaires qui se suivraient sur une même page (sans casser la chronologie)."""
    if is_highlight or len(rows) <= 3:
        return list(rows)
    res = list(rows)
    for i in range(len(res) - 1):
        if _are_too_similar_for_same_page(res[i], res[i + 1]):
            for j in range(i + 2, min(len(res), i + 6)):
                if not _are_too_similar_for_same_page(res[i], res[j]):
                    res[i + 1], res[j] = res[j], res[i + 1]
                    break
    return res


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
    target_count: int | None = None,
) -> int:
    """Construit le Livre Photo PDF Collector (OpenCV audit HD + Gemini Pro storyboard + WeasyPrint)."""
    try:
        from weasyprint import HTML
    except ImportError:
        log.error("WeasyPrint n'est pas installé. pip install weasyprint")
        return 0

    rows = [r for r in selected_rows if int(r["fileid"]) in img_map]
    if not rows:
        return 0
    step_descriptions = step_descriptions or {}

    # Filtrer les étapes Polarsteps STRICTEMENT sur ce pays (corrige la carte + la chronologie + le contexte !)
    cc_up = (country_code or "").strip().upper()
    cn_low = (country_name or "").strip().casefold()
    country_steps: list[dict[str, Any]] = []
    for st in (polarsteps_steps or []):
        st_cc = (st.get("country_code") or "").strip().upper()
        st_cn = (st.get("country_name") or "").strip().casefold()
        if (cc_up and st_cc == cc_up) or (cn_low and st_cn == cn_low) or (not cc_up and not cn_low):
            country_steps.append(st)

    # Dates & descriptions des étapes Polarsteps du pays (vraie colonne SQLite: `start_at` !)
    step_dates: dict[str, str] = {}
    country_step_desc: dict[str, str] = dict(step_descriptions)
    for st in country_steps:
        sname = (st.get("name") or "").strip().casefold()
        sdate = (st.get("start_at") or st.get("start_date") or "").strip()
        sdesc = (st.get("description") or "").strip()
        if sname and sdate and sname not in step_dates:
            step_dates[sname] = sdate
        if sname and sdesc:
            country_step_desc[sname] = sdesc
    step_descriptions = country_step_desc

    # Enrichir les photos avec les vrais noms d'étapes Polarsteps du pays
    rows = _enrich_rows_with_country_steps(rows, country_steps)

    # 1. Audit qualité HD OpenCV en parallèle (netteté locale + visages + focus)
    audits: dict[int, PhotoAudit] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {int(r["fileid"]): pool.submit(audit_photo_file, img_map[int(r["fileid"])]) for r in rows}
        for fid, fut in futs.items():
            au = fut.result()
            if au is not None:
                audits[fid] = au

    # Écarter impitoyablement les photos floues détectées par OpenCV OU par la netteté SQLite (hors Favoris & Moments Clés)
    sharp_rows: list[dict[str, Any]] = []
    blur_rejected = 0
    for r in rows:
        fid = int(r["fileid"])
        au = audits.get(fid)
        is_prot = bool(r.get("is_favorite")) or (match_highlight(r, highlights) is not None)
        sql_sh = r.get("sharpness")
        sql_blur = (sql_sh is not None and 0.0 < float(sql_sh) < 70.0)
        if not is_prot and ((au is not None and au.is_blurry) or sql_blur):
            blur_rejected += 1
            continue
        sharp_rows.append(r)

    if len(sharp_rows) >= max(8, len(rows) // 2):
        rows = sharp_rows
        if blur_rejected:
            log.info("Audit HD OpenCV (%s) : %d photo(s) floue(s)/hors-focus écartée(s)", country_name, blur_rejected)

    # Si on avait sur-échantillonné pour compenser les flous, ramener proprement à target_count (en gardant Favoris & Moments Clés)
    if target_count and len(rows) > target_count:
        protected = [r for r in rows if r.get("is_favorite") or match_highlight(r, highlights) is not None]
        others = [r for r in rows if not (r.get("is_favorite") or match_highlight(r, highlights) is not None)]
        others.sort(
            key=lambda r: (
                audits[int(r["fileid"])].hd_quality if int(r["fileid"]) in audits else 60.0,
                float(r.get("ai_score") or r.get("quality_score") or 50.0),
            ),
            reverse=True,
        )
        keep_others = max(0, target_count - len(protected))
        rows = protected + others[:keep_others]

    # 2. Regroupement chronologique strict en chapitres propres + anti-similarité intra-page
    raw_chapters = _build_clean_chapters(rows, highlights=highlights, step_dates=step_dates, min_chapter_photos=5)
    chapters = [
        (lbl, _decluster_chapter_order(items, is_highlight=lbl.startswith("★ ")))
        for lbl, items in raw_chapters
    ]
    period_str = _format_period_fr(
        [r.get("taken_at") or "" for r in rows if r.get("taken_source") in ("exif", "filename")]
    )

    # 3. Carte Satellite HD filtrée STRICTEMENT sur le pays
    map_data_uri = None
    stops: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="map_hd_pro_") as mtmp:
        map_png = Path(mtmp) / "map_hd.png"
        stops = render_country_map_hd(
            rows,
            map_png,
            polarsteps_steps=country_steps or polarsteps_steps,
            polarsteps_trace=polarsteps_trace,
            country_code=country_code,
            country_name=country_name,
            offline_fallback=offline_map,
        )
        if map_png.exists():
            map_data_uri = _png_to_data_uri(map_png)

    # 4. Préparer les images (EXIF transpose + micro-développement Tirage Galerie)
    img_uris: dict[int, str] = {}
    img_dims: dict[int, tuple[int, int]] = {}
    needed_fids = {int(r["fileid"]) for _, items in chapters for r in items}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {fid: pool.submit(prepare_gallery_image_asset, img_map[fid]) for fid in needed_fids if fid in img_map}
        for fid, fut in futs.items():
            asset = fut.result()
            if asset is not None:
                uri, w, h = asset
                img_uris[fid] = uri
                img_dims[fid] = (w, h)

    # 5. Storyboard chronologique & textes éditoriaux conçus par Gemini Pro
    chapter_plans = plan_chapter_layouts_gemini(
        country_name=country_name,
        chapters=chapters,
        img_map=img_map,
        img_dims=img_dims,
        audits=audits,
        step_descriptions=step_descriptions,
    )

    # 6. Rendu PDF WeasyPrint
    html_doc, total_pages = _build_html(
        country_name=country_name,
        period_str=period_str,
        chapters=chapters,
        img_uris=img_uris,
        img_dims=img_dims,
        audits=audits,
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
    target_per_country: int = 220,
    only_country: str | None = None,
    geo: GeoEngine | None = None,
    image_fetcher: Any | None = None,
    offline_map: bool = False,
    highlights: list[dict[str, Any]] | None = None,
    work_dir: str = "/_Tri_Polarsteps_Bot/_bot",
) -> list[dict[str, Any]]:
    """Génère le dossier Best-of + le Livre Photo PDF Collector pour chaque pays."""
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
    step_dates: dict[str, str] = {}
    for st in all_steps:
        desc = (st.get("description") or "").strip()
        name = (st.get("name") or "").strip().casefold()
        sdate = (st.get("start_at") or st.get("start_date") or "").strip()
        if name and desc and len(desc) > len(step_descriptions.get(name, "")):
            step_descriptions[name] = desc
        if name and sdate and name not in step_dates:
            step_dates[name] = sdate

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
        # Sur-échantillonner +20% avant l'audit anti-flou HD OpenCV pour atteindre pleinement target_per_country
        oversample_target = min(len(crows), int(round(target_per_country * 1.20))) if len(crows) > target_per_country else target_per_country
        selected = curate_country_photos_ai(
            crows,
            target_count=oversample_target,
            pcloud_host=pcloud_host,
            publink_code=publink_code if image_fetcher is None else None,
            highlights=active_highlights,
            favorite_names=favorite_names,
            step_dates=step_dates,
        )
        log.info("Livre Photo Pro %s : %d photo(s) présélectionnée(s) sur %d (cible finale %d)", cname, len(selected), len(crows), target_per_country)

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
            for idx, r in enumerate(selected[:target_per_country], start=1):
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
                target_count=target_per_country,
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
                "selected": min(len(selected), target_per_country),
                "total_in_country": len(crows),
                "pdf_pages": pages,
                "pdf_size_mb": pdf_size_mb,
                "copied_bestof": copied_bestof,
            })

    return results


def _load_pcloud_favorites(pc: PCloudClient, work_dir: str) -> set[str]:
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
