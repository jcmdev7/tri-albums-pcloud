"""Générateur de Livres Photo Pro — Édition HTML/CSS éditorial (WeasyPrint).

Rendu de niveau éditeur de livre photo (style National Geographic / beau livre) :
- Polices éditoriales système (DejaVu Serif pour les titres, DejaVu Sans pour le corps)
- Mise en page magazine variée via Flexbox (compatible WeasyPrint) :
  * Pleine page cinéma, diptyque, triptyque, grille 2x2
- Ouvertures de chapitre immersives (photo hero plein cadre + titre + intro éditoriale)
- Carte satellite HD intégrée avec légende numérotée
- Pas de rognage des photos (fit centré, fond sombre)
- Contexte événementiel : anniversaires, moments clés, légendes par chapitre
- Images embarquées en base64 (évite les problèmes de fichiers temporaires)
"""

from __future__ import annotations

import base64
import logging
import re
import tempfile
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib.pagesizes import landscape, A4

from .ai_curator import generate_chapter_editorials_gemini, match_highlight
from .db import StateDB
from .geo import GeoEngine, get_geo_engine, normalize_text
from .map_renderer import render_country_map_hd
from .pcloud import PCloudClient, PCloudError
from .resolver import sanitize_folder_segment

log = logging.getLogger("book_pdf_pro")

PAGE_W, PAGE_H = landscape(A4)  # 297 x 210 mm

# Palette éditoriale « National Geographic »
COL_BG = "#0A0E17"        # Fond charbon très profond
COL_SURFACE = "#161E2C"   # Panneaux sombres
COL_BORDER = "#2A3A4F"    # Filets subtils
COL_TEXT = "#F4F6F9"      # Blanc doux
COL_MUTED = "#9AA5B2"     # Gris argenté
COL_GOLD = "#E5A93C"      # Or éditorial
COL_GOLD_DIM = "#A17424"

MONTHS_FR = {
    "01": "Janvier", "02": "Février", "03": "Mars", "04": "Avril",
    "05": "Mai", "06": "Juin", "07": "Juillet", "08": "Août",
    "09": "Septembre", "10": "Octobre", "11": "Novembre", "12": "Décembre",
}

BOOKS_ROOT = "/_Tri_Polarsteps_Bot/Livres_Photo_Pro"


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


def _is_landscape(row: dict[str, Any]) -> bool:
    return (row.get("width") or 0) >= (row.get("height") or 0)


def _caption_for(row: dict[str, Any]) -> str:
    d = _format_date_fr(row.get("taken_at")) if row.get("taken_source") in ("exif", "filename") else ""
    place = row.get("city_name") or row.get("step_name") or ""
    return " · ".join(p for p in (place, d) if p)


def _img_to_data_uri(path: Path) -> str:
    """Encode une image en data URI base64 pour l'embarquer dans le HTML."""
    try:
        data = path.read_bytes()
        b64 = base64.b64encode(data).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception as exc:
        log.warning("Impossible d'encoder l'image %s : %s", path, exc)
        return ""


def _photo_img(row: dict[str, Any], img_data_uris: dict[int, str]) -> str:
    """Retourne la balise  pour une photo, ou chaîne vide si indisponible."""
    uri = img_data_uris.get(int(row["fileid"]), "")
    if uri:
        return f'<img src="{uri}" alt="photo">'
    return ""


# ------------------------------------------------------------------ Template HTML/CSS

def _build_css() -> str:
    return f"""
    @page {{
        size: {PAGE_W}mm {PAGE_H}mm;
        margin: 0;
        background: {COL_BG};
    }}

    * {{ box-sizing: border-box; margin: 0; padding: 0; }}

    html, body {{
        width: {PAGE_W}mm;
        height: {PAGE_H}mm;
        background: {COL_BG};
        color: {COL_TEXT};
        font-family: 'DejaVu Sans', sans-serif;
        font-size: 10px;
        line-height: 1.4;
    }}

    @font-face {{
        font-family: 'DejaVu Serif';
        src: local('DejaVu Serif');
    }}
    @font-face {{
        font-family: 'DejaVu Serif';
        font-weight: 700;
        src: local('DejaVu Serif Bold');
    }}
    @font-face {{
        font-family: 'DejaVu Serif';
        font-style: italic;
        src: local('DejaVu Serif Italic');
    }}

    .page {{
        width: {PAGE_W}mm;
        height: {PAGE_H}mm;
        background: {COL_BG};
        page-break-after: always;
        position: relative;
        overflow: hidden;
    }}

    .page:last-child {{ page-break-after: avoid; }}

    /* ========== COUVERTURE ========== */
    .cover {{
        position: relative;
        width: 100%;
        height: 100%;
        background: {COL_BG};
    }}

    .cover .bg-image {{
        position: absolute;
        top: 0; left: 0;
        width: 100%; height: 100%;
        object-fit: cover;
        z-index: 1;
    }}

    .cover .overlay {{
        position: absolute;
        top: 0; left: 0;
        width: 100%; height: 100%;
        background: linear-gradient(to bottom, transparent 0%, rgba(10,14,23,0.92) 60%, {COL_BG} 100%);
        z-index: 2;
    }}

    .cover .content {{
        position: absolute;
        bottom: 0; left: 0;
        width: 100%;
        padding: 20mm;
        box-sizing: border-box;
        z-index: 3;
    }}

    .cover .tag {{
        display: inline-block;
        font-family: 'DejaVu Sans';
        font-size: 9px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 12mm;
    }}

    .cover .title {{
        font-family: 'DejaVu Serif';
        font-size: 42px;
        font-weight: 700;
        color: {COL_TEXT};
        line-height: 1.1;
        margin-bottom: 6mm;
    }}

    .cover .subtitle {{
        font-family: 'DejaVu Sans';
        font-size: 13px;
        color: #CBD5E1;
        line-height: 1.5;
    }}

    .cover .gold-bar {{
        position: absolute;
        left: 20mm;
        bottom: 20mm;
        width: 3mm;
        height: 40mm;
        background: {COL_GOLD};
    }}

    /* ========== CARTE ========== */
    .map-page {{
        position: relative;
        width: 100%;
        height: 100%;
        background: {COL_BG};
    }}

    .map-page .header {{
        position: absolute;
        top: 12mm; left: 16mm;
        right: 16mm;
        z-index: 5;
    }}

    .map-page .tag {{
        font-family: 'DejaVu Sans';
        font-size: 8px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 2mm;
    }}

    .map-page .country-title {{
        font-family: 'DejaVu Serif';
        font-size: 24px;
        font-weight: 700;
        color: {COL_TEXT};
        margin-bottom: 3mm;
    }}

    .map-page .gold-line {{
        width: 34mm;
        height: 1.2px;
        background: {COL_GOLD};
        margin-bottom: 2mm;
    }}

    .map-page .map-container {{
        position: absolute;
        top: 16mm; left: 16mm;
        width: 172mm; height: 162mm;
        border: 0.8px solid {COL_BORDER};
        background: #0B1420;
        z-index: 3;
        overflow: hidden;
    }}

    .map-page .map-container img {{
        width: 100%; height: 100%;
        object-fit: cover;
    }}

    .map-page .legend {{
        position: absolute;
        top: 16mm; right: 16mm;
        width: 74mm; height: 162mm;
        background: {COL_SURFACE};
        border: 0.8px solid {COL_BORDER};
        border-radius: 3mm;
        padding: 6mm;
        box-sizing: border-box;
        z-index: 4;
    }}

    .map-page .legend-title {{
        font-family: 'DejaVu Sans';
        font-size: 9px;
        font-weight: 700;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 4mm;
    }}

    .map-page .stop {{
        margin-bottom: 4.5mm;
        page-break-inside: avoid;
    }}

    .map-page .stop-row {{
        display: flex;
        align-items: center;
        margin-bottom: 1mm;
    }}

    .map-page .stop-number {{
        display: inline-block;
        width: 6mm; height: 6mm;
        background: {COL_GOLD};
        color: {COL_BG};
        font-family: 'DejaVu Sans';
        font-size: 8px;
        font-weight: 700;
        text-align: center;
        line-height: 6mm;
        border-radius: 50%;
        margin-right: 3mm;
        flex-shrink: 0;
    }}

    .map-page .stop-name {{
        font-family: 'DejaVu Sans';
        font-size: 8.5px;
        font-weight: 700;
        color: {COL_TEXT};
        max-width: 38mm;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }}

    .map-page .stop-date {{
        margin-left: auto;
        font-family: 'DejaVu Sans';
        font-size: 7px;
        color: {COL_MUTED};
        font-style: italic;
    }}

    /* ========== CHAPITRE ========== */
    .chapter-open {{
        position: relative;
        width: 100%;
        height: 100%;
        background: {COL_BG};
    }}

    .chapter-open .hero-image {{
        position: absolute;
        top: 0; left: 0;
        width: 100%; height: 100%;
        object-fit: cover;
        z-index: 1;
    }}

    .chapter-open .overlay {{
        position: absolute;
        top: 0; left: 0;
        width: 100%; height: 100%;
        background: linear-gradient(to bottom, transparent 0%, rgba(10,14,23,0.92) 55%, {COL_BG} 100%);
        z-index: 2;
    }}

    .chapter-open .content {{
        position: absolute;
        bottom: 0; left: 0;
        width: 100%;
        padding: 20mm;
        box-sizing: border-box;
        z-index: 3;
    }}

    .chapter-open .chapter-tag {{
        display: inline-block;
        font-family: 'DejaVu Sans';
        font-size: 8.5px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: {COL_GOLD};
        margin-bottom: 10mm;
    }}

    .chapter-open .chapter-title {{
        font-family: 'DejaVu Serif';
        font-size: 30px;
        font-weight: 700;
        color: {COL_TEXT};
        line-height: 1.15;
        margin-bottom: 6mm;
        max-width: 90%;
    }}

    .chapter-open .intro {{
        font-family: 'DejaVu Serif';
        font-size: 12px;
        font-style: italic;
        color: #E2E8F0;
        line-height: 1.5;
        max-width: 85%;
    }}

    .chapter-open .hero-caption {{
        position: absolute;
        bottom: 16mm; right: 20mm;
        font-family: 'DejaVu Sans';
        font-size: 8px;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        color: {COL_GOLD};
        z-index: 3;
        max-width: 70mm;
    }}

    /* ========== GALERIE ========== */
    .gallery-page {{
        position: relative;
        width: 100%;
        height: 100%;
        background: {COL_BG};
        padding: 12mm 14mm;
        box-sizing: border-box;
    }}

    .gallery-page .page-header {{
        margin-bottom: 6mm;
        border-bottom: 0.5px solid {COL_BORDER};
        padding-bottom: 3mm;
    }}

    .gallery-page .page-title {{
        font-family: 'DejaVu Sans';
        font-size: 8px;
        font-weight: 700;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: {COL_GOLD};
    }}

    .gallery-page .page-number {{
        position: absolute;
        bottom: 8mm; left: 50%;
        transform: translateX(-50%);
        font-family: 'DejaVu Sans';
        font-size: 8px;
        color: {COL_MUTED};
    }}

    /* Layouts via Flexbox (compatible WeasyPrint, pas de CSS Grid) */
    .gallery-layout {{
        display: flex;
        flex-wrap: wrap;
        gap: 5mm;
        width: 100%;
        height: calc(100% - 24mm);
    }}

    .gallery-layout.full {{ flex-direction: column; }}
    .gallery-layout.diptyque {{ flex-direction: row; }}
    .gallery-layout.triptyque {{ flex-direction: row; }}
    .gallery-layout.quad {{ flex-direction: row; flex-wrap: wrap; }}

    .photo-cell {{
        position: relative;
        background: #06080D;
        border: 0.5px solid {COL_BORDER};
        overflow: hidden;
        flex: 1 1 0;
    }}

    .photo-cell img {{
        width: 100%; height: 100%;
        object-fit: contain;
        background: #06080D;
        display: block;
    }}

    .photo-cell.full {{ flex-basis: 100%; height: 100%; }}
    .photo-cell.diptyque {{ flex-basis: calc(50% - 2.5mm); height: 100%; }}
    .photo-cell.quad {{ flex-basis: calc(50% - 2.5mm); height: calc(50% - 2.5mm); }}
    .photo-cell.triptyque-left {{ flex-basis: 55%; height: 100%; }}
    .photo-cell.triptyque-right-top {{ flex-basis: 45%; height: calc(50% - 2.5mm); }}
    .photo-cell.triptyque-right-bottom {{ flex-basis: 45%; height: calc(50% - 2.5mm); }}

    .photo-caption {{
        position: absolute;
        bottom: 0; left: 0; right: 0;
        padding: 2mm 3mm;
        background: linear-gradient(to top, rgba(10,14,23,0.85) 0%, transparent 100%);
        font-family: 'DejaVu Sans';
        font-size: 7px;
        color: {COL_MUTED};
        line-height: 1.3;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}

    /* Triptyque : conteneur droit avec deux photos empilées */
    .triptyque-right {{
        display: flex;
        flex-direction: column;
        gap: 5mm;
        flex-basis: 45%;
        height: 100%;
    }}

    /* ========== CLÔTURE ========== */
    .closing {{
        position: relative;
        width: 100%;
        height: 100%;
        background: {COL_BG};
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
        padding: 20mm;
        box-sizing: border-box;
    }}

    .closing .gold-line {{
        width: 40mm;
        height: 1.2px;
        background: {COL_GOLD};
        margin-bottom: 12mm;
    }}

    .closing .country-title {{
        font-family: 'DejaVu Serif';
        font-size: 30px;
        font-weight: 700;
        color: {COL_TEXT};
        line-height: 1.2;
        margin-bottom: 6mm;
    }}

    .closing .period {{
        font-family: 'DejaVu Sans';
        font-size: 12px;
        color: {COL_MUTED};
        margin-bottom: 4mm;
    }}

    .closing .stats {{
        font-family: 'DejaVu Sans';
        font-size: 9.5px;
        color: {COL_TEXT};
    }}
    """


def _build_html(
    country_name: str,
    period_str: str,
    chapters: list[tuple[str, list[dict[str, Any]]]],
    img_data_uris: dict[int, str],
    map_data_uri: str | None,
    stops: list[dict[str, Any]],
    editorials: dict[str, dict[str, str]],
    page_num: int = 0,
) -> str:
    """Construit le document HTML complet pour un livre photo pays."""
    css = _build_css()
    pages_html: list[str] = []

    # ---------- Couverture ----------
    cover_row = chapters[0][1][0] if chapters else None
    cover_img = ""
    if cover_row:
        cover_uri = img_data_uris.get(int(cover_row["fileid"]), "")
        if cover_uri:
            cover_img = f'<img class="bg-image" src="{cover_uri}" alt="couverture">'

    pages_html.append(f"""
    <div class="page cover">
        {cover_img}
        <div class="overlay"></div>
        <div class="gold-bar"></div>
        <div class="content">
            <div class="tag">Carnet de Voyage &nbsp;·&nbsp; Édition Galerie</div>
            <div class="title">{country_name.upper()}</div>
            <div class="subtitle">
                {period_str}<br>
                {len(chapters)} chapitres &nbsp;·&nbsp; {sum(len(items) for _, items in chapters)} photographies
            </div>
        </div>
    </div>
    """)

    # ---------- Carte ----------
    map_img_html = f'<img src="{map_data_uri}" alt="carte">' if map_data_uri else ""

    stops_html = ""
    if stops:
        for s in stops:
            d_label = _format_date_fr(s.get("start_date"))
            stops_html += f"""
            <div class="stop">
                <div class="stop-row">
                    <span class="stop-number">{s['num']}</span>
                    <span class="stop-name">{s['name'][:26]}</span>
                    <span class="stop-date">{d_label[:16]}</span>
                </div>
            </div>
            """
    else:
        for idx, (ch_name, items) in enumerate(chapters[:16], start=1):
            stops_html += f"""
            <div class="stop">
                <div class="stop-row">
                    <span class="stop-number">{idx:02d}</span>
                    <span class="stop-name">{ch_name[:26]}</span>
                    <span class="stop-date">{len(items)} photos</span>
                </div>
            </div>
            """

    pages_html.append(f"""
    <div class="page map-page">
        <div class="header">
            <div class="tag">Itinéraire du Voyage</div>
            <div class="country-title">{country_name}</div>
            <div class="gold-line"></div>
        </div>
        <div class="map-container">{map_img_html}</div>
        <div class="legend">
            <div class="legend-title">Étapes Numérotées</div>
            {stops_html}
        </div>
    </div>
    """)

    # ---------- Chapitres ----------
    for ch_idx, (ch_title, ch_rows) in enumerate(chapters, start=1):
        is_special_hl = ch_title.startswith("★ ")
        ed = editorials.get(ch_title) or {}

        # Ouverture de chapitre (pleine page hero) pour les chapitres >= 5 photos ou Moments Clés
        if len(ch_rows) >= 5 or is_special_hl:
            hero = ch_rows[0]
            hero_uri = img_data_uris.get(int(hero["fileid"]), "")
            hero_img = f'<img class="hero-image" src="{hero_uri}" alt="hero">' if hero_uri else ""

            tag_line = f"Moment Clé &nbsp;·&nbsp; Chapitre {ch_idx:02d}" if is_special_hl else f"Chapitre {ch_idx:02d}"
            if ed.get("subtitle"):
                tag_line += f" &nbsp;—&nbsp; {ed['subtitle'].upper()}"

            intro_text = ed.get("intro") or ""
            hero_caption = ed.get("hero_caption") or _caption_for(hero)

            pages_html.append(f"""
            <div class="page chapter-open">
                {hero_img}
                <div class="overlay"></div>
                <div class="hero-caption">{hero_caption}</div>
                <div class="content">
                    <div class="chapter-tag">{tag_line}</div>
                    <div class="chapter-title">{ch_title.replace('★ ', '')}</div>
                    <div class="intro">{intro_text}</div>
                </div>
            </div>
            """)
            ch_rows = ch_rows[1:]  # le hero est déjà affiché

        # Pages de galerie
        idx = 0
        n = len(ch_rows)
        layout_cycle = 0
        while idx < n:
            rem = n - idx

            # Déterminer la mise en page
            if rem == 1 or (ch_rows[idx].get("is_favorite") and _is_landscape(ch_rows[idx])):
                # Pleine page
                r0 = ch_rows[idx]
                img_html = _photo_img(r0, img_data_uris)
                pages_html.append(f"""
                <div class="page gallery-page">
                    <div class="page-header">
                        <div class="page-title">{ch_title}</div>
                    </div>
                    <div class="gallery-layout full">
                        <div class="photo-cell full">{img_html}
                            <div class="photo-caption">{_caption_for(r0)}</div>
                        </div>
                    </div>
                    <div class="page-number">— {page_num + 1} —</div>
                </div>
                """)
                page_num += 1
                idx += 1
            elif rem == 2 or (layout_cycle % 4 == 0 and rem >= 2):
                # Diptyque
                cells = ""
                for k in (0, 1):
                    if idx + k >= n:
                        break
                    rk = ch_rows[idx + k]
                    img_html = _photo_img(rk, img_data_uris)
                    cells += f'<div class="photo-cell diptyque">{img_html}<div class="photo-caption">{_caption_for(rk)}</div></div>'

                pages_html.append(f"""
                <div class="page gallery-page">
                    <div class="page-header">
                        <div class="page-title">{ch_title}</div>
                    </div>
                    <div class="gallery-layout diptyque">
                        {cells}
                    </div>
                    <div class="page-number">— {page_num + 1} —</div>
                </div>
                """)
                page_num += 1
                idx += 2
            elif rem == 3 or (layout_cycle % 4 == 1 and rem >= 3):
                # Triptyque : 1 grande à gauche + 2 empilées à droite
                r0, r1, r2 = ch_rows[idx], ch_rows[idx + 1], ch_rows[idx + 2]
                img0 = _photo_img(r0, img_data_uris)
                img1 = _photo_img(r1, img_data_uris)
                img2 = _photo_img(r2, img_data_uris)

                pages_html.append(f"""
                <div class="page gallery-page">
                    <div class="page-header">
                        <div class="page-title">{ch_title}</div>
                    </div>
                    <div class="gallery-layout triptyque">
                        <div class="photo-cell triptyque-left">{img0}
                            <div class="photo-caption">{_caption_for(r0)}</div>
                        </div>
                        <div class="triptyque-right">
                            <div class="photo-cell triptyque-right-top">{img1}
                                <div class="photo-caption">{_caption_for(r1)}</div>
                            </div>
                            <div class="photo-cell triptyque-right-bottom">{img2}
                                <div class="photo-caption">{_caption_for(r2)}</div>
                            </div>
                        </div>
                    </div>
                    <div class="page-number">— {page_num + 1} —</div>
                </div>
                """)
                page_num += 1
                idx += 3
            elif layout_cycle % 4 == 2 and _is_landscape(ch_rows[idx]) and rem >= 5:
                # Pause respiration : pleine page
                r0 = ch_rows[idx]
                img_html = _photo_img(r0, img_data_uris)
                pages_html.append(f"""
                <div class="page gallery-page">
                    <div class="page-header">
                        <div class="page-title">{ch_title}</div>
                    </div>
                    <div class="gallery-layout full">
                        <div class="photo-cell full">{img_html}
                            <div class="photo-caption">{_caption_for(r0)}</div>
                        </div>
                    </div>
                    <div class="page-number">— {page_num + 1} —</div>
                </div>
                """)
                page_num += 1
                idx += 1
            else:
                # Grille 2x2
                cells = ""
                for k in range(4):
                    if idx + k >= n:
                        break
                    rk = ch_rows[idx + k]
                    img_html = _photo_img(rk, img_data_uris)
                    cells += f'<div class="photo-cell quad">{img_html}<div class="photo-caption">{_caption_for(rk)}</div></div>'

                pages_html.append(f"""
                <div class="page gallery-page">
                    <div class="page-header">
                        <div class="page-title">{ch_title}</div>
                    </div>
                    <div class="gallery-layout quad">
                        {cells}
                    </div>
                    <div class="page-number">— {page_num + 1} —</div>
                </div>
                """)
                page_num += 1
                idx += 4

            layout_cycle += 1

    # ---------- Clôture ----------
    total_photos = sum(len(items) for _, items in chapters)
    pages_html.append(f"""
    <div class="page closing">
        <div class="gold-line"></div>
        <div class="country-title">{country_name.upper()}</div>
        <div class="period">{period_str}</div>
        <div class="stats">
            {total_photos} photographies sélectionnées &nbsp;·&nbsp; {len(chapters)} chapitres &nbsp;·&nbsp; {page_num + 1} pages
        </div>
    </div>
    """)

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="utf-8">
    <title>Livre Photo — {country_name}</title>
    <style>{css}</style>
</head>
<body>
    {''.join(pages_html)}
</body>
</html>"""
    return html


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

    period_str = _format_period_fr([r.get("taken_at") or "" for r in rows if r.get("taken_source") in ("exif", "filename")])

    # Carte HD — encodée en base64 pour éviter les problèmes de fichiers temporaires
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
        map_data_uri = _img_to_data_uri(map_png)

    # Encoder toutes les images en base64 (évite les problèmes de fichiers temporaires supprimés)
    img_data_uris: dict[int, str] = {}
    for fid, p in img_map.items():
        uri = _img_to_data_uri(p)
        if uri:
            img_data_uris[fid] = uri

    # Construire HTML
    html = _build_html(
        country_name=country_name,
        period_str=period_str,
        chapters=chapters,
        img_data_uris=img_data_uris,
        map_data_uri=map_data_uri,
        stops=stops,
        editorials=editorials,
    )

    # Rendu PDF via WeasyPrint (base_url="" pour éviter les problèmes de résolution de chemins)
    HTML(string=html, base_url="").write_pdf(str(output_pdf))

    # Estimation du nombre de pages
    total_pages = 2  # couverture + carte
    for _, items in chapters:
        hero_shown = len(items) >= 5 or (items and items[0].get("is_favorite") and _is_landscape(items[0]))
        if hero_shown:
            total_pages += 1  # page d'ouverture hero
        remaining = len(items) - (1 if hero_shown else 0)
        if remaining > 0:
            total_pages += max(1, (remaining + 3) // 4)  # pages de galerie (max 4 photos/page)
    total_pages += 1  # clôture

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

        # Télécharger les images pour le PDF
        with tempfile.TemporaryDirectory(prefix="book_imgs_pro_") as tmp:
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
            country_pdf_dir = f"{country_dir}"
            real_pdf_dir, pdf_folder_id = pc.ensure_folder(country_pdf_dir)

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
                "bestof_copied": copied_bestof,
            })

    return results


def _load_pcloud_favorites(pc: PCloudClient, work_dir: str) -> set[str]:
    """Lit les ★ Favoris exportés depuis la page web."""
    import csv
    import io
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
