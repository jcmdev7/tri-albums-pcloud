"""Curation IA esthétique, émotionnelle & rédaction éditoriale pour les Livres Photo Pro.

Fonctionnalités :
1. Moments Clés garantis (`book_highlights`, ex. "07-07" -> "Anniversaire de mon fils", min 10 photos).
2. ★ Favoris de la page web garantis à 100 % et mis en valeur en grand format.
3. Curation CLIP Vision + Texte (sans biais Laplacien, élimination réelle des photos sans intérêt,
   diversité sémantique MMR 512D).
4. Directeur Artistique Gemini 2.5 Flash (activé automatiquement si `GEMINI_API_KEY` est configuré) :
   - Sélection humaine & émotionnelle sur planches-contacts 4x4 (repère sourires, enfants,
     fêtes, paysages forts, composition).
   - Rédaction éditoriale par chapitre : sous-titre poétique + introduction 2-3 phrases en français
     + légende évocatrice pour la photo Hero.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import os
import re
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps

log = logging.getLogger("ai_curator")

CLIP_VISION_MODEL = "Qdrant/clip-ViT-B-32-vision"
CLIP_TEXT_MODEL = "Qdrant/clip-ViT-B-32-text"

# Modèles Gemini par ordre de disponibilité & performance (surchargeable via GEMINI_MODEL)
GEMINI_MODELS_PRIORITY = [
    "gemini-2.5-pro",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "gemini-3.1-pro-preview",
]
_ACTIVE_GEMINI_MODEL: str | None = None
_LAST_GEMINI_CALL_TS: float = 0.0

POSITIVE_PROMPTS = [
    "a breathtaking award-winning travel landscape photograph with dramatic golden light",
    "an iconic temple, monument, volcano, rice terraces, waterfall, or stunning architecture",
    "a vivid joyful family travel portrait, smiling child, celebration, or emotional human moment",
    "a dramatic ocean sunset, turquoise lagoon, mountain panorama, or lush tropical scenery",
    "an authentic vibrant street scene, traditional boats, wildlife, or National Geographic photo",
]

NEGATIVE_PROMPTS = [
    "a boring accidental snapshot of a floor, road, pavement, concrete steps, wall, ceiling, or feet",
    "a tourist sign, map board, menu, receipt, ticket, price list, or text document",
    "a messy hotel room, bed, suitcase, airport gate, car dashboard, or bus interior",
    "an ordinary close-up of food on a plate, drink cup, or restaurant table",
    "an uninteresting blurry crowd, backs of people's heads, or poorly framed dull snapshot",
    "an empty blue sky with clouds and no landscape, no monument, and no human subject",
    "dull weeds, bushes, backyard concrete wall, fence, or mundane greenery with no interest",
]


def _phash_distance(h1: str | None, h2: str | None) -> int | None:
    """Distance de Hamming entre deux pHash hexadécimaux 64 bits valides."""
    if not h1 or not h2:
        return None
    try:
        v1, v2 = int(h1, 16), int(h2, 16)
        # Ignorer les pHash dégénérés / synthétiques à très faible entropie
        if v1.bit_count() < 8 or v2.bit_count() < 8:
            return None
        return (v1 ^ v2).bit_count()
    except Exception:
        return None


def _parse_ts(iso_str: str | None) -> float | None:
    if not iso_str or len(iso_str) < 19:
        return None
    try:
        from datetime import datetime
        return datetime.fromisoformat(iso_str.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def _is_near_duplicate(
    row: dict[str, Any],
    chosen: list[dict[str, Any]],
    img_vecs: dict[int, np.ndarray],
    max_cosine: float = 0.78,
    max_phash_dist: int = 10,
    burst_seconds: float = 45.0,
) -> bool:
    """Détecte les doublons visuels (pHash), sémantiques (CLIP) et rafales temporelles (selfies/rafales)."""
    fid = int(row["fileid"])
    v = img_vecs.get(fid)
    ph = row.get("phash")
    ts = _parse_ts(row.get("taken_at")) if row.get("taken_source") in ("exif", "filename") else None

    for prev in chosen:
        pfid = int(prev["fileid"])
        # 1. pHash quasi-identique (même cadrage / même photo légèrement recadrée)
        pdist = _phash_distance(ph, prev.get("phash"))
        if pdist is not None and pdist <= max_phash_dist:
            return True

        # 2. Similarité sémantique CLIP trop élevée
        pv = img_vecs.get(pfid)
        cos = float(np.dot(v, pv)) if (v is not None and pv is not None) else None
        if cos is not None and cos > max_cosine:
            return True

        # 3. Rafale temporelle (<= 45s d'écart : ex. 2 selfies ou 2 poses au même endroit)
        if ts is not None:
            pts = _parse_ts(prev.get("taken_at")) if prev.get("taken_source") in ("exif", "filename") else None
            if pts is not None and abs(ts - pts) <= burst_seconds:
                if (cos is not None and cos > 0.68) or (pdist is not None and pdist <= 16) or (cos is None and pdist is None):
                    return True
    return False


def match_highlight(row: dict[str, Any], highlights: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """Vérifie si une photo correspond à une date / moment clé (format 'AAAA-MM-JJ' ou 'MM-JJ')."""
    if not highlights:
        return None
    taken = row.get("taken_at") or ""
    if len(taken) < 10 or row.get("taken_source") not in ("exif", "filename"):
        return None
    ymd = taken[:10]
    md = taken[5:10]
    for h in highlights:
        target = str(h.get("date") or "").strip()
        if not target:
            continue
        if (len(target) == 10 and ymd == target) or (len(target) == 5 and md == target):
            return h
    return None


def _chapter_key(row: dict[str, Any], highlights: list[dict[str, Any]] | None = None) -> str:
    hl = match_highlight(row, highlights)
    if hl is not None:
        return f"★ {hl.get('title') or hl.get('date')}"
    place = row.get("step_name") or row.get("city_name") or "Découvertes"
    ym = (row.get("taken_at") or "")[:7] if row.get("taken_source") in ("exif", "filename") else ""
    return f"{ym} · {place}" if ym else str(place)


def _evenly_spaced(items: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    if len(items) <= cap:
        return list(items)
    idxs = np.linspace(0, len(items) - 1, num=cap, dtype=int)
    seen: set[int] = set()
    out: list[dict[str, Any]] = []
    for i in idxs:
        ii = int(i)
        if ii not in seen:
            seen.add(ii)
            out.append(items[ii])
    return out


def _download_thumbs_256(
    rows: list[dict[str, Any]],
    pcloud_host: str,
    publink_code: str,
    out_dir: Path,
    max_workers: int = 10,
) -> dict[int, Path]:
    session = requests.Session()
    base = pcloud_host.rstrip("/")

    def _fetch(r: dict[str, Any]) -> tuple[int, Path | None]:
        fid = int(r["fileid"])
        dest_id = int(r["dest_fileid"])
        target = out_dir / f"{fid}.jpg"
        try:
            resp = session.get(
                f"{base}/getpubthumb",
                params={"code": publink_code, "fileid": dest_id, "size": "256x256", "crop": 0},
                timeout=30,
            )
            if resp.status_code == 200 and resp.content and resp.content[:2] == b"\xff\xd8":
                target.write_bytes(resp.content)
                return fid, target
        except Exception:
            pass
        return fid, None

    out: dict[int, Path] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch, r) for r in rows if r.get("dest_fileid")]
        for fut in as_completed(futs):
            fid, p = fut.result()
            if p is not None:
                out[fid] = p
    return out


def _default_clip_image_embed(paths: list[Path]) -> np.ndarray:
    from fastembed import ImageEmbedding

    model = ImageEmbedding(model_name=CLIP_VISION_MODEL)
    vecs = list(model.embed([str(p) for p in paths]))
    mat = np.vstack(vecs).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.where(norms == 0, 1.0, norms)


def _default_clip_text_embed(texts: list[str]) -> np.ndarray:
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name=CLIP_TEXT_MODEL)
    vecs = list(model.embed(texts))
    mat = np.vstack(vecs).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.where(norms == 0, 1.0, norms)


def _build_contact_sheet(img_paths: list[Path], cols: int = 4, rows: int = 4, cell: int = 300) -> bytes:
    """Assemble des miniatures HD numérotées (1..N) sur une planche-contact sombre."""
    sheet = Image.new("RGB", (cols * cell, rows * cell), (12, 16, 23))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
    except Exception:
        font = ImageFont.load_default()

    for idx, p in enumerate(img_paths[: cols * rows]):
        r, c = divmod(idx, cols)
        try:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((cell - 8, cell - 8), Image.Resampling.LANCZOS)
                ox = c * cell + (cell - im.width) // 2
                oy = r * cell + (cell - im.height) // 2
                sheet.paste(im, (ox, oy))
        except Exception:
            pass
        bx, by = c * cell + 6, r * cell + 6
        draw.rectangle((bx, by, bx + 40, by + 30), fill=(212, 165, 72))
        draw.text((bx + 7, by + 3), str(idx + 1), fill=(11, 13, 18), font=font)

    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _candidate_gemini_models() -> list[str]:
    env_model = (os.environ.get("GEMINI_MODEL") or "").strip()
    models: list[str] = []
    if env_model:
        models.append(env_model)
    if _ACTIVE_GEMINI_MODEL and _ACTIVE_GEMINI_MODEL not in models:
        models.append(_ACTIVE_GEMINI_MODEL)
    for m in GEMINI_MODELS_PRIORITY:
        if m not in models:
            models.append(m)
    return models


def _call_gemini_json(session: requests.Session, api_key: str, prompt: str, jpeg_bytes: bytes) -> dict[str, Any] | None:
    global _ACTIVE_GEMINI_MODEL, _LAST_GEMINI_CALL_TS
    b64_img = base64.b64encode(jpeg_bytes).decode("ascii")
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
            ]
        }],
        "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
    }
    last_exc: Exception | None = None
    for model_name in _candidate_gemini_models():
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        for attempt in range(4):
            # Cadencement doux (2.2s entre appels) pour éviter les rafales 429 du tier gratuit
            elapsed = time.time() - _LAST_GEMINI_CALL_TS
            if _LAST_GEMINI_CALL_TS > 0 and elapsed < 2.2:
                time.sleep(2.2 - elapsed)
            _LAST_GEMINI_CALL_TS = time.time()
            try:
                resp = session.post(url, json=payload, timeout=65)
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(3 * (attempt + 1))
                    continue
                break
            if resp.status_code in (400, 403, 404):
                last_exc = requests.HTTPError(f"{resp.status_code} on {model_name}", response=resp)
                break
            if resp.status_code == 429:
                # Si ce n'est pas encore le modèle verrouillé et qu'il renvoie 429 dès le 2e essai -> passer au modèle suivant
                if _ACTIVE_GEMINI_MODEL != model_name and attempt >= 1:
                    last_exc = requests.HTTPError(f"429 quota on {model_name}", response=resp)
                    break
                wait = min(20, 4 * (attempt + 1))
                log.info("Gemini (%s) HTTP 429, nouvel essai %d/4 dans %ds...", model_name, attempt + 1, wait)
                time.sleep(wait)
                last_exc = requests.HTTPError(f"429 on {model_name}", response=resp)
                continue
            if resp.status_code in (500, 502, 503, 504):
                wait = min(20, 3 * (attempt + 1))
                log.info("Gemini (%s) HTTP %s, nouvel essai %d/4 dans %ds...", model_name, resp.status_code, attempt + 1, wait)
                time.sleep(wait)
                last_exc = requests.HTTPError(f"{resp.status_code} on {model_name}", response=resp)
                continue
            resp.raise_for_status()
            data = resp.json()
            cands = data.get("candidates") or []
            if not cands:
                last_exc = ValueError(f"Réponse vide Gemini ({model_name})")
                continue
            if _ACTIVE_GEMINI_MODEL != model_name:
                _ACTIVE_GEMINI_MODEL = model_name
                log.info("Modèle Gemini actif sélectionné : %s", model_name)
            txt = cands[0]["content"]["parts"][0]["text"]
            m = re.search(r"\{.*\}", txt, re.DOTALL)
            return json.loads(m.group(0) if m else txt)
    if last_exc is not None:
        raise last_exc
    return None


def _chrono_key(row: dict[str, Any], step_dates: dict[str, str] | None = None) -> tuple[str, str, int]:
    """Clé de tri chronologique stricte (date EXIF/nom de fichier -> date étape Polarsteps -> fin)."""
    taken = row.get("taken_at") or ""
    if len(taken) >= 10 and row.get("taken_source") in ("exif", "filename"):
        return (taken[:19], str(row.get("name") or ""), int(row["fileid"]))
    if step_dates:
        st = (row.get("step_name") or row.get("city_name") or "").strip().casefold()
        if st and st in step_dates:
            return (step_dates[st][:19], str(row.get("name") or ""), int(row["fileid"]))
    return ("9999-99-99T99:99:99", str(row.get("name") or ""), int(row["fileid"]))


def _refine_with_gemini_art_director(
    candidates: list[dict[str, Any]],
    thumb_map: dict[int, Path],
    target_count: int,
    api_key: str,
    highlights: list[dict[str, Any]] | None = None,
    favorite_ids: set[int] | None = None,
    img_vecs: dict[int, np.ndarray] | None = None,
    step_dates: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Gemini Pro sélectionne les photos sur planches HD 3x3 (420px) comme un directeur artistique humain."""
    favorite_ids = favorite_ids or set()
    img_vecs = img_vecs or {}
    valid = [r for r in candidates if int(r["fileid"]) in thumb_map]
    if len(valid) <= target_count:
        return sorted(valid, key=lambda r: _chrono_key(r, step_dates))

    # 1. Séparer : Favoris (toujours gardés), Moments Clés (budget dédié garanti), et reste du voyage
    pinned_favs = [dict(r) for r in valid if int(r["fileid"]) in favorite_ids]
    hl_by_title: dict[str, tuple[int, list[dict[str, Any]]]] = {}
    normal_rows: list[dict[str, Any]] = []
    for r in valid:
        fid = int(r["fileid"])
        if fid in favorite_ids:
            continue
        hl = match_highlight(r, highlights)
        if hl is not None:
            title = str(hl.get("title") or hl.get("date") or "Moment clé")
            min_q = int(hl.get("min_photos") or 24)
            cur_min, cur_list = hl_by_title.get(title, (min_q, []))
            cur_list.append(dict(r))
            hl_by_title[title] = (max(cur_min, min_q), cur_list)
        else:
            normal_rows.append(r)

    session = requests.Session()
    hl_chosen: list[dict[str, Any]] = []
    hl_ids: set[int] = set()

    # 2. Planches dédiées 3x3 HD pour chaque Moment Clé (ex: Anniversaire de Célian)
    for hl_title, (min_q, hl_items) in hl_by_title.items():
        hl_items.sort(key=lambda r: _chrono_key(r, step_dates))
        soft_dedup: list[dict[str, Any]] = []
        for rec in sorted(hl_items, key=lambda r: float(r.get("ai_score") or 0.0), reverse=True):
            if _is_near_duplicate(rec, soft_dedup, img_vecs, max_cosine=0.88, max_phash_dist=7, burst_seconds=10.0):
                continue
            soft_dedup.append(rec)
        soft_dedup.sort(key=lambda r: _chrono_key(r, step_dates))

        if len(soft_dedup) <= min_q:
            selected_hl = soft_dedup
        else:
            selected_hl = []
            n_sh = math.ceil(len(soft_dedup) / 9)
            per_sh = max(3, int(math.ceil(min_q / max(1, n_sh))))
            for start in range(0, len(soft_dedup), 9):
                batch = soft_dedup[start: start + 9]
                sheet_jpg = _build_contact_sheet([thumb_map[int(r["fileid"])] for r in batch], cols=3, rows=3, cell=420)
                prompt = (
                    f"Tu es directeur artistique d'un livre photo de famille haut de gamme. "
                    f"Cette planche HD de {len(batch)} photos est DÉDIÉE à : « {hl_title} ». "
                    f"Choisis les {min(len(batch), per_sh)} meilleures photos : privilégie les visages NETS, les sourires, "
                    f"l'enfant, le gâteau, les bougies, les câlins, les cadeaux et l'ambiance de fête. "
                    f"REJETTE impitoyablement toute photo floue, bougée, yeux fermés ou doublon quasi-identique. "
                    f"Réponds UNIQUEMENT en JSON strict : {{\"keep\": [1, 2, 5], \"hero\": 2}}"
                )
                try:
                    parsed = _call_gemini_json(session, api_key, prompt, sheet_jpg) or {}
                    keep_nums = [n for n in (parsed.get("keep") or []) if isinstance(n, int) and 1 <= n <= len(batch)]
                    hero_num = parsed.get("hero")
                    for num in keep_nums:
                        rec = dict(batch[num - 1])
                        if num == hero_num:
                            rec["ai_score"] = float(rec.get("ai_score") or 80.0) + 25.0
                        selected_hl.append(rec)
                except Exception as exc:
                    log.warning("Planche Moment Clé Gemini ignorée (%s), repli CLIP", exc)
                    selected_hl.extend(sorted(batch, key=lambda r: float(r.get("ai_score") or 0.0), reverse=True)[:per_sh])

            if len(selected_hl) < min(min_q, len(soft_dedup)):
                already = {int(r["fileid"]) for r in selected_hl}
                for r in sorted(soft_dedup, key=lambda x: float(x.get("ai_score") or 0.0), reverse=True):
                    if len(selected_hl) >= min(min_q, len(soft_dedup)):
                        break
                    if int(r["fileid"]) not in already:
                        selected_hl.append(dict(r))
                        already.add(int(r["fileid"]))

        for r in selected_hl:
            hl_chosen.append(r)
            hl_ids.add(int(r["fileid"]))
        log.info("★ Moment Clé « %s » : %d photo(s) garantie(s) sur %d", hl_title, len(selected_hl), len(hl_items))

    # 3. Jugement Gemini Pro sur planches HD 3x3 (420px) pour les autres photos du pays
    remaining_target = max(0, target_count - len(pinned_favs) - len(hl_chosen))
    shortlist = sorted(
        normal_rows,
        key=lambda r: float(r.get("ai_score") or 0.0),
        reverse=True,
    )[: min(len(normal_rows), max(1, int(remaining_target * 2.0)))]
    shortlist.sort(key=lambda r: _chrono_key(r, step_dates))

    n_sheets = math.ceil(len(shortlist) / 9)
    per_sheet_max = max(2, min(7, int(math.ceil(remaining_target * 1.15 / max(1, n_sheets)))))

    normal_chosen: list[dict[str, Any]] = []
    for start in range(0, len(shortlist), 9):
        batch = shortlist[start: start + 9]
        sheet_jpg = _build_contact_sheet([thumb_map[int(r["fileid"])] for r in batch], cols=3, rows=3, cell=420)
        prompt = (
            f"Tu es directeur artistique d'un livre photo de voyage haut de gamme (Taschen / National Geographic). "
            f"Voici une planche-contact HD de {len(batch)} photos numérotées de 1 à {len(batch)}. "
            f"Choisis au maximum les {per_sheet_max} meilleures photos.\n"
            f"CRITÈRES EXIGEANTS :\n"
            f"1. NETTETÉ ABSOLUE : rejette toute photo floue, bougée, hors-focus ou au visage flou.\n"
            f"2. ZÉRO DOUBLON : si 2 photos montrent la même scène ou les mêmes personnes au même endroit, garde UNIQUEMENT la plus nette et la plus expressive.\n"
            f"3. ÉMOTION & BEAUTÉ : privilégie les visages souriants (yeux ouverts), les beaux moments en famille, les paysages spectaculaires, la belle lumière, les temples et la faune.\n"
            f"4. ÉCARTE : ciel vide, muret/buisson/escalier banal, panneau, sol, chambre d'hôtel, foule de dos, plat ordinaire.\n"
            f"Réponds UNIQUEMENT en JSON strict : {{\"keep\": [1, 4, 7], \"hero\": 4}}"
        )
        try:
            parsed = _call_gemini_json(session, api_key, prompt, sheet_jpg) or {}
            keep_nums = parsed.get("keep") or []
            hero_num = parsed.get("hero")
            for num in keep_nums:
                if isinstance(num, int) and 1 <= num <= len(batch):
                    rec = dict(batch[num - 1])
                    if num == hero_num:
                        rec["ai_score"] = float(rec.get("ai_score") or 80.0) + 25.0
                    normal_chosen.append(rec)
        except Exception as exc:
            log.warning("Planche Gemini ignorée (%s), repli sur meilleures CLIP du lot", exc)
            fallback = sorted(batch, key=lambda r: float(r.get("ai_score") or 0.0), reverse=True)[:per_sheet_max]
            normal_chosen.extend(fallback)

    # Passe finale anti-doublons stricte sur les photos normales
    ranked_normal = sorted(normal_chosen, key=lambda r: float(r.get("ai_score") or 0.0), reverse=True)
    deduped_normal: list[dict[str, Any]] = []
    for rec in ranked_normal:
        if _is_near_duplicate(rec, deduped_normal, img_vecs, max_cosine=0.79, max_phash_dist=10, burst_seconds=45.0):
            continue
        deduped_normal.append(rec)

    # Compléter si Gemini a été trop restrictif en dessous de 85% de remaining_target
    if len(deduped_normal) < int(remaining_target * 0.85):
        seen_ids = {int(r["fileid"]) for r in deduped_normal}
        for rec in sorted(shortlist, key=lambda r: float(r.get("ai_score") or 0.0), reverse=True):
            if len(deduped_normal) >= remaining_target:
                break
            if int(rec["fileid"]) in seen_ids:
                continue
            if _is_near_duplicate(rec, deduped_normal, img_vecs, max_cosine=0.78, max_phash_dist=10, burst_seconds=45.0):
                continue
            deduped_normal.append(dict(rec))
            seen_ids.add(int(rec["fileid"]))

    final_rows = list(pinned_favs) + list(hl_chosen) + deduped_normal[:remaining_target]
    log.info(
        "Directeur Artistique Gemini Vision : %d -> %d normales + %d moments clés + %d favoris",
        len(shortlist),
        min(len(deduped_normal), remaining_target),
        len(hl_chosen),
        len(pinned_favs),
    )
    final_rows.sort(key=lambda r: _chrono_key(r, step_dates))
    return final_rows


def generate_chapter_editorials_gemini(
    country_name: str,
    chapters: list[tuple[str, list[dict[str, Any]]]],
    img_map: dict[int, Path],
    step_descriptions: dict[str, str] | None = None,
    api_key: str | None = None,
) -> dict[str, dict[str, str]]:
    """Rédige un sous-titre, une intro de 2-3 phrases et une légende Hero pour chaque chapitre via Gemini 2.5 Flash."""
    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        return {}

    step_descriptions = step_descriptions or {}
    session = requests.Session()
    editorials: dict[str, dict[str, str]] = {}

    for ch_title, ch_rows in chapters:
        if len(ch_rows) < 4:
            continue
        sample_rows = _evenly_spaced(ch_rows, 6)
        paths = [img_map[int(r["fileid"])] for r in sample_rows if int(r["fileid"]) in img_map]
        if not paths:
            continue
        sheet = _build_contact_sheet(paths, cols=3, rows=2, cell=220)
        place_key = (ch_rows[0].get("step_name") or ch_rows[0].get("city_name") or "").strip().casefold()
        polar_note = step_descriptions.get(place_key, "")
        prompt = (
            f"Tu es rédacteur d'un beau livre photo de voyage (style National Geographic, sobre et chaleureux). "
            f"Pays : {country_name}. Chapitre : {ch_title}. "
            + (f"Note du voyageur : « {polar_note[:300]} ». " if polar_note else "")
            + "Voici 6 photos de ce chapitre. Rédige en français :\n"
            "- subtitle : un sous-titre évocateur de 4 à 8 mots\n"
            "- intro : un court chapeau de 2 phrases élégantes, authentiques et sobres (max 220 caractères)\n"
            "- hero_caption : une légende poétique courte (4 à 9 mots) pour la photo principale\n"
            "Réponds UNIQUEMENT en JSON strict : {\"subtitle\": \"...\", \"intro\": \"...\", \"hero_caption\": \"...\"}"
        )
        try:
            res = _call_gemini_json(session, key, prompt, sheet)
            if res and (res.get("intro") or res.get("subtitle")):
                editorials[ch_title] = {
                    "subtitle": str(res.get("subtitle") or "").strip()[:90],
                    "intro": str(res.get("intro") or "").strip()[:260],
                    "hero_caption": str(res.get("hero_caption") or "").strip()[:90],
                }
        except Exception as exc:
            log.warning("Rédaction Gemini ignorée pour %s : %s", ch_title, exc)

    if editorials:
        log.info("Rédaction éditoriale Gemini générée pour %d chapitre(s)", len(editorials))
    return editorials


def plan_chapter_layouts_gemini(
    country_name: str,
    chapters: list[tuple[str, list[dict[str, Any]]]],
    img_map: dict[int, Path],
    img_dims: dict[int, tuple[int, int]],
    audits: dict[int, Any] | None = None,
    step_descriptions: dict[str, str] | None = None,
    api_key: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Gemini Pro conçoit l'éditorial riche ET le storyboard chronologique haute couture de chaque chapitre."""
    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        return {}

    audits = audits or {}
    step_descriptions = step_descriptions or {}
    session = requests.Session()
    plans: dict[str, dict[str, Any]] = {}

    for ch_title, ch_rows in chapters:
        if len(ch_rows) < 3:
            continue

        all_pages: list[dict[str, Any]] = []
        hero_fid: int | None = None
        subtitle = ""
        intro = ""

        place_key = (ch_rows[0].get("step_name") or ch_rows[0].get("city_name") or "").strip().casefold()
        polar_note = step_descriptions.get(place_key, "")

        # Blocs de 12 photos max sur planche 4x3 en haute définition (360px/case)
        for block_idx, start in enumerate(range(0, len(ch_rows), 12)):
            batch = ch_rows[start: start + 12]
            paths = [img_map[int(r["fileid"])] for r in batch if int(r["fileid"]) in img_map]
            if not paths:
                continue
            cols = 4 if len(batch) > 9 else 3
            rows_grid = math.ceil(len(batch) / cols)
            sheet = _build_contact_sheet(paths, cols=cols, rows=rows_grid, cell=360)

            meta_lines = []
            for idx_b, r in enumerate(batch, start=1):
                fid = int(r["fileid"])
                w, h = img_dims.get(fid, (r.get("width") or 4, r.get("height") or 3))
                ori = "portrait" if h > w * 1.05 else "paysage"
                dt = (r.get("taken_at") or "")[5:16].replace("T", " ") if r.get("taken_source") in ("exif", "filename") else ""
                au = audits.get(fid)
                tags = [ori]
                if dt:
                    tags.append(dt)
                if au is not None:
                    if au.face_count > 0:
                        tags.append(f"{au.face_count}visage(s)")
                    if au.hero_eligible:
                        tags.append("HERO_OK")
                    elif au.is_blurry:
                        tags.append("DOUX")
                if r.get("is_favorite"):
                    tags.append("FAVORI")
                meta_lines.append(f"{idx_b}({', '.join(tags)})")
            meta_str = " | ".join(meta_lines)

            is_first_block = (block_idx == 0)
            editorial_ask = (
                "- subtitle : un sous-titre évocateur de 4 à 8 mots en français\n"
                "- intro : un beau texte éditorial d'ouverture de chapitre de 3 phrases chaleureuses, littéraires et authentiques en français (max 320 caractères), ancré dans ce que l'on voit sur les photos\n"
                "- hero : le numéro (1..N) de LA plus spectaculaire photo PAYSAGE marquée HERO_OK pour l'ouverture de chapitre (JAMAIS une photo sans HERO_OK)\n"
                if is_first_block
                else ""
            )

            prompt = (
                f"Tu es le directeur artistique d'un livre photo de luxe (Taschen / Leica / National Geographic). "
                f"Pays : {country_name}. Chapitre : « {ch_title} ». "
                + (f"Carnet du voyageur : « {polar_note[:300]} ». " if (polar_note and is_first_block) else "")
                + f"Photos dans l'ordre chronologique : {meta_str}.\n"
                + editorial_ask
                + "Compose le storyboard de MISE EN PAGE (`pages`) en incluant TOUTES les photos nettes (sans répéter la hero) :\n"
                "- RESPECTE LA CHRONOLOGIE : garde l'ordre naturel du déroulement des moments du chapitre.\n"
                "- Layouts autorisés :\n"
                "  * \"full_bleed\" : 1 photo PAYSAGE exceptionnelle marquée HERO_OK ou FAVORI (plein bord 100%)\n"
                "  * \"cinema_wide\" : 1 photo forte centrée avec larges marges noires galerie (HERO_OK)\n"
                "  * \"diptyque\" : 2 photos qui se répondent (2 portraits ou 2 paysages d'un même moment)\n"
                "  * \"triptyque_left\" : 3 photos (1ère grande à gauche — idéal portrait — + 2 paysages empilés à droite)\n"
                "  * \"triptyque_right\" : 3 photos (1ère grande à droite — idéal portrait — + 2 paysages empilés à gauche)\n"
                "  * \"mosaic_3_top\" : 3 photos (1ère grande panoramique PAYSAGE en haut + 2 photos en bas)\n"
                "  * \"quad\" : 4 photos paysages d'une même ambiance/séquence\n"
                "- Ne mets JAMAIS en full_bleed ou cinema_wide une photo floue ou sans HERO_OK.\n"
                "- Alterne les rythmes (évite 2 fois le même layout à la suite).\n"
                "Réponds UNIQUEMENT en JSON strict : "
                + (
                    "{\"subtitle\": \"...\", \"intro\": \"...\", \"hero\": 1, "
                    "\"pages\": [{\"layout\": \"diptyque\", \"photos\": [2, 3]}, {\"layout\": \"triptyque_left\", \"photos\": [4, 5, 6]}]}"
                    if is_first_block
                    else "{\"pages\": [{\"layout\": \"mosaic_3_top\", \"photos\": [1, 2, 3]}]}"
                )
            )
            try:
                res = _call_gemini_json(session, key, prompt, sheet)
                if not res:
                    continue
                if is_first_block:
                    subtitle = str(res.get("subtitle") or "").strip()[:95]
                    intro = str(res.get("intro") or "").strip()[:360]
                    h_num = res.get("hero")
                    if isinstance(h_num, int) and 1 <= h_num <= len(batch):
                        cand_fid = int(batch[h_num - 1]["fileid"])
                        cand_au = audits.get(cand_fid)
                        # Sécurité anti-flou : n'accepter le hero IA que s'il est vraiment net !
                        if cand_au is None or cand_au.hero_eligible:
                            hero_fid = cand_fid

                allowed = ("full_bleed", "cinema_wide", "diptyque", "triptyque_left", "triptyque_right", "mosaic_3_top", "quad")
                for pg in (res.get("pages") or []):
                    if not isinstance(pg, dict):
                        continue
                    layout = str(pg.get("layout") or "").strip()
                    if layout not in allowed:
                        continue
                    fids = []
                    for num in (pg.get("photos") or []):
                        if isinstance(num, int) and 1 <= num <= len(batch):
                            fid = int(batch[num - 1]["fileid"])
                            if fid != hero_fid and fid not in fids:
                                fids.append(fid)
                    if fids:
                        all_pages.append({"layout": layout, "fileids": fids})
            except Exception as exc:
                log.warning("Storyboard Gemini Pro ignoré pour %s (bloc %d) : %s", ch_title, block_idx + 1, exc)

        if subtitle or intro or hero_fid or all_pages:
            plans[ch_title] = {
                "subtitle": subtitle,
                "intro": intro,
                "hero_fileid": hero_fid,
                "pages": all_pages,
            }

    if plans:
        log.info("Storyboard & mise en page Gemini Pro générés pour %d chapitre(s)", len(plans))
    return plans


def curate_country_photos_ai(
    country_rows: list[dict[str, Any]],
    target_count: int = 220,
    pcloud_host: str = "https://eapi.pcloud.com",
    publink_code: str | None = None,
    max_candidates_for_clip: int = 1800,
    max_cosine_in_chapter: float = 0.78,
    highlights: list[dict[str, Any]] | None = None,
    favorite_names: set[str] | None = None,
    step_dates: dict[str, str] | None = None,
    image_embedder: Callable[[list[Path]], np.ndarray] | None = None,
    text_embedder: Callable[[list[str]], np.ndarray] | None = None,
    thumb_fetcher: Callable[[list[dict[str, Any]], Path], dict[int, Path]] | None = None,
) -> list[dict[str, Any]]:
    """Sélectionne les meilleures photos d'un pays (Moments Clés + Favoris + Netteté + CLIP strict + Gemini Pro)."""
    eligible = [r for r in country_rows if r.get("kept") == 1 and r.get("dest_fileid")]
    if len(eligible) <= target_count:
        return sorted(eligible, key=lambda r: _chrono_key(r, step_dates))

    fav_names_low = {n.strip().casefold() for n in (favorite_names or set()) if n.strip()}
    favorite_ids: set[int] = set()
    for r in eligible:
        cand_names = {
            str(r.get("dest_name") or "").casefold(),
            str(r.get("target_name") or "").casefold(),
            str(r.get("name") or "").casefold(),
            str(r.get("dest_fileid") or ""),
        }
        if cand_names & fav_names_low:
            favorite_ids.add(int(r["fileid"]))

    # Pré-filtre anti-flou SQLite : écarter d'office les photos molles (hors favoris / moments clés)
    sharp_eligible = []
    for r in eligible:
        fid = int(r["fileid"])
        is_prot = (fid in favorite_ids) or (match_highlight(r, highlights) is not None)
        sh = r.get("sharpness")
        if not is_prot and sh is not None and 0.0 < float(sh) < 75.0:
            continue
        sharp_eligible.append(r)
    if len(sharp_eligible) >= max(target_count, 30):
        eligible = sharp_eligible

    # 1. Pré-sélection chronologique équitable (+ TOUS les favoris et TOUTES les photos des moments clés !)
    by_ch: dict[str, list[dict[str, Any]]] = {}
    for r in eligible:
        by_ch.setdefault(_chapter_key(r, highlights), []).append(r)

    weights = {ch: math.sqrt(len(items)) for ch, items in by_ch.items()}
    total_w = sum(weights.values()) or 1.0

    pool_by_id: dict[int, dict[str, Any]] = {}
    for ch, items in by_ch.items():
        is_hl_ch = ch.startswith("★ ")
        ch_cap = len(items) if is_hl_ch else max(12, int(round(max_candidates_for_clip * weights[ch] / total_w)))
        ordered = sorted(items, key=lambda x: (x.get("taken_at") or "9999", int(x["fileid"])))
        for r in _evenly_spaced(ordered, ch_cap):
            pool_by_id[int(r["fileid"])] = r
    for r in eligible:
        if int(r["fileid"]) in favorite_ids:
            pool_by_id[int(r["fileid"])] = r
    pool_rows = list(pool_by_id.values())

    # 2. Scoring esthétique CLIP + embeddings 512D + option Directeur Artistique Gemini Vision
    ai_scores: dict[int, float] = {}
    rejected_by_ai: set[int] = set()
    img_vecs: dict[int, np.ndarray] = {}
    gemini_key = (os.environ.get("GEMINI_API_KEY") or "").strip()

    if publink_code or thumb_fetcher is not None:
        try:
            with tempfile.TemporaryDirectory(prefix="ai_curate_") as tmp:
                tmp_dir = Path(tmp)
                if thumb_fetcher is not None:
                    tmap = thumb_fetcher(pool_rows, tmp_dir)
                else:
                    tmap = _download_thumbs_256(pool_rows, pcloud_host, str(publink_code), tmp_dir)

                valid_rows = [r for r in pool_rows if int(r["fileid"]) in tmap]
                if valid_rows:
                    im_fn = image_embedder or _default_clip_image_embed
                    tx_fn = text_embedder or _default_clip_text_embed
                    ivecs = im_fn([tmap[int(r["fileid"])] for r in valid_rows])
                    pos_vecs = tx_fn(POSITIVE_PROMPTS)
                    neg_vecs = tx_fn(NEGATIVE_PROMPTS)

                    pos_sim = np.max(ivecs @ pos_vecs.T, axis=1)
                    neg_sim = np.max(ivecs @ neg_vecs.T, axis=1)
                    raw_margin = pos_sim - 1.25 * neg_sim

                    lo, hi = float(np.percentile(raw_margin, 5)), float(np.percentile(raw_margin, 98))
                    span = max(1e-5, hi - lo)
                    for idx, r in enumerate(valid_rows):
                        fid = int(r["fileid"])
                        is_protected = (fid in favorite_ids) or (match_highlight(r, highlights) is not None)
                        if not is_protected and neg_sim[idx] > pos_sim[idx] - 0.01:
                            rejected_by_ai.add(fid)
                        norm_ai = float(np.clip((raw_margin[idx] - lo) / span, 0.0, 1.0)) * 100.0
                        tech = float(r.get("quality_score") or 50.0)
                        fav_bonus = 40.0 if fid in favorite_ids else 0.0
                        ai_scores[fid] = round(0.80 * norm_ai + 0.20 * tech + fav_bonus, 2)
                        img_vecs[fid] = ivecs[idx]

                    log.info(
                        "Curation IA CLIP sur %d photos (%d écartées, %d favoris protégés)",
                        len(valid_rows),
                        len(rejected_by_ai),
                        len(favorite_ids),
                    )

                    mmr_target = int(target_count * 2.0) if gemini_key else target_count
                    selected_mmr = _select_diverse_by_chapter(
                        pool_rows,
                        weights,
                        total_w,
                        ai_scores,
                        rejected_by_ai,
                        img_vecs,
                        mmr_target,
                        max_cosine_in_chapter,
                        highlights=highlights,
                        favorite_ids=favorite_ids,
                    )

                    if gemini_key and len(selected_mmr) > target_count:
                        return _refine_with_gemini_art_director(
                            selected_mmr, tmap, target_count, gemini_key,
                            highlights=highlights, favorite_ids=favorite_ids,
                            img_vecs=img_vecs, step_dates=step_dates,
                        )
                    return sorted(selected_mmr[:target_count], key=lambda r: _chrono_key(r, step_dates))
        except ImportError:
            log.info("fastembed indisponible : repli sur le score technique")
        except Exception as exc:
            log.warning("Curation IA CLIP indisponible (%s), repli sur score technique", exc)

    return _select_diverse_by_chapter(
        pool_rows, weights, total_w, ai_scores, rejected_by_ai, img_vecs, target_count, max_cosine_in_chapter,
        highlights=highlights, favorite_ids=favorite_ids,
    )


def _select_diverse_by_chapter(
    pool_rows: list[dict[str, Any]],
    weights: dict[str, float],
    total_w: float,
    ai_scores: dict[int, float],
    rejected_by_ai: set[int],
    img_vecs: dict[int, np.ndarray],
    target_count: int,
    max_cosine_in_chapter: float,
    highlights: list[dict[str, Any]] | None = None,
    favorite_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    favorite_ids = favorite_ids or set()
    clean_pool = [r for r in pool_rows if int(r["fileid"]) not in rejected_by_ai or int(r["fileid"]) in favorite_ids]
    if len(clean_pool) < max(20, target_count // 3):
        clean_pool = pool_rows

    pool_by_ch: dict[str, list[dict[str, Any]]] = {}
    for r in clean_pool:
        pool_by_ch.setdefault(_chapter_key(r, highlights), []).append(r)

    # Quotas garantis pour les chapitres Moments Clés (`min_photos`) et les ★ Favoris
    quotas: dict[str, int] = {}
    min_floors: dict[str, int] = {}
    for ch, items in pool_by_ch.items():
        fav_in_ch = sum(1 for r in items if int(r["fileid"]) in favorite_ids)
        hl_min = 0
        for r in items:
            hl = match_highlight(r, highlights)
            if hl is not None:
                hl_min = max(hl_min, int(hl.get("min_photos") or 10))
        floor_q = min(len(items), max(2, fav_in_ch, hl_min))
        min_floors[ch] = floor_q
        w = weights.get(ch, math.sqrt(len(items)))
        q = max(floor_q, int(round(target_count * w / max(1e-5, total_w))))
        quotas[ch] = min(len(items), q)

    while sum(quotas.values()) > target_count:
        reducible = [c for c in quotas if quotas[c] > min_floors[c]]
        if not reducible:
            break
        biggest = max(reducible, key=lambda c: quotas[c])
        quotas[biggest] -= 1
    while sum(quotas.values()) < target_count:
        growable = [c for c, items in pool_by_ch.items() if quotas[c] < len(items)]
        if not growable:
            break
        best_c = max(growable, key=lambda c: (len(pool_by_ch[c]) - quotas[c]))
        quotas[best_c] += 1

    selected: list[dict[str, Any]] = []
    for ch, items in pool_by_ch.items():
        quota = quotas[ch]
        ranked = sorted(
            items,
            key=lambda r: (
                1 if int(r["fileid"]) in favorite_ids else 0,
                ai_scores.get(int(r["fileid"]), float(r.get("quality_score") or 0.0)),
            ),
            reverse=True,
        )
        chosen: list[dict[str, Any]] = []
        chosen_vecs: list[np.ndarray] = []
        chosen_ids: set[int] = set()
        day_counts: Counter[str] = Counter()
        unique_days = max(1, len({(r.get("taken_at") or "")[:10] for r in items}))
        is_hl_ch = ch.startswith("★ ")
        soft_day_cap = quota if is_hl_ch else max(3, int(math.ceil(quota / unique_days * 1.5)))

        # 1. Toujours inclure en priorité les ★ Favoris du chapitre
        for r in ranked:
            fid = int(r["fileid"])
            if fid in favorite_ids and fid not in chosen_ids:
                r_copy = dict(r)
                r_copy["is_favorite"] = True
                r_copy["ai_score"] = ai_scores.get(fid, float(r.get("quality_score") or 0.0)) + 40.0
                chosen.append(r_copy)
                chosen_ids.add(fid)
                if fid in img_vecs:
                    chosen_vecs.append(img_vecs[fid])

        # 2. Compléter le quota avec diversité sémantique MMR + anti-doublons
        # Pour les Moments Clés ★ (ex: Anniversaire de Célian), tolérance dédiée pour ne PAS éliminer toute la fête !
        if is_hl_ch:
            passes = ((0.94, False, 5, 5.0), (0.98, False, 3, 2.0))
        else:
            passes = (
                (max_cosine_in_chapter, True, 10, 45.0),
                (min(0.83, max_cosine_in_chapter + 0.05), False, 10, 45.0),
            )
        for sim_limit, enforce_day, ph_dist, burst_s in passes:
            for r in ranked:
                if len(chosen) >= quota:
                    break
                fid = int(r["fileid"])
                if fid in chosen_ids:
                    continue
                day = (r.get("taken_at") or "")[:10]
                if enforce_day and day and day_counts[day] >= soft_day_cap:
                    continue
                if _is_near_duplicate(r, chosen, img_vecs, max_cosine=sim_limit, max_phash_dist=ph_dist, burst_seconds=burst_s):
                    continue
                v = img_vecs.get(fid)
                r_copy = dict(r)
                r_copy["ai_score"] = ai_scores.get(fid, float(r.get("quality_score") or 0.0))
                chosen.append(r_copy)
                chosen_ids.add(fid)
                if v is not None:
                    chosen_vecs.append(v)
                if day:
                    day_counts[day] += 1

        selected.extend(chosen)

    selected.sort(key=lambda r: (r.get("taken_at") or "9999", r.get("step_name") or r.get("city_name") or "", int(r["fileid"])))
    return selected[: max(target_count, len(favorite_ids))]
