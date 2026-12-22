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

# Modèles Gemini par ordre de performance multimodale (avec fallback automatique)
GEMINI_MODELS_PRIORITY = [
    "gemini-3.8-flash",
    "gemini-3.1-pro-preview",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
]
_ACTIVE_GEMINI_MODEL: str | None = None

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
    global _ACTIVE_GEMINI_MODEL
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
            try:
                resp = session.post(url, json=payload, timeout=65)
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(3 * (attempt + 1))
                    continue
                break
            if resp.status_code in (400, 404):
                # Modèle indisponible pour cette clé -> essayer le modèle suivant
                last_exc = requests.HTTPError(f"{resp.status_code} on {model_name}", response=resp)
                break
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = min(20, 3 * (attempt + 1))
                log.info("Gemini (%s) HTTP %s, nouvel essai %d/4 dans %ds...", model_name, resp.status_code, attempt + 1, wait)
                time.sleep(wait)
                last_exc = requests.HTTPError(f"{resp.status_code} on {model_name}", response=resp)
                continue
            resp.raise_for_status()
            if _ACTIVE_GEMINI_MODEL != model_name:
                _ACTIVE_GEMINI_MODEL = model_name
                log.info("Modèle Gemini actif sélectionné : %s", model_name)
            txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            m = re.search(r"\{.*\}", txt, re.DOTALL)
            return json.loads(m.group(0) if m else txt)
    if last_exc is not None:
        raise last_exc
    return None


def _refine_with_gemini_art_director(
    candidates: list[dict[str, Any]],
    thumb_map: dict[int, Path],
    target_count: int,
    api_key: str,
    highlights: list[dict[str, Any]] | None = None,
    favorite_ids: set[int] | None = None,
    img_vecs: dict[int, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Gemini 2.5 Flash sélectionne les photos comme un vrai directeur artistique humain."""
    favorite_ids = favorite_ids or set()
    img_vecs = img_vecs or {}
    valid = [r for r in candidates if int(r["fileid"]) in thumb_map]
    if len(valid) <= target_count:
        return valid

    # Séparer les favoris (toujours gardés !) du reste à arbitrer par Gemini
    pinned_favs = [dict(r) for r in valid if int(r["fileid"]) in favorite_ids]
    to_judge = [r for r in valid if int(r["fileid"]) not in favorite_ids]
    remaining_target = max(10, target_count - len(pinned_favs))

    shortlist = sorted(
        to_judge,
        key=lambda r: (1 if match_highlight(r, highlights) else 0, float(r.get("ai_score") or 0.0)),
        reverse=True,
    )[: min(len(to_judge), int(remaining_target * 2.2))]
    shortlist.sort(key=lambda r: (r.get("taken_at") or "9999", int(r["fileid"])))

    n_sheets = math.ceil(len(shortlist) / 16)
    per_sheet_max = max(3, min(10, int(math.ceil(remaining_target / max(1, n_sheets)))))

    chosen: list[dict[str, Any]] = list(pinned_favs)
    session = requests.Session()
    for start in range(0, len(shortlist), 16):
        batch = shortlist[start: start + 16]
        hl_titles = {str(h.get("title") or "") for r in batch if (h := match_highlight(r, highlights))}
        hl_note = (
            f" ATTENTION : cette planche contient un MOMENT CLÉ FAMILIAL ({', '.join(hl_titles)}) — "
            f"privilégie fortement les sourires, la fête, les visages et l'émotion !"
            if hl_titles
            else ""
        )
        sheet_jpg = _build_contact_sheet([thumb_map[int(r["fileid"])] for r in batch], cols=4, rows=4)
        prompt = (
            f"Tu es directeur artistique d'un beau livre photo de voyage (style National Geographic / Taschen). "
            f"Voici une planche-contact de {len(batch)} photos numérotées de 1 à {len(batch)}.{hl_note} "
            f"Choisis UNIQUEMENT les {per_sheet_max} meilleures photos maximum (tu peux en choisir MOINS si les autres sont banales). "
            f"RÈGLES STRICTES :\n"
            f"1. ZÉRO DOUBLON : si 2 photos montrent la même scène, le même selfie ou les mêmes personnes au même endroit, garde UNIQUEMENT la meilleure des deux !\n"
            f"2. PRIVILÉGIE : les beaux portraits/sourires/famille, les paysages spectaculaires, la belle lumière, les temples, l'architecture, la faune.\n"
            f"3. ÉCARTE IMPITOYABLEMENT : ciel vide sans sujet, muret/escalier/buissons/herbes sans intérêt, photo mal cadrée, panneau, sol, chambre d'hôtel, foule de dos, plat ordinaire.\n"
            f"Réponds UNIQUEMENT en JSON strict : {{\"keep\": [1, 4, 9], \"hero\": 4}}"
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
                    chosen.append(rec)
        except Exception as exc:
            log.warning("Planche Gemini ignorée (%s), repli sur meilleures CLIP du lot", exc)
            fallback = sorted(batch, key=lambda r: float(r.get("ai_score") or 0.0), reverse=True)[:per_sheet_max]
            chosen.extend(fallback)

    # Passe finale anti-doublons stricte (pHash + CLIP + rafale 45s) en gardant toujours la meilleure note
    ranked_chosen = sorted(
        chosen,
        key=lambda r: (1 if int(r["fileid"]) in favorite_ids else 0, float(r.get("ai_score") or 0.0)),
        reverse=True,
    )
    deduped: list[dict[str, Any]] = []
    for rec in ranked_chosen:
        fid = int(rec["fileid"])
        if fid not in favorite_ids and _is_near_duplicate(rec, deduped, img_vecs, max_cosine=0.79, max_phash_dist=10, burst_seconds=45.0):
            continue
        deduped.append(rec)

    log.info(
        "Directeur Artistique Gemini Vision : %d -> %d photos retenues (%d doublons retirés, + %d favoris)",
        len(shortlist),
        len(deduped) - len(pinned_favs),
        len(chosen) - len(deduped),
        len(pinned_favs),
    )
    deduped.sort(key=lambda r: (r.get("taken_at") or "9999", int(r["fileid"])))
    return deduped[:target_count]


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


def curate_country_photos_ai(
    country_rows: list[dict[str, Any]],
    target_count: int = 180,
    pcloud_host: str = "https://eapi.pcloud.com",
    publink_code: str | None = None,
    max_candidates_for_clip: int = 1600,
    max_cosine_in_chapter: float = 0.78,
    highlights: list[dict[str, Any]] | None = None,
    favorite_names: set[str] | None = None,
    image_embedder: Callable[[list[Path]], np.ndarray] | None = None,
    text_embedder: Callable[[list[str]], np.ndarray] | None = None,
    thumb_fetcher: Callable[[list[dict[str, Any]], Path], dict[int, Path]] | None = None,
) -> list[dict[str, Any]]:
    """Sélectionne les meilleures photos d'un pays (Moments Clés + Favoris + CLIP strict + Gemini)."""
    eligible = [r for r in country_rows if r.get("kept") == 1 and r.get("dest_fileid")]
    if len(eligible) <= target_count:
        return sorted(eligible, key=lambda r: (r.get("taken_at") or "9999", int(r["fileid"])))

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
                            img_vecs=img_vecs,
                        )
                    return selected_mmr[:target_count]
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

        # 2. Compléter le quota avec diversité sémantique MMR + anti-doublons pHash & rafale 45s
        for sim_limit, enforce_day in ((max_cosine_in_chapter, True), (min(0.83, max_cosine_in_chapter + 0.05), False)):
            for r in ranked:
                if len(chosen) >= quota:
                    break
                fid = int(r["fileid"])
                if fid in chosen_ids:
                    continue
                day = (r.get("taken_at") or "")[:10]
                if enforce_day and day and day_counts[day] >= soft_day_cap:
                    continue
                if _is_near_duplicate(r, chosen, img_vecs, max_cosine=sim_limit, max_phash_dist=10, burst_seconds=45.0):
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
