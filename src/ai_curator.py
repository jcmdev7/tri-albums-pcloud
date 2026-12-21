"""Curation IA esthétique & sémantique de haut niveau pour les Livres Photo Pro.

Deux niveaux intelligents :
1. Curation CLIP Vision + Texte (`fastembed`, 100 % gratuit & hors-ligne) :
   - Échantillonnage chronologique équitable (sans biais Laplacien qui écartait les
     couchers de soleil et portraits doux !), jusqu'à 1 600 candidates par pays.
   - Scoring esthétique strict avec élimination réelle des photos sans intérêt
     (sols, panneaux, menus, chambres d'hôtel, nourriture ordinaire, foules de dos).
   - Diversité sémantique MMR (cosine <= 0.84 par chapitre) pour zéro répétition.
2. Directeur Artistique Gemini Vision (optionnel, activé automatiquement si le secret
   `GEMINI_API_KEY` est défini dans GitHub Actions) :
   - Assemble les pré-sélectionnées en planches-contacts 4x4 numérotées et demande à
     `gemini-2.5-flash` de choisir, comme un vrai photographe, les clichés les plus
     émouvants, spectaculaires et dignes d'un beau livre photo.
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

POSITIVE_PROMPTS = [
    "a breathtaking award-winning travel landscape photograph with dramatic golden light",
    "an iconic temple, monument, volcano, rice terraces, waterfall, or stunning architecture",
    "a vivid memorable travel portrait of smiling people or wildlife in a beautiful setting",
    "a dramatic ocean sunset, turquoise lagoon, mountain panorama, or lush tropical scenery",
    "an authentic vibrant street scene, traditional boats, or cultural moment, National Geographic photo",
]

NEGATIVE_PROMPTS = [
    "a boring accidental snapshot of a floor, road, pavement, wall, ceiling, or feet",
    "a tourist sign, map board, menu, receipt, ticket, price list, or text document",
    "a messy hotel room, bed, suitcase, airport gate, car dashboard, or bus interior",
    "an ordinary close-up of food on a plate, drink cup, or restaurant table",
    "an uninteresting blurry crowd, backs of people's heads, or poorly framed dull snapshot",
]


def _chapter_key(row: dict[str, Any]) -> str:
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


def _build_contact_sheet_4x4(img_paths: list[Path], cell: int = 240) -> bytes:
    """Assemble jusqu'à 16 miniatures numérotées (1..16) sur une planche-contact sombre."""
    cols, rows = 4, 4
    sheet = Image.new("RGB", (cols * cell, rows * cell), (12, 16, 23))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except Exception:
        font = ImageFont.load_default()

    for idx, p in enumerate(img_paths[:16]):
        r, c = divmod(idx, cols)
        try:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((cell - 8, cell - 8), Image.Resampling.BILINEAR)
                ox = c * cell + (cell - im.width) // 2
                oy = r * cell + (cell - im.height) // 2
                sheet.paste(im, (ox, oy))
        except Exception:
            pass
        # Badge numéro bien visible en haut à gauche de chaque case
        bx, by = c * cell + 6, r * cell + 6
        draw.rectangle((bx, by, bx + 36, by + 28), fill=(229, 169, 60))
        draw.text((bx + 6, by + 3), str(idx + 1), fill=(12, 16, 23), font=font)

    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


def _refine_with_gemini_art_director(
    candidates: list[dict[str, Any]],
    thumb_map: dict[int, Path],
    target_count: int,
    api_key: str,
) -> list[dict[str, Any]]:
    """Demande à Gemini 2.5 Flash de choisir les vrais chefs-d'œuvre sur des planches-contacts 4x4."""
    valid = [r for r in candidates if int(r["fileid"]) in thumb_map]
    if len(valid) <= target_count:
        return valid

    # Garder au max 2.2x le nombre cible pour limiter à ~20-25 planches-contacts
    shortlist = sorted(valid, key=lambda r: float(r.get("ai_score") or 0.0), reverse=True)[: min(len(valid), int(target_count * 2.2))]
    shortlist.sort(key=lambda r: (r.get("taken_at") or "9999", int(r["fileid"])))

    n_sheets = math.ceil(len(shortlist) / 16)
    per_sheet_max = max(2, min(10, int(math.ceil(target_count / max(1, n_sheets)))))
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"

    chosen: list[dict[str, Any]] = []
    session = requests.Session()
    for start in range(0, len(shortlist), 16):
        batch = shortlist[start: start + 16]
        sheet_jpg = _build_contact_sheet_4x4([thumb_map[int(r["fileid"])] for r in batch])
        b64_img = base64.b64encode(sheet_jpg).decode("ascii")
        prompt = (
            f"Tu es directeur artistique d'un beau livre photo de voyage (style National Geographic). "
            f"Voici une planche-contact de {len(batch)} photos numérotées de 1 à {len(batch)}. "
            f"Choisis UNIQUEMENT les {per_sheet_max} meilleures photos maximum (tu peux en choisir moins si la planche est faible) : "
            f"privilégie les paysages grandioses, belle lumière, architecture/temples, portraits/émotions, faune, scènes fortes. "
            f"Écarte impitoyablement toute photo banale, répétitive, mal cadrée, panneau, sol, chambre d'hôtel, foule de dos ou plat ordinaire. "
            f"Réponds UNIQUEMENT en JSON strict : {{\"keep\": [1, 4, 9], \"hero\": 4}}"
        )
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                ]
            }],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }
        try:
            resp = session.post(url, json=payload, timeout=45)
            if resp.status_code == 429:
                time.sleep(5)
                resp = session.post(url, json=payload, timeout=45)
            resp.raise_for_status()
            txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            m = re.search(r"\{.*\}", txt, re.DOTALL)
            parsed = json.loads(m.group(0) if m else txt)
            keep_nums = parsed.get("keep") or []
            hero_num = parsed.get("hero")
            for num in keep_nums:
                if isinstance(num, int) and 1 <= num <= len(batch):
                    rec = dict(batch[num - 1])
                    if num == hero_num:
                        rec["ai_score"] = float(rec.get("ai_score") or 80.0) + 25.0
                    chosen.append(rec)
        except Exception as exc:
            log.warning("Planche Gemini ignorée (%s), repli sur les meilleures CLIP du lot", exc)
            fallback = sorted(batch, key=lambda r: float(r.get("ai_score") or 0.0), reverse=True)[:per_sheet_max]
            chosen.extend(fallback)

    log.info("Directeur Artistique Gemini Vision : %d -> %d photos retenues", len(shortlist), len(chosen))
    chosen.sort(key=lambda r: (r.get("taken_at") or "9999", int(r["fileid"])))
    return chosen[:target_count]


def curate_country_photos_ai(
    country_rows: list[dict[str, Any]],
    target_count: int = 180,
    pcloud_host: str = "https://eapi.pcloud.com",
    publink_code: str | None = None,
    max_candidates_for_clip: int = 1600,
    max_cosine_in_chapter: float = 0.84,
    image_embedder: Callable[[list[Path]], np.ndarray] | None = None,
    text_embedder: Callable[[list[str]], np.ndarray] | None = None,
    thumb_fetcher: Callable[[list[dict[str, Any]], Path], dict[int, Path]] | None = None,
) -> list[dict[str, Any]]:
    """Sélectionne les meilleures photos d'un pays (sans biais Laplacien + CLIP strict + Gemini optionnel)."""
    eligible = [r for r in country_rows if r.get("kept") == 1 and r.get("dest_fileid")]
    if len(eligible) <= target_count:
        return sorted(eligible, key=lambda r: (r.get("taken_at") or "9999", int(r["fileid"])))

    # 1. Pré-sélection CHRONOLOGIQUE ÉQUITABLE (fini le biais Laplacien qui jetait couchers de soleil & portraits !)
    by_ch: dict[str, list[dict[str, Any]]] = {}
    for r in eligible:
        by_ch.setdefault(_chapter_key(r), []).append(r)

    weights = {ch: math.sqrt(len(items)) for ch, items in by_ch.items()}
    total_w = sum(weights.values()) or 1.0

    pool_rows: list[dict[str, Any]] = []
    for ch, items in by_ch.items():
        ch_cap = max(12, int(round(max_candidates_for_clip * weights[ch] / total_w)))
        ordered = sorted(items, key=lambda x: (x.get("taken_at") or "9999", int(x["fileid"])))
        pool_rows.extend(_evenly_spaced(ordered, ch_cap))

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
                        # Élimination réelle des photos "inutiles" (négatif dominant)
                        if neg_sim[idx] > pos_sim[idx] - 0.01:
                            rejected_by_ai.add(fid)
                        norm_ai = float(np.clip((raw_margin[idx] - lo) / span, 0.0, 1.0)) * 100.0
                        tech = float(r.get("quality_score") or 50.0)
                        ai_scores[fid] = round(0.80 * norm_ai + 0.20 * tech, 2)
                        img_vecs[fid] = ivecs[idx]

                    log.info(
                        "Curation IA CLIP sur %d photos (%d écartées comme non-éditoriales)",
                        len(valid_rows),
                        len(rejected_by_ai),
                    )

                    # Sélection diversifiée MMR (2x target si Gemini actif, sinon 1x target)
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
                    )

                    if gemini_key and len(selected_mmr) > target_count:
                        return _refine_with_gemini_art_director(selected_mmr, tmap, target_count, gemini_key)
                    return selected_mmr[:target_count]
        except ImportError:
            log.info("fastembed indisponible : repli sur le score technique")
        except Exception as exc:
            log.warning("Curation IA CLIP indisponible (%s), repli sur score technique", exc)

    return _select_diverse_by_chapter(
        pool_rows, weights, total_w, ai_scores, rejected_by_ai, img_vecs, target_count, max_cosine_in_chapter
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
) -> list[dict[str, Any]]:
    # Filtrer d'abord les photos rejetées par l'IA (zéro remplissage inutile !)
    clean_pool = [r for r in pool_rows if int(r["fileid"]) not in rejected_by_ai]
    if len(clean_pool) < max(20, target_count // 3):
        clean_pool = pool_rows

    pool_by_ch: dict[str, list[dict[str, Any]]] = {}
    for r in clean_pool:
        pool_by_ch.setdefault(_chapter_key(r), []).append(r)

    quotas: dict[str, int] = {}
    for ch, items in pool_by_ch.items():
        w = weights.get(ch, math.sqrt(len(items)))
        q = max(2, int(round(target_count * w / max(1e-5, total_w))))
        quotas[ch] = min(len(items), q)
    while sum(quotas.values()) > target_count:
        biggest = max(quotas, key=lambda c: quotas[c])
        if quotas[biggest] <= 2:
            break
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
            key=lambda r: ai_scores.get(int(r["fileid"]), float(r.get("quality_score") or 0.0)),
            reverse=True,
        )
        chosen: list[dict[str, Any]] = []
        chosen_vecs: list[np.ndarray] = []
        chosen_ids: set[int] = set()
        day_counts: Counter[str] = Counter()
        unique_days = max(1, len({(r.get("taken_at") or "")[:10] for r in items}))
        soft_day_cap = max(3, int(math.ceil(quota / unique_days * 1.5)))

        for sim_limit, enforce_day in ((max_cosine_in_chapter, True), (0.91, False)):
            for r in ranked:
                if len(chosen) >= quota:
                    break
                fid = int(r["fileid"])
                if fid in chosen_ids:
                    continue
                day = (r.get("taken_at") or "")[:10]
                if enforce_day and day and day_counts[day] >= soft_day_cap:
                    continue
                v = img_vecs.get(fid)
                if v is not None and chosen_vecs and sim_limit < 1.0:
                    if max(float(np.dot(v, prev)) for prev in chosen_vecs) > sim_limit:
                        continue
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
    return selected[:target_count]
