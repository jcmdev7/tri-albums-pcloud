"""Curation IA esthétique & sémantique par CLIP (Vision + Texte via fastembed ONNX).

Objectif : sélectionner pour chaque pays les ~180 photos les plus fortes, variées
et mémorables pour un vrai beau livre photo, en éliminant automatiquement les
photos techniquement nettes mais sans intérêt éditorial (sols, panneaux, menus,
chambres d'hôtel, nourriture banale, cadrages répétitifs).
"""

from __future__ import annotations

import logging
import math
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np
import requests

log = logging.getLogger("ai_curator")

CLIP_VISION_MODEL = "Qdrant/clip-ViT-B-32-vision"
CLIP_TEXT_MODEL = "Qdrant/clip-ViT-B-32-text"

# Prompts positifs : esthétique National Geographic / beau livre de voyage
POSITIVE_PROMPTS = [
    "a breathtaking scenic travel landscape photograph with dramatic natural lighting",
    "an iconic historic temple, monument, or traditional architecture in travel photography",
    "a vibrant authentic cultural street scene or local market, National Geographic editorial photo",
    "a stunning coastal sunset, ocean view, mountain panorama, or tropical nature photograph",
    "a sharp vivid wildlife or memorable joyful travel portrait photograph",
]

# Prompts négatifs : photos "inutiles" pour un beau livre photo
NEGATIVE_PROMPTS = [
    "a boring accidental photo of a floor, pavement, wall, ceiling, or shoe",
    "a sign, information board, map, price list, ticket, menu, or text notice",
    "an uninteresting cluttered hotel room, luggage, car interior, or airport waiting area",
    "a plain snapshot of ordinary food on a table or a drink glass",
    "a blurry out-of-focus crowd, back of heads, or poorly framed mundane snapshot",
]


def _chapter_key(row: dict[str, Any]) -> str:
    place = row.get("city_name") or row.get("step_name") or "Découvertes"
    ym = (row.get("taken_at") or "")[:7] if row.get("taken_source") in ("exif", "filename") else ""
    return f"{ym} · {place}" if ym else str(place)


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


def curate_country_photos_ai(
    country_rows: list[dict[str, Any]],
    target_count: int = 180,
    pcloud_host: str = "https://eapi.pcloud.com",
    publink_code: str | None = None,
    max_candidates_for_clip: int = 650,
    max_cosine_in_chapter: float = 0.85,
    image_embedder: Callable[[list[Path]], np.ndarray] | None = None,
    text_embedder: Callable[[list[str]], np.ndarray] | None = None,
    thumb_fetcher: Callable[[list[dict[str, Any]], Path], dict[int, Path]] | None = None,
) -> list[dict[str, Any]]:
    """Sélectionne les `target_count` meilleures photos d'un pays avec scoring IA CLIP + diversité MMR."""
    eligible = [r for r in country_rows if r.get("kept") == 1 and r.get("dest_fileid")]
    if len(eligible) <= target_count:
        return sorted(eligible, key=lambda r: (r.get("taken_at") or "9999", int(r["fileid"])))

    # 1. Pré-sélection équilibrée par chapitre (jusqu'à max_candidates_for_clip) pour garder CLIP rapide (~20s/pays)
    by_ch: dict[str, list[dict[str, Any]]] = {}
    for r in eligible:
        by_ch.setdefault(_chapter_key(r), []).append(r)

    weights = {ch: math.sqrt(len(items)) for ch, items in by_ch.items()}
    total_w = sum(weights.values()) or 1.0

    pool_rows: list[dict[str, Any]] = []
    for ch, items in by_ch.items():
        ch_pool_cap = max(8, int(round(max_candidates_for_clip * weights[ch] / total_w)))
        ranked = sorted(
            items,
            key=lambda x: (float(x.get("quality_score") or 0.0), float(x.get("megapixels") or 0.0)),
            reverse=True,
        )
        pool_rows.extend(ranked[:ch_pool_cap])

    # 2. Scoring esthétique CLIP (Vision + Texte) + embeddings 512D pour diversité sémantique
    ai_scores: dict[int, float] = {}
    img_vecs: dict[int, np.ndarray] = {}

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

                    # Similarité max avec les prompts positifs vs prompts négatifs
                    pos_sim = np.max(ivecs @ pos_vecs.T, axis=1)
                    neg_sim = np.max(ivecs @ neg_vecs.T, axis=1)
                    raw_margin = pos_sim - 1.15 * neg_sim

                    # Normalisation 0..100 sur le lot du pays
                    lo, hi = float(np.percentile(raw_margin, 5)), float(np.percentile(raw_margin, 98))
                    span = max(1e-5, hi - lo)
                    for idx, r in enumerate(valid_rows):
                        fid = int(r["fileid"])
                        norm_ai = float(np.clip((raw_margin[idx] - lo) / span, 0.0, 1.0)) * 100.0
                        tech = float(r.get("quality_score") or 50.0)
                        # Bonus aux belles photos paysage/architecture, pénalité forte si négatif dominant
                        penalty = -25.0 if (neg_sim[idx] > pos_sim[idx] + 0.02) else 0.0
                        ai_scores[fid] = round(0.68 * norm_ai + 0.32 * tech + penalty, 2)
                        img_vecs[fid] = ivecs[idx]
                    log.info("Curation IA CLIP effectuée sur %d candidates (rejet esthétique actif)", len(valid_rows))
        except ImportError:
            log.info("fastembed indisponible : repli sur le score technique")
        except Exception as exc:
            log.warning("Curation IA CLIP indisponible (%s), repli sur score technique", exc)

    # 3. Allocation des quotas finaux par chapitre (total = target_count)
    pool_by_ch: dict[str, list[dict[str, Any]]] = {}
    for r in pool_rows:
        pool_by_ch.setdefault(_chapter_key(r), []).append(r)

    quotas: dict[str, int] = {}
    for ch, items in pool_by_ch.items():
        q = max(2, int(round(target_count * weights[ch] / total_w)))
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

    # 4. Sélection finale avec diversité sémantique MMR (évite 2 scènes quasi-identiques dans un chapitre)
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

        for sim_limit, enforce_day in ((max_cosine_in_chapter, True), (0.93, False), (1.01, False)):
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
                    max_sim = max(float(np.dot(v, prev)) for prev in chosen_vecs)
                    if max_sim > sim_limit:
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

    selected.sort(key=lambda r: (r.get("taken_at") or "9999", r.get("city_name") or "", int(r["fileid"])))
    return selected[:target_count]
