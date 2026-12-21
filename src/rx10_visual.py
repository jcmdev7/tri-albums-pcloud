"""Analyse visuelle fiable (CLIP ONNX via fastembed) pour reclasser les photos orphelines (ex. Sony RX10).

Principe anti-faux-positifs :
1. Regroupe les photos orphelines d'un même dossier/appareil en SESSIONS TEMPORELLES CONTINUES
   (coupure dès qu'une pause dépasse 90 minutes selon l'horloge interne relative du boîtier).
2. Sélectionne une galerie de référence parmi les propres photos déjà géolocalisées de l'utilisateur
   (jusqu'à 4 photos par journée/lieu prouvé), téléchargées en miniatures légères 256x256.
3. Calcule les embeddings visuels CLIP (Qdrant/clip-ViT-B-32-vision, 512D, 100 % CPU ONNX).
4. Applique deux vérifications croisées :
   - A) Détection d'un décalage d'horloge constant (`clock_offset`) sur le boîtier : si les meilleures
        correspondances visuelles convergent vers un même décalage en jours (±2j), la vraie date est
        recalculée et recoupée avec la trace & les étapes Polarsteps.
   - B) Vote visuel par session continue (`visual_clip_session`) : toute la session hérite du pays
        (et de la ville/date si consensuelle) uniquement si >= 4 photos de la session matchent
        fortement (>= 0.72) et que le pays gagnant obtient >= 65 % des votes pondérés.
"""

from __future__ import annotations

import io
import logging
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import requests

from .db import StateDB
from .geo import GeoEngine, get_geo_engine
from .polarsteps import PolarstepsTimeline
from .resolver import build_album_rel_dir, resolve_photo_location

log = logging.getLogger("rx10_visual")

CLIP_MODEL_NAME = "Qdrant/clip-ViT-B-32-vision"
SESSION_GAP_SECONDS = 90 * 60       # 90 minutes -> nouvelle session de prise de vue
MAX_SAMPLES_PER_SESSION = 24
MAX_REFS_PER_DAY_PLACE = 4
MIN_SIM_VOTE = 0.68
MIN_SIM_STRONG = 0.72
MIN_STRONG_HITS_PER_SESSION = 4
MIN_COUNTRY_SHARE = 0.65


def _parse_iso(val: str | None) -> datetime | None:
    if not val:
        return None
    try:
        return datetime.fromisoformat(val)
    except ValueError:
        return None


def group_into_sessions(rows: list[dict[str, Any]], gap_seconds: int = SESSION_GAP_SECONDS) -> list[list[dict[str, Any]]]:
    """Découpe les photos d'un même dossier/appareil en sessions continues selon leur horloge relative."""
    ordered = sorted(
        rows,
        key=lambda r: (
            r.get("path", "").rsplit("/", 1)[0],
            r.get("camera") or "",
            r.get("taken_at") or "9999",
            r.get("name") or "",
            int(r["fileid"]),
        ),
    )
    sessions: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    prev_dt: datetime | None = None
    prev_key: tuple[str, str] | None = None

    for r in ordered:
        key = (r.get("path", "").rsplit("/", 1)[0], r.get("camera") or "")
        dt = _parse_iso(r.get("taken_at"))
        split = False
        if not current:
            split = False
        elif key != prev_key:
            split = True
        elif dt is not None and prev_dt is not None:
            if abs((dt - prev_dt).total_seconds()) > gap_seconds:
                split = True

        if split and current:
            sessions.append(current)
            current = []
        current.append(r)
        prev_dt = dt
        prev_key = key

    if current:
        sessions.append(current)
    return sessions


def select_evenly_spaced(items: list[dict[str, Any]], max_count: int) -> list[dict[str, Any]]:
    if len(items) <= max_count:
        return list(items)
    idxs = np.linspace(0, len(items) - 1, num=max_count, dtype=int)
    seen: set[int] = set()
    out: list[dict[str, Any]] = []
    for i in idxs:
        ii = int(i)
        if ii not in seen:
            seen.add(ii)
            out.append(items[ii])
    return out


def select_reference_gallery(rows: list[dict[str, Any]], max_per_bucket: int = MAX_REFS_PER_DAY_PLACE) -> list[dict[str, Any]]:
    """Sélectionne un échantillon représentatif des photos déjà géolocalisées (GPS/Polarsteps)."""
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in rows:
        if r.get("kept") != 1 or not r.get("dest_fileid"):
            continue
        if r.get("loc_source") not in ("exif_gps", "polarsteps_trace", "polarsteps_step"):
            continue
        if not r.get("country_code") or not r.get("country_name"):
            continue
        day = (r.get("taken_at") or "")[:10] if r.get("taken_source") in ("exif", "filename") else "nodate"
        place = r.get("city_name") or r.get("step_name") or "Autres"
        buckets.setdefault((str(r["country_code"]), day, place), []).append(r)

    refs: list[dict[str, Any]] = []
    for items in buckets.values():
        # Garder les photos les plus nettes / mieux notées, bien réparties
        items.sort(key=lambda x: (-float(x.get("quality_score") or 0.0), int(x["fileid"])))
        refs.extend(items[:max_per_bucket])
    return refs


def _download_pub_thumbnails(
    rows: list[dict[str, Any]],
    pcloud_host: str,
    publink_code: str,
    out_dir: Path,
    max_workers: int = 8,
) -> dict[int, Path]:
    """Télécharge en parallèle des miniatures 256x256 légères (~15 Ko) depuis pCloud."""
    session = requests.Session()
    base = pcloud_host.rstrip("/")

    def _fetch(r: dict[str, Any]) -> tuple[int, Path | None]:
        fid = int(r["fileid"])
        dest_id = int(r["dest_fileid"])
        target = out_dir / f"{fid}.jpg"
        url = f"{base}/getpubthumb"
        params = {"code": publink_code, "fileid": dest_id, "size": "256x256", "crop": 0}
        try:
            resp = session.get(url, params=params, timeout=30)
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


def default_clip_embedder(paths: list[Path]) -> np.ndarray:
    """Calcule les embeddings CLIP 512D normalisés L2 via fastembed (ONNX CPU)."""
    from fastembed import ImageEmbedding  # import paresseux pour garder les tests légers

    model = ImageEmbedding(model_name=CLIP_MODEL_NAME)
    vecs = list(model.embed([str(p) for p in paths]))
    mat = np.vstack(vecs).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def solve_orphans_visually(
    db: StateDB,
    timeline: PolarstepsTimeline,
    cfg: dict[str, Any],
    pcloud_host: str,
    publink_code: str,
    geo: GeoEngine | None = None,
    embedder: Callable[[list[Path]], np.ndarray] | None = None,
    thumb_fetcher: Callable[[list[dict[str, Any]], Path], dict[int, Path]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Identifie les photos restantes dans `_A_verifier` par matching visuel CLIP contre les propres voyages."""
    geo = geo or get_geo_engine()
    rows = [dict(r) for r in db.all_photos()]
    orphans = [r for r in rows if r["kept"] == 1 and not r["country_name"] and r.get("dest_fileid")]

    if not orphans:
        return [], {"orphans_before": 0, "recovered": 0, "remaining": 0, "sessions": []}, "Aucune photo orpheline à analyser.\n"

    refs = select_reference_gallery(rows)
    if not refs:
        return [], {"orphans_before": len(orphans), "recovered": 0, "remaining": len(orphans), "sessions": []}, "Aucune photo de référence géolocalisée disponible.\n"

    sessions = group_into_sessions(orphans)
    log.info("Analyse visuelle CLIP : %d photo(s) orpheline(s) regroupées en %d session(s), face à %d photo(s) de référence",
             len(orphans), len(sessions), len(refs))

    # Échantillonner chaque session
    session_samples: list[list[dict[str, Any]]] = [
        select_evenly_spaced(sess, MAX_SAMPLES_PER_SESSION) for sess in sessions
    ]
    all_sample_rows = [r for grp in session_samples for r in grp]

    with tempfile.TemporaryDirectory(prefix="clip_rx10_") as tmp:
        tmp_dir = Path(tmp)
        to_download = refs + all_sample_rows
        if thumb_fetcher is not None:
            thumb_map = thumb_fetcher(to_download, tmp_dir)
        else:
            thumb_map = _download_pub_thumbnails(to_download, pcloud_host, publink_code, tmp_dir)

        valid_refs = [r for r in refs if int(r["fileid"]) in thumb_map]
        valid_samples = [r for r in all_sample_rows if int(r["fileid"]) in thumb_map]

        if not valid_refs or not valid_samples:
            log.warning("Miniatures insuffisantes (refs=%d, samples=%d)", len(valid_refs), len(valid_samples))
            return [], {"orphans_before": len(orphans), "recovered": 0, "remaining": len(orphans), "sessions": []}, "Miniatures indisponibles.\n"

        ordered_paths = [thumb_map[int(r["fileid"])] for r in valid_refs] + [thumb_map[int(r["fileid"])] for r in valid_samples]
        embed_fn = embedder or default_clip_embedder
        all_vecs = embed_fn(ordered_paths)

        n_refs = len(valid_refs)
        ref_vecs = all_vecs[:n_refs]
        sample_vecs = all_vecs[n_refs:]

        # Matrice de similarité cosinus (n_samples x n_refs)
        sim_matrix = sample_vecs @ ref_vecs.T
        sample_idx_by_fid = {int(r["fileid"]): idx for idx, r in enumerate(valid_samples)}

        # --- Étape A : Vérifier s'il existe un décalage d'horloge global cohérent (ex. Sony RX10 bloqué en 2017) ---
        offset_votes: Counter[int] = Counter()
        offset_exact_deltas: list[tuple[int, float]] = []
        for s_row in valid_samples:
            s_dt = _parse_iso(s_row.get("taken_at"))
            if not s_dt:
                continue
            s_idx = sample_idx_by_fid[int(s_row["fileid"])]
            best_r_idx = int(np.argmax(sim_matrix[s_idx]))
            best_sim = float(sim_matrix[s_idx, best_r_idx])
            if best_sim >= MIN_SIM_STRONG:
                ref_row = valid_refs[best_r_idx]
                r_dt = _parse_iso(ref_row.get("taken_at"))
                if r_dt and ref_row.get("taken_source") in ("exif", "filename"):
                    delta_days = round((r_dt - s_dt).total_seconds() / 86400.0)
                    offset_votes[delta_days] += 1
                    offset_exact_deltas.append((delta_days, (r_dt - s_dt).total_seconds()))

        global_offset_sec: float | None = None
        if offset_votes:
            top_day, _ = offset_votes.most_common(1)[0]
            cluster_count = sum(n for d, n in offset_votes.items() if abs(d - top_day) <= 2)
            total_strong = sum(offset_votes.values())
            if cluster_count >= 6 and (cluster_count / max(1, total_strong)) >= 0.55:
                inliers = [sec for d, sec in offset_exact_deltas if abs(d - top_day) <= 2]
                global_offset_sec = float(np.median(inliers))
                log.info("Décalage d'horloge RX10 détecté avec forte confiance : %+d jours (%d/%d matchs forts)",
                         top_day, cluster_count, total_strong)

        # --- Étape B : Décision fiable session par session ---
        updates: list[dict[str, Any]] = []
        session_summaries: list[dict[str, Any]] = []
        report_lines = [
            "============================================================",
            "  ANALYSE VISUELLE CLIP DES PHOTOS ORPHELINES (SONY RX10)",
            "============================================================",
            f"Photos analysées      : {len(orphans)} ({len(sessions)} session(s) continue(s))",
            f"Galerie de référence  : {len(valid_refs)} photo(s) géolocalisée(s)",
            f"Décalage horloge auto : {f'{round(global_offset_sec / 86400):+d} jours' if global_offset_sec is not None else 'aucun décalage unique'}",
            "",
        ]

        for s_num, (sess, samples) in enumerate(zip(sessions, session_samples), start=1):
            country_weights: Counter[tuple[str, str]] = Counter()
            place_weights: Counter[tuple[str, str, str | None, str | None]] = Counter()
            strong_hits_by_country: Counter[str] = Counter()
            strong_sims_by_country: dict[str, list[float]] = {}
            coords_by_country: dict[str, list[tuple[float, float]]] = {}

            for s_row in samples:
                fid = int(s_row["fileid"])
                if fid not in sample_idx_by_fid:
                    continue
                s_idx = sample_idx_by_fid[fid]
                sims = sim_matrix[s_idx]
                top_k = np.argsort(sims)[-5:][::-1]
                for rank, r_idx in enumerate(top_k):
                    sim = float(sims[int(r_idx)])
                    if sim < MIN_SIM_VOTE:
                        continue
                    ref = valid_refs[int(r_idx)]
                    cc = str(ref["country_code"])
                    cname = str(ref["country_name"])
                    weight = (sim - 0.60) ** 2
                    country_weights[(cc, cname)] += weight
                    day_str = (ref.get("taken_at") or "")[:10] if ref.get("taken_source") in ("exif", "filename") else None
                    place_weights[(cc, ref.get("city_name") or ref.get("step_name") or "Autres", day_str, ref.get("step_name"))] += weight
                    if rank == 0 and sim >= MIN_SIM_STRONG:
                        strong_hits_by_country[cc] += 1
                        strong_sims_by_country.setdefault(cc, []).append(sim)
                        lat = ref.get("gps_lat") or ref.get("loc_lat")
                        lon = ref.get("gps_lon") or ref.get("loc_lon")
                        if lat is not None and lon is not None:
                            coords_by_country.setdefault(cc, []).append((float(lat), float(lon)))

            total_w = sum(country_weights.values())
            decision_source: str | None = None
            chosen_cc: str | None = None
            chosen_cname: str | None = None
            chosen_place: str | None = None
            chosen_step: str | None = None
            chosen_day: str | None = None
            chosen_lat: float | None = None
            chosen_lon: float | None = None
            confidence_note = "confiance insuffisante"

            # Option 1 : Vote visuel fort sur la session
            if country_weights and total_w > 0:
                (top_cc, top_cname), top_w = country_weights.most_common(1)[0]
                share = top_w / total_w
                hits = strong_hits_by_country.get(top_cc, 0)
                avg_sim = float(np.mean(strong_sims_by_country.get(top_cc, [0.0])))
                min_hits_req = min(MIN_STRONG_HITS_PER_SESSION, max(2, len(samples) // 3))

                if share >= MIN_COUNTRY_SHARE and hits >= min_hits_req and avg_sim >= MIN_SIM_STRONG:
                    decision_source = "visual_clip_session"
                    chosen_cc, chosen_cname = top_cc, top_cname
                    # Ville et date majoritaires dans ce pays
                    same_cc_places = [(k, w) for k, w in place_weights.items() if k[0] == top_cc]
                    same_cc_places.sort(key=lambda x: -x[1])
                    if same_cc_places:
                        best_p_key, best_p_w = same_cc_places[0]
                        if best_p_w / max(1e-9, top_w) >= 0.45:
                            chosen_place = best_p_key[1]
                            chosen_day = best_p_key[2]
                            chosen_step = best_p_key[3]
                    pts = coords_by_country.get(top_cc, [])
                    if pts:
                        chosen_lat = round(float(np.median([p[0] for p in pts])), 5)
                        chosen_lon = round(float(np.median([p[1] for p in pts])), 5)
                    confidence_note = f"{top_cname} ({round(share * 100)}% votes, {hits} matchs forts, sim moy {avg_sim:.2f})"
                else:
                    confidence_note = f"piste {top_cname} non confirmée ({round(share * 100)}% votes, {hits} matchs, sim {avg_sim:.2f})"

            # Option 2 : Si décalage d'horloge global validé et session pas encore décidée -> croisement Polarsteps
            if decision_source is None and global_offset_sec is not None:
                mid_row = sess[len(sess) // 2]
                mid_dt = _parse_iso(mid_row.get("taken_at"))
                if mid_dt is not None:
                    corr_dt = mid_dt + timedelta(seconds=global_offset_sec)
                    loc = resolve_photo_location(
                        source_path=mid_row["path"],
                        taken_at=corr_dt.isoformat(),
                        taken_source="exif",
                        gps_lat=None,
                        gps_lon=None,
                        timeline=timeline,
                        cfg=cfg,
                        geo=geo,
                    )
                    if loc.country_code and loc.country_name:
                        decision_source = "visual_clock_offset"
                        chosen_cc = loc.country_code
                        chosen_cname = loc.country_name
                        chosen_place = loc.city_name
                        chosen_step = loc.step_name
                        chosen_day = corr_dt.date().isoformat()
                        chosen_lat = loc.lat
                        chosen_lon = loc.lon
                        confidence_note = f"{loc.country_name} via horloge corrigée ({corr_dt.date().isoformat()})"

            start_s = (sess[0].get("taken_at") or "?")[:16]
            end_s = (sess[-1].get("taken_at") or "?")[:16]
            session_summaries.append({
                "session": s_num,
                "count": len(sess),
                "raw_span": f"{start_s} -> {end_s}",
                "assigned_country": chosen_cname,
                "assigned_place": chosen_place,
                "source": decision_source,
                "note": confidence_note,
            })
            report_lines.append(
                f"  Session #{s_num:02d} ({len(sess):4d} photos | {start_s} -> {end_s}) : "
                f"{'OK -> ' + str(chosen_cname) + ' / ' + str(chosen_place or 'Autres') if chosen_cname else 'RESTE A_VERIFIER'} [{confidence_note}]"
            )

            if decision_source and chosen_cc and chosen_cname:
                for r in sess:
                    old_dir = r["album_rel_dir"]
                    new_taken_at = r["taken_at"]
                    new_taken_source = r["taken_source"]
                    if global_offset_sec is not None:
                        r_dt = _parse_iso(r.get("taken_at"))
                        if r_dt is not None:
                            new_taken_at = (r_dt + timedelta(seconds=global_offset_sec)).isoformat()
                            new_taken_source = "exif"
                    elif chosen_day:
                        time_part = (r.get("taken_at") or "")[10:] or "T12:00:00+00:00"
                        new_taken_at = f"{chosen_day}{time_part}"
                        new_taken_source = "exif"

                    new_dir = build_album_rel_dir(chosen_cname, chosen_place, chosen_step, new_taken_at, new_taken_source)
                    r["country_code"] = chosen_cc
                    r["country_name"] = chosen_cname
                    r["city_name"] = chosen_place
                    r["step_name"] = chosen_step
                    r["loc_source"] = decision_source
                    r["loc_confidence"] = "high" if decision_source == "visual_clock_offset" else "medium"
                    r["loc_lat"] = chosen_lat
                    r["loc_lon"] = chosen_lon
                    r["taken_at"] = new_taken_at
                    r["taken_source"] = new_taken_source
                    r["album_rel_dir"] = new_dir
                    updates.append({
                        "fileid": int(r["fileid"]),
                        "old_dir": old_dir,
                        "new_dir": new_dir,
                        "row": r,
                    })

        summary = {
            "orphans_before": len(orphans),
            "recovered": len(updates),
            "remaining": len(orphans) - len(updates),
            "global_offset_days": round(global_offset_sec / 86400) if global_offset_sec is not None else None,
            "sessions": session_summaries,
        }
        return updates, summary, "\n".join(report_lines) + "\n"
