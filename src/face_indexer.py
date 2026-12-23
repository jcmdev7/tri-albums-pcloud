"""Indexeur de visages IA (InsightFace / ArcFace ONNX) pour la recherche par personne sur le Dashboard.

Fonctionnalités :
- Analyse incrémentale des photos copiées dans Albums_V2 (ne re-scanne jamais une photo déjà analysée).
- Détection & empreintes faciales 512D via InsightFace (`buffalo_l` : RetinaFace + ArcFace w600k_r50).
- Regroupement automatique par personne (clustering cosinus avec gestion des grands volumes).
- Extraction d'un avatar portrait 96x96 JPEG base64 (~2.5 Ko) pour la meilleure photo de chaque personne.
- Export ultra-compact chiffré dans `vault.enc.json` (`faces.people` + `faces.photo_people`).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import requests
from PIL import Image, ImageOps

from .db import StateDB
from .geo import normalize_text

log = logging.getLogger("face_indexer")


def _encode_embedding(vec: np.ndarray) -> str:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return base64.b64encode(arr.astype(np.float16).tobytes()).decode("ascii")


def _decode_embedding(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0 else arr


def _crop_face_avatar_b64(img_bytes: bytes, bbox: list[float], size: int = 96) -> str:
    """Découpe un joli portrait carré centré sur le visage (avec marge) et l'encode en JPEG base64."""
    try:
        with Image.open(io.BytesIO(img_bytes)) as im_raw:
            im = ImageOps.exif_transpose(im_raw).convert("RGB")
            w, h = im.size
            x1, y1, x2, y2 = bbox
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            side = max(bw, bh) * 1.45
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0 - bh * 0.06
            left = max(0, int(round(cx - side / 2.0)))
            top = max(0, int(round(cy - side / 2.0)))
            right = min(w, int(round(cx + side / 2.0)))
            bottom = min(h, int(round(cy + side / 2.0)))
            if right - left < 16 or bottom - top < 16:
                return ""
            crop = im.crop((left, top, right, bottom)).resize((size, size), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            crop.save(buf, format="JPEG", quality=78, optimize=True)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return ""


class _InsightFaceDetector:
    """Wrapper léger autour d'InsightFace (RetinaFace + ArcFace ONNX CPU)."""

    def __init__(self, model_name: str = "buffalo_l", det_size: tuple[int, int] = (640, 640)) -> None:
        from insightface.app import FaceAnalysis  # type: ignore

        self.app = FaceAnalysis(name=model_name, providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=det_size)

    def detect(self, img_bytes: bytes) -> list[dict[str, Any]]:
        import cv2  # type: ignore

        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return []
        h, w = bgr.shape[:2]
        faces = self.app.get(bgr)
        out: list[dict[str, Any]] = []
        for f in faces:
            det_score = float(getattr(f, "det_score", 0.0))
            if det_score < 0.62:
                continue
            x1, y1, x2, y2 = [float(v) for v in f.bbox]
            bw, bh = x2 - x1, y2 - y1
            if bw < 26 or bh < 26:
                continue
            emb = getattr(f, "normed_embedding", None)
            if emb is None:
                emb = getattr(f, "embedding", None)
            if emb is None:
                continue
            out.append({
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "bbox_pct": [
                    round(max(0.0, x1 / max(1, w) * 100.0), 1),
                    round(max(0.0, y1 / max(1, h) * 100.0), 1),
                    round(min(100.0, bw / max(1, w) * 100.0), 1),
                    round(min(100.0, bh / max(1, h) * 100.0), 1),
                ],
                "score": round(det_score, 3),
                "area": round(bw * bh, 1),
                "emb": _encode_embedding(emb),
                "avatar": _crop_face_avatar_b64(img_bytes, [x1, y1, x2, y2]) if det_score >= 0.72 and bw >= 48 else "",
            })
        return out


def cluster_detected_faces(
    scanned_rows: list[tuple[int, list[dict[str, Any]]]],
    sim_threshold: float = 0.46,
    min_cluster_size: int = 2,
    max_people: int = 60,
) -> dict[str, Any]:
    """Regroupe les visages détectés par personne via clustering cosinus par centroïdes gloutons + fusion.

    Rapide O(N * K) même sur 30 000 photos, très précis avec les embeddings ArcFace 512D.
    """
    # Collecter tous les visages triés par qualité décroissante (les meilleurs visages initialisent des centroïdes propres)
    all_faces: list[dict[str, Any]] = []
    for dest_fileid, faces in scanned_rows:
        for f in faces:
            if not f.get("emb"):
                continue
            all_faces.append({
                "dest_fileid": int(dest_fileid),
                "vec": _decode_embedding(f["emb"]),
                "score": float(f.get("score") or 0.7),
                "area": float(f.get("area") or 0.0),
                "avatar": str(f.get("avatar") or ""),
            })

    if not all_faces:
        return {"people": [], "photo_people": {}}

    all_faces.sort(key=lambda x: (1 if x["avatar"] else 0, x["score"] * (x["area"] ** 0.25)), reverse=True)

    # 1. Assignation incrémentale aux centroïdes (moyenne mobile normalisée)
    clusters: list[dict[str, Any]] = []
    for face in all_faces:
        v = face["vec"]
        best_c = None
        best_sim = -1.0
        for c in clusters:
            sim = float(np.dot(v, c["centroid"]))
            if sim > best_sim:
                best_sim = sim
                best_c = c
        if best_c is not None and best_sim >= sim_threshold:
            best_c["items"].append(face)
            best_c["vec_sum"] = best_c["vec_sum"] + v
            nrm = float(np.linalg.norm(best_c["vec_sum"]))
            best_c["centroid"] = best_c["vec_sum"] / nrm if nrm > 0 else best_c["centroid"]
            if not best_c["avatar"] and face["avatar"]:
                best_c["avatar"] = face["avatar"]
        else:
            clusters.append({
                "centroid": v.copy(),
                "vec_sum": v.copy(),
                "items": [face],
                "avatar": face["avatar"],
            })

    # 2. Passe de fusion des centroïdes très proches (si 2 clusters appartiennent à la même personne)
    merge_thr = sim_threshold + 0.06
    merged: list[dict[str, Any]] = []
    for c in sorted(clusters, key=lambda x: len(x["items"]), reverse=True):
        target = None
        for m in merged:
            if float(np.dot(c["centroid"], m["centroid"])) >= merge_thr:
                target = m
                break
        if target is not None:
            target["items"].extend(c["items"])
            target["vec_sum"] = target["vec_sum"] + c["vec_sum"]
            nrm = float(np.linalg.norm(target["vec_sum"]))
            target["centroid"] = target["vec_sum"] / nrm if nrm > 0 else target["centroid"]
            if not target["avatar"] and c["avatar"]:
                target["avatar"] = c["avatar"]
        else:
            merged.append(c)

    # 3. Filtrer par taille minimale et formater pour le dashboard
    valid_clusters = [c for c in merged if len({it["dest_fileid"] for it in c["items"]}) >= min_cluster_size]
    valid_clusters.sort(key=lambda c: len({it["dest_fileid"] for it in c["items"]}), reverse=True)
    valid_clusters = valid_clusters[:max_people]

    people: list[dict[str, Any]] = []
    photo_people: dict[str, list[str]] = {}
    for idx, c in enumerate(valid_clusters, start=1):
        pid = f"p{idx}"
        unique_photos = sorted({it["dest_fileid"] for it in c["items"]})
        people.append({
            "id": pid,
            "name": f"Personne {idx}",
            "avatar": c["avatar"],
            "count": len(unique_photos),
        })
        for fid in unique_photos:
            key = str(fid)
            arr = photo_people.setdefault(key, [])
            if pid not in arr:
                arr.append(pid)

    return {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "people": people,
        "photo_people": photo_people,
    }


def index_faces_in_db(
    db: StateDB,
    pcloud_host: str,
    publink_code: str,
    only_country: str | None = None,
    max_photos: int = 0,
    max_runtime_minutes: float = 240.0,
    on_checkpoint: Callable[[], None] | None = None,
    detector: Any | None = None,
    image_bytes_fetcher: Callable[[int], bytes | None] | None = None,
) -> dict[str, Any]:
    """Scanne les visages de manière incrémentale, met à jour SQLite et recalcule les clusters de personnes."""
    det = detector or _InsightFaceDetector()
    already_scanned = db.get_scanned_face_ids()

    wanted_norm = normalize_text(only_country) if (only_country and only_country.strip()) else ""
    candidates: list[dict[str, Any]] = []
    for r in db.copied_photos():
        dest_id = int(r["dest_fileid"])
        if dest_id in already_scanned:
            continue
        if wanted_norm and normalize_text(str(r["country_name"] or "")) != wanted_norm:
            continue
        candidates.append(dict(r))

    if max_photos > 0:
        candidates = candidates[:max_photos]

    log.info(
        "Indexation visages IA : %d photo(s) à analyser (%d déjà indexées en base)",
        len(candidates),
        len(already_scanned),
    )

    session = requests.Session()
    base = pcloud_host.rstrip("/")

    def _download_thumb(dest_id: int) -> bytes | None:
        if image_bytes_fetcher is not None:
            return image_bytes_fetcher(dest_id)
        try:
            resp = session.get(
                f"{base}/getpubthumb",
                params={"code": publink_code, "fileid": dest_id, "size": "600x600", "crop": 0},
                timeout=30,
            )
            if resp.status_code == 200 and resp.content and resp.content[:2] == b"\xff\xd8":
                return resp.content
        except Exception:
            pass
        return None

    t0 = time.time()
    deadline = t0 + max_runtime_minutes * 60.0
    scanned_now = 0
    faces_found_now = 0

    # Télécharger par lots de 32 en parallèle puis inférer en CPU
    batch_size = 32
    for start in range(0, len(candidates), batch_size):
        if time.time() >= deadline:
            log.info("Budget temps atteint (%d min), arrêt propre avec sauvegarde", int(max_runtime_minutes))
            break
        batch = candidates[start: start + batch_size]
        downloaded: dict[int, bytes] = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = {pool.submit(_download_thumb, int(r["dest_fileid"])): int(r["dest_fileid"]) for r in batch}
            for fut in as_completed(futs):
                did = futs[fut]
                raw = fut.result()
                if raw:
                    downloaded[did] = raw

        for r in batch:
            did = int(r["dest_fileid"])
            raw = downloaded.get(did)
            if not raw:
                continue
            try:
                faces = det.detect(raw)
            except Exception as exc:
                log.warning("Erreur détection visages fileid=%d : %s", did, exc)
                faces = []
            db.upsert_face_scan(did, faces)
            scanned_now += 1
            faces_found_now += len(faces)

        db.commit()
        if scanned_now > 0 and (scanned_now % 1500 < batch_size):
            log.info("Progression visages IA : %d/%d photos analysées (%d visages détectés)", scanned_now, len(candidates), faces_found_now)
            if on_checkpoint:
                try:
                    on_checkpoint()
                except Exception as exc:
                    log.warning("Checkpoint pCloud temporairement ignoré (%s), poursuite du scan", exc)

    # Re-clusteriser sur l'ensemble des visages scannés en base
    all_scans = db.get_all_face_scans()
    index_payload = cluster_detected_faces(all_scans, sim_threshold=0.46, min_cluster_size=2, max_people=60)
    db.set_meta("faces_index_json", json.dumps(index_payload, ensure_ascii=False, separators=(",", ":")))
    db.commit()

    log.info(
        "Indexation visages IA terminée : +%d photos analysées | %d personne(s) identifiée(s) sur %d photo(s) taguée(s)",
        scanned_now,
        len(index_payload["people"]),
        len(index_payload["photo_people"]),
    )
    return {
        "scanned_now": scanned_now,
        "total_scanned": len(all_scans),
        "faces_found_now": faces_found_now,
        "people_count": len(index_payload["people"]),
        "tagged_photos": len(index_payload["photo_people"]),
    }
