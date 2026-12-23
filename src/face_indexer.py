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


def _resolve_pid(pid: str, merges: dict[str, str]) -> str:
    cur = pid
    seen: set[str] = set()
    while cur in merges and cur not in seen:
        seen.add(cur)
        cur = str(merges[cur])
    return cur


def _select_diverse_prototypes(vecs: list[np.ndarray], max_k: int = 12) -> list[np.ndarray]:
    """Sélectionne jusqu'à `max_k` empreintes variées (angles, lumières, âges) + le centroïde moyen."""
    if not vecs:
        return []
    mat = np.vstack(vecs).astype(np.float32)
    mean_v = np.mean(mat, axis=0)
    nrm = float(np.linalg.norm(mean_v))
    centroid = mean_v / nrm if nrm > 0 else mat[0]
    if len(vecs) <= max_k:
        return [centroid] + list(vecs)

    # Farthest-point sampling depuis le centroïde pour couvrir profils, sourires et évolutions d'âge
    chosen: list[np.ndarray] = [centroid]
    chosen_idx: set[int] = set()
    sims_to_c = mat @ centroid
    first_i = int(np.argmax(sims_to_c))
    chosen.append(mat[first_i])
    chosen_idx.add(first_i)
    while len(chosen) < max_k + 1 and len(chosen_idx) < len(vecs):
        # Choisir le vecteur le moins similaire aux prototypes déjà retenus (mais cohérent avec le centroïde >= 0.35)
        best_i = -1
        best_min_sim = 2.0
        for i in range(len(vecs)):
            if i in chosen_idx or float(sims_to_c[i]) < 0.35:
                continue
            max_s = max(float(np.dot(mat[i], p)) for p in chosen[1:])
            if max_s < best_min_sim:
                best_min_sim = max_s
                best_i = i
        if best_i < 0:
            break
        chosen.append(mat[best_i])
        chosen_idx.add(best_i)
    return chosen


def cluster_detected_faces(
    scanned_rows: list[tuple[int, list[dict[str, Any]]]],
    sim_threshold: float = 0.46,
    min_cluster_size: int = 2,
    max_people: int = 60,
    feedback: dict[str, Any] | None = None,
    prev_index: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Regroupe les visages détectés par personne, avec apprentissage guidé optionnel (`feedback`).

    Si l'utilisateur a fourni `visages-personnes.json` (renommages, fusions, ajouts/retraits manuels) :
    1. Construit un profil multi-prototypes (centroïde + jusqu'à 12 angles/âges) pour chaque personne nommée.
    2. Ré-analyse TOUS les visages scannés (y compris les visages isolés loupés au 1er passage) avec un seuil
       de rattrapage calibré (0.40 + marge 0.06 vs 2e candidat) pour retrouver les photos manquées !
    3. Respecte strictement toutes les corrections manuelles (retraits et ajouts).
    """
    all_faces: list[dict[str, Any]] = []
    faces_by_photo: dict[str, list[dict[str, Any]]] = {}
    for dest_fileid, faces in scanned_rows:
        for f in faces:
            if not f.get("emb"):
                continue
            rec = {
                "dest_fileid": int(dest_fileid),
                "vec": _decode_embedding(f["emb"]),
                "score": float(f.get("score") or 0.7),
                "area": float(f.get("area") or 0.0),
                "avatar": str(f.get("avatar") or ""),
            }
            all_faces.append(rec)
            faces_by_photo.setdefault(str(int(dest_fileid)), []).append(rec)

    if not all_faces:
        return {"people": [], "photo_people": {}}

    all_faces.sort(key=lambda x: (1 if x["avatar"] else 0, x["score"] * (x["area"] ** 0.25)), reverse=True)

    # ------------------------------------------------------------------
    # PHASE A : Apprentissage guidé par les personnes nommées/corrigées
    # ------------------------------------------------------------------
    named_people: dict[str, dict[str, Any]] = {}
    assigned_face_objs: set[int] = set()  # id(face) déjà attribués à une personne nommée
    feedback = feedback or {}
    renames: dict[str, str] = {str(k): str(v).strip() for k, v in (feedback.get("renames") or {}).items() if str(v).strip()}
    merges: dict[str, str] = {str(k): str(v) for k, v in (feedback.get("merges") or {}).items()}
    deleted_set: set[str] = {_resolve_pid(str(x), merges) for x in (feedback.get("deleted") or [])}
    custom_people: list[dict[str, Any]] = list(feedback.get("customPeople") or [])
    photo_adds: dict[str, list[str]] = feedback.get("photoAdds") or {}
    photo_removes: dict[str, list[str]] = feedback.get("photoRemoves") or {}

    has_feedback = bool(renames or merges or custom_people or photo_adds or photo_removes)

    if has_feedback:
        prev_photo_people: dict[str, list[str]] = (prev_index or {}).get("photo_people") or {}
        prev_people_map: dict[str, dict[str, Any]] = {
            str(p["id"]): p for p in ((prev_index or {}).get("people") or []) if p.get("id")
        }

        # 1. Identifier toutes les personnes cibles nommées / personnalisées
        seed_photos_by_pid: dict[str, set[str]] = {}
        avatars_by_pid: dict[str, str] = {}
        names_by_pid: dict[str, str] = {}

        for pid, pinfo in prev_people_map.items():
            rid = _resolve_pid(pid, merges)
            if rid in deleted_set:
                continue
            final_name = renames.get(rid) or renames.get(pid) or pinfo.get("name") or rid
            # On ne considère comme "guide" que les personnes explicitement renommées ou fusionnées
            is_named = (rid in renames) or (pid in renames) or (pid in merges) or (not str(final_name).startswith("Personne "))
            if is_named:
                names_by_pid[rid] = final_name
                if not avatars_by_pid.get(rid) and pinfo.get("avatar"):
                    avatars_by_pid[rid] = str(pinfo["avatar"])
                seed_photos_by_pid.setdefault(rid, set())

        for cp in custom_people:
            cid = _resolve_pid(str(cp.get("id") or ""), merges)
            if not cid or cid in deleted_set:
                continue
            names_by_pid[cid] = renames.get(cid) or str(cp.get("name") or "Sans nom").strip()
            if cp.get("avatar") and not avatars_by_pid.get(cid):
                avatars_by_pid[cid] = str(cp["avatar"])
            seed_photos_by_pid.setdefault(cid, set())

        # Rattacher les photos précédemment identifiées (en respectant fusions & retraits)
        for photo_k, pids in prev_photo_people.items():
            rem_here = {_resolve_pid(str(x), merges) for x in (photo_removes.get(photo_k) or [])}
            for pid in pids:
                rid = _resolve_pid(str(pid), merges)
                if rid in names_by_pid and rid not in rem_here:
                    seed_photos_by_pid[rid].add(photo_k)

        # Rattacher les photos ajoutées manuellement par l'utilisateur
        for photo_k, pids in photo_adds.items():
            for pid in pids:
                rid = _resolve_pid(str(pid), merges)
                if rid in names_by_pid:
                    seed_photos_by_pid[rid].add(photo_k)

        # 2. Extraire les empreintes faciales d'apprentissage pour chaque personne nommée
        prototypes_by_pid: dict[str, list[np.ndarray]] = {}
        for rid, photo_keys in seed_photos_by_pid.items():
            # Priorité aux photos avec 1 seul visage (certitude à 100 % que c'est bien cette personne !)
            solo_vecs: list[np.ndarray] = []
            multi_vecs: list[np.ndarray] = []
            for pk in photo_keys:
                flist = faces_by_photo.get(pk) or []
                if len(flist) == 1:
                    solo_vecs.append(flist[0]["vec"])
                    if not avatars_by_pid.get(rid) and flist[0]["avatar"]:
                        avatars_by_pid[rid] = flist[0]["avatar"]
                elif len(flist) > 1:
                    for f in flist:
                        multi_vecs.append(f["vec"])

            train_vecs = list(solo_vecs)
            if train_vecs and multi_vecs:
                # Ajouter aussi les visages des photos de groupe qui matchent fortement le centroïde solo
                solo_c = np.mean(np.vstack(train_vecs), axis=0)
                solo_c = solo_c / max(1e-6, float(np.linalg.norm(solo_c)))
                for mv in multi_vecs:
                    if float(np.dot(mv, solo_c)) >= 0.42:
                        train_vecs.append(mv)
            elif not train_vecs and multi_vecs:
                # Si la personne n'apparaît que dans des photos de groupe, trouver le sous-groupe récurrent
                train_vecs = multi_vecs[:24]

            if train_vecs:
                prototypes_by_pid[rid] = _select_diverse_prototypes(train_vecs, max_k=12)

            named_people[rid] = {
                "id": rid,
                "name": names_by_pid[rid],
                "avatar": avatars_by_pid.get(rid, ""),
                "photos": set(photo_keys),
            }

        # 3. Passe de RATTRAPAGE IA sur TOUS les visages scannés !
        if prototypes_by_pid:
            catch_threshold = 0.40
            margin_threshold = 0.06
            recovered_total = 0
            for face in all_faces:
                pk = str(face["dest_fileid"])
                rem_here = {_resolve_pid(str(x), merges) for x in (photo_removes.get(pk) or [])}
                v = face["vec"]
                scores: list[tuple[float, str]] = []
                for rid, protos in prototypes_by_pid.items():
                    if rid in rem_here:
                        continue
                    best_s = max(float(np.dot(v, pr)) for pr in protos)
                    scores.append((best_s, rid))
                if not scores:
                    continue
                scores.sort(reverse=True)
                top_sim, top_rid = scores[0]
                second_sim = scores[1][0] if len(scores) > 1 else -1.0
                if top_sim >= catch_threshold and (top_sim - second_sim) >= margin_threshold:
                    if pk not in named_people[top_rid]["photos"]:
                        recovered_total += 1
                    named_people[top_rid]["photos"].add(pk)
                    if not named_people[top_rid]["avatar"] and face["avatar"]:
                        named_people[top_rid]["avatar"] = face["avatar"]
                    assigned_face_objs.add(id(face))
            log.info(
                "Apprentissage visages IA guidé par vos noms (%d personne(s)) : +%d nouvelle(s) photo(s) retrouvée(s) !",
                len(prototypes_by_pid),
                recovered_total,
            )

    # ------------------------------------------------------------------
    # PHASE B : Clustering automatique sur les visages restants non nommés
    # ------------------------------------------------------------------
    remaining_faces = [f for f in all_faces if id(f) not in assigned_face_objs]
    clusters: list[dict[str, Any]] = []
    for face in remaining_faces:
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

    valid_clusters = [c for c in merged if len({it["dest_fileid"] for it in c["items"]}) >= min_cluster_size]
    valid_clusters.sort(key=lambda c: len({it["dest_fileid"] for it in c["items"]}), reverse=True)

    # Combiner d'abord les personnes nommées (en gardant leurs IDs stables !), puis les nouveaux clusters
    people: list[dict[str, Any]] = []
    photo_people: dict[str, list[str]] = {}
    used_ids: set[str] = set()

    for np_entry in sorted(named_people.values(), key=lambda x: len(x["photos"]), reverse=True):
        pid = np_entry["id"]
        used_ids.add(pid)
        photos_sorted = sorted(np_entry["photos"])
        people.append({
            "id": pid,
            "name": np_entry["name"],
            "avatar": np_entry["avatar"],
            "count": len(photos_sorted),
        })
        for pk in photos_sorted:
            arr = photo_people.setdefault(pk, [])
            if pid not in arr:
                arr.append(pid)

    next_num = 1
    for c in valid_clusters:
        if len(people) >= max_people:
            break
        while f"p{next_num}" in used_ids or f"p{next_num}" in deleted_set:
            next_num += 1
        pid = f"p{next_num}"
        next_num += 1
        used_ids.add(pid)
        unique_photos = sorted({str(it["dest_fileid"]) for it in c["items"]})
        people.append({
            "id": pid,
            "name": f"Personne {len(people) + 1}",
            "avatar": c["avatar"],
            "count": len(unique_photos),
        })
        for pk in unique_photos:
            arr = photo_people.setdefault(pk, [])
            if pid not in arr:
                arr.append(pid)

    return {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "people": people,
        "photo_people": photo_people,
    }


def load_pcloud_face_feedback(pc: Any, work_dir: str) -> dict[str, Any] | None:
    """Charge `/_Tri_Polarsteps_Bot/_bot/visages-personnes.json` depuis pCloud si l'utilisateur l'y a déposé."""
    if pc is None:
        return None
    try:
        raw = pc.download_bytes(work_dir, "visages-personnes.json")
        if not raw:
            return None
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
        if isinstance(parsed, dict):
            log.info("Feedback visages utilisateur chargé depuis pCloud (%s/visages-personnes.json)", work_dir)
            return parsed
    except Exception as exc:
        log.warning("Lecture de visages-personnes.json ignorée (%s)", exc)
    return None


def index_faces_in_db(
    db: StateDB,
    pcloud_host: str,
    publink_code: str,
    only_country: str | None = None,
    max_photos: int = 0,
    max_runtime_minutes: float = 240.0,
    recluster_only: bool = False,
    feedback: dict[str, Any] | None = None,
    on_checkpoint: Callable[[], None] | None = None,
    detector: Any | None = None,
    image_bytes_fetcher: Callable[[int], bytes | None] | None = None,
) -> dict[str, Any]:
    """Scanne les visages de manière incrémentale (ou re-matche instantanément si `recluster_only=True`)."""
    scanned_now = 0
    faces_found_now = 0

    if not recluster_only:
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

    # Re-clusteriser sur l'ensemble des visages scannés en base (avec apprentissage guidé si feedback fourni !)
    prev_index = None
    raw_prev = db.get_meta("faces_index_json")
    if raw_prev:
        try:
            prev_index = json.loads(raw_prev)
        except ValueError:
            prev_index = None

    all_scans = db.get_all_face_scans()
    index_payload = cluster_detected_faces(
        all_scans,
        sim_threshold=0.46,
        min_cluster_size=2,
        max_people=60,
        feedback=feedback,
        prev_index=prev_index,
    )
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
