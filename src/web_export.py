"""Export léger pour la mini page web du parcours + suivi du robot.

Sécurité :
- `docs/status.json` et `dashboard/data.json` ne contiennent AUCUNE photo ni lien pCloud
  (uniquement les compteurs d'avancement et le nombre de photos par pays).
- `docs/vault.enc.json` contient le code de partage pCloud, les voyages, les étapes,
  la trace GPS simplifiée et le catalogue compact de toutes les photos triées,
  compressé en gzip et chiffré en AES-256-GCM (PBKDF2-HMAC-SHA256, 100 000 itérations),
  déchiffrable 100 % côté navigateur via Web Crypto API (`crypto.subtle`).
"""

from __future__ import annotations

import base64
import gzip
import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from .db import StateDB

PBKDF2_ITERATIONS = 100_000


def generate_access_code() -> str:
    """Génère un code d'accès lisible et robuste (ex. VOYAGE-4K9P-7X2M)."""
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    p1 = "".join(secrets.choice(alphabet) for _ in range(4))
    p2 = "".join(secrets.choice(alphabet) for _ in range(4))
    return f"VOYAGE-{p1}-{p2}"


def encrypt_vault_payload(payload: dict[str, Any], password: str) -> dict[str, Any]:
    """Compresse en gzip et chiffre un objet JSON en AES-256-GCM compatible WebCrypto."""
    if not password:
        raise ValueError("Mot de passe de chiffrement vide")
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    compressed = gzip.compress(raw, compresslevel=6)

    salt = os.urandom(16)
    iv = os.urandom(12)
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=PBKDF2_ITERATIONS,
    )
    key = kdf.derive(password.encode("utf-8"))
    ciphertext = AESGCM(key).encrypt(iv, compressed, None)

    return {
        "v": 1,
        "alg": "AES-256-GCM",
        "kdf": "PBKDF2-SHA256",
        "iter": PBKDF2_ITERATIONS,
        "gzip": True,
        "salt": base64.b64encode(salt).decode("ascii"),
        "iv": base64.b64encode(iv).decode("ascii"),
        "ct": base64.b64encode(ciphertext).decode("ascii"),
    }


def decrypt_vault_payload(envelope: dict[str, Any], password: str) -> dict[str, Any]:
    """Déchiffre un coffre AES-256-GCM (utilisé dans les tests pour vérifier la symétrie)."""
    salt = base64.b64decode(envelope["salt"])
    iv = base64.b64decode(envelope["iv"])
    ct = base64.b64decode(envelope["ct"])
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=int(envelope["iter"]),
    )
    key = kdf.derive(password.encode("utf-8"))
    plain = AESGCM(key).decrypt(iv, ct, None)
    if envelope.get("gzip"):
        plain = gzip.decompress(plain)
    return json.loads(plain.decode("utf-8"))


def _decimate_trace(rows: list[Any], max_points: int = 2400) -> list[list[Any]]:
    """Réduit intelligemment le nombre de points GPS pour une carte Leaflet ultra fluide."""
    n = len(rows)
    if n == 0:
        return []
    step = max(1, n // max_points)
    out: list[list[Any]] = []
    for i in range(0, n, step):
        r = rows[i]
        out.append([r["trip_id"] or "", int(r["ts"]), round(float(r["lat"]), 4), round(float(r["lon"]), 4)])
    # Toujours inclure le dernier point
    if (n - 1) % step != 0:
        r = rows[-1]
        out.append([r["trip_id"] or "", int(r["ts"]), round(float(r["lat"]), 4), round(float(r["lon"]), 4)])
    return out


def build_status_json(db: StateDB, total_source_images: int | None = None) -> dict[str, Any]:
    """Produit le JSON de suivi public (compteurs uniquement, aucune donnée privée)."""
    stats = db.summary_stats()
    phase = db.get_meta("phase", "init") or "init"
    images = total_source_images if total_source_images is not None else int(db.get_meta("total_source_images", "0") or 0)
    images = max(images, stats["analysed"])

    if phase == "done":
        progress = 1.0
    elif phase == "copy" and stats["kept"] > 0:
        progress = 0.70 + 0.30 * min(1.0, stats["copied"] / stats["kept"])
    elif phase == "select":
        progress = 0.65
    elif phase == "scan" and images > 0:
        progress = 0.60 * min(1.0, stats["analysed"] / images)
    else:
        progress = 0.0

    raw_diag = db.get_meta("diagnostic_a_verifier")
    diagnostic = None
    if raw_diag:
        try:
            diagnostic = json.loads(raw_diag)
        except ValueError:
            diagnostic = None

    return {
        "schema_version": 3,
        "updated": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "progress": round(progress, 4),
        "totals": {
            "images": images,
            "analysed": stats["analysed"],
            "kept": stats["kept"],
            "copied": stats["copied"],
            "failed": stats["failed"],
        },
        "reasons": stats["reasons"],
        "countries": stats["countries"],
        "diagnostic_a_verifier": diagnostic,
        "vault_ready": stats["copied"] > 0 and bool(db.get_meta("pcloud_publink_code")),
        "last_error": db.get_meta("last_error") or None,
    }


def build_vault_payload(db: StateDB, pcloud_host: str, publink_code: str) -> dict[str, Any]:
    """Construit le catalogue ultra-compact pour la carte et la galerie web."""
    trips = [
        {
            "id": r["trip_id"],
            "name": r["name"],
            "start": (r["start_at"] or "")[:10],
            "end": (r["end_at"] or "")[:10],
        }
        for r in db.get_trips()
    ]
    steps = [
        {
            "id": r["step_id"],
            "trip": r["trip_id"] or "",
            "trip_name": r["trip_name"] or "",
            "name": r["name"],
            "country": r["country_name"] or "",
            "lat": round(float(r["lat"]), 4) if r["lat"] is not None else None,
            "lon": round(float(r["lon"]), 4) if r["lon"] is not None else None,
            "start": (r["start_at"] or "")[:10],
            "desc": r["description"] or "",
        }
        for r in db.get_steps()
    ]
    trace = _decimate_trace(db.get_trace())

    # Tables de chaînes indexées pour garder le JSON très léger même avec 30 000 photos
    countries_dict: list[str] = []
    countries_idx: dict[str, int] = {}
    places_dict: list[str] = []
    places_idx: dict[str, int] = {}
    sources_dict: list[str] = []
    sources_idx: dict[str, int] = {}

    def intern(val: str, arr: list[str], mapping: dict[str, int]) -> int:
        if val not in mapping:
            mapping[val] = len(arr)
            arr.append(val)
        return mapping[val]

    photos_compact: list[list[Any]] = []
    for r in db.copied_photos():
        country = r["country_name"] or "_A_verifier"
        place = r["city_name"] or r["step_name"] or "Autres"
        src = r["loc_source"] or "unknown"
        lat = r["gps_lat"] if r["gps_lat"] is not None else r["loc_lat"]
        lon = r["gps_lon"] if r["gps_lon"] is not None else r["loc_lon"]
        taken = (r["taken_at"] or "")[:19].replace("T", " ")
        photos_compact.append([
            int(r["dest_fileid"]),
            taken,
            intern(country, countries_dict, countries_idx),
            intern(place, places_dict, places_idx),
            intern(src, sources_dict, sources_idx),
            round(float(lat), 4) if lat is not None else None,
            round(float(lon), 4) if lon is not None else None,
            round(float(r["quality_score"] or 0.0), 1),
            r["album_rel_dir"] or "",
            r["dest_name"] or r["target_name"] or r["name"],
        ])

    faces_payload: dict[str, Any] = {"people": [], "photo_people": {}}
    raw_faces = db.get_meta("faces_index_json")
    if raw_faces:
        try:
            parsed_faces = json.loads(raw_faces)
            if isinstance(parsed_faces, dict):
                faces_payload = {
                    "updated_at": parsed_faces.get("updated_at") or "",
                    "people": parsed_faces.get("people") or [],
                    "photo_people": parsed_faces.get("photo_people") or {},
                }
        except ValueError:
            pass

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pcloud_host": pcloud_host.rstrip("/"),
        "publink_code": publink_code,
        "trips": trips,
        "steps": steps,
        "trace": trace,
        "dict": {
            "countries": countries_dict,
            "places": places_dict,
            "sources": sources_dict,
        },
        # Format d'une ligne photo :
        # [dest_fileid, taken, country_idx, place_idx, source_idx, lat, lon, score, album_rel_dir, dest_name]
        "photos": photos_compact,
        # Index des visages IA (personnes + mapping dest_fileid -> [person_ids])
        "faces": faces_payload,
    }


def export_web_artifacts(
    db: StateDB,
    docs_dir: Path,
    dashboard_dir: Path,
    pcloud_host: str,
    access_password: str | None = None,
    total_source_images: int | None = None,
) -> dict[str, Any]:
    """Écrit `docs/status.json`, `dashboard/data.json` et (si prêt) `docs/vault.enc.json`."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    dashboard_dir.mkdir(parents=True, exist_ok=True)

    status = build_status_json(db, total_source_images=total_source_images)
    status_bytes = json.dumps(status, ensure_ascii=False, indent=2).encode("utf-8")
    (docs_dir / "status.json").write_bytes(status_bytes)
    (dashboard_dir / "data.json").write_bytes(status_bytes)

    publink_code = db.get_meta("pcloud_publink_code")
    pwd = access_password or db.get_meta("web_access_code")
    if publink_code and pwd and (status["totals"]["copied"] > 0 or len(db.get_steps()) > 0):
        vault = build_vault_payload(db, pcloud_host=pcloud_host, publink_code=publink_code)
        encrypted = encrypt_vault_payload(vault, pwd)
        enc_bytes = json.dumps(encrypted, separators=(",", ":")).encode("utf-8")
        (docs_dir / "vault.enc.json").write_bytes(enc_bytes)
        (dashboard_dir / "vault.enc.json").write_bytes(enc_bytes)

    return status
