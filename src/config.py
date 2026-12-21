"""Chargement et validation stricte de config.yaml."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = 3
RESOLVER_VERSION = 3
ALLOWED_RESET_PREFIX = "/_Tri_Polarsteps_Bot/"


def _norm_path(path: str) -> str:
    cleaned = "/" + "/".join(p for p in path.strip().split("/") if p)
    return cleaned


def load_config(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Fichier de configuration introuvable : {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    # Normalisation des chemins critiques
    cfg.setdefault("pcloud", {})
    cfg["pcloud"]["host"] = str(cfg["pcloud"].get("host", "https://eapi.pcloud.com")).rstrip("/")

    sources = [_norm_path(p) for p in cfg.get("source_folders", []) if str(p).strip()]
    if not sources:
        raise ValueError("source_folders ne peut pas être vide")
    cfg["source_folders"] = sources

    albums_root = _norm_path(str(cfg.get("albums_root", "/_Tri_Polarsteps_Bot/Albums_V2")))
    work_dir = _norm_path(str(cfg.get("work_dir", "/_Tri_Polarsteps_Bot/_bot")))
    polar_dir = _norm_path(str(cfg.get("polarsteps", {}).get("pcloud_dir", "/_Tri_Polarsteps_Bot/polarsteps_main")))

    # Garde-fous non-destructifs : jamais d'écriture ni de reset dans les sources
    for src in sources:
        if albums_root == src or albums_root.startswith(src + "/") or src.startswith(albums_root + "/"):
            raise ValueError(f"Configuration dangereuse : albums_root ({albums_root}) chevauche source ({src})")
        if work_dir == src or work_dir.startswith(src + "/"):
            raise ValueError(f"Configuration dangereuse : work_dir ({work_dir}) chevauche source ({src})")
    if albums_root == polar_dir or albums_root.startswith(polar_dir + "/") or polar_dir.startswith(albums_root + "/"):
        raise ValueError(f"Configuration dangereuse : albums_root ({albums_root}) chevauche Polarsteps ({polar_dir})")

    cfg["albums_root"] = albums_root
    cfg["work_dir"] = work_dir
    cfg.setdefault("polarsteps", {})["pcloud_dir"] = polar_dir
    cfg["polarsteps"].setdefault("trace_max_hours", 12.0)
    cfg["polarsteps"].setdefault("step_max_gap_days", 14)

    filters = cfg.setdefault("filters", {})
    filters.setdefault("min_megapixels", 0.7)
    filters.setdefault("min_sharpness", 25.0)
    filters.setdefault("min_brightness", 22.0)
    filters.setdefault("max_brightness", 238.0)
    filters.setdefault("max_clipped_ratio", 0.40)
    filters.setdefault("drop_screenshots", True)
    filters.setdefault("drop_documents", True)
    filters.setdefault("dedup_exact", True)
    filters.setdefault("dedup_near", True)
    filters.setdefault("near_dup_hash_distance", 4)
    filters.setdefault("burst_window_seconds", 10)
    filters.setdefault("burst_hash_distance", 10)
    filters.setdefault("max_city_distance_km", 80.0)
    filters.setdefault("min_major_city_pop", 40000)

    albums = cfg.setdefault("albums", {})
    albums.setdefault("copy", True)
    albums.setdefault("reset_on_first_v3_run", True)
    albums.setdefault("rename_chronologically", True)

    runtime = cfg.setdefault("runtime", {})
    runtime.setdefault("max_runtime_minutes", 280)
    runtime.setdefault("flush_every_files", 60)
    runtime.setdefault("flush_every_seconds", 300)

    cfg.setdefault("book_highlights", [])

    return cfg


def config_fingerprint(cfg: dict[str, Any]) -> str:
    """Empreinte stable des paramètres qui influencent l'analyse ou le tri."""
    relevant = {
        "schema_version": SCHEMA_VERSION,
        "source_folders": cfg["source_folders"],
        "albums_root": cfg["albums_root"],
        "polarsteps": cfg["polarsteps"],
        "filters": cfg["filters"],
    }
    raw = json.dumps(relevant, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]
