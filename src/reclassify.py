"""Moteur d'analyse et de reclassement intelligent des photos dans `_A_verifier`.

Travaille directement sur la base SQLite déjà scannée (0 téléchargement d'image !),
en appliquant 5 analyses objectives pour découvrir d'où viennent les photos non classées :
  1. Correspondance du dossier source avec les vraies étapes Polarsteps & alias enrichis.
  2. Vote majoritaire du même dossier source (>= 3 photos prouvées et >= 80 % dans le même pays).
  3. Encadrement par dossiers numérotés consécutifs (N-1 et N+1 dans le même pays).
  4. Même appareil photo à moins de 2 h d'une photo géolocalisée (GPS EXIF / Polarsteps).
  5. Ressemblance visuelle pHash (distance de Hamming <= 6 / 64 bits : photo jumelle WhatsApp/recadrée).

Produit en plus un rapport détaillé sur les photos qui restent vraiment dans `_A_verifier`.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from datetime import datetime
from typing import Any

import numpy as np

from .db import StateDB
from .geo import GeoEngine, get_geo_engine, normalize_text
from .polarsteps import PolarstepsTimeline
from .resolver import build_album_rel_dir, sanitize_folder_segment

log = logging.getLogger("reclassify")

GENERIC_FOLDER_NORMS = {
    "", "00 photos voyage", "00 appareil photo", "00 photos v appareil",
    "dcim", "dcim1", "dcim 2", "dcl", "recup", "vrac", "divers",
    "photos appareil photo non tries", "non tries", "whatsapp",
}

NUMBERED_FOLDER_RE = re.compile(r"^(\d{1,3})\s+(.+)$")

STRONG_SOURCES = {"exif_gps", "polarsteps_trace", "polarsteps_step", "folder_hint", "folder_polarsteps_step"}


def _parent_dir(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else "/"


def _rel_parent_dir(path: str) -> str:
    p = _parent_dir(path)
    for prefix in ("/00 Photos Voyage/", "/00 Photos Voyage"):
        if p.startswith(prefix):
            return p[len(prefix):].strip("/") or "(racine)"
    return p.strip("/") or "(racine)"


def _parse_iso(val: str | None) -> datetime | None:
    if not val:
        return None
    try:
        return datetime.fromisoformat(val)
    except ValueError:
        return None


def _clean_numbered_label(folder_basename: str) -> str | None:
    m = NUMBERED_FOLDER_RE.match(folder_basename.strip())
    label = m.group(2) if m else folder_basename.strip()
    label = re.sub(r"\([^)]*\)", "", label).strip(" -_")
    return sanitize_folder_segment(label, "") or None


def _phash_to_u64(hex_str: str | None) -> int | None:
    if not hex_str:
        return None
    try:
        return int(hex_str, 16)
    except ValueError:
        return None


def _popcount_u64_array(arr: np.ndarray) -> np.ndarray:
    """Compte le nombre de bits à 1 pour chaque uint64 d'un tableau NumPy (rapide et portable)."""
    x = arr.copy()
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8)


def analyze_and_reclassify(
    db: StateDB,
    timeline: PolarstepsTimeline,
    geo: GeoEngine | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Analyse les photos `_A_verifier` et renvoie :
      - updates : liste des photos reclassées [{fileid, old_dir, new_dir, ...}]
      - diagnostic : dictionnaire JSON résumé (pour docs/status.json)
      - report_text : rapport humain détaillé (pour pCloud rapport_a_verifier.txt)
    """
    geo = geo or get_geo_engine()
    rows = [dict(r) for r in db.all_photos()]
    kept_rows = [r for r in rows if r["kept"] == 1]

    unclassified = [r for r in kept_rows if not r["country_name"]]
    before_count = len(unclassified)
    recovered_by_method: Counter[str] = Counter()
    updates_by_id: dict[int, dict[str, Any]] = {}

    def apply_recovery(
        r: dict[str, Any],
        *,
        country_code: str,
        country_name: str,
        city_name: str | None,
        step_name: str | None,
        trip_name: str | None,
        source: str,
        confidence: str,
        lat: float | None = None,
        lon: float | None = None,
        taken_at: str | None = None,
        taken_source: str | None = None,
    ) -> None:
        old_dir = r["album_rel_dir"]
        new_taken_at = taken_at or r["taken_at"]
        new_taken_source = taken_source or r["taken_source"]
        new_dir = build_album_rel_dir(country_name, city_name, step_name, new_taken_at, new_taken_source)

        r["country_code"] = country_code
        r["country_name"] = country_name
        r["city_name"] = city_name
        r["step_name"] = step_name
        r["trip_name"] = trip_name
        r["loc_source"] = source
        r["loc_confidence"] = confidence
        if lat is not None and lon is not None:
            r["loc_lat"] = lat
            r["loc_lon"] = lon
        if taken_at and taken_source:
            r["taken_at"] = taken_at
            r["taken_source"] = taken_source
        r["album_rel_dir"] = new_dir

        recovered_by_method[source] += 1
        updates_by_id[int(r["fileid"])] = {
            "fileid": int(r["fileid"]),
            "old_dir": old_dir,
            "new_dir": new_dir,
            "row": r,
        }

    # --- Préparation 1 : index des vrais noms d'étapes Polarsteps non ambigus ---
    step_country_map: dict[str, set[tuple[str, str, str, float | None, float | None, str]]] = {}
    for st in timeline.steps:
        if not (st.country_code and st.country_name and st.name):
            continue
        norm = normalize_text(st.name)
        if len(norm) >= 5:
            step_country_map.setdefault(norm, set()).add(
                (st.country_code, st.country_name, st.name, st.lat, st.lon, st.trip_name)
            )
    unique_steps: dict[str, tuple[str, str, str, float | None, float | None, str]] = {}
    for norm, vals in step_country_map.items():
        codes = {v[0] for v in vals}
        if len(codes) == 1:
            unique_steps[norm] = next(iter(vals))
    sorted_step_keys = sorted(unique_steps.keys(), key=len, reverse=True)

    # --- Étape 1 : Alias enrichis + noms d'étapes Polarsteps dans le chemin du dossier ---
    for r in list(unclassified):
        if r["country_name"]:
            continue
        hint = geo.hint_from_folder_path(r["path"])
        if hint is not None:
            hc, hp = hint
            apply_recovery(
                r,
                country_code=hc.code,
                country_name=hc.name,
                city_name=hp,
                step_name=None,
                trip_name=None,
                source="folder_hint",
                confidence="medium",
            )
            continue

        # Vérifier les noms d'étapes Polarsteps dans les segments du chemin
        parts = [p for p in _parent_dir(r["path"]).strip("/").split("/") if p]
        matched = None
        for part in reversed(parts):
            norm_part = normalize_text(part)
            if norm_part in GENERIC_FOLDER_NORMS:
                continue
            padded = f" {norm_part} "
            for skey in sorted_step_keys:
                if f" {skey} " in padded:
                    matched = unique_steps[skey]
                    break
            if matched:
                break
        if matched:
            cc, cname, sname, slat, slon, tname = matched
            apply_recovery(
                r,
                country_code=cc,
                country_name=cname,
                city_name=sname,
                step_name=sname,
                trip_name=tname,
                source="folder_polarsteps_step",
                confidence="high",
                lat=slat,
                lon=slon,
            )

    # --- Étape 2 : Vote majoritaire du même dossier source (>= 3 photos prouvées, >= 80 % d'accord) ---
    by_folder: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_folder.setdefault(_parent_dir(r["path"]), []).append(r)

    folder_consensus: dict[str, tuple[str, str, str | None, float | None, float | None]] = {}
    for folder_path, frows in by_folder.items():
        base_norm = normalize_text(folder_path.rsplit("/", 1)[-1])
        if base_norm in GENERIC_FOLDER_NORMS:
            continue
        proven = [x for x in frows if x["country_code"] and x["loc_source"] in STRONG_SOURCES]
        if len(proven) < 3:
            continue
        cc_counts = Counter((x["country_code"], x["country_name"]) for x in proven)
        (top_cc, top_cname), top_n = cc_counts.most_common(1)[0]
        if top_n / len(proven) >= 0.80:
            same_cc = [x for x in proven if x["country_code"] == top_cc]
            place_counts = Counter(x["city_name"] or x["step_name"] for x in same_cc if (x["city_name"] or x["step_name"]))
            top_place = None
            if place_counts:
                p_name, p_n = place_counts.most_common(1)[0]
                if p_n / len(same_cc) >= 0.55:
                    top_place = p_name
            if not top_place:
                top_place = _clean_numbered_label(folder_path.rsplit("/", 1)[-1])
            coords = [(x["gps_lat"] or x["loc_lat"], x["gps_lon"] or x["loc_lon"]) for x in same_cc if (x["gps_lat"] or x["loc_lat"]) is not None]
            avg_lat = round(sum(c[0] for c in coords) / len(coords), 5) if coords else None
            avg_lon = round(sum(c[1] for c in coords) / len(coords), 5) if coords else None
            folder_consensus[folder_path] = (top_cc, top_cname, top_place, avg_lat, avg_lon)

    for r in unclassified:
        if r["country_name"]:
            continue
        fp = _parent_dir(r["path"])
        if fp in folder_consensus:
            cc, cname, place, lat, lon = folder_consensus[fp]
            apply_recovery(
                r,
                country_code=cc,
                country_name=cname,
                city_name=place,
                step_name=None,
                trip_name=None,
                source="folder_consensus",
                confidence="high",
                lat=lat,
                lon=lon,
            )

    # --- Étape 3 : Voisinage des dossiers numérotés (N-1 et N+1 dans le même pays) ---
    numbered_country: dict[tuple[str, int], tuple[str, str]] = {}
    for folder_path, (cc, cname, _, _, _) in folder_consensus.items():
        parent_of_folder, _, basename = folder_path.rpartition("/")
        m = NUMBERED_FOLDER_RE.match(basename.strip())
        if m:
            numbered_country[(parent_of_folder, int(m.group(1)))] = (cc, cname)

    for r in unclassified:
        if r["country_name"]:
            continue
        fp = _parent_dir(r["path"])
        parent_of_folder, _, basename = fp.rpartition("/")
        m = NUMBERED_FOLDER_RE.match(basename.strip())
        if not m:
            continue
        num = int(m.group(1))
        prev_c = numbered_country.get((parent_of_folder, num - 1))
        next_c = numbered_country.get((parent_of_folder, num + 1))
        if prev_c and next_c and prev_c[0] == next_c[0]:
            cc, cname = prev_c
            place = _clean_numbered_label(basename)
            apply_recovery(
                r,
                country_code=cc,
                country_name=cname,
                city_name=place,
                step_name=None,
                trip_name=None,
                source="sequence_neighbor",
                confidence="medium",
            )

    # --- Étape 4 : Même appareil photo à moins de 2 heures d'une photo géolocalisée ---
    by_camera: dict[str, list[tuple[float, dict[str, Any]]]] = {}
    for r in rows:
        if r["camera"] and r["taken_source"] == "exif" and r["country_code"] and r["loc_source"] in ("exif_gps", "polarsteps_trace", "polarsteps_step"):
            dt = _parse_iso(r["taken_at"])
            if dt:
                by_camera.setdefault(r["camera"], []).append((dt.timestamp(), r))
    for cam_list in by_camera.values():
        cam_list.sort(key=lambda x: x[0])

    for r in unclassified:
        if r["country_name"]:
            continue
        if not (r["camera"] and r["taken_source"] == "exif"):
            continue
        dt = _parse_iso(r["taken_at"])
        if not dt:
            continue
        cam_list = by_camera.get(r["camera"])
        if not cam_list:
            continue
        ts = dt.timestamp()
        nearby: list[tuple[float, dict[str, Any]]] = []
        for other_ts, other in cam_list:
            diff = abs(other_ts - ts)
            if diff <= 7200.0:
                nearby.append((diff, other))
        if not nearby:
            continue
        countries = {o["country_code"] for _, o in nearby}
        if len(countries) == 1:
            nearby.sort(key=lambda x: x[0])
            nearest = nearby[0][1]
            apply_recovery(
                r,
                country_code=nearest["country_code"],
                country_name=nearest["country_name"],
                city_name=nearest["city_name"],
                step_name=nearest["step_name"],
                trip_name=nearest["trip_name"],
                source="camera_session",
                confidence="high",
                lat=nearest["gps_lat"] or nearest["loc_lat"],
                lon=nearest["gps_lon"] or nearest["loc_lon"],
            )

    # --- Étape 5 : Ressemblance visuelle pHash (distance <= 6 / 64 bits : photo jumelle) ---
    ref_rows: list[dict[str, Any]] = []
    ref_hashes: list[int] = []
    for r in rows:
        if r["country_code"] and r["loc_source"] in ("exif_gps", "polarsteps_trace", "polarsteps_step", "folder_hint", "folder_polarsteps_step"):
            h = _phash_to_u64(r["phash"])
            if h is not None:
                ref_rows.append(r)
                ref_hashes.append(h)

    if ref_hashes:
        ref_arr = np.array(ref_hashes, dtype=np.uint64)
        for r in unclassified:
            if r["country_name"]:
                continue
            h = _phash_to_u64(r["phash"])
            if h is None:
                continue
            dists = _popcount_u64_array(ref_arr ^ np.uint64(h))
            best_idx = int(np.argmin(dists))
            best_dist = int(dists[best_idx])
            if best_dist <= 6:
                twin = ref_rows[best_idx]
                use_twin_date = r["taken_source"] not in ("exif", "filename") and twin["taken_source"] in ("exif", "filename")
                apply_recovery(
                    r,
                    country_code=twin["country_code"],
                    country_name=twin["country_name"],
                    city_name=twin["city_name"],
                    step_name=twin["step_name"],
                    trip_name=twin["trip_name"],
                    source="visual_phash_match",
                    confidence="high",
                    lat=twin["gps_lat"] or twin["loc_lat"],
                    lon=twin["gps_lon"] or twin["loc_lon"],
                    taken_at=twin["taken_at"] if use_twin_date else None,
                    taken_source=twin["taken_source"] if use_twin_date else None,
                )

    # --- Diagnostic final sur les photos réellement restantes dans `_A_verifier` ---
    remaining = [r for r in kept_rows if not r["country_name"]]
    rem_by_folder: dict[str, list[dict[str, Any]]] = {}
    for r in remaining:
        rem_by_folder.setdefault(_rel_parent_dir(r["path"]), []).append(r)

    top_remaining_folders: list[dict[str, Any]] = []
    report_lines = [
        "============================================================",
        "  ANALYSE ET DIAGNOSTIC DES PHOTOS « _A_verifier » (V3)",
        "============================================================",
        f"Photos dans _A_verifier avant analyse : {before_count}",
        f"Photos reclassées automatiquement     : {len(updates_by_id)}",
        f"Photos restantes dans _A_verifier     : {len(remaining)}",
        "",
        "Détail des récupérations par preuve :",
    ]
    for method, count in recovered_by_method.most_common():
        report_lines.append(f"  - {method:25s} : +{count}")

    report_lines.append("")
    report_lines.append("Origine des photos restantes dans _A_verifier (par dossier source) :")

    for folder_rel, items in sorted(rem_by_folder.items(), key=lambda x: -len(x[1])):
        years = Counter(
            (x["taken_at"][:4] if (x["taken_at"] and x["taken_source"] in ("exif", "filename")) else "sans_date")
            for x in items
        )
        cameras = Counter((x["camera"] or "sans_EXIF") for x in items)
        dates_only = sorted(x["taken_at"][:10] for x in items if x["taken_at"] and x["taken_source"] in ("exif", "filename"))
        date_span = f"{dates_only[0]} -> {dates_only[-1]}" if dates_only else "aucune date fiable"

        no_date_n = years.get("sans_date", 0)
        if no_date_n == len(items):
            reason = "Aucune date EXIF ni GPS (WhatsApp/partage)"
        elif no_date_n > 0:
            reason = f"Sans GPS · {no_date_n} sans date + dates hors Polarsteps ({date_span})"
        else:
            reason = f"Sans GPS · Dates hors Polarsteps ou horloge décalée ({date_span})"

        years_str = ", ".join(f"{y} ({n})" for y, n in years.most_common(4))
        cams_str = ", ".join(f"{c} ({n})" for c, n in cameras.most_common(3))
        top_remaining_folders.append({
            "folder": folder_rel,
            "count": len(items),
            "years": years_str,
            "cameras": cams_str,
            "reason": reason,
        })
        report_lines.append(f"  [{len(items):4d} photos] {folder_rel}")
        report_lines.append(f"      Années EXIF : {years_str}")
        report_lines.append(f"      Appareils   : {cams_str}")
        report_lines.append(f"      Diagnostic  : {reason}")

    diagnostic = {
        "before_count": before_count,
        "recovered_total": len(updates_by_id),
        "remaining_count": len(remaining),
        "recovered_by_method": dict(recovered_by_method),
        "top_remaining_folders": top_remaining_folders[:25],
    }

    return list(updates_by_id.values()), diagnostic, "\n".join(report_lines) + "\n"
