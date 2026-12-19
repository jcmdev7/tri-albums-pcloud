"""Extraction EXIF complète (Pillow + pillow-heif) + analyse qualité + pHash (imagehash).

Conçu pour être rapide en mémoire, tolérant aux EXIF malformés (rationnels / 0),
et calibré pour un tri photo équilibré (préparation d'album photo).
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import imagehash
import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover
    pass

log = logging.getLogger("exif_vision")

# Résolutions d'écran typiques (captures téléphone/PC/tablette)
COMMON_SCREEN_SIZES = {
    (1125, 2436), (1170, 2532), (1179, 2556), (1242, 2688), (1284, 2778),
    (1290, 2796), (1320, 2868), (828, 1792), (750, 1334), (1080, 1920),
    (1080, 2340), (1080, 2400), (1440, 2560), (1440, 3120), (1440, 3200),
    (1280, 720), (1366, 768), (1440, 900), (1536, 2048), (1668, 2388),
    (1920, 1080), (2048, 2732), (2560, 1440), (2560, 1600), (2880, 1800),
    (3024, 1964), (3456, 2234), (3840, 2160),
}

SCREENSHOT_NAME_RE = re.compile(
    r"(screenshot|screen[\s_-]?shot|capture[\s_-]?d['’]?ecran|capture[\s_-]?ecran|bildschirmfoto)",
    re.IGNORECASE,
)

FILENAME_DATE_PATTERNS = (
    # IMG_20200115_143022 / PXL_20230412_091500 / 20200115_143022
    re.compile(r"(?P<y>20\d{2}|199\d)(?P<m>0[1-9]|1[0-2])(?P<d>0[1-9]|[12]\d|3[01])[_\-T ](?P<H>[01]\d|2[0-3])(?P<M>[0-5]\d)(?P<S>[0-5]\d)"),
    # 2020-01-15 14.30.22 / WhatsApp Image 2020-01-15 at 14.30.22
    re.compile(r"(?P<y>20\d{2}|199\d)-(?P<m>0[1-9]|1[0-2])-(?P<d>0[1-9]|[12]\d|3[01])(?:[_\sT]|[\s_-]+at[\s_-]+)(?P<H>[01]\d|2[0-3])[.:h](?P<M>[0-5]\d)[.:m](?P<S>[0-5]\d)"),
    # 2020-01-15 ou 20200115
    re.compile(r"(?<!\d)(?P<y>20\d{2}|199\d)-?(?P<m>0[1-9]|1[0-2])-?(?P<d>0[1-9]|[12]\d|3[01])(?!\d)"),
)


@dataclass
class PhotoAnalysis:
    width: int
    height: int
    megapixels: float
    taken_at: str | None
    taken_source: str          # exif | filename | pcloud | unknown
    taken_precision: str       # second | day | pcloud_low | unknown
    gps_lat: float | None
    gps_lon: float | None
    camera: str | None
    phash: str | None
    sharpness: float
    brightness: float
    clipped_ratio: float
    is_screenshot: bool
    is_document: bool
    quality_score: float
    tech_reject: str | None


def _rational_to_float(val: Any) -> float | None:
    try:
        if isinstance(val, tuple) and len(val) == 2:
            num, den = float(val[0]), float(val[1])
            return None if den == 0 else num / den
        return float(val)
    except Exception:
        return None


def _parse_gps(gps_ifd: dict[int, Any]) -> tuple[float, float] | None:
    if not gps_ifd:
        return None
    lat_vals = gps_ifd.get(2)
    lat_ref = gps_ifd.get(1)
    lon_vals = gps_ifd.get(4)
    lon_ref = gps_ifd.get(3)
    if not (lat_vals and lon_vals and len(lat_vals) == 3 and len(lon_vals) == 3):
        return None

    lat_parts = [_rational_to_float(v) for v in lat_vals]
    lon_parts = [_rational_to_float(v) for v in lon_vals]
    if any(v is None for v in lat_parts) or any(v is None for v in lon_parts):
        return None

    lat = lat_parts[0] + lat_parts[1] / 60.0 + lat_parts[2] / 3600.0  # type: ignore[operator]
    lon = lon_parts[0] + lon_parts[1] / 60.0 + lon_parts[2] / 3600.0  # type: ignore[operator]

    if isinstance(lat_ref, bytes):
        lat_ref = lat_ref.decode("ascii", errors="ignore")
    if isinstance(lon_ref, bytes):
        lon_ref = lon_ref.decode("ascii", errors="ignore")

    if str(lat_ref).strip().upper().startswith("S"):
        lat = -abs(lat)
    if str(lon_ref).strip().upper().startswith("W"):
        lon = -abs(lon)

    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    if abs(lat) < 1e-5 and abs(lon) < 1e-5:
        return None
    return round(lat, 6), round(lon, 6)


def _parse_exif_datetime(raw_dt: Any, offset_str: Any = None) -> datetime | None:
    if not raw_dt:
        return None
    text = raw_dt.decode("ascii", errors="ignore") if isinstance(raw_dt, bytes) else str(raw_dt)
    text = text.strip().replace("\x00", "")
    if not text or text.startswith("0000"):
        return None
    dt: datetime | None = None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S.%f"):
        try:
            dt = datetime.strptime(text[:19], fmt)
            break
        except ValueError:
            continue
    if dt is None or not (1990 <= dt.year <= 2035):
        return None

    tz = timezone.utc
    if offset_str:
        off = offset_str.decode("ascii", errors="ignore") if isinstance(offset_str, bytes) else str(offset_str)
        m = re.match(r"^\s*([+-])(\d{2}):?(\d{2})\s*$", off)
        if m:
            sign = 1 if m.group(1) == "+" else -1
            delta = timedelta(hours=int(m.group(2)), minutes=int(m.group(3)))
            tz = timezone(sign * delta)
    return dt.replace(tzinfo=tz).astimezone(timezone.utc)


def parse_date_from_filename(name: str) -> tuple[datetime, str] | None:
    for idx, pat in enumerate(FILENAME_DATE_PATTERNS):
        m = pat.search(name)
        if not m:
            continue
        gd = m.groupdict()
        try:
            has_time = gd.get("H") is not None
            dt = datetime(
                int(gd["y"]),
                int(gd["m"]),
                int(gd["d"]),
                int(gd.get("H") or 12),
                int(gd.get("M") or 0),
                int(gd.get("S") or 0),
                tzinfo=timezone.utc,
            )
            if 1990 <= dt.year <= 2035:
                return dt, ("second" if has_time else "day")
        except ValueError:
            continue
    return None


def parse_pcloud_date(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = parsedate_to_datetime(raw)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _laplacian_variance(gray: np.ndarray) -> float:
    """Variance du Laplacien (netteté) sur matrice float32 0..255."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def _detect_document(rgb_small: np.ndarray, gray: np.ndarray) -> bool:
    """Détecte les scans de documents / tickets / pages blanches imprimées."""
    white_ratio = float(np.mean(gray > 210.0))
    if white_ratio < 0.76:
        return False
    # Faible saturation globale (papier noir/blanc ou beige)
    spread = np.max(rgb_small, axis=2) - np.min(rgb_small, axis=2)
    low_sat_ratio = float(np.mean(spread < 28.0))
    if low_sat_ratio < 0.85:
        return False
    # Texte = transitions nettes entre fond blanc et traits sombres
    gx = np.abs(np.diff(gray, axis=1))
    text_edges = float(np.mean(gx > 35.0))
    return 0.015 <= text_edges <= 0.30


def _detect_screenshot(name: str, width: int, height: int, has_camera_exif: bool) -> bool:
    if SCREENSHOT_NAME_RE.search(name):
        return True
    if has_camera_exif:
        return False
    pair = (min(width, height), max(width, height))
    rev = (max(width, height), min(width, height))
    return pair in COMMON_SCREEN_SIZES or rev in COMMON_SCREEN_SIZES


def analyze_image_bytes(
    data: bytes,
    filename: str,
    pcloud_created: str | None,
    filters_cfg: dict[str, Any],
) -> PhotoAnalysis:
    """Analyse complète d'une image en mémoire (EXIF, GPS, pHash, netteté, exposition)."""
    with Image.open(io.BytesIO(data)) as img:
        orig_w, orig_h = img.size
        exif = img.getexif()

        # Appareil photo
        make = str(exif.get(271, "") or "").strip()
        model = str(exif.get(272, "") or "").strip()
        camera = f"{make} {model}".strip() or None
        if camera and make and model.lower().startswith(make.lower()):
            camera = model

        # Date EXIF (priorité ExifIFD DateTimeOriginal > DateTimeDigitized > DateTime)
        exif_ifd = exif.get_ifd(0x8769) if exif else {}
        offset = exif_ifd.get(36881) or exif_ifd.get(36880)
        taken_dt = (
            _parse_exif_datetime(exif_ifd.get(36867), offset)
            or _parse_exif_datetime(exif_ifd.get(36868), offset)
            or _parse_exif_datetime(exif.get(306), offset)
        )
        if taken_dt:
            taken_source = "exif"
            taken_precision = "second"
        else:
            fn_res = parse_date_from_filename(filename)
            if fn_res:
                taken_dt, taken_precision = fn_res
                taken_source = "filename"
            else:
                pc_dt = parse_pcloud_date(pcloud_created)
                if pc_dt:
                    taken_dt = pc_dt
                    taken_source = "pcloud"
                    taken_precision = "pcloud_low"
                else:
                    taken_source = "unknown"
                    taken_precision = "unknown"

        # GPS EXIF
        gps_ifd = exif.get_ifd(0x8825) if exif else {}
        gps = _parse_gps(gps_ifd)

        # Miniature normalisée pour métriques visuelles rapides et reproductibles
        oriented = ImageOps.exif_transpose(img)
        rgb = oriented.convert("RGB")
        rgb.thumbnail((512, 512), Image.Resampling.BILINEAR)

        phash_str = str(imagehash.phash(rgb))
        arr = np.asarray(rgb, dtype=np.float32)
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

        sharpness = _laplacian_variance(gray)
        brightness = float(np.mean(gray))
        clipped_ratio = float(np.mean((gray <= 5.0) | (gray >= 250.0)))
        megapixels = round((orig_w * orig_h) / 1_000_000.0, 3)

        is_screenshot = _detect_screenshot(filename, orig_w, orig_h, has_camera_exif=bool(camera))
        is_document = _detect_document(arr, gray)

        # Score qualité 0..100 (sert à départager les doublons/rafales)
        sharp_norm = min(1.0, sharpness / 450.0)
        expo_norm = max(0.0, 1.0 - abs(brightness - 128.0) / 128.0)
        clip_norm = max(0.0, 1.0 - clipped_ratio * 2.0)
        res_norm = min(1.0, megapixels / 12.0)
        contrast_norm = min(1.0, float(np.std(gray)) / 65.0)
        quality_score = round(
            100.0 * (0.40 * sharp_norm + 0.20 * expo_norm + 0.15 * clip_norm + 0.15 * res_norm + 0.10 * contrast_norm),
            2,
        )

        # Règles de rejet technique (tri équilibré)
        tech_reject: str | None = None
        if megapixels < float(filters_cfg["min_megapixels"]):
            tech_reject = "resolution_trop_faible"
        elif filters_cfg.get("drop_screenshots", True) and is_screenshot:
            tech_reject = "capture_ecran"
        elif filters_cfg.get("drop_documents", True) and is_document:
            tech_reject = "document"
        elif brightness < float(filters_cfg["min_brightness"]) or brightness > float(filters_cfg["max_brightness"]):
            tech_reject = "exposition"
        elif clipped_ratio > float(filters_cfg["max_clipped_ratio"]):
            tech_reject = "brule"
        elif sharpness < float(filters_cfg["min_sharpness"]):
            tech_reject = "flou"

        return PhotoAnalysis(
            width=orig_w,
            height=orig_h,
            megapixels=megapixels,
            taken_at=taken_dt.isoformat() if taken_dt else None,
            taken_source=taken_source,
            taken_precision=taken_precision,
            gps_lat=gps[0] if gps else None,
            gps_lon=gps[1] if gps else None,
            camera=camera,
            phash=phash_str,
            sharpness=round(sharpness, 2),
            brightness=round(brightness, 2),
            clipped_ratio=round(clipped_ratio, 4),
            is_screenshot=is_screenshot,
            is_document=is_document,
            quality_score=quality_score,
            tech_reject=tech_reject,
        )
