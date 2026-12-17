"""Analyse locale des images : EXIF, netteté, exposition, doublons visuels.

Aucune IA lourde par défaut : les mesures sont calculées avec Pillow + NumPy,
ce qui reste rapide et 100 % gratuit. Un score esthétique CLIP est disponible
en option (voir config.yaml -> filters.use_clip).
"""

from __future__ import annotations

import io
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from typing import Any

import numpy as np
from PIL import Image, ExifTags

log = logging.getLogger("vision")

try:  # support HEIC/HEIF (photos iPhone)
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover
    log.debug("pillow-heif absent : les fichiers HEIC ne seront pas lus")

_SCREEN_SIZES = {
    # téléphones (captures d'écran)
    (1170, 2532), (1179, 2556), (1284, 2778), (1290, 2796), (1125, 2436),
    (750, 1334), (828, 1792), (1080, 1920), (1080, 2160), (1080, 2280),
    (1080, 2340), (1080, 2400), (1242, 2208), (1242, 2688), (1440, 2560),
    (1440, 2960), (1440, 3040), (1440, 3120), (1440, 3200), (720, 1280),
    # ordinateurs
    (1920, 1080), (1920, 1200), (2560, 1440), (2560, 1080), (2560, 1600),
    (2880, 1800), (3440, 1440), (3840, 2160), (3840, 1600), (1366, 768),
    (1512, 982), (1680, 1050), (1440, 900), (1280, 800),
    # tablettes
    (1536, 2048), (1620, 2160), (1640, 2360), (1668, 2388), (2048, 2732),
}
_SCREENSHOT_HINTS = (
    "screenshot", "screen shot", "screen_shot", "capture", "capture d'ecran",
    "capture d'écran", "capture-decran", "capture_ecran", "snip", "ecran", "écran",
)


@dataclass
class ImageFacts:
    width: int
    height: int
    megapixels: float
    sharpness: float
    brightness: float
    clipped_ratio: float
    colorfulness: float
    white_ratio: float
    dhash: int
    taken_at: datetime | None
    gps: tuple[float, float] | None
    camera: str
    has_camera_exif: bool
    quality: float
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "megapixels": round(self.megapixels, 2),
            "sharpness": round(self.sharpness, 1),
            "brightness": round(self.brightness, 1),
            "clipped_ratio": round(self.clipped_ratio, 3),
            "colorfulness": round(self.colorfulness, 1),
            "white_ratio": round(self.white_ratio, 3),
            "dhash": self.dhash,
            "taken_at": self.taken_at.isoformat() if self.taken_at else None,
            "gps": list(self.gps) if self.gps else None,
            "camera": self.camera,
            "has_camera_exif": self.has_camera_exif,
            "quality": round(self.quality, 3),
            "reasons": self.reasons,
        }

    @staticmethod
    def from_dict(d: dict) -> "ImageFacts":
        taken_at = datetime.fromisoformat(d["taken_at"]) if d.get("taken_at") else None
        gps = tuple(d["gps"]) if d.get("gps") else None
        return ImageFacts(
            width=d["width"],
            height=d["height"],
            megapixels=d["megapixels"],
            sharpness=d["sharpness"],
            brightness=d["brightness"],
            clipped_ratio=d["clipped_ratio"],
            colorfulness=d["colorfulness"],
            white_ratio=d["white_ratio"],
            dhash=d["dhash"],
            taken_at=taken_at,
            gps=gps,
            camera=d.get("camera", ""),
            has_camera_exif=d.get("has_camera_exif", False),
            quality=d.get("quality", 0.0),
            reasons=d.get("reasons", []),
        )


# --------------------------------------------------------------------- EXIF

def _rational(value: Any) -> float | None:
    try:
        if isinstance(value, tuple) and len(value) == 2:
            return float(value[0]) / float(value[1])
        if isinstance(value, Fraction):
            return float(value)
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _gps_to_degrees(values: Any, ref: str | None) -> float | None:
    if not isinstance(values, (tuple, list)) or len(values) < 2:
        return None
    deg = _rational(values[0])
    minute = _rational(values[1]) if len(values) > 1 else 0.0
    second = _rational(values[2]) if len(values) > 2 else 0.0
    if deg is None:
        return None
    result = deg + (minute or 0.0) / 60.0 + (second or 0.0) / 3600.0
    if ref and str(ref).upper() in {"S", "W"}:
        result = -result
    return result


def read_exif(img: Image.Image) -> dict[str, Any]:
    info: dict[str, Any] = {"taken_at": None, "gps": None, "camera": "", "make": "", "model": ""}
    try:
        exif = img.getexif()
    except Exception:
        return info

    info["make"] = str(exif.get(271, "") or "")   # Make
    info["model"] = str(exif.get(272, "") or "")  # Model
    info["camera"] = " ".join(part for part in (info["make"], info["model"]) if part).strip()

    # Date de prise de vue (IFD Exif, tag 36867)
    try:
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
    except Exception:
        try:
            exif_ifd = exif.get_ifd(0x8769)
        except Exception:
            exif_ifd = {}
    raw_date = exif_ifd.get(36867) or exif.get(306)  # DateTimeOriginal puis DateTime
    if isinstance(raw_date, str) and raw_date.strip():
        for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                info["taken_at"] = datetime.strptime(raw_date.strip(), fmt).replace(tzinfo=timezone.utc)
                break
            except ValueError:
                continue

    # GPS (IFD 34853)
    try:
        gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
    except Exception:
        try:
            gps_ifd = exif.get_ifd(0x8825)
        except Exception:
            gps_ifd = {}
    if gps_ifd:
        lat = _gps_to_degrees(gps_ifd.get(2), gps_ifd.get(1))
        lon = _gps_to_degrees(gps_ifd.get(4), gps_ifd.get(3))
        if lat is not None and lon is not None and (lat, lon) != (0.0, 0.0):
            info["gps"] = (lat, lon)
    return info


# --------------------------------------------------------------------- mesures

def _laplacian_variance(gray: np.ndarray) -> float:
    """Variance du Laplacien : mesure classique de netteté."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    padded = np.pad(gray, 1, mode="edge")
    lap = (
        padded[0:-2, 1:-1] + padded[2:, 1:-1]
        + padded[1:-1, 0:-2] + padded[1:-1, 2:]
        - 4.0 * padded[1:-1, 1:-1]
    )
    return float(lap.var())


def dhash(img: Image.Image, size: int = 8) -> int:
    """Empreinte perceptuelle 64 bits (résistante aux micro-différences)."""
    small = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(small, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _colorfulness(rgb: np.ndarray) -> float:
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg = red - green
    yb = 0.5 * (red + green) - blue
    return float(
        math.sqrt(float(rg.std()) ** 2 + float(yb.std()) ** 2)
        + 0.3 * math.sqrt(float(rg.mean()) ** 2 + float(yb.mean()) ** 2)
    )


def analyze(data: bytes, filename: str = "") -> ImageFacts | None:
    """Analyse complète d'une image. Renvoie None si l'image est illisible."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:
        log.debug("Image illisible %s : %s", filename, exc)
        return None

    width, height = img.size
    exif = read_exif(img)

    work = img.convert("RGB")
    if max(work.size) > 1024:  # accélère l'analyse sans changer les conclusions
        ratio = 1024 / max(work.size)
        work = work.resize((max(1, int(work.width * ratio)), max(1, int(work.height * ratio))),
                           Image.Resampling.LANCZOS)

    rgb = np.asarray(work, dtype=np.float32)
    gray = np.asarray(work.convert("L"), dtype=np.float32)

    sharpness = _laplacian_variance(gray)
    brightness = float(gray.mean())
    clipped = float(((gray < 5) | (gray > 250)).mean())
    colorfulness = _colorfulness(rgb)
    white_ratio = float((gray > 235).mean())

    megapixels = width * height / 1_000_000
    exposure_score = max(0.0, 1.0 - abs(brightness - 128.0) / 128.0)
    quality = (
        0.60 * min(sharpness / 300.0, 1.0)
        + 0.25 * exposure_score
        + 0.15 * min(colorfulness / 90.0, 1.0)
    )

    return ImageFacts(
        width=width,
        height=height,
        megapixels=megapixels,
        sharpness=sharpness,
        brightness=brightness,
        clipped_ratio=clipped,
        colorfulness=colorfulness,
        white_ratio=white_ratio,
        dhash=dhash(img),
        taken_at=exif["taken_at"],
        gps=exif["gps"],
        camera=exif["camera"],
        has_camera_exif=bool(exif["make"] or exif["model"]),
        quality=quality,
    )


# --------------------------------------------------------------------- détecteurs

def is_screenshot(facts: ImageFacts, filename: str = "") -> bool:
    """Capture d'écran : nom explicite, ou résolution d'écran exacte sans appareil photo.

    On se base sur des résolutions exactes (et non sur le simple rapport d'image)
    pour ne pas écarter à tort des photos 4:3 dont les EXIF ont été retirés.
    """
    name = filename.lower()
    if any(hint in name for hint in _SCREENSHOT_HINTS):
        return True
    if facts.has_camera_exif:
        return False
    return (facts.width, facts.height) in _SCREEN_SIZES or (facts.height, facts.width) in _SCREEN_SIZES


def is_document(facts: ImageFacts) -> bool:
    """Tickets, scans, captures de texte : fond très clair, quasiment sans couleur."""
    return facts.white_ratio > 0.55 and facts.colorfulness < 15


def reject_reasons(facts: ImageFacts, filename: str, cfg: dict) -> list[str]:
    reasons: list[str] = []
    if facts.megapixels < float(cfg.get("min_megapixels", 0)):
        reasons.append("resolution_trop_faible")
    if facts.sharpness < float(cfg.get("min_sharpness", 0)):
        reasons.append("flou")
    if not (float(cfg.get("min_brightness", 0)) <= facts.brightness <= float(cfg.get("max_brightness", 255))):
        reasons.append("exposition")
    if facts.clipped_ratio > float(cfg.get("max_clipped_ratio", 1)):
        reasons.append("brule")
    if cfg.get("drop_screenshots", True) and is_screenshot(facts, filename):
        reasons.append("capture_ecran")
    if cfg.get("drop_documents", True) and is_document(facts):
        reasons.append("document")
    return reasons
