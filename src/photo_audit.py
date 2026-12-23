"""Audit qualité HD, netteté locale, détection de visages et micro-développement « Tirage Galerie ».

Utilise OpenCV (opencv-python-headless) + Pillow pour :
1. Mesurer la vraie netteté sur image normalisée (Laplacien + Tenengrad par blocs 4x4) afin de
   distinguer un vrai flou / flou de bougé d'un beau bokeh photographique.
2. Détecter les visages et les yeux (Haar cascades) pour :
   - Vérifier que le visage lui-même est parfaitement net (rejeter les portraits hors-focus) ;
   - Calculer le point focal exact (focus_x_pct, focus_y_pct) utilisé pour le cadrage CSS ;
   - Valoriser les portraits vivants et souriants.
3. Interdire absolument les photos floues en Couverture, Ouverture de chapitre et Pleine Page.
4. Appliquer un micro-développement doux calibré pour le tirage PDF sombre (contraste subtil + micro-piqué).
"""

from __future__ import annotations

import base64
import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

log = logging.getLogger("photo_audit")

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except Exception:
    cv2 = None  # type: ignore
    HAS_CV2 = False


@dataclass
class PhotoAudit:
    width: int
    height: int
    focus_sharpness: float      # Netteté du sujet (85e percentile des blocs 4x4)
    tenengrad_score: float      # Énergie de gradient Sobel normalisée
    face_count: int
    eyes_count: int
    face_sharpness: float | None
    focus_x_pct: float          # Point focal horizontal (0..100%) pour object-position
    focus_y_pct: float          # Point focal vertical (0..100%) pour object-position
    contrast_std: float
    mean_luma: float
    hd_quality: float           # Score global 0..100
    is_blurry: bool
    hero_eligible: bool


_FACE_CASCADE_1 = None
_FACE_CASCADE_2 = None
_EYE_CASCADE = None


def _get_cascades():
    global _FACE_CASCADE_1, _FACE_CASCADE_2, _EYE_CASCADE
    if not HAS_CV2:
        return None, None, None
    if _FACE_CASCADE_1 is None:
        base = Path(cv2.data.haarcascades)
        c1 = base / "haarcascade_frontalface_default.xml"
        c2 = base / "haarcascade_frontalface_alt2.xml"
        ce = base / "haarcascade_eye.xml"
        _FACE_CASCADE_1 = cv2.CascadeClassifier(str(c1)) if c1.exists() else None
        _FACE_CASCADE_2 = cv2.CascadeClassifier(str(c2)) if c2.exists() else None
        _EYE_CASCADE = cv2.CascadeClassifier(str(ce)) if ce.exists() else None
    return _FACE_CASCADE_1, _FACE_CASCADE_2, _EYE_CASCADE


def _detect_faces_and_eyes(gray: np.ndarray) -> tuple[list[tuple[int, int, int, int]], int]:
    """Détecte les visages (union alt2 + default filtrée) et compte les yeux nets."""
    if not HAS_CV2:
        return [], 0
    c1, c2, ce = _get_cascades()
    h, w = gray.shape[:2]
    min_sz = max(28, int(min(h, w) * 0.055))
    eq = cv2.equalizeHist(gray)

    raw_boxes: list[tuple[int, int, int, int]] = []
    for cas, neighbors in ((c2, 5), (c1, 6)):
        if cas is None or cas.empty():
            continue
        found = cas.detectMultiScale(eq, scaleFactor=1.12, minNeighbors=neighbors, minSize=(min_sz, min_sz))
        if len(found):
            for x, y, bw, bh in found:
                raw_boxes.append((int(x), int(y), int(bw), int(bh)))
        if raw_boxes:
            break

    # Supprimer les boîtes fortement chevauchantes (NMS simple)
    boxes: list[tuple[int, int, int, int]] = []
    for b in sorted(raw_boxes, key=lambda r: r[2] * r[3], reverse=True):
        bx1, by1, bw, bh = b
        bx2, by2 = bx1 + bw, by1 + bh
        overlap = False
        for px1, py1, pw, ph in boxes:
            px2, py2 = px1 + pw, py1 + ph
            ix = max(0, min(bx2, px2) - max(bx1, px1))
            iy = max(0, min(by2, py2) - max(by1, py1))
            if (ix * iy) > 0.35 * min(bw * bh, pw * ph):
                overlap = True
                break
        if not overlap:
            boxes.append(b)

    eyes_total = 0
    if boxes and ce is not None and not ce.empty():
        for x, y, bw, bh in boxes[:6]:
            roi = eq[y: y + int(bh * 0.65), x: x + bw]
            if roi.size < 200:
                continue
            eyes = ce.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=4, minSize=(max(10, bw // 9), max(10, bh // 9)))
            eyes_total += min(2, len(eyes))
    return boxes, eyes_total


def _block_sharpness_metrics(gray: np.ndarray) -> tuple[float, float]:
    """Calcule la netteté par blocs 4x4 (Laplacien 85e percentile + Tenengrad 80e percentile)."""
    h, w = gray.shape[:2]
    if HAS_CV2:
        lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        ten = gx * gx + gy * gy
    else:
        g = gray.astype(np.float32)
        lap = (
            -4.0 * g
            + np.roll(g, 1, axis=0) + np.roll(g, -1, axis=0)
            + np.roll(g, 1, axis=1) + np.roll(g, -1, axis=1)
        )
        gx = np.roll(g, -1, axis=1) - np.roll(g, 1, axis=1)
        gy = np.roll(g, -1, axis=0) - np.roll(g, 1, axis=0)
        ten = gx * gx + gy * gy

    bh, bw = max(16, h // 4), max(16, w // 4)
    lap_vars: list[float] = []
    ten_means: list[float] = []
    for r in range(4):
        for c in range(4):
            y0, y1 = r * bh, min(h, (r + 1) * bh)
            x0, x1 = c * bw, min(w, (c + 1) * bw)
            if y1 - y0 < 8 or x1 - x0 < 8:
                continue
            lap_vars.append(float(np.var(lap[y0:y1, x0:x1])))
            ten_means.append(float(np.mean(ten[y0:y1, x0:x1])))

    if not lap_vars:
        return float(np.var(lap)), float(np.mean(ten))
    focus_lap = float(np.percentile(lap_vars, 85))
    focus_ten = float(np.percentile(ten_means, 80))
    return focus_lap, focus_ten


def audit_photo_file(path: Path) -> PhotoAudit | None:
    """Analyse une photo haute définition (netteté, visages, focus, exposition)."""
    try:
        with Image.open(path) as im_raw:
            im = ImageOps.exif_transpose(im_raw).convert("RGB")
            orig_w, orig_h = im.size
            # Normaliser à max 1024px pour des métriques de netteté comparables entre tous les appareils
            work = im.copy()
            if max(orig_w, orig_h) > 1024:
                work.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            gray = np.asarray(work.convert("L"), dtype=np.uint8)
    except Exception as exc:
        log.warning("Audit HD impossible sur %s : %s", path, exc)
        return None

    nh, nw = gray.shape[:2]
    focus_lap, focus_ten = _block_sharpness_metrics(gray)
    mean_luma = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    boxes, eyes_count = _detect_faces_and_eyes(gray)
    face_count = len(boxes)
    face_sharpness: float | None = None

    if boxes:
        # Barycentre pondéré des visages (légèrement relevé vers les yeux)
        total_area = 0.0
        wx_sum = 0.0
        wy_sum = 0.0
        f_sh_list: list[float] = []
        for x, y, bw, bh in boxes:
            area = float(bw * bh)
            cx = (x + bw * 0.5) / max(1, nw) * 100.0
            cy = (y + bh * 0.42) / max(1, nh) * 100.0
            wx_sum += cx * area
            wy_sum += cy * area
            total_area += area

            roi = gray[y: y + bh, x: x + bw]
            if roi.size >= 400:
                if HAS_CV2:
                    fl = float(np.var(cv2.Laplacian(roi, cv2.CV_32F, ksize=3)))
                else:
                    rg = roi.astype(np.float32)
                    fl = float(np.var(-4.0 * rg + np.roll(rg, 1, 0) + np.roll(rg, -1, 0) + np.roll(rg, 1, 1) + np.roll(rg, -1, 1)))
                f_sh_list.append(fl)

        focus_x = float(np.clip(wx_sum / max(1.0, total_area), 18.0, 82.0))
        focus_y = float(np.clip(wy_sum / max(1.0, total_area), 14.0, 68.0))
        face_sharpness = max(f_sh_list) if f_sh_list else None
    else:
        # Pas de visage : point focal équilibré (plus haut en portrait pour ne pas couper sujets/bâtiments)
        focus_x = 50.0
        focus_y = 26.0 if orig_h > orig_w else 44.0

    # Seuils anti-flou calibrés sur image 1024px normalisée
    # - Un vrai flou / flou de bougé a focus_lap < 55 ET focus_ten < 900
    # - Un visage flou a face_sharpness < 38 (alors qu'un visage net a généralement 70..400+)
    blur_global = (focus_lap < 55.0 and focus_ten < 1200.0) or (focus_lap < 35.0)
    blur_face = (face_sharpness is not None and face_sharpness < 36.0 and focus_ten < 2500.0)
    low_contrast = contrast_std < 18.0 or mean_luma < 24.0 or mean_luma > 236.0
    is_blurry = blur_global or blur_face or low_contrast

    # Score de qualité HD (0..100)
    sh_score = min(100.0, (focus_lap / 260.0) * 65.0 + (min(focus_ten, 8000.0) / 8000.0) * 35.0)
    exp_score = 100.0 - min(60.0, abs(mean_luma - 122.0) * 0.65)
    ctr_score = min(100.0, (contrast_std / 58.0) * 100.0)
    face_bonus = 0.0
    if face_count > 0 and not blur_face:
        face_bonus += 6.0
        if eyes_count > 0:
            face_bonus += 5.0
    hd_quality = float(np.clip(0.62 * sh_score + 0.20 * exp_score + 0.18 * ctr_score + face_bonus, 0.0, 100.0))

    # Critère strict d'éligibilité Hero / Pleine page (zéro photo molle mise en avant !)
    hero_eligible = (
        not is_blurry
        and hd_quality >= 56.0
        and focus_lap >= 80.0
        and max(orig_w, orig_h) >= 900
        and (face_sharpness is None or face_sharpness >= 50.0)
    )

    return PhotoAudit(
        width=orig_w,
        height=orig_h,
        focus_sharpness=round(focus_lap, 1),
        tenengrad_score=round(focus_ten, 1),
        face_count=face_count,
        eyes_count=eyes_count,
        face_sharpness=round(face_sharpness, 1) if face_sharpness is not None else None,
        focus_x_pct=round(focus_x, 1),
        focus_y_pct=round(focus_y, 1),
        contrast_std=round(contrast_std, 1),
        mean_luma=round(mean_luma, 1),
        hd_quality=round(hd_quality, 1),
        is_blurry=is_blurry,
        hero_eligible=hero_eligible,
    )


def prepare_gallery_image_asset(
    path: Path,
    max_side: int = 1950,
    quality: int = 88,
    subtle_develop: bool = True,
) -> tuple[str, int, int] | None:
    """Prépare une photo pour le livre PDF : EXIF transpose, micro-développement tirage galerie, encodage base64."""
    try:
        with Image.open(path) as im_raw:
            im = ImageOps.exif_transpose(im_raw).convert("RGB")
            w, h = im.size
            if max(w, h) > max_side:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                w, h = im.size
            if subtle_develop:
                # Très léger contraste + micro-piqué calibré pour impression/écran sur fond noir
                im = ImageEnhance.Contrast(im).enhance(1.04)
                im = ImageEnhance.Color(im).enhance(1.03)
                im = im.filter(ImageFilter.UnsharpMask(radius=1.0, percent=42, threshold=4))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}", w, h
    except Exception as exc:
        log.warning("Impossible de préparer l'image galerie %s : %s", path, exc)
        return None
