"""Score esthétique optionnel via CLIP (désactivé par défaut).

Nécessite : pip install -r requirements-optional.txt
et config.yaml -> filters.use_clip: true
"""

from __future__ import annotations

import io
import logging
from functools import lru_cache

from PIL import Image

log = logging.getLogger("clip")

_MODEL_NAME = "openai/clip-vit-base-patch32"
_PROMPTS = [
    "une belle photo de voyage, bien cadree et interessante",
    "une photo banale, ratee ou sans interet",
    "une capture d'ecran ou un document",
    "un selfie flou ou une photo de sol",
    "un plat de nourriture ou une photo d'interieur quelconque",
]


@lru_cache(maxsize=1)
def _load():
    from transformers import CLIPModel, CLIPProcessor

    log.info("Chargement du modèle CLIP (%s)…", _MODEL_NAME)
    model = CLIPModel.from_pretrained(_MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(_MODEL_NAME)
    model.eval()
    return model, processor


def aesthetic_score(data: bytes) -> float:
    """Renvoie un écart [-1, 1] entre 'belle photo' et 'photo sans intérêt'."""
    try:
        model, processor = _load()
        import torch
    except Exception as exc:  # dépendances absentes
        log.warning("CLIP indisponible (%s) : score ignoré", exc)
        return 0.0

    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        return 0.0

    inputs = processor(text=_PROMPTS, images=img, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits_per_image.softmax(dim=1)[0]
    return max(0.0, float(logits[0]) - float(logits[1] + logits[2]))
