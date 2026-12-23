"""Client pCloud propre, robuste et sécurisé (Europe eapi.pcloud.com).

Principes :
- Jamais d'opération destructive sur les dossiers sources ou Polarsteps.
- Seul `reset_albums_folder` peut vider le dossier cible Albums_V2, avec garde-fous stricts.
- Cache mémoire des dossiers créés pour éviter les milliers d'appels redondants.
- Normalisation Unicode (NFC/NFD/accents) compatible avec le comportement pCloud.
"""

from __future__ import annotations

import logging
import random
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import requests

from .config import ALLOWED_RESET_PREFIX

log = logging.getLogger("pcloud")

RETRYABLE_CODES = {4000, 5000, 5001, 5002}
AUTH_ERROR_CODES = {1000, 2000, 2094, 2095}
NOT_FOUND_CODES = {2002, 2005, 2009, 2055}

IMAGE_EXTENSIONS = {
    "jpg", "jpeg", "png", "heic", "heif", "webp", "bmp", "tif", "tiff",
}
RAW_EXTENSIONS = {
    "cr2", "cr3", "nef", "arw", "dng", "raf", "rw2", "orf", "pef", "srw", "raw", "3fr",
}


class PCloudError(RuntimeError):
    def __init__(self, code: int, message: str):
        super().__init__(f"pCloud erreur {code}: {message}")
        self.code = code


@dataclass
class FileEntry:
    fileid: int
    name: str
    path: str
    size: int
    contenttype: str
    created: str
    modified: str
    hash: int
    width: int | None = None
    height: int | None = None
    parentfolderid: int | None = None
    raw: dict = field(default_factory=dict)

    @property
    def extension(self) -> str:
        return self.name.lower().rsplit(".", 1)[-1] if "." in self.name else ""

    @property
    def is_image(self) -> bool:
        if self.extension in RAW_EXTENSIONS:
            return True
        if self.contenttype and self.contenttype.startswith("image/"):
            return True
        return self.extension in IMAGE_EXTENSIONS

    @property
    def is_raw(self) -> bool:
        return self.extension in RAW_EXTENSIONS


class PCloudClient:
    def __init__(
        self,
        token: str,
        host: str = "https://eapi.pcloud.com",
        session: requests.Session | None = None,
    ):
        if not token or not token.strip():
            raise ValueError("Token pCloud manquant (variable d'environnement PCLOUD_TOKEN)")
        self.token = token.strip()
        self.host = host.rstrip("/")
        self.session = session or requests.Session()
        self._folder_cache: dict[str, tuple[str, int]] = {}

    # ------------------------------------------------------------------ bas niveau
    def call(self, method: str, **params) -> dict:
        params.setdefault("access_token", self.token)
        url = f"{self.host}/{method}"
        last_exc: Exception | None = None
        for attempt in range(6):
            try:
                resp = self.session.get(url, params=params, timeout=90)
                if resp.status_code in (429, 500, 502, 503, 504):
                    wait = min(60.0, 2 ** attempt + random.random())
                    log.warning("HTTP %s sur %s, nouvel essai dans %.1fs", resp.status_code, method, wait)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                data = resp.json()
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                time.sleep(min(60.0, 2 ** attempt + random.random()))
                continue

            code = int(data.get("result", 0))
            if code == 0:
                return data
            if code in RETRYABLE_CODES:
                wait = min(60.0, 2 ** attempt + random.random())
                log.warning("pCloud %s code %s, nouvel essai dans %.1fs", method, code, wait)
                time.sleep(wait)
                continue
            if code in AUTH_ERROR_CODES:
                raise PCloudError(code, "Jeton pCloud invalide ou expiré")
            raise PCloudError(code, data.get("error", "erreur inconnue"))
        raise PCloudError(-1, f"Échec pCloud après plusieurs essais sur {method} : {last_exc}")

    # ------------------------------------------------------------------ lecture
    def userinfo(self) -> dict:
        return self.call("userinfo")

    def listfolder(self, folderid: int = 0, path: str | None = None) -> dict:
        if path is not None:
            return self.call("listfolder", path=path)
        return self.call("listfolder", folderid=folderid)

    def walk_files(self, folder_path: str) -> Iterator[FileEntry]:
        """Parcourt récursivement un dossier pCloud (ordre déterministe)."""
        try:
            data = self.listfolder(path=folder_path)
        except PCloudError as exc:
            if exc.code in NOT_FOUND_CODES:
                log.warning("Dossier pCloud introuvable : %s", folder_path)
                return
            raise
        meta = data.get("metadata", {})
        contents = sorted(meta.get("contents", []), key=lambda x: (not x.get("isfolder", False), x.get("name", "")))
        for item in contents:
            if item.get("isfolder"):
                yield from self.walk_files(item["path"])
            else:
                yield FileEntry(
                    fileid=int(item["fileid"]),
                    name=item.get("name", ""),
                    path=item.get("path", ""),
                    size=int(item.get("size", 0)),
                    contenttype=item.get("contenttype", ""),
                    created=item.get("created", ""),
                    modified=item.get("modified", ""),
                    hash=int(item.get("hash", 0)),
                    width=item.get("width"),
                    height=item.get("height"),
                    parentfolderid=item.get("parentfolderid"),
                    raw=item,
                )

    def read_bytes(self, fileid: int) -> bytes:
        data = self.call("getfilelink", fileid=fileid)
        hosts = data.get("hosts") or []
        path = data.get("path", "")
        if not hosts or not path:
            raise PCloudError(-2, f"Lien de téléchargement manquant pour fileid={fileid}")
        url = f"https://{hosts[0]}{path}"
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                resp = self.session.get(url, timeout=120)
                resp.raise_for_status()
                return resp.content
            except requests.RequestException as exc:
                last_exc = exc
                time.sleep(2 ** attempt)
        raise PCloudError(-3, f"Téléchargement impossible fileid={fileid} : {last_exc}")

    # ------------------------------------------------------------------ dossiers
    @staticmethod
    def normalize_name(name: str) -> str:
        nfc = unicodedata.normalize("NFC", name)
        stripped = "".join(
            ch for ch in unicodedata.normalize("NFD", nfc)
            if not unicodedata.combining(ch)
        )
        return re.sub(r"[^0-9a-z]+", "", stripped.casefold())

    def find_folder(self, path: str) -> tuple[str, int] | None:
        if path in self._folder_cache:
            return self._folder_cache[path]

        parts = [p for p in path.strip("/").split("/") if p]
        current_path = "/"
        current_id = 0
        for part in parts:
            candidate = f"{current_path.rstrip('/')}/{part}"
            if candidate in self._folder_cache:
                current_path, current_id = self._folder_cache[candidate]
                continue
            try:
                data = self.call("listfolder", path=candidate)
                meta = data.get("metadata", {})
                current_path = meta.get("path", candidate)
                current_id = int(meta.get("folderid", current_id))
                self._folder_cache[candidate] = (current_path, current_id)
                continue
            except PCloudError:
                pass

            try:
                parent = self.call("listfolder", path=current_path)
            except PCloudError:
                return None
            wanted = self.normalize_name(part)
            match = None
            fallback = None
            for item in parent.get("metadata", {}).get("contents", []):
                if not item.get("isfolder"):
                    continue
                if self.normalize_name(item.get("name", "")) != wanted:
                    continue
                if item.get("name", "") == part:
                    match = item
                    break
                if fallback is None:
                    fallback = item
            chosen = match or fallback
            if chosen is None:
                return None
            current_path = chosen.get("path", candidate)
            current_id = int(chosen.get("folderid", current_id))
            self._folder_cache[candidate] = (current_path, current_id)

        self._folder_cache[path] = (current_path, current_id)
        return current_path, current_id

    def ensure_folder(self, path: str) -> tuple[str, int]:
        existing = self.find_folder(path)
        if existing is not None:
            return existing
        parent, _, name = path.rstrip("/").rpartition("/")
        parent = parent or "/"
        _, parent_id = self.ensure_folder(parent)
        try:
            data = self.call("createfolder", folderid=parent_id, name=name)
            meta = data.get("metadata", {})
            real_path = meta.get("path", path)
            real_id = int(meta.get("folderid"))
            self._folder_cache[path] = (real_path, real_id)
            return real_path, real_id
        except PCloudError as exc:
            if exc.code != 2004:
                raise
        found = self.find_folder(path)
        if found is None:
            raise PCloudError(2005, f"Dossier introuvable après création : {path}")
        return found

    def reset_albums_folder(self, albums_root: str) -> tuple[str, int]:
        """Vide et recrée UNIQUEMENT le dossier Albums_V2 sous /_Tri_Polarsteps_Bot/."""
        cleaned = "/" + "/".join(p for p in albums_root.strip().split("/") if p)
        if not cleaned.startswith(ALLOWED_RESET_PREFIX):
            raise ValueError(f"Refus de suppression hors de {ALLOWED_RESET_PREFIX} : {cleaned}")
        if cleaned.rstrip("/") in ("/_Tri_Polarsteps_Bot", "/_Tri_Polarsteps_Bot/Albums", "/_Tri_Polarsteps_Bot/polarsteps_main", "/_Tri_Polarsteps_Bot/polarsteps", "/_Tri_Polarsteps_Bot/_bot"):
            raise ValueError(f"Refus de suppression d'un dossier protégé : {cleaned}")

        existing = self.find_folder(cleaned)
        if existing is not None:
            real_path, folder_id = existing
            log.info("Nettoyage complet du dossier cible %s (folderid=%d)...", real_path, folder_id)
            self.call("deletefolderrecursive", folderid=folder_id)
            self._folder_cache = {
                k: v for k, v in self._folder_cache.items()
                if not (k == cleaned or k.startswith(cleaned + "/"))
            }
        return self.ensure_folder(cleaned)

    # ------------------------------------------------------------------ écriture / copie
    def upload_bytes(self, content: bytes, folder_path: str, filename: str) -> dict:
        _, folder_id = self.ensure_folder(folder_path)
        url = f"{self.host}/uploadfile"
        params = {
            "access_token": self.token,
            "folderid": folder_id,
            "filename": filename,
            "nopartial": 1,
        }
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                resp = self.session.post(
                    url,
                    params=params,
                    files={"file": (filename, content)},
                    timeout=180,
                )
                resp.raise_for_status()
                data = resp.json()
                if int(data.get("result", 0)) == 0:
                    metas = data.get("metadata") or []
                    if metas and isinstance(metas, list):
                        m0 = metas[0]
                        log.info(
                            "Upload pCloud confirmé : %s (fileid=%s, %s octets)",
                            m0.get("name") or filename,
                            m0.get("fileid"),
                            m0.get("size"),
                        )
                    return data
                if int(data.get("result", 0)) in RETRYABLE_CODES:
                    last_exc = PCloudError(int(data.get("result", -1)), data.get("error", "retryable"))
                    time.sleep(2 ** attempt)
                    continue
                raise PCloudError(int(data.get("result", -1)), data.get("error", "upload échoué"))
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                time.sleep(2 ** attempt)
        raise PCloudError(-4, f"Upload impossible {folder_path}/{filename} : {last_exc}")

    def upload_file(self, local_path: str, folder_id: int, filename: str) -> dict:
        """Upload un fichier local vers un dossier pCloud identifié par folderid."""
        content = Path(local_path).read_bytes()
        url = f"{self.host}/uploadfile"
        params = {
            "access_token": self.token,
            "folderid": folder_id,
            "filename": filename,
            "nopartial": 1,
        }
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                resp = self.session.post(
                    url,
                    params=params,
                    files={"file": (filename, content)},
                    timeout=180,
                )
                resp.raise_for_status()
                data = resp.json()
                if int(data.get("result", 0)) == 0:
                    metas = data.get("metadata") or []
                    if metas and isinstance(metas, list):
                        m0 = metas[0]
                        log.info(
                            "Upload pCloud confirmé : %s (fileid=%s, %s octets)",
                            m0.get("name") or filename,
                            m0.get("fileid"),
                            m0.get("size"),
                        )
                    return data
                if int(data.get("result", 0)) in RETRYABLE_CODES:
                    last_exc = PCloudError(int(data.get("result", -1)), data.get("error", "retryable"))
                    time.sleep(2 ** attempt)
                    continue
                raise PCloudError(int(data.get("result", -1)), data.get("error", "upload échoué"))
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                time.sleep(2 ** attempt)
        raise PCloudError(-4, f"Upload impossible vers folderid={folder_id}/{filename} : {last_exc}")

    def download_bytes(self, folder_path: str, filename: str) -> bytes | None:
        full_path = f"{folder_path.rstrip('/')}/{filename}"
        try:
            data = self.call("stat", path=full_path)
        except PCloudError as exc:
            if exc.code in NOT_FOUND_CODES:
                return None
            raise
        fileid = int(data["metadata"]["fileid"])
        return self.read_bytes(fileid)

    def copy_file_to(self, source_fileid: int, target_folderid: int, target_name: str) -> dict:
        """Copie non destructive côté serveur pCloud puis renomme au nom cible."""
        copied = self.call("copyfile", fileid=source_fileid, tofolderid=target_folderid, noover=0)
        meta = copied["metadata"]
        dest_id = int(meta["fileid"])
        if meta.get("name") != target_name:
            renamed = self.call("renamefile", fileid=dest_id, tofolderid=target_folderid, toname=target_name)
            meta = renamed.get("metadata", meta)
        return {
            "fileid": int(meta["fileid"]),
            "name": meta.get("name", target_name),
            "size": int(meta.get("size", 0)),
            "hash": int(meta.get("hash", 0)),
        }

    def move_file_to(self, fileid: int, target_folderid: int, target_name: str) -> dict:
        """Déplace une copie existante dans Albums_V2 vers un autre dossier (anti-collision)."""
        stem, dot, ext = target_name.rpartition(".")
        if not dot:
            stem, ext = target_name, ""
        else:
            ext = "." + ext

        candidate = target_name
        for attempt in range(1, 20):
            try:
                moved = self.call("renamefile", fileid=fileid, tofolderid=target_folderid, toname=candidate)
                meta = moved.get("metadata", {})
                return {
                    "fileid": int(meta.get("fileid", fileid)),
                    "name": meta.get("name", candidate),
                    "size": int(meta.get("size", 0)),
                    "hash": int(meta.get("hash", 0)),
                }
            except PCloudError as exc:
                if exc.code == 2004:  # fichier du même nom déjà présent dans le dossier cible
                    candidate = f"{stem}_r{attempt}{ext}"
                    continue
                raise
        raise PCloudError(2004, f"Trop de collisions de nom pour {target_name}")

    # ------------------------------------------------------------------ partage web (vignettes)
    def get_or_create_folder_publink(self, folder_path: str) -> str:
        """Crée ou récupère le code de partage public du dossier d'albums (pour les vignettes web)."""
        _, folder_id = self.ensure_folder(folder_path)
        try:
            existing = self.call("listpublinks")
            for link in existing.get("publinks", []):
                meta = link.get("metadata") or {}
                if meta.get("isfolder") and int(meta.get("folderid", -1)) == folder_id:
                    code = link.get("code")
                    if code:
                        return str(code)
        except PCloudError as exc:
            log.warning("listpublinks indisponible (%s), création directe du lien", exc)

        created = self.call("getfolderpublink", folderid=folder_id)
        code = created.get("code")
        if not code:
            raise PCloudError(-5, f"Impossible d'obtenir un code publink pour {folder_path}")
        return str(code)
