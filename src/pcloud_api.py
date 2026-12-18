"""Client minimal de l'API pCloud (compatible Europe : eapi.pcloud.com).

Toutes les opérations sont non destructives : ce module ne supprime jamais rien.
Les erreurs transitoires (limite de débit, erreur interne) sont réessayées.
"""

from __future__ import annotations

import logging
import random
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Iterator

import requests

log = logging.getLogger("pcloud")

# Erreurs transitoires de l'API pCloud -> on réessaie.
RETRYABLE = {4000, 5000, 5001, 5002}

# Erreurs qui indiquent un jeton invalide / expiré.
AUTH_ERRORS = {1000, 2000, 2094, 2095}


class PCloudError(RuntimeError):
    def __init__(self, code: int, message: str):
        super().__init__(f"pCloud erreur {code}: {message}")
        self.code = code


@dataclass
class FileEntry:
    """Un fichier tel que renvoyé par listfolder."""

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
    def is_image(self) -> bool:
        if self.contenttype and self.contenttype.startswith("image/"):
            return True
        return self.name.lower().rsplit(".", 1)[-1] in {
            "jpg", "jpeg", "png", "heic", "heif", "webp", "bmp", "tif", "tiff",
        }


class PCloud:
    def __init__(self, token: str, host: str = "https://eapi.pcloud.com",
                 session: requests.Session | None = None):
        self.token = token
        self.host = host.rstrip("/")
        self.session = session or requests.Session()

    # ------------------------------------------------------------------ bas niveau
    def call(self, method: str, **params) -> dict:
        params.setdefault("access_token", self.token)
        url = f"{self.host}/{method}"
        last_exc: Exception | None = None
        for attempt in range(6):
            try:
                resp = self.session.get(url, params=params, timeout=90)
                resp.raise_for_status()
                data = resp.json()
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                time.sleep(2 ** attempt + random.random())
                continue

            code = int(data.get("result", 0))
            if code == 0:
                return data
            if code in RETRYABLE:
                wait = 2 ** attempt + random.random()
                log.warning("pCloud %s code %s, nouvel essai dans %.1fs", method, code, wait)
                time.sleep(wait)
                continue
            if code in AUTH_ERRORS:
                raise PCloudError(code, "jeton pCloud invalide ou expiré (refaire l'autorisation OAuth)")
            raise PCloudError(code, data.get("error", "erreur inconnue"))
        raise PCloudError(-1, f"échec après plusieurs essais: {last_exc}")

    # ------------------------------------------------------------------ lecture
    def userinfo(self) -> dict:
        return self.call("userinfo")

    def listfolder(self, folderid: int = 0, path: str | None = None) -> dict:
        params: dict = {}
        if path is not None:
            params["path"] = path
        else:
            params["folderid"] = folderid
        return self.call("listfolder", **params)

    def walk_files(self, folder_path: str) -> Iterator[FileEntry]:
        """Parcourt récursivement un dossier et renvoie tous les fichiers."""
        try:
            data = self.listfolder(path=folder_path)
        except PCloudError as exc:
            if exc.code in (2002, 2009):  # dossier inexistant
                log.warning("Dossier pCloud introuvable: %s", folder_path)
                return
            raise
        meta = data.get("metadata", {})
        for item in meta.get("contents", []):
            if item.get("isfolder"):
                yield from self.walk_files(item["path"])
            else:
                yield FileEntry(
                    fileid=item["fileid"],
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

    def exists(self, path: str) -> bool:
        try:
            self.call("stat", path=path)
            return True
        except PCloudError:
            return False

    # ------------------------------------------------------------ résolution de dossiers
    @staticmethod
    def normalize_name(name: str) -> str:
        """Forme canonique d'un nom de dossier pour comparer deux chemins.

        pCloud normalise certains noms unicode (« Hà Nội » devient « Hanoi »).
        On compare donc en NFC, sans accents, sans ponctuation, en minuscules.
        """
        decomposed = unicodedata.normalize("NFC", name)
        stripped = "".join(
            ch for ch in unicodedata.normalize("NFD", decomposed)
            if not unicodedata.combining(ch)
        )
        return re.sub(r"[^0-9a-z]+", "", stripped.casefold())

    def find_folder(self, path: str) -> tuple[str, int] | None:
        """Cherche un dossier en suivant la normalisation pCloud, sans rien créer.

        pCloud normalise certains noms unicode (« Hà Nội » devient « Hanoi »).
        On compare donc en NFC, sans accents, sans ponctuation, en minuscules.
        Renvoie (chemin réel, folderid) ou None si le dossier n'existe pas.
        """
        parts = [p for p in path.strip("/").split("/") if p]
        current_path = "/"
        current_id = 0
        for part in parts:
            candidate = f"{current_path.rstrip('/')}/{part}"
            try:
                data = self.call("listfolder", path=candidate)
                meta = data.get("metadata", {})
                current_path = meta.get("path", candidate)
                current_id = int(meta.get("folderid", current_id))
                continue
            except PCloudError:
                pass
            # le segment direct n'existe pas : on cherche un équivalent normalisé
            try:
                parent = self.call("listfolder", path=current_path)
            except PCloudError:
                return None
            wanted = self.normalize_name(part)
            found = None
            fallback = None
            for item in parent.get("metadata", {}).get("contents", []):
                if not item.get("isfolder"):
                    continue
                if self.normalize_name(item.get("name", "")) != wanted:
                    continue
                if item.get("name", "") == part:
                    # correspondance EXACTE : on la privilégie toujours
                    found = item
                    break
                if fallback is None:
                    fallback = item
            if found is None:
                found = fallback
            if found is None:
                return None
            current_path = found.get("path", candidate)
            current_id = int(found.get("folderid", current_id))
        return current_path, current_id

    def ensure_folder(self, path: str) -> tuple[str, int]:
        """Comme find_folder, mais crée le dossier (et ses parents) si besoin."""
        existing = self.find_folder(path)
        if existing is not None:
            return existing
        parent, _, name = path.rstrip("/").rpartition("/")
        parent = parent or "/"
        parent_path, parent_id = self.ensure_folder(parent)
        try:
            self.call("createfolder", folderid=parent_id, name=name)
        except PCloudError as exc:
            if exc.code != 2004:  # 2004 = existe déjà
                raise
        found = self.find_folder(path)
        if found is None:
            raise PCloudError(2005, f"dossier introuvable après création : {path}")
        return found

    def folder_hashes(self, folder_path: str) -> dict[int, set[str]]:
        """Index {hash de contenu -> {noms de fichiers}} pour un dossier (récursif)."""
        index: dict[int, set[str]] = {}
        for entry in self.walk_files(folder_path):
            index.setdefault(entry.hash, set()).add(entry.name)
        return index

    # ------------------------------------------------------------------ téléchargement
    def getfilelink(self, fileid: int) -> str:
        data = self.call("getfilelink", fileid=fileid)
        host = data["hosts"][0]
        return f"https://{host}{data['path']}"

    def read_bytes(self, fileid: int, max_bytes: int | None = None) -> bytes:
        """Télécharge le contenu d'un fichier (nécessaire pour lire les EXIF)."""
        url = self.getfilelink(fileid)
        headers = {"Range": f"bytes=0-{max_bytes - 1}"} if max_bytes else None
        for attempt in range(4):
            try:
                resp = self.session.get(url, timeout=180, headers=headers)
                resp.raise_for_status()
                return resp.content
            except requests.RequestException as exc:
                if attempt == 3:
                    raise
                log.warning("Téléchargement échoué (%s), nouvel essai", exc)
                time.sleep(2 ** attempt)
        raise RuntimeError("téléchargement impossible")

    # ------------------------------------------------------------------ écriture
    def folder_id(self, path: str) -> int:
        """Renvoie l'ID (folderid) d'un dossier pCloud. 0 = racine.

        L'API createfolder/copyfile n'accepte PAS un chemin texte : il faut
        impérativement l'ID numérique du dossier parent (folderid/tofolderid).
        """
        if path in ("", "/"):
            return 0
        data = self.call("stat", path=path)
        return int(data["metadata"]["folderid"])

    def create_folder(self, path: str) -> None:
        if self.exists(path):
            return
        parent, _, name = path.rstrip("/").rpartition("/")
        parent = parent or "/"
        try:
            parent_id = self.folder_id(parent)
        except PCloudError:
            # le parent n'existe pas encore : on le crée d'abord (récursif)
            if parent != "/":
                self.create_folder(parent)
            parent_id = self.folder_id(parent)
        try:
            self.call("createfolder", folderid=parent_id, name=name)
        except PCloudError as exc:
            if exc.code != 2004:  # 2004 = existe déjà
                raise

    def copy_file(self, fileid: int, to_folder: str) -> dict:
        return self.call("copyfile", fileid=fileid, tofolderid=self.folder_id(to_folder))

    def rename_file(self, fileid: int, new_name: str) -> dict:
        return self.call("renamefile", fileid=fileid, toname=new_name)

    def upload_bytes(self, data: bytes, folder: str, filename: str) -> dict:
        self.create_folder(folder)
        files = {"file": (filename, data)}
        params = {
            "access_token": self.token,
            "path": folder,
            "filename": filename,
            "nopartial": 1,
        }
        for attempt in range(4):
            resp = self.session.post(f"{self.host}/uploadfile", params=params,
                                     files=files, timeout=180)
            resp.raise_for_status()
            payload = resp.json()
            code = int(payload.get("result", 0))
            if code == 0:
                return payload
            if code in RETRYABLE:
                time.sleep(2 ** attempt)
                continue
            raise PCloudError(code, payload.get("error", "erreur upload"))
        raise PCloudError(-1, "échec de l'upload")

    def download_to_bytes(self, folder: str, filename: str) -> bytes | None:
        """Récupère un petit fichier de travail (état JSON) s'il existe."""
        path = f"{folder.rstrip('/')}/{filename}"
        try:
            data = self.call("stat", path=path)
        except PCloudError:
            return None
        fileid = data["metadata"]["fileid"]
        return self.read_bytes(fileid)
