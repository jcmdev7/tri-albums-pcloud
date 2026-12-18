"""Pipeline du robot : scan reprenable, sélection, création des albums.

Le robot est NON DESTRUCTIF : il ne supprime ni ne modifie jamais les originaux,
il se contente de copier (copyfile côté pCloud) les photos retenues dans les albums.
Toute la progression est stockée dans le dossier de travail pCloud, ce qui permet
de reprendre après une coupure (GitHub Actions limite chaque job à ~6 h).
"""

from __future__ import annotations

import gzip
import json
import logging
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from . import vision
from .pcloud_api import FileEntry, PCloud, PCloudError
from .polarsteps import Timeline, country_from_coords, load_timeline_from_documents, sanitize_folder

log = logging.getLogger("pipeline")

RAW_EXTS = {"cr2", "cr3", "nef", "arw", "dng", "raf", "rw2", "orf", "pef", "srw", "raw", "3fr"}
DATE_PATTERNS = (
    re.compile(r"(?P<y>20\d{2})(?P<m>\d{2})(?P<d>\d{2})[_\-T ](?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})"),
    re.compile(r"(?P<y>20\d{2})-(?P<m>\d{2})-(?P<d>\d{2})[ T](?P<H>\d{2})[.:](?P<M>\d{2})[.:](?P<S>\d{2})"),
    re.compile(r"(?P<y>20\d{2})(?P<m>\d{2})(?P<d>\d{2})"),
)

STATE_FILE = "state.json.gz"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _date_from_filename(name: str) -> datetime | None:
    for pattern in DATE_PATTERNS:
        match = pattern.search(name)
        if not match:
            continue
        parts = match.groupdict()
        try:
            return datetime(
                int(parts["y"]), int(parts["m"]), int(parts["d"]),
                int(parts.get("H") or 12), int(parts.get("M") or 0), int(parts.get("S") or 0),
                tzinfo=timezone.utc,
            )
        except (TypeError, ValueError):
            continue
    return None


def _date_from_pcloud(entry: FileEntry) -> datetime | None:
    for value in (entry.created, entry.modified):
        if not value:
            continue
        try:
            return parsedate_to_datetime(value).astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
    return None


class AlbumBot:
    def __init__(self, cfg: dict, client: PCloud, out_dir: Path):
        self.cfg = cfg
        self.pc = client
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir: str = cfg["work_dir"]
        self.albums_root: str = cfg["albums_root"]
        self.deadline = time.monotonic() + float(cfg["runtime"]["max_runtime_minutes"]) * 60
        self.timeline = Timeline()
        self.state: dict = {
            "phase": "scan",
            "analysis": {},
            "kept": {},
            "copied": {},
            "stats": {},
            "updated": None,
        }
        self._since_flush = 0
        self._last_flush = time.monotonic()

    # --------------------------------------------------------------- persistance
    def _state_path(self) -> str:
        return f"{self.work_dir}/{STATE_FILE}"

    def load_state(self) -> None:
        try:
            raw = self.pc.download_to_bytes(self.work_dir, STATE_FILE)
        except PCloudError as exc:
            log.warning("État illisible (%s), on repart de zéro", exc)
            raw = None
        if raw:
            try:
                self.state = json.loads(gzip.decompress(raw).decode("utf-8"))
                log.info("État rechargé : phase=%s, %d photo(s) déjà analysée(s)",
                         self.state.get("phase"), len(self.state.get("analysis", {})))
            except (OSError, ValueError) as exc:
                log.warning("État corrompu (%s), on repart de zéro", exc)

    def flush(self, force: bool = False) -> None:
        if not force and self._since_flush == 0:
            return
        self.state["updated"] = _now().isoformat()
        payload = gzip.compress(json.dumps(self.state, separators=(",", ":")).encode("utf-8"))
        try:
            self.pc.upload_bytes(payload, self.work_dir, STATE_FILE)
        except PCloudError as exc:
            log.warning("Sauvegarde de l'état impossible : %s", exc)
        self._since_flush = 0
        self._last_flush = time.monotonic()
        self.write_dashboard()
        self.write_report()

    def _maybe_flush(self) -> None:
        self._since_flush += 1
        if self._since_flush >= int(self.cfg["runtime"]["flush_every_files"]):
            self.flush()
        elif time.monotonic() - self._last_flush > 600:
            self.flush()

    def _time_left(self) -> float:
        return self.deadline - time.monotonic()

    # --------------------------------------------------------------- Polarsteps
    def load_timeline(self) -> None:
        folder = self.cfg["polarsteps"]["pcloud_dir"]
        documents: list[tuple[str, bytes]] = []
        for entry in self.pc.walk_files(folder):
            if entry.name.lower().endswith(".json") and entry.size < 40_000_000:
                try:
                    documents.append((entry.name, self.pc.read_bytes(entry.fileid)))
                except PCloudError as exc:
                    log.warning("Lecture impossible %s : %s", entry.path, exc)
        self.timeline = load_timeline_from_documents(documents)
        log.info("Polarsteps : %s", self.timeline.describe().splitlines()[0])
        (self.out_dir / "polarsteps_debug.txt").write_text(self.timeline.describe(), encoding="utf-8")

    def _resolve(self, entry: FileEntry, facts: vision.ImageFacts) -> dict:
        taken = facts.taken_at or _date_from_filename(entry.name) or _date_from_pcloud(entry)
        if taken is None:
            return {"country": "Inconnu", "step": "Sans_date", "taken_at": None,
                    "source": "date_inconnue", "gps": None}
        if facts.gps:
            country = country_from_coords(*facts.gps) or "Inconnu"
            return {"country": country, "step": "Photos_avec_GPS", "taken_at": taken.isoformat(),
                    "source": "exif_gps", "gps": list(facts.gps)}
        res = self.timeline.resolve(
            taken,
            float(self.cfg["polarsteps"]["gps_match_hours"]),
            int(self.cfg["polarsteps"].get("max_step_gap_days", 30)),
        )
        return {"country": res.country, "step": res.step, "taken_at": taken.isoformat(),
                "source": res.source, "gps": [res.lat, res.lon] if res.lat is not None else None}

    # --------------------------------------------------------------- phase 1 : scan
    def scan_phase(self) -> bool:
        """Analyse les photos non encore traitées. Renvoie False si le temps est écoulé."""
        analysis: dict = self.state["analysis"]
        stats = self.state.setdefault("stats", {})
        use_clip = bool(self.cfg["filters"].get("use_clip"))
        total_images = 0

        def remember(key: str, entry: FileEntry, reason: str) -> None:
            analysis[key] = {"path": entry.path, "name": entry.name, "size": entry.size,
                             "hash": entry.hash, "reasons": [reason]}
            stats[reason] = stats.get(reason, 0) + 1

        for folder in self.cfg["source_folders"]:
            for entry in self.pc.walk_files(folder):
                if not entry.is_image:
                    continue
                total_images += 1
                stats["total_images"] = total_images
                key = str(entry.fileid)
                if key in analysis:
                    continue
                ext = entry.name.lower().rsplit(".", 1)[-1]
                if ext in RAW_EXTS:
                    remember(key, entry, "raw_non_supporte")
                    self._maybe_flush()
                    continue
                if entry.size > 80_000_000:
                    remember(key, entry, "fichier_trop_gros")
                    self._maybe_flush()
                    continue

                try:
                    data = self.pc.read_bytes(entry.fileid)
                except Exception as exc:  # réseau
                    log.warning("Téléchargement impossible %s : %s", entry.path, exc)
                    continue

                facts = vision.analyze(data, entry.name)
                if facts is None:
                    remember(key, entry, "illisible")
                    self._maybe_flush()
                    continue

                reasons = vision.reject_reasons(facts, entry.name, self.cfg["filters"])
                record = {
                    "path": entry.path,
                    "name": entry.name,
                    "size": entry.size,
                    "hash": entry.hash,
                    "facts": facts.as_dict(),
                    "reasons": reasons,
                    **self._resolve(entry, facts),
                }
                if use_clip:
                    from .clip_score import aesthetic_score

                    record["clip"] = aesthetic_score(data)
                analysis[key] = record
                for reason in reasons:
                    stats[reason] = stats.get(reason, 0) + 1
                self._maybe_flush()

                if self._time_left() < 120:
                    log.info("Budget de temps atteint pendant le scan (%d analysées)", len(analysis))
                    self.flush(force=True)
                    return False

        log.info("Scan terminé : %d photos au total, %d analysées", total_images, len(analysis))
        self.state["phase"] = "select"
        self.flush(force=True)
        return True

    # --------------------------------------------------------------- phase 2 : sélection
    def select_phase(self) -> None:
        analysis: dict = self.state["analysis"]
        kept: dict[str, dict] = {}
        stats = self.state.setdefault("stats", {})
        cfg_filters = self.cfg["filters"]

        # 1) élimination des photos techniquement inacceptables
        candidates: list[tuple[str, dict]] = []
        for key, rec in sorted(analysis.items(), key=lambda kv: kv[1].get("path", "")):
            if rec.get("reasons"):
                continue
            candidates.append((key, rec))

        # 2) doublons exacts (même hash de contenu pCloud)
        by_hash: dict[int, list[tuple[str, dict]]] = {}
        for key, rec in candidates:
            by_hash.setdefault(rec["hash"], []).append((key, rec))
        deduped: list[tuple[str, dict]] = []
        for group in by_hash.values():
            if len(group) == 1:
                deduped.append(group[0])
                continue
            group.sort(key=lambda kv: (-kv[1]["facts"]["quality"], kv[1]["path"]))
            deduped.append(group[0])
            for _key, _rec in group[1:]:
                stats["doublon_exact"] = stats.get("doublon_exact", 0) + 1
        deduped.sort(key=lambda kv: kv[1].get("taken_at") or "")

        # 3) rafales / quasi-doublons visuels (même appareil, quelques secondes d'écart)
        if cfg_filters.get("detect_bursts", True):
            window = float(cfg_filters.get("burst_window_seconds", 4))
            max_distance = int(cfg_filters.get("burst_hash_distance", 12))
            last_kept: tuple[str, dict] | None = None
            for key, rec in deduped:
                if last_kept is not None:
                    prev = last_kept[1]
                    same_camera = prev.get("facts", {}).get("camera") == rec["facts"]["camera"]
                    close_in_time = self._seconds_between(prev.get("taken_at"), rec.get("taken_at")) <= window
                    similar = vision.hamming(prev["facts"]["dhash"], rec["facts"]["dhash"]) <= max_distance
                    if same_camera and close_in_time and similar:
                        stats["rafale"] = stats.get("rafale", 0) + 1
                        if rec["facts"]["quality"] > prev["facts"]["quality"]:
                            kept.pop(last_kept[0], None)
                            kept[key] = rec
                            last_kept = (key, rec)
                        continue
                kept[key] = rec
                last_kept = (key, rec)
        else:
            for key, rec in deduped:
                kept[key] = rec

        # 4) limite éventuelle "Top N par pays"
        top_n = int(self.cfg["albums"].get("top_per_country", 0))
        if top_n > 0:
            by_country: dict[str, list[tuple[str, dict]]] = {}
            for key, rec in kept.items():
                by_country.setdefault(rec["country"], []).append((key, rec))
            for country, group in by_country.items():
                if len(group) <= top_n:
                    continue
                group.sort(key=lambda kv: -kv[1]["facts"]["quality"])
                for key, _rec in group[top_n:]:
                    kept.pop(key, None)
                    stats["hors_top_n"] = stats.get("hors_top_n", 0) + 1

        self.state["kept"] = kept
        self.state["stats"]["kept"] = len(kept)
        log.info("Sélection : %d photo(s) retenue(s) sur %d analysée(s)", len(kept), len(analysis))
        self.state["phase"] = "copy"
        self.flush(force=True)

    @staticmethod
    def _seconds_between(first: str | None, second: str | None) -> float:
        if not first or not second:
            return 1e9
        try:
            a = datetime.fromisoformat(first)
            b = datetime.fromisoformat(second)
        except ValueError:
            return 1e9
        return abs((b - a).total_seconds())

    # --------------------------------------------------------------- phase 3 : albums
    def _album_index(self) -> dict[str, dict[int, set[str]]]:
        """Index {chemin du dossier -> {hash de contenu -> {noms de fichiers}}}.

        On indexe par dossier ETALON : une photo présente dans un mauvais pays
        ne doit pas être considérée comme correctement classée.
        """
        index: dict[str, dict[int, set[str]]] = {}
        for entry in self.pc.walk_files(self.albums_root):
            parent = entry.path.rsplit("/", 1)[0] if "/" in entry.path else "/"
            index.setdefault(parent, {}).setdefault(entry.hash, set()).add(entry.name)
        return index

    @staticmethod
    def _target_name(rec: dict, index: int, used: set[str]) -> str:
        """Nom chronologique unique (anti-collision) pour une copie d'album."""
        stamp = (rec.get("taken_at") or "")[:10] or "0000-00-00"
        suffix = Path(rec.get("name", "photo.jpg")).suffix.lower()
        candidate = f"{stamp}_{index:04d}{suffix}"
        counter = 1
        while candidate in used:
            candidate = f"{stamp}_{index:04d}_{counter}{suffix}"
            counter += 1
        used.add(candidate)
        return candidate

    def _copy_one(self, key: str, rec: dict, folder_id: int,
                  index: int, used: set[str]) -> bool:
        """Copie une photo dans un album. Renvoie True si la copie est réussie."""
        target = self._target_name(rec, index, used)
        try:
            result = self.pc.call("copyfile", fileid=int(key), tofolderid=folder_id)
        except PCloudError as exc:
            log.warning("Copie impossible %s : %s", rec.get("path"), exc)
            return False
        new_id = result.get("metadata", {}).get("fileid")
        if new_id and self.cfg["albums"].get("rename_chronologically", True):
            try:
                self.pc.rename_file(int(new_id), target)
            except PCloudError as exc:
                log.warning("Renommage impossible (%s) pour %s", exc, target)
        return True

    def copy_phase(self) -> bool:
        kept: dict = self.state["kept"]
        copied: dict = self.state["copied"]

        grouped: dict[tuple[str, str], list[tuple[str, dict]]] = {}
        for key, rec in kept.items():
            grouped.setdefault((rec["country"], rec["step"]), []).append((key, rec))

        index_by_key: dict[str, int] = {}
        for group in grouped.values():
            group.sort(key=lambda kv: kv[1].get("taken_at") or "")
            for position, (key, _rec) in enumerate(group, start=1):
                index_by_key[key] = position

        # Index unique du contenu réellement présent dans les albums (construit UNE fois :
        # reconstruire l'index à chaque photo coûterait 29 868 parcours pCloud).
        present = self._album_index()

        # dossier de destination déjà résolu -> (chemin réel, folderid)
        folder_cache: dict[str, tuple[str, int]] = {}
        used_names: dict[str, set[str]] = {}

        for (country, step), group in sorted(grouped.items()):
            group.sort(key=lambda kv: kv[1].get("taken_at") or "")
            folder = f"{self.albums_root}/{sanitize_folder(country)}/{sanitize_folder(step)}"
            if self.cfg["albums"].get("copy", True):
                try:
                    real_path, folder_id = self.pc.ensure_folder(folder)
                except PCloudError as exc:
                    log.warning("Création du dossier %s impossible : %s", folder, exc)
                    continue
                folder_cache[folder] = (real_path, folder_id)
                used_names[folder] = {f.name for f in self.pc.walk_files(real_path)}
            else:
                real_path, folder_id = folder, 0
            folder_present = present.setdefault(real_path, {})
            for index, (key, rec) in enumerate(group, start=1):
                if self._time_left() < 60:
                    log.info("Budget de temps atteint pendant la création des albums "
                             "(%d copiées)", len(copied))
                    self.flush(force=True)
                    return False
                if not self.cfg["albums"].get("copy", True):
                    copied[key] = {"folder": folder, "simulated": True}
                    continue
                if key in copied:
                    # déjà copiée selon l'état : on ne recopie que si la copie
                    # n'est PLUS réellement présente dans le dossier d/album visé
                    # (dossier supprimé, déplacé ou mal classé entre-temps).
                    # Contrôle par empreinte de contenu.
                    if rec.get("hash") and rec["hash"] in folder_present:
                        continue
                    log.info("Copie déclarée mais absente de %s, on recopie : %s",
                             real_path, rec.get("path"))
                    copied.pop(key, None)
                ok = self._copy_one(key, rec, folder_id, index,
                                    used_names.setdefault(folder, set()))
                if ok:
                    copied[key] = {"folder": folder, "order": index}
                    if rec.get("hash"):
                        folder_present.setdefault(rec["hash"], set())
                    self._maybe_flush()
                else:
                    # on n'inscrit PAS la clé dans `copied` : elle sera retentée
                    copied.pop(key, None)

        # ---------------------------------------------------------- vérification réelle
        present = self._album_index()
        missing: list[str] = []
        for key, rec in kept.items():
            digest = rec.get("hash")
            if not digest:
                continue
            wanted = f"{self.albums_root}/{sanitize_folder(rec.get('country', 'Inconnu'))}/{sanitize_folder(rec.get('step', 'Sans_date'))}"
            real_path = folder_cache.get(wanted, (wanted, 0))[0]
            if digest not in present.get(real_path, {}):
                missing.append(key)
        if missing:
            log.error("%d photo(s) retenue(s) absente(s) des albums après copie", len(missing))
            self.state["phase"] = "copy"
            self.flush(force=True)
            return False

        log.info("Albums terminés et vérifiés : %d photo(s) copiée(s), 0 absente(s)",
                 len(copied))
        self.state["phase"] = "done"
        self.flush(force=True)
        return True

    # --------------------------------------------------------------- rapports
    def _summary(self) -> dict:
        analysis = self.state["analysis"]
        total = max(int(self.state.get("stats", {}).get("total_images", 0)), len(analysis), 1)
        countries: dict[str, dict] = {}
        for rec in self.state["kept"].values():
            entry = countries.setdefault(rec["country"], {"name": rec["country"], "kept": 0, "steps": {}})
            entry["kept"] += 1
            entry["steps"][rec["step"]] = entry["steps"].get(rec["step"], 0) + 1
        return {
            "updated": _now().isoformat(timespec="seconds"),
            "phase": self.state.get("phase"),
            "progress": round(min(1.0, len(analysis) / total), 3),
            "totals": {
                "images": total,
                "analysed": len(analysis),
                "kept": len(self.state["kept"]),
                "copied": len(self.state["copied"]),
            },
            "reasons": self.state.get("stats", {}),
            "countries": sorted(countries.values(), key=lambda c: -c["kept"]),
        }

    def write_dashboard(self) -> None:
        payload = self._summary()
        (self.out_dir / "data.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def write_report(self) -> None:
        report = {
            "summary": self._summary(),
            "albums_root": self.albums_root,
            "photo_par_pays": {
                country["name"]: sorted(country["steps"].items(), key=lambda kv: -kv[1])
                for country in self._summary()["countries"]
            },
        }
        (self.out_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            self.pc.upload_bytes(
                json.dumps(report, ensure_ascii=False).encode("utf-8"),
                self.work_dir, "report.json")
        except PCloudError:
            pass

    # --------------------------------------------------------------- orchestration
    def run(self) -> None:
        self.pc.create_folder(self.albums_root)
        self.pc.create_folder(self.work_dir)
        self.load_state()
        if self.state.get("phase") == "done":
            # Le travail est « terminé » selon l'état, mais l'état peut être
            # devenu faux (dossier album supprimé à la main, corbeille pCloud,
            # déplacement de fichiers...). On contrôle donc la présence RÉELLE
            # avant de conclure : c'est le contrôle qui manquait.
            log.info("État « terminé » : on contrôle la présence réelle dans les albums.")
            self.load_timeline()
            if self.copy_phase():
                log.info("Albums vérifiés : rien à refaire.")
            else:
                log.warning("Des photos manquent : le robot les recopie au prochain tour.")
            self.write_dashboard()
            return
        self.load_timeline()

        if self.state.get("phase") == "scan":
            if not self.scan_phase():
                return
        if self.state.get("phase") == "select":
            self.select_phase()
        if self.state.get("phase") == "copy":
            if not self.copy_phase():
                return
        self.state["phase"] = "done"
        self.flush(force=True)
        log.info("Traitement complet terminé.")
